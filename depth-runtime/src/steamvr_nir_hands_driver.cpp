// SteamVR driver "frame_nir_hands": stereo NIR hand tracking (capture stream, CDSP or ONNX Runtime inference,
// tracking, display-time prediction) inside vrserver, published as two hand-role controllers with skeleton input.
// Each hand device holds its role only while the stream shows that hand and none of the headset's controllers is in
// it, so the controllers keep working.
// SteamVR's OpenXR runtime turns their /input/skeleton components into XR_EXT_hand_tracking joints, which
// frame_nir_hand_viewer and any other OpenXR application read.
//
// Settings section "driver_frame_nir_hands" (resources/settings/default.vrsettings; SteamVR's own `enable` key turns
// the driver off): `arguments`, or when empty the file named by `argumentsFile`, holds the options of
// nir_hand_engine::usage() plus the driver options in driver_usage().
#include <openvr_driver.h>

#include "hand_pose_predictor.hpp"
#include "powered_one_euro.hpp"
#include "nir_hand_engine.hpp"
#include "openxr_hand_joints.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace frame_nir_hands {

constexpr const char* kSection = "driver_frame_nir_hands";

void log(const std::string& line) {
    if (auto* l = vr::VRDriverLog()) l->Log(("[frame_nir_hands] " + line + "\n").c_str());
}

const char* driver_usage() {
    return "  driver: [--update-hz HZ (250)] [--predict-ahead-ms MS (-1 = 3 display periods)] [--predict-max-ms 0..100 (100)]\n"
           "          [--predict-smooth-ms 0..100 (20)] [--result-timeout-ms MS (500)] [--hand-priority N (100)]\n"
           "          [--controller-handoff-m M (0.15; 0 = never yield to a controller)] [--hand-lost-ms MS (1000; 0 = keep the role)]\n"
           "          [--motion-mode powered|interp|predict (powered)] [--filter-preset vr|mr|fmm (vr)]\n"
           "          [--finger-cutoff-scale 1..3 (1)]\n"
           "          [--predict-fit-frames 0..16 (0 = braked predictor)] [--predict-gain 0..4 (2)] [--predict-tau-ms 5..200 (45)]\n"
           "          [--predict-keep-lag-ms 0..100 (0): predict to display minus this instead of capping]\n"
           "          [--interp-delay-ms 0..150 (0 = auto)] [--interp-extrapolate-ms 0..80 (20)]\n"
           "          [--interp-brake 0..6 (2.0)] [--view-ease-ms 0..1000 (250)]\n";
}

struct DriverOptions {
    double update_hz = 250;
    double predict_ahead_ms = -1;   // < 0: three display periods (SteamVR's prediction horizon from xrWaitFrame)
    double predict_max_seconds = hand_prediction::AdaptiveRigidPredictor::kMaxHorizon;
    double predict_smooth_seconds = 0.020;
    double result_timeout_seconds = 0.5;
    int hand_priority = 100;
    // A hand gives its role back to the headset's controller while a controller is within this distance of the
    // palm, and takes it again once every controller is 0.10 m further away for 0.3 s.
    double controller_handoff_m = 0.15;
    // A hand not seen for this long gives its role back (a hand holding a controller is often not detected).
    double hand_lost_seconds = 1.0;
    // UmeFrame-style post-processing: PoweredOneEuroFilterV3 (rotation space + FK) + view-change easing
    // + buffered time-domain interpolation with deceleration braking. "predict" selects the legacy path.
    std::string motion_mode = "powered";
    std::string filter_preset = "vr";
    double finger_cutoff_scale = 1.0;
    int predict_fit_frames = 0;
    double predict_gain = 2.0;
    double predict_tau_seconds = 0.045;
    double predict_keep_lag_seconds = 0.0;
    double interp_delay_ms = 0.0;
    double interp_extrapolate_ms = 20.0;
    double interp_brake = 2.0;
    double view_ease_ms = 250.0;
};

std::string read_setting(const char* key) {
    char buffer[4096] = {};
    vr::EVRSettingsError error = vr::VRSettingsError_None;
    vr::VRSettings()->GetString(kSection, key, buffer, sizeof buffer, &error);
    return error == vr::VRSettingsError_None ? std::string(buffer) : std::string();
}

std::string expand_home(std::string path) {
    if (path.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home) path = std::string(home) + path.substr(1);
    }
    return path;
}

// Whitespace-separated words; double quotes group, '#' starts a comment to the end of the line.
std::vector<std::string> split_arguments(const std::string& text) {
    std::vector<std::string> words;
    std::string word;
    bool quoted = false, have = false;
    auto flush = [&] {
        if (have) words.push_back(expand_home(word));
        word.clear();
        have = false;
    };
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (!quoted && c == '#') {
            while (i + 1 < text.size() && text[i + 1] != '\n') ++i;
            flush();
        } else if (c == '"') {
            quoted = !quoted;
            have = true;
        } else if (!quoted && std::isspace(static_cast<unsigned char>(c))) {
            flush();
        } else {
            word += c;
            have = true;
        }
    }
    flush();
    return words;
}

// HMD poses sampled from vrserver, so the engine can locate the head at each pair's capture time.
class HeadHistory {
public:
    struct Sample { uint64_t ns; openxr_hand_joints::Quat q; openxr_hand_joints::Vec3 p; };

    void add(uint64_t ns, const vr::HmdMatrix34_t& m) {
        openxr_hand_joints::Mat3 r{{m.m[0][0], m.m[1][0], m.m[2][0]}, {m.m[0][1], m.m[1][1], m.m[2][1]},
                                   {m.m[0][2], m.m[1][2], m.m[2][2]}};
        Sample s{ns, openxr_hand_joints::quatFromMat(r), {m.m[0][3], m.m[1][3], m.m[2][3]}};
        std::lock_guard<std::mutex> lock(mutex_);
        if (!samples_.empty() && ns <= samples_.back().ns) return;
        samples_.push_back(s);
        while (samples_.size() > kCapacity) samples_.pop_front();
    }
    void invalidate() { std::lock_guard<std::mutex> lock(mutex_); samples_.clear(); }

    // Interpolated head pose. Up to 10 ms past the newest sample, that sample is used.
    bool at(uint64_t ns, nirhands::Pose& out) const {
        Sample s;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (samples_.empty() || ns < samples_.front().ns || ns > samples_.back().ns + 10000000ull) return false;
            auto hi = std::lower_bound(samples_.begin(), samples_.end(), ns, [](const Sample& a, uint64_t t) { return a.ns < t; });
            if (hi == samples_.end()) s = samples_.back();
            else if (hi == samples_.begin() || hi->ns == ns) s = *hi;
            else {
                const Sample& a = *(hi - 1);
                const Sample& b = *hi;
                if (b.ns - a.ns > 50000000ull) return false;  // a tracking gap
                const double t = double(ns - a.ns) / double(b.ns - a.ns);
                openxr_hand_joints::Quat qb = b.q;
                if (a.q.x * qb.x + a.q.y * qb.y + a.q.z * qb.z + a.q.w * qb.w < 0) qb = {-qb.x, -qb.y, -qb.z, -qb.w};
                openxr_hand_joints::Quat q{a.q.x + (qb.x - a.q.x) * t, a.q.y + (qb.y - a.q.y) * t,
                                           a.q.z + (qb.z - a.q.z) * t, a.q.w + (qb.w - a.q.w) * t};
                const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
                s = {ns, {q.x / n, q.y / n, q.z / n, q.w / n}, openxr_hand_joints::lerp(a.p, b.p, t)};
            }
        }
        const auto r = openxr_hand_joints::matFromQuat(s.q);
        out.R.m = {r.x[0], r.y[0], r.z[0], r.x[1], r.y[1], r.z[1], r.x[2], r.y[2], r.z[2]};
        out.t = {s.p[0], s.p[1], s.p[2]};
        return true;
    }

private:
    static constexpr size_t kCapacity = 1500;  // 3 s at 500 Hz
    mutable std::mutex mutex_;
    std::deque<Sample> samples_;
};

vr::HmdQuaternion_t to_hmd(const openxr_hand_joints::Quat& q) { return {q.w, q.x, q.y, q.z}; }

class HandDevice : public vr::ITrackedDeviceServerDriver {
public:
    HandDevice(bool right, int priority) : right_(right), priority_(priority) {
        pose_ = invalid_pose(false);
    }
    const char* serial() const { return right_ ? "frame_nir_hand_right" : "frame_nir_hand_left"; }
    uint32_t id() const { return id_; }
    bool right() const { return right_; }

    vr::EVRInitError Activate(uint32_t object_id) override {
        auto* props = vr::VRProperties();
        const auto c = props->TrackedDeviceToPropertyContainer(object_id);
        props->SetStringProperty(c, vr::Prop_TrackingSystemName_String, "frame_nir_hands");
        props->SetStringProperty(c, vr::Prop_ModelNumber_String, right_ ? "Frame NIR hand (right)" : "Frame NIR hand (left)");
        props->SetStringProperty(c, vr::Prop_SerialNumber_String, serial());
        props->SetStringProperty(c, vr::Prop_ManufacturerName_String, "frame-spatial-runtime");
        props->SetStringProperty(c, vr::Prop_ControllerType_String, "frame_nir_hand");
        props->SetStringProperty(c, vr::Prop_InputProfilePath_String, "{frame_nir_hands}/input/frame_nir_hand_profile.json");
        // Without a render model SteamVR draws its generic controller at the device pose (the palm). Apps draw the
        // hand from the skeleton, so the device gets a single sub-millimetre triangle instead.
        props->SetStringProperty(c, vr::Prop_RenderModelName_String, "{frame_nir_hands}frame_nir_hand_empty");
        props->SetInt32Property(c, vr::Prop_ControllerRoleHint_Int32,
                                right_ ? vr::TrackedControllerRole_RightHand : vr::TrackedControllerRole_LeftHand);
        // A device is connected only while the stream shows its hand and no controller is in that hand (see the
        // publisher), so the rest of the time the headset's own controllers keep the hand roles.
        props->SetInt32Property(c, vr::Prop_ControllerHandSelectionPriority_Int32, priority_);
        props->SetBoolProperty(c, vr::Prop_WillDriftInYaw_Bool, false);
        vr::VRInputComponentHandle_t skeleton = vr::k_ulInvalidInputComponentHandle;
        const auto error = vr::VRDriverInput()->CreateSkeletonComponent(
            c, right_ ? "/input/skeleton/right" : "/input/skeleton/left",
            right_ ? "/skeleton/hand/right" : "/skeleton/hand/left", "/pose/raw", vr::VRSkeletalTracking_Full,
            nullptr, 0, &skeleton);
        if (error != vr::VRInputError_None) log(std::string("CreateSkeletonComponent failed for ") + serial() + ": " + std::to_string(int(error)));
        skeleton_ = skeleton;
        id_ = object_id;
        return vr::VRInitError_None;
    }
    void Deactivate() override { id_ = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* response, uint32_t size) override { if (size) response[0] = 0; }
    vr::DriverPose_t GetPose() override { std::lock_guard<std::mutex> lock(mutex_); return pose_; }

    // Publisher thread only.
    void publish_hand(const openxr_hand_joints::SteamVrSkeleton& skeleton) {
        const uint32_t id = id_;
        if (id == vr::k_unTrackedDeviceIndexInvalid) return;
        std::array<vr::VRBoneTransform_t, openxr_hand_joints::kSteamVrBones> bones{};
        for (size_t b = 0; b < bones.size(); ++b) {
            const auto& pose = skeleton.bones[b];
            const auto q = openxr_hand_joints::quatFromMat(pose.rotation);
            bones[b].position = {{float(pose.position[0]), float(pose.position[1]), float(pose.position[2]), 1.f}};
            bones[b].orientation = {float(q.w), float(q.x), float(q.y), float(q.z)};
        }
        if (skeleton_ != vr::k_ulInvalidInputComponentHandle) {
            vr::VRDriverInput()->UpdateSkeletonComponent(skeleton_, vr::VRSkeletalMotionRange_WithController, bones.data(), uint32_t(bones.size()));
            vr::VRDriverInput()->UpdateSkeletonComponent(skeleton_, vr::VRSkeletalMotionRange_WithoutController, bones.data(), uint32_t(bones.size()));
        }
        missing_ = false;
        vr::DriverPose_t pose = invalid_pose(true);
        pose.poseIsValid = true;
        pose.result = vr::TrackingResult_Running_OK;
        const auto q = openxr_hand_joints::quatFromMat(skeleton.device.rotation);
        pose.qRotation = to_hmd(q);
        for (int k = 0; k < 3; ++k) pose.vecPosition[k] = skeleton.device.position[size_t(k)];
        send(id, pose);
    }
    // Repeats an unchanged missing state only every 100 ms.
    void publish_missing(bool connected, uint64_t now_ns) {
        const uint32_t id = id_;
        if (id == vr::k_unTrackedDeviceIndexInvalid) return;
        if (missing_ && connected == missing_connected_ && now_ns - missing_sent_ns_ < 100000000ull) return;
        missing_ = true;
        missing_connected_ = connected;
        missing_sent_ns_ = now_ns;
        vr::DriverPose_t pose = invalid_pose(connected);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pose.qRotation = pose_.qRotation;
            for (int k = 0; k < 3; ++k) pose.vecPosition[k] = pose_.vecPosition[k];
        }
        send(id, pose);
    }

    hand_prediction::DisplaySmoother smoother;
    ume_processing::ViewChangeEaser view_easer;
    ume_processing::PoweredHandFilter powered_filter;
    ume_processing::HandInterpolator interpolator;
    ume_processing::BrakedRigidPredictor powered_predictor;
    int shown_track = -1;
    int last_age = -1;
    // Role handoff (publisher thread only).
    bool active = false, held = false;
    uint64_t seen_ns = 0, free_since_ns = 0;
    openxr_hand_joints::Vec3 palm{};

private:
    static vr::DriverPose_t invalid_pose(bool connected) {
        vr::DriverPose_t p{};
        p.qWorldFromDriverRotation = {1, 0, 0, 0};
        p.qDriverFromHeadRotation = {1, 0, 0, 0};
        p.qRotation = {1, 0, 0, 0};
        // No velocities and no time offset: the pose is already predicted to display time (see the publisher), and
        // SteamVR extrapolates only the device pose, not the skeleton.
        p.poseTimeOffset = 0;
        p.result = connected ? vr::TrackingResult_Running_OutOfRange : vr::TrackingResult_Uninitialized;
        p.poseIsValid = false;
        p.deviceIsConnected = connected;
        p.willDriftInYaw = false;
        p.shouldApplyHeadModel = false;
        return p;
    }
    void send(uint32_t id, const vr::DriverPose_t& pose) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pose_ = pose;
        }
        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(id, pose, sizeof(vr::DriverPose_t));
    }

    const bool right_;
    const int priority_;
    std::atomic<uint32_t> id_{vr::k_unTrackedDeviceIndexInvalid};
    vr::VRInputComponentHandle_t skeleton_ = vr::k_ulInvalidInputComponentHandle;
    std::mutex mutex_;
    vr::DriverPose_t pose_{};
    bool missing_ = false, missing_connected_ = false;  // publisher thread only
    uint64_t missing_sent_ns_ = 0;
};

class Provider : public vr::IServerTrackedDeviceProvider {
public:
    vr::EVRInitError Init(vr::IVRDriverContext* context) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(context);
        std::vector<std::string> args;
        try {
            std::string text = read_setting("arguments");
            std::string source = "setting arguments";
            if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
                std::string file = read_setting("argumentsFile");
                if (file.empty()) file = "~/.config/frame-nir-hands/driver.args";
                file = expand_home(file);
                std::ifstream in(file);
                if (!in) throw std::runtime_error("no arguments: set " + std::string(kSection) + ".arguments or write " + file +
                                                  " (depth-runtime/scripts/install_nir_hand_driver.sh does)");
                std::stringstream all;
                all << in.rdbuf();
                text = all.str();
                source = file;
            }
            args = split_arguments(text);
            auto options = nir_hand_engine::parse_options(args, [&](const std::string& flag, const std::function<std::string()>& value) {
                auto number = [&](double lo, double hi) {
                    const std::string t = value();
                    size_t parsed = 0;
                    const double v = std::stod(t, &parsed);
                    if (parsed != t.size() || !(v >= lo && v <= hi))
                        throw std::runtime_error(flag + " must be between " + std::to_string(lo) + " and " + std::to_string(hi));
                    return v;
                };
                if (flag == "--update-hz") driver_.update_hz = number(30, 1000);
                else if (flag == "--predict-ahead-ms") driver_.predict_ahead_ms = number(-1, 100);
                else if (flag == "--predict-max-ms") driver_.predict_max_seconds = number(0, hand_prediction::AdaptiveRigidPredictor::kMaxHorizon * 1000) / 1000;
                else if (flag == "--predict-fit-frames") driver_.predict_fit_frames = int(number(0, 16));
                else if (flag == "--predict-gain") driver_.predict_gain = number(0, 4);
                else if (flag == "--predict-keep-lag-ms") driver_.predict_keep_lag_seconds = number(0, 100) / 1000;
                else if (flag == "--predict-tau-ms") driver_.predict_tau_seconds = number(5, 200) / 1000;
                else if (flag == "--predict-smooth-ms") driver_.predict_smooth_seconds = number(0, 100) / 1000;
                else if (flag == "--result-timeout-ms") driver_.result_timeout_seconds = number(50, 5000) / 1000;
                else if (flag == "--hand-priority") driver_.hand_priority = int(number(-100000, 100000));
                else if (flag == "--controller-handoff-m") driver_.controller_handoff_m = number(0, 1);
                else if (flag == "--hand-lost-ms") driver_.hand_lost_seconds = number(0, 60000) / 1000;
                else if (flag == "--motion-mode") {
                    const std::string m = value();
                    if (m != "powered" && m != "interp" && m != "predict") throw std::runtime_error("--motion-mode must be powered, interp or predict");
                    driver_.motion_mode = m;
                } else if (flag == "--filter-preset") {
                    const std::string fp = value();
                    if (fp != "vr" && fp != "mr" && fp != "fmm") throw std::runtime_error("--filter-preset must be vr, mr or fmm");
                    driver_.filter_preset = fp;
                } else if (flag == "--finger-cutoff-scale") driver_.finger_cutoff_scale = number(1, 3);
                else if (flag == "--interp-delay-ms") driver_.interp_delay_ms = number(0, 150);
                else if (flag == "--interp-extrapolate-ms") driver_.interp_extrapolate_ms = number(0, 80);
                else if (flag == "--interp-brake") driver_.interp_brake = number(0, 6);
                else if (flag == "--view-ease-ms") driver_.view_ease_ms = number(0, 1000);
                else return false;
                return true;
            });
            log("options from " + source);
            engine_ = std::make_unique<nir_hand_engine::Engine>(
                std::move(options), [this](uint64_t ns, nirhands::Pose& pose) { return head_.at(ns, pose); },
                [](const std::string& line) { log(line); });
        } catch (const std::exception& e) {
            log(std::string("not starting: ") + e.what() + "\noptions:\n" + nir_hand_engine::usage() + driver_usage());
            return vr::VRInitError_Driver_Failed;
        }
        for (const bool right : {false, true}) {
            hands_[right ? 1 : 0] = std::make_unique<HandDevice>(right, driver_.hand_priority);
            auto& hand = *hands_[right ? 1 : 0];
            if (!vr::VRServerDriverHost()->TrackedDeviceAdded(hand.serial(), vr::TrackedDeviceClass_Controller, &hand))
                log(std::string("TrackedDeviceAdded failed for ") + hand.serial());
        }
        running_ = true;
        sampler_ = std::thread([this] { sample_head(); });
        try {
            engine_->start();
        } catch (const std::exception& e) {
            log(std::string("engine did not start: ") + e.what());
            stop_threads();
            engine_.reset();
            return vr::VRInitError_Driver_Failed;
        }
        log("waiting for FRNIR001 pairs on " + engine_->options().fifo);
        publisher_ = std::thread([this] { publish(); });
        return vr::VRInitError_None;
    }

    void Cleanup() override {
        stop_threads();
        if (engine_) {
            engine_->stop();  // closes the inference (and DSP) session
            engine_.reset();
        }
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }
    const char* const* GetInterfaceVersions() override { return vr::k_InterfaceVersions; }
    void RunFrame() override {}
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    void stop_threads() {
        running_ = false;
        if (publisher_.joinable()) publisher_.join();
        if (sampler_.joinable()) sampler_.join();
    }

    void sample_head() {
        // 500 Hz, like the earlier pose recorders: interpolation error at 2 ms spacing is far below tracking noise.
        auto next = std::chrono::steady_clock::now();
        while (running_) {
            vr::TrackedDevicePose_t pose{};
            vr::VRServerDriverHost()->GetRawTrackedDevicePoses(0, &pose, 1);
            const uint64_t now = nir_hand_engine::monotonic_ns();
            if (pose.bPoseIsValid) head_.add(now, pose.mDeviceToAbsoluteTracking);
            next += std::chrono::microseconds(2000);
            std::this_thread::sleep_until(next);
            if (std::chrono::steady_clock::now() - next > std::chrono::milliseconds(50)) next = std::chrono::steady_clock::now();
        }
    }

    double ahead_seconds(uint64_t now) {
        if (driver_.predict_ahead_ms >= 0) return driver_.predict_ahead_ms * 1e-3;
        if (now - ahead_checked_ns_ > 2000000000ull) {
            ahead_checked_ns_ = now;
            vr::ETrackedPropertyError error = vr::TrackedProp_Success;
            const auto c = vr::VRProperties()->TrackedDeviceToPropertyContainer(vr::k_unTrackedDeviceIndex_Hmd);
            const float hz = vr::VRProperties()->GetFloatProperty(c, vr::Prop_DisplayFrequency_Float, &error);
            // SteamVR predicts about three display periods ahead of xrWaitFrame (latch->display 25.7 ms at 120 Hz).
            if (error == vr::TrackedProp_Success && hz > 30 && hz < 500) ahead_s_ = std::clamp(3.0 / hz, 0.010, 0.060);
        }
        return ahead_s_;
    }

    // Positions of the other drivers' connected, tracked controllers (the headset's own), in the same raw tracking
    // space as the hand poses. A device whose class cannot be read counts as a controller.
    void foreign_controllers(uint64_t now, std::vector<openxr_hand_joints::Vec3>& out) {
        out.clear();
        if (now - classes_checked_ns_ > 2000000000ull) {
            classes_checked_ns_ = now;
            for (uint32_t i = 0; i < vr::k_unMaxTrackedDeviceCount; ++i) {
                vr::ETrackedPropertyError error = vr::TrackedProp_Success;
                const auto c = vr::VRProperties()->TrackedDeviceToPropertyContainer(i);
                const int32_t cls = vr::VRProperties()->GetInt32Property(c, vr::Prop_DeviceClass_Int32, &error);
                device_class_[i] = error == vr::TrackedProp_Success ? cls : -1;
            }
        }
        std::array<vr::TrackedDevicePose_t, vr::k_unMaxTrackedDeviceCount> poses{};
        vr::VRServerDriverHost()->GetRawTrackedDevicePoses(0, poses.data(), uint32_t(poses.size()));
        for (uint32_t i = 1; i < poses.size(); ++i) {
            bool own = false;
            for (const auto& device : hands_) own = own || (device && device->id() == i);
            if (own || !poses[i].bPoseIsValid || !poses[i].bDeviceIsConnected) continue;
            if (device_class_[i] != -1 && device_class_[i] != vr::TrackedDeviceClass_Controller) continue;
            const auto& m = poses[i].mDeviceToAbsoluteTracking.m;
            out.push_back({m[0][3], m[1][3], m[2][3]});
        }
    }

    static const nir_hand_engine::Hand* pick(const nir_hand_engine::Snapshot& snap, bool right, int track) {
        const nir_hand_engine::Hand* found = nullptr;
        for (const auto& hand : snap.hands) {
            if (hand.right != right) continue;
            if (hand.track == track) return &hand;
            if (!found) found = &hand;
        }
        return found;
    }

    // Prediction log (diagnostic): active while /tmp/frame-nir-hands/pred_log.enable exists (checked every ~0.5 s),
    // appending CSV to /tmp/frame-nir-hands/pred_log.csv:
    //   O,right,exposure_ns,now_ns,raw x,y,z * 21,filtered x,y,z * 21   (each new tracker result)
    //   P,right,now_ns,display_ns,predicted x,y,z * 21                   (each publish tick)
    // All world space (powered motion mode only). Compare P against the O trajectory at display_ns.
    FILE* pred_log() {
        if ((++pred_log_checks_ & 127) == 1) {
            if (FILE* flag = std::fopen("/tmp/frame-nir-hands/pred_log.enable", "r")) {
                std::fclose(flag);
                if (!pred_log_f_) pred_log_f_ = std::fopen("/tmp/frame-nir-hands/pred_log.csv", "a");
            } else if (pred_log_f_) {
                std::fclose(pred_log_f_);
                pred_log_f_ = nullptr;
            }
        }
        return pred_log_f_;
    }
    template <class J> static void put_joints(FILE* f, const J& j) {
        for (size_t i = 0; i < j.size(); ++i) std::fprintf(f, ",%.5f,%.5f,%.5f", double(j[i].x), double(j[i].y), double(j[i].z));
    }
    FILE* pred_log_f_ = nullptr;
    uint64_t pred_log_checks_ = 0;

    void publish() {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / driver_.update_hz));
        auto next = std::chrono::steady_clock::now();
        uint64_t ticks = 0, valid[2] = {0, 0}, last_report = nir_hand_engine::monotonic_ns();
        bool was_streaming = false;
        std::vector<openxr_hand_joints::Vec3> controllers;
        while (running_) {
            const uint64_t now = nir_hand_engine::monotonic_ns();
            const auto stats = engine_->stats();
            const bool connected = stats.streaming && !stats.failed;
            if (connected != was_streaming) {
                log(connected ? "pairs arriving" : stats.failed ? "hands disconnected: " + stats.error
                                                             : "hands disconnected (no pairs)");
                was_streaming = connected;
            }
            const auto snap = connected ? engine_->latest() : nullptr;
            const bool fresh = connected && snap && now - snap->publish_ns < uint64_t(driver_.result_timeout_seconds * 1e9);
            const double ahead = ahead_seconds(now);
            if (fresh && !snap->hands.empty() && driver_.controller_handoff_m > 0)
                foreign_controllers(now, controllers);
            for (auto& device : hands_) {
                if (!device) continue;
                HandDevice& dev = *device;
                const nir_hand_engine::Hand* hand = fresh ? pick(*snap, dev.right(), dev.shown_track) : nullptr;
                bool have_skeleton = false;
                openxr_hand_joints::SteamVrSkeleton skeleton;
                if (hand) {
                    if (hand->track != dev.shown_track) {
                        dev.smoother = {};
                        dev.view_easer.setEaseMs(driver_.view_ease_ms);
                        dev.view_easer.reset();
                        auto preset = ume_processing::filterPreset(driver_.filter_preset);
                        preset.joint_rot.min_cutoff_hz *= driver_.finger_cutoff_scale;
                        preset.joint_rot.beta *= driver_.finger_cutoff_scale;
                        dev.powered_filter.setPreset(preset);
                        dev.powered_filter.reset();
                        dev.interpolator.setConfig({driver_.interp_delay_ms, driver_.interp_extrapolate_ms, driver_.interp_brake});
                        dev.interpolator.reset();
                        dev.powered_predictor.setConfig({driver_.predict_max_seconds, driver_.predict_smooth_seconds, driver_.interp_brake, 3.5, 8.0,
                                                         driver_.predict_fit_frames, driver_.predict_gain, driver_.predict_tau_seconds,
                                                         driver_.predict_keep_lag_seconds});
                        dev.powered_predictor.reset();
                        dev.shown_track = hand->track;
                        dev.last_age = -1;
                    }
                    openxr_hand_joints::Joints21 joints{};
                    bool have = false;
                    if (driver_.motion_mode == "powered" && hand->world_locked && snap->exposure_ns > 0) {
                        const int64_t display_ns = int64_t(now + uint64_t(ahead * 1e9));
                        if (hand->age != dev.last_age) {
                            const int64_t ts_ns = int64_t(snap->exposure_ns);
                            const auto eased = dev.view_easer.apply(hand->raw_joints, hand->stereo, ts_ns);
                            const auto smoothed = dev.powered_filter.filter(eased, ts_ns);
                            dev.powered_predictor.addFrame(smoothed, ts_ns, display_ns);
                            dev.last_age = hand->age;
                            if (FILE* f = pred_log()) {
                                std::fprintf(f, "O,%d,%lld,%llu", int(dev.right()), (long long)ts_ns, (unsigned long long)now);
                                put_joints(f, hand->raw_joints);
                                put_joints(f, smoothed);
                                std::fputc('\n', f);
                            }
                        }
                        ume_processing::Joints eval_j{};
                        if (dev.powered_predictor.evaluate(display_ns, eval_j)) {
                            for (size_t j = 0; j < joints.size(); ++j) joints[j] = {eval_j[j].x, eval_j[j].y, eval_j[j].z};
                            have = true;
                            if (FILE* f = pred_log()) {
                                std::fprintf(f, "P,%d,%llu,%lld", int(dev.right()), (unsigned long long)now, (long long)display_ns);
                                put_joints(f, eval_j);
                                std::fputc('\n', f);
                            }
                        }
                    } else if (driver_.motion_mode == "interp" && hand->world_locked && snap->exposure_ns > 0) {
                        if (hand->age != dev.last_age) {
                            const int64_t ts_ns = int64_t(snap->exposure_ns);
                            const auto eased = dev.view_easer.apply(hand->raw_joints, hand->stereo, ts_ns);
                            const auto smoothed = dev.powered_filter.filter(eased, ts_ns);
                            dev.interpolator.addFrame(smoothed, ts_ns, int64_t(snap->publish_ns));
                            dev.last_age = hand->age;
                        }
                        ume_processing::Joints eval_j{};
                        if (dev.interpolator.evaluate(int64_t(now), eval_j)) {
                            for (size_t j = 0; j < joints.size(); ++j) joints[j] = {eval_j[j].x, eval_j[j].y, eval_j[j].z};
                            have = true;
                        }
                    } else if (hand->predictor) {
                        const auto predicted = dev.smoother.evaluate(hand->predictor, int64_t(now + uint64_t(ahead * 1e9)),
                                                                     driver_.predict_max_seconds, driver_.predict_smooth_seconds);
                        for (size_t j = 0; j < joints.size(); ++j) joints[j] = {predicted[j].x, predicted[j].y, predicted[j].z};
                        have = true;
                    } else if (hand->world_locked) {
                        for (size_t j = 0; j < joints.size(); ++j) joints[j] = {hand->joints[j].x, hand->joints[j].y, hand->joints[j].z};
                        have = true;
                    } else {
                        // Head-frame joints (no capture-time head pose): follow the current head.
                        nirhands::Pose head;
                        if (head_.at(now, head)) {
                            for (size_t j = 0; j < joints.size(); ++j) {
                                const auto p = head * nirhands::Vec3{hand->joints[j].x, hand->joints[j].y, hand->joints[j].z};
                                joints[j] = {p[0], p[1], p[2]};
                            }
                            have = true;
                        }
                    }
                    bool finite = have;
                    for (const auto& p : joints) finite = finite && std::isfinite(p[0] + p[1] + p[2]);
                    if (finite) {
                        const auto xr = openxr_hand_joints::xrJointsFrom21(joints, dev.right());
                        skeleton = openxr_hand_joints::steamVrSkeletonFromXr(xr, dev.right());
                        dev.palm = xr[openxr_hand_joints::Palm].position;
                        dev.seen_ns = now;
                        have_skeleton = true;
                        // Live diagnostic logger (on new snap seq, active while /tmp/v12_live_diag.enable exists)
                        static uint64_t last_diag_seq[2] = {0, 0};
                        static int pub_diag_chk = 0;
                        static FILE* pub_diag_f = nullptr;
                        if ((++pub_diag_chk & 127) == 1) {
                            FILE* flag = std::fopen("/tmp/v12_live_diag.enable", "r");
                            if (flag) {
                                std::fclose(flag);
                                if (!pub_diag_f) pub_diag_f = std::fopen("/tmp/v12_live_diag.jsonl", "a");
                            } else if (pub_diag_f) {
                                std::fclose(pub_diag_f);
                                pub_diag_f = nullptr;
                            }
                        }
                        const int sidx = dev.right() ? 1 : 0;
                        if (pub_diag_f && snap && snap->seq != last_diag_seq[sidx]) {
                            last_diag_seq[sidx] = snap->seq;
                            const double h_ms = hand->predictor ? double(int64_t(now + uint64_t(ahead * 1e9)) - hand->predictor->captureTime()) * 1e-6 : 0.0;
                            const auto dq = openxr_hand_joints::quatFromMat(skeleton.device.rotation);
                            const auto wq = openxr_hand_joints::quatFromMat(skeleton.bones[1].rotation);
                            std::fprintf(pub_diag_f,
                                         "{\"src\":\"pub\",\"seq\":%llu,\"r\":%d,\"tr\":%d,\"pred\":%d,\"wl\":%d,\"hms\":%.1f,"
                                         "\"pw\":[%.4f,%.4f,%.4f],\"pm\":[%.4f,%.4f,%.4f],\"hj0\":[%.4f,%.4f,%.4f],"
                                         "\"dp\":[%.4f,%.4f,%.4f],\"dq\":[%.3f,%.3f,%.3f,%.3f],"
                                         "\"wbp\":[%.4f,%.4f,%.4f],\"wbq\":[%.3f,%.3f,%.3f,%.3f]}\n",
                                         (unsigned long long)snap->seq, sidx, hand->track, int(hand->predictor != nullptr), int(hand->world_locked), h_ms,
                                         joints[0][0], joints[0][1], joints[0][2],
                                         joints[9][0], joints[9][1], joints[9][2],
                                         hand->joints[0].x, hand->joints[0].y, hand->joints[0].z,
                                         skeleton.device.position[0], skeleton.device.position[1], skeleton.device.position[2],
                                         dq.w, dq.x, dq.y, dq.z,
                                         skeleton.bones[1].position[0], skeleton.bones[1].position[1], skeleton.bones[1].position[2],
                                         wq.w, wq.x, wq.y, wq.z);
                            std::fflush(pub_diag_f);
                        }
                    }
                }
                if (!hand) dev.shown_track = -1;

                // Role handoff. The tracker keeps running while the device is disconnected, so the palm stays known.
                const char* side = dev.right() ? "right" : "left";
                if (driver_.controller_handoff_m > 0 && have_skeleton) {
                    double nearest = 1e9;
                    for (const auto& c : controllers) nearest = std::min(nearest, openxr_hand_joints::norm(openxr_hand_joints::sub(c, dev.palm)));
                    if (nearest <= driver_.controller_handoff_m) {
                        dev.held = true;
                        dev.free_since_ns = 0;
                    } else if (dev.held && nearest > driver_.controller_handoff_m + 0.10) {
                        if (!dev.free_since_ns) dev.free_since_ns = now;
                        if (now - dev.free_since_ns >= 300000000ull) { dev.held = false; dev.free_since_ns = 0; }
                    } else {
                        dev.free_since_ns = 0;
                    }
                }
                if (driver_.controller_handoff_m <= 0 || !connected) dev.held = false;
                const bool seen = dev.seen_ns && (driver_.hand_lost_seconds <= 0 ? connected : now - dev.seen_ns < uint64_t(driver_.hand_lost_seconds * 1e9));
                const bool active = connected && seen && !dev.held;
                if (active != dev.active && connected) {
                    log(std::string(side) + (active ? " hand: taking the hand role" : dev.held ? " hand: role with the controller" : " hand: lost, role with the controller"));
                }
                dev.active = active;
                if (!connected) dev.seen_ns = 0;
                if (active && have_skeleton) {
                    dev.publish_hand(skeleton);
                    ++valid[dev.right() ? 1 : 0];
                } else {
                    dev.publish_missing(active, now);
                }
            }
            ++ticks;
            if (now - last_report > 30000000000ull && connected) {
                char line[200];
                std::snprintf(line, sizeof line, "published %llu updates in %.0f s: left valid %.0f%%, right valid %.0f%%, ahead %.1f ms, results %llu, session %s",
                              (unsigned long long)ticks, double(now - last_report) * 1e-9, 100.0 * double(valid[0]) / double(ticks),
                              100.0 * double(valid[1]) / double(ticks), ahead * 1e3, (unsigned long long)stats.results,
                              stats.session_open ? "open" : "closed");
                log(line);
                ticks = valid[0] = valid[1] = 0;
                last_report = now;
            } else if (!connected) {
                ticks = valid[0] = valid[1] = 0;
                last_report = now;
            }
            next += period;
            // Sleep until the next tick, but publish a new result as soon as it lands (instead of up to one tick
            // later); the tick schedule restarts from that moment.
            const auto now_sc = std::chrono::steady_clock::now();
            if (next > now_sc) {
                const uint64_t deadline = nir_hand_engine::monotonic_ns() +
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(next - now_sc).count());
                if (engine_->wait_newer(snap ? snap->seq : 0, deadline)) next = std::chrono::steady_clock::now();
            }
            if (std::chrono::steady_clock::now() - next > std::chrono::milliseconds(50)) next = std::chrono::steady_clock::now();
        }
    }

    DriverOptions driver_;
    std::unique_ptr<nir_hand_engine::Engine> engine_;
    HeadHistory head_;
    std::array<std::unique_ptr<HandDevice>, 2> hands_;
    std::atomic<bool> running_{false};
    std::thread sampler_, publisher_;
    uint64_t ahead_checked_ns_ = 0, classes_checked_ns_ = 0;
    std::array<int32_t, vr::k_unMaxTrackedDeviceCount> device_class_{};
    double ahead_s_ = 0.025;
};

Provider provider;

}  // namespace frame_nir_hands

extern "C" __attribute__((visibility("default"))) void* HmdDriverFactory(const char* interface_name, int* return_code) {
    if (!std::strcmp(interface_name, vr::IServerTrackedDeviceProvider_Version)) return &frame_nir_hands::provider;
    if (return_code) *return_code = vr::VRInitError_Init_InterfaceNotFound;
    return nullptr;
}
