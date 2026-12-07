// Headless check of the frame_nir_hands SteamVR driver outside vrserver: loads driver_frame_nir_hands.so with fake
// OpenVR host interfaces, feeds a raw FRNIR001 recording into the driver's FIFO at its original or a fixed rate,
// and checks the published poses and skeletons. Use the CPU (ONNX Runtime) options to keep the
// CDSP out of it:
//
//   bin/nir_hands_driver_harness DRIVER.so RECORDING.raw [--harness-loops N (4)] --models DIR
//       --fifo /tmp/frame-nir-hands-test/pairs.fifo --idle-close-seconds 1 [more driver options]
//
// The recording is played N times. A fake headset controller (device 5) is put at one tracked palm to check that the
// hand gives its role back, then moved away to check that the hand takes the role again.
#include <openvr_driver.h>

#include "openxr_hand_joints.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace openxr_hand_joints;

namespace harness {
std::mutex mutex;
std::condition_variable log_ready;
std::string arguments;
std::vector<std::string> logs;
struct Device {
    std::string serial;
    vr::ITrackedDeviceServerDriver* driver = nullptr;
    uint64_t poses = 0, valid = 0, connected = 0;
    vr::DriverPose_t last{}, last_valid{};
    std::map<int, int32_t> ints;
    std::map<int, std::string> strings;
    vr::VRInputComponentHandle_t skeleton = 0;
};
std::vector<Device> devices;
struct Skeleton { uint64_t updates = 0; std::array<vr::VRBoneTransform_t, 31> bones{}; int device = -1; };
std::map<vr::VRInputComponentHandle_t, Skeleton> skeletons;
vr::HmdMatrix34_t head{};  // fixed head pose: 20 degrees of yaw, 1.6 m up
constexpr uint32_t kController = 5;
bool controller_on = false;  // fake headset controller at controller_at
Vec3 controller_at{};

uint64_t monotonic(clockid_t id) {
    timespec t{};
    clock_gettime(id, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

class Settings : public vr::IVRSettings {
public:
    const char* GetSettingsErrorNameFromEnum(vr::EVRSettingsError) override { return "error"; }
    void SetBool(const char*, const char*, bool, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_None; }
    void SetInt32(const char*, const char*, int32_t, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_None; }
    void SetFloat(const char*, const char*, float, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_None; }
    void SetString(const char*, const char*, const char*, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_None; }
    bool GetBool(const char*, const char*, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_UnsetSettingHasNoDefault; return false; }
    int32_t GetInt32(const char*, const char*, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_UnsetSettingHasNoDefault; return 0; }
    float GetFloat(const char*, const char*, vr::EVRSettingsError* e) override { if (e) *e = vr::VRSettingsError_UnsetSettingHasNoDefault; return 0; }
    void GetString(const char* section, const char* key, char* value, uint32_t size, vr::EVRSettingsError* e) override {
        if (size) value[0] = 0;
        if (!std::strcmp(section, "driver_frame_nir_hands") && !std::strcmp(key, "arguments")) {
            std::snprintf(value, size, "%s", arguments.c_str());
            if (e) *e = vr::VRSettingsError_None;
            return;
        }
        if (e) *e = vr::VRSettingsError_UnsetSettingHasNoDefault;
    }
    void RemoveSection(const char*, vr::EVRSettingsError*) override {}
    void RemoveKeyInSection(const char*, const char*, vr::EVRSettingsError*) override {}
};

class Properties : public vr::IVRProperties {
public:
    vr::ETrackedPropertyError ReadPropertyBatch(vr::PropertyContainerHandle_t, vr::PropertyRead_t* batch, uint32_t count) override {
        for (uint32_t i = 0; i < count; ++i) batch[i].eError = vr::TrackedProp_UnknownProperty;
        return vr::TrackedProp_Success;
    }
    vr::ETrackedPropertyError WritePropertyBatch(vr::PropertyContainerHandle_t container, vr::PropertyWrite_t* batch, uint32_t count) override {
        std::lock_guard<std::mutex> lock(mutex);
        const size_t d = size_t(container - 1);
        for (uint32_t i = 0; i < count; ++i) {
            auto& w = batch[i];
            w.eError = vr::TrackedProp_Success;
            if (d >= devices.size() || w.writeType != vr::PropertyWrite_Set) continue;
            if (w.unTag == vr::k_unInt32PropertyTag) devices[d].ints[w.prop] = *static_cast<int32_t*>(w.pvBuffer);
            if (w.unTag == vr::k_unStringPropertyTag) devices[d].strings[w.prop] = static_cast<const char*>(w.pvBuffer);
        }
        return vr::TrackedProp_Success;
    }
    const char* GetPropErrorNameFromEnum(vr::ETrackedPropertyError) override { return "error"; }
    vr::PropertyContainerHandle_t TrackedDeviceToPropertyContainer(vr::TrackedDeviceIndex_t device) override { return device + 1; }
};

class DriverLog : public vr::IVRDriverLog {
public:
    void Log(const char* message) override {
        std::lock_guard<std::mutex> lock(mutex);
        std::string line(message);
        while (!line.empty() && line.back() == '\n') line.pop_back();
        std::printf("  driver: %s\n", line.c_str());
        std::fflush(stdout);
        logs.push_back(line);
        log_ready.notify_one();
    }
};

class Host : public vr::IVRServerDriverHost {
public:
    bool TrackedDeviceAdded(const char* serial, vr::ETrackedDeviceClass, vr::ITrackedDeviceServerDriver* driver) override {
        std::lock_guard<std::mutex> lock(mutex);
        Device d;
        d.serial = serial;
        d.driver = driver;
        devices.push_back(d);
        return true;
    }
    void TrackedDevicePoseUpdated(uint32_t which, const vr::DriverPose_t& pose, uint32_t size) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (size != sizeof(vr::DriverPose_t) || which >= devices.size()) return;
        auto& d = devices[which];
        ++d.poses;
        d.valid += pose.poseIsValid;
        d.connected += pose.deviceIsConnected;
        d.last = pose;
        if (pose.poseIsValid) d.last_valid = pose;
    }
    void VsyncEvent(double) override {}
    void VendorSpecificEvent(uint32_t, vr::EVREventType, const vr::VREvent_Data_t&, double) override {}
    bool IsExiting() override { return false; }
    bool PollNextEvent(vr::VREvent_t*, uint32_t) override { return false; }
    void GetRawTrackedDevicePoses(float, vr::TrackedDevicePose_t* poses, uint32_t count) override {
        for (uint32_t i = 0; i < count; ++i) poses[i] = {};
        if (count) {
            poses[0].mDeviceToAbsoluteTracking = head;
            poses[0].bPoseIsValid = true;
            poses[0].bDeviceIsConnected = true;
            poses[0].eTrackingResult = vr::TrackingResult_Running_OK;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (controller_on && count > kController) {
            auto& c = poses[kController];
            c.mDeviceToAbsoluteTracking = {{{1, 0, 0, float(controller_at[0])}, {0, 1, 0, float(controller_at[1])}, {0, 0, 1, float(controller_at[2])}}};
            c.bPoseIsValid = c.bDeviceIsConnected = true;
            c.eTrackingResult = vr::TrackingResult_Running_OK;
        }
    }
    void RequestRestart(const char*, const char*, const char*, const char*) override {}
    uint32_t GetFrameTimings(vr::Compositor_FrameTiming*, uint32_t) override { return 0; }
    void SetDisplayEyeToHead(uint32_t, const vr::HmdMatrix34_t&, const vr::HmdMatrix34_t&) override {}
    void SetDisplayProjectionRaw(uint32_t, const vr::HmdRect2_t&, const vr::HmdRect2_t&) override {}
    void SetRecommendedRenderTargetSize(uint32_t, uint32_t, uint32_t) override {}
};

class Input : public vr::IVRDriverInput {
public:
    vr::EVRInputError CreateBooleanComponent(vr::PropertyContainerHandle_t, const char*, vr::VRInputComponentHandle_t*) override { return vr::VRInputError_None; }
    vr::EVRInputError UpdateBooleanComponent(vr::VRInputComponentHandle_t, bool, double) override { return vr::VRInputError_None; }
    vr::EVRInputError CreateScalarComponent(vr::PropertyContainerHandle_t, const char*, vr::VRInputComponentHandle_t*, vr::EVRScalarType, vr::EVRScalarUnits) override { return vr::VRInputError_None; }
    vr::EVRInputError UpdateScalarComponent(vr::VRInputComponentHandle_t, float, double) override { return vr::VRInputError_None; }
    vr::EVRInputError CreateHapticComponent(vr::PropertyContainerHandle_t, const char*, vr::VRInputComponentHandle_t*) override { return vr::VRInputError_None; }
    vr::EVRInputError CreateSkeletonComponent(vr::PropertyContainerHandle_t container, const char* name, const char* path, const char* base,
                                              vr::EVRSkeletalTrackingLevel level, const vr::VRBoneTransform_t*, uint32_t,
                                              vr::VRInputComponentHandle_t* handle) override {
        std::lock_guard<std::mutex> lock(mutex);
        const vr::VRInputComponentHandle_t h = 100 + container;
        *handle = h;
        skeletons[h].device = int(container - 1);
        if (size_t(container - 1) < devices.size()) devices[size_t(container - 1)].skeleton = h;
        std::printf("  skeleton component %s %s base %s level %d\n", name, path, base, int(level));
        return vr::VRInputError_None;
    }
    vr::EVRInputError UpdateSkeletonComponent(vr::VRInputComponentHandle_t component, vr::EVRSkeletalMotionRange, const vr::VRBoneTransform_t* bones, uint32_t count) override {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = skeletons.find(component);
        if (it == skeletons.end() || count != 31) return vr::VRInputError_InvalidSkeleton;
        ++it->second.updates;
        std::copy(bones, bones + 31, it->second.bones.begin());
        return vr::VRInputError_None;
    }
};

Settings settings;
Properties properties;
DriverLog log_interface;
Host host;
Input input;

class Context : public vr::IVRDriverContext {
public:
    void* GetGenericInterface(const char* version, vr::EVRInitError* error) override {
        if (error) *error = vr::VRInitError_None;
        if (!std::strcmp(version, vr::IVRSettings_Version)) return &settings;
        if (!std::strcmp(version, vr::IVRProperties_Version)) return &properties;
        if (!std::strcmp(version, vr::IVRDriverLog_Version)) return &log_interface;
        if (!std::strcmp(version, vr::IVRServerDriverHost_Version)) return &host;
        if (!std::strcmp(version, vr::IVRDriverInput_Version)) return &input;
        // InitServerDriverContext only checks that these exist; the driver never calls them.
        if (!std::strcmp(version, vr::IVRDriverManager_Version) || !std::strcmp(version, vr::IVRResources_Version)) return &unused;
        if (error) *error = vr::VRInitError_Init_InterfaceNotFound;
        return nullptr;
    }
    vr::DriverHandle_t GetDriverHandle() override { return 1; }
    char unused = 0;
};
Context context;
}  // namespace harness

int main(int argc, char** argv) {
    using namespace harness;
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s DRIVER.so RECORDING.raw [--harness-loops N] [--harness-rate-hz HZ] "
                             "DRIVER-OPTIONS... (include --fifo PATH)\n", argv[0]);
        return 2;
    }
    std::string fifo = "/tmp/frame-nir-hands/pairs.fifo";
    double idle = 3;
    double rate_hz = 0;
    int loops = 4;
    bool dsp = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--harness-loops" && i + 1 < argc) { loops = std::max(1, std::atoi(argv[++i])); continue; }
        if (a == "--harness-rate-hz") {
            char* end = nullptr;
            if (i + 1 < argc) {
                const char* value = argv[++i];
                rate_hz = std::strtod(value, &end);
                if (end != value && !*end && std::isfinite(rate_hz) && rate_hz > 0) continue;
            }
            std::fprintf(stderr, "--harness-rate-hz requires a positive finite rate\n");
            return 2;
        }
        arguments += (arguments.empty() ? "" : " ") + std::string("\"") + a + "\"";
        if (a == "--fifo" && i + 1 < argc) fifo = argv[i + 1];
        if (a == "--idle-close-seconds" && i + 1 < argc) idle = std::stod(argv[i + 1]);
        if (a == "--qnn16-dir" && i + 1 < argc) dsp = true;
    }
    // Head: yaw 20 degrees, 1.6 m up, 0.3 m along x.
    const double yaw = 20 * 3.141592653589793 / 180;
    head = {{{float(std::cos(yaw)), 0, float(std::sin(yaw)), 0.3f}, {0, 1, 0, 1.6f}, {float(-std::sin(yaw)), 0, float(std::cos(yaw)), 0}}};

    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    using Factory = void* (*)(const char*, int*);
    auto factory = reinterpret_cast<Factory>(dlsym(library, "HmdDriverFactory"));
    if (!factory) { std::fprintf(stderr, "no HmdDriverFactory\n"); return 1; }
    int code = 0;
    auto* provider = static_cast<vr::IServerTrackedDeviceProvider*>(factory(vr::IServerTrackedDeviceProvider_Version, &code));
    if (!provider) { std::fprintf(stderr, "factory returned null (%d)\n", code); return 1; }
    int failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
        failures += !ok;
    };
    const auto init = provider->Init(&context);
    expect(init == vr::VRInitError_None, "Init");
    if (init != vr::VRInitError_None) return 1;
    {
        std::lock_guard<std::mutex> lock(mutex);
        expect(devices.size() == 2, "two hand devices added");
    }
    for (uint32_t i = 0; i < devices.size(); ++i) devices[i].driver->Activate(i);
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& d : devices) {
            expect(d.skeleton != 0, d.serial + " has a skeleton component");
            expect(d.strings[vr::Prop_InputProfilePath_String] == "{frame_nir_hands}/input/frame_nir_hand_profile.json", d.serial + " input profile");
            const int role = d.ints[vr::Prop_ControllerRoleHint_Int32];
            expect(role == (d.serial.find("right") != std::string::npos ? vr::TrackedControllerRole_RightHand : vr::TrackedControllerRole_LeftHand),
                   d.serial + " role hint");
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& d : devices) expect(!d.last.deviceIsConnected && !d.last.poseIsValid, d.serial + " disconnected before the stream");
    }

    // Restamp each pair as live, keeping the recorded offset between the two cameras.
    std::atomic<uint64_t> written{0};
    std::atomic<bool> fed{false};
    std::thread feeder([&] {
        struct Done { std::atomic<bool>& flag; ~Done() { flag = true; } } done_flag{fed};
        const int out = ::open(fifo.c_str(), O_WRONLY | O_CLOEXEC);  // blocks until the driver reads
        if (out < 0) { std::perror("open fifo"); return; }
        constexpr size_t pixels = size_t(2) * 1056 * 1024;
        std::vector<char> pair(32 + pixels);
        int64_t first_rec = 0, last_rec = 0, loop_offset = 0;
        uint64_t first_now = 0;
        for (int loop = 0; loop < loops; ++loop) {
        std::ifstream in(argv[2], std::ios::binary);
        if (loop) loop_offset += last_rec - first_rec + 33000000;
        while (in.read(pair.data(), std::streamsize(pair.size()))) {
            int64_t left, right;
            std::memcpy(&left, pair.data() + 8, 8);
            std::memcpy(&right, pair.data() + 16, 8);
            if (!first_rec) { first_rec = left; first_now = monotonic(CLOCK_MONOTONIC_RAW); }
            last_rec = left;
            const uint64_t due = first_now + (rate_hz ? uint64_t(std::llround(double(written.load()) * 1e9 / rate_hz))
                                                     : uint64_t(loop_offset + left - first_rec));
            while (monotonic(CLOCK_MONOTONIC_RAW) < due) std::this_thread::sleep_for(std::chrono::microseconds(500));
            const int64_t now = int64_t(monotonic(CLOCK_MONOTONIC_RAW)) - 1000000, skew = right - left;
            std::memcpy(pair.data() + 8, &now, 8);
            const int64_t now_right = now + skew;
            std::memcpy(pair.data() + 16, &now_right, 8);
            size_t done = 0;
            while (done < pair.size()) {
                const auto n = ::write(out, pair.data() + done, pair.size() - done);
                if (n <= 0) { ::close(out); return; }
                done += size_t(n);
            }
            ++written;
        }
        }
        ::close(out);
    });

    // Sample the published skeletons while the stream runs.
    std::vector<double> wrist_to_knuckle, distance, forward;
    uint64_t sampled = 0;
    bool reached_connected = false;
    // Controller handoff: 0 waiting, 1 controller at a palm, 2 controller moved away, 3 done.
    int handoff = 0, handoff_device = -1;
    bool yielded = false, retaken = false;
    std::chrono::steady_clock::time_point handoff_at;
    const auto stream_start = std::chrono::steady_clock::now();
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (fed || std::chrono::steady_clock::now() - stream_start > std::chrono::seconds(120)) break;
        std::lock_guard<std::mutex> lock(mutex);
        const auto t = std::chrono::steady_clock::now();
        if (handoff == 0 && t - stream_start > std::chrono::seconds(2)) {
            for (size_t i = 0; i < devices.size() && handoff_device < 0; ++i)
                if (devices[i].last.poseIsValid && devices[i].last.deviceIsConnected) handoff_device = int(i);
            if (handoff_device >= 0) {
                const auto& p = devices[size_t(handoff_device)].last.vecPosition;
                controller_at = {p[0] + 0.03, p[1], p[2]};
                controller_on = true;
                handoff = 1;
                handoff_at = t;
            }
        } else if (handoff == 1) {
            yielded = yielded || !devices[size_t(handoff_device)].last.deviceIsConnected;
            if (yielded || t - handoff_at > std::chrono::milliseconds(500)) {
                controller_at = {controller_at[0] + 5, controller_at[1], controller_at[2]};
                handoff = 2;
                handoff_at = t;
            }
        } else if (handoff == 2) {
            retaken = retaken || devices[size_t(handoff_device)].last.deviceIsConnected;
            if (retaken || t - handoff_at > std::chrono::seconds(3)) { controller_on = false; handoff = 3; }
        }
        for (auto& d : devices) {
            reached_connected = reached_connected || d.last.deviceIsConnected;
            if (!d.last.poseIsValid) continue;
            const auto& s = skeletons[d.skeleton];
            const bool right = d.serial.find("right") != std::string::npos;
            SteamVrSkeleton sk;
            const auto& q = d.last.qRotation;
            sk.device = {matFromQuat({q.x, q.y, q.z, q.w}), {d.last.vecPosition[0], d.last.vecPosition[1], d.last.vecPosition[2]}};
            for (size_t b = 0; b < 31; ++b) {
                const auto& t = s.bones[b];
                sk.bones[b] = {matFromQuat({t.orientation.x, t.orientation.y, t.orientation.z, t.orientation.w}),
                               {t.position.v[0], t.position.v[1], t.position.v[2]}};
            }
            const auto xr = xrFromSteamVrSkeleton(sk, right);
            wrist_to_knuckle.push_back(norm(sub(xr[MiddleMetacarpal + 1].position, xr[Wrist].position)));
            // Back into the head frame.
            const Vec3 rel = sub(xr[Palm].position, {head.m[0][3], head.m[1][3], head.m[2][3]});
            const Vec3 in_head{head.m[0][0] * rel[0] + head.m[1][0] * rel[1] + head.m[2][0] * rel[2],
                               head.m[0][1] * rel[0] + head.m[1][1] * rel[1] + head.m[2][1] * rel[2],
                               head.m[0][2] * rel[0] + head.m[1][2] * rel[1] + head.m[2][2] * rel[2]};
            distance.push_back(norm(in_head));
            forward.push_back(-in_head[2]);
            ++sampled;
        }
    }
    if (feeder.joinable()) feeder.join();
    std::printf("fed %llu pairs\n", (unsigned long long)written.load());
    expect(reached_connected, "devices connected while pairs arrive");
    expect(handoff >= 2, "a tracked hand to put the fake controller at");
    expect(yielded, "hand gave its role back with a controller 3 cm from the palm");
    expect(retaken, "hand took the role again after the controller moved 5 m away");
    uint64_t valid = 0, skeleton_updates = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& d : devices) {
            std::printf("%s: %llu pose updates, %llu valid\n", d.serial.c_str(), (unsigned long long)d.poses, (unsigned long long)d.valid);
            valid += d.valid;
            skeleton_updates += skeletons[d.skeleton].updates;
        }
    }
    expect(valid > 0 && skeleton_updates > 0, "valid hand poses and skeleton updates were published");
    auto range = [](std::vector<double> v) {
        if (v.empty()) return std::string("none");
        std::sort(v.begin(), v.end());
        char t[96];
        std::snprintf(t, sizeof t, "p5 %.3f p50 %.3f p95 %.3f (n %zu)", v[v.size() / 20], v[v.size() / 2], v[v.size() * 19 / 20], v.size());
        return std::string(t);
    };
    std::printf("wrist->middle knuckle m: %s\npalm distance from head m: %s\npalm forward of head m: %s\n",
                range(wrist_to_knuckle).c_str(), range(distance).c_str(), range(forward).c_str());
    if (!wrist_to_knuckle.empty()) {
        std::sort(wrist_to_knuckle.begin(), wrist_to_knuckle.end());
        std::sort(forward.begin(), forward.end());
        const double k = wrist_to_knuckle[wrist_to_knuckle.size() / 2], f = forward[forward.size() / 2];
        expect(k > 0.05 && k < 0.13, "hand size plausible through the SteamVR skeleton");
        expect(f > 0.1 && f < 1.0, "hands in front of the head after world locking");
    }
    // The stream has ended: the devices disconnect after idle-close and the session closes.
    std::this_thread::sleep_for(std::chrono::milliseconds(int(idle * 1000) + 1500));
    {
        std::unique_lock<std::mutex> lock(mutex);
        for (auto& d : devices) expect(!d.last.deviceIsConnected, d.serial + " disconnected after the stream");
        const auto closed = [] {
            for (const auto& line : logs)
                if (line.find("inference session closed (no pairs)") != std::string::npos) return true;
            return false;
        };
        // DSP close also waits for the stock eye client to restart and stay running.
        expect(dsp ? log_ready.wait_for(lock, std::chrono::seconds(3), closed) : closed(),
               "inference session closed when pairs stopped");
    }
    const auto t0 = std::chrono::steady_clock::now();
    provider->Cleanup();
    std::printf("Cleanup took %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
