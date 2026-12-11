#include "ir_model_depth_worker.hpp"

#include "belice_emitter.hpp"
#include "calibration.hpp"
#include "cloud_worker.hpp"
#include "ir_dot_background.hpp"
#include "ir_dot_correct.hpp"
#include "ir_dot_memory.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ir_pair_capture.hpp"
#include "ir_row_alignment.hpp"
#include "model_depth_pipeline.hpp"
#include "nirhands/geometry.hpp"
#include "tsdf_volume.hpp"
#include "yaw_scan.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>

namespace FrameSpatialCloud {
namespace {
using namespace FrameSpatial;
using nirhands::Mat3;
using Clock = std::chrono::steady_clock;
constexpr size_t kRectPixels = size_t(RECT_WIDTH) * RECT_HEIGHT;

std::string setting(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

double degrees(const char* name, const char* fallback) {
    const auto input = setting(name, fallback);
    if (input.empty()) throw std::invalid_argument(std::string("missing ") + name);
    size_t parsed = 0;
    const double value = std::stod(input, &parsed);
    if (parsed != input.size() || !std::isfinite(value))
        throw std::invalid_argument(std::string("invalid ") + name);
    return value;
}

Mat3 rotateYaw(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {{c, 0, s, 0, 1, 0, -s, 0, c}};
}

Mat3 rotatePitch(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {{1, 0, 0, 0, c, -s, 0, s, c}};
}

Mat3 rotateRoll(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {{c, -s, 0, s, c, 0, 0, 0, 1}};
}

struct IrModelGeometry {
    YawScanCalibration calibration;
    MotionYaw::detail::Map left, right;
    ModelSphericalMap pinhole;
    IrRightAngles scan;  // the right camera's angles from the startup scan

    // The right camera's rectification for the given angles.
    void aimRight(const IrRightAngles& angles) {
        constexpr double radians = MotionYaw::kPi / 180.;
        const auto& p = calibration.problem;
        const auto corrected = Mat3{p.rect0RR} * rotateRoll(-kYawScanAssumedRollDegrees * radians)
                             * rotatePitch(angles.pitch * radians) * rotateYaw(angles.yaw * radians)
                             * rotateRoll(angles.roll * radians);
        right = MotionYaw::detail::buildLensMap(IrKBSplineProjector(p.rightIntr), p.rightIntr, corrected.m, p.kHi);
    }

    IrModelGeometry() : calibration(loadYawScanCalibration(
        setting("IR_CALIB", "/persist/xrservice.json"),
        setting("IR_DEVICE_CONFIG", "/persist/device_config.json"))) {
        const auto& p = calibration.problem;
        scan = {degrees("IR_ROLL_DEG", "0.4"), 0., degrees("IR_YAW_DEG", "")};
        left = MotionYaw::detail::buildLensMap(IrKBSplineProjector(p.leftIntr), p.leftIntr, p.rect0RL, p.kHi);
        aimRight(scan);
        pinhole = modelSphericalMap(float(2 * p.kHi), float(p.baseline), RECT_WIDTH, RECT_HEIGHT,
                                    RECT_FOCAL, RECT_CX, RECT_CY);
    }
};

// Rectified onto the calibration grid; 0 marks pixels outside the lens.
std::vector<uint8_t> rectifyHigh(const MotionYaw::detail::Remapped& high) {
    std::vector<uint8_t> out(high.image.size());
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = high.ok[i] ? uint8_t(std::lround(std::clamp(float(high.image[i]), 1.f, 255.f))) : 0;
    return out;
}

// The calibration grid has twice the model's angular resolution. The four
// samples straddle the model pixel centre and preserve the uint8 input scale.
void toModel(const std::vector<uint8_t>& raw, const MotionYaw::detail::Map& map,
             std::vector<uint8_t>& spherical, std::vector<uint8_t>& rectified,
             const ModelSphericalMap& pinhole, std::vector<uint8_t>& highImage) {
    const auto high = MotionYaw::detail::remapRaw(raw, map);
    highImage = rectifyHigh(high);
    const int stride = MotionYaw::kWidth;
    for (int y = 0; y < MODEL_HEIGHT; ++y)
        for (int x = 0; x < MODEL_WIDTH; ++x) {
            const int i = (2 * y) * stride + 2 * x;
            const int j = i + stride;
            spherical[y * MODEL_WIDTH + x] = high.ok[i] && high.ok[i+1] && high.ok[j] && high.ok[j+1]
                ? uint8_t(std::lround(.25f * (high.image[i] + high.image[i+1] + high.image[j] + high.image[j+1])))
                : 0;
        }
    for (size_t i = 0; i < rectified.size(); ++i) {
        const int index = pinhole.modelIndex[i];
        rectified[i] = index >= 0 ? spherical[index] : 0;
    }
}

// The recorder's 10 ms pulse targets the next long exposure. An exposure
// delayed past its scheduled window is dropped before the emitter is armed.
// reference receives the unlit long exposure one period before the lit one.
bool captureLitPair(IrPairCapture& capture, BeliceEmitter& emitter,
                    Clock::time_point& nextPulse, std::chrono::milliseconds interval,
                    IrPairCapture::Pair& reference, IrPairCapture::Pair& pair) {
    constexpr int64_t periodNs = 33333333;
    constexpr int64_t leadNs = 8000000;
    constexpr auto pulse = std::chrono::milliseconds(10);
    // Exposures that keep arriving too late to pulse for must not hold the caller here.
    const auto giveUp = Clock::now() + std::chrono::milliseconds(500);
    while (gRunning.load() && Clock::now() < giveUp) {
        if (!capture.grab(reference, 100, false)) return false;
        if (Clock::now() < nextPulse) return false;
        const int64_t expected = reference.leftMonotonicNs + periodNs;
        const auto start = Clock::time_point(std::chrono::nanoseconds(expected - leadNs) - pulse/2);
        // Copied now, before its camera buffer is reused; the pulse window is checked after.
        if (Clock::now() >= start || !capture.fetchPixels(reference) || Clock::now() >= start) continue;
        std::this_thread::sleep_until(start);
        if (!gRunning.load()) return false;
        const auto command = Clock::now();
        if (command > start + std::chrono::milliseconds(2)) continue;
        nextPulse = command + interval;
        const bool armed = emitter.set(true, 5);
        if (armed) std::this_thread::sleep_until(command + pulse);
        bool off = emitter.set(false);
        for (int retry = 0; retry < 2 && !off; ++retry) off = emitter.set(false);
        if (!off) throw std::runtime_error("BELICE did not acknowledge off");
        if (!armed) throw std::runtime_error("BELICE did not acknowledge the pulse");
        const auto deadline = Clock::now() + std::chrono::milliseconds(100);
        while (gRunning.load() && Clock::now() < deadline) {
            if (!capture.grab(pair, 20, false) || pair.leftMonotonicNs < expected - leadNs) continue;
            return pair.leftMonotonicNs < expected + leadNs && capture.fetchPixels(pair);
        }
        return false;
    }
    return false;
}

template <class T>
void dump(const std::string& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(T)));
    if (!file) throw std::runtime_error("could not write " + path);
}

bool capturePose(const YawScanCalibration& calibration, int64_t ns, TsdfPose& pose) {
    if (ns <= 0 || !gConvertTimespecTime || !gLocateSpace) return false;
    const timespec time{ns / 1000000000, ns % 1000000000};
    XrTime xrTime;
    XrSpaceLocation location{};
    location.type = XR_TYPE_SPACE_LOCATION;
    constexpr auto tracked = XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT |
                             XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
    if (XR_FAILED(gConvertTimespecTime(gXrInstance, &time, &xrTime)) ||
        XR_FAILED(gLocateSpace(gViewSpace, gStageSpace, xrTime, &location)) ||
        (location.locationFlags & tracked) != tracked) return false;
    const auto& q = location.pose.orientation;
    const auto& t = location.pose.position;
    HeadPose head{};
    head.orientation = {q.x, q.y, q.z, q.w};
    head.position = {t.x, t.y, t.z};
    const auto ref = yawScanReference(calibration, ns, head);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) pose.rotation[row][col] = float(ref.R[3*row+col]);
        pose.translation[row] = float(ref.t[row]);
    }
    return true;
}
}  // namespace

bool irModelDepthWorker(bool emitterOn) {
    try {
        auto geometry = IrModelGeometry();
        const double offsetMs = degrees("FRAME_IR_EXPOSURE_OFFSET_MS", "12");
        if (std::abs(offsetMs) >= 1000.) throw std::invalid_argument("invalid FRAME_IR_EXPOSURE_OFFSET_MS");
        const int64_t exposureOffset = std::llround(1e6 * offsetMs);
        IrPairCapture capture;
        if (!capture.initialize()) throw std::runtime_error(capture.lastError());
        BeliceEmitter emitter;
        if (emitterOn && !emitter.open()) throw std::runtime_error("BELICE emitter unavailable");
        ModelDepthPipeline model;
        if (!model.initialize()) throw std::runtime_error(model.lastError());
        std::cout << "[IR Model] Live left/right tracking cameras, baseline "
                  << geometry.pinhole.baseline * 1000 << " mm, BELICE="
                  << (emitterOn ? "synchronized pulses" : "off") << std::endl;

        TsdfVolume tsdf;
        std::vector<uint8_t> left(MODEL_WIDTH * MODEL_HEIGHT), right(left.size());
        std::vector<uint8_t> leftRect(kRectPixels), rightRect(kRectPixels);
        std::vector<float> depth;
        std::vector<PointVertex> mesh;
        IrPairCapture::Pair pair, reference;
        uint32_t frames = 0;
        size_t triangles = 0;
        auto lastFrame = Clock::now();
        Clock::time_point nextPulse{};
        uint32_t litFrames = 0, reportedFrames = 0;
        auto reported = Clock::now();
        // A plain surface gives an unlit pair nothing to match, so with the emitter on
        // only lit frames are fused unless FRAME_IR_FUSE_UNLIT=1.
        const bool correctDots = emitterOn && setting("FRAME_IR_DOT_CORRECT", "1") == "1";
        const bool fuseUnlit = !correctDots || setting("FRAME_IR_FUSE_UNLIT", "0") == "1";
        // Unlit frames that would not be fused are not processed at all.
        const bool litOnly = !fuseUnlit;
        // The emitter's duty is set here, not by how fast processing happens to be.
        const std::chrono::milliseconds pulseInterval(
            std::max(150, std::atoi(setting("FRAME_IR_PULSE_INTERVAL_MS", "320").c_str())));
        const uint32_t meshEvery = litOnly ? 1 : emitterOn ? 2 : 5;
#ifdef _OPENMP
        omp_set_num_threads(4);  // one team size for correction and fusion; switching is slow
#endif
        double rectifyMs = 0, modelMs = 0, fuseMs = 0;
        auto since = [](Clock::time_point begin) {
            return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        };
        IrDotCorrectConfig dotConfig;
        dotConfig.stepRadians = geometry.pinhole.step;
        dotConfig.offsetPx = float(degrees("FRAME_IR_DOT_OFFSET_PX", "0.75"));
        const int maxUncertainty = std::clamp(std::atoi(setting("FRAME_DEPTH_UNCERTAINTY_MAX", "89").c_str()), 1, 256);
        IrDotCorrectResult dots;
        const bool subtractUnlit = correctDots && setting("FRAME_IR_DOT_SUBTRACT", "1") == "1";
        std::vector<uint8_t> dotLeft, dotRight;
        uint32_t subtracted = 0;
        const bool trackRows = correctDots && setting("FRAME_IR_ROW_TRACK", "0") == "1";
        IrRowAlignment alignment;
        IrRightAngles aimed = geometry.scan;
        const std::string rowField = setting("FRAME_IR_ROW_FIELD", "");  // this headset's, optional
        if (trackRows && !rowField.empty()) alignment.setField(IrRowField::load(rowField));
        MotionYaw::detail::Remapped referenceLeft, referenceRight;
        const bool rememberDots = correctDots && setting("FRAME_IR_DOT_MEMORY", "1") == "1";
        IrDotMemory dotMemory(geometry.pinhole.step, geometry.pinhole.baseline);
        std::vector<float> known;
        ModelSphericalWorkspace workspace;
        std::vector<uint8_t> highLeft, highRight;
        std::vector<float> confidence;
        double correctMs = 0, replaced = 0;
        const std::string dumpDir = setting("FRAME_IR_DUMP_DIR", "");  // an existing directory
        float dotSum[2] = {0, 0};
        uint32_t dotCount[2] = {0, 0};
        while (gRunning.load()) {
            const bool lit = litOnly || (emitterOn && frames % 2 == 0);
            const bool grabbed = lit
                ? captureLitPair(capture, emitter, nextPulse, pulseInterval, reference, pair)
                : capture.grab(pair, 100);
            if (!grabbed) {
                if (Clock::now() - lastFrame > std::chrono::seconds(5))
                    throw std::runtime_error("no new IR stereo pair: " + capture.lastError());
                continue;
            }
            TsdfPose pose;
            if (!capturePose(geometry.calibration, pair.leftMonotonicNs - exposureOffset, pose)) {
                if (Clock::now() - lastFrame > std::chrono::seconds(5))
                    throw std::runtime_error("no tracked head pose at the IR exposure");
                continue;
            }
            auto stage = Clock::now();
            toModel(pair.left, geometry.left, left, leftRect, geometry.pinhole, highLeft);
            toModel(pair.right, geometry.right, right, rightRect, geometry.pinhole, highRight);
            rectifyMs += since(stage);
            stage = Clock::now();
            if (!model.process(leftRect, rightRect, depth, {}, &left, &right, geometry.pinhole.step,
                               nullptr, geometry.pinhole.baseline))
                throw std::runtime_error(model.lastError());
            if (!gRunning.load()) break;
            modelMs += since(stage);
            confidence = model.lastConfidence();
            const bool sample = !dumpDir.empty() && (litOnly ? frames % 4 == 0 : frames % 8 < 2) &&
                                frames < (litOnly ? 2000u : 4000u);
            TsdfPose referencePose;
            const bool haveReference = lit && capturePose(geometry.calibration,
                reference.leftMonotonicNs - exposureOffset, referencePose);
            std::vector<float> modelDisparity;  // before correction, for samples
            if (lit && correctDots) {
                const auto begin = Clock::now();
                auto disparity = model.lastDisparity();
                auto uncertainty = model.lastUncertainty();
                float rotation[9], referenceRotation[9];
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col) {
                        rotation[3 * row + col] = pose.rotation[row][col];
                        referenceRotation[3 * row + col] = referencePose.rotation[row][col];
                    }
                if (rememberDots) dotMemory.render(rotation, pose.translation, known);
                if (sample) modelDisparity = disparity;
                const auto* remembered = rememberDots ? &known : nullptr;
                if (haveReference && (subtractUnlit || trackRows)) {
                    referenceLeft = MotionYaw::detail::remapRaw(reference.left, geometry.left);
                    referenceRight = MotionYaw::detail::remapRaw(reference.right, geometry.right);
                    // Before the correction overwrites disparity, which only bounds the search.
                    if (trackRows)
                        alignment.add(referenceLeft, referenceRight, disparity, aimed, geometry.calibration.problem.kHi);
                }
                if (subtractUnlit && haveReference) {
                    auto subtract = [&](const MotionYaw::detail::Remapped& unlit,
                                        const std::vector<uint8_t>& high, bool rightEye, std::vector<uint8_t>& out) {
                        irDotSubtractBackground(high, rectifyHigh(unlit), disparity,
                            geometry.pinhole.step, geometry.pinhole.baseline, rightEye, rotation, pose.translation,
                            referenceRotation, referencePose.translation, out);
                    };
                    subtract(referenceLeft, highLeft, false, dotLeft);
                    subtract(referenceRight, highRight, true, dotRight);
                    irDotCorrect(dotLeft, dotRight, disparity, dotConfig, dots, remembered, &highLeft);
                    ++subtracted;
                } else {
                    irDotCorrect(highLeft, highRight, disparity, dotConfig, dots, remembered);
                }
                if (rememberDots) dotMemory.add(disparity, dots.corrected, rotation, pose.translation);
                for (size_t i = 0; i < uncertainty.size(); ++i)
                    if (dots.corrected[i]) uncertainty[i] = 0;
                modelSphericalPostprocess(disparity, uncertainty, geometry.pinhole, maxUncertainty,
                                          workspace, depth, confidence);
                correctMs += since(begin);
                replaced += double(dots.replaced) / double(disparity.size());
            }
            stage = Clock::now();
            if (lit || fuseUnlit)
                tsdf.integrate(depth.data(), leftRect.data(), RECT_WIDTH, RECT_HEIGHT, RECT_FOCAL,
                               RECT_CX, RECT_CY, pose, confidence.data());
            fuseMs += since(stage);
            dotSum[lit] += IrPairCapture::dotScore(pair.left);
            ++dotCount[lit];
            if (haveReference) {
                dotSum[0] += IrPairCapture::dotScore(reference.left);
                ++dotCount[0];
            }
            // Samples for offline analysis: the pair, and for a lit one the unlit pair
            // before it, the model's own disparity and what the correction did.
            if (sample) {
                const std::string number = dumpDir + "/" + std::to_string(frames);
                const std::string base = number + (lit ? "-lit" : "-unlit");
                auto savePose = [&](const char* name, const IrPairCapture::Pair& raw, const TsdfPose& at) {
                    std::ofstream poses(dumpDir + "/" + name, std::ios::app);
                    poses << frames << ',' << lit << ',' << raw.leftMonotonicNs << std::setprecision(9);
                    for (int row = 0; row < 3; ++row)
                        for (int col = 0; col < 3; ++col) poses << ',' << at.rotation[row][col];
                    for (int row = 0; row < 3; ++row) poses << ',' << at.translation[row];
                    poses << '\n';
                    if (!poses) throw std::runtime_error("could not write dump poses");
                };
                dump(base + "-left.raw", pair.left);
                dump(base + "-right.raw", pair.right);
                dump(base + "-model-left.raw", left);
                dump(base + "-model-right.raw", right);
                dump(base + "-depth.f32", depth);
                savePose("poses.csv", pair, pose);
                if (haveReference) {
                    dump(number + "-ref-left.raw", reference.left);
                    dump(number + "-ref-right.raw", reference.right);
                    savePose("ref-poses.csv", reference, referencePose);
                }
                if (trackRows) {
                    std::ofstream angles(dumpDir + "/alignment.csv", std::ios::app);  // as used for this frame
                    angles << frames << ',' << aimed.roll << ',' << aimed.pitch << ',' << aimed.yaw << '\n';
                    if (!angles) throw std::runtime_error("could not write dump alignment");
                }
                if (!modelDisparity.empty()) {
                    dump(base + "-model-disp.f32", modelDisparity);
                    dump(base + "-corrected.u8", dots.corrected);
                    if (rememberDots) dump(base + "-known.f32", known);
                }
            }
            // The new map takes effect from the next pair.
            if (trackRows && alignment.update(aimed, geometry.scan)) geometry.aimRight(aimed);
            ++frames;
            litFrames += lit;
            lastFrame = Clock::now();
            stage = Clock::now();
            if (frames == 1 || frames % meshEvery == 0) {
                tsdf.extractMeshAs(mesh, 480000, pose.translation, [](const TsdfVertex& v) {
                    const auto gray = uint32_t(std::clamp(int(v.luma), 0, 255));
                    return PointVertex{v.x, v.y, v.z, 0xff000000u | gray*0x010101u, 0.f};
                });
                triangles = mesh.size() / 3;
                {
                    std::lock_guard<std::mutex> lock(gCloudMutex);
                    gCloud.swap(mesh);
                    gCloudRevision.fetch_add(1);
                }
                gStablePoints.store(uint32_t(triangles));
                gCloudTime.store(pair.leftMonotonicNs * 1e-9);
            }
            fuseMs += since(stage);
            if (frames == 1 || frames - reportedFrames >= 30) {
                const double seconds = std::chrono::duration<double>(Clock::now() - reported).count();
                std::cout << "[IR Model] frame=" << frames << " (lit " << litFrames << "), inference="
                          << model.lastComputeMs() << " ms, depth rate=" << (frames - reportedFrames) / seconds
                          << " Hz, triangles=" << triangles
                          << ", dot score lit=" << dotSum[1] / std::max(1u, dotCount[1])
                          << " unlit=" << dotSum[0] / std::max(1u, dotCount[0]);
                if (trackRows)
                    std::cout << ", right camera yaw " << aimed.yaw << " (scan " << geometry.scan.yaw << ") roll "
                              << aimed.roll << " pitch " << aimed.pitch << " from " << alignment.matches() << " matches";
                if (subtractUnlit) std::cout << ", unlit subtracted on " << subtracted << " frames";
                if (correctDots)
                    std::cout << ", dot correction " << correctMs / std::max(1u, dotCount[1]) << " ms on "
                              << 100 * replaced / std::max(1u, dotCount[1]) << "% of pixels, " << dotMemory.size()
                              << " remembered points";
                const double per = std::max(1u, frames - reportedFrames);
                std::cout << "; per frame: rectify " << rectifyMs / per << ", model " << modelMs / per
                          << ", fuse " << fuseMs / per << " ms" << std::endl;
                rectifyMs = modelMs = fuseMs = 0;
                correctMs = replaced = 0;
                dotSum[0] = dotSum[1] = 0;
                dotCount[0] = dotCount[1] = 0;
                reportedFrames = frames;
                reported = Clock::now();
            }
            gDepthFrames.store(frames);
            gStereoMs.store(model.lastComputeMs());
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IR Model] " << e.what() << std::endl;
        gRunning.store(false);
        return false;
    }
}
}  // namespace FrameSpatialCloud
