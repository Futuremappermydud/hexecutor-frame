#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hand_prediction { class AdaptiveRigidPredictor; }

struct HandSkeleton {
    // MediaPipe uses 21 joints; Mercury uses OpenXR's 26-joint order.
    std::array<std::array<float,3>,26> joints{};
    std::array<float,26> radii{};
    int joint_count = 21;
    bool right = false;
    std::shared_ptr<const hand_prediction::AdaptiveRigidPredictor> reprojection;
};

struct HandScene {
    std::vector<HandSkeleton> hands;
    // true: joints are in the OpenXR LOCAL space (world-locked at capture
    // time). false: joints are in head/VIEW space and follow the display pose.
    bool local_space = true;
    std::array<std::string, 3> hud{};
    std::array<uint8_t, 3> hud_color{110, 215, 255};
    double reprojection_max_seconds = 0.075;
    uint64_t reprojection_space = 0;
};

struct HeadPose {
    std::array<float,4> orientation{0,0,0,1};  // x, y, z, w
    std::array<float,3> position{};
    // OpenXR timestamp and LOCAL space generation for reprojection.
    int64_t xr_time = 0;
    uint64_t space_generation = 0;
};

// One OpenXR frame, on CLOCK_MONOTONIC nanoseconds (0 = unknown or not reached).
struct XrFrameTiming {
    uint64_t wait_ns = 0;     // xrWaitFrame returned
    uint64_t latch_ns = 0;    // the scene was taken for this frame (0: nothing was rendered)
    uint64_t display_ns = 0;  // predicted display time (needs XR_KHR_convert_timespec_time)
    uint64_t period_ns = 0;   // predicted display period
};

// 3D hand joints and bones in a transparent stereo projection layer over
// OpenXR alpha-blended passthrough.
class HandViewerXr {
public:
    HandViewerXr();
    ~HandViewerXr();
    // Display refresh rate to request when the session begins (XR_FB_display_refresh_rate): the supported rate
    // nearest to hz. 0, the default, keeps the runtime's choice. Call before initialize().
    void requestRefreshRate(float hz);
    // Test aid: draw and submit frames while the runtime says shouldRender is false (nobody wearing the headset), so
    // frame timing can be measured. Off by default.
    void renderWhenHidden(bool on);
    void initialize(const char* app_name = "Frame Hand Joints");
    bool pollEvents();
    bool active() const;
    bool capturePoseSupported() const;
    uint64_t referenceSpaceChanges() const;
    // Display refresh rate from the last predicted display period (0 before the first frame).
    float refreshRate() const;
    // Headset (VIEW) pose in LOCAL at a CLOCK_MONOTONIC time. Safe to call from
    // a worker thread while the render loop runs. False when unavailable.
    bool headPoseAt(uint64_t monotonic_ns, HeadPose& pose, bool require_tracked = false) const;
    // Late-latched frame: source is called once per rendered frame, after xrWaitFrame, xrBeginFrame and the
    // swapchain waits and just before the vertices are built, so the frame carries the newest scene available
    // then. The returned reference must stay valid until render returns.
    using SceneSource = std::function<const HandScene&(const XrFrameTiming&)>;
    XrFrameTiming render(const SceneSource& source);
    void render(const HandScene& scene);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
