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
    int track = -1;  // keys display-rate smoothing of reprojection between scenes
};

enum class HandRenderMode {
    Skeleton,
    SmoothMesh,
};

struct HandScene {
    std::vector<HandSkeleton> hands;
    // true: joints are in the OpenXR LOCAL space (world-locked at capture
    // time). false: joints are in head/VIEW space and follow the display pose.
    bool local_space = true;
    HandRenderMode render_mode = HandRenderMode::Skeleton;
    bool finger_collision = true;
    float mesh_fill_alpha = 0.28f;
    float mesh_outline_alpha = 0.85f;
    float mesh_outline_width_m = 0.0012f;
    std::array<std::string, 3> hud{};
    std::array<uint8_t, 3> hud_color{110, 215, 255};
    double reprojection_max_seconds = 0.100;
    double reprojection_smoothing_seconds = 0.020;  // decay of each new prediction's jump; 0 = off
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
    uint64_t submit_ns = 0;   // xrEndFrame returned
    uint64_t display_ns = 0;  // predicted display time (needs XR_KHR_convert_timespec_time)
    uint64_t period_ns = 0;   // predicted display period
    int64_t display_xr_time = 0;  // predicted display time as an XrTime (for XR_EXT_hand_tracking)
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
    // Sleep this long after xrWaitFrame returns before locating the views and hands (late latch). SteamVR releases
    // the frame ~6 ms before the vsync it composites on, and this app needs well under 1 ms, so a delay of a few ms
    // takes fresher poses for the same display time.
    void setLatchDelay(double ms);
    // Enable XR_EXT_hand_tracking (when the runtime offers it) and create left/right hand trackers. Call before
    // initialize(). SteamVR provides it from hand-role controllers' skeleton input, e.g. the frame_nir_hands driver.
    void enableHandTracking(bool on);
    bool handTrackingSupported() const;
    // Locates both hands' 26 XR_EXT_hand_tracking joints in LOCAL at an XrTime (normally
    // XrFrameTiming::display_xr_time) and appends the active ones to `hands` (joint_count 26, radii set). Render
    // thread only, e.g. inside a SceneSource. Returns the number of hands appended.
    int locateHands(int64_t xr_time, std::vector<HandSkeleton>& hands) const;
    // Optional: load converted MANO runtime meshes (mano_left.hmesh, mano_right.hmesh) from `dir`
    // before initialize(). Without this, built-in procedural Catmull-Clark smooth hand meshes are used.
    void loadManoMeshes(const std::string& dir);
    // Bind the right controller's A button. Call before initialize().
    void enableRightButton();
    // True once for each new press while the session has input focus. Render thread only.
    bool rightButtonPressed();
    void initialize(const char* app_name = "Frame Hand Joints");
    bool pollEvents();
    bool active() const;
    bool smoothMeshAvailable() const;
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
