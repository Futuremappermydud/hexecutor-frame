#pragma once
// Stereo NIR hand tracking engine: FRNIR001 pair stream -> nirhands::Pipeline (CDSP QNN16 programs or ONNX Runtime)
// -> world-locked joints and display-time predictors. Hosted by the SteamVR driver (driver_frame_nir_hands), which
// publishes the hands to OpenXR through XR_EXT_hand_tracking.
//
// The stream comes from a FIFO the engine creates; the root capture helper (stream_nir_pairs --raw) or
// pace_nir_pairs.py writes into it. The inference session (and the CDSP session in QNN16 mode) opens when pairs start
// arriving and closes after `idle_close_seconds` without pairs, so the DSP is held only while a capture runs.

#include "hand_pose_predictor.hpp"
#include "hexecutor/executor.hpp"
#include "nirhands/pipeline.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nir_hand_engine {

struct Options {
    std::string models, qnn16_dir;
    std::string xrservice = "/persist/xrservice.json", device = "/persist/device_config.json";
    std::string fifo = "/tmp/frame-nir-hands/pairs.fifo";
    hexecutor::Artifacts artifacts;
    int threads = 2;              // ORT threads per keypoint session
    int cpu_detector_threads = 0; // with qnn16_dir: run the detector on ORT independently of keypoints
    bool hybrid = false;          // with qnn16_dir: second hand and detector on ORT
    double npu_budget_ms = 0;     // hybrid: Models::set_npu_fallback
    int fallback_threads = 2;     // hybrid: ORT session for DSP-busy fallback
    double max_wake_seconds = 1.0;
    nirhands::TrackerConfig tracker;
    bool head_frame_smoothing = false;  // A/B: One-Euro filter in the head frame
    bool defer_detector = true;         // async DSP detector runs after the step publishes
    bool prefer_fresh_pairs = false;    // after a long tracking step, skip one pair if it waited in the queue
    bool predict = true;                // fit AdaptiveRigidPredictor per track for display-time prediction
    double exposure_offset_ms = 12;     // FRNIR001 stamps are end of readout; mid-exposure is this much earlier
    double idle_close_seconds = 3;      // close the inference session after this long without pairs
    int timing_every = 300;             // log a [timing] line every N results (0: never)
};

// Parses the former frame_nir_hand_viewer pipeline flags (see usage()). Throws std::runtime_error. `extra` gets each
// flag the engine does not know, with a function that takes the flag's value; it returns false to reject the flag.
Options parse_options(const std::vector<std::string>& args);
Options parse_options(const std::vector<std::string>& args,
                      const std::function<bool(const std::string&, const std::function<std::string()>&)>& extra);
std::string usage();

struct Hand {
    int track = -1;
    bool right = false;
    bool world_locked = false;  // joints are in the head-pose world frame at capture time (false: head frame)
    bool stereo = false;        // true when both stereo cameras observed the hand
    int age = 0;                // advances only when pipeline accepts fresh joints
    std::array<hand_prediction::Vec3, 21> joints{};      // pipeline's smoothed joints, metres
    std::array<hand_prediction::Vec3, 21> raw_joints{};  // pre-OneEuro joints (world or head frame), metres
    // Fitted on raw world joints; time base CLOCK_MONOTONIC ns. Null when prediction is off or not world-locked.
    std::shared_ptr<const hand_prediction::AdaptiveRigidPredictor> predictor;
};

// One published result. Times are CLOCK_MONOTONIC ns.
struct Snapshot {
    uint64_t seq = 0;
    uint64_t exposure_ns = 0;  // estimated mid-exposure (0: unknown)
    uint64_t arrived_ns = 0, start_ns = 0, publish_ns = 0;
    std::vector<Hand> hands;
};

struct Stats {
    uint64_t pairs = 0, replaced = 0, camera_gaps = 0, results = 0;
    bool streaming = false;     // a pair arrived within idle_close_seconds
    bool session_open = false;  // inference session (and DSP session) is open
    bool failed = false;        // an inference error stopped the engine; restart the host to recover
    std::string error;
};

// world_from_head at a CLOCK_MONOTONIC time (p_world = R p_head + t, head = OpenVR head frame). False when unknown.
using HeadPoseFn = std::function<bool(uint64_t monotonic_ns, nirhands::Pose& world_from_head)>;
using LogFn = std::function<void(const std::string&)>;

class Engine {
public:
    Engine(Options options, HeadPoseFn head_pose, LogFn log);
    ~Engine();  // stop()
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    // Creates the FIFO if missing and starts the reader and inference threads.
    void start();
    // Joins the threads and closes the inference session. Safe to call more than once.
    void stop();
    std::shared_ptr<const Snapshot> latest() const;
    // Blocks until a result newer than `seq` is published or `deadline_ns` (CLOCK_MONOTONIC) passes; true if newer.
    bool wait_newer(uint64_t seq, uint64_t deadline_ns) const;
    Stats stats() const;
    const Options& options() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

uint64_t monotonic_ns();

}  // namespace nir_hand_engine
