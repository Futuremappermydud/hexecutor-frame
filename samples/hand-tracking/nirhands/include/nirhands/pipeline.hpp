// Native stereo NIR hand pipeline for the Steam Frame slam pair: detector -> stereo seeds ->
// keypoint network -> tracks -> One Euro smoothing. A port of samples/hand-tracking/tools/nirhands_pipeline.py
// (and the stereo_nir_hands detector/crop/decode code it imports); keep the two in step.
// Models come from export_nirhands_onnx.py. The viewer runs prepared QNN16 programs on the CDSP;
// ONNX Runtime is available for host replay and as a numerical oracle.
#pragma once
#include "nirhands/geometry.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nirhands {

constexpr int kJoints = 21;
constexpr int kRoot = 9;  // middle MCP: crop centre and track position
using Joints = std::array<Vec3, kJoints>;

// One uint8 view, row stride == width.
struct Image {
    const uint8_t* data = nullptr;
    int width = 0, height = 0;
    uint8_t at(int x, int y) const { return data[size_t(y) * width + x]; }
};

struct Detection {
    int side = 0;  // 0 left, 1 right
    double score = 0, u = 0, v = 0, radius_px = 0, distance_m = 0;
    bool is_right() const { return side == 1; }
};

struct Seed {
    Vec3 center{};
    bool is_right = false;
    double score = 0;
    std::vector<int> views;          // e.g. {0,1} or {1}
    std::vector<Detection> detections;
    double ray_gap_m = NAN;
};

// ---- detector pre/post-processing (nirhands.training.detector) ----
// cv2.resize INTER_AREA to size x size (uint8, rounded), then per-image standardization.
void detector_preprocess(const Image& view, int size, float* out);
std::vector<Detection> decode_view(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                   int top_k, double merge_fraction = 0.6, double cross_side_merge_fraction = 0.35);
struct SeedConfig {
    double max_ray_gap_m = 0.04, depth_lo = 0.08, depth_hi = 1.3, max_distance_ratio = 0.6;
    double side_mismatch_cost_m = 0.02, dedupe_m = 0.06, single_view_threshold = 0.3;
    int max_hands = 2;
};
std::vector<Seed> seed_hands(const std::array<std::vector<Detection>, 2>& detections, const Rig& rig,
                             const SeedConfig& cfg);

// ---- keypoint crops (nirhands.training.samples / adapter.rectified_crop) ----
struct VirtualCamera {
    Vec3 center{};
    Mat3 R;           // world -> virtual, rows x y z
    double f = 0;
    Vec2 offset{};
    int size = 0;
    double depth(const Vec3& p) const { return (R * (p - center))[2]; }
};
struct Geometry {
    VirtualCamera camera;
    double baseline_m = 0, center_depth_m = 0;
    int primary_view = 0;
    bool mirrored = false, stereo = false;
    // samples.SampleGeometry.off_axis: per slot, the angle between the crop centre's ray and the optical axis of
    // the real camera feeding that slot, in units of 90 degrees; slot 1 is 0 when mono. crop_angle models take it
    // as the off_axis_map input (manifest crop_angle / off_axis_grid).
    double off_axis[2] = {0.0, 0.0};
};
struct Sample {
    std::vector<float> input;  // [2,S,S] robust-normalized network input, slot 1 zero when mono
    bool second_valid = false;
    Geometry geometry;
};
Sample build_sample(const std::array<Image, 2>& images, const Rig& rig, const Vec3& center, bool is_right, int size,
                    double radius = 0.10, double fill = 0.8);
// Raw crop and valid mask of one view (diagnostics/tests): resample through a virtual camera.
void resample(const VirtualCamera& v, const Image& image, const KbCamera& camera, uint8_t* crop, uint8_t* valid);
Joints decode_prediction(const Geometry& g, const float* keypoints, const float* disparity);

// ---- temporal skeleton models (TemporalSkeletonHandNet, export_nirhands_onnx.py arch "temporal_skeleton") ----
// Recurrent state of one track. A default-constructed state is a new track: zero memory, no prior, no running
// scale, so the first step equals the frame model. Models::keypoints resets it itself after a gap > max_gap_s.
struct TemporalState {
    bool active = false;
    bool mirrored = false;              // handedness of the last step (reset state if mirrored flips)
    double t = 0;                       // capture time of the last step
    std::vector<float> hidden;          // ConvGRU memory, NCHW (manifest hidden_shape) on every backend
    float scale = 1.0f, count = 0.0f;   // running hand-scale average and its sample count
    bool has_joints = false;
    Joints joints{};                    // previous skeleton output, world (head) frame
    bool has_velocity = false;
    Vec3 velocity{};                    // root velocity: m/s for temporal_dt models, else m per step
};
// TemporalSkeletonHandNet._prior: the previous output (moved by velocity * dt for temporal_dt models) re-encoded
// in this crop, a "has previous" flag, the velocity in this crop's frame and (temporal_dt) dt features.
void temporal_prior(const Geometry& g, const TemporalState& state, double dt, bool uses_dt, float* prior);
constexpr int kPriorDim = 3 * kJoints + 1 + 3, kPriorDimDt = kPriorDim + 2;

// ---- ONNX models ----
class Models {
public:
    struct Buffer { const void* data; size_t bytes; };
    using Bytes = std::vector<uint8_t>;
    using Run = std::function<std::vector<Bytes>(size_t, const std::vector<Buffer>&, const Geometry*)>;
    // dir holds detector.onnx, keypoints.onnx and manifest.json; threads per keypoint session.
    Models(const std::string& dir, int threads = 2);
    // Run prepared NPU programs: program 0 detector, program 1 keypoints.
    // Inputs and outputs use compact float32 NHWC QNN order.
    Models(const std::string& dir, Run run);
    // Hybrid: keypoint slot 0 runs the NPU programs, slot 1 runs ONNX Runtime (cpu_threads per session), so two
    // hands run concurrently on the DSP and the CPU. cpu_detector also moves the detector to ORT (on the Frame
    // the ORT detector is faster than the CDSP one: 9.7 vs 17.6 ms).
    Models(const std::string& dir, Run run, int cpu_threads, bool cpu_detector, int detector_threads = 2,
           int fallback_threads = 2);
    ~Models();
    int detector_size() const;
    int keypoint_size() const;
    bool tight_crop() const;
    bool is_skeleton() const;
    bool is_temporal() const;
    // manifest npu_graph "split_v1" (export_nirhands_onnx.py --npu-split-hands): the NPU keypoint program is the
    // trunk only. Its inputs are mono16 [B,G,G,1], crops_vm [2B,K,K,1] (slot 0 of every hand, then slot 1),
    // mono8 [B,M,M,1] (M = manifest npu_mono_grid: 2G, or 4G for fuse_stage 2 models) and, for crop_angle models,
    // off_axis_map [B,G,G,2], with G = K/16 and B = npu_batch().
    // heads.onnx then runs the soft-argmax and the small MLPs on the CPU. ORT keypoint sessions still use
    // keypoints.onnx.
    bool npu_split() const;
    // Keypoint slots that may run at once (2; hybrid: 3, slot 2 on ORT session 2).
    int concurrent_slots() const;
    // input [2,1,S,S] -> maps [2,10,S/4,S/4]
    void detect(const float* input, std::vector<float>& maps);
    // One hand: input [2,K,K] -> keypoints [21,2], disparity [21], visibility logits [21].
    // slot selects an independent session so two hands can run concurrently.
    // Skeleton models also return their auxiliary heatmap keypoints/disparity when kp_hm/disp_hm are given
    // (same encoding as kp/disp; left untouched for keypoint models).
    // Temporal models need `state` (one per track) and the capture time t; the state is read and updated.
    void keypoints(int slot, const float* input, bool second_valid, const Geometry& geometry,
                   float* kp, float* disp, float* vis_logit, float* kp_hm = nullptr, float* disp_hm = nullptr,
                   TemporalState* state = nullptr, double t = 0);

    // Batched NPU keypoints (e.g. batch=2 combines both hands into one CDSP call).
    // Only used on pure-NPU non-temporal skeleton programs whose Q16P input batch is > 1.
    struct KeypointCall {
        const float* input = nullptr;
        bool second_valid = false;
        const Geometry* geometry = nullptr;
        float* kp = nullptr;
        float* disp = nullptr;
        float* vis_logit = nullptr;
        float* kp_hm = nullptr;
        float* disp_hm = nullptr;
    };
    // The NPU program's hand batch. Call it in every mode; hybrid still runs one hand per call (npu_batch() == 1).
    void set_npu_batch(int batch);
    int npu_batch() const;
    void keypoints_batch(const KeypointCall* items, size_t count);

    // Hybrid only. The Hexecutor transport ends each firmware wake after rotation_s (Artifacts::max_wake_seconds)
    // and the next NPU call pays the re-wake and VTCM re-staging (50-70 ms). The DSP hand therefore:
    //  - goes to ORT (session 2, fallback_threads) for the call predicted to trigger the rotation, while a warm-up
    //    NPU call on a copy absorbs the re-wake in the background (its result is discarded);
    //  - goes to ORT while an abandoned or warm-up NPU call is still running;
    //  - waits at most budget_ms for the NPU, then reruns on ORT (catches mispredictions).
    // The wake start is estimated from slow calls (end minus a typical call). rotation_s 0 disables the prediction.
    void set_npu_fallback(double budget_ms, double rotation_s = 1.0);
    struct FallbackStats { uint64_t npu = 0, budget = 0, busy = 0, predicted = 0; };
    FallbackStats fallback_stats() const;

private:
    void keypoints_backend(int session, bool npu, const float* input, bool second_valid, const Geometry& geometry,
                           float* kp, float* disp, float* vis_logit, float* kp_hm, float* disp_hm,
                           TemporalState* state, double t);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- tracking ----
struct TrackerConfig {
    int max_hands = 2, max_tentative = 2, detect_every = 3;
    double associate_m = 0.10, associate_radius = 0.8;
    int confirm_hits = 2, max_missed = 3;
    double max_unseen_s = 0.3, max_unseen_visible_s = 1.0, visible_mean = 0.6;
    // 2026-11-22: 0.35 / 0.5 before. On couch/lap recordings detector scores sit at 0.2-0.4 and 84% of
    // geometrically valid stereo pairs fell under 0.35; with min_forward_m the lower values add no false hands.
    double start_stereo_score = 0.25, start_mono_score = 0.33;
    double min_visibility = 0.25;
    int max_weak = 3;
    double duplicate_m = 0.06, confirm_visibility = 0.45;
    int max_tentative_frames = 8;
    double confirm_span_m = 0.045;
    int confirm_span_frames = 3;
    double keep_span_m = 0.035;
    int span_window = 10;
    // max_speed_mps caps the constant-velocity prediction of the next crop. 0 (default since 2026-11-22) turns it
    // off: the prediction fed a runaway loop where crops slid off the hand and the model followed them (couch/lap
    // recordings: 29-40% of full_v3 hands ended up at or behind the head; 3-6% without it, desk clip unchanged).
    double reuse_id_s = 1.0, reuse_id_m = 0.15, max_speed_mps = 0.0, max_jump_m = 0.12;
    double min_cutoff = 1.5, beta = 10.0, d_cutoff = 1.0;
    // Plausibility gate. A keypoint output whose root is outside [min_reach_m, max_reach_m] from the head origin, or
    // less than min_camera_depth_m in front of both cameras, is rejected like a max_jump_m jump. The track then
    // re-anchors on its next detector seed. A track that misses max_unmatched_detections detector runs in a row
    // while an unclaimed seed could start a track is retired, so a runaway track does not hold a hand slot.
    bool plausibility_gate = true;
    double min_reach_m = 0.15, max_reach_m = 0.95, min_camera_depth_m = 0.08;
    double min_forward_m = 0.12;  // root must be at least this far in front of the head (-z); 0 = no check
    int max_unmatched_detections = 3;
    // Re-anchor: a matched stereo seed farther than reanchor_m from the track snaps the track back to the seed
    // (velocity, memory and joints reset), so a track drifting off its hand is pulled back by the detector. 0 = off.
    double reanchor_m = 0.05;
    // Handedness stability
    double side_vote_decay = 0.9;
    double side_vote_clamp = 4.0;
    double side_flip_hysteresis = 1.5;
    double side_mismatch_cost = 0.35;
    bool enforce_unique_sides = true;
    // Detector thresholds (nirhands_take.py defaults).
    double detect_threshold = 0.3, candidate_threshold = 0.15, single_view_threshold = 0.3;
    int top_k = 3;
    // Run the detector on a worker thread and use its seeds on the next frame, off the critical path: one frame of
    // extra latency for new hands and re-association (detections are a frame old, ~3 cm at 30 fps).
    bool async_detect = false;
    // Start tentative tracks while max_hands tracks are confirmed. Such a track cannot be confirmed until one of
    // them is lost, but costs a keypoint run each frame (a third concurrent crop); false skips them.
    bool tentative_when_full = true;
    // Shown joints of a skeleton model. Tracking (crops, gating) always uses the skeleton output.
    //   Skeleton: the skeleton output (template hand at a predicted scale).
    //   Heatmap:  the auxiliary heatmap keypoints (no bone constraints).
    //   Combined: the wearer's bones (median over recent heatmap hands), finger angles blended
    //             (1 - heatmap_angle_weight) skeleton + heatmap_angle_weight heatmap, palm from the heatmap.
    //             The skeleton output is shown until profile_min_samples stereo hands of that side were seen.
    enum class Output { Skeleton, Heatmap, Combined };
    Output output = Output::Skeleton;
    double heatmap_angle_weight = 0.5;
    int profile_window = 300, profile_min_samples = 20;
    double profile_min_visibility = 0.6;  // mean joint visibility for a hand to update the profile
};

struct HandResult {
    int id = 0;
    bool is_right = false;
    Joints joints{};  // smoothed, world (head) frame, metres
    Joints raw{};          // unsmoothed shown joints (see TrackerConfig::output)
    bool combined = false; // raw/joints are the combined output (false: skeleton output, profile not ready yet)
    std::array<float, kJoints> visibility{};
    bool stereo = false;
    double score = 0;
    int age = 0;
};

struct FrameResult {
    std::vector<HandResult> hands;
    bool detected = false;
    std::array<std::vector<Detection>, 2> detections;  // shown detections (score >= detect_threshold)
    std::vector<Seed> seeds;
    double detect_ms = 0, keypoints_ms = 0, total_ms = 0;
};

class OneEuro {
public:
    OneEuro(double min_cutoff, double beta, double d_cutoff) : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}
    Joints operator()(const Joints& x, double t);

private:
    double min_cutoff_, beta_, d_cutoff_;
    bool init_ = false;
    Joints x_{}, dx_{};
    double t_ = 0;
};

class Pipeline {
public:
    Pipeline(const Rig& rig, std::shared_ptr<Models> models, TrackerConfig cfg = {});
    ~Pipeline();
    // One synchronized pair at capture time t (seconds, increasing). world_from_head, when given, is the head pose
    // at capture time: shown joints are then One-Euro filtered in that world frame (and returned in the head frame),
    // so head motion is not smoothed as if it were hand motion. Tracking stays in the head frame either way.
    FrameResult step(const std::array<Image, 2>& images, double t, const Pose* world_from_head = nullptr);
    void reset();
    const Rig& rig() const { return rig_; }

private:
    struct Track;
    struct Impl;
    Rig rig_;
    std::shared_ptr<Models> models_;
    TrackerConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nirhands
