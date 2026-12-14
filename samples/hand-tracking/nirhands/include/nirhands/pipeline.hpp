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
#include <future>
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
    int side = 0;  // 0 left, 1 right, -1 unknown (class-agnostic detector, e.g. RepDet-V4)
    double score = 0, u = 0, v = 0, radius_px = 0, distance_m = 0;
    bool is_right() const { return side == 1; }
    bool side_known() const { return side >= 0; }
};

struct Seed {
    Vec3 center{};
    bool is_right = false;
    double score = 0;
    std::vector<int> views;          // e.g. {0,1} or {1}
    std::vector<Detection> detections;
    double ray_gap_m = NAN;
    bool side_known = true;  // A class-agnostic seed defers handedness to the keypoint model.
};

// ---- detector pre/post-processing (nirhands.training.detector) ----
// cv2.resize INTER_AREA to size x size (uint8, rounded), then per-image standardization.
void detector_preprocess(const Image& view, int size, float* out);
std::vector<Detection> decode_view(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                   int top_k, double merge_fraction = 0.6, double cross_side_merge_fraction = 0.35);
// RepDet-V4 (detector.prepare_views / repdet_input): INTER_AREA resize to size x size, glare-safe standardization,
// 4x4 pixel unshuffle into channels 0..15, the 8 static fisheye geometry channels (detector_geometry) into 16..23,
// zeros in 24..31. Geometry and output use the same channel order.
constexpr int kRepDetInChannels = 32, kRepDetGeomChannels = 8;
void detector_input_repdet(const Image& view, int size, const float* geometry, float* out,
                           bool nhwc = false, bool include_sat = false);
// detector.geometry_maps: eight channels for a raw image_w x image_h view of camera.
std::vector<float> detector_geometry(const KbCamera& camera, int image_w, int image_h, int grid, bool nhwc = false);
// detector._decode_shared: class-agnostic [5,h,w] maps (heat, dx, dy, log radius_n, log distance_m), depth-aware
// suppression. Detections have side -1, highest score first.
std::vector<Detection> decode_view_shared(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                          int top_k, double merge_fraction = 0.25);
// detector.decode_view (15-ch RepDet-V6 hybrid: L+R depth-aware cross-side NMS + Shared fallback).
std::vector<Detection> decode_view_hybrid(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                          int top_k = 4, double merge_fraction = 0.6,
                                          double cross_side_merge_fraction = 0.35);
struct SeedConfig {
    double max_ray_gap_m = 0.04, depth_lo = 0.08, depth_hi = 1.3, max_distance_ratio = 0.6;
    double side_mismatch_cost_m = 0.02, dedupe_m = 0.06, single_view_threshold = 0.3;
    int max_hands = 2;
    // Class-agnostic detections (side -1): pairing cost gap + agnostic_score_cost_m * (1 - min score), best disjoint
    // pairing over all combinations, stereo seeds ranked before single-view ones (detector.seed_hands).
    double agnostic_score_cost_m = 0.02;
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
    std::vector<float> input;     // [2,S,S] robust-normalized network input, slot 1 zero when mono
    std::vector<uint8_t> raw_crop;  // [2,S,S] mirrored pre-norm uint8 crop (slot 1 zero when mono)
    std::vector<uint8_t> valid;     // [2,S,S] mirrored valid mask 0/1 (slot 1 zero when mono)
    bool second_valid = false;
    Geometry geometry;
};
Sample build_sample(const std::array<Image, 2>& images, const Rig& rig, const Vec3& center, bool is_right, int size,
                    double radius = 0.10, double fill = 0.8, Sample* opposite = nullptr);
// Raw crop and valid mask of one view (diagnostics/tests): resample through a virtual camera.
void resample(const VirtualCamera& v, const Image& image, const KbCamera& camera, uint8_t* crop, uint8_t* valid);
Joints decode_prediction(const Geometry& g, const float* keypoints, const float* disparity);
// Transform a canonical model-frame 3D point (as produced inside V12Heads, e.g. cand_3d) into world/head frame.
Vec3 model_point_to_world(const Geometry& g, const float* p_model);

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
    // scale != 0: data holds raw U16 codes of a QNN16 output, value = float(code - zero_point) * scale.
    // scale > 0: raw U16 codes, value = (code - zero_point) * scale; scale == kHalfOutput (< 0): raw binary16.
    static constexpr float kHalfOutput = -1.0f;
    struct Buffer { const void* data; size_t bytes; float scale = 0.0f; int32_t zero_point = 0; };
    using Bytes = std::vector<uint8_t>;
    using Run = std::function<std::vector<Bytes>(size_t, const std::vector<Buffer>&, const Geometry*)>;
    // Zero-copy variant of Run: consume() reads the program outputs in place (hexecutor::Session::run_view).
    using Consume = std::function<void(const std::vector<Buffer>&)>;
    using RunView = std::function<void(size_t, const std::vector<Buffer>&, const Geometry*, const Consume&)>;
    // Optional: split_v10_opt keypoint calls then unpack the DSP outputs without copying them first.
    void set_run_view(RunView run_view);
    // dir holds detector.onnx, keypoints.onnx and manifest.json; threads per keypoint session.
    Models(const std::string& dir, int threads = 2);
    // Run prepared NPU programs: program 0 detector, program 1 keypoints.
    // Inputs and outputs use compact float32 NHWC QNN order. A positive detector_threads runs detector.onnx on ORT
    // and leaves only the batched keypoint work on the DSP.
    Models(const std::string& dir, Run run, int detector_threads = 0);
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
    // Legacy: input [2,1,S,S] -> maps [2,10,S/4,S/4]. RepDet-V4 (manifest detector "arch": "repdet_v4"):
    // input [2,32,S/4,S/4] -> class-agnostic maps [2,5,S/4,S/4]. QNN16 can consume
    // NHWC input directly. Maps are always NCHW.
    void detect(const float* input, std::vector<float>& maps, bool input_nhwc = false);
    bool detector_agnostic() const;
    bool detector_hybrid() const;
    bool detector_use_sat() const;
    bool detector_accepts_nhwc() const;
    // True when an independent CPU detector is paired with DSP keypoints.
    bool cpu_detector() const;
    int detector_out_channels() const;  // 10, 5, or 15
    int detector_grid() const;          // input spatial size: S (legacy) or S/4 (RepDet)
    double detector_threshold() const;            // manifest override or -1
    double detector_candidate_threshold() const;  // manifest override or -1
    double detector_single_view_threshold() const;  // manifest override or -1
    // The keypoint program returns correct_side_logit (split_v9_opt_v2 / split_v10_opt batched calls).
    bool has_side_logit() const;
    // The keypoint program returns trained hand_existence_logit (split_v10_opt batched calls).
    bool has_exist_logit() const;
    // V12 Peak-Union crop, Causal Pillar 2, and Soft 1-Euro angle filter support.
    bool peak_union_crop() const;
    bool has_causal_p2() const;
    bool soft_angle_filter() const;
    double soft_vis_floor() const;
    double soft_vis_ceil() const;
    // Causal Pillar 2 single-hand step (when has_causal_p2() is true).
    Joints step_causal_p2(const Joints& joints_world, const std::array<float, 33>& profile, bool is_right,
                          double time_s, const float* rel_feats_21x8, const Joints* hm_world,
                          const float* joint_tokens_21xD, void* state_ptr) const;
    std::shared_ptr<void> make_causal_p2_state() const;
    void reset_causal_p2_state(void* state_ptr) const;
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
        float* side_logit = nullptr;   // correct_side_logit when has_side_logit() (else left untouched)
        const uint8_t* raw_crop = nullptr;  // [2,K,K] mirrored pre-norm uint8 crop (split_v10_opt)
        const uint8_t* valid = nullptr;     // [2,K,K] mirrored valid mask 0/1 (split_v10_opt)
        float* exist_logit = nullptr;  // hand_existence_logit when has_exist_logit() (else left untouched)
        // Optional V12 native-heads extra outputs (Causal Pillar 2 + Peak-Union Crop + Soft 1-Euro):
        float* joint_tokens = nullptr; // [21*96]
        float* profile = nullptr;      // [33]
        float* vis_max = nullptr;      // [21]
        float* rel_feats = nullptr;    // [21*8]
        float* cand_3d = nullptr;      // [21*9*3] model frame
        float* cand_probs = nullptr;   // [21*9]
        uint8_t* cand_valid = nullptr; // [21*9]
    };
    // The NPU program's hand batch. Call it in every mode; hybrid still runs one hand per call (npu_batch() == 1).
    void set_npu_batch(int batch);
    int npu_batch() const;
    void keypoints_batch(const KeypointCall* items, size_t count);
    // split_v9_opt_v2: an extra keypoint program at Run index run_index (nirhands_keypoints_s<S>m<M>) with `stereo`
    // stereo hand pairs and `mono` single-view slots, lowered from the same trunk. Each call then uses the loaded
    // program with the fewest crops that holds its hands (1 mono: s0m1, 1 stereo: s1m0, mono + stereo: s1m1, ...;
    // the manifest program is s<npu_hands>m0). Shapes are the program's tensor shapes, checked against the manifest;
    // outputs may come in any order.
    void add_npu_keypoint_program(size_t run_index, int stereo, int mono,
                                  const std::vector<std::vector<size_t>>& input_shapes,
                                  const std::vector<std::vector<size_t>>& output_shapes);
    // Run index a call with these hand counts would use (-1: none holds them).
    int npu_keypoint_program_for(int stereo, int mono) const;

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
    int max_hands = 2, max_tentative = 2, detect_every = 15, search_every = 12;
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
    double reanchor_m = 0.10;
    // Handedness stability
    double side_vote_decay = 0.9;
    double side_vote_clamp = 4.0;
    double side_flip_hysteresis = 1.5;
    double side_mismatch_cost = 0.35;
    bool enforce_unique_sides = true;
    // Keypoint-model hand-existence gate (used when has_exist_logit() is true, e.g. split_v10_opt).
    bool exist_gate = true;
    double confirm_existence = 0.45, min_existence = 0.25;
    // Detector thresholds (nirhands_take.py defaults; overridden by manifest when present).
    double detect_threshold = 0.3, candidate_threshold = 0.15, single_view_threshold = 0.3;
    int top_k = 3;
    // Class-agnostic detector (nirhands_pipeline.Detector defaults): four peaks per view, 0.25 radius suppression.
    int agnostic_top_k = 4;
    double agnostic_merge_fraction = 0.25;
    // Keypoint-model handedness (nirhands_pipeline TrackerConfig model_side_weight / tentative_model_flip_prob), used
    // when the keypoint program returns correct_side_logit. Each frame votes weight * (2p - 1) for the crop's side
    // (doubled once confirmed). A tentative track whose p < tentative_model_flip_prob (0.5 for tracks started by a
    // class-agnostic seed) reruns with the opposite crop; agnostic tracks keep the flip only if p improves.
    bool model_side = true;
    double model_side_weight = 1.5, tentative_model_flip_prob = 0.35;
    double agnostic_duplicate_m = 0.025;  // an unmatched agnostic stereo seed this close to a track is not a new hand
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
    // For async detection on a shared DSP, a caller can release detection after publishing this step's result.
    FrameResult step(const std::array<Image, 2>& images, double t, const Pose* world_from_head = nullptr,
                     std::shared_future<void> detector_ready = {});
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
