// Native C++ (FP32, NEON) replacement for the V14.1 student's CPU keypoint heads (heads.onnx of a stereo_nir_hands
// export_v10_opt_split.py package whose checkpoint is a V14HeadModules, trunk 'v10_opt_dsp').
//
// Same inputs and outputs as heads.onnx (float32, NCHW, hand-major):
//   hm_disp [N,2,42,H4,W4]  s_feat [N,2,16,H4,W4]  pose8 [N,2,32,H8,W8]  f16_pool [N,2,C4]
//   sat4 [N,2,H4,W4]        geometry [N,8]         second_valid [N]
// -> keypoints [N,21,2], disparity [N,21], visibility_logit [N,21], keypoints_hm [N,21,2], disparity_hm [N,21],
//    hand_existence_logit [N], correct_side_logit [N].
//
// It ports V10OptDSPModules.cpu_features_v10 + V14HeadModules._decode_v9 (stereo_nir_hands
// nirhands.training.v14_head: local 7x7 soft-argmax, 3-way soft stereo fusion, 1-head attention stage 0,
// 2 separable-bilinear refinement steps, supervised FK/HM fusion gate) with the export substitutions of
// heads.onnx (vectorised FK, Horn Procrustes with 12 squarings). All arithmetic is FP32.
// Weights: stereo_nir_hands/scripts/frame_dsp/export_v14_heads_weights.py (heads.v14w).
//
// Hands are independent: with threads > 1, hands run on a pool of persistent workers (the caller's thread is
// worker 0). The thread count never changes the results.
#pragma once

#include <memory>
#include <string>

namespace nirhands {

struct V14HeadsInputs {
    const float* hm_disp = nullptr;       // [N,2,42,H4,W4] (21 heatmap + 21 disparity channels per view)
    const float* s_feat = nullptr;        // [N,2,16,H4,W4]
    const float* pose8 = nullptr;         // [N,2,32,H8,W8]
    const float* f16_pool = nullptr;      // [N,2,C4]
    const float* sat4 = nullptr;          // [N,2,H4,W4]
    const float* geometry = nullptr;      // [N,8] (f, offset_u, offset_v, baseline, center depth, mirrored, off-axis 0/1)
    const float* second_valid = nullptr;  // [N]
};

struct V14HeadsOutputs {
    float* keypoints = nullptr;             // [N,21,2]
    float* disparity = nullptr;             // [N,21]
    float* visibility_logit = nullptr;      // [N,21]
    float* keypoints_hm = nullptr;          // [N,21,2]   (nullable)
    float* disparity_hm = nullptr;          // [N,21]     (nullable)
    float* hand_existence_logit = nullptr;  // [N]        (nullable; 10.0 when the model has no existence head)
    float* correct_side_logit = nullptr;    // [N]        (nullable; 10.0 when the model has no handedness head)
};

class V14Heads {
public:
    // weights_path: heads.v14w. threads: hands run in parallel on up to this many threads (1 = caller only).
    explicit V14Heads(const std::string& weights_path, int threads = 1);
    ~V14Heads();
    V14Heads(const V14Heads&) = delete;
    V14Heads& operator=(const V14Heads&) = delete;

    // Run N hands. Not reentrant (one call at a time per object).
    void run(int N, const V14HeadsInputs& in, V14HeadsOutputs& out);

    bool has_existence() const;
    bool has_side() const;
    // Map sizes the weights were exported for (heads input shapes must match).
    int hm_h() const;
    int hm_w() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace nirhands
