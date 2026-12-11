// Native C++ replacement for the V12 student's CPU heads (heads.onnx of a stereo_nir_hands
// export_v10_opt_split.py package, trunk 'v10_opt_dsp').
//
// Same inputs and outputs as heads.onnx (float32, NCHW, hand-major):
//   hm_disp [N,2,42,R/4,W/4]  s_feat [N,2,16,R/4,W/4]  pose8 [N,2,32,R/8,W/8]  f16_pool [N,2,C4]
//   sat4 [N,2,R/4,W/4]        geometry [N,8]            second_valid [N]
// -> keypoints [N,21,2], disparity [N,21], visibility_logit [N,21], keypoints_hm [N,21,2], disparity_hm [N,21],
//    hand_existence_logit [N], correct_side_logit [N].
//
// It ports V10OptDSPModules.cpu_features_v10 + _decode_v9 (stereo_nir_hands nirhands.training.v10_opt_dsp) with
// the decode options of the checkpoint (V11 candidate rerank / bone gate / norm_refine and the V12 decode
// v12_decode: visibility decode, IK(hm) seed, peak-vector refine, IK toward the fused HM, kinematic fuse,
// bounded angles, per-finger chain Viterbi with collision pass, hairpin guard), the export substitutions of
// heads.onnx (vectorised FK, Horn Procrustes with 12 squarings, lower median) included.
// Weights come from samples/hand-tracking/tools/pack_v12_heads.py (heads.v12w).
//
// Hands are independent: with threads > 1, hands are split across a pool of persistent workers (one per thread,
// the caller's thread is worker 0).
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace nirhands {

struct V12HeadsConfig {
    int size = 192, rows = 128;          // crop width (= size) and the NPU crop rows
    int hm_h = 0, hm_w = 0, pose_h = 0, pose_w = 0;
    int s_ch = 16, token_dim = 32, c4 = 256, d_model = 96, nhead = 4, ffn = 192, num_layers = 2;
    int refine_blocks = 2, refine_window = 3, window = 7, nms_radius = 1, topk = 3, sparse_planes = 15;
    float refine_angle_scale = 0.8f, lam_v = 8.f, lam_d = 10.f, hm_gate_floor = 0.35f;
    bool sparse_epipolar = true, adaptive_profile = true, handedness_head = true, existence_head = true;
    bool cand_rerank = false, bone_gate = false, norm_refine = false;
    bool vis_decode = false, ikhm_seed = false, refine_peakvec = false, ik_selected = false, kin_fuse = false;
    bool bounded_angles = false, chain_decode = false;
};

struct V12HeadsOutputs {
    float* keypoints = nullptr;             // [N,21,2]
    float* disparity = nullptr;             // [N,21]
    float* visibility_logit = nullptr;      // [N,21]
    float* keypoints_hm = nullptr;          // [N,21,2]   (optional)
    float* disparity_hm = nullptr;          // [N,21]     (optional)
    float* hand_existence_logit = nullptr;  // [N]        (optional)
    float* correct_side_logit = nullptr;    // [N]        (optional)
    // Optional V12 temporal (Causal Pillar 2) & Peak-Union Crop outputs:
    float* joint_tokens = nullptr;          // [N,21,D]   (D=96, optional)
    float* profile = nullptr;               // [N,33]     (optional)
    float* vis_max = nullptr;               // [N,21]     max(vis0, vis1) when stereo else vis0 (optional)
    float* rel_feats = nullptr;             // [N,21,8]   (vis0,vis1,conf0,conf1,sat0,sat1,0.5,0.5+0.5*sv) (optional)
    float* cand_3d = nullptr;               // [N,21,9,3] model-frame candidate 3D coords (optional)
    float* cand_probs = nullptr;            // [N,21,9]   softmax candidate probabilities (optional)
    uint8_t* cand_valid = nullptr;          // [N,21,9]   1 if valid stereo pair else 0 (optional)
};

struct V12HeadsInputs {
    const float* hm_disp = nullptr;
    const float* s_feat = nullptr;
    const float* pose8 = nullptr;
    const float* f16_pool = nullptr;
    const float* sat4 = nullptr;
    const float* geometry = nullptr;      // [N,8] (f, offset_u, offset_v, baseline, center depth, mirrored, off-axis 0/1)
    const float* second_valid = nullptr;  // [N]
};

class V12Heads {
public:
    enum class Gemm { F32, F16 };
    // weights: heads.v12w. threads: hands run in parallel on up to this many threads (1 = caller only).
    explicit V12Heads(const std::string& weights, int threads = 1, Gemm gemm = Gemm::F32);
    ~V12Heads();
    V12Heads(const V12Heads&) = delete;
    V12Heads& operator=(const V12Heads&) = delete;

    const V12HeadsConfig& config() const;
    // Run n hands. Not reentrant (one call at a time per object).
    void run(int n, const V12HeadsInputs& in, const V12HeadsOutputs& out);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace nirhands
