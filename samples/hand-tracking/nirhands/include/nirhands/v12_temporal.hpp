// Native C++17 Causal Pillar 2 (CausalRingBufferAngleHead, temporal_causal.p2w) and Soft 1-Euro
// angle-space filter (VisibilityGatedAngleFilter, soft ramp [0.20..0.40] + 10 deg PIP/DIP hyperext clamp).
// Exact ports of stereo_nir_hands nirhands.training.v11_temporal and nirhands.motion.angle_filter.
#pragma once

#include "nirhands/geometry.hpp"
#include "nirhands/pipeline.hpp"
#include "nirhands/skeleton.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nirhands {

struct V12CausalConfig {
    int token_dim = 96;
    int alt_dim = 0;
    int d_model = 64;
    int nhead = 4;
    int n_recent = 8;
    int n_long = 8;
    int long_stride = 4;
    float max_angle_delta = 1.0f;
    float max_palm_rot_rad = 0.20f;
    float max_palm_trans_m = 0.05f;
};

struct V12CausalState {
    static constexpr int kMaxSlots = 16;
    static constexpr int kBones = 15;

    bool initialized = false;
    bool is_right = false;
    int n_slots = 16;
    int d_model = 64;
    std::vector<float> feats;    // [n_slots * 21 * d_model]
    std::vector<float> kv1;      // cached cross1 kv_proj(norm_kv(feats)): [n_slots * 21 * 2 * d_model]
    std::vector<float> kv2;      // cached cross2 kv_proj(norm_kv(feats)): [n_slots * 21 * 2 * d_model]
    std::vector<float> angles;   // [n_slots * 15 * 2]
    std::array<float, kMaxSlots> times{};
    std::array<uint8_t, kMaxSlots> valid{};
    Mat3 palm_R{};
    Vec3 palm_t{};
    double last_time = 0.0;
    SkeletonProfile profile_ema{};
    int64_t step_count = 0;

    void reset() {
        initialized = false;
        valid.fill(0);
        times.fill(0.f);
        std::fill(feats.begin(), feats.end(), 0.f);
        std::fill(kv1.begin(), kv1.end(), 0.f);
        std::fill(kv2.begin(), kv2.end(), 0.f);
        std::fill(angles.begin(), angles.end(), 0.f);
        palm_R = Mat3{};
        palm_t = {};
        last_time = 0.0;
        step_count = 0;
    }
};

class V12CausalTemporal {
public:
    explicit V12CausalTemporal(const std::string& weights_path);
    ~V12CausalTemporal();
    V12CausalTemporal(const V12CausalTemporal&) = delete;
    V12CausalTemporal& operator=(const V12CausalTemporal&) = delete;

    const V12CausalConfig& config() const;

    // Single causal frame step (world-frame joints, model profile[33], rel_feats[21*8],
    // optional hm_world, optional joint_tokens[21*token_dim]). Resets state automatically on
    // gap > max_gap_s, non-monotonic time, or handedness change.
    Joints step(const Joints& joints_world,
                const SkeletonProfile& profile,
                bool is_right,
                double time_s,
                const float* rel_feats_21x8,
                const Joints* hm_world,
                const float* joint_tokens_21xD,
                V12CausalState& state,
                double max_gap_s = 0.25) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// Stateful causal visibility-gated angle + palm SE(3) One-Euro filter (Soft 1-Euro [0.20..0.40]).
class SoftAngleFilter {
public:
    struct Config {
        bool is_right = false;
        double ang_min_cutoff = 1.8;
        double ang_beta = 0.35;
        double palm_min_cutoff = 2.0;
        double palm_beta = 4.0;
        double d_cutoff = 1.5;
        // Soft visibility pre-ramp: ve = clamp((vis - soft_floor) / (soft_ceil - soft_floor), 0, 1).
        // When soft_ceil <= soft_floor, raw vis is used directly (or vis=1 if vis_max is null).
        double soft_vis_floor = 0.20;
        double soft_vis_ceil = 0.40;
        double vis_floor = 0.30;
        double vis_ceil = 0.70;
        double profile_ema = 0.05;
        double max_gap_s = 0.25;
        double max_hyperext_deg = 10.0;
    };

    explicit SoftAngleFilter(const Config& cfg);
    SoftAngleFilter() : SoftAngleFilter(Config{}) {}

    void reset();
    void set_right(bool is_right);

    // Filter one frame in world/head frame. `vis_max_21` may be null (treated as all 1.0).
    Joints operator()(const Joints& joints, double t, const float* vis_max_21 = nullptr);

private:
    Config cfg_;
    bool has_state_ = false;
    double last_t_ = 0.0;
    std::array<double, kSkeletonProfileValues> prof_{};
    std::array<double, kSkeletonAngles> ang_x_{}, ang_dx_{};
    Vec3 t_x_{}, t_dx_{};
    Mat3 R_x_{};
    Mat3 R_dx_{};
};

}  // namespace nirhands
