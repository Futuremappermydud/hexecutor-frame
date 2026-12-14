// Native model execution and the tracker: a port of HandPipeline in samples/hand-tracking/tools/nirhands_pipeline.py.
#include "nirhands/pipeline.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "nirhands/task_pool.hpp"
#include "nirhands/skeleton.hpp"
#include "nirhands/v12_heads.hpp"
#include "nirhands/v14_heads.hpp"
#include "nirhands/v12_temporal.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace nirhands {
namespace {
// Exact IEEE binary16 -> float32 widening (raw FP16 DSP outputs).
inline void half_to_float(const uint16_t* src, size_t n, float* dst) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
    }
#endif
    for (; i < n; ++i) {
        const uint32_t h = src[i], sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
        uint32_t bits;
        if (e == 31u) bits = sign | 0x7f800000u | (m << 13);
        else if (e) bits = sign | ((e + 112u) << 23) | (m << 13);
        else if (!m) bits = sign;
        else {  // subnormal
            int k = -1;
            uint32_t mm = m;
            do { ++k; mm <<= 1; } while (!(mm & 1024u));
            bits = sign | ((112u - uint32_t(k)) << 23) | ((mm & 1023u) << 13);
        }
        std::memcpy(dst + i, &bits, 4);
    }
}
}  // namespace

// ------------------------------------------------------------------------------------------- models

namespace {
int manifest_size(const std::string& text, const std::string& model) {
    // "detector": {..., "size": 224, ...}; the manifest is ours, so a regex is enough.
    const std::regex re("\"" + model + "\"\\s*:\\s*\\{[^}]*\"size\"\\s*:\\s*(\\d+)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) throw std::runtime_error("manifest.json has no size for " + model);
    return std::stoi(m[1]);
}

SkeletonProfile manifest_profile(const std::string& text, bool& skeleton) {
    const std::regex arch_re("\"keypoints\"\\s*:\\s*\\{[^}]*\"arch\"\\s*:\\s*\"([^\"]+)\"");
    std::smatch match;
    const bool has_arch = std::regex_search(text, match, arch_re);
    skeleton = has_arch && (match[1] == "skeleton" || match[1] == "temporal_skeleton");
    if (has_arch && !skeleton && match[1] != "keypoint")
        throw std::runtime_error("manifest.json has unknown keypoint architecture " + match[1].str());
    SkeletonProfile profile{};
    if (!skeleton) return profile;
    const std::regex profile_re("\"keypoints\"\\s*:\\s*\\{[^}]*\"mean_profile\"\\s*:\\s*\\[([^\\]]*)\\]");
    if (!std::regex_search(text, match, profile_re))
        throw std::runtime_error("manifest.json has no skeleton mean_profile");
    const std::string values = match[1];
    const std::regex number("[-+]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][-+]?[0-9]+)?");
    int count = 0;
    for (std::sregex_iterator i(values.begin(), values.end(), number), end; i != end; ++i) {
        if (count >= kSkeletonProfileValues) throw std::runtime_error("skeleton mean_profile is too long");
        profile[count++] = std::stof(i->str());
    }
    if (count != kSkeletonProfileValues) throw std::runtime_error("skeleton mean_profile must have 33 values");
    return profile;
}

std::string manifest_arch(const std::string& text) {
    const std::regex re("\"keypoints\"\\s*:\\s*\\{[^}]*\"arch\"\\s*:\\s*\"([^\"]+)\"");
    std::smatch m;
    return std::regex_search(text, m, re) ? m[1].str() : std::string();
}

// "key": [a, b, ...] or "key": number / true / false inside the keypoints object.
std::string manifest_value(const std::string& text, const std::string& key) {
    const std::regex re("\"keypoints\"\\s*:\\s*\\{[^}]*\"" + key + "\"\\s*:\\s*(\\[[^\\]]*\\]|[^,}\\s]+)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) throw std::runtime_error("manifest.json keypoints has no " + key);
    return m[1].str();
}

// Optional keypoints value: empty when the key is absent (manifests from before the key existed).
std::string manifest_optional(const std::string& text, const std::string& key) {
    try {
        return manifest_value(text, key);
    } catch (const std::runtime_error&) {
        return {};
    }
}

// "detector": {..., "arch": "repdet_v4", ...}; empty for legacy MobileNetV2 detectors (no arch key).
std::string manifest_detector_arch(const std::string& text) {
    const std::regex re("\"detector\"\\s*:\\s*\\{[^}]*\"arch\"\\s*:\\s*\"([^\"]+)\"");
    std::smatch m;
    return std::regex_search(text, m, re) ? m[1].str() : std::string();
}

bool manifest_detector_bool(const std::string& text, const std::string& key) {
    const std::regex re("\"detector\"\\s*:\\s*\\{[^}]*\"" + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    return std::regex_search(text, m, re) && m[1] == "true";
}

double manifest_detector_double(const std::string& text, const std::string& key, double fallback) {
    const std::regex re("\"detector\"\\s*:\\s*\\{[^}]*\"" + key + "\"\\s*:\\s*([+-]?[0-9]+(?:\\.[0-9]+)?)");
    std::smatch m;
    return std::regex_search(text, m, re) ? std::stod(m[1].str()) : fallback;
}

bool manifest_kp_bool(const std::string& text, const std::string& key) {
    const std::regex re("\"keypoints\"\\s*:\\s*\\{[^}]*\"" + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    return std::regex_search(text, m, re) && m[1] == "true";
}

double manifest_kp_double(const std::string& text, const std::string& key, double fallback) {
    const std::regex re("\"keypoints\"\\s*:\\s*\\{[^}]*\"" + key + "\"\\s*:\\s*([+-]?[0-9]+(?:\\.[0-9]+)?)");
    std::smatch m;
    return std::regex_search(text, m, re) ? std::stod(m[1].str()) : fallback;
}

bool manifest_tight_crop(const std::string& text) {
    return manifest_kp_bool(text, "tight_crop");
}
}  // namespace

struct Models::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "nirhands"};
    std::unique_ptr<Ort::Session> detector;
    std::vector<std::unique_ptr<Ort::Session>> keypoints;  // one per concurrent hand
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int det_size = 0, kp_size = 0;
    // RepDet-V4/V5 ("repdet_v4"): 5-ch shared; RepDet-V6 ("repdet_v6_hybrid"): 15-ch L+R+Shared hybrid.
    bool det_agnostic = false;
    bool det_hybrid = false;
    bool det_use_sat = false;
    int det_in_c = 1, det_out_c = 10;
    double det_threshold = -1.0, det_cand_threshold = -1.0, det_single_view_threshold = -1.0;
    void read_detector(const std::string& manifest) {
        det_threshold = manifest_detector_double(manifest, "threshold", -1.0);
        det_cand_threshold = manifest_detector_double(manifest, "candidate_threshold", -1.0);
        det_single_view_threshold = manifest_detector_double(manifest, "single_view_threshold", -1.0);
        const std::string arch = manifest_detector_arch(manifest);
        if (arch.empty()) return;
        if (arch == "repdet_v4") {
            if (det_size <= 0 || det_size % 32)
                throw std::runtime_error("RepDet detector size must be a positive multiple of 32");
            det_agnostic = true;
            det_use_sat = manifest_detector_bool(manifest, "use_sat_channel");
            det_in_c = kRepDetInChannels;
            det_out_c = 5;
            return;
        }
        if (arch == "repdet_v6_hybrid") {
            if (det_size <= 0 || det_size % 32)
                throw std::runtime_error("RepDet detector size must be a positive multiple of 32");
            det_hybrid = true;
            det_use_sat = manifest_detector_bool(manifest, "use_sat_channel");
            det_in_c = kRepDetInChannels;
            det_out_c = 15;
            return;
        }
        throw std::runtime_error("manifest.json has unknown detector architecture " + arch);
    }
    int det_grid() const { return (det_agnostic || det_hybrid) ? det_size / 4 : det_size; }
    bool vo_side = false;   // split_v9_opt_v2 / split_v10_opt has correct_side_logit
    bool vo_exist = false;  // split_v10_opt has trained hand_existence_logit
    bool skeleton = false;
    bool tight_crop = false;
    bool peak_union = false;
    bool soft_angle = false;
    double soft_vfloor = 0.20, soft_vceil = 0.40;
    std::unique_ptr<V12Heads> v12_heads;
    std::unique_ptr<V14Heads> v14_heads;  // split_v10_opt V14.1 heads (heads_v14w), native in place of heads.onnx
    std::unique_ptr<V12CausalTemporal> causal_p2;
    SkeletonProfile mean_profile{};
    Run run;
    RunView run_view;  // set_run_view: zero-copy outputs for split_v10_opt
    bool hybrid = false, cpu_detector = false;  // see the hybrid constructor
    // set_npu_fallback
    double budget_ms = 0, rotation_s = 1.0;
    std::mutex hedge_mutex;
    std::future<void> inflight;
    struct NpuJob;
    std::shared_ptr<NpuJob> inflight_job;
    std::chrono::steady_clock::time_point wake_start{};
    bool have_wake = false;
    double typical_ms = 0;
    FallbackStats stats;
    bool npu(int slot) const { return run && !(hybrid && slot != 0); }  // hybrid: slot 0 only
    int npu_batch = 1;  // >1: pack up to npu_batch hands into one NPU keypoints call (never in hybrid)
    int npu_program_batch = 1;  // hands the NPU program's inputs hold; a single-hand call pads the rest
    // temporal_skeleton
    bool temporal = false, uses_dt = false;
    int prior_dim = 0;
    std::vector<int64_t> hidden_shape;
    size_t hidden_size = 0;
    double max_gap_s = 0.2;
    int wide = 32;                      // scale_c0 / scale_c1 width
    std::vector<double> root_w, root_b; // prior_to_root (3 x prior_dim, 3), applied on the host
    std::vector<std::string> ort_outputs;
    // npu_graph split_v1 (Models::npu_split): heads.onnx on the CPU after the NPU trunk.
    bool npu_split = false;
    int split_hm_grid = 0, split_mono_grid = 0, split_pose_grid = 0, split_vis_ch = 0, split_pose_ch = 0;
    std::unique_ptr<Ort::Session> heads;
    // V9 Opt v2 & V10 Opt (V12) split NPU contracts.
    bool split_v9_opt_v2 = false;
    bool split_v10_opt = false;
    int v9_hands = 0, v9_rows = 0, v9_cols = 0;
    // split_v9_opt_v2 keypoint programs: Run index, stereo pairs, mono slots (see split_keypoints_v9_opt_v2).
    struct V9Program { size_t run; int stereo, mono, out_hm, out_s, out_f, out_pose = -1; };  // out_*: output index of each tensor
    std::vector<V9Program> v9_programs;
    const V9Program* pick_v9_program(int stereo, int mono) const;
    int vo_in_c = 0, vo_mask_c = 0, vo_hm_h = 0, vo_hm_w = 0, vo_hm_c = 0, vo_s_h = 0, vo_s_w = 0, vo_s_c = 0;
    int vo_pose_h = 0, vo_pose_w = 0, vo_pose_c = 0, vo_out_pose = 0;
    int vo_f_h = 0, vo_f_w = 0, vo_f_c = 0, vo_out_hm = 0, vo_out_s = 0, vo_out_f = 0;
    void read_split_v10_opt(const std::string& manifest, const std::string& dir) {
        auto num = [&](const char* key) { return std::stoi(manifest_value(manifest, key)); };
        v9_hands = num("npu_hands"); v9_rows = num("npu_crop_rows"); v9_cols = num("npu_crop_cols");
        vo_in_c = num("npu_in_channels");
        vo_mask_c = num("npu_mask_channels");
        vo_hm_h = num("npu_hm_rows"); vo_hm_w = num("npu_hm_cols"); vo_hm_c = num("npu_hm_channels");
        vo_s_h = num("npu_s_rows"); vo_s_w = num("npu_s_cols"); vo_s_c = num("npu_s_channels");
        vo_pose_h = num("npu_pose_rows"); vo_pose_w = num("npu_pose_cols"); vo_pose_c = num("npu_pose_channels");
        vo_f_h = num("npu_f16_rows"); vo_f_w = num("npu_f16_cols"); vo_f_c = num("npu_f16_channels");
        vo_out_hm = num("npu_out_hm"); vo_out_s = num("npu_out_s"); vo_out_pose = num("npu_out_pose"); vo_out_f = num("npu_out_f16");
        if (v9_hands < 1 || v9_hands > 2 || v9_cols != kp_size || v9_rows < 32 ||
            v9_rows > kp_size || v9_rows % 32 || v9_cols % 32 ||
            vo_in_c < 20 || vo_mask_c < 1 || vo_hm_c != 2 * kJoints || vo_s_c < 1 || vo_pose_c < 1 ||
            vo_hm_h * 4 != v9_rows || vo_hm_w * 4 != v9_cols || vo_s_h != vo_hm_h || vo_s_w != vo_hm_w ||
            vo_pose_h * 8 != v9_rows || vo_pose_w * 8 != v9_cols ||
            vo_f_h * 16 != v9_rows || vo_f_w * 16 != v9_cols)
            throw std::runtime_error("bad npu_graph split_v10_opt manifest entries");
        const int idx[4] = {vo_out_hm, vo_out_s, vo_out_pose, vo_out_f};
        unsigned seen = 0;
        for (int i = 0; i < 4; ++i) {
            if (idx[i] < 0 || idx[i] > 3 || (seen & (1u << idx[i])))
                throw std::runtime_error("bad split_v10_opt npu_out_* output indices");
            seen |= 1u << idx[i];
        }
        static const char* env_threads = std::getenv("NIRHANDS_V9_HEAD_THREADS");
        const int threads = env_threads ? std::max(1, std::atoi(env_threads)) : 2;
        std::string v12w = manifest_optional(manifest, "heads_v12w");
        v12w.erase(std::remove(v12w.begin(), v12w.end(), '"'), v12w.end());
        static const bool force_ort = std::getenv("NIRHANDS_FORCE_ORT_HEADS") != nullptr;
        bool has_exist_out = false;
        if (!v12w.empty() && !force_ort) {
            V12Heads::Gemm gemm = V12Heads::Gemm::F32;
#if defined(__aarch64__) && !defined(__APPLE__)
            gemm = V12Heads::Gemm::F16;
#endif
            if (const char* ge = std::getenv("NIRHANDS_V12_GEMM")) {
                if (std::string(ge) == "f32") gemm = V12Heads::Gemm::F32;
                else if (std::string(ge) == "f16") gemm = V12Heads::Gemm::F16;
            }
            v12_heads = std::make_unique<V12Heads>(dir + "/" + v12w, threads, gemm);
            vo_side = v12_heads->config().handedness_head;
            has_exist_out = v12_heads->config().existence_head;
        } else if (std::string v14w = manifest_optional(manifest, "heads_v14w");
                   (v14w.erase(std::remove(v14w.begin(), v14w.end(), '"'), v14w.end()), !v14w.empty()) && !force_ort) {
            // Native FP32 port of the V14.1 heads.onnx (parity <= 1.3e-4 px, logits exact); 2 threads: one per hand.
            v14_heads = std::make_unique<V14Heads>(dir + "/" + v14w, threads);
            vo_side = v14_heads->has_side();
            has_exist_out = v14_heads->has_existence();
        } else {
            std::string file = manifest_value(manifest, "heads_onnx");
            file.erase(std::remove(file.begin(), file.end(), '"'), file.end());
            Ort::SessionOptions options;
            // ORT heads (e.g. V14.1 heads.onnx, ~3.9k nodes): 4 intra-op threads measured 4.4 ms vs 5.7 ms with 2 for
            // two hands on the Frame (same outputs); NIRHANDS_V9_HEAD_THREADS still overrides.
            options.SetIntraOpNumThreads(env_threads ? threads : 4);
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            heads = std::make_unique<Ort::Session>(env, (dir + "/" + file).c_str(), options);
            Ort::AllocatorWithDefaultOptions alloc;
            for (size_t i = 0; i < heads->GetOutputCount(); ++i) {
                const std::string name(heads->GetOutputNameAllocated(i, alloc).get());
                vo_side = vo_side || name == "correct_side_logit";
                has_exist_out = has_exist_out || name == "hand_existence_logit";
            }
        }
        static const bool no_side = std::getenv("NIRHANDS_NO_SIDE_LOGIT") != nullptr;
        static const bool no_exist = std::getenv("NIRHANDS_NO_EXIST_LOGIT") != nullptr;
        if (no_side) vo_side = false;
        vo_exist = has_exist_out && !no_exist;
        std::string p2w = manifest_optional(manifest, "temporal_p2w");
        p2w.erase(std::remove(p2w.begin(), p2w.end(), '"'), p2w.end());
        static const bool no_p2 = std::getenv("NIRHANDS_NO_P2") != nullptr;
        if (!p2w.empty() && !no_p2) {
            causal_p2 = std::make_unique<V12CausalTemporal>(dir + "/" + p2w);
        }
        peak_union = manifest_kp_bool(manifest, "peak_union_crop") && std::getenv("NIRHANDS_NO_PEAK_UNION") == nullptr;
        soft_angle = manifest_kp_bool(manifest, "soft_angle_filter") && std::getenv("NIRHANDS_NO_SOFT_ANGLE") == nullptr;
        soft_vfloor = manifest_kp_double(manifest, "soft_vis_floor", 0.20);
        soft_vceil = manifest_kp_double(manifest, "soft_vis_ceil", 0.40);
        npu_program_batch = npu_batch = v9_hands;
        v9_programs = {{1, v9_hands, 0, vo_out_hm, vo_out_s, vo_out_f, vo_out_pose}};
    }
    void split_keypoints_v10_opt(const Models::KeypointCall* items, size_t count, int batch);
    void read_split_v9_opt_v2(const std::string& manifest, const std::string& dir) {
        auto num = [&](const char* key) { return std::stoi(manifest_value(manifest, key)); };
        v9_hands = num("npu_hands"); v9_rows = num("npu_crop_rows"); v9_cols = num("npu_crop_cols");
        vo_in_c = num("npu_in_channels");
        vo_mask_c = num("npu_mask_channels");
        vo_hm_h = num("npu_hm_rows"); vo_hm_w = num("npu_hm_cols"); vo_hm_c = num("npu_hm_channels");
        vo_s_h = num("npu_s_rows"); vo_s_w = num("npu_s_cols"); vo_s_c = num("npu_s_channels");
        vo_f_h = num("npu_f16_rows"); vo_f_w = num("npu_f16_cols"); vo_f_c = num("npu_f16_channels");
        vo_out_hm = num("npu_out_hm"); vo_out_s = num("npu_out_s"); vo_out_f = num("npu_out_f16");
        const bool hm_ok = vo_hm_c > 2 * kJoints && vo_mask_c >= 1;
        if (v9_hands < 1 || v9_hands > 2 || v9_cols != kp_size || v9_rows < 16 ||
            v9_rows > kp_size || v9_rows % 16 || v9_cols % 16 ||
            vo_in_c < 16 || vo_s_c < 1 || vo_f_c < 1 || !hm_ok || vo_s_h != v9_rows / 4 || vo_s_w != v9_cols / 4 ||
            vo_hm_h != v9_rows / 8 || vo_hm_w != v9_cols / 8 || vo_f_h != v9_rows / 16 || vo_f_w != v9_cols / 16)
            throw std::runtime_error("bad npu_graph split_v9_opt_v2 manifest entries");
        const int idx[3] = {vo_out_hm, vo_out_s, vo_out_f};
        for (int i = 0; i < 3; ++i)
            if (idx[i] < 0 || idx[i] > 2 || idx[i] == idx[(i + 1) % 3])
                throw std::runtime_error("bad split_v9_opt_v2 npu_out_* output indices");
        static const char* env_threads = std::getenv("NIRHANDS_V9_HEAD_THREADS");
        const int threads = env_threads ? std::max(1, std::atoi(env_threads)) : 4;
        std::string file = manifest_value(manifest, "heads_onnx");
        file.erase(std::remove(file.begin(), file.end(), '"'), file.end());
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        // NIRHANDS_V9_HEAD_SPIN: "0" intra-op workers block instead of spinning (least CPU, no multi-thread speedup);
        // "stop" spins during Run() but stops as soon as the last concurrent Run() returns. Unset: ORT default spin.
        // NIRHANDS_V9_HEAD_BLOCK_BASE=N: ORT dynamic block sizing (session.dynamic_block_base).
        static const char* env_spin = std::getenv("NIRHANDS_V9_HEAD_SPIN");
        if (env_spin && std::string(env_spin) == "0") options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        if (env_spin && std::string(env_spin) == "stop") options.AddConfigEntry("session.force_spinning_stop", "1");
        static const char* env_block = std::getenv("NIRHANDS_V9_HEAD_BLOCK_BASE");
        if (env_block) options.AddConfigEntry("session.dynamic_block_base", env_block);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        heads = std::make_unique<Ort::Session>(env, (dir + "/" + file).c_str(), options);
        Ort::AllocatorWithDefaultOptions alloc;
        for (size_t i = 0; i < heads->GetOutputCount(); ++i)
            vo_side = vo_side || std::string(heads->GetOutputNameAllocated(i, alloc).get()) == "correct_side_logit";
        npu_program_batch = npu_batch = v9_hands;
        v9_programs = {{1, v9_hands, 0, vo_out_hm, vo_out_s, vo_out_f}};
    }
    void split_keypoints_v9_opt_v2(const Models::KeypointCall* items, size_t count, int batch);
    void read_npu_split(const std::string& manifest, const std::string& dir) {
        const std::string graph = manifest_optional(manifest, "npu_graph");
        split_v10_opt = graph == "\"split_v10_opt\"";
        split_v9_opt_v2 = graph == "\"split_v9_opt_v2\"";
        npu_split = graph == "\"split_v1\"" || split_v9_opt_v2 || split_v10_opt;
        if (!npu_split) return;
        if (temporal || !skeleton) throw std::runtime_error("npu_graph needs a non-temporal skeleton model");
        if (split_v10_opt) { read_split_v10_opt(manifest, dir); return; }
        if (split_v9_opt_v2) { read_split_v9_opt_v2(manifest, dir); return; }
        split_hm_grid = std::stoi(manifest_value(manifest, "npu_heatmap_grid"));
        split_pose_grid = std::stoi(manifest_value(manifest, "npu_pose_grid"));
        split_vis_ch = std::stoi(manifest_value(manifest, "npu_vis_channels"));
        split_pose_ch = std::stoi(manifest_value(manifest, "npu_pose_channels"));
        // Resolution of the second mono map: 1/8 (late fusion; packages from before the key) or 1/4 (fuse_stage 2).
        const std::string mono_grid = manifest_optional(manifest, "npu_mono_grid");
        split_mono_grid = mono_grid.empty() ? split_hm_grid : std::stoi(mono_grid);
        if (split_mono_grid != kp_size / 8 && split_mono_grid != kp_size / 4)
            throw std::runtime_error("bad npu_mono_grid");
        if (split_hm_grid != kp_size / 8 || split_pose_grid <= 0 || split_vis_ch <= 0 || split_pose_ch <= 0)
            throw std::runtime_error("bad npu_graph split_v1 manifest entries");
        std::string file = manifest_value(manifest, "heads_onnx");
        file.erase(std::remove(file.begin(), file.end(), '"'), file.end());
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(1);  // ~0.3 MMAC per hand
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        heads = std::make_unique<Ort::Session>(env, (dir + "/" + file).c_str(), o);
    }
    void split_keypoints(const Models::KeypointCall* items, size_t count, int batch);
    // crop_angle models: off_axis_map input [1,2,G,G] (export_nirhands_onnx.py), G = off_axis_grid
    bool crop_angle = false;
    int off_axis_grid = 0;
    void read_crop_angle(const std::string& manifest) {
        crop_angle = manifest_optional(manifest, "crop_angle") == "true";
        if (!crop_angle) return;
        off_axis_grid = std::stoi(manifest_optional(manifest, "off_axis_grid"));
        if (off_axis_grid <= 0) throw std::runtime_error("bad off_axis_grid");
    }
    // Geometry::off_axis tiled over the grid, NCHW (ORT) or NHWC (QNN16 programs).
    std::vector<float> off_axis_map(const Geometry& g, bool nhwc) const {
        const size_t n = size_t(off_axis_grid) * off_axis_grid;
        std::vector<float> map(2 * n);
        // Diagnostics: NIRHANDS_OFF_AXIS="a,b" feeds constant off-axis values (units of 90 degrees) instead.
        static const char* forced_env = std::getenv("NIRHANDS_OFF_AXIS");
        double v[2] = {g.off_axis[0], g.off_axis[1]};
        if (forced_env) {
            double a = 0, b = 0;
            if (std::sscanf(forced_env, "%lf,%lf", &a, &b) == 2) { v[0] = a; v[1] = g.stereo ? b : 0.0; }
        }
        static const bool trace = std::getenv("NIRHANDS_TRACE_OFF_AXIS") != nullptr;
        if (trace) std::fprintf(stderr, "[off_axis] %.3f %.3f %d\n", g.off_axis[0], g.off_axis[1], int(g.stereo));
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 2; ++c) map[nhwc ? 2 * i + c : c * n + i] = float(v[c]);
        return map;
    }
    void read_temporal(const std::string& manifest) {
        temporal = manifest_arch(manifest) == "temporal_skeleton";
        if (!temporal) return;
        uses_dt = manifest_value(manifest, "temporal_dt") == "true";
        prior_dim = std::stoi(manifest_value(manifest, "prior_dim"));
        max_gap_s = std::stod(manifest_value(manifest, "max_gap_s"));
        const std::string shape = manifest_value(manifest, "hidden_shape");
        const std::regex number("[0-9]+");
        hidden_size = 1;
        for (std::sregex_iterator i(shape.begin(), shape.end(), number), end; i != end; ++i) {
            hidden_shape.push_back(std::stoll(i->str()));
            hidden_size *= size_t(hidden_shape.back());
        }
        if (hidden_shape.size() != 4 || hidden_shape[0] != 1 || hidden_shape[1] % 32 || hidden_shape[2] != hidden_shape[3])
            throw std::runtime_error("bad temporal hidden_shape");
        if (prior_dim != (uses_dt ? kPriorDimDt : kPriorDim)) throw std::runtime_error("bad temporal prior_dim");
        wide = std::stoi(manifest_value(manifest, "scale_wide"));
        const std::regex real("[-+]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][-+]?[0-9]+)?");
        auto numbers = [&](const std::string& key) {
            std::vector<double> v;
            const std::string text = manifest_value(manifest, key);
            for (std::sregex_iterator i(text.begin(), text.end(), real), end; i != end; ++i) v.push_back(std::stod(i->str()));
            return v;
        };
        root_w = numbers("prior_to_root_weight");
        root_b = numbers("prior_to_root_bias");
        if (root_w.size() != size_t(3 * prior_dim) || root_b.size() != 3) throw std::runtime_error("bad prior_to_root");
        ort_outputs = {"keypoints_hm", "disparity_hm", "visibility_logit", "palm_points", "angles", "scale"};
        for (int i = 0; i < hidden_shape[1] / 32; ++i) ort_outputs.push_back("hidden_out" + std::to_string(i));
    }
};

// One NPU keypoint call on copies (Models::keypoints in hybrid mode with set_npu_fallback).
struct Models::Impl::NpuJob {
    std::vector<float> input;
    Geometry geometry;
    TemporalState state;
    bool has_state = false, second_valid = false;
    double t = 0, ms = 0;
    std::chrono::steady_clock::time_point end{};
    float kp[2 * kJoints], disp[kJoints], vis[kJoints], kp_hm[2 * kJoints], disp_hm[kJoints];
};

// npu_graph split_v1: count hands in one NPU call of a `batch`-hand trunk program (unused slots are mono with zero
// crops), then heads.onnx and the usual host FK. Packing and unpacking follow export_nirhands_onnx.py
// npu_split_pack / npu_split_unpack.
void Models::Impl::split_keypoints(const Models::KeypointCall* items, size_t count, int batch) {
    if (split_v10_opt) { split_keypoints_v10_opt(items, count, batch); return; }
    if (split_v9_opt_v2) { split_keypoints_v9_opt_v2(items, count, batch); return; }
    if (!count) return;
    if (count > size_t(batch)) throw std::runtime_error("NIR NPU split call has more hands than the program batch");
    const int K = kp_size, G = K / 16, H = split_hm_grid, M = split_mono_grid, P = split_pose_grid, B = batch;
    const int J2 = 2 * kJoints, Cv = split_vis_ch, Cp = split_pose_ch;
    const size_t KK = size_t(K) * K;
    std::vector<float> mono16(size_t(B) * G * G, 1.0f), mono8(size_t(B) * M * M, 1.0f), crops(2 * size_t(B) * KK, 0.0f);
    std::vector<float> angles(crop_angle ? size_t(B) * off_axis_grid * off_axis_grid * 2 : 0, 0.0f);
    for (size_t h = 0; h < count; ++h) {
        std::memcpy(crops.data() + h * KK, items[h].input, KK * sizeof(float));                  // slot 0
        std::memcpy(crops.data() + (size_t(B) + h) * KK, items[h].input + KK, KK * sizeof(float));  // slot 1
        const float mono = items[h].second_valid ? 0.0f : 1.0f;
        std::fill_n(mono16.data() + h * G * G, G * G, mono);
        std::fill_n(mono8.data() + h * M * M, M * M, mono);
        if (crop_angle) {
            const auto a = off_axis_map(*items[h].geometry, true);
            std::copy(a.begin(), a.end(), angles.begin() + h * a.size());
        }
    }
    std::vector<Models::Buffer> in = {{mono16.data(), mono16.size() * sizeof(float)},
                                      {crops.data(), crops.size() * sizeof(float)},
                                      {mono8.data(), mono8.size() * sizeof(float)}};
    if (crop_angle) in.push_back({angles.data(), angles.size() * sizeof(float)});
    const auto out = run(1, in, items[0].geometry);
    // Outputs by size (QNN may reorder them): maps [1,H,B*H,42], vis_feat [B,Cv], pose_feat [1,P,B*P,Cp], NHWC.
    const float *maps = nullptr, *vis = nullptr, *pose = nullptr;
    for (const auto& o : out) {
        const size_t n = o.size() / sizeof(float);
        const float** slot = n == size_t(H) * B * H * J2 ? &maps : n == size_t(B) * Cv ? &vis
                             : n == size_t(P) * B * P * Cp ? &pose : nullptr;
        if (!slot || *slot) throw std::runtime_error("NIR NPU split output size mismatch");
        *slot = reinterpret_cast<const float*>(o.data());
    }
    if (out.size() != 3) throw std::runtime_error("NIR NPU split output count mismatch");
    // Per-hand NCHW heads inputs.
    const size_t N = count;
    std::vector<float> hm(N * J2 * H * H), vf(N * Cv), pf(N * Cp * P * P);
    for (size_t h = 0; h < N; ++h) {
        for (int c = 0; c < J2; ++c) for (int y = 0; y < H; ++y) for (int x = 0; x < H; ++x)
            hm[((h * J2 + c) * H + y) * H + x] = maps[((size_t(y) * B * H) + h * H + x) * J2 + c];
        std::copy_n(vis + h * Cv, Cv, vf.data() + h * Cv);
        for (int c = 0; c < Cp; ++c) for (int y = 0; y < P; ++y) for (int x = 0; x < P; ++x)
            pf[((h * Cp + c) * P + y) * P + x] = pose[((size_t(y) * B * P) + h * P + x) * Cp + c];
    }
    const int64_t hshape[4] = {int64_t(N), J2, H, H}, vshape[2] = {int64_t(N), Cv}, pshape[4] = {int64_t(N), Cp, P, P};
    Ort::Value hin[3] = {Ort::Value::CreateTensor<float>(mem, hm.data(), hm.size(), hshape, 4),
                         Ort::Value::CreateTensor<float>(mem, vf.data(), vf.size(), vshape, 2),
                         Ort::Value::CreateTensor<float>(mem, pf.data(), pf.size(), pshape, 4)};
    const char* hin_names[] = {"maps", "vis_feat", "pose_feat"};
    const char* hout_names[] = {"keypoints_hm", "disparity_hm", "visibility_logit", "palm_points", "angles", "scale"};
    auto r = heads->Run(Ort::RunOptions{nullptr}, hin_names, hin, 3, hout_names, 6);
    const float *kp_hm = r[0].GetTensorData<float>(), *disp_hm = r[1].GetTensorData<float>();
    const float *vis_logit = r[2].GetTensorData<float>(), *palm = r[3].GetTensorData<float>();
    const float *ang = r[4].GetTensorData<float>(), *scale = r[5].GetTensorData<float>();
    for (size_t h = 0; h < N; ++h) {
        const auto& it = items[h];
        std::memcpy(it.vis_logit, vis_logit + h * kJoints, kJoints * sizeof(float));
        if (it.kp_hm) std::memcpy(it.kp_hm, kp_hm + h * J2, J2 * sizeof(float));
        if (it.disp_hm) std::memcpy(it.disp_hm, disp_hm + h * kJoints, kJoints * sizeof(float));
        decode_skeleton(*it.geometry, mean_profile, kp_hm + h * J2, disp_hm + h * kJoints, palm + h * 18, ang + h * 30,
                        scale[h], it.kp, it.disp);
    }
}

// Pack up to batch hands for the V9 Opt v2 trunk, then run the CPU heads.
// Programs: the manifest's v9_hands-hand program (Run 1: v9_hands stereo pairs) and optional mixed programs
// (add_npu_keypoint_program: S stereo pairs, then M mono slots). Slots of a program: 0..S-1 view 0 of the pairs,
// S..2S-1 their view 1, 2S..2S+M-1 mono. A call uses the program with the fewest slots that holds its hands:
// stereo hands take pairs; mono hands (second_valid false) take a mono slot, else either side of an unused pair
// (masks 0, so StereoF8Fusion adds exactly 0 and the slot computes the same float function). The heads ignore a
// mono hand's view 1, which gets zeros.
const Models::Impl::V9Program* Models::Impl::pick_v9_program(int stereo, int mono) const {
    const V9Program* best = nullptr;
    for (const auto& p : v9_programs) {
        if (stereo > p.stereo || mono > p.mono + 2 * (p.stereo - stereo)) continue;
        const int slots = 2 * p.stereo + p.mono;
        if (!best || slots < 2 * best->stereo + best->mono || (slots == 2 * best->stereo + best->mono && p.mono > best->mono))
            best = &p;
    }
    return best;
}

void Models::Impl::split_keypoints_v9_opt_v2(const Models::KeypointCall* items, size_t count, int batch) {
    if (!count) return;
    if (count > size_t(batch) || batch != v9_hands)
        throw std::runtime_error("NIR NPU split_v9_opt_v2 call does not match the program batch");
    const int N = int(count);
    int n_stereo = 0;
    for (int h = 0; h < N; ++h) n_stereo += items[h].second_valid ? 1 : 0;
    const V9Program* prog = pick_v9_program(n_stereo, N - n_stereo);
    if (!prog) throw std::runtime_error("no split_v9_opt_v2 program holds this hand combination");
    const int S = prog->stereo, M = prog->mono, SL = 2 * S + M;
    // slot[h][v]: program slot of hand h's view v (-1: none); pair p of stereo hands, mono slots, free pair sides.
    std::vector<std::array<int, 2>> slot(size_t(N), {-1, -1});
    int next_pair = 0, next_mono = 0;
    for (int h = 0; h < N; ++h)
        if (items[h].second_valid) { slot[h] = {next_pair, S + next_pair}; ++next_pair; }
    std::vector<int> free_sides;
    for (int p = next_pair; p < S; ++p) { free_sides.push_back(p); free_sides.push_back(S + p); }
    size_t next_side = 0;
    for (int h = 0; h < N; ++h)
        if (!items[h].second_valid) slot[h][0] = next_mono < M ? 2 * S + next_mono++ : free_sides.at(next_side++);
    const int K = kp_size, R = v9_rows, W = v9_cols, IC = vo_in_c;
    const int R4 = R / 4, W4 = W / 4;
    const int HH = vo_hm_h, HW = vo_hm_w, HC = vo_hm_c, SH = vo_s_h, SW = vo_s_w, SC = vo_s_c;
    const int FH = vo_f_h, FW = vo_f_w, FC = vo_f_c;
    const size_t KK = size_t(K) * K, RW = size_t(R) * W;
    // Rows K -> R: F.interpolate bilinear, align_corners=False (V9OptDSPModules._trunk); width unchanged.
    // Both views of every hand: the heads take crops [N,2,R,W].
    std::vector<float> crops(size_t(N) * 2 * RW);
    const double scale = double(K) / R;
    for (int y = 0; y < R; ++y) {
        const double src = std::max(0.0, (y + 0.5) * scale - 0.5);
        const int y0 = std::min(int(src), K - 1), y1 = std::min(y0 + 1, K - 1);
        const float w1 = float(src - y0), w0 = 1.0f - w1;
        for (int h = 0; h < N; ++h)
            for (int v = 0; v < 2; ++v) {
                const float* a = items[h].input + v * KK + size_t(y0) * K;
                const float* b = items[h].input + v * KK + size_t(y1) * K;
                float* d = crops.data() + (size_t(h) * 2 + v) * RW + size_t(y) * W;
                for (int x = 0; x < W; ++x) d[x] = w0 * a[x] + w1 * b[x];
            }
    }
    // NPU input NHWC [SL, R/4, W/4, IC]: channel dy*4+dx = crop[4y+dy, 4x+dx] (nn.PixelUnshuffle(4)); rest zero.
    std::vector<float> s2d(size_t(SL) * R4 * W4 * IC, 0.0f);
    for (int h = 0; h < N; ++h)
        for (int v = 0; v < 2; ++v) {
            const int k = 2 * h + v, sl = slot[h][v];
            if (sl < 0) continue;
            for (int y = 0; y < R4; ++y)
                for (int dy = 0; dy < 4; ++dy) {
                    const float* row = crops.data() + size_t(k) * RW + size_t(4 * y + dy) * W;
                    float* dst = s2d.data() + (size_t(sl) * R4 + y) * W4 * IC + dy * 4;
                    for (int x = 0; x < W4; ++x)
                        for (int dx = 0; dx < 4; ++dx) dst[size_t(x) * IC + dx] = row[4 * x + dx];
                }
        }
    std::vector<float> geo(static_cast<size_t>(N) * 8), sv(static_cast<size_t>(N));
    for (int h = 0; h < N; ++h) {
        const Geometry& g = *items[h].geometry;
        const float row[8] = {float(g.camera.f), float(g.camera.offset[0]), float(g.camera.offset[1]),
                              float(g.baseline_m), float(g.center_depth_m), g.mirrored ? 1.0f : 0.0f,
                              float(g.off_axis[0]), float(g.off_axis[1])};
        std::copy(row, row + 8, geo.begin() + h * 8);
        sv[h] = items[h].second_valid ? 1.0f : 0.0f;
    }
    // glare_masks NHWC [2S, HH, HW, vo_mask_c], stereo pairs only: row p = 1 - sat1, row S + p = 1 - sat0.
    const int MC = vo_mask_c;
    std::vector<float> masks(size_t(2) * S * HH * HW * MC, 0.0f);
    constexpr float kSatLevel = 0.92f;
    constexpr float kInv64 = 1.0f / 64.0f;
    for (int h = 0; h < N; ++h) {
        if (!items[h].second_valid) continue;
        for (int v = 0; v < 2; ++v) {
            // v=0 computes sat0 -> partner row S+p (= slot[h][1]); v=1 computes sat1 -> row p (= slot[h][0]).
            const float* crop = crops.data() + size_t(2 * h + v) * RW;
            const int dst_slot = slot[h][1 - v];
            for (int y = 0; y < HH; ++y)
                for (int x = 0; x < HW; ++x) {
                    int sat_cnt = 0;
                    for (int dy = 0; dy < 8; ++dy) {
                        const float* r = crop + size_t(8 * y + dy) * W + 8 * x;
                        for (int dx = 0; dx < 8; ++dx) sat_cnt += (r[dx] > kSatLevel) ? 1 : 0;
                    }
                    const float m = 1.0f - float(sat_cnt) * kInv64;
                    float* dst = masks.data() + ((size_t(dst_slot) * HH + y) * HW + x) * MC;
                    std::fill(dst, dst + MC, m);
                }
        }
    }
    std::vector<Models::Buffer> request{{s2d.data(), s2d.size() * sizeof(float)}};
    if (S) request.push_back({masks.data(), masks.size() * sizeof(float)});
    const auto out = run(prog->run, request, items[0].geometry);
    if (out.size() != 3) throw std::runtime_error("NIR NPU split_v9_opt_v2 output count mismatch");
    const size_t want_hm = size_t(HH) * SL * HW * HC, want_s = size_t(SH) * SL * SW * SC;
    const size_t want_f = size_t(SL) * FH * FW * FC;
    const auto &out_hm = out[size_t(prog->out_hm)], &out_s = out[size_t(prog->out_s)], &out_f = out[size_t(prog->out_f)];
    if (out_hm.size() != want_hm * sizeof(float) || out_s.size() != want_s * sizeof(float) ||
        out_f.size() != want_f * sizeof(float))
        throw std::runtime_error("NIR NPU split_v9_opt_v2 output size mismatch");
    const float* ohm = reinterpret_cast<const float*>(out_hm.data());
    const float* os = reinterpret_cast<const float*>(out_s.data());
    const float* of = reinterpret_cast<const float*>(out_f.data());
    // heads inputs, NCHW per hand: hm_disp [N,2,HC,HH,HW], s_feat [N,2,SC,SH,SW], f16_pool [N,2,FC].
    std::vector<float> hm(size_t(N) * 2 * HC * HH * HW, 0.0f), hs(size_t(N) * 2 * SC * SH * SW, 0.0f);
    std::vector<float> hp(size_t(N) * 2 * FC, 0.0f);
    const float inv = 1.0f / float(FH * FW);
    for (int h = 0; h < N; ++h)
        for (int v = 0; v < 2; ++v) {
            const int k = 2 * h + v;
            const int sl = slot[h][v];
            if (sl < 0) continue;
            for (int y = 0; y < HH; ++y)
                for (int x = 0; x < HW; ++x) {
                    const float* src = ohm + ((size_t(y) * SL * HW + size_t(sl) * HW) + x) * HC;
                    for (int c = 0; c < HC; ++c) hm[((size_t(k) * HC + c) * HH + y) * HW + x] = src[c];
                }
            for (int y = 0; y < SH; ++y)
                for (int x = 0; x < SW; ++x) {
                    const float* src = os + ((size_t(y) * SL * SW + size_t(sl) * SW) + x) * SC;
                    for (int c = 0; c < SC; ++c) hs[((size_t(k) * SC + c) * SH + y) * SW + x] = src[c];
                }
            float* pool = hp.data() + size_t(k) * FC;
            for (int p = 0; p < FH * FW; ++p) {
                const float* src = of + (size_t(sl) * FH * FW + p) * FC;
                for (int c = 0; c < FC; ++c) pool[c] += src[c];
            }
            for (int c = 0; c < FC; ++c) pool[c] *= inv;
        }
    const int64_t hshape[5] = {N, 2, HC, HH, HW}, sshape5[5] = {N, 2, SC, SH, SW}, pshape[3] = {N, 2, FC};
    const int64_t cshape[4] = {N, 2, R, W}, gshape[2] = {N, 8}, sshape[1] = {N};
    Ort::Value hin[6] = {Ort::Value::CreateTensor<float>(mem, hm.data(), hm.size(), hshape, 5),
                         Ort::Value::CreateTensor<float>(mem, hs.data(), hs.size(), sshape5, 5),
                         Ort::Value::CreateTensor<float>(mem, hp.data(), hp.size(), pshape, 3),
                         Ort::Value::CreateTensor<float>(mem, crops.data(), crops.size(), cshape, 4),
                         Ort::Value::CreateTensor<float>(mem, geo.data(), geo.size(), gshape, 2),
                         Ort::Value::CreateTensor<float>(mem, sv.data(), sv.size(), sshape, 1)};
    const char* hin_names[] = {"hm_disp_pose",
                               "s_feat", "f16_pool", "crops", "geometry", "second_valid"};
    const char* hout_names[] = {"keypoints", "disparity", "visibility_logit", "keypoints_hm", "disparity_hm",
                                "correct_side_logit"};
    auto r = heads->Run(Ort::RunOptions{nullptr}, hin_names, hin, 6, hout_names, vo_side ? 6 : 5);
    const size_t joint_count = count * kJoints;
    const size_t sizes[] = {2 * joint_count, joint_count, joint_count, 2 * joint_count, joint_count, count};
    for (size_t i = 0; i < r.size(); ++i) {
        const auto info = r[i].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetElementCount() != sizes[i])
            throw std::runtime_error("NIR split_v9_opt_v2 head output shape or type mismatch");
    }
    const float* side = vo_side ? r[5].GetTensorData<float>() : nullptr;
    const float *kp = r[0].GetTensorData<float>(), *disp = r[1].GetTensorData<float>();
    const float *vis = r[2].GetTensorData<float>(), *kp_hm = r[3].GetTensorData<float>();
    const float *disp_hm = r[4].GetTensorData<float>();
    for (int h = 0; h < N; ++h) {
        const auto& it = items[h];
        std::memcpy(it.kp, kp + size_t(h) * 2 * kJoints, 2 * kJoints * sizeof(float));
        std::memcpy(it.disp, disp + size_t(h) * kJoints, kJoints * sizeof(float));
        std::memcpy(it.vis_logit, vis + size_t(h) * kJoints, kJoints * sizeof(float));
        if (it.kp_hm) std::memcpy(it.kp_hm, kp_hm + size_t(h) * 2 * kJoints, 2 * kJoints * sizeof(float));
        if (it.disp_hm) std::memcpy(it.disp_hm, disp_hm + size_t(h) * kJoints, kJoints * sizeof(float));
        if (it.side_logit && side) *it.side_logit = side[h];
    }
}

// npu_graph split_v10_opt (V12 student): 4-output zero-concat CDSP trunk -> native C++ V12Heads (or heads.onnx fallback).
void Models::Impl::split_keypoints_v10_opt(const Models::KeypointCall* items, size_t count, int batch) {
    if (!count) return;
    if (count > size_t(batch) || batch != v9_hands)
        throw std::runtime_error("NIR NPU split_v10_opt call has more hands than the program batch");
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const int N = int(count);
    int n_stereo = 0;
    for (int h = 0; h < N; ++h) n_stereo += items[h].second_valid ? 1 : 0;
    const V9Program* prog = pick_v9_program(n_stereo, N - n_stereo);
    if (!prog) throw std::runtime_error("no split_v10_opt program holds this hand combination");
    const int S = prog->stereo, M = prog->mono, SL = 2 * S + M;
    std::vector<std::array<int, 2>> slot_of(size_t(N), {-1, -1});
    int next_pair = 0, next_mono = 0;
    for (int h = 0; h < N; ++h)
        if (items[h].second_valid) { slot_of[h] = {next_pair, S + next_pair}; ++next_pair; }
    std::vector<int> free_sides;
    for (int p_idx = next_pair; p_idx < S; ++p_idx) { free_sides.push_back(p_idx); free_sides.push_back(S + p_idx); }
    size_t next_side = 0;
    for (int h = 0; h < N; ++h)
        if (!items[h].second_valid) slot_of[h][0] = next_mono < M ? 2 * S + next_mono++ : free_sides.at(next_side++);
    const int K = kp_size, R = v9_rows, W = v9_cols, IC = vo_in_c, MC = vo_mask_c;
    const int HH = vo_hm_h, HW = vo_hm_w, HC = vo_hm_c;
    const int SC = vo_s_c;
    const int PH = vo_pose_h, PW = vo_pose_w, PC = vo_pose_c;
    const int FH = vo_f_h, FW = vo_f_w, FC = vo_f_c;
    const size_t KK = size_t(K) * K, RW = size_t(R) * W;
    const bool square = R == K;

    std::vector<float> geo(static_cast<size_t>(N) * 8), sv(static_cast<size_t>(N));
    for (int h = 0; h < N; ++h) {
        const Geometry& g = *items[h].geometry;
        const float row[8] = {float(g.camera.f), float(g.camera.offset[0]), float(g.camera.offset[1]),
                              float(g.baseline_m), float(g.center_depth_m), g.mirrored ? 1.0f : 0.0f,
                              float(g.off_axis[0]), float(g.off_axis[1])};
        std::copy(row, row + 8, geo.begin() + h * 8);
        sv[h] = items[h].second_valid ? 1.0f : 0.0f;
    }

    std::vector<float> crops, raw_sat_r, raw_luma_r, valid_r;
    constexpr float kInv255 = 1.0f / 255.0f;
    if (!square) {
        crops.assign(size_t(N) * 2 * RW, 0.0f);
        raw_sat_r.assign(size_t(N) * 2 * RW, 0.0f);
        raw_luma_r.assign(size_t(N) * 2 * RW, 0.0f);
        valid_r.assign(size_t(N) * 2 * RW, 0.0f);
        const double scale = double(K) / R;
        for (int y = 0; y < R; ++y) {
            const double src = std::max(0.0, (y + 0.5) * scale - 0.5);
            const int y0 = std::min(int(src), K - 1), y1 = std::min(y0 + 1, K - 1);
            const float w1 = float(src - y0), w0 = 1.0f - w1;
            for (int h = 0; h < N; ++h) {
                const uint8_t* rc_base = items[h].raw_crop;
                const uint8_t* vm_base = items[h].valid;
                for (int v = 0; v < 2; ++v) {
                    const size_t k = size_t(h) * 2 + v;
                    const float* a = items[h].input + v * KK + size_t(y0) * K;
                    const float* b = items[h].input + v * KK + size_t(y1) * K;
                    float* dc = crops.data() + k * RW + size_t(y) * W;
                    for (int x = 0; x < W; ++x) dc[x] = w0 * a[x] + w1 * b[x];

                    const float v_scale = (v == 0) ? 1.0f : sv[h];
                    float* ds = raw_sat_r.data() + k * RW + size_t(y) * W;
                    float* dl = raw_luma_r.data() + k * RW + size_t(y) * W;
                    float* dv = valid_r.data() + k * RW + size_t(y) * W;
                    if (v_scale == 0.0f) continue;
                    if (rc_base) {
                        const uint8_t* r0 = rc_base + v * KK + size_t(y0) * K;
                        const uint8_t* r1 = rc_base + v * KK + size_t(y1) * K;
                        const uint8_t* m0 = vm_base ? (vm_base + v * KK + size_t(y0) * K) : nullptr;
                        const uint8_t* m1 = vm_base ? (vm_base + v * KK + size_t(y1) * K) : nullptr;
                        for (int x = 0; x < W; ++x) {
                            const float s0 = (r0[x] >= 249) ? 1.0f : 0.0f;
                            const float s1 = (r1[x] >= 249) ? 1.0f : 0.0f;
                            ds[x] = (w0 * s0 + w1 * s1) * v_scale;
                            dl[x] = (w0 * (float(r0[x]) * kInv255) + w1 * (float(r1[x]) * kInv255)) * v_scale;
                            const float m0f = m0 ? (m0[x] ? 1.0f : 0.0f) : 1.0f;
                            const float m1f = m1 ? (m1[x] ? 1.0f : 0.0f) : 1.0f;
                            dv[x] = (w0 * m0f + w1 * m1f) * v_scale;
                        }
                    } else {
                        std::fill(dl, dl + W, 0.5f * v_scale);
                        std::fill(dv, dv + W, v_scale);
                    }
                }
            }
        }
    }

    std::vector<float> s2d(size_t(SL) * HH * HW * IC, 0.0f);
    std::vector<float> sat4(size_t(N) * 2 * HH * HW, 0.0f);
    constexpr float kInv16 = 1.0f / 16.0f;
    for (int h = 0; h < N; ++h) {
        const Geometry& g = *items[h].geometry;
        for (int v = 0; v < 2; ++v) {
            const int slot = slot_of[h][v];
            if (slot < 0) continue;
            const int k = 2 * h + v;
            const float oa = float(g.off_axis[v]);
            const float v_scale = (v == 0) ? 1.0f : sv[h];
            const float* cin = square ? items[h].input + v * KK : crops.data() + size_t(k) * RW;
            const uint8_t* rc = (square && v_scale != 0.0f && items[h].raw_crop) ? items[h].raw_crop + v * KK : nullptr;
            const uint8_t* vm = (rc && items[h].valid) ? items[h].valid + v * KK : nullptr;
            for (int y = 0; y < HH; ++y) {
                float* dst_row = s2d.data() + (size_t(slot) * HH + y) * HW * IC;
                float* sat4_row = sat4.data() + (size_t(k) * HH + y) * HW;
                for (int x = 0; x < HW; ++x) {
                    float* dst = dst_row + size_t(x) * IC;
                    float s_sum = 0.0f, l_sum = 0.0f, v_sum = 0.0f;
                    for (int dy = 0; dy < 4; ++dy) {
                        const size_t off = size_t(4 * y + dy) * W + 4 * x;
                        const float* cr = cin + off;
                        for (int dx = 0; dx < 4; ++dx) dst[dy * 4 + dx] = cr[dx];
                        if (!square) {
                            const size_t koff = size_t(k) * RW + off;
                            const float* sr = raw_sat_r.data() + koff;
                            const float* lr = raw_luma_r.data() + koff;
                            const float* vr = valid_r.data() + koff;
                            for (int dx = 0; dx < 4; ++dx) {
                                s_sum += sr[dx];
                                l_sum += lr[dx];
                                v_sum += vr[dx];
                            }
                        } else if (rc) {
                            const uint8_t* r = rc + off;
                            for (int dx = 0; dx < 4; ++dx) {
                                s_sum += (r[dx] >= 249) ? 1.0f : 0.0f;
                                l_sum += float(r[dx]);
                                v_sum += vm ? (vm[off + dx] ? 1.0f : 0.0f) : 1.0f;
                            }
                        }
                    }
                    float s4, l4, v4;
                    if (!square) {
                        s4 = s_sum * kInv16; l4 = l_sum * kInv16; v4 = v_sum * kInv16;
                    } else if (rc) {
                        s4 = s_sum * kInv16 * v_scale; l4 = l_sum * (kInv255 * kInv16) * v_scale; v4 = v_sum * kInv16 * v_scale;
                    } else {
                        s4 = 0.0f; l4 = 0.5f * v_scale; v4 = v_scale;
                    }
                    sat4_row[x] = s4;
                    dst[16] = s4;
                    dst[17] = l4;
                    dst[18] = v4;
                    dst[19] = oa;
                }
            }
        }
    }

    std::vector<float> masks;
    std::vector<Models::Buffer> in = {{s2d.data(), s2d.size() * sizeof(float)}};
    if (S > 0) {
        masks.assign(size_t(2) * S * PH * PW * MC, 0.0f);
        for (int h = 0; h < N; ++h) {
            if (!items[h].second_valid) continue;
            const int pair_idx = slot_of[h][0];
            for (int v = 0; v < 2; ++v) {
                const int dst_slot = (v == 1) ? pair_idx : (S + pair_idx);
                for (int y = 0; y < PH; ++y)
                    for (int x = 0; x < PW; ++x) {
                        float* dst = masks.data() + ((size_t(dst_slot) * PH + y) * PW + x) * MC;
                        std::fill(dst, dst + MC, 1.0f);
                    }
            }
        }
        in.push_back({masks.data(), masks.size() * sizeof(float)});
    }
    const auto t1 = Clock::now();
    std::vector<float> hm, sfeat, pose;
    std::vector<float> hp(size_t(N) * 2 * FC, 0.0f);
    // Reads every output block once with memcpy (wide loads: the DSP exchange memory is uncached) into a small
    // cached scratch, then transposes / pools from there. Same arithmetic and order as before.
    std::vector<float> scratch;
    auto consume = [&](const std::vector<Models::Buffer>& out) {
        if (out.size() != 4) throw std::runtime_error("NIR NPU split_v10_opt output count mismatch (expected 4)");
        // Raw U16 outputs (Buffer::scale != 0) take 2 bytes per value instead of 4.
        auto esize = [](const Models::Buffer& b) { return b.scale != 0.0f ? sizeof(uint16_t) : sizeof(float); };
        if (out[prog->out_hm].bytes != size_t(HH) * SL * HW * HC * esize(out[prog->out_hm]) ||
            out[prog->out_s].bytes != size_t(HH) * SL * HW * SC * esize(out[prog->out_s]) ||
            out[prog->out_pose].bytes != size_t(PH) * SL * PW * PC * esize(out[prog->out_pose]) ||
            out[prog->out_f].bytes != size_t(FH) * SL * FW * FC * esize(out[prog->out_f]))
            throw std::runtime_error("NIR NPU split_v10_opt output size mismatch");
        // Copy n values starting at element `at` of an output into the cached scratch as float. U16 codes are
        // dequantized exactly as the DSP's float32 OUTPUT_U16 does: float(code - zero_point) * scale.
        std::vector<uint16_t> codes;
        auto load_row = [&](const Models::Buffer& b, size_t at, size_t n, float* dst) {
            if (b.scale == 0.0f) {
                std::memcpy(dst, static_cast<const float*>(b.data) + at, sizeof(float) * n);
                return;
            }
            codes.resize(n);
            std::memcpy(codes.data(), static_cast<const uint16_t*>(b.data) + at, sizeof(uint16_t) * n);
            if (b.scale < 0.0f) {  // raw binary16 (Q16_IO_RAW_F16): widening is exact, as the DSP's CAST_F32 was
                half_to_float(codes.data(), n, dst);
                return;
            }
            const float scale = b.scale;
            const int32_t zp = b.zero_point;
            for (size_t i = 0; i < n; ++i) dst[i] = float(int32_t(codes[i]) - zp) * scale;
        };
        auto unpack_w = [&](const Models::Buffer& bytes, int H, int Wd, int C, std::vector<float>& dst_all) {
            dst_all.assign(size_t(N) * 2 * C * H * Wd, 0.0f);
            scratch.resize(size_t(Wd) * C);
            for (int h = 0; h < N; ++h)
                for (int v = 0; v < 2; ++v) {
                    const int slot = slot_of[h][v];
                    if (slot < 0) continue;
                    const int k = 2 * h + v;
                    float* dst = dst_all.data() + size_t(k) * C * H * Wd;
                    for (int y = 0; y < H; ++y) {
                        load_row(bytes, (size_t(y) * SL + slot) * Wd * C, size_t(Wd) * C, scratch.data());
                        // NHWC row -> C rows of Wd: 4x4 register transposes (pure moves), scalar for the rest.
                        const float* sc = scratch.data();
                        const size_t plane = size_t(H) * Wd;
                        float* out0 = dst + size_t(y) * Wd;
                        int c = 0;
#if defined(__aarch64__)
                        for (; c + 4 <= C; c += 4) {
                            float* r0 = out0 + size_t(c) * plane;
                            int x = 0;
                            for (; x + 4 <= Wd; x += 4) {
                                const float32x4_t p0 = vld1q_f32(sc + size_t(x) * C + c);
                                const float32x4_t p1 = vld1q_f32(sc + size_t(x + 1) * C + c);
                                const float32x4_t p2 = vld1q_f32(sc + size_t(x + 2) * C + c);
                                const float32x4_t p3 = vld1q_f32(sc + size_t(x + 3) * C + c);
                                const float32x4_t t0 = vtrn1q_f32(p0, p1), t1 = vtrn2q_f32(p0, p1);
                                const float32x4_t t2 = vtrn1q_f32(p2, p3), t3 = vtrn2q_f32(p2, p3);
                                const float64x2_t d0 = vreinterpretq_f64_f32(t0), d1 = vreinterpretq_f64_f32(t1);
                                const float64x2_t d2 = vreinterpretq_f64_f32(t2), d3 = vreinterpretq_f64_f32(t3);
                                vst1q_f32(r0 + x, vreinterpretq_f32_f64(vtrn1q_f64(d0, d2)));
                                vst1q_f32(r0 + plane + x, vreinterpretq_f32_f64(vtrn1q_f64(d1, d3)));
                                vst1q_f32(r0 + 2 * plane + x, vreinterpretq_f32_f64(vtrn2q_f64(d0, d2)));
                                vst1q_f32(r0 + 3 * plane + x, vreinterpretq_f32_f64(vtrn2q_f64(d1, d3)));
                            }
                            for (; x < Wd; ++x)
                                for (int k = 0; k < 4; ++k) r0[k * plane + x] = sc[size_t(x) * C + c + k];
                        }
#endif
                        for (; c < C; ++c) {
                            float* row = out0 + size_t(c) * plane;
                            for (int x = 0; x < Wd; ++x) row[x] = sc[size_t(x) * C + c];
                        }
                    }
                }
        };
        unpack_w(out[prog->out_hm], HH, HW, HC, hm);
        unpack_w(out[prog->out_s], HH, HW, SC, sfeat);
        unpack_w(out[prog->out_pose], PH, PW, PC, pose);
        const double inv_f = 1.0 / double(FH * FW);
        std::vector<double> acc_f(FC);
        scratch.resize(size_t(FW) * FC);
        for (int h = 0; h < N; ++h)
            for (int v = 0; v < 2; ++v) {
                const int slot = slot_of[h][v];
                if (slot < 0) continue;
                const int k = 2 * h + v;
                std::fill(acc_f.begin(), acc_f.end(), 0.0);
                for (int y = 0; y < FH; ++y) {
                    load_row(out[prog->out_f], (size_t(y) * SL + slot) * FW * FC, size_t(FW) * FC, scratch.data());
                    for (int x = 0; x < FW; ++x) {
                        const float* src = scratch.data() + size_t(x) * FC;
                        for (int c = 0; c < FC; ++c) acc_f[c] += double(src[c]);
                    }
                }
                float* pool = hp.data() + size_t(k) * FC;
                for (int c = 0; c < FC; ++c) pool[c] = float(acc_f[c] * inv_f);
            }
        // NIRHANDS_UNPACK_CHECK=1: redo the unpack with the former direct indexing and compare (bit-exact expected).
        static const bool unpack_check = std::getenv("NIRHANDS_UNPACK_CHECK") != nullptr;
        if (unpack_check) {
            static long checks = 0, mismatches = 0;
            auto at = [](const Models::Buffer& b, size_t i) {
                if (b.scale < 0.0f) {
                    float f;
                    half_to_float(static_cast<const uint16_t*>(b.data) + i, 1, &f);
                    return f;
                }
                return b.scale == 0.0f ? static_cast<const float*>(b.data)[i]
                                       : float(int32_t(static_cast<const uint16_t*>(b.data)[i]) - b.zero_point) * b.scale;
            };
            auto ref_w = [&](const Models::Buffer& bytes, int H, int Wd, int C, const std::vector<float>& got) {
                for (int h = 0; h < N; ++h)
                    for (int v = 0; v < 2; ++v) {
                            const int slot = slot_of[h][v];
                        if (slot < 0) continue;
                        const int k = 2 * h + v;
                        const float* dst = got.data() + size_t(k) * C * H * Wd;
                        for (int y = 0; y < H; ++y)
                            for (int x = 0; x < Wd; ++x)
                                for (int c = 0; c < C; ++c)
                                {
                                    const float want = at(bytes, ((size_t(y) * SL + slot) * Wd + x) * C + c);
                                    mismatches += std::memcmp(&dst[(size_t(c) * H + y) * Wd + x], &want, 4) != 0;
                                }
                    }
            };
            ref_w(out[prog->out_hm], HH, HW, HC, hm);
            ref_w(out[prog->out_s], HH, HW, SC, sfeat);
            ref_w(out[prog->out_pose], PH, PW, PC, pose);
            for (int h = 0; h < N; ++h)
                for (int v = 0; v < 2; ++v) {
                    const int slot = slot_of[h][v];
                    if (slot < 0) continue;
                    const int k = 2 * h + v;
                    std::vector<double> acc(FC, 0.0);
                    for (int y = 0; y < FH; ++y)
                        for (int x = 0; x < FW; ++x)
                            for (int c = 0; c < FC; ++c)
                                acc[c] += double(at(out[prog->out_f], ((size_t(y) * SL + slot) * FW + x) * FC + c));
                    for (int c = 0; c < FC; ++c) {
                        const float want = float(acc[c] * inv_f);
                        mismatches += std::memcmp(&want, &hp[size_t(k) * FC + c], 4) != 0;
                    }
                }
            if (++checks % 300 == 0)
                std::fprintf(stderr, "[unpack check] %ld calls, %ld mismatching values\n", checks, mismatches);
        }
    };
    if (run_view) {
        run_view(prog->run, in, items[0].geometry, consume);
    } else {
        const auto out = run(prog->run, in, items[0].geometry);
        std::vector<Models::Buffer> views;
        for (const auto& o : out) views.push_back({o.data(), o.size()});
        consume(views);
    }
    const auto t2 = Clock::now();

    const auto t3 = Clock::now();
    std::vector<float> kp_buf(size_t(N) * 2 * kJoints), disp_buf(size_t(N) * kJoints), vis_buf(size_t(N) * kJoints);
    std::vector<float> kphm_buf(size_t(N) * 2 * kJoints), disphm_buf(size_t(N) * kJoints);
    std::vector<float> exist_buf(size_t(N), 0.f), side_buf(size_t(N), 0.f);
    bool have_exist = false, have_side = false;
    if (v12_heads) {
        const bool want_tok = std::any_of(items, items + N, [](const auto& it) { return it.joint_tokens != nullptr; });
        const bool want_prof = std::any_of(items, items + N, [](const auto& it) { return it.profile != nullptr; });
        const bool want_vmax = std::any_of(items, items + N, [](const auto& it) { return it.vis_max != nullptr; });
        const bool want_rf = std::any_of(items, items + N, [](const auto& it) { return it.rel_feats != nullptr; });
        const bool want_c3d = std::any_of(items, items + N, [](const auto& it) { return it.cand_3d != nullptr; });
        const bool want_cp = std::any_of(items, items + N, [](const auto& it) { return it.cand_probs != nullptr; });
        const bool want_cv = std::any_of(items, items + N, [](const auto& it) { return it.cand_valid != nullptr; });
        const int dm = v12_heads->config().d_model;
        std::vector<float> tok_buf(want_tok ? size_t(N) * kJoints * dm : 0);
        std::vector<float> prof_buf(want_prof ? size_t(N) * 33 : 0);
        std::vector<float> vmax_buf(want_vmax ? size_t(N) * kJoints : 0);
        std::vector<float> rf_buf(want_rf ? size_t(N) * kJoints * 8 : 0);
        std::vector<float> c3d_buf(want_c3d ? size_t(N) * kJoints * 9 * 3 : 0);
        std::vector<float> cp_buf(want_cp ? size_t(N) * kJoints * 9 : 0);
        std::vector<uint8_t> cv_buf(want_cv ? size_t(N) * kJoints * 9 : 0);
        V12HeadsInputs hin{hm.data(), sfeat.data(), pose.data(), hp.data(), sat4.data(), geo.data(), sv.data()};
        V12HeadsOutputs hout;
        hout.keypoints = kp_buf.data();
        hout.disparity = disp_buf.data();
        hout.visibility_logit = vis_buf.data();
        hout.keypoints_hm = kphm_buf.data();
        hout.disparity_hm = disphm_buf.data();
        hout.hand_existence_logit = vo_exist ? exist_buf.data() : nullptr;
        hout.correct_side_logit = vo_side ? side_buf.data() : nullptr;
        hout.joint_tokens = want_tok ? tok_buf.data() : nullptr;
        hout.profile = want_prof ? prof_buf.data() : nullptr;
        hout.vis_max = want_vmax ? vmax_buf.data() : nullptr;
        hout.rel_feats = want_rf ? rf_buf.data() : nullptr;
        hout.cand_3d = want_c3d ? c3d_buf.data() : nullptr;
        hout.cand_probs = want_cp ? cp_buf.data() : nullptr;
        hout.cand_valid = want_cv ? cv_buf.data() : nullptr;
        v12_heads->run(N, hin, hout);
        have_exist = vo_exist;
        have_side = vo_side;
        for (int h = 0; h < N; ++h) {
            const auto& it = items[h];
            if (it.joint_tokens) std::memcpy(it.joint_tokens, tok_buf.data() + size_t(h) * kJoints * dm, sizeof(float) * kJoints * dm);
            if (it.profile) std::memcpy(it.profile, prof_buf.data() + size_t(h) * 33, sizeof(float) * 33);
            if (it.vis_max) std::memcpy(it.vis_max, vmax_buf.data() + size_t(h) * kJoints, sizeof(float) * kJoints);
            if (it.rel_feats) std::memcpy(it.rel_feats, rf_buf.data() + size_t(h) * kJoints * 8, sizeof(float) * kJoints * 8);
            if (it.cand_3d) std::memcpy(it.cand_3d, c3d_buf.data() + size_t(h) * kJoints * 9 * 3, sizeof(float) * kJoints * 9 * 3);
            if (it.cand_probs) std::memcpy(it.cand_probs, cp_buf.data() + size_t(h) * kJoints * 9, sizeof(float) * kJoints * 9);
            if (it.cand_valid) std::memcpy(it.cand_valid, cv_buf.data() + size_t(h) * kJoints * 9, size_t(kJoints * 9));
        }
    } else if (v14_heads) {
        if (HH != v14_heads->hm_h() || HW != v14_heads->hm_w())
            throw std::runtime_error("heads.v14w map size does not match the trunk outputs");
        V14HeadsInputs hin{hm.data(), sfeat.data(), pose.data(), hp.data(), sat4.data(), geo.data(), sv.data()};
        V14HeadsOutputs hout;
        hout.keypoints = kp_buf.data();
        hout.disparity = disp_buf.data();
        hout.visibility_logit = vis_buf.data();
        hout.keypoints_hm = kphm_buf.data();
        hout.disparity_hm = disphm_buf.data();
        hout.hand_existence_logit = vo_exist ? exist_buf.data() : nullptr;
        hout.correct_side_logit = vo_side ? side_buf.data() : nullptr;
        v14_heads->run(N, hin, hout);
        have_exist = vo_exist;
        have_side = vo_side;
    } else {
        const int64_t hshape[5] = {N, 2, HC, HH, HW}, sfshape[5] = {N, 2, SC, HH, HW}, poseshape[5] = {N, 2, PC, PH, PW};
        const int64_t pshape[3] = {N, 2, FC}, satshape[4] = {N, 2, HH, HW}, gshape[2] = {N, 8}, sshape[1] = {N};
        Ort::Value hin[7] = {Ort::Value::CreateTensor<float>(mem, hm.data(), hm.size(), hshape, 5),
                             Ort::Value::CreateTensor<float>(mem, sfeat.data(), sfeat.size(), sfshape, 5),
                             Ort::Value::CreateTensor<float>(mem, pose.data(), pose.size(), poseshape, 5),
                             Ort::Value::CreateTensor<float>(mem, hp.data(), hp.size(), pshape, 3),
                             Ort::Value::CreateTensor<float>(mem, sat4.data(), sat4.size(), satshape, 4),
                             Ort::Value::CreateTensor<float>(mem, geo.data(), geo.size(), gshape, 2),
                             Ort::Value::CreateTensor<float>(mem, sv.data(), sv.size(), sshape, 1)};
        const char* hin_names[] = {"hm_disp", "s_feat", "pose8", "f16_pool", "sat4", "geometry", "second_valid"};
        std::vector<const char*> hout_names = {"keypoints", "disparity", "visibility_logit", "keypoints_hm", "disparity_hm"};
        int exist_idx = -1, side_idx = -1;
        if (vo_exist) { exist_idx = int(hout_names.size()); hout_names.push_back("hand_existence_logit"); }
        if (vo_side) { side_idx = int(hout_names.size()); hout_names.push_back("correct_side_logit"); }
        auto r = heads->Run(Ort::RunOptions{nullptr}, hin_names, hin, 7, hout_names.data(), hout_names.size());
        std::memcpy(kp_buf.data(), r[0].GetTensorData<float>(), kp_buf.size() * sizeof(float));
        std::memcpy(disp_buf.data(), r[1].GetTensorData<float>(), disp_buf.size() * sizeof(float));
        std::memcpy(vis_buf.data(), r[2].GetTensorData<float>(), vis_buf.size() * sizeof(float));
        std::memcpy(kphm_buf.data(), r[3].GetTensorData<float>(), kphm_buf.size() * sizeof(float));
        std::memcpy(disphm_buf.data(), r[4].GetTensorData<float>(), disphm_buf.size() * sizeof(float));
        if (exist_idx >= 0) { std::memcpy(exist_buf.data(), r[exist_idx].GetTensorData<float>(), size_t(N) * sizeof(float)); have_exist = true; }
        if (side_idx >= 0) { std::memcpy(side_buf.data(), r[side_idx].GetTensorData<float>(), size_t(N) * sizeof(float)); have_side = true; }
    }
    // NIRHANDS_HEADS_EPS=e (debug): add e (normalized units) to every keypoint, to measure how far the tracking loop
    // amplifies a perturbation of that size (the replay's noise floor for comparing head implementations).
    static const float heads_eps = std::getenv("NIRHANDS_HEADS_EPS") ? std::strtof(std::getenv("NIRHANDS_HEADS_EPS"), nullptr) : 0.0f;
    if (heads_eps != 0.0f)
        for (auto& v : kp_buf) v += heads_eps;
    const auto t4 = Clock::now();
    for (int h = 0; h < N; ++h) {
        const auto& it = items[h];
        std::memcpy(it.kp, kp_buf.data() + size_t(h) * 2 * kJoints, 2 * kJoints * sizeof(float));
        std::memcpy(it.disp, disp_buf.data() + size_t(h) * kJoints, kJoints * sizeof(float));
        std::memcpy(it.vis_logit, vis_buf.data() + size_t(h) * kJoints, kJoints * sizeof(float));
        if (it.kp_hm) std::memcpy(it.kp_hm, kphm_buf.data() + size_t(h) * 2 * kJoints, 2 * kJoints * sizeof(float));
        if (it.disp_hm) std::memcpy(it.disp_hm, disphm_buf.data() + size_t(h) * kJoints, kJoints * sizeof(float));
        if (it.exist_logit && have_exist) *it.exist_logit = exist_buf[h];
        if (it.side_logit && have_side) *it.side_logit = side_buf[h];
    }
    const auto t5 = Clock::now();

    static const bool timing = std::getenv("NIRHANDS_V9_TIMING") != nullptr;
    if (timing) {
        static std::vector<std::array<double, 6>> acc;
        auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        acc.push_back({ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t0, t5), double(N)});
        if (acc.size() == 60) {
            double p[5];
            for (int i = 0; i < 5; ++i) {
                std::vector<double> v;
                for (const auto& a : acc) v.push_back(a[i]);
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                p[i] = v[v.size() / 2];
            }
            double hands = 0;
            for (const auto& a : acc) hands += a[5];
            std::fprintf(stderr, "[v12 timing] 60 calls, %.2f hands/call | ms p50: pack %.2f, npu %.2f, unpack %.2f, heads %.2f, total %.2f (%s)\n",
                         hands / 60.0, p[0], p[1], p[2], p[3], p[4], v12_heads ? "native" : v14_heads ? "native-v14" : "ort");
            acc.clear();
        }
    }
    // Head-stage reference dump (NIRHANDS_HEADS_DUMP=DIR, up to NIRHANDS_HEADS_DUMP_CALLS calls, default 400): one record
    // per call appended to DIR/heads_io.bin: int32 N, int32 dims[13] (HC,HH,HW,SC,PC,PH,PW,FC,J,exist,side,0,0), then f32
    // inputs hm_disp[N,2,HC,HH,HW], s_feat[N,2,SC,HH,HW], pose8[N,2,PC,PH,PW], f16_pool[N,2,FC], sat4[N,2,HH,HW],
    // geometry[N,8], second_valid[N], then f32 outputs keypoints[N,J,2], disparity[N,J], visibility_logit[N,J],
    // keypoints_hm[N,J,2], disparity_hm[N,J], hand_existence_logit[N] (if exist), correct_side_logit[N] (if side).
    static const char* heads_dump = std::getenv("NIRHANDS_HEADS_DUMP");
    static int heads_dumped = 0;
    static const int heads_dump_max = std::getenv("NIRHANDS_HEADS_DUMP_CALLS") ? std::atoi(std::getenv("NIRHANDS_HEADS_DUMP_CALLS")) : 400;
    if (heads_dump && heads_dumped < heads_dump_max) {
        ++heads_dumped;
        if (FILE* f = std::fopen((std::string(heads_dump) + "/heads_io.bin").c_str(), "ab")) {
            const int32_t hdr[14] = {N, HC, HH, HW, SC, PC, PH, PW, FC, kJoints, have_exist ? 1 : 0, have_side ? 1 : 0, 0, 0};
            std::fwrite(hdr, sizeof(hdr), 1, f);
            auto w = [&](const std::vector<float>& v) { std::fwrite(v.data(), sizeof(float), v.size(), f); };
            w(hm); w(sfeat); w(pose); w(hp); w(sat4); w(geo); w(sv);
            w(kp_buf); w(disp_buf); w(vis_buf); w(kphm_buf); w(disphm_buf);
            if (have_exist) w(exist_buf);
            if (have_side) w(side_buf);
            std::fclose(f);
        }
    }
    static const char* dump = std::getenv("NIRHANDS_V9_DUMP");
    static int dumped = 0;
    static const int dump_max = std::getenv("NIRHANDS_V9_DUMP_HANDS") ? std::atoi(std::getenv("NIRHANDS_V9_DUMP_HANDS")) : 64;
    if (dump && dumped < dump_max) {
        auto put = [&](const char* name, const void* p, size_t bytes) {
            if (FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "ab")) { std::fwrite(p, 1, bytes, f); std::fclose(f); }
        };
        for (int h = 0; h < N && dumped < dump_max; ++h, ++dumped) {
            put("input.f32", items[h].input, 2 * KK * sizeof(float));
            if (items[h].raw_crop) put("raw_crop.u8", items[h].raw_crop, 2 * KK);
            if (items[h].valid) put("valid.u8", items[h].valid, 2 * KK);
            put("geometry.f32", geo.data() + h * 8, 8 * sizeof(float));
            put("second_valid.f32", sv.data() + h, sizeof(float));
            put("keypoints.f32", kp_buf.data() + size_t(h) * 2 * kJoints, 2 * kJoints * sizeof(float));
            put("disparity.f32", disp_buf.data() + size_t(h) * kJoints, kJoints * sizeof(float));
            if (have_exist) put("exist_logit.f32", exist_buf.data() + h, sizeof(float));
        }
    }
}

Models::Models(const std::string& dir, int threads) : impl_(new Impl) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("cannot read " + dir + "/manifest.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string manifest = ss.str();
    impl_->det_size = manifest_size(manifest, "detector");
    impl_->read_detector(manifest);
    impl_->kp_size = manifest_size(manifest, "keypoints");
    impl_->mean_profile = manifest_profile(manifest, impl_->skeleton);
    impl_->tight_crop = manifest_tight_crop(manifest);
    impl_->read_temporal(manifest);
    impl_->read_crop_angle(manifest);
    const std::string g_opt = manifest_optional(manifest, "npu_graph");
    if (g_opt == "\"split_v9_opt_v2\"" || g_opt == "\"split_v10_opt\"")
        throw std::runtime_error("split_v9_opt_v2 / split_v10_opt requires a QNN16 program");
    impl_->read_npu_split(manifest, dir);
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(threads);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->detector = std::make_unique<Ort::Session>(impl_->env, (dir + "/detector.onnx").c_str(), o);
    for (int i = 0; i < 3; ++i)  // slots 0 and 1, and 2: the hybrid NPU fallback (set_npu_fallback)
        impl_->keypoints.push_back(std::make_unique<Ort::Session>(impl_->env, (dir + "/keypoints.onnx").c_str(), o));
}

Models::Models(const std::string& dir, Run run, int cpu_threads, bool cpu_detector, int detector_threads,
               int fallback_threads)
    : Models(dir, cpu_threads) {
    if (!run) throw std::invalid_argument("NIR NPU runner is empty");
    if (fallback_threads != cpu_threads) {  // session 2 runs beside slot 1 when the DSP is busy: fewer threads
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(fallback_threads);
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        impl_->keypoints.at(2) = std::make_unique<Ort::Session>(impl_->env, (dir + "/keypoints.onnx").c_str(), o);
    }
    if (cpu_detector && detector_threads != cpu_threads) {  // fewer threads: it overlaps the CPU hand (async_detect)
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(detector_threads);
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        impl_->detector = std::make_unique<Ort::Session>(impl_->env, (dir + "/detector.onnx").c_str(), o);
    }
    impl_->run = std::move(run);
    impl_->hybrid = true;
    impl_->cpu_detector = cpu_detector;
}

Models::Models(const std::string& dir, Run run, int detector_threads) : impl_(new Impl) {
    if (!run) throw std::invalid_argument("NIR NPU runner is empty");
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("cannot read " + dir + "/manifest.json");
    std::stringstream ss; ss << f.rdbuf();
    const std::string manifest = ss.str();
    impl_->det_size = manifest_size(manifest, "detector");
    impl_->read_detector(manifest);
    impl_->kp_size = manifest_size(manifest, "keypoints");
    impl_->mean_profile = manifest_profile(manifest, impl_->skeleton);
    impl_->tight_crop = manifest_tight_crop(manifest);
    impl_->read_temporal(manifest);
    impl_->read_crop_angle(manifest);
    impl_->read_npu_split(manifest, dir);
    if (detector_threads > 0) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(detector_threads);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        impl_->detector = std::make_unique<Ort::Session>(impl_->env, (dir + "/detector.onnx").c_str(), options);
        impl_->cpu_detector = true;
    }
    impl_->run = std::move(run);
}

Models::~Models() {
    if (impl_ && impl_->inflight.valid()) impl_->inflight.wait();  // an abandoned NPU call uses this object
}
int Models::detector_size() const { return impl_->det_size; }
bool Models::detector_agnostic() const { return impl_->det_agnostic; }
bool Models::detector_hybrid() const { return impl_->det_hybrid; }
bool Models::detector_use_sat() const { return impl_->det_use_sat; }
bool Models::cpu_detector() const { return impl_->cpu_detector && !impl_->hybrid; }
bool Models::detector_accepts_nhwc() const { return impl_->run && !impl_->cpu_detector; }
int Models::detector_out_channels() const { return impl_->det_out_c; }
int Models::detector_grid() const { return impl_->det_grid(); }
double Models::detector_threshold() const { return impl_->det_threshold; }
double Models::detector_candidate_threshold() const { return impl_->det_cand_threshold; }
double Models::detector_single_view_threshold() const { return impl_->det_single_view_threshold; }
bool Models::has_side_logit() const { return (impl_->split_v9_opt_v2 || impl_->split_v10_opt) && impl_->vo_side; }
bool Models::has_exist_logit() const { return impl_->split_v10_opt && impl_->vo_exist; }
bool Models::peak_union_crop() const { return impl_->peak_union; }
bool Models::has_causal_p2() const { return impl_->causal_p2 != nullptr; }
bool Models::soft_angle_filter() const { return impl_->soft_angle; }
double Models::soft_vis_floor() const { return impl_->soft_vfloor; }
double Models::soft_vis_ceil() const { return impl_->soft_vceil; }
Joints Models::step_causal_p2(const Joints& joints_world, const std::array<float, 33>& profile, bool is_right,
                              double time_s, const float* rel_feats_21x8, const Joints* hm_world,
                              const float* joint_tokens_21xD, void* state_ptr) const {
    if (!impl_->causal_p2 || !state_ptr) return joints_world;
    auto* st = static_cast<V12CausalState*>(state_ptr);
    return impl_->causal_p2->step(joints_world, profile, is_right, time_s, rel_feats_21x8, hm_world, joint_tokens_21xD, *st);
}
std::shared_ptr<void> Models::make_causal_p2_state() const {
    return std::make_shared<V12CausalState>();
}
void Models::reset_causal_p2_state(void* state_ptr) const {
    if (state_ptr) static_cast<V12CausalState*>(state_ptr)->reset();
}
int Models::keypoint_size() const { return impl_->kp_size; }
bool Models::tight_crop() const { return impl_->tight_crop; }
bool Models::is_skeleton() const { return impl_->skeleton; }
bool Models::is_temporal() const { return impl_->temporal; }
bool Models::npu_split() const { return impl_->npu_split; }
int Models::concurrent_slots() const { return impl_->hybrid ? 3 : 2; }

void temporal_prior(const Geometry& g, const TemporalState& state, double dt, bool uses_dt, float* prior) {
    const VirtualCamera& cam = g.camera;
    const double size = cam.size;
    const double step = std::min(std::max(dt, 1e-3), 0.5);
    const Vec3 vel = state.has_velocity ? state.velocity : Vec3{0, 0, 0};
    for (int j = 0; j < kJoints; ++j) {
        const Vec3 p = uses_dt ? state.joints[j] + step * vel : state.joints[j];
        Vec3 local = cam.R * (p - cam.center);
        if (g.mirrored) local[0] = -local[0];
        const double z = std::max(0.02, local[2]);
        double u = cam.f * (g.mirrored ? -local[0] : local[0]) / z - cam.offset[0];
        const double v = cam.f * local[1] / z - cam.offset[1];
        if (g.mirrored) u = (size - 1) - u;
        prior[2 * j] = float((u - size / 2) / (size / 2));
        prior[2 * j + 1] = float((v - size / 2) / (size / 2));
        prior[2 * kJoints + j] = float(cam.f * g.baseline_m * (1.0 / z - 1.0 / g.center_depth_m) / (size / 8.0));
    }
    prior[3 * kJoints] = 1.0f;
    Vec3 vm = cam.R * vel;
    if (g.mirrored) vm[0] = -vm[0];
    for (int k = 0; k < 3; ++k) prior[3 * kJoints + 1 + k] = float(uses_dt ? vm[k] : 20.0 * vm[k]);
    if (uses_dt) {
        prior[kPriorDim] = float(10.0 * step);
        prior[kPriorDim + 1] = float(std::log(step / (1.0 / 30.0)));
    }
    for (int i = 0; i < (uses_dt ? kPriorDimDt : kPriorDim); ++i) prior[i] = std::min(4.0f, std::max(-4.0f, prior[i]));
}

void Models::detect(const float* input, std::vector<float>& maps, bool input_nhwc) {
    const int S = impl_->det_size, G = impl_->det_grid(), CI = impl_->det_in_c;
    const size_t in_count = size_t(2) * CI * G * G;
    if (detector_accepts_nhwc()) {
        // QNN programs take NHWC: transpose [2,CI,G,G] -> [2,G,G,CI] (the 1-channel legacy input is already both).
        std::vector<float> nhwc;
        const float* npu_in = input;
        if (CI > 1 && !input_nhwc) {
            nhwc.resize(in_count);
            const size_t plane = size_t(G) * G;
            for (int b = 0; b < 2; ++b)
                for (int c = 0; c < CI; ++c) {
                    const float* src = input + (size_t(b) * CI + c) * plane;
                    float* dst = nhwc.data() + size_t(b) * CI * plane + c;
                    for (size_t q = 0; q < plane; ++q) dst[q * CI] = src[q];
                }
            npu_in = nhwc.data();
        }
        const auto out = impl_->run(0, {{npu_in, in_count * sizeof(float)}}, nullptr);
        const int M = S / 4, C = impl_->det_out_c;
        if (out.size() != 1 || out[0].size() != size_t(2) * M * M * C * sizeof(float))
            throw std::runtime_error("NIR NPU detector output size mismatch");
        maps.resize(size_t(2) * C * M * M);
        const auto* source = reinterpret_cast<const float*>(out[0].data());
        for (int b=0;b<2;++b) for (int y=0;y<M;++y) for (int x=0;x<M;++x) for (int c=0;c<C;++c)
            maps[((b*C+c)*M+y)*M+x] = source[((b*M+y)*M+x)*C+c];
        return;
    }
    if (input_nhwc && CI > 1) throw std::runtime_error("ORT detector requires NCHW input");
    if (!impl_->detector) throw std::runtime_error("no ORT detector session (pure NPU models)");
    const int64_t shape[4] = {2, CI, G, G};
    Ort::Value in = Ort::Value::CreateTensor<float>(impl_->mem, const_cast<float*>(input), in_count, shape, 4);
    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name_alloc = impl_->detector->GetInputNameAllocated(0, alloc);
    auto out_name_alloc = impl_->detector->GetOutputNameAllocated(0, alloc);
    const char* in_names[] = {in_name_alloc.get()};
    const char* out_names[] = {out_name_alloc.get()};
    auto out = impl_->detector->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    const auto info = out[0].GetTensorTypeAndShapeInfo();
    const size_t count = info.GetElementCount();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        count != size_t(2) * impl_->det_out_c * (S / 4) * (S / 4))
        throw std::runtime_error("NIR ORT detector output shape or type mismatch");
    const float* p = out[0].GetTensorData<float>();
    maps.assign(p, p + count);
}

void Models::keypoints(int slot, const float* input, bool second_valid, const Geometry& geometry,
                       float* kp, float* disp, float* vis_logit, float* kp_hm_out, float* disp_hm_out,
                       TemporalState* state, double t) {
    Impl& m = *impl_;
    const bool npu = m.npu(slot);
    if (!npu || !m.hybrid || m.budget_ms <= 0) {
        keypoints_backend(slot, npu, input, second_valid, geometry, kp, disp, vis_logit, kp_hm_out, disp_hm_out, state, t);
        return;
    }
    using Clock = std::chrono::steady_clock;
    const int fallback = 2;  // third ORT session
    auto on_cpu = [&](uint64_t& counter) {
        ++counter;
        keypoints_backend(fallback, false, input, second_valid, geometry, kp, disp, vis_logit, kp_hm_out, disp_hm_out,
                          state, t);
    };
    // A finished NPU call: a slow one included a re-wake, which started about one typical call before its end.
    auto settle = [&](const Impl::NpuJob& job) {
        if (m.typical_ms > 0 && job.ms > m.typical_ms + 15.0) {
            m.wake_start = job.end - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(m.typical_ms));
            m.have_wake = true;
        } else {
            m.typical_ms = m.typical_ms > 0 ? 0.9 * m.typical_ms + 0.1 * job.ms : job.ms;
        }
    };
    auto launch = [&]() {
        auto job = std::make_shared<Impl::NpuJob>();
        job->input.assign(input, input + size_t(2) * m.kp_size * m.kp_size);
        job->geometry = geometry;
        job->has_state = state != nullptr;
        if (state) job->state = *state;
        job->second_valid = second_valid;
        job->t = t;
        m.inflight_job = job;
        m.inflight = std::async(std::launch::async, [this, job]() {
            const auto t0 = Clock::now();
            keypoints_backend(0, true, job->input.data(), job->second_valid, job->geometry, job->kp, job->disp,
                              job->vis, job->kp_hm, job->disp_hm, job->has_state ? &job->state : nullptr, job->t);
            job->end = Clock::now();
            job->ms = std::chrono::duration<double, std::milli>(job->end - t0).count();
        });
    };
    std::lock_guard<std::mutex> lock(m.hedge_mutex);
    if (m.inflight.valid()) {
        if (m.inflight.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            on_cpu(m.stats.busy);
            return;
        }
        m.inflight.get();  // an abandoned or warm-up call that has finished: rethrows its errors
        settle(*m.inflight_job);
        m.inflight_job.reset();
    }
    const auto now = Clock::now();
    if (m.rotation_s > 0 && m.have_wake && m.typical_ms > 0 &&
        now + std::chrono::duration<double, std::milli>(m.typical_ms + 50.0 + 25.0) >=
            m.wake_start + std::chrono::duration<double>(m.rotation_s)) {
        // FrameTransport::submit rotates when now + expected + 50 ms passes the wake limit: this call would pay
        // the re-wake. Run the hand on ORT and let a warm-up NPU call (same inputs, result discarded) take it.
        launch();
        on_cpu(m.stats.predicted);
        return;
    }
    launch();
    if (m.inflight.wait_for(std::chrono::duration<double, std::milli>(m.budget_ms)) != std::future_status::ready) {
        on_cpu(m.stats.budget);  // the stalled call keeps running; the next calls avoid it, then settle() it
        return;
    }
    m.inflight.get();
    auto job = std::move(m.inflight_job);
    settle(*job);
    ++m.stats.npu;
    std::copy_n(job->kp, 2 * kJoints, kp);
    std::copy_n(job->disp, kJoints, disp);
    std::copy_n(job->vis, kJoints, vis_logit);
    if (kp_hm_out) std::copy_n(job->kp_hm, 2 * kJoints, kp_hm_out);
    if (disp_hm_out) std::copy_n(job->disp_hm, kJoints, disp_hm_out);
    if (state) *state = job->state;
}

void Models::set_npu_fallback(double budget_ms, double rotation_s) {
    impl_->budget_ms = budget_ms;
    impl_->rotation_s = rotation_s;
}
Models::FallbackStats Models::fallback_stats() const { return impl_->stats; }

void Models::keypoints_backend(int slot, bool npu, const float* input, bool second_valid, const Geometry& geometry,
                               float* kp, float* disp, float* vis_logit, float* kp_hm_out, float* disp_hm_out,
                               TemporalState* state, double t) {
    const int K = impl_->kp_size;
    if (impl_->temporal) {
        if (!state) throw std::invalid_argument("temporal skeleton model needs a TemporalState");
        Impl& m = *impl_;
        TemporalState& st = *state;
        const double dt = t - st.t;
        if (!st.active || !(dt > 0 && dt <= m.max_gap_s) || st.mirrored != geometry.mirrored) st = TemporalState{};
        if (st.hidden.size() != m.hidden_size) st.hidden.assign(m.hidden_size, 0.0f);
        std::vector<float> prior(size_t(m.prior_dim), 0.0f);
        if (st.has_joints) temporal_prior(geometry, st, dt, m.uses_dt, prior.data());
        // Running hand scale = bias + keep * this frame's scale; the graph takes c0 = bias + keep, c1 = keep / 4
        // (export_nirhands_onnx.scale_weights / TemporalSkeletonKeypointExport).
        const float alpha = 1.0f / std::min(st.count + 1.0f, 16.0f);
        const float count = st.count;
        const float bias = count > 0 ? (1.0f - alpha) * st.scale : 0.0f, keep = count > 0 ? alpha : 1.0f;
        std::vector<float> c0(size_t(m.wide), bias + keep), c1(size_t(m.wide), keep / 4.0f);
        float sv = second_valid ? 1.0f : 0.0f;
        const int C = int(m.hidden_shape[1]), G = int(m.hidden_shape[2]), P = m.prior_dim, pieces = C / 32;
        const float *kp_hm = nullptr, *disp_hm = nullptr, *vis = nullptr, *palm = nullptr, *angles = nullptr;
        float frame_scale = 1.0f;
        std::vector<float> next_hidden(m.hidden_size);
        std::vector<Bytes> npu_out;
        std::vector<Ort::Value> ort_out;
        if (npu) {
            // QNN16 program: NHWC inputs (crops, second_valid, hidden, prior_map, scale_c0, scale_c1 [, off_axis_map]);
            // the state is converted from / to the canonical NCHW layout. Outputs identified by size (QNN's order is
            // not the ONNX order): 4 x memory-channel GRU means (unused), 42 keypoints, 21 disparity then 21 visibility, 1 scale, 30 angles, 18 palm points, then the
            // hidden state as C/32 NHWC pieces of 32 channels in channel order.
            std::vector<float> nhwc(size_t(2) * K * K), prior_map(size_t(G) * G * P);
            for (int y = 0; y < K; ++y) for (int x = 0; x < K; ++x) for (int c = 0; c < 2; ++c)
                nhwc[(y * K + x) * 2 + c] = input[(c * K + y) * K + x];
            for (int i = 0; i < G * G; ++i) std::copy(prior.begin(), prior.end(), prior_map.begin() + size_t(i) * P);
            std::vector<float> hidden_nhwc(m.hidden_size);
            for (int c = 0; c < C; ++c) for (int p = 0; p < G * G; ++p) hidden_nhwc[size_t(p) * C + c] = st.hidden[size_t(c) * G * G + p];
            std::vector<Buffer> in = {{nhwc.data(), nhwc.size() * sizeof(float)}, {&sv, sizeof(sv)},
                                      {hidden_nhwc.data(), hidden_nhwc.size() * sizeof(float)},
                                      {prior_map.data(), prior_map.size() * sizeof(float)},
                                      {c0.data(), c0.size() * sizeof(float)}, {c1.data(), c1.size() * sizeof(float)}};
            const std::vector<float> angle_map = m.crop_angle ? m.off_axis_map(geometry, true) : std::vector<float>{};
            if (m.crop_angle) in.push_back({angle_map.data(), angle_map.size() * sizeof(float)});
            npu_out = m.run(1, in, &geometry);
            const size_t piece = size_t(G) * G * 32;
            int twentyone = 0, piece_index = 0;
            for (const auto& o : npu_out) {
                const auto* v = reinterpret_cast<const float*>(o.data());
                const size_t n = o.size() / sizeof(float);
                if (n == 2 * kJoints) kp_hm = v;
                else if (n == kJoints) (twentyone++ == 0 ? disp_hm : vis) = v;
                else if (n == 1) frame_scale = *v;
                else if (n == size_t(kSkeletonAngles)) angles = v;
                else if (n == 18) palm = v;
                else if (n == piece && piece_index < pieces) {
                    for (int p = 0; p < G * G; ++p)
                        for (int c = 0; c < 32; ++c) next_hidden[size_t(32 * piece_index + c) * G * G + p] = v[size_t(p) * 32 + c];
                    ++piece_index;
                } else if (n != size_t(4 * C)) throw std::runtime_error("NIR NPU temporal output size mismatch");
            }
            if (!kp_hm || twentyone != 2 || !angles || !palm || piece_index != pieces || npu_out.size() != size_t(7 + pieces))
                throw std::runtime_error("NIR NPU temporal outputs incomplete");
        } else {
            std::vector<float> prior_map(size_t(P) * G * G);
            for (int c = 0; c < P; ++c) std::fill_n(prior_map.begin() + size_t(c) * G * G, G * G, prior[c]);
            const int64_t shape[4] = {1, 2, K, K}, one[1] = {1}, pshape[4] = {1, P, G, G}, wshape[2] = {1, m.wide};
            const int64_t ashape[4] = {1, 2, m.off_axis_grid, m.off_axis_grid};
            std::vector<float> angle_map = m.crop_angle ? m.off_axis_map(geometry, false) : std::vector<float>{};
            Ort::Value in[7] = {
                Ort::Value::CreateTensor<float>(m.mem, const_cast<float*>(input), size_t(2) * K * K, shape, 4),
                Ort::Value::CreateTensor<float>(m.mem, &sv, 1, one, 1),
                Ort::Value::CreateTensor<float>(m.mem, st.hidden.data(), st.hidden.size(), m.hidden_shape.data(), 4),
                Ort::Value::CreateTensor<float>(m.mem, prior_map.data(), prior_map.size(), pshape, 4),
                Ort::Value::CreateTensor<float>(m.mem, c0.data(), c0.size(), wshape, 2),
                Ort::Value::CreateTensor<float>(m.mem, c1.data(), c1.size(), wshape, 2),
                m.crop_angle ? Ort::Value::CreateTensor<float>(m.mem, angle_map.data(), angle_map.size(), ashape, 4)
                             : Ort::Value(nullptr)};
            const char* in_names[] = {"crops", "second_valid", "hidden", "prior_map", "scale_c0", "scale_c1",
                                      "off_axis_map"};
            std::vector<const char*> out_names;
            for (const auto& n : m.ort_outputs) out_names.push_back(n.c_str());
            ort_out = m.keypoints.at(slot)->Run(Ort::RunOptions{nullptr}, in_names, in, m.crop_angle ? 7 : 6,
                                                out_names.data(), out_names.size());
            kp_hm = ort_out[0].GetTensorData<float>();
            disp_hm = ort_out[1].GetTensorData<float>();
            vis = ort_out[2].GetTensorData<float>();
            palm = ort_out[3].GetTensorData<float>();
            angles = ort_out[4].GetTensorData<float>();
            frame_scale = *ort_out[5].GetTensorData<float>();
            for (int i = 0; i < pieces; ++i)  // NCHW pieces [1,32,G,G] are contiguous channel blocks
                std::copy_n(ort_out[6 + i].GetTensorData<float>(), size_t(32) * G * G, next_hidden.begin() + size_t(i) * 32 * G * G);
        }
        std::copy_n(vis, kJoints, vis_logit);
        if (kp_hm_out) std::copy_n(kp_hm, 2 * kJoints, kp_hm_out);
        if (disp_hm_out) std::copy_n(disp_hm, kJoints, disp_hm_out);
        float delta[3];
        for (int k = 0; k < 3; ++k) {
            double d = m.root_b[k];
            for (int i = 0; i < P; ++i) d += m.root_w[size_t(k) * P + i] * prior[i];
            delta[k] = float(d);
        }
        const float running = bias + keep * frame_scale;
        // The prior's root correction moves the skeleton root only (the heatmap output stays as predicted).
        float kp_root[2 * kJoints], disp_root[kJoints];
        std::copy_n(kp_hm, 2 * kJoints, kp_root);
        std::copy_n(disp_hm, kJoints, disp_root);
        kp_root[2 * kRoot] += delta[0];
        kp_root[2 * kRoot + 1] += delta[1];
        disp_root[kRoot] += delta[2];
        decode_skeleton(geometry, m.mean_profile, kp_root, disp_root, palm, angles, running, kp, disp);
        const Joints joints = decode_prediction(geometry, kp, disp);
        if (st.has_joints) {
            const Vec3 v = joints[kRoot] - st.joints[kRoot];
            st.velocity = m.uses_dt ? (1.0 / std::min(std::max(dt, 1e-3), 0.5)) * v : v;
            st.has_velocity = true;
        }
        st.hidden.swap(next_hidden);
        st.scale = running;
        st.count = count + 1.0f;
        st.joints = joints;
        st.has_joints = true;
        st.t = t;
        st.mirrored = geometry.mirrored;
        st.active = true;
        return;
    }
    if (npu && impl_->npu_split) {
        const KeypointCall call{input, second_valid, &geometry, kp, disp, vis_logit, kp_hm_out, disp_hm_out};
        impl_->split_keypoints(&call, 1, impl_->npu_program_batch);
        return;
    }
    if (npu) {
        std::vector<float> nhwc(size_t(2)*K*K);
        for (int y=0;y<K;++y) for (int x=0;x<K;++x) for (int c=0;c<2;++c)
            nhwc[(y*K+x)*2+c] = input[(c*K+y)*K+x];
        float sv = second_valid ? 1.0f : 0.0f;
        std::vector<Buffer> in = {{nhwc.data(), nhwc.size()*sizeof(float)}, {&sv, sizeof(sv)}};
        const std::vector<float> angle_map = impl_->crop_angle ? impl_->off_axis_map(geometry, true) : std::vector<float>{};
        if (impl_->crop_angle) in.push_back({angle_map.data(), angle_map.size()*sizeof(float)});
        const auto out = impl_->run(1, in, &geometry);
        if (impl_->skeleton) {
            // QNN orders the three skeleton outputs differently from one compile to the next, and
            // their sizes are distinct, so take scale (1), palm points (18) and angles (30) by size.
            const float *scale = nullptr, *palm = nullptr, *angles = nullptr;
            if (out.size()!=6 || out[0].size()!=2*kJoints*sizeof(float) ||
                out[1].size()!=kJoints*sizeof(float) || out[2].size()!=kJoints*sizeof(float))
                throw std::runtime_error("NIR NPU skeleton output size mismatch");
            for (size_t i=3;i<6;++i) {
                const auto* values = reinterpret_cast<const float*>(out[i].data());
                const float** slot = out[i].size()==sizeof(float) ? &scale : out[i].size()==18*sizeof(float) ? &palm :
                                     out[i].size()==30*sizeof(float) ? &angles : nullptr;
                if (!slot || *slot) throw std::runtime_error("NIR NPU skeleton output size mismatch");
                *slot = values;
            }
            const auto* kp_hm = reinterpret_cast<const float*>(out[0].data());
            const auto* disp_hm = reinterpret_cast<const float*>(out[1].data());
            std::memcpy(vis_logit,out[2].data(),out[2].size());
            if (kp_hm_out) std::memcpy(kp_hm_out,out[0].data(),out[0].size());
            if (disp_hm_out) std::memcpy(disp_hm_out,out[1].data(),out[1].size());
            decode_skeleton(geometry, impl_->mean_profile, kp_hm, disp_hm, palm, angles, *scale, kp, disp);
            return;
        }
        if (out.size()!=3 || out[0].size()!=2*kJoints*sizeof(float) ||
            out[1].size()!=kJoints*sizeof(float) || out[2].size()!=kJoints*sizeof(float))
            throw std::runtime_error("NIR NPU keypoint output size mismatch");
        std::memcpy(kp,out[0].data(),out[0].size());
        std::memcpy(disp,out[1].data(),out[1].size());
        std::memcpy(vis_logit,out[2].data(),out[2].size());
        return;
    }
    const int64_t shape[4] = {1, 2, K, K}, sshape[1] = {1};
    const int64_t ashape[4] = {1, 2, impl_->off_axis_grid, impl_->off_axis_grid};
    float sv = second_valid ? 1.0f : 0.0f;
    std::vector<float> angle_map = impl_->crop_angle ? impl_->off_axis_map(geometry, false) : std::vector<float>{};
    Ort::Value in[3] = {
        Ort::Value::CreateTensor<float>(impl_->mem, const_cast<float*>(input), size_t(2) * K * K, shape, 4),
        Ort::Value::CreateTensor<float>(impl_->mem, &sv, 1, sshape, 1),
        impl_->crop_angle ? Ort::Value::CreateTensor<float>(impl_->mem, angle_map.data(), angle_map.size(), ashape, 4)
                          : Ort::Value(nullptr)};
    const char* in_names[] = {"crops", "second_valid", "off_axis_map"};
    const size_t n_in = impl_->crop_angle ? 3 : 2;
    if (impl_->skeleton) {
        const char* out_names[] = {"keypoints_hm", "disparity_hm", "visibility_logit", "palm_points", "angles", "scale"};
        auto out = impl_->keypoints.at(slot)->Run(Ort::RunOptions{nullptr}, in_names, in, n_in, out_names, 6);
        std::copy_n(out[2].GetTensorData<float>(), kJoints, vis_logit);
        if (kp_hm_out) std::copy_n(out[0].GetTensorData<float>(), 2 * kJoints, kp_hm_out);
        if (disp_hm_out) std::copy_n(out[1].GetTensorData<float>(), kJoints, disp_hm_out);
        decode_skeleton(geometry, impl_->mean_profile, out[0].GetTensorData<float>(), out[1].GetTensorData<float>(),
                        out[3].GetTensorData<float>(), out[4].GetTensorData<float>(), *out[5].GetTensorData<float>(), kp, disp);
        return;
    }
    const char* out_names[] = {"keypoints", "disparity", "visibility_logit"};
    auto out = impl_->keypoints.at(slot)->Run(Ort::RunOptions{nullptr}, in_names, in, n_in, out_names, 3);
    std::copy_n(out[0].GetTensorData<float>(), 2 * kJoints, kp);
    std::copy_n(out[1].GetTensorData<float>(), kJoints, disp);
    std::copy_n(out[2].GetTensorData<float>(), kJoints, vis_logit);
}

void Models::set_run_view(RunView run_view) { impl_->run_view = std::move(run_view); }

void Models::set_npu_batch(int batch) {
    if (batch < 1) throw std::runtime_error("NIR NPU batch must be >= 1");
    // split_v9 / split_v10 programs take 2 crops per hand: the viewer passes the program's first input batch (2 * hands).
    if (impl_->split_v9_opt_v2 || impl_->split_v10_opt) {
        if (batch != 2 * impl_->v9_hands) throw std::runtime_error("split_v9/v10 program batch != 2 * manifest npu_hands");
        if (impl_->hybrid) throw std::runtime_error("split_v9/v10 programs do not support --hybrid");
        batch = impl_->v9_hands;
    }
    impl_->npu_program_batch = batch;
    impl_->npu_batch = impl_->hybrid ? 1 : batch;  // hybrid runs one NPU hand per call
}

int Models::npu_batch() const { return impl_->npu_batch; }

void Models::add_npu_keypoint_program(size_t run_index, int stereo, int mono,
                                      const std::vector<std::vector<size_t>>& input_shapes,
                                      const std::vector<std::vector<size_t>>& output_shapes) {
    auto& m = *impl_;
    if ((!m.split_v9_opt_v2 && !m.split_v10_opt) || m.hybrid || !m.run)
        throw std::runtime_error("mixed keypoint programs need a split_v9_opt_v2 or split_v10_opt NPU package");
    if (run_index < 2) throw std::runtime_error("a mixed keypoint program needs its own Run index");
    if (stereo < 0 || mono < 0 || stereo + mono < 1 || stereo + mono > m.v9_hands)
        throw std::runtime_error("bad mixed keypoint program hand counts");
    const size_t slots = size_t(2 * stereo + mono);
    const std::string name = "mixed keypoint program s" + std::to_string(stereo) + "m" + std::to_string(mono);
    if (m.split_v10_opt) {
        std::vector<std::vector<size_t>> in{{slots, size_t(m.v9_rows / 4), size_t(m.v9_cols / 4), size_t(m.vo_in_c)}};
        if (stereo) in.push_back({size_t(2 * stereo), size_t(m.vo_pose_h), size_t(m.vo_pose_w), size_t(m.vo_mask_c)});
        if (input_shapes != in) throw std::runtime_error(name + " inputs do not match the manifest");
        const std::vector<size_t> want[4] = {{1, size_t(m.vo_hm_h), slots * m.vo_hm_w, size_t(m.vo_hm_c)},
                                             {1, size_t(m.vo_s_h), slots * m.vo_s_w, size_t(m.vo_s_c)},
                                             {1, size_t(m.vo_f_h), slots * m.vo_f_w, size_t(m.vo_f_c)},
                                             {1, size_t(m.vo_pose_h), slots * m.vo_pose_w, size_t(m.vo_pose_c)}};
        int index[4] = {-1, -1, -1, -1};
        for (int k = 0; k < 4; ++k)
            for (size_t i = 0; i < output_shapes.size(); ++i)
                if (output_shapes[i] == want[k]) index[k] = int(i);
        if (output_shapes.size() != 4 || index[0] < 0 || index[1] < 0 || index[2] < 0 || index[3] < 0)
            throw std::runtime_error(name + " outputs do not match the manifest");
        m.v9_programs.push_back({run_index, stereo, mono, index[0], index[1], index[2], index[3]});
        return;
    }
    // NHWC inputs: crops_s2d4 [2S+M, R/4, W/4, IC], glare_masks [2S, HH, HW, MC] (absent when S = 0).
    std::vector<std::vector<size_t>> in{{slots, size_t(m.v9_rows / 4), size_t(m.v9_cols / 4), size_t(m.vo_in_c)}};
    if (stereo) in.push_back({size_t(2 * stereo), size_t(m.vo_hm_h), size_t(m.vo_hm_w), size_t(m.vo_mask_c)});
    // NHWC outputs hm [1,HH,SL*HW,HC], s [1,SH,SL*SW,SC], f16 [1,SL*FH,FW,FC], in any order (QNN reorders them;
    // the three shapes always differ).
    const std::vector<size_t> want[3] = {{1, size_t(m.vo_hm_h), slots * m.vo_hm_w, size_t(m.vo_hm_c)},
                                         {1, size_t(m.vo_s_h), slots * m.vo_s_w, size_t(m.vo_s_c)},
                                         {1, slots * m.vo_f_h, size_t(m.vo_f_w), size_t(m.vo_f_c)}};
    int index[3] = {-1, -1, -1};
    for (int k = 0; k < 3; ++k)
        for (size_t i = 0; i < output_shapes.size(); ++i)
            if (output_shapes[i] == want[k]) index[k] = int(i);
    if (input_shapes != in) throw std::runtime_error(name + " inputs do not match the manifest");
    if (output_shapes.size() != 3 || index[0] < 0 || index[1] < 0 || index[2] < 0)
        throw std::runtime_error(name + " outputs do not match the manifest");
    m.v9_programs.push_back({run_index, stereo, mono, index[0], index[1], index[2], -1});
}

int Models::npu_keypoint_program_for(int stereo, int mono) const {
    const auto* p = impl_->pick_v9_program(stereo, mono);
    return p ? int(p->run) : -1;
}

void Models::keypoints_batch(const KeypointCall* items, size_t count) {
    if (!count) return;
    const int B = impl_->npu_batch;
    if (!impl_->run || impl_->hybrid || impl_->temporal || !impl_->skeleton ||
        (B <= 1 && !impl_->split_v9_opt_v2 && !impl_->split_v10_opt) || count > size_t(B))
        throw std::runtime_error("NIR NPU keypoints_batch called with invalid configuration");
    if (impl_->npu_split) {
        impl_->split_keypoints(items, count, B);
        return;
    }
    const int K = impl_->kp_size;
    const size_t per_crop = size_t(2) * K * K;
    std::vector<float> nhwc(size_t(B) * per_crop, 0.0f);
    std::vector<float> sv(size_t(B), 0.0f);
    const size_t per_angle = impl_->crop_angle ? size_t(2) * impl_->off_axis_grid * impl_->off_axis_grid : 0;
    std::vector<float> angle_map(size_t(B) * per_angle, 0.0f);
    for (size_t h = 0; h < count; ++h) {
        const float* src = items[h].input;
        float* dst = nhwc.data() + h * per_crop;
        for (int y = 0; y < K; ++y)
            for (int x = 0; x < K; ++x)
                for (int c = 0; c < 2; ++c) dst[(y * K + x) * 2 + c] = src[(c * K + y) * K + x];
        sv[h] = items[h].second_valid ? 1.0f : 0.0f;
        if (impl_->crop_angle) {
            const auto a = impl_->off_axis_map(*items[h].geometry, true);
            std::copy(a.begin(), a.end(), angle_map.begin() + h * per_angle);
        }
    }
    std::vector<Buffer> in = {{nhwc.data(), nhwc.size() * sizeof(float)}, {sv.data(), sv.size() * sizeof(float)}};
    if (impl_->crop_angle) in.push_back({angle_map.data(), angle_map.size() * sizeof(float)});
    const auto out = impl_->run(1, in, items[0].geometry);
    const float *scale = nullptr, *palm = nullptr, *angles = nullptr;
    if (out.size() != 6 || out[0].size() != size_t(B) * 2 * kJoints * sizeof(float) ||
        out[1].size() != size_t(B) * kJoints * sizeof(float) ||
        out[2].size() != size_t(B) * kJoints * sizeof(float))
        throw std::runtime_error("NIR NPU batched skeleton output size mismatch");
    for (size_t i = 3; i < 6; ++i) {
        const auto* values = reinterpret_cast<const float*>(out[i].data());
        const float** slot = out[i].size() == size_t(B) * sizeof(float) ? &scale
                             : out[i].size() == size_t(B) * 18 * sizeof(float) ? &palm
                             : out[i].size() == size_t(B) * 30 * sizeof(float) ? &angles : nullptr;
        if (!slot || *slot) throw std::runtime_error("NIR NPU batched skeleton output size mismatch");
        *slot = values;
    }
    const auto* kp_hm_all = reinterpret_cast<const float*>(out[0].data());
    const auto* disp_hm_all = reinterpret_cast<const float*>(out[1].data());
    const auto* vis_all = reinterpret_cast<const float*>(out[2].data());
    for (size_t h = 0; h < count; ++h) {
        const float* kp_hm = kp_hm_all + h * 2 * kJoints;
        const float* disp_hm = disp_hm_all + h * kJoints;
        std::memcpy(items[h].vis_logit, vis_all + h * kJoints, kJoints * sizeof(float));
        if (items[h].kp_hm) std::memcpy(items[h].kp_hm, kp_hm, 2 * kJoints * sizeof(float));
        if (items[h].disp_hm) std::memcpy(items[h].disp_hm, disp_hm, kJoints * sizeof(float));
        decode_skeleton(*items[h].geometry, impl_->mean_profile, kp_hm, disp_hm,
                        palm + h * 18, angles + h * 30, scale[h], items[h].kp, items[h].disp);
    }
}

// ------------------------------------------------------------------------------------------- smoothing

Joints OneEuro::operator()(const Joints& x, double t) {
    if (!init_ || t <= t_) {
        x_ = x;
        for (auto& d : dx_) d = {0, 0, 0};
        t_ = t;
        init_ = true;
        return x;
    }
    const double dt = t - t_;
    auto alpha = [dt](double cutoff) { const double tau = 1.0 / (2 * M_PI * cutoff); return 1.0 / (1.0 + tau / dt); };
    const double a_d = alpha(d_cutoff_);
    for (int j = 0; j < kJoints; ++j) {
        const Vec3 dx = (1.0 / dt) * (x[j] - x_[j]);
        dx_[j] = a_d * dx + (1 - a_d) * dx_[j];
        const double a = alpha(min_cutoff_ + beta_ * norm(dx_[j]));
        x_[j] = a * x[j] + (1 - a) * x_[j];
    }
    t_ = t;
    return x_;
}

// ------------------------------------------------------------------------------------------- tracking

struct Pipeline::Track {
    int id = 0;
    Vec3 center{};
    double side_vote = 0, t = 0;
    int hits = 1, missed = 0, weak = 0, age = 0;
    Vec3 velocity{0, 0, 0};
    bool has_joints = false;
    Joints joints{}, smoothed{};  // joints: skeleton output (tracking); smoothed: shown joints, filtered
    Joints shown{};               // unsmoothed shown joints (TrackerConfig::output)
    bool combined = false;
    std::array<float, kJoints> visibility{};
    bool stereo = false;
    double score = 0;
    std::vector<int> views;
    std::unique_ptr<OneEuro> filter;
    std::unique_ptr<SoftAngleFilter> soft_filter;
    bool filter_world = false;   // filter state is in the world frame (step got world_from_head)
    bool confirmed = false;
    int unmatched_detections = 0;  // detector runs in a row without a matching seed
    double last_hit_t = 0;
    std::deque<double> spans;
    TemporalState temporal;  // temporal skeleton models only
    std::shared_ptr<void> p2_state;        // V12 Causal Pillar 2 ring buffer state
    std::vector<Vec3> peak_union_pts;      // V12 Peak-Union Crop secondary candidate points (world/head frame)
    bool has_exist = false;
    double exist_p = 1.0;
    bool right = false;
    bool side_agnostic = false;  // started from a class-agnostic seed: the keypoint model decides the side
    bool is_right() const { return right; }
    bool update_side(double vote_delta, const TrackerConfig& cfg) {
        side_vote = std::clamp(cfg.side_vote_decay * side_vote + vote_delta,
                               -cfg.side_vote_clamp, cfg.side_vote_clamp);
        const bool prev = right;
        if (!confirmed) {
            right = side_vote > 0;
        } else if (right && side_vote < -cfg.side_flip_hysteresis) {
            right = false;
        } else if (!right && side_vote > cfg.side_flip_hysteresis) {
            right = true;
        }
        if (right != prev) {
            temporal = TemporalState{};
            return true;
        }
        return false;
    }
    double vis_mean() const {
        double s = 0;
        for (float v : visibility) s += v;
        return s / kJoints;
    }
};

struct Pipeline::Impl {
    std::vector<std::unique_ptr<Track>> tracks;
    struct Recent { int id; bool is_right; Vec3 center; double t; };
    std::vector<Recent> recent;
    int frame = 0, next_id = 1;
    double t = 0;
    std::vector<float> det_input, maps;
    std::vector<float> det_geometry;  // RepDet: [2][8][G][G] fisheye geometry channels for rig.left / rig.right
    int geometry_w = 0, geometry_h = 0;
    ProfileEstimator profiles;
    struct Detected {
        std::array<std::vector<Detection>, 2> shown;
        std::vector<Seed> seeds;
        double ms = 0;
        std::map<int, Vec3> centers;  // async_detect: track centres in the detected frame (association reference)
    };
    std::future<Detected> pending;  // TrackerConfig::async_detect
};

namespace {
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

Pipeline::Pipeline(const Rig& rig, std::shared_ptr<Models> models, TrackerConfig cfg)
    : rig_(rig), models_(std::move(models)), cfg_(cfg), impl_(new Impl) {
    impl_->profiles = ProfileEstimator(cfg_.profile_window, cfg_.profile_min_samples);
}
Pipeline::~Pipeline() {
    if (impl_ && impl_->pending.valid()) impl_->pending.wait();
}

void Pipeline::reset() {
    if (impl_->pending.valid()) impl_->pending.wait();
    impl_->pending = {};
    impl_->profiles.reset();
    impl_->tracks.clear();
    impl_->recent.clear();
    impl_->frame = 0;
    impl_->next_id = 1;
}

FrameResult Pipeline::step(const std::array<Image, 2>& images, double t, const Pose* world_from_head,
                           std::shared_future<void> detector_ready) {
    static const bool trace_gate = std::getenv("NIRHANDS_TRACE_GATE") != nullptr;
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    Impl& s = *impl_;
    const TrackerConfig& cfg = cfg_;
    FrameResult result;
    s.t = t;
    s.recent.erase(std::remove_if(s.recent.begin(), s.recent.end(),
                                  [&](const Impl::Recent& r) { return t - r.t > cfg.reuse_id_s; }), s.recent.end());
    for (auto& tr : s.tracks) {
        const double dt = std::min(std::max(t - tr->t, 0.0), 0.2);
        Vec3 v = tr->velocity;
        const double speed = norm(v);
        if (speed > cfg.max_speed_mps) v = (cfg.max_speed_mps / speed) * v;
        tr->center = tr->center + dt * v;
    }

    auto retire = [&](Track& tr) {
        if (tr.confirmed) s.recent.push_back({tr.id, tr.is_right(), tr.center, s.t});
    };
    auto confirmed_count = [&]() {
        int n = 0;
        for (auto& tr : s.tracks) n += tr->confirmed;
        return n;
    };

    // ---- detection (Detector.__call__ + _need_detect) ----
    const int n_conf = confirmed_count();
    // 0 hands, tentative, or weak tracks search every frame for instant acquisition/recovery.
    // With 1 confirmed hand, search for the 2nd hand every search_every frames; with 2, every detect_every frames.
    bool need = (n_conf == 0);
    for (auto& tr : s.tracks) need = need || !tr->confirmed || tr->weak;
    if (!need && n_conf < cfg.max_hands) need = (cfg.search_every <= 1) || (s.frame % cfg.search_every == 0);
    if (!need && cfg.detect_every > 0) need = (s.frame % cfg.detect_every == 0);
    // Detector run on preprocessed views (thread-safe given its own buffers; one job in flight at a time).
    const bool repdet = models_->detector_agnostic() || models_->detector_hybrid();
    const bool detector_nhwc = repdet && models_->detector_accepts_nhwc();
    const double det_thr = models_->detector_threshold() > 0 ? models_->detector_threshold() : cfg.detect_threshold;
    const double cand_thr = models_->detector_candidate_threshold() > 0 ? models_->detector_candidate_threshold() : cfg.candidate_threshold;
    const double sv_thr = models_->detector_single_view_threshold() > 0 ? models_->detector_single_view_threshold() : cfg.single_view_threshold;
    auto run_detector = [this, &cfg, detector_nhwc, det_thr, cand_thr, sv_thr](std::vector<float> input, int image_w, int image_h) {
        const auto d0 = std::chrono::steady_clock::now();
        Impl::Detected out;
        const int S = models_->detector_size(), h = S / 4, w = S / 4, C = models_->detector_out_channels();
        std::vector<float> maps;
        models_->detect(input.data(), maps, detector_nhwc);
        std::array<std::vector<Detection>, 2> cands;
        for (int v = 0; v < 2; ++v) {
            const float* m = maps.data() + size_t(v) * C * h * w;
            if (models_->detector_hybrid()) {
                cands[v] = decode_view_hybrid(m, h, w, image_w, image_h, cand_thr, 4);
            } else if (models_->detector_agnostic()) {
                cands[v] = decode_view_shared(m, h, w, image_w, image_h, cand_thr, cfg.agnostic_top_k,
                                              cfg.agnostic_merge_fraction);
            } else {
                cands[v] = decode_view(m, h, w, image_w, image_h, cand_thr, cfg.top_k);
            }
            for (const auto& d : cands[v]) if (d.score >= det_thr) out.shown[v].push_back(d);
        }
        SeedConfig sc;
        sc.single_view_threshold = sv_thr;
        out.seeds = seed_hands(cands, rig_, sc);
        out.ms = ms_since(d0);
        return out;
    };
    auto preprocess = [&]() {
        const int S = models_->detector_size();
        if (repdet) {
            const int G = models_->detector_grid();
            const size_t plane = size_t(G) * G, per_view = size_t(kRepDetInChannels) * plane;
            if (s.det_geometry.empty() || s.geometry_w != images[0].width || s.geometry_h != images[0].height) {
                s.det_geometry.clear();
                for (const KbCamera* cam : {&rig_.left, &rig_.right}) {
                    const auto g = detector_geometry(*cam, images[0].width, images[0].height, G, detector_nhwc);
                    s.det_geometry.insert(s.det_geometry.end(), g.begin(), g.end());
                }
                s.geometry_w = images[0].width;
                s.geometry_h = images[0].height;
            }
            const size_t gsize = size_t(kRepDetGeomChannels) * plane;
            const bool use_sat = models_->detector_use_sat();
            std::vector<float> input(2 * per_view);
            auto f1 = TaskPool::shared().submit([&] {
                detector_input_repdet(images[1], S, s.det_geometry.data() + gsize, input.data() + per_view, detector_nhwc, use_sat);
            });
            detector_input_repdet(images[0], S, s.det_geometry.data(), input.data(), detector_nhwc, use_sat);
            TaskPool::shared().wait(f1);
            return input;
        }
        std::vector<float> input(size_t(2) * S * S);
        auto f1 = TaskPool::shared().submit([&] {
            detector_preprocess(images[1], S, input.data() + size_t(S) * S);
        });
        detector_preprocess(images[0], S, input.data());
        TaskPool::shared().wait(f1);
        return input;
    };
    bool associate = false;
    std::map<int, Vec3> seed_centers;  // async: where each track was when its seeds were detected
    auto ref_center = [&](const Track& tr) {
        const auto it = seed_centers.find(tr.id);
        return it != seed_centers.end() ? it->second : tr.center;
    };
    auto finish_detector = [run_detector, detector_ready, w = images[0].width, h = images[0].height]
                           (std::vector<float> input, std::map<int, Vec3> centers) {
        if (detector_ready.valid()) detector_ready.get();
        auto detected = run_detector(std::move(input), w, h);
        detected.centers = std::move(centers);
        return detected;
    };
    struct InputRead {
        std::future<void> done;
        ~InputRead() { if (done.valid()) done.wait(); }
    } input_read;
    const bool independent_cpu_detector = models_->cpu_detector();
    if (cfg.async_detect) {
        // A CPU detection can finish alongside later keypoint steps. Only block for it when no hand is tracked.
        if (s.pending.valid() && (!independent_cpu_detector || confirmed_count() == 0 ||
                                  s.pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
            Impl::Detected d = s.pending.get();
            seed_centers = std::move(d.centers);
            result.detections = std::move(d.shown);
            result.seeds = std::move(d.seeds);
            result.detect_ms = d.ms;
            result.detected = associate = true;
        }
        if (need && !s.pending.valid()) {
            std::map<int, Vec3> centers;
            for (auto& tr : s.tracks) centers[tr->id] = tr->center;
            if (independent_cpu_detector || (detector_ready.valid() && !s.tracks.empty())) {
                // Read the images alongside keypoints. The caller can recycle them once preprocessing finishes.
                std::promise<void> consumed;
                input_read.done = consumed.get_future();
                s.pending = std::async(std::launch::async,
                    [preprocess, finish_detector, centers = std::move(centers), consumed = std::move(consumed)]() mutable {
                        auto read_done = std::move(consumed);
                        auto input = preprocess();
                        read_done.set_value();
                        return finish_detector(std::move(input), std::move(centers));
                    });
            } else {
                s.pending = std::async(std::launch::async, finish_detector, preprocess(), std::move(centers));
            }
        }
    } else if (need) {
        Impl::Detected d = run_detector(preprocess(), images[0].width, images[0].height);
        result.detections = std::move(d.shown);
        result.seeds = std::move(d.seeds);
        result.detected = associate = true;
        result.detect_ms = ms_since(t0);
    }
    if (associate) {

        // ---- _associate (exact maximum-cardinality, minimum-cost bipartite matching) ----
        const auto& seeds = result.seeds;
        auto cost = [&](const Seed& seed, const Vec3& center) {
            if (seed.views.size() == 2) return norm(seed.center - center) / cfg.associate_m;
            const KbCamera& cam = seed.views[0] == 0 ? rig_.left : rig_.right;
            const Detection& det = seed.detections[0];
            if (cam.to_camera(center)[2] <= 0) return std::numeric_limits<double>::infinity();
            const Vec2 uv = cam.project(center);
            return std::hypot(uv[0] - det.u, uv[1] - det.v) / (cfg.associate_radius * std::max(det.radius_px, 20.0));
        };
        std::vector<std::vector<std::pair<double, size_t>>> by_track(s.tracks.size());
        for (size_t i = 0; i < s.tracks.size(); ++i) {
            for (size_t k = 0; k < seeds.size(); ++k) {
                const double base_cost = cost(seeds[k], ref_center(*s.tracks[i]));
                if (base_cost <= 1.0) {
                    const double c = base_cost + (seeds[k].side_known && s.tracks[i]->confirmed &&
                                                  seeds[k].is_right != s.tracks[i]->is_right() ? cfg.side_mismatch_cost : 0.0);
                    by_track[i].push_back({c, k});
                }
            }
        }
        int best_count = -1;
        double best_cost = std::numeric_limits<double>::infinity();
        std::vector<std::pair<size_t, size_t>> best_matches, cur_matches;
        std::vector<bool> dfs_used_s(seeds.size(), false);
        std::function<void(size_t, int, double)> dfs = [&](size_t i, int count, double total) {
            if (count + int(s.tracks.size() - i) < best_count) return;
            if (i == s.tracks.size()) {
                if (count > best_count || (count == best_count && total < best_cost)) {
                    best_count = count;
                    best_cost = total;
                    best_matches = cur_matches;
                }
                return;
            }
            for (const auto& [c, k] : by_track[i]) {
                if (!dfs_used_s[k]) {
                    dfs_used_s[k] = true;
                    cur_matches.push_back({i, k});
                    dfs(i + 1, count + 1, total + c);
                    cur_matches.pop_back();
                    dfs_used_s[k] = false;
                }
            }
            dfs(i + 1, count, total);
        };
        dfs(0, 0, 0.0);
        std::vector<bool> used_t(s.tracks.size()), used_s(seeds.size());
        for (const auto& [ti, sk] : best_matches) {
            used_t[ti] = used_s[sk] = true;
            Track& tr = *s.tracks[ti];
            const Seed& sd = seeds[sk];
            tr.hits += 1;
            tr.missed = 0;
            tr.unmatched_detections = 0;
            tr.score = sd.score;
            tr.views = sd.views;
            tr.last_hit_t = t;
            if (tr.weak) tr.center = sd.center;
            if (cfg.reanchor_m > 0 && sd.views.size() == 2 && norm(sd.center - ref_center(tr)) > cfg.reanchor_m) {
                if (trace_gate) std::fprintf(stderr, "[gate] frame %d: re-anchor #%d by %.2f m\n", s.frame, tr.id, norm(sd.center - ref_center(tr)));
                tr.center = sd.center;
                tr.velocity = {0, 0, 0};
                tr.temporal = TemporalState{};
                models_->reset_causal_p2_state(tr.p2_state.get());
                tr.peak_union_pts.clear();
                // Keep tr.soft_filter and tr.has_joints: build_track_sample shifts the tight crop to the new seed
                // and SoftAngleFilter converges smoothly without snapping to an unsmoothed raw frame.
            }
            if (sd.side_known) tr.update_side(sd.is_right ? sd.score : -sd.score, cfg);
            const bool exist_ok = !cfg.exist_gate || !tr.has_exist || tr.exist_p >= cfg.confirm_existence;
            if (!tr.confirmed && tr.hits >= cfg.confirm_hits && tr.has_joints && confirmed_count() < cfg.max_hands &&
                exist_ok && tr.vis_mean() >= cfg.confirm_visibility && int(tr.spans.size()) >= cfg.confirm_span_frames &&
                median({tr.spans.begin(), tr.spans.end()}) >= cfg.confirm_span_m)
                tr.confirmed = true;
        }
        bool unclaimed_seed = false;  // a seed no track matched that could start one
        for (size_t k = 0; k < seeds.size(); ++k)
            unclaimed_seed = unclaimed_seed || (!used_s[k] && seeds[k].score >= (seeds[k].views.size() == 2
                                                                                  ? cfg.start_stereo_score : cfg.start_mono_score));
        std::vector<std::unique_ptr<Track>> kept;
        for (size_t i = 0; i < s.tracks.size(); ++i) {
            Track& tr = *s.tracks[i];
            if (!used_t[i]) {
                tr.missed += 1;
                tr.unmatched_detections += 1;
                if (cfg.plausibility_gate && unclaimed_seed && tr.unmatched_detections >= cfg.max_unmatched_detections) {
                    if (trace_gate) std::fprintf(stderr, "[gate] frame %d: retire #%d, %d detections unmatched\n", s.frame, tr.id, tr.unmatched_detections);
                    retire(tr);
                    continue;
                }
                if (!tr.confirmed && tr.missed >= 2) { if (trace_gate) std::fprintf(stderr, "[drop] tentative-missed #%d\n", tr.id); continue; }
                const bool clear = tr.has_joints && tr.vis_mean() >= cfg.visible_mean;
                const double unseen = clear ? cfg.max_unseen_visible_s : cfg.max_unseen_s;
                if (tr.missed >= cfg.max_missed && t - tr.last_hit_t >= unseen) { if (trace_gate) std::fprintf(stderr, "[drop] unseen%s #%d\n", tr.confirmed ? "" : "-tentative", tr.id); retire(tr); continue; }
            }
            if (!tr.confirmed && tr.age >= cfg.max_tentative_frames) { if (trace_gate) std::fprintf(stderr, "[drop] never-confirmed #%d vis %.2f hits %d spans %zu\n", tr.id, tr.vis_mean(), tr.hits, tr.spans.size()); continue; }
            kept.push_back(std::move(s.tracks[i]));
        }
        s.tracks = std::move(kept);
        std::vector<size_t> order(seeds.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seeds[a].score > seeds[b].score; });
        for (size_t k : order) {
            const Seed& sd = seeds[k];
            if (used_s[k] || int(s.tracks.size()) >= cfg.max_hands + cfg.max_tentative) continue;
            if (!cfg.tentative_when_full && confirmed_count() >= cfg.max_hands) continue;
            if (sd.score < (sd.views.size() == 2 ? cfg.start_stereo_score : cfg.start_mono_score)) continue;
            bool near = false;
            // An unmatched agnostic stereo seed inside another track's motion gate can be a second hand: tighter test.
            const bool tight = !sd.side_known && sd.views.size() == 2;
            for (auto& tr : s.tracks) {
                const bool opp = sd.side_known && !tr->side_agnostic && (sd.is_right != tr->is_right());
                if (opp) {
                    near = near || norm(sd.center - ref_center(*tr)) <= 0.015;
                } else {
                    near = near || (tight ? norm(sd.center - ref_center(*tr)) <= cfg.agnostic_duplicate_m
                                          : cost(sd, ref_center(*tr)) <= 1.0);
                }
            }
            if (near) continue;
            auto tr = std::make_unique<Track>();
            tr->id = s.next_id;
            tr->center = sd.center;
            tr->side_vote = sd.side_known ? (sd.is_right ? sd.score : -sd.score) : 0.0;
            tr->right = sd.side_known && sd.is_right;  // agnostic: start as left; the model flips it if needed
            tr->side_agnostic = !sd.side_known;
            tr->t = t;
            tr->score = sd.score;
            tr->views = sd.views;
            tr->last_hit_t = t;
            tr->confirmed = cfg.confirm_hits <= 1;
            int reuse = -1;
            for (int r = int(s.recent.size()) - 1; r >= 0 && reuse < 0; --r) {
                const auto& rc = s.recent[r];
                bool free = true;
                for (auto& o : s.tracks) free = free && o->id != rc.id;
                if (sd.side_known && rc.is_right == sd.is_right && norm(rc.center - sd.center) < cfg.reuse_id_m && free)
                    reuse = r;
            }
            if (reuse >= 0 && confirmed_count() < cfg.max_hands) {
                tr->id = s.recent[reuse].id;
                tr->confirmed = true;
                s.recent.erase(s.recent.begin() + reuse);
            } else {
                s.next_id += 1;
            }
            s.tracks.push_back(std::move(tr));
        }
    }

    // ---- keypoints: one session per hand, run concurrently ----
    const auto t1 = Clock::now();
    const int K = models_->keypoint_size();
    struct Out {
        bool ok = false; Joints joints{}; std::array<float, kJoints> vis{}; bool stereo = false;
        bool has_heatmap = false; Joints heatmap{};  // skeleton models: decoded auxiliary heatmap keypoints
        bool has_side = false; double side_p = 0.5;   // sigmoid(correct_side_logit): the crop's side is right
        bool has_exist = false; double exist_p = 1.0; // sigmoid(hand_existence_logit): real hand present in crop
        bool has_p2 = false;
        std::array<float, kJoints * 96> joint_tokens{};
        std::array<float, 33> profile{};
        std::array<float, kJoints> vis_max{};
        std::array<float, kJoints * 8> rel_feats{};
        std::vector<Vec3> peak_union_pts;
    };
    const bool want_p2 = models_->has_causal_p2();
    static const bool no_peak_union = std::getenv("NIRHANDS_NO_PEAK_UNION") != nullptr;
    const bool want_pu = models_->peak_union_crop() && !no_peak_union;
    const bool want_soft = models_->soft_angle_filter();
    const bool want_heatmap = models_->is_skeleton() && (cfg.output != TrackerConfig::Output::Skeleton || want_p2);
    std::vector<Out> outs(s.tracks.size());
    static const bool trace_tracks = std::getenv("NIRHANDS_TRACE_TRACKS") != nullptr;
    std::vector<double> slot_ms(s.tracks.size());
    auto run_one = [&](size_t i, int slot) {
        const auto r0 = Clock::now();
        struct Note { std::vector<double>& v; size_t i; Clock::time_point t0; ~Note() { v[i] = ms_since(t0); } } note{slot_ms, i, r0};
        Track& tr = *s.tracks[i];
        Vec3 anchor = tr.center;
        double radius = 0.10;
        if (models_->tight_crop() && tr.has_joints) {
            const Vec3 shift = tr.center - tr.joints[kRoot];
            Vec3 min_pt = tr.joints[0] + shift, max_pt = min_pt;
            for (int j = 1; j < kJoints; ++j) {
                const Vec3 p = tr.joints[j] + shift;
                for (int c = 0; c < 3; ++c) {
                    min_pt[c] = std::min(min_pt[c], p[c]);
                    max_pt[c] = std::max(max_pt[c], p[c]);
                }
            }
            anchor = 0.5 * (min_pt + max_pt);
            double max_d = 0;
            for (int j = 0; j < kJoints; ++j) {
                const Vec3 p = tr.joints[j] + shift;
                max_d = std::max(max_d, norm(p - anchor));
            }
            double half = max_d * 1.3;
            half = std::min(std::max(half, 0.06), 0.16);
            radius = half * 0.8;
        }
        const Sample sample = build_sample(images, rig_, anchor, tr.is_right(), K, radius, 0.8);
        float kp[2 * kJoints], disp[kJoints], vl[kJoints], kp_hm[2 * kJoints], disp_hm[kJoints];
        models_->keypoints(slot, sample.input.data(), sample.second_valid, sample.geometry, kp, disp, vl,
                           want_heatmap ? kp_hm : nullptr, want_heatmap ? disp_hm : nullptr,
                           models_->is_temporal() ? &tr.temporal : nullptr, t);
        Out o;
        o.joints = decode_prediction(sample.geometry, kp, disp);
        o.ok = true;
        for (const auto& p : o.joints) o.ok = o.ok && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        if (want_heatmap) {
            o.heatmap = decode_prediction(sample.geometry, kp_hm, disp_hm);
            o.has_heatmap = true;
            for (const auto& p : o.heatmap)
                o.has_heatmap = o.has_heatmap && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        }
        for (int j = 0; j < kJoints; ++j) o.vis[j] = float(1.0 / (1.0 + std::exp(-double(vl[j]))));
        o.stereo = sample.geometry.stereo;
        outs[i] = o;
    };
    // Hybrid models have a third (ORT) slot: a tentative third track runs beside the two hands, not after them.
    const int batch = models_->npu_batch();
    const bool model_side = cfg.model_side && cfg.model_side_weight > 0 && models_->has_side_logit();
    const bool model_exist = models_->has_exist_logit();
    if ((batch > 1 || model_side || model_exist) && !models_->is_temporal() && !s.tracks.empty()) {
        std::vector<Sample> opposite(model_side ? s.tracks.size() : 0);
        auto build_track_sample = [&](size_t i, bool flip) -> Sample {
            if (flip) return std::move(opposite[i]);
            Track& tr = *s.tracks[i];
            Vec3 anchor = tr.center;
            double radius = 0.10;
            if (models_->tight_crop() && tr.has_joints) {
                const Vec3 shift = tr.center - tr.joints[kRoot];
                Vec3 min_pt = tr.joints[0] + shift, max_pt = min_pt;
                for (int j = 1; j < kJoints; ++j) {
                    const Vec3 p = tr.joints[j] + shift;
                    for (int c = 0; c < 3; ++c) {
                        min_pt[c] = std::min(min_pt[c], p[c]);
                        max_pt[c] = std::max(max_pt[c], p[c]);
                    }
                }
                if (want_pu) {
                    for (const Vec3& q : tr.peak_union_pts) {
                        const Vec3 p = q + shift;
                        for (int c = 0; c < 3; ++c) {
                            min_pt[c] = std::min(min_pt[c], p[c]);
                            max_pt[c] = std::max(max_pt[c], p[c]);
                        }
                    }
                }
                anchor = 0.5 * (min_pt + max_pt);
                double max_d = 0;
                for (int j = 0; j < kJoints; ++j)
                    max_d = std::max(max_d, norm(tr.joints[j] + shift - anchor));
                if (want_pu) {
                    for (const Vec3& q : tr.peak_union_pts)
                        max_d = std::max(max_d, norm(q + shift - anchor));
                }
                double half = std::min(std::max(max_d * 1.3, 0.06), 0.16);
                radius = half * 0.8;
                if (want_pu) radius = std::max(radius, 0.078);
            }
            Sample* retry = model_side && !tr.confirmed ? &opposite[i] : nullptr;
            return build_sample(images, rig_, anchor, tr.is_right(), K, radius, 0.8, retry);
        };
        // Keypoints for tracks idx (crops of the opposite side when flip) into dst[idx[k]].
        auto run_batched = [&](const std::vector<size_t>& idx, bool flip, std::vector<Out>& dst) {
          for (size_t i0 = 0; i0 < idx.size(); i0 += size_t(batch)) {
            const size_t n = std::min(size_t(batch), idx.size() - i0);
            const auto r0 = Clock::now();
            std::vector<Sample> samples(n);
            if (n > 1) {
                std::vector<std::future<Sample>> futs;
                for (size_t k = 1; k < n; ++k)
                    futs.push_back(TaskPool::shared().submit(
                        [&build_track_sample, j = idx[i0 + k], flip] { return build_track_sample(j, flip); }));
                samples[0] = build_track_sample(idx[i0], flip);
                for (size_t k = 1; k < n; ++k) samples[k] = TaskPool::shared().wait(futs[k - 1]);
            } else {
                samples[0] = build_track_sample(idx[i0], flip);
            }
            std::vector<std::array<float, 2 * kJoints>> kp(n), kp_hm(n);
            std::vector<std::array<float, kJoints>> disp(n), vl(n), disp_hm(n), vmax(n);
            std::vector<float> side_logit(n, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> exist_logit(n, std::numeric_limits<float>::quiet_NaN());
            std::vector<std::array<float, kJoints * 96>> jtok(want_p2 ? n : 0);
            std::vector<std::array<float, 33>> prof(want_p2 ? n : 0);
            std::vector<std::array<float, kJoints * 8>> rfeats(want_p2 ? n : 0);
            std::vector<std::array<float, kJoints * 9 * 3>> c3d(want_pu ? n : 0);
            std::vector<std::array<float, kJoints * 9>> cprob(want_pu ? n : 0);
            std::vector<std::array<uint8_t, kJoints * 9>> cval(want_pu ? n : 0);
            std::vector<Models::KeypointCall> calls(n);
            for (size_t k = 0; k < n; ++k) {
                Models::KeypointCall c;
                c.input = samples[k].input.data();
                c.second_valid = samples[k].second_valid;
                c.geometry = &samples[k].geometry;
                c.kp = kp[k].data();
                c.disp = disp[k].data();
                c.vis_logit = vl[k].data();
                c.kp_hm = want_heatmap ? kp_hm[k].data() : nullptr;
                c.disp_hm = want_heatmap ? disp_hm[k].data() : nullptr;
                c.side_logit = model_side ? &side_logit[k] : nullptr;
                c.raw_crop = samples[k].raw_crop.empty() ? nullptr : samples[k].raw_crop.data();
                c.valid = samples[k].valid.empty() ? nullptr : samples[k].valid.data();
                c.exist_logit = model_exist ? &exist_logit[k] : nullptr;
                if (want_p2) {
                    c.joint_tokens = jtok[k].data();
                    c.profile = prof[k].data();
                    c.rel_feats = rfeats[k].data();
                }
                if (want_p2 || want_soft) c.vis_max = vmax[k].data();
                if (want_pu) {
                    c.cand_3d = c3d[k].data();
                    c.cand_probs = cprob[k].data();
                    c.cand_valid = cval[k].data();
                }
                calls[k] = c;
            }
            models_->keypoints_batch(calls.data(), n);
            const double dt_ms = ms_since(r0);
            for (size_t k = 0; k < n; ++k) {
                const size_t ti = idx[i0 + k];
                slot_ms[ti] += dt_ms;
                Out o;
                o.joints = decode_prediction(samples[k].geometry, kp[k].data(), disp[k].data());
                o.ok = true;
                for (const auto& p : o.joints) o.ok = o.ok && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
                if (want_heatmap) {
                    o.heatmap = decode_prediction(samples[k].geometry, kp_hm[k].data(), disp_hm[k].data());
                    o.has_heatmap = true;
                    for (const auto& p : o.heatmap)
                        o.has_heatmap = o.has_heatmap && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
                }
                for (int j = 0; j < kJoints; ++j) o.vis[j] = float(1.0 / (1.0 + std::exp(-double(vl[k][j]))));
                o.vis_max = (want_p2 || want_soft) ? vmax[k] : o.vis;
                o.stereo = samples[k].geometry.stereo;
                if (std::isfinite(side_logit[k])) {
                    o.has_side = true;
                    o.side_p = 1.0 / (1.0 + std::exp(-double(side_logit[k])));
                }
                if (std::isfinite(exist_logit[k])) {
                    o.has_exist = true;
                    o.exist_p = 1.0 / (1.0 + std::exp(-double(exist_logit[k])));
                }
                if (want_p2) {
                    o.has_p2 = true;
                    o.joint_tokens = jtok[k];
                    o.profile = prof[k];
                    o.rel_feats = rfeats[k];
                }
                if (want_pu && o.ok) {
                    const Vec3 wrist = o.joints[0];
                    for (int j = 0; j < kJoints; ++j) {
                        for (int q = 0; q < 9; ++q) {
                            const int idx_q = j * 9 + q;
                            if (!cval[k][idx_q] || cprob[k][idx_q] < 0.03f) continue;
                            const Vec3 pw = model_point_to_world(samples[k].geometry, &c3d[k][idx_q * 3]);
                            if (std::isfinite(pw[0]) && std::isfinite(pw[1]) && std::isfinite(pw[2]) &&
                                norm(pw - wrist) <= 0.17) {
                                o.peak_union_pts.push_back(pw);
                            }
                        }
                    }
                }
                dst[ti] = std::move(o);
            }
          }
        };
        std::vector<size_t> all(s.tracks.size());
        for (size_t i = 0; i < all.size(); ++i) all[i] = i;
        run_batched(all, false, outs);
        // nirhands_pipeline flip_redo: a tentative track whose model says the crop has the wrong side reruns with the
        // opposite crop. Agnostic tracks (no detector side) keep the flip only if the model is more sure of it.
        if (model_side) {
            std::vector<size_t> redo;
            for (size_t i = 0; i < s.tracks.size(); ++i) {
                const Track& tr = *s.tracks[i];
                if (outs[i].ok && outs[i].has_side && !tr.confirmed &&
                    outs[i].side_p < (tr.side_agnostic ? 0.5 : cfg.tentative_model_flip_prob))
                    redo.push_back(i);
            }
            if (!redo.empty()) {
                std::vector<Out> again(s.tracks.size());
                run_batched(redo, true, again);
                for (size_t i : redo) {
                    Track& tr = *s.tracks[i];
                    const Out& o = again[i];
                    if (tr.side_agnostic && (!o.ok || !o.has_side || o.side_p <= outs[i].side_p)) continue;
                    if (trace_tracks) std::fprintf(stderr, "[side] frame %d: #%d flips to %s (p %.2f -> %.2f)\n", s.frame,
                                                   tr.id, tr.right ? "left" : "right", outs[i].side_p, o.side_p);
                    tr.right = !tr.right;
                    tr.side_vote = (tr.right ? 1.0 : -1.0) * std::max(std::abs(tr.side_vote), 0.5);
                    tr.temporal = TemporalState{};
                    outs[i] = o;
                }
            }
        }
    } else {
        const size_t group = models_->concurrent_slots();
        for (size_t i = 0; i < s.tracks.size(); i += group) {
            std::vector<std::future<void>> others;
            for (size_t k = 1; k < group && i + k < s.tracks.size(); ++k)
                others.push_back(std::async(std::launch::async, run_one, i + k, int(k)));
            run_one(i, 0);
            for (auto& f : others) f.get();
        }
    }
    result.keypoints_ms = ms_since(t1);
    if (trace_tracks && result.keypoints_ms > 30) {
        std::fprintf(stderr, "[tracks] frame %d: %zu tracks, keypoints %.1f ms:", s.frame, s.tracks.size(), result.keypoints_ms);
        for (size_t i = 0; i < s.tracks.size(); ++i)
            std::fprintf(stderr, " #%d%s %.1f", s.tracks[i]->id, s.tracks[i]->confirmed ? "" : "(t)", slot_ms[i]);
        std::fprintf(stderr, "\n");
    }

    std::vector<std::unique_ptr<Track>> survivors;
    for (size_t i = 0; i < s.tracks.size(); ++i) {
        Track& tr = *s.tracks[i];
        const Out& o = outs[i];
        if (!o.ok) continue;
        const Vec3 root = o.joints[kRoot];
        bool implausible = false;
        if (cfg.plausibility_gate) {
            const double reach = norm(root);
            implausible = reach < cfg.min_reach_m || reach > cfg.max_reach_m || (cfg.min_forward_m > 0 && -root[2] < cfg.min_forward_m) ||
                          (rig_.left.to_camera(root)[2] < cfg.min_camera_depth_m &&
                           rig_.right.to_camera(root)[2] < cfg.min_camera_depth_m);
            if (implausible && trace_gate)
                std::fprintf(stderr, "[gate] frame %d: #%d root (%.2f, %.2f, %.2f) rejected\n", s.frame, tr.id, root[0], root[1], root[2]);
        }
        if (implausible || norm(root - tr.center) > cfg.max_jump_m) {
            tr.temporal = TemporalState{};  // the memory followed a rejected output
            models_->reset_causal_p2_state(tr.p2_state.get());
            tr.peak_union_pts.clear();
            tr.weak += 1;
            tr.velocity = {0, 0, 0};
            if (tr.has_joints) tr.center = tr.joints[kRoot];
            if (tr.weak >= cfg.max_weak || !tr.has_joints) { if (trace_gate) std::fprintf(stderr, "[drop] %s%s #%d\n", implausible ? "implausible" : "jump", tr.confirmed ? "" : "-tentative", tr.id); retire(tr); continue; }
            survivors.push_back(std::move(s.tracks[i]));
            continue;
        }
        const double dt = t - tr.t;
        if (tr.has_joints && dt > 1e-4) tr.velocity = 0.5 * tr.velocity + (0.5 / dt) * (root - tr.joints[kRoot]);
        tr.joints = o.joints;
        tr.has_joints = true;
        tr.visibility = o.vis;
        tr.stereo = o.stereo;
        tr.has_exist = o.has_exist;
        tr.exist_p = o.exist_p;
        tr.peak_union_pts = o.peak_union_pts;
        tr.t = t;
        if (o.has_side && model_side) {
            const double signed_p = 2.0 * o.side_p - 1.0;
            const double vote = tr.right ? signed_p : -signed_p;
            if (tr.update_side(cfg.model_side_weight * (tr.confirmed ? 2.0 : 1.0) * vote, cfg)) {
                models_->reset_causal_p2_state(tr.p2_state.get());
                if (tr.soft_filter) tr.soft_filter->reset();
            }
        }
        tr.center = root;
        const bool exist_low = cfg.exist_gate && tr.has_exist && tr.exist_p < cfg.min_existence;
        tr.weak = (tr.vis_mean() < cfg.min_visibility || exist_low) ? tr.weak + 1 : 0;
        if (tr.weak >= cfg.max_weak) { if (trace_gate) std::fprintf(stderr, "[drop] %s%s #%d vis %.2f exist %.2f\n", exist_low ? "low-existence" : "low-visibility", tr.confirmed ? "" : "-tentative", tr.id, tr.vis_mean(), tr.exist_p); retire(tr); continue; }
        // Shown joints: when Causal Pillar 2 is loaded, refine raw static pose causally before smoothing.
        tr.shown = tr.joints;
        tr.combined = false;
        if (want_p2 && o.has_p2) {
            if (!tr.p2_state) tr.p2_state = models_->make_causal_p2_state();
            if (world_from_head) {
                Joints wj{}, whm{};
                for (int j = 0; j < kJoints; ++j) wj[j] = (*world_from_head) * tr.joints[j];
                if (o.has_heatmap)
                    for (int j = 0; j < kJoints; ++j) whm[j] = (*world_from_head) * o.heatmap[j];
                const Joints wout = models_->step_causal_p2(wj, o.profile, tr.is_right(), t,
                                                            o.rel_feats.data(), o.has_heatmap ? &whm : nullptr,
                                                            o.joint_tokens.data(), tr.p2_state.get());
                const Pose head_from_world = world_from_head->inverse();
                for (int j = 0; j < kJoints; ++j) tr.shown[j] = head_from_world * wout[j];
            } else {
                tr.shown = models_->step_causal_p2(tr.joints, o.profile, tr.is_right(), t,
                                                   o.rel_feats.data(), o.has_heatmap ? &o.heatmap : nullptr,
                                                   o.joint_tokens.data(), tr.p2_state.get());
            }
        } else if (o.has_heatmap && cfg.output == TrackerConfig::Output::Heatmap) {
            tr.shown = o.heatmap;
        } else if (o.has_heatmap && cfg.output == TrackerConfig::Output::Combined) {
            const bool right = tr.is_right();
            if (o.stereo && tr.vis_mean() >= cfg.profile_min_visibility) s.profiles.add(o.heatmap, right);
            SkeletonProfile profile;
            if (s.profiles.profile(right, profile))
                tr.combined = combine_skeleton(tr.joints, o.heatmap, right, profile, cfg.heatmap_angle_weight, tr.shown);
        }
        // Restart the filter if the frame it runs in changes (pose lookup started or failed).
        if (want_soft) {
            if (!tr.soft_filter || tr.filter_world != (world_from_head != nullptr)) {
                SoftAngleFilter::Config sc;
                sc.is_right = tr.is_right();
                sc.soft_vis_floor = models_->soft_vis_floor();
                sc.soft_vis_ceil = models_->soft_vis_ceil();
                sc.max_hyperext_deg = 10.0;
                tr.soft_filter = std::make_unique<SoftAngleFilter>(sc);
            } else {
                tr.soft_filter->set_right(tr.is_right());
            }
            tr.filter_world = world_from_head != nullptr;
            if (world_from_head) {
                Joints world{};
                for (int j = 0; j < kJoints; ++j) world[j] = (*world_from_head) * tr.shown[j];
                const Joints filtered = (*tr.soft_filter)(world, t, o.vis_max.data());
                const Pose head_from_world = world_from_head->inverse();
                for (int j = 0; j < kJoints; ++j) tr.smoothed[j] = head_from_world * filtered[j];
            } else {
                tr.smoothed = (*tr.soft_filter)(tr.shown, t, o.vis_max.data());
            }
        } else {
            if (!tr.filter || tr.filter_world != (world_from_head != nullptr))
                tr.filter = std::make_unique<OneEuro>(cfg.min_cutoff, cfg.beta, cfg.d_cutoff);
            tr.filter_world = world_from_head != nullptr;
            if (world_from_head) {
                Joints world{};
                for (int j = 0; j < kJoints; ++j) world[j] = (*world_from_head) * tr.shown[j];
                const Joints filtered = (*tr.filter)(world, t);
                const Pose head_from_world = world_from_head->inverse();
                for (int j = 0; j < kJoints; ++j) tr.smoothed[j] = head_from_world * filtered[j];
            } else {
                tr.smoothed = (*tr.filter)(tr.shown, t);
            }
        }
        tr.spans.push_back(norm(tr.joints[5] - tr.joints[17]));
        if (int(tr.spans.size()) > cfg.span_window) tr.spans.pop_front();
        if (tr.confirmed && int(tr.spans.size()) == cfg.span_window &&
            median({tr.spans.begin(), tr.spans.end()}) < cfg.keep_span_m) { if (trace_gate) std::fprintf(stderr, "[drop] small-span #%d\n", tr.id); retire(tr); continue; }
        tr.age += 1;
        // Live diagnostic logger (active while /tmp/v12_live_diag.enable exists)
        {
            static int diag_check = 0;
            static FILE* diag_f = nullptr;
            if ((++diag_check & 31) == 1) {
                FILE* flag = std::fopen("/tmp/v12_live_diag.enable", "r");
                if (flag) {
                    std::fclose(flag);
                    if (!diag_f) diag_f = std::fopen("/tmp/v12_live_diag.jsonl", "a");
                } else if (diag_f) {
                    std::fclose(diag_f);
                    diag_f = nullptr;
                }
            }
            if (diag_f) {
                auto p4 = [&](const char* k, const Joints& j) {
                    std::fprintf(diag_f, ",\"%s\":[[%.4f,%.4f,%.4f],[%.4f,%.4f,%.4f],[%.4f,%.4f,%.4f],[%.4f,%.4f,%.4f]]",
                                 k,
                                 j[0][0], j[0][1], j[0][2],
                                 j[5][0], j[5][1], j[5][2],
                                 j[9][0], j[9][1], j[9][2],
                                 j[17][0], j[17][1], j[17][2]);
                };
                std::fprintf(diag_f, "{\"src\":\"pipe\",\"f\":%d,\"t\":%.4f,\"id\":%d,\"r\":%d,\"conf\":%d,\"age\":%d,\"st\":%d,\"wk\":%d,\"ex\":%.3f,\"sp\":%.3f,\"vm\":%.3f,\"vw\":%.3f,\"wfh\":%d",
                             s.frame, t, tr.id, int(tr.is_right()), int(tr.confirmed), tr.age, int(tr.stereo), tr.weak,
                             tr.exist_p, o.side_p, tr.vis_mean(), double(o.vis_max[0]), int(world_from_head != nullptr));
                if (world_from_head) {
                    const auto& wt = world_from_head->t;
                    std::fprintf(diag_f, ",\"wt\":[%.4f,%.4f,%.4f]", wt[0], wt[1], wt[2]);
                }
                p4("j_st", tr.joints);
                p4("j_p2", tr.shown);
                p4("j_sm", tr.smoothed);
                std::fprintf(diag_f, "}\n");
                std::fflush(diag_f);
            }
        }
        survivors.push_back(std::move(s.tracks[i]));
    }

    // ---- _dedupe ----
    std::stable_sort(survivors.begin(), survivors.end(), [](const auto& a, const auto& b) {
        if (a->confirmed != b->confirmed) return a->confirmed;
        if (a->hits != b->hits) return a->hits > b->hits;
        return a->vis_mean() > b->vis_mean();
    });
    std::vector<std::unique_ptr<Track>> kept;
    for (auto& tr : survivors) {
        bool dup = false;
        for (auto& k : kept) {
            const bool opp = !tr->side_agnostic && !k->side_agnostic && (tr->is_right() != k->is_right());
            const double dup_m = opp ? 0.015 : cfg.duplicate_m;
            if (norm(tr->center - k->center) >= dup_m) continue;
            if (!tr->has_joints || !k->has_joints || norm(tr->joints[0] - k->joints[0]) < dup_m) { dup = true; break; }
        }
        if (dup) { if (trace_gate) std::fprintf(stderr, "[drop] duplicate%s #%d\n", tr->confirmed ? "" : "-tentative", tr->id); retire(*tr); continue; }
        kept.push_back(std::move(tr));
    }
    std::vector<std::unique_ptr<Track>> confirmed, tentative;
    for (auto& tr : kept) (tr->confirmed ? confirmed : tentative).push_back(std::move(tr));
    std::stable_sort(confirmed.begin(), confirmed.end(), [](const auto& a, const auto& b) { return a->id < b->id; });
    if (int(confirmed.size()) > cfg.max_hands) confirmed.resize(cfg.max_hands);
    if (int(tentative.size()) > cfg.max_tentative) tentative.resize(cfg.max_tentative);
    if (cfg.enforce_unique_sides && confirmed.size() == 2 && confirmed[0]->is_right() == confirmed[1]->is_right()) {
        Track* weaker = std::abs(confirmed[0]->side_vote) < std::abs(confirmed[1]->side_vote)
                        ? confirmed[0].get() : confirmed[1].get();
        weaker->right = !weaker->right;
        weaker->side_vote = (weaker->right ? 1.0 : -1.0) * std::max(0.5, std::abs(weaker->side_vote) * 0.5);
        weaker->temporal = TemporalState{};
    }
    s.tracks = std::move(confirmed);
    for (auto& tr : tentative) s.tracks.push_back(std::move(tr));
    s.frame += 1;

    for (auto& tr : s.tracks) {
        if (!tr->confirmed) continue;
        HandResult h;
        h.id = tr->id;
        h.is_right = tr->is_right();
        h.joints = tr->smoothed;
        h.raw = tr->shown;
        h.combined = tr->combined;
        h.visibility = tr->visibility;
        h.stereo = tr->stereo;
        h.score = tr->score;
        h.age = tr->age;
        result.hands.push_back(h);
    }
    if (input_read.done.valid()) input_read.done.get();
    result.total_ms = ms_since(t0);
    return result;
}

}  // namespace nirhands
