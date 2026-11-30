// Native model execution and the tracker: a port of HandPipeline in samples/hand-tracking/tools/nirhands_pipeline.py.
#include "nirhands/pipeline.hpp"
#include "nirhands/skeleton.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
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

bool manifest_tight_crop(const std::string& text) {
    const std::regex re("\"keypoints\"\\s*:\\s*\\{[^}]*\"tight_crop\"\\s*:\\s*(true|false)");
    std::smatch m;
    return std::regex_search(text, m, re) && m[1] == "true";
}
}  // namespace

struct Models::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "nirhands"};
    std::unique_ptr<Ort::Session> detector;
    std::vector<std::unique_ptr<Ort::Session>> keypoints;  // one per concurrent hand
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int det_size = 0, kp_size = 0;
    bool skeleton = false;
    bool tight_crop = false;
    SkeletonProfile mean_profile{};
    Run run;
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
    void read_npu_split(const std::string& manifest, const std::string& dir) {
        npu_split = manifest_optional(manifest, "npu_graph") == "\"split_v1\"";
        if (!npu_split) return;
        if (temporal || !skeleton) throw std::runtime_error("npu_graph split_v1 needs a non-temporal skeleton model");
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

Models::Models(const std::string& dir, int threads) : impl_(new Impl) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("cannot read " + dir + "/manifest.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string manifest = ss.str();
    impl_->det_size = manifest_size(manifest, "detector");
    impl_->kp_size = manifest_size(manifest, "keypoints");
    impl_->mean_profile = manifest_profile(manifest, impl_->skeleton);
    impl_->tight_crop = manifest_tight_crop(manifest);
    impl_->read_temporal(manifest);
    impl_->read_crop_angle(manifest);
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

Models::Models(const std::string& dir, Run run) : impl_(new Impl) {
    if (!run) throw std::invalid_argument("NIR NPU runner is empty");
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("cannot read " + dir + "/manifest.json");
    std::stringstream ss; ss << f.rdbuf();
    const std::string manifest = ss.str();
    impl_->det_size = manifest_size(manifest, "detector");
    impl_->kp_size = manifest_size(manifest, "keypoints");
    impl_->mean_profile = manifest_profile(manifest, impl_->skeleton);
    impl_->tight_crop = manifest_tight_crop(manifest);
    impl_->read_temporal(manifest);
    impl_->read_crop_angle(manifest);
    impl_->read_npu_split(manifest, dir);
    impl_->run = std::move(run);
}

Models::~Models() {
    if (impl_ && impl_->inflight.valid()) impl_->inflight.wait();  // an abandoned NPU call uses this object
}
int Models::detector_size() const { return impl_->det_size; }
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

void Models::detect(const float* input, std::vector<float>& maps) {
    const int S = impl_->det_size;
    if (impl_->run && !impl_->cpu_detector) {
        const auto out = impl_->run(0, {{input, size_t(2) * S * S * sizeof(float)}}, nullptr);
        const int M = S / 4, C = 10;
        if (out.size() != 1 || out[0].size() != size_t(2) * M * M * C * sizeof(float))
            throw std::runtime_error("NIR NPU detector output size mismatch");
        maps.resize(size_t(2) * C * M * M);
        const auto* source = reinterpret_cast<const float*>(out[0].data());
        for (int b=0;b<2;++b) for (int y=0;y<M;++y) for (int x=0;x<M;++x) for (int c=0;c<C;++c)
            maps[((b*C+c)*M+y)*M+x] = source[((b*M+y)*M+x)*C+c];
        return;
    }
    const int64_t shape[4] = {2, 1, S, S};
    Ort::Value in = Ort::Value::CreateTensor<float>(impl_->mem, const_cast<float*>(input), size_t(2) * S * S, shape, 4);
    const char* in_names[] = {"image"};
    const char* out_names[] = {"maps"};
    auto out = impl_->detector->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    const size_t count = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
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

void Models::set_npu_batch(int batch) {
    if (batch < 1) throw std::runtime_error("NIR NPU batch must be >= 1");
    impl_->npu_program_batch = batch;
    impl_->npu_batch = impl_->hybrid ? 1 : batch;  // hybrid runs one NPU hand per call
}

int Models::npu_batch() const { return impl_->npu_batch; }

void Models::keypoints_batch(const KeypointCall* items, size_t count) {
    if (!count) return;
    const int B = impl_->npu_batch;
    if (!impl_->run || impl_->hybrid || impl_->temporal || !impl_->skeleton || B <= 1 || count > size_t(B))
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
    bool filter_world = false;   // filter state is in the world frame (step got world_from_head)
    bool confirmed = false;
    int unmatched_detections = 0;  // detector runs in a row without a matching seed
    double last_hit_t = 0;
    std::deque<double> spans;
    TemporalState temporal;  // temporal skeleton models only
    bool right = false;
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

FrameResult Pipeline::step(const std::array<Image, 2>& images, double t, const Pose* world_from_head) {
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
    bool need = confirmed_count() < cfg.max_hands;
    for (auto& tr : s.tracks) need = need || !tr->confirmed || tr->weak;
    need = need || s.frame % cfg.detect_every == 0;
    // Detector run on preprocessed views (thread-safe given its own buffers; one job in flight at a time).
    auto run_detector = [this, &cfg](std::vector<float> input, int image_w, int image_h) {
        const auto d0 = std::chrono::steady_clock::now();
        Impl::Detected out;
        const int S = models_->detector_size(), h = S / 4, w = S / 4;
        std::vector<float> maps;
        models_->detect(input.data(), maps);
        std::array<std::vector<Detection>, 2> cands;
        for (int v = 0; v < 2; ++v) {
            cands[v] = decode_view(maps.data() + size_t(v) * 10 * h * w, h, w, image_w, image_h,
                                   cfg.candidate_threshold, cfg.top_k);
            for (const auto& d : cands[v]) if (d.score >= cfg.detect_threshold) out.shown[v].push_back(d);
        }
        SeedConfig sc;
        sc.single_view_threshold = cfg.single_view_threshold;
        out.seeds = seed_hands(cands, rig_, sc);
        out.ms = ms_since(d0);
        return out;
    };
    auto preprocess = [&]() {
        const int S = models_->detector_size();
        std::vector<float> input(size_t(2) * S * S);
        auto f1 = std::async(std::launch::async, [&] {
            detector_preprocess(images[1], S, input.data() + size_t(S) * S);
        });
        detector_preprocess(images[0], S, input.data());
        f1.get();
        return input;
    };
    bool associate = false;
    std::map<int, Vec3> seed_centers;  // async: where each track was when its seeds were detected
    auto ref_center = [&](const Track& tr) {
        const auto it = seed_centers.find(tr.id);
        return it != seed_centers.end() ? it->second : tr.center;
    };
    if (cfg.async_detect) {
        if (s.pending.valid()) {  // the previous frame's detection
            Impl::Detected d = s.pending.get();
            seed_centers = std::move(d.centers);
            result.detections = std::move(d.shown);
            result.seeds = std::move(d.seeds);
            result.detect_ms = d.ms;
            result.detected = associate = true;
        }
        if (need) {
            std::map<int, Vec3> centers;
            for (auto& tr : s.tracks) centers[tr->id] = tr->center;
            s.pending = std::async(std::launch::async, [run_detector, centers](std::vector<float> in, int w, int h) {
                Impl::Detected d = run_detector(std::move(in), w, h);
                d.centers = centers;
                return d;
            }, preprocess(), images[0].width, images[0].height);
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
                    const double c = base_cost + (s.tracks[i]->confirmed && seeds[k].is_right != s.tracks[i]->is_right()
                                                  ? cfg.side_mismatch_cost : 0.0);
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
                tr.has_joints = false;  // the next crop is built around the seed, not the drifted joints
            }
            tr.update_side(sd.is_right ? sd.score : -sd.score, cfg);
            if (!tr.confirmed && tr.hits >= cfg.confirm_hits && tr.has_joints && confirmed_count() < cfg.max_hands &&
                tr.vis_mean() >= cfg.confirm_visibility && int(tr.spans.size()) >= cfg.confirm_span_frames &&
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
            for (auto& tr : s.tracks) near = near || cost(sd, ref_center(*tr)) <= 1.0;
            if (near) continue;
            auto tr = std::make_unique<Track>();
            tr->id = s.next_id;
            tr->center = sd.center;
            tr->side_vote = sd.is_right ? sd.score : -sd.score;
            tr->right = sd.is_right;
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
                if (rc.is_right == sd.is_right && norm(rc.center - sd.center) < cfg.reuse_id_m && free) reuse = r;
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
    };
    const bool want_heatmap = models_->is_skeleton() && cfg.output != TrackerConfig::Output::Skeleton;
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
    if (batch > 1 && !models_->is_temporal() && !s.tracks.empty()) {
        auto build_track_sample = [&](size_t i) -> Sample {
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
                for (int j = 0; j < kJoints; ++j)
                    max_d = std::max(max_d, norm(tr.joints[j] + shift - anchor));
                double half = std::min(std::max(max_d * 1.3, 0.06), 0.16);
                radius = half * 0.8;
            }
            return build_sample(images, rig_, anchor, tr.is_right(), K, radius, 0.8);
        };
        for (size_t i = 0; i < s.tracks.size(); i += size_t(batch)) {
            const size_t n = std::min(size_t(batch), s.tracks.size() - i);
            const auto r0 = Clock::now();
            std::vector<Sample> samples(n);
            if (n > 1) {
                std::vector<std::future<Sample>> futs;
                for (size_t k = 1; k < n; ++k)
                    futs.push_back(std::async(std::launch::async, build_track_sample, i + k));
                samples[0] = build_track_sample(i);
                for (size_t k = 1; k < n; ++k) samples[k] = futs[k - 1].get();
            } else {
                samples[0] = build_track_sample(i);
            }
            std::vector<std::array<float, 2 * kJoints>> kp(n), kp_hm(n);
            std::vector<std::array<float, kJoints>> disp(n), vl(n), disp_hm(n);
            std::vector<Models::KeypointCall> calls(n);
            for (size_t k = 0; k < n; ++k) {
                calls[k] = {samples[k].input.data(), samples[k].second_valid, &samples[k].geometry,
                            kp[k].data(), disp[k].data(), vl[k].data(),
                            want_heatmap ? kp_hm[k].data() : nullptr,
                            want_heatmap ? disp_hm[k].data() : nullptr};
            }
            models_->keypoints_batch(calls.data(), n);
            const double dt_ms = ms_since(r0);
            for (size_t k = 0; k < n; ++k) {
                slot_ms[i + k] = dt_ms;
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
                o.stereo = samples[k].geometry.stereo;
                outs[i + k] = o;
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
        tr.t = t;
        tr.center = root;
        tr.weak = tr.vis_mean() < cfg.min_visibility ? tr.weak + 1 : 0;
        if (tr.weak >= cfg.max_weak) { if (trace_gate) std::fprintf(stderr, "[drop] low-visibility%s #%d vis %.2f\n", tr.confirmed ? "" : "-tentative", tr.id, tr.vis_mean()); retire(tr); continue; }
        // Shown joints (TrackerConfig::output). Tracking above keeps using the skeleton output.
        tr.shown = tr.joints;
        tr.combined = false;
        if (o.has_heatmap && cfg.output == TrackerConfig::Output::Heatmap) {
            tr.shown = o.heatmap;
        } else if (o.has_heatmap && cfg.output == TrackerConfig::Output::Combined) {
            const bool right = tr.is_right();
            if (o.stereo && tr.vis_mean() >= cfg.profile_min_visibility) s.profiles.add(o.heatmap, right);
            SkeletonProfile profile;
            if (s.profiles.profile(right, profile))
                tr.combined = combine_skeleton(tr.joints, o.heatmap, right, profile, cfg.heatmap_angle_weight, tr.shown);
        }
        // Restart the filter if the frame it runs in changes (pose lookup started or failed).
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
        tr.spans.push_back(norm(tr.joints[5] - tr.joints[17]));
        if (int(tr.spans.size()) > cfg.span_window) tr.spans.pop_front();
        if (tr.confirmed && int(tr.spans.size()) == cfg.span_window &&
            median({tr.spans.begin(), tr.spans.end()}) < cfg.keep_span_m) { if (trace_gate) std::fprintf(stderr, "[drop] small-span #%d\n", tr.id); retire(tr); continue; }
        tr.age += 1;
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
            if (norm(tr->center - k->center) >= cfg.duplicate_m) continue;
            if (!tr->has_joints || !k->has_joints || norm(tr->joints[0] - k->joints[0]) < cfg.duplicate_m) { dup = true; break; }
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
    result.total_ms = ms_since(t0);
    return result;
}

}  // namespace nirhands
