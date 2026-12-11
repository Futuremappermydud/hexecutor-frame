// Native V12 student heads: see nirhands/v12_heads.hpp. Comments name the stereo_nir_hands functions each part
// ports (nirhands.training.v10_opt_dsp, v9_opt_v2_dsp, v12_decode, skeleton, v8_faststereo, v3_trunk).
#include "nirhands/v12_heads.hpp"

#include "v12_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace nirhands {

using v12::Act;
using v12::Linear;
using v12::linear;

namespace {

constexpr int J = 21, K = 3, KK = 9, NF = 5, NB = 15;
constexpr int kMaxWin = 9;
constexpr int CHAINS[NF][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}, {17, 18, 19, 20}};
constexpr int PALM_IDX[6] = {0, 1, 5, 9, 13, 17};
constexpr int ROOT = 9;
constexpr float PALM_SCALE = 0.1f, HM_CLAMP = 0.06f, DISP_DIV = 8.f, DISP_ABS_CLAMP = 5.f;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
constexpr float SPARSE_DISP_CLAMP = 1.5f, MIN_PLANE_DEPTH = 0.05f;
constexpr int FINGER_OF[J] = {-1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
constexpr int BEND_JOINTS[10] = {2, 3, 6, 7, 10, 11, 14, 15, 18, 19};
// v12_decode.ROM_DEG: (flex_lo, flex_hi, side_lo, side_hi) per bone.
constexpr float ROM_DEG[NB][4] = {
    {-60, 75, -55, 75}, {-60, 50, -40, 55}, {-45, 90, -55, 85}, {-50, 95, -20, 45}, {-15, 135, -20, 40},
    {-65, 65, -40, 25}, {-40, 130, -20, 40}, {-35, 115, -35, 30}, {-40, 65, -30, 20}, {-30, 135, -35, 25},
    {-35, 150, -25, 30}, {-40, 65, -35, 25}, {-65, 135, -65, 45}, {-50, 130, -55, 35}, {-40, 80, -45, 20}};

inline int bone_a(int b) { return CHAINS[b / 3][b % 3]; }
inline int bone_b(int b) { return CHAINS[b / 3][b % 3 + 1]; }

inline float clampf(float x, float lo, float hi) { return std::min(std::max(x, lo), hi); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float norm3(const float* a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
inline float dist3(const float* a, const float* b) {
    const float d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    return norm3(d);
}
inline void cross3(const float* a, const float* b, float* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
inline void unit3(const float* a, float* o, float eps) {
    const float n = std::max(norm3(a), eps);
    o[0] = a[0] / n, o[1] = a[1] / n, o[2] = a[2] / n;
}
inline float softplus(float x) { return x > 0.f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }
inline float wrap_angle(float d) { return std::atan2(std::sin(d), std::cos(d)); }
// v12_decode.soft_bound with beta 20 (ONNX: Softplus(beta x) / beta).
inline float soft_bound(float x, float lo, float hi) {
    return lo + softplus(20.f * (x - lo)) / 20.f - softplus(20.f * (x - hi)) / 20.f;
}
inline float nan_to_num(float x) {
    if (std::isnan(x)) return 0.f;
    if (std::isinf(x)) return x > 0 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    return x;
}

// ------------------------------------------------------------------------------------------- weight file

struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;
};

struct WeightFile {
    std::map<std::string, std::string> header;
    std::map<std::string, Tensor> tensors;

    explicit WeightFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("v12 heads: cannot open " + path);
        char magic[8];
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "NV12HDS1", 8) != 0) throw std::runtime_error("v12 heads: bad magic in " + path);
        auto u32 = [&]() {
            uint32_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 4);
            if (!f) throw std::runtime_error("v12 heads: truncated " + path);
            return v;
        };
        std::string text(u32(), '\0');
        f.read(text.data(), std::streamsize(text.size()));
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t nl = text.find('\n', pos);
            const std::string line = text.substr(pos, nl - pos);
            pos = nl == std::string::npos ? text.size() : nl + 1;
            const size_t sp = line.find(' ');
            if (sp != std::string::npos) header[line.substr(0, sp)] = line.substr(sp + 1);
        }
        while (f.peek() != EOF) {
            std::string name(u32(), '\0');
            f.read(name.data(), std::streamsize(name.size()));
            Tensor t;
            t.shape.resize(u32());
            size_t n = 1;
            for (int& d : t.shape) {
                d = int(u32());
                n *= size_t(d);
            }
            t.data.resize(n);
            f.read(reinterpret_cast<char*>(t.data.data()), std::streamsize(n * 4));
            if (!f) throw std::runtime_error("v12 heads: truncated tensor " + name);
            tensors[name] = std::move(t);
        }
    }
    int geti(const std::string& k) const {
        auto it = header.find(k);
        if (it == header.end()) throw std::runtime_error("v12 heads: header misses " + k);
        return std::stoi(it->second);
    }
    float getf(const std::string& k) const {
        auto it = header.find(k);
        if (it == header.end()) throw std::runtime_error("v12 heads: header misses " + k);
        return std::stof(it->second);
    }
    const Tensor& t(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) throw std::runtime_error("v12 heads: weights miss " + k);
        return it->second;
    }
    bool has(const std::string& k) const { return tensors.count(k) != 0; }
};

// --------------------------------------------------------------------------------------------- model

struct Block {  // v3_trunk._KinematicTransformerBlock
    std::vector<float> ln1_g, ln1_b, ln2_g, ln2_b;
    Linear qkv, proj, ffn0, ffn2;
};

struct RefineBlock {
    Linear proj, angle_head, palm_head, w_head, peakvec;
    Block attn;
};

struct Model {
    V12HeadsConfig cfg;
    Linear geom_to_d2_0, geom_to_d2_2, vis_head_0, vis_head_2, side_0, side_2, exist_0, exist_2;
    Linear scale_0, scale_2, pdelta_0, pdelta_2;
    Linear tok_proj, geom_tok_proj, prof_tok_proj, peak2_to_tok;
    Block layers[4];
    std::vector<float> norm_g, norm_b;
    Linear angle_head, palm_res_head, palm_weight_head;
    RefineBlock refine[4];
    Linear hm_skel_gate, hm_rel_gate;
    Linear sparse_0, sparse_2;
    float sparse_temp = 10.f;
    std::vector<float> delta_z;
    Linear hyp_gate_0, hyp_gate_2;
    Linear ray_ik_proj, ray_ik_angle_head, cand_delta_ik;
    Block ray_ik_attn;
    Linear cand_rerank_0, cand_rerank_2, cand_delta_tok, cand_delta_gate, cand_delta_hyp;
    Linear cand_bone_0, cand_bone_2, hyp_bone_0, hyp_bone_2;
    Linear vis12_0, vis12_2, vis_adapt_hyp, vis_adapt_tok, vis_adapt_gate;
    float ik_mix = 0.f;
    Linear seed_0, seed_2;
    float palm_hm_gate = 0.f, temperature = 1.f;
    std::vector<float> valid_embed, joint_id_embed, init_palm, mean_profile;
    int par_idx[J], chd_idx[J];
    float has_par[J], has_chd[J], par_len[J], chd_len[J], palm_ref_len[5];

    void load(const WeightFile& w, v12::Precision prec) {
        V12HeadsConfig& c = cfg;
        c.size = w.geti("size");
        c.rows = w.geti("rows");
        c.d_model = w.geti("d_model");
        c.token_dim = w.geti("token_dim");
        c.nhead = w.geti("nhead");
        c.ffn = w.geti("ffn");
        c.num_layers = w.geti("num_layers");
        c.refine_blocks = w.geti("refine_blocks");
        c.refine_window = w.geti("refine_window");
        c.refine_angle_scale = w.getf("refine_angle_scale");
        c.window = w.geti("local_argmax_window");
        c.nms_radius = w.geti("nms_radius");
        c.topk = w.geti("pair_topk");
        c.lam_v = w.getf("pair_lambda_v");
        c.lam_d = w.getf("pair_lambda_d");
        c.hm_gate_floor = w.getf("hm_gate_floor");
        c.sparse_epipolar = w.geti("sparse_epipolar");
        c.adaptive_profile = w.geti("adaptive_profile");
        c.handedness_head = w.geti("handedness_head");
        c.existence_head = w.geti("existence_head");
        c.cand_rerank = w.geti("cand_rerank");
        c.bone_gate = w.geti("bone_gate");
        c.norm_refine = w.geti("norm_refine");
        c.vis_decode = w.geti("v12_vis_decode");
        c.ikhm_seed = w.geti("v12_ikhm_seed");
        c.refine_peakvec = w.geti("v12_refine_peakvec");
        c.ik_selected = w.geti("v12_ik_selected");
        c.kin_fuse = w.geti("v12_kin_fuse");
        c.bounded_angles = w.geti("v12_bounded_angles");
        c.chain_decode = w.geti("v12_chain_decode");
        c.sparse_planes = w.geti("sparse_planes");
        c.c4 = w.geti("c4");
        c.hm_h = c.rows / 4, c.hm_w = c.size / 4, c.pose_h = c.rows / 8, c.pose_w = c.size / 8;
        if (c.d_model != 96 || c.nhead != 4 || c.topk != K || c.num_layers > 4 || c.refine_blocks > 4 ||
            c.refine_blocks < 1 || c.window > kMaxWin || c.window % 2 == 0 || c.token_dim != 32)
            throw std::runtime_error("v12 heads: unsupported configuration");
        if (c.adaptive_profile == false) throw std::runtime_error("v12 heads: adaptive_profile=False unsupported");

        auto lin = [&](Linear& L, const std::string& name, bool bias = true) {
            const Tensor& wt = w.t(name + ".weight");
            const float* b = bias ? w.t(name + ".bias").data.data() : nullptr;
            L.pack(wt.data.data(), b, wt.shape[0], wt.shape[1], prec);
        };
        auto vec = [&](const std::string& name) { return w.t(name).data; };
        auto block = [&](Block& B, const std::string& p) {
            B.ln1_g = vec(p + ".norm1.weight"), B.ln1_b = vec(p + ".norm1.bias");
            B.ln2_g = vec(p + ".norm2.weight"), B.ln2_b = vec(p + ".norm2.bias");
            lin(B.qkv, p + ".qkv"), lin(B.proj, p + ".proj"), lin(B.ffn0, p + ".ffn.0"), lin(B.ffn2, p + ".ffn.2");
        };
        lin(geom_to_d2_0, "geom_to_d2.0"), lin(geom_to_d2_2, "geom_to_d2.2");
        lin(vis_head_0, "visibility_head.0"), lin(vis_head_2, "visibility_head.2");
        if (c.handedness_head) lin(side_0, "side_head.0"), lin(side_2, "side_head.2");
        if (c.existence_head) lin(exist_0, "exist_head.0"), lin(exist_2, "exist_head.2");
        lin(scale_0, "scale_mlp.0"), lin(scale_2, "scale_mlp.2");
        lin(pdelta_0, "profile_delta_mlp.0"), lin(pdelta_2, "profile_delta_mlp.2");
        lin(tok_proj, "tok_proj"), lin(geom_tok_proj, "geom_tok_proj"), lin(prof_tok_proj, "prof_tok_proj");
        lin(peak2_to_tok, "peak2_to_tok");
        for (int i = 0; i < c.num_layers; ++i) block(layers[i], "transformer.layers." + std::to_string(i));
        norm_g = vec("transformer.norm.weight"), norm_b = vec("transformer.norm.bias");
        lin(angle_head, "angle_head"), lin(palm_res_head, "palm_res_head"), lin(palm_weight_head, "palm_weight_head");
        for (int i = 0; i < c.refine_blocks; ++i) {
            RefineBlock& R = refine[i];
            if (i == 0) {
                lin(R.proj, "refine_proj.0"), block(R.attn, "refine_attn"), lin(R.angle_head, "refine_angle_head");
                lin(R.palm_head, "refine_palm_head"), lin(R.w_head, "refine_w_head");
            } else {
                const std::string p = "refine_extra_blocks." + std::to_string(i - 1);
                lin(R.proj, p + ".proj.0"), block(R.attn, p + ".attn"), lin(R.angle_head, p + ".angle_head");
                lin(R.palm_head, p + ".palm_head"), lin(R.w_head, p + ".w_head");
            }
            if (c.refine_peakvec) lin(R.peakvec, "v12_peakvec." + std::to_string(i), false);
        }
        lin(hm_skel_gate, "hm_skel_gate"), lin(hm_rel_gate, "hm_rel_gate");
        if (c.sparse_epipolar) {
            lin(sparse_0, "sparse_refiner.mlp.0"), lin(sparse_2, "sparse_refiner.mlp.2");
            sparse_temp = std::exp(w.t("sparse_refiner.log_temp").data[0]);
            delta_z = vec("sparse_refiner.delta_z");
            if (int(delta_z.size()) != c.sparse_planes) throw std::runtime_error("v12 heads: delta_z size");
        }
        lin(hyp_gate_0, "hyp_gate.0"), lin(hyp_gate_2, "hyp_gate.2");
        lin(ray_ik_proj, "ray_ik_proj.0"), block(ray_ik_attn, "ray_ik_attn"), lin(ray_ik_angle_head, "ray_ik_angle_head");
        if (c.cand_rerank) {
            lin(cand_rerank_0, "cand_rerank_mlp.0"), lin(cand_rerank_2, "cand_rerank_mlp.2");
            lin(cand_delta_tok, "cand_delta_tok", false), lin(cand_delta_gate, "cand_delta_gate", false);
            lin(cand_delta_hyp, "cand_delta_hyp", false), lin(cand_delta_ik, "cand_delta_ik", false);
        }
        if (c.bone_gate) {
            lin(cand_bone_0, "cand_bone_mlp.0"), lin(cand_bone_2, "cand_bone_mlp.2", false);
            lin(hyp_bone_0, "hyp_bone_mlp.0"), lin(hyp_bone_2, "hyp_bone_mlp.2", false);
            auto ints = [&](const std::string& n, int* o) {
                const auto& d = w.t(n).data;
                for (int i = 0; i < J; ++i) o[i] = int(std::lround(d[i]));
            };
            auto flts = [&](const std::string& n, float* o, int cnt) {
                const auto& d = w.t(n).data;
                std::copy(d.begin(), d.begin() + cnt, o);
            };
            ints("_bone_par_idx", par_idx), ints("_bone_chd_idx", chd_idx);
            flts("_bone_has_par", has_par, J), flts("_bone_has_chd", has_chd, J);
            flts("_bone_par_len", par_len, J), flts("_bone_chd_len", chd_len, J);
            flts("_palm_ref_len", palm_ref_len, 5);
        }
        if (c.vis_decode) {
            lin(vis12_0, "v12_vis_head.mlp.0"), lin(vis12_2, "v12_vis_head.mlp.2");
            lin(vis_adapt_hyp, "v12_vis_adapt.hyp", false), lin(vis_adapt_tok, "v12_vis_adapt.tok", false);
            lin(vis_adapt_gate, "v12_vis_adapt.gate", false);
            ik_mix = clampf(w.t("v12_vis_adapt.ik_mix").data[0], 0.f, 1.f);
        }
        if (c.ikhm_seed) lin(seed_0, "v12_seed.mlp.0"), lin(seed_2, "v12_seed.mlp.2");
        palm_hm_gate = w.t("palm_hm_gate").data[0];
        temperature = w.t("temperature").data[0];
        valid_embed = vec("valid_embed"), joint_id_embed = vec("joint_id_embed");
        init_palm = vec("init_palm"), mean_profile = vec("mean_profile");
        if (int(valid_embed.size()) != c.c4 || mean_profile.size() != 33) throw std::runtime_error("v12 heads: sizes");
        // Index buffers must match the skeleton tables compiled in here.
        const auto& pi = w.t("palm_idx").data;
        const auto& ba = w.t("bone_a").data;
        const auto& bb = w.t("bone_b").data;
        for (int i = 0; i < 6; ++i)
            if (int(pi[i]) != PALM_IDX[i]) throw std::runtime_error("v12 heads: palm_idx differs");
        for (int b = 0; b < NB; ++b)
            if (int(ba[b]) != bone_a(b) || int(bb[b]) != bone_b(b)) throw std::runtime_error("v12 heads: bones differ");
    }
};

// ------------------------------------------------------------------------------------- skeleton (sk.*)

struct Geo {
    float f, ou, ov, base, zc, mir;
    float off0, off1;
    int size;
};

// sk.decode_model_frame
inline void decode_pt(const Geo& g, float u, float v, float disp, float* p) {
    const float half = float(g.size) / 2.f;
    float pu = u * half + half;
    const float pv = v * half + half;
    if (g.mir > 0.5f) pu = float(g.size - 1) - pu;
    const float dc = disp * (float(g.size) / DISP_DIV);
    const float inv_z = clampf(dc / (g.f * g.base) + 1.f / g.zc, 1.f / 5.f, 1.f / 0.1f);
    const float z = 1.f / inv_z;
    float x = (pu + g.ou) * z / g.f;
    const float y = (pv + g.ov) * z / g.f;
    if (g.mir > 0.5f) x = -x;
    p[0] = x, p[1] = y, p[2] = z;
}

// sk.encode_model_frame
inline void encode_pt(const Geo& g, const float* p, float* kp, float* disp) {
    const float half = float(g.size) / 2.f;
    const float x = g.mir > 0.5f ? -p[0] : p[0];
    const float z = std::max(p[2], 0.02f);
    float pu = g.f * x / z - g.ou;
    const float pv = g.f * p[1] / z - g.ov;
    if (g.mir > 0.5f) pu = float(g.size - 1) - pu;
    kp[0] = (pu - half) / half;
    kp[1] = (pv - half) / half;
    *disp = g.f * g.base * (1.f / z - 1.f / g.zc) / (float(g.size) / DISP_DIV);
}

// sk.crop_geometry_features
void crop_geometry_features(const float* geo, float valid, int size, float* out) {
    const float f = std::max(geo[0], 1.f), ou = geo[1], ov = geo[2];
    const float base = std::max(geo[3], 0.f), zc = std::max(geo[4], 0.05f);
    const bool mir = geo[5] > 0.5f;
    const float half = float(size) / 2.f;
    const float sign_mir = mir ? -1.f : 1.f;
    const float off0 = geo[6], off1 = geo[7];
    out[0] = clampf(base / zc, -5.f, 5.f);
    out[1] = clampf(half / f, 0.f, 5.f);
    out[2] = clampf(10.f * zc * half / f, 0.f, 5.f);
    out[3] = std::log(clampf(f * base / (zc * float(size)), 1e-3f, 1e3f));
    out[4] = clampf(sign_mir * (ou + half) / f, -4.f, 4.f);
    out[5] = clampf((ov + half) / f, -4.f, 4.f);
    out[6] = clampf(0.5f / zc, 0.f, 5.f);
    out[7] = clampf(off0, 0.f, 2.f);
    out[8] = clampf(off1 * valid, 0.f, 2.f);
    out[9] = clampf((off0 - off1) * valid, -2.f, 2.f);
}

// sk._rest_frames: per digit 3x3 (columns d, a, c), row-major m[r][col].
void rest_frames(const float* profile, float (*frames)[3][3]) {
    for (int d = 0; d < NF; ++d) {
        const float* base = profile + 3 * (d + 1);
        float dv[3], a[3], c[3], tmp[3];
        unit3(base, dv, 1e-9f);
        const float n[3] = {0.f, 0.f, 1.f};
        cross3(n, dv, tmp);
        unit3(tmp, a, 1e-9f);
        cross3(dv, a, c);
        for (int r = 0; r < 3; ++r) frames[d][r][0] = dv[r], frames[d][r][1] = a[r], frames[d][r][2] = c[r];
    }
}

inline void local_rotation(float flex, float side, float (*r)[3]) {
    const float cf = std::cos(flex), sf = std::sin(flex), cs = std::cos(side), ss = std::sin(side);
    r[0][0] = cf * cs, r[0][1] = -cf * ss, r[0][2] = sf;
    r[1][0] = ss, r[1][1] = cs, r[1][2] = 0.f;
    r[2][0] = -sf * cs, r[2][1] = sf * ss, r[2][2] = cf;
}

inline void matmul3(const float (*a)[3], const float (*b)[3], float (*o)[3]) {
    float t[3][3];
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) t[i][k] = a[i][0] * b[0][k] + a[i][1] * b[1][k] + a[i][2] * b[2][k];
    std::memcpy(o, t, sizeof t);
}

// export_v9_opt_split.fk_vectorized (== sk.forward_kinematics_local): joints [21][3] in palm coordinates.
void forward_kinematics(const float* profile, const float* angles, float (*out)[3]) {
    float frames[NF][3][3];
    rest_frames(profile, frames);
    for (int k = 0; k < 6; ++k)
        for (int c = 0; c < 3; ++c) out[PALM_IDX[k]][c] = profile[3 * k + c];
    for (int d = 0; d < NF; ++d) {
        float frame[3][3];
        std::memcpy(frame, frames[d], sizeof frame);
        float pos[3] = {profile[3 * (d + 1)], profile[3 * (d + 1) + 1], profile[3 * (d + 1) + 2]};
        for (int i = 0; i < 3; ++i) {
            const int b = 3 * d + i;
            float rot[3][3];
            local_rotation(angles[2 * b], angles[2 * b + 1], rot);
            matmul3(frame, rot, frame);
            const float len = profile[18 + b];
            for (int c = 0; c < 3; ++c) pos[c] = pos[c] + len * frame[c][0];
            std::memcpy(out[CHAINS[d][i + 1]], pos, sizeof pos);
        }
    }
}

// sk.palm_frame (rows x, y, z)
void palm_frame(const float (*jt)[3], float (*axes)[3]) {
    float t[3], n[3], a[3], b[3], x[3], z[3], y[3];
    for (int c = 0; c < 3; ++c) t[c] = jt[9][c] - jt[0][c];
    unit3(t, x, 1e-9f);
    for (int c = 0; c < 3; ++c) a[c] = jt[5][c] - jt[0][c], b[c] = jt[17][c] - jt[0][c];
    cross3(a, b, n);
    const float nx = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
    for (int c = 0; c < 3; ++c) t[c] = n[c] - nx * x[c];
    unit3(t, z, 1e-9f);
    cross3(z, x, y);
    for (int c = 0; c < 3; ++c) axes[0][c] = x[c], axes[1][c] = y[c], axes[2][c] = z[c];
}

// v12_decode.inverse_kinematics_safe
void inverse_kinematics_safe(const float (*jt)[3], const float* profile, float* angles) {
    float axes[3][3], local[J][3], frames[NF][3][3];
    palm_frame(jt, axes);
    for (int p = 0; p < J; ++p) {
        const float d[3] = {jt[p][0] - jt[0][0], jt[p][1] - jt[0][1], jt[p][2] - jt[0][2]};
        for (int i = 0; i < 3; ++i) local[p][i] = axes[i][0] * d[0] + axes[i][1] * d[1] + axes[i][2] * d[2];
    }
    rest_frames(profile, frames);
    for (int d = 0; d < NF; ++d) {
        float frame[3][3];
        std::memcpy(frame, frames[d], sizeof frame);
        for (int i = 0; i < 3; ++i) {
            const int a = CHAINS[d][i], b = CHAINS[d][i + 1];
            const float dv[3] = {local[b][0] - local[a][0], local[b][1] - local[a][1], local[b][2] - local[a][2]};
            float v[3], vl[3];
            unit3(dv, v, 1e-9f);
            for (int k = 0; k < 3; ++k) vl[k] = frame[0][k] * v[0] + frame[1][k] * v[1] + frame[2][k] * v[2];
            const float side = std::asin(clampf(vl[1], -1.f + 1e-6f, 1.f - 1e-6f));
            const float flex = std::atan2(-vl[2], vl[0]);
            const int bone = 3 * d + i;
            angles[2 * bone] = nan_to_num(flex);
            angles[2 * bone + 1] = nan_to_num(side);
            float rot[3][3];
            local_rotation(flex, side, rot);
            matmul3(frame, rot, frame);
        }
    }
}

void bound_angles(float* angles) {
    constexpr float kDeg = float(3.14159265358979323846 / 180.0);
    for (int b = 0; b < NB; ++b) {
        angles[2 * b] = soft_bound(angles[2 * b], ROM_DEG[b][0] * kDeg, ROM_DEG[b][1] * kDeg);
        angles[2 * b + 1] = soft_bound(angles[2 * b + 1], ROM_DEG[b][2] * kDeg, ROM_DEG[b][3] * kDeg);
    }
}

// sk.weighted_procrustes with export_v9_opt_split.horn_procrustes_12: rot [3][3], t[3].
void weighted_procrustes(const float (*src)[3], const float (*tgt)[3], const float* weights, int n, float (*rot)[3],
                         float* t) {
    float w[8];
    float wsum = 0.f;
    for (int i = 0; i < n; ++i) w[i] = std::max(weights[i], 0.f), wsum += w[i];
    for (int i = 0; i < n; ++i) w[i] = wsum > 0.f ? w[i] / std::max(wsum, 1e-8f) : 1.f / float(n);
    float sc[3] = {0, 0, 0}, tc[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) sc[c] += src[i][c] * w[i], tc[c] += tgt[i][c] * w[i];
    float h[3][3] = {};
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) h[a][b] += (src[i][a] - sc[a]) * w[i] * (tgt[i][b] - tc[b]);
    const float sxx = h[0][0], sxy = h[0][1], sxz = h[0][2], syx = h[1][0], syy = h[1][1], syz = h[1][2],
                szx = h[2][0], szy = h[2][1], szz = h[2][2];
    float nm[4][4] = {{sxx + syy + szz, syz - szy, szx - sxz, sxy - syx},
                      {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
                      {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
                      {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz}};
    float fro = 0.f;
    for (auto& r : nm)
        for (float v : r) fro += v * v;
    fro = std::max(std::sqrt(fro), 1e-20f);
    float a[4][4];
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) a[i][k] = nm[i][k] / fro + (i == k ? 1.f : 0.f);
    for (int it = 0; it < 12; ++it) {
        float b[4][4];
        float s = 0.f;
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k) {
                b[i][k] = a[i][0] * a[0][k] + a[i][1] * a[1][k] + a[i][2] * a[2][k] + a[i][3] * a[3][k];
                s += b[i][k] * b[i][k];
            }
        s = std::max(std::sqrt(s), 1e-30f);
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k) a[i][k] = b[i][k] / s;
    }
    int sel = 0;
    float best = -1.f;
    for (int col = 0; col < 4; ++col) {
        const float nrm = a[0][col] * a[0][col] + a[1][col] * a[1][col] + a[2][col] * a[2][col] + a[3][col] * a[3][col];
        if (nrm > best) best = nrm, sel = col;
    }
    float q[4] = {a[0][sel], a[1][sel], a[2][sel], a[3][sel]};
    const float qn = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-30f);
    for (float& v : q) v /= qn;
    const float qw = q[0], x = q[1], y = q[2], z = q[3];
    rot[0][0] = qw * qw + x * x - y * y - z * z, rot[0][1] = 2 * (x * y - qw * z), rot[0][2] = 2 * (x * z + qw * y);
    rot[1][0] = 2 * (x * y + qw * z), rot[1][1] = qw * qw - x * x + y * y - z * z, rot[1][2] = 2 * (y * z - qw * x);
    rot[2][0] = 2 * (x * z - qw * y), rot[2][1] = 2 * (y * z + qw * x), rot[2][2] = qw * qw - x * x - y * y + z * z;
    for (int c = 0; c < 3; ++c) t[c] = tc[c] - (rot[c][0] * sc[0] + rot[c][1] * sc[1] + rot[c][2] * sc[2]);
}

// joints = FK(profile, angles) placed by the weighted palm Procrustes onto palm_target.
void pose_hand(const float* profile, const float* angles, const float (*palm_target)[3], const float* w_palm,
               float (*joints)[3]) {
    float local[J][3], src[6][3], rot[3][3], t[3];
    forward_kinematics(profile, angles, local);
    for (int k = 0; k < 6; ++k) std::memcpy(src[k], local[PALM_IDX[k]], sizeof src[k]);
    weighted_procrustes(src, palm_target, w_palm, 6, rot, t);
    for (int p = 0; p < J; ++p)
        for (int c = 0; c < 3; ++c)
            joints[p][c] = local[p][0] * rot[c][0] + local[p][1] * rot[c][1] + local[p][2] * rot[c][2] + t[c];
}

// Lower median of n values (export_v9_split._sort_median).
inline float lower_median(float* v, int n) {
    std::sort(v, v + n);
    return v[(n - 1) / 2];
}

// F.grid_sample(bilinear, align_corners=False) of one point on an [H][W] plane grid: tap indices + weights.
struct Taps {
    int idx[4];
    float w[4];
};
inline Taps bilinear_taps(float gx, float gy, int h, int w, bool border) {
    float ix = ((gx + 1.f) * float(w) - 1.f) / 2.f;
    float iy = ((gy + 1.f) * float(h) - 1.f) / 2.f;
    if (border) ix = clampf(ix, 0.f, float(w - 1)), iy = clampf(iy, 0.f, float(h - 1));
    const float fx0 = std::floor(ix), fy0 = std::floor(iy);
    const int x0 = int(fx0), y0 = int(fy0);
    const float tx = ix - fx0, ty = iy - fy0;
    Taps t;
    const int xs[2] = {x0, x0 + 1}, ys[2] = {y0, y0 + 1};
    const float wx[2] = {1.f - tx, tx}, wy[2] = {1.f - ty, ty};
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int k = 2 * a + b;
            const bool in = xs[b] >= 0 && xs[b] < w && ys[a] >= 0 && ys[a] < h;
            t.idx[k] = in ? ys[a] * w + xs[b] : 0;
            t.w[k] = in ? wy[a] * wx[b] : 0.f;
        }
    return t;
}
inline float tap(const float* plane, const Taps& t) {
    return plane[t.idx[0]] * t.w[0] + plane[t.idx[1]] * t.w[1] + plane[t.idx[2]] * t.w[2] + plane[t.idx[3]] * t.w[3];
}

// ------------------------------------------------------------------------------------- per-hand state

struct Win {  // a top-k peak's local-window probability (zero outside)
    int y0 = 0, x0 = 0, h = 0, w = 0;
    float p[kMaxWin * kMaxWin];
};

struct Peaks {  // v9_opt_v2_dsp.topk_nms_peaks for one view
    float kp[J][K][2], logp[J][K], disp[J][K], conf[J], ent[J], peak2[J][3];
    bool ok[J][K];
    int idx[J][K];
    Win win[J][K];
};

struct Cands {  // epipolar_pairs(return_candidates=True)
    float u0[J][KK], v0[J][KK], u1[J][KK], v1[J][KK], disp[J][KK], v_err[J][KK], d_err[J][KK], legacy[J][KK];
    float score[J][KK];  // cand_logits (score + delta, invalid = -1e9)
    bool valid[J][KK];
};

struct Pair {
    int i[J], j[J];
    float u0[J], v0[J], u1[J], v1[J], disp[J], prior[J], v_err[J], d_err[J], margin[J];
};

struct Work {
    std::vector<float> z[2], tmp;         // per view [J][HW] scaled logits (T != 1); NMS scratch
    const float* zmap[2][J];              // scaled logits per joint (the input itself when T == 1)
    float lse[2][J];                      // log-softmax = z - lse
    std::vector<uint16_t> h16;
    std::vector<float> a, b, c, d, e, f, g;  // decode scratch
    std::vector<float> blk_h, blk_qkv, blk_att, blk_ffn;  // transformer block only
    Peaks pk[2];
    Cands cand;
    Pair pair;
    void alloc(const V12HeadsConfig& cfg) {
        const size_t hw = size_t(cfg.hm_h) * cfg.hm_w;
        for (int v = 0; v < 2; ++v) z[v].assign(J * hw, 0.f);
        tmp.assign(hw, 0.f);
        const size_t big = size_t(J) * KK * 64 + 4096;
        for (auto* v : {&a, &b, &c, &d, &e, &f, &g}) v->assign(big, 0.f);
        blk_h.assign(size_t(J) * cfg.d_model, 0.f);
        blk_qkv.assign(size_t(J) * 3 * cfg.d_model, 0.f);
        blk_att.assign(size_t(J) * cfg.d_model, 0.f);
        blk_ffn.assign(size_t(J) * cfg.ffn, 0.f);
        h16.assign(big * 2, 0);
    }
};

}  // namespace

// ------------------------------------------------------------------------------------------------- Impl

struct V12Heads::Impl {
    Model m;
    std::vector<Work> work;
    // thread pool
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> generation{0};
    std::atomic<int> pending{0};
    bool stop = false;
    int job_n = 0;
    const V12HeadsInputs* job_in = nullptr;
    const V12HeadsOutputs* job_out = nullptr;

    void hand(Work& w, int n, const V12HeadsInputs& in, const V12HeadsOutputs& out);
    void run_slice(int t, int nthreads);

    // ---- helpers
    const V12HeadsConfig& cfg() const { return m.cfg; }
    void lin(const Linear& L, const float* x, int rows, int ldx, float* y, int ldy, Act act, bool acc, Work& w) const {
        linear(L, x, rows, ldx, y, ldy, act, acc, w.h16.data());
    }
    void layer_norm(const float* x, float* y, int rows, const float* g, const float* b) const;
    void block(const Block& B, float* x, Work& w) const;
    void topk_peaks(const float* hm, const float* disp, int view, Work& w, Peaks& pk) const;
    void pool_features(const Win& win, const float* pose, float* f) const;
};

void V12Heads::Impl::layer_norm(const float* x, float* y, int rows, const float* g, const float* b) const {
    const int d = m.cfg.d_model;
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * d;
        float* yr = y + size_t(r) * d;
        float mean = 0.f;
        for (int i = 0; i < d; ++i) mean += xr[i];
        mean /= float(d);
        float var = 0.f;
        for (int i = 0; i < d; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        var /= float(d);
        const float inv = 1.f / std::sqrt(var + 1e-5f);
        if (g)
            for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * inv * g[i] + b[i];
        else
            for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * inv;
    }
}

// v3_trunk._KinematicTransformerBlock on x [J][96] in place.
void V12Heads::Impl::block(const Block& B, float* x, Work& w) const {
    const int d = m.cfg.d_model, nh = m.cfg.nhead, hd = d / nh;
    float* h = w.blk_h.data();
    float* qkv = w.blk_qkv.data();
    float* att = w.blk_att.data();
    float* ffn = w.blk_ffn.data();
    layer_norm(x, h, J, B.ln1_g.data(), B.ln1_b.data());
    lin(B.qkv, h, J, d, qkv, 3 * d, Act::None, false, w);
    const float scale = 1.f / std::sqrt(float(hd));
    for (int head = 0; head < nh; ++head) {
        for (int i = 0; i < J; ++i) {
            const float* q = qkv + size_t(i) * 3 * d + head * hd;
            float s[J];
            float mx = NEG_INF;
            for (int j = 0; j < J; ++j) {
                const float* k = qkv + size_t(j) * 3 * d + d + head * hd;
                float acc = 0.f;
                for (int e = 0; e < hd; ++e) acc += q[e] * k[e];
                s[j] = acc * scale;
                mx = std::max(mx, s[j]);
            }
            float sum = 0.f;
            for (int j = 0; j < J; ++j) s[j] = std::exp(s[j] - mx), sum += s[j];
            const float inv = 1.f / sum;
            float o[64] = {};
            for (int j = 0; j < J; ++j) {
                const float* v = qkv + size_t(j) * 3 * d + 2 * d + head * hd;
                const float a = s[j] * inv;
                for (int e = 0; e < hd; ++e) o[e] += a * v[e];
            }
            std::memcpy(att + size_t(i) * d + head * hd, o, sizeof(float) * hd);
        }
    }
    lin(B.proj, att, J, d, x, d, Act::None, true, w);
    layer_norm(x, h, J, B.ln2_g.data(), B.ln2_b.data());
    lin(B.ffn0, h, J, d, ffn, m.cfg.ffn, Act::Gelu, false, w);
    lin(B.ffn2, ffn, J, m.cfg.ffn, x, d, Act::None, true, w);
}

// v9_opt_v2_dsp.topk_nms_peaks for one view (21 maps). Leaves, for the lazily sampled log-softmax, the scaled
// logits (w.zmap) and their log-sum-exp (w.lse).
void V12Heads::Impl::topk_peaks(const float* hm, const float* disp, int view, Work& w, Peaks& pk) const {
    const V12HeadsConfig& c = m.cfg;
    const int h = c.hm_h, wd = c.hm_w, hw = h * wd, half = c.window / 2, r = c.nms_radius;
    const float temp = m.temperature;
    const float inv_log_hw = 1.f / float(std::log(double(std::max(hw, 2))));
    const float hs = float(c.size) / 2.f;
    auto gx = [&](int x) { return ((float(x) + 0.5f) * (float(c.size) / float(wd)) - 0.5f - hs) / hs; };
    auto gy = [&](int y) { return ((float(y) + 0.5f) * (float(c.size) / float(h)) - 0.5f - hs) / hs; };
    for (int j = 0; j < J; ++j) {
        const float* src = hm + size_t(j) * hw;
        // z = hm * T (aliases hm when T == 1): the log-softmax is z - lse, sampled lazily (no map is stored).
        float* zbuf = w.z[view].data() + size_t(j) * hw;
        const float* z = temp == 1.f ? src : zbuf;
        const float mx = temp == 1.f ? v12::scale_max(src, 1.f, const_cast<float*>(src), size_t(hw))  // read only
                                     : v12::scale_max(src, temp, zbuf, size_t(hw));
        // One pass gives the softmax normaliser and the entropy: with e = exp(z - mx), s = sum e,
        // -sum p log p = log s - sum e (z - mx) / s. (The reference's log(p + 1e-9) differs by < 1e-9 per cell.)
        // p itself is only read inside the peak windows, so it is evaluated there: p = exp(z - mx) / s.
        float edot = 0.f;
        const float s = v12::exp_sum_dot(z, mx, size_t(hw), &edot);
        const float log_s = std::log(s);
        const float inv_s = 1.f / s;
        w.zmap[view][j] = z;
        w.lse[view][j] = mx + log_s;
        pk.conf[j] = inv_s;  // exp(z_max - lse)
        pk.ent[j] = (log_s - edot * inv_s) * inv_log_hw;
        auto pe = [&](int i) { return std::exp(z[i] - mx); };  // unnormalised p
        float vals[K];
        int idx[K];
        const int found = v12::nms_topk(z, h, wd, r, K, vals, idx, w.tmp.data());
        for (int k = 0; k < K; ++k) {
            pk.ok[j][k] = k < found && std::isfinite(vals[k]);
            pk.idx[j][k] = pk.ok[j][k] ? idx[k] : idx[0];
        }
        const float* dm = disp + size_t(j) * hw;
        for (int k = 0; k < K; ++k) {
            const int py = pk.idx[j][k] / wd, px = pk.idx[j][k] % wd;
            Win& wn = pk.win[j][k];
            const int y0 = std::max(0, py - half), y1 = std::min(h - 1, py + half);
            const int x0 = std::max(0, px - half), x1 = std::min(wd - 1, px + half);
            wn.y0 = y0, wn.x0 = x0, wn.h = y1 - y0 + 1, wn.w = x1 - x0 + 1;
            float sum = 0.f;
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const float e = pe(y * wd + x);
                    wn.p[(y - y0) * wn.w + (x - x0)] = e;
                    sum += e;
                }
            const float inv = 1.f / std::max(sum, 1e-12f * s);  // reference clamps the normalised mass
            float u = 0.f, v = 0.f, dl = 0.f;
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    float& pl = wn.p[(y - y0) * wn.w + (x - x0)];
                    pl *= inv;
                    u += pl * gx(x);
                    v += pl * gy(y);
                    dl += pl * dm[y * wd + x];
                }
            pk.kp[j][k][0] = u, pk.kp[j][k][1] = v, pk.disp[j][k] = dl;
            pk.logp[j][k] = z[pk.idx[j][k]] - mx - log_s;
        }
        // peak2: the k = 1 peak's offset from the top-1 coordinate and its 3x3 probability mass.
        const int py1 = pk.idx[j][1] / wd, px1 = pk.idx[j][1] % wd;
        float mass = 0.f;
        for (int y = std::max(0, py1 - 1); y <= std::min(h - 1, py1 + 1); ++y)
            for (int x = std::max(0, px1 - 1); x <= std::min(wd - 1, px1 + 1); ++x) mass += pe(y * wd + x);
        pk.peak2[j][0] = gx(px1) - pk.kp[j][0][0];
        pk.peak2[j][1] = gy(py1) - pk.kp[j][0][1];
        pk.peak2[j][2] = mass * inv_s;
    }
}

// einsum("hw,chw->c", pool(p_local), pose): token features pooled at a peak (pool = 2x2 sum when 1/4 -> 1/8).
void V12Heads::Impl::pool_features(const Win& wn, const float* pose, float* f) const {
    const V12HeadsConfig& c = m.cfg;
    const int ph = c.pose_h, pw = c.pose_w, phw = ph * pw, ch = c.token_dim;
    for (int k = 0; k < ch; ++k) f[k] = 0.f;
    if (c.hm_h == ph && c.hm_w == pw) {
        for (int y = 0; y < wn.h; ++y)
            for (int x = 0; x < wn.w; ++x) {
                const float pv = wn.p[y * wn.w + x];
                const int cell = (wn.y0 + y) * pw + wn.x0 + x;
                for (int k = 0; k < ch; ++k) f[k] += pv * pose[size_t(k) * phw + cell];
            }
        return;
    }
    // F.avg_pool2d(p, 2) * 4 over the pooled cells the window touches.
    const int py0 = wn.y0 / 2, py1 = (wn.y0 + wn.h - 1) / 2, px0 = wn.x0 / 2, px1 = (wn.x0 + wn.w - 1) / 2;
    for (int py = py0; py <= py1; ++py)
        for (int px = px0; px <= px1; ++px) {
            float s = 0.f;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int y = 2 * py + dy - wn.y0, x = 2 * px + dx - wn.x0;
                    if (y >= 0 && y < wn.h && x >= 0 && x < wn.w) s += wn.p[y * wn.w + x];
                }
            const float pv = s / 4.f * 4.f;
            if (pv == 0.f) continue;
            const int cell = py * pw + px;
            for (int k = 0; k < ch; ++k) f[k] += pv * pose[size_t(k) * phw + cell];
        }
}

namespace {

// v12_decode._chain_len_cost
inline float chain_len_cost(float dist, float ln) {
    const float rel = std::fabs((dist - ln) / std::max(ln, 1e-3f));
    return 1.f * std::max(rel - 0.15f, 0.f) / 0.15f;
}

// v12_decode._finger_viterbi -> score; picks[4]
float finger_viterbi(const float (*unary)[KK], const float (*pts)[KK][3], const float* wrist, const float* profile,
                     int f, int* picks) {
    const int* ch = CHAINS[f];
    const float* palm = profile;
    const float pd[3] = {palm[3 * (f + 1)] - palm[0], palm[3 * (f + 1) + 1] - palm[1], palm[3 * (f + 1) + 2] - palm[2]};
    const float palm_len = norm3(pd);
    float dp[KK];
    for (int c = 0; c < KK; ++c) dp[c] = unary[ch[0]][c] - chain_len_cost(dist3(pts[ch[0]][c], wrist), palm_len);
    int back[3][KK];
    for (int i = 0; i < 3; ++i) {
        const int a = ch[i], b = ch[i + 1];
        const float ln = profile[18 + 3 * f + i];
        float ndp[KK];
        for (int cb = 0; cb < KK; ++cb) {
            float best = NEG_INF;
            int arg = 0;
            for (int ca = 0; ca < KK; ++ca) {
                const float tr = dp[ca] - chain_len_cost(dist3(pts[a][ca], pts[b][cb]), ln);
                if (tr > best || ca == 0) best = tr, arg = ca;
            }
            ndp[cb] = best + unary[b][cb];
            back[i][cb] = arg;
        }
        std::memcpy(dp, ndp, sizeof dp);
    }
    int sel = 0;
    for (int c = 1; c < KK; ++c)
        if (dp[c] > dp[sel]) sel = c;
    const float score = dp[sel];
    picks[3] = sel;
    for (int i = 2; i >= 0; --i) sel = back[i][sel], picks[i] = sel;
    return score;
}

}  // namespace

// ----------------------------------------------------------------------------------------- one hand

void V12Heads::Impl::hand(Work& w, int n, const V12HeadsInputs& in, const V12HeadsOutputs& out) {
    const V12HeadsConfig& c = m.cfg;
    const int h4 = c.hm_h, w4 = c.hm_w, hw = h4 * w4, ph = c.pose_h, pw = c.pose_w, phw = ph * pw;
    const int D = c.d_model, TD = c.token_dim, C4 = c.c4;
    const size_t view_hm = size_t(42) * hw, view_s = size_t(c.s_ch) * hw, view_pose = size_t(TD) * phw;
    const float* hm_disp = in.hm_disp + size_t(n) * 2 * view_hm;
    const float* s_feat = in.s_feat + size_t(n) * 2 * view_s;
    const float* pose8 = in.pose8 + size_t(n) * 2 * view_pose;
    const float* f16 = in.f16_pool + size_t(n) * 2 * C4;
    const float* sat4 = in.sat4 + size_t(n) * 2 * hw;
    const float* geo = in.geometry + size_t(n) * 8;
    const float valid = in.second_valid[n];
    const float vj = valid;
    const bool stereo = valid > 0.5f;

    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5], geo[6], geo[7], c.size};

    // ---- cpu_features_v10: view 1 maps masked by second_valid
    // (hm1 / disp1 / s1 / pose1 / g1 / sat1 are the view-1 tensors times valid)
    float geom_feat[10];
    crop_geometry_features(geo, valid, c.size, geom_feat);

    static thread_local std::vector<float> view1;  // masked view-1 copies (only when valid != 1)
    const float* hm0 = hm_disp;
    const float* disp0 = hm_disp + size_t(J) * hw;
    const float* s0 = s_feat;
    const float* pose0 = pose8;
    const float* g0 = f16;
    const float* sat0m = sat4;
    const float *hm1, *disp1, *s1, *pose1, *g1, *sat1m;
    if (valid == 1.f) {
        hm1 = hm_disp + view_hm, disp1 = hm1 + size_t(J) * hw, s1 = s_feat + view_s, pose1 = pose8 + view_pose;
        g1 = f16 + C4, sat1m = sat4 + hw;
    } else {
        const size_t total = view_hm + view_s + view_pose + C4 + hw;
        view1.resize(total);
        float* p = view1.data();
        auto copy = [&](const float* src, size_t cnt) {
            float* d = p;
            for (size_t i = 0; i < cnt; ++i) d[i] = src[i] * valid;
            p += cnt;
            return d;
        };
        hm1 = copy(hm_disp + view_hm, view_hm);
        disp1 = hm1 + size_t(J) * hw;
        s1 = copy(s_feat + view_s, view_s);
        pose1 = copy(pose8 + view_pose, view_pose);
        g1 = copy(f16 + C4, C4);
        sat1m = copy(sat4 + hw, hw);
    }

    // d2_vis = relu(0.5 (g0 + g1 v) + valid_embed v); d2 = d2_vis + geom_to_d2(geom_feat)
    std::vector<float> d2vis(C4), d2(C4);
    for (int i = 0; i < C4; ++i) d2vis[i] = std::max(0.5f * (g0[i] + g1[i] * valid) + m.valid_embed[i] * valid, 0.f);
    {
        float hid[64];
        lin(m.geom_to_d2_0, geom_feat, 1, 10, hid, 64, Act::Relu, false, w);
        lin(m.geom_to_d2_2, hid, 1, 64, d2.data(), C4, Act::None, false, w);
        for (int i = 0; i < C4; ++i) d2[i] = d2vis[i] + d2[i];
    }

    // ---- peaks (topk_nms_peaks) per view
    Peaks& pk0 = w.pk[0];
    Peaks& pk1 = w.pk[1];
    topk_peaks(hm0, disp0, 0, w, pk0);
    topk_peaks(hm1, disp1, 1, w, pk1);
    float kp0[J][2], kp1[J][2], conf0[J], conf1[J], ent0[J], ent1[J], dd0[J], dd1[J], sat0[J], sat1[J];
    float peak2_1m[J][3];
    for (int j = 0; j < J; ++j) {
        kp0[j][0] = pk0.kp[j][0][0], kp0[j][1] = pk0.kp[j][0][1];
        kp1[j][0] = pk1.kp[j][0][0], kp1[j][1] = pk1.kp[j][0][1];
        conf0[j] = pk0.conf[j], conf1[j] = pk1.conf[j] * vj;
        ent0[j] = pk0.ent[j], ent1[j] = pk1.ent[j] * vj;
        dd0[j] = pk0.disp[j][0], dd1[j] = pk1.disp[j][0];
        for (int q = 0; q < 3; ++q) peak2_1m[j][q] = pk1.peak2[j][q] * vj;
        float s = 0.f;
        const Win& a = pk0.win[j][0];
        for (int y = 0; y < a.h; ++y)
            for (int x = 0; x < a.w; ++x) s += a.p[y * a.w + x] * sat0m[(a.y0 + y) * w4 + a.x0 + x];
        sat0[j] = s;
        s = 0.f;
        const Win& b = pk1.win[j][0];
        for (int y = 0; y < b.h; ++y)
            for (int x = 0; x < b.w; ++x) s += b.p[y * b.w + x] * sat1m[(b.y0 + y) * w4 + b.x0 + x];
        sat1[j] = s * vj;
    }

    // pooled token features at the top-1 peaks (f0_j, f1_j; == the visibility features f0_v, f1_v)
    float f0j[J][32], f1j[J][32];
    for (int j = 0; j < J; ++j) {
        pool_features(pk0.win[j][0], pose0, f0j[j]);
        pool_features(pk1.win[j][0], pose1, f1j[j]);
        for (int k = 0; k < TD; ++k) f1j[j][k] *= vj;
    }

    // ---- T1 visibility decode
    float vis0[J], vis1[J];
    if (c.vis_decode) {
        float x[2 * J][40], hid[2 * J][32], lg[2 * J];
        for (int j = 0; j < J; ++j) {
            for (int v = 0; v < 2; ++v) {
                float* r = x[v * J + j];
                std::memcpy(r, v ? f1j[j] : f0j[j], sizeof(float) * 32);
                r[32] = v ? conf1[j] : conf0[j];
                r[33] = v ? ent1[j] : ent0[j];
                r[34] = v ? sat1[j] : sat0[j];
                r[35] = 1.f;
                const float* p2 = v ? peak2_1m[j] : pk0.peak2[j];
                r[36] = p2[0], r[37] = p2[1], r[38] = p2[2];
                r[39] = float(v);
            }
        }
        lin(m.vis12_0, &x[0][0], 2 * J, 40, &hid[0][0], 32, Act::Gelu, false, w);
        lin(m.vis12_2, &hid[0][0], 2 * J, 32, lg, 1, Act::None, false, w);
        for (int j = 0; j < J; ++j) {
            const float l1 = stereo ? lg[J + j] : -8.f;
            vis0[j] = sigmoid(lg[j]);
            vis1[j] = sigmoid(l1) * vj;
        }
    }

    // ---- mono hypotheses
    float jm0[J][3], jm1[J][3];
    for (int j = 0; j < J; ++j) {
        decode_pt(g, kp0[j][0], kp0[j][1], dd0[j], jm0[j]);
        decode_pt(g, kp1[j][0] + dd1[j] / (DISP_DIV / 2.f), kp1[j][1], dd1[j], jm1[j]);
    }
    float jref[J][3], nbr_dis[J];
    if (c.bone_gate) {
        for (int j = 0; j < J; ++j) {
            for (int q = 0; q < 3; ++q) {
                if (c.vis_decode) {
                    const float v0 = std::max(vis0[j], 1e-3f), v1 = std::max(vis1[j] * vj, 1e-3f);
                    const float vw = (v0 * jm0[j][q] + v1 * jm1[j][q]) / (v0 + v1);
                    const float plain = 0.5f * (jm0[j][q] + jm1[j][q]);
                    const float ref = plain + m.ik_mix * (vw - plain);
                    jref[j][q] = vj > 0.5f ? ref : jm0[j][q];
                } else {
                    jref[j][q] = stereo ? 0.5f * (jm0[j][q] + jm1[j][q]) : jm0[j][q];
                }
            }
            nbr_dis[j] = dist3(jm0[j], jm1[j]) * vj;
        }
    }

    // ---- candidates (epipolar_pairs with return_candidates)
    Cands& cd = w.cand;
    const float half_div = DISP_DIV / 2.f;
    for (int j = 0; j < J; ++j)
        for (int i = 0; i < K; ++i)
            for (int k = 0; k < K; ++k) {
                const int q = i * K + k;
                cd.u0[j][q] = pk0.kp[j][i][0], cd.v0[j][q] = pk0.kp[j][i][1];
                cd.u1[j][q] = pk1.kp[j][k][0], cd.v1[j][q] = pk1.kp[j][k][1];
                cd.disp[j][q] = half_div * (cd.u0[j][q] - cd.u1[j][q]);
                const float prior = 0.5f * (pk0.disp[j][i] + pk1.disp[j][k]);
                cd.v_err[j][q] = std::fabs(cd.v0[j][q] - cd.v1[j][q]);
                cd.d_err[j][q] = std::fabs(cd.disp[j][q] - prior);
                cd.legacy[j][q] = pk0.logp[j][i] + pk1.logp[j][k] - c.lam_v * cd.v_err[j][q] - c.lam_d * cd.d_err[j][q];
                cd.valid[j][q] = pk0.ok[j][i] && pk1.ok[j][k];
            }
    float cand3d[J][KK][3];
    const bool need_c3d = c.cand_rerank || c.chain_decode;
    if (need_c3d)
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < KK; ++q)
                decode_pt(g, cd.u0[j][q], 0.5f * (cd.v0[j][q] + cd.v1[j][q]), cd.disp[j][q], cand3d[j][q]);

    // ---- V11 candidate reranker (v12_decode.cand_rerank_scores)
    float delta[J][KK] = {};
    if (c.cand_rerank) {
        float rel0[J][K], rel1[J][K];
        for (int j = 0; j < J; ++j)
            for (int k = 0; k < K; ++k) {
                float s0 = 0.f, s1v = 0.f;
                const Win& a = pk0.win[j][k];
                for (int i = 0; i < a.h * a.w; ++i) s0 += a.p[i];
                const Win& b = pk1.win[j][k];
                for (int i = 0; i < b.h * b.w; ++i) s1v += b.p[i];
                rel0[j][k] = clampf(s0, 0.f, 1.f);
                rel1[j][k] = clampf(s1v * vj, 0.f, 1.f);
            }
        static constexpr int fgrp[J] = {0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5};
        float feat[J * KK][12];
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < KK; ++q) {
                const int i = q / K, k = q % K;
                float mn = std::numeric_limits<float>::infinity();
                for (int jj = 0; jj < J; ++jj) {
                    const bool same = fgrp[j] == fgrp[jj] || fgrp[jj] == 0;
                    const float dist = same ? 1.f : dist3(cand3d[j][q], jm0[jj]);
                    mn = std::min(mn, dist);
                }
                float* r = feat[j * KK + q];
                r[0] = clampf(cd.legacy[j][q] / 10.f, -5.f, 5.f);
                r[1] = clampf(pk0.logp[j][i] / 10.f, -5.f, 0.f);
                r[2] = clampf(pk1.logp[j][k] / 10.f, -5.f, 0.f);
                r[3] = ent0[j];
                r[4] = ent1[j];
                r[5] = clampf(cd.v_err[j][q], 0.f, 2.f);
                r[6] = clampf(cd.d_err[j][q], 0.f, 5.f);
                r[7] = rel0[j][i];
                r[8] = rel1[j][k];
                r[9] = clampf(mn, 0.f, 0.15f) / 0.05f;
                r[10] = clampf(cd.u0[j][q] - kp0[j][0], -2.f, 2.f);
                r[11] = clampf(cd.v0[j][q] - kp0[j][1], -2.f, 2.f);
            }
        float* hid = w.a.data();
        float sd[J * KK];
        lin(m.cand_rerank_0, &feat[0][0], J * KK, 12, hid, 32, Act::Gelu, false, w);
        lin(m.cand_rerank_2, hid, J * KK, 32, sd, 1, Act::None, false, w);
        for (int i = 0; i < J * KK; ++i) delta[i / KK][i % KK] = sd[i] * vj;
        if (c.bone_gate) {
            // v12_decode.bone_consistency_features on the candidates
            float obs[5];
            static constexpr int mcp[5] = {1, 5, 9, 13, 17};
            for (int f = 0; f < 5; ++f) obs[f] = dist3(jref[mcp[f]], jref[0]) / std::max(m.palm_ref_len[f], 1e-3f);
            const float sc = clampf(lower_median(obs, 5), 0.75f, 1.35f);
            float bf[J * KK][8];
            for (int j = 0; j < J; ++j) {
                const float* par_p = jref[m.par_idx[j]];
                const float* chd_p = jref[m.chd_idx[j]];
                const float lp = std::max(m.par_len[j] * sc, 1e-3f), lc = std::max(m.chd_len[j] * sc, 1e-3f);
                const float hp = m.has_par[j], hc = m.has_chd[j];
                const float d_skip = dist3(chd_p, par_p);
                const float skip = clampf(std::max(d_skip - (lp + lc), 0.f) / (lp + lc), 0.f, 4.f) * (hp * hc);
                const float pdis = clampf(nbr_dis[m.par_idx[j]] / 0.03f, 0.f, 3.f) * hp;
                const float cdis = clampf(nbr_dis[m.chd_idx[j]] / 0.03f, 0.f, 3.f) * hc;
                for (int q = 0; q < KK; ++q) {
                    float* r = bf[j * KK + q];
                    const float pr = clampf((dist3(cand3d[j][q], par_p) - lp) / lp, -2.f, 4.f) * hp;
                    const float cr = clampf((dist3(cand3d[j][q], chd_p) - lc) / lc, -2.f, 4.f) * hc;
                    r[0] = pr, r[1] = std::fabs(pr), r[2] = cr, r[3] = std::fabs(cr), r[4] = skip, r[5] = pdis,
                    r[6] = cdis, r[7] = (std::fabs(pr) > 0.35f && std::fabs(cr) > 0.35f ? 1.f : 0.f) * (hp * hc);
                }
            }
            lin(m.cand_bone_0, &bf[0][0], J * KK, 8, hid, 24, Act::Gelu, false, w);
            lin(m.cand_bone_2, hid, J * KK, 24, sd, 1, Act::None, false, w);
            for (int i = 0; i < J * KK; ++i) delta[i / KK][i % KK] += sd[i] * vj;
        }
    }

    // ---- pair selection (epipolar_pairs with the rerank delta)
    Pair& pr = w.pair;
    for (int j = 0; j < J; ++j) {
        int best = 0;
        for (int q = 0; q < KK; ++q) {
            const float s = cd.legacy[j][q] + (c.cand_rerank ? delta[j][q] : 0.f);
            cd.score[j][q] = cd.valid[j][q] ? s : -1e9f;
            if (cd.score[j][q] > cd.score[j][best]) best = q;
        }
        float t1 = NEG_INF, t2 = NEG_INF;
        for (int q = 0; q < KK; ++q) {
            const float s = cd.score[j][q];
            if (s > t1) t2 = t1, t1 = s;
            else if (s > t2) t2 = s;
        }
        pr.i[j] = best / K, pr.j[j] = best % K;
        pr.margin[j] = clampf(t1 - t2, 0.f, 5.f);
    }
    auto fill_pair = [&](int j) {
        const int i = pr.i[j], k = pr.j[j];
        pr.u0[j] = pk0.kp[j][i][0], pr.v0[j] = pk0.kp[j][i][1];
        pr.u1[j] = pk1.kp[j][k][0], pr.v1[j] = pk1.kp[j][k][1];
        pr.disp[j] = half_div * (pr.u0[j] - pr.u1[j]);
        pr.prior[j] = 0.5f * (pk0.disp[j][i] + pk1.disp[j][k]);
        pr.v_err[j] = std::fabs(pr.v0[j] - pr.v1[j]);
        pr.d_err[j] = std::fabs(pr.disp[j] - pr.prior[j]);
    };
    for (int j = 0; j < J; ++j) fill_pair(j);

    // ---- T7 chain decode (v12_decode.exclusivity_penalty + chain_select + pair_from_index)
    int chain_idx[J];
    if (c.chain_decode) {
        float excl[J][KK] = {};
        for (int v = 0; v < 2; ++v) {
            if (v == 1 && vj == 0.f) break;
            auto lp_at = [&](int jm, const Taps& t) { return tap(w.zmap[v][jm], t) - w.lse[v][jm]; };
            for (int j = 0; j < J; ++j)
                for (int q = 0; q < KK; ++q) {
                    const float u = clampf(v ? cd.u1[j][q] : cd.u0[j][q], -1.2f, 1.2f);
                    const float vv = clampf(v ? cd.v1[j][q] : cd.v0[j][q], -1.2f, 1.2f);
                    const Taps t = bilinear_taps(u, vv, h4, w4, true);
                    const float own = lp_at(j, t);
                    float rival = NEG_INF;
                    if (FINGER_OF[j] >= 0)
                        for (int jm = 1; jm < J; ++jm)
                            if (FINGER_OF[jm] != FINGER_OF[j]) rival = std::max(rival, lp_at(jm, t));
                    if (!std::isfinite(rival)) rival = own;
                    const float pen = std::min(std::max(rival - own - 1.f, 0.f) * 1.f, 10.f);
                    excl[j][q] += v ? pen * vj : pen;
                }
        }
        // chain_select
        float unary[J][KK];
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < KK; ++q) unary[j][q] = cd.valid[j][q] ? cd.score[j][q] - excl[j][q] : -1e9f;
        const float* prof = m.mean_profile.data();
        int outi[J];
        for (int j = 0; j < J; ++j) {
            int b = 0;
            for (int q = 1; q < KK; ++q)
                if (unary[j][q] > unary[j][b]) b = q;
            outi[j] = b;
        }
        const float* wrist = cand3d[0][outi[0]];
        float scores[NF];
        for (int f = 0; f < NF; ++f) {
            int picks[4];
            scores[f] = finger_viterbi(unary, cand3d, wrist, prof, f, picks);
            for (int i = 0; i < 4; ++i) outi[CHAINS[f][i]] = picks[i];
        }
        int order[NF] = {0, 1, 2, 3, 4};
        std::stable_sort(order, order + NF, [&](int a, int b) { return scores[a] < scores[b]; });
        for (int r = 0; r < NF; ++r) {
            const int f = order[r];
            float pen[4][KK] = {};
            bool any = false;
            for (int lvl = 1; lvl <= 3; ++lvl) {
                const int j = CHAINS[f][lvl];
                float dmin[KK];
                for (int q = 0; q < KK; ++q) dmin[q] = std::numeric_limits<float>::infinity();
                for (int gf = 0; gf < NF; ++gf) {
                    if (gf == f) continue;
                    for (int l = lvl - 1; l <= lvl + 1; ++l) {
                        if (l < 0 || l > 3) continue;
                        const int o = CHAINS[gf][l];
                        const float* so = cand3d[o][outi[o]];
                        for (int q = 0; q < KK; ++q) dmin[q] = std::min(dmin[q], dist3(cand3d[j][q], so));
                    }
                }
                bool has_alt = false;
                for (int q = 0; q < KK; ++q) has_alt = has_alt || (cd.valid[j][q] && dmin[q] >= 0.020f);
                for (int q = 0; q < KK; ++q) {
                    pen[lvl][q] = 6.f * std::max(1.f - dmin[q] / 0.020f, 0.f) * (has_alt ? 1.f : 0.f);
                    any = any || pen[lvl][q] > 0.f;
                }
            }
            if (!any) continue;
            float u2[J][KK];
            std::memcpy(u2, unary, sizeof u2);
            for (int lvl = 0; lvl < 4; ++lvl)
                for (int q = 0; q < KK; ++q) u2[CHAINS[f][lvl]][q] -= pen[lvl][q];
            int picks[4];
            finger_viterbi(u2, cand3d, wrist, prof, f, picks);
            for (int i = 0; i < 4; ++i) outi[CHAINS[f][i]] = picks[i];
        }
        // pair_from_index
        for (int j = 0; j < J; ++j) {
            const int q = outi[j];
            chain_idx[j] = q;
            pr.i[j] = q / K, pr.j[j] = q % K;
            fill_pair(j);
            float others = NEG_INF;
            for (int qq = 0; qq < KK; ++qq)
                if (qq != q) others = std::max(others, cd.score[j][qq]);
            pr.margin[j] = clampf(cd.score[j][q] - others, 0.f, 5.f);
        }
    }

    float kp_epi[J][2], v_err[J], d_err[J], margin[J];
    for (int j = 0; j < J; ++j) {
        kp_epi[j][0] = pr.u0[j], kp_epi[j][1] = 0.5f * (pr.v0[j] + pr.v1[j]);
        v_err[j] = pr.v_err[j] * vj, d_err[j] = pr.d_err[j] * vj, margin[j] = pr.margin[j] * vj;
    }
    float gate_in[J][9];
    for (int j = 0; j < J; ++j) {
        float* r = gate_in[j];
        r[0] = conf0[j], r[1] = conf1[j], r[2] = ent0[j], r[3] = ent1[j], r[4] = sat0[j], r[5] = sat1[j];
        r[6] = v_err[j], r[7] = d_err[j], r[8] = margin[j];
    }

    // ---- cand_selected_delta
    float cand_delta[J][68] = {}, cand_ray[J][4] = {};
    if (c.cand_rerank) {
        for (int j = 0; j < J; ++j) {
            float f0s[32], f1s[32];
            pool_features(pk0.win[j][pr.i[j]], pose0, f0s);
            pool_features(pk1.win[j][pr.j[j]], pose1, f1s);
            float* r = cand_delta[j];
            for (int k = 0; k < TD; ++k) r[k] = (f0s[k] - f0j[j][k]) * vj;
            for (int k = 0; k < TD; ++k) r[TD + k] = (f1s[k] * vj - f1j[j][k]) * vj;
            const float ray[4] = {kp_epi[j][0] - kp0[j][0], kp_epi[j][1] - kp0[j][1], pr.u1[j] - kp1[j][0],
                                  0.5f * (pr.v0[j] + pr.v1[j]) - kp1[j][1]};
            for (int q = 0; q < 4; ++q) {
                r[2 * TD + q] = ray[q] * vj;
                cand_ray[j][q] = clampf(10.f * ray[q], -5.f, 5.f) * vj;
            }
        }
    }

    // ---- sparse epipolar refiner (v8_faststereo.SparseJointEpipolarRefiner) -> disp_epi, j_epi
    float disp_epi[J], jepi[J][3];
    for (int j = 0; j < J; ++j) disp_epi[j] = pr.disp[j];
    if (c.sparse_epipolar) {
        const int P = c.sparse_planes, C = c.s_ch;
        const float dx = 2.f / float(w4), dy = 2.f / float(h4);
        const float ox[9] = {-dx, 0, dx, -dx, 0, dx, -dx, 0, dx}, oy[9] = {-dy, -dy, -dy, 0, 0, 0, dy, dy, dy};
        float feat[J][32];
        const float zc_c = std::max(g.zc, MIN_PLANE_DEPTH);
        for (int j = 0; j < J; ++j) {
            float zp[3];
            decode_pt(g, kp_epi[j][0], kp_epi[j][1], disp_epi[j], zp);
            const float u0 = kp_epi[j][0], v0 = kp_epi[j][1];
            static thread_local std::vector<float> p0, p1;
            p0.assign(size_t(C) * 9, 0.f);
            p1.assign(size_t(C) * 9, 0.f);
            for (int o = 0; o < 9; ++o) {
                const Taps t = bilinear_taps(clampf(u0 + ox[o], -1.2f, 1.2f), clampf(v0 + oy[o], -1.2f, 1.2f), h4, w4, false);
                for (int ch = 0; ch < C; ++ch) p0[ch * 9 + o] = tap(s0 + size_t(ch) * hw, t);
            }
            float ss = 0.f;
            for (float v : p0) ss += v * v;
            const float inv0 = 1.f / std::sqrt(ss + 1e-6f);
            float corr[32], plane_disp[32];
            for (int d = 0; d < P; ++d) {
                const float zpl = std::max(zp[2] + m.delta_z[d], MIN_PLANE_DEPTH);
                const float dc_px = g.f * g.base * (1.f / zpl - 1.f / zc_c);
                plane_disp[d] = dc_px / (float(c.size) / DISP_DIV);
                const float u1 = u0 - dc_px / (float(c.size) / 2.f);
                for (int o = 0; o < 9; ++o) {
                    const Taps t =
                        bilinear_taps(clampf(u1 + ox[o], -1.2f, 1.2f), clampf(v0 + oy[o], -1.2f, 1.2f), h4, w4, false);
                    for (int ch = 0; ch < C; ++ch) p1[ch * 9 + o] = tap(s1 + size_t(ch) * hw, t);
                }
                float s11 = 0.f, s01 = 0.f;
                for (int i = 0; i < C * 9; ++i) s11 += p1[i] * p1[i], s01 += p0[i] * p1[i];
                corr[d] = s01 * inv0 / std::sqrt(s11 + 1e-6f) * valid;
            }
            float mx = NEG_INF;
            float pr_[32];
            for (int d = 0; d < P; ++d) pr_[d] = corr[d] * m.sparse_temp, mx = std::max(mx, pr_[d]);
            float sum = 0.f;
            for (int d = 0; d < P; ++d) pr_[d] = std::exp(pr_[d] - mx), sum += pr_[d];
            float ed = 0.f, conf = 0.f;
            for (int d = 0; d < P; ++d) pr_[d] /= sum, ed += pr_[d] * plane_disp[d], conf = std::max(conf, pr_[d]);
            for (int d = 0; d < P; ++d) feat[j][d] = corr[d];
            feat[j][P] = clampf(ed - disp_epi[j], -SPARSE_DISP_CLAMP, SPARSE_DISP_CLAMP);
            feat[j][P + 1] = conf;
        }
        float hid[J][32], o[J];
        lin(m.sparse_0, &feat[0][0], J, 32, &hid[0][0], 32, Act::Gelu, false, w);
        lin(m.sparse_2, &hid[0][0], J, 32, o, 1, Act::None, false, w);
        for (int j = 0; j < J; ++j) disp_epi[j] = disp_epi[j] + SPARSE_DISP_CLAMP * std::tanh(o[j]) * valid;
    }
    for (int j = 0; j < J; ++j) decode_pt(g, kp_epi[j][0], kp_epi[j][1], disp_epi[j], jepi[j]);

    // ---- hypothesis gate
    float hyp[J][3];
    {
        float x[J][73], hid[J][32];
        for (int j = 0; j < J; ++j) {
            std::memcpy(x[j], f0j[j], 32 * sizeof(float));
            std::memcpy(x[j] + 32, f1j[j], 32 * sizeof(float));
            std::memcpy(x[j] + 64, gate_in[j], 9 * sizeof(float));
        }
        lin(m.hyp_gate_0, &x[0][0], J, 73, &hid[0][0], 32, Act::Relu, false, w);
        lin(m.hyp_gate_2, &hid[0][0], J, 32, &hyp[0][0], 3, Act::None, false, w);
    }
    if (c.cand_rerank) {
        float t[J][3];
        lin(m.cand_delta_hyp, &cand_delta[0][0], J, 68, &t[0][0], 3, Act::None, false, w);
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < 3; ++q) hyp[j][q] += t[j][q] * vj;
    }
    if (c.bone_gate) {
        float obs[5];
        static constexpr int mcp[5] = {1, 5, 9, 13, 17};
        for (int f = 0; f < 5; ++f) obs[f] = dist3(jref[mcp[f]], jref[0]) / std::max(m.palm_ref_len[f], 1e-3f);
        const float sc = clampf(lower_median(obs, 5), 0.75f, 1.35f);
        float bf[J * 3][8], hid[J * 3][24], o[J * 3];
        for (int j = 0; j < J; ++j) {
            const float* par_p = jref[m.par_idx[j]];
            const float* chd_p = jref[m.chd_idx[j]];
            const float lp = std::max(m.par_len[j] * sc, 1e-3f), lc = std::max(m.chd_len[j] * sc, 1e-3f);
            const float hp = m.has_par[j], hc = m.has_chd[j];
            const float skip = clampf(std::max(dist3(chd_p, par_p) - (lp + lc), 0.f) / (lp + lc), 0.f, 4.f) * (hp * hc);
            const float pdis = clampf(nbr_dis[m.par_idx[j]] / 0.03f, 0.f, 3.f) * hp;
            const float cdis = clampf(nbr_dis[m.chd_idx[j]] / 0.03f, 0.f, 3.f) * hc;
            const float* hp3[3] = {jepi[j], jm0[j], jm1[j]};
            for (int hy = 0; hy < 3; ++hy) {
                float* r = bf[j * 3 + hy];
                const float prl = clampf((dist3(hp3[hy], par_p) - lp) / lp, -2.f, 4.f) * hp;
                const float crl = clampf((dist3(hp3[hy], chd_p) - lc) / lc, -2.f, 4.f) * hc;
                r[0] = prl, r[1] = std::fabs(prl), r[2] = crl, r[3] = std::fabs(crl), r[4] = skip, r[5] = pdis,
                r[6] = cdis, r[7] = (std::fabs(prl) > 0.35f && std::fabs(crl) > 0.35f ? 1.f : 0.f) * (hp * hc);
            }
        }
        lin(m.hyp_bone_0, &bf[0][0], J * 3, 8, &hid[0][0], 24, Act::Gelu, false, w);
        lin(m.hyp_bone_2, &hid[0][0], J * 3, 24, o, 1, Act::None, false, w);
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < 3; ++q) hyp[j][q] += o[j * 3 + q] * vj;
    }
    if (c.vis_decode) {
        float x[J][3], t[J][3];
        for (int j = 0; j < J; ++j) x[j][0] = vis0[j], x[j][1] = vis1[j], x[j][2] = vis0[j] * vis1[j];
        lin(m.vis_adapt_hyp, &x[0][0], J, 3, &t[0][0], 3, Act::None, false, w);
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < 3; ++q) hyp[j][q] += t[j][q] * vj;
    }
    if (c.vis_decode || c.chain_decode) {
        // v12_decode.hyp_hairpin_penalty
        float pen[J][3] = {};
        const float* hp3[3][J];
        for (int j = 0; j < J; ++j) hp3[0][j] = jepi[j], hp3[1][j] = jm0[j], hp3[2][j] = jm1[j];
        for (int jj : BEND_JOINTS)
            for (int hy = 0; hy < 3; ++hy) {
                float a[3], b[3];
                for (int q = 0; q < 3; ++q) a[q] = hp3[hy][jj][q] - hp3[hy][jj - 1][q], b[q] = hp3[hy][jj + 1][q] - hp3[hy][jj][q];
                const float na = std::max(norm3(a), 1e-12f), nb = std::max(norm3(b), 1e-12f);
                float cs = 0.f;
                for (int q = 0; q < 3; ++q) cs += (a[q] / na) * (b[q] / nb);
                const float p = 8.f * std::max(-0.55f - cs, 0.f);
                pen[jj][hy] += p;
                pen[jj + 1][hy] += 0.5f * p;
            }
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < 3; ++q) hyp[j][q] -= pen[j][q] * vj;
    }
    if (c.chain_decode) {
        // v12_decode.chain_epi_boost
        for (int j = 0; j < J; ++j) {
            const bool moved0 = (std::fabs(pr.u0[j] - kp0[j][0]) + std::fabs(pr.v0[j] - kp0[j][1])) > 0.02f;
            const bool moved1 = (std::fabs(pr.u1[j] - kp1[j][0]) + std::fabs(pr.v1[j] - kp1[j][1])) > 0.02f;
            const bool hit = chain_idx[j] != 0 && (moved0 || moved1) && pr.v_err[j] < 0.06f && vj > 0.5f;
            hyp[j][0] += hit ? 3.f : 0.f;
        }
    }
    float hyp_w[J][3];
    for (int j = 0; j < J; ++j) {
        if (stereo) {
            const float mx = std::max(hyp[j][0], std::max(hyp[j][1], hyp[j][2]));
            float e[3], s = 0.f;
            for (int q = 0; q < 3; ++q) e[q] = std::exp(hyp[j][q] - mx), s += e[q];
            for (int q = 0; q < 3; ++q) hyp_w[j][q] = e[q] / s;
        } else {
            hyp_w[j][0] = 0.f, hyp_w[j][1] = 1.f, hyp_w[j][2] = 0.f;
        }
    }

    // ---- fused HM hand
    float hm3d[J][3], kp_hm[J][2], disp_hm[J], hm_rel[J][3];
    for (int j = 0; j < J; ++j)
        for (int q = 0; q < 3; ++q)
            hm3d[j][q] = hyp_w[j][0] * jepi[j][q] + hyp_w[j][1] * jm0[j][q] + hyp_w[j][2] * jm1[j][q];
    for (int j = 0; j < J; ++j) encode_pt(g, hm3d[j], kp_hm[j], &disp_hm[j]);
    for (int j = 0; j < J; ++j)
        for (int q = 0; q < 3; ++q) hm_rel[j][q] = clampf((hm3d[j][q] - hm3d[ROOT][q]) / PALM_SCALE, -5.f, 5.f);

    // visibility_logit (view 0) and the d2_vis heads
    {
        float hid[64];
        lin(m.vis_head_0, g0, 1, C4, hid, 64, Act::Relu, false, w);
        lin(m.vis_head_2, hid, 1, 64, out.visibility_logit + size_t(n) * J, J, Act::None, false, w);
        if (out.hand_existence_logit) {
            if (c.existence_head) {
                lin(m.exist_0, d2vis.data(), 1, C4, hid, 64, Act::Relu, false, w);
                lin(m.exist_2, hid, 1, 64, out.hand_existence_logit + n, 1, Act::None, false, w);
            } else {
                out.hand_existence_logit[n] = 10.f;
            }
        }
        if (out.correct_side_logit) {
            if (c.handedness_head) {
                lin(m.side_0, d2vis.data(), 1, C4, hid, 64, Act::Relu, false, w);
                lin(m.side_2, hid, 1, 64, out.correct_side_logit + n, 1, Act::None, false, w);
            } else {
                out.correct_side_logit[n] = 10.f;
            }
        }
    }

    // ---- scale + profile
    float scale_in[392];
    std::memcpy(scale_in, d2.data(), sizeof(float) * C4);
    std::memcpy(scale_in + C4, geom_feat, sizeof geom_feat);
    std::memcpy(scale_in + C4 + 10, &kp_hm[0][0], sizeof kp_hm);
    std::memcpy(scale_in + C4 + 10 + 42, disp_hm, sizeof disp_hm);
    std::memcpy(scale_in + C4 + 10 + 63, &hm_rel[0][0], sizeof hm_rel);
    float profile[33];
    {
        float hid[64], sraw, dl[33];
        lin(m.scale_0, scale_in, 1, 392, hid, 64, Act::Relu, false, w);
        lin(m.scale_2, hid, 1, 64, &sraw, 1, Act::None, false, w);
        const float scale = 1.f + 0.25f * std::tanh(sraw);
        lin(m.pdelta_0, scale_in, 1, 392, hid, 64, Act::Relu, false, w);
        lin(m.pdelta_2, hid, 1, 64, dl, 33, Act::None, false, w);
        for (int i = 0; i < 33; ++i) profile[i] = m.mean_profile[i] * scale * (1.f + 0.20f * std::tanh(dl[i]));
    }

    // ---- joint tokens
    float* tok = w.e.data();  // [J][D]
    {
        float tin[J][72], pin[J][10];
        for (int j = 0; j < J; ++j) {
            std::memcpy(tin[j], f0j[j], 32 * sizeof(float));
            std::memcpy(tin[j] + 32, f1j[j], 32 * sizeof(float));
            tin[j][64] = kp_hm[j][0], tin[j][65] = kp_hm[j][1], tin[j][66] = disp_hm[j];
            tin[j][67] = hm_rel[j][0], tin[j][68] = hm_rel[j][1], tin[j][69] = hm_rel[j][2];
            tin[j][70] = conf0[j], tin[j][71] = conf1[j];
            for (int q = 0; q < 3; ++q) pin[j][q] = pk0.peak2[j][q], pin[j][3 + q] = peak2_1m[j][q];
            pin[j][6] = sat0[j], pin[j][7] = sat1[j], pin[j][8] = v_err[j], pin[j][9] = d_err[j];
        }
        lin(m.tok_proj, &tin[0][0], J, 72, tok, D, Act::None, false, w);
        lin(m.peak2_to_tok, &pin[0][0], J, 10, tok, D, Act::None, true, w);
        float gt[96], pt[96], pscaled[33];
        lin(m.geom_tok_proj, geom_feat, 1, 10, gt, D, Act::None, false, w);
        for (int i = 0; i < 33; ++i) pscaled[i] = profile[i] / PALM_SCALE;
        lin(m.prof_tok_proj, pscaled, 1, 33, pt, D, Act::None, false, w);
        for (int j = 0; j < J; ++j)
            for (int k = 0; k < D; ++k) {
                float& t = tok[j * D + k];
                t = t + m.joint_id_embed[j * D + k];
                t = t + gt[k];
                t = t + pt[k];
            }
        if (c.cand_rerank && vj != 0.f) {
            float* t2 = w.c.data();
            lin(m.cand_delta_tok, &cand_delta[0][0], J, 68, t2, D, Act::None, false, w);
            for (int i = 0; i < J * D; ++i) tok[i] += t2[i] * vj;
        }
        if (c.vis_decode) {
            float x[J][2];
            for (int j = 0; j < J; ++j) x[j][0] = vis0[j], x[j][1] = vis1[j];
            lin(m.vis_adapt_tok, &x[0][0], J, 2, tok, D, Act::None, true, w);
        }
        for (int l = 0; l < c.num_layers; ++l) block(m.layers[l], tok, w);
        layer_norm(tok, tok, J, m.norm_g.data(), m.norm_b.data());
    }

    auto angle_from = [&](const Linear& head, const float* t, float* ang) {
        float* x = w.g.data();
        for (int b = 0; b < NB; ++b) {
            std::memcpy(x + size_t(b) * 2 * D, t + size_t(bone_a(b)) * D, sizeof(float) * D);
            std::memcpy(x + size_t(b) * 2 * D + D, t + size_t(bone_b(b)) * D, sizeof(float) * D);
        }
        lin(head, x, NB, 2 * D, ang, 2, Act::None, false, w);
    };
    float angles0[NB * 2];
    angle_from(m.angle_head, tok, angles0);

    float angles_hm[NB * 2];
    const bool have_ahm = c.ikhm_seed || c.kin_fuse;
    if (have_ahm) {
        inverse_kinematics_safe(hm3d, profile, angles_hm);
        if (c.bounded_angles) bound_angles(angles_hm);
    }
    if (c.ikhm_seed) {
        float spread[J];
        for (int j = 0; j < J; ++j)
            spread[j] = std::max(std::max(dist3(jepi[j], jm0[j]), dist3(jepi[j], jm1[j]) * vj), dist3(jm0[j], jm1[j]) * vj);
        float x[NF][104], hid[NF][32], beta[NF];
        for (int f = 0; f < NF; ++f) {
            float* r = x[f];
            for (int k = 0; k < D; ++k) {
                float s = 0.f;
                for (int i = 0; i < 4; ++i) s += tok[CHAINS[f][i] * D + k];
                r[k] = s / 4.f;
            }
            float* sf = r + D;
            for (int i = 0; i < 3; ++i) {
                const float dd = dist3(hm3d[CHAINS[f][i + 1]], hm3d[CHAINS[f][i]]);
                const float ln = std::max(profile[18 + 3 * f + i], 1e-3f);
                sf[i] = nan_to_num(clampf(std::fabs((dd - ln) / ln), 0.f, 3.f));
            }
            float sp = NEG_INF, c0 = 0.f, c1 = 0.f, v0 = 0.f, v1 = 0.f;
            for (int i = 0; i < 4; ++i) {
                const int jj = CHAINS[f][i];
                sp = std::max(sp, spread[jj]);
                c0 += conf0[jj], c1 += conf1[jj];
                v0 += c.vis_decode ? vis0[jj] : 1.f;
                v1 += c.vis_decode ? vis1[jj] : 1.f;
            }
            sf[3] = nan_to_num(clampf(sp / 0.03f, 0.f, 4.f));
            sf[4] = nan_to_num(c0 / 4.f), sf[5] = nan_to_num(c1 / 4.f);
            sf[6] = nan_to_num(v0 / 4.f), sf[7] = nan_to_num(v1 / 4.f);
        }
        lin(m.seed_0, &x[0][0], NF, 104, &hid[0][0], 32, Act::Gelu, false, w);
        lin(m.seed_2, &hid[0][0], NF, 32, beta, 1, Act::None, false, w);
        for (int b = 0; b < NB; ++b) {
            const float bt = clampf(beta[b / 3], 0.f, 1.f);
            for (int q = 0; q < 2; ++q)
                angles0[2 * b + q] = angles0[2 * b + q] + bt * wrap_angle(angles_hm[2 * b + q] - angles0[2 * b + q]);
        }
    }
    if (c.bounded_angles) bound_angles(angles0);

    // ---- palm
    float tok_palm[6][96];
    for (int k = 0; k < 6; ++k) std::memcpy(tok_palm[k], tok + PALM_IDX[k] * D, sizeof(float) * D);
    float wl[6], w_palm[6];
    lin(m.palm_weight_head, &tok_palm[0][0], 6, D, wl, 1, Act::None, false, w);
    auto softmax6 = [](const float* l, float* o) {
        float mx = l[0];
        for (int i = 1; i < 6; ++i) mx = std::max(mx, l[i]);
        float s = 0.f;
        for (int i = 0; i < 6; ++i) o[i] = std::exp(l[i] - mx), s += o[i];
        for (int i = 0; i < 6; ++i) o[i] /= s;
    };
    softmax6(wl, w_palm);

    float palm_abs[6][3];
    {
        float anchor[3];
        for (int q = 0; q < 3; ++q) {
            float v[6];
            for (int k = 0; k < 6; ++k) v[k] = hm3d[PALM_IDX[k]][q];
            anchor[q] = lower_median(v, 6);
        }
        const float g_hm = sigmoid(m.palm_hm_gate);
        float res[6][3];
        lin(m.palm_res_head, &tok_palm[0][0], 6, D, &res[0][0], 3, Act::None, false, w);
        for (int k = 0; k < 6; ++k)
            for (int q = 0; q < 3; ++q) {
                const float off = clampf(hm3d[PALM_IDX[k]][q] - anchor[q], -0.20f, 0.20f);
                palm_abs[k][q] = anchor[q] + (1.f - g_hm) * (m.init_palm[3 * k + q] * PALM_SCALE) + g_hm * off +
                                 0.15f * std::tanh(res[k][q]);
            }
    }
    float joints0[J][3];
    pose_hand(profile, angles0, palm_abs, w_palm, joints0);

    // ---- v12 IK targets / view weights (T3/T4)
    const bool use_targets = c.refine_peakvec || c.ik_selected;
    float kpt0[J][2], kpt1[J][2], wt0[J], wt1[J];
    if (use_targets) {
        for (int j = 0; j < J; ++j) {
            float dsp;
            encode_pt(g, hm3d[j], kpt0[j], &dsp);
            kpt1[j][0] = kpt0[j][0] - dsp / (DISP_DIV / 2.f), kpt1[j][1] = kpt0[j][1];
            float a = conf0[j] * clampf(hyp_w[j][0] + hyp_w[j][1], 0.f, 1.f);
            float b = conf1[j] * clampf(hyp_w[j][0] + hyp_w[j][2], 0.f, 1.f) * vj;
            if (c.vis_decode) {
                const float mx = m.ik_mix;
                a = a * (1.f - mx + mx * vis0[j]);
                b = b * (1.f - mx + mx * vis1[j]);
            }
            wt0[j] = a, wt1[j] = b;
        }
    }

    // ---- refine blocks
    float angles[NB * 2];
    std::memcpy(angles, angles0, sizeof angles);
    float wlog[6], wpf[6];
    std::memcpy(wlog, wl, sizeof wl);
    std::memcpy(wpf, w_palm, sizeof wpf);
    float* tok_cur = w.f.data();
    std::memcpy(tok_cur, tok, sizeof(float) * J * D);
    float joints_cur[J][3];
    std::memcpy(joints_cur, joints0, sizeof joints_cur);
    const float dxr = 2.f / float(w4);
    const int rhalf = c.refine_window / 2;
    const int noff = 2 * rhalf + 1;
    for (int kb = 0; kb < c.refine_blocks; ++kb) {
        const RefineBlock& RB = m.refine[kb];
        float kp0p[J][2], kp1p[J][2], dp[J];
        for (int j = 0; j < J; ++j) {
            encode_pt(g, joints_cur[j], kp0p[j], &dp[j]);
            kp1p[j][0] = kp0p[j][0] - dp[j] / (DISP_DIV / 2.f), kp1p[j][1] = kp0p[j][1];
        }
        const int C = c.s_ch;
        const int in_dim = D + C + noff * C + noff;
        float* x = w.a.data();  // [J][in_dim]
        for (int j = 0; j < J; ++j) {
            float* r = x + size_t(j) * in_dim;
            std::memcpy(r, tok_cur + j * D, sizeof(float) * D);
            float* s0j = r + D;
            const Taps t0 = bilinear_taps(clampf(kp0p[j][0], -1.2f, 1.2f), clampf(kp0p[j][1], -1.2f, 1.2f), h4, w4, false);
            float n0 = 0.f;
            for (int ch = 0; ch < C; ++ch) s0j[ch] = tap(s0 + size_t(ch) * hw, t0), n0 += s0j[ch] * s0j[ch];
            n0 = std::sqrt(n0 + 1e-6f);
            for (int o = 0; o < noff; ++o) {
                float* s1o = r + D + C + o * C;
                const float off = float(o - rhalf) * dxr;
                const Taps t1 = bilinear_taps(clampf(kp1p[j][0] + off, -1.2f, 1.2f), clampf(kp1p[j][1], -1.2f, 1.2f),
                                              h4, w4, false);
                float n1 = 0.f;
                for (int ch = 0; ch < C; ++ch) s1o[ch] = tap(s1 + size_t(ch) * hw, t1) * valid, n1 += s1o[ch] * s1o[ch];
                n1 = std::sqrt(n1 + 1e-6f);
                float mt = 0.f;
                for (int ch = 0; ch < C; ++ch) mt += (s0j[ch] / n0) * (s1o[ch] / n1);
                r[D + C + noff * C + o] = mt / float(C);
            }
        }
        if (in_dim != RB.proj.in) throw std::runtime_error("v12 heads: refine_proj width");
        float* ref_in = w.b.data();
        std::memcpy(ref_in, tok_cur, sizeof(float) * J * D);
        lin(RB.proj, x, J, in_dim, ref_in, D, Act::Gelu, true, w);
        if (c.refine_peakvec) {
            // v12_decode.peakvec_features
            float pv[J][22];
            const float dxh = 2.f / float(w4), dyh = 2.f / float(h4);
            const float lhw = float(std::log(double(h4 * w4)));
            for (int j = 0; j < J; ++j) {
                for (int v = 0; v < 2; ++v) {
                    const float* kpp = v ? kp1p[j] : kp0p[j];
                    const float* tg = v ? kpt1[j] : kpt0[j];
                    const float wv = v ? wt1[j] : wt0[j];
                    float* r = pv[j] + 11 * v;
                    for (int q = 0; q < 2; ++q) {
                        float rr = clampf(10.f * (tg[q] - kpp[q]) * wv, -5.f, 5.f);
                        if (v) rr *= vj;
                        r[q] = rr;
                    }
                    const float* zm = w.zmap[v][j];
                    const float lse = w.lse[v][j];
                    int o = 0;
                    for (int oyi = -1; oyi <= 1; ++oyi)
                        for (int oxi = -1; oxi <= 1; ++oxi, ++o) {
                            const float gx = clampf(kpp[0] + float(oxi) * dxh, -1.2f, 1.2f);
                            const float gy = clampf(kpp[1] + float(oyi) * dyh, -1.2f, 1.2f);
                            float s = clampf((tap(zm, bilinear_taps(gx, gy, h4, w4, true)) - lse + lhw) / 5.f, -2.f, 2.f);
                            if (v) s *= vj;
                            r[2 + o] = s;
                        }
                }
            }
            lin(RB.peakvec, &pv[0][0], J, 22, ref_in, D, Act::None, true, w);
        }
        block(RB.attn, ref_in, w);  // ref_in becomes tok_ref
        if (c.norm_refine) layer_norm(ref_in, ref_in, J, nullptr, nullptr);
        float raw[NB * 2];
        angle_from(RB.angle_head, ref_in, raw);
        const float step = c.norm_refine ? (kb == 0 ? 0.4f : 0.2f) : c.refine_angle_scale;
        for (int i = 0; i < NB * 2; ++i) angles[i] = angles[i] + step * std::tanh(raw[i]);
        if (c.bounded_angles) bound_angles(angles);
        float tp[6][96], ph3[6][3], wh[6];
        for (int k = 0; k < 6; ++k) std::memcpy(tp[k], ref_in + PALM_IDX[k] * D, sizeof(float) * D);
        lin(RB.palm_head, &tp[0][0], 6, D, &ph3[0][0], 3, Act::None, false, w);
        lin(RB.w_head, &tp[0][0], 6, D, wh, 1, Act::None, false, w);
        for (int k = 0; k < 6; ++k) {
            for (int q = 0; q < 3; ++q) palm_abs[k][q] = palm_abs[k][q] + 0.03f * std::tanh(ph3[k][q]);
            wlog[k] = wlog[k] + wh[k];
        }
        softmax6(wlog, wpf);
        std::memcpy(tok_cur, ref_in, sizeof(float) * J * D);
        float jk[J][3];
        pose_hand(profile, angles, palm_abs, wpf, jk);
        if (c.refine_blocks > 1) std::memcpy(joints_cur, jk, sizeof jk);
    }
    float joints_fk[J][3];
    pose_hand(profile, angles, palm_abs, wpf, joints_fk);

    // ---- ray-IK (_ray_ik_v12 / _ray_ik_v2)
    {
        float ik_w[J];
        for (int j = 0; j < J; ++j) {
            const float* ref = c.norm_refine ? joints0[j] : joints_fk[j];
            const float cp = clampf(dist3(hm3d[j], ref) / PALM_SCALE, 0.f, 10.f);
            ik_w[j] = 1.f / (1.f + cp * cp);
        }
        const float(*tk0)[2];
        const float(*tk1)[2];
        float w0[J], w1[J];
        float scale_ik;
        if (c.ik_selected) {
            tk0 = kpt0, tk1 = kpt1;
            std::memcpy(w0, wt0, sizeof w0), std::memcpy(w1, wt1, sizeof w1);
            scale_ik = c.norm_refine ? 0.5f : c.refine_angle_scale;
        } else {
            tk0 = kp0, tk1 = kp1;
            for (int j = 0; j < J; ++j) {
                const float r0 = clampf(hyp_w[j][0] + hyp_w[j][1], 0.f, 1.f), r1 = clampf(hyp_w[j][0] + hyp_w[j][2], 0.f, 1.f);
                w0[j] = conf0[j] * r0 * ik_w[j];
                w1[j] = conf1[j] * r1 * vj * ik_w[j];
                if (c.vis_decode) {
                    const float mx = m.ik_mix;
                    w0[j] = w0[j] * (1.f - mx + mx * vis0[j]);
                    w1[j] = w1[j] * (1.f - mx + mx * vis1[j]);
                }
            }
            const bool new_ik = c.cand_rerank || c.norm_refine || c.ik_selected;
            scale_ik = new_ik && c.norm_refine ? 0.2f : c.refine_angle_scale;
        }
        float feat[J][103];
        for (int j = 0; j < J; ++j) {
            float kf[2], dsp;
            encode_pt(g, joints_fk[j], kf, &dsp);
            const float kf1[2] = {kf[0] - dsp / (DISP_DIV / 2.f), kf[1]};
            float* r = feat[j];
            std::memcpy(r, tok_cur + j * D, sizeof(float) * D);
            for (int q = 0; q < 2; ++q) {
                r[D + q] = 10.f * clampf((tk0[j][q] - kf[q]) * w0[j], -0.5f, 0.5f);
                r[D + 2 + q] = 10.f * clampf((tk1[j][q] - kf1[q]) * w1[j], -0.5f, 0.5f);
            }
            r[D + 4] = w0[j], r[D + 5] = w1[j], r[D + 6] = ik_w[j];
        }
        float* ik_in = w.b.data();
        std::memcpy(ik_in, tok_cur, sizeof(float) * J * D);
        lin(m.ray_ik_proj, &feat[0][0], J, 103, ik_in, D, Act::Gelu, true, w);
        if (c.cand_rerank) lin(m.cand_delta_ik, &cand_ray[0][0], J, 4, ik_in, D, Act::None, true, w);
        block(m.ray_ik_attn, ik_in, w);
        if (c.norm_refine) layer_norm(ik_in, ik_in, J, nullptr, nullptr);
        float raw[NB * 2];
        angle_from(m.ray_ik_angle_head, ik_in, raw);
        for (int i = 0; i < NB * 2; ++i) angles[i] = angles[i] + scale_ik * std::tanh(raw[i]);
    }
    if (c.bounded_angles) bound_angles(angles);
    pose_hand(profile, angles, palm_abs, wpf, joints_fk);

    // ---- hm/FK gate (_fuse_hm) and the kinematic fuse
    float joints_abs[J][3], alpha[J];
    {
        float rel_feat[J][14];
        for (int j = 0; j < J; ++j) {
            std::memcpy(rel_feat[j], gate_in[j], 9 * sizeof(float));
            rel_feat[j][9] = hyp_w[j][0], rel_feat[j][10] = hyp_w[j][1], rel_feat[j][11] = hyp_w[j][2];
            rel_feat[j][12] = clampf(dist3(hm3d[j], joints_fk[j]) / PALM_SCALE, 0.f, DISP_ABS_CLAMP);
            rel_feat[j][13] = std::min(std::fabs(disp_epi[j]), DISP_ABS_CLAMP);
        }
        float* tg = w.a.data();
        std::memcpy(tg, tok_cur, sizeof(float) * J * D);
        if (c.cand_rerank) {
            float* t2 = w.c.data();
            lin(m.cand_delta_gate, &cand_delta[0][0], J, 68, t2, D, Act::None, false, w);
            for (int i = 0; i < J * D; ++i) tg[i] = tg[i] + t2[i] * vj;
        }
        float gl[J], rl[J];
        lin(m.hm_skel_gate, tg, J, D, gl, 1, Act::None, false, w);
        if (c.vis_decode) {
            float x[J][2], ge[J];
            for (int j = 0; j < J; ++j) x[j][0] = vis0[j], x[j][1] = vis1[j];
            lin(m.vis_adapt_gate, &x[0][0], J, 2, ge, 1, Act::None, false, w);
            for (int j = 0; j < J; ++j) gl[j] = gl[j] + ge[j] * vj;
        }
        lin(m.hm_rel_gate, &rel_feat[0][0], J, 14, rl, 1, Act::None, false, w);
        for (int j = 0; j < J; ++j) {
            float a = sigmoid(gl[j]);
            if (c.hm_gate_floor > 0.f) {
                const float floor = c.hm_gate_floor * sigmoid(rl[j]);
                a = floor + (1.f - floor) * a;
            }
            alpha[j] = a * valid;
            for (int q = 0; q < 3; ++q)
                joints_abs[j][q] = joints_fk[j][q] + alpha[j] * clampf(hm3d[j][q] - joints_fk[j][q], -HM_CLAMP, HM_CLAMP);
        }
    }
    if (c.kin_fuse) {
        // v12_decode.kinematic_fuse
        float ang[NB * 2];
        for (int b = 0; b < NB; ++b) {
            const float a = alpha[bone_b(b)];
            for (int q = 0; q < 2; ++q) ang[2 * b + q] = angles[2 * b + q] + a * wrap_angle(angles_hm[2 * b + q] - angles[2 * b + q]);
        }
        float target[6][3];
        for (int k = 0; k < 6; ++k) {
            const int p = PALM_IDX[k];
            for (int q = 0; q < 3; ++q)
                target[k][q] = joints_fk[p][q] + alpha[p] * clampf(hm3d[p][q] - joints_fk[p][q], -HM_CLAMP, HM_CLAMP);
        }
        pose_hand(profile, ang, target, wpf, joints_abs);
    }

    // ---- outputs
    for (int j = 0; j < J; ++j) {
        float kp[2], dsp;
        encode_pt(g, joints_abs[j], kp, &dsp);
        out.keypoints[(size_t(n) * J + j) * 2] = kp[0];
        out.keypoints[(size_t(n) * J + j) * 2 + 1] = kp[1];
        out.disparity[size_t(n) * J + j] = dsp;
        if (out.keypoints_hm) {
            out.keypoints_hm[(size_t(n) * J + j) * 2] = kp_hm[j][0];
            out.keypoints_hm[(size_t(n) * J + j) * 2 + 1] = kp_hm[j][1];
        }
        if (out.disparity_hm) out.disparity_hm[size_t(n) * J + j] = disp_hm[j];
    }
    if (out.joint_tokens) {
        std::memcpy(out.joint_tokens + size_t(n) * J * D, tok_cur, sizeof(float) * J * D);
    }
    if (out.profile) {
        std::memcpy(out.profile + size_t(n) * 33, profile, sizeof(float) * 33);
    }
    if (out.vis_max || out.rel_feats) {
        // vis0/vis1 match T1 visibility_logit / visibility_logit_1 when vis_decode is active;
        // otherwise fall back to sigmoid(out.visibility_logit).
        const float sv_f = stereo ? 1.f : 0.f;
        for (int j = 0; j < J; ++j) {
            const float v0 = c.vis_decode ? vis0[j] : sigmoid(out.visibility_logit[size_t(n) * J + j]);
            const float v1 = c.vis_decode ? vis1[j] : (v0 * sv_f);
            if (out.vis_max) out.vis_max[size_t(n) * J + j] = stereo ? std::max(v0, v1) : v0;
            if (out.rel_feats) {
                float* rf = out.rel_feats + (size_t(n) * J + j) * 8;
                rf[0] = v0;
                rf[1] = v1;
                rf[2] = conf0[j];
                rf[3] = conf1[j];
                rf[4] = clampf(sat0[j], 0.f, 1.f);
                rf[5] = clampf(sat1[j], 0.f, 1.f);
                rf[6] = 0.5f;
                rf[7] = 0.5f + 0.5f * sv_f;
            }
        }
    }
    if (out.cand_3d && need_c3d) {
        std::memcpy(out.cand_3d + size_t(n) * J * KK * 3, &cand3d[0][0][0], sizeof(float) * J * KK * 3);
    }
    if (out.cand_probs) {
        for (int j = 0; j < J; ++j) {
            float mx = NEG_INF;
            for (int q = 0; q < KK; ++q) mx = std::max(mx, cd.score[j][q]);
            float sum = 0.f;
            float* dst = out.cand_probs + (size_t(n) * J + j) * KK;
            for (int q = 0; q < KK; ++q) {
                const float e = cd.valid[j][q] ? std::exp(cd.score[j][q] - mx) : 0.f;
                dst[q] = e;
                sum += e;
            }
            const float inv = sum > 1e-12f ? (1.f / sum) : 0.f;
            for (int q = 0; q < KK; ++q) dst[q] *= inv;
        }
    }
    if (out.cand_valid) {
        uint8_t* dst = out.cand_valid + size_t(n) * J * KK;
        for (int j = 0; j < J; ++j)
            for (int q = 0; q < KK; ++q) dst[j * KK + q] = cd.valid[j][q] ? 1 : 0;
    }
}

// ------------------------------------------------------------------------------------------ threading

void V12Heads::Impl::run_slice(int t, int nthreads) {
    for (int n = t; n < job_n; n += nthreads) hand(work[size_t(t)], n, *job_in, *job_out);
}

V12Heads::V12Heads(const std::string& weights, int threads, Gemm gemm) : impl_(std::make_unique<Impl>()) {
    WeightFile wf(weights);
    impl_->m.load(wf, gemm == Gemm::F16 ? v12::Precision::F16 : v12::Precision::F32);
    threads = std::max(1, threads);
    impl_->work.resize(size_t(threads));
    for (auto& w : impl_->work) w.alloc(impl_->m.cfg);
    Impl* im = impl_.get();
    for (int t = 1; t < threads; ++t) {
        im->threads.emplace_back([im, t, threads]() {
            uint64_t seen = 0;
            for (;;) {
                // Spin briefly (a frame's two hands arrive back to back), then sleep.
                int spins = 0;
                while (im->generation.load(std::memory_order_acquire) == seen && spins < 20000) {
                    ++spins;
#if defined(__aarch64__)
                    asm volatile("yield");
#endif
                }
                if (im->generation.load(std::memory_order_acquire) == seen) {
                    std::unique_lock<std::mutex> lk(im->mu);
                    im->cv.wait(lk, [&] { return im->stop || im->generation.load() != seen; });
                }
                if (im->stop) return;
                seen = im->generation.load(std::memory_order_acquire);
                im->run_slice(t, threads);
                im->pending.fetch_sub(1, std::memory_order_acq_rel);
            }
        });
    }
}

V12Heads::~V12Heads() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
        impl_->generation.fetch_add(1);
    }
    impl_->cv.notify_all();
    for (auto& t : impl_->threads) t.join();
}

const V12HeadsConfig& V12Heads::config() const { return impl_->m.cfg; }

void V12Heads::run(int n, const V12HeadsInputs& in, const V12HeadsOutputs& out) {
    Impl& im = *impl_;
    const int nthreads = int(im.work.size());
    im.job_n = n;
    im.job_in = &in;
    im.job_out = &out;
    if (nthreads == 1 || n <= 1) {
        for (int i = 0; i < n; ++i) im.hand(im.work[0], i, in, out);
        return;
    }
    im.pending.store(nthreads - 1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(im.mu);
        im.generation.fetch_add(1, std::memory_order_acq_rel);
    }
    im.cv.notify_all();
    im.run_slice(0, nthreads);
    while (im.pending.load(std::memory_order_acquire) != 0) {
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
}

}  // namespace nirhands
