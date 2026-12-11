// Native C++17 Causal Pillar 2 (CausalRingBufferAngleHead) & Soft 1-Euro angle filter.
#include "nirhands/v12_temporal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace nirhands {
namespace {

constexpr int kJ = kJoints;       // 21
constexpr int kB = 15;            // sk.BONES count
constexpr float kPalmScaleM = 0.1f;
constexpr int kPalmIdx[6] = {0, 1, 5, 9, 13, 17};
constexpr int kBoneA[kB] = {1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19};
constexpr int kBoneB[kB] = {2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20};
constexpr int kPipDipBones[8] = {4, 5, 7, 8, 10, 11, 13, 14};

inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }
inline float geluf(float x) {
    // Exact PyTorch nn.GELU(): 0.5 * x * (1 + erf(x / sqrt(2)))
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    return 0.5f * x * (1.f + std::erff(x * kInvSqrt2));
}

Joints mirror_x(const Joints& j, bool is_right) {
    Joints out = j;
    if (is_right) {
        for (auto& p : out) p[0] = -p[0];
    }
    return out;
}

// Rodrigues exponential map omega -> SO(3) (matching v11_temporal.so3_exp)
Mat3 so3_exp(const Vec3& w) {
    const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double th = std::sqrt(std::max(th2, 1e-12));
    const bool small = th < 1e-4;
    const double a = small ? (1.0 - th2 / 6.0) : (std::sin(th) / th);
    const double b = small ? (0.5 - th2 / 24.0) : ((1.0 - std::cos(th)) / std::max(th2, 1e-12));
    const double wx = w[0], wy = w[1], wz = w[2];
    const Mat3 K{{0, -wz, wy, wz, 0, -wx, -wy, wx, 0}};
    const Mat3 K2 = K * K;
    Mat3 R{};
    for (int i = 0; i < 9; ++i) R.m[i] += a * K.m[i] + b * K2.m[i];
    return R;
}

// Inverse Rodrigues map R -> axis-angle omega (matching v11_temporal.so3_log)
Vec3 so3_log(const Mat3& R) {
    const double tr = R.m[0] + R.m[4] + R.m[8];
    const double cos_t = std::clamp((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6);
    const double th = std::acos(cos_t);
    const Vec3 vee{0.5 * (R.m[7] - R.m[5]), 0.5 * (R.m[2] - R.m[6]), 0.5 * (R.m[3] - R.m[1])};
    const double s = (th < 1e-4) ? 1.0 : (th / std::max(std::sin(th), 1e-6));
    return s * vee;
}

// Project arbitrary 3x3 matrix M onto closest proper SO(3) rotation using Horn's quaternion method
// (identical to SVD U diag(1,1,det(UV^T)) V^T).
Mat3 project_so3(const Mat3& M) {
    // M = sum_k e_k * m_k^T => H = sum_k e_k * m_k^T = M^T in fit_palm convention where target = R * src
    // We want R maximizing trace(R^T M) = sum_k (R e_k) . (M e_k) = sum_i col_i(R) . col_i(M).
    // Horn's N matrix uses H_{ab} = sum_k src_k[a] * tgt_k[b] = sum_k (e_k)[a] * (M e_k)[b] = M_{b,a} = (M^T)_{a,b}.
    const double xx = M.m[0], xy = M.m[3], xz = M.m[6];
    const double yx = M.m[1], yy = M.m[4], yz = M.m[7];
    const double zx = M.m[2], zy = M.m[5], zz = M.m[8];
    std::array<std::array<double, 4>, 4> a{{
        {{xx + yy + zz, yz - zy, zx - xz, xy - yx}},
        {{yz - zy, xx - yy - zz, xy + yx, zx + xz}},
        {{zx - xz, xy + yx, -xx + yy - zz, yz + zy}},
        {{xy - yx, zx + xz, yz + zy, -xx - yy + zz}},
    }};
    std::array<std::array<double, 4>, 4> v{};
    for (int i = 0; i < 4; ++i) v[i][i] = 1.0;
    for (int it = 0; it < 64; ++it) {
        int p = 0, q = 1;
        double mx = std::fabs(a[0][1]);
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                if (std::fabs(a[i][j]) > mx) { mx = std::fabs(a[i][j]); p = i; q = j; }
        if (mx < 1e-18) break;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta < 0 ? -1.0 : 1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 4; ++k) if (k != p && k != q) {
            const double akp = a[k][p], akq = a[k][q];
            a[k][p] = a[p][k] = c * akp - s * akq;
            a[k][q] = a[q][k] = s * akp + c * akq;
        }
        const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = a[q][p] = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i) if (a[i][i] > a[best][best]) best = i;
    double q[4] = {v[0][best], v[1][best], v[2][best], v[3][best]};
    const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(qn > 1e-12) || !std::isfinite(qn)) return Mat3{};
    for (double& x : q) x /= qn;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
             2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
             2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
}

struct Tensor {
    std::vector<int> dims;
    std::vector<float> data;
};

struct Linear {
    int out_f = 0, in_f = 0;
    std::vector<float> w;  // [out_f, in_f]
    std::vector<float> b;  // [out_f]
};

struct LayerNorm {
    int d = 0;
    std::vector<float> g;
    std::vector<float> b;
};

void apply_ln(const LayerNorm& ln, const float* x, float* y, int rows) {
    const int d = ln.d;
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * d;
        float* yr = y + size_t(r) * d;
        double mean = 0.0;
        for (int i = 0; i < d; ++i) mean += double(xr[i]);
        mean /= double(d);
        double var = 0.0;
        for (int i = 0; i < d; ++i) {
            const double df = double(xr[i]) - mean;
            var += df * df;
        }
        const float inv = float(1.0 / std::sqrt(var / double(d) + 1e-5));
        const float mf = float(mean);
        for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mf) * inv * ln.g[i] + ln.b[i];
    }
}

void apply_linear(const Linear& l, const float* x, float* y, int rows) {
    const int M = rows, K = l.in_f, N = l.out_f;
    for (int r = 0; r < M; ++r) {
        const float* xr = x + size_t(r) * K;
        float* yr = y + size_t(r) * N;
        for (int o = 0; o < N; ++o) {
            const float* wo = l.w.data() + size_t(o) * K;
            float s = l.b[o];
            for (int k = 0; k < K; ++k) s += xr[k] * wo[k];
            yr[o] = s;
        }
    }
}

struct TimeBias {
    Linear l0;  // 3 -> 32
    Linear l2;  // 32 -> nhead
    void eval(float t_q, const float* t_k, int n_k, float* out_nh_x_k) const {
        const int nh = l2.out_f;
        const int hid = l0.out_f;
        std::vector<float> h(hid);
        for (int k = 0; k < n_k; ++k) {
            const float dt = t_k[k] - t_q;
            const float adt = std::fabs(dt);
            const float mag = std::log1p(adt / 0.05f);
            const float sgn = (dt > 0.f ? 1.f : (dt < 0.f ? -1.f : 0.f)) * mag;
            const float near = std::exp(-adt / 0.25f);
            const float f[3] = {sgn, mag, near};
            apply_linear(l0, f, h.data(), 1);
            for (int i = 0; i < hid; ++i) h[i] = siluf(h[i]);
            float o[16];
            apply_linear(l2, h.data(), o, 1);
            for (int hh = 0; hh < nh; ++hh) out_nh_x_k[hh * n_k + k] = o[hh];
        }
    }
};

struct CrossBlock {
    LayerNorm norm_q, norm_kv, norm2;
    Linear q_proj, kv_proj, out_proj;
    TimeBias time_bias;
    Linear ffn0, ffn2;

    void project_kv_slot(const float* slot_feats, int d, float* out_kv) const {
        std::vector<float> mn(size_t(kJ) * d);
        apply_ln(norm_kv, slot_feats, mn.data(), kJ);
        apply_linear(kv_proj, mn.data(), out_kv, kJ);
    }

    void forward(const float* q_cur, const float* kv_cached, int n_slots, int d, int nhead,
                 float t_cur, const float* t_mem, const uint8_t* mem_valid, bool has_mem,
                 float* out_q, float* out_w_avg) const {
        if (!has_mem) {
            std::memcpy(out_q, q_cur, sizeof(float) * kJ * d);
            if (out_w_avg) std::fill(out_w_avg, out_w_avg + kJ * n_slots, 0.f);
            return;
        }
        const int hd = d / nhead;
        const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));
        std::vector<float> qn(kJ * d), q(kJ * d);
        apply_ln(norm_q, q_cur, qn.data(), kJ);
        apply_linear(q_proj, qn.data(), q.data(), kJ);

        const float* kv = kv_cached;

        // time_bias: [nhead, n_slots]
        std::vector<float> bias(size_t(nhead) * n_slots);
        time_bias.eval(t_cur, t_mem, n_slots, bias.data());
        for (int hh = 0; hh < nhead; ++hh)
            for (int s = 0; s < n_slots; ++s)
                if (!mem_valid[s]) bias[hh * n_slots + s] = -1e4f;

        std::vector<float> att(kJ * d, 0.f);
        if (out_w_avg) std::fill(out_w_avg, out_w_avg + kJ * n_slots, 0.f);
        std::vector<float> logits(n_slots), w(n_slots);

        for (int j = 0; j < kJ; ++j) {
            for (int hh = 0; hh < nhead; ++hh) {
                const float* qh = q.data() + j * d + hh * hd;
                float mx = -1e30f;
                for (int s = 0; s < n_slots; ++s) {
                    const float* kh = kv + (size_t(s) * kJ + j) * 2 * d + hh * hd;
                    float dotp = 0.f;
                    for (int i = 0; i < hd; ++i) dotp += qh[i] * kh[i];
                    logits[s] = dotp * inv_sqrt_hd + bias[hh * n_slots + s];
                    if (logits[s] > mx) mx = logits[s];
                }
                float sum = 0.f;
                for (int s = 0; s < n_slots; ++s) {
                    w[s] = std::exp(logits[s] - mx);
                    sum += w[s];
                }
                const float invs = 1.f / sum;
                float* ah = att.data() + j * d + hh * hd;
                for (int s = 0; s < n_slots; ++s) {
                    const float ws = w[s] * invs;
                    if (out_w_avg) out_w_avg[j * n_slots + s] += ws / float(nhead);
                    const float* vh = kv + (size_t(s) * kJ + j) * 2 * d + d + hh * hd;
                    for (int i = 0; i < hd; ++i) ah[i] += ws * vh[i];
                }
            }
        }
        std::vector<float> proj(kJ * d), x(kJ * d);
        apply_linear(out_proj, att.data(), proj.data(), kJ);
        for (int i = 0; i < kJ * d; ++i) x[i] = q_cur[i] + proj[i];

        std::vector<float> xn(kJ * d), f1(kJ * ffn0.out_f), f2(kJ * d);
        apply_ln(norm2, x.data(), xn.data(), kJ);
        apply_linear(ffn0, xn.data(), f1.data(), kJ);
        for (float& v : f1) v = geluf(v);
        apply_linear(ffn2, f1.data(), f2.data(), kJ);
        for (int i = 0; i < kJ * d; ++i) out_q[i] = x[i] + f2[i];
    }
};

struct SpatialBlock {
    LayerNorm norm1, norm2;
    Linear qkv, proj, ffn0, ffn3;

    void forward(const float* x_in, int d, int nhead, float* x_out) const {
        const int hd = d / nhead;
        const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));
        std::vector<float> h(kJ * d), qkv_o(kJ * 3 * d);
        apply_ln(norm1, x_in, h.data(), kJ);
        apply_linear(qkv, h.data(), qkv_o.data(), kJ);

        std::vector<float> att(kJ * d, 0.f);
        float logits[kJ], w[kJ];
        for (int hh = 0; hh < nhead; ++hh) {
            for (int i = 0; i < kJ; ++i) {
                const float* qi = qkv_o.data() + i * 3 * d + hh * hd;
                float mx = -1e30f;
                for (int j = 0; j < kJ; ++j) {
                    const float* kj = qkv_o.data() + j * 3 * d + d + hh * hd;
                    float dp = 0.f;
                    for (int m = 0; m < hd; ++m) dp += qi[m] * kj[m];
                    logits[j] = dp * inv_sqrt_hd;
                    if (logits[j] > mx) mx = logits[j];
                }
                float sum = 0.f;
                for (int j = 0; j < kJ; ++j) { w[j] = std::exp(logits[j] - mx); sum += w[j]; }
                const float invs = 1.f / sum;
                float* ai = att.data() + i * d + hh * hd;
                for (int j = 0; j < kJ; ++j) {
                    const float wj = w[j] * invs;
                    const float* vj = qkv_o.data() + j * 3 * d + 2 * d + hh * hd;
                    for (int m = 0; m < hd; ++m) ai[m] += wj * vj[m];
                }
            }
        }
        std::vector<float> po(kJ * d), x(kJ * d);
        apply_linear(proj, att.data(), po.data(), kJ);
        for (int i = 0; i < kJ * d; ++i) x[i] = x_in[i] + po[i];

        std::vector<float> xn(kJ * d), f1(kJ * ffn0.out_f), f2(kJ * d);
        apply_ln(norm2, x.data(), xn.data(), kJ);
        apply_linear(ffn0, xn.data(), f1.data(), kJ);
        for (float& v : f1) v = geluf(v);
        apply_linear(ffn3, f1.data(), f2.data(), kJ);
        for (int i = 0; i < kJ * d; ++i) x_out[i] = x[i] + f2[i];
    }
};

}  // namespace

struct V12CausalTemporal::Impl {
    V12CausalConfig cfg;
    std::vector<float> joint_embed;  // [21, d]
    Linear in_proj;
    CrossBlock cross1, cross2;
    SpatialBlock spatial;
    LayerNorm norm;
    Linear hold_gate, angle_head, palm_rot_head, palm_trans_head;

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open temporal_causal.p2w: " + path);
        char magic[8];
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "NV12P2C1", 8) != 0)
            throw std::runtime_error("bad NV12P2C1 magic in " + path);
        uint32_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 4);
        std::string hdr(hlen, '\0');
        f.read(hdr.data(), hlen);
        std::istringstream hs(hdr);
        std::string key, val;
        while (hs >> key >> val) {
            if (key == "token_dim") cfg.token_dim = std::stoi(val);
            else if (key == "alt_dim") cfg.alt_dim = std::stoi(val);
            else if (key == "d_model") cfg.d_model = std::stoi(val);
            else if (key == "nhead") cfg.nhead = std::stoi(val);
            else if (key == "n_recent") cfg.n_recent = std::stoi(val);
            else if (key == "n_long") cfg.n_long = std::stoi(val);
            else if (key == "long_stride") cfg.long_stride = std::stoi(val);
            else if (key == "max_angle_delta") cfg.max_angle_delta = std::stof(val);
            else if (key == "max_palm_rot_rad") cfg.max_palm_rot_rad = std::stof(val);
            else if (key == "max_palm_trans_m") cfg.max_palm_trans_m = std::stof(val);
        }
        if (cfg.alt_dim != 0) throw std::runtime_error("V12CausalTemporal currently supports alt_dim=0");
        if (cfg.n_recent + cfg.n_long > V12CausalState::kMaxSlots)
            throw std::runtime_error("V12CausalTemporal n_slots exceeds kMaxSlots");

        std::unordered_map<std::string, Tensor> ts;
        while (f.peek() != EOF) {
            uint32_t nlen = 0;
            f.read(reinterpret_cast<char*>(&nlen), 4);
            if (!f) break;
            std::string name(nlen, '\0');
            f.read(name.data(), nlen);
            uint32_t ndim = 0;
            f.read(reinterpret_cast<char*>(&ndim), 4);
            Tensor t;
            t.dims.resize(ndim);
            size_t count = 1;
            for (uint32_t i = 0; i < ndim; ++i) {
                int32_t d = 0;
                f.read(reinterpret_cast<char*>(&d), 4);
                t.dims[i] = d;
                count *= size_t(d);
            }
            t.data.resize(count);
            f.read(reinterpret_cast<char*>(t.data.data()), count * sizeof(float));
            ts.emplace(std::move(name), std::move(t));
        }

        auto req = [&](const std::string& name) -> const Tensor& {
            auto it = ts.find(name);
            if (it == ts.end()) throw std::runtime_error("missing tensor in p2w: " + name);
            return it->second;
        };
        auto load_lin = [&](const std::string& p, Linear& l) {
            const auto& w = req(p + ".weight");
            const auto& b = req(p + ".bias");
            l.out_f = w.dims[0];
            l.in_f = w.dims[1];
            l.w = w.data;
            l.b = b.data;
        };
        auto load_ln = [&](const std::string& p, LayerNorm& ln) {
            const auto& g = req(p + ".weight");
            const auto& b = req(p + ".bias");
            ln.d = g.dims[0];
            ln.g = g.data;
            ln.b = b.data;
        };
        auto load_cross = [&](const std::string& p, CrossBlock& cb) {
            load_ln(p + ".norm_q", cb.norm_q);
            load_ln(p + ".norm_kv", cb.norm_kv);
            load_lin(p + ".q_proj", cb.q_proj);
            load_lin(p + ".kv_proj", cb.kv_proj);
            load_lin(p + ".out_proj", cb.out_proj);
            load_lin(p + ".time_bias.net.0", cb.time_bias.l0);
            load_lin(p + ".time_bias.net.2", cb.time_bias.l2);
            load_ln(p + ".norm2", cb.norm2);
            load_lin(p + ".ffn.0", cb.ffn0);
            load_lin(p + ".ffn.2", cb.ffn2);
        };

        joint_embed = req("joint_embed").data;
        load_lin("in_proj", in_proj);
        load_cross("cross1", cross1);
        load_cross("cross2", cross2);
        load_ln("spatial.norm1", spatial.norm1);
        load_lin("spatial.qkv", spatial.qkv);
        load_lin("spatial.proj", spatial.proj);
        load_ln("spatial.norm2", spatial.norm2);
        load_lin("spatial.ffn.0", spatial.ffn0);
        load_lin("spatial.ffn.3", spatial.ffn3);
        load_ln("norm", norm);
        load_lin("hold_gate", hold_gate);
        load_lin("angle_head", angle_head);
        load_lin("palm_rot_head", palm_rot_head);
        load_lin("palm_trans_head", palm_trans_head);
    }
};

V12CausalTemporal::V12CausalTemporal(const std::string& weights_path) : impl_(std::make_unique<Impl>()) {
    impl_->load(weights_path);
}

V12CausalTemporal::~V12CausalTemporal() = default;

const V12CausalConfig& V12CausalTemporal::config() const { return impl_->cfg; }

Joints V12CausalTemporal::step(const Joints& joints_world,
                               const SkeletonProfile& profile,
                               bool is_right,
                               double time_s,
                               const float* rel_feats_21x8,
                               const Joints* hm_world,
                               const float* joint_tokens_21xD,
                               V12CausalState& st,
                               double max_gap_s) const {
    const Impl& m = *impl_;
    const V12CausalConfig& c = m.cfg;
    const int D = c.d_model;
    const int n_slots = c.n_recent + c.n_long;

    const Joints jc = mirror_x(joints_world, is_right);
    const SkeletonAngles ang_in = inverse_kinematics(jc, profile);
    const Joints local_in = forward_kinematics_profile(profile, ang_in);
    std::array<Vec3, 6> palm_tgt;
    for (int p = 0; p < 6; ++p) palm_tgt[p] = jc[kPalmIdx[p]];
    Vec3 palm_t{};
    Mat3 palm_R{};
    try {
        palm_R = fit_palm_procrustes(local_in, palm_tgt, palm_t);
    } catch (...) {
        return joints_world;
    }

    const bool need_reset = !st.initialized || st.is_right != is_right ||
                            (time_s - st.last_time > max_gap_s) || (time_s < st.last_time - 1e-4);
    if (need_reset) {
        st.n_slots = n_slots;
        st.d_model = D;
        st.feats.assign(size_t(n_slots) * kJ * D, 0.f);
        st.kv1.assign(size_t(n_slots) * kJ * 2 * D, 0.f);
        st.kv2.assign(size_t(n_slots) * kJ * 2 * D, 0.f);
        st.angles.assign(size_t(n_slots) * kB * 2, 0.f);
        st.valid.fill(0);
        st.times.fill(0.f);
        st.palm_R = palm_R;
        st.palm_t = palm_t;
        st.last_time = time_s;
        st.profile_ema = profile;
        st.step_count = 0;
        st.is_right = is_right;
        st.initialized = true;
    }

    bool has_hist = false;
    for (int s = 0; s < n_slots; ++s) has_hist = has_hist || (st.valid[s] != 0);

    const double dt = std::clamp(time_s - st.last_time, 1e-3, 1.0);
    // v_loc = palm_R^T * ((palm_t - st.palm_t) / (dt * PALM_SCALE_M))
    Vec3 v_loc = palm_R.tmul((1.0 / (dt * double(kPalmScaleM))) * (palm_t - st.palm_t));
    // dR = st.palm_R^T * palm_R
    const Mat3 dR = st.palm_R.transposed() * palm_R;
    Vec3 om_loc = (1.0 / dt) * so3_log(dR);
    float step_mot[6] = {};
    if (has_hist) {
        for (int k = 0; k < 3; ++k) {
            step_mot[k] = clampf(float(v_loc[k]), -20.f, 20.f);
            step_mot[3 + k] = clampf(float(om_loc[k]), -20.f, 20.f);
        }
    }

    // hm_delta in palm-local normalized coords
    float hm_delta[kJ][3] = {};
    if (hm_world) {
        const Joints hmc = mirror_x(*hm_world, is_right);
        for (int j = 0; j < kJ; ++j) {
            const Vec3 hml = palm_R.tmul(hmc[j] - palm_t);
            for (int k = 0; k < 3; ++k)
                hm_delta[j][k] = clampf(float((hml[k] - local_in[j][k]) / double(kPalmScaleM)), -3.f, 3.f);
        }
    }

    // _child_angle_map
    float child_ang[kJ][2] = {};
    for (int b = 0; b < kB; ++b) {
        child_ang[kBoneB[b]][0] = float(ang_in[2 * b]);
        child_ang[kBoneB[b]][1] = float(ang_in[2 * b + 1]);
    }

    const int in_dim = m.in_proj.in_f;
    std::vector<float> inp(size_t(kJ) * in_dim, 0.f);
    for (int j = 0; j < kJ; ++j) {
        float* r = inp.data() + size_t(j) * in_dim;
        int off = 0;
        for (int k = 0; k < 3; ++k) r[off++] = clampf(float(local_in[j][k]) / kPalmScaleM, -5.f, 5.f);
        for (int k = 0; k < 3; ++k) r[off++] = hm_delta[j][k];
        r[off++] = child_ang[j][0];
        r[off++] = child_ang[j][1];
        if (rel_feats_21x8) {
            std::memcpy(r + off, rel_feats_21x8 + j * 8, 8 * sizeof(float));
        } else {
            const float def[8] = {1.f, 1.f, 0.5f, 0.5f, 0.f, 0.f, 0.5f, 1.f};
            std::memcpy(r + off, def, 8 * sizeof(float));
        }
        off += 8;
        std::memcpy(r + off, step_mot, 6 * sizeof(float));
        off += 6;
        if (c.token_dim > 0 && joint_tokens_21xD) {
            std::memcpy(r + off, joint_tokens_21xD + size_t(j) * c.token_dim, size_t(c.token_dim) * sizeof(float));
        }
    }

    std::vector<float> q0(kJ * D);
    apply_linear(m.in_proj, inp.data(), q0.data(), kJ);
    for (int i = 0; i < kJ * D; ++i) q0[i] += m.joint_embed[i];

    // Store elapsed time since reset in float32 seconds so t_k - t_q stays exact even on long runs.
    float t_cur_f = 0.f;
    if (has_hist) {
        t_cur_f = st.times[c.n_recent - 1] + float(time_s - st.last_time);
    }
    float t_mem_rel[V12CausalState::kMaxSlots] = {};
    for (int s = 0; s < n_slots; ++s) t_mem_rel[s] = st.times[s];

    std::vector<float> h1(kJ * D), h2(kJ * D), hs(kJ * D), h(kJ * D);
    std::vector<float> attn_w(kJ * n_slots, 0.f);
    m.cross1.forward(q0.data(), st.kv1.data(), n_slots, D, c.nhead, t_cur_f, t_mem_rel, st.valid.data(), has_hist, h1.data(), nullptr);
    m.cross2.forward(h1.data(), st.kv2.data(), n_slots, D, c.nhead, t_cur_f, t_mem_rel, st.valid.data(), has_hist, h2.data(), attn_w.data());
    m.spatial.forward(h2.data(), D, c.nhead, hs.data());
    apply_ln(m.norm, hs.data(), h.data(), kJ);

    // Per-bone hold_gate + angle_head
    SkeletonAngles angles_out = ang_in;
    if (has_hist) {
        std::vector<float> bpair(kB * 2 * D);
        for (int b = 0; b < kB; ++b) {
            std::memcpy(bpair.data() + size_t(b) * 2 * D, h.data() + size_t(kBoneA[b]) * D, sizeof(float) * D);
            std::memcpy(bpair.data() + size_t(b) * 2 * D + D, h.data() + size_t(kBoneB[b]) * D, sizeof(float) * D);
        }
        float hg[kB], da[kB * 2];
        apply_linear(m.hold_gate, bpair.data(), hg, kB);
        apply_linear(m.angle_head, bpair.data(), da, kB);
        for (int b = 0; b < kB; ++b) {
            const float alpha = sigmoidf(hg[b]);
            const int cb = kBoneB[b];
            float wsum = 0.f;
            for (int s = 0; s < n_slots; ++s) wsum += attn_w[cb * n_slots + s];
            const float invw = 1.f / std::max(wsum, 1e-6f);
            float ha0 = 0.f, ha1 = 0.f;
            for (int s = 0; s < n_slots; ++s) {
                const float ws = attn_w[cb * n_slots + s] * invw;
                ha0 += ws * st.angles[(size_t(s) * kB + b) * 2];
                ha1 += ws * st.angles[(size_t(s) * kB + b) * 2 + 1];
            }
            const float d0 = c.max_angle_delta * std::tanh(da[2 * b]);
            const float d1 = c.max_angle_delta * std::tanh(da[2 * b + 1]);
            angles_out[2 * b] = double((1.f - alpha) * float(ang_in[2 * b]) + alpha * ha0 + d0);
            angles_out[2 * b + 1] = double((1.f - alpha) * float(ang_in[2 * b + 1]) + alpha * ha1 + d1);
        }
    }

    // Palm residuals
    Mat3 palm_R_out = palm_R;
    Vec3 palm_t_out = palm_t;
    if (has_hist) {
        std::vector<float> hp(D, 0.f);
        for (int p = 0; p < 6; ++p)
            for (int i = 0; i < D; ++i) hp[i] += h[kPalmIdx[p] * D + i] / 6.f;
        float drot_raw[3], dtrans_raw[3];
        apply_linear(m.palm_rot_head, hp.data(), drot_raw, 1);
        apply_linear(m.palm_trans_head, hp.data(), dtrans_raw, 1);
        const Vec3 drot{double(c.max_palm_rot_rad * std::tanh(drot_raw[0])),
                        double(c.max_palm_rot_rad * std::tanh(drot_raw[1])),
                        double(c.max_palm_rot_rad * std::tanh(drot_raw[2]))};
        const Vec3 dtrans{double(c.max_palm_trans_m * std::tanh(dtrans_raw[0])),
                          double(c.max_palm_trans_m * std::tanh(dtrans_raw[1])),
                          double(c.max_palm_trans_m * std::tanh(dtrans_raw[2]))};
        palm_R_out = palm_R * so3_exp(drot);
        palm_t_out = palm_t + dtrans;
    }

    SkeletonProfile use_prof = profile;
    if (has_hist) {
        for (int i = 0; i < kSkeletonProfileValues; ++i)
            use_prof[i] = 0.92f * st.profile_ema[i] + 0.08f * profile[i];
    }

    Joints jw_out = joints_world;
    if (has_hist) {
        const Joints local_out = forward_kinematics_profile(use_prof, angles_out);
        Joints jc_out;
        for (int j = 0; j < kJ; ++j) jc_out[j] = palm_R_out * local_out[j] + palm_t_out;
        jw_out = mirror_x(jc_out, is_right);
    }

    // Advance ring buffer: save evicted slot 0 before shifting recent slots [0..n_recent-1]
    const size_t slot_f = size_t(kJ) * D;
    const size_t slot_kv = size_t(kJ) * 2 * D;
    const bool push_long = (c.n_long > 0) && ((st.step_count % c.long_stride) == 0) && (st.valid[0] != 0);
    if (push_long) {
        // Shift long slots [n_recent .. n_slots-1] left by 1, copy slot 0 into slot n_slots - 1
        const int lr0 = c.n_recent;
        for (int s = lr0; s < n_slots - 1; ++s) {
            std::memcpy(st.feats.data() + size_t(s) * slot_f, st.feats.data() + size_t(s + 1) * slot_f, sizeof(float) * slot_f);
            std::memcpy(st.kv1.data() + size_t(s) * slot_kv, st.kv1.data() + size_t(s + 1) * slot_kv, sizeof(float) * slot_kv);
            std::memcpy(st.kv2.data() + size_t(s) * slot_kv, st.kv2.data() + size_t(s + 1) * slot_kv, sizeof(float) * slot_kv);
            std::memcpy(st.angles.data() + size_t(s) * kB * 2, st.angles.data() + size_t(s + 1) * kB * 2, sizeof(float) * kB * 2);
            st.times[s] = st.times[s + 1];
            st.valid[s] = st.valid[s + 1];
        }
        const int last_l = n_slots - 1;
        std::memcpy(st.feats.data() + size_t(last_l) * slot_f, st.feats.data(), sizeof(float) * slot_f);
        std::memcpy(st.kv1.data() + size_t(last_l) * slot_kv, st.kv1.data(), sizeof(float) * slot_kv);
        std::memcpy(st.kv2.data() + size_t(last_l) * slot_kv, st.kv2.data(), sizeof(float) * slot_kv);
        std::memcpy(st.angles.data() + size_t(last_l) * kB * 2, st.angles.data(), sizeof(float) * kB * 2);
        st.times[last_l] = st.times[0];
        st.valid[last_l] = st.valid[0];
    }
    // Shift recent slots [0..n_recent-1] left by 1
    for (int s = 0; s < c.n_recent - 1; ++s) {
        std::memcpy(st.feats.data() + size_t(s) * slot_f, st.feats.data() + size_t(s + 1) * slot_f, sizeof(float) * slot_f);
        std::memcpy(st.kv1.data() + size_t(s) * slot_kv, st.kv1.data() + size_t(s + 1) * slot_kv, sizeof(float) * slot_kv);
        std::memcpy(st.kv2.data() + size_t(s) * slot_kv, st.kv2.data() + size_t(s + 1) * slot_kv, sizeof(float) * slot_kv);
        std::memcpy(st.angles.data() + size_t(s) * kB * 2, st.angles.data() + size_t(s + 1) * kB * 2, sizeof(float) * kB * 2);
        st.times[s] = st.times[s + 1];
        st.valid[s] = st.valid[s + 1];
    }
    const int last_r = c.n_recent - 1;
    std::memcpy(st.feats.data() + size_t(last_r) * slot_f, q0.data(), sizeof(float) * slot_f);
    m.cross1.project_kv_slot(q0.data(), D, st.kv1.data() + size_t(last_r) * slot_kv);
    m.cross2.project_kv_slot(q0.data(), D, st.kv2.data() + size_t(last_r) * slot_kv);
    for (int b = 0; b < kB; ++b) {
        st.angles[(size_t(last_r) * kB + b) * 2] = float(angles_out[2 * b]);
        st.angles[(size_t(last_r) * kB + b) * 2 + 1] = float(angles_out[2 * b + 1]);
    }
    st.times[last_r] = t_cur_f;
    st.valid[last_r] = 1;
    st.palm_R = palm_R_out;
    st.palm_t = palm_t_out;
    st.last_time = time_s;
    st.profile_ema = use_prof;
    st.step_count += 1;

    return jw_out;
}

// ----------------------------------------------------------------------------------------------- SoftAngleFilter

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double oe_alpha(double cutoff, double dt) {
    const double tau = 1.0 / (2.0 * kPi * std::max(cutoff, 1e-4));
    return 1.0 / (1.0 + tau / std::max(dt, 1e-4));
}

inline void low_hz_factors(double dt, double& vis_boost, double& palm_w) {
    const double fps = 1.0 / std::max(dt, 1e-4);
    if (fps >= 25.0) {
        vis_boost = 1.0;
        palm_w = 1.0;
        return;
    }
    const double r = 25.0 / std::max(fps, 1.0);
    vis_boost = r * r;
    palm_w = std::clamp((fps - 12.0) / (25.0 - 12.0), 0.0, 1.0);
}

}  // namespace

SoftAngleFilter::SoftAngleFilter(const Config& cfg) : cfg_(cfg) {}

void SoftAngleFilter::reset() {
    has_state_ = false;
    last_t_ = 0.0;
    ang_dx_.fill(0.0);
    t_dx_ = {};
    R_dx_.m.fill(0.0);
}

void SoftAngleFilter::set_right(bool is_right) {
    if (cfg_.is_right != is_right) {
        cfg_.is_right = is_right;
        reset();
    }
}

Joints SoftAngleFilter::operator()(const Joints& joints, double t, const float* vis_max_21) {
    if (has_state_ && (t - last_t_ > cfg_.max_gap_s || t <= last_t_)) reset();
    const double dt = has_state_ ? std::max(t - last_t_, 1e-4) : (1.0 / 30.0);
    last_t_ = t;

    const SkeletonProfile prof = measure_profile(joints);
    const SkeletonAngles ang = inverse_kinematics(joints, prof);
    const Joints local = forward_kinematics_profile(prof, ang);
    std::array<Vec3, 6> palm_tgt;
    for (int p = 0; p < 6; ++p) palm_tgt[p] = joints[kPalmIdx[p]];
    Vec3 t_cur{};
    Mat3 R_cur{};
    try {
        R_cur = fit_palm_procrustes(local, palm_tgt, t_cur);
    } catch (...) {
        return joints;
    }

    // Pre-ramp visibility: ve = clamp((vis - soft_vis_floor) / (soft_vis_ceil - soft_vis_floor), 0, 1)
    double ve[kJ];
    double v_mean = 1.0;
    if (vis_max_21) {
        const double span = cfg_.soft_vis_ceil - cfg_.soft_vis_floor;
        double s = 0.0;
        for (int j = 0; j < kJ; ++j) {
            const double raw_v = double(vis_max_21[j]);
            ve[j] = (span > 1e-5) ? std::clamp((raw_v - cfg_.soft_vis_floor) / span, 0.0, 1.0)
                                  : std::clamp(raw_v, 0.0, 1.0);
            s += ve[j];
        }
        v_mean = std::clamp(s / double(kJ), 0.0, 1.0);
    } else {
        for (int j = 0; j < kJ; ++j) ve[j] = 1.0;
    }

    if (!has_state_) {
        for (int i = 0; i < kSkeletonProfileValues; ++i) prof_[i] = double(prof[i]);
        ang_x_ = ang;
        ang_dx_.fill(0.0);
        t_x_ = t_cur;
        t_dx_ = {};
        R_x_ = R_cur;
        R_dx_.m.fill(0.0);
        has_state_ = true;
    } else {
        const double a_p = cfg_.profile_ema * v_mean;
        for (int i = 0; i < kSkeletonProfileValues; ++i)
            prof_[i] = (1.0 - a_p) * prof_[i] + a_p * double(prof[i]);

        double vis_boost = 1.0, palm_w = 1.0;
        low_hz_factors(dt, vis_boost, palm_w);

        // Per-bone visibility weights _bone_vis_weights(ve, vis_floor, vis_ceil)
        double bw[kB];
        if (vis_max_21) {
            const double span = std::max(cfg_.vis_ceil - cfg_.vis_floor, 1e-4);
            for (int b = 0; b < kB; ++b) {
                const double u = std::clamp((ve[kBoneB[b]] - cfg_.vis_floor) / span, 0.0, 1.0);
                bw[b] = u * u;
            }
            for (int f = 0; f < 5; ++f) {
                const double f_mean = (ve[kBoneB[3 * f]] + ve[kBoneB[3 * f + 1]] + ve[kBoneB[3 * f + 2]]) / 3.0;
                const double fw = std::clamp((f_mean - cfg_.vis_floor) / span, 0.0, 1.0);
                for (int i = 0; i < 3; ++i) bw[3 * f + i] = std::min(bw[3 * f + i], fw);
            }
        } else {
            for (int b = 0; b < kB; ++b) bw[b] = 1.0;
        }

        const double ad = oe_alpha(cfg_.d_cutoff, dt);
        // Filter angles
        for (int b = 0; b < kB; ++b) {
            const double cscale = std::max(bw[b] * vis_boost, 0.05);
            for (int q = 0; q < 2; ++q) {
                const int idx = 2 * b + q;
                const double x_eff = bw[b] * ang[idx] + (1.0 - bw[b]) * ang_x_[idx];
                const double dx = (x_eff - ang_x_[idx]) / dt;
                ang_dx_[idx] = ad * dx + (1.0 - ad) * ang_dx_[idx];
                const double cut = cfg_.ang_min_cutoff * cscale + cfg_.ang_beta * std::fabs(ang_dx_[idx]);
                const double a = oe_alpha(cut, dt);
                ang_x_[idx] = a * x_eff + (1.0 - a) * ang_x_[idx];
            }
        }
        // Filter palm translation
        Vec3 t_filt{};
        for (int k = 0; k < 3; ++k) {
            const double dx = (t_cur[k] - t_x_[k]) / dt;
            t_dx_[k] = ad * dx + (1.0 - ad) * t_dx_[k];
            const double cut = cfg_.palm_min_cutoff * vis_boost + cfg_.palm_beta * std::fabs(t_dx_[k]);
            const double a = oe_alpha(cut, dt);
            t_x_[k] = a * t_cur[k] + (1.0 - a) * t_x_[k];
            t_filt[k] = t_x_[k];
        }
        // Filter palm rotation matrix + SO(3) projection (with single-frame >104 deg flip guard)
        const Mat3 R_rel = R_x_.transposed() * R_cur;
        const double tr_rel = R_rel.m[0] + R_rel.m[4] + R_rel.m[8];
        const bool palm_flip = (tr_rel < -0.5);  // cos(theta) < -0.25 => >104 deg single-frame jump
        for (int i = 0; i < 9; ++i) {
            const double dx = (R_cur.m[i] - R_x_.m[i]) / dt;
            R_dx_.m[i] = ad * dx + (1.0 - ad) * R_dx_.m[i];
            const double cut = cfg_.palm_min_cutoff * vis_boost + (cfg_.palm_beta * 0.5) * std::fabs(R_dx_.m[i]);
            double a = oe_alpha(cut, dt);
            if (palm_flip) a = std::min(a, 0.08);
            R_x_.m[i] = a * R_cur.m[i] + (1.0 - a) * R_x_.m[i];
        }
        const Mat3 R_filt = project_so3(R_x_);
        t_cur = palm_w * t_filt + (1.0 - palm_w) * t_cur;
        if (palm_w > 0.0) {
            const double rw = palm_flip ? 1.0 : palm_w;
            Mat3 R_blend{};
            for (int i = 0; i < 9; ++i) R_blend.m[i] = rw * R_filt.m[i] + (1.0 - rw) * R_cur.m[i];
            R_cur = project_so3(R_blend);
        }
    }

    // PIP/DIP hyperextension clamp (matching angle_filter._clamp_pip_dip_hyperext)
    SkeletonAngles ang_out = ang_x_;
    if (cfg_.max_hyperext_deg > 0.0) {
        const double lim = cfg_.max_hyperext_deg * (kPi / 180.0);
        for (int b : kPipDipBones) {
            if (cfg_.is_right) ang_out[2 * b] = std::min(ang_out[2 * b], lim);
            else ang_out[2 * b] = std::max(ang_out[2 * b], -lim);
        }
    }

    SkeletonProfile prof_f{};
    for (int i = 0; i < kSkeletonProfileValues; ++i) prof_f[i] = float(prof_[i]);
    const Joints local_out = forward_kinematics_profile(prof_f, ang_out);
    Joints out;
    for (int j = 0; j < kJ; ++j) out[j] = R_cur * local_out[j] + t_cur;
    return out;
}

}  // namespace nirhands
