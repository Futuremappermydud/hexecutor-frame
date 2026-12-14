// Native V14.1 keypoint heads: see include/nirhands/v14_heads.hpp. Every step names the Python it ports
// (stereo_nir_hands/src/nirhands/training/{v14_head,v10_opt_dsp,skeleton,v12_decode}.py and the export-only
// substitutions of scripts/frame_dsp/export_v9_opt_split.py). FP32 throughout; the GEMMs are the packed NEON
// kernels of v12_kernels (fp32 path only).
#include "nirhands/v14_heads.hpp"

#include "v12_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define V14_NEON 1
#endif

namespace nirhands {

namespace {

using v12::Act;
using v12::Linear;

constexpr int J = 21;      // joints
constexpr int D = 96;      // token width
constexpr int FF = 192;    // FFN width
constexpr int NB = 15;     // bones
constexpr int NP = 6;      // palm joints
constexpr int ROOT = 9;
constexpr int kBoneA[NB] = {1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19};
constexpr int kBoneB[NB] = {2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20};
constexpr int kPalm[NP] = {0, 1, 5, 9, 13, 17};
constexpr int kDisparityDivisor = 8;
constexpr int kMaxMap = 64 * 64;  // largest supported 1/4-res map (H4 * W4)

// ------------------------------------------------------------------------------------------- weight file

struct Tensor {
    std::vector<int> dims;
    std::vector<float> data;
    size_t size() const { return data.size(); }
};

std::map<std::string, Tensor> read_v14w(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("V14Heads: cannot open " + path);
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("V14Heads: truncated " + path);
        }
    };
    char magic[4];
    rd(magic, 4);
    uint32_t version = 0, count = 0;
    rd(&version, 4);
    rd(&count, 4);
    if (std::memcmp(magic, "V14W", 4) != 0 || version != 1) {
        std::fclose(f);
        throw std::runtime_error("V14Heads: " + path + " is not a heads.v14w (version 1) file");
    }
    std::map<std::string, Tensor> out;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t len = 0, nd = 0;
        rd(&len, 4);
        std::string name(len, '\0');
        rd(&name[0], len);
        rd(&nd, 4);
        Tensor t;
        size_t n = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            uint32_t v = 0;
            rd(&v, 4);
            t.dims.push_back(int(v));
            n *= v;
        }
        t.data.resize(n);
        rd(t.data.data(), n * 4);
        out.emplace(std::move(name), std::move(t));
    }
    std::fclose(f);
    return out;
}

struct Loader {
    std::map<std::string, Tensor> t;
    const Tensor& get(const std::string& name, size_t expect = 0) const {
        auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("V14Heads: missing tensor " + name);
        if (expect && it->second.size() != expect)
            throw std::runtime_error("V14Heads: tensor " + name + " has " + std::to_string(it->second.size()) +
                                     " values, expected " + std::to_string(expect));
        return it->second;
    }
    std::vector<float> vec(const std::string& name, size_t expect = 0) const { return get(name, expect).data; }
    // nn.Linear "<p>.weight" [out,in] (+ "<p>.bias").
    void linear(Linear& L, const std::string& p, int in, int out) const {
        const Tensor& w = get(p + ".weight", size_t(in) * out);
        const Tensor& b = get(p + ".bias", size_t(out));
        L.pack(w.data.data(), b.data.data(), out, in, v12::Precision::F32);
    }
    // Several nn.Linear layers with the same input, stacked along the outputs (one GEMM; columns independent).
    void linear_cat(Linear& L, const std::vector<std::string>& ps, int in, const std::vector<int>& outs) const {
        std::vector<float> w, b;
        int total = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            const Tensor& wi = get(ps[i] + ".weight", size_t(in) * outs[i]);
            const Tensor& bi = get(ps[i] + ".bias", size_t(outs[i]));
            w.insert(w.end(), wi.data.begin(), wi.data.end());
            b.insert(b.end(), bi.data.begin(), bi.data.end());
            total += outs[i];
        }
        L.pack(w.data(), b.data(), total, in, v12::Precision::F32);
    }
};

// ------------------------------------------------------------------------------------------- elementwise

#if V14_NEON
// Cephes expf (~1 ulp, the same polynomial family as MLAS' exp); exactly 0 below -87.3.
inline float32x4_t exp4(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.3365447505f);
    const uint32x4_t under = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), vdupq_n_f32(88.3762626647949f));
    const float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    x = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    x = vfmsq_f32(x, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
    y = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.f)), y, vmulq_f32(x, x));
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    const float32x4_t r = vmulq_f32(y, vreinterpretq_f32_s32(e));
    return vbslq_f32(under, vdupq_n_f32(0.f), r);
}
#endif

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float clampf(float x, float lo, float hi) { return std::min(std::max(x, lo), hi); }
// ONNX Runtime Softplus: x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)).
inline float softplus_ort(float x) { return x > 0.f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }
// torch.nn.functional.softplus(x, beta) as exported: Softplus(x * beta) / beta.
inline float softplus_beta(float x, float beta) { return softplus_ort(x * beta) / beta; }

// LayerNorm over n values as ONNX Runtime's LayerNormalization kernel: float sums of x and x^2.
void layer_norm(const float* x, const float* w, const float* b, float* y, int n) {
    float s = 0.f, ss = 0.f;
    for (int i = 0; i < n; ++i) {
        s += x[i];
        ss += x[i] * x[i];
    }
    const float mean = s / float(n);
    const float den = std::sqrt(ss / float(n) - mean * mean + 1e-5f);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) / den * w[i] + b[i];
}

inline float dot(const float* a, const float* b, int n) {
#if V14_NEON
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

// ------------------------------------------------------------------------------------------- skeleton math

struct Geom {
    float f, ou, ov, base, zc, mir;
    int size;
};

// sk.decode_model_frame for one point.
inline void decode_point(const Geom& g, float ku, float kv, float disp, float* p) {
    const float half = float(g.size) / 2.f;
    float pu = ku * half + half;
    const float pv = kv * half + half;
    if (g.mir > 0.5f) pu = float(g.size - 1) - pu;
    const float dc = disp * (float(g.size) / float(kDisparityDivisor));
    const float inv_z = clampf(dc / (g.f * g.base) + 1.f / g.zc, 1.f / 5.0f, 10.f);
    const float z = 1.f / inv_z;
    float x = (pu + g.ou) * z / g.f;
    const float y = (pv + g.ov) * z / g.f;
    if (g.mir > 0.5f) x = -x;
    p[0] = x, p[1] = y, p[2] = z;
}

// sk.encode_model_frame for one point.
inline void encode_point(const Geom& g, const float* p, float* kp, float* disp) {
    const float half = float(g.size) / 2.f;
    const float x = g.mir > 0.5f ? -p[0] : p[0];
    const float z = std::max(p[2], 0.02f);
    float pu = g.f * x / z - g.ou;
    const float pv = g.f * p[1] / z - g.ov;
    if (g.mir > 0.5f) pu = float(g.size - 1) - pu;
    kp[0] = (pu - half) / half;
    kp[1] = (pv - half) / half;
    *disp = g.f * g.base * (1.f / z - 1.f / g.zc) / (float(g.size) / float(kDisparityDivisor));
}

// sk.crop_geometry_features
void crop_geometry_features(const float* g, float valid, int size, float* out) {
    const float f = std::max(g[0], 1.f), ou = g[1], ov = g[2], base = std::max(g[3], 0.f), zc = std::max(g[4], 0.05f);
    const bool mir = g[5] > 0.5f;
    const float half = float(size) / 2.f;
    const float sgn = mir ? -1.f : 1.f;
    const float off0 = g[6], off1 = g[7];
    out[0] = clampf(base / zc, -5.f, 5.f);
    out[1] = clampf(half / f, 0.f, 5.f);
    out[2] = clampf(10.f * zc * half / f, 0.f, 5.f);
    out[3] = std::log(clampf(f * base / (zc * float(size)), 1e-3f, 1e3f));
    out[4] = clampf(sgn * (ou + half) / f, -4.f, 4.f);
    out[5] = clampf((ov + half) / f, -4.f, 4.f);
    out[6] = clampf(0.5f / zc, 0.f, 5.f);
    out[7] = clampf(off0, 0.f, 2.f);
    out[8] = clampf(off1 * valid, 0.f, 2.f);
    out[9] = clampf((off0 - off1) * valid, -2.f, 2.f);
}

// export_v9_opt_split.fk_vectorized (== sk.forward_kinematics_local): joints [21][3] in palm coordinates.
void forward_kinematics(const float* profile, const float (*ang)[2], float (*out)[3]) {
    const float* palm = profile;       // [6][3]
    const float* lens = profile + 18;  // [15]
    for (int k = 0; k < 3; ++k) out[0][k] = palm[k];
    for (int d = 0; d < 5; ++d) {
        const float* b = palm + 3 * (d + 1);
        // _rest_frames: columns (d, a, c); d = unit(base), a = unit(n x d) with n = (0,0,1), c = d x a.
        const float nb = std::max(std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]), 1e-9f);
        const float dv[3] = {b[0] / nb, b[1] / nb, b[2] / nb};
        const float av0[3] = {0.f * dv[2] - 1.f * dv[1], 1.f * dv[0] - 0.f * dv[2], 0.f * dv[1] - 0.f * dv[0]};
        const float na = std::max(std::sqrt(av0[0] * av0[0] + av0[1] * av0[1] + av0[2] * av0[2]), 1e-9f);
        const float av[3] = {av0[0] / na, av0[1] / na, av0[2] / na};
        const float cv[3] = {dv[1] * av[2] - dv[2] * av[1], dv[2] * av[0] - dv[0] * av[2], dv[0] * av[1] - dv[1] * av[0]};
        float fr[3][3];
        for (int i = 0; i < 3; ++i) fr[i][0] = dv[i], fr[i][1] = av[i], fr[i][2] = cv[i];
        float pos[3] = {b[0], b[1], b[2]};
        for (int k = 0; k < 3; ++k) out[1 + 4 * d][k] = b[k];
        for (int i = 0; i < 3; ++i) {
            const int bone = 3 * d + i;
            const float cf = std::cos(ang[bone][0]), sf = std::sin(ang[bone][0]);
            const float cs = std::cos(ang[bone][1]), ss = std::sin(ang[bone][1]);
            const float r[3][3] = {{cf * cs, -cf * ss, sf}, {ss, cs, 0.f}, {-sf * cs, sf * ss, cf}};
            float nf[3][3];
            for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) nf[a][c] = fr[a][0] * r[0][c] + fr[a][1] * r[1][c] + fr[a][2] * r[2][c];
            std::memcpy(fr, nf, sizeof(fr));
            for (int k = 0; k < 3; ++k) pos[k] = pos[k] + lens[bone] * fr[k][0];
            for (int k = 0; k < 3; ++k) out[1 + 4 * d + i + 1][k] = pos[k];
        }
    }
}

// sk.weighted_procrustes with export_v9_opt_split.horn_procrustes_12, then joints = local @ R^T + t.
void procrustes_place(const float (*local)[3], const float (*tgt)[3], const float* w_in, float (*out)[3]) {
    float w[NP], wsum = 0.f;
    for (int i = 0; i < NP; ++i) w[i] = std::max(w_in[i], 0.f), wsum += w[i];
    for (int i = 0; i < NP; ++i) w[i] = wsum > 0.f ? w[i] / std::max(wsum, 1e-8f) : 1.f / float(NP);
    float sc[3] = {0, 0, 0}, tc[3] = {0, 0, 0};
    for (int i = 0; i < NP; ++i)
        for (int k = 0; k < 3; ++k) sc[k] += local[kPalm[i]][k] * w[i], tc[k] += tgt[i][k] * w[i];
    float h[3][3] = {};
    for (int i = 0; i < NP; ++i) {
        float sw[3], tt[3];
        for (int k = 0; k < 3; ++k) sw[k] = (local[kPalm[i]][k] - sc[k]) * w[i], tt[k] = tgt[i][k] - tc[k];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) h[a][b] += sw[a] * tt[b];
    }
    const float sxx = h[0][0], sxy = h[0][1], sxz = h[0][2], syx = h[1][0], syy = h[1][1], syz = h[1][2],
                szx = h[2][0], szy = h[2][1], szz = h[2][2];
    const float n[16] = {sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
                         syz - szy, sxx - syy - szz, sxy + syx, szx + sxz,
                         szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy,
                         sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz};
    float fro = 0.f;
    for (float v : n) fro += v * v;
    fro = std::max(std::sqrt(fro), 1e-20f);
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = n[i] / fro + ((i % 5 == 0) ? 1.f : 0.f);
    for (int it = 0; it < 12; ++it) {
        float b[16];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                b[4 * r + c] = a[4 * r] * a[c] + a[4 * r + 1] * a[4 + c] + a[4 * r + 2] * a[8 + c] + a[4 * r + 3] * a[12 + c];
        float s = 0.f;
        for (float v : b) s += v * v;
        s = std::max(std::sqrt(s), 1e-30f);
        for (int i = 0; i < 16; ++i) a[i] = b[i] / s;
    }
    int sel = 0;
    float best = -1.f;
    for (int c = 0; c < 4; ++c) {
        const float v = a[c] * a[c] + a[4 + c] * a[4 + c] + a[8 + c] * a[8 + c] + a[12 + c] * a[12 + c];
        if (v > best) best = v, sel = c;
    }
    float q[4] = {a[sel], a[4 + sel], a[8 + sel], a[12 + sel]};
    const float qn = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-30f);
    for (float& v : q) v /= qn;
    const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const float rot[3][3] = {{qw * qw + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)},
                             {2 * (qx * qy + qw * qz), qw * qw - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - qw * qx)},
                             {2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), qw * qw - qx * qx - qy * qy + qz * qz}};
    float t[3];
    for (int i = 0; i < 3; ++i) t[i] = tc[i] - (rot[i][0] * sc[0] + rot[i][1] * sc[1] + rot[i][2] * sc[2]);
    for (int j = 0; j < J; ++j)
        for (int i = 0; i < 3; ++i)
            out[j][i] = local[j][0] * rot[i][0] + local[j][1] * rot[i][1] + local[j][2] * rot[i][2] + t[i];
}

// ------------------------------------------------------------------------------------------- soft-argmax

// v14_head.soft_argmax_2d for one [h][w] heatmap channel. The 7x7-window distribution is zero outside an
// (at most) 10x10 even-aligned box, kept in `win` (row stride kWin) starting at (wy0, wx0).
constexpr int kWin = 10;
struct Peak {
    float u, v, disp, conf, ent;
    int wy0, wx0, wh, ww;
    float win[kWin * kWin];
};

struct SoftArgmaxScratch {
    float logit[kMaxMap];
    float e[kMaxMap];
};

void soft_argmax(const float* hm, const float* dmap, float valid, float t, int h, int w, SoftArgmaxScratch& s,
                 Peak& pk) {
    const int n = h * w;
    // logits = (hm * valid) * t; global softmax and the 8x-sharp softmax of the same logits (8 * (l - max) is
    // exactly the shifted sharp logit, as 8 is a power of two).
    float mx = -std::numeric_limits<float>::infinity();
    int i = 0;
#if V14_NEON
    {
        const float32x4_t vv = vdupq_n_f32(valid), tv = vdupq_n_f32(t);
        float32x4_t m4 = vdupq_n_f32(mx);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t l = vmulq_f32(vmulq_f32(vld1q_f32(hm + i), vv), tv);
            vst1q_f32(s.logit + i, l);
            m4 = vmaxq_f32(m4, l);
        }
        mx = vmaxvq_f32(m4);
    }
#endif
    for (; i < n; ++i) {
        const float l = (hm[i] * valid) * t;
        s.logit[i] = l;
        mx = std::max(mx, l);
    }
    float col_s[64] = {};
    float row_s[64] = {};
    float sum_e = 0.f, sum_s = 0.f;
    for (int y = 0; y < h; ++y) {
        float* zr = s.logit + y * w;  // becomes z = l - max
        float* er = s.e + y * w;
        float rs = 0.f;
        int x = 0;
#if V14_NEON
        float32x4_t acc_e = vdupq_n_f32(0.f), acc_s = vdupq_n_f32(0.f);
        const float32x4_t m4 = vdupq_n_f32(mx), k8 = vdupq_n_f32(8.f);
        for (; x + 4 <= w; x += 4) {
            const float32x4_t z = vsubq_f32(vld1q_f32(zr + x), m4);
            const float32x4_t e = exp4(z);
            const float32x4_t es = exp4(vmulq_f32(z, k8));
            vst1q_f32(zr + x, z);
            vst1q_f32(er + x, e);
            acc_e = vaddq_f32(acc_e, e);
            acc_s = vaddq_f32(acc_s, es);
            vst1q_f32(col_s + x, vaddq_f32(vld1q_f32(col_s + x), es));
        }
        sum_e += vaddvq_f32(acc_e);
        rs = vaddvq_f32(acc_s);
#endif
        for (; x < w; ++x) {
            const float z = zr[x] - mx;
            const float e = std::exp(z);
            const float es = std::exp(z * 8.f);
            zr[x] = z;
            er[x] = e;
            sum_e += e;
            rs += es;
            col_s[x] += es;
        }
        row_s[y] = rs;
        sum_s += rs;
    }
    // Pass 1: sharp peak (x0, y0) = marginal expectations of the sharp softmax.
    const float inv_s = 1.f / sum_s;
    float x0 = 0.f, y0 = 0.f;
    for (int x = 0; x < w; ++x) x0 += (col_s[x] * inv_s) * float(x);
    for (int y = 0; y < h; ++y) y0 += (row_s[y] * inv_s) * float(y);
    // Global softmax statistics: conf = sqrt(sum p^2), ent = -sum p log(max(p, 1e-7)) / log(h w), with
    // log p = z - log(sum e) where p >= 1e-7.
    const float inv_e = 1.f / sum_e;
    const float log_sum = std::log(sum_e);
    const float log_eps = std::log(1e-7f);
    float sp2 = 0.f, splp = 0.f;
    i = 0;
#if V14_NEON
    {
        const float32x4_t iv = vdupq_n_f32(inv_e), ls = vdupq_n_f32(log_sum), le = vdupq_n_f32(log_eps),
                          th = vdupq_n_f32(1e-7f);
        float32x4_t a2 = vdupq_n_f32(0.f), al = vdupq_n_f32(0.f);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t p = vmulq_f32(vld1q_f32(s.e + i), iv);
            a2 = vfmaq_f32(a2, p, p);
            const float32x4_t lp = vbslq_f32(vcltq_f32(p, th), le, vsubq_f32(vld1q_f32(s.logit + i), ls));
            al = vfmaq_f32(al, p, lp);
        }
        sp2 = vaddvq_f32(a2);
        splp = vaddvq_f32(al);
    }
#endif
    for (; i < n; ++i) {
        const float p = s.e[i] * inv_e;
        sp2 += p * p;
        const float lp = p < 1e-7f ? log_eps : s.logit[i] - log_sum;
        splp += p * lp;
    }
    pk.conf = std::sqrt(sp2);
    pk.ent = -splp / std::log(float(n));
    // Pass 2: separable window mask (radius 3.5 px, 1 px taper) around (x0, y0), renormalised.
    const int xi = int(std::floor(x0)), yi = int(std::floor(y0));
    // The mask is non-zero only for |x0 - x| < 4, i.e. x in [xi - 3, xi + 4]; widen to whole 2x2 pose cells.
    pk.wx0 = std::max(0, (xi - 3) & ~1);
    pk.wy0 = std::max(0, (yi - 3) & ~1);
    const int wx1 = std::min(w, ((xi + 4) | 1) + 1);  // exclusive, even-aligned end (at most kWin wide)
    const int wy1 = std::min(h, ((yi + 4) | 1) + 1);
    pk.ww = wx1 - pk.wx0;
    pk.wh = wy1 - pk.wy0;
    float wxv[kWin], wyv[kWin];
    for (int x = 0; x < pk.ww; ++x) wxv[x] = clampf(4.f - std::fabs(x0 - float(pk.wx0 + x)), 0.f, 1.f);
    for (int y = 0; y < pk.wh; ++y) wyv[y] = clampf(4.f - std::fabs(y0 - float(pk.wy0 + y)), 0.f, 1.f);
    float tot = 0.f;
    for (int y = 0; y < pk.wh; ++y)
        for (int x = 0; x < pk.ww; ++x) {
            const float p = (s.e[(pk.wy0 + y) * w + pk.wx0 + x] * inv_e) * (wyv[y] * wxv[x]);
            pk.win[y * kWin + x] = p;
            tot += p;
        }
    tot = std::max(tot, 1e-7f);
    const float gs_x = float(2.0 / double(w)), gs_y = float(2.0 / double(h));
    float u = 0.f, v = 0.f, dsum = 0.f;
    float colp[kWin] = {};
    for (int y = 0; y < pk.wh; ++y) {
        float rp = 0.f;
        const float* dr = dmap + (pk.wy0 + y) * w + pk.wx0;
        for (int x = 0; x < pk.ww; ++x) {
            const float p = pk.win[y * kWin + x] / tot;
            pk.win[y * kWin + x] = p;
            rp += p;
            colp[x] += p;
            dsum += p * (dr[x] * valid);
        }
        v += rp * ((float(pk.wy0 + y) + 0.5f) * gs_y - 1.f);
    }
    for (int x = 0; x < pk.ww; ++x) u += colp[x] * ((float(pk.wx0 + x) + 0.5f) * gs_x - 1.f);
    pk.u = u;
    pk.v = v;
    pk.disp = dsum;
}

// sum_{h,w} prob[h,w] * map[h,w] over the window (map row stride w).
float window_dot(const Peak& pk, const float* map, int w) {
    float s = 0.f;
    for (int y = 0; y < pk.wh; ++y)
        for (int x = 0; x < pk.ww; ++x) s += pk.win[y * kWin + x] * map[(pk.wy0 + y) * w + pk.wx0 + x];
    return s;
}

// einsum("hw,chw->c", avg_pool2d(prob, 2) * 4, pose) over the window (pose: [c][ph][pw]).
void window_pool_features(const Peak& pk, const float* pose, int c, int ph, int pw, float scale, float* out) {
    float cell[kWin / 2 * kWin / 2];
    const int ch = pk.wh / 2, cw = pk.ww / 2, cy0 = pk.wy0 / 2, cx0 = pk.wx0 / 2;
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const float* r0 = pk.win + (2 * y) * kWin + 2 * x;
            const float* r1 = r0 + kWin;
            cell[y * cw + x] = (((r0[0] + r0[1]) + r1[0]) + r1[1]) / 4.f * 4.f;
        }
    for (int k = 0; k < c; ++k) {
        const float* pm = pose + size_t(k) * ph * pw;
        float s = 0.f;
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) s += cell[y * cw + x] * pm[(cy0 + y) * pw + cx0 + x];
        out[k] = s * scale;
    }
}

// v14_head.separable_bilinear_sample of feat [c][h][w] at a normalized point (border clamp), times scale.
void bilinear_sample(const float* feat, int c, int h, int w, float ku, float kv, float scale, float* out) {
    const float x = clampf((ku + 1.f) * (0.5f * float(w)) - 0.5f, 0.f, float(w - 1));
    const float y = clampf((kv + 1.f) * (0.5f * float(h)) - 0.5f, 0.f, float(h - 1));
    const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const float wx0 = std::max(1.f - std::fabs(x - float(x0)), 0.f);
    const float wx1 = x1 != x0 ? std::max(1.f - std::fabs(x - float(x1)), 0.f) : 0.f;
    const float wy0 = std::max(1.f - std::fabs(y - float(y0)), 0.f);
    const float wy1 = y1 != y0 ? std::max(1.f - std::fabs(y - float(y1)), 0.f) : 0.f;
    for (int k = 0; k < c; ++k) {
        const float* f = feat + size_t(k) * h * w;
        const float t0 = f[y0 * w + x0] * wx0 + f[y0 * w + x1] * wx1;
        const float t1 = f[y1 * w + x0] * wx0 + f[y1 * w + x1] * wx1;
        out[k] = (t0 * wy0 + t1 * wy1) * scale;
    }
}

// ------------------------------------------------------------------------------------------- thread pool

class Workers {
public:
    explicit Workers(int extra) {
        for (int i = 0; i < extra; ++i) th_.emplace_back([this, i] { loop(i + 1); });
    }
    ~Workers() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return int(th_.size()) + 1; }
    // Runs fn(task) for task in [0, tasks) on the caller and the workers; returns when all are done.
    void run(int tasks, const std::function<void(int)>& fn) {
        if (th_.empty() || tasks <= 1) {
            for (int i = 0; i < tasks; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> l(m_);
            fn_ = &fn;
            tasks_ = tasks;
            next_.store(0);
            pending_ = int(th_.size());
            ++gen_;
        }
        cv_.notify_all();
        drain();
        std::unique_lock<std::mutex> l(m_);
        done_cv_.wait(l, [this] { return pending_ == 0; });
        fn_ = nullptr;
    }

private:
    void drain() {
        for (int i; (i = next_.fetch_add(1)) < tasks_;) (*fn_)(i);
    }
    void loop(int) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            drain();
            {
                std::lock_guard<std::mutex> l(m_);
                --pending_;
            }
            done_cv_.notify_one();
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int)>* fn_ = nullptr;
    std::atomic<int> next_{0};
    int tasks_ = 0, pending_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

}  // namespace

// =========================================================================================== Impl

struct V14Heads::Impl {
    // Config
    int size = 192, hh = 32, hw = 48, ph = 16, pw = 24, sc = 16, pc = 32, c4 = 256;
    float temperature = 1.f, g_hm = 0.5f, gate_floor = 0.f, palm_scale = 0.1f;
    bool has_exist = false, has_side = false;
    std::vector<float> mean_profile, init_palm, rom, valid_embed, joint_embed;

    struct Block {
        std::vector<float> n1w, n1b, n2w, n2b;
        Linear qkv, chan, ffn0, ffn2;
    };
    struct Step {
        Linear in_proj, angle, palm;
        std::vector<float> lnw, lnb;
        Block blk;
    };
    Linear geom_d2_0, geom_d2_2, vis_0, vis_2, sp_0, scale_2, prof_2, se_0, side_2, exist_2;
    Linear hyp_0, hyp_2, vis0_j, vis1_j, tok_proj, geom_proj, prof_proj, angle0, palm_w, palm_res, fuse_0, fuse_2;
    Block stage0[2];
    Step steps[2];

    std::unique_ptr<Workers> pool;

    struct Work {
        SoftArgmaxScratch sa;
        Peak pk[2][J];
        float tok[J * D], h[J * D], qkv[J * 3 * D], av[J * D], ff[J * FF], scores[J * J];
        float feat[J * 208], bones[NB * 2 * D], raw[NB * 2];
    };
    std::vector<std::unique_ptr<Work>> work;

    void load_block(const Loader& L, Block& b, const std::string& p) {
        b.n1w = L.vec(p + ".norm1.weight", D);
        b.n1b = L.vec(p + ".norm1.bias", D);
        b.n2w = L.vec(p + ".norm2.weight", D);
        b.n2b = L.vec(p + ".norm2.bias", D);
        L.linear_cat(b.qkv, {p + ".q_proj", p + ".k_proj", p + ".v_proj"}, D, {D, D, D});
        L.linear(b.chan, p + ".chan_proj", D, D);
        L.linear(b.ffn0, p + ".ffn.0", D, FF);
        L.linear(b.ffn2, p + ".ffn.2", FF, D);
    }

    // v14_head._LeanJointBlock on x [J][D], in place.
    void lean_block(const Block& b, float* x, Work& w) const {
        for (int r = 0; r < J; ++r) layer_norm(x + r * D, b.n1w.data(), b.n1b.data(), w.h + r * D, D);
        v12::linear(b.qkv, w.h, J, D, w.qkv, 3 * D, Act::None, false, nullptr);
        const float scale = float(1.0 / std::sqrt(double(D)));
        for (int i = 0; i < J; ++i) {
            const float* q = w.qkv + i * 3 * D;
            float* sr = w.scores + i * J;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < J; ++j) {
                sr[j] = dot(q, w.qkv + j * 3 * D + D, D) * scale;
                mx = std::max(mx, sr[j]);
            }
            float s = 0.f;
            for (int j = 0; j < J; ++j) sr[j] = std::exp(sr[j] - mx), s += sr[j];
            const float inv = 1.f / s;
            for (int j = 0; j < J; ++j) sr[j] *= inv;
        }
        for (int i = 0; i < J; ++i) {
            float* o = w.av + i * D;
            const float* sr = w.scores + i * J;
            for (int d = 0; d < D; ++d) o[d] = 0.f;
            for (int j = 0; j < J; ++j) {
                const float a = sr[j];
                const float* v = w.qkv + j * 3 * D + 2 * D;
                int d = 0;
#if V14_NEON
                const float32x4_t a4 = vdupq_n_f32(a);
                for (; d + 4 <= D; d += 4) vst1q_f32(o + d, vfmaq_f32(vld1q_f32(o + d), a4, vld1q_f32(v + d)));
#endif
                for (; d < D; ++d) o[d] += a * v[d];
            }
        }
        v12::linear(b.chan, w.av, J, D, x, D, Act::None, true, nullptr);
        for (int r = 0; r < J; ++r) layer_norm(x + r * D, b.n2w.data(), b.n2b.data(), w.h + r * D, D);
        v12::linear(b.ffn0, w.h, J, D, w.ff, FF, Act::Gelu, false, nullptr);
        v12::linear(b.ffn2, w.ff, J, FF, x, D, Act::None, true, nullptr);
    }

    // v12_decode.bound_angles in place on [15][2].
    void bound(float (*a)[2]) const {
        for (int b = 0; b < NB; ++b) {
            const float* r = rom.data() + 4 * b;
            a[b][0] = (r[0] + softplus_beta(a[b][0] - r[0], 20.f)) - softplus_beta(a[b][0] - r[1], 20.f);
            a[b][1] = (r[2] + softplus_beta(a[b][1] - r[2], 20.f)) - softplus_beta(a[b][1] - r[3], 20.f);
        }
    }

    // angle head on [tok[bone_a], tok[bone_b]] -> raw [15][2].
    void bone_head(const Linear& L, const float* tok, Work& w) const {
        for (int b = 0; b < NB; ++b) {
            std::memcpy(w.bones + b * 2 * D, tok + kBoneA[b] * D, D * sizeof(float));
            std::memcpy(w.bones + b * 2 * D + D, tok + kBoneB[b] * D, D * sizeof(float));
        }
        v12::linear(L, w.bones, NB, 2 * D, w.raw, 2, Act::None, false, nullptr);
    }

    void run_hand(int n, const V14HeadsInputs& in, V14HeadsOutputs& out, Work& w) const;
};

void V14Heads::Impl::run_hand(int n, const V14HeadsInputs& in, V14HeadsOutputs& out, Work& w) const {
    const int hwn = hh * hw, pwn = ph * pw;
    const float sv = in.second_valid[n];
    const float vj = sv;
    const float* geo = in.geometry + size_t(n) * 8;
    const Geom g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5], size};
    const float* hmv[2] = {in.hm_disp + size_t(2 * n) * 2 * J * hwn, in.hm_disp + size_t(2 * n + 1) * 2 * J * hwn};
    const float* sfv[2] = {in.s_feat + size_t(2 * n) * sc * hwn, in.s_feat + size_t(2 * n + 1) * sc * hwn};
    const float* pov[2] = {in.pose8 + size_t(2 * n) * pc * pwn, in.pose8 + size_t(2 * n + 1) * pc * pwn};
    const float* f16v[2] = {in.f16_pool + size_t(2 * n) * c4, in.f16_pool + size_t(2 * n + 1) * c4};
    const float* satv[2] = {in.sat4 + size_t(2 * n) * hwn, in.sat4 + size_t(2 * n + 1) * hwn};
    const float vscale[2] = {1.f, sv};  // cpu_features_v10: view 1 maps are multiplied by second_valid

    // ---- cpu_features_v10
    float geom_feat[10];
    crop_geometry_features(geo, sv, size, geom_feat);
    std::vector<float> d2_vis(c4), d2(c4), g1(c4);
    for (int k = 0; k < c4; ++k) {
        g1[k] = f16v[1][k] * sv;
        d2_vis[k] = std::max(0.5f * (f16v[0][k] + g1[k] * sv) + valid_embed[k] * sv, 0.f);
    }
    {
        float hid[64];
        v12::linear(geom_d2_0, geom_feat, 1, 10, hid, 64, Act::Relu, false, nullptr);
        v12::linear(geom_d2_2, hid, 1, 64, d2.data(), c4, Act::None, false, nullptr);
        for (int k = 0; k < c4; ++k) d2[k] = d2_vis[k] + d2[k];
    }

    // ---- 1. local 7x7 soft-argmax per view and joint
    for (int v = 0; v < 2; ++v)
        for (int j = 0; j < J; ++j)
            soft_argmax(hmv[v] + size_t(j) * hwn, hmv[v] + size_t(J + j) * hwn, vscale[v], temperature, hh, hw, w.sa,
                        w.pk[v][j]);

    float f_j[2][J][32];
    float conf[2][J], ent[2][J], sat[2][J], kp[2][J][2], dd[2][J];
    for (int v = 0; v < 2; ++v) {
        const float m = v ? vj : 1.f;
        for (int j = 0; j < J; ++j) {
            const Peak& p = w.pk[v][j];
            kp[v][j][0] = p.u, kp[v][j][1] = p.v, dd[v][j] = p.disp;
            conf[v][j] = p.conf * m;
            ent[v][j] = p.ent * m;
            // view 1: sat_map1 = sat4[:,1] * valid and pose1 = pose8[:,1] * valid, the pooled values times vj again
            sat[v][j] = window_dot(p, satv[v], hw) * (m * m);
            window_pool_features(p, pov[v], pc, ph, pw, m * m, f_j[v][j]);
        }
    }

    // ---- 2. per-joint view visibility logits + soft stereo fusion
    float vis_j[2][J];
    for (int v = 0; v < 2; ++v) {
        for (int j = 0; j < J; ++j) {
            float* r = w.feat + j * 40;
            std::memcpy(r, f_j[v][j], pc * sizeof(float));
            r[pc] = conf[v][j], r[pc + 1] = ent[v][j], r[pc + 2] = sat[v][j];
        }
        v12::linear(v ? vis1_j : vis0_j, w.feat, J, 40, vis_j[v], 1, Act::None, false, nullptr);
    }
    const float half_div = float(kDisparityDivisor) / 2.f;
    float kp_epi[J][2], disp_epi[J];
    float hyp_w[J][3];
    {
        float hyp_logit[J * 3];
        for (int j = 0; j < J; ++j) {
            kp_epi[j][0] = kp[0][j][0];
            kp_epi[j][1] = 0.5f * (kp[0][j][1] + kp[1][j][1]);
            disp_epi[j] = clampf((kp[0][j][0] - kp[1][j][0]) * half_div, -1.f, 1.f);
            const float v_err = std::fabs(kp[0][j][1] - kp[1][j][1]) * vj;
            const float d_err = std::fabs(disp_epi[j] - 0.5f * (dd[0][j] + dd[1][j])) * vj;
            float* r = w.feat + j * 72;
            std::memcpy(r, f_j[0][j], pc * sizeof(float));
            std::memcpy(r + pc, f_j[1][j], pc * sizeof(float));
            const float gi[8] = {conf[0][j], conf[1][j], ent[0][j], ent[1][j], sat[0][j], sat[1][j], v_err, d_err};
            std::memcpy(r + 2 * pc, gi, sizeof(gi));
        }
        float hid[J * 48];
        v12::linear(hyp_0, w.feat, J, 72, hid, 48, Act::Gelu, false, nullptr);
        v12::linear(hyp_2, hid, J, 48, hyp_logit, 3, Act::None, false, nullptr);
        for (int j = 0; j < J; ++j) {
            if (sv > 0.5f) {
                const float* l = hyp_logit + 3 * j;
                const float mx = std::max(l[0], std::max(l[1], l[2]));
                const float e0 = std::exp(l[0] - mx), e1 = std::exp(l[1] - mx), e2 = std::exp(l[2] - mx);
                const float inv = 1.f / ((e0 + e1) + e2);
                hyp_w[j][0] = e0 * inv, hyp_w[j][1] = e1 * inv, hyp_w[j][2] = e2 * inv;
            } else {
                hyp_w[j][0] = 0.f, hyp_w[j][1] = 1.f, hyp_w[j][2] = 0.f;
            }
        }
    }
    float hm3[J][3], kp_hm[J][2], disp_hm[J], hm_rel[J][3];
    for (int j = 0; j < J; ++j) {
        float pe[3], p0[3], p1[3];
        decode_point(g, kp_epi[j][0], kp_epi[j][1], disp_epi[j], pe);
        decode_point(g, kp[0][j][0], kp[0][j][1], dd[0][j], p0);
        decode_point(g, kp[1][j][0] + dd[1][j] / half_div, kp[1][j][1], dd[1][j], p1);
        for (int k = 0; k < 3; ++k) hm3[j][k] = (hyp_w[j][0] * pe[k] + hyp_w[j][1] * p0[k]) + hyp_w[j][2] * p1[k];
        encode_point(g, hm3[j], kp_hm[j], &disp_hm[j]);
    }
    for (int j = 0; j < J; ++j)
        for (int k = 0; k < 3; ++k) hm_rel[j][k] = clampf((hm3[j][k] - hm3[ROOT][k]) / palm_scale, -5.f, 5.f);

    // ---- visibility / scale / profile (pooled heads)
    {
        float hid[64];
        v12::linear(vis_0, f16v[0], 1, c4, hid, 64, Act::Relu, false, nullptr);
        if (out.visibility_logit)
            v12::linear(vis_2, hid, 1, 64, out.visibility_logit + size_t(n) * J, J, Act::None, false, nullptr);
    }
    float profile[33];
    {
        std::vector<float> scale_in(c4 + 10 + 3 * J + 3 * J);
        float* p = scale_in.data();
        std::memcpy(p, d2.data(), c4 * sizeof(float));
        p += c4;
        std::memcpy(p, geom_feat, sizeof(geom_feat));
        p += 10;
        for (int j = 0; j < J; ++j) *p++ = kp_hm[j][0], *p++ = kp_hm[j][1];
        for (int j = 0; j < J; ++j) *p++ = disp_hm[j];
        for (int j = 0; j < J; ++j) *p++ = hm_rel[j][0], *p++ = hm_rel[j][1], *p++ = hm_rel[j][2];
        float hid[128], sc_raw, delta[33];
        v12::linear(sp_0, scale_in.data(), 1, int(scale_in.size()), hid, 128, Act::Relu, false, nullptr);
        v12::linear(scale_2, hid, 1, 64, &sc_raw, 1, Act::None, false, nullptr);
        v12::linear(prof_2, hid + 64, 1, 64, delta, 33, Act::None, false, nullptr);
        const float scale = 1.f + 0.25f * std::tanh(sc_raw);
        for (int i = 0; i < 33; ++i) profile[i] = (mean_profile[i] * scale) * (1.f + 0.2f * std::tanh(delta[i]));
    }
    {
        float hid[128], o;
        v12::linear(se_0, d2_vis.data(), 1, c4, hid, 128, Act::Relu, false, nullptr);
        if (out.correct_side_logit) {
            if (has_side) v12::linear(side_2, hid, 1, 64, &o, 1, Act::None, false, nullptr);
            else o = 10.f;
            out.correct_side_logit[n] = o;
        }
        if (out.hand_existence_logit) {
            if (has_exist) v12::linear(exist_2, hid + 64, 1, 64, &o, 1, Act::None, false, nullptr);
            else o = 10.f;
            out.hand_existence_logit[n] = o;
        }
    }

    // ---- 3. stage-0 tokens + 2 lean attention blocks
    {
        for (int j = 0; j < J; ++j) {
            float* r = w.feat + j * 72;
            std::memcpy(r, f_j[0][j], pc * sizeof(float));
            std::memcpy(r + pc, f_j[1][j], pc * sizeof(float));
            const float t8[8] = {kp_hm[j][0], kp_hm[j][1], disp_hm[j], hm_rel[j][0], hm_rel[j][1], hm_rel[j][2],
                                 conf[0][j], conf[1][j]};
            std::memcpy(r + 2 * pc, t8, sizeof(t8));
        }
        v12::linear(tok_proj, w.feat, J, 72, w.tok, D, Act::None, false, nullptr);
        float gp[D], pp[D], prof_n[33];
        v12::linear(geom_proj, geom_feat, 1, 10, gp, D, Act::None, false, nullptr);
        for (int i = 0; i < 33; ++i) prof_n[i] = profile[i] / palm_scale;
        v12::linear(prof_proj, prof_n, 1, 33, pp, D, Act::None, false, nullptr);
        for (int j = 0; j < J; ++j)
            for (int d = 0; d < D; ++d) {
                float& t = w.tok[j * D + d];
                t = ((t + joint_embed[j * D + d]) + gp[d]) + pp[d];
            }
        for (int b = 0; b < 2; ++b) lean_block(stage0[b], w.tok, w);
    }
    float angles[NB][2];
    bone_head(angle0, w.tok, w);
    std::memcpy(angles, w.raw, sizeof(angles));
    bound(angles);
    float w_palm[NP], palm_abs[NP][3];
    {
        float tok_palm[NP * D];
        for (int i = 0; i < NP; ++i) std::memcpy(tok_palm + i * D, w.tok + kPalm[i] * D, D * sizeof(float));
        float wl[NP], pr[NP * 3];
        v12::linear(palm_w, tok_palm, NP, D, wl, 1, Act::None, false, nullptr);
        v12::linear(palm_res, tok_palm, NP, D, pr, 3, Act::None, false, nullptr);
        float mx = wl[0];
        for (int i = 1; i < NP; ++i) mx = std::max(mx, wl[i]);
        float s = 0.f;
        for (int i = 0; i < NP; ++i) w_palm[i] = std::exp(wl[i] - mx), s += w_palm[i];
        const float inv = 1.f / s;
        for (int i = 0; i < NP; ++i) w_palm[i] *= inv;
        float anchor[3] = {0, 0, 0};
        for (int i = 0; i < NP; ++i)
            for (int k = 0; k < 3; ++k) anchor[k] += hm3[kPalm[i]][k];
        for (int k = 0; k < 3; ++k) anchor[k] /= float(NP);
        for (int i = 0; i < NP; ++i)
            for (int k = 0; k < 3; ++k) {
                const float off = clampf(hm3[kPalm[i]][k] - anchor[k], -0.2f, 0.2f);
                const float res = 0.15f * std::tanh(pr[i * 3 + k]);
                palm_abs[i][k] = ((anchor[k] + (1.f - g_hm) * (init_palm[i * 3 + k] * palm_scale)) + g_hm * off) + res;
            }
    }
    float local[J][3], joints[J][3];
    forward_kinematics(profile, angles, local);
    procrustes_place(local, palm_abs, w_palm, joints);

    // ---- 4. 2-iteration separable bilinear refinement
    for (int it = 0; it < 2; ++it) {
        const Step& st = steps[it];
        for (int j = 0; j < J; ++j) {
            float kp0p[2], dp;
            encode_point(g, joints[j], kp0p, &dp);
            const float kp1p[2] = {kp0p[0] - dp / half_div, kp0p[1]};
            float* r = w.feat + j * 208;
            std::memcpy(r, w.tok + j * D, D * sizeof(float));
            float* q = r + D;
            bilinear_sample(pov[0], pc, ph, pw, kp0p[0], kp0p[1], 1.f, q);
            bilinear_sample(pov[1], pc, ph, pw, kp1p[0], kp1p[1], vj * vj, q + pc);
            bilinear_sample(sfv[0], sc, hh, hw, kp0p[0], kp0p[1], 1.f, q + 2 * pc);
            bilinear_sample(sfv[1], sc, hh, hw, kp1p[0], kp1p[1], vj * vj, q + 2 * pc + sc);
            q += 2 * pc + 2 * sc;
            float rel = 0.f;
            for (int k = 0; k < 3; ++k) {
                const float dlt = joints[j][k] - joints[ROOT][k];
                rel += dlt * dlt;
            }
            rel = clampf(std::sqrt(rel) / palm_scale, 0.f, 5.f);
            const float ex[11] = {kp0p[0], kp0p[1], kp1p[0], kp1p[1],
                                  clampf(kp[0][j][0] - kp0p[0], -1.f, 1.f), clampf(kp[0][j][1] - kp0p[1], -1.f, 1.f),
                                  clampf(kp[1][j][0] - kp1p[0], -1.f, 1.f) * vj,
                                  clampf(kp[1][j][1] - kp1p[1], -1.f, 1.f) * vj,
                                  dp, clampf(disp_hm[j] - dp, -1.f, 1.f), rel};
            std::memcpy(q, ex, sizeof(ex));
        }
        v12::linear(st.in_proj, w.feat, J, 208, w.h, D, Act::None, false, nullptr);
        for (int j = 0; j < J; ++j) {
            float tmp[D];
            layer_norm(w.h + j * D, st.lnw.data(), st.lnb.data(), tmp, D);
            v12::gelu_inplace(tmp, D);
            for (int d = 0; d < D; ++d) w.tok[j * D + d] += tmp[d];
        }
        lean_block(st.blk, w.tok, w);
        bone_head(st.angle, w.tok, w);
        const float step = it == 0 ? 0.4f : 0.2f;
        for (int b = 0; b < NB; ++b)
            for (int k = 0; k < 2; ++k) angles[b][k] = angles[b][k] + step * std::tanh(w.raw[b * 2 + k]);
        bound(angles);
        float tok_palm[NP * D], pd[NP * 3];
        for (int i = 0; i < NP; ++i) std::memcpy(tok_palm + i * D, w.tok + kPalm[i] * D, D * sizeof(float));
        v12::linear(st.palm, tok_palm, NP, D, pd, 3, Act::None, false, nullptr);
        for (int i = 0; i < NP; ++i)
            for (int k = 0; k < 3; ++k) palm_abs[i][k] = palm_abs[i][k] + 0.03f * std::tanh(pd[i * 3 + k]);
        forward_kinematics(profile, angles, local);
        procrustes_place(local, palm_abs, w_palm, joints);
    }

    // ---- 5. supervised per-joint FK-vs-HM fusion gate
    float gate_logit[J];
    float cons[J];
    {
        for (int j = 0; j < J; ++j) {
            float c = 0.f;
            for (int k = 0; k < 3; ++k) {
                const float dlt = hm3[j][k] - joints[j][k];
                c += dlt * dlt;
            }
            cons[j] = clampf(std::sqrt(c) / palm_scale, 0.f, 5.f);
            float* r = w.feat + j * 104;
            std::memcpy(r, w.tok + j * D, D * sizeof(float));
            const float ex[6] = {conf[0][j], conf[1][j], sigmoidf(vis_j[0][j]), sigmoidf(vis_j[1][j]), cons[j], vj};
            std::memcpy(r + D, ex, sizeof(ex));
        }
        float hid[J * 32];
        v12::linear(fuse_0, w.feat, J, 104, hid, 32, Act::Gelu, false, nullptr);
        v12::linear(fuse_2, hid, J, 32, gate_logit, 1, Act::None, false, nullptr);
    }
    for (int j = 0; j < J; ++j) {
        const float r0 = clampf(sigmoidf(vis_j[0][j]) * (1.f - clampf(sat[0][j], 0.f, 1.f)) *
                                    (1.f - clampf(ent[0][j], 0.f, 1.f)), 0.f, 1.f);
        const float r1 = clampf(sigmoidf(vis_j[1][j]) * (1.f - clampf(sat[1][j], 0.f, 1.f)) *
                                    (1.f - clampf(ent[1][j], 0.f, 1.f)) * vj, 0.f, 1.f);
        const float rel = std::max(r0, r1);
        const float alpha = rel * (gate_floor + (1.f - gate_floor) * sigmoidf(gate_logit[j]));
        float ja[3];
        for (int k = 0; k < 3; ++k) {
            const float res = clampf(hm3[j][k] - joints[j][k], -0.04f, 0.04f);
            ja[k] = joints[j][k] + alpha * res;
        }
        float kpo[2], dpo;
        encode_point(g, ja, kpo, &dpo);
        if (out.keypoints) out.keypoints[(size_t(n) * J + j) * 2] = kpo[0], out.keypoints[(size_t(n) * J + j) * 2 + 1] = kpo[1];
        if (out.disparity) out.disparity[size_t(n) * J + j] = dpo;
        if (out.keypoints_hm)
            out.keypoints_hm[(size_t(n) * J + j) * 2] = kp_hm[j][0], out.keypoints_hm[(size_t(n) * J + j) * 2 + 1] = kp_hm[j][1];
        if (out.disparity_hm) out.disparity_hm[size_t(n) * J + j] = disp_hm[j];
    }
}

// =========================================================================================== public

V14Heads::V14Heads(const std::string& weights_path, int threads) : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    Loader L{read_v14w(weights_path)};
    const auto cfg = L.vec("cfg", 8);
    m.size = int(cfg[0]), m.hh = int(cfg[1]), m.hw = int(cfg[2]), m.ph = int(cfg[3]), m.pw = int(cfg[4]);
    m.sc = int(cfg[5]), m.pc = int(cfg[6]), m.c4 = int(cfg[7]);
    if (m.hh * m.hw > kMaxMap || m.hh > 64 || m.hw > 64 || m.ph * 2 != m.hh || m.pw * 2 != m.hw || m.pc != 32)
        throw std::runtime_error("V14Heads: unsupported map sizes in " + weights_path);
    const auto cf = L.vec("cfg_f", 4);
    m.temperature = cf[0], m.g_hm = cf[1], m.gate_floor = cf[2], m.palm_scale = cf[3];
    const auto fl = L.vec("flags", 2);
    m.has_exist = fl[0] > 0.5f, m.has_side = fl[1] > 0.5f;
    m.mean_profile = L.vec("mean_profile", 33);
    m.init_palm = L.vec("init_palm", 18);
    m.rom = L.vec("rom_rad", 60);
    m.valid_embed = L.vec("valid_embed", size_t(m.c4));
    m.joint_embed = L.vec("v14_joint_embed", size_t(J) * D);
    const int pc = m.pc, sc = m.sc, c4 = m.c4;
    L.linear(m.geom_d2_0, "geom_to_d2.0", 10, 64);
    L.linear(m.geom_d2_2, "geom_to_d2.2", 64, c4);
    L.linear(m.vis_0, "visibility_head.0", c4, 64);
    L.linear(m.vis_2, "visibility_head.2", 64, J);
    const int scale_in = c4 + 10 + 6 * J;
    L.linear_cat(m.sp_0, {"scale_mlp.0", "profile_delta_mlp.0"}, scale_in, {64, 64});
    L.linear(m.scale_2, "scale_mlp.2", 64, 1);
    L.linear(m.prof_2, "profile_delta_mlp.2", 64, 33);
    {
        // side_head.0 and exist_head.0 share the input (d2_vis): one GEMM. A missing head gets zero weights.
        std::vector<float> wv(size_t(128) * c4, 0.f), bv(128, 0.f);
        if (m.has_side) {
            const auto& w0 = L.get("side_head.0.weight", size_t(64) * c4).data;
            std::copy(w0.begin(), w0.end(), wv.begin());
            const auto& b0 = L.get("side_head.0.bias", 64).data;
            std::copy(b0.begin(), b0.end(), bv.begin());
            L.linear(m.side_2, "side_head.2", 64, 1);
        }
        if (m.has_exist) {
            const auto& w1 = L.get("exist_head.0.weight", size_t(64) * c4).data;
            std::copy(w1.begin(), w1.end(), wv.begin() + size_t(64) * c4);
            const auto& b1 = L.get("exist_head.0.bias", 64).data;
            std::copy(b1.begin(), b1.end(), bv.begin() + 64);
            L.linear(m.exist_2, "exist_head.2", 64, 1);
        }
        m.se_0.pack(wv.data(), bv.data(), 128, c4, v12::Precision::F32);
    }
    L.linear(m.hyp_0, "v14_hyp_gate.0", 2 * pc + 8, 48);
    L.linear(m.hyp_2, "v14_hyp_gate.2", 48, 3);
    // Row strides of the feature buffers (40 / 208 / 104 floats) are wider than the inputs: GEMMs use ldx.
    L.linear(m.vis0_j, "v14_vis0_head", pc + 3, 1);
    L.linear(m.vis1_j, "v14_vis1_head", pc + 3, 1);
    L.linear(m.tok_proj, "v14_tok_proj", 2 * pc + 8, D);
    L.linear(m.geom_proj, "v14_geom_proj", 10, D);
    L.linear(m.prof_proj, "v14_prof_proj", 33, D);
    for (int b = 0; b < 2; ++b) m.load_block(L, m.stage0[b], "v14_stage0_blocks." + std::to_string(b));
    L.linear(m.angle0, "v14_angle_head0", 2 * D, 2);
    L.linear(m.palm_w, "v14_palm_w_head", D, 1);
    L.linear(m.palm_res, "v14_palm_res_head", D, 3);
    const int in_dim = D + 2 * pc + 2 * sc + 11;
    if (in_dim > 208) throw std::runtime_error("V14Heads: refine input too wide");
    for (int i = 0; i < 2; ++i) {
        const std::string p = "v14_refine_steps." + std::to_string(i);
        L.linear(m.steps[i].in_proj, p + ".in_proj.0", in_dim, D);
        m.steps[i].lnw = L.vec(p + ".in_proj.1.weight", D);
        m.steps[i].lnb = L.vec(p + ".in_proj.1.bias", D);
        m.load_block(L, m.steps[i].blk, p + ".block");
        L.linear(m.steps[i].angle, p + ".angle_head", 2 * D, 2);
        L.linear(m.steps[i].palm, p + ".palm_head", D, 3);
    }
    L.linear(m.fuse_0, "v14_fuse_gate.0", D + 6, 32);
    L.linear(m.fuse_2, "v14_fuse_gate.2", 32, 1);
    threads = std::max(1, threads);
    m.pool = std::make_unique<Workers>(threads - 1);
    for (int i = 0; i < threads; ++i) m.work.push_back(std::make_unique<Impl::Work>());
}

V14Heads::~V14Heads() = default;

bool V14Heads::has_existence() const { return impl_->has_exist; }
bool V14Heads::has_side() const { return impl_->has_side; }
int V14Heads::hm_h() const { return impl_->hh; }
int V14Heads::hm_w() const { return impl_->hw; }

void V14Heads::run(int N, const V14HeadsInputs& in, V14HeadsOutputs& out) {
    Impl& m = *impl_;
    if (N <= 0) return;
    const int nw = std::min(N, m.pool->size());
    if (nw <= 1) {
        for (int n = 0; n < N; ++n) m.run_hand(n, in, out, *m.work[0]);
        return;
    }
    // Hand n always runs on work slot n % nw: results do not depend on the thread count.
    m.pool->run(nw, [&](int slot) {
        for (int n = slot; n < N; n += nw) m.run_hand(n, in, out, *m.work[slot]);
    });
}

}  // namespace nirhands
