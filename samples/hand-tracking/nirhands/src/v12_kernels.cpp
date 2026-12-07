#include "v12_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define V12_NEON 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define V12_FP16 1
#endif
#endif

namespace nirhands::v12 {

namespace {

constexpr int kPanel = 16;
constexpr int kF16Block = 32;  // fp16 FMA steps between fp32 flushes

// Eigen's rational erf approximation (|err| ~ 1e-7 on [-4, 4], saturates outside).
constexpr float kErfA[] = {-1.60960333262415e-02f, -2.95459980854025e-03f, -7.34990630326855e-04f,
                           -5.69250639462346e-05f, -2.10102402082508e-06f, 2.77068142495902e-08f,
                           -2.72614225801306e-10f};
constexpr float kErfB[] = {-1.42647390514189e-02f, -7.37332916720468e-03f, -1.68282697438203e-03f,
                           -2.13374055278905e-04f, -1.45660718464996e-05f};

#if V12_NEON
inline float32x4_t erf4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-4.f)), vdupq_n_f32(4.f));
    const float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(kErfA[5]), x2, vdupq_n_f32(kErfA[6]));
    p = vfmaq_f32(vdupq_n_f32(kErfA[4]), x2, p);
    p = vfmaq_f32(vdupq_n_f32(kErfA[3]), x2, p);
    p = vfmaq_f32(vdupq_n_f32(kErfA[2]), x2, p);
    p = vfmaq_f32(vdupq_n_f32(kErfA[1]), x2, p);
    p = vfmaq_f32(vdupq_n_f32(kErfA[0]), x2, p);
    p = vmulq_f32(x, p);
    float32x4_t q = vfmaq_f32(vdupq_n_f32(kErfB[3]), x2, vdupq_n_f32(kErfB[4]));
    q = vfmaq_f32(vdupq_n_f32(kErfB[2]), x2, q);
    q = vfmaq_f32(vdupq_n_f32(kErfB[1]), x2, q);
    q = vfmaq_f32(vdupq_n_f32(kErfB[0]), x2, q);
    return vdivq_f32(p, q);
}

inline float32x4_t gelu4(float32x4_t x) {
    const float32x4_t e = erf4(vmulq_f32(x, vdupq_n_f32(0.70710678118654752f)));
    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), x), vaddq_f32(vdupq_n_f32(1.f), e));
}

// Cephes expf: ~1 ulp; exactly 0 below -87.3 (as the denormal-free reference).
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

// Cephes logf for positive normal x: ~1 ulp.
inline float32x4_t log4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(1.17549435e-38f));
    const int32x4_t xi = vreinterpretq_s32_f32(x);
    float32x4_t e = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(126)));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f000000)));
    const uint32x4_t small = vcltq_f32(m, vdupq_n_f32(0.707106781186547524f));
    const float32x4_t tmp = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(m), small));
    m = vsubq_f32(m, vdupq_n_f32(1.f));
    e = vsubq_f32(e, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vdupq_n_f32(1.f)), small)));
    m = vaddq_f32(m, tmp);
    const float32x4_t z = vmulq_f32(m, m);
    float32x4_t y = vdupq_n_f32(7.0376836292E-2f);
    y = vfmaq_f32(vdupq_n_f32(-1.1514610310E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.1676998740E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.2420140846E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.4249322787E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.6668057665E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(2.0000714765E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-2.4999993993E-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(3.3333331174E-1f), y, m);
    y = vmulq_f32(vmulq_f32(y, m), z);
    y = vfmaq_f32(y, e, vdupq_n_f32(-2.12194440e-4f));
    y = vfmsq_f32(y, z, vdupq_n_f32(0.5f));
    return vfmaq_f32(vaddq_f32(m, y), e, vdupq_n_f32(0.693359375f));
}

template <int R>
inline void epilogue(float32x4_t (&c)[R][4], const float* bias, int cols, float* y, int ldy, Act act, bool accumulate) {
    for (int r = 0; r < R; ++r) {
        alignas(16) float tmp[kPanel];
        for (int j = 0; j < 4; ++j) {
            float32x4_t v = c[r][j];
            if (bias) v = vaddq_f32(v, vld1q_f32(bias + 4 * j));
            if (act == Act::Relu) v = vmaxq_f32(v, vdupq_n_f32(0.f));
            else if (act == Act::Gelu) v = gelu4(v);
            vst1q_f32(tmp + 4 * j, v);
        }
        float* yr = y + size_t(r) * ldy;
        if (cols == kPanel) {
            for (int j = 0; j < 4; ++j) {
                float32x4_t v = vld1q_f32(tmp + 4 * j);
                if (accumulate) v = vaddq_f32(v, vld1q_f32(yr + 4 * j));
                vst1q_f32(yr + 4 * j, v);
            }
        } else {
            for (int j = 0; j < cols; ++j) yr[j] = accumulate ? yr[j] + tmp[j] : tmp[j];
        }
    }
}

#define V12_LANE_STEP(KK)                                                                       \
    {                                                                                           \
        const float* w = wp + size_t(k + KK) * kPanel;                                          \
        const float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8),      \
                          w3 = vld1q_f32(w + 12);                                               \
        for (int r = 0; r < R; ++r) {                                                           \
            c[r][0] = vfmaq_laneq_f32(c[r][0], w0, a[r], KK);                                   \
            c[r][1] = vfmaq_laneq_f32(c[r][1], w1, a[r], KK);                                   \
            c[r][2] = vfmaq_laneq_f32(c[r][2], w2, a[r], KK);                                   \
            c[r][3] = vfmaq_laneq_f32(c[r][3], w3, a[r], KK);                                   \
        }                                                                                       \
    }

template <int R>
void tile_f32(const float* x, int ldx, int K, const float* wp, const float* bias, int cols, float* y, int ldy, Act act,
              bool accumulate) {
    float32x4_t c[R][4];
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.f);
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t a[R];
        for (int r = 0; r < R; ++r) a[r] = vld1q_f32(x + size_t(r) * ldx + k);
        V12_LANE_STEP(0)
        V12_LANE_STEP(1)
        V12_LANE_STEP(2)
        V12_LANE_STEP(3)
    }
    for (; k < K; ++k) {
        const float* w = wp + size_t(k) * kPanel;
        const float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
        for (int r = 0; r < R; ++r) {
            const float32x4_t a = vdupq_n_f32(x[size_t(r) * ldx + k]);
            c[r][0] = vfmaq_f32(c[r][0], w0, a);
            c[r][1] = vfmaq_f32(c[r][1], w1, a);
            c[r][2] = vfmaq_f32(c[r][2], w2, a);
            c[r][3] = vfmaq_f32(c[r][3], w3, a);
        }
    }
    epilogue<R>(c, bias, cols, y, ldy, act, accumulate);
}
#undef V12_LANE_STEP

#if V12_FP16
#define V12_LANE16(KK)                                                                          \
    {                                                                                           \
        const float16_t* w = wp + size_t(k + KK) * kPanel;                                      \
        const float16x8_t w0 = vld1q_f16(w), w1 = vld1q_f16(w + 8);                             \
        for (int r = 0; r < R; ++r) {                                                           \
            h[r][0] = vfmaq_laneq_f16(h[r][0], w0, a[r], KK);                                   \
            h[r][1] = vfmaq_laneq_f16(h[r][1], w1, a[r], KK);                                   \
        }                                                                                       \
    }

template <int R>
void tile_f16(const float16_t* x, int K, const float16_t* wp, const float* bias, int cols, float* y, int ldy, Act act,
              bool accumulate) {
    float32x4_t c[R][4];
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.f);
    for (int k0 = 0; k0 < K; k0 += kF16Block) {
        const int k1 = std::min(K, k0 + kF16Block);
        float16x8_t h[R][2];
        for (int r = 0; r < R; ++r) h[r][0] = h[r][1] = vdupq_n_f16(0);
        int k = k0;
        for (; k + 8 <= k1; k += 8) {
            float16x8_t a[R];
            for (int r = 0; r < R; ++r) a[r] = vld1q_f16(x + size_t(r) * K + k);
            V12_LANE16(0) V12_LANE16(1) V12_LANE16(2) V12_LANE16(3)
            V12_LANE16(4) V12_LANE16(5) V12_LANE16(6) V12_LANE16(7)
        }
        for (; k < k1; ++k) {
            const float16_t* w = wp + size_t(k) * kPanel;
            const float16x8_t w0 = vld1q_f16(w), w1 = vld1q_f16(w + 8);
            for (int r = 0; r < R; ++r) {
                const float16x8_t a = vdupq_n_f16(x[size_t(r) * K + k]);
                h[r][0] = vfmaq_f16(h[r][0], w0, a);
                h[r][1] = vfmaq_f16(h[r][1], w1, a);
            }
        }
        for (int r = 0; r < R; ++r) {
            c[r][0] = vaddq_f32(c[r][0], vcvt_f32_f16(vget_low_f16(h[r][0])));
            c[r][1] = vaddq_f32(c[r][1], vcvt_high_f32_f16(h[r][0]));
            c[r][2] = vaddq_f32(c[r][2], vcvt_f32_f16(vget_low_f16(h[r][1])));
            c[r][3] = vaddq_f32(c[r][3], vcvt_high_f32_f16(h[r][1]));
        }
    }
    epilogue<R>(c, bias, cols, y, ldy, act, accumulate);
}
#undef V12_LANE16
#endif  // V12_FP16
#endif  // V12_NEON

inline float gelu1(float x) { return 0.5f * x * (1.f + erf_approx(x * 0.70710678118654752f)); }

[[maybe_unused]] void linear_scalar(const Linear& L, const float* x, int m, int ldx, float* y, int ldy, Act act, bool accumulate) {
    const float* bias = L.bias.empty() ? nullptr : L.bias.data();
    for (int r = 0; r < m; ++r) {
        const float* xr = x + size_t(r) * ldx;
        for (int o = 0; o < L.out; ++o) {
            const float* wp = L.w32.data() + size_t(o / kPanel) * L.in * kPanel + (o % kPanel);
            float s = bias ? bias[o] : 0.f;
            for (int k = 0; k < L.in; ++k) s += xr[k] * wp[size_t(k) * kPanel];
            if (act == Act::Relu) s = std::max(s, 0.f);
            else if (act == Act::Gelu) s = gelu1(s);
            float& d = y[size_t(r) * ldy + o];
            d = accumulate ? d + s : s;
        }
    }
}

}  // namespace

float erf_approx(float x) {
    x = std::min(std::max(x, -4.f), 4.f);
    const float x2 = x * x;
    float p = std::fma(x2, kErfA[6], kErfA[5]);
    for (int i = 4; i >= 0; --i) p = std::fma(x2, p, kErfA[i]);
    p *= x;
    float q = std::fma(x2, kErfB[4], kErfB[3]);
    for (int i = 2; i >= 0; --i) q = std::fma(x2, q, kErfB[i]);
    return p / q;
}

void Linear::pack(const float* weight, const float* b, int out_features, int in_features, Precision p) {
    in = in_features;
    out = out_features;
    prec = p;
    const int np = panels();
    bias.clear();
    if (b) {  // padded to a whole panel for the vector epilogue
        bias.assign(b, b + out);
        bias.resize(size_t(np) * kPanel, 0.f);
    }
    w32.assign(size_t(np) * in * kPanel, 0.f);
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < in; ++k) w32[(size_t(o / kPanel) * in + k) * kPanel + o % kPanel] = weight[size_t(o) * in + k];
    w16.clear();
#if V12_FP16
    if (p == Precision::F16) {
        w16.resize(w32.size());
        for (size_t i = 0; i < w32.size(); ++i) {
            const float16_t h = float16_t(w32[i]);
            std::memcpy(&w16[i], &h, 2);
        }
    }
#else
    prec = Precision::F32;
#endif
}

void linear(const Linear& L, const float* x, int m, int ldx, float* y, int ldy, Act act, bool accumulate,
            uint16_t* scratch) {
#if V12_NEON
    const float* bias = L.bias.empty() ? nullptr : L.bias.data();
    const int np = L.panels();
#if V12_FP16
    if (L.prec == Precision::F16) {
        float16_t* xh = reinterpret_cast<float16_t*>(scratch);
        for (int r = 0; r < m; ++r) {
            const float* xr = x + size_t(r) * ldx;
            float16_t* hr = xh + size_t(r) * L.in;
            int k = 0;
            for (; k + 4 <= L.in; k += 4) vst1_f16(hr + k, vcvt_f16_f32(vld1q_f32(xr + k)));
            for (; k < L.in; ++k) hr[k] = float16_t(xr[k]);
        }
        const float16_t* w16 = reinterpret_cast<const float16_t*>(L.w16.data());
        for (int p = 0; p < np; ++p) {
            const float16_t* wp = w16 + size_t(p) * L.in * kPanel;
            const float* bp = bias ? bias + p * kPanel : nullptr;
            const int cols = std::min(kPanel, L.out - p * kPanel);
            float* yp = y + p * kPanel;
            int r = 0;
            for (; r + 4 <= m; r += 4)
                tile_f16<4>(xh + size_t(r) * L.in, L.in, wp, bp, cols, yp + size_t(r) * ldy, ldy, act, accumulate);
            const float16_t* xr = xh + size_t(r) * L.in;
            float* yr = yp + size_t(r) * ldy;
            switch (m - r) {
                case 3: tile_f16<3>(xr, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
                case 2: tile_f16<2>(xr, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
                case 1: tile_f16<1>(xr, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
                default: break;
            }
        }
        return;
    }
#endif
    (void)scratch;
    for (int p = 0; p < np; ++p) {
        const float* wp = L.w32.data() + size_t(p) * L.in * kPanel;
        const float* bp = bias ? bias + p * kPanel : nullptr;
        const int cols = std::min(kPanel, L.out - p * kPanel);
        float* yp = y + p * kPanel;
        // 6-row tiles (24 accumulators) for the 21-token GEMMs; the remainder in one smaller tile.
        int r = 0;
        for (; r + 6 <= m; r += 6)
            tile_f32<6>(x + size_t(r) * ldx, ldx, L.in, wp, bp, cols, yp + size_t(r) * ldy, ldy, act, accumulate);
        const float* xr = x + size_t(r) * ldx;
        float* yr = yp + size_t(r) * ldy;
        switch (m - r) {
            case 5: tile_f32<5>(xr, ldx, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
            case 4: tile_f32<4>(xr, ldx, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
            case 3: tile_f32<3>(xr, ldx, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
            case 2: tile_f32<2>(xr, ldx, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
            case 1: tile_f32<1>(xr, ldx, L.in, wp, bp, cols, yr, ldy, act, accumulate); break;
            default: break;
        }
    }
#else
    (void)scratch;
    linear_scalar(L, x, m, ldx, y, ldy, act, accumulate);
#endif
}

void gelu_inplace(float* x, size_t n) {
    size_t i = 0;
#if V12_NEON
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, gelu4(vld1q_f32(x + i)));
#endif
    for (; i < n; ++i) x[i] = gelu1(x[i]);
}

void exp_inplace(float* x, size_t n) {
    size_t i = 0;
#if V12_NEON
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, exp4(vld1q_f32(x + i)));
#endif
    for (; i < n; ++i) x[i] = std::exp(x[i]);
}

float exp_shift_sum(const float* x, float shift, float* out, size_t n) {
    size_t i = 0;
    float s = 0.f;
#if V12_NEON
    float32x4_t acc = vdupq_n_f32(0.f);
    const float32x4_t sh = vdupq_n_f32(shift);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e = exp4(vsubq_f32(vld1q_f32(x + i), sh));
        vst1q_f32(out + i, e);
        acc = vaddq_f32(acc, e);
    }
    s = vaddvq_f32(acc);
#endif
    for (; i < n; ++i) {
        out[i] = std::exp(x[i] - shift);
        s += out[i];
    }
    return s;
}

float exp_sum_dot(const float* x, float shift, size_t n, float* dot) {
    size_t i = 0;
    float s = 0.f, d = 0.f;
#if V12_NEON
    float32x4_t as = vdupq_n_f32(0.f), ad = vdupq_n_f32(0.f);
    const float32x4_t sh = vdupq_n_f32(shift);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vsubq_f32(vld1q_f32(x + i), sh);
        const float32x4_t e = exp4(v);
        as = vaddq_f32(as, e);
        ad = vfmaq_f32(ad, e, v);
    }
    s = vaddvq_f32(as);
    d = vaddvq_f32(ad);
#endif
    for (; i < n; ++i) {
        const float v = x[i] - shift;
        const float e = std::exp(v);
        s += e;
        d += e * v;
    }
    *dot = d;
    return s;
}

float plogp_sum(const float* p, float eps, size_t n) {
    size_t i = 0;
    float s = 0.f;
#if V12_NEON
    float32x4_t acc = vdupq_n_f32(0.f);
    const float32x4_t e = vdupq_n_f32(eps);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(p + i);
        acc = vfmaq_f32(acc, v, log4(vaddq_f32(v, e)));
    }
    s = vaddvq_f32(acc);
#endif
    for (; i < n; ++i) s += p[i] * std::log(p[i] + eps);
    return s;
}

float scale_max(const float* x, float t, float* z, size_t n) {
    size_t i = 0;
    float mx = -std::numeric_limits<float>::infinity();
#if V12_NEON
    float32x4_t m4 = vdupq_n_f32(mx);
    if (t == 1.f && z == x) {
        for (; i + 4 <= n; i += 4) m4 = vmaxq_f32(m4, vld1q_f32(x + i));
    } else {
        const float32x4_t tv = vdupq_n_f32(t);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t v = vmulq_f32(vld1q_f32(x + i), tv);
            vst1q_f32(z + i, v);
            m4 = vmaxq_f32(m4, v);
        }
    }
    mx = vmaxvq_f32(m4);
#endif
    for (; i < n; ++i) {
        const float v = x[i] * t;
        if (z != x) z[i] = v;
        mx = std::max(mx, v);
    }
    return mx;
}

void scale_inplace(float* x, float s, size_t n) {
    size_t i = 0;
#if V12_NEON
    const float32x4_t sv = vdupq_n_f32(s);
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sv));
#endif
    for (; i < n; ++i) x[i] *= s;
}

int nms_topk(const float* z, int h, int w, int r, int k, float* vals, int* idx, float* rowmax) {
    const float ninf = -std::numeric_limits<float>::infinity();
    // Row pass: rowmax[y][x] = max z[y][x-r .. x+r] (clipped).
    for (int y = 0; y < h; ++y) {
        const float* zr = z + size_t(y) * w;
        float* rm = rowmax + size_t(y) * w;
        int x = 0;
        for (; x < std::min(r, w); ++x) {
            float m = ninf;
            for (int d = -r; d <= r; ++d)
                if (x + d >= 0 && x + d < w) m = std::max(m, zr[x + d]);
            rm[x] = m;
        }
#if V12_NEON
        for (; x + 4 + r <= w; x += 4) {
            float32x4_t m = vld1q_f32(zr + x - r);
            for (int d = -r + 1; d <= r; ++d) m = vmaxq_f32(m, vld1q_f32(zr + x + d));
            vst1q_f32(rm + x, m);
        }
#endif
        for (; x < w; ++x) {
            float m = ninf;
            for (int d = -r; d <= r; ++d)
                if (x + d >= 0 && x + d < w) m = std::max(m, zr[x + d]);
            rm[x] = m;
        }
    }
    int found = 0;
    for (int q = 0; q < k; ++q) vals[q] = ninf, idx[q] = 0;
    auto offer = [&](float v, int id) {
        int pos = std::min(found, k);
        while (pos > 0 && v > vals[pos - 1]) --pos;
        if (pos >= k) return;
        for (int q = k - 1; q > pos; --q) vals[q] = vals[q - 1], idx[q] = idx[q - 1];
        vals[pos] = v, idx[pos] = id;
        found = std::min(found + 1, k);
    };
    // Column pass fused with the peak test and the top-k threshold.
    for (int y = 0; y < h; ++y) {
        const int ya = std::max(0, y - r), yb = std::min(h - 1, y + r);
        const float* zr = z + size_t(y) * w;
        int x = 0;
#if V12_NEON
        for (; x + 4 <= w; x += 4) {
            float32x4_t m = vld1q_f32(rowmax + size_t(ya) * w + x);
            for (int yy = ya + 1; yy <= yb; ++yy) m = vmaxq_f32(m, vld1q_f32(rowmax + size_t(yy) * w + x));
            const float32x4_t v = vld1q_f32(zr + x);
            uint32x4_t hit = vcgeq_f32(v, m);
            if (found == k) hit = vandq_u32(hit, vcgtq_f32(v, vdupq_n_f32(vals[k - 1])));
            if (vmaxvq_u32(hit) == 0) continue;
            alignas(16) float vv[4];
            alignas(16) uint32_t hh[4];
            vst1q_f32(vv, v);
            vst1q_u32(hh, hit);
            for (int l = 0; l < 4; ++l)
                if (hh[l]) offer(vv[l], y * w + x + l);
        }
#endif
        for (; x < w; ++x) {
            float m = ninf;
            for (int yy = ya; yy <= yb; ++yy) m = std::max(m, rowmax[size_t(yy) * w + x]);
            if (zr[x] >= m) offer(zr[x], y * w + x);
        }
    }
    return found;
}

}  // namespace nirhands::v12
