/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Original expf, logf, sinf and cosf in single precision with fused multiply-adds, for the guest DSP
 * images. The engine calls them once per element, where the double-precision versions in musl take
 * twice as long. fit_mathf.py derives the polynomials.
 *
 * Every step is an IEEE operation, so a host build returns the same bits as the DSP.
 * test_guest_math.c relies on that to check all 2^32 arguments. */
#include <math.h>
#include <stdint.h>

#ifdef __hexagon__
#define MADD(a, b, c) __builtin_HEXAGON_F2_sffma(a, b, c) /* a + b * c, rounded once */
#define MSUB(a, b, c) __builtin_HEXAGON_F2_sffms(a, b, c) /* a - b * c, rounded once */
#define NEAREST(x) __builtin_HEXAGON_F2_conv_sf2w(x)
#else
#define MADD(a, b, c) __builtin_fmaf(b, c, a)
#define MSUB(a, b, c) __builtin_fmaf(-(b), c, a)
#define NEAREST(x) ((int32_t)__builtin_rintf(x))
#endif

static inline uint32_t bits(float x) {
    union {
        float f;
        uint32_t u;
    } v = {x};
    return v.u;
}
static inline float from_bits(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v = {u};
    return v.f;
}

/* x = n ln2 + r with |r| <= ln2 / 2, and e^r = 1 + r + r^2 P(r) within 2^-28. */
static inline float exp_reduced(float x, int32_t *n) {
    *n = NEAREST(x * 0x1.715476p0f);
    const float k = (float)*n;
    const float r = MSUB(MSUB(x, k, 0x1.62e430p-1f), k, -0x1.05c610p-29f); /* the inner step is exact */
    const float z = r * r;
    const float a = MADD(0x1.fffffcp-2f, r, 0x1.555492p-3f), b = MADD(0x1.5558aap-5f, r, 0x1.12396ep-7f);
    return 1.0f + MADD(r, z, MADD(a, z, MADD(b, z, 0x1.6a524ep-10f)));
}
static __attribute__((noinline)) float exp_edge(float x) { /* |x| >= 87, or NaN */
    int32_t n;
    if (x != x)
        return x;
    if (x >= 0x1.62e430p6f) /* 128 ln2 */
        return INFINITY;
    if (x < -0x1.9fe368p6f) /* rounds to zero */
        return 0.0f;
    const float y = exp_reduced(x, &n);
    if (n > 0)
        return from_bits(bits(y) + ((uint32_t)n << 23));
    return from_bits(bits(y) + ((uint32_t)(n + 64) << 23)) * 0x1p-64f; /* rounds a subnormal once */
}
float expf(float x) {
    int32_t n;
    if (__builtin_expect((bits(x) & 0x7fffffffu) >= 0x42ae0000u, 0))
        return exp_edge(x);
    const float y = exp_reduced(x, &n);
    return from_bits(bits(y) + ((uint32_t)n << 23));
}

/* x = 2^k (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)), and log(1 + f) = f - f^2 / 2 + f^3 Q(f). */
static inline float log_normal(uint32_t u, int32_t k) {
    u -= 0x3f3504f3u;
    k += (int32_t)u >> 23;
    const float f = from_bits((u & 0x007fffffu) + 0x3f3504f3u) - 1.0f; /* exact */
    const float z = f * f, w = z * z, e = (float)k;
    const float a = MADD(0x1.555548p-2f, f, -0x1.000006p-2f), b = MADD(0x1.99a478p-3f, f, -0x1.555c48p-3f);
    const float c = MADD(0x1.233b62p-3f, f, -0x1.fc278ap-4f), d = MADD(0x1.e6c372p-4f, f, -0x1.de0d26p-4f);
    const float q = MADD(MADD(a, z, b), w, MADD(MADD(c, z, d), w, 0x1.147962p-4f));
    const float p = z * MADD(-0.5f, f, q);
    const float h = e * 0x1.62e400p-1f; /* exact */
    const float s = h + f, t = (h - s) + f;
    return s + (t + MADD(p, e, 0x1.7f7d1cp-20f));
}
static __attribute__((noinline)) float log_edge(float x) { /* not a positive normal number */
    if (x != x || x == INFINITY)
        return x;
    if (x == 0)
        return -INFINITY;
    if (x < 0)
        return NAN;
    return log_normal(bits(x * 0x1p23f), -23);
}
float logf(float x) {
    if (__builtin_expect(bits(x) - 0x00800000u >= 0x7f000000u, 0))
        return log_edge(x);
    return log_normal(bits(x), 0);
}

/* |x| < 2^17: x = n pi/2 + r. Each step of the reduction rounds once, so r keeps its relative accuracy
 * next to a multiple of pi/2. The quadrant selects sin(r) or cos(r) and its sign. Larger arguments use the
 * double-precision functions. */
#define TRIG_LIMIT 0x48000000u
static inline float trig(float x, uint32_t quadrant) {
    const int32_t n = NEAREST(x * 0x1.45f306p-1f);
    const float k = (float)n;
    float r = MSUB(x, k, 0x1.921fb6p0f); /* exact */
    r = MSUB(r, k, -0x1.777a5cp-25f);
    r = MSUB(r, k, -0x1.ee59dap-50f);
    const float z = r * r, w = z * z;
    const float s = MADD(r, r * z, MADD(MADD(-0x1.555544p-3f, z, 0x1.1106c6p-7f), w, -0x1.991c26p-13f));
    const float h = MSUB(1.0f, z, 0.5f);
    const float c = h + MADD(MSUB(1.0f - h, z, 0.5f), w, MADD(MADD(0x1.55554ap-5f, z, -0x1.6c0c14p-10f), w, 0x1.99de6ap-16f));
    quadrant += (uint32_t)n;
    return from_bits(bits(quadrant & 1u ? c : s) ^ (quadrant & 2u) << 30);
}
float sinf(float x) {
    const uint32_t a = bits(x) & 0x7fffffffu;
    if (__builtin_expect(a >= TRIG_LIMIT, 0))
        return (float)sin(x);
    if (__builtin_expect(a < 0x39800000u, 0)) /* below 2^-12 this is x, including -0 */
        return x;
    return trig(x, 0);
}
float cosf(float x) {
    if (__builtin_expect((bits(x) & 0x7fffffffu) >= TRIG_LIMIT, 0))
        return (float)cos(x);
    return trig(x, 1);
}
