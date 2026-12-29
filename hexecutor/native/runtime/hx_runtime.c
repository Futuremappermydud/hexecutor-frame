/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Original C library functions for the guest DSP images, which link no vendor library. The transcendental
 * functions are in musl/ and the compiler's helpers in llvm/; see README.md.
 *
 * Build with -ffreestanding -fno-builtin. Otherwise the compiler may turn a function here into a call to
 * itself. check_images.py checks the linked images for that. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define SIGN 0x80000000u
#define TWO23 0x4b000000u /* 2^23: every float from here on is an integer, an infinity or a NaN */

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

float fabsf(float x) { return from_bits(bits(x) & ~SIGN); }
double fabs(double x) {
    union {
        double f;
        uint64_t u;
    } v = {x};
    v.u &= ~(1ull << 63);
    return v.f;
}

/* The three below convert through int32, which is exact under 2^23, and keep the sign of a zero result. */
float floorf(float x) {
    if ((bits(x) & ~SIGN) >= TWO23)
        return x;
    float t = (float)(int32_t)x;
    if (t > x)
        t -= 1.0f;
    return from_bits(bits(t) | (bits(x) & SIGN));
}
float ceilf(float x) {
    if ((bits(x) & ~SIGN) >= TWO23)
        return x;
    float t = (float)(int32_t)x;
    if (t < x)
        t += 1.0f;
    return from_bits(bits(t) | (bits(x) & SIGN));
}
float roundf(float x) { /* halfway cases away from zero */
    if ((bits(x) & ~SIGN) >= TWO23)
        return x;
    float a = fabsf(x), t = (float)(int32_t)a;
    if (a - t >= 0.5f)
        t += 1.0f;
    return from_bits(bits(t) | (bits(x) & SIGN));
}

#ifdef __hexagon__
/* One instruction each. A NaN operand yields the other operand, and -0 orders below +0. */
float fmaxf(float x, float y) { return __builtin_HEXAGON_F2_sfmax(x, y); }
float fminf(float x, float y) { return __builtin_HEXAGON_F2_sfmin(x, y); }
/* Halfway cases to even. The instruction saturates, but the toolchain's lrintf, which the engine used
 * before, returns 0 for NaN and from 2^31 on. The gather and scatter operators turn that into index 0. */
long lrintf(float x) { return (bits(x) & ~SIGN) < 0x4f000000u ? __builtin_HEXAGON_F2_conv_sf2w(x) : 0; }

float __hexagon_sqrtf(float);     /* llvm/sfsqrt_opt.S */
double __hexagon_sqrtdf2(double); /* llvm/dfsqrt.S */
float sqrtf(float x) { return __hexagon_sqrtf(x); }
double sqrt(double x) { return __hexagon_sqrtdf2(x); }
#endif

int memcmp(const void *a, const void *b, size_t n) {
    typedef uint64_t __attribute__((may_alias)) Word;
    const uint8_t *p = a, *q = b;
    if (!(((uintptr_t)p | (uintptr_t)q) & 7u))
        while (n >= 8 && *(const Word *)p == *(const Word *)q) {
            p += 8;
            q += 8;
            n -= 8;
        }
    for (; n; p++, q++, n--)
        if (*p != *q)
            return *p < *q ? -1 : 1;
    return 0;
}
