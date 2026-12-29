/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The guest runtime's math (native/runtime), renamed to hxr_* by guest_math_rename.h.
 *   test_guest_math               edge cases, output hashes and, on the host, sampled ulp bounds
 *   test_guest_math --exhaustive  host: all 2^32 arguments of every one-argument float function
 *   test_guest_math --hashes      print the hash table below
 *   test_guest_math --cycles      simulator: only the cycle counts, 256 calls each
 * The hashes tie the two builds together: the DSP must return the bits that the host build returns, and
 * the host build is the one checked against double precision. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#else
#include <pthread.h>
#endif

#define UNARY(X) X(expf) X(logf) X(sinf) X(cosf) X(floorf) X(ceilf) X(roundf) X(fabsf) X(sqrtf)
#define BINARY(X) X(powf) X(fmaxf) X(fminf)
#define UNARY_D(X) X(sin) X(cos) X(floor) X(fabs) X(sqrt)
#define DECLARE1(n) float hxr_##n(float);
#define DECLARE2(n) float hxr_##n(float, float);
#define DECLARE_D(n) double hxr_##n(double);
UNARY(DECLARE1) BINARY(DECLARE2) UNARY_D(DECLARE_D)
double hxr_pow(double, double), hxr_scalbn(double, int);
long hxr_lrintf(float);
int hxr_memcmp(const void *, const void *, size_t);

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static uint64_t bits_d(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static double from_bits_d(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
static uint32_t canonical(float x) { return x != x ? 0x7fc00000u : bits(x); }
static uint64_t canonical_d(double x) { return x != x ? 0x7ff8000000000000ull : bits_d(x); }

#ifdef __hexagon__
int32_t __hexagon_divsi3(int32_t, int32_t);
uint32_t __hexagon_udivsi3(uint32_t, uint32_t), __hexagon_umodsi3(uint32_t, uint32_t);
uint64_t __hexagon_udivdi3(uint64_t, uint64_t);
double __hexagon_divdf3(double, double);
#else /* what the DSP's instructions and assembly must return */
float hxr_sqrtf(float x) { return __builtin_sqrtf(x); }
double hxr_sqrt(double x) { return __builtin_sqrt(x); }
long hxr_lrintf(float x) { return fabsf(x) < 0x1p31f ? (long)rintf(x) : 0; }
static int total_less(float x, float y) { return x < y || (x == y && signbit(x) && !signbit(y)); }
float hxr_fmaxf(float x, float y) { return x != x ? y : y != y ? x : total_less(x, y) ? y : x; }
float hxr_fminf(float x, float y) { return x != x ? y : y != y ? x : total_less(x, y) ? x : y; }
static int32_t __hexagon_divsi3(int32_t a, int32_t b) { return a / b; }
static uint32_t __hexagon_udivsi3(uint32_t a, uint32_t b) { return a / b; }
static uint32_t __hexagon_umodsi3(uint32_t a, uint32_t b) { return a % b; }
static uint64_t __hexagon_udivdi3(uint64_t a, uint64_t b) { return a / b; }
static double __hexagon_divdf3(double a, double b) { return a / b; }
#endif

static int failures;
#define CHECK(ok, ...) ((ok) ? (void)0 : (void)(failures++, printf("FAIL " __VA_ARGS__), printf("\n")))

/* Edge cases. The transcendental results are the correctly rounded ones, computed in
 * 250-digit arithmetic at arguments where the runtime reaches them. */
#define INF 0x7f800000u
#define NINF 0xff800000u
#define QNAN 0x7fc00000u
typedef struct { float (*f)(float); const char *name; uint32_t x, want; } Edge1;
typedef struct { float (*f)(float, float); const char *name; uint32_t x, y, want; } Edge2;
#define E(n, x, want) {hxr_##n, #n, x, want}
#define P(n, x, y, want) {hxr_##n, #n, x, y, want}
static const Edge1 edge1[] = {
    E(expf, 0x00000000, 0x3f800000), E(expf, 0x80000000, 0x3f800000), E(expf, 0x00000001, 0x3f800000),
    E(expf, 0x80000001, 0x3f800000), E(expf, 0x3f800000, 0x402df854), E(expf, 0xbf800000, 0x3ebc5ab2),
    E(expf, 0x42ae0000, 0x7e36d809), E(expf, 0x42b17217, 0x7f7fff84), E(expf, 0x42b17218, INF),
    E(expf, 0x7f7fffff, INF), E(expf, 0xc2adffff, 0x00b336e0), E(expf, 0xc2ae0000, 0x00b33687),
    E(expf, 0xc2aeac4f, 0x00800026), E(expf, 0xc2aeac50, 0x007fffe6), E(expf, 0xc2ce8ed0, 0x00000001),
    E(expf, 0xc2cff1b4, 0x00000001), E(expf, 0xc2cff1b5, 0x00000000), E(expf, 0xff7fffff, 0x00000000),
    E(logf, 0x00000001, 0xc2ce8ed0), E(logf, 0x00000002, 0xc2cd2bec), E(logf, 0x007fffff, 0xc2aeac50),
    E(logf, 0x00800000, 0xc2aeac50), E(logf, 0x3f3504f3, 0xbeb17219), E(logf, 0x3f3504f4, 0xbeb17216),
    E(logf, 0x3f7fffff, 0xb3800000), E(logf, 0x3f800000, 0x00000000), E(logf, 0x3f800001, 0x33ffffff),
    E(logf, 0x3fb504f3, 0x3eb17217), E(logf, 0x3fb504f4, 0x3eb1721a), E(logf, 0x402df854, 0x3f7fffff),
    E(logf, 0x41200000, 0x40135d8e), E(logf, 0x7f7fffff, 0x42b17218),
    E(sinf, 0x00000000, 0x00000000), E(sinf, 0x00000001, 0x00000001), E(sinf, 0x397fffff, 0x397fffff),
    E(sinf, 0x39800000, 0x39800000), E(sinf, 0x3fc90fda, 0x3f800000), E(sinf, 0x3fc90fdb, 0x3f800000),
    E(sinf, 0x40490fda, 0x34222169), E(sinf, 0x40490fdb, 0xb3bbbd2e), E(sinf, 0xc0490fdb, 0x33bbbd2e),
    E(sinf, 0x40c90fdb, 0x343bbd2e), E(sinf, 0x47fffff0, 0xbf7f1ef4), E(sinf, 0x47ffffff, 0xbf7fd979),
    E(sinf, 0x48000000, 0xbf7fc5ec), E(sinf, 0xc8000000, 0x3f7fc5ec), E(sinf, 0x6f79be45, 0x3f800000),
    E(sinf, 0x7f7fffff, 0xbf0599b3), E(sinf, 0x448b687e, 0x373b5151),
    E(cosf, 0x00000000, 0x3f800000), E(cosf, 0x00000001, 0x3f800000), E(cosf, 0x80000001, 0x3f800000),
    E(cosf, 0x3f490fdb, 0x3f3504f3), E(cosf, 0x3fc90fda, 0x33a22169), E(cosf, 0x3fc90fdb, 0xb33bbd2e),
    E(cosf, 0xbfc90fdb, 0xb33bbd2e), E(cosf, 0x40490fdb, 0xbf800000), E(cosf, 0x4096cbe4, 0x324cde2e),
    E(cosf, 0x47ffffff, 0x3d0c6d6a), E(cosf, 0x48000000, 0x3d2c676b), E(cosf, 0xc8000000, 0x3d2c676b),
    E(cosf, 0x6f79be45, 0xb0ddeea9), E(cosf, 0x7f7fffff, 0x3f5a5f96),
    E(expf, INF, INF), E(expf, NINF, 0x00000000), E(expf, QNAN, QNAN),
    E(logf, 0x00000000, NINF), E(logf, 0x80000000, NINF), E(logf, 0x80000001, QNAN), E(logf, 0xbf800000, QNAN),
    E(logf, NINF, QNAN), E(logf, INF, INF), E(logf, QNAN, QNAN),
    E(sinf, 0x80000000, 0x80000000), E(sinf, INF, QNAN), E(sinf, NINF, QNAN), E(sinf, QNAN, QNAN),
    E(cosf, 0x80000000, 0x3f800000), E(cosf, INF, QNAN), E(cosf, NINF, QNAN), E(cosf, QNAN, QNAN),
    E(floorf, 0x00000000, 0x00000000), E(floorf, 0x80000000, 0x80000000), E(floorf, 0x00000001, 0x00000000),
    E(floorf, 0x80000001, 0xbf800000), E(floorf, 0x007fffff, 0x00000000), E(floorf, 0x807fffff, 0xbf800000),
    E(floorf, 0x3effffff, 0x00000000), E(floorf, 0xbeffffff, 0xbf800000), E(floorf, 0x3f000000, 0x00000000),
    E(floorf, 0xbf000000, 0xbf800000), E(floorf, 0x3f000001, 0x00000000), E(floorf, 0xbf000001, 0xbf800000),
    E(floorf, 0x3f7fffff, 0x00000000), E(floorf, 0xbf7fffff, 0xbf800000), E(floorf, 0x3f800000, 0x3f800000),
    E(floorf, 0xbf800000, 0xbf800000), E(floorf, 0x3f800001, 0x3f800000), E(floorf, 0xbf800001, 0xc0000000),
    E(floorf, 0x3fc00000, 0x3f800000), E(floorf, 0xbfc00000, 0xc0000000), E(floorf, 0x40200000, 0x40000000),
    E(floorf, 0xc0200000, 0xc0400000), E(floorf, 0x4afffffd, 0x4afffffc), E(floorf, 0xcafffffd, 0xcafffffe),
    E(floorf, 0x4affffff, 0x4afffffe), E(floorf, 0xcaffffff, 0xcb000000), E(floorf, 0x4b000000, 0x4b000000),
    E(floorf, 0xcb000000, 0xcb000000), E(floorf, 0x4b000001, 0x4b000001), E(floorf, 0xcb000001, 0xcb000001),
    E(floorf, 0x7f7fffff, 0x7f7fffff), E(floorf, 0xff7fffff, 0xff7fffff), E(floorf, INF, INF), E(floorf, NINF, NINF),
    E(floorf, QNAN, QNAN),
    E(ceilf, 0x00000000, 0x00000000), E(ceilf, 0x80000000, 0x80000000), E(ceilf, 0x00000001, 0x3f800000),
    E(ceilf, 0x80000001, 0x80000000), E(ceilf, 0x007fffff, 0x3f800000), E(ceilf, 0x807fffff, 0x80000000),
    E(ceilf, 0x3effffff, 0x3f800000), E(ceilf, 0xbeffffff, 0x80000000), E(ceilf, 0x3f000000, 0x3f800000),
    E(ceilf, 0xbf000000, 0x80000000), E(ceilf, 0x3f000001, 0x3f800000), E(ceilf, 0xbf000001, 0x80000000),
    E(ceilf, 0x3f7fffff, 0x3f800000), E(ceilf, 0xbf7fffff, 0x80000000), E(ceilf, 0x3f800000, 0x3f800000),
    E(ceilf, 0xbf800000, 0xbf800000), E(ceilf, 0x3f800001, 0x40000000), E(ceilf, 0xbf800001, 0xbf800000),
    E(ceilf, 0x3fc00000, 0x40000000), E(ceilf, 0xbfc00000, 0xbf800000), E(ceilf, 0x40200000, 0x40400000),
    E(ceilf, 0xc0200000, 0xc0000000), E(ceilf, 0x4afffffd, 0x4afffffe), E(ceilf, 0xcafffffd, 0xcafffffc),
    E(ceilf, 0x4affffff, 0x4b000000), E(ceilf, 0xcaffffff, 0xcafffffe), E(ceilf, 0x4b000000, 0x4b000000),
    E(ceilf, 0xcb000000, 0xcb000000), E(ceilf, 0x4b000001, 0x4b000001), E(ceilf, 0xcb000001, 0xcb000001),
    E(ceilf, 0x7f7fffff, 0x7f7fffff), E(ceilf, 0xff7fffff, 0xff7fffff), E(ceilf, INF, INF), E(ceilf, NINF, NINF),
    E(ceilf, QNAN, QNAN),
    E(roundf, 0x00000000, 0x00000000), E(roundf, 0x80000000, 0x80000000), E(roundf, 0x00000001, 0x00000000),
    E(roundf, 0x80000001, 0x80000000), E(roundf, 0x007fffff, 0x00000000), E(roundf, 0x807fffff, 0x80000000),
    E(roundf, 0x3effffff, 0x00000000), E(roundf, 0xbeffffff, 0x80000000), E(roundf, 0x3f000000, 0x3f800000),
    E(roundf, 0xbf000000, 0xbf800000), E(roundf, 0x3f000001, 0x3f800000), E(roundf, 0xbf000001, 0xbf800000),
    E(roundf, 0x3f7fffff, 0x3f800000), E(roundf, 0xbf7fffff, 0xbf800000), E(roundf, 0x3f800000, 0x3f800000),
    E(roundf, 0xbf800000, 0xbf800000), E(roundf, 0x3f800001, 0x3f800000), E(roundf, 0xbf800001, 0xbf800000),
    E(roundf, 0x3fc00000, 0x40000000), E(roundf, 0xbfc00000, 0xc0000000), E(roundf, 0x40200000, 0x40400000),
    E(roundf, 0xc0200000, 0xc0400000), E(roundf, 0x4afffffd, 0x4afffffe), E(roundf, 0xcafffffd, 0xcafffffe),
    E(roundf, 0x4affffff, 0x4b000000), E(roundf, 0xcaffffff, 0xcb000000), E(roundf, 0x4b000000, 0x4b000000),
    E(roundf, 0xcb000000, 0xcb000000), E(roundf, 0x4b000001, 0x4b000001), E(roundf, 0xcb000001, 0xcb000001),
    E(roundf, 0x7f7fffff, 0x7f7fffff), E(roundf, 0xff7fffff, 0xff7fffff), E(roundf, INF, INF), E(roundf, NINF, NINF),
    E(roundf, QNAN, QNAN),
    E(fabsf, 0x80000000, 0x00000000), E(fabsf, 0x80000001, 0x00000001), E(fabsf, NINF, INF), E(fabsf, QNAN, QNAN),
    E(fabsf, 0xbf800000, 0x3f800000),
    E(sqrtf, 0x00000000, 0x00000000), E(sqrtf, 0x80000000, 0x80000000), E(sqrtf, 0x80000001, QNAN),
    E(sqrtf, 0xbf800000, QNAN), E(sqrtf, NINF, QNAN), E(sqrtf, INF, INF), E(sqrtf, QNAN, QNAN),
    E(sqrtf, 0x40800000, 0x40000000), E(sqrtf, 0x40000000, 0x3fb504f3), E(sqrtf, 0x00000001, 0x1a3504f3),
    E(sqrtf, 0x007fffff, 0x1fffffff), E(sqrtf, 0x00800000, 0x20000000), E(sqrtf, 0x7f7fffff, 0x5f7fffff),
    E(sqrtf, 0x3f7fffff, 0x3f7fffff), E(sqrtf, 0x3f800001, 0x3f800000),
};
static const Edge2 edge2[] = {
    P(powf, 0x40000000, 0x00000000, 0x3f800000), P(powf, QNAN, 0x00000000, 0x3f800000),
    P(powf, 0x3f800000, QNAN, 0x3f800000), P(powf, 0x40000000, QNAN, QNAN), P(powf, QNAN, 0x3f800000, QNAN),
    P(powf, 0xc0000000, 0x40400000, 0xc1000000), P(powf, 0xc0000000, 0x40000000, 0x40800000),
    P(powf, 0xc0000000, 0x3f000000, QNAN), P(powf, 0x40800000, 0x3f000000, 0x40000000),
    P(powf, 0x00000000, 0xbf800000, INF), P(powf, 0x80000000, 0xbf800000, NINF),
    P(powf, 0x80000000, 0xc0000000, INF), P(powf, 0x80000000, 0x40400000, 0x80000000),
    P(powf, 0x80000000, 0x40000000, 0x00000000), P(powf, INF, 0xbf800000, 0x00000000),
    P(powf, NINF, 0x40400000, NINF), P(powf, NINF, 0xc0400000, 0x80000000),
    P(powf, 0xbf800000, INF, 0x3f800000), P(powf, 0x3f000000, INF, 0x00000000), P(powf, 0x3f000000, NINF, INF),
    P(powf, 0x40000000, 0x42fe0000, 0x7f000000), P(powf, 0x40000000, 0x43000000, INF),   /* 2^127, 2^128 */
    P(powf, 0x40000000, 0xc2fc0000, 0x00800000), P(powf, 0x40000000, 0xc2fe0000, 0x00400000), /* 2^-126, -127 */
    P(powf, 0x40000000, 0xc3150000, 0x00000001), P(powf, 0x40000000, 0xc3158000, 0x00000001), /* -149, -149.5 */
    P(powf, 0x40000000, 0xc3160000, 0x00000000), P(powf, 0xc0000000, 0xc3150000, 0x80000001), /* -150, -149 */
    P(powf, 0x00000001, 0x3f000000, 0x1a3504f3), P(powf, 0x7f7fffff, 0x3f800000, 0x7f7fffff),
    P(powf, 0x00000001, 0x3f800000, 0x00000001),
    P(fmaxf, 0x00000000, 0x80000000, 0x00000000), P(fmaxf, 0x80000000, 0x00000000, 0x00000000),
    P(fminf, 0x00000000, 0x80000000, 0x80000000), P(fminf, 0x80000000, 0x00000000, 0x80000000),
    P(fmaxf, QNAN, 0xbf800000, 0xbf800000), P(fmaxf, 0xbf800000, QNAN, 0xbf800000), P(fmaxf, QNAN, QNAN, QNAN),
    P(fminf, QNAN, 0xbf800000, 0xbf800000), P(fminf, 0xbf800000, QNAN, 0xbf800000), P(fminf, QNAN, QNAN, QNAN),
    P(fmaxf, NINF, 0xff7fffff, 0xff7fffff), P(fminf, INF, 0x7f7fffff, 0x7f7fffff),
    P(fmaxf, 0x00000001, 0x00000000, 0x00000001), P(fminf, 0x80000001, 0x80000000, 0x80000001),
};
static const struct { uint32_t x; int32_t want; } edge_lrint[] = {
    {0x00000000, 0}, {0x80000000, 0}, {0x00000001, 0}, {0x3f000000, 0}, {0xbf000000, 0}, {0x3f000001, 1},
    {0x3fc00000, 2}, {0xbfc00000, -2}, {0x40200000, 2}, {0xc0200000, -2}, {0x4afffffd, 8388606},
    {0x4affffff, 8388608}, {0x4b000001, 8388609}, {0x4effffff, 2147483520}, {0xceffffff, -2147483520},
    {0x4f000000, 0}, {0xcf000000, 0}, {0x7f7fffff, 0}, {INF, 0}, {NINF, 0}, {QNAN, 0}, {0xffc00000, 0},
};

#define D_INF 0x7ff0000000000000ull
#define D_NAN 0x7ff8000000000000ull
#define SIGN_D 0x8000000000000000ull
static void check_d(const char *what, double got, uint64_t want) {
    CHECK(canonical_d(got) == want, "%s = %016llx, want %016llx", what, (unsigned long long)canonical_d(got),
          (unsigned long long)want);
}
#define D(call, want) check_d(#call, hxr_##call, want)
#define DIV(a, b, want) check_d(#a " / " #b, __hexagon_divdf3(a, b), want)
static void edges(void) {
    for (size_t i = 0; i < sizeof edge1 / sizeof *edge1; i++) {
        const uint32_t got = canonical(edge1[i].f(from_bits(edge1[i].x)));
        CHECK(got == edge1[i].want, "%s(%08x) = %08x, want %08x", edge1[i].name, (unsigned)edge1[i].x,
              (unsigned)got, (unsigned)edge1[i].want);
    }
    for (size_t i = 0; i < sizeof edge2 / sizeof *edge2; i++) {
        const uint32_t got = canonical(edge2[i].f(from_bits(edge2[i].x), from_bits(edge2[i].y)));
        CHECK(got == edge2[i].want, "%s(%08x, %08x) = %08x, want %08x", edge2[i].name, (unsigned)edge2[i].x,
              (unsigned)edge2[i].y, (unsigned)got, (unsigned)edge2[i].want);
    }
    for (size_t i = 0; i < sizeof edge_lrint / sizeof *edge_lrint; i++) {
        const long got = hxr_lrintf(from_bits(edge_lrint[i].x));
        CHECK(got == edge_lrint[i].want, "lrintf(%08x) = %ld, want %ld", (unsigned)edge_lrint[i].x, got,
              (long)edge_lrint[i].want);
    }
    D(sqrt(-0.0), SIGN_D);
    D(sqrt(-1.0), D_NAN);
    D(sqrt(INFINITY), D_INF);
    D(sqrt(0x1p-1074), 0x1e60000000000000ull);
    D(sqrt(0x1.fffffffffffffp1023), 0x5fefffffffffffffull);
    D(floor(-0.0), SIGN_D);
    D(floor(-0.5), 0xbff0000000000000ull);
    D(floor(0x1.fffffffffffffp-1), 0);
    D(floor(-0x1.0000000000001p52), 0xc330000000000001ull);
    D(fabs(-INFINITY), D_INF);
    D(fabs(-0.0), 0);
    D(scalbn(1.0, -1074), 1);
    D(scalbn(1.0, -1075), 0); /* halfway to even */
    D(scalbn(0x1.8p0, -1074), 2);
    D(scalbn(1.0, 1024), D_INF);
    D(sin(-0.0), SIGN_D);
    D(sin(INFINITY), D_NAN);
    D(sin(0x1.921fb54442d18p1), 0x3ca1a62633145c07ull);
    D(cos(INFINITY), D_NAN);
    D(cos(0x1.921fb54442d18p0), 0x3c91a62633145c07ull);
    D(cos(6381956970095103.0 * 0x1p797), 0xbc214ae72e6ba22full); /* the double nearest to a zero of cos */
    D(pow(0.0, -1.0), D_INF);
    D(pow(-0.0, -3.0), D_INF | SIGN_D);
    D(pow(-2.0, 3.0), 0xc020000000000000ull);
    D(pow(-2.0, 0.5), D_NAN);
    D(pow(2.0, -1074.0), 1);
    D(pow(2.0, 1024.0), D_INF);
    D(pow(10000.0, -0.5), 0x3f847ae147ae147bull);
    DIV(1.0, 0.0, D_INF);
    DIV(-1.0, 0.0, D_INF | SIGN_D);
    DIV(0.0, 0.0, D_NAN);
    DIV(INFINITY, INFINITY, D_NAN);
    DIV(1.0, -INFINITY, SIGN_D);
    DIV(1.0, 3.0, 0x3fd5555555555555ull);
    DIV(0x1p-1022, 2.0, 0x0008000000000000ull);
    DIV(0x1p-1074, 2.0, 0); /* halfway to even */
    DIV(0x1.8p-1073, 2.0, 2);
    DIV(0x1p-1074, 0x1p-1074, 0x3ff0000000000000ull);
    DIV(0x1p1023, 0.5, D_INF);
}

/* memcmp against a byte loop: every pair of alignments, each length to 40 and a difference at each place. */
static uint8_t left[64] __attribute__((aligned(8))), right[64] __attribute__((aligned(8)));
static int sign(int x) { return (x > 0) - (x < 0); }
static void compare(void) {
    int bad = 0;
    for (int a = 0; a < 8; a++)
        for (int b = 0; b < 8; b++)
            for (int n = 0; n <= 40; n++)
                for (int at = -1; at < n; at++) {
                    memset(left, 0x5a, sizeof left);
                    memset(right, 0x5a, sizeof right);
                    left[a + n] = 1; /* past the end */
                    if (at >= 0)
                        left[a + at] = at & 1 ? 0xff : 0x00;
                    if (at >= 0 && at + 1 < n)
                        right[b + at + 1] = at & 1 ? 0xff : 0x00; /* would reverse the order if it came first */
                    const int want = at < 0 ? 0 : at & 1 ? 1 : -1;
                    bad += sign(hxr_memcmp(left + a, right + b, (size_t)n)) != want;
                    bad += sign(hxr_memcmp(right + b, left + a, (size_t)n)) != -want;
                }
    CHECK(!bad, "memcmp: %d wrong results", bad);
}

/* Deterministic arguments and output hashes. */
static uint32_t state;
static uint32_t next(void) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^= state << 5;
}
static uint64_t next64(void) { const uint64_t high = next(); return high << 32 | next(); }
static float uniform(float low, float high) { return low + (high - low) * ((float)(next() >> 8) * 0x1p-24f); }
static float argument(uint32_t i) {
    const uint32_t u = next();
    switch (i & 3u) {
    case 0: return from_bits(u);                                                 /* any bits */
    case 1: return from_bits((u & 0x807fffffu) | (115u + (u >> 23) % 20u) << 23); /* 2^-12 to 2^8 */
    case 2: return (float)((int32_t)(u % 4001u) - 2000) * 0.25f;                 /* integers and halves */
    default: return (float)((double)(u % 80000u) * 0x1.921fb54442d18p0);         /* multiples of pi/2 */
    }
}
static double argument_d(uint32_t i) {
    const uint64_t u = next64();
    switch (i & 3u) {
    case 0: return from_bits_d(u);
    case 1: return from_bits_d((u & 0x800fffffffffffffull) | (1011ull + (u >> 52) % 20u) << 52);
    case 2: return (double)((int32_t)(next() % 4001u) - 2000) * 0.25;
    default: return (double)(next() % 80000u) * 0x1.921fb54442d18p0;
    }
}
static uint64_t hash;
static void mix(uint64_t u) { hash = (hash ^ u) * 0x100000001b3ull; hash ^= hash >> 32; }

#define HASHED 16384u
enum { MODE_CHECK, MODE_PRINT };
static const struct { const char *name; uint64_t want; } hashes[] = {
    {"expf", 0x91d437b645661e71ull},
    {"logf", 0xa96c761204ef5c34ull},
    {"sinf", 0xeb30c15dd04fa16bull},
    {"cosf", 0xe1a0597e14fe3b6bull},
    {"floorf", 0x72318f3b5f50f123ull},
    {"ceilf", 0x4ce1682e0cb3ca99ull},
    {"roundf", 0x551c1ccc4cd2798bull},
    {"fabsf", 0xcc926551aca10713ull},
    {"sqrtf", 0xffda9e2387f4a62bull},
    {"lrintf", 0x5b51f193f571f1ebull},
    {"fmaxf", 0x03532bbfa09e716full},
    {"fminf", 0x2064e9373e9fe1b9ull},
    {"powf", 0x037574b5494aed40ull},
    {"sin", 0x26f7c3cb8df8953cull},
    {"cos", 0x9871af5a8e9e1bc0ull},
    {"floor", 0x2c15b532a104c310ull},
    {"fabs", 0x6656903e173ce354ull},
    {"sqrt", 0x10ad3e2c4f368c09ull},
    {"pow", 0x17a9d3ade13a361bull},
    {"scalbn", 0x5b98a6f6002a6378ull},
    {"divdf3", 0xae3be182f300c267ull},
    {"divdf3 tiny", 0xbd6429fafcb9adf9ull},
    {"divsi3", 0x3add669306a0b145ull},
    {"udivsi3", 0x585cea27b2d09548ull},
    {"umodsi3", 0x43a333ef4d007eb1ull},
    {"udivdi3", 0xc750eb7f651dab73ull},
};
static void hashed(const char *name, int mode) {
    if (mode == MODE_PRINT) {
        printf("    {\"%s\", 0x%016llxull},\n", name, (unsigned long long)hash);
        return;
    }
    for (size_t i = 0; i < sizeof hashes / sizeof *hashes; i++)
        if (!strcmp(hashes[i].name, name)) {
            CHECK(hash == hashes[i].want, "%s: output hash %016llx, want %016llx", name, (unsigned long long)hash,
                  (unsigned long long)hashes[i].want);
            return;
        }
    CHECK(0, "%s: no hash", name);
}
#define HASH(name, statement) do { \
        state = 0x9e3779b9u; \
        hash = 0xcbf29ce484222325ull; \
        for (uint32_t i = 0; i < HASHED; i++) { statement; } \
        hashed(name, mode); \
    } while (0)
#define HASH1(n) HASH(#n, mix(canonical(hxr_##n(argument(i)))));
#define HASH_D(n) HASH(#n, mix(canonical_d(hxr_##n(argument_d(i)))));
static void hash_all(int mode) {
    UNARY(HASH1)
    HASH("lrintf", mix((uint32_t)hxr_lrintf(argument(i))));
    HASH("fmaxf", const float x = argument(i); mix(canonical(hxr_fmaxf(x, argument(i >> 2)))));
    HASH("fminf", const float x = argument(i); mix(canonical(hxr_fminf(x, argument(i >> 2)))));
    HASH("powf", const float x = argument(i); mix(canonical(hxr_powf(x, i & 4 ? uniform(-4, 4) : argument(i >> 3)))));
    UNARY_D(HASH_D)
    HASH("pow", const double x = argument_d(i);
         mix(canonical_d(hxr_pow(x, i & 4 ? (double)uniform(-4, 4) : argument_d(i >> 3)))));
    HASH("scalbn", const double x = argument_d(i); mix(canonical_d(hxr_scalbn(x, (int)(next() % 4400u) - 2200))));
    HASH("divdf3", const double x = argument_d(i); mix(canonical_d(__hexagon_divdf3(x, argument_d(i >> 2)))));
    /* A subnormal or barely normal quotient. */
    HASH("divdf3 tiny", const uint64_t u = next64(); const uint64_t v = next64();
         const double x = from_bits_d((u & 0x800fffffffffffffull) | (u >> 52) % 60u << 52);
         const double y = from_bits_d((v & 0x800fffffffffffffull) | (1000ull + (v >> 52) % 60u) << 52);
         mix(canonical_d(__hexagon_divdf3(x, y))));
    /* Shifts spread the operands over all magnitudes. INT32_MIN / -1 cannot occur: a is never INT32_MIN. */
    HASH("divsi3", const int32_t a = (int32_t)(next() | 1u) >> (i & 31u);
         const int32_t b = (int32_t)next() >> (i >> 5 & 31u);
         mix((uint32_t)__hexagon_divsi3(a, b ? b : 7)));
    HASH("udivsi3", const uint32_t a = next() >> (i & 31u); const uint32_t b = next() >> (i >> 5 & 31u);
         mix(__hexagon_udivsi3(a, b ? b : 7)));
    HASH("umodsi3", const uint32_t a = next() >> (i & 31u); const uint32_t b = next() >> (i >> 5 & 31u);
         mix(__hexagon_umodsi3(a, b ? b : 7)));
    HASH("udivdi3", const uint64_t a = next64() >> (i & 63u); const uint64_t b = next64() >> (i >> 6 & 63u);
         mix(__hexagon_udivdi3(a, b ? b : 7)));
}

#ifdef __hexagon__
/* The toolchain's libm as a black-box reference, inside the ranges where it is accurate. */
#define CALLS 4096
static float in[CALLS], in2[CALLS], out[CALLS], ref[CALLS];
static double in_d[CALLS], in2_d[CALLS], out_d[CALLS], ref_d[CALLS];
static int calls = CALLS;
static uint64_t distance(uint64_t a, uint64_t b, uint64_t sign_bit) {
    const uint64_t x = a & sign_bit ? sign_bit - (a - sign_bit) : sign_bit + a;
    const uint64_t y = b & sign_bit ? sign_bit - (b - sign_bit) : sign_bit + b;
    return x > y ? x - y : y - x;
}
static void report(const char *name, const char *range, uint64_t limit, uint64_t worst, int at, int different,
                   uint64_t t0, uint64_t t1, uint64_t t2) {
    if (calls == CALLS)
        CHECK(worst <= limit, "%s %s: %llu ulp from the toolchain's libm at call %d", name, range,
              (unsigned long long)worst, at);
    printf("  %-7s %-11s max %llu ulp, %4d of %d differ; pcycles per call: toolchain %4llu runtime %4llu\n", name,
           range, (unsigned long long)worst, different, calls, (unsigned long long)(t1 - t0) / calls,
           (unsigned long long)(t2 - t1) / calls);
}
/* The first of two passes warms the caches. */
#define ORACLE(name, range, limit, REF, OUT, CANONICAL, SIGN, reference, call) do { \
        uint64_t t0 = 0, t1 = 0, t2 = 0, worst = 0; \
        int at = 0, different = 0; \
        for (int pass = 0; pass < 2; pass++) { \
            t0 = hexagon_sim_read_pcycles(); \
            for (int i = 0; i < calls; i++) REF[i] = reference; \
            t1 = hexagon_sim_read_pcycles(); \
            for (int i = 0; i < calls; i++) OUT[i] = call; \
            t2 = hexagon_sim_read_pcycles(); \
        } \
        for (int i = 0; i < calls; i++) { \
            const uint64_t d = distance(CANONICAL(REF[i]), CANONICAL(OUT[i]), SIGN); \
            different += d != 0; \
            if (d > worst) { worst = d; at = i; } \
        } \
        report(name, range, limit, worst, at, different, t0, t1, t2); \
    } while (0)
#define ORACLE1(n, range, limit) ORACLE(#n, range, limit, ref, out, canonical, 0x80000000u, n(in[i]), hxr_##n(in[i]))
#define ORACLE2(n, range, limit) \
    ORACLE(#n, range, limit, ref, out, canonical, 0x80000000u, n(in[i], in2[i]), hxr_##n(in[i], in2[i]))
#define ORACLE_D(n, range, limit) \
    ORACLE(#n, range, limit, ref_d, out_d, canonical_d, SIGN_D, n(in_d[i]), hxr_##n(in_d[i]))
#define FILL(value) for (int i = 0; i < calls; i++) in[i] = value
/* The engine converts these results to float, where both libraries must agree. */
static void same_as_float(const char *name) {
    int different = 0;
    for (int i = 0; i < calls; i++)
        different += (float)out_d[i] != (float)ref_d[i];
    CHECK(!different, "%s: %d results differ as float", name, different);
}
static void oracle(void) {
    state = 1;
    FILL(uniform(-20, 0));
    ORACLE1(expf, "[-20,0]", 1);
    FILL(uniform(-87, 88));
    ORACLE1(expf, "[-87,88]", 1);
    FILL(uniform(0x1p-20f, 10));
    ORACLE1(logf, "[0,10]", 1);
    FILL(uniform(0.9f, 1.1f));
    ORACLE1(logf, "[.9,1.1]", 1);
    FILL(uniform(-3.2f, 3.2f));
    ORACLE1(sinf, "[-pi,pi]", 2);
    ORACLE1(cosf, "[-pi,pi]", 2);
    FILL(uniform(-100, 100));
    ORACLE1(sinf, "[-100,100]", 2);
    ORACLE1(cosf, "[-100,100]", 2);
    ORACLE1(floorf, "[-100,100]", 0);
    ORACLE1(ceilf, "[-100,100]", 0);
    ORACLE1(roundf, "[-100,100]", 0);
    ORACLE1(fabsf, "[-100,100]", 0);
    FILL((float)((int32_t)(next() % 4001u) - 2000) * 0.25f);
    ORACLE1(floorf, "quarters", 0);
    ORACLE1(ceilf, "quarters", 0);
    ORACLE1(roundf, "quarters", 0);
    FILL(from_bits(next()));
    ORACLE1(floorf, "all", 0);
    ORACLE1(ceilf, "all", 0);
    ORACLE1(roundf, "all", 0);
    ORACLE1(sqrtf, "all", 0);
    ORACLE("lrintf", "all", 0, ref, out, canonical, 0x80000000u, (float)lrintf(in[i]), (float)hxr_lrintf(in[i]));
    for (int i = 0; i < calls; i++)
        in2[i] = from_bits(next());
    ORACLE2(fmaxf, "all", 0);
    ORACLE2(fminf, "all", 0);
    /* The toolchain's powf is unreliable when the base is a power of two. */
    for (int i = 0; i < calls; i++) {
        in[i] = from_bits(bits(uniform(0x1p-10f, 8)) | 1u);
        in2[i] = uniform(-3, 3);
    }
    ORACLE2(powf, "[0,8]^3", 4);
    for (int i = 0; i < calls; i++)
        in2[i] = i & 1 ? 2.0f : 0.5f;
    ORACLE2(powf, "^2, ^.5", 4);
    for (int i = 0; i < calls; i++) { /* the rotary embedding's tables */
        in_d[i] = i & 1 ? 10000.0 : 1000000.0;
        in2_d[i] = -2.0 * (next() % 32u) / 64.0;
    }
    ORACLE("pow", "rope", 1, ref_d, out_d, canonical_d, SIGN_D, pow(in_d[i], in2_d[i]), hxr_pow(in_d[i], in2_d[i]));
    same_as_float("pow");
    for (int i = 0; i < calls; i++)
        in_d[i] = (next() % 8192u) * out_d[i];
    ORACLE_D(cos, "rope", 2);
    same_as_float("cos");
    ORACLE_D(sin, "rope", 2);
    same_as_float("sin");
    for (int i = 0; i < calls; i++)
        in_d[i] = 1e-6 + uniform(0, 50);
    ORACLE_D(sqrt, "[0,50]", 0);
}

void *__hexagon_memcpy_likely_aligned_min32bytes_mult8bytes(void *, const void *, size_t);
static uint8_t source[1200] __attribute__((aligned(8))), target[1200] __attribute__((aligned(8)));
static void copy(void) {
    static const int sizes[] = {32, 40, 48, 56, 64, 72, 128, 136, 1024};
    int bad = 0;
    for (size_t i = 0; i < sizeof source; i++)
        source[i] = (uint8_t)(i * 7 + (i >> 8) + 1);
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; s++)
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++) {
                uint8_t *to = target + 16 + a;
                const uint8_t *from = source + b;
                memset(target, 0xa5, sizeof target);
                bad += __hexagon_memcpy_likely_aligned_min32bytes_mult8bytes(to, from, (size_t)sizes[s]) != to;
                for (int i = 0; i < (int)sizeof target; i++) {
                    const int j = i - 16 - a;
                    bad += target[i] != (j >= 0 && j < sizes[s] ? from[j] : 0xa5);
                }
            }
    CHECK(!bad, "memcpy helper: %d wrong bytes or results", bad);
}
#else
/* Accuracy against the host's double-precision libm. */
#define THREADS 8
typedef struct {
    float (*f)(float);
    double (*exact)(double);
    uint32_t first, last, stride;
    double worst;
    float at;
    uint64_t wrong; /* a NaN, infinity, zero sign or overflow that differs */
    float wrong_at;
} Shard;
static double ulps(float got, double want) {
    int e;
    frexp(want, &e);
    return fabs((double)got - want) / ldexp(1, (e < -125 ? -125 : e) - 24);
}
static void *measure(void *argument) {
    Shard *s = argument;
    for (uint64_t u = s->first; u <= s->last; u += s->stride) {
        const float x = from_bits((uint32_t)u), got = s->f(x);
        const double want = s->exact(x);
        const float rounded = (float)want;
        if (!isfinite(rounded) || !isfinite(got) || rounded == 0) {
            /* A correctly rounded zero may come back as the smallest subnormal, within the ulp bound. */
            if (canonical(got) == canonical(rounded))
                continue;
            if (!isfinite(rounded) || !isfinite(got) || got == 0) {
                s->wrong++;
                s->wrong_at = x;
                continue;
            }
        }
        const double e = ulps(got, want);
        if (e > s->worst) {
            s->worst = e;
            s->at = x;
        }
    }
    return NULL;
}
static void accuracy(const char *name, float (*f)(float), double (*exact)(double), uint32_t first, uint32_t last,
                     uint32_t stride, double limit) {
    Shard s[THREADS], total = {0};
    pthread_t thread[THREADS];
    const uint64_t step = (((uint64_t)last - first) / THREADS / stride + 1) * stride;
    int started = 0;
    for (; started < THREADS && first + step * started <= last; started++) {
        const uint64_t from = first + step * started, to = from + step - 1;
        s[started] = (Shard){.f = f, .exact = exact, .first = (uint32_t)from,
                             .last = to < last ? (uint32_t)to : last, .stride = stride};
        if (pthread_create(&thread[started], NULL, measure, &s[started])) {
            CHECK(0, "pthread_create");
            break;
        }
    }
    for (int i = 0; i < started; i++) {
        pthread_join(thread[i], NULL);
        if (s[i].worst > total.worst) {
            total.worst = s[i].worst;
            total.at = s[i].at;
        }
        if (s[i].wrong) {
            total.wrong += s[i].wrong;
            total.wrong_at = s[i].wrong_at;
        }
    }
    printf("  %-7s %08x..%08x max %.4f ulp at %a\n", name, (unsigned)first, (unsigned)last, total.worst,
           (double)total.at);
    CHECK(total.worst <= limit, "%s: %.4f ulp at %a, limit %.4f", name, total.worst, (double)total.at, limit);
    CHECK(!total.wrong, "%s: %llu results of the wrong class, such as at %a", name, (unsigned long long)total.wrong,
          (double)total.wrong_at);
}
static uint64_t distance_d(double a, double b) {
    if (a != a || b != b || a == b)
        return (a != a) != (b != b) ? UINT64_MAX : 0;
    const uint64_t x = bits_d(a), y = bits_d(b);
    return (x ^ y) >> 63 ? UINT64_MAX : x > y ? x - y : y - x;
}
static void accuracy_all(int exhaustive) {
    const uint32_t stride = exhaustive ? 1 : 61;
#define RANGE(n, first, last, limit) accuracy(#n, hxr_##n, n##_exact, first, last, stride, limit)
#define expf_exact exp
#define logf_exact log
#define sinf_exact sin
#define cosf_exact cos
#define floorf_exact floor
#define ceilf_exact ceil
#define roundf_exact round
#define fabsf_exact fabs
    RANGE(expf, 0, 0xffffffffu, 1.04);
    RANGE(logf, 0, 0xffffffffu, 0.89);
    RANGE(sinf, 0, 0x47ffffffu, 1.56);
    RANGE(sinf, 0x48000000u, 0x7fffffffu, 0.501);
    RANGE(sinf, 0x80000000u, 0xc7ffffffu, 1.56);
    RANGE(sinf, 0xc8000000u, 0xffffffffu, 0.501);
    RANGE(cosf, 0, 0x47ffffffu, 1.56);
    RANGE(cosf, 0x48000000u, 0x7fffffffu, 0.501);
    RANGE(cosf, 0x80000000u, 0xc7ffffffu, 1.56);
    RANGE(cosf, 0xc8000000u, 0xffffffffu, 0.501);
    RANGE(floorf, 0, 0xffffffffu, 0);
    RANGE(ceilf, 0, 0xffffffffu, 0);
    RANGE(roundf, 0, 0xffffffffu, 0);
    RANGE(fabsf, 0, 0xffffffffu, 0);
    const uint32_t samples = exhaustive ? 20000000 : 1000000;
    double worst = 0;
    float at = 0, at2 = 0;
    state = 5;
    for (uint32_t i = 0; i < samples; i++) {
        const float x = i & 1 ? from_bits(next() & 0x7fffffffu) : uniform(0, 8), y = uniform(-6, 6);
        const double want = pow(x, y);
        const float got = hxr_powf(x, y), rounded = (float)want;
        if (!isfinite(rounded) || rounded == 0) {
            CHECK(canonical(got) == canonical(rounded), "powf(%a, %a) = %a", (double)x, (double)y, (double)got);
            continue;
        }
        const double e = ulps(got, want);
        if (e > worst) {
            worst = e;
            at = x;
            at2 = y;
        }
    }
    printf("  powf    max %.4f ulp at %a, %a\n", worst, (double)at, (double)at2);
    CHECK(worst <= 0.51, "powf: %.4f ulp at %a, %a", worst, (double)at, (double)at2);
    /* The double functions: both sides are within an ulp of the exact value. */
    uint64_t far[3] = {0};
    for (uint32_t i = 0; i < samples / 4; i++) {
        const double x = argument_d(i), y = i & 4 ? (double)uniform(-4, 4) : argument_d(i >> 3);
        const uint64_t d[3] = {distance_d(hxr_sin(x), sin(x)), distance_d(hxr_cos(x), cos(x)),
                               distance_d(hxr_pow(x, y), pow(x, y))};
        for (int k = 0; k < 3; k++)
            far[k] = d[k] > far[k] ? d[k] : far[k];
    }
    printf("  double  sin %llu, cos %llu, pow %llu ulp from the host's\n", (unsigned long long)far[0],
           (unsigned long long)far[1], (unsigned long long)far[2]);
    CHECK(far[0] <= 2 && far[1] <= 2 && far[2] <= 2, "double sin, cos or pow");
}
#endif

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "";
    if (!strcmp(mode, "--hashes")) {
        hash_all(MODE_PRINT);
        return 0;
    }
#ifdef __hexagon__
    if (!strcmp(mode, "--cycles")) {
        calls = 256;
        oracle();
        return 0;
    }
#endif
    edges();
    compare();
    hash_all(MODE_CHECK);
#ifdef __hexagon__
    copy();
    oracle();
#else
    accuracy_all(!strcmp(mode, "--exhaustive"));
#endif
    if (failures) {
        printf("FAIL guest math, %d checks\n", failures);
        return 1;
    }
    printf("PASS guest math\n");
    return 0;
}
