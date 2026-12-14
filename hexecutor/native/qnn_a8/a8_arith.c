/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Fast form for the a8 elementwise arithmetic ops (LINCLIP/ADD/MUL on U8); contract in a8.h.
 *
 * Exactness: every LUT/table entry and every direct evaluation uses the same float
 * expression, in the same order, as the portable handler in a8_exec.c. FP contraction
 * is off so no fused multiply-add changes a rounding.
 *  - LINCLIP: the output depends only on the input code, so a 256-entry LUT is built.
 *  - ADD/MUL: vector arithmetic computes each result directly. The scalar path can
 *    cache code pairs in 64 temporary VTCM blocks (p[6]/p[7]).
 * The scalar path walks runs of channels that stay inside one 32-channel block group,
 * so each run is one q16x_ptr call per tensor. Absent blocks read as 0 and skip writes,
 * as in the portable gather/scatter. Element-wise, so x may alias out. */
#pragma STDC FP_CONTRACT OFF
#include "a8.h"
#include "../qnn16/qnn16_ext.h"
#include <string.h>
#if defined(A8_ARITH_STATS) || defined(A8_QF_SELFCHECK)
#include <stdio.h>
#endif
#ifdef __HVX__
#include <hexagon_types.h>
#include "../qnn16/qnn16_hvx_lane_mask.h"
#endif


#ifdef A8_NOCHECK /* timing experiments only: skips the exactness fallback */
#define A8_PENDING_ANY(any) ((void)(any), 0)
#else
#define A8_PENDING_ANY(any) Q6_R_vextract_VR(any, 0)
#endif
typedef struct {
    Q16Exec *e;
    uint32_t kind, x, y, out, nb, nh, nw, nc;
    uint32_t px, py, po; /* padding.c of x, y, out: runs split at their 32-channel group edges */
    int binary;
    float so, zo_f;
    int memo;                /* ADD/MUL results memoised per (x, y) code pair in mb[] */
    uint16_t *mb[Q16_A8_MEMO_BLOCKS]; /* memo blocks (VTCM, p[6]/p[7]), 1024 entries each */
    const uint8_t *lut, *packed_lut; /* LINCLIP */
    float sxf, syf;          /* ADD/MUL operands: A = (float)(x - zxi) * sxf, B = (float)(y - zyi) * syf */
    int32_t zxi, zyi;
} ArithJob;

static const uint8_t arith_zero[32]; /* absent operand reads as code 0 */

static uint64_t arith_elems(Qnn16Shape s) { return (uint64_t)s.b * s.h * s.w * s.c; }
static float arith_f32(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}
/* clamp(floorf(v + 0.5f), 0, 255) without the floorf call (a libcall under -fno-builtin):
 * u < 1 floors to <= 0, u >= 255 to >= 255, and in between floor is truncation. */
static inline uint32_t arith_clamp_u8(float v) {
    const float u = v + 0.5f;
    return u < 1.0f ? 0u : u >= 255.0f ? 255u : (uint32_t)u;
}
static int arith_same_dims(Qnn16Shape p, Qnn16Shape q) {
    return p.b == q.b && p.h == q.h && p.w == q.w && p.c == q.c;
}

static void arith_make_lut(uint8_t *table, const Q16Op *o) {
    const float sx = arith_f32(o->p[0]), so = arith_f32(o->p[1]);
    const int32_t zx = (int32_t)o->p[2], zo = (int32_t)o->p[3];
    for (uint32_t i = 0; i < 256u; i++) {
        const int32_t centered = (int32_t)i - zx;
        const float v = ((float)centered * sx) / so + (float)zo;
        table[i] = (uint8_t)arith_clamp_u8(v);
    }
}

static void arith_pack_lut(uint8_t *packed, const uint8_t *table) {
    for (uint32_t bank = 0; bank < 8u; bank++) {
        /* vlut32 selects a pair of 64-byte halves and either byte parity. */
        const uint32_t offset = (bank / 4u) * 128u + (bank & 1u) * 64u + ((bank >> 1) & 1u);
        for (uint32_t i = 0; i < 32u; i++)
            packed[offset + 2u * i] = table[32u * bank + i];
    }
}

/* Key on the exact parameter words so reuse is independent of the graph
 * and the table preserves the scalar evaluation order. */
static const Q16A8Lut *arith_cached_lut(Q16A8LutCache *cache, const Q16Op *o) {
    for (uint32_t i = 0; i < cache->count; i++)
        if (!memcmp(cache->tables[i].parameters, o->p, sizeof cache->tables[i].parameters))
            return &cache->tables[i];
    const uint32_t capacity = sizeof cache->tables / sizeof cache->tables[0];
    Q16A8Lut *table = &cache->tables[cache->next];
    cache->next = (cache->next + 1u) % capacity;
    if (cache->count < capacity)
        cache->count++;
    memcpy(table->parameters, o->p, sizeof table->parameters);
    arith_make_lut(table->scalar, o);
    arith_pack_lut(table->packed, table->scalar);
    return table;
}

static void arith_run_lin(const uint8_t *src, uint8_t *dst, uint32_t n, const uint8_t *lut) {
    for (uint32_t i = 0; i < n; i++)
        dst[i] = lut[src[i]];
}

/* The reference's per-code operands, evaluated on demand. */
static inline float arith_xop(const ArithJob *j, uint32_t c) { return (float)((int32_t)c - j->zxi) * j->sxf; }
static inline float arith_yop(const ArithJob *j, uint32_t c) { return (float)((int32_t)c - j->zyi) * j->syf; }
static inline uint32_t arith_pair(const ArithJob *j, uint32_t xc, uint32_t yc) {
    const float a = arith_xop(j, xc), b = arith_yop(j, yc);
    return arith_clamp_u8(j->kind == Q16_ADD_U8 ? (a + b) / j->so + j->zo_f : (a * b) / j->so + j->zo_f);
}

/* Each entry is one 16-bit store of the same value whichever part computes it, so parts may share the memo. */
static void arith_run_memo(const ArithJob *j, const uint8_t *xs, const uint8_t *ys, uint8_t *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t k = ((uint32_t)xs[i] << 8) | ys[i];
        uint16_t *at = j->mb[k >> 10] + (k & 1023u);
        uint32_t m = *at;
        if (!m) {
            m = 0x100u | arith_pair(j, xs[i], ys[i]);
            *at = (uint16_t)m;
        }
        dst[i] = (uint8_t)m;
    }
}

static void arith_run_direct(const ArithJob *j, const uint8_t *xs, const uint8_t *ys, uint8_t *dst, uint32_t n) {
    if (j->kind == Q16_ADD_U8) {
        for (uint32_t i = 0; i < n; i++)
            dst[i] = (uint8_t)arith_clamp_u8((arith_xop(j, xs[i]) + arith_yop(j, ys[i])) / j->so + j->zo_f);
    } else {
        for (uint32_t i = 0; i < n; i++)
            dst[i] = (uint8_t)arith_clamp_u8((arith_xop(j, xs[i]) * arith_yop(j, ys[i])) / j->so + j->zo_f);
    }
}

/* Rows r = b * nh + y in [lo, hi); each row is walked pixel by pixel, channel run by run. */
static void arith_rows(const ArithJob *j, uint32_t lo, uint32_t hi) {
    Q16Exec *e = j->e;
    for (uint32_t r = lo; r < hi; r++) {
        uint32_t b = r / j->nh, y = r % j->nh;
        for (uint32_t x = 0; x < j->nw; x++)
            for (uint32_t c = 0; c < j->nc;) {
                uint32_t n = j->nc - c, g;
                g = 32u - ((c + j->px) & 31u);
                if (g < n) n = g;
                g = 32u - ((c + j->py) & 31u);
                if (g < n) n = g;
                g = 32u - ((c + j->po) & 31u);
                if (g < n) n = g;

                uint8_t *od = q16x_ptr(e, j->out, b, y, x, c);
                if (od) {
                    const uint8_t *xs = q16x_ptr(e, j->x, b, y, x, c);
                    xs = xs ? xs : arith_zero;
                    if (!j->binary) {
                        arith_run_lin(xs, od, n, j->lut);
                    } else {
                        const uint8_t *ys = q16x_ptr(e, j->y, b, y, x, c);
                        ys = ys ? ys : arith_zero;
                        if (j->memo)
                            arith_run_memo(j, xs, ys, od, n);
                        else
                            arith_run_direct(j, xs, ys, od, n);
                    }
                }
                c += n;
            }
    }
}

static void arith_rows_task(void *ctx, uint32_t part, uint32_t parts) {
    const ArithJob *j = ctx;
    uint32_t rows = j->nb * j->nh;
    arith_rows(j, (uint32_t)(((uint64_t)rows * part) / parts), (uint32_t)(((uint64_t)rows * (part + 1u)) / parts));
}

static void arith_clear_task(void *ctx, uint32_t part, uint32_t parts) {
    const ArithJob *j = ctx;
    for (uint32_t i = part; i < Q16_A8_MEMO_BLOCKS; i += parts) {
#ifdef __HVX__
        HVX_Vector *v = (HVX_Vector *)j->mb[i];
        for (uint32_t k = 0; k < 16u; k++)
            v[k] = Q6_V_vzero();
#else
        memset(j->mb[i], 0, 2048u);
#endif
    }
}

static void arith_dispatch(Q16Exec *e, Q16Task task, void *ctx) {
    if (e->parallel)
        e->parallel(task, ctx);
    else
        task(ctx, 0, 1);
}


#ifdef __HVX__
/* Block form for Crouton tensors with the same block layout: each vector holds four pixels
 * of 32 channels. Stores touch only logical lanes. LINCLIP uses a register lookup table.
 * ADD/MUL use qf32 and correct lanes near rounding boundaries in a per-worker spill slot. */
typedef struct {
    const ArithJob *j;
    const uint32_t *bx, *by, *bo;
    uint32_t blocks, nh, nw, nc, ph, pw, pc, H, W, C, B;
    uint8_t *table, *gdst;
    /* ADD/MUL qf32 form (arith_qf_vector): zero points, scales, 1 / so and zo + 2.5 */
    int32_t zx, zy;
    int mul255;
    float sx, sy, inv, c2, eps;
    int exact_int;   /* arith_int_vector: MUL k = sx * sy / so; ADD kx = sx / so, ky = sy / so */
    float k, kx, ky;
    /* arith_int_vector in Q.F fixed point: kq = k * 2^(F+17) (MUL) or kxq, kyq = kx, ky * 2^(F+9) (ADD),
     * cq = (zo + 2.5) * 2^F, epsq its margin in units of 2^-F (arith_vec), F in 16..24 */
    int32_t F, kq, kxq, kyq, cq, epsq;
    int flat; /* every lane of every block is logical: whole vectors over contiguous ranges */
} ArithVec;

static HVX_VectorPred arith_range_q(uint32_t lo, uint32_t hi) { /* lanes [lo, hi), 0 <= lo < hi <= 128 */
    return Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)hi), Q6_Q_vsetq_R((int)lo));
}


static inline HVX_Vector arith_splatf(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return Q6_V_vsplat_R((int)b);
}
/* Round x*y/255 for unsigned byte codes. The halfword intermediates fit
 * since x*y is at most 65025. Byte multiplies split even and odd lanes. */
static inline HVX_Vector arith_mul255(HVX_Vector x, HVX_Vector y) {
    const HVX_Vector bias = Q6_V_vsplat_R(0x00800080);
    const HVX_VectorPair p = Q6_Wuh_vmpy_VubVub(x, y);
    const HVX_Vector lo = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p), bias);
    const HVX_Vector hi = Q6_Vh_vadd_VhVh(Q6_V_hi_W(p), bias);
    const HVX_Vector even = Q6_Vh_vadd_VhVh(lo, Q6_Vuh_vlsr_VuhR(lo, 8));
    const HVX_Vector odd = Q6_Vh_vadd_VhVh(hi, Q6_Vuh_vlsr_VuhR(hi, 8));
    /* Extract the high byte of each halfword while interleaving the lanes. */
    return Q6_Vb_vshuffo_VbVb(odd, even);
}

/* One vector (128 codes) of ADD/MUL without division or memo. With A = (x - zx) * sx and
 * B = (y - zy) * sy, the reference rounds (A op B) / so + zo + 0.5 in five IEEE steps; this
 * estimates it in qf32 (products, 1 / so). Both have about six roundings of at most 2^-23 of the
 * largest intermediate M in output units (arith_vec: MUL 512 + |zo| while unsaturated, ADD
 * 255 (sx + sy) / so + |zo| + 3, since A + B may cancel), so they differ by under 12 * 2^-23 * M;
 * v->eps is 8 * 2^-23 * M doubled (at least 2^-10). A lane whose estimate is more than eps from an
 * integer has the reference's floor, and a lane estimated below -2 or above 258 saturates like the
 * reference. The other lanes take arith_pair through the worker’s VTCM spill slot. */
static HVX_Vector arith_int_vector(const ArithVec *v, HVX_Vector xv, HVX_Vector yv, uint8_t *spill);
static HVX_Vector arith_qf_vector(const ArithVec *v, HVX_Vector xv, HVX_Vector yv, uint8_t *spill) {
    if (v->mul255)
        return arith_mul255(xv, yv);
    if (v->exact_int)
        return arith_int_vector(v, xv, yv, spill);
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), two = Q6_V_vsplat_R(2), v255 = Q6_V_vsplat_R(255);
    const HVX_Vector vzx = Q6_V_vsplat_R(v->zx), vzy = Q6_V_vsplat_R(v->zy), vsx = arith_splatf(v->sx),
                     vsy = arith_splatf(v->sy), vc2 = arith_splatf(v->c2);
    const HVX_Vector vinv = Q6_Vqf32_vadd_VsfVsf(arith_splatf(v->inv), zero);
    const HVX_Vector eps = arith_splatf(v->eps), eps1 = arith_splatf(1.0f - v->eps), top = arith_splatf(262.0f);
    const HVX_Vector lo_sat = zero, hi_sat = arith_splatf(260.0f);
    const HVX_VectorPair xh = Q6_Wuh_vunpack_Vub(xv), yh = Q6_Wuh_vunpack_Vub(yv);
    HVX_Vector code[4], uns[4], any = zero;
    for (uint32_t q = 0; q < 4u; q++) {
        const HVX_VectorPair xw = Q6_Wuw_vunpack_Vuh(q < 2u ? Q6_V_lo_W(xh) : Q6_V_hi_W(xh));
        const HVX_VectorPair yw = Q6_Wuw_vunpack_Vuh(q < 2u ? Q6_V_lo_W(yh) : Q6_V_hi_W(yh));
        const HVX_Vector xi = q & 1u ? Q6_V_hi_W(xw) : Q6_V_lo_W(xw), yi = q & 1u ? Q6_V_hi_W(yw) : Q6_V_lo_W(yw);
        const HVX_Vector A = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(xi, vzx)), vsx);
        const HVX_Vector B = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(yi, vzy)), vsy);
        const HVX_Vector AB = v->j->kind == Q16_ADD_U8 ? Q6_Vqf32_vadd_Vqf32Vqf32(A, B) : Q6_Vqf32_vmpy_Vqf32Vqf32(A, B);
        const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(AB, vinv), vc2));
        const HVX_Vector tc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(t2, zero), top);
        const HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
        const HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
        HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(d, eps), Q6_Q_vcmp_gt_VsfVsf(eps1, d));
        safe = Q6_Q_or_QQ(safe, Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(lo_sat, t2), Q6_Q_vcmp_gt_VsfVsf(t2, hi_sat)));
        code[q] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(n2, two), zero), v255);
        uns[q] = Q6_V_vand_QR(Q6_Q_not_Q(safe), 1);
        any = Q6_V_vor_VV(any, uns[q]);
    }
    HVX_Vector res = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(code[3], code[2]), Q6_Vh_vpack_VwVw_sat(code[1], code[0]));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 64));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 32));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 16));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 8));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 4));
    if (A8_PENDING_ANY(any)) {
        volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
        sv[0] = xv;
        sv[1] = yv;
        sv[2] = res;
        volatile uint8_t *b = (volatile uint8_t *)spill;
        for (uint32_t q = 0; q < 4u; q++) {
            uint32_t pending = q16_hvx_word_mask(Q6_Q_vcmp_eq_VwVw(uns[q], one));
            while (pending) {
                const uint32_t k = q * 32u + (uint32_t)__builtin_ctz(pending);
                b[256u + k] = (uint8_t)arith_pair(v->j, b[k], b[128u + k]);
                pending &= pending - 1u;
            }
        }
        res = sv[2];
    }
    return res;
}

/* ADD and MUL (without mul255) from the exact integer differences dx = x - zx, dy = y - zy
 * (|d| <= 255), in Q.F fixed point (arith_vec picks F so every intermediate fits in int32):
 *   MUL: t2 = hi(P << 14, kq) + cq, P = dx * dy exact (|P| <= 65025), kq = k * 2^(F+17)
 *   ADD: t2 = hi(dx << 22, kxq) + hi(dy << 22, kyq) + cq, kxq, kyq = kx, ky * 2^(F+9)
 * hi(a, b) = (a * b) >> 31 by vmpye + vmpyo:<<1:sat:shift, within 2 units of 2^-F;
 * cq = (zo + 2.5) * 2^F. k = fl(fl(sx * sy) / so), kx = fl(sx / so), ky = fl(sy / so) carry at most
 * two float roundings, so the estimate is within 2^-23 * M + 6 * 2^-F of the exact value (M of
 * arith_vec), and the reference's five round-to-nearest steps within 5 * 2^-24 * M: epsq =
 * 4 * 2^-23 * M + 9 units of 2^-F covers both (arith_vec; F >= 16). A lane is safe when t2 is
 * below 0 or above 260 (saturated either way) or its fraction is more than epsq from an integer;
 * others take the float reference through the spill slot. Lanes stay in byte order through
 * even/odd halfword words. A8_QF_SELFCHECK checks every (x, y) pair of each op on the simulator. */
static inline HVX_Vector arith_hi32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vw_vmpyoacc_VwVwVh_s1_sat_shift(Q6_Vw_vmpye_VwVuh(a, b), a, b);
}
/* The codes of one vector; uns[2h + p] gets the unsafe lanes (words 0 or 1) of half h, parity p,
 * also ORed into *anyv. */
static inline __attribute__((always_inline)) HVX_Vector arith_int_core(const ArithVec *v, HVX_Vector xv, HVX_Vector yv,
                                                                      HVX_Vector *anyv, HVX_Vector *uns) {
    const HVX_Vector vkq = Q6_V_vsplat_R(v->kq), vkxq = Q6_V_vsplat_R(v->kxq), vkyq = Q6_V_vsplat_R(v->kyq);
    const HVX_Vector vcq = Q6_V_vsplat_R(v->cq), vtwo = Q6_V_vsplat_R(2), vfrac = Q6_V_vsplat_R((1 << v->F) - 1);
    /* safe fraction: d in (epsq, 2^F - epsq), i.e. (d - epsq - 1) mod 2^F <= 2^F - 2 epsq - 2;
     * saturated: t2 outside [0, 260 * 2^F] (unsigned compare) */
    const HVX_Vector veps = Q6_V_vsplat_R(v->epsq + 1), vbound = Q6_V_vsplat_R((1 << v->F) - 2 * v->epsq - 1);
    const HVX_Vector vhi = Q6_V_vsplat_R(260 << v->F);
    const HVX_Vector vzx = Q6_V_vsplat_R((int)(((uint32_t)v->zx & 0xffffu) * 0x10001u));
    const HVX_Vector vzy = Q6_V_vsplat_R((int)(((uint32_t)v->zy & 0xffffu) * 0x10001u));
    const int add = v->j->kind == Q16_ADD_U8, F = v->F;
    const HVX_VectorPair xh = Q6_Wuh_vunpack_Vub(xv), yh = Q6_Wuh_vunpack_Vub(yv);
    HVX_Vector half[2], any = *anyv;
    for (uint32_t h = 0; h < 2u; h++) {
        const HVX_Vector dx = Q6_Vh_vsub_VhVh(h ? Q6_V_hi_W(xh) : Q6_V_lo_W(xh), vzx);
        const HVX_Vector dy = Q6_Vh_vsub_VhVh(h ? Q6_V_hi_W(yh) : Q6_V_lo_W(yh), vzy);
        /* lo: even halfword lanes, hi: odd */
        const HVX_VectorPair P = add ? Q6_Ww_vsxt_Vh(dx) : Q6_Ww_vmpy_VhVh(dx, dy);
        const HVX_VectorPair Py = add ? Q6_Ww_vsxt_Vh(dy) : P;
        HVX_Vector code[2];
        for (uint32_t par = 0; par < 2u; par++) {
            const HVX_Vector p = par ? Q6_V_hi_W(P) : Q6_V_lo_W(P);
            HVX_Vector t2;
            if (add) {
                const HVX_Vector py = par ? Q6_V_hi_W(Py) : Q6_V_lo_W(Py);
                t2 = Q6_Vw_vadd_VwVw(arith_hi32(Q6_Vw_vasl_VwR(p, 22), vkxq), arith_hi32(Q6_Vw_vasl_VwR(py, 22), vkyq));
            } else {
                t2 = arith_hi32(Q6_Vw_vasl_VwR(p, 14), vkq);
            }
            t2 = Q6_Vw_vadd_VwVw(t2, vcq);
            const HVX_Vector r = Q6_V_vand_VV(Q6_Vw_vsub_VwVw(t2, veps), vfrac);
            const HVX_VectorPred safe = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VuwVuw(vbound, r), Q6_Q_vcmp_gt_VuwVuw(t2, vhi));
            /* |t2| < 2^30 and F >= 16: the code fits a halfword; the byte pack saturates it */
            code[par] = Q6_Vw_vsub_VwVw(Q6_Vw_vasr_VwR(t2, F), vtwo);
            uns[2u * h + par] = Q6_V_vand_QnR(safe, 1);
            any = Q6_V_vor_VV(any, uns[2u * h + par]);
        }
        half[h] = Q6_Vh_vshuffe_VhVh(code[1], code[0]);
    }
    *anyv = any;
    return Q6_Vub_vpack_VhVh_sat(half[1], half[0]);
}

static HVX_Vector arith_int_vector(const ArithVec *v, HVX_Vector xv, HVX_Vector yv, uint8_t *spill) {
    HVX_Vector uns[4], any = Q6_V_vzero();
    HVX_Vector res = arith_int_core(v, xv, yv, &any, uns);
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 64));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 32));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 16));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 8));
    any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 4));
    if (A8_PENDING_ANY(any)) {
        /* Operands, codes and the unsafe lanes as bytes in lane order in this worker's 512-byte
         * VTCM spill slot; 64-bit scans find the lanes for the scalar reference. */
        volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
        sv[0] = xv;
        sv[1] = yv;
        sv[2] = res;
        sv[3] = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vshuffe_VhVh(uns[3], uns[2]), Q6_Vh_vshuffe_VhVh(uns[1], uns[0]));
        volatile uint8_t *b = (volatile uint8_t *)spill;
        const volatile uint64_t *m = (const volatile uint64_t *)(spill + 384u);
        for (uint32_t w = 0; w < 16u; w++) {
            uint64_t bits = m[w];
            while (bits) {
                const uint32_t z = (uint32_t)__builtin_ctzll(bits), k = w * 8u + z / 8u;
                b[256u + k] = (uint8_t)arith_pair(v->j, b[k], b[128u + k]);
                bits &= ~(0xffull << (z & ~7u));
            }
        }
        res = sv[2];
    }
    return res;
}

/* Scalar form for callers with more workers than there are spill slots. */
static void arith_block_scalar(const ArithJob *j, const uint8_t *xb, const uint8_t *yb, uint8_t *ob,
                               uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, uint32_t j0, uint32_t j1) {
    for (uint32_t r = r0; r < r1; r++)
        for (uint32_t c = c0; c < c1; c++)
            for (uint32_t ch = j0; ch < j1; ch++) {
                const uint32_t at = (r * 8u + c) * 32u + ch;
                ob[at] = yb ? (uint8_t)arith_pair(j, xb[at], yb[at]) : j->lut[xb[at]];
            }
}

/* Eight disjoint 32-entry banks cover all byte codes. The OR forms
 * preserve the lookup result for lanes that belong to the earlier banks. */
static inline HVX_Vector arith_byte_lut(HVX_Vector codes, const HVX_Vector *table) {
    const HVX_Vector lo = table[0], hi = table[1];
    HVX_Vector val = Q6_Vb_vlut32_VbVbI(codes, lo, 0);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, lo, 1);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, lo, 2);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, lo, 3);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, hi, 4);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, hi, 5);
    val = Q6_Vb_vlut32or_VbVbVbI(val, codes, hi, 6);
    return Q6_Vb_vlut32or_VbVbVbI(val, codes, hi, 7);
}

static void arith_flat_task(void *ctx, uint32_t part, uint32_t parts) {
    const ArithVec *v = ctx;
    const ArithJob *j = v->j;
    uint8_t *vtcm = j->e->vtcm, *spill = v->gdst + part * 512u;
    const uint32_t n = v->blocks * 16u, v0 = n * part / parts, v1 = n * (part + 1u) / parts;
    uint32_t i0 = v0;
    if (v->by && v->exact_int) {
        /* Four vectors per pending test; a group with an unsafe lane is redone vector by vector. */
        for (; i0 + 4u <= v1; i0 += 4u) {
            HVX_Vector x[4], y[4], any = Q6_V_vzero();
            for (uint32_t g = 0; g < 4u; g++) {
                const uint32_t i = i0 + g, at = (i & 15u) * 128u;
                x[g] = *(const HVX_Vector *)(vtcm + v->bx[i >> 4] + at);
                y[g] = *(const HVX_Vector *)(vtcm + v->by[i >> 4] + at);
                HVX_Vector uns[4];
                *(HVX_Vector *)(vtcm + v->bo[i >> 4] + at) = arith_int_core(v, x[g], y[g], &any, uns);
            }
            any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 64));
            any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 32));
            any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 16));
            any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 8));
            any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 4));
            if (A8_PENDING_ANY(any))
                for (uint32_t g = 0; g < 4u; g++) {
                    const uint32_t i = i0 + g;
                    *(HVX_Vector *)(vtcm + v->bo[i >> 4] + (i & 15u) * 128u) = arith_int_vector(v, x[g], y[g], spill);
                }
        }
    }
    if (v->by) {
        for (uint32_t i = i0; i < v1; i++) {
            const uint32_t at = (i & 15u) * 128u;
            const HVX_Vector x = *(const HVX_Vector *)(vtcm + v->bx[i >> 4] + at);
            const HVX_Vector y = *(const HVX_Vector *)(vtcm + v->by[i >> 4] + at);
            *(HVX_Vector *)(vtcm + v->bo[i >> 4] + at) = arith_qf_vector(v, x, y, spill);
        }
    } else {
        const HVX_Vector *table = (const HVX_Vector *)v->table;
        for (uint32_t i = v0; i < v1; i++) {
            const uint32_t at = (i & 15u) * 128u;
            *(HVX_Vector *)(vtcm + v->bo[i >> 4] + at) = arith_byte_lut(*(const HVX_Vector *)(vtcm + v->bx[i >> 4] + at), table);
        }
    }
}

static void arith_vec_task(void *ctx, uint32_t part, uint32_t parts) {
    const ArithVec *v = ctx;
    const ArithJob *j = v->j;
    for (uint32_t i = part; i < v->blocks; i += parts) {
        const uint32_t oo = v->bo[i];
        if (oo == Q16P_NONE)
            continue;
        uint32_t t = i / v->nc;
        const uint32_t cg = i % v->nc, bxi = t % v->nw;
        t /= v->nw;
        const uint32_t byi = t % v->nh, b = t / v->nh;
        if (b >= v->B)
            continue;
        /* Logical rows, columns and channels inside this block. */
        const int32_t r0 = (int32_t)v->ph - (int32_t)byi * 8, r1 = r0 + (int32_t)v->H;
        const int32_t c0 = (int32_t)v->pw - (int32_t)bxi * 8, c1 = c0 + (int32_t)v->W;
        const int32_t j0 = (int32_t)v->pc - (int32_t)cg * 32, j1 = j0 + (int32_t)v->C;
#define CL(a, m) ((uint32_t)((a) < 0 ? 0 : (a) > (m) ? (m) : (a)))
        const uint32_t R0 = CL(r0, 8), R1 = CL(r1, 8), C0 = CL(c0, 8), C1 = CL(c1, 8), J0 = CL(j0, 32), J1 = CL(j1, 32);
#undef CL
        if (R0 >= R1 || C0 >= C1 || J0 >= J1)
            continue;
        uint8_t *ob = j->e->vtcm + oo;
        const uint8_t *xb = j->e->vtcm + v->bx[i], *yb = v->by ? j->e->vtcm + v->by[i] : 0;
        if (yb && parts > 4u) {
            arith_block_scalar(j, xb, yb, ob, R0, R1, C0, C1, J0, J1);
            continue;
        }
        /* Lane predicate per column parity: channels [J0, J1) of pixels [C0, C1). */
        HVX_Vector cm = Q6_V_vand_QR(arith_range_q(J0, J1), 0x01010101);
        cm = Q6_V_vor_VV(Q6_V_vor_VV(cm, Q6_V_vror_VR(cm, 32)), Q6_V_vor_VV(Q6_V_vror_VR(cm, 64), Q6_V_vror_VR(cm, 96)));
        const HVX_VectorPred qch = Q6_Q_vand_VR(cm, 0x01010101);
        HVX_VectorPred q[2];
        int live[2];
        for (uint32_t h = 0; h < 2u; h++) {
            const int32_t lo = (int32_t)C0 - 4 * (int32_t)h, hi = (int32_t)C1 - 4 * (int32_t)h;
            const uint32_t L = lo < 0 ? 0u : lo > 4 ? 4u : (uint32_t)lo, Hh = hi < 0 ? 0u : hi > 4 ? 4u : (uint32_t)hi;
            live[h] = L < Hh;
            q[h] = live[h] ? Q6_Q_and_QQ(qch, arith_range_q(L * 32u, Hh * 32u)) : qch;
        }
        for (uint32_t vi = R0 * 2u; vi < R1 * 2u; vi++) {
            const uint32_t h = vi & 1u;
            if (!live[h])
                continue;
            const HVX_Vector x = *(const HVX_Vector *)(xb + vi * 128u);
            const HVX_Vector codes =
                yb ? arith_qf_vector(v, x, *(const HVX_Vector *)(yb + vi * 128u), v->gdst + part * 512u)
                   : arith_byte_lut(x, (const HVX_Vector *)v->table);
            Q6_vmem_QRIV(q[h], ob + vi * 128u, codes);
        }
    }
}

static int arith_same_layout(const Q16Tensor *a, const Q16Tensor *b) {
    return !a->direct && !b->direct && a->dtype == b->dtype && arith_same_dims(a->dims, b->dims) &&
           arith_same_dims(a->full, b->full) && arith_same_dims(a->padding, b->padding) &&
           a->block_count == b->block_count;
}

/* Returns 1 when the block form ran. */
static int arith_vec(Q16Exec *e, const Q16Op *o, const ArithJob *job) {
    const Q16Program *p = e->program;
    const Q16Tensor *X = &p->tensors[o->x], *Y = job->binary ? &p->tensors[o->y] : X, *O = &p->tensors[o->out];
    if (!arith_same_layout(X, O) || !arith_same_layout(Y, O) || X->padding.b)
        return 0;

    const uint32_t *bx = p->words + X->block_first, *by = job->binary ? p->words + Y->block_first : 0;
    const uint32_t *bo = p->words + O->block_first;
    for (uint32_t i = 0; i < O->block_count; i++) {
        if (bo[i] == Q16P_NONE)
            continue;
        if (bx[i] == Q16P_NONE || bx[i] == bo[i] || (by && (by[i] == Q16P_NONE || by[i] == bo[i])))
            return 0;
    }
    ArithVec v;
    q16_a8_zero(&v, sizeof v);
    v.j = job;
    v.bx = bx;
    v.by = by;
    v.bo = bo;
    v.blocks = O->block_count;
    v.nh = (O->full.h + 7u) / 8u;
    v.nw = (O->full.w + 7u) / 8u;
    v.nc = (O->full.c + 31u) / 32u;
    v.ph = O->padding.h;
    v.pw = O->padding.w;
    v.pc = O->padding.c;
    v.H = O->dims.h;
    v.W = O->dims.w;
    v.C = O->dims.c;
    v.B = O->dims.b;
    if (v.blocks != O->full.b * v.nh * v.nw * v.nc)
        return 0;
    v.flat = arith_same_dims(O->dims, O->full) && !(O->padding.b | O->padding.h | O->padding.w | O->padding.c) &&
             !(O->full.h & 7u) && !(O->full.w & 7u) && !(O->full.c & 31u);
    for (uint32_t i = 0; v.flat && i < O->block_count; i++)
        v.flat = bo[i] != Q16P_NONE;
    v.gdst = e->vtcm + Q16P_COMPLETION_OFFSET;
    if (job->binary) {
        v.sx = arith_f32(o->p[0]);
        v.sy = arith_f32(o->p[1]);
        v.inv = 1.0f / job->so;
        v.c2 = job->zo_f + 2.5f;
        v.zx = (int32_t)o->p[3];
        v.zy = (int32_t)o->p[4];
        /* hx * hy / 255 stays at least 1/510 away from a half-code.
         * With a normal input scale in this range, the FP32 reference's
         * rounding error is below 0.001 code. */
        v.mul255 = job->kind == Q16_MUL_U8 && o->p[0] == o->p[2] && o->p[1] == 0x3b808081u &&
                   !(o->p[3] | o->p[4] | o->p[5]) && v.sx >= 0x1p-30f && v.sx <= 0x1p30f;
        /* arith_int_vector: zero points that keep x - zx and y - zy in 0..255 in magnitude, finite k. */
        if (!v.mul255 && o->p[3] <= 255u && o->p[4] <= 255u) {
            v.k = v.sx * v.sy / job->so;
            v.kx = v.sx / job->so;
            v.ky = v.sy / job->so;
            const float k = job->kind == Q16_MUL_U8 ? v.k : v.kx + v.ky;
            v.exact_int = k == k && k - k == 0.0f && (job->kind == Q16_MUL_U8 ? v.k != 0.0f : 1);
            /* Largest F <= 24 keeping |t2| (and each high product) below 2^30; F < 16 is too coarse. */
            const float zabs = job->zo_f < 0.0f ? -job->zo_f : job->zo_f;
            const float span = (job->kind == Q16_MUL_U8 ? 65025.0f * v.k : 255.0f * (v.kx + v.ky)) + zabs + 3.0f;
            const float kmax = job->kind == Q16_MUL_U8 ? v.k * 131072.0f : (v.kx > v.ky ? v.kx : v.ky) * 512.0f;
            int32_t F = 24;
            while (F >= 16 && !(span * (float)(1 << F) < 1073741824.0f && kmax * (float)(1 << F) < 2147483520.0f))
                F--;
            if (F < 16 || !v.exact_int) {
                v.exact_int = 0;
            } else {
                v.F = F;
                v.kq = (int32_t)(v.k * 131072.0f * (float)(1 << F) + 0.5f);
                v.kxq = (int32_t)(v.kx * 512.0f * (float)(1 << F) + 0.5f);
                v.kyq = (int32_t)(v.ky * 512.0f * (float)(1 << F) + 0.5f);
                v.cq = (int32_t)((job->zo_f + 2.5f) * (float)(1 << F));
            }
        }
        const float zo_abs = job->zo_f < 0.0f ? -job->zo_f : job->zo_f;
        const float M = job->kind == Q16_ADD_U8 ? 255.0f * (v.sx + v.sy) / job->so + zo_abs + 3.0f : 512.0f + zo_abs;
        v.eps = 16.0f * 0x1p-23f * M;
        if (v.eps < 0x1p-10f)
            v.eps = 0x1p-10f;
        if (!(v.eps <= 0.25f)) /* too wide a margin (or NaN): the scalar form */
            return 0;
        /* arith_int_vector: the reference's five roundings (2^-24 each of at most M) and the
         * estimate's float k (at most two roundings of its terms, also bounded by M) stay under
         * 4 * 2^-23 * M; the fixed point adds at most 6 * 2^-F (8 counted). */
        if (v.exact_int)
            v.epsq = (int32_t)(4.0f * 0x1p-23f * M * (float)(1 << v.F)) + 9;
    } else {
        v.table = v.gdst + 1024u;
        if (job->packed_lut)
            memcpy(v.table, job->packed_lut, 256u);
        else
            arith_pack_lut(v.table, job->lut);
    }
#ifdef A8_QF_SELFCHECK /* simulator only: every (x, y) pair of this op through arith_qf_vector */
    if (job->binary) {
        uint32_t bad = 0;
        uint8_t *sp = v.gdst; /* 512 bytes of the completion tile */
        for (uint32_t x0 = 0; x0 < 256u; x0++)
            for (uint32_t y0 = 0; y0 < 256u; y0 += 128u) {
                volatile uint8_t *b = (volatile uint8_t *)sp;
                for (uint32_t k = 0; k < 128u; k++)
                    b[k] = (uint8_t)x0, b[128u + k] = (uint8_t)(y0 + k);
                const HVX_Vector xv = ((volatile HVX_Vector *)sp)[0], yv = ((volatile HVX_Vector *)sp)[1];
                ((volatile HVX_Vector *)sp)[2] = arith_qf_vector(&v, xv, yv, sp + 512u);
                for (uint32_t k = 0; k < 128u; k++)
                    bad += b[256u + k] != (uint8_t)arith_pair(job, x0, y0 + k);
            }
        printf("A8QF kind %u eps %g: %u of 65536 pairs differ\n", (unsigned)job->kind, (double)v.eps, (unsigned)bad);
    }
#endif
    arith_dispatch(e, v.flat && e->parallel ? arith_flat_task : arith_vec_task, &v);
    return 1;
}
#endif

int q16_a8_arith_fast(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    (void)cursor;
    const int binary = o->kind == Q16_ADD_U8 || o->kind == Q16_MUL_U8;
    if (!binary && o->kind != Q16_LINCLIP_U8)
        return 0;
    const Q16Program *p = e->program;
    const uint32_t nt = p->header->tensors;
    if (o->x >= nt || o->out >= nt || (binary && o->y >= nt))
        return 0;
    const Qnn16Shape s = p->tensors[o->x].dims;
    if (!arith_same_dims(s, p->tensors[o->out].dims) || (binary && !arith_same_dims(s, p->tensors[o->y].dims)))
        return 0;
    const uint64_t n = arith_elems(s);
    if (!n)
        return 1;

    ArithJob job;
    q16_a8_zero(&job, sizeof job);
    job.e = e;
    job.kind = o->kind;
    job.x = o->x;
    job.y = binary ? o->y : o->x;
    job.out = o->out;
    job.nb = s.b;
    job.nh = s.h;
    job.nw = s.w;
    job.nc = s.c;
    job.px = p->tensors[o->x].padding.c;
    job.py = binary ? p->tensors[o->y].padding.c : 0u;
    job.po = p->tensors[o->out].padding.c;
    job.binary = binary;

    uint8_t lut[256];
    if (!binary) {
        if (e->a8_luts) {
            const Q16A8Lut *table = arith_cached_lut(e->a8_luts, o);
            job.lut = table->scalar;
            job.packed_lut = table->packed;
        } else {
            arith_make_lut(lut, o);
            job.lut = lut;
        }
    } else {
        const float sx = arith_f32(o->p[0]), sy = arith_f32(o->p[1]);
        const int32_t zx = (int32_t)o->p[3], zy = (int32_t)o->p[4], zo = (int32_t)o->p[5];
        job.so = arith_f32(o->p[2]);
        job.zo_f = (float)zo;
        job.sxf = sx;
        job.syf = sy;
        job.zxi = zx;
        job.zyi = zy;
    }
#ifdef __HVX__
    /* The engine uses four parts and each part has its own spill slot. */
    if (arith_vec(e, o, &job))
        goto done;
#endif
    /* The scalar path may use a pair memo. Vector arithmetic produces codes directly. */
    if (binary && o->p[7] == Q16_A8_MEMO_BLOCKS) {
        job.memo = 1;
        for (uint32_t i = 0; i < Q16_A8_MEMO_BLOCKS; i++)
            job.mb[i] = (uint16_t *)(e->vtcm + p->words[o->p[6] + i]);
        arith_dispatch(e, arith_clear_task, &job);
    }
    arith_dispatch(e, arith_rows_task, &job);
#ifdef __HVX__
done:
#endif
#ifdef A8_ARITH_STATS /* simulator-only: distinct operand codes and pairs (sim test QNN16_SIM_CFLAGS) */
    if (binary) {
        static uint8_t seen[65536];
        uint32_t hx[256] = {0}, hy[256] = {0}, pairs = 0, dx = 0, dy = 0;
        memset(seen, 0, sizeof seen);
        for (uint32_t b = 0; b < s.b; b++)
            for (uint32_t yy = 0; yy < s.h; yy++)
                for (uint32_t xx = 0; xx < s.w; xx++)
                    for (uint32_t c = 0; c < s.c; c++) {
                        const uint8_t *px = q16x_ptr(e, o->x, b, yy, xx, c), *py = q16x_ptr(e, o->y, b, yy, xx, c);
                        uint32_t a = px ? *px : 0, bb = py ? *py : 0;
                        hx[a]++, hy[bb]++;
                        pairs += !seen[a << 8 | bb];
                        seen[a << 8 | bb] = 1;
                    }
        for (uint32_t i = 0; i < 256u; i++)
            dx += hx[i] != 0, dy += hy[i] != 0;
        printf("A8STAT kind %u n %u distinct x %u y %u pairs %u\n", (unsigned)o->kind, (unsigned)n, (unsigned)dx,
               (unsigned)dy, (unsigned)pairs);
    }
#endif
    return 1;
}
