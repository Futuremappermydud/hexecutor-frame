/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Fast form for the a8 elementwise arithmetic ops (LINCLIP/ADD/MUL on U8); contract in a8.h.
 *
 * Exactness: every LUT/table entry and every direct evaluation uses the same float
 * expression, in the same order, as the portable handler in a8_exec.c. FP contraction
 * is off so no fused multiply-add changes a rounding.
 *  - LINCLIP: the output depends only on the input code, so a 256-entry LUT is built.
 *  - ADD/MUL: the output depends only on the (x, y) code pair: each pair is evaluated
 *    once from the per-code operands a[] and b[] and memoised in 64 dead VTCM blocks
 *    (p[6]/p[7]; a DDR memo was slower on the device than evaluating every element).
 * Pixels are walked as runs of channels that stay inside one 32-channel block group,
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
#include <hvx_hexagon_protos.h>
#endif


typedef struct {
    Q16Exec *e;
    uint32_t kind, x, y, out, nb, nh, nw, nc;
    uint32_t px, py, po; /* padding.c of x, y, out: runs split at their 32-channel group edges */
    int binary;
    float so, zo_f;
    int memo;                /* ADD/MUL results memoised per (x, y) code pair in mb[] */
    uint16_t *mb[Q16_A8_MEMO_BLOCKS]; /* memo blocks (VTCM, p[6]/p[7]), 1024 entries each */
    uint8_t lut[256];        /* LINCLIP */
    float a[256], bop[256];  /* ADD/MUL: exact per-code operands (x and y) */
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

static void arith_run_lin(const uint8_t *src, uint8_t *dst, uint32_t n, const uint8_t *lut) {
    for (uint32_t i = 0; i < n; i++)
        dst[i] = lut[src[i]];
}

static inline uint32_t arith_pair(const ArithJob *j, uint32_t xc, uint32_t yc) {
    return arith_clamp_u8(j->kind == Q16_ADD_U8 ? (j->a[xc] + j->bop[yc]) / j->so + j->zo_f
                                                : (j->a[xc] * j->bop[yc]) / j->so + j->zo_f);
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
            dst[i] = (uint8_t)arith_clamp_u8((j->a[xs[i]] + j->bop[ys[i]]) / j->so + j->zo_f);
    } else {
        for (uint32_t i = 0; i < n; i++)
            dst[i] = (uint8_t)arith_clamp_u8((j->a[xs[i]] * j->bop[ys[i]]) / j->so + j->zo_f);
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
/* Block form, when x, y and out are Crouton tensors with one block layout and no shared blocks
 * (all of this program's LINCLIP/ADD/MUL): each 2048-byte block is 16 vectors of 4 pixels x 32
 * channels; codes are looked up with vgather and only logical lanes are stored (predicated).
 *  - LINCLIP: 256 halfword table (the LUT) in the completion tile at +1024.
 *  - ADD/MUL: the pair memo (contiguous, 128 KiB). A gathered 0 is a miss: a vector with a miss
 *    has its missing lanes computed scalar (filling the memo, padding lanes too, so a recurring
 *    padding pair costs once) and their logical lanes stored again.
 * Gather results land in this part's 256 bytes of the completion tile (idle outside HMX ops). */
typedef struct {
    const ArithJob *j;
    const uint32_t *bx, *by, *bo;
    uint32_t blocks, nh, nw, nc, ph, pw, pc, H, W, C, B;
    uint8_t *memo, *table, *gdst;
    /* ADD/MUL qf32 form (arith_qf_vector): zero points, scales, 1 / so and zo + 2.5 */
    int qf;
    int32_t zx, zy;
    float sx, sy, inv, c2, eps;
} ArithVec;

static HVX_VectorPred arith_range_q(uint32_t lo, uint32_t hi) { /* lanes [lo, hi), 0 <= lo < hi <= 128 */
    return Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)hi), Q6_Q_vsetq_R((int)lo));
}


static inline HVX_Vector arith_splatf(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return Q6_V_vsplat_R((int)b);
}
/* One vector (128 codes) of ADD/MUL without division or memo. With A = (x - zx) * sx and
 * B = (y - zy) * sy, the reference rounds (A op B) / so + zo + 0.5 in five IEEE steps; this
 * estimates it in qf32 (products, 1 / so). Both have about six roundings of at most 2^-23 of the
 * largest intermediate M in output units (arith_vec: MUL 512 + |zo| while unsaturated, ADD
 * 255 (sx + sy) / so + |zo| + 3, since A + B may cancel), so they differ by under 12 * 2^-23 * M;
 * v->eps is 8 * 2^-23 * M doubled (at least 2^-10). A lane whose estimate is more than eps from an
 * integer has the reference's floor, and a lane estimated below -2 or above 258 saturates like the
 * reference. The other lanes take arith_pair through `spill` (512 bytes). */
static HVX_Vector arith_qf_vector(const ArithVec *v, HVX_Vector xv, HVX_Vector yv, uint8_t *spill) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), two = Q6_V_vsplat_R(2), v255 = Q6_V_vsplat_R(255);
    const HVX_Vector vzx = Q6_V_vsplat_R(v->zx), vzy = Q6_V_vsplat_R(v->zy), vsx = arith_splatf(v->sx),
                     vsy = arith_splatf(v->sy), vc2 = arith_splatf(v->c2), fone = arith_splatf(1.0f);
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
        HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
        HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
        const HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(zero, d);
        n2 = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(n2, one), n2);
        d = Q6_V_vmux_QVV(neg, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(d, fone)), d);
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
    if (Q6_R_vextract_VR(any, 0)) {
        volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
        sv[0] = xv;
        sv[1] = yv;
        sv[2] = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(uns[3], uns[2]), Q6_Vh_vpack_VwVw_sat(uns[1], uns[0]));
        sv[3] = res;
        volatile uint8_t *b = (volatile uint8_t *)spill;
        for (uint32_t k = 0; k < 128u; k++)
            if (b[256u + k])
                b[384u + k] = (uint8_t)arith_pair(v->j, b[k], b[128u + k]);
        res = sv[3];
    }
    return res;
}

/* Scalar redo of one block: fill the memo for every lane, store the logical lanes. */
static void arith_block_scalar(const ArithVec *v, const uint8_t *xb, const uint8_t *yb, uint8_t *ob, uint32_t r0,
                               uint32_t r1, uint32_t c0, uint32_t c1, uint32_t j0, uint32_t j1) {
    const ArithJob *j = v->j;
    uint16_t *memo = (uint16_t *)v->memo;
    if (!memo) { /* LINCLIP */
        for (uint32_t r = r0; r < r1; r++)
            for (uint32_t c = c0; c < c1; c++)
                for (uint32_t ch = j0; ch < j1; ch++) {
                    const uint32_t at = (r * 8u + c) * 32u + ch;
                    ob[at] = j->lut[xb[at]];
                }
        return;
    }
    for (uint32_t r = 0; r < 8u; r++)
        for (uint32_t c = 0; c < 8u; c++)
            for (uint32_t ch = 0; ch < 32u; ch++) {
                const uint32_t at = (r * 8u + c) * 32u + ch, k = ((uint32_t)xb[at] << 8) | yb[at];
                uint32_t m = memo[k];
                if (!m) {
                    m = 0x100u | arith_pair(j, xb[at], yb[at]);
                    memo[k] = (uint16_t)m;
                }
                if (r >= r0 && r < r1 && c >= c0 && c < c1 && ch >= j0 && ch < j1)
                    ob[at] = (uint8_t)m;
            }
}

/* Memo misses of one vector (gathered halfwords in got[0..128), lane order): fill the memo
 * and store the logical lanes (pixel col0 + lane / 32, channel lane % 32). */
static void arith_lanes_scalar(const ArithVec *v, const uint8_t *xs, const uint8_t *ys, uint8_t *os,
                               const uint16_t *got, int row_live, uint32_t col0, uint32_t c0, uint32_t c1,
                               uint32_t j0, uint32_t j1) {
    uint16_t *memo = (uint16_t *)v->memo;
    const volatile uint32_t *gw = (const volatile uint32_t *)got;
    for (uint32_t w = 0; w < 64u; w++) {
        const uint32_t pair = gw[w];
        if ((pair & 0xffffu) && (pair >> 16))
            continue;
        for (uint32_t e = 2u * w; e < 2u * w + 2u; e++) {
            if ((e & 1u ? pair >> 16 : pair & 0xffffu))
                continue;
            const uint32_t k = ((uint32_t)xs[e] << 8) | ys[e];
            uint32_t m = memo[k];
            if (!m) {
                m = 0x100u | arith_pair(v->j, xs[e], ys[e]);
                memo[k] = (uint16_t)m;
            }
            const uint32_t col = col0 + e / 32u, ch = e % 32u;
            if (row_live && col >= c0 && col < c1 && ch >= j0 && ch < j1)
                os[e] = (uint8_t)m;
        }
    }
}

static void arith_vec_task(void *ctx, uint32_t part, uint32_t parts) {
    const ArithVec *v = ctx;
    const ArithJob *j = v->j;
    const HVX_Vector zero = Q6_V_vzero();
    uint8_t *g = v->gdst + part * 256u;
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
        if (parts > 4u) { /* the gather area holds four parts */
            arith_block_scalar(v, xb, yb, ob, R0, R1, C0, C1, J0, J1);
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
            if (v->qf) {
                Q6_vmem_QRIV(q[h], ob + vi * 128u,
                             arith_qf_vector(v, *(const HVX_Vector *)(xb + vi * 128u),
                                             *(const HVX_Vector *)(yb + vi * 128u), v->gdst + part * 512u));
                continue;
            }
            const HVX_VectorPair xw = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(xb + vi * 128u));
            if (v->memo) {
                const HVX_VectorPair yw = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(yb + vi * 128u));
                const HVX_Vector k0 = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), 8), Q6_V_lo_W(yw));
                const HVX_Vector k1 = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), 8), Q6_V_hi_W(yw));
                /* vgathermhw takes even lanes from the low word vector, odd lanes from the high one: vzxt interleaves. */
                const HVX_VectorPair w0 = Q6_Wuw_vzxt_Vuh(k0), w1 = Q6_Wuw_vzxt_Vuh(k1);
                Q6_vgather_ARMWw((HVX_Vector *)g, (uint32_t)(uintptr_t)v->memo, 131071,
                                 Q6_W_vcombine_VV(Q6_Vw_vasl_VwR(Q6_V_hi_W(w0), 1), Q6_Vw_vasl_VwR(Q6_V_lo_W(w0), 1)));
                Q6_vgather_ARMWw((HVX_Vector *)(g + 128u), (uint32_t)(uintptr_t)v->memo, 131071,
                                 Q6_W_vcombine_VV(Q6_Vw_vasl_VwR(Q6_V_hi_W(w1), 1), Q6_Vw_vasl_VwR(Q6_V_lo_W(w1), 1)));
            } else {
                Q6_vgather_ARMVh((HVX_Vector *)g, (uint32_t)(uintptr_t)v->table, 511, Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), 1));
                Q6_vgather_ARMVh((HVX_Vector *)(g + 128u), (uint32_t)(uintptr_t)v->table, 511,
                                 Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), 1));
            }
            const HVX_Vector g0 = *(volatile HVX_Vector *)g, g1 = *(volatile HVX_Vector *)(g + 128u);
            Q6_vmem_QRIV(q[h], ob + vi * 128u, Q6_Vb_vpacke_VhVh(g1, g0));
            if (!v->memo)
                continue;
            /* Any memo miss (a gathered 0) in this vector: fold the compare to one word. */
            HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(g0, zero), 0x01010101),
                                       Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(g1, zero), 0x01010101));
            m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 64));
            m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 32));
            m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 16));
            m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 8));
            m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 4));
            if (Q6_R_vextract_VR(m, 0))
                arith_lanes_scalar(v, xb + vi * 128u, yb + vi * 128u, ob + vi * 128u, (const uint16_t *)g,
                                   vi >> 1 >= R0 && vi >> 1 < R1, (vi & 1u) * 4u, C0, C1, J0, J1);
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
    memset(&v, 0, sizeof v);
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
    v.gdst = e->vtcm + Q16P_COMPLETION_OFFSET;
    if (job->binary) {
        v.qf = 1;
        v.sx = arith_f32(o->p[0]);
        v.sy = arith_f32(o->p[1]);
        v.inv = 1.0f / job->so;
        v.c2 = job->zo_f + 2.5f;
        v.zx = (int32_t)o->p[3];
        v.zy = (int32_t)o->p[4];
        const float zo_abs = job->zo_f < 0.0f ? -job->zo_f : job->zo_f;
        const float M = job->kind == Q16_ADD_U8 ? 255.0f * (v.sx + v.sy) / job->so + zo_abs + 3.0f : 512.0f + zo_abs;
        v.eps = 16.0f * 0x1p-23f * M;
        if (v.eps < 0x1p-10f)
            v.eps = 0x1p-10f;
        if (!(v.eps <= 0.25f)) /* too wide a margin (or NaN): the scalar form */
            return 0;
    } else {
        v.table = v.gdst + 1024u;
        uint16_t *t = (uint16_t *)v.table;
        for (uint32_t i = 0; i < 256u; i++)
            t[i] = job->lut[i];
    }
#ifdef A8_QF_SELFCHECK /* simulator only: every (x, y) pair of this op through arith_qf_vector */
    if (v.qf) {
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
    arith_dispatch(e, arith_vec_task, &v);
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
    memset(&job, 0, sizeof job);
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

    if (!binary) {
        const float sx = arith_f32(o->p[0]), so = arith_f32(o->p[1]);
        const int32_t zx = (int32_t)o->p[2], zo = (int32_t)o->p[3];
        for (uint32_t i = 0; i < 256u; i++) {
            int32_t v0 = (int32_t)i - zx;
            float v = ((float)v0 * sx) / so + (float)zo;
            job.lut[i] = (uint8_t)arith_clamp_u8(v);
        }
    } else {
        const float sx = arith_f32(o->p[0]), sy = arith_f32(o->p[1]);
        const int32_t zx = (int32_t)o->p[3], zy = (int32_t)o->p[4], zo = (int32_t)o->p[5];
        job.so = arith_f32(o->p[2]);
        job.zo_f = (float)zo;
        for (uint32_t i = 0; i < 256u; i++) {
            job.a[i] = (float)((int32_t)i - zx) * sx;
            job.bop[i] = (float)((int32_t)i - zy) * sy;
        }
        /* Pair memo in the VTCM blocks qnn16_scratch.py assigned (p[6], p[7]), cleared first. */
        if (o->p[7] == Q16_A8_MEMO_BLOCKS) {
            job.memo = 1;
            for (uint32_t i = 0; i < Q16_A8_MEMO_BLOCKS; i++)
                job.mb[i] = (uint16_t *)(e->vtcm + p->words[o->p[6] + i]);
            arith_dispatch(e, arith_clear_task, &job);
        }
    }
#ifdef __HVX__
    /* Up to four parts share the completion tile's gather area (engine: four). */
    if (arith_vec(e, o, &job))
        goto done;
#endif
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
