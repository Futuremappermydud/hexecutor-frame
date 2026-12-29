/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Fast form for the a8 path; contract in a8.h. Kinds: INPUT_U8, OUTPUT_U8, FORMAT_U8,
 * CONCAT_U8, SLICE_U8, S2D_U8, RESIZE_NEAREST_U8, ZAP_U8. The portable handlers in
 * a8_exec.c are the reference: anything unusual returns 0 and falls back.
 * Work is split over output rows, row/channel groups for vector S2D, or blocks
 * for ZAP. Each output element is written by exactly one part. The per-pixel
 * forms use q16x_ptr once per run of channels in a 32-channel padded group.
 * Absent source blocks read 0 and absent destination blocks are skipped. */
#pragma STDC FP_CONTRACT OFF
#include "a8.h"
#include "../qnn16/qnn16_ext.h"
#include <string.h>
#ifdef __HVX__
#include <hexagon_types.h>
#include "../qnn16/qnn16_hvx_lane_mask.h"
#include "../qnn16/qnn16_out_stream.h"
#endif

#define MV_MIN(a, b) ((a) < (b) ? (a) : (b))

typedef struct {
    Q16Exec *e;
    const Q16Program *p;
    const Q16Op *o;
    uint32_t rows; /* parallel work items: (b, y) rows, or blocks for ZAP */
    uint8_t *stage; /* INPUT_U8: completion tile, 512 bytes per part, or NULL */
    int vec;        /* use the vector form of this move */
    int stream;     /* OUTPUT_U8: exact integer product, aligned row streams (mv_output_stream) */
} MoveJob;

static float mv_f32_of_bits(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}
static uint32_t mv_dim_of_axis(Qnn16Shape s, uint32_t a) {
    return a == 0 ? s.b : a == 1 ? s.h : a == 2 ? s.w : s.c;
}
static int mv_u8(const Q16Program *p, uint32_t id) {
    return id != Q16P_NONE && id < p->header->tensors && p->tensors[id].dtype == Q16_U8;
}
static uint32_t io_offset_of(const Q16Program *p, uint32_t slot) { return p->io[slot].offset; }
static int mv_same_dims(Qnn16Shape a, Qnn16Shape b) {
    return a.b == b.b && a.h == b.h && a.w == b.w && a.c == b.c;
}

/* Channels from logical c to the end of its 32-channel padded group. */
static uint32_t mv_run(const Q16Exec *e, uint32_t id, uint32_t c) {
    return 32u - ((c + e->program->tensors[id].padding.c) & 31u);
}


#ifdef __HVX__
static inline int mv_in_vtcm(const Q16Exec *e, const void *p) {
    return (uintptr_t)p - (uintptr_t)e->vtcm < Q16P_COMPLETION_OFFSET;
}
static inline HVX_VectorPred mv_lanes(uint32_t lo, uint32_t hi) { /* lanes [lo, hi), lo < hi <= 128 */
    return Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)hi), Q6_Q_vsetq_R((int)lo));
}
/* Store lanes 0 .. n-1 of v (n <= 128) at dst, any alignment: at most two predicated aligned stores. */
static inline void mv_put(uint8_t *dst, HVX_Vector v, uint32_t n) {
    const uint32_t a = (uint32_t)(uintptr_t)dst & 127u;
    uint8_t *base = dst - a;
    const HVX_Vector r = a ? Q6_V_vror_VR(v, (int)(128u - a)) : v;
    Q6_vmem_QRIV(mv_lanes(a, a + n < 128u ? a + n : 128u), base, r);
    if (a + n > 128u)
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)(a + n - 128u)), base + 128u, r);
}
#endif
/* n channels of one pixel: dst (db, dy, dx, dc..) <- src (sb, sy, sx, sc..). */
static void mv_copy(const Q16Exec *e, uint32_t src, uint32_t sb, uint32_t sy, uint32_t sx, uint32_t sc,
                    uint32_t dst, uint32_t db, uint32_t dy, uint32_t dx, uint32_t dc, uint32_t n) {
    while (n) {
        uint32_t k = MV_MIN(n, MV_MIN(mv_run(e, src, sc), mv_run(e, dst, dc)));
        uint8_t *d = q16x_ptr(e, dst, db, dy, dx, dc);
        if (d) {
            const uint8_t *s = q16x_ptr(e, src, sb, sy, sx, sc);
#ifdef __HVX__
            /* VTCM to VTCM: one unaligned vector load, predicated stores (no scalar VTCM traffic). */
            if (mv_in_vtcm(e, d) && (!s || mv_in_vtcm(e, s))) {
                mv_put(d, s ? *(const HVX_UVector *)s : Q6_V_vzero(), k);
            } else
#endif
            if (s)
                memcpy(d, s, k);
            else
                memset(d, 0, k);
        }
        sc += k;
        dc += k;
        n -= k;
    }
}

/* n channels of one pixel set to v. */
static void mv_fill(const Q16Exec *e, uint32_t dst, uint32_t db, uint32_t dy, uint32_t dx, uint32_t dc, uint32_t n,
                    uint8_t v) {
    while (n) {
        uint32_t k = MV_MIN(n, mv_run(e, dst, dc));
        uint8_t *d = q16x_ptr(e, dst, db, dy, dx, dc);
#ifdef __HVX__
        if (d && mv_in_vtcm(e, d))
            mv_put(d, Q6_V_vsplat_R((int)(v * 0x01010101u)), k);
        else
#endif
        if (d)
            memset(d, v, k);
        dc += k;
        n -= k;
    }
}

/* INPUT_U8 (a8.h): clamp(floor((double)s / scale + zp + 0.5)), NaN gives zp.
 * The double result equals the exact floor: the boundaries s / scale = h with
 * h = n - zp - 0.5 (a half-integer) are either hit exactly (then the double
 * quotient is exact) or missed by far more than the double rounding error
 * (s and scale have 24-bit mantissas and |h| >= 0.5). So n = floor iff
 * h * scale <= s < (h + 1) * scale, and the sign of fmaf(h, scale, -s) is
 * exact (one rounding). A float estimate is corrected by at most a step or two. */
static inline uint8_t mv_input_code(float s, float scale, float inv, float zp, uint32_t fill) {
#ifdef A8_IN_NOMATH /* timing experiments only */
    return (uint8_t)((uint32_t)s ^ fill);
#endif
    if (s != s)
        return (uint8_t)fill;
    float est = s * inv + (zp + 0.5f);
    est = est < -2.0f ? -2.0f : est > 257.0f ? 257.0f : est;
    int32_t n = (int32_t)(est + 2.0f) - 2; /* floor: est + 2 >= 0 */
    /* Inside (-2, 257) est is within 1e-4 of the exact t (s * inv: 2 roundings of |t| < 512, then
     * the add: half an ulp at 257), so a fraction 2^-12 away from an integer already has the exact
     * floor; at the clamp bounds the code saturates either way. Only near-ties take the checks. */
    const float frac = est - (float)n;
    if (frac > 0x1p-12f && frac < 1.0f - 0x1p-12f)
        return n <= 0 ? 0u : n >= 255 ? 255u : (uint8_t)n;
    while (n > -1 && __builtin_fmaf((float)n - zp - 0.5f, scale, -s) > 0.0f)
        n--;
    while (n < 256 && __builtin_fmaf((float)n + 0.5f - zp, scale, -s) <= 0.0f)
        n++;
    return n <= 0 ? 0u : n >= 255 ? 255u : (uint8_t)n;
}

static void mv_input(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    const Q16Io *io = &j->p->io[o->p[0]];
    const Qnn16Shape tile = j->p->tensors[o->out].dims;
    const float *base = (const float *)(e->exchange + io->offset);
    const float scale = mv_f32_of_bits(o->p[4]);
    const float inv = 1.0f / scale;
    const float zp = (float)o->p[5];
    const uint32_t fill = o->p[5];
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / tile.h, y = r % tile.h;
        for (uint32_t x = 0; x < tile.w; x++) {
            int64_t sy = (int64_t)y + (int32_t)o->p[1];
            int64_t sx = (int64_t)x + (int32_t)o->p[2];
            const int in = sy >= 0 && sy < (int64_t)io->dims.h && sx >= 0 && sx < (int64_t)io->dims.w;
            const float *px = in ? base + (((size_t)(b + o->p[3]) * io->dims.h + (size_t)sy) * io->dims.w +
                                           (size_t)sx) * io->dims.c
                                 : 0;
#ifdef __HVX__
            /* The exchange is uncached: one HVX load per 32 floats into this part's quarter of the
             * completion tile (idle VTCM outside HMX ops) instead of one DDR read per float. */
            if (in && j->stage && parts <= 4u) {
                HVX_Vector *slot = (HVX_Vector *)(j->stage + part * 512u);
                const uint32_t nv = io->dims.c / 32u;
#ifndef A8_IN_NOLOAD /* timing experiments only */
                for (uint32_t v = 0; v < nv; v++)
                    slot[v] = *(const HVX_UVector *)(px + v * 32u);
#else
                (void)nv;
#endif
                px = (const float *)slot;
            }
#endif
            for (uint32_t c = 0; c < tile.c;) {
                uint32_t n = MV_MIN(tile.c - c, mv_run(e, o->out, c));
                uint8_t *d = q16x_ptr(e, o->out, b, y, x, c);
                if (d && n == 32u && in && !((uintptr_t)d & 7u) && !((uintptr_t)(px + c) & 7u)) {
                    /* Whole 32-channel run: 64-bit loads and stores (scalar VTCM accesses are costly). */
                    const uint64_t *src = (const uint64_t *)(px + c);
                    uint64_t *dst64 = (uint64_t *)d;
                    for (uint32_t q = 0; q < 4u; q++) {
                        uint64_t word = 0;
                        for (uint32_t h = 0; h < 4u; h++) {
                            const uint64_t two = src[q * 4u + h];
                            float lo, hi;
                            const uint32_t l32 = (uint32_t)two, h32 = (uint32_t)(two >> 32);
                            memcpy(&lo, &l32, 4);
                            memcpy(&hi, &h32, 4);
                            word |= (uint64_t)mv_input_code(lo, scale, inv, zp, fill) << (16u * h);
                            word |= (uint64_t)mv_input_code(hi, scale, inv, zp, fill) << (16u * h + 8u);
                        }
                        dst64[q] = word;
                    }
                } else if (d) {
                    for (uint32_t k = 0; k < n; k++)
                        d[k] = in ? mv_input_code(px[c + k], scale, inv, zp, fill) : (uint8_t)fill;
                }
                c += n;
            }
        }
    }
}


#ifdef __HVX__
/* INPUT_U8 vector form, for a direct 32-channel output tile over a 32-channel source: four
 * pixels (one source vector of 32 floats each, read straight from the uncached exchange) make one
 * output vector. Per lane, est + 2 = s * inv + zp + 2.5 in qf32, floored through a truncating
 * nonnegative float-to-word conversion on V75. qf32 keeps est
 * within 1e-4 of the exact t like the scalar estimate (a8.h argument in mv_input_code), so a lane
 * whose fraction is 2^-12 away from an integer, or whose est is below -1.5 or above 256.5 (it
 * saturates either way), has the exact code. Other lanes, NaN and infinities take the scalar
 * mv_input_code through this part's 256 bytes of the completion tile. */
/* Keep the following HMX leaves at their original addresses in the V75 timing build. */
static void __attribute__((aligned(32))) mv_input_grid(const MoveJob *j, const Q16Io *io, Qnn16Shape tile, uint8_t *out,
                          uint32_t batch, int32_t y0, int32_t x0, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    const float *base = (const float *)(e->exchange + io->offset);
    const float scale = mv_f32_of_bits(o->p[4]), inv = 1.0f / scale, zp = (float)o->p[5];
    const uint32_t fill = o->p[5];
    uint8_t *spill = j->stage + part * 256u;
    const uint32_t P = tile.b * tile.h * tile.w, V = (P + 3u) / 4u;
    const uint32_t v0 = (uint32_t)(((uint64_t)V * part) / parts), v1 = (uint32_t)(((uint64_t)V * (part + 1u)) / parts);
    const HVX_Vector vinv = Q6_V_vsplat_R((int)(*(const uint32_t *)&inv));
    const float c2 = zp + 2.5f, lo_sat = 0.5f, hi_sat = 258.5f, eps = 0x1p-12f, eps1 = 1.0f - 0x1p-12f, top = 259.0f;
    const HVX_Vector vc2 = Q6_V_vsplat_R((int)(*(const uint32_t *)&c2));
    const HVX_Vector vzero = Q6_V_vzero(), vfill = Q6_V_vsplat_R((int)fill);
    const HVX_Vector vtop = Q6_V_vsplat_R((int)(*(const uint32_t *)&top));
    const HVX_Vector vlo = Q6_V_vsplat_R((int)(*(const uint32_t *)&lo_sat)), vhi = Q6_V_vsplat_R((int)(*(const uint32_t *)&hi_sat));
    const HVX_Vector veps = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps)), veps1 = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps1));
    const HVX_Vector vexp = Q6_V_vsplat_R(0x7f800000), v255 = Q6_V_vsplat_R(255);
    const HVX_Vector vtwo = Q6_V_vsplat_R(2);
    /* pixel index p = v0 * 4 -> (b, y, x), then stepped */
    uint32_t p = v0 * 4u, x = p % tile.w, t = p / tile.w, y = t % tile.h, b = t / tile.h;
    for (uint32_t v = v0; v < v1; v++) {
        HVX_Vector w[4];
        for (uint32_t q = 0; q < 4u; q++, p++) {
            if (p >= P) {
                w[q] = vzero;
                continue;
            }
            const int64_t sy = (int64_t)y + y0, sx = (int64_t)x + x0;
            if (sy < 0 || sy >= (int64_t)io->dims.h || sx < 0 || sx >= (int64_t)io->dims.w) {
                w[q] = vfill;
            } else {
                const float *px = base + (((size_t)(b + batch) * io->dims.h + (size_t)sy) * io->dims.w + (size_t)sx) * 32u;
                const HVX_Vector f = *(const HVX_UVector *)px;
                const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f, vinv), vc2));
                const HVX_Vector tc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(t2, vzero), vtop);
                const HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
                const HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
                /* safe: fraction inside the margin, or saturating either way */
                HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(d, veps), Q6_Q_vcmp_gt_VsfVsf(veps1, d));
                safe = Q6_Q_or_QQ(safe, Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(vlo, t2), Q6_Q_vcmp_gt_VsfVsf(t2, vhi)));
                /* NaN and infinities (exponent all ones) are never safe */
                safe = Q6_Q_and_QQn(safe, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(f, vexp), vexp));
                HVX_Vector code = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(n2, vtwo), vzero), v255);
                uint32_t pending = q16_hvx_word_mask(Q6_Q_not_Q(safe));
                if (pending) {
                    volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
                    sv[0] = f;
                    sv[1] = code;
                    volatile const float *fs = (volatile const float *)spill;
                    volatile uint32_t *cs = (volatile uint32_t *)(spill + 128u);
                    while (pending) {
                        const uint32_t k = (uint32_t)__builtin_ctz(pending);
                        cs[k] = mv_input_code(fs[k], scale, inv, zp, fill);
                        pending &= pending - 1u;
                    }
                    code = sv[1];
                }
                w[q] = code;
            }
            if (++x == tile.w) {
                x = 0;
                if (++y == tile.h) {
                    y = 0;
                    b++;
                }
            }
        }
        const HVX_Vector bytes = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(w[3], w[2]), Q6_Vh_vpack_VwVw_sat(w[1], w[0]));
        if (v * 4u + 4u <= P)
            *(HVX_Vector *)(out + v * 128u) = bytes;
        else
            Q6_vmem_QRIV(Q6_Q_vsetq_R((int)((P - v * 4u) * 32u)), out + v * 128u, bytes);
    }
}

typedef struct {
    const MoveJob *job;
    Q16InputCache *cache;
} CacheMove;

/* Four contiguous 32-channel pixels per output vector, one pending test per
 * vector. The input may be a full cache slot or just a run of complete rows. */
static void mv_input_flat(const MoveJob *j, const HVX_Vector *src, uint8_t *out, uint32_t pixels,
                          uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const float scale = mv_f32_of_bits(o->p[4]), inv = 1.0f / scale, zp = (float)o->p[5];
    const uint32_t fill = o->p[5];
    uint8_t *spill = j->stage + part * 256u;
    const uint32_t V = pixels / 4u;
    const uint32_t v0 = (uint32_t)(((uint64_t)V * part) / parts), v1 = (uint32_t)(((uint64_t)V * (part + 1u)) / parts);
    const float c2 = zp + 2.5f, lo_sat = 0.5f, hi_sat = 258.5f, eps = 0x1p-12f, eps1 = 1.0f - 0x1p-12f, top = 259.0f;
    const HVX_Vector vinv = Q6_V_vsplat_R((int)(*(const uint32_t *)&inv));
    const HVX_Vector vc2 = Q6_V_vsplat_R((int)(*(const uint32_t *)&c2));
    const HVX_Vector vzero = Q6_V_vzero(), vtop = Q6_V_vsplat_R((int)(*(const uint32_t *)&top));
    const HVX_Vector vlo = Q6_V_vsplat_R((int)(*(const uint32_t *)&lo_sat)), vhi = Q6_V_vsplat_R((int)(*(const uint32_t *)&hi_sat));
    const HVX_Vector veps = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps)), veps1 = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps1));
    const HVX_Vector vexp = Q6_V_vsplat_R(0x7f800000), v255 = Q6_V_vsplat_R(255), vtwo = Q6_V_vsplat_R(2);
    for (uint32_t v = v0; v < v1; v++) {
        HVX_Vector f[4], w[4], uns[4], any = vzero;
        for (uint32_t q = 0; q < 4u; q++) {
            f[q] = src[4u * v + q];
            const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f[q], vinv), vc2));
            const HVX_Vector tc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(t2, vzero), vtop);
            const HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
            const HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
            HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(d, veps), Q6_Q_vcmp_gt_VsfVsf(veps1, d));
            safe = Q6_Q_or_QQ(safe, Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(vlo, t2), Q6_Q_vcmp_gt_VsfVsf(t2, vhi)));
            safe = Q6_Q_and_QQn(safe, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(f[q], vexp), vexp));
            w[q] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(n2, vtwo), vzero), v255);
            uns[q] = Q6_V_vand_QR(Q6_Q_not_Q(safe), 1);
            any = Q6_V_vor_VV(any, uns[q]);
        }
        any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 64));
        any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 32));
        any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 16));
        any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 8));
        any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, 4));
        if (Q6_R_vextract_VR(any, 0)) {
            const HVX_Vector one = Q6_V_vsplat_R(1);
            for (uint32_t q = 0; q < 4u; q++) {
                uint32_t pending = q16_hvx_word_mask(Q6_Q_vcmp_eq_VwVw(uns[q], one));
                if (!pending)
                    continue;
                volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
                sv[0] = f[q];
                sv[1] = w[q];
                volatile const float *fs = (volatile const float *)spill;
                volatile uint32_t *cs = (volatile uint32_t *)(spill + 128u);
                while (pending) {
                    const uint32_t k = (uint32_t)__builtin_ctz(pending);
                    cs[k] = mv_input_code(fs[k], scale, inv, zp, fill);
                    pending &= pending - 1u;
                }
                w[q] = sv[1];
            }
        }
        *(HVX_Vector *)(out + v * 128u) =
            Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(w[3], w[2]), Q6_Vh_vpack_VwVw_sat(w[1], w[0]));
    }
}

static void mv_input_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *t = &j->p->tensors[o->out];
    const Q16Io *io = &j->p->io[o->p[0]];
    uint8_t *dst = j->e->vtcm + t->offset;
    const uint32_t pixels = t->dims.b * t->dims.h * t->dims.w;
    /* Multiple batches are contiguous only when each covers all source rows. */
    if (!(pixels & 3u) && !o->p[2] && t->dims.w == io->dims.w &&
        (uint64_t)o->p[1] + t->dims.h <= io->dims.h && (t->dims.b == 1u || t->dims.h == io->dims.h) &&
        !((uintptr_t)(j->e->exchange + io->offset) & 127u)) {
        const HVX_Vector *src = (const HVX_Vector *)(j->e->exchange + io->offset);
        mv_input_flat(j, src + (o->p[3] * io->dims.h + o->p[1]) * io->dims.w, dst, pixels, part, parts);
        return;
    }
    mv_input_grid(j, io, t->dims, dst, o->p[3], (int32_t)o->p[1], (int32_t)o->p[2], part, parts);
}

static void mv_input_fill_cache(void *ctx, uint32_t part, uint32_t parts) {
    const CacheMove *m = ctx;
    const MoveJob *j = m->job;
    const Q16Io *io = &j->p->io[j->o->p[0]];
    const uint32_t P = io->dims.b * io->dims.h * io->dims.w;
    if (!(P & 3u) && !((uintptr_t)(j->e->exchange + io->offset) & 127u) && !((uintptr_t)m->cache->data & 127u))
        mv_input_flat(j, (const HVX_Vector *)(j->e->exchange + io->offset), m->cache->data, P, part, parts);
    else
        mv_input_grid(j, io, io->dims, m->cache->data, 0, 0, 0, part, parts);
}

static void mv_input_copy_cache(void *ctx, uint32_t part, uint32_t parts) {
    const CacheMove *m = ctx;
    const MoveJob *j = m->job;
    const Q16Op *o = j->o;
    const Q16Io *io = &j->p->io[o->p[0]];
    const Q16Tensor *t = &j->p->tensors[o->out];
    const uint32_t vectors = io->dims.w / 4u;
    HVX_Vector *out = (HVX_Vector *)(j->e->vtcm + t->offset);
    const HVX_Vector *in = (const HVX_Vector *)m->cache->data;
    for (uint32_t r = part; r < t->dims.b * t->dims.h; r += parts) {
        const uint32_t b = r / t->dims.h + o->p[3], y = r % t->dims.h + o->p[1];
        const HVX_Vector *src = in + (b * io->dims.h + y) * vectors;
        HVX_Vector *dst = out + r * vectors;
        for (uint32_t x = 0; x < vectors; x++)
            dst[x] = src[x];
    }
}

static void mv_input_copy_crop(void *ctx, uint32_t part, uint32_t parts) {
    const CacheMove *m = ctx;
    const MoveJob *j = m->job;
    const Q16Op *o = j->o;
    const Q16Io *io = &j->p->io[o->p[0]];
    const Q16Tensor *t = &j->p->tensors[o->out];
    const int64_t x0 = (int32_t)o->p[2], y0 = (int32_t)o->p[1];
    const uint32_t lo = x0 < 0 ? (uint32_t)-x0 : 0;
    const int64_t limit = (int64_t)io->dims.w - x0;
    const uint32_t hi = limit <= 0 ? 0 : (uint32_t)MV_MIN((uint64_t)limit, t->dims.w);
    const uint32_t bytes = t->dims.w * 32u;
    const HVX_Vector fill = Q6_V_vsplat_R((int)(o->p[5] * 0x01010101u));
    for (uint32_t r = part; r < j->rows; r += parts) {
        const uint32_t b = r / t->dims.h + o->p[3];
        const int64_t sy = y0 + r % t->dims.h;
        uint8_t *dst = j->e->vtcm + t->offset + (size_t)r * bytes;
        if (lo >= hi || sy < 0 || sy >= io->dims.h) {
            for (uint32_t at = 0; at < bytes; at += 128u)
                mv_put(dst + at, fill, MV_MIN(128u, bytes - at));
            continue;
        }
        const uint8_t *src = m->cache->data + (((size_t)b * io->dims.h + (size_t)sy) * io->dims.w + (size_t)(x0 + lo)) * 32u;
        for (uint32_t at = 0; at < lo * 32u; at += 128u)
            mv_put(dst + at, fill, MV_MIN(128u, lo * 32u - at));
        for (uint32_t at = 0; at < (hi - lo) * 32u; at += 128u)
            mv_put(dst + lo * 32u + at, *(const HVX_UVector *)(src + at), MV_MIN(128u, (hi - lo) * 32u - at));
        for (uint32_t at = hi * 32u; at < bytes; at += 128u)
            mv_put(dst + at, fill, MV_MIN(128u, bytes - at));
    }
}

static int mv_input_cached(MoveJob *j, const Q16Tensor *out) {
    Q16Exec *e = j->e;
    Q16InputCache *cache = e->input_cache;
    const Q16Op *o = j->o;
    while (cache && (cache->source->kind != o->kind || cache->source->p[0] != o->p[0] ||
           cache->source->p[4] != o->p[4] || cache->source->p[5] != o->p[5]))
        cache = cache->next;
    if (!cache)
        return 0;
    const Q16Io *io = &j->p->io[o->p[0]];
    CacheMove m = {j, cache};
    if (!cache->ready) {
        e->parallel(mv_input_fill_cache, &m);
        cache->ready = 1;
    }
    const int aligned = !(io->dims.w & 3u) && !o->p[2] && io->dims.w == out->dims.w &&
                        (uint64_t)o->p[1] + out->dims.h <= io->dims.h;
    e->parallel(aligned ? mv_input_copy_cache : mv_input_copy_crop, &m);
    return 1;
}
#endif

static void mv_output(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    const Q16Io *io = &j->p->io[j->p->header->inputs + o->p[0]];
    const Qnn16Shape tile = j->p->tensors[o->x].dims;
    float *dst = (float *)(e->exchange + io->offset);
    const float scale = mv_f32_of_bits(o->p[4]);
    const int32_t zo = (int32_t)o->p[5];
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / tile.h, y = r % tile.h;
        for (uint32_t x = 0; x < tile.w; x++) {
            size_t row = (((size_t)(b + o->p[3]) * io->dims.h + (y + o->p[1])) * io->dims.w + (x + o->p[2])) *
                         io->dims.c;
            for (uint32_t c = 0; c < tile.c;) {
                uint32_t n = MV_MIN(tile.c - c, mv_run(e, o->x, c));
                const uint8_t *s = q16x_ptr(e, o->x, b, y, x, c);
                for (uint32_t k = 0; k < n; k++) {
                    uint32_t code = s ? s[k] : 0u;
                    dst[row + c + k] = ((int32_t)code - zo) * scale;
                }
                c += n;
            }
        }
    }
}


#ifdef __HVX__
/* OUTPUT_U8 vector form (x Crouton or direct in VTCM): per pixel and 32-channel run, the codes
 * index a 256-entry float table ((code - zp) * scale, the reference expression) with one word
 * gather; the floats go to the uncached exchange with predicated stores. Table at completion
 * tile + 1024, gather area at part * 128 (parts <= 8). */
/* In an aligned Crouton row one load holds four adjacent pixels.
 * Unpack once, then gather each pixel's float values from the same table. */
static void mv_output_crouton(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *t = &j->p->tensors[o->x];
    const Q16Io *io = &j->p->io[j->p->header->inputs + o->p[0]];
    const uint32_t nw = (t->full.w + 7u) / 8u, nh = (t->full.h + 7u) / 8u, nc = (t->full.c + 31u) / 32u;
    const uint32_t *blocks = j->p->words + t->block_first;
    const uint32_t table = (uint32_t)(uintptr_t)(j->stage + 1024u);
    HVX_Vector *gather = (HVX_Vector *)(j->stage + part * 128u);
    const int pair16 = t->dims.c == 16u && io->dims.c == 16u;
    const HVX_VectorPred low16 = Q6_Q_vsetq_R(16);
    const HVX_Vector zero = Q6_V_vzero();
    float *out = (float *)(j->e->exchange + io->offset);
    for (uint32_t r = part; r < j->rows; r += parts) {
        const uint32_t b = r / t->dims.h, y = r % t->dims.h;
        const uint32_t fy = y + t->padding.h, fb = b + t->padding.b;
        const uint32_t *row = blocks + (fb * nh + fy / 8u) * nw * nc + t->padding.c / 32u;
        float *dst = out + (((size_t)(b + o->p[3]) * io->dims.h + y + o->p[1]) * io->dims.w + o->p[2]) * io->dims.c;
        for (uint32_t x = 0; x < t->dims.w; x += 4u) {
            const uint32_t fx = x + t->padding.w, pixels = MV_MIN(4u, t->dims.w - x);
            const uint32_t *tile = row + fx / 8u * nc;
            const uint32_t vector = (fy & 7u) * 2u + ((fx & 4u) >> 2);
            for (uint32_t c = 0; c < t->dims.c; c += 32u) {
                const uint32_t n = MV_MIN(32u, t->dims.c - c), off = tile[c / 32u];
                const HVX_Vector v = off == Q16P_NONE ? zero : ((const HVX_Vector *)(j->e->vtcm + off))[vector];
                if (pair16) {
                    for (uint32_t p = 0; p < pixels; p += 2u) {
                        const HVX_Vector codes = p ? Q6_V_vror_VR(v, 64) : v;
                        const HVX_Vector pair = Q6_V_vmux_QVV(low16, codes, Q6_V_vror_VR(codes, 16));
                        const HVX_Vector words = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(pair))));
                        float *d = dst + (size_t)(x + p) * 16u;
                        Q6_vgather_ARMVw(gather, table, 1023, Q6_Vw_vasl_VwR(words, 2));
                        mv_put((uint8_t *)d, *(volatile const HVX_Vector *)gather, (p + 1u < pixels) ? 128u : 64u);
                    }
                    continue;
                }
                const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(v);
                for (uint32_t p = 0; p < pixels; p += 2u) {
                    const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(p ? Q6_V_hi_W(h) : Q6_V_lo_W(h));
                    float *d = dst + (size_t)(x + p) * io->dims.c + c;
                    Q6_vgather_ARMVw(gather, table, 1023, Q6_Vw_vasl_VwR(Q6_V_lo_W(w), 2));
                    mv_put((uint8_t *)d, *(volatile const HVX_Vector *)gather, n * 4u);
                    if (p + 1u < pixels) {
                        Q6_vgather_ARMVw(gather, table, 1023, Q6_Vw_vasl_VwR(Q6_V_hi_W(w), 2));
                        mv_put((uint8_t *)(d + io->dims.c), *(volatile const HVX_Vector *)gather, n * 4u);
                    }
                }
            }
        }
    }
}

/* OUTPUT_U8 row streams (x Crouton, io channels equal to x's): each row's floats leave as full
 * 128-byte aligned stores to the uncached exchange (OutStream), masked only at the row ends, like
 * OUTPUT_U16. A pixel's 32 codes widen to 32 words and out_mul_u8 forms the exact IEEE product
 * (code - zp) * scale of the reference (qnn16/qnn16_out_stream.h). Parts take rows. */
static void mv_output_stream(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *t = &j->p->tensors[o->x];
    const Q16Io *io = &j->p->io[j->p->header->inputs + o->p[0]];
    const uint32_t nw = (t->full.w + 7u) / 8u, nh = (t->full.h + 7u) / 8u, nc = (t->full.c + 31u) / 32u;
    const uint32_t groups = (t->dims.c + 31u) / 32u, last_bytes = (t->dims.c - 32u * (groups - 1u)) * 4u;
    const uint32_t m = (o->p[4] & 0x7fffffu) | 0x800000u, es = (o->p[4] >> 23) & 255u;
    const HVX_Vector vm = out_splat_w(m), ves = out_splat_w(es + 8u), vzp = out_splat_w(o->p[5]);
    const uint32_t *blocks = j->p->words + t->block_first;
    float *out = (float *)(j->e->exchange + io->offset);
    const int pair16 = t->dims.c == 16u && !(t->padding.w & 1u);
    const HVX_VectorPred low16 = Q6_Q_vsetq_R(16);
    for (uint32_t r = part; r < j->rows; r += parts) {
        const uint32_t b = r / t->dims.h, y = r % t->dims.h;
        const uint32_t fy = y + t->padding.h, fb = b + t->padding.b;
        const uint32_t *row = blocks + (fb * nh + fy / 8u) * nw * nc + t->padding.c / 32u;
        const uint8_t *vtcm = j->e->vtcm + (fy & 7u) * 256u;
        OutStream s;
        out_stream_init(&s, (uint8_t *)(out + (((size_t)(b + o->p[3]) * io->dims.h + y + o->p[1]) * io->dims.w + o->p[2]) *
                                                  io->dims.c));
        uint32_t x = 0;
        if (pair16) {
            /* 16 channels: two horizontally adjacent pixels (fx even, so one quad) per 32 words. */
            for (; x + 1u < t->dims.w; x += 2u) {
                const uint32_t fx = x + t->padding.w, off = row[fx / 8u * nc];
                const HVX_Vector v = off == Q16P_NONE ? Q6_V_vzero() : *(const HVX_Vector *)(vtcm + off + (fx & 4u) * 32u);
                const HVX_Vector codes = Q6_V_vror_VR(v, (int)((fx & 3u) * 32u));
                const HVX_Vector pair = Q6_V_vmux_QVV(low16, codes, Q6_V_vror_VR(codes, 16));
                const HVX_Vector words = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(pair))));
                out_stream_push(&s, out_mul_u8(Q6_Vw_vsub_VwVw(words, vzp), vm, ves), 128u);
            }
        }
        for (; x < t->dims.w; x++) {
            const uint32_t fx = x + t->padding.w;
            const uint32_t *tile = row + fx / 8u * nc;
            const uint32_t quad = (fx & 4u) * 32u, k = fx & 3u;
            for (uint32_t g = 0; g < groups; g++) {
                const uint32_t off = tile[g];
                const HVX_Vector v = off == Q16P_NONE ? Q6_V_vzero() : *(const HVX_Vector *)(vtcm + off + quad);
                const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(v);
                const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(k < 2u ? Q6_V_lo_W(h) : Q6_V_hi_W(h));
                const HVX_Vector codes = k & 1u ? Q6_V_hi_W(w) : Q6_V_lo_W(w);
                out_stream_push(&s, out_mul_u8(Q6_Vw_vsub_VwVw(codes, vzp), vm, ves), g + 1u == groups ? last_bytes : 128u);
            }
        }
        out_stream_flush(&s);
    }
}

static void mv_output_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    const Q16Tensor *t = &j->p->tensors[o->x];
    if (!t->direct && !(t->padding.w & 3u) && !(t->padding.c & 31u)) {
        mv_output_crouton(j, part, parts);
        return;
    }
    const Q16Io *io = &j->p->io[j->p->header->inputs + o->p[0]];
    const Qnn16Shape tile = j->p->tensors[o->x].dims;
    float *dst = (float *)(e->exchange + io->offset);
    uint8_t *g = j->stage + part * 128u;
    const uint32_t table = (uint32_t)(uintptr_t)(j->stage + 1024u);
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / tile.h, y = r % tile.h;
        for (uint32_t x = 0; x < tile.w; x++) {
            size_t row = (((size_t)(b + o->p[3]) * io->dims.h + (y + o->p[1])) * io->dims.w + (x + o->p[2])) *
                         io->dims.c;
            for (uint32_t c = 0; c < tile.c;) {
                uint32_t n = MV_MIN(tile.c - c, mv_run(e, o->x, c));
                const uint8_t *s = q16x_ptr(e, o->x, b, y, x, c);
                const HVX_Vector codes = s ? *(const HVX_UVector *)s : Q6_V_vzero();
                const HVX_Vector words = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(codes))));
                Q6_vgather_ARMVw((HVX_Vector *)g, table, 1023, Q6_Vw_vasl_VwR(words, 2));
                mv_put((uint8_t *)(dst + row + c), *(volatile HVX_Vector *)g, n * 4u);
                c += n;
            }
        }
    }
}
#endif

static void mv_format(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Qnn16Shape s = j->p->tensors[j->o->out].dims;
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / s.h, y = r % s.h;
        for (uint32_t x = 0; x < s.w; x++)
            mv_copy(j->e, j->o->x, b, y, x, 0, j->o->out, b, y, x, 0, s.c);
    }
}

static void mv_concat(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Program *p = j->p;
    const Q16Op *o = j->o;
    const uint32_t axis = o->p[0], first = o->p[1], count = o->p[2];
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t rr = r, offset = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            Qnn16Shape s = p->tensors[id].dims;
            uint32_t nrows = s.b * s.h;
            if (rr < nrows) {
                uint32_t b = rr / s.h, y = rr % s.h;
                uint32_t db = b + (axis == 0 ? offset : 0), dy = y + (axis == 1 ? offset : 0);
                uint32_t dc0 = axis == 3 ? offset : 0;
                for (uint32_t x = 0; x < s.w; x++)
                    mv_copy(j->e, id, b, y, x, 0, o->out, db, dy, x + (axis == 2 ? offset : 0), dc0, s.c);
                break;
            }
            rr -= nrows;
            offset += mv_dim_of_axis(s, axis);
        }
    }
}

static void mv_slice(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const uint32_t axis = o->p[0], start = o->p[1];
    const Qnn16Shape s = j->p->tensors[o->out].dims;
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / s.h, y = r % s.h;
        for (uint32_t x = 0; x < s.w; x++)
            mv_copy(j->e, o->x, b + (axis == 0 ? start : 0), y + (axis == 1 ? start : 0),
                    x + (axis == 2 ? start : 0), axis == 3 ? start : 0, o->out, b, y, x, 0, s.c);
    }
}

static void mv_s2d(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Qnn16Shape X = j->p->tensors[o->x].dims, Y = j->p->tensors[o->out].dims;
    const uint8_t pad = (uint8_t)o->p[0];
    const uint32_t groups = (Y.c + 31u) / 32u;
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / Y.h, oy = r % Y.h;
        for (uint32_t ox = 0; ox < Y.w; ox++) {
            for (uint32_t k = 0; k < groups; k++) {
                /* Output 32-channel chunk k = 4g + q; source channels g*32 + t. */
                uint32_t g = k / 4u, q = k % 4u, oc0 = k * 32u;
                uint32_t tlen = MV_MIN(32u, Y.c - oc0);
                int64_t iy = 2 * (int64_t)oy + (q >> 1);
                int64_t ix = 2 * (int64_t)ox - (q & 1u);
                if (!(iy < X.h && ix >= 0 && ix < X.w)) {
                    mv_fill(j->e, o->out, b, oy, ox, oc0, tlen, pad);
                    continue;
                }
                uint32_t valid = X.c > g * 32u ? MV_MIN(tlen, X.c - g * 32u) : 0u;
                if (valid)
                    mv_copy(j->e, o->x, b, (uint32_t)iy, (uint32_t)ix, g * 32u, o->out, b, oy, ox, oc0, valid);
                if (tlen > valid)
                    mv_fill(j->e, o->out, b, oy, ox, oc0 + valid, tlen - valid, pad);
            }
        }
    }
}

#ifdef __HVX__
/* A vector job may reorder rows and channel groups. Require its destination
 * blocks to be distinct and disjoint from the source blocks. */
static int move_disjoint(const Q16Exec *e, uint32_t x_id, uint32_t y_id) {
    const Q16Program *p = e->program;
    const Q16Tensor *x = &p->tensors[x_id], *y = &p->tensors[y_id];
    uint32_t seen[Q16P_VTCM_BYTES / (2048u * 32u)] = {0};
    if (x->direct) {
        const uint32_t x_off = q16_tensor_vtcm_offset(e, x_id);
        for (uint32_t off = x_off & ~2047u; off < x_off + x->bytes; off += 2048u)
            seen[off >> 16] |= 1u << ((off >> 11) & 31u);
    } else {
        for (uint32_t i = 0; i < x->block_count; i++) {
            const uint32_t off = p->words[x->block_first + i];
            if (off != Q16P_NONE)
                seen[off >> 16] |= 1u << ((off >> 11) & 31u);
        }
    }
    for (uint32_t i = 0; i < y->block_count; i++) {
        const uint32_t off = p->words[y->block_first + i];
        if (off == Q16P_NONE)
            continue;
        const uint32_t bit = 1u << ((off >> 11) & 31u);
        if (seen[off >> 16] & bit)
            return 0;
        seen[off >> 16] |= bit;
    }
    return 1;
}

/* Load four physical pixels from one half of a Crouton row. */
static inline HVX_Vector load_crouton_quad(const Q16Exec *e, const uint32_t *row, int32_t fx, uint32_t width,
                                  uint32_t groups, uint32_t cg, uint32_t y) {
    if (fx < 0 || (uint32_t)fx >= width)
        return Q6_V_vzero();
    const uint32_t off = row[(uint32_t)fx / 8u * groups + cg];
    if (off == Q16P_NONE)
        return Q6_V_vzero();
    return *(const HVX_Vector *)(e->vtcm + off + (y & 7u) * 256u + ((uint32_t)fx & 4u) * 32u);
}

/* Items are (output row, source channel group, source row parity r): the outputs of q = 2r
 * (columns 2ox) and q = 2r + 1 (columns 2ox - 1) come from one window of eight source pixels
 * starting at column 2ox - 1, odd lanes of the deal for q = 2r and even lanes for q = 2r + 1. */
static inline void s2d_put(const MoveJob *j, uint32_t off, uint32_t oy, uint32_t ox, uint32_t width, HVX_Vector v,
                           HVX_Vector pad, uint32_t first, uint32_t end) {
    if (off == Q16P_NONE)
        return;
    if (!(ox < end && ox + 4u > first))
        v = pad;
    else if (ox < first || end - ox < 4u) {
        const uint32_t lo = ox < first ? (first - ox) * 32u : 0u;
        const uint32_t hi = MV_MIN(4u, end - ox) * 32u;
        v = Q6_V_vmux_QVV(mv_lanes(lo, hi), v, pad);
    }
    uint8_t *out = j->e->vtcm + off + (oy & 7u) * 256u + (ox & 4u) * 32u;
    const uint32_t pixels = width - ox;
    if (pixels >= 4u)
        *(HVX_Vector *)out = v;
    else
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)(pixels * 32u)), out, v);
}

static void mv_s2d_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *X = &j->p->tensors[o->x], *Y = &j->p->tensors[o->out];
    const uint32_t xnc = (X->full.c + 31u) / 32u, xnw = (X->full.w + 7u) / 8u;
    const uint32_t ync = (Y->full.c + 31u) / 32u, ynw = (Y->full.w + 7u) / 8u;
    const uint32_t pairs = Y->dims.c / 64u;
    const HVX_Vector pad = Q6_V_vsplat_R((int)((uint8_t)o->p[0] * 0x01010101u));
    const int32_t fx0 = (int32_t)X->padding.w - 1;
    const uint32_t shift = ((uint32_t)fx0 & 3u) * 32u;
    for (uint32_t item = part; item < j->rows; item += parts) {
        const uint32_t oy = item / pairs, gp = item % pairs, r = gp & 1u, g = (gp >> 1) * 4u + 2u * r;
        const uint32_t iy = 2u * oy + r, fy = iy + X->padding.h;
        const uint32_t cg = (gp >> 1) + X->padding.c / 32u;
        const uint32_t *dst = j->p->words + Y->block_first + oy / 8u * ynw * ync + g;
        const uint32_t *src = j->p->words + X->block_first;
        if (iy < X->dims.h)
            src += fy / 8u * xnw * xnc;
        const uint32_t end_e = iy < X->dims.h ? (X->dims.w + 1u) / 2u : 0;
        const uint32_t end_o = iy < X->dims.h ? (X->dims.w + 2u) / 2u : 0;
        for (uint32_t ox = 0; ox < Y->dims.w; ox += 4u) {
            const uint32_t oe = dst[ox / 8u * ync], oo = dst[ox / 8u * ync + 1u];
            if (oe == Q16P_NONE && oo == Q16P_NONE)
                continue;
            HVX_Vector ve = pad, vo = pad;
            if (ox < end_o) {
                const int32_t fx = (fx0 & ~3) + 2 * (int32_t)ox;
                HVX_Vector a = load_crouton_quad(j->e, src, fx, X->full.w, xnc, cg, fy);
                HVX_Vector b = load_crouton_quad(j->e, src, fx + 4, X->full.w, xnc, cg, fy);
                if (shift) {
                    const HVX_Vector c = load_crouton_quad(j->e, src, fx + 8, X->full.w, xnc, cg, fy);
                    a = Q6_V_valign_VVR(b, a, (int)shift);
                    b = Q6_V_valign_VVR(c, b, (int)shift);
                }
                const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -32);
                vo = Q6_V_lo_W(w);
                ve = Q6_V_hi_W(w);
            }
            s2d_put(j, oe, oy, ox, Y->dims.w, ve, pad, 0u, end_e);
            s2d_put(j, oo, oy, ox, Y->dims.w, vo, pad, 1u, end_o);
        }
    }
}
static inline const uint32_t *quad_block_row(const Q16Program *p, const Q16Tensor *t, uint32_t b, uint32_t y) {
    const uint32_t nh = (t->full.h + 7u) / 8u, nw = (t->full.w + 7u) / 8u;
    return p->words + t->block_first + ((b + t->padding.b) * nh + y / 8u) * nw;
}

/* Read the four columns at physical x in the row, with zero outside the
 * source block grid. The caller masks any nonlogical lanes on output. */
static inline HVX_Vector quad_load(const Q16Exec *e, const uint32_t *row, int32_t x, uint32_t width, uint32_t y) {
    const int32_t aligned = x & ~3;
    const uint32_t shift = ((uint32_t)x & 3u) * 32u;
    const HVX_Vector v = load_crouton_quad(e, row, aligned, width, 1u, 0, y);
    if (!shift)
        return v;
    const HVX_Vector next = load_crouton_quad(e, row, aligned + 4, width, 1u, 0, y);
    return Q6_V_valign_VVR(next, v, (int)shift);
}

static inline void quad_store(uint8_t *out, HVX_Vector v, uint32_t count) {
    if (count == 4u)
        *(HVX_Vector *)out = v;
    else
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)(count * 32u)), out, v);
}

/* Vectorize a format change, including a zero-start slice of equal logical
 * shape, when each pixel occupies exactly one 32-channel group. */
static int can_move_quad(const Q16Exec *e, uint32_t x_id, uint32_t y_id) {
    const Q16Program *p = e->program;
    const Q16Tensor *x = &p->tensors[x_id], *y = &p->tensors[y_id];
    return x->dims.c == 32u && y->dims.c == 32u && !y->direct &&
           x->full.c == 32u && y->full.c == 32u && !x->padding.c && !y->padding.c &&
           !(y->padding.w & 3u) && x->direct != 2u &&
           (!x->direct || mv_same_dims(x->dims, x->full)) && move_disjoint(e, x_id, y_id);
}

static void mv_quad(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *x = &j->p->tensors[o->x], *y = &j->p->tensors[o->out];
    const uint8_t *vtcm = j->e->vtcm;
    for (uint32_t row = part; row < j->rows; row += parts) {
        const uint32_t b = row / y->dims.h, r = row % y->dims.h;
        const uint32_t sy = r + x->padding.h, dy = r + y->padding.h;
        const uint32_t *dst = quad_block_row(j->p, y, b, dy);
        const uint32_t *src = x->direct ? NULL : quad_block_row(j->p, x, b, sy);
        for (uint32_t col = 0; col < y->dims.w; col += 4u) {
            const uint32_t dx = col + y->padding.w, off = dst[dx / 8u];
            if (off == Q16P_NONE)
                continue;
            const uint32_t count = MV_MIN(4u, y->dims.w - col);
            HVX_Vector v;
            if (x->direct) {
                if (count < 4u) {
                    for (uint32_t t = 0; t < count; t++)
                        mv_copy(j->e, o->x, b, r, col + t, 0, o->out, b, r, col + t, 0, 32u);
                    continue;
                }
                v = *(const HVX_UVector *)(vtcm + q16_tensor_vtcm_offset(j->e, o->x) +
                                           ((size_t)row * x->dims.w + col) * 32u);
            } else {
                v = quad_load(j->e, src, (int32_t)(col + x->padding.w), x->full.w, sy);
            }
            uint8_t *out = j->e->vtcm + off + (dy & 7u) * 256u + (dx & 4u) * 32u;
            quad_store(out, v, count);
        }
    }
}

/* RESIZE_NEAREST_U8 vector form (x and out Crouton, 32-channel groups, out padding.w a multiple of
 * 4): an output quad (4 pixels x 32 channels) is source pixels sx, sx + 1 (sx = p1 + ox / 2), each
 * twice: shuffling the source vector with itself at 32-byte granularity. Items are (b, y) rows
 * times channel groups; blocks are disjoint (move_disjoint), so parts may run in any order. */
static void mv_resize_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Q16Tensor *X = &j->p->tensors[o->x], *Y = &j->p->tensors[o->out];
    const uint32_t xnc = (X->full.c + 31u) / 32u, xnw = (X->full.w + 7u) / 8u, xnh = (X->full.h + 7u) / 8u;
    const uint32_t ync = (Y->full.c + 31u) / 32u, ynw = (Y->full.w + 7u) / 8u, ynh = (Y->full.h + 7u) / 8u;
    const uint32_t groups = Y->dims.c / 32u;
    for (uint32_t item = part; item < j->rows; item += parts) {
        const uint32_t g = item % groups, r = item / groups, b = r / Y->dims.h, y = r % Y->dims.h;
        const uint32_t sy = o->p[0] + y / 2u + X->padding.h, dy = y + Y->padding.h;
        const uint32_t *src = j->p->words + X->block_first + ((b + X->padding.b) * xnh + sy / 8u) * xnw * xnc;
        const uint32_t *dst = j->p->words + Y->block_first + ((b + Y->padding.b) * ynh + dy / 8u) * ynw * ync;
        const uint32_t sg = g + X->padding.c / 32u, dg = g + Y->padding.c / 32u;
        for (uint32_t ox = 0; ox < Y->dims.w; ox += 4u) {
            const uint32_t dx = ox + Y->padding.w, off = dst[dx / 8u * ync + dg];
            if (off == Q16P_NONE)
                continue;
            const int32_t sx = (int32_t)(o->p[1] + ox / 2u + X->padding.w);
            const int32_t aligned = sx & ~3;
            const uint32_t shift = ((uint32_t)sx & 3u) * 32u;
            HVX_Vector v = load_crouton_quad(j->e, src, aligned, X->full.w, xnc, sg, sy);
            if (shift == 96u)
                v = Q6_V_valign_VVR(load_crouton_quad(j->e, src, aligned + 4, X->full.w, xnc, sg, sy), v, 96);
            else if (shift)
                v = Q6_V_vror_VR(v, (int)shift);
            quad_store(j->e->vtcm + off + (dy & 7u) * 256u + (dx & 4u) * 32u, Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -32)),
                       MV_MIN(4u, Y->dims.w - ox));
        }
    }
}

/* Two blocked width slices can meet within one destination vector. */
static void mv_concat_quad(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const uint32_t *ids = j->p->words + o->p[1];
    const Q16Tensor *l = &j->p->tensors[ids[0]], *r = &j->p->tensors[ids[1]], *y = &j->p->tensors[o->out];
    const uint32_t split = l->dims.w;
    for (uint32_t item = part; item < j->rows; item += parts) {
        const uint32_t b = item / y->dims.h, row = item % y->dims.h;
        const uint32_t ly = row + l->padding.h, ry = row + r->padding.h, dy = row + y->padding.h;
        const uint32_t *lrow = quad_block_row(j->p, l, b, ly), *rrow = quad_block_row(j->p, r, b, ry);
        const uint32_t *dst = quad_block_row(j->p, y, b, dy);
        for (uint32_t x = 0; x < y->dims.w; x += 4u) {
            const uint32_t dx = x + y->padding.w, off = dst[dx / 8u];
            if (off == Q16P_NONE)
                continue;
            const uint32_t count = MV_MIN(4u, y->dims.w - x);
            HVX_Vector v;
            if (x >= split) {
                v = quad_load(j->e, rrow, (int32_t)(x - split + r->padding.w), r->full.w, ry);
            } else {
                v = quad_load(j->e, lrow, (int32_t)(x + l->padding.w), l->full.w, ly);
                if (x + count > split) {
                    const HVX_Vector right = quad_load(j->e, rrow, (int32_t)x - (int32_t)split + (int32_t)r->padding.w,
                                                        r->full.w, ry);
                    v = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int)((split - x) * 32u)), v, right);
                }
            }
            quad_store(j->e->vtcm + off + (dy & 7u) * 256u + (dx & 4u) * 32u, v, count);
        }
    }
}

#endif

static void mv_resize(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Op *o = j->o;
    const Qnn16Shape Y = j->p->tensors[o->out].dims;
    for (uint32_t r = part; r < j->rows; r += parts) {
        uint32_t b = r / Y.h, y = r % Y.h;
        for (uint32_t x = 0; x < Y.w; x++)
            mv_copy(j->e, o->x, b, o->p[0] + y / 2u, o->p[1] + x / 2u, 0, o->out, b, y, x, 0, Y.c);
    }
}

static void mv_zap(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    if (o->p[2] >= 8u)
        return;
    for (uint32_t i = part; i < j->rows; i += parts) {
        uint8_t *blk = e->vtcm + j->p->words[o->p[0] + i];
        for (uint32_t row = 0; row < 8u; row++)
            memset(blk + (row * 8u + o->p[2]) * 32u, (int)o->p[3], (8u - o->p[2]) * 32u);
    }
}

static void mv_task(void *ctx, uint32_t part, uint32_t parts) {
    const MoveJob *j = ctx;
    switch (j->o->kind) {
    case Q16_INPUT_U8:
#ifdef __HVX__
        if (j->vec && parts <= 16u) {
            mv_input_vec(j, part, parts);
            break;
        }
#endif
        mv_input(j, part, parts);
        break;
    case Q16_OUTPUT_U8:
#ifdef __HVX__
        if (j->stream && parts <= 8u) {
            mv_output_stream(j, part, parts);
            break;
        }
        if (j->vec && parts <= 8u) {
            mv_output_vec(j, part, parts);
            break;
        }
#endif
        mv_output(j, part, parts);
        break;
    case Q16_FORMAT_U8:
#ifdef __HVX__
        if (j->vec) {
            mv_quad(j, part, parts);
            break;
        }
#endif
        mv_format(j, part, parts);
        break;
    case Q16_CONCAT_U8:
#ifdef __HVX__
        if (j->vec) {
            mv_concat_quad(j, part, parts);
            break;
        }
#endif
        mv_concat(j, part, parts);
        break;
    case Q16_SLICE_U8:
#ifdef __HVX__
        if (j->vec) {
            mv_quad(j, part, parts);
            break;
        }
#endif
        mv_slice(j, part, parts);
        break;
    case Q16_S2D_U8:
#ifdef __HVX__
        if (j->vec) {
            mv_s2d_vec(j, part, parts);
            break;
        }
#endif
        mv_s2d(j, part, parts);
        break;
    case Q16_RESIZE_NEAREST_U8:
#ifdef __HVX__
        if (j->vec) {
            mv_resize_vec(j, part, parts);
            break;
        }
#endif
        mv_resize(j, part, parts);
        break;
    case Q16_ZAP_U8: mv_zap(j, part, parts); break;
    default: break;
    }
}

int q16_a8_move_fast(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    (void)cursor;
    const Q16Program *p = e->program;
    MoveJob job;
    q16_a8_zero(&job, sizeof job);
    job.e = e;
    job.p = p;
    job.o = o;
    switch (o->kind) {
    case Q16_INPUT_U8: {
        if (!mv_u8(p, o->out) || o->p[0] >= p->header->inputs)
            return 0;
        Qnn16Shape tile = p->tensors[o->out].dims;
        if (!tile.h)
            return 1;
        job.rows = tile.b * tile.h;
        /* One pixel's channels (a whole number of vectors, at most 512 bytes) staged per part. */
        const uint32_t pc = p->io[o->p[0]].dims.c;
        if (!(pc % 32u) && pc <= 128u)
            job.stage = e->vtcm + Q16P_COMPLETION_OFFSET;
        /* Vector form: direct, unpadded 32-channel tile, 128-aligned, over a 32-channel source. */
        const Q16Tensor *ot = &p->tensors[o->out];
        job.vec = job.stage && pc == 32u && tile.c == 32u && ot->direct == 1u && !(ot->offset & 127u) &&
                  mv_same_dims(ot->dims, ot->full) && !ot->padding.b && !ot->padding.h && !ot->padding.w &&
                  !ot->padding.c && !(io_offset_of(p, o->p[0]) & 127u);
#ifdef __HVX__
        if (job.vec && e->parallel && mv_input_cached(&job, ot))
            return 1;
#endif
        break;
    }
    case Q16_OUTPUT_U8: {
        if (!mv_u8(p, o->x) || o->p[0] >= p->header->outputs)
            return 0;
        Qnn16Shape tile = p->tensors[o->x].dims;
        if (!tile.h)
            return 1;
        job.rows = tile.b * tile.h;
#ifdef __HVX__
        /* Row streams for a Crouton x whose channels fill the output pixels (out_mul_u8 takes a
         * normal positive scale with |code - zp| <= 255; this exponent range keeps it exact). */
        const Q16Tensor *xt = &p->tensors[o->x];
        const Q16Io *oio = &p->io[p->header->inputs + o->p[0]];
        const uint32_t es = (o->p[4] >> 23) & 255u;
        job.stream = !xt->direct && !(xt->padding.c & 31u) && oio->dims.c == tile.c && es && es <= 200u &&
                     !(o->p[4] >> 31) && o->p[5] <= 255u && !(io_offset_of(p, p->header->inputs + o->p[0]) & 127u);
        if (job.stream)
            break;
        /* Vector form when x lives in VTCM: float table of every code in the completion tile. */
        if (p->tensors[o->x].direct != 2u) {
            job.stage = e->vtcm + Q16P_COMPLETION_OFFSET;
            job.vec = 1;
            float *t = (float *)(job.stage + 1024u);
            const float scale = mv_f32_of_bits(o->p[4]);
            for (int32_t code = 0; code < 256; code++)
                t[code] = (code - (int32_t)o->p[5]) * scale;
        }
#endif
        break;
    }
    case Q16_FORMAT_U8: {
        if (!mv_u8(p, o->x) || !mv_u8(p, o->out) || o->x == o->out ||
            !mv_same_dims(p->tensors[o->x].dims, p->tensors[o->out].dims))
            return 0;
        Qnn16Shape s = p->tensors[o->out].dims;
        if (!s.h)
            return 1;
        job.rows = s.b * s.h;
#ifdef __HVX__
        job.vec = can_move_quad(e, o->x, o->out);
#endif
        break;
    }
    case Q16_CONCAT_U8: {
        uint32_t axis = o->p[0], first = o->p[1], count = o->p[2];
        if (axis > 3u || !mv_u8(p, o->out))
            return 0;
        uint64_t rows = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            if (!mv_u8(p, id) || id == o->out)
                return 0;
            rows += (uint64_t)p->tensors[id].dims.b * p->tensors[id].dims.h;
        }
        if (rows > 0xffffffffu)
            return 0;
        job.rows = (uint32_t)rows;
#ifdef __HVX__
        if (axis == 2u && count == 2u) {
            const Q16Tensor *left = &p->tensors[p->words[first]], *right = &p->tensors[p->words[first + 1u]];
            const Q16Tensor *dst = &p->tensors[o->out];
            if (!left->direct && !right->direct && can_move_quad(e, p->words[first], o->out) &&
                can_move_quad(e, p->words[first + 1u], o->out)) {
                job.vec = 1;
                job.rows = dst->dims.b * dst->dims.h;
            }
        }
#endif
        break;
    }
    case Q16_SLICE_U8: {
        uint32_t axis = o->p[0], start = o->p[1];
        if (axis > 3u || !mv_u8(p, o->x) || !mv_u8(p, o->out) || o->x == o->out)
            return 0;
        Qnn16Shape s = p->tensors[o->out].dims, src = p->tensors[o->x].dims;
        for (uint32_t a = 0; a < 4u; a++) {
            uint64_t need = (uint64_t)mv_dim_of_axis(s, a) + (a == axis ? start : 0u);
            if (need > mv_dim_of_axis(src, a))
                return 0;
        }
        if (!s.h)
            return 1;
        job.rows = s.b * s.h;
#ifdef __HVX__
        job.vec = !start && mv_same_dims(s, src) &&
                  can_move_quad(e, o->x, o->out);
#endif
        break;
    }
    case Q16_S2D_U8: {
        if (!mv_u8(p, o->x) || !mv_u8(p, o->out) || o->x == o->out)
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        if (X.b != Y.b || !Y.h)
            return 0;
        job.rows = Y.b * Y.h;
#ifdef __HVX__
        const Q16Tensor *x = &p->tensors[o->x], *y = &p->tensors[o->out];
        if (!x->direct && !y->direct && !move_disjoint(e, o->x, o->out))
            return 0;
        if (!x->direct && !y->direct && X.b == 1u && x->full.b == 1u && y->full.b == 1u &&
            !x->padding.b && !(x->padding.c & 31u) && !y->padding.b && !y->padding.h &&
            !y->padding.w && !y->padding.c && !(X.c & 31u) && !(Y.c & 31u) && Y.c == 4u * X.c) {
            job.vec = 1;
            job.rows = Y.h * (Y.c / 64u);
        }
#endif
        break;
    }
    case Q16_RESIZE_NEAREST_U8: {
        if (!mv_u8(p, o->x) || !mv_u8(p, o->out) || o->x == o->out)
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        if (X.b != Y.b || X.c != Y.c)
            return 0;
        if (!Y.h || !Y.w)
            return 1;
        if (o->p[0] + (Y.h - 1u) / 2u >= X.h || o->p[1] + (Y.w - 1u) / 2u >= X.w)
            return 0;
        job.rows = Y.b * Y.h;
#ifdef __HVX__
        const Q16Tensor *xt = &p->tensors[o->x], *yt = &p->tensors[o->out];
        if (!xt->direct && !yt->direct && !(Y.c & 31u) && !(xt->padding.c & 31u) && !(yt->padding.c & 31u) &&
            !(yt->padding.w & 3u) && move_disjoint(e, o->x, o->out)) {
            job.vec = 1;
            job.rows = Y.b * Y.h * (Y.c / 32u);
        }
#endif
        break;
    }
    case Q16_ZAP_U8: {
        if (o->p[2] >= 8u)
            return 1;
        job.rows = o->p[1];
        break;
    }
    default:
        return 0;
    }
    if (job.rows == 0)
        return 1;
    if (e->parallel)
        e->parallel(mv_task, &job);
    else
        mv_task(&job, 0, 1);
    return 1;
}
