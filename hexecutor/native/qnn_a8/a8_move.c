/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Fast form for the a8 path; contract in a8.h. Kinds: INPUT_U8, OUTPUT_U8, FORMAT_U8,
 * CONCAT_U8, SLICE_U8, S2D_U8, RESIZE_NEAREST_U8, ZAP_U8. The portable handlers in
 * a8_exec.c are the reference: anything unusual returns 0 and falls back.
 * Work is split over output rows (b, y) (ZAP: over blocks); each output element is
 * written by exactly one part. Addressing goes through q16x_ptr once per run of
 * channels that share a 32-channel padded group (a U8 pixel's channels are
 * contiguous inside one group). Absent source blocks read 0, absent destination
 * blocks are skipped, as in the reference. */
#pragma STDC FP_CONTRACT OFF
#include "a8.h"
#include "../qnn16/qnn16_ext.h"
#include <string.h>
#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#define MV_MIN(a, b) ((a) < (b) ? (a) : (b))

typedef struct {
    Q16Exec *e;
    const Q16Program *p;
    const Q16Op *o;
    uint32_t rows; /* parallel work items: (b, y) rows, or blocks for ZAP */
    uint8_t *stage; /* INPUT_U8: completion tile, 512 bytes per part, or NULL */
    int vec;        /* INPUT_U8: mv_input_vec applies */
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
 * output vector. Per lane, est + 2 = s * inv + zp + 2.5 in qf32, floored through an int round
 * trip (vconv's rounding mode does not matter: the remainder's sign corrects it). qf32 keeps est
 * within 1e-4 of the exact t like the scalar estimate (a8.h argument in mv_input_code), so a lane
 * whose fraction is 2^-12 away from an integer, or whose est is below -1.5 or above 256.5 (it
 * saturates either way), has the exact code. Other lanes, NaN and infinities take the scalar
 * mv_input_code through this part's 128 bytes of the completion tile. */
static void mv_input_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
    const Q16Io *io = &j->p->io[o->p[0]];
    const Q16Tensor *T = &j->p->tensors[o->out];
    const Qnn16Shape tile = T->dims;
    const float *base = (const float *)(e->exchange + io->offset);
    const float scale = mv_f32_of_bits(o->p[4]), inv = 1.0f / scale, zp = (float)o->p[5];
    const uint32_t fill = o->p[5];
    uint8_t *out = e->vtcm + T->offset;
    float *spill = (float *)(j->stage + part * 128u);
    const uint32_t P = tile.b * tile.h * tile.w, V = (P + 3u) / 4u;
    const uint32_t v0 = (uint32_t)(((uint64_t)V * part) / parts), v1 = (uint32_t)(((uint64_t)V * (part + 1u)) / parts);
    const HVX_Vector vinv = Q6_V_vsplat_R((int)(*(const uint32_t *)&inv));
    const float c2 = zp + 2.5f, lo_sat = 0.5f, hi_sat = 258.5f, eps = 0x1p-12f, eps1 = 1.0f - 0x1p-12f, top = 259.0f;
    const HVX_Vector vc2 = Q6_V_vsplat_R((int)(*(const uint32_t *)&c2));
    const HVX_Vector vzero = Q6_V_vzero(), vone = Q6_V_vsplat_R(1), vfill = Q6_V_vsplat_R((int)fill);
    const HVX_Vector vtop = Q6_V_vsplat_R((int)(*(const uint32_t *)&top));
    const HVX_Vector vlo = Q6_V_vsplat_R((int)(*(const uint32_t *)&lo_sat)), vhi = Q6_V_vsplat_R((int)(*(const uint32_t *)&hi_sat));
    const HVX_Vector veps = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps)), veps1 = Q6_V_vsplat_R((int)(*(const uint32_t *)&eps1));
    const HVX_Vector vfone = Q6_V_vsplat_R(0x3f800000), vexp = Q6_V_vsplat_R(0x7f800000), v255 = Q6_V_vsplat_R(255);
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
            const int64_t sy = (int64_t)y + (int32_t)o->p[1], sx = (int64_t)x + (int32_t)o->p[2];
            if (sy < 0 || sy >= (int64_t)io->dims.h || sx < 0 || sx >= (int64_t)io->dims.w) {
                w[q] = vfill;
            } else {
                const float *px = base + (((size_t)(b + o->p[3]) * io->dims.h + (size_t)sy) * io->dims.w + (size_t)sx) * 32u;
                const HVX_Vector f = *(const HVX_UVector *)px;
                const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f, vinv), vc2));
                const HVX_Vector tc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(t2, vzero), vtop);
                HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
                HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
                const HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(vzero, d);
                n2 = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(n2, vone), n2);
                d = Q6_V_vmux_QVV(neg, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(d, vfone)), d);
                /* safe: fraction inside the margin, or saturating either way */
                HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(d, veps), Q6_Q_vcmp_gt_VsfVsf(veps1, d));
                safe = Q6_Q_or_QQ(safe, Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(vlo, t2), Q6_Q_vcmp_gt_VsfVsf(t2, vhi)));
                /* NaN and infinities (exponent all ones) are never safe */
                safe = Q6_Q_and_QQn(safe, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(f, vexp), vexp));
                HVX_Vector code = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(n2, vtwo), vzero), v255);
                HVX_Vector unsafe = Q6_V_vand_QR(Q6_Q_not_Q(safe), 0x01010101);
                HVX_Vector m = unsafe;
                m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 64));
                m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 32));
                m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 16));
                m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 8));
                m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 4));
                if (Q6_R_vextract_VR(m, 0)) {
                    /* rare: exact scalar codes for the unsafe lanes */
                    volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
                    sv[0] = f;
                    float fs[32];
                    uint32_t us[32], cs[32];
                    for (uint32_t k = 0; k < 32u; k++)
                        fs[k] = ((volatile float *)spill)[k];
                    sv[0] = unsafe;
                    for (uint32_t k = 0; k < 32u; k++)
                        us[k] = ((volatile uint32_t *)spill)[k];
                    sv[0] = code;
                    for (uint32_t k = 0; k < 32u; k++)
                        cs[k] = ((volatile uint32_t *)spill)[k];
                    for (uint32_t k = 0; k < 32u; k++)
                        if (us[k])
                            cs[k] = mv_input_code(fs[k], scale, inv, zp, fill);
                    for (uint32_t k = 0; k < 32u; k++)
                        ((volatile uint32_t *)spill)[k] = cs[k];
                    code = sv[0];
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
static void mv_output_vec(const MoveJob *j, uint32_t part, uint32_t parts) {
    const Q16Exec *e = j->e;
    const Q16Op *o = j->o;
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
        if (j->vec && parts <= 8u) {
            mv_output_vec(j, part, parts);
            break;
        }
#endif
        mv_output(j, part, parts);
        break;
    case Q16_FORMAT_U8: mv_format(j, part, parts); break;
    case Q16_CONCAT_U8: mv_concat(j, part, parts); break;
    case Q16_SLICE_U8: mv_slice(j, part, parts); break;
    case Q16_S2D_U8: mv_s2d(j, part, parts); break;
    case Q16_RESIZE_NEAREST_U8: mv_resize(j, part, parts); break;
    case Q16_ZAP_U8: mv_zap(j, part, parts); break;
    default: break;
    }
}

int q16_a8_move_fast(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    (void)cursor;
    const Q16Program *p = e->program;
    MoveJob job;
    memset(&job, 0, sizeof job);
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
        break;
    }
    case Q16_S2D_U8: {
        if (!mv_u8(p, o->x) || !mv_u8(p, o->out) || o->x == o->out)
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        if (X.b != Y.b || !Y.h)
            return 0;
        job.rows = Y.b * Y.h;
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
