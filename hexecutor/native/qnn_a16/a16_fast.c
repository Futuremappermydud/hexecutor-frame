/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HVX fast forms for the W8A16 trunk's non-conv ops: the a16 kinds MUL_EW_U16 and
 * INPUT_PAD_U16, and the core kinds as the W8A16 programs use them (U16 S2D, LINCLIP_U16,
 * ADD_U16, INPUT_U16, OUTPUT_U16). Each is bit-identical to its portable handler
 * (qnn16/exec.c, a16_exec.c), which Q16_EXEC_NO_TILE selects; each returns 0 (portable
 * fallback) for any layout or parameter range it does not take.
 *
 * Integer forms keep every intermediate inside int32 lanes by construction (the bounds are
 * checked per op). The float input form estimates in qf32 and recomputes near-tie lanes
 * exactly in scalar code; the float output form forms the IEEE product exactly in integer lanes, after a
 * one-time exhaustive check of all 65536 codes for the op's (scale, zero point). */
#include "a16.h"
#include "../qnn16/qnn16_ext.h"
#include <math.h>
#include <string.h>

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

static float f32_of(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}
static uint32_t bits_of(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof b);
    return b;
}
static int same_shape(Qnn16Shape a, Qnn16Shape b) { return a.b == b.b && a.h == b.h && a.w == b.w && a.c == b.c; }
static int no_pad(Qnn16Shape p) { return !p.b && !p.h && !p.w && !p.c; }
static inline HVX_Vector splat_h(uint32_t v) { return Q6_V_vsplat_R((int)((v & 0xffffu) | (v << 16))); }
static inline HVX_Vector splat_w(uint32_t v) { return Q6_V_vsplat_R((int)v); }
static inline HVX_Vector clamp_u16w(HVX_Vector w) {
    return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(w, Q6_V_vzero()), splat_w(65535u));
}
/* Words of the even (lo) and odd (hi) halfword lanes back into one halfword vector. */
static inline HVX_Vector join_h(HVX_Vector lo, HVX_Vector hi) { return Q6_Vh_vshuffe_VhVh(hi, lo); }

/* ---- whole-block elementwise ops: a list of (dst, src0, src1) 2 KiB blocks or one contiguous span ---- */
typedef struct {
    Q16Exec *e;
    const Q16Op *o;
    const uint32_t *a, *b, *d; /* block word tables (Crouton) or NULL */
    uint8_t *da, *db, *dd;     /* contiguous spans (direct) */
    uint32_t vectors;          /* total 128-byte vectors */
    /* parameters */
    HVX_Vector k0, k1, k2, k3, k4;
    uint32_t s0;
} EwJob;

static inline const HVX_Vector *ew_src(const EwJob *j, const uint32_t *t, uint8_t *span, uint32_t v) {
    return t ? (const HVX_Vector *)(j->e->vtcm + t[v / 16u]) + (v & 15u) : (const HVX_Vector *)span + v;
}
static inline HVX_Vector *ew_dst(const EwJob *j, uint32_t v) {
    return j->d ? (HVX_Vector *)(j->e->vtcm + j->d[v / 16u]) + (v & 15u) : (HVX_Vector *)j->dd + v;
}

/* LINCLIP_U16: v = ((x - p2) * p0 + p4) >> p1 + p3, clamp. k0 = p2, k1 = p0 (halfword pair), k2 = p4, k3 = p3. */
static inline HVX_Vector linclip_w(const EwJob *j, HVX_Vector x) {
    HVX_Vector t = Q6_Vw_vmpyi_VwRh(Q6_Vw_vsub_VwVw(x, j->k0), (int)(j->o->p[0] | j->o->p[0] << 16));
    t = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(t, j->k2), (int)j->s0), j->k3);
    return clamp_u16w(t);
}
static void linclip_task(void *ctx, uint32_t part, uint32_t parts) {
    const EwJob *j = ctx;
    const uint32_t v0 = j->vectors * part / parts, v1 = j->vectors * (part + 1u) / parts;
    for (uint32_t v = v0; v < v1; v++) {
        const HVX_VectorPair X = Q6_Wuw_vzxt_Vuh(*ew_src(j, j->a, j->da, v));
        *ew_dst(j, v) = join_h(linclip_w(j, Q6_V_lo_W(X)), linclip_w(j, Q6_V_hi_W(X)));
    }
}

/* ADD_U16: v = (x*p0 + y*p1 + offset) >> s, s = p2 + 1, offset = 2*p3 + 2^p2. A = x*p0 and
 * B = y*p1 + offset each fit int32 (checked), floor((A + B) / 2^s) =
 * (A >> s) + (B >> s) + (((A & m) + (B & m)) >> s), m = 2^s - 1. k0 = p0, k1 = p1, k2 = offset, k3 = m. */
static inline HVX_Vector add_w(const EwJob *j, HVX_Vector x, HVX_Vector y) {
    const HVX_Vector A = Q6_Vw_vmpyi_VwRh(x, (int)(j->o->p[0] | j->o->p[0] << 16));
    const HVX_Vector B = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyi_VwRh(y, (int)(j->o->p[1] | j->o->p[1] << 16)), j->k2);
    const int s = (int)j->s0;
    HVX_Vector r = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(A, s), Q6_Vw_vasr_VwR(B, s));
    r = Q6_Vw_vadd_VwVw(r, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_vand_VV(A, j->k3), Q6_V_vand_VV(B, j->k3)), s));
    return clamp_u16w(r);
}
static void add_task(void *ctx, uint32_t part, uint32_t parts) {
    const EwJob *j = ctx;
    const uint32_t v0 = j->vectors * part / parts, v1 = j->vectors * (part + 1u) / parts;
    for (uint32_t v = v0; v < v1; v++) {
        const HVX_VectorPair X = Q6_Wuw_vzxt_Vuh(*ew_src(j, j->a, j->da, v));
        const HVX_VectorPair Y = Q6_Wuw_vzxt_Vuh(*ew_src(j, j->b, j->db, v));
        *ew_dst(j, v) = join_h(add_w(j, Q6_V_lo_W(X), Q6_V_lo_W(Y)), add_w(j, Q6_V_hi_W(X), Q6_V_hi_W(Y)));
    }
}

/* MUL_EW_U16 (a16.h): centered = (int32)(u*v + p3 - (v*p1 + u*p2)) (32-bit wrap); with
 * centered = ch*2^16 + cl (ch signed, cl unsigned 16 bits), lo = p0 & 0xffff, hi = p0 >> 16 <= 256:
 *   mixed = (centered*lo) >> 16 = ch*lo + ((cl*lo) >> 16)                 (fits int32)
 *   (mixed + centered*hi) >> 15 = 2*ch*hi + (mixed >> 15) + ((cl*hi + (mixed & 0x7fff)) >> 15)
 * out = clamp((q + p4 + 4) >> 3). k0 = p1, k1 = p2 (halfword pairs), k2 = p3, k3 = lo, k4 = hi. */
static inline HVX_Vector mul_w(const EwJob *j, HVX_Vector uv, HVX_Vector u, HVX_Vector v) {
    HVX_Vector c = Q6_Vw_vadd_VwVw(uv, j->k2);
    c = Q6_Vw_vsub_VwVw(c, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(v, j->k0), Q6_Vw_vmpyie_VwVuh(u, j->k1)));
    const HVX_Vector ch = Q6_Vw_vasr_VwR(c, 16), cl = Q6_V_vand_VV(c, splat_w(0xffffu));
    const HVX_Vector mixed = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(ch, j->k3),
                                            Q6_Vuw_vlsr_VuwR(Q6_Vw_vmpyie_VwVuh(cl, j->k3), 16));
    HVX_Vector t = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(cl, j->k4), Q6_V_vand_VV(mixed, splat_w(0x7fffu)));
    HVX_Vector q = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vmpyie_VwVuh(ch, j->k4), 1), Q6_Vw_vasr_VwR(mixed, 15));
    q = Q6_Vw_vadd_VwVw(q, Q6_Vw_vasr_VwR(t, 15));
    q = Q6_Vw_vadd_VwVw(q, splat_w(j->o->p[4] + 4u));
    return clamp_u16w(Q6_Vw_vasr_VwR(q, 3));
}
static void mul_task(void *ctx, uint32_t part, uint32_t parts) {
    const EwJob *j = ctx;
    const uint32_t v0 = j->vectors * part / parts, v1 = j->vectors * (part + 1u) / parts;
    for (uint32_t v = v0; v < v1; v++) {
        const HVX_Vector xv = *ew_src(j, j->a, j->da, v), yv = *ew_src(j, j->b, j->db, v);
        const HVX_VectorPair X = Q6_Wuw_vzxt_Vuh(xv), Y = Q6_Wuw_vzxt_Vuh(yv), UV = Q6_Wuw_vmpy_VuhVuh(xv, yv);
        *ew_dst(j, v) = join_h(mul_w(j, Q6_V_lo_W(UV), Q6_V_lo_W(X), Q6_V_lo_W(Y)),
                               mul_w(j, Q6_V_hi_W(UV), Q6_V_hi_W(X), Q6_V_hi_W(Y)));
    }
}

/* Operand layout for whole-vector processing: every block present (Crouton) or a direct span
 * whose bytes are a multiple of 128. Returns the vector count, 0 when not eligible. */
static uint32_t ew_bind(const Q16Exec *e, uint32_t id, const uint32_t **table, uint8_t **span) {
    const Q16Program *p = e->program;
    const Q16Tensor *t = &p->tensors[id];
    *table = 0;
    *span = 0;
    if (t->dtype != Q16_U16)
        return 0;
    if (t->direct) {
        uint64_t bytes = (uint64_t)t->full.b * t->full.h * t->full.w * t->full.c * 2u;
        if (t->direct != 1u || (bytes & 127u) || ((t->offset) & 127u) || !same_shape(t->dims, t->full) ||
            !no_pad(t->padding))
            return 0;
        *span = e->vtcm + t->offset;
        return (uint32_t)(bytes / 128u);
    }
    const uint32_t *w = p->words + t->block_first;
    for (uint32_t i = 0; i < t->block_count; i++)
        if (w[i] == Q16P_NONE)
            return 0;
    *table = w;
    return t->block_count * 16u;
}

static void run(Q16Exec *e, void (*task)(void *, uint32_t, uint32_t), void *job) {
    if (e->parallel)
        e->parallel(task, job);
    else
        task(job, 0, 1);
}

static int ew_fast(Q16Exec *e, const Q16Op *o) {
    const Q16Tensor *T = e->program->tensors;
    EwJob j;
    memset(&j, 0, sizeof j);
    j.e = e;
    j.o = o;
    const uint32_t nx = ew_bind(e, o->x, &j.a, &j.da), nd = ew_bind(e, o->out, &j.d, &j.dd);
    if (!nx || nx != nd || (T[o->x].direct != 0) != (T[o->out].direct != 0))
        return 0;
    j.vectors = nx;
    if (o->kind == Q16_LINCLIP_U16) {
        /* reference: ((int64)x - p2) * p0 + p4 (all unsigned 32-bit values), >> p1, + p3 */
        if (o->p[0] > 32767u || o->p[2] > 65535u || o->p[1] > 31u || o->p[4] > 0x3fffffffu || o->p[3] > 0x3fffffffu)
            return 0;
        if ((uint64_t)o->p[0] * 65535u + o->p[4] > 0x7fffffffu)
            return 0;
        j.k0 = splat_w(o->p[2]);
        j.k2 = splat_w(o->p[4]);
        j.k3 = splat_w(o->p[3]);
        j.s0 = o->p[1];
        run(e, linclip_task, &j);
        return 1;
    }
    const uint32_t ny = ew_bind(e, o->y, &j.b, &j.db);
    if (ny != nx || (T[o->y].direct != 0) != (T[o->x].direct != 0))
        return 0;
    if (o->kind == Q16_ADD_U16) {
        const uint32_t shift = o->p[2];
        if (shift > 29u || o->p[0] > 32767u || o->p[1] > 32767u)
            return 0;
        const int64_t offset = (int64_t)(int32_t)o->p[3] * 2 + ((int64_t)1 << shift);
        const int64_t bmax = 65535 * (int64_t)o->p[1] + offset;
        if (offset < -0x40000000ll || bmax > 0x7fffffffll)
            return 0;
        j.k2 = splat_w((uint32_t)(int32_t)offset);
        j.k3 = splat_w((1u << (shift + 1u)) - 1u);
        j.s0 = shift + 1u;
        run(e, add_task, &j);
        return 1;
    }
    if (o->kind == Q16_MUL_EW_U16) {
        if (!same_shape(T[o->x].dims, T[o->y].dims) || !same_shape(T[o->x].dims, T[o->out].dims))
            return 0;
        /* whole vectors: every lane of every block is a logical element */
        for (uint32_t k = 0; k < 3u; k++) {
            const Q16Tensor *t = &T[k == 0 ? o->x : k == 1 ? o->y : o->out];
            if (!same_shape(t->dims, t->full) || !no_pad(t->padding) || (t->dims.h % 8u && !t->direct) ||
                (t->dims.w % 4u && !t->direct) || (t->dims.c % 32u && !t->direct))
                return 0;
        }
        const uint32_t hi = o->p[0] >> 16;
        if (hi > 256u || (int32_t)o->p[4] > 0x3fffffff || (int32_t)o->p[4] < -0x3fffffff)
            return 0;
        j.k0 = splat_h(o->p[1]);
        j.k1 = splat_h(o->p[2]);
        j.k2 = splat_w(o->p[3]);
        j.k3 = splat_h(o->p[0] & 0xffffu);
        j.k4 = splat_h(hi);
        run(e, mul_task, &j);
        return 1;
    }
    return 0;
}

/* ---- U16 S2D (qnn16/exec.c s2d_u16): out(oy, ox, ((ch/32)*4+q)*32 + ch%32) = x(2oy + q/2, 2ox - q%2, ch)
 * read over the input's full grid (padding included), 0 outside it or in absent blocks;
 * logical outputs only. ---- */
typedef struct {
    Q16Exec *e;
    const Q16Tensor *X, *Y;
    const uint32_t *xb, *yb;
    uint32_t xnw, xnc, ynw, ync, groups, rows;
} S2dJob;

static inline HVX_Vector s2d_pair(const S2dJob *j, int32_t fy, int32_t fx, uint32_t cg) {
    if (fy < 0 || fy >= (int32_t)j->X->full.h || fx < 0 || fx >= (int32_t)j->X->full.w)
        return Q6_V_vzero();
    const uint32_t off = j->xb[((uint32_t)fy / 8u * j->xnw + (uint32_t)fx / 4u) * j->xnc + cg];
    if (off == Q16P_NONE)
        return Q6_V_vzero();
    return *(const HVX_Vector *)(j->e->vtcm + off + ((uint32_t)fy & 7u) * 256u + (((uint32_t)fx >> 1) & 1u) * 128u);
}

static void s2d_task(void *ctx, uint32_t part, uint32_t parts) {
    const S2dJob *j = ctx;
    const Q16Tensor *X = j->X, *Y = j->Y;
    const HVX_VectorPred qe = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x00000101);
    const HVX_VectorPred qo = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x01010000);
    const uint32_t items = j->groups * j->rows;
    for (uint32_t it = part; it < items; it += parts) {
        const uint32_t G = it / j->rows, oy = it % j->rows, g = G / 4u, q = G % 4u;
        const uint32_t xlive = X->dims.c > g * 32u ? (X->dims.c - g * 32u < 32u ? X->dims.c - g * 32u : 32u) : 0u;
        const uint32_t ylive = Y->dims.c - G * 32u < 32u ? Y->dims.c - G * 32u : 32u;
        const HVX_VectorPred qx = Q6_Q_vsetq2_R((int)(xlive * 4u)), qy = Q6_Q_vsetq2_R((int)(ylive * 4u));
        const int32_t fyi = (int32_t)(2u * oy + (q >> 1)) + (int32_t)X->padding.h;
        const uint32_t fyo = oy + Y->padding.h;
        const uint32_t pf0 = Y->padding.w / 2u, pf1 = (Y->padding.w + Y->dims.w + 1u) / 2u;
        for (uint32_t pf = pf0; pf < pf1; pf++) {
            const int32_t ox0 = 2 * (int32_t)pf - (int32_t)Y->padding.w;
            const int32_t fx0 = 2 * ox0 - (int32_t)(q & 1u) + (int32_t)X->padding.w;
            HVX_Vector v = Q6_V_vzero();
            if (xlive) {
                const uint32_t cg = g + X->padding.c / 32u;
                const HVX_Vector a = s2d_pair(j, fyi, fx0, cg), b = s2d_pair(j, fyi, fx0 + 2, cg);
                v = (fx0 & 1) ? Q6_Vh_vshuffo_VhVh(b, a) : Q6_Vh_vshuffe_VhVh(b, a);
                v = Q6_V_vmux_QVV(qx, v, Q6_V_vzero());
            }
            HVX_VectorPred st = qy;
            if (ox0 < 0)
                st = Q6_Q_and_QQ(st, qo);
            if (ox0 + 1 >= (int32_t)Y->dims.w)
                st = Q6_Q_and_QQ(st, qe);
            const uint32_t off = j->yb[((fyo / 8u) * j->ynw + (2u * pf) / 4u) * j->ync + G];
            if (off == Q16P_NONE)
                continue;
            Q6_vmem_QRIV(st, j->e->vtcm + off + (fyo & 7u) * 256u + (pf & 1u) * 128u, v);
        }
    }
}

static int s2d_fast(Q16Exec *e, const Q16Op *o) {
    const Q16Tensor *T = e->program->tensors;
    const Q16Tensor *X = &T[o->x], *Y = &T[o->out];
    if (X->direct || Y->direct || X->dtype != Q16_U16 || Y->dtype != Q16_U16 || X->dims.b != 1u || Y->dims.b != 1u ||
        X->full.b != 1u || Y->full.b != 1u || X->padding.b || Y->padding.b || (X->padding.c % 32u) || Y->padding.c ||
        Y->dims.c > 4u * ((X->dims.c + 31u) / 32u) * 32u)
        return 0;
    S2dJob j = {e, X, Y, e->program->words + X->block_first, e->program->words + Y->block_first,
                (X->full.w + 3u) / 4u, (X->full.c + 31u) / 32u, (Y->full.w + 3u) / 4u, (Y->full.c + 31u) / 32u,
                (Y->dims.c + 31u) / 32u, Y->dims.h};
    run(e, s2d_task, &j);
    return 1;
}

/* ---- INPUT_U16 / INPUT_PAD_U16: code = clamp(floor(s / scale + zp + 0.5)) (the reference's double
 * expression equals the exact floor: a boundary s = h * scale, h a half-integer of at most 18 bits,
 * is hit exactly or missed by far more than the double rounding), NaN gives zp. ---- */
static inline uint32_t in_code(float s, float scale, float inv, float zp) {
    if (s != s)
        return (uint32_t)zp;
    float est = s * inv + (zp + 0.5f);
    est = est < -2.0f ? -2.0f : est > 65537.0f ? 65537.0f : est;
    int32_t n = (int32_t)(est + 2.0f) - 2;
    /* n is correct iff (n - zp - 0.5) * scale <= s < (n + 0.5 - zp) * scale; fmaf's sign is exact. */
    while (n > -1 && __builtin_fmaf((float)n - zp - 0.5f, scale, -s) > 0.0f)
        n--;
    while (n < 65536 && __builtin_fmaf((float)n + 0.5f - zp, scale, -s) <= 0.0f)
        n++;
    return n <= 0 ? 0u : n >= 65535 ? 65535u : (uint32_t)n;
}

typedef struct {
    Q16Exec *e;
    const Q16Op *o;
    const float *src; /* batch origin applied */
    uint16_t *out;
    uint32_t P, oh, ow, ih, iw;
    int32_t y0, x0;
    float scale, inv, zp;
} InJob;

/* Codes for one pixel's 32 floats f (already in a cached vector). */
static inline HVX_Vector in_vec(const InJob *j, HVX_Vector f, uint8_t *spill) {
    const float c2 = j->zp + 2.5f, top = 65539.0f, lo = 0.5f, hi = 65537.5f;
    const HVX_Vector vinv = splat_w(bits_of(j->inv)), vz = Q6_V_vzero();
    const HVX_Vector t = Q6_Vqf32_vmpy_VsfVsf(f, vinv);
    const HVX_Vector tsf = Q6_Vsf_equals_Vqf32(t);
    const HVX_Vector e2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t, splat_w(bits_of(c2))));
    const HVX_Vector tc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e2, vz), splat_w(bits_of(top)));
    HVX_Vector n2 = Q6_Vw_equals_Vsf(tc);
    HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tc, Q6_Vsf_equals_Vw(n2)));
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(vz, d);
    n2 = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(n2, splat_w(1)), n2);
    d = Q6_V_vmux_QVV(neg, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(d, splat_w(0x3f800000u))), d);
    /* margin: (|t| + e2) * 2^-20 + 2^-12, five times the estimate's error bound */
    const HVX_Vector mag = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_vand_VV(tsf, splat_w(0x7fffffffu)),
                                                                    Q6_V_vand_VV(e2, splat_w(0x7fffffffu))));
    const HVX_Vector eps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(mag, splat_w(bits_of(0x1p-20f))), splat_w(bits_of(0x1p-12f))));
    const HVX_Vector eps1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(splat_w(0x3f800000u), eps));
    HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(d, eps), Q6_Q_vcmp_gt_VsfVsf(eps1, d));
    safe = Q6_Q_or_QQ(safe, Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(splat_w(bits_of(lo)), e2),
                                       Q6_Q_vcmp_gt_VsfVsf(e2, splat_w(bits_of(hi)))));
    const HVX_Vector vexp = splat_w(0x7f800000u);
    safe = Q6_Q_and_QQn(safe, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(f, vexp), vexp));
    HVX_Vector code = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(n2, splat_w(2)), vz), splat_w(65535u));
    const HVX_Vector unsafe = Q6_V_vand_QR(Q6_Q_not_Q(safe), 0x01010101);
    HVX_Vector m = Q6_V_vor_VV(unsafe, Q6_V_vror_VR(unsafe, 64));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 32));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 16));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 8));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 4));
    if (Q6_R_vextract_VR(m, 0)) {
        /* Near-tie lanes through this part's slot of the completion tile (VTCM, so scalar and
         * vector accesses agree; DDR is L1 write-back and HVX bypasses L1). */
        volatile HVX_Vector *sv = (volatile HVX_Vector *)spill;
        sv[0] = f;
        sv[1] = unsafe;
        sv[2] = code;
        volatile const float *fs = (volatile const float *)spill;
        volatile const uint32_t *us = (volatile const uint32_t *)(spill + 128u);
        volatile uint32_t *cs = (volatile uint32_t *)(spill + 256u);
        for (uint32_t k = 0; k < 32u; k++)
            if (us[k])
                cs[k] = in_code(fs[k], j->scale, j->inv, j->zp);
        code = sv[2];
    }
    return code;
}

static void in_task(void *ctx, uint32_t part, uint32_t parts) {
    const InJob *j = ctx;
    const uint32_t V = (j->P + 1u) / 2u;
    const uint32_t v0 = V * part / parts, v1 = V * (part + 1u) / parts;
    const HVX_Vector fill = splat_w((uint32_t)j->zp);
    uint8_t *spill = j->e->vtcm + Q16P_COMPLETION_OFFSET + (part & 3u) * 384u;
    for (uint32_t v = v0; v < v1; v++) {
        HVX_Vector w[2];
        for (uint32_t k = 0; k < 2u; k++) {
            const uint32_t pix = 2u * v + k;
            if (pix >= j->P) {
                w[k] = Q6_V_vzero();
                continue;
            }
            const uint32_t x = pix % j->ow, yb = pix / j->ow, y = yb % j->oh, b = yb / j->oh;
            const int32_t sy = j->y0 + (int32_t)y, sx = j->x0 + (int32_t)x;
            if (sy < 0 || sy >= (int32_t)j->ih || sx < 0 || sx >= (int32_t)j->iw) {
                w[k] = fill;
                continue;
            }
            /* The exchange is uncached: one HVX load per pixel's 32 floats. */
            w[k] = in_vec(j, *(const HVX_UVector *)(j->src + (((size_t)b * j->ih + (size_t)sy) * j->iw + (size_t)sx) * 32u), spill);
        }
        const HVX_Vector h = Q6_Vuh_vpack_VwVw_sat(w[1], w[0]);
        if (2u * v + 2u <= j->P)
            *(HVX_Vector *)(j->out + 64u * v) = h;
        else
            Q6_vmem_QRIV(Q6_Q_vsetq_R(64), j->out + 64u * v, h);
    }
}

static int input_fast(Q16Exec *e, const Q16Op *o) {
    const Q16Program *p = e->program;
    const Q16Tensor *t = &p->tensors[o->out];
    const Q16Io *io = &p->io[o->p[0]];
    if (o->p[0] >= p->header->inputs || t->direct != 1u || t->dtype != Q16_U16 || (t->offset & 127u) || !same_shape(t->dims, t->full) || !no_pad(t->padding) || !t->dims.b ||
        t->dims.c != 32u || io->dims.c != 32u || o->p[3] >= io->dims.b || t->dims.b > io->dims.b - o->p[3] || ((uintptr_t)e->exchange + io->offset) & 3u)
        return 0;
    InJob j;
    j.e = e;
    j.o = o;
    j.src = (const float *)(e->exchange + io->offset) + (size_t)o->p[3] * io->dims.h * io->dims.w * 32u;
    j.out = (uint16_t *)(e->vtcm + t->offset);
    j.oh = t->dims.h;
    j.ow = t->dims.w;
    j.P = t->dims.b * j.oh * j.ow;
    j.ih = io->dims.h;
    j.iw = io->dims.w;
    j.y0 = (int32_t)o->p[1];
    j.x0 = (int32_t)o->p[2];
    if (o->kind == Q16_INPUT_U16 && (j.y0 < 0 || j.x0 < 0 || (uint32_t)j.y0 + j.oh > j.ih || (uint32_t)j.x0 + j.ow > j.iw))
        return 0; /* the core reads no padding: only fully inside windows */
    j.scale = f32_of(o->p[4]);
    j.inv = 1.0f / j.scale;
    j.zp = (float)o->p[5];
    run(e, in_task, &j);
    return 1;
}

/* ---- OUTPUT_U16: dst = float((int32)code - zp) * scale ---- */
/* IEEE product of d (|d| <= 65535) and a normal positive float scale = m * 2^(es - 150), m 24-bit:
 * P = |d| * m < 2^40 is formed exactly as Q * 2^16 + R from 12-bit halves of m, shifted right by
 * k = max(0, bitlen(Q) - 15) so at most 31 bits remain, with the dropped bits folded into a sticky
 * LSB; the int -> float conversion then rounds once (to nearest even), and the exponent is moved
 * by k + es - 150. */
static inline HVX_Vector out_mul(HVX_Vector d, HVX_Vector vmh, HVX_Vector vml, HVX_Vector vadj) {
    const HVX_Vector z = Q6_V_vzero();
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(z, d);
    const HVX_Vector a = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(z, d), d);
    const HVX_Vector A = Q6_Vw_vmpyie_VwVuh(a, vmh), B = Q6_Vw_vmpyie_VwVuh(a, vml);
    const HVX_Vector lo = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_V_vand_VV(A, splat_w(15u)), 12), B);
    const HVX_Vector R = Q6_V_vand_VV(lo, splat_w(0xffffu));
    const HVX_Vector Q = Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(A, 4), Q6_Vuw_vlsr_VuwR(lo, 16));
    const HVX_Vector bl = Q6_Vw_vsub_VwVw(splat_w(32u), Q6_Vuw_vcl0_Vuw(Q));
    const HVX_Vector k = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(bl, splat_w(15u)), z);
    const HVX_Vector mask = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(splat_w(1u), k), splat_w(1u));
    HVX_Vector V = Q6_V_vor_VV(Q6_Vw_vasl_VwVw(Q, Q6_Vw_vsub_VwVw(splat_w(16u), k)), Q6_Vw_vlsr_VwVw(R, k));
    /* sticky: any dropped bit of R set */
    V = Q6_V_vor_VV(V, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(R, mask), z), splat_w(1u), z));
    const HVX_Vector f = Q6_Vsf_equals_Vw(V);
    HVX_Vector bits = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k, vadj), 23));
    bits = Q6_V_vor_VV(bits, Q6_V_vmux_QVV(neg, splat_w(0x80000000u), z));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, z), z, bits);
}
typedef struct {
    uint32_t scale, zp;
    int ok;
} OutCheck;
static OutCheck out_checks[16];
static uint32_t out_check_count;

/* 1 when the vector product equals the scalar float product for all 65536 codes. */
static int out_vector_exact(const Q16Exec *e, uint32_t scale_bits, uint32_t zp) {
    for (uint32_t i = 0; i < out_check_count; i++)
        if (out_checks[i].scale == scale_bits && out_checks[i].zp == zp)
            return out_checks[i].ok;
    const float scale = f32_of(scale_bits);
    const uint32_t m = (scale_bits & 0x7fffffu) | 0x800000u, es = (scale_bits >> 23) & 255u;
    if (!es || es > 200u || (scale_bits >> 31))
        return 0;
    const HVX_Vector vmh = splat_h(m >> 12), vml = splat_h(m & 4095u), vadj = splat_w(es - 150u), vzp = splat_w(zp);
    int ok = 1;
    /* Through the completion tile (VTCM): scalar and vector accesses agree there. */
    volatile uint32_t *idx = (volatile uint32_t *)(e->vtcm + Q16P_COMPLETION_OFFSET);
    volatile const float *r = (volatile const float *)(e->vtcm + Q16P_COMPLETION_OFFSET + 128u);
    for (uint32_t c0 = 0; c0 < 65536u && ok; c0 += 32u) {
        for (uint32_t k = 0; k < 32u; k++)
            idx[k] = c0 + k;
        const HVX_Vector codes = *(volatile HVX_Vector *)idx;
        *(volatile HVX_Vector *)r = out_mul(Q6_Vw_vsub_VwVw(codes, vzp), vmh, vml, vadj);
        for (uint32_t k = 0; k < 32u; k++) {
            const float ref = ((int32_t)(c0 + k) - (int32_t)zp) * scale;
            if (bits_of(r[k]) != bits_of(ref)) {
                ok = 0;
                break;
            }
        }
    }
    if (out_check_count < 16u)
        out_checks[out_check_count++] = (OutCheck){scale_bits, zp, ok};
    return ok;
}

/* Store lanes 0 .. n-1 (bytes, n <= 128) of v at dst, any alignment. */
static inline void put_bytes(uint8_t *dst, HVX_Vector v, uint32_t n) {
    const uint32_t a = (uint32_t)(uintptr_t)dst & 127u;
    uint8_t *base = dst - a;
    const HVX_Vector r = a ? Q6_V_vror_VR(v, (int)(128u - a)) : v;
    const uint32_t end = a + n < 128u ? a + n : 128u;
    Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)end), Q6_Q_vsetq_R((int)a)), base, r);
    if (a + n > 128u)
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)(a + n - 128u)), base + 128u, r);
}

typedef struct {
    Q16Exec *e;
    const Q16Op *o;
    const Q16Tensor *X;
    const uint32_t *xb;
    float *dst; /* batch and origin applied: pixel (y, x) at dst + (y * W + x) * C */
    uint32_t W, C, xnw, xnc, items;
    HVX_Vector vmh, vml, vadj, vzp;
} OutJob;

static void out_task(void *ctx, uint32_t part, uint32_t parts) {
    const OutJob *j = ctx;
    const Q16Tensor *X = j->X;
    const uint32_t groups = (X->dims.c + 31u) / 32u, pairs = (X->dims.w + 1u + (X->padding.w & 1u)) / 2u;
    for (uint32_t it = part; it < j->items; it += parts) {
        const uint32_t g = it % groups, rp = it / groups, y = rp / pairs, pr = rp % pairs;
        const uint32_t fy = y + X->padding.h, fxp = X->padding.w / 2u + pr; /* full pair index */
        const uint32_t n = X->dims.c - 32u * g < 32u ? X->dims.c - 32u * g : 32u;
        const uint32_t off = j->xb[((fy / 8u) * j->xnw + (2u * fxp) / 4u) * j->xnc + g + X->padding.c / 32u];
        const HVX_Vector v = off == Q16P_NONE ? Q6_V_vzero()
                                              : *(const HVX_Vector *)(j->e->vtcm + off + (fy & 7u) * 256u + (fxp & 1u) * 128u);
        const HVX_VectorPair W = Q6_Wuw_vzxt_Vuh(v);
        for (uint32_t k = 0; k < 2u; k++) {
            const int32_t x = (int32_t)(2u * fxp + k) - (int32_t)X->padding.w;
            if (x < 0 || x >= (int32_t)X->dims.w)
                continue;
            const HVX_Vector codes = k ? Q6_V_hi_W(W) : Q6_V_lo_W(W);
            const HVX_Vector f = out_mul(Q6_Vw_vsub_VwVw(codes, j->vzp), j->vmh, j->vml, j->vadj);
            put_bytes((uint8_t *)(j->dst + ((size_t)y * j->W + (uint32_t)x) * j->C + 32u * g), f, 4u * n);
        }
    }
}

static int output_fast(Q16Exec *e, const Q16Op *o) {
    const Q16Program *p = e->program;
    const Q16Tensor *X = &p->tensors[o->x];
    if (o->p[0] >= p->header->outputs || X->direct || X->dtype != Q16_U16 || X->dims.b != 1u || X->padding.b ||
        (X->padding.c % 32u) || o->p[5] > 65535u)
        return 0;
    const Q16Io *io = &p->io[p->header->inputs + o->p[0]];
    if (io->dims.c != X->dims.c || o->p[3] >= io->dims.b || o->p[1] + X->dims.h > io->dims.h ||
        o->p[2] + X->dims.w > io->dims.w)
        return 0;
    if (!out_vector_exact(e, o->p[4], o->p[5]))
        return 0;
    OutJob j;
    j.e = e;
    j.o = o;
    j.X = X;
    j.xb = p->words + X->block_first;
    j.W = io->dims.w;
    j.C = io->dims.c;
    j.dst = (float *)(e->exchange + io->offset) +
            (((size_t)o->p[3] * io->dims.h + o->p[1]) * io->dims.w + o->p[2]) * io->dims.c;
    j.xnw = (X->full.w + 3u) / 4u;
    j.xnc = (X->full.c + 31u) / 32u;
    const uint32_t m = (o->p[4] & 0x7fffffu) | 0x800000u;
    j.vmh = splat_h(m >> 12);
    j.vml = splat_h(m & 4095u);
    j.vadj = splat_w(((o->p[4] >> 23) & 255u) - 150u);
    j.vzp = splat_w(o->p[5]);
    const uint32_t pairs = (X->dims.w + 1u + (X->padding.w & 1u)) / 2u;
    j.items = X->dims.h * pairs * ((X->dims.c + 31u) / 32u);
    run(e, out_task, &j);
    return 1;
}

/* ---- U16 CONCAT (axis 2 or 3) and SLICE (axis 2), Crouton in and out, batch 1: logical outputs
 * only, each from its source's logical element (qnn16/exec.c CONCAT / SLICE via gather/scatter). ---- */
enum { CAT_MAX = 8 };
typedef struct {
    Q16Exec *e;
    const Q16Tensor *Y;
    const uint32_t *yb;
    uint32_t ynw, ync, axis, count, pairs, groups;
    uint32_t id[CAT_MAX], off[CAT_MAX]; /* sources and their start along the axis (slice: -start) */
    int32_t shift;                     /* slice: source = output + shift */
} CatJob;

/* Pair vector holding logical pixel x of row y, group g of tensor t (zero if absent). */
static inline HVX_Vector cat_pair(const Q16Exec *e, const Q16Tensor *t, uint32_t b, uint32_t y, uint32_t x, uint32_t g) {
    const uint32_t fy = y + t->padding.h, fx = x + t->padding.w, fb = b + t->padding.b;
    const uint32_t nh = (t->full.h + 7u) / 8u, nw = (t->full.w + 3u) / 4u, nc = (t->full.c + 31u) / 32u;
    const uint32_t off =
        e->program->words[t->block_first + (((fb * nh) + fy / 8u) * nw + fx / 4u) * nc + g + t->padding.c / 32u];
    if (off == Q16P_NONE)
        return Q6_V_vzero();
    return *(const HVX_Vector *)(e->vtcm + off + (fy & 7u) * 256u + ((fx >> 1) & 1u) * 128u);
}
/* Pixel x of tensor t in the even halfword lanes. */
static inline HVX_Vector cat_px(const Q16Exec *e, const Q16Tensor *t, uint32_t b, uint32_t y, uint32_t x, uint32_t g) {
    const HVX_Vector P = cat_pair(e, t, b, y, x, g);
    return ((x + t->padding.w) & 1u) ? Q6_V_vror_VR(P, 2) : P;
}

static void cat_task(void *ctx, uint32_t part, uint32_t parts) {
    const CatJob *j = ctx;
    const Q16Exec *e = j->e;
    const Q16Tensor *Y = j->Y, *T = e->program->tensors;
    const HVX_VectorPred qe = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x00000101);
    const HVX_VectorPred qo = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x01010000);
    const uint32_t items = Y->dims.b * Y->dims.h * j->pairs * j->groups;
    for (uint32_t it = part; it < items; it += parts) {
        const uint32_t G = it % j->groups, rp = it / j->groups, yb = rp / j->pairs, y = yb % Y->dims.h, b = yb / Y->dims.h;
        const uint32_t pf = Y->padding.w / 2u + rp % j->pairs; /* full pair */
        const int32_t x0 = 2 * (int32_t)pf - (int32_t)Y->padding.w;
        const uint32_t ylive = Y->dims.c - 32u * G < 32u ? Y->dims.c - 32u * G : 32u;
        HVX_VectorPred st = Q6_Q_vsetq2_R((int)(ylive * 4u));
        if (x0 < 0)
            st = Q6_Q_and_QQ(st, qo);
        if (x0 + 1 >= (int32_t)Y->dims.w)
            st = Q6_Q_and_QQ(st, qe);
        HVX_Vector v;
        if (j->axis == 2u) {
            HVX_Vector E[2];
            for (uint32_t k = 0; k < 2u; k++) {
                const int32_t x = x0 + (int32_t)k;
                E[k] = Q6_V_vzero();
                if (x < 0 || x >= (int32_t)Y->dims.w)
                    continue;
                if (j->count == 1u) {
                    E[k] = cat_px(e, &T[j->id[0]], b, y, (uint32_t)(x + j->shift), G);
                    continue;
                }
                uint32_t i = 0;
                while (i + 1u < j->count && (uint32_t)x >= j->off[i + 1u])
                    i++;
                E[k] = cat_px(e, &T[j->id[i]], b, y, (uint32_t)x - j->off[i], G);
            }
            v = Q6_Vh_vshuffe_VhVh(E[1], E[0]);
        } else {
            v = Q6_V_vzero();
            const uint32_t lo = 32u * G, hi = lo + ylive;
            for (uint32_t i = 0; i < j->count; i++) {
                const Q16Tensor *t = &T[j->id[i]];
                const uint32_t ca = j->off[i], cb = ca + t->dims.c;
                if (cb <= lo || ca >= hi)
                    continue;
                /* lanes c of out group G = source channel lo + c - a */
                const int32_t s0 = (int32_t)lo - (int32_t)ca;
                const int32_t sg = s0 >= 0 ? s0 / 32 : -1 - ((-s0 - 1) / 32), sh = s0 - 32 * sg;
                const uint32_t ng = (t->dims.c + 31u) / 32u;
                const HVX_Vector p0 = sg >= 0 && (uint32_t)sg < ng ? cat_pair(e, t, b, y, (uint32_t)x0, (uint32_t)sg) : Q6_V_vzero();
                const HVX_Vector p1 = sg + 1 >= 0 && (uint32_t)(sg + 1) < ng ? cat_pair(e, t, b, y, (uint32_t)x0, (uint32_t)(sg + 1)) : Q6_V_vzero();
                const HVX_Vector w = sh ? Q6_V_valign_VVR(p1, p0, sh * 4) : p0;
                const uint32_t c0 = ca > lo ? ca - lo : 0u, c1 = (cb < hi ? cb : hi) - lo;
                const HVX_VectorPred q = Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)(c1 * 4u)), Q6_Q_vsetq_R((int)(c0 * 4u)));
                v = Q6_V_vmux_QVV(q, w, v);
            }
        }
        const uint32_t fy = y + Y->padding.h, ynh = (Y->full.h + 7u) / 8u;
        const uint32_t off = j->yb[(((b + Y->padding.b) * ynh + fy / 8u) * j->ynw + (2u * pf) / 4u) * j->ync + G];
        if (off != Q16P_NONE)
            Q6_vmem_QRIV(st, j->e->vtcm + off + (fy & 7u) * 256u + (pf & 1u) * 128u, v);
    }
}

#ifdef A16_DEBUG
#include <stdio.h>
#define A16_REJECT(n) do { printf("a16 cat_fast reject %d\n", n); return 0; } while (0)
#else
#define A16_REJECT(n) return 0
#endif
static int cat_tensor_ok(const Q16Tensor *t) {
    return !t->direct && t->dtype == Q16_U16 && !(t->padding.c % 32u);
}

static int cat_fast(Q16Exec *e, const Q16Op *o) {
    const Q16Program *p = e->program;
    const Q16Tensor *T = p->tensors, *Y = &T[o->out];
    if (!cat_tensor_ok(Y) || Y->padding.c)
        A16_REJECT(1);
    CatJob j;
    memset(&j, 0, sizeof j);
    j.e = e;
    j.Y = Y;
    j.yb = p->words + Y->block_first;
    j.ynw = (Y->full.w + 3u) / 4u;
    j.ync = (Y->full.c + 31u) / 32u;
    j.pairs = (Y->dims.w + 1u + (Y->padding.w & 1u)) / 2u;
    j.groups = (Y->dims.c + 31u) / 32u;
    if (o->kind == Q16_SLICE) {
        const Q16Tensor *X = &T[o->x];
        /* axis 2 at any start, or axis 3 at 0 with equal channels (a copy out of a view) */
        const int w_axis = o->p[0] == 2u || (o->p[0] == 3u && !o->p[1]);
        if (!w_axis || !cat_tensor_ok(X) || X->dims.b != Y->dims.b || X->dims.h != Y->dims.h ||
            X->dims.c != Y->dims.c || (o->p[0] == 2u ? o->p[1] : 0u) + Y->dims.w > X->dims.w)
            A16_REJECT(2);
        j.axis = 2u;
        j.count = 1u;
        j.id[0] = o->x;
        j.shift = o->p[0] == 2u ? (int32_t)o->p[1] : 0;
    } else {
        const uint32_t axis = o->p[0], count = o->p[2];
        if ((axis != 2u && axis != 3u) || !count || count > CAT_MAX)
            A16_REJECT(3);
        uint32_t at = 0;
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t id = p->words[o->p[1] + i];
            const Q16Tensor *t = &T[id];
            if (!cat_tensor_ok(t) || t->dims.h != Y->dims.h || t->dims.b != Y->dims.b)
                A16_REJECT(4);
            if (axis == 2u ? t->dims.c != Y->dims.c : (t->dims.w != Y->dims.w || t->padding.w != Y->padding.w))
                A16_REJECT(5);
            j.id[i] = id;
            j.off[i] = at;
            at += axis == 2u ? t->dims.w : t->dims.c;
        }
        if (at != (axis == 2u ? Y->dims.w : Y->dims.c))
            A16_REJECT(6);
        j.axis = axis;
        j.count = count;
    }
    /* In-place views (a source sharing blocks with the output): the portable path gathers every
     * source before it writes, this form does not. */
    const uint32_t *yw = p->words + Y->block_first;
    for (uint32_t i = 0; i < j.count; i++) {
        const Q16Tensor *t = &T[j.id[i]];
        const uint32_t *tw = p->words + t->block_first;
        for (uint32_t a = 0; a < t->block_count; a++)
            for (uint32_t c = 0; c < Y->block_count; c++)
                if (tw[a] != Q16P_NONE && tw[a] == yw[c])
                    A16_REJECT(7);
    }
    run(e, cat_task, &j);
#ifdef A16_DEBUG
    if (j.axis == 3u) {
        uint32_t bad = 0;
        for (uint32_t y = 0; y < Y->dims.h; y++)
            for (uint32_t x = 0; x < Y->dims.w; x++)
                for (uint32_t c = 0; c < Y->dims.c; c++) {
                    uint32_t i = 0;
                    while (i + 1u < j.count && c >= j.off[i + 1u])
                        i++;
                    const uint32_t want = q16x_get_u16(e, j.id[i], 0, y, x, c - j.off[i]);
                    const uint32_t got = q16x_get_u16(e, o->out, 0, y, x, c);
                    if (want != got && bad++ < 6)
                        printf("cat3 y %u x %u c %u src %u: got %u want %u\n", y, x, c, i, got, want);
                }
        printf("cat3 bad %u\n", bad);
    }
#endif
    return 1;
}
#endif

int q16_a16_fast(Q16Exec *e, const Q16Op *o) {
#ifdef __HVX__
    const Q16Tensor *T = e->program->tensors;
    switch (o->kind) {
    case Q16_S2D:
        return T[o->x].dtype == Q16_U16 && s2d_fast(e, o);
    case Q16_LINCLIP_U16: case Q16_ADD_U16: case Q16_MUL_EW_U16:
        return ew_fast(e, o);
    case Q16_INPUT_U16: case Q16_INPUT_PAD_U16:
        return input_fast(e, o);
    case Q16_OUTPUT_U16:
        return output_fast(e, o);
    case Q16_CONCAT: {
        const uint32_t n = o->p[2];
        if (!n || o->p[1] >= e->program->header->words || n > e->program->header->words - o->p[1])
            return 0;
        const uint32_t id0 = e->program->words[o->p[1]];
        return id0 < e->program->header->tensors && T[id0].dtype == Q16_U16 && cat_fast(e, o);
    }
    case Q16_SLICE:
        return T[o->x].dtype == Q16_U16 && cat_fast(e, o);
    default:
        return 0;
    }
#else
    (void)e;
    (void)o;
    return 0;
#endif
}
