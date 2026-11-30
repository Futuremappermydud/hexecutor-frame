/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Q16P handlers for the a16 integer path. Contracts: a16.h. Portable C: plain
 * int64 loops over a dense gathered input and dense unpacked weights. */
#include <math.h>
#include <string.h>
#include "a16.h"
#include "../qnn16/qnn16_ext.h"

typedef struct {
    const Q16Exec *e;
    const Q16Op *o;
    const uint16_t *x; /* [OH-source H][W][CX] gathered input */
    const int8_t *w;   /* [N][taps][Ci] unpacked weights */
    const int64_t *dec; /* per output channel: multiplier, bias, exponent */
    uint32_t h, wd, cx, ci, n, taps, oh, ow, kstride, phase_stride;
    uint32_t tdy[9], tdx[9], tph[9];
    int s2;
    /* HVX path: QNN's raw weight tiles, read in place (a16.h byte map). */
    const uint8_t *raw;
    uint32_t kernel, nb, tile_t[9];
} ConvJob;

static uint64_t a16_align_bytes(uint64_t n) { return (n + 127u) & ~(uint64_t)127u; }

static uint32_t rd32(const void *base, uint32_t i) {
    uint32_t v;
    memcpy(&v, (const uint8_t *)base + 4u * i, 4u);
    return v;
}

static inline void conv_store(const ConvJob *j, uint32_t oy, uint32_t ox, uint32_t co, int64_t acc) {
    const int64_t m = j->dec[3 * co], bias = j->dec[3 * co + 1], e = j->dec[3 * co + 2];
    int64_t v = ((((acc >> 8) + bias) * m + ((int64_t)1 << (35 - e))) >> (36 - e)) +
                (int64_t)(uint32_t)j->o->p[4];
    q16x_put_u16(j->e, j->o->out, 0, oy, ox, co, q16x_clamp(v, UINT16_MAX));
}

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef union {
    HVX_Vector v;
    int32_t lane[32];
} A16Lanes;

/* One output pixel and 32 output channels per step. Each u16 activation is
 * split into its low and high byte; vrmpy multiplies four splatted unsigned
 * activation bytes by a 128-byte tile row (4 input channels x 32 output
 * lanes, signed) and accumulates per lane. The two byte-plane sums stay
 * within int32 (<= 255 * 128 per term, at most 9 * 4096 terms) and combine in
 * int64: acc = lo + 256 * hi, identical to the scalar path. */
static void conv_task_hvx(void *ctx, uint32_t part, uint32_t parts) {
    const ConvJob *j = ctx;
    const uint32_t groups = j->ci / 32u;
    for (uint32_t oy = part; oy < j->oh; oy += parts)
        for (uint32_t ox = 0; ox < j->ow; ox++)
            for (uint32_t n = 0; n * 32u < j->n; n++) {
                HVX_Vector lo = Q6_V_vzero(), hi = Q6_V_vzero();
                for (uint32_t t = 0; t < j->taps; t++) {
                    const uint16_t *xp = j->x +
                        ((size_t)(oy + j->tdy[t]) * j->wd + (ox + j->tdx[t])) * j->cx +
                        (j->s2 ? (size_t)j->tph[t] * 32u : 0u);
                    for (uint32_t k = 0; k < groups; k++) {
                        const uint16_t *a = xp + (size_t)k * j->kstride;
                        const uint32_t tile = j->kernel == 1u ? k * j->nb + n : (n * groups + k) * 9u + j->tile_t[t];
                        const uint8_t *w = j->raw + (size_t)tile * 1024u;
                        for (uint32_t g = 0; g < 8u; g++, a += 4) {
                            uint32_t wl = (a[0] & 255u) | (a[1] & 255u) << 8 | (a[2] & 255u) << 16 | (uint32_t)(a[3] & 255u) << 24;
                            uint32_t wh = (uint32_t)(a[0] >> 8) | (uint32_t)(a[1] >> 8) << 8 | (uint32_t)(a[2] >> 8) << 16 |
                                          (uint32_t)(a[3] >> 8) << 24;
                            HVX_Vector wv = *(const HVX_UVector *)(w + g * 128u);
                            lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(wl), wv);
                            hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(wh), wv);
                        }
                    }
                }
                A16Lanes L, H;
                L.v = lo;
                H.v = hi;
                for (uint32_t c = 0; c < 32u && n * 32u + c < j->n; c++)
                    conv_store(j, oy, ox, n * 32u + c, (int64_t)L.lane[c] + (int64_t)H.lane[c] * 256);
            }
}
#endif

static void conv_task(void *ctx, uint32_t part, uint32_t parts) {
    const ConvJob *j = ctx;
    const uint32_t groups = j->ci / 32u;
    for (uint32_t oy = part; oy < j->oh; oy += parts)
        for (uint32_t ox = 0; ox < j->ow; ox++)
            for (uint32_t co = 0; co < j->n; co++) {
                int64_t acc = 0;
                for (uint32_t t = 0; t < j->taps; t++) {
                    const uint16_t *xp = j->x +
                        ((size_t)(oy + j->tdy[t]) * j->wd + (ox + j->tdx[t])) * j->cx +
                        (j->s2 ? (size_t)j->tph[t] * 32u : 0u);
                    const int8_t *wp = j->w + ((size_t)co * j->taps + t) * j->ci;
                    for (uint32_t g = 0; g < groups; g++) {
                        const uint16_t *xk = xp + (size_t)g * j->kstride;
                        const int8_t *wk = wp + g * 32u;
                        for (uint32_t i = 0; i < 32u; i++)
                            acc += (int64_t)xk[i] * wk[i];
                    }
                }
                conv_store(j, oy, ox, co, acc);
            }
}

static uint32_t conv_u16(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    const uint32_t kernel = o->p[0], stride = o->p[1], ci = o->p[2], co = o->p[3];
    const int s2 = stride == 2u;
    ConvJob job;
    memset(&job, 0, sizeof job);
    job.e = e;
    job.o = o;
    job.h = x->dims.h;
    job.wd = x->dims.w;
    job.cx = s2 ? 4u * ci : ci;
    job.ci = ci;
    job.n = out->dims.c;
    job.taps = kernel == 1u ? 1u : 9u;
    job.oh = out->dims.h;
    job.ow = out->dims.w;
    job.s2 = s2;
    job.kstride = s2 ? 128u : 32u;
    for (uint32_t t = 0; t < job.taps; t++) {
        if (kernel == 1u) {
            job.tdy[t] = job.tdx[t] = job.tph[t] = 0;
            continue;
        }
        uint32_t ky = t / 3u, kx = t % 3u;
        if (s2) {
            job.tdy[t] = ky == 2u;
            job.tdx[t] = kx > 0u;
            job.tph[t] = (ky % 2u) * 2u + (kx == 1u);
        } else {
            job.tdy[t] = ky;
            job.tdx[t] = kx;
            job.tph[t] = 0;
        }
    }
    static const uint32_t s2_tile[9] = {1, 4, 0, 7, 8, 6, 3, 5, 2};
    job.raw = (const uint8_t *)q16x_at(e, o->y);
    job.kernel = kernel;
    job.nb = co / 32u;
    for (uint32_t t = 0; t < job.taps; t++)
        job.tile_t[t] = kernel == 1u ? 0u : (s2 ? s2_tile[t] : (t / 3u) * 3u + 2u - t % 3u);

    uint16_t *xbuf = (uint16_t *)cursor;
    const uint64_t xbytes = a16_align_bytes((uint64_t)job.h * job.wd * job.cx * 2u);
    int8_t *wbuf = (int8_t *)(cursor + xbytes);
    const uint64_t wbytes = a16_align_bytes((uint64_t)job.n * job.taps * ci);
    int64_t *dec = (int64_t *)(cursor + xbytes + wbytes);

    /* Gather the input (zero beyond the logical channels) into dense [H][W][CX]. */
    memset(xbuf, 0, (size_t)job.h * job.wd * job.cx * 2u);
    for (uint32_t y = 0; y < job.h; y++)
        for (uint32_t xx = 0; xx < job.wd; xx++) {
            uint16_t *row = xbuf + ((size_t)y * job.wd + xx) * job.cx;
            if (x->padding.c % 32u) {
                for (uint32_t c = 0; c < x->dims.c; c++)
                    row[c] = (uint16_t)q16x_get_u16(e, o->x, 0, y, xx, c);
                continue;
            }
            /* One block lookup per 32 channels: in a 2-byte Crouton block a pixel's
             * channels are 2 halfwords apart (1 in direct storage). */
            const uint32_t step = x->direct ? 1u : 2u;
            for (uint32_t c0 = 0; c0 < x->dims.c; c0 += 32u) {
                const uint8_t *at = q16x_ptr(e, o->x, 0, y, xx, c0);
                const uint32_t end = x->dims.c - c0 < 32u ? x->dims.c - c0 : 32u;
                for (uint32_t c = 0; c < end; c++)
                    row[c0 + c] = at ? ((const uint16_t *)at)[c * step] : 0u;
            }
        }
    job.x = xbuf;

    /* Unpack the weight tiles into [co][tap][ci] int8 (see a16.h for the byte map);
     * the HVX path reads the tiles in place instead. */
    const uint8_t *wb = (const uint8_t *)q16x_at(e, o->y);
    const uint32_t kg_count = ci / 32u, nb = co / 32u;
    int unpack = 1;
#ifdef __HVX__
    unpack = (e->flags & Q16_EXEC_NO_TILE) != 0;
#endif
    for (uint32_t c = 0; unpack && c < job.n; c++) {
        const uint32_t n = c / 32u, j = c % 32u;
        for (uint32_t t = 0; t < job.taps; t++) {
            uint32_t T = kernel == 1u ? 0u : (s2 ? s2_tile[t] : (t / 3u) * 3u + 2u - t % 3u);
            int8_t *dst = wbuf + ((size_t)c * job.taps + t) * ci;
            for (uint32_t k = 0; k < kg_count; k++) {
                uint32_t tile = kernel == 1u ? k * nb + n : (n * kg_count + k) * 9u + T;
                for (uint32_t r = 0; r < 32u; r++) {
                    uint32_t g = r / 4u, q = r % 4u;
                    dst[k * 32u + r] = (int8_t)wb[tile * 1024u + g * 128u + j * 4u + q];
                }
            }
        }
    }
    job.w = wbuf;

    /* Decode the per-channel Fi tables: multiplier, bias, exponent (a16.h). */
    const uint8_t *fb = (const uint8_t *)q16x_at(e, o->z);
    for (uint32_t c = 0; c < job.n; c++) {
        const uint32_t n = c / 32u, j = c % 32u;
        const uint32_t base = n * 128u;
        const uint32_t lane = (j & 1u) * 64u + (j & ~1u);
        const uint32_t w0 = rd32(fb, base + lane), w1 = rd32(fb, base + lane + 1u);
        const int64_t exponent = (w0 >> 10) & 31u;
        const int64_t mant = (int64_t)(((1024u + (w1 & 1023u)) << 10) | (w0 & 1023u));
        const int64_t bias = (int32_t)rd32(fb, base + (j & 1u) * 64u + 32u + (j & ~1u));
        dec[3 * c] = mant;
        dec[3 * c + 1] = bias;
        dec[3 * c + 2] = exponent;
    }
    job.dec = dec;

    void (*task)(void *, uint32_t, uint32_t) = conv_task;
#ifdef __HVX__
    if (!(e->flags & Q16_EXEC_NO_TILE))
        task = conv_task_hvx;
#endif
    if (e->parallel)
        e->parallel(task, &job);
    else
        task(&job, 0, 1);
    return Q16_OK;
}

static uint32_t mul_ew_u16(Q16Exec *e, const Q16Op *o) {
    const Q16Tensor *x = &e->program->tensors[o->x];
    const uint32_t lo = o->p[0] & 65535u, hi = o->p[0] >> 16;
    for (uint32_t b = 0; b < x->dims.b; b++)
        for (uint32_t y = 0; y < x->dims.h; y++)
            for (uint32_t xx = 0; xx < x->dims.w; xx++)
                for (uint32_t c = 0; c < x->dims.c; c++) {
                    const uint32_t u = q16x_get_u16(e, o->x, b, y, xx, c);
                    const uint32_t v = q16x_get_u16(e, o->y, b, y, xx, c);
                    const int32_t centered = (int32_t)(u * v + o->p[3] - (v * o->p[1] + u * o->p[2]));
                    const int64_t mixed = ((int64_t)centered * lo) >> 16;
                    int64_t q = ((mixed + (int64_t)centered * hi) >> 15) + (int32_t)o->p[4];
                    q = (q + 4) >> 3;
                    q16x_put_u16(e, o->out, b, y, xx, c, q16x_clamp(q, UINT16_MAX));
                }
    return Q16_OK;
}

static uint32_t input_pad_u16(Q16Exec *e, const Q16Op *o) {
    const Q16Program *p = e->program;
    const Q16Io *io = &p->io[o->p[0]];
    const Q16Tensor *out = &p->tensors[o->out];
    const float *src = (const float *)(e->exchange + io->offset);
    float scale;
    memcpy(&scale, &o->p[4], sizeof scale);
    const uint32_t zp = o->p[5];
    for (uint32_t b = 0; b < out->dims.b; b++)
        for (uint32_t y = 0; y < out->dims.h; y++) {
            const int64_t sy = (int64_t)(int32_t)o->p[1] + y;
            for (uint32_t xx = 0; xx < out->dims.w; xx++) {
                const int64_t sx = (int64_t)(int32_t)o->p[2] + xx;
                uint8_t *dst = q16x_ptr(e, o->out, b, y, xx, 0);
                if (!dst)
                    return Q16_OPERATOR;
                uint16_t *d = (uint16_t *)dst;
                if (sy < 0 || sy >= io->dims.h || sx < 0 || sx >= io->dims.w) {
                    for (uint32_t c = 0; c < out->dims.c; c++)
                        d[c] = (uint16_t)zp;
                    continue;
                }
                const size_t at = ((((size_t)(o->p[3] + b) * io->dims.h + (size_t)sy) * io->dims.w +
                                    (size_t)sx) * io->dims.c);
                const float *s = src + at;
                for (uint32_t c = 0; c < out->dims.c; c++) {
                    /* Same quantization as Q16_INPUT_U16 (exec.c). */
                    double scaled = (double)s[c] / scale + zp;
                    if (isnan(scaled))
                        scaled = zp;
                    d[c] = scaled <= 0 ? 0 : scaled >= UINT16_MAX ? UINT16_MAX : (uint16_t)(scaled + 0.5);
                }
            }
        }
    return Q16_OK;
}

uint32_t q16_a16_exec(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    /* The HMX form first: q16_program_open validated every op when the program was opened (the
     * engine does so at load), so it skips the per-run recheck of every block and staging word. */
    if (!(e->flags & Q16_EXEC_NO_TILE) && o->kind == Q16_CONV_U16 && cursor && q16_a16_conv_hmx(e, o, cursor))
        return Q16_OK;
    if (!q16_a16_op_ok(e->program, o))
        return Q16_OPERATOR;
    switch (o->kind) {
    case Q16_CONV_U16:
        if (!cursor || !q16_a16_scratch(e->program, o))
            return Q16_OPERATOR;
        return conv_u16(e, o, cursor);
    case Q16_MUL_EW_U16:
        return mul_ew_u16(e, o);
    case Q16_INPUT_PAD_U16:
        return input_pad_u16(e, o);
    default:
        return Q16_OPERATOR;
    }
}
