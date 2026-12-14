/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Q16P handlers for the a8 integer path. Contracts: a8.h. Portable C, with an HVX conv.
 * Float formulas are evaluated in the order written; contraction is disabled
 * so no fused multiply-add changes a rounding. */
#pragma STDC FP_CONTRACT OFF
#include "a8.h"
#include "../qnn16/qnn16_ext.h"
#include <math.h>
#include <string.h>

static uint64_t elems(Qnn16Shape s) { return (uint64_t)s.b * s.h * s.w * s.c; }
static uint64_t align128_64(uint64_t n) { return (n + 127u) & ~(uint64_t)127u; }
static uint32_t dim_of_axis(Qnn16Shape s, uint32_t a) { return a == 0 ? s.b : a == 1 ? s.h : a == 2 ? s.w : s.c; }
static uint64_t dense_index(Qnn16Shape s, uint32_t b, uint32_t y, uint32_t x, uint32_t c) {
    return (((uint64_t)b * s.h + y) * s.w + x) * s.c + c;
}
static float f32_of_bits(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}
static uint32_t clamp_u8(float v) {
    float f = floorf(v + 0.5f);
    return f <= 0.0f ? 0u : f >= 255.0f ? 255u : (uint32_t)f;
}

/* Reads every logical element of a U8 tensor into dense [b][h][w][c]. */
static void gather_u8(const Q16Exec *e, uint32_t id, uint8_t *dst) {
    Qnn16Shape s = e->program->tensors[id].dims;
    for (uint32_t b = 0; b < s.b; b++)
        for (uint32_t y = 0; y < s.h; y++)
            for (uint32_t x = 0; x < s.w; x++)
                if (e->program->tensors[id].padding.c % 32u) {
                    for (uint32_t c = 0; c < s.c; c++)
                        dst[dense_index(s, b, y, x, c)] = (uint8_t)q16x_get_u8(e, id, b, y, x, c);
                } else {
                    /* One block lookup per 32 channels: a U8 pixel's channels are contiguous. */
                    uint8_t *row = dst + dense_index(s, b, y, x, 0);
                    for (uint32_t c0 = 0; c0 < s.c; c0 += 32u) {
                        const uint8_t *at = q16x_ptr(e, id, b, y, x, c0);
                        uint32_t n = s.c - c0 < 32u ? s.c - c0 : 32u;
                        if (at)
                            memcpy(row + c0, at, n);
                        else
                            memset(row + c0, 0, n);
                    }
                }
}

/* Writes a dense [b][h][w][c] buffer into every logical element of a U8 tensor. */
static void put_u8(const Q16Exec *e, uint32_t id, const uint8_t *src) {
    Qnn16Shape s = e->program->tensors[id].dims;
    for (uint32_t b = 0; b < s.b; b++)
        for (uint32_t y = 0; y < s.h; y++)
            for (uint32_t x = 0; x < s.w; x++)
                for (uint32_t c = 0; c < s.c; c++)
                    q16x_put_u8(e, id, b, y, x, c, src[dense_index(s, b, y, x, c)]);
}

/* Weights: raw int8 tiles -> dense int8 [co][tap][ci] (see a16.h byte layout). */
static void unpack_weights(const uint8_t *raw, int8_t *dst, uint32_t k, uint32_t s, uint32_t ci, uint32_t nb,
                           uint32_t n_out, uint32_t taps) {
    static const uint32_t kMap[9] = {1, 4, 0, 7, 8, 6, 3, 5, 2};
    uint32_t kg = ci / 32u;
    for (uint32_t co = 0; co < n_out; co++) {
        uint32_t n = co / 32u, j = co % 32u;
        for (uint32_t t = 0; t < taps; t++) {
            uint32_t sub = k == 1 ? 0 : s == 1 ? (t / 3u) * 3u + 2u - t % 3u : kMap[t];
            int8_t *row = dst + ((size_t)co * taps + t) * ci;
            for (uint32_t c = 0; c < ci; c++) {
                uint32_t kb = c / 32u, g = (c % 32u) / 4u, r = c % 4u;
                uint32_t tile = k == 1 ? kb * nb + n : (n * kg + kb) * 9u + sub;
                row[c] = (int8_t)raw[(size_t)tile * 1024u + g * 128u + j * 4u + r];
            }
        }
    }
}

typedef struct {
    Q16Exec *e;
    uint32_t out, zo, fi_id, width, channels, ci, kg, taps, cstride, oh, ow, dw;
    const uint8_t *dense;
    const int8_t *weights;
    uint32_t dy[9], dx[9], cb[9];
    /* HVX path: QNN's raw weight tiles read in place (a16.h byte map). */
    const uint8_t *raw;
    uint32_t kernel, nb, tile_t[9];
} ConvU8Job;

static inline void conv_u8_store(const ConvU8Job *j, const int32_t *fi, uint32_t oy, uint32_t ox, uint32_t co,
                                 int64_t acc) {
    uint32_t n = co / 32u, jn = co % 32u;
    const int32_t *f = fi + (size_t)n * 64u;
    uint32_t w = (uint32_t)f[jn];
    int ex = (int)((w >> 10) & 31u);
    /* a8.h: V75 midpoint conversion with a 12-bit mantissa (bit 31 is its half-LSB). */
    int64_t m2 = 2 * (1024 + (int64_t)(w & 1023u)) + (int64_t)(w >> 31);
    int64_t t = acc + f[32 + jn];
    int64_t q = ex <= 20 ? t >> (20 - ex) : t * ((int64_t)1 << (ex - 20));
    int64_t v = ((((2 * q + 1) * m2) + ((int64_t)1 << 15)) >> 16) + (int64_t)j->zo;
    q16x_put_u8(j->e, j->out, 0, oy, ox, co, v < 0 ? 0u : v > 255 ? 255u : (uint32_t)v);
}

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef union {
    HVX_Vector v;
    int32_t lane[32];
} A8Lanes;

/* One output pixel and 32 output channels per step: vrmpy multiplies four
 * consecutive input-channel bytes (splatted) by a 128-byte tile row
 * (4 input channels x 32 output lanes) and accumulates per lane in int32
 * (<= 255 * 128 per term), identical to the scalar path. */
static void conv_u8_task_hvx(void *ctx, uint32_t part, uint32_t parts) {
    const ConvU8Job *j = ctx;
    const int32_t *fi = (const int32_t *)q16x_at(j->e, j->fi_id);
    for (uint32_t oy = part; oy < j->oh; oy += parts)
        for (uint32_t ox = 0; ox < j->ow; ox++)
            for (uint32_t n = 0; n * 32u < j->channels; n++) {
                HVX_Vector acc = Q6_V_vzero();
                for (uint32_t t = 0; t < j->taps; t++) {
                    const uint8_t *px = j->dense + ((size_t)(oy + j->dy[t]) * j->width + (ox + j->dx[t])) * j->dw + j->cb[t];
                    for (uint32_t kb = 0; kb < j->kg; kb++) {
                        const uint8_t *a = px + (size_t)kb * j->cstride;
                        uint32_t tile = j->kernel == 1u ? kb * j->nb + n : (n * j->kg + kb) * 9u + j->tile_t[t];
                        const uint8_t *w = j->raw + (size_t)tile * 1024u;
                        for (uint32_t g = 0; g < 8u; g++) {
                            uint32_t word;
                            memcpy(&word, a + g * 4u, 4);
                            acc = Q6_Vw_vrmpyacc_VwVubVb(acc, Q6_V_vsplat_R(word), *(const HVX_UVector *)(w + g * 128u));
                        }
                    }
                }
                A8Lanes L;
                L.v = acc;
                for (uint32_t c = 0; c < 32u && n * 32u + c < j->channels; c++)
                    conv_u8_store(j, fi, oy, ox, n * 32u + c, L.lane[c]);
            }
}
#endif

static void conv_u8_task(void *ctx, uint32_t part, uint32_t parts) {
    const ConvU8Job *j = ctx;
    const int32_t *fi = (const int32_t *)q16x_at(j->e, j->fi_id);
    for (uint32_t oy = part; oy < j->oh; oy += parts)
        for (uint32_t ox = 0; ox < j->ow; ox++) {
            const uint8_t *px[9];
            for (uint32_t t = 0; t < j->taps; t++)
                px[t] = j->dense + ((size_t)(oy + j->dy[t]) * j->width + (ox + j->dx[t])) * j->dw;
            for (uint32_t co = 0; co < j->channels; co++) {
                int64_t acc = 0;
                const int8_t *wr = j->weights + (size_t)co * j->taps * j->ci;
                for (uint32_t t = 0; t < j->taps; t++) {
                    const uint8_t *a = px[t] + j->cb[t];
                    const int8_t *w = wr + (size_t)t * j->ci;
                    int32_t sum = 0;
                    for (uint32_t kb = 0; kb < j->kg; kb++) {
                        const uint8_t *ap = a + (size_t)kb * j->cstride;
                        const int8_t *wp = w + kb * 32u;
                        for (uint32_t c = 0; c < 32u; c++)
                            sum += (int32_t)ap[c] * (int32_t)wp[c];
                    }
                    acc += sum;
                }
                conv_u8_store(j, fi, oy, ox, co, acc);
            }
        }
}

static uint32_t conv_u8(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    const Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
    uint32_t k = o->p[0], s = o->p[1], ci = o->p[2], nb = o->p[3] / 32u, n_out = Y.c;
    uint32_t taps = k == 1 ? 1u : 9u;
    uint8_t *dense = cursor;
    int8_t *wt = (int8_t *)(cursor + align128_64(elems(X)));
    gather_u8(e, o->x, dense);
    int hvx = 0;
#ifdef __HVX__
    hvx = !(e->flags & Q16_EXEC_NO_TILE);
#endif
    if (!hvx) /* the HVX path reads the raw tiles in place */
        unpack_weights((const uint8_t *)q16x_at(e, o->y), wt, k, s, ci, nb, n_out, taps);

    ConvU8Job job;
    q16_a8_zero(&job, sizeof job);
    job.e = e;
    job.out = o->out;
    job.zo = o->p[4];
    job.fi_id = o->z;
    job.width = X.w;
    job.dw = X.c;
    job.channels = n_out;
    job.ci = ci;
    job.kg = ci / 32u;
    job.taps = taps;
    job.cstride = s == 2 ? 128u : 32u;
    job.oh = Y.h;
    job.ow = Y.w;
    job.dense = dense;
    job.weights = wt;
    for (uint32_t t = 0; t < taps; t++) {
        if (k == 1) {
            job.dy[t] = 0;
            job.dx[t] = 0;
            job.cb[t] = 0;
        } else {
            uint32_t ky = t / 3u, kx = t % 3u;
            if (s == 1) {
                job.dy[t] = ky;
                job.dx[t] = kx;
                job.cb[t] = 0;
            } else {
                job.dy[t] = ky == 2u;
                job.dx[t] = kx > 0u;
                job.cb[t] = ((ky % 2u) * 2u + (kx == 1u)) * 32u;
            }
        }
    }
    static const uint32_t s2_tile[9] = {1, 4, 0, 7, 8, 6, 3, 5, 2};
    job.raw = (const uint8_t *)q16x_at(e, o->y);
    job.kernel = k;
    job.nb = nb;
    for (uint32_t t = 0; t < taps; t++)
        job.tile_t[t] = k == 1 ? 0u : s == 2 ? s2_tile[t] : (t / 3u) * 3u + 2u - t % 3u;
    void (*task)(void *, uint32_t, uint32_t) = conv_u8_task;
#ifdef __HVX__
    if (hvx)
        task = conv_u8_task_hvx;
#endif
    if (e->parallel)
        e->parallel(task, &job);
    else
        task(&job, 0, 1);
    return Q16_OK;
}

uint32_t q16_a8_exec(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    /* Fast forms (a8_conv_hmx.c, a8_move.c, a8_arith.c): bit-identical to the
     * portable handlers below, which Q16_EXEC_NO_TILE selects (fuzz reference). */
    if (!(e->flags & Q16_EXEC_NO_TILE)) {
        if (o->kind == Q16_CONV_U8 && q16_a8_conv_hmx(e, o, cursor))
            return Q16_OK;
        if (q16_a8_move_fast(e, o, cursor) || q16_a8_arith_fast(e, o, cursor))
            return Q16_OK;
    }
    switch (o->kind) {
    case Q16_INPUT_U8: {
        const Q16Io *io = &p->io[o->p[0]];
        const Qnn16Shape tile = p->tensors[o->out].dims;
        const float *base = (const float *)(e->exchange + io->offset);
        const float scale = f32_of_bits(o->p[4]);
        const double zp = (double)o->p[5];
        for (uint32_t b = 0; b < tile.b; b++)
            for (uint32_t y = 0; y < tile.h; y++)
                for (uint32_t x = 0; x < tile.w; x++)
                    for (uint32_t c = 0; c < tile.c; c++) {
                        int64_t sy = (int64_t)y + (int32_t)o->p[1];
                        int64_t sx = (int64_t)x + (int32_t)o->p[2];
                        uint32_t v = o->p[5];
                        if (sy >= 0 && sy < (int64_t)io->dims.h && sx >= 0 && sx < (int64_t)io->dims.w) {
                            size_t at = (((size_t)(b + o->p[3]) * io->dims.h + (size_t)sy) * io->dims.w +
                                         (size_t)sx) * io->dims.c + c;
                            double t = (double)base[at] / (double)scale + zp + 0.5;
                            if (!isnan(t)) {
                                double f = floor(t);
                                v = f <= 0.0 ? 0u : f >= 255.0 ? 255u : (uint32_t)f;
                            }
                        }
                        q16x_put_u8(e, o->out, b, y, x, c, v);
                    }
        return Q16_OK;
    }
    case Q16_OUTPUT_U8: {
        const Q16Io *io = &p->io[p->header->inputs + o->p[0]];
        const Qnn16Shape tile = p->tensors[o->x].dims;
        float *dst = (float *)(e->exchange + io->offset);
        const float scale = f32_of_bits(o->p[4]);
        for (uint32_t b = 0; b < tile.b; b++)
            for (uint32_t y = 0; y < tile.h; y++)
                for (uint32_t x = 0; x < tile.w; x++)
                    for (uint32_t c = 0; c < tile.c; c++) {
                        uint32_t code = q16x_get_u8(e, o->x, b, y, x, c);
                        size_t at = (((size_t)(b + o->p[3]) * io->dims.h + (y + o->p[1])) * io->dims.w +
                                     (x + o->p[2])) * io->dims.c + c;
                        dst[at] = ((int32_t)code - (int32_t)o->p[5]) * scale;
                    }
        return Q16_OK;
    }
    case Q16_FORMAT_U8: {
        gather_u8(e, o->x, cursor);
        put_u8(e, o->out, cursor);
        return Q16_OK;
    }
    case Q16_CONCAT_U8: {
        uint32_t axis = o->p[0], first = o->p[1], count = o->p[2];
        uint8_t *part = cursor;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            gather_u8(e, id, part);
            part += align128_64(elems(p->tensors[id].dims));
        }
        uint32_t offset = 0;
        part = cursor;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            Qnn16Shape s = p->tensors[id].dims;
            for (uint32_t b = 0; b < s.b; b++)
                for (uint32_t y = 0; y < s.h; y++)
                    for (uint32_t x = 0; x < s.w; x++)
                        for (uint32_t c = 0; c < s.c; c++) {
                            uint32_t d[4] = {b, y, x, c};
                            d[axis] += offset;
                            q16x_put_u8(e, o->out, d[0], d[1], d[2], d[3], part[dense_index(s, b, y, x, c)]);
                        }
            offset += dim_of_axis(s, axis);
            part += align128_64(elems(s));
        }
        return Q16_OK;
    }
    case Q16_SLICE_U8: {
        uint32_t axis = o->p[0], start = o->p[1];
        Qnn16Shape s = p->tensors[o->out].dims, src = p->tensors[o->x].dims;
        gather_u8(e, o->x, cursor);
        for (uint32_t b = 0; b < s.b; b++)
            for (uint32_t y = 0; y < s.h; y++)
                for (uint32_t x = 0; x < s.w; x++)
                    for (uint32_t c = 0; c < s.c; c++) {
                        uint32_t d[4] = {b, y, x, c};
                        d[axis] += start;
                        q16x_put_u8(e, o->out, b, y, x, c,
                                    cursor[dense_index(src, d[0], d[1], d[2], d[3])]);
                    }
        return Q16_OK;
    }
    case Q16_S2D_U8: {
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        uint8_t pad = (uint8_t)o->p[0];
        gather_u8(e, o->x, cursor);
        for (uint32_t b = 0; b < Y.b; b++)
            for (uint32_t oy = 0; oy < Y.h; oy++)
                for (uint32_t ox = 0; ox < Y.w; ox++)
                    for (uint32_t oc = 0; oc < Y.c; oc++) {
                        uint32_t g = oc / 128u, q = (oc % 128u) / 32u, j = oc % 32u;
                        uint32_t ch = g * 32u + j;
                        int64_t iy = 2 * (int64_t)oy + (q >> 1);
                        int64_t ix = 2 * (int64_t)ox - (q & 1u);
                        uint8_t v = pad;
                        if (ch < X.c && iy < X.h && ix >= 0 && ix < X.w)
                            v = cursor[dense_index(X, b, (uint32_t)iy, (uint32_t)ix, ch)];
                        q16x_put_u8(e, o->out, b, oy, ox, oc, v);
                    }
        return Q16_OK;
    }
    case Q16_RESIZE_NEAREST_U8: {
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        gather_u8(e, o->x, cursor);
        for (uint32_t b = 0; b < Y.b; b++)
            for (uint32_t y = 0; y < Y.h; y++)
                for (uint32_t x = 0; x < Y.w; x++)
                    for (uint32_t c = 0; c < Y.c; c++)
                        q16x_put_u8(e, o->out, b, y, x, c,
                                    cursor[dense_index(X, b, o->p[0] + y / 2u, o->p[1] + x / 2u, c)]);
        return Q16_OK;
    }
    case Q16_ZAP_U8: {
        for (uint32_t i = 0; i < o->p[1]; i++) {
            uint8_t *blk = e->vtcm + p->words[o->p[0] + i];
            for (uint32_t row = 0; row < 8u; row++)
                for (uint32_t col = o->p[2]; col < 8u; col++)
                    memset(blk + (row * 8u + col) * 32u, (int)o->p[3], 32u);
        }
        return Q16_OK;
    }
    case Q16_CONV_U8:
        return conv_u8(e, o, cursor);
    case Q16_LINCLIP_U8: {
        Qnn16Shape s = p->tensors[o->x].dims;
        const float sx = f32_of_bits(o->p[0]), so = f32_of_bits(o->p[1]);
        const int32_t zx = (int32_t)o->p[2], zo = (int32_t)o->p[3];
        gather_u8(e, o->x, cursor);
        for (uint32_t b = 0; b < s.b; b++)
            for (uint32_t y = 0; y < s.h; y++)
                for (uint32_t x = 0; x < s.w; x++)
                    for (uint32_t c = 0; c < s.c; c++) {
                        int32_t v0 = (int32_t)cursor[dense_index(s, b, y, x, c)] - zx;
                        float v = ((float)v0 * sx) / so + (float)zo;
                        q16x_put_u8(e, o->out, b, y, x, c, clamp_u8(v));
                    }
        return Q16_OK;
    }
    case Q16_ADD_U8: case Q16_MUL_U8: {
        Qnn16Shape s = p->tensors[o->x].dims;
        const float sx = f32_of_bits(o->p[0]), sy = f32_of_bits(o->p[1]), so = f32_of_bits(o->p[2]);
        const int32_t zx = (int32_t)o->p[3], zy = (int32_t)o->p[4], zo = (int32_t)o->p[5];
        uint8_t *yb = cursor + align128_64(elems(s));
        gather_u8(e, o->x, cursor);
        gather_u8(e, o->y, yb);
        for (uint32_t b = 0; b < s.b; b++)
            for (uint32_t y = 0; y < s.h; y++)
                for (uint32_t x = 0; x < s.w; x++)
                    for (uint32_t c = 0; c < s.c; c++) {
                        uint64_t at = dense_index(s, b, y, x, c);
                        float a = (float)((int32_t)cursor[at] - zx) * sx;
                        float bb = (float)((int32_t)yb[at] - zy) * sy;
                        float v;
                        if (o->kind == Q16_ADD_U8)
                            v = (a + bb) / so + (float)zo;
                        else
                            v = (a * bb) / so + (float)zo;
                        q16x_put_u8(e, o->out, b, y, x, c, clamp_u8(v));
                    }
        return Q16_OK;
    }
    default:
        return Q16_OPERATOR;
    }
}
