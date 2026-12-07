/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Shared element addressing for the integer handler folders (qnn_a16, qnn_a8).
 *
 * Mirrors qnn16_hvx.c: a tensor is either direct (flat NHWC over its full
 * extent, padding locating dims inside it) or a Crouton block table in
 * [b][h/8][w/BW][c/32] order, BW = 4 for 2-byte types and 8 for U8.
 *   2-byte block: [8 rows][2 column pairs][32 channels][2 columns]
 *   U8 block:     [8 rows][8 columns][32 channels]
 * Coordinates passed here are logical (inside dims); padding is added here.
 * A NULL result means the block is absent (Q16P_NONE); readers treat it as 0
 * and writers skip it, as the core gather/scatter do. */
#ifndef HEXECUTOR_QNN16_EXT_H
#define HEXECUTOR_QNN16_EXT_H
#include <stdint.h>
#include "program.h"

static inline uint8_t *q16x_base(const Q16Exec *e, uint32_t id) {
    const Q16Tensor *t = &e->program->tensors[id];
    uint32_t off = t->direct == 1u ? q16_tensor_vtcm_offset(e, id) : t->offset;
    return (t->direct == 2u ? e->scratch : e->vtcm) + off;
}
static inline void *q16x_at(const Q16Exec *e, uint32_t id) {
    return q16x_base(e, id);
}
/* Element size in bytes of a Q16P dtype. */
static inline uint32_t q16x_esize(uint32_t dtype) {
    return dtype == Q16_F32 ? 4u : dtype == Q16_RAW || dtype == Q16_U8 ? 1u : 2u;
}
static inline uint8_t *q16x_ptr(const Q16Exec *e, uint32_t id, uint32_t b, uint32_t y, uint32_t x, uint32_t c) {
    const Q16Tensor *t = &e->program->tensors[id];
    const Qnn16Shape f = t->full;
    uint32_t fb = b + t->padding.b, fy = y + t->padding.h, fx = x + t->padding.w, fc = c + t->padding.c;
    uint32_t es = q16x_esize(t->dtype);
    if (t->direct)
        return q16x_base(e, id) + (uint64_t)es * ((((uint64_t)fb * f.h + fy) * f.w + fx) * f.c + fc);
    uint32_t bw = t->dtype == Q16_U8 ? 8u : 4u;
    uint32_t nh = (f.h + 7u) / 8u, nw = (f.w + bw - 1u) / bw, nc = (f.c + 31u) / 32u;
    uint32_t off = e->program->words[t->block_first + ((fb * nh + fy / 8u) * nw + fx / bw) * nc + fc / 32u];
    if (off == Q16P_NONE)
        return 0;
    uint32_t in = t->dtype == Q16_U8
        ? ((fy & 7u) * 8u + (fx & 7u)) * 32u + (fc & 31u)
        : ((((fy & 7u) * 2u + ((fx & 3u) >> 1)) * 32u + (fc & 31u)) * 2u + (fx & 1u)) * 2u;
    return e->vtcm + off + in;
}
static inline uint32_t q16x_get_u16(const Q16Exec *e, uint32_t id, uint32_t b, uint32_t y, uint32_t x, uint32_t c) {
    const uint8_t *p = q16x_ptr(e, id, b, y, x, c);
    return p ? *(const uint16_t *)p : 0u;
}
static inline void q16x_put_u16(const Q16Exec *e, uint32_t id, uint32_t b, uint32_t y, uint32_t x, uint32_t c, uint32_t v) {
    uint8_t *p = q16x_ptr(e, id, b, y, x, c);
    if (p)
        *(uint16_t *)p = (uint16_t)v;
}
static inline uint32_t q16x_get_u8(const Q16Exec *e, uint32_t id, uint32_t b, uint32_t y, uint32_t x, uint32_t c) {
    const uint8_t *p = q16x_ptr(e, id, b, y, x, c);
    return p ? *p : 0u;
}
static inline void q16x_put_u8(const Q16Exec *e, uint32_t id, uint32_t b, uint32_t y, uint32_t x, uint32_t c, uint32_t v) {
    uint8_t *p = q16x_ptr(e, id, b, y, x, c);
    if (p)
        *p = (uint8_t)v;
}
static inline uint32_t q16x_clamp(int64_t v, uint32_t hi) {
    return v < 0 ? 0u : v > (int64_t)hi ? hi : (uint32_t)v;
}
#endif
