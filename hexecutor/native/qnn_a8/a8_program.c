/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* W8A8 Q16P structural validation (host preflight and DSP). Contracts: a8.h. */
#include "a8.h"
#include "../qnn16/qnn16_ext.h"

static uint64_t elems(Qnn16Shape s) { return (uint64_t)s.b * s.h * s.w * s.c; }
static uint32_t dim_of(Qnn16Shape s, uint32_t a) { return a == 0 ? s.b : a == 1 ? s.h : a == 2 ? s.w : s.c; }
static int same_shape(Qnn16Shape a, Qnn16Shape b) { return a.b == b.b && a.h == b.h && a.w == b.w && a.c == b.c; }
static int span_ok(uint64_t at, uint64_t n, uint64_t size) { return at <= size && n <= size - at; }
static uint64_t align128_64(uint64_t n) { return (n + 127u) & ~(uint64_t)127u; }
static uint64_t u8_blocks(Qnn16Shape f) {
    return (uint64_t)f.b * ((f.h + 7u) / 8u) * ((f.w + 7u) / 8u) * ((f.c + 31u) / 32u);
}
static int tensor_ok(const Q16Program *p, uint32_t id) { return id < p->header->tensors; }
static int positive_f32_bits(uint32_t bits) { return bits >= 0x00800000u && bits < 0x7f800000u; }
static int vtcm_block_ok(const Q16Program *p, uint32_t off) {
    return !(off & 2047u) && off <= (p->header->vtcm_bytes - 2048u) - 2048u;
}

/* U8 tensor: direct (contiguous NHWC in VTCM or scratch) or U8 Crouton blocks. */
static int is_u8(const Q16Program *p, uint32_t id) {
    if (!tensor_ok(p, id))
        return 0;
    const Q16Tensor *t = &p->tensors[id];
    if (t->dtype != Q16_U8)
        return 0;
    if (t->direct) {
        uint64_t size = t->direct == 1 ? p->header->vtcm_bytes : t->direct == 2 ? p->header->scratch_bytes : 0;
        return (t->direct == 1 || t->direct == 2) && span_ok(t->offset, t->bytes, size) &&
               t->bytes >= elems(t->full);
    }
    if (t->block_count != u8_blocks(t->full) || !span_ok(t->block_first, t->block_count, p->header->words))
        return 0;
    for (uint32_t i = 0; i < t->block_count; i++) {
        uint32_t w = p->words[t->block_first + i];
        if (w != Q16P_NONE && !vtcm_block_ok(p, w))
            return 0;
    }
    return 1;
}

/* Raw direct tensor (int8 weights or int32 Fi) with at least `bytes` bytes. */
static int is_raw(const Q16Program *p, uint32_t id, uint64_t bytes) {
    if (!tensor_ok(p, id))
        return 0;
    const Q16Tensor *t = &p->tensors[id];
    if (t->dtype != Q16_RAW || !t->direct || t->bytes < bytes)
        return 0;
    uint64_t size = t->direct == 1 ? p->header->vtcm_bytes : p->header->scratch_bytes;
    return span_ok(t->offset, t->bytes, size);
}

/* Logical U8 tile inside a full io tensor, batch and origin given by the op. */
static int io_fits(Qnn16Shape tile, Qnn16Shape full, uint32_t b, uint32_t y, uint32_t x) {
    return b <= full.b && tile.b <= full.b - b && tile.c == full.c && y <= full.h && tile.h <= full.h - y &&
           x <= full.w && tile.w <= full.w - x;
}

static int conv_u8_ok(const Q16Program *p, const Q16Op *o) {
    uint32_t k = o->p[0], s = o->p[1], ci = o->p[2], co = o->p[3];
    if (!((k == 1 && s == 1) || (k == 3 && (s == 1 || s == 2))) || !ci || (ci % 32u) || !co ||
        (co % 32u) || o->p[4] > 255u)
        return 0;
    if (!is_u8(p, o->x) || !is_u8(p, o->out))
        return 0;
    Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
    if (X.b != 1 || Y.b != 1 || !Y.h || !Y.w || !Y.c || Y.c > co)
        return 0;
    if (s == 2 ? X.c != 4u * ci : X.c < ci)
        return 0;
    uint64_t extra = k == 1 ? 0 : (s == 1 ? 2 : 1);
    if (Y.h + extra > X.h || Y.w + extra > X.w)
        return 0;
    uint64_t kg = ci / 32u, nb = co / 32u, taps = k == 1 ? 1u : 9u;
    return is_raw(p, o->y, taps * kg * nb * 1024u) && is_raw(p, o->z, nb * 256u);
}

int q16_a8_op_ok(const Q16Program *p, const Q16Op *o) {
    const Q16Header *h = p->header;
    switch (o->kind) {
    case Q16_INPUT_U8: {
        if (o->p[0] >= h->inputs || !is_u8(p, o->out) || o->p[5] > 255u || !positive_f32_bits(o->p[4]))
            return 0;
        Qnn16Shape tile = p->tensors[o->out].dims, full = p->io[o->p[0]].dims;
        return tile.c == full.c && o->p[3] <= full.b && tile.b <= full.b - o->p[3];
    }
    case Q16_OUTPUT_U8: {
        if (o->p[0] >= h->outputs || !is_u8(p, o->x) || o->p[5] > 255u || !positive_f32_bits(o->p[4]) ||
            p->io[h->inputs + o->p[0]].reserved[0])
            return 0;
        return io_fits(p->tensors[o->x].dims, p->io[h->inputs + o->p[0]].dims, o->p[3], o->p[1], o->p[2]);
    }
    case Q16_FORMAT_U8:
        return is_u8(p, o->x) && is_u8(p, o->out) && same_shape(p->tensors[o->x].dims, p->tensors[o->out].dims);
    case Q16_CONCAT_U8: {
        uint32_t axis = o->p[0], first = o->p[1], count = o->p[2];
        uint64_t sum = 0;
        if (!is_u8(p, o->out) || axis > 3 || !count || count > 64u || !span_ok(first, count, h->words))
            return 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            if (!is_u8(p, id))
                return 0;
            Qnn16Shape d = p->tensors[id].dims, out = p->tensors[o->out].dims;
            for (uint32_t a = 0; a < 4; a++)
                if (a != axis && dim_of(d, a) != dim_of(out, a))
                    return 0;
            sum += dim_of(d, axis);
        }
        return sum == dim_of(p->tensors[o->out].dims, axis);
    }
    case Q16_SLICE_U8: {
        uint32_t axis = o->p[0];
        if (!is_u8(p, o->x) || !is_u8(p, o->out) || axis > 3)
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        for (uint32_t a = 0; a < 4; a++)
            if (a != axis && dim_of(X, a) != dim_of(Y, a))
                return 0;
        return span_ok(o->p[1], dim_of(Y, axis), dim_of(X, axis));
    }
    case Q16_S2D_U8: {
        if (!is_u8(p, o->x) || !is_u8(p, o->out) || o->p[0] > 255u)
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        return X.c && X.b == Y.b && Y.c == 4u * ((X.c + 31u) / 32u * 32u);
    }
    case Q16_RESIZE_NEAREST_U8: {
        if (!is_u8(p, o->x) || !is_u8(p, o->out))
            return 0;
        Qnn16Shape X = p->tensors[o->x].dims, Y = p->tensors[o->out].dims;
        if (!Y.h || !Y.w || X.b != Y.b || X.c != Y.c || o->p[0] >= X.h || o->p[1] >= X.w)
            return 0;
        return o->p[0] + (uint64_t)(Y.h - 1u) / 2u < X.h && o->p[1] + (uint64_t)(Y.w - 1u) / 2u < X.w;
    }
    case Q16_ZAP_U8:
        if (!span_ok(o->p[0], o->p[1], h->words) || o->p[2] > 7u || o->p[3] > 255u)
            return 0;
        for (uint32_t i = 0; i < o->p[1]; i++)
            if (!vtcm_block_ok(p, p->words[o->p[0] + i]))
                return 0;
        return 1;
    case Q16_CONV_U8:
        /* p[5]/p[6]: optional HMX staging blocks (word index, count), each a VTCM block. */
        if (!conv_u8_ok(p, o))
            return 0;
        if (!o->p[6])
            return 1;
        if (!span_ok(o->p[5], o->p[6], h->words))
            return 0;
        for (uint32_t i = 0; i < o->p[6]; i++)
            if (!vtcm_block_ok(p, p->words[o->p[5] + i]))
                return 0;
        return 1;
    case Q16_LINCLIP_U8:
        return is_u8(p, o->x) && is_u8(p, o->out) &&
               same_shape(p->tensors[o->x].dims, p->tensors[o->out].dims) && positive_f32_bits(o->p[0]) &&
               positive_f32_bits(o->p[1]) && o->p[2] <= 255u && o->p[3] <= 255u;
    case Q16_ADD_U8: case Q16_MUL_U8:
        if (!(is_u8(p, o->x) && is_u8(p, o->y) && is_u8(p, o->out) &&
              same_shape(p->tensors[o->x].dims, p->tensors[o->y].dims) &&
              same_shape(p->tensors[o->x].dims, p->tensors[o->out].dims) && positive_f32_bits(o->p[0]) &&
              positive_f32_bits(o->p[1]) && positive_f32_bits(o->p[2]) && o->p[3] <= 255u &&
              o->p[4] <= 255u && o->p[5] <= 255u))
            return 0;
        /* p[6]/p[7]: optional pair-memo blocks (word index, count 0 or Q16_A8_MEMO_BLOCKS). */
        if (!o->p[7])
            return 1;
        if (o->p[7] != Q16_A8_MEMO_BLOCKS || !span_ok(o->p[6], o->p[7], h->words))
            return 0;
        for (uint32_t i = 0; i < o->p[7]; i++)
            if (!vtcm_block_ok(p, p->words[o->p[6] + i]))
                return 0;
        return 1;
    default:
        return 0;
    }
}

uint32_t q16_a8_scratch(const Q16Program *p, const Q16Op *o) {
    const Q16Tensor *T = p->tensors;
    const uint32_t n_t = p->header->tensors;
    uint64_t n = 0;
    switch (o->kind) {
    case Q16_FORMAT_U8: case Q16_SLICE_U8: case Q16_S2D_U8: case Q16_RESIZE_NEAREST_U8: case Q16_LINCLIP_U8:
        if (o->x < n_t)
            n = align128_64(elems(T[o->x].dims));
        break;
    case Q16_ADD_U8: case Q16_MUL_U8:
        if (o->x < n_t && o->y < n_t)
            n = align128_64(elems(T[o->x].dims)) + align128_64(elems(T[o->y].dims));
        break;
    case Q16_CONCAT_U8:
        for (uint32_t i = 0; i < o->p[2] && o->p[1] + i < p->header->words; i++) {
            uint32_t id = p->words[o->p[1] + i];
            if (id < n_t)
                n += align128_64(elems(T[id].dims));
        }
        break;
    case Q16_CONV_U8:
        /* dense input [H][W][C], then dense weights [N][taps][Ci] */
        if (o->x < n_t && o->out < n_t)
            n = align128_64(elems(T[o->x].dims)) +
                align128_64((uint64_t)T[o->out].dims.c * (o->p[0] == 1 ? 1u : 9u) * o->p[2]);
        break;
    default:
        break; /* INPUT_U8, OUTPUT_U8, ZAP_U8 need no scratch */
    }
    return n > 0xffffffffu ? 0xffffffffu : (uint32_t)n;
}
