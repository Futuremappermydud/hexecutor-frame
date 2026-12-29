/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Q16P structural validation, shared by the host preflight and the DSP. */
#include "program.h"
#include "../qnn_a16/a16.h"
#include "../qnn_a8/a8.h"
#include <stddef.h>
#include <string.h>

static int span(uint64_t at, uint64_t n, uint64_t size) { return at <= size && n <= size - at; }
static uint32_t dim(Qnn16Shape s, uint32_t a) { return a == 0 ? s.b : a == 1 ? s.h : a == 2 ? s.w : s.c; }
static uint64_t elements64(Qnn16Shape s) { return (uint64_t)s.b * s.h * s.w * s.c; }
static int same(Qnn16Shape a, Qnn16Shape b) { return a.b == b.b && a.h == b.h && a.w == b.w && a.c == b.c; }
static uint32_t align128(uint64_t n) { return (uint32_t)((n + 127u) & ~(uint64_t)127u); }
static int u16_extent_ok(Qnn16Shape shape) {
    uint32_t remaining = Q16P_MAX_WORDS * 1024u;
    for (uint32_t axis = 0; axis < 4; axis++) {
        uint32_t d = dim(shape, axis);
        if (!d || d > remaining)
            return 0;
        remaining /= d;
    }
    return 1;
}
static uint32_t blocks_of(Qnn16Shape f) {
    return f.b * ((f.h + 7u) / 8u) * ((f.w + 3u) / 4u) * ((f.c + 31u) / 32u);
}
/* U8 Crouton blocks hold 8 rows x 8 columns x 32 channels. */
static uint32_t blocks_of_u8(Qnn16Shape f) {
    return f.b * ((f.h + 7u) / 8u) * ((f.w + 7u) / 8u) * ((f.c + 31u) / 32u);
}

uint32_t q16_tensor_elements(const Q16Tensor *t) { return (uint32_t)elements64(t->dims); }

static uint32_t logical(const Q16Program *p, uint32_t id) {
    return align128(elements64(p->tensors[id].dims) * 2u);
}

static uint64_t f32(uint64_t n) { return ((n * 4u) + 127u) & ~(uint64_t)127u; }
/* Float path (exec.c): input, output, prepared weights, bias/lo/hi. */
static uint32_t conv_scratch(const Q16Program *p, const Q16Op *o) {
    const Qnn16Shape x = p->tensors[o->x].dims, y = p->tensors[o->out].dims;
    uint64_t oc = y.c, w;
    switch (o->kind) {
    case Q16_DW3X3: case Q16_DW3X3_S2: w = oc * 9u; break;
    case Q16_DW1X1: w = oc * 2u; break;
    case Q16_CONV3X3: w = oc * 9u * x.c; break;
    case Q16_CONV3X3_S2: w = oc * 9u * (x.c / 4u); break;
    case Q16_PW1X1: case Q16_PW_SWISH: case Q16_PW_TANH: w = oc * x.c; break;
    default: w = 0; oc = 0; break; /* S2D */
    }
    uint64_t n = f32(elements64(x)) + f32(elements64(y)) + f32(w) + 3u * f32(oc);
    return n > 0xffffffffu ? 0xffffffffu : (uint32_t)n;
}

uint32_t q16_op_scratch(const Q16Program *p, const Q16Op *o) {
    if (o->kind == Q16_S2D && o->x < p->header->tensors && p->tensors[o->x].dtype == Q16_U16 &&
        o->out < p->header->tensors) /* raw U16 gather of input and output (exec.c s2d_u16) */
        return align128(elements64(p->tensors[o->x].dims) * 2u) + align128(elements64(p->tensors[o->out].dims) * 2u);
    switch (o->kind) {
    case Q16_DW1X1: case Q16_DW3X3: case Q16_CONV3X3: case Q16_DW3X3_S2: case Q16_PW1X1: case Q16_PW_SWISH: case Q16_PW_TANH: case Q16_CONV3X3_S2: case Q16_S2D:
        return conv_scratch(p, o);
    case Q16_MINMAX: case Q16_SIGMOID: case Q16_TANH: case Q16_SWISH: case Q16_RESHAPE: case Q16_SLICE:
    case Q16_SHUFFLE: case Q16_TRANSPOSE: case Q16_AVGPOOL: case Q16_X2S: case Q16_FORMAT: case Q16_ADD_SWISH:
        return logical(p, o->x) + logical(p, o->out);
    case Q16_REDUCE_SUM: case Q16_REDUCE_MEAN:
        return logical(p, o->x) + align128(elements64(p->tensors[o->out].dims) * 4u);
    case Q16_L2NORM: /* logical input, then one float32 sum per element (an upper bound on the sums) */
        return logical(p, o->x) + align128(elements64(p->tensors[o->x].dims) * 4u);
    case Q16_AFFINE:
        return logical(p, o->x);
    case Q16_INSTANCE_NORM:
        return logical(p, o->x) + logical(p, o->z);
    case Q16_WELFORD_PARTIAL:
        return logical(p, o->x);
    case Q16_MUL:
        return logical(p, o->x) + logical(p, o->y) + logical(p, o->out);
    case Q16_CONCAT: {
        uint64_t n = logical(p, o->out);
        for (uint32_t i = 0; i < o->p[2]; i++)
            n += logical(p, p->words[o->p[1] + i]);
        return n > 0xffffffffu ? 0xffffffffu : (uint32_t)n;
    }
    case Q16_CAST_F16:
        return logical(p, o->out);
    case Q16_OUTPUT_U16:
        return logical(p, o->x);
    case Q16_OUTPUT:
        return align128(elements64(p->tensors[o->x].dims) * 4u);
    case Q16_CONV1X1: /* block pointer tables; 8 bytes per pointer on any host */
        return align128(8u * ((uint64_t)o->p[0] * o->p[1] + (uint64_t)o->p[0] * o->p[2])) + 128u;
    default:
        if (o->kind >= Q16_A16_FIRST && o->kind < Q16_A16_END)
            return q16_a16_scratch(p, o);
        if (o->kind >= Q16_A8_FIRST && o->kind < Q16_KIND_END)
            return q16_a8_scratch(p, o);
        return 0;
    }
}

static int tensor_ok(const Q16Program *p, uint32_t id) { return id < p->header->tensors; }
static int is_f16(const Q16Program *p, uint32_t id) {
    return tensor_ok(p, id) && p->tensors[id].dtype == Q16_F16;
}
/* Same-type FP16 operands, or U16 Crouton operands (byte-identical 2-byte block layout). */
static int f16_or_u16_pair(const Q16Program *p, uint32_t x, uint32_t out) {
    if (!tensor_ok(p, x) || !tensor_ok(p, out))
        return 0;
    const Q16Tensor *a = &p->tensors[x], *b = &p->tensors[out];
    if (a->dtype == Q16_F16 && b->dtype == Q16_F16)
        return 1;
    return a->dtype == Q16_U16 && b->dtype == Q16_U16 && !a->direct && !b->direct;
}
static int is_raw(const Q16Program *p, uint32_t id) {
    return tensor_ok(p, id) && p->tensors[id].direct && p->tensors[id].dtype == Q16_RAW;
}
/* Compact direct storage has no padding or row gaps. */
static int compact(const Q16Tensor *t) {
    return t->direct && same(t->dims, t->full) && !t->padding.b &&
           !t->padding.h && !t->padding.w && !t->padding.c;
}
static int is_f32(const Q16Program *p, uint32_t id) {
    return tensor_ok(p, id) && p->tensors[id].dtype == Q16_F32 && compact(&p->tensors[id]);
}
static int quantization_ok(const Q16Op *o) {
    /* Positive normal float32 scale, capped so any dequantized U16 fits F32. */
    return o->p[4] >= 0x00800000u && o->p[4] < 0x77800000u && o->p[5] <= UINT16_MAX;
}
static int io_tile_fits(Qnn16Shape tile, Qnn16Shape full, const Q16Op *o) {
    return o->p[3] <= full.b && tile.b <= full.b - o->p[3] && tile.c == full.c &&
           o->p[1] <= full.h && tile.h <= full.h - o->p[1] &&
           o->p[2] <= full.w && tile.w <= full.w - o->p[2];
}
static int weights(const Q16Program *p, uint32_t w, uint32_t fi, uint64_t wbytes, uint32_t groups,
                   uint32_t tables) {
    return is_raw(p, w) && is_raw(p, fi) && (tables == 1 || tables == 2) && groups &&
           p->tensors[w].bytes >= wbytes &&
           p->tensors[fi].bytes >= (uint64_t)groups * tables * 256u;
}
static uint32_t q16_completion(const Q16Program *p) {
    return p->header->vtcm_bytes - 2048u;
}
static int vtcm_block(const Q16Program *p, uint32_t off) {
    return !(off & 2047u) && off <= q16_completion(p) - 2048u;
}

/* A 32-token strip is eight consecutive width-4 block rows. SHARP's
 * partially populated final strip is part of the kernel's write contract. */
static int rearrange_16_ok(const Q16Program *p, const Q16Tensor *x, const Q16Tensor *out) {
    const Q16Tensor *narrow = x->dims.h == 1u ? x : out;
    const Q16Tensor *wide = narrow == x ? out : x;
    uint32_t channels = narrow->dims.c;
    Qnn16Shape narrow_dims = {1, 1, 577, channels}, narrow_full = {1, 8, 580, channels};
    Qnn16Shape wide_dims = {1, 8, 76, channels}, zero = {0, 0, 0, 0};
    if (x->dtype != Q16_U16 || out->dtype != Q16_U16 || x->direct || out->direct ||
        !channels || (channels % 32u) || !same(narrow->dims, narrow_dims) ||
        !same(narrow->full, narrow_full) || !same(wide->dims, wide_dims) ||
        !same(wide->full, wide_dims) || !same(wide->padding, zero) || narrow->padding.b ||
        narrow->padding.h >= 8u || narrow->padding.w || narrow->padding.c)
        return 0;
    uint32_t used[Q16P_VTCM_BYTES / (2048u * 32u)] = {0};
    const Q16Tensor *sides[] = {x, out};
    for (uint32_t side = 0; side < 2; side++)
        for (uint32_t i = 0; i < sides[side]->block_count; i++) {
            uint32_t offset = p->words[sides[side]->block_first + i];
            if (!vtcm_block(p, offset))
                return 0;
            uint32_t block = offset / 2048u, bit = 1u << (block % 32u);
            if (used[block / 32u] & bit)
                return 0;
            used[block / 32u] |= bit;
        }
    return 1;
}

/* Optional VTCM staging blocks of the HMX 3x3 forms: p[3] word index, p[4] count. */
static int stage_blocks(const Q16Program *p, const Q16Op *o) {
    if (!o->p[4])
        return 1;
    if (!span(o->p[3], o->p[4], p->header->words))
        return 0;
    for (uint32_t i = 0; i < o->p[4]; i++)
        if (!vtcm_block(p, p->words[o->p[3] + i]))
            return 0;
    return 1;
}

static int pw_u16_placement(const Q16Program *p, const Q16Op *o) {
    const Q16Tensor *in = &p->tensors[o->x], *out = &p->tensors[o->out];
    const Q16Tensor *weight = &p->tensors[o->y], *fi = &p->tensors[o->z];
    uint32_t occupied[Q16P_COMPLETION_OFFSET / (2048u * 32u) + 1u] = {0};
    for (uint32_t i = 0; i < in->block_count; ++i) {
        uint32_t block = p->words[in->block_first + i];
        if (!vtcm_block(p, block))
            return 0;
        uint32_t tile = block / 2048u;
        occupied[tile / 32u] |= 1u << (tile % 32u);
    }
    for (uint32_t i = 0; i < out->block_count; ++i) {
        uint32_t block = p->words[out->block_first + i];
        if (!vtcm_block(p, block) ||
            (block < weight->offset + weight->bytes && weight->offset < block + 2048u) ||
            (block < fi->offset + fi->bytes && fi->offset < block + 2048u))
            return 0;
        uint32_t tile = block / 2048u, bit = 1u << (tile % 32u);
        if (occupied[tile / 32u] & bit)
            return 0;
        occupied[tile / 32u] |= bit;
    }
    return 1;
}

static int u16_same_tiles(const Q16Program *p, uint32_t x, uint32_t out) {
    if (!tensor_ok(p, x) || !tensor_ok(p, out))
        return 0;
    const Q16Tensor *a = &p->tensors[x], *b = &p->tensors[out];
    if (a->dtype != Q16_U16 || b->dtype != Q16_U16 || a->direct || b->direct ||
        !same(a->dims, b->dims) || !same(a->full, b->full) || !same(a->padding, b->padding))
        return 0;
    const uint32_t *in_blocks = p->words + a->block_first, *out_blocks = p->words + b->block_first;
    for (uint32_t i = 0; i < b->block_count; ++i) {
        if (!vtcm_block(p, in_blocks[i]) || !vtcm_block(p, out_blocks[i]))
            return 0;
        for (uint32_t j = 0; j < b->block_count; ++j)
            if (j != i && (out_blocks[i] == in_blocks[j] || out_blocks[i] == out_blocks[j]))
                return 0;
    }
    return 1;
}

static int positive_f32_bits(uint32_t bits) {
    return bits >= 0x00800000u && bits < 0x7f800000u;
}

static int op_ok(const Q16Program *p, const Q16Op *o) {
    const Q16Header *h = p->header;
    const Q16Tensor *T = p->tensors;
#define TX T[o->x]
#define TO T[o->out]
    switch (o->kind) {
    case Q16_COPY:
        return tensor_ok(p, o->out) && TO.direct && o->p[1] && span(o->p[0], o->p[1], h->constant_bytes) &&
               o->p[1] <= TO.bytes;
    case Q16_ZERO:
        return tensor_ok(p, o->out);
    case Q16_CONV1X1: {
        uint32_t m = o->p[0], k = o->p[1], n = o->p[2], tables = o->p[3], at = o->p[4];
        if (!is_f16(p, o->x) || !is_f16(p, o->out) || TX.direct || TO.direct || !m || !k || !n ||
            !weights(p, o->y, o->z, (uint64_t)n * k * 2048u, n, tables) ||
            !span(at, (uint64_t)m * k + (uint64_t)m * n, h->words))
            return 0;
        for (uint64_t i = 0; i < (uint64_t)m * k + (uint64_t)m * n; i++)
            if (!vtcm_block(p, p->words[at + i]))
                return 0;
        return 1;
    }
    case Q16_DW1X1: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out))
            return 0;
        uint32_t oc = TO.dims.c, groups = (oc + 31u) / 32u;
        return TX.dims.c >= ((oc - 1u) / 32u) * 64u + 32u + ((oc - 1u) % 32u) + 1u && TX.dims.b == TO.dims.b && TX.dims.h == TO.dims.h &&
               TX.dims.w == TO.dims.w && weights(p, o->y, o->z, (uint64_t)groups * 2048u, groups, o->p[0]);
    }
    case Q16_PW1X1: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out))
            return 0;
        uint32_t ic = o->p[1], oc = TO.dims.c, groups = (oc + 31u) / 32u;
        return ic && TX.dims.c <= ic && TX.dims.b == TO.dims.b && TX.dims.h == TO.dims.h &&
               TX.dims.w == TO.dims.w && stage_blocks(p, o) &&
               weights(p, o->y, o->z, (uint64_t)groups * ((ic + 1u) / 2u) * 128u, groups, o->p[0]);
    }
    case Q16_DW3X3: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out) || TX.dims.h < 3 || TX.dims.w < 3)
            return 0;
        uint32_t groups = (TX.dims.c + 31u) / 32u;
        return TO.dims.b == TX.dims.b && TO.dims.h == TX.dims.h - 2 && TO.dims.w == TX.dims.w - 2 &&
               TO.dims.c == TX.dims.c && weights(p, o->y, o->z, (uint64_t)groups * 1152u, groups, o->p[0]);
    }
    case Q16_CONV3X3: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out) || TX.dims.h < 3 || TX.dims.w < 3)
            return 0;
        uint32_t ic = o->p[1], oc = o->p[2], ng = (oc + 31u) / 32u, kg = (ic + 31u) / 32u;
        return ic && TX.dims.c <= ic && TO.dims.c == oc && TO.dims.b == TX.dims.b &&
               TO.dims.h == TX.dims.h - 2 && TO.dims.w == TX.dims.w - 2 && stage_blocks(p, o) &&
               weights(p, o->y, o->z, (uint64_t)ng * kg * 9u * 2048u, ng, o->p[0]);
    }
    case Q16_PW_SWISH: {
        uint32_t ic = o->p[0], oc = TO.dims.c, ng = (oc + 31u) / 32u;
        return is_f16(p, o->x) && is_f16(p, o->out) && is_raw(p, o->y) && is_raw(p, o->z) &&
               ic && TX.dims.c <= ic && TX.dims.b == TO.dims.b && TX.dims.h == TO.dims.h && TX.dims.w == TO.dims.w &&
               p->tensors[o->y].bytes >= (uint64_t)ng * ((ic + 1u) / 2u) * 128u &&
               p->tensors[o->z].bytes >= (uint64_t)ng * 5u * 256u;
    }
    case Q16_PW_TANH: {
        uint32_t ic = o->p[0], oc = TO.dims.c, ng = (oc + 31u) / 32u;
        return is_f16(p, o->x) && is_f16(p, o->out) && is_raw(p, o->y) && is_raw(p, o->z) &&
               ic && TX.dims.c <= ic && TX.dims.b == TO.dims.b && TX.dims.h == TO.dims.h && TX.dims.w == TO.dims.w &&
               (o->p[1] & 0x7fffffffu) && (o->p[1] & 0x7f800000u) != 0x7f800000u &&
               p->tensors[o->y].bytes >= (uint64_t)ng * ((ic + 1u) / 2u) * 128u &&
               p->tensors[o->z].bytes >= (uint64_t)ng * 6u * 256u;
    }
    case Q16_L2NORM:
        return is_f16(p, o->x) && is_f16(p, o->out) && same(TX.dims, TO.dims) && o->p[0] < 4u &&
               elements64(TX.dims);
    case Q16_AFFINE:
        return is_f16(p, o->x) && (is_f16(p, o->out) || is_f32(p, o->out)) && same(TX.dims, TO.dims);
    case Q16_RESIZE_NEAREST:
        return f16_or_u16_pair(p, o->x, o->out) && TX.dims.b == TO.dims.b && TX.dims.c == TO.dims.c &&
               o->p[0] < TX.dims.h && o->p[1] < TX.dims.w &&
               (TO.dims.h - 1u) / 2u < TX.dims.h - o->p[0] &&
               (TO.dims.w - 1u) / 2u < TX.dims.w - o->p[1];
    case Q16_RESIZE_BILINEAR:
        return is_f16(p, o->x) && is_f16(p, o->out) && TX.dims.b == TO.dims.b &&
               TX.dims.c == TO.dims.c && TX.dims.h && TX.dims.w;
    case Q16_DECIMATE:
        return is_f16(p, o->x) && is_f16(p, o->out) && o->p[0] && o->p[1] &&
               TO.dims.b == TX.dims.b && TO.dims.c == TX.dims.c &&
               TO.dims.h == (TX.dims.h + o->p[0] - 1u) / o->p[0] &&
               TO.dims.w == (TX.dims.w + o->p[1] - 1u) / o->p[1];
    case Q16_SLICE_F32:
        return is_f32(p, o->x) && is_f32(p, o->out) && TX.direct && TO.direct &&
               TX.dims.b == TO.dims.b && TX.dims.h == TO.dims.h && TX.dims.w == TO.dims.w &&
               o->p[0] <= TX.dims.c && TO.dims.c <= TX.dims.c - o->p[0];
    case Q16_MOMENTS_U16: {
        if (!tensor_ok(p, o->x) || !is_raw(p, o->out) ||
            TX.dtype != Q16_U16 || TX.direct || TO.direct != 1u || !compact(&TO) || (TO.offset & 3u))
            return 0;
        Qnn16Shape zero = {0, 0, 0, 0};
        Qnn16Shape moments = {1, 1, 3, TX.dims.w * 8u};
        if (TX.dims.b != 1u || TX.dims.h != 8u || TX.dims.c != 256u ||
            (TX.dims.w != 36u && TX.dims.w != 40u) || !same(TX.dims, TX.full) ||
            !same(TX.padding, zero) || !same(TO.dims, moments) ||
            TO.bytes != 3u * moments.c * sizeof(uint32_t))
            return 0;
        for (uint32_t i = 0; i < TX.block_count; i++) {
            uint32_t block = p->words[TX.block_first + i];
            if (!vtcm_block(p, block) || (block < TO.offset + TO.bytes && TO.offset < block + 2048u))
                return 0;
        }
        return 1;
    }
    case Q16_NORMVALS_U16: {
        if (!is_raw(p, o->out) || TO.direct != 1u || !compact(&TO) || (TO.offset & 3u) ||
            TO.dims.b != 1u || TO.dims.h != 1u || TO.dims.w != 3u ||
            (TO.dims.c != 288u && TO.dims.c != 320u) || TO.bytes != 12u * TO.dims.c)
            return 0;
        const uint32_t ids[] = {o->x, o->y, o->z, o->p[0]};
        for (uint32_t i = 0; i < 4u; ++i) {
            if (!is_raw(p, ids[i]))
                return 0;
            const Q16Tensor *in = &p->tensors[ids[i]];
            if (in->direct != 1u || !compact(in) || (in->offset & 3u) ||
                !same(in->dims, TO.dims) || in->bytes != TO.bytes ||
                (in->offset < TO.offset + TO.bytes && TO.offset < in->offset + in->bytes))
                return 0;
        }
        for (uint32_t i = 1; i <= 4u; ++i)
            if (o->p[i] < 0x00800000u || o->p[i] >= 0x7f800000u)
                return 0;
        return 1;
    }
    case Q16_NORMALIZE_U16: {
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) || !is_raw(p, o->y) ||
            !is_f16(p, o->z) || !is_raw(p, o->p[0]))
            return 0;
        Qnn16Shape zero = {0, 0, 0, 0};
        if (TX.dtype != Q16_U16 || TO.dtype != Q16_U16 || TX.direct || TO.direct ||
            TX.dims.b != 1u || TX.dims.h != 8u || TX.dims.c != 256u ||
            (TX.dims.w != 36u && TX.dims.w != 40u) || !same(TX.dims, TX.full) ||
            !same(TX.padding, zero) || !same(TX.dims, TO.dims) ||
            !same(TO.dims, TO.full) || !same(TO.padding, zero))
            return 0;
        const Q16Tensor *tables[] = {&p->tensors[o->y], &p->tensors[o->z], &p->tensors[o->p[0]]};
        const Qnn16Shape shapes[] = {{1, 1, 3, TX.dims.w * 8u}, {1, 1, 1, 512}, {1, 1, 1, 256}};
        const uint32_t sizes[] = {96u * TX.dims.w, 1024u, 1024u};
        for (uint32_t i = 0; i < 3u; ++i)
            if (tables[i]->direct != 1u || !compact(tables[i]) || (tables[i]->offset & 3u) ||
                !same(tables[i]->dims, shapes[i]) || tables[i]->bytes != sizes[i])
                return 0;
        for (uint32_t i = 0; i < TX.block_count; ++i)
            if (!vtcm_block(p, p->words[TX.block_first + i]))
                return 0;
        for (uint32_t i = 0; i < TO.block_count; ++i) {
            uint32_t block = p->words[TO.block_first + i];
            if (!vtcm_block(p, block))
                return 0;
            for (uint32_t j = 0; j < TX.block_count; ++j)
                if (block == p->words[TX.block_first + j])
                    return 0;
            for (uint32_t j = 0; j < i; ++j)
                if (block == p->words[TO.block_first + j])
                    return 0;
            for (uint32_t j = 0; j < 3u; ++j)
                if (block < tables[j]->offset + sizes[j] && tables[j]->offset < block + 2048u)
                    return 0;
        }
        return 1;
    }
    case Q16_PW_XSB_U16: {
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) || !is_raw(p, o->y) || !is_raw(p, o->z))
            return 0;
        const Q16Tensor *weight = &p->tensors[o->y], *fi = &p->tensors[o->z];
        uint32_t k = TX.dims.c, n = TO.dims.c;
        Qnn16Shape zero = {0, 0, 0, 0}, input = {1, 8, 76, k}, output = {1, 8, 76, n};
        Qnn16Shape weights = {1, 1, k, n}, epilogue = {1, n / 32u, 1, 128};
        if (TX.dtype != Q16_U16 || TO.dtype != Q16_U16 || TX.direct || TO.direct ||
            (k != 1024u && k != 4096u) || (n != 64u && n != 256u) ||
            !same(TX.dims, input) || !same(TX.full, input) || !same(TX.padding, zero) ||
            !same(TO.dims, output) || !same(TO.full, output) || !same(TO.padding, zero) ||
            weight->direct != 1u || !compact(weight) || !same(weight->dims, weights) || weight->bytes != k * n ||
            fi->direct != 1u || !compact(fi) || !same(fi->dims, epilogue) ||
            fi->bytes != n * 16u || (fi->offset & 3u) ||
            o->p[0] < 0x00800000u || o->p[0] >= 0x7f800000u || o->p[1] > UINT16_MAX || o->p[2] > 1u)
            return 0;
        return pw_u16_placement(p, o);
    }
    case Q16_PW_XPB_U16: {
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) || !is_raw(p, o->y) || !is_raw(p, o->z))
            return 0;
        const Q16Tensor *weight = &p->tensors[o->y], *fi = &p->tensors[o->z];
        uint32_t k = TX.dims.c, n = TO.dims.c, w = TX.dims.w;
        if (TX.dtype != Q16_U16 || TO.dtype != Q16_U16 || TX.direct || TO.direct ||
            !((k == 64u && (n == 65u || n == 256u)) || (k == 577u && n == 64u)) ||
            (w != 12u && w != 32u))
            return 0;
        uint32_t nb = (n + 31u) / 32u;
        Qnn16Shape input = {1, 8, w, k}, output = {1, 8, w, n}, zero = {0, 0, 0, 0};
        Qnn16Shape full_x = {1, 8, w, (k + 31u) & ~31u}, full_out = {1, 8, w, nb * 32u};
        Qnn16Shape packed = {1, 1, (k + 3u) & ~3u, n * 2u};
        Qnn16Shape full_packed = {1, 1, packed.w, (packed.c + 31u) & ~31u};
        Qnn16Shape epilogue = {1, nb, 1, 128};
        return same(TX.dims, input) && same(TX.full, full_x) && same(TX.padding, zero) &&
               same(TO.dims, output) && same(TO.full, full_out) && same(TO.padding, zero) &&
               weight->direct == 1u && same(weight->dims, packed) && same(weight->full, full_packed) &&
               same(weight->padding, zero) && weight->bytes >= full_packed.w * full_packed.c &&
               fi->direct == 1u && compact(fi) && same(fi->dims, epilogue) &&
               fi->bytes == nb * 512u && !(fi->offset & 3u) &&
               o->p[0] >= 0x00800000u && o->p[0] < 0x7f800000u && o->p[1] <= UINT16_MAX &&
               pw_u16_placement(p, o);
    }
    case Q16_REARRANGE_U16:
        return tensor_ok(p, o->x) && tensor_ok(p, o->out) && rearrange_16_ok(p, &TX, &TO);
    case Q16_SPILL_FILL: {
        uint32_t first = o->p[0], count = o->p[1];
        if (h->version != Q16P_SPILL_VERSION || o->p[2] > 1u ||
            !count || !span(first, (uint64_t)count * 3u, h->words))
            return 0;
        for (uint32_t k = 0; k < count; k++) {
            const uint32_t *copy = p->words + first + k * 3u;
            if (!copy[2] || ((copy[0] | copy[1] | copy[2]) & 2047u) ||
                !span(copy[0], copy[2], q16_completion(p)) ||
                !span(copy[1], copy[2], h->reserved[1]))
                return 0;
        }
        return 1;
    }
    case Q16_SLICE_U16:
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) ||
            TX.dtype != Q16_U16 || TO.dtype != Q16_U16 || !compact(&TX) || !compact(&TO))
            return 0;
        /* Row copies assume disjoint storage, even when individual crops have gaps. */
        if (TX.direct == TO.direct && (uint64_t)TX.offset + TX.bytes > TO.offset &&
            (uint64_t)TO.offset + TO.bytes > TX.offset)
            return 0;
        for (uint32_t axis = 0; axis < 4; axis++)
            if (!span(o->p[axis], dim(TO.dims, axis), dim(TX.dims, axis)))
                return 0;
        return 1;
    case Q16_ADD_SWISH:
        return is_f16(p, o->x) && is_f16(p, o->out) && TX.dims.b == TO.dims.b &&
               TX.dims.h == TO.dims.h && TX.dims.w == TO.dims.w &&
               TX.dims.c == 64u && TO.dims.c == 32u;
    case Q16_CONV3X3_S2: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out)) return 0;
        uint32_t ic = o->p[1], oc = TO.dims.c, ng = (oc + 31u) / 32u, kg = (ic + 31u) / 32u;
        return ic && !(ic % 32u) && TX.dims.c == 4u * ic && TX.dims.b == TO.dims.b &&
               TO.dims.h + 1u <= TX.dims.h && TO.dims.w + 1u <= TX.dims.w && stage_blocks(p, o) &&
               weights(p, o->y, o->z, (uint64_t)ng * kg * 9u * 2048u, ng, o->p[0]);
    }
    case Q16_S2D:
        return f16_or_u16_pair(p, o->x, o->out) && TX.dims.c &&
               TO.dims.c == 4u * ((TX.dims.c + 31u) / 32u * 32u) && TO.dims.b == TX.dims.b;
    case Q16_DW3X3_S2: {
        if (!is_f16(p, o->x) || !is_f16(p, o->out) || o->p[1] > 1u || o->p[2] > 1u)
            return 0;
        uint32_t c = TO.dims.c, groups = (c + 31u) / 32u;
        if (!c || TX.dims.b != TO.dims.b ||
            !weights(p, o->y, o->z, (uint64_t)groups * 9u * (o->p[1] ? 128u : 2048u), groups, o->p[0]))
            return 0;
        if (o->p[2])
            return TX.dims.h && TX.dims.w && TO.dims.h && TO.dims.w &&
                   TX.dims.c && (TX.dims.c + 31u) / 32u == groups;
        return TX.dims.c == 128u * groups && TO.dims.h + 1 <= TX.dims.h && TO.dims.w + 1 <= TX.dims.w;
    }
    case Q16_IM2COL:
        return is_f32(p, o->x) && is_f16(p, o->out) && TX.dims.c == 1 && TX.dims.h >= 3 &&
               TX.dims.w >= 3 && TO.dims.b == TX.dims.b && TO.dims.h == (TX.dims.h - 3) / 2 + 1 &&
               TO.dims.w == (TX.dims.w - 3) / 2 + 1 && TO.dims.c == 9;
    case Q16_INPUT:
        return is_f32(p, o->out) && o->p[0] < h->inputs && o->p[3] <= p->io[o->p[0]].dims.b &&
               TO.dims.b <= p->io[o->p[0]].dims.b - o->p[3] && p->io[o->p[0]].dims.c == TO.dims.c;
    case Q16_OUTPUT: {
        if (o->p[0] >= h->outputs)
            return 0;
        const uint32_t raw = p->io[h->inputs + o->p[0]].reserved[0];
        if (raw == Q16_IO_RAW_U16 || (raw == Q16_IO_RAW_F16 ? !is_f16(p, o->x) : !(is_f32(p, o->x) || is_f16(p, o->x))))
            return 0;
        return io_tile_fits(TX.dims, p->io[h->inputs + o->p[0]].dims, o);
    }
    case Q16_INPUT_U16:
        return o->p[0] < h->inputs && tensor_ok(p, o->out) && TO.dtype == Q16_U16 &&
               compact(&TO) && quantization_ok(o) && io_tile_fits(TO.dims, p->io[o->p[0]].dims, o);
    case Q16_OUTPUT_U16:
        return o->p[0] < h->outputs && tensor_ok(p, o->x) && TX.dtype == Q16_U16 &&
               p->io[h->inputs + o->p[0]].reserved[0] != Q16_IO_RAW_F16 &&
               quantization_ok(o) && io_tile_fits(TX.dims, p->io[h->inputs + o->p[0]].dims, o);
    case Q16_FORMAT:
        return tensor_ok(p, o->x) && tensor_ok(p, o->out) && same(TX.dims, TO.dims) &&
               TX.dtype == TO.dtype && (TX.dtype == Q16_F16 || TX.dtype == Q16_U16);
    case Q16_LINCLIP_U16: {
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) || TX.dtype != Q16_U16 || TO.dtype != Q16_U16 ||
            !same(TX.dims, TO.dims) || !o->p[0] || o->p[0] > (1u << 18) ||
            !o->p[1] || o->p[1] > 31u || o->p[2] > UINT16_MAX || o->p[3] > UINT16_MAX || o->p[5] > 16u)
            return 0;
        if (TX.direct || TO.direct)
            return compact(&TX) && compact(&TO) &&
                   (TX.direct != TO.direct || TO.offset >= TX.offset + TX.bytes ||
                    TX.offset >= TO.offset + TO.bytes || TX.offset == TO.offset);
        if (!same(TX.full, TO.full) || !same(TX.padding, TO.padding))
            return 0;
        const uint32_t *in = p->words + TX.block_first, *out = p->words + TO.block_first;
        for (uint32_t i = 0; i < TO.block_count; ++i) {
            if (!vtcm_block(p, in[i]) || !vtcm_block(p, out[i]))
                return 0;
            for (uint32_t j = 0; j < TO.block_count; ++j)
                if (j != i && (out[i] == in[j] || out[i] == out[j]))
                    return 0;
        }
        return 1;
    }
    case Q16_PACK_XPB_U16: {
        if (!tensor_ok(p, o->x) || !is_raw(p, o->out) || TX.dtype != Q16_U16 ||
            TX.direct != 1u || TO.direct != 1u || !compact(&TX) || TX.dims.b != 1u || TX.dims.h != 1u)
            return 0;
        uint32_t k = TX.dims.w, n = TX.dims.c;
        if (!((k == 577u && n == 64u) || (k == 64u && (n == 65u || n == 256u))))
            return 0;
        Qnn16Shape dims = {1, 1, (k + 3u) & ~3u, n * 2u};
        Qnn16Shape full = {1, 1, dims.w, (dims.c + 31u) & ~31u}, zero = {0, 0, 0, 0};
        return same(TO.dims, dims) && same(TO.full, full) && same(TO.padding, zero) &&
               TO.bytes >= full.w * full.c &&
               (TX.offset >= TO.offset + TO.bytes || TO.offset >= TX.offset + TX.bytes);
    }
    case Q16_XPB_BIAS: {
        if (!is_raw(p, o->x) || !is_raw(p, o->out) || TX.direct != 1u || TO.direct != 1u ||
            !compact(&TO) || (TO.offset & 3u) || o->p[0] > UINT16_MAX)
            return 0;
        uint32_t n = TX.dims.c;
        if (n != 130u && n != 512u)
            return 0;
        uint32_t nb = n == 130u ? 96u : 256u;
        Qnn16Shape weights = {1, 1, 64, n}, full = {1, 1, 64, (n + 31u) & ~31u};
        Qnn16Shape bias = {1, 1, 1, nb}, zero = {0, 0, 0, 0};
        return same(TX.dims, weights) && same(TX.full, full) && same(TX.padding, zero) &&
               TX.bytes >= full.w * full.c && same(TO.dims, bias) && TO.bytes == nb * 4u &&
               (TX.offset >= TO.offset + TO.bytes || TO.offset >= TX.offset + TX.bytes);
    }
    case Q16_XPB_FI: {
        if (!is_raw(p, o->x) || !is_raw(p, o->out) || TX.direct != 1u || TO.direct != 1u ||
            !compact(&TX) || !compact(&TO) || ((TX.offset | TO.offset) & 3u))
            return 0;
        uint32_t n = TX.dims.c;
        Qnn16Shape bias = {1, 1, 1, n}, fi = {1, n / 32u, 1, 128};
        return (n == 96u || n == 256u) && same(TX.dims, bias) && same(TO.dims, fi) &&
               TX.bytes == n * 4u && TO.bytes == n * 16u && span(o->p[0], n * 2u, h->words) &&
               (TX.offset >= TO.offset + TO.bytes || TO.offset >= TX.offset + TX.bytes);
    }
    case Q16_SOFTMAX_U16: {
        if (!u16_same_tiles(p, o->x, o->out) || !positive_f32_bits(o->p[0]))
            return 0;
        Qnn16Shape dims = {1, 8, TX.dims.w, 577}, full = {1, 8, TX.dims.w, 608}, zero = {0, 0, 0, 0};
        return (TX.dims.w == 4u || TX.dims.w == 8u) && same(TX.dims, dims) &&
               same(TX.full, full) && same(TX.padding, zero);
    }
    case Q16_MUL_U16: {
        if (!u16_same_tiles(p, o->x, o->out) || !tensor_ok(p, o->y))
            return 0;
        const Q16Tensor *y = &p->tensors[o->y];
        Qnn16Shape scalar = {1, 1, 1, TX.dims.c}, full = {1, 8, 4, TX.dims.c}, zero = {0, 0, 0, 0};
        if (y->dtype != Q16_U16 || y->direct || !same(y->dims, scalar) || !same(y->full, full) ||
            !same(y->padding, zero) || (TX.dims.c != 32u && TX.dims.c != 64u) ||
            !same(TX.dims, TX.full) || !same(TX.padding, zero) ||
            !o->p[0] || o->p[0] > 0x01000000u || o->p[1] > UINT16_MAX || o->p[2] > UINT16_MAX)
            return 0;
        for (uint32_t i = 0; i < y->block_count; ++i)
            if (!vtcm_block(p, p->words[y->block_first + i]))
                return 0;
        return 1;
    }
    case Q16_ADD_U16:
        return u16_same_tiles(p, o->x, o->out) && u16_same_tiles(p, o->y, o->out) &&
               o->p[0] && o->p[0] <= 32768u && o->p[1] && o->p[1] <= 32768u &&
               o->p[2] && o->p[2] <= 30u;
    case Q16_GELU_U16:
        return u16_same_tiles(p, o->x, o->out) && positive_f32_bits(o->p[0]) &&
               positive_f32_bits(o->p[1]) && o->p[2] <= UINT16_MAX && o->p[3] <= UINT16_MAX;
    case Q16_MINMAX: case Q16_SIGMOID: case Q16_TANH: case Q16_SWISH: case Q16_SOFTMAX:
        return is_f16(p, o->x) && is_f16(p, o->out) && same(TX.dims, TO.dims);
    case Q16_CAST_F32:
        return is_f16(p, o->x) && is_f32(p, o->out) && same(TX.dims, TO.dims);
    case Q16_CAST_F16:
        return is_f32(p, o->x) && is_f16(p, o->out) && same(TX.dims, TO.dims);
    case Q16_MUL:
        return is_f16(p, o->x) && is_f16(p, o->y) && is_f16(p, o->out) &&
               (TX.dims.b == 1 || TX.dims.b == TO.dims.b) &&
               (TX.dims.h == 1 || TX.dims.h == TO.dims.h) &&
               (TX.dims.w == 1 || TX.dims.w == TO.dims.w) &&
               (TX.dims.c == 1 || TX.dims.c == TO.dims.c) &&
               (T[o->y].dims.b == 1 || T[o->y].dims.b == TO.dims.b) &&
               (T[o->y].dims.h == 1 || T[o->y].dims.h == TO.dims.h) &&
               (T[o->y].dims.w == 1 || T[o->y].dims.w == TO.dims.w) &&
               (T[o->y].dims.c == 1 || T[o->y].dims.c == TO.dims.c);
    case Q16_REDUCE_SUM: case Q16_REDUCE_MEAN:
        return is_f16(p, o->x) && is_f16(p, o->out) &&
               (TO.dims.b == 1 || TO.dims.b == TX.dims.b) &&
               (TO.dims.h == 1 || TO.dims.h == TX.dims.h) &&
               (TO.dims.w == 1 || TO.dims.w == TX.dims.w) &&
               (TO.dims.c == 1 || TO.dims.c == TX.dims.c);
    case Q16_INSTANCE_NORM:
        return is_f16(p, o->x) && is_f32(p, o->y) && is_f16(p, o->z) && is_f32(p, o->p[0]) &&
               is_f16(p, o->out) && same(TX.dims, TO.dims) &&
               T[o->y].dims.b == 1 && T[o->y].dims.h == 1 && T[o->y].dims.w == 2 &&
               T[o->y].dims.c == TX.dims.c && elements64(T[o->z].dims) == 2u * TX.dims.c &&
               elements64(T[o->p[0]].dims) == TX.dims.c;
    case Q16_GROUP_MOMENTS: {
        uint32_t group = o->p[3], gamma = o->p[0];
        return is_f32(p, o->x) && is_f32(p, o->y) && is_f32(p, o->z) && is_f32(p, gamma) &&
               is_f32(p, o->out) && same(TX.dims, TO.dims) && TX.dims.b == 1 && TX.dims.h == 1 &&
               TX.dims.w == 2 && group && !(TX.dims.c % group) &&
               elements64(T[o->y].dims) == group && same(T[o->y].dims, T[o->z].dims) &&
               elements64(T[gamma].dims) == TX.dims.c;
    }
    case Q16_MOVE:
        return tensor_ok(p, o->x) && tensor_ok(p, o->out) && TX.direct && TO.direct &&
               TX.dtype == TO.dtype && TX.bytes == TO.bytes && same(TX.dims, TO.dims) &&
               same(TX.full, TO.full) && same(TX.padding, TO.padding);
    case Q16_WELFORD_MERGE: {
        uint32_t first = o->p[0], count = o->p[1];
        if (!is_f32(p, o->x) || !is_f32(p, o->y) || !is_f32(p, o->out) || !count ||
            !span(first, count, h->words) || !same(TX.dims, T[o->y].dims) ||
            TX.dims.b != 1 || TX.dims.h != 1 || TX.dims.w != (count > 1 ? count - 1 : 1) || TX.dims.c != 32 ||
            TO.dims.b != 1 || TO.dims.h != 1 || TO.dims.w != 2 || TO.dims.c % 32)
            return 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[first + i];
            if (!is_f32(p, id) || !same(T[id].dims, TO.dims)) return 0;
        }
        return 1;
    }
    case Q16_WELFORD_PARTIAL:
        return is_f16(p, o->x) && is_f32(p, o->y) && is_f32(p, o->out) &&
               TX.dims.b == 1 && T[o->y].dims.b == 1 && T[o->y].dims.h == 1 &&
               T[o->y].dims.w == TX.dims.h * TX.dims.w &&
               (T[o->y].dims.c == TX.dims.c || (T[o->y].dims.c == 32 && TX.dims.c % 32 == 0)) &&
               TO.dims.b == 1 && TO.dims.h == 1 && TO.dims.w == 2 && TO.dims.c == TX.dims.c;
    case Q16_RESHAPE:
        return is_f16(p, o->x) && is_f16(p, o->out) && elements64(TX.dims) == elements64(TO.dims);
    case Q16_CONCAT: {
        uint32_t axis = o->p[0], at = o->p[1], count = o->p[2];
        uint64_t sum = 0;
        if (!tensor_ok(p, o->out) || (TO.dtype != Q16_F16 && TO.dtype != Q16_U16) ||
            axis > 3 || !count || !span(at, count, h->words))
            return 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = p->words[at + i];
            if (!tensor_ok(p, id) || T[id].dtype != TO.dtype)
                return 0;
            for (uint32_t a = 0; a < 4; a++)
                if (a != axis && dim(T[id].dims, a) != dim(TO.dims, a))
                    return 0;
            sum += dim(T[id].dims, axis);
        }
        return sum == dim(TO.dims, axis);
    }
    case Q16_SLICE: {
        uint32_t axis = o->p[0];
        if (!f16_or_u16_pair(p, o->x, o->out) || axis > 3)
            return 0;
        for (uint32_t a = 0; a < 4; a++)
            if (a != axis && dim(TX.dims, a) != dim(TO.dims, a))
                return 0;
        return span(o->p[1], dim(TO.dims, axis), dim(TX.dims, axis));
    }
    case Q16_SHUFFLE:
        return is_f16(p, o->x) && is_f16(p, o->out) && same(TX.dims, TO.dims) && o->p[0] &&
               !(TX.dims.c % o->p[0]);
    case Q16_TRANSPOSE: {
        uint32_t seen = 0;
        if (!tensor_ok(p, o->x) || !tensor_ok(p, o->out) || TX.dtype != TO.dtype ||
            (TX.dtype != Q16_F16 && !(TX.dtype == Q16_U16 && compact(&TX) && compact(&TO))))
            return 0;
        for (uint32_t a = 0; a < 4; a++) {
            if (o->p[a] > 3 || (seen & (1u << o->p[a])) || dim(TO.dims, a) != dim(TX.dims, o->p[a]))
                return 0;
            seen |= 1u << o->p[a];
        }
        return 1;
    }
    case Q16_AVGPOOL: {
        uint32_t k = o->p[0], s = o->p[1];
        return is_f16(p, o->x) && is_f16(p, o->out) && k && s && TX.dims.h >= k && TX.dims.w >= k &&
               TO.dims.b == TX.dims.b && TO.dims.c == TX.dims.c &&
               TO.dims.h == (TX.dims.h - k) / s + 1 && TO.dims.w == (TX.dims.w - k) / s + 1;
    }
    case Q16_X2S:
        return is_f16(p, o->x) && is_f16(p, o->out) && !(TX.dims.c % 4u) && TO.dims.b == TX.dims.b &&
               TO.dims.h == 2u * TX.dims.h && TO.dims.w == 2u * TX.dims.w && TO.dims.c == TX.dims.c / 4u;
    case Q16_FILL:
        if (!o->p[1] || !span(o->p[0], o->p[1], h->words) || o->p[2] > 0xffffu)
            return 0;
        for (uint32_t i = 0; i < o->p[1]; i++)
            if (!vtcm_block(p, p->words[o->p[0] + i]))
                return 0;
        return 1;
    case Q16_ZAP:
        if (!span(o->p[0], o->p[1], h->words) || o->p[2] > 8 || o->p[3] > 4)
            return 0;
        for (uint32_t i = 0; i < o->p[1]; i++)
            if (!vtcm_block(p, p->words[o->p[0] + i]))
                return 0;
        return 1;
    default:
        if (o->kind >= Q16_A16_FIRST && o->kind < Q16_A16_END)
            return q16_a16_op_ok(p, o);
        if (o->kind >= Q16_A8_FIRST && o->kind < Q16_KIND_END)
            return q16_a8_op_ok(p, o);
        return 0;
    }
#undef TX
#undef TO
}

uint32_t q16_program_open(Q16Program *p, const void *image, uint32_t image_bytes,
                          uint32_t constant_bytes, uint32_t *bad_op) {
    const uint8_t *b = (const uint8_t *)image;
    const Q16Header *h = (const Q16Header *)image;
    *bad_op = Q16P_NONE;
    if (!image || ((uintptr_t)image & 3u) || image_bytes < sizeof(Q16Header) || h->magic != Q16P_MAGIC ||
        (h->version < Q16P_VERSION || h->version > Q16P_SPILL_VERSION) || h->bytes != image_bytes || h->constant_bytes != constant_bytes ||
#ifdef __hexagon__
        h->vtcm_bytes != Q16P_VTCM_BYTES ||
#else
        (h->vtcm_bytes != Q16P_VTCM_BYTES && h->vtcm_bytes != Q16P_EYE_SAFE_VTCM_BYTES) ||
#endif
        !h->tensors || h->tensors > Q16P_MAX_TENSORS || !h->ops ||
        h->ops > Q16P_MAX_OPS || h->words > Q16P_MAX_WORDS || !h->inputs || h->inputs > Q16P_MAX_IO ||
        !h->outputs || h->outputs > Q16P_MAX_IO || !h->exchange_bytes || (h->scratch_bytes & 127u))
        return Q16_HEADER;
    if (h->version >= Q16P_ARENA_VERSION &&
        ((h->reserved[0] & 127u) || h->reserved[0] > h->scratch_bytes))
        return Q16_HEADER;
    if (h->version == Q16P_SPILL_VERSION &&
        (!h->reserved[1] || (h->reserved[1] & 2047u) || h->reserved[1] > Q16P_SPILL_MAX_BYTES))
        return Q16_HEADER;
    for (uint32_t i = h->version - 1u; i < 8; i++)
        if (h->reserved[i])
            return Q16_HEADER;
    if ((h->tensor_offset | h->op_offset | h->word_offset | h->io_offset) & 3u ||
        h->tensor_offset != sizeof(Q16Header) ||
        h->op_offset != h->tensor_offset + h->tensors * sizeof(Q16Tensor) ||
        h->word_offset != h->op_offset + h->ops * sizeof(Q16Op) ||
        h->io_offset != h->word_offset + h->words * 4u ||
        (uint64_t)h->io_offset + (uint64_t)(h->inputs + h->outputs) * sizeof(Q16Io) != image_bytes)
        return Q16_RANGE;
    p->header = h;
    p->tensors = (const Q16Tensor *)(b + h->tensor_offset);
    p->ops = (const Q16Op *)(b + h->op_offset);
    p->words = (const uint32_t *)(b + h->word_offset);
    p->io = (const Q16Io *)(b + h->io_offset);
    for (uint32_t i = 0; i < h->inputs + h->outputs; i++) {
        const Q16Io *io = &p->io[i];
        const int raw = i >= h->inputs && (io->reserved[0] == Q16_IO_RAW_U16 || io->reserved[0] == Q16_IO_RAW_F16);
        if (!elements64(io->dims) || io->bytes != elements64(io->dims) * (raw ? 2u : 4u) || (io->offset & 127u) ||
            !span(io->offset, io->bytes, h->exchange_bytes) || (io->reserved[0] && !raw) || io->reserved[1])
            return Q16_RANGE;
    }
    for (uint32_t i = 0; i < h->tensors; i++) {
        const Q16Tensor *t = &p->tensors[i];
        if (t->dtype > Q16_U8 || t->reserved[0] || t->reserved[1] ||
            ((t->dtype == Q16_U16 || t->dtype == Q16_U8) && !u16_extent_ok(t->full)))
            return Q16_RANGE;
        for (uint32_t a = 0; a < 4; a++)
            if (dim(t->dims, a) > dim(t->full, a) ||
                (uint64_t)dim(t->padding, a) + dim(t->dims, a) > dim(t->full, a))
                return Q16_SHAPE;
        if (t->direct) {
            uint32_t esize = t->dtype == Q16_RAW || t->dtype == Q16_U8 ? 1u : t->dtype == Q16_F32 ? 4u : 2u;
            if (t->block_first || t->block_count || !t->bytes ||
                (t->dtype == Q16_U16 && (t->offset & 1u)) ||
                (t->direct != 1u && (t->direct != 2u || h->version < Q16P_ARENA_VERSION)) ||
                !span(t->offset, t->bytes, t->direct == 2u ? h->reserved[0] : q16_completion(p)) ||
                (t->dtype != Q16_RAW && t->bytes < elements64(t->full) * esize))
                return Q16_RANGE;
        } else {
            if ((t->dtype != Q16_F16 && t->dtype != Q16_U16 && t->dtype != Q16_U8) || t->offset || t->bytes ||
                t->block_count != (t->dtype == Q16_U8 ? blocks_of_u8(t->full) : blocks_of(t->full)) ||
                !span(t->block_first, t->block_count, h->words))
                return Q16_RANGE;
            for (uint32_t k = 0; k < t->block_count; k++) {
                uint32_t off = p->words[t->block_first + k];
                if (off != Q16P_NONE && !vtcm_block(p, off))
                    return Q16_RANGE;
            }
        }
    }
    for (uint32_t i = 0; i < h->ops; i++) {
        const Q16Op *o = &p->ops[i];
        if (!op_ok(p, o)) {
            *bad_op = i;
            return Q16_OPERATOR;
        }
        if (q16_op_scratch(p, o) > h->scratch_bytes -
            (h->version >= Q16P_ARENA_VERSION ? h->reserved[0] : 0u)) {
            *bad_op = i;
            return Q16_SCRATCH;
        }
    }
    return Q16_OK;
}

/* ---- Dynamic VTCM weight residency planner ---- */
#define Q16_SHARE_MAX_GRAPHS 8u
#define Q16_SHARE_OP_WORDS 512u /* 16384 ops across graphs in a shared session */
#define Q16_TENSOR_BITMAP_WORDS ((Q16P_MAX_TENSORS + 31u) / 32u)
#define Q16_OP_BITMAP_WORDS ((Q16P_MAX_OPS + 31u) / 32u)

static inline int rbm_get(const uint32_t *bm, uint32_t idx) {
    return (int)((bm[idx >> 5] >> (idx & 31u)) & 1u);
}
static inline void rbm_set(uint32_t *bm, uint32_t idx) {
    bm[idx >> 5] |= 1u << (idx & 31u);
}
static inline void rbm_clr(uint32_t *bm, uint32_t idx) {
    bm[idx >> 5] &= ~(1u << (idx & 31u));
}

static void mark_vtcm_span(uint32_t *bm, uint32_t off, uint32_t bytes, uint32_t completion) {
    if (completion > Q16P_COMPLETION_OFFSET)
        completion = Q16P_COMPLETION_OFFSET;
    if (!bytes || off >= completion)
        return;
    uint64_t end = (uint64_t)off + bytes;
    if (end > completion)
        end = completion;
    uint32_t b0 = off / Q16_VTCM_GRANULE;
    uint32_t b1 = (uint32_t)((end - 1u) / Q16_VTCM_GRANULE);
    for (uint32_t b = b0; b <= b1; b++)
        rbm_set(bm, b);
}

static void mark_vtcm_tensor(const Q16Program *p, uint32_t tid, uint32_t *bm) {
    if (tid >= p->header->tensors)
        return;
    const uint32_t completion = q16_completion(p);
    const Q16Tensor *t = &p->tensors[tid];
    if (t->direct == 1u) {
        mark_vtcm_span(bm, t->offset, t->bytes, completion);
    } else if (t->direct == 0u) {
        for (uint32_t k = 0; k < t->block_count; k++) {
            uint32_t off = p->words[t->block_first + k];
            if (off != Q16P_NONE && off < completion && off < Q16P_COMPLETION_OFFSET)
                rbm_set(bm, off / Q16_VTCM_GRANULE);
        }
    }
}

static void mark_staging_blocks(const Q16Program *p, uint32_t word_idx, uint32_t count, uint32_t *bm) {
    const uint32_t completion = q16_completion(p);
    for (uint32_t k = 0; k < count; k++) {
        uint32_t off = p->words[word_idx + k];
        if (off < completion && off < Q16P_COMPLETION_OFFSET)
            rbm_set(bm, off / Q16_VTCM_GRANULE);
    }
}

/* Scans one validated program for all non-COPY VTCM writes and marks eligible Q16_COPY ops. */
static void scan_program_writes(const Q16Program *p, uint32_t *noncopy_write, uint32_t *elig_bits,
                                uint32_t op_base) {
    const Q16Header *h = p->header;
    uint32_t nc_tensor[Q16_TENSOR_BITMAP_WORDS] = {0};
    uint32_t has_copy[Q16_TENSOR_BITMAP_WORDS] = {0};
    uint32_t multi_copy[Q16_TENSOR_BITMAP_WORDS] = {0};
    memset(noncopy_write, 0, sizeof(uint32_t) * Q16_VTCM_BITMAP_WORDS);
    for (uint32_t i = 0; i < h->ops; i++) {
        const Q16Op *o = &p->ops[i];
        switch (o->kind) {
        case Q16_COPY:
            if (o->out < h->tensors) {
                if (rbm_get(has_copy, o->out))
                    rbm_set(multi_copy, o->out);
                rbm_set(has_copy, o->out);
            }
            break;
        case Q16_OUTPUT:
        case Q16_OUTPUT_U16:
        case Q16_OUTPUT_U8:
            break;
        case Q16_FILL:
        case Q16_ZAP:
        case Q16_ZAP_U8:
            mark_staging_blocks(p, o->p[0], o->p[1], noncopy_write);
            break;
        case Q16_SPILL_FILL:
            for (uint32_t k = 0; k < o->p[1]; k++) {
                const uint32_t *copy = p->words + o->p[0] + k * 3u;
                mark_vtcm_span(noncopy_write, copy[0], copy[2], q16_completion(p));
            }
            break;
        case Q16_CONV1X1: {
            uint32_t m = o->p[0], k = o->p[1], n = o->p[2], at = o->p[4];
            mark_staging_blocks(p, at + m * k, m * n, noncopy_write);
            if (o->out < h->tensors) {
                rbm_set(nc_tensor, o->out);
                mark_vtcm_tensor(p, o->out, noncopy_write);
            }
            break;
        }
        default:
            if (o->out < h->tensors) {
                rbm_set(nc_tensor, o->out);
                mark_vtcm_tensor(p, o->out, noncopy_write);
            }
            if ((o->kind == Q16_CONV3X3 || o->kind == Q16_CONV3X3_S2 || o->kind == Q16_PW1X1) && o->p[4])
                mark_staging_blocks(p, o->p[3], o->p[4], noncopy_write);
            else if ((o->kind == Q16_CONV_U8 || o->kind == Q16_CONV_U16) && o->p[6])
                mark_staging_blocks(p, o->p[5], o->p[6], noncopy_write);
            else if ((o->kind == Q16_ADD_U8 || o->kind == Q16_MUL_U8) && o->p[7])
                mark_staging_blocks(p, o->p[6], o->p[7], noncopy_write);
            break;
        }
    }
    for (uint32_t i = 0; i < h->ops; i++) {
        const Q16Op *o = &p->ops[i];
        if (o->kind == Q16_COPY && o->out < h->tensors && p->tensors[o->out].direct == 1u &&
            o->p[1] > 0u && !rbm_get(nc_tensor, o->out) && !rbm_get(multi_copy, o->out))
            rbm_set(elig_bits, op_base + i);
    }
}

static uint32_t find_best_fit_run(const uint32_t *avail, uint32_t nb, uint32_t granules) {
    uint32_t best_b0 = Q16P_NONE, best_len = granules + 1u;
    uint32_t run_b0 = 0, run_len = 0;
    for (uint32_t b = 0; b <= granules; b++) {
        int is_free = (b < granules) && rbm_get(avail, b);
        /* Split contiguous runs at the 4 MiB HMX page boundary (block 2048) for multi-block weights. */
        if (is_free && run_len > 0u && b == 2048u && nb > 1u) {
            if (run_len >= nb && run_len < best_len) {
                best_len = run_len;
                best_b0 = run_b0;
            }
            run_b0 = b;
            run_len = 1u;
            continue;
        }
        if (is_free) {
            if (!run_len)
                run_b0 = b;
            run_len++;
        } else if (run_len) {
            if (run_len >= nb && run_len < best_len) {
                best_len = run_len;
                best_b0 = run_b0;
            }
            run_len = 0;
        }
    }
    return best_b0;
}

static int vtcm_blocks_overlap(const uint32_t *a, const uint32_t *b) {
    for (uint32_t w = 0; w < Q16_VTCM_BITMAP_WORDS; w++)
        if (a[w] & b[w])
            return 1;
    return 0;
}

typedef struct {
    const Q16Program *const *programs;
    uint32_t count;
    uint32_t op_base[Q16_SHARE_MAX_GRAPHS];
    uint32_t total_op_words;
    const uint32_t *elig_bits;
    const uint32_t *base_forbidden;
    uint32_t budget_bytes;
    int allow_reloc[Q16_SHARE_MAX_GRAPHS];
    Q16Residency *out_res; /* NULL for dry-run */
} PackCtx;

static uint32_t find_largest_candidate(const PackCtx *ctx, const uint32_t *tried, const uint32_t *exclude,
                                       int require_reloc, uint32_t *out_g, uint32_t *out_op) {
    uint32_t best_sz = 0, best_g = 0, best_op = 0;
    for (uint32_t g = 0; g < ctx->count; g++) {
        if (require_reloc && !ctx->allow_reloc[g])
            continue;
        const Q16Program *p = ctx->programs[g];
        const uint32_t base = ctx->op_base[g], nops = p->header->ops;
        for (uint32_t local = 0; local < nops;) {
            uint32_t idx = base + local;
            if ((idx & 31u) == 0u && local + 32u <= nops) {
                uint32_t w = idx >> 5;
                uint32_t mask = ctx->elig_bits[w] & ~tried[w];
                if (exclude)
                    mask &= ~exclude[w];
                if (!mask) {
                    local += 32u;
                    continue;
                }
            }
            if (rbm_get(ctx->elig_bits, idx) && !rbm_get(tried, idx) &&
                (!exclude || !rbm_get(exclude, idx))) {
                uint32_t sz = p->ops[local].p[1];
                if (sz > best_sz) {
                    best_sz = sz;
                    best_g = g;
                    best_op = local;
                }
            }
            local++;
        }
    }
    *out_g = best_g;
    *out_op = best_op;
    return best_sz;
}

static uint32_t run_residency_pack(const PackCtx *ctx) {
    uint32_t forbidden[Q16_VTCM_BITMAP_WORDS];
    uint32_t avail[Q16_VTCM_BITMAP_WORDS];
    uint32_t streamed[Q16_VTCM_BITMAP_WORDS];
    uint32_t pinned_all[Q16_VTCM_BITMAP_WORDS];
    uint32_t trial_pinned[Q16_SHARE_OP_WORDS];
    uint32_t trial_tried[Q16_SHARE_OP_WORDS];
    memcpy(forbidden, ctx->base_forbidden, sizeof forbidden);
    uint32_t granules = Q16_VTCM_GRANULES;
    for (uint32_t g = 0; g < ctx->count; g++) {
        uint32_t cg = q16_completion(ctx->programs[g]) / Q16_VTCM_GRANULE;
        if (cg < granules)
            granules = cg;
    }
    uint32_t total_pinned_bytes = 0;
    for (;;) {
        memset(avail, 0, sizeof avail);
        for (uint32_t b = 0; b < granules; b++)
            if (!rbm_get(forbidden, b))
                rbm_set(avail, b);
        memset(trial_pinned, 0, ctx->total_op_words * sizeof(uint32_t));
        memset(pinned_all, 0, sizeof pinned_all);
        total_pinned_bytes = 0;
        uint32_t used_vtcm = 0;
        if (ctx->out_res) {
            for (uint32_t g = 0; g < ctx->count; g++) {
                Q16Residency *r = &ctx->out_res[g];
                const Q16Header *h = ctx->programs[g]->header;
                memset(r->op_pinned, 0, r->op_words * sizeof(uint32_t));
                memset(r->pinned_blocks, 0, sizeof r->pinned_blocks);
                r->pinned_ops = 0;
                r->inplace_ops = 0;
                r->relocated_ops = 0;
                r->pinned_bytes = 0;
                r->vtcm_bytes = 0;
                r->staged = 0;
                if (r->tensor_offset)
                    for (uint32_t t = 0; t < h->tensors; t++)
                        r->tensor_offset[t] = ctx->programs[g]->tensors[t].offset;
            }
        }
        /* Pass 1: Keep largest-first Q16_COPY targets in-place when their original blocks are free. */
        memset(trial_tried, 0, ctx->total_op_words * sizeof(uint32_t));
        for (;;) {
            uint32_t g = 0, op = 0;
            uint32_t sz = find_largest_candidate(ctx, trial_tried, NULL, 0, &g, &op);
            if (!sz)
                break;
            rbm_set(trial_tried, ctx->op_base[g] + op);
            const Q16Program *p = ctx->programs[g];
            const Q16Op *o = &p->ops[op];
            uint32_t off = p->tensors[o->out].offset;
            uint32_t b0 = off / Q16_VTCM_GRANULE;
            uint32_t b1 = (uint32_t)(((uint64_t)off + sz + Q16_VTCM_GRANULE - 1u) / Q16_VTCM_GRANULE);
            uint32_t nb = b1 - b0;
            if (ctx->budget_bytes && (uint64_t)used_vtcm + (uint64_t)nb * Q16_VTCM_GRANULE > ctx->budget_bytes)
                continue;
            int fits = 1;
            for (uint32_t b = b0; b < b1; b++)
                if (!rbm_get(avail, b)) {
                    fits = 0;
                    break;
                }
            if (!fits)
                continue;
            for (uint32_t b = b0; b < b1; b++) {
                rbm_clr(avail, b);
                rbm_set(pinned_all, b);
            }
            rbm_set(trial_pinned, ctx->op_base[g] + op);
            used_vtcm += nb * Q16_VTCM_GRANULE;
            total_pinned_bytes += sz;
            if (ctx->out_res) {
                Q16Residency *r = &ctx->out_res[g];
                for (uint32_t b = b0; b < b1; b++)
                    rbm_set(r->pinned_blocks, b);
                rbm_set(r->op_pinned, op);
                r->pinned_ops++;
                r->inplace_ops++;
                r->pinned_bytes += sz;
                r->vtcm_bytes += nb * Q16_VTCM_GRANULE;
            }
        }
        /* Pass 2: Relocate remaining largest-first Q16_COPY targets into best-fit contiguous free blocks. */
        memset(trial_tried, 0, ctx->total_op_words * sizeof(uint32_t));
        for (;;) {
            uint32_t g = 0, op = 0;
            uint32_t sz = find_largest_candidate(ctx, trial_tried, trial_pinned, 1, &g, &op);
            if (!sz)
                break;
            rbm_set(trial_tried, ctx->op_base[g] + op);
            uint32_t nb = (sz + Q16_VTCM_GRANULE - 1u) / Q16_VTCM_GRANULE;
            if (ctx->budget_bytes && (uint64_t)used_vtcm + (uint64_t)nb * Q16_VTCM_GRANULE > ctx->budget_bytes)
                continue;
            uint32_t b0 = find_best_fit_run(avail, nb, granules);
            if (b0 == Q16P_NONE)
                continue;
            for (uint32_t b = b0; b < b0 + nb; b++) {
                rbm_clr(avail, b);
                rbm_set(pinned_all, b);
            }
            rbm_set(trial_pinned, ctx->op_base[g] + op);
            used_vtcm += nb * Q16_VTCM_GRANULE;
            total_pinned_bytes += sz;
            if (ctx->out_res) {
                Q16Residency *r = &ctx->out_res[g];
                for (uint32_t b = b0; b < b0 + nb; b++)
                    rbm_set(r->pinned_blocks, b);
                rbm_set(r->op_pinned, op);
                r->tensor_offset[ctx->programs[g]->ops[op].out] = b0 * Q16_VTCM_GRANULE;
                r->pinned_ops++;
                r->relocated_ops++;
                r->pinned_bytes += sz;
                r->vtcm_bytes += nb * Q16_VTCM_GRANULE;
            }
        }
        /* Check whether any unpinned (streamed) Q16_COPY overwrites a pinned block. */
        memset(streamed, 0, sizeof streamed);
        for (uint32_t g = 0; g < ctx->count; g++) {
            const Q16Program *p = ctx->programs[g];
            for (uint32_t op = 0; op < p->header->ops; op++) {
                const Q16Op *o = &p->ops[op];
                if (o->kind == Q16_COPY && p->tensors[o->out].direct == 1u &&
                    !rbm_get(trial_pinned, ctx->op_base[g] + op))
                    mark_vtcm_span(streamed, p->tensors[o->out].offset, o->p[1], q16_completion(p));
            }
        }
        if (!vtcm_blocks_overlap(pinned_all, streamed))
            break;
        for (uint32_t w = 0; w < Q16_VTCM_BITMAP_WORDS; w++)
            forbidden[w] |= streamed[w];
    }
    return total_pinned_bytes;
}

static void populate_write_blocks(const Q16Program *p, const uint32_t *noncopy, Q16Residency *r) {
    memcpy(r->write_blocks, noncopy, sizeof r->write_blocks);
    for (uint32_t op = 0; op < p->header->ops; op++) {
        const Q16Op *o = &p->ops[op];
        if (o->kind == Q16_COPY && p->tensors[o->out].direct == 1u && !q16_residency_op_pinned(r, op))
            mark_vtcm_span(r->write_blocks, p->tensors[o->out].offset, o->p[1], q16_completion(p));
    }
    for (uint32_t w = 0; w < Q16_VTCM_BITMAP_WORDS; w++)
        r->write_blocks[w] |= r->pinned_blocks[w];
    r->valid = 1u;
}

void q16_residency_plan(const Q16Program *p, Q16Residency *r, uint32_t *tensor_offsets,
                        uint32_t offset_cap, uint32_t *op_bits, uint32_t op_bit_cap,
                        uint32_t budget_bytes) {
    if (!r)
        return;
    memset(r, 0, sizeof *r);
    if (!p || !p->header)
        return;
    const Q16Header *h = p->header;
    uint32_t req_words = (h->ops + 31u) / 32u;
    if (!op_bits || op_bit_cap < req_words)
        return;
    r->op_pinned = op_bits;
    r->op_words = req_words;
    r->budget_bytes = budget_bytes;
    if (tensor_offsets && offset_cap >= h->tensors) {
        r->tensor_offset = tensor_offsets;
        r->tensor_count = h->tensors;
    }
    uint32_t noncopy[Q16_VTCM_BITMAP_WORDS];
    uint32_t elig_bits[Q16_OP_BITMAP_WORDS] = {0};
    scan_program_writes(p, noncopy, elig_bits, 0u);
    PackCtx ctx = {0};
    ctx.programs = &p;
    ctx.count = 1u;
    ctx.op_base[0] = 0u;
    ctx.total_op_words = req_words;
    ctx.elig_bits = elig_bits;
    ctx.base_forbidden = noncopy;
    ctx.budget_bytes = budget_bytes;
    ctx.allow_reloc[0] = r->tensor_offset != NULL;
    ctx.out_res = r;
    run_residency_pack(&ctx);
    populate_write_blocks(p, noncopy, r);
}

int q16_residency_share(const Q16Program *const *programs, Q16Residency *res, uint32_t count) {
    if (!programs || !res || count < 2u || count > Q16_SHARE_MAX_GRAPHS)
        return 0;
    uint32_t total_ops = 0, standalone_sum = 0, standalone_max = 0;
    PackCtx ctx = {0};
    ctx.programs = programs;
    ctx.count = count;
    for (uint32_t g = 0; g < count; g++) {
        if (!programs[g] || !programs[g]->header || !res[g].valid || !res[g].op_pinned)
            return 0;
        if (res[g].budget_bytes)
            return 0;
        ctx.op_base[g] = total_ops;
        ctx.allow_reloc[g] = res[g].tensor_offset != NULL;
        total_ops += programs[g]->header->ops;
        standalone_sum += res[g].pinned_bytes;
        if (res[g].pinned_bytes > standalone_max)
            standalone_max = res[g].pinned_bytes;
    }
    if (!standalone_sum || total_ops > Q16_SHARE_OP_WORDS * 32u)
        return 0;
    ctx.total_op_words = (total_ops + 31u) / 32u;
    uint32_t union_noncopy[Q16_VTCM_BITMAP_WORDS] = {0};
    uint32_t elig_bits[Q16_SHARE_OP_WORDS] = {0};
    for (uint32_t g = 0; g < count; g++) {
        uint32_t nc[Q16_VTCM_BITMAP_WORDS];
        scan_program_writes(programs[g], nc, elig_bits, ctx.op_base[g]);
        for (uint32_t w = 0; w < Q16_VTCM_BITMAP_WORDS; w++)
            union_noncopy[w] |= nc[w];
    }
    ctx.elig_bits = elig_bits;
    ctx.base_forbidden = union_noncopy;
    ctx.out_res = NULL;
    uint32_t shared_bytes = run_residency_pack(&ctx);
    if (!shared_bytes || shared_bytes < standalone_max ||
        (uint64_t)shared_bytes * 4ull < (uint64_t)standalone_sum * 3ull)
        return 0;
    ctx.out_res = res;
    run_residency_pack(&ctx);
    for (uint32_t g = 0; g < count; g++) {
        uint32_t nc[Q16_VTCM_BITMAP_WORDS];
        uint32_t dummy[Q16_OP_BITMAP_WORDS] = {0};
        scan_program_writes(programs[g], nc, dummy, 0u);
        populate_write_blocks(programs[g], nc, &res[g]);
    }
    return 1;
}

void q16_residency_begin_run(Q16Residency *res, uint32_t count, uint32_t active) {
    if (!res || active >= count)
        return;
    const Q16Residency *act = &res[active];
    for (uint32_t i = 0; i < count; i++) {
        if (i == active || !res[i].valid || !res[i].staged)
            continue;
        if (!act->valid || vtcm_blocks_overlap(res[i].pinned_blocks, act->write_blocks))
            res[i].staged = 0u;
    }
}

void q16_residency_end_run(Q16Residency *res, uint32_t active, uint32_t error) {
    if (!res)
        return;
    if (res[active].valid && res[active].pinned_ops > 0u && !error)
        res[active].staged = 1u;
    else
        res[active].staged = 0u;
}

void q16_residency_reset_wake(Q16Residency *res, uint32_t count) {
    if (!res)
        return;
    for (uint32_t i = 0; i < count; i++)
        res[i].staged = 0u;
}
