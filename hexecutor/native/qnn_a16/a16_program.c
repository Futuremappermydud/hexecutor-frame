/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* W8A16 Q16P structural validation (host preflight and DSP). Contracts: a16.h.
 * Fails closed: every tensor id, dtype, storage shape and table is checked
 * before any exec reads it. */
#include "a16.h"
#include "../qnn16/qnn16_ext.h"

static uint64_t a16_elems(Qnn16Shape s) { return (uint64_t)s.b * s.h * s.w * s.c; }
static uint32_t a16_align128(uint64_t n) { return (uint32_t)((n + 127u) & ~(uint64_t)127u); }
static uint32_t a16_clamp32(uint64_t n) { return n > 0xffffffffu ? 0xffffffffu : (uint32_t)n; }
static int a16_tensor_ok(const Q16Program *p, uint32_t id) { return id < p->header->tensors; }
static int a16_block_ok(const Q16Program *p, uint32_t off) {
    return !(off & 2047u) && off <= (p->header->vtcm_bytes - 2048u) - 2048u;
}

/* A tensor the handlers may address: non-empty dims inside full (with padding),
 * a direct tensor covering its full extent, or a Crouton table of the right size
 * whose words are NONE or VTCM blocks. */
static int a16_fits(const Q16Program *p, uint32_t id) {
    if (!a16_tensor_ok(p, id))
        return 0;
    const Q16Tensor *t = &p->tensors[id];
    Qnn16Shape d = t->dims, f = t->full, pd = t->padding;
    if (!d.b || !d.h || !d.w || !d.c)
        return 0;
    if (pd.b + d.b > f.b || pd.h + d.h > f.h || pd.w + d.w > f.w || pd.c + d.c > f.c)
        return 0;
    if (t->direct)
        return (uint64_t)t->bytes >= a16_elems(f) * q16x_esize(t->dtype);
    uint64_t blocks = (uint64_t)f.b * ((f.h + 7u) / 8u) * ((f.w + 3u) / 4u) * ((f.c + 31u) / 32u);
    if (t->block_count != blocks || t->block_first > p->header->words ||
        t->block_count > p->header->words - t->block_first)
        return 0;
    for (uint32_t i = 0; i < t->block_count; i++) {
        uint32_t off = p->words[t->block_first + i];
        if (off != Q16P_NONE && !a16_block_ok(p, off))
            return 0;
    }
    return 1;
}

static int a16_u16_crouton(const Q16Program *p, uint32_t id) {
    return a16_fits(p, id) && p->tensors[id].dtype == Q16_U16 && !p->tensors[id].direct;
}
static int a16_u16_direct(const Q16Program *p, uint32_t id) {
    return a16_fits(p, id) && p->tensors[id].dtype == Q16_U16 && p->tensors[id].direct;
}
static int a16_raw_direct(const Q16Program *p, uint32_t id) {
    return a16_tensor_ok(p, id) && p->tensors[id].dtype == Q16_RAW && p->tensors[id].direct &&
           p->tensors[id].bytes > 0;
}
static int a16_same(Qnn16Shape a, Qnn16Shape b) { return a.b == b.b && a.h == b.h && a.w == b.w && a.c == b.c; }

static int a16_conv_ok(const Q16Program *p, const Q16Op *o) {
    if (!a16_tensor_ok(p, o->x) || !a16_tensor_ok(p, o->out))
        return 0;
    uint32_t kernel = o->p[0], stride = o->p[1], ci = o->p[2], co = o->p[3];
    int geometry = (kernel == 1u && stride == 1u) || (kernel == 3u && (stride == 1u || stride == 2u));
    if (!geometry || !ci || ci % 32u || !co || co % 32u || o->p[4] > UINT16_MAX)
        return 0;
    if (!a16_u16_crouton(p, o->x) || !a16_u16_crouton(p, o->out) ||
        !a16_raw_direct(p, o->y) || !a16_raw_direct(p, o->z))
        return 0;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    const Q16Tensor *w = &p->tensors[o->y], *fi = &p->tensors[o->z];
    uint32_t cx = stride == 2u ? 4u * ci : ci; /* s2: x is the Q16_S2D output */
    if (x->dims.b != 1u || out->dims.b != 1u || x->dims.c > cx || out->dims.c > co)
        return 0;
    uint32_t h = x->dims.h, wd = x->dims.w, oh = out->dims.h, ow = out->dims.w;
    if (kernel == 1u) {
        if (oh > h || ow > wd)
            return 0;
    } else if (stride == 1u) {
        if (h < 2u || wd < 2u || oh + 2u > h || ow + 2u > wd)
            return 0;
    } else {
        if (oh + 1u > h || ow + 1u > wd)
            return 0;
    }
    uint64_t taps = kernel == 1u ? 1u : 9u;
    if ((uint64_t)w->bytes < taps * ci * co || (uint64_t)fi->bytes < (uint64_t)(co / 32u) * 128u * 4u)
        return 0;
    /* p[5]/p[6]: optional HMX staging blocks (word index, count), each a VTCM block. */
    if (!o->p[6])
        return 1;
    if (o->p[5] > p->header->words || o->p[6] > p->header->words - o->p[5])
        return 0;
    for (uint32_t i = 0; i < o->p[6]; i++)
        if (!a16_block_ok(p, p->words[o->p[5] + i]))
            return 0;
    return 1;
}

static int a16_mul_ew_ok(const Q16Program *p, const Q16Op *o) {
    if (!a16_tensor_ok(p, o->x) || !a16_tensor_ok(p, o->y) || !a16_tensor_ok(p, o->out))
        return 0;
    const Q16Tensor *x = &p->tensors[o->x], *y = &p->tensors[o->y], *out = &p->tensors[o->out];
    int direct = x->direct != 0;
    if ((y->direct != 0) != direct || (out->direct != 0) != direct)
        return 0;
    if (!a16_same(x->dims, y->dims) || !a16_same(x->dims, out->dims))
        return 0;
    if (!(direct ? a16_u16_direct(p, o->x) && a16_u16_direct(p, o->y) && a16_u16_direct(p, o->out)
                 : a16_u16_crouton(p, o->x) && a16_u16_crouton(p, o->y) && a16_u16_crouton(p, o->out)))
        return 0;
    return o->p[0] != 0 && o->p[0] <= 0x01000000u && o->p[1] <= UINT16_MAX && o->p[2] <= UINT16_MAX;
}

static int a16_input_pad_ok(const Q16Program *p, const Q16Op *o) {
    if (o->p[0] >= p->header->inputs || !a16_u16_direct(p, o->out))
        return 0;
    const Q16Tensor *out = &p->tensors[o->out];
    const Q16Io *io = &p->io[o->p[0]];
    uint32_t bits = o->p[4];
    if (!io->dims.b || !io->dims.h || !io->dims.w || !io->dims.c)
        return 0;
    if (out->dims.c != io->dims.c || o->p[3] > io->dims.b || out->dims.b > io->dims.b - o->p[3])
        return 0;
    return bits >= 0x00800000u && bits < 0x7f800000u && o->p[5] <= UINT16_MAX;
}

int q16_a16_op_ok(const Q16Program *p, const Q16Op *o) {
    switch (o->kind) {
    case Q16_CONV_U16:
        return a16_conv_ok(p, o);
    case Q16_MUL_EW_U16:
        return a16_mul_ew_ok(p, o);
    case Q16_INPUT_PAD_U16:
        return a16_input_pad_ok(p, o);
    default:
        return 0;
    }
}

uint32_t q16_a16_scratch(const Q16Program *p, const Q16Op *o) {
    if (o->kind != Q16_CONV_U16 || !a16_tensor_ok(p, o->x) || !a16_tensor_ok(p, o->out))
        return 0;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    uint64_t taps = o->p[0] == 1u ? 1u : 9u, ci = o->p[2], n = out->dims.c;
    uint64_t cx = o->p[1] == 2u ? 4u * ci : ci;
    /* gathered input [H][W][CX] uint16, unpacked weights [N][taps][Ci] int8, per-channel decode */
    uint64_t bytes = a16_align128((uint64_t)x->dims.h * x->dims.w * cx * 2u) +
                     a16_align128(n * taps * ci) + a16_align128(n * 3u * 8u);
    return a16_clamp32(bytes);
}
