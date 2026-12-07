/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HVX tile form (qnn16_tile.h): nearest. */
#include "qnn16_tile_priv.h"

/* Full destination blocks are distinct and lie outside the source range. */
static int nearest_disjoint(const Qnn16Tensor *x, const Qnn16Tensor *out) {
    uint32_t xmin = NONE, xmax = 0, ymin = NONE, ymax = 0;
    for (uint32_t i = 0; i < x->block_count; i++) {
        const uint32_t at = x->block_offsets[i];
        if (at == NONE)
            continue;
        if (at < xmin)
            xmin = at;
        if (at > xmax)
            xmax = at;
    }
    for (uint32_t i = 0; i < out->block_count; i++) {
        const uint32_t at = out->block_offsets[i];
        if (at == NONE)
            continue;
        if (ymin == NONE)
            ymin = at;
        else if (at < ymax || at - ymax < 2048u)
            return 0;
        ymax = at;
    }
    const uint64_t xbase = (uintptr_t)x->base, ybase = (uintptr_t)out->base;
    return xmin == NONE || ymin == NONE ||
           xbase + xmax + 2048u <= ybase + ymin || ybase + ymax + 2048u <= xbase + xmin;
}

/* Each source vector expands to four output vectors in one destination block. */
__attribute__((section(".q16_pointwise"))) static void nearest_full_pairs(
    const Qnn16Tensor *x, const Qnn16Tensor *out, uint32_t oy, uint32_t ox,
    uint32_t part, uint32_t parts) {
    const Map mx = map_of(x), mo = map_of(out);
    const uint32_t first = (ox + x->padding.w) / 2u;
    uint32_t slot = 0;
    for (uint32_t g = 0; g < out->dims.c / 32u; g++)
        for (uint32_t b = 0; b < out->dims.b; b++)
            for (uint32_t y = 0; y < out->dims.h; y += 2u) {
                PART_ROW(slot);
                const uint32_t iy = oy + y / 2u + x->padding.h;
                for (uint32_t k = 0; k < out->dims.w / 4u; k++) {
                    HVX_Vector *dst = vec(&mo, b, y, (int32_t)(2u * k), g);
                    if (!dst)
                        continue;
                    const HVX_Vector v = ld(&mx, b + x->padding.b, iy, (int32_t)(first + k), g);
                    const HVX_Vector even = Q6_Vh_vshuffe_VhVh(v, v), odd = Q6_Vh_vshuffo_VhVh(v, v);
                    dst[0] = even;
                    dst[1] = odd;
                    dst[2] = even;
                    dst[3] = odd;
                }
            }
}

/* out(b, y, x, c) = in(b, oy + y / 2, ox + x / 2, c). Output pair p (output
 * pixels 2p, 2p + 1) comes from the single input pixel ox + p, duplicated into
 * both lanes of the output pair. */
int qnn16_tile_resize_nearest(const Qnn16Tensor *x, const Qnn16Tensor *out, uint32_t oy, uint32_t ox, uint32_t part,
                              uint32_t parts) {
    uint32_t slot = 0;
    if (!blocked_any(x) || !blocked_any(out) || x->dims.b != out->dims.b || x->dims.c != out->dims.c ||
        (out->padding.w & 1u) || oy >= x->dims.h || ox >= x->dims.w || (out->dims.h - 1u) / 2u >= x->dims.h - oy ||
        (out->dims.w - 1u) / 2u >= x->dims.w - ox)
        return 0;
    if (!(out->dims.c & 31u) && !(out->dims.h & 1u) && !(out->dims.w & 3u) &&
        out->dims.h / 2u >= parts && !out->padding.h && !out->padding.w && !out->padding.b &&
        !((ox + x->padding.w) & 1u) && nearest_disjoint(x, out)) {
        nearest_full_pairs(x, out, oy, ox, part, parts);
        return 1;
    }
    const Map mx = map_of(x), mo = map_of(out);
    const uint32_t npairs = (out->dims.w + 1u) / 2u, pout = out->padding.w / 2u;
    for (uint32_t g = 0; g < (out->dims.c + 31u) / 32u; g++) {
        const HVX_VectorPred qc = channel_mask(out, g);
        for (uint32_t b = 0; b < out->dims.b; b++)
            for (uint32_t y = 0; y < out->dims.h; y++) {
                PART_ROW(slot);
                const uint32_t iy = oy + y / 2u + x->padding.h;
                for (uint32_t p = 0; p < npairs; p++) {
                    const uint32_t fx = ox + p + x->padding.w;
                    const HVX_Vector v = ld(&mx, b + x->padding.b, iy, (int32_t)(fx / 2u), g);
                    const HVX_Vector w = (fx & 1u) ? Q6_Vh_vshuffo_VhVh(v, v) : Q6_Vh_vshuffe_VhVh(v, v);
                    const uint32_t op = p + pout;
                    store_live(vec(&mo, b + out->padding.b, y + out->padding.h, (int32_t)op, g), w, lanes_of(out, op),
                               qc);
                }
            }
    }
    return 1;
}
