/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX form of CONV_U16 (operands and geometry in a16.h).
 *
 * The leaf (a16_hmx.S) is QNN's own u16 x int8 sequence, so the outputs are QNN's: on the
 * V75 ISS it matched the QAIRT x86 conv outputs bit for bit, where conv_u16() in a16_exec.c
 * (the fitted portable formula) is within one code on ~0.2% of outputs.
 *
 * One spatial tile is one u16 output block, 8 rows x 4 pixels: for every output channel
 * group n the HMX accumulates K = taps * input groups activation tiles against QNN's weight
 * tiles and converts with the group's Fi tables. Activation tiles are the input windows,
 * staged by the workers into dead VTCM blocks (p[5] word index, p[6] count, assigned by
 * hexecutor/offline/qnn16_scratch.py). Per spatial tile the staging list holds K activation
 * blocks then NB temporary output blocks, which take the groups whose output block is not
 * wholly logical. A count below the whole op's need runs the spatial tiles in chunks.
 *
 * u16 Crouton block rows are two pixel pairs (128 bytes each, halfword lane c*2 + pixel&1),
 * so a window starting at an odd column interleaves the odd pixels of one pair with the even
 * pixels of the next (vshuffo). Absent blocks and pixels outside the grid read 0, as in the
 * portable path; they only reach output lanes outside the logical output, which are never
 * stored (in-range outputs read in-range inputs, a16.h).
 * Returns 0 (portable fallback) for any layout or scratch this form does not take. */
#include "a16.h"
#include "../qnn16/qnn16_ext.h"
#include <string.h>

typedef struct {
    uint8_t *const *a; /* K activation tiles */
    const uint8_t *w; /* packed weight tiles */
    const uint8_t *fi; /* NB Fi tables, 512 bytes each */
    uint8_t *const *c; /* NB output tiles */
    uint32_t k, nb, w_pair_step, w_group_step;
} A16ConvTile;
void a16_conv_tile(const A16ConvTile *); /* a16_hmx.S */

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

typedef struct {
    Q16Exec *e;
    uint32_t tw, per, K, taps, kernel, group_step, first, count;
    int32_t ph, pw;
    uint32_t dy[9], dx[9], cgo[9], tap_of[9], tile_of[9];
    uint8_t *const *slots;
    /* Input block grid: table, full extent, block columns, channel groups, padding. */
    const uint32_t *xblocks;
    int32_t xph, xpw, xfh, xfw;
    uint32_t xnw, xnc, xpc;
} StageJob;

/* Row fy & 7 of the block holding full column fx, channel group cg; NULL when the row or
 * column is outside the input grid or the block is absent. */
static const HVX_Vector *block_row(const StageJob *j, int32_t fy, int32_t fx, uint32_t cg) {
    if (fy < 0 || fy >= j->xfh || fx < 0 || fx >= j->xfw)
        return 0;
    const uint32_t off = j->xblocks[((uint32_t)fy / 8u * j->xnw + (uint32_t)fx / 4u) * j->xnc + cg + j->xpc];
    return off == Q16P_NONE ? 0 : (const HVX_Vector *)(j->e->vtcm + off + ((uint32_t)fy & 7u) * 256u);
}

/* Pixel pair (a.px1, b.px0): halfword 2c takes a[2c+1], 2c+1 takes b[2c]. */
static inline HVX_Vector mix(HVX_Vector a, HVX_Vector b) {
    return Q6_Vh_vshuffo_VhVh(Q6_V_vror_VR(b, 126), a);
}

/* Window of 4 pixels starting s (0..5) pixels into the pair sequence P (P[0..2+s/2] valid). */
static inline void window(const HVX_Vector *P, uint32_t s, HVX_Vector *v0, HVX_Vector *v1) {
    const uint32_t i = s >> 1;
    if (!(s & 1u)) {
        *v0 = P[i];
        *v1 = P[i + 1];
    } else {
        *v0 = mix(P[i], P[i + 1]);
        *v1 = mix(P[i + 1], P[i + 2]);
    }
}

/* Pairs of up to three consecutive blocks from block column c0 (zeros where absent). */
static inline void load_pairs(const StageJob *j, int32_t fy, int32_t c0, uint32_t cg, uint32_t blocks,
                              HVX_Vector *P) {
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t b = 0; b < blocks; b++) {
        const HVX_Vector *r = block_row(j, fy, c0 + 4 * (int32_t)b, cg);
        P[2 * b] = r ? r[0] : z;
        P[2 * b + 1] = r ? r[1] : z;
    }
}

static void stage_tile(const StageJob *j, uint32_t i) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    HVX_Vector P[6];
    for (uint32_t pr = 0; pr < j->K; pr++) {
        const uint32_t kb = pr / j->taps, tap = j->kernel == 1u ? 0u : j->tap_of[pr % j->taps];
        const uint32_t cg = kb * j->group_step + j->cgo[tap];
        uint8_t *dst = j->slots[i * j->per + pr];
        const int32_t fx0 = 4 * bx - j->pw + (int32_t)j->dx[tap] + j->xpw;
        const int32_t c0 = fx0 & ~3; /* floor to the block column, also for negative fx0 */
        const uint32_t s = (uint32_t)fx0 & 3u;
        for (uint32_t r = 0; r < 8u; r++) {
            const int32_t fy = 8 * by + (int32_t)r - j->ph + (int32_t)j->dy[tap] + j->xph;
            load_pairs(j, fy, c0, cg, s ? 2u : 1u, P);
            HVX_Vector *d = (HVX_Vector *)(dst + r * 256u);
            window(P, s, &d[0], &d[1]);
        }
    }
}

static inline void stage_s1_column(uint8_t *const *dst, uint32_t kx, int32_t r, int32_t lo, int32_t hi,
                                   HVX_Vector a, HVX_Vector b) {
    for (int32_t ky = lo; ky <= hi; ky++) {
        HVX_Vector *row = (HVX_Vector *)(dst[ky * 3 + kx] + (uint32_t)(r - ky) * 256u);
        row[0] = a;
        row[1] = b;
    }
}

/* The fixed row bounds let the compiler specialize the three-tap store loop. */
static inline __attribute__((always_inline)) void
stage_s1_right3_rows(const HVX_Vector **source, HVX_Vector **dest, uint32_t first, uint32_t last, uint32_t row,
                     uint32_t first_ky, uint32_t last_ky, int skip_center) {
    const HVX_Vector *a = source[0], *b = source[1], *c = source[2];
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t r = first; r < last; r++, row++) {
        const HVX_Vector x0 = a ? a[2u * r + 1u] : zero;
        const HVX_Vector x1 = b ? b[2u * r] : zero, x2 = b ? b[2u * r + 1u] : zero;
        const HVX_Vector x3 = c ? c[2u * r] : zero;
        const HVX_Vector left = mix(x0, x1), middle = mix(x1, x2), right = mix(x2, x3);
        for (uint32_t ky = first_ky; ky <= last_ky; ky++) {
            HVX_Vector **dst = dest + ky * 3u;
            const uint32_t idx = 2u * (row - ky);
            dst[0][idx] = left;
            dst[0][idx + 1u] = middle;
            if (!(skip_center && ky == 1u)) {
                dst[1][idx] = x1;
                dst[1][idx + 1u] = x2;
            }
            dst[2][idx] = middle;
            dst[2][idx + 1u] = right;
        }
    }
}

/* Resolve the spatial part of the source block lookup once per tile. */
static const uint32_t *stage_s1_block_run(const StageJob *j, int32_t y, int32_t x) {
    if (y < 0 || y >= j->xfh || x < 0 || x >= j->xfw)
        return NULL;
    return j->xblocks + (((uint32_t)y / 8u * j->xnw + (uint32_t)x / 4u) * j->xnc + j->xpc);
}

static inline const HVX_Vector *stage_s1_group_base(const StageJob *j, const uint32_t *run, uint32_t group) {
    const uint32_t off = run ? run[group] : Q16P_NONE;
    return off == Q16P_NONE ? NULL : (const HVX_Vector *)(j->e->vtcm + off);
}

/* Source column 3 contributes one pair from its block, two from the
 * next block, and one from the third. At row 7 the ten rows split 1/8/1. */
static void stage_tile_s1_right3(const StageJob *j, uint8_t *const *slot, int32_t y, int32_t x,
                                uint32_t begin, uint32_t end) {
    const uint32_t *blocks[3][3];
    for (uint32_t by = 0; by < 3u; by++)
        for (uint32_t bx = 0; bx < 3u; bx++)
            blocks[by][bx] = stage_s1_block_run(j, y + 8 * (int32_t)by, x + 4 * (int32_t)bx);
    for (uint32_t kb = begin; kb < end; kb++) {
        HVX_Vector *dest[9];
        for (uint32_t tap = 0; tap < 9u; tap++)
            dest[tap] = (HVX_Vector *)slot[kb * 9u + j->tile_of[tap]];
        const HVX_Vector *source[3];
        for (uint32_t c = 0; c < 3u; c++)
            source[c] = stage_s1_group_base(j, blocks[0][c], kb);
        stage_s1_right3_rows(source, dest, 7, 8, 0, 0, 0, 0);
        for (uint32_t c = 0; c < 3u; c++)
            source[c] = stage_s1_group_base(j, blocks[1][c], kb);
        const int skip_center = source[1] != NULL && dest[4] == source[1];
        if (skip_center) {
            stage_s1_right3_rows(source, dest, 0, 1, 1, 0, 1, 1);
            stage_s1_right3_rows(source, dest, 1, 7, 2, 0, 2, 1);
            stage_s1_right3_rows(source, dest, 7, 8, 8, 1, 2, 1);
        } else {
            stage_s1_right3_rows(source, dest, 0, 1, 1, 0, 1, 0);
            stage_s1_right3_rows(source, dest, 1, 7, 2, 0, 2, 0);
            stage_s1_right3_rows(source, dest, 7, 8, 8, 1, 2, 0);
        }
        for (uint32_t c = 0; c < 3u; c++)
            source[c] = stage_s1_group_base(j, blocks[2][c], kb);
        stage_s1_right3_rows(source, dest, 0, 1, 9, 2, 2, 0);
    }
}

/* Input row R feeds staged row R - ky. Load each source row once per input group and
 * reuse its three column shifts across vertical taps. */
static void stage_tile_s1(const StageJob *j, uint32_t i, uint32_t begin, uint32_t end) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    const int32_t fx_base = 4 * bx - j->pw + j->xpw;
    const int32_t c0 = fx_base & ~3;
    const uint32_t s0 = (uint32_t)fx_base & 3u;
    uint8_t *const *slot = j->slots + i * j->per;
    const int32_t fy = 8 * by - j->ph + j->xph;
    if (s0 == 3u && (fy & 7) == 7 && !(j->xfh & 7)) {
        stage_tile_s1_right3(j, slot, fy - 7, c0, begin, end);
        return;
    }
    for (uint32_t kb = begin; kb < end; kb++) {
        uint8_t *dst[9]; /* by tap t = ky * 3 + kx */
        for (uint32_t tp = 0; tp < 9u; tp++)
            dst[tp] = slot[kb * 9u + j->tile_of[tp]];
        const HVX_Vector zero = Q6_V_vzero();
        /* The same block addresses serve every row until the next tile row. */
        for (int32_t R = 0; R < 10;) {
            const int32_t base_y = (fy + R) & ~7;
            const int32_t stop = base_y + 8 - fy < 10 ? base_y + 8 - fy : 10;
            const HVX_Vector *a = block_row(j, base_y, c0, kb);
            const HVX_Vector *b = block_row(j, base_y, c0 + 4, kb);
            const HVX_Vector *c = s0 == 3u ? block_row(j, base_y, c0 + 8, kb) : 0;
            for (; R < stop; R++) {
                const int lo_ky = R > 7 ? R - 7 : 0, hi_ky = R < 2 ? R : 2;
                const uint32_t index = (uint32_t)(fy + R) % 8u * 2u;
                const int live = fy + R < j->xfh;
                HVX_Vector a0 = a && live ? a[index] : zero, a1 = a && live ? a[index + 1u] : zero;
                HVX_Vector b0 = b && live ? b[index] : zero, b1 = b && live ? b[index + 1u] : zero;
                if (s0 & 2u) {
                    a0 = a1;
                    a1 = b0;
                    b0 = b1;
                    b1 = c && live ? c[index] : zero;
                }
                /* The middle pair is shared by both odd-column windows. Keep
                 * the source pairs in vectors instead of indexing an array. */
                const HVX_Vector left = mix(a0, a1), middle = mix(a1, b0);
                if (s0 & 1u) {
                    stage_s1_column(dst, 0, R, lo_ky, hi_ky, left, middle);
                    stage_s1_column(dst, 1, R, lo_ky, hi_ky, a1, b0);
                    stage_s1_column(dst, 2, R, lo_ky, hi_ky, middle, mix(b0, b1));
                } else {
                    stage_s1_column(dst, 0, R, lo_ky, hi_ky, a0, a1);
                    stage_s1_column(dst, 1, R, lo_ky, hi_ky, left, middle);
                    stage_s1_column(dst, 2, R, lo_ky, hi_ky, a1, b0);
                }
            }
        }
    }
}

/* Stage both horizontal windows of one space-to-depth phase together.
 * The first two phases also supply the taps one row below. */
static inline __attribute__((always_inline)) void
stage_s2_phase(const StageJob *j, int32_t y, int32_t x, uint32_t group, HVX_Vector *left, HVX_Vector *right,
               HVX_Vector *left_below, HVX_Vector *right_below) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector *a = block_row(j, y, x, group), *b = block_row(j, y, x + 4, group);
    for (uint32_t row = 0; row < 8u + (right_below != NULL); row++) {
        if (row == 8u) {
            a = block_row(j, y + 8, x, group);
            b = block_row(j, y + 8, x + 4, group);
        }
        const uint32_t r = (row & 7u) * 2u;
        const HVX_Vector a0 = a ? a[r] : zero, a1 = a ? a[r + 1u] : zero, b0 = b ? b[r] : zero;
        const HVX_Vector p0 = mix(a0, a1), p1 = mix(a1, b0);
        if (row < 8u) {
            if (left) {
                left[r] = a0;
                left[r + 1u] = a1;
            }
            right[r] = p0;
            right[r + 1u] = p1;
        }
        if (right_below && row > 0) {
            if (left_below) {
                left_below[2u * (row - 1u)] = a0;
                left_below[2u * (row - 1u) + 1u] = a1;
            }
            right_below[2u * (row - 1u)] = p0;
            right_below[2u * (row - 1u) + 1u] = p1;
        }
    }
}

static void stage_tile_s2(const StageJob *j, uint32_t i, uint32_t begin, uint32_t end) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    const int32_t y = 8 * by, x = 4 * bx;
    for (uint32_t kb = begin; kb < end; kb++) {
        uint8_t *const *slot = j->slots + i * j->per + 9u * kb;
        HVX_Vector *dst[9];
        for (uint32_t tap = 0; tap < 9u; tap++)
            dst[tap] = (HVX_Vector *)slot[j->tile_of[tap]];
        const HVX_Vector *b0 = block_row(j, y, x, 4u * kb);
        const HVX_Vector *b2 = block_row(j, y, x, 4u * kb + 2u);
        stage_s2_phase(j, y, x, 4u * kb, b0 && dst[0] == b0 ? NULL : dst[0], dst[2], dst[6], dst[8]);
        stage_s2_phase(j, y, x, 4u * kb + 1u, NULL, dst[1], NULL, dst[7]);
        stage_s2_phase(j, y, x, 4u * kb + 2u, b2 && dst[3] == b2 ? NULL : dst[3], dst[5], NULL, NULL);
        stage_s2_phase(j, y, x, 4u * kb + 3u, NULL, dst[4], NULL, NULL);
    }
}

static inline __attribute__((always_inline)) void
stage_channel_groups(const StageJob *j, int stride2, uint32_t groups, uint32_t start, uint32_t stop) {
    while (start < stop) {
        const uint32_t tile = start / groups, group = start % groups;
        const uint32_t avail = groups - group;
        const uint32_t count = stop - start < avail ? stop - start : avail;
        if (stride2)
            stage_tile_s2(j, tile, group, group + count);
        else
            stage_tile_s1(j, tile, group, group + count);
        start += count;
    }
}

static void stage_task(void *ctx, uint32_t part, uint32_t parts) {
    const StageJob *j = (const StageJob *)ctx;
    const int stride2 = j->group_step == 4u && j->xph == j->ph && j->xpw == j->pw && !(j->xfh & 7);
    if (j->kernel == 3u && (stride2 || j->group_step == 1u)) {
        /* Keep the nine windows of a channel group together for shared loads.
         * Split groups across parts when the spatial tiles alone are uneven. */
        const uint32_t groups = j->K / 9u, items = j->count * groups;
        const uint32_t start = items * part / parts;
        const uint32_t stop = items * (part + 1u) / parts;
        stage_channel_groups(j, stride2, groups, start, stop);
        return;
    }
    for (uint32_t i = part; i < j->count; i += parts)
        stage_tile(j, i);
}

/* Output block (by, bx, group n) is wholly logical: written by the HMX directly. */
static int whole_block(Qnn16Shape Y, Qnn16Shape Yp, uint32_t by, uint32_t bx, uint32_t n) {
    return 8u * by >= Yp.h && 8u * by + 8u <= Yp.h + Y.h && 4u * bx >= Yp.w && 4u * bx + 4u <= Yp.w + Y.w &&
           32u * n + 32u <= Y.c;
}

/* Store the logical lanes of a temporary u16 block: rows r0 .. r0 + H and pixels c0 .. c0 + W
 * (block coordinates), channels [0, nch). One predicate per pixel pair. */
static void copy_logical(const uint8_t *src, uint8_t *dst, int32_t r0, int32_t c0, uint32_t H, uint32_t W,
                         uint32_t nch) {
#define CL(a, m) ((uint32_t)((a) < 0 ? 0 : (a) > (m) ? (m) : (a)))
    const uint32_t R0 = CL(r0, 8), R1 = CL(r0 + (int32_t)H, 8), C0 = CL(c0, 4), C1 = CL(c0 + (int32_t)W, 4);
#undef CL
    if (R0 >= R1 || C0 >= C1 || !nch)
        return;
    /* Pure HVX predicates (DDR is L1 write-back and HVX bypasses L1: no scalar-built masks). */
    const HVX_VectorPred qch = Q6_Q_vsetq2_R((int)(nch * 4u));
    const HVX_VectorPred qe = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x00000101);
    const HVX_VectorPred qo = Q6_Q_vand_VR(Q6_V_vsplat_R(0x01010101), 0x01010000);
    HVX_VectorPred qp[2];
    int livep[2];
    for (uint32_t pr = 0; pr < 2u; pr++) {
        const int v0 = 2u * pr >= C0 && 2u * pr < C1, v1 = 2u * pr + 1u >= C0 && 2u * pr + 1u < C1;
        livep[pr] = v0 || v1;
        qp[pr] = Q6_Q_and_QQ(qch, v0 && v1 ? Q6_Q_or_QQ(qe, qo) : v0 ? qe : qo);
    }
    const HVX_VectorPred q0 = qp[0], q1 = qp[1];
    const int live0 = livep[0], live1 = livep[1];
    for (uint32_t r = R0; r < R1; r++) {
        const HVX_Vector *s = (const HVX_Vector *)(src + r * 256u);
        if (live0)
            Q6_vmem_QRIV(q0, dst + r * 256u, s[0]);
        if (live1)
            Q6_vmem_QRIV(q1, dst + r * 256u + 128u, s[1]);
    }
}

/* The output geometry and VTCM placement of a single-chunk convolution
 * are immutable after opening the program. Record the pointers and copy list. */
int q16_conv_tile_plan(const Q16Program *p, const Q16Op *o, uint32_t bw, uint8_t *vtcm, Q16ConvTilePlan *plan,
                     uint8_t **slots, uint32_t capacity, uint16_t *partial, uint32_t partial_capacity,
                     uint32_t *used_slots) {
    const uint32_t k = o->p[0];
    if ((k != 3u && k != 1u) || !o->p[6])
        return 0;
    const Q16Tensor *in = &p->tensors[o->x];
    const Q16Tensor *out = &p->tensors[o->out];
    if (out->direct || out->full.b != 1u || out->padding.c)
        return 0;
    const uint32_t K = o->p[2] / 32u * (k == 1u ? 1u : 9u), NB = o->p[3] / 32u, per = K + NB;
    const uint32_t tw = (out->full.w + bw - 1u) / bw, th = (out->full.h + 7u) / 8u, tiles = th * tw;
    const uint64_t need = (uint64_t)tiles * (per + NB);
    if (!K || !NB || !tiles || tiles > o->p[6] / per || out->block_count != (uint64_t)tiles * NB ||
        out->block_count > 65536u || need > capacity)
        return 0;
    const uint32_t inc = (in->full.c + 31u) / 32u, ipc = in->padding.c / 32u;
    const uint32_t *input = NULL;
    if (k == 1u) {
        if (in->direct || in->full.h != out->full.h || in->full.w != out->full.w ||
            in->padding.h != out->padding.h || in->padding.w != out->padding.w ||
            (in->padding.c & 31u) || ipc + K > inc || in->block_count != (uint64_t)tiles * inc)
            return 0;
        input = p->words + in->block_first;
        for (uint32_t i = 0; i < in->block_count; i++)
            if (input[i] == Q16P_NONE)
                return 0;
    }
    uint8_t **C = slots + tiles * per;
    for (uint32_t i = 0; i < tiles * per; i++)
        slots[i] = vtcm + p->words[o->p[5] + i];
    if (k == 1u)
        for (uint32_t i = 0; i < tiles; i++)
            for (uint32_t n = 0; n < K; n++)
                slots[i * per + n] = vtcm + input[i * inc + ipc + n];
    uint32_t count = 0;
    const uint32_t *offsets = p->words + out->block_first;
    for (uint32_t i = 0; i < tiles; i++) {
        const uint32_t by = i / tw, bx = i % tw;
        for (uint32_t n = 0; n < NB; n++) {
            const uint32_t at = i * NB + n, off = offsets[at];
            const int direct = off != Q16P_NONE && by * 8u >= out->padding.h &&
                               by * 8u + 8u <= out->padding.h + out->dims.h && bx * bw >= out->padding.w &&
                               bx * bw + bw <= out->padding.w + out->dims.w && 32u * n + 32u <= out->dims.c;
            C[at] = direct ? vtcm + off : slots[i * per + K + n];
            if (!direct && off != Q16P_NONE && out->dims.c > 32u * n) {
                if (count == partial_capacity)
                    return 0;
                partial[count++] = (uint16_t)at;
            }
        }
    }
    *plan = (Q16ConvTilePlan){slots, partial, count};
    if (k == 3u && bw == 4u)
        q16_a16_bind_direct_taps(p, o, vtcm, plan);
    *used_slots = (uint32_t)need;
    return 1;
}

Q16_PW_SECTION void
q16_a16_bind_direct_taps(const Q16Program *p, const Q16Op *o, uint8_t *vtcm, Q16ConvTilePlan *plan) {
    if (o->kind != Q16_CONV_U16 || o->p[0] != 3u)
        return;
    const Q16Tensor *in = &p->tensors[o->x], *out = &p->tensors[o->out];
    if (in->direct || out->direct || (in->padding.c & 31u) || (in->full.h & 7u))
        return;
    const uint32_t s = o->p[1], groups = o->p[2] / 32u, K = groups * 9u, NB = o->p[3] / 32u, per = K + NB;
    const uint32_t tw = (out->full.w + 3u) / 4u, th = (out->full.h + 7u) / 8u, tiles = th * tw;
    const uint32_t inw = (in->full.w + 3u) / 4u, inc = (in->full.c + 31u) / 32u, ipc = in->padding.c / 32u;
    const uint32_t *xb = p->words + in->block_first;
    if (s == 1u) {
        const int32_t dx = (int32_t)in->padding.w - (int32_t)out->padding.w;
        const int32_t dy = (int32_t)in->padding.h - (int32_t)out->padding.h;
        if ((dx & 3) != 3 || (dy & 7) != 7)
            return;
        for (uint32_t t = 0; t < tiles; t++) {
            const int32_t by = (int32_t)(t / tw), bx = (int32_t)(t % tw);
            const int32_t fy1 = 8 * by + dy + 1, fx1 = ((4 * bx + dx) & ~3) + 4;
            if (fy1 < 0 || fy1 >= (int32_t)in->full.h || fx1 < 0 || fx1 >= (int32_t)in->full.w)
                continue;
            const uint32_t *run = xb + (((uint32_t)fy1 / 8u * inw + (uint32_t)fx1 / 4u) * inc + ipc);
            for (uint32_t kb = 0; kb < groups; kb++)
                if (run[kb] != Q16P_NONE)
                    plan->slots[t * per + kb * 9u + 4u] = vtcm + run[kb];
        }
    } else if (s == 2u && in->padding.h == out->padding.h && in->padding.w == out->padding.w) {
        for (uint32_t t = 0; t < tiles; t++) {
            const uint32_t by = t / tw, bx = t % tw;
            if (8u * by >= in->full.h || 4u * bx >= in->full.w)
                continue;
            const uint32_t *run = xb + ((by * inw + bx) * inc + ipc);
            for (uint32_t kb = 0; kb < groups; kb++) {
                if (run[4u * kb] != Q16P_NONE)
                    plan->slots[t * per + kb * 9u + 1u] = vtcm + run[4u * kb];
                if (run[4u * kb + 2u] != Q16P_NONE)
                    plan->slots[t * per + kb * 9u + 7u] = vtcm + run[4u * kb + 2u];
            }
        }
    }
}

static void copy_planned_output(Q16Exec *e, const Q16Tensor *out, const Q16ConvTilePlan *plan,
                                uint8_t *const *C, uint32_t tw, uint32_t nb) {
    const uint32_t *offsets = e->program->words + out->block_first;
    for (uint32_t j = 0; j < plan->partial_count; j++) {
        const uint32_t at = plan->partial[j], t = at / nb, n = at % nb;
        const uint32_t channels = out->dims.c - 32u * n;
        copy_logical(C[at], e->vtcm + offsets[at], (int32_t)out->padding.h - 8 * (int32_t)(t / tw),
                     (int32_t)out->padding.w - 4 * (int32_t)(t % tw), out->dims.h, out->dims.w,
                     channels < 32u ? channels : 32u);
    }
}

static void issue_planned_pointwise(const Q16ConvTilePlan *plan, const uint8_t *weights, const uint8_t *fi,
                                    uint32_t tiles, uint32_t K, uint32_t NB) {
    const uint32_t per = K + NB;
    A16ConvTile tile = {plan->slots, weights, fi, plan->slots + tiles * per, K, NB, NB * 1024u, 1024u};
    for (uint32_t i = 0; i < tiles; i++, tile.a += per, tile.c += NB)
        a16_conv_tile(&tile);
}

Q16_PW_SECTION int q16_a16_pair_ready(const Q16Program *p, const Q16Op *o) {
    if (o->kind != Q16_CONV_U16 || o->p[0] != 3u)
        return 0;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    const Q16Tensor *w = &p->tensors[o->y], *fi = &p->tensors[o->z];
    if (x->direct || out->direct || w->direct != 1u || fi->direct != 1u ||
        (w->offset & 1023u) || (fi->offset & 255u) ||
        x->full.b != 1u || x->padding.b || (x->padding.c & 31u) || out->padding.b || out->padding.c)
        return 0;
    const uint32_t tiles = ((out->full.h + 7u) / 8u) * ((out->full.w + 3u) / 4u);
    const uint32_t k = o->p[2] / 32u * 9u, nb = o->p[3] / 32u;
    if (o->p[6] / (k + nb) < tiles ||
        4u * (uint64_t)tiles * (k + 2u * nb) > q16_a16_scratch(p, o))
        return 0;
    return 1;
}

typedef struct {
    StageJob stage;
    A16ConvTile tile;
    const Q16Tensor *out;
    const Q16ConvTilePlan *plan;
} PairMember;

Q16_PW_SECTION static void pair_member(Q16Exec *e, const Q16Op *o, PairMember *member) {
    static const uint32_t s2_tile[9] = {1, 4, 0, 7, 8, 6, 3, 5, 2};
    const Q16Program *p = e->program;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    const Q16ConvTilePlan *plan = e->conv_placement[o - p->ops];
    const uint32_t tw = (out->full.w + 3u) / 4u, tiles = tw * ((out->full.h + 7u) / 8u);
    const uint32_t K = o->p[2] / 32u * 9u, NB = o->p[3] / 32u, per = K + NB, s = o->p[1];
    member->out = out;
    member->plan = plan;
    member->tile = (A16ConvTile){plan->slots, q16x_at(e, o->y), q16x_at(e, o->z), plan->slots + tiles * per,
                                 K, NB, 1024u, K * 1024u};
    StageJob *job = &member->stage;
    *job = (StageJob){.e = e, .xblocks = p->words + x->block_first, .slots = plan->slots,
                      .tw = tw, .per = per, .K = K, .taps = 9u, .kernel = 3u, .group_step = s == 2u ? 4u : 1u,
                      .ph = out->padding.h, .pw = out->padding.w, .xph = x->padding.h, .xpw = x->padding.w,
                      .xfh = x->full.h, .xfw = x->full.w, .xnw = (x->full.w + 3u) / 4u,
                      .xnc = (x->full.c + 31u) / 32u, .xpc = x->padding.c / 32u, .count = tiles};
    for (uint32_t t = 0; t < 9u; t++) {
        const uint32_t y = t / 3u, x = t % 3u;
        const uint32_t at = s == 1u ? y * 3u + 2u - x : s2_tile[t];
        job->dy[t] = s == 1u ? y : y == 2u;
        job->dx[t] = s == 1u ? x : x > 0u;
        job->cgo[t] = s == 1u ? 0u : (y % 2u) * 2u + (x == 1u);
        job->tile_of[t] = at;
        job->tap_of[at] = t;
    }
}

Q16_PW_SECTION int q16_a16_pointwise_plan_ready(const Q16Program *p, const Q16Op *o) {
    if (o->kind != Q16_CONV_U16 || o->p[0] != 1u || o->p[1] != 1u || !o->p[6])
        return 0;
    const Q16Tensor *x = &p->tensors[o->x], *out = &p->tensors[o->out];
    const Q16Tensor *w = &p->tensors[o->y], *fi = &p->tensors[o->z];
    if (x->direct || out->direct || w->direct != 1u || fi->direct != 1u ||
        (w->offset & 1023u) || (fi->offset & 255u) ||
        x->full.b != 1u || x->padding.b || (x->padding.c & 31u) || out->padding.b || out->padding.c)
        return 0;
    const uint32_t tiles = ((out->full.h + 7u) / 8u) * ((out->full.w + 3u) / 4u);
    const uint32_t k = o->p[2] / 32u, nb = o->p[3] / 32u;
    if (!tiles || !k || !nb || o->p[6] / (k + nb) < tiles ||
        4u * (uint64_t)tiles * (k + 2u * nb) > q16_a16_scratch(p, o))
        return 0;
    return 1;
}

/* A planned 1x1 member uses the same issue loop, with direct input
 * tiles and the pointwise weight order (partial outputs copy after drain). */
Q16_PW_SECTION static void pointwise_member(Q16Exec *e, const Q16Op *o, PairMember *member) {
    const Q16Program *p = e->program;
    const Q16Tensor *out = &p->tensors[o->out];
    const Q16ConvTilePlan *plan = e->conv_placement[o - p->ops];
    const uint32_t tw = (out->full.w + 3u) / 4u;
    const uint32_t K = o->p[2] / 32u, NB = o->p[3] / 32u, per = K + NB;
    const uint32_t tiles = out->block_count / NB;
    member->out = out;
    member->plan = plan;
    member->stage.tw = tw;
    member->stage.per = per;
    member->stage.count = tiles;
    member->tile = (A16ConvTile){plan->slots, q16x_at(e, o->y), q16x_at(e, o->z), plan->slots + tiles * per,
                                 K, NB, NB * 1024u, 1024u};
}

Q16_PW_SECTION static void issue_pair_member(const PairMember *m) {
    A16ConvTile t = m->tile;
    for (uint32_t i = 0; i < m->stage.count; i++, t.a += m->stage.per, t.c += t.nb)
        a16_conv_tile(&t);
}

Q16_PW_SECTION static void overlap_conv_pair(void *ctx, uint32_t part, uint32_t parts) {
    PairMember *members = ctx;
    const StageJob *j = &members[1].stage;
    const int stride2 = j->group_step == 4u && j->xph == j->ph && j->xpw == j->pw && !(j->xfh & 7);
    const uint32_t groups = j->K / 9u, items = j->count * groups;
    /* The owner can stage a small tail after it has queued the current HMX
     * work. The three other workers start their disjoint ranges at launch. */
    const uint32_t tail = items / 8u;
    if (!part)
        issue_pair_member(&members[0]);
    if (!tail || (j->group_step != 1u && !stride2)) {
        if (part)
            stage_task(&members[1].stage, part - 1u, parts - 1u);
        return;
    }
    const uint32_t front = items - tail;
    const uint32_t start = part ? front * (part - 1u) / (parts - 1u) : front;
    const uint32_t stop = part ? front * part / (parts - 1u) : items;
    stage_channel_groups(j, stride2, groups, start, stop);
}

/* Equal input geometry produces the same staged activation tile sequence.
 * A sibling can read those tiles with the original plan's pointer stride. */
Q16_PW_SECTION static int same_activations(const Q16Op *a, const PairMember *first,
                                                                       const Q16Op *b, const PairMember *second) {
    return a->p[0] == 3u && a->x == b->x && a->p[1] == b->p[1] && a->p[2] == b->p[2] &&
           first->stage.tw == second->stage.tw && first->stage.count == second->stage.count &&
           first->stage.ph == second->stage.ph && first->stage.pw == second->stage.pw;
}

Q16_PW_SECTION void q16_a16_group_run(Q16Exec *e, const Q16Op *o, uint32_t count) {
    static PairMember members[Q16_CONV_GROUP_MAX];
    for (uint32_t i = 0; i < count; i++) {
        if (o[i].p[0] == 1u)
            pointwise_member(e, o + i, members + i);
        else
            pair_member(e, o + i, members + i);
    }
    if (o[0].p[0] == 3u)
        e->parallel(stage_task, &members[0].stage);
    for (uint32_t i = 0; i + 1u < count; i++) {
        PairMember *first = members + i, *second = first + 1;
        if (o[i + 1u].p[0] == 1u) {
            issue_pair_member(first);
        } else if (o[i].p[0] == 3u && same_activations(o + i, first, o + i + 1u, second)) {
            second->tile.a = first->tile.a;
            second->stage.per = first->stage.per;
            issue_pair_member(first);
        } else {
            e->parallel(overlap_conv_pair, first);
        }
    }
    issue_pair_member(&members[count - 1u]);
    e->finish(e->vtcm + Q16P_COMPLETION_OFFSET);
    for (uint32_t i = 0; i < count; i++) {
        const PairMember *m = members + i;
        if (m->plan->partial_count)
            copy_planned_output(e, m->out, m->plan, m->tile.c, m->stage.tw, m->tile.nb);
    }
    e->matrix_ops += count;
}

static int conv_hmx(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    const Q16Tensor *T = p->tensors;
    const uint32_t k = o->p[0], s = o->p[1], ci = o->p[2], co = o->p[3], count = o->p[6];
    if (!count || !e->finish || (k != 1u && k != 3u) || (s != 1u && s != 2u) || (k == 1u && s != 1u))
        return 0;
    if (T[o->x].direct || T[o->out].direct || T[o->y].direct != 1u || T[o->z].direct != 1u ||
        (q16_tensor_vtcm_offset(e, o->y) & 1023u) || (q16_tensor_vtcm_offset(e, o->z) & 255u))
        return 0;
    const Qnn16Shape X = T[o->x].dims, Xf = T[o->x].full, Xp = T[o->x].padding;
    const Qnn16Shape Y = T[o->out].dims, Yf = T[o->out].full, Yp = T[o->out].padding;
    if (X.b != 1u || Y.b != 1u || Xf.b != 1u || Yf.b != 1u || Xp.b || Yp.b || Yp.c || (Xp.c % 32u))
        return 0;
    const uint32_t taps = k == 1u ? 1u : 9u, K = (ci / 32u) * taps, NB = co / 32u;
    if (!K || !NB || (Yf.c + 31u) / 32u != NB || Y.c > co)
        return 0;
    const uint32_t tw = (Yf.w + 3u) / 4u, th = (Yf.h + 7u) / 8u, tiles = th * tw, per = K + NB;
    if (T[o->out].block_count != tiles * NB)
        return 0;
    uint32_t chunk = count / per;
    if (!chunk)
        return 0;
    if (chunk > tiles)
        chunk = tiles;
    /* Pointer arrays live in the cursor: staging slots and output pointers. */
    const uint64_t bytes = 4u * ((uint64_t)chunk * per + (uint64_t)chunk * NB);
    if (bytes > q16_a16_scratch(p, o))
        return 0;

    const Q16ConvTilePlan *plan = e->conv_placement ? e->conv_placement[o - p->ops] : NULL;
    if (k == 1u && plan) {
        issue_planned_pointwise(plan, (const uint8_t *)q16x_at(e, o->y), (const uint8_t *)q16x_at(e, o->z),
                                tiles, K, NB);
        e->finish(e->vtcm + Q16P_COMPLETION_OFFSET);
        copy_planned_output(e, &T[o->out], plan, plan->slots + tiles * per, tw, NB);
        e->matrix_ops++;
        return 1;
    }

    uint8_t **S = plan ? plan->slots : (uint8_t **)cursor;
    uint8_t **C = S + chunk * per;
    if (!plan)
        for (uint32_t j = 0; j < chunk * per; j++)
            S[j] = e->vtcm + p->words[o->p[5] + j];
    const uint8_t *w = (const uint8_t *)q16x_at(e, o->y);
    const uint8_t *fi = (const uint8_t *)q16x_at(e, o->z);
    /* 1x1 packs [pair][group]; 3x3 packs [group][pair]. */
    const uint32_t w_pair_step = (k == 1u ? NB : 1u) * 1024u;
    const uint32_t w_group_step = (k == 1u ? 1u : K) * 1024u;

    /* Tap t reads window (dy, dx) of channel group kb * group_step + cgo and uses weight tile T = tile_of[t]. */
    static const uint32_t s2_tile[9] = {1, 4, 0, 7, 8, 6, 3, 5, 2};
    StageJob job;
    memset(&job, 0, sizeof job);
    job.e = e;
    job.tw = tw;
    job.per = per;
    job.K = K;
    job.taps = taps;
    job.kernel = k;
    job.group_step = s == 2u ? 4u : 1u;
    job.ph = (int32_t)Yp.h;
    job.pw = (int32_t)Yp.w;
    job.slots = S;
    job.xblocks = p->words + T[o->x].block_first;
    job.xph = (int32_t)Xp.h;
    job.xpw = (int32_t)Xp.w;
    job.xfh = (int32_t)Xf.h;
    job.xfw = (int32_t)Xf.w;
    job.xnw = (Xf.w + 3u) / 4u;
    job.xnc = (Xf.c + 31u) / 32u;
    job.xpc = Xp.c / 32u;
    for (uint32_t t = 0; t < taps; t++) {
        const uint32_t ky = t / 3u, kx = t % 3u;
        uint32_t tile;
        if (k == 1u) {
            job.dy[t] = job.dx[t] = job.cgo[t] = 0;
            tile = 0;
        } else if (s == 1u) {
            job.dy[t] = ky;
            job.dx[t] = kx;
            job.cgo[t] = 0;
            tile = ky * 3u + 2u - kx;
        } else {
            job.dy[t] = ky == 2u;
            job.dx[t] = kx > 0u;
            job.cgo[t] = (ky % 2u) * 2u + (kx == 1u);
            tile = s2_tile[t];
        }
        job.tile_of[t] = tile;
        job.tap_of[tile] = t;
    }

    /* 1x1 whose input has the output's grid and padding, with every block present: no staging. */
    int direct_in = k == 1u && Xf.h == Yf.h && Xf.w == Yf.w && Xp.h == Yp.h && Xp.w == Yp.w &&
                    T[o->x].block_count == tiles * job.xnc;
    for (uint32_t i = 0; direct_in && i < T[o->x].block_count; i++)
        direct_in = job.xblocks[i] != Q16P_NONE;
    for (uint32_t first = 0; first < tiles; first += chunk) {
        const uint32_t m = tiles - first < chunk ? tiles - first : chunk;
        job.first = first;
        job.count = m;
        if (direct_in) {
            for (uint32_t i = 0; i < m; i++)
                for (uint32_t kb = 0; kb < K; kb++)
                    S[i * per + kb] = e->vtcm + job.xblocks[(first + i) * job.xnc + kb + job.xpc];
        }
#ifndef A16_SKIP_STAGE /* timing experiments only */
        else if (e->parallel)
            e->parallel(stage_task, &job);
        else
            stage_task(&job, 0, 1);
#endif
        if (!plan)
            for (uint32_t i = 0; i < m; i++) {
                const uint32_t t = first + i, by = t / tw, bx = t % tw;
                for (uint32_t n = 0; n < NB; n++) {
                    const uint32_t w = p->words[T[o->out].block_first + t * NB + n];
                    const int direct = w != Q16P_NONE && whole_block(Y, Yp, by, bx, n);
                    C[i * NB + n] = direct ? e->vtcm + w : S[i * per + K + n];
                }
            }
        for (uint32_t i = 0; i < m; i++) {
            A16ConvTile L = {S + i * per, w, fi, C + i * NB, K, NB, w_pair_step, w_group_step};
#ifndef A16_SKIP_LEAF /* timing experiments only */
            a16_conv_tile(&L);
#else
            (void)L;
#endif
        }
        e->finish(e->vtcm + Q16P_COMPLETION_OFFSET);
        if (plan) {
            copy_planned_output(e, &T[o->out], plan, C, tw, NB);
        } else {
            /* Partial output blocks: store the logical lanes of the temporaries (predicated HVX). */
            for (uint32_t i = 0; i < m; i++) {
                const uint32_t t = first + i, by = t / tw, bx = t % tw;
                for (uint32_t n = 0; n < NB; n++) {
                    const uint32_t w = p->words[T[o->out].block_first + t * NB + n];
                    if (w == Q16P_NONE || whole_block(Y, Yp, by, bx, n) || Y.c <= 32u * n)
                        continue;
                    copy_logical(S[i * per + K + n], e->vtcm + w, (int32_t)Yp.h - 8 * (int32_t)by,
                                 (int32_t)Yp.w - 4 * (int32_t)bx, Y.h, Y.w, Y.c - 32u * n < 32u ? Y.c - 32u * n : 32u);
                }
            }
        }
    }
    e->matrix_ops++;
    return 1;
}
/* Fully logical aligned output tiles can be issued together and drained once. */
Q16_PW_SECTION int q16_a16_pointwise_ready(const Q16Program *p, const Q16Op *o) {
    if (o->kind != Q16_CONV_U16 || o->p[0] != 1u || o->p[1] != 1u || !o->p[6])
        return 0;
    const Q16Tensor *X = &p->tensors[o->x], *Y = &p->tensors[o->out];
    const Q16Tensor *W = &p->tensors[o->y], *F = &p->tensors[o->z];
    if (X->direct || Y->direct || W->direct != 1u || F->direct != 1u || (W->offset & 1023u) || (F->offset & 255u))
        return 0;
    if (X->full.b != 1u || Y->full.b != 1u || X->padding.b || Y->padding.b ||
        X->padding.h || X->padding.w || X->padding.c || Y->padding.h || Y->padding.w || Y->padding.c ||
        X->full.h != Y->full.h || X->full.w != Y->full.w || X->full.c != o->p[2] ||
        Y->full.h != Y->dims.h || Y->full.w != Y->dims.w || Y->full.c != Y->dims.c ||
        Y->dims.c != o->p[3] || (Y->dims.h & 7u) || (Y->dims.w & 3u))
        return 0;
    const uint32_t tiles = (Y->dims.h / 8u) * (Y->dims.w / 4u), K = o->p[2] / 32u, N = o->p[3] / 32u;
    if (!tiles || !K || !N || o->p[6] / (K + N) < tiles ||
        4u * (uint64_t)tiles * (K + 2u * N) > q16_a16_scratch(p, o))
        return 0;
    for (uint32_t b = 0; b < X->block_count; b++)
        if (p->words[X->block_first + b] == Q16P_NONE)
            return 0;
    for (uint32_t b = 0; b < Y->block_count; b++)
        if (p->words[Y->block_first + b] == Q16P_NONE)
            return 0;
    return 1;
}

/* Planning has checked block placement and excluded output dependencies.
 * Issue directly from each tile's block table, then let the caller drain. */
Q16_PW_SECTION void q16_a16_pointwise_issue(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    const Q16Tensor *X = &p->tensors[o->x], *Y = &p->tensors[o->out];
    const uint32_t K = o->p[2] / 32u, N = o->p[3] / 32u, tiles = Y->block_count / N;
    const Q16ConvTilePlan *plan = e->conv_placement ? e->conv_placement[o - p->ops] : NULL;
    const uint8_t *weight = (const uint8_t *)q16x_at(e, o->y), *fi = (const uint8_t *)q16x_at(e, o->z);
    if (plan) {
        issue_planned_pointwise(plan, weight, fi, tiles, K, N);
        e->matrix_ops++;
        return;
    }
    const uint32_t *x = p->words + X->block_first, *y = p->words + Y->block_first;
    uint8_t **a = (uint8_t **)cursor, **out = a + K;
    A16ConvTile tile = {a, weight, fi, out, K, N, N * 1024u, 1024u};
    for (uint32_t m = 0; m < tiles; m++, x += K, y += N) {
        for (uint32_t i = 0; i < K; i++)
            a[i] = e->vtcm + x[i];
        for (uint32_t i = 0; i < N; i++)
            out[i] = e->vtcm + y[i];
        a16_conv_tile(&tile);
    }
    e->matrix_ops++;
}
#endif

int q16_a16_conv_hmx(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
#ifdef __HVX__
    return conv_hmx(e, o, cursor);
#else
    (void)e;
    (void)o;
    (void)cursor;
    return 0;
#endif
}
