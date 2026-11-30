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
    uint8_t *const *w; /* NB*K weight tiles, [n][pair] */
    const uint8_t *fi; /* NB Fi tables, 512 bytes each */
    uint8_t *const *c; /* NB output tiles */
    uint32_t k, nb;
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

/* 3x3 stride 1: input row R (0..9 below the tile's first) feeds staged row R - ky of the three
 * taps (ky, kx) for each kx, so each source row is loaded once per input group, its three column
 * shifts formed and stored up to three times. */
static void stage_tile_s1(const StageJob *j, uint32_t i) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    const int32_t fx_base = 4 * bx - j->pw + j->xpw;
    const int32_t c0 = fx_base & ~3;
    const uint32_t s0 = (uint32_t)fx_base & 3u, nblk = s0 == 3u ? 3u : 2u;
    const uint32_t kg = j->K / 9u;
    uint8_t *const *slot = j->slots + i * j->per;
    HVX_Vector P[6];
    for (uint32_t kb = 0; kb < kg; kb++) {
        uint8_t *dst[9]; /* by tap t = ky * 3 + kx */
        for (uint32_t tp = 0; tp < 9u; tp++)
            dst[tp] = slot[kb * 9u + j->tile_of[tp]];
        for (int32_t R = 0; R < 10; R++) {
            const int32_t fy = 8 * by - j->ph + R + j->xph;
            const int lo_ky = R > 7 ? R - 7 : 0, hi_ky = R < 2 ? R : 2;
            load_pairs(j, fy, c0, kb, nblk, P);
            for (uint32_t kx = 0; kx < 3u; kx++) {
                HVX_Vector v0, v1;
                window(P, s0 + kx, &v0, &v1);
                for (int ky = lo_ky; ky <= hi_ky; ky++) {
                    HVX_Vector *row = (HVX_Vector *)(dst[ky * 3 + (int)kx] + (uint32_t)(R - ky) * 256u);
                    row[0] = v0;
                    row[1] = v1;
                }
            }
        }
    }
}

static void stage_task(void *ctx, uint32_t part, uint32_t parts) {
    const StageJob *j = (const StageJob *)ctx;
    const int s1 = j->kernel == 3u && j->group_step == 1u;
    for (uint32_t i = part; i < j->count; i += parts) {
        if (s1)
            stage_tile_s1(j, i);
        else
            stage_tile(j, i);
    }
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

static int conv_hmx(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    const Q16Program *p = e->program;
    const Q16Tensor *T = p->tensors;
    const uint32_t k = o->p[0], s = o->p[1], ci = o->p[2], co = o->p[3], count = o->p[6];
    if (!count || !e->finish || (k != 1u && k != 3u) || (s != 1u && s != 2u) || (k == 1u && s != 1u))
        return 0;
    if (T[o->x].direct || T[o->out].direct || T[o->y].direct != 1u || T[o->z].direct != 1u ||
        (T[o->y].offset & 1023u) || (T[o->z].offset & 255u))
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
    /* Pointer arrays live in the cursor: staging slots, output pointers, weight pointers. */
    const uint64_t bytes = 4u * ((uint64_t)chunk * per + (uint64_t)chunk * NB + (uint64_t)NB * K);
    if (bytes > q16_a16_scratch(p, o))
        return 0;

    uint8_t **S = (uint8_t **)cursor;
    uint8_t **C = S + chunk * per;
    uint8_t **W = C + chunk * NB;
    for (uint32_t j = 0; j < chunk * per; j++)
        S[j] = e->vtcm + p->words[o->p[5] + j];
    uint8_t *const y = (uint8_t *)q16x_at(e, o->y);
    const uint8_t *fi = (const uint8_t *)q16x_at(e, o->z);
    for (uint32_t n = 0; n < NB; n++)
        for (uint32_t pr = 0; pr < K; pr++)
            W[n * K + pr] = y + (size_t)(k == 1u ? pr * NB + n : n * K + pr) * 1024u;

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
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t t = first + i, by = t / tw, bx = t % tw;
            for (uint32_t n = 0; n < NB; n++) {
                const uint32_t w = p->words[T[o->out].block_first + t * NB + n];
                const int direct = w != Q16P_NONE && whole_block(Y, Yp, by, bx, n);
                C[i * NB + n] = direct ? e->vtcm + w : S[i * per + K + n];
            }
        }
        for (uint32_t i = 0; i < m; i++) {
            A16ConvTile L = {S + i * per, W, fi, C + i * NB, K, NB};
#ifndef A16_SKIP_LEAF /* timing experiments only */
            a16_conv_tile(&L);
#else
            (void)L;
#endif
        }
        e->finish(e->vtcm + Q16P_COMPLETION_OFFSET);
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
    e->matrix_ops++;
    return 1;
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
