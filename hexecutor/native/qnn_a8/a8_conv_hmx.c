/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX form of CONV_U8 (contract in a8.h; bit-identical to conv_u8() in a8_exec.c).
 *
 * One spatial tile is one 8x8 output pixel block: for every output channel group n
 * the HMX accumulates K = taps * input groups activation tiles against QNN's
 * weight tiles and converts with the group's Fi table (a8_hmx.S). Activation
 * tiles are the input windows, staged by workers into dead VTCM blocks
 * (p[5] word index, p[6] count, assigned by hexecutor/offline/qnn16_scratch.py).
 * Per spatial tile the staging list holds K activation blocks then NB temporary
 * output blocks, which take the groups whose output block is not wholly logical.
 * A count below the whole op's need runs the spatial tiles in chunks.
 * Returns 0 (portable fallback) for any layout or scratch this form does not take. */
#include "a8.h"
#include "../qnn16/qnn16_ext.h"
#include <string.h>
#ifdef A8_CONV_PROF /* simulator-only phase split (sim test QNN16_SIM_CFLAGS) */
#include <hexagon_sim_timer.h>
#include <stdio.h>
#define PROF_T(v) uint64_t v = hexagon_sim_read_pcycles()
#else
#define PROF_T(v)
#endif

typedef struct {
    uint8_t *const *a; /* K activation tiles */
    uint8_t *const *w; /* NB*K weight tiles, [n][pair] */
    const uint8_t *fi; /* NB Fi tables, 256 bytes each */
    uint8_t *const *c; /* NB output tiles */
    uint32_t k, nb;
} A8ConvTile;
void a8_conv_tile(const A8ConvTile *); /* a8_hmx.S */

#ifdef __HVX__
typedef struct {
    Q16Exec *e;
    uint32_t x, tw, per, K, taps, kernel, group_step, first, count;
    int32_t xh, xw, xpw, ph, pw;
    uint32_t dy[9], dx[9], cgo[9], tap_of[9], tile_of[9];
    uint8_t *const *slots;
    /* Input block grid for the HVX row copy: table, full extent, grid and padding. */
    const uint32_t *xblocks;
    int32_t xph, xfh, xfw;
    uint32_t xnw, xnc, xpc;
} StageJob;

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

/* Start of physical row fy of the block holding full column fx, channel group cg; NULL when the
 * row or column is outside the input grid or the block is absent. */
static const HVX_Vector *block_row(const StageJob *j, int32_t fy, int32_t fx, uint32_t cg) {
    if (fy < 0 || fy >= j->xfh || fx < 0 || fx >= j->xfw)
        return 0;
    const uint32_t off = j->xblocks[((uint32_t)fy / 8u * j->xnw + (uint32_t)fx / 8u) * j->xnc + cg + j->xpc];
    return off == Q16P_NONE ? 0 : (const HVX_Vector *)(j->e->vtcm + off + ((uint32_t)fy & 7u) * 256u);
}

/* Window row: 8 pixels from full column fx0 (any alignment) of full row fy, as two vectors.
 * Pixels of absent blocks read 0, as in the reference. Pixels outside the grid read 0 too; they
 * only reach output lanes outside the logical output (in-range outputs read in-range inputs,
 * a8.h), which are never stored, as do padding pixels inside the grid (read as stored). */
static inline void window_row(const StageJob *j, int32_t fy, int32_t fx0, uint32_t cg, HVX_Vector *v0,
                              HVX_Vector *v1) {
    const HVX_Vector z = Q6_V_vzero();
    const int32_t c0 = fx0 & ~7; /* floor to the block column, also for negative fx0 */
    const HVX_Vector *A = block_row(j, fy, c0, cg);
    const uint32_t sh = ((uint32_t)fx0 & 7u) * 32u;
    const HVX_Vector a0 = A ? A[0] : z, a1 = A ? A[1] : z;
    if (!sh) {
        *v0 = a0;
        *v1 = a1;
        return;
    }
    const HVX_Vector *B = block_row(j, fy, c0 + 8, cg);
    const HVX_Vector b0 = B ? B[0] : z;
    if (sh < 128u) {
        *v0 = Q6_V_valign_VVR(a1, a0, (int)sh);
        *v1 = Q6_V_valign_VVR(b0, a1, (int)sh);
    } else {
        const HVX_Vector b1 = B ? B[1] : z;
        *v0 = Q6_V_valign_VVR(b0, a1, (int)(sh - 128u));
        *v1 = Q6_V_valign_VVR(b1, b0, (int)(sh - 128u));
    }
}

static void stage_tile(const StageJob *j, uint32_t i) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    for (uint32_t pr = 0; pr < j->K; pr++) {
        const uint32_t kb = pr / j->taps, tap = j->kernel == 1u ? 0u : j->tap_of[pr % j->taps];
        const uint32_t cg = kb * j->group_step + j->cgo[tap];
        uint8_t *dst = j->slots[i * j->per + pr];
        for (uint32_t r = 0; r < 8u; r++) {
            const int32_t iy = 8 * by + (int32_t)r - j->ph + (int32_t)j->dy[tap];
            const int32_t ix0 = 8 * bx - j->pw + (int32_t)j->dx[tap];
            HVX_Vector *d = (HVX_Vector *)(dst + r * 256u);
            window_row(j, iy + j->xph, ix0 + j->xpw, cg, &d[0], &d[1]);
        }
    }
}

/* 3x3 stride 1: input row R (0..9 below the tile's first) feeds staged row R - ky of the three
 * taps (ky, kx) for each kx, so each source row is loaded once per input group, its three column
 * shifts formed with valign and stored three times. Absent blocks and pixels outside the grid
 * read 0 (see window_row). */
static void stage_tile_s1(const StageJob *j, uint32_t i) {
    const uint32_t t = j->first + i;
    const int32_t by = (int32_t)(t / j->tw), bx = (int32_t)(t % j->tw);
    const int32_t ix_base = 8 * bx - j->pw, fx_base = ix_base + j->xpw;
    const uint32_t kg = j->K / 9u;
    uint8_t *const *slot = j->slots + i * j->per;
    for (uint32_t kb = 0; kb < kg; kb++) {
        uint8_t *dst[9]; /* by tap t = ky * 3 + kx */
        for (uint32_t tp = 0; tp < 9u; tp++)
            dst[tp] = slot[kb * 9u + j->tile_of[tp]];
        for (int32_t R = 0; R < 10; R++) {
            const int32_t fy = 8 * by - j->ph + R + j->xph;
            const int lo_ky = R > 7 ? R - 7 : 0, hi_ky = R < 2 ? R : 2;
            /* The three column shifts share block rows: load A, B, C once (zeros when absent/outside). */
            const HVX_Vector z = Q6_V_vzero();
            const int32_t c0 = fx_base & ~7;
            const uint32_t s0 = ((uint32_t)fx_base & 7u) * 32u;
            const HVX_Vector *A = block_row(j, fy, c0, kb), *B = block_row(j, fy, c0 + 8, kb);
            const HVX_Vector *C = s0 + 64u > 256u ? block_row(j, fy, c0 + 16, kb) : 0;
            const HVX_Vector a0 = A ? A[0] : z, a1 = A ? A[1] : z, b0 = B ? B[0] : z, b1 = B ? B[1] : z;
            const HVX_Vector c0v = C ? C[0] : z;
            for (uint32_t kx = 0; kx < 3u; kx++) {
                const uint32_t o = s0 + 32u * kx, sh = o & 127u;
                HVX_Vector v0, v1;
                /* bytes o .. o + 255 of the row A | B | C */
                if (o < 128u) {
                    v0 = sh ? Q6_V_valign_VVR(a1, a0, (int)sh) : a0;
                    v1 = sh ? Q6_V_valign_VVR(b0, a1, (int)sh) : a1;
                } else if (o < 256u) {
                    v0 = sh ? Q6_V_valign_VVR(b0, a1, (int)sh) : a1;
                    v1 = sh ? Q6_V_valign_VVR(b1, b0, (int)sh) : b0;
                } else {
                    v0 = sh ? Q6_V_valign_VVR(b1, b0, (int)sh) : b0;
                    v1 = sh ? Q6_V_valign_VVR(c0v, b1, (int)sh) : b1;
                }
                for (int ky = lo_ky; ky <= hi_ky; ky++) {
                    HVX_Vector *row = (HVX_Vector *)(dst[ky * 3 + (int)kx] + (uint32_t)(R - ky) * 256u);
                    row[0] = v0;
                    row[1] = v1;
                }
            }
        }
    }
}

#ifdef A8_STAGE_EMPTY
static void empty_task(void *ctx, uint32_t part, uint32_t parts) { (void)ctx, (void)part, (void)parts; }
#endif
static void stage_task(void *ctx, uint32_t part, uint32_t parts) {
#ifdef A8_STAGE_LOCAL
    const StageJob local = *(const StageJob *)ctx;
    const StageJob *j = &local;
#else
    const StageJob *j = (const StageJob *)ctx;
#endif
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
    return 8u * by >= Yp.h && 8u * by + 8u <= Yp.h + Y.h && 8u * bx >= Yp.w && 8u * bx + 8u <= Yp.w + Y.w &&
           32u * n + 32u <= Y.c;
}

static HVX_VectorPred lanes_q(uint32_t lo, uint32_t hi) { /* lanes [lo, hi), 0 <= lo < hi <= 128 */
    return Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)hi), Q6_Q_vsetq_R((int)lo));
}
/* Store channels [0, nch) of the pixels of block rows/columns inside the logical output (rows
 * r0 .. r0 + H, columns c0 .. c0 + W in block coordinates) from src to dst: 16 predicated vectors. */
static void copy_logical(const uint8_t *src, uint8_t *dst, int32_t r0, int32_t c0, uint32_t H, uint32_t W,
                         uint32_t nch) {
#define CL(a, m) ((uint32_t)((a) < 0 ? 0 : (a) > (m) ? (m) : (a)))
    const uint32_t R0 = CL(r0, 8), R1 = CL(r0 + (int32_t)H, 8), C0 = CL(c0, 8), C1 = CL(c0 + (int32_t)W, 8);
#undef CL
    if (R0 >= R1 || C0 >= C1 || !nch)
        return;
    HVX_Vector cm = Q6_V_vand_QR(lanes_q(0, nch), 0x01010101);
    cm = Q6_V_vor_VV(Q6_V_vor_VV(cm, Q6_V_vror_VR(cm, 32)), Q6_V_vor_VV(Q6_V_vror_VR(cm, 64), Q6_V_vror_VR(cm, 96)));
    const HVX_VectorPred qch = Q6_Q_vand_VR(cm, 0x01010101);
    HVX_VectorPred q[2];
    int live[2];
    for (uint32_t h = 0; h < 2u; h++) {
        const int32_t lo = (int32_t)C0 - 4 * (int32_t)h, hi = (int32_t)C1 - 4 * (int32_t)h;
        const uint32_t L = lo < 0 ? 0u : lo > 4 ? 4u : (uint32_t)lo, Hh = hi < 0 ? 0u : hi > 4 ? 4u : (uint32_t)hi;
        live[h] = L < Hh;
        q[h] = live[h] ? Q6_Q_and_QQ(qch, lanes_q(L * 32u, Hh * 32u)) : qch;
    }
    for (uint32_t v = R0 * 2u; v < R1 * 2u; v++)
        if (live[v & 1u])
            Q6_vmem_QRIV(q[v & 1u], dst + v * 128u, ((const HVX_Vector *)src)[v]);
}

static int conv_hmx(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
    PROF_T(t_entry);
    const Q16Program *p = e->program;
    const Q16Tensor *T = p->tensors;
    const uint32_t k = o->p[0], s = o->p[1], ci = o->p[2], co = o->p[3], count = o->p[6];
    /* The drain after each leaf is required (copy-back reads the temporaries). Output zero points other
     * than 0 (p[4]) are exact too: the fuzz of all six such layouts matches the reference byte for byte. */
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
    const uint32_t tw = (Yf.w + 7u) / 8u, th = (Yf.h + 7u) / 8u, tiles = th * tw, per = K + NB;
    if (T[o->out].block_count != tiles * NB)
        return 0;
    uint32_t chunk = count / per;
    if (!chunk)
        return 0;
    if (chunk > tiles)
        chunk = tiles;
    /* Pointer arrays live in the cursor: staging slots, output pointers, weight pointers. */
    const uint64_t bytes = 4u * ((uint64_t)chunk * per + (uint64_t)chunk * NB + (uint64_t)NB * K);
    if (bytes > q16_a8_scratch(p, o))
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
    job.x = o->x;
    job.tw = tw;
    job.per = per;
    job.K = K;
    job.taps = taps;
    job.kernel = k;
    job.group_step = s == 2u ? 4u : 1u;
    job.xh = (int32_t)X.h;
    job.xw = (int32_t)X.w;
    job.xpw = (int32_t)Xp.w;
    job.ph = (int32_t)Yp.h;
    job.pw = (int32_t)Yp.w;
    job.slots = S;
    job.xblocks = p->words + T[o->x].block_first;
    job.xph = (int32_t)Xp.h;
    job.xfh = (int32_t)Xf.h;
    job.xfw = (int32_t)Xf.w;
    job.xnw = (Xf.w + 7u) / 8u;
    job.xnc = (Xf.c + 31u) / 32u;
    job.xpc = Xp.c / 32u;
    uint32_t tile_of[9] = {0};
    for (uint32_t t = 0; t < taps; t++) {
        const uint32_t ky = t / 3u, kx = t % 3u;
        if (k == 1u) {
            job.dy[t] = job.dx[t] = job.cgo[t] = 0;
            tile_of[t] = 0;
        } else if (s == 1u) {
            job.dy[t] = ky;
            job.dx[t] = kx;
            job.cgo[t] = 0;
            tile_of[t] = ky * 3u + 2u - kx;
        } else {
            job.dy[t] = ky == 2u;
            job.dx[t] = kx > 0u;
            job.cgo[t] = (ky % 2u) * 2u + (kx == 1u);
            tile_of[t] = s2_tile[t];
        }
    }
    for (uint32_t t = 0; t < taps; t++) {
        job.tap_of[tile_of[t]] = t;
        job.tile_of[t] = tile_of[t];
    }

    /* 1x1 whose input has the output's grid and padding, with every block present: no staging. */
    int direct_in = k == 1u && Xf.h == Yf.h && Xf.w == Yf.w && Xp.h == Yp.h && Xp.w == Yp.w &&
                    T[o->x].block_count == tiles * job.xnc;
    for (uint32_t i = 0; direct_in && i < T[o->x].block_count; i++)
        direct_in = job.xblocks[i] != Q16P_NONE;
#ifdef A8_CONV_PROF
    uint64_t ps = 0, pl = 0, pf = 0, pc = 0;
#endif
    PROF_T(t_setup);
    for (uint32_t first = 0; first < tiles; first += chunk) {
        const uint32_t m = tiles - first < chunk ? tiles - first : chunk;
        PROF_T(t0);
        job.first = first;
        job.count = m;
        if (direct_in) {
            /* 1x1 over the same grid and padding: activation tile (tile, kb) is input block (tile, kb). */
            for (uint32_t i = 0; i < m; i++)
                for (uint32_t kb = 0; kb < K; kb++)
                    S[i * per + kb] = e->vtcm + job.xblocks[(first + i) * job.xnc + kb + job.xpc];
        } else {
#if defined(A8_STAGE_SERIAL) /* timing experiments only */
            stage_task(&job, 0, 1);
#elif defined(A8_STAGE_EMPTY)
            if (e->parallel)
                e->parallel(empty_task, &job);
#elif !defined(A8_SKIP_STAGE)
            if (e->parallel)
                e->parallel(stage_task, &job);
            else
                stage_task(&job, 0, 1);
#endif
        }
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t t = first + i, by = t / tw, bx = t % tw;
            for (uint32_t n = 0; n < NB; n++) {
                const uint32_t w = p->words[T[o->out].block_first + t * NB + n];
                const int direct = w != Q16P_NONE && whole_block(Y, Yp, by, bx, n);
                C[i * NB + n] = direct ? e->vtcm + w : S[i * per + K + n];
            }
        }
        PROF_T(t1);
        for (uint32_t i = 0; i < m; i++) {
            A8ConvTile L = {S + i * per, W, fi, C + i * NB, K, NB};
#ifndef A8_SKIP_LEAF /* timing experiments only */
            a8_conv_tile(&L);
#else
            (void)L;
#endif
        }
        PROF_T(t2);
        e->finish(e->vtcm + Q16P_COMPLETION_OFFSET);
        PROF_T(t3);
        /* Partial output blocks: store the logical lanes of the temporaries (predicated HVX). */
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t t = first + i, by = t / tw, bx = t % tw;
            for (uint32_t n = 0; n < NB; n++) {
                const uint32_t w = p->words[T[o->out].block_first + t * NB + n];
                if (w == Q16P_NONE || whole_block(Y, Yp, by, bx, n) || Y.c <= 32u * n)
                    continue;
                copy_logical(S[i * per + K + n], e->vtcm + w, (int32_t)Yp.h - 8 * (int32_t)by,
                             (int32_t)Yp.w - 8 * (int32_t)bx, Y.h, Y.w, Y.c - 32u * n < 32u ? Y.c - 32u * n : 32u);
            }
        }
#ifdef A8_CONV_PROF
        PROF_T(t4);
        ps += t1 - t0, pl += t2 - t1, pf += t3 - t2, pc += t4 - t3;
#endif
    }
#ifdef A8_CONV_PROF
    PROF_T(t_end);
    (void)t_end;
    printf("A8CONV k%u s%u tiles %u K %u NB %u chunk %u setup %llu stage %llu leaf %llu finish %llu copy %llu\n",
           (unsigned)k, (unsigned)s, (unsigned)tiles, (unsigned)K, (unsigned)NB, (unsigned)chunk,
           (unsigned long long)(t_setup - t_entry), (unsigned long long)ps, (unsigned long long)pl,
           (unsigned long long)pf, (unsigned long long)pc);
#endif
    e->matrix_ops++;
    return 1;
}
#endif

int q16_a8_conv_hmx(Q16Exec *e, const Q16Op *o, uint8_t *cursor) {
#ifdef __HVX__
    return conv_hmx(e, o, cursor);
#else
    (void)e;
    (void)o;
    (void)cursor;
    return 0;
#endif
}
