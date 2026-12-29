/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include "u8.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <string.h>

/* qnn_a8/a8_hmx.S: K activation tiles against K weight tiles per output group, then cvt.ub. */
typedef struct {
    uint8_t *const *a;
    const uint8_t *w, *fi;
    uint8_t *const *c;
    uint32_t k, nb, w_pair_step, w_group_step;
} A8ConvTile;
void a8_conv_tile(const A8ConvTile *);
extern void hx_hmx_finish(void *c);

enum { JOB_COPY = 1, JOB_IMPORT, JOB_EXPORT, JOB_CONCAT, JOB_STAGE, JOB_STORE };
#define TILE 2048u
/* One entry per 2 KiB tile of VTCM: chunks can never need more. */
#define MAX_SLOTS (0x800000u / TILE)
static struct {
    uint8_t *slots, *completion;
    uint32_t slot_count;
    int resident; /* every distinct filter has its own place for the whole run */
    uint32_t place[HXFG_MAX_OPS];
    uint8_t *pointers[MAX_SLOTS];
} S;

static uint32_t groups_of(const HxTensor *t) { return (t->stride + 31u) / 32u; }
static int compact(const HxTensor *t) { return t->stride % 32u != 0; }
static uint32_t align(uint32_t n) { return (n + TILE - 1u) & ~(TILE - 1u); }
static uint32_t filter_bytes(const HxGraph *g, const HxOp *o) {
    return align(o->p[0] * o->p[1] * groups_of(&g->tensors[o->x]) * groups_of(&g->tensors[o->out]) * 1024u);
}
static uint32_t table_bytes(const HxGraph *g, const HxOp *o) {
    return align(groups_of(&g->tensors[o->out]) * 256u);
}
static uint32_t tile_slots(const HxGraph *g, const HxOp *o) {
    return o->p[0] * o->p[1] * groups_of(&g->tensors[o->x]) + groups_of(&g->tensors[o->out]);
}
static void run(const HxU8Job *job, HxU8Parallel parallel) {
    if (parallel)
        parallel(job);
    else
        hx_u8_job(job, 0, 1);
}

/* n 32-byte pixels (1..4) at p, zeros above. Aligned loads touch only vectors that hold them. */
static inline HVX_Vector load_units(const uint8_t *p, uint32_t n) {
    const uint32_t off = (uintptr_t)p & 127u;
    const HVX_Vector *v = (const HVX_Vector *)(p - off);
    HVX_Vector r = v[0];
    if (off)
        r = Q6_V_valign_VVR(off + n * 32u > 128u ? v[1] : Q6_V_vzero(), r, (int)off);
    return n == 4u ? r : Q6_V_vand_QV(Q6_Q_vsetq_R((int)(n * 32u)), r);
}
/* Byte-enabled stores: neighbouring pixels may belong to another worker. */
static inline void store_units(uint8_t *p, HVX_Vector v, uint32_t n) {
    const uint32_t off = (uintptr_t)p & 127u, end = off + n * 32u;
    HVX_Vector *d = (HVX_Vector *)(p - off);
    if (n == 4u && !off) {
        *d = v;
        return;
    }
    v = Q6_V_vror_VR(v, (int)((128u - off) & 127u));
    const HVX_VectorPred below = Q6_Q_vsetq_R((int)off);
    if (end <= 128u) {
        Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((int)end), below), d, v);
    } else {
        Q6_vmem_QnRIV(below, d, v);
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)(end - 128u)), d + 1, v);
    }
}
static void copy_units(uint8_t *dst, const uint8_t *src, uint32_t n) {
    for (; n >= 4u; n -= 4u, dst += 128, src += 128)
        *(HVX_UVector *)dst = *(const HVX_UVector *)src;
    if (n)
        store_units(dst, load_units(src, n), n);
}
/* 4x4 transpose of 32-byte units. */
static inline void transpose4(HVX_Vector v[4]) {
    const HVX_VectorPair ac = Q6_W_vshuff_VVR(v[2], v[0], -32), bd = Q6_W_vshuff_VVR(v[3], v[1], -32);
    const HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(bd), Q6_V_lo_W(ac), -32);
    const HVX_VectorPair hi = Q6_W_vshuff_VVR(Q6_V_hi_W(bd), Q6_V_hi_W(ac), -32);
    v[0] = Q6_V_lo_W(lo);
    v[1] = Q6_V_hi_W(lo);
    v[2] = Q6_V_lo_W(hi);
    v[3] = Q6_V_hi_W(hi);
}
/* NHWC rows [y0, y1) <-> grouped rows; to_nhwc picks the direction. */
static void convert_rows(const HxTensor *t, const uint8_t *src, uint8_t *dst, uint32_t y0, uint32_t y1,
                         int to_nhwc) {
    const uint32_t G = groups_of(t), W = t->w;
    for (uint32_t y = y0; y < y1; y++)
        for (uint32_t x = 0; x < W; x += 4u)
            for (uint32_t c = 0; c < G; c += 4u) {
                const uint32_t nx = W - x < 4u ? W - x : 4u, nc = G - c < 4u ? G - c : 4u;
                HVX_Vector v[4];
                for (uint32_t i = 0; i < 4u; i++) {
                    const uint32_t grouped = ((y * G + c + i) * W + x) * 32u;
                    const uint32_t nhwc = ((y * W + x + i) * G + c) * 32u;
                    v[i] = i < (to_nhwc ? nc : nx)
                               ? load_units(src + (to_nhwc ? grouped : nhwc), to_nhwc ? nx : nc)
                               : Q6_V_vzero();
                }
                transpose4(v);
                for (uint32_t i = 0; i < (to_nhwc ? nx : nc); i++) {
                    const uint32_t grouped = ((y * G + c + i) * W + x) * 32u;
                    const uint32_t nhwc = ((y * W + x + i) * G + c) * 32u;
                    store_units(dst + (to_nhwc ? nhwc : grouped), v[i], to_nhwc ? nc : nx);
                }
            }
}

static const uint32_t unit_shift[32] __attribute__((aligned(128))) = {[8] = 8, [16] = 16, [24] = 24};
static const uint32_t unit_mask[32]
    __attribute__((aligned(128))) = {[0] = 255, [8] = 255, [16] = 255, [24] = 255};
/* Four one-channel pixels, one in channel 0 of each 32-byte unit. */
static inline HVX_Vector expand4(const uint8_t *p, uint32_t n) {
    uint32_t word = 0;
    for (uint32_t i = 0; i < n; i++)
        word |= (uint32_t)p[i] << (8u * i);
    return Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(Q6_V_vsplat_R((int)word), *(const HVX_Vector *)unit_shift),
                        *(const HVX_Vector *)unit_mask);
}

typedef struct {
    const uint8_t *x;
    const HxTensor *a;
    HVX_Vector outside;
    uint32_t groups;
    int compact;
} Source;
/* Pixels ix .. ix + 4n - 1 of row iy in one channel group; pixels outside the input read `outside`. */
static inline void load_row(const Source *s, int32_t iy, int32_t ix, uint32_t c, uint32_t n, HVX_Vector *v) {
    const int32_t w = (int32_t)s->a->w;
    if (iy < 0 || iy >= (int32_t)s->a->h) {
        for (uint32_t i = 0; i < n; i++)
            v[i] = s->outside;
        return;
    }
    const uint32_t left = ix < 0 ? (uint32_t)-ix : 0; /* at most the padding, 1 */
    int32_t at = ix < 0 ? 0 : ix;
    const uint8_t *row = s->compact ? s->x + (uint32_t)iy * (uint32_t)w
                                    : s->x + ((uint32_t)iy * s->groups + c) * (uint32_t)w * 32u;
    HVX_Vector before = s->outside;
    for (uint32_t i = 0; i < n; i++, at += 4) {
        const int32_t rest = w - at;
        HVX_Vector now = s->outside;
        if (rest > 0) {
            const uint32_t units = rest < 4 ? (uint32_t)rest : 4u;
            now = s->compact ? expand4(row + at, units) : load_units(row + (uint32_t)at * 32u, units);
            if (units < 4u)
                now = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int)(units * 32u)), now, s->outside);
        }
        v[i] = left ? Q6_V_vlalign_VVR(now, before, (int)(left * 32u)) : now;
        before = now;
    }
}
/* Copies the 8x8 windows of every tap for one output tile and input group. Each input row is loaded
 * once and stored for the taps that read it. */
static HVX_Vector *stage_windows(const Source *s, const HxOp *o, uint32_t by, uint32_t bx, uint32_t c,
                                 uint8_t *tiles) {
    const uint32_t k = o->p[0], st = o->p[2], rows = 7u * st + k;
    const uint32_t n = k == 1u ? 2u : st == 1u ? 3u : 5u;
    const int32_t y0 = (int32_t)(8u * by * st) - (int32_t)o->p[4],
                  x0 = (int32_t)(8u * bx * st) - (int32_t)o->p[5];
    HVX_Vector *last = 0;
    for (uint32_t R = 0; R < rows; R++) {
        HVX_Vector v[5], window[3][2];
        load_row(s, y0 + (int32_t)R, x0, c, n, v);
        if (st == 1u) {
            window[0][0] = v[0];
            window[0][1] = v[1];
            for (uint32_t kx = 1; kx < k; kx++) {
                window[kx][0] = Q6_V_valign_VVR(v[1], v[0], (int)(32u * kx));
                window[kx][1] = Q6_V_valign_VVR(v[2], v[1], (int)(32u * kx));
            }
        } else {
            const HVX_VectorPair p0 = Q6_W_vdeal_VVR(v[1], v[0], -32), p1 = Q6_W_vdeal_VVR(v[3], v[2], -32);
            window[0][0] = Q6_V_lo_W(p0);
            window[0][1] = Q6_V_lo_W(p1);
            window[1][0] = Q6_V_hi_W(p0);
            window[1][1] = Q6_V_hi_W(p1);
            window[2][0] = Q6_V_valign_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), 32);
            window[2][1] = Q6_V_valign_VVR(v[4], Q6_V_lo_W(p1), 32);
        }
        for (uint32_t ky = 0; ky < k && ky <= R; ky++) {
            const uint32_t r = (R - ky) / st;
            if ((R - ky) % st || r > 7u)
                continue;
            for (uint32_t kx = 0; kx < k; kx++) {
                last = (HVX_Vector *)(tiles + (ky * k + kx) * TILE + r * 256u);
                last[0] = window[kx][0];
                last[1] = window[kx][1];
            }
        }
    }
    return last;
}
static void stage_job(const HxU8Job *job, uint32_t part, uint32_t parts) {
    const HxOp *o = job->o;
    const HxTensor *a = &job->g->tensors[o->x], *b = &job->g->tensors[o->out];
    Source s = {job->g->arena + a->offset, a, Q6_Vb_vsplat_R((int)o->p[9]), groups_of(a), compact(a)};
    if (s.compact)
        s.outside = Q6_V_vand_VV(s.outside, *(const HVX_Vector *)unit_mask);
    const uint32_t tw = (b->w + 7u) / 8u, taps = o->p[0] * o->p[1], per = tile_slots(job->g, o);
    const uint32_t items = job->count * s.groups;
    const volatile HVX_Vector *last = 0;
    for (uint32_t i = items * part / parts; i < items * (part + 1u) / parts; i++) {
        const uint32_t tile = i / s.groups, c = i % s.groups, at = job->first + tile;
        last = stage_windows(&s, o, at / tw, at % tw, c, S.slots + (tile * per + c * taps) * TILE);
    }
    /* Reading back this worker's last window completes its stores before the HMX loads them. */
    __asm__ volatile("barrier" ::: "memory");
    if (last) {
        const int value = Q6_R_vextract_VR(*last, 0);
        __asm__ volatile("" : : "r"(value) : "memory");
    }
}
static void store_job(const HxU8Job *job, uint32_t part, uint32_t parts) {
    const HxOp *o = job->o;
    const HxTensor *b = &job->g->tensors[o->out];
    const uint32_t nb = groups_of(b), tw = (b->w + 7u) / 8u, per = tile_slots(job->g, o), pairs = per - nb;
    const uint32_t items = job->count * nb;
    const HVX_Vector lo = Q6_Vb_vsplat_R((int)(o->p[8] & 255u)), hi = Q6_Vb_vsplat_R((int)(o->p[8] >> 8));
    for (uint32_t i = items * part / parts; i < items * (part + 1u) / parts; i++) {
        const uint32_t tile = i / nb, n = i % nb, at = job->first + tile;
        const uint32_t y = at / tw * 8u, x = at % tw * 8u;
        const uint32_t rows = b->h - y < 8u ? b->h - y : 8u, units = b->w - x < 8u ? b->w - x : 8u;
        const HVX_Vector *v = (const HVX_Vector *)(S.slots + (tile * per + pairs + n) * TILE);
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *dst = job->g->arena + b->offset + (((y + r) * nb + n) * b->w + x) * 32u;
            for (uint32_t h = 0; h * 4u < units; h++)
                store_units(dst + h * 128u, Q6_Vub_vmin_VubVub(Q6_Vub_vmax_VubVub(v[r * 2u + h], lo), hi),
                            units - h * 4u < 4u ? units - h * 4u : 4u);
        }
    }
}
void hx_u8_job(const HxU8Job *job, uint32_t part, uint32_t parts) {
    switch (job->kind) {
    case JOB_COPY: {
        const uint32_t n = job->bytes / 128u;
        const HVX_Vector *s = (const HVX_Vector *)job->src;
        for (uint32_t i = n * part / parts; i < n * (part + 1u) / parts; i++)
            ((HVX_Vector *)job->dst)[i] = s[i];
        break;
    }
    case JOB_IMPORT:
    case JOB_EXPORT:
        convert_rows(job->t, job->src, job->dst, job->t->h * part / parts, job->t->h * (part + 1u) / parts,
                     job->kind == JOB_EXPORT);
        break;
    case JOB_CONCAT: {
        const HxGraph *g = job->g;
        const HxTensor *a = &g->tensors[job->o->x], *y = &g->tensors[job->o->y], *b = &g->tensors[job->o->out];
        const uint32_t an = a->w * groups_of(a), yn = y->w * groups_of(y);
        for (uint32_t r = b->h * part / parts; r < b->h * (part + 1u) / parts; r++) {
            uint8_t *dst = g->arena + b->offset + r * (an + yn) * 32u;
            copy_units(dst, g->arena + a->offset + r * an * 32u, an);
            copy_units(dst + an * 32u, g->arena + y->offset + r * yn * 32u, yn);
        }
        break;
    }
    case JOB_STAGE:
        stage_job(job, part, parts);
        break;
    case JOB_STORE:
        store_job(job, part, parts);
        break;
    }
}

static uint32_t same_filter(const HxGraph *g, uint32_t index) {
    for (uint32_t j = 0; j < index; j++)
        if (g->ops[j].kind == HX_CONV_U8 && g->ops[j].p[6] == g->ops[index].p[6] &&
            g->ops[j].p[7] == g->ops[index].p[7] && filter_bytes(g, &g->ops[j]) == filter_bytes(g, &g->ops[index]))
            return j;
    return index;
}
int hx_u8_begin(const HxGraph *g, uint8_t *vtcm_end) {
    uint8_t *const base = g->arena + align(g->header->arena_bytes);
    if (((uintptr_t)g->arena & (TILE - 1u)) || base >= vtcm_end)
        return 0;
    const uint32_t room = ((uint32_t)(vtcm_end - base) & ~(TILE - 1u)) - TILE;
    uint32_t all = 0, largest = 0, slots = 0, minimum = 0;
    for (uint32_t i = 0; i < g->header->ops; i++) {
        const HxOp *o = &g->ops[i];
        if (o->kind != HX_CONV_U8)
            continue;
        const uint32_t bytes = filter_bytes(g, o) + table_bytes(g, o), tiles = tile_slots(g, o) * TILE;
        const uint32_t first = same_filter(g, i);
        S.place[i] = first == i ? all : S.place[first];
        all += first == i ? bytes : 0;
        largest = bytes > largest ? bytes : largest;
        slots = tiles > slots ? tiles : slots;
        minimum = bytes + tiles > minimum ? bytes + tiles : minimum;
    }
    if (minimum > room)
        return 0;
    /* Keep filters for the run when that leaves batches at least 256 KiB of windows. */
    const uint32_t batch = slots > 0x40000u ? slots : 0x40000u;
    S.resident = all <= room && room - all >= batch;
    S.completion = base;
    if (!S.resident) {
        memset(S.place, 0, g->header->ops * sizeof S.place[0]);
        all = 0; /* hx_u8_op reserves the operator's own filter */
    }
    S.slots = base + TILE + all;
    S.slot_count = (room - all) / TILE;
    return 1;
}
void hx_u8_import(const HxGraph *g, uint32_t tensor, const uint8_t *src, HxU8Parallel parallel) {
    const HxTensor *t = &g->tensors[tensor];
    HxU8Job job = {.kind = compact(t) ? JOB_COPY : JOB_IMPORT, .t = t, .src = src,
                   .dst = g->arena + t->offset, .bytes = hx_tensor_bytes(t)};
    run(&job, parallel);
}
void hx_u8_export(const HxGraph *g, uint32_t tensor, uint8_t *dst, HxU8Parallel parallel) {
    const HxTensor *t = &g->tensors[tensor];
    HxU8Job job = {.kind = compact(t) ? JOB_COPY : JOB_EXPORT, .t = t, .src = g->arena + t->offset,
                   .dst = dst, .bytes = hx_tensor_bytes(t)};
    run(&job, parallel);
}
void hx_u8_op(const HxGraph *g, uint32_t index, HxU8Parallel parallel) {
    const HxOp *o = &g->ops[index];
    if (o->kind == HX_CONCAT) {
        HxU8Job job = {.kind = JOB_CONCAT, .g = g, .o = o};
        run(&job, parallel);
        return;
    }
    const HxTensor *b = &g->tensors[o->out];
    const uint32_t nb = groups_of(b), per = tile_slots(g, o), pairs = per - nb;
    const uint32_t tiles = (b->h + 7u) / 8u * ((b->w + 7u) / 8u);
    const uint32_t wb = filter_bytes(g, o), bytes = wb + table_bytes(g, o);
    uint8_t *const kept_slots = S.slots;
    uint32_t slot_count = S.slot_count;
    uint8_t *w = S.completion + TILE + S.place[index];
    if (!S.resident) {
        S.slots += bytes;
        slot_count -= bytes / TILE;
    }
    if (!S.resident || same_filter(g, index) == index) {
        HxU8Job copy = {.kind = JOB_COPY, .src = g->constants + o->p[6], .dst = w,
                        .bytes = pairs * nb * 1024u};
        run(&copy, parallel);
        /* Bit 22 selects the conversion's rounding term. */
        const HVX_Vector round = Q6_V_vsplat_R(0x400000);
        for (uint32_t n = 0; n < nb; n++) {
            const HVX_Vector *s = (const HVX_Vector *)(g->constants + o->p[7]) + n * 2u;
            HVX_Vector *d = (HVX_Vector *)(w + wb) + n * 2u;
            d[0] = Q6_V_vor_VV(s[0], round);
            d[1] = s[1];
        }
    }
    uint32_t batch = slot_count / per;
    batch = batch > tiles ? tiles : batch;
    batch = batch > MAX_SLOTS / per ? MAX_SLOTS / per : batch;
    for (uint32_t i = 0; i < batch * per; i++)
        S.pointers[i] = S.slots + i * TILE;
    for (uint32_t first = 0; first < tiles; first += batch) {
        HxU8Job job = {.kind = JOB_STAGE, .g = g, .o = o, .first = first,
                       .count = tiles - first < batch ? tiles - first : batch};
        run(&job, parallel);
        for (uint32_t i = 0; i < job.count; i++) {
            uint8_t *const *p = S.pointers + i * per;
            const A8ConvTile tile = {p, w, w + wb, p + pairs, pairs, nb, 1024u, pairs * 1024u};
            a8_conv_tile(&tile);
        }
        hx_hmx_finish(S.completion);
        job.kind = JOB_STORE;
        run(&job, parallel);
    }
    S.slots = kept_slots;
}
