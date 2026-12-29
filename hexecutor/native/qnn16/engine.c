/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Q16P engine: runs lowered QNN FP16 run lists (program.h) on the shared
 * guarded tensor bootstrap and transport. Worker stacks, mappings, the VTCM
 * snapshot and restoration remain bootstrap-owned.
 *
 * Every program uses QNN's own placements across the whole 8 MiB VTCM lease
 * and re-stages its weights each run, so runs are independent and graphs can
 * alternate freely. Operations run serially on hardware thread 0; the other
 * three workers only take part in the status/exit protocol. */
#include "program.h"
#include "../qnn_a16/a16.h"
#include "../qnn_a8/a8.h"
#include "../tensor/graph.h"
#include "../qd_conv.h"
static uint64_t cycles(void);
#include "../qd_hmx_power.h"
#include "../qd_owned_memory.h"
#define QDS_OP_RUN 3u
#include "../qd_protocol.h"
#include <stddef.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#define SERVICE ((volatile uint32_t *)0xf1800000u)
#define SHARED ((Shared *)0x300f0000u)
#define VTCM ((uint8_t *)0x31000000u)
/* Scratch lives in private DDR page 3 (L1 write-back; page 1, which holds
 * the host exchange, is uncached). The host keeps low constants below 56 MiB and
 * guards from 64 MiB - 4 KiB. HVX bypasses L1, so nothing vectorized may
 * touch this range: the engine builds with -fno-vectorize and memcpy/memset
 * take the scalar path here. */
#define SCRATCH_OFFSET 0x3800000u
#define SCRATCH_BYTES 0x7ff000u
#define SCRATCH ((uint8_t *)(QDO_BASE + SCRATCH_OFFSET))
static int in_scratch(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p, lo = (uintptr_t)SCRATCH;
    return a < lo + SCRATCH_BYTES && lo < a + n;
}
#define Q16S_RESULT_MAGIC 0x52363151u /* "Q16R" */
#ifdef Q16_EYE_SAFE
#define PARTS 3u
#else
#define PARTS 4u
#endif
#define JOB_OP 0xfffffffdu
#define EXIT_OP 0xfffffffeu
#define STATUS_OP 0xffffffffu

static const char q16_engine_feature[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXQ16E01";
static const char q16_profile_feature[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXQ16PC1";
static const char q16_low_spill_feature[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXQ16SP1";
#if QDO_SLOTS > 8
#define Q16_PROFILE_CYCLES Q16P_WIDE_PROFILE_CYCLES
_Static_assert(Q16P_PROFILE_OFFSET + Q16_PROFILE_CYCLES * sizeof(uint64_t) <= QDO_STATE,
               "Q16P profiling must leave the JTLB restoration state intact");
#else
#define Q16_PROFILE_CYCLES Q16P_PROFILE_CYCLES
#endif
static const char q16_spill_feature[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXQ16SP3";
static const uint8_t q16_engine_window[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    QDO_WINDOW_FEATURE;
#ifdef Q16_EYE_SAFE
static const char q16_engine_parts[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXTPART3";
static const char q16_eye_safe_feature[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXEYESF1";
#else
static const char q16_engine_parts[] __attribute__((used, section(".rodata.hexecutor_features"))) =
    "HXTPART4";
#endif

/* The tensor bootstrap validates the HxSessionConfig at SERVICE + 4096 before
 * entry, so Q16P sessions use the same memory contract: per graph an image,
 * a constant pool and an arena holding the exchange area then scratch. */
typedef struct {
    volatile uint32_t ready, generation, done[4], op, sequence;
    Q16Task volatile task;
    void *volatile ctx;
} Shared;
_Static_assert(sizeof(Shared) <= 128, "Shared exceeds bootstrap zeroed area at 0x300f0000");

#define TILE_PLAN_COUNT 640u
#define TILE_PLAN_SLOTS 96000u
#define TILE_PLAN_PARTIALS 4096u
static void *conv_placement[HXFG_MAX_GRAPHS][Q16P_MAX_OPS];
static Q16ConvTilePlan tile_plans[TILE_PLAN_COUNT];
static uint8_t *tile_plan_slots[TILE_PLAN_SLOTS];
static uint16_t tile_plan_partial[TILE_PLAN_PARTIALS];

#define A8_SLIDE_PLAN_COUNT 512u
#define A8_SLIDE_RECORD_WORDS 24576u
#define A8_SLIDE_TEMP_COUNT 4096u
static Q16A8SlidePlan a8_slide_plans[A8_SLIDE_PLAN_COUNT];
static uint32_t a8_slide_records[A8_SLIDE_RECORD_WORDS];
static uint8_t *a8_slide_temp[A8_SLIDE_TEMP_COUNT];

static Q16Program programs[HXFG_MAX_GRAPHS];
static uint8_t conv_runs[HXFG_MAX_GRAPHS][Q16P_MAX_OPS];
static uint8_t has_conv_runs[HXFG_MAX_GRAPHS];

static Q16A8LutCache a8_luts;
static Q16InputCache input_caches[HXFG_MAX_GRAPHS][2];

#define RES_TENSOR_POOL 4096u
#define RES_OP_BIT_POOL 512u
static Q16Residency residencies[HXFG_MAX_GRAPHS];
static uint32_t res_tensor_offsets[RES_TENSOR_POOL];
static uint32_t res_op_bits[RES_OP_BIT_POOL];
static uint8_t has_residency[HXFG_MAX_GRAPHS];

static Q16InputCache input_cache_plan(const Q16Program *p, const HxSessionConfig *cfg, uint32_t end, uint32_t excluded_slot) {
    Q16InputCache best = {0};
    if (QDO_BYTES < Q16P_LOW_SPILL_END)
        return best;
    const Q16Header *h = p->header;
    /* The tail of the uncached low spill region is below the VTCM backup.
     * Leave the guard page and require a disjoint range from session state. */
    uint64_t best_reuse = 0;
    for (uint32_t slot = 0; slot < h->inputs; slot++) {
        const Q16Io *io = &p->io[slot];
        if (slot == excluded_slot || io->dims.c != 32u)
            continue;
        uint32_t i = h->inputs;
        for (; i < h->inputs + h->outputs; i++) {
            const Q16Io *out = &p->io[i];
            if (out->offset < io->offset + io->bytes && io->offset < out->offset + out->bytes)
                break;
        }
        if (i < h->inputs + h->outputs)
            continue;
        const Q16Op *first = 0;
        uint64_t reads = 0;
        for (i = 0; i < h->ops; i++) {
            const Q16Op *o = &p->ops[i];
            /* INPUT_U16 and INPUT_PAD_U16 of one slot share a U16 cache (same scale and zero point). */
            const int u16_in = o->kind == Q16_INPUT_PAD_U16 || o->kind == Q16_INPUT_U16;
            if ((o->kind != Q16_INPUT_U8 && (!u16_in || excluded_slot != Q16P_NONE)) || o->p[0] != slot)
                continue;
            const Q16Tensor *out = &p->tensors[o->out];
            if (out->dims.c != 32u)
                continue;
            /* INPUT_U8 tiles of any origin and width: a8_move.c copies aligned rows or crops (with
             * the fill value outside the source) from the cache, so halo tiles count as reuse. */
            if (first && ((o->kind == Q16_INPUT_U8) != (first->kind == Q16_INPUT_U8) || o->p[4] != first->p[4] ||
                          o->p[5] != first->p[5]))
                break;
            if (!first)
                first = o;
            const int64_t x = (int32_t)o->p[2], y = (int32_t)o->p[1];
            const int64_t lo_x = x > 0 ? x : 0, lo_y = y > 0 ? y : 0;
            const int64_t hi_x = x + out->dims.w < io->dims.w ? x + out->dims.w : io->dims.w;
            const int64_t hi_y = y + out->dims.h < io->dims.h ? y + out->dims.h : io->dims.h;
            if (hi_x > lo_x && hi_y > lo_y)
                reads += (uint64_t)(hi_x - lo_x) * (uint64_t)(hi_y - lo_y) * out->dims.b;
        }
        const uint32_t pixels = io->bytes / 128u;
        /* Pay the cost of filling an entire slot only with enough reuse
         * to cover reading each tile back from the cache. */
        if (first && i == h->ops && reads > pixels + pixels / 8u && reads - pixels > best_reuse) {
            const uint32_t bytes = first->kind == Q16_INPUT_U8 ? io->bytes / 4u : io->bytes / 2u;
            /* The payload limit excludes the separately reserved vector guard. */
            if (bytes > 2u * 1024u * 1024u)
                continue;
            const uint32_t start = end - ((bytes + 255u) & ~127u);
            if (start < Q16P_LOW_SPILL_START ||
                (cfg->state_bytes && cfg->state < end && (uint64_t)cfg->state + cfg->state_bytes > start))
                continue;
            best_reuse = reads - pixels;
            best = (Q16InputCache){first, (uint8_t *)(QDO_BASE + start), 0u, NULL};
        }
    }
    return best;
}

static inline uint32_t part_of(uint32_t tid) { return tid == 5u ? 3u : tid; }
static void pause_wait(void) { __asm__ volatile("pause(#255)" ::: "memory"); }
#ifndef Q16_WORKER_PAUSE
#define Q16_WORKER_PAUSE 255
#endif
#define Q16_STR2(x) #x
#define Q16_STR(x) Q16_STR2(x)
/* Idle workers waiting for the next job. Shorter pauses and adaptive
 * spinning both measured slower (2026-11-09): idle polling takes issue slots
 * from the busy threads. */
static void worker_wait(void) { __asm__ volatile("pause(#" Q16_STR(Q16_WORKER_PAUSE) ")" ::: "memory"); }
static void barrier(void) { __asm__ volatile("barrier" ::: "memory"); }
static uint64_t cycles(void) {
    uint64_t c;
    __asm__ volatile("%0=upcycle" : "=r"(c));
    return c;
}
static uint64_t timer_ticks(void) {
    uint64_t ticks;
    __asm__ volatile("%0=c31:30" : "=r"(ticks));
    return ticks;
}
int *_Geterrno(void) {
    static int e;
    return &e;
}
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = dst;
    const uint8_t *s = src;
    const int scalar = in_scratch(dst, n) || in_scratch(src, n);
    while (!scalar && n >= 128) {
        *(HVX_UVector *)d = *(const HVX_UVector *)s;
        d += 128;
        s += 128;
        n -= 128;
    }
    if (!(((uintptr_t)d | (uintptr_t)s) & 3u))
        while (n >= 4) {
            *(uint32_t *)d = *(const uint32_t *)s;
            d += 4;
            s += 4;
            n -= 4;
        }
    while (n--)
        *d++ = *s++;
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    uint8_t *d = dst;
    HVX_Vector v = Q6_V_vsplat_R((uint32_t)(uint8_t)c * 0x01010101u);
    const int scalar = in_scratch(dst, n);
    while (!scalar && n >= 128) {
        *(HVX_UVector *)d = v;
        d += 128;
        n -= 128;
    }
    while (n--)
        *d++ = (uint8_t)c;
    return dst;
}
static void status(uint32_t tid, uint32_t seq) {
    volatile QdStatus *s = (volatile QdStatus *)((uint8_t *)SERVICE + 128) + tid;
    s->error = 0;
    s->rows = 0;
    s->reserved = 0;
    barrier();
    s->done_sequence = seq;
}
/* Publish an operation to workers 1..3, run part 0 of a job here, then
 * wait for all of them. */
static void broadcast(uint32_t op, uint32_t seq) {
    Shared *s = SHARED;
    s->op = op;
    s->sequence = seq;
    uint32_t gen = s->generation + 1;
    barrier();
    s->generation = gen;
    if (op == JOB_OP)
        s->task(s->ctx, 0, PARTS);
    for (uint32_t t = 1; t < PARTS; t++)
        while (s->done[t] != gen)
            pause_wait();
    barrier();
}
static void parallel(Q16Task task, void *ctx) {
    Shared *s = SHARED;
    s->task = task;
    s->ctx = ctx;
    broadcast(JOB_OP, s->sequence);
}

__attribute__((section(".text.resident_entry"))) void resident_entry(uint32_t tid) {
    Shared *s = SHARED;
    if (tid) {
        uint32_t seen = 0;
        const uint32_t part = part_of(tid);
        while (!s->ready)
            pause_wait();
        for (;;) {
            uint32_t gen;
while ((gen = s->generation) == seen)
                worker_wait();
            barrier();
            uint32_t op = s->op;
            if (op == JOB_OP)
                s->task(s->ctx, part, PARTS);
            else if (op == STATUS_OP)
                status(tid, s->sequence);
            barrier();
            s->done[part] = gen;
            seen = gen;
            if (op == EXIT_OP)
                return;
        }
    }
    const HxSessionConfig *cfg = (const HxSessionConfig *)((const uint8_t *)SERVICE + 4096);
    volatile uint32_t *result = (volatile uint32_t *)((uint8_t *)SERVICE + 2048);
#ifndef Q16_EYE_SAFE
    memset((void *)s, 0, sizeof *s);
#endif
    memset(residencies, 0, sizeof residencies);
    memset(has_residency, 0, sizeof has_residency);
    a8_luts.count = 0;
    a8_luts.next = 0;
    uint32_t init_error = hx_session_config_valid(cfg) ? Q16_OK : Q16_HEADER, bad = Q16P_NONE;
    for (uint32_t i = 0; !init_error && i < cfg->graphs; i++) {
        const HxGraphConfig *c = &cfg->graph[i];
        init_error = q16_program_open(&programs[i], (const void *)(QDO_BASE + c->image), c->image_bytes,
                                      c->constant_bytes, &bad);
        /* The bootstrap validates the generic regions. Keep scratch disjoint
         * and reject high constants outside this build's mapped window. */
        const uint64_t constant_end = (uint64_t)c->constants + c->constant_bytes;
        const int constants_fit = c->constants >= HXFG_HIGH_CONSTANT_START
                                      ? constant_end <= QDO_BYTES
                                      : constant_end <= SCRATCH_OFFSET;
        if (!init_error) {
            const Q16Header *h = programs[i].header;
            uint32_t spill_bytes = h->reserved[1];
            const uint64_t state_end = (uint64_t)cfg->state + cfg->state_bytes;
            const int low_spill = cfg->state >= Q16P_LOW_SPILL_START && state_end <= Q16P_LOW_SPILL_END;
            const int high_spill = cfg->state >= HXFG_HIGH_CONSTANT_START && state_end <= QDO_BYTES;
            int spill_fits = !spill_bytes ||
                (spill_bytes <= cfg->state_bytes && (low_spill || high_spill));
            if (h->scratch_bytes > SCRATCH_BYTES || !constants_fit || !spill_fits)
                init_error = Q16_RANGE;
            else if (h->exchange_bytes <= c->arena_bytes) {
                Q16InputCache *plans = input_caches[i];
                plans[0] = input_cache_plan(&programs[i], cfg, Q16P_LOW_SPILL_END - 4096u, Q16P_NONE);
                plans[1] = (Q16InputCache){0};
                /* The second slot uses the space immediately below the first. */
                if (plans[0].source && plans[0].source->kind == Q16_INPUT_U8)
                    plans[1] = input_cache_plan(&programs[i], cfg, (uint32_t)(uintptr_t)plans[0].data - QDO_BASE,
                                                plans[0].source->p[0]);
            }
        }
    }
    if (!init_error) {
        uint32_t t_off = 0, o_off = 0;
        const Q16Program *prog_ptrs[HXFG_MAX_GRAPHS];
        for (uint32_t graph = 0; graph < cfg->graphs; graph++) {
            prog_ptrs[graph] = &programs[graph];
            const uint32_t req_ops = (programs[graph].header->ops + 31u) / 32u;
            const uint32_t req_tensors = programs[graph].header->tensors;
            uint32_t *t_buf = (t_off + req_tensors <= RES_TENSOR_POOL) ? (res_tensor_offsets + t_off) : NULL;
            const uint32_t t_cap = t_buf ? req_tensors : 0u;
            if (t_buf)
                t_off += req_tensors;
            uint32_t *o_buf = (o_off + req_ops <= RES_OP_BIT_POOL) ? (res_op_bits + o_off) : NULL;
            const uint32_t o_cap = o_buf ? req_ops : 0u;
            if (o_buf)
                o_off += req_ops;
            q16_residency_plan(&programs[graph], &residencies[graph], t_buf, t_cap, o_buf, o_cap, 0u);
        }
        if (cfg->graphs > 1u)
            q16_residency_share(prog_ptrs, residencies, cfg->graphs);
        for (uint32_t graph = 0; graph < cfg->graphs; graph++)
            has_residency[graph] = (uint8_t)(residencies[graph].valid && residencies[graph].pinned_ops > 0u);
    }
    if (!init_error) {
        uint32_t plans = 0, slots = 0, partials = 0;
        uint32_t slide_plans = 0, records = 0, temps = 0;
        for (uint32_t graph = 0; graph < cfg->graphs; graph++) {
            const Q16Program *p = &programs[graph];
            for (uint32_t op = 0; op < p->header->ops; op++) {
                conv_placement[graph][op] = NULL;
                uint32_t used;
                const Q16Op *o = &p->ops[op];
                if (q16_dense_fill_ok(p, o))
                    conv_placement[graph][op] = (void *)o;
                const uint32_t width = o->kind == Q16_CONV_U16 ? 4u :
                    o->kind == Q16_CONV_U8 && o->p[0] == 1u ? 8u : 0u;
                if (width && plans < TILE_PLAN_COUNT &&
                    q16_conv_tile_plan(p, o, width, VTCM, &tile_plans[plans],
                                      tile_plan_slots + slots, TILE_PLAN_SLOTS - slots,
                                      tile_plan_partial + partials, TILE_PLAN_PARTIALS - partials, &used)) {
                    slots += used;
                    partials += tile_plans[plans].partial_count;
                    conv_placement[graph][op] = &tile_plans[plans++];
                }
                uint32_t record_words, temp_count;
                if (slide_plans < A8_SLIDE_PLAN_COUNT &&
                    q16_a8_slide_plan_res(p, &p->ops[op], VTCM,
                                          has_residency[graph] ? &residencies[graph] : NULL,
                                          &a8_slide_plans[slide_plans],
                                          a8_slide_records + records, A8_SLIDE_RECORD_WORDS - records,
                                          a8_slide_temp + temps, A8_SLIDE_TEMP_COUNT - temps,
                                          &record_words, &temp_count)) {
                    records += record_words;
                    temps += temp_count;
                    conv_placement[graph][op] = &a8_slide_plans[slide_plans++];
                }
            }
        }
    }
    if (!init_error)
        for (uint32_t i = 0; i < cfg->graphs; i++) {
            memset(conv_runs[i], 0, programs[i].header->ops);
            uint32_t batches = q16_conv_group_plan(&programs[i], conv_placement[i], conv_runs[i],
                                                   VTCM, SCRATCH, SCRATCH_BYTES,
                                                   has_residency[i] ? &residencies[i] : NULL);
            batches += q16_pointwise_plan(&programs[i], conv_runs[i]);
            batches += q16_s2d_plan(&programs[i], conv_runs[i]);
            has_conv_runs[i] = batches != 0;
        }
    barrier();
    s->ready = 1;
    QdHmxState *hmx = (QdHmxState *)((uint8_t *)SERVICE + 512);
    uint32_t last = 0;
    for (;;) {
        uint32_t seq;
        while (!(seq = SERVICE[2]) || seq == last)
            pause_wait();
        barrier();
        last = seq;
        if (SERVICE[3] == QDC_OP_EXIT)
            break;
        uint32_t error = init_error, graph = SERVICE[4], completed = 0, matrix = 0;
        uint32_t fail = init_error ? bad : Q16P_NONE;
        uint64_t start = cycles(), timer_start = timer_ticks();
        if (!error && (SERVICE[0] != QDC_MAGIC || SERVICE[1] != QDC_VERSION || SERVICE[3] != QDS_OP_RUN ||
                       graph >= cfg->graphs || SERVICE[5] != cfg->graphs || SERVICE[6]))
            error = Q16_HEADER;
        if (!error && hmx_start(hmx))
            error = Q16_OPERATOR;
        if (!error) {
            const HxGraphConfig *c = &cfg->graph[graph];
            const Q16Program *p = &programs[graph];
            uint8_t *arena = (uint8_t *)(QDO_BASE + c->arena);
            uint8_t *spill = p->header->reserved[1] ? (uint8_t *)(QDO_BASE + cfg->state) : NULL;
            if (spill)
                memset(spill, 0, p->header->reserved[1]);
            Q16InputCache cache = input_caches[graph][0], secondary = input_caches[graph][1];
            if (secondary.source)
                cache.next = &secondary;
            q16_residency_begin_run(residencies, cfg->graphs, graph);
            Q16Exec e = {p, VTCM, arena, SCRATCH,
                         (const uint8_t *)(QDO_BASE + c->constants), qnn16_conv1x1, qnn16_hmx_finish,
                         parallel, 0, 0, spill, cache.source ? &cache : NULL, &a8_luts,
                         (const void *const *)conv_placement[graph], has_residency[graph] ? &residencies[graph] : NULL};
            const uint8_t *runs = has_conv_runs[graph] ? conv_runs[graph] : NULL;
            s->sequence = seq;
            qnn16_hmx_reset();
            uint32_t since_check = 8u;
            for (uint32_t op = 0; op < p->header->ops;) {
                /* Uncached control reads; a few operations of latency is enough. */
                if (since_check >= 8u) {
                    since_check = 0;
                    if (SERVICE[3] == QDC_OP_EXIT || *(volatile uint32_t *)((uint8_t *)SERVICE + 3840)) {
                        error = Q16_CANCELLED;
                        fail = op;
                        break;
                    }
                }
#ifndef Q16_NO_OP_PROFILE
                uint64_t began = cycles();
#endif
                uint32_t ran = 1;
                /* A run of weight copies, or of independent GroupNorm-chain tile ops, is one parallel job;
                 * its cycles go to its first op. */
                /* Fully logical independent pointwise operations share a drain. */
                const uint32_t count = runs ? runs[op] : 0;
                if (count >= Q16_CONV_GROUP_RUN) {
                    ran = count - Q16_CONV_GROUP_RUN;
                    q16_a16_group_run(&e, &p->ops[op], ran);
                } else if (count >= Q16_S2D_RUN) {
                    ran = count - Q16_S2D_RUN;
                    q16_a16_s2d_run(&e, &p->ops[op], ran);
                } else if (count) {
                    uint8_t *cursor = e.scratch + (p->header->version >= Q16P_ARENA_VERSION ? p->header->reserved[0] : 0u);
                    for (uint32_t i = 0; i < count; i++)
                        q16_a16_pointwise_issue(&e, &p->ops[op + i], cursor);
                    e.finish(e.vtcm + Q16P_COMPLETION_OFFSET);
                    ran = count;
                } else {
                    error = q16_exec_run(&e, op, &ran);
                }
#ifndef Q16_NO_OP_PROFILE
                for (uint32_t k = 0; k < ran && op + k < Q16_PROFILE_CYCLES; k++)
                    ((volatile uint64_t *)((uint8_t *)SERVICE + Q16P_PROFILE_OFFSET))[op + k] =
                        k ? 0 : cycles() - began;
#endif
                if (error) {
                    fail = op;
                    break;
                }
                completed += ran;
                op += ran;
                since_check += ran;
            }
            if (has_residency[graph])
                q16_residency_end_run(residencies, graph, error);
            matrix = e.matrix_ops;
        }
        uint64_t elapsed = cycles() - start, ticks = timer_ticks() - timer_start;
        result[0] = Q16S_RESULT_MAGIC;
        result[1] = error;
        result[2] = fail;
        result[3] = completed;
        result[6] = matrix;
        result[7] = 0;
        result[8] = (uint32_t)ticks;
        result[9] = (uint32_t)(ticks >> 32);
        result[4] = (uint32_t)elapsed;
        result[5] = (uint32_t)(elapsed >> 32);
        broadcast(STATUS_OP, seq);
        status(0, seq);
    }
    broadcast(EXIT_OP, last);
    if (hmx_shutdown(hmx))
        result[1] = Q16_OPERATOR;
}
