/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Guest-mode 3-worker bootstrap trampoline (htid 0, 1, 2) entered via the
 * unchanged qd_loader.elf. Uses only Valve's safe DMA tail (0x1a22000..0x2000000),
 * requires no cdsp_mem kernel module or JTLB changes, does not save/restore 8 MiB
 * VTCM (clears 0xf0b12014 instead so Valve reloads FeatureNN on next use), and
 * keeps all VTCM usage strictly below eye tracking's 0x31700000 window. */
#include "qd_conv.h"
#include "qd_protocol.h"
#include "tensor/graph.h"
#include <stdint.h>

#define GUEST_SERVICE          0xf1a22000u
#define GUEST_ENGINE_BASE      0x88a28000u
#define FEATURENN_LOADED_PTR   ((volatile uint32_t *)0xf0b12014u)
#define GUEST_SYNC_OFFSET      3584u
#define GUEST_STAGE_GEN_OFFSET 3844u
#define GUEST_LAST_GEN_OFFSET  3848u
#define GUEST_CONFIG_OFFSET    4096u
#define GUEST_RESULT_OFFSET    2048u
#define GUEST_SYNC_ERROR       7u
#define GUEST_OP_RUN           3u
#define GUEST_STACK_GUARD      0x7154c9a3u

static const char hx_guest_boot_feature[] __attribute__((used)) = "HXGBOOT1";
extern void qds_on_stack(void (*entry)(uint32_t), uint32_t tid, uint32_t stack);

static uint64_t cycles(void) {
    uint64_t c;
    __asm__ volatile("%0=upcycle" : "=r"(c));
    return c;
}

static void invalidate_range(uint32_t base, uint32_t bytes, int icache) {
    uint32_t end = base + ((bytes + 31u) & ~31u);
    for (uint32_t p = base & ~31u; p < end; p += 32u) {
        if (icache)
            __asm__ volatile("dcinva(%0)\n icinva(%0)" : : "r"(p) : "memory");
        else
            __asm__ volatile("dcinva(%0)" : : "r"(p) : "memory");
    }
}

__attribute__((section(".text.entry"))) void payload(void) {
    uint32_t tid;
    __asm__ volatile("%0=htid" : "=r"(tid));
    if (tid >= 3u)
        return;

    volatile uint32_t *a = (volatile uint32_t *)GUEST_SERVICE;
    volatile uint32_t *sync = (volatile uint32_t *)(GUEST_SERVICE + GUEST_SYNC_OFFSET);
    const HxSessionConfig *cfg = (const HxSessionConfig *)(GUEST_SERVICE + GUEST_CONFIG_OFFSET);
    volatile QdStatus *st = (volatile QdStatus *)(GUEST_SERVICE + QD_STATUS_OFFSET) + tid;

    const uint32_t seq = a[2];
    if (a[0] != QDC_MAGIC || a[1] != QDC_VERSION || seq == 0u || a[3] != GUEST_OP_RUN ||
        !hx_session_config_valid(cfg)) {
        if (tid == 0u) {
            volatile uint32_t *res = (volatile uint32_t *)(GUEST_SERVICE + GUEST_RESULT_OFFSET);
            res[0] = HXFG_RESULT_MAGIC;
            res[1] = 1u;
        }
        st->error = 1u;
        st->rows = 0u;
        st->reserved = QDC_EXITED;
        __asm__ volatile("barrier" ::: "memory");
        st->done_sequence = seq;
        return;
    }

    sync[8u + tid] = seq;
    __asm__ volatile("barrier" ::: "memory");

    if (tid == 0u) {
        sync[0] = 0u;
        for (uint32_t i = 1u; i <= 7u; i++)
            sync[i] = 0u;
        uint32_t err = 0u;
        uint64_t deadline = cycles() + 500000000u;
        while (sync[8] != seq || sync[9] != seq || sync[10] != seq) {
            if (cycles() > deadline) {
                err = 10u;
                break;
            }
        }
        if (!err) {
            /* Signal Valve firmware to reload FeatureNN weights into 0x311e0000 on
             * next controller job before we touch VTCM < 0x31700000. */
            *FEATURENN_LOADED_PTR = 0u;
            /* Zero the engine's Shared struct at 0x300f0000 BEFORE releasing workers
             * 1 and 2 via sync[0] = seq so they never observe stale non-zero ready/op
             * fields from boot or a previous guest turn. */
            volatile uint32_t *shared = (volatile uint32_t *)0x300f0000u;
            for (uint32_t i = 0u; i < 32u; i++)
                shared[i] = 0u;
            __asm__ volatile("barrier" ::: "memory");

            volatile uint32_t *stage_gen = (volatile uint32_t *)(GUEST_SERVICE + GUEST_STAGE_GEN_OFFSET);
            volatile uint32_t *last_gen = (volatile uint32_t *)(GUEST_SERVICE + GUEST_LAST_GEN_OFFSET);
            const uint32_t gen = *stage_gen;
            if (gen != *last_gen) {
                invalidate_range(GUEST_ENGINE_BASE, cfg->code_bytes, 1);
                for (uint32_t i = 0u; i < cfg->graphs; i++) {
                    invalidate_range(GUEST_ENGINE_BASE + cfg->graph[i].image,
                                     cfg->graph[i].image_bytes, 0);
                    invalidate_range(GUEST_ENGINE_BASE + cfg->graph[i].constants,
                                     cfg->graph[i].constant_bytes, 0);
                }
                __asm__ volatile("syncht\n isync" ::: "memory");
                *last_gen = gen;
            }
        }
        sync[GUEST_SYNC_ERROR] = err;
        __asm__ volatile("barrier" ::: "memory");
        sync[0] = seq;
    } else {
        uint64_t deadline = cycles() + 500000000u;
        while (sync[0] != seq)
            if (cycles() > deadline)
                return;
    }

    __asm__ volatile("barrier" ::: "memory");
    if (!sync[GUEST_SYNC_ERROR]) {
        volatile uint32_t *guard = (volatile uint32_t *)(0x30080000u + tid * 0x10000u);
        for (uint32_t i = 0u; i < 32u; i++)
            guard[i] = GUEST_STACK_GUARD;
        qds_on_stack((void (*)(uint32_t))GUEST_ENGINE_BASE, tid, 0x30090000u + tid * 0x10000u);
        for (uint32_t i = 0u; i < 32u; i++)
            if (guard[i] != GUEST_STACK_GUARD)
                sync[GUEST_SYNC_ERROR] = 9u;
    }

    __asm__ volatile("barrier" ::: "memory");
    st->error = sync[GUEST_SYNC_ERROR];
    st->rows = 0u;
    st->reserved = QDC_EXITED;
    __asm__ volatile("barrier" ::: "memory");
    st->done_sequence = seq;
}
