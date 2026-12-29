/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Minimal guest-mode DSP payload: runs one short turn on htid 0..2 via the
 * unchanged qd_loader trampoline, using only the safe tail of Valve's shared
 * dsp_service DMA buffer (offset 0x1a22000..0x2000000, past FeatureNN worker 2
 * and eye tracking) and optionally VTCM < 0x31700000 (below eye tracking's
 * 0x31700000..0x317d4600 window). Needs no cdsp_mem kernel module, does not
 * pause eyetracking, clears 0xf0b12014 before touching VTCM so Valve reloads
 * FeatureNN on next use, and returns immediately so the host clears work+24
 * and releases ctrl+4 well inside the 50 ms firmware window. */
#include <stdint.h>

#define GUEST_ARENA          0xf1a22000u
#define GUEST_VTCM_BASE      0x31000000u
#define FEATURENN_LOADED_PTR ((volatile uint32_t *)0xf0b12014u)
#define GUEST_CMD_MAGIC      0x47535431u /* "GST1" */
#define GUEST_RES_MAGIC      0x47535452u /* "GSTR" */
#define GUEST_EXITED         0x54495845u /* "EXIT" */
#define GUEST_MAX_FLOATS     16384u      /* 64 KiB */
#define GUEST_IN_OFFSET      0x1000u
#define GUEST_OUT_OFFSET     0x20000u

static uint64_t upcycle(void) {
    uint64_t c;
    __asm__ volatile("%0=upcycle" : "=r"(c));
    return c;
}
static uint64_t timer_ticks(void) {
    uint64_t t;
    __asm__ volatile("%0=c31:30" : "=r"(t));
    return t;
}

__attribute__((section(".text.entry"))) void payload(void) {
    uint32_t tid;
    __asm__ volatile("%0=htid" : "=r"(tid));
    if (tid >= 3u)
        return;

    volatile uint32_t *a = (volatile uint32_t *)GUEST_ARENA;
    volatile uint32_t *st = (volatile uint32_t *)(GUEST_ARENA + 128u + tid * 16u);
    const uint32_t magic = a[0];
    const uint32_t seq = a[1];

    if (magic != GUEST_CMD_MAGIC || seq == 0u) {
        st[1] = 1u;
        st[2] = 0u;
        st[3] = GUEST_EXITED;
        __asm__ volatile("barrier" ::: "memory");
        st[0] = seq;
        return;
    }

    uint32_t err = 0u;
    if (tid == 0u) {
        uint64_t t0 = timer_ticks();
        uint64_t c0 = upcycle();
        uint32_t n = a[2];
        const uint32_t flags = a[3];
        if (n > GUEST_MAX_FLOATS) {
            err = 2u;
        } else {
            const volatile float *in = (const volatile float *)(GUEST_ARENA + GUEST_IN_OFFSET);
            volatile float *out = (volatile float *)(GUEST_ARENA + GUEST_OUT_OFFSET);
            if (flags & 1u) {
                /* Signal Valve firmware to reload FeatureNN weights into 0x311e0000 on
                 * next controller job, then exercise VTCM strictly below 0x31700000. */
                *FEATURENN_LOADED_PTR = 0u;
                __asm__ volatile("barrier" ::: "memory");
                volatile float *vtcm = (volatile float *)GUEST_VTCM_BASE;
                for (uint32_t i = 0; i < n; i++)
                    vtcm[i] = in[i];
                for (uint32_t i = 0; i < n; i++)
                    vtcm[i] = vtcm[i] * 2.0f + 1.0f;
                for (uint32_t i = 0; i < n; i++)
                    out[i] = vtcm[i];
            } else {
                for (uint32_t i = 0; i < n; i++)
                    out[i] = in[i] * 2.0f + 1.0f;
            }
        }
        uint64_t dt = timer_ticks() - t0;
        uint64_t dc = upcycle() - c0;
        a[4] = GUEST_RES_MAGIC;
        a[5] = err;
        a[6] = (uint32_t)dt;
        a[7] = (uint32_t)dc;
    }

    st[1] = err;
    st[2] = 0u;
    st[3] = GUEST_EXITED;
    __asm__ volatile("barrier" ::: "memory");
    st[0] = seq;
}
