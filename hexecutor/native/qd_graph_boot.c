/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The unchanged loader enters this small trampoline. Extended code, pools and
 * heap all live in private cdsp_mem, never outside owned mappings. Every worker
 * returns here before the JTLB is restored and EXIT is published. */
#include "qd_graph_dsp.h"
#include "qd_protocol.h"
#ifndef QDS_L2_CACHE
#define QDS_L2_CACHE 0
#endif
#if QDS_L2_CACHE
/* Boot is unchanged in L2 mode; the engine owns the lease (qd_l2_cache.h). */
static const char qds_l2_boot_feature[] __attribute__((used))="QDL2BOOT02";
#endif
#ifndef QDS_PRESERVE_VTCM
#define QDS_PRESERVE_VTCM 0
#endif
#ifdef QDS_EYE_SAFE
#define QDVT_BYTES 0x00700000u
#if QDS_PREPARED_THREADS == 4
#error "QDS_EYE_SAFE requires 3 workers (htid 0..2); 4-worker mode borrows htid 3 eye-tracking HVX context"
#endif
static const char hx_eye_safe_boot_feature[] __attribute__((used)) = "HXEYESF1";
#endif
#if QDS_PRESERVE_VTCM
#include "qd_vtcm_lease.h"
#define QDS_LEASE_STATE 3328u
#define QDS_LEASE_TIMING 3456u
#define QDS_LEASE_STATUS 3472u
/* Read from the actual ELF by the host, rather than inferred from a filename. */
static const uint8_t qds_boot_features[12] __attribute__((used)) = {'Q','D','B','O','O','T','0','1',1,0,0,0};
#endif
#ifdef HEXECUTOR_TENSOR_BOOT
#include "tensor/graph.h"
static const char hx_boot_feature[] __attribute__((used))="HXTBOOT1";
static const uint8_t hx_boot_window[] __attribute__((used)) = QDO_WINDOW_FEATURE;
#if QDS_PRESERVE_VTCM
static const char hx_immutable_code_feature[] __attribute__((used))="HXBOOTREUSE1";
#endif
#define boot_config_valid(c) hx_session_config_valid((const HxSessionConfig *)(c))
#define boot_code_bytes(c) (((const HxSessionConfig *)(c))->code_bytes)
#define boot_config_error(c) (!boot_config_valid(c))
#define boot_command_valid(c) qds_initial_command_valid_flags(c,QDS_OP_RUN,3u)
#else
#define boot_config_valid(c) qds_config_valid(c)
#define boot_command_valid(c) qds_initial_command_valid(c,QDS_OP_RUN)
#define boot_code_bytes(c) ((c)->code_bytes)
#define boot_config_error(c) ((c)->magic!=QDS_MAGIC || (c)->version!=1 || !(c)->code_bytes || (c)->code_bytes>0x100000u)
#endif
#define ARENA 0xf1800000u
#define QDS_SYNC_ERROR 7u
#if QDS_PREPARED_THREADS==4
#define QDS_FIRMWARE_WORK 0xf0b12000u
#define QDS_FIRMWARE_WAIT3 (1u<<19)
#define QDS_FIRMWARE_WAIT5 (1u<<21)
static uint32_t qds_mode(void){uint32_t v;__asm__ volatile("%0=modectl":"=r"(v));return v;}
extern uint32_t qds_hvx_context_enter(uint32_t save_area);
extern void qds_hvx_context_leave(uint32_t save_area,uint32_t saved_ssr);
#endif
#ifndef QDS_ENTRY_GUARD
#define QDS_ENTRY_GUARD 0
#endif
#if QDS_ENTRY_GUARD || QDS_PREPARED_THREADS==4
#include "qd_graph_entry.h"
#endif
#if QDS_ENTRY_GUARD
static const uint8_t qds_entry_features[12] __attribute__((used)) =
    {'Q','D','E','N','T','R','Y','1',1,0,0,0};
#endif
#if QDS_PREPARED_THREADS==4
static const uint8_t qds_thread5_feature[12] __attribute__((used)) =
    {'Q','D','T','H','R','D','5','1',1,0,0,0};
#endif
static uint64_t cycles(void){uint64_t c;__asm__ volatile("%0=upcycle":"=r"(c));return c;}
#if QDS_PRESERVE_VTCM
#include "qd_axim.h"
#ifndef QDS_AXIM_RUN
#define QDS_AXIM_RUN 0
#endif
#include <stddef.h>
_Static_assert(offsetof(QdVtcmLease,checksum_xor)==44,"host fingerprint ABI changed");
#endif
extern void qds_on_stack(void (*entry)(uint32_t),uint32_t tid,uint32_t stack);
#if QDS_PRESERVE_VTCM
static void qds_save_vtcm(uint32_t unused) {
    (void)unused;
    *(volatile uint32_t *)(ARENA+QDS_LEASE_STATUS)=qdvt_save((QdVtcmLease *)(ARENA+QDS_LEASE_STATE),
        (volatile uint8_t *)QDVT_BASE,QDVT_BASE,QDVT_BYTES,QDVT_BACKUP_BASE,(uint8_t *)QDVT_BACKUP_BASE);
}
static void qds_restore_vtcm(uint32_t unused) {
    (void)unused;
    QdVtcmLease *lease=(QdVtcmLease *)(ARENA+QDS_LEASE_STATE);
    uint32_t e=qdvt_restore_verify(lease,(volatile uint8_t *)QDVT_BASE);
    if(!e)e=qdvt_release_verified(lease);
    *(volatile uint32_t *)(ARENA+QDS_LEASE_STATUS)=e;
}
static uint32_t qds_lease_on_stack(void (*entry)(uint32_t)) {
    /* HVX spills and scalar fingerprint reductions must share coherent TCM,
     * rather than the firmware's scalar-cached DDR stack. */
    volatile uint32_t *guard=(volatile uint32_t *)0x30080000u;
    for(uint32_t i=0;i<32;i++)guard[i]=0x7154c9a3u;
    qds_on_stack(entry,0,0x30090000u);
    for(uint32_t i=0;i<32;i++)if(guard[i]!=0x7154c9a3u)return 9;
    return *(volatile uint32_t *)(ARENA+QDS_LEASE_STATUS);
}
#endif
__attribute__((section(".text.entry"))) void payload(void) {
    uint32_t tid;__asm__ volatile("%0=htid":"=r"(tid));
#if QDS_PREPARED_THREADS==4
    if(tid>2 && tid!=5)return;
#else
    if(tid>=3)return;
#endif
    uint32_t logical=qds_logical_tid(tid);
    volatile uint32_t *a=(volatile uint32_t *)ARENA,*sync=(volatile uint32_t *)(ARENA+3584);
    QdoMap *map=(QdoMap *)(ARENA+QDO_STATE);
    const QdsConfig *cfg=(const QdsConfig *)(ARENA+QDS_CONFIG);
#if QDS_ENTRY_GUARD
    /* A callback can be invoked while the host is still preparing its arena.
     * Reject unpublished/foreign commands before any memory ownership change.
     * A valid nonzero sequence also prevents followers passing the initial
     * zero-valued sync word before the master publishes initialization. */
    if(!boot_command_valid(a) || !boot_config_valid(cfg)) {
        if(!tid) {
            volatile uint32_t *result=(volatile uint32_t *)(ARENA+QDS_RESULT);
            result[0]=QDS_MAGIC;result[1]=1;
        }
        volatile QdStatus *st=(volatile QdStatus *)(ARENA+QD_STATUS_OFFSET)+tid;
        st->error=1;st->rows=0;st->reserved=QDC_EXITED;
        __asm__ volatile("barrier":::"memory");st->done_sequence=a[2];
        return;
    }
    const uint32_t entry_sequence=a[2];
    /* Do not borrow memory for a callback that did not launch all three
     * workers. Arrival slots are generation-tagged and written only by their
     * own worker; the master never clears a follower's published arrival. */
    sync[8+logical]=entry_sequence;
    __asm__ volatile("barrier":::"memory");
#endif
#if QDS_PRESERVE_VTCM
    QdVtcmLease *lease=(QdVtcmLease *)(ARENA+QDS_LEASE_STATE);
    volatile uint64_t *timing=(volatile uint64_t *)(ARENA+QDS_LEASE_TIMING);
    volatile uint32_t *lease_clocks=(volatile uint32_t *)(ARENA+QDC_CLOCK_OFFSET);
    _Static_assert(sizeof(QdVtcmLease)<=128,"VTCM lease metadata overlaps timings");
#endif
    if(tid==0) {
        sync[0]=0;
        for(uint32_t i=1;i<=7;i++)sync[i]=0;
        uint32_t err=boot_config_error(cfg);
#if QDS_ENTRY_GUARD
        uint64_t arrival_deadline=cycles()+2000000000u;
#if QDS_PREPARED_THREADS==4
        /* Wait for the three stock FLOPS callbacks first. Then temporarily
         * select generic op0, which dispatches directly to the registered
         * callback without touching the built-in FLOPS table/count. */
        while(!err && !qds_entry_all_arrived(sync+8,entry_sequence,3u))
            if(cycles()>arrival_deadline)err=10;
        if(!err) {
            volatile uint32_t *work=(volatile uint32_t *)QDS_FIRMWARE_WORK;
            uint32_t saved=work[0];
            while(!err && (qds_mode()&(QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5))!=
                           (QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5))
                if(cycles()>arrival_deadline)err=11;
            if(!err && (saved!=4u || *(volatile uint32_t *)0xf1647084u==2u))err=11;
            if(!err) {
                sync[6]=saved;
                work[0]=0u;
                __asm__ volatile("barrier\n resume(%0)"::"r"(0x20u):"memory");
                while(!err && sync[11]!=entry_sequence)
                    if(cycles()>arrival_deadline)err=12;
                /* On timeout, retain op0; HT5 may still arrive late. */
                if(!err) {work[0]=saved;__asm__ volatile("barrier":::"memory");sync[5]=1u;}
            }
        }
#endif
        while(!err && !qds_entry_all_arrived(sync+8,entry_sequence,QDS_WORKER_SLOTS))
            if(cycles()>arrival_deadline)err=10;
#endif
        int reuse_clean=0;
#if defined(HEXECUTOR_TENSOR_BOOT) && QDS_PRESERVE_VTCM
        volatile uint32_t *code_size=(volatile uint32_t *)(ARENA+HXFG_BOOT_PREV_CODE_SIZE_OFFSET);
        /* A completed unmap cleaned the previous private mappings. The
         * host keeps the same private backing and never rewrites engine code. */
        reuse_clean=!err && !map->active && map->clean==QDO_CLEAN_SIG &&
            lease->magic==QDVT_MAGIC && lease->phase==2 && !lease->error &&
            *code_size==boot_code_bytes(cfg) &&
            *(volatile uint32_t *)(ARENA+HXFG_BOOT_IMMUTABLE_CODE_OFFSET)==HXFG_BOOT_IMMUTABLE_CODE_TOKEN;
        *code_size=0;
#endif
        if(!err)err=qdo_map_with_clean_reuse(map,reuse_clean);
#if QDS_PRESERVE_VTCM
        for(uint32_t i=0;i<sizeof *lease/4;i++)((uint32_t *)lease)[i]=0;
        timing[0]=timing[1]=0;
        if(!err) {
            err=clock_raise(lease_clocks);
            uint64_t started=cycles();
            if(!err)err=qds_lease_on_stack(qds_save_vtcm);
            timing[0]=cycles()-started;
#if QDS_AXIM_RUN
            /* Keep the AXI master at 750 MHz for the engine run too (Valve's
             * firmware leaves it on XO; QuRT runs it raised): restored after
             * the VTCM restore below, or on any error here. */
            if(err){uint32_t ce=clock_restore(lease_clocks);(void)ce;}
#else
            uint32_t ce=clock_restore(lease_clocks);if(!err)err=ce;
#endif
            if(err)err+=32;
        }
#endif
        if(!err) {
            volatile uint32_t *w=(volatile uint32_t *)QDS_WORK_L2;
            for(uint32_t i=0;i<sizeof(QdsWork)/4;i++)w[i]=0;
#ifdef QDS_EYE_SAFE
            /* Zero the tensor engine's Shared struct at 0x300f0000 before
             * releasing workers 1..2 so they never read stale ready/op state. */
            volatile uint32_t *shared=(volatile uint32_t *)0x300f0000u;
            for(uint32_t i=0;i<32;i++)shared[i]=0;
#endif
            if(!reuse_clean) {
                for(uint32_t p=QDO_BASE;p<QDO_BASE+boot_code_bytes(cfg);p+=32) {
                    __asm__ volatile("dcinva(%0)\n icinva(%0)"::"r"(p):"memory");
                }
            }
            __asm__ volatile("isync":::"memory");
#if defined(HEXECUTOR_TENSOR_BOOT) && QDS_PRESERVE_VTCM
            *code_size=boot_code_bytes(cfg);
#endif
        }
        sync[QDS_SYNC_ERROR]=err;
        __asm__ volatile("barrier":::"memory");sync[0]=a[2];
    } else {
        uint64_t end=cycles()+2000000000u;
        while(sync[0]!=a[2])if(cycles()>end)return;
    }
    __asm__ volatile("barrier":::"memory");
    if(!sync[QDS_SYNC_ERROR]) {
        /* L2 mode too: the engine switches worker 0 to a DDR stack only
         * inside its cache lease (qd_l2_cache.h). */
        volatile uint32_t *guard;
#if QDS_PREPARED_THREADS==4
        if(logical==3)guard=(volatile uint32_t *)QDS_HTID5_STACK_BOTTOM;
        else
#endif
            guard=(volatile uint32_t *)(0x30080000u+logical*0x10000u);
        for(uint32_t i=0;i<32;i++)guard[i]=0x7154c9a3u;
#if QDS_PREPARED_THREADS==4
        if(logical==3) {
            uint32_t saved_ssr=0;
            if(qds_mode()&QDS_FIRMWARE_WAIT3) {
                saved_ssr=qds_hvx_context_enter(QDS_HTID5_HVX_STATE);
                qds_on_stack((void (*)(uint32_t))QDO_BASE,tid,QDS_HTID5_STACK_TOP);
                qds_hvx_context_leave(QDS_HTID5_HVX_STATE,saved_ssr);
            } else sync[QDS_SYNC_ERROR]=14;
        } else
#endif
            qds_on_stack((void (*)(uint32_t))QDO_BASE,tid,0x30090000u+logical*0x10000u);
        for(uint32_t i=0;i<32;i++)if(guard[i]!=0x7154c9a3u)sync[QDS_SYNC_ERROR]=9;
    }
    __asm__ volatile("barrier":::"memory");sync[1+logical]=1;
    if(tid==0) {
        uint64_t end=cycles()+2000000000u;
        for(uint32_t i=2;i<=QDS_WORKER_SLOTS;i++)
            while(!sync[i])if(cycles()>end){sync[QDS_SYNC_ERROR]=8;return;}
        uint32_t err=0;
#if QDS_PRESERVE_VTCM
        if(lease->phase==1) {
            err=clock_raise(lease_clocks);
            uint64_t started=cycles();
            if(!err)err=qds_lease_on_stack(qds_restore_vtcm);
            timing[1]=cycles()-started;
            uint32_t ce=clock_restore(lease_clocks);if(!err)err=ce;
            if(err){sync[QDS_SYNC_ERROR]=64+err;}
        } else if(lease->magic==QDVT_MAGIC && lease->phase!=2) {
            err=QDVT_BAD_STATE;sync[QDS_SYNC_ERROR]=64+err;
        }
#endif
#if QDS_AXIM_RUN
        {uint32_t ce=clock_restore(lease_clocks);if(ce && !err){err=ce;sync[QDS_SYNC_ERROR]=64+ce;}}
#endif
        /* A failed memory restore retains the private mapping and snapshot
         * for host-directed recovery. All workers still quiesce normally. */
        if(!err){err=qdo_unmap(map);if(err)sync[QDS_SYNC_ERROR]=err;}
        __asm__ volatile("barrier":::"memory");sync[0]=0xffffffffu;
    } else while(sync[0]!=0xffffffffu) {}
    volatile QdStatus *st=(volatile QdStatus *)(ARENA+QD_STATUS_OFFSET)+tid;
#if QDS_PREPARED_THREADS==4
    if(tid==0 && sync[5]) {
        uint64_t end=cycles()+2000000000u;
        while(st[5].done_sequence!=a[2] ||
              (qds_mode()&(QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5))!=
              (QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5))
            if(cycles()>end){sync[QDS_SYNC_ERROR]=13;break;}
        /* Do not restore op4 unless both callback completion and firmware
         * return-to-WAIT are proven. A failed proof requires host retention. */
        if(st[5].done_sequence==a[2] &&
           (qds_mode()&(QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5))==
           (QDS_FIRMWARE_WAIT3|QDS_FIRMWARE_WAIT5)) {
            *(volatile uint32_t *)QDS_FIRMWARE_WORK=sync[6];
            __asm__ volatile("barrier":::"memory");
        }
    }
#endif
    st->error=sync[QDS_SYNC_ERROR];st->rows=0;st->reserved=QDC_EXITED;
    __asm__ volatile("barrier":::"memory");st->done_sequence=a[2];
}
