/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx loop_label_paced.inc / reghook.c architecture)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Hardware-safe in-process PS5 FG HDMI Flip Pacer with Two-Tier VideoOut
 * Scanout Buffer Registration (Tier A dynamic set + Tier B ride-along GOT hook)
 * and zero-CPU-copy GPU scanout target descriptors.
 */

#include "flip_pacer.h"
#include "gy06_capture.h"
#include "gy25_segment.h"
#include "ps5vk/ps5vk_opti.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __PROSPERO__
#include <sys/mman.h>

extern uint32_t *sceAgcCbReleaseMem(void *buf,
                                    uint8_t event,
                                    int16_t ctrl,
                                    uint64_t a,
                                    int8_t b,
                                    void *c,
                                    uint32_t d,
                                    uint64_t e,
                                    uint16_t f,
                                    uint16_t g,
                                    int8_t h,
                                    int32_t i) __attribute__((weak));
extern uint32_t *sceAgcCbNop(void *cb, uint32_t num_dwords) __attribute__((weak));
extern int32_t   sceAgcDriverSubmitDcb(const OptiAgcSubmitDesc *desc) __attribute__((weak));
extern int32_t   sceAgcSuspendPoint(void) __attribute__((weak));
extern int32_t sceVideoOutSubmitFlip(int32_t handle,
                                     int32_t buffer_index,
                                     int32_t flip_mode,
                                     int64_t flip_arg) __attribute__((weak));
extern int32_t sceVideoOutGetFlipStatus(int32_t handle,
                                        uint64_t status[16]) __attribute__((weak));
extern int32_t sceVideoOutWaitVblank(int32_t handle) __attribute__((weak));
extern int32_t sceVideoOutSetFlipRate(int32_t handle, int32_t rate) __attribute__((weak));
extern void    sceVideoOutSetBufferAttribute2(void    *attr80,
                                              uint64_t pixel_format,
                                              uint32_t tiling_mode,
                                              uint32_t width,
                                              uint32_t height,
                                              uint64_t opt,
                                              uint32_t dcc_opt,
                                              uint64_t rsv4) __attribute__((weak));
extern int32_t sceVideoOutRegisterBuffers2(int32_t handle,
                                           int32_t set_index,
                                           int32_t start_index,
                                           void   *buffers,
                                           int32_t count,
                                           void   *attr80,
                                           int32_t category,
                                           void   *option) __attribute__((weak));
extern int32_t sceVideoOutUnregisterBuffers(int32_t handle,
                                            int32_t set_index) __attribute__((weak));
extern int32_t sceVideoOutIsFlipPending(int32_t handle) __attribute__((weak));
extern int32_t sceVideoOutGetResolutionStatus(int32_t handle,
                                              void   *status_out) __attribute__((weak));
extern int32_t sceVideoOutIsOutputSupported(int32_t     handle,
                                            uint32_t    mode,
                                            const void *a,
                                            const void *b,
                                            const void *c) __attribute__((weak));
extern int32_t sceVideoOutConfigureOutput(int32_t     handle,
                                          uint32_t    mode,
                                          const void *a,
                                          const void *b,
                                          const void *c) __attribute__((weak));
extern int64_t sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t *) __attribute__((weak));
extern int32_t sceKernelMapDirectMemory(void **, size_t, int, int, int64_t, size_t) __attribute__((weak));
extern int32_t sceKernelMunmap(void *, size_t) __attribute__((weak));
extern int32_t sceKernelReleaseDirectMemory(int64_t, size_t) __attribute__((weak));
extern int32_t sceKernelQueryMemoryProtection(const void *addr,
                                              void      **start,
                                              void      **end,
                                              uint32_t   *prot) __attribute__((weak));
extern uint64_t sceKernelGetTscFrequency(void) __attribute__((weak));
#endif

static void    pacer_drain_before_passthrough(OptiFlipPacer *p);
static int32_t prism5_vo_reg_bufs2_hook(int32_t handle,
                                        int32_t set_index,
                                        int32_t start_index,
                                        void   *buffers,
                                        int32_t count,
                                        void   *attr80,
                                        int32_t category,
                                        void   *option);

static inline void pacer_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

typedef int32_t (*OptiPacerAllocDirectFn)(int64_t, int64_t, size_t, size_t, int, int64_t *);
typedef int32_t (*OptiPacerMapDirectFn)(void **, size_t, int, int, int64_t, size_t);
typedef int32_t (*OptiPacerReleaseDirectFn)(int64_t, size_t);

#define OPTI_PACER_DEFAULT_TSC_HZ  UINT64_C(1596300119)
#define OPTI_PACER_VBLANK_60_NS    UINT64_C(16683333)
#define OPTI_PACER_VBLANK_120_NS   UINT64_C(8341666)
#define OPTI_PACER_LABEL_TIMEOUT   UINT64_C(120000000) /* 120 ms ceiling */
#define OPTI_PACER_BP_TIMEOUT      UINT64_C(20000000)  /* 20 ms hook back-pressure ceiling */
#define OPTI_PACER_DRAIN_VBLANKS   120u

static OptiFlipPacer *volatile g_active_pacer = NULL;

/* =========================================================================
 * Lock-Free Detail String Seqlock
 * ========================================================================= */
static void pacer_set_detail(OptiFlipPacer *p, const char *fmt, ...) {
    char     tmp[64];
    va_list  ap;
    uint32_t s;
    if (!p || !fmt) {
        return;
    }
    memset(tmp, 0, sizeof(tmp));
    va_start(ap, fmt);
    (void)vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);

    for (;;) {
        s = __atomic_load_n(&p->detail_seq, __ATOMIC_ACQUIRE);
        if ((s & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        if (__atomic_compare_exchange_n(&p->detail_seq, &s, s + 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
        pacer_cpu_pause();
    }
    memcpy(p->detail, tmp, sizeof(p->detail));
    __atomic_store_n(&p->detail_seq, s + 2u, __ATOMIC_RELEASE);
}

static void pacer_read_detail(const OptiFlipPacer *p, char out[64]) {
    unsigned int tries;
    if (!out) {
        return;
    }
    memset(out, 0, 64u);
    if (!p) {
        return;
    }
    for (tries = 0u; tries < 16u; ++tries) {
        const uint32_t s0 = __atomic_load_n(&p->detail_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        memcpy(out, p->detail, 64u);
        out[63] = '\0';
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&p->detail_seq, __ATOMIC_ACQUIRE) == s0) {
            return;
        }
        pacer_cpu_pause();
    }
}

/* =========================================================================
 * Default Platform Ops (PS5 weak SDK imports vs Host POSIX clock/nanosleep)
 * ========================================================================= */
static uint64_t default_now_ns(void *ctx) {
    const OptiFlipPacer *p = (const OptiFlipPacer *)ctx;
#ifdef __PROSPERO__
    const uint64_t ticks = __builtin_ia32_rdtsc();
    const uint64_t hz    = (p && p->cfg.tsc_hz > 0u) ? p->cfg.tsc_hz : OPTI_PACER_DEFAULT_TSC_HZ;
    return (uint64_t)(((__uint128_t)ticks * UINT64_C(1000000000)) / hz);
#else
    struct timespec ts;
    (void)p;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
    return opti_core_now_ms() * UINT64_C(1000000);
#endif
}

static void default_sleep_us(void *ctx, uint32_t us) {
    struct timespec ts;
    (void)ctx;
    if (us == 0u) {
        return;
    }
    ts.tv_sec  = (time_t)(us / 1000000u);
    ts.tv_nsec = (long)((us % 1000000u) * 1000u);
    (void)nanosleep(&ts, NULL);
}

static void default_flush_cache(const void *addr, size_t bytes) {
    opti_ps5vk_flush_cache(addr, bytes);
}

int opti_flip_pacer_dmem_type_order(uint64_t bytes, uint64_t align, int types_out[3]) {
    static const int k_types_scan[3] = { 12, 12, 0 };
    static const int k_types_ib[3]   = { 0, 0, 12 };
    const int is_ib =
        ((bytes == (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES ||
          bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES) &&
         align == OPTI_FLIP_VO_SUBMIT_ALIGN);
    const int *types = is_ib ? k_types_ib : k_types_scan;
    if (types_out) {
        types_out[0] = types[0];
        types_out[1] = types[1];
        types_out[2] = types[2];
    }
    return is_ib;
}

static int32_t default_dmem_alloc(void     *ctx,
                                  uint64_t  bytes,
                                  uint64_t  align,
                                  int64_t  *phys_out,
                                  void    **va_out) {
#ifdef __PROSPERO__
    const OptiFlipPacer          *p = (const OptiFlipPacer *)ctx;
    const OptiPacerAllocDirectFn  alloc_fn =
        (p && p->cfg.fn_alloc_direct != 0u)
            ? (OptiPacerAllocDirectFn)(uintptr_t)p->cfg.fn_alloc_direct
            : sceKernelAllocateDirectMemory;
    const OptiPacerMapDirectFn    map_fn =
        (p && p->cfg.fn_map_direct != 0u)
            ? (OptiPacerMapDirectFn)(uintptr_t)p->cfg.fn_map_direct
            : sceKernelMapDirectMemory;
    const OptiPacerReleaseDirectFn rel_fn =
        (p && p->cfg.fn_release_direct != 0u)
            ? (OptiPacerReleaseDirectFn)(uintptr_t)p->cfg.fn_release_direct
            : sceKernelReleaseDirectMemory;
    int64_t                       total = 0;
    int64_t                       phys  = -1;
    void                         *va    = NULL;
    int                           k_types[3] = { 12, 12, 0 };
    const size_t                  k_aligns[3] = {
        (size_t)(align > 0u ? align : UINT64_C(0x200000)),
        0x20000u,
        0x20000u
    };
    int                           k;

    if (!phys_out || !va_out || bytes == 0u || !alloc_fn || !map_fn) {
        return -1;
    }
    (void)opti_flip_pacer_dmem_type_order(bytes, align, k_types);
    *phys_out = -1;
    *va_out   = NULL;

    if (sceKernelGetDirectMemorySize) {
        total = sceKernelGetDirectMemorySize();
    }
    if (total <= 0 && p && p->cfg.dmem_total_bytes > 0u) {
        total = (int64_t)p->cfg.dmem_total_bytes;
    }
    if (total <= 0) {
        return -2;
    }

    {
        const size_t sz = (size_t)bytes;
        int64_t      starts[3];
        uint32_t     n_starts = 0u;
        uint32_t     si;

        if (p && p->cfg.prefer_high_dmem_band && total > (int64_t)(UINT64_C(512) << 20)) {
            const int64_t s256 = (total - (int64_t)(UINT64_C(256) << 20)) & ~INT64_C(0x1FFFFF);
            const int64_t s384 = (total - (int64_t)(UINT64_C(384) << 20)) & ~INT64_C(0x1FFFFF);
            if (s256 > 0 && (uint64_t)(total - s256) >= (uint64_t)sz) {
                starts[n_starts++] = s256;
            }
            if (s384 > 0 && s384 < s256 && (uint64_t)(total - s384) >= (uint64_t)sz) {
                starts[n_starts++] = s384;
            }
        }
        starts[n_starts++] = 0;

        for (si = 0u; si < n_starts; ++si) {
            for (k = 0; k < 3; ++k) {
                size_t a = k_aligns[k];
                if (a == 0u || (a & (a - 1u)) != 0u) {
                    a = 0x200000u;
                }
                while (a > 0x4000u && (a > sz || (sz & (a - 1u)) != 0u)) {
                    a >>= 1u;
                }
                if (a < 0x4000u) {
                    a = (sz >= 0x4000u) ? 0x4000u : 0u;
                }
                if (k == 1 && k_types[1] == k_types[0] && a >= k_aligns[0] && a > 0x4000u) {
                    a = 0x4000u;
                }
                phys = -1;
                va   = NULL;
                if (alloc_fn(starts[si], total, sz, a, k_types[k], &phys) == 0) {
                    if (map_fn(&va, sz, 0x33, 0, phys, a) == 0 && va != NULL) {
                        memset(va, 0, sz);
                        opti_ps5vk_flush_cache(va, sz);
                        *phys_out = phys;
                        *va_out   = va;
                        return 0;
                    }
                    if (rel_fn) {
                        (void)rel_fn(phys, sz);
                    }
                }
            }
        }
    }
    return -3;
#else
    (void)ctx; (void)bytes; (void)align; (void)phys_out; (void)va_out;
    return -1;
#endif
}

static void default_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
#ifdef __PROSPERO__
    const OptiFlipPacer *p = (const OptiFlipPacer *)ctx;
    const OptiPacerReleaseDirectFn rel_fn =
        (p && p->cfg.fn_release_direct != 0u)
            ? (OptiPacerReleaseDirectFn)(uintptr_t)p->cfg.fn_release_direct
            : sceKernelReleaseDirectMemory;
    if (va && bytes > 0u && sceKernelMunmap) {
        (void)sceKernelMunmap(va, (size_t)bytes);
    }
    if (phys >= 0 && bytes > 0u && rel_fn) {
        (void)rel_fn(phys, (size_t)bytes);
    }
#else
    (void)ctx; (void)phys; (void)va; (void)bytes;
#endif
}

static void fill_default_ops(OptiFlipPacer *p, const OptiFlipPacerOps *ov) {
    memset(&p->ops, 0, sizeof(p->ops));
#ifdef __PROSPERO__
    p->ops.agc_release_mem       = sceAgcCbReleaseMem;
    p->ops.agc_cb_nop            = sceAgcCbNop;
    p->ops.agc_submit_dcb        = sceAgcDriverSubmitDcb;
    p->ops.agc_suspend_point     = sceAgcSuspendPoint;
    p->ops.vo_submit_flip        = sceVideoOutSubmitFlip;
    p->ops.vo_get_flip_status    = sceVideoOutGetFlipStatus;
    p->ops.vo_wait_vblank        = sceVideoOutWaitVblank;
    p->ops.vo_set_flip_rate      = sceVideoOutSetFlipRate;
    p->ops.vo_set_buf_attr2      = sceVideoOutSetBufferAttribute2;
    p->ops.vo_register_buffers2  = sceVideoOutRegisterBuffers2;
    p->ops.vo_unregister_buffers = sceVideoOutUnregisterBuffers;
    p->ops.vo_is_flip_pending     = sceVideoOutIsFlipPending;
    p->ops.vo_get_res_status      = sceVideoOutGetResolutionStatus;
    p->ops.vo_is_output_supported = sceVideoOutIsOutputSupported;
    p->ops.vo_configure_output    = sceVideoOutConfigureOutput;
#endif
    if (p->cfg.orig_set_flip_rate_va != 0u) {
        p->ops.vo_set_flip_rate = (OptiVoSetFlipRateFn)(uintptr_t)p->cfg.orig_set_flip_rate_va;
    }
    if (p->cfg.fn_vo_is_output_supp != 0u) {
        p->ops.vo_is_output_supported = (OptiVoIsOutputSuppFn)(uintptr_t)p->cfg.fn_vo_is_output_supp;
    }
    if (p->cfg.fn_vo_configure_output != 0u) {
        p->ops.vo_configure_output = (OptiVoConfigureOutFn)(uintptr_t)p->cfg.fn_vo_configure_output;
    }
    if (p->cfg.fn_agc_submit_dcb != 0u) {
        p->ops.agc_submit_dcb = (OptiAgcSubmitDcbFn)(uintptr_t)p->cfg.fn_agc_submit_dcb;
    }
    if (p->cfg.fn_agc_suspend_point != 0u) {
        p->ops.agc_suspend_point = (OptiAgcSuspendPointFn)(uintptr_t)p->cfg.fn_agc_suspend_point;
    }
    p->ops.dmem_alloc  = default_dmem_alloc;
    p->ops.dmem_free   = default_dmem_free;
    p->ops.now_ns      = default_now_ns;
    p->ops.sleep_us    = default_sleep_us;
    p->ops.flush_cache = default_flush_cache;
    p->ops.ctx         = p;

    if (ov) {
        if (ov->agc_release_mem)       { p->ops.agc_release_mem       = ov->agc_release_mem; }
        if (ov->agc_cb_nop)            { p->ops.agc_cb_nop            = ov->agc_cb_nop; }
        if (ov->agc_submit_dcb)        { p->ops.agc_submit_dcb        = ov->agc_submit_dcb; }
        if (ov->agc_suspend_point)     { p->ops.agc_suspend_point     = ov->agc_suspend_point; }
        if (ov->vo_submit_flip)        { p->ops.vo_submit_flip        = ov->vo_submit_flip; }
        if (ov->vo_get_flip_status)    { p->ops.vo_get_flip_status    = ov->vo_get_flip_status; }
        if (ov->vo_wait_vblank)        { p->ops.vo_wait_vblank        = ov->vo_wait_vblank; }
        if (ov->vo_set_flip_rate)      { p->ops.vo_set_flip_rate      = ov->vo_set_flip_rate; }
        if (ov->vo_set_buf_attr2)      { p->ops.vo_set_buf_attr2      = ov->vo_set_buf_attr2; }
        if (ov->vo_register_buffers2)  { p->ops.vo_register_buffers2  = ov->vo_register_buffers2; }
        if (ov->vo_unregister_buffers) { p->ops.vo_unregister_buffers = ov->vo_unregister_buffers; }
        if (ov->vo_is_flip_pending)     { p->ops.vo_is_flip_pending     = ov->vo_is_flip_pending; }
        if (ov->vo_get_res_status)      { p->ops.vo_get_res_status      = ov->vo_get_res_status; }
        if (ov->vo_is_output_supported) { p->ops.vo_is_output_supported = ov->vo_is_output_supported; }
        if (ov->vo_configure_output)    { p->ops.vo_configure_output    = ov->vo_configure_output; }
        if (ov->dmem_alloc)            { p->ops.dmem_alloc            = ov->dmem_alloc; }
        if (ov->dmem_free)             { p->ops.dmem_free             = ov->dmem_free; }
        if (ov->now_ns)                { p->ops.now_ns                = ov->now_ns; }
        if (ov->sleep_us)              { p->ops.sleep_us              = ov->sleep_us; }
        if (ov->flush_cache)           { p->ops.flush_cache           = ov->flush_cache; }
        if (ov->on_flip_dcb_probe)     { p->ops.on_flip_dcb_probe     = ov->on_flip_dcb_probe; }
        if (ov->ctx)                   { p->ops.ctx                   = ov->ctx; }
    }
}

static uint64_t pacer_now_ns(const OptiFlipPacer *p) {
    if (p && p->ops.now_ns) {
        return p->ops.now_ns(p->ops.ctx);
    }
    return 0u;
}

static void pacer_sleep_us(const OptiFlipPacer *p, uint32_t us) {
    if (p && p->ops.sleep_us) {
        p->ops.sleep_us(p->ops.ctx, us);
    }
}

/* Generated flips are optional. Stop submitting them once presentation is
 * disabled, paused, stopped or waiting for GPU recovery, including after a
 * pacing wait or a flip retry. Real frames still drain and present. */
static int pacer_gen_submit_allowed(const OptiFlipPacer *p) {
    return p != NULL &&
           (!p->cfg.gy05_capture || __atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE)) &&
           __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) != 0 &&
           __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) == 0 &&
           __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) == 0 &&
           __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) == 0 &&
           __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) == 0;
}

/* Precision spin-tail sleeper: coarse <= 2 ms chunks down to (target - 1.5 ms), then tight pause
 * spin with host virtual-clock fallback (if clock only advances inside sleep_us, never hang!). */
static void pacer_sleep_until_ns(OptiFlipPacer *p,
                                 uint64_t       target_ns,
                                 int            abort_on_backlog,
                                 uint64_t       cur_seq) {
    uint64_t now;
    int      paced = 0;

    if (!p || target_ns == 0u) {
        return;
    }
    now = pacer_now_ns(p);
    if (now == 0u || now >= target_ns) {
        return;
    }

    /* Keep the conservative tail for short waits and coarse timers. Only
     * shorten it after a full sleep in this same wait woke close to target. */
    uint64_t tail_ns = UINT64_C(1500000);
    int coarse = 0;
    while (now < target_ns && (target_ns - now) > tail_ns) {
        uint64_t rem_ns;
        uint64_t sleep_ns;
        uint32_t chunk_us;
        uint64_t before;
        if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            goto done;
        }
        if (abort_on_backlog &&
            __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE) > cur_seq + 2u) {
            goto done;
        }
        rem_ns   = target_ns - now;
        sleep_ns = rem_ns - tail_ns;
        /* A sub-microsecond remainder after rounding cannot be slept.
         * Do not turn it into another 100 us wakeup. */
        if (sleep_ns < UINT64_C(1000)) break;
        /* On the shorter tail, rounding up a tiny last sleep would eat
         * into the 1.25 ms reserve for a single unexpectedly late wake. */
        if (tail_ns == UINT64_C(1250000) && sleep_ns < UINT64_C(100000)) break;
        chunk_us = (sleep_ns > UINT64_C(2000000)) ? 2000u : (uint32_t)(sleep_ns / UINT64_C(1000));
        if (chunk_us < 100u) {
            chunk_us = 100u;
        }
        before = now;
        pacer_sleep_us(p, chunk_us);
        paced = 1;
        now   = pacer_now_ns(p);
        if (now <= before) {
            goto done; /* Non-advancing mock clock: never hang */
        }
        const uint64_t requested = (uint64_t)chunk_us * 1000u;
        if (now - before > requested + UINT64_C(250000)) {
            coarse = 1;
            tail_ns = UINT64_C(1500000);
        } else if (!coarse && chunk_us == 2000u && now - before >= requested) {
            tail_ns = UINT64_C(1250000);
        }
    }

    {
        uint64_t prev_now = now;
        uint32_t same_cnt = 0u;
        while (now < target_ns) {
            if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
                __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
                break;
            }
            if (abort_on_backlog &&
                __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE) > cur_seq + 2u) {
                break;
            }
            pacer_cpu_pause();
            paced = 1;
            now   = pacer_now_ns(p);
            if (now == prev_now) {
                same_cnt++;
                if (same_cnt >= 8u) {
                    /* Deterministic virtual host clock: finish remaining interval cleanly via sleep_us */
                    const uint64_t rem_ns = target_ns - now;
                    const uint32_t rem_us = (uint32_t)(rem_ns / UINT64_C(1000));
                    if (rem_us == 0u) {
                        break;
                    }
                    pacer_sleep_us(p, rem_us);
                    now = pacer_now_ns(p);
                    if (now <= prev_now) {
                        break;
                    }
                    same_cnt = 0u;
                }
            } else {
                same_cnt = 0u;
            }
            prev_now = now;
        }
    }

done:
    if (paced) {
        __atomic_fetch_add(&p->stat_pace_sleeps, 1u, __ATOMIC_RELAXED);
    }
}

static int pacer_verified_120(const OptiFlipPacer *p) {
    return p &&
           __atomic_load_n(&p->refresh_measured, __ATOMIC_ACQUIRE) &&
           (__atomic_load_n(&p->adaptive_verified_120, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->vrr_verified_120, __ATOMIC_ACQUIRE));
}

uint64_t opti_flip_pacer_base_period_ns(const OptiFlipPacer *p, uint32_t eff_mult) {
    const uint32_t hz     = p ? __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE) : 60u;
    const uint64_t vb_raw = p ? __atomic_load_n(&p->vblank_ns, __ATOMIC_RELAXED) : 0u;
    const uint64_t vblank = (vb_raw > 0u)
                                ? vb_raw
                                : ((hz >= 100u) ? OPTI_PACER_VBLANK_120_NS : OPTI_PACER_VBLANK_60_NS);
    if (!p || hz < 100u) {
        return vblank * 2u; /* 60 Hz panel: 30 FPS base (33.37 ms) */
    }
    {
        const int32_t  raw       = __atomic_load_n(&p->game_raw_flip_rate, __ATOMIC_ACQUIRE);
        const uint8_t  forced120 = __atomic_load_n(&p->hdmi_120hz_forced, __ATOMIC_ACQUIRE);
        const uint32_t hook_mfps = __atomic_load_n(&p->stat_hook_real_mfps, __ATOMIC_ACQUIRE);
        const int      verified  = pacer_verified_120(p);
        /* A transient slow frame can make the four-vblank floor sustain
         * its own sub-45 FPS reading. Honor rate 1 on verified 120 Hz
         * for opted-in x2 sessions. Explicit 30/40 requests still win. */
        const int prefer60 = p->cfg.prefer60 && eff_mult == 2u && hz == 120u && verified;
        /* At 120 Hz a healthy x3 producer runs at 40 FPS. Counting it
         * as a sub-45 slowdown feeds a 30 FPS cap back into the pacer.
         * Respect explicit 30 FPS requests and unverified displays. */
        const int gta_x3 = p->cfg.gta_x3_cadence && eff_mult == 3u && hz == 120u &&
            hook_mfps >= 36000u && verified;
        if (raw >= 3 || (raw == 1 && forced120 && !prefer60 && !gta_x3 &&
                        hook_mfps > 0u && hook_mfps < 45000u)) {
            return vblank * 4u; /* 30 FPS game on 120 Hz (33.37 ms) */
        }
        if (raw == 2) {
            return vblank * 3u; /* 40 FPS game on 120 Hz (25.02 ms) */
        }
    }
    if (eff_mult >= 2u) {
        return vblank * (uint64_t)eff_mult;
    }
    {
        const uint64_t per = __atomic_load_n(&p->period_ns, __ATOMIC_RELAXED);
        return (per > 0u) ? per : (vblank * 3u);
    }
}

static uint32_t pacer_rot_count(const OptiFlipPacer *p) {
    uint32_t n = p ? (uint32_t)p->swap_fg_rot_count : OPTI_FLIP_SWAP_FG_PARITIES;
    if (n < OPTI_FLIP_SWAP_FG_PARITIES) {
        n = OPTI_FLIP_SWAP_FG_PARITIES;
    } else if (n > OPTI_FLIP_SWAP_FG_ROTATIONS) {
        n = OPTI_FLIP_SWAP_FG_ROTATIONS;
    }
    return n;
}

static int32_t pacer_vo_pending(const OptiFlipPacer *p, int32_t handle) {
    uint64_t st[16];
    if (!p || !p->ops.vo_get_flip_status || handle < 0) {
        return 0;
    }
    memset(st, 0, sizeof(st));
    if (p->ops.vo_get_flip_status(handle, st) != 0) {
        return 0;
    }
    /* PS5 SceVideoOutFlipStatus: flipsPending sits in upper 32 bits of st[6] */
    return (int32_t)(st[6] >> 32);
}

static int32_t pacer_vo_current_buffer(const OptiFlipPacer *p, int32_t handle) {
    uint64_t st[16];
    if (!p || !p->ops.vo_get_flip_status || handle < 0) {
        return -1;
    }
    memset(st, 0, sizeof(st));
    if (p->ops.vo_get_flip_status(handle, st) != 0) {
        return -1;
    }
    /* PS5 SceVideoOutFlipStatus: currentBuffer sits in lower 32 bits of st[7] */
    return (int32_t)(uint32_t)(st[7] & UINT64_C(0xFFFFFFFF));
}

static int pacer_wait_buf_idle(OptiFlipPacer *p, int32_t handle, int32_t buf_idx, int cancel_gen) {
    uint32_t tries = 0u;
    if (!p || handle < 0 || buf_idx < 0 || !p->ops.vo_get_flip_status) {
        return 1;
    }
    while (tries < 4u && !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        const int32_t cur = pacer_vo_current_buffer(p, handle);
        if (cancel_gen && !pacer_gen_submit_allowed(p)) {
            return 0;
        }
        if (cur != buf_idx) {
            break;
        }
        __atomic_fetch_add(&p->stat_busy_buf_waits, 1u, __ATOMIC_RELAXED);
        if (p->ops.vo_wait_vblank) {
            (void)p->ops.vo_wait_vblank(handle);
        } else {
            pacer_sleep_us(p, 1000u);
        }
        tries++;
        if (cancel_gen && !pacer_gen_submit_allowed(p)) {
            return 0;
        }
    }
    return !cancel_gen || pacer_gen_submit_allowed(p);
}

static void pacer_pace_vblank_gap(OptiFlipPacer *p, uint64_t since_ns) {
    uint64_t vblank;
    uint64_t gap_ns;
    uint64_t now;
    uint64_t rem_ns;
    if (!p || since_ns == 0u) {
        return;
    }
    /* Strictly cap gap to (vblank - 1.2 ms) so generated flips NEVER straddle a VBlank
     * boundary (straddling 8.33 ms at 120 Hz snaps to 16.67 ms and throttles real FPS). */
    {
        const uint64_t vb_raw = __atomic_load_n(&p->vblank_ns, __ATOMIC_ACQUIRE);
        vblank = (vb_raw > 0u) ? vb_raw : OPTI_PACER_VBLANK_60_NS;
    }
    gap_ns = (vblank > UINT64_C(1500000)) ? (vblank - UINT64_C(1200000)) : 0u;
    if (gap_ns > UINT64_C(20000000)) {
        gap_ns = UINT64_C(20000000);
    }
    if (gap_ns == 0u) {
        return;
    }
    now = pacer_now_ns(p);
    if (now >= since_ns && (now - since_ns) < gap_ns) {
        rem_ns = gap_ns - (now - since_ns);
        if (rem_ns >= UINT64_C(200000)) {
            pacer_sleep_us(p, (uint32_t)(rem_ns / UINT64_C(1000)));
            __atomic_fetch_add(&p->stat_pace_sleeps, 1u, __ATOMIC_RELAXED);
        }
    }
}

static int pacer_is_ps5vk_barrier(const uint32_t *w) {
    return w[0] == OPTI_PS5VK_RELEASE_MEM_HDR &&
           (w[1] == OPTI_PS5VK_BARRIER_EVENT_WORD || w[1] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD) &&
           w[2] == OPTI_PS5VK_BARRIER_DATA_SEL &&
           w[8] == OPTI_PS5VK_WAIT_REG_MEM64_HDR &&
           (w[9] | 0x100u) == OPTI_PS5VK_WAIT_GEQUAL_PFP &&
           w[10] == w[3] && w[11] == w[4] && w[12] == w[5] && w[13] == 0u;
}

static uint64_t pacer_swap_fg_fence_va(const OptiFlipPacer *p) {
    if (!p) {
        return 0u;
    }
#ifdef __PROSPERO__
    /* Dedicated 64-bit fence slot at OPTI_SYNC_OFF_LABEL + 0x10 (0x1090 in 16 KiB sync page) */
    return (p->cfg.gpu_label_va != 0u) ? (p->cfg.gpu_label_va + UINT64_C(0x10)) : 0u;
#else
    return (uint64_t)(uintptr_t)&p->swap_fg_fence_mem;
#endif
}

static uint64_t pacer_vo_fg_fence_va(const OptiFlipPacer *p) {
    if (!p) {
        return 0u;
    }
#ifdef __PROSPERO__
    /* Dedicated 64-bit fence slot for worker VO submits at OPTI_SYNC_OFF_LABEL + 0x18 (0x1098) */
    return (p->cfg.gpu_label_va != 0u) ? (p->cfg.gpu_label_va + UINT64_C(0x18)) : 0u;
#else
    return (uint64_t)(uintptr_t)&p->host_vo_fg_fence_mem;
#endif
}

static uint64_t pacer_vo_fg_label_va(const OptiFlipPacer *p) {
    if (!p) {
        return 0u;
    }
#ifdef __PROSPERO__
    /* Dedicated 32-bit worker-submitted AGC-fallback FG label at OPTI_SYNC_OFF_LABEL + 0x08 (0x1088) */
    return (p->cfg.gpu_label_va != 0u) ? (p->cfg.gpu_label_va + UINT64_C(0x08)) : 0u;
#else
    return (uint64_t)(uintptr_t)&p->host_vo_fg_label_mem;
#endif
}

uint64_t opti_flip_pacer_fg_ts_start_va(const OptiFlipPacer *p, uint32_t slot) {
    if (!p || slot >= OPTI_FLIP_MAX_SWAP_BUFS) {
        return 0u;
    }
#ifdef __PROSPERO__
    /* 4 pairs x 16B inside sync page [0x10A0..0x10DF], strictly below OPTI_SYNC_OFF_TS_HD (0x1100) */
    return (p->cfg.gpu_label_va != 0u)
               ? (p->cfg.gpu_label_va + UINT64_C(0x20) + (uint64_t)slot * UINT64_C(16))
               : 0u;
#else
    return (uint64_t)(uintptr_t)&p->fg_ts_start_mem[slot];
#endif
}

uint64_t opti_flip_pacer_fg_ts_end_va(const OptiFlipPacer *p, uint32_t slot) {
    if (!p || slot >= OPTI_FLIP_MAX_SWAP_BUFS) {
        return 0u;
    }
#ifdef __PROSPERO__
    return (p->cfg.gpu_label_va != 0u)
               ? (p->cfg.gpu_label_va + UINT64_C(0x28) + (uint64_t)slot * UINT64_C(16))
               : 0u;
#else
    return (uint64_t)(uintptr_t)&p->fg_ts_end_mem[slot];
#endif
}

static void pacer_harvest_fg_ts(OptiFlipPacer *p, int8_t fg_ts_slot) {
    uint32_t slot;
    uint64_t start_va;
    uint64_t end_va;
    uint64_t t0;
    uint64_t t1;
    uint64_t span_ticks;
    uint32_t sample_ns;
    uint32_t prev_ema;
    uint32_t next_ema;

    if (!p || fg_ts_slot < 0 || fg_ts_slot >= (int8_t)OPTI_FLIP_MAX_SWAP_BUFS) {
        return;
    }
    slot     = (uint32_t)fg_ts_slot;
    start_va = opti_flip_pacer_fg_ts_start_va(p, slot);
    end_va   = opti_flip_pacer_fg_ts_end_va(p, slot);
    if (start_va == 0u || end_va == 0u) {
        return;
    }
    if (p->ops.flush_cache) {
        p->ops.flush_cache((const void *)(uintptr_t)start_va, sizeof(uint64_t));
        p->ops.flush_cache((const void *)(uintptr_t)end_va, sizeof(uint64_t));
    }
    t0 = *(const volatile uint64_t *)(uintptr_t)start_va;
    t1 = *(const volatile uint64_t *)(uintptr_t)end_va;
    if (t0 == 0u || t1 <= t0 ||
        t0 == __atomic_load_n(&p->fg_ts_last_start[slot], __ATOMIC_RELAXED)) {
        return;
    }
    span_ticks = t1 - t0;
    if (span_ticks >= OPTI_GPU_TS_SPAN_MAX) {
        return; /* Reject wrap / suspend outliers (> 200 ms) */
    }
    __atomic_store_n(&p->fg_ts_last_start[slot], t0, __ATOMIC_RELAXED);
    /* 100 MHz GPU clock -> 10 ns per tick; span_ticks < 2e7 -> sample_ns < 2e8 (no overflow) */
    sample_ns = (uint32_t)(span_ticks * UINT64_C(10));
    prev_ema  = __atomic_load_n(&p->fg_gpu_ns_ema, __ATOMIC_ACQUIRE);
    next_ema  = (prev_ema == 0u)
                    ? sample_ns
                    : (uint32_t)(((uint64_t)prev_ema * 7u + (uint64_t)sample_ns) / 8u);
    __atomic_store_n(&p->fg_gpu_ns_ema, next_ema, __ATOMIC_RELEASE);
    __atomic_fetch_add(&p->stat_fg_ts_samples, 1u, __ATOMIC_RELAXED);
}

static void pacer_record_fps_sample(OptiFlipPacer *p, uint64_t now_ns, uint32_t gen_presented) {
    uint32_t w;
    uint32_t cnt;
    uint32_t start;
    uint32_t i;
    uint64_t first_ts  = 0u;
    uint64_t prev_ts   = 0u;
    uint64_t last_ts   = 0u;
    uint32_t valid_n   = 0u;
    uint64_t sum_gen   = 0u;
    uint32_t gen_mfps  = 0u;
    uint32_t real_mfps = 0u;

    if (!p || now_ns == 0u) {
        return;
    }
    w = p->fps_write;
    p->fps_ts_ns[w % OPTI_FLIP_FPS_WINDOW]   = now_ns;
    p->fps_gen_cnt[w % OPTI_FLIP_FPS_WINDOW] = (uint8_t)(gen_presented > 8u ? 8u : gen_presented);
    p->fps_write = w + 1u;
    if (p->fps_count < OPTI_FLIP_FPS_WINDOW) {
        p->fps_count++;
    }

    cnt   = p->fps_count;
    start = p->fps_write - cnt;
    for (i = 0u; i < cnt; ++i) {
        const uint32_t idx = (start + i) % OPTI_FLIP_FPS_WINDOW;
        const uint64_t ts  = p->fps_ts_ns[idx];
        const uint32_t g   = p->fps_gen_cnt[idx];
        if (ts == 0u) {
            continue;
        }
        if (valid_n == 0u) {
            first_ts = ts;
            prev_ts  = ts;
            last_ts  = ts;
            valid_n  = 1u;
            sum_gen  = 0u;
        } else if (ts > prev_ts) {
            const uint64_t dt = ts - prev_ts;
            if (dt > UINT64_C(500000000)) {
                /* Rest Mode / stall gap > 500 ms: start a fresh FPS window */
                first_ts = ts;
                valid_n  = 1u;
                sum_gen  = 0u;
            } else {
                sum_gen += g;
                valid_n++;
            }
            prev_ts = ts;
            last_ts = ts;
        }
    }

    if (valid_n >= 2u && last_ts > first_ts) {
        const uint64_t span_ns = last_ts - first_ts;
        if (span_ns >= UINT64_C(1000000)) {
            double r_mfps = ((double)(valid_n - 1u) * 1e12) / (double)span_ns;
            double g_mfps = ((double)sum_gen * 1e12) / (double)span_ns;
            if (r_mfps > 1000000.0) { r_mfps = 1000000.0; }
            if (g_mfps > 1000000.0) { g_mfps = 1000000.0; }
            real_mfps = (uint32_t)(r_mfps + 0.5);
            gen_mfps  = (uint32_t)(g_mfps + 0.5);
        }
    }
    __atomic_store_n(&p->stat_gen_mfps, gen_mfps, __ATOMIC_RELEASE);
    __atomic_store_n(&p->stat_real_mfps, real_mfps, __ATOMIC_RELEASE);
    __atomic_store_n(&p->stat_fps_last_ns, now_ns, __ATOMIC_RELEASE);
}

/* Render-thread-only lock-free real flip rate tracker (zero-alloc, zero-syscall):
 * keeps real_fps truthful even during FG OFF, warmup standby, or passive dcb_probe! */
static void pacer_record_hook_fps(OptiFlipPacer *p, uint64_t now_ns) {
    uint32_t w;
    uint32_t cnt;
    uint32_t start;
    uint32_t i;
    uint64_t first_ts  = 0u;
    uint64_t prev_ts   = 0u;
    uint64_t last_ts   = 0u;
    uint32_t valid_n   = 0u;
    uint32_t real_mfps = 0u;

    if (!p || now_ns == 0u) {
        return;
    }
    w = p->hook_fps_write;
    p->hook_fps_ts_ns[w % OPTI_FLIP_FPS_WINDOW] = now_ns;
    p->hook_fps_write = w + 1u;
    if (p->hook_fps_count < OPTI_FLIP_FPS_WINDOW) {
        p->hook_fps_count++;
    }

    cnt   = p->hook_fps_count;
    start = p->hook_fps_write - cnt;
    for (i = 0u; i < cnt; ++i) {
        const uint32_t idx = (start + i) % OPTI_FLIP_FPS_WINDOW;
        const uint64_t ts  = p->hook_fps_ts_ns[idx];
        if (ts == 0u) {
            continue;
        }
        if (valid_n == 0u) {
            first_ts = ts;
            prev_ts  = ts;
            last_ts  = ts;
            valid_n  = 1u;
        } else if (ts > prev_ts) {
            const uint64_t dt = ts - prev_ts;
            if (dt > UINT64_C(500000000)) {
                first_ts = ts;
                valid_n  = 1u;
            } else {
                valid_n++;
            }
            prev_ts = ts;
            last_ts = ts;
        }
    }

    if (valid_n >= 2u && last_ts > first_ts) {
        const uint64_t span_ns = last_ts - first_ts;
        if (span_ns >= UINT64_C(1000000)) {
            double r_mfps = ((double)(valid_n - 1u) * 1e12) / (double)span_ns;
            if (r_mfps > 1000000.0) { r_mfps = 1000000.0; }
            real_mfps = (uint32_t)(r_mfps + 0.5);
        }
    }
    __atomic_store_n(&p->stat_hook_real_mfps, real_mfps, __ATOMIC_RELEASE);
    __atomic_store_n(&p->stat_hook_fps_last_ns, now_ns, __ATOMIC_RELEASE);
}

static uint32_t pacer_read_gpu_label_at(const OptiFlipPacer *p, uint64_t va) {
    if (!p || va == 0u) {
        return 0u;
    }
    if (p->ops.flush_cache) {
        p->ops.flush_cache((const void *)(uintptr_t)va, sizeof(uint32_t));
    }
    return *(const volatile uint32_t *)(uintptr_t)va;
}

static uint32_t pacer_read_gpu_label(const OptiFlipPacer *p) {
    return p ? pacer_read_gpu_label_at(p, p->cfg.gpu_label_va) : 0u;
}

static int32_t clamp_safe_flip_rate(int32_t rate) {
    /* PS5 libSceVideoOut rejects/crashes on rate >= 3 (e.g. 30 FPS games on 120 Hz HDMI).
     * Clamp any rate > 2 down to 1 (matching verified ViceTuner 120 Hz crash guard). */
    if (rate < 0) {
        return 0;
    }
    if (rate > 2) {
        return 1;
    }
    return rate;
}

static void pacer_restore_flip_rate(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    if (__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) &&
        p->last_handle >= 0 && p->ops.vo_set_flip_rate) {
        const int32_t g_rate  = __atomic_load_n(&p->game_flip_rate, __ATOMIC_ACQUIRE);
        const int32_t b_rate  = __atomic_load_n(&p->base_flip_rate, __ATOMIC_ACQUIRE);
        const int32_t restore = clamp_safe_flip_rate((g_rate >= 0) ? g_rate : b_rate);
        (void)p->ops.vo_set_flip_rate(p->last_handle, restore);
        __atomic_store_n(&p->flip_rate_unlocked, 0u, __ATOMIC_RELEASE);
    }
}

/* An interrupted sample must not authorize adaptive x3. Keep the
 * previous pacing period and bound retries just like outlier bursts. */
static void pacer_incomplete_refresh(OptiFlipPacer *p) {
    __atomic_store_n(&p->verified_native_60, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->adaptive_verified_120, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->vrr_verified_120, 0u, __ATOMIC_RELEASE);
    if (__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) return;
    if (p->refresh_invalid_retries < 3u) {
        ++p->refresh_invalid_retries;
        __atomic_store_n(&p->refresh_settle_flips, 4u, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&p->refresh_measured, 1u, __ATOMIC_RELEASE);
    }
}

static void pacer_measure_refresh_once(OptiFlipPacer *p, int32_t handle) {
    uint64_t samples[8];
    uint32_t sample_n = 0u;
    uint64_t med_dt   = 0u;
    uint64_t prev_t;
    uint64_t pub0;
    uint64_t done0;
    uint8_t  settle;
    uint32_t i;
    int      vrr_lfc_preserved = 0;
    int      bucket_matched    = 0;

    if (!p || __atomic_load_n(&p->refresh_measured, __ATOMIC_ACQUIRE) ||
        handle < 0 || !p->ops.vo_wait_vblank) {
        return;
    }
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
        return;
    }
    /* After runtime ConfigureOutput(15), let HDMI mode lock settle before measuring */
    settle = __atomic_load_n(&p->refresh_settle_flips, __ATOMIC_ACQUIRE);
    if (settle > 0u) {
        __atomic_store_n(&p->refresh_settle_flips, (uint8_t)(settle - 1u), __ATOMIC_RELEASE);
        return;
    }
    pub0  = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    done0 = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
    if (pub0 > done0 + 1u) {
        /* Defer refresh measurement while a flip burst is queued to avoid worker stall */
        __atomic_store_n(&p->refresh_settle_flips, 4u, __ATOMIC_RELEASE);
        return;
    }
    if (p->ops.vo_wait_vblank(handle) != 0) {
        pacer_incomplete_refresh(p);
        return;
    }
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (__atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE) > pub0 + 1u) {
        __atomic_store_n(&p->refresh_settle_flips, 4u, __ATOMIC_RELEASE);
        return;
    }
    prev_t = pacer_now_ns(p);
    /* Sample up to 8 consecutive vblank intervals and take the median (ignoring < 3 ms glitches):
     * a single preemption after vo_wait_vblank shortens one interval (16.67-d) and lengthens the
     * previous/next (16.67+d), which cancels cleanly in the median instead of fooling min_dt! */
    for (i = 0u; i < 8u; ++i) {
        uint64_t cur_t;
        if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            break;
        }
        /* Base CD/Shadows: finish the initial native-mode estimate as soon
         * as the existing median has three good intervals. Keep HDMI retries intact. */
        if (sample_n >= 3u &&
            (__atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE) > pub0 ||
             ((p->cfg.acs_base || p->cfg.crimson_base) && sample_n == 3u &&
              samples[0] >= 15000000u && samples[0] <= 18000000u &&
              samples[1] >= 15000000u && samples[1] <= 18000000u &&
              samples[2] >= 15000000u && samples[2] <= 18000000u &&
              !__atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE) &&
              !__atomic_load_n(&p->hdmi_120hz_forced, __ATOMIC_ACQUIRE)))) {
            break;
        }
        if (p->ops.vo_wait_vblank(handle) != 0) {
            break;
        }
        cur_t = pacer_now_ns(p);
        if (cur_t > prev_t) {
            const uint64_t dt = cur_t - prev_t;
            if (dt >= UINT64_C(3000000) && sample_n < 8u) {
                samples[sample_n++] = dt;
            }
        }
        prev_t = cur_t;
    }
    if (sample_n < 3u || __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        pacer_incomplete_refresh(p);
        return;
    }
    {
        uint32_t si;
        for (si = 1u; si < sample_n; ++si) {
            const uint64_t key = samples[si];
            uint32_t       sj  = si;
            while (sj > 0u && samples[sj - 1u] > key) {
                samples[sj] = samples[sj - 1u];
                sj--;
            }
            samples[sj] = key;
        }
        med_dt = samples[sample_n / 2u];
    }
    __atomic_store_n(&p->verified_native_60,
                     med_dt >= UINT64_C(15500000) && med_dt <= UINT64_C(17500000), __ATOMIC_RELEASE);
    if (med_dt >= UINT64_C(6000000) && med_dt <= UINT64_C(11000000)) {
        bucket_matched = 1;
        __atomic_store_n(&p->vblank_ns, med_dt, __ATOMIC_RELAXED);
        __atomic_store_n(&p->base_flip_rate, 2, __ATOMIC_RELAXED); /* 40 Hz base -> 120 Hz output */
        __atomic_store_n(&p->period_ns, med_dt * 3u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->refresh_hz, 120u, __ATOMIC_RELEASE);
        /* Truthful telemetry: display verified at 120 Hz (e.g. PS5 native or co-existing tool) */
        __atomic_store_n(&p->hdmi_120hz_state, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->refresh_remeasure_left, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->refresh_remeasure_at_ns, 0u, __ATOMIC_RELEASE);
    } else if (med_dt >= UINT64_C(15500000) && med_dt <= UINT64_C(17500000)) {
        bucket_matched = 1;
        __atomic_store_n(&p->vblank_ns, med_dt, __ATOMIC_RELAXED);
        __atomic_store_n(&p->base_flip_rate, 1, __ATOMIC_RELAXED); /* 30 Hz base -> 60 Hz output */
        __atomic_store_n(&p->period_ns, med_dt * 2u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->refresh_hz, 60u, __ATOMIC_RELEASE);
        /* Truthful telemetry: if HDMI settled at fixed 60 Hz (~16.67 ms) after ConfigureOutput(15),
         * report 60 Hz fallback AND schedule non-blocking delayed re-measure (+1.5 s, +3.5 s) in case
         * OLED/TV HDMI renegotiation finishes slightly after the initial 3-flip settle window! */
        if (__atomic_load_n(&p->hdmi_120hz_state, __ATOMIC_ACQUIRE) == 1u) {
            __atomic_store_n(&p->hdmi_120hz_state, 2u, __ATOMIC_RELEASE);
        }
        {
            const uint8_t left = __atomic_load_n(&p->refresh_remeasure_left, __ATOMIC_ACQUIRE);
            if (__atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE) && left > 0u) {
                const uint64_t delay_ns = (left >= 2u) ? UINT64_C(1500000000) : UINT64_C(3500000000);
                const uint64_t now_m    = pacer_now_ns(p);
                __atomic_store_n(&p->refresh_remeasure_left, (uint8_t)(left - 1u), __ATOMIC_RELEASE);
                if (now_m > 0u) {
                    __atomic_store_n(&p->refresh_remeasure_at_ns, now_m + delay_ns, __ATOMIC_RELEASE);
                }
            }
        }
    } else if ((med_dt > UINT64_C(11000000) && med_dt <= UINT64_C(15300000)) ||
               (med_dt >= UINT64_C(18500000) && med_dt <= UINT64_C(22000000))) {
        /* 120 Hz HDMI VRR active (mid-VRR 65..91 Hz = 11.0..15.3 ms or VRR LFC 48 Hz = 18.5..22.0 ms,
         * e.g. Space Marine 2 20,835 us / PBZ 20,845 us): fixed 60 Hz panels always land tightly in
         * [15.5, 17.5] ms, so VRR intervals classify as 120 Hz VRR even when force_120hz=0! */
        bucket_matched    = 1;
        vrr_lfc_preserved = 1;
        __atomic_store_n(&p->vblank_ns, OPTI_PACER_VBLANK_120_NS, __ATOMIC_RELAXED);
        __atomic_store_n(&p->base_flip_rate, 2, __ATOMIC_RELAXED); /* 40 Hz base -> 120 Hz output */
        __atomic_store_n(&p->period_ns, OPTI_PACER_VBLANK_120_NS * 3u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->refresh_hz, 120u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->hdmi_120hz_state, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->refresh_remeasure_left, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->refresh_remeasure_at_ns, 0u, __ATOMIC_RELEASE);
    } else if (med_dt > 0u && p->refresh_invalid_retries < 3u) {
        /* Outlier burst outside all valid refresh buckets (e.g. boot preemption): retry cleanly */
        p->refresh_invalid_retries++;
        __atomic_store_n(&p->refresh_settle_flips, 4u, __ATOMIC_RELEASE);
        return;
    }
    __atomic_store_n(&p->adaptive_verified_120, med_dt >= UINT64_C(7500000) && med_dt <= UINT64_C(9250000), __ATOMIC_RELEASE);
    __atomic_store_n(&p->vrr_verified_120, vrr_lfc_preserved ? 1u : 0u, __ATOMIC_RELEASE);
    if (bucket_matched) {
        p->refresh_invalid_retries = 0u;
    }
    if (med_dt > 0u) {
        const uint32_t hz_now  = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
        const uint8_t  bit     = (hz_now >= 100u) ? 2u : 1u;
        const uint8_t  prev_lg = __atomic_fetch_or(&p->refresh_measure_logged, bit, __ATOMIC_ACQ_REL);
        if ((prev_lg & bit) == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                           "refresh_measure: med_dt=%u us (n=%u) -> %u Hz%s (hdmi_120hz=%u, left=%u)",
                           (unsigned)(med_dt / UINT64_C(1000)),
                           (unsigned)sample_n,
                           (unsigned)hz_now,
                           vrr_lfc_preserved ? " [VRR LFC preserved]" : "",
                           (unsigned)__atomic_load_n(&p->hdmi_120hz_state, __ATOMIC_ACQUIRE),
                           (unsigned)__atomic_load_n(&p->refresh_remeasure_left, __ATOMIC_ACQUIRE));
        }
    }
    __atomic_store_n(&p->refresh_measured, 1u, __ATOMIC_RELEASE);
}

static void pacer_on_120hz_configured(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->vblank_ns, OPTI_PACER_VBLANK_120_NS, __ATOMIC_RELAXED);
    __atomic_store_n(&p->period_ns, OPTI_PACER_VBLANK_120_NS * 3u, __ATOMIC_RELAXED);
    __atomic_store_n(&p->base_flip_rate, 2, __ATOMIC_RELAXED);
    __atomic_store_n(&p->refresh_hz, 120u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->hdmi_120hz_state, 1u, __ATOMIC_RELEASE);
    /* Store settle + delayed re-measure counters BEFORE releasing refresh_measured=0 to worker! */
    __atomic_store_n(&p->refresh_remeasure_at_ns, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->refresh_remeasure_left, 2u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->refresh_settle_flips, 3u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->refresh_measured, 0u, __ATOMIC_RELEASE);
}

static int pacer_try_configure_120hz_once(OptiFlipPacer *p, int32_t handle, const char *tag) {
    OptiVoIsOutputSuppFn supp_fn;
    OptiVoConfigureOutFn cfg_fn;
    int32_t              sup = 0;
    int32_t              rc  = -1;
    uint8_t              lbit;

    if (!p || handle < 0) {
        return 0;
    }
    supp_fn = p->ops.vo_is_output_supported;
    cfg_fn  = (p->cfg.orig_configure_output_va != 0u)
                  ? (OptiVoConfigureOutFn)(uintptr_t)p->cfg.orig_configure_output_va
                  : p->ops.vo_configure_output;
    if (!supp_fn || !cfg_fn) {
        __atomic_store_n(&p->hdmi_120hz_state, 2u, __ATOMIC_RELEASE);
        return 0;
    }
    sup = supp_fn(handle, 15u, NULL, NULL, NULL);
    if (sup > 0) {
        rc = cfg_fn(handle, 15u, NULL, NULL, NULL);
    }
    lbit = (tag && tag[0] == 'p') ? 2u : 1u;
    if ((__atomic_fetch_or(&p->hdmi_120hz_logged, lbit, __ATOMIC_ACQ_REL) & lbit) == 0u) {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                       "force_120hz(%.16s): h=%d sup=%d rc=0x%08x (cfg_hook=%u)",
                       tag ? tag : "runtime",
                       (int)handle,
                       (int)sup,
                       (unsigned)rc,
                       (unsigned)p->cfg_hook_installed);
    }
    if (sup > 0 && rc >= 0) {
        const uint32_t prev_hz  = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
        const uint64_t cfg_cnt  = __atomic_load_n(&p->stat_cfg_output_calls, __ATOMIC_ACQUIRE);
        const uint32_t cfg_mode = __atomic_load_n(&p->game_last_cfg_mode, __ATOMIC_ACQUIRE);
        if (prev_hz < 100u && !(cfg_cnt > 0u && cfg_mode == 15u)) {
            __atomic_store_n(&p->hdmi_120hz_forced, 1u, __ATOMIC_RELEASE);
        }
        pacer_on_120hz_configured(p);
        return 1;
    }
    __atomic_store_n(&p->hdmi_120hz_state, 2u, __ATOMIC_RELEASE);
    return 0;
}

static int32_t pacer_submit_flip_retry(OptiFlipPacer *p,
                                       int32_t        handle,
                                       int32_t        buf_idx,
                                       int32_t        flip_mode,
                                       int64_t        flip_arg,
                                       uint32_t       max_retries,
                                       int            cancel_gen,
                                       int           *cancelled_out) {
    uint32_t tries = 0u;
    int32_t  rc;

    if (cancelled_out) {
        *cancelled_out = 0;
    }
    if (!p || !p->ops.vo_submit_flip) {
        return -1;
    }
    if (cancel_gen && !pacer_gen_submit_allowed(p)) {
        if (cancelled_out) *cancelled_out = 1;
        return -1;
    }
    rc = p->ops.vo_submit_flip(handle, buf_idx, flip_mode, flip_arg);
    while (rc == OPTI_VO_FLIP_QUEUE_FULL && tries < max_retries) {
        __atomic_fetch_add(&p->stat_queue_full_retries, 1u, __ATOMIC_RELAXED);
        if (p->ops.vo_wait_vblank) {
            (void)p->ops.vo_wait_vblank(handle);
        } else {
            pacer_sleep_us(p, 2000u);
        }
        if (cancel_gen && !pacer_gen_submit_allowed(p)) {
            if (cancelled_out) *cancelled_out = 1;
            return -1;
        }
        rc = p->ops.vo_submit_flip(handle, buf_idx, flip_mode, flip_arg);
        tries++;
    }
    return rc;
}

/* =========================================================================
 * Post-Tonemap Swapchain Capture & VideoOut Scanout Buffer Management
 * ========================================================================= */
static uint64_t calc_scanout_buf_bytes(uint32_t w, uint32_t h) {
    /* PS5 64KB_R_X tiled 4-byte-per-pixel scanout uses 128x128 texel macro-tiles! */
    const uint64_t aw  = ((uint64_t)(w > 0u ? w : 3840u) + 127u) & ~UINT64_C(127);
    const uint64_t ah  = ((uint64_t)(h > 0u ? h : 2160u) + 127u) & ~UINT64_C(127);
    const uint64_t raw = aw * ah * 4u + UINT64_C(0x10000);
    /* 2 MiB aligned: 4K (3840x2176) = 32 MiB, 1440p (2560x1536) = 16 MiB, 1080p (1920x1152) = 10 MiB */
    return (raw + UINT64_C(0x1FFFFF)) & ~UINT64_C(0x1FFFFF);
}

/* Resolve dimensions from the actual game buffer attribute (or, when a host
 * mock omits it, the registered game-buffer VA stride). Deliberately never use
 * the monitor/VideoOut output resolution: a 1440p/1080p game buffer can be
 * presented on a 4K display and must still match its own LSFG graph size. */
static void pacer_resolve_swapchain_dims(const OptiVideoOutBuffer *gb,
                                         int32_t                   count,
                                         const void               *attr80,
                                         uint32_t                 *w_out,
                                         uint32_t                 *h_out) {
    uint32_t w        = 0u;
    uint32_t h        = 0u;
    uint32_t stride_w = 0u;

    /* 1. SceVideoOutBufferAttribute2 dimensions: qword 1 upper dword width,
     *    qword 2 lower dword height. */
    if (attr80) {
        uint64_t attr[10];
        uint32_t aw, ah;
        memcpy(attr, attr80, sizeof(attr));
        aw = (uint32_t)(attr[1] >> 32);
        ah = (uint32_t)(attr[2] & UINT64_C(0xffffffff));
        if (aw >= 640u && aw <= 7680u && ah >= 360u && ah <= 4320u) {
            w = aw;
            h = ah;
        }
    }

    /* 2. Cross-check actual game swapchain buffer VA stride |gb[1].data - gb[0].data|
     *    (per ViceTuner fg_runtime.c:814-820: 1080p ~8-10 MiB, 1440p ~16 MiB, 4K ~32 MiB). */
    if ((w == 0u || h == 0u) && gb && count >= 2 &&
        gb[0].data != NULL && gb[1].data != NULL) {
        const uint64_t b0   = (uint64_t)(uintptr_t)gb[0].data;
        const uint64_t b1   = (uint64_t)(uintptr_t)gb[1].data;
        const uint64_t diff = (b1 > b0) ? (b1 - b0) : (b0 - b1);
        const uint32_t mb   = (uint32_t)(diff >> 20);
        if (mb >= 4u && mb <= 40u) {
            stride_w = (mb < 12u) ? 1920u : ((mb < 24u) ? 2560u : 3840u);
        }
    }

    if (w == 0u || h == 0u) {
        if (stride_w > 0u) {
            w = stride_w;
            h = (stride_w * 9u) >> 4;
        } else {
            /* Safe 4K default so VideoOut never overruns a 4K game attr80!
             * NEVER let a display/TAA2U hint override unknown swapchain dimensions. */
            w = 3840u;
            h = 2160u;
        }
    }
    *w_out = w;
    *h_out = h;
}

/* GY: a whole readable interval, even across adjacent VMAs. Never skip a
 * hole, probe outside the range, or reduce the required span. */
static int pacer_gy_span_readable(uint64_t base, uint64_t need) {
#ifdef __PROSPERO__
    uint64_t limit, cursor;
    uint32_t segs = 0u;
    if (!base || !need || need > UINT64_MAX - base || !sceKernelQueryMemoryProtection) {
        return 0;
    }
    limit  = base + need;
    cursor = base;
    while (cursor < limit && segs < 32u) {
        void    *lo = NULL;
        void    *hi = NULL;
        uint32_t prot = 0u;
        uint64_t l, h;
        if (sceKernelQueryMemoryProtection((const void *)(uintptr_t)cursor, &lo, &hi, &prot) != 0) {
            return 0;
        }
        l = (uint64_t)(uintptr_t)lo;
        h = (uint64_t)(uintptr_t)hi;
        if (l > cursor || h <= cursor || !(prot & 1u)) {
            return 0;
        }
        cursor = (h < limit) ? h : limit;
        segs++;
    }
    return cursor == limit;
#else
    return base != 0u && need != 0u && need <= UINT64_MAX - base;
#endif
}

/* Exact Ghost of Yotei native pair validation (Douglas GY07/GY08 gates):
 * 3840x2160 SDR/HDR10 attribute, VideoOut resolution match, distinct 256B
 * aligned read-only 32 MiB surfaces. Host mocks skip native VMA query only. */
static int pacer_gy_validate_buffers(OptiFlipPacer *p, int32_t handle,
                                     const OptiVideoOutBuffer *gb, const void *attr80,
                                     uint32_t w, uint32_t h, uint8_t *hdr_out) {
    uint64_t attr[10], fmt, need;
    uint64_t va[2];
    int cls;
    if (!p || !gb || !attr80 || w != 3840u || h != 2160u) {
        return 0;
    }
    va[0] = (uint64_t)(uintptr_t)gb[0].data;
    va[1] = (uint64_t)(uintptr_t)gb[1].data;
    if (!va[0] || !va[1] || va[0] == va[1]) {
        return 0;
    }
    memcpy(attr, attr80, sizeof(attr));
    fmt = attr[4];
    if (fmt == UINT64_C(0x8000000022000000)) {
        cls = 0;
    } else if (fmt == UINT64_C(0x8100000022000000)) {
        cls = 1;
    } else {
        return 0;
    }
    if (!p->ops.vo_get_res_status || handle < 0) {
        return 0;
    }
    {
        uint32_t res[16];
        memset(res, 0, sizeof(res));
        if (p->ops.vo_get_res_status(handle, res) != 0 || res[0] != w || res[1] != h) {
            return 0;
        }
    }
    need = calc_scanout_buf_bytes(3840u, 2160u);
    if (!pacer_gy_span_readable(va[0], need) || !pacer_gy_span_readable(va[1], need)) {
        return 0;
    }
    if (hdr_out) {
        *hdr_out = (uint8_t)cls;
    }
    return 1;
}

#ifdef __PROSPERO__
/* Read-only 4096-pixel top-byte HDR10 probe (adapted from ps5-vicefx mvfg.inc:162).
 * 10-bit A2B10G10R10 has 2-bit opaque alpha (top bits >= 0xC0) over 6 varying color bits;
 * 8-bit RGBA/BGRA has constant 0xFF or 0x00 alpha across almost every pixel. */
static int pacer_probe_swap_hdr_pixels(const void *buf_va, uint32_t w, uint32_t h) {
    const volatile uint8_t *b;
    uint32_t                ah;
    uint32_t                npx;
    uint32_t                ge_c0 = 0u;
    uint32_t                ff    = 0u;
    uint32_t                i;
    const uint32_t          n     = 4096u;
    if (!buf_va || w < 640u || h < 360u) {
        return -1;
    }
    b   = (const volatile uint8_t *)buf_va;
    ah  = (h + 127u) & ~127u;
    npx = w * ah;
    if (npx < n) {
        return -1;
    }
    if (sceKernelQueryMemoryProtection) {
        void          *ms   = NULL;
        void          *me   = NULL;
        uint32_t       prot = 0u;
        const size_t   need = (size_t)npx * 4u;
        const uintptr_t va  = (uintptr_t)buf_va;
        if (sceKernelQueryMemoryProtection(buf_va, &ms, &me, &prot) != 0 ||
            (prot & 1u) == 0u ||
            (uintptr_t)ms > va || (uintptr_t)me <= va ||
            ((uintptr_t)me - va) < need) {
            return -1;
        }
    }
    for (i = 0u; i < n; ++i) {
        const uint32_t px  = (uint32_t)(((uint64_t)i * UINT64_C(2654435761) + UINT64_C(12345)) % npx);
        const uint8_t  top = b[(size_t)px * 4u + 3u];
        if (top >= 0xC0u) {
            ge_c0++;
        }
        if (top == 0xFFu) {
            ff++;
        }
    }
    if (ge_c0 >= (n * 19u) / 20u && ff < (n * 9u) / 10u) {
        return 1; /* 10-bit HDR10 */
    }
    if (ff >= (n * 19u) / 20u || ge_c0 < (n / 2u)) {
        return 0; /* 8-bit SDR */
    }
    return -1;
}
#endif

static void pacer_desc_write_begin(OptiFlipPacer *p) {
    for (;;) {
        uint32_t zero = 0u;
        while (__atomic_load_n(&p->swap_desc_lock, __ATOMIC_RELAXED) != 0u) {
            pacer_cpu_pause();
        }
        if (__atomic_compare_exchange_n(&p->swap_desc_lock, &zero, 1u,
                                        0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
            break;
        }
        pacer_cpu_pause();
    }
    (void)__atomic_add_fetch(&p->swap_desc_seq, 1u, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static void pacer_desc_write_end(OptiFlipPacer *p) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    (void)__atomic_add_fetch(&p->swap_desc_seq, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->swap_desc_lock, 0u, __ATOMIC_RELEASE);
}

static void pacer_snapshot_scanout_meta(const OptiFlipPacer *p,
                                        uint32_t            *w_out,
                                        uint32_t            *h_out,
                                        uint8_t             *hdr_out,
                                        uint32_t            *cnt_out) {
    uint32_t tries;
    uint32_t sw   = 0u;
    uint32_t sh   = 0u;
    uint8_t  shdr = 0u;
    uint32_t scnt = 0u;
    for (tries = 0u; tries < 16u; ++tries) {
        const uint32_t s1 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        uint32_t       s2;
        if ((s1 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        sw   = p->scanout_width;
        sh   = p->scanout_height;
        shdr = p->scanout_hdr;
        scnt = p->swap_buf_count;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            break;
        }
        pacer_cpu_pause();
    }
    if (w_out)   { *w_out   = sw; }
    if (h_out)   { *h_out   = sh; }
    if (hdr_out) { *hdr_out = shdr; }
    if (cnt_out) { *cnt_out = scnt; }
}

static void pacer_reg_lock(OptiFlipPacer *p) {
    if (p && p->reg_mutex_init) {
        (void)pthread_mutex_lock(&p->reg_mutex);
    }
}

static void pacer_reg_unlock(OptiFlipPacer *p) {
    if (p && p->reg_mutex_init) {
        (void)pthread_mutex_unlock(&p->reg_mutex);
    }
}

static void pacer_log_swap_cap_once(OptiFlipPacer *p, const char *src) {
    uint32_t ad[16];
    if (!p || !src || __atomic_exchange_n(&p->swap_cap_logged, 1u, __ATOMIC_ACQ_REL) != 0u) {
        return;
    }
    memset(ad, 0, sizeof(ad));
    if (p->game_attr80_valid) {
        memcpy(ad, p->game_attr80, sizeof(ad));
    }
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                   "swap_cap(%s): %ux%u c=%u s=%d h=%u m0=0x%llx a=%x,%x,%x,%x,%x,%x|%x,%x,%x,%x|%x,%x,%x,%x",
                   src,
                   (unsigned)p->scanout_width,
                   (unsigned)p->scanout_height,
                   (unsigned)p->swap_buf_count,
                   (int)p->swap_set_index,
                   (unsigned)p->scanout_hdr,
                   (unsigned long long)(uintptr_t)p->game_buf0_metadata,
                   (unsigned)ad[0], (unsigned)ad[1], (unsigned)ad[2],
                   (unsigned)ad[3], (unsigned)ad[4], (unsigned)ad[5],
                   (unsigned)ad[6], (unsigned)ad[7], (unsigned)ad[8], (unsigned)ad[9],
                   (unsigned)ad[10], (unsigned)ad[11], (unsigned)ad[12], (unsigned)ad[13]);
}

static void pacer_build_swap_descs_locked(OptiFlipPacer *p,
                                          uint32_t       w,
                                          uint32_t       h,
                                          uint8_t        hdr,
                                          uint8_t        tiled) {
    uint32_t i;
    __atomic_store_n(&p->gy12_source_gen, 0u, __ATOMIC_RELEASE);
    for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
        memset(&p->game_swap_descs[i], 0, sizeof(p->game_swap_descs[i]));
        if (i < p->swap_buf_count && p->game_swap_va[i] != NULL) {
            opti_tsharp_build_scanout(p->game_swap_descs[i].words,
                                      (uint64_t)(uintptr_t)p->game_swap_va[i],
                                      w, h, hdr ? 1 : 0, tiled ? 1 : 0);
            p->game_swap_descs[i].desc_addr = (uint64_t)(uintptr_t)p->game_swap_va[i];
            p->game_swap_descs[i].valid     = 1u;
        }
    }
}

#define GY23_META_BYTES UINT64_C(0x200000)
#define GY23_META_OFFSET 0x8000u /* same low bits as the native metadata pointer */

uint64_t opti_flip_pacer_owned_dmem_bytes(const OptiFlipPacer *p) {
    uint64_t owned;
    unsigned i;
    if (!p) {
        return 0u;
    }
    owned = (uint64_t)p->scanout_alloc_count * p->scanout_bytes;
    for (i = 0u; i < 2u; ++i) {
        if (p->gy23_meta_va[i]) {
            owned += GY23_META_BYTES;
        }
    }
    return owned;
}

static void pacer_detach_scanout_bufs(OptiFlipPacer *p) {
    uint32_t i;
    if (!p) {
        return;
    }
    pacer_desc_write_begin(p);
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        p->scanout_va[i]   = NULL;
        p->scanout_phys[i] = -1;
        memset(&p->scanout_descs[i], 0, sizeof(p->scanout_descs[i]));
    }
    p->scanout_bytes       = 0u;
    p->scanout_alloc_count = 0u;
    pacer_desc_write_end(p);
}

static void gy23_free_meta(OptiFlipPacer *p) {
    unsigned i;
    if (!p) {
        return;
    }
    for (i = 0u; i < 2u; ++i) {
        if (p->gy23_meta_va[i] && p->ops.dmem_free) {
            p->ops.dmem_free(p->ops.ctx, p->gy23_meta_phys[i], p->gy23_meta_va[i], GY23_META_BYTES);
        }
        p->gy23_meta_va[i]   = NULL;
        p->gy23_meta_phys[i] = -1;
    }
}

/* 0xFF keys mean "uncompressed" on this GPU family; variant 4 writes 0x00. */
static void gy23_fill_meta(OptiFlipPacer *p) {
    const int key = p->gy23_variant == 4u ? 0x00 : 0xFF;
    unsigned  i;
    if (!p) {
        return;
    }
    for (i = 0u; i < 2u; ++i) {
        if (!p->gy23_meta_va[i]) {
            continue;
        }
        memset(p->gy23_meta_va[i], key, (size_t)GY23_META_BYTES);
#ifdef __PROSPERO__
        opti_ps5vk_flush_cache(p->gy23_meta_va[i], GY23_META_BYTES);
#endif
    }
}

static int gy23_alloc_meta(OptiFlipPacer *p) {
    unsigned i;
    if (!p) {
        return -1;
    }
    for (i = 0u; i < 2u; ++i) {
        int64_t phys = -1;
        void   *va   = NULL;
        if (p->gy23_meta_va[i]) {
            continue;
        }
        if (!p->ops.dmem_alloc ||
            p->ops.dmem_alloc(p->ops.ctx, GY23_META_BYTES, UINT64_C(0x200000), &phys, &va) != 0 ||
            !va) {
            gy23_free_meta(p);
            return -1;
        }
        p->gy23_meta_va[i]   = va;
        p->gy23_meta_phys[i] = phys;
    }
    gy23_fill_meta(p);
    return 0;
}

static void pacer_free_scanout_bufs(OptiFlipPacer *p) {
    void    *va_copy[OPTI_FLIP_SCANOUT_COUNT];
    int64_t  phys_copy[OPTI_FLIP_SCANOUT_COUNT];
    uint64_t bytes_copy = 0u;
    uint32_t i;
    if (!p) {
        return;
    }
    pacer_desc_write_begin(p);
    bytes_copy = p->scanout_bytes;
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        va_copy[i]         = p->scanout_va[i];
        phys_copy[i]       = p->scanout_phys[i];
        p->scanout_va[i]   = NULL;
        p->scanout_phys[i] = -1;
        memset(&p->scanout_descs[i], 0, sizeof(p->scanout_descs[i]));
    }
    p->scanout_bytes       = 0u;
    p->scanout_alloc_count = 0u;
    pacer_desc_write_end(p);
    gy23_free_meta(p);

    if (bytes_copy > 0u && p->ops.dmem_free) {
        for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
            if (va_copy[i] != NULL || phys_copy[i] >= 0) {
                p->ops.dmem_free(p->ops.ctx, phys_copy[i], va_copy[i], bytes_copy);
            }
        }
    }
}

static void pacer_cancel_unclaimed_rt_append(OptiFlipPacer *p) {
    uint64_t match_va;
    uint64_t ib_va;
    uint32_t i;
    if (!p) {
        return;
    }
    /* Atomically claim any staged-but-unsubmitted append before rolling back its label.
     * If match_va is already 0, SubmitDcb already claimed/submitted the IB1 (or nothing was staged)
     * so we must NEVER roll back a live GPU drain target. */
    match_va = __atomic_exchange_n(&p->rt_append_match_va, 0u, __ATOMIC_ACQ_REL);
    if (match_va == 0u) {
        return;
    }
    __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
    ib_va = __atomic_load_n(&p->rt_append_ib_va, __ATOMIC_ACQUIRE);
    for (i = 0u; ib_va != 0u && i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
        if ((uint64_t)(uintptr_t)p->vo_submit_va[i] != ib_va) {
            continue;
        }
        {
            const uint64_t pair     = __atomic_load_n(&p->rt_label_pair[i], __ATOMIC_ACQUIRE);
            uint32_t       canceled = (uint32_t)pair;
            if (canceled != 0u) {
                __atomic_store_n(&p->rt_rejected_label, canceled, __ATOMIC_RELEASE);
                (void)__atomic_compare_exchange_n(&p->last_fg_gpu_label,
                                                  &canceled,
                                                  (uint32_t)(pair >> 32),
                                                  0,
                                                  __ATOMIC_SEQ_CST,
                                                  __ATOMIC_RELAXED);
                canceled = (uint32_t)pair;
                (void)__atomic_compare_exchange_n(&p->vo_submit_slot_lbl[i], &canceled,
                                                  0u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            }
        }
        break;
    }
}

static void pacer_reset_rt_append(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_state, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_need_bufs, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_probe_va, 0u, __ATOMIC_RELEASE);
    pacer_cancel_unclaimed_rt_append(p);
    __atomic_store_n(&p->rt_append_ib_va, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_ib_words, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_probes, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->pbz_last_probe_late, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->pbz_reset_retry, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gy25_seg_failed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gy25_seg_count, 0u, __ATOMIC_RELEASE);
    p->gy25_seg_logged = 0u;
}

typedef struct PacerFgRejectDiag {
    uint32_t epoch;
    uint32_t code;
    uint32_t n_words;
    uint32_t room_words;
    int32_t  cur_slot;
    int32_t  prev_idx;
    uint32_t rt_st;
    uint32_t probes;
} PacerFgRejectDiag;

static uint32_t pacer_fg_epoch(const OptiFlipPacer *p) {
    return p ? __atomic_load_n(&p->diag_fg_epoch, __ATOMIC_ACQUIRE) : 0u;
}

/* Reset diagnostic/standby state on an actual mode, multiplier or enable
 * transition. The render path publishes reject events lock-free (seqlock);
 * config transitions only bump the epoch so the render thread never waits.
 * reset_rt_append is used by explicit enable/pause/registration edges; mode
 * and multiplier changes leave active append state intact and let the render
 * thread retire stale probe state at the next safe hook entry. */
static void pacer_reset_fg_diag(OptiFlipPacer *p, int reset_rt_append) {
    if (!p) {
        return;
    }
    __atomic_add_fetch(&p->diag_fg_epoch, 1u, __ATOMIC_ACQ_REL);
    __atomic_store_n(&p->diag_fg_reject_logged, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->diag_fg_fallback_used, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->small_dcb_standby, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->small_dcb_logged, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->pbz_invalid_head, 0u, __ATOMIC_RELEASE);
    if (reset_rt_append) {
        pacer_reset_rt_append(p);
    }
}

/* Only a real mode/multiplier change resets diagnostics; periodic 50 ms
 * set_enabled() ticks and same-mode LSFG rebuild commits keep the current
 * diagnostic epoch and one-shot logs intact. */
static void pacer_sync_fg_mode(OptiFlipPacer *p, uint32_t fg_mode, uint32_t fg_mult) {
    uint64_t prev;
    const uint64_t want =
        ((uint64_t)fg_mode << 32) | (uint64_t)(fg_mult & 0xFFFFFFFFu);
    if (!p) {
        return;
    }
    prev = __atomic_load_n(&p->diag_fg_mode_key, __ATOMIC_RELAXED);
    if (prev == want) {
        return;
    }
    if (__atomic_compare_exchange_n(&p->diag_fg_mode_key, &prev, want, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        pacer_reset_fg_diag(p, 0);
    }
}

/* Render-thread-safe lazy probe reset after mode/multiplier changes. Never
 * cancels a staged append that SubmitDcb may still consume in this present. */
static void pacer_sync_rt_append_cfg_rt(OptiFlipPacer *p) {
    const uint32_t epoch = pacer_fg_epoch(p);
    if (!p || p->rt_append_cfg_epoch == epoch) {
        return;
    }
    if (__atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE) != 0u ||
        __atomic_load_n(&p->rt_append_active, __ATOMIC_ACQUIRE) != 0u) {
        return;
    }
    __atomic_store_n(&p->rt_append_state, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_probe_va, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->rt_append_probes, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->pbz_last_probe_late, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->pbz_reset_retry, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gy25_seg_failed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gy25_seg_count, 0u, __ATOMIC_RELEASE);
    p->gy25_seg_logged = 0u;
    p->rt_append_cfg_epoch = epoch;
}

static int pacer_read_fg_reject_diag(const OptiFlipPacer *p, PacerFgRejectDiag *out) {
    uint32_t tries;
    if (!p || !out) {
        return 0;
    }
    for (tries = 0u; tries < 4u; ++tries) {
        const uint32_t s1 = __atomic_load_n(&p->diag_fg_reject_seq, __ATOMIC_ACQUIRE);
        PacerFgRejectDiag d;
        uint32_t          s2;
        if ((s1 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        memset(&d, 0, sizeof(d));
        d.epoch      = __atomic_load_n(&p->diag_fg_reject_epoch, __ATOMIC_RELAXED);
        d.code       = __atomic_load_n(&p->diag_fg_reject_code, __ATOMIC_RELAXED);
        d.n_words    = __atomic_load_n(&p->diag_fg_reject_n, __ATOMIC_RELAXED);
        d.room_words = __atomic_load_n(&p->diag_fg_reject_room, __ATOMIC_RELAXED);
        d.cur_slot   = __atomic_load_n(&p->diag_fg_reject_cur, __ATOMIC_RELAXED);
        d.prev_idx   = __atomic_load_n(&p->diag_fg_reject_prev, __ATOMIC_RELAXED);
        s2           = __atomic_load_n(&p->diag_fg_reject_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            *out = d;
            return 1;
        }
    }
    return 0;
}

static int pacer_read_fg_standby_diag(const OptiFlipPacer *p, PacerFgRejectDiag *out) {
    uint32_t tries;
    if (!p || !out) {
        return 0;
    }
    for (tries = 0u; tries < 4u; ++tries) {
        const uint32_t s1 = __atomic_load_n(&p->diag_fg_standby_seq, __ATOMIC_ACQUIRE);
        PacerFgRejectDiag d;
        uint32_t          s2;
        if ((s1 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        memset(&d, 0, sizeof(d));
        d.epoch      = __atomic_load_n(&p->diag_fg_standby_epoch, __ATOMIC_RELAXED);
        d.code       = __atomic_load_n(&p->diag_fg_standby_code, __ATOMIC_RELAXED);
        d.n_words    = __atomic_load_n(&p->diag_fg_standby_n, __ATOMIC_RELAXED);
        d.room_words = __atomic_load_n(&p->diag_fg_standby_room, __ATOMIC_RELAXED);
        d.cur_slot   = __atomic_load_n(&p->diag_fg_standby_cur, __ATOMIC_RELAXED);
        d.prev_idx   = __atomic_load_n(&p->diag_fg_standby_prev, __ATOMIC_RELAXED);
        d.rt_st      = __atomic_load_n(&p->diag_fg_standby_rt_st, __ATOMIC_RELAXED);
        d.probes     = __atomic_load_n(&p->diag_fg_standby_probes, __ATOMIC_RELAXED);
        s2           = __atomic_load_n(&p->diag_fg_standby_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            *out = d;
            return 1;
        }
    }
    return 0;
}

static uint64_t pacer_vo_submit_need_bytes(const OptiFlipPacer *p) {
    /* Crimson and PBZ Base/Pro may switch FSR -> LSFG without restarting. Reserve
     * the aligned LSFG staging size from the first allocation so a live
     * GPU-visible slot never needs to be resized or replaced. Other titles
     * retain legacy capacity unless their actual built mode is LSFG. */
    if (p && (p->cfg.crimson_base || p->cfg.pbz_base || p->cfg.pbz_pro ||
              p->cfg.gy12_active ||
              __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_FG_LSFG)) {
        return OPTI_FLIP_LSFG_VO_SUBMIT_BYTES;
    }
    return (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES;
}

static void pacer_free_vo_submit_bufs_locked(OptiFlipPacer *p) {
    uint32_t i;
    const uint64_t bytes = (p && p->vo_submit_bytes > 0u)
                               ? (uint64_t)p->vo_submit_bytes
                               : (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES;
    if (!p) {
        return;
    }
    __atomic_store_n(&p->vo_submit_ready, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_SEQ_CST);
    pacer_cancel_unclaimed_rt_append(p);
    for (i = 0u; i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
        if ((p->vo_submit_va[i] != NULL || p->vo_submit_phys[i] >= 0) && p->ops.dmem_free) {
            p->ops.dmem_free(p->ops.ctx, p->vo_submit_phys[i], p->vo_submit_va[i], bytes);
        }
        p->vo_submit_va[i]       = NULL;
        p->vo_submit_phys[i]     = -1;
        __atomic_store_n(&p->vo_submit_slot_lbl[i], 0u, __ATOMIC_RELEASE);
    }
    p->vo_submit_bytes = 0u;
    p->vo_submit_rr = 0u;
}

static int pacer_ensure_vo_submit_bufs(OptiFlipPacer *p) {
    uint32_t i;
    uint64_t want;
    if (!p || !p->ops.dmem_alloc) {
        return 0;
    }
    want = pacer_vo_submit_need_bytes(p);
    if (want < (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES) {
        want = (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES;
    }
    if (__atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE)) {
        return (p->vo_submit_bytes >= want) ? 1 : 0;
    }
    pacer_reg_lock(p);
    if (__atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE)) {
        const int ok = (p->vo_submit_bytes >= want) ? 1 : 0;
        pacer_reg_unlock(p);
        return ok;
    }
    for (i = 0u; i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
        int64_t phys = -1;
        void   *va   = NULL;
        if (p->ops.dmem_alloc(p->ops.ctx, want, OPTI_FLIP_VO_SUBMIT_ALIGN, &phys, &va) != 0 || va == NULL) {
            /* Free only the slots already allocated with the size in `want`.
             * Release any partial result from the failed call as well. */
            uint32_t j;
            if ((va != NULL || phys >= 0) && p->ops.dmem_free) {
                p->ops.dmem_free(p->ops.ctx, phys, va, want);
            }
            for (j = 0u; j < i; ++j) {
                if (p->ops.dmem_free && (p->vo_submit_va[j] || p->vo_submit_phys[j] >= 0)) {
                    p->ops.dmem_free(p->ops.ctx, p->vo_submit_phys[j], p->vo_submit_va[j], want);
                }
                p->vo_submit_va[j]   = NULL;
                p->vo_submit_phys[j] = -1;
            }
            p->vo_submit_bytes = 0u;
            pacer_reg_unlock(p);
            return 0;
        }
        p->vo_submit_phys[i] = phys;
        p->vo_submit_va[i]   = va;
    }
    p->vo_submit_bytes = (uint32_t)want;
    __atomic_store_n(&p->vo_submit_ready, 1u, __ATOMIC_RELEASE);
    pacer_reg_unlock(p);
    return 1;
}

static int32_t pacer_find_owned_buf_slot(const OptiFlipPacer *p, int32_t buf_id) {
    uint32_t i;
    uint32_t nb;
    if (!p || buf_id < 0) {
        return -1;
    }
    nb = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
    if (nb > OPTI_FLIP_MAX_GEN_BUFS) {
        nb = OPTI_FLIP_MAX_GEN_BUFS;
    }
    for (i = 0u; i < nb; ++i) {
        if (p->gen_bufs[i] == buf_id) {
            return (int32_t)i;
        }
    }
    return -1;
}

static void pacer_reset_owned_buf_tracking(OptiFlipPacer *p) {
    uint32_t i;
    if (!p) {
        return;
    }
    for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
        __atomic_store_n(&p->gen_buf_last_flip[i], (int64_t)-1, __ATOMIC_RELEASE);
        __atomic_store_n(&p->gen_buf_in_use_seq[i], 0u, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&p->vo_flips_submitted, 0u, __ATOMIC_RELEASE);
}

static void pacer_mark_buf_flipped(OptiFlipPacer *p, int32_t buf_id) {
    uint64_t flip_no;
    int32_t  slot;
    if (!p) {
        return;
    }
    flip_no = __atomic_fetch_add(&p->vo_flips_submitted, 1u, __ATOMIC_ACQ_REL);
    slot    = pacer_find_owned_buf_slot(p, buf_id);
    if (slot >= 0) {
        __atomic_store_n(&p->gen_buf_last_flip[slot], (int64_t)flip_no, __ATOMIC_RELEASE);
    }
}

static int pacer_single_buf_idle(const OptiFlipPacer *p,
                                 int32_t              buf_id,
                                 uint64_t             cur_done,
                                 uint64_t             vo_flips,
                                 int64_t              pend,
                                 int32_t              cur_disp) {
    int32_t  slot;
    uint64_t use_seq;
    int64_t  last;

    if (buf_id < 0) {
        return 1;
    }
    slot = pacer_find_owned_buf_slot(p, buf_id);
    if (slot < 0) {
        return 1;
    }
    /* Guard 1: buffer still queued in p->ring awaiting Present Worker submit */
    use_seq = __atomic_load_n(&p->gen_buf_in_use_seq[slot], __ATOMIC_ACQUIRE);
    if (use_seq > cur_done) {
        return 0;
    }
    /* Guard 2: exact ps5-mvfg per-buffer VideoOut guard (off-screen & unqueued!) */
    last = __atomic_load_n(&p->gen_buf_last_flip[slot], __ATOMIC_ACQUIRE);
    if (last >= 0 && vo_flips > 0u) {
        if (last >= (int64_t)vo_flips - pend - 1) {
            return 0;
        }
        if (cur_disp >= 0 && cur_disp == buf_id) {
            return 0;
        }
    }
    return 1;
}

static int pacer_target_bufs_idle_snap(const OptiFlipPacer *p,
                                       uint64_t             cur_done,
                                       uint64_t             vo_flips,
                                       int64_t              pend,
                                       int32_t              cur_disp,
                                       int32_t              b0,
                                       int32_t              b1,
                                       int32_t              b2) {
    return pacer_single_buf_idle(p, b0, cur_done, vo_flips, pend, cur_disp) &&
           pacer_single_buf_idle(p, b1, cur_done, vo_flips, pend, cur_disp) &&
           pacer_single_buf_idle(p, b2, cur_done, vo_flips, pend, cur_disp);
}

static int pacer_target_bufs_idle(const OptiFlipPacer *p,
                                  int32_t              handle,
                                  uint64_t             cur_done,
                                  int32_t              b0,
                                  int32_t              b1,
                                  int32_t              b2) {
    const uint64_t vo_flips = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
    const int64_t  pend     = (vo_flips > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
    const int32_t  cur_disp = (vo_flips > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;

    return pacer_target_bufs_idle_snap(p, cur_done, vo_flips, pend, cur_disp, b0, b1, b2);
}

static void pacer_rot_age_key(const OptiFlipPacer *p,
                              int32_t              b0,
                              int32_t              b1,
                              int32_t              b2,
                              uint64_t            *max_use_out,
                              int64_t             *max_last_out) {
    const int32_t bufs[3]  = { b0, b1, b2 };
    uint64_t      max_use  = 0u;
    int64_t       max_last = -1;
    uint32_t      i;
    for (i = 0u; i < 3u; ++i) {
        const int32_t slot = pacer_find_owned_buf_slot(p, bufs[i]);
        if (slot >= 0) {
            const uint64_t u = __atomic_load_n(&p->gen_buf_in_use_seq[slot], __ATOMIC_ACQUIRE);
            const int64_t  l = __atomic_load_n(&p->gen_buf_last_flip[slot], __ATOMIC_ACQUIRE);
            if (u > max_use) {
                max_use = u;
            }
            if (l > max_last) {
                max_last = l;
            }
        }
    }
    *max_use_out  = max_use;
    *max_last_out = max_last;
}

static int pacer_wait_target_bufs_idle(OptiFlipPacer *p,
                                       int32_t        handle,
                                       int32_t        b0,
                                       int32_t        b1,
                                       int32_t        b2) {
    const uint32_t hz        = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
    const uint32_t max_tries = (hz >= 100u) ? 4u : 2u; /* 33.37 ms ceiling on both 60 Hz & 120 Hz */
    uint32_t       tries;
    const uint64_t start_ns = pacer_now_ns(p);
    for (tries = 0u; tries < max_tries; ++tries) {
        const uint64_t cur_done = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
            !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u) {
            return 0;
        }
        if (pacer_target_bufs_idle(p, handle, cur_done, b0, b1, b2)) {
            return 1;
        }
        /* Bound additional waits. A buffer retired during the last VBlank
         * is usable even if the wakeup itself crossed the deadline. */
        if (tries && pacer_now_ns(p) - start_ns >= UINT64_C(34000000)) return 0;
        __atomic_fetch_add(&p->stat_busy_buf_waits, 1u, __ATOMIC_RELAXED);
        if (p->ops.vo_wait_vblank && handle >= 0) {
            if (p->ops.vo_wait_vblank(handle) != 0) {
                break;
            }
        } else {
            break;
        }
    }
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }
    return pacer_target_bufs_idle(p, handle,
                                  __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE),
                                  b0, b1, b2);
}

static void pacer_stamp_in_use_seq(OptiFlipPacer *p, uint64_t seq, int32_t b0, int32_t b1, int32_t b2) {
    int32_t s;
    s = pacer_find_owned_buf_slot(p, b0);
    if (s >= 0) { __atomic_store_n(&p->gen_buf_in_use_seq[s], seq, __ATOMIC_RELEASE); }
    s = pacer_find_owned_buf_slot(p, b1);
    if (s >= 0) { __atomic_store_n(&p->gen_buf_in_use_seq[s], seq, __ATOMIC_RELEASE); }
    s = pacer_find_owned_buf_slot(p, b2);
    if (s >= 0) { __atomic_store_n(&p->gen_buf_in_use_seq[s], seq, __ATOMIC_RELEASE); }
}

/* Atomically release Guard 1 ownership (gen_buf_in_use_seq) immediately after vo_submit_flip +
 * pacer_mark_buf_flipped hands the buffer off to Guard 2 (last_flip/cur_disp/vo_pending). */
static void pacer_release_buf_in_use_seq(OptiFlipPacer *p, int32_t buf_id, uint64_t seq) {
    int32_t  slot;
    uint64_t exp = seq;
    if (!p || buf_id < 0 || seq == 0u) {
        return;
    }
    slot = pacer_find_owned_buf_slot(p, buf_id);
    if (slot >= 0) {
        (void)__atomic_compare_exchange_n(&p->gen_buf_in_use_seq[slot], &exp, 0u, 0,
                                          __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

static void pacer_trim_scanout_bufs(OptiFlipPacer *p, uint32_t keep_count) {
    void    *va_copy[OPTI_FLIP_SCANOUT_COUNT];
    int64_t  phys_copy[OPTI_FLIP_SCANOUT_COUNT];
    uint64_t bytes_copy = 0u;
    uint32_t i;
    if (!p || keep_count >= OPTI_FLIP_SCANOUT_COUNT) {
        return;
    }
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        va_copy[i]   = NULL;
        phys_copy[i] = -1;
    }
    pacer_desc_write_begin(p);
    if (keep_count < p->scanout_alloc_count) {
        bytes_copy = p->scanout_bytes;
        for (i = keep_count; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
            va_copy[i]         = p->scanout_va[i];
            phys_copy[i]       = p->scanout_phys[i];
            p->scanout_va[i]   = NULL;
            p->scanout_phys[i] = -1;
            memset(&p->scanout_descs[i], 0, sizeof(p->scanout_descs[i]));
        }
        p->scanout_alloc_count = keep_count;
    }
    pacer_desc_write_end(p);

    if (bytes_copy > 0u && p->ops.dmem_free) {
        for (i = keep_count; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
            if (va_copy[i] != NULL || phys_copy[i] >= 0) {
                p->ops.dmem_free(p->ops.ctx, phys_copy[i], va_copy[i], bytes_copy);
            }
        }
    }
}

static int pacer_alloc_scanout_bufs(OptiFlipPacer *p, uint32_t w, uint32_t h) {
    const uint64_t per_buf    = calc_scanout_buf_bytes(w, h);
    uint64_t       mem_budget;
    uint8_t        enforced;
    uint32_t       want_cnt   = OPTI_FLIP_SCANOUT_COUNT; /* Prefer 6 (disjoint x2 triples / x3 pairs) */
    void          *tmp_va[OPTI_FLIP_SCANOUT_COUNT];
    int64_t        tmp_phys[OPTI_FLIP_SCANOUT_COUNT];
    uint32_t       got        = 0u;
    uint32_t       keep       = 0u;
    uint32_t       i;

    if (!p || !p->ops.dmem_alloc) {
        return -1;
    }
    if (p->cfg.gy12_active) {
        want_cnt = OPTI_FLIP_SCANOUT_MIN;
    }
    enforced   = __atomic_load_n(&p->mem_budget_enforced, __ATOMIC_ACQUIRE);
    mem_budget = __atomic_load_n(&p->cfg.mem_budget_bytes, __ATOMIC_ACQUIRE);
    if (enforced || mem_budget > 0u) {
        if (per_buf * (uint64_t)want_cnt > mem_budget) {
            want_cnt = OPTI_FLIP_SCANOUT_4BUF; /* Graceful 4-buffer fallback */
        }
        if (per_buf * (uint64_t)want_cnt > mem_budget) {
            want_cnt = OPTI_FLIP_SCANOUT_MIN; /* Tight budget: graceful 2-buffer fallback (x2) */
        }
        if (per_buf * (uint64_t)want_cnt > mem_budget) {
            pacer_set_detail(p, "fallback: low VRAM (%u MiB needed)",
                             (unsigned)((per_buf * (uint64_t)want_cnt) >> 20));
            return -2;
        }
    }
    if (p->scanout_alloc_count >= want_cnt && p->scanout_bytes >= per_buf) {
        return 0; /* Already allocated at sufficient count & size */
    }

    pacer_free_scanout_bufs(p);
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        tmp_va[i]   = NULL;
        tmp_phys[i] = -1;
    }

    for (i = 0u; i < want_cnt; ++i) {
        int64_t phys = -1;
        void   *va   = NULL;
        if (p->ops.dmem_alloc(p->ops.ctx, per_buf, UINT64_C(0x200000), &phys, &va) != 0 ||
            va == NULL) {
            break;
        }
        tmp_phys[got] = phys;
        tmp_va[got]   = va;
        got++;
    }

    if (got >= want_cnt) {
        keep = want_cnt;
    } else if (got >= OPTI_FLIP_SCANOUT_4BUF) {
        keep = OPTI_FLIP_SCANOUT_4BUF;
    } else if (got >= OPTI_FLIP_SCANOUT_MIN) {
        /* Keep 2 clean buffers for tear-free x2 instead of failing completely */
        keep = OPTI_FLIP_SCANOUT_MIN;
    }

    if (p->ops.dmem_free) {
        for (i = keep; i < got; ++i) {
            if (tmp_va[i] != NULL || tmp_phys[i] >= 0) {
                p->ops.dmem_free(p->ops.ctx, tmp_phys[i], tmp_va[i], per_buf);
            }
            tmp_va[i]   = NULL;
            tmp_phys[i] = -1;
        }
    }
    if (keep == 0u) {
        pacer_set_detail(p, "fallback: Direct Memory alloc failed");
        return -3;
    }

    pacer_desc_write_begin(p);
    p->scanout_bytes       = per_buf;
    p->scanout_alloc_count = keep;
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        p->scanout_phys[i] = (i < keep) ? tmp_phys[i] : -1;
        p->scanout_va[i]   = (i < keep) ? tmp_va[i] : NULL;
        memset(&p->scanout_descs[i], 0, sizeof(p->scanout_descs[i]));
    }
    pacer_desc_write_end(p);
    return 0;
}

static void pacer_build_scanout_descs_locked(OptiFlipPacer *p) {
    const uint32_t w     = p->scanout_width;
    const uint32_t h     = p->scanout_height;
    const int      hdr   = p->scanout_hdr ? 1 : 0;
    const int      tiled = p->scanout_tiled ? 1 : 0;
    uint32_t       i;
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        memset(&p->scanout_descs[i], 0, sizeof(p->scanout_descs[i]));
        if (p->scanout_va[i] != NULL) {
            opti_tsharp_build_scanout(p->scanout_descs[i].words,
                                      (uint64_t)(uintptr_t)p->scanout_va[i],
                                      w, h, hdr, tiled);
            p->scanout_descs[i].desc_addr = (uint64_t)(uintptr_t)p->scanout_va[i];
            p->scanout_descs[i].valid     = 1u;
        }
    }
}

static void pacer_publish_presenting_detail(OptiFlipPacer *p) {
    const uint32_t mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
    const char    *tier;
    uint32_t       sh   = 0u;
    uint8_t        shdr = 0u;
    if (!p || !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE)) {
        return;
    }
    tier = (p->reg_tier == 2u) ? " ride-along" : "";
    pacer_snapshot_scanout_meta(p, NULL, &sh, &shdr, NULL);
    pacer_set_detail(p, "presenting %ux swapchain (%up%s%s)",
                     mult >= 2u ? mult : 2u,
                     sh > 0u ? sh : 2160u,
                     shdr ? " HDR" : " SDR",
                     tier);
}

static int pacer_attr_is_64bpp_fp16(const void *attr80) {
    uint64_t attr_fmt = 0u;
    if (!attr80) {
        return 0;
    }
    memcpy(&attr_fmt, (const uint8_t *)attr80 + 0x20u, sizeof(attr_fmt));
    return ((attr_fmt >> 56) >= 0xC0u) ? 1 : 0;
}

/* GY09: build a separate uncompressed registration with the native attribute
 * constructor. Never change the native registration or metadata. GY23 later
 * keeps the native attribute but provides its own metadata planes instead. */
static int pacer_gy09_output_attr(OptiFlipPacer *p, const void *native_attr,
                                  uint8_t attr[OPTI_VIDEO_OUT_ATTR_BYTES], uint32_t opt) {
    uint64_t src[10], out[10];
    const uint64_t fmt = p->scanout_hdr ? UINT64_C(0x8100000022000000)
                                        : UINT64_C(0x8000000022000000);
    if (!p || !native_attr || !attr || !p->ops.vo_set_buf_attr2) {
        return -1;
    }
    memcpy(src, native_attr, sizeof(src));
    if (src[4] != fmt ||
        p->scanout_width != 3840u || p->scanout_height != 2160u ||
        src[0] != 0 || src[1] != (UINT64_C(3840) << 32) ||
        src[2] != 2160u || src[3] != 8u ||
        src[5] != 0 || src[7] != 0 || src[8] != 0 || src[9] != 0) {
        return -1;
    }
    memset(attr, 0, OPTI_VIDEO_OUT_ATTR_BYTES);
    p->ops.vo_set_buf_attr2(attr, fmt, OPTI_VIDEO_OUT_TILING_TILE,
                            p->scanout_width, p->scanout_height, opt, 0u, 0u);
    memcpy(out, attr, sizeof(out));
    src[3] = opt;
    if (memcmp(src, out, 6u * sizeof(uint64_t)) ||
        out[6] != 0 || out[7] != 0 || out[8] != 0 || out[9] != 0) {
        opti_core_logf(OPTI_LOG_WARN, "pacer",
            "GY09 generated attr rejected native_dcc=%#llx output_dcc=%#llx fmt=%#llx opt=%#llx",
            (unsigned long long)src[6], (unsigned long long)out[6],
            (unsigned long long)out[4], (unsigned long long)out[3]);
        return -2;
    }
    opti_core_logf(OPTI_LOG_INFO, "pacer",
        "GY09 generated attr validated fmt=%#llx native_dcc=%#llx output_dcc=0 metadata=null opt=%u tiled=1",
        (unsigned long long)fmt, (unsigned long long)src[6], opt);
    opti_core_logf(OPTI_LOG_INFO, "pacer",
        "GY12 source T# meta0=%#llx words6/7=%#x/%#x",
        (unsigned long long)(uintptr_t)p->game_buf0_metadata,
        p->game_swap_descs[0].words[6], p->game_swap_descs[0].words[7]);
    return 0;
}

static int pacer_register_separate_fg_set(OptiFlipPacer       *p,
                                          int32_t              handle,
                                          const void          *attr80,
                                          int32_t              category,
                                          void                *option,
                                          OptiVoRegisterBufs2Fn reg_fn) {
    static const int32_t k_sets[3]     = { OPTI_FLIP_REG_SET_SEPARATE, 1, 2 };
    static const int32_t k_starts_6[3] = { 10, 8, 6 };
    static const int32_t k_starts_4[3] = { OPTI_FLIP_REG_START_SEPARATE, 8, 10 };
    OptiVideoOutBuffer   vbufs[OPTI_FLIP_SCANOUT_COUNT];
    uint8_t              attr_copy[OPTI_VIDEO_OUT_ATTR_BYTES];
    int32_t              last_rc = -1;
    int                  k;
    uint32_t             gy12_opt = 0u;
    int                  gy23;

    if (!p || !attr80 || !reg_fn || reg_fn == prism5_vo_reg_bufs2_hook || handle < 0) {
        return -1;
    }
    if (__atomic_load_n(&p->swap_unsupported_fmt, __ATOMIC_ACQUIRE) ||
        pacer_attr_is_64bpp_fp16(attr80)) {
        __atomic_store_n(&p->swap_unsupported_fmt, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
        pacer_set_detail(p, "standby: FP16 swapchain unsupported");
        return -4;
    }
    gy23 = p->cfg.gy12_active && p->gy23_variant;
    if (p->cfg.gy05_capture && !gy23) {
        int ar = pacer_gy09_output_attr(p, attr80, attr_copy, p->cfg.gy12_active ? 0u : 8u);
        if (ar && p->cfg.gy12_active) {
            gy12_opt = 8u;
            ar = pacer_gy09_output_attr(p, attr80, attr_copy, gy12_opt);
        }
        if (ar != 0) {
            __atomic_store_n(&p->separate_set_failed, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
            pacer_set_detail(p, "standby: GY09 uncompressed output attribute rejected");
            opti_core_logf(OPTI_LOG_WARN, "pacer",
                           "GY09 no FG registration: attr_rc=%d builder=%d", ar,
                           p->ops.vo_set_buf_attr2 != NULL);
            return -5;
        }
    } else {
        memcpy(attr_copy, attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
    }
    {
        const int alloc_rc = pacer_alloc_scanout_bufs(p, p->scanout_width, p->scanout_height);
        if (alloc_rc != 0) {
            if ((__atomic_fetch_or(&p->reg_result_logged, 4u, __ATOMIC_ACQ_REL) & 4u) == 0u) {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "pacer",
                               "fg_alloc failed: rc=%d %ux%u budget=%uM",
                               alloc_rc,
                               (unsigned)p->scanout_width,
                               (unsigned)p->scanout_height,
                               (unsigned)(__atomic_load_n(&p->cfg.mem_budget_bytes, __ATOMIC_ACQUIRE) >> 20));
            }
            return -2;
        }
    }
    if (gy23 && (p->scanout_alloc_count != 2u || gy23_alloc_meta(p))) {
        pacer_set_detail(p, "GY23: output/metadata allocation failed");
        opti_core_logf(OPTI_LOG_WARN, "GY23", "meta allocation failed outputs=%u",
                       (unsigned)p->scanout_alloc_count);
        pacer_free_scanout_bufs(p);
        return -2;
    }

    {
        uint32_t try_cnt = (p->scanout_alloc_count >= OPTI_FLIP_SCANOUT_COUNT)
                               ? OPTI_FLIP_SCANOUT_COUNT
                               : ((p->scanout_alloc_count >= OPTI_FLIP_SCANOUT_4BUF)
                                      ? OPTI_FLIP_SCANOUT_4BUF
                                      : OPTI_FLIP_SCANOUT_MIN);
        for (;;) {
            const int32_t *starts = (try_cnt >= OPTI_FLIP_SCANOUT_COUNT) ? k_starts_6 : k_starts_4;
            memset(vbufs, 0, sizeof(vbufs));
            for (k = 0; k < (int)try_cnt; ++k) {
                /* Mirror game buffer 0 metadata & reserved fields for FW 13.00+ parity */
                vbufs[k].data      = p->scanout_va[k];
                if (!p->cfg.gy05_capture) {
                    vbufs[k].metadata  = p->game_buf0_metadata;
                    vbufs[k].reserved0 = p->game_buf0_rsv0;
                    vbufs[k].reserved1 = p->game_buf0_rsv1;
                }
                /* GY09 generated allocations have no DCC plane. Leave
                 * metadata and reserved fields NULL for every owned buffer. */
                if (gy23 && k < 2) {
                    vbufs[k].metadata = (uint8_t *)p->gy23_meta_va[k] + GY23_META_OFFSET;
                }
            }
            if (!p->cfg.gy05_capture) {
                memcpy(attr_copy, attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
            }

            for (k = 0; k < (p->cfg.gy05_capture ? 1 : 3); ++k) {
                if (k_sets[k] == p->swap_set_index) {
                    continue;
                }
                __atomic_store_n(&p->internal_reg_bufs, (uintptr_t)vbufs, __ATOMIC_RELEASE);
                last_rc = reg_fn(handle,
                                 k_sets[k],
                                 starts[k],
                                 vbufs,
                                 (int32_t)try_cnt,
                                 attr_copy,
                                 category,
                                 option);
                __atomic_store_n(&p->internal_reg_bufs, 0u, __ATOMIC_RELEASE);
                if (p->cfg.gy12_active) {
                    opti_core_logf(OPTI_LOG_INFO, "GY12",
                                   "register owned set=%d start=%d count=%u opt=%u rc=%#x",
                                   (int)k_sets[k], (int)starts[k], (unsigned)try_cnt,
                                   (unsigned)gy12_opt, (unsigned)last_rc);
                    if (!gy23 && !gy12_opt && (uint32_t)last_rc == 0x8029001fu &&
                        pacer_gy09_output_attr(p, attr80, attr_copy, 8u) == 0) {
                        gy12_opt = 8u;
                        __atomic_store_n(&p->internal_reg_bufs, (uintptr_t)vbufs, __ATOMIC_RELEASE);
                        last_rc = reg_fn(handle, k_sets[k], starts[k], vbufs,
                                         (int32_t)try_cnt, attr_copy, category, option);
                        __atomic_store_n(&p->internal_reg_bufs, 0u, __ATOMIC_RELEASE);
                        opti_core_logf(OPTI_LOG_INFO, "GY12",
                                       "register owned retry opt=8 rc=%#x", (unsigned)last_rc);
                    }
                }
                if (last_rc == 0) {
                    uint32_t i;
                    if (try_cnt < p->scanout_alloc_count) {
                        pacer_trim_scanout_bufs(p, try_cnt);
                    }
                    __atomic_store_n(&p->reg_handle, handle, __ATOMIC_RELEASE);
                    p->reg_set_index   = k_sets[k];
                    p->reg_start_index = starts[k];
                    p->reg_tier        = 1u; /* Clean separate set using exact game attr80 */
                    p->last_reg_rc     = 0;
                    __atomic_store_n(&p->separate_set_failed, 0u, __ATOMIC_RELEASE);
                    pacer_reset_owned_buf_tracking(p);
                    p->require_gen_ready = 1u;
                    __atomic_store_n(&p->gen_ready_buf, -1, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->gen_ready_seq, 0u, __ATOMIC_RELEASE);
                    pacer_desc_write_begin(p);
                    pacer_build_scanout_descs_locked(p);
                    for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
                        p->gen_bufs[i] = (i < try_cnt) ? (starts[k] + (int32_t)i) : -1;
                    }
                    __atomic_store_n(&p->gen_buf_count, try_cnt, __ATOMIC_RELEASE);
                    pacer_desc_write_end(p);
                    __atomic_store_n(&p->format_matched, 1u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->capture_source, (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->buffers_registered, 1u, __ATOMIC_RELEASE);
                    pacer_publish_presenting_detail(p);
                    if ((__atomic_fetch_or(&p->reg_result_logged, 1u, __ATOMIC_ACQ_REL) & 1u) == 0u) {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                                       "fg_reg ok: set=%d start=%d cnt=%u %ux%u hdr=%u meta0=0x%llx",
                                       (int)k_sets[k],
                                       (int)starts[k],
                                       (unsigned)try_cnt,
                                       (unsigned)p->scanout_width,
                                       (unsigned)p->scanout_height,
                                       (unsigned)p->scanout_hdr,
                                       (unsigned long long)(uintptr_t)p->game_buf0_metadata);
                    }
                    if (gy23) {
                        opti_core_logf(OPTI_LOG_INFO, "GY23",
                                       "registration ok with owned metadata %p/%p",
                                       (void *)vbufs[0].metadata, (void *)vbufs[1].metadata);
                    } else if (p->cfg.gy05_capture) {
                        opti_core_logf(OPTI_LOG_INFO, "pacer",
                                       "GY09 generated registration ok: set=%d start=%d count=%u metadata=null dcc=0",
                                       (int)k_sets[k], (int)starts[k], (unsigned)try_cnt);
                    }
                    return 0;
                }
                /* GY09 fail closed: no further attempts using a potentially
                 * modified attribute or a different native set. */
                if (p->cfg.gy05_capture) {
                    break;
                }
            }
            if (p->cfg.gy05_capture) {
                break;
            }
            if (try_cnt > OPTI_FLIP_SCANOUT_4BUF) {
                try_cnt = OPTI_FLIP_SCANOUT_4BUF;
                continue;
            }
            if (try_cnt > OPTI_FLIP_SCANOUT_MIN) {
                try_cnt = OPTI_FLIP_SCANOUT_MIN;
                continue;
            }
            break;
        }
    }

    {
        const uint32_t alloc_cnt = p->scanout_alloc_count;
        __atomic_store_n(&p->separate_set_failed, 1u, __ATOMIC_RELEASE);
        p->last_reg_rc = last_rc;
        pacer_free_scanout_bufs(p);
        pacer_set_detail(p, "fallback: RegisterBuffers2 rc=0x%08x", (unsigned)last_rc);
        if ((__atomic_fetch_or(&p->reg_result_logged, 2u, __ATOMIC_ACQ_REL) & 2u) == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "pacer",
                           "fg_reg failed: rc=0x%08x cnt=%u %ux%u set0=%d hdr=%u meta0=0x%llx",
                           (unsigned)last_rc,
                           (unsigned)alloc_cnt,
                           (unsigned)p->scanout_width,
                           (unsigned)p->scanout_height,
                           (int)p->swap_set_index,
                           (unsigned)p->scanout_hdr,
                           (unsigned long long)(uintptr_t)p->game_buf0_metadata);
        }
    }
    return -3;
}

/* Exact Ghost of Yotei pair lookup: only the validated gameplay pair
 * set 1 / start 2 / count 2 at 3840x2160 is accepted. */
int opti_flip_pacer_gy10_pair(const OptiFlipPacer *p, uint64_t base[2],
                              uint32_t *generation, uint32_t *hdr) {
    unsigned i;
    if (!p || !base || !generation || !hdr || !p->cfg.gy05_capture) {
        return 0;
    }
    for (i = 0u; i < 16u; ++i) {
        const uint32_t seq = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        uint64_t       a, b;
        uint32_t       gen, h;
        if (seq & 1u) {
            continue;
        }
        if (!__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE) ||
            !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) ||
            p->swap_buf_count != 2u || p->swap_start_index != 2 ||
            p->swap_set_index != 1 ||
            p->scanout_width != 3840u || p->scanout_height != 2160u) {
            return 0;
        }
        a = (uint64_t)(uintptr_t)p->game_swap_va[0];
        b = (uint64_t)(uintptr_t)p->game_swap_va[1];
        gen = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
        h = p->scanout_hdr;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (seq != __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE)) {
            continue;
        }
        if (!a || !b || a == b || (a & 255u) || (b & 255u) ||
            !__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE)) {
            return 0;
        }
        base[0] = a;
        base[1] = b;
        *generation = gen;
        *hdr = h;
        return 1;
    }
    return 0;
}

int opti_flip_pacer_gy12_source_ready(const OptiFlipPacer *p, uint32_t mode) {
    uint64_t base[2], attr[10];
    uint32_t gen, hdr, seq;
    if (!p || !p->cfg.gy12_active ||
        !opti_flip_pacer_gy10_pair(p, base, &gen, &hdr)) {
        return 0;
    }
    seq = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
    if ((seq & 1u) || !p->game_attr80_valid) {
        return 0;
    }
    memcpy(attr, p->game_attr80, sizeof(attr));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (seq != __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE) ||
        gen != __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    if (attr[0] || attr[1] != (UINT64_C(3840) << 32) || attr[2] != 2160u ||
        attr[3] != 8u ||
        attr[4] != (hdr ? UINT64_C(0x8100000022000000) : UINT64_C(0x8000000022000000)) ||
        attr[5] || attr[7] || attr[8] || attr[9]) {
        return 0;
    }
    if (!attr[6]) {
        return mode == (uint32_t)OPTI_FG_FSR3 || mode == (uint32_t)OPTI_FG_LSFG;
    }
    /* GY24: LSFG may read DCC too, only with the verified variant 2 layout. */
    return (mode == (uint32_t)OPTI_FG_FSR3 ||
            (mode == (uint32_t)OPTI_FG_LSFG && p->gy23_variant == 2u)) &&
           attr[6] == 0x208u && gen != 0u &&
           __atomic_load_n(&p->gy12_source_gen, __ATOMIC_ACQUIRE) == gen;
}

/* GY24 automatic variant 2: rebuild both source descriptors with own DCC
 * fields derived from observed metadata and the documented buffer-1 delta
 * hypothesis (32-33 MiB). Any missing proof leaves FG fail-closed. */
int opti_flip_pacer_gy23_next(OptiFlipPacer *p) {
    uint64_t base[2], meta[2], attr[10], delta, meta0;
    uint32_t gen, hdr;
    const uint32_t v = 2u;
    int ok;
    unsigned i;
    if (!p || !p->cfg.gy12_active) {
        return 0;
    }
    pacer_reg_lock(p);
    if (!p->game_attr80_valid || !opti_flip_pacer_gy10_pair(p, base, &gen, &hdr)) {
        pacer_reg_unlock(p);
        return 0;
    }
    memcpy(attr, p->game_attr80, sizeof(attr));
    meta0 = (uint64_t)(uintptr_t)p->game_buf0_metadata;
    delta = meta0 > base[0] ? meta0 - base[0] : 0u;
    meta[0] = meta0;
    meta[1] = (delta && base[1] <= UINT64_MAX - delta) ? base[1] + delta : 0u;
    ok = attr[6] == 0x208u;
    if (ok) {
        ok = delta >= UINT64_C(0x2000000) && delta < UINT64_C(0x2100000) &&
             meta[0] != 0u && meta[1] != 0u &&
             pacer_gy_span_readable(meta[0], 0x10000u) &&
             pacer_gy_span_readable(meta[1], 0x10000u);
    }
    if (ok) {
        pacer_desc_write_begin(p);
        for (i = 0u; i < 2u; ++i) {
            uint32_t *w = p->game_swap_descs[i].words;
            opti_tsharp_build_scanout(w, base[i], 3840u, 2160u, hdr ? 1 : 0, 1);
            /* DCC_CONTROL 0x208: 256B uncompressed, 64B compressed blocks. */
            w[6] = (2u << 15) | (1u << 21) | (1u << 22) |
                   ((uint32_t)((meta[i] >> 8) & 0xffu) << 24);
            w[7] = (uint32_t)(meta[i] >> 16);
            p->game_swap_descs[i].desc_addr = base[i];
            p->game_swap_descs[i].valid     = 1u;
        }
        p->gy23_variant = v;
        __atomic_store_n(&p->gy12_source_gen, gen, __ATOMIC_RELEASE);
        pacer_desc_write_end(p);
        gy23_fill_meta(p);
    }
    pacer_reg_unlock(p);
    opti_core_logf(ok ? OPTI_LOG_INFO : OPTI_LOG_WARN, "GY23",
                   "variant=%u ok=%d src=DCC pipe_aligned=0 out_keys=0xFF delta=%#llx registered=%u",
                   (unsigned)v, ok, (unsigned long long)delta,
                   (unsigned)__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE));
    return ok ? (int)v : 0;
}

int opti_flip_pacer_ensure_buffers(OptiFlipPacer *p) {
    OptiVoRegisterBufs2Fn reg_fn;
    int32_t               handle;
    int32_t               rh;
    int                   rc = 0;

    if (!p) {
        return -1;
    }
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }

    pacer_reg_lock(p);
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
        pacer_reg_unlock(p);
        return 0;
    }
    if (__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
        pacer_publish_presenting_detail(p);
        pacer_reg_unlock(p);
        return 0;
    }

    /*
     * CRITICAL ANTI-STROBE FAIL-CLOSED SAFETY RULE:
     * NEVER register blind pre-tonemap scanout buffers when the game's post-tonemap
     * swapchain (game_swap_va[] + exact game_attr80) has NOT been captured via
     * sceVideoOutRegisterBuffers2! Alternating pre-tonemap linear HDR (no HUD/tonemap)
     * or mismatched 1440p vs 4K buffers against the game's swapchain causes violent
     * 30 Hz HDMI strobing. Stay in 100% transparent real-only passthrough until the
     * user toggles HDR / changes video output / relaunches the game.
     */
    if ((p->cfg.gy05_capture &&
         !__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE)) ||
        !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) || !p->game_attr80_valid) {
        __atomic_store_n(&p->capture_source, (uint8_t)OPTI_FG_CAPTURE_NONE, __ATOMIC_RELEASE);
        __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
        pacer_set_detail(p, p->cfg.gy05_capture
                            ? "standby: awaiting validated gameplay buffers 2-3"
                            : "standby: toggle HDR or relaunch for swapchain");
        pacer_reg_unlock(p);
        return 0;
    }

    if (__atomic_load_n(&p->swap_unsupported_fmt, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
        pacer_set_detail(p, "standby: FP16 swapchain unsupported");
        pacer_reg_unlock(p);
        return 0;
    }

    if (p->cfg.gy12_active && !opti_flip_pacer_gy12_source_ready(p, OPTI_FG_FSR3)) {
        pacer_set_detail(p, "GY12: native source not validated; FG off");
        pacer_reg_unlock(p);
        return 0;
    }

    if (__atomic_load_n(&p->separate_set_failed, __ATOMIC_ACQUIRE)) {
        pacer_reg_unlock(p);
        return -1;
    }

    rh     = __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE);
    handle = (rh >= 0) ? rh : __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE);
    if (handle < 0) {
        pacer_set_detail(p, "armed (waiting for flip handle)");
        pacer_reg_unlock(p);
        return 0;
    }
    reg_fn = (p->cfg.orig_reg_bufs_va != 0u)
                 ? (OptiVoRegisterBufs2Fn)(uintptr_t)p->cfg.orig_reg_bufs_va
                 : p->ops.vo_register_buffers2;
    if (!reg_fn || reg_fn == prism5_vo_reg_bufs2_hook) {
        __atomic_store_n(&p->separate_set_failed, 1u, __ATOMIC_RELEASE);
        pacer_set_detail(p, "fallback: VideoOut API unavailable");
        pacer_reg_unlock(p);
        return -2;
    }

    rc = pacer_register_separate_fg_set(p, handle, p->game_attr80, p->swap_category, NULL, reg_fn);
    pacer_reg_unlock(p);
    return rc;
}

static void pacer_unregister_buffers_locked(OptiFlipPacer *p, int release_tier_b, int pipeline_drained) {
    uint32_t waits = 0u;
    uint32_t i;
    int32_t  rh;
    int32_t  h;

    if (!p) {
        return;
    }

    opti_flip_pacer_clear_swap_fg_blocks(p);
    /* Drain GPU past last_fg_gpu_label AND drain in-flight Present Worker slots BEFORE
     * unregistering VideoOut buffers or freeing scanout VRAM (fixes reconfig UAF race)! */
    const int retired = opti_flip_pacer_drain_gpu(p, 0u) && pipeline_drained &&
                        __atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) == 0;
    if (!retired && !release_tier_b &&
        !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE)) return;
    __atomic_store_n(&p->buffers_registered, 0u, __ATOMIC_SEQ_CST);
    pacer_desc_write_begin(p);
    for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
        p->gen_bufs[i] = -1;
    }
    __atomic_store_n(&p->gen_buf_count, 0u, __ATOMIC_SEQ_CST);
    pacer_desc_write_end(p);
    pacer_drain_before_passthrough(p);
    pacer_reset_owned_buf_tracking(p);
    __atomic_store_n(&p->gen_ready_buf, -1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gen_ready_seq, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
    if (!__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&p->capture_source, (uint8_t)OPTI_FG_CAPTURE_NONE, __ATOMIC_RELEASE);
    }

    pacer_restore_flip_rate(p);

    rh = __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE);
    h  = (rh >= 0) ? rh : __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE);
    if (h >= 0 && p->reg_tier != 0u) {
        while (waits < OPTI_PACER_DRAIN_VBLANKS) {
            const int pend_a = p->ops.vo_is_flip_pending ? p->ops.vo_is_flip_pending(h) : 0;
            const int pend_b = pacer_vo_pending(p, h);
            if (pend_a <= 0 && pend_b <= 0) {
                break;
            }
            if (p->ops.vo_wait_vblank) {
                if (p->ops.vo_wait_vblank(h) != 0) {
                    break;
                }
            } else {
                pacer_sleep_us(p, 2000u);
            }
            waits++;
        }
    }

    if (p->reg_tier == 1u) {
        int32_t rc = -1;
        if (retired && p->ops.vo_unregister_buffers && rh >= 0 && p->reg_set_index > 0) {
            rc = p->ops.vo_unregister_buffers(rh, p->reg_set_index);
        }
        /*
         * CRITICAL PS5 VideoOut safety: ONLY munmap/release Direct Memory when
         * sceVideoOutUnregisterBuffers succeeded (rc == 0). If VideoOut returned
         * OPTI_VIDEO_OUT_BUSY (0x80290009), NEVER unmap while display DMA still
         * holds the set — detach references and let PS5 OS reclaim on game exit!
         */
        if (rc == 0) {
            pacer_free_scanout_bufs(p);
        } else {
            pacer_detach_scanout_bufs(p);
        }
        p->reg_tier        = 0u;
        p->reg_set_index   = -1;
        p->reg_start_index = -1;
        __atomic_store_n(&p->separate_set_failed, 0u, __ATOMIC_RELEASE);
    } else if (p->reg_tier == 2u) {
        /*
         * Ride-along buffers live inside the game's active set 0 (never unregistered
         * while the game runs). NEVER munmap/free them on detach/shutdown — drop
         * our references cleanly and let PS5 OS reclaim them on game exit!
         */
        if (release_tier_b) {
            pacer_detach_scanout_bufs(p);
            p->reg_tier        = 0u;
            __atomic_store_n(&p->reg_handle, -1, __ATOMIC_RELEASE);
            p->reg_set_index   = -1;
            p->reg_start_index = -1;
        }
    } else if (release_tier_b) {
        /* Unregistered idle buffers (not held by VideoOut) may be released safely */
        if (retired) pacer_free_scanout_bufs(p);
        else pacer_detach_scanout_bufs(p);
        __atomic_store_n(&p->separate_set_failed, 0u, __ATOMIC_RELEASE);
    }
    if (release_tier_b && retired) {
        pacer_free_vo_submit_bufs_locked(p);
    }
}

void opti_flip_pacer_unregister_buffers(OptiFlipPacer *p, int release_tier_b) {
    if (!p) {
        return;
    }
    pacer_reg_lock(p);
    pacer_unregister_buffers_locked(p, release_tier_b, 1);
    pacer_reg_unlock(p);
}

/* =========================================================================
 * Static In-Process GOT Hook Entrypoints (Flip + Tier B RegisterBuffers2)
 * ========================================================================= */
static uint64_t prism5_agc_set_flip_hook(void    *dcb,
                                         int32_t  handle,
                                         int32_t  buf_idx,
                                         int32_t  flip_mode,
                                         int64_t  flip_arg,
                                         uint64_t r9) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    uint64_t       ret;
    if (!p) {
        return 0u;
    }
    __atomic_fetch_add(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_agc_set_flip(p, dcb, handle, buf_idx, flip_mode, flip_arg, r9);
    __atomic_fetch_sub(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int32_t prism5_vo_submit_flip_hook(int32_t handle,
                                          int32_t buf_idx,
                                          int32_t flip_mode,
                                          int64_t flip_arg) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    int32_t        ret;
    if (!p) {
        return -1;
    }
    __atomic_fetch_add(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_vo_submit_flip(p, handle, buf_idx, flip_mode, flip_arg);
    __atomic_fetch_sub(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

/* Strictly read-only sceAgcAcbSetFlip passthrough observer (NEVER reads or mutates acb!) */
static uint64_t prism5_agc_acb_set_flip_observer(void    *acb,
                                                 int32_t  handle,
                                                 int32_t  buf_idx,
                                                 int32_t  flip_mode,
                                                 int64_t  flip_arg,
                                                 uint64_t r9) {
    OptiFlipPacer *p   = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    uint64_t       ret = 0u;
    if (!p) {
        return 0u;
    }
    __atomic_fetch_add(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&p->stat_acb_flips_seen, 1u, __ATOMIC_RELAXED);
    if (__atomic_load_n(&p->stat_hooks_seen, __ATOMIC_RELAXED) == 0u) {
        if (handle >= 0 && __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE) < 0) {
            __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
        }
        pacer_record_hook_fps(p, pacer_now_ns(p));
    }
    if (p->cfg.orig_alt_acb_flip_va != 0u) {
        const OptiAgcSetFlipFn orig_acb = (OptiAgcSetFlipFn)(uintptr_t)p->cfg.orig_alt_acb_flip_va;
        ret = orig_acb(acb, handle, buf_idx, flip_mode, flip_arg, r9);
    }
    __atomic_fetch_sub(&p->hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int32_t prism5_vo_reg_bufs2_hook(int32_t handle,
                                        int32_t set_index,
                                        int32_t start_index,
                                        void   *buffers,
                                        int32_t count,
                                        void   *attr80,
                                        int32_t category,
                                        void   *option) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    int32_t        ret;
    if (!p) {
        return -1;
    }
    __atomic_fetch_add(&p->reg_hook_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_register_buffers2(p, handle, set_index, start_index,
                                               buffers, count, attr80, category, option);
    __atomic_fetch_sub(&p->reg_hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int32_t prism5_vo_set_flip_rate_hook(int32_t handle, int32_t rate) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    int32_t        ret;
    if (!p) {
        return 0;
    }
    __atomic_fetch_add(&p->set_rate_hook_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_set_flip_rate(p, handle, rate);
    __atomic_fetch_sub(&p->set_rate_hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int32_t prism5_vo_configure_output_hook(int32_t     handle,
                                               uint32_t    mode,
                                               const void *a,
                                               const void *b,
                                               const void *c) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    int32_t        ret;
    if (!p) {
        return -1;
    }
    __atomic_fetch_add(&p->cfg_hook_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_configure_output(p, handle, mode, a, b, c);
    __atomic_fetch_sub(&p->cfg_hook_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int32_t prism5_vo_get_flip_status_hook(int32_t handle, uint64_t status[16]) {
    OptiFlipPacer *p = __atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE);
    int32_t        ret;
    if (!p) {
        return -1;
    }
    __atomic_fetch_add(&p->hfw10_inflight, 1, __ATOMIC_SEQ_CST);
    ret = opti_flip_pacer_on_get_flip_status(p, handle, status);
    __atomic_fetch_sub(&p->hfw10_inflight, 1, __ATOMIC_SEQ_CST);
    return ret;
}

static int patch_got_slot(uint64_t got_va, uint64_t expected_orig, uint64_t new_va) {
    volatile uint64_t *slot;
    uint64_t           cur;
    if (got_va == 0u || expected_orig == 0u || new_va == 0u || (got_va & 7u) != 0u) {
        return -1;
    }
    slot = (volatile uint64_t *)(uintptr_t)got_va;
    cur  = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (cur != expected_orig) {
        return -2;
    }
#ifdef __PROSPERO__
    {
        const uintptr_t page16 = (uintptr_t)(got_va & ~UINT64_C(0x3FFF));
        if (mprotect((void *)page16, 0x4000u, PROT_READ | PROT_WRITE) != 0) {
            const uintptr_t page4 = (uintptr_t)(got_va & ~UINT64_C(0xFFF));
            if (mprotect((void *)page4, 0x1000u, PROT_READ | PROT_WRITE) != 0) {
                return -3;
            }
        }
    }
#endif
    __atomic_store_n(slot, new_va, __ATOMIC_SEQ_CST);
    return 0;
}

static int install_got_hooks(OptiFlipPacer *p) {
    uint64_t flip_hook_va;

    if (!p) {
        return -1;
    }
    __atomic_store_n(&g_active_pacer, p, __ATOMIC_RELEASE);

    if (p->cfg.flip_got_va != 0u && p->cfg.orig_flip_va != 0u) {
        flip_hook_va = p->cfg.flip_is_agc_dcb
                           ? (uint64_t)(uintptr_t)prism5_agc_set_flip_hook
                           : (uint64_t)(uintptr_t)prism5_vo_submit_flip_hook;
        if (patch_got_slot(p->cfg.flip_got_va, p->cfg.orig_flip_va, flip_hook_va) == 0) {
            p->hook_installed = 1u;
        }
    }

    if (p->cfg.flip_is_agc_dcb &&
        p->cfg.alt_vo_flip_got_va != 0u &&
        p->cfg.orig_alt_vo_flip_va != 0u &&
        p->cfg.alt_vo_flip_got_va != p->cfg.flip_got_va) {
        const uint64_t expected_alt_vo = (p->cfg.alt_vo_flip_expected_va != 0u)
                                             ? p->cfg.alt_vo_flip_expected_va
                                             : p->cfg.orig_alt_vo_flip_va;
        if (patch_got_slot(p->cfg.alt_vo_flip_got_va,
                           expected_alt_vo,
                           (uint64_t)(uintptr_t)prism5_vo_submit_flip_hook) == 0) {
            p->alt_vo_hook_installed = 1u;
        }
    }

    if (p->cfg.alt_acb_flip_got_va != 0u &&
        p->cfg.orig_alt_acb_flip_va != 0u &&
        p->cfg.alt_acb_flip_got_va != p->cfg.flip_got_va &&
        p->cfg.alt_acb_flip_got_va != p->cfg.alt_vo_flip_got_va) {
        const uint64_t expected_alt_acb = (p->cfg.alt_acb_flip_expected_va != 0u)
                                              ? p->cfg.alt_acb_flip_expected_va
                                              : p->cfg.orig_alt_acb_flip_va;
        if (patch_got_slot(p->cfg.alt_acb_flip_got_va,
                           expected_alt_acb,
                           (uint64_t)(uintptr_t)prism5_agc_acb_set_flip_observer) == 0) {
            p->alt_acb_hook_installed = 1u;
        }
    }

    if (p->cfg.reg_bufs_got_va != 0u && p->cfg.orig_reg_bufs_va != 0u) {
        const uint64_t expected_reg = (p->cfg.reg_bufs_expected_va != 0u)
                                          ? p->cfg.reg_bufs_expected_va
                                          : p->cfg.orig_reg_bufs_va;
        if (patch_got_slot(p->cfg.reg_bufs_got_va,
                           expected_reg,
                           (uint64_t)(uintptr_t)prism5_vo_reg_bufs2_hook) == 0) {
            p->reg_hook_installed = 1u;
        }
    }

    if (p->cfg.set_flip_rate_got_va != 0u && p->cfg.orig_set_flip_rate_va != 0u) {
        if (patch_got_slot(p->cfg.set_flip_rate_got_va,
                           p->cfg.orig_set_flip_rate_va,
                           (uint64_t)(uintptr_t)prism5_vo_set_flip_rate_hook) == 0) {
            p->set_rate_hook_installed = 1u;
        }
    }

    if (p->cfg.configure_output_got_va != 0u && p->cfg.orig_configure_output_va != 0u) {
        const uint64_t expected_cfg = (p->cfg.configure_output_expected_va != 0u)
                                          ? p->cfg.configure_output_expected_va
                                          : p->cfg.orig_configure_output_va;
        if (patch_got_slot(p->cfg.configure_output_got_va,
                           expected_cfg,
                           (uint64_t)(uintptr_t)prism5_vo_configure_output_hook) == 0) {
            p->cfg_hook_installed = 1u;
        }
    }

    if (p->cfg.hfw10_status_got_va != 0u && p->cfg.hfw_base &&
        p->hook_installed && p->ops.vo_get_flip_status) {
        const uint64_t cur =
            *(const volatile uint64_t *)(uintptr_t)p->cfg.hfw10_status_got_va;
        const int bound = cur >= UINT64_C(0x10000) &&
                          (cur < p->cfg.hfw10_image_lo ||
                           cur >= p->cfg.hfw10_image_hi);
        p->hfw10.orig_va = bound ? cur : 0u;
        if (bound &&
            patch_got_slot(p->cfg.hfw10_status_got_va, cur,
                           (uint64_t)(uintptr_t)prism5_vo_get_flip_status_hook) == 0) {
            const uint64_t clk = p->cfg.hfw10_clock_got_va
                                     ? *(const volatile uint64_t *)(uintptr_t)
                                           p->cfg.hfw10_clock_got_va
                                     : 0u;
            p->hfw10.installed = 1u;
            if (clk >= UINT64_C(0x10000) &&
                (clk < p->cfg.hfw10_image_lo || clk >= p->cfg.hfw10_image_hi)) {
                p->hfw10.clock_va = clk;
            }
        }
        opti_core_logf((uint8_t)(p->hfw10.installed ? OPTI_LOG_INFO : OPTI_LOG_WARN),
                       "hfw10", "flip queue view: installed=%u orig=%llx same=%u",
                       (unsigned)p->hfw10.installed, (unsigned long long)cur,
                       (unsigned)(cur == (uint64_t)(uintptr_t)p->ops.vo_get_flip_status));
    }

    if (!p->hook_installed && !p->alt_vo_hook_installed && !p->alt_acb_hook_installed &&
        !p->reg_hook_installed && !p->set_rate_hook_installed && !p->cfg_hook_installed &&
        !p->hfw10.installed) {
        if (__atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE) == p) {
            __atomic_store_n(&g_active_pacer, NULL, __ATOMIC_RELEASE);
        }
        return -1;
    }
    return 0;
}

static void restore_got_hooks(OptiFlipPacer *p) {
    uint32_t spins        = 0u;
    int      any_restored = 0;
    if (!p) {
        return;
    }
    if (p->hook_installed && p->cfg.flip_got_va != 0u && p->cfg.orig_flip_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.flip_got_va;
        __atomic_store_n(slot, p->cfg.orig_flip_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->alt_vo_hook_installed && p->cfg.alt_vo_flip_got_va != 0u && p->cfg.orig_alt_vo_flip_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.alt_vo_flip_got_va;
        __atomic_store_n(slot, p->cfg.orig_alt_vo_flip_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->alt_acb_hook_installed && p->cfg.alt_acb_flip_got_va != 0u && p->cfg.orig_alt_acb_flip_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.alt_acb_flip_got_va;
        __atomic_store_n(slot, p->cfg.orig_alt_acb_flip_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->reg_hook_installed && p->cfg.reg_bufs_got_va != 0u && p->cfg.orig_reg_bufs_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.reg_bufs_got_va;
        __atomic_store_n(slot, p->cfg.orig_reg_bufs_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->set_rate_hook_installed && p->cfg.set_flip_rate_got_va != 0u && p->cfg.orig_set_flip_rate_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.set_flip_rate_got_va;
        __atomic_store_n(slot, p->cfg.orig_set_flip_rate_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->cfg_hook_installed && p->cfg.configure_output_got_va != 0u && p->cfg.orig_configure_output_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.configure_output_got_va;
        __atomic_store_n(slot, p->cfg.orig_configure_output_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (p->hfw10.installed && p->cfg.hfw10_status_got_va != 0u && p->hfw10.orig_va != 0u) {
        volatile uint64_t *slot = (volatile uint64_t *)(uintptr_t)p->cfg.hfw10_status_got_va;
        __atomic_store_n(slot, p->hfw10.orig_va, __ATOMIC_SEQ_CST);
        any_restored = 1;
    }
    if (any_restored) {
        pacer_sleep_us(p, 100u);
    }
    while ((__atomic_load_n(&p->hook_inflight, __ATOMIC_SEQ_CST) > 0 ||
            __atomic_load_n(&p->reg_hook_inflight, __ATOMIC_SEQ_CST) > 0 ||
            __atomic_load_n(&p->set_rate_hook_inflight, __ATOMIC_SEQ_CST) > 0 ||
            __atomic_load_n(&p->cfg_hook_inflight, __ATOMIC_SEQ_CST) > 0 ||
            __atomic_load_n(&p->hfw10_inflight, __ATOMIC_SEQ_CST) > 0) &&
           spins < 5000u) {
        pacer_sleep_us(p, 100u);
        pacer_cpu_pause();
        spins++;
    }
    if (__atomic_load_n(&g_active_pacer, __ATOMIC_ACQUIRE) == p) {
        __atomic_store_n(&g_active_pacer, NULL, __ATOMIC_RELEASE);
    }
    p->hook_installed          = 0u;
    p->alt_vo_hook_installed   = 0u;
    p->alt_acb_hook_installed  = 0u;
    p->reg_hook_installed      = 0u;
    p->set_rate_hook_installed = 0u;
    p->cfg_hook_installed      = 0u;
    p->hfw10.installed         = 0u;
}

/* Auto-recover transient worker lag_paused once queue drains and >= 250 ms cooldown elapses
 * (exclusive CAS claim prevents dual-thread worker/render races; NEVER clears gpu_fault_paused!). */
static void pacer_maybe_recover_lag(OptiFlipPacer *p) {
    uint64_t pub;
    uint64_t done;
    uint64_t since;
    uint64_t now;
    int      claimed = 0;

    if (!p) {
        return;
    }
    if (__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) == 0 ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) != 0 ||
        __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) == 0 ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) != 0 ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) != 0) {
        return;
    }
    pub  = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    done = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
    if (pub > done) {
        return;
    }
    since = __atomic_load_n(&p->lag_paused_since_ns, __ATOMIC_ACQUIRE);
    now   = pacer_now_ns(p);
    if (since != 0u) {
        if (now < since || (now - since) < UINT64_C(250000000)) {
            return;
        }
        if (__atomic_compare_exchange_n(&p->lag_paused_since_ns, &since, 0u, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)) {
            claimed = 1;
        }
    } else {
        int exp = 1;
        if (__atomic_compare_exchange_n(&p->lag_paused, &exp, 0, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)) {
            claimed = 2;
        }
    }
    if (!claimed) {
        return;
    }
    if (__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_SEQ_CST) != 0 ||
        __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) == 0 ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) != 0 ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) != 0) {
        if (claimed == 2 && __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) != 0) {
            __atomic_store_n(&p->lag_paused, 1, __ATOMIC_SEQ_CST);
        }
        return;
    }
    __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->lag_paused, 0, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
        pacer_publish_presenting_detail(p);
    }
}

_Static_assert(OPTI_FLIP_FG_MAX_WORDS == 8192u, "existing FG block limit must stay 8192 words");
_Static_assert(OPTI_FLIP_LSFG_MAX_WORDS >= 22072u, "LSFG 4 limit must cover FGNG 4K x3 word count");
_Static_assert(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES == UINT64_C(0x30000),
               "LSFG staging slots must be rounded up to the 64 KiB allocator quantum");
_Static_assert(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES >=
                   ((uint64_t)OPTI_FLIP_LSFG_MAX_WORDS + 17u) * sizeof(uint32_t),
               "LSFG staging slots must cover the full logical word limit and closing words");

/* Only exact-HFW submits maintain the queue model. paired_seq is stored before
 * subm so a concurrent GetFlipStatus never sees a native-only frame paired; a
 * new generated flip updates paired_seq first, then subm (the brief mismatch
 * simply returns raw status). LSFG retire clears swap_fg_ready but leaves this
 * pair disposition intact while the submitted pair is still pending. */
static void pacer_hfw10_note(OptiFlipPacer *p, uint64_t seq, uint64_t flips, int generated) {
    uint64_t prev;
    if (!p || !p->cfg.hfw_base) {
        return;
    }
    prev = __atomic_load_n(&p->hfw10.subm, __ATOMIC_ACQUIRE);
    if (generated && seq != 0u && flips != 0u && seq != prev) {
        __atomic_store_n(&p->hfw10.paired_seq, seq, __ATOMIC_RELEASE);
    }
    opti_hfw10_note(&p->hfw10, seq, flips);
}

static void pacer_hfw10_clear_pairs(OptiFlipPacer *p) {
    if (p) {
        __atomic_store_n(&p->hfw10.paired_seq, 0u, __ATOMIC_RELEASE);
    }
}

static uint32_t *pacer_swap_fg_words_ptr(OptiFlipPacer *p, uint32_t cur, uint32_t rot) {
    if (p && p->lsfg_fg_words && p->swap_fg_large[cur][rot] && p->lsfg_fg_cap > 0u) {
        return p->lsfg_fg_words +
               (((size_t)cur * OPTI_FLIP_SWAP_FG_ROTATIONS + (size_t)rot) * (size_t)p->lsfg_fg_cap);
    }
    return p ? p->swap_fg_words[cur][rot] : NULL;
}

static uint32_t pacer_swap_fg_adds(const OptiFlipPacer *p, uint32_t cur, uint32_t rot) {
    if (!p) {
        return 0u;
    }
    if (__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_FG_LSFG) {
        return (uint32_t)p->swap_fg_adds[cur][rot];
    }
    return (p->swap_fg_gen_buf1[cur][rot] >= 0 && p->swap_fg_mult >= 3u) ? 2u : 1u;
}

/* Claim the currently published LSFG block generation for one real flip.
 * Keeps swap_fg_ready set so slot storage stays protected and readable until
 * the exact claimed generation is retired. Hook-side claim is lock-free. */
static uint64_t pacer_lsfg_claim_ready(OptiFlipPacer *p) {
    uint64_t gen;
    if (!p || !__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) != (uint32_t)OPTI_FG_LSFG) {
        return 0u;
    }
    gen = __atomic_exchange_n(&p->lsfg_ready_gen, 0u, __ATOMIC_ACQ_REL);
    if (gen != 0u) {
        __atomic_fetch_add(&p->lsfg_claims, 1u, __ATOMIC_ACQ_REL);
    }
    return gen;
}

static void pacer_lsfg_retire_claim(OptiFlipPacer *p, uint64_t gen) {
    if (!p || gen == 0u) {
        return;
    }
    /* No newer generation can be published while this claim is held, but
     * guard anyway so a late retire can never clear a fresh publication.
     * hfw10.paired_seq is intentionally left intact: the generated+real pair
     * may still be pending in VideoOut until the next frame's first actual
     * flip is submitted (a native-only frame clears pair status then). */
    if (__atomic_load_n(&p->lsfg_ready_gen, __ATOMIC_ACQUIRE) == 0u) {
        __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
        __atomic_store_n(&p->swap_fg_min_words, 0u, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&p->lsfg_consumed_gen, gen, __ATOMIC_RELEASE);
    (void)__atomic_sub_fetch(&p->lsfg_claims, 1u, __ATOMIC_ACQ_REL);
}

static int pacer_lsfg_slot_matches(const OptiFlipPacer *p,
                                   uint32_t            cur,
                                   uint32_t            rot,
                                   uint64_t            gen) {
    if (!p || __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) !=
                  (uint32_t)OPTI_FG_LSFG) {
        return 1;
    }
    return (gen != 0u && p->swap_fg_lsfg_gen[cur][rot] == gen) ? 1 : 0;
}

/* Submits pre-recorded swapchain FG PM4 block via sceAgcDriverSubmitDcb for non-AGC
 * sceVideoOutSubmitFlip games OR AGC inline headroom/layout fallback (runs on Present Worker;
 * lazily allocates two aligned DM staging slots: 64 KiB legacy or 192 KiB LSFG/Crimson/PBZ Base). */
static void pacer_vo_submit_swap_fg_worker(OptiFlipPacer *p,
                                           OptiFlipSlot  *slot,
                                           uint64_t       label_va,
                                           uint32_t       label_val,
                                           int            is_aux_label) {
    uint32_t          n           = 0u;
    uint32_t         *dst         = NULL;
    uint32_t          ring_idx;
    uint32_t          b;
    uint64_t          vo_fence_va;
    OptiAgcSubmitDesc desc;
    int32_t           rc          = -1;
    int               holding_rdr = 0;
    const int         dec_pending = (p && slot && slot->vo_submit_fg == 1u) ? 1 : 0;
    const uint64_t    lsfg_gen    = (p && slot) ? slot->lsfg_gen : 0u;

    if (!p || !slot || !slot->vo_submit_fg ||
        !p->ops.agc_submit_dcb || label_va == 0u ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        slot->vo_fg_cur_slot < 0 || slot->vo_fg_cur_slot >= (int8_t)OPTI_FLIP_MAX_SWAP_BUFS ||
        slot->vo_fg_rot >= (uint8_t)OPTI_FLIP_SWAP_FG_ROTATIONS) {
        goto fail_passthrough;
    }
    if (!pacer_ensure_vo_submit_bufs(p)) {
        goto fail_passthrough;
    }

    ring_idx = p->vo_submit_rr % OPTI_FLIP_VO_SUBMIT_SLOTS;
    dst      = (uint32_t *)p->vo_submit_va[ring_idx];
    if (!dst) {
        goto fail_passthrough;
    }
    /* Never overwrite a staging DM slot whose previous GPU submission has not retired yet */
    const uint32_t reserved = __atomic_load_n(&p->vo_submit_slot_lbl[ring_idx], __ATOMIC_ACQUIRE);
    if (reserved != 0u &&
        (int32_t)(pacer_read_gpu_label_at(p, label_va) - reserved) < 0) {
        goto fail_passthrough;
    }

    vo_fence_va = pacer_vo_fg_fence_va(p);

    /* Keep swap_fg_readers held across memcpy + submit + label publish so GPU worker
     * cannot vkResetCommandBuffer live descriptor/push buffers while submit is in flight! */
    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    holding_rdr = 1;
    if (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST) &&
        p->swap_fg_valid[slot->vo_fg_cur_slot][slot->vo_fg_rot]) {
        const uint32_t cur = (uint32_t)slot->vo_fg_cur_slot;
        const uint32_t rot = (uint32_t)slot->vo_fg_rot;
        if (pacer_lsfg_slot_matches(p, cur, rot, lsfg_gen) &&
            p->swap_fg_gen_buf0[cur][rot] == slot->gen_buf_idx &&
            p->swap_fg_gen_buf1[cur][rot] == slot->gen_buf_idx2 &&
            p->swap_fg_real_buf[cur][rot] == slot->real_buf_idx) {
            n = p->swap_fg_word_count[cur][rot];
            {
                const size_t stage_cap = (p->vo_submit_bytes > 0u)
                                             ? (size_t)p->vo_submit_bytes
                                             : (size_t)OPTI_FLIP_VO_SUBMIT_BYTES;
                if (n > 0u && (size_t)(n + 8u) * sizeof(uint32_t) <= stage_cap) {
                    const uint32_t *src_words = pacer_swap_fg_words_ptr(p, cur, rot);
                    if (!src_words) {
                        n = 0u;
                    } else {
                        memcpy(dst, src_words, (size_t)n * sizeof(uint32_t));
                    }
                } else {
                    n = 0u;
                }
            }
            if (n > 0u) {
                for (b = 0u; b < p->swap_fg_barrier_count[cur][rot]; ++b) {
                    const uint32_t off = p->swap_fg_barrier_offs[cur][rot][b];
                    if (off + 17u <= n) {
                        const uint32_t fv =
                            __atomic_add_fetch(&p->vo_fg_fence_counter, 1u, __ATOMIC_ACQ_REL);
                        if (vo_fence_va != 0u) {
                            dst[off + 3u]  = (uint32_t)vo_fence_va;
                            dst[off + 4u]  = (uint32_t)(vo_fence_va >> 32);
                            dst[off + 10u] = (uint32_t)vo_fence_va;
                            dst[off + 11u] = (uint32_t)(vo_fence_va >> 32);
                        }
                        dst[off + 5u]  = fv;
                        dst[off + 12u] = fv;
                    }
                }
            }
        }
    }

    if (n == 0u) {
        goto fail_passthrough;
    }

    /* Append closing 8-word bottom-of-pipe EOP + full GL2/GL1/GLV/GLM RELEASE_MEM GPU label packet */
    dst[n + 0u] = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst[n + 1u] = OPTI_PS5VK_BARRIER_EOP_FULL_WORD;
    dst[n + 2u] = OPTI_PS5VK_BARRIER_DATA_SEL;
    dst[n + 3u] = (uint32_t)label_va;
    dst[n + 4u] = (uint32_t)(label_va >> 32);
    dst[n + 5u] = label_val;
    dst[n + 6u] = 0u;
    dst[n + 7u] = 0u;

    if (p->ops.flush_cache) {
        p->ops.flush_cache(dst, (size_t)(n + 8u) * sizeof(uint32_t));
    }

    desc.words      = dst;
    desc.word_count = n + 8u;
    desc._pad       = 0u;
    rc              = p->ops.agc_submit_dcb(&desc);
    if (rc == 0) {
        __atomic_store_n(&p->vo_submit_slot_lbl[ring_idx], label_val, __ATOMIC_RELEASE);
        p->vo_submit_rr++;
        if (is_aux_label) {
            __atomic_store_n(&p->last_vo_fg_gpu_label, label_val, __ATOMIC_SEQ_CST);
        } else {
            __atomic_store_n(&p->last_fg_gpu_label, label_val, __ATOMIC_SEQ_CST);
        }
        __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
        if (dec_pending) {
            __atomic_fetch_sub(&p->vo_submit_pending, 1, __ATOMIC_SEQ_CST);
        }
        __atomic_fetch_add(&p->stat_flip_fg_injected, 1u, __ATOMIC_RELAXED);
        slot->lsfg_gen = 0u;
        pacer_lsfg_retire_claim(p, lsfg_gen);
        if (!p->cfg.flip_is_agc_dcb && p->ops.agc_suspend_point) {
            (void)p->ops.agc_suspend_point();
        }
        return;
    }

fail_passthrough:
    if (holding_rdr) {
        __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    }
    if (dec_pending) {
        __atomic_fetch_sub(&p->vo_submit_pending, 1, __ATOMIC_SEQ_CST);
    }
    if (p && slot) {
        pacer_release_buf_in_use_seq(p, slot->gen_buf_idx, slot->seq);
        /* LSFG block was single-use; worker will rebuild the next graph step. */
        pacer_release_buf_in_use_seq(p, slot->gen_buf_idx2, slot->seq);
        pacer_release_buf_in_use_seq(p, slot->real_buf_idx, slot->seq);
        if (!is_aux_label) {
            slot->use_gpu_label = 0u;
        }
        slot->gen_count     = 0u;
        slot->gen_buf_idx   = -1;
        slot->gen_buf_idx2  = -1;
        slot->real_buf_idx  = -1;
        slot->fg_ts_slot    = -1;
        slot->lsfg_gen      = 0u;
    }
    pacer_lsfg_retire_claim(p, lsfg_gen);
}

static int pacer_wait_gpu_label_at(OptiFlipPacer *p,
                                   uint64_t       label_va,
                                   uint32_t       target_lbl,
                                   int           *waited_out) {
    uint64_t t_start;
    uint64_t now;
    uint32_t first_lbl;
#ifdef __PROSPERO__
    uint32_t burst = 64u;
#endif

    if (!p || label_va == 0u || __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    if (target_lbl && label_va == p->cfg.gpu_label_va &&
        __atomic_load_n(&p->rt_rejected_label, __ATOMIC_ACQUIRE) == target_lbl) return 1;
    first_lbl = pacer_read_gpu_label_at(p, label_va);
    if ((int32_t)(first_lbl - target_lbl) >= 0) {
        __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    if (waited_out) {
        *waited_out = 1;
    }
    t_start = pacer_now_ns(p);
    while (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        if (target_lbl && label_va == p->cfg.gpu_label_va &&
            __atomic_load_n(&p->rt_rejected_label, __ATOMIC_ACQUIRE) == target_lbl) return 1;
#ifdef __PROSPERO__
        uint32_t sp;
        /* Preserve the fast completion path. After a sleep, avoid flushing
         * the same cache line 64 times per retry on a long GPU wait. */
        for (sp = 0u; sp < burst; ++sp) {
            const uint32_t sp_lbl = pacer_read_gpu_label_at(p, label_va);
            if ((int32_t)(sp_lbl - target_lbl) >= 0) {
                __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
                return 0;
            }
            pacer_cpu_pause();
        }
        burst = 8u;
#else
        const uint32_t cur_lbl = pacer_read_gpu_label_at(p, label_va);
        if ((int32_t)(cur_lbl - target_lbl) >= 0) {
            __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
            return 0;
        }
#endif
        now = pacer_now_ns(p);
        if (now > t_start && (now - t_start) >= OPTI_PACER_LABEL_TIMEOUT) {
            const uint32_t cto =
                __atomic_fetch_add(&p->consec_label_timeouts, 1u, __ATOMIC_ACQ_REL) + 1u;
            __atomic_fetch_add(&p->stat_label_timeouts, 1u, __ATOMIC_RELAXED);
            if (cto >= 3u) {
                __atomic_store_n(&p->gpu_fault_paused, 1, __ATOMIC_SEQ_CST);
                __atomic_store_n(&p->lag_paused, 1, __ATOMIC_SEQ_CST);
                pacer_restore_flip_rate(p);
                pacer_set_detail(p, "auto-paused (GPU timeout)");
            }
            return 1;
        }
        pacer_sleep_us(p, 100u);
    }
    return 1;
}

static void pacer_maybe_measure_refresh(OptiFlipPacer *p, int32_t handle) {
    /* Non-blocking delayed HDMI re-measure trigger (+1.5 s / +3.5 s after ConfigureOutput(15)) */
    const uint64_t re_at = __atomic_load_n(&p->refresh_remeasure_at_ns, __ATOMIC_ACQUIRE);
    if (re_at != 0u && __atomic_load_n(&p->refresh_measured, __ATOMIC_ACQUIRE)) {
        const uint64_t now_re = pacer_now_ns(p);
        if (now_re >= re_at) {
            __atomic_store_n(&p->refresh_remeasure_at_ns, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->refresh_measured, 0u, __ATOMIC_RELEASE);
        }
    }
    if (!__atomic_load_n(&p->refresh_measured, __ATOMIC_ACQUIRE) && handle >= 0) {
        pacer_measure_refresh_once(p, handle);
    }
}

/* GY06 capture journal handoff. The GOT is already replaced with the module
 * hook. A pre-existing call may still be in flight; only quiescent identical
 * snapshots are considered. No GPU commands on this path. */
static int gy06_snapshot(const OptiGy06Journal *src, OptiGy06Journal *out) {
    OptiGy06Journal again;
    if (!src || !out) {
        return -1;
    }
    if (__atomic_load_n(&src->magic, __ATOMIC_ACQUIRE) != OPTI_GY06_JOURNAL_MAGIC) {
        return -1;
    }
    if (__atomic_load_n(&src->inflight, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    memcpy(out, src, sizeof(*out));
    if (__atomic_load_n(&src->inflight, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    memcpy(&again, src, sizeof(again));
    if (memcmp(out, &again, sizeof(again)) ||
        __atomic_load_n(&src->inflight, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&src->next, __ATOMIC_ACQUIRE) != out->next ||
        __atomic_load_n(&src->flags, __ATOMIC_ACQUIRE) != out->flags) {
        return 0;
    }
    return opti_gy06_complete(out);
}

static int gy06_seed_journal(OptiFlipPacer *p, const OptiGy06Journal *src) {
    OptiGy06Journal j;
    OptiEarlySwapData chosen;
    int rc, selected = -1, candidates = 0;
    uint32_t i;
    memset(&j, 0, sizeof(j));
    rc = gy06_snapshot(src, &j);
    if (!rc) {
        return -5;
    }
    if (!p->gy06_journal_logged) {
        p->gy06_journal_logged = 1u;
        opti_core_logf(rc < 0 ? OPTI_LOG_WARN : OPTI_LOG_INFO, "pacer",
                       "GY06 journal next=%u flags=%#x inflight=%u ready=%d",
                       (unsigned)j.next, (unsigned)j.flags, (unsigned)j.inflight, rc);
        for (i = 0u; i < j.next && i < OPTI_GY06_JOURNAL_MAX; ++i) {
            const OptiGy06Entry *e = &j.entries[i];
            opti_core_logf(OPTI_LOG_INFO, "pacer",
                           "GY06 early_reg[%u] done=%u rc=%d handle=%d set=%d start=%d count=%d captured=%u survives=%d",
                           (unsigned)i, (unsigned)e->done, (int)e->rc, (int)e->handle,
                           (int)e->set_index, (int)e->start_index, (int)e->count,
                           (unsigned)e->captured, opti_gy06_survives(&j, i));
        }
    }
    if (rc < 0) {
        return -4;
    }
    for (i = 0u; i < j.next; ++i) {
        int32_t current;
        if (!opti_gy06_survives(&j, i)) {
            continue;
        }
        candidates++;
        current = pacer_vo_current_buffer(p, j.entries[i].handle);
        if (current < 2 || current >= 4) {
            continue;
        }
        if (selected >= 0) {
            opti_core_logf(OPTI_LOG_WARN, "pacer",
                           "GY06 multiple active gameplay candidates; no promotion");
            return -4;
        }
        selected = (int)i;
    }
    if (!candidates) {
        opti_core_logf(OPTI_LOG_WARN, "pacer", "GY06 no surviving registered gameplay pair");
        return -4;
    }
    if (selected < 0) {
        return -5; /* wait for actual gameplay presentation */
    }
    if (j.entries[selected].set_index != 1) {
        opti_core_logf(OPTI_LOG_WARN, "pacer",
                       "GY06 surviving pair is not gameplay set 1; no promotion");
        return -4;
    }
    opti_gy06_to_early(&j.entries[selected], &chosen);
    {
        OptiGy06Journal verify;
        if (gy06_snapshot(src, &verify) != 1 || memcmp(&j, &verify, sizeof(j))) {
            return -5;
        }
    }
    rc = opti_flip_pacer_seed_early_swapchain(p, &chosen);
    if (!rc) {
        opti_core_logf(OPTI_LOG_INFO, "pacer",
                       "GY06 selected journal entry=%d handle=%d set=%d start=%d count=%d",
                       selected, (int)chosen.handle, (int)chosen.set_index,
                       (int)chosen.start_index, (int)chosen.buf_count);
    }
    return rc;
}

/* =========================================================================
 * Present Worker Thread
 * ========================================================================= */
int opti_flip_pacer_step_worker(OptiFlipPacer *p) {
    uint64_t     done;
    uint64_t     pub;
    OptiFlipSlot slot;
    uint64_t     now;
    int          want_gen;

    if (!p) {
        return 0;
    }

    if (p->cfg.gy05_capture && p->cfg.early_swap_data_va &&
        !__atomic_load_n(&p->gy05_live_seen, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        p->gy05_seed_polls < 1200u) {
        const uint64_t t = pacer_now_ns(p);
        if (t >= p->gy05_seed_next_ns) {
            int rc;
            p->gy05_seed_next_ns = t + UINT64_C(100000000); /* one query per 100 ms */
            ++p->gy05_seed_polls;
            rc = p->cfg.gy06_journal
                     ? gy06_seed_journal(p, (const OptiGy06Journal *)(uintptr_t)p->cfg.early_swap_data_va)
                     : opti_flip_pacer_seed_early_swapchain(
                           p, (const OptiEarlySwapData *)(uintptr_t)p->cfg.early_swap_data_va);
            if (rc == 0 || rc == -3 || rc == -4) {
                p->gy05_seed_polls = 1200u;
            } else if (p->gy05_seed_polls == 1200u) {
                opti_core_logf(OPTI_LOG_WARN, "pacer",
                               "GY05 early candidate timeout rc=%d; waiting for live Reg2", rc);
            }
        }
    }

    if (p->cfg.gy12_active) {
        const uint32_t segs = __atomic_load_n(&p->gy25_seg_count, __ATOMIC_ACQUIRE);
        const uint32_t fail = __atomic_load_n(&p->gy25_seg_failed, __ATOMIC_ACQUIRE);
        const uint32_t tag  = fail ? (0x10000u | fail) : segs;
        if (tag != 0u && p->gy25_seg_logged != tag && (fail || p->gy25_seg_logged == 0u)) {
            p->gy25_seg_logged = tag;
            opti_core_logf((uint8_t)(fail ? OPTI_LOG_WARN : OPTI_LOG_INFO), "pacer",
                           "GY25 lsfg_segmented: fail=%u segments=%u words=%u (1=bad_pm4 2=too_many 3=no_chunk 4=cursor 5=no_block)",
                           (unsigned)fail, (unsigned)segs, (unsigned)p->gy25_seg_words);
        }
    }

    {
        PacerFgRejectDiag rj;
        const uint32_t    epoch = __atomic_load_n(&p->diag_fg_epoch, __ATOMIC_ACQUIRE);
        if (pacer_read_fg_reject_diag(p, &rj) && rj.code != 0u && rj.epoch == epoch) {
            uint8_t expected = 0u;
            if (__atomic_compare_exchange_n(&p->diag_fg_reject_logged, &expected, 1u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                if (__atomic_load_n(&p->diag_fg_epoch, __ATOMIC_ACQUIRE) != rj.epoch) {
                    __atomic_store_n(&p->diag_fg_reject_logged, 0u, __ATOMIC_RELEASE);
                } else {
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                                   "agc_fg_diag: fb=%u code=%u n=%u room=%u cur=%d prev=%d cnt=%u start=%d bad=%u",
                                   (unsigned)__atomic_load_n(&p->diag_fg_fallback_used, __ATOMIC_ACQUIRE),
                                   (unsigned)rj.code,
                                   (unsigned)rj.n_words,
                                   (unsigned)rj.room_words,
                                   (int)rj.cur_slot,
                                   (int)rj.prev_idx,
                                   (unsigned)p->swap_buf_count,
                                   (int)p->swap_start_index,
                                   (unsigned)__atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE));
                }
            }
        }
    }

    if (__atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE) != 0u) {
        PacerFgRejectDiag rj;
        const uint32_t    epoch = __atomic_load_n(&p->diag_fg_epoch, __ATOMIC_ACQUIRE);
        if (pacer_read_fg_standby_diag(p, &rj) && rj.code != 0u && rj.epoch == epoch) {
            uint8_t expected = 0u;
            if (__atomic_compare_exchange_n(&p->small_dcb_logged, &expected, 1u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                if (__atomic_load_n(&p->diag_fg_epoch, __ATOMIC_ACQUIRE) != rj.epoch) {
                    __atomic_store_n(&p->small_dcb_logged, 0u, __ATOMIC_RELEASE);
                } else {
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "pacer",
                                   "small_dcb_standby: rc=%u min_w=%u room=%u rt_st=%u probes=%u",
                                   (unsigned)rj.code,
                                   (unsigned)rj.n_words,
                                   (unsigned)rj.room_words,
                                   (unsigned)rj.rt_st,
                                   (unsigned)rj.probes);
                }
            }
        }
    }

    if (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        __atomic_exchange_n(&p->rt_append_need_bufs, 0u, __ATOMIC_ACQ_REL) != 0u) {
        if (!pacer_ensure_vo_submit_bufs(p)) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "pacer",
                           "rt_append_stage: unavailable need=%u existing=%u mode=%u",
                           (unsigned)pacer_vo_submit_need_bytes(p),
                           (unsigned)p->vo_submit_bytes,
                           (unsigned)__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE));
            __atomic_store_n(&p->rt_append_state, 3u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
        } else {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                           "rt_append_stage: ready bytes=%u slots=%u mode=%u",
                           (unsigned)p->vo_submit_bytes,
                           (unsigned)OPTI_FLIP_VO_SUBMIT_SLOTS,
                           (unsigned)__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE));
        }
    }

    done = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
    pub  = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    if (pub <= done) {
        if (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
            const uint64_t pass_now = __atomic_load_n(&p->stat_passthrough, __ATOMIC_ACQUIRE);
            if (pass_now > p->idle_measure_pass) {
                const int32_t h_idle = __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE);
                p->idle_measure_pass = pass_now;
                /* Shadows Base can start entirely in passthrough. Avoid
                 * taking nine vblanks for an unused refresh estimate. */
                if (!p->cfg.acs_base || __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
                    __atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE)) {
                    pacer_maybe_measure_refresh(p, h_idle);
                }
            }
        }
        pacer_maybe_recover_lag(p);
        return 0;
    }

    slot = p->ring[(done + 1u) % OPTI_FLIP_RING_SIZE];
    if (slot.seq != done + 1u) {
        return 0;
    }

    pacer_maybe_measure_refresh(p, slot.handle);

    /* Non-AGC sceVideoOutSubmitFlip games: submit pre-recorded swapchain FG DCB before label wait */
    if (slot.vo_submit_fg == 1u) {
        pacer_vo_submit_swap_fg_worker(p, &slot, p->cfg.gpu_label_va, slot.label_val, 0);
    }

    /* Wait for GPU bottom-of-pipe label completion (with cache flush + bounded timeout) */
    {
        int            label_timed_out = 0;
        int            waited_for_gpu  = 0;
        const uint32_t hz              = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
        const uint64_t vb_raw          = __atomic_load_n(&p->vblank_ns, __ATOMIC_RELAXED);
        const uint64_t vblank          = (vb_raw > 0u)
                                             ? vb_raw
                                             : ((hz >= 100u) ? OPTI_PACER_VBLANK_120_NS
                                                             : OPTI_PACER_VBLANK_60_NS);
        const uint64_t base_per        = opti_flip_pacer_base_period_ns(
            p, (slot.gen_count > 0u) ? (slot.gen_count + 1u) : 2u);

        if (slot.use_gpu_label && p->cfg.gpu_label_va != 0u &&
            !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
            label_timed_out = pacer_wait_gpu_label_at(p, p->cfg.gpu_label_va,
                                                      slot.label_val, &waited_for_gpu);
        }

        /* Harvest real 100 MHz GPU duration only when the GPU label completed cleanly */
        if (!label_timed_out && slot.fg_ts_slot >= 0) {
            pacer_harvest_fg_ts(p, slot.fg_ts_slot);
        }

        now = pacer_now_ns(p);
        __atomic_store_n(&p->gpu_done_seq, slot.seq, __ATOMIC_RELEASE);
        opti_antilag_on_gpu_done(&p->antilag, slot.seq, now);

        /* Feedback-free GPU EOP cadence EWMA: measure ONLY true GPU waits (never our own sleeps!) */
        if (!label_timed_out && slot.use_gpu_label && now > 0u) {
            const uint64_t min_per = vblank * 2u;
            if (waited_for_gpu) {
                if (p->last_true_eop_ns != 0u &&
                    slot.seq == p->last_true_eop_seq + 1u &&
                    now > p->last_true_eop_ns) {
                    uint64_t dt = now - p->last_true_eop_ns;
                    if (dt < min_per) {
                        dt = min_per;
                    } else if (dt > UINT64_C(50000000)) {
                        dt = UINT64_C(50000000);
                    }
                    p->smooth_period_ns = (p->smooth_period_ns != 0u)
                                              ? ((p->smooth_period_ns * 7u + dt) / 8u)
                                              : dt;
                }
                p->last_true_eop_ns  = now;
                p->last_true_eop_seq = slot.seq;
            } else if (p->smooth_period_ns != 0u) {
                const uint64_t target = (base_per > min_per) ? base_per : min_per;
                if (p->smooth_period_ns > target) {
                    uint64_t delta = (p->smooth_period_ns - target) / 50u;
                    if (delta == 0u) {
                        delta = 1u;
                    }
                    p->smooth_period_ns -= delta;
                } else if (p->smooth_period_ns < target) {
                    uint64_t delta = (target - p->smooth_period_ns) / 50u;
                    if (delta == 0u) {
                        delta = 1u;
                    }
                    p->smooth_period_ns += delta;
                }
                if (p->smooth_period_ns < min_per) {
                    p->smooth_period_ns = min_per;
                }
            }
        }

        want_gen = (!label_timed_out) &&
                   pacer_gen_submit_allowed(p) &&
                   (slot.gen_count > 0u) &&
                   (slot.gen_buf_idx >= 0);

        {
            int32_t        safe_flip_mode = slot.flip_mode;
            uint32_t       gen_presented  = 0u;
            const uint64_t pub_now        = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
            const uint64_t backlog        = (pub_now > slot.seq) ? (pub_now - slot.seq) : 0u;
            const int      catchup_skip   = backlog > 2u ||
                (backlog == 2u && slot.low_latency);
            uint64_t       t_anchor       = 0u;
            uint64_t       step_ns        = 0u;
            int            pace_120hz     = 0;

            if (want_gen) {
                uint32_t       g;
                uint32_t       bp_tries = 0u;
                const uint32_t nb       = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
                const int64_t  fg_arg   = (slot.flip_arg > 0) ? (slot.flip_arg - 1) : 0;
                uint32_t       max_gen;
                int            gen_cancelled = 0;

                /* Never allow tearing HSYNC/immediate flip modes (2, 3, 6) during FG presentation */
                if (safe_flip_mode == 2 || safe_flip_mode == 3 || safe_flip_mode == 6) {
                    safe_flip_mode = 1; /* VSYNC */
                    __atomic_fetch_add(&p->stat_flip_mode_clamps, 1u, __ATOMIC_RELAXED);
                }

                if (!pacer_gen_submit_allowed(p)) {
                    max_gen       = 0u;
                    gen_cancelled = 1;
                } else {
                    if (!__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) &&
                        p->ops.vo_set_flip_rate && slot.handle >= 0) {
                        if (p->ops.vo_set_flip_rate(slot.handle, 0) == 0) {
                            __atomic_store_n(&p->flip_rate_unlocked, 1u, __ATOMIC_RELEASE);
                        }
                    }

                    /* Cap generated flips to 1 on genuine <= 60 Hz panels (physical ceiling is 2x);
                     * during transient 3..5 frame bursts (pub_now > slot.seq + 2), gracefully skip
                     * Gen flips for 1 frame to catch up immediately with ZERO lag_paused blackout! */
                    if (catchup_skip) {
                        max_gen = 0u;
                        pacer_release_buf_in_use_seq(p, slot.gen_buf_idx, slot.seq);
                        pacer_release_buf_in_use_seq(p, slot.gen_buf_idx2, slot.seq);
                    } else {
                        max_gen = (hz <= 60u && slot.gen_count > 1u) ? 1u : slot.gen_count;

                        /* Back-pressure guard: keep VideoOut queue depth <= 1 before emitting pair */
                        while (pacer_vo_pending(p, slot.handle) > 1 && bp_tries < 4u &&
                               pacer_gen_submit_allowed(p)) {
                            __atomic_fetch_add(&p->stat_bp_waits, 1u, __ATOMIC_RELAXED);
                            if (p->ops.vo_wait_vblank) {
                                (void)p->ops.vo_wait_vblank(slot.handle);
                            } else {
                                pacer_sleep_us(p, 1000u);
                            }
                            bp_tries++;
                        }
                        if (!pacer_gen_submit_allowed(p)) {
                            max_gen       = 0u;
                            gen_cancelled = 1;
                        }
                    }
                }

                /* 120 Hz VSYNC/VRR inter-flip pacing (60 Hz VSYNC stays strictly 0 sleep so
                 * hardware VSYNC FIFO spaces 16.68 ms / 16.68 ms natively!). */
                /* At 30 -> 90, one vblank per generated flip packs the two
                 * generated frames together and leaves a long final gap.
                 * Use the same absolute deadlines in either submission mode.
                 * A queued frame starts generating immediately (no pre-wait) so
                 * the worker drains one slot faster than a 30 FPS source arrives.
                 * Never extend a queued batch or override a 40 FPS request. */
                const uint32_t source = __atomic_load_n(&p->stat_hook_real_mfps, __ATOMIC_ACQUIRE);
                const int gta_90 = p->cfg.gta_x3_cadence && hz == 120u && max_gen == 2u &&
                    backlog <= 1u && source >= 28500u && source <= 31500u &&
                    __atomic_load_n(&p->game_raw_flip_rate, __ATOMIC_ACQUIRE) != 2 &&
                    pacer_verified_120(p);
                /* 40 -> 120 immediate mode needs the same absolute 3-vblank
                 * deadlines; VSYNC mode already paces with base_per. */
                const int gta_120 = p->cfg.gta_x3_cadence && safe_flip_mode == 0 &&
                    hz == 120u && max_gen == 2u && backlog <= 1u &&
                    source >= 36000u && source <= 44000u && pacer_verified_120(p);
                if (hz >= 100u && (safe_flip_mode != 0 || gta_90 || gta_120) &&
                    max_gen > 0u && backlog < 3u) {
                    const uint64_t eff_p = gta_90 ? vblank * 4u :
                        (gta_120 ? base_per :
                         ((p->smooth_period_ns != 0u) ? p->smooth_period_ns : base_per));
                    step_ns              = eff_p / (uint64_t)(max_gen + 1u);
                    if (step_ns < vblank) {
                        step_ns = vblank;
                    } else if (step_ns > UINT64_C(20000000)) {
                        step_ns = UINT64_C(20000000); /* 50 Hz floor keeps VRR strictly above LFC */
                    }
                    pace_120hz = 1;
                    if (backlog == 0u && p->last_present_ns != 0u) {
                        const uint64_t cur_ns = pacer_now_ns(p);
                        if (cur_ns >= p->last_present_ns && cur_ns < p->last_present_ns + step_ns) {
                            uint64_t       tgt = p->last_present_ns + step_ns;
                            const uint64_t cap = cur_ns + (step_ns / 2u);
                            if (tgt > cap) {
                                tgt = cap;
                            }
                            pacer_sleep_until_ns(p, tgt, 1, slot.seq);
                            if (!pacer_gen_submit_allowed(p)) {
                                max_gen       = 0u;
                                gen_cancelled = 1;
                            }
                        }
                    }
                }

                for (g = 0u; g < max_gen; ++g) {
                    int32_t gbuf;
                    if (!pacer_gen_submit_allowed(p)) {
                        gen_cancelled = 1;
                        break;
                    }
                    gbuf = (g == 0u) ? slot.gen_buf_idx : slot.gen_buf_idx2;
                    if (g > 0u && gbuf < 0 && nb > 0u) {
                        const uint32_t rr = __atomic_fetch_add(&p->gen_buf_rr, 1u, __ATOMIC_RELAXED);
                        gbuf              = p->gen_bufs[rr % nb];
                    }
                    if (g > 0u && pace_120hz && t_anchor != 0u) {
                        pacer_sleep_until_ns(p, t_anchor + (uint64_t)g * step_ns, 1, slot.seq);
                        if (!pacer_gen_submit_allowed(p)) {
                            gen_cancelled = 1;
                            break;
                        }
                    }
                    if (gbuf >= 0) {
                        int32_t grc;
                        int     cancelled = 0;
                        if (!pacer_wait_buf_idle(p, slot.handle, gbuf, 1)) {
                            gen_cancelled = 1;
                            break;
                        }
                        if (!pacer_gen_submit_allowed(p)) {
                            gen_cancelled = 1;
                            break;
                        }
                        grc = pacer_submit_flip_retry(p, slot.handle, gbuf,
                                                      safe_flip_mode, fg_arg, 2u, 1, &cancelled);
                        if (!cancelled && grc == 0) {
                            const uint64_t t_gen = pacer_now_ns(p);
                            if (t_anchor == 0u) {
                                t_anchor = t_gen;
                            }
                            pacer_mark_buf_flipped(p, gbuf);
                            pacer_hfw10_note(p, slot.seq,
                                             __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE), 1);
                            pacer_release_buf_in_use_seq(p, gbuf, slot.seq);
                            __atomic_fetch_add(&p->stat_fg_presented, 1u, __ATOMIC_RELAXED);
                            gen_presented++;
                            /* Keep existing software pacing for non-VSYNC immediate mode (0). */
                            if (safe_flip_mode == 0 && !pace_120hz &&
                                __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE) <= slot.seq + 1u) {
                                pacer_pace_vblank_gap(p, t_gen);
                            }
                        } else {
                            pacer_release_buf_in_use_seq(p, gbuf, slot.seq);
                            if (cancelled) {
                                gen_cancelled = 1;
                                break;
                            }
                        }
                    }
                }
                if (gen_cancelled) {
                    pacer_release_buf_in_use_seq(p, slot.gen_buf_idx, slot.seq);
                    pacer_release_buf_in_use_seq(p, slot.gen_buf_idx2, slot.seq);
                }
            } else if (__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) &&
                       (!__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
                        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
                        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
                        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
                        __atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE))) {
                pacer_restore_flip_rate(p);
            }

            if (gen_presented || !__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE)) {
                p->real_only_streak = 0u;
            } else if (++p->real_only_streak >= 8u) {
                pacer_restore_flip_rate(p);
                p->real_only_streak = 0u;
            }

            /* Pace Real flip on 120 Hz VSYNC/VRR cleanly at t_anchor + gen_presented * step_ns */
            if (pace_120hz && t_anchor != 0u && gen_presented > 0u) {
                pacer_sleep_until_ns(p, t_anchor + (uint64_t)gen_presented * step_ns, 1, slot.seq);
            }

            /* P0-C Zero-Flicker Real Present: when our GPU block copied the real frame into an
             * immutable owned scanout buffer (slot.real_buf_idx >= 0), flip OUR buffer instead of
             * live game_buf(0/1) so the game can NEVER overwrite a buffer HDMI is scanning out!
             * CRITICAL FALLBACK (ps5-mvfg loop_label_paced.inc:253-260): if VideoOut rejects our
             * separate-set buffer (e.g. during UE5 boot/splash/movie transition), IMMEDIATELY fall
             * back to slot.game_buf_idx with slot.flip_arg so flip_arg is NEVER dropped (dropping
             * flip_arg permanently deadlocks sceVideoOutGetFlipStatus)! */
            {
                const int32_t real_present_idx =
                    (want_gen && slot.real_buf_idx >= 0) ? slot.real_buf_idx : slot.game_buf_idx;
                int           real_ok = 0;

                if (real_present_idx != slot.game_buf_idx) {
                    (void)pacer_wait_buf_idle(p, slot.handle, real_present_idx, 0);
                }
                if (pacer_submit_flip_retry(p, slot.handle, real_present_idx,
                                            safe_flip_mode, slot.flip_arg, 30u, 0, NULL) == 0) {
                    pacer_mark_buf_flipped(p, real_present_idx);
                    pacer_hfw10_note(p, slot.seq,
                                     __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE), 0);
                    pacer_release_buf_in_use_seq(p, slot.real_buf_idx, slot.seq);
                    real_ok = 1;
                } else if (real_present_idx != slot.game_buf_idx) {
                    pacer_release_buf_in_use_seq(p, slot.real_buf_idx, slot.seq);
                    if (pacer_submit_flip_retry(p, slot.handle, slot.game_buf_idx,
                                                safe_flip_mode, slot.flip_arg, 30u, 0, NULL) == 0) {
                        pacer_mark_buf_flipped(p, slot.game_buf_idx);
                        pacer_hfw10_note(p, slot.seq,
                                         __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE), 0);
                        real_ok = 1;
                    }
                    if (!__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
                        const uint64_t ts = pacer_now_ns(p);
                        __atomic_store_n(&p->lag_paused_since_ns, ts > 0u ? ts : 1u, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->lag_paused, 1, __ATOMIC_SEQ_CST);
                        pacer_restore_flip_rate(p);
                        pacer_set_detail(p, "auto-paused (scanout fallback)");
                    }
                }
                if (real_ok) {
                    const uint64_t t_real = pacer_now_ns(p);
                    p->last_present_ns    = t_real;
                    __atomic_fetch_add(&p->stat_real_presented, 1u, __ATOMIC_RELAXED);
                    pacer_record_fps_sample(p, t_real, gen_presented);
                }
            }

#ifdef __PROSPERO__
            /* One-shot post-render pixel top-byte HDR10 check if attr80 format header was ambiguous */
            if (__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->swap_hdr_confirmed, __ATOMIC_ACQUIRE) &&
                __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 0u) {
                void    *probe_va   = NULL;
                uint32_t probe_w    = 0u;
                uint32_t probe_h    = 0u;
                uint32_t probe_gen  = 0u;
                uint8_t  probe_conf = 1u;
                uint32_t tries;
                for (tries = 0u; tries < 8u; ++tries) {
                    const uint32_t s1 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
                    uint32_t       s2;
                    if ((s1 & 1u) != 0u) {
                        pacer_cpu_pause();
                        continue;
                    }
                    probe_va   = p->game_swap_va[0];
                    probe_w    = p->scanout_width;
                    probe_h    = p->scanout_height;
                    probe_conf = __atomic_load_n(&p->swap_hdr_confirmed, __ATOMIC_ACQUIRE);
                    probe_gen  = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    s2 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
                    if (s1 == s2) {
                        break;
                    }
                    probe_va = NULL;
                    pacer_cpu_pause();
                }
                if (probe_va != NULL && !probe_conf &&
                    __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 0u) {
                    const int det = pacer_probe_swap_hdr_pixels(probe_va, probe_w, probe_h);
                    if (det == 0 || det == 1) {
                        int hdr_changed = 0;
                        pacer_desc_write_begin(p);
                        if (__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 0u &&
                            __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) == probe_gen &&
                            !__atomic_load_n(&p->swap_hdr_confirmed, __ATOMIC_ACQUIRE)) {
                            __atomic_store_n(&p->swap_hdr_confirmed, 1u, __ATOMIC_RELEASE);
                            if ((uint8_t)det != p->scanout_hdr) {
                                p->scanout_hdr = (uint8_t)det;
                                pacer_build_swap_descs_locked(p, p->scanout_width, p->scanout_height,
                                                              p->scanout_hdr, p->scanout_tiled);
                                pacer_build_scanout_descs_locked(p);
                                __atomic_fetch_add(&p->swap_gen, 1u, __ATOMIC_RELEASE);
                                hdr_changed = 1;
                            }
                        }
                        pacer_desc_write_end(p);
                        if (hdr_changed &&
                            !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
                            !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
                            pacer_publish_presenting_detail(p);
                        }
                    }
                }
            }
#endif
        }
    }

    __atomic_store_n(&p->worker_done, slot.seq, __ATOMIC_RELEASE);
    pacer_maybe_recover_lag(p);
    return 1;
}

static void *flip_pacer_worker_main(void *arg) {
    OptiFlipPacer *p = (OptiFlipPacer *)arg;
    while (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        if (!opti_flip_pacer_step_worker(p)) {
            const int enabled = __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE);
            const int inactive = __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
                                 __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE);
            const uint32_t sleep_us = !enabled ? 10000u : (inactive ? 1000u : 200u);
            pacer_sleep_us(p, sleep_us);
        }
    }
    /* Drain any already-enqueued game flips so zero flips are ever orphaned on stop */
    while (opti_flip_pacer_step_worker(p)) {
    }
    pacer_restore_flip_rate(p);
    return NULL;
}

/* =========================================================================
 * Lifecycle & Configuration API
 * ========================================================================= */
int opti_flip_pacer_init(OptiFlipPacer             *p,
                         const OptiFlipPacerConfig *cfg,
                         const OptiFlipPacerOps    *ops_override) {
    uint32_t i;
    if (!p || !cfg) {
        return -1;
    }
    memset(p, 0, sizeof(*p));
    p->cfg                 = *cfg;
    p->mem_budget_enforced = (cfg->mem_budget_bytes > 0u) ? 1u : 0u;
    p->last_handle      = -1;
    p->reg_handle       = -1;
    p->reg_set_index    = -1;
    p->reg_start_index  = -1;
    p->base_flip_rate     = 1;
    p->game_flip_rate     = -1;
    p->game_raw_flip_rate = -1;
    p->hdmi_120hz_state     = cfg->hdmi_120hz_boot_state;
    __atomic_store_n(&p->hdmi_120hz_requested,
                     (cfg->hdmi_120hz_boot_state == 1u || cfg->hdmi_120hz_boot_state == 3u) ? 1u : 0u,
                     __ATOMIC_RELEASE);
    __atomic_store_n(&p->hdmi_120hz_forced,
                     (cfg->hdmi_120hz_boot_state == 1u) ? 1u : 0u,
                     __ATOMIC_RELEASE);
    if (cfg->hdmi_120hz_boot_state == 1u || cfg->hdmi_120hz_boot_state == 3u) {
        __atomic_store_n(&p->refresh_remeasure_left, 2u, __ATOMIC_RELEASE);
    }
    {
        const uint32_t init_hz = (cfg->hdmi_120hz_boot_state == 1u) ? 120u : 60u;
        __atomic_store_n(&p->vblank_ns,
                         (init_hz == 120u) ? OPTI_PACER_VBLANK_120_NS : OPTI_PACER_VBLANK_60_NS,
                         __ATOMIC_RELAXED);
        __atomic_store_n(&p->period_ns,
                         (init_hz == 120u) ? (OPTI_PACER_VBLANK_120_NS * 3u) : (OPTI_PACER_VBLANK_60_NS * 2u),
                         __ATOMIC_RELAXED);
        __atomic_store_n(&p->refresh_hz, init_hz, __ATOMIC_RELEASE);
    }
    p->fg_multiplier     = (uint32_t)OPTI_FG_MULT_X2;
    p->swap_fg_rot_count = (uint8_t)OPTI_FLIP_SWAP_FG_PARITIES;
    p->gen_ready_buf     = -1;
    p->prev_game_buf     = -1;
    p->swap_set_index    = -1;
    p->require_gen_ready = 1u;
    for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
        p->observed_prev_slot[i] = -1;
    }
    for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
        p->scanout_phys[i] = -1;
    }
    for (i = 0u; i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
        p->vo_submit_phys[i] = -1;
    }
    for (i = 0u; i < 2u; ++i) {
        p->gy23_meta_va[i]   = NULL;
        p->gy23_meta_phys[i] = -1;
    }
    p->gy23_variant        = 0u;
    p->gy12_source_gen     = 0u;
    p->gy05_live_seen      = 0u;
    p->gy05_target_valid   = 0u;
    p->gy05_seed_polls     = 0u;
    p->gy06_journal_logged = 0u;
    p->gy05_seed_next_ns   = 0u;
    p->gy05_reg_epoch      = 0u;
    p->gy05_reg_logs       = 0u;
    p->gy25_seg_failed     = 0u;
    p->gy25_seg_count      = 0u;
    p->gy25_seg_words      = 0u;
    p->gy25_seg_logged     = 0u;
    pacer_reset_owned_buf_tracking(p);

    if (p->cfg.tsc_hz == 0u) {
        p->cfg.tsc_hz = OPTI_PACER_DEFAULT_TSC_HZ;
#ifdef __PROSPERO__
        if (sceKernelGetTscFrequency) {
            const uint64_t hz = sceKernelGetTscFrequency();
            if (hz > UINT64_C(100000000)) {
                p->cfg.tsc_hz = hz;
            }
        }
#endif
    }

    fill_default_ops(p, ops_override);
    opti_antilag_init(&p->antilag);
    if (pthread_mutex_init(&p->reg_mutex, NULL) == 0) {
        p->reg_mutex_init = 1u;
    }

    (void)install_got_hooks(p);
    if (p->cfg.early_swap_data_va != 0u && !p->cfg.gy05_capture) {
        (void)opti_flip_pacer_seed_early_swapchain(
            p, (const OptiEarlySwapData *)(uintptr_t)p->cfg.early_swap_data_va);
    }
    pacer_set_detail(p, (p->hook_installed || p->alt_vo_hook_installed)
                            ? "standby (FG OFF)"
                            : "idle (no flip GOT)");

    __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_IDLE, __ATOMIC_RELEASE);

    if (p->cfg.spawn_thread) {
        if (pthread_create(&p->worker_thread, NULL, flip_pacer_worker_main, p) == 0) {
            p->worker_spawned = 1u;
        }
    }
    return 0;
}

void opti_flip_pacer_shutdown(OptiFlipPacer *p) {
    opti_flip_pacer_shutdown_after_drain(p, 1);
}

void opti_flip_pacer_shutdown_after_drain(OptiFlipPacer *p, int pipeline_drained) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->paused, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->enabled, 0, __ATOMIC_SEQ_CST);

    /* 1. Restore game's original GOT slots FIRST and drain hook inflight == 0 */
    restore_got_hooks(p);

    /* 2. Stop & join present worker thread (draining any remaining queued real flips) */
    __atomic_store_n(&p->stop_flag, 1, __ATOMIC_SEQ_CST);
    if (p->worker_spawned) {
        (void)pthread_join(p->worker_thread, NULL);
        p->worker_spawned = 0u;
    } else {
        while (opti_flip_pacer_step_worker(p)) {
        }
    }

    /* 3. Drain pending flips, unregister Tier A set, and release Direct Memory */
    __atomic_store_n(&p->gpu_done_seq, 0u, __ATOMIC_RELEASE);
    /* A retired display label alone cannot override a failed device wait.
     * Detach without freeing in that case, as for a busy display set. */
    pacer_reg_lock(p);
    pacer_unregister_buffers_locked(p, 1, pipeline_drained);
    pacer_reg_unlock(p);
    pacer_restore_flip_rate(p);
    pacer_set_detail(p, "stopped");
    __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_STOPPED, __ATOMIC_RELEASE);
    free(p->lsfg_fg_words);
    p->lsfg_fg_words = NULL;
    p->lsfg_fg_cap   = 0u;
    if (p->reg_mutex_init) {
        (void)pthread_mutex_destroy(&p->reg_mutex);
        p->reg_mutex_init = 0u;
    }
}

void opti_flip_pacer_set_enabled(OptiFlipPacer *p,
                                 int            enabled,
                                 uint32_t       fg_multiplier,
                                 int            antilag_enabled) {
    uint32_t prev_mult;
    if (!p) {
        return;
    }
    if (fg_multiplier < 2u) {
        fg_multiplier = 2u;
    }
    if (fg_multiplier > 3u) {
        fg_multiplier = 3u;
    }
    prev_mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_RELAXED);
    __atomic_store_n(&p->fg_multiplier, fg_multiplier, __ATOMIC_RELEASE);
    __atomic_store_n(&p->antilag_enabled, antilag_enabled ? 1 : 0, __ATOMIC_RELEASE);

    if (enabled) {
        const int prev_en = __atomic_exchange_n(&p->enabled, 1, __ATOMIC_SEQ_CST);
        if (prev_en == 0) {
            pacer_reset_fg_diag(p, 1);
        } else if (prev_mult != fg_multiplier) {
            pacer_sync_fg_mode(p,
                               __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE),
                               fg_multiplier);
        }
        if (prev_en == 0) {
            /* Clear auto-pause latches ONLY on an explicit 0 -> 1 edge (not periodic 50 ms ticks!) */
            __atomic_store_n(&p->lag_paused, 0, __ATOMIC_RELEASE);
            __atomic_store_n(&p->lag_paused_since_ns, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->gpu_fault_paused, 0, __ATOMIC_RELEASE);
            __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
        }
        if (!__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_ARMED, __ATOMIC_RELEASE);
            if (__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
                pacer_publish_presenting_detail(p);
            } else if (!__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) {
                pacer_set_detail(p, "standby: toggle HDR or relaunch for swapchain");
            } else if (!__atomic_load_n(&p->separate_set_failed, __ATOMIC_ACQUIRE)) {
                pacer_set_detail(p, "armed (allocating swapchain scanout)");
            }
        }
    } else {
        __atomic_store_n(&p->enabled, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&p->lag_paused, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&p->lag_paused_since_ns, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->gpu_fault_paused, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
        __atomic_store_n(&p->fg_gpu_ns_ema, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->stat_gen_mfps, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
        pacer_hfw10_clear_pairs(p);
        p->consec_no_gen_flips      = 0u;
        p->stale_3d_flips           = 0u;
        pacer_reset_fg_diag(p, 1);
        pacer_restore_flip_rate(p);
        if (!__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_IDLE, __ATOMIC_RELEASE);
            pacer_set_detail(p, "standby (FG OFF)");
        }
    }
}

void opti_flip_pacer_pause(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->paused, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->lag_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->lag_paused_since_ns, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->fg_gpu_ns_ema, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->stat_gen_mfps, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
    pacer_hfw10_clear_pairs(p);
    p->consec_no_gen_flips      = 0u;
    p->stale_3d_flips           = 0u;
    pacer_reset_fg_diag(p, 1);
    __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_PAUSED, __ATOMIC_RELEASE);
    pacer_restore_flip_rate(p);
    pacer_set_detail(p, "paused (Rest Mode)");
}

void opti_flip_pacer_resume(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->lag_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->lag_paused_since_ns, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gpu_fault_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
    pacer_hfw10_clear_pairs(p);
    p->consec_no_gen_flips      = 0u;
    p->stale_3d_flips           = 0u;
    pacer_reset_fg_diag(p, 1);
    __atomic_store_n(&p->paused, 0, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_ARMED, __ATOMIC_RELEASE);
        if (__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
            pacer_publish_presenting_detail(p);
        } else if (!__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) {
            pacer_set_detail(p, "standby: toggle HDR or relaunch for swapchain");
        } else {
            __atomic_store_n(&p->separate_set_failed, 0u, __ATOMIC_RELEASE);
            pacer_set_detail(p, "armed (resuming)");
        }
    } else {
        __atomic_store_n(&p->state, (uint32_t)OPTI_PACER_IDLE, __ATOMIC_RELEASE);
        pacer_set_detail(p, "standby (FG OFF)");
    }
}

void opti_flip_pacer_clear_auto_pause(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->lag_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->lag_paused_since_ns, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gpu_fault_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->consec_label_timeouts, 0u, __ATOMIC_RELEASE);
    pacer_reset_fg_diag(p, 1);
    __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
    if (__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
        pacer_publish_presenting_detail(p);
    }
}

void opti_flip_pacer_set_standby_detail(OptiFlipPacer *p, const char *detail) {
    if (!p || !detail || detail[0] == '\0') {
        return;
    }
    if (!__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
        pacer_set_detail(p, "%s", detail);
    }
}

void opti_flip_pacer_set_scanout_hint(OptiFlipPacer *p,
                                      uint32_t       width,
                                      uint32_t       height,
                                      uint8_t        hdr_enabled) {
    if (!p) {
        return;
    }
    if (width >= 640u && width <= 7680u && height >= 360u && height <= 4320u) {
        __atomic_store_n(&p->hint_width, width, __ATOMIC_RELEASE);
        __atomic_store_n(&p->hint_height, height, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&p->hint_hdr, hdr_enabled ? 1u : 0u, __ATOMIC_RELEASE);
}

int opti_flip_pacer_get_scanout_target(const OptiFlipPacer *p,
                                       uint32_t             slot_parity,
                                       OptiGfx10Desc       *desc_out,
                                       int32_t             *buf_idx_out,
                                       uint32_t            *w_out,
                                       uint32_t            *h_out,
                                       uint8_t             *hdr_out) {
    uint32_t tries;
    if (!p || !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    for (tries = 0u; tries < 16u; ++tries) {
        const uint32_t s1    = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        uint32_t       n_gen;
        uint32_t       idx;
        OptiGfx10Desc  d;
        int32_t        bidx;
        uint32_t       sw;
        uint32_t       sh;
        uint8_t        shdr;
        uint32_t       s2;

        if ((s1 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        n_gen = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
        if (n_gen < OPTI_FLIP_SCANOUT_MIN) {
            return 0;
        }
        if (n_gen > OPTI_FLIP_SCANOUT_COUNT) {
            n_gen = OPTI_FLIP_SCANOUT_COUNT;
        }
        idx  = slot_parity % n_gen;
        d    = p->scanout_descs[idx];
        bidx = p->gen_bufs[idx];
        sw   = p->scanout_width;
        sh   = p->scanout_height;
        shdr = p->scanout_hdr;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            if (!d.valid) {
                return 0;
            }
            if (desc_out)    { *desc_out    = d; }
            if (buf_idx_out) { *buf_idx_out = bidx; }
            if (w_out)       { *w_out       = sw; }
            if (h_out)       { *h_out       = sh; }
            if (hdr_out)     { *hdr_out     = shdr; }
            return 1;
        }
        pacer_cpu_pause();
    }
    return 0;
}

void opti_flip_pacer_set_gen_buffers(OptiFlipPacer *p,
                                     const int32_t *buf_indices,
                                     uint32_t       count) {
    uint32_t i;
    if (!p) {
        return;
    }
    if (!buf_indices || count == 0u) {
        pacer_desc_write_begin(p);
        for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
            p->gen_bufs[i] = -1;
        }
        __atomic_store_n(&p->gen_buf_count, 0u, __ATOMIC_RELEASE);
        pacer_desc_write_end(p);
        return;
    }
    if (count > OPTI_FLIP_MAX_GEN_BUFS) {
        count = OPTI_FLIP_MAX_GEN_BUFS;
    }
    pacer_desc_write_begin(p);
    for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
        p->gen_bufs[i] = (i < count) ? buf_indices[i] : -1;
    }
    p->require_gen_ready = 0u; /* Manual/mock buffer registration */
    __atomic_store_n(&p->gen_buf_count, count, __ATOMIC_RELEASE);
    pacer_desc_write_end(p);
}

void opti_flip_pacer_notify_gen_ready(OptiFlipPacer *p,
                                      uint64_t       frame_seq,
                                      int32_t        gen_buf_idx) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->gen_ready_buf, gen_buf_idx, __ATOMIC_RELEASE);
    __atomic_store_n(&p->gen_ready_seq, frame_seq, __ATOMIC_RELEASE);
}

void opti_flip_pacer_set_agc_nop_fn(OptiFlipPacer *p, OptiAgcCbNopFn fn) {
    if (!p) {
        return;
    }
    p->ops.agc_cb_nop = fn;
    __atomic_store_n(&p->dcb_layout_bad, 0u, __ATOMIC_RELEASE);
}

void opti_flip_pacer_update_mem_budget(OptiFlipPacer *p,
                                       uint64_t       mem_budget_bytes) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->cfg.mem_budget_bytes, mem_budget_bytes, __ATOMIC_RELEASE);
    __atomic_store_n(&p->mem_budget_enforced, 1u, __ATOMIC_RELEASE);
}

void opti_flip_pacer_notify_camera_cut(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->cut_reset_pending, 1u, __ATOMIC_RELEASE);
    (void)__atomic_add_fetch(&p->cut_seq, 1u, __ATOMIC_ACQ_REL);
}

uint64_t opti_flip_pacer_cut_seq(const OptiFlipPacer *p) {
    return p ? __atomic_load_n(&p->cut_seq, __ATOMIC_ACQUIRE) : 0u;
}

uint64_t opti_flip_pacer_real_flip_seq(const OptiFlipPacer *p) {
    return p ? __atomic_load_n(&p->real_flip_seq, __ATOMIC_ACQUIRE) : 0u;
}

void opti_flip_pacer_notify_3d_frame(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_fetch_add(&p->scene_3d_seq, 1u, __ATOMIC_RELEASE);
}

void opti_flip_pacer_reset_3d_seq(OptiFlipPacer *p) {
    if (!p) {
        return;
    }
    __atomic_store_n(&p->scene_3d_seq, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->last_flip_3d_seq, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->stale_3d_flips, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
}

int opti_flip_pacer_get_swapchain_info(const OptiFlipPacer *p,
                                       uint32_t            *swap_gen_out,
                                       uint32_t            *buf_count_out,
                                       int32_t             *start_idx_out,
                                       OptiGfx10Desc        swap_descs_out[OPTI_FLIP_MAX_SWAP_BUFS],
                                       OptiGfx10Desc        scanout_descs_out[OPTI_FLIP_SCANOUT_COUNT],
                                       int32_t              gen_bufs_out[OPTI_FLIP_SCANOUT_COUNT],
                                       uint32_t            *w_out,
                                       uint32_t            *h_out,
                                       uint8_t             *hdr_out) {
    uint32_t tries;
    if (!p || !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE) ||
        (p->cfg.gy12_active &&
         !opti_flip_pacer_gy12_source_ready(p, OPTI_FG_FSR3))) {
        return 0;
    }
    for (tries = 0u; tries < 16u; ++tries) {
        const uint32_t s1    = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        uint32_t       n_gen;
        uint32_t       sgen;
        uint32_t       bcnt;
        int32_t        sidx;
        uint32_t       sw;
        uint32_t       sh;
        uint8_t        shdr;
        uint32_t       i;
        uint32_t       s2;

        if ((s1 & 1u) != 0u) {
            pacer_cpu_pause();
            continue;
        }
        bcnt  = p->swap_buf_count;
        n_gen = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
        if (bcnt < 2u || n_gen < OPTI_FLIP_SCANOUT_MIN) {
            return 0;
        }
        if (n_gen > OPTI_FLIP_SCANOUT_COUNT) {
            n_gen = OPTI_FLIP_SCANOUT_COUNT;
        }
        sgen = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
        sidx = p->swap_start_index;
        sw   = p->scanout_width;
        sh   = p->scanout_height;
        shdr = p->scanout_hdr;
        if (swap_descs_out) {
            for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
                swap_descs_out[i] = p->game_swap_descs[i];
            }
        }
        if (scanout_descs_out) {
            for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
                if (i < n_gen) {
                    scanout_descs_out[i] = p->scanout_descs[i];
                } else {
                    memset(&scanout_descs_out[i], 0, sizeof(scanout_descs_out[i]));
                }
            }
        }
        if (gen_bufs_out) {
            for (i = 0u; i < OPTI_FLIP_SCANOUT_COUNT; ++i) {
                gen_bufs_out[i] = (i < n_gen) ? p->gen_bufs[i] : -1;
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2 = __atomic_load_n(&p->swap_desc_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            if (swap_gen_out)  { *swap_gen_out  = sgen; }
            if (buf_count_out) { *buf_count_out = bcnt; }
            if (start_idx_out) { *start_idx_out = sidx; }
            if (w_out)         { *w_out         = sw; }
            if (h_out)         { *h_out         = sh; }
            if (hdr_out)       { *hdr_out       = shdr; }
            return 1;
        }
        pacer_cpu_pause();
    }
    return 0;
}

int opti_flip_pacer_needs_swap_fg_rebuild(const OptiFlipPacer *p,
                                          uint32_t             fg_mode,
                                          uint32_t             fg_mult,
                                          uint32_t             fg_cfg_hash,
                                          const OptiGfx10Desc *mv_desc,
                                          const OptiGfx10Desc *depth_desc) {
    OptiGfx10Desc zero_desc;
    const OptiGfx10Desc *mv  = mv_desc;
    const OptiGfx10Desc *dep = depth_desc;
    if (!p || !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    memset(&zero_desc, 0, sizeof(zero_desc));
    if (!mv)  { mv  = &zero_desc; }
    if (!dep) { dep = &zero_desc; }
    if (!__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE)) {
        return 1;
    }
    if (p->swap_fg_built_gen != __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) ||
        p->swap_fg_built_order_gen != __atomic_load_n(&p->swap_order_gen, __ATOMIC_ACQUIRE) ||
        p->swap_fg_built_mode != fg_mode ||
        p->swap_fg_mult != (uint8_t)fg_mult ||
        p->swap_fg_cfg_hash != fg_cfg_hash) {
        return 1;
    }
    if (opti_tsharp_equal(&p->swap_fg_mv_desc, mv) &&
        opti_tsharp_equal(&p->swap_fg_depth_desc, dep)) {
        return 0;
    }
    /* Only the current descriptor pair is baked into the recorded blocks. */
    return 1;
}

int opti_flip_pacer_begin_swap_fg_update(OptiFlipPacer *p) {
    uint32_t spins = 0u;
    uint32_t i;
    uint32_t rot;
    if (!p) {
        return 0;
    }
    __atomic_store_n(&p->lsfg_ready_gen, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->swap_fg_min_words, 0u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) > 0 && spins < 200000u) {
        pacer_cpu_pause();
        spins++;
    }
    /* Fail closed (leave existing slots intact and defer rebuild!) if ANY render/worker reader
     * is still inside swap_fg_words[], GPU has not retired the prior FG label, or RegisterBuffers2
     * is mid-reconfig — prevents vkResetCommandBuffer / live-DCB memcpy UAF crashes! */
    if (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) > 0 ||
        !opti_flip_pacer_is_gpu_idle(p) ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }
    __atomic_store_n(&p->swap_fg_out_parity, 0u, __ATOMIC_RELEASE);
    p->swap_fg_building_order_gen = __atomic_load_n(&p->swap_order_gen, __ATOMIC_ACQUIRE);
    p->swap_fg_rot_count = (uint8_t)OPTI_FLIP_SWAP_FG_PARITIES;
    for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
        for (rot = 0u; rot < OPTI_FLIP_SWAP_FG_ROTATIONS; ++rot) {
            p->swap_fg_valid[i][rot]         = 0u;
            p->swap_fg_word_count[i][rot]    = 0u;
            p->swap_fg_barrier_count[i][rot] = 0u;
            p->swap_fg_adds[i][rot]          = 0u;
            p->swap_fg_large[i][rot]         = 0u;
            p->swap_fg_prev_idx[i][rot]      = -1;
            p->swap_fg_gen_buf0[i][rot]      = -1;
            p->swap_fg_gen_buf1[i][rot]      = -1;
            p->swap_fg_real_buf[i][rot]      = -1;
            p->swap_fg_lsfg_gen[i][rot]      = 0u;
        }
    }
    return 1;
}

/* LSFG 4 builds fresh raw PM4 words for every real frame; its graph ring
 * places keep GPU work separate, so a previous copied block does not require
 * draining the whole GPU before staging the next frame. */
int opti_flip_pacer_begin_lsfg_update(OptiFlipPacer *p) {
    uint32_t i;
    uint32_t rot;
    uint64_t gen;
    if (!p) {
        return 0;
    }
    /* Never touch ready/slot state while a published or claimed LSFG
     * generation is still waiting for its real flip (or a VO submit is
     * draining). Defer without spinning or clearing so the hook can always
     * read its block. A legacy (non-LSFG) ready block may be replaced when the
     * active generator switches to LSFG. */
    if (__atomic_load_n(&p->lsfg_ready_gen, __ATOMIC_SEQ_CST) != 0u ||
        __atomic_load_n(&p->lsfg_claims, __ATOMIC_SEQ_CST) != 0u ||
        __atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) > 0 ||
        __atomic_load_n(&p->vo_submit_pending, __ATOMIC_SEQ_CST) != 0u ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }
    {
        const uint32_t built_mode =
            __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST) != 0u) {
            if (built_mode == (uint32_t)OPTI_FG_LSFG) {
                return 0; /* unconsumed LSFG publication is protected until claimed */
            }
            __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
            __atomic_store_n(&p->swap_fg_min_words, 0u, __ATOMIC_RELEASE);
            if (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) > 0) {
                return 0; /* legacy reader still active: defer slot rewrite */
            }
        }
        if (built_mode != (uint32_t)OPTI_FG_LSFG &&
            !opti_flip_pacer_is_gpu_idle(p)) {
            return 0; /* switching from a Vulkan-backed mode: drain before reusing storage */
        }
    }
    __atomic_store_n(&p->swap_fg_min_words, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->swap_fg_out_parity, 0u, __ATOMIC_RELEASE);
    p->swap_fg_building_order_gen = __atomic_load_n(&p->swap_order_gen, __ATOMIC_ACQUIRE);
    p->swap_fg_rot_count = (uint8_t)OPTI_FLIP_SWAP_FG_PARITIES;
    gen = __atomic_add_fetch(&p->lsfg_block_gen, 1u, __ATOMIC_ACQ_REL);
    __atomic_store_n(&p->lsfg_building_gen, gen, __ATOMIC_RELEASE);
    for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
        for (rot = 0u; rot < OPTI_FLIP_SWAP_FG_ROTATIONS; ++rot) {
            p->swap_fg_valid[i][rot]         = 0u;
            p->swap_fg_word_count[i][rot]    = 0u;
            p->swap_fg_barrier_count[i][rot] = 0u;
            p->swap_fg_adds[i][rot]          = 0u;
            p->swap_fg_large[i][rot]         = 0u;
            p->swap_fg_prev_idx[i][rot]      = -1;
            p->swap_fg_gen_buf0[i][rot]      = -1;
            p->swap_fg_gen_buf1[i][rot]      = -1;
            p->swap_fg_real_buf[i][rot]      = -1;
            p->swap_fg_lsfg_gen[i][rot]      = 0u;
        }
    }
    return 1;
}

static void pacer_encode_fence_barrier(uint32_t dst[17], uint64_t fence_addr, uint32_t fence_val) {
    dst[0]  = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst[1]  = OPTI_PS5VK_BARRIER_EOP_FULL_WORD;
    dst[2]  = OPTI_PS5VK_BARRIER_DATA_SEL;
    dst[3]  = (uint32_t)fence_addr;
    dst[4]  = (uint32_t)(fence_addr >> 32);
    dst[5]  = fence_val;
    dst[6]  = 0u;
    dst[7]  = 0u;
    dst[8]  = OPTI_PS5VK_WAIT_REG_MEM64_HDR;
    dst[9]  = OPTI_PS5VK_WAIT_GEQUAL_PFP;
    dst[10] = (uint32_t)fence_addr;
    dst[11] = (uint32_t)(fence_addr >> 32);
    dst[12] = fence_val;
    dst[13] = 0u;
    dst[14] = 0xFFFFFFFFu;
    dst[15] = 0xFFFFFFFFu;
    dst[16] = OPTI_PS5VK_WAIT_POLL_INTERVAL;
}

int opti_flip_pacer_set_swap_fg_slot_real_ex(OptiFlipPacer  *p,
                                             uint32_t        cur_idx,
                                             uint32_t        rotation,
                                             int32_t         prev_idx,
                                             int32_t         gen_buf0,
                                             int32_t         gen_buf1,
                                             int32_t         real_buf,
                                             const uint32_t *words,
                                             uint32_t        word_count,
                                             uint8_t         adds,
                                             uint8_t         is_lsfg) {
    const uint32_t rot         = rotation % OPTI_FLIP_SWAP_FG_ROTATIONS;
    const uint64_t fence_va    = pacer_swap_fg_fence_va(p);
    const uint64_t ts_start_va = opti_flip_pacer_fg_ts_start_va(p, cur_idx);
    const uint64_t ts_end_va   = opti_flip_pacer_fg_ts_end_va(p, cur_idx);
    const uint32_t bar_words   = (fence_va != 0u) ? 17u : 0u;
    const int      want_ts     = (ts_start_va != 0u && ts_end_va != 0u) ? 1 : 0;
    const uint32_t ts_hd_words = want_ts ? 8u : 0u;
    const uint32_t ts_tl_words = want_ts ? 8u : 0u;
    const uint32_t head_words  = bar_words + ts_hd_words;
    const uint32_t cap         = is_lsfg ? OPTI_FLIP_LSFG_MAX_WORDS : OPTI_FLIP_FG_MAX_WORDS;
    uint32_t      *dst_words;
    uint32_t       total_words;
    uint32_t       pos;
    uint32_t       bcount = 0u;
    if (!p || cur_idx >= OPTI_FLIP_MAX_SWAP_BUFS || !words ||
        word_count == 0u || word_count + head_words + ts_tl_words > cap) {
        return 0;
    }
    if (is_lsfg) {
        if (!p->lsfg_fg_words) {
            p->lsfg_fg_words = (uint32_t *)calloc(
                (size_t)OPTI_FLIP_MAX_SWAP_BUFS * (size_t)OPTI_FLIP_SWAP_FG_ROTATIONS *
                    (size_t)OPTI_FLIP_LSFG_MAX_WORDS,
                sizeof(uint32_t));
            if (!p->lsfg_fg_words) {
                return 0;
            }
            p->lsfg_fg_cap = OPTI_FLIP_LSFG_MAX_WORDS;
        }
        p->swap_fg_large[cur_idx][rot] = 1u;
        dst_words = pacer_swap_fg_words_ptr(p, cur_idx, rot);
    } else {
        p->swap_fg_large[cur_idx][rot] = 0u;
        dst_words = p->swap_fg_words[cur_idx][rot];
    }
    if (!dst_words) {
        return 0;
    }
    /* 1. Prepend opening 17-word EOP RELEASE_MEM + WAIT_REG_MEM64 barrier BEFORE Pass 1
     *    so 100% of graphics/tonemap/HUD draws & CB/L2 writes finish before opti_fg_motion
     *    reads game_swap_va[buf_idx] (sceAgcCbReleaseMem event=45 is asynchronous!). */
    if (bar_words == 17u) {
        pacer_encode_fence_barrier(dst_words, fence_va, 1u);
    }
    /* 2. Opening 100 MHz GPU timestamp packet right after opening barrier */
    if (want_ts) {
        opti_gpu_telem_encode_ts_packet(dst_words + bar_words, ts_start_va);
    }
    /* 3. Recorded swapchain FG PM4 body */
    memcpy(dst_words + head_words, words, (size_t)word_count * sizeof(uint32_t));
    /* 4. Closing 100 MHz GPU timestamp packet right after final scanout blit / real copy */
    if (want_ts) {
        opti_gpu_telem_encode_ts_packet(dst_words + head_words + word_count, ts_end_va);
    }
    total_words = head_words + word_count + ts_tl_words;

    if (is_lsfg) {
        /* LSFG graph internal barriers carry their own monotonic fixed-part fence
         * values; only the prepended opening barrier needs per-flip restamping. */
        if (bar_words == 17u) {
            p->swap_fg_barrier_offs[cur_idx][rot][0] = 0u;
            bcount = 1u;
        }
    } else if (fence_va != 0u) {
        /* Locate every 17-word ps5vk compute barrier (including offset 0 opening barrier!) and
         * redirect to our dedicated GPU fence VA so each flip stamps a fresh monotonic fence! */
        for (pos = 0u; pos + 17u <= total_words;) {
            if (pacer_is_ps5vk_barrier(dst_words + pos)) {
                uint32_t *bw = dst_words + pos;
                bw[3]  = (uint32_t)fence_va;
                bw[4]  = (uint32_t)(fence_va >> 32);
                bw[10] = (uint32_t)fence_va;
                bw[11] = (uint32_t)(fence_va >> 32);
                if (bcount < OPTI_FLIP_FG_MAX_BARRIERS) {
                    p->swap_fg_barrier_offs[cur_idx][rot][bcount++] = pos;
                }
                pos += 17u;
            } else {
                pos++;
            }
        }
    }
    p->swap_fg_adds[cur_idx][rot]          = adds;
    p->swap_fg_word_count[cur_idx][rot]    = total_words;
    p->swap_fg_barrier_count[cur_idx][rot] = bcount;
    p->swap_fg_prev_idx[cur_idx][rot]      = prev_idx;
    p->swap_fg_gen_buf0[cur_idx][rot]      = gen_buf0;
    p->swap_fg_gen_buf1[cur_idx][rot]      = gen_buf1;
    p->swap_fg_real_buf[cur_idx][rot]      = real_buf;
    p->swap_fg_lsfg_gen[cur_idx][rot]      =
        is_lsfg ? __atomic_load_n(&p->lsfg_building_gen, __ATOMIC_ACQUIRE) : 0u;
    p->swap_fg_valid[cur_idx][rot]         = 1u;
    {
        uint32_t need_rots = rot + 1u;
        if (need_rots < OPTI_FLIP_SWAP_FG_PARITIES) {
            need_rots = OPTI_FLIP_SWAP_FG_PARITIES;
        }
        if (need_rots > OPTI_FLIP_SWAP_FG_ROTATIONS) {
            need_rots = OPTI_FLIP_SWAP_FG_ROTATIONS;
        }
        if (need_rots > (uint32_t)p->swap_fg_rot_count) {
            p->swap_fg_rot_count = (uint8_t)need_rots;
        }
    }
    return 1;
}

int opti_flip_pacer_set_swap_fg_slot_real(OptiFlipPacer  *p,
                                          uint32_t        cur_idx,
                                          uint32_t        rotation,
                                          int32_t         prev_idx,
                                          int32_t         gen_buf0,
                                          int32_t         gen_buf1,
                                          int32_t         real_buf,
                                          const uint32_t *words,
                                          uint32_t        word_count) {
    const uint8_t adds = (gen_buf1 >= 0) ? 2u : 1u;
    return opti_flip_pacer_set_swap_fg_slot_real_ex(p, cur_idx, rotation, prev_idx,
                                                    gen_buf0, gen_buf1, real_buf,
                                                    words, word_count, adds, 0u);
}

void opti_flip_pacer_set_swap_fg_slot_ex(OptiFlipPacer  *p,
                                         uint32_t        cur_idx,
                                         uint32_t        parity,
                                         int32_t         prev_idx,
                                         int32_t         gen_buf0,
                                         int32_t         gen_buf1,
                                         const uint32_t *words,
                                         uint32_t        word_count) {
    (void)opti_flip_pacer_set_swap_fg_slot_real(p, cur_idx, parity & 1u, prev_idx,
                                                gen_buf0, gen_buf1, -1, words, word_count);
}

void opti_flip_pacer_set_swap_fg_slot(OptiFlipPacer  *p,
                                      uint32_t        cur_idx,
                                      int32_t         prev_idx,
                                      int32_t         gen_buf0,
                                      int32_t         gen_buf1,
                                      const uint32_t *words,
                                      uint32_t        word_count) {
    (void)opti_flip_pacer_set_swap_fg_slot_real(p, cur_idx, 0u, prev_idx, gen_buf0, gen_buf1, -1, words, word_count);
    (void)opti_flip_pacer_set_swap_fg_slot_real(p, cur_idx, 1u, prev_idx, gen_buf0, gen_buf1, -1, words, word_count);
}

void opti_flip_pacer_commit_swap_fg_update(OptiFlipPacer       *p,
                                           uint32_t             swap_gen,
                                           uint32_t             fg_mode,
                                           uint32_t             fg_mult,
                                           uint32_t             fg_cfg_hash,
                                           const OptiGfx10Desc *mv_desc,
                                           const OptiGfx10Desc *depth_desc,
                                           uint8_t              ready) {
    const uint8_t new_mult = (uint8_t)(fg_mult >= 3u ? 3u : 2u);
    if (!p) {
        return;
    }
    pacer_reg_lock(p);
    /* Never publish swap_fg blocks built against stale/unmapped scanout buffers after a concurrent
     * RegisterBuffers2 teardown or mid-reconfiguration! */
    if (ready &&
        (__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u ||
         (p->require_gen_ready && !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) ||
         swap_gen != __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE))) {
        __atomic_store_n(&p->lsfg_ready_gen, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
        pacer_hfw10_clear_pairs(p);
        pacer_reg_unlock(p);
        return;
    }
    pacer_sync_fg_mode(p, fg_mode, (uint32_t)new_mult);
    p->swap_fg_built_gen       = swap_gen;
    p->swap_fg_built_order_gen = p->swap_fg_building_order_gen;
    __atomic_store_n(&p->swap_fg_built_mode, fg_mode, __ATOMIC_RELEASE);
    p->swap_fg_mult       = new_mult;
    p->swap_fg_cfg_hash   = fg_cfg_hash;
    if (fg_mode != (uint32_t)OPTI_FG_MOTION) {
        opti_flip_pacer_reset_3d_seq(p);
    }
    if (mv_desc) {
        p->swap_fg_mv_desc = *mv_desc;
    } else {
        memset(&p->swap_fg_mv_desc, 0, sizeof(p->swap_fg_mv_desc));
    }
    if (depth_desc) {
        p->swap_fg_depth_desc = *depth_desc;
    } else {
        memset(&p->swap_fg_depth_desc, 0, sizeof(p->swap_fg_depth_desc));
    }
    {
        uint32_t min_w = 0u;
        if (ready) {
            uint32_t si;
            uint32_t sr;
            for (si = 0u; si < OPTI_FLIP_MAX_SWAP_BUFS; ++si) {
                for (sr = 0u; sr < OPTI_FLIP_SWAP_FG_ROTATIONS; ++sr) {
                    const uint32_t wc = p->swap_fg_word_count[si][sr];
                    if (p->swap_fg_valid[si][sr] && wc > 0u && (min_w == 0u || wc < min_w)) {
                        min_w = wc;
                    }
                }
            }
        }
        __atomic_store_n(&p->swap_fg_min_words, min_w, __ATOMIC_RELEASE);
    }
    if (fg_mode == (uint32_t)OPTI_FG_LSFG) {
        const uint64_t building_gen =
            __atomic_load_n(&p->lsfg_building_gen, __ATOMIC_ACQUIRE);
        if (ready && building_gen != 0u) {
            __atomic_store_n(&p->lsfg_ready_gen, building_gen, __ATOMIC_RELEASE);
            __atomic_store_n(&p->swap_fg_ready, 1u, __ATOMIC_SEQ_CST);
        } else {
            __atomic_store_n(&p->lsfg_ready_gen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
            pacer_hfw10_clear_pairs(p);
        }
    } else {
        __atomic_store_n(&p->lsfg_ready_gen, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->swap_fg_ready, ready ? 1u : 0u, __ATOMIC_SEQ_CST);
        if (!ready) {
            pacer_hfw10_clear_pairs(p);
        }
    }
    pacer_reg_unlock(p);
}

int opti_flip_pacer_wait_swap_fg_idle(OptiFlipPacer *p, uint32_t timeout_ms) {
    uint32_t waited_ms = 0u;
    if (!p) {
        return 1;
    }
    for (;;) {
        if (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) == 0 &&
            opti_flip_pacer_is_gpu_idle(p)) {
            return 1;
        }
        if (waited_ms >= timeout_ms) {
            return 0;
        }
        pacer_sleep_us(p, 1000u);
        waited_ms++;
    }
}

void opti_flip_pacer_clear_swap_fg_blocks(OptiFlipPacer *p) {
    uint32_t spins = 0u;
    uint32_t i;
    uint32_t rot;
    if (!p) {
        return;
    }
    if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&p->lsfg_ready_gen, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&p->hfw10.paired_seq, __ATOMIC_ACQUIRE) == 0u &&
        p->swap_fg_built_gen == 0u &&
        __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == 0u &&
        p->swap_fg_cfg_hash == 0u) {
        return;
    }
    __atomic_store_n(&p->lsfg_ready_gen, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->swap_fg_ready, 0u, __ATOMIC_SEQ_CST);
    pacer_hfw10_clear_pairs(p);
    __atomic_store_n(&p->swap_fg_min_words, 0u, __ATOMIC_RELEASE);
    while (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) > 0 && spins < 250u) {
        pacer_sleep_us(p, 200u);
        spins++;
    }
    (void)opti_flip_pacer_drain_gpu(p, 0u);
    if (__atomic_load_n(&p->swap_fg_readers, __ATOMIC_SEQ_CST) == 0) {
        __atomic_store_n(&p->swap_fg_out_parity, 0u, __ATOMIC_RELEASE);
        p->swap_fg_rot_count = (uint8_t)OPTI_FLIP_SWAP_FG_PARITIES;
        for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
            for (rot = 0u; rot < OPTI_FLIP_SWAP_FG_ROTATIONS; ++rot) {
                p->swap_fg_valid[i][rot]         = 0u;
                p->swap_fg_word_count[i][rot]    = 0u;
                p->swap_fg_barrier_count[i][rot] = 0u;
                p->swap_fg_adds[i][rot]          = 0u;
                p->swap_fg_large[i][rot]         = 0u;
                p->swap_fg_prev_idx[i][rot]      = -1;
                p->swap_fg_gen_buf0[i][rot]      = -1;
                p->swap_fg_gen_buf1[i][rot]      = -1;
                p->swap_fg_real_buf[i][rot]      = -1;
                p->swap_fg_lsfg_gen[i][rot]      = 0u;
            }
        }
    }
    p->swap_fg_built_gen       = 0u;
    p->swap_fg_built_order_gen = 0u;
    __atomic_store_n(&p->swap_fg_built_mode, 0u, __ATOMIC_RELEASE);
    p->swap_fg_cfg_hash   = 0u;
    memset(&p->swap_fg_mv_desc, 0, sizeof(p->swap_fg_mv_desc));
    memset(&p->swap_fg_depth_desc, 0, sizeof(p->swap_fg_depth_desc));
}

uint32_t opti_flip_pacer_adaptive_mult(OptiFlipPacer *p, int enabled, uint32_t manual) {
    /* Pipeline worker only. Never edit queued slots or the user's saved multiplier. */
    if (!p) return manual;
    const uint32_t gen = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
    const uint32_t hz = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
    const int verified = __atomic_load_n(&p->adaptive_verified_120, __ATOMIC_ACQUIRE) &&
                         __atomic_load_n(&p->refresh_measured, __ATOMIC_ACQUIRE);
    if (!enabled || gen != p->adaptive_gen || hz != 120u || !verified) {
        p->adaptive_reason = !enabled ? NULL : hz != 120u ? "needs 120 Hz" :
            !verified ? "120 Hz unverified" : "new swapchain";
        p->adaptive_gen = gen;
        p->adaptive_last = p->adaptive_since = p->adaptive_changed = 0u;
        p->adaptive_mult = enabled ? 2u : 0u;
        return enabled ? 2u : manual;
    }
    const uint64_t now = pacer_now_ns(p);
    const uint64_t sample = __atomic_load_n(&p->stat_fps_last_ns, __ATOMIC_ACQUIRE);
    const uint32_t fps = __atomic_load_n(&p->stat_real_mfps, __ATOMIC_ACQUIRE);
    const uint32_t cost = __atomic_load_n(&p->fg_gpu_ns_ema, __ATOMIC_ACQUIRE);
    if (p->adaptive_mult != 3u) p->adaptive_mult = 2u;
    if (!sample || now < sample || now - sample > UINT64_C(250000000) ||
        !__atomic_load_n(&p->stat_gen_mfps, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->cut_reset_pending, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) != OPTI_FG_FSR3) {
        p->adaptive_reason = "waiting for frames";
        p->adaptive_since = p->adaptive_last = 0u;
        return p->adaptive_mult;
    }
    /* A completed FPS window can arrive just before worker_done. Recheck
     * the idle guards on later ticks of this same fresh sample, without
     * advancing the evidence clock or counting duplicate observations. */
    if (sample == p->adaptive_last && !p->adaptive_since) return p->adaptive_mult;
    if (sample < p->adaptive_last || sample - p->adaptive_last > UINT64_C(500000000))
        p->adaptive_since = 0u;
    p->adaptive_last = sample;
    const int promote = p->adaptive_mult == 2u;
    const int change = promote ? (fps >= 29000u && fps <= 40500u && cost <= 5500000u)
                               : (fps >= 47000u || fps < 26000u || cost > 8200000u);
    if (!change || (p->adaptive_changed && sample - p->adaptive_changed < UINT64_C(5000000000))) {
        p->adaptive_reason = change ? "cooldown" : !promote ? "stable" :
            cost > 5500000u ? "GPU cost high" : "outside FPS range";
        p->adaptive_since = 0u;
        return p->adaptive_mult;
    }
    if (!p->adaptive_since) p->adaptive_since = sample;
    const uint64_t pub = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    const int ready = sample - p->adaptive_since >=
        (promote ? UINT64_C(3000000000) : UINT64_C(1500000000));
    p->adaptive_reason = ready ? "queue busy" : "sampling";
    if (ready && pub == __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE) &&
        pub == __atomic_load_n(&p->gpu_done_seq, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->swap_fg_readers, __ATOMIC_ACQUIRE) &&
        opti_flip_pacer_is_gpu_idle(p)) {
        p->adaptive_mult = promote ? 3u : 2u;
        p->adaptive_reason = "switched";
        p->adaptive_changed = sample;
        p->adaptive_since = 0u;
    }
    return p->adaptive_mult;
}

int opti_flip_pacer_is_gpu_idle(const OptiFlipPacer *p) {
    uint32_t target;
    uint32_t vo_target;
    if (!p) {
        return 1;
    }
    if (__atomic_load_n(&p->vo_submit_pending, __ATOMIC_SEQ_CST) > 0) {
        return 0;
    }
    target = __atomic_load_n(&p->last_fg_gpu_label, __ATOMIC_SEQ_CST);
    if (target != 0u && p->cfg.gpu_label_va != 0u &&
        (int32_t)(pacer_read_gpu_label(p) - target) < 0) {
        return 0;
    }
    vo_target = __atomic_load_n(&p->last_vo_fg_gpu_label, __ATOMIC_SEQ_CST);
    if (vo_target != 0u) {
        const uint64_t vo_va = pacer_vo_fg_label_va(p);
        if (vo_va != 0u && (int32_t)(pacer_read_gpu_label_at(p, vo_va) - vo_target) < 0) {
            return 0;
        }
    }
    return 1;
}

int opti_flip_pacer_drain_gpu(OptiFlipPacer *p, uint32_t timeout_ms) {
    uint32_t waited_ms = 0u;
    uint32_t limit_ms;

    if (!p) {
        return 1;
    }
    if (opti_flip_pacer_is_gpu_idle(p)) {
        return 1;
    }
#ifdef __PROSPERO__
    limit_ms = (timeout_ms > 0u) ? timeout_ms : 400u;
#else
    limit_ms = (timeout_ms > 0u) ? timeout_ms : 10u;
#endif
    for (;;) {
        if (opti_flip_pacer_is_gpu_idle(p)) {
            return 1;
        }
        if (waited_ms >= limit_ms) {
            break;
        }
        pacer_sleep_us(p, 2000u);
        waited_ms += 2u;
    }
    return 0;
}

/* =========================================================================
 * Hook Handlers (Render Thread — Guaranteed Zero Lost Flips & Zero Strobe)
 * ========================================================================= */
static int pacer_pick_gen_buf(OptiFlipPacer *p) {
    const uint32_t nb = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
    if (nb == 0u) {
        return -1;
    }
    if (p->require_gen_ready) {
        /* Real PS5 scanout: atomically consume fresh gen buffer once (prevents menu/cut strobe!) */
        const int32_t rb = __atomic_exchange_n(&p->gen_ready_buf, -1, __ATOMIC_ACQ_REL);
        if (rb >= 0 && __atomic_load_n(&p->gen_ready_seq, __ATOMIC_ACQUIRE) > 0u) {
            return rb;
        }
        return -1;
    }
    {
        const int32_t rb = __atomic_load_n(&p->gen_ready_buf, __ATOMIC_ACQUIRE);
        if (rb >= 0) {
            return rb;
        }
    }
    {
        const uint32_t rr = __atomic_fetch_add(&p->gen_buf_rr, 1u, __ATOMIC_RELAXED);
        return p->gen_bufs[rr % nb];
    }
}

static void pacer_hook_backpressure_and_antilag(OptiFlipPacer *p, int32_t handle, uint64_t prev_seq) {
    const uint64_t now      = pacer_now_ns(p);
    const uint32_t gpu_lbl  = pacer_read_gpu_label(p);
    const uint32_t raw_mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
    const uint32_t eff_mult =
        (__atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE) < 100u) ? 2u : (raw_mult >= 3u ? 3u : 2u);
    const uint64_t eff_per  = opti_flip_pacer_base_period_ns(p, eff_mult);
    const uint64_t due_flip = (p->last_flip_ns > 0u && eff_per > 0u)
                                  ? (p->last_flip_ns + eff_per)
                                  : 0u;
    uint64_t       bp_start;

    opti_antilag_on_flip_entry(&p->antilag, now, prev_seq, gpu_lbl, due_flip);

    /* Never let Anti-Lag throttle a game down toward 30 FPS while 0 FG frames are being generated! */
    if (__atomic_load_n(&p->antilag_enabled, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&p->fg_presenting_active, __ATOMIC_ACQUIRE)) {
        const uint64_t sleep_ns = opti_antilag_compute_sleep_ns(
            &p->antilag, now, prev_seq, gpu_lbl, p->last_flip_ns, eff_per, 1);
        if (sleep_ns >= UINT64_C(200000)) {
            pacer_sleep_us(p, (uint32_t)(sleep_ns / 1000u));
        }
    }

    /* Base cadence floor: ALWAYS enforce due_flip when flip rate is unlocked (even after
     * Anti-Lag sleep!) using precision spin-tail so game frames stay locked to base cadence. */
    if (__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) && due_flip > 0u) {
        const uint64_t cur = pacer_now_ns(p);
        if (cur < due_flip) {
            uint64_t target = due_flip;
            if (target - cur > UINT64_C(35000000)) {
                target = cur + UINT64_C(35000000);
            }
            if (target - cur >= UINT64_C(200000)) {
                pacer_sleep_until_ns(p, target, 0, 0u);
            }
        }
    }

    /* Display queue back-pressure (keep VideoOut pending <= 2) */
    bp_start = pacer_now_ns(p);
    while (pacer_vo_pending(p, handle) > 2) {
        const uint64_t t = pacer_now_ns(p);
        __atomic_fetch_add(&p->stat_bp_waits, 1u, __ATOMIC_RELAXED);
        if (t > bp_start && (t - bp_start) >= OPTI_PACER_BP_TIMEOUT) {
            break;
        }
        pacer_sleep_us(p, 250u);
    }

    /* Drift-free phase lock: snap last_flip_ns to due_flip when within 4 ms, else reset to now */
    {
        const uint64_t t_end = pacer_now_ns(p);
        if (__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) &&
            due_flip > 0u &&
            t_end + UINT64_C(100000) >= due_flip &&
            t_end <= due_flip + UINT64_C(4000000)) {
            p->last_flip_ns = due_flip;
        } else {
            p->last_flip_ns = t_end;
        }
    }
}

static void pacer_record_flip_order(OptiFlipPacer *p, int32_t buf_idx, int32_t prev_idx) {
    int32_t cur_slot;
    int32_t prev_slot;
    int32_t prev_obs;
    int32_t def_prev;
    if (!p || prev_idx < 0 || prev_idx == buf_idx ||
        !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) {
        return;
    }
    cur_slot  = buf_idx - p->swap_start_index;
    prev_slot = prev_idx - p->swap_start_index;
    if (cur_slot < 0 || cur_slot >= (int32_t)p->swap_buf_count ||
        cur_slot >= (int32_t)OPTI_FLIP_MAX_SWAP_BUFS ||
        prev_slot < 0 || prev_slot >= (int32_t)p->swap_buf_count ||
        prev_slot == cur_slot) {
        return;
    }
    def_prev = (cur_slot + (int32_t)p->swap_buf_count - 1) % (int32_t)p->swap_buf_count;
    prev_obs = __atomic_load_n(&p->observed_prev_slot[cur_slot], __ATOMIC_ACQUIRE);
    if (prev_obs != prev_slot) {
        __atomic_store_n(&p->observed_prev_slot[cur_slot], prev_slot, __ATOMIC_RELEASE);
        /* Avoid needless FG rebuilds on normal cyclic order (0->1->2) and cap non-cyclic thrash */
        if ((prev_obs >= 0 || prev_slot != def_prev) &&
            __atomic_load_n(&p->swap_order_rebuilds, __ATOMIC_RELAXED) < 8u) {
            (void)__atomic_add_fetch(&p->swap_order_rebuilds, 1u, __ATOMIC_RELAXED);
            (void)__atomic_add_fetch(&p->swap_order_gen, 1u, __ATOMIC_ACQ_REL);
        }
    }
}

static void pacer_note_fg_reject_rt(OptiFlipPacer *p,
                                    uint32_t       epoch,
                                    uint32_t       code,
                                    uint32_t       n_words,
                                    uint32_t       room_words,
                                    int32_t        cur_slot,
                                    int32_t        prev_idx) {
    uint32_t seq;
    if (!p || code == 0u) {
        return;
    }
    /* Render-thread-only writer: publish every reject as one consistent latest
     * event without retrying/spinning behind config updates. */
    seq = __atomic_load_n(&p->diag_fg_reject_seq, __ATOMIC_RELAXED);
    seq = (seq & ~1u) + 1u;
    __atomic_store_n(&p->diag_fg_reject_seq, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&p->diag_fg_reject_epoch, epoch, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_n, n_words, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_room, room_words, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_cur, cur_slot, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_prev, prev_idx, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_code, code, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_reject_seq, seq + 1u, __ATOMIC_RELEASE);
}

static void pacer_note_fg_standby_rt(OptiFlipPacer *p,
                                     uint32_t       epoch,
                                     uint32_t       code,
                                     uint32_t       n_words,
                                     uint32_t       room_words,
                                     int32_t        cur_slot,
                                     int32_t        prev_idx,
                                     uint32_t       rt_st,
                                     uint32_t       probes) {
    uint32_t seq;
    if (!p || code == 0u) {
        return;
    }
    /* Separate render-thread snapshot of the exact event that entered standby;
     * later rejects in the same epoch must not repaint this log. */
    seq = __atomic_load_n(&p->diag_fg_standby_seq, __ATOMIC_RELAXED);
    seq = (seq & ~1u) + 1u;
    __atomic_store_n(&p->diag_fg_standby_seq, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&p->diag_fg_standby_epoch, epoch, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_n, n_words, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_room, room_words, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_cur, cur_slot, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_prev, prev_idx, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_rt_st, rt_st, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_probes, probes, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_code, code, __ATOMIC_RELAXED);
    __atomic_store_n(&p->diag_fg_standby_seq, seq + 1u, __ATOMIC_RELEASE);
}

static int pacer_gy25_inject_segmented(OptiFlipPacer *p, void *dcb, const uint32_t *src,
                                       uint32_t n, const uint32_t *bar_offs, uint32_t bar_count) {
    uint32_t  segs = 0u;
    const int rc   = opti_gy25_segmented_copy(dcb, p->ops.agc_cb_nop, src, n, bar_offs, bar_count,
                                              &p->swap_fg_fence_counter, p->ops.flush_cache, &segs);
    if (rc == 0) {
        p->gy25_seg_words = n;
        __atomic_store_n(&p->gy25_seg_count, segs, __ATOMIC_RELEASE);
    }
    return rc;
}

static int pacer_gy25_segmented_ok(const OptiFlipPacer *p, uint32_t mode) {
    return p && p->cfg.gy12_active && mode == (uint32_t)OPTI_FG_LSFG &&
           !__atomic_load_n(&p->gy25_seg_failed, __ATOMIC_ACQUIRE);
}

static int pacer_try_inject_swap_fg_inline(OptiFlipPacer *p,
                                           void          *dcb,
                                           int32_t        handle,
                                           int32_t        buf_idx,
                                           uint64_t       in_flight,
                                           uint64_t       cur_done,
                                           uint64_t       next_seq,
                                           uint64_t       lsfg_gen,
                                           int32_t       *gen_buf0_out,
                                           int32_t       *gen_buf1_out,
                                           int32_t       *real_buf_out,
                                           uint32_t      *gen_count_out,
                                           int           *hold_reader_out) {
    const int32_t  prev_idx      = __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE);
    const uint32_t generation = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
    const int      is_lsfg =
        (__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_FG_LSFG);
    const int32_t  cur_slot      = buf_idx - p->swap_start_index;
    const uint8_t  cut           = __atomic_exchange_n(&p->cut_reset_pending, 0u, __ATOMIC_ACQ_REL);
    const uint32_t nb_owned      = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
    const uint64_t max_in_flight = (nb_owned >= OPTI_FLIP_SCANOUT_COUNT && p->swap_fg_rot_count >= 3u)
                                       ? 2u
                                       : 1u;
    OptiAgcCbHead *cb            = (OptiAgcCbHead *)dcb;
    const int      can_inline    = (p->ops.agc_cb_nop != NULL && cb != NULL &&
                                    !__atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE))
                                       ? 1
                                       : 0;
    int32_t        cand_b0       = -1;
    int32_t        cand_b1       = -1;
    int32_t        cand_rb       = -1;
    int            need_wait     = 0;
    int            injected      = 0;
    uint64_t       vo_flips_s;
    int64_t        pend_s;
    int32_t        cur_disp_s;

    *gen_buf0_out  = -1;
    *gen_buf1_out  = -1;
    *real_buf_out  = -1;
    *gen_count_out = 0u;
    if (hold_reader_out) {
        *hold_reader_out = 0;
    }

    pacer_record_flip_order(p, buf_idx, prev_idx);

    /* LSFG blocks are single-use per real flip: only the generation claimed at
     * hook entry may be injected, never a newer block built mid-hook. */
    if (is_lsfg && lsfg_gen == 0u) {
        return 0;
    }

    /* Gate on in_flight <= max_in_flight AND strict VideoOut per-buffer idle guard so GPU NEVER
     * overwrites any owned scanout buffer (gen OR real_copy!) still scanning out on HDMI.
     * On AGC titles, fail closed to safe real-only frame instead of submitting concurrently
     * from Present Worker via sceAgcDriverSubmitDcb! */
    if (cut || in_flight > max_in_flight || prev_idx < 0 || prev_idx == buf_idx ||
        cur_slot < 0 || cur_slot >= (int32_t)p->swap_buf_count || !can_inline) {
        if (!cut && prev_idx >= 0 && prev_idx != buf_idx &&
            __atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE)) {
            const uint32_t rcode =
                (cur_slot < 0 || cur_slot >= (int32_t)p->swap_buf_count) ? 6u
                : (in_flight > max_in_flight)                             ? 7u
                                                                          : 8u;
            pacer_note_fg_reject_rt(p, pacer_fg_epoch(p), rcode, 0u, 0u, cur_slot, prev_idx);
        }
        return 0;
    }

    /* Hoist sceVideoOutGetFlipStatus kernel syscalls strictly OUTSIDE swap_fg_readers! */
    vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
    pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
    cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;

    /* Phase 1: check fast-path VideoOut idle (scanning all rot_n disjoint rotations so an
     * x2<->x3 switch or recovery immediately picks a 100% off-screen rotation with zero stall!).
     * If all rotations are busy, pick the oldest rotation (smallest max in_use_seq / last_flip)
     * that will leave HDMI first as our wait candidate! */
    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    {
        const uint32_t rot_n     = pacer_rot_count(p);
        const uint32_t base_rot  = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
        uint32_t       rk;
        int            found_idle = 0;
        int            have_cand  = 0;
        uint64_t       best_use   = UINT64_MAX;
        int64_t        best_last  = INT64_MAX;
        if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST)) {
            for (rk = 0u; rk < rot_n; ++rk) {
                const uint32_t r  = (base_rot + rk) % rot_n;
                if (p->swap_fg_valid[cur_slot][r] &&
                    pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, r, lsfg_gen) &&
                    p->swap_fg_prev_idx[cur_slot][r] == prev_idx &&
                    p->swap_fg_word_count[cur_slot][r] > 0u) {
                    const int32_t b0 = p->swap_fg_gen_buf0[cur_slot][r];
                    const int32_t b1 = p->swap_fg_gen_buf1[cur_slot][r];
                    const int32_t rb = p->swap_fg_real_buf[cur_slot][r];
                    if (pacer_target_bufs_idle_snap(p, cur_done, vo_flips_s, pend_s, cur_disp_s, b0, b1, rb)) {
                        if (rk > 0u) {
                            __atomic_store_n(&p->swap_fg_out_parity, r, __ATOMIC_RELEASE);
                        }
                        found_idle = 1;
                        break;
                    }
                    {
                        uint64_t r_use  = 0u;
                        int64_t  r_last = -1;
                        pacer_rot_age_key(p, b0, b1, rb, &r_use, &r_last);
                        if (!have_cand || r_use < best_use || (r_use == best_use && r_last < best_last)) {
                            have_cand = 1;
                            best_use  = r_use;
                            best_last = r_last;
                            cand_b0   = b0;
                            cand_b1   = b1;
                            cand_rb   = rb;
                        }
                    }
                }
            }
            if (!found_idle && have_cand && (cand_b0 >= 0 || cand_b1 >= 0 || cand_rb >= 0)) {
                need_wait = 1;
            }
        }
    }
    __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);

    if (need_wait) {
        /* Release readers before any vblank wait so worker rebuild never stalls! */
        if (!pacer_wait_target_bufs_idle(p, handle, cand_b0, cand_b1, cand_rb)) {
            return 0; /* Target scanout buffer still live on HDMI: skip FG safely for 1 frame */
        }
        vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
        pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
        cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;
    }

    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    {
        const uint32_t rot_n    = pacer_rot_count(p);
        const uint32_t base_rot = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
        const uint64_t done2    = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
        int32_t        chosen   = -1;
        if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST) &&
            !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) == generation) {
            uint32_t rk;
            for (rk = 0u; rk < rot_n; ++rk) {
                const uint32_t r = (base_rot + rk) % rot_n;
                if (p->swap_fg_valid[cur_slot][r] &&
                    pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, r, lsfg_gen) &&
                    p->swap_fg_prev_idx[cur_slot][r] == prev_idx &&
                    p->swap_fg_word_count[cur_slot][r] > 0u &&
                    pacer_target_bufs_idle_snap(p, done2, vo_flips_s, pend_s, cur_disp_s,
                                                p->swap_fg_gen_buf0[cur_slot][r],
                                                p->swap_fg_gen_buf1[cur_slot][r],
                                                p->swap_fg_real_buf[cur_slot][r])) {
                    chosen = (int32_t)r;
                    break;
                }
            }
        }
        if (chosen >= 0) {
            const uint32_t rot = (uint32_t)chosen;
            const uint32_t n   = p->swap_fg_word_count[cur_slot][rot];
            uint32_t       room_words = 0u;
            uint32_t       fail_code  = 0u;
            if (cb->bottom != NULL && cb->up != NULL && cb->down != NULL &&
                cb->bottom <= cb->up && cb->up <= cb->down) {
                const size_t room = (size_t)(cb->down - cb->up);
                room_words = (room > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)room;
                if (room >= (size_t)n + 64u) {
                    uint32_t *dst = p->ops.agc_cb_nop(dcb, n);
                    if (dst != NULL && cb->up >= dst) {
                        const size_t delta = (size_t)(cb->up - dst);
                        if (delta == (size_t)n || delta == (size_t)n + 1u) {
                            uint32_t b;
                            const uint32_t *src_words = pacer_swap_fg_words_ptr(p, cur_slot, rot);
                            if (!src_words) {
                                fail_code = 3u;
                            } else {
                            memcpy(dst, src_words, (size_t)n * sizeof(uint32_t));
                            if (delta == (size_t)n + 1u) {
                                dst[n] = OPTI_PM4_NOP1;
                            }
                            /* Stamp strictly monotonic fence values on every internal compute barrier! */
                            for (b = 0u; b < p->swap_fg_barrier_count[cur_slot][rot]; ++b) {
                                const uint32_t off = p->swap_fg_barrier_offs[cur_slot][rot][b];
                                if (off + 17u <= n) {
                                    const uint32_t fv =
                                        __atomic_add_fetch(&p->swap_fg_fence_counter, 1u, __ATOMIC_ACQ_REL);
                                    dst[off + 5u]  = fv;
                                    dst[off + 12u] = fv;
                                }
                            }
                            if (p->ops.flush_cache) {
                                p->ops.flush_cache(dst, delta * sizeof(uint32_t));
                            }
                            {
                                const uint32_t adds = pacer_swap_fg_adds(p, cur_slot, rot);
                                *gen_buf0_out  = (adds > 0u) ? p->swap_fg_gen_buf0[cur_slot][rot] : -1;
                                *gen_buf1_out  = (adds >= 2u) ? p->swap_fg_gen_buf1[cur_slot][rot] : -1;
                                *real_buf_out  = p->swap_fg_real_buf[cur_slot][rot];
                                *gen_count_out = adds;
                            }
                            pacer_stamp_in_use_seq(p, next_seq, *gen_buf0_out, *gen_buf1_out, *real_buf_out);
                            __atomic_store_n(&p->swap_fg_out_parity, (rot + 1u) % rot_n, __ATOMIC_RELEASE);
                            __atomic_fetch_add(&p->stat_flip_fg_injected, 1u, __ATOMIC_RELAXED);
                            injected = 1;
                            }
                        } else {
                            /* Unexpected AGC header delta -> leave AGC's NOPs intact & fail closed */
                            __atomic_store_n(&p->dcb_layout_bad, 1u, __ATOMIC_RELEASE);
                            fail_code = 2u;
                        }
                    } else {
                        fail_code = 3u;
                    }
                } else if (pacer_gy25_segmented_ok(p, is_lsfg ? (uint32_t)OPTI_FG_LSFG : 0u)) {
                    const uint32_t *src_words = pacer_swap_fg_words_ptr(p, cur_slot, rot);
                    const int       seg_rc    = src_words
                        ? pacer_gy25_inject_segmented(p, dcb, src_words, n,
                                                      p->swap_fg_barrier_offs[cur_slot][rot],
                                                      p->swap_fg_barrier_count[cur_slot][rot])
                        : 5;
                    if (seg_rc == 0) {
                        const uint32_t adds = pacer_swap_fg_adds(p, cur_slot, rot);
                        *gen_buf0_out  = (adds > 0u) ? p->swap_fg_gen_buf0[cur_slot][rot] : -1;
                        *gen_buf1_out  = (adds >= 2u) ? p->swap_fg_gen_buf1[cur_slot][rot] : -1;
                        *real_buf_out  = p->swap_fg_real_buf[cur_slot][rot];
                        *gen_count_out = adds;
                        pacer_stamp_in_use_seq(p, next_seq, *gen_buf0_out, *gen_buf1_out, *real_buf_out);
                        __atomic_store_n(&p->swap_fg_out_parity, (rot + 1u) % rot_n, __ATOMIC_RELEASE);
                        __atomic_fetch_add(&p->stat_flip_fg_injected, 1u, __ATOMIC_RELAXED);
                        injected = 1;
                    } else {
                        __atomic_store_n(&p->gy25_seg_failed, (uint32_t)seg_rc, __ATOMIC_RELEASE);
                        fail_code = 1u;
                    }
                } else {
                    fail_code = 1u; /* Small present DCB headroom < n + 64 */
                }
            } else {
                fail_code = 4u; /* Invalid/non-standard AGC CB header pointers */
            }
            if (!injected) {
                pacer_note_fg_reject_rt(p, pacer_fg_epoch(p), fail_code, n, room_words, cur_slot, prev_idx);
            }
        } else if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE)) {
            pacer_note_fg_reject_rt(p, pacer_fg_epoch(p), 5u, 0u, 0u, cur_slot, prev_idx);
        }
    }
    if (injected == 1 && hold_reader_out) {
        /* Keep swap_fg_readers held across closing agc_release_mem + last_fg_gpu_label store
         * so GPU worker cannot vkResetCommandBuffer live descriptors before label is published! */
        *hold_reader_out = 1;
    } else {
        __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    }
    return injected;
}

/*
 * Stages swapchain FG compute + closing 8-word RELEASE_MEM(gpu_label_va, lbl) into a
 * retired 64 KiB-aligned WB_ONION top-level IB1 slot for same-thread SubmitDcb / SubmitMultiDcbs
 * append on small-present-DCB AGC titles (e.g. Cyberpunk 2077 room=120 dwords).
 * Slots are 64 KiB legacy or 192 KiB for LSFG/Crimson/PBZ Base/Pro and never resized live.
 * Returns 3 when staged for render-thread append, or 0 to emit a safe real-only frame.
 */
static int pacer_try_stage_swap_fg_append(OptiFlipPacer *p,
                                          uint32_t      *flush_pkt,
                                          int32_t        handle,
                                          int32_t        buf_idx,
                                          uint32_t       room_words,
                                          uint64_t       in_flight,
                                          uint64_t       cur_done,
                                          uint64_t       next_seq,
                                          uint32_t       lbl,
                                          uint64_t       lsfg_gen,
                                          int32_t       *gen_buf0_out,
                                          int32_t       *gen_buf1_out,
                                          int32_t       *real_buf_out,
                                          uint32_t      *gen_count_out) {
    const uint32_t generation    = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
    const int      is_lsfg =
        (__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_FG_LSFG);
    const int32_t  prev_idx      = __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE);
    const int32_t  cur_slot      = buf_idx - p->swap_start_index;
    const uint8_t  cut           = __atomic_exchange_n(&p->cut_reset_pending, 0u, __ATOMIC_ACQ_REL);
    const uint32_t nb_owned      = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
    const uint64_t max_in_flight = (nb_owned >= OPTI_FLIP_SCANOUT_COUNT && p->swap_fg_rot_count >= 3u)
                                       ? 2u
                                       : 1u;
    int32_t        slot_i        = -1;
    int32_t        cand_b0       = -1;
    int32_t        cand_b1       = -1;
    int32_t        cand_rb       = -1;
    int            need_wait     = 0;
    int            staged        = 0;
    uint64_t       vo_flips_s;
    int64_t        pend_s;
    int32_t        cur_disp_s;

    *gen_buf0_out  = -1;
    *gen_buf1_out  = -1;
    *real_buf_out  = -1;
    *gen_count_out = 0u;

    pacer_record_flip_order(p, buf_idx, prev_idx);

    if (is_lsfg && lsfg_gen == 0u) {
        return 0;
    }
    if (cut || in_flight > max_in_flight || prev_idx < 0 || prev_idx == buf_idx ||
        cur_slot < 0 || cur_slot >= (int32_t)p->swap_buf_count ||
        flush_pkt == NULL || p->cfg.gpu_label_va == 0u ||
        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) != 0u ||
        !__atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE)) {
        return 0;
    }

    /* Require a GPU-retired WB_ONION staging slot so CP never reads overwritten PM4 */
    {
        const uint32_t gpu_lbl = pacer_read_gpu_label(p);
        uint32_t       si;
        for (si = 0u; si < OPTI_FLIP_VO_SUBMIT_SLOTS; ++si) {
            const uint32_t idx = (p->vo_submit_rr + si) % OPTI_FLIP_VO_SUBMIT_SLOTS;
            const uint32_t sl  = __atomic_load_n(&p->vo_submit_slot_lbl[idx], __ATOMIC_ACQUIRE);
            if (p->vo_submit_va[idx] != NULL &&
                (sl == 0u || (int32_t)(gpu_lbl - sl) >= 0)) {
                slot_i = (int32_t)idx;
                break;
            }
        }
    }
    if (slot_i < 0) {
        return 0;
    }

    vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
    pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
    cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;

    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    {
        const uint32_t rot_n      = pacer_rot_count(p);
        const uint32_t base_rot   = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
        uint32_t       rk;
        int            found_idle = 0;
        int            have_cand  = 0;
        uint64_t       best_use   = UINT64_MAX;
        int64_t        best_last  = INT64_MAX;
        if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST)) {
            for (rk = 0u; rk < rot_n; ++rk) {
                const uint32_t r = (base_rot + rk) % rot_n;
                if (p->swap_fg_valid[cur_slot][r] &&
                    pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, r, lsfg_gen) &&
                    p->swap_fg_prev_idx[cur_slot][r] == prev_idx &&
                    p->swap_fg_word_count[cur_slot][r] > 0u) {
                    const int32_t b0 = p->swap_fg_gen_buf0[cur_slot][r];
                    const int32_t b1 = p->swap_fg_gen_buf1[cur_slot][r];
                    const int32_t rb = p->swap_fg_real_buf[cur_slot][r];
                    if (pacer_target_bufs_idle_snap(p, cur_done, vo_flips_s, pend_s, cur_disp_s, b0, b1, rb)) {
                        if (rk > 0u) {
                            __atomic_store_n(&p->swap_fg_out_parity, r, __ATOMIC_RELEASE);
                        }
                        found_idle = 1;
                        break;
                    }
                    {
                        uint64_t r_use  = 0u;
                        int64_t  r_last = -1;
                        pacer_rot_age_key(p, b0, b1, rb, &r_use, &r_last);
                        if (!have_cand || r_use < best_use || (r_use == best_use && r_last < best_last)) {
                            have_cand = 1;
                            best_use  = r_use;
                            best_last = r_last;
                            cand_b0   = b0;
                            cand_b1   = b1;
                            cand_rb   = rb;
                        }
                    }
                }
            }
            if (!found_idle && have_cand && (cand_b0 >= 0 || cand_b1 >= 0 || cand_rb >= 0)) {
                need_wait = 1;
            }
        }
    }
    __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);

    if (need_wait) {
        if (!pacer_wait_target_bufs_idle(p, handle, cand_b0, cand_b1, cand_rb)) {
            return 0;
        }
        vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
        pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
        cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;
    }

    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    {
        const uint32_t rot_n    = pacer_rot_count(p);
        const uint32_t base_rot = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
        const uint64_t done2    = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
        const uint32_t gpu_lbl2 = pacer_read_gpu_label(p);
        const uint32_t slot_lbl = __atomic_load_n(&p->vo_submit_slot_lbl[slot_i], __ATOMIC_ACQUIRE);
        int32_t        chosen   = -1;
        if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST) &&
            __atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) == generation &&
            cur_slot < (int32_t)p->swap_buf_count &&
            p->vo_submit_va[slot_i] != NULL &&
            (slot_lbl == 0u || (int32_t)(gpu_lbl2 - slot_lbl) >= 0)) {
            uint32_t rk;
            for (rk = 0u; rk < rot_n; ++rk) {
                const uint32_t r = (base_rot + rk) % rot_n;
                if (p->swap_fg_valid[cur_slot][r] &&
                    pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, r, lsfg_gen) &&
                    p->swap_fg_prev_idx[cur_slot][r] == prev_idx &&
                    p->swap_fg_word_count[cur_slot][r] > 0u &&
                    pacer_target_bufs_idle_snap(p, done2, vo_flips_s, pend_s, cur_disp_s,
                                                p->swap_fg_gen_buf0[cur_slot][r],
                                                p->swap_fg_gen_buf1[cur_slot][r],
                                                p->swap_fg_real_buf[cur_slot][r])) {
                    chosen = (int32_t)r;
                    break;
                }
            }
        }
        if (chosen >= 0) {
            const uint32_t rot = (uint32_t)chosen;
            const uint32_t n   = p->swap_fg_word_count[cur_slot][rot];
            const uint64_t stage_cap = (p->vo_submit_bytes > 0u)
                                           ? (uint64_t)p->vo_submit_bytes
                                           : (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES;
            if (n > 0u && (size_t)(n + 17u) * sizeof(uint32_t) <= (size_t)stage_cap) {
                uint32_t *const dst      = (uint32_t *)p->vo_submit_va[slot_i];
                const uint64_t  label_va = p->cfg.gpu_label_va;
                uint32_t        b;
                const uint32_t *src_words = pacer_swap_fg_words_ptr(p, cur_slot, rot);
                if (!src_words) {
                    __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
                    return 0;
                }

                memcpy(dst, src_words, (size_t)n * sizeof(uint32_t));
                for (b = 0u; b < p->swap_fg_barrier_count[cur_slot][rot]; ++b) {
                    const uint32_t off = p->swap_fg_barrier_offs[cur_slot][rot][b];
                    if (off + 17u <= n) {
                        const uint32_t fv =
                            __atomic_add_fetch(&p->swap_fg_fence_counter, 1u, __ATOMIC_ACQ_REL);
                        dst[off + 5u]  = fv;
                        dst[off + 12u] = fv;
                    }
                }
                /* Closing 17-word EOP + GL2/GL1/GLV/GLM RELEASE_MEM(gpu_label_va = lbl) +
                 * PFP WAIT_REG_MEM64(>= lbl): wakes Present Worker and holds next-frame DCBs
                 * until swapchain FG finishes reading game_swap[prev/cur] (critical on cnt=2!). */
                pacer_encode_fence_barrier(dst + n, label_va, lbl);

                if (p->ops.flush_cache) {
                    p->ops.flush_cache(dst, (size_t)(n + 17u) * sizeof(uint32_t));
                }

                const uint32_t prior = __atomic_load_n(&p->last_fg_gpu_label, __ATOMIC_SEQ_CST);
                __atomic_store_n(&p->rt_label_pair[slot_i], ((uint64_t)prior << 32) | lbl, __ATOMIC_RELEASE);
                __atomic_store_n(&p->vo_submit_slot_lbl[slot_i], lbl, __ATOMIC_RELEASE);
                p->vo_submit_rr               = ((uint32_t)slot_i + 1u) % OPTI_FLIP_VO_SUBMIT_SLOTS;
                __atomic_store_n(&p->last_fg_gpu_label, lbl, __ATOMIC_SEQ_CST);
                __atomic_store_n(&p->rt_append_ib_va, (uint64_t)(uintptr_t)dst, __ATOMIC_RELEASE);
                __atomic_store_n(&p->rt_append_ib_words, n + 17u, __ATOMIC_RELEASE);
                __atomic_store_n(&p->rt_append_match_va, (uint64_t)(uintptr_t)flush_pkt, __ATOMIC_RELEASE);
                __atomic_store_n(&p->rt_append_active, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&p->diag_fg_fallback_used, 1u, __ATOMIC_RELEASE);
                pacer_note_fg_reject_rt(p, pacer_fg_epoch(p), 1u, n, room_words, cur_slot, prev_idx);

                {
                    const uint32_t adds = pacer_swap_fg_adds(p, cur_slot, rot);
                    *gen_buf0_out  = (adds > 0u) ? p->swap_fg_gen_buf0[cur_slot][rot] : -1;
                    *gen_buf1_out  = (adds >= 2u) ? p->swap_fg_gen_buf1[cur_slot][rot] : -1;
                    *real_buf_out  = p->swap_fg_real_buf[cur_slot][rot];
                    *gen_count_out = adds;
                }
                pacer_stamp_in_use_seq(p, next_seq, *gen_buf0_out, *gen_buf1_out, *real_buf_out);
                __atomic_store_n(&p->swap_fg_out_parity, (rot + 1u) % rot_n, __ATOMIC_RELEASE);
                __atomic_fetch_add(&p->stat_flip_fg_injected, 1u, __ATOMIC_RELAXED);
                staged = 3;
            }
        }
    }
    __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
    return staged;
}

/* Lock-free Pause/Options/Map menu detector (render thread only):
 * If a live 3D upscaler adapter was ticking (scene_3d_seq > 0) and has not advanced
 * for >= 2 consecutive flips, the game is in a 2D Pause/Options/Map menu with frozen
 * MVs -> bypass FG so native crisp UI frames present cleanly and auto-resume on 3D! */
static int pacer_check_menu_bypass_rt(OptiFlipPacer *p) {
    const uint32_t fg_mode = __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE);
    const uint64_t cur_3d  = __atomic_load_n(&p->scene_3d_seq, __ATOMIC_ACQUIRE);
    uint64_t       last_3d;
    uint32_t       stale;
    /* Standalone swapchain Optical-Flow FG (OPTI_FG_FSR3) computes fresh flow on
     * (prev_swap, cur_swap) every flip and has built-in scene-cut & HUD protection:
     * NEVER kill it when 3D upscaler scene_3d_seq stalls (partial probe hits or Upscaler=OFF)!
     * Only 3D-MV-dependent OPTI_FG_MOTION needs stale-MV menu bypass. */
    if (fg_mode != (uint32_t)OPTI_FG_MOTION) {
        __atomic_store_n(&p->stale_3d_flips, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    if (cur_3d == 0u) {
        __atomic_store_n(&p->stale_3d_flips, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    last_3d = __atomic_load_n(&p->last_flip_3d_seq, __ATOMIC_ACQUIRE);
    if (cur_3d != last_3d) {
        __atomic_store_n(&p->last_flip_3d_seq, cur_3d, __ATOMIC_RELEASE);
        __atomic_store_n(&p->stale_3d_flips, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->menu_bypass_active, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    stale = __atomic_load_n(&p->stale_3d_flips, __ATOMIC_ACQUIRE);
    if (stale < 0xFFFFFFFFu) {
        stale++;
        __atomic_store_n(&p->stale_3d_flips, stale, __ATOMIC_RELEASE);
    }
    if (stale >= 2u) {
        __atomic_store_n(&p->menu_bypass_active, 1u, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_menu_bypasses, 1u, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}

/* Strict FIFO drain before ANY passthrough orig_fn() call when Present Worker is live:
 * prevents DCB_{N+2} from flipping Frame N+2 BEFORE Present Worker flushes earlier queued
 * Real(N)/Real(N+1) slots (which caused backwards-in-time frame jumps / "cofanie klatki")! */
static void pacer_drain_before_passthrough(OptiFlipPacer *p) {
    uint64_t t0;
    /* Bound the same 150 ms sleep budget if the clock stalls or moves back. */
    uint32_t sleeps_left = 150000u / 200u;
    if (!p || !__atomic_load_n(&p->worker_spawned, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (__atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE) >=
        __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE)) {
        return;
    }
    t0 = pacer_now_ns(p);
    while (__atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE) <
           __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE)) {
        const uint64_t now = pacer_now_ns(p);
        if (__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            break;
        }
        if (!sleeps_left || (now > t0 && (now - t0) >= UINT64_C(150000000))) {
            break;
        }
        --sleeps_left;
        pacer_sleep_us(p, 200u);
    }
}

/* A menu or another display can use AGC while gameplay uses VideoOut.
 * Only the registered output owns the presentation queue on these titles.
 * Never infer a handover from a timeout or a missing command buffer. */
static int pacer_agc_owns_output(const OptiFlipPacer *p, int32_t handle) {
    if ((p->cfg.pbz_base || p->cfg.pbz_pro || p->cfg.crimson_base) &&
        handle >= 0 && __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE) == handle) {
        const uint32_t owner = __atomic_load_n(&p->agc_output, __ATOMIC_ACQUIRE);
        return owner == (uint32_t)handle + 1u;
    }
    return __atomic_load_n(&p->agc_flips_seen, __ATOMIC_ACQUIRE) != 0u;
}

/* PBZ Base/Pro LSFG x2/x3 uses the same proven native-cursor/SubmitDcb
 * handshake as FSR, but not the legacy FSR-sized staging limit. The verified
 * LSFG 4 4K x3 graph block is at most 22,072 words; with the opening fence,
 * timestamps and staged closing barrier (~22,122 words / 86.4 KiB) it fits
 * the existing 192 KiB PBZ staging slot as one top-level IB1, so GY25
 * segmentation is not needed here. Keep this route disabled on ambiguous
 * flags, on a block whose built multiplier no longer matches the configured
 * one, on x3 without four owned scanout buffers / a 100+ Hz display path,
 * and on every other title. */
static int pacer_pbz_lsfg_route(const OptiFlipPacer *p, uint32_t mode) {
    uint32_t mult;
    if (!p || (p->cfg.pbz_base == p->cfg.pbz_pro) ||
        mode != (uint32_t)OPTI_FG_LSFG) {
        return 0;
    }
    mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
    if (mult != (uint32_t)OPTI_FG_MULT_X2 && mult != (uint32_t)OPTI_FG_MULT_X3) {
        return 0;
    }
    if (p->swap_fg_mult != (uint8_t)mult) {
        return 0; /* stale built block across a multiplier switch */
    }
    if (mult == (uint32_t)OPTI_FG_MULT_X3 &&
        (__atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE) < OPTI_FLIP_SCANOUT_4BUF ||
         __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE) < 100u)) {
        return 0; /* x3 requires four owned scanout buffers and 100+ Hz */
    }
    return 1;
}

uint64_t opti_flip_pacer_on_agc_set_flip(OptiFlipPacer *p,
                                         void          *dcb,
                                         int32_t        handle,
                                         int32_t        buf_idx,
                                         int32_t        flip_mode,
                                         int64_t        flip_arg,
                                         uint64_t       r9) {
    const OptiAgcSetFlipFn orig_fn =
        (p && p->cfg.orig_flip_va != 0u) ? (OptiAgcSetFlipFn)(uintptr_t)p->cfg.orig_flip_va : NULL;
    uint64_t  pub;
    uint64_t  done;
    uint64_t  next_seq;
    int32_t   gbuf      = -1;
    int32_t   gbuf2     = -1;
    int32_t   rbuf      = -1;
    uint32_t  gen_count = 0u;
    int       inj_rc    = 0;
    uint32_t  mult;
    uint32_t  lbl;
    uint32_t *flush;
    uint32_t *pkt;
    int       swap_mode;
    int       prod_locked   = 0;
    int       use_rt_append = 0;
    uint32_t  rt_room_words = 0u;
    uint32_t *pbz_flush = NULL;
    uint32_t  pbz_owner = 0u;
    uint64_t  lsfg_gen = 0u;

    if (!p) {
        return 0u;
    }

    __atomic_fetch_add(&p->agc_flips_seen, 1u, __ATOMIC_RELEASE);
    {
        const int32_t rh = __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE);
        if (rh >= 0 && handle != rh) {
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
        }
        if (handle >= 0 && (p->cfg.pbz_base || p->cfg.pbz_pro || p->cfg.crimson_base)) {
            __atomic_store_n(&p->agc_output, (uint32_t)handle + 1u, __ATOMIC_RELEASE);
        }
    }
    pacer_sync_rt_append_cfg_rt(p);
    lsfg_gen = pacer_lsfg_claim_ready(p);
    __atomic_fetch_add(&p->real_flip_seq, 1u, __ATOMIC_ACQ_REL);
    __atomic_fetch_add(&p->stat_hooks_seen, 1u, __ATOMIC_RELAXED);
    pacer_record_hook_fps(p, pacer_now_ns(p));
    if (handle >= 0) {
        __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
    }

    /* A PBZ probe is valid only until the next present. Do not match
     * unrelated work if the game reuses an unsubmitted packet address. */
    const uint32_t flip_fg_mode = __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE);
    (void)flip_fg_mode;
    if ((((p->cfg.pbz_base && __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE) == OPTI_FG_MULT_X2) ||
          (p->cfg.pbz_pro && __atomic_exchange_n(&p->pbz_last_probe_late, 0u, __ATOMIC_ACQ_REL))) &&
         flip_fg_mode == OPTI_FG_FSR3) ||
        pacer_pbz_lsfg_route(p, flip_fg_mode)) {
        if (__atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) == 1u) {
            __atomic_store_n(&p->rt_append_probe_va, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
        }
    }

    /* Optional read-only DCB Auto-Probe fallback BEFORE passthrough & BEFORE swap_fg injection
     * (sees pure game PM4 even when FG is OFF or warming up, with 1-load fast bail when idle) */
    if (p->ops.on_flip_dcb_probe && dcb != NULL) {
        p->ops.on_flip_dcb_probe(dcb);
    }

    swap_mode = __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ? 1 : 0;
    pacer_maybe_recover_lag(p);

    /* Fast transparent passthrough whenever OFF, paused, stopping, no verified swapchain
     * (fail-closed anti-strobe!), or missing VideoOut/AGC callbacks */
    if ((p->cfg.gy05_capture &&
         (!__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE) ||
          buf_idx < 2 || buf_idx >= 4 ||
          __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE) < 2 ||
          __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE) >= 4)) ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE) == 0u ||
        (p->require_gen_ready && !swap_mode) ||
        !p->ops.agc_release_mem ||
        !p->ops.vo_submit_flip ||
        p->cfg.gpu_label_va == 0u ||
        dcb == NULL) {
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
    }

    /* Small-DCB handling (e.g. Cyberpunk 2077 room=120 vs n=2361 dwords):
     * 1. First run a bounded 1..4 frame read-only passthrough probe to confirm the present DCB
     *    passes through our render-thread SubmitDcb/SubmitMultiDcbs hook (ZERO hijack/slowdown!).
     * 2. Once verified & 2x64 KiB WB_ONION staging slots are ready, stage swap_fg + closing
     *    RELEASE_MEM into a top-level IB1 appended on the exact same render thread immediately
     *    after the game's present DCB (zero cross-thread race, 100% B8-safe!).
     * 3. If the probe never observes the present DCB (or DMEM/submit fails), stay in permanent
     *    fail-closed orig_fn passthrough (full native FPS, ZERO 40 FPS regression!). */
    if (swap_mode &&
        __atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE) &&
        p->ops.agc_cb_nop != NULL) {
        const uint32_t min_w = __atomic_load_n(&p->swap_fg_min_words, __ATOMIC_ACQUIRE);
        if (min_w > 0u) {
            const OptiAgcCbHead *cb_chk = (const OptiAgcCbHead *)dcb;
            int pbz_open_failed = 0;
            /* PBZ can start with an entirely empty chunk before any submit
             * probe. AGC owns initialization. A partial head still requires
             * the verified append path. Never synthesize a cursor. */
            const int empty_x2 = p->cfg.empty_present && !cb_chk->bottom && !cb_chk->top &&
                !cb_chk->down && !__atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) &&
                __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE) == OPTI_FG_MULT_X2;
            const uint32_t built_mode = __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE);
            const int pbz_lsfg = pacer_pbz_lsfg_route(p, built_mode);
            /* LSFG opens an empty native cursor ONLY after a matching SubmitDcb
             * probe and allocation. Initial invalid heads use native SetFlip
             * read-only observation instead. */
            const int pbz_lsfg_open = pbz_lsfg && lsfg_gen != 0u &&
                __atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) == 2u &&
                __atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE) &&
                p->vo_submit_bytes >= pacer_vo_submit_need_bytes(p);
            if ((((p->cfg.pbz_base || p->cfg.pbz_pro || empty_x2) && built_mode == OPTI_FG_FSR3) ||
                 pbz_lsfg_open) && p->ops.agc_release_mem && !cb_chk->up &&
                !__atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) &&
                ((!cb_chk->bottom && !cb_chk->top && !cb_chk->down &&
                  !__atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) &&
                  !__atomic_load_n(&p->rt_append_probes, __ATOMIC_ACQUIRE)) ||
                 (__atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) == 2u &&
                  __atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE) &&
                  ((!cb_chk->bottom && !cb_chk->top && !cb_chk->down) ||
                   (cb_chk->bottom && cb_chk->down && cb_chk->top &&
                    (uintptr_t)cb_chk->bottom < (uintptr_t)cb_chk->down &&
                    (uintptr_t)cb_chk->down <= (uintptr_t)cb_chk->top))))) {
                pbz_owner = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
                pbz_flush = p->ops.agc_release_mem(dcb, 45u, 12, 1u, 0, NULL, 0u, 0u, 0u, 1u, 0, 0);
                if (pbz_owner != __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) ||
                    __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE)) {
                    pacer_drain_before_passthrough(p);
                    pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
                    __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
                    __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
                    pacer_lsfg_retire_claim(p, lsfg_gen);
                    return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
                }
                const uintptr_t start = (uintptr_t)pbz_flush, end = (uintptr_t)cb_chk->up;
                const uintptr_t base = (uintptr_t)cb_chk->bottom, top = (uintptr_t)cb_chk->top;
                const uintptr_t limit = (uintptr_t)cb_chk->down;
                pbz_open_failed = !base || ((base | top | start | end | limit) & 3u) ||
                                  start < base || end <= start || end - start != 8u * sizeof(uint32_t) ||
                                  end > limit || limit > top || top - base > (1u << 22);
            }
            const int            cb_ok  = (!pbz_open_failed && cb_chk->bottom != NULL && cb_chk->up != NULL &&
                                           cb_chk->down != NULL &&
                                           cb_chk->bottom <= cb_chk->up && cb_chk->up <= cb_chk->down)
                                              ? 1
                                              : 0;
            const size_t         room_chk = cb_ok ? (size_t)(cb_chk->down - (pbz_flush ? pbz_flush : cb_chk->up)) : 0u;
            const size_t         need_chk = (size_t)min_w + 72u; /* 8w flush + n + 64w headroom */
            if (__atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE) ||
                !cb_ok ||
                (room_chk < need_chk && !pacer_gy25_segmented_ok(p, built_mode))) {
                const int32_t  prev_idx   = __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE);
                const int32_t  cur_slot   = buf_idx - p->swap_start_index;
                const uint32_t rcode      = __atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE)
                                                ? 2u
                                                : (!cb_ok ? 4u : 1u);
                const uint32_t room_u32   = (room_chk > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)room_chk;
                const uint64_t stage_need = pacer_vo_submit_need_bytes(p);
                const int      can_append = (!__atomic_load_n(&p->dcb_layout_bad, __ATOMIC_ACQUIRE) &&
                                             cb_ok && room_chk >= 16u &&
                                             p->ops.dmem_alloc != NULL &&
                                             (size_t)(min_w + 17u) * sizeof(uint32_t) <=
                                                 (size_t)stage_need &&
                                             (p->vo_submit_ready == 0u ||
                                              (size_t)(min_w + 17u) * sizeof(uint32_t) <=
                                                  (size_t)p->vo_submit_bytes))
                                                ? 1
                                                : 0;
                uint8_t        st_app     = __atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE);

                const int pbz_route = (p->cfg.pbz_base &&
                    built_mode == (uint32_t)OPTI_FG_FSR3 &&
                    __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_FG_MULT_X2) ||
                    pbz_lsfg;
                /* A later PBZ present can reuse the same allocation with its
                 * cursor reset. A submit covering the old address no longer
                 * verifies that packet. Ignore unrelated allocations. */
                if (!pbz_route && (p->cfg.pbz_pro || p->cfg.pbz_base) &&
                    st_app == 1u && rcode == 4u && !cb_chk->up && cb_chk->bottom &&
                    built_mode == OPTI_FG_FSR3) {
                    const uintptr_t base = (uintptr_t)cb_chk->bottom;
                    const uintptr_t top = (uintptr_t)cb_chk->top;
                    const uint64_t probe = __atomic_load_n(&p->rt_append_probe_va, __ATOMIC_ACQUIRE);
                    if (base <= probe && probe < top && top - base <= (1u << 22)) {
                        __atomic_store_n(&p->rt_append_probe_va, 0u, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
                        /* Pro and Base x3 otherwise enter permanent failure on
                         * the first usable gameplay cursor. Replace only the
                         * discarded fourth sample once per probe lifecycle.
                         * The next valid frame still needs submit confirmation. */
                        if (__atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED) == 4u &&
                            __atomic_load_n(&p->pbz_probe_generation, __ATOMIC_ACQUIRE) ==
                                __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) &&
                            !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) &&
                            !__atomic_exchange_n(&p->pbz_reset_retry, 1u, __ATOMIC_ACQ_REL)) {
                            __atomic_store_n(&p->rt_append_probes, 3u, __ATOMIC_RELAXED);
                        }
                    }
                }
                /* A reset in the same PBZ allocation also invalidates a staged
                 * flush that SubmitDcb has not claimed yet. A later submission
                 * covering the reused address must not run the old FG block. */
                if ((p->cfg.pbz_base || p->cfg.pbz_pro) && st_app == 2u &&
                    rcode == 4u && !cb_chk->up && cb_chk->bottom &&
                    (built_mode == OPTI_FG_FSR3 || pbz_lsfg)) {
                    const uintptr_t base = (uintptr_t)cb_chk->bottom;
                    const uintptr_t top = (uintptr_t)cb_chk->top;
                    const uint64_t match = __atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE);
                    if (base <= match && match < top && top - base <= (1u << 22)) {
                        pacer_cancel_unclaimed_rt_append(p);
                    }
                }
                /* A missing head separates menu and gameplay batches. Discard only
                 * unverified probes. Never retry a failed allocation or submission. */
                if (pbz_route && st_app == 1u &&
                    __atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED) >= 4u &&
                    (rcode == 4u || (can_append &&
                     __atomic_load_n(&p->pbz_last_probe_late, __ATOMIC_ACQUIRE)))) {
                    /* The fourth address has expired. Repeated missing heads cannot
                     * replenish the budget. Wait for a usable native head. */
                    uint8_t expected = 1u;
                    __atomic_compare_exchange_n(&p->rt_append_state, &expected, 5u, 0,
                                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                    st_app = __atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE);
                }
                if (pbz_route && ((rcode == 4u && st_app == 4u) || (can_append && st_app == 5u))) {
                    __atomic_store_n(&p->rt_append_probe_va, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->pbz_last_probe_late, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->rt_append_probes, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->rt_append_state, 0u, __ATOMIC_RELEASE);
                    st_app = 0u;
                }
                if (can_append && (st_app == 0u || st_app == 1u)) {
                    if (__atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED) < 4u) {
                        if (p->cfg.pbz_base || p->cfg.pbz_pro) {
                            __atomic_store_n(&p->pbz_probe_generation, __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
                        }
                        __atomic_store_n(&p->rt_append_probe_va, (uint64_t)(uintptr_t)cb_chk->up, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->rt_append_state, 1u, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->rt_append_active, 1u, __ATOMIC_RELEASE);
                        __atomic_fetch_add(&p->rt_append_probes, 1u, __ATOMIC_RELAXED);
                        __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
                        p->consec_no_gen_flips = 0u;
                        pacer_drain_before_passthrough(p);
                        pacer_record_flip_order(p, buf_idx, prev_idx);
                        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
                        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
                        pacer_lsfg_retire_claim(p, lsfg_gen);
                        return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
                    }
                    __atomic_store_n(&p->rt_append_state, pbz_route ? 4u : 3u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->rt_append_need_bufs, 0u, __ATOMIC_RELEASE);
                    st_app = 3u;
                }

                if (can_append && st_app == 2u) {
                    if (!__atomic_load_n(&p->vo_submit_ready, __ATOMIC_ACQUIRE)) {
                        __atomic_store_n(&p->rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
                        p->consec_no_gen_flips = 0u;
                        pacer_drain_before_passthrough(p);
                        pacer_record_flip_order(p, buf_idx, prev_idx);
                        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
                        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
                        pacer_lsfg_retire_claim(p, lsfg_gen);
                        return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
                    }
                    if (__atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE) != 0u) {
                        /* Previous present DCB was never submitted via hooked SubmitDcb:
                         * roll back only that unclaimed reservation and fail closed! */
                        pacer_cancel_unclaimed_rt_append(p);
                        __atomic_store_n(&p->rt_append_state, 3u, __ATOMIC_RELEASE);
                        __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
                        st_app = 3u;
                    } else {
                        use_rt_append = 1;
                        rt_room_words = room_u32;
                        p->consec_small_dcb_epoch   = pacer_fg_epoch(p);
                        p->consec_small_dcb_rejects = 0u;
                        if (__atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE)) {
                            __atomic_store_n(&p->small_dcb_standby, 0u, __ATOMIC_RELEASE);
                            pacer_publish_presenting_detail(p);
                        }
                    }
                }

                if (!use_rt_append) {
                    const uint32_t fg_epoch = pacer_fg_epoch(p);
                    pacer_note_fg_reject_rt(p, fg_epoch, rcode, min_w, room_u32, cur_slot, prev_idx);
                    __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
                    p->consec_no_gen_flips = 0u;
                    if (p->consec_small_dcb_epoch != fg_epoch) {
                        p->consec_small_dcb_epoch   = fg_epoch;
                        p->consec_small_dcb_rejects = 0u;
                    }
                    if (p->consec_small_dcb_rejects < 255u) {
                        p->consec_small_dcb_rejects++;
                    }
                    if (st_app >= 3u || p->consec_small_dcb_rejects >= 4u) {
                        const int entering = !__atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE);
                        const int pbz = pbz_route || p->cfg.pbz_pro;
                        const uint8_t invalid = pbz && rcode == 4u;
                        if (entering) {
                            pacer_note_fg_standby_rt(p, fg_epoch, rcode, min_w, room_u32,
                                                     cur_slot, prev_idx,
                                                     (uint32_t)st_app,
                                                     __atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED));
                            __atomic_store_n(&p->small_dcb_standby, 1u, __ATOMIC_RELEASE);
                            if (pacer_fg_epoch(p) != fg_epoch) {
                                __atomic_store_n(&p->small_dcb_standby, 0u, __ATOMIC_RELEASE);
                            }
                            pacer_restore_flip_rate(p);
                        }
                        /* A PBZ menu can exhaust small-buffer probes before gameplay
                         * resets the cursor. Keep the original one-shot log intact. */
                        if (entering || (pbz && invalid != __atomic_load_n(&p->pbz_invalid_head, __ATOMIC_RELAXED))) {
                            if (pbz) __atomic_store_n(&p->pbz_invalid_head, invalid, __ATOMIC_RELAXED);
                            pacer_set_detail(p, invalid ? "standby: invalid present DCB head"
                                                        : "standby: small present DCB");
                        }
                    }
                    pacer_drain_before_passthrough(p);
                    pacer_record_flip_order(p, buf_idx, prev_idx);
                    __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
                    __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
                    /* PBZ can reach SetFlip before a usable write cursor exists.
                     * Observe only the packet returned by the native call. Never
                     * reserve space in a missing head or present this frame twice. */
                    /* Pro can also start with no cursor at all. Only bootstrap
                     * an empty probe, retaining the existing Pro retry policy. */
                    const int pro_first = p->cfg.pbz_pro && st_app == 0u &&
                        __atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED) == 0u &&
                        __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == OPTI_FG_FSR3;
                    if ((pbz_route || pro_first) && rcode == 4u && st_app <= 1u && orig_fn &&
                        __atomic_load_n(&p->rt_append_probes, __ATOMIC_RELAXED) < 4u && p->ops.dmem_alloc &&
                        (!cb_chk->bottom || !cb_chk->up || !cb_chk->down) &&
                        ((uint64_t)min_w + 17u) * sizeof(uint32_t) <=
                            (pbz_lsfg ? stage_need : (uint64_t)OPTI_FLIP_VO_SUBMIT_BYTES) &&
                        (!pbz_lsfg || (lsfg_gen != 0u && (!p->vo_submit_ready ||
                         ((uint64_t)min_w + 17u) * sizeof(uint32_t) <= p->vo_submit_bytes)))) {
                        const uint32_t owner = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
                        const uint32_t mult_before = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
                        const uint64_t packet = orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9);
                        /* Native presentation may replace the menu swapchain. Do not
                         * inspect its retired cursor or carry a probe into gameplay. */
                        if (owner != __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) ||
                            __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) ||
                            !__atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE) ||
                            __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) != built_mode ||
                            mult_before != __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE)) {
                            pacer_lsfg_retire_claim(p, lsfg_gen);
                            return packet;
                        }
                        const uintptr_t base = (uintptr_t)cb_chk->bottom;
                        const uintptr_t up = (uintptr_t)cb_chk->up;
                        const uintptr_t down = (uintptr_t)cb_chk->down;
                        const uintptr_t top = (uintptr_t)cb_chk->top;
                        if (base && ((base | up | down | top | packet) & 3u) == 0u &&
                            base <= packet && packet < up && up <= down && down <= top &&
                            top - base <= (1u << 22) &&
                            __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
                            !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
                            !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
                            __atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE) == st_app) {
                            /* SubmitDcb must independently confirm this address.
                             * Actual FG still requires a valid head on a later flip. */
                            if (__atomic_fetch_add(&p->rt_append_probes, 1u, __ATOMIC_RELAXED) == 3u || pro_first) {
                                /* The very next frame may already have a usable head.
                                 * Do not require a fifth missing head to notice it. */
                                __atomic_store_n(&p->pbz_last_probe_late, 1u, __ATOMIC_RELEASE);
                            }
                            __atomic_store_n(&p->pbz_probe_generation, owner, __ATOMIC_RELEASE);
                            __atomic_store_n(&p->rt_append_probe_va, packet, __ATOMIC_RELEASE);
                            __atomic_store_n(&p->rt_append_state, 1u, __ATOMIC_RELEASE);
                            __atomic_store_n(&p->rt_append_active, 1u, __ATOMIC_RELEASE);
                        }
                        pacer_lsfg_retire_claim(p, lsfg_gen);
                        return packet;
                    }
                    pacer_lsfg_retire_claim(p, lsfg_gen);
                    return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
                }
            } else {
                if (__atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE) != 0u) {
                    pacer_cancel_unclaimed_rt_append(p);
                }
                p->consec_small_dcb_epoch   = pacer_fg_epoch(p);
                p->consec_small_dcb_rejects = 0u;
                if (__atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE)) {
                    __atomic_store_n(&p->small_dcb_standby, 0u, __ATOMIC_RELEASE);
                    pacer_publish_presenting_detail(p);
                }
            }
        }
    }

    pub  = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    done = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);

    /* Safety valve: if worker falls >= 6 frames behind (out of 16-slot ring), auto-pause & drain
     * FIFO before passthrough (3..5 frame bursts degrade gracefully inside worker without pause!). */
    if (pub > done && (pub - done) >= 6u) {
        if (!__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            const uint64_t ts = pacer_now_ns(p);
            __atomic_store_n(&p->lag_paused_since_ns, ts > 0u ? ts : 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->lag_paused, 1, __ATOMIC_SEQ_CST);
            __atomic_fetch_add(&p->stat_lag_pauses, 1u, __ATOMIC_RELAXED);
            pacer_restore_flip_rate(p);
            pacer_set_detail(p, "auto-paused (worker lag)");
        }
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
    }

    pacer_hook_backpressure_and_antilag(p, handle, pub);

    /* Re-check after potentially sleeping: Rest Mode / OFF / stop must drain FIFO then pass through */
    if (!__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
    }

    if (p->alt_vo_hook_installed) {
        uint32_t sp = 0u;
        for (;;) {
            uint32_t zero = 0u;
            if (__atomic_compare_exchange_n(&p->ring_prod_lock, &zero, 1u, 0,
                                            __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                prod_locked = 1;
                break;
            }
            if (++sp >= 4096u) {
                pacer_drain_before_passthrough(p);
                pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
                __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
                __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
                pacer_lsfg_retire_claim(p, lsfg_gen);
                return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
            }
            pacer_cpu_pause();
        }
        pub = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    }

    next_seq = pub + 1u;
    lbl      = __atomic_add_fetch(&p->label_counter, 1u, __ATOMIC_ACQ_REL);

    /* 1. Opening AGC color cache flush (event=45, ctrl=12, a=1, g=1): guarantees game_swap_va[buf_idx]
     *    post-tonemap + HUD pixels are flushed to L2/DRAM before our FG compute reads them! */
    {
        OptiAgcCbHead *const cb_pre       = (OptiAgcCbHead *)dcb;
        uint32_t            *pre_flush_up = (use_rt_append && cb_pre) ? cb_pre->up : NULL;
        if (pbz_flush) {
            /* Backpressure can sleep. Do not reuse the packet after a swap. */
            flush = pbz_owner == __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) &&
                    cb_pre->up == pbz_flush + 8u ? pbz_flush : NULL;
        } else {
            flush = p->ops.agc_release_mem(dcb, 45u, 12, 1u, 0, NULL, 0u, 0u, 0u, 1u, 0, 0);
        }
        if (!flush) {
            if (prod_locked) {
                __atomic_store_n(&p->ring_prod_lock, 0u, __ATOMIC_RELEASE);
            }
            pacer_drain_before_passthrough(p);
            pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
            __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            pacer_lsfg_retire_claim(p, lsfg_gen);
            return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
        }
        if (use_rt_append && cb_pre && pre_flush_up &&
            (flush < cb_pre->bottom || flush >= cb_pre->down)) {
            flush = pre_flush_up;
        }
    }

    /* 2. Emit post-tonemap swapchain FG compute RIGHT HERE (between CB flush and GPU label!)
     *    so both game_swap_va[buf_idx] AND scanout_va[gbuf] finish strictly before gpu_label = lbl!
     *    Auto-bypass FG during 2D Pause/Options/Map menus (and 1 exit transition frame)! */
    {
        const int was_bypassed = (__atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE) != 0u);
        const int menu_bypass  = pacer_check_menu_bypass_rt(p);
        int       hold_fg_rdr  = 0;
        mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
        if (swap_mode) {
            const uint64_t cur_done      = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
            const uint64_t gpu_done      = __atomic_load_n(&p->gpu_done_seq, __ATOMIC_ACQUIRE);
            const uint64_t gpu_in_flight = (pub >= gpu_done) ? (pub - gpu_done) : 0u;
            if (next_seq > 1u && !menu_bypass && !was_bypassed) {
                if (use_rt_append) {
                    inj_rc = pacer_try_stage_swap_fg_append(p, flush, handle, buf_idx, rt_room_words,
                                                            gpu_in_flight, cur_done, next_seq, lbl,
                                                            lsfg_gen, &gbuf, &gbuf2, &rbuf, &gen_count);
                } else {
                    inj_rc = pacer_try_inject_swap_fg_inline(p, dcb, handle, buf_idx, gpu_in_flight, cur_done,
                                                             next_seq, lsfg_gen, &gbuf, &gbuf2, &rbuf, &gen_count,
                                                             &hold_fg_rdr);
                }
            } else {
                pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
                (void)__atomic_exchange_n(&p->cut_reset_pending, 0u, __ATOMIC_ACQ_REL);
            }
            __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        } else {
            /* Host mock-buffer path (opti_flip_pacer_set_gen_buffers with require_gen_ready == 0) */
            if (next_seq > 1u && !menu_bypass && !was_bypassed) {
                gbuf      = pacer_pick_gen_buf(p);
                gen_count = (gbuf >= 0 && mult > 1u) ? (mult - 1u) : 0u;
            } else {
                gbuf      = -1;
                gen_count = 0u;
            }
        }

        /* 3. Closing bottom-of-pipe 32-bit GPU label (event=40, ctrl=0x30F: full GL2/GL1/GLV/GLM) AFTER FG compute.
         *    When inj_rc == 3 (render-thread IB1 append), the staged WB_ONION IB1 already ends with
         *    RELEASE_MEM(gpu_label_va, lbl), so skip emitting a duplicate label into `dcb`! */
        if (inj_rc == 3) {
            pkt = flush;
        } else {
            pkt = p->ops.agc_release_mem(dcb, 40u, 0x30F, 0u, 0,
                                         (void *)(uintptr_t)p->cfg.gpu_label_va,
                                         1u, (uint64_t)lbl, 0u, 0u, 0, 0);
        }
        if (!pkt) {
            if (inj_rc > 0) {
                pacer_release_buf_in_use_seq(p, gbuf, next_seq);
                pacer_release_buf_in_use_seq(p, gbuf2, next_seq);
                pacer_release_buf_in_use_seq(p, rbuf, next_seq);
            }
            if (hold_fg_rdr) {
                __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
            }
            if (prod_locked) {
                __atomic_store_n(&p->ring_prod_lock, 0u, __ATOMIC_RELEASE);
            }
            pacer_drain_before_passthrough(p);
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            pacer_lsfg_retire_claim(p, lsfg_gen);
            return orig_fn ? orig_fn(dcb, handle, buf_idx, flip_mode, flip_arg, r9) : 0u;
        }

        if (swap_mode && inj_rc == 1 && gbuf >= 0) {
            __atomic_store_n(&p->last_fg_gpu_label, lbl, __ATOMIC_SEQ_CST);
        }
        if (hold_fg_rdr) {
            __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
        }
    }

    {
        OptiFlipSlot *s   = &p->ring[next_seq % OPTI_FLIP_RING_SIZE];
        const int32_t cur = buf_idx - p->swap_start_index;
        s->handle         = handle;
        s->game_buf_idx   = buf_idx;
        s->flip_mode      = flip_mode;
        s->flip_arg       = flip_arg;
        s->gen_buf_idx    = gbuf;
        s->gen_buf_idx2   = gbuf2;
        s->real_buf_idx   = rbuf;
        s->gen_count      = gen_count;
        s->low_latency    = gen_count && __atomic_load_n(&p->fg_low_latency, __ATOMIC_ACQUIRE);
        s->label_val      = lbl;
        s->use_gpu_label  = 1u;
        s->fg_ts_slot     = (swap_mode && gbuf >= 0 && cur >= 0 && cur < (int32_t)OPTI_FLIP_MAX_SWAP_BUFS)
                                ? (int8_t)cur
                                : -1;
        s->vo_submit_fg   = 0u;
        s->vo_fg_cur_slot = -1;
        s->vo_fg_rot      = 0u;
        s->lsfg_gen       = 0u;
        s->seq            = next_seq;
        if (gen_count > 0u) {
            __atomic_store_n(&p->fg_presenting_active, 1u, __ATOMIC_RELEASE);
            p->consec_no_gen_flips = 0u;
        } else {
            if (p->consec_no_gen_flips < 255u) {
                p->consec_no_gen_flips++;
            }
            if (p->consec_no_gen_flips >= 2u) {
                __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
            }
        }
    }
    __atomic_store_n(&p->pub_seq, next_seq, __ATOMIC_RELEASE);
    if (prod_locked) {
        __atomic_store_n(&p->ring_prod_lock, 0u, __ATOMIC_RELEASE);
    }
    pacer_lsfg_retire_claim(p, lsfg_gen);
    return (uint64_t)(uintptr_t)pkt;
}

int32_t opti_flip_pacer_on_vo_submit_flip(OptiFlipPacer *p,
                                          int32_t        handle,
                                          int32_t        buf_idx,
                                          int32_t        flip_mode,
                                          int64_t        flip_arg) {
    const uint64_t orig_va = (p && p->cfg.flip_is_agc_dcb && p->cfg.orig_alt_vo_flip_va != 0u)
                                 ? p->cfg.orig_alt_vo_flip_va
                                 : (p ? p->cfg.orig_flip_va : 0u);
    const OptiVoSubmitFlipFn orig_fn =
        (orig_va != 0u) ? (OptiVoSubmitFlipFn)(uintptr_t)orig_va : NULL;
    uint64_t pub;
    uint64_t done;
    uint64_t next_seq;
    int32_t  gbuf;
    uint32_t mult;
    int      swap_mode;
    int      prod_locked = 0;
    uint64_t lsfg_gen = 0u;

    if (!p) {
        return -1;
    }

    /* When primary flip hook is AgcDcbSetFlip and AGC flips are live, NEVER race the SPSC
     * ring/label/prev_game_buf or call cross-thread sceAgcDriverSubmitDcb from alt_vo! */
    if (p->cfg.flip_is_agc_dcb &&
        pacer_agc_owns_output(p, handle)) {
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
    }
    {
        const int32_t rh = __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE);
        if (rh >= 0 && handle != rh) {
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
        }
    }

    lsfg_gen = pacer_lsfg_claim_ready(p);
    __atomic_fetch_add(&p->real_flip_seq, 1u, __ATOMIC_ACQ_REL);
    __atomic_fetch_add(&p->stat_hooks_seen, 1u, __ATOMIC_RELAXED);
    pacer_record_hook_fps(p, pacer_now_ns(p));
    if (handle >= 0) {
        __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
    }

    swap_mode = __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ? 1 : 0;
    pacer_maybe_recover_lag(p);

    if ((p->cfg.gy05_capture &&
         (!__atomic_load_n(&p->gy05_target_valid, __ATOMIC_ACQUIRE) ||
          buf_idx < 2 || buf_idx >= 4 ||
          __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE) < 2 ||
          __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE) >= 4)) ||
        !__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE) == 0u ||
        (p->require_gen_ready && !swap_mode) ||
        !p->ops.vo_submit_flip) {
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
    }

    pub  = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    done = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);

    if (pub > done && (pub - done) >= 6u) {
        if (!__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE)) {
            const uint64_t ts = pacer_now_ns(p);
            __atomic_store_n(&p->lag_paused_since_ns, ts > 0u ? ts : 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->lag_paused, 1, __ATOMIC_SEQ_CST);
            __atomic_fetch_add(&p->stat_lag_pauses, 1u, __ATOMIC_RELAXED);
            pacer_restore_flip_rate(p);
            pacer_set_detail(p, "auto-paused (worker lag)");
        }
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
    }

    pacer_hook_backpressure_and_antilag(p, handle, pub);

    if (!__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        pacer_drain_before_passthrough(p);
        pacer_record_flip_order(p, buf_idx, __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE));
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
        pacer_lsfg_retire_claim(p, lsfg_gen);
        return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
    }

    if (p->cfg.flip_is_agc_dcb) {
        uint32_t zero = 0u;
        if (!__atomic_compare_exchange_n(&p->ring_prod_lock, &zero, 1u, 0,
                                         __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            pacer_lsfg_retire_claim(p, lsfg_gen);
            return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
        }
        prod_locked = 1;
        if (pacer_agc_owns_output(p, handle)) {
            __atomic_store_n(&p->ring_prod_lock, 0u, __ATOMIC_RELEASE);
            __atomic_fetch_add(&p->stat_passthrough, 1u, __ATOMIC_RELAXED);
            pacer_lsfg_retire_claim(p, lsfg_gen);
            return orig_fn ? orig_fn(handle, buf_idx, flip_mode, flip_arg) : 0;
        }
        pub = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    }

    next_seq = pub + 1u;
    {
        const int      was_bypassed = (__atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE) != 0u);
        const int      menu_bypass  = pacer_check_menu_bypass_rt(p);
        int32_t        gbuf2        = -1;
        int32_t        rbuf         = -1;
        uint32_t       gen_count    = 0u;
        uint32_t       lbl          = 0u;
        uint8_t        use_lbl      = 0u;
        uint8_t        vo_sub_fg    = 0u;
        int8_t         vo_cur_slot  = -1;
        uint8_t        vo_rot       = 0u;
        int8_t         ts_slot      = -1;

        gbuf = -1;
        mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);

        if (swap_mode && p->ops.agc_submit_dcb != NULL && p->cfg.gpu_label_va != 0u) {
            /* Non-AGC swapchain FG: claim next idle rotation lock-free on render thread;
             * Present Worker submits the pre-recorded PM4 DCB via sceAgcDriverSubmitDcb! */
            const uint8_t  cut      = __atomic_exchange_n(&p->cut_reset_pending, 0u, __ATOMIC_ACQ_REL);
            const int32_t  prev_idx = __atomic_load_n(&p->prev_game_buf, __ATOMIC_ACQUIRE);
            const int32_t  cur_slot = buf_idx - p->swap_start_index;
            const uint64_t cur_done      = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
            const uint64_t gpu_done      = __atomic_load_n(&p->gpu_done_seq, __ATOMIC_ACQUIRE);
            const uint64_t in_flt        = (pub >= gpu_done) ? (pub - gpu_done) : 0u;
            const uint32_t nb_owned      = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
            const uint64_t max_in_flight = (nb_owned >= OPTI_FLIP_SCANOUT_COUNT && p->swap_fg_rot_count >= 3u)
                                               ? 2u
                                               : 1u;

            pacer_record_flip_order(p, buf_idx, prev_idx);

            if (next_seq > 1u && !menu_bypass && !was_bypassed && !cut &&
                in_flt <= max_in_flight && prev_idx >= 0 && prev_idx != buf_idx &&
                cur_slot >= 0 && cur_slot < (int32_t)p->swap_buf_count) {
                /* Hoist sceVideoOutGetFlipStatus syscalls OUTSIDE swap_fg_readers! */
                const uint32_t sgen0      = __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE);
                uint64_t       vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
                int64_t        pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
                int32_t        cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;
                int32_t        cand_b0    = -1;
                int32_t        cand_b1    = -1;
                int32_t        cand_rb    = -1;
                int            claimed    = 0;
                int            need_wait  = 0;

                /* Pass 1: fast-path claim of any idle rotation; if all valid rotations are
                 * briefly busy on HDMI/ring, select oldest rotation to wait on OUTSIDE swap_fg_readers! */
                __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST)) {
                    const uint32_t rot_n     = pacer_rot_count(p);
                    const uint32_t base_rot  = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
                    int            have_cand = 0;
                    uint64_t       best_use  = UINT64_MAX;
                    int64_t        best_last = INT64_MAX;
                    uint32_t       rk;
                    for (rk = 0u; rk < rot_n; ++rk) {
                        const uint32_t rot = (base_rot + rk) % rot_n;
                        if (p->swap_fg_valid[cur_slot][rot] &&
                            pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, rot, lsfg_gen) &&
                            p->swap_fg_prev_idx[cur_slot][rot] == prev_idx &&
                            p->swap_fg_word_count[cur_slot][rot] > 0u) {
                            const int32_t b0 = p->swap_fg_gen_buf0[cur_slot][rot];
                            const int32_t b1 = p->swap_fg_gen_buf1[cur_slot][rot];
                            const int32_t rb = p->swap_fg_real_buf[cur_slot][rot];
                            if (pacer_target_bufs_idle_snap(p, cur_done, vo_flips_s, pend_s, cur_disp_s, b0, b1, rb)) {
                                gbuf        = b0;
                                gbuf2       = b1;
                                rbuf        = rb;
                                gen_count   = pacer_swap_fg_adds(p, (uint32_t)cur_slot, rot);
                                if (gen_count > 0u && gbuf < 0) {
                                    gen_count = 0u;
                                }
                                lbl         = __atomic_add_fetch(&p->label_counter, 1u, __ATOMIC_ACQ_REL);
                                use_lbl     = 1u;
                                vo_sub_fg   = 1u;
                                vo_cur_slot = (int8_t)cur_slot;
                                vo_rot      = (uint8_t)rot;
                                ts_slot     = (int8_t)cur_slot;
                                pacer_stamp_in_use_seq(p, next_seq, gbuf, gbuf2, rbuf);
                                __atomic_store_n(&p->swap_fg_out_parity, (rot + 1u) % rot_n, __ATOMIC_RELEASE);
                                __atomic_fetch_add(&p->vo_submit_pending, 1, __ATOMIC_SEQ_CST);
                                claimed = 1;
                                break;
                            }
                            {
                                uint64_t r_use  = 0u;
                                int64_t  r_last = -1;
                                pacer_rot_age_key(p, b0, b1, rb, &r_use, &r_last);
                                if (!have_cand || r_use < best_use || (r_use == best_use && r_last < best_last)) {
                                    have_cand = 1;
                                    best_use  = r_use;
                                    best_last = r_last;
                                    cand_b0   = b0;
                                    cand_b1   = b1;
                                    cand_rb   = rb;
                                }
                            }
                        }
                    }
                    if (!claimed && have_cand && (cand_b0 >= 0 || cand_b1 >= 0 || cand_rb >= 0)) {
                        need_wait = 1;
                    }
                }
                __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);

                if (need_wait &&
                    pacer_wait_target_bufs_idle(p, handle, cand_b0, cand_b1, cand_rb) &&
                    __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
                    __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 0u &&
                    __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) == sgen0) {
                    /* Pass 2: re-snapshot VideoOut status outside swap_fg_readers & claim newly idle rotation */
                    vo_flips_s = __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE);
                    pend_s     = (vo_flips_s > 0u && handle >= 0) ? (int64_t)pacer_vo_pending(p, handle) : 0;
                    cur_disp_s = (vo_flips_s > 0u && handle >= 0) ? pacer_vo_current_buffer(p, handle) : -1;

                    __atomic_fetch_add(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
                    if (__atomic_load_n(&p->swap_fg_ready, __ATOMIC_SEQ_CST) &&
                        __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 0u &&
                        __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) == sgen0 &&
                        cur_slot < (int32_t)p->swap_buf_count) {
                        const uint32_t rot_n    = pacer_rot_count(p);
                        const uint32_t base_rot = __atomic_load_n(&p->swap_fg_out_parity, __ATOMIC_ACQUIRE) % rot_n;
                        const uint64_t done2    = __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE);
                        uint32_t       rk;
                        for (rk = 0u; rk < rot_n; ++rk) {
                            const uint32_t rot = (base_rot + rk) % rot_n;
                            if (p->swap_fg_valid[cur_slot][rot] &&
                                pacer_lsfg_slot_matches(p, (uint32_t)cur_slot, rot, lsfg_gen) &&
                                p->swap_fg_prev_idx[cur_slot][rot] == prev_idx &&
                                p->swap_fg_word_count[cur_slot][rot] > 0u) {
                                const int32_t b0 = p->swap_fg_gen_buf0[cur_slot][rot];
                                const int32_t b1 = p->swap_fg_gen_buf1[cur_slot][rot];
                                const int32_t rb = p->swap_fg_real_buf[cur_slot][rot];
                                if (pacer_target_bufs_idle_snap(p, done2, vo_flips_s, pend_s, cur_disp_s, b0, b1, rb)) {
                                    gbuf        = b0;
                                    gbuf2       = b1;
                                    rbuf        = rb;
                                    gen_count   = pacer_swap_fg_adds(p, (uint32_t)cur_slot, rot);
                                    if (gen_count > 0u && gbuf < 0) {
                                        gen_count = 0u;
                                    }
                                    lbl         = __atomic_add_fetch(&p->label_counter, 1u, __ATOMIC_ACQ_REL);
                                    use_lbl     = 1u;
                                    vo_sub_fg   = 1u;
                                    vo_cur_slot = (int8_t)cur_slot;
                                    vo_rot      = (uint8_t)rot;
                                    ts_slot     = (int8_t)cur_slot;
                                    pacer_stamp_in_use_seq(p, next_seq, gbuf, gbuf2, rbuf);
                                    __atomic_store_n(&p->swap_fg_out_parity, (rot + 1u) % rot_n, __ATOMIC_RELEASE);
                                    __atomic_fetch_add(&p->vo_submit_pending, 1, __ATOMIC_SEQ_CST);
                                    break;
                                }
                            }
                        }
                    }
                    __atomic_fetch_sub(&p->swap_fg_readers, 1, __ATOMIC_SEQ_CST);
                }
            }
        } else {
            gbuf      = (next_seq > 1u && !menu_bypass && !was_bypassed) ? pacer_pick_gen_buf(p) : -1;
            gen_count = (gbuf >= 0 && mult > 1u) ? (mult - 1u) : 0u;
        }
        __atomic_store_n(&p->prev_game_buf, buf_idx, __ATOMIC_RELEASE);

        {
            OptiFlipSlot *s   = &p->ring[next_seq % OPTI_FLIP_RING_SIZE];
            s->handle         = handle;
            s->game_buf_idx   = buf_idx;
            s->flip_mode      = flip_mode;
            s->flip_arg       = flip_arg;
            s->gen_buf_idx    = gbuf;
            s->gen_buf_idx2   = gbuf2;
            s->real_buf_idx   = rbuf;
            s->gen_count      = gen_count;
            s->low_latency    = gen_count && __atomic_load_n(&p->fg_low_latency, __ATOMIC_ACQUIRE);
            s->label_val      = lbl;
            s->use_gpu_label  = use_lbl;
            s->fg_ts_slot     = ts_slot;
            s->vo_submit_fg   = vo_sub_fg;
            s->vo_fg_cur_slot = vo_cur_slot;
            s->vo_fg_rot      = vo_rot;
            s->lsfg_gen       = (vo_sub_fg != 0u) ? lsfg_gen : 0u;
            s->seq            = next_seq;
            if (gen_count > 0u) {
                __atomic_store_n(&p->fg_presenting_active, 1u, __ATOMIC_RELEASE);
                p->consec_no_gen_flips = 0u;
            } else {
                if (p->consec_no_gen_flips < 255u) {
                    p->consec_no_gen_flips++;
                }
                if (p->consec_no_gen_flips >= 2u) {
                    __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
                }
            }
        }
        if (vo_sub_fg == 0u) {
            pacer_lsfg_retire_claim(p, lsfg_gen);
        }
    }
    __atomic_store_n(&p->pub_seq, next_seq, __ATOMIC_RELEASE);
    if (prod_locked) {
        __atomic_store_n(&p->ring_prod_lock, 0u, __ATOMIC_RELEASE);
    }
    return 0;
}

static void pacer_capture_swapchain_locked(OptiFlipPacer            *p,
                                           int32_t                   handle,
                                           int32_t                   set_index,
                                           int32_t                   start_index,
                                           const OptiVideoOutBuffer *gb,
                                           int32_t                   count,
                                           const void               *attr80,
                                           int32_t                   category,
                                           uint32_t                  w,
                                           uint32_t                  h,
                                           uint8_t                   hdr,
                                           uint8_t                   hdr_conf,
                                           uint8_t                   was_captured) {
    const uint32_t n_cap =
        ((uint32_t)count > OPTI_FLIP_MAX_SWAP_BUFS) ? OPTI_FLIP_MAX_SWAP_BUFS : (uint32_t)count;
    uint32_t i;

    pacer_desc_write_begin(p);
    for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
        p->game_swap_va[i] = (i < n_cap) ? gb[i].data : NULL;
    }
    p->swap_buf_count     = n_cap;
    p->swap_set_index     = set_index;
    p->swap_start_index   = start_index;
    p->swap_category      = category;
    p->game_buf0_metadata = gb[0].metadata;
    p->game_buf0_rsv0     = gb[0].reserved0;
    p->game_buf0_rsv1     = gb[0].reserved1;
    memcpy(p->game_attr80, attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
    p->game_attr80_valid  = 1u;
    p->scanout_width      = w;
    p->scanout_height     = h;
    p->scanout_hdr        = hdr;
    p->scanout_tiled      = 1u;
    __atomic_store_n(&p->swap_hdr_confirmed, hdr_conf, __ATOMIC_RELEASE);
    __atomic_store_n(&p->reg_handle, handle, __ATOMIC_RELEASE);
    pacer_build_swap_descs_locked(p, w, h, hdr, 1u);
    __atomic_fetch_add(&p->swap_gen, 1u, __ATOMIC_RELEASE);
    pacer_desc_write_end(p);
    __atomic_store_n(&p->swap_captured, 1u, __ATOMIC_RELEASE);
    if (was_captured) {
        __atomic_fetch_add(&p->stat_swap_reconfigs, 1u, __ATOMIC_RELAXED);
    }
    pacer_log_swap_cap_once(p, "reg2");
}

/* A live registration can invalidate an outstanding early journal candidate. */
static int gy06_live_affects_journal(OptiFlipPacer *p, int32_t handle, int32_t set,
                                      int32_t start, int32_t count) {
    OptiGy06Journal j;
    OptiGy06Entry    event;
    uint32_t         i;
    if (!p->cfg.gy06_journal || !p->cfg.early_swap_data_va) {
        return 1;
    }
    if (gy06_snapshot((const OptiGy06Journal *)(uintptr_t)p->cfg.early_swap_data_va, &j) != 1) {
        return 1;
    }
    memset(&event, 0, sizeof(event));
    event.handle      = handle;
    event.set_index   = set;
    event.start_index = start;
    event.count       = count;
    for (i = 0u; i < j.next; ++i) {
        if (opti_gy06_survives(&j, i) && opti_gy06_affects(&j.entries[i], &event)) {
            return 1;
        }
    }
    return 0;
}

static void gy05_log_reg(OptiFlipPacer *p, int32_t handle, int32_t set_index,
                         int32_t start_index, int32_t count, int32_t rc, const char *action) {
    if (__atomic_fetch_add(&p->gy05_reg_logs, 1u, __ATOMIC_RELAXED) < 24u) {
        opti_core_logf(OPTI_LOG_INFO, "pacer",
                       "GY05 live_reg handle=%d set=%d start=%d count=%d rc=%d action=%s",
                       (int)handle, (int)set_index, (int)start_index, (int)count,
                       (int)rc, action);
    }
}

int32_t opti_flip_pacer_on_register_buffers2(OptiFlipPacer *p,
                                             int32_t        handle,
                                             int32_t        set_index,
                                             int32_t        start_index,
                                             void          *buffers,
                                             int32_t        count,
                                             void          *attr80,
                                             int32_t        category,
                                             void          *option) {
    const OptiVoRegisterBufs2Fn orig_fn =
        (p && p->cfg.orig_reg_bufs_va != 0u)
            ? (OptiVoRegisterBufs2Fn)(uintptr_t)p->cfg.orig_reg_bufs_va
            : (p ? p->ops.vo_register_buffers2 : NULL);

    if (!p) {
        return -1;
    }
    /* Re-entrancy bypass: never re-acquire reg_mutex or clobber swapchain when an internal
     * FG set registration routes back through the GOT hook (zero TLS, PS5-safe). */
    if (buffers != NULL &&
        __atomic_load_n(&p->internal_reg_bufs, __ATOMIC_ACQUIRE) == (uintptr_t)buffers) {
        return (orig_fn && orig_fn != prism5_vo_reg_bufs2_hook)
                   ? orig_fn(handle, set_index, start_index, buffers, count, attr80, category, option)
                   : -1;
    }
    if (handle >= 0) {
        __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
    }

    /* GY exact gameplay pair: only live set 1 / start 2 / count 2 registrations
     * are validated; all other calls are forwarded and overlap invalidates. */
    if (p->cfg.gy05_capture && orig_fn && orig_fn != prism5_vo_reg_bufs2_hook) {
        const int candidate = handle >= 0 && set_index == 1 &&
                              start_index == 2 && count == 2 && buffers && attr80 &&
                              !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE);
        int affects = candidate;
        uint32_t epoch = 0u;
        pacer_reg_lock(p);
        if (!__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) &&
            gy06_live_affects_journal(p, handle, set_index, start_index, count)) {
            __atomic_store_n(&p->gy05_live_seen, 1u, __ATOMIC_RELEASE);
        }
        if (handle >= 0 &&
            (__atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE) == handle ||
             !__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE))) {
            if ((start_index >= 0 && count > 0 && start_index < 4 &&
                 (int64_t)start_index + count > 2) ||
                (__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) &&
                 set_index == p->swap_set_index) ||
                (p->reg_tier == 1u && set_index == p->reg_set_index)) {
                affects = 1;
            }
        }
        if (affects) {
            uint32_t i;
            epoch = ++p->gy05_reg_epoch;
            __atomic_store_n(&p->gy05_live_seen, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->gy05_target_valid, 0u, __ATOMIC_RELEASE);
            __atomic_fetch_add(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);
            if (p->reg_tier != 0u) {
                pacer_unregister_buffers_locked(p, 0, 1);
            } else {
                opti_flip_pacer_clear_swap_fg_blocks(p);
                (void)opti_flip_pacer_drain_gpu(p, 0u);
            }
            __atomic_store_n(&p->swap_captured, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
            __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
            pacer_hfw10_clear_pairs(p);
            p->consec_no_gen_flips     = 0u;
            pacer_reset_fg_diag(p, 1);
            for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
                __atomic_store_n(&p->observed_prev_slot[i], -1, __ATOMIC_RELEASE);
            }
        }
        pacer_reg_unlock(p);
        {
            const int32_t rc = orig_fn(handle, set_index, start_index, buffers, count,
                                       attr80, category, option);
            if (affects) {
                pacer_reg_lock(p);
                if (candidate && rc == 0 && epoch == p->gy05_reg_epoch &&
                    __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE) == 1u) {
                    OptiVideoOutBuffer gb[2];
                    uint8_t            attrs[OPTI_VIDEO_OUT_ATTR_BYTES];
                    uint32_t           w = 0u, h = 0u;
                    uint8_t            hdr = 0u;
                    memcpy(gb, buffers, sizeof(gb));
                    memcpy(attrs, attr80, sizeof(attrs));
                    pacer_resolve_swapchain_dims(gb, count, attrs, &w, &h);
                    if (pacer_gy_validate_buffers(p, handle, gb, attrs, w, h, &hdr)) {
                        __atomic_store_n(&p->swap_unsupported_fmt, 0u, __ATOMIC_RELEASE);
                        pacer_capture_swapchain_locked(p, handle, set_index, start_index, gb, count,
                                                      attrs, category, w, h, hdr, 1u, 0u);
                        __atomic_store_n(&p->gy05_target_valid, 1u, __ATOMIC_RELEASE);
                        opti_core_logf(OPTI_LOG_INFO, "pacer",
                                       "GY08 live gameplay pair accepted hdr=%u", (unsigned)hdr);
                        gy05_log_reg(p, handle, set_index, start_index, count, rc, "candidate_valid");
                    } else {
                        gy05_log_reg(p, handle, set_index, start_index, count, rc, "candidate_rejected");
                    }
                } else {
                    gy05_log_reg(p, handle, set_index, start_index, count, rc, "invalidated_or_failed");
                }
                __atomic_fetch_sub(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);
                pacer_reg_unlock(p);
            } else {
                gy05_log_reg(p, handle, set_index, start_index, count, rc, "forwarded");
            }
            return rc;
        }
    }

    /* Capture or re-capture the game's real post-tonemap + HUD VideoOut swapchain
     * (set 0, first non-zero set, or re-registration of the already-captured set_index). */
    if (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
        orig_fn != NULL && orig_fn != prism5_vo_reg_bufs2_hook &&
        set_index >= 0 && set_index <= 15 &&
        buffers != NULL &&
        count >= 2 && count <= 8 &&
        attr80 != NULL) {
        const OptiVideoOutBuffer *gb       = (const OptiVideoOutBuffer *)buffers;
        uint32_t                  w        = 0u;
        uint32_t                  h        = 0u;
        uint8_t                   hdr      = __atomic_load_n(&p->hint_hdr, __ATOMIC_ACQUIRE);
        uint8_t                   hdr_conf = 0u;
        uint64_t                  attr_fmt = 0u;
        uint32_t                  i;
        uint8_t                   was_captured;
        int                       is_own_fg_set;
        int                       is_target_set;
        int32_t                   rc;

        pacer_reg_lock(p);
        was_captured  = __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE);
        is_own_fg_set = (p->reg_tier == 1u && set_index == p->reg_set_index) ? 1 : 0;
        is_target_set = (!is_own_fg_set &&
                         (set_index == 0 || !was_captured || set_index == p->swap_set_index))
                            ? 1
                            : 0;
        if (!is_target_set) {
            pacer_reg_unlock(p);
            return orig_fn(handle, set_index, start_index, buffers, count, attr80, category, option);
        }

        __atomic_fetch_add(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);

        /* Cleanly drain GPU & tear down any prior FG set before game re-registers
         * swapchain (HDR ON <-> OFF, 4K <-> 1440p, or Rest Mode wake: ZERO VRAM leaks!) */
        if (p->reg_tier == 1u) {
            pacer_unregister_buffers_locked(p, 0, 1);
        } else {
            opti_flip_pacer_clear_swap_fg_blocks(p);
            (void)opti_flip_pacer_drain_gpu(p, 0u);
            if (p->reg_tier == 2u) {
                __atomic_store_n(&p->buffers_registered, 0u, __ATOMIC_SEQ_CST);
                pacer_desc_write_begin(p);
                for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
                    p->gen_bufs[i] = -1;
                }
                __atomic_store_n(&p->gen_buf_count, 0u, __ATOMIC_SEQ_CST);
                pacer_desc_write_end(p);
                pacer_drain_before_passthrough(p);
                pacer_reset_owned_buf_tracking(p);
                __atomic_store_n(&p->gen_ready_buf, -1, __ATOMIC_RELEASE);
                __atomic_store_n(&p->gen_ready_seq, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
                pacer_restore_flip_rate(p);
                pacer_detach_scanout_bufs(p);
                p->reg_tier        = 0u;
                p->reg_set_index   = -1;
                p->reg_start_index = -1;
            }
        }
        __atomic_store_n(&p->prev_game_buf, -1, __ATOMIC_RELEASE);
        __atomic_store_n(&p->fg_presenting_active, 0u, __ATOMIC_RELEASE);
        pacer_hfw10_clear_pairs(p);
        p->consec_no_gen_flips      = 0u;
        pacer_reset_fg_diag(p, 1);
        __atomic_store_n(&p->swap_order_rebuilds, 0u, __ATOMIC_RELAXED);
        for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
            __atomic_store_n(&p->observed_prev_slot[i], -1, __ATOMIC_RELEASE);
            __atomic_store_n(&p->fg_ts_last_start[i], 0u, __ATOMIC_RELAXED);
        }

        /* Pre-RegisterBuffers2 120 Hz negotiation: PS5 VideoOut applies ConfigureOutput(15)
         * cleanly right before swapchain registration (launch / HDR toggle / mode change). */
        if (__atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE) < 100u &&
            !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
            handle >= 0) {
            (void)pacer_try_configure_120hz_once(p, handle, "pre_regbuf2");
        }

        /* Primary strategy: forward unmodified game registration first, then capture & register
         * separate FG set (3/1/2) ONLY after orig_fn succeeds (never corrupt swapchain on failure
         * or allocate while paused in Rest Mode). */
        if (!__atomic_load_n(&p->separate_set_failed, __ATOMIC_ACQUIRE)) {
            pacer_reg_unlock(p);
            rc = orig_fn(handle, set_index, start_index, buffers, count, attr80, category, option);
            pacer_reg_lock(p);
            if (rc == 0) {
                const uint8_t reconf =
                    (was_captured || __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) ? 1u : 0u;
                if (p->reg_tier == 1u) {
                    pacer_unregister_buffers_locked(p, 0, 1);
                }
                {
                    const int is_fp16 = pacer_attr_is_64bpp_fp16(attr80);
                    memcpy(&attr_fmt, (const uint8_t *)attr80 + 0x20u, sizeof(attr_fmt));
                    if (is_fp16) {
                        hdr      = 1u;
                        hdr_conf = 1u;
                        __atomic_store_n(&p->swap_unsupported_fmt, 1u, __ATOMIC_RELEASE);
                    } else {
                        __atomic_store_n(&p->swap_unsupported_fmt, 0u, __ATOMIC_RELEASE);
                        if ((attr_fmt >> 56) == 0x81u) {
                            hdr      = 1u;
                            hdr_conf = 1u;
                        } else if ((attr_fmt >> 56) == 0x80u) {
                            hdr      = 0u;
                            hdr_conf = 1u;
                        }
                    }
                    pacer_resolve_swapchain_dims(gb, count, attr80, &w, &h);
                    pacer_capture_swapchain_locked(p, handle, set_index, start_index, gb, count,
                                                   attr80, category, w, h, hdr, hdr_conf, reconf);
                    if (is_fp16) {
                        __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
                        pacer_set_detail(p, "standby: FP16 swapchain unsupported");
                    } else if (!__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
                               __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
                               !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
                               !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
                               !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) &&
                               !__atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE)) {
                        (void)pacer_register_separate_fg_set(p, handle, p->game_attr80,
                                                             p->swap_category, option, orig_fn);
                    }
                }
            }
            __atomic_fetch_sub(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);
            pacer_reg_unlock(p);
            return rc;
        }

        {
            const int is_fp16 = pacer_attr_is_64bpp_fp16(attr80);
            memcpy(&attr_fmt, (const uint8_t *)attr80 + 0x20u, sizeof(attr_fmt));
            if (is_fp16) {
                hdr      = 1u;
                hdr_conf = 1u;
                __atomic_store_n(&p->swap_unsupported_fmt, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
                pacer_set_detail(p, "standby: FP16 swapchain unsupported");
            } else {
                __atomic_store_n(&p->swap_unsupported_fmt, 0u, __ATOMIC_RELEASE);
                if ((attr_fmt >> 56) == 0x81u) {
                    hdr      = 1u;
                    hdr_conf = 1u;
                } else if ((attr_fmt >> 56) == 0x80u) {
                    hdr      = 0u;
                    hdr_conf = 1u;
                }
            }
            pacer_resolve_swapchain_dims(gb, count, attr80, &w, &h);

            /* Fallback strategy (if separate sets were rejected on this firmware):
             * ride-along append 6 (or 4 / 2 fallback) buffers onto game set using exact attr80! */
            if (!is_fp16 &&
                !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) &&
                pacer_alloc_scanout_bufs(p, w, h) == 0) {
            OptiVideoOutBuffer ext[16];
            uint32_t           try_cnt = 0u;
            int32_t            k;

            if (p->scanout_alloc_count >= OPTI_FLIP_SCANOUT_COUNT &&
                count + (int32_t)OPTI_FLIP_SCANOUT_COUNT <= 16 &&
                start_index + count + (int32_t)OPTI_FLIP_SCANOUT_COUNT <= 16) {
                try_cnt = OPTI_FLIP_SCANOUT_COUNT;
            } else if (p->scanout_alloc_count >= OPTI_FLIP_SCANOUT_4BUF &&
                       count + (int32_t)OPTI_FLIP_SCANOUT_4BUF <= 16 &&
                       start_index + count + (int32_t)OPTI_FLIP_SCANOUT_4BUF <= 16) {
                try_cnt = OPTI_FLIP_SCANOUT_4BUF;
            } else if (p->scanout_alloc_count >= OPTI_FLIP_SCANOUT_MIN &&
                       count + (int32_t)OPTI_FLIP_SCANOUT_MIN <= 16 &&
                       start_index + count + (int32_t)OPTI_FLIP_SCANOUT_MIN <= 16) {
                try_cnt = OPTI_FLIP_SCANOUT_MIN;
            }

            rc = -1;
            while (try_cnt >= OPTI_FLIP_SCANOUT_MIN) {
                for (k = 0; k < count; ++k) {
                    ext[k] = gb[k];
                }
                for (k = 0; k < (int32_t)try_cnt; ++k) {
                    ext[count + k]      = gb[0];
                    ext[count + k].data = p->scanout_va[k];
                }
                __atomic_store_n(&p->internal_reg_bufs, (uintptr_t)ext, __ATOMIC_RELEASE);
                rc = orig_fn(handle, set_index, start_index, ext,
                             count + (int32_t)try_cnt,
                             attr80, category, option);
                __atomic_store_n(&p->internal_reg_bufs, 0u, __ATOMIC_RELEASE);
                if (rc == 0) {
                    if (try_cnt < p->scanout_alloc_count) {
                        pacer_trim_scanout_bufs(p, try_cnt);
                    }
                    pacer_capture_swapchain_locked(p, handle, set_index, start_index, gb, count,
                                                   attr80, category, w, h, hdr, hdr_conf,
                                                   was_captured);
                    __atomic_store_n(&p->reg_handle, handle, __ATOMIC_RELEASE);
                    p->reg_set_index   = set_index;
                    p->reg_start_index = start_index + count;
                    p->reg_tier        = 2u; /* Set-0 ride-along */
                    p->last_reg_rc     = 0;
                    pacer_reset_owned_buf_tracking(p);
                    p->require_gen_ready = 1u;
                    __atomic_store_n(&p->gen_ready_buf, -1, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->gen_ready_seq, 0u, __ATOMIC_RELEASE);
                    pacer_desc_write_begin(p);
                    pacer_build_scanout_descs_locked(p);
                    for (k = 0; k < (int32_t)OPTI_FLIP_MAX_GEN_BUFS; ++k) {
                        p->gen_bufs[k] = (k < (int32_t)try_cnt) ? (start_index + count + k) : -1;
                    }
                    __atomic_store_n(&p->gen_buf_count, try_cnt, __ATOMIC_RELEASE);
                    pacer_desc_write_end(p);
                    __atomic_store_n(&p->format_matched, 1u, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->capture_source, (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->buffers_registered, 1u, __ATOMIC_RELEASE);
                    pacer_publish_presenting_detail(p);
                    __atomic_fetch_sub(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);
                    pacer_reg_unlock(p);
                    return 0;
                }
                if (try_cnt > OPTI_FLIP_SCANOUT_4BUF) {
                    try_cnt = OPTI_FLIP_SCANOUT_4BUF;
                } else if (try_cnt > OPTI_FLIP_SCANOUT_MIN) {
                    try_cnt = OPTI_FLIP_SCANOUT_MIN;
                } else {
                    break;
                }
            }
            p->last_reg_rc = rc;
            pacer_free_scanout_bufs(p);
        }
        }

        pacer_reg_unlock(p);
        rc = orig_fn(handle, set_index, start_index, buffers, count, attr80, category, option);
        pacer_reg_lock(p);
        if (rc == 0) {
            const uint8_t reconf =
                (was_captured || __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) ? 1u : 0u;
            pacer_capture_swapchain_locked(p, handle, set_index, start_index, gb, count,
                                           attr80, category, w, h, hdr, hdr_conf, reconf);
        }
        __atomic_fetch_sub(&p->reconfig_in_progress, 1u, __ATOMIC_SEQ_CST);
        pacer_reg_unlock(p);
        return rc;
    }

    /* Always forward unmodified game registration */
    return (orig_fn && orig_fn != prism5_vo_reg_bufs2_hook)
               ? orig_fn(handle, set_index, start_index, buffers, count, attr80, category, option)
               : -1;
}

int opti_flip_pacer_seed_early_swapchain(OptiFlipPacer           *p,
                                         const OptiEarlySwapData *early) {
    OptiVideoOutBuffer tmp[OPTI_EARLY_SWAP_MAX_BUF];
    OptiEarlySwapData  delayed_a, delayed_b;
    uint32_t           magic;
    int32_t            count;
    uint32_t           n_cap;
    uint32_t           w        = 0u;
    uint32_t           h        = 0u;
    uint8_t            hdr      = 0u;
    uint8_t            hdr_conf = 0u;
    uint64_t           attr_fmt = 0u;
    uint32_t           i;

    if (!p || !early) {
        return -1;
    }
    if (p->cfg.gy05_capture) {
        if (!p->reg_hook_installed ||
            __atomic_load_n(&p->gy05_live_seen, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE)) {
            return -3;
        }
        {
            const uint32_t seen = __atomic_load_n(&early->calls_seen, __ATOMIC_ACQUIRE);
            int32_t current;
            if (seen > 1u) {
                opti_core_logf(OPTI_LOG_WARN, "pacer",
                               "GY05 early candidate invalidated calls=%u", (unsigned)seen);
                return -4;
            }
            if (seen != 1u ||
                __atomic_load_n(&early->magic, __ATOMIC_ACQUIRE) != OPTI_EARLY_SWAP_MAGIC) {
                return -5;
            }
            memcpy(&delayed_a, early, sizeof(delayed_a));
            if (delayed_a.handle < 0 || delayed_a.set_index != 1 ||
                delayed_a.start_index != 2 || delayed_a.buf_count != 2) {
                return -4;
            }
            current = pacer_vo_current_buffer(p, delayed_a.handle);
            if (current < 2 || current >= 4) {
                return -5;
            }
            memset(tmp, 0, sizeof(tmp));
            tmp[0].data = (void *)(uintptr_t)delayed_a.buf_va[0];
            tmp[1].data = (void *)(uintptr_t)delayed_a.buf_va[1];
            if (!pacer_gy_validate_buffers(p, delayed_a.handle, tmp, delayed_a.attr80,
                                           3840u, 2160u, NULL)) {
                opti_core_logf(OPTI_LOG_WARN, "pacer",
                               "GY05 early candidate rejected format/resolution/VMA");
                return -4;
            }
            memcpy(&delayed_b, early, sizeof(delayed_b));
            if (memcmp(&delayed_a, &delayed_b, sizeof(delayed_a)) ||
                __atomic_load_n(&early->calls_seen, __ATOMIC_ACQUIRE) != 1u) {
                return -4;
            }
            early = &delayed_a;
        }
    }
    magic = __atomic_load_n(&early->magic, __ATOMIC_ACQUIRE);
    if (magic != OPTI_EARLY_SWAP_MAGIC) {
        return -1;
    }
    count = early->buf_count;
    if (early->handle < 0 || early->set_index < 0 || early->set_index > 15 ||
        count < 2 || count > (int32_t)OPTI_EARLY_SWAP_MAX_BUF ||
        early->buf_va[0] == 0u || early->buf_va[1] == 0u) {
        return -2;
    }

    memset(tmp, 0, sizeof(tmp));
    for (i = 0u; i < (uint32_t)count; ++i) {
        tmp[i].data      = (void *)(uintptr_t)early->buf_va[i];
        tmp[i].metadata  = (void *)(uintptr_t)early->buf0_metadata;
        tmp[i].reserved0 = (void *)(uintptr_t)early->buf0_rsv0;
        tmp[i].reserved1 = (void *)(uintptr_t)early->buf0_rsv1;
    }

    hdr = __atomic_load_n(&p->hint_hdr, __ATOMIC_ACQUIRE);
    {
        const int is_fp16 = pacer_attr_is_64bpp_fp16(early->attr80);
        memcpy(&attr_fmt, early->attr80 + 0x20u, sizeof(attr_fmt));
        if (is_fp16) {
            hdr      = 1u;
            hdr_conf = 1u;
        } else if ((attr_fmt >> 56) == 0x81u) {
            hdr      = 1u;
            hdr_conf = 1u;
        } else if ((attr_fmt >> 56) == 0x80u) {
            hdr      = 0u;
            hdr_conf = 1u;
        }
        pacer_resolve_swapchain_dims(tmp, count, early->attr80, &w, &h);

        pacer_reg_lock(p);
        if (p->cfg.gy05_capture &&
            (w != 3840u || h != 2160u ||
             __atomic_load_n(&p->gy05_live_seen, __ATOMIC_ACQUIRE) ||
             __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE) ||
             __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE))) {
            pacer_reg_unlock(p);
            return -3;
        }
        n_cap = ((uint32_t)count > OPTI_FLIP_MAX_SWAP_BUFS) ? OPTI_FLIP_MAX_SWAP_BUFS : (uint32_t)count;
        pacer_desc_write_begin(p);
        for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
            p->game_swap_va[i] = (i < n_cap) ? (void *)(uintptr_t)early->buf_va[i] : NULL;
        }
        p->swap_buf_count     = n_cap;
        p->swap_set_index     = early->set_index;
        p->swap_start_index   = early->start_index;
        for (i = 0u; i < OPTI_FLIP_MAX_SWAP_BUFS; ++i) {
            __atomic_store_n(&p->observed_prev_slot[i], -1, __ATOMIC_RELEASE);
        }
        p->swap_category      = early->category;
        p->game_buf0_metadata = (void *)(uintptr_t)early->buf0_metadata;
        p->game_buf0_rsv0     = (void *)(uintptr_t)early->buf0_rsv0;
        p->game_buf0_rsv1     = (void *)(uintptr_t)early->buf0_rsv1;
        memcpy(p->game_attr80, early->attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
        p->game_attr80_valid  = 1u;
        p->scanout_width      = w;
        p->scanout_height     = h;
        p->scanout_hdr        = hdr;
        p->scanout_tiled      = 1u;
        __atomic_store_n(&p->swap_hdr_confirmed, hdr_conf, __ATOMIC_RELEASE);
        __atomic_store_n(&p->swap_unsupported_fmt, is_fp16 ? 1u : 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->reg_handle, early->handle, __ATOMIC_RELEASE);
        __atomic_store_n(&p->last_handle, early->handle, __ATOMIC_RELEASE);
        pacer_build_swap_descs_locked(p, w, h, hdr, 1u);
        __atomic_fetch_add(&p->swap_gen, 1u, __ATOMIC_RELEASE);
        pacer_desc_write_end(p);
        __atomic_store_n(&p->capture_source, (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN, __ATOMIC_RELEASE);
        if (is_fp16) {
            __atomic_store_n(&p->format_matched, 0u, __ATOMIC_RELEASE);
            pacer_set_detail(p, "standby: FP16 swapchain unsupported");
        }
        __atomic_store_n(&p->swap_captured, 1u, __ATOMIC_RELEASE);
        if (p->cfg.gy05_capture) {
            __atomic_store_n(&p->gy05_target_valid, 1u, __ATOMIC_RELEASE);
            opti_core_logf(OPTI_LOG_INFO, "pacer",
                           "GY08 selected early live gameplay set=%d start=%d count=%d hdr=%u",
                           (int)early->set_index, (int)early->start_index, (int)early->buf_count,
                           (unsigned)hdr);
        }
        pacer_log_swap_cap_once(p, "early");
        pacer_reg_unlock(p);
    }
    return 0;
}

int opti_flip_pacer_request_120hz(OptiFlipPacer *p, int enable) {
    int32_t handle;
    uint8_t cur_state;

    if (!p) {
        return -1;
    }
    cur_state = __atomic_load_n(&p->hdmi_120hz_state, __ATOMIC_ACQUIRE);
    if (!enable) {
        p->hdmi_120hz_tried = 0u;
        __atomic_store_n(&p->refresh_remeasure_left, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->refresh_remeasure_at_ns, 0u, __ATOMIC_RELEASE);
        if (cur_state == 1u) {
            if (__atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE) &&
                !p->hdmi_120hz_disable_logged) {
                p->hdmi_120hz_disable_logged = 1u;
                __atomic_store_n(&p->hdmi_120hz_requested, 0u, __ATOMIC_RELEASE);
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                               "force_120hz disabled (restart game to revert HDMI to 60Hz)");
            }
        } else {
            __atomic_store_n(&p->hdmi_120hz_state, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->hdmi_120hz_requested, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->hdmi_120hz_forced, 0u, __ATOMIC_RELEASE);
            p->hdmi_120hz_disable_logged = 0u;
        }
        return 0;
    }
    __atomic_store_n(&p->hdmi_120hz_requested, 1u, __ATOMIC_RELEASE);
    p->hdmi_120hz_disable_logged = 0u;
    if (cur_state == 1u) {
        return 1; /* Already active at 120 Hz */
    }
    if (p->hdmi_120hz_tried) {
        return 0; /* Already attempted on this session */
    }
    handle = __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE);
    if (handle < 0) {
        __atomic_store_n(&p->hdmi_120hz_state, 3u, __ATOMIC_RELEASE); /* Armed, waiting for first flip handle */
        return 0;
    }
    p->hdmi_120hz_tried = 1u;
    return pacer_try_configure_120hz_once(p, handle, "runtime");
}

/* Rate and mode updates must follow the same output as the queued flips. */
static int pacer_other_display(const OptiFlipPacer *p, int32_t handle) {
    const int32_t registered = __atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE);
    return registered >= 0 && registered != handle;
}

int32_t opti_flip_pacer_on_configure_output(OptiFlipPacer *p,
                                            int32_t        handle,
                                            uint32_t       mode,
                                            const void    *a,
                                            const void    *b,
                                            const void    *c) {
    const OptiVoConfigureOutFn orig_fn =
        (p && p->cfg.orig_configure_output_va != 0u)
            ? (OptiVoConfigureOutFn)(uintptr_t)p->cfg.orig_configure_output_va
            : (p ? p->ops.vo_configure_output : NULL);
    const OptiVoIsOutputSuppFn supp_fn =
        (p && p->ops.vo_is_output_supported)
            ? p->ops.vo_is_output_supported
            : ((p && p->cfg.fn_vo_is_output_supp != 0u)
                   ? (OptiVoIsOutputSuppFn)(uintptr_t)p->cfg.fn_vo_is_output_supp
                   : NULL);

    if (!p) {
        return -1;
    }
    if (pacer_other_display(p, handle)) {
        return orig_fn ? orig_fn(handle, mode, a, b, c) : -1;
    }
    int32_t rc = -1;
    __atomic_fetch_add(&p->stat_cfg_output_calls, 1u, __ATOMIC_RELAXED);

    if (__atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE) &&
        mode != 15u && handle >= 0 && orig_fn != NULL) {
        int32_t  sup      = 0;
        uint32_t promoted = 0u;

        /* 1. Try mode 15 preserving the game's exact HDR/VRR option pointers (a, b, c) */
        if (supp_fn != NULL) {
            sup = supp_fn(handle, 15u, a, b, c);
            if (sup > 0) {
                rc = orig_fn(handle, 15u, a, b, c);
                if (rc >= 0) {
                    promoted = 1u;
                }
            }
            /* 2. If non-NULL option pointers were rejected with mode 15, retry (15, NULL, NULL, NULL) */
            if (!promoted && (a != NULL || b != NULL || c != NULL)) {
                const int32_t sup2 = supp_fn(handle, 15u, NULL, NULL, NULL);
                if (sup2 > 0) {
                    const int32_t rc2 = orig_fn(handle, 15u, NULL, NULL, NULL);
                    sup               = sup2;
                    rc                = rc2;
                    if (rc2 >= 0) {
                        promoted = 2u;
                    }
                }
            }
        }
        if (promoted != 0u) {
            if (pacer_other_display(p, handle)) return rc;
            __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
            __atomic_store_n(&p->game_last_cfg_mode, mode, __ATOMIC_RELEASE);
            __atomic_store_n(&p->hdmi_120hz_forced, 1u, __ATOMIC_RELEASE);
            pacer_on_120hz_configured(p);
            if (__atomic_exchange_n(&p->cfg_hook_logged, 1u, __ATOMIC_ACQ_REL) == 0u) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                               "vo_configure_output: h=%d game_mode=%u opt=%u/%u/%u -> promoted=%u sup=%d rc=0x%08x",
                               (int)handle, (unsigned)mode,
                               a ? 1u : 0u, b ? 1u : 0u, c ? 1u : 0u,
                               (unsigned)promoted, (int)sup, (unsigned)rc);
            }
            return rc;
        }
        /* Fail-closed: transparently forward the game's original ConfigureOutput call */
        rc = orig_fn(handle, mode, a, b, c);
        if (__atomic_exchange_n(&p->cfg_hook_logged, 1u, __ATOMIC_ACQ_REL) == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "pacer",
                           "vo_configure_output: h=%d game_mode=%u opt=%u/%u/%u -> promoted=0 sup=%d rc=0x%08x",
                           (int)handle, (unsigned)mode,
                           a ? 1u : 0u, b ? 1u : 0u, c ? 1u : 0u,
                           (int)sup, (unsigned)rc);
        }
    } else {
        rc = orig_fn ? orig_fn(handle, mode, a, b, c) : -1;
    }
    if (rc >= 0 && handle >= 0 && !pacer_other_display(p, handle)) {
        __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
        __atomic_store_n(&p->game_last_cfg_mode, mode, __ATOMIC_RELEASE);
        __atomic_store_n(&p->hdmi_120hz_forced, 0u, __ATOMIC_RELEASE);
    }
    return rc;
}

int32_t opti_flip_pacer_on_set_flip_rate(OptiFlipPacer *p,
                                         int32_t        handle,
                                         int32_t        rate) {
    const OptiVoSetFlipRateFn orig_fn =
        (p && p->cfg.orig_set_flip_rate_va != 0u)
            ? (OptiVoSetFlipRateFn)(uintptr_t)p->cfg.orig_set_flip_rate_va
            : (p ? p->ops.vo_set_flip_rate : NULL);
    int32_t safe_rate = rate;

    if (!p) {
        return 0;
    }
    if (pacer_other_display(p, handle)) {
        return orig_fn ? orig_fn(handle, rate) : 0;
    }
    if (handle >= 0) {
        __atomic_store_n(&p->last_handle, handle, __ATOMIC_RELEASE);
    }

    /* Preserve game's raw requested rate before 120 Hz crash clamping so pacer knows true
     * base cadence (e.g. SetFlipRate(3) = 30 FPS on 120 Hz -> 33.37 ms period!) */
    __atomic_store_n(&p->game_raw_flip_rate, (rate < 0) ? 0 : rate, __ATOMIC_RELEASE);

    /* 120 Hz crash guard: only clamp rate >= 3 when FG or 120 Hz override is active;
     * leave game SetFlipRate calls completely unmodified in pure passthrough! */
    if (__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->hdmi_120hz_requested, __ATOMIC_ACQUIRE)) {
        if (safe_rate > 2) {
            safe_rate = 1;
            __atomic_fetch_add(&p->stat_flip_rate_clamps, 1u, __ATOMIC_RELAXED);
        } else if (safe_rate < 0) {
            safe_rate = 0;
        }
    }
    __atomic_store_n(&p->game_flip_rate, (safe_rate < 0) ? 0 : safe_rate, __ATOMIC_RELEASE);

    /* While FG is actively presenting, keep flip rate unlocked (0) so the game cannot re-lock 30 Hz */
    if (__atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        safe_rate = 0;
    }

    return orig_fn ? orig_fn(handle, safe_rate) : 0;
}

/* Exact-HFW x2 VideoOut pair-queue view (R8 section 3, using the HFW10
 * per-game-frame queue model). The game paces on pending flip depth and the
 * time of the last shown flip. With two flips (generated + real) per game
 * frame it sees twice the queue depth. Report pending game frames, complete
 * once the generated frame is on screen, and move the reported TSC flip time
 * back by the generated-frame display offset + 2.5 ms FG cost. The pacer's own
 * ops.vo_get_flip_status calls stay raw because they bypass this GOT hook. */
static int pacer_hfw_pair_view_active(const OptiFlipPacer *p, int32_t handle) {
    if (!p || !p->cfg.hfw_base || handle < 0) {
        return 0;
    }
    if (pacer_other_display(p, handle)) {
        return 0;
    }
    if (__atomic_load_n(&p->reg_handle, __ATOMIC_ACQUIRE) < 0 &&
        __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE) != handle) {
        return 0;
    }
    if (!__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->stop_flag, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    if (__atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE) !=
        (uint32_t)OPTI_FG_MULT_X2) {
        return 0;
    }
    /* Only a real generated+real pair enables the pair view. hfw10.subm tracks
     * the latest frame whose first flip was actually submitted; paired_seq
     * equals it only when that flip was generated (paired_seq is set before
     * subm, so a native-only frame or worker-side skip never matches). Unlike
     * swap_fg_ready this survives LSFG retire while the submitted pair is
     * still pending in VideoOut. Warmup, menu bypass, skip/fallback, OOM or a
     * pending generator switch must return raw status. */
    {
        const uint64_t subm = __atomic_load_n(&p->hfw10.subm, __ATOMIC_ACQUIRE);
        const uint64_t paired = __atomic_load_n(&p->hfw10.paired_seq, __ATOMIC_ACQUIRE);
        if (subm == 0u || paired != subm) {
            return 0;
        }
    }
    if (__atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) ==
            (uint32_t)OPTI_FG_OFF ||
        !__atomic_load_n(&p->fg_presenting_active, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    return 1;
}

int32_t opti_flip_pacer_on_get_flip_status(OptiFlipPacer *p,
                                          int32_t        handle,
                                          uint64_t       status[16]) {
    const OptiVoGetFlipStatusFn orig_fn =
        (p && p->hfw10.orig_va != 0u)
            ? (OptiVoGetFlipStatusFn)(uintptr_t)p->hfw10.orig_va
            : (p ? p->ops.vo_get_flip_status : NULL);
    const uint64_t flips = p ? __atomic_load_n(&p->vo_flips_submitted, __ATOMIC_ACQUIRE) : 0u;
    int32_t        rc;

    if (!orig_fn) {
        return -1;
    }
    rc = orig_fn(handle, status);
    if (rc != 0 || !status || !p) {
        return rc;
    }
    if (!p->cfg.hfw_base) {
        return rc;
    }
    __atomic_fetch_add(&p->hfw10.calls, 1u, __ATOMIC_RELAXED);
    if (!pacer_hfw_pair_view_active(p, handle)) {
        return rc;
    }
    {
        const uint32_t raw = (uint32_t)(status[6] >> 32);
        uint32_t       after = 0u;
        const int32_t  frames = opti_hfw10_pending(
            &p->hfw10, __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE),
            __atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE), flips, raw, &after);
        /* Not paired yet (subm == 0): leave raw pending untouched, including
         * raw pending=1, so it can never become a false 0. */
        if (frames < 0) {
            return rc;
        }
        if ((uint32_t)frames != raw || after != 0u) {
            __atomic_fetch_add(&p->hfw10.adjusted, 1u, __ATOMIC_RELAXED);
        }
        status[6] = (status[6] & UINT64_C(0xFFFFFFFF)) |
                    ((uint64_t)(uint32_t)frames << 32);
        {
            const uint64_t vb = __atomic_load_n(&p->vblank_ns, __ATOMIC_RELAXED);
            const uint64_t hz = p->cfg.tsc_hz ? p->cfg.tsc_hz : OPTI_PACER_DEFAULT_TSC_HZ;
            const uint64_t us = (uint64_t)after *
                                    (vb ? vb : OPTI_PACER_VBLANK_60_NS) / 1000u +
                                UINT64_C(2500);
            const uint64_t back = us * (hz / 1000u) / 1000u;
            if (status[5] > back) {
                status[5] -= back;
            }
            __atomic_store_n(&p->hfw10.flip_time, status[5], __ATOMIC_RELAXED);
        }
    }
    return rc;
}

void opti_flip_pacer_get_stats(const OptiFlipPacer *p, OptiFlipPacerStats *out) {
    int wukong_idle = 0;
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!p) {
        return;
    }
    out->state                   = __atomic_load_n(&p->state, __ATOMIC_ACQUIRE);
    out->hook_installed          = (uint8_t)((p->hook_installed || p->alt_vo_hook_installed) ? 1u : 0u);
    out->reg_hook_installed      = p->reg_hook_installed;
    out->set_rate_hook_installed = p->set_rate_hook_installed;
    out->get_status_hook_installed = p->hfw10.installed;
    out->hdmi_120hz_state        = __atomic_load_n(&p->hdmi_120hz_state, __ATOMIC_ACQUIRE);
    out->active                  = (uint8_t)(opti_flip_pacer_is_active(p) ? 1u : 0u);
    out->flip_is_agc_dcb         = p->cfg.flip_is_agc_dcb;
    out->flip_rate_unlocked      = __atomic_load_n(&p->flip_rate_unlocked, __ATOMIC_ACQUIRE);
    out->buffers_registered      = __atomic_load_n(&p->buffers_registered, __ATOMIC_ACQUIRE);
    out->reg_tier                = p->reg_tier;
    pacer_snapshot_scanout_meta(p, &out->scanout_width, &out->scanout_height,
                                &out->scanout_hdr, &out->swap_buf_count);
    out->capture_source          = __atomic_load_n(&p->capture_source, __ATOMIC_ACQUIRE);
    out->format_matched          = __atomic_load_n(&p->format_matched, __ATOMIC_ACQUIRE);
    out->swap_captured           = __atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE);
    out->swap_fg_ready           = __atomic_load_n(&p->swap_fg_ready, __ATOMIC_ACQUIRE);
    out->menu_bypass_active      = __atomic_load_n(&p->menu_bypass_active, __ATOMIC_ACQUIRE);
    out->last_handle             = __atomic_load_n(&p->last_handle, __ATOMIC_ACQUIRE);
    out->last_reg_rc             = p->last_reg_rc;
    out->refresh_hz              = __atomic_load_n(&p->refresh_hz, __ATOMIC_ACQUIRE);
    out->swap_reconfigs          = __atomic_load_n(&p->stat_swap_reconfigs, __ATOMIC_RELAXED);
    out->fg_ts_samples           = __atomic_load_n(&p->stat_fg_ts_samples, __ATOMIC_RELAXED);
    {
        const int      paused       = (__atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) != 0);
        const int      live         = (__atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) != 0 &&
                                       !paused &&
                                       __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) == 0 &&
                                       __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) == 0);
        const uint64_t last_fps_ns  = __atomic_load_n(&p->stat_fps_last_ns, __ATOMIC_ACQUIRE);
        const uint64_t last_hook_ns = __atomic_load_n(&p->stat_hook_fps_last_ns, __ATOMIC_ACQUIRE);
        const uint64_t now_ns       = (last_fps_ns > 0u || last_hook_ns > 0u) ? pacer_now_ns(p) : 0u;
        const int      stale        = (last_fps_ns > 0u && now_ns >= last_fps_ns &&
                                       (now_ns - last_fps_ns) > UINT64_C(1500000000));
        const int      hook_stale   = (last_hook_ns == 0u ||
                                       (now_ns >= last_hook_ns &&
                                        (now_ns - last_hook_ns) > UINT64_C(1500000000)));
        uint32_t       real_mfps    = 0u;

        wukong_idle = p->cfg.wukong_base && live && stale && hook_stale &&
                       last_hook_ns != 0u && out->buffers_registered &&
                       __atomic_load_n(&p->swap_fg_built_mode, __ATOMIC_ACQUIRE) == OPTI_FG_FSR3 &&
                       __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE) == OPTI_FG_MULT_X2;
        if (live && !stale) {
            out->fg_gpu_ms     = (float)__atomic_load_n(&p->fg_gpu_ns_ema, __ATOMIC_ACQUIRE) / 1000000.0f;
            out->generated_fps = (float)__atomic_load_n(&p->stat_gen_mfps, __ATOMIC_ACQUIRE) / 1000.0f;
            real_mfps          = __atomic_load_n(&p->stat_real_mfps, __ATOMIC_ACQUIRE);
        } else {
            out->fg_gpu_ms     = 0.0f;
            out->generated_fps = 0.0f;
        }
        if (real_mfps == 0u && !paused && !hook_stale) {
            real_mfps = __atomic_load_n(&p->stat_hook_real_mfps, __ATOMIC_ACQUIRE);
        }
        out->pacer_real_fps = (float)real_mfps / 1000.0f;
    }
    out->hooks_seen              = __atomic_load_n(&p->stat_hooks_seen, __ATOMIC_RELAXED);
    out->acb_flips_seen          = __atomic_load_n(&p->stat_acb_flips_seen, __ATOMIC_RELAXED);
    out->passthrough_flips       = __atomic_load_n(&p->stat_passthrough, __ATOMIC_RELAXED);
    out->real_flips_presented    = __atomic_load_n(&p->stat_real_presented, __ATOMIC_RELAXED);
    out->fg_flips_presented      = __atomic_load_n(&p->stat_fg_presented, __ATOMIC_RELAXED);
    out->queue_full_retries      = __atomic_load_n(&p->stat_queue_full_retries, __ATOMIC_RELAXED);
    out->backpressure_waits      = __atomic_load_n(&p->stat_bp_waits, __ATOMIC_RELAXED);
    out->lag_auto_pauses         = __atomic_load_n(&p->stat_lag_pauses, __ATOMIC_RELAXED);
    out->label_timeouts          = __atomic_load_n(&p->stat_label_timeouts, __ATOMIC_RELAXED);
    out->flip_rate_clamps        = __atomic_load_n(&p->stat_flip_rate_clamps, __ATOMIC_RELAXED);
    out->flip_fg_injected        = __atomic_load_n(&p->stat_flip_fg_injected, __ATOMIC_RELAXED);
    out->flip_mode_clamps        = __atomic_load_n(&p->stat_flip_mode_clamps, __ATOMIC_RELAXED);
    out->busy_buf_waits          = __atomic_load_n(&p->stat_busy_buf_waits, __ATOMIC_RELAXED);
    out->pace_sleeps             = __atomic_load_n(&p->stat_pace_sleeps, __ATOMIC_RELAXED);
    out->menu_bypasses           = __atomic_load_n(&p->stat_menu_bypasses, __ATOMIC_RELAXED);
    pacer_read_detail(p, out->detail);
    /* Only adjust this snapshot. Never pause or reset a live queue on a cutscene. */
    if (wukong_idle && out->fg_flips_presented &&
        memcmp(out->detail, "presenting ", 11u) == 0) {
        static const char waiting[] = "waiting: no recent game or FG flips";
        memset(out->detail, 0, sizeof(out->detail));
        memcpy(out->detail, waiting, sizeof(waiting));
    }
}

int opti_flip_pacer_is_active(const OptiFlipPacer *p) {
    if (!p) {
        return 0;
    }
    return ((p->hook_installed != 0u || p->alt_vo_hook_installed != 0u) &&
            __atomic_load_n(&p->enabled, __ATOMIC_ACQUIRE) != 0 &&
            __atomic_load_n(&p->paused, __ATOMIC_ACQUIRE) == 0 &&
            __atomic_load_n(&p->lag_paused, __ATOMIC_ACQUIRE) == 0 &&
            __atomic_load_n(&p->gpu_fault_paused, __ATOMIC_ACQUIRE) == 0 &&
            __atomic_load_n(&p->small_dcb_standby, __ATOMIC_ACQUIRE) == 0u)
               ? 1
               : 0;
}

int opti_flip_pacer_on_submit_dcb_rt(void     *user,
                                     uint64_t  dcb_va,
                                     uint32_t  dcb_words,
                                     uint64_t *append_va_out,
                                     uint32_t *append_words_out) {
    OptiFlipPacer *p = (OptiFlipPacer *)user;
    uint8_t        st;
    uint64_t       dcb_end;

    if (!p) {
        return 0;
    }
    /* Error signal from SubmitDcb / SubmitMultiDcbs append call: fail closed permanently */
    if (dcb_words == 0u && !append_va_out && !append_words_out) {
        /* Failed submission cannot signal its label. Roll back only that
         * slot's reservation, never a later submission or the GPU counter. */
        for (uint32_t i = 0; dcb_va && i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
            if ((uint64_t)(uintptr_t)p->vo_submit_va[i] != dcb_va) continue;
            const uint64_t pair = __atomic_load_n(&p->rt_label_pair[i], __ATOMIC_ACQUIRE);
            uint32_t rejected = (uint32_t)pair;
            if (rejected) {
                __atomic_store_n(&p->rt_rejected_label, rejected, __ATOMIC_RELEASE);
                (void)__atomic_compare_exchange_n(&p->last_fg_gpu_label, &rejected,
                    (uint32_t)(pair >> 32), 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
                rejected = (uint32_t)pair;
                (void)__atomic_compare_exchange_n(&p->vo_submit_slot_lbl[i], &rejected,
                                                  0u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            }
            break;
        }
        __atomic_store_n(&p->rt_append_match_va, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->rt_append_state, 3u, __ATOMIC_RELEASE);
        __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    if (!__atomic_load_n(&p->rt_append_active, __ATOMIC_ACQUIRE)) {
        return -1;
    }
    if (dcb_va == 0u || dcb_words == 0u || dcb_words > (1u << 20)) {
        return 0;
    }
    dcb_end = dcb_va + (uint64_t)dcb_words * 4ull;
    if (dcb_end < dcb_va) {
        return 0;
    }
    st = __atomic_load_n(&p->rt_append_state, __ATOMIC_ACQUIRE);
    if (st == 1u) {
        const uint64_t probe_va = __atomic_load_n(&p->rt_append_probe_va, __ATOMIC_ACQUIRE);
        if (probe_va == 0u) {
            return -1;
        }
        if (probe_va >= dcb_va && probe_va < dcb_end) {
            if ((p->cfg.pbz_base || p->cfg.pbz_pro) &&
                (__atomic_load_n(&p->pbz_probe_generation, __ATOMIC_ACQUIRE) !=
                     __atomic_load_n(&p->swap_gen, __ATOMIC_ACQUIRE) ||
                 __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE))) {
                return -1;
            }
            __atomic_store_n(&p->rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->rt_append_state, 2u, __ATOMIC_RELEASE);
            __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
            return -1;
        }
        return 0;
    }
    if (st == 2u) {
        uint64_t match_va;
        if (!append_va_out || !append_words_out) {
            return -1;
        }
        match_va = __atomic_load_n(&p->rt_append_match_va, __ATOMIC_ACQUIRE);
        if (match_va == 0u) {
            return -1;
        }
        if (match_va >= dcb_va && match_va < dcb_end) {
            const uint64_t ib_va = __atomic_load_n(&p->rt_append_ib_va, __ATOMIC_ACQUIRE);
            const uint32_t ib_w  = __atomic_load_n(&p->rt_append_ib_words, __ATOMIC_ACQUIRE);
            if (__atomic_compare_exchange_n(&p->rt_append_match_va, &match_va, 0u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                __atomic_store_n(&p->rt_append_active, 0u, __ATOMIC_RELEASE);
                if (ib_va != 0u && ib_w > 0u) {
                    *append_va_out    = ib_va;
                    *append_words_out = ib_w;
                    return 1;
                }
                return -1;
            }
        }
        return 0;
    }
    return -1;
}
