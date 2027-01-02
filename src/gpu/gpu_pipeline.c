/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx fsr4_f4.inc worker-ring architecture)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Worker-ring inline GPU upscaler & optional Frame Generation pipeline engine.
 *
 * THREADING & HARDWARE SAFETY CONTRACT:
 *  - Render thread (opti_gpu_on_frame_before / opti_gpu_on_frame_after):
 *      STRICTLY LOCK-FREE, ZERO-ALLOC, ZERO-SYSCALL, ZERO-BLOCKING!
 *      Uses atomic inflight reference counting + seqlock config/input exchange +
 *      pre-recorded 8-slot PM4 ring matching by raw 8-dword T# descriptors.
 *  - Background worker (opti_gpu_worker_tick):
 *      Always drains render inflight == 0 BEFORE switching/freeing either the
 *      upscaler OR the Frame Generation backend (zero UAF race).
 *      Never overwrites a ring slot while OPTI_SLOT_IN_USE.
 *  - PS5 GPU memory safety (__PROSPERO__):
 *      All RELEASE_MEM / WAIT_REG_MEM64 fences and timestamps target an explicit
 *      GPU-mapped Direct Memory page (sceKernelAllocateDirectMemory +
 *      sceKernelMapDirectMemory), NEVER unmapped CPU heap! If GPU-visible sync
 *      memory cannot be allocated on PS5, block building refuses cleanly.
 *  - Rest-mode safety:
 *      opti_gpu_pipeline_pause() atomically sets paused = 1 and drains inflight
 *      so zero GPU work is inserted while PS5 enters/remains in Rest Mode.
 */

#include "gpu_internal.h"
#include "flip_pacer.h"
#include "ps5vk/ps5vk_opti.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __PROSPERO__
extern int64_t   sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t   sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t *) __attribute__((weak));
extern int32_t   sceKernelMapDirectMemory(void **, size_t, int, int, int64_t, size_t) __attribute__((weak));
extern int32_t   sceKernelMunmap(void *, size_t) __attribute__((weak));
extern int32_t   sceKernelReleaseDirectMemory(int64_t, size_t) __attribute__((weak));
extern int       sceKernelQueryMemoryProtection(void *, void **, void **, int *) __attribute__((weak));
extern uint32_t *sceAgcCbNop(void *cb, uint32_t num_dwords) __attribute__((weak));
extern uint64_t  sceKernelGetTscFrequency(void) __attribute__((weak));
#endif

/* Layout inside the 16 KiB GPU-visible sync page (matches ps5-vicefx label page) */
#define OPTI_SYNC_PAGE_BYTES     16384u
#define OPTI_SYNC_OFF_FENCE      0x1000u
#define OPTI_SYNC_OFF_TAIL_FENCE 0x1020u /* Dedicated EOP/CS_DONE tail fence (GPU UAF guard) */
#define OPTI_SYNC_OFF_MARKER     0x1040u
#define OPTI_SYNC_OFF_LABEL      0x1080u /* 32-bit bottom-of-pipe Flip Pacer label */
#define OPTI_SYNC_OFF_TS_HD      0x1100u /* 16 * 8 bytes (0x1100..0x117F) */
#define OPTI_SYNC_OFF_TS_TL      0x1200u /* 16 * 8 bytes (0x1200..0x127F) */
#define OPTI_SYNC_OFF_SLOT_FENCE   0x1300u /* 16 * 8 bytes: private monotonic barrier fence per ring slot */
#define OPTI_SYNC_OFF_SPLICE_FENCE 0x1400u /* 8 bytes: monotonic closing barrier for sealed-DCB IB splice */
#define OPTI_DEFAULT_TSC_HZ        UINT64_C(1596300119)

_Static_assert(OPTI_SYNC_OFF_TS_HD + OPTI_GPU_RING_SLOTS * 8u <= OPTI_SYNC_OFF_TS_TL,
               "OPTI_SYNC_OFF_TS_HD overlaps OPTI_SYNC_OFF_TS_TL");
_Static_assert(OPTI_SYNC_OFF_TS_TL + OPTI_GPU_RING_SLOTS * 8u <= OPTI_SYNC_OFF_SLOT_FENCE,
               "OPTI_SYNC_OFF_TS_TL overlaps OPTI_SYNC_OFF_SLOT_FENCE");
_Static_assert(OPTI_SYNC_OFF_SLOT_FENCE + OPTI_GPU_RING_SLOTS * 8u <= OPTI_SYNC_OFF_SPLICE_FENCE,
               "OPTI_SYNC_OFF_SLOT_FENCE overlaps OPTI_SYNC_OFF_SPLICE_FENCE");
_Static_assert(OPTI_SYNC_OFF_SPLICE_FENCE + 8u <= OPTI_SYNC_PAGE_BYTES,
               "OPTI_SYNC_OFF_SPLICE_FENCE overflows OPTI_SYNC_PAGE_BYTES");

#ifndef __PROSPERO__
/* Host unit-test BSS backing for 16 x 64 KiB sealed-DCB splice IB ring (zero leaks, zero stack bloat) */
static uint32_t g_host_splice_ib[OPTI_GPU_RING_SLOTS * OPTI_SPLICE_IB_SLOT_WORDS];
#else
/* Hardware Invariant B8 one-shot worker-thread log flags (never syscall on hot render thread) */
static uint32_t g_b8_refused_seen   = 0u;
static uint32_t g_b8_refused_logged = 0u;
#endif

/* Bounded tail-fence drain tracker: unblocks worker_tick after consecutive timeouts when
 * gpu_tail_fence_mem stops advancing (e.g. unexecuted / discarded DCB submission). */
static const OptiGpuPipeline *g_drain_zero_pipe     = NULL;
static uint32_t               g_drain_zero_timeouts = 0u;
static uint32_t               g_drain_stuck_cur     = 0u;
static uint32_t               g_drain_stuck_target  = 0u;
static uint8_t                g_drain_zero_logged   = 0u;

#ifdef __PROSPERO__
static int gpu_dmem_alloc_high_first(size_t   sz,
                                     size_t   align,
                                     int64_t *phys_out,
                                     void   **va_out) {
    static const int k_types[2] = { 0, 12 };
    int64_t          total;
    int64_t          starts[3];
    uint32_t         n_starts = 0u;
    uint32_t         si;
    size_t           ti;

    if (!phys_out || !va_out || sz == 0u ||
        !sceKernelGetDirectMemorySize || !sceKernelAllocateDirectMemory ||
        !sceKernelMapDirectMemory) {
        return -1;
    }
    *phys_out = -1;
    *va_out   = NULL;
    total     = sceKernelGetDirectMemorySize();
    if (total <= 0) {
        return -1;
    }
    if (total > (int64_t)(UINT64_C(512) << 20)) {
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
        for (ti = 0u; ti < 2u; ++ti) {
            int64_t phys = -1;
            void   *addr = NULL;
            /* Prot 0x33 = CPU R/W (0x03) | GPU R/W (0x30) */
            if (sceKernelAllocateDirectMemory(starts[si], total, sz,
                                              align, k_types[ti], &phys) == 0) {
                if (sceKernelMapDirectMemory(&addr, sz, 0x33, 0,
                                             phys, align) == 0 && addr) {
                    memset(addr, 0, sz);
                    opti_ps5vk_flush_cache(addr, sz);
                    *phys_out = phys;
                    *va_out   = addr;
                    return 0;
                } else if (sceKernelReleaseDirectMemory) {
                    (void)sceKernelReleaseDirectMemory(phys, sz);
                }
            }
        }
    }
    return -1;
}
#endif

static void sync_page_alloc(OptiGpuPipeline *pipe) {
    pipe->gpu_sync_page      = NULL;
    pipe->gpu_sync_dmem_phys = -1;
    pipe->gpu_sync_size      = 0u;
    pipe->gpu_sync_mapped    = 0u;

#ifdef __PROSPERO__
    {
        int64_t phys = -1;
        void   *addr = NULL;
        /* Prefer WB_ONION (type=0) in high reserved DMEM band to avoid display-pool EAGAIN
         * and keep game low-DMEM pools untouched under early diet; fallback type=12 / start=0. */
        if (gpu_dmem_alloc_high_first(OPTI_SYNC_PAGE_BYTES, OPTI_SYNC_PAGE_BYTES,
                                      &phys, &addr) == 0) {
            pipe->gpu_sync_page      = addr;
            pipe->gpu_sync_dmem_phys = phys;
            pipe->gpu_sync_size      = OPTI_SYNC_PAGE_BYTES;
            pipe->gpu_sync_mapped    = 1u;
        }
    }
#else
    /* Host unit tests use the in-struct scratch fields directly */
    pipe->gpu_sync_mapped = 1u;
#endif
}

static void sync_page_free(OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    if (pipe->gpu_sync_page && sceKernelMunmap) {
        (void)sceKernelMunmap(pipe->gpu_sync_page, pipe->gpu_sync_size);
    }
    if (pipe->gpu_sync_dmem_phys >= 0 && sceKernelReleaseDirectMemory) {
        (void)sceKernelReleaseDirectMemory(pipe->gpu_sync_dmem_phys, pipe->gpu_sync_size);
    }
#endif
    pipe->gpu_sync_page      = NULL;
    pipe->gpu_sync_dmem_phys = -1;
    pipe->gpu_sync_size      = 0u;
    pipe->gpu_sync_mapped    = 0u;
}

static void splice_ib_alloc(OptiGpuPipeline *pipe) {
    pipe->splice_ib_base      = NULL;
    pipe->splice_ib_dmem_phys = -1;
    pipe->splice_ib_size      = 0u;
    pipe->splice_ib_mapped    = 0u;

#ifdef __PROSPERO__
    /* Allocate 1 MiB (16 x 64 KiB) GPU-mapped WB_ONION Direct Memory ring for B8-safe
     * standalone top-level IB1 submissions via sceAgcDriverSubmitDcb / SubmitMultiDcbs.
     * Prefer WB_ONION (type=0) in high reserved DMEM band; fallback type=12 / start=0. */
    {
        int64_t phys = -1;
        void   *addr = NULL;
        if (gpu_dmem_alloc_high_first(OPTI_SPLICE_IB_TOTAL_BYTES, 0x10000u,
                                      &phys, &addr) == 0) {
            pipe->splice_ib_base      = (uint32_t *)addr;
            pipe->splice_ib_dmem_phys = phys;
            pipe->splice_ib_size      = OPTI_SPLICE_IB_TOTAL_BYTES;
            pipe->splice_ib_mapped    = 1u;
        }
    }
#else
    memset(g_host_splice_ib, 0, sizeof(g_host_splice_ib));
    pipe->splice_ib_base   = g_host_splice_ib;
    pipe->splice_ib_size   = sizeof(g_host_splice_ib);
    pipe->splice_ib_mapped = 1u;
#endif
}

static void splice_ib_free(OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    if (pipe->splice_ib_base && sceKernelMunmap) {
        (void)sceKernelMunmap(pipe->splice_ib_base, pipe->splice_ib_size);
    }
    if (pipe->splice_ib_dmem_phys >= 0 && sceKernelReleaseDirectMemory) {
        (void)sceKernelReleaseDirectMemory(pipe->splice_ib_dmem_phys, pipe->splice_ib_size);
    }
#endif
    pipe->splice_ib_base      = NULL;
    pipe->splice_ib_dmem_phys = -1;
    pipe->splice_ib_size      = 0u;
    pipe->splice_ib_mapped    = 0u;
}

static uint64_t sync_splice_fence_va(const OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    if (!pipe || !pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page + OPTI_SYNC_OFF_SPLICE_FENCE);
#else
    return pipe ? (uint64_t)(uintptr_t)&pipe->gpu_splice_fence_mem : 0u;
#endif
}

#ifndef __PROSPERO__
static uint32_t splice_pkt_writable_dwords(const uint32_t *pkt, uint32_t max_dwords) {
    if (!pkt || max_dwords == 0u || (((uintptr_t)pkt) & 3u) != 0u) {
        return 0u;
    }
    return max_dwords;
}
#endif

static uint64_t sync_fence_va(const OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    if (!pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page + OPTI_SYNC_OFF_FENCE);
#else
    return (uint64_t)(uintptr_t)&pipe->gpu_fence_mem;
#endif
}

static uint64_t sync_slot_fence_va(const OptiGpuPipeline *pipe, uint32_t slot) {
    const uint32_t s = slot % OPTI_GPU_RING_SLOTS;
#ifdef __PROSPERO__
    if (!pipe || !pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page +
                                 OPTI_SYNC_OFF_SLOT_FENCE + (size_t)s * 8u);
#else
    return pipe ? (uint64_t)(uintptr_t)&pipe->gpu_slot_fence_mem[s] : 0u;
#endif
}

static uint64_t sync_tail_fence_va(const OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    if (!pipe || !pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page + OPTI_SYNC_OFF_TAIL_FENCE);
#else
    return pipe ? (uint64_t)(uintptr_t)&pipe->gpu_tail_fence_mem : 0u;
#endif
}

static uint32_t read_tail_fence_value(const OptiGpuPipeline *pipe) {
    const uint64_t va = sync_tail_fence_va(pipe);
    if (va == 0u) {
        return 0u;
    }
#ifdef __PROSPERO__
    opti_ps5vk_flush_cache((const void *)(uintptr_t)va, sizeof(uint64_t));
#endif
    return *(const volatile uint32_t *)(uintptr_t)va;
}

static void pipe_sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

static uint64_t sync_ts_head_va(const OptiGpuPipeline *pipe, uint32_t slot) {
#ifdef __PROSPERO__
    if (!pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page +
                                 OPTI_SYNC_OFF_TS_HD + (size_t)slot * 8u);
#else
    return (uint64_t)(uintptr_t)&pipe->gpu_ts_head[slot];
#endif
}

static uint64_t sync_ts_tail_va(const OptiGpuPipeline *pipe, uint32_t slot) {
#ifdef __PROSPERO__
    if (!pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page +
                                 OPTI_SYNC_OFF_TS_TL + (size_t)slot * 8u);
#else
    return (uint64_t)(uintptr_t)&pipe->gpu_ts_tail[slot];
#endif
}

static uint64_t read_ts_value(const OptiGpuPipeline *pipe, uint32_t slot, int tail) {
#ifdef __PROSPERO__
    const uint64_t va = tail ? sync_ts_tail_va(pipe, slot) : sync_ts_head_va(pipe, slot);
    if (va == 0u) {
        return 0u;
    }
    /* Invalidate/flush CPU cacheline BEFORE reading GPU-written 100 MHz timestamp */
    opti_ps5vk_flush_cache((const void *)(uintptr_t)va, sizeof(uint64_t));
    return *(const volatile uint64_t *)(uintptr_t)va;
#else
    return tail ? pipe->gpu_ts_tail[slot] : pipe->gpu_ts_head[slot];
#endif
}

/* Zero-syscall monotonic timestamp on PS5 render thread (RDTSC / cached TSC Hz) */
static uint64_t rt_now_ns(const OptiGpuPipeline *pipe) {
#ifdef __PROSPERO__
    const uint64_t ticks = __builtin_ia32_rdtsc();
    const uint64_t hz    = (pipe && pipe->tsc_hz > 0u) ? pipe->tsc_hz : OPTI_DEFAULT_TSC_HZ;
    return (uint64_t)(((__uint128_t)ticks * UINT64_C(1000000000)) / hz);
#else
    struct timespec ts;
    (void)pipe;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
    return opti_core_now_ms() * UINT64_C(1000000);
#endif
}

uint64_t opti_gpu_pipeline_sync_label_va(const OptiGpuPipeline *pipe) {
    if (!pipe) {
        return 0u;
    }
#ifdef __PROSPERO__
    if (!pipe->gpu_sync_mapped || !pipe->gpu_sync_page) {
        return 0u;
    }
    return (uint64_t)(uintptr_t)((const uint8_t *)pipe->gpu_sync_page + OPTI_SYNC_OFF_LABEL);
#else
    return (uint64_t)(uintptr_t)&pipe->gpu_marker_mem;
#endif
}

uint64_t opti_gpu_pipeline_tsc_hz(const OptiGpuPipeline *pipe) {
    return (pipe && pipe->tsc_hz > 0u) ? pipe->tsc_hz : OPTI_DEFAULT_TSC_HZ;
}

void opti_gpu_pipeline_set_agc_nop_fn(OptiGpuPipeline *pipe, OptiAgcCbNopFn fn) {
    if (pipe) {
        pipe->agc_cb_nop_fn = fn;
        __atomic_store_n(&pipe->dcb_layout_bad, 0, __ATOMIC_RELEASE);
    }
}

void opti_gpu_pipeline_set_fg_flips_presented(OptiGpuPipeline *pipe, uint64_t count) {
    if (pipe) {
        __atomic_store_n(&pipe->stat_fg_flips_presented, count, __ATOMIC_RELEASE);
    }
}

uint64_t opti_gpu_pipeline_sync_tail_fence_va(const OptiGpuPipeline *pipe) {
    return sync_tail_fence_va(pipe);
}

void opti_gpu_pipeline_attach_flip_pacer(OptiGpuPipeline *pipe, struct OptiFlipPacer *pacer) {
    if (pipe) {
        pipe->flip_pacer = pacer;
    }
}

void opti_gpu_pipeline_set_adapter_kind(OptiGpuPipeline *pipe, uint32_t adapter_kind) {
    if (pipe) {
        __atomic_store_n(&pipe->active_adapter_kind, adapter_kind, __ATOMIC_RELEASE);
    }
}

/*
 * Waits until the PS5 GPU retires every inline PM4 block previously copied
 * into the game's AGC DCB (polling our closing EOP RELEASE_MEM tail fence
 * with CPU cache invalidation) BEFORE freeing any Vulkan pipeline/image/UBO.
 * Prevents GPU Use-After-Free page faults on live upscaler/FG switches!
 */
int opti_gpu_pipeline_drain_gpu(OptiGpuPipeline *pipe, uint32_t timeout_ms) {
    uint32_t target;
    uint32_t waited_ms = 0u;
    uint32_t limit_ms;
    int      up_drained = 1;
    int      fg_drained = 1;
    int      clear_stuck = 0;

    if (!pipe) {
        return 1;
    }
    if (g_drain_zero_pipe != pipe) {
        g_drain_zero_pipe     = pipe;
        g_drain_zero_timeouts = 0u;
        g_drain_stuck_cur     = 0u;
        g_drain_stuck_target  = 0u;
        g_drain_zero_logged   = 0u;
    }
    target = __atomic_load_n(&pipe->last_submitted_tail_fence, __ATOMIC_SEQ_CST);
    if (target != 0u && sync_tail_fence_va(pipe) != 0u) {
        __atomic_fetch_add(&pipe->stat_gpu_drain_waits, 1u, __ATOMIC_RELAXED);
#ifdef __PROSPERO__
        limit_ms = (timeout_ms > 0u) ? timeout_ms : 400u;
#else
        limit_ms = (timeout_ms > 0u) ? timeout_ms : 10u;
#endif
        up_drained = 0;
        for (;;) {
            const uint32_t cur = read_tail_fence_value(pipe);
            if ((int32_t)(cur - target) >= 0) {
                up_drained = 1;
                break;
            }
            if (waited_ms >= limit_ms) {
                break;
            }
            pipe_sleep_ms(2u);
            waited_ms += 2u;
        }
        if (up_drained) {
            g_drain_zero_timeouts = 0u;
            g_drain_stuck_cur     = 0u;
            g_drain_stuck_target  = 0u;
        } else {
            const uint32_t cur_after = read_tail_fence_value(pipe);
            if ((int32_t)(cur_after - target) >= 0) {
                g_drain_zero_timeouts = 0u;
                g_drain_stuck_cur     = 0u;
                g_drain_stuck_target  = 0u;
                up_drained            = 1;
            } else {
                const uint32_t stuck_limit = (cur_after == 0u) ? 5u : 10u;
                if (g_drain_zero_timeouts > 0u &&
                    cur_after == g_drain_stuck_cur &&
                    target == g_drain_stuck_target) {
                    g_drain_zero_timeouts++;
                } else {
                    g_drain_stuck_cur     = cur_after;
                    g_drain_stuck_target  = target;
                    g_drain_zero_timeouts = 1u;
                }
                if (g_drain_zero_timeouts >= stuck_limit && pipe->wukong_base) {
                    /* A loading screen may outlast the timeout budget. Keep the
                     * original target until the GPU actually retires it. */
                    g_drain_zero_timeouts = stuck_limit;
                    if (!g_drain_zero_logged) {
                        g_drain_zero_logged = 1u;
                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "gpu",
                                       "tail_fence pending at %u (target=%u); retaining GPU resources",
                                       (unsigned)cur_after, (unsigned)target);
                    }
                } else if (g_drain_zero_timeouts >= stuck_limit) {
                    if (!g_drain_zero_logged) {
                        g_drain_zero_logged = 1u;
                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "gpu",
                                       "tail_fence stuck at %u after %u drain timeouts (target=%u); checking device idle before retiring stalled target",
                                       (unsigned)cur_after, (unsigned)g_drain_zero_timeouts, (unsigned)target);
                    }
                    clear_stuck = 1;
                    g_drain_zero_timeouts = stuck_limit;
                    up_drained            = 1;
                }
            }
        }
    } else {
        g_drain_zero_timeouts = 0u;
        g_drain_stuck_cur     = 0u;
        g_drain_stuck_target  = 0u;
    }

    /* CRITICAL P0 GPU UAF GUARD: swapchain FG executes at sceAgcDcbSetFlip AFTER TAA2U,
     * so we MUST also drain Flip Pacer's closing bottom-of-pipe gpu_label before freeing
     * any FG Vulkan pipelines, images, or command buffers! */
    if (pipe->flip_pacer != NULL) {
        const uint32_t fg_target    = __atomic_load_n(&pipe->flip_pacer->last_fg_gpu_label, __ATOMIC_SEQ_CST);
        const uint32_t vo_fg_target = __atomic_load_n(&pipe->flip_pacer->last_vo_fg_gpu_label, __ATOMIC_SEQ_CST);
        const int      vo_pending   = __atomic_load_n(&pipe->flip_pacer->vo_submit_pending, __ATOMIC_SEQ_CST);
        if (fg_target != 0u || vo_fg_target != 0u || vo_pending > 0) {
            if (target == 0u) {
                __atomic_fetch_add(&pipe->stat_gpu_drain_waits, 1u, __ATOMIC_RELAXED);
            }
            fg_drained = opti_flip_pacer_drain_gpu(pipe->flip_pacer, timeout_ms);
        }
    }

    /* Device idle covers Vulkan work only. Keep the independent game fence
     * and FG checks, and never discard a newer target during the wait. */
    /* The presentation worker can publish work during the Vulkan wait.
     * Recheck its independent labels before retiring either target. */
    if (up_drained && fg_drained && opti_vk_wait_idle(pipe->vk_ctx) &&
        (!pipe->flip_pacer || opti_flip_pacer_is_gpu_idle(pipe->flip_pacer))) {
        if (clear_stuck) {
            if (__atomic_compare_exchange_n(&pipe->last_submitted_tail_fence, &target, 0u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                g_drain_zero_timeouts = 0u;
                g_drain_stuck_cur = g_drain_stuck_target = 0u;
                return 1;
            }
        } else if (__atomic_load_n(&pipe->last_submitted_tail_fence, __ATOMIC_ACQUIRE) == target) {
            return 1;
        }
    }

    __atomic_fetch_add(&pipe->stat_gpu_drain_defers, 1u, __ATOMIC_RELAXED);
    return 0;
}

static void write_active_cfg(OptiGpuPipeline *pipe, const OptiConfig *cfg) {
    uint32_t s = __atomic_load_n(&pipe->cfg_seq, __ATOMIC_RELAXED);
    s          = (s + 1u) | 1u;
    __atomic_store_n(&pipe->cfg_seq, s, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
    pipe->active_cfg = *cfg;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&pipe->cfg_seq, s + 1u, __ATOMIC_RELEASE);
}

static int read_active_cfg_rt(const OptiGpuPipeline *pipe, OptiConfig *out) {
    unsigned int tries;
    for (tries = 0u; tries < 4u; ++tries) {
        const uint32_t s0 = __atomic_load_n(&pipe->cfg_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *out = pipe->active_cfg;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&pipe->cfg_seq, __ATOMIC_ACQUIRE) == s0) {
            return 0;
        }
    }
    return -1;
}

static void build_key_from_inputs(const OptiFrameInputs *in, OptiPipelineKey *k) {
    memset(k, 0, sizeof(*k));
    if (!in) {
        return;
    }
    k->color         = in->color;
    k->depth         = in->depth;
    k->mv            = in->motion_vectors;
    k->output        = in->output;
    k->render_width  = in->render_width;
    k->render_height = in->render_height;
    k->output_width  = in->output_width;
    k->output_height = in->output_height;
}

static int keys_equal(const OptiPipelineKey *a, const OptiPipelineKey *b) {
    if (a->render_width != b->render_width || a->render_height != b->render_height ||
        a->output_width != b->output_width || a->output_height != b->output_height) {
        return 0;
    }
    return opti_tsharp_equal(&a->color, &b->color) &&
           opti_tsharp_equal(&a->depth, &b->depth) &&
           opti_tsharp_equal(&a->mv, &b->mv) &&
           opti_tsharp_equal(&a->output, &b->output);
}

/* Matches libps5vk's 17-word in-stream barrier (8-word RELEASE_MEM + 9-word WAIT_REG_MEM64) */
static int is_ps5vk_barrier(const uint32_t *w) {
    return w[0] == OPTI_PS5VK_RELEASE_MEM_HDR &&
           (w[1] == OPTI_PS5VK_BARRIER_EVENT_WORD || w[1] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD) &&
           w[2] == OPTI_PS5VK_BARRIER_DATA_SEL &&
           w[8] == OPTI_PS5VK_WAIT_REG_MEM64_HDR &&
           (w[9] | 0x100u) == OPTI_PS5VK_WAIT_GEQUAL_PFP &&
           w[10] == w[3] && w[11] == w[4] && w[12] == w[5] && w[13] == 0u;
}

/* Encodes an 8-word GFX10/RDNA2 PKT3_ACQUIRE_MEM invalidating GLK (scalar L0 K$), GLV, GL1,
 * GLM, and GL2. GFX10 PKT3_RELEASE_MEM has no GLK_INV bit, so CPU-patched T# descriptor tables
 * (tpatch) and per-frame UBOs on reused ring slots would otherwise hit stale K$ cachelines. */
static void encode_acquire_mem_glk(uint32_t dst[8]) {
    dst[0] = 0xC0065800u; /* PACKET3(PACKET3_ACQUIRE_MEM, 6) */
    dst[1] = 0x00000000u; /* CP_COHER_CNTL (0 = GFX10 GCR_CNTL mode) */
    dst[2] = 0xFFFFFFFFu; /* CP_COHER_SIZE */
    dst[3] = 0x00FFFFFFu; /* CP_COHER_SIZE_HI */
    dst[4] = 0x00000000u; /* CP_COHER_BASE */
    dst[5] = 0x00000000u; /* CP_COHER_BASE_HI */
    dst[6] = 0x0000000Au; /* POLL_INTERVAL */
    dst[7] = 0x0000C3B0u; /* GCR_CNTL: GL2_WB|GL2_INV|GL1_INV|GLV_INV|GLK_INV|GLM_INV|GLM_WB */
}

/* Encodes a 17-word full EOP + GL2/GL1/GLV + DCC metadata (GLM) barrier to our GPU-mapped fence page */
static void encode_fence_barrier(uint32_t dst[17], uint64_t fence_addr, uint32_t fence_val) {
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

/* Allowlist of the exact 36 user-safe GFX10/RDNA2 compute SH registers clobbered by
 * libps5vk's compute emitter (ps5vk_compute.c). Strictly excludes privileged, trap,
 * scratch-ring, relaunch, and reserved SH registers (0x020A..0x020B, 0x020E..0x0211,
 * 0x0214 COMPUTE_VMID, 0x0218 COMPUTE_TMPRING_SIZE, 0x021B..0x0223, 0x0229..0x023F). */
static int cs_sh_reg_restore_safe(uint32_t reg) {
    return (reg >= 0x0204u && reg <= 0x0209u) ||
           (reg >= 0x020Cu && reg <= 0x020Du) ||
           (reg >= 0x0212u && reg <= 0x0213u) ||
           (reg >= 0x0215u && reg <= 0x0217u) ||
           (reg >= 0x0219u && reg <= 0x021Au) ||
           (reg >= 0x0224u && reg <= 0x0228u) ||
           (reg >= 0x0240u && reg <= 0x024Fu);
}

/* Emits coalesced compute PKT3_SET_SH_REG (0x76, shader_type=1) packets restoring
 * only allowlisted valid shadowed registers in [OPTI_CS_SH_REG_BASE .. +OPTI_CS_SH_REG_COUNT).
 * Returns dwords written. */
static uint32_t emit_cs_sh_restore_epilogue(uint32_t       *dst,
                                            uint32_t        cap,
                                            const uint32_t *regs,
                                            const uint8_t  *valid) {
    uint32_t pos = 0u;
    uint32_t r   = 0u;

    if (!dst || !regs || !valid || cap < 3u) {
        return 0u;
    }
    while (r < OPTI_CS_SH_REG_COUNT) {
        uint32_t run = 0u;
        if (!cs_sh_reg_restore_safe(OPTI_CS_SH_REG_BASE + r) || valid[r] == 0u) {
            r++;
            continue;
        }
        while (r + run < OPTI_CS_SH_REG_COUNT &&
               cs_sh_reg_restore_safe(OPTI_CS_SH_REG_BASE + r + run) &&
               valid[r + run] != 0u) {
            run++;
        }
        if (pos + 2u + run > cap) {
            break;
        }
        dst[pos++] = 0xC0007602u | ((run & 0x3FFFu) << 16);
        dst[pos++] = OPTI_CS_SH_REG_BASE + r;
        memcpy(dst + pos, regs + r, (size_t)run * sizeof(uint32_t));
        pos += run;
        r   += run;
    }
    return pos;
}

/* Validates that a depth-0 game DCB suffix [post_off..src_words) has clean PM4 packet
 * framing and contains NO PKT3_INDIRECT_BUFFER CHAIN packet (bit 20): a CHAIN jump would
 * leave our WB_ONION slot before reaching the deferred tail_fence appended after orig_post. */
static int pm4_suffix_safe_to_coalesce(const uint32_t *words, uint32_t wc) {
    uint32_t i = 0u;
    if (wc == 0u) {
        return 1;
    }
    if (!words) {
        return 0;
    }
    while (i < wc) {
        const uint32_t h    = words[i];
        const uint32_t type = (h >> 30) & 3u;
        if (h == OPTI_PS5VK_PKT3_NOP1 || type == 2u) {
            i += 1u;
            continue;
        }
        if (type != 3u) {
            return 0;
        }
        {
            const uint32_t size = ((h >> 16) & 0x3FFFu) + 2u;
            const uint32_t op   = (h >> 8) & 0xFFu;
            if (size > wc - i) {
                return 0;
            }
            if ((op == 0x33u || op == 0x3Fu) && size >= 4u &&
                ((words[i + 3u] >> 20) & 1u) != 0u) {
                return 0;
            }
            i += size;
        }
    }
    return 1;
}

/* Encodes an 8-word closing full EOP + GL2/GL1/GLV/GLM RELEASE_MEM writing a 32-bit tail fence */
static void encode_tail_fence_packet(uint32_t dst[8], uint64_t fence_addr, uint32_t fence_val) {
    dst[0] = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst[1] = OPTI_PS5VK_BARRIER_EOP_FULL_WORD;
    dst[2] = OPTI_PS5VK_BARRIER_DATA_SEL;
    dst[3] = (uint32_t)fence_addr;
    dst[4] = (uint32_t)(fence_addr >> 32);
    dst[5] = fence_val;
    dst[6] = 0u;
    dst[7] = 0u;
}

static int drain_render_inflight(OptiGpuPipeline *pipe) {
    uint32_t spins = 0u;
    __atomic_store_n(&pipe->live_ready, 0, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&pipe->inflight, __ATOMIC_SEQ_CST) > 0 && spins < 100000u) {
        spins++;
    }
    return __atomic_load_n(&pipe->inflight, __ATOMIC_SEQ_CST) == 0;
}

static void restore_live_ready_if_active(OptiGpuPipeline *pipe) {
    const int has_up = (pipe->upscaler && pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF);
    const int has_fg = (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF);
    if (!__atomic_load_n(&pipe->paused, __ATOMIC_SEQ_CST) && (has_up || has_fg)) {
        __atomic_store_n(&pipe->live_ready, 1, __ATOMIC_SEQ_CST);
    }
}

static void clear_ring_slots(OptiGpuPipeline *pipe) {
    uint32_t i;
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        __atomic_store_n(&pipe->slots[i].state, (int)OPTI_SLOT_EMPTY, __ATOMIC_RELEASE);
        pipe->slots[i].seq            = 0u;
        pipe->slots[i].word_count     = 0u;
        pipe->slots[i].cfg_hash       = 0u;
        pipe->slots[i].tail_fence     = 0u;
        pipe->slots[i].lru_stamp      = 0u;
        pipe->slots[i].fg_gen_buf_idx = -1;
        pipe->slots[i].has_fg_inline  = 0u;
        pipe->last_ts_head[i]         = 0u;
    }
    __atomic_store_n(&pipe->ring_built_seq, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pipe->ring_use_seq, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pipe->next_hist_parity, 1u, __ATOMIC_RELEASE);
    pipe->par_cursor[0] = 2u; /* Even parity build order: 2, 4, .. 14, 0 (matches seq 2, 4, .. 16) */
    pipe->par_cursor[1] = 1u; /* Odd  parity build order: 1, 3, .. 15    (matches seq 1, 3, .. 15) */
}

void opti_gpu_pipeline_set_dmem_ops(OptiGpuPipeline *pipe, const OptiGpuDmemOps *ops) {
    if (!pipe) {
        return;
    }
    if (ops) {
        pipe->dmem_ops     = *ops;
        pipe->dmem_ops_set = 1u;
    } else {
        memset(&pipe->dmem_ops, 0, sizeof(pipe->dmem_ops));
        pipe->dmem_ops_set = 0u;
    }
}

int opti_gpu_pipeline_init_ex(OptiGpuPipeline *pipe,
                              uint32_t         console_model,
                              OptiVkContext   *vk_ctx) {
    OptiConfig def_cfg;
    if (!pipe) {
        return -1;
    }
    memset(pipe, 0, sizeof(*pipe));
    pipe->console_model          = console_model;
    pipe->vk_ctx                 = vk_ctx;
    pipe->readiness.ps5vk_linked = (uint8_t)(opti_vk_ctx_is_ready(vk_ctx) ? 1u : 0u);
    pipe->tsc_hz                 = OPTI_DEFAULT_TSC_HZ;
#ifdef __PROSPERO__
    if (sceKernelGetTscFrequency) {
        const uint64_t hz = sceKernelGetTscFrequency();
        if (hz > UINT64_C(100000000)) {
            pipe->tsc_hz = hz;
        }
    }
#endif
    opti_config_init_defaults(&def_cfg);
    write_active_cfg(pipe, &def_cfg);
    opti_gpu_telem_init(&pipe->telemetry);
    opti_antilag_init(&pipe->antilag);
#ifdef __PROSPERO__
    /* Avoid burning Direct Memory when Vulkan was skipped/unavailable (e.g. Horizon 27 MiB splash).
     * Defer the 1 MiB splice_ib_alloc() lazily until an upscaler backend actually activates. */
    if (vk_ctx != NULL && opti_vk_ctx_is_ready(vk_ctx)) {
        sync_page_alloc(pipe);
    }
#else
    sync_page_alloc(pipe);
    splice_ib_alloc(pipe);
#endif
    clear_ring_slots(pipe);
#ifdef __PROSPERO__
    __atomic_store_n(&g_b8_refused_seen, 0u, __ATOMIC_RELEASE);
    g_b8_refused_logged = 0u;
#endif
    g_drain_zero_pipe     = pipe;
    g_drain_zero_timeouts = 0u;
    g_drain_stuck_cur     = 0u;
    g_drain_stuck_target  = 0u;
    g_drain_zero_logged   = 0u;
    return 0;
}

int opti_gpu_pipeline_init(OptiGpuPipeline *pipe, uint32_t console_model) {
    return opti_gpu_pipeline_init_ex(pipe, console_model, NULL);
}

int opti_gpu_pipeline_pause(OptiGpuPipeline *pipe) {
    if (!pipe) {
        return 0;
    }
    __atomic_store_n(&pipe->paused, 1, __ATOMIC_SEQ_CST);
    if (pipe->flip_pacer) {
        opti_flip_pacer_clear_swap_fg_blocks(pipe->flip_pacer);
    }
    if (!drain_render_inflight(pipe) ||
        !opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) return 0;
    if (pipe->upscaler && pipe->upscaler->on_pause) {
        pipe->upscaler->on_pause(pipe->upscaler_state);
    }
    if (pipe->fg && pipe->fg->on_pause) {
        pipe->fg->on_pause(pipe->fg_state);
    }
    return 1;
}

/* The pacer checks its own labels, but cannot see a pending pipeline
 * fence or a failed Vulkan wait. Retain the registered buffers on either. */
void opti_gpu_pipeline_suspend_scanout(OptiGpuPipeline *pipe, int pause) {
    if (!pipe) return;
    if (pause) {
        if (!opti_gpu_pipeline_pause(pipe)) return;
    } else if (!opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) {
        return;
    }
    if (pipe->flip_pacer) opti_flip_pacer_unregister_buffers(pipe->flip_pacer, 0);
}

void opti_gpu_pipeline_resume(OptiGpuPipeline *pipe) {
    if (!pipe) {
        return;
    }
    if (pipe->upscaler && pipe->upscaler->on_resume) {
        pipe->upscaler->on_resume(pipe->upscaler_state);
    }
    if (pipe->fg && pipe->fg->on_resume) {
        pipe->fg->on_resume(pipe->fg_state);
    }
    __atomic_store_n(&pipe->reset_requested, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&pipe->paused, 0, __ATOMIC_SEQ_CST);
    restore_live_ready_if_active(pipe);
}

void opti_gpu_pipeline_request_reset(OptiGpuPipeline *pipe) {
    if (pipe) {
        __atomic_store_n(&pipe->reset_requested, 1, __ATOMIC_RELEASE);
    }
}

int opti_gpu_pipeline_shutdown_checked(OptiGpuPipeline *pipe) {
    if (!pipe) {
        return 1;
    }
    opti_gpu_pipeline_pause(pipe);
    if (!drain_render_inflight(pipe) ||
        !opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) {
        return 0;
    }
    clear_ring_slots(pipe);

    if (pipe->fg && pipe->fg->shutdown) {
        pipe->fg->shutdown(pipe->fg_state);
    }
    pipe->fg             = NULL;
    pipe->fg_state       = NULL;
    pipe->fg_mode        = (uint32_t)OPTI_FG_OFF;
    pipe->failed_fg_mode = (uint32_t)OPTI_FG_OFF;

    if (pipe->upscaler && pipe->upscaler->shutdown) {
        pipe->upscaler->shutdown(pipe->upscaler_state);
    }
    pipe->upscaler        = NULL;
    pipe->upscaler_state  = NULL;
    pipe->upscaler_type   = (uint32_t)OPTI_UPSCALER_OFF;
    pipe->failed_up_type  = (uint32_t)OPTI_UPSCALER_OFF;
    pipe->vram_used_bytes = 0u;
    free(pipe->lsfg_tmp_words);
    pipe->lsfg_tmp_words = NULL;
    pipe->lsfg_tmp_cap   = 0u;
    opti_lsfg4_budget_cache_reset();
    splice_ib_free(pipe);
    sync_page_free(pipe);
    if (g_drain_zero_pipe == pipe) {
        g_drain_zero_pipe     = NULL;
        g_drain_zero_timeouts = 0u;
        g_drain_stuck_cur     = 0u;
        g_drain_stuck_target  = 0u;
        g_drain_zero_logged   = 0u;
    }
    return 1;
}

void opti_gpu_pipeline_shutdown(OptiGpuPipeline *pipe) {
    (void)opti_gpu_pipeline_shutdown_checked(pipe);
}

static uint32_t upscaler_cfg_hash(const OptiConfig *cfg) {
    uint32_t h = 0u;
    if (!cfg) {
        return 0u;
    }
    if (cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u) {
        h |= (1u << 0);
    }
    if (cfg->gpu_timestamps_enabled != 0u) {
        h |= (1u << 1);
    }
    if (cfg->rcas_enabled) {
        int q = (int)(cfg->rcas_sharpness * 100.0f + 0.5f);
        if (q < 0) {
            q = 0;
        } else if (q > 255) {
            q = 255;
        }
        h |= ((uint32_t)q << 8u);
    }
    return h;
}

static int slot_gpu_retired(const OptiGpuPipeline *pipe, const OptiRingSlot *s) {
    if (!pipe || !s) {
        return 0;
    }
    if (s->tail_fence == 0u) {
        return 1;
    }
#ifdef __PROSPERO__
    if (sync_tail_fence_va(pipe) == 0u) {
        return 1;
    }
    return ((int32_t)(read_tail_fence_value(pipe) - s->tail_fence) >= 0) ? 1 : 0;
#else
    /* Host unit tests do not run a live PS5 GPU CP; allow oldest-LRU DONE slots to recycle */
    return 1;
#endif
}

static uint32_t read_published_keys(const OptiGpuPipeline *pipe,
                                    OptiPipelineKey        keys_out[OPTI_GPU_RECENT_KEYS],
                                    OptiFrameInputs        inputs_out[OPTI_GPU_RECENT_KEYS],
                                    OptiPipelineKey       *latest_key_out,
                                    OptiFrameInputs       *latest_in_out,
                                    uint64_t              *frame_out) {
    unsigned int tries;
    for (tries = 0u; tries < 16u; ++tries) {
        const uint32_t s0 = __atomic_load_n(&pipe->pub_seq, __ATOMIC_ACQUIRE);
        uint32_t       cnt;
        uint32_t       i;
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *latest_key_out = pipe->pub_key;
        *latest_in_out  = pipe->pub_inputs;
        *frame_out      = pipe->pub_frame_index;
        cnt             = pipe->seen_count;
        if (cnt > OPTI_GPU_RECENT_KEYS) {
            cnt = OPTI_GPU_RECENT_KEYS;
        }
        for (i = 0u; i < cnt; ++i) {
            keys_out[i]   = pipe->seen_keys[i];
            inputs_out[i] = pipe->seen_inputs[i];
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&pipe->pub_seq, __ATOMIC_ACQUIRE) == s0) {
            if (*frame_out == 0u) {
                return 0u;
            }
            if (cnt == 0u) {
                keys_out[0]   = *latest_key_out;
                inputs_out[0] = *latest_in_out;
                return 1u;
            }
            return cnt;
        }
    }
    return UINT32_MAX; /* Contention, distinct from no frame yet. */
}

static int key_in_active_list(const OptiPipelineKey *k,
                              const OptiPipelineKey *list,
                              uint32_t               count) {
    uint32_t i;
    for (i = 0u; i < count; ++i) {
        if (keys_equal(k, &list[i])) {
            return (int)i;
        }
    }
    return -1;
}

static int slot_covers_key(const OptiGpuPipeline *pipe,
                           uint32_t               slot_idx,
                           const OptiRingSlot    *s,
                           const OptiPipelineKey *k) {
    if (keys_equal(&s->key, k)) {
        return 1;
    }
    if (s->key.output_width == k->output_width &&
        s->key.output_height == k->output_height &&
        opti_gpu_upscaler_slot_can_patch_t(pipe->upscaler_state,
                                           slot_idx,
                                           k->depth.valid,
                                           k->mv.valid)) {
        return 1;
    }
    return 0;
}

static int slot_covers_any_active_key(const OptiGpuPipeline *pipe,
                                      uint32_t               slot_idx,
                                      const OptiRingSlot    *s,
                                      const OptiPipelineKey *list,
                                      uint32_t               count) {
    uint32_t i;
    for (i = 0u; i < count; ++i) {
        if (slot_covers_key(pipe, slot_idx, s, &list[i])) {
            return 1;
        }
    }
    return 0;
}

/* Worker thread: claims an exclusive victim slot inside `par` (0=even, 1=odd) while
 * NEVER clobbering OPTI_SLOT_IN_USE or an un-retired PS5 GPU OPTI_SLOT_DONE slot! */
static int worker_claim_victim_slot(OptiGpuPipeline       *pipe,
                                    uint32_t               par,
                                    const OptiPipelineKey *active_keys,
                                    uint32_t               n_keys,
                                    uint32_t               want_cfg_hash,
                                    uint32_t               target_pub,
                                    uint32_t               target_other,
                                    const OptiPipelineKey *prio_key,
                                    uint32_t               prio_ready_cnt) {
    uint32_t step;
    uint32_t idx;
    int      best_idx = -1;
    uint64_t best_lru = UINT64_MAX;

    par &= 1u;

    /* Priority 1: EMPTY or MISSED slot in sequential par_cursor order */
    for (step = 0u; step < OPTI_GPU_RING_SLOTS / 2u; ++step) {
        idx = (pipe->par_cursor[par] + step * 2u) % OPTI_GPU_RING_SLOTS;
        {
            const int st = __atomic_load_n(&pipe->slots[idx].state, __ATOMIC_ACQUIRE);
            if (st == (int)OPTI_SLOT_EMPTY || st == (int)OPTI_SLOT_MISSED) {
                __atomic_store_n(&pipe->slots[idx].state, (int)OPTI_SLOT_EMPTY, __ATOMIC_RELEASE);
                pipe->par_cursor[par] = (idx + 2u) % OPTI_GPU_RING_SLOTS;
                return (int)idx;
            }
        }
    }

    /* Priority 2: Oldest-LRU DONE slot whose GPU tail_fence has retired on hardware */
    for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
        OptiRingSlot *s = &pipe->slots[idx];
        if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_DONE &&
            slot_gpu_retired(pipe, s) &&
            s->lru_stamp < best_lru) {
            best_lru = s->lru_stamp;
            best_idx = (int)idx;
        }
    }
    if (best_idx >= 0) {
        __atomic_store_n(&pipe->slots[best_idx].state, (int)OPTI_SLOT_EMPTY, __ATOMIC_RELEASE);
        return best_idx;
    }

    /* Priority 3: Oldest-LRU READY slot that is stale or whose key left active_keys (CAS READY->EMPTY) */
    for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
        OptiRingSlot *s = &pipe->slots[idx];
        if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY) {
            const int stale = (s->backend_type != pipe->upscaler_type ||
                               s->build_id != pipe->build_id ||
                               s->cfg_hash != want_cfg_hash ||
                               !slot_covers_any_active_key(pipe, idx, s, active_keys, n_keys));
            if (stale && s->lru_stamp < best_lru) {
                best_lru = s->lru_stamp;
                best_idx = (int)idx;
            }
        }
    }
    if (best_idx >= 0) {
        int expected = (int)OPTI_SLOT_READY;
        if (__atomic_compare_exchange_n(&pipe->slots[best_idx].state, &expected, (int)OPTI_SLOT_EMPTY,
                                        0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return best_idx;
        }
        best_idx = -1;
        best_lru = UINT64_MAX;
    }

    /* Priority 4: Oldest-LRU READY slot belonging to an over-represented key (> its quota) */
    for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
        OptiRingSlot *s = &pipe->slots[idx];
        if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY) {
            const uint32_t slot_quota =
                (n_keys > 0u && keys_equal(&s->key, &active_keys[0])) ? target_pub : target_other;
            uint32_t dup_cnt = 0u;
            uint32_t j;
            for (j = par; j < OPTI_GPU_RING_SLOTS; j += 2u) {
                const OptiRingSlot *o = &pipe->slots[j];
                if (__atomic_load_n(&o->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                    keys_equal(&o->key, &s->key)) {
                    dup_cnt++;
                }
            }
            if (dup_cnt > slot_quota && s->lru_stamp < best_lru) {
                best_lru = s->lru_stamp;
                best_idx = (int)idx;
            }
        }
    }
    if (best_idx >= 0) {
        int expected = (int)OPTI_SLOT_READY;
        if (__atomic_compare_exchange_n(&pipe->slots[best_idx].state, &expected, (int)OPTI_SLOT_EMPTY,
                                        0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return best_idx;
        }
        best_idx = -1;
        best_lru = UINT64_MAX;
    }

    /* Priority 4b: When claiming for active pub_key (k == 0), evict oldest-LRU non-pub_key READY
     * slot so historical DRS resolutions can NEVER starve the active resolution under GPU latency!
     * Tier 1 always evicts stale DRS resolutions (different render WxH); Tier 2 evicts any
     * same-resolution non-pub_key slot when pub_key has 0 READY or unretired GPU work in `par`. */
    if (prio_key != NULL) {
        int prio_inflight = 0;

        for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
            OptiRingSlot *s  = &pipe->slots[idx];
            const int     st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
            if (st == (int)OPTI_SLOT_READY &&
                !keys_equal(&s->key, prio_key) &&
                (s->key.render_width != prio_key->render_width ||
                 s->key.render_height != prio_key->render_height) &&
                s->lru_stamp < best_lru) {
                best_lru = s->lru_stamp;
                best_idx = (int)idx;
            } else if (keys_equal(&s->key, prio_key) &&
                       (st == (int)OPTI_SLOT_IN_USE ||
                        (st == (int)OPTI_SLOT_DONE && !slot_gpu_retired(pipe, s)))) {
                prio_inflight = 1;
            }
        }
        if (best_idx >= 0) {
            int expected = (int)OPTI_SLOT_READY;
            if (__atomic_compare_exchange_n(&pipe->slots[best_idx].state, &expected,
                                            (int)OPTI_SLOT_EMPTY, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                return best_idx;
            }
            best_idx = -1;
            best_lru = UINT64_MAX;
        }
        if (prio_ready_cnt == 0u || prio_inflight) {
            for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
                OptiRingSlot *s = &pipe->slots[idx];
                if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                    !keys_equal(&s->key, prio_key) &&
                    s->lru_stamp < best_lru) {
                    best_lru = s->lru_stamp;
                    best_idx = (int)idx;
                }
            }
            if (best_idx >= 0) {
                int expected = (int)OPTI_SLOT_READY;
                if (__atomic_compare_exchange_n(&pipe->slots[best_idx].state, &expected,
                                                (int)OPTI_SLOT_EMPTY, 0,
                                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    return best_idx;
                }
            }
        }
    }

    return -1;
}

/* Worker thread: builds one pre-recorded inline PM4 block into an already-claimed EMPTY `slot_idx`.
 * Uses a private per-slot barrier fence VA (0x1200 + slot*8) so associative out-of-order execution
 * NEVER bypasses intra-frame WAIT_REG_MEM64(>=) barriers! */
static int worker_build_slot_at(OptiGpuPipeline       *pipe,
                                uint32_t               slot_idx,
                                uint64_t               seq,
                                const OptiPipelineKey *key,
                                const OptiFrameInputs *inputs,
                                const OptiConfig      *cfg,
                                uint32_t               cfg_hash) {
    OptiRingSlot   *s             = &pipe->slots[slot_idx % OPTI_GPU_RING_SLOTS];
    const uint64_t  fence_addr    = sync_slot_fence_va(pipe, slot_idx);
    const uint64_t  tail_fence_va = sync_tail_fence_va(pipe);
    const uint64_t  ts_hd_va      = sync_ts_head_va(pipe, slot_idx);
    const uint64_t  ts_tl_va      = sync_ts_tail_va(pipe, slot_idx);
    const int       want_ts       = (cfg->gpu_timestamps_enabled != 0u) && (ts_hd_va != 0u) && (ts_tl_va != 0u);
    const int       want_up       = (pipe->upscaler != NULL &&
                                     pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
                                     pipe->upscaler->prepare_block != NULL);
    OptiInlineBlock tmp;
    uint32_t       *body;
    uint32_t        body_cap;
    uint32_t        body_words    = 0u;
    uint32_t        total_words;
    uint32_t        tail_fence;
    uint32_t        p;

    slot_idx %= OPTI_GPU_RING_SLOTS;
    if (fence_addr == 0u || tail_fence_va == 0u) {
        return -1; /* Require a real GPU-mapped fence page before emitting barriers */
    }
#ifdef __PROSPERO__
    if (!inputs || !inputs->color.valid || !inputs->output.valid) {
        return -1; /* Never emit live compute passes without verified color + output T# views */
    }
#endif

    if (!want_up) {
        return -1;
    }

    /* Slot must already be exclusively owned by the worker (OPTI_SLOT_EMPTY) */
    if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) != (int)OPTI_SLOT_EMPTY) {
        return -1;
    }

    s->has_fg_inline  = 0u;
    s->fg_gen_buf_idx = -1;

    /* Provisional monotonic tail fence (re-stamped in exact submit order on render thread) */
    tail_fence = ++pipe->tail_fence_counter;
    if (tail_fence == 0u) {
        tail_fence = ++pipe->tail_fence_counter;
    }

    body     = s->words + OPTI_GPU_TS_HEAD_WORDS;
    body_cap = OPTI_GPU_SLOT_MAX_WORDS - OPTI_GPU_TS_HEAD_WORDS - OPTI_GPU_TS_TAIL_WORDS;

    memset(&tmp, 0, sizeof(tmp));
    tmp.ring_slot   = slot_idx;
    tmp.ubo_mapped  = &s->ubo;
    tmp.ubo_bytes   = (uint32_t)sizeof(OptiUpscaleUbo);
    tmp.fence_value = tail_fence;

    if (pipe->upscaler->prepare_block(pipe->upscaler_state, inputs, cfg, &tmp) != 0 ||
        !tmp.words || tmp.word_count == 0u || tmp.word_count > body_cap) {
        return -1;
    }
    memcpy(body, tmp.words, (size_t)tmp.word_count * sizeof(uint32_t));
    body_words = tmp.word_count;

    if (body_words == 0u) {
        return -1;
    }

    /* Opening timestamp (or 8 NOPs) + opening barrier waiting for prior game work */
    if (want_ts) {
        opti_gpu_telem_encode_ts_packet(s->words, ts_hd_va);
    } else {
        for (p = 0u; p < 8u; ++p) {
            s->words[p] = OPTI_PM4_NOP1;
        }
    }
    s->barrier_count = 0u;
    encode_fence_barrier(s->words + 8u, fence_addr, ++pipe->fence_counter);
    s->barrier_offs[s->barrier_count++] = 8u;

    /* Rewrite every ps5vk in-stream barrier inside body to this slot's private monotonic fence
     * and record exact offsets for O(n_barriers) submit-time re-stamping in split-IB1 mode. */
    for (p = 0u; p + 17u <= body_words;) {
        if (is_ps5vk_barrier(body + p)) {
            const uint32_t v = ++pipe->fence_counter;
            body[p + 3u]  = (uint32_t)fence_addr;
            body[p + 4u]  = (uint32_t)(fence_addr >> 32);
            body[p + 5u]  = v;
            body[p + 10u] = (uint32_t)fence_addr;
            body[p + 11u] = (uint32_t)(fence_addr >> 32);
            body[p + 12u] = v;
            if (s->barrier_count < OPTI_GPU_SLOT_MAX_BARRIERS) {
                s->barrier_offs[s->barrier_count++] = OPTI_GPU_TS_HEAD_WORDS + p;
            }
            p += 17u;
        } else {
            p++;
        }
    }

    /* Closing timestamp (or 8 NOPs) + explicit closing EOP tail completion fence */
    total_words = OPTI_GPU_TS_HEAD_WORDS + body_words;
    if (want_ts) {
        opti_gpu_telem_encode_ts_packet(s->words + total_words, ts_tl_va);
    } else {
        for (p = 0u; p < 8u; ++p) {
            s->words[total_words + p] = OPTI_PM4_NOP1;
        }
    }
    encode_tail_fence_packet(s->words + total_words + 8u, tail_fence_va, tail_fence);
    total_words += OPTI_GPU_TS_TAIL_WORDS;

    s->seq               = seq;
    s->word_count        = total_words;
    s->backend_type      = pipe->upscaler_type;
    s->build_id          = pipe->build_id;
    s->cfg_hash          = cfg_hash;
    s->tail_fence        = tail_fence;
    s->lru_stamp         = __atomic_add_fetch(&pipe->ring_lru_clock, 1u, __ATOMIC_RELAXED);
    s->key               = *key;
    s->block.words       = s->words;
    s->block.word_count  = total_words;
    s->block.ring_slot   = slot_idx;
    s->block.ubo_mapped  = tmp.ubo_mapped ? tmp.ubo_mapped : &s->ubo;
    s->block.ubo_bytes   = tmp.ubo_bytes > 0u ? tmp.ubo_bytes : (uint32_t)sizeof(OptiUpscaleUbo);
    s->block.fence_value = tail_fence;

    __atomic_store_n(&s->state, (int)OPTI_SLOT_READY, __ATOMIC_RELEASE);
    if (seq > __atomic_load_n(&pipe->ring_built_seq, __ATOMIC_RELAXED)) {
        __atomic_store_n(&pipe->ring_built_seq, seq, __ATOMIC_RELEASE);
    }
    return 0;
}

/* Format a bounded degradation reason that always ends with a clear
 * "; original frames preserved" note; any excess is trimmed from the reason
 * prefix without ever truncating the suffix. */
static void set_preserved_frames_reason(char *dst, size_t cap, const char *reason) {
    static const char k_suffix[] = "; original frames preserved";
    const size_t suffix_len = sizeof(k_suffix) - 1u;
    size_t       rlen;
    size_t       keep;
    if (!dst || cap == 0u) {
        return;
    }
    if (cap <= suffix_len) {
        const size_t n = cap - 1u;
        memcpy(dst, k_suffix + (suffix_len - n), n);
        dst[n] = '\0';
        return;
    }
    rlen = reason ? strlen(reason) : 0u;
    keep = cap - 1u - suffix_len;
    if (rlen > keep) {
        rlen = keep;
    }
    if (rlen > 0u) {
        memcpy(dst, reason, rlen);
    }
    memcpy(dst + rlen, k_suffix, suffix_len);
    dst[rlen + suffix_len] = '\0';
}

int opti_gpu_worker_tick(OptiGpuPipeline        *pipe,
                         const OptiConfig       *desired_cfg,
                         const OptiDmemSnapshot *dmem) {
    OptiConfig            cfg;
    OptiBackendInitParams ip;
    OptiBudgetDecision    bd;
    const OptiBackend    *want_up;
    const OptiFgBackend  *want_fg;
    uint64_t              up_est    = 0u;
    uint64_t              fg_x2     = 0u;
    uint64_t              fg_x3     = 0u;
    OptiPipelineKey       pub_key;
    OptiFrameInputs       pub_in;
    OptiPipelineKey      *seen_keys   = pipe ? pipe->worker_seen_keys : NULL;
    OptiFrameInputs      *seen_inputs = pipe ? pipe->worker_seen_inputs : NULL;
    uint32_t              seen_n    = 0u;
    uint64_t              pub_frame = 0u;
    int                   have_pub;
    uint32_t              swap_gen = 0u;
    uint32_t              swap_buf_count = 0u;
    int32_t               swap_start_idx = 0;
    OptiGfx10Desc         swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc         sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t               sc_gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    uint32_t              swap_w = 0u;
    uint32_t              swap_h = 0u;
    uint8_t               swap_hdr = 0u;
    int                   have_swap = 0;
    int                   swap_only = 0;

    if (!pipe || !desired_cfg) {
        return -1;
    }
    if (__atomic_load_n(&pipe->paused, __ATOMIC_ACQUIRE)) {
        return 0;
    }
#ifdef __PROSPERO__
    if (!g_b8_refused_logged &&
        __atomic_load_n(&g_b8_refused_seen, __ATOMIC_ACQUIRE) != 0u) {
        g_b8_refused_logged = 1u;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu",
                       "sealed-DCB IB splice disabled on PS5 hardware (Hardware Invariant B8; fail-closed passthrough)");
    }
#endif

    cfg = *desired_cfg;
    /* One cached pack probe per LSFG generator lifecycle/re-init. Normal
     * requested-mode ticks do zero file I/O; switching away (or away while
     * budget-blocked and back with a new config generation) invalidates it. */
    if (cfg.fg_mode != (uint32_t)OPTI_FG_LSFG) {
        if (pipe->lsfg_budget_cache_armed) {
            opti_lsfg4_budget_cache_reset();
            pipe->lsfg_budget_cache_armed = 0u;
        }
    } else if (pipe->fg_mode != (uint32_t)OPTI_FG_LSFG &&
               (!pipe->lsfg_budget_cache_armed ||
                pipe->lsfg_budget_cfg_gen != cfg.generation)) {
        opti_lsfg4_budget_cache_reset();
        pipe->lsfg_budget_cache_armed = 1u;
        pipe->lsfg_budget_cfg_gen = cfg.generation;
    }
    seen_n   = read_published_keys(pipe, seen_keys, seen_inputs, &pub_key, &pub_in, &pub_frame);
    if (seen_n == UINT32_MAX) return 0;
    have_pub = (seen_n > 0u);

    /* Safety gate (evaluated BEFORE opti_config_clamp so x3 stays unlocked on fallback!):
     * OPTI_FG_MOTION requires verified native 3D MV + Depth from a title profile
     * (OPTI_ADAPTER_PROFILE). On unprofiled/generic adapters (dcb_probe, ue_cvar, fsr2_sigscan,
     * pssr_got), auto-fallback cleanly to standalone swapchain OF-FG (OPTI_FG_FSR3) while
     * preserving OPTI_ADAPTER_NONE for standalone/unit-test callers! */
    if (cfg.fg_mode == (uint32_t)OPTI_FG_MOTION) {
        uint32_t cur_ad = __atomic_load_n(&pipe->active_adapter_kind, __ATOMIC_ACQUIRE);
        if (cur_ad == (uint32_t)OPTI_ADAPTER_NONE && have_pub) {
            cur_ad = pub_in.adapter_kind;
        }
        if (cur_ad != (uint32_t)OPTI_ADAPTER_NONE && cur_ad != (uint32_t)OPTI_ADAPTER_PROFILE) {
            cfg.fg_mode = (uint32_t)OPTI_FG_FSR3;
            if (!pipe->fg_motion_fallback_logged) {
                pipe->fg_motion_fallback_logged = 1u;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu",
                               "fg_mode MOTION requires native profile; auto-fallback to FSR 3.1 FG (adapter=%s)",
                               opti_adapter_kind_name(cur_ad));
            }
        } else {
            pipe->fg_motion_fallback_logged = 0u;
        }
    } else {
        pipe->fg_motion_fallback_logged = 0u;
    }
    opti_config_clamp(&cfg);
    if (pipe->flip_pacer && (cfg.adaptive_fg || pipe->flip_pacer->adaptive_mult)) {
        const int adaptive = cfg.adaptive_fg && desired_cfg->fg_mode == OPTI_FG_FSR3;
        cfg.fg_multiplier = opti_flip_pacer_adaptive_mult(pipe->flip_pacer, adaptive, cfg.fg_multiplier);
    }
    write_active_cfg(pipe, &cfg);
    if (pipe->flip_pacer) {
        uint32_t j;
        memset(swap_descs, 0, sizeof(swap_descs));
        memset(sc_descs, 0, sizeof(sc_descs));
        for (j = 0u; j < OPTI_FLIP_SCANOUT_COUNT; ++j) {
            sc_gen_bufs[j] = -1;
        }
        have_swap = opti_flip_pacer_get_swapchain_info(pipe->flip_pacer,
                                                       &swap_gen,
                                                       &swap_buf_count,
                                                       &swap_start_idx,
                                                       swap_descs,
                                                       sc_descs,
                                                       sc_gen_bufs,
                                                       &swap_w,
                                                       &swap_h,
                                                       &swap_hdr);
    }

    memset(&ip, 0, sizeof(ip));
    ip.half_mv = pipe->half_mv;
    ip.reconstruct_1800 = cfg.reconstruct_1800 && cfg.upscaler == OPTI_UPSCALER_FSR4_FULL &&
                          !cfg.color_grade_enabled && !cfg.rcas_enabled;
    ip.render_width      = have_pub && pub_key.render_width  > 0u ? pub_key.render_width  : 1920u;
    ip.render_height     = have_pub && pub_key.render_height > 0u ? pub_key.render_height : 1080u;
    ip.output_width      = have_pub && pub_key.output_width  > 0u
                               ? pub_key.output_width
                               : (cfg.output_width > 0u
                                      ? cfg.output_width
                                      : ((have_swap && swap_w > 0u) ? swap_w : 3840u));
    ip.output_height     = have_pub && pub_key.output_height > 0u
                               ? pub_key.output_height
                               : (cfg.output_height > 0u
                                      ? cfg.output_height
                                      : ((have_swap && swap_h > 0u) ? swap_h : 2160u));
    ip.console_model     = dmem ? dmem->console_model : pipe->console_model;
    ip.vram_budget_bytes = (dmem && dmem->free_probe_ok) ? dmem->safe_budget_bytes : 0u;
    ip.hdr_enabled       = have_pub ? pub_in.hdr_enabled : 0u;
    ip.preserve_alpha    = cfg.preserve_output_alpha;
    ip.custom_shader_dir = OPTI_DEFAULT_SHADERS_DIR;
    ip.custom_backend_id = cfg.custom_backend_id;
    ip.vk_ctx            = pipe->vk_ctx;
    ip.sync_fence_va     = sync_fence_va(pipe);
    ip.sync_ts_va        = sync_ts_head_va(pipe, 0u);
    ip.ps5vk_linked      = (uint8_t)(opti_vk_ctx_is_ready(pipe->vk_ctx) ? 1u : 0u);
    ip.dmem_ops          = pipe->dmem_ops_set ? (const void *)&pipe->dmem_ops : NULL;

    {
        uint32_t cur_ad_kind = __atomic_load_n(&pipe->active_adapter_kind, __ATOMIC_ACQUIRE);
        const uint32_t req_upscaler = cfg.upscaler;
        int            pssr_no_descs;
        int            probe_no_descs;

        if (cur_ad_kind == (uint32_t)OPTI_ADAPTER_NONE && have_pub) {
            cur_ad_kind = pub_in.adapter_kind;
        }
        /* PS5 Pro pssr_got hooks libScePsml_mfsr2 without raw GFX10 color/output T# descriptors:
         * avoid allocating ~150-210 MiB of unusable upscaler VRAM/splice-IB so full DMEM headroom
         * remains available for swapchain Frame Generation, and report truthful status!
         * Similarly, on live PS5 Vulkan dcb_probe defer upscaler DMEM allocation until real 3D
         * frame descriptors are published so an unarmed probe (or sub-4K game output like
         * 2564x1444) never starves 4K Frame Generation with an idle 146 MiB 4K allocation. */
        pssr_no_descs = (cur_ad_kind == (uint32_t)OPTI_ADAPTER_PSSR &&
                         (!have_pub || !pub_in.color.valid || !pub_in.output.valid))
                            ? 1
                            : 0;
        probe_no_descs = (cur_ad_kind == (uint32_t)OPTI_ADAPTER_PROBE &&
                          pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_OFF &&
                          opti_vk_ctx_is_ready(pipe->vk_ctx) &&
                          (!have_pub || !pub_in.color.valid || !pub_in.output.valid))
                             ? 1
                             : 0;
        if (pssr_no_descs || probe_no_descs ||
            (cfg.upscaler == OPTI_UPSCALER_PSSR && ip.ps5vk_linked &&
             ip.console_model == OPTI_CONSOLE_PRO && !opti_config_needs_dcb_work(&cfg))) {
            cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
        }

        want_up = opti_backend_find(cfg.upscaler);
        if (!want_up) {
            want_up = opti_backend_find((uint32_t)OPTI_UPSCALER_OFF);
        }

        want_fg = opti_fg_backend_find(cfg.fg_mode);
        if (want_fg && want_fg->mode != (uint32_t)OPTI_FG_OFF && want_fg->estimate_vram_bytes) {
            OptiBackendInitParams fg_est_ip = ip;
            if (have_swap && swap_w > 0u && swap_h > 0u) {
                fg_est_ip.output_width  = swap_w;
                fg_est_ip.output_height = swap_h;
            }
            fg_x2 = want_fg->estimate_vram_bytes(&fg_est_ip);
            fg_x3 = fg_x2 + (want_fg->mode == (uint32_t)OPTI_FG_LSFG ? 0u : (UINT64_C(56) << 20));
        }

        /* Account for Direct Memory already held by our own active Vulkan & scanout allocations
         * so live kernel free-DMEM probes never double-count our active upscaler/FG and cause
         * an OOM destroy -> free -> recompile oscillation loop while still enforcing the 80 MiB floor. */
        {
            OptiDmemSnapshot        eval_dmem;
            OptiDmemSnapshot        keep_dmem;
            const OptiDmemSnapshot *budget_snap = dmem;
            const OptiDmemSnapshot *up_budget_snap = dmem;
            uint64_t                self_credit = 0u;
            uint64_t                up_credit = 0u;
            uint64_t                fg_credit = 0u;
            int                     keep_dmem_valid = 0;

            if (dmem && dmem->free_probe_ok) {
                const uint64_t vk_held = dmem->ownership_sampled ? dmem->vk_at_probe : opti_vk_ctx_allocated_bytes(pipe->vk_ctx);

                eval_dmem = *dmem;
                if (vk_held > 0u && pipe->upscaler &&
                    pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF) {
                    uint64_t cur_up_est = pipe->upscaler_vram_bytes;
                    if (cur_up_est == 0u && pipe->upscaler->estimate_vram_bytes) {
                        cur_up_est = pipe->upscaler->estimate_vram_bytes(&ip);
                    }
                    up_credit = (vk_held < cur_up_est) ? vk_held : cur_up_est;
                }
                if (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF) {
                    uint64_t fg_vk_rem = (vk_held > up_credit) ? (vk_held - up_credit) : 0u;
                    uint64_t pacer_held = 0u;
                    uint64_t lsfg_graph_held = 0u;
                    uint64_t fg_held;
                    uint64_t cur_fg_est = (pipe->fg_multiplier == (uint32_t)OPTI_FG_MULT_X3)
                                              ? fg_x3
                                              : fg_x2;
                    if (opti_vk_ctx_is_ready(pipe->vk_ctx) && pipe->flip_pacer &&
                        pipe->flip_pacer->scanout_alloc_count > 0u &&
                        pipe->flip_pacer->scanout_bytes > 0u) {
                        pacer_held = opti_flip_pacer_owned_dmem_bytes(pipe->flip_pacer);
                    }
                    if (dmem->ownership_sampled) pacer_held = dmem->scanout_at_probe;
                    if (pipe->fg_mode == (uint32_t)OPTI_FG_LSFG) {
                        /* Graph fixed/work Direct Memory is separate from Vulkan
                         * and pacer scanout allocations; credit its actual owned
                         * bytes once so the live probe never double-counts it. */
                        lsfg_graph_held = opti_gpu_fg_lsfg_alloc_bytes(pipe->fg_state);
                    }
                    fg_held = fg_vk_rem + pacer_held + lsfg_graph_held;
                    if (fg_held > 0u && cur_fg_est > 0u) {
                        fg_credit = (fg_held < cur_fg_est) ? fg_held : cur_fg_est;
                    }
                }
                self_credit = up_credit + fg_credit;
                if (self_credit > 0u) {
                    if (eval_dmem.total_free_bytes <= UINT64_MAX - self_credit) {
                        eval_dmem.total_free_bytes += self_credit;
                    }
                    /* Reuse existing resources without claiming freed fragments are contiguous. */
                    if (eval_dmem.largest_free_bytes > 0u &&
                        (!dmem->ownership_sampled ||
                         (pipe->upscaler_type == cfg.upscaler && pipe->upscaler_out_w == ip.output_width &&
                          pipe->upscaler_out_h == ip.output_height && pipe->fg_mode == cfg.fg_mode)) &&
                        eval_dmem.largest_free_bytes <= UINT64_MAX - self_credit) {
                        eval_dmem.largest_free_bytes += self_credit;
                    }
                    if (eval_dmem.total_bytes > 0u) {
                        if (eval_dmem.total_free_bytes > eval_dmem.total_bytes) {
                            eval_dmem.total_free_bytes = eval_dmem.total_bytes;
                        }
                        if (eval_dmem.largest_free_bytes > eval_dmem.total_bytes) {
                            eval_dmem.largest_free_bytes = eval_dmem.total_bytes;
                        }
                    }
                }
                /* If running LSFG is kept below, its scanout/Vulkan credit is NOT
                 * released for a new upscaler. Keep a snapshot that credits only
                 * an existing upscaler (which is freed on switch), never fg_credit. */
                keep_dmem = *dmem;
                if (up_credit > 0u) {
                    if (keep_dmem.total_free_bytes <= UINT64_MAX - up_credit) {
                        keep_dmem.total_free_bytes += up_credit;
                    }
                    if (keep_dmem.largest_free_bytes > 0u &&
                        (!dmem->ownership_sampled ||
                         (pipe->upscaler_type == cfg.upscaler && pipe->upscaler_out_w == ip.output_width &&
                          pipe->upscaler_out_h == ip.output_height && pipe->fg_mode == cfg.fg_mode)) &&
                        keep_dmem.largest_free_bytes <= UINT64_MAX - up_credit) {
                        keep_dmem.largest_free_bytes += up_credit;
                    }
                }
                if (keep_dmem.total_bytes > 0u) {
                    if (keep_dmem.total_free_bytes > keep_dmem.total_bytes) {
                        keep_dmem.total_free_bytes = keep_dmem.total_bytes;
                    }
                    if (keep_dmem.largest_free_bytes > keep_dmem.total_bytes) {
                        keep_dmem.largest_free_bytes = keep_dmem.total_bytes;
                    }
                }
                keep_dmem_valid = 1;
                if (cfg.reconstruct_1800 && req_upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL &&
                    !cfg.color_grade_enabled && cfg.rcas_enabled &&
                    dmem->console_model == (uint32_t)OPTI_CONSOLE_BASE) {
                    const uint64_t recon_thresh =
                        (pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe->upscaler_recon)
                            ? (UINT64_C(480) << 20)
                            : (UINT64_C(425) << 20);
                    if (keep_dmem.total_free_bytes < recon_thresh) {
                        ip.reconstruct_1800 = 1u;
                    }
                }
                budget_snap = &eval_dmem;
                up_budget_snap = budget_snap;
                {
                    static const uint64_t k_up_est_floor = UINT64_C(48) << 20;
                    ip.vram_budget_bytes = (budget_snap->total_free_bytes > k_up_est_floor)
                                               ? (budget_snap->total_free_bytes - k_up_est_floor)
                                               : 1u;
                }
            }

            const int failed_request = cfg.upscaler != OPTI_UPSCALER_OFF &&
                pipe->failed_up_type == cfg.upscaler && pipe->failed_up_gen == cfg.generation &&
                pipe->failed_up_w == ip.output_width && pipe->failed_up_h == ip.output_height &&
                !strncmp(pipe->failed_up_ml_id, cfg.custom_backend_id, sizeof(pipe->failed_up_ml_id));
            if (!failed_request && want_up && want_up->estimate_vram_bytes) {
                up_est = want_up->estimate_vram_bytes(&ip);
            }

            opti_dmem_evaluate_budget(budget_snap, &cfg, up_est, fg_x2, fg_x3, &bd);
            if (pipe->flip_pacer && (pipe->flip_pacer->cfg.pbz_base || pipe->flip_pacer->cfg.pbz_pro)) {
                opti_dmem_preserve_pbz_fg(budget_snap, &cfg, fg_x2, fg_x3, &bd);
            }
            if (pipe->keep_running_lsfg && pipe->fg && pipe->fg_state &&
                pipe->fg_mode == (uint32_t)OPTI_FG_LSFG && dmem && dmem->free_probe_ok) {
                if (opti_dmem_keep_running_lsfg(dmem, &cfg, pipe->fg_mode,
                                                pipe->fg_multiplier,
                                                fg_x2, fg_x3, &bd)) {
                    /* Keep overrides the budget's FG OFF decision. Any new
                     * upscaler must therefore be re-checked without the FG
                     * self-credit (the kept LSFG scanout allocation is still
                     * live) and must receive a matching true-free init budget. */
                    if (keep_dmem_valid) {
                        up_budget_snap = &keep_dmem;
                        {
                            static const uint64_t k_up_est_floor = UINT64_C(48) << 20;
                            ip.vram_budget_bytes = (keep_dmem.total_free_bytes > k_up_est_floor)
                                                       ? (keep_dmem.total_free_bytes - k_up_est_floor)
                                                       : 1u;
                        }
                        if (!failed_request && want_up && want_up->estimate_vram_bytes) {
                            up_est = want_up->estimate_vram_bytes(&ip);
                        }
                        if (cfg.upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
                            bd.effective_upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
                            bd.upscaler_vram_bytes != 0u) {
                            OptiConfig         up_cfg = cfg;
                            OptiBudgetDecision up_bd;
                            up_cfg.fg_mode = (uint32_t)OPTI_FG_OFF;
                            opti_dmem_evaluate_budget(&keep_dmem, &up_cfg, up_est, fg_x2, fg_x3, &up_bd);
                            if (up_bd.effective_upscaler != bd.effective_upscaler) {
                                bd.effective_upscaler     = (uint32_t)OPTI_UPSCALER_OFF;
                                bd.upscaler_vram_bytes     = 0u;
                                bd.oom_fallback_triggered  = 1u;
                                snprintf(bd.degradation_reason, sizeof(bd.degradation_reason),
                                         "keep LSFG; upscaler OOM: need %u MiB + %u MiB floor, free %u MiB (largest %u MiB)",
                                         (unsigned)(up_est >> 20),
                                         (unsigned)((UINT64_C(48) << 20) >> 20),
                                         (unsigned)(keep_dmem.total_free_bytes >> 20),
                                         (unsigned)(keep_dmem.largest_free_bytes >> 20));
                            } else if (bd.effective_upscaler != (uint32_t)OPTI_UPSCALER_OFF) {
                                bd.upscaler_vram_bytes = up_est;
                            }
                        }
                    }
                    if (!pipe->lsfg_keep_logged) {
                        pipe->lsfg_keep_logged = 1u;
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu", "%s%s",
                                       (pipe->flip_pacer && pipe->flip_pacer->cfg.gy12_active)
                                           ? "GY26 " : "",
                                       bd.degradation_reason);
                    }
                }
            }
            if (pipe->flip_pacer && pipe->flip_pacer->cfg.gy12_active && pipe->fg &&
                pipe->fg_mode != (uint32_t)OPTI_FG_OFF &&
                bd.effective_fg_mode != pipe->fg_mode &&
                pipe->gy26_teardown_logs < 8u) {
                pipe->gy26_teardown_logs++;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "gpu",
                               "GY26 fg change %u->%u requested=%u gen=%u free=%u MiB reason=%s",
                               (unsigned)pipe->fg_mode, (unsigned)bd.effective_fg_mode,
                               (unsigned)cfg.fg_mode, (unsigned)cfg.generation,
                               (unsigned)(dmem ? (dmem->total_free_bytes >> 20) : 0u),
                               bd.degradation_reason[0] ? bd.degradation_reason : "none");
            }
            cfg.upscaler              = req_upscaler;
            pipe->oom_fallback        = bd.oom_fallback_triggered;
            pipe->fg_oom_disabled     = bd.fg_oom_disabled;
            pipe->upscaler_vram_bytes = bd.upscaler_vram_bytes;
            pipe->fg_vram_bytes       = bd.fg_vram_bytes;
            memcpy(pipe->last_degradation_reason, bd.degradation_reason,
                   sizeof(pipe->last_degradation_reason));
            pipe->last_degradation_reason[sizeof(pipe->last_degradation_reason) - 1u] = '\0';
            if (pssr_no_descs &&
                req_upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
                req_upscaler != (uint32_t)OPTI_UPSCALER_PSSR &&
                pipe->last_degradation_reason[0] == '\0') {
                snprintf(pipe->last_degradation_reason,
                         sizeof(pipe->last_degradation_reason),
                         (bd.effective_fg_mode != (uint32_t)OPTI_FG_OFF)
                             ? "PSSR adapter: no upscaler input. FG selected. Check Gen for presentation."
                             : "PSSR adapter: no upscaler input. FG off.");
            }

            /* Switch or resize upscaler backend cleanly (drain CPU inflight AND GPU tail fence!) */
        {
            const int up_latched_fail = failed_request && bd.effective_upscaler != OPTI_UPSCALER_OFF;
            const int up_res_changed =
                pipe->upscaler &&
                pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
                ((have_pub && (pipe->upscaler_out_w != ip.output_width ||
                               pipe->upscaler_out_h != ip.output_height)) ||
                 pipe->upscaler_recon != ip.reconstruct_1800);
            const int ml_id_changed =
                pipe->upscaler &&
                pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML &&
                bd.effective_upscaler == (uint32_t)OPTI_UPSCALER_CUSTOM_ML &&
                strncmp(pipe->loaded_ml_id, cfg.custom_backend_id, sizeof(pipe->loaded_ml_id)) != 0;
            if (up_latched_fail) {
                pipe->oom_fallback = 1u;
                if (pipe->last_degradation_reason[0] == '\0') {
                    snprintf(pipe->last_degradation_reason,
                             sizeof(pipe->last_degradation_reason),
                             "upscaler Vulkan init failed (OOM fallback)");
                }
            } else if (!pipe->upscaler || pipe->upscaler_type != bd.effective_upscaler ||
                       up_res_changed || ml_id_changed) {
                const OptiBackend *nb = opti_backend_find(bd.effective_upscaler);
                void              *ns = NULL;

                if (!drain_render_inflight(pipe)) return 0;
                /* A dynamic resolution change can leave the scaler fence pending
                 * for many ticks. Optical flow reads only the unchanged swapchain.
                 * Keep live_ready down and retain the entire scaler ring. */
                if (up_res_changed && have_swap && pipe->fg && !pipe->fg_oom_disabled &&
                    opti_can_keep_swap_fg(pipe, bd.effective_upscaler, bd.effective_fg_mode,
                                          bd.effective_fg_multiplier, swap_w, swap_h)) {
                    const uint32_t target = __atomic_load_n(&pipe->last_submitted_tail_fence, __ATOMIC_SEQ_CST);
                    if (target && sync_tail_fence_va(pipe) &&
                        (int32_t)(read_tail_fence_value(pipe) - target) < 0) {
                        swap_only = 1;
                        goto prepare_swap_fg;
                    }
                }
                /* CRITICAL P0 UAF FIX: NEVER free old GPU pipelines/images/UBOs while GPU is in-flight! */
                if (pipe->upscaler && pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
                    !opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) {
                    /* Defer switch safely until GPU finishes retiring last_submitted_tail_fence */
                    return 0;
                }
                clear_ring_slots(pipe);
                __atomic_fetch_add(&pipe->stat_real_dispatches,
                                   opti_gpu_upscaler_real_dispatches(pipe->upscaler_state),
                                   __ATOMIC_RELAXED);
                if (pipe->upscaler && pipe->upscaler->shutdown) {
                    pipe->upscaler->shutdown(pipe->upscaler_state);
                }
                pipe->upscaler       = NULL;
                pipe->upscaler_state = NULL;
                pipe->upscaler_type  = (uint32_t)OPTI_UPSCALER_OFF;
                pipe->upscaler_recon = 0u;
                pipe->upscaler_out_w = 0u;
                pipe->upscaler_out_h = 0u;

                /* Retire FG before allocating an upscaler budgeted against its memory. */
                if (bd.effective_fg_mode == OPTI_FG_OFF && pipe->fg && pipe->fg_mode != OPTI_FG_OFF) {
                    if (pipe->flip_pacer) opti_flip_pacer_clear_swap_fg_blocks(pipe->flip_pacer);
                    if (!opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) return 0;
                    if (pipe->keep_running_lsfg && pipe->flip_pacer &&
                        !opti_flip_pacer_wait_swap_fg_idle(pipe->flip_pacer, 250u)) return 0;
                    __atomic_fetch_add(&pipe->stat_real_dispatches,
                                       opti_gpu_fg_real_dispatches(pipe->fg_state), __ATOMIC_RELAXED);
                    if (pipe->fg->shutdown) pipe->fg->shutdown(pipe->fg_state);
                    pipe->fg = NULL;
                    pipe->fg_state = NULL;
                    pipe->fg_mode = OPTI_FG_OFF;
                    if (pipe->flip_pacer && pipe->flip_pacer->reg_tier == 1u)
                        opti_flip_pacer_unregister_buffers(pipe->flip_pacer, 0);
                }
                if (nb && nb->init) {
                    static const uint64_t k_up_init_floor = UINT64_C(48) << 20;
                    ip.vram_budget_bytes = (up_budget_snap && up_budget_snap->free_probe_ok &&
                                            up_budget_snap->total_free_bytes > k_up_init_floor)
                                               ? (up_budget_snap->total_free_bytes - k_up_init_floor)
                                               : 0u;
                    if (nb->init(&ns, &ip) == 0) {
                        memcpy(pipe->loaded_ml_id, cfg.custom_backend_id, sizeof(pipe->loaded_ml_id));
                        pipe->upscaler        = nb;
                        pipe->upscaler_state  = ns;
                        pipe->upscaler_type   = nb->type;
                        pipe->upscaler_recon  = (nb->type == (uint32_t)OPTI_UPSCALER_FSR4_FULL)
                                                    ? ip.reconstruct_1800
                                                    : 0u;
                        pipe->upscaler_out_w  = ip.output_width;
                        pipe->upscaler_out_h  = ip.output_height;
                        pipe->failed_up_type  = (uint32_t)OPTI_UPSCALER_OFF;
                        pipe->build_id++;
#ifdef __PROSPERO__
                        if (nb->type != (uint32_t)OPTI_UPSCALER_OFF && !pipe->splice_ib_mapped) {
                            splice_ib_alloc(pipe);
                        }
#endif
                    } else {
                        pipe->oom_fallback    = 1u;
                        pipe->upscaler        = opti_backend_find((uint32_t)OPTI_UPSCALER_OFF);
                        pipe->upscaler_state  = NULL;
                        pipe->upscaler_type   = (uint32_t)OPTI_UPSCALER_OFF;
                        pipe->upscaler_recon  = 0u;
                        pipe->failed_up_type  = bd.effective_upscaler;
                        pipe->failed_up_gen   = cfg.generation;
                        pipe->failed_up_w     = ip.output_width;
                        pipe->failed_up_h     = ip.output_height;
                        memset(pipe->failed_up_ml_id, 0, sizeof(pipe->failed_up_ml_id));
                        memcpy(pipe->failed_up_ml_id, cfg.custom_backend_id,
                               sizeof(pipe->failed_up_ml_id) - 1u);
                        if (pipe->last_degradation_reason[0] == '\0') {
                            snprintf(pipe->last_degradation_reason,
                                     sizeof(pipe->last_degradation_reason),
                                     "upscaler Vulkan init failed (OOM fallback)");
                        }
                    }
                }
                restore_live_ready_if_active(pipe);
            }
        }

        /* Update RCAS parameters if supported */
        if (pipe->upscaler && pipe->upscaler->apply_rcas) {
            OptiRcasParams rp;
            rp.enabled             = cfg.rcas_enabled;
            rp.color_grade_enabled = cfg.color_grade_enabled;
            rp.hdr_enabled         = ip.hdr_enabled;
            rp._pad                = 0u;
            rp.sharpness           = cfg.rcas_sharpness;
            rp.contrast            = cfg.contrast;
            rp.saturation          = cfg.saturation;
            (void)pipe->upscaler->apply_rcas(pipe->upscaler_state, &rp);
        }

        /* Switch or resize Frame Generation backend cleanly (size to TRUE swapchain dims when captured!) */
        {
            const uint32_t fg_target_w = (have_swap && swap_w > 0u) ? swap_w : ip.output_width;
            const uint32_t fg_target_h = (have_swap && swap_h > 0u) ? swap_h : ip.output_height;
            const int      fg_latched_fail =
                (bd.effective_fg_mode != (uint32_t)OPTI_FG_OFF &&
                 pipe->failed_fg_mode == bd.effective_fg_mode &&
                 pipe->failed_fg_gen == cfg.generation &&
                 pipe->failed_fg_w == fg_target_w &&
                 pipe->failed_fg_h == fg_target_h);
            /* LSFG 4 loads one verified graph pack independent of swapchain size;
             * keep that instance across resolution changes and let prepare_swap_fg
             * fail closed (originals) or resume when the game buffer matches the
             * pack's own graph dimensions. */
            const int      fg_keep_lsfg =
                pipe->fg && pipe->fg_mode == (uint32_t)OPTI_FG_LSFG && pipe->fg_state;
            const int      fg_res_changed =
                (have_swap || have_pub) && pipe->fg &&
                pipe->fg_mode != (uint32_t)OPTI_FG_OFF && !fg_keep_lsfg &&
                (pipe->fg_out_w != fg_target_w || pipe->fg_out_h != fg_target_h);
            if (fg_latched_fail) {
                pipe->fg_oom_disabled = 1u;
                if (pipe->last_degradation_reason[0] == '\0') {
                    snprintf(pipe->last_degradation_reason,
                             sizeof(pipe->last_degradation_reason),
                             "FG Vulkan init failed (OOM disabled)");
                }
            } else if (!pipe->fg || pipe->fg_mode != bd.effective_fg_mode || fg_res_changed) {
                const OptiFgBackend  *nfg = opti_fg_backend_find(bd.effective_fg_mode);
                void                 *nfs = NULL;
                OptiBackendInitParams fg_ip = ip;

                fg_ip.gta_vi_fg = pipe->gta_vi_fg;
                fg_ip.keep_src_dcc = (uint8_t)(pipe->flip_pacer && pipe->flip_pacer->cfg.gy12_active);
                fg_ip.output_width      = fg_target_w;
                fg_ip.output_height     = fg_target_h;
                fg_ip.hdr_enabled       = have_swap ? swap_hdr : ip.hdr_enabled;
                fg_ip.vram_budget_bytes = (budget_snap && budget_snap->free_probe_ok)
                                              ? budget_snap->total_free_bytes
                                              : 0u;

                if (pipe->flip_pacer) {
                    opti_flip_pacer_clear_swap_fg_blocks(pipe->flip_pacer);
                }
                if (!drain_render_inflight(pipe)) return 0;
                if (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF) {
                    if (!opti_gpu_pipeline_drain_gpu(pipe, pipe->gpu_drain_timeout_ms)) {
                        return 0;
                    }
                    /* Exact-HFW generator switch: never release old FSR/LSFG
                     * resources while a render-thread swap_fg reader or pacer
                     * GPU label is still live. Other titles keep their existing
                     * bounded timing behavior. */
                    if (pipe->keep_running_lsfg && pipe->flip_pacer &&
                        !opti_flip_pacer_wait_swap_fg_idle(pipe->flip_pacer, 250u)) {
                        return 0;
                    }
                }
                clear_ring_slots(pipe);
                __atomic_fetch_add(&pipe->stat_real_dispatches,
                                   opti_gpu_fg_real_dispatches(pipe->fg_state),
                                   __ATOMIC_RELAXED);
                if (pipe->fg && pipe->fg->shutdown) {
                    pipe->fg->shutdown(pipe->fg_state);
                }
                pipe->fg            = NULL;
                pipe->fg_state      = NULL;
                pipe->fg_mode       = (uint32_t)OPTI_FG_OFF;
                pipe->fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
                pipe->fg_out_w      = 0u;
                pipe->fg_out_h      = 0u;

                if (nfg && nfg->init) {
                    const int fg_rc = nfg->init(&nfs, &fg_ip);
                    if (fg_rc == 0) {
                        pipe->fg             = nfg;
                        pipe->fg_state       = nfs;
                        pipe->fg_mode        = nfg->mode;
                        pipe->fg_multiplier  = bd.effective_fg_multiplier;
                        pipe->fg_out_w       = fg_target_w;
                        pipe->fg_out_h       = fg_target_h;
                        pipe->failed_fg_mode = (uint32_t)OPTI_FG_OFF;
                    } else {
                        pipe->fg_oom_disabled = 1u;
                        pipe->failed_fg_mode  = bd.effective_fg_mode;
                        pipe->failed_fg_gen   = cfg.generation;
                        pipe->failed_fg_w     = fg_target_w;
                        pipe->failed_fg_h     = fg_target_h;
                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "gpu",
                                       "fg init failed (mode=%u rc=%d %ux%u free=%uM vkres=%d)",
                                       (unsigned)bd.effective_fg_mode,
                                       fg_rc,
                                       (unsigned)fg_target_w,
                                       (unsigned)fg_target_h,
                                       (unsigned)((dmem && dmem->free_probe_ok)
                                                      ? (dmem->total_free_bytes >> 20)
                                                      : 0u),
                                       pipe->vk_ctx ? (int)opti_vk_ctx_last_vk_result(pipe->vk_ctx) : 0);
                        if (pipe->last_degradation_reason[0] == '\0') {
                            snprintf(pipe->last_degradation_reason,
                                     sizeof(pipe->last_degradation_reason),
                                     "FG Vulkan init failed (OOM disabled)");
                        }
                    }
                }
                restore_live_ready_if_active(pipe);
            } else {
                pipe->fg_multiplier = bd.effective_fg_multiplier;
                if (pipe->fg_mode == (uint32_t)OPTI_FG_LSFG) {
                    pipe->fg_out_w = fg_target_w;
                    pipe->fg_out_h = fg_target_h;
                }
            }
        }
        }
    }

    /* If a prior tick deferred a backend switch (clearing live_ready = 0) and the target
     * config/budget later reverted or hit a latched init failure, restore live_ready cleanly. */
    if (!__atomic_load_n(&pipe->live_ready, __ATOMIC_ACQUIRE)) {
        restore_live_ready_if_active(pipe);
    }

    pipe->vram_used_bytes = (pipe->upscaler_type != OPTI_UPSCALER_OFF ? bd.upscaler_vram_bytes : 0u) +
                            (pipe->fg_mode != OPTI_FG_OFF ? bd.fg_vram_bytes : 0u);

prepare_swap_fg:
    /* Pre-record post-tonemap swapchain FG inline PM4 blocks with immutable owned real-frame
     * copies (x2: [0,1] <-> [2,3]; x3: 4-buffer rotation [0,1,2]->[3,0,1]->[2,3,0]->[1,2,3])
     * so Present Worker NEVER flips live game_buf(0/1) directly and NEVER overwrites an
     * actively scanning HDMI buffer! Gracefully falls back to 2-buf x2 if < 4 scanout bufs. */
    if (pipe->flip_pacer) {
        if (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF && have_swap && swap_buf_count >= 2u &&
            !__atomic_load_n(&pipe->flip_pacer->gpu_fault_paused, __ATOMIC_ACQUIRE)) {
            uint32_t sc_count = 0u;
            {
                uint32_t j;
                for (j = 0u; j < OPTI_FLIP_SCANOUT_COUNT; ++j) {
                    if (sc_descs[j].valid && sc_gen_bufs[j] >= 0) {
                        sc_count++;
                    } else {
                        break;
                    }
                }
            }
            const int            is_lsfg     = (pipe->fg_mode == (uint32_t)OPTI_FG_LSFG);
            const uint32_t       disp_hz     = __atomic_load_n(&pipe->flip_pacer->refresh_hz, __ATOMIC_ACQUIRE);
            const int            want_x3     = (pipe->fg_multiplier >= (uint32_t)OPTI_FG_MULT_X3 &&
                                                (pipe->fg_mode == (uint32_t)OPTI_FG_FSR3 || is_lsfg) &&
                                                sc_count >= OPTI_FLIP_SCANOUT_4BUF &&
                                                disp_hz >= 100u);
            const uint32_t       eff_mult    = want_x3 ? (uint32_t)OPTI_FG_MULT_X3 : (uint32_t)OPTI_FG_MULT_X2;
            OptiConfig           fg_cfg      = cfg;
            const int            of_decoupled = (pipe->fg_mode == (uint32_t)OPTI_FG_FSR3 || is_lsfg ||
                                                 !have_pub || !pub_in.motion_vectors.valid) ? 1 : 0;
            const OptiGfx10Desc *mv_ptr      = (!of_decoupled && have_pub) ? &pub_in.motion_vectors : NULL;
            const OptiGfx10Desc *dep_ptr     = (!of_decoupled && have_pub) ? &pub_in.depth : NULL;
            uint32_t             fg_cfg_hash;

            fg_cfg.fg_multiplier = eff_mult;
            fg_cfg_hash = opti_gpu_fg_compute_cfg_hash(
                (!of_decoupled && have_pub) ? &pub_in : NULL, &fg_cfg, swap_hdr);

            if (pipe->fg_multiplier != eff_mult) {
                pipe->fg_multiplier = eff_mult;
            }
            {
                const uint32_t order_gen = __atomic_load_n(&pipe->flip_pacer->swap_order_gen, __ATOMIC_ACQUIRE);
                const uint64_t cut_seq   = opti_flip_pacer_cut_seq(pipe->flip_pacer);
                /* LSFG progress comes only from actual real-game flips handled by the pacer;
                 * worker ticks, scaler dispatches, and input publications never advance it. */
                const uint64_t lsfg_token = is_lsfg
                                                ? opti_flip_pacer_real_flip_seq(pipe->flip_pacer)
                                                : 0u;
                uint32_t       lsfg_pack_w = 0u;
                uint32_t       lsfg_pack_h = 0u;
                uint32_t       lsfg_flow   = 0u;
                int            lsfg_pack_known = 0;
                int            lsfg_dims_ok = 0;
                int            lsfg_reconfig = 0;
                int            lsfg_need = 0;
                int            lsfg_restart = 0;
                int            need_build = 0;
                uint32_t      *build_words = pipe->fg_tmp_words;
                uint32_t       build_cap   = OPTI_FLIP_FG_MAX_WORDS - 64u;

                if (is_lsfg) {
                    lsfg_pack_known = opti_gpu_fg_lsfg_pack_info(pipe->fg_state,
                                                                  &lsfg_pack_w,
                                                                  &lsfg_pack_h,
                                                                  &lsfg_flow);
                    /* The verified pack is matched to the actual game swapchain
                     * buffer, never to the monitor/VideoOut output resolution. */
                    lsfg_dims_ok = (lsfg_pack_known && have_swap &&
                                    swap_w > 0u && swap_h > 0u &&
                                    swap_w == lsfg_pack_w && swap_h == lsfg_pack_h);
                    lsfg_reconfig = (pipe->lsfg_last_swap_gen != swap_gen ||
                                     pipe->lsfg_last_order_gen != order_gen ||
                                     pipe->lsfg_last_cfg_hash != fg_cfg_hash ||
                                     pipe->lsfg_last_hdr != swap_hdr ||
                                     pipe->lsfg_last_cut_seq != cut_seq);
                    if (lsfg_token != 0u && sc_count >= OPTI_FLIP_SCANOUT_MIN &&
                        lsfg_dims_ok) {
                        if (lsfg_reconfig || lsfg_token != pipe->lsfg_built_token) {
                            lsfg_need = 1;
                        }
                    }
                    if (lsfg_need) {
                        char st_chk[128];
                        opti_gpu_fg_status_text(pipe->fg_state, st_chk, sizeof(st_chk));
                        if (strstr(st_chk, "unavailable")) {
                            lsfg_need = 0;
                        }
                    }
                    if (lsfg_need) {
                        if (!pipe->lsfg_tmp_words) {
                            pipe->lsfg_tmp_words = (uint32_t *)calloc((size_t)OPTI_FLIP_LSFG_MAX_WORDS,
                                                                      sizeof(uint32_t));
                            if (!pipe->lsfg_tmp_words) {
                                lsfg_need = 0;
                            } else {
                                pipe->lsfg_tmp_cap = OPTI_FLIP_LSFG_MAX_WORDS;
                            }
                        }
                        if (pipe->lsfg_tmp_words && pipe->lsfg_tmp_cap > 64u) {
                            build_words = pipe->lsfg_tmp_words;
                            build_cap   = pipe->lsfg_tmp_cap - 64u;
                        } else {
                            lsfg_need = 0;
                        }
                    }
                    if (lsfg_need) {
                        if (lsfg_reconfig) {
                            lsfg_restart = 1;
                        } else if (pipe->lsfg_built_token != 0u) {
                            const uint64_t now_inj =
                                __atomic_load_n(&pipe->flip_pacer->stat_flip_fg_injected, __ATOMIC_ACQUIRE);
                            if (now_inj <= pipe->lsfg_built_injected) {
                                lsfg_restart = 1; /* previous graph step never reached the GPU */
                            }
                        }
                    }
                    need_build = lsfg_need;
                } else {
                    need_build = (sc_count >= OPTI_FLIP_SCANOUT_MIN &&
                                  opti_flip_pacer_needs_swap_fg_rebuild(pipe->flip_pacer,
                                                                        pipe->fg_mode,
                                                                        eff_mult,
                                                                        fg_cfg_hash,
                                                                        mv_ptr,
                                                                        dep_ptr));
                }
                if (need_build) {
                    uint32_t       cur;
                    uint32_t       rot;
                    uint32_t       built_ok  = 0u;
                    const uint32_t rot_count = want_x3
                                                   ? ((sc_count >= OPTI_FLIP_SCANOUT_COUNT)
                                                          ? 2u
                                                          : OPTI_FLIP_SWAP_FG_ROTATIONS)
                                                   : ((sc_count >= OPTI_FLIP_SCANOUT_COUNT)
                                                          ? 3u
                                                          : OPTI_FLIP_SWAP_FG_PARITIES);
                    const uint32_t expect_n  = swap_buf_count * rot_count;
                    const uint64_t mk_va     = (sync_fence_va(pipe) != 0u) ? (sync_fence_va(pipe) + 0x48u) : 0u;
                    _Static_assert(sizeof(pipe->fg_tmp_words) / sizeof(pipe->fg_tmp_words[0]) >= OPTI_FLIP_FG_MAX_WORDS,
                                   "fg_tmp_words must hold OPTI_FLIP_FG_MAX_WORDS");
                    const int update_ok = is_lsfg
                                              ? opti_flip_pacer_begin_lsfg_update(pipe->flip_pacer)
                                              : opti_flip_pacer_begin_swap_fg_update(pipe->flip_pacer);

                    if (update_ok && is_lsfg &&
                        !opti_gpu_fg_lsfg_begin_frame(pipe->fg_state, lsfg_token, lsfg_restart,
                                                      swap_hdr, eff_mult)) {
                        opti_gpu_fg_lsfg_abort_frame(pipe->fg_state);
                    } else if (update_ok) {
                        for (cur = 0u; cur < swap_buf_count && cur < OPTI_FLIP_MAX_SWAP_BUFS; ++cur) {
                            const int32_t  obs_prev =
                                __atomic_load_n(&pipe->flip_pacer->observed_prev_slot[cur], __ATOMIC_ACQUIRE);
                            const uint32_t prev =
                                (obs_prev >= 0 && (uint32_t)obs_prev < swap_buf_count && (uint32_t)obs_prev != cur)
                                    ? (uint32_t)obs_prev
                                    : ((cur + swap_buf_count - 1u) % swap_buf_count);
                            for (rot = 0u; rot < rot_count; ++rot) {
                                uint32_t             out_idx0;
                                uint32_t             out_idx1 = 0u;
                                int32_t              real_idx = -1;
                                const OptiGfx10Desc *out0;
                                const OptiGfx10Desc *out1     = NULL;
                                const OptiGfx10Desc *out_real = NULL;
                                const uint32_t       fg_slot  = cur * rot_count + rot;
                                uint32_t             n;
                                uint32_t             adds_out = want_x3 ? 2u : 1u;

                                if (want_x3 && sc_count >= OPTI_FLIP_SCANOUT_COUNT) {
                                    /* 6-buffer 2 completely disjoint x3 triples: rot0:[0,1,2], rot1:[3,4,5] */
                                    const uint32_t base = rot * 3u;
                                    out_idx0 = base;
                                    out_idx1 = base + 1u;
                                    real_idx = (int32_t)(base + 2u);
                                    out1     = &sc_descs[out_idx1];
                                    out_real = &sc_descs[real_idx];
                                } else if (want_x3) {
                                    /* 4-buffer fallback x3 rotation: rot0:[0,1,2] rot1:[3,0,1] rot2:[2,3,0] rot3:[1,2,3] */
                                    const uint32_t base = (rot * 3u) % OPTI_FLIP_SCANOUT_4BUF;
                                    out_idx0 = base;
                                    out_idx1 = (base + 1u) % OPTI_FLIP_SCANOUT_4BUF;
                                    real_idx = (int32_t)((base + 2u) % OPTI_FLIP_SCANOUT_4BUF);
                                    out1     = &sc_descs[out_idx1];
                                    out_real = &sc_descs[real_idx];
                                } else if (sc_count >= OPTI_FLIP_SCANOUT_4BUF) {
                                    /* 6-buffer (3 disjoint pairs: [0,1],[2,3],[4,5]) or 4-buffer (2 pairs: [0,1],[2,3]) */
                                    out_idx0 = rot * 2u;
                                    real_idx = (int32_t)(rot * 2u + 1u);
                                    out_real = &sc_descs[real_idx];
                                } else {
                                    /* Tight 2-buffer fallback: par0:[gen=0], par1:[gen=1] */
                                    out_idx0 = rot;
                                }
                                out0 = &sc_descs[out_idx0];
                                if (is_lsfg) {
                                    out_real = NULL;
                                    real_idx = -1;
                                }

                                n = opti_gpu_fg_prepare_swapchain_block_ex2(
                                    pipe->fg_state,
                                    have_pub ? &pub_in : NULL,
                                    &fg_cfg,
                                    fg_slot,
                                    &swap_descs[prev],
                                    &swap_descs[cur],
                                    out0,
                                    out1,
                                    out_real,
                                    swap_w,
                                    swap_h,
                                    swap_hdr,
                                    mk_va,
                                    ++pipe->fence_counter,
                                    build_words,
                                    build_cap,
                                    &adds_out);
                                if (is_lsfg) {
                                    if (n > 0u &&
                                        opti_flip_pacer_set_swap_fg_slot_real_ex(
                                            pipe->flip_pacer,
                                            cur,
                                            rot,
                                            swap_start_idx + (int32_t)prev,
                                            adds_out > 0u ? sc_gen_bufs[out_idx0] : -1,
                                            adds_out >= 2u ? sc_gen_bufs[out_idx1] : -1,
                                            -1,
                                            build_words,
                                            n,
                                            (uint8_t)adds_out,
                                            1u)) {
                                        built_ok++;
                                    }
                                } else if (n > 0u &&
                                           opti_flip_pacer_set_swap_fg_slot_real(
                                               pipe->flip_pacer,
                                               cur,
                                               rot,
                                               swap_start_idx + (int32_t)prev,
                                               sc_gen_bufs[out_idx0],
                                               want_x3 ? sc_gen_bufs[out_idx1] : -1,
                                               (real_idx >= 0) ? sc_gen_bufs[real_idx] : -1,
                                               build_words,
                                               n)) {
                                    built_ok++;
                                }
                            }
                        }
                        if (is_lsfg && built_ok == 0u) {
                            opti_gpu_fg_lsfg_abort_frame(pipe->fg_state);
                            set_preserved_frames_reason(
                                pipe->last_degradation_reason,
                                sizeof(pipe->last_degradation_reason),
                                "LSFG 4 block build failed (swapchain descriptors)");
                        }
                        opti_flip_pacer_commit_swap_fg_update(
                            pipe->flip_pacer,
                            swap_gen,
                            pipe->fg_mode,
                            eff_mult,
                            fg_cfg_hash,
                            mv_ptr,
                            dep_ptr,
                            is_lsfg ? (uint8_t)(built_ok > 0u ? 1u : 0u)
                                    : (uint8_t)(built_ok == expect_n ? 1u : 0u));
                        if (is_lsfg && built_ok > 0u) {
                            pipe->lsfg_built_token    = lsfg_token;
                            pipe->lsfg_built_injected =
                                __atomic_load_n(&pipe->flip_pacer->stat_flip_fg_injected, __ATOMIC_ACQUIRE);
                            pipe->lsfg_last_swap_gen  = swap_gen;
                            pipe->lsfg_last_order_gen = order_gen;
                            pipe->lsfg_last_cfg_hash  = fg_cfg_hash;
                            pipe->lsfg_last_hdr       = swap_hdr;
                            pipe->lsfg_last_cut_seq   = cut_seq;
                        }
                    } else {
                        /* GPU has not retired prior swap_fg block/reader yet: defer cleanly. */
                        __atomic_fetch_add(&pipe->stat_gpu_drain_defers, 1u, __ATOMIC_RELAXED);
                    }
                }
                if (is_lsfg && pipe->fg_state) {
                    char st[128];
                    opti_gpu_fg_status_text(pipe->fg_state, st, sizeof(st));
                    snprintf(pipe->lsfg_status, sizeof(pipe->lsfg_status), "%s", st);
                    if (st[0] && strstr(st, "unavailable")) {
                        set_preserved_frames_reason(pipe->last_degradation_reason,
                                                    sizeof(pipe->last_degradation_reason), st);
                    } else if (have_swap && lsfg_pack_known &&
                               (swap_w != lsfg_pack_w || swap_h != lsfg_pack_h)) {
                        char mismatch[96];
                        snprintf(mismatch, sizeof(mismatch),
                                 "LSFG4: pack %ux%u != game buffer %ux%u",
                                 (unsigned)lsfg_pack_w, (unsigned)lsfg_pack_h,
                                 (unsigned)swap_w, (unsigned)swap_h);
                        set_preserved_frames_reason(pipe->last_degradation_reason,
                                                    sizeof(pipe->last_degradation_reason), mismatch);
                    }
                    if (fg_cfg.fg_hud_protect != 0u) {
                        if (!pipe->lsfg_hud_logged) {
                            pipe->lsfg_hud_logged = 1u;
                            opti_core_logf((uint8_t)OPTI_LOG_WARN, "lsfg4",
                                           "HUD Protection is not supported by the verified LSFG 4 graph pack "
                                           "(no UI masks); setting is preserved for other generators");
                        }
                        if (pipe->last_degradation_reason[0] == '\0') {
                            snprintf(pipe->last_degradation_reason,
                                     sizeof(pipe->last_degradation_reason),
                                     "LSFG 4: HUD Protection unsupported by verified pack");
                        }
                    }
                }
            }
        } else if (pipe->fg_mode == (uint32_t)OPTI_FG_OFF) {
            opti_flip_pacer_clear_swap_fg_blocks(pipe->flip_pacer);
        }
        if (cfg.upscaler == (uint32_t)OPTI_UPSCALER_OFF) {
            opti_flip_pacer_reset_3d_seq(pipe->flip_pacer);
        }
    }

    if (swap_only) return 0;

    /* Refresh truthful capability-based GPU readiness flags (independent of active mode
     * so Safe Reset -> OFF never deadlocks Web UI backend/FG buttons!) */
    {
        const int        vk_ok  = opti_vk_ctx_is_ready(pipe->vk_ctx);
        const int        up_spv = opti_gpu_embedded_shaders_ready();
        const int        fg_spv = opti_gpu_fg_shaders_ready();
        OptiCustomMlInfo ml_info;

        const int ml_eligible =
            (pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML ||
             pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL ||
             pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP)
                ? 1
                : 0;

        opti_gpu_upscaler_get_ml_info(ml_eligible ? pipe->upscaler_state : NULL, &ml_info);

        pipe->readiness.ps5vk_linked       = (uint8_t)(vk_ok ? 1u : 0u);
        pipe->readiness.fsr3_ready         = (uint8_t)((vk_ok && up_spv) ? 1u : 0u);
        pipe->readiness.fsr31_sharp_ready  = (uint8_t)((vk_ok && up_spv) ? 1u : 0u);
        pipe->readiness.fsr4_full_ready    = (uint8_t)((vk_ok && up_spv) ? 1u : 0u);
        pipe->readiness.fg_ready           = (uint8_t)((vk_ok && fg_spv) ? 1u : 0u);
        pipe->readiness.custom_ml_loaded   = ml_info.loaded;
        pipe->readiness.custom_ml_fp16     = (uint8_t)((ml_info.fp16_active ||
                                                        opti_vk_ctx_fp16_storage_ready(pipe->vk_ctx) ||
                                                        opti_vk_ctx_fp16_arith_ready(pipe->vk_ctx))
                                                           ? 1u
                                                           : 0u);
        pipe->readiness.custom_ml_steps    = ml_info.step_count;
        pipe->readiness.custom_ml_vram_mib = ml_info.vram_mib;
        memset(pipe->readiness.custom_ml_detail, 0, sizeof(pipe->readiness.custom_ml_detail));
        if (ml_info.detail[0] != '\0') {
            size_t dlen = strlen(ml_info.detail);
            if (dlen >= sizeof(pipe->readiness.custom_ml_detail)) {
                dlen = sizeof(pipe->readiness.custom_ml_detail) - 1u;
            }
            memcpy(pipe->readiness.custom_ml_detail, ml_info.detail, dlen);
            pipe->readiness.custom_ml_detail[dlen] = '\0';
        }
        pipe->readiness.real_dispatches    =
            __atomic_load_n(&pipe->stat_real_dispatches, __ATOMIC_RELAXED) +
            opti_gpu_upscaler_real_dispatches(pipe->upscaler_state) +
            opti_gpu_fg_real_dispatches(pipe->fg_state);
    }

    /* Parity-aware associative ring pre-recording (up to 4 unique ping-pong T# keys across
     * even/odd history parities; strictly verifies GPU tail_fence retirement before reusing DONE slots!) */
    {
        if (have_pub &&
            __atomic_load_n(&pipe->live_ready, __ATOMIC_ACQUIRE) &&
            pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF
#ifdef __PROSPERO__
            && pub_in.color.valid && pub_in.output.valid
#endif
        ) {
            /* DRS can exceed the reconstruction grid. Do not evict usable slots
             * for a block prepare would always reject. Check actual backend
             * state so a full-size fallback still accepts large inputs. */
            const int check_recon = pipe->upscaler == &g_opti_backend_fsr4_full && pipe->upscaler_recon;
            if (check_recon && !opti_gpu_recon_accepts_input(pipe->upscaler_state, &pub_in)) return 0;
            OptiPipelineKey *active_keys   = pipe->worker_active_keys;
            OptiFrameInputs *active_inputs = pipe->worker_active_inputs;
            uint32_t        n_keys = 0u;
            uint32_t        i;
            const uint32_t  want_cfg_hash = upscaler_cfg_hash(&cfg);
            const uint64_t  use_seq       = __atomic_load_n(&pipe->ring_use_seq, __ATOMIC_ACQUIRE);
            uint64_t        next_seq      = __atomic_load_n(&pipe->ring_built_seq, __ATOMIC_ACQUIRE);

            if (next_seq + 1u < use_seq) {
                next_seq = use_seq - 1u;
            }

            /* Filter recently seen T# keys to those matching the active upscaler output dimensions,
             * always placing active pub_key at active_keys[0] so DRS history never starves it! */
            {
                const int pub_ok =
                    !(pipe->upscaler_out_w > 0u && pipe->upscaler_out_h > 0u &&
                      pub_key.output_width > 0u && pub_key.output_height > 0u &&
                      (pub_key.output_width != pipe->upscaler_out_w ||
                       pub_key.output_height != pipe->upscaler_out_h));
                if (pub_ok) {
                    active_keys[0]   = pub_key;
                    active_inputs[0] = pub_in;
                    n_keys           = 1u;
                }
                for (i = 0u; i < seen_n && i < OPTI_GPU_RECENT_KEYS && n_keys < OPTI_GPU_RECENT_KEYS; ++i) {
                    if (pipe->upscaler_out_w > 0u && pipe->upscaler_out_h > 0u &&
                        seen_keys[i].output_width > 0u && seen_keys[i].output_height > 0u &&
                        (seen_keys[i].output_width != pipe->upscaler_out_w ||
                         seen_keys[i].output_height != pipe->upscaler_out_h)) {
                        continue;
                    }
                    if (check_recon && !opti_gpu_recon_accepts_input(pipe->upscaler_state, &seen_inputs[i]))
                        continue;
                    if (n_keys > 0u && keys_equal(&seen_keys[i], &active_keys[0])) {
                        continue;
                    }
                    active_keys[n_keys]   = seen_keys[i];
                    active_inputs[n_keys] = seen_inputs[i];
                    n_keys++;
                }
                if (n_keys == 0u) {
                    active_keys[0]   = pub_key;
                    active_inputs[0] = pub_in;
                    n_keys           = 1u;
                }
            }

            /* Pass 1: refresh any stale READY slots (cfg_hash / backend / build_id changed)
             * in ascending seq order via atomic CAS READY -> EMPTY */
            {
                uint32_t stale_idx[OPTI_GPU_RING_SLOTS];
                uint32_t stale_n = 0u;
                for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
                    const OptiRingSlot *s = &pipe->slots[i];
                    if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                        (s->backend_type != pipe->upscaler_type ||
                         s->build_id != pipe->build_id ||
                         s->cfg_hash != want_cfg_hash)) {
                        stale_idx[stale_n++] = i;
                    }
                }
                for (i = 1u; i < stale_n; ++i) {
                    const uint32_t cur_s = stale_idx[i];
                    uint32_t       j     = i;
                    while (j > 0u && pipe->slots[stale_idx[j - 1u]].seq > pipe->slots[cur_s].seq) {
                        stale_idx[j] = stale_idx[j - 1u];
                        j--;
                    }
                    stale_idx[j] = cur_s;
                }
                for (i = 0u; i < stale_n; ++i) {
                    const uint32_t sidx = stale_idx[i];
                    OptiRingSlot  *s    = &pipe->slots[sidx];
                    int            expected = (int)OPTI_SLOT_READY;
                    const int      kmatch   = key_in_active_list(&s->key, active_keys, n_keys);
                    if (__atomic_compare_exchange_n(&s->state, &expected, (int)OPTI_SLOT_EMPTY,
                                                    0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        if (kmatch >= 0) {
                            next_seq++;
                            (void)worker_build_slot_at(pipe, sidx, next_seq,
                                                       &active_keys[kmatch], &active_inputs[kmatch],
                                                       &cfg, want_cfg_hash);
                        }
                    }
                }
            }

            /* Pass 2: ensure target READY coverage per (active_key, history_parity).
             * 16-slot ring (8/parity):
             *  - active_keys[0] (pub_key): target_pub = 3 READY/parity (6 total = 200 ms GPU headroom!)
             *  - historical keys k >= 1:   target_other = (n_keys <= 3) ? 2 : 1 READY/parity. */
            {
                const uint32_t target_pub   = 3u;
                const uint32_t target_other = (n_keys <= 3u) ? 2u : 1u;
                const uint32_t start_par    = __atomic_load_n(&pipe->next_hist_parity, __ATOMIC_ACQUIRE) & 1u;
                uint32_t       round;
                uint32_t       p_off;
                uint32_t       k;

                for (round = 0u; round < target_pub; ++round) {
                    for (p_off = 0u; p_off < 2u; ++p_off) {
                        const uint32_t par = (start_par + p_off) & 1u;
                        for (k = 0u; k < n_keys; ++k) {
                            const uint32_t key_target = (k == 0u) ? target_pub : target_other;
                            uint32_t       ready_cnt  = 0u;
                            uint32_t       idx;
                            if (round >= key_target) {
                                continue;
                            }
                            for (idx = par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
                                const OptiRingSlot *s = &pipe->slots[idx];
                                if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                                    s->backend_type == pipe->upscaler_type &&
                                    s->build_id == pipe->build_id &&
                                    s->cfg_hash == want_cfg_hash &&
                                    slot_covers_key(pipe, idx, s, &active_keys[k])) {
                                    ready_cnt++;
                                }
                            }
                            if (ready_cnt > round || ready_cnt >= key_target) {
                                continue;
                            }
                            {
                                const int vidx = worker_claim_victim_slot(
                                    pipe, par, active_keys, n_keys, want_cfg_hash,
                                    target_pub, target_other,
                                    (k == 0u) ? &active_keys[0] : NULL, ready_cnt);
                                if (vidx < 0) {
                                    continue;
                                }
                                next_seq++;
                                if (worker_build_slot_at(pipe, (uint32_t)vidx, next_seq,
                                                         &active_keys[k], &active_inputs[k],
                                                         &cfg, want_cfg_hash) != 0) {
                                    next_seq--;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

/* =========================================================================
 * HOT RENDER-THREAD CALLBACKS (STRICTLY lock-free, zero-alloc, zero-syscall!)
 * ========================================================================= */
void opti_gpu_on_frame_before(void *user, const OptiFrameInputs *inputs) {
    /*
     * Strictly read-only pre-upscaler hook: never mutates const inputs or
     * overwrites the game's DCB before its own upscaler records commands.
     */
    (void)user;
    (void)inputs;
}

int opti_gpu_on_frame_after(void *user, OptiFrameInputs *inputs) {
    OptiGpuPipeline *pipe        = (OptiGpuPipeline *)user;
    OptiPipelineKey  key;
    OptiConfig       rt_cfg;
    OptiRingSlot    *slot        = NULL;
    uint64_t         use_seq     = 0u;
    uint64_t         frame_ts_ns = 0u;
    uint64_t         prev_ts_hd  = 0u;
    uint64_t         prev_ts_tl  = 0u;
    int              prev_ts_ok  = 0;
    int              inserted    = 0;
    uint32_t        *orig_end    = NULL;
    uint32_t        *orig_lo     = NULL;
    uint32_t        *orig_hi     = NULL;
    int              tries;

    if (!pipe || !inputs) {
        return 0;
    }
    inputs->dcb_split_ib_va     = 0u;
    inputs->dcb_split_ib_words  = 0u;
    inputs->dcb_split_skip_orig = 0u;
    inputs->dcb_split_coalesced = 0u;

    __atomic_fetch_add(&pipe->stat_frames, 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&pipe->stat_mv_valid, inputs->motion_vectors.valid ? 1u : 0u, __ATOMIC_RELEASE);
    if (pipe->flip_pacer != NULL) {
        opti_flip_pacer_notify_3d_frame(pipe->flip_pacer);
    }

    /* Ensure every frame carries a valid monotonic timestamp (zero-syscall TSC on PS5) */
    frame_ts_ns = (inputs->timestamp_ns != 0u) ? inputs->timestamp_ns : rt_now_ns(pipe);
    if (inputs->timestamp_ns == 0u) {
        inputs->timestamp_ns = frame_ts_ns;
    }

    /* Publish live T# key, up to 4 unique ping-pong keys, & inputs to worker via lock-free seqlock */
    build_key_from_inputs(inputs, &key);
    {
        uint32_t s = __atomic_load_n(&pipe->pub_seq, __ATOMIC_RELAXED);
        uint32_t k_idx;
        int      found_k = -1;
        s                = (s + 1u) | 1u;
        __atomic_store_n(&pipe->pub_seq, s, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        pipe->pub_key         = key;
        pipe->pub_inputs      = *inputs;
        pipe->pub_frame_index = inputs->frame_index > 0u
                                    ? inputs->frame_index
                                    : __atomic_load_n(&pipe->stat_frames, __ATOMIC_RELAXED);
        for (k_idx = 0u; k_idx < pipe->seen_count && k_idx < OPTI_GPU_RECENT_KEYS; ++k_idx) {
            if (keys_equal(&pipe->seen_keys[k_idx], &key)) {
                found_k = (int)k_idx;
                break;
            }
        }
        if (found_k >= 0) {
            pipe->seen_inputs[found_k] = *inputs;
        } else {
            const uint32_t dst_k = pipe->seen_write % OPTI_GPU_RECENT_KEYS;
            pipe->seen_keys[dst_k]   = key;
            pipe->seen_inputs[dst_k] = *inputs;
            pipe->seen_write++;
            if (pipe->seen_count < OPTI_GPU_RECENT_KEYS) {
                pipe->seen_count++;
            }
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&pipe->pub_seq, s + 1u, __ATOMIC_RELEASE);
    }

    /* Increment inflight BEFORE reading paused / live_ready (seq_cst Dekker guard) */
    __atomic_fetch_add(&pipe->inflight, 1, __ATOMIC_SEQ_CST);

    if (__atomic_load_n(&pipe->paused, __ATOMIC_SEQ_CST) ||
        !__atomic_load_n(&pipe->live_ready, __ATOMIC_SEQ_CST) ||
        (pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_OFF &&
         pipe->fg_mode == (uint32_t)OPTI_FG_OFF) ||
        read_active_cfg_rt(pipe, &rt_cfg) != 0) {
        /* Still record CPU frame-time sample so real_fps/frame_time_ms remain live when OFF */
        OptiGpuFrameSample smp;
        memset(&smp, 0, sizeof(smp));
        smp.frame_id  = inputs->frame_index;
        smp.cpu_ts_ns = frame_ts_ns;
        opti_gpu_telem_record(&pipe->telemetry, &smp);
        __atomic_fetch_sub(&pipe->inflight, 1, __ATOMIC_SEQ_CST);
        return 0;
    }

    /* Propagate camera-cut / reset signals cleanly to Flip Pacer so swapchain FG holds real-only */
    if (inputs->reset && pipe->flip_pacer != NULL) {
        opti_flip_pacer_notify_camera_cut(pipe->flip_pacer);
    }

    /* When Upscaler == OFF (FG-only mode) or raw color/output T# descriptors are absent
     * (e.g. PS5 Pro pssr_got hook under ANY upscaler setting), leave the game's original
     * upscaler untouched, run FG cut/frame accounting, and record real-FPS telemetry cleanly
     * without futile ring misses or spurious cut-hold skips! */
    {
        const int invalid_view = pipe->guard_scale_view &&
            (pipe->upscaler_type == OPTI_UPSCALER_FSR31 ||
             pipe->upscaler_type == OPTI_UPSCALER_FSR31_SHARP ||
             pipe->upscaler_type == OPTI_UPSCALER_FSR4_FULL) &&
            (!opti_view_fits(&key.color, key.render_width, key.render_height) ||
             !opti_view_fits(&key.output, key.output_width, key.output_height));
        const int no_raw_up_descs = !inputs->color.valid || !inputs->output.valid || invalid_view;
        const int pssr_noop =
            (pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_PSSR &&
             !rt_cfg.rcas_enabled && !rt_cfg.color_grade_enabled &&
             rt_cfg.split_compare_pct == 0u)
                ? 1
                : 0;
        const int upscaler_passthrough =
            (pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_OFF) ||
            pssr_noop || invalid_view ||
#ifdef __PROSPERO__
            no_raw_up_descs;
#else
            ((pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_PSSR ||
              inputs->adapter_kind == (uint8_t)OPTI_ADAPTER_PSSR) &&
             no_raw_up_descs);
#endif
        if (upscaler_passthrough) {
            if (__atomic_exchange_n(&pipe->reset_requested, 0, __ATOMIC_ACQ_REL)) {
                inputs->reset = 1u;
                __atomic_fetch_add(&pipe->stat_resets, 1u, __ATOMIC_RELAXED);
                if (pipe->flip_pacer != NULL) {
                    opti_flip_pacer_notify_camera_cut(pipe->flip_pacer);
                }
            }
            if (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF && pipe->fg->generate_frame &&
                (pipe->flip_pacer == NULL ||
                 (!no_raw_up_descs &&
                  opti_flip_pacer_is_active(pipe->flip_pacer) &&
                  __atomic_load_n(&pipe->flip_pacer->buffers_registered, __ATOMIC_ACQUIRE) != 0u &&
                  __atomic_load_n(&pipe->flip_pacer->swap_fg_ready, __ATOMIC_ACQUIRE) != 0u))) {
                uint32_t       sub;
                const uint32_t mult = pipe->fg_multiplier >= 2u ? pipe->fg_multiplier : 2u;
                for (sub = 1u; sub < mult; ++sub) {
                    const int fg_rc = pipe->fg->generate_frame(pipe->fg_state, inputs,
                                                               &rt_cfg, sub, mult);
                    if (fg_rc == 0) {
                        __atomic_fetch_add(&pipe->stat_fg_generated, 1u, __ATOMIC_RELAXED);
                    } else if (fg_rc == 1) {
                        __atomic_fetch_add(&pipe->stat_fg_skipped_cut, 1u, __ATOMIC_RELAXED);
                        break;
                    }
                }
            }
            {
                OptiGpuFrameSample smp;
                const int          fg_live = (pipe->fg_mode != (uint32_t)OPTI_FG_OFF && !inputs->reset) &&
                                             (pipe->flip_pacer == NULL ||
                                              (opti_flip_pacer_is_active(pipe->flip_pacer) &&
                                               __atomic_load_n(&pipe->flip_pacer->swap_fg_ready, __ATOMIC_ACQUIRE) != 0u));
                memset(&smp, 0, sizeof(smp));
                smp.frame_id        = inputs->frame_index;
                smp.cpu_ts_ns       = frame_ts_ns;
                smp.generated_count = fg_live
                                          ? (pipe->fg_multiplier > 1u ? pipe->fg_multiplier - 1u : 0u)
                                          : 0u;
                opti_gpu_telem_record(&pipe->telemetry, &smp);
            }
            __atomic_fetch_sub(&pipe->inflight, 1, __ATOMIC_SEQ_CST);
            return 0;
        }
    }

    /* Early ironclad fail-closed check for sealed-DCB paths:
     *  - Branch D (dcb_split_mode == 1): B8-safe top-level IB1 split (zero game DCB mutation,
     *    zero PKT3_INDIRECT_BUFFER CALL) — allowed on PS5 & host for DCB with call_depth <= 1!
     *  - Legacy Branch C (dcb_split_mode == 0 && dcb_splice_pkt != NULL): on __PROSPERO__,
     *    Hardware Invariant B8 refuses PKT3_INDIRECT_BUFFER CALL into title DMEM. */
    if (inputs->agc_dcb == NULL &&
        inputs->dcb_ptr_after == NULL &&
        (inputs->dcb_split_mode != 0u || inputs->dcb_splice_pkt != NULL)) {
        int refuse_splice;
        if (inputs->dcb_split_mode != 0u) {
            refuse_splice = (inputs->dcb_splice_queue != (uint8_t)OPTI_SPLICE_QUEUE_DCB ||
                             inputs->dcb_splice_depth > 1u);
        } else {
#ifdef __PROSPERO__
            refuse_splice = 1;
#else
            refuse_splice = (inputs->dcb_splice_queue != (uint8_t)OPTI_SPLICE_QUEUE_DCB ||
                             inputs->dcb_splice_depth != 0u);
#endif
        }
        if (refuse_splice) {
            OptiGpuFrameSample smp;
            memset(&smp, 0, sizeof(smp));
            smp.frame_id  = inputs->frame_index;
            smp.cpu_ts_ns = frame_ts_ns;
            opti_gpu_telem_record(&pipe->telemetry, &smp);
#ifdef __PROSPERO__
            if (inputs->dcb_split_mode == 0u) {
                __atomic_store_n(&g_b8_refused_seen, 1u, __ATOMIC_RELEASE);
            }
#endif
            __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
            __atomic_fetch_sub(&pipe->inflight, 1, __ATOMIC_SEQ_CST);
            return 0;
        }
    }

    /* Parity-aware associative match across want_par slots:
     *  - Pass 1: exact T# key match (zero behavior change on fixed ping-pong engines like RAGE)
     *  - Pass 2: dynamic in-place T# descriptor patching for rotating transient pools (UE5 RDG) */
    {
        /* Active 1800p reconstruction accepts only inputs up to 3200x1800 at
         * 3840x2160 output. Reject before choosing or patching any slot so an
         * older UBO, key or descriptor table can never be reused for a larger
         * view. Other modes keep their existing slot matching. */
        const int recon_reject = pipe->upscaler == &g_opti_backend_fsr4_full &&
            pipe->upscaler_recon && pipe->upscaler_state != NULL &&
            !opti_gpu_recon_accepts_input(pipe->upscaler_state, inputs);
        const uint32_t want_par = __atomic_load_n(&pipe->next_hist_parity, __ATOMIC_ACQUIRE) & 1u;
        use_seq                 = __atomic_load_n(&pipe->ring_use_seq, __ATOMIC_ACQUIRE);
        for (tries = 0; tries < 2 && !recon_reject; ++tries) {
            OptiRingSlot *best     = NULL;
            uint64_t      best_seq = UINT64_MAX;
            uint32_t      idx;
            for (idx = want_par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
                OptiRingSlot *cand = &pipe->slots[idx];
                if (__atomic_load_n(&cand->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                    cand->backend_type == pipe->upscaler_type &&
                    cand->build_id == pipe->build_id &&
                    keys_equal(&cand->key, &key) &&
                    cand->seq < best_seq) {
                    best     = cand;
                    best_seq = cand->seq;
                }
            }
            if (!best) {
                break;
            }
            {
                int expected = (int)OPTI_SLOT_READY;
                if (__atomic_compare_exchange_n(&best->state, &expected, (int)OPTI_SLOT_IN_USE,
                                                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    slot = best;
                    break;
                }
            }
        }
        if (!slot && !recon_reject && key.color.valid && key.output.valid) {
            for (tries = 0; tries < 2; ++tries) {
                OptiRingSlot *best     = NULL;
                uint64_t      best_seq = UINT64_MAX;
                uint32_t      idx;
                for (idx = want_par; idx < OPTI_GPU_RING_SLOTS; idx += 2u) {
                    OptiRingSlot *cand = &pipe->slots[idx];
                    if (__atomic_load_n(&cand->state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                        cand->backend_type == pipe->upscaler_type &&
                        cand->build_id == pipe->build_id &&
                        cand->key.output_width == key.output_width &&
                        cand->key.output_height == key.output_height &&
                        opti_gpu_upscaler_slot_can_patch_t(pipe->upscaler_state,
                                                           idx,
                                                           key.depth.valid,
                                                           key.mv.valid) &&
                        cand->seq < best_seq) {
                        best     = cand;
                        best_seq = cand->seq;
                    }
                }
                if (!best) {
                    break;
                }
                {
                    int expected = (int)OPTI_SLOT_READY;
                    if (__atomic_compare_exchange_n(&best->state, &expected, (int)OPTI_SLOT_IN_USE,
                                                    0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        const uint32_t bidx = (uint32_t)(best - pipe->slots);
                        if (opti_gpu_upscaler_patch_slot_t_rt(pipe->upscaler_state, bidx, inputs) == 0) {
                            best->key = key;
                            slot      = best;
                            break;
                        }
                        __atomic_store_n(&best->state, (int)OPTI_SLOT_READY, __ATOMIC_RELEASE);
                        break;
                    }
                }
            }
        }
    }

    if (!slot) {
        OptiGpuFrameSample smp;
        memset(&smp, 0, sizeof(smp));
        smp.frame_id  = inputs->frame_index;
        smp.cpu_ts_ns = frame_ts_ns;
        opti_gpu_telem_record(&pipe->telemetry, &smp);
        __atomic_fetch_add(&pipe->stat_missed_ring, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_sub(&pipe->inflight, 1, __ATOMIC_SEQ_CST);
        return 0;
    }

    /*
     * Harvest completed GPU 100 MHz timestamps from this EXACT ring slot's previous
     * execution BEFORE inserting the new block that reuses the same timestamp slots.
     */
    {
        const uint32_t sidx = (uint32_t)(slot - pipe->slots);
        prev_ts_hd          = read_ts_value(pipe, sidx, 0);
        prev_ts_tl          = read_ts_value(pipe, sidx, 1);
        if (prev_ts_hd != 0u &&
            prev_ts_tl > prev_ts_hd &&
            (prev_ts_tl - prev_ts_hd) < OPTI_GPU_TS_SPAN_MAX &&
            prev_ts_hd != pipe->last_ts_head[sidx]) {
            pipe->last_ts_head[sidx] = prev_ts_hd;
            prev_ts_ok               = 1;
        }
    }

    /* Update per-frame UBO in-place (zero-alloc, zero-syscall).
     * Split genuine camera-cut / explicit reset from a transient ring-miss frame gap:
     *  - genuine_cut (inputs->reset = 1u): resets temporal history, snaps opti_exp.comp,
     *    and notifies Flip Pacer camera cut.
     *  - ring_gap only (inputs->reset = 2u -> ubo.reset_flag=1 + OPTI_FSR_FLAG_SOFT_RESET):
     *    resets temporal history cleanly WITHOUT snapping opti_exp.comp exposure or dropping FG! */
    {
        const int genuine_cut = __atomic_exchange_n(&pipe->reset_requested, 0, __ATOMIC_ACQ_REL) ||
                                (inputs->reset != 0u);
        const int ring_gap    = (pipe->last_inserted_frame != 0u &&
                                 inputs->frame_index != pipe->last_inserted_frame + 1u);
        const int view_jump = pipe->guard_scale_view &&
            (pipe->upscaler_type == OPTI_UPSCALER_FSR31 ||
             pipe->upscaler_type == OPTI_UPSCALER_FSR31_SHARP ||
             pipe->upscaler_type == OPTI_UPSCALER_FSR4_FULL) &&
            (opti_view_jump(pipe->history_w, key.render_width) ||
             opti_view_jump(pipe->history_h, key.render_height));
        if (genuine_cut || ring_gap || view_jump) {
            inputs->reset = genuine_cut ? 1u : 2u;
            __atomic_fetch_add(&pipe->stat_resets, 1u, __ATOMIC_RELAXED);
            if (genuine_cut && pipe->flip_pacer != NULL) {
                opti_flip_pacer_notify_camera_cut(pipe->flip_pacer);
            }
        }
        if (pipe->upscaler && pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
            pipe->upscaler->update_ubo_render_thread) {
            (void)pipe->upscaler->update_ubo_render_thread(pipe->upscaler_state,
                                                           &slot->block,
                                                           inputs,
                                                           &rt_cfg);
        }
        if (inputs->reset == 2u) {
            inputs->reset = 1u;
        }
    }

    /* Stamp strictly monotonic submit-order closing EOP tail fence BEFORE DCB copy so
     * associative out-of-order slot execution NEVER moves gpu_tail_fence_mem backwards! */
    if (slot->word_count >= OPTI_GPU_TS_TAIL_WORDS &&
        slot->words[slot->word_count - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR) {
        uint32_t sf = __atomic_add_fetch(&pipe->submit_fence_counter, 1u, __ATOMIC_RELAXED);
        if (sf == 0u) {
            sf = __atomic_add_fetch(&pipe->submit_fence_counter, 1u, __ATOMIC_RELAXED);
        }
        slot->words[slot->word_count - 3u] = sf;
        slot->tail_fence                   = sf;
        slot->block.fence_value            = sf;
    }

    /*
     * Insert pre-recorded inline PM4 block into the game's live DrawCommandBuffer:
     *  - Live PS5 AGC path (inputs->agc_dcb != NULL): reserve words safely via
     *    sceAgcCbNop(), validate delta == word_count || word_count + 1 (latching
     *    dcb_layout_bad fail-closed on any mismatch!), pad OPTI_PM4_NOP1 if +1,
     *    and flush CPU cache so the GPU CP reads the new packets cleanly.
     *  - Direct buffer path (inputs->agc_dcb == NULL): host unit-test DCB copy.
     */
    if (inputs->agc_dcb != NULL) {
        OptiAgcCbHead *cb = (OptiAgcCbHead *)inputs->agc_dcb;
        OptiAgcCbNopFn nop_fn = pipe->agc_cb_nop_fn;
#ifdef __PROSPERO__
        if (!nop_fn) {
            nop_fn = sceAgcCbNop;
        }
#endif
        if (!__atomic_load_n(&pipe->dcb_layout_bad, __ATOMIC_ACQUIRE) &&
            nop_fn != NULL &&
            cb->bottom != NULL && cb->up != NULL && cb->down != NULL &&
            cb->bottom <= cb->up && cb->up <= cb->down &&
            inputs->dcb_ptr_before != NULL &&
            cb->bottom <= inputs->dcb_ptr_before &&
            inputs->dcb_ptr_before < cb->up &&
            (size_t)(cb->up - inputs->dcb_ptr_before) < (16u << 20) &&
            (size_t)(cb->down - cb->up) >= (size_t)slot->word_count + 64u) {
            uint32_t *p = nop_fn(inputs->agc_dcb, slot->word_count);
            if (p != NULL && cb->up >= p) {
                const size_t delta = (size_t)(cb->up - p);
                if (delta == (size_t)slot->word_count ||
                    delta == (size_t)slot->word_count + 1u) {
                    memcpy(p, slot->words, (size_t)slot->word_count * sizeof(uint32_t));
                    if (delta == (size_t)slot->word_count + 1u) {
                        p[slot->word_count] = OPTI_PM4_NOP1;
                    }
                    opti_ps5vk_flush_cache(p, delta * sizeof(uint32_t));
                    inputs->dcb_ptr_after  = cb->up;
                    inputs->dcb_end        = cb->down;
                    inputs->dcb_room_words = (cb->down >= cb->up)
                                                 ? (uint32_t)(cb->down - cb->up)
                                                 : 0u;
                    orig_end               = p;
                    orig_lo                = cb->bottom;
                    orig_hi                = cb->down;
                    inserted               = 1;
                } else {
                    /* Unexpected AGC header delta: leave AGC's NOPs intact & fail closed */
                    __atomic_store_n(&pipe->dcb_layout_bad, 1, __ATOMIC_RELEASE);
                }
            }
        }
    } else if (inputs->dcb_ptr_after != NULL &&
               inputs->dcb_room_words >= slot->word_count + 64u) {
        orig_end = inputs->dcb_ptr_after;
        memcpy(inputs->dcb_ptr_after,
               slot->words,
               (size_t)slot->word_count * sizeof(uint32_t));
        inputs->dcb_ptr_after  += slot->word_count;
        inputs->dcb_room_words -= slot->word_count;
        inserted                = 1;
    } else if (inputs->dcb_split_mode != 0u) {
        /*
         * Branch D: B8-safe standalone top-level IB1 staging for submit-level DCB splitting.
         * - Zero mutation of game command buffers, zero PKT3_INDIRECT_BUFFER CALL (works on PS5!).
         * - Supports BOTH call_depth == 0 (IB1) and call_depth == 1 (flattened IB2) on DCB ONLY.
         * - Re-stamps every internal ps5vk barrier to strictly monotonic submit-order fences on
         *   splice_fence_va, appends closing EOP+GL2/L1 flush+PFP wait, and emits coalesced
         *   PKT3_SET_SH_REG restore epilogue so the game suffix inherits intact compute SH state.
         */
        const uint32_t sidx            = (uint32_t)(slot - pipe->slots);
        const uint64_t splice_fence_va = sync_splice_fence_va(pipe);
        const uint32_t epilogue_headrm = OPTI_CS_SH_REG_COUNT * 2u + 8u;
        const uint32_t need_words      = 2u + 8u + slot->word_count + 17u + epilogue_headrm;
        /* Never skip the game's original upscaler when PSSR passthrough is selected,
         * because PSSR runs post-FX only (no replacement upscaler pass). */
        const int      allow_skip_orig =
            (rt_cfg.skip_original_upscaler &&
             !inputs->dcb_split_keep_orig &&
             !(pipe->upscaler_recon && rt_cfg.split_compare_pct > 0u) &&
             pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
             pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_PSSR)
                ? 1
                : 0;

        inputs->dcb_split_ib_va            = 0u;
        inputs->dcb_split_ib_words         = 0u;
        inputs->dcb_split_skip_orig        = 0u;
        inputs->dcb_split_coalesced        = 0u;
        inputs->dcb_split_coalesced_chains = 0u;

        if (inputs->dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
            inputs->dcb_splice_depth <= 1u &&
            pipe->splice_ib_mapped &&
            pipe->splice_ib_base != NULL &&
            splice_fence_va != 0u &&
            slot->word_count > 0u &&
            need_words <= OPTI_SPLICE_IB_SLOT_WORDS &&
            need_words <= 0xFFFFFu) {
            uint32_t      *ib    = pipe->splice_ib_base + (size_t)sidx * OPTI_SPLICE_IB_SLOT_WORDS;
            const uint64_t ib_va = (uint64_t)(uintptr_t)ib;
            if ((ib_va & 3u) == 0u && (ib_va >> 48) == 0u) {
                const int      has_tail_fence =
                    (slot->word_count >= OPTI_GPU_TS_TAIL_WORDS &&
                     slot->words[slot->word_count - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR)
                        ? 1
                        : 0;
                const uint32_t copy_words   = has_tail_fence ? (slot->word_count - 8u) : slot->word_count;
                const uint32_t tail_reserve = has_tail_fence ? 8u : 0u;
                const uint32_t *src_words_p = NULL;
                uint32_t       pre_w               = 0u;
                uint32_t       post_off            = 0u;
                uint32_t       post_w              = 0u;
                int            can_coalesce        = 0;
                int            can_coalesce_chains = 0;
                uint32_t       pos                 = 0u;
                uint32_t       bi;
                uint32_t       cf;

                /* Coalesce depth-0 [chains? | orig_pre | our_IB1 | orig_post | deferred tail_fence]
                 * into one 64 KiB-aligned WB_ONION IB1 whenever the whole DCB fits and chunks have
                 * no internal CHAIN jump: eliminates mid-DCB driver boundaries and 4B-aligned seg[2]! */
                if (inputs->dcb_splice_depth == 0u &&
                    inputs->dcb_split_src_va != 0u &&
                    (inputs->dcb_split_src_va & 3u) == 0u &&
                    inputs->dcb_split_src_words > 0u &&
                    inputs->dcb_split_cut_off <= inputs->dcb_split_src_words &&
                    inputs->dcb_split_cut_len <= inputs->dcb_split_src_words - inputs->dcb_split_cut_off) {
                    src_words_p = (const uint32_t *)(uintptr_t)inputs->dcb_split_src_va;
                    pre_w       = allow_skip_orig
                                      ? inputs->dcb_split_cut_off
                                      : (inputs->dcb_split_cut_off + inputs->dcb_split_cut_len);
                    post_off    = inputs->dcb_split_cut_off + inputs->dcb_split_cut_len;
                    post_w      = inputs->dcb_split_src_words - post_off;
                    if (pre_w <= OPTI_SPLICE_IB_SLOT_WORDS &&
                        post_w <= OPTI_SPLICE_IB_SLOT_WORDS - pre_w &&
                        need_words <= OPTI_SPLICE_IB_SLOT_WORDS - pre_w - post_w &&
                        pm4_suffix_safe_to_coalesce(src_words_p + post_off, post_w)) {
                        can_coalesce = 1;
                        if (inputs->dcb_split_chain_count > 0u &&
                            inputs->dcb_split_chain_vas != NULL &&
                            inputs->dcb_split_chain_words != NULL) {
                            const uint32_t rem_w =
                                OPTI_SPLICE_IB_SLOT_WORDS - pre_w - post_w - need_words;
                            uint32_t chain_total_w = 0u;
                            uint32_t ci;
                            int      chains_ok     = 1;
                            for (ci = 0u; ci < inputs->dcb_split_chain_count; ++ci) {
                                const uint64_t cva = inputs->dcb_split_chain_vas[ci];
                                const uint32_t cwc = inputs->dcb_split_chain_words[ci];
                                if (cwc > rem_w - chain_total_w) {
                                    chains_ok = 0;
                                    break;
                                }
                                if (cwc > 0u &&
                                    (cva == 0u || (cva & 3u) != 0u ||
                                     !pm4_suffix_safe_to_coalesce(
                                         (const uint32_t *)(uintptr_t)cva, cwc))) {
                                    chains_ok = 0;
                                    break;
                                }
                                chain_total_w += cwc;
                            }
                            if (chains_ok) {
                                can_coalesce_chains = 1;
                            }
                        }
                    }
                }

                if (can_coalesce && can_coalesce_chains) {
                    uint32_t ci;
                    for (ci = 0u; ci < inputs->dcb_split_chain_count; ++ci) {
                        const uint32_t cwc = inputs->dcb_split_chain_words[ci];
                        if (cwc > 0u) {
                            memcpy(ib + pos,
                                   (const void *)(uintptr_t)inputs->dcb_split_chain_vas[ci],
                                   (size_t)cwc * sizeof(uint32_t));
                            pos += cwc;
                        }
                    }
                }

                if (can_coalesce && pre_w > 0u) {
                    memcpy(ib + pos, src_words_p, (size_t)pre_w * sizeof(uint32_t));
                    pos += pre_w;
                }

                /* Drain any in-flight game compute work before opening timestamp */
                ib[pos++] = 0xC0004600u; /* PKT3_EVENT_WRITE (count=0 -> 2 dwords) */
                ib[pos++] = 0x00000407u; /* CS_PARTIAL_FLUSH */

                /* Invalidate GPU scalar cache K$ (GLK_INV) + L1/L2/DCC before reading tpatch T#/UBO */
                encode_acquire_mem_glk(ib + pos);
                pos += 8u;

                /* Defer the 8-word closing tail_fence RELEASE_MEM to the very end of `ib` so
                 * slot_gpu_retired() cannot release splice_ib_base[sidx] while GPU CP is still
                 * fetching the closing barrier, SH-restore epilogue, or coalesced orig_post! */
                memcpy(ib + pos, slot->words, (size_t)copy_words * sizeof(uint32_t));
                for (bi = 0u; bi < slot->barrier_count && bi < OPTI_GPU_SLOT_MAX_BARRIERS; ++bi) {
                    const uint32_t off = pos + slot->barrier_offs[bi];
                    if (off + 17u <= pos + copy_words) {
                        cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                        if (cf == 0u) {
                            cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                        }
                        ib[off + 3u]  = (uint32_t)splice_fence_va;
                        ib[off + 4u]  = (uint32_t)(splice_fence_va >> 32);
                        ib[off + 5u]  = cf;
                        ib[off + 10u] = (uint32_t)splice_fence_va;
                        ib[off + 11u] = (uint32_t)(splice_fence_va >> 32);
                        ib[off + 12u] = cf;
                    }
                }
                pos += copy_words;

                /* Closing EOP + GL2/L1 flush+inv + PFP wait so game suffix reads fresh output */
                cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                if (cf == 0u) {
                    cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                }
                encode_fence_barrier(ib + pos, splice_fence_va, cf);
                pos += 17u;

                /* Restore allowlisted shadowed game compute SH registers before game suffix */
                {
                    const uint32_t suffix_reserve = tail_reserve + (can_coalesce ? post_w : 0u);
                    if (inputs->dcb_cs_sh_regs != NULL && inputs->dcb_cs_sh_valid != NULL &&
                        OPTI_SPLICE_IB_SLOT_WORDS > pos + suffix_reserve) {
                        pos += emit_cs_sh_restore_epilogue(ib + pos,
                                                           OPTI_SPLICE_IB_SLOT_WORDS - pos - suffix_reserve,
                                                           inputs->dcb_cs_sh_regs,
                                                           inputs->dcb_cs_sh_valid);
                    }
                }

                if (can_coalesce && post_w > 0u &&
                    pos + post_w + tail_reserve <= OPTI_SPLICE_IB_SLOT_WORDS) {
                    memcpy(ib + pos, src_words_p + post_off, (size_t)post_w * sizeof(uint32_t));
                    pos += post_w;
                }

                /* Emit deferred 8-word closing tail_fence as the final packet of `ib` */
                if (has_tail_fence && pos + 8u <= OPTI_SPLICE_IB_SLOT_WORDS) {
                    memcpy(ib + pos, slot->words + copy_words, 8u * sizeof(uint32_t));
                    pos += 8u;
                }

                opti_ps5vk_flush_cache(ib, (size_t)pos * sizeof(uint32_t));
                __atomic_thread_fence(__ATOMIC_RELEASE);

                inputs->dcb_split_ib_va            = ib_va;
                inputs->dcb_split_ib_words         = pos;
                inputs->dcb_split_skip_orig        = allow_skip_orig ? 1u : 0u;
                inputs->dcb_split_coalesced        = can_coalesce ? 1u : 0u;
                inputs->dcb_split_coalesced_chains = (can_coalesce && can_coalesce_chains) ? 1u : 0u;
                if (allow_skip_orig) {
                    __atomic_fetch_add(&pipe->stat_skipped_orig, 1u, __ATOMIC_RELAXED);
                }
                inserted = 1;
            } else {
                __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
            }
        } else {
            __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
        }
    } else if (inputs->dcb_splice_pkt != NULL) {
#ifdef __PROSPERO__
        /* Hardware Invariant B8: PS5 ME CP faults on PKT3_INDIRECT_BUFFER CALL targeting
         * title-allocated DMEM (system-context fetch). Always fail closed on PS5 hardware. */
        __atomic_store_n(&g_b8_refused_seen, 1u, __ATOMIC_RELEASE);
        __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
#else
        /*
         * Branch C: Zero-shift 5-dword PKT3_INDIRECT_BUFFER trampoline splice into a sealed
         * graphics DCB (host unit-test validation; disabled on __PROSPERO__ per Hardware Invariant B8).
         * Ironclad fail-closed gates:
         *   1. DCB ONLY (dcb_splice_queue == OPTI_SPLICE_QUEUE_DCB; STRICTLY refuse ACB!)
         *   2. IB1 ONLY (dcb_splice_depth == 0u; depth >= 1 is already inside IB2 -> illegal IB3!)
         *   3. GPU-mapped 16-slot splice_ib ring & closing splice fence VA valid
         *   4. Target 5-dword slot is CPU R/W and strictly matches non-predicated
         *      PKT3_DISPATCH_DIRECT (0xC0031500 or PS5 AGC 0xC0031502) with non-zero (gx, gy, gz);
         *      STRICTLY refuses PKT3_DISPATCH_INDIRECT (0x16) and any prefix packet!
         *   5. Total IB words fit in OPTI_SPLICE_IB_SLOT_WORDS (16384 dwords)
         */
        const uint32_t sidx            = (uint32_t)(slot - pipe->slots);
        const uint64_t splice_fence_va = sync_splice_fence_va(pipe);
        const int      allow_skip_orig =
            (rt_cfg.skip_original_upscaler &&
             !inputs->dcb_split_keep_orig &&
             !(pipe->upscaler_recon && rt_cfg.split_compare_pct > 0u) &&
             pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
             pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_PSSR)
                ? 1
                : 0;
        const uint32_t orig_n          = allow_skip_orig ? 0u : 7u; /* 5-word dispatch + 2-word CS_PARTIAL_FLUSH */
        const uint32_t ib_dwords       = orig_n + slot->word_count + 17u;
        uint32_t      *pkt             = inputs->dcb_splice_pkt;

        if (inputs->dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
            inputs->dcb_splice_depth == 0u &&
            pipe->splice_ib_mapped &&
            pipe->splice_ib_base != NULL &&
            splice_fence_va != 0u &&
            slot->word_count > 0u &&
            ib_dwords <= OPTI_SPLICE_IB_SLOT_WORDS &&
            ib_dwords <= 0xFFFFFu &&
            splice_pkt_writable_dwords(pkt, 5u) == 5u &&
            (pkt[0] & 0xFFFFFFFDu) == 0xC0031500u &&
            pkt[1] > 0u && pkt[2] > 0u && pkt[3] > 0u) {
            uint32_t      *ib    = pipe->splice_ib_base + (size_t)sidx * OPTI_SPLICE_IB_SLOT_WORDS;
            const uint64_t ib_va = (uint64_t)(uintptr_t)ib;
            if ((ib_va & 3u) == 0u && (ib_va >> 48) == 0u) {
                uint32_t orig_pkt[5];
                uint32_t pos = 0u;
                uint32_t cf;

                memcpy(orig_pkt, pkt, sizeof(orig_pkt));
                if (!allow_skip_orig) {
                    memcpy(ib + pos, orig_pkt, sizeof(orig_pkt));
                    pos += 5u;
                    ib[pos++] = 0xC0004600u; /* PKT3_EVENT_WRITE (count=0 -> 2 dwords) */
                    ib[pos++] = 0x00000407u; /* CS_PARTIAL_FLUSH (event_index=4, event_type=7) */
                }
                memcpy(ib + pos, slot->words, (size_t)slot->word_count * sizeof(uint32_t));
                pos += slot->word_count;

                cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                if (cf == 0u) {
                    cf = __atomic_add_fetch(&pipe->splice_fence_counter, 1u, __ATOMIC_RELAXED);
                }
                encode_fence_barrier(ib + pos, splice_fence_va, cf);
                pos += 17u;

                /* Flush IB body BEFORE patching DCB so GPU CP never reads stale cachelines */
                opti_ps5vk_flush_cache(ib, (size_t)pos * sizeof(uint32_t));
                __atomic_thread_fence(__ATOMIC_RELEASE);

                /* Overwrite 5-dword DISPATCH_DIRECT with 4-dword CALL INDIRECT_BUFFER + NOP1 */
                pkt[0] = 0xC0023F00u; /* PKT3_INDIRECT_BUFFER (count=2 -> 4 dwords, shader_type=0) */
                pkt[1] = (uint32_t)(ib_va & ~UINT64_C(3));
                pkt[2] = (uint32_t)((ib_va >> 32) & 0xFFFFu);
                pkt[3] = pos & 0xFFFFFu; /* CALL (CHAIN bit 20 == 0) */
                pkt[4] = OPTI_PM4_NOP1;  /* 0xFFFF1000u */
                opti_ps5vk_flush_cache(pkt, 5u * sizeof(uint32_t));

                if (allow_skip_orig) {
                    __atomic_fetch_add(&pipe->stat_skipped_orig, 1u, __ATOMIC_RELAXED);
                }
                inserted = 1;
            } else {
                __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
            }
        } else {
            __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
        }
#endif
    }

    if (inserted) {
        pipe->last_inserted_frame = inputs->frame_index;
        if (pipe->guard_scale_view) {
            pipe->history_w = key.render_width;
            pipe->history_h = key.render_height;
        }
        if (slot->tail_fence != 0u) {
            __atomic_store_n(&pipe->last_submitted_tail_fence, slot->tail_fence, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&pipe->stat_last_words, slot->word_count, __ATOMIC_RELEASE);
        __atomic_fetch_add(&pipe->stat_inserted, 1u, __ATOMIC_RELAXED);

        /* Notify Flip Pacer of fresh zero-CPU-copy FG scanout buffer (or -1 on camera cut) */
        if (slot->has_fg_inline && pipe->flip_pacer != NULL) {
            const uint64_t fseq = (inputs->frame_index > 0u) ? inputs->frame_index : use_seq;
            opti_flip_pacer_notify_gen_ready(pipe->flip_pacer,
                                             fseq,
                                             inputs->reset ? -1 : slot->fg_gen_buf_idx);
        }

        /* Safe PM4 dispatch-skipper: ONLY runs when OUR replacement upscaler is active AND landed! */
        if (pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_OFF &&
            pipe->upscaler_type != (uint32_t)OPTI_UPSCALER_PSSR &&
            rt_cfg.skip_original_upscaler &&
            !inputs->dcb_split_keep_orig &&
            !(pipe->upscaler_recon && rt_cfg.split_compare_pct > 0u) &&
            inputs->dcb_ptr_before != NULL &&
            orig_end != NULL &&
            orig_end > inputs->dcb_ptr_before &&
            (orig_lo == NULL || inputs->dcb_ptr_before >= orig_lo) &&
            (orig_hi == NULL || orig_end <= orig_hi)) {
            uint32_t     *orig_begin = inputs->dcb_ptr_before;
            const size_t  orig_words = (size_t)(orig_end - orig_begin);
            if (orig_words < (16u << 20)) {
                OptiPm4WalkReport rep;
                opti_pm4_walk(orig_begin, orig_words, &rep);
                if (rep.verdict == (uint32_t)OPTI_PM4_OK) {
                    if (opti_pm4_nop_dispatches(orig_begin, orig_words, &rep) > 0u) {
                        opti_ps5vk_flush_cache(orig_begin, orig_words * sizeof(uint32_t));
                        __atomic_fetch_add(&pipe->stat_skipped_orig, 1u, __ATOMIC_RELAXED);
                    }
                } else {
                    __atomic_fetch_add(&pipe->stat_refused_pm4, 1u, __ATOMIC_RELAXED);
                }
            }
        }
    }

    /* Optional built-in open-source Frame Generation sub-frame accounting (protected by inflight) */
    if (pipe->fg && pipe->fg_mode != (uint32_t)OPTI_FG_OFF && pipe->fg->generate_frame &&
        (pipe->flip_pacer == NULL ||
         (opti_flip_pacer_is_active(pipe->flip_pacer) &&
          __atomic_load_n(&pipe->flip_pacer->buffers_registered, __ATOMIC_ACQUIRE) != 0u &&
          __atomic_load_n(&pipe->flip_pacer->swap_fg_ready, __ATOMIC_ACQUIRE) != 0u))) {
        uint32_t       sub;
        const uint32_t mult = pipe->fg_multiplier >= 2u ? pipe->fg_multiplier : 2u;
        for (sub = 1u; sub < mult; ++sub) {
            const int fg_rc = pipe->fg->generate_frame(pipe->fg_state, inputs,
                                                       &rt_cfg, sub, mult);
            if (fg_rc == 0) {
                __atomic_fetch_add(&pipe->stat_fg_generated, 1u, __ATOMIC_RELAXED);
            } else if (fg_rc == 1) {
                __atomic_fetch_add(&pipe->stat_fg_skipped_cut, 1u, __ATOMIC_RELAXED);
                break;
            }
        }
    }

    /* Record telemetry sample atomically */
    {
        OptiGpuFrameSample smp;
        const int          fg_live = (pipe->fg_mode != (uint32_t)OPTI_FG_OFF && !inputs->reset) &&
                                     (pipe->flip_pacer == NULL ||
                                      (opti_flip_pacer_is_active(pipe->flip_pacer) &&
                                       __atomic_load_n(&pipe->flip_pacer->swap_fg_ready, __ATOMIC_ACQUIRE) != 0u));
        memset(&smp, 0, sizeof(smp));
        smp.frame_id        = inputs->frame_index;
        smp.cpu_ts_ns       = frame_ts_ns;
        smp.ts_before_block = prev_ts_ok ? prev_ts_hd : 0u;
        smp.ts_after_block  = prev_ts_ok ? prev_ts_tl : 0u;
        smp.valid_block     = (uint8_t)(prev_ts_ok ? 1u : 0u);
        if (prev_ts_ok && inserted && pipe->flip_pacer && pipe->flip_pacer->cfg.pbz_base) {
            __atomic_store_n(&pipe->pbz_last_timed_flip,
                __atomic_load_n(&pipe->flip_pacer->stat_hooks_seen, __ATOMIC_RELAXED), __ATOMIC_RELEASE);
        }
        smp.generated_count = fg_live
                                  ? (pipe->fg_multiplier > 1u ? pipe->fg_multiplier - 1u : 0u)
                                  : 0u;
        opti_gpu_telem_record(&pipe->telemetry, &smp);
    }

    if (inserted) {
        const uint32_t used_par = (uint32_t)(slot - pipe->slots) & 1u;
        slot->lru_stamp = __atomic_add_fetch(&pipe->ring_lru_clock, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&slot->state, (int)OPTI_SLOT_DONE, __ATOMIC_RELEASE);
        __atomic_store_n(&pipe->next_hist_parity, used_par ^ 1u, __ATOMIC_RELEASE);
    } else {
        slot->tail_fence = 0u;
        __atomic_store_n(&slot->state, (int)OPTI_SLOT_MISSED, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&pipe->ring_use_seq, use_seq + 1u, __ATOMIC_RELEASE);
    __atomic_fetch_sub(&pipe->inflight, 1, __ATOMIC_SEQ_CST);
    return inserted;
}

void opti_gpu_pipeline_get_stats(const OptiGpuPipeline *pipe, OptiGpuStats *out) {
    opti_gpu_pipeline_get_stats_window(pipe, out, NULL);
}

void opti_gpu_pipeline_get_stats_window(const OptiGpuPipeline *pipe, OptiGpuStats *out, OptiRuntimeTelemetry *window) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!pipe) {
        return;
    }
    opti_gpu_telem_compute_window(&pipe->telemetry, out, window);
    out->frames_processed        = __atomic_load_n(&pipe->stat_frames, __ATOMIC_RELAXED);
    out->frames_generated        = __atomic_load_n(&pipe->stat_fg_generated, __ATOMIC_RELAXED);
    out->frames_fg_skipped_cut   = __atomic_load_n(&pipe->stat_fg_skipped_cut, __ATOMIC_RELAXED);
    out->frames_skipped_original = __atomic_load_n(&pipe->stat_skipped_orig, __ATOMIC_RELAXED);
    out->frames_refused_pm4      = __atomic_load_n(&pipe->stat_refused_pm4, __ATOMIC_RELAXED);
    out->frames_missed_ring      = __atomic_load_n(&pipe->stat_missed_ring, __ATOMIC_RELAXED);
    out->history_resets          = __atomic_load_n(&pipe->stat_resets, __ATOMIC_RELAXED);
    out->pm4_words_last_block    = __atomic_load_n(&pipe->stat_last_words, __ATOMIC_RELAXED);
    out->pm4_blocks_inserted     = __atomic_load_n(&pipe->stat_inserted, __ATOMIC_RELAXED);
    out->fg_flips_presented      = __atomic_load_n(&pipe->stat_fg_flips_presented, __ATOMIC_RELAXED);
    out->vram_used_bytes         = pipe->vram_used_bytes;
    out->real_dispatches         = pipe->readiness.real_dispatches;

    /* Overlay authoritative live flip-time FG GPU timing (100 MHz timestamps) and
     * HDMI-presented generated_fps / total_fps from attached Flip Pacer. */
    if (pipe->flip_pacer != NULL) {
        OptiFlipPacerStats fpst;
        opti_flip_pacer_get_stats(pipe->flip_pacer, &fpst);
        if (pipe->flip_pacer->cfg.pbz_base) {
            const uint64_t last = __atomic_load_n(&pipe->pbz_last_timed_flip, __ATOMIC_ACQUIRE);
            if (fpst.hooks_seen >= last && fpst.hooks_seen - last >= 90u) {
                out->upscaler_gpu_ms = 0.0f;
                out->original_upscaler_gpu_ms = 0.0f;
                out->rcas_gpu_ms = 0.0f;
                out->real_fps = 0.0f;
                out->frame_time_ms = 0.0f;
                if (window) window->frame_intervals = 0u;
            }
        }
        if (fpst.fg_flips_presented > out->fg_flips_presented) {
            out->fg_flips_presented = fpst.fg_flips_presented;
        }
        /* Authoritative HDMI-presented count whenever Flip Pacer is attached
         * (never leak synthetic stat_fg_generated during fail-closed standby). */
        out->frames_generated = fpst.fg_flips_presented;
        if (fpst.buffers_registered || fpst.fg_flips_presented > 0u || fpst.generated_fps > 0.0f) {
            out->fg_gpu_ms     = fpst.fg_gpu_ms;
            out->generated_fps = fpst.generated_fps;
        } else {
            /* Fail-closed standby or FG OFF -> never report synthetic generated_fps */
            out->fg_gpu_ms     = 0.0f;
            out->generated_fps = 0.0f;
        }
        /* Prefer authoritative live Flip Pacer HDMI real flip cadence whenever upscaler
         * frames_processed == 0 OR partial dcb_probe hits lag real HDMI cadence by > 15%
         * (prevents reporting partial 5.20 FPS when game is actually flipping at 30/60 FPS). */
        if ((out->real_fps <= 0.01f && fpst.pacer_real_fps > 0.01f) ||
            (fpst.pacer_real_fps > 0.5f && fpst.pacer_real_fps > out->real_fps * 1.15f)) {
            const int overriding_partial = (out->real_fps > 0.01f);
            out->real_fps = fpst.pacer_real_fps;
            if (window) window->frame_intervals = 0u;
            if (overriding_partial || out->frame_time_ms <= 0.01f) {
                out->frame_time_ms = 1000.0f / out->real_fps;
            }
        }
        out->total_fps = out->real_fps + out->generated_fps;
    }
}

void opti_gpu_pipeline_get_readiness(const OptiGpuPipeline *pipe, OptiBackendReadiness *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!pipe) {
        return;
    }
    *out = pipe->readiness;
    out->real_dispatches =
        __atomic_load_n(&pipe->stat_real_dispatches, __ATOMIC_RELAXED) +
        opti_gpu_upscaler_real_dispatches(pipe->upscaler_state) +
        opti_gpu_fg_real_dispatches(pipe->fg_state);
}
