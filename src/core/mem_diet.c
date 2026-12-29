/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Adapted from ps5-mvfg (Swordpdf) and ps5-vicefx (windystrife) Direct Memory
 * management, GPL-3.0-or-later:
 *  - Base PS5 (~12,438 MiB / 12.15 GiB) vs PS5 Pro (~13,654 MiB / 13.33 GiB)
 *    auto-detection via sceKernelGetDirectMemorySize()
 *  - -1 GiB Direct Memory diet decision & VRAM budget guard
 *  - Safe OOM degradation: disables Frame Generation (x3 -> x2 -> OFF) FIRST
 *    before ever degrading upscaling, and falls back to OFF/Passthrough instead
 *    of risking game OOM crashes.
 */

#include "core_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __PROSPERO__
extern int64_t sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t sceKernelAvailableDirectMemorySize(int64_t start,
                                                  int64_t end,
                                                  size_t  alignment,
                                                  int64_t *phys_addr_out,
                                                  size_t  *size_out) __attribute__((weak));
extern int32_t sceKernelAllocateDirectMemory(int64_t  search_start,
                                             int64_t  search_end,
                                             size_t   len,
                                             size_t   alignment,
                                             int      memory_type,
                                             int64_t *phys_addr_out) __attribute__((weak));
extern int32_t sceKernelReleaseDirectMemory(int64_t phys_addr,
                                            size_t  len) __attribute__((weak));
#if !defined(OPTI_IN_MODULE)
extern void *dlsym(void *handle, const char *symbol) __attribute__((weak));
extern int   sceKernelGetHwModelName(char *modelName) __attribute__((weak));
#endif
#endif

static OptiDmemOps g_dmem_ops;
static int         g_dmem_ops_custom = 0;

/* Default PS5 hardware callbacks (or host simulation defaults) */
static int64_t default_get_total_dmem(void *ctx) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelGetDirectMemorySize) {
        return sceKernelGetDirectMemorySize();
    }
#if !defined(OPTI_IN_MODULE)
    if (dlsym) {
        typedef int64_t (*GetDmemSizeFn)(void);
        static GetDmemSizeFn s_dyn_total = NULL;
        static int           s_probed    = 0;
        if (!s_probed) {
            /* FreeBSD / PS5 RTLD_DEFAULT == (void *)-2 */
            s_dyn_total = (GetDmemSizeFn)(uintptr_t)dlsym((void *)(intptr_t)-2,
                                                          "sceKernelGetDirectMemorySize");
            s_probed    = 1;
        }
        if (s_dyn_total) {
            return s_dyn_total();
        }
    }
#endif
    return 0;
#else
    /* Host simulation default: Base PS5 12,438 MiB (~12.15 GiB) */
    return (int64_t)(UINT64_C(12438) << 20);
#endif
}

static int32_t default_available_dmem(void    *ctx,
                                      int64_t  start,
                                      int64_t  end,
                                      size_t   align,
                                      int64_t *out_addr,
                                      size_t  *out_size) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelAvailableDirectMemorySize) {
        return sceKernelAvailableDirectMemorySize(start, end, align, out_addr, out_size);
    }
#if !defined(OPTI_IN_MODULE)
    if (dlsym) {
        typedef int32_t (*AvailDmemFn)(int64_t, int64_t, size_t, int64_t *, size_t *);
        static AvailDmemFn s_dyn_avail = NULL;
        static int         s_probed    = 0;
        if (!s_probed) {
            /* FreeBSD / PS5 RTLD_DEFAULT == (void *)-2 */
            s_dyn_avail = (AvailDmemFn)(uintptr_t)dlsym((void *)(intptr_t)-2,
                                                        "sceKernelAvailableDirectMemorySize");
            s_probed    = 1;
        }
        if (s_dyn_avail) {
            return s_dyn_avail(start, end, align, out_addr, out_size);
        }
    }
#endif
    return -1;
#else
    (void)align;
    if (!out_addr || !out_size || start >= end) {
        return -1;
    }
    if (start == 0) {
        *out_addr = (int64_t)(UINT64_C(2) << 30);
        *out_size = (size_t)(UINT64_C(1024) << 20); /* Simulated 1024 MiB free block */
        return 0;
    }
    return -1;
#endif
}

static int32_t default_alloc_dmem(void    *ctx,
                                  int64_t  start,
                                  int64_t  end,
                                  size_t   len,
                                  size_t   align,
                                  int      type,
                                  int64_t *out_phys) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelAllocateDirectMemory) {
        return sceKernelAllocateDirectMemory(start, end, len, align, type, out_phys);
    }
    return -1;
#else
    (void)start;
    (void)end;
    (void)align;
    (void)type;
    if (!out_phys || len > (size_t)(UINT64_C(1024) << 20)) {
        return -1;
    }
    *out_phys = (int64_t)(UINT64_C(2) << 30);
    return 0;
#endif
}

static int32_t default_release_dmem(void *ctx, int64_t phys, size_t len) {
    (void)ctx;
    (void)phys;
    (void)len;
#ifdef __PROSPERO__
    if (sceKernelReleaseDirectMemory) {
        return sceKernelReleaseDirectMemory(phys, len);
    }
    return -1;
#else
    return 0;
#endif
}

static void get_effective_ops(OptiDmemOps *out) {
    if (g_dmem_ops_custom) {
        *out = g_dmem_ops;
        if (!out->get_total_dmem) {
            out->get_total_dmem = default_get_total_dmem;
        }
        if (!out->available_dmem) {
            out->available_dmem = default_available_dmem;
        }
        if (!out->alloc_dmem) {
            out->alloc_dmem = default_alloc_dmem;
        }
        if (!out->release_dmem) {
            out->release_dmem = default_release_dmem;
        }
    } else {
        out->get_total_dmem = default_get_total_dmem;
        out->available_dmem = default_available_dmem;
        out->alloc_dmem     = default_alloc_dmem;
        out->release_dmem   = default_release_dmem;
        out->ctx            = NULL;
    }
}

void opti_dmem_set_ops(const OptiDmemOps *ops) {
    if (!ops) {
        memset(&g_dmem_ops, 0, sizeof(g_dmem_ops));
        g_dmem_ops_custom = 0;
        return;
    }
    g_dmem_ops        = *ops;
    g_dmem_ops_custom = 1;
}

uint32_t opti_dmem_detect_model(uint64_t total_dmem_bytes) {
    if (total_dmem_bytes < OPTI_DMEM_PLAUSIBLE_BYTES) {
        return (uint32_t)OPTI_CONSOLE_UNKNOWN;
    }
    if (total_dmem_bytes < OPTI_DMEM_BASE_MAX_BYTES) {
        return (uint32_t)OPTI_CONSOLE_BASE;
    }
    return (uint32_t)OPTI_CONSOLE_PRO;
}

int opti_dmem_should_enable_diet(uint32_t console_model,
                                 uint32_t mem_diet_mode,
                                 int      pssr_live) {
    switch (mem_diet_mode) {
        case OPTI_MEM_DIET_ON:
            return 1;
        case OPTI_MEM_DIET_OFF:
            return 0;
        case OPTI_MEM_DIET_AUTO:
        default:
            /*
             * Base PS5 (~12.15 GiB) needs -1 GiB diet so upscaler + optional FG
             * buffers fit without starving the game's large direct-memory blocks.
             * When console_model is UNKNOWN (e.g. non-game daemon process where
             * DMEM size < 8 GiB and hw-model probe is unavailable), fail safe to
             * ON so Base PS5 never OOMs (harmless on PS5 Pro).
             * PS5 Pro (~13.33 GiB) also needs -1 GiB diet when live PSSR is active
             * (PSSR itself reserves ~1 GiB).
             */
            if (console_model == (uint32_t)OPTI_CONSOLE_BASE ||
                console_model == (uint32_t)OPTI_CONSOLE_UNKNOWN) {
                return 1;
            }
            if (console_model == (uint32_t)OPTI_CONSOLE_PRO && pssr_live) {
                return 1;
            }
            return 0;
    }
}

void opti_dmem_probe(const OptiConfig *cfg, int pssr_live, OptiDmemSnapshot *out) {
    OptiDmemOps ops;
    int64_t     total;
    int64_t     at = 0;
    size_t      big = 0;
    int64_t     from = 0;
    uint32_t    blocks = 0;
    uint64_t    sum = 0;
    uint32_t    diet_mode = cfg ? cfg->mem_diet_mode : (uint32_t)OPTI_MEM_DIET_AUTO;

    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    get_effective_ops(&ops);

    total = ops.get_total_dmem(ops.ctx);
    if (total > 0) {
        out->total_bytes = (uint64_t)total;
    }
    out->console_model  = opti_dmem_detect_model(out->total_bytes);
#if defined(__PROSPERO__) && !defined(OPTI_IN_MODULE)
    if (!g_dmem_ops_custom && out->console_model == (uint32_t)OPTI_CONSOLE_UNKNOWN) {
        typedef int (*HwModelFn)(char *);
        HwModelFn fn = sceKernelGetHwModelName;
        if (!fn && dlsym) {
            static HwModelFn s_dyn_hw    = NULL;
            static int       s_hw_probed = 0;
            if (!s_hw_probed) {
                s_dyn_hw    = (HwModelFn)(uintptr_t)dlsym((void *)(intptr_t)-2,
                                                          "sceKernelGetHwModelName");
                s_hw_probed = 1;
            }
            fn = s_dyn_hw;
        }
        if (fn) {
            char model[64];
            memset(model, 0, sizeof(model));
            if (fn(model) == 0 && model[0] != '\0') {
                if (strstr(model, "CFI-7") != NULL) {
                    out->console_model = (uint32_t)OPTI_CONSOLE_PRO;
                } else if (strstr(model, "CFI-1") != NULL || strstr(model, "CFI-2") != NULL) {
                    out->console_model = (uint32_t)OPTI_CONSOLE_BASE;
                }
            }
        }
    }
#endif
    out->pssr_live      = pssr_live ? 1u : 0u;
    out->diet_active    = (uint8_t)opti_dmem_should_enable_diet(out->console_model, diet_mode, pssr_live);
    out->diet_cut_bytes = out->diet_active ? OPTI_DMEM_DIET_CUT_BYTES : 0u;
    out->avail_probe_rc = -1;
    out->free_probe_ok  = 0u;

    if (total > 0) {
        const int32_t rc_big = ops.available_dmem(ops.ctx, 0, total, 0x200000u, &at, &big);
        out->avail_probe_rc  = rc_big;
        if (rc_big == 0) {
            out->largest_free_bytes = (uint64_t)big;
            out->free_probe_ok      = 1u;
        }
        while (blocks < 32u && from < total) {
            int64_t       a2 = 0;
            size_t        z2 = 0;
            const int32_t rc = ops.available_dmem(ops.ctx, from, total, 0x100000u, &a2, &z2);
            if (blocks == 0u && !out->free_probe_ok) {
                out->avail_probe_rc = rc;
            }
            if (rc != 0) {
                break;
            }
            out->free_probe_ok  = 1u;
            out->avail_probe_rc = 0;
            if (z2 == 0u || a2 < from) {
                break;
            }
            sum += (uint64_t)z2;
            blocks++;
            from = a2 + (int64_t)z2;
        }
        if (out->free_probe_ok) {
            out->total_free_bytes = sum > out->largest_free_bytes ? sum : out->largest_free_bytes;
            out->free_block_count = blocks;
        }
#if !defined(__PROSPERO__) || defined(OPTI_IN_MODULE)
        else if ((uint32_t)out->avail_probe_rc == 0x8002000Cu || out->avail_probe_rc == -12 ||
                 (uint32_t)out->avail_probe_rc == 0x80020023u || out->avail_probe_rc == -35) {
            /* Inside a live game process (or host unit test), SCE_KERNEL_ERROR_ENOMEM
             * (0x8002000c) or SCE_KERNEL_ERROR_EAGAIN (0x80020023) confirms 0 free >= 16 KiB
             * Direct Memory blocks exist (100% allocated by the title). Mark free_probe_ok = 1
             * with 0 bytes free while keeping avail_probe_rc intact so low-DMEM boot guard
             * and auto-diet fire. */
            out->free_probe_ok      = 1u;
            out->total_free_bytes   = 0u;
            out->largest_free_bytes = 0u;
            out->free_block_count   = 0u;
        }
#endif
    }

    if (out->free_probe_ok) {
        static const uint64_t k_tight_free_thresh = UINT64_C(320) << 20; /* 320 MiB tight Base PS5 */
        static const uint64_t k_tight_headroom    = UINT64_C(48)  << 20; /* 48 MiB upscaler survival reserve */
        if (out->total_free_bytes <= k_tight_headroom) {
            out->safe_budget_bytes = 0u;
        } else if (out->total_free_bytes < k_tight_free_thresh) {
            /* Monotonic Base PS5 tight-memory relaxation: align with 48 MiB upscaler floor
             * (FG still enforces its dedicated 80 MiB floor in opti_dmem_evaluate_budget). */
            out->safe_budget_bytes = out->total_free_bytes - k_tight_headroom;
        } else {
            const uint64_t floor_budget = k_tight_free_thresh - k_tight_headroom; /* 272 MiB */
            const uint64_t std_budget   = (out->total_free_bytes > OPTI_DMEM_MIN_HEADROOM)
                                              ? (out->total_free_bytes - OPTI_DMEM_MIN_HEADROOM)
                                              : 0u;
            out->safe_budget_bytes = (std_budget > floor_budget) ? std_budget : floor_budget;
        }
    } else {
        out->safe_budget_bytes = 0u;
    }
}

int opti_dmem_probe_allocatable(uint64_t bytes) {
    OptiDmemOps ops;
    int64_t     total;
    int64_t     phys = -1;
    uint64_t    aligned;
    int32_t     rc;

    if (bytes == 0u) {
        return 1;
    }
    get_effective_ops(&ops);
    total = ops.get_total_dmem(ops.ctx);
    if (total <= 0) {
        return 0;
    }
    aligned = (bytes + 0x1FFFFFu) & ~UINT64_C(0x1FFFFF);
    rc = ops.alloc_dmem(ops.ctx, 0, total, (size_t)aligned, 0x200000u, 0, &phys);
    if (rc != 0) {
        return 0;
    }
    (void)ops.release_dmem(ops.ctx, phys, (size_t)aligned);
    return 1;
}

/*
 * Enforces safe Direct Memory budgeting:
 *  - Keeps at least 80 MiB (OPTI_FG_MIN_HEADROOM) after upscaler + FG allocations
 *    (matching ps5-vicefx f5_pick.h F5_HEADROOM), and OPTI_DMEM_MIN_HEADROOM (256 MiB)
 *    preferred when computing soft safe_budget_bytes.
 *  - If VRAM is tight:
 *      1. First downgrades FG x3 -> x2 if x2 fits with >= 80 MiB headroom.
 *      2. If FG still doesn't fit (and fg_auto_disable_oom == 1), auto-disables FG
 *         so upscaling keeps running cleanly without crashing Base PS5.
 *      3. If even the upscaler exceeds safe free VRAM (and oom_fallback_passthrough == 1),
 *         falls back to OPTI_UPSCALER_OFF safely.
 *  - Also rejects PSSR on Base PS5 (Pro-only hardware).
 */
void opti_dmem_evaluate_budget(const OptiDmemSnapshot *snap,
                               const OptiConfig       *cfg,
                               uint64_t                upscaler_need_bytes,
                               uint64_t                fg_x2_need_bytes,
                               uint64_t                fg_x3_need_bytes,
                               OptiBudgetDecision     *out) {
    static const uint64_t k_hard_headroom = UINT64_C(80) << 20; /* 80 MiB floor (f5_pick.h) */
    uint64_t              free_sum;
    uint64_t              free_big;

    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!cfg) {
        return;
    }

    out->effective_upscaler      = cfg->upscaler;
    out->effective_fg_mode       = cfg->fg_mode;
    out->effective_fg_multiplier = cfg->fg_multiplier;

    if (!snap) {
        out->upscaler_vram_bytes = upscaler_need_bytes;
        return;
    }

    free_sum = snap->total_free_bytes;
    free_big = snap->largest_free_bytes > 0u ? snap->largest_free_bytes : free_sum;

    /* PSSR is strictly PS5 Pro hardware (enforced even when free DMEM probe is unavailable) */
    if (out->effective_upscaler == (uint32_t)OPTI_UPSCALER_PSSR &&
        snap->console_model == (uint32_t)OPTI_CONSOLE_BASE) {
        out->effective_upscaler     = (uint32_t)OPTI_UPSCALER_OFF;
        out->oom_fallback_triggered = 1u;
        upscaler_need_bytes         = 0u;
        snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                 "PSSR disabled: requires PS5 Pro hardware");
    }

    /*
     * When free Direct Memory probing is unavailable (e.g. external daemon where
     * sceKernelAvailableDirectMemorySize is not exposed), NEVER falsely trigger
     * OOM fallback or disable FG on free_sum == 0! Real vkAllocateMemory OOM inside
     * the GPU module still safely falls back to OFF.
     */
    if (!snap->free_probe_ok) {
        out->upscaler_vram_bytes = upscaler_need_bytes;
        if (out->effective_fg_mode != (uint32_t)OPTI_FG_OFF) {
            uint32_t mult = out->effective_fg_multiplier;
            if (out->effective_fg_mode == (uint32_t)OPTI_FG_MOTION &&
                mult > (uint32_t)OPTI_FG_MULT_X2) {
                mult                  = (uint32_t)OPTI_FG_MULT_X2;
                out->fg_downgraded_x2 = 1u;
                if (out->degradation_reason[0] == '\0') {
                    snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                             "Motion FG clamped from 3x to 2x");
                }
            }
            out->effective_fg_multiplier = mult;
            out->fg_vram_bytes = (mult == (uint32_t)OPTI_FG_MULT_X3)
                                     ? fg_x3_need_bytes
                                     : fg_x2_need_bytes;
        }
        out->remaining_headroom_bytes = 0u;
        return;
    }

    /* Check upscaler fit against free Direct Memory + 48 MiB upscaler survival floor
     * (keeps Base PS5 tight-VRAM titles like ~204 MiB free running FSR 3.1 while FG still
     * requires the full 80 MiB headroom floor below). Each Vulkan image/buffer is allocated
     * individually (max single alloc <= 80 MiB for FSR3.1/FSR4-i8, <= 128 MiB for >360 MiB
     * ML packs), so cap the single-contiguous-block check instead of demanding total_sum
     * in one contiguous hole on fragmented DMEM! */
    if (out->effective_upscaler != (uint32_t)OPTI_UPSCALER_OFF && upscaler_need_bytes > 0u) {
        static const uint64_t k_up_hard_headroom = UINT64_C(48) << 20;
        const uint64_t        k_max_single_up =
            (upscaler_need_bytes > (UINT64_C(360) << 20))
                ? (UINT64_C(128) << 20)
                : (UINT64_C(80) << 20);
        const uint64_t        need_big =
            (upscaler_need_bytes < k_max_single_up) ? upscaler_need_bytes : k_max_single_up;
        const int fits_sum = (free_sum >= upscaler_need_bytes + k_up_hard_headroom);
        const int fits_big = (free_big >= need_big);
        if ((!fits_sum || !fits_big) && cfg->oom_fallback_passthrough) {
            const uint64_t orig_need = upscaler_need_bytes;
            out->effective_upscaler     = (uint32_t)OPTI_UPSCALER_OFF;
            out->oom_fallback_triggered = 1u;
            upscaler_need_bytes         = 0u;
            snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                     "upscaler OOM: need %u MiB + %u MiB floor, free %u MiB (largest %u MiB)",
                     (unsigned)(orig_need >> 20),
                     (unsigned)(k_up_hard_headroom >> 20),
                     (unsigned)(free_sum >> 20),
                     (unsigned)(free_big >> 20));
        }
    }
    out->upscaler_vram_bytes = upscaler_need_bytes;

    /* Check Frame Generation fit (downgrade x3 -> x2 -> OFF before hurting upscaling) */
    if (out->effective_fg_mode != (uint32_t)OPTI_FG_OFF) {
        uint32_t mult = out->effective_fg_multiplier;
        uint64_t need;

        if (out->effective_fg_mode == (uint32_t)OPTI_FG_MOTION && mult > (uint32_t)OPTI_FG_MULT_X2) {
            mult = (uint32_t)OPTI_FG_MULT_X2;
            out->fg_downgraded_x2 = 1u;
            if (out->degradation_reason[0] == '\0') {
                snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                         "Motion FG clamped from 3x to 2x");
            }
        }

        if (mult == (uint32_t)OPTI_FG_MULT_X3) {
            const uint64_t x3_big = (fg_x3_need_bytes < (UINT64_C(64) << 20))
                                        ? fg_x3_need_bytes
                                        : (UINT64_C(64) << 20);
            const int x3_ok = (fg_x3_need_bytes > 0u) &&
                              (free_sum >= upscaler_need_bytes + fg_x3_need_bytes + k_hard_headroom) &&
                              (free_big >= x3_big);
            if (!x3_ok) {
                mult = (uint32_t)OPTI_FG_MULT_X2;
                out->fg_downgraded_x2 = 1u;
                if (out->degradation_reason[0] == '\0') {
                    snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                             "FG 3x->2x: free %u MiB (need %u MiB + 80 MiB floor)",
                             (unsigned)(free_sum >> 20),
                             (unsigned)((upscaler_need_bytes + fg_x3_need_bytes) >> 20));
                }
            }
        }

        need = (mult == (uint32_t)OPTI_FG_MULT_X3) ? fg_x3_need_bytes : fg_x2_need_bytes;
        if (need > 0u) {
            const uint64_t fg_big = (need < (UINT64_C(64) << 20)) ? need : (UINT64_C(64) << 20);
            const int fg_ok = (free_sum >= upscaler_need_bytes + need + k_hard_headroom) &&
                              (free_big >= fg_big);
            if (!fg_ok && cfg->fg_auto_disable_oom) {
                const uint64_t orig_need = need;
                out->effective_fg_mode       = (uint32_t)OPTI_FG_OFF;
                out->effective_fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
                out->fg_oom_disabled         = 1u;
                need                         = 0u;
                if (out->oom_fallback_triggered) {
                    snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                             "upscaler + FG OOM: free %u MiB (largest %u MiB)",
                             (unsigned)(free_sum >> 20),
                             (unsigned)(free_big >> 20));
                } else {
                    snprintf(out->degradation_reason, sizeof(out->degradation_reason),
                             "FG disabled (OOM): free %u MiB (need %u MiB + 80 MiB floor)",
                             (unsigned)(free_sum >> 20),
                             (unsigned)((upscaler_need_bytes + orig_need) >> 20));
                }
            }
        }
        out->effective_fg_multiplier = mult;
        out->fg_vram_bytes           = need;
    }

    if (free_sum >= out->upscaler_vram_bytes + out->fg_vram_bytes) {
        out->remaining_headroom_bytes = free_sum - out->upscaler_vram_bytes - out->fg_vram_bytes;
    } else {
        out->remaining_headroom_bytes = 0u;
    }
}

/*
 * LSFG 4 allocates its fixed/work Direct Memory directly (not through the
 * Vulkan context or pacer scanout ring). Once running, the next probe sees
 * that memory already subtracted from true free DMEM, while the normal
 * budget check uses the verified pack's actual aligned fixed+work estimate
 * + 80 MiB floor (with the pipeline crediting the running graph once so it
 * is not double-counted). Keep the running instance only for the exact title
 * gate selected by the caller, and only while at least 32 MiB is really free.
 * Never credits future allocations and never relaxes the start requirement.
 */
int opti_dmem_keep_running_lsfg(const OptiDmemSnapshot *live_snap,
                                const OptiConfig       *cfg,
                                uint32_t                active_fg_mode,
                                uint32_t                active_fg_multiplier,
                                uint64_t                fg_x2_need_bytes,
                                uint64_t                fg_x3_need_bytes,
                                OptiBudgetDecision     *bd) {
    static const uint64_t k_keep_min_free = UINT64_C(32) << 20;
    uint64_t              need;
    uint32_t              mult = active_fg_multiplier;

    if (!live_snap || !cfg || !bd || !live_snap->free_probe_ok ||
        live_snap->total_free_bytes < k_keep_min_free) {
        return 0;
    }
    if (cfg->fg_mode != (uint32_t)OPTI_FG_LSFG ||
        active_fg_mode != (uint32_t)OPTI_FG_LSFG) {
        return 0;
    }
    if (bd->effective_fg_mode != (uint32_t)OPTI_FG_OFF) {
        return 0; /* Normal budget already keeps the requested generator. */
    }
    if (mult < (uint32_t)OPTI_FG_MULT_X2) {
        mult = (uint32_t)OPTI_FG_MULT_X2;
    } else if (mult > (uint32_t)OPTI_FG_MULT_X3) {
        mult = (uint32_t)OPTI_FG_MULT_X3;
    }
    need = (mult == (uint32_t)OPTI_FG_MULT_X3) ? fg_x3_need_bytes : fg_x2_need_bytes;
    bd->effective_fg_mode       = (uint32_t)OPTI_FG_LSFG;
    bd->effective_fg_multiplier = mult;
    bd->fg_vram_bytes           = need;
    bd->fg_oom_disabled         = 0u;
    snprintf(bd->degradation_reason, sizeof(bd->degradation_reason),
             "keep LSFG: budget asked OFF (free %u MiB, need %u MiB + 80 MiB floor); running instance kept",
             (unsigned)(live_snap->total_free_bytes >> 20),
             (unsigned)(need >> 20));
    return 1;
}

/* Late discovery of PB0's FSR inputs must not displace FG. The caller
 * passes its local config copy. Reuse the normal floors and fit checks. */
void opti_dmem_preserve_pbz_fg(const OptiDmemSnapshot *snap, OptiConfig *cfg,
                               uint64_t fg_x2, uint64_t fg_x3, OptiBudgetDecision *bd) {
    if (!bd->upscaler_vram_bytes || cfg->fg_mode == OPTI_FG_OFF ||
        (cfg->upscaler != OPTI_UPSCALER_FSR31 && cfg->upscaler != OPTI_UPSCALER_FSR31_SHARP &&
         cfg->upscaler != OPTI_UPSCALER_FSR4_FULL) ||
        (bd->effective_fg_mode != OPTI_FG_OFF && !bd->fg_downgraded_x2)) return;
    OptiBudgetDecision fg_only;
    const uint32_t requested = cfg->upscaler;
    cfg->upscaler = OPTI_UPSCALER_OFF;
    opti_dmem_evaluate_budget(snap, cfg, 0u, fg_x2, fg_x3, &fg_only);
    cfg->upscaler = requested;
    if (fg_only.effective_fg_mode != OPTI_FG_OFF &&
        (bd->effective_fg_mode == OPTI_FG_OFF ||
         fg_only.effective_fg_multiplier > bd->effective_fg_multiplier)) {
        *bd = fg_only;
        bd->oom_fallback_triggered = 1u;
        snprintf(bd->degradation_reason, sizeof(bd->degradation_reason),
                 "PB0: not enough memory for both. Keeping FG, FSR off.");
    }
}
