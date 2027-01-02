/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Prism5 Injectable In-Process PS5 GPU Module (src/module/module_main.c).
 *
 * Runs inside ANY target PS5 game PID after self-injection by src/loader/module_inject.c
 * (and compiles cleanly on host for ASan/UBSan unit testing via opti_module_host_*):
 *  - Validates OptiModuleBootstrap handoff & attaches to cross-process OptiSharedState
 *  - Initializes real libps5vk Vulkan 1.1 compute context (OptiVkContext) respecting
 *    the -1 GiB Direct Memory diet & hard VRAM budget cap
 *  - Registers built-in upscalers, open-source FG backends, and universal adapters
 *    (Profile -> PSSR GOT -> FSR2 Trampoline -> UE CVar -> DCB Probe) in-process
 *  - Runs dedicated background GPU worker thread compiling pipelines, pre-recording
 *    inline PM4 command blocks, handling Rest-Mode pause/resume, and publishing
 *    truthful GPU readiness & performance telemetry back to Web UI via lock-free IPC
 */

#include "module_internal.h"
#include "module_heap.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "adapters/adapter_api.h"
#include "adapters/adapter_internal.h"
#include "core/core_internal.h"
#include "gpu/flip_pacer.h"
#include "gpu/gpu_internal.h"
#include "gpu/gy_scope.h"
#include "gpu/vk_context.h"

#ifdef __PROSPERO__
extern int64_t sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t sceKernelMunmap(void *addr, size_t len) __attribute__((weak));
extern int32_t sceKernelQueryMemoryProtection(const void *addr,
                                              void      **start,
                                              void      **end,
                                              uint32_t   *prot) __attribute__((weak));
extern int32_t sceVideoOutSubmitFlip(int32_t handle,
                                     int32_t buf_idx,
                                     int32_t flip_mode,
                                     int64_t flip_arg) __attribute__((weak));
#endif

typedef int32_t (*OptiModAvailDmemFn)(int64_t, int64_t, size_t, int64_t *, size_t *);
typedef int32_t (*OptiModAllocDmemFn)(int64_t, int64_t, size_t, size_t, int, int64_t *);
typedef int32_t (*OptiModReleaseDmemFn)(int64_t, size_t);

typedef struct OptiModuleRuntime {
    OptiModuleBootstrap *boot;          /* Handshake struct (may live in shared/inproc page) */
    OptiModuleBootstrap  boot_copy;     /* Stable local copy of immutable bootstrap fields */
    OptiSharedState     *shm;
    int                  owns_shm_map;
    int                  custom_dmem_ops_installed;

    OptiVkContext        vk;
    OptiGpuPipeline      gpu;
    OptiFlipPacer        flip_pacer;
    int                  flip_pacer_init;
    OptiAdapterContext   adapter_ctx;
    OptiConfig           cfg;
    OptiDmemSnapshot     dmem;
    OptiAutoDiag         auto_diag_scratch;
    OptiProbeResult      probe_scratch;

    pthread_t            worker_thread;
    OptiWorkerStack      worker_stack;
    int                  worker_spawned;
    int                  compile_heap_init;
    int                  adapter_installed;
    int                  rest_paused;
    uint64_t             last_adapter_retry_ms;
    uint64_t             last_slow_tick_ms;
    uint64_t             last_dmem_probe_ms;
    uint64_t             swap_captured_ms;
    uint64_t             probe_capture_deadline_ms;
    uint64_t             probe_capture_base_samples;
    uint32_t             adapter_retry_count;
    uint32_t             idle_ticks_after_build;
    uint32_t             gy24_armed_gen;
    uint32_t             gy12_logged_gen;
    uint32_t             gy12_blocked_gen;
    uint8_t              gy26_drop_logs;
    uint8_t              critical_low_dmem;
    uint32_t             standby_free_mib;
    uint8_t              idle_flip_diag_logged;
    OptiDisplayTrace     display_trace;
    OptiNativeCadence    native_cadence;
    uint32_t             last_pacing_key;
    unsigned             pacing_logs;
    uint64_t             compat_start_ms;
    uint8_t              probe_capture_pending;
    uint8_t              probe_capture_temp_installed;
    char                 last_prof_diag[192];
    volatile int         running;
    volatile int         stop_flag;
    volatile int         teardown_done;
} OptiModuleRuntime;

static OptiModuleRuntime g_mod;

#ifndef __PROSPERO__
static int g_host_force_vk_unavail = 0;

void opti_module_host_set_vk_unavail(int unavail);
void opti_module_host_set_vk_unavail(int unavail) {
    g_host_force_vk_unavail = unavail ? 1 : 0;
}
#endif

static int module_vk_available(const OptiModuleRuntime *m) {
#ifdef OPTI_HAVE_PS5VK
    return (m && opti_vk_ctx_is_ready(&m->vk)) ? 1 : 0;
#elif !defined(__PROSPERO__)
    (void)m;
    return g_host_force_vk_unavail ? 0 : 1;
#else
    (void)m;
    return 1;
#endif
}

/* Exact Ghost of Yotei Base/02.002.000 scope (never a prefix or other version). */
static int module_gy_scope(const OptiModuleRuntime *m) {
    const char *ver;
    if (!m) {
        return 0;
    }
    ver = m->boot_copy.param_version[0] != '\0'
              ? m->boot_copy.param_version
              : m->boot_copy.game_version;
    return opti_gy_exact_scope(m->boot_copy.title_id, ver, m->boot_copy.console_model);
}

static int module_gy12_active(const OptiModuleRuntime *m) {
    return module_gy_scope(m) &&
           (m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_GY12_ACTIVE) != 0u;
}

/* Filter only the in-process effective config. No global or disk settings
 * are changed. Exact Yotei source validation gates FSR3/LSFG; variant 2 is
 * armed once per Apply generation. */
static void module_gy_apply_config(OptiModuleRuntime *m, OptiConfig *cfg) {
    if (!m || !cfg || !module_gy_scope(m)) {
        return;
    }
    if ((cfg->fg_mode == (uint32_t)OPTI_FG_FSR3 ||
         cfg->fg_mode == (uint32_t)OPTI_FG_LSFG) &&
        module_gy12_active(m) && m->flip_pacer_init &&
        m->gy24_armed_gen != cfg->generation &&
        !opti_flip_pacer_gy12_source_ready(&m->flip_pacer, cfg->fg_mode)) {
        int v;
        m->gy24_armed_gen = cfg->generation;
        v = opti_flip_pacer_gy23_next(&m->flip_pacer);
        opti_core_logf(v ? OPTI_LOG_INFO : OPTI_LOG_WARN, "GY24",
                       "auto-arm gen=%u mode=%s variant=%d (0: enter 3D and Apply again)",
                       (unsigned)cfg->generation, opti_fg_mode_name(cfg->fg_mode), v);
    }
    if (cfg->fg_mode != (uint32_t)OPTI_FG_OFF) {
        int allow = module_gy12_active(m) && m->flip_pacer_init &&
                    opti_flip_pacer_gy12_source_ready(&m->flip_pacer, cfg->fg_mode) &&
                    (!m->gy12_blocked_gen || m->gy12_blocked_gen != cfg->generation);
        if (!allow) {
            m->gy12_blocked_gen = cfg->generation;
        }
        if (m->gy12_logged_gen != cfg->generation) {
            m->gy12_logged_gen = cfg->generation;
            opti_core_logf(allow ? OPTI_LOG_INFO : OPTI_LOG_WARN, "GY12",
                           "requested=%s source_ready=%d (compressed: exact T# pair required for FSR, LSFG variant 2 only)",
                           opti_fg_mode_name(cfg->fg_mode), allow);
        }
        if (!allow) {
            cfg->fg_mode = (uint32_t)OPTI_FG_OFF;
        }
    }
    cfg->fg_multiplier          = 2u;
    cfg->upscaler               = (uint32_t)OPTI_UPSCALER_OFF;
    cfg->force_120hz            = 0u;
    cfg->drs_override_enabled   = 0u;
    cfg->adaptive_fg            = 0u;
    cfg->rcas_enabled           = 0u;
    cfg->color_grade_enabled    = 0u;
    cfg->skip_original_upscaler = 0u;
    cfg->split_compare_pct      = 0u;
}

/* In-process Direct Memory wrappers using pre-resolved target-PID kernel entrypoints */
static int64_t mod_dmem_get_total(void *ctx) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
#ifdef __PROSPERO__
    if (sceKernelGetDirectMemorySize) {
        const int64_t sz = sceKernelGetDirectMemorySize();
        if (sz > 0) {
            return sz;
        }
    }
#endif
    if (m && m->boot_copy.dmem_total_bytes > 0u) {
        return (int64_t)m->boot_copy.dmem_total_bytes;
    }
    return 0;
}

static int32_t mod_dmem_avail(void    *ctx,
                              int64_t  start,
                              int64_t  end,
                              size_t   align,
                              int64_t *out_addr,
                              size_t  *out_size) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    if (!m || m->boot_copy.fn_avail_direct == 0u) {
        return -1;
    }
    return ((OptiModAvailDmemFn)(uintptr_t)m->boot_copy.fn_avail_direct)(
        start, end, align, out_addr, out_size);
}

static int32_t mod_dmem_alloc(void    *ctx,
                              int64_t  start,
                              int64_t  end,
                              size_t   len,
                              size_t   align,
                              int      type,
                              int64_t *out_phys) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    if (!m || m->boot_copy.fn_alloc_direct == 0u) {
        return -1;
    }
    return ((OptiModAllocDmemFn)(uintptr_t)m->boot_copy.fn_alloc_direct)(
        start, end, len, align, type, out_phys);
}

static int32_t mod_dmem_release(void *ctx, int64_t phys, size_t len) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    if (!m || m->boot_copy.fn_release_direct == 0u) {
        return -1;
    }
    return ((OptiModReleaseDmemFn)(uintptr_t)m->boot_copy.fn_release_direct)(phys, len);
}

typedef int32_t (*OptiModMapDmemFn)(void **, size_t, int32_t, int32_t, int64_t, size_t);

static int32_t mod_lsfg_avail_bytes(void *ctx, uint64_t *out_free) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    int64_t  free_at = 0;
    size_t   free_bytes = 0;
    int64_t  total;
    if (!m || !out_free || m->boot_copy.fn_avail_direct == 0u) {
        return -1;
    }
    total = mod_dmem_get_total(ctx);
    if (total <= 0) {
        return -1;
    }
    if (mod_dmem_avail(ctx, 0, total, 0x10000u, &free_at, &free_bytes) != 0) {
        return -1;
    }
    *out_free = (uint64_t)free_bytes;
    return 0;
}

#ifdef __PROSPERO__
static int32_t mod_lsfg_map_query(void *ctx,
                                  uint64_t addr,
                                  uint64_t *start_out,
                                  uint64_t *end_out,
                                  uint32_t *prot_out) {
    void    *ms = NULL;
    void    *me = NULL;
    uint32_t prot = 0u;
    (void)ctx;
    if (!sceKernelQueryMemoryProtection ||
        sceKernelQueryMemoryProtection((const void *)(uintptr_t)addr,
                                       &ms, &me, &prot) != 0) {
        return -1;
    }
    if (start_out) { *start_out = (uint64_t)(uintptr_t)ms; }
    if (end_out)   { *end_out   = (uint64_t)(uintptr_t)me; }
    if (prot_out)  { *prot_out  = prot; }
    return 0;
}
#endif

static int32_t mod_lsfg_map_alloc_phys(void *ctx,
                                       uint64_t bytes,
                                       uint64_t align,
                                       int32_t type,
                                       int64_t *phys_out) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    int64_t total;
    if (!m || !phys_out || !bytes || m->boot_copy.fn_alloc_direct == 0u) {
        return -1;
    }
    total = mod_dmem_get_total(ctx);
    if (total <= 0 || (uint64_t)total < bytes) {
        return -1;
    }
    return mod_dmem_alloc(ctx, 0, total, (size_t)bytes, (size_t)align,
                          (int)type, phys_out);
}

static int32_t mod_lsfg_map_direct_cb(void *ctx,
                                      void **va,
                                      uint64_t bytes,
                                      int32_t prot,
                                      int32_t flags,
                                      int64_t phys,
                                      uint64_t align) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    if (!m || !va || !bytes || m->boot_copy.fn_map_direct == 0u) {
        return -1;
    }
    return ((OptiModMapDmemFn)(uintptr_t)m->boot_copy.fn_map_direct)(
        va, (size_t)bytes, prot, flags, phys, (size_t)align);
}

static void mod_lsfg_map_release_phys(void *ctx, int64_t phys, uint64_t bytes) {
    if (ctx && phys >= 0 && bytes > 0u) {
        (void)mod_dmem_release(ctx, phys, (size_t)bytes);
    }
}

static void mod_lsfg_map_unmap(void *ctx, void *va, uint64_t bytes) {
    (void)ctx;
#ifdef __PROSPERO__
    if (va && bytes > 0u && sceKernelMunmap) {
        (void)sceKernelMunmap(va, (size_t)bytes);
    }
#else
    (void)va; (void)bytes;
#endif
}

static int32_t mod_lsfg_alloc_map(void *ctx,
                                  uint64_t bytes,
                                  uint64_t align,
                                  uint64_t min_va,
                                  uint64_t max_va,
                                  int64_t *phys_out,
                                  void **va_out) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    int64_t total;
    if (!m || !phys_out || !va_out || !bytes ||
        m->boot_copy.fn_alloc_direct == 0u || m->boot_copy.fn_map_direct == 0u) {
        return -1;
    }
    total = mod_dmem_get_total(ctx);
    if (total <= 0 || (uint64_t)total < bytes) {
        return -1;
    }
    if (min_va != 0u || max_va != 0u) {
        OptiLsfg4MapCallbacks cb;
        memset(&cb, 0, sizeof(cb));
        cb.ctx          = (void *)m;
#ifdef __PROSPERO__
        cb.query_span   = sceKernelQueryMemoryProtection ? mod_lsfg_map_query : NULL;
#endif
        cb.alloc_phys   = mod_lsfg_map_alloc_phys;
        cb.map_direct   = mod_lsfg_map_direct_cb;
        cb.release_phys = mod_lsfg_map_release_phys;
        cb.unmap        = mod_lsfg_map_unmap;
        return opti_lsfg4_map_in_range(&cb, bytes, align, min_va, max_va,
                                       phys_out, va_out);
    }
    /* Unbounded GPU-visible work images: any VA is acceptable. */
    {
        uint32_t ai;
        uint32_t ti;
        uint64_t aligns[2];
        aligns[0] = (align >= 0x10000u) ? align : 0x10000u;
        aligns[1] = 0x200000u;
        for (ai = 0u; ai < 2u; ++ai) {
            const uint64_t al = aligns[ai];
            if (ai > 0u && al == aligns[0]) {
                continue;
            }
            for (ti = 0u; ti < 2u; ++ti) {
                const int types[2] = { 0, 12 };
                int64_t phys = -1;
                void   *va   = NULL;
                if (mod_dmem_alloc(ctx, 0, total, (size_t)bytes, (size_t)al,
                                   types[ti], &phys) != 0) {
                    continue;
                }
                if (((OptiModMapDmemFn)(uintptr_t)m->boot_copy.fn_map_direct)(
                        &va, (size_t)bytes, 0x33, 0, phys, (size_t)al) == 0 && va != NULL) {
                    *phys_out = phys;
                    *va_out   = va;
                    return 0;
                }
                (void)mod_dmem_release(ctx, phys, (size_t)bytes);
            }
        }
    }
    return -1;
}

static void mod_lsfg_unmap_release(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    const OptiModuleRuntime *m = (const OptiModuleRuntime *)ctx;
    if (va && bytes > 0u) {
#ifdef __PROSPERO__
        if (sceKernelMunmap) {
            (void)sceKernelMunmap(va, (size_t)bytes);
        }
#endif
    }
    if (m && phys >= 0 && bytes > 0u && m->boot_copy.fn_release_direct != 0u) {
        (void)mod_dmem_release(ctx, phys, (size_t)bytes);
    }
}

static void module_sleep_ms(unsigned int ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

int opti_display_trace_changed(OptiDisplayTrace *trace, const char *title, uint32_t model,
                               const OptiRuntimeTelemetry *tel, uint8_t append_state) {
    if (!trace || trace->count >= 8u || !title || !tel) return 0;
    const int pbz = !strncmp(title, "PPSA34579", 10u);
    const int wukong = !strncmp(title, "PPSA23226", 10u);
    const int crimson = !strncmp(title, "PPSA25286", 10u);
    if (model == OPTI_CONSOLE_PRO) {
        if (!pbz && !crimson) return 0;
    } else if (model != OPTI_CONSOLE_BASE ||
               (!pbz && !crimson && !wukong && strncmp(title, "PPSA20397", 10u) &&
                strncmp(title, "PPSA20396", 10u) && strncmp(title, "PPSA17599", 10u) &&
                strncmp(title, "PPSA01317", 10u))) {
        return 0;
    }
    const unsigned idle = wukong && !strncmp(tel->fg_pacer_detail, "waiting: no recent", 18u);
    const uint32_t key = (tel->active_upscaler & 15u) | ((tel->active_fg_mode & 15u) << 4) |
        ((tel->active_fg_multiplier & 3u) << 8) | ((tel->active_adapter & 15u) << 10) |
        ((uint32_t)tel->fg_buffers_registered << 14) | ((uint32_t)(tel->fg_flips_presented != 0u) << 15) |
        ((uint32_t)tel->display_refresh_hz << 16) | (idle << 24) |
        ((uint32_t)(pbz ? append_state : (crimson && tel->hdr_active)) << 25) |
        ((uint32_t)tel->hdmi_120hz_state << 28);
    if (trace->count && trace->previous == key) return 0;
    trace->previous = key;
    ++trace->count;
    return 1;
}

static void publish_module_telemetry(OptiModuleRuntime *m, uint64_t now_ms) {
    OptiRuntimeTelemetry tel;
    OptiBackendReadiness rdy;
    const OptiAdapter   *ad;

    if (!m || !m->shm) {
        return;
    }

    memset(&tel, 0, sizeof(tel));
    uint32_t seq = __atomic_load_n(&m->shm->telemetry_seq, __ATOMIC_ACQUIRE);
    if ((seq & 1u) || opti_ipc_read_telemetry(m->shm, &tel) != 0) return;

    ad = opti_adapter_get_active();
    if (ad) {
        tel.active_adapter = (uint32_t)ad->kind;
        memset(tel.active_adapter_name, 0, sizeof(tel.active_adapter_name));
        strncpy(tel.active_adapter_name,
                ad->name ? ad->name : opti_adapter_kind_name((uint32_t)ad->kind),
                sizeof(tel.active_adapter_name) - 1u);
    }

    tel.active_upscaler = m->gpu.upscaler_type;
    memset(tel.active_upscaler_name, 0, sizeof(tel.active_upscaler_name));
    strncpy(tel.active_upscaler_name,
            opti_upscaler_name(tel.active_upscaler),
            sizeof(tel.active_upscaler_name) - 1u);

    tel.active_fg_mode       = m->gpu.fg_mode;
    tel.active_fg_multiplier = m->gpu.fg_multiplier;
    memset(tel.active_fg_name, 0, sizeof(tel.active_fg_name));
    strncpy(tel.active_fg_name,
            opti_fg_mode_name(tel.active_fg_mode),
            sizeof(tel.active_fg_name) - 1u);

    if (m->gpu.pub_key.render_width > 0u) {
        tel.render_width  = m->gpu.pub_key.render_width;
        tel.render_height = m->gpu.pub_key.render_height;
        tel.output_width  = m->gpu.pub_key.output_width;
        tel.output_height = m->gpu.pub_key.output_height;
        tel.hdr_active    = m->gpu.pub_inputs.hdr_enabled;
    }

    tel.mem_diet_active =
        ((m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_HOST_INPROC) != 0u)
            ? m->dmem.diet_active
            : (((m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_MEM_DIET) != 0u) ? 1u : 0u);
    tel.oom_fallback_triggered = m->gpu.oom_fallback;
    tel.fg_oom_disabled        = m->gpu.fg_oom_disabled;
    tel.dmem_free_known        = m->dmem.free_probe_ok;
    tel.dmem_total_bytes       = m->dmem.total_bytes;
    tel.dmem_free_bytes        = m->dmem.total_free_bytes;
    tel.dmem_reserved_bytes    = m->gpu.vram_used_bytes;

    {
        OptiFlipPacerStats fpst;
        memset(&fpst, 0, sizeof(fpst));
        if (m->flip_pacer_init) {
            opti_flip_pacer_get_stats(&m->flip_pacer, &fpst);
            if (!m->idle_flip_diag_logged &&
                fpst.buffers_registered &&
                fpst.hooks_seen == 0u &&
                __atomic_load_n(&m->gpu.stat_frames, __ATOMIC_ACQUIRE) >= 60u) {
                m->idle_flip_diag_logged = 1u;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                               "pacer: 0 flip hook hits after 60 3D frames (got=0x%llx agc=%u alt_vo=%u acb_got=0x%llx vo_got=0x%llx)",
                               (unsigned long long)m->flip_pacer.cfg.flip_got_va,
                               (unsigned)m->flip_pacer.cfg.flip_is_agc_dcb,
                               (unsigned)m->flip_pacer.alt_vo_hook_installed,
                               (unsigned long long)m->boot_copy.agc_acb_flip_got_va,
                               (unsigned long long)m->boot_copy.vo_submit_flip_got_va);
            }
        }
        opti_gpu_pipeline_set_fg_flips_presented(&m->gpu, fpst.fg_flips_presented);

        opti_gpu_pipeline_get_stats_window(&m->gpu, &tel.gpu, &tel);
        opti_gpu_pipeline_get_readiness(&m->gpu, &rdy);

        tel.module_injected        = 1u;
        tel.ps5vk_linked           = rdy.ps5vk_linked;
        tel.fsr3_ready             = rdy.fsr3_ready;
        tel.fsr31_sharp_ready      = rdy.fsr31_sharp_ready;
        tel.fsr4_full_ready        = rdy.fsr4_full_ready;
        tel.fg_ready               = rdy.fg_ready;
        tel.trampoline_active      = (uint8_t)(opti_adapter_is_trampoline_active() ? 1u : 0u);
        tel.flip_pacer_active      = fpst.active;
        tel.real_dispatches        = rdy.real_dispatches;
        tel.pm4_blocks_inserted    = tel.gpu.pm4_blocks_inserted;
        tel.fg_flips_presented     = fpst.fg_flips_presented;
        tel.gpu.real_dispatches    = rdy.real_dispatches;
        tel.gpu.fg_flips_presented = fpst.fg_flips_presented;
        tel.fg_buffers_registered  = fpst.buffers_registered;
        const uint64_t published = __atomic_load_n(&m->flip_pacer.pub_seq, __ATOMIC_ACQUIRE);
        const uint64_t consumed = __atomic_load_n(&m->flip_pacer.worker_done, __ATOMIC_ACQUIRE);
        tel.fg_queue_depth = (published > consumed && published - consumed <= OPTI_FLIP_RING_SIZE)
                                 ? (uint8_t)(published - consumed) : 0u;
        tel.hdmi_120hz_state       = fpst.hdmi_120hz_state;
        tel.set_flip_rate_hooked   = fpst.set_rate_hook_installed;
        tel.fg_scanout_width       = fpst.scanout_width;
        tel.fg_scanout_height      = fpst.scanout_height;
        tel.display_refresh_hz     = (uint16_t)(fpst.refresh_hz > 0u ? fpst.refresh_hz : 60u);
        tel.flip_rate_clamps       = (uint16_t)(fpst.flip_rate_clamps > 65535u ? 65535u : fpst.flip_rate_clamps);
        tel.fg_capture_source      = fpst.capture_source;
        tel.fg_format_matched      = fpst.format_matched;
        if (fpst.swap_captured) {
            tel.hdr_active = fpst.scanout_hdr;
        }
        tel.custom_ml_loaded       = rdy.custom_ml_loaded;
        tel.custom_ml_fp16_active  = rdy.custom_ml_fp16;
        tel.custom_ml_steps        = rdy.custom_ml_steps;
        tel.custom_ml_vram_mib     = rdy.custom_ml_vram_mib;
        memset(tel.custom_ml_detail, 0, sizeof(tel.custom_ml_detail));
        if (rdy.custom_ml_detail[0] != '\0') {
            size_t dlen = strlen(rdy.custom_ml_detail);
            if (dlen >= sizeof(tel.custom_ml_detail)) {
                dlen = sizeof(tel.custom_ml_detail) - 1u;
            }
            memcpy(tel.custom_ml_detail, rdy.custom_ml_detail, dlen);
            tel.custom_ml_detail[dlen] = '\0';
        }
        memset(tel.fg_pacer_detail, 0, sizeof(tel.fg_pacer_detail));
        {
            const char *fsrc = fpst.detail[0] ? fpst.detail : "standby (FG OFF)";
            size_t      flen;
            if (!m->flip_pacer_init && m->critical_low_dmem) {
                fsrc = "standby (low DMEM, effects unavailable)";
            } else if (!m->flip_pacer_init && m->cfg.fg_mode != (uint32_t)OPTI_FG_OFF &&
                       !module_vk_available(m)) {
                fsrc = "standby (Vulkan unavailable)";
            }
            /* Registration on Crimson Desert can precede the first generated
             * presentation. Keep native errors and standby reasons verbatim. */
            if (fpst.buffers_registered && !fpst.fg_flips_presented &&
                !strncmp(fsrc, "presenting ", 11u)) {
                fsrc = "registered, waiting for first generated frame";
            }
            flen = strlen(fsrc);
            if (flen >= sizeof(tel.fg_pacer_detail)) {
                flen = sizeof(tel.fg_pacer_detail) - 1u;
            }
            memcpy(tel.fg_pacer_detail, fsrc, flen);
            tel.fg_pacer_detail[flen] = '\0';
            if (m->cfg.adaptive_fg && m->cfg.fg_mode == OPTI_FG_FSR3 &&
                m->flip_pacer_init && tel.active_fg_mode == OPTI_FG_FSR3 &&
                !strncmp(fsrc, "presenting ", 11u) && m->flip_pacer.adaptive_reason) {
                const char *why = m->flip_pacer.adaptive_mult != tel.active_fg_multiplier
                    ? "limited by pipeline" : m->flip_pacer.adaptive_reason;
                snprintf(tel.fg_pacer_detail + flen, sizeof(tel.fg_pacer_detail) - flen,
                         " / Auto: %s", why);
            }
        }
        if (m->flip_pacer_init && !m->rest_paused &&
            (m->display_trace.count < 8u || (m->flip_pacer.cfg.wukong_base && m->pacing_logs < 6u))) {
            const uint8_t state = __atomic_load_n(&m->flip_pacer.rt_append_state, __ATOMIC_ACQUIRE);
            if (m->flip_pacer.cfg.wukong_base && fpst.fg_flips_presented >= 60u &&
                m->pacing_logs < 6u) {
                const OptiFlipPacer *p = &m->flip_pacer;
                const int raw = __atomic_load_n(&p->game_raw_flip_rate, __ATOMIC_ACQUIRE);
                const unsigned hook = __atomic_load_n(&p->stat_hook_real_mfps, __ATOMIC_ACQUIRE);
                const unsigned mult = __atomic_load_n(&p->fg_multiplier, __ATOMIC_ACQUIRE);
                const unsigned period = (unsigned)(opti_flip_pacer_base_period_ns(p, mult) / 1000u);
                const unsigned key = 1u + ((unsigned)raw & 15u) + 16u * (hook < 45000u) +
                                     32u * (period / 1000u);
                if (key != m->last_pacing_key) {
                    m->last_pacing_key = key;
                    ++m->pacing_logs;
                    opti_core_logf(OPTI_LOG_INFO, "display",
                        "Wukong rate=%d hook_mfps=%u period_us=%u forced=%u verified120=%u vrr120=%u prefer60=%u",
                        raw, hook, period,
                        (unsigned)__atomic_load_n(&p->hdmi_120hz_forced, __ATOMIC_ACQUIRE),
                        (unsigned)__atomic_load_n(&p->adaptive_verified_120, __ATOMIC_ACQUIRE),
                        (unsigned)__atomic_load_n(&p->vrr_verified_120, __ATOMIC_ACQUIRE),
                        (unsigned)p->cfg.prefer60);
                }
            }
            if (opti_display_trace_changed(&m->display_trace, m->boot_copy.title_id,
                                           m->boot_copy.console_model, &tel, state)) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "display",
                               "%.9s ad=%u up=%u fg=%ux%u hz=%u hdmi=%u reg=%u fmt=%u hdr=%u "
                               "idle=%u rt=%u/%u hooks=%llu gen=%llu busy=%llu timeout=%llu",
                               m->boot_copy.title_id, tel.active_adapter, tel.active_upscaler,
                               tel.active_fg_mode, tel.active_fg_multiplier, (unsigned)tel.display_refresh_hz,
                               (unsigned)tel.hdmi_120hz_state, (unsigned)fpst.buffers_registered,
                               (unsigned)fpst.format_matched, (unsigned)fpst.scanout_hdr,
                               (unsigned)(strncmp(tel.fg_pacer_detail, "waiting: no recent", 18u) == 0),
                               (unsigned)state,
                               (unsigned)__atomic_load_n(&m->flip_pacer.rt_append_probes, __ATOMIC_RELAXED),
                               (unsigned long long)fpst.hooks_seen, (unsigned long long)fpst.fg_flips_presented,
                               (unsigned long long)fpst.busy_buf_waits, (unsigned long long)fpst.label_timeouts);
            }
        }
    }
    tel.inject_error      = 0;
    memset(tel.inject_detail, 0, sizeof(tel.inject_detail));
    strncpy(tel.inject_detail, "in-process GPU module active", sizeof(tel.inject_detail) - 1u);

    if (ad && !m->rest_paused) {
        (void)opti_adapter_query_drs(&m->adapter_ctx, &tel.drs);
    }

    /* Discard stale statistics if the daemon published lifecycle changes meanwhile. */
    if (__atomic_compare_exchange_n(&m->shm->telemetry_seq, &seq, seq + 1u, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        m->shm->telemetry = tel;
        opti_seqlock_write_end(&m->shm->telemetry_seq, seq + 1u);
    }
    __atomic_store_n(&m->shm->game_heartbeat_ms, now_ms, __ATOMIC_RELEASE);

    /* Update ONLY module-owned DMEM / OF / degradation fields in-place under
     * auto_diag_seq so loader's identity/dynsec/PRX fields and Wave 2 adapter's
     * cascade/DCB probe fields are never clobbered or zero-wiped under contention! */
    {
        uint32_t odd_seq;
        if (opti_seqlock_try_write_begin(&m->shm->auto_diag_seq, 256u, &odd_seq) == 0) {
            m->shm->auto_diag.dmem_total_mib         = (uint32_t)(m->dmem.total_bytes >> 20);
            m->shm->auto_diag.dmem_free_mib          = (uint32_t)(m->dmem.total_free_bytes >> 20);
            m->shm->auto_diag.dmem_largest_block_mib = (uint32_t)(m->dmem.largest_free_bytes >> 20);
            m->shm->auto_diag.compile_heap_mib       = opti_module_heap_current_mib();
            m->shm->auto_diag.upscaler_mib           = (uint32_t)(m->gpu.upscaler_vram_bytes >> 20);
            m->shm->auto_diag.fg_mib                 = (uint32_t)(m->gpu.fg_vram_bytes >> 20);
            m->shm->auto_diag.diet_applied =
                ((m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_HOST_INPROC) != 0u)
                    ? m->dmem.diet_active
                    : (((m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_MEM_DIET) != 0u) ? 1u : 0u);
            m->shm->auto_diag.scanout_bufs           = (uint8_t)(m->flip_pacer_init
                                                                     ? __atomic_load_n(&m->flip_pacer.gen_buf_count,
                                                                                       __ATOMIC_ACQUIRE)
                                                                     : 0u);
            m->shm->auto_diag.of_fg_active           = (uint8_t)(opti_gpu_fg_is_of_active(m->gpu.fg_state) ? 1u : 0u);
            memset(m->shm->auto_diag.degradation_reason, 0, sizeof(m->shm->auto_diag.degradation_reason));
            if (m->gpu.last_degradation_reason[0] != '\0') {
                snprintf(m->shm->auto_diag.degradation_reason,
                         sizeof(m->shm->auto_diag.degradation_reason),
                         "%.95s", m->gpu.last_degradation_reason);
            }
            opti_seqlock_write_end(&m->shm->auto_diag_seq, odd_seq);
        }
    }
}

static void module_log_profile_diag_if_changed(OptiModuleRuntime *m) {
    const char *diag = opti_profile_adapter_last_diag();
    if (!m || !diag || diag[0] == '\0') {
        return;
    }
    if (strcmp(m->last_prof_diag, diag) == 0) {
        return;
    }
    snprintf(m->last_prof_diag, sizeof(m->last_prof_diag), "%s", diag);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "module", "profile_vtable: %s", m->last_prof_diag);
}

/* Both the 2 ms top-up and the normal tick must honor startup ordering. */
static int module_tick_gpu(OptiModuleRuntime *m, uint64_t now_ms) {
    const uint32_t flags = m->boot_copy.flags;
    if (m->flip_pacer_init && (flags & (OPTI_BOOT_FLAG_WAIT_SWAP | OPTI_BOOT_FLAG_FG_FIRST))) {
        OptiFlipPacer *p = &m->flip_pacer;
        const int wait = opti_wait_for_game_buffers(flags & OPTI_BOOT_FLAG_WAIT_SWAP,
            m->cfg.fg_mode, m->gpu.fg_mode,
            opti_swap_available(__atomic_load_n(&p->swap_captured, __ATOMIC_ACQUIRE),
                                __atomic_load_n(&p->reconfig_in_progress, __ATOMIC_ACQUIRE),
                                __atomic_load_n(&p->swap_unsupported_fmt, __ATOMIC_ACQUIRE)));
        const int prime = (flags & OPTI_BOOT_FLAG_FG_FIRST) && m->boot_copy.flip_got_va &&
            !m->gpu.fg_oom_disabled && now_ms >= m->compat_start_ms &&
            now_ms - m->compat_start_ms < 15000u &&
            opti_prime_fg_first(flags, &m->cfg, m->gpu.upscaler_type,
                __atomic_load_n(&p->stat_hooks_seen, __ATOMIC_ACQUIRE),
                __atomic_load_n(&p->stat_fg_presented, __ATOMIC_ACQUIRE));
        if (wait || prime) {
            OptiConfig cfg = m->cfg;
            if (wait) cfg.fg_mode = OPTI_FG_OFF;
            if (prime) cfg.upscaler = OPTI_UPSCALER_OFF;
            (void)opti_gpu_worker_tick(&m->gpu, &cfg, &m->dmem);
            return wait;
        }
    }
    (void)opti_gpu_worker_tick(&m->gpu, &m->cfg, &m->dmem);
    return 0;
}

static int module_tick_internal(OptiModuleRuntime *m, int fast_only) {
    OptiRuntimeTelemetry tel;
    OptiConfig           latest_cfg;
    uint32_t             cmds;
    uint64_t             now_ms;
    int                  want_pause = 0;

    if (!m || !__atomic_load_n(&m->running, __ATOMIC_ACQUIRE)) {
        return -1;
    }

    now_ms = opti_core_now_ms();

    /* Check bootstrap or shared-IPC detach signal from daemon */
    if (m->boot &&
        __atomic_load_n(&m->boot->module_status, __ATOMIC_ACQUIRE) == (uint32_t)OPTI_MOD_STATUS_DETACHING) {
        __atomic_store_n(&m->stop_flag, 1, __ATOMIC_RELEASE);
        return 0;
    }

    /* Fast 2 ms cadence: top up the 16-slot GPU upscaler ring without syscall/IPC overhead */
    if (fast_only) {
        if (!m->rest_paused && module_vk_available(m)) {
            (void)module_tick_gpu(m, now_ms);
        }
        return 0;
    }
    m->last_slow_tick_ms = now_ms;

    if (m->shm) {
        memset(&tel, 0, sizeof(tel));
        if (opti_ipc_read_telemetry(m->shm, &tel) == 0) {
            if (tel.lifecycle_state == (uint32_t)OPTI_STATE_DETACHING) {
                __atomic_store_n(&m->stop_flag, 1, __ATOMIC_RELEASE);
                return 0;
            }
            if (tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDING ||
                tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDED) {
                want_pause = 1;
            }
        }

        if (opti_ipc_read_config(m->shm, &latest_cfg) == 0) {
            opti_apply_local_compat(m->boot_copy.flags, &latest_cfg);
            module_gy_apply_config(m, &latest_cfg);
            const int gen_changed = (latest_cfg.generation != m->cfg.generation);
            if (gen_changed || memcmp(&latest_cfg, &m->cfg, sizeof(m->cfg)) != 0) {
                m->cfg = latest_cfg;
                opti_core_log_set_level(m->cfg.log_level);
                if (gen_changed && m->flip_pacer_init && !want_pause &&
                    m->cfg.fg_mode != (uint32_t)OPTI_FG_OFF) {
                    opti_flip_pacer_clear_auto_pause(&m->flip_pacer);
                }
                if (m->adapter_installed && !want_pause) {
                    OptiConfig ad_cfg = m->cfg;
                    if (m->gpu.oom_fallback &&
                        m->gpu.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF) {
                        ad_cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
                    }
                    opti_adapter_sync_config(&m->adapter_ctx, &ad_cfg);
                    if (m->cfg.drs_override_enabled) {
                        (void)opti_adapter_apply_drs(&m->adapter_ctx,
                                                     m->cfg.drs_min_pct,
                                                     m->cfg.drs_max_pct,
                                                     m->cfg.render_scale_pct);
                    }
                }
            }
        }

        /* Handle in-process commands without stealing daemon-only commands */
        cmds = __atomic_load_n(&m->shm->pending_cmds, __ATOMIC_ACQUIRE);
        if ((cmds & (uint32_t)OPTI_CMD_RESET_HISTORY) != 0u) {
            __atomic_fetch_and(&m->shm->pending_cmds, ~(uint32_t)OPTI_CMD_RESET_HISTORY, __ATOMIC_ACQ_REL);
            opti_gpu_pipeline_request_reset(&m->gpu);
        }
        if ((cmds & (uint32_t)OPTI_CMD_TRIGGER_PROBE) != 0u) {
            const OptiAdapter *cur_ad = opti_adapter_get_active();
            const int          has_live_dcb_got =
                ((m->adapter_ctx.agc_submit_dcb_got_va != 0u &&
                  (m->adapter_ctx.agc_submit_dcb_got_va & 7ull) == 0u) ||
                 (m->adapter_ctx.agc_submit_multi_dcb_got_va != 0u &&
                  (m->adapter_ctx.agc_submit_multi_dcb_got_va & 7ull) == 0u));
            __atomic_fetch_and(&m->shm->pending_cmds, ~(uint32_t)OPTI_CMD_TRIGGER_PROBE, __ATOMIC_ACQ_REL);
            if (m->adapter_installed && cur_ad && cur_ad->kind == OPTI_ADAPTER_PSSR &&
                has_live_dcb_got && !m->critical_low_dmem && module_vk_available(m)) {
                memset(&m->probe_scratch, 0, sizeof(m->probe_scratch));
                m->probe_scratch.status = (uint32_t)OPTI_PROBE_CAPTURING;
                snprintf(m->probe_scratch.summary, sizeof(m->probe_scratch.summary),
                         "Capturing live read-only DCB/T# stream on PS5 Pro...");
                (void)opti_ipc_try_write_probe(m->shm, &m->probe_scratch, 256u);
                if (!m->probe_capture_temp_installed) {
                    const OptiAdapter *probe_ad = opti_adapter_probe_get();
                    if (probe_ad && probe_ad->install &&
                        probe_ad->install(&m->adapter_ctx) == 0) {
                        m->probe_capture_temp_installed = 1u;
                    }
                }
                m->probe_capture_base_samples = opti_probe_live_sample_count();
                opti_probe_request_rediscovery();
                m->probe_capture_deadline_ms  = now_ms + 1500u;
                m->probe_capture_pending      = 1u;
            } else {
                memset(&m->probe_scratch, 0, sizeof(m->probe_scratch));
                (void)opti_adapter_trigger_probe(&m->adapter_ctx);
                if (opti_adapter_get_probe_result(&m->adapter_ctx, &m->probe_scratch) == 0) {
                    (void)opti_ipc_try_write_probe(m->shm, &m->probe_scratch, 256u);
                }
            }
        }
        if (m->probe_capture_pending) {
            const uint64_t cur_samples = opti_probe_live_sample_count();
            const int      timed_out   = (now_ms >= m->probe_capture_deadline_ms ||
                                          now_ms + 1500u < m->probe_capture_deadline_ms)
                                             ? 1
                                             : 0;
            if (cur_samples == m->probe_capture_base_samples && !timed_out) {
                opti_probe_continue_capture();
            } else {
                const OptiAdapter *cur_ad = opti_adapter_get_active();
                memset(&m->probe_scratch, 0, sizeof(m->probe_scratch));
                (void)opti_adapter_trigger_probe(&m->adapter_ctx);
                if (opti_adapter_get_probe_result(&m->adapter_ctx, &m->probe_scratch) == 0) {
                    (void)opti_ipc_try_write_probe(m->shm, &m->probe_scratch, 256u);
                }
                m->probe_capture_pending = 0u;
                if (m->probe_capture_temp_installed) {
                    if (!cur_ad || cur_ad->kind != OPTI_ADAPTER_PROBE) {
                        const OptiAdapter *probe_ad = opti_adapter_probe_get();
                        if (probe_ad && probe_ad->uninstall) {
                            probe_ad->uninstall(&m->adapter_ctx);
                        }
                    }
                    m->probe_capture_temp_installed = 0u;
                }
            }
        }
    }

    /* Respect PS5 Rest-Mode pause/resume strictly (pause Flip Pacer -> drain GPU -> unregister!) */
    if (want_pause && !m->rest_paused) {
        m->rest_paused = 1;
        opti_core_log_set_disk_enabled(0);
        if (m->flip_pacer_init) {
            opti_flip_pacer_pause(&m->flip_pacer);
        }
        opti_gpu_pipeline_suspend_scanout(&m->gpu, 1);
    } else if (!want_pause && m->rest_paused) {
        m->rest_paused = 0;
        opti_core_log_set_disk_enabled(1);
        opti_gpu_pipeline_resume(&m->gpu);
        if (m->flip_pacer_init) {
            opti_flip_pacer_resume(&m->flip_pacer);
        }
    }

    if (!m->rest_paused) {
        if (!m->critical_low_dmem && module_vk_available(m)) {
            /*
             * Bounded delayed adapter attach / upgrade retry:
             *  - Never tear down dcb_probe + ue_cvar on PS5 Base when default.ini prefers pssr_got
             *    (Pro-only) â€” doing so every 500 ms rescanned all VMAs, oscillated r.TSR.AsyncCompute
             *    (2 -> 0 -> 2), and destroyed dcb_probe's splice lock!
             *  - Even when a higher-priority adapter IS reachable (e.g. PS5 Pro PSSR or profile),
             *    probe with opti_adapter_select() BEFORE uninstalling dcb_probe, cap to 6 retries
             *    at 2000 ms intervals, and only swap if a real higher-priority adapter actually matches.
             */
            const OptiAdapter *cur_ad  = opti_adapter_get_active();
            const uint32_t     pref_ad = m->boot_copy.active_profile.preferred_adapter;
            const int          has_live_dcb_got =
                ((m->adapter_ctx.agc_submit_dcb_got_va != 0u &&
                  (m->adapter_ctx.agc_submit_dcb_got_va & 7ull) == 0u) ||
                 (m->adapter_ctx.agc_submit_multi_dcb_got_va != 0u &&
                  (m->adapter_ctx.agc_submit_multi_dcb_got_va & 7ull) == 0u));
            const int          want_dcb_over_pssr =
                (has_live_dcb_got &&
                 ((m->cfg.upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
                   m->cfg.upscaler != (uint32_t)OPTI_UPSCALER_PSSR) ||
                  (m->cfg.upscaler == (uint32_t)OPTI_UPSCALER_PSSR &&
                   (m->cfg.rcas_enabled || m->cfg.color_grade_enabled || m->cfg.split_compare_pct > 0u))));
            const int          pref_reachable =
                (pref_ad != (uint32_t)OPTI_ADAPTER_NONE &&
                 pref_ad != (uint32_t)OPTI_ADAPTER_PROBE &&
                 !(pref_ad == (uint32_t)OPTI_ADAPTER_PSSR &&
                   (m->boot_copy.console_model != (uint32_t)OPTI_CONSOLE_PRO ||
                    m->boot_copy.pssr_write_got_va == 0u ||
                    want_dcb_over_pssr)));
            const int          want_upgrade =
                (!m->adapter_installed && m->adapter_retry_count < 20u) ||
                (cur_ad && cur_ad->kind == OPTI_ADAPTER_PROBE &&
                 pref_reachable &&
                 m->adapter_retry_count < 6u);
            const uint64_t     retry_interval_ms = m->adapter_installed ? 2000u : 500u;

            /* Live PS5 Pro hot-swap: if user started in OFF/PSSR (pssr_got active) and switched
             * mid-session to FSR 3.1 / FSR 4 / DLSS or PSSR post-FX, swap pssr_got -> dcb_probe! */
            if (m->adapter_installed && cur_ad && cur_ad->kind == OPTI_ADAPTER_PSSR && want_dcb_over_pssr) {
                if (m->probe_capture_temp_installed) {
                    const OptiAdapter *probe_ad = opti_adapter_probe_get();
                    if (probe_ad && probe_ad->uninstall) {
                        probe_ad->uninstall(&m->adapter_ctx);
                    }
                    m->probe_capture_temp_installed = 0u;
                    m->probe_capture_pending        = 0u;
                    memset(&m->probe_scratch, 0, sizeof(m->probe_scratch));
                    m->probe_scratch.status = OPTI_PROBE_ERROR;
                    snprintf(m->probe_scratch.summary, sizeof(m->probe_scratch.summary),
                             "Capture cancelled by adapter change");
                    (void)opti_ipc_try_write_probe(m->shm, &m->probe_scratch, 256u);
                }
                opti_adapter_uninstall_active(&m->adapter_ctx);
                m->adapter_installed = 0;
                opti_gpu_pipeline_set_adapter_kind(&m->gpu, (uint32_t)OPTI_ADAPTER_NONE);
                if (opti_adapter_install_active(&m->adapter_ctx) == 0) {
                    const OptiAdapter *new_ad = opti_adapter_get_active();
                    m->adapter_installed      = 1;
                    opti_gpu_pipeline_set_adapter_kind(&m->gpu,
                                                       new_ad ? (uint32_t)new_ad->kind : (uint32_t)OPTI_ADAPTER_NONE);
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                                   "PS5 Pro upscaler swap requested; switched adapter pssr_got -> %s",
                                   (new_ad && new_ad->name) ? new_ad->name : "dcb_probe");
                    opti_adapter_sync_config(&m->adapter_ctx, &m->cfg);
                    if (m->cfg.drs_override_enabled) {
                        (void)opti_adapter_apply_drs(&m->adapter_ctx,
                                                     m->cfg.drs_min_pct,
                                                     m->cfg.drs_max_pct,
                                                     m->cfg.render_scale_pct);
                    }
                }
                module_log_profile_diag_if_changed(m);
            } else if (want_upgrade &&
                (now_ms < m->last_adapter_retry_ms ||
                 (now_ms - m->last_adapter_retry_ms) >= retry_interval_ms)) {
                m->last_adapter_retry_ms = now_ms;
                m->adapter_retry_count++;
                if (m->adapter_installed && cur_ad && cur_ad->kind == OPTI_ADAPTER_PROBE) {
                    int                best_conf = 0;
                    const OptiAdapter *best_ad   = opti_adapter_select(&m->adapter_ctx, &best_conf);
                    if (best_ad && best_ad->kind != OPTI_ADAPTER_PROBE) {
                        opti_adapter_uninstall_active(&m->adapter_ctx);
                        m->adapter_installed = 0;
                        opti_gpu_pipeline_set_adapter_kind(&m->gpu, (uint32_t)OPTI_ADAPTER_NONE);
                    }
                }
                if (!m->adapter_installed && opti_adapter_install_active(&m->adapter_ctx) == 0) {
                    const OptiAdapter *new_ad = opti_adapter_get_active();
                    m->adapter_installed      = 1;
                    opti_gpu_pipeline_set_adapter_kind(&m->gpu,
                                                       new_ad ? (uint32_t)new_ad->kind : (uint32_t)OPTI_ADAPTER_NONE);
                    if (new_ad && new_ad->kind != OPTI_ADAPTER_PROBE) {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                                       "delayed adapter attach succeeded (%s) after %u retries",
                                       new_ad->name ? new_ad->name : opti_adapter_kind_name((uint32_t)new_ad->kind),
                                       m->adapter_retry_count);
                    }
                    opti_adapter_sync_config(&m->adapter_ctx, &m->cfg);
                    if (m->cfg.drs_override_enabled) {
                        (void)opti_adapter_apply_drs(&m->adapter_ctx,
                                                     m->cfg.drs_min_pct,
                                                     m->cfg.drs_max_pct,
                                                     m->cfg.render_scale_pct);
                    }
                }
                module_log_profile_diag_if_changed(m);
            }
        }

        {
            const int pssr_live = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_PRO &&
                                   m->cfg.upscaler == (uint32_t)OPTI_UPSCALER_PSSR) ? 1 : 0;
            /* Rate-limit kernel Direct Memory probing (500 ms active, 2500 ms in OOM/standby)
             * so kernel DMEM lock walks never contend with streaming engines on tight titles. */
            const uint64_t dmem_probe_interval_ms =
                (m->critical_low_dmem || m->gpu.oom_fallback != 0u) ? 2500u : 500u;
            if (m->last_dmem_probe_ms == 0u ||
                now_ms < m->last_dmem_probe_ms ||
                (now_ms - m->last_dmem_probe_ms) >= dmem_probe_interval_ms) {
                m->last_dmem_probe_ms = now_ms > 0u ? now_ms : 1u;
                opti_dmem_probe(&m->cfg, pssr_live, &m->dmem);
                m->dmem.ownership_sampled = 1u;
                m->dmem.vk_at_probe = opti_vk_ctx_allocated_bytes(m->gpu.vk_ctx);
                m->dmem.scanout_at_probe =
                    opti_flip_pacer_owned_dmem_bytes(&m->flip_pacer);
                if (m->dmem.free_probe_ok && m->boot_copy.dmem_budget_bytes > 0u &&
                    m->dmem.safe_budget_bytes > m->boot_copy.dmem_budget_bytes) {
                    m->dmem.safe_budget_bytes = m->boot_copy.dmem_budget_bytes;
                }
            }
            const int vk_ok = module_vk_available(m);
            int wait_swap = 0;
            if (!vk_ok) {
                OptiConfig tick_cfg = m->cfg;
                const int  want_any = (m->cfg.upscaler != (uint32_t)OPTI_UPSCALER_OFF ||
                                       m->cfg.fg_mode != (uint32_t)OPTI_FG_OFF) ? 1 : 0;
                tick_cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
                tick_cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;
                (void)opti_gpu_worker_tick(&m->gpu, &tick_cfg, &m->dmem);
                if (module_gy_scope(m) && !module_gy12_active(m)) {
                    snprintf(m->gpu.last_degradation_reason,
                             sizeof(m->gpu.last_degradation_reason),
                             "Yotei: memory cut not active; Vulkan/pacer skipped");
                } else if (m->critical_low_dmem) {
                    snprintf(m->gpu.last_degradation_reason,
                             sizeof(m->gpu.last_degradation_reason),
                             "Safe standby: %u MiB free DMEM at startup (<= 96 MiB) - %s",
                             (unsigned)m->standby_free_mib,
                             opti_low_dmem_reason(m->boot_copy.flags, m->cfg.mem_diet_mode));
                } else if (want_any) {
                    const uint32_t perr = (uint32_t)opti_vk_ctx_win_pool_err(&m->vk);
                    if ((perr & 0xFF000000u) == 0x10000000u) {
                        snprintf(m->gpu.last_degradation_reason,
                                 sizeof(m->gpu.last_degradation_reason),
                                 "32-bit VA window full (perr=0x%x) - launch game with Prism5 running",
                                 (unsigned)perr);
                    } else {
                        snprintf(m->gpu.last_degradation_reason,
                                 sizeof(m->gpu.last_degradation_reason),
                                 "Vulkan unavailable (vk=stub, vkres=%d)",
                                 (int)opti_vk_ctx_last_vk_result(&m->vk));
                    }
                } else {
                    m->gpu.last_degradation_reason[0] = '\0';
                }
            } else {
                wait_swap = module_tick_gpu(m, now_ms);
            }

            /* Suppress WC PM4 probe walks whenever Vulkan is down or the upscaler was OOM-disabled
             * (wait for resolution discovery unless free DMEM is critically tight < 120 MiB so
             * 1440p/1080p titles never deadlock on the tick-0 4K default budget estimate). */
            {
                const int up_oom_resolved =
                    (m->gpu.pub_key.output_width > 0u ||
                     (m->dmem.free_probe_ok && m->dmem.total_free_bytes < (UINT64_C(120) << 20))) ? 1 : 0;
                const int oom_bypass =
                    (!vk_ok ||
                     (m->cfg.upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
                      m->gpu.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF &&
                      m->gpu.oom_fallback != 0u &&
                      up_oom_resolved)) ? 1 : 0;
                opti_adapter_probe_set_oom_bypass(oom_bypass);
            }

            /* Adaptive Base PS5 DMEM diet: once pipelines have compiled and settled for ~1 s on
             * Base PS5 (or under <= 384 MiB free on any model), OR immediately under low DMEM
             * (<= 384 MiB, incl. early-diet floor), OR once idle on Base PS5 with no active
             * upscaler or pending FG build, trim the idle compile heap to return 40-64 MiB to
             * the game/level-load pool (and re-trim after any lazy re-acquisition!). */
            if (m->compile_heap_init) {
                const uint32_t before_mib = opti_module_heap_current_mib();
                int            trim_imm   = 0;
                int            trim_idle  = 0;
                const int      live_rdy   = __atomic_load_n(&m->gpu.live_ready, __ATOMIC_ACQUIRE) ? 1 : 0;
                const int      fg_rdy     =
                    (m->flip_pacer_init &&
                     __atomic_load_n(&m->flip_pacer.swap_fg_ready, __ATOMIC_ACQUIRE))
                        ? 1
                        : 0;
                const int      fg_blocked =
                    (m->gpu.fg_oom_disabled != 0u ||
                     (m->flip_pacer_init &&
                      (__atomic_load_n(&m->flip_pacer.swap_unsupported_fmt, __ATOMIC_ACQUIRE) != 0u ||
                       (__atomic_load_n(&m->flip_pacer.separate_set_failed, __ATOMIC_ACQUIRE) != 0u &&
                        __atomic_load_n(&m->flip_pacer.buffers_registered, __ATOMIC_ACQUIRE) == 0u))))
                        ? 1
                        : 0;
                const uint32_t eff_up_type =
                    (m->gpu.upscaler_type != (uint32_t)OPTI_UPSCALER_OFF)
                        ? m->gpu.upscaler_type
                        : ((m->cfg.upscaler != (uint32_t)OPTI_UPSCALER_OFF && m->gpu.oom_fallback == 0u)
                               ? m->cfg.upscaler
                               : (uint32_t)OPTI_UPSCALER_OFF);
                if (before_mib > 0u &&
                    opti_module_eval_compile_heap_trim(m->dmem.console_model,
                                                       m->dmem.total_free_bytes,
                                                       (int)m->dmem.free_probe_ok,
                                                       eff_up_type,
                                                       live_rdy,
                                                       m->flip_pacer_init,
                                                       m->gpu.fg_mode,
                                                       fg_blocked,
                                                       fg_rdy,
                                                       &trim_imm,
                                                       &trim_idle)) {
                    if (m->idle_ticks_after_build < 20u) {
                        m->idle_ticks_after_build++;
                    }
                    if (trim_imm || m->idle_ticks_after_build >= 20u) {
                        if (opti_module_heap_trim_idle()) {
                            m->idle_ticks_after_build = 0u;
                            m->last_dmem_probe_ms     = 0u; /* Re-probe next tick to reflect reclaimed DMEM */
                            opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                                           "trimmed idle DM compile heap (%u MiB reclaimed for %s%s)",
                                           before_mib,
                                           (m->dmem.console_model == (uint32_t)OPTI_CONSOLE_BASE)
                                               ? "Base PS5"
                                               : "PS5",
                                           trim_imm ? "; low DMEM"
                                                    : (trim_idle ? "; idle standby" : ""));
                        }
                    }
                } else {
                    m->idle_ticks_after_build = 0u;
                }
            }
            if (m->flip_pacer_init) {
                const int     vk_fg_unavail = (m->cfg.fg_mode != (uint32_t)OPTI_FG_OFF && !vk_ok) ? 1 : 0;
                const int     want_fg_cfg   = (vk_ok &&
                                               m->gpu.fg_mode != (uint32_t)OPTI_FG_OFF &&
                                               !m->rest_paused &&
                                               !m->gpu.fg_oom_disabled) ? 1 : 0;
                const int     ext_fg_lock = (m->boot_copy.flip_got_va == 0u) ? 1 : 0;
                const uint8_t swap_cap    = __atomic_load_n(&m->flip_pacer.swap_captured, __ATOMIC_ACQUIRE);
                int           want_fg     = ext_fg_lock ? 0 : want_fg_cfg;
                int           warmup_wait = 0;

                /* Latch swapchain capture timestamp for zero-INI boot/logo warmup guard */
                if (swap_cap) {
                    if (m->swap_captured_ms == 0u) {
                        m->swap_captured_ms = (now_ms > 0u) ? now_ms : 1u;
                    }
                } else {
                    m->swap_captured_ms = 0u;
                }

                /* Loading-screen warmup gate: keep Flip Pacer in transparent passthrough until
                 * 3D rendering is live or boot/logo VideoOut transitions have settled.
                 *  - MOTION FG on MV-providing 3D adapters (profile/fsr2): fast unlock as soon as
                 *    frames_proc >= 16 AND valid MVs; plus safety fallback at hooks_seen >= 300
                 *    AND >= 5s (unconditional so transient 1..15 MV frames can never deadlock).
                 *  - Standalone Optical-Flow FG (OPTI_FG_FSR3) or non-MV adapters (probe/pssr/ue):
                 *    unlock on frames_proc >= 16 OR (hooks_seen >= 300 AND >= 5s since capture)
                 *    without requiring mv_valid != 0. */
                int acb_only_standby = 0;
                if (!ext_fg_lock && want_fg_cfg && swap_cap) {
                    const OptiAdapter *ad_now = opti_adapter_get_active();
                    const int          need_mv_3d =
                        (m->gpu.fg_mode == (uint32_t)OPTI_FG_MOTION &&
                         ad_now != NULL &&
                         (ad_now->kind == OPTI_ADAPTER_PROFILE ||
                          ad_now->kind == OPTI_ADAPTER_FSR2));
                    const uint64_t frames_proc =
                        __atomic_load_n(&m->gpu.stat_frames, __ATOMIC_ACQUIRE);
                    const uint32_t mv_valid =
                        __atomic_load_n(&m->gpu.stat_mv_valid, __ATOMIC_ACQUIRE);
                    const uint64_t hooks_seen =
                        __atomic_load_n(&m->flip_pacer.stat_hooks_seen, __ATOMIC_ACQUIRE);
                    const uint64_t swap_elapsed_ms =
                        (m->swap_captured_ms > 0u && now_ms >= m->swap_captured_ms)
                            ? (now_ms - m->swap_captured_ms)
                            : 0u;
                    int warmup_ready;
                    if (need_mv_3d) {
                        warmup_ready = (frames_proc >= 16u && mv_valid != 0u) ||
                                       (hooks_seen >= 300u && swap_elapsed_ms >= 5000u);
                    } else {
                        warmup_ready = (frames_proc >= 16u) ||
                                       (hooks_seen >= 300u && swap_elapsed_ms >= 5000u);
                    }
                    if (!warmup_ready) {
                        want_fg     = 0;
                        warmup_wait = 1;
                    }
                }
                if (m->flip_pacer.alt_acb_hook_installed &&
                    __atomic_load_n(&m->flip_pacer.stat_acb_flips_seen, __ATOMIC_ACQUIRE) >= 16u &&
                    __atomic_load_n(&m->flip_pacer.stat_hooks_seen, __ATOMIC_ACQUIRE) == 0u) {
                    want_fg          = 0;
                    acb_only_standby = 1;
                }

                const int native_title = (m->boot_copy.flags & OPTI_BOOT_FLAG_NATIVE60) != 0u;
                const int native_hold = native_title && opti_native_cadence_hold(&m->native_cadence,
                    want_fg_cfg && !ext_fg_lock && !acb_only_standby && swap_cap &&
                    !__atomic_load_n(&m->flip_pacer.lag_paused, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->flip_pacer.gpu_fault_paused, __ATOMIC_ACQUIRE) &&
                    __atomic_load_n(&m->flip_pacer.refresh_measured, __ATOMIC_ACQUIRE) &&
                    __atomic_load_n(&m->flip_pacer.verified_native_60, __ATOMIC_ACQUIRE) &&
                    __atomic_load_n(&m->flip_pacer.refresh_hz, __ATOMIC_ACQUIRE) == 60u &&
                    !__atomic_load_n(&m->flip_pacer.stat_gen_mfps, __ATOMIC_ACQUIRE),
                    __atomic_load_n(&m->flip_pacer.stat_hook_fps_last_ns, __ATOMIC_ACQUIRE),
                    __atomic_load_n(&m->flip_pacer.stat_hook_real_mfps, __ATOMIC_ACQUIRE));
                if (native_hold) want_fg = 0;

                if (m->gpu.pub_key.output_width > 0u && m->gpu.pub_key.output_height > 0u) {
                    opti_flip_pacer_set_scanout_hint(&m->flip_pacer,
                                                     m->gpu.pub_key.output_width,
                                                     m->gpu.pub_key.output_height,
                                                     m->gpu.pub_inputs.hdr_enabled);
                }
                __atomic_store_n(&m->flip_pacer.fg_low_latency,
                                 want_fg && opti_config_low_latency(&m->cfg, m->gpu.fg_mode,
                                                                    m->flip_pacer.cfg.gta_vi_base),
                                 __ATOMIC_RELEASE);
                opti_flip_pacer_set_enabled(&m->flip_pacer,
                                            want_fg,
                                            m->gpu.fg_multiplier,
                                            m->cfg.fg_antilag ? 1 : 0);
                if (vk_fg_unavail) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       "standby (Vulkan unavailable)");
                } else if (ext_fg_lock && want_fg_cfg) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       "standby (external FG active)");
                } else if (acb_only_standby && want_fg_cfg) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       "standby (async-compute ACB flip)");
                } else if (wait_swap) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       __atomic_load_n(&m->flip_pacer.swap_unsupported_fmt, __ATOMIC_ACQUIRE)
                            ? "standby (unsupported buffer format)"
                            : "waiting for buffers (switch SDR/HDR once if supported)");
                } else if (native_hold) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       "native 60 FPS on 60 Hz, waiting for headroom");
                } else if (warmup_wait) {
                    opti_flip_pacer_set_standby_detail(&m->flip_pacer,
                                                       "standby (waiting for 3D frames)");
                }
                (void)opti_flip_pacer_request_120hz(&m->flip_pacer, m->cfg.force_120hz ? 1 : 0);
                if (want_fg &&
                    !__atomic_load_n(&m->flip_pacer.lag_paused, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->flip_pacer.gpu_fault_paused, __ATOMIC_ACQUIRE)) {
                    if (m->dmem.free_probe_ok) {
                        static const uint64_t k_sc_floor = UINT64_C(80) << 20;
                        const uint64_t        pacer_held =
                            opti_flip_pacer_owned_dmem_bytes(&m->flip_pacer);
                        const uint64_t sc_credit = m->dmem.ownership_sampled ? m->dmem.scanout_at_probe : pacer_held;
                        const uint64_t vk_now = opti_vk_ctx_allocated_bytes(m->gpu.vk_ctx);
                        const uint64_t added = m->dmem.ownership_sampled && vk_now > m->dmem.vk_at_probe
                                                   ? vk_now - m->dmem.vk_at_probe : 0u;
                        const uint64_t available = m->dmem.total_free_bytes + sc_credit;
                        const uint64_t sc_free = available > added ? available - added : 0u;
                        uint64_t              live_sc_budget =
                            (sc_free > k_sc_floor) ? (sc_free - k_sc_floor) : 0u;
                        if (m->boot_copy.dmem_budget_bytes > 0u &&
                            live_sc_budget > m->boot_copy.dmem_budget_bytes) {
                            live_sc_budget = m->boot_copy.dmem_budget_bytes;
                        }
                        if (m->dmem.console_model == (uint32_t)OPTI_CONSOLE_BASE) {
                            const uint32_t disp_hz =
                                __atomic_load_n(&m->flip_pacer.refresh_hz, __ATOMIC_ACQUIRE);
                            if (disp_hz < 100u || m->gpu.fg_multiplier <= (uint32_t)OPTI_FG_MULT_X2) {
                                /* Base PS5 x2 / 60 Hz never needs 6 scanout buffers (192 MiB):
                                 * cap at 4 buffers (128 MiB, -64 MiB) or 2 buffers (64 MiB, -128 MiB) when tight. */
                                const uint64_t cap =
                                    (sc_free < (UINT64_C(512) << 20))
                                        ? (UINT64_C(96) << 20)
                                        : (UINT64_C(160) << 20);
                                if (live_sc_budget > cap) {
                                    live_sc_budget = cap;
                                }
                            }
                        }
                        opti_flip_pacer_update_mem_budget(&m->flip_pacer, live_sc_budget);
                    }
                    (void)opti_flip_pacer_ensure_buffers(&m->flip_pacer);
                } else if (!want_fg_cfg &&
                           __atomic_load_n(&m->flip_pacer.buffers_registered, __ATOMIC_ACQUIRE)) {
                    if (module_gy12_active(m) && m->gy26_drop_logs < 8u) {
                        ++m->gy26_drop_logs;
                        opti_core_logf(OPTI_LOG_WARN, "module",
                            "GY26 drop scanout: vk=%d gpu_fg=%u cfg_fg=%u rest=%d oom=%u gen=%u",
                            (int)vk_ok, (unsigned)m->gpu.fg_mode, (unsigned)m->cfg.fg_mode,
                            (int)m->rest_paused, (unsigned)m->gpu.fg_oom_disabled,
                            (unsigned)m->cfg.generation);
                    }
                    opti_gpu_pipeline_suspend_scanout(&m->gpu, 0);
                }
            }
        }
    }

    publish_module_telemetry(m, now_ms);
    return 0;
}

static void module_stop_internal(int from_worker_thread);

static void *module_worker_main(void *arg) {
    OptiModuleRuntime *m = (OptiModuleRuntime *)arg;
    while (!__atomic_load_n(&m->stop_flag, __ATOMIC_ACQUIRE)) {
        const uint64_t now_ms = opti_core_now_ms();
        const int      fast_only =
            (m->last_slow_tick_ms != 0u &&
             now_ms >= m->last_slow_tick_ms &&
             (now_ms - m->last_slow_tick_ms) < 50u) ? 1 : 0;
        (void)module_tick_internal(m, fast_only);
        if (__atomic_load_n(&m->stop_flag, __ATOMIC_ACQUIRE)) {
            break;
        }
        {
            const int active_upscaler =
                (!m->rest_paused && m->adapter_installed && module_vk_available(m) &&
                 m->gpu.upscaler_type != (uint32_t)OPTI_UPSCALER_OFF) ? 1 : 0;
            module_sleep_ms(active_upscaler ? 2u : 10u);
        }
    }
    /* Ensure remote detach (OPTI_STATE_DETACHING / OPTI_MOD_STATUS_DETACHING) cleans up fully */
    module_stop_internal(1);
    return NULL;
}

static uint64_t module_compute_vk_budget(uint64_t boot_budget, const OptiDmemSnapshot *dmem) {
    uint64_t vk_budget = boot_budget;
    if (dmem && dmem->free_probe_ok) {
        /* 0u means unlimited in OptiVkContext; clamp exhausted free DMEM (<= 48 MiB) to 1 byte
         * so Vulkan allocations are strictly rejected with -3 instead of bypassing the budget. */
        const uint64_t cap = (dmem->safe_budget_bytes > 0u) ? dmem->safe_budget_bytes : 1u;
        if (vk_budget == 0u || cap < vk_budget) {
            vk_budget = cap;
        }
    }
    return vk_budget;
}

static int module_got_slot_is_bound(uint64_t got_va, uint64_t eboot_base, uint64_t eboot_size) {
    uint64_t cur = 0u;
    if (got_va == 0u || (got_va & 7u) != 0u) {
        return 0;
    }
#ifndef __PROSPERO__
    if (eboot_base == 0u || eboot_size < 8u ||
        got_va < eboot_base || (got_va - eboot_base) > (eboot_size - 8u)) {
        return 0;
    }
#endif
    if (opti_mem_read_safe(got_va, &cur, sizeof(cur)) != 0 || cur == 0u) {
        return 0;
    }
    /* Unresolved lazy .plt stubs point back inside [eboot_base, eboot_base + eboot_size). */
    if (eboot_base != 0u && eboot_size >= 8u &&
        cur >= eboot_base && (cur - eboot_base) < eboot_size) {
        return 0;
    }
    return 1;
}

static int module_detect_host_uses_agc(const OptiModuleBootstrap *boot) {
    if (!boot) {
        return 0;
    }
    if (boot->flip_is_agc_dcb != 0u) {
        return 1;
    }
    return (module_got_slot_is_bound(boot->agc_dcb_flip_got_va,         boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_acb_flip_got_va,         boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_submit_flip_got_va,      boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_submit_dcb_got_va,       boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_submit_multi_dcb_got_va, boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_submit_acb_got_va,       boot->eboot_base, boot->eboot_size) ||
            module_got_slot_is_bound(boot->agc_submit_multi_acb_got_va, boot->eboot_base, boot->eboot_size))
               ? 1
               : 0;
}

static int module_start_internal(OptiModuleBootstrap *boot, int spawn_thread) {
    OptiModuleRuntime *m = &g_mod;
    char               log_path[256];

    if (!opti_bootstrap_is_valid(boot)) {
        if (boot) {
            __atomic_store_n(&boot->module_error, -1, __ATOMIC_RELEASE);
            __atomic_store_n(&boot->module_status, (uint32_t)OPTI_MOD_STATUS_ERROR, __ATOMIC_RELEASE);
        }
        return -1;
    }

    if (__atomic_load_n(&m->running, __ATOMIC_ACQUIRE)) {
        return 0; /* Already active */
    }

    memset(m, 0, sizeof(*m));
    m->boot      = boot;
    m->boot_copy = *boot;
    __atomic_store_n(&boot->module_error, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&boot->module_status, (uint32_t)OPTI_MOD_STATUS_INIT, __ATOMIC_RELEASE);

    /* 1. Attach to shared OptiSharedState (direct VA if non-zero, else MAP_SHARED file) */
    if (m->boot_copy.shared_state_va != 0u) {
        m->shm          = (OptiSharedState *)(uintptr_t)m->boot_copy.shared_state_va;
        m->owns_shm_map = 0;
        if (!opti_ipc_is_valid(m->shm)) {
            m->shm = NULL;
        }
    } else if (m->boot_copy.shared_state_path[0] != '\0') {
        m->shm          = opti_core_ipc_open_shared(m->boot_copy.shared_state_path, 0);
        m->owns_shm_map = (m->shm != NULL) ? 1 : 0;
    }

    if (!m->shm) {
        __atomic_store_n(&boot->module_error, -2, __ATOMIC_RELEASE);
        __atomic_store_n(&boot->module_status, (uint32_t)OPTI_MOD_STATUS_ERROR, __ATOMIC_RELEASE);
        return -2;
    }

    opti_config_init_defaults(&m->cfg);
    (void)opti_ipc_read_config(m->shm, &m->cfg);
    opti_apply_local_compat(m->boot_copy.flags, &m->cfg);
    module_gy_apply_config(m, &m->cfg);
    m->compat_start_ms = opti_core_now_ms();

    if (m->boot_copy.data_dir[0] != '\0' &&
        snprintf(log_path, sizeof(log_path), "%.192s/logs/prism5_mod.log",
                 m->boot_copy.data_dir) < (int)sizeof(log_path)) {
        opti_core_log_init(m->shm, log_path, m->cfg.log_level);
    } else {
        opti_core_log_init(m->shm, NULL, m->cfg.log_level);
    }

    /* 2a. Install pre-resolved in-game Direct Memory ops & probe live free DMEM FIRST so we
     *     size the compile heap adaptively (64 MiB / 40 MiB compact / 0 system fallback)! */
    if (m->boot_copy.fn_avail_direct != 0u) {
        OptiDmemOps dops;
        memset(&dops, 0, sizeof(dops));
        dops.get_total_dmem = mod_dmem_get_total;
        dops.available_dmem = mod_dmem_avail;
        if (m->boot_copy.fn_alloc_direct != 0u) {
            dops.alloc_dmem = mod_dmem_alloc;
        }
        if (m->boot_copy.fn_release_direct != 0u) {
            dops.release_dmem = mod_dmem_release;
        }
        dops.ctx = m;
        opti_dmem_set_ops(&dops);
        m->custom_dmem_ops_installed = 1;
    }

    {
        const int pssr_live     = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_PRO &&
                                   m->cfg.upscaler == (uint32_t)OPTI_UPSCALER_PSSR) ? 1 : 0;
        const int host_uses_agc = module_detect_host_uses_agc(&m->boot_copy);
        uint64_t  vk_budget;

        opti_dmem_probe(&m->cfg, pssr_live, &m->dmem);
        /* One bounded retry window before Vulkan. A failed probe or a single
         * spike in free space cannot release the original standby guard. */
        if (spawn_thread && (m->boot_copy.flags & OPTI_BOOT_FLAG_RECHECK_DMEM) &&
            m->dmem.free_probe_ok && m->dmem.total_free_bytes <= (UINT64_C(96) << 20)) {
            unsigned consecutive = 0;
            for (unsigned i = 0; i < 3u; ++i) {
                OptiDmemSnapshot fresh;
                module_sleep_ms(20u);
                opti_dmem_probe(&m->cfg, pssr_live, &fresh);
                if (!opti_dmem_recovered(fresh.free_probe_ok, fresh.largest_free_bytes,
                                         fresh.safe_budget_bytes)) {
                    consecutive = 0;
                } else if (++consecutive == 2u) {
                    opti_core_logf(OPTI_LOG_INFO, "module", "DMEM recovered before init: %u -> %u MiB",
                        (unsigned)(m->dmem.total_free_bytes >> 20), (unsigned)(fresh.total_free_bytes >> 20));
                    m->dmem = fresh;
                    break;
                }
            }
        }
        vk_budget = module_compute_vk_budget(m->boot_copy.dmem_budget_bytes, &m->dmem);

        /* Register built-in backends (and adapters in live PS5 module; host tests may pre-register mocks) */
        opti_backend_register_builtins();
        opti_fg_backend_register_builtins();
        if (spawn_thread) {
            opti_adapter_register_builtins();
        }

        /* 3. Bring up real libps5vk Vulkan 1.1 context BEFORE allocating the DM compile heap
         * so libps5vk gets first access to [0x2_0002_0000 .. 0x3_0000_0000) and zero DMEM is
         * wasted on a compile heap when Vulkan is unavailable (vk=stub).
         * Critical low-DMEM boot guard (<= 96 MiB free, where no upscaler or FG can activate):
         * skip Vulkan init, sync_page, and GOT hooks so tight titles (e.g. Avatar 70 MiB,
         * BG3 41 MiB, Horizon 27 MiB) never OOM-stall or crash! */
        if ((module_gy_scope(m) && !module_gy12_active(m)) ||
            (spawn_thread && m->dmem.free_probe_ok &&
            m->dmem.total_free_bytes <= (UINT64_C(96) << 20))) {
#ifdef __PROSPERO__
            if (sceKernelMunmap &&
                opti_vk_win_rsv_is_valid(m->boot_copy.vk_win_rsv_va, m->boot_copy.vk_win_rsv_bytes)) {
                (void)sceKernelMunmap((void *)(uintptr_t)m->boot_copy.vk_win_rsv_va,
                                      (size_t)m->boot_copy.vk_win_rsv_bytes);
            }
#endif
            m->boot_copy.vk_win_rsv_va    = 0u;
            m->boot_copy.vk_win_rsv_bytes = 0u;
            m->critical_low_dmem = (uint8_t)(spawn_thread && m->dmem.free_probe_ok &&
                m->dmem.total_free_bytes <= (UINT64_C(96) << 20) ? 1u : 0u);
            m->standby_free_mib = (uint32_t)(m->dmem.total_free_bytes >> 20);
            if (module_gy_scope(m) && !module_gy12_active(m)) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                               "Yotei: memory cut not active; Vulkan/pacer/adapters skipped (set Diet AUTO, Upscaler OFF, 120Hz OFF, no .nodiet; relaunch)");
            } else {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                               "critical low DMEM (%u MiB <= 96 MiB) for %s (pid %d); skipping Vulkan init to protect game stability (%s)",
                               (unsigned)(m->dmem.total_free_bytes >> 20),
                               m->boot_copy.title_id,
                               (int)m->boot_copy.target_pid,
                               opti_low_dmem_reason(m->boot_copy.flags, m->cfg.mem_diet_mode));
            }
        } else {
            int vk_rc;
            opti_vk_set_host_agc_initialized(host_uses_agc);
            vk_rc = opti_vk_ctx_init_ex(&m->vk, vk_budget,
                                        m->boot_copy.vk_win_rsv_va,
                                        m->boot_copy.vk_win_rsv_bytes);
            m->boot_copy.vk_win_rsv_va    = 0u;
            m->boot_copy.vk_win_rsv_bytes = 0u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                           "in-process module init for %s (pid %d, vk=%s rc=%d vkres=%d pool=%uM perr=0x%x agcrc=0x%x dmem_rc=0x%x, free_known=%u, budget=%llu MiB)",
                           m->boot_copy.title_id,
                           (int)m->boot_copy.target_pid,
                           opti_vk_ctx_is_ready(&m->vk) ? "ready" : "stub",
                           vk_rc,
                           (int)opti_vk_ctx_last_vk_result(&m->vk),
                           (unsigned)(opti_vk_ctx_win_pool_bytes(&m->vk) >> 20),
                           (unsigned)(uint32_t)opti_vk_ctx_win_pool_err(&m->vk),
                           (unsigned)(uint32_t)opti_vk_last_agc_init_rc(),
                           (unsigned)(uint32_t)m->dmem.avail_probe_rc,
                           (unsigned)m->dmem.free_probe_ok,
                           (unsigned long long)(vk_budget >> 20));
        }

        /* 3b. Re-probe live free DMEM AFTER Vulkan init so the adaptive DM compile heap and
         *     Vulkan budget never rely on stale pre-Vk headroom! */
        if (spawn_thread && !m->critical_low_dmem && module_vk_available(m)) {
            int heap_rc;
            opti_dmem_probe(&m->cfg, pssr_live, &m->dmem);
            opti_module_heap_set_prefer_high_band(
                (m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_MEM_DIET) != 0u ? 1 : 0);
            heap_rc = opti_module_heap_init_ps5_adaptive(
                m->boot_copy.fn_alloc_direct,
                m->boot_copy.fn_map_direct,
                m->boot_copy.fn_release_direct,
                m->boot_copy.dmem_total_bytes,
                m->dmem.total_free_bytes,
                (int)m->dmem.free_probe_ok);
            if (heap_rc == 0) {
                const uint32_t hmib = opti_module_heap_current_mib();
                m->compile_heap_init = 1;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                               "DM compile heap ready (%u MiB adaptive; post-vk free=%u MiB)",
                               hmib, (unsigned)(m->dmem.total_free_bytes >> 20));
                /* Re-probe free DMEM after compile heap allocation so vk_budget is exact */
                opti_dmem_probe(&m->cfg, pssr_live, &m->dmem);
            } else if (heap_rc == 1) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                               "DM compile heap skipped (post-vk free=%u MiB < %u MiB), using system heap",
                               (unsigned)(m->dmem.total_free_bytes >> 20),
                               (unsigned)(OPTI_MOD_HEAP_TIER_COMPACT_MIN_FREE >> 20));
            } else {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                               "DM compile heap unavailable (rc=%d), using system heap fallback",
                               heap_rc);
            }
            vk_budget = module_compute_vk_budget(m->boot_copy.dmem_budget_bytes, &m->dmem);
            opti_vk_ctx_set_budget(&m->vk, vk_budget);
        }
        /* Refresh ownership together with free memory after initialization. */
        m->last_dmem_probe_ms = 0u;
    }

    /* 4. Initialize GPU worker-ring pipeline & install best in-process universal adapter */
    if (opti_gpu_pipeline_init_ex(&m->gpu, m->boot_copy.console_model,
                                  opti_vk_ctx_is_ready(&m->vk) ? &m->vk : NULL) != 0) {
        opti_vk_ctx_shutdown(&m->vk);
        if (m->compile_heap_init) {
            if (opti_module_heap_shutdown() != 0) {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                               "DM compile heap has live blocks on init abort; skipping unmap");
            }
            m->compile_heap_init = 0;
        }
        if (m->custom_dmem_ops_installed) {
            opti_dmem_set_ops(NULL);
            m->custom_dmem_ops_installed = 0;
        }
        if (m->owns_shm_map) {
            opti_core_ipc_close_shared(m->shm);
        }
        m->shm = NULL;
        __atomic_store_n(&boot->module_error, -3, __ATOMIC_RELEASE);
        __atomic_store_n(&boot->module_status, (uint32_t)OPTI_MOD_STATUS_ERROR, __ATOMIC_RELEASE);
        return -3;
    }
    if (m->boot_copy.fn_alloc_direct != 0u && m->boot_copy.fn_map_direct != 0u) {
        OptiGpuDmemOps lops;
        memset(&lops, 0, sizeof(lops));
        lops.ctx           = m;
        lops.avail_bytes   = mod_lsfg_avail_bytes;
        lops.alloc_map     = mod_lsfg_alloc_map;
        lops.unmap_release = mod_lsfg_unmap_release;
        opti_gpu_pipeline_set_dmem_ops(&m->gpu, &lops);
    }

    /* Both models use the same FG overlay and pan rules, independent of pacing. */
    m->gpu.gta_vi_fg = (memcmp(m->boot_copy.title_id, "PPSA38500", 10u) == 0 &&
                        (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE ||
                         m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_PRO));
    m->gpu.guard_scale_view = (m->boot_copy.flags &
        (OPTI_BOOT_FLAG_SCALE_VIEW | OPTI_BOOT_FLAG_EMPTY_PRESENT)) != 0u;
    m->gpu.half_mv = (m->boot_copy.flags & OPTI_BOOT_FLAG_HALF_MV) != 0u;
    m->gpu.wukong_base = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                          memcmp(m->boot_copy.title_id, "PPSA23226", 10u) == 0);
    {
        const char *exact_ver = m->boot_copy.param_version[0] != '\0'
                                    ? m->boot_copy.param_version
                                    : m->boot_copy.game_version;
        m->gpu.keep_running_lsfg = (uint8_t)(
            opti_title_is_hfw_base(m->boot_copy.console_model, m->boot_copy.title_id, exact_ver) ||
            module_gy12_active(m));
    }

    /* 4b. Initialize hardware-safe FG HDMI Flip Pacer & universal adapter ONLY when Vulkan
     *     is live (or Flip Pacer alone when force_120hz is explicitly active). Under
     *     critical_low_dmem (<= 96 MiB) or vk=stub, stay in zero-hook safe standby so titles
     *     boot cleanly without unnecessary GOT hooks, Flip Pacer threads, or PM4/VMA scans! */
    {
        const int vk_init_ok    = module_vk_available(m);
        const int want_120hz    = (m->cfg.force_120hz != 0u ||
                                   m->boot_copy.hdmi_120hz_boot_state != 0u) ? 1 : 0;
        const int gy_runtime_ok = (!module_gy_scope(m) || module_gy12_active(m));
        const int want_pacer    = (gy_runtime_ok && !m->critical_low_dmem && (vk_init_ok || want_120hz)) ? 1 : 0;
        const int want_adapters = (gy_runtime_ok && !m->critical_low_dmem && vk_init_ok) ? 1 : 0;

        if (want_pacer) {
            OptiFlipPacerConfig fpc;
            const char         *boot_ver =
                (m->boot_copy.param_version[0] != '\0') ? m->boot_copy.param_version
                                                        : m->boot_copy.game_version;
            memset(&fpc, 0, sizeof(fpc));
            fpc.flip_got_va            = m->boot_copy.flip_got_va;
            fpc.orig_flip_va           = m->boot_copy.orig_flip_va;
#ifdef __PROSPERO__
            /* Dual-flip-GOT support: when primary flip GOT is AgcDcbSetFlip, also hook bound or
             * lazy-PLT sceVideoOutSubmitFlip GOT targeting Sony's real sceVideoOutSubmitFlip. */
            if (fpc.flip_got_va != 0u && m->boot_copy.flip_is_agc_dcb != 0u &&
                m->boot_copy.vo_submit_flip_got_va != 0u &&
                m->boot_copy.vo_submit_flip_got_va != fpc.flip_got_va &&
                (m->boot_copy.vo_submit_flip_got_va & 7u) == 0u &&
                m->boot_copy.eboot_base != 0u &&
                m->boot_copy.eboot_size >= 8u &&
                m->boot_copy.vo_submit_flip_got_va >= m->boot_copy.eboot_base &&
                m->boot_copy.vo_submit_flip_got_va - m->boot_copy.eboot_base <= m->boot_copy.eboot_size - 8u &&
                sceVideoOutSubmitFlip) {
                const uint64_t real_vo_flip = (uint64_t)(uintptr_t)sceVideoOutSubmitFlip;
                const uint64_t cur_vo_slot  =
                    *(const volatile uint64_t *)(uintptr_t)m->boot_copy.vo_submit_flip_got_va;
                if (cur_vo_slot == real_vo_flip) {
                    fpc.alt_vo_flip_got_va  = m->boot_copy.vo_submit_flip_got_va;
                    fpc.orig_alt_vo_flip_va = real_vo_flip;
                } else if (cur_vo_slot >= m->boot_copy.eboot_base &&
                           cur_vo_slot < m->boot_copy.eboot_base + m->boot_copy.eboot_size) {
                    fpc.alt_vo_flip_got_va      = m->boot_copy.vo_submit_flip_got_va;
                    fpc.orig_alt_vo_flip_va     = real_vo_flip;
                    fpc.alt_vo_flip_expected_va = cur_vo_slot;
                }
            }
            /* Strictly read-only sceAgcAcbSetFlip observer (zero ACB reads/writes): detects games
             * presenting solely via async-compute ACB so UI reports truthful standby instead of 0 FPS. */
            if (m->boot_copy.agc_acb_flip_got_va != 0u &&
                m->boot_copy.agc_acb_flip_got_va != fpc.flip_got_va &&
                m->boot_copy.agc_acb_flip_got_va != fpc.alt_vo_flip_got_va &&
                (m->boot_copy.agc_acb_flip_got_va & 7u) == 0u &&
                m->boot_copy.eboot_base != 0u &&
                m->boot_copy.eboot_size >= 8u &&
                m->boot_copy.agc_acb_flip_got_va >= m->boot_copy.eboot_base &&
                m->boot_copy.agc_acb_flip_got_va - m->boot_copy.eboot_base <= m->boot_copy.eboot_size - 8u) {
                const uint64_t cur_acb_slot =
                    *(const volatile uint64_t *)(uintptr_t)m->boot_copy.agc_acb_flip_got_va;
                if (cur_acb_slot >= UINT64_C(0x100000000) &&
                    (cur_acb_slot < m->boot_copy.eboot_base ||
                     cur_acb_slot >= m->boot_copy.eboot_base + m->boot_copy.eboot_size)) {
                    fpc.alt_acb_flip_got_va  = m->boot_copy.agc_acb_flip_got_va;
                    fpc.orig_alt_acb_flip_va = cur_acb_slot;
                }
            }
#endif
            fpc.reg_bufs_got_va        = m->boot_copy.reg_bufs_got_va;
            fpc.orig_reg_bufs_va       = m->boot_copy.orig_reg_bufs_va;
            fpc.reg_bufs_expected_va   = m->boot_copy.reg_bufs_expected_va;
            fpc.early_swap_data_va     = m->boot_copy.early_swap_data_va;
            fpc.set_flip_rate_got_va   = m->boot_copy.set_flip_rate_got_va;
            fpc.orig_set_flip_rate_va  = m->boot_copy.orig_set_flip_rate_va;
            fpc.fn_vo_is_output_supp   = m->boot_copy.fn_vo_is_output_supp;
            fpc.fn_vo_configure_output = m->boot_copy.fn_vo_configure_output;
            fpc.fn_agc_submit_dcb      = m->boot_copy.fn_agc_submit_dcb;
            fpc.fn_agc_suspend_point   = m->boot_copy.fn_agc_suspend_point;
            fpc.gpu_label_va           = opti_gpu_pipeline_sync_label_va(&m->gpu);
            fpc.tsc_hz                 = opti_gpu_pipeline_tsc_hz(&m->gpu);
            fpc.fn_alloc_direct        = m->boot_copy.fn_alloc_direct;
            fpc.fn_map_direct          = m->boot_copy.fn_map_direct;
            fpc.fn_release_direct      = m->boot_copy.fn_release_direct;
            fpc.dmem_total_bytes       = m->dmem.total_bytes > 0u ? m->dmem.total_bytes : m->boot_copy.dmem_total_bytes;
            fpc.mem_budget_bytes       = m->dmem.free_probe_ok ? m->dmem.safe_budget_bytes : m->boot_copy.dmem_budget_bytes;
            fpc.flip_is_agc_dcb        = m->boot_copy.flip_is_agc_dcb;
            fpc.spawn_thread           = (uint8_t)(spawn_thread ? 1u : 0u);
            fpc.hdmi_120hz_boot_state  = m->boot_copy.hdmi_120hz_boot_state;
            fpc.prefer60 = (m->boot_copy.flags & OPTI_BOOT_FLAG_PREFER60) != 0u;
            fpc.wukong_base = m->gpu.wukong_base;
            fpc.empty_present = (m->boot_copy.flags & OPTI_BOOT_FLAG_EMPTY_PRESENT) &&
                m->boot_copy.console_model == OPTI_CONSOLE_BASE &&
                !memcmp(m->boot_copy.title_id, "PPSA18543", 10u);
            fpc.gta_x3_cadence = m->gpu.gta_vi_fg && (m->boot_copy.flags & OPTI_BOOT_FLAG_GTA_X3) &&
                !(m->boot_copy.flags & OPTI_BOOT_FLAG_NATIVE_REFRESH);
            fpc.gta_vi_base = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                               m->gpu.gta_vi_fg);
            fpc.acs_base = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                            (!memcmp(m->boot_copy.title_id, "PPSA20396", 10u) ||
                             !memcmp(m->boot_copy.title_id, "PPSA20397", 10u)));
            fpc.crimson_base = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                                memcmp(m->boot_copy.title_id, "PPSA25286", 10u) == 0);
            fpc.pbz_pro = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_PRO &&
                           memcmp(m->boot_copy.title_id, "PPSA34579", 10u) == 0);
            fpc.pbz_base = (m->boot_copy.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                            memcmp(m->boot_copy.title_id, "PPSA34579", 10u) == 0);
            fpc.gy05_capture = (uint8_t)module_gy_scope(m);
            fpc.gy06_journal = fpc.gy05_capture;
            fpc.gy12_active  = (uint8_t)module_gy12_active(m);
            fpc.hfw_base = (uint8_t)opti_title_is_hfw_base(m->boot_copy.console_model,
                                                          m->boot_copy.title_id, boot_ver);
            if (fpc.hfw_base && m->boot_copy.eboot_base != 0u &&
                m->boot_copy.eboot_size > UINT64_C(0x2E46BA0)) {
                fpc.hfw10_status_got_va = m->boot_copy.eboot_base + UINT64_C(0x2E46B50);
                fpc.hfw10_clock_got_va  = m->boot_copy.eboot_base + UINT64_C(0x2E46B98);
                fpc.hfw10_image_lo      = m->boot_copy.eboot_base;
                fpc.hfw10_image_hi      = m->boot_copy.eboot_base + m->boot_copy.eboot_size;
            }
            fpc.prefer_high_dmem_band  =
                ((m->boot_copy.flags & (uint32_t)OPTI_BOOT_FLAG_MEM_DIET) != 0u) ? 1u : 0u;
            if (fpc.hdmi_120hz_boot_state == 0u && m->cfg.force_120hz) {
                fpc.hdmi_120hz_boot_state = 3u;
            }
            /* Discover sceVideoOutConfigureOutput GOT slot ("w0hLuNarQxY") from loader auto_diag SHM */
            if (m->shm && opti_ipc_read_auto_diag(m->shm, &m->auto_diag_scratch) == 0) {
                const uint32_t ucnt = (m->auto_diag_scratch.unmatched_count <= OPTI_AUTO_DIAG_MAX_UNMATCHED)
                                          ? m->auto_diag_scratch.unmatched_count
                                          : OPTI_AUTO_DIAG_MAX_UNMATCHED;
                uint32_t ui;
                for (ui = 0u; ui < ucnt; ++ui) {
                    const OptiUnmatchedNidEntry *u = &m->auto_diag_scratch.unmatched_gfx_nids[ui];
                    if (u->got_va != 0u && strcmp(u->nid, "w0hLuNarQxY") == 0) {
                        fpc.configure_output_got_va  = u->got_va;
                        fpc.orig_configure_output_va = m->boot_copy.fn_vo_configure_output;
#ifdef __PROSPERO__
                        if ((u->got_va & 7u) == 0u &&
                            m->boot_copy.eboot_base != 0u &&
                            m->boot_copy.eboot_size >= 8u &&
                            u->got_va >= m->boot_copy.eboot_base &&
                            u->got_va - m->boot_copy.eboot_base <= m->boot_copy.eboot_size - 8u) {
                            const uint64_t cur_slot = *(const volatile uint64_t *)(uintptr_t)u->got_va;
                            if (cur_slot >= m->boot_copy.eboot_base &&
                                cur_slot < m->boot_copy.eboot_base + m->boot_copy.eboot_size) {
                                fpc.configure_output_expected_va = cur_slot;
                            }
                        }
#endif
                        break;
                    }
                }
            }
            {
                OptiFlipPacerOps fpo;
                memset(&fpo, 0, sizeof(fpo));
                fpo.on_flip_dcb_probe = want_adapters ? opti_adapter_probe_on_flip_dcb : NULL;
                if (opti_flip_pacer_init(&m->flip_pacer, &fpc, &fpo) == 0) {
                    m->flip_pacer_init = 1;
                    opti_gpu_pipeline_attach_flip_pacer(&m->gpu, &m->flip_pacer);
                    if (want_adapters) {
                        opti_adapter_probe_set_fg_append(opti_flip_pacer_on_submit_dcb_rt,
                                                         &m->flip_pacer,
                                                         &m->flip_pacer.rt_append_active);
                    }
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                                   "flip pacer init (got=0x%llx, agc=%u, hooked=%u, alt_vo=%u, reg=%u, early_swap=%u, sfr_guard=%u, cfg_hook=%u, hz120=%u)",
                                   (unsigned long long)fpc.flip_got_va,
                                   (unsigned)fpc.flip_is_agc_dcb,
                                   (unsigned)m->flip_pacer.hook_installed,
                                   (unsigned)m->flip_pacer.alt_vo_hook_installed,
                                   (unsigned)m->flip_pacer.reg_hook_installed,
                                   (unsigned)__atomic_load_n(&m->flip_pacer.swap_captured, __ATOMIC_ACQUIRE),
                                   (unsigned)m->flip_pacer.set_rate_hook_installed,
                                   (unsigned)m->flip_pacer.cfg_hook_installed,
                                   (unsigned)m->flip_pacer.hdmi_120hz_state);
                }
            }
        }

        if (want_adapters) {
            if (module_gy12_active(m)) {
                m->boot_copy.active_profile.preferred_adapter = OPTI_ADAPTER_PROBE;
                m->boot_copy.active_profile.fallback_adapter  = OPTI_ADAPTER_PROBE;
            }
            memset(&m->adapter_ctx, 0, sizeof(m->adapter_ctx));
            m->adapter_ctx.title_id        = m->boot_copy.title_id;
            m->adapter_ctx.game_version    = m->boot_copy.param_version[0] != '\0'
                                                 ? m->boot_copy.param_version
                                                 : m->boot_copy.game_version;
            m->adapter_ctx.eboot_base      = m->boot_copy.eboot_base;
            m->adapter_ctx.eboot_size      = m->boot_copy.eboot_size;
            m->adapter_ctx.console_model   = m->boot_copy.console_model;
            m->adapter_ctx.fw_version      = m->boot_copy.fw_version;
            m->adapter_ctx.config          = &m->cfg;
            m->adapter_ctx.active_profile  = &m->boot_copy.active_profile;
            m->adapter_ctx.on_frame_before       = opti_gpu_on_frame_before;
            m->adapter_ctx.on_frame_after        = opti_gpu_on_frame_after;
            m->adapter_ctx.user_data             = &m->gpu;
            m->adapter_ctx.agc_submit_dcb_got_va       = m->boot_copy.agc_submit_dcb_got_va;
            m->adapter_ctx.agc_submit_multi_dcb_got_va = m->boot_copy.agc_submit_multi_dcb_got_va;
            m->adapter_ctx.agc_submit_acb_got_va       = m->boot_copy.agc_submit_acb_got_va;
            m->adapter_ctx.agc_submit_multi_acb_got_va = m->boot_copy.agc_submit_multi_acb_got_va;
            m->adapter_ctx.gnm_submit_cb_got_va        = m->boot_copy.gnm_submit_cb_got_va;
            m->adapter_ctx.pssr_size_got_va      = m->boot_copy.pssr_size_got_va;
            m->adapter_ctx.pssr_write_got_va     = m->boot_copy.pssr_write_got_va;
            m->adapter_ctx.shared_state          = m->shm;
            m->adapter_ctx.boot_flags            = m->boot_copy.flags;

            m->last_adapter_retry_ms = opti_core_now_ms();
            if (opti_adapter_install_active(&m->adapter_ctx) == 0) {
                const OptiAdapter *ad = opti_adapter_get_active();
                m->adapter_installed  = 1;
                opti_gpu_pipeline_set_adapter_kind(&m->gpu, ad ? (uint32_t)ad->kind : (uint32_t)OPTI_ADAPTER_NONE);
                if (m->cfg.drs_override_enabled) {
                    (void)opti_adapter_apply_drs(&m->adapter_ctx,
                                                 m->cfg.drs_min_pct,
                                                 m->cfg.drs_max_pct,
                                                 m->cfg.render_scale_pct);
                }
            } else {
                opti_gpu_pipeline_set_adapter_kind(&m->gpu, (uint32_t)OPTI_ADAPTER_NONE);
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                               "initial adapter attach deferred for %s; retrying every 500 ms",
                               m->boot_copy.title_id);
            }
            module_log_profile_diag_if_changed(m);
        } else {
            opti_gpu_pipeline_set_adapter_kind(&m->gpu, (uint32_t)OPTI_ADAPTER_NONE);
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "module",
                           "%s safe standby: skipped %sadapter hooks",
                           m->critical_low_dmem ? "critical low-DMEM" : "vk=stub",
                           want_pacer ? "" : "flip pacer & ");
        }
    }

    __atomic_store_n(&m->stop_flag, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&m->running, 1, __ATOMIC_RELEASE);

    /* Initial synchronous tick so telemetry & backends are immediately live */
    (void)module_tick_internal(m, 0);

    if (spawn_thread) {
        int            spawned = 0;
        pthread_attr_t attr;
        const int allow_dm_stack =
            (module_vk_available(m) &&
             !m->critical_low_dmem &&
             (!m->dmem.free_probe_ok || m->dmem.total_free_bytes >= (UINT64_C(96) << 20))) ? 1 : 0;
        if (allow_dm_stack &&
            opti_worker_stack_alloc(&m->worker_stack,
                                    OPTI_MOD_HEAP_WORKER_STACK_BYTES,
                                    m->boot_copy.fn_alloc_direct,
                                    m->boot_copy.fn_map_direct,
                                    m->boot_copy.fn_release_direct,
                                    m->boot_copy.dmem_total_bytes,
                                    NULL) == 0) {
            if (pthread_attr_init(&attr) == 0) {
                if (pthread_attr_setstack(&attr, m->worker_stack.va, m->worker_stack.bytes) == 0 &&
                    pthread_create(&m->worker_thread, &attr, module_worker_main, m) == 0) {
                    spawned = 1;
                }
                (void)pthread_attr_destroy(&attr);
            }
            if (!spawned) {
                (void)opti_worker_stack_release(&m->worker_stack, 0);
            }
        }
        if (!spawned && pthread_create(&m->worker_thread, NULL, module_worker_main, m) == 0) {
            spawned = 1;
        }
        if (spawned) {
            m->worker_spawned = 1;
        } else {
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "module",
                           "failed to spawn GPU worker thread");
        }
    }

    __atomic_store_n(&boot->module_error, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&boot->module_status, (uint32_t)OPTI_MOD_STATUS_READY, __ATOMIC_RELEASE);
    return 0;
}

static void module_stop_internal(int from_worker_thread) {
    OptiModuleRuntime *m        = &g_mod;
    int                expected = 0;

    if (!__atomic_load_n(&m->running, __ATOMIC_ACQUIRE)) {
        return;
    }

    __atomic_store_n(&m->stop_flag, 1, __ATOMIC_RELEASE);
    if (!from_worker_thread && m->worker_spawned) {
        (void)pthread_join(m->worker_thread, NULL);
        m->worker_spawned = 0;
        /* Strictly release dedicated 2 MiB worker stack ONLY after pthread_join completes! */
        (void)opti_worker_stack_release(&m->worker_stack, 0);
    }

    /* Run teardown strictly once even if worker thread and module_stop() race */
    if (!__atomic_compare_exchange_n(&m->teardown_done, &expected, 1, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return;
    }

    /*
     * Strict hardware-safe teardown order:
     *  1. Pause Flip Pacer FIRST (immediate passthrough + flip-rate restore)
     *  2. Pause & drain CPU inflight == 0 AND GPU tail fence on GPU pipeline
     *     (guarantees zero in-flight shaders still writing into scanout/upscaler VRAM)
     *  3. Uninstall active adapter hooks BEFORE freeing &m->gpu
     *  4. Detach & shutdown Flip Pacer (restores flip/RegBufs2 GOTs, drains VideoOut,
     *     unregisters Tier A buffers, and releases Direct Memory)
     *  5. Shutdown GPU pipeline resources
     *  6. Shutdown libps5vk Vulkan device/context
     */
    if (m->flip_pacer_init) {
        opti_flip_pacer_pause(&m->flip_pacer);
    }
    opti_gpu_pipeline_pause(&m->gpu);
    opti_adapter_probe_set_oom_bypass(0);
    if (m->probe_capture_temp_installed) {
        const OptiAdapter *cur_ad   = opti_adapter_get_active();
        const OptiAdapter *probe_ad = opti_adapter_probe_get();
        if ((!cur_ad || cur_ad->kind != OPTI_ADAPTER_PROBE) &&
            probe_ad && probe_ad->uninstall) {
            probe_ad->uninstall(&m->adapter_ctx);
        }
        m->probe_capture_temp_installed = 0u;
        m->probe_capture_pending        = 0u;
    }
    if (m->adapter_installed) {
        opti_adapter_uninstall_active(&m->adapter_ctx);
        m->adapter_installed = 0;
        opti_gpu_pipeline_set_adapter_kind(&m->gpu, (uint32_t)OPTI_ADAPTER_NONE);
    }
    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    /* Shut down GPU pipeline BEFORE detaching flip_pacer so final GPU drain still waits
     * for any in-flight swapchain FG GPU label. Only destroy Vulkan/heap if drain succeeded! */
    {
        const int gpu_drained = opti_gpu_pipeline_shutdown_checked(&m->gpu);
        opti_gpu_pipeline_attach_flip_pacer(&m->gpu, NULL);
        if (m->flip_pacer_init) {
            opti_flip_pacer_shutdown_after_drain(&m->flip_pacer, gpu_drained);
            m->flip_pacer_init = 0;
        }
        if (gpu_drained) {
            opti_vk_ctx_shutdown(&m->vk);
            if (m->compile_heap_init) {
                if (opti_module_heap_shutdown() != 0) {
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                                   "DM compile heap still has live blocks at teardown; skipping unmap");
                }
                m->compile_heap_init = 0;
            }
        } else {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "module",
                           "GPU drain timed out at teardown; skipping Vulkan/heap destroy to prevent GPU UAF");
            m->compile_heap_init = 0;
        }
    }
    if (m->custom_dmem_ops_installed) {
        opti_dmem_set_ops(NULL);
        m->custom_dmem_ops_installed = 0;
    }

    if (m->shm) {
        OptiRuntimeTelemetry tel;
        memset(&tel, 0, sizeof(tel));
        if (opti_ipc_read_telemetry(m->shm, &tel) == 0) {
            tel.module_injected       = 0u;
            tel.ps5vk_linked          = 0u;
            tel.fsr3_ready            = 0u;
            tel.fsr31_sharp_ready     = 0u;
            tel.fsr4_full_ready       = 0u;
            tel.fg_ready              = 0u;
            tel.trampoline_active     = 0u;
            tel.flip_pacer_active     = 0u;
            tel.fg_buffers_registered = 0u;
            tel.hdmi_120hz_state      = 0u;
            tel.set_flip_rate_hooked  = 0u;
            tel.fg_scanout_width      = 0u;
            tel.fg_scanout_height     = 0u;
            tel.display_refresh_hz    = 60u;
            tel.flip_rate_clamps      = 0u;
            tel.fg_capture_source     = (uint8_t)OPTI_FG_CAPTURE_NONE;
            tel.fg_format_matched     = 0u;
            tel.custom_ml_loaded      = 0u;
            tel.custom_ml_fp16_active = 0u;
            tel.custom_ml_steps       = 0u;
            tel.custom_ml_vram_mib    = 0u;
            memset(tel.custom_ml_detail, 0, sizeof(tel.custom_ml_detail));
            memset(tel.fg_pacer_detail, 0, sizeof(tel.fg_pacer_detail));
            strncpy(tel.fg_pacer_detail, "stopped", sizeof(tel.fg_pacer_detail) - 1u);
            (void)opti_ipc_try_write_telemetry(m->shm, &tel, 256u);
        }
        if (m->owns_shm_map) {
            opti_core_ipc_close_shared(m->shm);
        }
        m->shm = NULL;
    }

    if (m->boot) {
        __atomic_store_n(&m->boot->module_status,
                         (uint32_t)OPTI_MOD_STATUS_DETACHING,
                         __ATOMIC_RELEASE);
        m->boot = NULL;
    }

    __atomic_store_n(&m->running, 0, __ATOMIC_RELEASE);
}

int opti_module_host_start(OptiModuleBootstrap *boot) {
    return module_start_internal(boot, 0);
}

int opti_module_host_tick(void) {
    return module_tick_internal(&g_mod, 0);
}

void opti_module_host_stop(void) {
    module_stop_internal(0);
}

int opti_module_is_running(void) {
    return __atomic_load_n(&g_mod.running, __ATOMIC_ACQUIRE);
}

void opti_module_host_advance_swap_warmup_ms(uint64_t delta_ms) {
#ifndef __PROSPERO__
    if (g_mod.swap_captured_ms > delta_ms) {
        g_mod.swap_captured_ms -= delta_ms;
    } else if (g_mod.swap_captured_ms > 0u) {
        g_mod.swap_captured_ms = 1u;
    }
#else
    (void)delta_ms;
#endif
}

int opti_module_eval_compile_heap_trim(uint32_t console_model,
                                       uint64_t total_free_bytes,
                                       int      free_probe_ok,
                                       uint32_t upscaler_type,
                                       int      live_ready,
                                       int      flip_pacer_init,
                                       uint32_t fg_mode,
                                       int      fg_oom_disabled,
                                       int      swap_fg_ready,
                                       int     *immediate_out,
                                       int     *idle_standby_out) {
    const int low_dmem =
        (total_free_bytes <= (UINT64_C(384) << 20)) ? 1 : 0;
    const int settled =
        ((upscaler_type != (uint32_t)OPTI_UPSCALER_OFF && live_ready != 0) ||
         (flip_pacer_init != 0 && swap_fg_ready != 0))
            ? 1
            : 0;
    const int fg_build_pending =
        (flip_pacer_init != 0 &&
         fg_mode != (uint32_t)OPTI_FG_OFF &&
         fg_oom_disabled == 0 &&
         swap_fg_ready == 0)
            ? 1
            : 0;
    const int idle_standby =
        (console_model == (uint32_t)OPTI_CONSOLE_BASE &&
         upscaler_type == (uint32_t)OPTI_UPSCALER_OFF &&
         !fg_build_pending)
            ? 1
            : 0;

    if (immediate_out) {
        *immediate_out = 0;
    }
    if (idle_standby_out) {
        *idle_standby_out = 0;
    }
    if (!free_probe_ok ||
        (console_model != (uint32_t)OPTI_CONSOLE_BASE && !low_dmem)) {
        return 0;
    }
    if (!settled && !low_dmem && !idle_standby) {
        return 0;
    }
    if (immediate_out) {
        *immediate_out = low_dmem;
    }
    if (idle_standby_out) {
        *idle_standby_out = (idle_standby && !settled) ? 1 : 0;
    }
    return 1;
}

#if defined(OPTI_IN_MODULE)
#define OPTI_MOD_ARGC_BOOT_PATH 0x50524D35L /* "PRM5": argp is NUL-terminated boot file path */
static OptiModuleBootstrap g_fallback_boot;

__attribute__((visibility("default")))
int module_start(long argc, const void *argp) {
    OptiModuleBootstrap *boot = NULL;
    const char          *path = NULL;

    if (argc == OPTI_MOD_ARGC_BOOT_PATH && argp != NULL) {
        path = (const char *)argp;
    } else if (argp != NULL) {
        boot = (OptiModuleBootstrap *)(uintptr_t)argp;
    } else {
        path = OPTI_DEFAULT_DATA_DIR "/prism5_boot.bin";
    }

    if (!boot && path) {
        FILE *f = fopen(path, "rb");
        if (f) {
            const size_t n = fread(&g_fallback_boot, 1u, sizeof(g_fallback_boot), f);
            fclose(f);
            if (n == sizeof(g_fallback_boot) && opti_bootstrap_is_valid(&g_fallback_boot)) {
                boot = &g_fallback_boot;
            }
        }
    }
    return module_start_internal(boot, 1);
}

__attribute__((visibility("default")))
int module_stop(long argc, const void *argp) {
    (void)argc;
    (void)argp;
    module_stop_internal(0);
    return 0;
}
#endif
