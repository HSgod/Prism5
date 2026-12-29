/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Core stability subsystem API:
 *  - -1 GiB Direct Memory diet & Base PS5 (~12.15 GiB) vs PS5 Pro (~13.33 GiB)
 *    auto-detection + safe VRAM budget guard (OOM fallback to passthrough)
 *  - Rest-mode warning monitor & GPU drain/pause (LPZ-Framegen v1.3.5/1.3.6)
 *  - Clean game-close detection & teardown state machine
 *  - Config persistence (/data/prism5/config.ini + per-title overrides)
 *  - Lock-free IPC state & log ring management
 */

#ifndef OPTI_CORE_INTERNAL_H
#define OPTI_CORE_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Direct Memory Diet (-1 GiB) & Console Model Auto-Detection (mem_diet.c)
 * ========================================================================= */
typedef struct OptiDmemSnapshot {
    uint32_t console_model;       /* OptiConsoleModel */
    uint64_t total_bytes;         /* Total PS5 Direct Memory (~12.15 GiB Base / ~13.33 GiB Pro) */
    uint64_t largest_free_bytes;  /* Largest 2 MiB-aligned contiguous free block */
    uint64_t total_free_bytes;    /* Sum of free Direct Memory blocks */
    uint32_t free_block_count;
    int32_t  avail_probe_rc;      /* 0 on success, negative error code if probe unavailable */
    uint8_t  diet_active;         /* 1 = -1 GiB diet recommended/active */
    uint8_t  pssr_live;           /* 1 = PSSR consumes ~1 GiB on Pro */
    uint8_t  free_probe_ok;       /* 1 = live free Direct Memory probe succeeded */
    uint8_t  ownership_sampled;
    uint64_t vk_at_probe;
    uint64_t scanout_at_probe;    /* pacer-owned DMEM at probe: scanout + GY23 metadata */
    uint64_t diet_cut_bytes;      /* Default 1024 MiB (-1 GiB) */
    uint64_t safe_budget_bytes;   /* Safe budget for Prism5 GPU pipeline */
} OptiDmemSnapshot;

typedef struct OptiBudgetDecision {
    uint32_t effective_upscaler;      /* May fall back to OPTI_UPSCALER_OFF on tight VRAM */
    uint32_t effective_fg_mode;       /* May auto-disable to OPTI_FG_OFF first */
    uint32_t effective_fg_multiplier; /* May downgrade x3 -> x2 if tight */
    uint8_t  oom_fallback_triggered;
    uint8_t  fg_oom_disabled;
    uint8_t  fg_downgraded_x2;
    uint8_t  _pad;
    uint64_t upscaler_vram_bytes;
    uint64_t fg_vram_bytes;
    uint64_t remaining_headroom_bytes;
    char     degradation_reason[96];  /* Human-readable explanation for #431 auto_diag */
} OptiBudgetDecision;

/* Injectable hardware probe hooks (for deterministic host unit testing) */
typedef struct OptiDmemOps {
    int64_t (*get_total_dmem)(void *ctx);
    int32_t (*available_dmem)(void *ctx, int64_t start, int64_t end,
                              size_t align, int64_t *out_addr, size_t *out_size);
    int32_t (*alloc_dmem)(void *ctx, int64_t start, int64_t end,
                          size_t len, size_t align, int type, int64_t *out_phys);
    int32_t (*release_dmem)(void *ctx, int64_t phys, size_t len);
    void    *ctx;
} OptiDmemOps;

void     opti_dmem_set_ops(const OptiDmemOps *ops);
uint32_t opti_dmem_detect_model(uint64_t total_dmem_bytes);
int      opti_dmem_should_enable_diet(uint32_t console_model,
                                      uint32_t mem_diet_mode,
                                      int      pssr_live);
void     opti_dmem_probe(const OptiConfig *cfg,
                         int               pssr_live,
                         OptiDmemSnapshot *out);
int      opti_dmem_probe_allocatable(uint64_t bytes);
void     opti_dmem_evaluate_budget(const OptiDmemSnapshot *snap,
                                   const OptiConfig       *cfg,
                                   uint64_t                upscaler_need_bytes,
                                   uint64_t                fg_x2_need_bytes,
                                   uint64_t                fg_x3_need_bytes,
                                   OptiBudgetDecision     *out);
void opti_dmem_preserve_pbz_fg(const OptiDmemSnapshot *snap, OptiConfig *cfg,
                               uint64_t fg_x2, uint64_t fg_x3, OptiBudgetDecision *bd);
/* Keep an already running LSFG 4 alive when budget re-evaluation sees only the
 * remaining free DMEM. Gated by caller on the exact title profile; starting
 * LSFG still requires the verified pack's actual aligned fixed+work estimate
 * + 80 MiB floor (legacy 68 MiB fallback only when the pack cannot be probed). */
int  opti_dmem_keep_running_lsfg(const OptiDmemSnapshot *live_snap,
                                 const OptiConfig       *cfg,
                                 uint32_t                active_fg_mode,
                                 uint32_t                active_fg_multiplier,
                                 uint64_t                fg_x2_need_bytes,
                                 uint64_t                fg_x3_need_bytes,
                                 OptiBudgetDecision     *bd);

/* =========================================================================
 * 2. Rest-Mode Warning Monitor & Safe GPU Pause/Drain (rest_mode.c)
 * ========================================================================= */
#define OPTI_REST_EVENT_MASK \
    (UINT64_C(0x200000) | UINT64_C(0x80000) | UINT64_C(0x40000) | \
     UINT64_C(0x400)    | UINT64_C(0x200)   | UINT64_C(0x100))

#define OPTI_REST_FALSE_ALARM_MS 3000u
#define OPTI_REST_BAD_INIT_LIMIT 8u
#define OPTI_REST_FLAP_WINDOW_MS 60000u
#define OPTI_REST_FLAP_LIMIT     3u

typedef struct OptiPowerOps {
    int (*open_flag)(void *ctx, intptr_t *ef_out, const char *name);
    int (*poll_flag)(void *ctx, intptr_t ef, uint64_t bits, unsigned mode, uint64_t *res);
    int (*close_flag)(void *ctx, intptr_t ef);
    void *ctx;
} OptiPowerOps;

typedef struct OptiRestMonitor {
    intptr_t          ef[2];          /* SceSystemStateMgrInfo, SceSystemStateMgrStatus */
    uint8_t           open_mask;      /* 3 = both flags opened */
    uint8_t           seen_ok;        /* Lock 1: observed normal state at least once */
    uint8_t           disabled_weird; /* 1 = firmware semantics incompatible; fail-open */
    uint8_t           bad_init_count;
    uint32_t          state;          /* OptiRestModeState */
    uint64_t          ignored_bits;   /* Lock 2: bits cleared after 3s false alarm */
    uint64_t          last_info;
    uint64_t          last_status;
    uint64_t          suspend_warn_ms;/* Timestamp when SUSPENDING began */
    uint32_t          pause_count;
    uint32_t          false_alarm_count;
    uint64_t          suspect_bits;        /* Lock 3: mask bits seen during current SUSPENDING */
    uint64_t          flap_window_start_ms;/* Lock 3: start of 60s rapid-flap window */
    uint8_t           suspect_info_bad;    /* Lock 3: 1 if info != 1000 during current SUSPENDING */
    uint8_t           flap_count;          /* Lock 3: SUSPENDING->RESUMING flaps without SSTOP */
    uint8_t           _pad_rest[6];
    OptiPowerOps      ops;
} OptiRestMonitor;

void     opti_rest_init(OptiRestMonitor *mon, const OptiPowerOps *ops);
void     opti_rest_close(OptiRestMonitor *mon);
uint32_t opti_rest_poll(OptiRestMonitor *mon,
                        int              game_proc_suspended,
                        uint64_t         now_ms,
                        int              auto_pause_enabled);
int      opti_rest_is_paused(const OptiRestMonitor *mon);
int      opti_rest_allow_disk_io(const OptiRestMonitor *mon);

/* =========================================================================
 * 3. Clean Game-Close Detection & Teardown State Machine (lifecycle.c)
 * ========================================================================= */
typedef enum OptiProcRunState {
    OPTI_PROC_GONE      = 0,
    OPTI_PROC_RUNNING   = 1,
    OPTI_PROC_SUSPENDED = 2,
    OPTI_PROC_EXITING   = 3
} OptiProcRunState;

typedef struct OptiLifecycleHooks {
    void (*on_pause_gpu)(void *user);
    void (*on_resume_gpu)(void *user);
    void (*on_drain_and_teardown)(void *user, int target_already_exiting);
    void (*on_state_change)(void *user, uint32_t old_state, uint32_t new_state, const char *reason);
    void *user;
} OptiLifecycleHooks;

typedef struct OptiLifecycle {
    uint32_t           state;           /* OptiLifecycleState */
    int32_t            attached_pid;
    char               attached_title[16];
    uint64_t           attached_since_ms;
    uint64_t           detached_at_ms;
    uint32_t           settle_delay_ms; /* Quiet wait after game close before re-arming */
    uint8_t            gpu_paused;
    uint8_t            hooks_installed;
    uint8_t            _pad[2];
    OptiLifecycleHooks hooks;
} OptiLifecycle;

void     opti_lifecycle_init(OptiLifecycle *lc, const OptiLifecycleHooks *hooks);
int      opti_lifecycle_begin_attach(OptiLifecycle *lc,
                                     int32_t        pid,
                                     const char    *title_id,
                                     uint64_t       now_ms);
void     opti_lifecycle_mark_active(OptiLifecycle *lc);
void     opti_lifecycle_mark_error(OptiLifecycle *lc, const char *reason);
uint32_t opti_lifecycle_tick(OptiLifecycle   *lc,
                             OptiProcRunState proc_state,
                             uint32_t         rest_state,
                             uint64_t         now_ms);
void     opti_lifecycle_force_detach(OptiLifecycle *lc, int target_exiting, uint64_t now_ms);
int      opti_lifecycle_can_rearm(const OptiLifecycle *lc, uint64_t now_ms);

/* =========================================================================
 * 4. Config Persistence (/data/prism5/config.ini + per-title overrides)
 * ========================================================================= */
int opti_config_parse_ini(const char *text, size_t len, OptiConfig *cfg_in_out);
int opti_config_serialize_ini(const OptiConfig *cfg, char *buf, size_t buf_cap);
int opti_config_load_file(const char *path, OptiConfig *cfg_in_out);
int opti_config_save_file(const char *path, const OptiConfig *cfg, int allow_disk_io);
int opti_config_load_title_override(const char *profiles_dir,
                                    const char *title_id,
                                    OptiConfig *cfg_in_out);
int opti_config_load_title_override_if_newer(const char *profiles_dir,
                                             const char *title_id,
                                             const char *global_config_path,
                                             OptiConfig *cfg_in_out);
int  opti_config_save_title_override(const char       *profiles_dir,
                                     const char       *title_id,
                                     const OptiConfig *cfg,
                                     int               allow_disk_io);
void opti_config_apply_profile_defaults(OptiConfig *cfg, const OptiProfile *prof);
int  opti_core_mkdir_p(const char *path);

/* =========================================================================
 * 5. Shared IPC State & Rotating Logger (ipc_state.c)
 * ========================================================================= */
OptiSharedState *opti_core_ipc_create(void);
OptiSharedState *opti_core_ipc_open_shared(const char *path, int create_and_init);
void             opti_core_ipc_close_shared(OptiSharedState *shm);
void             opti_core_ipc_destroy(OptiSharedState *shm);
void             opti_core_log_init(OptiSharedState *shm, const char *log_path, uint8_t level);
void             opti_core_log_set_level(uint8_t level);
void             opti_core_log_set_disk_enabled(int enabled);
void             opti_core_logf(uint8_t level, const char *tag, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
uint64_t         opti_core_now_ms(void);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_CORE_INTERNAL_H */
