/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Lock-free shared memory / seqlock IPC state between the resident loader ELF
 * daemon, embedded Web UI HTTP server, and in-game injected upscaler module.
 *
 * Render-thread hooks NEVER take mutexes, allocate memory, or perform I/O;
 * cross-thread & cross-process state exchanges use atomic sequence locks
 * (odd = write in progress, even = consistent snapshot).
 */

#ifndef OPTI_IPC_H
#define OPTI_IPC_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_IPC_MAGIC         UINT64_C(0x31435049354D5250) /* "PRM5IPC1" */
#define OPTI_IPC_VERSION       2u

#define OPTI_BOOTSTRAP_MAGIC   UINT64_C(0x31544F42354D5250) /* "PRM5BOT1" */
#define OPTI_BOOTSTRAP_VERSION 2u

/* =========================================================================
 * Daemon & In-Game Lifecycle States
 * ========================================================================= */
typedef enum OptiLifecycleState {
    OPTI_STATE_IDLE        = 0, /* Resident daemon running, waiting for a PS5 game */
    OPTI_STATE_ATTACHING   = 1, /* Game detected; verifying patches & injecting module */
    OPTI_STATE_ACTIVE      = 2, /* Hooked and processing frames */
    OPTI_STATE_PAUSED_REST = 3, /* Paused cleanly due to PS5 rest-mode suspension */
    OPTI_STATE_DETACHING   = 4, /* Game closing; draining GPU & tearing down hooks */
    OPTI_STATE_ERROR       = 5  /* Recoverable fault; fell back to safe passthrough */
} OptiLifecycleState;

static inline const char *opti_lifecycle_state_name(uint32_t state) {
    switch (state) {
        case OPTI_STATE_IDLE:        return "idle";
        case OPTI_STATE_ATTACHING:   return "attaching";
        case OPTI_STATE_ACTIVE:      return "active";
        case OPTI_STATE_PAUSED_REST: return "paused_rest";
        case OPTI_STATE_DETACHING:   return "detaching";
        case OPTI_STATE_ERROR:       return "error";
        default:                     return "unknown";
    }
}

/* =========================================================================
 * Frame Generation Capture Source (Workstream A Swapchain Parity Telemetry)
 * ========================================================================= */
typedef enum OptiFgCaptureSource {
    OPTI_FG_CAPTURE_NONE        = 0u, /* FG inactive */
    OPTI_FG_CAPTURE_PRE_TONEMAP = 1u, /* Legacy upscaler pre-tonemap scene buffer */
    OPTI_FG_CAPTURE_SWAPCHAIN   = 2u  /* Post-tonemap + HUD game swapchain capture */
} OptiFgCaptureSource;

static inline const char *opti_fg_capture_source_name(uint32_t src) {
    switch (src) {
        case OPTI_FG_CAPTURE_PRE_TONEMAP: return "pre_tonemap";
        case OPTI_FG_CAPTURE_SWAPCHAIN:   return "swapchain";
        default:                          return "none";
    }
}

/* =========================================================================
 * Lock-Free Command Bitmask (Web UI -> Loader / In-Game Worker)
 * ========================================================================= */
typedef enum OptiIpcCommand {
    OPTI_CMD_NONE            = 0u,
    OPTI_CMD_RELOAD_CONFIG   = (1u << 0),
    OPTI_CMD_TRIGGER_PROBE   = (1u << 1),
    OPTI_CMD_RELOAD_PROFILES = (1u << 2),
    OPTI_CMD_RESET_HISTORY   = (1u << 3),
    OPTI_CMD_SHUTDOWN_DAEMON = (1u << 4)
} OptiIpcCommand;

/* =========================================================================
 * Lock-Free Ring Log Buffer (Web UI /api/logs & /api/report)
 * ========================================================================= */
#define OPTI_LOG_RING_LINES 128u
#define OPTI_LOG_LINE_LEN   192u

typedef struct OptiLogRing {
    volatile uint32_t write_idx;
    uint32_t          _pad;
    char              lines[OPTI_LOG_RING_LINES][OPTI_LOG_LINE_LEN];
} OptiLogRing;

/* =========================================================================
 * Runtime Telemetry Snapshot (Published by Worker -> Read by Web UI /api/status)
 * ========================================================================= */
typedef struct OptiRuntimeTelemetry {
    uint32_t console_model;    /* OptiConsoleModel */
    uint32_t fw_version;       /* Raw PS5 packed firmware version */
    char     fw_version_str[32];

    uint32_t lifecycle_state;  /* OptiLifecycleState */
    uint32_t rest_mode_state;  /* OptiRestModeState */
    int32_t  target_pid;
    uint16_t frame_p95_cs_ms, frame_p99_cs_ms; /* hundredths of ms, former padding */

    char     active_title_id[16];
    char     active_game_name[96];
    char     active_profile_id[32];

    uint32_t active_adapter;   /* OptiAdapterKind */
    char     active_adapter_name[32];
    uint32_t active_upscaler;  /* OptiUpscalerType */
    char     active_upscaler_name[32];
    uint32_t active_fg_mode;   /* OptiFgMode */
    uint32_t active_fg_multiplier;
    char     active_fg_name[32];

    uint32_t render_width;
    uint32_t render_height;
    uint32_t output_width;
    uint32_t output_height;

    uint8_t  hdr_active;
    uint8_t  mem_diet_active;        /* 1 = -1 GiB Direct Memory diet active */
    uint8_t  oom_fallback_triggered; /* 1 = fell back to OFF due to low Direct Memory */
    uint8_t  fg_oom_disabled;        /* 1 = FG auto-disabled to preserve VRAM headroom */
    uint8_t  patches_applied_count;
    uint8_t  patches_skipped_count;
    uint8_t  dmem_free_known;        /* 1 = live free Direct Memory probe succeeded */
    uint8_t  frame_intervals;

    uint64_t dmem_total_bytes;
    uint64_t dmem_free_bytes;
    uint64_t dmem_reserved_bytes;
    uint64_t uptime_sec;

    OptiGpuStats gpu;
    OptiDrsState drs;

    /* Real GPU module & backend readiness (full GPU-linked build telemetry) */
    uint8_t  module_injected;    /* 1 = in-process GPU module running inside game PID */
    uint8_t  ps5vk_linked;       /* 1 = real libps5vk driver linked & initialized */
    uint8_t  fsr3_ready;         /* 1 = AMD FSR 3.1 compute pipelines ready */
    uint8_t  fsr31_sharp_ready;  /* 1 = FSR 3.1.6 Sharp (or BYO ML) compute chain ready */
    uint8_t  fsr4_full_ready;    /* 1 = FSR 3.1.6 Ultra (or BYO FSR 4 INT8) compute chain ready */
    uint8_t  fg_ready;           /* 1 = open-source FG pipelines ready */
    uint8_t  trampoline_active;  /* 1 = relocated x86-64 detour trampoline active */
    uint8_t  flip_pacer_active;  /* 1 = hardware-safe FG HDMI Flip Pacer hooked & active */
    uint64_t real_dispatches;    /* Count of real libps5vk inline PM4 compute dispatches */
    uint64_t pm4_blocks_inserted;/* Total inline PM4 blocks written into live game DCB */
    uint64_t fg_flips_presented; /* Total generated frames presented on HDMI by Flip Pacer */

    int32_t  inject_error;       /* 0 = ok/idle, negative = opti_injector_attach rc */
    uint16_t frame_p50_cs_ms, frame_slow_count;
    char     inject_detail[96];  /* Human-readable inject/attach status or failure reason */

    /* Stage 4 FG HDMI scanout buffer registration, 120 Hz & pacer diagnostics */
    uint8_t  fg_buffers_registered; /* 1 = VideoOut FG scanout buffers registered */
    uint8_t  hdmi_120hz_state;      /* 0 = off, 1 = 120 Hz active, 2 = 60 Hz fallback, 3 = armed */
    uint8_t  set_flip_rate_hooked;  /* 1 = 120 Hz SetFlipRate >=3 crash guard active */
    uint8_t  fg_queue_depth; /* submitted slots pending worker completion */
    uint32_t fg_scanout_width;      /* Registered scanout width (e.g. 3840 or 2560) */
    uint32_t fg_scanout_height;     /* Registered scanout height (e.g. 2160 or 1440) */
    uint16_t display_refresh_hz;    /* Live measured HDMI refresh (60 or 120) */
    uint16_t flip_rate_clamps;      /* Count of SetFlipRate(>=3) calls safely clamped */
    char     fg_pacer_detail[64];   /* Live pacer state or fallback reason */

    /* Stage 5 Custom ML v2 BYO pack status & FG swapchain capture parity */
    uint8_t  custom_ml_loaded;      /* 1 = Custom ML pack (v1 or v2) loaded & ready */
    uint8_t  custom_ml_fp16_active; /* 1 = Vulkan FP16 storage/arith active on device */
    uint8_t  fg_capture_source;     /* OptiFgCaptureSource (swapchain vs pre-tonemap) */
    uint8_t  fg_format_matched;     /* 1 = FG scanout format/tiling/dims match game swapchain */
    uint32_t custom_ml_steps;       /* Active Custom ML graph step count */
    uint32_t custom_ml_vram_mib;    /* Active Custom ML estimated/allocated VRAM in MiB */
    char     custom_ml_detail[48];  /* Human-readable Custom ML status or error */
} OptiRuntimeTelemetry;

/* =========================================================================
 * Structured Zero-INI Auto-Attach Diagnostics (Web UI /api/report & Logs)
 * ========================================================================= */
#define OPTI_AUTO_DIAG_MAX_HOOKS        16u
#define OPTI_AUTO_DIAG_MAX_UNMATCHED    48u
#define OPTI_AUTO_DIAG_MAX_ADAPTERS     6u
#define OPTI_AUTO_DIAG_MAX_MISSING_CAND 12u

typedef enum OptiDynsecHookStatus {
    OPTI_HOOK_MISSING        = 0u,
    OPTI_HOOK_FOUND_BOUND    = 1u,
    OPTI_HOOK_FOUND_LAZY     = 2u,
    OPTI_HOOK_FOUND_EXTERNAL = 3u
} OptiDynsecHookStatus;

static inline const char *opti_dynsec_hook_status_name(uint32_t st) {
    switch (st) {
        case OPTI_HOOK_FOUND_BOUND:    return "found_bound";
        case OPTI_HOOK_FOUND_LAZY:     return "found_lazy";
        case OPTI_HOOK_FOUND_EXTERNAL: return "found_external";
        default:                       return "missing";
    }
}

/* Canonical fixed indices into OptiAutoDiag.dynsec_hooks[16] */
typedef enum OptiDynsecHookIndex {
    OPTI_DYNHOOK_REG_BUFS2            = 0u,  /* sceVideoOutRegisterBuffers2       (rKBUtgRrtbk) */
    OPTI_DYNHOOK_AGC_DCB_FLIP         = 1u,  /* sceAgcDcbSetFlip                  (YUeqkyT7mEQ) */
    OPTI_DYNHOOK_AGC_ACB_FLIP         = 2u,  /* sceAgcAcbSetFlip                  (ebixW91gpPw) */
    OPTI_DYNHOOK_VO_SUBMIT_FLIP       = 3u,  /* sceVideoOutSubmitFlip             (U46NwOiJpys) */
    OPTI_DYNHOOK_VO_SUBMIT_FLIP2      = 4u,  /* sceVideoOutSubmitFlip2            (OyhLgYOdHDE) */
    OPTI_DYNHOOK_AGC_SUBMIT_FLIP      = 5u,  /* sceAgcDriverSubmitFlip            (+JL9Z68DSLc) */
    OPTI_DYNHOOK_GNM_SUBMIT_FLIP      = 6u,  /* sceGnmSubmitAndFlipCommandBuffers (xbxNatawohc) */
    OPTI_DYNHOOK_AGC_SUBMIT_DCB       = 7u,  /* sceAgcDriverSubmitDcb             (UglJIZjGssM) */
    OPTI_DYNHOOK_AGC_SUBMIT_ACB       = 8u,  /* sceAgcDriverSubmitAcb             (gSRnr79F8tQ) */
    OPTI_DYNHOOK_GNM_SUBMIT_CB        = 9u,  /* sceGnmSubmitCommandBuffers        (zwY0YV91TTI) */
    OPTI_DYNHOOK_VO_OPEN              = 10u, /* sceVideoOutOpen                   (Up36PTk687E) */
    OPTI_DYNHOOK_SET_FLIP_RATE        = 11u, /* sceVideoOutSetFlipRate            (CBiu4mCE1DA) */
    OPTI_DYNHOOK_PSSR_SIZE            = 12u, /* libScePsml_mfsr2 size             (ZLL31lzzxr4) */
    OPTI_DYNHOOK_PSSR_WRITE           = 13u, /* libScePsml_mfsr2 write            (lrJwpLjKXRc) */
    OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB = 14u, /* sceAgcDriverSubmitMultiDcbs       (6UzEidRZwkg) */
    OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB = 15u  /* sceAgcDriverSubmitMultiAcbs       (HF3YllT3mXU) */
} OptiDynsecHookIndex;

typedef struct OptiDynsecHookEntry {
    char     name[28];
    char     nid[16];
    uint32_t status;    /* OptiDynsecHookStatus */
    uint64_t got_va;
    uint64_t target_va;
} OptiDynsecHookEntry;

typedef struct OptiUnmatchedNidEntry {
    char     lib[24];
    char     nid[16];
    uint64_t got_va;
} OptiUnmatchedNidEntry;

typedef struct OptiAdapterTraceEntry {
    char     adapter[24];
    char     status[24];
    uint32_t confidence_pct;
    uint32_t _pad;
    char     reason[128];
} OptiAdapterTraceEntry;

typedef struct OptiMissingRoleCandidate {
    char     role[16];
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t swizzle;
    uint64_t base_va;
    uint32_t uses;
    uint16_t dispatch_gx;
    uint16_t dispatch_gy;
} OptiMissingRoleCandidate;

typedef struct OptiAutoDiag {
    /* 1. Identity & Engine Fingerprinting */
    char param_json_name[128];
    char param_json_version[32];
    char param_json_path[192];
    char detected_engine[48];
    char detected_upscaler[32];
    char engine_signals[256];
    char loaded_gfx_prxs[256];

    /* 2. Universal dynsec NID/GOT Hook Table + Unmatched Graphics NIDs */
    uint32_t              hook_count;
    uint32_t              unmatched_count;
    OptiDynsecHookEntry   dynsec_hooks[OPTI_AUTO_DIAG_MAX_HOOKS];
    OptiUnmatchedNidEntry unmatched_gfx_nids[OPTI_AUTO_DIAG_MAX_UNMATCHED];

    /* 3. Adapter Cascade Trace + DCB Probe Summary */
    uint32_t                 adapter_trace_count;
    uint32_t                 missing_cand_count;
    OptiAdapterTraceEntry    adapter_trace[OPTI_AUTO_DIAG_MAX_ADAPTERS];
    uint64_t                 dcb_submits_seen;
    uint64_t                 dcb_dispatches_seen;
    uint32_t                 dcb_clusters_found;
    uint32_t                 _pad_dcb;
    char                     matched_roles_summary[192];
    char                     missing_roles_summary[96];
    OptiMissingRoleCandidate top_missing_candidates[OPTI_AUTO_DIAG_MAX_MISSING_CAND];

    /* 4. Adaptive Base/Pro PS5 DMEM Budget Breakdown */
    uint32_t dmem_total_mib;
    uint32_t dmem_free_mib;
    uint32_t dmem_largest_block_mib;
    uint32_t compile_heap_mib;
    uint32_t upscaler_mib;
    uint32_t fg_mib;
    uint8_t  diet_applied;
    uint8_t  scanout_bufs;
    uint8_t  of_fg_active; /* 1 = Standalone Optical-Flow Swapchain FG active (zero-MV) */
    uint8_t  _pad_dmem;
    char     degradation_reason[96];
} OptiAutoDiag;

/* =========================================================================
 * Shared IPC State Block (Shared between Daemon, Web UI, and In-Game Module)
 * ========================================================================= */
typedef struct OptiSharedState {
    uint64_t magic;
    uint32_t version;
    uint32_t struct_size;

    /* Seqlock-protected active configuration */
    volatile uint32_t    config_seq;
    uint32_t             _pad_cfg;
    OptiConfig           config;

    /* Seqlock-protected runtime telemetry */
    volatile uint32_t    telemetry_seq;
    uint32_t             _pad_tel;
    OptiRuntimeTelemetry telemetry;

    /* Seqlock-protected DCB Auto-Probe results */
    volatile uint32_t    probe_seq;
    uint32_t             _pad_prb;
    OptiProbeResult      probe;

    /* Seqlock-protected Zero-INI Auto-Attach Diagnostic report */
    volatile uint32_t    auto_diag_seq;
    uint32_t             _pad_ad;
    OptiAutoDiag         auto_diag;

    /* Atomic command flags & heartbeats (clean game-close / hang detection) */
    volatile uint32_t    pending_cmds;
    volatile uint32_t    reload_handoff_pid;
    volatile uint64_t    game_heartbeat_ms;
    volatile uint64_t    loader_heartbeat_ms;

    /* Live ring buffer for /api/logs & diagnostic bundles */
    OptiLogRing          logs;
} OptiSharedState;

/* =========================================================================
 * Cross-Process Module Bootstrap (External Daemon -> Injected In-Game Module)
 * ========================================================================= */
typedef enum OptiBootstrapFlags {
    OPTI_BOOT_FLAG_NONE                = 0u,
    OPTI_BOOT_FLAG_PS5VK_LINK          = (1u << 0), /* Module built with OPTI_HAVE_PS5VK=1 */
    OPTI_BOOT_FLAG_MEM_DIET            = (1u << 1), /* -1 GiB Direct Memory diet active */
    OPTI_BOOT_FLAG_HOST_INPROC         = (1u << 2), /* In-process host test / simulation mode */
    OPTI_BOOT_FLAG_ENABLE_FG           = (1u << 3), /* Open-source Frame Generation enabled */
    OPTI_BOOT_FLAG_FORCE_120HZ         = (1u << 4), /* Universal HDMI 120 Hz negotiation enabled */
    OPTI_BOOT_FLAG_DIET_BLOCKED_NODIET = (1u << 5), /* Early diet disabled by current .nodiet */
    OPTI_BOOT_FLAG_NATIVE60            = (1u << 6),
    OPTI_BOOT_FLAG_WAIT_SWAP           = (1u << 7),
    OPTI_BOOT_FLAG_PREFER60            = (1u << 8),
    OPTI_BOOT_FLAG_NATIVE_PSSR         = (1u << 9),
    OPTI_BOOT_FLAG_HALF_MV             = (1u << 10),
    OPTI_BOOT_FLAG_FG_FIRST            = (1u << 11),
    OPTI_BOOT_FLAG_RECHECK_DMEM        = (1u << 12),
    OPTI_BOOT_FLAG_NATIVE_REFRESH      = (1u << 13),
    OPTI_BOOT_FLAG_GTA_X3              = (1u << 14),
    OPTI_BOOT_FLAG_EMPTY_PRESENT       = (1u << 15),
    OPTI_BOOT_FLAG_SCALE_VIEW          = (1u << 16),
    OPTI_BOOT_FLAG_FINAL_DISPLAY       = (1u << 17),
    OPTI_BOOT_FLAG_GY12_ACTIVE         = (1u << 20) /* Exact Yotei Base/02.002.000 local budget verified */
} OptiBootstrapFlags;

typedef enum OptiModuleStatus {
    OPTI_MOD_STATUS_PENDING   = 0u,
    OPTI_MOD_STATUS_INIT      = 1u,
    OPTI_MOD_STATUS_READY     = 2u,
    OPTI_MOD_STATUS_DETACHING = 3u,
    OPTI_MOD_STATUS_ERROR     = 4u
} OptiModuleStatus;

#define OPTI_EARLY_SWAP_MAGIC   0x50355357u /* 'P5SW' */
#define OPTI_EARLY_SWAP_MAX_BUF 8u

typedef struct OptiEarlySwapData {
    uint64_t orig_fn;                         /* +0x00: real sceVideoOutRegisterBuffers2 VA */
    uint32_t magic;                           /* +0x08: OPTI_EARLY_SWAP_MAGIC written LAST */
    uint32_t calls_seen;                      /* +0x0C: total RegisterBuffers2 calls intercepted */
    int32_t  handle;                          /* +0x10: VideoOut handle */
    int32_t  set_index;                       /* +0x14: set_index (0 = main swapchain) */
    int32_t  start_index;                     /* +0x18: start_index */
    int32_t  buf_count;                       /* +0x1C: clamped 2..8 */
    int32_t  category;                        /* +0x20: 7th arg (category) */
    uint32_t _pad0;                           /* +0x24 */
    uint64_t buf_va[OPTI_EARLY_SWAP_MAX_BUF]; /* +0x28: buffers[i].data (stride 32 B) */
    uint64_t buf0_metadata;                   /* +0x68: buffers[0].metadata */
    uint64_t buf0_rsv0;                       /* +0x70: buffers[0].reserved0 */
    uint64_t buf0_rsv1;                       /* +0x78: buffers[0].reserved1 */
    uint8_t  attr80[80];                      /* +0x80: exact 80-byte SceVideoOutBufferAttribute2 */
} OptiEarlySwapData;                          /* total = 0xD0 = 208 bytes */

typedef struct OptiModuleBootstrap {
    uint64_t    magic;                  /* OPTI_BOOTSTRAP_MAGIC */
    uint32_t    version;                /* OPTI_BOOTSTRAP_VERSION */
    uint32_t    struct_size;            /* sizeof(OptiModuleBootstrap) */
    uint32_t    flags;                  /* Bitmask of OptiBootstrapFlags */
    uint32_t    console_model;          /* OptiConsoleModel */
    uint32_t    fw_version;             /* Packed PS5 FW version */
    int32_t     daemon_pid;             /* External prism5.elf daemon PID */
    int32_t     target_pid;             /* Target PS5 game PID */
    uint32_t    _pad0;

    /* Shared IPC state rendezvous (mapped VA or shared file path) */
    uint64_t    shared_state_va;        /* Mapped VA of OptiSharedState (0 if file path) */
    uint64_t    shared_state_size;      /* sizeof(OptiSharedState) */
    char        shared_state_path[128]; /* Optional file-backed IPC path */

    /* Target game executable bounds & Direct Memory budget */
    uint64_t    eboot_base;
    uint64_t    eboot_size;
    uint64_t    dmem_total_bytes;
    uint64_t    dmem_budget_bytes;      /* Hard Direct Memory cap for in-process module */

    /* Game identity & resolved profile copied across process boundary */
    char        title_id[16];
    char        game_version[24];
    char        data_dir[128];
    OptiProfile active_profile;

    uint64_t fn_avail_direct;    /* Pre-resolved sceKernelAvailableDirectMemorySize in target PID */
    uint64_t fn_alloc_direct;    /* Pre-resolved sceKernelAllocateDirectMemory in target PID */
    uint64_t fn_map_direct;      /* Pre-resolved sceKernelMapDirectMemory in target PID */
    uint64_t fn_release_direct;  /* Pre-resolved sceKernelReleaseDirectMemory in target PID */

    /* Verified target-game flip, RegisterBuffers2 & SetFlipRate GOT handoffs */
    uint64_t flip_got_va;            /* Runtime VA of target game's flip GOT slot (0 if unknown) */
    uint64_t orig_flip_va;           /* Original resolved flip function VA for safe passthrough/restore */
    uint64_t reg_bufs_got_va;        /* Runtime VA of sceVideoOutRegisterBuffers2 GOT slot (0 if unknown) */
    uint64_t orig_reg_bufs_va;       /* Original resolved sceVideoOutRegisterBuffers2 VA */
    uint64_t reg_bufs_expected_va;   /* Expected current GOT value when swapping to module hook (0 = orig_reg_bufs_va) */
    uint64_t early_swap_data_va;     /* Pre-boot OptiEarlySwapData VA in target cave (0 if none) */
    uint64_t set_flip_rate_got_va;   /* Runtime VA of sceVideoOutSetFlipRate GOT slot (120 Hz guard) */
    uint64_t orig_set_flip_rate_va;  /* Original resolved sceVideoOutSetFlipRate VA */
    uint64_t fn_vo_is_output_supp;   /* Pre-resolved sceVideoOutIsOutputSupported */
    uint64_t fn_vo_configure_output; /* Pre-resolved sceVideoOutConfigureOutput */
    uint8_t  flip_is_agc_dcb;        /* 1 = sceAgcDcbSetFlip(dcb,hdl,idx,mode,arg,r9), 0 = sceVideoOutSubmitFlip */
    uint8_t  hdmi_120hz_boot_state;  /* Boot-time 120 Hz hook status (0=off, 1=120Hz, 2=60Hz, 3=armed) */
    uint8_t  _pad_flip[6];

    /* Atomic handshake written by in-process module back to daemon */
    volatile uint32_t module_status;    /* OptiModuleStatus */
    volatile int32_t  module_error;     /* 0 on success, negative error code on failure */

    /* Universal dynsec-resolved GOT VAs (zero-INI adapters, DCB probe, PSSR & non-AGC FG) */
    uint8_t  has_dynsec_got_map;
    uint8_t  _pad_dyn[7];
    uint64_t dyn_reg_bufs_got_va;      /* sceVideoOutRegisterBuffers2 */
    uint64_t agc_dcb_flip_got_va;      /* sceAgcDcbSetFlip */
    uint64_t agc_acb_flip_got_va;      /* sceAgcAcbSetFlip */
    uint64_t vo_submit_flip_got_va;    /* sceVideoOutSubmitFlip */
    uint64_t vo_submit_flip2_got_va;   /* sceVideoOutSubmitFlip2 */
    uint64_t agc_submit_flip_got_va;   /* sceAgcDriverSubmitFlip */
    uint64_t gnm_submit_flip_got_va;   /* sceGnmSubmitAndFlipCommandBuffers */
    uint64_t agc_submit_dcb_got_va;    /* sceAgcDriverSubmitDcb */
    uint64_t agc_submit_acb_got_va;    /* sceAgcDriverSubmitAcb */
    uint64_t gnm_submit_cb_got_va;     /* sceGnmSubmitCommandBuffers */
    uint64_t vo_open_got_va;           /* sceVideoOutOpen */
    uint64_t dyn_set_flip_rate_got_va; /* sceVideoOutSetFlipRate */
    uint64_t pssr_size_got_va;         /* libScePsml_mfsr2 size query */
    uint64_t pssr_write_got_va;        /* libScePsml_mfsr2 command write */
    uint64_t fn_agc_submit_dcb;           /* Pre-resolved sceAgcDriverSubmitDcb VA */
    uint64_t fn_agc_suspend_point;        /* Pre-resolved sceAgcSuspendPoint VA */
    uint64_t agc_submit_multi_dcb_got_va; /* sceAgcDriverSubmitMultiDcbs (6UzEidRZwkg) */
    uint64_t agc_submit_multi_acb_got_va; /* sceAgcDriverSubmitMultiAcbs (HF3YllT3mXU) */
    uint64_t vk_win_rsv_va;               /* Pre-reserved 32-bit VA window in [0x2_0002_0000..0x3_0000_0000) */
    uint64_t vk_win_rsv_bytes;            /* Pre-reserved span in bytes (0 if none; released on init/shutdown) */
    char     param_version[24];           /* Exact param.json contentVersion used for title gates */
} OptiModuleBootstrap;

static inline void opti_bootstrap_init(OptiModuleBootstrap *boot) {
    if (!boot) {
        return;
    }
    memset(boot, 0, sizeof(*boot));
    boot->magic             = OPTI_BOOTSTRAP_MAGIC;
    boot->version           = OPTI_BOOTSTRAP_VERSION;
    boot->struct_size       = (uint32_t)sizeof(OptiModuleBootstrap);
    boot->shared_state_size = (uint64_t)sizeof(OptiSharedState);
    boot->module_status     = (uint32_t)OPTI_MOD_STATUS_PENDING;
}

static inline int opti_bootstrap_is_valid(const OptiModuleBootstrap *boot) {
    return boot &&
           boot->magic == OPTI_BOOTSTRAP_MAGIC &&
           boot->version == OPTI_BOOTSTRAP_VERSION &&
           boot->struct_size == (uint32_t)sizeof(OptiModuleBootstrap) &&
           boot->shared_state_size == (uint64_t)sizeof(OptiSharedState);
}

/* =========================================================================
 * Portable Lock-Free Seqlock & Ring Helpers (C11 + C++17, x86_64 & __PROSPERO__)
 * ========================================================================= */
static inline void opti_ipc_init(OptiSharedState *shm) {
    if (!shm) {
        return;
    }
    memset(shm, 0, sizeof(*shm));
    shm->magic       = OPTI_IPC_MAGIC;
    shm->version     = OPTI_IPC_VERSION;
    shm->struct_size = (uint32_t)sizeof(OptiSharedState);
    opti_config_init_defaults(&shm->config);
}

static inline int opti_ipc_is_valid(const OptiSharedState *shm) {
    return shm &&
           shm->magic == OPTI_IPC_MAGIC &&
           shm->version == OPTI_IPC_VERSION &&
           shm->struct_size == (uint32_t)sizeof(OptiSharedState);
}

/*
 * Multi-writer safe seqlock acquisition: CAS spins until an even sequence is
 * observed and atomically transitions it to odd (write-in-progress). Readers
 * remain strictly lock-free and retry whenever the sequence is odd or changes.
 */
static inline uint32_t opti_seqlock_write_begin(volatile uint32_t *seq_ptr) {
    uint32_t s = __atomic_load_n(seq_ptr, __ATOMIC_RELAXED);
    for (;;) {
        if ((s & 1u) != 0u) {
            s = __atomic_load_n(seq_ptr, __ATOMIC_RELAXED);
            continue;
        }
        if (__atomic_compare_exchange_n(seq_ptr,
                                        &s,
                                        s + 1u,
                                        0,
                                        __ATOMIC_ACQUIRE,
                                        __ATOMIC_RELAXED)) {
            __atomic_thread_fence(__ATOMIC_ACQ_REL);
            return s + 1u;
        }
    }
}

static inline void opti_seqlock_write_end(volatile uint32_t *seq_ptr, uint32_t odd_seq) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(seq_ptr, odd_seq + 1u, __ATOMIC_RELEASE);
}

/*
 * Bounded multi-writer seqlock acquisition: attempts CAS up to max_spins times
 * and returns 0 on acquisition (*odd_seq_out set) or -1 if contended/abandoned.
 * Never resets or mutates an active odd sequence.
 */
static inline int opti_seqlock_try_write_begin(volatile uint32_t *seq_ptr,
                                               unsigned int       max_spins,
                                               uint32_t          *odd_seq_out) {
    unsigned int tries;
    uint32_t     s;
    if (!seq_ptr || !odd_seq_out) {
        return -1;
    }
    if (max_spins == 0u) {
        max_spins = 1u;
    }
    s = __atomic_load_n(seq_ptr, __ATOMIC_RELAXED);
    for (tries = 0u; tries < max_spins; ++tries) {
        if ((s & 1u) != 0u) {
            s = __atomic_load_n(seq_ptr, __ATOMIC_RELAXED);
            continue;
        }
        if (__atomic_compare_exchange_n(seq_ptr,
                                        &s,
                                        s + 1u,
                                        0,
                                        __ATOMIC_ACQUIRE,
                                        __ATOMIC_RELAXED)) {
            __atomic_thread_fence(__ATOMIC_ACQ_REL);
            *odd_seq_out = s + 1u;
            return 0;
        }
    }
    return -1;
}

/*
 * Advance an abandoned odd seqlock to the next even generation ONLY after the
 * external writer process has been confirmed gone (OPTI_PROC_GONE). Never resets
 * to zero and never modifies an even sequence.
 */
static inline int opti_seqlock_recover_dead_owner(volatile uint32_t *seq_ptr,
                                                     void *payload, size_t size) {
    uint32_t s;
    if (!seq_ptr) {
        return 0;
    }
    s = __atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE);
    if ((s & 1u) == 0u) {
        return 0;
    }
    /* Caller has exclusive ownership. Never expose a torn snapshot. */
    memset(payload, 0, size);
    opti_seqlock_write_end(seq_ptr, s);
    return 1;

}

static inline void opti_ipc_write_config(OptiSharedState *shm, const OptiConfig *src) {
    OptiConfig sanitized;
    uint32_t   odd_seq;
    if (!shm || !src) {
        return;
    }
    sanitized = *src;
    opti_config_clamp(&sanitized);
    odd_seq              = opti_seqlock_write_begin(&shm->config_seq);
    sanitized.generation = (odd_seq >> 1) + 1u;
    shm->config          = sanitized;
    opti_seqlock_write_end(&shm->config_seq, odd_seq);
}

static inline int opti_ipc_try_write_config(OptiSharedState  *shm,
                                            const OptiConfig *src,
                                            unsigned int      max_spins) {
    OptiConfig sanitized;
    uint32_t   odd_seq = 0u;
    if (!shm || !src) {
        return -1;
    }
    sanitized = *src;
    opti_config_clamp(&sanitized);
    if (opti_seqlock_try_write_begin(&shm->config_seq, max_spins, &odd_seq) != 0) {
        return -1;
    }
    sanitized.generation = (odd_seq >> 1) + 1u;
    shm->config          = sanitized;
    opti_seqlock_write_end(&shm->config_seq, odd_seq);
    return 0;
}

static inline int opti_ipc_read_config_snapshot(const OptiSharedState *shm, OptiConfig *dst,
                                                uint32_t *seq) {
    unsigned int tries;
    if (!shm || !dst) {
        return -1;
    }
    for (tries = 0u; tries < 64u; ++tries) {
        uint32_t s0 = __atomic_load_n(&shm->config_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *dst = shm->config;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&shm->config_seq, __ATOMIC_ACQUIRE) == s0) {
            if (seq) *seq = s0;
            return 0;
        }
    }
    return -1;
}

static inline int opti_ipc_read_config(const OptiSharedState *shm, OptiConfig *dst) {
    return opti_ipc_read_config_snapshot(shm, dst, NULL);
}

static inline int opti_ipc_commit_config(OptiSharedState *shm, OptiConfig *cfg, uint32_t seq) {
    if (!shm || !cfg || (seq & 1u)) return -1;
    opti_config_clamp(cfg);
    if (!__atomic_compare_exchange_n(&shm->config_seq, &seq, seq + 1u, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return -1;
    cfg->generation = (seq >> 1) + 1u;
    shm->config = *cfg;
    opti_seqlock_write_end(&shm->config_seq, seq + 1u);
    return 0;
}

static inline void opti_ipc_write_telemetry(OptiSharedState *shm, const OptiRuntimeTelemetry *src) {
    uint32_t odd_seq;
    if (!shm || !src) {
        return;
    }
    odd_seq        = opti_seqlock_write_begin(&shm->telemetry_seq);
    shm->telemetry = *src;
    opti_seqlock_write_end(&shm->telemetry_seq, odd_seq);
}

static inline int opti_ipc_try_write_telemetry(OptiSharedState            *shm,
                                               const OptiRuntimeTelemetry *src,
                                               unsigned int                max_spins) {
    uint32_t odd_seq = 0u;
    if (!shm || !src) {
        return -1;
    }
    if (opti_seqlock_try_write_begin(&shm->telemetry_seq, max_spins, &odd_seq) != 0) {
        return -1;
    }
    shm->telemetry = *src;
    opti_seqlock_write_end(&shm->telemetry_seq, odd_seq);
    return 0;
}

static inline int opti_ipc_read_telemetry(const OptiSharedState *shm, OptiRuntimeTelemetry *dst) {
    unsigned int tries;
    if (!shm || !dst) {
        return -1;
    }
    for (tries = 0u; tries < 64u; ++tries) {
        uint32_t s0 = __atomic_load_n(&shm->telemetry_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *dst = shm->telemetry;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&shm->telemetry_seq, __ATOMIC_ACQUIRE) == s0) {
            return 0;
        }
    }
    return -1;
}

static inline void opti_ipc_write_probe(OptiSharedState *shm, const OptiProbeResult *src) {
    uint32_t odd_seq;
    if (!shm || !src) {
        return;
    }
    odd_seq    = opti_seqlock_write_begin(&shm->probe_seq);
    shm->probe = *src;
    opti_seqlock_write_end(&shm->probe_seq, odd_seq);
}

static inline int opti_ipc_try_write_probe(OptiSharedState       *shm,
                                           const OptiProbeResult *src,
                                           unsigned int           max_spins) {
    uint32_t odd_seq = 0u;
    if (!shm || !src) {
        return -1;
    }
    if (opti_seqlock_try_write_begin(&shm->probe_seq, max_spins, &odd_seq) != 0) {
        return -1;
    }
    shm->probe = *src;
    opti_seqlock_write_end(&shm->probe_seq, odd_seq);
    return 0;
}

static inline int opti_ipc_read_probe(const OptiSharedState *shm, OptiProbeResult *dst) {
    unsigned int tries;
    if (!shm || !dst) {
        return -1;
    }
    for (tries = 0u; tries < 64u; ++tries) {
        uint32_t s0 = __atomic_load_n(&shm->probe_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *dst = shm->probe;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&shm->probe_seq, __ATOMIC_ACQUIRE) == s0) {
            return 0;
        }
    }
    return -1;
}

static inline void opti_ipc_write_auto_diag(OptiSharedState *shm, const OptiAutoDiag *src) {
    uint32_t odd_seq;
    if (!shm || !src) {
        return;
    }
    odd_seq        = opti_seqlock_write_begin(&shm->auto_diag_seq);
    shm->auto_diag = *src;
    opti_seqlock_write_end(&shm->auto_diag_seq, odd_seq);
}

static inline int opti_ipc_try_write_auto_diag(OptiSharedState    *shm,
                                               const OptiAutoDiag *src,
                                               unsigned int        max_spins) {
    uint32_t odd_seq = 0u;
    if (!shm || !src) {
        return -1;
    }
    if (opti_seqlock_try_write_begin(&shm->auto_diag_seq, max_spins, &odd_seq) != 0) {
        return -1;
    }
    shm->auto_diag = *src;
    opti_seqlock_write_end(&shm->auto_diag_seq, odd_seq);
    return 0;
}

static inline int opti_ipc_read_auto_diag(const OptiSharedState *shm, OptiAutoDiag *dst) {
    unsigned int tries;
    if (!shm || !dst) {
        return -1;
    }
    for (tries = 0u; tries < 64u; ++tries) {
        uint32_t s0 = __atomic_load_n(&shm->auto_diag_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        *dst = shm->auto_diag;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&shm->auto_diag_seq, __ATOMIC_ACQUIRE) == s0) {
            return 0;
        }
    }
    return -1;
}

static inline void opti_ipc_post_cmd(OptiSharedState *shm, uint32_t cmd_bits) {
    if (!shm) {
        return;
    }
    __atomic_fetch_or(&shm->pending_cmds, cmd_bits, __ATOMIC_ACQ_REL);
}

static inline uint32_t opti_ipc_take_cmds(OptiSharedState *shm) {
    if (!shm) {
        return 0u;
    }
    return __atomic_exchange_n(&shm->pending_cmds, 0u, __ATOMIC_ACQ_REL);
}

static inline void opti_ipc_log_push(OptiSharedState *shm, const char *line) {
    uint32_t idx;
    size_t   n;
    char    *slot;
    if (!shm || !line) {
        return;
    }
    idx  = __atomic_fetch_add(&shm->logs.write_idx, 1u, __ATOMIC_ACQ_REL);
    slot = shm->logs.lines[idx % OPTI_LOG_RING_LINES];
    n    = strlen(line);
    if (n >= OPTI_LOG_LINE_LEN) {
        n = OPTI_LOG_LINE_LEN - 1u;
    }
    memcpy(slot, line, n);
    slot[n] = '\0';
}

static inline size_t opti_ipc_log_copy_recent(const OptiSharedState *shm,
                                              char                   out[][OPTI_LOG_LINE_LEN],
                                              size_t                 max_lines) {
    uint32_t total;
    size_t   count;
    size_t   start;
    size_t   i;
    if (!shm || !out || max_lines == 0u) {
        return 0u;
    }
    total = __atomic_load_n(&shm->logs.write_idx, __ATOMIC_ACQUIRE);
    count = total < OPTI_LOG_RING_LINES ? (size_t)total : (size_t)OPTI_LOG_RING_LINES;
    if (count > max_lines) {
        count = max_lines;
    }
    start = (size_t)total - count;
    for (i = 0u; i < count; ++i) {
        const char *src = shm->logs.lines[(start + i) % OPTI_LOG_RING_LINES];
        memcpy(out[i], src, OPTI_LOG_LINE_LEN);
        out[i][OPTI_LOG_LINE_LEN - 1u] = '\0';
    }
    return count;
}

#ifdef __cplusplus
}
#endif

#endif /* OPTI_IPC_H */
