/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx loop_label_paced.inc / reghook.c architecture)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Hardware-safe, game-agnostic in-process PS5 Frame Generation HDMI Flip Pacer.
 *
 * Supports:
 *   - Both PS5 flip entrypoints via OptiModuleBootstrap:
 *       sceAgcDcbSetFlip(dcb, handle, bufIdx, flipMode, flipArg, r9) [flip_is_agc_dcb=1]
 *       sceVideoOutSubmitFlip(handle, bufIdx, flipMode, flipArg)     [flip_is_agc_dcb=0]
 *   - Two-Tier VideoOut FG Scanout Buffer Registration:
 *       Tier A: Dynamic sceVideoOutRegisterBuffers2(handle, set=1/2, start=8/10/4, ...)
 *               on already-running games (zero restart!)
 *       Tier B: In-process sceVideoOutRegisterBuffers2 ride-along GOT hook fallback
 *               (appending 2 ping-pong Direct Memory scanout buffers with the game's exact
 *               attr[80] on launch / HDR toggle / resolution switch / wake)
 *   - Zero-CPU-copy GPU-to-scanout target descriptors (opti_tsharp_build_scanout)
 *
 * Hardware safety invariants:
 *   1. Transparent passthrough to orig_flip whenever FG == OFF, Rest Mode paused,
 *      no registered generated scanout buffers have fresh pixels, or worker lag >= 6.
 *   2. Zero lost game flips: any label timeout, DCB refusal, or queue-full retries
 *      real frame submission cleanly (up to 30 vblanks on VO_FLIP_QUEUE_FULL 0x80290012).
 *   3. Instant flip-rate restoration + pending flip drain (up to 120 vblanks) before
 *      sceVideoOutUnregisterBuffers / munmap / Direct Memory release.
 *   4. Atomic GOT hook installation with orig_flip/orig_reg_bufs verification + inflight
 *      drain before shutdown/restore (zero UAF race with the game's render thread).
 */

#ifndef OPTI_FLIP_PACER_H
#define OPTI_FLIP_PACER_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/hfw10_queue.h"
#include "gpu_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_FLIP_RING_SIZE          16u
#define OPTI_FLIP_MAX_GEN_BUFS       6u
#define OPTI_FLIP_SCANOUT_COUNT      6u
#define OPTI_FLIP_SCANOUT_4BUF       4u
#define OPTI_FLIP_SCANOUT_MIN        2u
#define OPTI_FLIP_SWAP_FG_PARITIES   2u
#define OPTI_FLIP_SWAP_FG_ROTATIONS  4u /* Up to 4 rotations (6-buf: 3 x2 pairs / 2 x3 triples; 4-buf x3: 4 rotations) */
#define OPTI_FLIP_MAX_SWAP_BUFS      4u
#define OPTI_FLIP_FG_MAX_WORDS       8192u /* Existing generated-block limit (unchanged) */
#define OPTI_FLIP_LSFG_MAX_WORDS     32768u /* LSFG 4 dedicated limit (22,072 words at 4K x3 in FGNG) */
#define OPTI_FLIP_FG_MAX_BARRIERS    32u
#define OPTI_FLIP_VO_SUBMIT_SLOTS    2u /* Lazy DM staging ring for non-AGC sceVideoOutSubmitFlip FG */
#define OPTI_FLIP_VO_SUBMIT_BYTES    (64u * 1024u) /* Legacy 64 KiB staging slot */
#define OPTI_FLIP_VO_SUBMIT_ALIGN    UINT64_C(0x10000)
/* 32768 words + 17 closing words rounded up to the 64 KiB allocator quantum.
 * The allocator, mapping and release must all use this exact aligned size. */
#define OPTI_FLIP_LSFG_VO_SUBMIT_BYTES \
    ((((uint64_t)OPTI_FLIP_LSFG_MAX_WORDS + 17u) * sizeof(uint32_t) + \
      (OPTI_FLIP_VO_SUBMIT_ALIGN - 1u)) & ~(OPTI_FLIP_VO_SUBMIT_ALIGN - 1u))
#define OPTI_FLIP_FPS_WINDOW         64u
#define OPTI_FLIP_REG_SET_SEPARATE   3
#define OPTI_FLIP_REG_START_SEPARATE 12
#define OPTI_VO_FLIP_QUEUE_FULL      ((int32_t)0x80290012)

typedef enum OptiFlipPacerState {
    OPTI_PACER_UNINIT  = 0,
    OPTI_PACER_IDLE    = 1,
    OPTI_PACER_ARMED   = 2,
    OPTI_PACER_PAUSED  = 3,
    OPTI_PACER_STOPPED = 4
} OptiFlipPacerState;

typedef uint64_t (*OptiAgcSetFlipFn)(void *dcb,
                                     int32_t handle,
                                     int32_t buf_idx,
                                     int32_t flip_mode,
                                     int64_t flip_arg,
                                     uint64_t r9);

typedef int32_t (*OptiVoSubmitFlipFn)(int32_t handle,
                                      int32_t buf_idx,
                                      int32_t flip_mode,
                                      int64_t flip_arg);

typedef int32_t (*OptiVoGetFlipStatusFn)(int32_t handle, uint64_t status[16]);

typedef int32_t (*OptiVoRegisterBufs2Fn)(int32_t handle,
                                         int32_t set_index,
                                         int32_t start_index,
                                         void   *buffers,
                                         int32_t count,
                                         void   *attr80,
                                         int32_t category,
                                         void   *option);

typedef int32_t (*OptiVoSetFlipRateFn)(int32_t handle, int32_t rate);
typedef int32_t (*OptiVoIsOutputSuppFn)(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c);
typedef int32_t (*OptiVoConfigureOutFn)(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c);

/* Exact Sony PS5 sceAgcDriverSubmitDcb ABI (verified against libps5vk ps5vk_queue.c) */
typedef struct OptiAgcSubmitDesc {
    const uint32_t *words;
    uint32_t        word_count;
    uint32_t        _pad;
} OptiAgcSubmitDesc;

typedef int32_t (*OptiAgcSubmitDcbFn)(const OptiAgcSubmitDesc *desc);
typedef int32_t (*OptiAgcSuspendPointFn)(void);

typedef struct OptiFlipPacerOps {
    uint32_t *(*agc_release_mem)(void *dcb,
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
                                 int32_t i);
    uint32_t *(*agc_cb_nop)(void *dcb, uint32_t num_dwords);
    int32_t  (*agc_submit_dcb)(const OptiAgcSubmitDesc *desc);
    int32_t  (*agc_suspend_point)(void);
    int32_t  (*vo_submit_flip)(int32_t handle,
                               int32_t buf_idx,
                               int32_t flip_mode,
                               int64_t flip_arg);
    int32_t  (*vo_get_flip_status)(int32_t handle, uint64_t status[16]);
    int32_t  (*vo_wait_vblank)(int32_t handle);
    int32_t  (*vo_set_flip_rate)(int32_t handle, int32_t rate);
    void     (*vo_set_buf_attr2)(void    *attr80,
                                 uint64_t pixel_format,
                                 uint32_t tiling_mode,
                                 uint32_t width,
                                 uint32_t height,
                                 uint64_t opt,
                                 uint32_t dcc_opt,
                                 uint64_t rsv4);
    int32_t  (*vo_register_buffers2)(int32_t handle,
                                     int32_t set_index,
                                     int32_t start_index,
                                     void   *buffers,
                                     int32_t count,
                                     void   *attr80,
                                     int32_t category,
                                     void   *option);
    int32_t  (*vo_unregister_buffers)(int32_t handle, int32_t set_index);
    int32_t  (*vo_is_flip_pending)(int32_t handle);
    int32_t  (*vo_get_res_status)(int32_t handle, void *status_out);
    int32_t  (*vo_is_output_supported)(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c);
    int32_t  (*vo_configure_output)(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c);
    int32_t  (*dmem_alloc)(void     *ctx,
                           uint64_t  bytes,
                           uint64_t  align,
                           int64_t  *phys_out,
                           void    **va_out);
    void     (*dmem_free)(void *ctx, int64_t phys, void *va, uint64_t bytes);
    uint64_t (*now_ns)(void *ctx);
    void     (*sleep_us)(void *ctx, uint32_t us);
    void     (*flush_cache)(const void *addr, size_t bytes);
    void     (*on_flip_dcb_probe)(const void *dcb); /* Optional read-only PM4 probe on AGC flip */
    void      *ctx;
} OptiFlipPacerOps;

typedef struct OptiFlipPacerConfig {
    uint64_t flip_got_va;            /* Target game's flip GOT slot VA (0 = hook disabled) */
    uint64_t orig_flip_va;           /* Original resolved flip function VA */
    uint64_t alt_vo_flip_got_va;     /* Optional secondary sceVideoOutSubmitFlip GOT when primary is AGC */
    uint64_t orig_alt_vo_flip_va;    /* Original resolved sceVideoOutSubmitFlip VA for secondary hook */
    uint64_t alt_vo_flip_expected_va;/* Expected GOT value on alt_vo hook install (0 = orig_alt_vo_flip_va) */
    uint64_t alt_acb_flip_got_va;    /* Optional read-only sceAgcAcbSetFlip observer GOT (NEVER mutates ACB!) */
    uint64_t orig_alt_acb_flip_va;   /* Original resolved sceAgcAcbSetFlip VA for read-only observer */
    uint64_t alt_acb_flip_expected_va;/* Expected GOT value on alt_acb observer install (0 = orig) */
    uint64_t reg_bufs_got_va;        /* Optional sceVideoOutRegisterBuffers2 GOT slot VA */
    uint64_t orig_reg_bufs_va;       /* Original resolved sceVideoOutRegisterBuffers2 VA */
    uint64_t reg_bufs_expected_va;   /* Expected GOT value when installing hook (0 = orig_reg_bufs_va) */
    uint64_t early_swap_data_va;     /* Pre-boot OptiEarlySwapData VA in cave (0 if none) */
    uint64_t set_flip_rate_got_va;        /* Optional sceVideoOutSetFlipRate GOT slot VA (120 Hz guard) */
    uint64_t orig_set_flip_rate_va;       /* Original resolved sceVideoOutSetFlipRate VA */
    uint64_t configure_output_got_va;     /* Optional sceVideoOutConfigureOutput GOT slot VA (UE5 120 Hz) */
    uint64_t orig_configure_output_va;    /* Original resolved sceVideoOutConfigureOutput VA */
    uint64_t configure_output_expected_va;/* Expected GOT value on hook install (0 = orig) */
    uint64_t hfw10_clock_got_va;          /* Exact-HFW: GetProcessTimeCounter import slot (read only) */
    uint64_t hfw10_status_got_va;         /* Exact-HFW: GetFlipStatus import slot, 0 = off */
    uint64_t hfw10_image_lo;              /* Exact-HFW eboot image range for resolved GOT check */
    uint64_t hfw10_image_hi;
    uint64_t fn_vo_is_output_supp;   /* Pre-resolved sceVideoOutIsOutputSupported */
    uint64_t fn_vo_configure_output; /* Pre-resolved sceVideoOutConfigureOutput */
    uint64_t fn_agc_submit_dcb;      /* Pre-resolved sceAgcDriverSubmitDcb (non-AGC FG submit) */
    uint64_t fn_agc_suspend_point;   /* Pre-resolved sceAgcSuspendPoint (optional) */
    uint64_t gpu_label_va;           /* GPU-mapped 32-bit bottom-of-pipe label VA */
    uint64_t tsc_hz;                 /* Cached TSC frequency (0 = default) */
    uint64_t fn_alloc_direct;        /* Pre-resolved sceKernelAllocateDirectMemory */
    uint64_t fn_map_direct;          /* Pre-resolved sceKernelMapDirectMemory */
    uint64_t fn_release_direct;      /* Pre-resolved sceKernelReleaseDirectMemory */
    uint64_t dmem_total_bytes;       /* Total console Direct Memory size */
    uint64_t mem_budget_bytes;       /* Hard Direct Memory cap for scanout buffers (0 = unbounded) */
    uint8_t  flip_is_agc_dcb;        /* 1 = sceAgcDcbSetFlip, 0 = sceVideoOutSubmitFlip */
    uint8_t  spawn_thread;           /* 1 = spawn async present thread, 0 = host manual stepping */
    uint8_t  hdmi_120hz_boot_state;  /* Boot-time 120 Hz hook status (0=off, 1=120Hz, 2=60Hz, 3=armed) */
    uint8_t  prefer_high_dmem_band;  /* 1 = prefer top reserved DMEM band when early diet is active */
    uint8_t  pbz_base;
    uint8_t  gta_vi_base;
    uint8_t  gta_x3_cadence;
    uint8_t  empty_present;
    uint8_t  prefer60;
    uint8_t  wukong_base;
    uint8_t  pbz_pro;
    uint8_t  crimson_base;
    uint8_t  acs_base;
    uint8_t  hfw_base;               /* Exact HFW Base/01.030.000 (x2 pair-queue view) */
    uint8_t  gy05_capture;           /* Exact Ghost of Yotei Base/02.002.000 pair capture */
    uint8_t  gy06_journal;           /* Exact GY target uses append-only preboot journal */
    uint8_t  gy12_active;            /* Exact GY target passed the verified local budget cut */
} OptiFlipPacerConfig;

typedef struct OptiFlipSlot {
    int32_t  handle;
    int32_t  game_buf_idx;
    int32_t  flip_mode;
    int32_t  gen_buf_idx;
    int32_t  gen_buf_idx2;   /* Optional second generated scanout buf for x3 FG (-1 if x2) */
    int32_t  real_buf_idx;   /* Owned real-frame copy scanout buf (-1 = flip game_buf_idx) */
    int64_t  flip_arg;
    uint64_t seq;
    uint32_t gen_count;
    uint32_t label_val;
    uint8_t  use_gpu_label;
    int8_t   fg_ts_slot;     /* Swapchain FG 100 MHz timestamp slot [0..3], or -1 if none */
    uint8_t  vo_submit_fg;   /* 1 = Present Worker submits swap_fg via sceAgcDriverSubmitDcb */
    int8_t   vo_fg_cur_slot; /* Swapchain cur_slot [0..3] for vo_submit_fg */
    uint8_t  vo_fg_rot;      /* Rotation index [0..3] for vo_submit_fg */
    uint8_t  low_latency;
    uint8_t  _pad[2];
    uint64_t lsfg_gen;       /* Claimed LSFG block generation owned by this VO slot */
} OptiFlipSlot;

typedef struct OptiFlipPacerStats {
    uint32_t state;
    uint8_t  hook_installed;
    uint8_t  reg_hook_installed;
    uint8_t  set_rate_hook_installed;
    uint8_t  get_status_hook_installed;
    uint8_t  hdmi_120hz_state;  /* 0=off, 1=120Hz active, 2=60Hz fallback, 3=armed */
    uint8_t  active;
    uint8_t  flip_is_agc_dcb;
    uint8_t  flip_rate_unlocked;
    uint8_t  buffers_registered;
    uint8_t  reg_tier;          /* 0 = none, 1 = separate set (clean unreg), 2 = set-0 ride-along */
    uint8_t  scanout_hdr;
    uint8_t  capture_source;    /* OptiFgCaptureSource: NONE / PRE_TONEMAP / SWAPCHAIN */
    uint8_t  format_matched;    /* 1 = FG scanout format/tiling/dims match game swapchain */
    uint8_t  swap_captured;     /* 1 = game post-tonemap swapchain VAs captured via RegisterBuffers2 */
    uint8_t  swap_fg_ready;     /* 1 = flip-time swapchain FG inline PM4 blocks built & live */
    uint8_t  menu_bypass_active;/* 1 = 3D upscaler idle (Pause/Options menu) -> native real-only */
    uint8_t  _pad_st;
    int32_t  last_handle;
    int32_t  last_reg_rc;
    uint32_t refresh_hz;
    uint32_t scanout_width;
    uint32_t scanout_height;
    uint32_t swap_buf_count;
    uint32_t swap_reconfigs;
    float    fg_gpu_ms;         /* Live EMA-smoothed 100 MHz GPU duration of swapchain FG pass */
    float    generated_fps;     /* Truthful live HDMI-presented generated frames/sec */
    float    pacer_real_fps;    /* Truthful live HDMI-presented real frames/sec */
    uint64_t fg_ts_samples;     /* Valid 100 MHz GPU timestamp pairs harvested */
    uint64_t hooks_seen;
    uint64_t acb_flips_seen;    /* Read-only sceAgcAcbSetFlip observer count (zero ACB writes) */
    uint64_t passthrough_flips;
    uint64_t real_flips_presented;
    uint64_t fg_flips_presented;
    uint64_t queue_full_retries;
    uint64_t backpressure_waits;
    uint64_t lag_auto_pauses;
    uint64_t label_timeouts;
    uint64_t flip_rate_clamps;
    uint64_t flip_fg_injected;
    uint64_t flip_mode_clamps;
    uint64_t busy_buf_waits;
    uint64_t pace_sleeps;
    uint64_t menu_bypasses;
    char     detail[64];
} OptiFlipPacerStats;

typedef struct OptiFlipPacer {
    OptiFlipPacerConfig cfg;
    OptiFlipPacerOps    ops;

    volatile uint32_t   state;
    volatile int        enabled;
    volatile int        paused;
    volatile int        lag_paused;
    volatile uint64_t   lag_paused_since_ns;   /* Timestamp when transient lag_paused tripped */
    volatile int        gpu_fault_paused;      /* Sticky latch after 3 consecutive GPU label timeouts */
    volatile uint32_t   consec_label_timeouts; /* Consecutive GPU label timeouts (reset on completion) */
    volatile int        antilag_enabled;
    volatile uint8_t    fg_low_latency;
    volatile uint32_t   fg_multiplier;
    volatile int        stop_flag;
    volatile int        hook_inflight;
    volatile int        reg_hook_inflight;
    volatile int        set_rate_hook_inflight;
    volatile int        cfg_hook_inflight;
    volatile int32_t    hfw10_inflight;
    uint8_t             hook_installed;
    uint8_t             alt_vo_hook_installed;
    uint8_t             alt_acb_hook_installed;
    uint8_t             reg_hook_installed;
    uint8_t             set_rate_hook_installed;
    uint8_t             cfg_hook_installed;
    uint8_t             reg_mutex_init;
    volatile uint8_t    swap_cap_logged;
    volatile uint8_t    cfg_hook_logged;
    volatile uint8_t    hdmi_120hz_logged;
    volatile uint8_t    refresh_measure_logged;
    volatile uint8_t    reg_result_logged;
    volatile uint8_t    small_dcb_logged;
    volatile uint8_t    refresh_remeasure_left;
    uint8_t             hdmi_120hz_state;   /* 0=off, 1=120Hz active, 2=60Hz fallback, 3=armed */
    uint8_t             hdmi_120hz_tried;   /* 1 = runtime 120 Hz probe already attempted */
    volatile uint8_t    hdmi_120hz_requested;      /* 1 = Prism5 force_120hz enabled/requested */
    volatile uint8_t    hdmi_120hz_forced;         /* 1 = Prism5 forced 120 Hz over non-120 Hz mode */
    uint8_t             hdmi_120hz_disable_logged; /* 1 = sticky 120 Hz disable note already logged */
    uint8_t             worker_spawned;
    uint8_t             flip_rate_unlocked;
    uint8_t             real_only_streak; /* Present worker only */
    volatile uint8_t    adaptive_verified_120;
    volatile uint8_t    vrr_verified_120;
    volatile uint8_t    verified_native_60;
    volatile uint8_t    refresh_measured;
    volatile uint8_t    refresh_settle_flips; /* Flips to wait after runtime ConfigureOutput(15) */
    uint8_t             require_gen_ready; /* 1 for real scanout bufs (never strobe blank/mismatched) */
    volatile uint8_t    separate_set_failed; /* 1 = separate set rejected; fallback to set-0 append */
    volatile uint8_t    swap_unsupported_fmt;/* 1 = 64-bpp FP16 swapchain (fail-closed standby) */
    uint8_t             reg_tier;          /* 0=none, 1=separate set, 2=set-0 ride-along */
    volatile uint32_t   game_last_cfg_mode;
    volatile uint64_t   stat_cfg_output_calls;
    volatile uint64_t   refresh_remeasure_at_ns;
    uint64_t            idle_measure_pass;

    int32_t             last_handle;
    int32_t             base_flip_rate;    /* 1 = 30 Hz @ 60 Hz, 2 = 40 Hz @ 120 Hz (always <= 2) */
    volatile int32_t    game_flip_rate;    /* Last safe rate requested by game (-1 = unseen) */
    volatile int32_t    game_raw_flip_rate;/* Raw rate requested by game before clamp (-1 = unseen) */
    int32_t             reg_handle;
    int32_t             reg_set_index;
    int32_t             reg_start_index;
    int32_t             last_reg_rc;
    uint32_t            refresh_hz;
    uint64_t            vblank_ns;
    uint64_t            period_ns;
    uint64_t            last_flip_ns;
    uint64_t            smooth_period_ns;  /* Feedback-free GPU EOP EWMA real-frame period (ns) */
    uint64_t            last_true_eop_ns;  /* Timestamp of last GPU-waited EOP completion */
    uint64_t            last_true_eop_seq; /* Ring seq of last GPU-waited EOP completion */
    uint64_t            last_present_ns;   /* Timestamp of last Real flip submitted by worker */

    /* Live scanout hints from GPU inputs / ResolutionStatus */
    volatile uint32_t   hint_width;
    volatile uint32_t   hint_height;
    volatile uint8_t    hint_hdr;
    volatile uint8_t    buffers_registered;
    uint8_t             scanout_hdr;
    uint8_t             scanout_tiled;
    uint32_t            scanout_width;
    uint32_t            scanout_height;

    /* Captured post-tonemap game swapchain buffers (from sceVideoOutRegisterBuffers2 set 0) */
    volatile uint8_t    swap_captured;
    volatile uint8_t    format_matched;
    volatile uint8_t    capture_source;     /* OptiFgCaptureSource */
    volatile uint8_t    swap_hdr_confirmed; /* 1 = HDR/SDR confirmed via attr80 or pixel probe */
    volatile uint32_t   gy12_source_gen;    /* Raw native source validated for this generation */
    volatile uint32_t   swap_gen;           /* Monotonic generation incremented on every capture */
    volatile uint8_t    gy05_live_seen;     /* A live RegisterBuffers2 call superseded early data */
    volatile uint8_t    gy05_target_valid;  /* Exact GY gameplay pair set1/start2/count2 validated */
    uint32_t            gy05_seed_polls;
    uint8_t             gy06_journal_logged;
    uint64_t            gy05_seed_next_ns;
    volatile uint32_t   gy05_reg_epoch;
    uint32_t            gy05_reg_logs;
    uint32_t            swap_buf_count;     /* Captured game swapchain buffer count (2..4) */
    int32_t             swap_set_index;     /* Game's captured RegisterBuffers2 set_index */
    int32_t             swap_start_index;   /* Game's set start_index */
    int32_t             swap_category;      /* Game's set category */
    void               *game_swap_va[OPTI_FLIP_MAX_SWAP_BUFS];
    void               *game_buf0_metadata; /* Mirrored onto our FG buffers for FW 13.00+ parity */
    void               *game_buf0_rsv0;
    void               *game_buf0_rsv1;
    OptiGfx10Desc       game_swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    uint8_t             game_attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint8_t             game_attr80_valid;
    volatile uint8_t    cut_reset_pending;  /* Set by GPU pipeline on camera cut -> real-only 1 frame */
    volatile uint64_t   cut_seq;            /* Monotonic camera-cut notification sequence */
    volatile uint8_t    dcb_layout_bad;     /* Fail-closed latch if sceAgcCbNop delta mismatches */
    volatile uint8_t    mem_budget_enforced;/* 1 = cfg.mem_budget_bytes is a hard cap (even when 0) */
    volatile int32_t    prev_game_buf;      /* Last flipped game buf_idx (-1 = none / cut) */
    volatile uint32_t   swap_desc_seq;      /* Seqlock protecting game_swap_descs/scanout_descs/hdr */
    volatile uint32_t   swap_desc_lock;     /* Writer mutex for swap_desc_seq */
    pthread_mutex_t     reg_mutex;          /* Serializes RegisterBuffers2 / ensure_buffers / commit */
    volatile uint32_t   reconfig_in_progress;/* > 0 while on_register_buffers2 is reconfiguring swapchain */
    uint32_t            swap_order_rebuilds;/* Bounded flip-order rebuild counter (reset on reconfig) */
    volatile uintptr_t  internal_reg_bufs;  /* Active internal RegisterBuffers2 buffers ptr (re-entrancy guard) */

    /* GY23/24: owned DCC key planes for the two generated buffers. */
    void               *gy23_meta_va[2];
    int64_t             gy23_meta_phys[2];
    uint32_t            gy23_variant;
    /* Direct Memory backing for up to 6 owned scanout buffers (gen + immutable real-frame copy) */
    void               *scanout_va[OPTI_FLIP_SCANOUT_COUNT];
    int64_t             scanout_phys[OPTI_FLIP_SCANOUT_COUNT];
    uint64_t            scanout_bytes;
    uint32_t            scanout_alloc_count;
    uint32_t            _pad_alloc;
    OptiGfx10Desc       scanout_descs[OPTI_FLIP_SCANOUT_COUNT];

    /* Lazy 2-slot x 64 KiB DM staging ring for non-AGC sceVideoOutSubmitFlip DCB submission */
    void               *vo_submit_va[OPTI_FLIP_VO_SUBMIT_SLOTS];
    int64_t             vo_submit_phys[OPTI_FLIP_VO_SUBMIT_SLOTS];
    uint32_t            vo_submit_slot_lbl[OPTI_FLIP_VO_SUBMIT_SLOTS];
    uint64_t            rt_label_pair[OPTI_FLIP_VO_SUBMIT_SLOTS]; /* previous and staged FG labels */
    uint32_t            rt_rejected_label;
    uint32_t            vo_submit_rr;
    volatile int        vo_submit_pending;  /* In-flight vo_submit_fg==1 ring slots awaiting worker submit */
    uint32_t            vo_fg_fence_counter;/* Dedicated monotonic fence counter for worker VO submits */
    volatile uint8_t    vo_submit_ready;
    uint8_t             _pad_vosub[3];
    volatile uint64_t   host_vo_fg_fence_mem; /* Host fallback dedicated VO fence word (+0x18 on PS5) */

    /* Registered generated/owned scan-out buffer indices + VideoOut per-buffer idle guard */
    int32_t             gen_bufs[OPTI_FLIP_MAX_GEN_BUFS];
    volatile int64_t    gen_buf_last_flip[OPTI_FLIP_MAX_GEN_BUFS];  /* Monotonic vo_flips index */
    volatile uint64_t   gen_buf_in_use_seq[OPTI_FLIP_MAX_GEN_BUFS]; /* Ring seq pending submit */
    volatile uint64_t   vo_flips_submitted;                         /* Monotonic total VO flips */
    volatile uint32_t   gen_buf_count;
    volatile uint32_t   gen_buf_rr;
    volatile uint64_t   gen_ready_seq;
    volatile int32_t    gen_ready_buf;
    uint32_t            _pad_gen;

    /* Pre-recorded flip-time swapchain FG inline PM4 blocks (updated by GPU worker,
     * copied lock-free on render thread inside sceAgcDcbSetFlip or submitted via
     * sceAgcDriverSubmitDcb on sceVideoOutSubmitFlip games).
     * Up to 4 disjoint rotations so Frame N+1 NEVER overwrites scanout buffers (gen OR real!)
     * that VideoOut is actively scanning out on HDMI. */
    volatile int        swap_fg_readers;    /* Active render-thread memcpy refcount */
    volatile uint8_t    swap_fg_ready;      /* 1 = valid blocks loaded for current swapchain */
    uint8_t             swap_fg_mult;       /* 2 or 3 */
    uint8_t             swap_fg_rot_count;  /* 2, 3 (6-buf x2), or 4 (4-buf x3) disjoint rotations */
    uint8_t             _pad_fgb;
    uint32_t            swap_fg_built_gen;  /* swap_gen for which blocks were built */
    uint32_t            swap_fg_built_mode; /* fg_mode for which blocks were built */
    uint32_t            swap_fg_cfg_hash;   /* FG config/calibration hash baked into blocks */
    volatile uint32_t   swap_fg_out_parity; /* Advances (rot + 1) % swap_fg_rot_count per flip */
    OptiGfx10Desc       swap_fg_mv_desc;    /* MV T# baked into current blocks */
    OptiGfx10Desc       swap_fg_depth_desc; /* Depth T# baked into current blocks */
    uint32_t            swap_fg_words[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS][OPTI_FLIP_FG_MAX_WORDS];
    /* LSFG 4 blocks are bigger than 8192 words; their storage is allocated
     * lazily and kept separate so existing modes keep the exact old limit. */
    uint32_t           *lsfg_fg_words;
    uint32_t            lsfg_fg_cap;
    /* LSFG single-use block generation handoff. The worker builds only while
     * no generation is published/claimed; a real flip claims the published
     * generation at entry and retires that exact generation when done. */
    volatile uint64_t   lsfg_block_gen;     /* Monotonic block allocation counter */
    volatile uint64_t   lsfg_building_gen;  /* Generation being built by worker */
    volatile uint64_t   lsfg_ready_gen;     /* Published generation available to claim (0=none) */
    volatile uint64_t   lsfg_consumed_gen;  /* Last generation retired by a flip/worker */
    volatile uint32_t   lsfg_claims;        /* Active claimed generations protecting slot storage */
    uint64_t            swap_fg_lsfg_gen[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint8_t             swap_fg_large[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint8_t             swap_fg_adds[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint32_t            vo_submit_bytes;
    /* GY25: segmented inline LSFG injection (exact Yotei title only). */
    uint32_t            gy25_seg_failed; /* 0 ok, else reason; latched until FG reset */
    uint32_t            gy25_seg_count;  /* segments used by the last successful injection */
    uint32_t            gy25_seg_words;
    uint32_t            gy25_seg_logged;
    uint32_t            swap_fg_word_count[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint32_t            swap_fg_barrier_offs[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS][OPTI_FLIP_FG_MAX_BARRIERS];
    uint32_t            swap_fg_barrier_count[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    int32_t             swap_fg_prev_idx[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    int32_t             swap_fg_gen_buf0[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    int32_t             swap_fg_gen_buf1[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    int32_t             swap_fg_real_buf[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint8_t             swap_fg_valid[OPTI_FLIP_MAX_SWAP_BUFS][OPTI_FLIP_SWAP_FG_ROTATIONS];
    uint32_t            swap_fg_fence_counter; /* Monotonic per-flip barrier fence counter */
    volatile uint32_t   last_fg_gpu_label;     /* Last closing GPU label covering injected swapchain FG */
    volatile uint32_t   vo_fg_label_counter;   /* Monotonic worker-submitted AGC-fallback FG label counter */
    volatile uint32_t   last_vo_fg_gpu_label;  /* Last worker-submitted AGC-fallback FG GPU label (+0x08) */
    volatile uint32_t   host_vo_fg_label_mem;  /* Host fallback aux label slot (PS5 uses sync page +0x08) */
    volatile int32_t    observed_prev_slot[OPTI_FLIP_MAX_SWAP_BUFS]; /* Learned swapchain flip order (-1=default) */
    volatile uint32_t   swap_order_gen;        /* Incremented when live flip order differs from baked swap_fg */
    uint32_t            swap_fg_built_order_gen;
    uint32_t            swap_fg_building_order_gen;
    volatile uint32_t   diag_fg_epoch;         /* Config epoch; bumped on actual mode/multiplier change */
    volatile uint64_t   diag_fg_mode_key;      /* Last observed (mode<<32)|multiplier config key */
    volatile uint32_t   diag_fg_reject_seq;    /* Seqlock sequence; odd while publishing latest reject */
    volatile uint32_t   diag_fg_reject_epoch;  /* Config epoch captured with latest reject */
    volatile uint32_t   diag_fg_reject_code;   /* Latest render-thread inline-FG reject reason code */
    volatile uint32_t   diag_fg_reject_n;      /* Latest reject word count */
    volatile uint32_t   diag_fg_reject_room;   /* Latest reject DCB room words */
    volatile int32_t    diag_fg_reject_cur;    /* Latest reject cur_slot */
    volatile int32_t    diag_fg_reject_prev;   /* Latest reject prev_idx */
    volatile uint8_t    diag_fg_reject_logged; /* 1 = worker already logged reject/fallback diagnostic for epoch */
    volatile uint32_t   diag_fg_standby_seq;   /* Seqlock sequence for standby-entry reason snapshot */
    volatile uint32_t   diag_fg_standby_epoch; /* Config epoch captured when entering small-DCB standby */
    volatile uint32_t   diag_fg_standby_code;  /* Standby-entry reject reason code */
    volatile uint32_t   diag_fg_standby_n;     /* Standby-entry reject word count */
    volatile uint32_t   diag_fg_standby_room;  /* Standby-entry reject room words */
    volatile int32_t    diag_fg_standby_cur;   /* Standby-entry cur_slot */
    volatile int32_t    diag_fg_standby_prev;  /* Standby-entry prev_idx */
    volatile uint32_t   diag_fg_standby_rt_st; /* Standby-entry rt_append_state */
    volatile uint32_t   diag_fg_standby_probes;/* Standby-entry rt_append_probes */
    volatile uint8_t    diag_fg_fallback_used; /* 1 = AGC inline fail fell back to render-thread DCB append */
    volatile uint8_t    fg_presenting_active;  /* 1 = recent flip scheduled generated frames (gates Anti-Lag) */
    volatile uint8_t    small_dcb_standby;     /* 1 = present DCB too small for inline FG -> fail-closed passthrough */
    volatile uint8_t    pbz_invalid_head;      /* Last standby reason, independent of the first reject log */
    volatile uint32_t   swap_fg_min_words;     /* Min non-zero word count across committed swap_fg blocks */
    uint8_t             consec_no_gen_flips;   /* Consecutive real-only flips before clearing fg_presenting_active */
    uint8_t             consec_small_dcb_rejects; /* Consecutive small-DCB passthroughs before latching standby */
    uint8_t             refresh_invalid_retries;  /* Bounded retries when median vblank falls outside valid buckets */
    uint32_t            consec_small_dcb_epoch;   /* Render-owned epoch for consec_small_dcb_rejects */
    uint32_t            rt_append_cfg_epoch;      /* Render-owned epoch of current probe/append state */
    volatile uint8_t    rt_append_active;         /* 1 = SubmitDcb hook checks render-thread FG IB1 append */
    volatile uint8_t    rt_append_state;          /* 0=untried, 1=probing, 2=verified, 3=failed, 4=probe exhausted, 5=await usable head */
    volatile uint8_t    rt_append_need_bufs;      /* 1 = worker lazily allocates 2x64 KiB WB_ONION staging slots */
    uint8_t             rt_append_probes;         /* Bounded passthrough probe frames (max 4) */
    uint8_t             pbz_last_probe_late; /* Base fourth or Pro first probe used the native cursor. */
    uint8_t             pbz_reset_retry; /* One replacement for an invalidated final menu sample. */
    uint8_t             _pad_rt_app;
    volatile uint32_t   pbz_probe_generation; /* swapchain owning the observed packet */
    volatile uint64_t   rt_append_probe_va;       /* Write VA observed in small present DCB during probe */
    volatile uint64_t   rt_append_match_va;       /* Opening CB-flush VA in current present DCB awaiting submit */
    volatile uint64_t   rt_append_ib_va;          /* Staged 64 KiB-aligned WB_ONION FG IB1 VA */
    volatile uint32_t   rt_append_ib_words;       /* Staged FG IB1 dword count (swap_fg + closing RELEASE_MEM) */
    uint32_t            _pad_rt_app2;
    volatile uint64_t   swap_fg_fence_mem;     /* Host fallback fence word (PS5 uses sync page) */

    /* Live 100 MHz GPU timestamp measurement around flip-time swapchain FG & rolling FPS */
    volatile uint64_t   fg_ts_start_mem[OPTI_FLIP_MAX_SWAP_BUFS]; /* Host fallback TS start */
    volatile uint64_t   fg_ts_end_mem[OPTI_FLIP_MAX_SWAP_BUFS];   /* Host fallback TS end */
    volatile uint64_t   fg_ts_last_start[OPTI_FLIP_MAX_SWAP_BUFS];
    volatile uint32_t   fg_gpu_ns_ema;         /* Atomic EMA in ns (0..200e6 -> exact 10 ns res) */
    uint64_t            adaptive_last, adaptive_since, adaptive_changed;
    uint32_t            adaptive_gen, adaptive_mult;
    const char         *adaptive_reason; /* Pipeline worker, constant strings only. */
    volatile uint32_t   stat_gen_mfps;         /* Atomic live generated milli-FPS */
    volatile uint32_t   stat_real_mfps;        /* Atomic live pacer real milli-FPS */
    volatile uint32_t   stat_swap_reconfigs;   /* Mid-session HDR/res RegisterBuffers2 re-captures */
    volatile uint64_t   stat_fg_ts_samples;    /* Count of valid 100 MHz GPU TS spans harvested */
    volatile uint64_t   stat_fps_last_ns;      /* Last timestamp when rolling FPS updated */
    uint64_t            fps_ts_ns[OPTI_FLIP_FPS_WINDOW];
    uint8_t             fps_gen_cnt[OPTI_FLIP_FPS_WINDOW];
    uint32_t            fps_write;
    uint32_t            fps_count;

    /* Render-thread-only rolling flip FPS window (lock-free, live during passthrough & standby) */
    volatile uint32_t   stat_hook_real_mfps;
    volatile uint64_t   stat_hook_fps_last_ns;
    uint64_t            hook_fps_ts_ns[OPTI_FLIP_FPS_WINDOW];
    uint32_t            hook_fps_write;
    uint32_t            hook_fps_count;

    /* Lock-free 16-slot flip queue (render thread -> present worker) */
    OptiFlipSlot        ring[OPTI_FLIP_RING_SIZE];
    OptiHfw10Queue      hfw10;
    volatile uint64_t   pub_seq;
    volatile uint64_t   real_flip_seq; /* Monotonic real game flip hook counter (never generated flips) */
    volatile uint64_t   gpu_done_seq;
    volatile uint64_t   worker_done;
    uint32_t            label_counter;
    uint32_t            _pad_ring;

    pthread_t           worker_thread;
    OptiAntiLag         antilag;

    /* Atomic telemetry counters & human-readable pacer status */
    volatile uint64_t   stat_hooks_seen;
    volatile uint64_t   agc_flips_seen;      /* AgcDcbSetFlip hits (silences alt_vo once AGC is live) */
    volatile uint64_t   stat_acb_flips_seen; /* Read-only AgcAcbSetFlip observer hits (zero ACB writes) */
    volatile uint32_t   ring_prod_lock;      /* Dual-hook SPSC exclusion while alt_vo + AGC coexist */
    volatile uint32_t   agc_output;          /* handle + 1, zero until first matching AGC present */
    volatile uint64_t   stat_passthrough;
    volatile uint64_t   stat_real_presented;
    volatile uint64_t   stat_fg_presented;
    volatile uint64_t   stat_queue_full_retries;
    volatile uint64_t   stat_bp_waits;
    volatile uint64_t   stat_lag_pauses;
    volatile uint64_t   stat_label_timeouts;
    volatile uint64_t   stat_flip_rate_clamps;
    volatile uint64_t   stat_flip_fg_injected;
    volatile uint64_t   stat_flip_mode_clamps;
    volatile uint64_t   stat_busy_buf_waits;
    volatile uint64_t   stat_pace_sleeps;
    /* 3D upscaler heartbeat for Pause/Options/Map menu FG auto-bypass (lock-free) */
    volatile uint64_t   scene_3d_seq;       /* Incremented on every 3D upscaler hook frame */
    volatile uint64_t   last_flip_3d_seq;   /* Render-thread snapshot of scene_3d_seq at last flip */
    volatile uint32_t   stale_3d_flips;     /* Consecutive flips without a 3D upscaler tick */
    volatile uint8_t    menu_bypass_active; /* 1 = 3D idle (Pause/Options menu) -> native real-only */
    uint8_t             _pad_menu[3];
    volatile uint64_t   stat_menu_bypasses;

    volatile uint32_t   detail_seq;
    uint32_t            _pad_det;
    char                detail[64];
} OptiFlipPacer;

int      opti_flip_pacer_dmem_type_order(uint64_t bytes, uint64_t align, int types_out[3]);
uint64_t opti_flip_pacer_base_period_ns(const OptiFlipPacer *p, uint32_t eff_mult);
int      opti_flip_pacer_init(OptiFlipPacer             *p,
                              const OptiFlipPacerConfig *cfg,
                              const OptiFlipPacerOps    *ops_override);
void     opti_flip_pacer_shutdown(OptiFlipPacer *p);
void     opti_flip_pacer_shutdown_after_drain(OptiFlipPacer *p, int pipeline_drained);

void     opti_flip_pacer_set_enabled(OptiFlipPacer *p,
                                     int            enabled,
                                     uint32_t       fg_multiplier,
                                     int            antilag_enabled);
void     opti_flip_pacer_pause(OptiFlipPacer *p);
void     opti_flip_pacer_resume(OptiFlipPacer *p);
void     opti_flip_pacer_clear_auto_pause(OptiFlipPacer *p);
void     opti_flip_pacer_set_standby_detail(OptiFlipPacer *p, const char *detail);

/* Universal runtime HDMI 120 Hz negotiator (safe 60 Hz fallback when unsupported) */
int      opti_flip_pacer_request_120hz(OptiFlipPacer *p, int enable);

void     opti_flip_pacer_set_scanout_hint(OptiFlipPacer *p,
                                          uint32_t       width,
                                          uint32_t       height,
                                          uint8_t        hdr_enabled);

void     opti_flip_pacer_update_mem_budget(OptiFlipPacer *p,
                                           uint64_t       mem_budget_bytes);

/* Worker-thread Tier A scanout buffer allocation & registration (never called on render thread) */
int      opti_flip_pacer_ensure_buffers(OptiFlipPacer *p);

/* Safe pending-flip drain + VideoOut unregister + Direct Memory release */
void     opti_flip_pacer_unregister_buffers(OptiFlipPacer *p, int release_tier_b);

/* Lock-free lookup of registered GPU scanout descriptor for inline FG blit */
int      opti_flip_pacer_get_scanout_target(const OptiFlipPacer *p,
                                            uint32_t             slot_parity,
                                            OptiGfx10Desc       *desc_out,
                                            int32_t             *buf_idx_out,
                                            uint32_t            *w_out,
                                            uint32_t            *h_out,
                                            uint8_t             *hdr_out);

void     opti_flip_pacer_set_gen_buffers(OptiFlipPacer *p,
                                         const int32_t *buf_indices,
                                         uint32_t       count);
void     opti_flip_pacer_notify_gen_ready(OptiFlipPacer *p,
                                          uint64_t       frame_seq,
                                          int32_t        gen_buf_idx);
void     opti_flip_pacer_set_agc_nop_fn(OptiFlipPacer *p, OptiAgcCbNopFn fn);
void     opti_flip_pacer_notify_camera_cut(OptiFlipPacer *p);
uint64_t opti_flip_pacer_cut_seq(const OptiFlipPacer *p);
uint64_t opti_flip_pacer_real_flip_seq(const OptiFlipPacer *p);
void     opti_flip_pacer_notify_3d_frame(OptiFlipPacer *p);
void     opti_flip_pacer_reset_3d_seq(OptiFlipPacer *p);

/* Post-tonemap swapchain query & lock-free flip-time inline FG block upload API */
/* Exact Ghost of Yotei Base/02.002.000 source validation and variant selection. */
int      opti_flip_pacer_gy10_pair(const OptiFlipPacer *p, uint64_t base[2],
                                   uint32_t *generation, uint32_t *hdr);
int      opti_flip_pacer_gy12_source_ready(const OptiFlipPacer *p, uint32_t mode);
int      opti_flip_pacer_gy23_next(OptiFlipPacer *p);
/* Total Direct Memory currently owned by the pacer: scanout ring + GY23 metadata. */
uint64_t opti_flip_pacer_owned_dmem_bytes(const OptiFlipPacer *p);
int      opti_flip_pacer_get_swapchain_info(const OptiFlipPacer *p,
                                            uint32_t            *swap_gen_out,
                                            uint32_t            *buf_count_out,
                                            int32_t             *start_idx_out,
                                            OptiGfx10Desc        swap_descs_out[OPTI_FLIP_MAX_SWAP_BUFS],
                                            OptiGfx10Desc        scanout_descs_out[OPTI_FLIP_SCANOUT_COUNT],
                                            int32_t              gen_bufs_out[OPTI_FLIP_SCANOUT_COUNT],
                                            uint32_t            *w_out,
                                            uint32_t            *h_out,
                                            uint8_t             *hdr_out);
int      opti_flip_pacer_needs_swap_fg_rebuild(const OptiFlipPacer *p,
                                               uint32_t             fg_mode,
                                               uint32_t             fg_mult,
                                               uint32_t             fg_cfg_hash,
                                               const OptiGfx10Desc *mv_desc,
                                               const OptiGfx10Desc *depth_desc);
int      opti_flip_pacer_begin_swap_fg_update(OptiFlipPacer *p);
int      opti_flip_pacer_begin_lsfg_update(OptiFlipPacer *p);
int      opti_flip_pacer_set_swap_fg_slot_real(OptiFlipPacer  *p,
                                               uint32_t        cur_idx,
                                               uint32_t        rotation,
                                               int32_t         prev_idx,
                                               int32_t         gen_buf0,
                                               int32_t         gen_buf1,
                                               int32_t         real_buf,
                                               const uint32_t *words,
                                               uint32_t        word_count);
int      opti_flip_pacer_set_swap_fg_slot_real_ex(OptiFlipPacer  *p,
                                                  uint32_t        cur_idx,
                                                  uint32_t        rotation,
                                                  int32_t         prev_idx,
                                                  int32_t         gen_buf0,
                                                  int32_t         gen_buf1,
                                                  int32_t         real_buf,
                                                  const uint32_t *words,
                                                  uint32_t        word_count,
                                                  uint8_t         adds,
                                                  uint8_t         is_lsfg);
void     opti_flip_pacer_set_swap_fg_slot_ex(OptiFlipPacer  *p,
                                             uint32_t        cur_idx,
                                             uint32_t        parity,
                                             int32_t         prev_idx,
                                             int32_t         gen_buf0,
                                             int32_t         gen_buf1,
                                             const uint32_t *words,
                                             uint32_t        word_count);
void     opti_flip_pacer_set_swap_fg_slot(OptiFlipPacer  *p,
                                          uint32_t        cur_idx,
                                          int32_t         prev_idx,
                                          int32_t         gen_buf0,
                                          int32_t         gen_buf1,
                                          const uint32_t *words,
                                          uint32_t        word_count);
void     opti_flip_pacer_commit_swap_fg_update(OptiFlipPacer       *p,
                                               uint32_t             swap_gen,
                                               uint32_t             fg_mode,
                                               uint32_t             fg_mult,
                                               uint32_t             fg_cfg_hash,
                                               const OptiGfx10Desc *mv_desc,
                                               const OptiGfx10Desc *depth_desc,
                                               uint8_t              ready);
void     opti_flip_pacer_clear_swap_fg_blocks(OptiFlipPacer *p);
/* Waits for active swap_fg readers and GPU FG labels; returns 1 only when safe
 * to release the current FG backend's resources. */
int      opti_flip_pacer_wait_swap_fg_idle(OptiFlipPacer *p, uint32_t timeout_ms);

/* Non-blocking check whether GPU bottom-of-pipe label has retired past last_fg_gpu_label */
uint32_t opti_flip_pacer_adaptive_mult(OptiFlipPacer *p, int enabled, uint32_t manual);
int      opti_flip_pacer_is_gpu_idle(const OptiFlipPacer *p);

/* Drains GPU bottom-of-pipe label past last_fg_gpu_label before freeing FG Vulkan resources */
int      opti_flip_pacer_drain_gpu(OptiFlipPacer *p, uint32_t timeout_ms);

/* Returns GPU-visible 100 MHz start/end timestamp addresses for swapchain FG slot [0..3] */
uint64_t opti_flip_pacer_fg_ts_start_va(const OptiFlipPacer *p, uint32_t slot);
uint64_t opti_flip_pacer_fg_ts_end_va(const OptiFlipPacer *p, uint32_t slot);

/* Processes one queued flip slot on present worker (returns 1 if processed, 0 if empty) */
int      opti_flip_pacer_step_worker(OptiFlipPacer *p);

/* Direct entrypoint handlers (invoked by GOT hooks or host unit tests) */
uint64_t opti_flip_pacer_on_agc_set_flip(OptiFlipPacer *p,
                                         void          *dcb,
                                         int32_t        handle,
                                         int32_t        buf_idx,
                                         int32_t        flip_mode,
                                         int64_t        flip_arg,
                                         uint64_t       r9);

int32_t  opti_flip_pacer_on_vo_submit_flip(OptiFlipPacer *p,
                                           int32_t        handle,
                                           int32_t        buf_idx,
                                           int32_t        flip_mode,
                                           int64_t        flip_arg);

int32_t  opti_flip_pacer_on_register_buffers2(OptiFlipPacer *p,
                                              int32_t        handle,
                                              int32_t        set_index,
                                              int32_t        start_index,
                                              void          *buffers,
                                              int32_t        count,
                                              void          *attr80,
                                              int32_t        category,
                                              void          *option);

/* Seed verified boot-time swapchain captured by early pre-flip RegisterBuffers2 stub */
int      opti_flip_pacer_seed_early_swapchain(OptiFlipPacer           *p,
                                              const OptiEarlySwapData *early);

/* 120 Hz SetFlipRate(>=3) crash guard + FG flip-rate lock protection */
int32_t  opti_flip_pacer_on_set_flip_rate(OptiFlipPacer *p,
                                          int32_t        handle,
                                          int32_t        rate);

/* Universal UE5 120 Hz ConfigureOutput promotion guard (preserves HDR/VRR options, fail-closed) */
int32_t  opti_flip_pacer_on_configure_output(OptiFlipPacer *p,
                                             int32_t        handle,
                                             uint32_t       mode,
                                             const void    *a,
                                             const void    *b,
                                             const void    *c);

/* Exact-HFW x2 VideoOut pair-queue view hooked at sceVideoOutGetFlipStatus GOT */
int32_t  opti_flip_pacer_on_get_flip_status(OptiFlipPacer *p,
                                            int32_t        handle,
                                            uint64_t       status[16]);

void     opti_flip_pacer_get_stats(const OptiFlipPacer *p, OptiFlipPacerStats *out);
int      opti_flip_pacer_is_active(const OptiFlipPacer *p);

/* Render-thread SubmitDcb / SubmitMultiDcbs callback for small AGC present DCBs */
int      opti_flip_pacer_on_submit_dcb_rt(void     *user,
                                          uint64_t  dcb_va,
                                          uint32_t  dcb_words,
                                          uint64_t *append_va_out,
                                          uint32_t *append_words_out);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_FLIP_PACER_H */
