/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Internal GPU pipeline API:
 *  - Safe PM4 command-stream walker & WAIT_REG_MEM-verified dispatch NOP skipper
 *    (adapted from windystrife/ps5-vicefx fsr4_f4_pm4.h, GPL-3.0-or-later)
 *  - 100 MHz GPU timestamp & FPS telemetry (adapted from rstat_gpu.h)
 *  - Worker-ring lock-free inline DCB injection engine (zero-alloc / zero-syscall
 *    hot render-thread hooks) built on GPL-3.0 libps5vk
 *  - Built-in upscaler backends (OFF, FSR 3.1.6, FSR 3.1.6 Sharp, FSR 3.1.6 Ultra, PSSR,
 *    Custom ML BYO-SPIR-V) and open-source Frame Generation (OFF, FSR 3.1 FG,
 *    MOTION) with Anti-Lag v3 analytical pre-input pacing
 */

#ifndef OPTI_GPU_INTERNAL_H
#define OPTI_GPU_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "core/core_internal.h"
#include "gpu/fg_lsfg4.h"
#include "gpu/vk_context.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Safe PM4 Walker & Dispatch NOP Skipper (pm4_walker.c)
 * ========================================================================= */
#define OPTI_PM4_MAX_WORDS 16384u
#define OPTI_PM4_NOP1      0xFFFF1000u

/*
 * Walks a recorded PM4 range [words, words + word_count) and classifies every
 * packet. Only returns OPTI_PM4_OK when every packet is safe and every
 * WAIT_REG_MEM (0x3C) is provably satisfied by an earlier kept CP write in
 * the same range (preventing GPU hangs if dispatches are NOP'd).
 */
void opti_pm4_walk(const uint32_t    *words,
                   size_t             word_count,
                   OptiPm4WalkReport *report_out);

/*
 * Replaces ONLY the dispatch packet headers recorded in `report` with
 * same-length Type-3 NOP headers. Strictly refuses unless verdict == OPTI_PM4_OK.
 * Returns number of dispatch packets NOP'd (0 if refused).
 */
uint32_t opti_pm4_nop_dispatches(uint32_t                *words,
                                 size_t                   word_count,
                                 const OptiPm4WalkReport *report);

/*
 * Optional shape validator: checks that dispatch grids match expected 8x8 tiles
 * for render (rw, rh) or output (ow, oh) dimensions.
 */
int opti_pm4_dispatches_match_8x8(const uint32_t          *words,
                                  size_t                   word_count,
                                  const OptiPm4WalkReport *report,
                                  uint32_t                 rw,
                                  uint32_t                 rh,
                                  uint32_t                 ow,
                                  uint32_t                 oh);

/* =========================================================================
 * 2. Real 100 MHz GPU Timestamp & FPS Telemetry (gpu_telemetry.c)
 * ========================================================================= */
#define OPTI_GPU_TS_HZ         UINT64_C(100000000) /* PS5 GPU 100 MHz timestamp clock */
#define OPTI_GPU_TS_SPAN_MAX   (OPTI_GPU_TS_HZ / 5u) /* 200 ms sanity ceiling */
#define OPTI_GPU_TELEM_HISTORY 64u

typedef struct OptiGpuFrameSample {
    uint64_t frame_id;
    uint64_t cpu_ts_ns;
    uint64_t ts_before_orig;
    uint64_t ts_before_block;
    uint64_t ts_before_rcas;
    uint64_t ts_after_block;
    uint64_t ts_after_fg;
    uint32_t generated_count;
    uint8_t  valid_orig;
    uint8_t  valid_block;
    uint8_t  valid_rcas;
    uint8_t  valid_fg;
} OptiGpuFrameSample;

typedef struct OptiGpuTelemetry {
    OptiGpuFrameSample samples[OPTI_GPU_TELEM_HISTORY];
    volatile uint32_t  write_idx;
    volatile uint32_t  count;
    OptiGpuStats       cached;
} OptiGpuTelemetry;

void opti_gpu_telem_init(OptiGpuTelemetry *t);
void opti_gpu_telem_encode_ts_packet(uint32_t dst_words[8], uint64_t gpu_dst_addr);
void opti_gpu_telem_record(OptiGpuTelemetry *t, const OptiGpuFrameSample *s);
void opti_gpu_telem_compute(const OptiGpuTelemetry *t, OptiGpuStats *out);
void opti_gpu_telem_compute_window(const OptiGpuTelemetry *t, OptiGpuStats *out, OptiRuntimeTelemetry *window);

/* =========================================================================
 * 3. Shared Upscaler UBO Layout (128 bytes / 32 dwords, shared by opti_exp,
 *    opti_fsr31_prepare, opti_fsr31_reactivity, opti_fsr31_upscale, opti_rcas,
 *    and backward-compatible with opti_ml_* reading the first 112 bytes)
 * ========================================================================= */
#define OPTI_FSR_FLAG_MV_DISPLAY_RES (1u << 0) /* 1 = MV buffer is at output/display resolution */
#define OPTI_FSR_FLAG_USE_AUTO_EXP   (1u << 1) /* 1 = apply opti_exp GPU auto-exposure */
#define OPTI_FSR_FLAG_PROFILE_SHIFT  2u        /* bits 2..3: 0=FSR3.1.6 Balanced, 1=Sharp, 2=Ultra Anti-Shimmer */
#define OPTI_FSR_FLAG_PROFILE_MASK   (3u << 2)
#define OPTI_FSR_FLAG_SOFT_RESET     (1u << 4) /* 1 = ring-gap history reset only (do NOT snap opti_exp) */
#define OPTI_FSR_FLAG_HALF_MV        (1u << 6) /* MV grid is half the render grid on each axis */
static inline int opti_half_mv_grid(int enabled, uint32_t flags, uint32_t rw, uint32_t rh,
                                    uint32_t mw, uint32_t mh) {
    return enabled && !(flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) && mw && mh &&
           rw == 2u * mw && rh == 2u * mh;
}
#define OPTI_FSR_FLAG_MV_UE5_UNORM   (1u << 5) /* 1 = decode UE5 EncodeVelocityToTexture UNORM [0,1] -> NDC */

typedef struct OptiUpscaleUbo {
    float    inv_out_w;
    float    inv_out_h;
    float    scale_x;
    float    scale_y;
    float    inv_scale_x;
    float    inv_scale_y;
    float    jitter_x;
    float    jitter_y;
    float    mv_scale_x;
    float    mv_scale_y;
    float    out_w_f;
    float    out_h_f;
    float    render_w_f;
    float    render_h_f;
    float    mv_jitter_cancel_x;
    float    mv_jitter_cancel_y;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t reset_flag;
    uint32_t render_width;
    uint32_t render_height;
    float    pre_exposure;
    float    prev_pre_exposure;
    uint32_t rcas_flags;     /* bit 0: mu-law, bit 1: preserve alpha, bit 2: rev-Z, bit 3: split bilinear, bits 8..15: split % */
    float    rcas_sharpness; /* 0.0f .. 1.0f */
    uint32_t grade_packed;   /* bits 0..9: contrast*1000, bits 10..20: vibrance*1000 */
    uint32_t build_tag;
    uint32_t exp_step_mode;  /* 0 = smooth, 1 = stepped */
    uint32_t prep_wh;        /* low16: prep_w, high16: prep_h (explicit aux image dims, DRS-safe) */
    float    reactive_scale; /* 0.0f .. 2.0f (from cfg->reactive_scale) */
    uint32_t fsr_flags;      /* OPTI_FSR_FLAG_* (mv_display_res, use_auto_exp, fsr_profile) */
    uint32_t _reserved_fsr;  /* bit 0: optional padded POST subpixel skip, bit 1: 1800p history to 4K */
} OptiUpscaleUbo;

uint32_t opti_gpu_pack_grade_word(uint8_t color_grade_enabled,
                                  float   contrast,
                                  float   saturation);
void     opti_gpu_fill_upscale_ubo_ex(OptiUpscaleUbo        *ubo,
                                      const OptiFrameInputs *inputs,
                                      const OptiConfig      *cfg,
                                      uint32_t               build_tag,
                                      uint8_t                mu_law_mode,
                                      int                    force_reset,
                                      uint32_t               prep_w,
                                      uint32_t               prep_h,
                                      uint32_t               fsr_profile,
                                      float                  prev_jitter_x,
                                      float                  prev_jitter_y,
                                      float                  prev_pre_exposure,
                                      int                    has_prev_frame);
void     opti_gpu_fill_upscale_ubo(OptiUpscaleUbo        *ubo,
                                   const OptiFrameInputs *inputs,
                                   const OptiConfig      *cfg,
                                   uint32_t               build_tag,
                                   uint8_t                mu_law_mode,
                                   int                    force_reset);

/* =========================================================================
 * 4. Anti-Lag v3 Analytical Pre-Input Pacer & FG Tier Selector (backends_fg.c)
 * ========================================================================= */
typedef struct OptiAntiLag {
    uint64_t gpu_dt_ns;
    uint64_t ren_cpu_ns;
    uint64_t ft_ewma_ns;
    uint64_t extra_margin_ns;
    uint64_t last_gpu_seq;
    uint64_t last_gpu_ns;
    uint64_t last_enter_ns;
    uint64_t last_wake_ns;
    uint64_t sleeps;
    uint64_t sleep_total_ns;
    uint64_t bubbles;
    uint8_t  slept_frame;
    uint8_t  gpu_bound_sleep;
    uint8_t  _pad[6];
} OptiAntiLag;

void     opti_antilag_init(OptiAntiLag *al);
void     opti_antilag_on_gpu_done(OptiAntiLag *al, uint64_t seq, uint64_t now_ns);
void     opti_antilag_on_flip_entry(OptiAntiLag *al,
                                    uint64_t     now_ns,
                                    uint64_t     seq_prev,
                                    uint32_t     gpu_label,
                                    uint64_t     due_flip_ns);
uint64_t opti_antilag_compute_sleep_ns(OptiAntiLag *al,
                                       uint64_t     now_ns,
                                       uint64_t     flip_seq,
                                       uint32_t     gpu_label,
                                       uint64_t     last_flip_ns,
                                       uint64_t     period_ns,
                                       int          enabled);
float    opti_fg_subframe_t(uint32_t sub_index, uint32_t multiplier);

/* =========================================================================
 * 5. Worker-Ring Inline GPU Pipeline Engine (gpu_pipeline.c)
 * ========================================================================= */
#define OPTI_GPU_RING_SLOTS        16u
#define OPTI_GPU_RECENT_KEYS       8u /* Up to 8 unique ping-pong T# keys cached across 2 parities (8/parity) */
#define OPTI_GPU_SLOT_MAX_WORDS    16384u
#define OPTI_GPU_SLOT_MAX_BARRIERS 64u /* Pre-recorded internal ps5vk barrier offsets for split-IB1 restamp */
#define OPTI_SPLICE_IB_SLOT_WORDS  16384u /* 64 KiB per ring slot for B8-safe standalone top-level IB1 */
#define OPTI_SPLICE_IB_TOTAL_BYTES ((size_t)OPTI_GPU_RING_SLOTS * (size_t)OPTI_SPLICE_IB_SLOT_WORDS * sizeof(uint32_t))
#define OPTI_GPU_TS_HEAD_WORDS  25u /* 8-word timestamp + 17-word opening barrier */
#define OPTI_GPU_TS_TAIL_WORDS  16u /* 8-word closing timestamp + 8-word EOP tail fence */

struct OptiFlipPacer;

typedef enum OptiRingSlotState {
    OPTI_SLOT_EMPTY  = 0,
    OPTI_SLOT_READY  = 1,
    OPTI_SLOT_IN_USE = 2,
    OPTI_SLOT_MISSED = 3,
    OPTI_SLOT_DONE   = 4 /* Submitted to GPU; worker MUST verify tail_fence retirement before reuse */
} OptiRingSlotState;

typedef struct OptiPipelineKey {
    OptiGfx10Desc color;
    OptiGfx10Desc depth;
    OptiGfx10Desc mv;
    OptiGfx10Desc output;
    uint32_t      render_width;
    uint32_t      render_height;
    uint32_t      output_width;
    uint32_t      output_height;
} OptiPipelineKey;

typedef struct OptiRingSlot {
    volatile int    state;
    uint64_t        seq;
    uint32_t        word_count;
    uint32_t        backend_type;
    uint32_t        build_id;
    uint32_t        cfg_hash;       /* Structural PM4-affecting config hash (RCAS/split/ts/sharp) */
    uint32_t        tail_fence;     /* Submit-order monotonic per-block GPU EOP completion fence */
    uint64_t        lru_stamp;      /* Monotonic access/build stamp for oldest-slot LRU recycling */
    int32_t         fg_gen_buf_idx; /* >= 0 if inline FG blitted into this scanout buf */
    uint8_t         has_fg_inline;  /* 1 = inline FG compute + scanout blit recorded */
    uint8_t         _pad_slot[3];
    uint32_t        barrier_count;
    uint32_t        barrier_offs[OPTI_GPU_SLOT_MAX_BARRIERS];
    OptiPipelineKey key;
    OptiUpscaleUbo  ubo;
    OptiInlineBlock block;
    uint32_t        words[OPTI_GPU_SLOT_MAX_WORDS];
} OptiRingSlot;

typedef struct OptiGpuPipeline {
    /* Published inputs from render thread -> worker (seqlock) */
    volatile uint32_t pub_seq;
    uint32_t          _pad0;
    OptiPipelineKey   pub_key;
    OptiFrameInputs   pub_inputs;
    volatile uint64_t pub_frame_index;
    OptiPipelineKey   seen_keys[OPTI_GPU_RECENT_KEYS];
    OptiFrameInputs   seen_inputs[OPTI_GPU_RECENT_KEYS];
    uint32_t          seen_count;
    uint32_t          seen_write;

    /* Lock-free render-thread safety guards */
    volatile int      paused;          /* 1 = Rest Mode / teardown pause (no GPU work) */
    volatile int      inflight;        /* Active render-thread insertion count */
    volatile int      live_ready;      /* 1 = active_backend & ring are ready */
    volatile int      reset_requested; /* 1 = force history reset on next frame */

    /* Active backends (mutated ONLY by worker while live_ready == 0 && inflight == 0) */
    const OptiBackend   *upscaler;
    void                *upscaler_state;
    uint32_t             upscaler_type;
    uint32_t             build_id;
    uint32_t             upscaler_recon;
    uint32_t             upscaler_out_w;
    uint32_t             upscaler_out_h;
    char                 loaded_ml_id[sizeof(((OptiConfig *)0)->custom_backend_id)];
    uint32_t             failed_up_type;
    uint32_t             failed_up_gen;
    uint32_t             failed_up_w;
    uint32_t             failed_up_h;
    char                 failed_up_ml_id[64];

    const OptiFgBackend *fg;
    void                *fg_state;
    uint32_t             fg_mode;
    uint32_t             fg_multiplier;
    uint32_t             fg_out_w;
    uint32_t             fg_out_h;
    uint32_t             failed_fg_mode;
    uint32_t             failed_fg_gen;
    uint32_t             failed_fg_w;
    uint32_t             failed_fg_h;

    /* 16-slot parity-aware associative pre-recorded inline PM4 block ring (8/parity) */
    OptiRingSlot      slots[OPTI_GPU_RING_SLOTS];
    volatile uint64_t ring_built_seq;
    volatile uint64_t ring_use_seq;
    volatile uint32_t next_hist_parity; /* 0 = even slots (0,2..14), 1 = odd slots (1,3..15) */
    uint32_t          par_cursor[2];    /* Sequential EMPTY cursor per parity (even={2,4..14,0}, odd={1,3..15}) */
    uint32_t          _pad_ring;
    volatile uint64_t ring_lru_clock;
    uint64_t          last_inserted_frame;
    uint32_t          history_w, history_h;
    uint8_t           guard_scale_view;

    /* Dedicated GPU-visible fence & timestamp scratch page (avoid device fence collision) */
    void             *gpu_sync_page;
    int64_t           gpu_sync_dmem_phys;
    size_t            gpu_sync_size;
    uint8_t           gpu_sync_mapped;
    uint8_t           _pad_sync[7];

    /* 16-slot GPU-mapped Indirect Buffer ring (16 x 64 KiB = 1 MiB) for sealed-DCB 5-dword splice */
    uint32_t         *splice_ib_base;
    int64_t           splice_ib_dmem_phys;
    size_t            splice_ib_size;
    uint8_t           splice_ib_mapped;
    uint8_t           _pad_splice[7];
    volatile uint64_t gpu_splice_fence_mem;
    volatile uint32_t splice_fence_counter;
    uint32_t          _pad_splice2;
    volatile uint64_t gpu_fence_mem;
    volatile uint64_t gpu_slot_fence_mem[OPTI_GPU_RING_SLOTS];
    volatile uint32_t gpu_tail_fence_mem;
    volatile uint32_t gpu_marker_mem;
    volatile uint64_t gpu_ts_orig[OPTI_GPU_RING_SLOTS];
    volatile uint64_t gpu_ts_head[OPTI_GPU_RING_SLOTS];
    volatile uint64_t gpu_ts_tail[OPTI_GPU_RING_SLOTS];
    uint64_t          last_ts_head[OPTI_GPU_RING_SLOTS];
    uint32_t          fence_counter;
    uint32_t          tail_fence_counter;
    volatile uint32_t submit_fence_counter;
    volatile uint32_t last_submitted_tail_fence;
    uint32_t          gpu_drain_timeout_ms;
    uint32_t          console_model;
    uint64_t          tsc_hz;
    volatile int      dcb_layout_bad; /* Latched fail-closed if sceAgcCbNop delta mismatches */
    volatile uint32_t stat_gpu_drain_waits;
    volatile uint32_t stat_gpu_drain_defers;
    volatile uint32_t stat_mv_valid;

    /* Optional injectable sceAgcCbNop override for host unit tests (NULL = weak PS5 symbol) */
    uint32_t *(*agc_cb_nop_fn)(void *cb, uint32_t dwords);

    /* Optional non-owning FG HDMI Flip Pacer for zero-CPU-copy scanout blit coordination */
    struct OptiFlipPacer *flip_pacer;

    /* Counters & telemetry (updated atomically on hot path, read by worker/Web UI) */
    volatile uint64_t stat_frames;
    volatile uint64_t stat_inserted;
    volatile uint64_t stat_skipped_orig;
    volatile uint64_t stat_refused_pm4;
    volatile uint64_t stat_missed_ring;
    volatile uint64_t pbz_last_timed_flip;
    volatile uint64_t stat_resets;
    volatile uint64_t stat_fg_generated;
    volatile uint64_t stat_fg_skipped_cut;
    volatile uint64_t stat_fg_flips_presented;
    volatile uint64_t stat_last_words;
    volatile uint64_t stat_real_dispatches;
    uint64_t          vram_used_bytes;
    uint64_t          upscaler_vram_bytes;
    uint64_t          fg_vram_bytes;
    uint8_t           oom_fallback;
    uint8_t           fg_oom_disabled;
    uint8_t           fg_motion_fallback_logged;
    uint8_t           half_mv;
    uint8_t           wukong_base;
    uint8_t           gta_vi_fg;
    uint8_t           keep_running_lsfg; /* Exact-title gate: keep running LSFG while >=32 MiB truly free */
    uint8_t           lsfg_keep_logged;
    uint8_t           gy26_teardown_logs;
    uint8_t           _pad1;
    volatile uint32_t active_adapter_kind;
    uint32_t          _pad_ad;
    char              last_degradation_reason[96];

    /* Optional real libps5vk context (non-owning; valid inside injected PS5 module) */
    OptiVkContext    *vk_ctx;
    OptiBackendReadiness readiness;

    /* Optional Direct Memory allocator for GPU-visible graph-pack resources */
    OptiGpuDmemOps    dmem_ops;
    uint8_t           dmem_ops_set;
    uint8_t           _pad_dmem_ops[7];

    /* Optional per-frame LSFG 4 build scratch (dynamic; existing modes keep 8K buffer) */
    uint32_t         *lsfg_tmp_words;
    uint32_t          lsfg_tmp_cap;
    uint32_t          lsfg_tmp_slot;
    uint32_t          _pad_lsfg_tmp;
    uint64_t          lsfg_built_token;
    uint64_t          lsfg_built_injected;
    uint64_t          lsfg_last_cut_seq;
    uint32_t          lsfg_last_swap_gen;
    uint32_t          lsfg_last_order_gen;
    uint32_t          lsfg_last_cfg_hash;
    uint8_t           lsfg_last_hdr;
    uint8_t           lsfg_hud_logged;
    uint8_t           lsfg_budget_cache_armed;
    uint8_t           _pad_lsfg2;
    uint32_t          lsfg_budget_cfg_gen;
    char              lsfg_status[128];

    OptiGpuTelemetry  telemetry;
    OptiAntiLag       antilag;
    volatile uint32_t cfg_seq;
    uint32_t          _pad_cfg;
    OptiConfig        active_cfg;
    OptiPipelineKey   worker_seen_keys[OPTI_GPU_RECENT_KEYS];
    OptiFrameInputs   worker_seen_inputs[OPTI_GPU_RECENT_KEYS];
    OptiPipelineKey   worker_active_keys[OPTI_GPU_RECENT_KEYS];
    OptiFrameInputs   worker_active_inputs[OPTI_GPU_RECENT_KEYS];
    uint32_t          fg_tmp_words[8192u]; /* Hoisted from opti_gpu_worker_tick stack (-32 KiB frame) */
} OptiGpuPipeline;

int  opti_gpu_pipeline_init(OptiGpuPipeline *pipe, uint32_t console_model);
int  opti_gpu_pipeline_init_ex(OptiGpuPipeline *pipe,
                               uint32_t         console_model,
                               OptiVkContext   *vk_ctx);
void opti_gpu_pipeline_set_dmem_ops(OptiGpuPipeline *pipe, const OptiGpuDmemOps *ops);
void opti_gpu_pipeline_shutdown(OptiGpuPipeline *pipe);
int  opti_gpu_pipeline_shutdown_checked(OptiGpuPipeline *pipe);
int  opti_gpu_pipeline_pause(OptiGpuPipeline *pipe);
void opti_gpu_pipeline_suspend_scanout(OptiGpuPipeline *pipe, int pause);
void opti_gpu_pipeline_resume(OptiGpuPipeline *pipe);
void opti_gpu_pipeline_request_reset(OptiGpuPipeline *pipe);

/* Background worker tick: reconciles config/budget, switches backends, builds ring slots */
static inline int opti_view_fits(const OptiGfx10Desc *d, uint32_t w, uint32_t h) {
    return d->valid && w && h && w <= opti_tsharp_width(d->words) && h <= opti_tsharp_height(d->words);
}

/* Ignore small changes in dynamic resolution. Compare against the last
 * submitted view, never an intermediate candidate from the same scene. */
static inline int opti_view_jump(uint32_t old, uint32_t cur) {
    return old && cur && (old > cur ? old - cur : cur - old) >= (old + 7u) / 8u;
}

static inline int opti_can_keep_swap_fg(const OptiGpuPipeline *p, uint32_t up,
        uint32_t fg, uint32_t mult, uint32_t w, uint32_t h) {
    return p->wukong_base && up == OPTI_UPSCALER_FSR31 && p->upscaler_type == up &&
           fg == OPTI_FG_FSR3 && p->fg_mode == fg && mult == OPTI_FG_MULT_X2 &&
           p->fg_multiplier == mult && w && h && p->fg_out_w == w && p->fg_out_h == h;
}

int  opti_gpu_worker_tick(OptiGpuPipeline        *pipe,
                          const OptiConfig       *desired_cfg,
                          const OptiDmemSnapshot *dmem);

/*
 * HOT RENDER-THREAD CALLBACKS (plug directly into OptiAdapterContext):
 * STRICTLY lock-free, zero-allocation, zero-syscall, zero-blocking!
 */
void opti_gpu_on_frame_before(void *user, const OptiFrameInputs *inputs);
int  opti_gpu_on_frame_after(void *user, OptiFrameInputs *inputs);

void opti_gpu_pipeline_get_stats(const OptiGpuPipeline *pipe, OptiGpuStats *out);
void opti_gpu_pipeline_get_stats_window(const OptiGpuPipeline *pipe, OptiGpuStats *out, OptiRuntimeTelemetry *window);
void opti_gpu_pipeline_get_readiness(const OptiGpuPipeline *pipe, OptiBackendReadiness *out);

/* Stage 3 & 4 shared GPU sync label/tail-fence, Flip Pacer hookup, and inline FG builder */
typedef uint32_t *(*OptiAgcCbNopFn)(void *cb, uint32_t dwords);
uint64_t opti_gpu_pipeline_sync_label_va(const OptiGpuPipeline *pipe);
uint64_t opti_gpu_pipeline_sync_tail_fence_va(const OptiGpuPipeline *pipe);
uint64_t opti_gpu_pipeline_tsc_hz(const OptiGpuPipeline *pipe);
void     opti_gpu_pipeline_set_agc_nop_fn(OptiGpuPipeline *pipe, OptiAgcCbNopFn fn);
void     opti_gpu_pipeline_set_fg_flips_presented(OptiGpuPipeline *pipe, uint64_t count);
void     opti_gpu_pipeline_attach_flip_pacer(OptiGpuPipeline *pipe, struct OptiFlipPacer *pacer);
void     opti_gpu_pipeline_set_adapter_kind(OptiGpuPipeline *pipe, uint32_t adapter_kind);
int      opti_gpu_pipeline_drain_gpu(OptiGpuPipeline *pipe, uint32_t timeout_ms);

/* 32-byte (8-dword) packed push constant layout matching third_party/shaders/opti_fg_motion.comp */
typedef struct OptiFgMotionPushConst {
    uint32_t out_wh;     /* low16: out_w, high16: out_h */
    uint32_t mv_wh;      /* low16: mv_w,  high16: mv_h  */
    uint32_t dep_wh;     /* low16: dep_w, high16: dep_h */
    uint32_t flags;      /* bit0:hud, bit1:cut, bit2:inv_z, bit3:hdr_pq, bit4:has_depth, bit5:has_mv, bit6:x3, bit7:of_mode */
    float    t;
    float    mv_scale_x;
    float    mv_scale_y;
    uint32_t _pad;
} OptiFgMotionPushConst;

/* 5-level bidirectional standalone Optical Flow pyramid + L0_fine refinement geometry:
 * luma: 960x540 -> 480x270 -> 240x135 -> 120x68 -> 60x34 R8UI;
 * flow (fwd & bwd): 15x9 -> 30x17 -> 60x34 -> 120x68 -> 240x135 (+ fwd L0_fine 480x270) RGBA16F
 * (.rg = flow, .b = SAD confidence, .a = 2.0 on global MC-SCD else edge mask [0, 1]) */
#define OPTI_FG_OF_LEVELS      5u
#define OPTI_FG_OF_LUMA_W      960u
#define OPTI_FG_OF_LUMA_H      540u
#define OPTI_FG_OF_FLOW_W      480u
#define OPTI_FG_OF_FLOW_H      270u
#define OPTI_FG_OF_FLOW_FMT    ((uint32_t)OPTI_VK_FMT_RGBA16F)
#define OPTI_FG_OF_DESC_SETS   34u /* 2 luma + 8 down + 10 search + 10 filter + 1 fine + 1 filt + 1 mot_of + 1 fsr3_interp */
#define OPTI_FG_OF_BARRIERS    17u /* Compute barriers inside fg_record_of_pyramid_vk */

typedef struct OptiFgOfPyramidInfo {
    uint32_t levels;
    uint32_t luma_w[OPTI_FG_OF_LEVELS];
    uint32_t luma_h[OPTI_FG_OF_LEVELS];
    uint32_t flow_w[OPTI_FG_OF_LEVELS];
    uint32_t flow_h[OPTI_FG_OF_LEVELS];
    uint32_t fine_flow_w;       /* 480 (L0_fine & filtered finest flow) */
    uint32_t fine_flow_h;       /* 270 */
    uint32_t flow_format;       /* OPTI_VK_FMT_RGBA16F (.rg=flow, .b=conf, .a=cut/edge) */
    uint32_t flow_bytes_per_px; /* 8 bytes for RGBA16F */
    uint32_t of_desc_sets;
    uint32_t of_barriers;
    uint32_t of_dispatches;
    uint64_t total_vram_bytes;
} OptiFgOfPyramidInfo;

void     opti_gpu_fg_get_of_pyramid_info(OptiFgOfPyramidInfo *out);
void     opti_gpu_fg_apply_of_motion_pc(OptiFgMotionPushConst *pc);
void     opti_gpu_fg_apply_fsr3_interp_pc(OptiFgMotionPushConst *pc);
void     opti_gpu_fg_build_motion_pc(OptiFgMotionPushConst *pc_out,
                                     const OptiFrameInputs *inputs,
                                     const OptiConfig      *cfg,
                                     uint32_t               out_w,
                                     uint32_t               out_h,
                                     uint32_t               fallback_w,
                                     uint32_t               fallback_h,
                                     uint8_t                hdr_pq,
                                     uint32_t               sub_index,
                                     uint32_t               sub_count,
                                     int                    allow_cut_reset);
uint32_t opti_gpu_fg_compute_cfg_hash(const OptiFrameInputs *inputs,
                                      const OptiConfig      *cfg,
                                      uint8_t                swap_hdr);

/* Records inline open-source FG compute + direct GPU-to-scanout blit (zero CPU copy) */
uint32_t opti_gpu_fg_prepare_inline_block(void                  *fg_state,
                                          const OptiFrameInputs *inputs,
                                          const OptiConfig      *cfg,
                                          uint32_t               ring_slot,
                                          const OptiGfx10Desc   *scanout_desc,
                                          uint32_t               scanout_w,
                                          uint32_t               scanout_h,
                                          uint8_t                scanout_hdr,
                                          uint64_t               marker_va,
                                          uint32_t               marker_val,
                                          uint32_t              *dst_words,
                                          uint32_t               max_words);

/* Records post-tonemap+HUD swapchain-native FG compute block directly on game swapchain pair,
 * optionally including a 1:1 GPU copy of cur_swap -> out_real_desc (eliminates game_buf race!) */
uint32_t opti_gpu_fg_prepare_swapchain_block_ex(void                  *fg_state,
                                                const OptiFrameInputs *inputs,
                                                const OptiConfig      *cfg,
                                                uint32_t               slot_idx,
                                                const OptiGfx10Desc   *prev_swap_desc,
                                                const OptiGfx10Desc   *cur_swap_desc,
                                                const OptiGfx10Desc   *out_scanout_desc0,
                                                const OptiGfx10Desc   *out_scanout_desc1,
                                                const OptiGfx10Desc   *out_real_desc,
                                                uint32_t               swap_w,
                                                uint32_t               swap_h,
                                                uint8_t                swap_hdr,
                                                uint64_t               marker_va,
                                                uint32_t               marker_val,
                                                uint32_t              *dst_words,
                                                uint32_t               max_words);
uint32_t opti_gpu_fg_prepare_swapchain_block_ex2(void                  *fg_state,
                                                 const OptiFrameInputs *inputs,
                                                 const OptiConfig      *cfg,
                                                 uint32_t               slot_idx,
                                                 const OptiGfx10Desc   *prev_swap_desc,
                                                 const OptiGfx10Desc   *cur_swap_desc,
                                                 const OptiGfx10Desc   *out_scanout_desc0,
                                                 const OptiGfx10Desc   *out_scanout_desc1,
                                                 const OptiGfx10Desc   *out_real_desc,
                                                 uint32_t               swap_w,
                                                 uint32_t               swap_h,
                                                 uint8_t                swap_hdr,
                                                 uint64_t               marker_va,
                                                 uint32_t               marker_val,
                                                 uint32_t              *dst_words,
                                                 uint32_t               max_words,
                                                 uint32_t              *adds_out);
int      opti_gpu_fg_lsfg_begin_frame(void *fg_state, uint64_t token, int restart,
                                      uint8_t swap_hdr, uint32_t multiplier);
void     opti_gpu_fg_lsfg_abort_frame(void *fg_state);
void     opti_gpu_fg_status_text(const void *state, char *buf, size_t cap);
int      opti_gpu_fg_is_lsfg(const void *state);
uint64_t opti_gpu_fg_lsfg_alloc_bytes(const void *state);
int      opti_gpu_fg_lsfg_pack_info(const void *state, uint32_t *w, uint32_t *h,
                                    uint32_t *flow_scale);
#ifndef __PROSPERO__
int      opti_gpu_fg_lsfg_test_load(void *fg_state,
                                    const void *data, size_t len,
                                    const uint8_t *allowed_hash,
                                    uint32_t frame_w, uint32_t frame_h,
                                    uint64_t work_reserve,
                                    uint8_t *fixed_buf, uint64_t fixed_cap,
                                    uint8_t *work_buf, uint64_t work_cap);
void     opti_gpu_fg_lsfg_test_stats(const void *fg_state,
                                     uint64_t *steps, uint64_t *restarts);
int      opti_gpu_fg_test_keep_src_dcc(const void *fg_state);
int      opti_gpu_fg_test_lsfg_desc_image(const OptiGfx10Desc *d,
                                          uint32_t w, uint32_t h, uint8_t swap_hdr,
                                          uint8_t keep_dcc, uint32_t out_words[8],
                                          uint64_t *address_out);
#endif

uint32_t opti_gpu_fg_prepare_swapchain_block(void                  *fg_state,
                                             const OptiFrameInputs *inputs,
                                             const OptiConfig      *cfg,
                                             uint32_t               slot_idx,
                                             const OptiGfx10Desc   *prev_swap_desc,
                                             const OptiGfx10Desc   *cur_swap_desc,
                                             const OptiGfx10Desc   *out_scanout_desc0,
                                             const OptiGfx10Desc   *out_scanout_desc1,
                                             uint32_t               swap_w,
                                             uint32_t               swap_h,
                                             uint8_t                swap_hdr,
                                             uint64_t               marker_va,
                                             uint32_t               marker_val,
                                             uint32_t              *dst_words,
                                             uint32_t               max_words);

/* Real libps5vk backend inspection & Custom ML v2 manifest helpers */
typedef struct OptiCustomMlInfo {
    uint8_t  loaded;
    uint8_t  fp16_active;
    uint8_t  manifest_version;
    uint8_t  _pad;
    uint32_t step_count;
    uint32_t vram_mib;
    char     detail[48];
} OptiCustomMlInfo;

int      opti_gpu_embedded_shaders_ready(void);
int      opti_gpu_fg_shaders_ready(void);
int      opti_gpu_upscaler_is_real_vk(const void *state);
int      opti_gpu_upscaler_has_ml_pack(const void *state);
void     opti_gpu_upscaler_get_ml_info(const void *state, OptiCustomMlInfo *out);
int opti_gpu_recon_accepts_input(const void *state, const OptiFrameInputs *inputs);
int opti_gpu_fsr4i8_exp_pass_needed(const OptiConfig *cfg);
uint64_t opti_gpu_upscaler_real_dispatches(const void *state);
int      opti_gpu_upscaler_slot_can_patch_t(const void *state,
                                            uint32_t    ring_slot,
                                            uint8_t     has_depth,
                                            uint8_t     has_mv);
int      opti_gpu_upscaler_patch_slot_t_rt(void                  *state,
                                           uint32_t               ring_slot,
                                           const OptiFrameInputs *inputs);
int      opti_gpu_upscaler_read_slot_t_words(const void *state,
                                             uint32_t    ring_slot,
                                             uint32_t    role,
                                             uint32_t    out_words[8]);
#ifndef __PROSPERO__
void     opti_gpu_upscaler_set_host_tpatch_mode(void *state, int mode);
#endif
int      opti_gpu_fg_is_real_vk(const void *state);
int      opti_gpu_fg_is_of_active(const void *state);
uint64_t opti_gpu_fg_real_dispatches(const void *state);
uint32_t opti_gpu_fg_active_raw_views(const void *state);
uint32_t opti_gpu_fg_peak_raw_views(const void *state);

int      opti_ml_parse_manifest_str(const char *text, OptiMlManifestV2 *out);
int      opti_ml_parse_manifest_file(const char *path, OptiMlManifestV2 *out);
uint64_t opti_ml_estimate_pack_vram_bytes(const char *base_dir,
                                          const char *pack_id,
                                          uint32_t    output_w,
                                          uint32_t    output_h);

/* Built-in backend descriptors (registered by opti_backend_register_builtins) */
extern const OptiBackend   g_opti_backend_off;
extern const OptiBackend   g_opti_backend_fsr31;
extern const OptiBackend   g_opti_backend_fsr31_sharp;
extern const OptiBackend   g_opti_backend_fsr4_full;
extern const OptiBackend   g_opti_backend_pssr;
extern const OptiBackend   g_opti_backend_custom_ml;

extern const OptiFgBackend g_opti_fg_off;
extern const OptiFgBackend g_opti_fg_fsr3;
extern const OptiFgBackend g_opti_fg_motion;
extern const OptiFgBackend g_opti_fg_lsfg;

#ifdef __cplusplus
}
#endif

#endif /* OPTI_GPU_INTERNAL_H */
