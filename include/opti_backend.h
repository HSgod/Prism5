/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Backend-agnostic GPU upscaler interface (OptiBackend vtable), RCAS
 * sharpening contract, GPU timing/telemetry structures, and safe PM4
 * dispatch-skipper validation types.
 *
 * Designed so OFF/Passthrough, AMD FSR 3.1.6, FSR 3.1.6 Sharp, FSR 3.1.6 Ultra,
 * Sony PSSR (PS5 Pro), and future pluggable BYO-SPIR-V ML backends
 * (e.g., XeSS DP4a compute shaders) plug in cleanly without core changes.
 */

#ifndef OPTI_BACKEND_H
#define OPTI_BACKEND_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Backend Capability Flags
 * ========================================================================= */
typedef enum OptiBackendCaps {
    OPTI_CAP_NONE          = 0u,
    OPTI_CAP_REQUIRES_MV   = (1u << 0),
    OPTI_CAP_REQUIRES_DEPTH= (1u << 1),
    OPTI_CAP_USES_REACTIVE = (1u << 2),
    OPTI_CAP_PS5_PRO_ONLY  = (1u << 3),
    OPTI_CAP_SUPPORTS_HDR  = (1u << 4),
    OPTI_CAP_SUPPORTS_RCAS = (1u << 5),
    OPTI_CAP_INLINE_PM4    = (1u << 6), /* Emits inline PM4 block via ps5vk_ps5_build_inline */
    OPTI_CAP_BYO_SPIRV     = (1u << 7), /* Loads user-provided SPIR-V compute shaders */
    OPTI_CAP_BASE_PS5_SAFE = (1u << 8), /* Fits within Base PS5 VRAM budget with -1 GiB diet */
    OPTI_CAP_REAL_COMPUTE  = (1u << 9), /* Executes compiled SPIR-V compute on libps5vk */
    OPTI_CAP_SUPPORTS_FP16 = (1u << 10) /* Supports Vulkan FP16 16-bit storage / arithmetic */
} OptiBackendCaps;

/* =========================================================================
 * Backend Initialization Parameters & RCAS Controls
 * ========================================================================= */
typedef struct OptiBackendInitParams {
    uint32_t    render_width;
    uint32_t    render_height;
    uint32_t    output_width;
    uint32_t    output_height;
    uint32_t    console_model;     /* OptiConsoleModel */
    uint64_t    vram_budget_bytes; /* Hard VRAM ceiling after -1 GiB diet / headroom check */
    uint8_t     hdr_enabled;
    uint8_t     preserve_alpha;
    uint8_t     gta_vi_fg;
    uint8_t     keep_src_dcc;      /* GY title only: preserve T# words 6/7 */
    uint8_t     reconstruct_1800;
    uint8_t     half_mv;
    uint8_t     _pad[2];
    const char *custom_shader_dir; /* Optional directory for BYO-SPIR-V ML packs */
    const char *custom_backend_id; /* Optional backend identifier */
    void       *vk_ctx;            /* Opaque libps5vk device/context (NULL in host tests) */
    uint64_t    sync_fence_va;     /* GPU-mapped fence VA in Direct Memory sync page */
    uint64_t    sync_ts_va;        /* GPU-mapped timestamp VA in Direct Memory sync page */
    uint8_t     ps5vk_linked;      /* 1 = real libps5vk driver active (OPTI_HAVE_PS5VK=1) */
    uint8_t     _pad_vk[7];
    const void *dmem_ops;          /* Optional OptiGpuDmemOps for graph-pack work memory */
} OptiBackendInitParams;

typedef struct OptiBackendReadiness {
    uint8_t  ps5vk_linked;       /* 1 = real libps5vk Vulkan/PM4 driver linked & ready */
    uint8_t  fsr3_ready;         /* 1 = AMD FSR 3.1 compute pipelines ready */
    uint8_t  fsr31_sharp_ready;  /* 1 = FSR 3.1.6 Sharp (or BYO ML) compute chain ready */
    uint8_t  fsr4_full_ready;    /* 1 = FSR 3.1.6 Ultra (or BYO FSR 4 INT8) compute chain ready */
    uint8_t  fg_ready;           /* 1 = open-source FG (FSR3 FG / MOTION) pipelines ready */
    uint8_t  custom_ml_loaded;   /* 1 = Custom ML pack (v1 or v2) loaded & ready */
    uint8_t  custom_ml_fp16;     /* 1 = Vulkan FP16 storage/arith active on device */
    uint8_t  _pad;
    uint32_t custom_ml_steps;    /* Active Custom ML graph step count */
    uint32_t custom_ml_vram_mib; /* Custom ML estimated/allocated VRAM in MiB */
    uint64_t real_dispatches;    /* Count of real libps5vk inline PM4 compute dispatches */
    char     custom_ml_detail[48]; /* Human-readable Custom ML status or fail-closed reason */
} OptiBackendReadiness;

typedef struct OptiRcasParams {
    uint8_t enabled;
    uint8_t color_grade_enabled;
    uint8_t hdr_enabled;
    uint8_t _pad;
    float   sharpness;  /* 0.0f .. 1.0f */
    float   contrast;   /* 0.5f .. 1.5f */
    float   saturation; /* 0.5f .. 1.5f */
} OptiRcasParams;

/* =========================================================================
 * Pre-Recorded Inline PM4 Command Block (Worker -> Lock-Free Render Thread)
 * ========================================================================= */
typedef struct OptiInlineBlock {
    const uint32_t *words;      /* Pre-recorded PM4 words from ps5vk_ps5_build_inline */
    uint32_t        word_count; /* Number of 32-bit PM4 words */
    uint32_t        ring_slot;  /* Ring index [0..N-1] */
    void           *ubo_mapped; /* CPU-mapped UBO for zero-syscall render-thread update */
    uint32_t        ubo_bytes;
    uint32_t        _pad;
    uint64_t        fence_value;/* Dedicated in-stream fence value for this block */
} OptiInlineBlock;

/* =========================================================================
 * GPU Telemetry & Performance Counters
 * ========================================================================= */
typedef struct OptiGpuStats {
    float    real_fps;
    float    generated_fps;
    float    total_fps;
    float    frame_time_ms;
    float    upscaler_gpu_ms;
    float    original_upscaler_gpu_ms;
    float    rcas_gpu_ms;
    float    fg_gpu_ms;
    uint64_t frames_processed;
    uint64_t frames_generated;        /* Interpolated frames emitted by FG pass */
    uint64_t frames_fg_skipped_cut;   /* Real frames held on camera cut / menu */
    uint64_t frames_skipped_original; /* Frames where game upscaler dispatches were safely NOP'd */
    uint64_t frames_refused_pm4;      /* Frames where PM4 safety rule kept original upscaler */
    uint64_t frames_missed_ring;      /* Frames where worker block was not yet ready */
    uint64_t history_resets;          /* Temporal history resets (cuts/resizes) */
    uint64_t vram_used_bytes;         /* Current Direct Memory / VRAM held by active backend */
    uint64_t pm4_words_last_block;    /* Size of last injected inline PM4 block */
    uint64_t pm4_blocks_inserted;     /* Total inline PM4 blocks copied into game DCB */
    uint64_t real_dispatches;         /* Real libps5vk GPU compute dispatches emitted */
    uint64_t fg_flips_presented;      /* Generated frames presented on HDMI by Flip Pacer */
} OptiGpuStats;

/* =========================================================================
 * PM4 Walker & WAIT_REG_MEM Safety Verdict Types (adapted from fsr4_f4_pm4.h)
 * ========================================================================= */
typedef enum OptiPm4Verdict {
    OPTI_PM4_OK       = 0, /* Safe to NOP dispatch packets in this DCB range */
    OPTI_PM4_LONG     = 1, /* Empty or exceeds walker maximum word limit */
    OPTI_PM4_BROKEN   = 2, /* Malformed packet header or truncated packet */
    OPTI_PM4_REFUSED  = 3, /* Contains unsafe opcode or unsatisfied WAIT_REG_MEM */
    OPTI_PM4_NODISP   = 4, /* No dispatch packets found to skip */
    OPTI_PM4_MANYDISP = 5  /* Exceeds max tracked dispatches */
} OptiPm4Verdict;

#define OPTI_PM4_MAX_DISPATCHES 16u

typedef struct OptiPm4WalkReport {
    uint32_t verdict; /* OptiPm4Verdict */
    uint32_t words_walked;
    uint32_t packet_count;
    uint32_t dispatch_count;
    uint32_t dispatch_offsets[OPTI_PM4_MAX_DISPATCHES];
    uint32_t dispatch_sizes[OPTI_PM4_MAX_DISPATCHES];
    uint32_t wait_count;
    uint32_t refused_opcode;
    uint32_t refused_at_word;
} OptiPm4WalkReport;

/* =========================================================================
 * Backend-Agnostic Upscaler Interface (OptiBackend vtable)
 * ========================================================================= */
typedef struct OptiBackend {
    uint32_t    type;         /* OptiUpscalerType */
    const char *id;           /* Machine id: "off", "fsr31", "fsr31_sharp", "fsr4_full", "pssr", "custom_ml" */
    const char *display_name; /* Human-readable label for Web UI & logs */
    uint32_t    caps;         /* Bitmask of OptiBackendCaps */

    /* Returns estimated VRAM footprint in bytes (checked against budget before init). */
    uint64_t (*estimate_vram_bytes)(const OptiBackendInitParams *params);

    /* Allocates GPU resources & compiles pipelines (called on worker thread ONLY). */
    int  (*init)(void **state_out, const OptiBackendInitParams *params);

    /* Frees all GPU resources cleanly after GPU drain (worker thread ONLY). */
    void (*shutdown)(void *state);

    /*
     * Worker thread: binds raw 8-dword T# views via ps5vk_ps5_set_raw_view and
     * pre-records the inline PM4 command block via ps5vk_ps5_build_inline.
     */
    int  (*prepare_block)(void                  *state,
                          const OptiFrameInputs *inputs,
                          const OptiConfig      *cfg,
                          OptiInlineBlock       *out_block);

    /*
     * Render thread (HOT PATH): MUST be strictly lock-free, zero-alloc, zero-syscall!
     * Updates per-frame constants (jitter, exposure, reset, RCAS params) in block->ubo_mapped.
     */
    int  (*update_ubo_render_thread)(void                  *state,
                                     OptiInlineBlock       *block,
                                     const OptiFrameInputs *inputs,
                                     const OptiConfig      *cfg);

    /* Optional: configure integrated RCAS sharpening & color grade pass. */
    int  (*apply_rcas)(void *state, const OptiRcasParams *rcas);

    /* Populate latest GPU timing and counter telemetry (non-blocking). */
    void (*get_stats)(const void *state, OptiGpuStats *out_stats);

    /* Rest-mode suspend / game-close safety hooks: drain fences & quiesce GPU. */
    void (*on_pause)(void *state);
    void (*on_resume)(void *state);
} OptiBackend;

/* =========================================================================
 * PS5 VideoOut Scanout Buffer ABI (matches libSceVideoOut & ps5vk_wsi.c)
 * ========================================================================= */
#define OPTI_VIDEO_OUT_ATTR_BYTES  80u
#define OPTI_VIDEO_OUT_FMT_SDR     UINT64_C(0x8000000000000000) /* 8-bit SDR (BGRA8/RGBA8) */
#define OPTI_VIDEO_OUT_FMT_HDR10   UINT64_C(0x8100000000000000) /* 10-bit HDR (A2B10G10R10) */
#define OPTI_VIDEO_OUT_TILING_TILE 0u                           /* 64KB_R_X tiled scanout */
#define OPTI_VIDEO_OUT_TILING_LIN  1u                           /* Linear scanout */
#define OPTI_VIDEO_OUT_BUSY        ((int32_t)0x80290009)

typedef struct OptiVideoOutBuffer {
    void *data;      /* Direct Memory VA (2 MiB / 128 KiB aligned, prot=0x33, type=12) */
    void *metadata;  /* Optional DCC/meta pointer (0 or mirrored from game buffer 0) */
    void *reserved0; /* 0 */
    void *reserved1; /* 0 */
} OptiVideoOutBuffer;

/* =========================================================================
 * Built-In Open-Source Frame Generation Interface (FSR 3.1 FG / MOTION)
 * Pure open-source (MIT AMD FSR 3.1 + GPL-3.0 ps5-mvfg MOTION); ZERO Lossless.dll.
 * ========================================================================= */
typedef struct OptiFgBackend {
    uint32_t    mode;           /* OptiFgMode */
    const char *id;             /* "off", "fsr3_fg", "motion" */
    const char *display_name;
    uint32_t    max_multiplier; /* 2 for MOTION, 3 for FSR3 FG */
    uint32_t    caps;           /* OptiBackendCaps */

    uint64_t (*estimate_vram_bytes)(const OptiBackendInitParams *params);
    int      (*init)(void **state_out, const OptiBackendInitParams *params);
    void     (*shutdown)(void *state);

    /*
     * Produces interpolated frame sub_index in [1 .. multiplier-1] using the
     * same Color/Depth/MV descriptors + sceVideoOut flip pacing.
     */
    int      (*generate_frame)(void                  *state,
                               const OptiFrameInputs *inputs,
                               const OptiConfig      *cfg,
                               uint32_t               sub_index,
                               uint32_t               multiplier);

    void     (*on_pause)(void *state);
    void     (*on_resume)(void *state);
} OptiFgBackend;

/* =========================================================================
 * Custom ML v2 (manifest_version = 2) BYO Vulkan Compute Graph Contract
 *
 * 100% GPL-3.0-clean BYO neural upscaler runner supporting reusable SPIR-V
 * compute kernels (both embedded "builtin:<name>" and disk "<file>.spv"),
 * up to 128 ordered graph steps, packed-FP16 weights SSBO (up to 32 MiB),
 * ping-pong scratch SSBOs, and per-step 128-byte push constants.
 * Zero proprietary NVIDIA binaries, headers, or weights are bundled.
 * ========================================================================= */
#define OPTI_ML_MANIFEST_V1       1u
#define OPTI_ML_MANIFEST_V2       2u
#define OPTI_ML_MAX_KERNELS       16u
#define OPTI_ML_MAX_STEPS         128u
#define OPTI_ML_MAX_WEIGHTS       8u
#define OPTI_ML_MAX_WEIGHT_BYTES  (32u << 20) /* 32 MiB unified FP16 weights cap */
#define OPTI_ML_MAX_SCRATCH_BYTES (128u << 20)
#define OPTI_ML_PUSH_MAX_BYTES    128u
#define OPTI_ML_PUSH_MAX_WORDS    32u
#define OPTI_ML_OFFSET_NONE       0xFFFFFFFFu
#define OPTI_ML_ARCH_TAG_LEN      24u
#define OPTI_ML_TOKEN_LEN         64u

/* Standard Custom ML v2 descriptor bindings (strict superset of v1 bindings 0..7) */
#define OPTI_ML_BIND_COLOR        0u  /* SAMPLED_IMAGE  : game render color */
#define OPTI_ML_BIND_DEPTH        1u  /* SAMPLED_IMAGE  : game render depth */
#define OPTI_ML_BIND_MV           2u  /* SAMPLED_IMAGE  : game motion vectors */
#define OPTI_ML_BIND_HIST_PREV    3u  /* SAMPLED_IMAGE  : previous temporal history */
#define OPTI_ML_BIND_OUTPUT       4u  /* STORAGE_IMAGE  : upscaled output target */
#define OPTI_ML_BIND_UBO          5u  /* UNIFORM_BUFFER : per-slot OptiUpscaleUbo */
#define OPTI_ML_BIND_SCRATCH_A    6u  /* STORAGE_BUFFER : ping-pong scratch A (packed FP16x2) */
#define OPTI_ML_BIND_WEIGHTS      7u  /* STORAGE_BUFFER : unified weights SSBO (packed FP16x2) */
#define OPTI_ML_BIND_SCRATCH_B    8u  /* STORAGE_BUFFER : ping-pong scratch B (packed FP16x2) */
#define OPTI_ML_BIND_HIST_CUR     9u  /* STORAGE_IMAGE  : current temporal history write-back */
#define OPTI_ML_BIND_EXPOSURE     10u /* SAMPLED_IMAGE  : 4x1 R32F auto-exposure state */
#define OPTI_ML_BIND_SAMPLER      11u /* SAMPLER        : linear clamp-to-edge sampler */
#define OPTI_ML_V2_BINDING_COUNT  12u

typedef enum OptiMlGridBasis {
    OPTI_ML_GRID_RENDER = 0u, /* Grid derived from render_width / render_height */
    OPTI_ML_GRID_OUTPUT = 1u, /* Grid derived from output_width / output_height */
    OPTI_ML_GRID_FIXED  = 2u  /* Fixed workgroup counts in tile_x, tile_y, gz */
} OptiMlGridBasis;

typedef enum OptiMlStepFlags {
    OPTI_ML_FLAG_NONE         = 0u,
    OPTI_ML_FLAG_ACT_RELU     = (1u << 0),  /* ReLU activation */
    OPTI_ML_FLAG_ACT_SILU     = (1u << 1),  /* SiLU / Swish activation */
    OPTI_ML_FLAG_ACT_GELU     = (1u << 2),  /* GELU activation (Transformer FFN) */
    OPTI_ML_FLAG_HAS_SKIP     = (1u << 3),  /* Add residual skip tensor at skip_off */
    OPTI_ML_FLAG_STRIDE2      = (1u << 4),  /* Downsample 2x stride in 3x3 spatial conv */
    OPTI_ML_FLAG_UPSAMPLE2X   = (1u << 5),  /* Bilinear 2x upsample before 3x3 conv */
    OPTI_ML_FLAG_SRC_IMAGE    = (1u << 6),  /* Read raw Color/Depth/MV/Hist images as input */
    OPTI_ML_FLAG_DST_OUTPUT   = (1u << 7),  /* Write final Output & Hist_Cur storage images */
    OPTI_ML_FLAG_SWAP_SCRATCH = (1u << 8),  /* Read scratch_b -> write scratch_a (0: a -> b) */
    OPTI_ML_FLAG_HEADS_4      = (1u << 9),  /* Swin attention 4 heads (default 2 heads) */
    OPTI_ML_FLAG_HEADS_8      = (1u << 10), /* Swin attention 8 heads */
    OPTI_ML_FLAG_SHIFT_WIN    = (1u << 11)  /* Shifted 8x8 Swin window (+4, +4) */
} OptiMlStepFlags;

/*
 * Standard 64-byte (16 uint32 words) step push-constant ABI shared by
 * backends_upscale.c, pack_dlss_byo.py, and all opti_ml_*.comp shaders.
 * All tensor/weight offsets are in uint32 (packed FP16x2 = 4-byte) word units.
 */
typedef struct OptiMlStepPush {
    uint32_t w_off;    /* [0]  Weight offset in weights SSBO (uint32 word units) */
    uint32_t b_off;    /* [1]  Bias offset in weights SSBO (OPTI_ML_OFFSET_NONE = none) */
    uint32_t src_off;  /* [2]  Input tensor offset in source scratch SSBO */
    uint32_t dst_off;  /* [3]  Output tensor offset in destination scratch SSBO */
    uint32_t skip_off; /* [4]  Residual skip tensor offset (OPTI_ML_OFFSET_NONE = none) */
    uint32_t c_in;     /* [5]  Input channel count */
    uint32_t c_out;    /* [6]  Output channel count */
    uint32_t flags;    /* [7]  Bitmask of OptiMlStepFlags */
    uint32_t width;    /* [8]  Active tensor width (runtime filled from basis / div_x) */
    uint32_t height;   /* [9]  Active tensor height (runtime filled from basis / div_y) */
    uint32_t out_w;    /* [10] Upscaler output width (runtime filled) */
    uint32_t out_h;    /* [11] Upscaler output height (runtime filled) */
    uint32_t param0;   /* [12] Optional kernel parameter 0 */
    uint32_t param1;   /* [13] Optional kernel parameter 1 */
    uint32_t param2;   /* [14] Optional kernel parameter 2 */
    uint32_t param3;   /* [15] Optional kernel parameter 3 */
} OptiMlStepPush;

typedef struct OptiMlStepDesc {
    uint32_t kernel_idx;                        /* Index into kernels [0..kernel_count-1] */
    uint32_t grid_basis;                        /* OptiMlGridBasis */
    uint32_t div_x;                             /* Spatial X divisor (0 treated as 1) */
    uint32_t div_y;                             /* Spatial Y divisor (0 treated as 1) */
    uint32_t tile_x;                            /* Workgroup tile X (or fixed gx if FIXED) */
    uint32_t tile_y;                            /* Workgroup tile Y (or fixed gy if FIXED) */
    uint32_t gz;                                /* Dispatch Z workgroups (0 treated as 1) */
    uint32_t push_bytes;                        /* Valid payload bytes in push_data (<= 128) */
    uint32_t push_data[OPTI_ML_PUSH_MAX_WORDS]; /* Push-constant payload (OptiMlStepPush in [0..15]) */
} OptiMlStepDesc;

typedef struct OptiMlManifestV2 {
    uint32_t manifest_version;                 /* 1 = legacy passN, 2 = graph kernelN + stepN */
    char     arch_tag[OPTI_ML_ARCH_TAG_LEN];   /* e.g. "cnn_e", "swin_k", "custom" */
    uint8_t  require_fp16;                     /* 1 = fail closed if device lacks FP16 */
    uint8_t  _pad0[3];
    uint64_t scratch_bytes;                    /* Size in bytes per ping-pong scratch SSBO */
    uint32_t extra_history_count;              /* Extra RGBA16F history targets beyond 2 */
    uint32_t kernel_count;                     /* Unique SPIR-V kernels (<= OPTI_ML_MAX_KERNELS) */
    uint32_t step_count;                       /* Ordered graph steps (<= OPTI_ML_MAX_STEPS) */
    uint32_t weight_count;                     /* Weight SSBO files (<= OPTI_ML_MAX_WEIGHTS) */
    char     kernel_files[OPTI_ML_MAX_KERNELS][OPTI_ML_TOKEN_LEN];
    char     weight_files[OPTI_ML_MAX_WEIGHTS][OPTI_ML_TOKEN_LEN];
    OptiMlStepDesc steps[OPTI_ML_MAX_STEPS];
} OptiMlManifestV2;

static inline const char *opti_ml_grid_basis_name(uint32_t basis) {
    switch (basis) {
        case OPTI_ML_GRID_RENDER: return "render";
        case OPTI_ML_GRID_OUTPUT: return "output";
        case OPTI_ML_GRID_FIXED:  return "fixed";
        default:                  return "output";
    }
}

static inline void opti_ml_manifest_init(OptiMlManifestV2 *m) {
    if (!m) {
        return;
    }
    memset(m, 0, sizeof(*m));
    m->manifest_version = OPTI_ML_MANIFEST_V1;
    memcpy(m->arch_tag, "custom", 7u);
}

static inline void opti_ml_step_compute_grid(const OptiMlStepDesc *step,
                                             uint32_t              render_w,
                                             uint32_t              render_h,
                                             uint32_t              output_w,
                                             uint32_t              output_h,
                                             uint32_t             *gx_out,
                                             uint32_t             *gy_out,
                                             uint32_t             *gz_out,
                                             uint32_t             *active_w_out,
                                             uint32_t             *active_h_out) {
    uint32_t gx = 1u;
    uint32_t gy = 1u;
    uint32_t gz = 1u;
    uint32_t aw = 1u;
    uint32_t ah = 1u;
    if (step) {
        gz = (step->gz > 0u) ? step->gz : 1u;
        if (step->grid_basis == (uint32_t)OPTI_ML_GRID_FIXED) {
            gx = (step->tile_x > 0u) ? step->tile_x : 1u;
            gy = (step->tile_y > 0u) ? step->tile_y : 1u;
            aw = gx;
            ah = gy;
        } else {
            uint32_t bw = (step->grid_basis == (uint32_t)OPTI_ML_GRID_RENDER) ? render_w : output_w;
            uint32_t bh = (step->grid_basis == (uint32_t)OPTI_ML_GRID_RENDER) ? render_h : output_h;
            uint32_t dx = (step->div_x > 0u) ? step->div_x : 1u;
            uint32_t dy = (step->div_y > 0u) ? step->div_y : 1u;
            uint32_t tx = (step->tile_x > 0u) ? step->tile_x : 8u;
            uint32_t ty = (step->tile_y > 0u) ? step->tile_y : 8u;
            if (bw == 0u) {
                bw = 1920u;
            }
            if (bh == 0u) {
                bh = 1080u;
            }
            aw = (bw + dx - 1u) / dx;
            ah = (bh + dy - 1u) / dy;
            if (aw == 0u) {
                aw = 1u;
            }
            if (ah == 0u) {
                ah = 1u;
            }
            gx = (aw + tx - 1u) / tx;
            gy = (ah + ty - 1u) / ty;
        }
    }
    if (gx_out) {
        *gx_out = gx;
    }
    if (gy_out) {
        *gy_out = gy;
    }
    if (gz_out) {
        *gz_out = gz;
    }
    if (active_w_out) {
        *active_w_out = aw;
    }
    if (active_h_out) {
        *active_h_out = ah;
    }
}

/* =========================================================================
 * Backend Registry Public API (implemented in src/gpu/)
 * ========================================================================= */
#define OPTI_MAX_BACKENDS 16u

int                  opti_backend_register(const OptiBackend *backend);
void                 opti_backend_reset_registry(void);
void                 opti_backend_register_builtins(void);
const OptiBackend   *opti_backend_find(uint32_t type);
const OptiBackend   *opti_backend_find_by_id(const char *id);
size_t               opti_backend_count(void);
const OptiBackend   *opti_backend_at(size_t index);

int                  opti_fg_backend_register(const OptiFgBackend *backend);
void                 opti_fg_backend_reset_registry(void);
void                 opti_fg_backend_register_builtins(void);
const OptiFgBackend *opti_fg_backend_find(uint32_t mode);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_BACKEND_H */
