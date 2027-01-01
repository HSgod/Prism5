/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Game-agnostic upscaler backends implementing OptiBackend (include/opti_backend.h):
 *   1. OFF / Passthrough    (zero VRAM, original upscaler untouched)
 *   2. AMD FSR 3.1          (4-pass MIT AMD FSR 3.1.6 Balanced temporal upscaler, Base PS5 safe)
 *   3. FSR 3.1.6 Sharp      (BYO ML pack if present; else MIT FSR 3.1.6+ Sharp profile)
 *   4. FSR 3.1.6 Ultra      (BYO FSR 4 INT8 / ML pack if present; else MIT FSR 3.1.6+ Ultra Anti-Shimmer profile)
 *   5. Sony PSSR            (PS5 Pro passthrough/RCAS control, Pro-only)
 *   6. Custom ML / BYO-SPIRV(pluggable external SPIR-V compute pack from /data/prism5/backends/)
 *
 * When built with OPTI_HAVE_PS5VK=1 and attached to a live OptiVkContext inside
 * the injected PS5 GPU module, compiles and executes real Vulkan 1.1 compute
 * pipelines via libps5vk, binds raw 8-dword GFX10 T# descriptors via
 * ps5vk_ps5_set_raw_view(), and lowers command buffers via ps5vk_ps5_build_inline().
 * Zero hardcoded game logic.
 */

#include "gpu_internal.h"
#include "d4rk_engine.h"
#include "fsr4i8_engine.h"
#include "ps5vk/ps5vk_opti.h"

#ifdef OPTI_HAVE_SHADERS_SPV
/* Own the shared table here. The FG backend only needs its declaration. */
#define OPTI_DEFINE_SPV_TABLE
#include "shaders_spv.h"
#undef OPTI_DEFINE_SPV_TABLE
#endif

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define OPTI_ML_MAX_SPV_BYTES      (4u * 1024u * 1024u)
#define OPTI_ML_MAX_MANIFEST_BYTES (128u * 1024u)
#define OPTI_ML_MAX_EXTRA_HIST     8u
#define OPTI_TPATCH_MAX_ENTRIES    16u
#define OPTI_TPATCH_MAX_TABLES     64u

#ifdef __PROSPERO__
extern int sceKernelQueryMemoryProtection(const void *addr,
                                          void      **start,
                                          void      **end,
                                          uint32_t   *prot) __attribute__((weak));
#endif

_Static_assert(sizeof(OptiMlStepPush) == 64u, "OptiMlStepPush must be 64 bytes");
_Static_assert(sizeof(OptiUpscaleUbo) == 128u, "OptiUpscaleUbo must be 128 bytes");

/* =========================================================================
 * Shared UBO & RCAS/Color-Grade Helpers (zero-alloc, hot-path safe)
 * ========================================================================= */
uint32_t opti_gpu_pack_grade_word(uint8_t color_grade_enabled,
                                  float   contrast,
                                  float   saturation) {
    float    con_delta;
    float    vib_delta;
    uint32_t con_i;
    uint32_t vib_i;

    if (!color_grade_enabled) {
        return 0u;
    }
    con_delta = contrast - 1.0f;
    if (con_delta < 0.0f) {
        con_delta = 0.0f;
    }
    if (con_delta > 0.5f) {
        con_delta = 0.5f;
    }
    vib_delta = (saturation - 1.0f) * 2.0f;
    if (vib_delta < 0.0f) {
        vib_delta = 0.0f;
    }
    if (vib_delta > 1.5f) {
        vib_delta = 1.5f;
    }
    con_i = (uint32_t)(con_delta * 1000.0f + 0.5f);
    vib_i = (uint32_t)(vib_delta * 1000.0f + 0.5f);
    if (con_i > 1023u) {
        con_i = 1023u;
    }
    if (vib_i > 2047u) {
        vib_i = 2047u;
    }
    return con_i | (vib_i << 10);
}

void opti_gpu_fill_upscale_ubo_ex(OptiUpscaleUbo        *ubo,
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
                                  int                    has_prev_frame) {
    uint32_t rw;
    uint32_t rh;
    uint32_t ow;
    uint32_t oh;
    uint32_t pw;
    uint32_t ph;
    uint32_t mv_w;
    uint32_t mv_h;
    uint32_t effective_reset;
    float    sx;
    float    sy;
    float    jx;
    float    jy;
    float    mvx;
    float    mvy;
    float    cur_pre;
    float    r_scale;
    uint32_t jsign;
    uint32_t soft_reset;
    int      mv_disp_res;

    if (!ubo || !inputs || !cfg) {
        return;
    }
    rw = inputs->render_width  > 0u ? inputs->render_width  : 1920u;
    rh = inputs->render_height > 0u ? inputs->render_height : 1080u;
    ow = inputs->output_width  > 0u ? inputs->output_width  : 3840u;
    oh = inputs->output_height > 0u ? inputs->output_height : 2160u;
    pw = prep_w > 0u ? prep_w : rw;
    ph = prep_h > 0u ? prep_h : rh;
    if (pw > 0xFFFFu) {
        pw = 0xFFFFu;
    }
    if (ph > 0xFFFFu) {
        ph = 0xFFFFu;
    }

    sx = (float)ow / (float)rw;
    sy = (float)oh / (float)rh;

    /*
     * Single source of truth for per-game calibration (jitter sign + MV scale):
     * adapters supply raw game jitter and raw game mv_scale, and UBO packing
     * applies cfg->jitter_sign and cfg->mv_scale_{x,y} exactly once.
     */
    jsign = cfg->jitter_sign;
    jx    = inputs->jitter_x;
    jy    = inputs->jitter_y;
    if (jx != jx || jx < -1.0f || jx > 1.0f) {
        jx = 0.0f;
    }
    if (jy != jy || jy < -1.0f || jy > 1.0f) {
        jy = 0.0f;
    }
    if (jsign == (uint32_t)OPTI_JITTER_NEG_X || jsign == (uint32_t)OPTI_JITTER_NEG_XY) {
        jx = -jx;
    }
    if (jsign == (uint32_t)OPTI_JITTER_NEG_Y || jsign == (uint32_t)OPTI_JITTER_NEG_XY) {
        jy = -jy;
    }

    mv_disp_res = (cfg->mv_display_res != 0u) ||
                  (inputs->motion_vectors.valid != 0u && ow > rw &&
                   opti_tsharp_width(inputs->motion_vectors.words) == ow &&
                   opti_tsharp_height(inputs->motion_vectors.words) == oh);

    mvx  = inputs->mv_scale_x * cfg->mv_scale_x;
    mvy  = inputs->mv_scale_y * cfg->mv_scale_y;
    mv_w = mv_disp_res ? ow : rw;
    mv_h = mv_disp_res ? oh : rh;

    soft_reset      = (!force_reset && inputs->reset == 2u) ? 1u : 0u;
    effective_reset = (inputs->reset != 0u || force_reset) ? 1u : 0u;

    ubo->inv_out_w   = 1.0f / (float)ow;
    ubo->inv_out_h   = 1.0f / (float)oh;
    ubo->scale_x     = sx;
    ubo->scale_y     = sy;
    ubo->inv_scale_x = 1.0f / sx;
    ubo->inv_scale_y = 1.0f / sy;
    ubo->jitter_x    = jx;
    ubo->jitter_y    = jy;
    if (inputs->mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM ||
        inputs->mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_NDC_FLOAT) {
        /* UE5 DecodeVelocityFromTexture (UNORM) and DilateVelocity (0x1d RG16F) both produce
         * signed NDC velocity (CurNDC - PrevNDC in [-2, +2]).
         * Converting NDC -> UV delta (prev_uv - cur_uv) is resolution-independent (-0.5, +0.5),
         * while still respecting inputs->mv_scale_{x,y} and user Web UI cfg->mv_scale_{x,y}. */
        ubo->mv_scale_x = -0.5f * mvx;
        ubo->mv_scale_y =  0.5f * mvy;
    } else {
        ubo->mv_scale_x = mvx / (float)mv_w;
        ubo->mv_scale_y = mvy / (float)mv_h;
    }
    ubo->out_w_f     = (float)ow;
    ubo->out_h_f     = (float)oh;
    ubo->render_w_f  = (float)rw;
    ubo->render_h_f  = (float)rh;
    if (cfg->mv_jittered && has_prev_frame && !effective_reset) {
        const float pjx = (prev_jitter_x >= -1.0f && prev_jitter_x <= 1.0f) ? prev_jitter_x : jx;
        const float pjy = (prev_jitter_y >= -1.0f && prev_jitter_y <= 1.0f) ? prev_jitter_y : jy;
        ubo->mv_jitter_cancel_x = (pjx - jx) / (float)rw;
        ubo->mv_jitter_cancel_y = (pjy - jy) / (float)rh;
    } else {
        ubo->mv_jitter_cancel_x = 0.0f;
        ubo->mv_jitter_cancel_y = 0.0f;
    }
    ubo->output_width  = ow;
    ubo->output_height = oh;
    ubo->reset_flag    = effective_reset;
    ubo->render_width  = rw;
    ubo->render_height = rh;

    /* GAME without a usable scalar falls back to GPU auto-exposure. */
    const int valid_pre = inputs->pre_exposure > 1e-6f && inputs->pre_exposure <= 65504.0f;
    if (cfg->exposure_mode == (uint32_t)OPTI_EXPOSURE_FIXED) {
        cur_pre = (cfg->exposure_bias > 1e-6f && cfg->exposure_bias <= 65504.0f)
                      ? cfg->exposure_bias
                      : 1.0f;
    } else {
        cur_pre = valid_pre ? inputs->pre_exposure : 1.0f;
    }
    ubo->pre_exposure      = cur_pre;
    ubo->prev_pre_exposure = (has_prev_frame && !effective_reset &&
                              prev_pre_exposure > 1e-6f && prev_pre_exposure <= 65504.0f)
                                 ? prev_pre_exposure
                                 : cur_pre;
    {
        const uint32_t split_pct =
            (cfg->split_compare_pct <= 99u) ? (uint32_t)cfg->split_compare_pct : 99u;
        int preserve_a = cfg->preserve_output_alpha ? 1 : 0;
        if (preserve_a && inputs->output.valid) {
            const uint32_t out_fmt = opti_tsharp_format(inputs->output.words);
            const uint32_t dcc_en  = inputs->output.words[6] & ((1u << 21) | (1u << 20));
            /* Never issue imageLoad(rw_output) on 3-channel RGB-only outputs (no alpha: e.g. 0x24
             * B10G11R11_UFLOAT) or GFX10.3 DCC-writable outputs (has_image_load_dcc_bug!). */
            if (out_fmt == 0x24u || out_fmt == 0x2cu || out_fmt == 0x2du || out_fmt == 0x84u ||
                dcc_en != 0u) {
                preserve_a = 0;
            }
        }
        /*
         * rcas_flags bitfield (shared across opti_fsr31_*, opti_ml_*, opti_rcas):
         *   bit  0     (1u): mu-law input decode
         *   bit  1     (2u): preserve output alpha
         *   bit  2     (4u): depth_inverted (reversed-Z)
         *   bit  3     (8u): split-compare bilinear t_color fallback when skip_original_upscaler != 0
         *   bits 8..15:      split_compare_pct (0 = OFF, 1..99 = vertical split %)
         */
        ubo->rcas_flags = (mu_law_mode ? 1u : 0u) |
                          (preserve_a ? 2u : 0u) |
                          (inputs->depth_inverted ? 4u : 0u) |
                          ((split_pct > 0u &&
                            cfg->upscaler != (uint32_t)OPTI_UPSCALER_PSSR &&
                            cfg->skip_original_upscaler != 0u &&
                            inputs->dcb_split_keep_orig == 0u)
                               ? 8u
                               : 0u) |
                          (split_pct << 8u);
    }
    ubo->rcas_sharpness = cfg->rcas_enabled ? cfg->rcas_sharpness : 0.0f;
    ubo->grade_packed   = opti_gpu_pack_grade_word(cfg->color_grade_enabled,
                                                   cfg->contrast,
                                                   cfg->saturation);
    ubo->build_tag      = build_tag;
    ubo->exp_step_mode  = (cfg->exposure_mode == (uint32_t)OPTI_EXPOSURE_AUTO_STEP) ? 1u : 0u;
    ubo->prep_wh        = ((ph & 0xFFFFu) << 16u) | (pw & 0xFFFFu);

    r_scale = cfg->reactive_scale;
    if (r_scale != r_scale) {
        r_scale = 1.0f;
    } else if (r_scale < 0.0f) {
        r_scale = 0.0f;
    } else if (r_scale > 2.0f) {
        r_scale = 2.0f;
    }
    ubo->reactive_scale = r_scale;
    ubo->fsr_flags      = (mv_disp_res ? OPTI_FSR_FLAG_MV_DISPLAY_RES : 0u) |
                          ((cfg->exposure_mode != (uint32_t)OPTI_EXPOSURE_FIXED &&
                            !(cfg->exposure_mode == (uint32_t)OPTI_EXPOSURE_GAME && valid_pre))
                               ? OPTI_FSR_FLAG_USE_AUTO_EXP
                               : 0u) |
                          (((fsr_profile & 3u) << OPTI_FSR_FLAG_PROFILE_SHIFT) &
                           OPTI_FSR_FLAG_PROFILE_MASK) |
                          (soft_reset ? OPTI_FSR_FLAG_SOFT_RESET : 0u) |
                          ((inputs->mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM)
                               ? OPTI_FSR_FLAG_MV_UE5_UNORM
                               : 0u);
    ubo->_reserved_fsr  = 0u;
}

void opti_gpu_fill_upscale_ubo(OptiUpscaleUbo        *ubo,
                               const OptiFrameInputs *inputs,
                               const OptiConfig      *cfg,
                               uint32_t               build_tag,
                               uint8_t                mu_law_mode,
                               int                    force_reset) {
    opti_gpu_fill_upscale_ubo_ex(ubo, inputs, cfg, build_tag, mu_law_mode, force_reset,
                                 0u, 0u, 0u, 0.0f, 0.0f, 1.0f, 0);
}

/* =========================================================================
 * Common Compute Backend State (Real libps5vk + Host Test Fallback)
 * ========================================================================= */
typedef struct OptiSlotTPatch {
    uint32_t *ptrs[OPTI_TPATCH_MAX_ENTRIES];
    uint8_t   roles[OPTI_TPATCH_MAX_ENTRIES]; /* 0=MV, 1=Depth, 2=Color, 3=Output */
    uint32_t  count;
    uint8_t   valid;
    uint8_t   has_depth;
    uint8_t   has_mv;
    uint8_t   _pad;
} OptiSlotTPatch;

typedef struct OptiComputeBackendState {
    uint32_t         type;
    uint32_t         build_tag;
    uint32_t         render_w;
    uint32_t         render_h;
    uint32_t         output_w;
    uint32_t         output_h;
    uint32_t         prep_w;
    uint32_t         prep_h;
    uint64_t         vram_bytes;
    uint32_t         pass_count;
    volatile uint32_t need_reset;
    float            last_jitter_x;
    float            last_jitter_y;
    float            last_pre_exposure;
    uint8_t          has_prev_frame;
    uint8_t          mu_law_mode;
    uint8_t          paused;
    uint8_t          spv_embedded_ok;
    uint8_t          custom_pack_found;
    uint8_t          real_vk_ready;
    uint8_t          ml_pack_loaded;
    uint8_t          ml_fp16_active;
    uint8_t          ml_fail_closed;
    OptiRcasParams   rcas;
    OptiVkImageView  raw_views[4]; /* 0=MV, 1=Depth, 2=Color, 3=Output */

    /* Real libps5vk Vulkan objects (populated only when vk_ctx is ready) */
    OptiVkContext   *vk;
    uint64_t         sync_marker_va;
    OptiVkImage      raw_imgs[4];
    OptiVkImage      exp_img;
    OptiVkImage      hist_imgs[2];
    OptiVkImage      fsr_dilated_mv_luma;
    OptiVkImage      fsr_dilated_depth[2];
    OptiVkImage      fsr_masks;
    OptiVkImage      fsr_luma_accum[2];
    OptiVkBuffer     ubo_bufs[OPTI_GPU_RING_SLOTS];
    OptiVkComputePipe pipe_exp;
    OptiVkComputePipe pipe_prepare;
    OptiVkComputePipe pipe_reactivity;
    OptiVkComputePipe pipe_upscale;
    OptiVkComputePipe pipe_pssr_snap;
    OptiVkComputePipe pipe_rcas;
    uint64_t         desc_pool;
    uint64_t         set_exp[OPTI_GPU_RING_SLOTS];
    uint64_t         set_prepare[OPTI_GPU_RING_SLOTS];
    uint64_t         set_reactivity[OPTI_GPU_RING_SLOTS];
    uint64_t         set_upscale[OPTI_GPU_RING_SLOTS];
    uint64_t         set_pssr_snap[OPTI_GPU_RING_SLOTS];
    uint64_t         set_rcas[OPTI_GPU_RING_SLOTS];
    void            *cmd_bufs[OPTI_GPU_RING_SLOTS];

    /* Optional disk-loaded FSR4 / Custom ML v1 & v2 multi-step SPIR-V graph */
    OptiMlManifestV2  ml_manifest;
    OptiVkComputePipe ml_pipes[OPTI_ML_MAX_KERNELS];
    uint64_t          ml_sets[OPTI_GPU_RING_SLOTS][OPTI_ML_MAX_KERNELS];
    OptiVkBuffer      ml_weights[OPTI_ML_MAX_WEIGHTS];
    OptiVkBuffer      ml_scratch;
    OptiVkBuffer      ml_scratch_b;
    OptiVkImage       ml_extra_hist[OPTI_ML_MAX_EXTRA_HIST];
    uint32_t          ml_extra_hist_count;
    uint32_t          ml_pass_count;
    uint32_t          ml_weight_count;

    /* Optional countervolts/d4r Preset K RDNA2 Vulkan 1.1 inference state */
    uint8_t             d4rk_active;
    uint8_t             _pad_d4rk[3];
    uint32_t            d4rk_lut_word_off;
    uint32_t            d4rk_lut_table_count;
    uint32_t            d4rk_offsets_word_off;
    OptiD4rkShape       d4rk_shape;
    OptiD4rkArenaLayout d4rk_arena;
    OptiVkImage         d4rk_hires_imgs[2];
    OptiVkImage         d4rk_feat_imgs[2];
    OptiVkBuffer        d4rk_weights_lut;
    OptiVkBuffer        d4rk_act_a;
    OptiVkBuffer        d4rk_act_b;
    OptiVkComputePipe   d4rk_pipes[7]; /* 0:in 1:pre_post 2:attn 3:proj_mlp 4:recon 5:fin 6:tokfeat */
    uint64_t            d4rk_sets[OPTI_GPU_RING_SLOTS][7];

    /* Optional clean-room BYO AMD FSR 4 INT8 (FSR4P501) Wave32 FP16-PkFMA state */
    uint8_t                fsr4i8_active;
    uint8_t                half_mv;
    uint8_t                recon_1800;
    uint32_t               last_input_w, last_input_h;
    uint8_t                fsr4i8_preset_id;
    uint8_t                fsr4i8_is_synth;
    uint8_t                _pad_fsr4i8;
    uint32_t               fsr4i8_plan_count;
    OptiFsr4i8ArenaLayout  fsr4i8_arena;
    OptiFsr4i8DispatchItem fsr4i8_plan[OPTI_FSR4I8_PASS_COUNT];
    OptiVkImage            fsr4i8_reproj_img;
    OptiVkImage            fsr4i8_rec_imgs[2];
    OptiVkBuffer           fsr4i8_weights_buf;
    OptiVkBuffer           fsr4i8_scratch_buf;
    OptiVkComputePipe      fsr4i8_pipes[OPTI_FSR4I8_SHADER_COUNT];
    uint64_t               fsr4i8_sets[OPTI_GPU_RING_SLOTS][OPTI_FSR4I8_SHADER_COUNT];

    uint32_t         inline_scratch[OPTI_GPU_SLOT_MAX_WORDS];
    uint32_t         marker_scratch;
    OptiSlotTPatch   slot_tpatch[OPTI_GPU_RING_SLOTS];
    uint8_t          tpatch_logged;
    uint8_t          _pad_tpatch[3];
#ifndef __PROSPERO__
    int              host_tpatch_mode; /* 0=off, 1=mock table+NOP1, 2=missing-sentinel, 3=hi-fallback retry, 4=unmapped */
    _Alignas(16) uint32_t host_tpatch_table[OPTI_GPU_RING_SLOTS][4][8];
#endif
    volatile uint64_t real_dispatches;
    OptiGpuStats     stats;
    char             pack_id[64];
    char             ml_detail[48];
} OptiComputeBackendState;

static uint64_t image_rgba16f_bytes(uint32_t w, uint32_t h) {
    const uint64_t aw = (w > 0u ? (uint64_t)w : 1920u);
    const uint64_t ah = (h > 0u ? (uint64_t)h : 1080u);
    return ((aw * ah * 8u) + 0xFFFFFu) & ~UINT64_C(0xFFFFF); /* 1 MiB tile-aligned */
}

static uint64_t image_4bpp_bytes(uint32_t w, uint32_t h) {
    const uint64_t aw = (w > 0u ? (uint64_t)w : 1920u);
    const uint64_t ah = (h > 0u ? (uint64_t)h : 1080u);
    return ((aw * ah * 4u) + 0xFFFFFu) & ~UINT64_C(0xFFFFF); /* 1 MiB tile-aligned (R32F / RGBA8) */
}

static uint64_t fsr31_aux_vram_bytes(uint32_t pw, uint32_t ph) {
    /* 1x RGBA16F (dilated_mv_luma) + 2x R32F (dilated_depth) + 3x RGBA8 (masks + 2x luma_accum) */
    return image_rgba16f_bytes(pw, ph) + image_4bpp_bytes(pw, ph) * 5u;
}

static uint32_t fsr31_profile_for_type(uint32_t type) {
    if (type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP) {
        return 1u; /* Sharp / Clarity */
    }
    if (type == (uint32_t)OPTI_UPSCALER_FSR4_FULL) {
        return 2u; /* Ultra Anti-Shimmer */
    }
    return 0u; /* FSR 3.1.6 Balanced */
}

static void fsr31_compute_prep_tiers(uint32_t ow,
                                     uint32_t oh,
                                     uint32_t rw,
                                     uint32_t rh,
                                     uint32_t out_w[3],
                                     uint32_t out_h[3]) {
    const uint32_t aow = (ow > 0u) ? ow : 3840u;
    const uint32_t aoh = (oh > 0u) ? oh : 2160u;
    const uint32_t arw = (rw > 0u) ? rw : (aow / 2u);
    const uint32_t arh = (rh > 0u) ? rh : (aoh / 2u);
    /* Half-render prep grid capped at 1280x720 (4x fewer Pass 1+2 threads & -76 MiB DMEM vs 1440p) */
    uint32_t       t0w = arw / 2u;
    uint32_t       t0h = arh / 2u;
    uint32_t       t1w;
    uint32_t       t1h;
    uint32_t       t2w;
    uint32_t       t2h;

    if (t0w < 640u)  { t0w = 640u; }
    if (t0h < 360u)  { t0h = 360u; }
    if (t0w > 1280u) { t0w = 1280u; }
    if (t0h > 720u)  { t0h = 720u; }
    if (t0w > aow)   { t0w = aow; }
    if (t0h > aoh)   { t0h = aoh; }
    if (t0w < 64u)   { t0w = aow; }
    if (t0h < 64u)   { t0h = aoh; }

    t1w = (t0w > 960u) ? 960u : t0w;
    t1h = (t0h > 540u) ? 540u : t0h;
    t2w = (t1w > 640u) ? 640u : t1w;
    t2h = (t1h > 360u) ? 360u : t1h;
    if (t1w < 64u)   { t1w = aow; }
    if (t1h < 64u)   { t1h = aoh; }
    if (t2w < 64u)   { t2w = aow; }
    if (t2h < 64u)   { t2h = aoh; }

    out_w[0] = t0w; out_h[0] = t0h;
    out_w[1] = t1w; out_h[1] = t1h;
    out_w[2] = t2w; out_h[2] = t2h;
}

static void fsr31_select_prep_dims(uint32_t  ow,
                                   uint32_t  oh,
                                   uint32_t  rw,
                                   uint32_t  rh,
                                   uint64_t  budget_bytes,
                                   uint32_t *prep_w_out,
                                   uint32_t *prep_h_out) {
    uint32_t       tw[3];
    uint32_t       th[3];
    const uint64_t base = image_rgba16f_bytes(ow, oh) * 2u + (UINT64_C(4) << 20);
    uint32_t       pick = 0u;

    fsr31_compute_prep_tiers(ow, oh, rw, rh, tw, th);
    if (budget_bytes > 0u) {
        if (base + fsr31_aux_vram_bytes(tw[0], th[0]) <= budget_bytes) {
            pick = 0u;
        } else if (base + fsr31_aux_vram_bytes(tw[1], th[1]) <= budget_bytes) {
            pick = 1u;
        } else {
            pick = 2u;
        }
    }
    if (prep_w_out) {
        *prep_w_out = tw[pick];
    }
    if (prep_h_out) {
        *prep_h_out = th[pick];
    }
}

static int pack_manifest_exists(const char *base_dir, const char *pack_id) {
    char        mpath[512];
    struct stat sb;
    if (!base_dir || !base_dir[0] || !pack_id || !pack_id[0]) {
        return 0;
    }
    if (snprintf(mpath, sizeof(mpath), "%s/%s/manifest.ini", base_dir, pack_id) >= (int)sizeof(mpath)) {
        return 0;
    }
    return (stat(mpath, &sb) == 0 && sb.st_size > 0) ? 1 : 0;
}

static int find_embedded_spv(const char      *substr,
                             const uint32_t **words_out,
                             size_t          *count_out) {
#ifdef OPTI_HAVE_SHADERS_SPV
    size_t i;
    if (!substr) {
        return 0;
    }
    for (i = 0u; i < (size_t)OPTI_SPV_SHADER_COUNT; ++i) {
        if (strstr(g_opti_spv_shaders[i].name, substr) != NULL &&
            g_opti_spv_shaders[i].word_count > 0u) {
            if (words_out) {
                *words_out = g_opti_spv_shaders[i].words;
            }
            if (count_out) {
                *count_out = g_opti_spv_shaders[i].word_count;
            }
            return 1;
        }
    }
    return 0;
#else
    (void)substr;
    if (words_out) {
        *words_out = NULL;
    }
    if (count_out) {
        *count_out = 0u;
    }
    return 0;
#endif
}

static void copy_str_trunc(char *dst, size_t cap, const char *src) {
    size_t n;
    if (!dst || cap == 0u) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    if (n > 0u) {
        memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

static int safe_token(const char *s, int allow_dot) {
    size_t i;
    if (!s || !s[0] || strlen(s) >= 60u) {
        return 0;
    }
    if (strstr(s, "..") != NULL) {
        return 0;
    }
    for (i = 0u; s[i]; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_' && c != '-' && !(allow_dot && c == '.')) {
            return 0;
        }
    }
    return 1;
}

static int safe_kernel_token(const char *s) {
    if (!s || !s[0] || strlen(s) >= OPTI_ML_TOKEN_LEN) {
        return 0;
    }
    if (strncmp(s, "builtin:", 8u) == 0) {
        return safe_token(s + 8u, 0);
    }
    return safe_token(s, 1);
}

static int ascii_ieq(const char *a, const char *b) {
    if (!a || !b) {
        return 0;
    }
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0') ? 1 : 0;
}

static int parse_decimal_index(const char *s, uint32_t max_excl, uint32_t *out) {
    unsigned long v = 0u;
    size_t        i;
    if (!s || !s[0] || !out) {
        return -1;
    }
    for (i = 0u; s[i]; ++i) {
        if (!isdigit((unsigned char)s[i])) {
            return -1;
        }
        v = v * 10u + (unsigned long)(s[i] - '0');
        if (v >= (unsigned long)max_excl) {
            return -1;
        }
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_u32_tok(const char *s, uint32_t *out) {
    char              *end = NULL;
    unsigned long long v;
    if (!s || !s[0] || !out) {
        return -1;
    }
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    if (!*s || *s == '-') {
        return -1;
    }
    v = strtoull(s, &end, 0);
    if (end == s) {
        return -1;
    }
    while (*end && isspace((unsigned char)*end)) {
        end++;
    }
    if (*end != '\0' || v > 0xFFFFFFFFull) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_off_tok(const char *s, uint32_t *out) {
    char tmp[32];
    size_t n = 0u;
    if (!s || !out) {
        return -1;
    }
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    while (s[n] && !isspace((unsigned char)s[n]) && n + 1u < sizeof(tmp)) {
        tmp[n] = s[n];
        n++;
    }
    tmp[n] = '\0';
    if (ascii_ieq(tmp, "none") || strcmp(tmp, "-1") == 0) {
        *out = OPTI_ML_OFFSET_NONE;
        return 0;
    }
    return parse_u32_tok(s, out);
}

static int parse_basis_tok(const char *s, uint32_t *out) {
    char   tmp[32];
    size_t n = 0u;
    if (!s || !out) {
        return -1;
    }
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    while (s[n] && !isspace((unsigned char)s[n]) && n + 1u < sizeof(tmp)) {
        tmp[n] = s[n];
        n++;
    }
    tmp[n] = '\0';
    if (ascii_ieq(tmp, "render") || strcmp(tmp, "0") == 0) {
        *out = (uint32_t)OPTI_ML_GRID_RENDER;
        return 0;
    }
    if (ascii_ieq(tmp, "output") || strcmp(tmp, "1") == 0) {
        *out = (uint32_t)OPTI_ML_GRID_OUTPUT;
        return 0;
    }
    if (ascii_ieq(tmp, "fixed") || strcmp(tmp, "2") == 0) {
        *out = (uint32_t)OPTI_ML_GRID_FIXED;
        return 0;
    }
    return -1;
}

static int parse_step_v2(const char *val, OptiMlStepDesc *step_out) {
    char           buf[384];
    char          *toks[20];
    uint32_t       nt = 0u;
    char          *p;
    OptiMlStepPush push;
    uint32_t       kidx = 0u, basis = 0u;
    uint32_t       dx = 1u, dy = 1u, tx = 8u, ty = 8u, gz = 1u;

    if (!val || !step_out || strlen(val) >= sizeof(buf)) {
        return -1;
    }
    strcpy(buf, val);
    p = buf;
    while (nt < 20u) {
        char *comma = strchr(p, ',');
        char *end;
        if (comma) {
            *comma = '\0';
        }
        while (*p && isspace((unsigned char)*p)) { p++; }
        end = p + strlen(p);
        while (end > p && isspace((unsigned char)end[-1])) { *--end = '\0'; }
        toks[nt++] = p;
        if (!comma) {
            break;
        }
        p = comma + 1;
    }
    if (nt < 15u || nt > 19u) {
        return -1;
    }

    memset(&push, 0, sizeof(push));
    if (parse_u32_tok(toks[0], &kidx) != 0 || kidx >= OPTI_ML_MAX_KERNELS ||
        parse_basis_tok(toks[1], &basis) != 0 ||
        parse_u32_tok(toks[2], &dx) != 0 ||
        parse_u32_tok(toks[3], &dy) != 0 ||
        parse_u32_tok(toks[4], &tx) != 0 ||
        parse_u32_tok(toks[5], &ty) != 0 ||
        parse_u32_tok(toks[6], &gz) != 0 ||
        parse_off_tok(toks[7], &push.w_off) != 0 ||
        parse_off_tok(toks[8], &push.b_off) != 0 ||
        parse_off_tok(toks[9], &push.src_off) != 0 ||
        parse_off_tok(toks[10], &push.dst_off) != 0 ||
        parse_off_tok(toks[11], &push.skip_off) != 0 ||
        parse_u32_tok(toks[12], &push.c_in) != 0 ||
        parse_u32_tok(toks[13], &push.c_out) != 0 ||
        parse_u32_tok(toks[14], &push.flags) != 0) {
        return -1;
    }
    if (nt >= 16u && parse_u32_tok(toks[15], &push.param0) != 0) { return -1; }
    if (nt >= 17u && parse_u32_tok(toks[16], &push.param1) != 0) { return -1; }
    if (nt >= 18u && parse_u32_tok(toks[17], &push.param2) != 0) { return -1; }
    if (nt >= 19u && parse_u32_tok(toks[18], &push.param3) != 0) { return -1; }

    memset(step_out, 0, sizeof(*step_out));
    step_out->kernel_idx = kidx;
    step_out->grid_basis = basis;
    step_out->div_x      = dx > 0u ? dx : 1u;
    step_out->div_y      = dy > 0u ? dy : 1u;
    step_out->tile_x     = tx > 0u ? tx : 8u;
    step_out->tile_y     = ty > 0u ? ty : 8u;
    step_out->gz         = gz > 0u ? gz : 1u;
    step_out->push_bytes = (uint32_t)sizeof(push);
    memcpy(step_out->push_data, &push, sizeof(push));
    return 0;
}

int opti_ml_parse_manifest_str(const char *text, OptiMlManifestV2 *out) {
    char        pass_files[OPTI_ML_MAX_KERNELS][OPTI_ML_TOKEN_LEN];
    uint8_t     step_seen[OPTI_ML_MAX_STEPS];
    uint32_t    pass_count   = 0u;
    int         explicit_ver = 0;
    int         saw_v2_key   = 0;
    const char *p;
    uint32_t    i;

    if (!text || !text[0] || !out) {
        return -1;
    }
    opti_ml_manifest_init(out);
    memset(pass_files, 0, sizeof(pass_files));
    memset(step_seen, 0, sizeof(step_seen));

    p = text;
    while (*p) {
        char   line[512];
        size_t len = 0u;
        char  *s;
        char  *eq;
        char  *k;
        char  *v;
        char  *end;
        char  *cmt;

        while (*p && *p != '\n' && *p != '\r') {
            if (len + 1u < sizeof(line)) {
                line[len++] = *p;
            }
            p++;
        }
        while (*p == '\n' || *p == '\r') {
            p++;
        }
        line[len] = '\0';

        cmt = strchr(line, '#');
        if (cmt) { *cmt = '\0'; }
        cmt = strchr(line, ';');
        if (cmt) { *cmt = '\0'; }

        s = line;
        while (*s && isspace((unsigned char)*s)) { s++; }
        if (!*s || *s == '[') {
            continue;
        }
        eq = strchr(s, '=');
        if (!eq) {
            continue;
        }
        *eq = '\0';
        k   = s;
        v   = eq + 1;
        end = k + strlen(k);
        while (end > k && isspace((unsigned char)end[-1])) { *--end = '\0'; }
        while (*v && isspace((unsigned char)*v)) { v++; }
        end = v + strlen(v);
        while (end > v && isspace((unsigned char)end[-1])) { *--end = '\0'; }

        if (ascii_ieq(k, "manifest_version")) {
            uint32_t mv = 0u;
            if (parse_u32_tok(v, &mv) != 0 ||
                (mv != OPTI_ML_MANIFEST_V1 && mv != OPTI_ML_MANIFEST_V2)) {
                return -2;
            }
            out->manifest_version = mv;
            explicit_ver          = 1;
        } else if (ascii_ieq(k, "arch_tag") || ascii_ieq(k, "arch")) {
            if (!safe_token(v, 0) || strlen(v) >= OPTI_ML_ARCH_TAG_LEN) {
                return -2;
            }
            copy_str_trunc(out->arch_tag, sizeof(out->arch_tag), v);
        } else if (ascii_ieq(k, "require_fp16")) {
            if (strcmp(v, "1") == 0 || ascii_ieq(v, "true") || ascii_ieq(v, "yes")) {
                out->require_fp16 = 1u;
            } else if (strcmp(v, "0") == 0 || ascii_ieq(v, "false") || ascii_ieq(v, "no")) {
                out->require_fp16 = 0u;
            } else {
                return -2;
            }
        } else if (ascii_ieq(k, "scratch_bytes")) {
            char              *eptr = NULL;
            unsigned long long sb   = strtoull(v, &eptr, 0);
            if (eptr == v || *eptr != '\0' || sb > (unsigned long long)OPTI_ML_MAX_SCRATCH_BYTES) {
                return -3;
            }
            out->scratch_bytes = (uint64_t)sb;
        } else if (ascii_ieq(k, "extra_history_count")) {
            uint32_t eh = 0u;
            if (parse_u32_tok(v, &eh) != 0 || eh > OPTI_ML_MAX_EXTRA_HIST) {
                return -3;
            }
            out->extra_history_count = eh;
        } else if (strncmp(k, "weight", 6u) == 0) {
            uint32_t idx = 0u;
            if (parse_decimal_index(k + 6u, OPTI_ML_MAX_WEIGHTS, &idx) != 0 ||
                !safe_token(v, 1)) {
                return -4;
            }
            copy_str_trunc(out->weight_files[idx], OPTI_ML_TOKEN_LEN, v);
            if (idx + 1u > out->weight_count) {
                out->weight_count = idx + 1u;
            }
        } else if (strncmp(k, "kernel", 6u) == 0) {
            uint32_t idx = 0u;
            if (parse_decimal_index(k + 6u, OPTI_ML_MAX_KERNELS, &idx) != 0 ||
                !safe_kernel_token(v)) {
                return -4;
            }
            copy_str_trunc(out->kernel_files[idx], OPTI_ML_TOKEN_LEN, v);
            if (idx + 1u > out->kernel_count) {
                out->kernel_count = idx + 1u;
            }
            saw_v2_key = 1;
        } else if (strncmp(k, "pass", 4u) == 0) {
            uint32_t idx = 0u;
            if (parse_decimal_index(k + 4u, OPTI_ML_MAX_KERNELS, &idx) != 0 ||
                !safe_kernel_token(v)) {
                return -4;
            }
            copy_str_trunc(pass_files[idx], OPTI_ML_TOKEN_LEN, v);
            if (idx + 1u > pass_count) {
                pass_count = idx + 1u;
            }
        } else if (strncmp(k, "step", 4u) == 0) {
            uint32_t idx = 0u;
            if (parse_decimal_index(k + 4u, OPTI_ML_MAX_STEPS, &idx) != 0 ||
                parse_step_v2(v, &out->steps[idx]) != 0) {
                return -4;
            }
            step_seen[idx] = 1u;
            if (idx + 1u > out->step_count) {
                out->step_count = idx + 1u;
            }
            saw_v2_key = 1;
        }
    }

    if (!explicit_ver && saw_v2_key && pass_count == 0u) {
        out->manifest_version = OPTI_ML_MANIFEST_V2;
    }

    for (i = 0u; i < out->weight_count; ++i) {
        if (out->weight_files[i][0] == '\0') {
            return -5; /* Sparse weight table */
        }
    }

    if (out->manifest_version == OPTI_ML_MANIFEST_V1) {
        if (pass_count == 0u) {
            return -5;
        }
        out->kernel_count = pass_count;
        out->step_count   = pass_count;
        for (i = 0u; i < pass_count; ++i) {
            if (pass_files[i][0] == '\0') {
                return -5;
            }
            memcpy(out->kernel_files[i], pass_files[i], OPTI_ML_TOKEN_LEN);
            memset(&out->steps[i], 0, sizeof(out->steps[i]));
            out->steps[i].kernel_idx = i;
            out->steps[i].grid_basis = (uint32_t)OPTI_ML_GRID_OUTPUT;
            out->steps[i].div_x      = 1u;
            out->steps[i].div_y      = 1u;
            out->steps[i].tile_x     = 8u;
            out->steps[i].tile_y     = 8u;
            out->steps[i].gz         = 1u;
            out->steps[i].push_bytes = 0u;
        }
    } else {
        if (out->kernel_count == 0u || out->step_count == 0u) {
            return -5;
        }
        for (i = 0u; i < out->step_count; ++i) {
            const uint32_t ki = out->steps[i].kernel_idx;
            if (!step_seen[i] || ki >= out->kernel_count || out->kernel_files[ki][0] == '\0') {
                return -5;
            }
        }
    }

    return 0;
}

static uint8_t *read_pack_file(const char *path, size_t max_bytes, size_t *len_out);

int opti_ml_parse_manifest_file(const char *path, OptiMlManifestV2 *out) {
    size_t   flen = 0u;
    uint8_t *raw;
    char    *text;
    int      rc;

    if (!path || !out) {
        return -1;
    }
    raw = read_pack_file(path, OPTI_ML_MAX_MANIFEST_BYTES, &flen);
    if (!raw || flen == 0u) {
        free(raw);
        return -1;
    }
    text = (char *)malloc(flen + 1u);
    if (!text) {
        free(raw);
        return -1;
    }
    memcpy(text, raw, flen);
    text[flen] = '\0';
    free(raw);
    rc = opti_ml_parse_manifest_str(text, out);
    free(text);
    return rc;
}

uint64_t opti_ml_estimate_pack_vram_bytes(const char *base_dir,
                                          const char *pack_id,
                                          uint32_t    output_w,
                                          uint32_t    output_h) {
    const uint32_t ow       = (output_w > 0u) ? output_w : 2560u;
    const uint32_t oh       = (output_h > 0u) ? output_h : 1440u;
    const uint64_t fallback = image_rgba16f_bytes(ow, oh) * 2u + (UINT64_C(32) << 20);
    char           mpath[512];
    OptiMlManifestV2 *m;
    uint64_t       total;
    uint64_t       sc_bytes;
    uint32_t       i;

    if (!base_dir || !base_dir[0] || !pack_id || !safe_token(pack_id, 0)) {
        return fallback;
    }
    if (snprintf(mpath, sizeof(mpath), "%s/%s/manifest.ini", base_dir, pack_id) >= (int)sizeof(mpath)) {
        return fallback;
    }
    m = (OptiMlManifestV2 *)calloc(1u, sizeof(*m));
    if (!m) {
        return fallback;
    }
    if (opti_ml_parse_manifest_file(mpath, m) != 0) {
        free(m);
        return fallback;
    }

    total    = image_rgba16f_bytes(ow, oh) * (2u + (uint64_t)m->extra_history_count) + (UINT64_C(8) << 20);
    sc_bytes = (m->scratch_bytes > 0u) ? m->scratch_bytes : (UINT64_C(4) << 20);
    total   += (m->manifest_version == OPTI_ML_MANIFEST_V2) ? (sc_bytes * 2u) : sc_bytes;

    for (i = 0u; i < m->weight_count && i < OPTI_ML_MAX_WEIGHTS; ++i) {
        char        wpath[576];
        struct stat sb;
        if (snprintf(wpath, sizeof(wpath), "%s/%s/%s", base_dir, pack_id, m->weight_files[i]) <
                (int)sizeof(wpath) &&
            stat(wpath, &sb) == 0 && sb.st_size > 0) {
            uint64_t wsz = (uint64_t)sb.st_size;
            if (wsz > (uint64_t)OPTI_ML_MAX_WEIGHT_BYTES) {
                wsz = (uint64_t)OPTI_ML_MAX_WEIGHT_BYTES;
            }
            total += wsz;
        }
    }
    free(m);
    return total;
}

static uint8_t *read_pack_file(const char *path, size_t max_bytes, size_t *len_out) {
    FILE    *f;
    long     sz;
    uint8_t *buf;

    if (!path || !len_out) {
        return NULL;
    }
    *len_out = 0u;
    f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0 || (size_t)sz > max_bytes || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void destroy_d4rk_vk_resources(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st) {
        return;
    }
    if (st->vk) {
        for (i = 0u; i < 7u; ++i) {
            opti_vk_destroy_compute_pipe(st->vk, &st->d4rk_pipes[i]);
        }
        for (i = 0u; i < 2u; ++i) {
            opti_vk_destroy_image(st->vk, &st->d4rk_hires_imgs[i]);
            opti_vk_destroy_image(st->vk, &st->d4rk_feat_imgs[i]);
        }
        opti_vk_destroy_buffer(st->vk, &st->d4rk_weights_lut);
        opti_vk_destroy_buffer(st->vk, &st->d4rk_act_a);
        opti_vk_destroy_buffer(st->vk, &st->d4rk_act_b);
    }
    memset(st->d4rk_sets, 0, sizeof(st->d4rk_sets));
    st->d4rk_active           = 0u;
    st->d4rk_lut_word_off     = 0u;
    st->d4rk_lut_table_count  = 0u;
    st->d4rk_offsets_word_off = 0u;
}

static void destroy_fsr4i8_vk_resources(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st) {
        return;
    }
    if (st->vk) {
        for (i = 0u; i < OPTI_FSR4I8_SHADER_COUNT; ++i) {
            opti_vk_destroy_compute_pipe(st->vk, &st->fsr4i8_pipes[i]);
        }
        opti_vk_destroy_image(st->vk, &st->fsr4i8_reproj_img);
        for (i = 0u; i < 2u; ++i) {
            opti_vk_destroy_image(st->vk, &st->fsr4i8_rec_imgs[i]);
        }
        opti_vk_destroy_buffer(st->vk, &st->fsr4i8_weights_buf);
        opti_vk_destroy_buffer(st->vk, &st->fsr4i8_scratch_buf);
    }
    memset(st->fsr4i8_sets, 0, sizeof(st->fsr4i8_sets));
    st->fsr4i8_active     = 0u;
    st->fsr4i8_preset_id  = 0u;
    st->fsr4i8_is_synth   = 0u;
    st->fsr4i8_plan_count = 0u;
}

static void destroy_ml_vk_resources(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st || !st->vk) {
        return;
    }
    destroy_d4rk_vk_resources(st);
    destroy_fsr4i8_vk_resources(st);
    for (i = 0u; i < OPTI_ML_MAX_KERNELS; ++i) {
        opti_vk_destroy_compute_pipe(st->vk, &st->ml_pipes[i]);
    }
    for (i = 0u; i < OPTI_ML_MAX_WEIGHTS; ++i) {
        opti_vk_destroy_buffer(st->vk, &st->ml_weights[i]);
    }
    for (i = 0u; i < OPTI_ML_MAX_EXTRA_HIST; ++i) {
        opti_vk_destroy_image(st->vk, &st->ml_extra_hist[i]);
    }
    opti_vk_destroy_buffer(st->vk, &st->ml_scratch);
    opti_vk_destroy_buffer(st->vk, &st->ml_scratch_b);
    memset(st->ml_sets, 0, sizeof(st->ml_sets));
    st->ml_extra_hist_count = 0u;
    st->ml_pass_count       = 0u;
    st->ml_weight_count     = 0u;
    st->ml_pack_loaded      = 0u;
}

static int pack_has_d4rk_model(const char *base_dir, const char *pack_id) {
    char pdir[512];
    if (!base_dir || !base_dir[0] || !pack_id || !safe_token(pack_id, 0)) {
        return 0;
    }
    if (snprintf(pdir, sizeof(pdir), "%s/%s", base_dir, pack_id) >= (int)sizeof(pdir)) {
        return 0;
    }
    return opti_d4rk_dir_has_model(pdir);
}

static int pack_has_fsr4i8_model(const char *base_dir, const char *pack_id) {
    char pdir[512];
    if (!base_dir || !base_dir[0] || !pack_id || !safe_token(pack_id, 0)) {
        return 0;
    }
    if (snprintf(pdir, sizeof(pdir), "%s/%s", base_dir, pack_id) >= (int)sizeof(pdir)) {
        return 0;
    }
    return opti_fsr4i8_dir_has_model(pdir);
}

static uint64_t byo_ml_pack_estimate_vram(const char *dir,
                                          const char *pack,
                                          uint32_t    ow,
                                          uint32_t    oh) {
    if (!dir || !dir[0] || !pack || !pack[0]) {
        return 0u;
    }
    if (pack_has_d4rk_model(dir, pack)) {
        return opti_d4rk_estimate_vram_bytes(ow, oh);
    }
    if (pack_has_fsr4i8_model(dir, pack)) {
        return opti_fsr4i8_estimate_vram_bytes(ow, oh);
    }
    if (pack_manifest_exists(dir, pack)) {
        return opti_ml_estimate_pack_vram_bytes(dir, pack, ow, oh);
    }
    return 0u;
}

static int byo_ml_pack_fits_budget(const OptiBackendInitParams *params,
                                   const char                  *dir,
                                   const char                  *pack,
                                   uint32_t                     ow,
                                   uint32_t                     oh) {
    const uint64_t ml_est = byo_ml_pack_estimate_vram(dir, pack, ow, oh);
    if (ml_est == 0u) {
        return 0;
    }
    if (params && params->vram_budget_bytes > 0u && ml_est > params->vram_budget_bytes) {
        return 0;
    }
    return 1;
}

static void load_d4rk_pack(OptiComputeBackendState *st,
                           const char              *pack_dir,
                           int                      is_custom) {
    static const OptiVkBindingDesc k_in_binds[8] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 3u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER },
        { 4u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER },
        { 5u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 6u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER         },
        { 7u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER         }
    };
    static const OptiVkBindingDesc k_net_binds[3] = {
        { 0u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
        { 2u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }
    };
    static const OptiVkBindingDesc k_rec_binds[11] = {
        { 0u,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 1u,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 2u,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 3u,  (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER },
        { 4u,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 5u,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 6u,  (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER         },
        { 7u,  (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER         },
        { 8u,  (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER         },
        { 9u,  (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          },
        { 10u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          }
    };
    static const OptiVkBindingDesc k_fin_binds[5] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 3u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER },
        { 4u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }
    };
    static const OptiVkBindingDesc k_tok_binds[2] = {
        { 0u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }
    };
    static const char *const k_spv_names[7] = {
        "opti_d4rk_input",
        "opti_d4rk_pre_post",
        "opti_d4rk_attn",
        "opti_d4rk_proj_mlp",
        "opti_d4rk_reconstruct",
        "opti_d4rk_finalize",
        "opti_d4rk_tokfeat"
    };
    OptiD4rkModel   model;
    char            err[48];
    const uint32_t  ow = (st->output_w > 0u) ? st->output_w : 1920u;
    const uint32_t  oh = (st->output_h > 0u) ? st->output_h : 1080u;
    const uint32_t *spv_w[7];
    size_t          spv_n[7];
    uint32_t        i;
    uint32_t        s;

    memset(&model, 0, sizeof(model));
    memset(err, 0, sizeof(err));

    if (opti_d4rk_load_pack_dir(pack_dir, &model, err, sizeof(err)) != 0) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            copy_str_trunc(st->ml_detail, sizeof(st->ml_detail), err[0] ? err : "d4r_k load failed");
        }
        return;
    }

    if (opti_d4rk_make_shape(ow, oh, &st->d4rk_shape) != 0 ||
        opti_d4rk_compute_arena(ow, oh, (uint64_t)model.ssbo_bytes, &st->d4rk_arena) != 0) {
        opti_d4rk_model_free(&model);
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "d4r_k unsupported res");
        }
        return;
    }

    st->custom_pack_found     = 1u;
    st->d4rk_lut_word_off     = model.lut_word_off;
    st->d4rk_lut_table_count  = model.lut_table_count;
    st->d4rk_offsets_word_off = model.offsets_word_off;
    st->vram_bytes            = st->d4rk_arena.total_vram_bytes;

    /* Host / non-libps5vk validation path */
    if (!opti_vk_ctx_is_ready(st->vk) || st->desc_pool == 0u) {
        opti_d4rk_model_free(&model);
        st->d4rk_active                  = 1u;
        st->ml_pack_loaded               = 1u;
        st->ml_fp16_active               = 0u; /* Pure Vulkan 1.1 FP32 FMA; zero 16bit_storage ext needed */
        st->ml_manifest.manifest_version = OPTI_ML_MANIFEST_V2;
        st->ml_manifest.step_count       = OPTI_D4RK_DISPATCH_COUNT;
        st->pass_count                   = OPTI_D4RK_DISPATCH_COUNT;
        copy_str_trunc(st->ml_manifest.arch_tag, sizeof(st->ml_manifest.arch_tag), "d4r_k");
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "d4r_k 11L (%utbl)", (unsigned)st->d4rk_lut_table_count);
        return;
    }

    /* Require all 7 embedded Vulkan 1.1 Preset K SPIR-V modules */
    for (i = 0u; i < 7u; ++i) {
        spv_w[i] = NULL;
        spv_n[i] = 0u;
        if (!find_embedded_spv(k_spv_names[i], &spv_w[i], &spv_n[i]) || !spv_w[i] || spv_n[i] == 0u) {
            opti_d4rk_model_free(&model);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "missing spv %.26s", k_spv_names[i]);
            }
            return;
        }
    }

    /* Allocate 2x hi-res 2x2-packed RGBA16F + 2x token feature RGBA16F + 3 SSBOs (all <= 128 MiB) */
    for (i = 0u; i < 2u; ++i) {
        if (opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                    1, 1, &st->d4rk_hires_imgs[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, st->d4rk_shape.tok_w, st->d4rk_shape.tok_h,
                                    (uint32_t)OPTI_VK_FMT_RGBA16F,
                                    1, 1, &st->d4rk_feat_imgs[i]) != 0) {
            opti_d4rk_model_free(&model);
            destroy_d4rk_vk_resources(st);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "d4r_k OOM (need %uM)",
                         (unsigned)((st->d4rk_arena.total_vram_bytes + (UINT64_C(1) << 19)) >> 20));
            }
            return;
        }
    }

    if (opti_vk_create_buffer(st->vk, (uint64_t)model.ssbo_bytes, 0, 1, &st->d4rk_weights_lut) != 0 ||
        opti_vk_create_buffer(st->vk, st->d4rk_arena.act_a_bytes, 0, 1, &st->d4rk_act_a) != 0 ||
        opti_vk_create_buffer(st->vk, st->d4rk_arena.act_b_bytes, 0, 1, &st->d4rk_act_b) != 0) {
        opti_d4rk_model_free(&model);
        destroy_d4rk_vk_resources(st);
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "d4r_k OOM (need %uM)",
                     (unsigned)((st->d4rk_arena.total_vram_bytes + (UINT64_C(1) << 19)) >> 20));
        }
        return;
    }

    memcpy(st->d4rk_weights_lut.mapped, model.ssbo_blob, model.ssbo_bytes);
    opti_ps5vk_flush_cache(st->d4rk_weights_lut.mapped, model.ssbo_bytes);
    opti_d4rk_model_free(&model);

    /* Compile all 7 Vulkan 1.1 compute pipelines */
    if (opti_vk_create_compute_pipe(st->vk, spv_w[0], spv_n[0], k_in_binds,  8u, 64u, &st->d4rk_pipes[0]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[1], spv_n[1], k_net_binds, 3u, 64u, &st->d4rk_pipes[1]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[2], spv_n[2], k_net_binds, 3u, 64u, &st->d4rk_pipes[2]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[3], spv_n[3], k_net_binds, 3u, 64u, &st->d4rk_pipes[3]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[4], spv_n[4], k_rec_binds, 11u, 64u, &st->d4rk_pipes[4]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[5], spv_n[5], k_fin_binds, 5u, 0u,  &st->d4rk_pipes[5]) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_w[6], spv_n[6], k_tok_binds, 2u, 64u, &st->d4rk_pipes[6]) != 0) {
        destroy_d4rk_vk_resources(st);
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "d4r_k pipe compile failed");
        }
        return;
    }

    /* Allocate & bind 8 ring slots x 7 pipelines = 56 descriptor sets */
    for (s = 0u; s < OPTI_GPU_RING_SLOTS; ++s) {
        const uint32_t  cur_h  = s & 1u;
        const uint32_t  prev_h = cur_h ^ 1u;
        OptiVkDescWrite w_in[8];
        OptiVkDescWrite w_net[3];
        OptiVkDescWrite w_rec[11];
        OptiVkDescWrite w_fin[5];
        OptiVkDescWrite w_tok[2];

        memset(w_in, 0, sizeof(w_in));
        w_in[0].binding = 0u; w_in[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_in[0].img = &st->raw_imgs[2];
        w_in[1].binding = 1u; w_in[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_in[1].img = &st->raw_imgs[1];
        w_in[2].binding = 2u; w_in[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_in[2].img = &st->raw_imgs[0];
        w_in[3].binding = 3u; w_in[3].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; w_in[3].img = &st->hist_imgs[prev_h];
        w_in[4].binding = 4u; w_in[4].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; w_in[4].img = &st->d4rk_feat_imgs[prev_h];
        w_in[5].binding = 5u; w_in[5].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_in[5].img = &st->exp_img;
        w_in[6].binding = 6u; w_in[6].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER;         w_in[6].buf = &st->ubo_bufs[s];
        w_in[7].binding = 7u; w_in[7].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;         w_in[7].buf = &st->d4rk_act_a;

        memset(w_net, 0, sizeof(w_net));
        w_net[0].binding = 0u; w_net[0].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_net[0].buf = &st->d4rk_act_a;
        w_net[1].binding = 1u; w_net[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_net[1].buf = &st->d4rk_weights_lut;
        w_net[2].binding = 2u; w_net[2].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_net[2].buf = &st->d4rk_act_b;

        memset(w_rec, 0, sizeof(w_rec));
        w_rec[0].binding  = 0u;  w_rec[0].kind  = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_rec[0].img  = &st->raw_imgs[2];
        w_rec[1].binding  = 1u;  w_rec[1].kind  = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_rec[1].img  = &st->raw_imgs[1];
        w_rec[2].binding  = 2u;  w_rec[2].kind  = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_rec[2].img  = &st->raw_imgs[0];
        w_rec[3].binding  = 3u;  w_rec[3].kind  = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; w_rec[3].img  = &st->hist_imgs[prev_h];
        w_rec[4].binding  = 4u;  w_rec[4].kind  = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_rec[4].img  = &st->d4rk_hires_imgs[prev_h];
        w_rec[5].binding  = 5u;  w_rec[5].kind  = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_rec[5].img  = &st->exp_img;
        w_rec[6].binding  = 6u;  w_rec[6].kind  = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER;         w_rec[6].buf  = &st->ubo_bufs[s];
        w_rec[7].binding  = 7u;  w_rec[7].kind  = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;         w_rec[7].buf  = &st->d4rk_act_a;
        w_rec[8].binding  = 8u;  w_rec[8].kind  = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;         w_rec[8].buf  = &st->d4rk_weights_lut;
        w_rec[9].binding  = 9u;  w_rec[9].kind  = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          w_rec[9].img  = &st->hist_imgs[cur_h];
        w_rec[10].binding = 10u; w_rec[10].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          w_rec[10].img = &st->d4rk_hires_imgs[cur_h];

        memset(w_fin, 0, sizeof(w_fin));
        w_fin[0].binding = 0u; w_fin[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_fin[0].img = &st->hist_imgs[cur_h];
        w_fin[1].binding = 1u; w_fin[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_fin[1].img = &st->raw_imgs[2];
        w_fin[2].binding = 2u; w_fin[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_fin[2].img = &st->exp_img;
        w_fin[3].binding = 3u; w_fin[3].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER; w_fin[3].buf = &st->ubo_bufs[s];
        w_fin[4].binding = 4u; w_fin[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  w_fin[4].img = &st->raw_imgs[3];

        memset(w_tok, 0, sizeof(w_tok));
        w_tok[0].binding = 0u; w_tok[0].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_tok[0].buf = &st->d4rk_act_a;
        w_tok[1].binding = 1u; w_tok[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  w_tok[1].img = &st->d4rk_feat_imgs[cur_h];

        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[0], w_in,  8u,  &st->d4rk_sets[s][0]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[1], w_net, 3u,  &st->d4rk_sets[s][1]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[2], w_net, 3u,  &st->d4rk_sets[s][2]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[3], w_net, 3u,  &st->d4rk_sets[s][3]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[4], w_rec, 11u, &st->d4rk_sets[s][4]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[5], w_fin, 5u,  &st->d4rk_sets[s][5]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->d4rk_pipes[6], w_tok, 2u,  &st->d4rk_sets[s][6]) != 0) {
            destroy_d4rk_vk_resources(st);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "d4r_k desc alloc failed");
            }
            return;
        }
    }

    st->d4rk_active                  = 1u;
    st->ml_pack_loaded               = 1u;
    st->ml_fp16_active               = 0u;
    st->ml_manifest.manifest_version = OPTI_ML_MANIFEST_V2;
    st->ml_manifest.step_count       = OPTI_D4RK_DISPATCH_COUNT;
    st->pass_count                   = OPTI_D4RK_DISPATCH_COUNT;
    copy_str_trunc(st->ml_manifest.arch_tag, sizeof(st->ml_manifest.arch_tag), "d4r_k");
    snprintf(st->ml_detail, sizeof(st->ml_detail),
             "d4r_k 11L (%utbl)", (unsigned)st->d4rk_lut_table_count);
}

static void load_fsr4i8_pack(OptiComputeBackendState *st,
                             const char              *pack_dir,
                             int                      is_custom) {
    static const OptiVkBindingDesc k_pre_binds[10] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[2] color       */
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[1] depth       */
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[0] mv          */
        { 3u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER }, /* hist_imgs[prev_h]       */
        { 4u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER }, /* fsr4i8_rec_imgs[prev_h] */
        { 5u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* exp_img                 */
        { 6u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER         }, /* ubo_bufs[s]             */
        { 7u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          }, /* fsr4i8_reproj_img       */
        { 8u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER         }, /* fsr4i8_weights_buf      */
        { 9u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER         }  /* fsr4i8_scratch_buf      */
    };
    static const OptiVkBindingDesc k_net_binds[2] = {
        { 0u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }, /* fsr4i8_weights_buf */
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }  /* fsr4i8_scratch_buf */
    };
    static const OptiVkBindingDesc k_post_binds[9] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  }, /* raw_imgs[2] color      */
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  }, /* fsr4i8_reproj_img      */
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  }, /* exp_img                */
        { 3u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER }, /* ubo_bufs[s]            */
        { 4u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }, /* raw_imgs[3] output     */
        { 5u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }, /* hist_imgs[cur_h]       */
        { 6u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }, /* fsr4i8_rec_imgs[cur_h] */
        { 7u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }, /* fsr4i8_weights_buf     */
        { 8u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }  /* fsr4i8_scratch_buf     */
    };
    static const char *const k_spv_names[OPTI_FSR4I8_SHADER_COUNT] = {
        "opti_fsr4i8_pre",
        "opti_fsr4i8_cnb",
        "opti_fsr4i8_conv2s2",
        "opti_fsr4i8_fnb",
        "opti_fsr4i8_fnb_ct2d",
        "opti_fsr4i8_post"
    };
    OptiFsr4i8Model model;
    char            err[48];
    const uint32_t  ow = (st->output_w > 0u) ? st->output_w : 1920u;
    const uint32_t  oh = (st->output_h > 0u) ? st->output_h : 1080u;
    const uint32_t *spv_w[OPTI_FSR4I8_SHADER_COUNT];
    size_t          spv_n[OPTI_FSR4I8_SHADER_COUNT];
    uint32_t        plan_n;
    uint32_t        i;
    uint32_t        s;

    memset(&model, 0, sizeof(model));
    memset(err, 0, sizeof(err));

    if (opti_fsr4i8_load_pack_dir(pack_dir, &model, err, sizeof(err)) != 0) {
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "fsr4i8",
                       "pack load failed (%s): %s", pack_dir, err[0] ? err : "invalid");
        copy_str_trunc(st->ml_detail, sizeof(st->ml_detail), err[0] ? err : "fsr4_i8 load failed");
        if (is_custom) {
            st->ml_fail_closed = 1u;
        }
        return;
    }

    if (opti_fsr4i8_compute_arena(ow, oh, &st->fsr4i8_arena) != 0) {
        opti_fsr4i8_model_free(&model);
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "fsr4i8",
                       "unsupported output res %ux%u", (unsigned)ow, (unsigned)oh);
        snprintf(st->ml_detail, sizeof(st->ml_detail), "fsr4_i8 unsupported res");
        if (is_custom) {
            st->ml_fail_closed = 1u;
        }
        return;
    }

    plan_n = opti_fsr4i8_build_plan(&model, &st->fsr4i8_arena, st->fsr4i8_plan);
    if (plan_n != OPTI_FSR4I8_PASS_COUNT) {
        opti_fsr4i8_model_free(&model);
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "fsr4i8",
                       "dispatch plan build failed (got %u passes)", (unsigned)plan_n);
        snprintf(st->ml_detail, sizeof(st->ml_detail), "fsr4_i8 plan build failed");
        if (is_custom) {
            st->ml_fail_closed = 1u;
        }
        return;
    }

    st->custom_pack_found = 1u;
    st->fsr4i8_preset_id  = (uint8_t)(model.preset_id & 0xFFu);
    st->fsr4i8_is_synth   = model.is_synth;
    st->fsr4i8_plan_count = plan_n;
    st->vram_bytes        = st->fsr4i8_arena.total_vram_bytes;

    /* Host / non-libps5vk validation path */
    if (!opti_vk_ctx_is_ready(st->vk) || st->desc_pool == 0u) {
        const char *pname = opti_fsr4i8_preset_name(model.preset_id);
        opti_fsr4i8_model_free(&model);
        st->fsr4i8_active                = 1u;
        st->mu_law_mode                  = 1u;
        st->ml_pack_loaded               = 1u;
        st->ml_fp16_active               = 1u;
        st->ml_manifest.manifest_version = OPTI_ML_MANIFEST_V2;
        st->ml_manifest.step_count       = OPTI_FSR4I8_PASS_COUNT;
        st->pass_count                   = OPTI_FSR4I8_PASS_COUNT;
        copy_str_trunc(st->ml_manifest.arch_tag, sizeof(st->ml_manifest.arch_tag), "fsr4_i8");
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "FSR4-i8 FP16-PkFMA (%s, 14p)", pname);
        return;
    }

    opti_core_logf((uint8_t)OPTI_LOG_INFO, "fsr4i8",
                   "loading preset=%s out=%ux%u scratch=%u MiB total_vram=%u MiB",
                   opti_fsr4i8_preset_name(model.preset_id),
                   (unsigned)ow, (unsigned)oh,
                   (unsigned)((st->fsr4i8_arena.scratch_bytes + (UINT64_C(1) << 19)) >> 20),
                   (unsigned)((st->fsr4i8_arena.total_vram_bytes + (UINT64_C(1) << 19)) >> 20));

    /* Require all 6 embedded Vulkan 1.1 Wave32 FSR4-i8 SPIR-V modules */
    for (i = 0u; i < OPTI_FSR4I8_SHADER_COUNT; ++i) {
        spv_w[i] = NULL;
        spv_n[i] = 0u;
        if (!find_embedded_spv(k_spv_names[i], &spv_w[i], &spv_n[i]) || !spv_w[i] || spv_n[i] == 0u) {
            opti_fsr4i8_model_free(&model);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "fsr4i8",
                           "missing embedded SPV [%u] %s", (unsigned)i, k_spv_names[i]);
            snprintf(st->ml_detail, sizeof(st->ml_detail), "missing spv %.26s", k_spv_names[i]);
            if (is_custom) {
                st->ml_fail_closed = 1u;
            }
            return;
        }
    }

    /* Allocate reprojected history RGBA16F + 2x recurrent RGBA8 + weights SSBO + scratch SSBO (<= 128 MiB) */
    if (opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                1, 1, &st->fsr4i8_reproj_img) != 0 ||
        opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA8,
                                1, 1, &st->fsr4i8_rec_imgs[0]) != 0 ||
        opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA8,
                                1, 1, &st->fsr4i8_rec_imgs[1]) != 0 ||
        opti_vk_create_buffer(st->vk, (uint64_t)model.ssbo_bytes, 0, 1, &st->fsr4i8_weights_buf) != 0 ||
        opti_vk_create_buffer_ex(st->vk, st->fsr4i8_arena.scratch_bytes, 0, 1, 0, &st->fsr4i8_scratch_buf) != 0) {
        const unsigned need_mib =
            (unsigned)((st->fsr4i8_arena.total_vram_bytes + (UINT64_C(1) << 19)) >> 20);
        opti_fsr4i8_model_free(&model);
        destroy_fsr4i8_vk_resources(st);
        opti_core_logf((uint8_t)OPTI_LOG_ERROR, "fsr4i8",
                       "VRAM allocation failed (need %u MiB)", need_mib);
        snprintf(st->ml_detail, sizeof(st->ml_detail), "fsr4_i8 OOM (need %uM)", need_mib);
        if (is_custom) {
            st->ml_fail_closed = 1u;
        }
        return;
    }

    memcpy(st->fsr4i8_weights_buf.mapped, model.ssbo_blob, model.ssbo_bytes);
    opti_ps5vk_flush_cache(st->fsr4i8_weights_buf.mapped, model.ssbo_bytes);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "fsr4i8",
                   "VRAM alloc & weights upload OK (%zu B); compiling 6 Wave32 pipelines...",
                   model.ssbo_bytes);
    {
        static const uint32_t k_bind_counts[OPTI_FSR4I8_SHADER_COUNT] = {
            10u, 2u, 2u, 2u, 2u, 9u
        };
        const OptiVkBindingDesc *const k_bind_tables[OPTI_FSR4I8_SHADER_COUNT] = {
            k_pre_binds, k_net_binds, k_net_binds, k_net_binds, k_net_binds, k_post_binds
        };
        const char *pname = opti_fsr4i8_preset_name(model.preset_id);
        opti_fsr4i8_model_free(&model);

        /* Compile all 6 Vulkan 1.1 Wave32 compute pipelines (112 B push constants) */
        for (i = 0u; i < OPTI_FSR4I8_SHADER_COUNT; ++i) {
            const int prc = opti_vk_create_compute_pipe(st->vk,
                                                        spv_w[i],
                                                        spv_n[i],
                                                        k_bind_tables[i],
                                                        k_bind_counts[i],
                                                        (uint32_t)sizeof(OptiFsr4i8Push),
                                                        &st->fsr4i8_pipes[i]);
            if (prc != 0) {
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "fsr4i8",
                               "pipeline [%u/6] %s compile failed (rc=%d)",
                               (unsigned)i, k_spv_names[i], prc);
                destroy_fsr4i8_vk_resources(st);
                snprintf(st->ml_detail, sizeof(st->ml_detail),
                         "fsr4_i8 pipe%u fail (%d)", (unsigned)i, prc);
                if (is_custom) {
                    st->ml_fail_closed = 1u;
                }
                return;
            }
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "fsr4i8",
                           "pipeline [%u/6] %s compiled OK (%zu words)",
                           (unsigned)(i + 1u), k_spv_names[i], spv_n[i]);
        }

        /* Allocate & bind 8 ring slots x 6 pipelines = 48 descriptor sets */
        for (s = 0u; s < OPTI_GPU_RING_SLOTS; ++s) {
            const uint32_t  cur_h  = s & 1u;
            const uint32_t  prev_h = cur_h ^ 1u;
            OptiVkDescWrite w_pre[10];
            OptiVkDescWrite w_net[2];
            OptiVkDescWrite w_post[9];

            memset(w_pre, 0, sizeof(w_pre));
            w_pre[0].binding = 0u; w_pre[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_pre[0].img = &st->raw_imgs[2];
            w_pre[1].binding = 1u; w_pre[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_pre[1].img = &st->raw_imgs[1];
            w_pre[2].binding = 2u; w_pre[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_pre[2].img = &st->raw_imgs[0];
            w_pre[3].binding = 3u; w_pre[3].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; w_pre[3].img = &st->hist_imgs[prev_h];
            w_pre[4].binding = 4u; w_pre[4].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; w_pre[4].img = &st->fsr4i8_rec_imgs[prev_h];
            w_pre[5].binding = 5u; w_pre[5].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          w_pre[5].img = &st->exp_img;
            w_pre[6].binding = 6u; w_pre[6].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER;         w_pre[6].buf = &st->ubo_bufs[s];
            w_pre[7].binding = 7u; w_pre[7].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          w_pre[7].img = &st->fsr4i8_reproj_img;
            w_pre[8].binding = 8u; w_pre[8].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;         w_pre[8].buf = &st->fsr4i8_weights_buf;
            w_pre[9].binding = 9u; w_pre[9].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;         w_pre[9].buf = &st->fsr4i8_scratch_buf;

            memset(w_net, 0, sizeof(w_net));
            w_net[0].binding = 0u; w_net[0].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_net[0].buf = &st->fsr4i8_weights_buf;
            w_net[1].binding = 1u; w_net[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_net[1].buf = &st->fsr4i8_scratch_buf;

            memset(w_post, 0, sizeof(w_post));
            w_post[0].binding = 0u; w_post[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_post[0].img = &st->raw_imgs[2];
            w_post[1].binding = 1u; w_post[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_post[1].img = &st->fsr4i8_reproj_img;
            w_post[2].binding = 2u; w_post[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  w_post[2].img = &st->exp_img;
            w_post[3].binding = 3u; w_post[3].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER; w_post[3].buf = &st->ubo_bufs[s];
            w_post[4].binding = 4u; w_post[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  w_post[4].img = &st->raw_imgs[3];
            w_post[5].binding = 5u; w_post[5].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  w_post[5].img = &st->hist_imgs[cur_h];
            w_post[6].binding = 6u; w_post[6].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  w_post[6].img = &st->fsr4i8_rec_imgs[cur_h];
            w_post[7].binding = 7u; w_post[7].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_post[7].buf = &st->fsr4i8_weights_buf;
            w_post[8].binding = 8u; w_post[8].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; w_post[8].buf = &st->fsr4i8_scratch_buf;

            if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[0], w_pre,  10u, &st->fsr4i8_sets[s][0]) != 0 ||
                opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[1], w_net,   2u, &st->fsr4i8_sets[s][1]) != 0 ||
                opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[2], w_net,   2u, &st->fsr4i8_sets[s][2]) != 0 ||
                opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[3], w_net,   2u, &st->fsr4i8_sets[s][3]) != 0 ||
                opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[4], w_net,   2u, &st->fsr4i8_sets[s][4]) != 0 ||
                opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->fsr4i8_pipes[5], w_post,  9u, &st->fsr4i8_sets[s][5]) != 0) {
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "fsr4i8",
                               "descriptor set alloc failed on ring slot %u", (unsigned)s);
                destroy_fsr4i8_vk_resources(st);
                snprintf(st->ml_detail, sizeof(st->ml_detail), "fsr4_i8 desc alloc failed");
                if (is_custom) {
                    st->ml_fail_closed = 1u;
                }
                return;
            }
        }

        st->fsr4i8_active                = 1u;
        st->mu_law_mode                  = 1u;
        st->ml_pack_loaded               = 1u;
        st->ml_fp16_active               = 1u;
        st->ml_manifest.manifest_version = OPTI_ML_MANIFEST_V2;
        st->ml_manifest.step_count       = OPTI_FSR4I8_PASS_COUNT;
        st->pass_count                   = OPTI_FSR4I8_PASS_COUNT;
        copy_str_trunc(st->ml_manifest.arch_tag, sizeof(st->ml_manifest.arch_tag), "fsr4_i8");
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "FSR4-i8 FP16-PkFMA (%s, 14p)", pname);
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "fsr4i8",
                       "ready: %s (%u desc sets bound)", st->ml_detail,
                       (unsigned)(OPTI_GPU_RING_SLOTS * OPTI_FSR4I8_SHADER_COUNT));
    }
}

/*
 * Loads an optional disk-hosted Custom ML v1 (pass0..15), v2 (kernel0..15 +
 * step0..127 + unified FP16 weights SSBO + ping-pong scratch_a/b), or native
 * countervolts/d4r Preset K (raw D4RK0002 or packed D4RKP501) pack.
 * Strictly honours require_fp16 = 1 (failing closed with human-readable detail
 * when libps5vk does not expose FP16 storage/arithmetic).
 */
static void load_ml_chain_pack(OptiComputeBackendState *st,
                               const char              *base_dir,
                               const char              *pack_name) {
    char        pack_dir[448];
    char        manifest_path[512];
    struct stat sb;
    uint64_t    scratch_bytes;
    uint8_t     dev_fp16;
    uint32_t    i;
    int         is_custom;
    int         is_v2;

    if (!st) {
        return;
    }
    is_custom          = (st->type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML) ? 1 : 0;
    st->ml_pack_loaded = 0u;
    st->ml_fp16_active = 0u;
    st->ml_fail_closed = 0u;
    st->d4rk_active    = 0u;
    st->fsr4i8_active  = 0u;
    st->ml_detail[0]   = '\0';

    if (!base_dir || !base_dir[0] || !pack_name || !safe_token(pack_name, 0)) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "no custom pack configured");
        }
        return;
    }
    if (snprintf(pack_dir, sizeof(pack_dir), "%s/%s", base_dir, pack_name) >= (int)sizeof(pack_dir) ||
        snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.ini", pack_dir) >= (int)sizeof(manifest_path)) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "pack path too long");
        }
        return;
    }

    /* Native countervolts/d4r Preset K auto-detect (works with raw D4RK0002 OR packed D4RKP501!) */
    if (opti_d4rk_dir_has_model(pack_dir)) {
        load_d4rk_pack(st, pack_dir, is_custom);
        return;
    }

    /* Clean-room BYO AMD FSR 4 INT8 (FSR4P501) auto-detect (works with or without manifest.ini) */
    if (opti_fsr4i8_dir_has_model(pack_dir)) {
        load_fsr4i8_pack(st, pack_dir, is_custom);
        return;
    }

    if (stat(manifest_path, &sb) != 0) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "pack missing: %.30s", pack_name);
        }
        return;
    }
    st->custom_pack_found = 1u;

    if (opti_ml_parse_manifest_file(manifest_path, &st->ml_manifest) != 0) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "invalid manifest: %.26s", pack_name);
        }
        return;
    }

    /* Manifest explicitly declaring arch_tag = d4r_k must pass strict d4r loader (fail closed if corrupt) */
    if (strcmp(st->ml_manifest.arch_tag, "d4r_k") == 0) {
        load_d4rk_pack(st, pack_dir, is_custom);
        return;
    }
    if (strcmp(st->ml_manifest.arch_tag, "fsr4_i8") == 0) {
        load_fsr4i8_pack(st, pack_dir, is_custom);
        return;
    }

    dev_fp16 = (st->vk && (opti_vk_ctx_fp16_storage_ready(st->vk) ||
                           opti_vk_ctx_fp16_arith_ready(st->vk)))
                   ? 1u
                   : 0u;
    if (st->ml_manifest.require_fp16 != 0u && !dev_fp16) {
        st->ml_fail_closed = 1u;
        st->ml_pack_loaded = 0u;
        st->ml_fp16_active = 0u;
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "FP16 required by %.24s", st->ml_manifest.arch_tag);
        return;
    }

    is_v2 = (st->ml_manifest.manifest_version == OPTI_ML_MANIFEST_V2) ? 1 : 0;

    /* Host / non-libps5vk validation path (enables full manifest + asset verification in tests) */
    if (!opti_vk_ctx_is_ready(st->vk) || st->desc_pool == 0u) {
        for (i = 0u; i < st->ml_manifest.weight_count; ++i) {
            char        fpath[576];
            struct stat wsb;
            if (snprintf(fpath, sizeof(fpath), "%s/%s/%s",
                         base_dir, pack_name, st->ml_manifest.weight_files[i]) >= (int)sizeof(fpath) ||
                stat(fpath, &wsb) != 0 || wsb.st_size <= 0 ||
                (uint64_t)wsb.st_size > (uint64_t)OPTI_ML_MAX_WEIGHT_BYTES) {
                if (is_custom) {
                    st->ml_fail_closed = 1u;
                    snprintf(st->ml_detail, sizeof(st->ml_detail),
                             "missing/oversized weight%u", (unsigned)i);
                }
                return;
            }
        }
        for (i = 0u; i < st->ml_manifest.kernel_count; ++i) {
            const char *kname = st->ml_manifest.kernel_files[i];
            if (kname[0] == '\0') {
                continue;
            }
            if (strncmp(kname, "builtin:", 8u) == 0) {
#ifdef OPTI_HAVE_SHADERS_SPV
                if (!find_embedded_spv(kname + 8u, NULL, NULL)) {
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail),
                                 "unknown builtin: %.28s", kname + 8u);
                    }
                    return;
                }
#endif
            } else {
                char     fpath[576];
                size_t   flen = 0u;
                uint8_t *raw;
                uint32_t magic = 0u;
                if (snprintf(fpath, sizeof(fpath), "%s/%s/%s",
                             base_dir, pack_name, kname) >= (int)sizeof(fpath)) {
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail), "kernel path too long");
                    }
                    return;
                }
                raw = read_pack_file(fpath, OPTI_ML_MAX_SPV_BYTES, &flen);
                if (raw && flen >= 20u && (flen & 3u) == 0u) {
                    memcpy(&magic, raw, 4u);
                }
                free(raw);
                if (magic != 0x07230203u) {
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail),
                                 "invalid spv: %.32s", kname);
                    }
                    return;
                }
            }
        }
        st->ml_pass_count   = st->ml_manifest.kernel_count;
        st->ml_weight_count = st->ml_manifest.weight_count;
        st->ml_pack_loaded  = 1u;
        st->ml_fp16_active  = dev_fp16;
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "v%u %.12s %u st (%s)",
                 (unsigned)(st->ml_manifest.manifest_version & 0xFu),
                 st->ml_manifest.arch_tag,
                 (unsigned)(st->ml_manifest.step_count & 0xFFu),
                 dev_fp16 ? "FP16" : "FP32");
        return;
    }

    /* Real PS5 libps5vk Vulkan allocation & pipeline compilation path */
    scratch_bytes = (st->ml_manifest.scratch_bytes > 0u)
                        ? st->ml_manifest.scratch_bytes
                        : (UINT64_C(4) << 20);
    if (scratch_bytes > (uint64_t)OPTI_ML_MAX_SCRATCH_BYTES) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "scratch_bytes exceeds cap");
        }
        return;
    }
    if (opti_vk_create_buffer(st->vk, scratch_bytes, 0, 1, &st->ml_scratch) != 0) {
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "OOM allocating scratch_a");
        }
        return;
    }
    if (is_v2 && opti_vk_create_buffer(st->vk, scratch_bytes, 0, 1, &st->ml_scratch_b) != 0) {
        destroy_ml_vk_resources(st);
        if (is_custom) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "OOM allocating scratch_b");
        }
        return;
    }

    /* Optional extra temporal RGBA16F history targets requested by manifest */
    {
        const uint32_t ow = st->output_w > 0u ? st->output_w : 1920u;
        const uint32_t oh = st->output_h > 0u ? st->output_h : 1080u;
        for (i = 0u; i < st->ml_manifest.extra_history_count && i < OPTI_ML_MAX_EXTRA_HIST; ++i) {
            if (opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                        1, 1, &st->ml_extra_hist[i]) != 0) {
                destroy_ml_vk_resources(st);
                if (is_custom) {
                    st->ml_fail_closed = 1u;
                    snprintf(st->ml_detail, sizeof(st->ml_detail), "OOM extra history %u", (unsigned)i);
                }
                return;
            }
            st->ml_extra_hist_count++;
        }
    }

    /* Load FP16 weights SSBO(s) up to 32 MiB each */
    for (i = 0u; i < st->ml_manifest.weight_count; ++i) {
        char     fpath[576];
        size_t   flen = 0u;
        uint8_t *raw;
        if (snprintf(fpath, sizeof(fpath), "%s/%s/%s",
                     base_dir, pack_name, st->ml_manifest.weight_files[i]) >= (int)sizeof(fpath)) {
            destroy_ml_vk_resources(st);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "weight path too long");
            }
            return;
        }
        raw = read_pack_file(fpath, OPTI_ML_MAX_WEIGHT_BYTES, &flen);
        if (!raw || flen == 0u) {
            free(raw);
            destroy_ml_vk_resources(st);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "missing weight%u", (unsigned)i);
            }
            return;
        }
        if (opti_vk_create_buffer(st->vk, (uint64_t)flen, 0, 1, &st->ml_weights[i]) != 0) {
            free(raw);
            destroy_ml_vk_resources(st);
            if (is_custom) {
                st->ml_fail_closed = 1u;
                snprintf(st->ml_detail, sizeof(st->ml_detail), "OOM weight%u", (unsigned)i);
            }
            return;
        }
        memcpy(st->ml_weights[i].mapped, raw, flen);
        opti_ps5vk_flush_cache(st->ml_weights[i].mapped, flen);
        free(raw);
        st->ml_weight_count++;
    }

    /* Compile unique kernels (builtin:<name> or external <file>.spv) & bind descriptors */
    {
        static const OptiVkBindingDesc k_ml_v2_binds[OPTI_ML_V2_BINDING_COUNT] = {
            { OPTI_ML_BIND_COLOR,     (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
            { OPTI_ML_BIND_DEPTH,     (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
            { OPTI_ML_BIND_MV,        (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
            { OPTI_ML_BIND_HIST_PREV, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
            { OPTI_ML_BIND_OUTPUT,    (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  },
            { OPTI_ML_BIND_UBO,       (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER },
            { OPTI_ML_BIND_SCRATCH_A, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
            { OPTI_ML_BIND_WEIGHTS,   (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
            { OPTI_ML_BIND_SCRATCH_B, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER },
            { OPTI_ML_BIND_HIST_CUR,  (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  },
            { OPTI_ML_BIND_EXPOSURE,  (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
            { OPTI_ML_BIND_SAMPLER,   (uint32_t)OPTI_VK_BIND_SAMPLER        }
        };

        for (i = 0u; i < st->ml_manifest.kernel_count; ++i) {
            const char     *kname = st->ml_manifest.kernel_files[i];
            const uint32_t *words = NULL;
            size_t          wcnt  = 0u;
            uint8_t        *raw   = NULL;
            OptiVkDescWrite dw[OPTI_ML_V2_BINDING_COUNT];
            uint32_t        nw;
            uint32_t        push_sz;
            uint32_t        s;

            if (kname[0] == '\0') {
                continue;
            }
            if (strncmp(kname, "builtin:", 8u) == 0) {
                if (!find_embedded_spv(kname + 8u, &words, &wcnt) || !words || wcnt == 0u) {
                    destroy_ml_vk_resources(st);
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail),
                                 "missing builtin %.28s", kname + 8u);
                    }
                    return;
                }
            } else {
                char   fpath[576];
                size_t flen = 0u;
                if (snprintf(fpath, sizeof(fpath), "%s/%s/%s",
                             base_dir, pack_name, kname) >= (int)sizeof(fpath)) {
                    destroy_ml_vk_resources(st);
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail), "kernel path too long");
                    }
                    return;
                }
                raw = read_pack_file(fpath, OPTI_ML_MAX_SPV_BYTES, &flen);
                if (!raw || flen < 20u || (flen & 3u) != 0u) {
                    free(raw);
                    destroy_ml_vk_resources(st);
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail), "missing spv %.30s", kname);
                    }
                    return;
                }
                words = (const uint32_t *)(const void *)raw;
                wcnt  = flen / 4u;
                if (words[0] != 0x07230203u) {
                    free(raw);
                    destroy_ml_vk_resources(st);
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail), "bad spv magic %.28s", kname);
                    }
                    return;
                }
            }

            nw      = is_v2 ? OPTI_ML_V2_BINDING_COUNT : ((st->ml_weight_count > 0u) ? 8u : 7u);
            push_sz = is_v2 ? OPTI_ML_PUSH_MAX_BYTES : 0u;
            if (opti_vk_create_compute_pipe(st->vk, words, wcnt,
                                            k_ml_v2_binds, nw, push_sz, &st->ml_pipes[i]) != 0) {
                free(raw);
                destroy_ml_vk_resources(st);
                if (is_custom) {
                    st->ml_fail_closed = 1u;
                    snprintf(st->ml_detail, sizeof(st->ml_detail), "pipe compile failed k%u", (unsigned)i);
                }
                return;
            }
            free(raw);

            /* Allocate per-ring-slot descriptor sets (8 slots x kernel_count <= 128 sets) */
            for (s = 0u; s < OPTI_GPU_RING_SLOTS; ++s) {
                const uint32_t cur_h  = s & 1u;
                const uint32_t prev_h = cur_h ^ 1u;
                memset(dw, 0, sizeof(dw));
                dw[0].binding = OPTI_ML_BIND_COLOR;     dw[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  dw[0].img = &st->raw_imgs[2];
                dw[1].binding = OPTI_ML_BIND_DEPTH;     dw[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  dw[1].img = &st->raw_imgs[1];
                dw[2].binding = OPTI_ML_BIND_MV;        dw[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  dw[2].img = &st->raw_imgs[0];
                dw[3].binding = OPTI_ML_BIND_HIST_PREV; dw[3].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  dw[3].img = &st->hist_imgs[prev_h];
                dw[4].binding = OPTI_ML_BIND_OUTPUT;    dw[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  dw[4].img = &st->raw_imgs[3];
                dw[5].binding = OPTI_ML_BIND_UBO;       dw[5].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER; dw[5].buf = &st->ubo_bufs[s];
                dw[6].binding = OPTI_ML_BIND_SCRATCH_A; dw[6].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; dw[6].buf = &st->ml_scratch;
                if (nw >= 8u) {
                    const uint32_t wi = is_v2 ? 0u
                                              : ((i < st->ml_weight_count) ? i : (st->ml_weight_count - 1u));
                    dw[7].binding = OPTI_ML_BIND_WEIGHTS;
                    dw[7].kind    = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER;
                    dw[7].buf     = (st->ml_weight_count > 0u) ? &st->ml_weights[wi] : &st->ml_scratch;
                }
                if (is_v2) {
                    dw[8].binding  = OPTI_ML_BIND_SCRATCH_B; dw[8].kind  = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; dw[8].buf  = &st->ml_scratch_b;
                    dw[9].binding  = OPTI_ML_BIND_HIST_CUR;  dw[9].kind  = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  dw[9].img  = &st->hist_imgs[cur_h];
                    dw[10].binding = OPTI_ML_BIND_EXPOSURE;  dw[10].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  dw[10].img = &st->exp_img;
                    dw[11].binding = OPTI_ML_BIND_SAMPLER;   dw[11].kind = (uint32_t)OPTI_VK_BIND_SAMPLER;
                }
                if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->ml_pipes[i],
                                                 dw, nw, &st->ml_sets[s][i]) != 0) {
                    destroy_ml_vk_resources(st);
                    if (is_custom) {
                        st->ml_fail_closed = 1u;
                        snprintf(st->ml_detail, sizeof(st->ml_detail), "desc alloc failed k%u", (unsigned)i);
                    }
                    return;
                }
            }
            st->ml_pass_count++;
        }
    }

    if (st->ml_pass_count > 0u && st->ml_manifest.step_count > 0u) {
        st->ml_pack_loaded = 1u;
        st->ml_fp16_active = dev_fp16;
        snprintf(st->ml_detail, sizeof(st->ml_detail),
                 "v%u %.12s %u st (%s)",
                 (unsigned)(st->ml_manifest.manifest_version & 0xFu),
                 st->ml_manifest.arch_tag,
                 (unsigned)(st->ml_manifest.step_count & 0xFFu),
                 dev_fp16 ? "FP16" : "FP32");
    }
}

static void destroy_fsr_aux_images(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st || !st->vk) {
        return;
    }
    opti_vk_destroy_image(st->vk, &st->fsr_dilated_mv_luma);
    for (i = 0u; i < 2u; ++i) {
        opti_vk_destroy_image(st->vk, &st->fsr_dilated_depth[i]);
    }
    opti_vk_destroy_image(st->vk, &st->fsr_masks);
    for (i = 0u; i < 2u; ++i) {
        opti_vk_destroy_image(st->vk, &st->fsr_luma_accum[i]);
    }
}

static int alloc_fsr_aux_images(OptiComputeBackendState *st, uint32_t pw, uint32_t ph) {
    uint32_t i;
    if (!st || !st->vk || pw == 0u || ph == 0u) {
        return -1;
    }
    if (opti_vk_create_image_2d(st->vk, pw, ph, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                1, 1, &st->fsr_dilated_mv_luma) != 0) {
        destroy_fsr_aux_images(st);
        return -1;
    }
    for (i = 0u; i < 2u; ++i) {
        if (opti_vk_create_image_2d(st->vk, pw, ph, (uint32_t)OPTI_VK_FMT_R32F,
                                    1, 1, &st->fsr_dilated_depth[i]) != 0) {
            destroy_fsr_aux_images(st);
            return -2;
        }
    }
    if (opti_vk_create_image_2d(st->vk, pw, ph, (uint32_t)OPTI_VK_FMT_RGBA8,
                                1, 1, &st->fsr_masks) != 0) {
        destroy_fsr_aux_images(st);
        return -3;
    }
    for (i = 0u; i < 2u; ++i) {
        if (opti_vk_create_image_2d(st->vk, pw, ph, (uint32_t)OPTI_VK_FMT_RGBA8,
                                    1, 1, &st->fsr_luma_accum[i]) != 0) {
            destroy_fsr_aux_images(st);
            return -4;
        }
    }
    return 0;
}

static void destroy_vk_resources(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st || !st->vk) {
        return;
    }
    for (i = 0u; i < 4u; ++i) {
        if (st->raw_views[i] != 0u) {
            opti_ps5vk_set_raw_view(st->raw_views[i], NULL);
            st->raw_views[i] = 0u;
        }
    }
    destroy_ml_vk_resources(st);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_exp);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_prepare);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_reactivity);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_upscale);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_pssr_snap);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_rcas);
    memset(st->set_exp, 0, sizeof(st->set_exp));
    memset(st->set_prepare, 0, sizeof(st->set_prepare));
    memset(st->set_reactivity, 0, sizeof(st->set_reactivity));
    memset(st->set_upscale, 0, sizeof(st->set_upscale));
    memset(st->set_pssr_snap, 0, sizeof(st->set_pssr_snap));
    memset(st->set_rcas, 0, sizeof(st->set_rcas));
    memset(st->slot_tpatch, 0, sizeof(st->slot_tpatch));
    if (st->desc_pool != 0u) {
        opti_vk_destroy_desc_pool(st->vk, st->desc_pool);
        st->desc_pool = 0u;
    }
    opti_vk_free_cmd_bufs(st->vk, OPTI_GPU_RING_SLOTS, st->cmd_bufs);
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        opti_vk_destroy_buffer(st->vk, &st->ubo_bufs[i]);
    }
    destroy_fsr_aux_images(st);
    for (i = 0u; i < 2u; ++i) {
        opti_vk_destroy_image(st->vk, &st->hist_imgs[i]);
    }
    opti_vk_destroy_image(st->vk, &st->exp_img);
    for (i = 0u; i < 4u; ++i) {
        opti_vk_destroy_image(st->vk, &st->raw_imgs[i]);
    }
    st->real_vk_ready  = 0u;
    st->ml_pack_loaded = 0u;
    st->ml_fp16_active = 0u;
}

static int init_vk_resources(OptiComputeBackendState     *st,
                             const OptiBackendInitParams *params) {
    static const uint32_t k_raw_fmts[4] = {
        (uint32_t)OPTI_VK_FMT_RG16F,
        (uint32_t)OPTI_VK_FMT_R32F,
        (uint32_t)OPTI_VK_FMT_RGBA16F,
        (uint32_t)OPTI_VK_FMT_RGBA16F
    };
    static const OptiVkBindingDesc k_exp_binds[3] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  },
        { 2u, (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER }
    };
    static const OptiVkBindingDesc k_prep_binds[7] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 3u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 4u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER },
        { 5u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  },
        { 6u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  }
    };
    static const OptiVkBindingDesc k_react_binds[7] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          },
        { 3u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER },
        { 4u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER         },
        { 5u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          },
        { 6u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          }
    };
    static const OptiVkBindingDesc k_up_binds[9] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[2] color */
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[1] depth */
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* raw_imgs[0] mv    */
        { 3u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER }, /* fsr_masks         */
        { 4u, (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER }, /* hist_imgs[prev]   */
        { 5u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE          }, /* exp_img           */
        { 6u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER         }, /* ubo_bufs[i]       */
        { 7u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          }, /* raw_imgs[3] out   */
        { 8u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE          }  /* hist_imgs[cur]    */
    };
    static const OptiVkBindingDesc k_pssr_snap_binds[2] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    static const OptiVkBindingDesc k_rcas_binds[4] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE  },
        { 2u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE  },
        { 3u, (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER }
    };
    const uint32_t *spv_exp = NULL, *spv_prep = NULL, *spv_react = NULL, *spv_up = NULL, *spv_rcas = NULL;
    const uint32_t *spv_snap = NULL;
    size_t          n_exp = 0u, n_prep = 0u, n_react = 0u, n_up = 0u, n_rcas = 0u;
    size_t          n_snap = 0u;
    uint32_t        i;
    const int       need_upscale = (st->type != (uint32_t)OPTI_UPSCALER_PSSR);
    const int       need_fsr_aux = (need_upscale && st->type != (uint32_t)OPTI_UPSCALER_CUSTOM_ML);

    if (!st || !params || !params->vk_ctx) {
        return -1;
    }
    st->vk = (OptiVkContext *)params->vk_ctx;
    if (!opti_vk_ctx_is_ready(st->vk)) {
        st->vk = NULL;
        return -1;
    }
    if (params->vram_budget_bytes > 0u) {
        opti_vk_ctx_set_budget(st->vk, params->vram_budget_bytes);
    }

    /* Require base compiled SPIR-V shaders */
    if (!find_embedded_spv("opti_exp", &spv_exp, &n_exp) ||
        !find_embedded_spv("opti_rcas", &spv_rcas, &n_rcas) ||
        (!need_upscale && !find_embedded_spv("opti_fg_snapshot", &spv_snap, &n_snap))) {
        return -2;
    }

    /* 4 raw 8x8 view placeholders (raw_imgs[3] is storage+sampled for PSSR output snapshot) + 4x1 R32F exposure */
    for (i = 0u; i < 4u; ++i) {
        if (opti_vk_create_image_2d(st->vk, 8u, 8u, k_raw_fmts[i],
                                    i == 3u ? 1 : 0, 1,
                                    &st->raw_imgs[i]) != 0) {
            destroy_vk_resources(st);
            return -3;
        }
        st->raw_views[i] = (OptiVkImageView)(uintptr_t)st->raw_imgs[i].view;
    }
    if (opti_vk_create_image_2d(st->vk, 4u, 1u, (uint32_t)OPTI_VK_FMT_R32F,
                                1, 1, &st->exp_img) != 0) {
        destroy_vk_resources(st);
        return -4;
    }

    /* Output-resolution RGBA16F history (2x ping-pong for upscalers, 1x snapshot scratch for PSSR post-FX) */
    {
        const uint32_t ow         = st->output_w > 0u ? st->output_w : 1920u;
        const uint32_t oh         = st->output_h > 0u ? st->output_h : 1080u;
        const uint32_t hist_count = need_upscale ? 2u : 1u;
        for (i = 0u; i < hist_count; ++i) {
            if (opti_vk_create_image_2d(st->vk, ow, oh, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                        1, 1, &st->hist_imgs[i]) != 0) {
                destroy_vk_resources(st);
                return -5;
            }
        }
    }

    /* Ring GPU-mapped coherent UBO/SSBO buffers + command buffers (OPTI_GPU_RING_SLOTS) */
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (opti_vk_create_buffer(st->vk, sizeof(OptiUpscaleUbo), 1, 1, &st->ubo_bufs[i]) != 0) {
            destroy_vk_resources(st);
            return -6;
        }
    }
    if (opti_vk_alloc_cmd_bufs(st->vk, OPTI_GPU_RING_SLOTS, st->cmd_bufs) != 0 ||
        opti_vk_create_desc_pool(st->vk,
                                 OPTI_GPU_RING_SLOTS * (2u + OPTI_ML_MAX_KERNELS + 4u),
                                 &st->desc_pool) != 0) {
        destroy_vk_resources(st);
        return -7;
    }

    /* Compile base libps5vk compute pipelines (exp + RCAS + PSSR output snapshot) */
    if (opti_vk_create_compute_pipe(st->vk, spv_exp, n_exp, k_exp_binds, 3u, 0u, &st->pipe_exp) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_rcas, n_rcas, k_rcas_binds, 4u, 0u, &st->pipe_rcas) != 0 ||
        (!need_upscale &&
         opti_vk_create_compute_pipe(st->vk, spv_snap, n_snap, k_pssr_snap_binds, 2u, 16u,
                                     &st->pipe_pssr_snap) != 0)) {
        destroy_vk_resources(st);
        return -8;
    }

    /* Allocate & bind base descriptor sets (exp + PSSR snapshot + RCAS) for every ring slot */
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        OptiVkDescWrite exp_w[3];
        OptiVkDescWrite rcas_w[4];
        const uint32_t  cur_h = need_upscale ? (i & 1u) : 0u;

        memset(exp_w, 0, sizeof(exp_w));
        exp_w[0].binding = 0u; exp_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  exp_w[0].img = &st->raw_imgs[2];
        exp_w[1].binding = 1u; exp_w[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  exp_w[1].img = &st->exp_img;
        exp_w[2].binding = 2u; exp_w[2].kind = (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER; exp_w[2].buf = &st->ubo_bufs[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_exp,
                                         exp_w, 3u, &st->set_exp[i]) != 0) {
            destroy_vk_resources(st);
            return -10;
        }

        if (!need_upscale) {
            OptiVkDescWrite snap_w[2];
            memset(snap_w, 0, sizeof(snap_w));
            snap_w[0].binding = 0u; snap_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; snap_w[0].img = &st->raw_imgs[3];
            snap_w[1].binding = 1u; snap_w[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; snap_w[1].img = &st->hist_imgs[0];
            if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_pssr_snap,
                                             snap_w, 2u, &st->set_pssr_snap[i]) != 0) {
                destroy_vk_resources(st);
                return -11;
            }
        }

        memset(rcas_w, 0, sizeof(rcas_w));
        rcas_w[0].binding = 0u; rcas_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  rcas_w[0].img = &st->hist_imgs[cur_h];
        rcas_w[1].binding = 1u; rcas_w[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  rcas_w[1].img = &st->exp_img;
        rcas_w[2].binding = 2u; rcas_w[2].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  rcas_w[2].img = &st->raw_imgs[3];
        rcas_w[3].binding = 3u; rcas_w[3].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER; rcas_w[3].buf = &st->ubo_bufs[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_rcas,
                                         rcas_w, 4u, &st->set_rcas[i]) != 0) {
            destroy_vk_resources(st);
            return -12;
        }
    }

    /* Optional GPU-mapped marker VA inside Direct Memory sync page */
    if (params->sync_fence_va != 0u) {
        st->sync_marker_va = params->sync_fence_va + 0x40u;
    }

    /* Try loading optional BYO ML pack FIRST so loaded packs never waste 56-104 MiB on unused FSR aux images */
    {
        const char *dir  = (params->custom_shader_dir && params->custom_shader_dir[0])
                               ? params->custom_shader_dir
                               : OPTI_DEFAULT_SHADERS_DIR;
        const char *pack = NULL;
        if (st->type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP) {
            pack = "fsr31_sharp";
        } else if (st->type == (uint32_t)OPTI_UPSCALER_FSR4_FULL) {
            pack = "fsr4_full";
        } else if (st->type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML &&
                   params->custom_backend_id && params->custom_backend_id[0]) {
            pack = params->custom_backend_id;
        }
        if (pack) {
            const uint32_t ow = st->output_w > 0u ? st->output_w : 3840u;
            const uint32_t oh = st->output_h > 0u ? st->output_h : 2160u;
            if ((st->type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP ||
                 st->type == (uint32_t)OPTI_UPSCALER_FSR4_FULL) &&
                byo_ml_pack_estimate_vram(dir, pack, ow, oh) > 0u &&
                !byo_ml_pack_fits_budget(params, dir, pack, ow, oh)) {
                /* Tight DMEM graceful fallback: keep built-in 4-pass MIT FSR 3.1.6 active
                 * instead of failing OOM to OFF when a 336 MiB BYO ML pack exceeds headroom! */
                snprintf(st->ml_detail, sizeof(st->ml_detail), "%s",
                         (st->type == (uint32_t)OPTI_UPSCALER_FSR4_FULL)
                             ? "FSR 3.1.6+ Ultra (ML OOM -> 3.1)"
                             : "FSR 3.1.6+ Sharp (ML OOM -> 3.1)");
            } else {
                load_ml_chain_pack(st, dir, pack);
            }
        } else if (st->type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML) {
            st->ml_fail_closed = 1u;
            snprintf(st->ml_detail, sizeof(st->ml_detail), "no custom pack configured");
        }
    }

    /* Built-in 4-pass MIT FSR 3.1.6 pipeline (allocated ONLY when no BYO ML pack is active) */
    if (need_fsr_aux && !st->ml_pack_loaded) {
        const uint32_t ow = st->output_w > 0u ? st->output_w : 1920u;
        const uint32_t oh = st->output_h > 0u ? st->output_h : 1080u;
        uint32_t       tw[3];
        uint32_t       th[3];
        uint32_t       tier;
        int            aux_ok = 0;

        if (!find_embedded_spv("opti_fsr31_prepare", &spv_prep, &n_prep) ||
            !find_embedded_spv("opti_fsr31_reactivity", &spv_react, &n_react) ||
            !find_embedded_spv("opti_fsr31_upscale", &spv_up, &n_up)) {
            destroy_vk_resources(st);
            return -2;
        }

        fsr31_compute_prep_tiers(ow, oh, st->render_w, st->render_h, tw, th);
        {
            uint32_t last_w = 0u;
            uint32_t last_h = 0u;
            for (tier = 0u; tier < 3u; ++tier) {
                /* Honor budget-selected st->prep_w/st->prep_h so tight-VRAM titles never jump up to tier 0 */
                if (st->prep_w > 0u && st->prep_h > 0u &&
                    (tw[tier] > st->prep_w || th[tier] > st->prep_h)) {
                    continue;
                }
                if (tw[tier] == last_w && th[tier] == last_h) {
                    continue;
                }
                last_w = tw[tier];
                last_h = th[tier];
                if (alloc_fsr_aux_images(st, tw[tier], th[tier]) == 0) {
                    st->prep_w = tw[tier];
                    st->prep_h = th[tier];
                    aux_ok     = 1;
                    break;
                }
            }
        }
        if (!aux_ok) {
            destroy_vk_resources(st);
            return -5;
        }

        if (opti_vk_create_compute_pipe(st->vk, spv_prep, n_prep, k_prep_binds, 7u, 0u, &st->pipe_prepare) != 0 ||
            opti_vk_create_compute_pipe(st->vk, spv_react, n_react, k_react_binds, 7u, 0u, &st->pipe_reactivity) != 0 ||
            opti_vk_create_compute_pipe(st->vk, spv_up, n_up, k_up_binds, 9u, 0u, &st->pipe_upscale) != 0) {
            destroy_vk_resources(st);
            return -9;
        }

        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            OptiVkDescWrite prep_w[7];
            OptiVkDescWrite react_w[7];
            OptiVkDescWrite up_w[9];
            const uint32_t  cur_h  = i & 1u;
            const uint32_t  prev_h = cur_h ^ 1u;

            memset(prep_w, 0, sizeof(prep_w));
            prep_w[0].binding = 0u; prep_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  prep_w[0].img = &st->raw_imgs[2];
            prep_w[1].binding = 1u; prep_w[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  prep_w[1].img = &st->raw_imgs[1];
            prep_w[2].binding = 2u; prep_w[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  prep_w[2].img = &st->raw_imgs[0];
            prep_w[3].binding = 3u; prep_w[3].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;  prep_w[3].img = &st->exp_img;
            prep_w[4].binding = 4u; prep_w[4].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER; prep_w[4].buf = &st->ubo_bufs[i];
            prep_w[5].binding = 5u; prep_w[5].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  prep_w[5].img = &st->fsr_dilated_mv_luma;
            prep_w[6].binding = 6u; prep_w[6].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;  prep_w[6].img = &st->fsr_dilated_depth[cur_h];
            if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_prepare,
                                             prep_w, 7u, &st->set_prepare[i]) != 0) {
                destroy_vk_resources(st);
                return -11;
            }

            memset(react_w, 0, sizeof(react_w));
            react_w[0].binding = 0u; react_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          react_w[0].img = &st->fsr_dilated_mv_luma;
            react_w[1].binding = 1u; react_w[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          react_w[1].img = &st->fsr_dilated_depth[cur_h];
            react_w[2].binding = 2u; react_w[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          react_w[2].img = &st->fsr_dilated_depth[prev_h];
            react_w[3].binding = 3u; react_w[3].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; react_w[3].img = &st->fsr_luma_accum[prev_h];
            react_w[4].binding = 4u; react_w[4].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER;         react_w[4].buf = &st->ubo_bufs[i];
            react_w[5].binding = 5u; react_w[5].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          react_w[5].img = &st->fsr_masks;
            react_w[6].binding = 6u; react_w[6].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          react_w[6].img = &st->fsr_luma_accum[cur_h];
            if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_reactivity,
                                             react_w, 7u, &st->set_reactivity[i]) != 0) {
                destroy_vk_resources(st);
                return -11;
            }

            memset(up_w, 0, sizeof(up_w));
            up_w[0].binding = 0u; up_w[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          up_w[0].img = &st->raw_imgs[2];
            up_w[1].binding = 1u; up_w[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          up_w[1].img = &st->raw_imgs[1];
            up_w[2].binding = 2u; up_w[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          up_w[2].img = &st->raw_imgs[0];
            up_w[3].binding = 3u; up_w[3].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; up_w[3].img = &st->fsr_masks;
            up_w[4].binding = 4u; up_w[4].kind = (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER; up_w[4].img = &st->hist_imgs[prev_h];
            up_w[5].binding = 5u; up_w[5].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;          up_w[5].img = &st->exp_img;
            up_w[6].binding = 6u; up_w[6].kind = (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER;         up_w[6].buf = &st->ubo_bufs[i];
            up_w[7].binding = 7u; up_w[7].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          up_w[7].img = &st->raw_imgs[3];
            up_w[8].binding = 8u; up_w[8].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE;          up_w[8].img = &st->hist_imgs[cur_h];
            if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_upscale,
                                             up_w, 9u, &st->set_upscale[i]) != 0) {
                destroy_vk_resources(st);
                return -11;
            }
        }
    }

    st->real_vk_ready = 1u;
    return 0;
}

static void bind_raw_game_views(OptiComputeBackendState *st, const OptiFrameInputs *in) {
    if (in->motion_vectors.valid && st->raw_views[0] != 0u) {
        opti_ps5vk_set_raw_view(st->raw_views[0], in->motion_vectors.words);
    }
    if (in->depth.valid && st->raw_views[1] != 0u) {
        opti_ps5vk_set_raw_view(st->raw_views[1], in->depth.words);
    }
    if (in->color.valid && st->raw_views[2] != 0u) {
        opti_ps5vk_set_raw_view(st->raw_views[2], in->color.words);
    }
    if (in->output.valid && st->raw_views[3] != 0u) {
        opti_ps5vk_set_raw_view(st->raw_views[3], in->output.words);
    }
}

/* Free all 4 global libps5vk raw-view table slots immediately after PM4 lowering */
static void unbind_raw_game_views(OptiComputeBackendState *st) {
    uint32_t i;
    if (!st) {
        return;
    }
    for (i = 0u; i < 4u; ++i) {
        if (st->raw_views[i] != 0u) {
            opti_ps5vk_set_raw_view(st->raw_views[i], NULL);
        }
    }
}

static const OptiGfx10Desc *tpatch_role_desc(const OptiFrameInputs *in, uint32_t role) {
    if (!in) {
        return NULL;
    }
    switch (role) {
        case 0u: return &in->motion_vectors;
        case 1u: return &in->depth;
        case 2u: return &in->color;
        case 3u: return &in->output;
        default: return NULL;
    }
}

static void tpatch_make_sentinel(uint32_t role, uint32_t out_words[8]) {
    const uint32_t base = UINT32_C(0x50523554) ^ (role * UINT32_C(0x11111111)); /* "PR5T" */
    uint32_t       j;
    for (j = 0u; j < 8u; ++j) {
        out_words[j] = base ^ (j * UINT32_C(0x0103070D) + UINT32_C(0xA55A5AA5));
    }
}

static int tpatch_uses_mv_depth(const OptiComputeBackendState *st) {
    if (!st) {
        return 0;
    }
    if (st->real_vk_ready != 0u) {
        if (st->fsr4i8_active != 0u || st->d4rk_active != 0u || st->ml_pack_loaded != 0u) {
            return 1;
        }
        return (st->pipe_prepare.valid != 0u && st->pipe_upscale.valid != 0u) ? 1 : 0;
    }
    return (st->type != (uint32_t)OPTI_UPSCALER_PSSR) ? 1 : 0;
}

static int tpatch_backend_eligible(const OptiComputeBackendState *st) {
    if (!st) {
        return 0;
    }
    if (!st->d4rk_active && !st->fsr4i8_active && !st->ml_pack_loaded) {
        return 1; /* Plain FSR 3.1 / PSSR RCAS */
    }
    if (st->fsr4i8_active || st->d4rk_active) {
        return 1; /* FSR4-i8 (fsr31_sharp / fsr4_full / custom_ml) and d4r Preset K */
    }
    return (st->ml_pack_loaded && st->ml_manifest.step_count > 0u &&
            st->ml_manifest.step_count <= 3u)
               ? 1
               : 0;
}

static void bind_sentinel_game_views(OptiComputeBackendState *st,
                                     const OptiFrameInputs   *in,
                                     int                      need_mv_depth,
                                     int                      need_output) {
    uint32_t r;
    for (r = 0u; r < 4u; ++r) {
        const OptiGfx10Desc *d   = tpatch_role_desc(in, r);
        const int            req = (r < 2u) ? need_mv_depth : ((r == 3u) ? need_output : 1);
        if (d && d->valid && st->raw_views[r] != 0u) {
            if (req) {
                uint32_t sent[8];
                tpatch_make_sentinel(r, sent);
                opti_ps5vk_set_raw_view(st->raw_views[r], sent);
            } else {
                opti_ps5vk_set_raw_view(st->raw_views[r], d->words);
            }
        }
    }
}

typedef struct OptiTPatchDiag {
    const char *reason;
    uint32_t    tables;
    uint32_t    writable_tables;
    uint32_t    found[4];
} OptiTPatchDiag;

static size_t tpatch_writable_span(uint64_t addr,
                                   size_t   max_bytes,
                                   uint64_t host_valid_lo,
                                   uint64_t host_valid_hi) {
    if (addr < UINT64_C(0x10000) || (addr & 15u) != 0u || max_bytes == 0u) {
        return 0u;
    }
    if (addr + (uint64_t)max_bytes < addr) {
        return 0u;
    }
#ifdef __PROSPERO__
    (void)host_valid_lo;
    (void)host_valid_hi;
    {
        void    *ms   = NULL;
        void    *me   = NULL;
        uint32_t prot = 0u;
        uint64_t ms_u;
        uint64_t me_u;
        if (!sceKernelQueryMemoryProtection) {
            return 0u;
        }
        if (sceKernelQueryMemoryProtection((const void *)(uintptr_t)addr, &ms, &me, &prot) != 0) {
            return 0u;
        }
        ms_u = (uint64_t)(uintptr_t)ms;
        me_u = (uint64_t)(uintptr_t)me;
        if ((prot & 3u) != 3u || ms_u > addr || me_u <= addr) {
            return 0u;
        }
        if (me_u - addr < (uint64_t)max_bytes) {
            return (size_t)(me_u - addr);
        }
        return max_bytes;
    }
#else
    if (host_valid_hi > host_valid_lo) {
        if (addr < host_valid_lo || addr >= host_valid_hi) {
            return 0u;
        }
        if (host_valid_hi - addr < (uint64_t)max_bytes) {
            return (size_t)(host_valid_hi - addr);
        }
    }
    return max_bytes;
#endif
}

/*
 * Walks emitted PM4 SET_SH_REG (0x76 / 0x9B) writes targeting COMPUTE_USER_DATA_0..15
 * (0x0240..0x024F), resolves pinned GPU-mapped libps5vk set-0 descriptor tables via
 * (hi_base | user_data_lo), locates every 8-dword raw T# sentinel at 16 B stride, and
 * overwrites each match with the real initial T# words.
 *
 * Strictly FAIL-CLOSED: only sets tp_out->valid = 1 when EVERY valid role (color, output,
 * plus depth/mv when valid) matched >= 1 descriptor entry and count <= OPTI_TPATCH_MAX_ENTRIES.
 * On any mismatch returns 0 so the caller re-records cleanly with real bind_raw_game_views()!
 */
static int tpatch_scan_pm4_and_commit(const uint32_t        *words,
                                      uint32_t               word_count,
                                      uint64_t               hi_base,
                                      size_t                 table_cap_bytes,
                                      uint64_t               host_valid_lo,
                                      uint64_t               host_valid_hi,
                                      const OptiFrameInputs *inputs,
                                      int                    need_mv_depth,
                                      int                    need_output,
                                      OptiSlotTPatch        *tp_out,
                                      OptiTPatchDiag        *diag_out) {
    uint64_t tables[OPTI_TPATCH_MAX_TABLES];
    uint32_t table_n         = 0u;
    uint32_t writable_tables = 0u;
    uint32_t sentinels[4][8];
    uint8_t  role_need[4];
    uint32_t role_found[4];
    uint32_t pos = 0u;
    uint32_t r;
    uint32_t ti;
    int      overflow = 0;

    if (diag_out) {
        memset(diag_out, 0, sizeof(*diag_out));
        diag_out->reason = "bad_args";
    }
    if (!words || word_count == 0u || !inputs || !tp_out || table_cap_bytes < 32u) {
        return 0;
    }
    memset(tp_out, 0, sizeof(*tp_out));
    memset(role_found, 0, sizeof(role_found));
    for (r = 0u; r < 4u; ++r) {
        const OptiGfx10Desc *d   = tpatch_role_desc(inputs, r);
        const int            req = (r < 2u) ? need_mv_depth : ((r == 3u) ? need_output : 1);
        role_need[r] = (req && d && d->valid) ? 1u : 0u;
        tpatch_make_sentinel(r, sentinels[r]);
    }
    if (!role_need[2] || (need_output && !role_need[3])) {
        if (diag_out) {
            diag_out->reason = "no_color_out";
        }
        return 0; /* Always require valid color, plus output whenever output is written */
    }

    while (pos < word_count) {
        const uint32_t w0    = words[pos];
        const uint32_t ptype = (w0 >> 30) & 3u;
        if (w0 == OPTI_PS5VK_PKT3_NOP1) {
            pos += 1u;
            continue;
        }
        if (ptype == 3u) {
            const uint32_t cnt       = (w0 >> 16) & 0x3FFFu;
            const uint32_t pkt_words = cnt + 2u;
            const uint32_t op        = (w0 >> 8) & 0xFFu;
            if (pkt_words > word_count - pos) {
                break;
            }
            if ((op == 0x76u || op == 0x9Bu) && pkt_words >= 3u) {
                const uint32_t reg0  = words[pos + 1u] & 0xFFFFu;
                const uint32_t val_n = pkt_words - 2u;
                uint32_t       vi;
                for (vi = 0u; vi < val_n; ++vi) {
                    const uint32_t reg = reg0 + vi;
                    if (reg >= 0x0240u && reg <= 0x024Fu) {
                        const uint32_t lo = words[pos + 2u + vi];
                        if (lo != 0u && (lo & 15u) == 0u) {
                            const uint64_t va = hi_base | (uint64_t)lo;
                            int            dup = 0;
                            for (ti = 0u; ti < table_n; ++ti) {
                                if (tables[ti] == va) {
                                    dup = 1;
                                    break;
                                }
                            }
                            if (!dup && table_n < OPTI_TPATCH_MAX_TABLES) {
                                tables[table_n++] = va;
                            }
                        }
                    }
                }
            }
            pos += pkt_words;
        } else if (ptype == 2u) {
            pos += 1u;
        } else {
            break;
        }
    }

    if (diag_out) {
        diag_out->tables = table_n;
    }

    /* Sort candidate table VAs ascending so adjacent chunk tables never overlap scans */
    for (ti = 1u; ti < table_n; ++ti) {
        const uint64_t cur = tables[ti];
        uint32_t       j   = ti;
        while (j > 0u && tables[j - 1u] > cur) {
            tables[j] = tables[j - 1u];
            j--;
        }
        tables[j] = cur;
    }

    for (ti = 0u; ti < table_n && !overflow; ++ti) {
        const uint64_t va   = tables[ti];
        size_t         span = tpatch_writable_span(va, table_cap_bytes, host_valid_lo, host_valid_hi);
        size_t         off;
        if (span < 32u) {
            continue;
        }
        writable_tables++;
        if (ti + 1u < table_n && tables[ti + 1u] > va &&
            (tables[ti + 1u] - va) < (uint64_t)span) {
            span = (size_t)(tables[ti + 1u] - va);
        }
        for (off = 0u; off + 32u <= span; off += 16u) {
            uint32_t *const p = (uint32_t *)(uintptr_t)(va + off);
            int             matched = 0;
            for (r = 0u; r < 4u; ++r) {
                if (role_need[r] && memcmp(p, sentinels[r], 32u) == 0) {
                    uint32_t k;
                    int      dup_ptr = 0;
                    for (k = 0u; k < tp_out->count; ++k) {
                        if (tp_out->ptrs[k] == p) {
                            dup_ptr = 1;
                            break;
                        }
                    }
                    if (!dup_ptr) {
                        if (tp_out->count >= OPTI_TPATCH_MAX_ENTRIES) {
                            overflow = 1;
                            break;
                        }
                        tp_out->ptrs[tp_out->count]  = p;
                        tp_out->roles[tp_out->count] = (uint8_t)r;
                        tp_out->count++;
                        role_found[r]++;
                    }
                    matched = 1;
                    break;
                }
            }
            if (overflow) {
                break;
            }
            if (matched) {
                off += 16u; /* Skip second 16-byte half of this 32-byte T# */
            }
        }
    }

    if (diag_out) {
        diag_out->writable_tables = writable_tables;
        for (r = 0u; r < 4u; ++r) {
            diag_out->found[r] = role_found[r];
        }
    }

    if (overflow || tp_out->count == 0u) {
        if (diag_out) {
            if (overflow) {
                diag_out->reason = "overflow";
            } else if (table_n == 0u) {
                diag_out->reason = "no_tables";
            } else if (writable_tables == 0u) {
                diag_out->reason = "unmapped";
            } else {
                diag_out->reason = "no_sentinels";
            }
        }
        memset(tp_out, 0, sizeof(*tp_out));
        return 0;
    }
    for (r = 0u; r < 4u; ++r) {
        if (role_need[r] && role_found[r] == 0u) {
            if (diag_out) {
                diag_out->reason = "missing_role";
            }
            memset(tp_out, 0, sizeof(*tp_out));
            return 0;
        }
    }

    /* Immediately commit real initial T# words & flush CPU cache so zero sentinels survive */
    for (ti = 0u; ti < tp_out->count; ++ti) {
        const OptiGfx10Desc *d = tpatch_role_desc(inputs, (uint32_t)tp_out->roles[ti]);
        memcpy(tp_out->ptrs[ti], d->words, 32u);
        opti_ps5vk_flush_cache(tp_out->ptrs[ti], 32u);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    tp_out->has_depth = role_need[1];
    tp_out->has_mv    = role_need[0];
    tp_out->valid     = 1u;
    if (diag_out) {
        diag_out->reason = "ok";
    }
    return 1;
}

static int tpatch_try_commit(OptiComputeBackendState *st,
                             const uint32_t          *words,
                             uint32_t                 word_count,
                             uint64_t                 primary_hi,
                             uint64_t                 fallback_hi,
                             size_t                   table_cap_bytes,
                             uint64_t                 host_valid_lo,
                             uint64_t                 host_valid_hi,
                             const OptiFrameInputs   *inputs,
                             int                      need_mv_depth,
                             int                      need_output,
                             OptiSlotTPatch          *tp_out) {
    OptiTPatchDiag diag1;
    OptiTPatchDiag diag2;
    OptiTPatchDiag best_diag;
    uint64_t       best_hi = primary_hi;

    if (tpatch_scan_pm4_and_commit(words, word_count, primary_hi, table_cap_bytes,
                                   host_valid_lo, host_valid_hi, inputs, need_mv_depth,
                                   need_output, tp_out, &diag1)) {
        if (st && !st->tpatch_logged) {
            st->tpatch_logged = 1u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu",
                           "tpatch: armed n=%u tables=%u hi=0x%llx",
                           tp_out->count, diag1.tables, (unsigned long long)primary_hi);
        }
        return 1;
    }

    best_diag = diag1;
    if (fallback_hi != 0u && fallback_hi != primary_hi) {
        if (tpatch_scan_pm4_and_commit(words, word_count, fallback_hi, table_cap_bytes,
                                       host_valid_lo, host_valid_hi, inputs, need_mv_depth,
                                       need_output, tp_out, &diag2)) {
            if (st && !st->tpatch_logged) {
                st->tpatch_logged = 1u;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu",
                               "tpatch: armed n=%u tables=%u hi=0x%llx",
                               tp_out->count, diag2.tables, (unsigned long long)fallback_hi);
            }
            return 1;
        }
        if (diag2.writable_tables > diag1.writable_tables) {
            best_diag = diag2;
            best_hi   = fallback_hi;
        }
    }

    if (st && !st->tpatch_logged) {
        st->tpatch_logged = 1u;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "gpu",
                       "tpatch: fallback reason=%s tables=%u found=%u,%u,%u,%u hi=0x%llx",
                       best_diag.reason ? best_diag.reason : "unknown",
                       best_diag.tables,
                       best_diag.found[0], best_diag.found[1],
                       best_diag.found[2], best_diag.found[3],
                       (unsigned long long)best_hi);
    }
    return 0;
}

static uint32_t record_fsr31_passes_vk(OptiComputeBackendState *st,
                                       void                    *cb,
                                       uint32_t                 slot,
                                       uint32_t                 ow,
                                       uint32_t                 oh,
                                       const OptiConfig        *cfg) {
    const uint32_t gx = (ow + 7u) / 8u;
    const uint32_t gy = (oh + 7u) / 8u;
    uint32_t       dispatches = 0u;

    /* Pass 0: GPU auto-exposure (1 workgroup 8x8 -> 32x32 luminance grid) */
    if (st->pipe_exp.valid && st->set_exp[slot] != 0u) {
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_exp, st->set_exp[slot],
                             NULL, 0u, 1u, 1u, 1u);
        dispatches++;
    }

    if (st->pipe_prepare.valid && st->set_prepare[slot] != 0u &&
        st->pipe_reactivity.valid && st->set_reactivity[slot] != 0u &&
        st->pipe_upscale.valid && st->set_upscale[slot] != 0u) {
        const uint32_t pw  = st->prep_w > 0u ? st->prep_w : (ow / 2u);
        const uint32_t ph  = st->prep_h > 0u ? st->prep_h : (oh / 2u);
        const uint32_t pgx = ((pw > 0u ? pw : 1u) + 7u) / 8u;
        const uint32_t pgy = ((ph > 0u ? ph : 1u) + 7u) / 8u;

        /* Pass 1: MIT FSR 3.1.6 Prepare Inputs & Reversed-Z Depth Dilation */
        if (dispatches > 0u) {
            opti_vk_cmd_compute_barrier(st->vk, cb);
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_prepare, st->set_prepare[slot],
                             NULL, 0u, pgx > 0u ? pgx : 1u, pgy > 0u ? pgy : 1u, 1u);
        dispatches++;

        /* Pass 2: MIT FSR 3.1.6 Depth Disocclusion, Reactivity & Multi-Frame Luma Instability */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_reactivity, st->set_reactivity[slot],
                             NULL, 0u, pgx > 0u ? pgx : 1u, pgy > 0u ? pgy : 1u, 1u);
        dispatches++;

        /* Pass 3: MIT FSR 3.1.6 Catmull-Rom + Lanczos2ApproxSq + Ellipsoid Accumulate */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_upscale, st->set_upscale[slot],
                             NULL, 0u, gx, gy, 1u);
        dispatches++;
    }

    if ((cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u) &&
        st->pipe_rcas.valid && st->set_rcas[slot] != 0u) {
        if (st->type == (uint32_t)OPTI_UPSCALER_PSSR) {
            /* Snapshot the game's upscaled output into output-res hist_imgs[0] before RCAS/grade
             * so pipe_rcas never reads render-res SceneColor out-of-bounds or races on raw_imgs[3]. */
            const uint32_t snap_pc[4] = { ow, oh, 0u, 0u };
            if (!st->pipe_pssr_snap.valid || st->set_pssr_snap[slot] == 0u) {
                return dispatches;
            }
            if (dispatches > 0u) {
                opti_vk_cmd_compute_barrier(st->vk, cb);
            }
            opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_pssr_snap, st->set_pssr_snap[slot],
                                 snap_pc, (uint32_t)sizeof(snap_pc), gx, gy, 1u);
            dispatches++;
        }
        if (dispatches > 0u) {
            opti_vk_cmd_compute_barrier(st->vk, cb);
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_rcas, st->set_rcas[slot],
                             NULL, 0u, gx, gy, 1u);
        dispatches++;
    }

    return dispatches;
}

static uint32_t record_upscaler_passes_vk(OptiComputeBackendState *st,
                                          void                    *cb,
                                          uint32_t                 slot,
                                          uint32_t                 rw,
                                          uint32_t                 rh,
                                          uint32_t                 ow,
                                          uint32_t                 oh,
                                          const OptiConfig        *cfg) {
    const int      is_fsr31_plain = (!st->d4rk_active && !st->fsr4i8_active && !st->ml_pack_loaded) ? 1 : 0;
    const uint32_t gx             = (ow + 7u) / 8u;
    const uint32_t gy             = (oh + 7u) / 8u;
    uint32_t       dispatches     = 0u;
    uint32_t       s_idx;

    if (is_fsr31_plain) {
        return record_fsr31_passes_vk(st, cb, slot, ow, oh, cfg);
    }

    /* Pass 0: GPU auto-exposure (1 workgroup 8x8 -> 32x32 luminance grid).
     * Fixed-exposure FSR4 without color grade never reads exp_img in any pass,
     * so omit both the dispatch and its inter-pass barrier. */
    if ((!st->fsr4i8_active || opti_gpu_fsr4i8_exp_pass_needed(cfg)) &&
        st->pipe_exp.valid && st->set_exp[slot] != 0u) {
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_exp, st->set_exp[slot],
                             NULL, 0u, 1u, 1u, 1u);
        dispatches++;
    }

    /* Pass 1..N: Upscaler compute pass (d4r Preset K, FSR4-i8, or generic v1/v2 ML graph) */
    if (st->d4rk_active && st->d4rk_pipes[0].valid && st->d4rk_sets[slot][0] != 0u) {
        OptiD4rkDispatchItem plan[48];
        OptiD4rkStagePush    spc;
        const uint32_t       tw    = st->d4rk_shape.tok_w;
        const uint32_t       th    = st->d4rk_shape.tok_h;
        const uint32_t       n_net = opti_d4rk_build_net_plan(&st->d4rk_shape,
                                                              &st->d4rk_arena,
                                                              st->d4rk_offsets_word_off,
                                                              slot,
                                                              plan);
        uint32_t             k;

        /* Pass 1: d4r Preset K input stage (2x2 subblocks -> 8x8 WG covering 4x4 tokens) */
        memset(&spc, 0, sizeof(spc));
        spc.tok_w           = tw;
        spc.tok_h           = th;
        spc.buf_off         = st->d4rk_arena.main_a_off;
        spc.lut_word_off    = st->d4rk_lut_word_off;
        spc.lut_table_count = st->d4rk_lut_table_count;
        spc.sharpness       = cfg->rcas_enabled ? (1.37f + cfg->rcas_sharpness * 0.63f) : 1.37f;
        if (dispatches > 0u) {
            opti_vk_cmd_compute_barrier(st->vk, cb);
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->d4rk_pipes[0], st->d4rk_sets[slot][0],
                             &spc, (uint32_t)sizeof(spc),
                             (tw * 2u + 7u) / 8u, (th * 2u + 7u) / 8u, 1u);
        dispatches++;

        /* Passes 2..46: 11 Swin layers (45 zero-spill dispatches, trimmed & shifted per ring slot 0..7) */
        for (k = 0u; k < n_net; ++k) {
            const OptiD4rkDispatchItem *it = &plan[k];
            if (it->shader_id >= 7u || !st->d4rk_pipes[it->shader_id].valid ||
                st->d4rk_sets[slot][it->shader_id] == 0u) {
                continue;
            }
            opti_vk_cmd_compute_barrier(st->vk, cb);
            opti_vk_cmd_dispatch(st->vk, cb, &st->d4rk_pipes[it->shader_id],
                                 st->d4rk_sets[slot][it->shader_id],
                                 &it->pc, (uint32_t)sizeof(it->pc),
                                 it->gx, it->gy, it->gz);
            dispatches++;
        }

        /* Pass 47: Temporal reconstruction + 12-tap LUT anisotropic Gaussian */
        spc.buf_off = st->d4rk_arena.head_off;
        opti_vk_cmd_compute_barrier(st->vk, cb);
        opti_vk_cmd_dispatch(st->vk, cb, &st->d4rk_pipes[4], st->d4rk_sets[slot][4],
                             &spc, (uint32_t)sizeof(spc), gx, gy, 1u);
        dispatches++;

        /* Pass 48: Finalize expandK/YCoCgToRGB -> rw_output (with preserve alpha & Split-Screen Compare) */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        opti_vk_cmd_dispatch(st->vk, cb, &st->d4rk_pipes[5], st->d4rk_sets[slot][5],
                             NULL, 0u, gx, gy, 1u);
        dispatches++;

        /* Pass 49: BB213 normalized 4-ch recurrent token feature */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        opti_vk_cmd_dispatch(st->vk, cb, &st->d4rk_pipes[6], st->d4rk_sets[slot][6],
                             &spc, (uint32_t)sizeof(spc),
                             (tw + 7u) / 8u, (th + 7u) / 8u, 1u);
        dispatches++;
    } else if (st->fsr4i8_active && st->fsr4i8_plan_count == OPTI_FSR4I8_PASS_COUNT &&
               st->fsr4i8_pipes[0].valid && st->fsr4i8_sets[slot][0] != 0u) {
        const int rcas_in_block =
            ((cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u) &&
             st->pipe_rcas.valid && st->set_rcas[slot] != 0u) ? 1 : 0;
        uint32_t k;
        for (k = 0u; k < st->fsr4i8_plan_count; ++k) {
            const OptiFsr4i8DispatchItem *it = &st->fsr4i8_plan[k];
            OptiFsr4i8Push                pc_cur;
            if (it->shader_id >= OPTI_FSR4I8_SHADER_COUNT ||
                !st->fsr4i8_pipes[it->shader_id].valid ||
                st->fsr4i8_sets[slot][it->shader_id] == 0u) {
                continue;
            }
            pc_cur = it->pc;
            if (it->shader_id == OPTI_FSR4I8_OP_POST && rcas_in_block) {
                pc_cur.flags |= OPTI_FSR4I8_PC_FLAG_RCAS_PIPE;
            }
            if (dispatches > 0u) {
                opti_vk_cmd_compute_barrier(st->vk, cb);
            }
            opti_vk_cmd_dispatch(st->vk, cb, &st->fsr4i8_pipes[it->shader_id],
                                 st->fsr4i8_sets[slot][it->shader_id],
                                 &pc_cur, (uint32_t)sizeof(pc_cur),
                                 it->gx, it->gy, it->gz);
            dispatches++;
        }
    } else if (st->ml_pack_loaded && st->ml_manifest.step_count > 0u) {
        const int is_v2 = (st->ml_manifest.manifest_version == OPTI_ML_MANIFEST_V2) ? 1 : 0;
        for (s_idx = 0u; s_idx < st->ml_manifest.step_count && s_idx < OPTI_ML_MAX_STEPS; ++s_idx) {
            const OptiMlStepDesc *step = &st->ml_manifest.steps[s_idx];
            const uint32_t        ki   = step->kernel_idx;
            uint32_t              sgx  = 1u, sgy = 1u, sgz = 1u;
            uint32_t              saw  = 1u, sah = 1u;
            uint32_t              pc[OPTI_ML_PUSH_MAX_WORDS];
            uint32_t              pbytes = 0u;

            if (ki >= OPTI_ML_MAX_KERNELS || !st->ml_pipes[ki].valid || st->ml_sets[slot][ki] == 0u) {
                continue;
            }
            opti_ml_step_compute_grid(step, rw, rh, ow, oh, &sgx, &sgy, &sgz, &saw, &sah);
            if (is_v2 && step->push_bytes > 0u) {
                pbytes = step->push_bytes;
                if (pbytes > OPTI_ML_PUSH_MAX_BYTES) {
                    pbytes = OPTI_ML_PUSH_MAX_BYTES;
                }
                memcpy(pc, step->push_data, pbytes);
                if (pbytes >= (uint32_t)sizeof(OptiMlStepPush)) {
                    pc[8]  = saw;
                    pc[9]  = sah;
                    pc[10] = ow;
                    pc[11] = oh;
                }
            }
            if (dispatches > 0u) {
                opti_vk_cmd_compute_barrier(st->vk, cb);
            }
            opti_vk_cmd_dispatch(st->vk, cb, &st->ml_pipes[ki], st->ml_sets[slot][ki],
                                 pbytes > 0u ? (const void *)pc : NULL, pbytes,
                                 sgx, sgy, sgz);
            dispatches++;
        }
    }

    /* Final pass: RCAS sharpening, scene-linear color grade, and/or split-screen compare divider. */
    if (!st->d4rk_active &&
        (st->recon_1800 || cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u) &&
        st->pipe_rcas.valid && st->set_rcas[slot] != 0u) {
        if (dispatches > 0u) {
            opti_vk_cmd_compute_barrier(st->vk, cb);
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_rcas, st->set_rcas[slot],
                             NULL, 0u, gx, gy, 1u);
        dispatches++;
    }

    return dispatches;
}

/*
 * Builds a clean inline PM4 block via real libps5vk command buffer recording
 * (or deterministic host stub when not running on PS5 hardware).
 */
static int compute_prepare_block(void                  *state,
                                 const OptiFrameInputs *inputs,
                                 const OptiConfig      *cfg,
                                 OptiInlineBlock       *out_block) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    uint32_t                 n  = 0u;
    uint32_t                 slot;

    if (!st || !inputs || !cfg || !out_block) {
        return -1;
    }
    if (st->paused) {
        return -1;
    }
    if (st->type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML && st->ml_fail_closed) {
        return -1; /* Fail closed cleanly when pack is missing, invalid, or lacks required FP16 */
    }

    if (!opti_gpu_recon_accepts_input(st, inputs)) return -1;
    slot = out_block->ring_slot % OPTI_GPU_RING_SLOTS;
    if (st->recon_1800 && st->real_vk_ready &&
        (!st->pipe_rcas.valid || !st->set_rcas[slot] || !st->fsr4i8_pipes[0].valid ||
         !st->fsr4i8_sets[slot][0])) return -1;
    memset(&st->slot_tpatch[slot], 0, sizeof(st->slot_tpatch[slot]));

    if (st->real_vk_ready && opti_vk_ctx_is_ready(st->vk)) {
        void          *cb = st->cmd_bufs[slot];
        const uint32_t rw = inputs->render_width  > 0u ? inputs->render_width  : st->render_w;
        const uint32_t rh = inputs->render_height > 0u ? inputs->render_height : st->render_h;
        const uint32_t ow = inputs->output_width  > 0u ? inputs->output_width  : st->output_w;
        const uint32_t oh = inputs->output_height > 0u ? inputs->output_height : st->output_h;
        uint32_t      *mk = (st->sync_marker_va != 0u)
                                ? (uint32_t *)(uintptr_t)st->sync_marker_va
                                : &st->marker_scratch;
        const uint32_t mk_val = (out_block->fence_value != 0u)
                                    ? (uint32_t)(out_block->fence_value & 0xFFFFFFFFu)
                                    : (uint32_t)(inputs->frame_index & 0xFFFFFFFFu);
        const int      try_tpatch =
            (tpatch_backend_eligible(st) && st->ubo_bufs[slot].mapped != NULL &&
             inputs->color.valid && inputs->output.valid) ? 1 : 0;
        uint32_t       dispatches = 0u;

        if (!cb) {
            return -1;
        }

        if (try_tpatch) {
            const int need_mv_depth = tpatch_uses_mv_depth(st);
            const int need_output   = (need_mv_depth ||
                                       ((cfg->rcas_enabled || cfg->color_grade_enabled ||
                                         cfg->split_compare_pct > 0u) &&
                                        st->pipe_rcas.valid && st->set_rcas[slot] != 0u))
                                          ? 1
                                          : 0;
            /* Record with unique 8-dword T# sentinels -> locate pinned descriptor table entries ->
             * commit real initial T# words (or fail closed and immediately re-record with real views!) */
            bind_sentinel_game_views(st, inputs, need_mv_depth, need_output);
            if (opti_vk_cmd_begin(st->vk, cb) != 0) {
                unbind_raw_game_views(st);
                return -1;
            }
            dispatches = record_upscaler_passes_vk(st, cb, slot, rw, rh, ow, oh, cfg);
            {
                const int end_rc = opti_vk_cmd_end(st->vk, cb);
                unbind_raw_game_views(st);
                if (end_rc != 0 || dispatches == 0u) {
                    return -1;
                }
            }
            n = opti_ps5vk_build_inline(cb,
                                        st->inline_scratch,
                                        OPTI_GPU_SLOT_MAX_WORDS - 64u,
                                        NULL,
                                        0u,
                                        mk,
                                        mk_val);
            if (n == 0u) {
                return -1;
            }
            {
                const uint64_t ubo_hi =
                    (uint64_t)(uintptr_t)st->ubo_bufs[slot].mapped & ~UINT64_C(0xFFFFFFFF);
#ifdef __PROSPERO__
                /* libps5vk cmd_buffer->table_chunks ALWAYS maps in PS5VK_ADDRESS_HIGH_WORD(2) << 32,
                 * whereas VkDeviceMemory (ubo_bufs) can map outside that window (e.g. 0x80_xxxx_xxxx). */
                const uint64_t primary_hi  = UINT64_C(2) << 32;
                const uint64_t fallback_hi = ubo_hi;
#else
                const uint64_t primary_hi  = ubo_hi;
                const uint64_t fallback_hi = 0u;
#endif
                if (!tpatch_try_commit(st,
                                       st->inline_scratch,
                                       n,
                                       primary_hi,
                                       fallback_hi,
                                       512u,
                                       0u,
                                       0u,
                                       inputs,
                                       need_mv_depth,
                                       need_output,
                                       &st->slot_tpatch[slot])) {
                    /* Fail-closed fallback: immediately re-record cmd_bufs[slot] with real T# views
                     * so ZERO sentinels can ever reach the PS5 GPU! */
                    bind_raw_game_views(st, inputs);
                    if (opti_vk_cmd_begin(st->vk, cb) != 0) {
                        unbind_raw_game_views(st);
                        return -1;
                    }
                    dispatches = record_upscaler_passes_vk(st, cb, slot, rw, rh, ow, oh, cfg);
                    {
                        const int end_rc = opti_vk_cmd_end(st->vk, cb);
                        unbind_raw_game_views(st);
                        if (end_rc != 0 || dispatches == 0u) {
                            return -1;
                        }
                    }
                    n = opti_ps5vk_build_inline(cb,
                                                st->inline_scratch,
                                                OPTI_GPU_SLOT_MAX_WORDS - 64u,
                                                NULL,
                                                0u,
                                                mk,
                                                mk_val);
                    if (n == 0u) {
                        return -1;
                    }
                }
            }
        } else {
            bind_raw_game_views(st, inputs);
            if (opti_vk_cmd_begin(st->vk, cb) != 0) {
                unbind_raw_game_views(st);
                return -1;
            }
            dispatches = record_upscaler_passes_vk(st, cb, slot, rw, rh, ow, oh, cfg);
            {
                const int end_rc = opti_vk_cmd_end(st->vk, cb);
                /* Raw views are consumed during dispatch recording; free all 4 global slots immediately */
                unbind_raw_game_views(st);
                if (end_rc != 0 || dispatches == 0u) {
                    return -1;
                }
            }

            n = opti_ps5vk_build_inline(cb,
                                        st->inline_scratch,
                                        OPTI_GPU_SLOT_MAX_WORDS - 64u,
                                        NULL,
                                        0u,
                                        mk,
                                        mk_val);
            if (n == 0u) {
                return -1;
            }
        }

        __atomic_fetch_add(&st->real_dispatches, (uint64_t)dispatches, __ATOMIC_RELAXED);
        if (st->ubo_bufs[slot].mapped) {
            out_block->ubo_mapped = st->ubo_bufs[slot].mapped;
        }
    } else {
        bind_raw_game_views(st, inputs);
        n = opti_ps5vk_build_inline(NULL,
                                    st->inline_scratch,
                                    OPTI_GPU_SLOT_MAX_WORDS - 64u,
                                    NULL,
                                    0u,
                                    &st->marker_scratch,
                                    (uint32_t)(inputs->frame_index & 0xFFFFFFFFu));
        unbind_raw_game_views(st);
        if (n == 0u) {
#ifdef __PROSPERO__
            /*
             * SAFETY RULE (PS5 hardware): NEVER emit a shaderless synthetic
             * DISPATCH_DIRECT into a live game DCB when libps5vk is unavailable.
             * Refuse cleanly so the game's original upscaler runs untouched.
             */
            return -1;
#else
            /* Host unit-test deterministic PM4 block fallback */
            const uint32_t gx  = (inputs->output_width  + 7u) / 8u;
            const uint32_t gy  = (inputs->output_height + 7u) / 8u;
            uint32_t       idx = 0u;
            st->inline_scratch[idx++] = 0xC0031500u; /* DISPATCH_DIRECT (5 words) */
            st->inline_scratch[idx++] = gx > 0u ? gx : 1u;
            st->inline_scratch[idx++] = gy > 0u ? gy : 1u;
            st->inline_scratch[idx++] = 1u;
            st->inline_scratch[idx++] = 0x00000001u;
            /* 17-word barrier (8-word RELEASE_MEM + 9-word WAIT_REG_MEM64) */
            st->inline_scratch[idx++] = OPTI_PS5VK_RELEASE_MEM_HDR;
            st->inline_scratch[idx++] = OPTI_PS5VK_BARRIER_EVENT_WORD;
            st->inline_scratch[idx++] = OPTI_PS5VK_BARRIER_DATA_SEL;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 1u;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = OPTI_PS5VK_WAIT_REG_MEM64_HDR;
            st->inline_scratch[idx++] = OPTI_PS5VK_WAIT_GEQUAL_PFP;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 1u;
            st->inline_scratch[idx++] = 0u;
            st->inline_scratch[idx++] = 0xFFFFFFFFu;
            st->inline_scratch[idx++] = 0xFFFFFFFFu;
            st->inline_scratch[idx++] = OPTI_PS5VK_WAIT_POLL_INTERVAL;
            n = idx;
#endif
        }
#ifndef __PROSPERO__
        if (n > 0u &&
            (st->recon_1800 || cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u) &&
            n + 5u <= OPTI_GPU_SLOT_MAX_WORDS - 64u) {
            /* Host test parity: post pass (RCAS / Color Grade / Split-Screen Compare divider) */
            const uint32_t gx = (inputs->output_width  + 7u) / 8u;
            const uint32_t gy = (inputs->output_height + 7u) / 8u;
            st->inline_scratch[n++] = 0xC0031500u; /* DISPATCH_DIRECT (5 words) */
            st->inline_scratch[n++] = gx > 0u ? gx : 1u;
            st->inline_scratch[n++] = gy > 0u ? gy : 1u;
            st->inline_scratch[n++] = 1u;
            st->inline_scratch[n++] = 0x00000001u;
        }
        /* Host unit-test exercise of the real PM4 SET_SH_REG 0x0240 sentinel scanner + NOP1 + hi_base retry + fail-closed rollback */
        if (st->host_tpatch_mode != 0 &&
            tpatch_backend_eligible(st) &&
            inputs->color.valid && inputs->output.valid) {
            const int      need_mv_depth = tpatch_uses_mv_depth(st);
            const int      need_output   = (need_mv_depth || cfg->rcas_enabled ||
                                            cfg->color_grade_enabled ||
                                            cfg->split_compare_pct > 0u)
                                               ? 1
                                               : 0;
            const uint64_t tbl_va   = (uint64_t)(uintptr_t)&st->host_tpatch_table[slot][0][0];
            const uint64_t tbl_hi   = tbl_va & ~UINT64_C(0xFFFFFFFF);
            const uint64_t bogus_hi = tbl_hi ^ (UINT64_C(0x80) << 32);
            const uint64_t valid_lo = tbl_va;
            const uint64_t valid_hi = tbl_va + (uint64_t)sizeof(st->host_tpatch_table[slot]);
            uint64_t       primary_hi;
            uint64_t       fallback_hi;
            uint32_t       pm4_mock[6];
            uint32_t       r;
            memset(st->host_tpatch_table[slot], 0, sizeof(st->host_tpatch_table[slot]));
            for (r = 0u; r < 4u; ++r) {
                const OptiGfx10Desc *d   = tpatch_role_desc(inputs, r);
                const int            req = (r < 2u) ? need_mv_depth : ((r == 3u) ? need_output : 1);
                if (req && d && d->valid) {
                    if (st->host_tpatch_mode == 2 && r == 3u) {
                        continue; /* Deliberately omit output sentinel to prove fail-closed rollback! */
                    }
                    tpatch_make_sentinel(r, st->host_tpatch_table[slot][r]);
                }
            }
            /* Include leading & trailing 1-word OPTI_PS5VK_PKT3_NOP1 (0xFFFF1000u) + Type-2 NOP */
            pm4_mock[0] = OPTI_PS5VK_PKT3_NOP1;
            pm4_mock[1] = 0x80000000u; /* Type-2 NOP */
            pm4_mock[2] = 0xC0017600u; /* PKT3_SET_SH_REG, 1 register value (3 words total) */
            pm4_mock[3] = 0x0240u;     /* COMPUTE_USER_DATA_0 */
            pm4_mock[4] = (uint32_t)(tbl_va & UINT64_C(0xFFFFFFFF));
            pm4_mock[5] = OPTI_PS5VK_PKT3_NOP1;
            if (st->host_tpatch_mode == 3) {
                /* Primary hi_base unmapped (!= table_hi), fallback_hi == table_hi -> succeeds on retry */
                primary_hi  = bogus_hi;
                fallback_hi = tbl_hi;
            } else if (st->host_tpatch_mode == 4) {
                /* Both primary and fallback hi_base unmapped -> fail-closed rollback */
                primary_hi  = bogus_hi;
                fallback_hi = tbl_hi ^ (UINT64_C(0x40) << 32);
            } else {
                /* Mode 1/2: primary_hi == table_hi != fake UBO hi_base (mirrors PS5 hi=2 vs UBO hi=0x80) */
                primary_hi  = tbl_hi;
                fallback_hi = bogus_hi;
            }
            if (!tpatch_try_commit(st,
                                   pm4_mock,
                                   6u,
                                   primary_hi,
                                   fallback_hi,
                                   sizeof(st->host_tpatch_table[slot]),
                                   valid_lo,
                                   valid_hi,
                                   inputs,
                                   need_mv_depth,
                                   need_output,
                                   &st->slot_tpatch[slot])) {
                /* Mirror PS5 fail-closed re-record: overwrite mock table with real T#s! */
                for (r = 0u; r < 4u; ++r) {
                    const OptiGfx10Desc *d = tpatch_role_desc(inputs, r);
                    if (d && d->valid) {
                        memcpy(st->host_tpatch_table[slot][r], d->words, 32u);
                    }
                }
            }
        }
        __atomic_fetch_add(&st->real_dispatches, (uint64_t)st->pass_count, __ATOMIC_RELAXED);
#endif
    }

    out_block->words               = st->inline_scratch;
    out_block->word_count          = n;
    out_block->ubo_bytes           = (uint32_t)sizeof(OptiUpscaleUbo);
    st->stats.pm4_words_last_block = n;
    st->stats.real_dispatches      = __atomic_load_n(&st->real_dispatches, __ATOMIC_RELAXED);
    return 0;
}

/* HOT RENDER THREAD: lock-free, zero-alloc, zero-syscall UBO update! */
static int compute_update_ubo_rt(void                  *state,
                                 OptiInlineBlock       *block,
                                 const OptiFrameInputs *inputs,
                                 const OptiConfig      *cfg) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    OptiUpscaleUbo          *ubo;
    int                      need_rst;
    if (!st || !block || !block->ubo_mapped || !inputs || !cfg) {
        return -1;
    }
    if (!opti_gpu_recon_accepts_input(st, inputs)) return -1;
    ubo      = (OptiUpscaleUbo *)block->ubo_mapped;
    need_rst = (int)__atomic_exchange_n(&st->need_reset, 0u, __ATOMIC_ACQ_REL);
    if (st->recon_1800 &&
        (st->last_input_w == 0u || st->last_input_h == 0u ||
         opti_view_jump(st->last_input_w, inputs->render_width) ||
         opti_view_jump(st->last_input_h, inputs->render_height))) {
        need_rst = 1;
    }
    /* Only enable mu-law RCAS decode when an actual mu-law ML pack is loaded! */
    opti_gpu_fill_upscale_ubo_ex(ubo,
                                 inputs,
                                 cfg,
                                 st->build_tag,
                                 (uint8_t)(st->ml_pack_loaded ? st->mu_law_mode : 0u),
                                 need_rst,
                                 st->prep_w,
                                 st->prep_h,
                                 fsr31_profile_for_type(st->type),
                                 st->last_jitter_x,
                                 st->last_jitter_y,
                                 st->last_pre_exposure,
                                 (int)st->has_prev_frame);
    if (st->fsr4i8_active && st->half_mv && inputs->motion_vectors.valid &&
        opti_half_mv_grid(st->half_mv, ubo->fsr_flags, inputs->render_width, inputs->render_height,
                          opti_tsharp_width(inputs->motion_vectors.words),
                          opti_tsharp_height(inputs->motion_vectors.words))) {
        ubo->fsr_flags |= OPTI_FSR_FLAG_HALF_MV;
    }
    if (st->fsr4i8_active && cfg->fsr_int8_optimized == 1u) ubo->_reserved_fsr = 1u;
    if (st->recon_1800) {
        /* Normalize display motion against the actual 4K frame above. Only the
         * reconstruction grid and its history live at the smaller resolution. */
        st->last_input_w = inputs->render_width;
        st->last_input_h = inputs->render_height;
        ubo->output_width = 3200u;
        ubo->output_height = 1800u;
        ubo->out_w_f = 3200.0f;
        ubo->out_h_f = 1800.0f;
        ubo->inv_out_w = 1.0f / 3200.0f;
        ubo->inv_out_h = 1.0f / 1800.0f;
        ubo->scale_x = 3200.0f / (float)inputs->render_width;
        ubo->scale_y = 1800.0f / (float)inputs->render_height;
        ubo->inv_scale_x = 1.0f / ubo->scale_x;
        ubo->inv_scale_y = 1.0f / ubo->scale_y;
        ubo->_reserved_fsr |= 2u;
    }
    st->last_jitter_x     = ubo->jitter_x;
    st->last_jitter_y     = ubo->jitter_y;
    st->last_pre_exposure = ubo->pre_exposure;
    st->has_prev_frame    = 1u;
    opti_ps5vk_flush_cache(block->ubo_mapped, sizeof(OptiUpscaleUbo));
    return 0;
}

static int compute_apply_rcas(void *state, const OptiRcasParams *rcas) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    if (!st || !rcas) {
        return -1;
    }
    st->rcas = *rcas;
    return 0;
}

static void compute_get_stats(const void *state, OptiGpuStats *out_stats) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    if (!out_stats) {
        return;
    }
    if (!st) {
        memset(out_stats, 0, sizeof(*out_stats));
        return;
    }
    *out_stats                 = st->stats;
    out_stats->vram_used_bytes = st->vram_bytes;
    out_stats->real_dispatches = __atomic_load_n(&st->real_dispatches, __ATOMIC_RELAXED);
}

static void compute_on_pause(void *state) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    if (st) {
        st->paused = 1u;
    }
}

static void compute_on_resume(void *state) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    if (st) {
        st->paused = 0u;
        __atomic_store_n(&st->need_reset, 1u, __ATOMIC_RELEASE);
    }
}

static void compute_shutdown(void *state) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    if (!st) {
        return;
    }
    if (st->real_vk_ready && st->vk) {
        destroy_vk_resources(st);
    } else {
        int i;
        for (i = 0; i < 4; ++i) {
            if (st->raw_views[i] != 0u) {
                opti_ps5vk_set_raw_view(st->raw_views[i], NULL);
                st->raw_views[i] = 0u;
            }
        }
    }
    free(st);
}

int opti_gpu_embedded_shaders_ready(void) {
    return (find_embedded_spv("opti_exp", NULL, NULL) &&
            find_embedded_spv("opti_fsr31_prepare", NULL, NULL) &&
            find_embedded_spv("opti_fsr31_reactivity", NULL, NULL) &&
            find_embedded_spv("opti_fsr31_upscale", NULL, NULL) &&
            find_embedded_spv("opti_rcas", NULL, NULL))
               ? 1
               : 0;
}

int opti_gpu_upscaler_is_real_vk(const void *state) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    return (st && st->real_vk_ready) ? 1 : 0;
}

int opti_gpu_upscaler_has_ml_pack(const void *state) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    return (st && st->ml_pack_loaded) ? 1 : 0;
}

void opti_gpu_upscaler_get_ml_info(const void *state, OptiCustomMlInfo *out) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!st) {
        return;
    }
    out->loaded           = st->ml_pack_loaded;
    out->fp16_active      = st->ml_fp16_active;
    out->manifest_version = (uint8_t)st->ml_manifest.manifest_version;
    out->step_count       = st->ml_pack_loaded ? st->ml_manifest.step_count : 0u;
    out->vram_mib         = (uint32_t)((st->vram_bytes + (UINT64_C(1) << 19)) >> 20);
    if (st->ml_detail[0] != '\0') {
        copy_str_trunc(out->detail, sizeof(out->detail), st->ml_detail);
    }
}

int opti_gpu_recon_accepts_input(const void *state, const OptiFrameInputs *inputs) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    return st && inputs && (!st->recon_1800 ||
        (inputs->output_width == 3840u && inputs->output_height == 2160u &&
         inputs->render_width && inputs->render_width <= 3200u &&
         inputs->render_height && inputs->render_height <= 1800u));
}

int opti_gpu_fsr4i8_exp_pass_needed(const OptiConfig *cfg) {
    if (!cfg) {
        return 1;
    }
    /* Fixed exposure writes pre_exposure directly into the UBO; color grade still
     * needs the scene mean written to exp_img[1] by opti_exp.comp. */
    return !(cfg->exposure_mode == (uint32_t)OPTI_EXPOSURE_FIXED &&
             cfg->color_grade_enabled == 0u);
}

uint64_t opti_gpu_upscaler_real_dispatches(const void *state) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    return st ? __atomic_load_n(&st->real_dispatches, __ATOMIC_RELAXED) : 0u;
}

int opti_gpu_upscaler_slot_can_patch_t(const void *state,
                                       uint32_t    ring_slot,
                                       uint8_t     has_depth,
                                       uint8_t     has_mv) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    const OptiSlotTPatch          *tp;
    int                            uses_mv_depth;
    uint8_t                        eff_depth;
    uint8_t                        eff_mv;
    if (!st) {
        return 0;
    }
    tp = &st->slot_tpatch[ring_slot % OPTI_GPU_RING_SLOTS];
    if (!tp->valid || tp->count == 0u || tp->count > OPTI_TPATCH_MAX_ENTRIES) {
        return 0;
    }
    uses_mv_depth = tpatch_uses_mv_depth(st);
    eff_depth     = uses_mv_depth ? has_depth : 0u;
    eff_mv        = uses_mv_depth ? has_mv    : 0u;
    if ((tp->has_depth != 0u) != (eff_depth != 0u) ||
        (tp->has_mv != 0u) != (eff_mv != 0u)) {
        return 0;
    }
    return 1;
}

/* HOT RENDER THREAD: lock-free, zero-alloc, zero-syscall in-place T# descriptor patch */
int opti_gpu_upscaler_patch_slot_t_rt(void                  *state,
                                      uint32_t               ring_slot,
                                      const OptiFrameInputs *inputs) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    const OptiSlotTPatch    *tp;
    int                      uses_mv_depth;
    uint8_t                  eff_depth;
    uint8_t                  eff_mv;
    uint32_t                 i;

    if (!st || !inputs || !inputs->color.valid || !inputs->output.valid) {
        return -1;
    }
    tp = &st->slot_tpatch[ring_slot % OPTI_GPU_RING_SLOTS];
    if (!tp->valid || tp->count == 0u || tp->count > OPTI_TPATCH_MAX_ENTRIES) {
        return -1;
    }
    uses_mv_depth = tpatch_uses_mv_depth(st);
    eff_depth     = uses_mv_depth ? inputs->depth.valid          : 0u;
    eff_mv        = uses_mv_depth ? inputs->motion_vectors.valid : 0u;
    if ((tp->has_depth != 0u) != (eff_depth != 0u) ||
        (tp->has_mv != 0u) != (eff_mv != 0u)) {
        return -1;
    }
    /* Pre-validate all descriptors before mutating any table slot so fail-closed errors
     * never leave a READY ring slot partially patched. */
    for (i = 0u; i < tp->count; ++i) {
        const OptiGfx10Desc *desc = tpatch_role_desc(inputs, (uint32_t)tp->roles[i]);
        if (!desc || !desc->valid || !tp->ptrs[i] || !opti_tsharp_dcc_meta_valid(desc->words)) {
            return -1;
        }
    }
    for (i = 0u; i < tp->count; ++i) {
        const OptiGfx10Desc *desc = tpatch_role_desc(inputs, (uint32_t)tp->roles[i]);
        uint32_t            *dst  = tp->ptrs[i];
        memcpy(dst, desc->words, 32u);
        opti_ps5vk_flush_cache(dst, 32u);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return 0;
}

int opti_gpu_upscaler_read_slot_t_words(const void *state,
                                        uint32_t    ring_slot,
                                        uint32_t    role,
                                        uint32_t    out_words[8]) {
    const OptiComputeBackendState *st = (const OptiComputeBackendState *)state;
    const OptiSlotTPatch          *tp;
    uint32_t                       i;
    if (!st || !out_words || role >= 4u) {
        return 0;
    }
    tp = &st->slot_tpatch[ring_slot % OPTI_GPU_RING_SLOTS];
    if (!tp->valid) {
        return 0;
    }
    for (i = 0u; i < tp->count && i < OPTI_TPATCH_MAX_ENTRIES; ++i) {
        if ((uint32_t)tp->roles[i] == role && tp->ptrs[i] != NULL) {
            memcpy(out_words, tp->ptrs[i], 32u);
            return 1;
        }
    }
    return 0;
}

#ifndef __PROSPERO__
void opti_gpu_upscaler_set_host_tpatch_mode(void *state, int mode) {
    OptiComputeBackendState *st = (OptiComputeBackendState *)state;
    if (st) {
        st->host_tpatch_mode = mode;
    }
}
#endif

static int compute_init_common(void                        **state_out,
                               const OptiBackendInitParams  *params,
                               uint32_t                      type,
                               uint64_t                      vram_est,
                               uint32_t                      passes,
                               uint8_t                       mu_law,
                               const char                   *spv_substr) {
    OptiComputeBackendState *st;
    if (!state_out || !params) {
        return -1;
    }
    if (params->vram_budget_bytes > 0u && vram_est > params->vram_budget_bytes) {
        return -2; /* Exceeds Direct Memory budget */
    }
    st = (OptiComputeBackendState *)calloc(1u, sizeof(*st));
    if (!st) {
        return -1;
    }
    st->type              = type;
    st->build_tag         = (type << 16) ^ (params->output_width ^ (params->output_height << 4));
    st->half_mv           = params->half_mv;
    st->render_w          = params->render_width;
    st->render_h          = params->render_height;
    st->output_w          = params->output_width;
    st->output_h          = params->output_height;
    st->vram_bytes        = vram_est;
    st->pass_count        = passes;
    st->need_reset        = 1u; /* Guardrail: force temporal reset on frame 0 (never read uninit VRAM) */
    st->last_pre_exposure = 1.0f;
    st->mu_law_mode       = mu_law;
    st->spv_embedded_ok   = (uint8_t)(spv_substr ? find_embedded_spv(spv_substr, NULL, NULL) : 0);

    if (type != (uint32_t)OPTI_UPSCALER_PSSR) {
        fsr31_select_prep_dims(st->output_w, st->output_h, st->render_w, st->render_h,
                               params->vram_budget_bytes, &st->prep_w, &st->prep_h);
    }

    if (params->vk_ctx && opti_vk_ctx_is_ready((const OptiVkContext *)params->vk_ctx)) {
        if (init_vk_resources(st, params) != 0) {
            /* Graceful failure triggers OOM/passthrough fallback cleanly */
            free(st);
            return -3;
        }
        st->vram_bytes = opti_vk_ctx_allocated_bytes(st->vk);
        if (st->vram_bytes == 0u) {
            st->vram_bytes = vram_est;
        }
    } else {
#ifdef OPTI_HAVE_PS5VK
        /* Live PS5 module: strictly fail closed when Vulkan is unavailable
         * (never fabricate 0x1001..0x1004 raw_views or call ps5vk_ps5_set_raw_view!) */
        free(st);
        return -4;
#else
        st->raw_views[0] = 0x1001u + (uint64_t)type * 16u;
        st->raw_views[1] = 0x1002u + (uint64_t)type * 16u;
        st->raw_views[2] = 0x1003u + (uint64_t)type * 16u;
        st->raw_views[3] = 0x1004u + (uint64_t)type * 16u;
        if (type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP ||
            type == (uint32_t)OPTI_UPSCALER_FSR4_FULL) {
            const char *dir  = (params->custom_shader_dir && params->custom_shader_dir[0])
                                   ? params->custom_shader_dir
                                   : OPTI_DEFAULT_SHADERS_DIR;
            const char *pack = (type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP) ? "fsr31_sharp"
                                                                             : "fsr4_full";
            const uint32_t ow = st->output_w > 0u ? st->output_w : 3840u;
            const uint32_t oh = st->output_h > 0u ? st->output_h : 2160u;
            if (byo_ml_pack_estimate_vram(dir, pack, ow, oh) > 0u) {
                if (byo_ml_pack_fits_budget(params, dir, pack, ow, oh)) {
                    st->vk = (OptiVkContext *)params->vk_ctx;
                    load_ml_chain_pack(st, dir, pack);
                } else {
                    snprintf(st->ml_detail, sizeof(st->ml_detail), "%s",
                             (type == (uint32_t)OPTI_UPSCALER_FSR4_FULL)
                                 ? "FSR 3.1.6+ Ultra (ML OOM -> 3.1)"
                                 : "FSR 3.1.6+ Sharp (ML OOM -> 3.1)");
                }
            }
        }
#endif
    }

    if (!st->ml_pack_loaded && st->ml_detail[0] == '\0') {
        if (type == (uint32_t)OPTI_UPSCALER_FSR31) {
            snprintf(st->ml_detail, sizeof(st->ml_detail), "FSR 3.1.6 (4-pass MIT)");
        } else if (type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP) {
            snprintf(st->ml_detail, sizeof(st->ml_detail), "FSR 3.1.6+ Sharp (no ML pack)");
        } else if (type == (uint32_t)OPTI_UPSCALER_FSR4_FULL) {
            snprintf(st->ml_detail, sizeof(st->ml_detail), "FSR 3.1.6+ Ultra (no ML pack)");
        }
    }

    *state_out = st;
    return 0;
}

#ifdef OPTI_HAVE_PS5VK
#define OPTI_REAL_COMPUTE_CAP OPTI_CAP_REAL_COMPUTE
#else
#define OPTI_REAL_COMPUTE_CAP OPTI_CAP_NONE
#endif

/* =========================================================================
 * Backend 0: OFF / Passthrough
 * ========================================================================= */
static uint64_t off_estimate_vram(const OptiBackendInitParams *p) { (void)p; return 0u; }
static int off_init(void **s, const OptiBackendInitParams *p)     { (void)p; *s = NULL; return 0; }
static void off_shutdown(void *s)                                 { (void)s; }
static int off_prepare(void *s, const OptiFrameInputs *in, const OptiConfig *c, OptiInlineBlock *b) {
    (void)s; (void)in; (void)c;
    if (b) { memset(b, 0, sizeof(*b)); }
    return 0;
}
static int off_update_ubo(void *s, OptiInlineBlock *b, const OptiFrameInputs *in, const OptiConfig *c) {
    (void)s; (void)b; (void)in; (void)c; return 0;
}
static void off_stats(const void *s, OptiGpuStats *o) { (void)s; if (o) memset(o, 0, sizeof(*o)); }
static void off_noop(void *s) { (void)s; }

const OptiBackend g_opti_backend_off = {
    (uint32_t)OPTI_UPSCALER_OFF,
    "off",
    "OFF (Passthrough)",
    (uint32_t)(OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_BASE_PS5_SAFE),
    off_estimate_vram,
    off_init,
    off_shutdown,
    off_prepare,
    off_update_ubo,
    NULL,
    off_stats,
    off_noop,
    off_noop
};

/* =========================================================================
 * Backend 1: AMD FSR 3.1 (4-Pass MIT FidelityFX FSR 3.1.6 Balanced)
 * ========================================================================= */
static uint64_t fsr31_estimate_vram(const OptiBackendInitParams *p) {
    const uint32_t ow     = (p && p->output_width  > 0u) ? p->output_width  : 3840u;
    const uint32_t oh     = (p && p->output_height > 0u) ? p->output_height : 2160u;
    const uint32_t rw     = (p && p->render_width  > 0u) ? p->render_width  : (ow / 2u);
    const uint32_t rh     = (p && p->render_height > 0u) ? p->render_height : (oh / 2u);
    const uint64_t budget = p ? p->vram_budget_bytes : 0u;
    uint32_t       pw     = 0u;
    uint32_t       ph     = 0u;

    fsr31_select_prep_dims(ow, oh, rw, rh, budget, &pw, &ph);
    /* 2x output RGBA16F history + 6 compact prep-grid aux images + 4 MiB exp/UBO overhead */
    return image_rgba16f_bytes(ow, oh) * 2u + fsr31_aux_vram_bytes(pw, ph) + (UINT64_C(4) << 20);
}
static int fsr31_init(void **s, const OptiBackendInitParams *p) {
    return compute_init_common(s, p, (uint32_t)OPTI_UPSCALER_FSR31,
                               fsr31_estimate_vram(p), 4u, 0u, "opti_fsr31_upscale");
}

const OptiBackend g_opti_backend_fsr31 = {
    (uint32_t)OPTI_UPSCALER_FSR31,
    "fsr31",
    "AMD FSR 3.1.6",
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH | OPTI_CAP_USES_REACTIVE |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_SUPPORTS_RCAS | OPTI_CAP_INLINE_PM4 |
               OPTI_CAP_BASE_PS5_SAFE | OPTI_REAL_COMPUTE_CAP),
    fsr31_estimate_vram,
    fsr31_init,
    compute_shutdown,
    compute_prepare_block,
    compute_update_ubo_rt,
    compute_apply_rcas,
    compute_get_stats,
    compute_on_pause,
    compute_on_resume
};

/* =========================================================================
 * Backend 2: FSR 3.1.6 Sharp (BYO ML Pack if present; else MIT FSR 3.1.6+ Sharp)
 * ========================================================================= */
static uint64_t fsr31_sharp_estimate_vram(const OptiBackendInitParams *p) {
    const uint32_t ow     = (p && p->output_width  > 0u) ? p->output_width  : 2560u;
    const uint32_t oh     = (p && p->output_height > 0u) ? p->output_height : 1440u;
    const char    *dir    = (p && p->custom_shader_dir && p->custom_shader_dir[0])
                                ? p->custom_shader_dir
                                : OPTI_DEFAULT_SHADERS_DIR;
    const uint64_t ml_est = byo_ml_pack_estimate_vram(dir, "fsr31_sharp", ow, oh);
    if (ml_est > 0u && (!p || p->vram_budget_bytes == 0u || ml_est <= p->vram_budget_bytes)) {
        return ml_est;
    }
    return fsr31_estimate_vram(p);
}
static int fsr31_sharp_init(void **s, const OptiBackendInitParams *p) {
    return compute_init_common(s, p, (uint32_t)OPTI_UPSCALER_FSR31_SHARP,
                               fsr31_sharp_estimate_vram(p), 4u, 1u, "opti_fsr31_upscale");
}

const OptiBackend g_opti_backend_fsr31_sharp = {
    (uint32_t)OPTI_UPSCALER_FSR31_SHARP,
    "fsr31_sharp",
    "FSR 3.1.6 Sharp",
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH | OPTI_CAP_USES_REACTIVE |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_SUPPORTS_RCAS | OPTI_CAP_INLINE_PM4 |
               OPTI_CAP_BASE_PS5_SAFE | OPTI_REAL_COMPUTE_CAP),
    fsr31_sharp_estimate_vram,
    fsr31_sharp_init,
    compute_shutdown,
    compute_prepare_block,
    compute_update_ubo_rt,
    compute_apply_rcas,
    compute_get_stats,
    compute_on_pause,
    compute_on_resume
};

/* =========================================================================
 * Backend 3: FSR 3.1.6 Ultra (BYO FSR 4 INT8 / ML Pack if present; else MIT FSR 3.1.6+ Ultra Anti-Shimmer)
 * ========================================================================= */
static uint64_t fsr4_full_estimate_vram(const OptiBackendInitParams *p) {
    uint32_t       ow     = (p && p->output_width  > 0u) ? p->output_width  : 3840u;
    uint32_t       oh     = (p && p->output_height > 0u) ? p->output_height : 2160u;
    const char    *dir    = (p && p->custom_shader_dir && p->custom_shader_dir[0])
                                ? p->custom_shader_dir
                                : OPTI_DEFAULT_SHADERS_DIR;
    if (p && p->reconstruct_1800 == 1u && ow == 3840u && oh == 2160u &&
        p->render_width > 0u && p->render_height > 0u &&
        p->render_width <= 3200u && p->render_height <= 1800u &&
        pack_has_fsr4i8_model(dir, "fsr4_full") && !pack_has_d4rk_model(dir, "fsr4_full")) {
        ow = 3200u;
        oh = 1800u;
    }
    const uint64_t ml_est = byo_ml_pack_estimate_vram(dir, "fsr4_full", ow, oh);
    if (ml_est > 0u && (!p || p->vram_budget_bytes == 0u || ml_est <= p->vram_budget_bytes)) {
        return ml_est;
    }
    return fsr31_estimate_vram(p);
}
static int fsr4_full_init(void **s, const OptiBackendInitParams *p) {
    if (s && p && p->reconstruct_1800 == 1u && p->output_width == 3840u && p->output_height == 2160u &&
        p->render_width && p->render_height && p->render_width <= 3200u && p->render_height <= 1800u) {
        const char *root = (p->custom_shader_dir && *p->custom_shader_dir)
                               ? p->custom_shader_dir : OPTI_DEFAULT_SHADERS_DIR;
        if (pack_has_fsr4i8_model(root, "fsr4_full") && !pack_has_d4rk_model(root, "fsr4_full")) {
            OptiBackendInitParams small = *p;
            void *candidate = NULL;
            small.output_width = 3200u;
            small.output_height = 1800u;
            if (compute_init_common(&candidate, &small, OPTI_UPSCALER_FSR4_FULL,
                                    fsr4_full_estimate_vram(&small), 4u, 1u, "opti_fsr31_upscale") == 0) {
                OptiComputeBackendState *st = (OptiComputeBackendState *)candidate;
                if (st->fsr4i8_active && st->fsr4i8_plan_count == OPTI_FSR4I8_PASS_COUNT) {
                    st->recon_1800 = 1u;
                    snprintf(st->ml_detail, sizeof(st->ml_detail), "FSR4-i8 1800p to 2160p (14p)");
                    *s = st;
                    return 0;
                }
                compute_shutdown(candidate);
            }
        }
    }
    return compute_init_common(s, p, (uint32_t)OPTI_UPSCALER_FSR4_FULL,
                               fsr4_full_estimate_vram(p), 4u, 1u, "opti_fsr31_upscale");
}

const OptiBackend g_opti_backend_fsr4_full = {
    (uint32_t)OPTI_UPSCALER_FSR4_FULL,
    "fsr4_full",
    "FSR 4",
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH | OPTI_CAP_USES_REACTIVE |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_SUPPORTS_RCAS | OPTI_CAP_INLINE_PM4 |
               OPTI_REAL_COMPUTE_CAP),
    fsr4_full_estimate_vram,
    fsr4_full_init,
    compute_shutdown,
    compute_prepare_block,
    compute_update_ubo_rt,
    compute_apply_rcas,
    compute_get_stats,
    compute_on_pause,
    compute_on_resume
};

/* =========================================================================
 * Backend 4: Sony PSSR Passthrough / Control (PS5 Pro Only)
 * ========================================================================= */
static uint64_t pssr_estimate_vram(const OptiBackendInitParams *p) {
    const uint32_t ow = (p && p->output_width  > 0u) ? p->output_width  : 1920u;
    const uint32_t oh = (p && p->output_height > 0u) ? p->output_height : 1080u;
    /* 1x output-res RGBA16F snapshot scratch (hist_imgs[0]) + command/descriptor overhead */
    return image_rgba16f_bytes(ow, oh) + (UINT64_C(8) << 20);
}
static int pssr_init(void **s, const OptiBackendInitParams *p) {
    if (!p || p->console_model == (uint32_t)OPTI_CONSOLE_BASE) {
        return -3; /* Strictly refused on Base PS5 hardware */
    }
    return compute_init_common(s, p, (uint32_t)OPTI_UPSCALER_PSSR,
                               pssr_estimate_vram(p), 1u, 0u, "opti_rcas");
}

const OptiBackend g_opti_backend_pssr = {
    (uint32_t)OPTI_UPSCALER_PSSR,
    "pssr",
    "PSSR (PS5 Pro)",
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH | OPTI_CAP_PS5_PRO_ONLY |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_SUPPORTS_RCAS | OPTI_CAP_INLINE_PM4 |
               OPTI_REAL_COMPUTE_CAP),
    pssr_estimate_vram,
    pssr_init,
    compute_shutdown,
    compute_prepare_block,
    compute_update_ubo_rt,
    compute_apply_rcas,
    compute_get_stats,
    compute_on_pause,
    compute_on_resume
};

/* =========================================================================
 * Backend 5: Pluggable Custom ML v1/v2 / BYO-SPIR-V (DLSS E/K BYO & Custom)
 * ========================================================================= */
static uint64_t custom_ml_estimate_vram(const OptiBackendInitParams *p) {
    const uint32_t ow  = (p && p->output_width  > 0u) ? p->output_width  : 2560u;
    const uint32_t oh  = (p && p->output_height > 0u) ? p->output_height : 1440u;
    const char    *dir = (p && p->custom_shader_dir && p->custom_shader_dir[0])
                             ? p->custom_shader_dir
                             : OPTI_DEFAULT_SHADERS_DIR;
    const char    *pid = p ? p->custom_backend_id : NULL;
    if (pack_has_d4rk_model(dir, pid)) {
        return opti_d4rk_estimate_vram_bytes(ow, oh);
    }
    if (pack_has_fsr4i8_model(dir, pid)) {
        return opti_fsr4i8_estimate_vram_bytes(ow, oh);
    }
    return opti_ml_estimate_pack_vram_bytes(dir, pid, ow, oh);
}
static int custom_ml_init(void **s, const OptiBackendInitParams *p) {
    OptiComputeBackendState *st;
    int                      rc;
    const char              *dir;

    rc = compute_init_common(s, p, (uint32_t)OPTI_UPSCALER_CUSTOM_ML,
                             custom_ml_estimate_vram(p), 4u, 0u, NULL);
    if (rc != 0) {
        return rc;
    }
    st  = (OptiComputeBackendState *)(*s);
    dir = (p->custom_shader_dir && p->custom_shader_dir[0])
              ? p->custom_shader_dir
              : OPTI_DEFAULT_SHADERS_DIR;
    if (p->custom_backend_id && safe_token(p->custom_backend_id, 0)) {
        copy_str_trunc(st->pack_id, sizeof(st->pack_id), p->custom_backend_id);
    }
    /* In host / non-real-VK mode, still validate manifest, require_fp16 & pack assets */
    if (!st->real_vk_ready) {
        st->vk = (OptiVkContext *)p->vk_ctx;
        load_ml_chain_pack(st, dir, st->pack_id[0] ? st->pack_id : NULL);
    }
    return 0;
}

const OptiBackend g_opti_backend_custom_ml = {
    (uint32_t)OPTI_UPSCALER_CUSTOM_ML,
    "custom_ml",
    "Custom ML (BYO-SPIR-V)",
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH | OPTI_CAP_SUPPORTS_HDR |
               OPTI_CAP_SUPPORTS_RCAS | OPTI_CAP_INLINE_PM4 | OPTI_CAP_BYO_SPIRV |
               OPTI_CAP_BASE_PS5_SAFE | OPTI_CAP_SUPPORTS_FP16 | OPTI_REAL_COMPUTE_CAP),
    custom_ml_estimate_vram,
    custom_ml_init,
    compute_shutdown,
    compute_prepare_block,
    compute_update_ubo_rt,
    compute_apply_rcas,
    compute_get_stats,
    compute_on_pause,
    compute_on_resume
};
