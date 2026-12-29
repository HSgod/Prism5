/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-mvfg FSR3 Optical Flow / MOTION / Anti-Lag v3)
 * Copyright (C) 2026 Advanced Micro Devices, Inc. (FidelityFX FSR 3.1 Optical Flow, MIT)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Built-in, 100% open-source Frame Generation backends (ZERO Lossless.dll!):
 *   - OFF
 *   - AMD FSR 3.1 FG (MIT Optical Flow + Dual-Depth MV Frame Interpolation, x2 & x3)
 *   - MOTION         (GPL-3.0 MV + Depth warping, x2, Base PS5 friendly)
 *
 * When OPTI_HAVE_PS5VK=1 and a live OptiVkContext is supplied, compiles real
 * libps5vk compute pipelines (5-level bidirectional opti_fg_of_* +
 * opti_fg_fsr3_interp + opti_fg_motion from build/shaders_spv.h) on the worker
 * thread and keeps generate_frame() on the hot render thread 100% lock-free.
 *
 * Also implements Anti-Lag v3 zero-jitter analytical pre-input pacer (adapted from
 * ps5-mvfg native/m3b3/antilag.inc) to minimize click-to-photon latency under FG.
 */

#include "gpu_internal.h"
#include "ps5vk/ps5vk_opti.h"

#ifdef OPTI_HAVE_SHADERS_SPV
#include "shaders_spv.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Anti-Lag v3 Analytical Pre-Input Pacer (pure C11, host-testable)
 * ========================================================================= */
static const uint64_t k_al_base_margin_ns = UINT64_C(3000000);  /* 3.0 ms lead */
static const uint64_t k_al_max_sleep_ns   = UINT64_C(18000000); /* 18.0 ms hard ceiling */
static const uint64_t k_al_min_remain_ns  = UINT64_C(15000000); /* >= 15 ms for Sim(N+1) */
static const uint64_t k_al_debounce_ns    = UINT64_C(5000000);  /* 5.0 ms duplicate guard */
static const uint64_t k_al_max_extra_ns   = UINT64_C(6000000);  /* +6.0 ms bubble backoff */

void opti_antilag_init(OptiAntiLag *al) {
    if (!al) {
        return;
    }
    memset(al, 0, sizeof(*al));
    al->gpu_dt_ns  = UINT64_C(33366000);
    al->ren_cpu_ns = UINT64_C(13000000);
    __atomic_store_n(&al->ft_ewma_ns, UINT64_C(33366000), __ATOMIC_RELEASE);
}

void opti_antilag_on_gpu_done(OptiAntiLag *al, uint64_t seq, uint64_t now_ns) {
    if (!al) {
        return;
    }
    if (al->last_gpu_seq != 0u && seq == al->last_gpu_seq + 1u && now_ns > al->last_gpu_ns) {
        const uint64_t dt = now_ns - al->last_gpu_ns;
        if (dt >= UINT64_C(5000000) && dt <= UINT64_C(100000000)) {
            al->gpu_dt_ns = (al->gpu_dt_ns * 3u + dt) / 4u;
        }
    }
    al->last_gpu_seq = seq;
    al->last_gpu_ns  = now_ns;
}

void opti_antilag_on_flip_entry(OptiAntiLag *al,
                                uint64_t     now_ns,
                                uint64_t     seq_prev,
                                uint32_t     gpu_label,
                                uint64_t     due_flip_ns) {
    if (!al) {
        return;
    }
    if (al->last_enter_ns != 0u && now_ns >= al->last_enter_ns) {
        const uint64_t cpu_ns = now_ns - al->last_enter_ns;
        if (cpu_ns >= UINT64_C(4000000) && cpu_ns <= UINT64_C(25000000)) {
            al->ren_cpu_ns = (al->ren_cpu_ns * 7u + cpu_ns) / 8u;
        }
    }
    if (al->slept_frame) {
        const int past_grid = (due_flip_ns == 0u || now_ns >= due_flip_ns);
        if (al->gpu_bound_sleep && past_grid && seq_prev > 0u &&
            (int32_t)(gpu_label - (uint32_t)seq_prev) >= 0) {
            al->bubbles++;
            al->extra_margin_ns += UINT64_C(1000000);
            if (al->extra_margin_ns > k_al_max_extra_ns) {
                al->extra_margin_ns = k_al_max_extra_ns;
            }
        } else if (al->extra_margin_ns > 0u) {
            al->extra_margin_ns = al->extra_margin_ns > UINT64_C(40000)
                                      ? (al->extra_margin_ns - UINT64_C(40000))
                                      : 0u;
        }
        al->slept_frame     = 0u;
        al->gpu_bound_sleep = 0u;
    }
}

uint64_t opti_antilag_compute_sleep_ns(OptiAntiLag *al,
                                       uint64_t     now_ns,
                                       uint64_t     flip_seq,
                                       uint32_t     gpu_label,
                                       uint64_t     last_flip_ns,
                                       uint64_t     period_ns,
                                       int          enabled) {
    uint64_t pred_gpu_done = 0u;
    uint64_t due_flip      = 0u;
    uint64_t target_flip;
    uint64_t lead_ns;
    uint64_t cap_ns;
    uint64_t sleep_ns      = 0u;
    int      gpu_binding;

    if (!al) {
        return 0u;
    }
    if (al->last_wake_ns != 0u && now_ns >= al->last_wake_ns &&
        (now_ns - al->last_wake_ns) < k_al_debounce_ns) {
        return 0u;
    }
    if (al->last_enter_ns != 0u && now_ns > al->last_enter_ns) {
        const uint64_t ft = now_ns - al->last_enter_ns;
        if (ft >= UINT64_C(10000000) && ft <= UINT64_C(80000000)) {
            const uint64_t cur_ewma = __atomic_load_n(&al->ft_ewma_ns, __ATOMIC_RELAXED);
            __atomic_store_n(&al->ft_ewma_ns, (cur_ewma * 7u + ft) / 8u, __ATOMIC_RELEASE);
        }
    }
    al->last_enter_ns = now_ns;

    if (!enabled || flip_seq == 0u) {
        al->last_wake_ns = now_ns;
        return 0u;
    }

    if ((int64_t)flip_seq - (int64_t)gpu_label >= 1 &&
        al->last_gpu_seq != 0u && flip_seq > al->last_gpu_seq &&
        (flip_seq - al->last_gpu_seq) <= 3u &&
        now_ns >= al->last_gpu_ns && (now_ns - al->last_gpu_ns) < UINT64_C(150000000)) {
        pred_gpu_done = al->last_gpu_ns + al->gpu_dt_ns * (flip_seq - al->last_gpu_seq);
    }

    if (last_flip_ns != 0u && period_ns != 0u &&
        now_ns >= last_flip_ns && (now_ns - last_flip_ns) < UINT64_C(150000000)) {
        due_flip = last_flip_ns + period_ns;
    }

    gpu_binding = (pred_gpu_done > due_flip);
    target_flip = gpu_binding ? pred_gpu_done : due_flip;
    lead_ns     = al->ren_cpu_ns + k_al_base_margin_ns + al->extra_margin_ns;
    {
        const uint64_t ewma_ns = __atomic_load_n(&al->ft_ewma_ns, __ATOMIC_RELAXED);
        cap_ns = (ewma_ns > k_al_min_remain_ns)
                     ? (ewma_ns - k_al_min_remain_ns)
                     : 0u;
    }
    if (cap_ns > k_al_max_sleep_ns) {
        cap_ns = k_al_max_sleep_ns;
    }

    if (cap_ns > 0u && target_flip > lead_ns && (target_flip - lead_ns) > now_ns) {
        sleep_ns = (target_flip - lead_ns) - now_ns;
        if (sleep_ns > cap_ns) {
            sleep_ns = cap_ns;
        }
        al->sleeps++;
        al->sleep_total_ns += sleep_ns;
        al->slept_frame     = 1u;
        al->gpu_bound_sleep = (uint8_t)(gpu_binding ? 1u : 0u);
    }
    al->last_wake_ns = now_ns + sleep_ns;
    return sleep_ns;
}

/* Sub-frame interpolation factor t in (0, 1): x2 -> 0.5, x3 -> 1/3 & 2/3 */
float opti_fg_subframe_t(uint32_t sub_index, uint32_t multiplier) {
    if (multiplier == (uint32_t)OPTI_FG_MULT_X3) {
        return (sub_index <= 1u) ? (1.0f / 3.0f) : (2.0f / 3.0f);
    }
    return 0.5f;
}

/* =========================================================================
 * Open-Source Frame Generation Backends (OFF / FSR 3.1 FG / MOTION)
 * ========================================================================= */
typedef struct OptiFgOfPushConst {
    uint32_t src_wh;    /* low16: src_w,    high16: src_h */
    uint32_t dst_wh;    /* low16: dst_w,    high16: dst_h */
    uint32_t flags;     /* bit0: hdr10_pq, bit1: has_coarse, bit2: is_finest */
    uint32_t level;
    float    scale_x;
    float    scale_y;
    uint32_t coarse_wh; /* low16: coarse_w, high16: coarse_h */
    uint32_t _pad;
} OptiFgOfPushConst;

typedef char opti_fg_of_pc_size_check[
    (sizeof(OptiFgOfPushConst) == 32u && sizeof(OptiFgOfPushConst) <= 128u) ? 1 : -1
];

typedef char opti_fg_motion_pc_size_check[
    (sizeof(OptiFgMotionPushConst) == 32u && sizeof(OptiFgMotionPushConst) <= 128u) ? 1 : -1
];

static uint32_t fg_pack_wh16(uint32_t w, uint32_t h) {
    if (w == 0u)      { w = 1u; }
    if (h == 0u)      { h = 1u; }
    if (w > 0xFFFFu)  { w = 0xFFFFu; }
    if (h > 0xFFFFu)  { h = 0xFFFFu; }
    return (w & 0xFFFFu) | ((h & 0xFFFFu) << 16);
}

static uint32_t fg_fnv1a32_u32(uint32_t h, uint32_t v) {
    uint32_t i;
    for (i = 0u; i < 4u; ++i) {
        h ^= (v >> (i * 8u)) & 0xFFu;
        h *= UINT32_C(16777619);
    }
    return h;
}

static void fg_resolve_tsharp_dims(const OptiGfx10Desc *desc,
                                   uint32_t             fb_w,
                                   uint32_t             fb_h,
                                   uint32_t            *w_out,
                                   uint32_t            *h_out) {
    uint32_t w = fb_w;
    uint32_t h = fb_h;
    if (desc && desc->valid) {
        const uint32_t tw = opti_tsharp_width(desc->words);
        const uint32_t th = opti_tsharp_height(desc->words);
        if (tw >= 64u && tw <= 16384u && th >= 64u && th <= 16384u) {
            w = tw;
            h = th;
        }
    }
    *w_out = (w > 0u) ? w : 1u;
    *h_out = (h > 0u) ? h : 1u;
}

void opti_gpu_fg_build_motion_pc(OptiFgMotionPushConst *pc_out,
                                 const OptiFrameInputs *inputs,
                                 const OptiConfig      *cfg,
                                 uint32_t               out_w,
                                 uint32_t               out_h,
                                 uint32_t               fallback_w,
                                 uint32_t               fallback_h,
                                 uint8_t                hdr_pq,
                                 uint32_t               sub_index,
                                 uint32_t               sub_count,
                                 int                    allow_cut_reset) {
    uint32_t       mv_fb_w;
    uint32_t       mv_fb_h;
    uint32_t       mv_w = 1u;
    uint32_t       mv_h = 1u;
    uint32_t       dep_w = 1u;
    uint32_t       dep_h = 1u;
    const uint32_t sc = (sub_count >= 2u) ? 2u : 1u;
    const float    in_sx = (inputs && inputs->mv_scale_x != 0.0f) ? inputs->mv_scale_x : 1.0f;
    const float    in_sy = (inputs && inputs->mv_scale_y != 0.0f) ? inputs->mv_scale_y : 1.0f;
    const float    cfg_sx = cfg ? cfg->mv_scale_x : 1.0f;
    const float    cfg_sy = cfg ? cfg->mv_scale_y : 1.0f;
    const uint8_t  inv_z = inputs ? inputs->depth_inverted : (cfg ? cfg->depth_inverted : 1u);
    uint32_t       flags = 0u;

    if (!pc_out) {
        return;
    }
    memset(pc_out, 0, sizeof(*pc_out));

    mv_fb_w = (inputs && inputs->render_width > 0u)
                  ? inputs->render_width
                  : (fallback_w > 0u ? fallback_w : out_w);
    mv_fb_h = (inputs && inputs->render_height > 0u)
                  ? inputs->render_height
                  : (fallback_h > 0u ? fallback_h : out_h);

    fg_resolve_tsharp_dims(inputs ? &inputs->motion_vectors : NULL,
                           mv_fb_w, mv_fb_h, &mv_w, &mv_h);
    fg_resolve_tsharp_dims(inputs ? &inputs->depth : NULL,
                           mv_w, mv_h, &dep_w, &dep_h);

    /* P0-C DRS fix: clamp MV & Depth sampling dims to active DRS render viewport
     * (e.g. 2112x1188 inside a 2560x1440 allocated T# surface), NEVER sampling
     * uninitialized right/bottom DRS padding or stretching UVs by 2560/2112! */
    if (inputs && inputs->render_width >= 64u && inputs->render_height >= 64u) {
        const int mv_display_res =
            (inputs->motion_vectors.valid && inputs->depth.valid &&
             inputs->output_width > inputs->render_width &&
             mv_w == inputs->output_width && mv_h == inputs->output_height &&
             dep_w < mv_w);
        if (!mv_display_res) {
            if (inputs->render_width < mv_w)  { mv_w = inputs->render_width;  }
            if (inputs->render_height < mv_h) { mv_h = inputs->render_height; }
        }
        if (inputs->render_width < dep_w)  { dep_w = inputs->render_width;  }
        if (inputs->render_height < dep_h) { dep_h = inputs->render_height; }
    }

    if (cfg && cfg->fg_hud_protect != 0u)              { flags |= 1u;  }
    if (allow_cut_reset && inputs && inputs->reset)    { flags |= 2u;  }
    if (inv_z != 0u)                                   { flags |= 4u;  }
    if (hdr_pq != 0u)                                  { flags |= 8u;  }
    if (inputs && inputs->depth.valid)                 { flags |= 16u; }
    if (inputs && inputs->motion_vectors.valid)        { flags |= 32u; }
    if (sc >= 2u)                                      { flags |= 64u; }

    pc_out->out_wh     = fg_pack_wh16(out_w, out_h);
    pc_out->mv_wh      = fg_pack_wh16(mv_w, mv_h);
    pc_out->dep_wh     = fg_pack_wh16(dep_w, dep_h);
    pc_out->flags      = flags;
    pc_out->t          = opti_fg_subframe_t(sub_index + 1u, sc + 1u);
    pc_out->mv_scale_x = in_sx * cfg_sx;
    pc_out->mv_scale_y = in_sy * cfg_sy;
    pc_out->_pad       = 0u;
}

static const uint32_t k_of_luma_w[OPTI_FG_OF_LEVELS] = { 960u, 480u, 240u, 120u, 60u };
static const uint32_t k_of_luma_h[OPTI_FG_OF_LEVELS] = { 540u, 270u, 135u,  68u, 34u };
static const uint32_t k_of_flow_w[OPTI_FG_OF_LEVELS] = { 240u, 120u,  60u,  30u, 15u };
static const uint32_t k_of_flow_h[OPTI_FG_OF_LEVELS] = { 135u,  68u,  34u,  17u,  9u };

void opti_gpu_fg_get_of_pyramid_info(OptiFgOfPyramidInfo *out) {
    uint64_t luma_bytes = 0u;
    uint64_t flow_bytes = 0u;
    uint32_t i;

    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->levels            = OPTI_FG_OF_LEVELS;
    out->fine_flow_w       = OPTI_FG_OF_FLOW_W;
    out->fine_flow_h       = OPTI_FG_OF_FLOW_H;
    out->flow_format       = OPTI_FG_OF_FLOW_FMT;
    out->flow_bytes_per_px = 8u; /* RGBA16F: .rg=flow, .b=confidence, .a=2.0 cut / [0,1] edge */
    out->of_desc_sets      = OPTI_FG_OF_DESC_SETS;
    out->of_barriers       = OPTI_FG_OF_BARRIERS;
    out->of_dispatches     = 32u; /* 2 luma + 8 down + 10 fwd/bwd search + 10 fwd/bwd filter + 1 search_fine + 1 filter */

    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        out->luma_w[i] = k_of_luma_w[i];
        out->luma_h[i] = k_of_luma_h[i];
        out->flow_w[i] = k_of_flow_w[i];
        out->flow_h[i] = k_of_flow_h[i];
        luma_bytes    += (uint64_t)k_of_luma_w[i] * (uint64_t)k_of_luma_h[i] * 2u; /* A + B R8UI */
        flow_bytes    += (uint64_t)k_of_flow_w[i] * (uint64_t)k_of_flow_h[i] * 8u * 4u; /* fwd/bwd raw + filtered RGBA16F */
    }
    /* L0_fine raw + filtered finest forward flow textures (2 x 480x270 RGBA16F) */
    flow_bytes += (uint64_t)OPTI_FG_OF_FLOW_W * (uint64_t)OPTI_FG_OF_FLOW_H * 8u * 2u;
    out->total_vram_bytes = luma_bytes + flow_bytes;
}

void opti_gpu_fg_apply_of_motion_pc(OptiFgMotionPushConst *pc) {
    if (!pc) {
        return;
    }
    pc->mv_wh      = fg_pack_wh16(OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H);
    pc->dep_wh     = pc->mv_wh;
    pc->flags      = (pc->flags & ~16u) | 32u | 128u; /* !has_depth | has_mv | of_mode */
    pc->mv_scale_x = 1.0f;
    pc->mv_scale_y = 1.0f;
}

void opti_gpu_fg_apply_fsr3_interp_pc(OptiFgMotionPushConst *pc) {
    if (!pc) {
        return;
    }
    pc->mv_wh      = fg_pack_wh16(OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H); /* 480x270 fwd flow */
    pc->dep_wh     = fg_pack_wh16(k_of_flow_w[0], k_of_flow_h[0]);       /* 240x135 bwd flow */
    pc->flags      = pc->flags | 16u | 32u | 128u; /* has_bwd | has_mv | of_mode */
    pc->mv_scale_x = 1.0f;
    pc->mv_scale_y = 1.0f;
}

uint32_t opti_gpu_fg_compute_cfg_hash(const OptiFrameInputs *inputs,
                                      const OptiConfig      *cfg,
                                      uint8_t                swap_hdr) {
    uint32_t      h      = UINT32_C(2166136261);
    const float   in_sx  = (inputs && inputs->mv_scale_x != 0.0f) ? inputs->mv_scale_x : 1.0f;
    const float   in_sy  = (inputs && inputs->mv_scale_y != 0.0f) ? inputs->mv_scale_y : 1.0f;
    const float   mv_sx  = in_sx * (cfg ? cfg->mv_scale_x : 1.0f);
    const float   mv_sy  = in_sy * (cfg ? cfg->mv_scale_y : 1.0f);
    const uint8_t inv_z  = inputs ? inputs->depth_inverted : (cfg ? cfg->depth_inverted : 1u);
    uint32_t      sx_raw = 0u;
    uint32_t      sy_raw = 0u;

    memcpy(&sx_raw, &mv_sx, sizeof(sx_raw));
    memcpy(&sy_raw, &mv_sy, sizeof(sy_raw));

    h = fg_fnv1a32_u32(h, (cfg && cfg->fg_hud_protect != 0u) ? 1u : 0u);
    if (cfg && cfg->fg_hud_protect && cfg->gta_hud_detail) h = fg_fnv1a32_u32(h, 512u);
    h = fg_fnv1a32_u32(h, inv_z ? 1u : 0u);
    h = fg_fnv1a32_u32(h, swap_hdr ? 1u : 0u);
    h = fg_fnv1a32_u32(h, sx_raw);
    h = fg_fnv1a32_u32(h, sy_raw);
    h = fg_fnv1a32_u32(h, inputs ? inputs->render_width : 0u);
    h = fg_fnv1a32_u32(h, inputs ? inputs->render_height : 0u);
    return h;
}

typedef struct OptiFgBlitPushConst {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t flags; /* bit 0: hdr10_pq, bit 1: swap_rb (BGRA), bit 2: linear_to_srgb */
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} OptiFgBlitPushConst;

typedef struct OptiFgSnapPushConst {
    uint32_t width;
    uint32_t height;
    uint32_t _pad0;
    uint32_t _pad1;
} OptiFgSnapPushConst;

#define OPTI_FG_CMD_SLOTS 16u /* Up to 8 swapchain buffers x 2 output parities (zero VkCmdBuf aliasing) */
_Static_assert(OPTI_FG_CMD_SLOTS >= OPTI_GPU_RING_SLOTS,
               "OPTI_FG_CMD_SLOTS must cover OPTI_GPU_RING_SLOTS");

typedef struct OptiFgState {
    uint32_t          mode;
    uint32_t          width;
    uint32_t          height;
    uint64_t          vram_bytes;
    struct OptiLsfg4 *lsfg;
    uint64_t          lsfg_token;          /* Exact real-flip token set by begin_frame for emit */
    uint8_t           lsfg_logged;
    uint8_t           paused;
    uint8_t           has_prev_frame;
    uint8_t           real_vk_ready;
    uint8_t           of_ready;            /* 1 = 5-level bidirectional standalone OF pyramid ready */
    uint8_t           gta_vi_fg;
    uint8_t           keep_src_dcc;        /* GY only: preserve source T# words 6/7 for LSFG */
    uint8_t           fsr3_interp_ready;   /* 1 = opti_fg_fsr3_interp bidirectional shader ready */
    uint8_t           blit_ready;
    uint8_t           gen_out_ready;       /* 1 = lazy gen_out_img + motion/blit sets allocated */
    uint8_t           legacy_prev_ready;
    uint8_t           raw_bound[5];        /* 0..3 = raw_imgs[0..3], 4 = raw_scanout_img */
    volatile uint8_t  of_fg_active;        /* 1 = latest swapchain FG block uses standalone OF */
    uint32_t          active_raw_views;    /* Live bound FG raw views (MUST return to 0!) */
    uint32_t          peak_raw_views;      /* High-water mark (MUST stay <= 4 for PS5VK 8-slot cap) */
    uint64_t          frames_generated;
    uint64_t          frames_held_cut;
    volatile uint64_t real_dispatches;
    OptiGfx10Desc     prev_color;
    uint32_t          marker_scratch;

    /* Real libps5vk resources (allocated on worker thread ONLY) */
    OptiVkContext    *vk;
    uint64_t          sync_marker_va;
    OptiVkImage       raw_imgs[4];         /* 0=prev_swap, 1=cur_swap/cur_out, 2=mv, 3=depth */
    OptiVkImage       raw_scanout_img;     /* Single shared 8x8 RGBA8 placeholder -> scanout T# */
    OptiVkImage       prev_imgs[2];        /* Lazy-allocated ONLY if legacy pre-tonemap path runs */
    OptiVkImage       gen_out_img;         /* ow x oh RGBA16F generated sub-frame */

    /* Standalone 5-level bidirectional + L0_fine Optical Flow pyramid (~4.61 MiB VRAM total) */
    OptiVkImage       of_luma_a[OPTI_FG_OF_LEVELS];       /* 960x540..60x34 R8UI (prev_swap) */
    OptiVkImage       of_luma_b[OPTI_FG_OF_LEVELS];       /* 960x540..60x34 R8UI (cur_swap) */
    OptiVkImage       of_flow[OPTI_FG_OF_LEVELS];         /* 240x135..15x9 fwd (B->A) raw RGBA16F */
    OptiVkImage       of_flow_tmp[OPTI_FG_OF_LEVELS];     /* 240x135..15x9 fwd coarse-filtered RGBA16F */
    OptiVkImage       of_flow_bwd[OPTI_FG_OF_LEVELS];     /* 240x135..15x9 bwd (A->B) raw RGBA16F */
    OptiVkImage       of_flow_bwd_tmp[OPTI_FG_OF_LEVELS]; /* 240x135..15x9 bwd filtered RGBA16F ([0]=final) */
    OptiVkImage       of_flow_fine;                       /* 480x270 RGBA16F L0_fine fwd raw flow -> filter */
    OptiVkImage       of_flow_filt;                       /* 480x270 RGBA16F L0_fine fwd filtered flow */

    OptiVkComputePipe pipe_luma;
    OptiVkComputePipe pipe_of_down;
    OptiVkComputePipe pipe_of_search;
    OptiVkComputePipe pipe_of_filter;
    OptiVkComputePipe pipe_fsr3_interp;
    OptiVkComputePipe pipe_motion;
    OptiVkComputePipe pipe_blit;
    OptiVkComputePipe pipe_snap;
    uint64_t          desc_pool;
    uint64_t          set_of_luma_a;                        /* raw_imgs[0] -> of_luma_a[0] */
    uint64_t          set_of_luma_b;                        /* raw_imgs[1] -> of_luma_b[0] */
    uint64_t          set_of_down_a[OPTI_FG_OF_LEVELS - 1u];/* L0->L1..L3->L4 for A */
    uint64_t          set_of_down_b[OPTI_FG_OF_LEVELS - 1u];/* L0->L1..L3->L4 for B */
    uint64_t          set_of_search[OPTI_FG_OF_LEVELS];     /* L0..L4 fwd search (B->A) */
    uint64_t          set_of_filter_lvl[OPTI_FG_OF_LEVELS]; /* L0..L4 fwd filter */
    uint64_t          set_of_search_bwd[OPTI_FG_OF_LEVELS]; /* L0..L4 bwd search (A->B) */
    uint64_t          set_of_filter_bwd[OPTI_FG_OF_LEVELS]; /* L0..L4 bwd filter */
    uint64_t          set_of_search_fine;                   /* L0_fine fwd (480x270) */
    uint64_t          set_of_filter;                        /* of_flow_fine -> of_flow_filt (480x270) */
    uint64_t          set_swap_motion;     /* raw_imgs[0..3] -> gen_out_img (3D MV path) */
    uint64_t          set_swap_motion_of;  /* raw_imgs[0,1] + of_flow_filt -> gen_out_img (fallback OF) */
    uint64_t          set_swap_fsr3_interp;/* raw_imgs[0,1] + of_flow_filt + of_flow_bwd_tmp[0] -> raw_scanout_img */
    uint64_t          set_blit;            /* gen_out_img -> raw_scanout_img (flags=0 exact blit) */
    uint64_t          set_real_copy;       /* raw_imgs[1] -> raw_scanout_img (1:1 real-frame copy) */
    uint64_t          set_motion[2];       /* Lazy legacy sets (prev_imgs -> gen_out_img) */
    uint64_t          set_snap[2];         /* Lazy legacy sets (raw_imgs[1] -> prev_imgs) */
    void             *cmd_bufs[OPTI_FG_CMD_SLOTS];
} OptiFgState;

static void fg_apply_gta_flags(OptiFgMotionPushConst *pc, const OptiFgState *st, const OptiConfig *cfg) {
    if (!st->gta_vi_fg) return;
    pc->flags |= 256u;
    if (cfg && cfg->fg_hud_protect && cfg->gta_hud_detail) pc->flags |= 512u;
}

static void fg_set_raw_slot(OptiFgState *st, uint32_t slot, const uint32_t *words) {
    OptiVkImageView view = (OptiVkImageView)0;
    if (!st || slot >= 5u) {
        return;
    }
    if (slot < 4u) {
        view = (OptiVkImageView)(uintptr_t)st->raw_imgs[slot].view;
    } else {
        view = (OptiVkImageView)(uintptr_t)st->raw_scanout_img.view;
    }
    if (view != (OptiVkImageView)0) {
        opti_ps5vk_set_raw_view(view, words);
    }
    if (words != NULL) {
        if (!st->raw_bound[slot]) {
            st->raw_bound[slot] = 1u;
            st->active_raw_views++;
            if (st->active_raw_views > st->peak_raw_views) {
                st->peak_raw_views = st->active_raw_views;
            }
        }
    } else if (st->raw_bound[slot]) {
        st->raw_bound[slot] = 0u;
        if (st->active_raw_views > 0u) {
            st->active_raw_views--;
        }
    }
}

static void fg_clear_all_raw_views(OptiFgState *st) {
    uint32_t i;
    if (!st) {
        return;
    }
    for (i = 0u; i < 5u; ++i) {
        if (st->raw_bound[i] ||
            (i < 4u ? (uintptr_t)st->raw_imgs[i].view != 0u
                    : (uintptr_t)st->raw_scanout_img.view != 0u)) {
            fg_set_raw_slot(st, i, NULL);
        }
    }
}

static int find_fg_spv(const char *substr, const uint32_t **words_out, size_t *count_out) {
#ifdef OPTI_HAVE_SHADERS_SPV
    size_t i;
    for (i = 0u; i < (size_t)OPTI_SPV_SHADER_COUNT; ++i) {
        if (strstr(g_opti_spv_shaders[i].name, substr) != NULL &&
            g_opti_spv_shaders[i].word_count > 0u) {
            *words_out = g_opti_spv_shaders[i].words;
            *count_out = g_opti_spv_shaders[i].word_count;
            return 1;
        }
    }
#else
    (void)substr;
#endif
    *words_out = NULL;
    *count_out = 0u;
    return 0;
}

static uint64_t fg_surface_bytes(uint32_t w, uint32_t h) {
    const uint64_t aw = (w > 0u ? (uint64_t)w : 2560u);
    const uint64_t ah = (h > 0u ? (uint64_t)h : 1440u);
    return ((aw * ah * 4u) + 0xFFFFFu) & ~UINT64_C(0xFFFFF);
}

static void fg_destroy_vk(OptiFgState *st) {
    uint32_t i;
    if (!st || !st->vk) {
        return;
    }
    fg_clear_all_raw_views(st);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_luma);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_down);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_search);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_filter);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_fsr3_interp);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_motion);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_blit);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_snap);
    if (st->desc_pool != 0u) {
        opti_vk_destroy_desc_pool(st->vk, st->desc_pool);
        st->desc_pool = 0u;
    }
    opti_vk_free_cmd_bufs(st->vk, OPTI_FG_CMD_SLOTS, st->cmd_bufs);
    opti_vk_destroy_image(st->vk, &st->of_flow_filt);
    opti_vk_destroy_image(st->vk, &st->of_flow_fine);
    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        opti_vk_destroy_image(st->vk, &st->of_flow_bwd_tmp[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow_bwd[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow_tmp[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow[i]);
        opti_vk_destroy_image(st->vk, &st->of_luma_b[i]);
        opti_vk_destroy_image(st->vk, &st->of_luma_a[i]);
    }
    opti_vk_destroy_image(st->vk, &st->gen_out_img);
    for (i = 0u; i < 2u; ++i) {
        opti_vk_destroy_image(st->vk, &st->prev_imgs[i]);
    }
    opti_vk_destroy_image(st->vk, &st->raw_scanout_img);
    for (i = 0u; i < 4u; ++i) {
        opti_vk_destroy_image(st->vk, &st->raw_imgs[i]);
    }
    st->real_vk_ready     = 0u;
    st->of_ready          = 0u;
    st->fsr3_interp_ready = 0u;
    st->blit_ready        = 0u;
    st->gen_out_ready     = 0u;
    st->legacy_prev_ready = 0u;
    __atomic_store_n(&st->of_fg_active, 0u, __ATOMIC_RELEASE);
}

static void fg_destroy_of_vk(OptiFgState *st) {
    uint32_t i;
    if (!st || !st->vk) {
        return;
    }
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_luma);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_down);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_search);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_of_filter);
    opti_vk_destroy_compute_pipe(st->vk, &st->pipe_fsr3_interp);
    opti_vk_destroy_image(st->vk, &st->of_flow_filt);
    opti_vk_destroy_image(st->vk, &st->of_flow_fine);
    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        opti_vk_destroy_image(st->vk, &st->of_flow_bwd_tmp[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow_bwd[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow_tmp[i]);
        opti_vk_destroy_image(st->vk, &st->of_flow[i]);
        opti_vk_destroy_image(st->vk, &st->of_luma_b[i]);
        opti_vk_destroy_image(st->vk, &st->of_luma_a[i]);
    }
    st->set_of_luma_a        = 0u;
    st->set_of_luma_b        = 0u;
    memset(st->set_of_down_a, 0, sizeof(st->set_of_down_a));
    memset(st->set_of_down_b, 0, sizeof(st->set_of_down_b));
    memset(st->set_of_search, 0, sizeof(st->set_of_search));
    memset(st->set_of_filter_lvl, 0, sizeof(st->set_of_filter_lvl));
    memset(st->set_of_search_bwd, 0, sizeof(st->set_of_search_bwd));
    memset(st->set_of_filter_bwd, 0, sizeof(st->set_of_filter_bwd));
    st->set_of_search_fine   = 0u;
    st->set_of_filter        = 0u;
    st->set_swap_fsr3_interp = 0u;
    st->of_ready             = 0u;
    st->fsr3_interp_ready    = 0u;
}

static int fg_init_of_vk(OptiFgState *st) {
    static const OptiVkBindingDesc k_pair_binds[2] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    static const OptiVkBindingDesc k_search_binds[4] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 3u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    static const OptiVkBindingDesc k_interp_binds[5] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 3u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 4u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    const uint32_t *spv_luma = NULL, *spv_down = NULL, *spv_search = NULL, *spv_filt = NULL;
    const uint32_t *spv_interp = NULL;
    size_t          n_luma = 0u, n_down = 0u, n_search = 0u, n_filt = 0u, n_interp = 0u;
    OptiVkDescWrite w2[2];
    OptiVkDescWrite w4[4];
    OptiVkDescWrite w5[5];
    uint32_t        i;

    if (!find_fg_spv("opti_fg_of_luma", &spv_luma, &n_luma) ||
        !find_fg_spv("opti_fg_of_down", &spv_down, &n_down) ||
        !find_fg_spv("opti_fg_of_search", &spv_search, &n_search) ||
        !find_fg_spv("opti_fg_of_filter", &spv_filt, &n_filt)) {
        return 0;
    }
    (void)find_fg_spv("opti_fg_fsr3_interp", &spv_interp, &n_interp);

    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        if (opti_vk_create_image_2d(st->vk, k_of_luma_w[i], k_of_luma_h[i], (uint32_t)OPTI_VK_FMT_R8UI,
                                    1, 1, &st->of_luma_a[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, k_of_luma_w[i], k_of_luma_h[i], (uint32_t)OPTI_VK_FMT_R8UI,
                                    1, 1, &st->of_luma_b[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, k_of_flow_w[i], k_of_flow_h[i], OPTI_FG_OF_FLOW_FMT,
                                    1, 1, &st->of_flow[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, k_of_flow_w[i], k_of_flow_h[i], OPTI_FG_OF_FLOW_FMT,
                                    1, 1, &st->of_flow_tmp[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, k_of_flow_w[i], k_of_flow_h[i], OPTI_FG_OF_FLOW_FMT,
                                    1, 1, &st->of_flow_bwd[i]) != 0 ||
            opti_vk_create_image_2d(st->vk, k_of_flow_w[i], k_of_flow_h[i], OPTI_FG_OF_FLOW_FMT,
                                    1, 1, &st->of_flow_bwd_tmp[i]) != 0) {
            goto fail;
        }
    }
    if (opti_vk_create_image_2d(st->vk, OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H, OPTI_FG_OF_FLOW_FMT,
                                1, 1, &st->of_flow_fine) != 0 ||
        opti_vk_create_image_2d(st->vk, OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H, OPTI_FG_OF_FLOW_FMT,
                                1, 1, &st->of_flow_filt) != 0) {
        goto fail;
    }

    if (opti_vk_create_compute_pipe(st->vk, spv_luma, n_luma, k_pair_binds, 2u,
                                    (uint32_t)sizeof(OptiFgOfPushConst), &st->pipe_luma) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_down, n_down, k_pair_binds, 2u,
                                    (uint32_t)sizeof(OptiFgOfPushConst), &st->pipe_of_down) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_search, n_search, k_search_binds, 4u,
                                    (uint32_t)sizeof(OptiFgOfPushConst), &st->pipe_of_search) != 0 ||
        opti_vk_create_compute_pipe(st->vk, spv_filt, n_filt, k_pair_binds, 2u,
                                    (uint32_t)sizeof(OptiFgOfPushConst), &st->pipe_of_filter) != 0) {
        goto fail;
    }

    /* Luma extraction sets: raw_imgs[0] -> of_luma_a[0], raw_imgs[1] -> of_luma_b[0] */
    memset(w2, 0, sizeof(w2));
    w2[0].binding = 0u; w2[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w2[0].img = &st->raw_imgs[0];
    w2[1].binding = 1u; w2[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w2[1].img = &st->of_luma_a[0];
    if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_luma,
                                     w2, 2u, &st->set_of_luma_a) != 0) {
        goto fail;
    }
    w2[0].img = &st->raw_imgs[1];
    w2[1].img = &st->of_luma_b[0];
    if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_luma,
                                     w2, 2u, &st->set_of_luma_b) != 0) {
        goto fail;
    }

    /* Pyramid downsample sets: L0->L1, L1->L2, L2->L3 for both A and B */
    for (i = 0u; i < OPTI_FG_OF_LEVELS - 1u; ++i) {
        w2[0].img = &st->of_luma_a[i];
        w2[1].img = &st->of_luma_a[i + 1u];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_down,
                                         w2, 2u, &st->set_of_down_a[i]) != 0) {
            goto fail;
        }
        w2[0].img = &st->of_luma_b[i];
        w2[1].img = &st->of_luma_b[i + 1u];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_down,
                                         w2, 2u, &st->set_of_down_b[i]) != 0) {
            goto fail;
        }
    }

    /* 5-level bidirectional coarse-to-fine search sets (fwd B->A and bwd A->B) */
    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        memset(w4, 0, sizeof(w4));
        w4[0].binding = 0u; w4[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w4[0].img = &st->of_luma_a[i];
        w4[1].binding = 1u; w4[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w4[1].img = &st->of_luma_b[i];
        w4[2].binding = 2u; w4[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE;
        w4[2].img     = (i + 1u < OPTI_FG_OF_LEVELS) ? &st->of_flow_tmp[i + 1u] : &st->of_flow_filt;
        w4[3].binding = 3u; w4[3].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w4[3].img = &st->of_flow[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_search,
                                         w4, 4u, &st->set_of_search[i]) != 0) {
            goto fail;
        }

        /* Backward search swaps bindings 0 & 1 (luma_b as target, luma_a as source -> A->B flow) */
        w4[0].img = &st->of_luma_b[i];
        w4[1].img = &st->of_luma_a[i];
        w4[2].img = (i + 1u < OPTI_FG_OF_LEVELS) ? &st->of_flow_bwd_tmp[i + 1u] : &st->of_flow_filt;
        w4[3].img = &st->of_flow_bwd[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_search,
                                         w4, 4u, &st->set_of_search_bwd[i]) != 0) {
            goto fail;
        }
    }

    /* 5-level bidirectional 3x3 outlier-rejecting filter sets */
    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        w2[0].img = &st->of_flow[i];
        w2[1].img = &st->of_flow_tmp[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_filter,
                                         w2, 2u, &st->set_of_filter_lvl[i]) != 0) {
            goto fail;
        }
        w2[0].img = &st->of_flow_bwd[i];
        w2[1].img = &st->of_flow_bwd_tmp[i];
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_filter,
                                         w2, 2u, &st->set_of_filter_bwd[i]) != 0) {
            goto fail;
        }
    }

    /* L0_fine refinement search set: of_luma_{a,b}[0] (960x540) + of_flow_tmp[0] (240x135) -> of_flow_fine (480x270) */
    memset(w4, 0, sizeof(w4));
    w4[0].binding = 0u; w4[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w4[0].img = &st->of_luma_a[0];
    w4[1].binding = 1u; w4[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w4[1].img = &st->of_luma_b[0];
    w4[2].binding = 2u; w4[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w4[2].img = &st->of_flow_tmp[0];
    w4[3].binding = 3u; w4[3].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w4[3].img = &st->of_flow_fine;
    if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_search,
                                     w4, 4u, &st->set_of_search_fine) != 0) {
        goto fail;
    }

    /* 3x3 outlier-rejecting bilateral/median filter set: of_flow_fine -> of_flow_filt (480x270 RGBA16F) */
    w2[0].img = &st->of_flow_fine;
    w2[1].img = &st->of_flow_filt;
    if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_of_filter,
                                     w2, 2u, &st->set_of_filter) != 0) {
        goto fail;
    }

    /* Dedicated bidirectional FSR 3.1 FG interpolation pipeline (fwd 480x270 + bwd 240x135)
     * writes directly to raw_scanout_img (saves 64 MiB 4K RGBA16F gen_out_img + 1 full 4K blit pass!). */
    if (spv_interp && n_interp > 0u &&
        opti_vk_create_compute_pipe(st->vk, spv_interp, n_interp, k_interp_binds, 5u,
                                    (uint32_t)sizeof(OptiFgMotionPushConst),
                                    &st->pipe_fsr3_interp) == 0) {
        memset(w5, 0, sizeof(w5));
        w5[0].binding = 0u; w5[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[0].img = &st->raw_imgs[0];
        w5[1].binding = 1u; w5[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[1].img = &st->raw_imgs[1];
        w5[2].binding = 2u; w5[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[2].img = &st->of_flow_filt;
        w5[3].binding = 3u; w5[3].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[3].img = &st->of_flow_bwd_tmp[0];
        w5[4].binding = 4u; w5[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w5[4].img = &st->raw_scanout_img;
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_fsr3_interp,
                                         w5, 5u, &st->set_swap_fsr3_interp) == 0) {
            st->fsr3_interp_ready = 1u;
        } else {
            opti_vk_destroy_compute_pipe(st->vk, &st->pipe_fsr3_interp);
        }
    }

    st->of_ready = 1u;
    return 1;

fail:
    fg_destroy_of_vk(st);
    return 0;
}

/* Lazily allocates the 64 MiB 4K RGBA16F intermediate gen_out_img + motion/blit sets ONLY when
 * MOTION FG, legacy pre-tonemap FG, or non-interp OF fallback actually needs it. */
static int fg_ensure_gen_out_vk(OptiFgState *st) {
    OptiVkDescWrite w5[5];
    OptiVkDescWrite w_blit[2];

    if (!st || !st->vk) {
        return 0;
    }
    if (st->gen_out_ready) {
        return 1;
    }
    if (opti_vk_create_image_2d(st->vk, st->width, st->height, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                1, 1, &st->gen_out_img) != 0) {
        return 0;
    }

    memset(w5, 0, sizeof(w5));
    w5[0].binding = 0u; w5[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[0].img = &st->raw_imgs[0];
    w5[1].binding = 1u; w5[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[1].img = &st->raw_imgs[1];
    w5[2].binding = 2u; w5[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[2].img = &st->raw_imgs[2];
    w5[3].binding = 3u; w5[3].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w5[3].img = &st->raw_imgs[3];
    w5[4].binding = 4u; w5[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w5[4].img = &st->gen_out_img;
    if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_motion,
                                     w5, 5u, &st->set_swap_motion) != 0) {
        opti_vk_destroy_image(st->vk, &st->gen_out_img);
        return 0;
    }

    if (st->of_ready) {
        w5[2].img = &st->of_flow_filt;
        w5[3].img = &st->of_flow_filt;
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_motion,
                                         w5, 5u, &st->set_swap_motion_of) != 0) {
            opti_vk_destroy_image(st->vk, &st->gen_out_img);
            return 0;
        }
    }

    if (st->blit_ready) {
        memset(w_blit, 0, sizeof(w_blit));
        w_blit[0].binding = 0u; w_blit[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_blit[0].img = &st->gen_out_img;
        w_blit[1].binding = 1u; w_blit[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w_blit[1].img = &st->raw_scanout_img;
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_blit,
                                         w_blit, 2u, &st->set_blit) != 0) {
            opti_vk_destroy_image(st->vk, &st->gen_out_img);
            return 0;
        }
    }

    st->gen_out_ready = 1u;
    return 1;
}

static int fg_init_vk(OptiFgState *st, const OptiBackendInitParams *p) {
    static const OptiVkBindingDesc k_motion_binds[5] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 2u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 3u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 4u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    static const OptiVkBindingDesc k_pair_binds[2] = {
        { 0u, (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE },
        { 1u, (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE }
    };
    static const uint32_t k_raw_fmts[4] = {
        (uint32_t)OPTI_VK_FMT_RGBA16F,
        (uint32_t)OPTI_VK_FMT_RGBA16F,
        (uint32_t)OPTI_VK_FMT_RG16F,
        (uint32_t)OPTI_VK_FMT_R32F
    };
    const uint32_t *spv_mot = NULL, *spv_blit = NULL, *spv_snap = NULL;
    size_t          n_mot = 0u, n_blit = 0u, n_snap = 0u;
    OptiVkDescWrite w_blit[2];
    uint32_t        i;

    if (!st || !p || !p->vk_ctx) {
        return -1;
    }
    st->vk = (OptiVkContext *)p->vk_ctx;
    if (!opti_vk_ctx_is_ready(st->vk)) {
        st->vk = NULL;
        return -1;
    }
    if (p->vram_budget_bytes > 0u) {
        opti_vk_ctx_set_budget(st->vk, p->vram_budget_bytes);
    }

    if (!find_fg_spv("opti_fg_motion", &spv_mot, &n_mot)) {
        return -2;
    }
    (void)find_fg_spv("opti_fg_present_blit", &spv_blit, &n_blit);
    (void)find_fg_spv("opti_fg_snapshot", &spv_snap, &n_snap);

    for (i = 0u; i < 4u; ++i) {
        if (opti_vk_create_image_2d(st->vk, 8u, 8u, k_raw_fmts[i], 0, 1, &st->raw_imgs[i]) != 0) {
            fg_destroy_vk(st);
            return -3;
        }
    }
    /* Single shared 8x8 RGBA8 placeholder -> guarantees peak raw views <= 4 (PS5VK cap = 8) */
    if (opti_vk_create_image_2d(st->vk, 8u, 8u, (uint32_t)OPTI_VK_FMT_RGBA8,
                                1, 0, &st->raw_scanout_img) != 0) {
        fg_destroy_vk(st);
        return -3;
    }

    if (opti_vk_alloc_cmd_bufs(st->vk, OPTI_FG_CMD_SLOTS, st->cmd_bufs) != 0 ||
        opti_vk_create_desc_pool(st->vk, 64u, &st->desc_pool) != 0) {
        fg_destroy_vk(st);
        return -5;
    }

    if (opti_vk_create_compute_pipe(st->vk, spv_mot, n_mot, k_motion_binds, 5u,
                                    (uint32_t)sizeof(OptiFgMotionPushConst), &st->pipe_motion) != 0) {
        fg_destroy_vk(st);
        return -6;
    }
    if (spv_blit && n_blit > 0u) {
        if (opti_vk_create_compute_pipe(st->vk, spv_blit, n_blit, k_pair_binds, 2u,
                                        (uint32_t)sizeof(OptiFgBlitPushConst), &st->pipe_blit) == 0) {
            st->blit_ready = 1u;
        }
    }
    if (spv_snap && n_snap > 0u) {
        (void)opti_vk_create_compute_pipe(st->vk, spv_snap, n_snap, k_pair_binds, 2u,
                                          (uint32_t)sizeof(OptiFgSnapPushConst), &st->pipe_snap);
    }

    if (st->blit_ready) {
        /* Direct 1:1 real-frame copy set: raw_imgs[1] (cur_swap) -> raw_scanout_img (our owned real_copy) */
        memset(w_blit, 0, sizeof(w_blit));
        w_blit[0].binding = 0u; w_blit[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_blit[0].img = &st->raw_imgs[1];
        w_blit[1].binding = 1u; w_blit[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w_blit[1].img = &st->raw_scanout_img;
        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_blit,
                                         w_blit, 2u, &st->set_real_copy) != 0) {
            fg_destroy_vk(st);
            return -9;
        }
    }

    /* Standalone 5-level bidirectional Optical Flow pyramid + direct-to-scanout FSR 3.1 interp */
    (void)fg_init_of_vk(st);

    /* Only allocate 64 MiB 4K gen_out_img eagerly for MOTION FG or if direct FSR 3.1 interp is absent */
    if (st->mode != (uint32_t)OPTI_FG_FSR3 || !st->fsr3_interp_ready) {
        if (!fg_ensure_gen_out_vk(st)) {
            fg_destroy_vk(st);
            return -4;
        }
    }

    if (p->sync_fence_va != 0u) {
        st->sync_marker_va = p->sync_fence_va + 0x48u;
    }

    st->real_vk_ready = 1u;
    return 0;
}

/* Lazily allocates prev_imgs[2] + legacy descriptor sets ONLY if legacy pre-tonemap API is invoked */
static int fg_ensure_legacy_prev_vk(OptiFgState *st) {
    uint32_t par;
    if (!st || !st->real_vk_ready || !st->vk || !st->pipe_snap.valid) {
        return 0;
    }
    if (st->legacy_prev_ready) {
        return 1;
    }
    if (!fg_ensure_gen_out_vk(st)) {
        return 0;
    }
    for (par = 0u; par < 2u; ++par) {
        if (opti_vk_create_image_2d(st->vk, st->width, st->height, (uint32_t)OPTI_VK_FMT_RGBA16F,
                                    1, 1, &st->prev_imgs[par]) != 0) {
            return 0;
        }
    }
    for (par = 0u; par < 2u; ++par) {
        const uint32_t  prev_par = par ^ 1u;
        OptiVkDescWrite w_mot[5];
        OptiVkDescWrite w_snap[2];

        memset(w_mot, 0, sizeof(w_mot));
        w_mot[0].binding = 0u; w_mot[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_mot[0].img = &st->prev_imgs[prev_par];
        w_mot[1].binding = 1u; w_mot[1].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_mot[1].img = &st->raw_imgs[1];
        w_mot[2].binding = 2u; w_mot[2].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_mot[2].img = &st->raw_imgs[2];
        w_mot[3].binding = 3u; w_mot[3].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_mot[3].img = &st->raw_imgs[3];
        w_mot[4].binding = 4u; w_mot[4].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w_mot[4].img = &st->gen_out_img;

        memset(w_snap, 0, sizeof(w_snap));
        w_snap[0].binding = 0u; w_snap[0].kind = (uint32_t)OPTI_VK_BIND_SAMPLED_IMAGE; w_snap[0].img = &st->raw_imgs[1];
        w_snap[1].binding = 1u; w_snap[1].kind = (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE; w_snap[1].img = &st->prev_imgs[par];

        if (opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_motion,
                                         w_mot, 5u, &st->set_motion[par]) != 0 ||
            opti_vk_alloc_and_update_set(st->vk, st->desc_pool, &st->pipe_snap,
                                         w_snap, 2u, &st->set_snap[par]) != 0) {
            return 0;
        }
    }
    st->legacy_prev_ready = 1u;
    return 1;
}

static uint32_t fg_record_of_pyramid_vk(OptiFgState         *st,
                                        void                *cb,
                                        const OptiGfx10Desc *prev_swap_desc,
                                        const OptiGfx10Desc *cur_swap_desc,
                                        uint32_t             dw,
                                        uint32_t             dh,
                                        uint8_t              swap_hdr) {
    OptiFgOfPushConst pc_of;
    uint32_t          dispatches = 0u;
    uint32_t          i;

    /* Step 1: Extract 960x540 R8UI luma for prev_swap (1 raw view at a time!) */
    memset(&pc_of, 0, sizeof(pc_of));
    pc_of.src_wh = fg_pack_wh16(dw, dh);
    pc_of.dst_wh = fg_pack_wh16(k_of_luma_w[0], k_of_luma_h[0]);
    pc_of.flags  = swap_hdr ? 1u : 0u;

    fg_set_raw_slot(st, 0u, prev_swap_desc->words);
    opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_luma, st->set_of_luma_a,
                         &pc_of, (uint32_t)sizeof(pc_of),
                         (k_of_luma_w[0] + 7u) / 8u, (k_of_luma_h[0] + 7u) / 8u, 1u);
    dispatches++;
    fg_clear_all_raw_views(st);

    /* Step 2: Extract 960x540 R8UI luma for cur_swap (1 raw view) */
    fg_set_raw_slot(st, 1u, cur_swap_desc->words);
    opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_luma, st->set_of_luma_b,
                         &pc_of, (uint32_t)sizeof(pc_of),
                         (k_of_luma_w[0] + 7u) / 8u, (k_of_luma_h[0] + 7u) / 8u, 1u);
    dispatches++;
    fg_clear_all_raw_views(st);

    /* Steps 3..5: Downsample L0(960x540)->L1(480x270)->L2(240x135)->L3(120x68) for A and B */
    for (i = 0u; i < OPTI_FG_OF_LEVELS - 1u; ++i) {
        const uint32_t nw = k_of_luma_w[i + 1u];
        const uint32_t nh = k_of_luma_h[i + 1u];
        opti_vk_cmd_compute_barrier(st->vk, cb);
        memset(&pc_of, 0, sizeof(pc_of));
        pc_of.src_wh = fg_pack_wh16(k_of_luma_w[i], k_of_luma_h[i]);
        pc_of.dst_wh = fg_pack_wh16(nw, nh);
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_down, st->set_of_down_a[i],
                             &pc_of, (uint32_t)sizeof(pc_of),
                             (nw + 7u) / 8u, (nh + 7u) / 8u, 1u);
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_down, st->set_of_down_b[i],
                             &pc_of, (uint32_t)sizeof(pc_of),
                             (nw + 7u) / 8u, (nh + 7u) / 8u, 1u);
        dispatches += 2u;
    }

    /* 5-level bidirectional coarse-to-fine search + filter (L4..L0):
     * fwd (B->A) & bwd (A->B) execute back-to-back inside the same single barrier per level! */
    for (i = 0u; i < OPTI_FG_OF_LEVELS; ++i) {
        const uint32_t lvl = (OPTI_FG_OF_LEVELS - 1u) - i;
        const uint32_t gx  = (k_of_flow_w[lvl] + 7u) / 8u;
        const uint32_t gy  = (k_of_flow_h[lvl] + 7u) / 8u;
        const int      has_coarse = (lvl + 1u < OPTI_FG_OF_LEVELS) ? 1 : 0;

        /* Search fwd + bwd at level `lvl` */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        memset(&pc_of, 0, sizeof(pc_of));
        pc_of.src_wh    = fg_pack_wh16(k_of_luma_w[lvl], k_of_luma_h[lvl]);
        pc_of.dst_wh    = fg_pack_wh16(k_of_flow_w[lvl], k_of_flow_h[lvl]);
        pc_of.flags     = has_coarse ? 2u : 0u;
        pc_of.level     = lvl;
        pc_of.scale_x   = 1.0f;
        pc_of.scale_y   = 1.0f;
        pc_of.coarse_wh = has_coarse ? fg_pack_wh16(k_of_flow_w[lvl + 1u], k_of_flow_h[lvl + 1u]) : 0u;
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_search, st->set_of_search[lvl],
                             &pc_of, (uint32_t)sizeof(pc_of), gx, gy, 1u);

        if (lvl == 0u) {
            /* Backward L0 (240x135) is the finest backward level: enable is_finest + 0.25 grid scale */
            pc_of.flags   = 2u | 4u;
            pc_of.scale_x = (float)k_of_flow_w[0] / (float)k_of_luma_w[0]; /* 240 / 960 = 0.25 */
            pc_of.scale_y = (float)k_of_flow_h[0] / (float)k_of_luma_h[0]; /* 135 / 540 = 0.25 */
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_search, st->set_of_search_bwd[lvl],
                             &pc_of, (uint32_t)sizeof(pc_of), gx, gy, 1u);
        dispatches += 2u;

        /* Filter fwd + bwd at level `lvl` */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        memset(&pc_of, 0, sizeof(pc_of));
        pc_of.src_wh = fg_pack_wh16(k_of_flow_w[lvl], k_of_flow_h[lvl]);
        pc_of.dst_wh = fg_pack_wh16(k_of_flow_w[lvl], k_of_flow_h[lvl]);
        pc_of.flags  = 1u; /* is_coarse */
        pc_of.level  = lvl;
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_filter, st->set_of_filter_lvl[lvl],
                             &pc_of, (uint32_t)sizeof(pc_of), gx, gy, 1u);

        if (lvl == 0u) {
            pc_of.flags = 2u; /* is_bwd_fine (240x135 final backward flow) */
        }
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_filter, st->set_of_filter_bwd[lvl],
                             &pc_of, (uint32_t)sizeof(pc_of), gx, gy, 1u);
        dispatches += 2u;
    }

    /* Finest forward search L0_fine (960x540 luma -> 480x270 RGBA16F flow from filtered of_flow_tmp[0]) */
    opti_vk_cmd_compute_barrier(st->vk, cb);
    memset(&pc_of, 0, sizeof(pc_of));
    pc_of.src_wh    = fg_pack_wh16(k_of_luma_w[0], k_of_luma_h[0]);
    pc_of.dst_wh    = fg_pack_wh16(OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H);
    pc_of.flags     = 2u | 4u | 8u; /* has_coarse | is_finest | stride2_fine */
    pc_of.level     = 0u;
    pc_of.scale_x   = (float)OPTI_FG_OF_FLOW_W / (float)k_of_luma_w[0]; /* 480 / 960 = 0.5 */
    pc_of.scale_y   = (float)OPTI_FG_OF_FLOW_H / (float)k_of_luma_h[0]; /* 270 / 540 = 0.5 */
    pc_of.coarse_wh = fg_pack_wh16(k_of_flow_w[0], k_of_flow_h[0]);
    opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_search, st->set_of_search_fine,
                         &pc_of, (uint32_t)sizeof(pc_of),
                         (OPTI_FG_OF_FLOW_W + 7u) / 8u, (OPTI_FG_OF_FLOW_H + 7u) / 8u, 1u);
    dispatches++;

    /* 3x3 outlier-rejecting bilateral/median filter + edge/cut pack (of_flow_fine -> of_flow_filt) */
    opti_vk_cmd_compute_barrier(st->vk, cb);
    memset(&pc_of, 0, sizeof(pc_of));
    pc_of.src_wh = fg_pack_wh16(OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H);
    pc_of.dst_wh = fg_pack_wh16(OPTI_FG_OF_FLOW_W, OPTI_FG_OF_FLOW_H);
    opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_of_filter, st->set_of_filter,
                         &pc_of, (uint32_t)sizeof(pc_of),
                         (OPTI_FG_OF_FLOW_W + 7u) / 8u, (OPTI_FG_OF_FLOW_H + 7u) / 8u, 1u);
    dispatches++;

    opti_vk_cmd_compute_barrier(st->vk, cb);
    return dispatches;
}

static int fg_lsfg_desc_to_image(const OptiGfx10Desc *d,
                                 uint32_t             w,
                                 uint32_t             h,
                                 uint8_t              swap_hdr,
                                 struct ng_image     *out,
                                 uint8_t              keep_dcc) {
    uint64_t addr;
    if (!d || !out || !d->valid || w == 0u || h == 0u) {
        return -1;
    }
    if (opti_tsharp_width(d->words) != w || opti_tsharp_height(d->words) != h) {
        return -1;
    }
    if (opti_tsharp_swizzle_mode(d->words) != 27u) { /* 64KB_R_X tiled swapchain image */
        return -1;
    }
    if (opti_tsharp_format(d->words) != (swap_hdr ? 50u : 56u)) {
        return -1;
    }
    addr = opti_tsharp_base_addr(d->words);
    if (addr == 0u || (addr & 0xffu) != 0u) {
        return -1;
    }
    if (ng_image_tiled(out, swap_hdr ? NG_FMT_RGB10A2 : NG_FMT_RGBA8, w, h) != 0) {
        return -1;
    }
    out->address = addr;
    /* Keep DCC so compressed game frames are decoded on read. Owned scanout
     * descriptors carry zero here, so LSFG output stays uncompressed. */
    out->dcc6 = keep_dcc ? d->words[6] : 0u;
    out->dcc7 = keep_dcc ? d->words[7] : 0u;
    return 0;
}

static uint32_t fg_lsfg_prepare_swapchain_block(OptiFgState           *st,
                                                const OptiFrameInputs *inputs,
                                                const OptiConfig      *cfg,
                                                const OptiGfx10Desc   *prev_swap_desc,
                                                const OptiGfx10Desc   *cur_swap_desc,
                                                const OptiGfx10Desc   *out_scanout_desc0,
                                                const OptiGfx10Desc   *out_scanout_desc1,
                                                uint32_t               swap_w,
                                                uint32_t               swap_h,
                                                uint8_t                swap_hdr,
                                                uint32_t              *dst_words,
                                                uint32_t               max_words,
                                                uint32_t              *adds_out) {
    struct ng_image newer, older, added[2];
    uint32_t count, adds = 0u, words, mult;
    uint64_t token;
    (void)inputs; /* LSFG progress is driven exclusively by real-game flip tokens. */
    if (adds_out) {
        *adds_out = 0u;
    }
    if (!st || !st->lsfg || !dst_words || max_words < 64u) {
        return 0u;
    }
    token = st->lsfg_token;
    if (token == 0u) {
        return 0u;
    }
    if (!opti_lsfg4_ready(st->lsfg)) {
        return 0u;
    }
    if (swap_w != opti_lsfg4_frame_width(st->lsfg) ||
        swap_h != opti_lsfg4_frame_height(st->lsfg)) {
        return 0u;
    }
    if (fg_lsfg_desc_to_image(prev_swap_desc, swap_w, swap_h, swap_hdr, &older, st->keep_src_dcc) != 0 ||
        fg_lsfg_desc_to_image(cur_swap_desc, swap_w, swap_h, swap_hdr, &newer, st->keep_src_dcc) != 0 ||
        fg_lsfg_desc_to_image(out_scanout_desc0, swap_w, swap_h, swap_hdr, &added[0], st->keep_src_dcc) != 0) {
        return 0u;
    }
    mult = (cfg && cfg->fg_multiplier >= (uint32_t)OPTI_FG_MULT_X3) ? 3u : 2u;
    count = (mult >= 3u) ? 2u : 1u;
    if (count == 2u) {
        if (fg_lsfg_desc_to_image(out_scanout_desc1, swap_w, swap_h, swap_hdr, &added[1], st->keep_src_dcc) != 0) {
            return 0u;
        }
    } else {
        added[1] = added[0];
    }
    words = opti_lsfg4_emit_variant(st->lsfg, token, &newer, &older, added, count,
                                    dst_words, max_words, &adds);
    if (words == 0u) {
        opti_lsfg4_abort_step(st->lsfg);
        return 0u;
    }
    if (adds_out) {
        *adds_out = adds;
    }
    __atomic_fetch_add(&st->real_dispatches, 1u, __ATOMIC_RELAXED);
    return words;
}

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
                                                 uint32_t              *adds_out) {
    OptiFgState    *st = (OptiFgState *)fg_state;
    if (adds_out) {
        *adds_out = 0u;
    }
    if (st && st->mode == (uint32_t)OPTI_FG_LSFG) {
        return fg_lsfg_prepare_swapchain_block(st, inputs, cfg,
                                               prev_swap_desc, cur_swap_desc,
                                               out_scanout_desc0, out_scanout_desc1,
                                               swap_w, swap_h, swap_hdr,
                                               dst_words, max_words, adds_out);
    }
    const uint32_t  slot = slot_idx % OPTI_FG_CMD_SLOTS;
    const uint32_t  sub_count =
        (cfg && st &&
         cfg->fg_multiplier == (uint32_t)OPTI_FG_MULT_X3 &&
         st->mode == (uint32_t)OPTI_FG_FSR3 &&
         out_scanout_desc1 != NULL && out_scanout_desc1->valid)
            ? 2u
            : 1u;
    const int       have_3d_mv = (inputs != NULL && inputs->motion_vectors.valid) ? 1 : 0;
    /* Use standalone swapchain Optical Flow whenever 3D MVs are absent (zero-INI unknown games!)
     * OR in FSR 3.1 FG mode (immune to Base PS5 reused transient MV buffers & frozen ping-pong T#). */
    const int       want_of    = (!have_3d_mv || (st && st->mode == (uint32_t)OPTI_FG_FSR3)) ? 1 : 0;

    if (!st || !cfg || !prev_swap_desc || !prev_swap_desc->valid ||
        !cur_swap_desc || !cur_swap_desc->valid ||
        !out_scanout_desc0 || !out_scanout_desc0->valid ||
        !dst_words || max_words < 64u || st->paused) {
        return 0u;
    }

    if (st->real_vk_ready && opti_vk_ctx_is_ready(st->vk) && st->blit_ready) {
        void          *cb         = st->cmd_bufs[slot];
        const uint32_t ow         = st->width;
        const uint32_t oh         = st->height;
        const uint32_t dw         = (swap_w > 0u) ? swap_w : ow;
        const uint32_t dh         = (swap_h > 0u) ? swap_h : oh;
        const int      use_of      = (want_of && st->of_ready) ? 1 : 0;
        const int      direct_fsr3 = (use_of && st->fsr3_interp_ready) ? 1 : 0;
        uint32_t      *mk;
        uint32_t       dispatches  = 0u;
        uint32_t       sub;
        uint32_t       n;

        if (!cb) {
            return 0u;
        }
        if (!direct_fsr3 && !fg_ensure_gen_out_vk(st)) {
            return 0u;
        }
        fg_clear_all_raw_views(st);

        if (opti_vk_cmd_begin(st->vk, cb) != 0) {
            fg_clear_all_raw_views(st);
            return 0u;
        }

        /* Compute 5-level standalone Optical Flow ONCE per real frame (reused across x2 & x3!) */
        if (use_of) {
            dispatches += fg_record_of_pyramid_vk(st, cb, prev_swap_desc, cur_swap_desc,
                                                  dw, dh, swap_hdr);
        }

        for (sub = 0u; sub < sub_count; ++sub) {
            OptiFgMotionPushConst pc_mot;
            OptiFgBlitPushConst   pc_blit;
            const OptiGfx10Desc  *dst_sc = (sub == 0u) ? out_scanout_desc0 : out_scanout_desc1;

            if (sub > 0u) {
                opti_vk_cmd_compute_barrier(st->vk, cb);
            }

            if (direct_fsr3) {
                /* Direct single-pass FSR 3.1 FG (peak 3 raw views): prev_swap + cur_swap -> raw_scanout_img!
                 * Eliminates 64 MiB 4K gen_out_img + entire 4K blit pass on tight-VRAM titles. */
                fg_set_raw_slot(st, 0u, prev_swap_desc->words);
                fg_set_raw_slot(st, 1u, cur_swap_desc->words);
                fg_set_raw_slot(st, 4u, dst_sc->words);
                opti_gpu_fg_build_motion_pc(&pc_mot, inputs, cfg, dw, dh, dw, dh,
                                            swap_hdr, sub, sub_count, 0);
                opti_gpu_fg_apply_fsr3_interp_pc(&pc_mot);
                fg_apply_gta_flags(&pc_mot, st, cfg);
                opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_fsr3_interp,
                                     st->set_swap_fsr3_interp,
                                     &pc_mot, (uint32_t)sizeof(pc_mot),
                                     (dw + 7u) / 8u, (dh + 7u) / 8u, 1u);
                dispatches++;
                fg_clear_all_raw_views(st);
                continue;
            }

            /* Pass 1 (peak <= 4 raw views): prev_swap + cur_swap + (OF flow OR 3D MV/depth) -> gen_out_img */
            fg_set_raw_slot(st, 0u, prev_swap_desc->words);
            fg_set_raw_slot(st, 1u, cur_swap_desc->words);
            if (!use_of) {
                if (inputs && inputs->motion_vectors.valid) {
                    fg_set_raw_slot(st, 2u, inputs->motion_vectors.words);
                }
                if (inputs && inputs->depth.valid) {
                    fg_set_raw_slot(st, 3u, inputs->depth.words);
                }
            }

            opti_gpu_fg_build_motion_pc(&pc_mot, inputs, cfg, ow, oh, dw, dh,
                                        swap_hdr, sub, sub_count, 0);
            if (use_of) {
                opti_gpu_fg_apply_of_motion_pc(&pc_mot);
            }
            fg_apply_gta_flags(&pc_mot, st, cfg);
            opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_motion,
                                 use_of ? st->set_swap_motion_of : st->set_swap_motion,
                                 &pc_mot, (uint32_t)sizeof(pc_mot),
                                 (ow + 7u) / 8u, (oh + 7u) / 8u, 1u);
            dispatches++;

            /* Immediately release all input raw views BEFORE binding scanout target! */
            fg_clear_all_raw_views(st);

            /* Pass 2 (1 raw view): exact 1:1 post-tonemap blit (flags = 0, ZERO ACES/gamma/R-B swap!) */
            opti_vk_cmd_compute_barrier(st->vk, cb);
            fg_set_raw_slot(st, 4u, dst_sc->words);
            memset(&pc_blit, 0, sizeof(pc_blit));
            pc_blit.src_w = ow;
            pc_blit.src_h = oh;
            pc_blit.dst_w = dw;
            pc_blit.dst_h = dh;
            pc_blit.flags = 0u; /* Exact 1:1 SDR/HDR10 swapchain color parity */
            opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_blit, st->set_blit,
                                 &pc_blit, (uint32_t)sizeof(pc_blit),
                                 (dw + 7u) / 8u, (dh + 7u) / 8u, 1u);
            dispatches++;

            /* Release scanout raw view immediately after recording dispatch */
            fg_clear_all_raw_views(st);
        }

        /* Pass 3 (2 raw views, optional): exact 1:1 GPU copy cur_swap -> owned out_real_desc so
         * Present Worker NEVER flips live game_buf(0/1) directly (kills camera-motion flicker!). */
        if (out_real_desc && out_real_desc->valid && st->set_real_copy != 0u) {
            OptiFgBlitPushConst pc_copy;
            opti_vk_cmd_compute_barrier(st->vk, cb);
            fg_set_raw_slot(st, 1u, cur_swap_desc->words);
            fg_set_raw_slot(st, 4u, out_real_desc->words);
            memset(&pc_copy, 0, sizeof(pc_copy));
            pc_copy.src_w = dw;
            pc_copy.src_h = dh;
            pc_copy.dst_w = dw;
            pc_copy.dst_h = dh;
            pc_copy.flags = 0u;
            opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_blit, st->set_real_copy,
                                 &pc_copy, (uint32_t)sizeof(pc_copy),
                                 (dw + 7u) / 8u, (dh + 7u) / 8u, 1u);
            dispatches++;
            fg_clear_all_raw_views(st);
        }

        if (opti_vk_cmd_end(st->vk, cb) != 0) {
            fg_clear_all_raw_views(st);
            return 0u;
        }
        fg_clear_all_raw_views(st);

        mk = (marker_va != 0u)
                 ? (uint32_t *)(uintptr_t)marker_va
                 : (st->sync_marker_va != 0u ? (uint32_t *)(uintptr_t)st->sync_marker_va : NULL);
        if (!mk) {
            return 0u;
        }
        n = opti_ps5vk_build_inline(cb, dst_words, max_words, NULL, 0u, mk,
                                    marker_val ? marker_val : 1u);
        if (n > 0u) {
            __atomic_store_n(&st->of_fg_active, (uint8_t)(use_of ? 1u : 0u), __ATOMIC_RELEASE);
            __atomic_fetch_add(&st->real_dispatches, (uint64_t)dispatches, __ATOMIC_RELAXED);
        }
        return n;
    }

#ifdef __PROSPERO__
    /* PS5 hardware safety: NEVER emit synthetic shaderless packets without real libps5vk */
    (void)out_real_desc; (void)swap_w; (void)swap_h; (void)swap_hdr;
    (void)marker_va; (void)marker_val; (void)sub_count; (void)want_of;
    return 0u;
#else
    /* Host unit-test deterministic inline swapchain FG PM4 block + identical raw-view lifecycle */
    {
        uint32_t sub;
        (void)swap_w; (void)swap_h; (void)swap_hdr; (void)marker_va;
        fg_clear_all_raw_views(st);
        if (want_of) {
            fg_set_raw_slot(st, 0u, prev_swap_desc->words);
            fg_clear_all_raw_views(st);
            fg_set_raw_slot(st, 1u, cur_swap_desc->words);
            fg_clear_all_raw_views(st);
        }
        for (sub = 0u; sub < sub_count; ++sub) {
            const OptiGfx10Desc *dst_sc = (sub == 0u) ? out_scanout_desc0 : out_scanout_desc1;
            fg_set_raw_slot(st, 0u, prev_swap_desc->words);
            fg_set_raw_slot(st, 1u, cur_swap_desc->words);
            if (!want_of) {
                if (inputs && inputs->motion_vectors.valid) {
                    fg_set_raw_slot(st, 2u, inputs->motion_vectors.words);
                }
                if (inputs && inputs->depth.valid) {
                    fg_set_raw_slot(st, 3u, inputs->depth.words);
                }
            }
            fg_clear_all_raw_views(st);
            fg_set_raw_slot(st, 4u, dst_sc->words);
            fg_clear_all_raw_views(st);
        }
        if (out_real_desc && out_real_desc->valid) {
            fg_set_raw_slot(st, 1u, cur_swap_desc->words);
            fg_set_raw_slot(st, 4u, out_real_desc->words);
            fg_clear_all_raw_views(st);
        }
        __atomic_store_n(&st->of_fg_active, (uint8_t)(want_of ? 1u : 0u), __ATOMIC_RELEASE);
        return opti_ps5vk_build_inline(NULL, dst_words, max_words, NULL, 0u,
                                       &st->marker_scratch, marker_val ? marker_val : 1u);
    }
#endif
}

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
                                                uint32_t               max_words) {
    return opti_gpu_fg_prepare_swapchain_block_ex2(fg_state, inputs, cfg, slot_idx,
                                                   prev_swap_desc, cur_swap_desc,
                                                   out_scanout_desc0, out_scanout_desc1, out_real_desc,
                                                   swap_w, swap_h, swap_hdr,
                                                   marker_va, marker_val,
                                                   dst_words, max_words, NULL);
}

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
                                             uint32_t               max_words) {
    return opti_gpu_fg_prepare_swapchain_block_ex(fg_state, inputs, cfg, slot_idx,
                                                  prev_swap_desc, cur_swap_desc,
                                                  out_scanout_desc0, out_scanout_desc1, NULL,
                                                  swap_w, swap_h, swap_hdr,
                                                  marker_va, marker_val,
                                                  dst_words, max_words);
}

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
                                          uint32_t               max_words) {
    OptiFgState *st = (OptiFgState *)fg_state;
    uint32_t     slot;
    uint32_t     par;

    if (!st || !inputs || !cfg || !scanout_desc || !scanout_desc->valid ||
        !dst_words || max_words < 64u || st->paused) {
        return 0u;
    }

    slot = ring_slot % OPTI_GPU_RING_SLOTS;
    par  = slot & 1u;

    if (st->real_vk_ready && opti_vk_ctx_is_ready(st->vk) && st->blit_ready &&
        fg_ensure_legacy_prev_vk(st)) {
        void                 *cb = st->cmd_bufs[slot];
        const OptiGfx10Desc  *cur_src = inputs->output.valid ? &inputs->output : &inputs->color;
        OptiFgMotionPushConst pc_mot;
        OptiFgBlitPushConst   pc_blit;
        OptiFgSnapPushConst   pc_snap;
        uint32_t             *mk;
        uint32_t              ow = st->width;
        uint32_t              oh = st->height;
        uint32_t              dw = scanout_w > 0u ? scanout_w : ow;
        uint32_t              dh = scanout_h > 0u ? scanout_h : oh;
        uint32_t              dispatches = 0u;
        uint32_t              n;

        if (!cb || !cur_src || !cur_src->valid) {
            return 0u;
        }

        fg_clear_all_raw_views(st);
        if (opti_vk_cmd_begin(st->vk, cb) != 0) {
            fg_clear_all_raw_views(st);
            return 0u;
        }

        /* Pass 1 (peak <= 3 raw views): prev_imgs + cur_src + MV + depth -> gen_out_img */
        fg_set_raw_slot(st, 1u, cur_src->words);
        if (inputs->motion_vectors.valid) {
            fg_set_raw_slot(st, 2u, inputs->motion_vectors.words);
        }
        if (inputs->depth.valid) {
            fg_set_raw_slot(st, 3u, inputs->depth.words);
        }
        {
            const uint32_t legacy_sc =
                (cfg->fg_multiplier == (uint32_t)OPTI_FG_MULT_X3 &&
                 st->mode == (uint32_t)OPTI_FG_FSR3)
                    ? 2u
                    : 1u;
            opti_gpu_fg_build_motion_pc(&pc_mot, inputs, cfg, ow, oh, ow, oh,
                                        scanout_hdr, 0u, legacy_sc, 1);
        }
        fg_apply_gta_flags(&pc_mot, st, cfg);
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_motion, st->set_motion[par],
                             &pc_mot, (uint32_t)sizeof(pc_mot),
                             (ow + 7u) / 8u, (oh + 7u) / 8u, 1u);
        dispatches++;
        fg_clear_all_raw_views(st);

        /* Pass 2 (1 raw view): blit -> raw_scanout_img */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        fg_set_raw_slot(st, 4u, scanout_desc->words);
        memset(&pc_blit, 0, sizeof(pc_blit));
        pc_blit.src_w = ow;
        pc_blit.src_h = oh;
        pc_blit.dst_w = dw;
        pc_blit.dst_h = dh;
        pc_blit.flags = scanout_hdr ? 1u : 4u;
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_blit, st->set_blit,
                             &pc_blit, (uint32_t)sizeof(pc_blit),
                             (dw + 7u) / 8u, (dh + 7u) / 8u, 1u);
        dispatches++;
        fg_clear_all_raw_views(st);

        /* Pass 3 (1 raw view): snapshot cur_src -> prev_imgs[par] */
        opti_vk_cmd_compute_barrier(st->vk, cb);
        fg_set_raw_slot(st, 1u, cur_src->words);
        memset(&pc_snap, 0, sizeof(pc_snap));
        pc_snap.width  = ow;
        pc_snap.height = oh;
        opti_vk_cmd_dispatch(st->vk, cb, &st->pipe_snap, st->set_snap[par],
                             &pc_snap, (uint32_t)sizeof(pc_snap),
                             (ow + 7u) / 8u, (oh + 7u) / 8u, 1u);
        dispatches++;
        fg_clear_all_raw_views(st);

        if (opti_vk_cmd_end(st->vk, cb) != 0) {
            fg_clear_all_raw_views(st);
            return 0u;
        }
        fg_clear_all_raw_views(st);

        mk = (marker_va != 0u)
                 ? (uint32_t *)(uintptr_t)marker_va
                 : (st->sync_marker_va != 0u ? (uint32_t *)(uintptr_t)st->sync_marker_va : NULL);
        if (!mk) {
            return 0u;
        }
        n = opti_ps5vk_build_inline(cb, dst_words, max_words, NULL, 0u, mk,
                                    marker_val ? marker_val : 1u);
        if (n > 0u) {
            __atomic_fetch_add(&st->real_dispatches, (uint64_t)dispatches, __ATOMIC_RELAXED);
        }
        return n;
    }

#ifdef __PROSPERO__
    /* PS5 hardware safety: NEVER emit synthetic shaderless packets without real libps5vk */
    (void)scanout_w; (void)scanout_h; (void)scanout_hdr; (void)marker_va; (void)marker_val;
    return 0u;
#else
    /* Host unit-test deterministic inline FG PM4 block + raw-view accounting */
    (void)scanout_w; (void)scanout_h; (void)scanout_hdr; (void)marker_va;
    fg_clear_all_raw_views(st);
    fg_set_raw_slot(st, 1u, inputs->output.valid ? inputs->output.words : inputs->color.words);
    if (inputs->motion_vectors.valid) {
        fg_set_raw_slot(st, 2u, inputs->motion_vectors.words);
    }
    if (inputs->depth.valid) {
        fg_set_raw_slot(st, 3u, inputs->depth.words);
    }
    fg_clear_all_raw_views(st);
    fg_set_raw_slot(st, 4u, scanout_desc->words);
    fg_clear_all_raw_views(st);
    return opti_ps5vk_build_inline(NULL, dst_words, max_words, NULL, 0u,
                                   &st->marker_scratch, marker_val ? marker_val : 1u);
#endif
}

int opti_gpu_fg_shaders_ready(void) {
    const uint32_t *w0 = NULL, *w1 = NULL, *w2 = NULL, *w3 = NULL;
    const uint32_t *w4 = NULL, *w5 = NULL, *w6 = NULL, *w7 = NULL;
    size_t          n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
    size_t          n4 = 0u, n5 = 0u, n6 = 0u, n7 = 0u;
    return (find_fg_spv("opti_fg_of_luma", &w0, &n0) &&
            find_fg_spv("opti_fg_of_down", &w4, &n4) &&
            find_fg_spv("opti_fg_of_search", &w5, &n5) &&
            find_fg_spv("opti_fg_of_filter", &w6, &n6) &&
            find_fg_spv("opti_fg_fsr3_interp", &w7, &n7) &&
            find_fg_spv("opti_fg_motion", &w1, &n1) &&
            find_fg_spv("opti_fg_present_blit", &w2, &n2) &&
            find_fg_spv("opti_fg_snapshot", &w3, &n3))
               ? 1
               : 0;
}

int opti_gpu_fg_is_real_vk(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return (st && st->real_vk_ready) ? 1 : 0;
}

int opti_gpu_fg_is_of_active(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return (st && __atomic_load_n(&st->of_fg_active, __ATOMIC_ACQUIRE) != 0u) ? 1 : 0;
}

uint64_t opti_gpu_fg_real_dispatches(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return st ? __atomic_load_n(&st->real_dispatches, __ATOMIC_RELAXED) : 0u;
}

uint32_t opti_gpu_fg_active_raw_views(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return st ? st->active_raw_views : 0u;
}

uint32_t opti_gpu_fg_peak_raw_views(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return st ? st->peak_raw_views : 0u;
}

static uint64_t fg_off_vram(const OptiBackendInitParams *p) { (void)p; return 0u; }
static int fg_off_init(void **s, const OptiBackendInitParams *p) { (void)p; *s = NULL; return 0; }
static void fg_off_shutdown(void *s) { (void)s; }
static int fg_off_gen(void *s, const OptiFrameInputs *in, const OptiConfig *c, uint32_t sub, uint32_t mult) {
    (void)s; (void)in; (void)c; (void)sub; (void)mult;
    return 0;
}
static void fg_noop(void *s) { (void)s; }

const OptiFgBackend g_opti_fg_off = {
    (uint32_t)OPTI_FG_OFF,
    "off",
    "OFF",
    1u,
    (uint32_t)OPTI_CAP_BASE_PS5_SAFE,
    fg_off_vram,
    fg_off_init,
    fg_off_shutdown,
    fg_off_gen,
    fg_noop,
    fg_noop
};

static int fg_common_init(void **state_out, const OptiBackendInitParams *p, uint32_t mode, uint64_t vram) {
    OptiFgState *st;
    if (!state_out || !p) {
        return -1;
    }
    if (p->vram_budget_bytes > 0u && vram > p->vram_budget_bytes) {
        return -2;
    }
    st = (OptiFgState *)calloc(1u, sizeof(*st));
    if (!st) {
        return -1;
    }
    st->mode       = mode;
    st->gta_vi_fg = p->gta_vi_fg;
    st->keep_src_dcc = p->keep_src_dcc;
    st->width      = p->output_width  > 0u ? p->output_width  : 2560u;
    st->height     = p->output_height > 0u ? p->output_height : 1440u;
    st->vram_bytes = vram;

    if (mode == (uint32_t)OPTI_FG_LSFG) {
        st->lsfg = opti_lsfg4_create((const OptiGpuDmemOps *)p->dmem_ops);
        if (!st->lsfg) {
            free(st);
            return -3;
        }
        if (opti_lsfg4_load_path(st->lsfg, opti_lsfg4_default_path()) != 0) {
            char status[160];
            opti_lsfg4_format_status(st->lsfg, status, sizeof(status));
            st->lsfg_logged = 1u;
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "lsfg4", "%s; original frames preserved", status);
        } else {
            const uint64_t actual = opti_lsfg4_alloc_bytes(st->lsfg);
            if (actual > 0u) {
                st->vram_bytes = actual;
            }
        }
        *state_out = st;
        return 0;
    }

    if (p->vk_ctx && opti_vk_ctx_is_ready((const OptiVkContext *)p->vk_ctx)) {
        if (fg_init_vk(st, p) != 0) {
            free(st);
            return -3;
        }
    }
#ifdef OPTI_HAVE_PS5VK
    else {
        /* Live PS5 module: strictly fail closed when Vulkan is unavailable */
        free(st);
        return -4;
    }
#endif

    *state_out = st;
    return 0;
}

static void fg_common_shutdown(void *state) {
    OptiFgState *st = (OptiFgState *)state;
    if (!st) {
        return;
    }
    if (st->lsfg) {
        opti_lsfg4_destroy(st->lsfg);
        st->lsfg = NULL;
    }
    fg_destroy_vk(st);
    free(st);
}

static void fg_common_pause(void *state) {
    OptiFgState *st = (OptiFgState *)state;
    if (st) {
        st->paused         = 1u;
        st->has_prev_frame = 0u; /* Reset temporal history across rest mode */
        if (st->lsfg) {
            opti_lsfg4_abort_step(st->lsfg);
            st->lsfg_token = 0u;
        }
    }
}

static void fg_common_resume(void *state) {
    OptiFgState *st = (OptiFgState *)state;
    if (st) {
        st->paused = 0u;
    }
}

/* HOT RENDER THREAD: strictly lock-free, zero-alloc, zero-syscall! */
static int fg_common_generate(void                  *state,
                              const OptiFrameInputs *inputs,
                              const OptiConfig      *cfg,
                              uint32_t               sub_index,
                              uint32_t               multiplier) {
    OptiFgState *st = (OptiFgState *)state;
    float        t;

    if (!st || !inputs || !cfg || st->paused) {
        return -1;
    }
    if (sub_index == 0u || sub_index >= multiplier) {
        return -1;
    }

    /* Hold real frame cleanly on camera cut / first frame (zero ghosting) */
    if (inputs->reset || !st->has_prev_frame) {
        st->prev_color     = inputs->color;
        st->has_prev_frame = inputs->color.valid ? 1u : 0u;
        st->frames_held_cut++;
        return 1; /* 1 = held real frame (cut/init) */
    }

    t = opti_fg_subframe_t(sub_index, multiplier);
    (void)t;

    /* Note: real_dispatches is incremented only when FG PM4 blocks are actually submitted */
    st->frames_generated++;
    if (sub_index + 1u == multiplier) {
        st->prev_color = inputs->color;
    }
    return 0;
}

#ifdef OPTI_HAVE_PS5VK
#define OPTI_FG_REAL_CAP OPTI_CAP_REAL_COMPUTE
#else
#define OPTI_FG_REAL_CAP OPTI_CAP_NONE
#endif

/* AMD FSR 3.1 FG: 5-level + L0_fine Optical Flow (~4.6 MiB) + direct-to-scanout bidirectional FI */
static uint64_t fg_fsr3_vram(const OptiBackendInitParams *p) {
    const uint32_t ow = (p && p->output_width  > 0u) ? p->output_width  : 2560u;
    const uint32_t oh = (p && p->output_height > 0u) ? p->output_height : 1440u;
    return fg_surface_bytes(ow, oh) * 2u + (UINT64_C(12) << 20);
}
static int fg_fsr3_init(void **s, const OptiBackendInitParams *p) {
    return fg_common_init(s, p, (uint32_t)OPTI_FG_FSR3, fg_fsr3_vram(p));
}

const OptiFgBackend g_opti_fg_fsr3 = {
    (uint32_t)OPTI_FG_FSR3,
    "fsr3_fg",
    "AMD FSR 3.1 FG",
    (uint32_t)OPTI_FG_MULT_X3,
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_INLINE_PM4 | OPTI_CAP_BASE_PS5_SAFE |
               OPTI_FG_REAL_CAP),
    fg_fsr3_vram,
    fg_fsr3_init,
    fg_common_shutdown,
    fg_common_generate,
    fg_common_pause,
    fg_common_resume
};

/* MOTION (ps5-mvfg GPL-3.0): lightweight MV + depth warp, x2 only, smallest VRAM footprint */
static uint64_t fg_motion_vram(const OptiBackendInitParams *p) {
    const uint32_t ow = (p && p->output_width  > 0u) ? p->output_width  : 2560u;
    const uint32_t oh = (p && p->output_height > 0u) ? p->output_height : 1440u;
    return fg_surface_bytes(ow, oh) * 2u + (UINT64_C(28) << 20);
}
static int fg_motion_init(void **s, const OptiBackendInitParams *p) {
    return fg_common_init(s, p, (uint32_t)OPTI_FG_MOTION, fg_motion_vram(p));
}

const OptiFgBackend g_opti_fg_motion = {
    (uint32_t)OPTI_FG_MOTION,
    "motion",
    "MOTION (MVFG)",
    (uint32_t)OPTI_FG_MULT_X2,
    (uint32_t)(OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH |
               OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_INLINE_PM4 | OPTI_CAP_BASE_PS5_SAFE |
               OPTI_FG_REAL_CAP),
    fg_motion_vram,
    fg_motion_init,
    fg_common_shutdown,
    fg_common_generate,
    fg_common_pause,
    fg_common_resume
};

/* LSFG 4 (optional verified graph pack): independent of scaler/MV/depth, x2/x3. */
static uint64_t fg_lsfg_vram(const OptiBackendInitParams *p) {
    OptiLsfg4BudgetInfo info;
    (void)p;
    /* CPU-only probe/cache of the verified pack layout: aligned fixed+work
     * bytes, with no GPU allocation and no repeated file I/O per frame. Only
     * unprobeable/unavailable packs use the conservative legacy fallback. */
    if (opti_lsfg4_budget_probe_path(opti_lsfg4_default_path(), &info) == 0 &&
        info.total_bytes > 0u) {
        return info.total_bytes;
    }
    return OPTI_LSFG4_FALLBACK_BUDGET_BYTES;
}
static int fg_lsfg_init(void **s, const OptiBackendInitParams *p) {
    return fg_common_init(s, p, (uint32_t)OPTI_FG_LSFG, fg_lsfg_vram(p));
}

int opti_gpu_fg_lsfg_begin_frame(void *fg_state, uint64_t token, int restart,
                                 uint8_t swap_hdr, uint32_t multiplier) {
    OptiFgState *st = (OptiFgState *)fg_state;
    if (!st || !st->lsfg || st->mode != (uint32_t)OPTI_FG_LSFG || token == 0u) {
        return 0;
    }
    if (opti_lsfg4_begin_step(st->lsfg, token, restart, swap_hdr, multiplier) == 0) {
        st->lsfg_token = 0u;
        return 0;
    }
    st->lsfg_token = token;
    return 1;
}

void opti_gpu_fg_lsfg_abort_frame(void *fg_state) {
    OptiFgState *st = (OptiFgState *)fg_state;
    if (st && st->lsfg) {
        opti_lsfg4_abort_step(st->lsfg);
    }
    if (st) {
        st->lsfg_token = 0u;
    }
}

void opti_gpu_fg_status_text(const void *state, char *buf, size_t cap) {
    const OptiFgState *st = (const OptiFgState *)state;
    if (!buf || cap == 0u) {
        return;
    }
    buf[0] = '\0';
    if (st && st->mode == (uint32_t)OPTI_FG_LSFG) {
        if (st->lsfg) {
            opti_lsfg4_format_status(st->lsfg, buf, cap);
        } else {
            snprintf(buf, cap, "LSFG4 unavailable: engine state missing");
        }
    }
}

int opti_gpu_fg_is_lsfg(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    return (st && st->mode == (uint32_t)OPTI_FG_LSFG) ? 1 : 0;
}

uint64_t opti_gpu_fg_lsfg_alloc_bytes(const void *state) {
    const OptiFgState *st = (const OptiFgState *)state;
    if (!st || st->mode != (uint32_t)OPTI_FG_LSFG || !st->lsfg) {
        return 0u;
    }
    return opti_lsfg4_alloc_bytes(st->lsfg);
}

int opti_gpu_fg_lsfg_pack_info(const void *state, uint32_t *w, uint32_t *h,
                               uint32_t *flow_scale) {
    const OptiFgState *st = (const OptiFgState *)state;
    uint32_t pw, ph;
    if (!st || st->mode != (uint32_t)OPTI_FG_LSFG || !st->lsfg) {
        return 0;
    }
    pw = opti_lsfg4_frame_width(st->lsfg);
    ph = opti_lsfg4_frame_height(st->lsfg);
    if (pw == 0u || ph == 0u) {
        return 0;
    }
    if (w)          { *w = pw; }
    if (h)          { *h = ph; }
    if (flow_scale) { *flow_scale = opti_lsfg4_flow_scale(st->lsfg); }
    return 1;
}

#ifndef __PROSPERO__
int opti_gpu_fg_lsfg_test_load(void *fg_state,
                               const void *data, size_t len,
                               const uint8_t *allowed_hash,
                               uint32_t frame_w, uint32_t frame_h,
                               uint64_t work_reserve,
                               uint8_t *fixed_buf, uint64_t fixed_cap,
                               uint8_t *work_buf, uint64_t work_cap) {
    OptiFgState *st = (OptiFgState *)fg_state;
    if (!st || !st->lsfg || st->mode != (uint32_t)OPTI_FG_LSFG) {
        return -1;
    }
    return opti_lsfg4_load_bytes_for_test(st->lsfg, data, len, allowed_hash,
                                          frame_w, frame_h, work_reserve,
                                          fixed_buf, fixed_cap, work_buf, work_cap);
}

void opti_gpu_fg_lsfg_test_stats(const void *fg_state,
                                 uint64_t *steps, uint64_t *restarts) {
    const OptiFgState *st = (const OptiFgState *)fg_state;
    if (!st || !st->lsfg) {
        if (steps) { *steps = 0u; }
        if (restarts) { *restarts = 0u; }
        return;
    }
    opti_lsfg4_run_stats(st->lsfg, steps, restarts);
}

int opti_gpu_fg_test_keep_src_dcc(const void *fg_state) {
    const OptiFgState *st = (const OptiFgState *)fg_state;
    return (st && st->keep_src_dcc) ? 1 : 0;
}

int opti_gpu_fg_test_lsfg_desc_image(const OptiGfx10Desc *d,
                                     uint32_t w, uint32_t h, uint8_t swap_hdr,
                                     uint8_t keep_dcc, uint32_t out_words[8],
                                     uint64_t *address_out) {
    struct ng_image img;
    if (!out_words) {
        return -1;
    }
    if (fg_lsfg_desc_to_image(d, w, h, swap_hdr, &img, keep_dcc) != 0) {
        return -1;
    }
    ng_desc_storage_image(out_words, &img);
    if (address_out) {
        *address_out = img.address;
    }
    return 0;
}
#endif

const OptiFgBackend g_opti_fg_lsfg = {
    (uint32_t)OPTI_FG_LSFG,
    "lsfg4",
    "LSFG 4",
    (uint32_t)OPTI_FG_MULT_X3,
    (uint32_t)(OPTI_CAP_SUPPORTS_HDR | OPTI_CAP_INLINE_PM4 | OPTI_CAP_BASE_PS5_SAFE),
    fg_lsfg_vram,
    fg_lsfg_init,
    fg_common_shutdown,
    fg_common_generate,
    fg_common_pause,
    fg_common_resume
};
