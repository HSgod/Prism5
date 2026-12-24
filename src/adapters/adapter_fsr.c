/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * FidelityFX FSR 2.x / 3.x Binary Signature Scanner & Dispatch Hook Adapter.
 * Scans PS5 eboot.bin executable regions for statically linked
 * ffxFsr2ContextDispatch / ffxFsr3UpscalerContextDispatch and extracts
 * FfxFsr2DispatchDescription inputs (Color, Depth, MV, Reactive, Jitter,
 * MV scale, RenderSize, Reset, Output) with strict byte verification.
 */

#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "adapter_internal.h"

extern void     opti_adapter_init_clock(void);
extern uint64_t opti_adapter_now_ns(void);

/* =========================================================================
 * Built-In FidelityFX FSR 2.x / 3.x Masked Signatures (x86-64 / PS5 Clang)
 * ========================================================================= */
typedef struct OptiFsrBuiltinSig {
    const char *name;
    const char *pattern;
    uint32_t    version;
    int         confidence;
    int32_t     disp_offset;
} OptiFsrBuiltinSig;

static const OptiFsrBuiltinSig k_opti_fsr_sigs[] = {
    /* AMD FidelityFX SDK 3.x Clang/Prospero dispatch prologue + null check on (ctx, desc) */
    {
        "ffxFsr3UpscalerContextDispatch_x64",
        "55 48 89 E5 41 57 41 56 41 55 41 54 53 48 81 EC ?? ?? 00 00 48 85 FF 0F 84 ?? ?? 00 00 48 85 F6",
        OPTI_FSR_VER_3_X,
        92,
        0
    },
    /* AMD FidelityFX SDK 2.1/2.2/2.3 Clang/Prospero dispatch prologue (UE4.27 / Jedi: Survivor) */
    {
        "ffxFsr2ContextDispatch_x64",
        "55 48 89 E5 41 57 41 56 41 55 41 54 53 48 81 EC ?? ?? 00 00 48 85 FF 74 ?? 48 85 F6 74",
        OPTI_FSR_VER_2_X,
        90,
        0
    },
    /* Compact FSR2 dispatch entry with short stack frame (sub rsp, imm8) */
    {
        "ffxFsr2ContextDispatch_compact",
        "55 48 89 E5 41 57 41 56 41 55 41 54 53 48 83 EC ?? 48 85 FF 74 ?? 48 85 F6 74",
        OPTI_FSR_VER_2_X,
        85,
        0
    },
    /* ASCII symbol / log string anchors for detection when codegen differs */
    {
        "str_ffxFsr3UpscalerContextDispatch",
        "66 66 78 46 73 72 33 55 70 73 63 61 6C 65 72 43 6F 6E 74 65 78 74 44 69 73 70 61 74 63 68",
        OPTI_FSR_VER_3_X,
        75,
        0
    },
    {
        "str_ffxFsr2ContextDispatch",
        "66 66 78 46 73 72 32 43 6F 6E 74 65 78 74 44 69 73 70 61 74 63 68",
        OPTI_FSR_VER_2_X,
        75,
        0
    },
    {
        "str_r_FidelityFX_FSR3",
        "72 2E 46 69 64 65 6C 69 74 79 46 58 2E 46 53 52 33",
        OPTI_FSR_VER_3_X,
        70,
        0
    },
    {
        "str_r_FidelityFX_FSR2",
        "72 2E 46 69 64 65 6C 69 74 79 46 58 2E 46 53 52 32",
        OPTI_FSR_VER_2_X,
        65,
        0
    }
};

static void opti_copy_rule_name(char *dst, size_t cap, const char *src) {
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
    memcpy(dst, src, n);
    dst[n] = '\0';
}

int opti_fsr_scan_buffer(const uint8_t     *buf,
                         size_t             buf_len,
                         const OptiProfile *profile,
                         OptiFsrScanMatch  *out_match) {
    OptiFsrScanMatch best;
    size_t           i;

    if (!buf || buf_len < 16u || !out_match) {
        return -1;
    }
    memset(&best, 0, sizeof(best));

    /* 1. Profile-defined FSR2/3 signature rules get top priority */
    if (profile) {
        for (i = 0u; i < profile->sig_count && i < OPTI_PROFILE_MAX_SIGS; ++i) {
            const OptiSigRule *rule = &profile->sigs[i];
            const uint8_t     *hit;
            if (rule->length == 0u || rule->length > sizeof(rule->pattern)) {
                continue;
            }
            if (strstr(rule->name, "fsr") == NULL &&
                strstr(rule->name, "Fsr") == NULL &&
                strstr(rule->name, "FSR") == NULL) {
                continue;
            }
            hit = opti_sigscan_buffer(buf, buf_len, rule->pattern, rule->mask, rule->length);
            if (hit) {
                int64_t off = (int64_t)(hit - buf) + (int64_t)rule->disp_offset;
                if (off >= 0 && (size_t)off < buf_len) {
                    best.offset         = (uint64_t)off;
                    best.version        = (strstr(rule->name, "Fsr3") || strstr(rule->name, "FSR3"))
                                              ? (uint32_t)OPTI_FSR_VER_3_X
                                              : (uint32_t)OPTI_FSR_VER_2_X;
                    best.confidence     = 95;
                    best.is_string_only = (strncmp(rule->name, "str_", 4u) == 0) ? 1u : 0u;
                    opti_copy_rule_name(best.rule_name, sizeof(best.rule_name), rule->name);
                    *out_match = best;
                    return 0;
                }
            }
        }
    }

    /* 2. Built-in universal FidelityFX FSR 2.x / 3.x signature table */
    for (i = 0u; i < sizeof(k_opti_fsr_sigs) / sizeof(k_opti_fsr_sigs[0]); ++i) {
        uint8_t        pat[32];
        uint8_t        mask[32];
        uint8_t        plen = 0u;
        const uint8_t *hit;

        if (opti_sigscan_parse_pattern(k_opti_fsr_sigs[i].pattern, pat, mask, sizeof(pat), &plen) != 0) {
            continue;
        }
        hit = opti_sigscan_buffer(buf, buf_len, pat, mask, plen);
        if (hit && k_opti_fsr_sigs[i].confidence > best.confidence) {
            int64_t off = (int64_t)(hit - buf) + (int64_t)k_opti_fsr_sigs[i].disp_offset;
            if (off >= 0 && (size_t)off < buf_len) {
                best.offset         = (uint64_t)off;
                best.version        = k_opti_fsr_sigs[i].version;
                best.confidence     = k_opti_fsr_sigs[i].confidence;
                best.is_string_only = (strncmp(k_opti_fsr_sigs[i].name, "str_", 4u) == 0) ? 1u : 0u;
                opti_copy_rule_name(best.rule_name, sizeof(best.rule_name), k_opti_fsr_sigs[i].name);
            }
        }
    }

    if (best.confidence > 0) {
        *out_match = best;
        return 0;
    }
    return -1;
}

/* =========================================================================
 * FfxFsr2DispatchDescription -> OptiFrameInputs Conversion
 * ========================================================================= */
static void opti_ffx_resource_to_desc(const OptiFfxResource *res, OptiGfx10Desc *dst) {
    if (!res || !dst) {
        return;
    }
    memset(dst, 0, sizeof(*dst));
    if (res->has_inline_tsharp) {
        memcpy(dst->words, res->tsharp, sizeof(dst->words));
        dst->desc_addr = (uint64_t)(uintptr_t)res->tsharp;
        dst->valid     = (opti_tsharp_base_addr(dst->words) != 0u) ? 1u : 0u;
    } else if (res->resource &&
               opti_mem_is_plausible_addr((uint64_t)(uintptr_t)res->resource) &&
               (((uintptr_t)res->resource & 3u) == 0u)) {
        /* Hot-path zero-syscall read: AGC SceAgcCoreTexture / raw T# starts with 8 dwords */
        memcpy(dst->words, res->resource, sizeof(dst->words));
        dst->desc_addr = (uint64_t)(uintptr_t)res->resource;
        dst->valid     = (opti_tsharp_base_addr(dst->words) != 0u) ? 1u : 0u;
    }
}

static int opti_float_sane(float v, float max_abs) {
    if (v != v) { /* NaN */
        return 0;
    }
    if (fabsf(v) > max_abs) { /* Inf or out of range */
        return 0;
    }
    return 1;
}

static int opti_tsharp_sane_for_fsr(const OptiGfx10Desc *d) {
    uint32_t w, h, fmt, img_type;
    if (!d || !d->valid) {
        return 0;
    }
    if (opti_tsharp_base_addr(d->words) == 0u) {
        return 0;
    }
    w        = opti_tsharp_width(d->words);
    h        = opti_tsharp_height(d->words);
    fmt      = opti_tsharp_format(d->words);
    img_type = opti_tsharp_img_type(d->words);
    if (fmt == 0u || fmt > 127u) {
        return 0;
    }
    if (img_type != 0u && img_type != 9u && img_type != 13u) {
        return 0;
    }
    return (w >= 320u && w <= 7680u && h >= 180u && h <= 4320u) ? 1 : 0;
}

/*
 * Strict zero-syscall ABI sanity validation on FfxFsr2DispatchDescription
 * before engaging Prism5 upscaling. If ANY check fails (e.g. a game build with
 * a modified struct layout), adapter_fsr falls straight through to the
 * relocated original function trampoline cleanly without ever touching GPU state.
 */
int opti_fsr_validate_dispatch_desc(const OptiFfxDispatchDesc *desc) {
    OptiGfx10Desc col, dep, mv, out;
    uint32_t      rw, rh, ow, oh;

    if (!desc || !opti_mem_is_plausible_addr((uint64_t)(uintptr_t)desc) ||
        (((uintptr_t)desc & 3u) != 0u)) {
        return -1;
    }

    opti_ffx_resource_to_desc(&desc->color, &col);
    opti_ffx_resource_to_desc(&desc->depth, &dep);
    opti_ffx_resource_to_desc(&desc->motion_vectors, &mv);
    opti_ffx_resource_to_desc(&desc->output, &out);

    if (!opti_tsharp_sane_for_fsr(&col) ||
        !opti_tsharp_sane_for_fsr(&dep) ||
        !opti_tsharp_sane_for_fsr(&mv) ||
        !opti_tsharp_sane_for_fsr(&out)) {
        return -1;
    }

    rw = desc->render_width ? desc->render_width : opti_tsharp_width(col.words);
    rh = desc->render_height ? desc->render_height : opti_tsharp_height(col.words);
    ow = desc->output.width ? desc->output.width : opti_tsharp_width(out.words);
    oh = desc->output.height ? desc->output.height : opti_tsharp_height(out.words);

    if (rw < 320u || rw > 7680u || rh < 180u || rh > 4320u ||
        ow < 320u || ow > 7680u || oh < 180u || oh > 4320u) {
        return -1;
    }
    if (!opti_float_sane(desc->jitter_x, 8.0f) ||
        !opti_float_sane(desc->jitter_y, 8.0f) ||
        !opti_float_sane(desc->mv_scale_x, 16384.0f) ||
        !opti_float_sane(desc->mv_scale_y, 16384.0f) ||
        !opti_float_sane(desc->frame_time_delta_ms, 10000.0f) ||
        desc->frame_time_delta_ms < 0.0f) {
        return -1;
    }
    if (desc->camera_fov_y_rad != 0.0f &&
        (!opti_float_sane(desc->camera_fov_y_rad, 3.14159f) || desc->camera_fov_y_rad < 0.05f)) {
        return -1;
    }
    return 0;
}

int opti_fsr_extract_inputs(const OptiFfxDispatchDesc *desc,
                            const OptiConfig          *cfg,
                            uint64_t                   frame_index,
                            OptiFrameInputs           *out_inputs) {
    if (!desc || !out_inputs) {
        return -1;
    }
    opti_frame_inputs_init(out_inputs);
    out_inputs->frame_index  = frame_index;
    out_inputs->adapter_kind = (uint8_t)OPTI_ADAPTER_FSR2;

    opti_ffx_resource_to_desc(&desc->color, &out_inputs->color);
    opti_ffx_resource_to_desc(&desc->depth, &out_inputs->depth);
    opti_ffx_resource_to_desc(&desc->motion_vectors, &out_inputs->motion_vectors);
    opti_ffx_resource_to_desc(&desc->reactive, &out_inputs->reactive_mask);
    opti_ffx_resource_to_desc(&desc->transparency_and_composition, &out_inputs->transparency_mask);
    opti_ffx_resource_to_desc(&desc->exposure, &out_inputs->exposure);
    opti_ffx_resource_to_desc(&desc->output, &out_inputs->output);

    out_inputs->render_width = desc->render_width ? desc->render_width
                                                  : (desc->color.width ? desc->color.width
                                                                       : (out_inputs->color.valid ? opti_tsharp_width(out_inputs->color.words) : 0u));
    out_inputs->render_height = desc->render_height ? desc->render_height
                                                    : (desc->color.height ? desc->color.height
                                                                          : (out_inputs->color.valid ? opti_tsharp_height(out_inputs->color.words) : 0u));
    out_inputs->output_width = desc->output.width ? desc->output.width
                                                  : (out_inputs->output.valid ? opti_tsharp_width(out_inputs->output.words) : 0u);
    out_inputs->output_height = desc->output.height ? desc->output.height
                                                    : (out_inputs->output.valid ? opti_tsharp_height(out_inputs->output.words) : 0u);

    out_inputs->jitter_x            = desc->jitter_x;
    out_inputs->jitter_y            = desc->jitter_y;
    out_inputs->mv_scale_x          = (desc->mv_scale_x != 0.0f) ? desc->mv_scale_x : 1.0f;
    out_inputs->mv_scale_y          = (desc->mv_scale_y != 0.0f) ? desc->mv_scale_y : 1.0f;
    out_inputs->camera_near         = (desc->camera_near > 0.0f) ? desc->camera_near : 0.1f;
    out_inputs->camera_far          = (desc->camera_far > 0.0f) ? desc->camera_far : 10000.0f;
    out_inputs->camera_fov_y_rad    = (desc->camera_fov_y_rad > 0.0f) ? desc->camera_fov_y_rad : 1.04719755f;
    out_inputs->pre_exposure        = (desc->pre_exposure > 0.0f) ? desc->pre_exposure : 1.0f;
    out_inputs->frame_time_delta_ms = (desc->frame_time_delta_ms > 0.0f) ? desc->frame_time_delta_ms : 33.333f;
    out_inputs->game_sharpness      = desc->enable_sharpening ? opti_clampf(desc->sharpness, 0.0f, 1.0f) : 0.0f;
    out_inputs->reset               = desc->reset ? 1u : 0u;
    out_inputs->depth_inverted      = desc->depth_inverted ? 1u : 0u;
    out_inputs->mv_jittered         = desc->mv_jittered ? 1u : 0u;

    /*
     * Keep raw game jitter_x/y and mv_scale_x/y untouched here; per-user
     * calibration overrides (cfg->jitter_sign, cfg->mv_scale_{x,y}) are applied
     * once inside src/gpu/backends_upscale.c (opti_gpu_fill_upscale_ubo).
     */
    if (cfg) {
        out_inputs->depth_inverted = cfg->depth_inverted;
        out_inputs->mv_jittered    = cfg->mv_jittered;
    }

    return (out_inputs->color.valid && out_inputs->depth.valid &&
            out_inputs->motion_vectors.valid && out_inputs->output.valid)
               ? 0
               : -1;
}

/* =========================================================================
 * FSR2/3 Dispatch Hook State & Relocated x86-64 Trampoline Detour
 * ========================================================================= */
#if defined(OPTI_IN_MODULE) || !defined(__PROSPERO__)
typedef int (*OptiFsrOrigDispatchFn)(void *ffx_ctx, const OptiFfxDispatchDesc *desc);
#endif

typedef struct OptiFsrAdapterState {
    int                installed;
    uint32_t           inflight;
    OptiAdapterContext ctx;
    OptiFsrScanMatch   match;
    uint64_t           target_addr;
    OptiTrampolineInfo trampoline;
    uint64_t           frame_counter;
    uint64_t           last_ts_ns;
    uint32_t           last_rw;
    uint32_t           last_rh;
} OptiFsrAdapterState;

static OptiFsrAdapterState g_fsr_state;
static char                g_fsr_last_diag[128];
static int                 g_fsr_last_unhooked = 0;

const char *opti_fsr_adapter_last_diag(void) {
    return g_fsr_last_diag;
}

int opti_fsr_adapter_was_unhooked(void) {
    return g_fsr_last_unhooked;
}

int opti_fsr_is_trampoline_active(void) {
    return (__atomic_load_n(&g_fsr_state.installed, __ATOMIC_ACQUIRE) &&
            (__atomic_load_n(&g_fsr_state.trampoline.flags, __ATOMIC_ACQUIRE) &
             (uint32_t)OPTI_TRAMP_FLAG_INSTALLED) != 0u)
               ? 1
               : 0;
}

const OptiTrampolineInfo *opti_fsr_get_trampoline_info(void) {
    return &g_fsr_state.trampoline;
}

int opti_fsr_dispatch_frame(OptiAdapterContext        *ctx,
                            const OptiFfxDispatchDesc *desc) {
    OptiFrameInputs in;
    if (!ctx || !desc) {
        return -1;
    }
    if (opti_fsr_validate_dispatch_desc(desc) != 0) {
        return -1;
    }
    g_fsr_state.frame_counter++;
    if (opti_fsr_extract_inputs(desc, ctx->config, g_fsr_state.frame_counter, &in) != 0) {
        return -1;
    }
    in.timestamp_ns = opti_adapter_now_ns();
    if (g_fsr_state.last_ts_ns != 0u && in.timestamp_ns > g_fsr_state.last_ts_ns) {
        float dt_ms = (float)((double)(in.timestamp_ns - g_fsr_state.last_ts_ns) * 1e-6);
        if (dt_ms > 0.5f && dt_ms < 500.0f && desc->frame_time_delta_ms <= 0.0f) {
            in.frame_time_delta_ms = dt_ms;
        }
    }
    g_fsr_state.last_ts_ns = in.timestamp_ns;
    if (g_fsr_state.last_rw != 0u &&
        (in.render_width != g_fsr_state.last_rw || in.render_height != g_fsr_state.last_rh)) {
        in.reset = 1u;
    }
    g_fsr_state.last_rw = in.render_width;
    g_fsr_state.last_rh = in.render_height;

    if (ctx->on_frame_before) {
        ctx->on_frame_before(ctx->user_data, &in);
    }
    opti_probe_feed_frame(&in);
    if (ctx->on_frame_after) {
        return ctx->on_frame_after(ctx->user_data, &in);
    }
    return 0;
}

#if defined(OPTI_IN_MODULE) || !defined(__PROSPERO__)
static OPTI_NO_SAN_FUNC int opti_fsr_call_orig(OptiFsrOrigDispatchFn      orig,
                                               void                      *ffx_ctx,
                                               const OptiFfxDispatchDesc *desc) {
    return orig ? orig(ffx_ctx, desc) : 0;
}

/*
 * STRICT RENDER-THREAD HOOK (lock-free, zero-alloc, zero-syscall):
 * Always invokes the relocated original ffxFsr2/3 dispatch trampoline so OFF,
 * OOM fallback, Rest-Mode pause, or ABI mismatch guarantee clean native passthrough.
 * Tracks atomic `inflight` so uninstall drains active render-thread calls before
 * releasing the RX stub page.
 */
static int opti_fsr_dispatch_trampoline(void *ffx_ctx, const OptiFfxDispatchDesc *desc) {
    uint64_t              stub_addr;
    OptiFsrOrigDispatchFn orig;
    OptiFrameInputs       in;
    int                   rc = 0;

    __atomic_fetch_add(&g_fsr_state.inflight, 1u, __ATOMIC_ACQ_REL);
    stub_addr = __atomic_load_n(&g_fsr_state.trampoline.stub_addr, __ATOMIC_ACQUIRE);
    orig      = (OptiFsrOrigDispatchFn)(uintptr_t)stub_addr;

    if (!__atomic_load_n(&g_fsr_state.installed, __ATOMIC_ACQUIRE) || !desc ||
        (g_fsr_state.ctx.config && g_fsr_state.ctx.config->upscaler == (uint32_t)OPTI_UPSCALER_OFF) ||
        opti_fsr_validate_dispatch_desc(desc) != 0) {
        rc = opti_fsr_call_orig(orig, ffx_ctx, desc);
        __atomic_fetch_sub(&g_fsr_state.inflight, 1u, __ATOMIC_RELEASE);
        return rc;
    }

    g_fsr_state.frame_counter++;
    if (opti_fsr_extract_inputs(desc, g_fsr_state.ctx.config, g_fsr_state.frame_counter, &in) != 0) {
        rc = opti_fsr_call_orig(orig, ffx_ctx, desc);
        __atomic_fetch_sub(&g_fsr_state.inflight, 1u, __ATOMIC_RELEASE);
        return rc;
    }
    in.timestamp_ns = opti_adapter_now_ns();
    if (g_fsr_state.last_ts_ns != 0u && in.timestamp_ns > g_fsr_state.last_ts_ns) {
        float dt_ms = (float)((double)(in.timestamp_ns - g_fsr_state.last_ts_ns) * 1e-6);
        if (dt_ms > 0.5f && dt_ms < 500.0f && desc->frame_time_delta_ms <= 0.0f) {
            in.frame_time_delta_ms = dt_ms;
        }
    }
    g_fsr_state.last_ts_ns = in.timestamp_ns;
    if (g_fsr_state.last_rw != 0u &&
        (in.render_width != g_fsr_state.last_rw || in.render_height != g_fsr_state.last_rh)) {
        in.reset = 1u;
    }
    g_fsr_state.last_rw = in.render_width;
    g_fsr_state.last_rh = in.render_height;

    if (g_fsr_state.ctx.on_frame_before) {
        g_fsr_state.ctx.on_frame_before(g_fsr_state.ctx.user_data, &in);
    }
    opti_probe_feed_frame(&in);

    /* Call relocated original FSR dispatch via RX stub (preserves state & safe fallback) */
    rc = opti_fsr_call_orig(orig, ffx_ctx, desc);

    if (rc == 0 && g_fsr_state.ctx.on_frame_after) {
        (void)g_fsr_state.ctx.on_frame_after(g_fsr_state.ctx.user_data, &in);
    }
    __atomic_fetch_sub(&g_fsr_state.inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}
#endif

typedef struct OptiFsrVmaScanCtx {
    const OptiProfile *profile;
    OptiFsrScanMatch   best;
    int                found;
    size_t             best_vma_rem;
} OptiFsrVmaScanCtx;

static int opti_fsr_vma_cb(const uint8_t *data,
                           size_t         len,
                           uint64_t       offset_from_base,
                           void          *user) {
    OptiFsrVmaScanCtx *sc = (OptiFsrVmaScanCtx *)user;
    OptiFsrScanMatch   m;

    if (!sc || !data || len < 32u) {
        return 0;
    }
    if (opti_fsr_scan_buffer(data, len, sc->profile, &m) == 0) {
        int better = 0;
        if (!sc->found) {
            better = 1;
        } else if (sc->best.is_string_only && !m.is_string_only) {
            better = 1; /* Executable dispatch prologue strictly outranks string-only */
        } else if (sc->best.is_string_only == m.is_string_only && m.confidence > sc->best.confidence) {
            better = 1;
        }
        if (better) {
            uint64_t abs_off = offset_from_base + m.offset;
            if (abs_off >= offset_from_base) {
                sc->best         = m;
                sc->best.offset  = abs_off;
                sc->best_vma_rem = (m.offset < (uint64_t)len) ? (len - (size_t)m.offset) : 0u;
                sc->found        = 1;
                if (!m.is_string_only && m.confidence >= 90) {
                    return 1; /* Early exit once high-confidence executable prologue found */
                }
            }
        }
    }
    return 0;
}

static int opti_fsr_scan_ctx(const OptiAdapterContext *ctx,
                             OptiFsrScanMatch         *out_match,
                             size_t                   *rem_out) {
    OptiFsrVmaScanCtx sc;
    if (!ctx || !out_match || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        return -1;
    }
    memset(&sc, 0, sizeof(sc));
    sc.profile = ctx->active_profile;
    (void)opti_mem_for_each_readable_vma((uintptr_t)ctx->eboot_base,
                                         (size_t)ctx->eboot_size,
                                         OPTI_VMA_SCAN_DEFAULT_CAP,
                                         opti_fsr_vma_cb,
                                         &sc);
    if (!sc.found) {
        return -1;
    }
    *out_match = sc.best;
    if (rem_out) {
        *rem_out = sc.best_vma_rem;
    }
    return 0;
}

static int opti_fsr_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    OptiFsrScanMatch match;
    if (!ctx || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        g_fsr_last_unhooked = 0;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag), "no_eboot_range");
        return -1;
    }
    if (opti_fsr_scan_ctx(ctx, &match, NULL) == 0) {
        if (confidence_out) {
            *confidence_out = match.confidence;
        }
        g_fsr_last_unhooked = match.is_string_only ? 1 : 0;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag),
                 "%s (%s +0x%llx)",
                 match.is_string_only ? "string_only_detected" : "prologue_detected",
                 match.rule_name,
                 (unsigned long long)match.offset);
        return 0;
    }
    g_fsr_last_unhooked = 0;
    snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag), "no_fsr_sig_in_readable_vmas");
    return -1;
}

static void opti_fsr_uninstall(OptiAdapterContext *ctx);

static int opti_fsr_install(OptiAdapterContext *ctx) {
    OptiFsrScanMatch match;
    size_t           vma_rem = 0u;
    uint8_t          pro[4];

    if (!ctx || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        g_fsr_last_unhooked = 0;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag), "no_eboot_range");
        return -1;
    }
    /* Idempotent re-attach: restore existing trampoline & release RX stub first */
    if (__atomic_load_n(&g_fsr_state.installed, __ATOMIC_ACQUIRE)) {
        opti_fsr_uninstall(ctx);
    }
    if (opti_fsr_scan_ctx(ctx, &match, &vma_rem) != 0) {
        g_fsr_last_unhooked = 0;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag), "no_fsr_sig_in_readable_vmas");
        return -1;
    }
    if (ctx->eboot_base + match.offset < ctx->eboot_base) {
        g_fsr_last_unhooked = 0;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag), "offset_overflow");
        return -1;
    }

    /*
     * CRITICAL ZERO-INI CASCADE FIX:
     * If only a .rodata/.data string anchor matched (e.g. XOM retail PS5 where .text
     * cannot be read/patched in-process), do NOT claim installed — report
     * "detected_unhooked" and let the cascade continue cleanly to dcb_probe!
     */
    if (match.is_string_only) {
        g_fsr_last_unhooked = 1;
        snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag),
                 "string_only (%.40s +0x%llx; no executable dispatch prologue)",
                 match.rule_name,
                 (unsigned long long)match.offset);
        return -1;
    }

    memset(&g_fsr_state, 0, sizeof(g_fsr_state));
    opti_adapter_init_clock();
    opti_trampoline_init(&g_fsr_state.trampoline);
    g_fsr_state.ctx         = *ctx;
    g_fsr_state.match       = match;
    g_fsr_state.target_addr = ctx->eboot_base + match.offset;

    /*
     * Install the relocated x86-64 detour trampoline ONLY when running in-process
     * (OPTI_IN_MODULE on PS5 or host unit test) and targeting a verified x86-64
     * function prologue (`push rbp; mov rbp, rsp`). Never patches foreign-process
     * memory from the external daemon, and NEVER claims installed if hooking fails.
     */
#if defined(OPTI_IN_MODULE) || !defined(__PROSPERO__)
    if (vma_rem >= OPTI_TRAMPOLINE_MAX_STOLEN &&
        opti_mem_read_safe(g_fsr_state.target_addr, pro, sizeof(pro)) == 0 &&
        pro[0] == 0x55u && pro[1] == 0x48u && pro[2] == 0x89u && pro[3] == 0xE5u) {
        if (opti_trampoline_install(g_fsr_state.target_addr,
                                    (uint64_t)(uintptr_t)&opti_fsr_dispatch_trampoline,
                                    &g_fsr_state.trampoline) == 0) {
            g_fsr_last_unhooked = 0;
            snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag),
                     "trampoline_attached (%s +0x%llx)",
                     match.rule_name,
                     (unsigned long long)match.offset);
            __atomic_store_n(&g_fsr_state.installed, 1, __ATOMIC_RELEASE);
            return 0;
        }
    }
    g_fsr_last_unhooked = 1;
    snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag),
             "trampoline_install_failed (%s +0x%llx)",
             match.rule_name,
             (unsigned long long)match.offset);
    memset(&g_fsr_state, 0, sizeof(g_fsr_state));
    return -1;
#else
    (void)pro;
    (void)vma_rem;
    g_fsr_last_unhooked = 1;
    snprintf(g_fsr_last_diag, sizeof(g_fsr_last_diag),
             "external_daemon_no_trampoline (%s +0x%llx)",
             match.rule_name,
             (unsigned long long)match.offset);
    memset(&g_fsr_state, 0, sizeof(g_fsr_state));
    return -1;
#endif
}

static void opti_fsr_uninstall(OptiAdapterContext *ctx) {
    int      restore_rc;
    uint32_t spins;
    (void)ctx;
    if (!__atomic_load_n(&g_fsr_state.installed, __ATOMIC_ACQUIRE)) {
        return;
    }
    /* 1. Switch detour to pure passthrough immediately */
    __atomic_store_n(&g_fsr_state.installed, 0, __ATOMIC_RELEASE);

    /* 2. Restore original prologue bytes FIRST so no new callers enter detour/stub */
    restore_rc = opti_trampoline_restore_target(&g_fsr_state.trampoline);
    if (restore_rc != 0) {
        /* Prologue still routes to detour: keep stub mapped so threads never fault */
        return;
    }

    /* 3. Bounded-drain in-flight render-thread calls before unmapping RX stub */
    for (spins = 0u; spins < 50000u; ++spins) {
        if (__atomic_load_n(&g_fsr_state.inflight, __ATOMIC_ACQUIRE) == 0u) {
            break;
        }
        sched_yield();
    }

    /* 4. Unmap RX stub ONLY when fully drained (keep mapped on timeout for safety) */
    if (__atomic_load_n(&g_fsr_state.inflight, __ATOMIC_ACQUIRE) == 0u) {
        opti_trampoline_release_stub(&g_fsr_state.trampoline);
        memset(&g_fsr_state.ctx, 0, sizeof(g_fsr_state.ctx));
        g_fsr_state.target_addr = 0u;
        g_fsr_state.last_ts_ns  = 0u;
        g_fsr_state.last_rw     = 0u;
        g_fsr_state.last_rh     = 0u;
    }
}

static const OptiAdapter k_opti_adapter_fsr = {
    OPTI_ADAPTER_FSR2,
    "fsr2_sigscan",
    65,
    opti_fsr_detect,
    opti_fsr_install,
    opti_fsr_uninstall,
    NULL,
    NULL,
    NULL,
    NULL
};

const OptiAdapter *opti_adapter_fsr_get(void) {
    return &k_opti_adapter_fsr;
}
