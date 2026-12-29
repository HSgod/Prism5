/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Runtime configuration, console/memory constants, upscaler presets,
 * memory-diet (-1 GiB) and rest-mode safety flags for Prism5.
 */

#ifndef OPTI_CONFIG_H
#define OPTI_CONFIG_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version & Default Paths
 * ========================================================================= */
#define OPTI_PROJECT_NAME  "Prism5"
#define OPTI_BINARY_NAME   "prism5.elf"

#define OPTI_VERSION_MAJOR    0u
#define OPTI_VERSION_MINOR    2u
#define OPTI_VERSION_PATCH    0u
#define OPTI_VERSION_BASE_STR "0.2.0-alpha"
#ifndef OPTI_BUILD_GIT_SHA
#define OPTI_BUILD_GIT_SHA    "dev"
#endif
#define OPTI_VERSION_STR      OPTI_VERSION_BASE_STR " (" OPTI_BUILD_GIT_SHA ")"

#define OPTI_CONFIG_VERSION 1u

#ifdef __PROSPERO__
#define OPTI_DEFAULT_DATA_DIR     "/data/prism5"
#define OPTI_DEFAULT_CONFIG_PATH  "/data/prism5/config.ini"
#define OPTI_DEFAULT_PROFILES_DIR "/data/prism5/profiles"
#define OPTI_DEFAULT_LOGS_DIR     "/data/prism5/logs"
#define OPTI_DEFAULT_SHADERS_DIR  "/data/prism5/backends"
#else
#define OPTI_DEFAULT_DATA_DIR     "./prism5_data"
#define OPTI_DEFAULT_CONFIG_PATH  "./prism5_data/config.ini"
#define OPTI_DEFAULT_PROFILES_DIR "./prism5_data/profiles"
#define OPTI_DEFAULT_LOGS_DIR     "./prism5_data/logs"
#define OPTI_DEFAULT_SHADERS_DIR  "./prism5_data/backends"
#endif

#define OPTI_DEFAULT_HTTP_PORT  8787u
#define OPTI_FALLBACK_HTTP_PORT 8788u

/* =========================================================================
 * PS5 Hardware Direct Memory Constants (verified from Base ~12.15 GiB vs Pro ~13.33 GiB)
 * ========================================================================= */
#define OPTI_DMEM_PLAUSIBLE_BYTES (UINT64_C(8) << 30)     /* < 8 GiB: untrusted budget */
#define OPTI_DMEM_BASE_MAX_BYTES  (UINT64_C(13056) << 20) /* 12.75 GiB split line */
#define OPTI_DMEM_DIET_CUT_BYTES  (UINT64_C(1024) << 20)  /* -1 GiB Direct Memory diet */
#define OPTI_DMEM_MIN_HEADROOM    (UINT64_C(256) << 20)   /* Min free headroom before OOM fallback */

typedef enum OptiConsoleModel {
    OPTI_CONSOLE_UNKNOWN = 0,
    OPTI_CONSOLE_BASE    = 1, /* ~12,438 MiB (~12.15 GiB) Direct Memory */
    OPTI_CONSOLE_PRO     = 2  /* ~13,654 MiB (~13.33 GiB) Direct Memory */
} OptiConsoleModel;

/* Experimental title profiles are strictly gated on exact title ID, exact
 * game version and PS5 Base. Never apply them to Pro or another build. */
#define OPTI_HFW_TITLE_ID       "PPSA17905"
#define OPTI_HFW_GAME_VERSION   "01.030.000"

static inline int opti_title_is_hfw_base(uint32_t model, const char *title,
                                          const char *version) {
    return model == (uint32_t)OPTI_CONSOLE_BASE && title && version &&
           strcmp(title, OPTI_HFW_TITLE_ID) == 0 &&
           strcmp(version, OPTI_HFW_GAME_VERSION) == 0;
}

/* =========================================================================
 * Upscaler Backends, Quality Presets & Calibration Enums
 * ========================================================================= */
typedef enum OptiUpscalerType {
    OPTI_UPSCALER_OFF        = 0, /* Passthrough: original game upscaler runs untouched */
    OPTI_UPSCALER_FSR31      = 1, /* AMD FidelityFX FSR 3.1 lightweight compute upscaler */
    OPTI_UPSCALER_FSR31_SHARP = 2, /* AMD FSR 3.1.6 Sharp (or BYO ML pack in fsr31_sharp/) */
    OPTI_UPSCALER_FSR4_FULL   = 3, /* AMD FSR 3.1.6 Ultra (or BYO FSR 4 INT8 / ML pack in fsr4_full/) */
    OPTI_UPSCALER_PSSR       = 4, /* Sony PSSR passthrough / scale control (PS5 Pro) */
    OPTI_UPSCALER_CUSTOM_ML  = 5, /* Pluggable BYO-SPIR-V ML backend (e.g. future XeSS DP4a) */
    OPTI_UPSCALER_COUNT      = 6
} OptiUpscalerType;

typedef enum OptiQualityPreset {
    OPTI_QUALITY_NATIVE_AA     = 0, /* 1.00x (100%) */
    OPTI_QUALITY_ULTRA_QUALITY = 1, /* 1.30x (~77%) */
    OPTI_QUALITY_QUALITY       = 2, /* 1.50x (~67%) */
    OPTI_QUALITY_BALANCED      = 3, /* 1.70x (~59%) */
    OPTI_QUALITY_PERFORMANCE   = 4, /* 2.00x (50%)  */
    OPTI_QUALITY_ULTRA_PERF    = 5, /* 3.00x (~33%) */
    OPTI_QUALITY_CUSTOM_DRS    = 6, /* Explicit drs_min_pct..drs_max_pct / render_scale_pct */
    OPTI_QUALITY_COUNT         = 7
} OptiQualityPreset;

typedef enum OptiMemDietMode {
    OPTI_MEM_DIET_AUTO = 0, /* Auto: ON on Base PS5 or Pro with live PSSR; OFF otherwise */
    OPTI_MEM_DIET_ON   = 1, /* Force -1 GiB Direct Memory diet */
    OPTI_MEM_DIET_OFF  = 2  /* Disable -1 GiB Direct Memory diet */
} OptiMemDietMode;

typedef enum OptiExposureMode {
    OPTI_EXPOSURE_AUTO_SMOOTH = 0, /* Smooth GPU log-domain auto-exposure (1/16/frame) */
    OPTI_EXPOSURE_AUTO_STEP   = 1, /* 1-stop stepped auto-exposure with history reset */
    OPTI_EXPOSURE_GAME        = 2, /* Use game-supplied exposure descriptor/scalar */
    OPTI_EXPOSURE_FIXED       = 3  /* Fixed exposure_bias multiplier */
} OptiExposureMode;

typedef enum OptiJitterSign {
    OPTI_JITTER_GAME   = 0, /* Pass jitter X/Y unchanged */
    OPTI_JITTER_NEG_X  = 1, /* Negate jitter X only */
    OPTI_JITTER_NEG_Y  = 2, /* Negate jitter Y only */
    OPTI_JITTER_NEG_XY = 3  /* Negate both jitter X and Y */
} OptiJitterSign;

typedef enum OptiRestModeState {
    OPTI_POWER_RUNNING     = 0, /* Console active and rendering normally */
    OPTI_POWER_SUSPENDING  = 1, /* Suspend event flag detected; draining GPU */
    OPTI_POWER_SUSPENDED   = 2, /* Paused safely for rest mode */
    OPTI_POWER_RESUMING    = 3, /* Waking from rest mode; re-arming pipeline */
    OPTI_POWER_UNSUPPORTED = 4  /* Event flags unavailable/ignored (fail-open) */
} OptiRestModeState;

typedef enum OptiFgMode {
    OPTI_FG_OFF    = 0, /* Frame generation disabled (native pacing) */
    OPTI_FG_FSR3   = 1, /* AMD FidelityFX FSR 3.1 Optical Flow + Frame Interpolation (MIT) */
    OPTI_FG_MOTION = 2, /* Motion-vector + depth frame generator from ps5-mvfg (GPL-3.0) */
    OPTI_FG_LSFG   = 3, /* Optional LSFG 4 verified graph pack (GPL-3.0-or-later runner) */
    OPTI_FG_COUNT  = 4
} OptiFgMode;

typedef enum OptiFgMultiplier {
    OPTI_FG_MULT_X2 = 2, /* 1 generated frame per real frame (e.g. 30->60 or 60->120) */
    OPTI_FG_MULT_X3 = 3  /* 2 generated frames per real frame (e.g. 40->120; FSR3 FG only) */
} OptiFgMultiplier;

typedef enum OptiLogLevel {
    OPTI_LOG_ERROR = 0,
    OPTI_LOG_WARN  = 1,
    OPTI_LOG_INFO  = 2,
    OPTI_LOG_DEBUG = 3
} OptiLogLevel;

/* =========================================================================
 * Runtime Configuration Struct (POD, lock-free snapshot friendly)
 * ========================================================================= */
typedef struct OptiConfig {
    uint32_t struct_version;
    uint32_t generation;

    /* Upscaler & Resolution / DRS */
    uint32_t upscaler;             /* OptiUpscalerType */
    uint32_t quality_preset;       /* OptiQualityPreset */
    uint32_t output_width;         /* 0 = follow game output */
    uint32_t output_height;        /* 0 = follow game output */
    float    drs_min_pct;          /* 25.0f .. 100.0f */
    float    drs_max_pct;          /* 25.0f .. 100.0f */
    float    render_scale_pct;     /* 0.0f = follow quality_preset, else 33.0f .. 100.0f */
    uint8_t  drs_override_enabled; /* 1 = apply DRS bounds to adapter */
    uint8_t  fsr_int8_optimized; /* optional padded POST subpixel CT2D skip (output dim not multiple of 8) */
    uint8_t  adaptive_fg; /* opt-in swapchain FSR FG */
    uint8_t  reconstruct_1800; /* optional INT8 output grid */

    /* Post-Processing (RCAS Sharpening & Optional Color Grade) */
    uint8_t  rcas_enabled;
    uint8_t  color_grade_enabled;
    uint8_t  gta_hud_detail; /* optional GTA VI FG center and subtitle guard */
    uint8_t  fg_low_latency; /* opt-in, FSR FG only */
    float    rcas_sharpness;       /* 0.0f .. 1.0f */
    float    contrast;             /* 0.5f .. 1.5f */
    float    saturation;           /* 0.5f .. 1.5f */

    /* Built-in Open-Source Frame Generation (OFF / FSR 3.1 FG / MOTION) */
    uint32_t fg_mode;             /* OptiFgMode (default OPTI_FG_OFF) */
    uint32_t fg_multiplier;       /* OptiFgMultiplier: 2 (x2) or 3 (x3, FSR3 FG only) */
    uint8_t  fg_hud_protect;      /* 1 = protect HUD/UI & character outline from ghosting */
    uint8_t  fg_antilag;          /* 1 = enable low-latency flip pacing */
    uint8_t  fg_auto_disable_oom; /* 1 = auto-disable FG first if Base PS5 VRAM is tight */
    uint8_t  force_120hz;         /* 1 = universal HDMI 120 Hz negotiator (safe 60 Hz fallback) */

    /* PM4 & GPU Pipeline Controls */
    uint8_t  skip_original_upscaler; /* 1 = NOP game upscaler dispatches if PM4 safety passes */
    uint8_t  gpu_timestamps_enabled; /* 1 = insert GPU timing queries around upscaler block */
    uint8_t  preserve_output_alpha;  /* 1 = preserve game's output alpha channel */
    uint8_t  split_compare_pct;      /* 0 = OFF, 1..99 = before/after vertical split % */

    /* Per-Game Calibration */
    uint32_t jitter_sign;          /* OptiJitterSign */
    float    mv_scale_x;           /* -4.0f .. 4.0f (default 1.0f) */
    float    mv_scale_y;           /* -4.0f .. 4.0f (default 1.0f) */
    uint8_t  depth_inverted;       /* 1 = reversed-Z (standard on PS5) */
    uint8_t  mv_jittered;          /* 1 = motion vectors include subpixel jitter */
    uint8_t  mv_display_res;       /* 1 = motion vectors are at display res instead of render res */
    uint8_t  gta_low_latency; /* opt-in Base FSR FG backlog policy */
    uint32_t exposure_mode;        /* OptiExposureMode */
    float    exposure_bias;        /* 0.05f .. 16.0f (default 1.0f) */
    float    reactive_scale;       /* 0.0f .. 2.0f (default 1.0f) */
    float    mip_lod_bias_offset;  /* -4.0f .. 4.0f (0.0f = automatic) */

    /* Stability, Memory Diet & Lifecycle */
    uint32_t mem_diet_mode;           /* OptiMemDietMode */
    uint8_t  rest_mode_auto_pause;    /* 1 = pause & drain GPU on rest-mode event flag */
    uint8_t  auto_launch;             /* 1 = resident daemon auto-attaches on game start */
    uint8_t  oom_fallback_passthrough;/* 1 = drop to OFF safely if VRAM budget exhausted */
    uint8_t  enable_game_patches;     /* 1 = apply byte-verified profile patches */

    /* Web UI / Daemon Settings */
    uint16_t http_port;            /* Default 8787 */
    uint8_t  http_lan_enabled;     /* 1 = bind 0.0.0.0 for phone/PC access; 0 = 127.0.0.1 */
    uint8_t  log_level;            /* OptiLogLevel */

    /* Optional pluggable BYO-SPIR-V ML backend identifier */
    char     custom_backend_id[64];
} OptiConfig;

/* =========================================================================
 * Inline Helpers (Defaults, Strict Bounds Clamping, String Mapping)
 * ========================================================================= */
static inline float opti_clampf(float v, float lo, float hi) {
    if (v != v) { /* NaN guard */
        return lo;
    }
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static inline int opti_config_low_latency(const OptiConfig *cfg, uint32_t active_fg, int gta_base) {
    return cfg && active_fg == OPTI_FG_FSR3 &&
           (cfg->fg_low_latency == 1u || (gta_base && cfg->gta_low_latency == 1u));
}

static inline void opti_config_init_defaults(OptiConfig *cfg) {
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->struct_version           = OPTI_CONFIG_VERSION;
    cfg->generation               = 1u;
    cfg->upscaler                 = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg->quality_preset           = (uint32_t)OPTI_QUALITY_QUALITY;
    cfg->output_width             = 0u;
    cfg->output_height            = 0u;
    cfg->drs_min_pct              = 50.0f;
    cfg->drs_max_pct              = 75.0f;
    cfg->render_scale_pct         = 0.0f;
    cfg->drs_override_enabled     = 0u;
    cfg->rcas_enabled             = 1u;
    cfg->color_grade_enabled      = 0u;
    cfg->rcas_sharpness           = 0.35f;
    cfg->contrast                 = 1.0f;
    cfg->saturation               = 1.0f;
    cfg->fg_mode                  = (uint32_t)OPTI_FG_OFF;
    cfg->fg_multiplier            = (uint32_t)OPTI_FG_MULT_X2;
    cfg->fg_hud_protect           = 1u;
    cfg->fg_antilag               = 1u;
    cfg->fg_auto_disable_oom      = 1u;
    cfg->force_120hz              = 0u;
    cfg->skip_original_upscaler   = 0u;
    cfg->gpu_timestamps_enabled   = 1u;
    cfg->preserve_output_alpha    = 1u;
    cfg->split_compare_pct        = 0u;
    cfg->jitter_sign              = (uint32_t)OPTI_JITTER_GAME;
    cfg->mv_scale_x               = 1.0f;
    cfg->mv_scale_y               = 1.0f;
    cfg->depth_inverted           = 1u;
    cfg->mv_jittered              = 0u;
    cfg->mv_display_res           = 0u;
    cfg->exposure_mode            = (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH;
    cfg->exposure_bias            = 1.0f;
    cfg->reactive_scale           = 1.0f;
    cfg->mip_lod_bias_offset      = 0.0f;
    cfg->mem_diet_mode            = (uint32_t)OPTI_MEM_DIET_AUTO;
    cfg->rest_mode_auto_pause     = 1u;
    cfg->auto_launch              = 1u;
    cfg->oom_fallback_passthrough = 1u;
    cfg->enable_game_patches      = 1u;
    cfg->http_port                = (uint16_t)OPTI_DEFAULT_HTTP_PORT;
    cfg->http_lan_enabled         = 1u;
    cfg->log_level                = (uint8_t)OPTI_LOG_INFO;
    cfg->custom_backend_id[0]     = '\0';
}

static inline int opti_config_needs_dcb_work(const OptiConfig *cfg) {
    if (!cfg || cfg->upscaler == (uint32_t)OPTI_UPSCALER_OFF) {
        return 0;
    }
    if (cfg->upscaler == (uint32_t)OPTI_UPSCALER_PSSR &&
        !cfg->rcas_enabled && !cfg->color_grade_enabled &&
        cfg->split_compare_pct == 0u) {
        return 0;
    }
    return 1;
}

static inline void opti_config_clamp(OptiConfig *cfg) {
    if (!cfg) {
        return;
    }
    cfg->struct_version = OPTI_CONFIG_VERSION;
    if (cfg->upscaler >= (uint32_t)OPTI_UPSCALER_COUNT) {
        cfg->upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    }
    if (cfg->quality_preset >= (uint32_t)OPTI_QUALITY_COUNT) {
        cfg->quality_preset = (uint32_t)OPTI_QUALITY_QUALITY;
    }
    if (cfg->output_width > 7680u) {
        cfg->output_width = 3840u;
    }
    if (cfg->output_height > 4320u) {
        cfg->output_height = 2160u;
    }
    cfg->drs_min_pct = opti_clampf(cfg->drs_min_pct, 25.0f, 100.0f);
    cfg->drs_max_pct = opti_clampf(cfg->drs_max_pct, 25.0f, 100.0f);
    if (cfg->drs_min_pct > cfg->drs_max_pct) {
        cfg->drs_max_pct = cfg->drs_min_pct;
    }
    if (cfg->render_scale_pct != 0.0f) {
        cfg->render_scale_pct = opti_clampf(cfg->render_scale_pct, 33.0f, 100.0f);
    }
    cfg->drs_override_enabled     = cfg->drs_override_enabled ? 1u : 0u;
    cfg->rcas_enabled             = cfg->rcas_enabled ? 1u : 0u;
    cfg->color_grade_enabled      = cfg->color_grade_enabled ? 1u : 0u;
    cfg->rcas_sharpness           = opti_clampf(cfg->rcas_sharpness, 0.0f, 1.0f);
    cfg->contrast                 = opti_clampf(cfg->contrast, 0.5f, 1.5f);
    cfg->saturation               = opti_clampf(cfg->saturation, 0.5f, 1.5f);
    if (cfg->fg_mode >= (uint32_t)OPTI_FG_COUNT) {
        cfg->fg_mode = (uint32_t)OPTI_FG_OFF;
    }
    if (cfg->fg_multiplier != (uint32_t)OPTI_FG_MULT_X2 &&
        cfg->fg_multiplier != (uint32_t)OPTI_FG_MULT_X3) {
        cfg->fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    }
    if (cfg->fg_mode == (uint32_t)OPTI_FG_MOTION &&
        cfg->fg_multiplier > (uint32_t)OPTI_FG_MULT_X2) {
        cfg->fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    }
    cfg->reconstruct_1800 = cfg->reconstruct_1800 == 1u;
    cfg->adaptive_fg = cfg->adaptive_fg == 1u;
    cfg->fsr_int8_optimized = cfg->fsr_int8_optimized == 1u;
    cfg->fg_low_latency = cfg->fg_low_latency == 1u;
    cfg->gta_low_latency = cfg->gta_low_latency == 1u;
    cfg->gta_hud_detail = cfg->gta_hud_detail == 1u;
    cfg->fg_hud_protect           = cfg->fg_hud_protect ? 1u : 0u;
    cfg->fg_antilag               = cfg->fg_antilag ? 1u : 0u;
    cfg->fg_auto_disable_oom      = cfg->fg_auto_disable_oom ? 1u : 0u;
    cfg->force_120hz              = cfg->force_120hz ? 1u : 0u;
    cfg->skip_original_upscaler   = cfg->skip_original_upscaler ? 1u : 0u;
    cfg->gpu_timestamps_enabled   = cfg->gpu_timestamps_enabled ? 1u : 0u;
    cfg->preserve_output_alpha    = cfg->preserve_output_alpha ? 1u : 0u;
    if (cfg->split_compare_pct > 99u) {
        cfg->split_compare_pct = 99u;
    }
    if (cfg->jitter_sign > (uint32_t)OPTI_JITTER_NEG_XY) {
        cfg->jitter_sign = (uint32_t)OPTI_JITTER_GAME;
    }
    cfg->mv_scale_x               = opti_clampf(cfg->mv_scale_x, -4.0f, 4.0f);
    cfg->mv_scale_y               = opti_clampf(cfg->mv_scale_y, -4.0f, 4.0f);
    cfg->depth_inverted           = cfg->depth_inverted ? 1u : 0u;
    cfg->mv_jittered              = cfg->mv_jittered ? 1u : 0u;
    cfg->mv_display_res           = cfg->mv_display_res ? 1u : 0u;
    if (cfg->exposure_mode > (uint32_t)OPTI_EXPOSURE_FIXED) {
        cfg->exposure_mode = (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH;
    }
    cfg->exposure_bias            = opti_clampf(cfg->exposure_bias, 0.05f, 16.0f);
    cfg->reactive_scale           = opti_clampf(cfg->reactive_scale, 0.0f, 2.0f);
    cfg->mip_lod_bias_offset      = opti_clampf(cfg->mip_lod_bias_offset, -4.0f, 4.0f);
    if (cfg->mem_diet_mode > (uint32_t)OPTI_MEM_DIET_OFF) {
        cfg->mem_diet_mode = (uint32_t)OPTI_MEM_DIET_AUTO;
    }
    cfg->rest_mode_auto_pause     = cfg->rest_mode_auto_pause ? 1u : 0u;
    cfg->auto_launch              = cfg->auto_launch ? 1u : 0u;
    cfg->oom_fallback_passthrough = cfg->oom_fallback_passthrough ? 1u : 0u;
    cfg->enable_game_patches      = cfg->enable_game_patches ? 1u : 0u;
    if (cfg->http_port < 1024u) {
        cfg->http_port = (uint16_t)OPTI_DEFAULT_HTTP_PORT;
    }
    cfg->http_lan_enabled = cfg->http_lan_enabled ? 1u : 0u;
    if (cfg->log_level > (uint8_t)OPTI_LOG_DEBUG) {
        cfg->log_level = (uint8_t)OPTI_LOG_INFO;
    }
    cfg->custom_backend_id[sizeof(cfg->custom_backend_id) - 1u] = '\0';
}

static inline const char *opti_upscaler_name(uint32_t type) {
    switch (type) {
        case OPTI_UPSCALER_OFF:        return "OFF";
        case OPTI_UPSCALER_FSR31:      return "FSR 3.1";
        case OPTI_UPSCALER_FSR31_SHARP: return "FSR 3.1.6 Sharp";
        case OPTI_UPSCALER_FSR4_FULL:   return "FSR 4";
        case OPTI_UPSCALER_PSSR:       return "PSSR";
        case OPTI_UPSCALER_CUSTOM_ML:  return "Custom ML";
        default:                       return "Unknown";
    }
}

static inline const char *opti_upscaler_id(uint32_t type) {
    switch (type) {
        case OPTI_UPSCALER_OFF:        return "off";
        case OPTI_UPSCALER_FSR31:      return "fsr31";
        case OPTI_UPSCALER_FSR31_SHARP: return "fsr31_sharp";
        case OPTI_UPSCALER_FSR4_FULL:  return "fsr4_full";
        case OPTI_UPSCALER_PSSR:       return "pssr";
        case OPTI_UPSCALER_CUSTOM_ML:  return "custom_ml";
        default:                       return "off";
    }
}

static inline const char *opti_quality_name(uint32_t preset) {
    switch (preset) {
        case OPTI_QUALITY_NATIVE_AA:     return "Native AA";
        case OPTI_QUALITY_ULTRA_QUALITY: return "Ultra Quality";
        case OPTI_QUALITY_QUALITY:       return "Quality";
        case OPTI_QUALITY_BALANCED:      return "Balanced";
        case OPTI_QUALITY_PERFORMANCE:   return "Performance";
        case OPTI_QUALITY_ULTRA_PERF:    return "Ultra Performance";
        case OPTI_QUALITY_CUSTOM_DRS:    return "Custom DRS";
        default:                         return "Quality";
    }
}

static inline float opti_quality_scale_ratio(uint32_t preset) {
    switch (preset) {
        case OPTI_QUALITY_NATIVE_AA:     return 1.0f;
        case OPTI_QUALITY_ULTRA_QUALITY: return 1.3f;
        case OPTI_QUALITY_QUALITY:       return 1.5f;
        case OPTI_QUALITY_BALANCED:      return 1.7f;
        case OPTI_QUALITY_PERFORMANCE:   return 2.0f;
        case OPTI_QUALITY_ULTRA_PERF:    return 3.0f;
        default:                         return 1.5f;
    }
}

static inline const char *opti_mem_diet_name(uint32_t mode) {
    switch (mode) {
        case OPTI_MEM_DIET_AUTO: return "auto";
        case OPTI_MEM_DIET_ON:   return "on";
        case OPTI_MEM_DIET_OFF:  return "off";
        default:                 return "auto";
    }
}

static inline const char *opti_console_model_name(uint32_t model) {
    switch (model) {
        case OPTI_CONSOLE_BASE: return "PS5 Base";
        case OPTI_CONSOLE_PRO:  return "PS5 Pro";
        default:                return "Unknown";
    }
}

static inline const char *opti_fg_mode_name(uint32_t mode) {
    switch (mode) {
        case OPTI_FG_OFF:    return "OFF";
        case OPTI_FG_FSR3:   return "FSR 3.1 FG";
        case OPTI_FG_MOTION: return "MOTION";
        case OPTI_FG_LSFG:   return "LSFG 4";
        default:             return "OFF";
    }
}

static inline const char *opti_fg_mode_id(uint32_t mode) {
    switch (mode) {
        case OPTI_FG_OFF:    return "off";
        case OPTI_FG_FSR3:   return "fsr3_fg";
        case OPTI_FG_MOTION: return "motion";
        case OPTI_FG_LSFG:   return "lsfg4";
        default:             return "off";
    }
}

static inline const char *opti_rest_state_name(uint32_t state) {
    switch (state) {
        case OPTI_POWER_RUNNING:     return "running";
        case OPTI_POWER_SUSPENDING:  return "suspending";
        case OPTI_POWER_SUSPENDED:   return "suspended";
        case OPTI_POWER_RESUMING:    return "resuming";
        case OPTI_POWER_UNSUPPORTED: return "unsupported";
        default:                     return "unknown";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* OPTI_CONFIG_H */
