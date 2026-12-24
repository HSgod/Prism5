/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Zero-dependency INI configuration persistence for /data/prism5/config.ini
 * and per-title overrides (/data/prism5/profiles/<TitleID>.override.ini).
 * Strictly validates TitleIDs, clamps all values via opti_config_clamp(), and
 * suppresses disk writes while the PS5 is entering/in Rest Mode.
 */

#include "core_internal.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int ascii_strcasecmp(const char *a, const char *b) {
    while (*a && *b) {
        const int ca = tolower((unsigned char)*a);
        const int cb = tolower((unsigned char)*b);
        if (ca != cb) {
            return ca - cb;
        }
        a++;
        b++;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static char *trim_inplace(char *s) {
    size_t len;
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    len = strlen(s);
    while (len > 0u && isspace((unsigned char)s[len - 1u])) {
        s[--len] = '\0';
    }
    return s;
}

static int parse_bool(const char *v, uint8_t *out) {
    if (!v || !out) {
        return -1;
    }
    if (ascii_strcasecmp(v, "1") == 0 || ascii_strcasecmp(v, "true") == 0 ||
        ascii_strcasecmp(v, "on") == 0 || ascii_strcasecmp(v, "yes") == 0) {
        *out = 1u;
        return 0;
    }
    if (ascii_strcasecmp(v, "0") == 0 || ascii_strcasecmp(v, "false") == 0 ||
        ascii_strcasecmp(v, "off") == 0 || ascii_strcasecmp(v, "no") == 0) {
        *out = 0u;
        return 0;
    }
    return -1;
}

static int parse_u32(const char *v, uint32_t *out) {
    char         *end = NULL;
    unsigned long n;
    if (!v || !*v || !out) {
        return -1;
    }
    errno = 0;
    n     = strtoul(v, &end, 0);
    if (errno != 0 || end == v || *end != '\0') {
        return -1;
    }
    *out = (uint32_t)n;
    return 0;
}

static int parse_f32(const char *v, float *out) {
    char *end = NULL;
    float f;
    if (!v || !*v || !out) {
        return -1;
    }
    errno = 0;
    f     = strtof(v, &end);
    if (errno != 0 || end == v || *end != '\0' || f != f) {
        return -1;
    }
    *out = f;
    return 0;
}

static uint32_t parse_upscaler(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "off") == 0) return (uint32_t)OPTI_UPSCALER_OFF;
    if (ascii_strcasecmp(v, "fsr31") == 0 || ascii_strcasecmp(v, "fsr3.1") == 0) return (uint32_t)OPTI_UPSCALER_FSR31;
    if (ascii_strcasecmp(v, "fsr31_sharp") == 0 || ascii_strcasecmp(v, "fsr31-sharp") == 0) return (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    if (ascii_strcasecmp(v, "fsr4_full") == 0 || ascii_strcasecmp(v, "fsr4") == 0) return (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    if (ascii_strcasecmp(v, "pssr") == 0) return (uint32_t)OPTI_UPSCALER_PSSR;
    if (ascii_strcasecmp(v, "custom_ml") == 0) return (uint32_t)OPTI_UPSCALER_CUSTOM_ML;
    if (parse_u32(v, &n) == 0 && n < (uint32_t)OPTI_UPSCALER_COUNT) return n;
    return fallback;
}

static uint32_t parse_quality(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "native_aa") == 0 || ascii_strcasecmp(v, "native") == 0) return (uint32_t)OPTI_QUALITY_NATIVE_AA;
    if (ascii_strcasecmp(v, "ultra_quality") == 0) return (uint32_t)OPTI_QUALITY_ULTRA_QUALITY;
    if (ascii_strcasecmp(v, "quality") == 0) return (uint32_t)OPTI_QUALITY_QUALITY;
    if (ascii_strcasecmp(v, "balanced") == 0) return (uint32_t)OPTI_QUALITY_BALANCED;
    if (ascii_strcasecmp(v, "performance") == 0) return (uint32_t)OPTI_QUALITY_PERFORMANCE;
    if (ascii_strcasecmp(v, "ultra_perf") == 0 || ascii_strcasecmp(v, "ultra_performance") == 0) return (uint32_t)OPTI_QUALITY_ULTRA_PERF;
    if (ascii_strcasecmp(v, "custom_drs") == 0 || ascii_strcasecmp(v, "custom") == 0) return (uint32_t)OPTI_QUALITY_CUSTOM_DRS;
    if (parse_u32(v, &n) == 0 && n < (uint32_t)OPTI_QUALITY_COUNT) return n;
    return fallback;
}

static uint32_t parse_fg_mode(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "off") == 0) return (uint32_t)OPTI_FG_OFF;
    if (ascii_strcasecmp(v, "fsr3_fg") == 0 || ascii_strcasecmp(v, "fsr3") == 0) return (uint32_t)OPTI_FG_FSR3;
    if (ascii_strcasecmp(v, "motion") == 0) return (uint32_t)OPTI_FG_MOTION;
    if (ascii_strcasecmp(v, "lsfg4") == 0 || ascii_strcasecmp(v, "lsfg") == 0) return (uint32_t)OPTI_FG_LSFG;
    if (parse_u32(v, &n) == 0 && n < (uint32_t)OPTI_FG_COUNT) return n;
    return fallback;
}

static uint32_t parse_mem_diet(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "auto") == 0) return (uint32_t)OPTI_MEM_DIET_AUTO;
    if (ascii_strcasecmp(v, "on") == 0 || ascii_strcasecmp(v, "true") == 0) return (uint32_t)OPTI_MEM_DIET_ON;
    if (ascii_strcasecmp(v, "off") == 0 || ascii_strcasecmp(v, "false") == 0) return (uint32_t)OPTI_MEM_DIET_OFF;
    if (parse_u32(v, &n) == 0 && n <= (uint32_t)OPTI_MEM_DIET_OFF) return n;
    return fallback;
}

static uint32_t parse_jitter_sign(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "game") == 0) return (uint32_t)OPTI_JITTER_GAME;
    if (ascii_strcasecmp(v, "neg_x") == 0) return (uint32_t)OPTI_JITTER_NEG_X;
    if (ascii_strcasecmp(v, "neg_y") == 0) return (uint32_t)OPTI_JITTER_NEG_Y;
    if (ascii_strcasecmp(v, "neg_xy") == 0) return (uint32_t)OPTI_JITTER_NEG_XY;
    if (parse_u32(v, &n) == 0 && n <= (uint32_t)OPTI_JITTER_NEG_XY) return n;
    return fallback;
}

static uint32_t parse_exposure_mode(const char *v, uint32_t fallback) {
    uint32_t n;
    if (ascii_strcasecmp(v, "auto_smooth") == 0 || ascii_strcasecmp(v, "smooth") == 0) return (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH;
    if (ascii_strcasecmp(v, "auto_step") == 0 || ascii_strcasecmp(v, "step") == 0) return (uint32_t)OPTI_EXPOSURE_AUTO_STEP;
    if (ascii_strcasecmp(v, "game") == 0) return (uint32_t)OPTI_EXPOSURE_GAME;
    if (ascii_strcasecmp(v, "fixed") == 0) return (uint32_t)OPTI_EXPOSURE_FIXED;
    if (parse_u32(v, &n) == 0 && n <= (uint32_t)OPTI_EXPOSURE_FIXED) return n;
    return fallback;
}

static void apply_kv(OptiConfig *cfg, const char *key, const char *val) {
    uint32_t u32 = 0u;
    uint8_t  b8  = 0u;
    float    f32 = 0.0f;

    if (ascii_strcasecmp(key, "upscaler") == 0) {
        cfg->upscaler = parse_upscaler(val, cfg->upscaler);
    } else if (ascii_strcasecmp(key, "quality_preset") == 0) {
        cfg->quality_preset = parse_quality(val, cfg->quality_preset);
    } else if (ascii_strcasecmp(key, "output_width") == 0 && parse_u32(val, &u32) == 0) {
        cfg->output_width = u32;
    } else if (ascii_strcasecmp(key, "output_height") == 0 && parse_u32(val, &u32) == 0) {
        cfg->output_height = u32;
    } else if (ascii_strcasecmp(key, "drs_min_pct") == 0 && parse_f32(val, &f32) == 0) {
        cfg->drs_min_pct = f32;
    } else if (ascii_strcasecmp(key, "drs_max_pct") == 0 && parse_f32(val, &f32) == 0) {
        cfg->drs_max_pct = f32;
    } else if (ascii_strcasecmp(key, "render_scale_pct") == 0 && parse_f32(val, &f32) == 0) {
        cfg->render_scale_pct = f32;
    } else if (ascii_strcasecmp(key, "drs_override_enabled") == 0 && parse_bool(val, &b8) == 0) {
        cfg->drs_override_enabled = b8;
    } else if (ascii_strcasecmp(key, "rcas_enabled") == 0 && parse_bool(val, &b8) == 0) {
        cfg->rcas_enabled = b8;
    } else if (ascii_strcasecmp(key, "color_grade_enabled") == 0 && parse_bool(val, &b8) == 0) {
        cfg->color_grade_enabled = b8;
    } else if (ascii_strcasecmp(key, "rcas_sharpness") == 0 && parse_f32(val, &f32) == 0) {
        cfg->rcas_sharpness = f32;
    } else if (ascii_strcasecmp(key, "contrast") == 0 && parse_f32(val, &f32) == 0) {
        cfg->contrast = f32;
    } else if (ascii_strcasecmp(key, "saturation") == 0 && parse_f32(val, &f32) == 0) {
        cfg->saturation = f32;
    } else if (ascii_strcasecmp(key, "split_compare_pct") == 0) {
        if (val[0] == '-') {
            cfg->split_compare_pct = 0u;
        } else if (parse_u32(val, &u32) == 0) {
            cfg->split_compare_pct = (uint8_t)(u32 > 99u ? 99u : u32);
        }
    } else if (ascii_strcasecmp(key, "fg_mode") == 0) {
        cfg->fg_mode = parse_fg_mode(val, cfg->fg_mode);
    } else if (ascii_strcasecmp(key, "fg_multiplier") == 0 && parse_u32(val, &u32) == 0) {
        cfg->fg_multiplier = u32;
    } else if (ascii_strcasecmp(key, "fg_hud_protect") == 0 && parse_bool(val, &b8) == 0) {
        cfg->fg_hud_protect = b8;
    } else if (ascii_strcasecmp(key, "fg_antilag") == 0 && parse_bool(val, &b8) == 0) {
        cfg->fg_antilag = b8;
    } else if (ascii_strcasecmp(key, "gta_hud_detail") == 0 && parse_bool(val, &b8) == 0) {
        cfg->gta_hud_detail = b8;
    } else if (ascii_strcasecmp(key, "reconstruct_1800") == 0 && parse_bool(val, &b8) == 0) {
        cfg->reconstruct_1800 = b8;
    } else if (ascii_strcasecmp(key, "adaptive_fg") == 0 && parse_bool(val, &b8) == 0) {
        cfg->adaptive_fg = b8;
    } else if (ascii_strcasecmp(key, "fsr_int8_optimized") == 0 && parse_bool(val, &b8) == 0) {
        cfg->fsr_int8_optimized = b8;
    } else if (ascii_strcasecmp(key, "fg_low_latency") == 0 && parse_bool(val, &b8) == 0) {
        cfg->fg_low_latency = b8;
    } else if (ascii_strcasecmp(key, "gta_low_latency") == 0 && parse_bool(val, &b8) == 0) {
        cfg->gta_low_latency = b8;
    } else if (ascii_strcasecmp(key, "fg_auto_disable_oom") == 0 && parse_bool(val, &b8) == 0) {
        cfg->fg_auto_disable_oom = b8;
    } else if (ascii_strcasecmp(key, "force_120hz") == 0 && parse_bool(val, &b8) == 0) {
        cfg->force_120hz = b8;
    } else if (ascii_strcasecmp(key, "skip_original_upscaler") == 0 && parse_bool(val, &b8) == 0) {
        cfg->skip_original_upscaler = b8;
    } else if (ascii_strcasecmp(key, "gpu_timestamps_enabled") == 0 && parse_bool(val, &b8) == 0) {
        cfg->gpu_timestamps_enabled = b8;
    } else if (ascii_strcasecmp(key, "preserve_output_alpha") == 0 && parse_bool(val, &b8) == 0) {
        cfg->preserve_output_alpha = b8;
    } else if (ascii_strcasecmp(key, "jitter_sign") == 0) {
        cfg->jitter_sign = parse_jitter_sign(val, cfg->jitter_sign);
    } else if (ascii_strcasecmp(key, "mv_scale_x") == 0 && parse_f32(val, &f32) == 0) {
        cfg->mv_scale_x = f32;
    } else if (ascii_strcasecmp(key, "mv_scale_y") == 0 && parse_f32(val, &f32) == 0) {
        cfg->mv_scale_y = f32;
    } else if (ascii_strcasecmp(key, "depth_inverted") == 0 && parse_bool(val, &b8) == 0) {
        cfg->depth_inverted = b8;
    } else if (ascii_strcasecmp(key, "mv_jittered") == 0 && parse_bool(val, &b8) == 0) {
        cfg->mv_jittered = b8;
    } else if (ascii_strcasecmp(key, "mv_display_res") == 0 && parse_bool(val, &b8) == 0) {
        cfg->mv_display_res = b8;
    } else if (ascii_strcasecmp(key, "exposure_mode") == 0) {
        cfg->exposure_mode = parse_exposure_mode(val, cfg->exposure_mode);
    } else if (ascii_strcasecmp(key, "exposure_bias") == 0 && parse_f32(val, &f32) == 0) {
        cfg->exposure_bias = f32;
    } else if (ascii_strcasecmp(key, "reactive_scale") == 0 && parse_f32(val, &f32) == 0) {
        cfg->reactive_scale = f32;
    } else if (ascii_strcasecmp(key, "mip_lod_bias_offset") == 0 && parse_f32(val, &f32) == 0) {
        cfg->mip_lod_bias_offset = f32;
    } else if (ascii_strcasecmp(key, "mem_diet_mode") == 0) {
        cfg->mem_diet_mode = parse_mem_diet(val, cfg->mem_diet_mode);
    } else if (ascii_strcasecmp(key, "rest_mode_auto_pause") == 0 && parse_bool(val, &b8) == 0) {
        cfg->rest_mode_auto_pause = b8;
    } else if (ascii_strcasecmp(key, "auto_launch") == 0 && parse_bool(val, &b8) == 0) {
        cfg->auto_launch = b8;
    } else if (ascii_strcasecmp(key, "oom_fallback_passthrough") == 0 && parse_bool(val, &b8) == 0) {
        cfg->oom_fallback_passthrough = b8;
    } else if (ascii_strcasecmp(key, "enable_game_patches") == 0 && parse_bool(val, &b8) == 0) {
        cfg->enable_game_patches = b8;
    } else if (ascii_strcasecmp(key, "http_port") == 0 && parse_u32(val, &u32) == 0) {
        if (u32 > 65535u) {
            u32 = 65535u;
        }
        cfg->http_port = (uint16_t)u32;
    } else if (ascii_strcasecmp(key, "http_lan_enabled") == 0 && parse_bool(val, &b8) == 0) {
        cfg->http_lan_enabled = b8;
    } else if (ascii_strcasecmp(key, "log_level") == 0 && parse_u32(val, &u32) == 0) {
        cfg->log_level = (uint8_t)u32;
    } else if (ascii_strcasecmp(key, "custom_backend_id") == 0) {
        memset(cfg->custom_backend_id, 0, sizeof(cfg->custom_backend_id));
        strncpy(cfg->custom_backend_id, val, sizeof(cfg->custom_backend_id) - 1u);
    }
}

int opti_config_parse_ini(const char *text, size_t len, OptiConfig *cfg_in_out) {
    size_t pos = 0u;
    if (!text || !cfg_in_out) {
        return -1;
    }
    /* Strip UTF-8 BOM if present */
    if (len >= 3u && (unsigned char)text[0] == 0xEFu &&
        (unsigned char)text[1] == 0xBBu && (unsigned char)text[2] == 0xBFu) {
        pos = 3u;
    }
    while (pos < len) {
        char   line[512];
        size_t start = pos;
        size_t n;
        char  *s;
        char  *eq;
        while (pos < len && text[pos] != '\n' && text[pos] != '\r') {
            pos++;
        }
        n = pos - start;
        while (pos < len && (text[pos] == '\n' || text[pos] == '\r')) {
            pos++;
        }
        if (n >= sizeof(line)) {
            n = sizeof(line) - 1u;
        }
        memcpy(line, text + start, n);
        line[n] = '\0';
        s       = trim_inplace(line);
        if (!*s || *s == '#' || *s == ';' || *s == '[') {
            continue;
        }
        eq = strchr(s, '=');
        if (!eq) {
            continue;
        }
        *eq = '\0';
        {
            char *k = trim_inplace(s);
            char *v = trim_inplace(eq + 1);
            /* Strip inline comment after value */
            char *cm = strpbrk(v, "#;");
            if (cm) {
                *cm = '\0';
                v   = trim_inplace(v);
            }
            if (*k) {
                apply_kv(cfg_in_out, k, v);
            }
        }
    }
    opti_config_clamp(cfg_in_out);
    return 0;
}

static const char *quality_id(uint32_t preset) {
    switch (preset) {
        case OPTI_QUALITY_NATIVE_AA:     return "native_aa";
        case OPTI_QUALITY_ULTRA_QUALITY: return "ultra_quality";
        case OPTI_QUALITY_QUALITY:       return "quality";
        case OPTI_QUALITY_BALANCED:      return "balanced";
        case OPTI_QUALITY_PERFORMANCE:   return "performance";
        case OPTI_QUALITY_ULTRA_PERF:    return "ultra_perf";
        case OPTI_QUALITY_CUSTOM_DRS:    return "custom_drs";
        default:                         return "quality";
    }
}

static const char *jitter_id(uint32_t j) {
    switch (j) {
        case OPTI_JITTER_NEG_X:  return "neg_x";
        case OPTI_JITTER_NEG_Y:  return "neg_y";
        case OPTI_JITTER_NEG_XY: return "neg_xy";
        default:                 return "game";
    }
}

static const char *exposure_id(uint32_t e) {
    switch (e) {
        case OPTI_EXPOSURE_AUTO_STEP: return "auto_step";
        case OPTI_EXPOSURE_GAME:      return "game";
        case OPTI_EXPOSURE_FIXED:     return "fixed";
        default:                      return "auto_smooth";
    }
}

int opti_config_serialize_ini(const OptiConfig *cfg, char *buf, size_t buf_cap) {
    int n;
    if (!cfg || !buf || buf_cap < 64u) {
        return -1;
    }
    n = snprintf(buf, buf_cap,
                 "# Prism5 configuration (%s)\n"
                 "[upscaler]\n"
                 "upscaler = %s\n"
                 "quality_preset = %s\n"
                 "output_width = %u\n"
                 "output_height = %u\n"
                 "drs_min_pct = %.2f\n"
                 "drs_max_pct = %.2f\n"
                 "render_scale_pct = %.2f\n"
                 "drs_override_enabled = %u\n"
                 "custom_backend_id = %s\n"
                 "\n"
                 "[post]\n"
                 "rcas_enabled = %u\n"
                 "rcas_sharpness = %.3f\n"
                 "color_grade_enabled = %u\n"
                 "contrast = %.3f\n"
                 "saturation = %.3f\n"
                 "split_compare_pct = %u\n"
                 "\n"
                 "[framegen]\n"
                 "fg_mode = %s\n"
                 "fg_multiplier = %u\n"
                 "fg_hud_protect = %u\n"
                 "fg_antilag = %u\n"
                 "gta_hud_detail = %u\n"
                 "reconstruct_1800 = %u\n"
                 "adaptive_fg = %u\n"
                 "fsr_int8_optimized = %u\n"
                 "fg_low_latency = %u\n"
                 "gta_low_latency = %u\n"
                 "fg_auto_disable_oom = %u\n"
                 "force_120hz = %u\n"
                 "\n"
                 "[gpu]\n"
                 "skip_original_upscaler = %u\n"
                 "gpu_timestamps_enabled = %u\n"
                 "preserve_output_alpha = %u\n"
                 "\n"
                 "[calibration]\n"
                 "jitter_sign = %s\n"
                 "mv_scale_x = %.4f\n"
                 "mv_scale_y = %.4f\n"
                 "depth_inverted = %u\n"
                 "mv_jittered = %u\n"
                 "mv_display_res = %u\n"
                 "exposure_mode = %s\n"
                 "exposure_bias = %.3f\n"
                 "reactive_scale = %.3f\n"
                 "mip_lod_bias_offset = %.3f\n"
                 "\n"
                 "[stability]\n"
                 "mem_diet_mode = %s\n"
                 "rest_mode_auto_pause = %u\n"
                 "auto_launch = %u\n"
                 "oom_fallback_passthrough = %u\n"
                 "enable_game_patches = %u\n"
                 "\n"
                 "[daemon]\n"
                 "http_port = %u\n"
                 "http_lan_enabled = %u\n"
                 "log_level = %u\n",
                 OPTI_VERSION_STR,
                 opti_upscaler_id(cfg->upscaler),
                 quality_id(cfg->quality_preset),
                 cfg->output_width,
                 cfg->output_height,
                 (double)cfg->drs_min_pct,
                 (double)cfg->drs_max_pct,
                 (double)cfg->render_scale_pct,
                 (unsigned)cfg->drs_override_enabled,
                 cfg->custom_backend_id,
                 (unsigned)cfg->rcas_enabled,
                 (double)cfg->rcas_sharpness,
                 (unsigned)cfg->color_grade_enabled,
                 (double)cfg->contrast,
                 (double)cfg->saturation,
                 (unsigned)cfg->split_compare_pct,
                 opti_fg_mode_id(cfg->fg_mode),
                 cfg->fg_multiplier,
                 (unsigned)cfg->fg_hud_protect,
                 (unsigned)cfg->fg_antilag,
                 (unsigned)cfg->gta_hud_detail,
                 (unsigned)cfg->reconstruct_1800,
                 (unsigned)cfg->adaptive_fg,
                 (unsigned)cfg->fsr_int8_optimized,
                 (unsigned)cfg->fg_low_latency,
                 (unsigned)cfg->gta_low_latency,
                 (unsigned)cfg->fg_auto_disable_oom,
                 (unsigned)cfg->force_120hz,
                 (unsigned)cfg->skip_original_upscaler,
                 (unsigned)cfg->gpu_timestamps_enabled,
                 (unsigned)cfg->preserve_output_alpha,
                 jitter_id(cfg->jitter_sign),
                 (double)cfg->mv_scale_x,
                 (double)cfg->mv_scale_y,
                 (unsigned)cfg->depth_inverted,
                 (unsigned)cfg->mv_jittered,
                 (unsigned)cfg->mv_display_res,
                 exposure_id(cfg->exposure_mode),
                 (double)cfg->exposure_bias,
                 (double)cfg->reactive_scale,
                 (double)cfg->mip_lod_bias_offset,
                 opti_mem_diet_name(cfg->mem_diet_mode),
                 (unsigned)cfg->rest_mode_auto_pause,
                 (unsigned)cfg->auto_launch,
                 (unsigned)cfg->oom_fallback_passthrough,
                 (unsigned)cfg->enable_game_patches,
                 (unsigned)cfg->http_port,
                 (unsigned)cfg->http_lan_enabled,
                 (unsigned)cfg->log_level);
    if (n < 0 || (size_t)n >= buf_cap) {
        return -1;
    }
    return n;
}

int opti_core_mkdir_p(const char *path) {
    char   tmp[512];
    size_t len;
    size_t i;
    if (!path || !*path) {
        return -1;
    }
    len = strlen(path);
    if (len >= sizeof(tmp)) {
        return -1;
    }
    memcpy(tmp, path, len + 1u);
    for (i = 1u; i < len; ++i) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0777) == 0 || (errno == EEXIST && i > 5u)) {
                (void)chmod(tmp, 0777);
            }
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0777) != 0 && errno != EEXIST) {
        return -1;
    }
    /* Explicit chmod ignores root daemon umask so non-root game UID can traverse/read */
    (void)chmod(tmp, 0777);
    return 0;
}

static int ensure_parent_dir(const char *file_path) {
    char        dir[512];
    const char *slash = strrchr(file_path, '/');
    size_t      len;
    if (!slash || slash == file_path) {
        return 0;
    }
    len = (size_t)(slash - file_path);
    if (len >= sizeof(dir)) {
        return -1;
    }
    memcpy(dir, file_path, len);
    dir[len] = '\0';
    return opti_core_mkdir_p(dir);
}

int opti_config_load_file(const char *path, OptiConfig *cfg_in_out) {
    FILE  *f;
    char  *buf;
    int    rc;
    size_t n;
    if (!path || !cfg_in_out) {
        return -1;
    }
    f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    buf = malloc(16384u);
    if (!buf) {
        fclose(f);
        return -1;
    }
    n = fread(buf, 1u, 16384u, f);
    rc = (n == 0u || n == 16384u || ferror(f)) ? -1 : 0;
    if (fclose(f) != 0) rc = -1;
    if (rc == 0) rc = opti_config_parse_ini(buf, n, cfg_in_out);
    free(buf);
    return rc;
}

int opti_config_save_file(const char *path, const OptiConfig *cfg, int allow_disk_io) {
    char       buf[4096];
    char       tmp_path[560];
    int        len;
    int        saved_errno;
    FILE      *f;
    OptiConfig clean;

    if (!path || !cfg) {
        return -1;
    }
    if (!allow_disk_io) {
        return -2; /* Suppressed safely during PS5 rest-mode suspend */
    }
    clean = *cfg;
    opti_config_clamp(&clean);
    len = opti_config_serialize_ini(&clean, buf, sizeof(buf));
    if (len <= 0) {
        return -1;
    }
    (void)ensure_parent_dir(path);
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    f = fopen(tmp_path, "wb");
    if (!f) return -1;
    saved_errno = 0;
    if (fwrite(buf, 1u, (size_t)len, f) != (size_t)len) {
        saved_errno = errno ? errno : EIO;
    }
    if (fclose(f) != 0 && !saved_errno) saved_errno = errno ? errno : EIO;
    if (!saved_errno) {
        (void)chmod(tmp_path, 0666);
        if (rename(tmp_path, path) == 0) return 0;
        saved_errno = errno;
    }
    (void)remove(tmp_path);
    errno = saved_errno;
    return -1;
}

static int safe_title_id_local(const char *title_id) {
    size_t i;
    size_t len;
    if (!title_id || !*title_id) {
        return 0;
    }
    len = strlen(title_id);
    if (len < 3u || len > 15u) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)title_id[i];
        if (!isalnum(c) && c != '_' && c != '-') {
            return 0;
        }
    }
    return 1;
}

int opti_config_load_title_override(const char *profiles_dir,
                                    const char *title_id,
                                    OptiConfig *cfg_in_out) {
    char path[512];
    if (!profiles_dir || !safe_title_id_local(title_id) || !cfg_in_out) {
        return -1;
    }
    if (snprintf(path, sizeof(path), "%s/%s.override.ini", profiles_dir, title_id) >= (int)sizeof(path)) {
        return -1;
    }
    return opti_config_load_file(path, cfg_in_out);
}

int opti_config_load_title_override_if_newer(const char *profiles_dir,
                                             const char *title_id,
                                             const char *global_config_path,
                                             OptiConfig *cfg_in_out) {
    char        path[512];
    struct stat st_ov;
    struct stat st_gl;
    if (!profiles_dir || !safe_title_id_local(title_id) || !cfg_in_out) {
        return -1;
    }
    if (snprintf(path, sizeof(path), "%s/%s.override.ini", profiles_dir, title_id) >= (int)sizeof(path)) {
        return -1;
    }
    if (stat(path, &st_ov) != 0) {
        return -1;
    }
    if (global_config_path && global_config_path[0] != '\0' &&
        stat(global_config_path, &st_gl) == 0 &&
        st_gl.st_mtime > st_ov.st_mtime) {
        return 1; /* Stale per-title override skipped in favor of newer global config.ini */
    }
    return opti_config_load_file(path, cfg_in_out);
}

int opti_config_save_title_override(const char       *profiles_dir,
                                    const char       *title_id,
                                    const OptiConfig *cfg,
                                    int               allow_disk_io) {
    char path[512];
    if (!profiles_dir || !safe_title_id_local(title_id) || !cfg) {
        return -1;
    }
    if (snprintf(path, sizeof(path), "%s/%s.override.ini", profiles_dir, title_id) >= (int)sizeof(path)) {
        return -1;
    }
    return opti_config_save_file(path, cfg, allow_disk_io);
}

void opti_config_apply_profile_defaults(OptiConfig *cfg, const OptiProfile *prof) {
    if (!cfg || !prof || prof->is_wildcard) {
        return;
    }
    cfg->jitter_sign    = prof->default_jitter_sign;
    cfg->depth_inverted = prof->default_depth_inverted ? 1u : 0u;
    if (prof->default_mv_scale_x != 0.0f) {
        cfg->mv_scale_x = prof->default_mv_scale_x;
    }
    if (prof->default_mv_scale_y != 0.0f) {
        cfg->mv_scale_y = prof->default_mv_scale_y;
    }
    opti_config_clamp(cfg);
}
