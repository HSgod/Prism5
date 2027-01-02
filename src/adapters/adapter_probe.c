/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Read-Only DCB / PM4 Auto-Probe, Live sceAgcDriverSubmitDcb GOT Hook,
 * XOM-Safe Engine & Native Upscaler Fingerprinter, and GFX10 T# Discovery.
 *
 * Performs strictly non-destructive PM4 packet inspection, per-dispatch
 * upscaler cluster classification (including UE5 R16G16_UNORM / RGBA16_UNORM
 * EncodeVelocityToTexture motion vectors and verified PS5 RDNA2 IMG_FORMAT
 * codes), shader user-data table scanning (gated by opti_mem_is_readable /
 * sceKernelQueryMemoryProtection), lock-free live frame/DCB capture,
 * OptiAutoDiag telemetry reporting, and ready-to-save .ini profile generation.
 *
 * PM4 Type-2/Type-3 packet decoding and GFX10 T# descriptor table discovery
 * methodology adapted from ps5-vicefx/native/m3b3/dcbprobe.inc (GPL-3.0).
 */

#include <ctype.h>
#include <sched.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "opti_ipc.h"
#include "adapter_internal.h"
#include "adapters/hfw07_submit.h"

/* =========================================================================
 * PM4 & GFX10 Format Constants
 * ========================================================================= */
#define OPTI_PM4_NOP1               0xFFFF1000u
#define OPTI_PM4_OP_DISPATCH_DIR    0x15u
#define OPTI_PM4_OP_DISPATCH_IND    0x16u
#define OPTI_PM4_OP_SET_PREDICATION 0x20u
#define OPTI_PM4_OP_COND_EXEC       0x22u
#define OPTI_PM4_OP_PRED_EXEC       0x23u
#define OPTI_PM4_OP_INDIRECT_BUF0   0x33u
#define OPTI_PM4_OP_INDIRECT_BUF1   0x3Fu
#define OPTI_PM4_OP_LOAD_SH_TBL     0x63u
#define OPTI_PM4_OP_LOAD_CX_TBL     0x64u
#define OPTI_PM4_OP_SET_CTX_REG     0x69u
#define OPTI_PM4_OP_SET_SH_REG      0x76u
#define OPTI_PM4_OP_SET_SH_REG_OFF  0x77u
#define OPTI_PM4_OP_SET_SH_REG_IDX  0x9Bu
#define OPTI_PM4_OP_LOAD_REG_IND    0x9Fu

#define OPTI_SH_PS_UD_START         0x000Cu
#define OPTI_SH_PS_UD_END           0x002Cu /* 32 SGPRs */
#define OPTI_SH_CS_PGM_LO           0x020Cu
#define OPTI_SH_CS_PGM_HI           0x020Du
#define OPTI_SH_CS_UD_START         0x0240u
#define OPTI_SH_CS_UD_COUNT         16u
#define OPTI_CX_CB_TARGET_MASK      0x008Eu
#define OPTI_CX_CB_COLOR0_INFO      0x031Cu
#define OPTI_CX_CB_COLOR0_ATTRIB2   0x03B0u

#define OPTI_PROBE_MAX_DEPTH        12
#define OPTI_PROBE_LIVE_MAX_DEPTH   8
#define OPTI_PROBE_SEEN_SLOTS       4096u
#define OPTI_PROBE_SEEN_DIRTY_CAP   512u
#define OPTI_PROBE_TABLE_SCAN_BYTES 4096u
#define OPTI_PROBE_SUB_TABLE_SCAN_BYTES 1024u
#define OPTI_PROBE_MAX_NESTED_SRT   24u
#define OPTI_PROBE_PS_DIAG_TBL_CAP  16u
#define OPTI_PROBE_PS_TABLE_SCAN_BYTES 2048u
#define OPTI_PROBE_PS_MAX_NESTED_SRT 8u
#define OPTI_PROBE_PS_DRAW_SCAN_CAP 32u
#define OPTI_PROBE_PS_DRAW_FB_CAP   8u
#define OPTI_PROBE_DISP_CAND_CAP    96u
#define OPTI_PROBE_DISP_CB_CAP      24u
#define OPTI_PROBE_CB_SCAN_MAX      7936u /* Two overlapped 4096 B chunks (0..4096, 3840..7936) */
#define OPTI_PROBE_NONSTD_DIAG_CAP  128u
#define OPTI_PROBE_IND_DIAG_CAP     128u
#define OPTI_PROBE_MAX_TABLE_BYTES  (16u * 1024u)
#define OPTI_PROBE_MAX_IB_WORDS     (256u * 1024u)
#define OPTI_PROBE_LIVE_PM4_CAP     2048u
#define OPTI_PROBE_LIVE_WALK_CAP    196608u
#define OPTI_PROBE_LIVE_WALK_WORDS_MAX 786432u
#define OPTI_PROBE_BG_WALK_WORDS_MAX   262144u
#define OPTI_PROBE_FAST_WALK_WORDS_MAX 262144u
#define OPTI_PROBE_LIVE_TBL_BUDGET  2048u
#define OPTI_PROBE_BG_TBL_BUDGET    1024u
#define OPTI_PROBE_FAST_TBL_BUDGET  256u
#define OPTI_PROBE_LIVE_IB_BUDGET   512u
#define OPTI_PROBE_BG_IB_BUDGET     512u
#define OPTI_PROBE_FAST_IB_BUDGET   512u
#define OPTI_PROBE_LARGE_WC_MIN        256u
#define OPTI_PROBE_LOCK_STREAK_REQ     3u
#define OPTI_PROBE_LOCK_SITES          4u
#define OPTI_PROBE_LOCK_PGM_SLOTS      4u
#define OPTI_PROBE_INH_FB_SCAN_CAP     12u
#define OPTI_PROBE_DISCOVERY_MISS_MAX  96u
#define OPTI_PROBE_UNLOCK_MISS_MAX     256u
#define OPTI_PROBE_MAX_IB1_CHAIN_HOPS   512u
#define OPTI_PROBE_MAX_IB2_CHAIN_HOPS   8u
#define OPTI_PROBE_SPLIT_MAX_SEGS       524u
#define OPTI_PROBE_SPLIT_MAX_BATCH      588u
#define OPTI_PROBE_SPLIT_SUBMIT_CHUNK   128u
#define OPTI_PROBE_FG_APPEND_MAX_BATCH  65u
#define OPTI_PROBE_COALESCE_MAX_CHAINS  32u

static int opti_probe_fsr_requested(void);
static int opti_probe_sh2_array_out(void);

/*
 * GFX10 / PS5 RDNA2 IMG_FORMAT codes:
 * Includes BOTH hardware-verified PS5 silicon codes (ps5vk_image.c) AND
 * standard Mesa/GFX10 codes so both live PS5 titles (incl. UE5 TSR) and
 * existing synthetic unit tests classify identically.
 */
#define OPTI_GFX10_FMT_8_UNORM               1u   /* 0x01: reactive / mask */
#define OPTI_GFX10_FMT_8_SNORM               2u   /* 0x02: signed 8-bit mask */
#define OPTI_GFX10_FMT_PS5_16_UNORM          7u   /* 0x07: PS5 D16_UNORM */
#define OPTI_GFX10_FMT_16_UNORM              17u  /* 0x11: 16-bit depth/mask */
#define OPTI_GFX10_FMT_PS5_32_FLOAT          22u  /* 0x16: PS5 D32_FLOAT / R32F depth */
#define OPTI_GFX10_FMT_PS5_16_16_UNORM       23u  /* 0x17: PS5 UE5 R16G16_UNORM velocity */
#define OPTI_GFX10_FMT_PS5_16_16_SNORM       24u  /* 0x18: PS5 RG16_SNORM MV */
#define OPTI_GFX10_FMT_PS5_16_16_FLOAT       29u  /* 0x1d: PS5 RG16F MV */
#define OPTI_GFX10_FMT_16_16_UNORM           31u  /* 0x1f: GFX10 R16G16_UNORM UE5 velocity */
#define OPTI_GFX10_FMT_16_16_SNORM           32u  /* 0x20: 2D RG16_SNORM MV */
#define OPTI_GFX10_FMT_16_16_FLOAT           34u  /* 0x22: 2D RG16F MV */
#define OPTI_GFX10_FMT_PS5_10_11_11_FLOAT    36u  /* 0x24: PS5 B10G11R11_UFLOAT HDR color */
#define OPTI_GFX10_FMT_32_FLOAT              39u  /* 0x27: D32_FLOAT / R32F depth */
#define OPTI_GFX10_FMT_32_8_24               40u  /* 0x28: D32_S8 depth */
#define OPTI_GFX10_FMT_8_24                  41u  /* 0x29: D24_S8 depth */
#define OPTI_GFX10_FMT_10_11_11_FLOAT        44u  /* 0x2c: HDR color */
#define OPTI_GFX10_FMT_11_11_10_FLOAT        45u  /* 0x2d: HDR R11G11B10F color */
#define OPTI_GFX10_FMT_2_10_10_10_UNORM      50u  /* 0x32: HDR10 color/output */
#define OPTI_GFX10_FMT_8_8_8_8_UNORM         56u  /* 0x38: SDR UI / scanout */
#define OPTI_GFX10_FMT_8_8_8_8_SRGB          62u  /* 0x3e: SDR sRGB UI / scanout */
#define OPTI_GFX10_FMT_32_32_FLOAT           64u  /* 0x40: RG32F MV */
#define OPTI_GFX10_FMT_16_16_16_16_UNORM     65u  /* 0x41: PS5 RGBA16_UNORM UE5 4-ch velocity */
#define OPTI_GFX10_FMT_16_16_16_16_SNORM     66u  /* 0x42: PS5 RGBA16_SNORM */
#define OPTI_GFX10_FMT_PS5_16_16_16_16_FLOAT 71u  /* 0x47: PS5 RGBA16F HDR color/output */
#define OPTI_GFX10_FMT_16_16_16_16_FLOAT     75u  /* 0x4b: RGBA16F HDR color/output */
#define OPTI_GFX10_FMT_PS5_8_8_8_8_SRGB      130u /* 0x82: PS5 sRGB UI / scanout */
#define OPTI_GFX10_FMT_PS5_5_9_9_9_FLOAT     132u /* 0x84: PS5 E5B9G9R9_UFLOAT HDR color */
#define OPTI_GFX10_FMT_PS5_8_24              141u /* 0x8d: PS5 D24_S8 depth */

static int opti_probe_f32_finite(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

static float opti_probe_f32_abs(float x) {
    return (x < 0.0f) ? -x : x;
}

static int opti_probe_f32_near_int(float x, uint32_t lo, uint32_t hi, uint32_t *out_i) {
    uint32_t iv;
    float    diff;
    if (!opti_probe_f32_finite(x) || x < (float)lo - 0.02f || x > (float)hi + 0.02f) {
        return 0;
    }
    iv   = (uint32_t)(x + 0.5f);
    diff = opti_probe_f32_abs(x - (float)iv);
    if (iv < lo || iv > hi || diff > 0.02f) {
        return 0;
    }
    if (out_i) {
        *out_i = iv;
    }
    return 1;
}

static int opti_probe_f32_is_inv(float inv, uint32_t dim) {
    float prod;
    if (dim == 0u || !opti_probe_f32_finite(inv) || inv <= 0.0f || inv > 1.0f) {
        return 0;
    }
    prod = inv * (float)dim;
    return opti_probe_f32_abs(prod - 1.0f) <= 2.0e-4f;
}

static int opti_probe_f32_is_half_inv(float v, uint32_t dim) {
    float prod;
    if (dim == 0u || !opti_probe_f32_finite(v) || v <= 0.0f || v > 0.5f) {
        return 0;
    }
    prod = v * (float)dim;
    return opti_probe_f32_abs(prod - 0.5f) <= 2.0e-4f;
}

static void opti_probe_copy_str(char *dst, size_t cap, const char *src) {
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

static void opti_probe_append_token(char *dst, size_t cap, const char *sep, const char *tok) {
    size_t cur;
    size_t slen;
    size_t tlen;
    if (!dst || cap == 0u || !tok || tok[0] == '\0') {
        return;
    }
    if (strstr(dst, tok) != NULL) {
        return;
    }
    cur  = strlen(dst);
    slen = (cur > 0u && sep) ? strlen(sep) : 0u;
    tlen = strlen(tok);
    if (cur + slen + tlen >= cap) {
        return;
    }
    if (slen > 0u) {
        memcpy(dst + cur, sep, slen);
        cur += slen;
    }
    memcpy(dst + cur, tok, tlen);
    dst[cur + tlen] = '\0';
}

/* =========================================================================
 * GFX10 T# Candidate Classifier (Format + Resolution + Aspect + Tiling)
 * ========================================================================= */
static int opti_tsharp_is_plausible_2d(const uint32_t w[8]) {
    uint64_t base   = opti_tsharp_base_addr(w);
    uint32_t width  = opti_tsharp_width(w);
    uint32_t height = opti_tsharp_height(w);
    uint32_t fmt    = opti_tsharp_format(w);
    uint32_t type   = opti_tsharp_img_type(w);

    if (base < 0x100000ull) {
        return 0;
    }
    if (type != 9u && type != 13u) { /* 9 = 2D, 13 = 2D array */
        return 0;
    }
    if (width < 320u || width > 7680u || height < 180u || height > 4320u) {
        return 0;
    }
    if (fmt == 0u || fmt > 255u) {
        return 0;
    }
#if defined(__PROSPERO__) || defined(__ORBIS__)
    if (base >= UINT64_C(0x10000000000)) {
        return 0;
    }
#endif
    if (!opti_tsharp_dcc_meta_valid(w)) {
        return 0;
    }
    return 1;
}

static int opti_aspect_matches_display(uint32_t w, uint32_t h, uint32_t dw, uint32_t dh) {
    uint64_t lhs;
    uint64_t rhs;
    uint64_t diff;
    uint64_t tol;

    if (w == 0u || h == 0u || dw == 0u || dh == 0u) {
        return 0;
    }
    lhs  = (uint64_t)w * (uint64_t)dh;
    rhs  = (uint64_t)h * (uint64_t)dw;
    diff = (lhs >= rhs) ? (lhs - rhs) : (rhs - lhs);
    /* Allow ~6% aspect tolerance (covers 16:9 DRS rounding like 1224x688, 1270p, 16:10) */
    tol  = ((lhs + rhs) / 32u) + 1u;
    return diff <= tol ? 1 : 0;
}

static int opti_fmt_is_true_hdr(uint32_t fmt) {
    return fmt == OPTI_GFX10_FMT_16_16_16_16_FLOAT ||
           fmt == OPTI_GFX10_FMT_PS5_16_16_16_16_FLOAT ||
           fmt == OPTI_GFX10_FMT_10_11_11_FLOAT ||
           fmt == OPTI_GFX10_FMT_PS5_10_11_11_FLOAT ||
           fmt == OPTI_GFX10_FMT_11_11_10_FLOAT ||
           fmt == OPTI_GFX10_FMT_PS5_5_9_9_9_FLOAT;
}

static int opti_fmt_is_hdr_color(uint32_t fmt) {
    return opti_fmt_is_true_hdr(fmt) ||
           fmt == OPTI_GFX10_FMT_2_10_10_10_UNORM;
}

static int opti_fmt_is_any_color_out(uint32_t fmt) {
    return opti_fmt_is_hdr_color(fmt) ||
           fmt == OPTI_GFX10_FMT_8_8_8_8_UNORM ||
           fmt == OPTI_GFX10_FMT_8_8_8_8_SRGB ||
           fmt == OPTI_GFX10_FMT_PS5_8_8_8_8_SRGB;
}

static int opti_pm4_is_draw_op(uint32_t op) {
    return op == 0x24u || op == 0x25u || op == 0x27u || op == 0x2Au ||
           op == 0x2Cu || op == 0x2Du || op == 0x2Eu || op == 0x35u ||
           op == 0x38u;
}

static int opti_probe_is_sub_disp(uint32_t w, uint32_t h, uint32_t dw, uint32_t dh) {
    if (dw == 0u) { dw = 3840u; }
    if (dh == 0u) { dh = 2160u; }
    return w >= 960u && h >= 540u &&
           w <= 4096u && h <= 2160u &&
           w != h &&
           (uint64_t)w * 10ull < (uint64_t)dw * 9ull &&
           (uint64_t)h * 10ull < (uint64_t)dh * 9ull &&
           opti_aspect_matches_display(w, h, dw, dh);
}

static int opti_probe_is_at_disp(uint32_t w, uint32_t h, uint32_t dw, uint32_t dh) {
    if (dw == 0u) { dw = 3840u; }
    if (dh == 0u) { dh = 2160u; }
    return w >= 1280u && h >= 720u &&
           w <= 4096u && h <= 2160u &&
           w != h &&
           (uint64_t)w * 10ull >= (uint64_t)dw * 9ull &&
           (uint64_t)h * 10ull >= (uint64_t)dh * 9ull &&
           opti_aspect_matches_display(w, h, dw, dh);
}

static int opti_fmt_is_depth(uint32_t fmt) {
    return fmt == OPTI_GFX10_FMT_32_FLOAT ||
           fmt == OPTI_GFX10_FMT_PS5_32_FLOAT ||
           fmt == OPTI_GFX10_FMT_32_8_24 ||
           fmt == OPTI_GFX10_FMT_8_24 ||
           fmt == OPTI_GFX10_FMT_PS5_8_24;
}

static int opti_fmt_is_mv(uint32_t fmt) {
    return fmt == OPTI_GFX10_FMT_16_16_FLOAT ||
           fmt == OPTI_GFX10_FMT_PS5_16_16_FLOAT ||
           fmt == OPTI_GFX10_FMT_16_16_SNORM ||
           fmt == OPTI_GFX10_FMT_PS5_16_16_SNORM ||
           fmt == OPTI_GFX10_FMT_16_16_UNORM ||
           fmt == OPTI_GFX10_FMT_PS5_16_16_UNORM ||
           fmt == OPTI_GFX10_FMT_16_16_16_16_UNORM ||
           fmt == OPTI_GFX10_FMT_32_32_FLOAT;
}

static int opti_fmt_is_ue5_unorm_mv(uint32_t fmt) {
    return fmt == OPTI_GFX10_FMT_PS5_16_16_UNORM ||
           fmt == OPTI_GFX10_FMT_16_16_UNORM ||
           fmt == OPTI_GFX10_FMT_16_16_16_16_UNORM;
}

static int opti_fmt_is_ue5_ndc_float_mv(uint32_t fmt) {
    return fmt == OPTI_GFX10_FMT_PS5_16_16_FLOAT;
}

void opti_probe_classify_tsharp(const uint32_t words[8],
                                uint32_t       display_w,
                                uint32_t       display_h,
                                uint8_t       *out_role,
                                float         *out_confidence) {
    uint32_t width;
    uint32_t height;
    uint32_t fmt;
    uint32_t sw;
    uint32_t dw;
    uint32_t dh;
    uint8_t  role = (uint8_t)OPTI_ROLE_UNKNOWN;
    float    conf = 0.25f;
    int      is_disp_res;
    int      is_render_res;
    int      aspect_ok;
    int      is_square;
    int      is_rt_tiled;

    if (!words) {
        if (out_role) {
            *out_role = (uint8_t)OPTI_ROLE_UNKNOWN;
        }
        if (out_confidence) {
            *out_confidence = 0.0f;
        }
        return;
    }

    width         = opti_tsharp_width(words);
    height        = opti_tsharp_height(words);
    fmt           = opti_tsharp_format(words);
    sw            = opti_tsharp_swizzle_mode(words);
    dw            = display_w ? display_w : 3840u;
    dh            = display_h ? display_h : 2160u;
    is_disp_res   = (width == dw && height == dh);
    {
        /* Allow +10% UE5 RDG QuantizeSceneBufferSize headroom on sub-4K displays (e.g. 2720x1532 on 1440p) */
        uint32_t max_rw = (dw < 3840u) ? ((dw * 11u) / 10u) : dw;
        uint32_t max_rh = (dh < 2160u) ? ((dh * 11u) / 10u) : dh;
        if (max_rw > 3840u) { max_rw = 3840u; }
        if (max_rh > 2160u) { max_rh = 2160u; }
        is_render_res = (width >= 640u && width <= max_rw && height >= 360u && height <= max_rh);
    }
    aspect_ok     = opti_aspect_matches_display(width, height, dw, dh);
    is_square     = (width == height);
    is_rt_tiled   = (sw >= 24u && sw <= 31u);

    if (fmt == OPTI_GFX10_FMT_32_FLOAT ||
        fmt == OPTI_GFX10_FMT_PS5_32_FLOAT ||
        fmt == OPTI_GFX10_FMT_32_8_24 ||
        fmt == OPTI_GFX10_FMT_8_24 ||
        fmt == OPTI_GFX10_FMT_PS5_8_24) {
        role = (uint8_t)OPTI_ROLE_DEPTH;
        if (is_render_res && aspect_ok) {
            conf = (fmt == OPTI_GFX10_FMT_32_FLOAT || fmt == OPTI_GFX10_FMT_PS5_32_FLOAT)
                       ? 0.91f
                       : 0.87f;
        } else if (is_square) {
            /* Square depth textures (1024x1024, 2048x2048) are typically shadow maps */
            conf = 0.42f;
        } else {
            conf = 0.62f;
        }
    } else if (fmt == OPTI_GFX10_FMT_16_16_FLOAT ||
               fmt == OPTI_GFX10_FMT_PS5_16_16_FLOAT ||
               fmt == OPTI_GFX10_FMT_16_16_SNORM ||
               fmt == OPTI_GFX10_FMT_PS5_16_16_SNORM ||
               fmt == OPTI_GFX10_FMT_16_16_UNORM ||
               fmt == OPTI_GFX10_FMT_PS5_16_16_UNORM ||
               fmt == OPTI_GFX10_FMT_16_16_16_16_UNORM ||
               fmt == OPTI_GFX10_FMT_32_32_FLOAT) {
        role = (uint8_t)OPTI_ROLE_MV;
        if (is_render_res && aspect_ok) {
            if (fmt == OPTI_GFX10_FMT_16_16_FLOAT || fmt == OPTI_GFX10_FMT_PS5_16_16_FLOAT) {
                conf = 0.90f;
            } else if (fmt == OPTI_GFX10_FMT_16_16_UNORM || fmt == OPTI_GFX10_FMT_PS5_16_16_UNORM) {
                /* UE5 EncodeVelocityToTexture R16G16_UNORM velocity buffer */
                conf = 0.89f;
            } else if (fmt == OPTI_GFX10_FMT_16_16_16_16_UNORM) {
                /* UE5 4-channel RGBA16_UNORM velocity buffer */
                conf = 0.85f;
            } else {
                conf = 0.86f;
            }
        } else if (is_square) {
            conf = 0.40f;
        } else {
            conf = 0.58f;
        }
    } else if (opti_fmt_is_hdr_color(fmt)) {
        if (is_disp_res) {
            role = (uint8_t)OPTI_ROLE_OUTPUT;
            /* Equalize all true-HDR formats (0x24/0x47/0x2c/0x2d/0x4b) so later UAV beats earlier SRV */
            conf = opti_fmt_is_true_hdr(fmt) ? 0.90f : 0.82f;
        } else if (is_render_res && aspect_ok) {
            role = (uint8_t)OPTI_ROLE_COLOR;
            conf = opti_fmt_is_true_hdr(fmt) ? 0.89f : 0.82f;
        } else if (is_render_res) {
            role = (uint8_t)OPTI_ROLE_COLOR;
            conf = is_square ? 0.42f : 0.55f;
        } else {
            role = (uint8_t)OPTI_ROLE_COLOR;
            conf = 0.48f;
        }
    } else if (fmt == OPTI_GFX10_FMT_8_UNORM || fmt == OPTI_GFX10_FMT_8_SNORM) {
        if (is_render_res && aspect_ok) {
            role = (uint8_t)OPTI_ROLE_REACTIVE;
            conf = (fmt == OPTI_GFX10_FMT_8_UNORM) ? 0.82f : 0.74f;
        } else {
            role = (uint8_t)OPTI_ROLE_UNKNOWN;
            conf = 0.30f;
        }
    } else if (fmt == OPTI_GFX10_FMT_8_8_8_8_UNORM ||
               fmt == OPTI_GFX10_FMT_8_8_8_8_SRGB ||
               fmt == OPTI_GFX10_FMT_PS5_8_8_8_8_SRGB) {
        /*
         * Sub-4K RGBA8_UNORM (fmt=56/0x38) surfaces in UE5 are GBufferA/B/C,
         * never TSR output; only display-res RGBA8 surfaces are UI/scanout.
         */
        if (is_disp_res) {
            role = (uint8_t)OPTI_ROLE_UI;
            conf = 0.84f;
        } else {
            role = (uint8_t)OPTI_ROLE_UNKNOWN;
            conf = 0.32f;
        }
    } else if ((fmt == OPTI_GFX10_FMT_16_UNORM || fmt == OPTI_GFX10_FMT_PS5_16_UNORM) &&
               is_render_res && aspect_ok) {
        role = (uint8_t)OPTI_ROLE_DEPTH;
        conf = 0.56f;
    }

    /* Hardware tiling heuristic: PS5 render targets use 64KB_R_X (SW_MODE 24..31) */
    if (role != (uint8_t)OPTI_ROLE_UNKNOWN) {
        if (is_rt_tiled) {
            conf += 0.03f;
        } else if (sw == 0u) {
            conf -= 0.04f;
        }
    }
    if (conf < 0.05f) {
        conf = 0.05f;
    }
    if (conf > 0.99f) {
        conf = 0.99f;
    }

    if (out_role) {
        *out_role = role;
    }
    if (out_confidence) {
        *out_confidence = conf;
    }
}

/* =========================================================================
 * Read-Only PM4 Stream Walker & Per-Dispatch Upscaler Cluster Classifier
 * ========================================================================= */
#define OPTI_PROBE_STICKY_SLOTS 4u

typedef struct OptiProbeStickySlot {
    uint8_t       valid;
    uint8_t       _pad0;
    uint16_t      width;
    uint16_t      height;
    uint16_t      fmt;
    uint32_t      src_gx;
    uint16_t      src_gy;
    uint16_t      _pad1;
    float         confidence;
    uint64_t      base_va;
    uint64_t      src_pgm;
    OptiGfx10Desc desc;
} OptiProbeStickySlot;

typedef struct OptiProbeClusterRole {
    OptiGfx10Desc desc;
    uint64_t      base_va;
    uint16_t      width;
    uint16_t      height;
    uint16_t      fmt;
    uint16_t      _pad;
} OptiProbeClusterRole;

typedef struct OptiProbeIbSeg {
    uint64_t va;
    uint32_t words;
    uint32_t _pad;
} OptiProbeIbSeg;

typedef struct OptiProbeSplitSite {
    uint8_t        valid;
    uint8_t        call_depth;   /* 0 = target in IB1, 1 = target in IB2 */
    uint8_t        ib2_chain_n;  /* Prior IB2 CHAIN chunks before ib2_cur */
    uint8_t        _pad_site;
    uint16_t       ib1_chain_n;  /* Prior IB1 CHAIN chunks before ib1_cur */
    uint16_t       _pad_site2;
    uint64_t       ib1_cur_va;
    uint32_t       ib1_cur_wc;
    uint32_t       ib1_cut_off;  /* d=0: dispatch offset; d=1: CALL packet offset */
    uint32_t       ib1_cut_len;  /* d=0: dispatch len (5); d=1: CALL packet len (4) */
    uint32_t       ib2_cut_off;  /* d=1: dispatch offset inside ib2_cur */
    uint64_t       ib2_cur_va;
    uint32_t       ib2_cur_wc;
    uint32_t       ib2_cut_len;  /* d=1: dispatch len (5) */
    OptiProbeIbSeg ib1_chains[OPTI_PROBE_MAX_IB1_CHAIN_HOPS];
    OptiProbeIbSeg ib2_chains[OPTI_PROBE_MAX_IB2_CHAIN_HOPS];
} OptiProbeSplitSite;

typedef struct OptiProbeSplitPlan {
    uint8_t            valid;
    uint8_t            skip_orig;
    uint8_t            coalesced;
    uint8_t            coalesced_chains;
    uint32_t           entry_idx;
    uint64_t           our_ib_va;
    uint32_t           our_ib_words;
    uint32_t           _pad2;
    OptiProbeSplitSite site;
} OptiProbeSplitPlan;

typedef struct OptiProbeSubmitSplitCtx {
    uint8_t            lay;
    uint8_t            par_is_bytes;
    uint8_t            stride;
    uint8_t            _pad;
    uint32_t           cnt;
    uint64_t           arr_va;
    uint64_t           par_ptrs_va;
    uint64_t           par_sizes_va;
    OptiProbeSplitPlan plan;
} OptiProbeSubmitSplitCtx;

typedef struct OptiProbeClusterInfo {
    uint8_t              valid;
    uint8_t              queue_kind;     /* OptiSpliceQueue: 0 = DCB, 1 = ACB */
    uint8_t              call_depth;     /* RDNA2 CALL IB nesting depth (CHAIN does NOT increment!) */
    uint8_t              hdr_col_out;    /* 1 = both Color & Output are true HDR (0x24/0x47/0x2c/0x2d/0x4b/0x84) */
    uint8_t              inherited_mask; /* Bit 0 (1): same-DCB sticky depth; Bit 1 (2): same-DCB sticky mv */
    uint8_t              split_rej_mask;   /* 0 = split.valid==1; bits: 01=pred 02=cond 04=ch_cond 08=p_cond 10=ovf 20=trunc 40=hdr 80=bnds */
    uint16_t             split_ib1_chains; /* wk->cur_ib1_chain_n captured even when split.valid==0 */
    uint32_t             gx;             /* Widened to u32 for 1D tile-matched grids (<= 262144) */
    uint16_t             gy;
    uint16_t             dep_src_gy;
    uint32_t             dep_src_gx;     /* Source dispatch grid for inherited sticky_depth (0 if direct) */
    uint32_t             mv_src_gx;      /* Source dispatch grid for inherited sticky_mv (0 if direct) */
    uint16_t             mv_src_gy;
    uint16_t             _pad_cl2;
    uint16_t             view_w;         /* Active UE5 DRS ViewRect width from CBV (0 = use T# extent) */
    uint16_t             view_h;         /* Active UE5 DRS ViewRect height from CBV (0 = use T# extent) */
    uint32_t             _pad_cl3;
    uint64_t             pkt_va;         /* Exact 5-dword PKT3_DISPATCH_DIRECT VA in DCB/IB */
    uint64_t             cs_pgm;         /* COMPUTE_PGM_LO/HI shader PC of this dispatch (0 if unseen) */
    uint64_t             dep_src_pgm;    /* COMPUTE_PGM_LO/HI of sticky depth producer (0 if direct/unseen) */
    uint64_t             mv_src_pgm;     /* COMPUTE_PGM_LO/HI of sticky mv producer (0 if direct/unseen) */
    OptiProbeClusterRole role[4];        /* 0=color, 1=depth, 2=mv, 3=output */
    OptiProbeSplitSite   split;          /* Exact B8-safe top-level IB1 split coordinates */
    uint32_t             cs_sh_regs[OPTI_CS_SH_REG_COUNT];
    uint8_t              cs_sh_valid[OPTI_CS_SH_REG_COUNT];
} OptiProbeClusterInfo;

typedef struct OptiProbeTopDispCand {
    uint16_t width;
    uint16_t height;
    uint16_t fmt;
    uint16_t _pad;
} OptiProbeTopDispCand;

typedef struct OptiProbeTopDisp {
    uint8_t              valid;
    uint8_t              queue_kind;
    uint8_t              call_depth;
    uint8_t              cand_count; /* up to 8 */
    uint32_t             gx;         /* Widened to u32 for 1D tile grids (<= 262144) */
    uint16_t             gy;
    uint16_t             gz;
    uint16_t             total_cands;
    uint16_t             _pad_td;
    uint32_t             score;
    OptiProbeTopDispCand cands[8];
    uint32_t             ud[16];     /* CS_UD[0..15] snapshot for forensic hdr_ud/hdr_u8 dump */
} OptiProbeTopDisp;

typedef struct OptiProbeFiltGrid {
    uint16_t gx;
    uint16_t gy;
    uint16_t gz;
    uint16_t _pad_fg;
    uint32_t total_tg;
} OptiProbeFiltGrid;

typedef struct OptiProbeCsDiag {
    uint32_t          cnt_dir;         /* PKT3_DISPATCH_DIRECT (0x15) seen */
    uint32_t          cnt_ind;         /* PKT3_DISPATCH_INDIRECT (0x16) seen */
    uint32_t          cnt_filt;        /* Direct dispatches passing 30..960 x 22..540 & gz==1 */
    uint32_t          cnt_1d;          /* 1D linear dispatches (gy==1 && gz==1 && gx>=1024) */
    uint32_t          cnt_sh76;        /* PKT3_SET_SH_REG (0x76) seen */
    uint32_t          cnt_sh9b;        /* PKT3_SET_SH_REG_INDEX (0x9B) seen */
    uint32_t          cnt_sh77;        /* PKT3_SET_SH_REG_OFFSET (0x77) seen */
    uint32_t          cnt_sh63_contig; /* PKT3_LOAD_SH_REG_INDEX (0x63) contiguous loads */
    uint32_t          cnt_cs_writes;   /* Individual COMPUTE_USER_DATA (0x0240..0x024F) writes */
    uint32_t          cnt_ps_hdr;      /* Diagnostic PS_UD true-HDR (>=960x540 non-square) T# count */
    uint32_t          diag_ud_score;   /* Score of dispatch that captured diag_ud[0..15] */
    uint8_t           diag_ud_valid;
    uint8_t           _pad_csd[3];
    uint32_t          diag_ud[16];     /* Full cs_ud_val[0..15] snapshot at richest dispatch */
    OptiProbeFiltGrid filt_top[3];     /* Top-3 filtered-out large DISPATCH_DIRECT grids (tg >= 1000) */
} OptiProbeCsDiag;

typedef struct OptiProbeCensusHdr {
    uint32_t gx;
    uint16_t gy;
    uint16_t gz;
    uint16_t hits;
    uint16_t min_w;
    uint16_t min_h;
    uint16_t max_w;
    uint16_t max_h;
    uint8_t  n_hdr;
    uint8_t  has_d;
    uint8_t  has_m;
    uint8_t  valid;
} OptiProbeCensusHdr;

typedef struct OptiProbeCensusCl {
    uint32_t gx;
    uint16_t gy;
    uint16_t hits;
    uint16_t col_w;
    uint16_t col_h;
    uint16_t col_fmt;
    uint16_t out_w;
    uint16_t out_h;
    uint16_t out_fmt;
    uint8_t  valid;
    uint8_t  _pad[3];
} OptiProbeCensusCl;

typedef struct OptiProbeGpLocAcb {
    uint32_t gx;
    uint16_t gy;
    uint16_t gz;
    uint16_t hits;
    uint16_t min_w;
    uint16_t min_h;
    uint16_t max_w;
    uint16_t max_h;
    uint16_t max_fmt;
    uint8_t  n_hdr;
    uint8_t  has_d;
    uint8_t  has_m;
    uint8_t  is_4k_cross;
    uint8_t  valid;
    uint8_t  _pad[3];
} OptiProbeGpLocAcb;

typedef struct OptiProbeGpLocDcb4k {
    uint32_t gx;
    uint16_t gy;
    uint16_t gz;
    uint16_t hits;
    uint16_t col_w;
    uint16_t col_h;
    uint16_t col_fmt;
    uint16_t out_w;
    uint16_t out_h;
    uint16_t out_fmt;
    uint8_t  has_d;
    uint8_t  has_m;
    uint8_t  valid;
    uint8_t  _pad;
} OptiProbeGpLocDcb4k;

typedef struct OptiProbeGpLocPs {
    uint32_t draws;
    uint32_t d4k;
    uint32_t hdr_draws;
    uint16_t col_w;
    uint16_t col_h;
    uint16_t col_fmt;
    uint16_t out_w;
    uint16_t out_h;
    uint16_t out_fmt;
    uint16_t best_hits;
    uint8_t  best_m;
    uint8_t  out_is_cb;
    uint8_t  valid;
    uint8_t  _pad;
} OptiProbeGpLocPs;

typedef struct OptiProbeGpLocHdrSurf {
    uint16_t w;
    uint16_t h;
    uint16_t fmt;
    uint16_t _pad;
    uint32_t base_hi; /* (uint32_t)((base_va >> 16) & 0xFFFFFFFFull) */
} OptiProbeGpLocHdrSurf;

typedef struct OptiProbeGpLoc2064 {
    uint32_t              gx;
    uint16_t              hits;
    uint16_t              dep_w;
    uint16_t              dep_h;
    uint16_t              dep_fmt;
    uint16_t              mv_w;
    uint16_t              mv_h;
    uint16_t              mv_fmt;
    uint8_t               n_hdr;
    uint8_t               valid;
    OptiProbeGpLocHdrSurf hdr[4];
} OptiProbeGpLoc2064;

typedef struct OptiProbeGpLocator {
    uint32_t            acb_walks;
    uint32_t            acb_disps;
    uint32_t            dcb_walks;
    uint16_t            max_ib_hops;
    uint8_t             any_trunc;
    uint8_t             _pad;
    OptiProbeGpLocAcb   acb_h[4];
    OptiProbeGpLocDcb4k dcb_4k[4];
    OptiProbeGpLocPs    ps;
    OptiProbeGpLoc2064  d2064;
} OptiProbeGpLocator;

typedef struct OptiProbeCbSpan {
    uint64_t va;
    uint32_t bytes;
    uint32_t _pad;
} OptiProbeCbSpan;

typedef struct OptiProbeWalker {
    OptiProbeResult     *out;
    uint32_t             display_w;
    uint32_t             display_h;
    uint32_t             max_table_reads;
    uint32_t             max_ib_hops;
    uint32_t             max_walk_words;
    uint32_t             ib_hops_done;
    uint32_t             words_walked;
    uint32_t             disp_nested_srt;
    uint32_t             ps_diag_tables;
    uint32_t             nonstd_diag_scans;
    uint32_t             ind_diag_scans;
    int                  max_depth;
    uint8_t              queue_kind;      /* OptiSpliceQueue: 0 = DCB, 1 = ACB */
    uint8_t              fast_match_only; /* 1 = scan only locked TSR (+ sticky source) grids */
    uint8_t              fast_inh_mask;   /* Required inherited_mask during fast-path (bit0=dep, bit1=mv) */
    uint8_t              fast_target_strict_up; /* 1 = ignore non-strict (4K->4K) in fast-path */
    uint8_t              early_stop;      /* 1 = matched pinned TSR in fast-path; stop walking immediately */
    uint8_t              cs_pgm_have;     /* bit0=PGM_LO, bit1=PGM_HI seen in this walk */
    uint8_t              seen_dirty_full; /* 1 = full seen[] wipe needed before next fast walk */
    uint8_t              record_census;   /* 1 = accumulate late-gameplay DCB census (sub >= 2200) */
    uint8_t              record_locator;  /* 1 = accumulate B27 late-gameplay 3-way locator */
    uint8_t              saw_sub4k_hdr;   /* 1 = walk saw any <disp (>=960x540) true-HDR texture */
    uint8_t              cb0_have_info;
    uint8_t              cb0_have_attrib2;
    uint8_t              cb_have_mask;
    uint8_t              ps_have_last_hash;
    uint8_t              fast_target_pgm_n; /* Valid entries in fast_target_pgms[0..3] (0 = self-heal/any) */
    uint8_t              fast_dep_fb_scans; /* Bounded same-DCB fallback depth scans (cap 12) */
    uint8_t              fast_mv_fb_scans;  /* Bounded same-DCB fallback mv scans (cap 12) */
    uint8_t              bg_discovery;      /* 1 = !armed background walk (skip tiny/3D tables) */
    uint8_t              _pad_wk0[2];
    uint32_t             cs_pgm_lo;         /* COMPUTE_PGM_LO (SH 0x020C) */
    uint32_t             cs_pgm_hi;         /* COMPUTE_PGM_HI (SH 0x020D) */
    uint64_t             fast_target_pgms[OPTI_PROBE_LOCK_PGM_SLOTS]; /* Pinned TSR shader permutations */
    uint64_t             fast_dep_pgm;      /* Pinned sticky depth producer shader PC (DRS-proof) */
    uint64_t             fast_mv_pgm;       /* Pinned sticky mv producer shader PC (DRS-proof) */
    uint32_t             cb0_info;          /* CB_COLOR0_INFO (CX 0x031C) */
    uint32_t             cb0_attrib2;     /* CB_COLOR0_ATTRIB2 (CX 0x03B0) */
    uint32_t             cb_target_mask;  /* CB_TARGET_MASK (CX 0x008E) */
    uint32_t             ps_draw_scans;   /* Cap 32/DCB on 4K CB_COLOR0 draws */
    uint32_t             ps_fb_scans;     /* Cap 8/DCB fallback if !cb0_have_attrib2 */
    uint64_t             ps_last_hash;    /* Dedup hash of ps_ud + cb0 across consecutive draws */
    uint32_t             fast_target_gx;
    uint16_t             fast_target_gy;
    uint16_t             fast_dep_gy;
    uint32_t             fast_dep_gx;
    uint32_t             fast_mv_gx;
    uint16_t             fast_mv_gy;
    uint16_t             _pad_wk1;
    uint32_t             fast_max_split_segs;

    uint32_t             cs_ud_val[OPTI_SH_CS_UD_COUNT];
    uint8_t              cs_ud_have[OPTI_SH_CS_UD_COUNT];
    uint32_t             cs_sh_regs[OPTI_CS_SH_REG_COUNT];
    uint8_t              cs_sh_valid[OPTI_CS_SH_REG_COUNT];
    uint8_t              pred_active;
    uint8_t              parent_in_cond;
    uint8_t              cur_ib1_overflow;
    uint8_t              cur_ib2_chain_n;
    uint8_t              cur_ib2_overflow;
    uint8_t              root_truncated;
    uint16_t             cur_ib1_chain_n;
    uint64_t             cur_ib1_va;
    uint32_t             cur_ib1_wc;
    uint32_t             cur_ib1_call_off;
    uint32_t             cur_ib1_call_len;
    uint32_t             _pad_sp_wk2;
    uint64_t             cur_ib2_va;
    uint32_t             cur_ib2_wc;
    uint32_t             _pad_sp_wk3;
    OptiProbeIbSeg       cur_ib1_chains[OPTI_PROBE_MAX_IB1_CHAIN_HOPS];
    OptiProbeIbSeg       cur_ib2_chains[OPTI_PROBE_MAX_IB2_CHAIN_HOPS];
    uint32_t             ps_ud_val[OPTI_SH_PS_UD_END - OPTI_SH_PS_UD_START];
    uint8_t              ps_ud_have[OPTI_SH_PS_UD_END - OPTI_SH_PS_UD_START];

    uint16_t             cand_gx[OPTI_PROBE_MAX_CANDIDATES];
    uint16_t             cand_gy[OPTI_PROBE_MAX_CANDIDATES];
    uint8_t              cand_pinned[OPTI_PROBE_MAX_CANDIDATES];

    OptiProbeCandidate   disp_cands[OPTI_PROBE_DISP_CAND_CAP];
    uint32_t             disp_cand_count;
    OptiProbeCbSpan      disp_cbs[OPTI_PROBE_DISP_CB_CAP];
    uint32_t             disp_cb_count;
    uint8_t              tbl_scratch[OPTI_PROBE_TABLE_SCAN_BYTES];
    uint8_t              sub_tbl_scratch[2][OPTI_PROBE_SUB_TABLE_SCAN_BYTES];
    uint8_t              tsharp_cov[2][OPTI_PROBE_TABLE_SCAN_BYTES / 4u];

    OptiProbeStickySlot  sticky_depth[OPTI_PROBE_STICKY_SLOTS];
    OptiProbeStickySlot  sticky_mv[OPTI_PROBE_STICKY_SLOTS];

    uint32_t             clusters_found;
    uint32_t             best_cluster_score;
    uint32_t             best_cluster_gx;
    uint16_t             best_cluster_gy;
    uint8_t              display_array_pass_seen;
    uint8_t              _pad_wk2;
    uint16_t             display_pass_col_w;
    uint16_t             display_pass_col_h;
    uint32_t             _pad_wk3;
    OptiProbeClusterInfo best_cluster;
    OptiProbeTopDisp     top_disp;
    OptiProbeTopDisp     hdr_disp[2];     /* DCB forensic safety net: [0]=2-HDR/upscale, [1]=single-HDR 4K */
    OptiProbeCsDiag      cs_diag;         /* Per-walk compute PM4 & user-data diagnostics */
    OptiProbeCensusHdr   census_hdr[4];   /* Late-gameplay DCB >=2-HDR dispatch census */
    OptiProbeCensusCl    census_cl[2];    /* Late-gameplay DCB cluster census */
    OptiProbeGpLocator   gp_loc;          /* Per-walk B27 late-gameplay 3-way locator */

    uint32_t             seen_dirty_n;
    uint16_t             seen_dirty_idx[OPTI_PROBE_SEEN_DIRTY_CAP];
    uint64_t             seen[OPTI_PROBE_SEEN_SLOTS];
} OptiProbeWalker;

static int opti_probe_is_ue_engine_active(void);
static int opti_probe_dims_match_display_out(uint32_t ow, uint32_t oh, uint32_t dw, uint32_t dh);
static volatile uint8_t g_probe_final_display_guard;
static int opti_probe_cluster_can_splice_dcb(const OptiProbeClusterInfo *cl,
                                             uint32_t                   *rw_out,
                                             uint32_t                   *rh_out,
                                             uint32_t                   *ow_out,
                                             uint32_t                   *oh_out);
static uint32_t opti_probe_count_split_site_segs(const OptiProbeSplitSite *site,
                                                 uint32_t                  max_seg_words);

/*
 * GFX10/RDNA2 SQ_IMG_RSRC_WORD6 DCC bits:
 *   bit 21 = COMPRESSION_EN, bit 20 = WRITE_COMPRESS_ENABLE (bits [31:24] = META_DATA_ADDRESS_LO).
 * Returns: 0 = uncompressed, 1 = RDNA2 DCC-writable UAV (bit21+bit20), 2 = read-only DCC SRV (bit21 only).
 */
static int opti_tsharp_dcc_rank(const uint32_t w[8]) {
    if (!w || (w[6] & (1u << 21)) == 0u) {
        return 0;
    }
    return ((w[6] & (1u << 20)) != 0u) ? 1 : 2;
}

static int opti_probe_is_seen(const OptiProbeWalker *wk, uint64_t key) {
    uint64_t h   = (key >> 2) * UINT64_C(0x9E3779B97F4A7C15);
    uint32_t idx = (uint32_t)((h >> 52) & (OPTI_PROBE_SEEN_SLOTS - 1u));
    uint32_t probe;
    for (probe = 0u; probe < OPTI_PROBE_SEEN_SLOTS; ++probe) {
        uint64_t v = wk->seen[(idx + probe) & (OPTI_PROBE_SEEN_SLOTS - 1u)];
        if (v == key) {
            return 1;
        }
        if (v == 0u) {
            return 0;
        }
    }
    return 1;
}

static int opti_probe_mark_seen(OptiProbeWalker *wk, uint64_t key) {
    uint64_t h   = (key >> 2) * UINT64_C(0x9E3779B97F4A7C15);
    uint32_t idx = (uint32_t)((h >> 52) & (OPTI_PROBE_SEEN_SLOTS - 1u));
    uint32_t probe;
    for (probe = 0u; probe < OPTI_PROBE_SEEN_SLOTS; ++probe) {
        uint32_t  slot_idx = (idx + probe) & (OPTI_PROBE_SEEN_SLOTS - 1u);
        uint64_t *slot     = &wk->seen[slot_idx];
        if (*slot == key) {
            return 1; /* Already visited */
        }
        if (*slot == 0u) {
            *slot = key;
            if (!wk->seen_dirty_full) {
                if (wk->seen_dirty_n < OPTI_PROBE_SEEN_DIRTY_CAP) {
                    wk->seen_dirty_idx[wk->seen_dirty_n++] = (uint16_t)slot_idx;
                } else {
                    wk->seen_dirty_full = 1u;
                }
            }
            return 0;
        }
    }
    if (wk->out) {
        wk->out->truncated = 1u;
    }
    return 1;
}

static void opti_probe_reset_walker_fast(OptiProbeWalker *wk) {
    if (wk->seen_dirty_full || wk->seen_dirty_n >= OPTI_PROBE_SEEN_DIRTY_CAP) {
        memset(wk->seen, 0, sizeof(wk->seen));
    } else {
        uint32_t di;
        for (di = 0u; di < wk->seen_dirty_n; ++di) {
            wk->seen[wk->seen_dirty_idx[di]] = 0u;
        }
    }
    wk->seen_dirty_n          = 0u;
    wk->seen_dirty_full       = 0u;
    wk->out                   = NULL;
    wk->ib_hops_done          = 0u;
    wk->words_walked          = 0u;
    wk->disp_nested_srt       = 0u;
    wk->early_stop            = 0u;
    wk->record_census         = 0u;
    wk->record_locator        = 0u;
    wk->saw_sub4k_hdr         = 0u;
    wk->cs_pgm_lo             = 0u;
    wk->cs_pgm_hi             = 0u;
    wk->cs_pgm_have           = 0u;
    wk->fast_target_pgm_n     = 0u;
    wk->fast_dep_fb_scans     = 0u;
    wk->fast_mv_fb_scans      = 0u;
    wk->fast_dep_pgm          = 0ull;
    wk->fast_mv_pgm           = 0ull;
    wk->fast_max_split_segs   = 0u;
    memset(wk->fast_target_pgms, 0, sizeof(wk->fast_target_pgms));
    wk->disp_cand_count       = 0u;
    wk->disp_cb_count         = 0u;
    wk->clusters_found        = 0u;
    wk->best_cluster_score    = 0u;
    wk->best_cluster_gx       = 0u;
    wk->best_cluster_gy       = 0u;
    wk->display_array_pass_seen = 0u;
    wk->display_pass_col_w    = 0u;
    wk->display_pass_col_h    = 0u;
    memset(wk->cs_ud_val, 0, sizeof(wk->cs_ud_val));
    memset(wk->cs_ud_have, 0, sizeof(wk->cs_ud_have));
    memset(wk->cs_sh_regs, 0, sizeof(wk->cs_sh_regs));
    memset(wk->cs_sh_valid, 0, sizeof(wk->cs_sh_valid));
    wk->pred_active           = 0u;
    wk->parent_in_cond        = 0u;
    wk->cur_ib1_chain_n       = 0u;
    wk->cur_ib1_overflow      = 0u;
    wk->cur_ib2_chain_n       = 0u;
    wk->cur_ib2_overflow      = 0u;
    wk->root_truncated        = 0u;
    wk->cur_ib1_va            = 0u;
    wk->cur_ib1_wc            = 0u;
    wk->cur_ib1_call_off      = 0u;
    wk->cur_ib1_call_len      = 0u;
    wk->cur_ib2_va            = 0u;
    wk->cur_ib2_wc            = 0u;
    memset(wk->sticky_depth, 0, sizeof(wk->sticky_depth));
    memset(wk->sticky_mv, 0, sizeof(wk->sticky_mv));
    memset(&wk->best_cluster, 0, sizeof(wk->best_cluster));
}

static uint64_t opti_probe_cur_cs_pgm(const OptiProbeWalker *wk) {
    if (!wk || wk->cs_pgm_have == 0u) {
        return 0ull;
    }
    return (((uint64_t)(wk->cs_pgm_hi & 0xFFFFu)) << 32) | (uint64_t)wk->cs_pgm_lo;
}

static int opti_probe_walker_matches_target_pgm(const OptiProbeWalker *wk, uint64_t cur_pgm) {
    uint8_t k;
    if (!wk || wk->fast_target_pgm_n == 0u || cur_pgm == 0ull) {
        return 1;
    }
    for (k = 0u; k < wk->fast_target_pgm_n && k < OPTI_PROBE_LOCK_PGM_SLOTS; ++k) {
        if (wk->fast_target_pgms[k] == cur_pgm) {
            return 1;
        }
    }
    return 0;
}

static void opti_probe_merge_candidate(OptiProbeWalker          *wk,
                                       const OptiProbeCandidate *src,
                                       uint16_t                  gx,
                                       uint16_t                  gy,
                                       int                       pin_cluster) {
    uint64_t base;
    uint32_t i;

    if (!wk || !wk->out || !src || !src->desc.valid) {
        return;
    }
    base = opti_tsharp_base_addr(src->desc.words);

    /* Deduplicate by (base, width, height, format) */
    for (i = 0u; i < wk->out->candidate_count; ++i) {
        OptiProbeCandidate *c = &wk->out->candidates[i];
        if (opti_tsharp_base_addr(c->desc.words) == base &&
            c->width == src->width &&
            c->height == src->height &&
            c->data_format == src->data_format) {
            c->use_count += (src->use_count > 0u) ? src->use_count : 1u;
            if (pin_cluster || src->confidence > c->confidence ||
                (src->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT &&
                 c->inferred_role != (uint8_t)OPTI_ROLE_OUTPUT &&
                 src->confidence >= c->confidence)) {
                c->confidence    = src->confidence;
                c->inferred_role = src->inferred_role;
            }
            if (c->desc.desc_addr == 0u && src->desc.desc_addr != 0u) {
                c->desc.desc_addr = src->desc.desc_addr;
            }
            if (gx != 0u && (pin_cluster || wk->cand_gx[i] == 0u)) {
                wk->cand_gx[i] = gx;
                wk->cand_gy[i] = gy;
            }
            if (pin_cluster) {
                wk->cand_pinned[i] = 1u;
            }
            return;
        }
    }

    if (wk->out->candidate_count < OPTI_PROBE_MAX_CANDIDATES) {
        uint32_t idx = wk->out->candidate_count++;
        wk->out->candidates[idx] = *src;
        wk->cand_gx[idx]         = gx;
        wk->cand_gy[idx]         = gy;
        wk->cand_pinned[idx]     = pin_cluster ? 1u : 0u;
    } else {
        /* Evict lowest-confidence unpinned candidate (pinned cluster roles ALWAYS enter!) */
        int worst = -1;
        for (i = 0u; i < OPTI_PROBE_MAX_CANDIDATES; ++i) {
            if (!pin_cluster && wk->cand_pinned[i]) {
                continue;
            }
            if (pin_cluster && wk->cand_pinned[i]) {
                continue;
            }
            if (worst < 0 || wk->out->candidates[i].confidence < wk->out->candidates[worst].confidence) {
                worst = (int)i;
            }
        }
        if (worst < 0 && pin_cluster) {
            worst = 0;
            for (i = 1u; i < OPTI_PROBE_MAX_CANDIDATES; ++i) {
                if (wk->out->candidates[i].confidence < wk->out->candidates[worst].confidence) {
                    worst = (int)i;
                }
            }
        }
        if (worst >= 0 && (pin_cluster || src->confidence > wk->out->candidates[worst].confidence)) {
            wk->out->candidates[worst] = *src;
            wk->cand_gx[worst]         = gx;
            wk->cand_gy[worst]         = gy;
            wk->cand_pinned[worst]     = pin_cluster ? 1u : 0u;
        } else {
            wk->out->truncated = 1u;
        }
    }
}

static void opti_probe_record_candidate_ex(OptiProbeWalker *wk,
                                           const uint32_t   words[8],
                                           uint64_t         desc_addr,
                                           uint8_t          forced_role,
                                           float            forced_conf) {
    OptiProbeCandidate tmp;
    uint64_t           base;
    uint32_t           width;
    uint32_t           height;
    uint32_t           fmt;
    uint8_t            sw;
    uint8_t            role = (uint8_t)OPTI_ROLE_UNKNOWN;
    float              conf = 0.0f;

    if (!wk || !wk->out || !words) {
        return;
    }
    if (forced_role == (uint8_t)OPTI_ROLE_UNKNOWN && !opti_tsharp_is_plausible_2d(words)) {
        return;
    }
    base   = opti_tsharp_base_addr(words);
    width  = opti_tsharp_width(words);
    height = opti_tsharp_height(words);
    fmt    = opti_tsharp_format(words);
    sw     = (uint8_t)opti_tsharp_swizzle_mode(words);
    if (base == 0u || width == 0u || height == 0u) {
        return;
    }

    if (forced_role != (uint8_t)OPTI_ROLE_UNKNOWN) {
        role = forced_role;
        conf = forced_conf;
    } else {
        opti_probe_classify_tsharp(words, wk->display_w, wk->display_h, &role, &conf);
    }

    memset(&tmp, 0, sizeof(tmp));
    memcpy(tmp.desc.words, words, sizeof(tmp.desc.words));
    tmp.desc.desc_addr = desc_addr;
    tmp.desc.valid     = 1u;
    tmp.width          = width;
    tmp.height         = height;
    tmp.data_format    = fmt;
    tmp.use_count      = 1u;
    tmp.inferred_role  = role;
    tmp.swizzle_mode   = sw;
    tmp.confidence     = conf;

    opti_probe_merge_candidate(wk, &tmp, 0u, 0u, (forced_role != (uint8_t)OPTI_ROLE_UNKNOWN) ? 1 : 0);
}

static int opti_probe_disp_cand_prio(uint32_t fmt,
                                     uint32_t w,
                                     uint32_t h,
                                     uint8_t  role,
                                     float    conf,
                                     uint32_t img_type) {
    int prio = (int)(conf * 100.0f);
    if (img_type == 9u) {
        prio += 1000;
    }
    if (role == (uint8_t)OPTI_ROLE_DEPTH || role == (uint8_t)OPTI_ROLE_MV) {
        prio += 500;
    }
    if (opti_fmt_is_true_hdr(fmt) && w >= 960u && h >= 540u && w != h) {
        prio += 400;
    }
    if (role != (uint8_t)OPTI_ROLE_UNKNOWN) {
        prio += 200;
    }
    return prio;
}

static void opti_probe_record_disp_cand(OptiProbeWalker *wk,
                                        const uint32_t   words[8],
                                        uint64_t         desc_addr) {
    uint64_t base;
    uint32_t width;
    uint32_t height;
    uint32_t fmt;
    uint8_t  sw;
    uint8_t  role = (uint8_t)OPTI_ROLE_UNKNOWN;
    float    conf = 0.0f;
    uint32_t i;
    int      dst_i = -1;

    if (!wk || !words || !opti_tsharp_is_plausible_2d(words)) {
        return;
    }
    base   = opti_tsharp_base_addr(words);
    width  = opti_tsharp_width(words);
    height = opti_tsharp_height(words);
    fmt    = opti_tsharp_format(words);
    sw     = (uint8_t)opti_tsharp_swizzle_mode(words);
    if (base == 0u || width == 0u || height == 0u) {
        return;
    }

    opti_probe_classify_tsharp(words, wk->display_w, wk->display_h, &role, &conf);

    /* Deduplicate within THIS dispatch by (base, width, height, format) */
    for (i = 0u; i < wk->disp_cand_count; ++i) {
        OptiProbeCandidate *c = &wk->disp_cands[i];
        if (opti_tsharp_base_addr(c->desc.words) == base &&
            c->width == width &&
            c->height == height &&
            c->data_format == fmt) {
            const int new_2d  = (opti_tsharp_img_type(words) == 9u) ? 1 : 0;
            const int old_2d  = (opti_tsharp_img_type(c->desc.words) == 9u) ? 1 : 0;
            const int new_dcc = opti_tsharp_dcc_rank(words);
            const int old_dcc = opti_tsharp_dcc_rank(c->desc.words);
            c->use_count++;
            if ((new_2d && !old_2d) || (new_2d == old_2d && new_dcc < old_dcc)) {
                memcpy(c->desc.words, words, sizeof(c->desc.words));
                c->swizzle_mode = sw;
                if (desc_addr != 0u) {
                    c->desc.desc_addr = desc_addr;
                }
            } else if (c->desc.desc_addr == 0u && desc_addr != 0u) {
                c->desc.desc_addr = desc_addr;
            }
            if (conf > c->confidence) {
                c->confidence    = conf;
                c->inferred_role = role;
            }
            return;
        }
    }

    if (wk->disp_cand_count < OPTI_PROBE_DISP_CAND_CAP) {
        dst_i = (int)(wk->disp_cand_count++);
    } else {
        /* Priority eviction: never drop true-HDR/Depth/MV/Output or plain-2D for shadows/LUTs/arrays! */
        int new_prio   = opti_probe_disp_cand_prio(fmt, width, height, role, conf,
                                                   opti_tsharp_img_type(words));
        int worst_prio = new_prio;
        int worst_i    = -1;
        for (i = 0u; i < OPTI_PROBE_DISP_CAND_CAP; ++i) {
            const OptiProbeCandidate *c = &wk->disp_cands[i];
            int p = opti_probe_disp_cand_prio(c->data_format, c->width, c->height,
                                              c->inferred_role, c->confidence,
                                              opti_tsharp_img_type(c->desc.words));
            if (p < worst_prio) {
                worst_prio = p;
                worst_i    = (int)i;
            }
        }
        if (worst_i >= 0) {
            dst_i = worst_i;
        }
    }

    if (dst_i >= 0) {
        OptiProbeCandidate *c = &wk->disp_cands[dst_i];
        memset(c, 0, sizeof(*c));
        memcpy(c->desc.words, words, sizeof(c->desc.words));
        c->desc.desc_addr = desc_addr;
        c->desc.valid     = 1u;
        c->width          = width;
        c->height         = height;
        c->data_format    = fmt;
        c->use_count      = 1u;
        c->inferred_role  = role;
        c->swizzle_mode   = sw;
        c->confidence     = conf;
    }
}

static const uint32_t k_opti_tile_w[5] = { 8u, 16u,  8u, 16u, 32u };
static const uint32_t k_opti_tile_h[5] = { 8u, 16u, 16u,  8u,  8u };

static int opti_dispatch_matches_dims(uint32_t gx, uint32_t gy, uint32_t w, uint32_t h) {
    uint32_t ti;
    for (ti = 0u; ti < 5u; ++ti) {
        uint32_t tw    = k_opti_tile_w[ti];
        uint32_t th    = k_opti_tile_h[ti];
        uint32_t dw    = gx * tw;
        uint32_t dh    = gy * th;
        uint32_t tol_w = tw * 2u - 1u;
        uint32_t tol_h = th * 2u - 1u;
        if (w + tol_w >= dw && dw + tol_w >= w &&
            h + tol_h >= dh && dh + tol_h >= h) {
            return 1;
        }
    }
    return 0;
}

static int opti_dispatch_covers_rdg_rect(uint32_t gx, uint32_t gy, uint32_t w, uint32_t h) {
    uint32_t ti;
    if (opti_dispatch_matches_dims(gx, gy, w, h)) {
        return 1;
    }
    /*
     * UE5 RDG QuantizeSceneBufferSize allocates quantized pooled buffers
     * (e.g. 2720x1532) while running fullscreen compute passes on the active
     * viewport sub-rect across 8x8, 16x16, 8x16, 16x8, or 32x8 RDNA2 tiles.
     */
    for (ti = 0u; ti < 5u; ++ti) {
        uint32_t dw = gx * k_opti_tile_w[ti];
        uint32_t dh = gy * k_opti_tile_h[ti];
        if (dw >= 640u && dh >= 360u &&
            dw <= w && dh <= h &&
            dw * 2u >= w && dh * 2u >= h &&
            opti_aspect_matches_display(dw, dh, w, h)) {
            return 1;
        }
    }
    return 0;
}

static int opti_dispatch_1d_covers_dims(uint32_t gx, uint32_t w, uint32_t h) {
    static const uint32_t k_tw[9] = { 8u, 16u,  8u, 16u, 32u, 32u, 32u, 64u, 32u };
    static const uint32_t k_th[9] = { 8u, 16u, 16u,  8u,  8u, 16u, 32u, 32u, 64u };
    uint32_t ti;
    if (gx < 2000u || gx > 262144u || w < 640u || h < 360u) {
        return 0;
    }
    for (ti = 0u; ti < 9u; ++ti) {
        uint64_t nx  = ((uint64_t)w + k_tw[ti] - 1ull) / k_tw[ti];
        uint64_t ny  = ((uint64_t)h + k_th[ti] - 1ull) / k_th[ti];
        uint64_t exp = nx * ny;
        if (exp == 0ull) {
            continue;
        }
        if ((uint64_t)gx == exp ||
            ((uint64_t)gx * 100ull >= exp * 92ull && (uint64_t)gx <= exp + 64ull)) {
            return 1;
        }
    }
    return 0;
}

static void opti_probe_active_rect(uint32_t  gx,
                                   uint32_t  gy,
                                   uint32_t  tex_w,
                                   uint32_t  tex_h,
                                   uint32_t *out_w,
                                   uint32_t *out_h) {
    uint32_t rw = tex_w;
    uint32_t rh = tex_h;

    if (gy == 1u) {
        if (out_w) { *out_w = tex_w; }
        if (out_h) { *out_h = tex_h; }
        return;
    }
    if (!opti_dispatch_matches_dims(gx, gy, tex_w, tex_h)) {
        uint32_t ti;
        for (ti = 0u; ti < 5u; ++ti) {
            uint32_t dw = gx * k_opti_tile_w[ti];
            uint32_t dh = gy * k_opti_tile_h[ti];
            if (dw >= 640u && dh >= 360u &&
                dw <= tex_w && dh <= tex_h &&
                dw * 2u >= tex_w && dh * 2u >= tex_h &&
                opti_aspect_matches_display(dw, dh, tex_w, tex_h)) {
                rw = dw;
                rh = dh;
                break;
            }
        }
    }
    if (out_w) { *out_w = rw; }
    if (out_h) { *out_h = rh; }
}

static void opti_probe_record_disp_cb(OptiProbeWalker *wk, uint64_t va, size_t bytes) {
    uint32_t i;
    uint32_t clamped;
    if (!wk || va == 0u || (va & 3ull) != 0ull || !opti_mem_is_plausible_addr(va) || bytes < 32u) {
        return;
    }
    clamped = (bytes > OPTI_PROBE_CB_SCAN_MAX) ? OPTI_PROBE_CB_SCAN_MAX : (uint32_t)bytes;
    for (i = 0u; i < wk->disp_cb_count; ++i) {
        if (wk->disp_cbs[i].va == va) {
            if (clamped > wk->disp_cbs[i].bytes) {
                wk->disp_cbs[i].bytes = clamped;
            }
            return;
        }
    }
    if (wk->disp_cb_count < OPTI_PROBE_DISP_CB_CAP) {
        wk->disp_cbs[wk->disp_cb_count].va    = va;
        wk->disp_cbs[wk->disp_cb_count].bytes = clamped;
        wk->disp_cbs[wk->disp_cb_count]._pad  = 0u;
        wk->disp_cb_count++;
    }
}

static float opti_probe_rd_f32(const uint8_t *buf, uint32_t idx) {
    float v = 0.0f;
    memcpy(&v, buf + (size_t)idx * sizeof(float), sizeof(v));
    return v;
}

static uint32_t opti_probe_rd_u32(const uint8_t *buf, uint32_t idx) {
    uint32_t v = 0u;
    memcpy(&v, buf + (size_t)idx * sizeof(uint32_t), sizeof(v));
    return v;
}

static void opti_probe_scan_cb_chunk(const uint8_t *buf,
                                     uint32_t       bytes,
                                     uint32_t       tex_w,
                                     uint32_t       tex_h,
                                     uint32_t       min_w,
                                     uint32_t       min_h,
                                     uint32_t      *best_score,
                                     uint16_t      *best_w,
                                     uint16_t      *best_h) {
    const uint32_t nf = bytes >> 2;
    uint16_t       ext4_offs[8];
    uint16_t       inv2_offs[8];
    uint16_t       bmin_offs[4];
    uint16_t       bmin_vw[4];
    uint16_t       bmin_vh[4];
    uint32_t       ext4_n = 0u;
    uint32_t       inv2_n = 0u;
    uint32_t       bmin_n = 0u;
    uint32_t       i;
    uint32_t       a;

    if (!buf || nf < 4u) {
        return;
    }

    /* Pass 1: single O(N) scan collecting EXT4, INV2, and self-anchoring BilinearMinMax4 tuples */
    for (i = 0u; i + 2u <= nf; ++i) {
        const float f0 = opti_probe_rd_f32(buf, i);
        const float f1 = opti_probe_rd_f32(buf, i + 1u);
        if (i + 4u <= nf &&
            ext4_n < 8u &&
            opti_probe_f32_finite(f0) && opti_probe_f32_finite(f1) &&
            opti_probe_f32_abs(f0 - (float)tex_w) <= 0.02f &&
            opti_probe_f32_abs(f1 - (float)tex_h) <= 0.02f &&
            opti_probe_f32_is_inv(opti_probe_rd_f32(buf, i + 2u), tex_w) &&
            opti_probe_f32_is_inv(opti_probe_rd_f32(buf, i + 3u), tex_h)) {
            ext4_offs[ext4_n++] = (uint16_t)i;
        }
        if (inv2_n < 8u &&
            opti_probe_f32_is_inv(f0, tex_w) &&
            opti_probe_f32_is_inv(f1, tex_h)) {
            inv2_offs[inv2_n++] = (uint16_t)i;
        }
        if (i + 4u <= nf &&
            bmin_n < 4u &&
            opti_probe_f32_is_half_inv(f0, tex_w) &&
            opti_probe_f32_is_half_inv(f1, tex_h)) {
            const float f2 = opti_probe_rd_f32(buf, i + 2u);
            const float f3 = opti_probe_rd_f32(buf, i + 3u);
            if (opti_probe_f32_finite(f2) && opti_probe_f32_finite(f3) &&
                f2 > 0.20f && f2 <= 1.001f && f3 > 0.20f && f3 <= 1.001f) {
                uint32_t vw = 0u;
                uint32_t vh = 0u;
                if (opti_probe_f32_near_int(f2 * (float)tex_w + 0.5f, min_w, tex_w, &vw) &&
                    opti_probe_f32_near_int(f3 * (float)tex_h + 0.5f, min_h, tex_h, &vh) &&
                    opti_aspect_matches_display(vw, vh, tex_w, tex_h)) {
                    bmin_offs[bmin_n] = (uint16_t)i;
                    bmin_vw[bmin_n]   = (uint16_t)vw;
                    bmin_vh[bmin_n]   = (uint16_t)vh;
                    bmin_n++;
                }
            }
        }
    }

    if (ext4_n == 0u && inv2_n == 0u && bmin_n == 0u) {
        return;
    }

    /* Pass 2A: score self-anchoring BilinearMinMax4 tuples (View::BufferBilinearUVMinMax /
     * FScreenPassTextureViewportParameters::UVViewportBilinearMin+Max) */
    for (a = 0u; a < bmin_n; ++a) {
        const uint32_t bo       = (uint32_t)bmin_offs[a];
        const uint32_t vw       = (uint32_t)bmin_vw[a];
        const uint32_t vh       = (uint32_t)bmin_vh[a];
        const uint32_t win_lo   = (bo > 36u) ? (bo - 36u) : 0u;
        const uint32_t win_hi   = (bo + 36u < nf) ? (bo + 36u) : (nf - 1u);
        int            has_ext4 = 0;
        int            has_vs4  = 0;
        uint32_t       e;
        uint32_t       k;
        uint32_t       sc;

        for (e = 0u; e < ext4_n; ++e) {
            const uint32_t eo   = (uint32_t)ext4_offs[e];
            const uint32_t diff = (eo >= bo) ? (eo - bo) : (bo - eo);
            if (diff <= 36u) {
                has_ext4 = 1;
                break;
            }
        }
        for (k = win_lo; k + 4u <= win_hi + 1u; ++k) {
            int is_anchor_ext4 = 0;
            for (e = 0u; e < ext4_n; ++e) {
                if (k == (uint32_t)ext4_offs[e]) {
                    is_anchor_ext4 = 1;
                    break;
                }
            }
            if (is_anchor_ext4 && (vw < tex_w || vh < tex_h || ext4_n < 2u)) {
                continue;
            }
            if (opti_probe_f32_abs(opti_probe_rd_f32(buf, k) - (float)vw) <= 0.02f &&
                opti_probe_f32_abs(opti_probe_rd_f32(buf, k + 1u) - (float)vh) <= 0.02f &&
                opti_probe_f32_is_inv(opti_probe_rd_f32(buf, k + 2u), vw) &&
                opti_probe_f32_is_inv(opti_probe_rd_f32(buf, k + 3u), vh)) {
                has_vs4 = 1;
                break;
            }
        }
        sc = (has_ext4 && has_vs4) ? 450u : ((has_ext4 || has_vs4) ? 350u : 250u);
        if (sc > *best_score ||
            (sc == *best_score && (vw > *best_w || (vw == *best_w && vh > *best_h)))) {
            *best_score = sc;
            *best_w     = (uint16_t)vw;
            *best_h     = (uint16_t)vh;
        }
    }

    /* Pass 2B: anchored INV2/EXT4 + UVViewportBilinearMax + independent corroborator
     * (handles PSSL-stripped $Globals where UVViewportBilinearMin was dead-code-stripped) */
    for (a = 0u; a < inv2_n; ++a) {
        const uint32_t ao      = (uint32_t)inv2_offs[a];
        const int      is_ext4 =
            (ao >= 2u &&
             opti_probe_f32_finite(opti_probe_rd_f32(buf, ao - 2u)) &&
             opti_probe_f32_finite(opti_probe_rd_f32(buf, ao - 1u)) &&
             opti_probe_f32_abs(opti_probe_rd_f32(buf, ao - 2u) - (float)tex_w) <= 0.02f &&
             opti_probe_f32_abs(opti_probe_rd_f32(buf, ao - 1u) - (float)tex_h) <= 0.02f)
                ? 1
                : 0;
        const uint32_t ext4_pos = is_ext4 ? (ao - 2u) : 0xFFFFFFFFu;
        const uint32_t win_lo   = (ao > 36u) ? (ao - 36u) : 0u;
        const uint32_t win_hi   = (ao + 36u < nf) ? (ao + 36u) : (nf - 1u);
        uint32_t       j;

        for (j = win_lo; j + 2u <= win_hi + 1u; ++j) {
            const float ux = opti_probe_rd_f32(buf, j);
            const float uy = opti_probe_rd_f32(buf, j + 1u);
            uint32_t    vw = 0u;
            uint32_t    vh = 0u;
            uint32_t    k;
            int         corrob = 0;

            if (j == ao || (is_ext4 && j == ext4_pos)) {
                continue;
            }
            if (!opti_probe_f32_finite(ux) || !opti_probe_f32_finite(uy) ||
                ux <= 0.20f || ux > 1.001f || uy <= 0.20f || uy > 1.001f) {
                continue;
            }
            if (!opti_probe_f32_near_int(ux * (float)tex_w + 0.5f, min_w, tex_w, &vw) ||
                !opti_probe_f32_near_int(uy * (float)tex_h + 0.5f, min_h, tex_h, &vh) ||
                !opti_aspect_matches_display(vw, vh, tex_w, tex_h)) {
                continue;
            }

            for (k = win_lo; k + 2u <= win_hi + 1u; ++k) {
                const float    c0 = opti_probe_rd_f32(buf, k);
                const float    c1 = opti_probe_rd_f32(buf, k + 1u);
                const uint32_t u0 = opti_probe_rd_u32(buf, k);
                const uint32_t u1 = opti_probe_rd_u32(buf, k + 1u);
                if ((k + 1u >= j && k <= j + 1u) || k == ao || (is_ext4 && k == ext4_pos)) {
                    continue;
                }
                if (k + 4u <= win_hi + 1u &&
                    opti_probe_f32_finite(c0) && opti_probe_f32_finite(c1) &&
                    opti_probe_f32_abs(c0 - (float)vw) <= 0.02f &&
                    opti_probe_f32_abs(c1 - (float)vh) <= 0.02f &&
                    opti_probe_f32_is_inv(opti_probe_rd_f32(buf, k + 2u), vw) &&
                    opti_probe_f32_is_inv(opti_probe_rd_f32(buf, k + 3u), vh)) {
                    corrob = 2;
                    break;
                }
                if (corrob < 1) {
                    if ((u0 == vw && u1 == vh) ||
                        (opti_probe_f32_finite(c0) && opti_probe_f32_finite(c1) &&
                         opti_probe_f32_abs(c0 - (float)vw) <= 0.02f &&
                         opti_probe_f32_abs(c1 - (float)vh) <= 0.02f) ||
                        (opti_probe_f32_is_inv(c0, vw) && opti_probe_f32_is_inv(c1, vh))) {
                        corrob = 1;
                    } else if (vw < tex_w && vh < tex_h &&
                               opti_probe_f32_finite(c0) && opti_probe_f32_finite(c1)) {
                        const float exp_ux = (float)vw / (float)tex_w;
                        const float exp_uy = (float)vh / (float)tex_h;
                        if (opti_probe_f32_abs(exp_ux - 0.5f) > 0.01f &&
                            opti_probe_f32_abs(c0 - exp_ux) <= 2.0e-4f &&
                            opti_probe_f32_abs(c1 - exp_uy) <= 2.0e-4f) {
                            corrob = 1;
                        }
                    }
                }
            }
            if (corrob > 0) {
                const uint32_t sc =
                    (corrob == 2) ? (is_ext4 ? 400u : 300u) : (is_ext4 ? 250u : 200u);
                if (sc > *best_score ||
                    (sc == *best_score && (vw > *best_w || (vw == *best_w && vh > *best_h)))) {
                    *best_score = sc;
                    *best_w     = (uint16_t)vw;
                    *best_h     = (uint16_t)vh;
                }
            }
        }
    }
}

static int opti_probe_extract_cb_viewport(OptiProbeWalker *wk,
                                          uint32_t         tex_w,
                                          uint32_t         tex_h,
                                          uint32_t         out_w,
                                          uint32_t         out_h,
                                          uint16_t        *vw_out,
                                          uint16_t        *vh_out) {
    uint32_t min_w;
    uint32_t min_h;
    uint32_t best_score = 0u;
    uint16_t best_w     = 0u;
    uint16_t best_h     = 0u;
    uint32_t ci;

    if (!wk || tex_w < 640u || tex_h < 360u || out_w < tex_w || out_h < tex_h ||
        wk->disp_cb_count == 0u) {
        return 0;
    }
    min_w = (out_w / 3u > 640u) ? (out_w / 3u) : 640u;
    min_h = (out_h / 3u > 360u) ? (out_h / 3u) : 360u;
    if (min_w > tex_w || min_h > tex_h) {
        return 0;
    }

    for (ci = 0u; ci < wk->disp_cb_count; ++ci) {
        const uint64_t base  = wk->disp_cbs[ci].va;
        const uint32_t total = wk->disp_cbs[ci].bytes;
        uint32_t       off   = 0u;
        uint32_t       step;

        if (base == 0u || total < 32u) {
            continue;
        }
        /* Up to 2 overlapped 4096 B chunks (0..4096, 3840..7936) in BSS tbl_scratch */
        for (step = 0u; step < 2u && off < total; ++step) {
            const uint32_t want  = ((total - off) > OPTI_PROBE_TABLE_SCAN_BYTES)
                                       ? OPTI_PROBE_TABLE_SCAN_BYTES
                                       : (total - off);
            const size_t   avail = opti_mem_readable_span(base + (uint64_t)off, (size_t)want);
            if (avail < 32u) {
                break;
            }
            memcpy(wk->tbl_scratch, (const void *)(uintptr_t)(base + (uint64_t)off),
                   (avail > (size_t)want) ? (size_t)want : avail);
            opti_probe_scan_cb_chunk(wk->tbl_scratch,
                                     (uint32_t)((avail > (size_t)want) ? (size_t)want : avail),
                                     tex_w, tex_h, min_w, min_h,
                                     &best_score, &best_w, &best_h);
            if (off + want >= total || total <= OPTI_PROBE_TABLE_SCAN_BYTES) {
                break;
            }
            off = OPTI_PROBE_TABLE_SCAN_BYTES - 256u; /* 256 B overlap prevents tuple split */
        }
    }

    if (best_score == 0u || best_w == 0u || best_h == 0u) {
        return 0;
    }
    if (vw_out) { *vw_out = best_w; }
    if (vh_out) { *vh_out = best_h; }
    return 1;
}

static void opti_probe_scan_cs_ud_table(OptiProbeWalker *wk,
                                        uint64_t         ptr,
                                        int              depth,
                                        size_t           hint_bytes) {
    size_t   scan_cap;
    uint8_t *scratch;
    size_t   avail;
    uint32_t off;
    int      already_seen;

    if (!wk || depth < 0 || depth > 2 ||
        (ptr & 3ull) != 0ull || !opti_mem_is_plausible_addr(ptr)) {
        return;
    }
    already_seen = opti_probe_mark_seen(wk, ptr ^ UINT64_C(0x4000000000000000));
    if (!already_seen) {
        if (wk->max_table_reads > 0u && wk->out && wk->out->total_tables >= wk->max_table_reads) {
            wk->out->truncated = 1u;
            return;
        }
    }

    scan_cap = (depth == 0) ? OPTI_PROBE_TABLE_SCAN_BYTES : OPTI_PROBE_SUB_TABLE_SCAN_BYTES;
    if (hint_bytes >= 32u && hint_bytes < scan_cap) {
        scan_cap = hint_bytes;
    }
    scratch = (depth == 0) ? wk->tbl_scratch : wk->sub_tbl_scratch[depth - 1];

    avail = opti_mem_readable_span(ptr, scan_cap);
    if (avail < 32u) {
        return;
    }
    if (avail > scan_cap) {
        avail = scan_cap;
    }
    memcpy(scratch, (const void *)(uintptr_t)ptr, avail);
    {
        const size_t cb_len = (hint_bytes >= 32u)
                                  ? hint_bytes
                                  : (size_t)((depth == 0) ? OPTI_PROBE_TABLE_SCAN_BYTES : 2048u);
        opti_probe_record_disp_cb(wk, ptr, cb_len);
    }
    if (!already_seen && wk->out) {
        wk->out->total_tables++;
    }

    if (depth <= 1) {
        memset(wk->tsharp_cov[depth], 0, (size_t)((avail + 3u) >> 2));
    }

    /* Scan SRV+UAV T# slots at 4-byte stride (catches 4B/8B/16B aligned T#s in PS5 AGC SRTs) */
    for (off = 0u; off + 32u <= (uint32_t)avail; off += 4u) {
        uint32_t w[8];
        memcpy(w, scratch + off, sizeof(w));
        if (opti_tsharp_is_plausible_2d(w)) {
            opti_probe_record_disp_cand(wk, w, ptr + off);
            if (depth <= 1) {
                uint32_t s4 = off >> 2;
                uint32_t k;
                for (k = 0u; k < 8u && s4 + k < (OPTI_PROBE_TABLE_SCAN_BYTES / 4u); ++k) {
                    wk->tsharp_cov[depth][s4 + k] = 1u;
                }
            }
            off += 28u; /* Loop +4u advances past full 32-byte T# */
        }
    }

    /*
     * 2-level nested SRT & GFX10 V# Uniform Buffer traversal (depth 0 -> 1 -> 2, cap 24/dispatch):
     * Skips any 4-byte slot covered by a valid 2D T# so T# metadata never false-hops.
     */
    if (depth <= 1) {
        for (off = 0u;
             off + 8u <= (uint32_t)avail && wk->disp_nested_srt < OPTI_PROBE_MAX_NESTED_SRT;
             off += 4u) {
            uint32_t slo = 0u;
            uint32_t shi = 0u;
            uint32_t s4  = off >> 2;
            if (wk->tsharp_cov[depth][s4] || wk->tsharp_cov[depth][s4 + 1u]) {
                continue;
            }
            memcpy(&slo, scratch + off, sizeof(slo));
            memcpy(&shi, scratch + off + 4u, sizeof(shi));
            if ((shi >> 16) == 0u) {
                uint64_t sub_ptr = ((uint64_t)shi << 32) | (uint64_t)slo;
                if (sub_ptr != ptr &&
                    (sub_ptr & 7ull) == 0ull &&
                    opti_mem_is_plausible_addr(sub_ptr)
#if defined(__PROSPERO__) || defined(__ORBIS__)
                    && sub_ptr >= UINT64_C(0x100000000) && sub_ptr < UINT64_C(0x10000000000)
#endif
                    && (opti_probe_is_seen(wk, sub_ptr ^ UINT64_C(0x4000000000000000)) ||
                        opti_mem_readable_span(sub_ptr, 32u) >= 32u)) {
                    size_t vb_hint = 0u;
                    /* Also honor GFX10 raw V# UB extent (STRIDE==0, NUM_RECORDS=bytes, FORMAT!=0) */
                    if (off + 16u <= (uint32_t)avail &&
                        !wk->tsharp_cov[depth][s4 + 2u] &&
                        !wk->tsharp_cov[depth][s4 + 3u]) {
                        uint32_t w2 = 0u;
                        uint32_t w3 = 0u;
                        memcpy(&w2, scratch + off + 8u, sizeof(w2));
                        memcpy(&w3, scratch + off + 12u, sizeof(w3));
                        if ((w3 >> 30) == 0u &&
                            (w3 & 0x0FFFu) >= 0x100u &&
                            ((w3 >> 12) & 0x7Fu) != 0u &&
                            w2 >= 32u && w2 <= 65536u) {
                            vb_hint = (size_t)w2;
                        }
                    }
                    wk->disp_nested_srt++;
                    opti_probe_scan_cs_ud_table(wk, sub_ptr, depth + 1, vb_hint);
                    off += 4u; /* Loop +4u advances past 8-byte pointer */
                }
            } else if (off + 16u <= (uint32_t)avail &&
                       !wk->tsharp_cov[depth][s4 + 2u] &&
                       !wk->tsharp_cov[depth][s4 + 3u]) {
                /* GFX10 4-dword V# Uniform Buffer descriptor (STRIDE > 0 or CACHE_SWIZZLE set) */
                uint32_t w2 = 0u;
                uint32_t w3 = 0u;
                memcpy(&w2, scratch + off + 8u, sizeof(w2));
                memcpy(&w3, scratch + off + 12u, sizeof(w3));
                if ((w3 >> 30) == 0u &&
                    (w3 & 0x0FFFu) >= 0x100u &&
                    ((w3 >> 12) & 0x7Fu) != 0u) {
                    uint32_t stride  = (shi >> 16) & 0x3FFFu;
                    uint64_t ext     = (stride > 1u) ? ((uint64_t)stride * (uint64_t)w2) : (uint64_t)w2;
                    uint64_t sub_ptr = ((uint64_t)(shi & 0xFFFFu) << 32) | (uint64_t)slo;
                    if (ext >= 32ull && ext <= 65536ull &&
                        sub_ptr != ptr &&
                        (sub_ptr & 3ull) == 0ull &&
                        opti_mem_is_plausible_addr(sub_ptr)
#if defined(__PROSPERO__) || defined(__ORBIS__)
                        && sub_ptr >= UINT64_C(0x100000000) && sub_ptr < UINT64_C(0x10000000000)
#endif
                        && (opti_probe_is_seen(wk, sub_ptr ^ UINT64_C(0x4000000000000000)) ||
                            opti_mem_readable_span(sub_ptr, 32u) >= 32u)) {
                        wk->disp_nested_srt++;
                        opti_probe_scan_cs_ud_table(wk, sub_ptr, depth + 1, (size_t)ext);
                        off += 12u; /* Loop +4u advances past 16-byte V# */
                    }
                }
            }
        }
    }
}

static void opti_probe_scan_ps_ud_table(OptiProbeWalker *wk, uint64_t ptr) {
    size_t   avail;
    uint32_t off;

    if (!wk || (ptr & 3ull) != 0ull || !opti_mem_is_plausible_addr(ptr)) {
        return;
    }

    /* Live mode: strictly diagnostic PS_UD true-HDR count only (NEVER feeds compute splice!) */
    if (wk->max_table_reads > 0u) {
        if (wk->queue_kind != (uint8_t)OPTI_SPLICE_QUEUE_DCB ||
            wk->ps_diag_tables >= OPTI_PROBE_PS_DIAG_TBL_CAP) {
            return;
        }
        if (opti_probe_mark_seen(wk, ptr ^ UINT64_C(0x2000000000000000))) {
            return;
        }
        avail = opti_mem_readable_span(ptr, OPTI_PROBE_SUB_TABLE_SCAN_BYTES);
        if (avail < 32u) {
            return;
        }
        if (avail > OPTI_PROBE_SUB_TABLE_SCAN_BYTES) {
            avail = OPTI_PROBE_SUB_TABLE_SCAN_BYTES;
        }
        memcpy(wk->sub_tbl_scratch[0], (const void *)(uintptr_t)ptr, avail);
        wk->ps_diag_tables++;
        for (off = 0u; off + 32u <= (uint32_t)avail; off += 16u) {
            uint32_t w[8];
            memcpy(w, wk->sub_tbl_scratch[0] + off, sizeof(w));
            if (opti_tsharp_is_plausible_2d(w)) {
                uint32_t tw  = opti_tsharp_width(w);
                uint32_t th  = opti_tsharp_height(w);
                uint32_t fmt = opti_tsharp_format(w);
                if (opti_fmt_is_true_hdr(fmt) && tw >= 960u && th >= 540u && tw != th) {
                    wk->cs_diag.cnt_ps_hdr++;
                }
            }
        }
        return;
    }

    if (!wk->out) {
        return;
    }
    if (opti_probe_mark_seen(wk, ptr ^ UINT64_C(0x4000000000000000))) {
        return;
    }
    avail = opti_mem_readable_span(ptr, OPTI_PROBE_TABLE_SCAN_BYTES);
    if (avail < 32u) {
        return;
    }
    if (avail > OPTI_PROBE_TABLE_SCAN_BYTES) {
        avail = OPTI_PROBE_TABLE_SCAN_BYTES;
    }
    memcpy(wk->tbl_scratch, (const void *)(uintptr_t)ptr, avail);
    wk->out->total_tables++;

    for (off = 0u; off + 32u <= (uint32_t)avail; off += 16u) {
        uint32_t w[8];
        memcpy(w, wk->tbl_scratch + off, sizeof(w));
        opti_probe_record_candidate_ex(wk, w, ptr + off, (uint8_t)OPTI_ROLE_UNKNOWN, 0.0f);
    }
}

static void opti_probe_update_sticky(OptiProbeStickySlot       slots[OPTI_PROBE_STICKY_SLOTS],
                                     const OptiProbeCandidate *c,
                                     uint32_t                  display_w,
                                     uint32_t                  display_h,
                                     uint32_t                  gx,
                                     uint16_t                  gy16,
                                     uint64_t                  src_pgm) {
    uint32_t i;
    uint16_t w;
    uint16_t h;
    int      empty_i = -1;
    int      evict_i = 0;

    if (!slots || !c || !c->desc.valid || c->confidence < 0.80f ||
        c->width < 640u || c->height < 360u || c->width == c->height ||
        !opti_aspect_matches_display(c->width, c->height, display_w, display_h)) {
        return;
    }
    w = (uint16_t)(c->width > 65535u ? 65535u : c->width);
    h = (uint16_t)(c->height > 65535u ? 65535u : c->height);

    for (i = 0u; i < OPTI_PROBE_STICKY_SLOTS; ++i) {
        if (slots[i].valid && slots[i].width == w && slots[i].height == h) {
            /* Strict '>' prevents late conditional passes from clobbering the main Depth/MV producer! */
            if (c->confidence > slots[i].confidence) {
                slots[i].fmt        = (uint16_t)(c->data_format & 0xFFFFu);
                slots[i].src_gx     = gx;
                slots[i].src_gy     = gy16;
                slots[i].src_pgm    = src_pgm;
                slots[i].confidence = c->confidence;
                slots[i].base_va    = opti_tsharp_base_addr(c->desc.words);
                slots[i].desc       = c->desc;
            }
            return;
        }
        if (!slots[i].valid && empty_i < 0) {
            empty_i = (int)i;
        }
        if (slots[i].valid &&
            (slots[i].confidence < slots[evict_i].confidence ||
             (slots[i].confidence == slots[evict_i].confidence &&
              slots[i].width < slots[evict_i].width))) {
            evict_i = (int)i;
        }
    }

    {
        int dst_i = (empty_i >= 0) ? empty_i : evict_i;
        if (empty_i < 0 && c->width < slots[dst_i].width && c->confidence <= slots[dst_i].confidence) {
            return;
        }
        slots[dst_i].valid      = 1u;
        slots[dst_i].width      = w;
        slots[dst_i].height     = h;
        slots[dst_i].fmt        = (uint16_t)(c->data_format & 0xFFFFu);
        slots[dst_i].src_gx     = gx;
        slots[dst_i].src_gy     = gy16;
        slots[dst_i].src_pgm    = src_pgm;
        slots[dst_i].confidence = c->confidence;
        slots[dst_i].base_va    = opti_tsharp_base_addr(c->desc.words);
        slots[dst_i].desc       = c->desc;
    }
}

static const OptiProbeStickySlot *opti_probe_find_sticky_depth(const OptiProbeWalker *wk,
                                                               uint32_t               col_w,
                                                               uint32_t               col_h,
                                                               uint32_t               out_w,
                                                               uint32_t               out_h) {
    const OptiProbeStickySlot *exact    = NULL;
    const OptiProbeStickySlot *fallback = NULL;
    uint32_t                   i;
    for (i = 0u; i < OPTI_PROBE_STICKY_SLOTS; ++i) {
        const OptiProbeStickySlot *s = &wk->sticky_depth[i];
        if (!s->valid || !s->desc.valid) {
            continue;
        }
        if (s->width == col_w && s->height == col_h) {
            if (!exact || s->confidence >= exact->confidence) {
                exact = s;
            }
        } else if (s->width <= out_w && s->height <= out_h &&
                   opti_aspect_matches_display(s->width, s->height, col_w, col_h)) {
            if (!fallback || s->width > fallback->width ||
                (s->width == fallback->width && s->confidence >= fallback->confidence)) {
                fallback = s;
            }
        }
    }
    return exact ? exact : fallback;
}

static const OptiProbeStickySlot *opti_probe_find_sticky_mv(const OptiProbeWalker *wk,
                                                            uint32_t               col_w,
                                                            uint32_t               col_h,
                                                            uint32_t               out_w,
                                                            uint32_t               out_h) {
    const OptiProbeStickySlot *exact   = NULL;
    const OptiProbeStickySlot *disp_fb = NULL;
    uint32_t                   i;
    for (i = 0u; i < OPTI_PROBE_STICKY_SLOTS; ++i) {
        const OptiProbeStickySlot *s = &wk->sticky_mv[i];
        if (!s->valid || !s->desc.valid) {
            continue;
        }
        if (s->width == col_w && s->height == col_h) {
            if (!exact || s->confidence >= exact->confidence) {
                exact = s;
            }
        } else if (s->width == out_w && s->height == out_h) {
            if (!disp_fb || s->confidence >= disp_fb->confidence) {
                disp_fb = s;
            }
        }
    }
    return exact ? exact : disp_fb;
}

static int opti_probe_color_matches_render_dims(const OptiProbeWalker *wk,
                                                int                    dep_idx,
                                                int                    mv_idx,
                                                uint32_t               w,
                                                uint32_t               h) {
    uint32_t i;
    if (dep_idx >= 0 && wk->disp_cands[dep_idx].width == w && wk->disp_cands[dep_idx].height == h) {
        return 1;
    }
    if (mv_idx >= 0 && wk->disp_cands[mv_idx].width == w && wk->disp_cands[mv_idx].height == h) {
        return 1;
    }
    for (i = 0u; i < OPTI_PROBE_STICKY_SLOTS; ++i) {
        if (wk->sticky_depth[i].valid &&
            wk->sticky_depth[i].width == w && wk->sticky_depth[i].height == h) {
            return 1;
        }
        if (wk->sticky_mv[i].valid &&
            wk->sticky_mv[i].width == w && wk->sticky_mv[i].height == h) {
            return 1;
        }
    }
    return 0;
}

static void opti_probe_fill_top_disp(OptiProbeTopDisp      *dst,
                                     const OptiProbeWalker *wk,
                                     uint32_t               call_depth,
                                     uint32_t               gx,
                                     uint16_t               gy16,
                                     uint16_t               gz16,
                                     uint32_t               score,
                                     int                    prefer_hdr) {
    uint8_t  picked[OPTI_PROBE_DISP_CAND_CAP];
    uint32_t max_cands = prefer_hdr ? 8u : 6u;
    uint32_t k;
    uint32_t i;

    memset(picked, 0, sizeof(picked));
    dst->valid       = 1u;
    dst->queue_kind  = wk->queue_kind;
    dst->call_depth  = (uint8_t)(call_depth > 255u ? 255u : call_depth);
    dst->gx          = gx;
    dst->gy          = gy16;
    dst->gz          = gz16;
    dst->total_cands = (uint16_t)(wk->disp_cand_count > 65535u ? 65535u : wk->disp_cand_count);
    dst->score       = score;
    dst->cand_count  = 0u;
    memcpy(dst->ud, wk->cs_ud_val, sizeof(dst->ud));

    for (k = 0u; k < max_cands && k < wk->disp_cand_count; ++k) {
        int best_ci = -1;
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            if (picked[i]) {
                continue;
            }
            if (prefer_hdr) {
                uint32_t dj;
                int      dup = 0;
                uint16_t cw  = (uint16_t)(wk->disp_cands[i].width > 65535u ? 65535u : wk->disp_cands[i].width);
                uint16_t ch  = (uint16_t)(wk->disp_cands[i].height > 65535u ? 65535u : wk->disp_cands[i].height);
                uint16_t cf  = (uint16_t)(wk->disp_cands[i].data_format & 0xFFFFu);
                for (dj = 0u; dj < dst->cand_count; ++dj) {
                    if (dst->cands[dj].width == cw &&
                        dst->cands[dj].height == ch &&
                        dst->cands[dj].fmt == cf) {
                        dup = 1;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
            }
            if (best_ci < 0) {
                best_ci = (int)i;
            } else if (prefer_hdr) {
                const OptiProbeCandidate *c = &wk->disp_cands[i];
                const OptiProbeCandidate *b = &wk->disp_cands[best_ci];
                int c_hdr = (opti_fmt_is_true_hdr(c->data_format) &&
                             c->width <= 4096u && c->height <= 2160u &&
                             opti_aspect_matches_display(c->width, c->height, wk->display_w, wk->display_h));
                int b_hdr = (opti_fmt_is_true_hdr(b->data_format) &&
                             b->width <= 4096u && b->height <= 2160u &&
                             opti_aspect_matches_display(b->width, b->height, wk->display_w, wk->display_h));
                int c_pri = c_hdr
                                ? 2
                                : ((c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH ||
                                    c->inferred_role == (uint8_t)OPTI_ROLE_MV)
                                       ? 1
                                       : 0);
                int b_pri = b_hdr
                                ? 2
                                : ((b->inferred_role == (uint8_t)OPTI_ROLE_DEPTH ||
                                    b->inferred_role == (uint8_t)OPTI_ROLE_MV)
                                       ? 1
                                       : 0);
                if (c_pri > b_pri ||
                    (c_pri == b_pri && c->width > b->width) ||
                    (c_pri == b_pri && c->width == b->width && c->confidence > b->confidence)) {
                    best_ci = (int)i;
                }
            } else if (wk->disp_cands[i].confidence > wk->disp_cands[best_ci].confidence) {
                best_ci = (int)i;
            }
        }
        if (best_ci < 0) {
            break;
        }
        picked[best_ci] = 1u;
        dst->cands[dst->cand_count].width =
            (uint16_t)(wk->disp_cands[best_ci].width > 65535u ? 65535u : wk->disp_cands[best_ci].width);
        dst->cands[dst->cand_count].height =
            (uint16_t)(wk->disp_cands[best_ci].height > 65535u ? 65535u : wk->disp_cands[best_ci].height);
        dst->cands[dst->cand_count].fmt =
            (uint16_t)(wk->disp_cands[best_ci].data_format & 0xFFFFu);
        dst->cand_count++;
    }
}

static void opti_probe_record_filt_grid(OptiProbeFiltGrid top[3],
                                        uint32_t          gx,
                                        uint32_t          gy,
                                        uint32_t          gz) {
    uint64_t tg64;
    uint32_t tg;
    uint16_t gx16;
    uint16_t gy16;
    uint16_t gz16;
    uint32_t i;
    uint32_t min_i = 0u;

    if (!top || gx == 0u || gy == 0u || gz == 0u) {
        return;
    }
    tg64 = (uint64_t)gx * (uint64_t)gy * (uint64_t)gz;
    if (tg64 < 1000ull) {
        return;
    }
    tg   = (tg64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)tg64;
    gx16 = (uint16_t)(gx > 65535u ? 65535u : gx);
    gy16 = (uint16_t)(gy > 65535u ? 65535u : gy);
    gz16 = (uint16_t)(gz > 65535u ? 65535u : gz);

    for (i = 0u; i < 3u; ++i) {
        if (top[i].total_tg > 0u &&
            top[i].gx == gx16 && top[i].gy == gy16 && top[i].gz == gz16) {
            if (tg > top[i].total_tg) {
                top[i].total_tg = tg;
            }
            return;
        }
        if (top[i].total_tg < top[min_i].total_tg) {
            min_i = i;
        }
    }
    if (tg > top[min_i].total_tg) {
        top[min_i].gx       = gx16;
        top[min_i].gy       = gy16;
        top[min_i].gz       = gz16;
        top[min_i].total_tg = tg;
        /* Keep top[0..2] sorted descending by total_tg */
        for (i = 0u; i < 2u; ++i) {
            uint32_t j;
            for (j = i + 1u; j < 3u; ++j) {
                if (top[j].total_tg > top[i].total_tg) {
                    OptiProbeFiltGrid tmp = top[i];
                    top[i]                = top[j];
                    top[j]                = tmp;
                }
            }
        }
    }
}

static void opti_probe_merge_cs_diag(OptiProbeCsDiag *dst, const OptiProbeCsDiag *src) {
    uint32_t fi;
    if (!dst || !src) {
        return;
    }
    dst->cnt_dir         += src->cnt_dir;
    dst->cnt_ind         += src->cnt_ind;
    dst->cnt_filt        += src->cnt_filt;
    dst->cnt_1d          += src->cnt_1d;
    dst->cnt_sh76        += src->cnt_sh76;
    dst->cnt_sh9b        += src->cnt_sh9b;
    dst->cnt_sh77        += src->cnt_sh77;
    dst->cnt_sh63_contig += src->cnt_sh63_contig;
    dst->cnt_cs_writes   += src->cnt_cs_writes;
    dst->cnt_ps_hdr      += src->cnt_ps_hdr;
    if (src->diag_ud_valid &&
        (!dst->diag_ud_valid || src->diag_ud_score >= dst->diag_ud_score)) {
        dst->diag_ud_valid = 1u;
        dst->diag_ud_score = src->diag_ud_score;
        memcpy(dst->diag_ud, src->diag_ud, sizeof(dst->diag_ud));
    }
    for (fi = 0u; fi < 3u; ++fi) {
        if (src->filt_top[fi].total_tg > 0u) {
            opti_probe_record_filt_grid(dst->filt_top,
                                        src->filt_top[fi].gx,
                                        src->filt_top[fi].gy,
                                        src->filt_top[fi].gz);
        }
    }
}

static void opti_probe_scan_disp_cands(OptiProbeWalker *wk) {
    uint32_t r;
    uint8_t  inline_used[OPTI_SH_CS_UD_COUNT];

    wk->disp_cand_count = 0u;
    wk->disp_cb_count   = 0u;
    wk->disp_nested_srt = 0u;
    memset(inline_used, 0, sizeof(inline_used));

    for (r = 0u; r + 8u <= OPTI_SH_CS_UD_COUNT; ++r) {
        if (wk->cs_ud_have[r] && wk->cs_ud_have[r + 1u] &&
            wk->cs_ud_have[r + 2u] && wk->cs_ud_have[r + 3u] &&
            wk->cs_ud_have[r + 4u] && wk->cs_ud_have[r + 5u] &&
            wk->cs_ud_have[r + 6u] && wk->cs_ud_have[r + 7u] &&
            opti_tsharp_is_plausible_2d(&wk->cs_ud_val[r])) {
            uint32_t k;
            opti_probe_record_disp_cand(wk, &wk->cs_ud_val[r], 0u);
            for (k = 0u; k < 8u; ++k) {
                inline_used[r + k] = 1u;
            }
            r += 7u;
        }
    }

    for (r = 0u; r + 1u < OPTI_SH_CS_UD_COUNT; ++r) {
        if (inline_used[r] || inline_used[r + 1u]) {
            continue;
        }
        if (wk->cs_ud_have[r] && wk->cs_ud_have[r + 1u]) {
            uint32_t lo     = wk->cs_ud_val[r];
            uint32_t hi     = wk->cs_ud_val[r + 1u];
            int      clean  = ((hi >> 16) == 0u);
            int      masked = (!clean && (hi & 0xFFFFu) != 0u);
            if (clean || masked) {
                uint64_t ptr = ((uint64_t)(hi & 0xFFFFu) << 32) | (uint64_t)lo;
                int      ok  = ((ptr & 3ull) == 0ull && opti_mem_is_plausible_addr(ptr));
#if defined(__PROSPERO__) || defined(__ORBIS__)
                if (masked &&
                    (ptr < UINT64_C(0x100000000) || ptr >= UINT64_C(0x10000000000))) {
                    ok = 0;
                }
#endif
                if (ok) {
                    if (r + 3u < OPTI_SH_CS_UD_COUNT &&
                        !inline_used[r + 2u] && !inline_used[r + 3u] &&
                        wk->cs_ud_have[r + 2u] && wk->cs_ud_have[r + 3u]) {
                        const uint32_t w2 = wk->cs_ud_val[r + 2u];
                        const uint32_t w3 = wk->cs_ud_val[r + 3u];
                        if ((w3 >> 30) == 0u &&
                            (w3 & 0x0FFFu) >= 0x100u &&
                            ((w3 >> 12) & 0x7Fu) != 0u) {
                            const uint32_t stride = (hi >> 16) & 0x3FFFu;
                            const uint64_t ext    = (stride > 1u)
                                                        ? ((uint64_t)stride * (uint64_t)w2)
                                                        : (uint64_t)w2;
                            if (ext > (uint64_t)OPTI_PROBE_TABLE_SCAN_BYTES && ext <= 65536ull) {
                                opti_probe_record_disp_cb(wk, ptr, (size_t)ext);
                            }
                        }
                    }
                    opti_probe_scan_cs_ud_table(wk, ptr, 0, 0u);
                    ++r; /* Consume high dword so we never splice hi(A) with lo(B) */
                }
            }
        }
    }
}

static void opti_probe_census_add_hdr(OptiProbeCensusHdr arr[4],
                                      uint32_t           gx,
                                      uint16_t           gy,
                                      uint16_t           gz,
                                      uint8_t            n_hdr,
                                      uint32_t           min_w,
                                      uint32_t           min_h,
                                      uint32_t           max_w,
                                      uint32_t           max_h,
                                      uint8_t            has_d,
                                      uint8_t            has_m,
                                      uint16_t           add_hits) {
    uint32_t i;
    int      empty_i = -1;
    uint32_t evict_i = 0u;
    uint16_t mw16 = (uint16_t)(min_w > 65535u ? 65535u : min_w);
    uint16_t mh16 = (uint16_t)(min_h > 65535u ? 65535u : min_h);
    uint16_t xw16 = (uint16_t)(max_w > 65535u ? 65535u : max_w);
    uint16_t xh16 = (uint16_t)(max_h > 65535u ? 65535u : max_h);

    for (i = 0u; i < 4u; ++i) {
        if (arr[i].valid) {
            if (arr[i].gx == gx && arr[i].gy == gy && arr[i].gz == gz) {
                uint32_t nh = (uint32_t)arr[i].hits + (uint32_t)add_hits;
                arr[i].hits = (uint16_t)(nh > 65535u ? 65535u : nh);
                if (n_hdr > arr[i].n_hdr) { arr[i].n_hdr = n_hdr; }
                if (mw16 > 0u && (arr[i].min_w == 0u || mw16 < arr[i].min_w)) {
                    arr[i].min_w = mw16;
                    arr[i].min_h = mh16;
                }
                if (xw16 > arr[i].max_w) {
                    arr[i].max_w = xw16;
                    arr[i].max_h = xh16;
                }
                if (has_d) { arr[i].has_d = 1u; }
                if (has_m) { arr[i].has_m = 1u; }
                return;
            }
            if (arr[i].hits < arr[evict_i].hits ||
                (arr[i].hits == arr[evict_i].hits && arr[i].max_w < arr[evict_i].max_w)) {
                evict_i = i;
            }
        } else if (empty_i < 0) {
            empty_i = (int)i;
        }
    }
    if (empty_i >= 0 || add_hits > arr[evict_i].hits ||
        (add_hits == arr[evict_i].hits && xw16 > arr[evict_i].max_w)) {
        uint32_t dst = (empty_i >= 0) ? (uint32_t)empty_i : evict_i;
        arr[dst].gx    = gx;
        arr[dst].gy    = gy;
        arr[dst].gz    = gz;
        arr[dst].hits  = add_hits;
        arr[dst].min_w = mw16;
        arr[dst].min_h = mh16;
        arr[dst].max_w = xw16;
        arr[dst].max_h = xh16;
        arr[dst].n_hdr = n_hdr;
        arr[dst].has_d = has_d;
        arr[dst].has_m = has_m;
        arr[dst].valid = 1u;
    }
}

static void opti_probe_census_add_cl(OptiProbeCensusCl arr[2],
                                     uint32_t          gx,
                                     uint16_t          gy,
                                     uint32_t          col_w,
                                     uint32_t          col_h,
                                     uint32_t          col_fmt,
                                     uint32_t          out_w,
                                     uint32_t          out_h,
                                     uint32_t          out_fmt,
                                     uint16_t          add_hits) {
    uint32_t i;
    int      empty_i = -1;
    uint32_t evict_i = 0u;
    uint16_t cw16 = (uint16_t)(col_w > 65535u ? 65535u : col_w);
    uint16_t ch16 = (uint16_t)(col_h > 65535u ? 65535u : col_h);
    uint16_t cf16 = (uint16_t)(col_fmt & 0xFFFFu);
    uint16_t ow16 = (uint16_t)(out_w > 65535u ? 65535u : out_w);
    uint16_t oh16 = (uint16_t)(out_h > 65535u ? 65535u : out_h);
    uint16_t of16 = (uint16_t)(out_fmt & 0xFFFFu);

    for (i = 0u; i < 2u; ++i) {
        if (arr[i].valid) {
            if (arr[i].gx == gx && arr[i].gy == gy) {
                uint32_t nh = (uint32_t)arr[i].hits + (uint32_t)add_hits;
                arr[i].hits    = (uint16_t)(nh > 65535u ? 65535u : nh);
                arr[i].col_w   = cw16;
                arr[i].col_h   = ch16;
                arr[i].col_fmt = cf16;
                arr[i].out_w   = ow16;
                arr[i].out_h   = oh16;
                arr[i].out_fmt = of16;
                return;
            }
            if (arr[i].hits < arr[evict_i].hits ||
                (arr[i].hits == arr[evict_i].hits && arr[i].out_w < arr[evict_i].out_w)) {
                evict_i = i;
            }
        } else if (empty_i < 0) {
            empty_i = (int)i;
        }
    }
    if (empty_i >= 0 || add_hits > arr[evict_i].hits ||
        (add_hits == arr[evict_i].hits && ow16 > arr[evict_i].out_w)) {
        uint32_t dst = (empty_i >= 0) ? (uint32_t)empty_i : evict_i;
        arr[dst].gx      = gx;
        arr[dst].gy      = gy;
        arr[dst].hits    = add_hits;
        arr[dst].col_w   = cw16;
        arr[dst].col_h   = ch16;
        arr[dst].col_fmt = cf16;
        arr[dst].out_w   = ow16;
        arr[dst].out_h   = oh16;
        arr[dst].out_fmt = of16;
        arr[dst].valid   = 1u;
    }
}

static int opti_probe_gp_acb_better(const OptiProbeGpLocAcb *a, const OptiProbeGpLocAcb *b) {
    if (a->is_4k_cross != b->is_4k_cross) { return a->is_4k_cross > b->is_4k_cross; }
    if (a->max_w != b->max_w)             { return a->max_w > b->max_w; }
    if (a->hits != b->hits)               { return a->hits > b->hits; }
    return a->n_hdr > b->n_hdr;
}

static void opti_probe_gp_loc_add_acb(OptiProbeGpLocAcb arr[4],
                                      uint32_t          gx,
                                      uint16_t          gy,
                                      uint16_t          gz,
                                      uint8_t           n_hdr,
                                      uint32_t          min_w,
                                      uint32_t          min_h,
                                      uint32_t          max_w,
                                      uint32_t          max_h,
                                      uint32_t          max_fmt,
                                      uint8_t           has_d,
                                      uint8_t           has_m,
                                      uint8_t           is_4k_cross,
                                      uint16_t          add_hits) {
    OptiProbeGpLocAcb cur;
    uint32_t          i;
    int               empty_i = -1;
    uint32_t          worst_i = 0u;

    memset(&cur, 0, sizeof(cur));
    cur.gx          = gx;
    cur.gy          = gy;
    cur.gz          = gz;
    cur.hits        = add_hits;
    cur.min_w       = (uint16_t)(min_w > 65535u ? 65535u : min_w);
    cur.min_h       = (uint16_t)(min_h > 65535u ? 65535u : min_h);
    cur.max_w       = (uint16_t)(max_w > 65535u ? 65535u : max_w);
    cur.max_h       = (uint16_t)(max_h > 65535u ? 65535u : max_h);
    cur.max_fmt     = (uint16_t)(max_fmt & 0xFFFFu);
    cur.n_hdr       = n_hdr;
    cur.has_d       = has_d ? 1u : 0u;
    cur.has_m       = has_m ? 1u : 0u;
    cur.is_4k_cross = is_4k_cross ? 1u : 0u;
    cur.valid       = 1u;

    for (i = 0u; i < 4u; ++i) {
        if (arr[i].valid) {
            if (arr[i].gx == gx && arr[i].gy == gy && arr[i].gz == gz) {
                uint32_t nh = (uint32_t)arr[i].hits + (uint32_t)add_hits;
                arr[i].hits = (uint16_t)(nh > 65535u ? 65535u : nh);
                if (n_hdr > arr[i].n_hdr) { arr[i].n_hdr = n_hdr; }
                if (has_d) { arr[i].has_d = 1u; }
                if (has_m) { arr[i].has_m = 1u; }
                if (cur.is_4k_cross > arr[i].is_4k_cross ||
                    (cur.is_4k_cross == arr[i].is_4k_cross && cur.max_w >= arr[i].max_w)) {
                    arr[i].is_4k_cross = cur.is_4k_cross;
                    arr[i].min_w       = cur.min_w;
                    arr[i].min_h       = cur.min_h;
                    arr[i].max_w       = cur.max_w;
                    arr[i].max_h       = cur.max_h;
                    arr[i].max_fmt     = cur.max_fmt;
                }
                return;
            }
            if (opti_probe_gp_acb_better(&arr[worst_i], &arr[i])) {
                worst_i = i;
            }
        } else if (empty_i < 0) {
            empty_i = (int)i;
        }
    }
    if (empty_i >= 0) {
        arr[empty_i] = cur;
    } else if (opti_probe_gp_acb_better(&cur, &arr[worst_i])) {
        arr[worst_i] = cur;
    }
}

static int opti_probe_gp_dcb4k_better(const OptiProbeGpLocDcb4k *a, const OptiProbeGpLocDcb4k *b) {
    int a_hdr = opti_fmt_is_true_hdr(a->out_fmt);
    int b_hdr = opti_fmt_is_true_hdr(b->out_fmt);
    if (a->hits != b->hits)   { return a->hits > b->hits; }
    if (a_hdr != b_hdr)       { return a_hdr > b_hdr; }
    if (a->out_w != b->out_w) { return a->out_w > b->out_w; }
    return a->col_w > b->col_w;
}

static void opti_probe_gp_loc_add_dcb4k(OptiProbeGpLocDcb4k arr[4],
                                        uint32_t            gx,
                                        uint16_t            gy,
                                        uint16_t            gz,
                                        uint32_t            col_w,
                                        uint32_t            col_h,
                                        uint32_t            col_fmt,
                                        uint32_t            out_w,
                                        uint32_t            out_h,
                                        uint32_t            out_fmt,
                                        uint8_t             has_d,
                                        uint8_t             has_m,
                                        uint16_t            add_hits) {
    OptiProbeGpLocDcb4k cur;
    uint32_t            i;
    int                 empty_i = -1;
    uint32_t            worst_i = 0u;

    memset(&cur, 0, sizeof(cur));
    cur.gx      = gx;
    cur.gy      = gy;
    cur.gz      = gz;
    cur.hits    = add_hits;
    cur.col_w   = (uint16_t)(col_w > 65535u ? 65535u : col_w);
    cur.col_h   = (uint16_t)(col_h > 65535u ? 65535u : col_h);
    cur.col_fmt = (uint16_t)(col_fmt & 0xFFFFu);
    cur.out_w   = (uint16_t)(out_w > 65535u ? 65535u : out_w);
    cur.out_h   = (uint16_t)(out_h > 65535u ? 65535u : out_h);
    cur.out_fmt = (uint16_t)(out_fmt & 0xFFFFu);
    cur.has_d   = has_d ? 1u : 0u;
    cur.has_m   = has_m ? 1u : 0u;
    cur.valid   = 1u;

    for (i = 0u; i < 4u; ++i) {
        if (arr[i].valid) {
            if (arr[i].gx == gx && arr[i].gy == gy && arr[i].gz == gz) {
                uint32_t nh = (uint32_t)arr[i].hits + (uint32_t)add_hits;
                arr[i].hits = (uint16_t)(nh > 65535u ? 65535u : nh);
                if (has_d) { arr[i].has_d = 1u; }
                if (has_m) { arr[i].has_m = 1u; }
                if (opti_fmt_is_true_hdr(cur.out_fmt) >= opti_fmt_is_true_hdr(arr[i].out_fmt) &&
                    cur.out_w >= arr[i].out_w) {
                    arr[i].col_w   = cur.col_w;
                    arr[i].col_h   = cur.col_h;
                    arr[i].col_fmt = cur.col_fmt;
                    arr[i].out_w   = cur.out_w;
                    arr[i].out_h   = cur.out_h;
                    arr[i].out_fmt = cur.out_fmt;
                }
                return;
            }
            if (opti_probe_gp_dcb4k_better(&arr[worst_i], &arr[i])) {
                worst_i = i;
            }
        } else if (empty_i < 0) {
            empty_i = (int)i;
        }
    }
    if (empty_i >= 0) {
        arr[empty_i] = cur;
    } else if (opti_probe_gp_dcb4k_better(&cur, &arr[worst_i])) {
        arr[worst_i] = cur;
    }
}

static void opti_probe_gp_loc_merge_2064(OptiProbeGpLoc2064       *dst,
                                         const OptiProbeGpLoc2064 *src) {
    if (!dst || !src || !src->valid) {
        return;
    }
    if (!dst->valid) {
        *dst = *src;
        return;
    }
    if (dst->gx == src->gx) {
        uint32_t nh = (uint32_t)dst->hits + (uint32_t)src->hits;
        uint16_t h16 = (uint16_t)(nh > 65535u ? 65535u : nh);
        if (src->n_hdr >= dst->n_hdr) {
            *dst = *src;
        }
        dst->hits = h16;
    } else if (src->n_hdr > dst->n_hdr ||
               (src->n_hdr == dst->n_hdr && src->hits > dst->hits)) {
        *dst = *src;
    }
}

static void opti_probe_gp_loc_merge_ps(OptiProbeGpLocPs       *dst,
                                       const OptiProbeGpLocPs *src) {
    if (!dst || !src) {
        return;
    }
    dst->draws     += src->draws;
    dst->d4k       += src->d4k;
    dst->hdr_draws += src->hdr_draws;
    if (!src->valid || src->best_m == 0u) {
        return;
    }
    if (!dst->valid || src->best_m > dst->best_m) {
        dst->col_w     = src->col_w;
        dst->col_h     = src->col_h;
        dst->col_fmt   = src->col_fmt;
        dst->out_w     = src->out_w;
        dst->out_h     = src->out_h;
        dst->out_fmt   = src->out_fmt;
        dst->best_hits = src->best_hits;
        dst->best_m    = src->best_m;
        dst->out_is_cb = src->out_is_cb;
        dst->valid     = 1u;
    } else if (src->best_m == dst->best_m) {
        if (src->col_w == dst->col_w && src->out_w == dst->out_w &&
            src->out_is_cb == dst->out_is_cb) {
            uint32_t nh = (uint32_t)dst->best_hits + (uint32_t)src->best_hits;
            dst->best_hits = (uint16_t)(nh > 65535u ? 65535u : nh);
        } else if (src->col_w > dst->col_w ||
                   (src->col_w == dst->col_w && src->out_w > dst->out_w)) {
            dst->col_w     = src->col_w;
            dst->col_h     = src->col_h;
            dst->col_fmt   = src->col_fmt;
            dst->out_w     = src->out_w;
            dst->out_h     = src->out_h;
            dst->out_fmt   = src->out_fmt;
            dst->best_hits = src->best_hits;
            dst->out_is_cb = src->out_is_cb;
        }
    }
}

static void opti_probe_gp_loc_merge(OptiProbeGpLocator       *dst,
                                    const OptiProbeGpLocator *src,
                                    uint32_t                  qidx,
                                    uint32_t                  ib_hops_done,
                                    uint32_t                  walk_truncated) {
    uint32_t i;
    if (!dst || !src) {
        return;
    }
    if (qidx == 1u) {
        dst->acb_walks++;
        dst->acb_disps += src->acb_disps;
        for (i = 0u; i < 4u; ++i) {
            if (src->acb_h[i].valid) {
                const OptiProbeGpLocAcb *e = &src->acb_h[i];
                opti_probe_gp_loc_add_acb(dst->acb_h, e->gx, e->gy, e->gz, e->n_hdr,
                                          e->min_w, e->min_h, e->max_w, e->max_h, e->max_fmt,
                                          e->has_d, e->has_m, e->is_4k_cross, e->hits);
            }
        }
    } else {
        uint16_t hops16 = (ib_hops_done > 65535u) ? 65535u : (uint16_t)ib_hops_done;
        dst->dcb_walks++;
        if (hops16 > dst->max_ib_hops) {
            dst->max_ib_hops = hops16;
        }
        if (walk_truncated != 0u) {
            dst->any_trunc = 1u;
        }
        for (i = 0u; i < 4u; ++i) {
            if (src->dcb_4k[i].valid) {
                const OptiProbeGpLocDcb4k *e = &src->dcb_4k[i];
                opti_probe_gp_loc_add_dcb4k(dst->dcb_4k, e->gx, e->gy, e->gz,
                                            e->col_w, e->col_h, e->col_fmt,
                                            e->out_w, e->out_h, e->out_fmt,
                                            e->has_d, e->has_m, e->hits);
            }
        }
        opti_probe_gp_loc_merge_ps(&dst->ps, &src->ps);
        opti_probe_gp_loc_merge_2064(&dst->d2064, &src->d2064);
    }
}

static void opti_probe_record_hdr_disp_and_ud(OptiProbeWalker *wk,
                                              uint32_t         call_depth,
                                              uint32_t         gx,
                                              uint16_t         gy16,
                                              uint16_t         gz16,
                                              int              roles_present,
                                              int              dispatch_covers_out) {
    uint64_t hdr_bases[8];
    uint32_t hdr_distinct     = 0u;
    uint32_t min_hdr_w        = 0xFFFFFFFFu;
    uint32_t min_hdr_h        = 0u;
    uint32_t max_hdr_w        = 0u;
    uint32_t max_hdr_h        = 0u;
    uint32_t max_hdr_fmt      = 0u;
    uint8_t  has_disp_hdr     = 0u;
    uint32_t sub_hdr_w        = 0u;
    uint32_t sub_hdr_h        = 0u;
    uint32_t sub_hdr_fmt      = 0u;
    uint64_t sub_hdr_base     = 0u;
    uint32_t disp_out_w       = 0u;
    uint32_t disp_out_h       = 0u;
    uint32_t disp_out_fmt     = 0u;
    int      disp_out_prio    = 0;
    uint8_t  has_d            = 0u;
    uint8_t  has_m            = 0u;
    float    best_d_conf      = 0.0f;
    float    best_m_conf      = 0.0f;
    uint16_t best_d_w         = 0u;
    uint16_t best_d_h         = 0u;
    uint16_t best_d_fmt       = 0u;
    uint16_t best_m_w         = 0u;
    uint16_t best_m_h         = 0u;
    uint16_t best_m_fmt       = 0u;
    uint32_t ud_have_any      = 0u;
    uint32_t ud_sc;
    uint32_t i;

    for (i = 0u; i < wk->disp_cand_count; ++i) {
        const OptiProbeCandidate *c = &wk->disp_cands[i];
        if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH && c->confidence >= 0.70f) {
            has_d = 1u;
            if (c->confidence > best_d_conf ||
                (c->confidence == best_d_conf && c->width > best_d_w)) {
                best_d_conf = c->confidence;
                best_d_w    = (uint16_t)(c->width > 65535u ? 65535u : c->width);
                best_d_h    = (uint16_t)(c->height > 65535u ? 65535u : c->height);
                best_d_fmt  = (uint16_t)(c->data_format & 0xFFFFu);
            }
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_MV && c->confidence >= 0.70f) {
            has_m = 1u;
            if (c->confidence > best_m_conf ||
                (c->confidence == best_m_conf && c->width > best_m_w)) {
                best_m_conf = c->confidence;
                best_m_w    = (uint16_t)(c->width > 65535u ? 65535u : c->width);
                best_m_h    = (uint16_t)(c->height > 65535u ? 65535u : c->height);
                best_m_fmt  = (uint16_t)(c->data_format & 0xFFFFu);
            }
        }
        if (opti_fmt_is_true_hdr(c->data_format) &&
            c->width >= 960u && c->height >= 540u &&
            c->width <= 4096u && c->height <= 2160u &&
            c->width != c->height &&
            opti_aspect_matches_display(c->width, c->height, wk->display_w, wk->display_h)) {
            uint64_t b = opti_tsharp_base_addr(c->desc.words);
            uint32_t j;
            int      seen_b = 0;
            for (j = 0u; j < hdr_distinct && j < 8u; ++j) {
                if (hdr_bases[j] == b) {
                    seen_b = 1;
                    break;
                }
            }
            if (!seen_b && hdr_distinct < 8u) {
                hdr_bases[hdr_distinct++] = b;
            }
            if (c->width < min_hdr_w) {
                min_hdr_w = c->width;
                min_hdr_h = c->height;
            }
            if (c->width > max_hdr_w ||
                (c->width == max_hdr_w && max_hdr_fmt == 0u)) {
                max_hdr_w   = c->width;
                max_hdr_h   = c->height;
                max_hdr_fmt = c->data_format;
            }
            if (opti_probe_is_at_disp(c->width, c->height, wk->display_w, wk->display_h)) {
                has_disp_hdr = 1u;
            } else if (opti_probe_is_sub_disp(c->width, c->height, wk->display_w, wk->display_h)) {
                wk->saw_sub4k_hdr = 1u;
                if (c->width > sub_hdr_w) {
                    sub_hdr_w    = c->width;
                    sub_hdr_h    = c->height;
                    sub_hdr_fmt  = c->data_format;
                    sub_hdr_base = b;
                }
            }
        }
    }

    if (wk->record_locator && sub_hdr_w > 0u) {
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            const OptiProbeCandidate *c = &wk->disp_cands[i];
            if (opti_fmt_is_any_color_out(c->data_format) &&
                opti_probe_is_at_disp(c->width, c->height, wk->display_w, wk->display_h)) {
                uint64_t b = opti_tsharp_base_addr(c->desc.words);
                if (b != sub_hdr_base) {
                    int prio = opti_fmt_is_true_hdr(c->data_format)
                                   ? 3
                                   : (c->data_format == OPTI_GFX10_FMT_2_10_10_10_UNORM ? 2 : 1);
                    if (prio > disp_out_prio ||
                        (prio == disp_out_prio && c->width >= disp_out_w)) {
                        disp_out_prio = prio;
                        disp_out_w    = c->width;
                        disp_out_h    = c->height;
                        disp_out_fmt  = c->data_format;
                    }
                }
            }
        }
    }

    if (hdr_distinct >= 2u) {
        uint32_t h0 = (max_hdr_w > min_hdr_w ? 5000u : 2000u) +
                      max_hdr_w + (uint32_t)roles_present * 200u +
                      (dispatch_covers_out ? 500u : 0u);
        if (h0 > wk->hdr_disp[0].score) {
            opti_probe_fill_top_disp(&wk->hdr_disp[0], wk, call_depth, gx, gy16, gz16, h0, 1);
        }
        if (wk->record_census) {
            opti_probe_census_add_hdr(wk->census_hdr, gx, gy16, gz16,
                                      (uint8_t)(hdr_distinct > 255u ? 255u : hdr_distinct),
                                      min_hdr_w, min_hdr_h, max_hdr_w, max_hdr_h,
                                      has_d, has_m, 1u);
        }
    } else if (hdr_distinct == 1u) {
        uint32_t h1 = max_hdr_w + (max_hdr_w >= 3840u ? 2000u : 0u) +
                      (uint32_t)roles_present * 200u;
        if (h1 > wk->hdr_disp[1].score) {
            opti_probe_fill_top_disp(&wk->hdr_disp[1], wk, call_depth, gx, gy16, gz16, h1, 1);
        }
    }

    /* Late-gameplay 3-way locator Probes A (ACB), B (DCB cross-res 4K), & D (1D multi-HDR) */
    if (wk->record_locator) {
        if (wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) {
            uint8_t is_4k_cross = (sub_hdr_w > 0u && disp_out_w > 0u) ? 1u : 0u;
            if (is_4k_cross || hdr_distinct >= 2u || (has_disp_hdr && (has_d || has_m))) {
                uint32_t a_min_w = is_4k_cross ? sub_hdr_w : (min_hdr_w == 0xFFFFFFFFu ? 0u : min_hdr_w);
                uint32_t a_min_h = is_4k_cross ? sub_hdr_h : min_hdr_h;
                uint32_t a_max_w = is_4k_cross ? disp_out_w : max_hdr_w;
                uint32_t a_max_h = is_4k_cross ? disp_out_h : max_hdr_h;
                uint32_t a_max_f = is_4k_cross ? disp_out_fmt : max_hdr_fmt;
                opti_probe_gp_loc_add_acb(wk->gp_loc.acb_h, gx, gy16, gz16,
                                          (uint8_t)(hdr_distinct > 255u ? 255u : hdr_distinct),
                                          a_min_w, a_min_h, a_max_w, a_max_h, a_max_f,
                                          has_d, has_m, is_4k_cross, 1u);
            }
        } else {
            if (sub_hdr_w > 0u && disp_out_w > 0u) {
                opti_probe_gp_loc_add_dcb4k(wk->gp_loc.dcb_4k, gx, gy16, gz16,
                                            sub_hdr_w, sub_hdr_h, sub_hdr_fmt,
                                            disp_out_w, disp_out_h, disp_out_fmt,
                                            has_d, has_m, 1u);
            }
            if (gy16 == 1u && gz16 == 1u && gx >= 1500u &&
                hdr_distinct >= 2u && max_hdr_w > min_hdr_w) {
                OptiProbeGpLoc2064 cur2064;
                uint64_t           seen_va[4];
                uint32_t           n_cap = 0u;

                memset(&cur2064, 0, sizeof(cur2064));
                memset(seen_va, 0, sizeof(seen_va));
                cur2064.gx      = gx;
                cur2064.hits    = 1u;
                cur2064.dep_w   = best_d_w;
                cur2064.dep_h   = best_d_h;
                cur2064.dep_fmt = best_d_fmt;
                cur2064.mv_w    = best_m_w;
                cur2064.mv_h    = best_m_h;
                cur2064.mv_fmt  = best_m_fmt;
                cur2064.valid   = 1u;

                for (i = 0u; i < wk->disp_cand_count && n_cap < 4u; ++i) {
                    const OptiProbeCandidate *c = &wk->disp_cands[i];
                    if (opti_fmt_is_true_hdr(c->data_format) &&
                        c->width >= 960u && c->height >= 540u &&
                        c->width <= 4096u && c->height <= 2160u &&
                        c->width != c->height &&
                        opti_aspect_matches_display(c->width, c->height, wk->display_w, wk->display_h)) {
                        uint64_t b = opti_tsharp_base_addr(c->desc.words);
                        uint32_t j;
                        int      dup = 0;
                        for (j = 0u; j < n_cap; ++j) {
                            if (seen_va[j] == b) {
                                dup = 1;
                                break;
                            }
                        }
                        if (!dup) {
                            seen_va[n_cap]         = b;
                            cur2064.hdr[n_cap].w   = (uint16_t)(c->width > 65535u ? 65535u : c->width);
                            cur2064.hdr[n_cap].h   = (uint16_t)(c->height > 65535u ? 65535u : c->height);
                            cur2064.hdr[n_cap].fmt = (uint16_t)(c->data_format & 0xFFFFu);
                            cur2064.hdr[n_cap].base_hi = (uint32_t)((b >> 16) & 0xFFFFFFFFull);
                            n_cap++;
                        }
                    }
                }
                cur2064.n_hdr = (uint8_t)n_cap;
                if (n_cap >= 2u) {
                    opti_probe_gp_loc_merge_2064(&wk->gp_loc.d2064, &cur2064);
                }
            }
        }
    }

    for (i = 0u; i < OPTI_SH_CS_UD_COUNT; ++i) {
        if (wk->cs_ud_have[i]) {
            ud_have_any = 1u;
            break;
        }
    }
    /* Prefer dispatches with true-HDR cands > total cand count > gx > ud_have_any */
    ud_sc = hdr_distinct * 10000u + wk->disp_cand_count * 10u +
            (gx >= 240u ? 50u : (gx >> 3)) +
            (ud_have_any ? 5u : 0u) + 1u;
    if (!wk->cs_diag.diag_ud_valid || ud_sc >= wk->cs_diag.diag_ud_score) {
        wk->cs_diag.diag_ud_valid = 1u;
        wk->cs_diag.diag_ud_score = ud_sc;
        memcpy(wk->cs_diag.diag_ud, wk->cs_ud_val, sizeof(wk->cs_diag.diag_ud));
    }
}

static void opti_probe_eval_dispatch(OptiProbeWalker *wk,
                                     uint64_t         pkt_va,
                                     uint32_t         call_depth,
                                     uint32_t         disp_off,
                                     uint32_t         disp_len,
                                     uint8_t          split_unsafe_mask,
                                     uint32_t         gx,
                                     uint32_t         gy,
                                     uint32_t         gz) {
    uint32_t                   i;
    uint16_t                   gx16;
    uint16_t                   gy16;
    uint16_t                   gz16;
    int                        is_std_2d;
    int                        is_dcb_1d;
    int                        fast_is_target  = 1;
    int                        fast_is_dep_src = 0;
    int                        fast_is_mv_src  = 0;
    int                        col_idx         = -1;
    int                        dep_idx         = -1;
    int                        mv_idx          = -1;
    int                        out_idx         = -1;
    const OptiProbeStickySlot *inh_dep         = NULL;
    const OptiProbeStickySlot *inh_mv          = NULL;
    uint8_t                    inh_mask        = 0u;
    int                        max_hdr_disp_idx = -1;
    uint32_t                   max_hdr_disp_w   = 0u;
    int                        has_disp_out     = 0;
    int                        has_smaller_hdr  = 0;
    int                        has_distinct_hdr = 0;
    int                        has_depth        = 0;
    int                        has_mv           = 0;
    int                        roles_present;
    int                        dispatch_covers_out;
    int                        cluster_hit      = 0;

    if (!wk) {
        return;
    }
    gx16      = (uint16_t)(gx > 65535u ? 65535u : gx);
    gy16      = (uint16_t)(gy > 65535u ? 65535u : gy);
    gz16      = (uint16_t)(gz > 65535u ? 65535u : gz);
    is_std_2d = (gz == 1u && gx >= 30u && gx <= 960u && gy >= 22u && gy <= 540u);
    is_dcb_1d = (wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
                 gz == 1u && gy == 1u && gx >= 2000u && gx <= 262144u);

    /*
     * Non-standard grids (ACB 1D wrapped tile lists, small 1D, or ANY gz > 1):
     * Strictly READ-ONLY diagnostic scan into hdr_disp[0..1] + cs_diag.diag_ud/filt_top ONLY!
     * NEVER populates sticky_*, best_cluster, clusters_found, or splice_lock.
     */
    if (!is_std_2d && !is_dcb_1d) {
        if (!wk->fast_match_only) {
            int is_1d_large = (gz == 1u && gy == 1u && gx >= 1000u && gx <= 262144u);
            int is_3d_large = (gz > 1u && gz <= 16u && gx >= 16u && gy >= 16u &&
                               (uint64_t)gx * (uint64_t)gy * (uint64_t)gz >= 2000ull);
            opti_probe_record_filt_grid(wk->cs_diag.filt_top, gx, gy, gz);
            /* Skip 3D volume/VSM/Lumen table scans during !armed background discovery */
            if ((is_1d_large || (is_3d_large && !wk->bg_discovery)) &&
                wk->nonstd_diag_scans < OPTI_PROBE_NONSTD_DIAG_CAP) {
                wk->nonstd_diag_scans++;
                opti_probe_scan_disp_cands(wk);
                opti_probe_record_hdr_disp_and_ud(wk, call_depth, gx, gy16, gz16, 0, 0);
            }
        }
        return;
    }

    if (is_std_2d) {
        wk->cs_diag.cnt_filt++;
        /* Skip tiny non-fullscreen 2D passes (Lumen/Nanite/VSM) during !armed background discovery */
        if (!wk->fast_match_only && wk->bg_discovery && gy > 1u && gx * 8u < 960u) {
            return;
        }
    } else if (!wk->fast_match_only) {
        opti_probe_record_filt_grid(wk->cs_diag.filt_top, gx, gy, gz);
    }
    {
        uint64_t cur_pgm       = opti_probe_cur_cs_pgm(wk);
        int      target_pgm_ok = 1;
        if (wk->fast_match_only) {
            int fast_dep_fb       = 0;
            int fast_mv_fb        = 0;
            int is_disp_aspect_2d = (is_std_2d && gx >= 100u && gx <= 480u &&
                                     gy >= 56u && gy <= 270u &&
                                     opti_aspect_matches_display(gx * 8u, gy * 8u,
                                                                 wk->display_w, wk->display_h));
            fast_is_target = (gx == wk->fast_target_gx && gy == wk->fast_target_gy);
            target_pgm_ok  = opti_probe_walker_matches_target_pgm(wk, cur_pgm);

            /* DRS-proof & conditional-pass-proof Depth/MV producer capture:
             * 1) Shader PC match (survives UE5 DRS grid changes!)
             * 2) Grid (gx, gy) match
             * 3) Bounded same-DCB fallback (<= 12 fullscreen aspect-matched passes until 1 fresh slot captured) */
            if ((wk->fast_inh_mask & 1u) != 0u) {
                if ((wk->fast_dep_pgm != 0ull && cur_pgm == wk->fast_dep_pgm) ||
                    (wk->fast_dep_gx != 0u && gx == wk->fast_dep_gx && gy == wk->fast_dep_gy)) {
                    fast_is_dep_src = 1;
                } else if ((!fast_is_target || !target_pgm_ok) &&
                           !wk->sticky_depth[0].valid &&
                           wk->fast_dep_fb_scans < OPTI_PROBE_INH_FB_SCAN_CAP &&
                           is_disp_aspect_2d) {
                    fast_is_dep_src = 1;
                    fast_dep_fb     = 1;
                }
            }
            if ((wk->fast_inh_mask & 2u) != 0u) {
                if ((wk->fast_mv_pgm != 0ull && cur_pgm == wk->fast_mv_pgm) ||
                    (wk->fast_mv_gx != 0u && gx == wk->fast_mv_gx && gy == wk->fast_mv_gy)) {
                    fast_is_mv_src = 1;
                } else if ((!fast_is_target || !target_pgm_ok) &&
                           !wk->sticky_mv[0].valid &&
                           wk->fast_mv_fb_scans < OPTI_PROBE_INH_FB_SCAN_CAP &&
                           is_disp_aspect_2d) {
                    fast_is_mv_src = 1;
                    fast_mv_fb     = 1;
                }
            }

            if (!fast_is_target && !fast_is_dep_src && !fast_is_mv_src) {
                return;
            }
            if (fast_is_target && !target_pgm_ok && !fast_is_dep_src && !fast_is_mv_src) {
                return;
            }
            if (fast_dep_fb) {
                wk->fast_dep_fb_scans++;
            }
            if (fast_mv_fb) {
                wk->fast_mv_fb_scans++;
            }
        }
    }

    /*
     * Dispatch-time compute descriptor discovery into dedicated BSS disp_cands[96]:
     * - Inline 8-dword T#s directly in COMPUTE_USER_DATA[0..15]
     * - 4096 B 4-byte-stride SRT tables + 2-level nested SRT & GFX10 V# UB traversal
     * - Priority-evicted and 100% immune to whole-frame 32-slot OptiProbeResult eviction
     */
    opti_probe_scan_disp_cands(wk);
    if (wk->disp_cand_count == 0u) {
        if (!wk->fast_match_only) {
            opti_probe_record_hdr_disp_and_ud(wk, call_depth, gx, gy16, gz16, 0, 0);
        }
        return;
    }

    /* Pass 1: apply grid boost, refresh same-DCB sticky Depth/MV, & spot pooled HDR output UAVs */
    {
        uint64_t cur_pgm = opti_probe_cur_cs_pgm(wk);
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            OptiProbeCandidate *c   = &wk->disp_cands[i];
            int                 hit = is_dcb_1d
                                          ? opti_dispatch_1d_covers_dims(gx, c->width, c->height)
                                          : opti_dispatch_covers_rdg_rect(gx, gy, c->width, c->height);
            if (hit && c->inferred_role != (uint8_t)OPTI_ROLE_UNKNOWN) {
                float boosted = c->confidence + 0.04f;
                c->confidence = boosted > 0.99f ? 0.99f : boosted;
            }
            if (wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB) {
                if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH &&
                    (!wk->fast_match_only || fast_is_dep_src || fast_is_target)) {
                    opti_probe_update_sticky(wk->sticky_depth, c, wk->display_w, wk->display_h,
                                             gx, gy16, cur_pgm);
                } else if (c->inferred_role == (uint8_t)OPTI_ROLE_MV &&
                           (!wk->fast_match_only || fast_is_mv_src || fast_is_target)) {
                    opti_probe_update_sticky(wk->sticky_mv, c, wk->display_w, wk->display_h,
                                             gx, gy16, cur_pgm);
                }
            }
            if (hit && c->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT && c->confidence >= 0.70f &&
                opti_tsharp_img_type(c->desc.words) == 9u) {
                has_disp_out = 1;
            }
            if (hit && opti_fmt_is_hdr_color(c->data_format) &&
                c->width >= 1280u && c->width != c->height &&
                opti_aspect_matches_display(c->width, c->height, wk->display_w, wk->display_h)) {
                if (max_hdr_disp_idx < 0) {
                    max_hdr_disp_w   = c->width;
                    max_hdr_disp_idx = (int)i;
                } else {
                    const OptiProbeCandidate *prev = &wk->disp_cands[max_hdr_disp_idx];
                    int c_2d     = (opti_tsharp_img_type(c->desc.words) == 9u);
                    int prev_2d  = (opti_tsharp_img_type(prev->desc.words) == 9u);
                    int c_hdr    = opti_fmt_is_true_hdr(c->data_format);
                    int prev_hdr = opti_fmt_is_true_hdr(prev->data_format);
                    int c_dcc    = opti_tsharp_dcc_rank(c->desc.words);
                    int prev_dcc = opti_tsharp_dcc_rank(prev->desc.words);
                    /* Strictly prefer plain 2D over 2D-array (even when 2D-array is wider), then wider,
                     * true HDR over 0x32, lower DCC rank, then later UAV with distinct base_addr */
                    if ((c_2d && !prev_2d) ||
                        (c_2d == prev_2d && c->width > max_hdr_disp_w) ||
                        (c_2d == prev_2d && c->width == max_hdr_disp_w &&
                         ((c_hdr && !prev_hdr) ||
                          (c_hdr == prev_hdr && c_dcc < prev_dcc) ||
                          (c_hdr == prev_hdr && c_dcc == prev_dcc &&
                           opti_tsharp_base_addr(c->desc.words) != opti_tsharp_base_addr(prev->desc.words))))) {
                        max_hdr_disp_w   = c->width;
                        max_hdr_disp_idx = (int)i;
                    }
                }
            }
        }
    }

    /* Fast-path sticky-source pass (e.g. TSRDilateVelocityCS) or non-matching CS_PGM: done! */
    if (wk->fast_match_only) {
        uint64_t cur_pgm = opti_probe_cur_cs_pgm(wk);
        if (!fast_is_target || !opti_probe_walker_matches_target_pgm(wk, cur_pgm)) {
            return;
        }
    }

    /*
     * Base PS5 sub-4K / UE5 RDG pooled output promotion:
     * Promote a dispatch-matched HDR candidate to OUTPUT whenever THIS dispatch
     * binds EITHER a strictly smaller HDR color texture OR a second HDR color texture
     * with a distinct base_addr alongside BOTH Depth and MV.
     */
    if (!has_disp_out && max_hdr_disp_idx >= 0) {
        const uint64_t max_hdr_base =
            opti_tsharp_base_addr(wk->disp_cands[max_hdr_disp_idx].desc.words);
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            const OptiProbeCandidate *c = &wk->disp_cands[i];
            if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH && c->confidence >= 0.70f) {
                has_depth = 1;
            } else if (c->inferred_role == (uint8_t)OPTI_ROLE_MV && c->confidence >= 0.70f) {
                has_mv = 1;
            }
            if ((int)i != max_hdr_disp_idx &&
                opti_fmt_is_hdr_color(c->data_format) &&
                opti_aspect_matches_display(c->width, c->height, wk->display_w, wk->display_h)) {
                if (c->width < max_hdr_disp_w) {
                    has_smaller_hdr = 1;
                }
                if (c->confidence >= 0.70f &&
                    opti_tsharp_base_addr(c->desc.words) != max_hdr_base) {
                    has_distinct_hdr = 1;
                }
            }
        }
        if (has_smaller_hdr || (has_distinct_hdr && has_depth && has_mv)) {
            OptiProbeCandidate *co = &wk->disp_cands[max_hdr_disp_idx];
            co->inferred_role = (uint8_t)OPTI_ROLE_OUTPUT;
            if (co->confidence < 0.88f) {
                co->confidence = 0.88f;
            }
        }
    }

    /* Pass 2a: pick Depth, MV, and Output bound to THIS dispatch */
    for (i = 0u; i < wk->disp_cand_count; ++i) {
        const OptiProbeCandidate *c = &wk->disp_cands[i];
        if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH && c->confidence >= 0.70f) {
            if (dep_idx < 0 || c->confidence > wk->disp_cands[dep_idx].confidence) {
                dep_idx = (int)i;
            }
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_MV && c->confidence >= 0.70f) {
            if (mv_idx < 0 || c->confidence > wk->disp_cands[mv_idx].confidence) {
                mv_idx = (int)i;
            }
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT && c->confidence >= 0.70f) {
            /*
             * Strictly prefer plain 2D (type == 9, SQ_RSRC_IMG_2D) over 2D array (type == 13,
             * e.g. UE5.4+ TSR HistoryOutput.ColorArray RWTexture2DArray), then true HDR
             * (0x24/0x47) over 0x32, then uncompressed (!dcc) UAV over DCC-compressed SRV;
             * within the same tier use '>=' so later-bound TSROutput UAV wins over earlier SRV!
             */
            if (out_idx < 0) {
                out_idx = (int)i;
            } else {
                const OptiProbeCandidate *prev = &wk->disp_cands[out_idx];
                int c_2d     = (opti_tsharp_img_type(c->desc.words) == 9u) ? 1 : 0;
                int prev_2d  = (opti_tsharp_img_type(prev->desc.words) == 9u) ? 1 : 0;
                int c_hdr    = opti_fmt_is_true_hdr(c->data_format);
                int prev_hdr = opti_fmt_is_true_hdr(prev->data_format);
                int c_dcc    = opti_tsharp_dcc_rank(c->desc.words);
                int prev_dcc = opti_tsharp_dcc_rank(prev->desc.words);
                if ((c_2d && !prev_2d) ||
                    (c_2d == prev_2d && c_hdr && !prev_hdr) ||
                    (c_2d == prev_2d && c_hdr == prev_hdr && c_dcc < prev_dcc) ||
                    (c_2d == prev_2d && c_hdr == prev_hdr && c_dcc == prev_dcc &&
                     c->confidence >= prev->confidence)) {
                    out_idx = (int)i;
                }
            }
        }
    }

    /* Pass 2b: pick Color (prefer 2D over 2D-array, true HDR > 0x32, render-dim match, then wider) */
    {
        uint64_t out_base = (out_idx >= 0) ? opti_tsharp_base_addr(wk->disp_cands[out_idx].desc.words) : 0u;
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            const OptiProbeCandidate *c = &wk->disp_cands[i];
            if (c->inferred_role == (uint8_t)OPTI_ROLE_COLOR && c->confidence >= 0.70f) {
                if (out_base != 0u && opti_tsharp_base_addr(c->desc.words) == out_base) {
                    continue;
                }
                if (col_idx < 0) {
                    col_idx = (int)i;
                } else {
                    const OptiProbeCandidate *prev = &wk->disp_cands[col_idx];
                    int c_2d        = (opti_tsharp_img_type(c->desc.words) == 9u) ? 1 : 0;
                    int prev_2d     = (opti_tsharp_img_type(prev->desc.words) == 9u) ? 1 : 0;
                    int c_hdr       = opti_fmt_is_true_hdr(c->data_format);
                    int prev_hdr    = opti_fmt_is_true_hdr(prev->data_format);
                    int c_rmatch    = opti_probe_color_matches_render_dims(wk, dep_idx, mv_idx, c->width, c->height);
                    int prev_rmatch = opti_probe_color_matches_render_dims(wk, dep_idx, mv_idx, prev->width, prev->height);
                    if ((c_2d && !prev_2d) ||
                        (c_2d == prev_2d && c_hdr && !prev_hdr) ||
                        (c_2d == prev_2d && c_hdr == prev_hdr && c_rmatch && !prev_rmatch) ||
                        (c_2d == prev_2d && c_hdr == prev_hdr && c_rmatch == prev_rmatch && c->width > prev->width) ||
                        (c_2d == prev_2d && c_hdr == prev_hdr && c_rmatch == prev_rmatch &&
                         c->width == prev->width && c->confidence > prev->confidence)) {
                        col_idx = (int)i;
                    }
                }
            }
        }
        /*
         * Dual-4K True-HDR Fallback for UE5 RDG Full-Extent SceneColor + TSROutput:
         * Strictly guarded: ONLY when normal Pass 2b found no true-HDR <display OPTI_ROLE_COLOR
         * (so non-HDR 0x32 never blocks dual-4K true-HDR while genuine <4K true-HDR always wins),
         * NEVER on 1D dispatches (!is_dcb_1d), REQUIRES direct Depth + MV on THIS dispatch,
         * and REQUIRES two distinct base_vas of true-HDR (0x24/0x47/0x84) at display res.
         */
        if ((col_idx < 0 || !opti_fmt_is_true_hdr(wk->disp_cands[col_idx].data_format) ||
             opti_tsharp_img_type(wk->disp_cands[col_idx].desc.words) != 9u) &&
            !is_dcb_1d && out_idx >= 0 && dep_idx >= 0 && mv_idx >= 0) {
            const OptiProbeCandidate *out = &wk->disp_cands[out_idx];
            if (opti_fmt_is_true_hdr(out->data_format) &&
                opti_tsharp_img_type(out->desc.words) == 9u) {
                for (i = 0u; i < wk->disp_cand_count; ++i) {
                    const OptiProbeCandidate *c = &wk->disp_cands[i];
                    if ((int)i != out_idx &&
                        c->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT &&
                        c->confidence >= 0.70f &&
                        opti_tsharp_img_type(c->desc.words) == 9u &&
                        opti_fmt_is_true_hdr(c->data_format) &&
                        opti_tsharp_base_addr(c->desc.words) != out_base &&
                        c->width == out->width && c->height == out->height) {
                        col_idx = (int)i;
                        break; /* Earliest SRV true-HDR 2D surface with distinct VA */
                    }
                }
            }
        }
    }

    dispatch_covers_out = 0;
    if (is_dcb_1d) {
        /*
         * Strictly fail-closed 1D tile-matched DCB gate:
         * NEVER allow same-res 4K-only 1D passes (Bloom/ToneMap/Lumen/VSM) to lock!
         * Require true-HDR Color + distinct-VA true-HDR Output, STRICT UPSCALING, and 1D tile match.
         */
        if (col_idx >= 0 && out_idx >= 0) {
            const OptiProbeCandidate *cc = &wk->disp_cands[col_idx];
            const OptiProbeCandidate *co = &wk->disp_cands[out_idx];
            if (opti_fmt_is_true_hdr(cc->data_format) &&
                opti_fmt_is_true_hdr(co->data_format) &&
                opti_tsharp_base_addr(cc->desc.words) != opti_tsharp_base_addr(co->desc.words) &&
                co->width > cc->width && co->height > cc->height &&
                cc->width >= 960u && cc->height >= 540u &&
                co->width >= 1920u && co->height >= 1080u &&
                opti_dispatch_1d_covers_dims(gx, co->width, co->height)) {
                dispatch_covers_out = 1;
            }
        }
    } else {
        int is_render_res_pass = 0;
        if (out_idx >= 0 && col_idx >= 0) {
            const OptiProbeCandidate *cc = &wk->disp_cands[col_idx];
            const OptiProbeCandidate *co = &wk->disp_cands[out_idx];
            /* Pre-upscale render-res passes (e.g. 145x82 @ 16x16 or 289x163 @ 8x8 on 2308x1300
             * when Output is 2564x1444) must not pose as the output-resolution upscaler pass! */
            if (cc->width < co->width && cc->height < co->height &&
                !opti_dispatch_matches_dims(gx, gy, co->width, co->height) &&
                opti_dispatch_matches_dims(gx, gy, cc->width, cc->height)) {
                is_render_res_pass = 1;
            }
        }
        if (!is_render_res_pass && out_idx >= 0) {
            const OptiProbeCandidate *co = &wk->disp_cands[out_idx];
            dispatch_covers_out = opti_dispatch_covers_rdg_rect(gx, gy, co->width, co->height);
        }
        if (!is_render_res_pass && !dispatch_covers_out && gx * 8u >= 1280u && gy * 8u >= 720u &&
            opti_aspect_matches_display(gx * 8u, gy * 8u, wk->display_w, wk->display_h)) {
            dispatch_covers_out = 1;
        }
    }

    /*
     * Same-DCB Sticky Depth + MV Inheritance for UE5 Multi-Pass TSR (TSRUpdateHistoryCS):
     * - STRICTLY DCB-only (never ACB!), true HDR Color + true HDR Output (distinct base_addr),
     *   strict upscaling (out_w > col_w && out_h > col_h), col >= 960x540, out >= 1920x1080,
     *   and dispatch covers output (100% immune to same-res Bloom / Lumen / SSR passes!).
     * - Always prefers direct dispatch Depth/MV whenever bound; sticky slots are zeroed at the
     *   start of every DCB walk so stale prior-frame addresses can NEVER be used!
     */
    if (wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
        col_idx >= 0 && out_idx >= 0 && (dep_idx < 0 || mv_idx < 0) && dispatch_covers_out) {
        const OptiProbeCandidate *cc = &wk->disp_cands[col_idx];
        const OptiProbeCandidate *co = &wk->disp_cands[out_idx];
        if (opti_fmt_is_true_hdr(cc->data_format) &&
            opti_fmt_is_true_hdr(co->data_format) &&
            opti_tsharp_base_addr(cc->desc.words) != opti_tsharp_base_addr(co->desc.words) &&
            co->width > cc->width && co->height > cc->height &&
            cc->width >= 960u && cc->height >= 540u &&
            co->width >= 1920u && co->height >= 1080u) {
            if (dep_idx < 0) {
                inh_dep = opti_probe_find_sticky_depth(wk, cc->width, cc->height, co->width, co->height);
                if (inh_dep) {
                    inh_mask |= 1u;
                }
            }
            if (mv_idx < 0) {
                inh_mv = opti_probe_find_sticky_mv(wk, cc->width, cc->height, co->width, co->height);
                if (inh_mv) {
                    inh_mask |= 2u;
                }
            }
        }
    }

    roles_present = (col_idx >= 0 ? 1 : 0) +
                    ((dep_idx >= 0 || inh_dep != NULL) ? 1 : 0) +
                    ((mv_idx >= 0 || inh_mv != NULL) ? 1 : 0) +
                    (out_idx >= 0 ? 1 : 0);

    /* Record richest fullscreen compute dispatch (top_disp) + DCB/ACB true-HDR & UD telemetry */
    if (!wk->fast_match_only) {
        uint32_t tscore = (uint32_t)roles_present * 1000u +
                          (wk->disp_cand_count > 16u ? 16u : wk->disp_cand_count) * 10u +
                          (gx * 8u >= 1920u ? 100u : 0u);
        if (tscore > wk->top_disp.score) {
            opti_probe_fill_top_disp(&wk->top_disp, wk, call_depth, gx, gy16, gz16, tscore, 0);
        }
        opti_probe_record_hdr_disp_and_ud(wk, call_depth, gx, gy16, gz16,
                                          roles_present, dispatch_covers_out);
    }

    if (roles_present == 4 && dispatch_covers_out) {
        int      idxs[4]      = {col_idx, dep_idx, mv_idx, out_idx};
        uint32_t k;
        uint32_t col_w        = wk->disp_cands[col_idx].width;
        uint32_t col_h        = wk->disp_cands[col_idx].height;
        uint32_t out_w        = wk->disp_cands[out_idx].width;
        uint32_t out_h        = wk->disp_cands[out_idx].height;
        uint8_t  hdr_col_out  = (uint8_t)(opti_fmt_is_true_hdr(wk->disp_cands[col_idx].data_format) &&
                                          opti_fmt_is_true_hdr(wk->disp_cands[out_idx].data_format));
        int      strict_up      = (col_w < out_w && col_h < out_h);
        int      is_tsr_scale   = (col_w * 20u >= out_w * 9u && col_h * 20u >= out_h * 9u);
        int      exact_out_grid = (!is_dcb_1d && opti_dispatch_matches_dims(gx, gy16, out_w, out_h)) ? 1 : 0;
        int      is_2d_col_out  = (opti_tsharp_img_type(wk->disp_cands[col_idx].desc.words) == 9u &&
                                   opti_tsharp_img_type(wk->disp_cands[out_idx].desc.words) == 9u);
        const uint32_t dep_w         = (dep_idx >= 0) ? wk->disp_cands[dep_idx].width  : (inh_dep ? inh_dep->width  : 0u);
        const uint32_t dep_h         = (dep_idx >= 0) ? wk->disp_cands[dep_idx].height : (inh_dep ? inh_dep->height : 0u);
        const uint32_t mv_w          = (mv_idx >= 0)  ? wk->disp_cands[mv_idx].width   : (inh_mv  ? inh_mv->width   : 0u);
        const uint32_t mv_h          = (mv_idx >= 0)  ? wk->disp_cands[mv_idx].height  : (inh_mv  ? inh_mv->height  : 0u);
        const int      col_render_ok =
            !(dep_w > 0u && dep_h > 0u && dep_w == mv_w && dep_h == mv_h &&
              (dep_w > out_w || dep_h > out_h ||
               (dep_w < out_w && dep_h < out_h &&
                (col_w * 5u < dep_w * 4u || col_h * 5u < dep_h * 4u))));
        int      dcc_ok         = (opti_tsharp_dcc_rank(wk->disp_cands[out_idx].desc.words) < 2);
        int      split_ok       = 0;
        int      out_eligible   = 0;
        uint64_t role_b[4];
        int      role_bases_distinct;
        int      out_is_display;
        int      color_is_2d;
        int      out_is_array;
        int      display_array_pass;
        int      chain_blocked_sub;
        uint32_t score;

        role_b[0] = opti_tsharp_base_addr(wk->disp_cands[col_idx].desc.words);
        role_b[1] = (dep_idx >= 0)
                        ? opti_tsharp_base_addr(wk->disp_cands[dep_idx].desc.words)
                        : (inh_dep ? inh_dep->base_va : 0u);
        role_b[2] = (mv_idx >= 0)
                        ? opti_tsharp_base_addr(wk->disp_cands[mv_idx].desc.words)
                        : (inh_mv ? inh_mv->base_va : 0u);
        role_b[3] = opti_tsharp_base_addr(wk->disp_cands[out_idx].desc.words);
        role_bases_distinct = (role_b[0] != 0u && role_b[1] != 0u &&
                               role_b[2] != 0u && role_b[3] != 0u &&
                               role_b[0] != role_b[1] && role_b[0] != role_b[2] &&
                               role_b[1] != role_b[2] && role_b[0] != role_b[3] &&
                               role_b[1] != role_b[3] && role_b[2] != role_b[3]) ? 1 : 0;
        out_is_display = opti_probe_dims_match_display_out(out_w, out_h,
                                                           wk->display_w, wk->display_h)
                             ? 1
                             : 0;
        color_is_2d = (opti_tsharp_img_type(wk->disp_cands[col_idx].desc.words) == 9u) ? 1 : 0;
        out_is_array = (opti_tsharp_img_type(wk->disp_cands[out_idx].desc.words) == 13u) ? 1 : 0;

        /* Narrow title-compat chain guard (UE5 TSR report): when the same submit carries
         * a display-resolution 2D-array output pass for the final image, keep the earlier
         * 2D sub-display intermediate stage native instead of splicing it. Other titles
         * keep the existing score-based choice unchanged. */
        display_array_pass =
            (__atomic_load_n(&g_probe_final_display_guard, __ATOMIC_ACQUIRE) != 0u &&
             hdr_col_out != 0u && strict_up && is_tsr_scale && out_is_display &&
             col_render_ok && role_bases_distinct && dep_idx >= 0 && mv_idx >= 0 &&
             color_is_2d && out_is_array &&
             col_w >= 960u && col_h >= 540u && out_w >= 1920u && out_h >= 1080u) ? 1 : 0;
        if (display_array_pass) {
            if (!wk->display_array_pass_seen &&
                wk->best_cluster.valid &&
                (wk->best_cluster.role[3].width != (uint16_t)out_w ||
                 wk->best_cluster.role[3].height != (uint16_t)out_h) &&
                wk->best_cluster.role[3].width == (uint16_t)col_w &&
                wk->best_cluster.role[3].height == (uint16_t)col_h) {
                /* Earlier sub-display candidate is the intermediate pass of this chain. */
                wk->best_cluster.valid = 0u;
                wk->best_cluster_score = 0u;
                wk->best_cluster_gx    = 0u;
                wk->best_cluster_gy    = 0u;
            }
            wk->display_array_pass_seen = 1u;
            wk->display_pass_col_w      = (uint16_t)(col_w > 65535u ? 65535u : col_w);
            wk->display_pass_col_h      = (uint16_t)(col_h > 65535u ? 65535u : col_h);
        }
        chain_blocked_sub =
            (wk->display_array_pass_seen && wk->display_pass_col_w != 0u &&
             wk->display_pass_col_h != 0u &&
             out_w == (uint32_t)wk->display_pass_col_w &&
             out_h == (uint32_t)wk->display_pass_col_h &&
             !(out_is_display && display_array_pass)) ? 1 : 0;

        /* Strict-lock fast-path anti-bounce: ignore non-strict (4K->4K) or quarter-res (<45%) passes! */
        if (wk->fast_match_only && wk->fast_target_strict_up && (!strict_up || !is_tsr_scale)) {
            return;
        }

        if (split_unsafe_mask == 0u &&
            wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
            call_depth <= 1u &&
            disp_len == 5u &&
            !wk->cur_ib1_overflow &&
            !(wk->root_truncated && wk->cur_ib1_chain_n == 0u)) {
            if (call_depth == 0u &&
                wk->cur_ib1_va != 0u &&
                disp_off <= wk->cur_ib1_wc &&
                disp_len <= wk->cur_ib1_wc - disp_off) {
                split_ok = 1;
            } else if (call_depth == 1u &&
                       !wk->cur_ib2_overflow &&
                       wk->cur_ib1_va != 0u &&
                       wk->cur_ib2_va != 0u &&
                       wk->cur_ib1_call_off <= wk->cur_ib1_wc &&
                       wk->cur_ib1_call_len <= wk->cur_ib1_wc - wk->cur_ib1_call_off &&
                       disp_off <= wk->cur_ib2_wc &&
                       disp_len <= wk->cur_ib2_wc - disp_off) {
                split_ok = 1;
            }
        }
        if (hdr_col_out != 0u && (!strict_up || is_tsr_scale)) {
            out_eligible =
                opti_probe_dims_match_display_out(out_w, out_h, wk->display_w, wk->display_h) ||
                (!is_dcb_1d && gy16 > 1u &&
                 opti_tsharp_base_addr(wk->disp_cands[col_idx].desc.words) !=
                     opti_tsharp_base_addr(wk->disp_cands[out_idx].desc.words) &&
                 strict_up && col_w >= 960u && col_h >= 540u && out_w >= 1920u && out_h >= 1080u &&
                 exact_out_grid &&
                 opti_aspect_matches_display(out_w, out_h,
                                             wk->display_w > 0u ? wk->display_w : 3840u,
                                             wk->display_h > 0u ? wk->display_h : 2160u));
        }

        /*
         * Score hierarchy:
         *   Strict TSR (>=45% scale, true-HDR): (7500 direct / 7000 inh) + exact_grid(500) + out_w + (col_w >> 3)
         *   Dual-4K (!strict_up, true-HDR):     (5500 direct / 5000 inh) + exact_grid(500) + out_w
         *   Quarter-res bloom (<45%, true-HDR): 4500 + out_w + (col_w >> 3) (below TSR & dual-4K!)
         *   Non-HDR (0x32):                     4000 + out_w
         *   Splice-eligible plain-2D (t=9/9, dcc<2): +16000 (+8000 if split_ok) so unspliceable
         *   HistoryOutput.ColorArray (t=9/13) or DCC=2 passes can never clobber SceneColorOutput!
         */
        if (!hdr_col_out) {
            score = 4000u + out_w;
        } else if (strict_up && is_tsr_scale) {
            score = ((inh_mask == 0u) ? 7500u : 7000u) + (exact_out_grid ? 500u : 0u) + out_w + (col_w >> 3);
            /* Prefer a full-display HDR candidate over half-size intermediate passes. */
            if (wk->display_w >= 3840u && out_w <= wk->display_w / 2u) score -= 1500u;
        } else if (!strict_up) {
            score = ((inh_mask == 0u) ? 5500u : 5000u) + (exact_out_grid ? 500u : 0u) + out_w;
        } else {
            score = 4500u + out_w + (col_w >> 3);
        }
        if (!role_bases_distinct || chain_blocked_sub) {
            out_eligible = 0;
        }
        {
            const uint32_t *out_w_desc = wk->disp_cands[out_idx].desc.words;
            const int       out_slice0_ok =
                (opti_probe_sh2_array_out() &&
                 color_is_2d && out_is_array &&
                 (out_w_desc[4] & 0x1FFF0000u) == 0u &&
                 (out_w_desc[3] & 0xFF000u) == 0u &&
                 out_w_desc[6] == 0u && out_w_desc[7] == 0u &&
                 opti_tsharp_swizzle_mode(out_w_desc) == 27u &&
                 gx == 480u && gy16 == 270u &&
                 out_w == 3840u && out_h == 2160u &&
                 (wk->disp_cands[out_idx].data_format == 0x24u ||
                  wk->disp_cands[out_idx].data_format == 0x47u) &&
                 strict_up && is_tsr_scale &&
                 col_w >= 960u && col_h >= 540u &&
                 dep_w > 0u && dep_w == mv_w && dep_h == mv_h &&
                 opti_probe_fsr_requested())
                    ? 1
                    : 0;
            if (out_eligible && is_2d_col_out && dcc_ok && col_render_ok) {
                score += 16000u;
                if (split_ok) {
                    score += 8000u;
                }
            } else if (out_eligible && out_slice0_ok && dcc_ok && col_render_ok) {
                score += 14000u;
                if (split_ok) {
                    score += 8000u;
                }
            }
        }
        cluster_hit = 1;
        wk->clusters_found++;
        if (wk->disp_cands[col_idx].inferred_role == (uint8_t)OPTI_ROLE_OUTPUT) {
            wk->disp_cands[col_idx].inferred_role = (uint8_t)OPTI_ROLE_COLOR;
        }
        if (wk->record_census) {
            opti_probe_census_add_cl(wk->census_cl, gx, gy16,
                                     col_w, col_h, wk->disp_cands[col_idx].data_format,
                                     out_w, out_h, wk->disp_cands[out_idx].data_format,
                                     1u);
        }
        for (k = 0u; k < 4u; ++k) {
            if (idxs[k] >= 0) {
                OptiProbeCandidate *c = &wk->disp_cands[idxs[k]];
                float               b = c->confidence + 0.06f;
                c->confidence         = b > 0.99f ? 0.99f : b;
            }
        }
        /* Prefer higher score; on equal score pick the LATER/FINAL TSR dispatch before ToneMapper.
         * Invalid aliased roles and the guarded sub-display chain are never selectable. */
        if (!role_bases_distinct || chain_blocked_sub) {
            cluster_hit = 0;
        } else if (score >= wk->best_cluster_score) {
            wk->best_cluster_score          = score;
            wk->best_cluster_gx             = gx;
            wk->best_cluster_gy             = gy16;
            wk->best_cluster.valid          = 1u;
            wk->best_cluster.queue_kind     = wk->queue_kind;
            wk->best_cluster.call_depth     = (uint8_t)(call_depth > 255u ? 255u : call_depth);
            wk->best_cluster.hdr_col_out    = hdr_col_out;
            wk->best_cluster.inherited_mask = inh_mask;
            wk->best_cluster.gx             = gx;
            wk->best_cluster.gy             = gy16;
            wk->best_cluster.dep_src_gx     = inh_dep ? inh_dep->src_gx : 0u;
            wk->best_cluster.dep_src_gy     = inh_dep ? inh_dep->src_gy : 0u;
            wk->best_cluster.dep_src_pgm    = inh_dep ? inh_dep->src_pgm : 0ull;
            wk->best_cluster.mv_src_gx      = inh_mv ? inh_mv->src_gx : 0u;
            wk->best_cluster.mv_src_gy      = inh_mv ? inh_mv->src_gy : 0u;
            wk->best_cluster.mv_src_pgm     = inh_mv ? inh_mv->src_pgm : 0ull;
            wk->best_cluster.pkt_va         = pkt_va;
            wk->best_cluster.cs_pgm         = opti_probe_cur_cs_pgm(wk);
            memcpy(wk->best_cluster.cs_sh_regs, wk->cs_sh_regs, sizeof(wk->best_cluster.cs_sh_regs));
            memcpy(wk->best_cluster.cs_sh_valid, wk->cs_sh_valid, sizeof(wk->best_cluster.cs_sh_valid));
            memset(&wk->best_cluster.split, 0, sizeof(wk->best_cluster.split));
            wk->best_cluster.split_ib1_chains = wk->cur_ib1_chain_n;
            wk->best_cluster.split_rej_mask   = 0u;
            if (split_unsafe_mask == 0u &&
                wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
                call_depth <= 1u &&
                disp_len == 5u &&
                !wk->cur_ib1_overflow &&
                !(wk->root_truncated && wk->cur_ib1_chain_n == 0u)) {
                if (call_depth == 0u &&
                    wk->cur_ib1_va != 0u &&
                    disp_off <= wk->cur_ib1_wc &&
                    disp_len <= wk->cur_ib1_wc - disp_off) {
                    wk->best_cluster.split.valid       = 1u;
                    wk->best_cluster.split.call_depth  = 0u;
                    wk->best_cluster.split.ib1_chain_n = wk->cur_ib1_chain_n;
                    wk->best_cluster.split.ib1_cur_va  = wk->cur_ib1_va;
                    wk->best_cluster.split.ib1_cur_wc  = wk->cur_ib1_wc;
                    wk->best_cluster.split.ib1_cut_off = disp_off;
                    wk->best_cluster.split.ib1_cut_len = disp_len;
                    if (wk->cur_ib1_chain_n > 0u) {
                        memcpy(wk->best_cluster.split.ib1_chains,
                               wk->cur_ib1_chains,
                               (size_t)wk->cur_ib1_chain_n * sizeof(OptiProbeIbSeg));
                    }
                } else if (call_depth == 1u &&
                           !wk->cur_ib2_overflow &&
                           wk->cur_ib1_va != 0u &&
                           wk->cur_ib2_va != 0u &&
                           wk->cur_ib1_call_off <= wk->cur_ib1_wc &&
                           wk->cur_ib1_call_len <= wk->cur_ib1_wc - wk->cur_ib1_call_off &&
                           disp_off <= wk->cur_ib2_wc &&
                           disp_len <= wk->cur_ib2_wc - disp_off) {
                    wk->best_cluster.split.valid       = 1u;
                    wk->best_cluster.split.call_depth  = 1u;
                    wk->best_cluster.split.ib1_chain_n = wk->cur_ib1_chain_n;
                    wk->best_cluster.split.ib2_chain_n = wk->cur_ib2_chain_n;
                    wk->best_cluster.split.ib1_cur_va  = wk->cur_ib1_va;
                    wk->best_cluster.split.ib1_cur_wc  = wk->cur_ib1_wc;
                    wk->best_cluster.split.ib1_cut_off = wk->cur_ib1_call_off;
                    wk->best_cluster.split.ib1_cut_len = wk->cur_ib1_call_len;
                    wk->best_cluster.split.ib2_cur_va  = wk->cur_ib2_va;
                    wk->best_cluster.split.ib2_cur_wc  = wk->cur_ib2_wc;
                    wk->best_cluster.split.ib2_cut_off = disp_off;
                    wk->best_cluster.split.ib2_cut_len = disp_len;
                    if (wk->cur_ib1_chain_n > 0u) {
                        memcpy(wk->best_cluster.split.ib1_chains,
                               wk->cur_ib1_chains,
                               (size_t)wk->cur_ib1_chain_n * sizeof(OptiProbeIbSeg));
                    }
                    if (wk->cur_ib2_chain_n > 0u) {
                        memcpy(wk->best_cluster.split.ib2_chains,
                               wk->cur_ib2_chains,
                               (size_t)wk->cur_ib2_chain_n * sizeof(OptiProbeIbSeg));
                    }
                }
            }
            if (!wk->best_cluster.split.valid) {
                uint8_t rmask = split_unsafe_mask;
                if (wk->cur_ib1_overflow || (call_depth == 1u && wk->cur_ib2_overflow)) {
                    rmask |= 0x10u;
                }
                if (wk->root_truncated && wk->cur_ib1_chain_n == 0u) {
                    rmask |= 0x20u;
                }
                if (wk->queue_kind != (uint8_t)OPTI_SPLICE_QUEUE_DCB ||
                    call_depth > 1u || disp_len != 5u) {
                    rmask |= 0x40u;
                }
                if (rmask == 0u) {
                    rmask = 0x80u;
                }
                wk->best_cluster.split_rej_mask = rmask;
            }
            for (k = 0u; k < 4u; ++k) {
                if (idxs[k] >= 0) {
                    const OptiProbeCandidate *c = &wk->disp_cands[idxs[k]];
                    wk->best_cluster.role[k].desc    = c->desc;
                    wk->best_cluster.role[k].base_va = opti_tsharp_base_addr(c->desc.words);
                    wk->best_cluster.role[k].width   = (uint16_t)(c->width > 65535u ? 65535u : c->width);
                    wk->best_cluster.role[k].height  = (uint16_t)(c->height > 65535u ? 65535u : c->height);
                    wk->best_cluster.role[k].fmt     = (uint16_t)(c->data_format & 0xFFFFu);
                } else {
                    const OptiProbeStickySlot *sl = (k == 1u) ? inh_dep : inh_mv;
                    wk->best_cluster.role[k].desc    = sl->desc;
                    wk->best_cluster.role[k].base_va = sl->base_va;
                    wk->best_cluster.role[k].width   = sl->width;
                    wk->best_cluster.role[k].height  = sl->height;
                    wk->best_cluster.role[k].fmt     = sl->fmt;
                }
            }
            wk->best_cluster.view_w = 0u;
            wk->best_cluster.view_h = 0u;
            if (opti_probe_is_ue_engine_active() &&
                col_w < out_w && col_h < out_h &&
                wk->disp_cb_count > 0u) {
                uint16_t vw = 0u;
                uint16_t vh = 0u;
                if (opti_probe_extract_cb_viewport(wk, col_w, col_h, out_w, out_h, &vw, &vh)) {
                    wk->best_cluster.view_w = vw;
                    wk->best_cluster.view_h = vh;
                }
            }
            /* Only early-stop when matching a pinned shader PC (fast_target_pgm_n > 0u); during
             * ue5_splice self-heal (fast_target_pgm_n == 0u), walk the full DCB so the final
             * highest-scoring TSRUpdateHistoryCS pass wins instead of an earlier intermediate pass! */
            if (wk->fast_match_only && wk->fast_target_pgm_n > 0u &&
                fast_is_target && wk->best_cluster.valid) {
                uint32_t er_rw = 0u, er_rh = 0u, er_ow = 0u, er_oh = 0u;
                if (opti_probe_cluster_can_splice_dcb(&wk->best_cluster, &er_rw, &er_rh, &er_ow, &er_oh) &&
                    (!wk->fast_target_strict_up || (er_rw < er_ow && er_rh < er_oh))) {
                    const uint32_t er_segs = (wk->fast_max_split_segs > 0u)
                                                 ? opti_probe_count_split_site_segs(&wk->best_cluster.split, (1u << 20))
                                                 : 1u;
                    if (wk->fast_max_split_segs == 0u || (er_segs > 0u && er_segs <= wk->fast_max_split_segs)) {
                        wk->early_stop = 1u;
                    }
                }
            }
        }
    } else if (roles_present >= 2 && dispatch_covers_out) {
        uint32_t score = (uint32_t)roles_present * 1000u;
        if (score > wk->best_cluster_score) {
            wk->best_cluster_score = score;
            wk->best_cluster_gx    = gx;
            wk->best_cluster_gy    = gy16;
        }
    }

    /* Merge per-dispatch candidates into frame summary (pin winning cluster roles against eviction!) */
    if (!wk->fast_match_only && wk->out) {
        for (i = 0u; i < wk->disp_cand_count; ++i) {
            int is_win = cluster_hit && ((int)i == col_idx || (int)i == dep_idx ||
                                         (int)i == mv_idx || (int)i == out_idx);
            opti_probe_merge_candidate(wk, &wk->disp_cands[i], gx16, gy16, is_win);
        }
        if (cluster_hit && inh_dep) {
            OptiProbeCandidate sc;
            memset(&sc, 0, sizeof(sc));
            sc.desc          = inh_dep->desc;
            sc.width         = inh_dep->width;
            sc.height        = inh_dep->height;
            sc.data_format   = inh_dep->fmt;
            sc.use_count     = 1u;
            sc.inferred_role = (uint8_t)OPTI_ROLE_DEPTH;
            sc.confidence    = (inh_dep->confidence + 0.06f > 0.99f) ? 0.99f : (inh_dep->confidence + 0.06f);
            opti_probe_merge_candidate(wk, &sc, gx16, gy16, 1);
        }
        if (cluster_hit && inh_mv) {
            OptiProbeCandidate sc;
            memset(&sc, 0, sizeof(sc));
            sc.desc          = inh_mv->desc;
            sc.width         = inh_mv->width;
            sc.height        = inh_mv->height;
            sc.data_format   = inh_mv->fmt;
            sc.use_count     = 1u;
            sc.inferred_role = (uint8_t)OPTI_ROLE_MV;
            sc.confidence    = (inh_mv->confidence + 0.06f > 0.99f) ? 0.99f : (inh_mv->confidence + 0.06f);
            opti_probe_merge_candidate(wk, &sc, gx16, gy16, 1);
        }
    }
}

static void opti_probe_check_ps_ud_pairs(OptiProbeWalker *wk,
                                         const uint32_t  *vals,
                                         const uint8_t   *have,
                                         uint32_t         start,
                                         uint32_t         end) {
    uint32_t r;
    for (r = start; r + 1u < end; ++r) {
        if (have[r] && have[r + 1u] && (vals[r + 1u] >> 16) == 0u) {
            uint64_t ptr = ((uint64_t)(vals[r + 1u] & 0xFFFFu) << 32) | (uint64_t)vals[r];
            if ((ptr & 3ull) == 0ull && opti_mem_is_plausible_addr(ptr)) {
                opti_probe_scan_ps_ud_table(wk, ptr);
                ++r;
            }
        }
    }
}

typedef struct OptiProbePsScanAcc {
    uint32_t sub_hdr_w;
    uint32_t sub_hdr_h;
    uint32_t sub_hdr_fmt;
    uint64_t sub_hdr_base;
    uint32_t at4k_out_w;
    uint32_t at4k_out_h;
    uint32_t at4k_out_fmt;
    uint64_t at4k_out_base;
    int      at4k_out_prio;
    uint32_t any_hdr_w;
    uint32_t any_hdr_h;
    uint32_t any_hdr_fmt;
} OptiProbePsScanAcc;

static void opti_probe_write_ps_ud(OptiProbeWalker *wk, uint32_t reg, uint32_t v) {
    if (reg >= OPTI_SH_PS_UD_START && reg < OPTI_SH_PS_UD_END) {
        uint32_t idx        = reg - OPTI_SH_PS_UD_START;
        wk->ps_ud_val[idx]  = v;
        wk->ps_ud_have[idx] = 1u;
    }
}

static void opti_probe_write_cx_reg(OptiProbeWalker *wk, uint32_t reg, uint32_t v) {
    if (reg >= 0xA000u && reg < 0xA400u) {
        reg -= 0xA000u;
    }
    if (reg == OPTI_CX_CB_TARGET_MASK) {
        wk->cb_target_mask = v;
        wk->cb_have_mask   = 1u;
    } else if (reg == OPTI_CX_CB_COLOR0_INFO) {
        wk->cb0_info      = v;
        wk->cb0_have_info = 1u;
    } else if (reg == OPTI_CX_CB_COLOR0_ATTRIB2) {
        wk->cb0_attrib2      = v;
        wk->cb0_have_attrib2 = 1u;
    }
}

static void opti_probe_ps_consider_tsharp(OptiProbeWalker    *wk,
                                          OptiProbePsScanAcc *acc,
                                          const uint32_t      w[8]) {
    uint32_t tw;
    uint32_t th;
    uint32_t fmt;
    uint64_t base;

    if (!opti_tsharp_is_plausible_2d(w)) {
        return;
    }
    tw   = opti_tsharp_width(w);
    th   = opti_tsharp_height(w);
    fmt  = opti_tsharp_format(w);
    base = opti_tsharp_base_addr(w);
    if (base == 0u || tw < 960u || th < 540u || tw > 4096u || th > 2160u || tw == th ||
        !opti_aspect_matches_display(tw, th, wk->display_w, wk->display_h)) {
        return;
    }
    if (opti_fmt_is_true_hdr(fmt)) {
        if (tw > acc->any_hdr_w) {
            acc->any_hdr_w   = tw;
            acc->any_hdr_h   = th;
            acc->any_hdr_fmt = fmt;
        }
        if (opti_probe_is_sub_disp(tw, th, wk->display_w, wk->display_h)) {
            wk->saw_sub4k_hdr = 1u;
            if (tw > acc->sub_hdr_w) {
                acc->sub_hdr_w    = tw;
                acc->sub_hdr_h    = th;
                acc->sub_hdr_fmt  = fmt;
                acc->sub_hdr_base = base;
            }
        }
    }
    if (opti_fmt_is_any_color_out(fmt) &&
        opti_probe_is_at_disp(tw, th, wk->display_w, wk->display_h)) {
        int prio = opti_fmt_is_true_hdr(fmt)
                       ? 3
                       : (fmt == OPTI_GFX10_FMT_2_10_10_10_UNORM ? 2 : 1);
        if (prio > acc->at4k_out_prio ||
            (prio == acc->at4k_out_prio && tw >= acc->at4k_out_w)) {
            acc->at4k_out_prio = prio;
            acc->at4k_out_w    = tw;
            acc->at4k_out_h    = th;
            acc->at4k_out_fmt  = fmt;
            acc->at4k_out_base = base;
        }
    }
}

static void opti_probe_ps_scan_table(OptiProbeWalker    *wk,
                                     OptiProbePsScanAcc *acc,
                                     uint64_t            ptr,
                                     int                 depth,
                                     size_t              hint_bytes,
                                     uint64_t            ps_seen[16],
                                     uint32_t           *ps_seen_n,
                                     uint32_t           *nested_used) {
    size_t   scan_cap;
    uint8_t *scratch;
    size_t   avail;
    uint32_t off;
    uint32_t si;

    if (!wk || !acc || !ps_seen || !ps_seen_n || !nested_used ||
        depth < 0 || depth > 1 ||
        (ptr & 3ull) != 0ull || !opti_mem_is_plausible_addr(ptr)) {
        return;
    }
    for (si = 0u; si < *ps_seen_n && si < 16u; ++si) {
        if (ps_seen[si] == ptr) {
            return;
        }
    }
    if (*ps_seen_n >= 16u) {
        return;
    }
    ps_seen[(*ps_seen_n)++] = ptr;

    scan_cap = (depth == 0) ? OPTI_PROBE_PS_TABLE_SCAN_BYTES : OPTI_PROBE_SUB_TABLE_SCAN_BYTES;
    if (hint_bytes >= 32u && hint_bytes < scan_cap) {
        scan_cap = hint_bytes;
    }
    scratch = (depth == 0) ? wk->tbl_scratch : wk->sub_tbl_scratch[0];

    avail = opti_mem_readable_span(ptr, scan_cap);
    if (avail < 32u) {
        return;
    }
    if (avail > scan_cap) {
        avail = scan_cap;
    }
    memcpy(scratch, (const void *)(uintptr_t)ptr, avail);

    if (depth == 0) {
        memset(wk->tsharp_cov[0], 0, (size_t)((avail + 3u) >> 2));
    }

    for (off = 0u; off + 32u <= (uint32_t)avail; off += 4u) {
        uint32_t w[8];
        memcpy(w, scratch + off, sizeof(w));
        if (opti_tsharp_is_plausible_2d(w)) {
            opti_probe_ps_consider_tsharp(wk, acc, w);
            if (depth == 0) {
                uint32_t s4 = off >> 2;
                uint32_t k;
                for (k = 0u; k < 8u && s4 + k < (OPTI_PROBE_PS_TABLE_SCAN_BYTES / 4u); ++k) {
                    wk->tsharp_cov[0][s4 + k] = 1u;
                }
            }
            off += 28u;
        }
    }

    /* 1-level nested SRT & GFX10 V# UB traversal (cap 8, strictly read-only!) */
    if (depth == 0) {
        for (off = 0u;
             off + 8u <= (uint32_t)avail && *nested_used < OPTI_PROBE_PS_MAX_NESTED_SRT;
             off += 4u) {
            uint32_t slo = 0u;
            uint32_t shi = 0u;
            uint32_t s4  = off >> 2;
            if (wk->tsharp_cov[0][s4] || wk->tsharp_cov[0][s4 + 1u]) {
                continue;
            }
            memcpy(&slo, scratch + off, sizeof(slo));
            memcpy(&shi, scratch + off + 4u, sizeof(shi));
            if ((shi >> 16) == 0u) {
                uint64_t sub_ptr = ((uint64_t)shi << 32) | (uint64_t)slo;
                if (sub_ptr != ptr &&
                    (sub_ptr & 7ull) == 0ull &&
                    opti_mem_is_plausible_addr(sub_ptr)
#if defined(__PROSPERO__) || defined(__ORBIS__)
                    && sub_ptr >= UINT64_C(0x100000000) && sub_ptr < UINT64_C(0x10000000000)
#endif
                    && opti_mem_readable_span(sub_ptr, 32u) >= 32u) {
                    size_t vb_hint = 0u;
                    if (off + 16u <= (uint32_t)avail &&
                        !wk->tsharp_cov[0][s4 + 2u] &&
                        !wk->tsharp_cov[0][s4 + 3u]) {
                        uint32_t w2 = 0u;
                        uint32_t w3 = 0u;
                        memcpy(&w2, scratch + off + 8u, sizeof(w2));
                        memcpy(&w3, scratch + off + 12u, sizeof(w3));
                        if ((w3 >> 30) == 0u &&
                            (w3 & 0x0FFFu) >= 0x100u &&
                            ((w3 >> 12) & 0x7Fu) != 0u &&
                            w2 >= 32u && w2 <= 65536u) {
                            vb_hint = (size_t)w2;
                        }
                    }
                    (*nested_used)++;
                    opti_probe_ps_scan_table(wk, acc, sub_ptr, 1, vb_hint,
                                             ps_seen, ps_seen_n, nested_used);
                    off += 4u;
                }
            } else if (off + 16u <= (uint32_t)avail &&
                       !wk->tsharp_cov[0][s4 + 2u] &&
                       !wk->tsharp_cov[0][s4 + 3u]) {
                uint32_t w2 = 0u;
                uint32_t w3 = 0u;
                memcpy(&w2, scratch + off + 8u, sizeof(w2));
                memcpy(&w3, scratch + off + 12u, sizeof(w3));
                if ((w3 >> 30) == 0u &&
                    (w3 & 0x0FFFu) >= 0x100u &&
                    ((w3 >> 12) & 0x7Fu) != 0u) {
                    uint32_t stride  = (shi >> 16) & 0x3FFFu;
                    uint64_t ext     = (stride > 1u) ? ((uint64_t)stride * (uint64_t)w2) : (uint64_t)w2;
                    uint64_t sub_ptr = ((uint64_t)(shi & 0xFFFFu) << 32) | (uint64_t)slo;
                    if (ext >= 32ull && ext <= 65536ull &&
                        sub_ptr != ptr &&
                        (sub_ptr & 3ull) == 0ull &&
                        opti_mem_is_plausible_addr(sub_ptr)
#if defined(__PROSPERO__) || defined(__ORBIS__)
                        && sub_ptr >= UINT64_C(0x100000000) && sub_ptr < UINT64_C(0x10000000000)
#endif
                        && opti_mem_readable_span(sub_ptr, 32u) >= 32u) {
                        (*nested_used)++;
                        opti_probe_ps_scan_table(wk, acc, sub_ptr, 1, (size_t)ext,
                                                 ps_seen, ps_seen_n, nested_used);
                        off += 12u;
                    }
                }
            }
        }
    }
}

static void opti_probe_eval_ps_draw(OptiProbeWalker *wk) {
    uint32_t           cb_w;
    uint32_t           cb_h;
    uint32_t           cb_fmt;
    int                cb_en;
    int                cb_is_4k;
    uint64_t           h;
    uint32_t           r;
    uint8_t            inline_used[32];
    uint64_t           ps_seen[16];
    uint32_t           ps_seen_n   = 0u;
    uint32_t           nested_used = 0u;
    OptiProbePsScanAcc acc;
    OptiProbeGpLocPs   cur;

    if (!wk || !wk->record_locator || wk->fast_match_only ||
        wk->queue_kind != (uint8_t)OPTI_SPLICE_QUEUE_DCB) {
        return;
    }

    wk->gp_loc.ps.draws++;

    cb_w     = wk->cb0_have_attrib2 ? (((wk->cb0_attrib2 >> 14) & 0x3FFFu) + 1u) : 0u;
    cb_h     = wk->cb0_have_attrib2 ? ((wk->cb0_attrib2 & 0x3FFFu) + 1u) : 0u;
    cb_fmt   = wk->cb0_have_info ? ((wk->cb0_info >> 2) & 0x1Fu) : 0u;
    cb_en    = (!wk->cb_have_mask || ((wk->cb_target_mask & 0xFu) != 0u)) &&
               (!wk->cb0_have_info || cb_fmt != 0u);
    cb_is_4k = (wk->cb0_have_attrib2 && cb_en &&
                opti_probe_is_at_disp(cb_w, cb_h, wk->display_w, wk->display_h))
                   ? 1
                   : 0;
    if (cb_is_4k) {
        wk->gp_loc.ps.d4k++;
    }

    if (cb_is_4k) {
        if (wk->ps_draw_scans >= OPTI_PROBE_PS_DRAW_SCAN_CAP) {
            return;
        }
    } else if (!wk->cb0_have_attrib2) {
        if (wk->ps_fb_scans >= OPTI_PROBE_PS_DRAW_FB_CAP) {
            return;
        }
    } else {
        return;
    }

    /* Hash ps_ud + cb0 to skip identical back-to-back draws */
    h = UINT64_C(0xCBF29CE484222325);
    for (r = 0u; r < 32u; ++r) {
        if (wk->ps_ud_have[r]) {
            h ^= ((uint64_t)r << 32) | (uint64_t)wk->ps_ud_val[r];
            h *= UINT64_C(0x100000001B3);
        }
    }
    h ^= ((uint64_t)wk->cb0_info << 32) | (uint64_t)wk->cb0_attrib2;
    h *= UINT64_C(0x100000001B3);
    h ^= ((uint64_t)wk->cb0_have_attrib2 << 32) | (uint64_t)wk->cb_target_mask;
    h *= UINT64_C(0x100000001B3);
    if (wk->ps_have_last_hash && h == wk->ps_last_hash) {
        return;
    }
    wk->ps_last_hash      = h;
    wk->ps_have_last_hash = 1u;

    if (cb_is_4k) {
        wk->ps_draw_scans++;
    } else {
        wk->ps_fb_scans++;
    }

    memset(&acc, 0, sizeof(acc));
    memset(inline_used, 0, sizeof(inline_used));
    memset(ps_seen, 0, sizeof(ps_seen));

    for (r = 0u; r + 8u <= 32u; ++r) {
        if (wk->ps_ud_have[r] && wk->ps_ud_have[r + 1u] &&
            wk->ps_ud_have[r + 2u] && wk->ps_ud_have[r + 3u] &&
            wk->ps_ud_have[r + 4u] && wk->ps_ud_have[r + 5u] &&
            wk->ps_ud_have[r + 6u] && wk->ps_ud_have[r + 7u] &&
            opti_tsharp_is_plausible_2d(&wk->ps_ud_val[r])) {
            uint32_t k;
            opti_probe_ps_consider_tsharp(wk, &acc, &wk->ps_ud_val[r]);
            for (k = 0u; k < 8u; ++k) {
                inline_used[r + k] = 1u;
            }
            r += 7u;
        }
    }

    for (r = 0u; r + 1u < 32u; ++r) {
        if (inline_used[r] || inline_used[r + 1u]) {
            continue;
        }
        if (wk->ps_ud_have[r] && wk->ps_ud_have[r + 1u]) {
            uint32_t lo     = wk->ps_ud_val[r];
            uint32_t hi     = wk->ps_ud_val[r + 1u];
            int      clean  = ((hi >> 16) == 0u);
            int      masked = (!clean && (hi & 0xFFFFu) != 0u);
            if (clean || masked) {
                uint64_t ptr = ((uint64_t)(hi & 0xFFFFu) << 32) | (uint64_t)lo;
                int      ok  = ((ptr & 3ull) == 0ull && opti_mem_is_plausible_addr(ptr));
#if defined(__PROSPERO__) || defined(__ORBIS__)
                if (masked &&
                    (ptr < UINT64_C(0x100000000) || ptr >= UINT64_C(0x10000000000))) {
                    ok = 0;
                }
#endif
                if (ok) {
                    opti_probe_ps_scan_table(wk, &acc, ptr, 0, 0u,
                                             ps_seen, &ps_seen_n, &nested_used);
                    ++r;
                }
            }
        }
    }

    if (acc.any_hdr_w > 0u || acc.sub_hdr_w > 0u) {
        wk->gp_loc.ps.hdr_draws++;
    }

    memset(&cur, 0, sizeof(cur));
    if (acc.sub_hdr_w > 0u && cb_is_4k) {
        cur.best_m    = 3u;
        cur.col_w     = (uint16_t)(acc.sub_hdr_w > 65535u ? 65535u : acc.sub_hdr_w);
        cur.col_h     = (uint16_t)(acc.sub_hdr_h > 65535u ? 65535u : acc.sub_hdr_h);
        cur.col_fmt   = (uint16_t)(acc.sub_hdr_fmt & 0xFFFFu);
        cur.out_w     = (uint16_t)(cb_w > 65535u ? 65535u : cb_w);
        cur.out_h     = (uint16_t)(cb_h > 65535u ? 65535u : cb_h);
        cur.out_fmt   = (uint16_t)(cb_fmt & 0xFFFFu);
        cur.out_is_cb = 1u;
        cur.best_hits = 1u;
        cur.valid     = 1u;
    } else if (acc.sub_hdr_w > 0u && acc.at4k_out_w > 0u &&
               acc.at4k_out_base != acc.sub_hdr_base) {
        cur.best_m    = 2u;
        cur.col_w     = (uint16_t)(acc.sub_hdr_w > 65535u ? 65535u : acc.sub_hdr_w);
        cur.col_h     = (uint16_t)(acc.sub_hdr_h > 65535u ? 65535u : acc.sub_hdr_h);
        cur.col_fmt   = (uint16_t)(acc.sub_hdr_fmt & 0xFFFFu);
        cur.out_w     = (uint16_t)(acc.at4k_out_w > 65535u ? 65535u : acc.at4k_out_w);
        cur.out_h     = (uint16_t)(acc.at4k_out_h > 65535u ? 65535u : acc.at4k_out_h);
        cur.out_fmt   = (uint16_t)(acc.at4k_out_fmt & 0xFFFFu);
        cur.out_is_cb = 0u;
        cur.best_hits = 1u;
        cur.valid     = 1u;
    } else if (acc.any_hdr_w > 0u || cb_is_4k) {
        uint32_t cw = acc.sub_hdr_w ? acc.sub_hdr_w : acc.any_hdr_w;
        uint32_t ch = acc.sub_hdr_w ? acc.sub_hdr_h : acc.any_hdr_h;
        uint32_t cf = acc.sub_hdr_w ? acc.sub_hdr_fmt : acc.any_hdr_fmt;
        cur.best_m    = 1u;
        cur.col_w     = (uint16_t)(cw > 65535u ? 65535u : cw);
        cur.col_h     = (uint16_t)(ch > 65535u ? 65535u : ch);
        cur.col_fmt   = (uint16_t)(cf & 0xFFFFu);
        if (cb_is_4k) {
            cur.out_w     = (uint16_t)(cb_w > 65535u ? 65535u : cb_w);
            cur.out_h     = (uint16_t)(cb_h > 65535u ? 65535u : cb_h);
            cur.out_fmt   = (uint16_t)(cb_fmt & 0xFFFFu);
            cur.out_is_cb = 1u;
        } else if (acc.at4k_out_w > 0u) {
            cur.out_w     = (uint16_t)(acc.at4k_out_w > 65535u ? 65535u : acc.at4k_out_w);
            cur.out_h     = (uint16_t)(acc.at4k_out_h > 65535u ? 65535u : acc.at4k_out_h);
            cur.out_fmt   = (uint16_t)(acc.at4k_out_fmt & 0xFFFFu);
            cur.out_is_cb = 0u;
        }
        cur.best_hits = 1u;
        cur.valid     = 1u;
    }

    if (cur.valid) {
        /* Merge best match only (draws/d4k/hdr_draws already incremented above!) */
        opti_probe_gp_loc_merge_ps(&wk->gp_loc.ps, &cur);
    }
}

static void opti_probe_write_cs_reg(OptiProbeWalker *wk, uint32_t reg, uint32_t v, int replay_safe) {
    if (reg >= OPTI_CS_SH_REG_BASE &&
        reg < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT) {
        uint32_t sh_i = reg - OPTI_CS_SH_REG_BASE;
        if (replay_safe) {
            wk->cs_sh_regs[sh_i]  = v;
            wk->cs_sh_valid[sh_i] = 1u;
        } else {
            /* Indexed/offset/heuristic SH writes cannot be replayed literally via raw 0x76 */
            wk->cs_sh_valid[sh_i] = 0u;
        }
    }
    if (reg >= OPTI_SH_CS_UD_START &&
        reg < OPTI_SH_CS_UD_START + OPTI_SH_CS_UD_COUNT) {
        uint32_t idx        = reg - OPTI_SH_CS_UD_START;
        wk->cs_ud_val[idx]  = v;
        wk->cs_ud_have[idx] = 1u;
        wk->cs_diag.cnt_cs_writes++;
    } else if (reg == OPTI_SH_CS_PGM_LO) {
        wk->cs_pgm_lo    = v;
        wk->cs_pgm_have |= 1u;
    } else if (reg == OPTI_SH_CS_PGM_HI) {
        wk->cs_pgm_hi    = v;
        wk->cs_pgm_have |= 2u;
    }
}

static void opti_probe_walk_pm4(OptiProbeWalker *wk,
                                const uint32_t  *words,
                                size_t           word_count,
                                int              hop_depth,
                                uint32_t         call_depth) {
    size_t   i             = 0u;
    size_t   cond_end      = 0u;
    uint8_t  chain_in_cond = 0u;
    int      max_d;
    uint32_t word_cap;
    if (!wk || !words || word_count == 0u || wk->early_stop) {
        return;
    }
    max_d = (wk->max_depth > 0) ? wk->max_depth : OPTI_PROBE_MAX_DEPTH;
    if (hop_depth > max_d) {
        return;
    }
    word_cap = (wk->max_walk_words > 0u) ? wk->max_walk_words : OPTI_PROBE_LIVE_WALK_WORDS_MAX;
    if (hop_depth == 0) {
        (void)opti_probe_mark_seen(wk, (uint64_t)(uintptr_t)words ^ UINT64_C(0x8000000000000000));
        wk->cur_ib1_va       = (uint64_t)(uintptr_t)words;
        wk->cur_ib1_wc       = (uint32_t)(word_count > 0xFFFFFFFFu ? 0xFFFFFFFFu : word_count);
        wk->cur_ib1_chain_n  = 0u;
        wk->cur_ib1_overflow = 0u;
        wk->cur_ib1_call_off = 0u;
        wk->cur_ib1_call_len = 0u;
    } else if (call_depth == 1u) {
        wk->cur_ib2_va       = (uint64_t)(uintptr_t)words;
        wk->cur_ib2_wc       = (uint32_t)(word_count > 0xFFFFFFFFu ? 0xFFFFFFFFu : word_count);
        wk->cur_ib2_chain_n  = 0u;
        wk->cur_ib2_overflow = 0u;
    }

    while (i < word_count && !wk->early_stop) {
        uint32_t h;
        uint32_t type;
        size_t   size;
        if (wk->max_ib_hops > 0u && wk->words_walked >= word_cap) {
            if (wk->out) {
                wk->out->truncated = 1u;
            }
            break;
        }
        h    = words[i];
        type = h >> 30;
        size = (type == 2u || (h & ~2u) == OPTI_PM4_NOP1)
                   ? 1u
                   : (size_t)(((h >> 16) & 0x3FFFu) + 2u);
        if (type == 1u || size == 0u || size > word_count - i) {
            break;
        }
        if (wk->words_walked <= 0x7FFFFFFFu) {
            wk->words_walked += (uint32_t)size;
        }

        if (type == 3u) {
            uint32_t op = (h >> 8) & 0xFFu;
            if (op == OPTI_PM4_OP_DISPATCH_DIR) {
                wk->cs_diag.cnt_dir++;
                if (wk->record_locator && wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) {
                    wk->gp_loc.acb_disps++;
                }
                if (wk->out) {
                    wk->out->total_dispatches++;
                }
                if (size >= 4u) {
                    uint32_t      dgx               = words[i + 1u];
                    uint32_t      dgy               = words[i + 2u];
                    uint32_t      dgz               = words[i + 3u];
                    const uint8_t split_unsafe_mask = (uint8_t)(((h & 1u) != 0u ? 0x01u : 0u) |
                                                                (i < cond_end ? 0x02u : 0u) |
                                                                (chain_in_cond != 0u ? 0x04u : 0u) |
                                                                (wk->parent_in_cond != 0u ? 0x08u : 0u));
                    if (dgy == 1u && dgz == 1u && dgx >= 1024u) {
                        wk->cs_diag.cnt_1d++;
                    }
                    opti_probe_eval_dispatch(wk,
                                             (uint64_t)(uintptr_t)&words[i],
                                             call_depth,
                                             (uint32_t)i,
                                             (uint32_t)size,
                                             split_unsafe_mask,
                                             dgx, dgy, dgz);
                    if (wk->early_stop) {
                        break;
                    }
                }
            } else if (op == OPTI_PM4_OP_DISPATCH_IND) {
                wk->cs_diag.cnt_ind++;
                if (wk->record_locator && wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) {
                    wk->gp_loc.acb_disps++;
                }
                if (wk->out) {
                    wk->out->total_dispatches++;
                }
                /* Strictly READ-ONLY diagnostic scan on PKT3_DISPATCH_INDIRECT (NEVER splices!) */
                if (!wk->fast_match_only && wk->ind_diag_scans < OPTI_PROBE_IND_DIAG_CAP) {
                    wk->ind_diag_scans++;
                    opti_probe_scan_disp_cands(wk);
                    opti_probe_record_hdr_disp_and_ud(wk, call_depth, 0u, 0u, 0u, 0, 0);
                }
            } else if (op == OPTI_PM4_OP_SET_PREDICATION && size >= 3u) {
                if (size >= 4u) {
                    /* GFX9/GFX10+ 4-dword format: [1]=pred_op (bits[31:28], 0=disable), [2]=addr_lo, [3]=addr_hi */
                    uint32_t pred_op = (words[i + 1u] >> 28) & 0xFu;
                    uint64_t pred_va = ((uint64_t)(words[i + 3u] & 0xFFFFu) << 32) |
                                       (uint64_t)words[i + 2u];
                    wk->pred_active  = (pred_op != 0u && pred_va != 0ull) ? 1u : 0u;
                } else {
                    uint64_t pred_va = ((uint64_t)(words[i + 2u] & 0xFFFFu) << 32) |
                                       (uint64_t)words[i + 1u];
                    wk->pred_active  = (pred_va != 0ull) ? 1u : 0u;
                }
            } else if (op == OPTI_PM4_OP_COND_EXEC && size >= 4u) {
                uint32_t exec_dw = (size >= 5u) ? (words[i + 4u] & 0x3FFFu) : (words[i + 3u] & 0x3FFFu);
                size_t   end_w   = i + size + (size_t)exec_dw;
                if (end_w > cond_end) {
                    cond_end = end_w;
                }
            } else if (op == OPTI_PM4_OP_PRED_EXEC && size >= 2u) {
                uint32_t exec_dw = words[i + 1u] & 0x3FFFu;
                size_t   end_w   = i + size + (size_t)exec_dw;
                if (end_w > cond_end) {
                    cond_end = end_w;
                }
            } else if (opti_pm4_is_draw_op(op)) {
                if (wk->record_locator && !wk->fast_match_only &&
                    wk->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB) {
                    opti_probe_eval_ps_draw(wk);
                }
            } else if (op == OPTI_PM4_OP_SET_CTX_REG && size >= 3u) {
                if (!wk->fast_match_only) {
                    uint32_t base_reg = words[i + 1u] & 0xFFFFu;
                    size_t   k;
                    for (k = 0u; k + 2u < size; ++k) {
                        opti_probe_write_cx_reg(wk, base_reg + (uint32_t)k, words[i + 2u + k]);
                    }
                }
            } else if ((op == OPTI_PM4_OP_SET_SH_REG || op == OPTI_PM4_OP_SET_SH_REG_IDX) && size >= 3u) {
                uint32_t ps_val[OPTI_SH_PS_UD_END];
                uint8_t  ps_have[OPTI_SH_PS_UD_END];
                uint32_t base_reg    = words[i + 1u] & 0xFFFFu;
                int      replay_safe = (op == OPTI_PM4_OP_SET_SH_REG ||
                                        ((words[i + 1u] >> 28) & 0xFu) == 0u)
                                           ? 1
                                           : 0;
                size_t   k;
                int      ps_any = 0;

                if (op == OPTI_PM4_OP_SET_SH_REG) {
                    wk->cs_diag.cnt_sh76++;
                } else {
                    wk->cs_diag.cnt_sh9b++;
                }

                if (!wk->fast_match_only) {
                    memset(ps_val, 0, sizeof(ps_val));
                    memset(ps_have, 0, sizeof(ps_have));
                }

                for (k = 0u; k + 2u < size; ++k) {
                    uint32_t reg = base_reg + (uint32_t)k;
                    uint32_t v   = words[i + 2u + k];
                    if (reg >= OPTI_CS_SH_REG_BASE &&
                        reg < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT) {
                        opti_probe_write_cs_reg(wk, reg, v, replay_safe);
                    } else if (!wk->fast_match_only &&
                               reg >= OPTI_SH_PS_UD_START && reg < OPTI_SH_PS_UD_END) {
                        ps_val[reg]  = v;
                        ps_have[reg] = 1u;
                        ps_any       = 1;
                        opti_probe_write_ps_ud(wk, reg, v);
                    }
                }
                if (ps_any) {
                    opti_probe_check_ps_ud_pairs(wk, ps_val, ps_have,
                                                 OPTI_SH_PS_UD_START, OPTI_SH_PS_UD_END);
                }
            } else if (op == OPTI_PM4_OP_SET_SH_REG_OFF && size >= 4u) {
                uint32_t base_reg = words[i + 1u] & 0xFFFFu;
                uint32_t k;
                wk->cs_diag.cnt_sh77++;
                for (k = 0u; k < 2u; ++k) {
                    uint32_t reg = base_reg + k;
                    if (reg >= OPTI_CS_SH_REG_BASE &&
                        reg < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT) {
                        opti_probe_write_cs_reg(wk, reg, words[i + 2u + k], 0);
                    } else if (!wk->fast_match_only &&
                               reg >= OPTI_SH_PS_UD_START && reg < OPTI_SH_PS_UD_END) {
                        opti_probe_write_ps_ud(wk, reg, words[i + 2u + k]);
                    }
                }
            } else if ((op == OPTI_PM4_OP_LOAD_SH_TBL ||
                        op == OPTI_PM4_OP_LOAD_CX_TBL ||
                        op == OPTI_PM4_OP_LOAD_REG_IND) && size >= 5u) {
                if (op == OPTI_PM4_OP_LOAD_CX_TBL && wk->fast_match_only) {
                    /* Context registers never affect compute shaders: 0 syscalls, 0 reads! */
                } else {
                    uint64_t tbl_addr = ((uint64_t)words[i + 2u] << 32) |
                                        (uint64_t)(words[i + 1u] & ~3u);
                    int      handled_contig = 0;

                    /* GFX10 PKT3_LOAD_SH_REG_INDEX (0x63) contiguous dword load (bit 31 == 0 && reg_off != 0) */
                    if (op == OPTI_PM4_OP_LOAD_SH_TBL &&
                        (words[i + 3u] >> 31) == 0u &&
                        (words[i + 3u] & 0xFFFFu) != 0u) {
                        uint32_t reg_off = words[i + 3u] & 0xFFFFu;
                        uint32_t cnt     = words[i + 4u] & 0x3FFFu;
                        int touches_cs   = (reg_off < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT &&
                                            reg_off + cnt > OPTI_CS_SH_REG_BASE);
                        int touches_ps   = (!wk->fast_match_only &&
                                            reg_off >= OPTI_SH_PS_UD_START &&
                                            reg_off < OPTI_SH_PS_UD_END &&
                                            reg_off + cnt > OPTI_SH_PS_UD_START);
                        handled_contig = 1; /* Never fall through to Sony pair table for contiguous SH loads! */
                        if (cnt >= 1u && cnt <= 80u && (touches_cs || touches_ps) &&
                            opti_mem_is_plausible_addr(tbl_addr)) {
                            size_t   rspan    = opti_mem_readable_span(tbl_addr, (size_t)cnt * sizeof(uint32_t));
                            uint32_t safe_cnt = (uint32_t)(rspan / sizeof(uint32_t));
                            if (safe_cnt > 0u) {
                                uint32_t ps_val[OPTI_SH_PS_UD_END];
                                uint8_t  ps_have[OPTI_SH_PS_UD_END];
                                uint32_t k;
                                int      ps_any = 0;

                                wk->cs_diag.cnt_sh63_contig++;
                                if (!wk->fast_match_only) {
                                    memset(ps_val, 0, sizeof(ps_val));
                                    memset(ps_have, 0, sizeof(ps_have));
                                }
                                for (k = 0u; k < safe_cnt; ++k) {
                                    uint32_t reg = reg_off + k;
                                    uint32_t v   = 0u;
                                    memcpy(&v, (const uint8_t *)(uintptr_t)(tbl_addr + (uint64_t)k * 4u), sizeof(v));
                                    if (reg >= OPTI_CS_SH_REG_BASE &&
                                        reg < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT) {
                                        opti_probe_write_cs_reg(wk, reg, v, 1);
                                    } else if (!wk->fast_match_only &&
                                               reg >= OPTI_SH_PS_UD_START && reg < OPTI_SH_PS_UD_END) {
                                        ps_val[reg]  = v;
                                        ps_have[reg] = 1u;
                                        ps_any       = 1;
                                        opti_probe_write_ps_ud(wk, reg, v);
                                    }
                                }
                                if (ps_any) {
                                    opti_probe_check_ps_ud_pairs(wk, ps_val, ps_have,
                                                                 OPTI_SH_PS_UD_START, OPTI_SH_PS_UD_END);
                                }
                            }
                        }
                    } else if (op == OPTI_PM4_OP_LOAD_CX_TBL &&
                               (words[i + 3u] >> 31) == 0u &&
                               (words[i + 3u] & 0xFFFFu) != 0u) {
                        uint32_t reg_off = words[i + 3u] & 0xFFFFu;
                        uint32_t cnt     = words[i + 4u] & 0x3FFFu;
                        int touches_cb   = ((reg_off <= OPTI_CX_CB_TARGET_MASK &&
                                             reg_off + cnt > OPTI_CX_CB_TARGET_MASK) ||
                                            (reg_off <= OPTI_CX_CB_COLOR0_INFO &&
                                             reg_off + cnt > OPTI_CX_CB_COLOR0_INFO) ||
                                            (reg_off <= OPTI_CX_CB_COLOR0_ATTRIB2 &&
                                             reg_off + cnt > OPTI_CX_CB_COLOR0_ATTRIB2));
                        handled_contig = 1; /* Never fall through to Sony pair table for contiguous CX loads! */
                        if (cnt >= 1u && cnt <= 64u && touches_cb &&
                            opti_mem_is_plausible_addr(tbl_addr)) {
                            size_t   rspan    = opti_mem_readable_span(tbl_addr, (size_t)cnt * sizeof(uint32_t));
                            uint32_t safe_cnt = (uint32_t)(rspan / sizeof(uint32_t));
                            if (safe_cnt > 0u) {
                                uint32_t k;
                                for (k = 0u; k < safe_cnt; ++k) {
                                    uint32_t v = 0u;
                                    memcpy(&v, (const uint8_t *)(uintptr_t)(tbl_addr + (uint64_t)k * 4u), sizeof(v));
                                    opti_probe_write_cx_reg(wk, reg_off + k, v);
                                }
                            }
                        }
                    }

                    /* Sony 8-byte (u16 reg, u32 val) register pair table */
                    if (!handled_contig) {
                        uint64_t tbl_bytes = (uint64_t)words[i + 4u] * 8u;
                        if (tbl_bytes > OPTI_PROBE_MAX_TABLE_BYTES) {
                            tbl_bytes = OPTI_PROBE_MAX_TABLE_BYTES;
                        }
                        if (tbl_bytes >= 8u && opti_mem_is_plausible_addr(tbl_addr)) {
                            size_t safe_b = opti_mem_readable_span(tbl_addr, (size_t)tbl_bytes);
                            if (safe_b >= 8u) {
                                uint32_t ps_val[OPTI_SH_PS_UD_END];
                                uint8_t  ps_have[OPTI_SH_PS_UD_END];
                                size_t   r;
                                int      ps_any = 0;

                                if (!wk->fast_match_only) {
                                    memset(ps_val, 0, sizeof(ps_val));
                                    memset(ps_have, 0, sizeof(ps_have));
                                }

                                for (r = 0u; r + 8u <= safe_b; r += 8u) {
                                    uint16_t reg = 0u;
                                    uint32_t v   = 0u;
                                    memcpy(&reg, (const uint8_t *)(uintptr_t)(tbl_addr + r), sizeof(reg));
                                    memcpy(&v, (const uint8_t *)(uintptr_t)(tbl_addr + r + 4u), sizeof(v));
                                    if (reg >= OPTI_CS_SH_REG_BASE &&
                                        reg < OPTI_CS_SH_REG_BASE + OPTI_CS_SH_REG_COUNT) {
                                        opti_probe_write_cs_reg(wk, reg, v, 0);
                                    } else if (!wk->fast_match_only &&
                                               reg >= OPTI_SH_PS_UD_START && reg < OPTI_SH_PS_UD_END) {
                                        ps_val[reg]  = v;
                                        ps_have[reg] = 1u;
                                        ps_any       = 1;
                                        opti_probe_write_ps_ud(wk, reg, v);
                                    } else if (!wk->fast_match_only &&
                                               (op == OPTI_PM4_OP_LOAD_CX_TBL ||
                                                op == OPTI_PM4_OP_LOAD_REG_IND)) {
                                        opti_probe_write_cx_reg(wk, reg, v);
                                    }
                                }
                                if (ps_any) {
                                    opti_probe_check_ps_ud_pairs(wk, ps_val, ps_have,
                                                                 OPTI_SH_PS_UD_START, OPTI_SH_PS_UD_END);
                                }
                            }
                        }
                    }
                }
            } else if ((op == OPTI_PM4_OP_INDIRECT_BUF0 || op == OPTI_PM4_OP_INDIRECT_BUF1) &&
                       size >= 4u) {
                uint64_t ib_addr  = ((uint64_t)(words[i + 2u] & 0xFFFFu) << 32) |
                                    (uint64_t)(words[i + 1u] & ~3u);
                uint32_t ib_words = words[i + 3u] & 0xFFFFFu;
                uint32_t is_chain = (words[i + 3u] >> 20) & 1u;
                uint32_t ib_cap   = (wk->max_ib_hops > 0u && wk->max_ib_hops < OPTI_PROBE_LIVE_IB_BUDGET)
                                        ? wk->max_ib_hops
                                        : OPTI_PROBE_LIVE_IB_BUDGET;
                if (is_chain != 0u) {
                    if (wk->ib_hops_done >= ib_cap ||
                        (wk->max_ib_hops > 0u && wk->words_walked >= word_cap)) {
                        if (wk->out) {
                            wk->out->truncated = 1u;
                        }
                        break;
                    }
                    if (ib_words > 0u && ib_words <= OPTI_PROBE_MAX_IB_WORDS &&
                        opti_mem_is_plausible_addr(ib_addr) &&
                        !opti_probe_mark_seen(wk, ib_addr ^ UINT64_C(0x8000000000000000)) &&
                        opti_mem_is_readable(ib_addr, (size_t)ib_words * sizeof(uint32_t))) {
                        wk->ib_hops_done++;
                        if (i < cond_end || (h & 1u)) {
                            chain_in_cond = 1u;
                        }
                        if (call_depth == 0u) {
                            if (wk->cur_ib1_chain_n < OPTI_PROBE_MAX_IB1_CHAIN_HOPS) {
                                wk->cur_ib1_chains[wk->cur_ib1_chain_n].va    = (uint64_t)(uintptr_t)words;
                                wk->cur_ib1_chains[wk->cur_ib1_chain_n].words = (uint32_t)i;
                                wk->cur_ib1_chains[wk->cur_ib1_chain_n]._pad  = 0u;
                                wk->cur_ib1_chain_n++;
                            } else {
                                wk->cur_ib1_overflow = 1u;
                            }
                            wk->cur_ib1_va = ib_addr;
                            wk->cur_ib1_wc = ib_words;
                        } else if (call_depth == 1u) {
                            if (wk->cur_ib2_chain_n < OPTI_PROBE_MAX_IB2_CHAIN_HOPS) {
                                wk->cur_ib2_chains[wk->cur_ib2_chain_n].va    = (uint64_t)(uintptr_t)words;
                                wk->cur_ib2_chains[wk->cur_ib2_chain_n].words = (uint32_t)i;
                                wk->cur_ib2_chains[wk->cur_ib2_chain_n]._pad  = 0u;
                                wk->cur_ib2_chain_n++;
                            } else {
                                wk->cur_ib2_overflow = 1u;
                            }
                            wk->cur_ib2_va = ib_addr;
                            wk->cur_ib2_wc = ib_words;
                        }
                        /* Hardware tail-jump: 0 recursion stack, hop_depth & call_depth unchanged! */
                        words      = (const uint32_t *)(uintptr_t)ib_addr;
                        word_count = (size_t)ib_words;
                        i          = 0u;
                        cond_end   = 0u;
                        continue;
                    }
                    break;
                } else if (hop_depth < max_d) {
                    if (wk->ib_hops_done >= ib_cap ||
                        (wk->max_ib_hops > 0u && wk->words_walked >= word_cap)) {
                        if (wk->out) {
                            wk->out->truncated = 1u;
                        }
                    } else if (ib_words > 0u && ib_words <= OPTI_PROBE_MAX_IB_WORDS &&
                               opti_mem_is_plausible_addr(ib_addr) &&
                               !opti_probe_mark_seen(wk, ib_addr ^ UINT64_C(0x8000000000000000)) &&
                               opti_mem_is_readable(ib_addr, (size_t)ib_words * sizeof(uint32_t))) {
                        uint8_t prev_pcond = wk->parent_in_cond;
                        wk->ib_hops_done++;
                        if (call_depth == 0u) {
                            wk->cur_ib1_call_off = (uint32_t)i;
                            wk->cur_ib1_call_len = (uint32_t)size;
                        }
                        if (i < cond_end || chain_in_cond != 0u || (h & 1u)) {
                            wk->parent_in_cond = 1u;
                        }
                        opti_probe_walk_pm4(wk,
                                            (const uint32_t *)(uintptr_t)ib_addr,
                                            (size_t)ib_words,
                                            hop_depth + 1,
                                            call_depth + 1u);
                        wk->parent_in_cond = prev_pcond;
                        if (call_depth == 0u) {
                            wk->cur_ib2_va       = 0u;
                            wk->cur_ib2_wc       = 0u;
                            wk->cur_ib2_chain_n  = 0u;
                            wk->cur_ib2_overflow = 0u;
                        }
                        if (wk->early_stop) {
                            break;
                        }
                    }
                }
            }
        }

        i += size;
    }
}

static void opti_probe_sort_candidates(OptiProbeResult *res,
                                       uint16_t         cand_gx[OPTI_PROBE_MAX_CANDIDATES],
                                       uint16_t         cand_gy[OPTI_PROBE_MAX_CANDIDATES]) {
    uint32_t i, j;
    uint32_t n = res->candidate_count <= OPTI_PROBE_MAX_CANDIDATES
                     ? res->candidate_count
                     : OPTI_PROBE_MAX_CANDIDATES;
    for (i = 1u; i < n; ++i) {
        OptiProbeCandidate key = res->candidates[i];
        uint16_t           kgx = cand_gx ? cand_gx[i] : 0u;
        uint16_t           kgy = cand_gy ? cand_gy[i] : 0u;
        j                      = i;
        while (j > 0u &&
               (res->candidates[j - 1u].confidence < key.confidence ||
                (res->candidates[j - 1u].confidence == key.confidence &&
                 res->candidates[j - 1u].use_count < key.use_count))) {
            res->candidates[j] = res->candidates[j - 1u];
            if (cand_gx && cand_gy) {
                cand_gx[j] = cand_gx[j - 1u];
                cand_gy[j] = cand_gy[j - 1u];
            }
            --j;
        }
        res->candidates[j] = key;
        if (cand_gx && cand_gy) {
            cand_gx[j] = kgx;
            cand_gy[j] = kgy;
        }
    }
}

static int opti_probe_cand_better_for_role(const OptiProbeCandidate *c,
                                           const OptiProbeCandidate *best,
                                           uint8_t                   role) {
    if (!best) {
        return 1;
    }
    if (c->confidence != best->confidence) {
        return c->confidence > best->confidence;
    }
    if (role == (uint8_t)OPTI_ROLE_OUTPUT) {
        const int c_hdr = opti_fmt_is_true_hdr(c->data_format);
        const int b_hdr = opti_fmt_is_true_hdr(best->data_format);
        if (c_hdr != b_hdr) {
            return c_hdr > b_hdr;
        }
        if (c->width != best->width) {
            return c->width > best->width;
        }
    }
    return c->use_count > best->use_count;
}

static const OptiProbeCandidate *opti_probe_best_role(const OptiProbeResult *res, uint8_t role) {
    const OptiProbeCandidate *best = NULL;
    uint32_t                  i;
    uint32_t                  n;
    if (!res) {
        return NULL;
    }
    n = res->candidate_count <= OPTI_PROBE_MAX_CANDIDATES ? res->candidate_count : OPTI_PROBE_MAX_CANDIDATES;
    for (i = 0u; i < n; ++i) {
        const OptiProbeCandidate *c = &res->candidates[i];
        if (c->inferred_role == role) {
            if (opti_probe_cand_better_for_role(c, best, role)) {
                best = c;
            }
        }
    }
    return best;
}

static void opti_probe_infer_dimensions(OptiProbeResult *res) {
    const OptiProbeCandidate *c_col = opti_probe_best_role(res, (uint8_t)OPTI_ROLE_COLOR);
    const OptiProbeCandidate *c_dep = opti_probe_best_role(res, (uint8_t)OPTI_ROLE_DEPTH);
    const OptiProbeCandidate *c_mv  = opti_probe_best_role(res, (uint8_t)OPTI_ROLE_MV);
    const OptiProbeCandidate *c_out = opti_probe_best_role(res, (uint8_t)OPTI_ROLE_OUTPUT);
    const OptiProbeCandidate *c_ui  = opti_probe_best_role(res, (uint8_t)OPTI_ROLE_UI);

    if (res->detected_render_w == 0u || res->detected_render_h == 0u) {
        const OptiProbeCandidate *src = c_col ? c_col : (c_dep ? c_dep : c_mv);
        if (src) {
            res->detected_render_w = src->width;
            res->detected_render_h = src->height;
        }
    }
    if (res->detected_output_w == 0u || res->detected_output_h == 0u) {
        const OptiProbeCandidate *dst = c_out ? c_out : c_ui;
        if (dst) {
            res->detected_output_w = dst->width;
            res->detected_output_h = dst->height;
        }
    }
}

static OptiProbeWalker g_analyze_wk;

int opti_probe_analyze_pm4(const uint32_t  *words,
                           size_t           word_count,
                           uint32_t         display_w,
                           uint32_t         display_h,
                           OptiProbeResult *out_result) {
    if (!words || word_count == 0u || !out_result) {
        return -1;
    }
    memset(out_result, 0, sizeof(*out_result));
    memset(&g_analyze_wk, 0, sizeof(g_analyze_wk));
    g_analyze_wk.out       = out_result;
    g_analyze_wk.display_w = display_w ? display_w : 3840u;
    g_analyze_wk.display_h = display_h ? display_h : 2160u;
    g_analyze_wk.max_depth = OPTI_PROBE_MAX_DEPTH;

    out_result->status        = (uint32_t)OPTI_PROBE_CAPTURING;
    out_result->total_submits = 1u;

    opti_probe_walk_pm4(&g_analyze_wk, words, word_count, 0, 0u);
    opti_probe_sort_candidates(out_result, g_analyze_wk.cand_gx, g_analyze_wk.cand_gy);
    opti_probe_infer_dimensions(out_result);

    out_result->status = (uint32_t)OPTI_PROBE_DONE;
    opti_probe_copy_str(out_result->suggested_adapter, sizeof(out_result->suggested_adapter), "dcb_probe");
    opti_probe_copy_str(out_result->detected_engine, sizeof(out_result->detected_engine), "Auto");
    snprintf(out_result->summary, sizeof(out_result->summary),
             "Read-only PM4 probe complete: %u submit(s), %u dispatch(es), %u cluster(s), %u table(s), %u T# candidate(s) (%ux%u -> %ux%u).",
             (unsigned)out_result->total_submits,
             (unsigned)out_result->total_dispatches,
             (unsigned)g_analyze_wk.clusters_found,
             (unsigned)out_result->total_tables,
             (unsigned)out_result->candidate_count,
             (unsigned)out_result->detected_render_w,
             (unsigned)out_result->detected_render_h,
             (unsigned)out_result->detected_output_w,
             (unsigned)out_result->detected_output_h);
    return 0;
}

/* =========================================================================
 * Structured DCB Diagnostic Summary Builder (for OptiAutoDiag)
 * ========================================================================= */
typedef struct OptiProbeDiagData {
    uint64_t                 submits_seen;
    uint64_t                 dispatches_seen;
    uint32_t                 clusters_found;
    uint32_t                 best_score;
    uint32_t                 missing_cand_count;
    uint32_t                 _pad;
    OptiProbeClusterInfo     best_cluster;
    char                     matched_roles_summary[192];
    char                     missing_roles_summary[96];
    OptiMissingRoleCandidate top_missing_candidates[OPTI_AUTO_DIAG_MAX_MISSING_CAND];
} OptiProbeDiagData;

static void opti_probe_build_role_diag(const OptiProbeResult      *res,
                                       const OptiProbeClusterInfo *best_cl,
                                       const uint16_t              cand_gx[OPTI_PROBE_MAX_CANDIDATES],
                                       const uint16_t              cand_gy[OPTI_PROBE_MAX_CANDIDATES],
                                       uint16_t                    fallback_gx,
                                       uint16_t                    fallback_gy,
                                       OptiProbeDiagData          *out_diag,
                                       uint32_t                   *matched_count_out) {
    static const uint8_t     k_roles[4]      = {
        (uint8_t)OPTI_ROLE_COLOR,
        (uint8_t)OPTI_ROLE_DEPTH,
        (uint8_t)OPTI_ROLE_MV,
        (uint8_t)OPTI_ROLE_OUTPUT
    };
    static const char *const k_role_names[4] = {"color", "depth", "mv", "output"};

    int      matched_idx[4] = {-1, -1, -1, -1};
    uint32_t matched_cnt    = 0u;
    uint32_t cand_n;
    uint32_t r;

    if (!res || !out_diag) {
        return;
    }
    cand_n = res->candidate_count <= OPTI_PROBE_MAX_CANDIDATES
                 ? res->candidate_count
                 : OPTI_PROBE_MAX_CANDIDATES;

    out_diag->matched_roles_summary[0] = '\0';
    out_diag->missing_roles_summary[0] = '\0';
    out_diag->missing_cand_count       = 0u;
    memset(out_diag->top_missing_candidates, 0, sizeof(out_diag->top_missing_candidates));

    for (r = 0u; r < 4u; ++r) {
        uint32_t i;
        int      best_i = -1;
        if (best_cl != NULL && best_cl->valid && best_cl->hdr_col_out != 0u &&
            best_cl->role[r].desc.valid && best_cl->role[r].width > 0u && best_cl->role[r].height > 0u) {
            char tok[64];
            for (i = 0u; i < cand_n; ++i) {
                const OptiProbeCandidate *c = &res->candidates[i];
                if (opti_tsharp_base_addr(c->desc.words) == best_cl->role[r].base_va &&
                    c->width == best_cl->role[r].width &&
                    c->height == best_cl->role[r].height &&
                    c->data_format == best_cl->role[r].fmt) {
                    best_i = (int)i;
                    break;
                }
            }
            matched_idx[r] = (best_i >= 0) ? best_i : (int)OPTI_PROBE_MAX_CANDIDATES;
            matched_cnt++;
            snprintf(tok, sizeof(tok), "%s=%ux%u(0x%x)",
                     k_role_names[r],
                     (unsigned)best_cl->role[r].width,
                     (unsigned)best_cl->role[r].height,
                     (unsigned)best_cl->role[r].fmt);
            opti_probe_append_token(out_diag->matched_roles_summary,
                                    sizeof(out_diag->matched_roles_summary),
                                    " ", tok);
            continue;
        }
        for (i = 0u; i < cand_n; ++i) {
            const OptiProbeCandidate *c = &res->candidates[i];
            if (c->inferred_role == k_roles[r] && c->confidence >= 0.75f) {
                if (best_i < 0 || opti_probe_cand_better_for_role(c, &res->candidates[best_i], k_roles[r])) {
                    best_i = (int)i;
                }
            }
        }
        matched_idx[r] = best_i;
        if (best_i >= 0) {
            char tok[64];
            const OptiProbeCandidate *c = &res->candidates[best_i];
            matched_cnt++;
            snprintf(tok, sizeof(tok), "%s=%ux%u(0x%x)",
                     k_role_names[r],
                     (unsigned)c->width,
                     (unsigned)c->height,
                     (unsigned)c->data_format);
            opti_probe_append_token(out_diag->matched_roles_summary,
                                    sizeof(out_diag->matched_roles_summary),
                                    " ", tok);
        } else {
            opti_probe_append_token(out_diag->missing_roles_summary,
                                    sizeof(out_diag->missing_roles_summary),
                                    ",", k_role_names[r]);
        }
    }

    if (out_diag->matched_roles_summary[0] == '\0') {
        opti_probe_copy_str(out_diag->matched_roles_summary,
                            sizeof(out_diag->matched_roles_summary),
                            "none");
    }
    if (out_diag->missing_roles_summary[0] == '\0') {
        opti_probe_copy_str(out_diag->missing_roles_summary,
                            sizeof(out_diag->missing_roles_summary),
                            "none");
    }

    /* For every missing role, emit top 3 plausible T# candidates (up to 12 total) */
    for (r = 0u; r < 4u && out_diag->missing_cand_count < OPTI_AUTO_DIAG_MAX_MISSING_CAND; ++r) {
        uint32_t picked = 0u;
        uint8_t  used[OPTI_PROBE_MAX_CANDIDATES];
        int      pass;

        if (matched_idx[r] >= 0) {
            continue;
        }
        memset(used, 0, sizeof(used));

        for (pass = 0; pass < 3 && picked < 3u &&
                       out_diag->missing_cand_count < OPTI_AUTO_DIAG_MAX_MISSING_CAND; ++pass) {
            uint32_t i;
            for (i = 0u; i < cand_n && picked < 3u &&
                         out_diag->missing_cand_count < OPTI_AUTO_DIAG_MAX_MISSING_CAND; ++i) {
                const OptiProbeCandidate *c = &res->candidates[i];
                int                       skip = 0;
                uint32_t                  mr;

                if (used[i]) {
                    continue;
                }
                /* Never list a candidate already confirmed for a different matched role */
                for (mr = 0u; mr < 4u; ++mr) {
                    if (matched_idx[mr] == (int)i) {
                        skip = 1;
                        break;
                    }
                }
                if (skip) {
                    continue;
                }

                if (pass == 0) {
                    /* Pass 0: lower-confidence candidate of the exact target role */
                    if (c->inferred_role != k_roles[r]) {
                        continue;
                    }
                } else if (pass == 1) {
                    /* Pass 1: candidate matching expected render/output dims */
                    uint32_t tw = (r == 3u) ? res->detected_output_w : res->detected_render_w;
                    uint32_t th = (r == 3u) ? res->detected_output_h : res->detected_render_h;
                    if (tw == 0u || th == 0u || c->width != tw || c->height != th) {
                        continue;
                    }
                }
                /* Pass 2: any remaining plausible 2D candidate (e.g. unrecognized format code!) */

                used[i] = 1u;
                {
                    OptiMissingRoleCandidate *mc =
                        &out_diag->top_missing_candidates[out_diag->missing_cand_count++];
                    uint16_t gx = (cand_gx && cand_gx[i] != 0u) ? cand_gx[i] : fallback_gx;
                    uint16_t gy = (cand_gy && cand_gy[i] != 0u) ? cand_gy[i] : fallback_gy;
                    opti_probe_copy_str(mc->role, sizeof(mc->role), k_role_names[r]);
                    mc->width       = c->width;
                    mc->height      = c->height;
                    mc->format      = c->data_format;
                    mc->swizzle     = c->swizzle_mode;
                    mc->base_va     = opti_tsharp_base_addr(c->desc.words);
                    mc->uses        = c->use_count;
                    mc->dispatch_gx = gx;
                    mc->dispatch_gy = gy;
                    picked++;
                }
            }
        }
    }

    if (matched_count_out) {
        *matched_count_out = matched_cnt;
    }
}

/* =========================================================================
 * Lock-Free Live Frame & sceAgcDriverSubmitDcb Capture Snapshot
 * ========================================================================= */
typedef struct OptiProbeLiveSnapshot {
    uint64_t      frames_observed;
    uint32_t      render_w;
    uint32_t      render_h;
    uint32_t      output_w;
    uint32_t      output_h;
    uint8_t       adapter_kind;
    uint8_t       valid;
    uint8_t       _pad[2];
    OptiGfx10Desc color;
    OptiGfx10Desc depth;
    OptiGfx10Desc mv;
    OptiGfx10Desc output;
    OptiGfx10Desc reactive;
    OptiGfx10Desc exposure;
    uint32_t      pm4_word_count;
    uint32_t      pm4_words[OPTI_PROBE_LIVE_PM4_CAP];
} OptiProbeLiveSnapshot;

typedef struct OptiProbeLockSite {
    uint8_t  valid;
    uint8_t  inh_mask;
    uint8_t  is_strict_up;
    uint8_t  _pad_site;
    uint16_t gy;
    uint16_t _pad_site2;
    uint32_t gx;
    uint32_t ow;
    uint32_t oh;
    uint32_t streak;
    uint32_t miss_streak;
    uint32_t dep_src_gx;
    uint32_t mv_src_gx;
    uint16_t dep_src_gy;
    uint16_t mv_src_gy;
    uint64_t cs_pgm;
    uint64_t dep_src_pgm;
    uint64_t mv_src_pgm;
} OptiProbeLockSite;

typedef struct OptiProbeSpliceLock {
    uint32_t          streak;                /* Locked site's streak when armed */
    uint32_t          miss_streak;           /* Consecutive main-DCB submits missing armed site */
    uint8_t           armed_live;            /* 1 = locked & actively splicing matching DCB TSR dispatches */
    uint8_t           locked_inh_mask;       /* Inherited role bitmask of locked TSR site (bit0=dep, bit1=mv) */
    uint8_t           locked_strict_upscale; /* 1 = locked on strict upscale (rw < ow && rh < oh) */
    uint8_t           locked_cs_pgm_n;       /* Number of valid entries in locked_cs_pgms[0..3] */
    uint16_t          locked_gy;
    uint16_t          locked_dep_gy;
    uint32_t          locked_gx;             /* Widened to u32 for 1D tile-matched DCB TSR grids (<= 262144) */
    uint32_t          locked_dep_gx;         /* Same-DCB sticky depth producer grid (0 if direct) */
    uint32_t          locked_mv_gx;          /* Same-DCB sticky mv producer grid (0 if direct) */
    uint16_t          locked_mv_gy;
    uint16_t          _pad_lock1;
    uint32_t          locked_min_wc;         /* Sibling-DCB immunity floor = clamp(eff_wc/8, 256, 8192) */
    uint32_t          _pad_lock2;
    uint64_t          locked_cs_pgms[OPTI_PROBE_LOCK_PGM_SLOTS]; /* Pinned TSR shader permutation set */
    uint64_t          locked_dep_pgm;        /* Pinned sticky depth producer shader PC (DRS-proof) */
    uint64_t          locked_mv_pgm;         /* Pinned sticky mv producer shader PC (DRS-proof) */
    uint64_t          splice_frames;         /* Monotonic frame_index fed to ctx->on_frame_after() */
    uint32_t          last_rw;
    uint32_t          last_rh;
    uint32_t          last_ow;
    uint32_t          last_oh;
    uint8_t           active_view_logged;
    uint8_t           _pad_lock3[3];
    OptiProbeLockSite sites[OPTI_PROBE_LOCK_SITES]; /* Ping-pong-proof multi-site discovery table */
} OptiProbeSpliceLock;

enum {
    OPTI_LAY_NONE   = 0,
    OPTI_LAY_S16    = 1,
    OPTI_LAY_S_QDIR = 2,
    OPTI_LAY_S_DIR  = 3,
    OPTI_LAY_E_QPAR = 4,
    OPTI_LAY_D_PAR  = 5,
    OPTI_LAY_A      = 6,
    OPTI_LAY_B      = 7,
    OPTI_LAY_D_A0   = 8,
    OPTI_LAY_D_A1   = 9,
    OPTI_LAY_S_Q16  = 10
};

typedef struct OptiProbeLiveFeed {
    volatile uint32_t     seq;                 /* Even = readable, Odd = write in progress */
    volatile uint32_t     armed;               /* 1 = force immediate capture on next frame/submit */
    volatile uint32_t     oom_bypass;          /* 1 = skip WC probe walks when Vulkan/upscaler OOM-disabled */
    volatile uint32_t     split_faulted;       /* 1 = fail-closed disarm IB1 split after any driver submit error */
    volatile uint32_t     splice_armed;        /* Atomic mirror of splice_lock.armed_live */
    volatile uint32_t     splice_strict_armed; /* Atomic mirror of armed_live && locked_strict_upscale */
    volatile uint32_t     discovery_misses;    /* Consecutive sampled unlocked DCB misses (exponential backoff) */
    volatile uint32_t     splice_confirming;   /* 1 while confirming candidate TSR site (streak 1..2 -> 3) */
    volatile uint32_t     lay_cache[4];        /* Cached 6-arg ABI layout per (queue_kind, is_single) */
    volatile uint64_t     total_feeds;         /* Total adapter frames fed */
    volatile uint64_t     dcb_submits_seen;    /* Total SubmitDcb / decoded SubmitMultiDcbs seen */
    volatile uint64_t     multi_calls_seen;    /* Total sceAgcDriverSubmitMultiDcbs calls seen */
    volatile uint64_t     acb_submits_seen;    /* Total SubmitAcb / decoded SubmitMultiAcbs seen */
    volatile uint64_t     multi_acb_calls_seen;/* Total sceAgcDriverSubmitMultiAcbs calls seen */
    volatile uint64_t     large_dcb_submits;   /* Large DCB submits (wc >= 256) */
    volatile uint64_t     large_acb_submits;   /* Large ACB submits (wc >= 256) */
    volatile uint64_t     flip_probes_seen;    /* Total read-only AGC flip DCB fallback samples */
    volatile uint32_t     last_flip_dcb_words; /* Word count of most recent sampled flip DCB */
    volatile uint32_t     diag_dirty;          /* 1 = new DCB probe diagnostics ready to publish */
    volatile uint32_t     log_flags;           /* B0..B15 + B16..B19:gp + B22:qstats_gp + B23..B31:rej..split_err */
    volatile uint64_t     queue_dispatches[2]; /* Compute dispatches walked per queue: [0]=DCB, [1]=ACB */
    volatile uint32_t     queue_max_wc[2];     /* Max effective words walked per queue: [0]=DCB, [1]=ACB */
    uint32_t              queue_clusters[2];   /* Clusters seen per queue: [0]=DCB, [1]=ACB */
    uint64_t              qualified_samples;
    uint32_t              dcb_hdr_clusters;    /* True-HDR DCB clusters seen (gates hdr_disp safety net) */
    uint32_t              q_max_tables[2];     /* Peak unique descriptor tables scanned: [0]=DCB, [1]=ACB */
    uint8_t               q_any_truncated[2];  /* 1 if any walk hit table/IB/seen budget: [0]=DCB, [1]=ACB */
    uint8_t               gameplay_seen;       /* Latched 1 once eff_wc>=1024 or HDR>=960x540 or DRS sub-4K */
    uint8_t               _pad_hdr_cl;
    uint64_t              gp_submits_seen[2];  /* Sampled submits after gameplay_seen latched: [0]=DCB, [1]=ACB */
    uint64_t              gp_loc_sub4k_start;  /* First sample_seq >= 2200 seeing <disp true-HDR on DCB (menu reset) */
    OptiProbeTopDisp      top_disp[2];         /* Best dispatch snapshot per queue: [0]=DCB, [1]=ACB */
    OptiProbeTopDisp      hdr_disp[2];         /* Best DCB true-HDR snapshots: [0]=2-HDR/up, [1]=1-HDR 4K */
    OptiProbeTopDisp      gp_hdr_disp[2][2];   /* Clean gameplay true-HDR snapshots: [qidx][0..1] */
    OptiProbeCsDiag       dcb_cs_diag;         /* Accumulated DCB compute PM4/user-data diagnostics */
    OptiProbeCsDiag       gp_cs_diag[2];       /* Clean gameplay compute PM4/UD diagnostics: [0]=DCB, [1]=ACB */
    OptiProbeCensusHdr    census_hdr[4];       /* Late-gameplay (sub >= 2200) DCB >=2-HDR dispatch census */
    OptiProbeCensusCl     census_cl[2];        /* Late-gameplay (sub >= 2200) DCB cluster census */
    OptiProbeGpLocator    gp_loc;              /* Late-gameplay (B27) 3-way ACB/DCB/PS/2064 locator */
    OptiProbeSpliceLock   splice_lock;
    OptiProbeLiveSnapshot snap;
    OptiProbeDiagData     dcb_diag;
    OptiProbeResult       best_dcb_res;        /* Richest live DCB/ACB probe result (for /api/probe) */
    uint8_t               best_dcb_valid;
    uint8_t               _pad_feed[3];
} OptiProbeLiveFeed;

static OptiProbeLiveFeed g_probe_live;
/* Dedicated BSS workspaces (keeps render-thread & worker stack frames < 2 KiB!) */
static OptiProbeWalker       g_rt_walker;
static OptiProbeResult       g_rt_res;
static OptiProbeDiagData     g_rt_diag_tmp;
static OptiProbeResult       g_trig_res;
static OptiProbeWalker       g_trig_wk;
static OptiProbeLiveSnapshot g_trig_snap;
static OptiProbeDiagData     g_trig_diag;
static OptiProbeDiagData     g_poll_diag;

/* Dedicated BSS split-submission staging (keeps render-thread stack frames < 512 B
 * even with 512-hop UE5 IB1 chains!). Guarded by atomic g_split_stage_busy (fail-closed
 * passthrough on concurrent render-thread contention). */
typedef struct OptiProbeSplitStage {
    OptiProbeSubmitSplitCtx sctx;
    OptiProbeClusterInfo    splice_cl;
    OptiProbeIbSeg          segs[OPTI_PROBE_SPLIT_MAX_SEGS];
    uint64_t                out_ptrs[OPTI_PROBE_SPLIT_MAX_BATCH];
    uint32_t                out_sizes[OPTI_PROBE_SPLIT_MAX_BATCH];
    uint8_t                 out_buf[OPTI_PROBE_SPLIT_MAX_BATCH * 32u];
} OptiProbeSplitStage;

static OptiProbeSplitStage   g_split_stage;
static uint32_t              g_split_stage_busy = 0u;

/* =========================================================================
 * Non-Blocking / Worker-Safe In-Place OptiAutoDiag DCB Publisher
 * Mutates ONLY DCB probe fields inside shm->auto_diag under auto_diag_seq so
 * loader's identity/dynsec/PRX fields and module's DMEM fields are untouched!
 * ========================================================================= */
static int opti_probe_publish_dcb_to_shm(OptiSharedState         *shm,
                                         const OptiProbeDiagData *diag,
                                         int                      nonblocking) {
    uint32_t s;
    uint32_t cand_n;

    if (!shm || !diag || !opti_ipc_is_valid(shm)) {
        return 0;
    }

    if (nonblocking) {
        s = __atomic_load_n(&shm->auto_diag_seq, __ATOMIC_RELAXED);
        if ((s & 1u) != 0u) {
            return 0; /* Contended: defer to worker poll */
        }
        if (!__atomic_compare_exchange_n(&shm->auto_diag_seq,
                                         &s,
                                         s + 1u,
                                         0,
                                         __ATOMIC_ACQUIRE,
                                         __ATOMIC_RELAXED)) {
            return 0;
        }
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        s += 1u;
    } else {
        if (opti_seqlock_try_write_begin(&shm->auto_diag_seq, 256u, &s) != 0) return 0;
    }

    cand_n = diag->missing_cand_count;
    if (cand_n > OPTI_AUTO_DIAG_MAX_MISSING_CAND) {
        cand_n = OPTI_AUTO_DIAG_MAX_MISSING_CAND;
    }

    shm->auto_diag.dcb_submits_seen    = diag->submits_seen;
    shm->auto_diag.dcb_dispatches_seen = diag->dispatches_seen;
    shm->auto_diag.dcb_clusters_found  = diag->clusters_found;
    shm->auto_diag.missing_cand_count  = cand_n;
    memcpy(shm->auto_diag.matched_roles_summary,
           diag->matched_roles_summary,
           sizeof(shm->auto_diag.matched_roles_summary));
    memcpy(shm->auto_diag.missing_roles_summary,
           diag->missing_roles_summary,
           sizeof(shm->auto_diag.missing_roles_summary));
    memset(shm->auto_diag.top_missing_candidates,
           0,
           sizeof(shm->auto_diag.top_missing_candidates));
    if (cand_n > 0u) {
        memcpy(shm->auto_diag.top_missing_candidates,
               diag->top_missing_candidates,
               (size_t)cand_n * sizeof(OptiMissingRoleCandidate));
    }

    opti_seqlock_write_end(&shm->auto_diag_seq, s);
    return 1;
}

static void opti_probe_log_dcb_summary(OptiSharedState         *shm,
                                       const OptiProbeDiagData *diag,
                                       int                      is_flip_fallback,
                                       uint32_t                 last_words) {
    char        line[OPTI_LOG_LINE_LEN];
    const char *src = is_flip_fallback ? "flip_dcb" : "dcb";
    if (!shm || !diag || !opti_ipc_is_valid(shm)) {
        return;
    }
    snprintf(line, sizeof(line),
             "[autodetect] %.8s: sub=%llu disp=%llu cl=%u w=%u ok=[%.36s] miss=[%.18s] c=%u",
             src,
             (unsigned long long)diag->submits_seen,
             (unsigned long long)diag->dispatches_seen,
             (unsigned)diag->clusters_found,
             (unsigned)last_words,
             diag->matched_roles_summary[0] ? diag->matched_roles_summary : "none",
             diag->missing_roles_summary[0] ? diag->missing_roles_summary : "none",
             (unsigned)diag->missing_cand_count);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_cluster_win(OptiSharedState            *shm,
                                       const OptiProbeClusterInfo *cl) {
    char        line[OPTI_LOG_LINE_LEN];
    const char *qstr;
    if (!shm || !cl || !cl->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    qstr = (cl->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) ? "ACB" : "DCB";
    /* Worst-case: 39 + 4*(9+5+5+3+12) = 175 chars + NUL = 176 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] cluster %ux%u %.3s:%u c=%ux%u(0x%x)@%llx d=%ux%u(0x%x)@%llx m=%ux%u(0x%x)@%llx o=%ux%u(0x%x)@%llx",
             (unsigned)(cl->gx & 0x7FFFFu),
             (unsigned)(cl->gy & 0x3FFFu),
             qstr,
             (unsigned)(cl->call_depth & 7u),
             (unsigned)(cl->role[0].width & 0x3FFFu),
             (unsigned)(cl->role[0].height & 0x3FFFu),
             (unsigned)(cl->role[0].fmt & 0x1FFu),
             (unsigned long long)(cl->role[0].base_va & UINT64_C(0xFFFFFFFFFFFF)),
             (unsigned)(cl->role[1].width & 0x3FFFu),
             (unsigned)(cl->role[1].height & 0x3FFFu),
             (unsigned)(cl->role[1].fmt & 0x1FFu),
             (unsigned long long)(cl->role[1].base_va & UINT64_C(0xFFFFFFFFFFFF)),
             (unsigned)(cl->role[2].width & 0x3FFFu),
             (unsigned)(cl->role[2].height & 0x3FFFu),
             (unsigned)(cl->role[2].fmt & 0x1FFu),
             (unsigned long long)(cl->role[2].base_va & UINT64_C(0xFFFFFFFFFFFF)),
             (unsigned)(cl->role[3].width & 0x3FFFu),
             (unsigned)(cl->role[3].height & 0x3FFFu),
             (unsigned)(cl->role[3].fmt & 0x1FFu),
             (unsigned long long)(cl->role[3].base_va & UINT64_C(0xFFFFFFFFFFFF)));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_top_disp(OptiSharedState        *shm,
                                    const OptiProbeTopDisp *td) {
    char        line[OPTI_LOG_LINE_LEN];
    char        cands[116];
    const char *qstr;
    uint32_t    i;
    if (!shm || !td || !td->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    qstr     = (td->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) ? "ACB" : "DCB";
    cands[0] = '\0';
    for (i = 0u; i < td->cand_count && i < 6u; ++i) {
        char tok[32];
        snprintf(tok, sizeof(tok), "%ux%u(0x%x)",
                 (unsigned)(td->cands[i].width & 0x3FFFu),
                 (unsigned)(td->cands[i].height & 0x3FFFu),
                 (unsigned)(td->cands[i].fmt & 0x1FFu));
        opti_probe_append_token(cands, sizeof(cands), ",", tok);
    }
    /* Worst-case even with unmasked 32-bit %u: 36 + 3 + 30 + 115 = 184 chars + NUL = 185 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] top_disp q=%.3s %ux%u d=%u cands=%.115s",
             qstr,
             (unsigned)(td->gx & 0x7FFFFu),
             (unsigned)(td->gy & 0x3FFFu),
             (unsigned)(td->call_depth & 7u),
             cands[0] ? cands : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_qstats_ex(OptiSharedState *shm, const char *tag) {
    char     line[OPTI_LOG_LINE_LEN];
    uint64_t ds, dl, dd, as, al, ad;
    uint32_t dw, dc, aw, ac;
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if (!tag) {
        tag = "qstats";
    }
    ds = __atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_RELAXED);
    dl = __atomic_load_n(&g_probe_live.large_dcb_submits, __ATOMIC_RELAXED);
    dw = __atomic_load_n(&g_probe_live.queue_max_wc[0], __ATOMIC_RELAXED);
    dd = __atomic_load_n(&g_probe_live.queue_dispatches[0], __ATOMIC_RELAXED);
    dc = g_probe_live.queue_clusters[0];
    as = __atomic_load_n(&g_probe_live.acb_submits_seen, __ATOMIC_RELAXED);
    al = __atomic_load_n(&g_probe_live.large_acb_submits, __ATOMIC_RELAXED);
    aw = __atomic_load_n(&g_probe_live.queue_max_wc[1], __ATOMIC_RELAXED);
    ad = __atomic_load_n(&g_probe_live.queue_dispatches[1], __ATOMIC_RELAXED);
    ac = g_probe_live.queue_clusters[1];
    /* Worst-case unmasked: 42 literal + 9 (%.9s) + 10*10 (%u) = 151 chars + NUL = 152 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] %.9s: dcb=s%u/l%u/w%u/d%u/c%u acb=s%u/l%u/w%u/d%u/c%u",
             tag,
             (unsigned)(ds > 0xFFFFFFFFull ? 0xFFFFFFFFu : ds),
             (unsigned)(dl > 0xFFFFFFFFull ? 0xFFFFFFFFu : dl),
             (unsigned)dw,
             (unsigned)(dd > 0xFFFFFFFFull ? 0xFFFFFFFFu : dd),
             (unsigned)dc,
             (unsigned)(as > 0xFFFFFFFFull ? 0xFFFFFFFFu : as),
             (unsigned)(al > 0xFFFFFFFFull ? 0xFFFFFFFFu : al),
             (unsigned)aw,
             (unsigned)(ad > 0xFFFFFFFFull ? 0xFFFFFFFFu : ad),
             (unsigned)ac);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_qstats(OptiSharedState *shm) {
    opti_probe_log_qstats_ex(shm, "qstats");
}

static void opti_probe_log_hdr_disp(OptiSharedState        *shm,
                                    const OptiProbeTopDisp *td) {
    char     line[OPTI_LOG_LINE_LEN];
    char     cands[116];
    uint32_t i;
    if (!shm || !td || !td->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    cands[0] = '\0';
    for (i = 0u; i < td->cand_count && i < 6u; ++i) {
        char tok[32];
        snprintf(tok, sizeof(tok), "%ux%u(0x%x)",
                 (unsigned)(td->cands[i].width & 0x3FFFu),
                 (unsigned)(td->cands[i].height & 0x3FFFu),
                 (unsigned)(td->cands[i].fmt & 0x1FFu));
        opti_probe_append_token(cands, sizeof(cands), ",", tok);
    }
    /* Worst-case even with unmasked 32-bit %u: 37 + 30 + 115 = 182 chars + NUL = 183 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_disp DCB %ux%u d=%u cands=%.115s",
             (unsigned)(td->gx & 0x7FFFFu),
             (unsigned)(td->gy & 0x3FFFu),
             (unsigned)(td->call_depth & 7u),
             cands[0] ? cands : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_hdr_disp_none(OptiSharedState *shm,
                                         uint32_t         max_tables,
                                         uint32_t         truncated) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* Worst-case even unmasked: 38 + 2*10 = 58 chars + NUL = 59 B <= 80 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_disp DCB none (tbl=%u trunc=%u)",
             (unsigned)max_tables,
             (unsigned)(truncated ? 1u : 0u));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_cs_diag(OptiSharedState       *shm,
                                   const OptiProbeCsDiag *d) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !d || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* %hu guarantees <= 5 chars/counter even at -O0/-O1 without VRP: 64 + 10*5 + 8*8 + 1 = 179 <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] cs_diag: dir=%hu ind=%hu f=%hu d1=%hu sh=%hu/%hu/%hu/%hu cs=%hu ps=%hu ud=%x,%x,%x,%x,%x,%x,%x,%x",
             (unsigned short)((d->cnt_dir > 4095u ? 4095u : d->cnt_dir) & 0xFFFu),
             (unsigned short)((d->cnt_ind > 4095u ? 4095u : d->cnt_ind) & 0xFFFu),
             (unsigned short)((d->cnt_filt > 4095u ? 4095u : d->cnt_filt) & 0xFFFu),
             (unsigned short)((d->cnt_1d > 4095u ? 4095u : d->cnt_1d) & 0xFFFu),
             (unsigned short)((d->cnt_sh76 > 4095u ? 4095u : d->cnt_sh76) & 0xFFFu),
             (unsigned short)((d->cnt_sh9b > 4095u ? 4095u : d->cnt_sh9b) & 0xFFFu),
             (unsigned short)((d->cnt_sh77 > 4095u ? 4095u : d->cnt_sh77) & 0xFFFu),
             (unsigned short)((d->cnt_sh63_contig > 4095u ? 4095u : d->cnt_sh63_contig) & 0xFFFu),
             (unsigned short)((d->cnt_cs_writes > 4095u ? 4095u : d->cnt_cs_writes) & 0xFFFu),
             (unsigned short)((d->cnt_ps_hdr > 4095u ? 4095u : d->cnt_ps_hdr) & 0xFFFu),
             (unsigned)d->diag_ud[0],
             (unsigned)d->diag_ud[1],
             (unsigned)d->diag_ud[2],
             (unsigned)d->diag_ud[3],
             (unsigned)d->diag_ud[4],
             (unsigned)d->diag_ud[5],
             (unsigned)d->diag_ud[6],
             (unsigned)d->diag_ud[7]);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_hdr_gp(OptiSharedState        *shm,
                                  const char             *qstr,
                                  const OptiProbeTopDisp *td) {
    char     line[OPTI_LOG_LINE_LEN];
    char     cands[97];
    uint32_t i;
    if (!shm || !td || !td->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    if (!qstr) {
        qstr = (td->queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) ? "ACB" : "DCB";
    }
    cands[0] = '\0';
    for (i = 0u; i < td->cand_count && i < 8u; ++i) {
        char tok[32];
        snprintf(tok, sizeof(tok), "%hux%hu(0x%hx)",
                 (unsigned short)(td->cands[i].width & 0x3FFFu),
                 (unsigned short)(td->cands[i].height & 0x3FFFu),
                 (unsigned short)(td->cands[i].fmt & 0x1FFu));
        opti_probe_append_token(cands, sizeof(cands), ",", tok);
    }
    /* VRP-free worst-case at -O0/-O1 (even unmasked 32b %u): 36 + 3 + 10 + 4*5 + 96 + 1 = 166 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_gp %.3s %ux%hux%hu d=%hu n=%hu cands=%.96s",
             qstr,
             (unsigned)(td->gx & 0x7FFFFu),
             (unsigned short)td->gy,
             (unsigned short)td->gz,
             (unsigned short)(td->call_depth & 7u),
             (unsigned short)td->total_cands,
             cands[0] ? cands : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_hdr_ud(OptiSharedState        *shm,
                                  const char             *qstr,
                                  const OptiProbeTopDisp *td) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !td || !td->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1 (even unmasked %u): 33 + 3 + 10 + 5 + 64 + 1 = 116 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_ud %.3s %ux%hu u0=%x,%x,%x,%x,%x,%x,%x,%x",
             qstr ? qstr : "DCB",
             (unsigned)(td->gx & 0x7FFFFu),
             (unsigned short)td->gy,
             (unsigned)td->ud[0],
             (unsigned)td->ud[1],
             (unsigned)td->ud[2],
             (unsigned)td->ud[3],
             (unsigned)td->ud[4],
             (unsigned)td->ud[5],
             (unsigned)td->ud[6],
             (unsigned)td->ud[7]);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_hdr_u8(OptiSharedState        *shm,
                                  const char             *qstr,
                                  const OptiProbeTopDisp *td) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !td || !td->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1 (even unmasked %u): 33 + 3 + 10 + 5 + 64 + 1 = 116 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_u8 %.3s %ux%hu u8=%x,%x,%x,%x,%x,%x,%x,%x",
             qstr ? qstr : "DCB",
             (unsigned)(td->gx & 0x7FFFFu),
             (unsigned short)td->gy,
             (unsigned)td->ud[8],
             (unsigned)td->ud[9],
             (unsigned)td->ud[10],
             (unsigned)td->ud[11],
             (unsigned)td->ud[12],
             (unsigned)td->ud[13],
             (unsigned)td->ud[14],
             (unsigned)td->ud[15]);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_hdr_gp_none(OptiSharedState *shm,
                                       const char      *qstr,
                                       uint32_t         max_tables,
                                       uint32_t         truncated) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* Worst-case unmasked: 40 + 3 + 2*10 + 1 = 64 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] hdr_gp %.3s none (tbl=%u trunc=%u)",
             qstr ? qstr : "DCB",
             (unsigned)max_tables,
             (unsigned)(truncated ? 1u : 0u));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_cs_gp(OptiSharedState       *shm,
                                 const char            *qstr,
                                 const OptiProbeCsDiag *d) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !d || !opti_ipc_is_valid(shm)) {
        return;
    }
    /* %hu guarantees <= 5 chars at -O0/-O1: 63 + 3 + 50 + 64 + 1 = 181 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] cs_gp %.3s: dir=%hu ind=%hu f=%hu d1=%hu sh=%hu/%hu/%hu/%hu cs=%hu ps=%hu ud=%x,%x,%x,%x,%x,%x,%x,%x",
             qstr ? qstr : "DCB",
             (unsigned short)((d->cnt_dir > 4095u ? 4095u : d->cnt_dir) & 0xFFFu),
             (unsigned short)((d->cnt_ind > 4095u ? 4095u : d->cnt_ind) & 0xFFFu),
             (unsigned short)((d->cnt_filt > 4095u ? 4095u : d->cnt_filt) & 0xFFFu),
             (unsigned short)((d->cnt_1d > 4095u ? 4095u : d->cnt_1d) & 0xFFFu),
             (unsigned short)((d->cnt_sh76 > 4095u ? 4095u : d->cnt_sh76) & 0xFFFu),
             (unsigned short)((d->cnt_sh9b > 4095u ? 4095u : d->cnt_sh9b) & 0xFFFu),
             (unsigned short)((d->cnt_sh77 > 4095u ? 4095u : d->cnt_sh77) & 0xFFFu),
             (unsigned short)((d->cnt_sh63_contig > 4095u ? 4095u : d->cnt_sh63_contig) & 0xFFFu),
             (unsigned short)((d->cnt_cs_writes > 4095u ? 4095u : d->cnt_cs_writes) & 0xFFFu),
             (unsigned short)((d->cnt_ps_hdr > 4095u ? 4095u : d->cnt_ps_hdr) & 0xFFFu),
             (unsigned)d->diag_ud[0],
             (unsigned)d->diag_ud[1],
             (unsigned)d->diag_ud[2],
             (unsigned)d->diag_ud[3],
             (unsigned)d->diag_ud[4],
             (unsigned)d->diag_ud[5],
             (unsigned)d->diag_ud[6],
             (unsigned)d->diag_ud[7]);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_cs_hi(OptiSharedState       *shm,
                                 const char            *qstr,
                                 const OptiProbeCsDiag *d) {
    char     line[OPTI_LOG_LINE_LEN];
    char     fg[57];
    uint32_t i;
    if (!shm || !d || !opti_ipc_is_valid(shm)) {
        return;
    }
    fg[0] = '\0';
    for (i = 0u; i < 3u; ++i) {
        if (d->filt_top[i].total_tg > 0u) {
            char tok[24];
            snprintf(tok, sizeof(tok), "%hux%hux%hu",
                     (unsigned short)d->filt_top[i].gx,
                     (unsigned short)d->filt_top[i].gy,
                     (unsigned short)d->filt_top[i].gz);
            opti_probe_append_token(fg, sizeof(fg), ",", tok);
        }
    }
    /* Worst-case at -O0/-O1: 36 + 3 + 64 + 56 + 1 = 160 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] cs_hi %.3s: ud8=%x,%x,%x,%x,%x,%x,%x,%x fg=%.56s",
             qstr ? qstr : "DCB",
             (unsigned)d->diag_ud[8],
             (unsigned)d->diag_ud[9],
             (unsigned)d->diag_ud[10],
             (unsigned)d->diag_ud[11],
             (unsigned)d->diag_ud[12],
             (unsigned)d->diag_ud[13],
             (unsigned)d->diag_ud[14],
             (unsigned)d->diag_ud[15],
             fg[0] ? fg : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_ue5_splice_armed(OptiSharedState *shm,
                                            uint32_t         gx,
                                            uint32_t         gy,
                                            uint32_t         rw,
                                            uint32_t         rh,
                                            uint32_t         ow,
                                            uint32_t         oh,
                                            uint32_t         mv_fmt,
                                            uint32_t         call_depth,
                                            uint32_t         inherited_mask,
                                            uint32_t         flag_bit) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, flag_bit, __ATOMIC_ACQ_REL) & flag_bit) != 0u) {
        return;
    }
    /* Worst-case even with unmasked 32-bit %u/%x: 55 + 9*10 = 145 chars + NUL = 146 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] ue5_splice: armed DCB %ux%u %ux%u->%ux%u mv=0x%x d=%u inh=%u",
             (unsigned)(gx & 0x7FFFFu),
             (unsigned)(gy & 0x3FFFu),
             (unsigned)(rw & 0x3FFFu),
             (unsigned)(rh & 0x3FFFu),
             (unsigned)(ow & 0x3FFFu),
             (unsigned)(oh & 0x3FFFu),
             (unsigned)(mv_fmt & 0x1FFu),
             (unsigned)(call_depth & 7u),
             (unsigned)(inherited_mask & 3u));
    opti_ipc_log_push(shm, line);
}

/* Single-slice view blockers: extra slices, base layer, mip, DCC. */
static unsigned int opti_probe_array_flags(const uint32_t cw[8]) {
    return ((cw[4] & 0x1FFFu) ? 1u : 0u) | ((cw[4] & 0x1FFF0000u) ? 2u : 0u) |
           ((cw[3] & 0xFF000u) ? 4u : 0u) | (opti_tsharp_dcc_rank(cw) ? 8u : 0u);
}

static void opti_probe_log_splice_rej(OptiSharedState            *shm,
                                      const OptiProbeClusterInfo *cl,
                                      uint32_t                    est_segs,
                                      uint32_t                    max_segs) {
    char     line[OPTI_LOG_LINE_LEN];
    uint32_t hdr  = 0u;
    uint32_t wr   = 0u;
    uint32_t prot = 0u;
    uint32_t rw   = 0u;
    uint32_t rh   = 0u;
    uint32_t ow   = 0u;
    uint32_t oh   = 0u;
    if (!shm || !cl || !cl->valid || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 23), __ATOMIC_ACQ_REL) & (1u << 23)) != 0u) {
        return;
    }
    if (cl->pkt_va != 0u && (cl->pkt_va & 3u) == 0u) {
        if (opti_mem_is_readable(cl->pkt_va, sizeof(hdr))) {
            memcpy(&hdr, (const void *)(uintptr_t)cl->pkt_va, sizeof(hdr));
        }
        wr   = opti_mem_is_writable(cl->pkt_va, 5u * sizeof(uint32_t)) ? 1u : 0u;
        prot = opti_mem_query_prot(cl->pkt_va);
    }
    opti_probe_active_rect(cl->gx, cl->gy, cl->role[3].width, cl->role[3].height, &ow, &oh);
    if (cl->role[0].width == cl->role[3].width && cl->role[0].height == cl->role[3].height) {
        opti_probe_active_rect(cl->gx, cl->gy, cl->role[0].width, cl->role[0].height, &rw, &rh);
    } else {
        rw = cl->role[0].width;
        rh = cl->role[0].height;
    }
    /* Array flags add 4 bytes to the previous 183-byte worst case. */
    snprintf(line, sizeof(line),
             "[autodetect] splice_rej: %ux%hu d=%hhu hdr=0x%x wr=%hhu prot=0x%x %hux%hu->%hux%hu sp=%hhu dcc=%hhu t=%hhu/%hhu z=%hu/%hu sr=0x%hhx ch=%hu seg=%hu/%hu a=%hhx",
             (unsigned)(cl->gx & 0x7FFFFu),
             (unsigned short)cl->gy,
             (unsigned char)(cl->call_depth & 7u),
             (unsigned)hdr,
             (unsigned char)wr,
             (unsigned)prot,
             (unsigned short)(rw & 0x3FFFu),
             (unsigned short)(rh & 0x3FFFu),
             (unsigned short)(ow & 0x3FFFu),
             (unsigned short)(oh & 0x3FFFu),
             (unsigned char)(cl->split.valid ? 1u : 0u),
             (unsigned char)(opti_tsharp_dcc_rank(cl->role[3].desc.words) & 3),
             (unsigned char)(opti_tsharp_img_type(cl->role[0].desc.words) & 15u),
             (unsigned char)(opti_tsharp_img_type(cl->role[3].desc.words) & 15u),
             (unsigned short)((cl->role[0].desc.words[4] & 0x1FFFu) + 1u),
             (unsigned short)((cl->role[3].desc.words[4] & 0x1FFFu) + 1u),
             (unsigned char)cl->split_rej_mask,
             (unsigned short)cl->split_ib1_chains,
             (unsigned short)(est_segs > 65535u ? 65535u : est_segs),
             (unsigned short)(max_segs > 65535u ? 65535u : max_segs),
             (unsigned char)opti_probe_array_flags(cl->role[0].desc.words));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_split_fire(OptiSharedState *shm,
                                      uint8_t          lay,
                                      uint8_t          depth,
                                      uint32_t         n_segs,
                                      uint32_t         our_words,
                                      uint8_t          skip_orig,
                                      uint32_t         desc_flags) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 30), __ATOMIC_ACQ_REL) & (1u << 30)) != 0u) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1: 55 + 4*5 + 10 + 8 + 1 = 94 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] split_fire: lay=%hu d=%hu segs=%hu our=%u skip=%hu fl=0x%x",
             (unsigned short)lay,
             (unsigned short)(depth & 7u),
             (unsigned short)(n_segs & 0xFFFFu),
             (unsigned)(our_words & 0xFFFFFu),
             (unsigned short)(skip_orig ? 1u : 0u),
             (unsigned)desc_flags);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_split_err(OptiSharedState *shm,
                                     uint8_t          lay,
                                     uint32_t         si,
                                     uint32_t         n_segs,
                                     uint8_t          is_our,
                                     int64_t          rc) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 31), __ATOMIC_ACQ_REL) & (1u << 31)) != 0u) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1: 44 + 4*5 + 16 + 1 = 81 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] split_err: lay=%hu si=%hu/%hu our=%hu rc=0x%llx",
             (unsigned short)lay,
             (unsigned short)(si & 0xFFFFu),
             (unsigned short)(n_segs & 0xFFFFu),
             (unsigned short)(is_our ? 1u : 0u),
             (unsigned long long)(uint64_t)rc);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_splice_prog(OptiSharedState *shm,
                                       uint32_t         gx,
                                       uint32_t         gy,
                                       uint32_t         rw,
                                       uint32_t         rh,
                                       uint32_t         ow,
                                       uint32_t         oh,
                                       uint32_t         streak,
                                       uint32_t         inherited_mask) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 24), __ATOMIC_ACQ_REL) & (1u << 24)) != 0u) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1 (even unmasked %u): 41 + 10 + 8*5 + 1 = 92 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] splice_prog: %ux%hu %hux%hu->%hux%hu s=%hu/%hu inh=%hu",
             (unsigned)(gx & 0x7FFFFu),
             (unsigned short)(gy & 0x3FFFu),
             (unsigned short)(rw & 0x3FFFu),
             (unsigned short)(rh & 0x3FFFu),
             (unsigned short)(ow & 0x3FFFu),
             (unsigned short)(oh & 0x3FFFu),
             (unsigned short)(streak & 0xFFu),
             (unsigned short)OPTI_PROBE_LOCK_STREAK_REQ,
             (unsigned short)(inherited_mask & 3u));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_splice_heal(OptiSharedState           *shm,
                                       const OptiProbeSpliceLock *lk) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !lk || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 28), __ATOMIC_ACQ_REL) & (1u << 28)) != 0u) {
        return;
    }
    /* VRP-free worst-case at -O0/-O1 (even unmasked): 54 + 10 + 5 + 5 + 10 + 5 + 5 + 1 = 95 B <= 160 B */
    snprintf(line, sizeof(line),
             "[autodetect] ue5_splice: heal gx=%u gy=%hu inh=%hu dep=%ux%hu pgms=%hu",
             (unsigned)(lk->locked_gx & 0x7FFFFu),
             (unsigned short)(lk->locked_gy & 0x3FFFu),
             (unsigned short)(lk->locked_inh_mask & 3u),
             (unsigned)(lk->locked_dep_gx & 0x7FFFFu),
             (unsigned short)(lk->locked_dep_gy & 0x3FFFu),
             (unsigned short)(lk->locked_cs_pgm_n & 0xFu));
    opti_ipc_log_push(shm, line);
}

static void opti_probe_lock_reset_pgms(OptiProbeSpliceLock *lk, uint64_t pgm) {
    if (!lk) {
        return;
    }
    memset(lk->locked_cs_pgms, 0, sizeof(lk->locked_cs_pgms));
    lk->locked_cs_pgm_n = 0u;
    if (pgm != 0ull) {
        lk->locked_cs_pgms[0] = pgm;
        lk->locked_cs_pgm_n   = 1u;
    }
}

static void opti_probe_lock_add_pgm(OptiProbeSpliceLock *lk, uint64_t pgm) {
    uint8_t k;
    if (!lk || pgm == 0ull) {
        return;
    }
    for (k = 0u; k < lk->locked_cs_pgm_n && k < OPTI_PROBE_LOCK_PGM_SLOTS; ++k) {
        if (lk->locked_cs_pgms[k] == pgm) {
            return;
        }
    }
    if (lk->locked_cs_pgm_n < OPTI_PROBE_LOCK_PGM_SLOTS) {
        lk->locked_cs_pgms[lk->locked_cs_pgm_n++] = pgm;
    } else {
        /* All 4 slots full: FIFO-evict oldest slot so 5th+ permutation heals permanently */
        for (k = 1u; k < OPTI_PROBE_LOCK_PGM_SLOTS; ++k) {
            lk->locked_cs_pgms[k - 1u] = lk->locked_cs_pgms[k];
        }
        lk->locked_cs_pgms[OPTI_PROBE_LOCK_PGM_SLOTS - 1u] = pgm;
    }
}

static uint32_t opti_probe_clamp_min_wc(uint32_t eff_wc) {
    uint32_t thr = eff_wc >> 3;
    if (thr < OPTI_PROBE_LARGE_WC_MIN) {
        thr = OPTI_PROBE_LARGE_WC_MIN;
    }
    if (thr > 8192u) {
        thr = 8192u;
    }
    return thr;
}

static void opti_probe_unlock_splice_lock(OptiProbeSpliceLock *lk) {
    if (!lk) {
        return;
    }
    lk->armed_live            = 0u;
    lk->locked_strict_upscale = 0u;
    lk->locked_dep_pgm        = 0ull;
    lk->locked_mv_pgm         = 0ull;
    lk->locked_min_wc         = 0u;
    lk->streak                = 0u;
    lk->miss_streak           = 0u;
    opti_probe_lock_reset_pgms(lk, 0ull);
    memset(lk->sites, 0, sizeof(lk->sites));
    __atomic_store_n(&g_probe_live.splice_armed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.splice_strict_armed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.splice_confirming, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
}

static void opti_probe_log_census_h(OptiSharedState          *shm,
                                    const OptiProbeCensusHdr  arr[4]) {
    char     line[OPTI_LOG_LINE_LEN];
    char     body[166];
    uint8_t  used[4] = {0u, 0u, 0u, 0u};
    uint32_t k;

    if (!shm || !arr || !opti_ipc_is_valid(shm)) {
        return;
    }
    body[0] = '\0';
    for (k = 0u; k < 3u; ++k) {
        int      best = -1;
        uint32_t i;
        for (i = 0u; i < 4u; ++i) {
            if (!arr[i].valid || used[i]) {
                continue;
            }
            if (best < 0 || arr[i].hits > arr[best].hits ||
                (arr[i].hits == arr[best].hits && arr[i].max_w > arr[best].max_w)) {
                best = (int)i;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1u;
        {
            char tok[84];
            /* VRP-free worst-case: 16 + 10 + 10*5 + 1 = 77 B <= 84 B */
            snprintf(tok, sizeof(tok), "%ux%hux%hu(h%hu:%hux%hu->%hux%hu,d%hu,m%hu,n%hu)",
                     (unsigned)(arr[best].gx & 0x7FFFFu),
                     (unsigned short)arr[best].gy,
                     (unsigned short)arr[best].gz,
                     (unsigned short)arr[best].n_hdr,
                     (unsigned short)(arr[best].min_w & 0x3FFFu),
                     (unsigned short)(arr[best].min_h & 0x3FFFu),
                     (unsigned short)(arr[best].max_w & 0x3FFFu),
                     (unsigned short)(arr[best].max_h & 0x3FFFu),
                     (unsigned short)(arr[best].has_d ? 1u : 0u),
                     (unsigned short)(arr[best].has_m ? 1u : 0u),
                     (unsigned short)arr[best].hits);
            opti_probe_append_token(body, sizeof(body), " ", tok);
        }
    }
    /* VRP-free worst-case: 23 + 165 + 1 = 189 B <= 192 B */
    snprintf(line, sizeof(line), "[autodetect] census_h: %.165s", body[0] ? body : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_census_c(OptiSharedState         *shm,
                                    const OptiProbeCensusCl  arr[2]) {
    char     line[OPTI_LOG_LINE_LEN];
    char     body[166];
    uint8_t  used[2] = {0u, 0u};
    uint32_t k;

    if (!shm || !arr || !opti_ipc_is_valid(shm)) {
        return;
    }
    body[0] = '\0';
    for (k = 0u; k < 2u; ++k) {
        int      best = -1;
        uint32_t i;
        for (i = 0u; i < 2u; ++i) {
            if (!arr[i].valid || used[i]) {
                continue;
            }
            if (best < 0 || arr[i].hits > arr[best].hits ||
                (arr[i].hits == arr[best].hits && arr[i].out_w > arr[best].out_w)) {
                best = (int)i;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1u;
        {
            char tok[72];
            /* VRP-free worst-case: 13 + 10 + 6*5 + 2*4 + 1 = 62 B <= 72 B */
            snprintf(tok, sizeof(tok), "%ux%hu(%hux%hu[%hx]->%hux%hu[%hx],n%hu)",
                     (unsigned)(arr[best].gx & 0x7FFFFu),
                     (unsigned short)arr[best].gy,
                     (unsigned short)(arr[best].col_w & 0x3FFFu),
                     (unsigned short)(arr[best].col_h & 0x3FFFu),
                     (unsigned short)(arr[best].col_fmt & 0x1FFu),
                     (unsigned short)(arr[best].out_w & 0x3FFFu),
                     (unsigned short)(arr[best].out_h & 0x3FFFu),
                     (unsigned short)(arr[best].out_fmt & 0x1FFu),
                     (unsigned short)arr[best].hits);
            opti_probe_append_token(body, sizeof(body), " ", tok);
        }
    }
    /* VRP-free worst-case: 23 + 165 + 1 = 189 B <= 192 B */
    snprintf(line, sizeof(line), "[autodetect] census_c: %.165s", body[0] ? body : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_gp_acb_h(OptiSharedState          *shm,
                                    const OptiProbeGpLocator *loc) {
    char     line[OPTI_LOG_LINE_LEN];
    char     body[151];
    uint8_t  used[4] = {0u, 0u, 0u, 0u};
    uint32_t k;
    uint16_t w16;
    uint16_t d16;

    if (!shm || !loc || !opti_ipc_is_valid(shm)) {
        return;
    }
    body[0] = '\0';
    for (k = 0u; k < 4u; ++k) {
        int      best = -1;
        uint32_t i;
        for (i = 0u; i < 4u; ++i) {
            if (!loc->acb_h[i].valid || used[i]) {
                continue;
            }
            if (best < 0 || opti_probe_gp_acb_better(&loc->acb_h[i], &loc->acb_h[best])) {
                best = (int)i;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1u;
        {
            const OptiProbeGpLocAcb *e = &loc->acb_h[best];
            char                     tok[88];
            /* VRP-free worst-case: 18 + 10 + 10*5 + 4 + 1 = 83 B <= 88 B */
            snprintf(tok, sizeof(tok), "%ux%hux%hu(h%hu:%hux%hu->%hux%hu[%hx],d%hu,m%hu,n%hu)",
                     (unsigned)(e->gx & 0x7FFFFu),
                     (unsigned short)e->gy,
                     (unsigned short)e->gz,
                     (unsigned short)e->n_hdr,
                     (unsigned short)(e->min_w & 0x3FFFu),
                     (unsigned short)(e->min_h & 0x3FFFu),
                     (unsigned short)(e->max_w & 0x3FFFu),
                     (unsigned short)(e->max_h & 0x3FFFu),
                     (unsigned short)(e->max_fmt & 0x1FFu),
                     (unsigned short)(e->has_d ? 1u : 0u),
                     (unsigned short)(e->has_m ? 1u : 0u),
                     (unsigned short)e->hits);
            opti_probe_append_token(body, sizeof(body), " ", tok);
        }
    }
    w16 = (uint16_t)(loc->acb_walks > 65535u ? 65535u : loc->acb_walks);
    d16 = (uint16_t)(loc->acb_disps > 65535u ? 65535u : loc->acb_disps);
    /* VRP-free worst-case: 28 + 2*5 + 150 + 1 = 189 B <= 192 B */
    snprintf(line, sizeof(line), "[autodetect] gp_acb_h(w%hu,d%hu): %.150s",
             (unsigned short)w16,
             (unsigned short)d16,
             body[0] ? body : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_gp_dcb_4k(OptiSharedState          *shm,
                                     const OptiProbeGpLocator *loc) {
    char     line[OPTI_LOG_LINE_LEN];
    char     body[141];
    uint8_t  used[4] = {0u, 0u, 0u, 0u};
    uint32_t k;
    uint16_t w16;

    if (!shm || !loc || !opti_ipc_is_valid(shm)) {
        return;
    }
    body[0] = '\0';
    for (k = 0u; k < 4u; ++k) {
        int      best = -1;
        uint32_t i;
        for (i = 0u; i < 4u; ++i) {
            if (!loc->dcb_4k[i].valid || used[i]) {
                continue;
            }
            if (best < 0 || opti_probe_gp_dcb4k_better(&loc->dcb_4k[i], &loc->dcb_4k[best])) {
                best = (int)i;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1u;
        {
            const OptiProbeGpLocDcb4k *e = &loc->dcb_4k[best];
            char                       tok[88];
            /* VRP-free worst-case: 18 + 10 + 9*5 + 2*4 + 1 = 82 B <= 88 B */
            snprintf(tok, sizeof(tok), "%ux%hux%hu(%hux%hu[%hx]->%hux%hu[%hx],d%hu,m%hu,n%hu)",
                     (unsigned)(e->gx & 0x7FFFFu),
                     (unsigned short)e->gy,
                     (unsigned short)e->gz,
                     (unsigned short)(e->col_w & 0x3FFFu),
                     (unsigned short)(e->col_h & 0x3FFFu),
                     (unsigned short)(e->col_fmt & 0x1FFu),
                     (unsigned short)(e->out_w & 0x3FFFu),
                     (unsigned short)(e->out_h & 0x3FFFu),
                     (unsigned short)(e->out_fmt & 0x1FFu),
                     (unsigned short)(e->has_d ? 1u : 0u),
                     (unsigned short)(e->has_m ? 1u : 0u),
                     (unsigned short)e->hits);
            opti_probe_append_token(body, sizeof(body), " ", tok);
        }
    }
    w16 = (uint16_t)(loc->dcb_walks > 65535u ? 65535u : loc->dcb_walks);
    /* VRP-free worst-case: 33 + 3*5 + 140 + 1 = 189 B <= 192 B */
    snprintf(line, sizeof(line), "[autodetect] gp_dcb_4k(w%hu,ib%hu,tr%hu): %.140s",
             (unsigned short)w16,
             (unsigned short)loc->max_ib_hops,
             (unsigned short)(loc->any_trunc ? 1u : 0u),
             body[0] ? body : "none");
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_gp_ps(OptiSharedState          *shm,
                                 const OptiProbeGpLocator *loc) {
    char                    line[OPTI_LOG_LINE_LEN];
    const OptiProbeGpLocPs *ps;
    uint16_t                d16;
    uint16_t                d4k16;
    uint16_t                hdr16;
    const char             *otag;

    if (!shm || !loc || !opti_ipc_is_valid(shm)) {
        return;
    }
    ps    = &loc->ps;
    d16   = (uint16_t)(ps->draws > 65535u ? 65535u : ps->draws);
    d4k16 = (uint16_t)(ps->d4k > 65535u ? 65535u : ps->d4k);
    hdr16 = (uint16_t)(ps->hdr_draws > 65535u ? 65535u : ps->hdr_draws);
    otag  = ps->out_is_cb ? "cb" : "o";
    /* VRP-free worst-case: 49 + 9*5 + 2*4 + 2 + 1 = 105 B <= 192 B */
    snprintf(line, sizeof(line),
             "[autodetect] gp_ps: d=%hu d4k=%hu hdr=%hu c=%hux%hu[%hx] %.2s=%hux%hu[%hx] m=%hu n=%hu",
             (unsigned short)d16,
             (unsigned short)d4k16,
             (unsigned short)hdr16,
             (unsigned short)(ps->col_w & 0x3FFFu),
             (unsigned short)(ps->col_h & 0x3FFFu),
             (unsigned short)(ps->col_fmt & 0x1FFu),
             otag,
             (unsigned short)(ps->out_w & 0x3FFFu),
             (unsigned short)(ps->out_h & 0x3FFFu),
             (unsigned short)(ps->out_fmt & 0x1FFu),
             (unsigned short)ps->best_m,
             (unsigned short)ps->best_hits);
    opti_ipc_log_push(shm, line);
}

static void opti_probe_log_gp_2064(OptiSharedState          *shm,
                                   const OptiProbeGpLocator *loc) {
    char                      line[OPTI_LOG_LINE_LEN];
    const OptiProbeGpLoc2064 *d2;

    if (!shm || !loc || !opti_ipc_is_valid(shm)) {
        return;
    }
    d2 = &loc->d2064;
    if (!d2->valid || d2->n_hdr == 0u) {
        snprintf(line, sizeof(line), "[autodetect] gp_2064: none");
        opti_ipc_log_push(shm, line);
        return;
    }
    {
        char     hdrs[99];
        size_t   pos = 0u;
        uint32_t k;
        hdrs[0] = '\0';
        for (k = 0u; k < d2->n_hdr && k < 4u; ++k) {
            char   tok[32];
            size_t tlen;
            size_t sep = (pos > 0u) ? 1u : 0u;
            /* VRP-free worst-case: 4 + 2*5 + 4 + 8 + 1 = 27 B <= 32 B */
            snprintf(tok, sizeof(tok), "%hux%hu[%hx]@%x",
                     (unsigned short)(d2->hdr[k].w & 0x3FFFu),
                     (unsigned short)(d2->hdr[k].h & 0x3FFFu),
                     (unsigned short)(d2->hdr[k].fmt & 0x1FFu),
                     (unsigned)d2->hdr[k].base_hi);
            tlen = strlen(tok);
            if (pos + sep + tlen >= sizeof(hdrs)) {
                break;
            }
            if (sep > 0u) {
                hdrs[pos++] = ' ';
            }
            memcpy(hdrs + pos, tok, tlen);
            pos += tlen;
            hdrs[pos] = '\0';
        }
        /* VRP-free worst-case: 40 + 10 + 5*5 + 2*4 + 98 + 1 = 182 B <= 192 B */
        snprintf(line, sizeof(line),
                 "[autodetect] gp_2064(%ux1,n%hu): %.98s d=%hux%hu[%hx] m=%hux%hu[%hx]",
                 (unsigned)(d2->gx & 0x7FFFFu),
                 (unsigned short)d2->hits,
                 hdrs[0] ? hdrs : "none",
                 (unsigned short)(d2->dep_w & 0x3FFFu),
                 (unsigned short)(d2->dep_h & 0x3FFFu),
                 (unsigned short)(d2->dep_fmt & 0x1FFu),
                 (unsigned short)(d2->mv_w & 0x3FFFu),
                 (unsigned short)(d2->mv_h & 0x3FFFu),
                 (unsigned short)(d2->mv_fmt & 0x1FFu));
        opti_ipc_log_push(shm, line);
    }
}

/*
 * STRICT RENDER-THREAD CONTRACT: lock-free, zero-alloc, zero-syscall!
 * Captures the latest active-adapter T# descriptors and bounded PM4 DCB slice
 * on frame #1, when Probe is armed, or every 32nd frame (~ns steady-state cost).
 */
void opti_probe_feed_frame(const OptiFrameInputs *inputs) {
    uint64_t fc;
    uint32_t armed;
    uint32_t s;
    size_t   pm4_n = 0u;

    if (!inputs) {
        return;
    }
    fc    = __atomic_fetch_add(&g_probe_live.total_feeds, 1u, __ATOMIC_RELAXED) + 1u;
    armed = __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE);

    /* Fast path: skip copy when already populated and not armed (refresh every 32nd frame) */
    if (!armed && fc > 1u && (fc & 31u) != 0u) {
        return;
    }

    /* Non-blocking try-acquire on seqlock (never spin on render thread) */
    s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
    if ((s & 1u) != 0u) {
        return;
    }
    if (!__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    g_probe_live.snap.frames_observed = fc;
    g_probe_live.snap.render_w        = inputs->render_width;
    g_probe_live.snap.render_h        = inputs->render_height;
    g_probe_live.snap.output_w        = inputs->output_width;
    g_probe_live.snap.output_h        = inputs->output_height;
    g_probe_live.snap.adapter_kind    = inputs->adapter_kind;
    g_probe_live.snap.color           = inputs->color;
    g_probe_live.snap.depth           = inputs->depth;
    g_probe_live.snap.mv              = inputs->motion_vectors;
    g_probe_live.snap.output          = inputs->output;
    g_probe_live.snap.reactive        = inputs->reactive_mask;
    g_probe_live.snap.exposure        = inputs->exposure;

    if (inputs->dcb_ptr_before && inputs->dcb_ptr_after &&
        inputs->dcb_ptr_after > inputs->dcb_ptr_before &&
        (((uintptr_t)inputs->dcb_ptr_before & 3u) == 0u) &&
        (((uintptr_t)inputs->dcb_ptr_after & 3u) == 0u)) {
        size_t span = (size_t)(inputs->dcb_ptr_after - inputs->dcb_ptr_before);
        if (span <= (1u << 20)) {
            pm4_n = span > OPTI_PROBE_LIVE_PM4_CAP ? OPTI_PROBE_LIVE_PM4_CAP : span;
            memcpy(g_probe_live.snap.pm4_words, inputs->dcb_ptr_before, pm4_n * sizeof(uint32_t));
        }
    }
    g_probe_live.snap.pm4_word_count = (uint32_t)pm4_n;
    g_probe_live.snap.valid          = 1u;

    if (inputs->adapter_kind != OPTI_ADAPTER_PSSR)
        __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);
}

static int opti_probe_read_live_snapshot(OptiProbeLiveSnapshot *out) {
    uint32_t tries;
    if (!out) {
        return 0;
    }
    for (tries = 0u; tries < 8u; ++tries) {
        uint32_t s1 = __atomic_load_n(&g_probe_live.seq, __ATOMIC_ACQUIRE);
        uint32_t s2;
        if ((s1 & 1u) != 0u) {
            continue;
        }
        *out = g_probe_live.snap;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2   = __atomic_load_n(&g_probe_live.seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            return out->valid ? 1 : 0;
        }
    }
    return 0;
}

static int opti_probe_read_dcb_diag(OptiProbeDiagData *out, OptiProbeResult *best_res_out) {
    uint32_t tries;
    if (!out) {
        return 0;
    }
    for (tries = 0u; tries < 8u; ++tries) {
        uint32_t s1 = __atomic_load_n(&g_probe_live.seq, __ATOMIC_ACQUIRE);
        uint32_t s2;
        uint8_t  has_res;
        if ((s1 & 1u) != 0u) {
            continue;
        }
        *out    = g_probe_live.dcb_diag;
        has_res = g_probe_live.best_dcb_valid;
        if (best_res_out && has_res) {
            *best_res_out = g_probe_live.best_dcb_res;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2 = __atomic_load_n(&g_probe_live.seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            return (out->submits_seen > 0u) ? (has_res ? 2 : 1) : 0;
        }
    }
    return 0;
}

/* =========================================================================
 * XOM-Safe Automatic Engine & Native Upscaler Fingerprinter
 * ========================================================================= */
typedef struct OptiEngineSig {
    const char *engine;
    const char *anchor;
} OptiEngineSig;

static const OptiEngineSig k_opti_engine_sigs[] = {
    { "RAGE9",        "rage::grc"    },
    { "RAGE9",        "rage::fw"     },
    { "RAGE9",        "RAGE9"        },
    { "REEngine",     "via::render"  },
    { "REEngine",     "REEngine"     },
    { "REEngine",     "RE ENGINE"    },
    { "REDengine4",   "REDengine"    },
    { "REDengine4",   "CRenderFrame" },
    { "Decima",       "DecimaEngine"        },
    { "Decima",       "Guerrilla"           },
    { "Snowdrop",     "Snowdrop"            },
    { "Northlight",   "Northlight"          },
    { "Northlight",   "RemedyEntertainment" },
    { "Northlight",   "r::Renderer"         },
    { "CryEngine",    "CryEngine"    },
    { "FromSoftware", "FD4::"        },
    { "FromSoftware", "DLKR::"       },
    { "FromSoftware", "FromSoftware" },
    { "Unity",        "UnityEngine"  },
    { "Unity",        "il2cpp_init"  },
    { "Zouna",        "Zouna"        },
    { "Zouna",        "AsoboEngine"  }
};

typedef struct OptiFpVmaState {
    OptiEngineFingerprint *fp;
    char                   other_engine[32];
    uint8_t                is_base_ps5;
    uint8_t                saw_pssr_str;
    uint8_t                _pad[6];
} OptiFpVmaState;

static void opti_fp_parse_ue_release(const uint8_t         *buf,
                                     size_t                 len,
                                     const char            *tag,
                                     int                    expected_major,
                                     OptiEngineFingerprint *fp) {
    int            is_utf16 = 0;
    const uint8_t *hit      = opti_mem_find_ascii_or_utf16le(buf, len, tag, &is_utf16);
    size_t         stride;
    size_t         tlen;
    size_t         pos;

    if (!hit) {
        return;
    }
    if (fp->ue_major < expected_major) {
        fp->ue_major = expected_major;
    }
    tlen   = strlen(tag);
    stride = is_utf16 ? 2u : 1u;
    pos    = (size_t)(hit - buf) + tlen * stride;
    if (pos + 3u * stride <= len) {
        uint8_t c0 = buf[pos];
        uint8_t c1 = buf[pos + stride];
        uint8_t c2 = buf[pos + 2u * stride];
        int     z0 = !is_utf16 || (buf[pos + 1u] == 0u && buf[pos + stride + 1u] == 0u &&
                                   buf[pos + 2u * stride + 1u] == 0u);
        if (z0 && c0 >= '0' && c0 <= '9' && c1 == '.' && c2 >= '0' && c2 <= '9') {
            int maj = (int)(c0 - '0');
            int min = (int)(c2 - '0');
            if (pos + 4u * stride <= len) {
                uint8_t c3 = buf[pos + 3u * stride];
                int     z3 = !is_utf16 || (buf[pos + 3u * stride + 1u] == 0u);
                if (z3 && c3 >= '0' && c3 <= '9') {
                    min = min * 10 + (int)(c3 - '0');
                }
            }
            if (maj == expected_major) {
                char sig_tok[48];
                fp->ue_major = maj;
                fp->ue_minor = min;
                snprintf(sig_tok, sizeof(sig_tok), "%.20s%u.%u",
                         tag, (unsigned)maj, (unsigned)min);
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", sig_tok);
                return;
            }
        }
    }
    opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", tag);
}

static int opti_fp_vma_cb(const uint8_t *data,
                          size_t         len,
                          uint64_t       offset_from_base,
                          void          *user) {
    OptiFpVmaState        *st = (OptiFpVmaState *)user;
    OptiEngineFingerprint *fp;
    size_t                 i;

    (void)offset_from_base;
    if (!st || !st->fp || !data || len < 8u) {
        return 0;
    }
    fp = st->fp;

    /* 1. Unreal Engine 5 / 4 signals (ASCII + UTF-16LE!) */
    if (fp->ue_minor < 0) {
        opti_fp_parse_ue_release(data, len, "++UE5+Release-", 5, fp);
        if (fp->ue_major < 5 && fp->ue_minor < 0) {
            opti_fp_parse_ue_release(data, len, "++UE4+Release-", 4, fp);
        }
    }
    if (!fp->has_ue_tsr) {
        if (opti_mem_find_ascii_or_utf16le(data, len, "r.TSR.History.ScreenPercentage", NULL) != NULL) {
            fp->has_ue_tsr = 1u;
            fp->ue_major   = 5;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.TSR.History.ScreenPercentage");
        } else if (opti_mem_find_ascii_or_utf16le(data, len, "r.TSR.", NULL) != NULL) {
            fp->has_ue_tsr = 1u;
            fp->ue_major   = 5;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.TSR.");
        }
    }
    if (!fp->has_ue_nanite && opti_mem_find_ascii_or_utf16le(data, len, "r.Nanite.", NULL) != NULL) {
        fp->has_ue_nanite = 1u;
        fp->ue_major      = 5;
        opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.Nanite.");
    }
    if (!fp->has_ue_lumen && opti_mem_find_ascii_or_utf16le(data, len, "r.Lumen.", NULL) != NULL) {
        fp->has_ue_lumen = 1u;
        fp->ue_major     = 5;
        opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.Lumen.");
    }
    if (!fp->has_ue_drs) {
        if (opti_mem_find_ascii_or_utf16le(data, len, "r.ScreenPercentage", NULL) != NULL) {
            fp->has_ue_drs = 1u;
            if (fp->ue_major < 4) {
                fp->ue_major = 4;
            }
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.ScreenPercentage");
        }
        if (opti_mem_find_ascii_or_utf16le(data, len, "r.DynamicRes.", NULL) != NULL) {
            fp->has_ue_drs = 1u;
            if (fp->ue_major < 4) {
                fp->ue_major = 4;
            }
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.DynamicRes.");
        }
    }
    if (!fp->has_ue_taau &&
        opti_mem_find_ascii_or_utf16le(data, len, "r.TemporalAA.Upscaler", NULL) != NULL) {
        fp->has_ue_taau = 1u;
        if (fp->ue_major < 4) {
            fp->ue_major = 4;
        }
        opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.TemporalAA.Upscaler");
    }

    /* 2. Native upscaler anchors (PSSR / FSR3 / FSR2) */
    if (!fp->has_pssr && !st->saw_pssr_str) {
        if (opti_mem_find_bytes(data, len, (const uint8_t *)"libScePssr", 10u) != NULL) {
            st->saw_pssr_str = 1u;
            if (st->is_base_ps5) {
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "libScePssr(pro_only)");
            } else {
                fp->has_pssr = 1u;
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "libScePssr");
            }
        } else if (opti_mem_find_bytes(data, len, (const uint8_t *)"libScePsml_mfsr", 15u) != NULL) {
            st->saw_pssr_str = 1u;
            if (st->is_base_ps5) {
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "libScePsml_mfsr2(pro_only)");
            } else {
                fp->has_pssr = 1u;
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "libScePsml_mfsr2");
            }
        }
    }
    if (!fp->has_fsr3) {
        if (opti_mem_find_ascii_or_utf16le(data, len, "ffxFsr3Upscaler", NULL) != NULL) {
            fp->has_fsr3 = 1u;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "ffxFsr3Upscaler");
        } else if (opti_mem_find_ascii_or_utf16le(data, len, "r.FidelityFX.FSR3", NULL) != NULL) {
            fp->has_fsr3 = 1u;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.FidelityFX.FSR3");
        }
    }
    if (!fp->has_fsr2) {
        if (opti_mem_find_ascii_or_utf16le(data, len, "ffxFsr2ContextDispatch", NULL) != NULL) {
            fp->has_fsr2 = 1u;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "ffxFsr2ContextDispatch");
        } else if (opti_mem_find_ascii_or_utf16le(data, len, "r.FidelityFX.FSR2", NULL) != NULL) {
            fp->has_fsr2 = 1u;
            opti_probe_append_token(fp->signals, sizeof(fp->signals), ",", "r.FidelityFX.FSR2");
        }
    }

    /* 3. Other PS5 engines (only until one matches) */
    if (st->other_engine[0] == '\0' && fp->ue_major == 0) {
        for (i = 0u; i < sizeof(k_opti_engine_sigs) / sizeof(k_opti_engine_sigs[0]); ++i) {
            size_t alen = strlen(k_opti_engine_sigs[i].anchor);
            if (opti_mem_find_bytes(data, len,
                                    (const uint8_t *)k_opti_engine_sigs[i].anchor, alen) != NULL) {
                opti_probe_copy_str(st->other_engine, sizeof(st->other_engine),
                                    k_opti_engine_sigs[i].engine);
                opti_probe_append_token(fp->signals, sizeof(fp->signals), ",",
                                        k_opti_engine_sigs[i].anchor);
                break;
            }
        }
    }
    return 0;
}

static void opti_probe_read_loaded_prxs(const OptiSharedState *shm, char out[256]) {
    uint32_t tries;
    out[0] = '\0';
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    for (tries = 0u; tries < 16u; ++tries) {
        uint32_t s0 = __atomic_load_n(&shm->auto_diag_seq, __ATOMIC_ACQUIRE);
        if ((s0 & 1u) != 0u) {
            continue;
        }
        memcpy(out, shm->auto_diag.loaded_gfx_prxs, 256u);
        out[255] = '\0';
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&shm->auto_diag_seq, __ATOMIC_ACQUIRE) == s0) {
            return;
        }
    }
    out[0] = '\0';
}

typedef struct OptiFpCache {
    uint64_t              eboot_base;
    uint64_t              eboot_size;
    uint64_t              pssr_size_got;
    uint64_t              pssr_write_got;
    uint32_t              console_model;
    uint8_t               valid;
    uint8_t               _pad[3];
    char                  prxs_copy[256];
    OptiEngineFingerprint fp;
} OptiFpCache;

static OptiFpCache g_fp_cache;

void opti_probe_reset_caches(void) {
    memset(&g_fp_cache, 0, sizeof(g_fp_cache));
}

void opti_probe_fingerprint_ctx(const OptiAdapterContext *ctx,
                                OptiEngineFingerprint    *out_fp) {
    OptiFpVmaState st;
    char           prxs[256];
    int            is_base_ps5;

    if (!out_fp) {
        return;
    }
    memset(out_fp, 0, sizeof(*out_fp));
    out_fp->ue_minor = -1;
    opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), "Unknown");
    opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "Unknown");
    if (!ctx) {
        return;
    }

    is_base_ps5 = (ctx->console_model == (uint32_t)OPTI_CONSOLE_BASE);
    opti_probe_read_loaded_prxs((const OptiSharedState *)ctx->shared_state, prxs);

    /*
     * Cache large PS5 eboot scans (>= 64 KiB) across 500 ms upgrade retries so
     * we never re-scan 64 MiB of .rodata twice per second. Small host test
     * buffers (< 64 KiB) always scan freshly so stack-reused buffers stay exact.
     */
    if (ctx->eboot_size >= 65536u &&
        g_fp_cache.valid &&
        g_fp_cache.eboot_base == ctx->eboot_base &&
        g_fp_cache.eboot_size == ctx->eboot_size &&
        g_fp_cache.pssr_size_got == ctx->pssr_size_got_va &&
        g_fp_cache.pssr_write_got == ctx->pssr_write_got_va &&
        g_fp_cache.console_model == ctx->console_model &&
        strcmp(g_fp_cache.prxs_copy, prxs) == 0) {
        *out_fp = g_fp_cache.fp;
        return;
    }

    /* 1. Direct dynsec GOT + loaded graphics PRX signals (zero XOM reads!) */
    if (ctx->pssr_size_got_va != 0u || ctx->pssr_write_got_va != 0u) {
        if (is_base_ps5) {
            opti_probe_append_token(out_fp->signals, sizeof(out_fp->signals), ",", "pssr_got(pro_only)");
        } else {
            out_fp->has_pssr = 1u;
            opti_probe_append_token(out_fp->signals, sizeof(out_fp->signals), ",", "pssr_got");
        }
    }
    if (prxs[0] != '\0' &&
        (strstr(prxs, "libScePssr") != NULL || strstr(prxs, "libScePsml_mfsr") != NULL)) {
        if (is_base_ps5) {
            opti_probe_append_token(out_fp->signals, sizeof(out_fp->signals), ",", "libScePssr(pro_only)");
        } else {
            out_fp->has_pssr = 1u;
            opti_probe_append_token(out_fp->signals, sizeof(out_fp->signals), ",", "libScePssr");
        }
    }

    /* 2. XOM-safe VMA hop scan over readable .rodata / .data segments */
    memset(&st, 0, sizeof(st));
    st.fp          = out_fp;
    st.is_base_ps5 = (uint8_t)is_base_ps5;
    if (ctx->eboot_base != 0u && ctx->eboot_size >= 16u) {
        (void)opti_mem_for_each_readable_vma((uintptr_t)ctx->eboot_base,
                                             (size_t)ctx->eboot_size,
                                             OPTI_VMA_SCAN_DEFAULT_CAP,
                                             opti_fp_vma_cb,
                                             &st);
    }

    /* Base PS5 lacks Pro PSSR silicon; universal PSSR GOTs/strings are Pro-only */
    if (is_base_ps5) {
        out_fp->has_pssr = 0u;
    }

    /* 3. Finalize engine string */
    if (out_fp->ue_major == 5) {
        if (out_fp->ue_minor >= 0) {
            snprintf(out_fp->engine, sizeof(out_fp->engine), "UE5.%d", out_fp->ue_minor);
        } else {
            opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), "UE5");
        }
    } else if (out_fp->ue_major == 4) {
        if (out_fp->ue_minor >= 0) {
            snprintf(out_fp->engine, sizeof(out_fp->engine), "UE4.%d", out_fp->ue_minor);
        } else {
            opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), "UE4");
        }
    } else if (st.other_engine[0] != '\0') {
        opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), st.other_engine);
    } else if (ctx->active_profile &&
               ctx->active_profile->engine[0] != '\0' &&
               strcmp(ctx->active_profile->engine, "Auto") != 0) {
        opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), ctx->active_profile->engine);
    } else {
        opti_probe_copy_str(out_fp->engine, sizeof(out_fp->engine), "Unknown");
    }

    /* 4. Finalize native upscaler string */
    if (out_fp->has_pssr) {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "PSSR");
    } else if (out_fp->has_fsr3) {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "FSR3");
    } else if (out_fp->has_fsr2) {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "FSR2");
    } else if (out_fp->has_ue_tsr) {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "UE5 TSR");
    } else if (out_fp->has_ue_taau) {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "UE4 TAAU");
    } else {
        opti_probe_copy_str(out_fp->upscaler, sizeof(out_fp->upscaler), "Unknown");
    }

    if (ctx->eboot_size >= 65536u) {
        g_fp_cache.eboot_base     = ctx->eboot_base;
        g_fp_cache.eboot_size     = ctx->eboot_size;
        g_fp_cache.pssr_size_got  = ctx->pssr_size_got_va;
        g_fp_cache.pssr_write_got = ctx->pssr_write_got_va;
        g_fp_cache.console_model  = ctx->console_model;
        opti_probe_copy_str(g_fp_cache.prxs_copy, sizeof(g_fp_cache.prxs_copy), prxs);
        g_fp_cache.fp    = *out_fp;
        g_fp_cache.valid = 1u;
    }
}

/* =========================================================================
 * Ready-to-Save .ini Profile Generator (Round-Trip Parseable!)
 * ========================================================================= */
static void opti_probe_sanitize_line_val(char *dst, size_t cap, const char *src, const char *fallback) {
    size_t i = 0u;
    size_t o = 0u;
    if (!dst || cap == 0u) {
        return;
    }
    if (!src || src[0] == '\0') {
        opti_probe_copy_str(dst, cap, fallback ? fallback : "");
        return;
    }
    while (src[i] != '\0' && o + 1u < cap) {
        unsigned char c = (unsigned char)src[i++];
        if (c == '\r' || c == '\n' || c < 0x20u || c == 0x7Fu) {
            continue;
        }
        dst[o++] = (char)c;
    }
    dst[o] = '\0';
    if (o == 0u && fallback) {
        opti_probe_copy_str(dst, cap, fallback);
    }
}

static int opti_probe_append(char *buf, size_t cap, size_t *pos, const char *s) {
    size_t n;
    if (!buf || !pos || !s) {
        return -1;
    }
    n = strlen(s);
    if (*pos + n >= cap) {
        return -1;
    }
    memcpy(buf + *pos, s, n);
    *pos += n;
    buf[*pos] = '\0';
    return 0;
}

static int opti_probe_append_slot(char                     *buf,
                                  size_t                    cap,
                                  size_t                   *pos,
                                  const char               *slot_key,
                                  const OptiProbeCandidate *c) {
    char     line[512];
    uint64_t base;
    float    conf;
    if (!c) {
        return 0;
    }
    base = opti_tsharp_base_addr(c->desc.words);
    conf = (opti_probe_f32_finite(c->confidence) && c->confidence >= 0.0f) ? c->confidence : 0.0f;
    if (conf > 1.0f) {
        conf = 1.0f;
    }
    snprintf(line, sizeof(line),
             "%.16s_dims = %ux%u\n"
             "%.16s_format = 0x%03x\n"
             "%.16s_swizzle = %u\n"
             "%.16s_base = 0x%016llx\n"
             "%.16s_desc = 0x%016llx\n"
             "%.16s_conf = %.2f\n",
             slot_key, (unsigned)c->width, (unsigned)c->height,
             slot_key, (unsigned)c->data_format,
             slot_key, (unsigned)c->swizzle_mode,
             slot_key, (unsigned long long)base,
             slot_key, (unsigned long long)c->desc.desc_addr,
             slot_key, (double)conf);
    return opti_probe_append(buf, cap, pos, line);
}

int opti_probe_generate_ini(const OptiProbeResult *probe,
                            const char            *title_id,
                            const char            *game_name,
                            char                  *out_buf,
                            size_t                 out_cap) {
    char                      safe_tid[32];
    char                      safe_id[32];
    char                      safe_name[96];
    char                      safe_eng[32];
    char                      safe_ad[32];
    char                      line[1024];
    const char               *fallback_ad;
    const OptiProbeCandidate *c_col;
    const OptiProbeCandidate *c_dep;
    const OptiProbeCandidate *c_mv;
    const OptiProbeCandidate *c_out;
    const OptiProbeCandidate *c_rea;
    uint32_t                  count;
    uint32_t                  i;
    size_t                    pos = 0u;
    size_t                    k;

    if (!probe || !out_buf || out_cap < 256u) {
        return -1;
    }
    out_buf[0] = '\0';

    if (title_id && opti_profile_validate_title_id(title_id)) {
        opti_probe_copy_str(safe_tid, sizeof(safe_tid), title_id);
    } else {
        opti_probe_copy_str(safe_tid, sizeof(safe_tid), "PPSA00000");
    }

    /* Lowercase canonical profile id from TitleID */
    for (k = 0u; safe_tid[k] != '\0' && k + 1u < sizeof(safe_id); ++k) {
        safe_id[k] = (char)tolower((unsigned char)safe_tid[k]);
    }
    safe_id[k] = '\0';

    if (game_name && game_name[0] != '\0') {
        opti_probe_sanitize_line_val(safe_name, sizeof(safe_name), game_name, "Discovered PS5 Title");
    } else {
        snprintf(safe_name, sizeof(safe_name), "Discovered Title (%s)", safe_tid);
    }

    opti_probe_sanitize_line_val(safe_eng, sizeof(safe_eng), probe->detected_engine, "Auto");
    opti_probe_sanitize_line_val(safe_ad, sizeof(safe_ad), probe->suggested_adapter, "dcb_probe");

    if (strcmp(safe_ad, "pssr_got") == 0) {
        fallback_ad = probe->detected_fsr2 ? "fsr2_sigscan" : (probe->detected_ue ? "ue_cvar" : "dcb_probe");
    } else if (strcmp(safe_ad, "profile") == 0) {
        fallback_ad = probe->detected_pssr ? "pssr_got" : (probe->detected_fsr2 ? "fsr2_sigscan" : "dcb_probe");
    } else {
        fallback_ad = "dcb_probe";
    }

    c_col = opti_probe_best_role(probe, (uint8_t)OPTI_ROLE_COLOR);
    c_dep = opti_probe_best_role(probe, (uint8_t)OPTI_ROLE_DEPTH);
    c_mv  = opti_probe_best_role(probe, (uint8_t)OPTI_ROLE_MV);
    c_out = opti_probe_best_role(probe, (uint8_t)OPTI_ROLE_OUTPUT);
    c_rea = opti_probe_best_role(probe, (uint8_t)OPTI_ROLE_REACTIVE);

    snprintf(line, sizeof(line),
             "# Auto-generated by Prism5 DCB/PM4 Auto-Probe\n"
             "[profile]\n"
             "id = %s\n"
             "game_name = %s\n"
             "title_ids = %s\n"
             "engine = %s\n"
             "min_game_version = 01.000.000\n"
             "preferred_adapter = %s\n"
             "fallback_adapter = %s\n"
             "notes = Auto-Probe %s (%ux%u->%ux%u): submits=%u dispatches=%u tables=%u cands=%u PSSR=%u FSR=%u UE=%u\n\n",
             safe_id,
             safe_name,
             safe_tid,
             safe_eng,
             safe_ad,
             fallback_ad,
             safe_eng,
             (unsigned)probe->detected_render_w,
             (unsigned)probe->detected_render_h,
             (unsigned)probe->detected_output_w,
             (unsigned)probe->detected_output_h,
             (unsigned)probe->total_submits,
             (unsigned)probe->total_dispatches,
             (unsigned)probe->total_tables,
             (unsigned)probe->candidate_count,
             (unsigned)probe->detected_pssr,
             (unsigned)probe->detected_fsr2,
             (unsigned)probe->detected_ue);
    if (opti_probe_append(out_buf, out_cap, &pos, line) != 0) {
        return -1;
    }

    snprintf(line, sizeof(line),
             "[defaults]\n"
             "upscaler = fsr31\n"
             "quality = quality\n"
             "fg_mode = off\n"
             "fg_multiplier = 2\n"
             "drs_min_pct = 50.0\n"
             "drs_max_pct = 75.0\n"
             "rcas_sharpness = 0.35\n"
             "jitter_sign = game\n"
             "mv_scale_x = 1.000\n"
             "mv_scale_y = 1.000\n"
             "depth_inverted = 1\n"
             "mem_diet = auto\n");
    if (opti_probe_append(out_buf, out_cap, &pos, line) != 0) {
        return -1;
    }

    if (c_col || c_dep || c_mv || c_out || c_rea) {
        if (opti_probe_append(out_buf, out_cap, &pos, "\n[tsharp_slots]\n") != 0) {
            return -1;
        }
        if (opti_probe_append_slot(out_buf, out_cap, &pos, "color", c_col) != 0 ||
            opti_probe_append_slot(out_buf, out_cap, &pos, "depth", c_dep) != 0 ||
            opti_probe_append_slot(out_buf, out_cap, &pos, "mv", c_mv) != 0 ||
            opti_probe_append_slot(out_buf, out_cap, &pos, "output", c_out) != 0 ||
            opti_probe_append_slot(out_buf, out_cap, &pos, "reactive", c_rea) != 0) {
            return -1;
        }
    }

    count = probe->candidate_count <= OPTI_PROBE_MAX_CANDIDATES
                ? probe->candidate_count
                : OPTI_PROBE_MAX_CANDIDATES;
    if (count > 0u) {
        if (opti_probe_append(out_buf, out_cap, &pos, "\n# Discovered GFX10 T# descriptor candidates:\n") != 0) {
            return -1;
        }
        for (i = 0u; i < count; ++i) {
            const OptiProbeCandidate *c    = &probe->candidates[i];
            uint64_t                  base = opti_tsharp_base_addr(c->desc.words);
            float                     conf = (opti_probe_f32_finite(c->confidence) && c->confidence >= 0.0f)
                                                 ? c->confidence
                                                 : 0.0f;
            if (conf > 1.0f) {
                conf = 1.0f;
            }
            snprintf(line, sizeof(line),
                     "# [%u] role=%s %ux%u fmt=0x%03x sw=%u base=0x%016llx uses=%u conf=%.2f\n",
                     (unsigned)i,
                     opti_probe_role_str(c->inferred_role),
                     (unsigned)c->width, (unsigned)c->height,
                     (unsigned)c->data_format,
                     (unsigned)c->swizzle_mode,
                     (unsigned long long)base,
                     (unsigned)c->use_count,
                     (double)conf);
            if (opti_probe_append(out_buf, out_cap, &pos, line) != 0) {
                break; /* Preserve valid core INI even if candidate comments hit cap */
            }
        }
    }

    return (int)pos;
}

/* =========================================================================
 * Transparent SubmitDcb / SubmitMultiDcbs / SubmitAcb / SubmitMultiAcbs Hooks
 * ========================================================================= */
typedef int64_t (*OptiProbeMultiDcbSubmitFn)(uint64_t a0, uint64_t a1, uint64_t a2,
                                             uint64_t a3, uint64_t a4, uint64_t a5);

typedef struct OptiProbeState {
    int                installed;
    int                got_hooked;
    int                multi_got_hooked;
    int                acb_got_hooked;
    int                multi_acb_got_hooked;
    uint8_t            is_ue_engine;
    uint8_t            pbz_base;
    uint8_t            sh2_array_out;
    uint8_t            pbz_array_rejected;
    uint32_t           pbz_idle_flips;
    uint32_t           lazy_pending_mask;
    uint32_t           flip_retry_div;
    uint32_t           disp_w;
    uint32_t           disp_h;
    uint64_t           submit_got_va;
    uint64_t           orig_submit_fn;
    uint64_t           multi_submit_got_va;
    uint64_t           orig_multi_submit_fn;
    uint64_t           acb_submit_got_va;
    uint64_t           orig_acb_submit_fn;
    uint64_t           multi_acb_submit_got_va;
    uint64_t           orig_multi_acb_submit_fn;
    void              *shared_state;
    OptiAdapterContext ctx;
    OptiProbeResult    last_result;
} OptiProbeState;

static OptiProbeState g_probe_state;

static int opti_probe_fsr_requested(void) {
    if (!g_probe_state.ctx.config) return 0;
    const uint32_t up = __atomic_load_n(&g_probe_state.ctx.config->upscaler, __ATOMIC_RELAXED);
    return up == OPTI_UPSCALER_FSR31 || up == OPTI_UPSCALER_FSR31_SHARP ||
           up == OPTI_UPSCALER_FSR4_FULL;
}

static int opti_probe_sh2_array_out(void) {
    return __atomic_load_n(&g_probe_state.sh2_array_out, __ATOMIC_RELAXED) != 0u ? 1 : 0;
}

static void opti_probe_note_pbz_array(const OptiProbeClusterInfo *cl) {
    if (g_probe_state.pbz_base && opti_probe_fsr_requested() && cl->valid && cl->hdr_col_out && cl->split.valid &&
        cl->gx == 400u && cl->gy == 225u &&
        cl->role[0].width == 2136u && cl->role[0].height == 1204u &&
        cl->role[3].width == 3200u && cl->role[3].height == 1800u &&
        opti_tsharp_img_type(cl->role[0].desc.words) == 9u &&
        opti_tsharp_img_type(cl->role[3].desc.words) == 13u &&
        (cl->role[3].desc.words[4] & 0x1FFFu) == 3u) {
        __atomic_store_n(&g_probe_state.pbz_array_rejected, 1u, __ATOMIC_RELAXED);
    }
}

static int opti_probe_is_ue_engine_active(void) {
    return __atomic_load_n(&g_probe_state.is_ue_engine, __ATOMIC_ACQUIRE) != 0u ? 1 : 0;
}
/* Lifetime spans adapter replacements, including passive read-only flip readers. */
static uint32_t g_probe_inflight;
static uint32_t       g_probe_got_lock;
static char           g_probe_last_diag[128];
static volatile uint64_t  g_probe_fg_append_cb_va   = 0u;
static volatile uintptr_t g_probe_fg_append_user_va = 0u;
static volatile uintptr_t g_probe_fg_append_flag_va = 0u;
static volatile uint32_t  g_probe_hfw07             = 0u; /* exact HFW Base/01.030.000 */

void opti_adapter_probe_set_fg_append(OptiFgSubmitAppendFn    cb,
                                      void                   *user,
                                      const volatile uint8_t *active_flag) {
    __atomic_store_n(&g_probe_fg_append_flag_va, (uintptr_t)0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_fg_append_user_va, (uintptr_t)user, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_fg_append_cb_va, (uint64_t)(uintptr_t)cb, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_fg_append_flag_va, (uintptr_t)active_flag, __ATOMIC_RELEASE);
}

const char *opti_probe_adapter_last_diag(void) {
    return g_probe_last_diag;
}

int opti_probe_is_splice_armed(void) {
    return __atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_ACQUIRE) != 0u ? 1 : 0;
}

uint64_t opti_probe_live_sample_count(void) {
    return __atomic_load_n(&g_probe_live.qualified_samples, __ATOMIC_ACQUIRE);
}

void opti_probe_continue_capture(void) {
    __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);
}

static void opti_probe_log_flip_dcb_first(OptiSharedState     *shm,
                                          const void          *dcb,
                                          const OptiAgcCbHead *head,
                                          uint32_t             wc,
                                          const char          *status) {
    char line[OPTI_LOG_LINE_LEN];
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, 4u, __ATOMIC_ACQ_REL) & 4u) != 0u) {
        return;
    }
    snprintf(line, sizeof(line),
             "[INF][autodetect] flip_dcb: first_call dcb=%p b=%p t=%p u=%p d=%p wc=%u status=%.20s",
             dcb,
             head ? (const void *)head->bottom : NULL,
             head ? (const void *)head->top : NULL,
             head ? (const void *)head->up : NULL,
             head ? (const void *)head->down : NULL,
             (unsigned)wc,
             status ? status : "unknown");
    opti_ipc_log_push(shm, line);
}

static int opti_probe_dims_match_display_out(uint32_t ow, uint32_t oh, uint32_t dw, uint32_t dh) {
    if (dw == 0u) { dw = 3840u; }
    if (dh == 0u) { dh = 2160u; }
    if (dw >= 1920u && dh >= 1080u) {
        if (ow * 10u < dw * 9u || oh * 10u < dh * 9u) {
            return 0;
        }
    }
    return 1;
}

/*
 * Accepts display-resolution outputs (>=90% of disp_w x disp_h), plus strictly qualified
 * sub-display intermediate upscalers (e.g. PS5 Base 2308x1300 -> 2564x1444 FSR3 on 4K
 * swapchain) ONLY when 2D, exact output tile-grid matched, distinct true-HDR Color/Output,
 * strict upscale (rw < ow && rh < oh), >= 1080p output, and display-aspect matched.
 * Strictly keeps 1D half-res passes (e.g. 2064x1x1 1360x766->2720x1532) rejected.
 */
static int opti_probe_cluster_output_ok(const OptiProbeClusterInfo *cl,
                                        uint32_t                    rw,
                                        uint32_t                    rh,
                                        uint32_t                    ow,
                                        uint32_t                    oh,
                                        uint32_t                    dw,
                                        uint32_t                    dh) {
    if (opti_probe_dims_match_display_out(ow, oh, dw, dh)) {
        return 1;
    }
    if (!cl || !cl->valid || cl->gy <= 1u || !cl->hdr_col_out ||
        cl->role[0].base_va == cl->role[3].base_va) {
        return 0;
    }
    if (rw >= ow || rh >= oh || rw < 960u || rh < 540u || ow < 1920u || oh < 1080u) {
        return 0;
    }
    if (!opti_dispatch_matches_dims(cl->gx, cl->gy, cl->role[3].width, cl->role[3].height)) {
        return 0;
    }
    if (!opti_aspect_matches_display(ow, oh, dw > 0u ? dw : 3840u, dh > 0u ? dh : 2160u)) {
        return 0;
    }
    return 1;
}

/*
 * Strictly fail-closed qualification gate for Zero-INI DCB-ONLY UE5 TSR splice:
 *   - OPTI_SPLICE_QUEUE_DCB ONLY (NEVER ACB / MEC!)
 *   - call_depth <= 1 (max RDNA2 IB2)
 *   - True HDR Color & Output (0x24/0x47/0x2c/0x2d/0x4b/0x84) + valid Depth + valid MV
 *   - Active viewport rw <= ow && rh <= oh within [640x360 .. 3840x2160]
 *   - Output (ow, oh) matches live display resolution (>= 90% of disp_w x disp_h)
 *   - Writable 5-dword PKT3_DISPATCH_DIRECT (0xC0031500 / PS5 AGC 0xC0031502) site
 */
static int opti_probe_dims_match_display_out(uint32_t ow, uint32_t oh, uint32_t dw, uint32_t dh);
/* PB0 1080p -> 2160p: a single, zero-based color slice can be sampled
 * through a private 2D view. Never reinterpret an array output, metadata,
 * nonzero base layer or mip. Keep ordinary 2D candidates ranked first. */
static int opti_probe_single_color_slice(const OptiProbeClusterInfo *cl) {
    const uint32_t *w = cl->role[0].desc.words;
    if (opti_tsharp_img_type(w) != 13u || opti_probe_array_flags(w) != 0u ||
        !opti_probe_fsr_requested()) return 0;
    return cl->gx == 480u && cl->gy == 270u &&
           cl->role[0].width == 1920u && cl->role[0].height == 1080u && cl->role[0].fmt == 0x24u &&
           cl->role[1].width == 1920u && cl->role[1].height == 1080u && cl->role[1].fmt == 0x16u &&
           cl->role[2].width == 3840u && cl->role[2].height == 2160u && cl->role[2].fmt == 0x1Du &&
           cl->role[3].width == 3840u && cl->role[3].height == 2160u && cl->role[3].fmt == 0x24u &&
           cl->role[0].base_va != cl->role[3].base_va;
}

static int opti_probe_single_output_slice(const OptiProbeClusterInfo *cl) {
    const uint32_t *w = cl->role[3].desc.words;
    if (!opti_probe_sh2_array_out() ||
        opti_tsharp_img_type(w) != 13u ||
        (w[4] & 0x1FFF0000u) != 0u ||
        (w[3] & 0xFF000u) != 0u ||
        w[6] != 0u || w[7] != 0u ||
        opti_tsharp_swizzle_mode(w) != 27u ||
        !opti_probe_fsr_requested()) {
        return 0;
    }
    return cl->gx == 480u && cl->gy == 270u &&
           cl->role[3].width == 3840u && cl->role[3].height == 2160u &&
           (cl->role[3].fmt == 0x24u || cl->role[3].fmt == 0x47u) &&
           opti_tsharp_img_type(cl->role[0].desc.words) == 9u &&
           cl->role[0].width >= 960u && cl->role[0].height >= 540u &&
           cl->role[0].width < 3840u && cl->role[0].height < 2160u &&
           cl->role[1].width > 0u && cl->role[1].width == cl->role[2].width &&
           cl->role[1].height == cl->role[2].height;
}

static int opti_probe_cluster_can_splice_dcb(const OptiProbeClusterInfo *cl,
                                             uint32_t                   *rw_out,
                                             uint32_t                   *rh_out,
                                             uint32_t                   *ow_out,
                                             uint32_t                   *oh_out) {
    uint32_t rw = 0u;
    uint32_t rh = 0u;
    uint32_t ow = 0u;
    uint32_t oh = 0u;
    uint32_t dw;
    uint32_t dh;
    uint32_t hdr = 0u;

    if (!cl || !cl->valid ||
        cl->queue_kind != (uint8_t)OPTI_SPLICE_QUEUE_DCB ||
        cl->call_depth > 1u ||
        !cl->split.valid ||
        !cl->hdr_col_out ||
        !opti_fmt_is_depth(cl->role[1].fmt) ||
        !opti_fmt_is_mv(cl->role[2].fmt) ||
        !cl->role[0].desc.valid || !cl->role[1].desc.valid ||
        !cl->role[2].desc.valid || !cl->role[3].desc.valid ||
        /* Each bound resource must be a distinct allocation: a stale or mis-scanned
         * descriptor sharing Color/Depth/MV/Output base memory cannot be a valid cluster. */
        cl->role[0].base_va == 0u || cl->role[1].base_va == 0u ||
        cl->role[2].base_va == 0u || cl->role[3].base_va == 0u ||
        cl->role[0].base_va == cl->role[1].base_va ||
        cl->role[0].base_va == cl->role[2].base_va ||
        cl->role[1].base_va == cl->role[2].base_va ||
        cl->role[0].base_va == cl->role[3].base_va ||
        cl->role[1].base_va == cl->role[3].base_va ||
        cl->role[2].base_va == cl->role[3].base_va ||
        (opti_tsharp_img_type(cl->role[0].desc.words) != 9u &&
         !opti_probe_single_color_slice(cl)) ||
        (opti_tsharp_img_type(cl->role[3].desc.words) != 9u &&
         !opti_probe_single_output_slice(cl)) ||
        opti_tsharp_dcc_rank(cl->role[3].desc.words) >= 2 ||
        cl->pkt_va == 0u || (cl->pkt_va & 3u) != 0u ||
        !opti_mem_is_readable(cl->pkt_va, 5u * sizeof(uint32_t))) {
        return 0;
    }

    memcpy(&hdr, (const void *)(uintptr_t)cl->pkt_va, sizeof(hdr));
    /* Accept graphics (0xC0031500) or PS5 AGC compute SHADER_TYPE=1 (0xC0031502); reject predicated bit 0! */
    if ((hdr & 0xFFFFFFFDu) != 0xC0031500u) {
        return 0;
    }

    /* Defense-in-depth fail-closed guard for 1D tile-matched DCB dispatches (strict upscale ONLY!) */
    if (cl->gy == 1u) {
        if (cl->role[0].base_va == cl->role[3].base_va ||
            cl->role[3].width <= cl->role[0].width ||
            cl->role[3].height <= cl->role[0].height ||
            cl->role[0].width < 960u || cl->role[0].height < 540u ||
            cl->role[3].width < 1920u || cl->role[3].height < 1080u ||
            !opti_dispatch_1d_covers_dims(cl->gx, cl->role[3].width, cl->role[3].height)) {
            return 0;
        }
    }

    opti_probe_active_rect(cl->gx, cl->gy, cl->role[3].width, cl->role[3].height, &ow, &oh);
    /* Only crop Color to the dispatch active_rect when Color & Output share the same pooled buffer dims!
     * When Color is strictly smaller than Output (e.g. 2720x1532 -> 3840x2160 at 240x135 16x16),
     * use Color's texture dimensions verbatim so 240*8=1920 never mis-crops 2720x1532! */
    if (cl->role[0].width == cl->role[3].width && cl->role[0].height == cl->role[3].height) {
        opti_probe_active_rect(cl->gx, cl->gy, cl->role[0].width, cl->role[0].height, &rw, &rh);
    } else {
        rw = cl->role[0].width;
        rh = cl->role[0].height;
    }
    if (rw < 640u || rh < 360u || ow < rw || oh < rh || ow > 3840u || oh > 2160u ||
        rw * 20u < ow * 9u || rh * 20u < oh * 9u) {
        return 0;
    }
    /* Reject half-res effect passes (e.g. 1600x900 bloom/SSR with 2560x1440 depth+mv on
     * 3200x1800 output): when depth & mv agree on a sub-output render size, require color
     * to match at least 80% of that render resolution (keeps pooled-output UE5 extents valid). */
    if (cl->role[1].width > 0u && cl->role[1].height > 0u &&
        cl->role[1].width == cl->role[2].width &&
        cl->role[1].height == cl->role[2].height &&
        (cl->role[1].width > cl->role[3].width || cl->role[1].height > cl->role[3].height ||
         (cl->role[1].width < ow && cl->role[1].height < oh &&
          (rw * 5u < cl->role[1].width * 4u || rh * 5u < cl->role[1].height * 4u)))) {
        return 0;
    }
    dw = __atomic_load_n(&g_probe_state.disp_w, __ATOMIC_RELAXED);
    dh = __atomic_load_n(&g_probe_state.disp_h, __ATOMIC_RELAXED);
    if (!opti_probe_cluster_output_ok(cl, rw, rh, ow, oh, dw, dh)) {
        return 0;
    }

    /* Apply CBV-validated UE5 active DRS ViewRect AFTER T# pool-extent guards so
     * half-res color rejection stays intact and 864p DRS inside a 2848x1600 RDG pool
     * samples only the active top-left rendered viewport instead of black padding. */
    if (cl->view_w >= 640u && cl->view_h >= 360u &&
        cl->view_w < rw && cl->view_h < rh &&
        cl->view_w * 3u >= ow && cl->view_h * 3u >= oh &&
        opti_aspect_matches_display(cl->view_w, cl->view_h, rw, rh)) {
        rw = cl->view_w;
        rh = cl->view_h;
    }

    if (rw_out) { *rw_out = rw; }
    if (rh_out) { *rh_out = rh; }
    if (ow_out) { *ow_out = ow; }
    if (oh_out) { *oh_out = oh; }
    return 1;
}

/*
 * Pre-validates a split site and computes its worst-case expanded IB1 segment count
 * (skip_orig = 0 upper bound, >= skip_orig = 1) BEFORE calling on_frame_after().
 * Returns segment count [1..OPTI_PROBE_SPLIT_MAX_SEGS], or 0 on any validation failure.
 */
static uint32_t opti_probe_count_split_site_segs(const OptiProbeSplitSite *site,
                                                 uint32_t                  max_seg_words) {
    uint32_t n = 0u;
    uint32_t k;

    if (!site || !site->valid ||
        site->ib1_chain_n > OPTI_PROBE_MAX_IB1_CHAIN_HOPS ||
        site->ib2_chain_n > OPTI_PROBE_MAX_IB2_CHAIN_HOPS ||
        site->ib1_cur_va == 0u || (site->ib1_cur_va & 3u) != 0u ||
        site->ib1_cut_off > site->ib1_cur_wc ||
        site->ib1_cut_len > site->ib1_cur_wc - site->ib1_cut_off) {
        return 0u;
    }

#define OPTI_COUNT_SEG(seg_va_, seg_w_) do { \
    if ((seg_w_) > 0u) { \
        if (n >= OPTI_PROBE_SPLIT_MAX_SEGS || (seg_va_) == 0u || ((seg_va_) & 3u) != 0u || \
            (max_seg_words > 0u && (seg_w_) > max_seg_words)) { \
            return 0u; \
        } \
        n++; \
    } \
} while (0)

    for (k = 0u; k < site->ib1_chain_n; ++k) {
        OPTI_COUNT_SEG(site->ib1_chains[k].va, site->ib1_chains[k].words);
    }

    if (site->call_depth == 0u) {
        const uint32_t pre_w    = site->ib1_cut_off + site->ib1_cut_len;
        const uint32_t post_off = site->ib1_cut_off + site->ib1_cut_len;
        OPTI_COUNT_SEG(site->ib1_cur_va, pre_w);
        if (n >= OPTI_PROBE_SPLIT_MAX_SEGS) {
            return 0u;
        }
        n++; /* our_ib segment */
        if (post_off < site->ib1_cur_wc) {
            OPTI_COUNT_SEG(site->ib1_cur_va + (uint64_t)post_off * 4ull,
                           site->ib1_cur_wc - post_off);
        }
    } else if (site->call_depth == 1u) {
        const uint32_t pre2_w    = site->ib2_cut_off + site->ib2_cut_len;
        const uint32_t post2_off = site->ib2_cut_off + site->ib2_cut_len;
        const uint32_t post1_off = site->ib1_cut_off + site->ib1_cut_len;
        if (site->ib2_cur_va == 0u || (site->ib2_cur_va & 3u) != 0u ||
            site->ib2_cut_off > site->ib2_cur_wc ||
            site->ib2_cut_len > site->ib2_cur_wc - site->ib2_cut_off) {
            return 0u;
        }
        OPTI_COUNT_SEG(site->ib1_cur_va, site->ib1_cut_off);
        for (k = 0u; k < site->ib2_chain_n; ++k) {
            OPTI_COUNT_SEG(site->ib2_chains[k].va, site->ib2_chains[k].words);
        }
        OPTI_COUNT_SEG(site->ib2_cur_va, pre2_w);
        if (n >= OPTI_PROBE_SPLIT_MAX_SEGS) {
            return 0u;
        }
        n++; /* our_ib segment */
        if (post2_off < site->ib2_cur_wc) {
            OPTI_COUNT_SEG(site->ib2_cur_va + (uint64_t)post2_off * 4ull,
                           site->ib2_cur_wc - post2_off);
        }
        if (post1_off < site->ib1_cur_wc) {
            OPTI_COUNT_SEG(site->ib1_cur_va + (uint64_t)post1_off * 4ull,
                           site->ib1_cur_wc - post1_off);
        }
    } else {
        return 0u;
    }

#undef OPTI_COUNT_SEG
    return n;
}

/*
 * Invoked OUTSIDE g_probe_live.seq (never holds seqlock across external GPU callbacks!).
 * Fail-closed whenever upscaler == OFF, uninstalled, ACB, call_depth >= 2, predicated, or invalid.
 */
static int opti_probe_try_splice_cluster(const OptiProbeClusterInfo *cl,
                                         OptiProbeSplitPlan         *plan_out,
                                         uint32_t                    max_split_segs) {
    uint32_t        rw = 0u;
    uint32_t        rh = 0u;
    uint32_t        ow = 0u;
    uint32_t        oh = 0u;
    OptiFrameInputs in;
    uint64_t        fidx;
    int             res_changed;
    int             rc;

    if (plan_out) {
        memset(plan_out, 0, sizeof(*plan_out));
    }
    if (!plan_out || max_split_segs == 0u) {
        return 0;
    }
    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) ||
        g_probe_state.ctx.on_frame_after == NULL ||
        __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }
    if (g_probe_state.ctx.config != NULL &&
        !opti_config_needs_dcb_work(g_probe_state.ctx.config)) {
        return 0;
    }
    if (!opti_probe_cluster_can_splice_dcb(cl, &rw, &rh, &ow, &oh)) {
        return 0;
    }
    if (__atomic_load_n(&g_probe_live.splice_strict_armed, __ATOMIC_ACQUIRE) != 0u &&
        !(rw < ow && rh < oh)) {
        return 0;
    }
    {
        const uint32_t est_segs = opti_probe_count_split_site_segs(&cl->split, (1u << 20));
        if (est_segs == 0u || est_segs > max_split_segs) {
            return 0;
        }
    }

    if (cl->view_w > 0u && rw < cl->role[0].width &&
        __atomic_exchange_n(&g_probe_live.splice_lock.active_view_logged, 1u, __ATOMIC_ACQ_REL) == 0u) {
        OptiSharedState *shm_av = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm_av && opti_ipc_is_valid(shm_av)) {
            char line[OPTI_LOG_LINE_LEN];
            snprintf(line, sizeof(line),
                     "[autodetect] ue5_splice: active_view %ux%u inside %ux%u",
                     (unsigned)(rw & 0x3FFFu),
                     (unsigned)(rh & 0x3FFFu),
                     (unsigned)(cl->role[0].width & 0x3FFFu),
                     (unsigned)(cl->role[0].height & 0x3FFFu));
            opti_ipc_log_push(shm_av, line);
        }
    }

    fidx        = __atomic_add_fetch(&g_probe_live.splice_lock.splice_frames, 1u, __ATOMIC_RELAXED);
    /* Only hard-reset temporal history, auto-exposure, and FG when OUTPUT dimensions change;
     * live UE5 DRS input-res ticks preserve valid output-res history and uninterrupted FG! */
    res_changed = (g_probe_live.splice_lock.last_ow != 0u &&
                   (g_probe_live.splice_lock.last_ow != ow ||
                    g_probe_live.splice_lock.last_oh != oh));
    g_probe_live.splice_lock.last_rw = rw;
    g_probe_live.splice_lock.last_rh = rh;
    g_probe_live.splice_lock.last_ow = ow;
    g_probe_live.splice_lock.last_oh = oh;

    opti_frame_inputs_init(&in);
    in.frame_index      = fidx;
    in.color            = cl->role[0].desc;
    (void)opti_tsharp_normalize_2d_slice0(&in.color);
    in.depth            = cl->role[1].desc;
    (void)opti_tsharp_normalize_2d_slice0(&in.depth);
    in.motion_vectors   = cl->role[2].desc;
    (void)opti_tsharp_normalize_2d_slice0(&in.motion_vectors);
    in.output           = cl->role[3].desc;
    if (opti_tsharp_normalize_2d_slice0(&in.output)) {
        in.dcb_split_keep_orig = 1u;
    }
    in.render_width     = rw;
    in.render_height    = rh;
    in.output_width     = ow;
    in.output_height    = oh;
    in.jitter_x         = 0.0f; /* Clean zero jitter */
    in.jitter_y         = 0.0f;
    in.depth_inverted   = 1u;
    in.hdr_enabled      = 1u;
    in.reset            = res_changed ? 1u : 0u;
    in.adapter_kind     = (uint8_t)OPTI_ADAPTER_PROBE;
    if (opti_fmt_is_ue5_unorm_mv(cl->role[2].fmt)) {
        in.mv_encoding = (uint8_t)OPTI_MV_ENC_UE5_UNORM;
    } else if (__atomic_load_n(&g_probe_state.is_ue_engine, __ATOMIC_ACQUIRE) != 0u &&
               opti_fmt_is_ue5_ndc_float_mv(cl->role[2].fmt)) {
        in.mv_encoding = (uint8_t)OPTI_MV_ENC_UE5_NDC_FLOAT;
    } else {
        in.mv_encoding = (uint8_t)OPTI_MV_ENC_RAW_PX;
    }
    in.dcb_splice_pkt   = (uint32_t *)(uintptr_t)cl->pkt_va;
    in.dcb_splice_depth = cl->call_depth;
    in.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    in.dcb_split_mode   = 1u;
    in.dcb_cs_sh_regs   = cl->cs_sh_regs;
    in.dcb_cs_sh_valid  = cl->cs_sh_valid;
    uint64_t        chain_vas[OPTI_PROBE_COALESCE_MAX_CHAINS];
    uint32_t        chain_wcs[OPTI_PROBE_COALESCE_MAX_CHAINS];
    if (cl->split.valid &&
        cl->split.call_depth == 0u &&
        cl->split.ib1_cur_va != 0u &&
        (cl->split.ib1_cur_va & 3u) == 0u &&
        cl->split.ib1_cur_wc > 0u &&
        cl->split.ib1_cur_wc <= (1u << 20) &&
        cl->split.ib1_cut_off <= cl->split.ib1_cur_wc &&
        cl->split.ib1_cut_len <= cl->split.ib1_cur_wc - cl->split.ib1_cut_off) {
        const size_t src_bytes = (size_t)cl->split.ib1_cur_wc * sizeof(uint32_t);
        if (opti_mem_readable_span(cl->split.ib1_cur_va, src_bytes) >= src_bytes) {
            in.dcb_split_src_va    = cl->split.ib1_cur_va;
            in.dcb_split_src_words = cl->split.ib1_cur_wc;
            in.dcb_split_cut_off   = cl->split.ib1_cut_off;
            in.dcb_split_cut_len   = cl->split.ib1_cut_len;
            if (cl->split.ib1_chain_n > 0u &&
                cl->split.ib1_chain_n <= OPTI_PROBE_COALESCE_MAX_CHAINS) {
                uint32_t ci;
                int      all_ok = 1;
                for (ci = 0u; ci < cl->split.ib1_chain_n; ++ci) {
                    const uint64_t cva = cl->split.ib1_chains[ci].va;
                    const uint32_t cwc = cl->split.ib1_chains[ci].words;
                    if (cwc > (1u << 20)) {
                        all_ok = 0;
                        break;
                    }
                    if (cwc > 0u) {
                        const size_t cbytes = (size_t)cwc * sizeof(uint32_t);
                        if (cva == 0u || (cva & 3u) != 0u ||
                            opti_mem_readable_span(cva, cbytes) < cbytes) {
                            all_ok = 0;
                            break;
                        }
                    }
                    chain_vas[ci] = cva;
                    chain_wcs[ci] = cwc;
                }
                if (all_ok) {
                    in.dcb_split_chain_vas   = chain_vas;
                    in.dcb_split_chain_words = chain_wcs;
                    in.dcb_split_chain_count = cl->split.ib1_chain_n;
                }
            }
        }
    }

    if (g_probe_state.ctx.on_frame_before != NULL) {
        g_probe_state.ctx.on_frame_before(g_probe_state.ctx.user_data, &in);
    }
    if (g_probe_state.pbz_base) {
        /* Even a ring miss proves we still see the render site. */
        __atomic_store_n(&g_probe_state.pbz_idle_flips, 0u, __ATOMIC_RELEASE);
    }
    rc = g_probe_state.ctx.on_frame_after(g_probe_state.ctx.user_data, &in);
    if (rc > 0 && plan_out != NULL && cl->split.valid &&
        in.dcb_split_ib_va != 0u && (in.dcb_split_ib_va & 3u) == 0u &&
        in.dcb_split_ib_words > 0u && in.dcb_split_ib_words <= 0xFFFFFu) {
        plan_out->valid            = 1u;
        plan_out->skip_orig        = in.dcb_split_skip_orig ? 1u : 0u;
        plan_out->coalesced        = (cl->split.call_depth == 0u && in.dcb_split_coalesced != 0u) ? 1u : 0u;
        plan_out->coalesced_chains = (plan_out->coalesced && in.dcb_split_coalesced_chains != 0u) ? 1u : 0u;
        plan_out->our_ib_va        = in.dcb_split_ib_va;
        plan_out->our_ib_words     = in.dcb_split_ib_words;
        plan_out->site             = cl->split;
    }
    return rc;
}

static int opti_probe_is_idle_bypass_rt(uint32_t armed) {
    if (__atomic_load_n(&g_probe_live.oom_bypass, __ATOMIC_RELAXED) != 0u) {
        if (armed != 0u) {
            const uint64_t seen =
                __atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_RELAXED) +
                __atomic_load_n(&g_probe_live.acb_submits_seen, __ATOMIC_RELAXED) +
                __atomic_load_n(&g_probe_live.flip_probes_seen, __ATOMIC_RELAXED);
            if (seen < 32u) {
                return 0; /* Bounded 32-sample read-only diagnostic window under OOM */
            }
            __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
        }
        return 1;
    }
    if (armed != 0u) {
        return 0;
    }
    if (g_probe_state.ctx.config == NULL) {
        return 0;
    }
    {
        const uint32_t up = __atomic_load_n(&g_probe_state.ctx.config->upscaler, __ATOMIC_RELAXED);
        if (up == (uint32_t)OPTI_UPSCALER_OFF) {
            return 1;
        }
        if (up == (uint32_t)OPTI_UPSCALER_PSSR) {
            const uint8_t rcas  = __atomic_load_n(&g_probe_state.ctx.config->rcas_enabled, __ATOMIC_RELAXED);
            const uint8_t grade = __atomic_load_n(&g_probe_state.ctx.config->color_grade_enabled, __ATOMIC_RELAXED);
            const uint8_t split = __atomic_load_n(&g_probe_state.ctx.config->split_compare_pct, __ATOMIC_RELAXED);
            if (!rcas && !grade && split == 0u) {
                return 1;
            }
        }
    }
    return 0;
}

/*
 * Fast-path per-frame DCB matcher when UE5 TSR site (locked_gx, locked_gy) is locked:
 * Skips all non-matching dispatches in O(1) without scanning descriptor tables,
 * extracts fresh per-frame RDG T# descriptors, and invokes DCB-only splice.
 */
static int opti_probe_fast_splice_walk_rt(const uint32_t     *words,
                                          uint32_t            word_count,
                                          uint32_t            walk_word_cap,
                                          uint32_t           *words_used_out,
                                          OptiProbeSplitPlan *plan_out,
                                          uint32_t            max_split_segs) {
    uint32_t             s;
    uint32_t             walk_cap;
    uint32_t             walk_wc;
    size_t               rbytes;
    uint32_t             safe_wc;
    int                  do_splice = 0;

    if (words_used_out) {
        *words_used_out = 0u;
    }
    if (plan_out) {
        memset(plan_out, 0, sizeof(*plan_out));
    }
    if (!plan_out || max_split_segs == 0u) {
        return 0;
    }
    if (!words || word_count == 0u || word_count > (1u << 20) ||
        (((uintptr_t)words & 3u) != 0u) ||
        !opti_mem_is_plausible_addr((uint64_t)(uintptr_t)words)) {
        return 0;
    }
    if (opti_probe_is_idle_bypass_rt(0u) ||
        __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE) != 0u) {
        return 0;
    }

    s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
    if ((s & 1u) != 0u ||
        !__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return 0;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    /* Always enter fast-path when armed (even for 103-word IB-chaining root DCBs!) */
    opti_mem_vma_epoch_begin();
    if (g_probe_live.splice_lock.armed_live) {
        walk_cap = (walk_word_cap > 0u && walk_word_cap < OPTI_PROBE_FAST_WALK_WORDS_MAX)
                       ? walk_word_cap
                       : OPTI_PROBE_FAST_WALK_WORDS_MAX;
        walk_wc  = word_count > walk_cap ? walk_cap : word_count;
        rbytes   = opti_mem_readable_span((uint64_t)(uintptr_t)words,
                                          (size_t)walk_wc * sizeof(uint32_t));
        safe_wc  = (uint32_t)(rbytes / sizeof(uint32_t));

        if (safe_wc > 0u) {
            uint32_t dw = __atomic_load_n(&g_probe_state.disp_w, __ATOMIC_RELAXED);
            uint32_t dh = __atomic_load_n(&g_probe_state.disp_h, __ATOMIC_RELAXED);

            OptiProbeSpliceLock *lk = &g_probe_live.splice_lock;

            /* Lightweight dirty-slot + <2 KiB fast reset (replaces 52 KiB memset per submit!) */
            opti_probe_reset_walker_fast(&g_rt_walker);
            g_rt_walker.display_w             = dw ? dw : 3840u;
            g_rt_walker.display_h             = dh ? dh : 2160u;
            g_rt_walker.max_table_reads       = OPTI_PROBE_FAST_TBL_BUDGET;
            g_rt_walker.max_ib_hops           = OPTI_PROBE_FAST_IB_BUDGET;
            g_rt_walker.max_walk_words        = walk_cap;
            g_rt_walker.max_depth             = OPTI_PROBE_LIVE_MAX_DEPTH;
            g_rt_walker.queue_kind            = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
            g_rt_walker.root_truncated        = (safe_wc < word_count) ? 1u : 0u;
            g_rt_walker.fast_match_only       = 1u;
            g_rt_walker.fast_max_split_segs   = max_split_segs;
            g_rt_walker.fast_inh_mask         = lk->locked_inh_mask;
            g_rt_walker.fast_target_strict_up = lk->locked_strict_upscale;
            g_rt_walker.fast_target_gx        = lk->locked_gx;
            g_rt_walker.fast_target_gy        = lk->locked_gy;
            g_rt_walker.fast_dep_gx           = lk->locked_dep_gx;
            g_rt_walker.fast_dep_gy           = lk->locked_dep_gy;
            g_rt_walker.fast_dep_pgm          = lk->locked_dep_pgm;
            g_rt_walker.fast_mv_gx            = lk->locked_mv_gx;
            g_rt_walker.fast_mv_gy            = lk->locked_mv_gy;
            g_rt_walker.fast_mv_pgm           = lk->locked_mv_pgm;
            if (lk->miss_streak >= 16u) {
                /* Shader-permutation self-healing without clearing locked_cs_pgms[] or dropping lock! */
                OptiSharedState *shm_heal = (OptiSharedState *)__atomic_load_n(
                    &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                g_rt_walker.fast_target_pgm_n = 0u;
                if (shm_heal) {
                    opti_probe_log_splice_heal(shm_heal, lk);
                }
            } else {
                g_rt_walker.fast_target_pgm_n = lk->locked_cs_pgm_n;
                memcpy(g_rt_walker.fast_target_pgms, lk->locked_cs_pgms,
                       sizeof(g_rt_walker.fast_target_pgms));
            }

            opti_probe_walk_pm4(&g_rt_walker, words, (size_t)safe_wc, 0, 0u);
            if (words_used_out) {
                *words_used_out = g_rt_walker.words_walked;
            }

            {
                const uint32_t fast_est_segs =
                    g_rt_walker.best_cluster.split.valid
                        ? opti_probe_count_split_site_segs(&g_rt_walker.best_cluster.split, (1u << 20))
                        : 0u;
                if (opti_probe_cluster_can_splice_dcb(&g_rt_walker.best_cluster,
                                                      NULL, NULL, NULL, NULL) &&
                    fast_est_segs > 0u && fast_est_segs <= max_split_segs) {
                uint32_t eff_wc_hit = (g_rt_walker.words_walked > word_count)
                                          ? g_rt_walker.words_walked
                                          : word_count;
                uint32_t min_wc_cand = opti_probe_clamp_min_wc(eff_wc_hit);
                if (min_wc_cand > lk->locked_min_wc) {
                    lk->locked_min_wc = min_wc_cand;
                }
                opti_probe_lock_add_pgm(lk, g_rt_walker.best_cluster.cs_pgm);
                if ((g_rt_walker.best_cluster.inherited_mask & 1u) != 0u) {
                    if (g_rt_walker.best_cluster.dep_src_gx != 0u) {
                        lk->locked_dep_gx = g_rt_walker.best_cluster.dep_src_gx;
                        lk->locked_dep_gy = g_rt_walker.best_cluster.dep_src_gy;
                    }
                    if (g_rt_walker.best_cluster.dep_src_pgm != 0ull) {
                        lk->locked_dep_pgm = g_rt_walker.best_cluster.dep_src_pgm;
                    }
                }
                if ((g_rt_walker.best_cluster.inherited_mask & 2u) != 0u) {
                    if (g_rt_walker.best_cluster.mv_src_gx != 0u) {
                        lk->locked_mv_gx = g_rt_walker.best_cluster.mv_src_gx;
                        lk->locked_mv_gy = g_rt_walker.best_cluster.mv_src_gy;
                    }
                    if (g_rt_walker.best_cluster.mv_src_pgm != 0ull) {
                        lk->locked_mv_pgm = g_rt_walker.best_cluster.mv_src_pgm;
                    }
                }
                g_split_stage.splice_cl = g_rt_walker.best_cluster;
                do_splice               = 1;
                lk->miss_streak         = 0u;
                } else {
                uint32_t eff_wc = (g_rt_walker.words_walked > word_count)
                                      ? g_rt_walker.words_walked
                                      : word_count;
                uint32_t min_wc = (lk->locked_min_wc >= OPTI_PROBE_LARGE_WC_MIN)
                                      ? lk->locked_min_wc
                                      : OPTI_PROBE_LARGE_WC_MIN;
                if (eff_wc >= min_wc) {
                    lk->miss_streak++;
                    if (lk->miss_streak >= OPTI_PROBE_UNLOCK_MISS_MAX) {
                        /* Menu / resolution change: fail closed & unlock cleanly to re-discover */
                        opti_probe_unlock_splice_lock(lk);
                    }
                }
                }
            }
        }
    }
    opti_mem_vma_epoch_end();

    __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);

    if (do_splice) {
        return opti_probe_try_splice_cluster(&g_split_stage.splice_cl, plan_out, max_split_segs);
    }
    return 0;
}

/*
 * Shared lock-free, zero-alloc PM4 analyzer called from:
 *   - SubmitDcb / SubmitMultiDcbs (queue_kind = OPTI_SPLICE_QUEUE_DCB)
 *   - SubmitAcb / SubmitMultiAcbs (queue_kind = OPTI_SPLICE_QUEUE_ACB, STRICTLY READ-ONLY!)
 *   - AGC SetFlip DCB fallback    (is_flip_fallback = 1, STRICTLY READ-ONLY!)
 * Returns: 1 = analyzed (safe_wc > 0), 0 = seqlock busy, -1 = invalid args, -2 = words unreadable.
 */
static int opti_probe_analyze_words_rt(const uint32_t     *words,
                                       uint32_t            word_count,
                                       uint64_t            sample_seq,
                                       uint32_t            armed,
                                       int                 is_flip_fallback,
                                       uint8_t             queue_kind,
                                       uint32_t            walk_word_cap,
                                       uint32_t           *words_used_out,
                                       OptiProbeSplitPlan *plan_out,
                                       uint32_t            max_split_segs) {
    uint32_t             s;
    uint32_t             walk_budget_words;
    uint32_t             walk_wc;
    size_t               rbytes;
    uint32_t             safe_wc;
    int                  do_log         = 0;
    int                  do_splice      = 0;
    const uint32_t       qidx           = (queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) ? 1u : 0u;

    if (words_used_out) {
        *words_used_out = 0u;
    }
    if (plan_out) {
        memset(plan_out, 0, sizeof(*plan_out));
    }
    if (!words || word_count == 0u || word_count > (1u << 20) ||
        (((uintptr_t)words & 3u) != 0u) ||
        !opti_mem_is_plausible_addr((uint64_t)(uintptr_t)words)) {
        return -1;
    }

    s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
    if ((s & 1u) != 0u ||
        !__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return 0;
    }

    opti_mem_vma_epoch_begin();
    if (armed != 0u) {
        walk_budget_words = OPTI_PROBE_LIVE_WALK_WORDS_MAX;
        walk_wc           = word_count > OPTI_PROBE_LIVE_WALK_CAP ? OPTI_PROBE_LIVE_WALK_CAP : word_count;
    } else {
        walk_budget_words = (walk_word_cap > 0u && walk_word_cap < OPTI_PROBE_BG_WALK_WORDS_MAX)
                                ? walk_word_cap
                                : OPTI_PROBE_BG_WALK_WORDS_MAX;
        walk_wc           = word_count > walk_budget_words ? walk_budget_words : word_count;
    }
    rbytes  = opti_mem_readable_span((uint64_t)(uintptr_t)words,
                                     (size_t)walk_wc * sizeof(uint32_t));
    safe_wc = (uint32_t)(rbytes / sizeof(uint32_t));

    __atomic_thread_fence(__ATOMIC_RELEASE);

    if (safe_wc > 0u) {
        uint32_t copy_n = safe_wc > OPTI_PROBE_LIVE_PM4_CAP ? OPTI_PROBE_LIVE_PM4_CAP : safe_wc;
        uint32_t dw     = __atomic_load_n(&g_probe_state.disp_w, __ATOMIC_RELAXED);
        uint32_t dh     = __atomic_load_n(&g_probe_state.disp_h, __ATOMIC_RELAXED);
        uint32_t m_cnt  = 0u;
        uint32_t score  = 0u;
        uint32_t multi_use_bonus = 0u;
        uint32_t hdr_bonus       = 0u;
        uint32_t lf_walk         = __atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED);
        uint8_t  loc_win         = (!is_flip_fallback &&
                                    sample_seq >= 2200u &&
                                    (lf_walk & (1u << 27)) == 0u &&
                                    __atomic_load_n(&g_probe_live.splice_strict_armed, __ATOMIC_RELAXED) == 0u)
                                       ? 1u
                                       : 0u;
        uint32_t ci;

        /* Save bounded raw PM4 snapshot for /api/probe re-analysis */
        g_probe_live.snap.frames_observed = sample_seq;
        g_probe_live.snap.adapter_kind    = (uint8_t)OPTI_ADAPTER_PROBE;
        memcpy(g_probe_live.snap.pm4_words, words, (size_t)copy_n * sizeof(uint32_t));
        g_probe_live.snap.pm4_word_count  = copy_n;
        g_probe_live.snap.valid           = 1u;

        /* Bounded PM4 + dispatch-time 4096 B UE5 descriptor walk (tight !armed live budget!) */
        memset(&g_rt_res, 0, sizeof(g_rt_res));
        memset(&g_rt_walker, 0, sizeof(g_rt_walker));
        g_rt_walker.out             = &g_rt_res;
        g_rt_walker.display_w       = dw ? dw : 3840u;
        g_rt_walker.display_h       = dh ? dh : 2160u;
        g_rt_walker.max_table_reads = (armed != 0u) ? OPTI_PROBE_LIVE_TBL_BUDGET : OPTI_PROBE_BG_TBL_BUDGET;
        g_rt_walker.max_ib_hops     = (armed != 0u) ? OPTI_PROBE_LIVE_IB_BUDGET : OPTI_PROBE_BG_IB_BUDGET;
        g_rt_walker.max_walk_words  = walk_budget_words;
        g_rt_walker.max_depth       = OPTI_PROBE_LIVE_MAX_DEPTH;
        g_rt_walker.queue_kind      = queue_kind;
        g_rt_walker.root_truncated  = (safe_wc < word_count) ? 1u : 0u;
        g_rt_walker.bg_discovery    = (armed == 0u) ? 1u : 0u;
        g_rt_walker.record_census   = (qidx == 0u &&
                                       sample_seq >= 2200u &&
                                       (lf_walk & (1u << 25)) == 0u)
                                          ? 1u
                                          : 0u;
        g_rt_walker.record_locator  = loc_win;
        g_rt_res.status             = (uint32_t)OPTI_PROBE_CAPTURING;
        g_rt_res.total_submits      = (sample_seq > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)sample_seq;

        opti_probe_walk_pm4(&g_rt_walker, words, (size_t)safe_wc, 0, 0u);
        if (words_used_out) {
            *words_used_out = g_rt_walker.words_walked;
        }
        g_rt_walker.seen_dirty_full = 1u;
        if (g_rt_walker.record_locator) {
            if (qidx == 0u && g_rt_walker.saw_sub4k_hdr && g_probe_live.gp_loc_sub4k_start == 0u) {
                /* Menu-to-gameplay auto-reset: wipe menu/loading contamination before merging gameplay! */
                memset(&g_probe_live.gp_loc, 0, sizeof(g_probe_live.gp_loc));
                g_probe_live.gp_loc_sub4k_start = sample_seq;
            }
            opti_probe_gp_loc_merge(&g_probe_live.gp_loc, &g_rt_walker.gp_loc,
                                    qidx,
                                    g_rt_walker.ib_hops_done,
                                    g_rt_res.truncated);
        }
        if (g_rt_walker.record_census) {
            uint32_t cidx;
            for (cidx = 0u; cidx < 4u; ++cidx) {
                if (g_rt_walker.census_hdr[cidx].valid) {
                    const OptiProbeCensusHdr *ch = &g_rt_walker.census_hdr[cidx];
                    opti_probe_census_add_hdr(g_probe_live.census_hdr,
                                              ch->gx, ch->gy, ch->gz, ch->n_hdr,
                                              ch->min_w, ch->min_h, ch->max_w, ch->max_h,
                                              ch->has_d, ch->has_m, ch->hits);
                }
            }
            for (cidx = 0u; cidx < 2u; ++cidx) {
                if (g_rt_walker.census_cl[cidx].valid) {
                    const OptiProbeCensusCl *cc = &g_rt_walker.census_cl[cidx];
                    opti_probe_census_add_cl(g_probe_live.census_cl,
                                             cc->gx, cc->gy,
                                             cc->col_w, cc->col_h, cc->col_fmt,
                                             cc->out_w, cc->out_h, cc->out_fmt,
                                             cc->hits);
                }
            }
        }
        opti_probe_sort_candidates(&g_rt_res, g_rt_walker.cand_gx, g_rt_walker.cand_gy);
        opti_probe_infer_dimensions(&g_rt_res);
        g_rt_res.status = (uint32_t)OPTI_PROBE_DONE;

        memset(&g_rt_diag_tmp, 0, sizeof(g_rt_diag_tmp));
        opti_probe_build_role_diag(&g_rt_res,
                                   &g_rt_walker.best_cluster,
                                   g_rt_walker.cand_gx,
                                   g_rt_walker.cand_gy,
                                   (uint16_t)(g_rt_walker.best_cluster_gx > 65535u
                                                  ? 65535u
                                                  : g_rt_walker.best_cluster_gx),
                                   g_rt_walker.best_cluster_gy,
                                   &g_rt_diag_tmp,
                                   &m_cnt);

        for (ci = 0u; ci < g_rt_res.candidate_count && ci < OPTI_PROBE_MAX_CANDIDATES; ++ci) {
            const OptiProbeCandidate *c = &g_rt_res.candidates[ci];
            if (c->use_count >= 2u && c->confidence >= 0.75f) {
                multi_use_bonus += 25u;
            }
            if (opti_fmt_is_true_hdr(c->data_format) && c->confidence >= 0.75f &&
                (c->inferred_role == (uint8_t)OPTI_ROLE_COLOR ||
                 c->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT)) {
                hdr_bonus += 250u;
            }
        }
        if (hdr_bonus > 500u) {
            hdr_bonus = 500u;
        }
        if (multi_use_bonus > 200u) {
            multi_use_bonus = 200u;
        }

        {
            uint32_t eff_wc = (g_rt_walker.words_walked > word_count)
                                  ? g_rt_walker.words_walked
                                  : word_count;
            uint32_t cl_pts = 0u;
            uint32_t hi;
            if (g_rt_walker.clusters_found > 0u) {
                uint32_t extra = g_rt_walker.clusters_found - 1u;
                cl_pts = 10000u + (extra > 3u ? 300u : extra * 100u);
            }
            score = cl_pts +
                    (g_rt_walker.best_cluster.hdr_col_out ? 20000u : 0u) +
                    ((qidx == 0u && (g_rt_walker.clusters_found > 0u || m_cnt > 0u)) ? 5000u : 0u) +
                    m_cnt * 300u +
                    hdr_bonus +
                    multi_use_bonus +
                    (g_rt_res.total_dispatches > 200u ? 200u : g_rt_res.total_dispatches) +
                    g_rt_res.candidate_count;

            if (eff_wc > __atomic_load_n(&g_probe_live.queue_max_wc[qidx], __ATOMIC_RELAXED)) {
                __atomic_store_n(&g_probe_live.queue_max_wc[qidx], eff_wc, __ATOMIC_RELAXED);
            }
            (void)__atomic_fetch_add(&g_probe_live.queue_dispatches[qidx],
                                     (uint64_t)g_rt_res.total_dispatches, __ATOMIC_RELAXED);
            /* Count IB-chained small-root gameplay submits (words_walked >= 256) as large! */
            if (word_count < OPTI_PROBE_LARGE_WC_MIN && eff_wc >= OPTI_PROBE_LARGE_WC_MIN) {
                if (qidx == 1u) {
                    (void)__atomic_fetch_add(&g_probe_live.large_acb_submits, 1u, __ATOMIC_RELAXED);
                } else {
                    (void)__atomic_fetch_add(&g_probe_live.large_dcb_submits, 1u, __ATOMIC_RELAXED);
                }
            }

            if (g_rt_res.total_tables > g_probe_live.q_max_tables[qidx]) {
                g_probe_live.q_max_tables[qidx] = g_rt_res.total_tables;
            }
            if (g_rt_res.truncated) {
                g_probe_live.q_any_truncated[qidx] = 1u;
            }

            /* Latch gameplay_seen once real 3D compute/HDR/DRS starts (NEVER on empty boot/clear DCBs!) */
            if (!g_probe_live.gameplay_seen) {
                int hit_gp = ((eff_wc >= 1024u &&
                               g_rt_res.total_dispatches >= 16u &&
                               g_rt_res.total_tables >= 4u) ||
                              g_rt_walker.hdr_disp[0].valid ||
                              g_rt_walker.hdr_disp[1].valid)
                                 ? 1
                                 : 0;
                if (!hit_gp) {
                    for (ci = 0u; ci < g_rt_res.candidate_count && ci < OPTI_PROBE_MAX_CANDIDATES; ++ci) {
                        const OptiProbeCandidate *c = &g_rt_res.candidates[ci];
                        if (c->width != c->height &&
                            c->width <= 4096u && c->height <= 2160u &&
                            opti_aspect_matches_display(c->width, c->height,
                                                        g_rt_walker.display_w, g_rt_walker.display_h) &&
                            ((opti_fmt_is_true_hdr(c->data_format) && c->width >= 960u && c->height >= 540u) ||
                             (c->width > 1920u && c->width < 3840u && c->height > 1080u && c->height < 2160u))) {
                            hit_gp = 1;
                            break;
                        }
                    }
                }
                if (hit_gp) {
                    g_probe_live.gameplay_seen = 1u;
                }
            }

            if (qidx == 0u) {
                for (hi = 0u; hi < 2u; ++hi) {
                    if (g_rt_walker.hdr_disp[hi].valid &&
                        g_rt_walker.hdr_disp[hi].score > g_probe_live.hdr_disp[hi].score) {
                        g_probe_live.hdr_disp[hi] = g_rt_walker.hdr_disp[hi];
                    }
                }
                opti_probe_merge_cs_diag(&g_probe_live.dcb_cs_diag, &g_rt_walker.cs_diag);
            }

            if (g_probe_live.gameplay_seen) {
                g_probe_live.gp_submits_seen[qidx]++;
                for (hi = 0u; hi < 2u; ++hi) {
                    if (g_rt_walker.hdr_disp[hi].valid &&
                        g_rt_walker.hdr_disp[hi].score > g_probe_live.gp_hdr_disp[qidx][hi].score) {
                        g_probe_live.gp_hdr_disp[qidx][hi] = g_rt_walker.hdr_disp[hi];
                    }
                }
                opti_probe_merge_cs_diag(&g_probe_live.gp_cs_diag[qidx], &g_rt_walker.cs_diag);
            }
        }

        {
            int cl_disp_out_ok = 0;
            if (g_rt_walker.best_cluster.valid) {
                const OptiProbeClusterInfo *bcl = &g_rt_walker.best_cluster;
                uint32_t cl_rw = 0u, cl_rh = 0u, cl_ow = 0u, cl_oh = 0u;
                opti_probe_active_rect(bcl->gx, bcl->gy,
                                       bcl->role[3].width, bcl->role[3].height,
                                       &cl_ow, &cl_oh);
                if (bcl->role[0].width == bcl->role[3].width &&
                    bcl->role[0].height == bcl->role[3].height) {
                    opti_probe_active_rect(bcl->gx, bcl->gy,
                                           bcl->role[0].width, bcl->role[0].height,
                                           &cl_rw, &cl_rh);
                } else {
                    cl_rw = bcl->role[0].width;
                    cl_rh = bcl->role[0].height;
                }
                cl_disp_out_ok = opti_probe_cluster_output_ok(bcl, cl_rw, cl_rh, cl_ow, cl_oh,
                                                              g_rt_walker.display_w,
                                                              g_rt_walker.display_h);
            }

            g_probe_live.dcb_diag.submits_seen     = sample_seq;
            g_probe_live.dcb_diag.dispatches_seen += (uint64_t)g_rt_res.total_dispatches;
            g_probe_live.dcb_diag.clusters_found  += g_rt_walker.clusters_found;
            g_probe_live.queue_clusters[qidx]     += g_rt_walker.clusters_found;
            if (qidx == 0u && g_rt_walker.clusters_found > 0u &&
                g_rt_walker.best_cluster.hdr_col_out != 0u && cl_disp_out_ok) {
                g_probe_live.dcb_hdr_clusters++;
                __atomic_fetch_add(&g_probe_live.qualified_samples, 1u, __ATOMIC_RELEASE);
            }

            if (g_rt_walker.top_disp.valid &&
                g_rt_walker.top_disp.score > g_probe_live.top_disp[qidx].score) {
                g_probe_live.top_disp[qidx] = g_rt_walker.top_disp;
            }

            /* Strict '>' prevents 1-use 0x32 menu/tonemap passes from clobbering HDR gameplay */
            if (!g_probe_live.best_dcb_valid ||
                score > g_probe_live.dcb_diag.best_score ||
                (armed != 0u && score > 0u && score >= g_probe_live.dcb_diag.best_score &&
                 g_rt_res.candidate_count > 0u)) {
                g_probe_live.dcb_diag.best_score         = score;
                g_probe_live.dcb_diag.missing_cand_count = g_rt_diag_tmp.missing_cand_count;
                memcpy(g_probe_live.dcb_diag.matched_roles_summary,
                       g_rt_diag_tmp.matched_roles_summary,
                       sizeof(g_probe_live.dcb_diag.matched_roles_summary));
                memcpy(g_probe_live.dcb_diag.missing_roles_summary,
                       g_rt_diag_tmp.missing_roles_summary,
                       sizeof(g_probe_live.dcb_diag.missing_roles_summary));
                memcpy(g_probe_live.dcb_diag.top_missing_candidates,
                       g_rt_diag_tmp.top_missing_candidates,
                       sizeof(g_probe_live.dcb_diag.top_missing_candidates));
                if (g_rt_walker.best_cluster.valid) {
                    g_probe_live.dcb_diag.best_cluster = g_rt_walker.best_cluster;
                }
                g_probe_live.best_dcb_res   = g_rt_res;
                g_probe_live.best_dcb_valid = 1u;
            } else if (g_rt_walker.best_cluster.valid && !g_probe_live.dcb_diag.best_cluster.valid) {
                g_probe_live.dcb_diag.best_cluster = g_rt_walker.best_cluster;
            }

            /*
             * Zero-INI DCB-ONLY UE5 TSR Auto-Splice Lock (STRICTLY NEVER ACB OR FLIP FALLBACK!):
             * Ping-pong-proof 4-site streak table requires 3 hits on any display-res DCB HDR TSR
             * cluster (call_depth <= 1, writable) before promoting to live per-frame splice.
             */
            if (!is_flip_fallback && queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB) {
                uint32_t       rw       = 0u;
                uint32_t       rh       = 0u;
                uint32_t       ow       = 0u;
                uint32_t       oh       = 0u;
                const uint32_t est_segs =
                    g_rt_walker.best_cluster.split.valid
                        ? opti_probe_count_split_site_segs(&g_rt_walker.best_cluster.split, (1u << 20))
                        : 0u;
                if (opti_probe_cluster_can_splice_dcb(&g_rt_walker.best_cluster, &rw, &rh, &ow, &oh) &&
                    max_split_segs > 0u && est_segs > 0u && est_segs <= max_split_segs) {
                    OptiProbeSpliceLock *lk           = &g_probe_live.splice_lock;
                    uint8_t              is_strict_up = (rw < ow && rh < oh) ? 1u : 0u;
                    int                  same_locked  = (lk->armed_live &&
                                                         lk->locked_gx == g_rt_walker.best_cluster.gx &&
                                                         lk->locked_gy == g_rt_walker.best_cluster.gy &&
                                                         (!lk->locked_strict_upscale || is_strict_up));
                    __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
                    if (g_probe_state.pbz_base && !lk->armed_live) {
                        __atomic_store_n(&g_probe_state.pbz_array_rejected, 0u, __ATOMIC_RELAXED);
                    }
                    if (same_locked) {
                        uint8_t  was_strict = lk->locked_strict_upscale;
                        uint8_t  prev_inh   = lk->locked_inh_mask;
                        uint32_t eff_wc_hit = (g_rt_walker.words_walked > word_count)
                                                  ? g_rt_walker.words_walked
                                                  : word_count;
                        lk->locked_inh_mask = g_rt_walker.best_cluster.inherited_mask;
                        lk->locked_dep_gx   = g_rt_walker.best_cluster.dep_src_gx;
                        lk->locked_dep_gy   = g_rt_walker.best_cluster.dep_src_gy;
                        lk->locked_dep_pgm  = g_rt_walker.best_cluster.dep_src_pgm;
                        lk->locked_mv_gx    = g_rt_walker.best_cluster.mv_src_gx;
                        lk->locked_mv_gy    = g_rt_walker.best_cluster.mv_src_gy;
                        lk->locked_mv_pgm   = g_rt_walker.best_cluster.mv_src_pgm;
                        lk->locked_min_wc   = opti_probe_clamp_min_wc(eff_wc_hit);
                        if (!was_strict && is_strict_up) {
                            OptiSharedState *shm_upg = (OptiSharedState *)__atomic_load_n(
                                &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                            lk->locked_strict_upscale = 1u;
                            opti_probe_lock_reset_pgms(lk, g_rt_walker.best_cluster.cs_pgm);
                            __atomic_store_n(&g_probe_live.splice_strict_armed, 1u, __ATOMIC_RELEASE);
                            if (shm_upg) {
                                opti_probe_log_ue5_splice_armed(shm_upg,
                                                                g_rt_walker.best_cluster.gx,
                                                                g_rt_walker.best_cluster.gy,
                                                                rw, rh, ow, oh,
                                                                g_rt_walker.best_cluster.role[2].fmt,
                                                                g_rt_walker.best_cluster.call_depth,
                                                                g_rt_walker.best_cluster.inherited_mask,
                                                                (1u << 26));
                            }
                        } else if (g_rt_walker.best_cluster.inherited_mask != prev_inh) {
                            /* inh_mask transitioned (e.g. inh=1 -> inh=0): reset & sync cs_pgms! */
                            opti_probe_lock_reset_pgms(lk, g_rt_walker.best_cluster.cs_pgm);
                        } else {
                            opti_probe_lock_add_pgm(lk, g_rt_walker.best_cluster.cs_pgm);
                        }
                        lk->miss_streak = 0u;
                        __atomic_store_n(&g_probe_live.splice_armed, 1u, __ATOMIC_RELEASE);
                        __atomic_store_n(&g_probe_live.splice_strict_armed,
                                         lk->locked_strict_upscale ? 1u : 0u,
                                         __ATOMIC_RELEASE);
                        if (plan_out != NULL) {
                            g_split_stage.splice_cl = g_rt_walker.best_cluster;
                            do_splice               = 1;
                        }
                    } else if (!lk->armed_live || (is_strict_up &&
                               (!lk->locked_strict_upscale ||
                                (lk->last_ow && lk->last_ow <= g_rt_walker.display_w / 2u &&
                                 ow > lk->last_ow && oh > lk->last_oh)))) {
                        uint32_t si;
                        int      match_i = -1;
                        int      empty_i = -1;
                        int      evict_i = -1;
                        for (si = 0u; si < OPTI_PROBE_LOCK_SITES; ++si) {
                            if (lk->sites[si].valid) {
                                if (lk->sites[si].gx == g_rt_walker.best_cluster.gx &&
                                    lk->sites[si].gy == g_rt_walker.best_cluster.gy &&
                                    lk->sites[si].is_strict_up == is_strict_up) {
                                    match_i = (int)si;
                                    break;
                                }
                                /* NEVER let a non-strict dual-4K site evict an active strict-upscale site! */
                                if (!is_strict_up && lk->sites[si].is_strict_up) {
                                    continue;
                                }
                                if (evict_i < 0 ||
                                    (!lk->sites[si].is_strict_up && lk->sites[evict_i].is_strict_up) ||
                                    (lk->sites[si].is_strict_up == lk->sites[evict_i].is_strict_up &&
                                     (lk->sites[si].ow < lk->sites[evict_i].ow ||
                                      (lk->sites[si].ow == lk->sites[evict_i].ow &&
                                       lk->sites[si].streak < lk->sites[evict_i].streak)))) {
                                    evict_i = (int)si;
                                }
                            } else if (empty_i < 0) {
                                empty_i = (int)si;
                            }
                        }
                        if (match_i >= 0 || empty_i >= 0 || evict_i >= 0) {
                            uint32_t dst_i = (match_i >= 0)
                                                 ? (uint32_t)match_i
                                                 : ((empty_i >= 0) ? (uint32_t)empty_i : (uint32_t)evict_i);
                            OptiProbeLockSite *st = &lk->sites[dst_i];
                            uint32_t streak_req   = OPTI_PROBE_LOCK_STREAK_REQ;
                            if (match_i >= 0) {
                                st->streak++;
                            } else {
                                st->streak = 1u;
                            }
                            st->valid        = 1u;
                            st->is_strict_up = is_strict_up;
                            st->gx           = g_rt_walker.best_cluster.gx;
                            st->gy           = g_rt_walker.best_cluster.gy;
                            st->ow           = ow;
                            st->oh           = oh;
                            st->miss_streak  = 0u;
                            st->inh_mask     = g_rt_walker.best_cluster.inherited_mask;
                            st->dep_src_gx   = g_rt_walker.best_cluster.dep_src_gx;
                            st->dep_src_gy   = g_rt_walker.best_cluster.dep_src_gy;
                            st->dep_src_pgm  = g_rt_walker.best_cluster.dep_src_pgm;
                            st->mv_src_gx    = g_rt_walker.best_cluster.mv_src_gx;
                            st->mv_src_gy    = g_rt_walker.best_cluster.mv_src_gy;
                            st->mv_src_pgm   = g_rt_walker.best_cluster.mv_src_pgm;
                            st->cs_pgm       = g_rt_walker.best_cluster.cs_pgm;

                            /* Prefer strict-upscale lock during discovery: delay non-strict fallback to 6 hits
                             * whenever an active strict-upscale site has miss_streak < 16! */
                            if (!is_strict_up) {
                                uint32_t k;
                                for (k = 0u; k < OPTI_PROBE_LOCK_SITES; ++k) {
                                    if (lk->sites[k].valid && lk->sites[k].is_strict_up &&
                                        lk->sites[k].miss_streak < 16u) {
                                        streak_req = 6u;
                                        break;
                                    }
                                }
                            }

                            if (!lk->armed_live && st->streak < streak_req) {
                                __atomic_store_n(&g_probe_live.splice_confirming, 1u, __ATOMIC_RELEASE);
                                if ((st->streak == 1u || st->streak == 2u) &&
                                    (__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 24)) == 0u) {
                                    OptiSharedState *shm_prog = (OptiSharedState *)__atomic_load_n(
                                        &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                                    if (shm_prog) {
                                        opti_probe_log_splice_prog(shm_prog,
                                                                   st->gx, st->gy,
                                                                   rw, rh, ow, oh,
                                                                   st->streak, st->inh_mask);
                                    }
                                }
                            }
                            if (st->streak >= streak_req) {
                                OptiSharedState *shm_arm = (OptiSharedState *)__atomic_load_n(
                                    &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                                uint32_t arm_bit    = lk->armed_live ? (1u << 26) : 256u;
                                uint32_t eff_wc_arm = (g_rt_walker.words_walked > word_count)
                                                          ? g_rt_walker.words_walked
                                                          : word_count;
                                lk->locked_gx             = st->gx;
                                lk->locked_gy             = st->gy;
                                lk->locked_inh_mask       = st->inh_mask;
                                lk->locked_dep_gx         = st->dep_src_gx;
                                lk->locked_dep_gy         = st->dep_src_gy;
                                lk->locked_dep_pgm        = st->dep_src_pgm;
                                lk->locked_mv_gx          = st->mv_src_gx;
                                lk->locked_mv_gy          = st->mv_src_gy;
                                lk->locked_mv_pgm         = st->mv_src_pgm;
                                lk->locked_min_wc         = opti_probe_clamp_min_wc(eff_wc_arm);
                                opti_probe_lock_reset_pgms(lk, st->cs_pgm);
                                lk->locked_strict_upscale = is_strict_up;
                                lk->streak                = st->streak;
                                lk->armed_live            = 1u;
                                lk->miss_streak           = 0u;
                                memset(lk->sites, 0, sizeof(lk->sites));
                                __atomic_store_n(&g_probe_live.splice_armed, 1u, __ATOMIC_RELEASE);
                                __atomic_store_n(&g_probe_live.splice_strict_armed,
                                                 is_strict_up ? 1u : 0u,
                                                 __ATOMIC_RELEASE);
                                __atomic_store_n(&g_probe_live.splice_confirming, 0u, __ATOMIC_RELEASE);
                                if (shm_arm) {
                                    opti_probe_log_ue5_splice_armed(shm_arm,
                                                                    g_rt_walker.best_cluster.gx,
                                                                    g_rt_walker.best_cluster.gy,
                                                                    rw, rh, ow, oh,
                                                                    g_rt_walker.best_cluster.role[2].fmt,
                                                                    g_rt_walker.best_cluster.call_depth,
                                                                    g_rt_walker.best_cluster.inherited_mask,
                                                                    arm_bit);
                                }
                                if (plan_out != NULL) {
                                    g_split_stage.splice_cl = g_rt_walker.best_cluster;
                                    do_splice               = 1;
                                }
                            }
                        }
                    }
                } else {
                    uint32_t eff_wc = (g_rt_walker.words_walked > word_count)
                                          ? g_rt_walker.words_walked
                                          : word_count;
                    if (g_rt_walker.best_cluster.valid &&
                        g_rt_walker.best_cluster.hdr_col_out != 0u &&
                        cl_disp_out_ok &&
                        (__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 23)) == 0u) {
                        OptiSharedState *shm_rej = (OptiSharedState *)__atomic_load_n(
                            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                        if (shm_rej) {
                            opti_probe_log_splice_rej(shm_rej, &g_rt_walker.best_cluster,
                                                      est_segs, max_split_segs);
                        }
                    }
                    if (!g_probe_live.splice_lock.armed_live) {
                        if (armed == 0u) {
                            uint32_t dm = __atomic_load_n(&g_probe_live.discovery_misses, __ATOMIC_RELAXED);
                            if (cl_disp_out_ok) {
                                opti_probe_note_pbz_array(&g_rt_walker.best_cluster);
                            }
                            if (dm < 0x7FFFFFFFu) {
                                __atomic_store_n(&g_probe_live.discovery_misses, dm + 1u, __ATOMIC_RELEASE);
                            }
                        }
                        if (eff_wc >= OPTI_PROBE_LARGE_WC_MIN) {
                            /* Tolerate sibling non-TSR large DCBs in multi-DCB UE5 frames; expire per site */
                            uint32_t si;
                            int      any_site = 0;
                            for (si = 0u; si < OPTI_PROBE_LOCK_SITES; ++si) {
                                if (g_probe_live.splice_lock.sites[si].valid) {
                                    g_probe_live.splice_lock.sites[si].miss_streak++;
                                    if (g_probe_live.splice_lock.sites[si].miss_streak >= OPTI_PROBE_DISCOVERY_MISS_MAX) {
                                        memset(&g_probe_live.splice_lock.sites[si], 0,
                                               sizeof(g_probe_live.splice_lock.sites[si]));
                                    } else {
                                        any_site = 1;
                                    }
                                }
                            }
                            if (!any_site) {
                                __atomic_store_n(&g_probe_live.splice_confirming, 0u, __ATOMIC_RELEASE);
                            }
                        }
                    } else {
                        OptiProbeSpliceLock *lk     = &g_probe_live.splice_lock;
                        uint32_t             min_wc = (lk->locked_min_wc >= OPTI_PROBE_LARGE_WC_MIN)
                                                          ? lk->locked_min_wc
                                                          : OPTI_PROBE_LARGE_WC_MIN;
                        if (eff_wc >= min_wc) {
                            lk->miss_streak++;
                            if (lk->miss_streak >= OPTI_PROBE_UNLOCK_MISS_MAX) {
                                opti_probe_unlock_splice_lock(lk);
                            }
                        }
                    }
                }
            }

            /* Non-blocking single-CAS publish to OptiAutoDiag (defer to worker if contended) */
            {
                OptiSharedState *shm = (OptiSharedState *)__atomic_load_n(
                    &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                if (shm && opti_probe_publish_dcb_to_shm(shm, &g_probe_live.dcb_diag, 1)) {
                    __atomic_store_n(&g_probe_live.diag_dirty, 0u, __ATOMIC_RELEASE);
                } else {
                    __atomic_store_n(&g_probe_live.diag_dirty, 1u, __ATOMIC_RELEASE);
                }

                /* Emit crisp [autodetect] summary + decoupled DCB/ACB/HDR cluster, top_disp, and qstats logs */
                if (shm) {
                    uint32_t lf             = __atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED);
                    int      do_cluster_log = 0;
                    uint64_t q_large        = (qidx == 0u)
                                                  ? __atomic_load_n(&g_probe_live.large_dcb_submits, __ATOMIC_RELAXED)
                                                  : __atomic_load_n(&g_probe_live.large_acb_submits, __ATOMIC_RELAXED);
                    uint64_t q_submits      = (qidx == 0u)
                                                  ? __atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_RELAXED)
                                                  : __atomic_load_n(&g_probe_live.acb_submits_seen, __ATOMIC_RELAXED);
                    uint32_t q_cl_bit       = (qidx == 0u) ? 2u : 512u;
                    uint32_t q_hdr_bit      = (qidx == 0u) ? 1024u : 4096u;
                    uint32_t td_bit         = (qidx == 0u) ? 64u : 128u;
                    int      has_this_cl    = (g_rt_walker.clusters_found > 0u && g_rt_walker.best_cluster.valid);
                    int      is_hdr_cl      = (has_this_cl && g_rt_walker.best_cluster.hdr_col_out != 0u &&
                                               (qidx != 0u || cl_disp_out_ok));

                if (has_this_cl && (((lf & q_cl_bit) == 0u) || (is_hdr_cl && (lf & q_hdr_bit) == 0u))) {
                    uint32_t want = q_cl_bit | (is_hdr_cl ? q_hdr_bit : 0u) | 1u;
                    uint32_t prev = __atomic_fetch_or(&g_probe_live.log_flags, want, __ATOMIC_ACQ_REL);
                    if (((prev & q_cl_bit) == 0u) || (is_hdr_cl && (prev & q_hdr_bit) == 0u)) {
                        do_cluster_log = 1;
                        do_log         = 1;
                    }
                } else if ((sample_seq == 8u ||
                            (sample_seq == 1u && g_probe_live.dcb_diag.missing_cand_count > 0u)) &&
                           (lf & 1u) == 0u) {
                    if ((__atomic_fetch_or(&g_probe_live.log_flags, 1u, __ATOMIC_ACQ_REL) & 1u) == 0u) {
                        do_log = 1;
                    }
                }
                if (do_log) {
                    opti_probe_log_dcb_summary(shm, &g_probe_live.dcb_diag,
                                               is_flip_fallback, word_count);
                }
                if (do_cluster_log) {
                    opti_probe_log_cluster_win(shm, &g_rt_walker.best_cluster);
                }
                if (((qidx == 0u) ? (g_probe_live.dcb_hdr_clusters == 0u)
                                  : (g_probe_live.queue_clusters[1] == 0u)) &&
                    (q_large >= 8u || q_submits >= 64u) &&
                    g_probe_live.top_disp[qidx].valid &&
                    (lf & td_bit) == 0u) {
                    if ((__atomic_fetch_or(&g_probe_live.log_flags, td_bit, __ATOMIC_ACQ_REL) & td_bit) == 0u) {
                        opti_probe_log_top_disp(shm, &g_probe_live.top_disp[qidx]);
                    }
                }
                if (sample_seq >= 128u && (lf & 2048u) == 0u) {
                    if ((__atomic_fetch_or(&g_probe_live.log_flags, 2048u, __ATOMIC_ACQ_REL) & 2048u) == 0u) {
                        opti_probe_log_qstats(shm);
                    }
                }
                if (qidx == 0u &&
                    g_probe_live.dcb_hdr_clusters == 0u &&
                    __atomic_load_n(&g_probe_live.queue_dispatches[0], __ATOMIC_RELAXED) >= 64u) {
                    if ((lf & 8192u) == 0u) {
                        uint32_t want_h = 8192u | (g_probe_live.hdr_disp[0].valid ? 16384u : 0u);
                        if ((__atomic_fetch_or(&g_probe_live.log_flags, want_h, __ATOMIC_ACQ_REL) & 8192u) == 0u) {
                            if (g_probe_live.hdr_disp[0].valid) {
                                opti_probe_log_hdr_disp(shm, &g_probe_live.hdr_disp[0]);
                                if (g_probe_live.hdr_disp[1].valid &&
                                    (g_probe_live.hdr_disp[1].gx != g_probe_live.hdr_disp[0].gx ||
                                     g_probe_live.hdr_disp[1].gy != g_probe_live.hdr_disp[0].gy)) {
                                    opti_probe_log_hdr_disp(shm, &g_probe_live.hdr_disp[1]);
                                }
                            } else if (g_probe_live.hdr_disp[1].valid) {
                                opti_probe_log_hdr_disp(shm, &g_probe_live.hdr_disp[1]);
                            } else {
                                opti_probe_log_hdr_disp_none(shm,
                                                             g_probe_live.q_max_tables[0],
                                                             g_probe_live.q_any_truncated[0]);
                            }
                        }
                    } else if ((lf & 16384u) == 0u && g_probe_live.hdr_disp[0].valid) {
                        if ((__atomic_fetch_or(&g_probe_live.log_flags, 16384u, __ATOMIC_ACQ_REL) & 16384u) == 0u) {
                            opti_probe_log_hdr_disp(shm, &g_probe_live.hdr_disp[0]);
                        }
                    }
                    if ((lf & 32768u) == 0u) {
                        if ((__atomic_fetch_or(&g_probe_live.log_flags, 32768u, __ATOMIC_ACQ_REL) & 32768u) == 0u) {
                            opti_probe_log_cs_diag(shm, &g_probe_live.dcb_cs_diag);
                        }
                    }
                }
                /* Clean gameplay-only re-trigger burst (B16..B22, independent of menu burn!) */
                if (g_probe_live.gameplay_seen && g_probe_live.dcb_hdr_clusters == 0u) {
                    const char *qstr        = (qidx == 1u) ? "ACB" : "DCB";
                    uint32_t    gp_bit      = (qidx == 0u) ? (1u << 16) : (1u << 18);
                    uint32_t    gp_up_bit   = (qidx == 0u) ? (1u << 17) : (1u << 19);
                    uint32_t    gp_tot_disp = g_probe_live.gp_cs_diag[qidx].cnt_dir +
                                              g_probe_live.gp_cs_diag[qidx].cnt_ind;
                    if ((g_probe_live.gp_submits_seen[qidx] >= 12u && gp_tot_disp >= 32u) ||
                        gp_tot_disp >= 128u) {
                        if ((lf & gp_bit) == 0u) {
                            uint32_t want_gp = gp_bit |
                                               (g_probe_live.gp_hdr_disp[qidx][0].valid ? gp_up_bit : 0u);
                            if ((__atomic_fetch_or(&g_probe_live.log_flags, want_gp, __ATOMIC_ACQ_REL) & gp_bit) == 0u) {
                                if (g_probe_live.gp_hdr_disp[qidx][0].valid) {
                                    opti_probe_log_hdr_gp(shm, qstr, &g_probe_live.gp_hdr_disp[qidx][0]);
                                    if (qidx == 0u) {
                                        opti_probe_log_hdr_ud(shm, qstr, &g_probe_live.gp_hdr_disp[0][0]);
                                        opti_probe_log_hdr_u8(shm, qstr, &g_probe_live.gp_hdr_disp[0][0]);
                                    }
                                    if (g_probe_live.gp_hdr_disp[qidx][1].valid &&
                                        (g_probe_live.gp_hdr_disp[qidx][1].gx != g_probe_live.gp_hdr_disp[qidx][0].gx ||
                                         g_probe_live.gp_hdr_disp[qidx][1].gy != g_probe_live.gp_hdr_disp[qidx][0].gy ||
                                         g_probe_live.gp_hdr_disp[qidx][1].gz != g_probe_live.gp_hdr_disp[qidx][0].gz)) {
                                        opti_probe_log_hdr_gp(shm, qstr, &g_probe_live.gp_hdr_disp[qidx][1]);
                                    }
                                } else if (g_probe_live.gp_hdr_disp[qidx][1].valid) {
                                    opti_probe_log_hdr_gp(shm, qstr, &g_probe_live.gp_hdr_disp[qidx][1]);
                                } else {
                                    opti_probe_log_hdr_gp_none(shm, qstr,
                                                               g_probe_live.q_max_tables[qidx],
                                                               g_probe_live.q_any_truncated[qidx]);
                                }
                                opti_probe_log_cs_gp(shm, qstr, &g_probe_live.gp_cs_diag[qidx]);
                                opti_probe_log_cs_hi(shm, qstr, &g_probe_live.gp_cs_diag[qidx]);
                            }
                        } else if ((lf & gp_up_bit) == 0u && g_probe_live.gp_hdr_disp[qidx][0].valid) {
                            if ((__atomic_fetch_or(&g_probe_live.log_flags, gp_up_bit, __ATOMIC_ACQ_REL) & gp_up_bit) == 0u) {
                                opti_probe_log_hdr_gp(shm, qstr, &g_probe_live.gp_hdr_disp[qidx][0]);
                                if (qidx == 0u) {
                                    opti_probe_log_hdr_ud(shm, qstr, &g_probe_live.gp_hdr_disp[0][0]);
                                    opti_probe_log_hdr_u8(shm, qstr, &g_probe_live.gp_hdr_disp[0][0]);
                                }
                            }
                        }
                    }
                    if (((g_probe_live.gp_submits_seen[0] >= 12u && g_probe_live.gp_submits_seen[1] >= 12u) ||
                         (g_probe_live.gp_submits_seen[0] + g_probe_live.gp_submits_seen[1]) >= 48u) &&
                        (lf & (1u << 22)) == 0u) {
                        if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 22), __ATOMIC_ACQ_REL) & (1u << 22)) == 0u) {
                            opti_probe_log_qstats_ex(shm, "qstats_gp");
                        }
                    }
                }
                /* 1-shot late-gameplay DCB census (sub >= 2500, B25) unless strict-upscale TSR is already armed */
                if (qidx == 0u &&
                    sample_seq >= 2500u &&
                    (lf & (1u << 25)) == 0u &&
                    (!g_probe_live.splice_lock.armed_live ||
                     !g_probe_live.splice_lock.locked_strict_upscale)) {
                    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 25), __ATOMIC_ACQ_REL) & (1u << 25)) == 0u) {
                        opti_probe_log_census_h(shm, g_probe_live.census_hdr);
                        opti_probe_log_census_c(shm, g_probe_live.census_cl);
                    }
                }
                /* 1-shot late-gameplay 3-way locator (ACB/DCB/PS/2064, B27) unless strict-upscale TSR is armed */
                if (qidx == 0u &&
                    loc_win &&
                    (lf & (1u << 27)) == 0u &&
                    __atomic_load_n(&g_probe_live.splice_strict_armed, __ATOMIC_RELAXED) == 0u &&
                    (sample_seq >= 3000u ||
                     (g_probe_live.gp_loc_sub4k_start != 0u &&
                      sample_seq >= 2600u &&
                      sample_seq >= g_probe_live.gp_loc_sub4k_start + 250u))) {
                    if ((__atomic_fetch_or(&g_probe_live.log_flags, (1u << 27), __ATOMIC_ACQ_REL) &
                         (1u << 27)) == 0u) {
                        opti_probe_log_gp_acb_h(shm, &g_probe_live.gp_loc);
                        opti_probe_log_gp_dcb_4k(shm, &g_probe_live.gp_loc);
                        opti_probe_log_gp_ps(shm, &g_probe_live.gp_loc);
                        opti_probe_log_gp_2064(shm, &g_probe_live.gp_loc);
                    }
                }
            }
        }
        }

        __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
    }
    opti_mem_vma_epoch_end();

    __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);

    /* Invoke live DCB splice OUTSIDE g_probe_live.seq so GPU callbacks are 100% deadlock-free! */
    if (do_splice) {
        (void)opti_probe_try_splice_cluster(&g_split_stage.splice_cl, plan_out, max_split_segs);
    }
    return (safe_wc > 0u) ? 1 : -2;
}

/*
 * Low-overhead zero-phase-lock DCB/ACB sampler:
 *   - Once strict-upscale DCB splice IS armed: 1-in-256 full walks (99.6% O(1) fast-path!).
 *   - While non-strict dual-4K DCB splice is armed: 1-in-8 during bounded B27 locator window
 *     (2200..3000), else 1-in-32 for strict-upscale discovery/upgrade.
 *   - Unlocked DCB: first 16, then one per 16/64/256 unless confirming.
 *   - Read-only ACB stops walking once splice_armed == 1 OR B18 fires, re-opening at prime
 *     (sub_n % 5) == 0 ONLY during the bounded B27 locator window (strictly READ-ONLY), and
 *     returning immediately to 0% overhead once B27 fires or splice_strict_armed == 1.
 */
static int opti_probe_should_sample_wc(uint32_t wc,
                                       uint8_t  queue_kind,
                                       uint64_t sub_n,
                                       uint64_t total_sub_n,
                                       uint32_t armed) {
    const uint32_t lf = __atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED);
    const int      loc_win_open =
        (armed != 0u &&
         total_sub_n >= 2200u &&
         (lf & (1u << 27)) == 0u &&
         __atomic_load_n(&g_probe_live.splice_strict_armed, __ATOMIC_RELAXED) == 0u)
            ? 1
            : 0;

    if (queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) {
        uint64_t large_n = 0u;
        if (wc >= OPTI_PROBE_LARGE_WC_MIN) {
            large_n = __atomic_fetch_add(&g_probe_live.large_acb_submits, 1u, __ATOMIC_RELAXED) + 1u;
        }
        if (armed != 0u) {
            return 1;
        }
        if (loc_win_open) {
            return ((sub_n % 5u) == 0u) ? 1 : 0;
        }
        if (__atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_RELAXED) != 0u ||
            (lf & (1u << 18)) != 0u) {
            return 0;
        }
        if (wc >= OPTI_PROBE_LARGE_WC_MIN) {
            return (large_n <= 16u || (large_n % 37u) == 0u) ? 1 : 0;
        }
        return (sub_n <= 8u || (sub_n % 31u) == 0u) ? 1 : 0;
    }

    {
        uint64_t large_n = 0u;
        uint64_t sample_idx;
        uint32_t misses;
        if (wc >= OPTI_PROBE_LARGE_WC_MIN) {
            large_n = __atomic_fetch_add(&g_probe_live.large_dcb_submits, 1u, __ATOMIC_RELAXED) + 1u;
        }
        if (armed != 0u) {
            return 1;
        }
        if (__atomic_load_n(&g_probe_live.splice_strict_armed, __ATOMIC_RELAXED) != 0u) {
            return ((sub_n & 255u) == 0u) ? 1 : 0;
        }
        if (__atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_RELAXED) != 0u) {
            return loc_win_open ? (((sub_n & 7u) == 0u) ? 1 : 0)
                                : (((sub_n & 31u) == 0u) ? 1 : 0);
        }
        /* Separate large-DCB counter so tiny <256-word kicks NEVER starve large gameplay DCBs! */
        sample_idx = (wc >= OPTI_PROBE_LARGE_WC_MIN) ? large_n : sub_n;
        if (sample_idx <= 16u) {
            return 1;
        }
        misses = __atomic_load_n(&g_probe_live.discovery_misses, __ATOMIC_RELAXED);
        if (__atomic_load_n(&g_probe_live.splice_confirming, __ATOMIC_ACQUIRE) != 0u && misses < 32u) {
            return 1;
        }
        return opti_probe_discovery_due(sample_idx, misses,
            large_n != 0u && opti_probe_fsr_requested());
    }
}

static int opti_probe_try_pm4_entry(uint64_t words_va, uint32_t wc, uint32_t *w0_out) {
    uint32_t w0 = 0u;
    uint32_t ty;
    if (words_va == 0u || (words_va & 3u) != 0u || wc == 0u || wc > (1u << 20) ||
        !opti_mem_is_plausible_addr(words_va) ||
        opti_mem_readable_span(words_va, sizeof(w0)) < sizeof(w0)) {
        return 0;
    }
    memcpy(&w0, (const void *)(uintptr_t)words_va, sizeof(w0));
    /* GFX10/RDNA2 PS5 AGC DCBs/ACBs start with Type-3 PM4 headers or Type-2 NOPs (0x80000000) */
    ty = w0 >> 30;
    if (ty != 3u && ty != 2u) {
        return 0;
    }
    if (w0_out) {
        *w0_out = w0;
    }
    return 1;
}

static int opti_probe_try_desc_array(uint64_t  arr_va,
                                     uint32_t  count,
                                     uint32_t *stride_out,
                                     uint32_t *wc0_out,
                                     uint32_t *w0_out) {
    static const uint32_t k_strides[3] = { 16u, 24u, 32u };
    uint64_t              ptr0         = 0u;
    uint32_t              wc0          = 0u;
    uint32_t              w0           = 0u;
    uint32_t              si;

    if (arr_va == 0u || (arr_va & 3u) != 0u || count == 0u || count > 256u ||
        !opti_mem_is_plausible_addr(arr_va) ||
        opti_mem_readable_span(arr_va, 16u) < 16u) {
        return 0;
    }
    memcpy(&ptr0, (const void *)(uintptr_t)arr_va, sizeof(ptr0));
    if (!opti_probe_try_pm4_entry(ptr0, 1u, &w0)) {
        return 0;
    }
    memcpy(&wc0, (const void *)(uintptr_t)(arr_va + 8u), sizeof(wc0));
    if (wc0 == 0u || wc0 > (1u << 20)) {
        return 0;
    }
    if (count == 1u) {
        if (stride_out) { *stride_out = 16u; }
        if (wc0_out)    { *wc0_out    = wc0; }
        if (w0_out)     { *w0_out     = w0; }
        return 1;
    }
    for (si = 0u; si < 3u; ++si) {
        const uint32_t st = k_strides[si];
        uint64_t       ptr1 = 0u;
        uint32_t       wc1  = 0u;
        if (opti_mem_readable_span(arr_va + st, 16u) >= 16u) {
            memcpy(&ptr1, (const void *)(uintptr_t)(arr_va + st), sizeof(ptr1));
            if (opti_probe_try_pm4_entry(ptr1, 1u, NULL)) {
                memcpy(&wc1, (const void *)(uintptr_t)(arr_va + st + 8u), sizeof(wc1));
                if (wc1 > 0u && wc1 <= (1u << 20)) {
                    if (stride_out) { *stride_out = st; }
                    if (wc0_out)    { *wc0_out    = wc0; }
                    if (w0_out)     { *w0_out     = w0; }
                    return 1;
                }
            }
        }
    }
    /* Entry 0 is valid PM4 even if entry 1 is an empty slot; default cleanly to 16 B stride */
    if (stride_out) { *stride_out = 16u; }
    if (wc0_out)    { *wc0_out    = wc0; }
    if (w0_out)     { *w0_out     = w0; }
    return 1;
}

static int opti_probe_pm4_stream_ends_clean(uint64_t words_va, uint32_t wc) {
    const uint32_t *words;
    uint32_t        chk;
    uint32_t        i = 0u;
    if (words_va == 0u || (words_va & 3u) != 0u || wc == 0u || wc > (1u << 20) ||
        !opti_mem_is_plausible_addr(words_va)) {
        return 0;
    }
    chk = (wc > OPTI_PROBE_LIVE_WALK_CAP) ? OPTI_PROBE_LIVE_WALK_CAP : wc;
    if (opti_mem_readable_span(words_va, (size_t)chk * sizeof(uint32_t)) <
        (size_t)chk * sizeof(uint32_t)) {
        return 0;
    }
    words = (const uint32_t *)(uintptr_t)words_va;
    while (i < chk) {
        uint32_t h    = words[i];
        uint32_t type = h >> 30;
        size_t   size;
        if (type != 2u && type != 3u) {
            return 0;
        }
        size = (type == 2u || (h & ~2u) == OPTI_PM4_NOP1)
                   ? 1u
                   : (size_t)(((h >> 16) & 0x3FFFu) + 2u);
        if (size == 0u) {
            return 0;
        }
        if (size > (size_t)(chk - i)) {
            return (wc > chk && size <= (size_t)(wc - i)) ? 1 : 0;
        }
        i += (uint32_t)size;
    }
    return (i == chk) ? 1 : 0;
}

static int opti_probe_try_par_arrays(uint64_t  ptrs_va,
                                     uint64_t  sizes_va,
                                     uint32_t  count,
                                     int       strict_stream_end,
                                     uint32_t *wc0_out,
                                     uint32_t *w0_out,
                                     int      *is_bytes_out) {
    uint64_t ptr0      = 0u;
    uint32_t sz0       = 0u;
    uint32_t w0        = 0u;
    uint32_t chk_cnt;
    uint32_t di;
    int      all_mult4 = 1;
    int      any_gt_1m = 0;
    int      is_bytes  = 0;
    uint32_t wc0;

    if (ptrs_va == 0u || (ptrs_va & 3u) != 0u || !opti_mem_is_plausible_addr(ptrs_va) ||
        sizes_va == 0u || (sizes_va & 3u) != 0u || !opti_mem_is_plausible_addr(sizes_va) ||
        count == 0u || count > 256u) {
        return 0;
    }
    if (opti_mem_readable_span(ptrs_va, (size_t)count * sizeof(uint64_t)) <
            (size_t)count * sizeof(uint64_t) ||
        opti_mem_readable_span(sizes_va, (size_t)count * sizeof(uint32_t)) <
            (size_t)count * sizeof(uint32_t)) {
        return 0;
    }

    memcpy(&ptr0, (const void *)(uintptr_t)ptrs_va, sizeof(ptr0));
    memcpy(&sz0, (const void *)(uintptr_t)sizes_va, sizeof(sz0));
    if (sz0 == 0u || sz0 > (4u << 20)) {
        return 0;
    }
    if (!opti_probe_try_pm4_entry(ptr0, (sz0 > (1u << 20)) ? (sz0 >> 2) : sz0, &w0)) {
        return 0;
    }

    chk_cnt = (count > 32u) ? 32u : count;
    for (di = 0u; di < chk_cnt; ++di) {
        uint32_t sz = 0u;
        memcpy(&sz, (const void *)(uintptr_t)(sizes_va + (uint64_t)di * sizeof(uint32_t)), sizeof(sz));
        if (sz > (4u << 20)) {
            return 0;
        }
        if (sz > 0u) {
            if ((sz & 3u) != 0u) {
                all_mult4 = 0;
            }
            if (sz > (1u << 20)) {
                any_gt_1m = 1;
            }
        }
    }

    if (any_gt_1m) {
        if (!all_mult4) {
            return 0;
        }
        is_bytes = 1;
    } else if (all_mult4) {
        /*
         * Check dwords FIRST! Otherwise a 4-aligned dword DCB/ACB whose first quarter
         * happens to land on a packet boundary gets falsely truncated 4x by is_bytes!
         */
        int all_clean_dwords = 1;
        for (di = 0u; di < chk_cnt; ++di) {
            uint64_t wp = 0u;
            uint32_t sz = 0u;
            memcpy(&wp, (const void *)(uintptr_t)(ptrs_va + (uint64_t)di * sizeof(uint64_t)), sizeof(wp));
            memcpy(&sz, (const void *)(uintptr_t)(sizes_va + (uint64_t)di * sizeof(uint32_t)), sizeof(sz));
            if (wp != 0u && sz > 0u) {
                if (!opti_probe_pm4_stream_ends_clean(wp, sz)) {
                    all_clean_dwords = 0;
                    break;
                }
            }
        }
        if (!all_clean_dwords) {
            int all_clean_bytes = 1;
            for (di = 0u; di < chk_cnt; ++di) {
                uint64_t wp = 0u;
                uint32_t sz = 0u;
                memcpy(&wp, (const void *)(uintptr_t)(ptrs_va + (uint64_t)di * sizeof(uint64_t)), sizeof(wp));
                memcpy(&sz, (const void *)(uintptr_t)(sizes_va + (uint64_t)di * sizeof(uint32_t)), sizeof(sz));
                if (wp != 0u && sz > 0u) {
                    if (!opti_probe_pm4_stream_ends_clean(wp, sz >> 2)) {
                        all_clean_bytes = 0;
                        break;
                    }
                }
            }
            is_bytes = all_clean_bytes;
        }
    }

    wc0 = is_bytes ? (sz0 >> 2) : sz0;
    if (wc0 == 0u || wc0 > (1u << 20)) {
        return 0;
    }
    if (strict_stream_end) {
        uint32_t vcnt = (chk_cnt > 4u) ? 4u : chk_cnt;
        for (di = 0u; di < vcnt; ++di) {
            uint64_t wp = 0u;
            uint32_t sz = 0u;
            uint32_t wc = 0u;
            memcpy(&wp, (const void *)(uintptr_t)(ptrs_va + (uint64_t)di * sizeof(uint64_t)), sizeof(wp));
            memcpy(&sz, (const void *)(uintptr_t)(sizes_va + (uint64_t)di * sizeof(uint32_t)), sizeof(sz));
            wc = is_bytes ? (sz >> 2) : sz;
            if (wp != 0u && wc > 0u) {
                if (!opti_probe_pm4_stream_ends_clean(wp, wc)) {
                    return 0;
                }
            }
        }
    }

    if (wc0_out)      { *wc0_out      = wc0; }
    if (w0_out)       { *w0_out       = w0; }
    if (is_bytes_out) { *is_bytes_out = is_bytes; }
    return 1;
}

static void opti_probe_log_multi_first(OptiSharedState *shm,
                                       const char      *tag,
                                       uint32_t         log_bit,
                                       uint64_t         a0,
                                       uint64_t         a1,
                                       uint64_t         a2,
                                       uint64_t         a3,
                                       const char      *lay,
                                       uint32_t         cnt,
                                       uint32_t         wc0,
                                       uint32_t         w0,
                                       int              have_raw_q,
                                       const uint64_t   raw_q[4],
                                       int              a1_d_count,
                                       const uint32_t   a1_d[2],
                                       int              have_a2_d0,
                                       uint32_t         a2_d0) {
    char line[OPTI_LOG_LINE_LEN];
    int  show_a3;
    if (!shm || !opti_ipc_is_valid(shm)) {
        return;
    }
    if ((__atomic_fetch_or(&g_probe_live.log_flags, log_bit, __ATOMIC_ACQ_REL) & log_bit) != 0u) {
        return;
    }
    if (!tag) {
        tag = "multi_dcb";
    }
    show_a3 = (log_bit == 32u || (lay && strcmp(lay, "E_qpar") == 0));
    if (show_a3) {
        if (lay && strcmp(lay, "raw") == 0) {
            if (have_raw_q && raw_q) {
                if (have_a2_d0) {
                    /* Worst-case (tag<=9): 52 + 9 + 6*18 + 10 = 179 chars + NUL = 180 <= 192 B */
                    snprintf(line, sizeof(line),
                             "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=raw q=%#llx,%#llx a2d=%#x",
                             tag, (unsigned long long)a0, (unsigned long long)a1,
                             (unsigned long long)a2, (unsigned long long)a3,
                             (unsigned long long)raw_q[0], (unsigned long long)raw_q[1],
                             (unsigned)a2_d0);
                } else {
                    /* Worst-case (tag<=9): 47 + 9 + 6*18 = 164 chars + NUL = 165 <= 192 B */
                    snprintf(line, sizeof(line),
                             "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=raw q=%#llx,%#llx",
                             tag, (unsigned long long)a0, (unsigned long long)a1,
                             (unsigned long long)a2, (unsigned long long)a3,
                             (unsigned long long)raw_q[0], (unsigned long long)raw_q[1]);
                }
            } else if (have_a2_d0) {
                /* Worst-case (tag<=9): 54 + 9 + 4*18 + 10 = 145 chars + NUL = 146 <= 192 B */
                snprintf(line, sizeof(line),
                         "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=raw_unrd a2d=%#x",
                         tag, (unsigned long long)a0, (unsigned long long)a1,
                         (unsigned long long)a2, (unsigned long long)a3, (unsigned)a2_d0);
            } else {
                /* Worst-case (tag<=9): 49 + 9 + 4*18 = 130 chars + NUL = 131 <= 192 B */
                snprintf(line, sizeof(line),
                         "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=raw_unrd",
                         tag, (unsigned long long)a0, (unsigned long long)a1,
                         (unsigned long long)a2, (unsigned long long)a3);
            }
        } else if (have_a2_d0) {
            /* Worst-case (tag<=9): 57 + 9 + 4*18 + 8 + 4*10 = 186 chars + NUL = 187 <= 192 B */
            snprintf(line, sizeof(line),
                     "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=%.8s n=%u wc0=%u w0=%#x a2d=%#x",
                     tag, (unsigned long long)a0, (unsigned long long)a1,
                     (unsigned long long)a2, (unsigned long long)a3,
                     lay ? lay : "unknown", (unsigned)cnt, (unsigned)wc0,
                     (unsigned)w0, (unsigned)a2_d0);
        } else {
            /* Worst-case (tag<=9): 52 + 9 + 4*18 + 8 + 3*10 = 171 chars + NUL = 172 <= 192 B */
            snprintf(line, sizeof(line),
                     "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx a3=%#llx lay=%.8s n=%u wc0=%u w0=%#x",
                     tag, (unsigned long long)a0, (unsigned long long)a1,
                     (unsigned long long)a2, (unsigned long long)a3,
                     lay ? lay : "unknown", (unsigned)cnt, (unsigned)wc0, (unsigned)w0);
        }
    } else if (lay && strcmp(lay, "raw") == 0) {
        if (have_raw_q && raw_q) {
            if (a1_d_count >= 2 && a1_d) {
                /* Worst-case (tag<=9): 59 + 6*18 + 2*10 = 187 chars + NUL = 188 <= 192 B */
                snprintf(line, sizeof(line),
                         "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=raw q=%#llx,%#llx,%#llx a1d=%#x,%#x",
                         tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                         (unsigned long long)raw_q[0], (unsigned long long)raw_q[1],
                         (unsigned long long)raw_q[2],
                         (unsigned)a1_d[0], (unsigned)a1_d[1]);
            } else if (a1_d_count == 1 && a1_d) {
                snprintf(line, sizeof(line),
                         "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=raw q=%#llx,%#llx,%#llx a1d=%#x",
                         tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                         (unsigned long long)raw_q[0], (unsigned long long)raw_q[1],
                         (unsigned long long)raw_q[2],
                         (unsigned)a1_d[0]);
            } else {
                snprintf(line, sizeof(line),
                         "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=raw q=%#llx,%#llx,%#llx,%#llx",
                         tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                         (unsigned long long)raw_q[0], (unsigned long long)raw_q[1],
                         (unsigned long long)raw_q[2], (unsigned long long)raw_q[3]);
            }
        } else if (a1_d_count >= 2 && a1_d) {
            snprintf(line, sizeof(line),
                     "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=raw_unrd a1d=%#x,%#x",
                     tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                     (unsigned)a1_d[0], (unsigned)a1_d[1]);
        } else {
            snprintf(line, sizeof(line),
                     "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=raw_unrd",
                     tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
        }
    } else if (a1_d_count >= 2 && a1_d) {
        /* Worst-case (tag<=9): 63 + 3*18 + 8 + 2*10 + 3*10 = 175 chars + NUL = 176 <= 192 B */
        snprintf(line, sizeof(line),
                 "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=%.8s n=%u wc0=%u w0=%#x a1d=%#x,%#x",
                 tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                 lay ? lay : "unknown", (unsigned)cnt, (unsigned)wc0, (unsigned)w0,
                 (unsigned)a1_d[0], (unsigned)a1_d[1]);
    } else if (a1_d_count == 1 && a1_d) {
        snprintf(line, sizeof(line),
                 "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=%.8s n=%u wc0=%u w0=%#x a1d=%#x",
                 tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                 lay ? lay : "unknown", (unsigned)cnt, (unsigned)wc0, (unsigned)w0,
                 (unsigned)a1_d[0]);
    } else {
        snprintf(line, sizeof(line),
                 "[INF][autodetect] %.9s: a0=%#llx a1=%#llx a2=%#llx lay=%.8s n=%u wc0=%u w0=%#x",
                 tag, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
                 lay ? lay : "unknown", (unsigned)cnt, (unsigned)wc0, (unsigned)w0);
    }
    opti_ipc_log_push(shm, line);
}

/*
 * Unified 6-register PM4 submit inspector shared by:
 *   - sceAgcDriverSubmitDcb       (queue_kind = DCB, tag = "dcb1", bit 29)
 *   - sceAgcDriverSubmitMultiDcbs (queue_kind = DCB, tag = "multi_dcb", bit 3)
 *   - sceAgcDriverSubmitAcb       (queue_kind = ACB READ-ONLY, tag = "acb", bit 4)
 *   - sceAgcDriverSubmitMultiAcbs (queue_kind = ACB READ-ONLY, tag = "multi_acb", bit 5)
 * Decodes ABI layouts first so tiny kicks (wc < 256) NEVER starve large gameplay submits,
 * and emits 1-shot ABI telemetry BEFORE any PM4 walk!
 */
static void opti_probe_inspect_6arg_submit(uint64_t                 a0,
                                           uint64_t                 a1,
                                           uint64_t                 a2,
                                           uint64_t                 a3,
                                           uint8_t                  queue_kind,
                                           int                      is_single,
                                           uint32_t                 log_bit,
                                           const char              *tag,
                                           OptiProbeSubmitSplitCtx *split_out) {
    uint32_t    armed        = __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE);
    int         need_log;
    uint32_t    lay_slot;
    uint32_t    cached_lc;
    uint8_t     det_lay      = OPTI_LAY_NONE;
    uint8_t     active_lay   = OPTI_LAY_NONE;
    uint64_t    arr_va       = 0u;
    uint64_t    single_va    = 0u;
    uint64_t    par_ptrs_va  = 0u;
    uint64_t    par_sizes_va = 0u;
    int         par_is_bytes = 0;
    uint32_t    cnt          = 0u;
    uint32_t    stride       = 16u;
    uint32_t    wc0          = 0u;
    uint32_t    w0           = 0u;
    const char *lay          = "raw";
    uint64_t    q[8];
    int         have_raw_q   = 0;
    uint32_t    a1_d[2]      = { 0u, 0u };
    int         a1_d_count   = 0;
    uint32_t    a2_d0        = 0u;
    int         have_a2_d0   = 0;

    if (split_out) {
        memset(split_out, 0, sizeof(*split_out));
    }

    /* Zero-cost bypass when Upscaler == OFF && !armed (0 WC reads, 0 VMA lookups!) */
    if (opti_probe_is_idle_bypass_rt(armed)) {
        return;
    }

    /* Single-submit VMA cache epoch: ~8 ns L1 hits within this submit, 0 ms stale window across submits */
    opti_mem_vma_epoch_begin();

    need_log = ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & log_bit) == 0u);
    lay_slot = ((queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB) ? 2u : 0u) | (is_single ? 1u : 0u);
    memset(q, 0, sizeof(q));

    /* O(1) cached ABI layout fast-check: validates ptr0 header only (eliminates 32x2 full WC sweeps!) */
    cached_lc = __atomic_load_n(&g_probe_live.lay_cache[lay_slot], __ATOMIC_ACQUIRE);
    if ((cached_lc >> 24) != 0u) {
        uint8_t  c_lay      = (uint8_t)(cached_lc & 0xFFu);
        uint32_t c_stride   = (uint32_t)((cached_lc >> 8) & 0xFFu);
        int      c_is_bytes = (int)((cached_lc >> 16) & 1u);
        if (!is_single && (c_lay == OPTI_LAY_E_QPAR || c_lay == OPTI_LAY_D_PAR)) {
            uint64_t p_va = (c_lay == OPTI_LAY_E_QPAR) ? a1 : a0;
            uint64_t s_va = (c_lay == OPTI_LAY_E_QPAR) ? a2 : a1;
            uint64_t c_n  = (c_lay == OPTI_LAY_E_QPAR) ? a3 : a2;
            if (c_n >= 1u && c_n <= 256u &&
                p_va != 0u && s_va != 0u && (p_va & 3u) == 0u && (s_va & 3u) == 0u &&
                opti_mem_is_plausible_addr(p_va) && opti_mem_is_plausible_addr(s_va) &&
                opti_mem_readable_span(p_va, sizeof(uint64_t)) >= sizeof(uint64_t) &&
                opti_mem_readable_span(s_va, sizeof(uint32_t)) >= sizeof(uint32_t)) {
                uint64_t ptr0 = 0u;
                uint32_t sz0  = 0u;
                memcpy(&ptr0, (const void *)(uintptr_t)p_va, sizeof(ptr0));
                memcpy(&sz0, (const void *)(uintptr_t)s_va, sizeof(sz0));
                if ((!c_is_bytes || (sz0 & 3u) == 0u)) {
                    uint32_t wc_c = c_is_bytes ? (sz0 >> 2) : sz0;
                    if (wc_c > 0u && wc_c <= (1u << 20) &&
                        opti_probe_try_pm4_entry(ptr0, 1u, &w0)) {
                        par_ptrs_va  = p_va;
                        par_sizes_va = s_va;
                        par_is_bytes = c_is_bytes;
                        cnt          = (uint32_t)c_n;
                        wc0          = wc_c;
                        active_lay   = c_lay;
                        lay          = (c_lay == OPTI_LAY_E_QPAR) ? "E_qpar" : "D_par";
                    }
                }
            }
        } else if (c_lay == OPTI_LAY_S_QDIR || c_lay == OPTI_LAY_S_DIR) {
            uint64_t s_va = (c_lay == OPTI_LAY_S_QDIR) ? a1 : a0;
            uint64_t r_sz = (c_lay == OPTI_LAY_S_QDIR) ? a2 : a1;
            int      ok_q = (c_lay == OPTI_LAY_S_QDIR) ? (a0 <= 0xFFFFu) : 1;
            if (is_single && ok_q && r_sz > 0u && r_sz <= (4u << 20) &&
                (!c_is_bytes || (r_sz & 3u) == 0u)) {
                uint32_t wc_c = c_is_bytes ? (uint32_t)(r_sz >> 2) : (uint32_t)r_sz;
                if (wc_c > 0u && wc_c <= (1u << 20) &&
                    opti_probe_try_pm4_entry(s_va, 1u, &w0)) {
                    single_va    = s_va;
                    par_is_bytes = c_is_bytes;
                    wc0          = wc_c;
                    cnt          = 1u;
                    active_lay   = c_lay;
                    lay          = (c_lay == OPTI_LAY_S_QDIR) ? "S_qdir" : "S_dir";
                }
            }
        } else if (c_lay == OPTI_LAY_S16 || c_lay == OPTI_LAY_S_Q16 ||
                   c_lay == OPTI_LAY_A || c_lay == OPTI_LAY_B ||
                   c_lay == OPTI_LAY_D_A0 || c_lay == OPTI_LAY_D_A1) {
            const int ok_mode = (c_lay == OPTI_LAY_S16)
                                    ? is_single
                                    : ((c_lay == OPTI_LAY_S_Q16) ? (is_single && a0 <= 0xFFFFu) : !is_single);
            uint64_t  a_va    = (c_lay == OPTI_LAY_S_Q16 || c_lay == OPTI_LAY_B || c_lay == OPTI_LAY_D_A1)
                                    ? a1
                                    : a0;
            uint64_t  c_n     = (c_lay == OPTI_LAY_S16 || c_lay == OPTI_LAY_S_Q16)
                                    ? 1u
                                    : ((c_lay == OPTI_LAY_A) ? a1
                                                             : ((c_lay == OPTI_LAY_B) ? a0 : a2));
            if (ok_mode &&
                (c_stride == 16u || c_stride == 24u || c_stride == 32u) &&
                c_n >= 1u && c_n <= 256u &&
                a_va != 0u && (a_va & 3u) == 0u &&
                opti_mem_is_plausible_addr(a_va) &&
                opti_mem_readable_span(a_va, 16u) >= 16u) {
                uint64_t ptr0 = 0u;
                uint32_t wc_c = 0u;
                memcpy(&ptr0, (const void *)(uintptr_t)a_va, sizeof(ptr0));
                memcpy(&wc_c, (const void *)(uintptr_t)(a_va + 8u), sizeof(wc_c));
                if (wc_c > 0u && wc_c <= (1u << 20) &&
                    opti_probe_try_pm4_entry(ptr0, 1u, &w0)) {
                    arr_va     = a_va;
                    cnt        = (uint32_t)c_n;
                    stride     = c_stride;
                    wc0        = wc_c;
                    active_lay = c_lay;
                    if (c_lay == OPTI_LAY_S16)        { lay = "S16"; }
                    else if (c_lay == OPTI_LAY_S_Q16) { lay = "S_q16"; }
                    else if (c_lay == OPTI_LAY_A)     { lay = (stride == 16u) ? "A16" : ((stride == 24u) ? "A24" : "A32"); }
                    else if (c_lay == OPTI_LAY_B)     { lay = (stride == 16u) ? "B16" : ((stride == 24u) ? "B24" : "B32"); }
                    else if (c_lay == OPTI_LAY_D_A0)  { lay = "D_a0"; }
                    else                              { lay = "D_a1"; }
                }
            }
        }
    }

    if (cnt == 0u) {
    /* Single-submit fast checks: (desc=a0), (queue_id=a0, desc=a1), (queue_id=a0, words=a1, sz=a2), or (words=a0, sz=a1).
     * Checking S_q16 BEFORE S_qdir & gating multi-submit layouts on !is_single stops single SubmitAcb(q=0x20, &desc)
     * from mis-matching S_qdir (descriptor ptr word looking like Type-2 NOP) or B16(n=32) stack garbage! */
    if (is_single && opti_probe_try_desc_array(a0, 1u, &stride, &wc0, &w0)) {
        arr_va  = a0;
        cnt     = 1u;
        lay     = "S16";
        det_lay = OPTI_LAY_S16;
    } else if (is_single && a0 <= 0xFFFFu &&
               opti_probe_try_desc_array(a1, 1u, &stride, &wc0, &w0)) {
        arr_va  = a1;
        cnt     = 1u;
        lay     = "S_q16";
        det_lay = OPTI_LAY_S_Q16;
    } else if (is_single && a0 <= 0xFFFFu && a2 > 0u && a2 <= (4u << 20) &&
               opti_probe_try_pm4_entry(a1, (a2 > (1u << 20)) ? (uint32_t)(a2 >> 2) : (uint32_t)a2, &w0)) {
        uint32_t raw_sz = (uint32_t)a2;
        uint32_t wc_use = raw_sz;
        if (raw_sz > (1u << 20)) {
            wc_use       = raw_sz >> 2;
            par_is_bytes = 1;
        } else if ((raw_sz & 3u) == 0u &&
                   !opti_probe_pm4_stream_ends_clean(a1, raw_sz) &&
                   opti_probe_pm4_stream_ends_clean(a1, raw_sz >> 2)) {
            wc_use       = raw_sz >> 2;
            par_is_bytes = 1;
        }
        single_va = a1;
        wc0       = wc_use;
        cnt       = 1u;
        lay       = "S_qdir";
        det_lay   = OPTI_LAY_S_QDIR;
    } else if (is_single && a1 > 0u && a1 <= (4u << 20) &&
               opti_probe_try_pm4_entry(a0, (a1 > (1u << 20)) ? (uint32_t)(a1 >> 2) : (uint32_t)a1, &w0)) {
        uint32_t raw_sz = (uint32_t)a1;
        uint32_t wc_use = raw_sz;
        if (raw_sz > (1u << 20)) {
            wc_use       = raw_sz >> 2;
            par_is_bytes = 1;
        } else if ((raw_sz & 3u) == 0u &&
                   !opti_probe_pm4_stream_ends_clean(a0, raw_sz) &&
                   opti_probe_pm4_stream_ends_clean(a0, raw_sz >> 2)) {
            wc_use       = raw_sz >> 2;
            par_is_bytes = 1;
        }
        single_va = a0;
        wc0       = wc_use;
        cnt       = 1u;
        lay       = "S_dir";
        det_lay   = OPTI_LAY_S_DIR;
    /*
     * Multi-submit layouts (!is_single only!):
     * Parallel pointer+size arrays BEFORE A/B/D_a0/D_a1!
     *   - Layout E_qpar: SubmitMultiAcbs(queue_id=a0, ptrs=a1, sizes_dw=a2, count=a3)
     *   - Layout D_par:  SubmitMultiDcbs(ptrs=a0, sizes_dw=a1, count=a2)
     */
    } else if (!is_single && a3 >= 1u && a3 <= 64u &&
               opti_probe_try_par_arrays(a1, a2, (uint32_t)a3, 1,
                                         &wc0, &w0, &par_is_bytes)) {
        par_ptrs_va  = a1;
        par_sizes_va = a2;
        cnt          = (uint32_t)a3;
        lay          = "E_qpar";
        det_lay      = OPTI_LAY_E_QPAR;
    } else if (!is_single && a2 >= 1u && a2 <= 64u &&
               opti_probe_try_par_arrays(a0, a1, (uint32_t)a2, 1,
                                         &wc0, &w0, &par_is_bytes)) {
        par_ptrs_va  = a0;
        par_sizes_va = a1;
        cnt          = (uint32_t)a2;
        lay          = "D_par";
        det_lay      = OPTI_LAY_D_PAR;
    } else if (!is_single && (queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB || a0 <= 0xFFFFu) &&
               a3 >= 1u && a3 <= 64u &&
               opti_probe_try_par_arrays(a1, a2, (uint32_t)a3, 0,
                                         &wc0, &w0, &par_is_bytes)) {
        par_ptrs_va  = a1;
        par_sizes_va = a2;
        cnt          = (uint32_t)a3;
        lay          = "E_qpar";
        det_lay      = OPTI_LAY_E_QPAR;
    } else if (!is_single && a2 >= 1u && a2 <= 64u &&
               opti_probe_try_par_arrays(a0, a1, (uint32_t)a2, 0,
                                         &wc0, &w0, &par_is_bytes)) {
        par_ptrs_va  = a0;
        par_sizes_va = a1;
        cnt          = (uint32_t)a2;
        lay          = "D_par";
        det_lay      = OPTI_LAY_D_PAR;
    /* Layout A: (const OptiProbeAgcSubmitDesc *descs, uint32_t count, ...) */
    } else if (!is_single && a1 >= 1u && a1 <= 64u &&
               opti_probe_try_desc_array(a0, (uint32_t)a1, &stride, &wc0, &w0)) {
        arr_va  = a0;
        cnt     = (uint32_t)a1;
        lay     = (stride == 16u) ? "A16" : ((stride == 24u) ? "A24" : "A32");
        det_lay = OPTI_LAY_A;
    /* Layout B: (uint32_t count, const OptiProbeAgcSubmitDesc *descs, ...) */
    } else if (!is_single && a0 >= 1u && a0 <= 64u &&
               opti_probe_try_desc_array(a1, (uint32_t)a0, &stride, &wc0, &w0)) {
        arr_va  = a1;
        cnt     = (uint32_t)a0;
        lay     = (stride == 16u) ? "B16" : ((stride == 24u) ? "B24" : "B32");
        det_lay = OPTI_LAY_B;
    /* Layout D_a0 / D_a1: descriptor array in a0 or a1 with count in a2 (1..64) */
    } else if (!is_single && a2 >= 1u && a2 <= 64u &&
               opti_probe_try_desc_array(a0, (uint32_t)a2, &stride, &wc0, &w0)) {
        arr_va  = a0;
        cnt     = (uint32_t)a2;
        lay     = "D_a0";
        det_lay = OPTI_LAY_D_A0;
    } else if (!is_single && a2 >= 1u && a2 <= 64u &&
               opti_probe_try_desc_array(a1, (uint32_t)a2, &stride, &wc0, &w0)) {
        arr_va  = a1;
        cnt     = (uint32_t)a2;
        lay     = "D_a1";
        det_lay = OPTI_LAY_D_A1;
    /* Layout C: single wrapper struct pointer at a0 (never fall back once lay_cache is locked!) */
    } else if ((cached_lc >> 24) == 0u && a0 != 0u && (a0 & 3u) == 0u && opti_mem_is_plausible_addr(a0)) {
        const size_t rspan = opti_mem_readable_span(a0, sizeof(q));
        if (rspan >= 32u) {
            const size_t copy_b = (rspan >= sizeof(q)) ? sizeof(q) : rspan;
            uint32_t     nq     = (uint32_t)(copy_b / sizeof(uint64_t));
            uint32_t     k;
            memcpy(q, (const void *)(uintptr_t)a0, copy_b);
            have_raw_q = 1;
            for (k = 0u; k + 1u < nq; ++k) {
                const uint32_t wc_cand = (uint32_t)(q[k + 1u] & 0xFFFFFFFFu);
                if (opti_probe_try_pm4_entry(q[k], wc_cand, &w0)) {
                    single_va = q[k];
                    wc0       = wc_cand;
                    cnt       = 1u;
                    lay       = "C_ptr";
                    break;
                }
            }
            if (cnt == 0u) {
                for (k = 0u; k + 1u < nq; ++k) {
                    const uint64_t n1 = q[k + 1u] & 0xFFFFFFFFu;
                    const uint64_t n0 = q[k] & 0xFFFFFFFFu;
                    if (n1 >= 1u && n1 <= 64u &&
                        opti_probe_try_desc_array(q[k], (uint32_t)n1, &stride, &wc0, &w0)) {
                        arr_va = q[k];
                        cnt    = (uint32_t)n1;
                        lay    = "C_arr";
                        break;
                    }
                    if (n0 >= 1u && n0 <= 64u &&
                        opti_probe_try_desc_array(q[k + 1u], (uint32_t)n0, &stride, &wc0, &w0)) {
                        arr_va = q[k + 1u];
                        cnt    = (uint32_t)n0;
                        lay    = "C_arr";
                        break;
                    }
                }
            }
        }
    }
    if (det_lay != OPTI_LAY_NONE) {
        uint32_t packed = (1u << 24) |
                          (((uint32_t)(par_is_bytes ? 1u : 0u)) << 16) |
                          (((uint32_t)(stride & 0xFFu)) << 8) |
                          (uint32_t)det_lay;
        active_lay = det_lay;
        __atomic_store_n(&g_probe_live.lay_cache[lay_slot], packed, __ATOMIC_RELEASE);
    }
    }

    /* Emit 1-shot submit-#1 ABI telemetry BEFORE any PM4 walk! */
    if (need_log) {
        OptiSharedState *shm = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm) {
            const int log_show_a3 = (log_bit == 32u || (lay && strcmp(lay, "E_qpar") == 0));
            if (!log_show_a3 && a1 != 0u && (a1 & 3u) == 0u && opti_mem_is_plausible_addr(a1)) {
                const size_t want_b =
                    ((par_sizes_va == a1 && cnt == 1u) || (single_va == a1 && wc0 == 1u)) ? 4u : 8u;
                const size_t r1 = opti_mem_readable_span(a1, want_b);
                if (want_b >= 8u && r1 >= 8u) {
                    memcpy(a1_d, (const void *)(uintptr_t)a1, 8u);
                    a1_d_count = 2;
                } else if (r1 >= 4u) {
                    memcpy(&a1_d[0], (const void *)(uintptr_t)a1, 4u);
                    a1_d_count = 1;
                }
            }
            if (log_show_a3 && a2 != 0u && (a2 & 3u) == 0u && opti_mem_is_plausible_addr(a2) &&
                opti_mem_readable_span(a2, sizeof(a2_d0)) >= sizeof(a2_d0)) {
                memcpy(&a2_d0, (const void *)(uintptr_t)a2, sizeof(a2_d0));
                have_a2_d0 = 1;
            }
            opti_probe_log_multi_first(shm, tag, log_bit, a0, a1, a2, a3, lay, cnt, wc0, w0,
                                       have_raw_q, q, a1_d_count, a1_d, have_a2_d0, a2_d0);
        }
    }

    if (cnt > 0u) {
        const uint64_t sub_n =
            (queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_ACB)
                ? (__atomic_fetch_add(&g_probe_live.acb_submits_seen, 1u, __ATOMIC_RELAXED) + 1u)
                : (__atomic_fetch_add(&g_probe_live.dcb_submits_seen, 1u, __ATOMIC_RELAXED) + 1u);
        const uint64_t total_sub_n =
            __atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_RELAXED) +
            __atomic_load_n(&g_probe_live.acb_submits_seen, __ATOMIC_RELAXED);
        const uint32_t walk_cnt = (cnt > 32u) ? 32u : cnt;
        uint32_t       max_wc   = wc0;
        uint32_t       di;

        /* Find max wc across batch so tiny first entry never hides a big gameplay DCB/ACB! */
        if (par_ptrs_va != 0u && par_sizes_va != 0u) {
            for (di = 0u; di < walk_cnt; ++di) {
                const uint64_t sa = par_sizes_va + (uint64_t)di * sizeof(uint32_t);
                uint32_t       sz = 0u;
                uint32_t       wc = 0u;
                if (opti_mem_readable_span(sa, sizeof(sz)) < sizeof(sz)) {
                    break;
                }
                memcpy(&sz, (const void *)(uintptr_t)sa, sizeof(sz));
                wc = par_is_bytes ? (sz >> 2) : sz;
                if (wc <= (1u << 20) && wc > max_wc) {
                    max_wc = wc;
                }
            }
        } else if (arr_va != 0u) {
            for (di = 0u; di < walk_cnt; ++di) {
                const uint64_t ea = arr_va + (uint64_t)di * (uint64_t)stride;
                uint32_t       wc = 0u;
                if (opti_mem_readable_span(ea, 16u) < 16u) {
                    break;
                }
                memcpy(&wc, (const void *)(uintptr_t)(ea + 8u), sizeof(wc));
                if (wc <= (1u << 20) && wc > max_wc) {
                    max_wc = wc;
                }
            }
        }

        {
            const int do_full = opti_probe_should_sample_wc(max_wc, queue_kind, sub_n, total_sub_n, armed);
            const int do_fast = (!do_full &&
                                 queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB &&
                                 __atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_ACQUIRE) != 0u);

            uint32_t split_max_segs = 0u;

            if (split_out) {
                split_out->lay          = active_lay;
                split_out->par_is_bytes = par_is_bytes ? 1u : 0u;
                split_out->stride       = (uint8_t)(stride & 0xFFu);
                split_out->cnt          = cnt;
                split_out->arr_va       = arr_va;
                split_out->par_ptrs_va  = par_ptrs_va;
                split_out->par_sizes_va = par_sizes_va;

                /* Pre-validate layout & batch capacity BEFORE calling on_frame_after() so
                 * unsupported layouts (OPTI_LAY_E_QPAR, C_ptr/C_arr) or oversized batches never
                 * consume a ring slot and leak an unsubmitted last_submitted_tail_fence. */
                if (queue_kind == (uint8_t)OPTI_SPLICE_QUEUE_DCB) {
                    if (is_single) {
                        if (active_lay == OPTI_LAY_S16 || active_lay == OPTI_LAY_S_Q16 ||
                            active_lay == OPTI_LAY_S_DIR || active_lay == OPTI_LAY_S_QDIR) {
                            split_max_segs = 6u;
                        }
                    } else if (cnt >= 1u && cnt <= 64u) {
                        if (active_lay == OPTI_LAY_D_PAR) {
                            if (par_ptrs_va != 0u && par_sizes_va != 0u &&
                                opti_mem_readable_span(par_ptrs_va, (size_t)cnt * sizeof(uint64_t)) >=
                                    (size_t)cnt * sizeof(uint64_t) &&
                                opti_mem_readable_span(par_sizes_va, (size_t)cnt * sizeof(uint32_t)) >=
                                    (size_t)cnt * sizeof(uint32_t)) {
                                split_max_segs = OPTI_PROBE_SPLIT_MAX_BATCH - (cnt - 1u);
                            }
                        } else if (active_lay == OPTI_LAY_A || active_lay == OPTI_LAY_B ||
                                   active_lay == OPTI_LAY_D_A0 || active_lay == OPTI_LAY_D_A1) {
                            if ((stride == 16u || stride == 24u || stride == 32u) && arr_va != 0u &&
                                opti_mem_readable_span(arr_va, (size_t)cnt * (size_t)stride) >=
                                    (size_t)cnt * (size_t)stride) {
                                split_max_segs = OPTI_PROBE_SPLIT_MAX_BATCH - (cnt - 1u);
                            }
                        }
                    }
                    if (split_max_segs > OPTI_PROBE_SPLIT_MAX_SEGS) {
                        split_max_segs = OPTI_PROBE_SPLIT_MAX_SEGS;
                    }
                }
            }

            if (do_full || (do_fast && split_max_segs > 0u)) {
                if (single_va != 0u) {
                    OptiProbeSplitPlan *pout = (split_out && split_max_segs > 0u) ? &split_out->plan : NULL;
                    const uint32_t      mseg = split_max_segs;
                    if (do_full) {
                        (void)opti_probe_analyze_words_rt(
                            (const uint32_t *)(uintptr_t)single_va, wc0, total_sub_n, armed, 0,
                            queue_kind, 0u, NULL, pout, mseg);
                    } else {
                        (void)opti_probe_fast_splice_walk_rt(
                            (const uint32_t *)(uintptr_t)single_va, wc0, 0u, NULL, pout, mseg);
                    }
                    if (pout && pout->valid) {
                        pout->entry_idx = 0u;
                    }
                } else if (par_ptrs_va != 0u && par_sizes_va != 0u) {
                    uint32_t batch_armed = armed;
                    uint32_t batch_rem   = do_full ? OPTI_PROBE_BG_WALK_WORDS_MAX : OPTI_PROBE_FAST_WALK_WORDS_MAX;
                    for (di = 0u; di < walk_cnt; ++di) {
                        const uint64_t pa   = par_ptrs_va + (uint64_t)di * sizeof(uint64_t);
                        const uint64_t sa   = par_sizes_va + (uint64_t)di * sizeof(uint32_t);
                        uint64_t       wp   = 0u;
                        uint32_t       sz   = 0u;
                        uint32_t       wc   = 0u;
                        uint32_t       used = 0u;
                        if ((!do_full || batch_armed == 0u) && batch_rem == 0u) {
                            break;
                        }
                        if (di > 0u) {
                            opti_mem_vma_epoch_end();
                            opti_mem_vma_epoch_begin();
                        }
                        if (opti_mem_readable_span(pa, sizeof(wp)) < sizeof(wp) ||
                            opti_mem_readable_span(sa, sizeof(sz)) < sizeof(sz)) {
                            break;
                        }
                        memcpy(&wp, (const void *)(uintptr_t)pa, sizeof(wp));
                        memcpy(&sz, (const void *)(uintptr_t)sa, sizeof(sz));
                        wc = par_is_bytes ? (sz >> 2) : sz;
                        if (wp != 0u && (wp & 3u) == 0u && wc > 0u && wc <= (1u << 20)) {
                            OptiProbeSplitPlan *pout =
                                (split_out && split_max_segs > 0u && !split_out->plan.valid)
                                    ? &split_out->plan
                                    : NULL;
                            const uint32_t mseg = split_max_segs;
                            if (do_full) {
                                uint32_t cap = (batch_armed != 0u) ? 0u : batch_rem;
                                if (opti_probe_analyze_words_rt(
                                        (const uint32_t *)(uintptr_t)wp, wc, total_sub_n,
                                        batch_armed, 0, queue_kind, cap, &used, pout, mseg) > 0) {
                                    if (batch_armed != 0u) {
                                        batch_armed = 0u;
                                    } else {
                                        batch_rem = (used >= batch_rem) ? 0u : (batch_rem - used);
                                    }
                                }
                            } else {
                                (void)opti_probe_fast_splice_walk_rt(
                                    (const uint32_t *)(uintptr_t)wp, wc, batch_rem, &used, pout, mseg);
                                batch_rem = (used >= batch_rem) ? 0u : (batch_rem - used);
                            }
                            if (pout && pout->valid) {
                                pout->entry_idx = di;
                                if (do_fast) {
                                    break;
                                }
                            }
                        }
                    }
                } else if (arr_va != 0u) {
                    uint32_t batch_armed = armed;
                    uint32_t batch_rem   = do_full ? OPTI_PROBE_BG_WALK_WORDS_MAX : OPTI_PROBE_FAST_WALK_WORDS_MAX;
                    for (di = 0u; di < walk_cnt; ++di) {
                        const uint64_t ea   = arr_va + (uint64_t)di * (uint64_t)stride;
                        uint64_t       wp   = 0u;
                        uint32_t       wc   = 0u;
                        uint32_t       used = 0u;
                        if ((!do_full || batch_armed == 0u) && batch_rem == 0u) {
                            break;
                        }
                        if (di > 0u) {
                            opti_mem_vma_epoch_end();
                            opti_mem_vma_epoch_begin();
                        }
                        if (opti_mem_readable_span(ea, 16u) < 16u) {
                            break;
                        }
                        memcpy(&wp, (const void *)(uintptr_t)ea, sizeof(wp));
                        memcpy(&wc, (const void *)(uintptr_t)(ea + 8u), sizeof(wc));
                        if (wp != 0u && (wp & 3u) == 0u && wc > 0u && wc <= (1u << 20)) {
                            OptiProbeSplitPlan *pout =
                                (split_out && split_max_segs > 0u && !split_out->plan.valid)
                                    ? &split_out->plan
                                    : NULL;
                            const uint32_t mseg = split_max_segs;
                            if (do_full) {
                                uint32_t cap = (batch_armed != 0u) ? 0u : batch_rem;
                                if (opti_probe_analyze_words_rt(
                                        (const uint32_t *)(uintptr_t)wp, wc, total_sub_n,
                                        batch_armed, 0, queue_kind, cap, &used, pout, mseg) > 0) {
                                    if (batch_armed != 0u) {
                                        batch_armed = 0u;
                                    } else {
                                        batch_rem = (used >= batch_rem) ? 0u : (batch_rem - used);
                                    }
                                }
                            } else {
                                (void)opti_probe_fast_splice_walk_rt(
                                    (const uint32_t *)(uintptr_t)wp, wc, batch_rem, &used, pout, mseg);
                                batch_rem = (used >= batch_rem) ? 0u : (batch_rem - used);
                            }
                            if (pout && pout->valid) {
                                pout->entry_idx = di;
                                if (do_fast) {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    opti_mem_vma_epoch_end();
}

/*
 * Expands a verified B8-safe split plan into an ordered sequence of top-level
 * IB1 segments (zero game-memory mutation, zero PKT3_INDIRECT_BUFFER CALL!).
 * Returns segment count [1..OPTI_PROBE_SPLIT_MAX_SEGS], or 0 on any validation error.
 */
static uint32_t opti_probe_expand_split_segs(const OptiProbeSplitPlan *plan,
                                             OptiProbeIbSeg            out[OPTI_PROBE_SPLIT_MAX_SEGS]) {
    const OptiProbeSplitSite *site;
    uint32_t                  n = 0u;
    uint32_t                  k;

    if (!plan || !plan->valid || !plan->site.valid ||
        plan->our_ib_va == 0u || (plan->our_ib_va & 3u) != 0u ||
        plan->our_ib_words == 0u || plan->our_ib_words > 0xFFFFFu) {
        return 0u;
    }
    site = &plan->site;
    if (site->ib1_chain_n > OPTI_PROBE_MAX_IB1_CHAIN_HOPS ||
        site->ib2_chain_n > OPTI_PROBE_MAX_IB2_CHAIN_HOPS ||
        site->ib1_cur_va == 0u || (site->ib1_cur_va & 3u) != 0u ||
        site->ib1_cut_off > site->ib1_cur_wc ||
        site->ib1_cut_len > site->ib1_cur_wc - site->ib1_cut_off) {
        return 0u;
    }

#define OPTI_SPLIT_PUSH_SEG(seg_va_, seg_w_) do { \
    if ((seg_w_) > 0u) { \
        if (n >= OPTI_PROBE_SPLIT_MAX_SEGS || (seg_va_) == 0u || ((seg_va_) & 3u) != 0u) { \
            return 0u; \
        } \
        out[n].va    = (seg_va_); \
        out[n].words = (seg_w_); \
        out[n]._pad  = 0u; \
        n++; \
    } \
} while (0)

    if (!(site->call_depth == 0u && plan->coalesced && plan->coalesced_chains)) {
        for (k = 0u; k < site->ib1_chain_n; ++k) {
            OPTI_SPLIT_PUSH_SEG(site->ib1_chains[k].va, site->ib1_chains[k].words);
        }
    }

    if (site->call_depth == 0u) {
        if (plan->coalesced) {
            OPTI_SPLIT_PUSH_SEG(plan->our_ib_va, plan->our_ib_words);
        } else {
            const uint32_t pre_w    = plan->skip_orig
                                          ? site->ib1_cut_off
                                          : (site->ib1_cut_off + site->ib1_cut_len);
            const uint32_t post_off = site->ib1_cut_off + site->ib1_cut_len;
            OPTI_SPLIT_PUSH_SEG(site->ib1_cur_va, pre_w);
            OPTI_SPLIT_PUSH_SEG(plan->our_ib_va, plan->our_ib_words);
            if (post_off < site->ib1_cur_wc) {
                OPTI_SPLIT_PUSH_SEG(site->ib1_cur_va + (uint64_t)post_off * 4ull,
                                    site->ib1_cur_wc - post_off);
            }
        }
    } else if (site->call_depth == 1u) {
        const uint32_t pre2_w    = plan->skip_orig
                                       ? site->ib2_cut_off
                                       : (site->ib2_cut_off + site->ib2_cut_len);
        const uint32_t post2_off = site->ib2_cut_off + site->ib2_cut_len;
        const uint32_t post1_off = site->ib1_cut_off + site->ib1_cut_len;
        if (site->ib2_cur_va == 0u || (site->ib2_cur_va & 3u) != 0u ||
            site->ib2_cut_off > site->ib2_cur_wc ||
            site->ib2_cut_len > site->ib2_cur_wc - site->ib2_cut_off) {
            return 0u;
        }
        /* Flattened IB1 prefix before CALL -> IB2 prefix -> our_IB1 -> IB2 suffix -> IB1 suffix */
        OPTI_SPLIT_PUSH_SEG(site->ib1_cur_va, site->ib1_cut_off);
        for (k = 0u; k < site->ib2_chain_n; ++k) {
            OPTI_SPLIT_PUSH_SEG(site->ib2_chains[k].va, site->ib2_chains[k].words);
        }
        OPTI_SPLIT_PUSH_SEG(site->ib2_cur_va, pre2_w);
        OPTI_SPLIT_PUSH_SEG(plan->our_ib_va, plan->our_ib_words);
        if (post2_off < site->ib2_cur_wc) {
            OPTI_SPLIT_PUSH_SEG(site->ib2_cur_va + (uint64_t)post2_off * 4ull,
                                site->ib2_cur_wc - post2_off);
        }
        if (post1_off < site->ib1_cur_wc) {
            OPTI_SPLIT_PUSH_SEG(site->ib1_cur_va + (uint64_t)post1_off * 4ull,
                                site->ib1_cur_wc - post1_off);
        }
    } else {
        return 0u;
    }

#undef OPTI_SPLIT_PUSH_SEG
    return n;
}

static __attribute__((noinline)) int64_t
opti_probe_submit_split_par(OptiProbeMultiDcbSubmitFn      orig_fn,
                            const OptiProbeSubmitSplitCtx *sctx,
                            int                            inline_app,
                            uint32_t                       app_match_idx,
                            uint64_t                       app_va,
                            uint32_t                       app_wc,
                            int                           *app_emitted_out,
                            uint64_t a0, uint64_t a1, uint64_t a2,
                            uint64_t a3, uint64_t a4, uint64_t a5) {
    OptiProbeIbSeg *segs      = g_split_stage.segs;
    uint64_t       *out_ptrs  = g_split_stage.out_ptrs;
    uint32_t       *out_sizes = g_split_stage.out_sizes;
    uint32_t        n_segs;
    uint32_t        out_n       = 0u;
    uint32_t        app_out_idx = 0xFFFFFFFFu;
    uint32_t        di;
    uint32_t        si;
    int             want_app    = 0;

    if (app_emitted_out) {
        *app_emitted_out = 0;
    }
    if (!orig_fn || !sctx || sctx->lay != OPTI_LAY_D_PAR ||
        sctx->cnt == 0u || sctx->cnt > 64u ||
        sctx->plan.entry_idx >= sctx->cnt ||
        sctx->par_ptrs_va == 0u || sctx->par_sizes_va == 0u) {
        return orig_fn ? orig_fn(a0, a1, a2, a3, a4, a5) : 0;
    }
    want_app = (inline_app && app_va != 0u && app_wc > 0u && app_match_idx < sctx->cnt) ? 1 : 0;
    n_segs   = opti_probe_expand_split_segs(&sctx->plan, segs);
    if (n_segs == 0u || (sctx->cnt - 1u + n_segs + (uint32_t)want_app) > OPTI_PROBE_SPLIT_MAX_BATCH) {
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }
    if (opti_mem_readable_span(sctx->par_ptrs_va, (size_t)sctx->cnt * sizeof(uint64_t)) <
            (size_t)sctx->cnt * sizeof(uint64_t) ||
        opti_mem_readable_span(sctx->par_sizes_va, (size_t)sctx->cnt * sizeof(uint32_t)) <
            (size_t)sctx->cnt * sizeof(uint32_t)) {
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }

    for (di = 0u; di < sctx->cnt; ++di) {
        if (di == sctx->plan.entry_idx) {
            for (si = 0u; si < n_segs; ++si) {
                if (segs[si].words > (1u << 20)) {
                    return orig_fn(a0, a1, a2, a3, a4, a5);
                }
                out_ptrs[out_n]  = segs[si].va;
                out_sizes[out_n] = sctx->par_is_bytes ? (segs[si].words << 2) : segs[si].words;
                out_n++;
            }
        } else {
            memcpy(&out_ptrs[out_n],
                   (const void *)(uintptr_t)(sctx->par_ptrs_va + (uint64_t)di * sizeof(uint64_t)),
                   sizeof(uint64_t));
            memcpy(&out_sizes[out_n],
                   (const void *)(uintptr_t)(sctx->par_sizes_va + (uint64_t)di * sizeof(uint32_t)),
                   sizeof(uint32_t));
            out_n++;
        }
        if (want_app && di == app_match_idx) {
            app_out_idx      = out_n;
            out_ptrs[out_n]  = app_va;
            out_sizes[out_n] = sctx->par_is_bytes ? (app_wc << 2) : app_wc;
            out_n++;
        }
    }

    if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 30)) == 0u) {
        OptiSharedState *shm_sf = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm_sf) {
            opti_probe_log_split_fire(shm_sf, sctx->lay, sctx->plan.site.call_depth,
                                      n_segs, sctx->plan.our_ib_words, sctx->plan.skip_orig, 0u);
        }
    }

    /* Single atomic call when out_n <= 128; sequential FIFO chunks above 128 with suffix completion */
    {
        uint32_t off          = 0u;
        int64_t  rc_first_err = 0;
        while (off < out_n) {
            uint32_t chunk = out_n - off;
            int64_t  r;
            if (chunk > OPTI_PROBE_SPLIT_SUBMIT_CHUNK) {
                chunk = OPTI_PROBE_SPLIT_SUBMIT_CHUNK;
            }
            r = orig_fn((uint64_t)(uintptr_t)(out_ptrs + off),
                        (uint64_t)(uintptr_t)(out_sizes + off),
                        (uint64_t)chunk,
                        a3, a4, a5);
            if (want_app && app_out_idx >= off && app_out_idx < off + chunk && app_emitted_out) {
                *app_emitted_out = (r == 0) ? 1 : -1;
            }
            if (r != 0) {
                __atomic_store_n(&g_probe_live.split_faulted, 1u, __ATOMIC_RELEASE);
                if (rc_first_err == 0) {
                    rc_first_err = r;
                }
                if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 31)) == 0u) {
                    OptiSharedState *shm_se = (OptiSharedState *)__atomic_load_n(
                        &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                    if (shm_se) {
                        opti_probe_log_split_err(shm_se, sctx->lay, off, n_segs, 0u, r);
                    }
                }
            }
            off += chunk;
        }
        return rc_first_err;
    }
}

static __attribute__((noinline)) int64_t
opti_probe_submit_split_descs(OptiProbeMultiDcbSubmitFn      orig_fn,
                              const OptiProbeSubmitSplitCtx *sctx,
                              int                            inline_app,
                              uint32_t                       app_match_idx,
                              uint64_t                       app_va,
                              uint32_t                       app_wc,
                              int                           *app_emitted_out,
                              uint64_t a0, uint64_t a1, uint64_t a2,
                              uint64_t a3, uint64_t a4, uint64_t a5) {
    OptiProbeIbSeg *segs    = g_split_stage.segs;
    uint8_t        *out_buf = g_split_stage.out_buf;
    uint32_t        n_segs;
    uint32_t        out_n       = 0u;
    uint32_t        app_out_idx = 0xFFFFFFFFu;
    uint32_t        st;
    uint32_t        di;
    uint32_t        si;
    int             want_app    = 0;

    if (app_emitted_out) {
        *app_emitted_out = 0;
    }
    if (!orig_fn || !sctx ||
        (sctx->lay != OPTI_LAY_A && sctx->lay != OPTI_LAY_B &&
         sctx->lay != OPTI_LAY_D_A0 && sctx->lay != OPTI_LAY_D_A1) ||
        (sctx->stride != 16u && sctx->stride != 24u && sctx->stride != 32u) ||
        sctx->cnt == 0u || sctx->cnt > 64u ||
        sctx->plan.entry_idx >= sctx->cnt ||
        sctx->arr_va == 0u) {
        return orig_fn ? orig_fn(a0, a1, a2, a3, a4, a5) : 0;
    }
    st       = (uint32_t)sctx->stride;
    want_app = (inline_app && app_va != 0u && app_wc > 0u && app_match_idx < sctx->cnt) ? 1 : 0;
    n_segs   = opti_probe_expand_split_segs(&sctx->plan, segs);
    if (n_segs == 0u || (sctx->cnt - 1u + n_segs + (uint32_t)want_app) > OPTI_PROBE_SPLIT_MAX_BATCH) {
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }
    if (opti_mem_readable_span(sctx->arr_va, (size_t)sctx->cnt * (size_t)st) <
        (size_t)sctx->cnt * (size_t)st) {
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }

    for (di = 0u; di < sctx->cnt; ++di) {
        const uint8_t *src_e = (const uint8_t *)(uintptr_t)(sctx->arr_va + (uint64_t)di * (uint64_t)st);
        if (di == sctx->plan.entry_idx) {
            for (si = 0u; si < n_segs; ++si) {
                uint8_t *dst_e = out_buf + (size_t)out_n * (size_t)st;
                memcpy(dst_e, src_e, (size_t)st);
                memcpy(dst_e, &segs[si].va, sizeof(uint64_t));
                memcpy(dst_e + 8u, &segs[si].words, sizeof(uint32_t));
                out_n++;
            }
        } else {
            memcpy(out_buf + (size_t)out_n * (size_t)st, src_e, (size_t)st);
            out_n++;
        }
        if (want_app && di == app_match_idx) {
            uint8_t *dst_e = out_buf + (size_t)out_n * (size_t)st;
            app_out_idx    = out_n;
            memcpy(dst_e, src_e, (size_t)st);
            memcpy(dst_e, &app_va, sizeof(uint64_t));
            memcpy(dst_e + 8u, &app_wc, sizeof(uint32_t));
            out_n++;
        }
    }

    if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 30)) == 0u) {
        OptiSharedState *shm_sf = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm_sf) {
            uint32_t dflags = 0u;
            memcpy(&dflags,
                   (const uint8_t *)(uintptr_t)(sctx->arr_va + (uint64_t)sctx->plan.entry_idx * (uint64_t)st) + 12u,
                   sizeof(dflags));
            opti_probe_log_split_fire(shm_sf, sctx->lay, sctx->plan.site.call_depth,
                                      n_segs, sctx->plan.our_ib_words, sctx->plan.skip_orig, dflags);
        }
    }

    {
        uint32_t off          = 0u;
        int64_t  rc_first_err = 0;
        while (off < out_n) {
            uint32_t       chunk    = out_n - off;
            const uint64_t chunk_va = (uint64_t)(uintptr_t)(out_buf + (size_t)off * (size_t)st);
            int64_t        r;
            if (chunk > OPTI_PROBE_SPLIT_SUBMIT_CHUNK) {
                chunk = OPTI_PROBE_SPLIT_SUBMIT_CHUNK;
            }
            if (sctx->lay == OPTI_LAY_A) {
                r = orig_fn(chunk_va, (uint64_t)chunk, a2, a3, a4, a5);
            } else if (sctx->lay == OPTI_LAY_B) {
                r = orig_fn((uint64_t)chunk, chunk_va, a2, a3, a4, a5);
            } else if (sctx->lay == OPTI_LAY_D_A0) {
                r = orig_fn(chunk_va, a1, (uint64_t)chunk, a3, a4, a5);
            } else {
                r = orig_fn(a0, chunk_va, (uint64_t)chunk, a3, a4, a5);
            }
            if (want_app && app_out_idx >= off && app_out_idx < off + chunk && app_emitted_out) {
                *app_emitted_out = (r == 0) ? 1 : -1;
            }
            if (r != 0) {
                __atomic_store_n(&g_probe_live.split_faulted, 1u, __ATOMIC_RELEASE);
                if (rc_first_err == 0) {
                    rc_first_err = r;
                }
                if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 31)) == 0u) {
                    OptiSharedState *shm_se = (OptiSharedState *)__atomic_load_n(
                        &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                    if (shm_se) {
                        opti_probe_log_split_err(shm_se, sctx->lay, off, n_segs, 0u, r);
                    }
                }
            }
            off += chunk;
        }
        return rc_first_err;
    }
}

static __attribute__((noinline)) int64_t
opti_probe_submit_split_single(OptiProbeMultiDcbSubmitFn      orig_fn,
                               const OptiProbeSubmitSplitCtx *sctx,
                               uint64_t a0, uint64_t a1, uint64_t a2,
                               uint64_t a3, uint64_t a4, uint64_t a5) {
    OptiProbeIbSeg *segs = g_split_stage.segs;
    uint64_t       desc_buf[4]; /* Preserves up to 32 B of SceAgcSubmitDesc metadata */
    uint32_t       n_segs;
    uint32_t       si;
    int64_t        rc_first_err = 0;

    if (!orig_fn || !sctx ||
        (sctx->lay != OPTI_LAY_S16 &&
         sctx->lay != OPTI_LAY_S_Q16 &&
         sctx->lay != OPTI_LAY_S_DIR &&
         sctx->lay != OPTI_LAY_S_QDIR)) {
        return orig_fn ? orig_fn(a0, a1, a2, a3, a4, a5) : 0;
    }
    n_segs = opti_probe_expand_split_segs(&sctx->plan, segs);
    /* Fail closed on multi-hop IB1 chains (> 6 segs) in single-DCB layouts so we never
     * shatter a chained UE5 DCB into dozens of separate driver kicks! */
    if (n_segs == 0u || n_segs > 6u) {
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }

    memset(desc_buf, 0, sizeof(desc_buf));
    if (sctx->lay == OPTI_LAY_S16 || sctx->lay == OPTI_LAY_S_Q16) {
        const uint64_t src_desc = (sctx->lay == OPTI_LAY_S_Q16) ? a1 : a0;
        if (src_desc != 0u && (src_desc & 3u) == 0u) {
            const size_t span = opti_mem_readable_span(src_desc, sizeof(desc_buf));
            if (span >= sizeof(desc_buf)) {
                memcpy(desc_buf, (const void *)(uintptr_t)src_desc, sizeof(desc_buf));
            } else if (span >= 16u) {
                memcpy(desc_buf, (const void *)(uintptr_t)src_desc, 16u);
            }
        }
    }

    if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 30)) == 0u) {
        OptiSharedState *shm_sf = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm_sf) {
            uint32_t dflags = 0u;
            memcpy(&dflags, ((const uint8_t *)desc_buf) + 12u, sizeof(dflags));
            opti_probe_log_split_fire(shm_sf, sctx->lay, sctx->plan.site.call_depth,
                                      n_segs, sctx->plan.our_ib_words, sctx->plan.skip_orig, dflags);
        }
    }

    /* Suffix-completion guarantee: always submit every segment in FIFO order so game
     * completion fences and flips never stall even if an intermediate call returns non-zero.
     * On a single coalesced IB1 failure, fail-closed disarm future splits and immediately submit
     * the untouched original DCB so the game frame is never lost! */
    for (si = 0u; si < n_segs; ++si) {
        const uint8_t is_our = (segs[si].va == sctx->plan.our_ib_va && !sctx->plan.coalesced) ? 1u : 0u;
        int64_t       r;
        if (sctx->lay == OPTI_LAY_S16) {
            const uint32_t wc_seg = segs[si].words;
            desc_buf[0] = segs[si].va;
            memcpy(((uint8_t *)desc_buf) + 8u, &wc_seg, sizeof(wc_seg));
            r = orig_fn((uint64_t)(uintptr_t)desc_buf, a1, a2, a3, a4, a5);
        } else if (sctx->lay == OPTI_LAY_S_Q16) {
            const uint32_t wc_seg = segs[si].words;
            desc_buf[0] = segs[si].va;
            memcpy(((uint8_t *)desc_buf) + 8u, &wc_seg, sizeof(wc_seg));
            r = orig_fn(a0, (uint64_t)(uintptr_t)desc_buf, a2, a3, a4, a5);
        } else if (sctx->lay == OPTI_LAY_S_DIR) {
            uint64_t sz = sctx->par_is_bytes ? ((uint64_t)segs[si].words << 2)
                                             : (uint64_t)segs[si].words;
            r = orig_fn(segs[si].va, sz, a2, a3, a4, a5);
        } else {
            uint64_t sz = sctx->par_is_bytes ? ((uint64_t)segs[si].words << 2)
                                             : (uint64_t)segs[si].words;
            r = orig_fn(a0, segs[si].va, sz, a3, a4, a5);
        }
        if (r != 0) {
            __atomic_store_n(&g_probe_live.split_faulted, 1u, __ATOMIC_RELEASE);
            if ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & (1u << 31)) == 0u) {
                OptiSharedState *shm_se = (OptiSharedState *)__atomic_load_n(
                    &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
                if (shm_se) {
                    opti_probe_log_split_err(shm_se, sctx->lay, si, n_segs,
                                             (segs[si].va == sctx->plan.our_ib_va) ? 1u : 0u, r);
                }
            }
            if (n_segs == 1u && sctx->plan.coalesced != 0u) {
                return orig_fn(a0, a1, a2, a3, a4, a5);
            }
            if (!is_our && rc_first_err == 0) {
                rc_first_err = r;
            }
        }
    }
    return rc_first_err;
}

static int opti_probe_fg_append_is_active(OptiFgSubmitAppendFn *cb_out, void **user_out) {
    const uintptr_t flag_va = __atomic_load_n(&g_probe_fg_append_flag_va, __ATOMIC_ACQUIRE);
    uint64_t        cb_va;
    if (flag_va == 0u ||
        __atomic_load_n((const volatile uint8_t *)flag_va, __ATOMIC_ACQUIRE) == 0u) {
        return 0;
    }
    cb_va = __atomic_load_n(&g_probe_fg_append_cb_va, __ATOMIC_ACQUIRE);
    if (cb_va == 0u) {
        return 0;
    }
    *cb_out   = (OptiFgSubmitAppendFn)(uintptr_t)cb_va;
    *user_out = (void *)__atomic_load_n(&g_probe_fg_append_user_va, __ATOMIC_ACQUIRE);
    return 1;
}

static int opti_probe_fg_append_match_chain(uint64_t              va,
                                            uint32_t              wc,
                                            OptiFgSubmitAppendFn  app_cb,
                                            void                 *app_user,
                                            uint64_t             *app_va_out,
                                            uint32_t             *app_wc_out) {
    uint64_t seen[16];
    uint32_t seen_n      = 0u;
    uint32_t total_words = 0u;
    uint32_t hops;
    int      r;

    if (!app_cb || va == 0u || (va & 3u) != 0u || wc == 0u || wc > (1u << 20)) {
        return 0;
    }
    /* Fast path: check chunk 0 first (zero PM4 walk for unchained present DCBs!) */
    r = app_cb(app_user, va, wc, app_va_out, app_wc_out);
    if (r != 0) {
        return (r > 0) ? 1 : -1;
    }

    /* Bounded read-only IB1 CHAIN matcher (<=16 hops, O(1) tail probe + <=65536w fallback walk) */
    seen[seen_n++] = va;
    for (hops = 0u; hops < 16u; ++hops) {
        uint64_t next_va = 0u;
        uint32_t next_wc = 0u;
        uint32_t s;

        /* O(1) tail-CHAIN fast probe: Sony AGC places PKT3_INDIRECT_BUFFER(CHAIN) at the chunk
         * tail (optionally padded with Type-2 or 1-dword Type-3 NOPs). Handles >=64 KiB chunks
         * across all 16 hops in <=32 WC reads! */
        if (wc >= 4u) {
            const uint32_t tail_n   = (wc > 32u) ? 32u : wc;
            const uint32_t tail_off = wc - tail_n;
            const uint64_t tail_va  = va + (uint64_t)tail_off * sizeof(uint32_t);
            const size_t   tail_req = (size_t)tail_n * sizeof(uint32_t);
            if (tail_va >= va && opti_mem_readable_span(tail_va, tail_req) >= tail_req) {
                const uint32_t *tail = (const uint32_t *)(uintptr_t)tail_va;
                uint32_t        end  = tail_n;
                while (end > 0u &&
                       ((tail[end - 1u] >> 30) == 2u ||
                        (tail[end - 1u] & ~2u) == 0xFFFF1000u)) {
                    end--;
                }
                if (end >= 4u) {
                    const uint32_t k   = end - 4u;
                    const uint32_t hdr = tail[k];
                    if (((hdr & ~2u) == 0xC0023F00u || (hdr & ~2u) == 0xC0023300u) &&
                        (tail[k + 1u] & 3u) == 0u &&
                        (tail[k + 2u] & 0xFFFF0000u) == 0u &&
                        (((tail[k + 3u] >> 20) & 1u) != 0u)) {
                        const uint64_t cand_va =
                            ((uint64_t)(tail[k + 2u] & 0xFFFFu) << 32) |
                            (uint64_t)(tail[k + 1u] & ~3u);
                        const uint32_t cand_wc = tail[k + 3u] & 0xFFFFFu;
                        if (cand_va != 0u && cand_wc > 0u && cand_wc <= (1u << 20) &&
                            opti_mem_is_plausible_addr(cand_va) &&
                            opti_mem_readable_span(cand_va, 4u * sizeof(uint32_t)) >= 4u * sizeof(uint32_t)) {
                            next_va = cand_va;
                            next_wc = cand_wc;
                        }
                    }
                }
            }
        }

        /* Fallback bounded forward PM4 walk when CHAIN is followed by >28 trailing NOPs */
        if (next_va == 0u && total_words < 65536u) {
            const uint32_t  rem     = 65536u - total_words;
            uint32_t        scan_wc = (wc > rem) ? rem : wc;
            size_t          span_b;
            uint32_t        safe_wc;
            const uint32_t *words;
            uint32_t        i = 0u;
            if (scan_wc > 32768u) {
                scan_wc = 32768u;
            }
            span_b  = opti_mem_readable_span(va, (size_t)scan_wc * sizeof(uint32_t));
            safe_wc = (uint32_t)(span_b / sizeof(uint32_t));
            if (safe_wc < 4u) {
                break;
            }
            words = (const uint32_t *)(uintptr_t)va;
            while (i < safe_wc) {
                const uint32_t hdr  = words[i];
                const uint32_t type = hdr >> 30;
                if (type == 2u) {
                    i++;
                    continue;
                }
                if (type == 3u) {
                    const uint32_t op   = (hdr >> 8) & 0xFFu;
                    const uint32_t size = ((hdr >> 16) & 0x3FFFu) + 2u;
                    if ((hdr & ~2u) == 0xFFFF1000u) {
                        i++;
                        continue;
                    }
                    if (size > safe_wc - i) {
                        break;
                    }
                    if ((op == OPTI_PM4_OP_INDIRECT_BUF0 || op == OPTI_PM4_OP_INDIRECT_BUF1) &&
                        size >= 4u && (((words[i + 3u] >> 20) & 1u) != 0u)) {
                        next_va = ((uint64_t)(words[i + 2u] & 0xFFFFu) << 32) |
                                  (uint64_t)(words[i + 1u] & ~3u);
                        next_wc = words[i + 3u] & 0xFFFFFu;
                        break;
                    }
                    i += size;
                    continue;
                }
                if (type == 0u) {
                    const uint32_t size = ((hdr >> 16) & 0x3FFFu) + 2u;
                    if (size > safe_wc - i) {
                        break;
                    }
                    i += size;
                } else {
                    break;
                }
            }
            total_words += i;
        }

        if (next_va == 0u || (next_va & 3u) != 0u || next_wc == 0u ||
            next_wc > (1u << 20) || !opti_mem_is_plausible_addr(next_va)) {
            break;
        }
        for (s = 0u; s < seen_n; ++s) {
            if (seen[s] == next_va) {
                next_va = 0u;
                break;
            }
        }
        if (next_va == 0u) {
            break;
        }
        if (seen_n < 16u) {
            seen[seen_n++] = next_va;
        }
        r = app_cb(app_user, next_va, next_wc, app_va_out, app_wc_out);
        if (r != 0) {
            return (r > 0) ? 1 : -1;
        }
        va = next_va;
        wc = next_wc;
    }
    return 0;
}

static int opti_probe_extract_single_dcb_fast(uint64_t  a0,
                                              uint64_t  a1,
                                              uint64_t  a2,
                                              uint8_t  *lay_out,
                                              uint8_t  *is_bytes_out,
                                              uint64_t *va_out,
                                              uint32_t *wc_out) {
    /* lay_slot = (is_acb ? 2 : 0) | (is_single ? 1 : 0) -> single DCB is slot 1 */
    const uint32_t cached = __atomic_load_n(&g_probe_live.lay_cache[1], __ATOMIC_ACQUIRE);
    *lay_out      = OPTI_LAY_NONE;
    *is_bytes_out = 0u;
    *va_out       = 0u;
    *wc_out       = 0u;

    if ((cached >> 24) != 0u) {
        const uint8_t c_lay      = (uint8_t)(cached & 0xFFu);
        const uint8_t c_is_bytes = (uint8_t)((cached >> 16) & 1u);
        if (c_lay == OPTI_LAY_S16 || c_lay == OPTI_LAY_S_Q16) {
            const uint64_t a_va = (c_lay == OPTI_LAY_S_Q16) ? a1 : a0;
            if ((c_lay == OPTI_LAY_S16 || a0 <= 0xFFFFu) &&
                a_va != 0u && (a_va & 3u) == 0u &&
                opti_mem_is_plausible_addr(a_va) &&
                opti_mem_readable_span(a_va, 16u) >= 16u) {
                uint64_t ptr0 = 0u;
                uint32_t wc0  = 0u;
                memcpy(&ptr0, (const void *)(uintptr_t)a_va, sizeof(ptr0));
                memcpy(&wc0, (const void *)(uintptr_t)(a_va + 8u), sizeof(wc0));
                if (ptr0 != 0u && (ptr0 & 3u) == 0u && opti_mem_is_plausible_addr(ptr0) &&
                    opti_probe_try_pm4_entry(ptr0, 1u, NULL) &&
                    wc0 > 0u && wc0 <= (1u << 20)) {
                    *lay_out = c_lay;
                    *va_out  = ptr0;
                    *wc_out  = wc0;
                    return 1;
                }
            }
        } else if (c_lay == OPTI_LAY_S_DIR || c_lay == OPTI_LAY_S_QDIR) {
            const uint64_t s_va = (c_lay == OPTI_LAY_S_QDIR) ? a1 : a0;
            const uint64_t r_sz = (c_lay == OPTI_LAY_S_QDIR) ? a2 : a1;
            if ((c_lay == OPTI_LAY_S_DIR || a0 <= 0xFFFFu) &&
                s_va != 0u && (s_va & 3u) == 0u &&
                r_sz > 0u && r_sz <= (4u << 20) &&
                (!c_is_bytes || (r_sz & 3u) == 0u)) {
                const uint32_t wc0 = c_is_bytes ? (uint32_t)(r_sz >> 2) : (uint32_t)r_sz;
                if (wc0 > 0u && wc0 <= (1u << 20)) {
                    *lay_out      = c_lay;
                    *is_bytes_out = c_is_bytes;
                    *va_out       = s_va;
                    *wc_out       = wc0;
                    return 1;
                }
            }
        }
    }

    /* Fallback when Upscaler == OFF never populated lay_cache[1]: zero-PM4-walk header peek */
    if (a0 != 0u && (a0 & 3u) == 0u && opti_mem_is_plausible_addr(a0) &&
        opti_mem_readable_span(a0, 16u) >= 16u) {
        uint64_t ptr0 = 0u;
        uint32_t wc0  = 0u;
        memcpy(&ptr0, (const void *)(uintptr_t)a0, sizeof(ptr0));
        memcpy(&wc0, (const void *)(uintptr_t)(a0 + 8u), sizeof(wc0));
        if (ptr0 != 0u && (ptr0 & 3u) == 0u && opti_mem_is_plausible_addr(ptr0) &&
            opti_probe_try_pm4_entry(ptr0, 1u, NULL) &&
            wc0 > 0u && wc0 <= (1u << 20)) {
            *lay_out = OPTI_LAY_S16;
            *va_out  = ptr0;
            *wc_out  = wc0;
            return 1;
        }
    }
    if (a0 <= 0xFFFFu && a1 != 0u && (a1 & 3u) == 0u && opti_mem_is_plausible_addr(a1) &&
        opti_mem_readable_span(a1, 16u) >= 16u) {
        uint64_t ptr0 = 0u;
        uint32_t wc0  = 0u;
        memcpy(&ptr0, (const void *)(uintptr_t)a1, sizeof(ptr0));
        memcpy(&wc0, (const void *)(uintptr_t)(a1 + 8u), sizeof(wc0));
        if (ptr0 != 0u && (ptr0 & 3u) == 0u && opti_mem_is_plausible_addr(ptr0) &&
            opti_probe_try_pm4_entry(ptr0, 1u, NULL) &&
            wc0 > 0u && wc0 <= (1u << 20)) {
            *lay_out = OPTI_LAY_S_Q16;
            *va_out  = ptr0;
            *wc_out  = wc0;
            return 1;
        }
    }
    if (a0 <= 0xFFFFu && a1 != 0u && (a1 & 3u) == 0u && opti_mem_is_plausible_addr(a1) &&
        a2 > 0u && a2 <= (4u << 20)) {
        const uint32_t raw_sz = (uint32_t)a2;
        uint8_t        is_b   = (raw_sz > (1u << 20)) ? 1u : 0u;
        uint32_t       wc0    = is_b ? (raw_sz >> 2) : raw_sz;
        if (!is_b && raw_sz >= 4u && (raw_sz & 3u) == 0u &&
            !opti_probe_pm4_stream_ends_clean(a1, raw_sz) &&
            opti_probe_pm4_stream_ends_clean(a1, raw_sz >> 2)) {
            is_b = 1u;
            wc0  = raw_sz >> 2;
        }
        if (wc0 > 0u && wc0 <= (1u << 20)) {
            *lay_out      = OPTI_LAY_S_QDIR;
            *is_bytes_out = is_b;
            *va_out       = a1;
            *wc_out       = wc0;
            return 1;
        }
    }
    if (a0 != 0u && (a0 & 3u) == 0u && opti_mem_is_plausible_addr(a0) &&
        a1 > 0u && a1 <= (4u << 20)) {
        const uint32_t raw_sz = (uint32_t)a1;
        uint8_t        is_b   = (raw_sz > (1u << 20)) ? 1u : 0u;
        uint32_t       wc0    = is_b ? (raw_sz >> 2) : raw_sz;
        if (!is_b && raw_sz >= 4u && (raw_sz & 3u) == 0u &&
            !opti_probe_pm4_stream_ends_clean(a0, raw_sz) &&
            opti_probe_pm4_stream_ends_clean(a0, raw_sz >> 2)) {
            is_b = 1u;
            wc0  = raw_sz >> 2;
        }
        if (wc0 > 0u && wc0 <= (1u << 20)) {
            *lay_out      = OPTI_LAY_S_DIR;
            *is_bytes_out = is_b;
            *va_out       = a0;
            *wc_out       = wc0;
            return 1;
        }
    }
    return 0;
}

static __attribute__((noinline)) int64_t
opti_probe_submit_fg_append_single(OptiProbeMultiDcbSubmitFn orig_fn,
                                   uint8_t                   lay,
                                   uint8_t                   is_bytes,
                                   uint64_t                  app_va,
                                   uint32_t                  app_wc,
                                   uint64_t a0, uint64_t a1, uint64_t a2,
                                   uint64_t a3, uint64_t a4, uint64_t a5) {
    uint64_t desc_buf[4];
    memset(desc_buf, 0, sizeof(desc_buf));
    if (lay == OPTI_LAY_S16 || lay == OPTI_LAY_S_Q16) {
        const uint64_t src_desc = (lay == OPTI_LAY_S_Q16) ? a1 : a0;
        if (src_desc != 0u && (src_desc & 3u) == 0u) {
            const size_t span = opti_mem_readable_span(src_desc, sizeof(desc_buf));
            if (span >= sizeof(desc_buf)) {
                memcpy(desc_buf, (const void *)(uintptr_t)src_desc, sizeof(desc_buf));
            } else if (span >= 16u) {
                memcpy(desc_buf, (const void *)(uintptr_t)src_desc, 16u);
            }
        }
        desc_buf[0] = app_va;
        memcpy(((uint8_t *)desc_buf) + 8u, &app_wc, sizeof(app_wc));
        if (lay == OPTI_LAY_S16) {
            return orig_fn((uint64_t)(uintptr_t)desc_buf, a1, a2, a3, a4, a5);
        }
        return orig_fn(a0, (uint64_t)(uintptr_t)desc_buf, a2, a3, a4, a5);
    }
    if (lay == OPTI_LAY_S_DIR) {
        const uint64_t sz = is_bytes ? ((uint64_t)app_wc << 2) : (uint64_t)app_wc;
        return orig_fn(app_va, sz, a2, a3, a4, a5);
    }
    if (lay == OPTI_LAY_S_QDIR) {
        const uint64_t sz = is_bytes ? ((uint64_t)app_wc << 2) : (uint64_t)app_wc;
        return orig_fn(a0, app_va, sz, a3, a4, a5);
    }
    return -1;
}

static __attribute__((noinline)) int64_t
opti_probe_submit_multi_append_one(OptiProbeMultiDcbSubmitFn orig_fn,
                                   uint8_t                   lay,
                                   uint8_t                   is_bytes,
                                   uint8_t                   stride,
                                   uint32_t                  match_idx,
                                   uint64_t                  arr_va,
                                   uint64_t                  app_va,
                                   uint32_t                  app_wc,
                                   OptiFgSubmitAppendFn      app_cb,
                                   void                     *app_user,
                                   uint64_t a0, uint64_t a1, uint64_t a2,
                                   uint64_t a3, uint64_t a4, uint64_t a5) {
    int64_t r = -1;
    if (lay == OPTI_LAY_D_PAR) {
        uint64_t p1 = app_va;
        uint32_t s1 = is_bytes ? (app_wc << 2) : app_wc;
        r = orig_fn((uint64_t)(uintptr_t)&p1, (uint64_t)(uintptr_t)&s1, 1u, a3, a4, a5);
    } else if (lay == OPTI_LAY_E_QPAR) {
        uint64_t p1 = app_va;
        uint32_t s1 = is_bytes ? (app_wc << 2) : app_wc;
        r = orig_fn(a0, (uint64_t)(uintptr_t)&p1, (uint64_t)(uintptr_t)&s1, 1u, a4, a5);
    } else if ((lay == OPTI_LAY_A || lay == OPTI_LAY_B ||
                lay == OPTI_LAY_D_A0 || lay == OPTI_LAY_D_A1) &&
               (stride == 16u || stride == 24u || stride == 32u)) {
        uint8_t        one_desc[32];
        const uint64_t out_va = (uint64_t)(uintptr_t)one_desc;
        const uint64_t src_va = (arr_va != 0u)
                                    ? (arr_va + (uint64_t)match_idx * (uint64_t)stride)
                                    : 0u;
        memset(one_desc, 0, sizeof(one_desc));
        if (src_va != 0u && opti_mem_readable_span(src_va, (size_t)stride) >= (size_t)stride) {
            memcpy(one_desc, (const void *)(uintptr_t)src_va, (size_t)stride);
        }
        memcpy(one_desc, &app_va, sizeof(uint64_t));
        memcpy(one_desc + 8u, &app_wc, sizeof(uint32_t));
        if (lay == OPTI_LAY_A) {
            r = orig_fn(out_va, 1u, a2, a3, a4, a5);
        } else if (lay == OPTI_LAY_B) {
            r = orig_fn(1u, out_va, a2, a3, a4, a5);
        } else if (lay == OPTI_LAY_D_A0) {
            r = orig_fn(out_va, a1, 1u, a3, a4, a5);
        } else {
            r = orig_fn(a0, out_va, 1u, a3, a4, a5);
        }
    }
    if (r != 0 && app_cb) {
        (void)app_cb(app_user, app_va, 0u, NULL, NULL);
    }
    return r;
}

static __attribute__((noinline)) int64_t
opti_probe_submit_multi_with_append(OptiProbeMultiDcbSubmitFn orig_fn,
                                    uint8_t                   lay,
                                    uint8_t                   is_bytes,
                                    uint8_t                   stride,
                                    uint32_t                  cnt,
                                    uint32_t                  match_idx,
                                    uint64_t                  arr_va,
                                    uint64_t                  par_ptrs_va,
                                    uint64_t                  par_sizes_va,
                                    uint64_t                  app_va,
                                    uint32_t                  app_wc,
                                    OptiFgSubmitAppendFn      app_cb,
                                    void                     *app_user,
                                    uint64_t a0, uint64_t a1, uint64_t a2,
                                    uint64_t a3, uint64_t a4, uint64_t a5) {
    if (cnt == 0u || cnt > 256u || match_idx >= cnt) {
        if (app_cb) {
            (void)app_cb(app_user, app_va, 0u, NULL, NULL);
        }
        return orig_fn(a0, a1, a2, a3, a4, a5);
    }
    /* Large multi-DCB batches (65..256): avoid >8 KiB stack copy by submitting prefix/orig
     * directly from caller arrays, appending our single FG IB, and submitting any suffix. */
    if (cnt > 64u || (cnt + 1u) > OPTI_PROBE_FG_APPEND_MAX_BATCH) {
        const int ok_par  = ((lay == OPTI_LAY_D_PAR || lay == OPTI_LAY_E_QPAR) &&
                             par_ptrs_va != 0u && par_sizes_va != 0u)
                                ? 1
                                : 0;
        const int ok_desc = ((lay == OPTI_LAY_A || lay == OPTI_LAY_B ||
                              lay == OPTI_LAY_D_A0 || lay == OPTI_LAY_D_A1) &&
                             (stride == 16u || stride == 24u || stride == 32u) &&
                             arr_va != 0u)
                                ? 1
                                : 0;
        if (!ok_par && !ok_desc) {
            if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            return orig_fn(a0, a1, a2, a3, a4, a5);
        }
        if (match_idx + 1u == cnt) {
            const int64_t r = orig_fn(a0, a1, a2, a3, a4, a5);
            if (r != 0) {
                if (app_cb) {
                    (void)app_cb(app_user, app_va, 0u, NULL, NULL);
                }
                return r;
            }
            (void)opti_probe_submit_multi_append_one(orig_fn, lay, is_bytes, stride, match_idx, arr_va,
                                                     app_va, app_wc, app_cb, app_user,
                                                     a0, a1, a2, a3, a4, a5);
            return r;
        }
        {
            const uint32_t pre_n = match_idx + 1u;
            const uint32_t suf_n = cnt - pre_n;
            int64_t        r_pre = -1;
            int64_t        r_suf = 0;
            if (lay == OPTI_LAY_D_PAR) {
                r_pre = orig_fn(par_ptrs_va, par_sizes_va, (uint64_t)pre_n, a3, a4, a5);
            } else if (lay == OPTI_LAY_E_QPAR) {
                r_pre = orig_fn(a0, par_ptrs_va, par_sizes_va, (uint64_t)pre_n, a4, a5);
            } else if (lay == OPTI_LAY_A) {
                r_pre = orig_fn(arr_va, (uint64_t)pre_n, a2, a3, a4, a5);
            } else if (lay == OPTI_LAY_B) {
                r_pre = orig_fn((uint64_t)pre_n, arr_va, a2, a3, a4, a5);
            } else if (lay == OPTI_LAY_D_A0) {
                r_pre = orig_fn(arr_va, a1, (uint64_t)pre_n, a3, a4, a5);
            } else {
                r_pre = orig_fn(a0, arr_va, (uint64_t)pre_n, a3, a4, a5);
            }
            if (r_pre != 0) {
                if (app_cb) {
                    (void)app_cb(app_user, app_va, 0u, NULL, NULL);
                }
                return r_pre;
            }
            (void)opti_probe_submit_multi_append_one(orig_fn, lay, is_bytes, stride, match_idx, arr_va,
                                                     app_va, app_wc, app_cb, app_user,
                                                     a0, a1, a2, a3, a4, a5);
            if (lay == OPTI_LAY_D_PAR) {
                r_suf = orig_fn(par_ptrs_va + (uint64_t)pre_n * sizeof(uint64_t),
                                par_sizes_va + (uint64_t)pre_n * sizeof(uint32_t),
                                (uint64_t)suf_n, a3, a4, a5);
            } else if (lay == OPTI_LAY_E_QPAR) {
                r_suf = orig_fn(a0,
                                par_ptrs_va + (uint64_t)pre_n * sizeof(uint64_t),
                                par_sizes_va + (uint64_t)pre_n * sizeof(uint32_t),
                                (uint64_t)suf_n, a4, a5);
            } else if (lay == OPTI_LAY_A) {
                r_suf = orig_fn(arr_va + (uint64_t)pre_n * (uint64_t)stride,
                                (uint64_t)suf_n, a2, a3, a4, a5);
            } else if (lay == OPTI_LAY_B) {
                r_suf = orig_fn((uint64_t)suf_n,
                                arr_va + (uint64_t)pre_n * (uint64_t)stride, a2, a3, a4, a5);
            } else if (lay == OPTI_LAY_D_A0) {
                r_suf = orig_fn(arr_va + (uint64_t)pre_n * (uint64_t)stride,
                                a1, (uint64_t)suf_n, a3, a4, a5);
            } else {
                r_suf = orig_fn(a0,
                                arr_va + (uint64_t)pre_n * (uint64_t)stride,
                                (uint64_t)suf_n, a3, a4, a5);
            }
            return r_suf;
        }
    }
    if ((lay == OPTI_LAY_D_PAR || lay == OPTI_LAY_E_QPAR) &&
        par_ptrs_va != 0u && par_sizes_va != 0u) {
        uint64_t out_ptrs[OPTI_PROBE_FG_APPEND_MAX_BATCH];
        uint32_t out_sizes[OPTI_PROBE_FG_APPEND_MAX_BATCH];
        uint32_t out_n = 0u;
        uint32_t di;
        int64_t  r;
        if (opti_mem_readable_span(par_ptrs_va, (size_t)cnt * sizeof(uint64_t)) <
                (size_t)cnt * sizeof(uint64_t) ||
            opti_mem_readable_span(par_sizes_va, (size_t)cnt * sizeof(uint32_t)) <
                (size_t)cnt * sizeof(uint32_t)) {
            if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            return orig_fn(a0, a1, a2, a3, a4, a5);
        }
        for (di = 0u; di < cnt; ++di) {
            memcpy(&out_ptrs[out_n],
                   (const void *)(uintptr_t)(par_ptrs_va + (uint64_t)di * sizeof(uint64_t)),
                   sizeof(uint64_t));
            memcpy(&out_sizes[out_n],
                   (const void *)(uintptr_t)(par_sizes_va + (uint64_t)di * sizeof(uint32_t)),
                   sizeof(uint32_t));
            out_n++;
            if (di == match_idx) {
                out_ptrs[out_n]  = app_va;
                out_sizes[out_n] = is_bytes ? (app_wc << 2) : app_wc;
                out_n++;
            }
        }
        r = (lay == OPTI_LAY_E_QPAR)
                ? orig_fn(a0,
                          (uint64_t)(uintptr_t)out_ptrs,
                          (uint64_t)(uintptr_t)out_sizes,
                          (uint64_t)out_n, a4, a5)
                : orig_fn((uint64_t)(uintptr_t)out_ptrs,
                          (uint64_t)(uintptr_t)out_sizes,
                          (uint64_t)out_n, a3, a4, a5);
        if (r != 0) {
            if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            return orig_fn(a0, a1, a2, a3, a4, a5);
        }
        return r;
    }
    if ((lay == OPTI_LAY_A || lay == OPTI_LAY_B ||
         lay == OPTI_LAY_D_A0 || lay == OPTI_LAY_D_A1) &&
        (stride == 16u || stride == 24u || stride == 32u) &&
        arr_va != 0u) {
        uint8_t  out_buf[OPTI_PROBE_FG_APPEND_MAX_BATCH * 32u];
        uint32_t out_n = 0u;
        uint32_t di;
        uint64_t out_va;
        int64_t  r;
        if (opti_mem_readable_span(arr_va, (size_t)cnt * (size_t)stride) <
            (size_t)cnt * (size_t)stride) {
            if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            return orig_fn(a0, a1, a2, a3, a4, a5);
        }
        for (di = 0u; di < cnt; ++di) {
            const uint8_t *src_e = (const uint8_t *)(uintptr_t)(arr_va + (uint64_t)di * (uint64_t)stride);
            memcpy(out_buf + (size_t)out_n * (size_t)stride, src_e, (size_t)stride);
            out_n++;
            if (di == match_idx) {
                uint8_t *dst_e = out_buf + (size_t)out_n * (size_t)stride;
                memcpy(dst_e, src_e, (size_t)stride);
                memcpy(dst_e, &app_va, sizeof(uint64_t));
                memcpy(dst_e + 8u, &app_wc, sizeof(uint32_t));
                out_n++;
            }
        }
        out_va = (uint64_t)(uintptr_t)out_buf;
        if (lay == OPTI_LAY_A) {
            r = orig_fn(out_va, (uint64_t)out_n, a2, a3, a4, a5);
        } else if (lay == OPTI_LAY_B) {
            r = orig_fn((uint64_t)out_n, out_va, a2, a3, a4, a5);
        } else if (lay == OPTI_LAY_D_A0) {
            r = orig_fn(out_va, a1, (uint64_t)out_n, a3, a4, a5);
        } else {
            r = orig_fn(a0, out_va, (uint64_t)out_n, a3, a4, a5);
        }
        if (r != 0) {
            if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            return orig_fn(a0, a1, a2, a3, a4, a5);
        }
        return r;
    }
    if (app_cb) {
        (void)app_cb(app_user, app_va, 0u, NULL, NULL);
    }
    return orig_fn(a0, a1, a2, a3, a4, a5);
}

static int opti_probe_scan_multi_fg_append(uint64_t              a0,
                                           uint64_t              a1,
                                           uint64_t              a2,
                                           uint64_t              a3,
                                           OptiFgSubmitAppendFn  app_cb,
                                           void                 *app_user,
                                           uint8_t              *lay_out,
                                           uint8_t              *is_bytes_out,
                                           uint8_t              *stride_out,
                                           uint32_t             *cnt_out,
                                           uint32_t             *match_idx_out,
                                           uint64_t             *arr_va_out,
                                           uint64_t             *par_ptrs_out,
                                           uint64_t             *par_sizes_out,
                                           uint64_t             *app_va_out,
                                           uint32_t             *app_wc_out) {
    /* lay_slot = (is_acb ? 2 : 0) | (is_single ? 1 : 0) -> multi DCB is slot 0 */
    const uint32_t cached   = __atomic_load_n(&g_probe_live.lay_cache[0], __ATOMIC_ACQUIRE);
    uint8_t        lay      = OPTI_LAY_NONE;
    uint8_t        is_bytes = 0u;
    uint32_t       stride   = 16u;
    uint32_t       cnt      = 0u;
    uint64_t       arr_va   = 0u;
    uint64_t       ptrs_va  = 0u;
    uint64_t       sizes_va = 0u;
    uint32_t       wc0_tmp  = 0u;
    uint32_t       w0_tmp   = 0u;
    int            ib_tmp   = 0;
    uint32_t       di;

    if ((cached >> 24) != 0u) {
        const uint8_t c_lay = (uint8_t)(cached & 0xFFu);
        if (c_lay == OPTI_LAY_D_PAR && a2 >= 1u && a2 <= 256u) {
            lay      = c_lay;
            is_bytes = (uint8_t)((cached >> 16) & 1u);
            ptrs_va  = a0;
            sizes_va = a1;
            cnt      = (uint32_t)a2;
        } else if (c_lay == OPTI_LAY_E_QPAR && a3 >= 1u && a3 <= 256u) {
            lay      = c_lay;
            is_bytes = (uint8_t)((cached >> 16) & 1u);
            ptrs_va  = a1;
            sizes_va = a2;
            cnt      = (uint32_t)a3;
        } else if (c_lay == OPTI_LAY_A || c_lay == OPTI_LAY_B ||
                   c_lay == OPTI_LAY_D_A0 || c_lay == OPTI_LAY_D_A1) {
            const uint32_t c_st = (uint32_t)((cached >> 8) & 0xFFu);
            const uint64_t c_n  = (c_lay == OPTI_LAY_A) ? a1 : ((c_lay == OPTI_LAY_B) ? a0 : a2);
            if ((c_st == 16u || c_st == 24u || c_st == 32u) && c_n >= 1u && c_n <= 256u) {
                lay    = c_lay;
                stride = c_st;
                arr_va = (c_lay == OPTI_LAY_B || c_lay == OPTI_LAY_D_A1) ? a1 : a0;
                cnt    = (uint32_t)c_n;
            }
        }
    }
    if (cnt == 0u) {
        if (a0 <= 0xFFFFu && a3 >= 1u && a3 <= 256u &&
            opti_probe_try_par_arrays(a1, a2, (uint32_t)a3, 0, &wc0_tmp, &w0_tmp, &ib_tmp)) {
            lay      = OPTI_LAY_E_QPAR;
            is_bytes = ib_tmp ? 1u : 0u;
            ptrs_va  = a1;
            sizes_va = a2;
            cnt      = (uint32_t)a3;
        } else if (a2 >= 1u && a2 <= 256u &&
                   opti_probe_try_par_arrays(a0, a1, (uint32_t)a2, 0, &wc0_tmp, &w0_tmp, &ib_tmp)) {
            lay      = OPTI_LAY_D_PAR;
            is_bytes = ib_tmp ? 1u : 0u;
            ptrs_va  = a0;
            sizes_va = a1;
            cnt      = (uint32_t)a2;
        } else if (a1 >= 1u && a1 <= 256u &&
                   opti_probe_try_desc_array(a0, (uint32_t)a1, &stride, &wc0_tmp, &w0_tmp)) {
            lay    = OPTI_LAY_A;
            arr_va = a0;
            cnt    = (uint32_t)a1;
        } else if (a0 >= 1u && a0 <= 256u &&
                   opti_probe_try_desc_array(a1, (uint32_t)a0, &stride, &wc0_tmp, &w0_tmp)) {
            lay    = OPTI_LAY_B;
            arr_va = a1;
            cnt    = (uint32_t)a0;
        } else if (a2 >= 1u && a2 <= 256u &&
                   opti_probe_try_desc_array(a0, (uint32_t)a2, &stride, &wc0_tmp, &w0_tmp)) {
            lay    = OPTI_LAY_D_A0;
            arr_va = a0;
            cnt    = (uint32_t)a2;
        } else if (a2 >= 1u && a2 <= 256u &&
                   opti_probe_try_desc_array(a1, (uint32_t)a2, &stride, &wc0_tmp, &w0_tmp)) {
            lay    = OPTI_LAY_D_A1;
            arr_va = a1;
            cnt    = (uint32_t)a2;
        }
    }
    if (cnt == 0u) {
        return 0;
    }

    if ((lay == OPTI_LAY_D_PAR || lay == OPTI_LAY_E_QPAR) && ptrs_va != 0u && sizes_va != 0u &&
        opti_mem_readable_span(ptrs_va, (size_t)cnt * sizeof(uint64_t)) >= (size_t)cnt * sizeof(uint64_t) &&
        opti_mem_readable_span(sizes_va, (size_t)cnt * sizeof(uint32_t)) >= (size_t)cnt * sizeof(uint32_t)) {
        for (di = 0u; di < cnt; ++di) {
            uint64_t wp = 0u;
            uint32_t sz = 0u;
            uint32_t wc;
            int      m;
            memcpy(&wp, (const void *)(uintptr_t)(ptrs_va + (uint64_t)di * sizeof(uint64_t)), sizeof(wp));
            memcpy(&sz, (const void *)(uintptr_t)(sizes_va + (uint64_t)di * sizeof(uint32_t)), sizeof(sz));
            wc = is_bytes ? (sz >> 2) : sz;
            m  = opti_probe_fg_append_match_chain(wp, wc, app_cb, app_user, app_va_out, app_wc_out);
            if (m == 1) {
                *lay_out       = lay;
                *is_bytes_out  = is_bytes;
                *stride_out    = 0u;
                *cnt_out       = cnt;
                *match_idx_out = di;
                *arr_va_out    = 0u;
                *par_ptrs_out  = ptrs_va;
                *par_sizes_out = sizes_va;
                return 1;
            }
            if (m < 0) {
                break;
            }
        }
    } else if (arr_va != 0u &&
               opti_mem_readable_span(arr_va, (size_t)cnt * (size_t)stride) >= (size_t)cnt * (size_t)stride) {
        for (di = 0u; di < cnt; ++di) {
            const uint64_t ea = arr_va + (uint64_t)di * (uint64_t)stride;
            uint64_t       wp = 0u;
            uint32_t       wc = 0u;
            int            m;
            memcpy(&wp, (const void *)(uintptr_t)ea, sizeof(wp));
            memcpy(&wc, (const void *)(uintptr_t)(ea + 8u), sizeof(wc));
            m = opti_probe_fg_append_match_chain(wp, wc, app_cb, app_user, app_va_out, app_wc_out);
            if (m == 1) {
                *lay_out       = lay;
                *is_bytes_out  = 0u;
                *stride_out    = (uint8_t)stride;
                *cnt_out       = cnt;
                *match_idx_out = di;
                *arr_va_out    = arr_va;
                *par_ptrs_out  = 0u;
                *par_sizes_out = 0u;
                return 1;
            }
            if (m < 0) {
                break;
            }
        }
    }
    return 0;
}

/*
 * VMA-safe 6-REGISTER HOOK for sceAgcDriverSubmitDcb (UglJIZjGssM):
 * - Zero-cost bypass when Upscaler == OFF && !armed (0 WC reads, 0 VMA lookups!).
 * - Emits 1-shot dcb1 ABI log (bit 29) BEFORE any PM4 walk.
 * - Performs B8-safe top-level IB1 splitting (zero game-memory mutation) when armed & staged.
 * - Supports same-thread top-level FG IB1 append on small present DCBs (even when Upscaler == OFF).
 */
static int64_t opti_probe_submit_dcb_hook(uint64_t a0, uint64_t a1, uint64_t a2,
                                          uint64_t a3, uint64_t a4, uint64_t a5) {
    OptiProbeSubmitSplitCtx *sctx       = NULL;
    int                      have_stage = 0;
    OptiFgSubmitAppendFn     app_cb     = NULL;
    void                    *app_user   = NULL;
    uint64_t                 orig_fn;
    uint64_t                 app_va     = 0u;
    uint32_t                 app_wc     = 0u;
    uint8_t                  app_lay    = OPTI_LAY_NONE;
    uint8_t                  app_is_b   = 0u;
    int                      do_append  = 0;
    int64_t                  rc;
    int                      inspected  = 0;

    __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_probe_state.orig_submit_fn, __ATOMIC_ACQUIRE);

    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        if (!opti_probe_is_idle_bypass_rt(__atomic_load_n(&g_probe_live.armed, __ATOMIC_RELAXED))) {
            if (orig_fn && __atomic_exchange_n(&g_split_stage_busy, 1u, __ATOMIC_ACQ_REL) == 0u) {
                have_stage = 1;
                sctx       = &g_split_stage.sctx;
                memset(sctx, 0, sizeof(*sctx));
            }
            opti_probe_inspect_6arg_submit(a0, a1, a2, a3, (uint8_t)OPTI_SPLICE_QUEUE_DCB,
                                           1, (1u << 29), "dcb1", sctx);
            inspected = 1;
            if (have_stage && !sctx->plan.valid) {
                sctx       = NULL;
                have_stage = 0;
                __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
            }
        }
        if (orig_fn && opti_probe_fg_append_is_active(&app_cb, &app_user)) {
            uint64_t dcb_va = 0u;
            uint32_t dcb_wc = 0u;
            if (__atomic_load_n(&g_probe_hfw07, __ATOMIC_ACQUIRE)) {
                /* Exact HFW Base/01.030.000: verify the 16-byte stack descriptor
                 * is readable, then use the same append path and failure handling. */
                if (opti_hfw07_parse(a0, &dcb_va, &dcb_wc) &&
                    app_cb(app_user, dcb_va, dcb_wc, &app_va, &app_wc) == 1 &&
                    app_va != 0u && app_wc > 0u) {
                    app_lay   = OPTI_LAY_S16;
                    app_is_b  = 0u;
                    do_append = 1;
                }
            } else {
                opti_mem_vma_epoch_begin();
                if (opti_probe_extract_single_dcb_fast(a0, a1, a2, &app_lay, &app_is_b, &dcb_va, &dcb_wc)) {
                    if (opti_probe_fg_append_match_chain(dcb_va, dcb_wc, app_cb, app_user,
                                                         &app_va, &app_wc) == 1 &&
                        app_va != 0u && app_wc > 0u) {
                        do_append = 1;
                    }
                }
                opti_mem_vma_epoch_end();
            }
        }
    }

    {
        const uint32_t fault_before = __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE);
        if (inspected && orig_fn && sctx && sctx->plan.valid &&
            (sctx->lay == OPTI_LAY_S16 ||
             sctx->lay == OPTI_LAY_S_Q16 ||
             sctx->lay == OPTI_LAY_S_DIR ||
             sctx->lay == OPTI_LAY_S_QDIR)) {
            rc = opti_probe_submit_split_single((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
                                                sctx, a0, a1, a2, a3, a4, a5);
        } else {
            rc = orig_fn ? ((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn)(a0, a1, a2, a3, a4, a5) : 0;
        }
        if (have_stage) {
            __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
        }

        {
            const int split_ok =
                (rc == 0 && __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE) == fault_before)
                    ? 1
                    : 0;
            if (do_append && !split_ok && app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
            if (do_append && split_ok && orig_fn) {
                int64_t r_app = opti_probe_submit_fg_append_single(
                    (OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
                    app_lay, app_is_b, app_va, app_wc, a0, a1, a2, a3, a4, a5);
                if (r_app != 0 && app_cb) {
                    (void)app_cb(app_user, app_va, 0u, NULL, NULL);
                }
            }
        }
    }

    __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

/*
 * VMA-safe 6-REGISTER HOOK for sceAgcDriverSubmitMultiDcbs (6UzEidRZwkg):
 * Performs atomic BSS-staged IB1 batch expansion (D_par / A / B / D_a0 / D_a1) when staged,
 * plus atomic render-thread FG IB1 append on small present DCBs.
 */
static int64_t opti_probe_submit_multi_dcb_hook(uint64_t a0, uint64_t a1, uint64_t a2,
                                                uint64_t a3, uint64_t a4, uint64_t a5) {
    OptiProbeSubmitSplitCtx *sctx          = NULL;
    int                      have_stage    = 0;
    OptiFgSubmitAppendFn     app_cb        = NULL;
    void                    *app_user      = NULL;
    uint64_t                 orig_fn;
    uint64_t                 app_va        = 0u;
    uint32_t                 app_wc        = 0u;
    uint8_t                  app_lay       = OPTI_LAY_NONE;
    uint8_t                  app_is_b      = 0u;
    uint8_t                  app_stride    = 0u;
    uint32_t                 app_cnt       = 0u;
    uint32_t                 app_match_idx = 0u;
    uint64_t                 app_arr_va    = 0u;
    uint64_t                 app_ptrs_va   = 0u;
    uint64_t                 app_sizes_va  = 0u;
    int                      do_append     = 0;
    int64_t                  rc;
    int                      inspected     = 0;

    __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_probe_state.orig_multi_submit_fn, __ATOMIC_ACQUIRE);

    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        if (!opti_probe_is_idle_bypass_rt(__atomic_load_n(&g_probe_live.armed, __ATOMIC_RELAXED))) {
            if (orig_fn && __atomic_exchange_n(&g_split_stage_busy, 1u, __ATOMIC_ACQ_REL) == 0u) {
                have_stage = 1;
                sctx       = &g_split_stage.sctx;
                memset(sctx, 0, sizeof(*sctx));
            }
            (void)__atomic_fetch_add(&g_probe_live.multi_calls_seen, 1u, __ATOMIC_RELAXED);
            opti_probe_inspect_6arg_submit(a0, a1, a2, a3, (uint8_t)OPTI_SPLICE_QUEUE_DCB,
                                           0, 8u, "multi_dcb", sctx);
            inspected = 1;
            if (have_stage && !sctx->plan.valid) {
                sctx       = NULL;
                have_stage = 0;
                __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
            }
        }
        if (orig_fn && opti_probe_fg_append_is_active(&app_cb, &app_user)) {
            opti_mem_vma_epoch_begin();
            if (opti_probe_scan_multi_fg_append(a0, a1, a2, a3, app_cb, app_user,
                                                &app_lay, &app_is_b, &app_stride,
                                                &app_cnt, &app_match_idx,
                                                &app_arr_va, &app_ptrs_va, &app_sizes_va,
                                                &app_va, &app_wc) &&
                app_va != 0u && app_wc > 0u) {
                do_append = 1;
            }
            opti_mem_vma_epoch_end();
        }
    }

    if (inspected && orig_fn && sctx && sctx->plan.valid) {
        const uint32_t fault_before = __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE);
        int            app_emitted  = 0;
        const int      inline_app   = (do_append && app_lay == sctx->lay && app_cnt == sctx->cnt) ? 1 : 0;
        if (sctx->lay == OPTI_LAY_D_PAR) {
            rc = opti_probe_submit_split_par((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
                                             sctx, inline_app, app_match_idx, app_va, app_wc,
                                             &app_emitted, a0, a1, a2, a3, a4, a5);
        } else if (sctx->lay == OPTI_LAY_A || sctx->lay == OPTI_LAY_B ||
                   sctx->lay == OPTI_LAY_D_A0 || sctx->lay == OPTI_LAY_D_A1) {
            rc = opti_probe_submit_split_descs((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
                                               sctx, inline_app, app_match_idx, app_va, app_wc,
                                               &app_emitted, a0, a1, a2, a3, a4, a5);
        } else {
            rc = ((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn)(a0, a1, a2, a3, a4, a5);
        }
        if (have_stage) {
            __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
            have_stage = 0;
        }
        if (do_append) {
            const int split_ok =
                (rc == 0 && __atomic_load_n(&g_probe_live.split_faulted, __ATOMIC_ACQUIRE) == fault_before)
                    ? 1
                    : 0;
            if (app_emitted > 0) {
                /* app_va's own chunk succeeded (r == 0) and is live on GPU; never roll back. */
            } else if (app_emitted < 0) {
                if (app_cb) {
                    (void)app_cb(app_user, app_va, 0u, NULL, NULL);
                }
            } else if (split_ok && app_match_idx + 1u == app_cnt) {
                (void)opti_probe_submit_multi_append_one(
                    (OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
                    app_lay, app_is_b, app_stride, app_match_idx, app_arr_va,
                    app_va, app_wc, app_cb, app_user, a0, a1, a2, a3, a4, a5);
            } else if (app_cb) {
                (void)app_cb(app_user, app_va, 0u, NULL, NULL);
            }
        }
    } else if (do_append && orig_fn) {
        if (have_stage) {
            __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
            have_stage = 0;
        }
        rc = opti_probe_submit_multi_with_append(
            (OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn,
            app_lay, app_is_b, app_stride, app_cnt, app_match_idx,
            app_arr_va, app_ptrs_va, app_sizes_va,
            app_va, app_wc, app_cb, app_user, a0, a1, a2, a3, a4, a5);
    } else {
        if (have_stage) {
            __atomic_store_n(&g_split_stage_busy, 0u, __ATOMIC_RELEASE);
            have_stage = 0;
        }
        rc = orig_fn ? ((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn)(a0, a1, a2, a3, a4, a5) : 0;
    }
    __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

/*
 * STRICTLY READ-ONLY 6-REGISTER PASSTHROUGH HOOK for sceAgcDriverSubmitAcb (gSRnr79F8tQ):
 * NEVER splices or splits ACB (MEC has no PFP / graphics EOP)!
 */
static int64_t opti_probe_submit_acb_hook(uint64_t a0, uint64_t a1, uint64_t a2,
                                          uint64_t a3, uint64_t a4, uint64_t a5) {
    uint64_t orig_fn;
    int64_t  rc;

    __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_probe_state.orig_acb_submit_fn, __ATOMIC_ACQUIRE);

    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        opti_probe_inspect_6arg_submit(a0, a1, a2, a3, (uint8_t)OPTI_SPLICE_QUEUE_ACB,
                                       1, 16u, "acb", NULL);
    }

    rc = orig_fn ? ((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn)(a0, a1, a2, a3, a4, a5) : 0;
    __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

/*
 * STRICTLY READ-ONLY 6-REGISTER PASSTHROUGH HOOK for sceAgcDriverSubmitMultiAcbs (HF3YllT3mXU):
 * NEVER splices or splits ACB (MEC has no PFP / graphics EOP)!
 */
static int64_t opti_probe_submit_multi_acb_hook(uint64_t a0, uint64_t a1, uint64_t a2,
                                                uint64_t a3, uint64_t a4, uint64_t a5) {
    uint64_t orig_fn;
    int64_t  rc;

    __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_probe_state.orig_multi_acb_submit_fn, __ATOMIC_ACQUIRE);

    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        (void)__atomic_fetch_add(&g_probe_live.multi_acb_calls_seen, 1u, __ATOMIC_RELAXED);
        opti_probe_inspect_6arg_submit(a0, a1, a2, a3, (uint8_t)OPTI_SPLICE_QUEUE_ACB,
                                       0, 32u, "multi_acb", NULL);
    }

    rc = orig_fn ? ((OptiProbeMultiDcbSubmitFn)(uintptr_t)orig_fn)(a0, a1, a2, a3, a4, a5) : 0;
    __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

static int opti_probe_got_trylock(void) {
    uint32_t exp = 0u;
    return __atomic_compare_exchange_n(&g_probe_got_lock, &exp, 1u, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED) ? 1 : 0;
}

static int opti_probe_got_lock_spin(void) {
    uint32_t spins;
    for (spins = 0u; spins < 50000u; ++spins) {
        if (opti_probe_got_trylock()) {
            return 1;
        }
        sched_yield();
    }
    return 0;
}

static void opti_probe_got_unlock(void) {
    __atomic_store_n(&g_probe_got_lock, 0u, __ATOMIC_RELEASE);
}

static int opti_probe_got_target_is_lazy_plt(const OptiAdapterContext *ctx, uint64_t fn_va) {
    if (!ctx || ctx->eboot_base == 0u || ctx->eboot_size == 0u || fn_va == 0u) {
        return 0;
    }
    return (fn_va >= ctx->eboot_base && (fn_va - ctx->eboot_base) < ctx->eboot_size) ? 1 : 0;
}

/*
 * Attempt to hook one AGC submit GOT slot (0=SubmitDcb, 1=SubmitMultiDcbs,
 * 2=SubmitAcb [read-only], 3=SubmitMultiAcbs [read-only]) while holding
 * g_probe_got_lock. Returns 1 if newly hooked, 0 if skipped/still-lazy, -1 on error.
 */
static int opti_probe_try_hook_slot_locked(uint32_t idx, int *still_lazy_out) {
    const OptiAdapterContext *ctx    = &g_probe_state.ctx;
    const uint64_t            vas[4] = {
        ctx->agc_submit_dcb_got_va,
        ctx->agc_submit_multi_dcb_got_va,
        ctx->agc_submit_acb_got_va,
        ctx->agc_submit_multi_acb_got_va
    };
    uint64_t  got_va;
    uint64_t  hook_fn;
    uint64_t *got_va_dst;
    uint64_t *orig_fn_dst;
    int      *hooked_dst;
    uint64_t  orig_fn = 0u;
    uint32_t  j;
    int       wrc;

    if (still_lazy_out) {
        *still_lazy_out = 0;
    }
    if (idx >= 4u) {
        return 0;
    }
    got_va = vas[idx];
    if (got_va == 0u || (got_va & 7ull) != 0ull) {
        return 0;
    }
    for (j = 0u; j < idx; ++j) {
        if (vas[j] == got_va) {
            return 0;
        }
    }
    switch (idx) {
    case 0u:
        hook_fn     = (uint64_t)(uintptr_t)&opti_probe_submit_dcb_hook;
        got_va_dst  = &g_probe_state.submit_got_va;
        orig_fn_dst = &g_probe_state.orig_submit_fn;
        hooked_dst  = &g_probe_state.got_hooked;
        break;
    case 1u:
        hook_fn     = (uint64_t)(uintptr_t)&opti_probe_submit_multi_dcb_hook;
        got_va_dst  = &g_probe_state.multi_submit_got_va;
        orig_fn_dst = &g_probe_state.orig_multi_submit_fn;
        hooked_dst  = &g_probe_state.multi_got_hooked;
        break;
    case 2u:
        hook_fn     = (uint64_t)(uintptr_t)&opti_probe_submit_acb_hook;
        got_va_dst  = &g_probe_state.acb_submit_got_va;
        orig_fn_dst = &g_probe_state.orig_acb_submit_fn;
        hooked_dst  = &g_probe_state.acb_got_hooked;
        break;
    default:
        hook_fn     = (uint64_t)(uintptr_t)&opti_probe_submit_multi_acb_hook;
        got_va_dst  = &g_probe_state.multi_acb_submit_got_va;
        orig_fn_dst = &g_probe_state.orig_multi_acb_submit_fn;
        hooked_dst  = &g_probe_state.multi_acb_got_hooked;
        break;
    }

    if (*hooked_dst != 0) {
        return 0;
    }
    if (opti_mem_read_safe(got_va, &orig_fn, sizeof(orig_fn)) != 0) {
        return -1;
    }
    if (orig_fn == hook_fn) {
        return 0;
    }
    if (orig_fn == 0u || opti_probe_got_target_is_lazy_plt(ctx, orig_fn)) {
        if (still_lazy_out) {
            *still_lazy_out = 1;
        }
        return 0;
    }

    __atomic_store_n(orig_fn_dst, orig_fn, __ATOMIC_RELEASE);
    wrc = opti_mem_write_relro_ptr(got_va, orig_fn, hook_fn);
    if (wrc == 0) {
        *got_va_dst = got_va;
        *hooked_dst = 1;
        return 1;
    }
    __atomic_store_n(orig_fn_dst, 0u, __ATOMIC_RELEASE);
    if (wrc == -2 && still_lazy_out) {
        *still_lazy_out = 1;
    }
    return -1;
}

/*
 * Idempotently retry any SubmitDcb / SubmitMultiDcbs / SubmitAcb / SubmitMultiAcbs
 * GOT slots that were still pointing at lazy .plt stubs during opti_probe_install().
 */
static int opti_probe_retry_lazy_gots(int nonblocking) {
    uint32_t pending;
    uint32_t next_pending = 0u;
    uint32_t i;
    int      newly_hooked = 0;
    int      h0 = 0, h1 = 0, h2 = 0, h3 = 0;

    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&g_probe_state.lazy_pending_mask, __ATOMIC_ACQUIRE) == 0u) {
        return 0;
    }
    if (nonblocking) {
        if (!opti_probe_got_trylock()) {
            return 0;
        }
    } else {
        if (!opti_probe_got_lock_spin()) {
            return 0;
        }
    }

    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        opti_probe_got_unlock();
        return 0;
    }

    pending = __atomic_load_n(&g_probe_state.lazy_pending_mask, __ATOMIC_ACQUIRE);
    for (i = 0u; i < 4u; ++i) {
        int still_lazy = 0;
        int rc;
        if ((pending & (1u << i)) == 0u) {
            continue;
        }
        rc = opti_probe_try_hook_slot_locked(i, &still_lazy);
        if (rc > 0) {
            newly_hooked++;
        } else if (still_lazy) {
            next_pending |= (1u << i);
        }
    }
    __atomic_store_n(&g_probe_state.lazy_pending_mask, next_pending, __ATOMIC_RELEASE);

    if (newly_hooked > 0) {
        h0 = g_probe_state.got_hooked;
        h1 = g_probe_state.multi_got_hooked;
        h2 = g_probe_state.acb_got_hooked;
        h3 = g_probe_state.multi_acb_got_hooked;
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag),
                 "live_submit_hooked (dcb=%d mdcb=%d acb=%d macb=%d)",
                 h0, h1, h2, h3);
        if (__atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_ACQUIRE) == 0u &&
            __atomic_load_n(&g_probe_live.acb_submits_seen, __ATOMIC_ACQUIRE) == 0u &&
            !(g_probe_state.ctx.config != NULL &&
              g_probe_state.ctx.config->upscaler == (uint32_t)OPTI_UPSCALER_OFF)) {
            __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);
        }
    }
    opti_probe_got_unlock();

    if (newly_hooked > 0) {
        OptiSharedState *shm = (OptiSharedState *)__atomic_load_n(
            &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
        if (shm && opti_ipc_is_valid(shm)) {
            char line[OPTI_LOG_LINE_LEN];
            snprintf(line, sizeof(line),
                     "[autodetect] dcb_probe: lazy GOT hooked (dcb=%d mdcb=%d acb=%d macb=%d)",
                     h0, h1, h2, h3);
            opti_ipc_log_push(shm, line);
        }
    }
    return newly_hooked;
}

/*
 * Universal read-only fallback probe invoked from Flip Pacer's sceAgcDcbSetFlip(dcb, ...)
 * whenever dcb_probe is installed and eboot's sceAgcDriverSubmitDcb GOT has seen 0 submits
 * (e.g. UE5 FAGCDynamicRHI submitting through libSceAgc wrappers).
 * Emits one one-time diagnostic log line on the first call with exact OptiAgcCbHead pointers,
 * word count, and validation status (never reads uninitialized words beyond head.up).
 */
static void opti_probe_on_flip_dcb_readonly(const void *dcb) {
    OptiAgcCbHead head;
    uintptr_t     diff_bytes;
    uint64_t      wc64;
    uint64_t      flip_n;
    uint32_t      armed;
    uint32_t      wc_diag  = 0u;
    const char   *status   = "skip";
    int           need_log = 0;

    if (!dcb) {
        return;
    }
    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE) == 0u) {
        return;
    }
    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&g_probe_state.lazy_pending_mask, __ATOMIC_ACQUIRE) != 0u &&
        __atomic_load_n(&g_probe_live.oom_bypass, __ATOMIC_ACQUIRE) == 0u) {
        const uint32_t d = __atomic_fetch_add(&g_probe_state.flip_retry_div, 1u, __ATOMIC_RELAXED);
        if (d == 0u || (d & 31u) == 0u) {
            __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
            (void)opti_probe_retry_lazy_gots(1);
            __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
        }
    }
    /* Small gameplay submissions can stay below the menu lock's word floor.
     * Expire only the stale match. Rediscovery still requires normal DCB validation. */
    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) &&
        g_probe_state.pbz_base && opti_probe_fsr_requested() &&
        __atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_ACQUIRE) &&
        __atomic_add_fetch(&g_probe_state.pbz_idle_flips, 1u, __ATOMIC_ACQ_REL) >= 90u) {
        uint32_t s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_ACQUIRE);
        if (!(s & 1u) && __atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            if (__atomic_exchange_n(&g_probe_state.pbz_idle_flips, 0u, __ATOMIC_ACQ_REL) >= 90u) {
                opti_probe_unlock_splice_lock(&g_probe_live.splice_lock);
            }
            __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);
        }
    }
    if (__atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_ACQUIRE) > 0u) {
        return;
    }
    armed = __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE);
    __atomic_fetch_add(&g_probe_inflight, 1u, __ATOMIC_ACQ_REL);
    if ((!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) &&
         !__atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE)) ||
        opti_probe_is_idle_bypass_rt(armed)) {
        __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
        return;
    }

    memset(&head, 0, sizeof(head));
    if ((__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE) != 0u) &&
        __atomic_load_n(&g_probe_live.dcb_submits_seen, __ATOMIC_ACQUIRE) == 0u) {
        need_log = ((__atomic_load_n(&g_probe_live.log_flags, __ATOMIC_RELAXED) & 4u) == 0u);
        if ((((uintptr_t)dcb & 3u) != 0u)) {
            status = "dcb_unaligned";
        } else if (!opti_mem_is_plausible_addr((uint64_t)(uintptr_t)dcb) ||
                   opti_mem_readable_span((uint64_t)(uintptr_t)dcb, sizeof(OptiAgcCbHead)) <
                       sizeof(OptiAgcCbHead)) {
            status = "dcb_unreadable";
        } else {
            memcpy(&head, dcb, sizeof(head));
            if (head.bottom == NULL || head.up == NULL) {
                status = "null_ptrs";
            } else if ((((uintptr_t)head.bottom & 3u) != 0u) ||
                       (((uintptr_t)head.up & 3u) != 0u)) {
                status = "ptr_unaligned";
            } else if (head.up == head.bottom) {
                /* Fresh/empty flip DCB chunk (0 words emitted prior to SetFlip): never read past up */
                status = "empty";
            } else if (head.up < head.bottom) {
                status = "up_lt_bottom";
            } else if (head.down != NULL && head.up > head.down) {
                status = "up_gt_down";
            } else {
                diff_bytes = (uintptr_t)head.up - (uintptr_t)head.bottom;
                wc64       = (uint64_t)(diff_bytes >> 2);
                if ((diff_bytes & 3u) != 0u || wc64 == 0u || wc64 > (uint64_t)(1u << 20)) {
                    wc_diag = (wc64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)wc64;
                    status  = "wc_oob";
                } else {
                    wc_diag = (uint32_t)wc64;
                    flip_n  = __atomic_fetch_add(&g_probe_live.flip_probes_seen, 1u, __ATOMIC_RELAXED) + 1u;
                    armed   = __atomic_load_n(&g_probe_live.armed, __ATOMIC_ACQUIRE);
                    if (armed != 0u || flip_n <= 8u || (flip_n & 31u) == 0u) {
                        int rc;
                        __atomic_store_n(&g_probe_live.last_flip_dcb_words, wc_diag, __ATOMIC_RELEASE);
                        rc = opti_probe_analyze_words_rt(head.bottom, wc_diag, flip_n, armed, 1,
                                                         (uint8_t)OPTI_SPLICE_QUEUE_DCB, 0u, NULL, NULL, 0u);
                        if (rc > 0) {
                            status = "ok";
                        } else if (rc == 0) {
                            need_log = 0; /* Seqlock busy: defer first_call log to next uncontended flip */
                        } else if (rc == -2) {
                            status = "words_unreadable";
                        } else {
                            status = "words_invalid";
                        }
                    } else {
                        status = "throttled";
                    }
                }
            }
        }
        if (need_log) {
            OptiSharedState *shm = (OptiSharedState *)__atomic_load_n(
                &g_probe_state.shared_state, __ATOMIC_ACQUIRE);
            if (shm) {
                opti_probe_log_flip_dcb_first(shm, dcb, &head, wc_diag, status);
            }
        }
    }
    __atomic_fetch_sub(&g_probe_inflight, 1u, __ATOMIC_RELEASE);
}

void opti_adapter_probe_on_flip_dcb(const void *dcb) {
    opti_probe_on_flip_dcb_readonly(dcb);
}

void opti_adapter_probe_set_oom_bypass(int bypass) {
    __atomic_store_n(&g_probe_live.oom_bypass, bypass ? 1u : 0u, __ATOMIC_RELEASE);
}

void opti_probe_worker_poll(const OptiAdapterContext *ctx) {
    OptiSharedState *shm;
    (void)opti_probe_retry_lazy_gots(1);
    if (!ctx || !ctx->shared_state) {
        return;
    }
    if (__atomic_load_n(&g_probe_live.diag_dirty, __ATOMIC_ACQUIRE) == 0u) {
        return;
    }
    shm = (OptiSharedState *)ctx->shared_state;
    if (!opti_ipc_is_valid(shm)) {
        return;
    }
    memset(&g_poll_diag, 0, sizeof(g_poll_diag));
    if (opti_probe_read_dcb_diag(&g_poll_diag, NULL) > 0) {
        if (opti_probe_publish_dcb_to_shm(shm, &g_poll_diag, 0)) {
            __atomic_store_n(&g_probe_live.diag_dirty, 0u, __ATOMIC_RELEASE);
        }
    }
}

void opti_probe_request_rediscovery(void) {
    uint32_t spins;
    for (spins = 0u; spins < 50000u; ++spins) {
        uint32_t s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
        if ((s & 1u) != 0u) {
            sched_yield();
            continue;
        }
        if (__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            opti_probe_unlock_splice_lock(&g_probe_live.splice_lock);
            __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);
            return;
        }
    }
    __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);
}

void opti_probe_reset_live_capture(void) {
    uint32_t spins;
    for (spins = 0u; spins < 50000u; ++spins) {
        uint32_t s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
        if ((s & 1u) != 0u) {
            sched_yield();
            continue;
        }
        if (__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            memset(&g_probe_live.snap, 0, sizeof(g_probe_live.snap));
            memset(&g_probe_live.dcb_diag, 0, sizeof(g_probe_live.dcb_diag));
            memset(&g_probe_live.best_dcb_res, 0, sizeof(g_probe_live.best_dcb_res));
            memset(&g_probe_live.top_disp, 0, sizeof(g_probe_live.top_disp));
            memset(&g_probe_live.hdr_disp, 0, sizeof(g_probe_live.hdr_disp));
            memset(&g_probe_live.gp_hdr_disp, 0, sizeof(g_probe_live.gp_hdr_disp));
            memset(&g_probe_live.dcb_cs_diag, 0, sizeof(g_probe_live.dcb_cs_diag));
            memset(&g_probe_live.gp_cs_diag, 0, sizeof(g_probe_live.gp_cs_diag));
            memset(&g_probe_live.census_hdr, 0, sizeof(g_probe_live.census_hdr));
            memset(&g_probe_live.census_cl, 0, sizeof(g_probe_live.census_cl));
            memset(&g_probe_live.gp_loc, 0, sizeof(g_probe_live.gp_loc));
            memset(&g_probe_live.splice_lock, 0, sizeof(g_probe_live.splice_lock));
            g_probe_live.queue_clusters[0]  = 0u;
            g_probe_live.queue_clusters[1]  = 0u;
            g_probe_live.dcb_hdr_clusters   = 0u;
            g_probe_live.q_max_tables[0]    = 0u;
            g_probe_live.q_max_tables[1]    = 0u;
            g_probe_live.q_any_truncated[0] = 0u;
            g_probe_live.q_any_truncated[1] = 0u;
            g_probe_live.gameplay_seen      = 0u;
            g_probe_live.gp_submits_seen[0] = 0u;
            g_probe_live.gp_submits_seen[1] = 0u;
            g_probe_live.gp_loc_sub4k_start = 0u;
            g_probe_live.best_dcb_valid     = 0u;
            __atomic_store_n(&g_probe_live.queue_dispatches[0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.queue_dispatches[1], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.queue_max_wc[0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.queue_max_wc[1], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.splice_armed, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.split_faulted, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.splice_strict_armed, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.splice_confirming, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.lay_cache[0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.lay_cache[1], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.lay_cache[2], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.lay_cache[3], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.total_feeds, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.dcb_submits_seen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.multi_calls_seen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.acb_submits_seen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.multi_acb_calls_seen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.large_dcb_submits, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.large_acb_submits, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.flip_probes_seen, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.last_flip_dcb_words, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.diag_dirty, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.log_flags, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);
            break;
        }
    }
    memset(&g_probe_state.last_result, 0, sizeof(g_probe_state.last_result));
    g_probe_state.last_result.status = (uint32_t)OPTI_PROBE_IDLE;
    opti_probe_reset_caches();
    opti_mem_vma_cache_invalidate();
}

static int opti_probe_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    int has_single;
    int has_multi;
    int has_acb;
    int has_macb;
    if (!ctx) {
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag), "null_ctx");
        return -1;
    }
    /* Auto-Probe is ALWAYS available; higher confidence when live SubmitDcb / SubmitAcb GOTs present */
    has_single = (ctx->agc_submit_dcb_got_va != 0u && (ctx->agc_submit_dcb_got_va & 7ull) == 0u);
    has_multi  = (ctx->agc_submit_multi_dcb_got_va != 0u && (ctx->agc_submit_multi_dcb_got_va & 7ull) == 0u);
    has_acb    = (ctx->agc_submit_acb_got_va != 0u && (ctx->agc_submit_acb_got_va & 7ull) == 0u);
    has_macb   = (ctx->agc_submit_multi_acb_got_va != 0u && (ctx->agc_submit_multi_acb_got_va & 7ull) == 0u);
    if (has_single || has_multi || has_acb || has_macb) {
        if (confidence_out) {
            *confidence_out = 55;
        }
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag),
                 "ready_live_submit (dcb=%d mdcb=%d acb=%d macb=%d)",
                 has_single, has_multi, has_acb, has_macb);
    } else {
        if (confidence_out) {
            *confidence_out = 20;
        }
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag), "ready_passive_probe");
    }
    return 0;
}

static void opti_probe_uninstall(OptiAdapterContext *ctx);

static int opti_probe_install(OptiAdapterContext *ctx) {
    OptiEngineFingerprint fp;
    uint8_t               is_ue   = 0u;
    uint32_t              dw      = 3840u;
    uint32_t              dh      = 2160u;
    uint32_t              pending = 0u;
    uint32_t              i;
    int                   locked;

    if (!ctx) {
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag), "null_ctx");
        return -1;
    }

    if (__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        opti_probe_uninstall(ctx);
    }

    opti_probe_fingerprint_ctx(ctx, &fp);
    if (fp.ue_major >= 4 || fp.has_ue_tsr || fp.has_ue_taau ||
        (ctx->active_profile &&
         (strncmp(ctx->active_profile->engine, "UE", 2) == 0 ||
          strncmp(ctx->active_profile->engine, "Unreal", 6) == 0))) {
        is_ue = 1u;
    }

    if (ctx->config && ctx->config->output_width >= 640u && ctx->config->output_height >= 360u) {
        dw = ctx->config->output_width;
        dh = ctx->config->output_height;
    }

    locked = opti_probe_got_lock_spin();
    if (!locked) return -1;
    __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
    if (__atomic_load_n(&g_probe_inflight, __ATOMIC_ACQUIRE)) {
        opti_probe_got_unlock();
        return -1;
    }
    /* installed is concurrently read by passive readers. Leave it atomically off. */
    memset(&g_probe_state.got_hooked, 0, sizeof(g_probe_state) - offsetof(OptiProbeState, got_hooked));
    opti_mem_vma_cache_invalidate();
    g_probe_state.ctx                = *ctx;
    g_probe_state.pbz_base = (ctx->console_model == (uint32_t)OPTI_CONSOLE_BASE &&
                              ctx->title_id && strcmp(ctx->title_id, "PPSA34579") == 0);
    g_probe_state.sh2_array_out =
        ctx->console_model == (uint32_t)OPTI_CONSOLE_BASE &&
        ctx->title_id && strcmp(ctx->title_id, "PPSA08709") == 0 &&
        ctx->game_version && strcmp(ctx->game_version, "01.007.000") == 0;
    __atomic_store_n(&g_probe_hfw07,
                     (uint32_t)opti_hfw07_scope(ctx->title_id, ctx->game_version,
                                                ctx->console_model),
                     __ATOMIC_RELEASE);
    g_probe_state.disp_w             = dw;
    g_probe_state.disp_h             = dh;
    g_probe_state.last_result.status = (uint32_t)OPTI_PROBE_IDLE;
    __atomic_store_n(&g_probe_state.is_ue_engine, is_ue, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_final_display_guard,
                     (ctx->boot_flags & (uint32_t)OPTI_BOOT_FLAG_FINAL_DISPLAY) != 0u ? 1u : 0u,
                     __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_state.shared_state, ctx->shared_state, __ATOMIC_RELEASE);

    for (i = 0u; i < 4u; ++i) {
        int still_lazy = 0;
        (void)opti_probe_try_hook_slot_locked(i, &still_lazy);
        if (still_lazy) {
            pending |= (1u << i);
        }
    }
    __atomic_store_n(&g_probe_state.lazy_pending_mask, pending, __ATOMIC_RELEASE);

    if (g_probe_state.got_hooked || g_probe_state.multi_got_hooked ||
        g_probe_state.acb_got_hooked || g_probe_state.multi_acb_got_hooked) {
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag),
                 "live_submit_hooked (dcb=%d mdcb=%d acb=%d macb=%d)",
                 g_probe_state.got_hooked,
                 g_probe_state.multi_got_hooked,
                 g_probe_state.acb_got_hooked,
                 g_probe_state.multi_acb_got_hooked);
    } else if (ctx->agc_submit_dcb_got_va != 0u || ctx->agc_submit_multi_dcb_got_va != 0u ||
               ctx->agc_submit_acb_got_va != 0u || ctx->agc_submit_multi_acb_got_va != 0u) {
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag),
                 "passive_submit_got_unready");
    } else {
        snprintf(g_probe_last_diag, sizeof(g_probe_last_diag), "passive_no_submit_dcb_got");
    }

    if (__atomic_load_n(&g_probe_live.splice_armed, __ATOMIC_ACQUIRE) == 0u &&
        (ctx->config == NULL || opti_config_needs_dcb_work(ctx->config))) {
        __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_probe_state.installed, 1, __ATOMIC_RELEASE);
    if (locked) {
        opti_probe_got_unlock();
    }
    return 0;
}

static void opti_probe_uninstall(OptiAdapterContext *ctx) {
    const uint64_t hook_fn           = (uint64_t)(uintptr_t)&opti_probe_submit_dcb_hook;
    const uint64_t multi_hook_fn     = (uint64_t)(uintptr_t)&opti_probe_submit_multi_dcb_hook;
    const uint64_t acb_hook_fn       = (uint64_t)(uintptr_t)&opti_probe_submit_acb_hook;
    const uint64_t multi_acb_hook_fn = (uint64_t)(uintptr_t)&opti_probe_submit_multi_acb_hook;
    uint32_t       spins;
    int            locked;
    (void)ctx;

    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        return;
    }

    __atomic_store_n(&g_probe_state.installed, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_state.is_ue_engine, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_final_display_guard, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_state.lazy_pending_mask, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.armed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.splice_armed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.splice_strict_armed, 0u, __ATOMIC_RELEASE);
    opti_mem_vma_cache_invalidate();

    locked = opti_probe_got_lock_spin();
    if (g_probe_state.got_hooked &&
        g_probe_state.submit_got_va != 0u &&
        g_probe_state.orig_submit_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_probe_state.submit_got_va,
                                       hook_fn,
                                       g_probe_state.orig_submit_fn);
    }
    if (g_probe_state.multi_got_hooked &&
        g_probe_state.multi_submit_got_va != 0u &&
        g_probe_state.orig_multi_submit_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_probe_state.multi_submit_got_va,
                                       multi_hook_fn,
                                       g_probe_state.orig_multi_submit_fn);
    }
    if (g_probe_state.acb_got_hooked &&
        g_probe_state.acb_submit_got_va != 0u &&
        g_probe_state.orig_acb_submit_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_probe_state.acb_submit_got_va,
                                       acb_hook_fn,
                                       g_probe_state.orig_acb_submit_fn);
    }
    if (g_probe_state.multi_acb_got_hooked &&
        g_probe_state.multi_acb_submit_got_va != 0u &&
        g_probe_state.orig_multi_acb_submit_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_probe_state.multi_acb_submit_got_va,
                                       multi_acb_hook_fn,
                                       g_probe_state.orig_multi_acb_submit_fn);
    }
    if (locked) {
        opti_probe_got_unlock();
    }

    for (spins = 0u; spins < 50000u; ++spins) {
        if (__atomic_load_n(&g_probe_inflight, __ATOMIC_ACQUIRE) == 0u) {
            break;
        }
        sched_yield();
    }
    if (__atomic_load_n(&g_probe_inflight, __ATOMIC_ACQUIRE) == 0u) {
        /* Unlock splice_lock under seqlock so round-trip dcb_probe -> pssr_got -> dcb_probe
         * never leaves splice_lock.armed_live == 1 while splice_armed == 0! */
        for (spins = 0u; spins < 50000u; ++spins) {
            uint32_t s = __atomic_load_n(&g_probe_live.seq, __ATOMIC_RELAXED);
            if ((s & 1u) != 0u) {
                sched_yield();
                continue;
            }
            if (__atomic_compare_exchange_n(&g_probe_live.seq, &s, s + 1u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                __atomic_thread_fence(__ATOMIC_RELEASE);
                opti_probe_unlock_splice_lock(&g_probe_live.splice_lock);
                __atomic_store_n(&g_probe_live.seq, s + 2u, __ATOMIC_RELEASE);
                break;
            }
        }
        g_probe_state.got_hooked               = 0;
        g_probe_state.submit_got_va            = 0u;
        g_probe_state.orig_submit_fn           = 0u;
        g_probe_state.multi_got_hooked         = 0;
        g_probe_state.multi_submit_got_va      = 0u;
        g_probe_state.orig_multi_submit_fn     = 0u;
        g_probe_state.acb_got_hooked           = 0;
        g_probe_state.acb_submit_got_va        = 0u;
        g_probe_state.orig_acb_submit_fn       = 0u;
        g_probe_state.multi_acb_got_hooked     = 0;
        g_probe_state.multi_acb_submit_got_va  = 0u;
        g_probe_state.orig_multi_acb_submit_fn = 0u;
        __atomic_store_n(&g_probe_state.shared_state, NULL, __ATOMIC_RELEASE);
    }
}

static int opti_probe_trigger(OptiAdapterContext *ctx) {
    OptiEngineFingerprint fp;
    int                   conf            = 0;
    int                   profile_matched = 0;
    uint32_t              disp_w          = 3840u;
    uint32_t              disp_h          = 2160u;
    const char           *suggested;
    int                   have_live_dcb   = 0;

    if (!ctx) {
        return -1;
    }
    (void)opti_probe_retry_lazy_gots(1);
    memset(&g_trig_res, 0, sizeof(g_trig_res));
    memset(&g_trig_wk, 0, sizeof(g_trig_wk));
    memset(&g_trig_snap, 0, sizeof(g_trig_snap));
    memset(&g_trig_diag, 0, sizeof(g_trig_diag));
    g_trig_res.status = (uint32_t)OPTI_PROBE_CAPTURING;

    if (!__atomic_load_n(&g_probe_state.installed, __ATOMIC_ACQUIRE)) {
        if (ctx->config && ctx->config->output_width >= 640u && ctx->config->output_height >= 360u) {
            g_probe_state.disp_w = ctx->config->output_width;
            g_probe_state.disp_h = ctx->config->output_height;
        } else {
            g_probe_state.disp_w = disp_w;
            g_probe_state.disp_h = disp_h;
        }
        __atomic_store_n(&g_probe_state.shared_state, ctx->shared_state, __ATOMIC_RELEASE);
    }
    /* Arm next frame / submit capture as well so repeated clicks get fresh live data */
    __atomic_store_n(&g_probe_live.discovery_misses, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_probe_live.armed, 1u, __ATOMIC_RELEASE);

    /* 1. XOM-safe universal detection & engine/upscaler fingerprinting */
    opti_probe_fingerprint_ctx(ctx, &fp);

    if (opti_adapter_profile_get()->detect(ctx, &conf) == 0) {
        profile_matched = 1;
    }
    if (fp.has_pssr || opti_adapter_pssr_get()->detect(ctx, &conf) == 0) {
        g_trig_res.detected_pssr = 1u;
    }
    if (fp.has_fsr2 || fp.has_fsr3 || opti_adapter_fsr_get()->detect(ctx, &conf) == 0) {
        g_trig_res.detected_fsr2 = 1u;
    }
    if (fp.ue_major >= 4 || opti_adapter_ue_get()->detect(ctx, &conf) == 0) {
        g_trig_res.detected_ue = 1u;
    }

    opti_probe_copy_str(g_trig_res.detected_engine, sizeof(g_trig_res.detected_engine), fp.engine);

    if (ctx->config && ctx->config->output_width >= 640u && ctx->config->output_height >= 360u) {
        disp_w = ctx->config->output_width;
        disp_h = ctx->config->output_height;
    }

    /* 2. Prefer richest live sceAgcDriverSubmitDcb analysis if captured, else active-adapter snap */
    have_live_dcb = opti_probe_read_dcb_diag(&g_trig_diag, &g_trig_res);
    if (have_live_dcb == 2) {
        g_trig_res.detected_pssr = (uint8_t)(g_trig_res.detected_pssr || fp.has_pssr);
        g_trig_res.detected_fsr2 = (uint8_t)(g_trig_res.detected_fsr2 || fp.has_fsr2 || fp.has_fsr3);
        g_trig_res.detected_ue   = (uint8_t)(g_trig_res.detected_ue || (fp.ue_major >= 4));
        opti_probe_copy_str(g_trig_res.detected_engine, sizeof(g_trig_res.detected_engine), fp.engine);
    } else if (opti_probe_read_live_snapshot(&g_trig_snap)) {
        if (g_trig_snap.output_w >= 640u && g_trig_snap.output_h >= 360u) {
            disp_w = g_trig_snap.output_w;
            disp_h = g_trig_snap.output_h;
        }
        g_trig_wk.out       = &g_trig_res;
        g_trig_wk.display_w = disp_w;
        g_trig_wk.display_h = disp_h;
        g_trig_wk.max_depth = OPTI_PROBE_MAX_DEPTH;

        g_trig_res.total_submits = (g_trig_snap.frames_observed > 0u)
                                       ? (g_trig_snap.frames_observed > 0xFFFFFFFFull
                                              ? 0xFFFFFFFFu
                                              : (uint32_t)g_trig_snap.frames_observed)
                                       : 1u;
        g_trig_res.detected_render_w = g_trig_snap.render_w;
        g_trig_res.detected_render_h = g_trig_snap.render_h;
        g_trig_res.detected_output_w = g_trig_snap.output_w;
        g_trig_res.detected_output_h = g_trig_snap.output_h;

        if (g_trig_snap.pm4_word_count > 0u) {
            opti_probe_walk_pm4(&g_trig_wk, g_trig_snap.pm4_words, (size_t)g_trig_snap.pm4_word_count, 0, 0u);
        }

        /* Merge directly observed live hook T# descriptors with authoritative confidence */
        if (g_trig_snap.color.valid) {
            opti_probe_record_candidate_ex(&g_trig_wk, g_trig_snap.color.words, g_trig_snap.color.desc_addr,
                                           (uint8_t)OPTI_ROLE_COLOR, 0.98f);
        }
        if (g_trig_snap.depth.valid) {
            opti_probe_record_candidate_ex(&g_trig_wk, g_trig_snap.depth.words, g_trig_snap.depth.desc_addr,
                                           (uint8_t)OPTI_ROLE_DEPTH, 0.98f);
        }
        if (g_trig_snap.mv.valid) {
            opti_probe_record_candidate_ex(&g_trig_wk, g_trig_snap.mv.words, g_trig_snap.mv.desc_addr,
                                           (uint8_t)OPTI_ROLE_MV, 0.98f);
        }
        if (g_trig_snap.output.valid) {
            opti_probe_record_candidate_ex(&g_trig_wk, g_trig_snap.output.words, g_trig_snap.output.desc_addr,
                                           (uint8_t)OPTI_ROLE_OUTPUT, 0.98f);
        }
        if (g_trig_snap.reactive.valid) {
            opti_probe_record_candidate_ex(&g_trig_wk, g_trig_snap.reactive.words, g_trig_snap.reactive.desc_addr,
                                           (uint8_t)OPTI_ROLE_REACTIVE, 0.95f);
        }
        if (g_trig_res.total_tables == 0u && g_trig_res.candidate_count > 0u) {
            g_trig_res.total_tables = 1u;
        }
        opti_probe_sort_candidates(&g_trig_res, g_trig_wk.cand_gx, g_trig_wk.cand_gy);
        opti_probe_infer_dimensions(&g_trig_res);

        g_trig_diag.submits_seen    = g_trig_res.total_submits;
        g_trig_diag.dispatches_seen = g_trig_res.total_dispatches;
        g_trig_diag.clusters_found  = g_trig_wk.clusters_found;
        opti_probe_build_role_diag(&g_trig_res,
                                   &g_trig_wk.best_cluster,
                                   g_trig_wk.cand_gx,
                                   g_trig_wk.cand_gy,
                                   (uint16_t)(g_trig_wk.best_cluster_gx > 65535u
                                                  ? 65535u
                                                  : g_trig_wk.best_cluster_gx),
                                   g_trig_wk.best_cluster_gy,
                                   &g_trig_diag,
                                   NULL);
    }

    if (ctx->shared_state && g_trig_diag.submits_seen > 0u) {
        (void)opti_probe_publish_dcb_to_shm((OptiSharedState *)ctx->shared_state, &g_trig_diag, 0);
        __atomic_store_n(&g_probe_live.diag_dirty, 0u, __ATOMIC_RELEASE);
    }

    {
        const int has_live_dcb_got =
            ((ctx->agc_submit_dcb_got_va != 0u && (ctx->agc_submit_dcb_got_va & 7ull) == 0u) ||
             (ctx->agc_submit_multi_dcb_got_va != 0u && (ctx->agc_submit_multi_dcb_got_va & 7ull) == 0u));
        const int want_dcb_swap =
            (has_live_dcb_got &&
             ((ctx->config != NULL && opti_config_needs_dcb_work(ctx->config)) ||
              (have_live_dcb == 2 && g_trig_res.candidate_count > 0u)));
        if (profile_matched) {
            suggested = "profile";
        } else if (g_trig_res.detected_pssr) {
            suggested = want_dcb_swap ? "dcb_probe" : "pssr_got";
        } else if (g_trig_res.detected_fsr2) {
            suggested = "fsr2_sigscan";
        } else if (g_trig_res.detected_ue) {
            suggested = "ue_cvar";
        } else {
            suggested = "dcb_probe";
        }
    }

    opti_probe_copy_str(g_trig_res.suggested_adapter, sizeof(g_trig_res.suggested_adapter), suggested);
    snprintf(g_trig_res.summary, sizeof(g_trig_res.summary),
             "Probe (%.32s, %s/%s): submits=%u dispatches=%u clusters=%u tables=%u cands=%u (%ux%u->%ux%u) PSSR=%u FSR2/3=%u UE=%u -> %s",
             ctx->title_id ? ctx->title_id : "unknown",
             g_trig_res.detected_engine,
             fp.upscaler,
             (unsigned)g_trig_res.total_submits,
             (unsigned)g_trig_res.total_dispatches,
             (unsigned)g_trig_diag.clusters_found,
             (unsigned)g_trig_res.total_tables,
             (unsigned)g_trig_res.candidate_count,
             (unsigned)g_trig_res.detected_render_w,
             (unsigned)g_trig_res.detected_render_h,
             (unsigned)g_trig_res.detected_output_w,
             (unsigned)g_trig_res.detected_output_h,
             (unsigned)g_trig_res.detected_pssr,
             (unsigned)g_trig_res.detected_fsr2,
             (unsigned)g_trig_res.detected_ue,
             suggested);
    g_trig_res.status = (uint32_t)OPTI_PROBE_DONE;

    g_probe_state.last_result = g_trig_res;
    return 0;
}

static int opti_probe_get_result(const OptiAdapterContext *ctx, OptiProbeResult *out) {
    if (!out) {
        return -1;
    }
    if (ctx) {
        opti_probe_worker_poll(ctx);
    }
    *out = g_probe_state.last_result;
    return 0;
}

static const OptiAdapter k_opti_adapter_probe = {
    OPTI_ADAPTER_PROBE,
    "dcb_probe",
    50,
    opti_probe_detect,
    opti_probe_install,
    opti_probe_uninstall,
    NULL,
    NULL,
    opti_probe_trigger,
    opti_probe_get_result
};

const OptiAdapter *opti_adapter_probe_get(void) {
    return &k_opti_adapter_probe;
}
