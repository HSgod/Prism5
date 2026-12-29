/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * External (.ini / .toml-compatible) and embedded game profile schema.
 * Supports TitleID matching, build fingerprints, universal adapter selection,
 * byte-verified patches (including -1 GiB Direct Memory diet), signature scan
 * rules, and per-game calibration defaults.
 */

#ifndef OPTI_PROFILE_H
#define OPTI_PROFILE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Profile Capacity Limits
 * ========================================================================= */
#define OPTI_PROFILE_MAX_TITLE_IDS    8u
#define OPTI_PROFILE_MAX_PATCHES      32u
#define OPTI_PROFILE_MAX_PATCH_BYTES  32u
#define OPTI_PROFILE_MAX_FINGERPRINTS 8u
#define OPTI_PROFILE_MAX_SIGS         8u
#define OPTI_PROFILE_MAX_DESC_CHAIN   4u

/* =========================================================================
 * Byte-Verified Memory Patch Entry
 * SAFETY RULE: A patch MUST NEVER be written unless memory at (eboot_base + offset)
 * matches `expected[0..length-1]` byte-for-byte. Mismatches are logged and skipped.
 * ========================================================================= */
typedef enum OptiPatchCategory {
    OPTI_PATCH_CAT_GENERAL   = 0,
    OPTI_PATCH_CAT_MEM_DIET  = 1, /* -1 GiB Direct Memory diet site */
    OPTI_PATCH_CAT_PSSR_CTRL = 2, /* PSSR enable/disable/scale patch */
    OPTI_PATCH_CAT_STABILITY = 3, /* Close-game fix / rest-mode / safety fix */
    OPTI_PATCH_CAT_FPS       = 4  /* Frame-cap / DRS unlock patch */
} OptiPatchCategory;

typedef struct OptiBytePatch {
    char     name[48];
    uint64_t offset;                                 /* Offset relative to eboot_base */
    uint8_t  expected[OPTI_PROFILE_MAX_PATCH_BYTES]; /* Original bytes required for match */
    uint8_t  patch[OPTI_PROFILE_MAX_PATCH_BYTES];    /* Replacement bytes to write */
    uint8_t  length;                                 /* 1 .. OPTI_PROFILE_MAX_PATCH_BYTES */
    uint8_t  category;                               /* OptiPatchCategory */
    uint8_t  required_model;                         /* 0=any, 1=Base PS5 only, 2=PS5 Pro only */
    uint8_t  enabled_by_default;                     /* 1 = active unless disabled */
} OptiBytePatch;

/* =========================================================================
 * Build Fingerprint (Advisory report only - individual patches still byte-verify!)
 * ========================================================================= */
typedef struct OptiFingerprint {
    uint64_t offset;     /* Offset relative to eboot_base */
    uint8_t  bytes[16];  /* Expected reference bytes */
    uint8_t  length;     /* 1 .. 16 */
    uint8_t  _pad[7];
} OptiFingerprint;

/* =========================================================================
 * Binary Signature Scan Rule (for statically linked FSR2/3, UE IConsoleManager, etc.)
 * ========================================================================= */
typedef struct OptiSigRule {
    char     name[32];
    uint8_t  pattern[32];
    uint8_t  mask[32];    /* 0xFF = exact match, 0x00 = wildcard */
    uint8_t  length;      /* 1 .. 32 */
    uint8_t  _pad[3];
    int32_t  disp_offset; /* Optional relative displacement adjustment */
} OptiSigRule;

/* =========================================================================
 * Profile-Driven Upscaler Vtable Hook Spec (Zero Hardcoding in Core!)
 * ========================================================================= */
typedef enum OptiDcbSource {
    OPTI_DCB_SRC_NONE       = 0u, /* No DCB discovery rule configured */
    OPTI_DCB_SRC_TLS_CTX    = 1u, /* *(uint64_t *)(fs:0 + dcb_tls_off) + dcb_ctx_off */
    OPTI_DCB_SRC_ARG_DIRECT = 2u, /* (void *)(apply_arg[dcb_arg_index] + dcb_off) */
    OPTI_DCB_SRC_ARG_DEREF  = 3u  /* *(void **)(apply_arg[dcb_arg_index] + dcb_off) */
} OptiDcbSource;

typedef struct OptiVtableHookSpec {
    uint8_t  enabled;
    uint8_t  desc_chain_len;                       /* Number of derefs in desc_chain_off */
    uint8_t  output_arg_index;                     /* apply() arg idx holding output ptr (0=rdi/a) */
    uint8_t  output_deref_obj;                     /* 1 = *(arg + output_obj_off) -> desc_chain */
    uint32_t apply_slot;                           /* Vtable slot index for apply() */
    uint32_t size_slot;                            /* Vtable slot index for size setup() */
    uint32_t input_color_off;                      /* Byte offset in inputs struct for Color */
    uint32_t input_depth_off;                      /* Byte offset in inputs struct for Depth */
    uint32_t input_mv_off;                         /* Byte offset in inputs struct for Motion Vectors */
    uint32_t input_reset_off;                      /* Byte offset in inputs struct for Reset flag */
    uint32_t input_fov_off;                        /* Byte offset in inputs struct for FOV float */
    uint32_t desc_chain_off[OPTI_PROFILE_MAX_DESC_CHAIN]; /* Pointer chain to 8-dword T# */
    uint64_t active_upscaler_rva;                  /* RVA of global active upscaler pointer */
    uint64_t primary_vtable_rva;                   /* RVA of primary upscaler vtable (e.g. PSSR) */
    uint64_t fallback_vtable_rva;                  /* RVA of fallback upscaler vtable (e.g. TAA) */
    uint64_t apply_orig_rva;                       /* Expected RVA of primary apply() */
    uint64_t fallback_apply_orig_rva;              /* Expected RVA of fallback apply() */
    uint64_t reset_pending_rva;                    /* Optional RVA of device-reset request byte */
    uint64_t in_reset_rva;                         /* Optional RVA of in-reset status byte */
    uint64_t flip_stub_rva; /* Optional byte-verified FF 25 PLT stub RVA for fast module injection */
    uint64_t flip_got_rva;  /* Optional verified GOT RVA corresponding to flip_stub_rva */

    /* Profile-driven output T#, render/output dims, jitter, AGC DCB, and flip ABI */
    uint32_t output_obj_off;     /* Byte offset inside output arg for target object ptr */
    uint32_t this_render_w_off;  /* Byte offset in upscaler 'this' obj for render width */
    uint32_t this_render_h_off;  /* Byte offset in upscaler 'this' obj for render height */
    uint32_t this_output_w_off;  /* Byte offset in upscaler 'this' obj for output width */
    uint32_t this_output_h_off;  /* Byte offset in upscaler 'this' obj for output height */
    uint32_t jitter_x_off;       /* Byte offset in upscaler 'this' obj for float jitter_x */
    uint32_t jitter_y_off;       /* Byte offset in upscaler 'this' obj for float jitter_y */
    int32_t  dcb_tls_off;        /* Signed TLS offset from fs:0 (OPTI_DCB_SRC_TLS_CTX) */
    uint32_t dcb_ctx_off;        /* Byte offset from TLS ctx to OptiAgcCbHead */
    uint32_t dcb_off;            /* Byte offset from apply() arg (OPTI_DCB_SRC_ARG_*) */
    uint8_t  dcb_source;         /* OptiDcbSource */
    uint8_t  dcb_arg_index;      /* apply() arg index [0..5] when dcb_source is ARG_* */
    uint8_t  this_arg_index;     /* apply() arg index [0..5] for upscaler 'this' (default 1) */
    uint8_t  flip_is_agc_dcb;    /* 1 = flip_got_rva is sceAgcDcbSetFlip, 0 = sceVideoOutSubmitFlip */
    uint32_t _pad_vtable_end;
    uint64_t reg_bufs_stub_rva;  /* Optional byte-verified sceVideoOutRegisterBuffers2 PLT stub RVA */
    uint64_t reg_bufs_got_rva;   /* Optional verified sceVideoOutRegisterBuffers2 GOT RVA */
} OptiVtableHookSpec;

/* =========================================================================
 * Complete Game Profile Schema
 * ========================================================================= */
typedef struct OptiProfile {
    char     id[32];                                  /* Canonical slug, e.g. "jedi-survivor" */
    char     game_name[96];                           /* Display title */
    char     title_ids[OPTI_PROFILE_MAX_TITLE_IDS][16]; /* e.g. "PPSA07783", "PPSA07784", "*" */
    uint32_t title_id_count;
    char     engine[32];                              /* e.g. "UE4.27", "RAGE9", "Auto" */
    char     min_game_version[24];                    /* e.g. "01.000.000" */

    /* Adapter Routing */
    uint32_t preferred_adapter; /* OptiAdapterKind */
    uint32_t fallback_adapter;  /* OptiAdapterKind */

    /* Default Upscaler, Frame Gen, DRS & Calibration Overrides */
    uint32_t default_upscaler;      /* OptiUpscalerType */
    uint32_t default_quality;       /* OptiQualityPreset */
    uint32_t default_fg_mode;       /* OptiFgMode (default OPTI_FG_OFF) */
    uint32_t default_fg_multiplier; /* OptiFgMultiplier (2 or 3) */
    float    default_drs_min_pct;   /* 25.0f .. 100.0f */
    float    default_drs_max_pct;   /* 25.0f .. 100.0f */
    float    default_rcas_sharpness;/* 0.0f .. 1.0f */
    uint32_t default_jitter_sign;   /* OptiJitterSign */
    float    default_mv_scale_x;
    float    default_mv_scale_y;
    uint8_t  default_depth_inverted;
    uint8_t  default_skip_original;
    uint8_t  is_embedded;           /* 1 = shipped inside ELF; 0 = external disk override */
    uint8_t  is_wildcard;           /* 1 = fallback "*" profile */

    /* Memory Diet (-1 GiB) & VRAM Budget */
    uint32_t default_mem_diet;       /* OptiMemDietMode */
    uint32_t mem_diet_cut_mib;       /* Default 1024 MiB (-1 GiB) */
    uint64_t reserved_vram_budget_mib; /* Soft budget ceiling on Base PS5 */

    /* Optional Unreal Engine CVar Names */
    char     ue_cvar_screen_pct[64];
    char     ue_cvar_drs_min[64];
    char     ue_cvar_drs_max[64];

    /* Profile-driven hooks, fingerprints, signatures & byte-verified patches */
    OptiVtableHookSpec vtable_hook;
    OptiFingerprint    fingerprints[OPTI_PROFILE_MAX_FINGERPRINTS];
    uint32_t           fingerprint_count;
    OptiSigRule        sigs[OPTI_PROFILE_MAX_SIGS];
    uint32_t           sig_count;
    OptiBytePatch      patches[OPTI_PROFILE_MAX_PATCHES];
    uint32_t           patch_count;

    char     notes[256];
} OptiProfile;

/* =========================================================================
 * Profile Parser & Safety Validation API (implemented in src/adapters/adapter_profile.c)
 * ========================================================================= */
void opti_profile_init(OptiProfile *prof);
int  opti_profile_parse_ini(const char *text, size_t len, OptiProfile *out);
int  opti_profile_serialize_ini(const OptiProfile *prof, char *buf, size_t buf_size);
int  opti_profile_matches_title(const OptiProfile *prof, const char *title_id);
/* Known-clean wildcard fallback for an exact unverified profile revision.
 * Never reads disk default.ini and carries no patches, fingerprints, sigs,
 * vtable hook or flip/RegisterBuffers2 hints. */
int  opti_profile_clean_fallback(OptiProfile *out, const char *game_name,
                                 const char *game_version);

/*
 * Strict TitleID / filename validator for Web UI profile uploads.
 * Rejects path traversal ("..", "/", "\\"), control chars, and non-alphanumeric names.
 * Returns 1 if safe, 0 if rejected.
 */
int  opti_profile_validate_title_id(const char *title_id);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_PROFILE_H */
