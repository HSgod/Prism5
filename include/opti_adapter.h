/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Universal PS5 upscaler input adapter interface, raw 8-dword GFX10 T#
 * descriptor helpers, OptiFrameInputs contract, DRS control, and DCB/PM4
 * Auto-Probe discovery structures.
 *
 * GFX10 image resource T# bitfield decoding follows AMD RDNA2/GFX10 ISA and
 * ps5-mvfg / ps5-vicefx (GPL-3.0).
 */

#ifndef OPTI_ADAPTER_H
#define OPTI_ADAPTER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "opti_config.h"

#ifdef __cplusplus
extern "C" {
#endif

struct OptiProfile;

/* =========================================================================
 * Adapter Identification
 * ========================================================================= */
typedef enum OptiAdapterKind {
    OPTI_ADAPTER_NONE    = 0,
    OPTI_ADAPTER_PROFILE = 1, /* Game profile vtable / function hooks */
    OPTI_ADAPTER_PSSR    = 2, /* Universal libScePssr.sprx GOT hook */
    OPTI_ADAPTER_FSR2    = 3, /* FidelityFX FSR 2.x / 3.x eboot SigScan hook */
    OPTI_ADAPTER_UE      = 4, /* Unreal Engine 4/5 IConsoleManager DRS + TSR hook */
    OPTI_ADAPTER_PROBE   = 5  /* DCB / PM4 read-only Auto-Probe discovery */
} OptiAdapterKind;

static inline const char *opti_adapter_kind_name(uint32_t kind) {
    switch (kind) {
        case OPTI_ADAPTER_PROFILE: return "profile";
        case OPTI_ADAPTER_PSSR:    return "pssr_got";
        case OPTI_ADAPTER_FSR2:    return "fsr2_sigscan";
        case OPTI_ADAPTER_UE:      return "ue_cvar";
        case OPTI_ADAPTER_PROBE:   return "dcb_probe";
        default:                   return "none";
    }
}

/* =========================================================================
 * Raw 8-Dword GFX10 / RDNA2+ T# Image Resource Descriptor
 * ========================================================================= */
typedef struct OptiGfx10Desc {
    uint32_t words[8];  /* Raw 256-bit GFX10 T# descriptor passed to ps5vk_ps5_set_raw_view */
    uint64_t desc_addr; /* Optional source address in game memory for diagnostics */
    uint8_t  valid;     /* 1 = descriptor populated and sane */
    uint8_t  _pad[7];
} OptiGfx10Desc;

/*
 * GFX10 image resource T# bitfields:
 *   word0[31:0]  = BASE_ADDRESS_LO (256-byte aligned, shift left by 8)
 *   word1[7:0]   = BASE_ADDRESS_HI (bits 39:32 of 256B-aligned addr -> bits 47:40)
 *   word1[28:20] = FORMAT (9-bit GFX10 image format)
 *   word1[31:30] = WIDTH_LO (bits 1:0 of width - 1)
 *   word2[11:0]  = WIDTH_HI (bits 13:2 of width - 1)
 *   word2[27:14] = HEIGHT (bits 13:0 of height - 1)
 */
static inline uint32_t opti_tsharp_width(const uint32_t w[8]) {
    return ((w[1] >> 30) | ((w[2] & 0x0FFFu) << 2)) + 1u;
}

static inline uint32_t opti_tsharp_height(const uint32_t w[8]) {
    return ((w[2] >> 14) & 0x3FFFu) + 1u;
}

static inline uint64_t opti_tsharp_base_addr(const uint32_t w[8]) {
    uint64_t lo = (uint64_t)w[0];
    uint64_t hi = (uint64_t)(w[1] & 0x00FFu);
    return ((hi << 32) | lo) << 8;
}

static inline uint32_t opti_tsharp_format(const uint32_t w[8]) {
    return (w[1] >> 20) & 0x01FFu;
}

static inline uint32_t opti_tsharp_swizzle_mode(const uint32_t w[8]) {
    return (w[3] >> 20) & 0x1Fu;
}

static inline uint32_t opti_tsharp_img_type(const uint32_t w[8]) {
    return (w[3] >> 28) & 0x0Fu;
}

static inline int opti_tsharp_equal(const OptiGfx10Desc *a, const OptiGfx10Desc *b) {
    if (!a || !b || a->valid != b->valid) {
        return 0;
    }
    if (!a->valid) {
        return 1;
    }
    return memcmp(a->words, b->words, sizeof(a->words)) == 0;
}

/* GFX10/RDNA2 DCC/HTILE metadata VA from SQ_IMG_RSRC_WORD6[31:24] | WORD7[31:0] */
static inline uint64_t opti_tsharp_dcc_meta_addr(const uint32_t w[8]) {
    return ((uint64_t)w[7] << 16) | ((uint64_t)(w[6] >> 24) << 8);
}

/* Validates GFX10/RDNA2 T# DCC metadata VA whenever COMPRESSION_EN (WORD6 bit 21) is set. */
static inline int opti_tsharp_dcc_meta_valid(const uint32_t w[8]) {
    uint64_t meta_va;
    if (!w) {
        return 0;
    }
    if ((w[6] & (1u << 21)) == 0u) {
        return 1;
    }
    meta_va = opti_tsharp_dcc_meta_addr(w);
#if defined(__PROSPERO__) || defined(__ORBIS__)
    return (meta_va >= UINT64_C(0x100000) && meta_va < UINT64_C(0x10000000000)) ? 1 : 0;
#else
    /* Host unit tests synthesize DCC descriptors with w[7]=0; still reject non-canonical >=1 TiB VAs */
    return (meta_va < UINT64_C(0x10000000000)) ? 1 : 0;
#endif
}

/* Normalizes a GFX10 2D_ARRAY (type=13) T# view into a plain 2D (type=9) Slice-0 view.
 * Returns 1 if converted, 0 if already non-array or invalid. */
static inline int opti_tsharp_normalize_2d_slice0(OptiGfx10Desc *d) {
    if (!d || !d->valid || opti_tsharp_img_type(d->words) != 13u) {
        return 0;
    }
    d->words[3]  = (d->words[3] & 0x0FFFFFFFu) | (9u << 28);
    d->words[4] &= ~0x1FFFu;
    return 1;
}

/*
 * Builds an 8-dword GFX10 / RDNA2+ T# image descriptor for a PS5 VideoOut
 * scanout buffer (256-byte/2 MiB aligned Direct Memory VA):
 *   hdr10 = 0 -> fmt 56 (IMG_FORMAT_8_8_8_8_UNORM, SDR)
 *   hdr10 = 1 -> fmt 50 (IMG_FORMAT_2_10_10_10_UNORM, HDR10)
 *   tiled_64kb_rx = 1 -> SW_MODE 27 (64KB_R_X, standard PS5 display tiling)
 *   tiled_64kb_rx = 0 -> SW_MODE 0  (LINEAR, word4 = pitch_texels - 1)
 */
static inline void opti_tsharp_build_scanout(uint32_t d[8],
                                             uint64_t addr,
                                             uint32_t w,
                                             uint32_t h,
                                             int      hdr10,
                                             int      tiled_64kb_rx) {
    uint32_t fmt;
    uint32_t sw;
    if (!d || w == 0u || h == 0u) {
        return;
    }
    fmt  = hdr10 ? 50u : 56u;
    sw   = tiled_64kb_rx ? 27u : 0u;
    d[0] = (uint32_t)(addr >> 8);
    d[1] = (uint32_t)((addr >> 40) & 0xFFu) | (fmt << 20) | (((w - 1u) & 3u) << 30);
    d[2] = (((w - 1u) >> 2) & 0x0FFFu) | (((h - 1u) & 0x3FFFu) << 14) | 0x80000000u;
    d[3] = 0x00000FACu | (sw << 20) | (9u << 28);
    d[4] = tiled_64kb_rx ? 0u : ((w - 1u) & 0x3FFFu);
    d[5] = 0x00400000u;
    d[6] = 0u;
    d[7] = 0u;
}

/* =========================================================================
 * PS5 AGC Command Buffer Head (matches ps5vk_agc_command_buffer / libSceAgc)
 * ========================================================================= */
typedef struct OptiAgcCbHead {
    uint32_t *bottom; /* Base of current DCB chunk */
    uint32_t *top;    /* Allocation top */
    uint32_t *up;     /* Current write pointer (advances upward) */
    uint32_t *down;   /* Current limit / constant pool pointer (grows downward) */
} OptiAgcCbHead;

/* =========================================================================
 * Per-Frame Upscaler Inputs (Lock-free render-thread capture -> GPU pipeline)
 * ========================================================================= */
typedef enum OptiMvEncoding {
    OPTI_MV_ENC_RAW_PX        = 0u, /* Signed pixel-space motion vectors (default) */
    OPTI_MV_ENC_UE5_UNORM     = 1u, /* UE5 EncodeVelocityToTexture UNORM [0,1] (0.0 clear, 0.5 center -> NDC [-2,+2]) */
    OPTI_MV_ENC_UE5_NDC_FLOAT = 2u  /* UE5 DilateVelocity signed FP16 NDC [-2,+2] (0x1d PS5 RG16F, no UNORM unpack) */
} OptiMvEncoding;

typedef enum OptiSpliceQueue {
    OPTI_SPLICE_QUEUE_DCB = 0u, /* Graphics PFP/ME DrawCommandBuffer (live IB trampoline allowed) */
    OPTI_SPLICE_QUEUE_ACB = 1u  /* Async Compute MEC queue (STRICTLY read-only probe, NEVER splice!) */
} OptiSpliceQueue;

#define OPTI_CS_SH_REG_BASE  0x0204u /* First GFX10 compute SH register shadowed across IB1 split */
#define OPTI_CS_SH_REG_COUNT 76u     /* [0x0204..0x024F] (COMPUTE_PGM..COMPUTE_USER_DATA_15) */

typedef struct OptiFrameInputs {
    uint64_t frame_index;
    uint64_t timestamp_ns;

    /* Raw GFX10 T# descriptors (bound via ps5vk_ps5_set_raw_view) */
    OptiGfx10Desc color;             /* Jittered render-resolution scene color */
    OptiGfx10Desc depth;             /* Render-resolution depth buffer */
    OptiGfx10Desc motion_vectors;    /* Render-resolution 2D velocity buffer */
    OptiGfx10Desc reactive_mask;     /* Optional FSR2/3 reactive mask */
    OptiGfx10Desc transparency_mask; /* Optional transparency/composition mask */
    OptiGfx10Desc exposure;          /* Optional 1x1 exposure texture */
    OptiGfx10Desc output;            /* Target upscaled output buffer */

    /* Dimensions */
    uint32_t render_width;
    uint32_t render_height;
    uint32_t output_width;
    uint32_t output_height;

    /* Temporal & Camera Parameters */
    float jitter_x;           /* Subpixel jitter offset X (in render pixels) */
    float jitter_y;           /* Subpixel jitter offset Y (in render pixels) */
    float mv_scale_x;         /* Motion vector X scale multiplier */
    float mv_scale_y;         /* Motion vector Y scale multiplier */
    float camera_near;        /* Near clip plane distance */
    float camera_far;         /* Far clip plane distance */
    float camera_fov_y_rad;   /* Vertical FOV in radians */
    float pre_exposure;       /* Scene pre-exposure scalar (default 1.0f) */
    float frame_time_delta_ms;/* Delta time since previous frame in ms */
    float game_sharpness;     /* Game-requested sharpness [0..1] if any */

    /* Frame Flags */
    uint8_t reset;            /* 1 = camera cut / teleport / resize -> reset history */
    uint8_t depth_inverted;   /* 1 = reversed-Z (1.0 near, 0.0 far) */
    uint8_t mv_jittered;      /* 1 = motion vectors contain camera jitter */
    uint8_t hdr_enabled;      /* 1 = HDR / 10-bit or FP16 scene color */
    uint8_t adapter_kind;     /* OptiAdapterKind that produced these inputs */
    uint8_t mv_encoding;      /* OptiMvEncoding (0 = RAW_PX, 1 = UE5_UNORM, 2 = UE5_NDC_FLOAT) */
    uint8_t _pad0[2];

    /* Inline PM4 DCB Window (valid during on_frame_after on render thread only) */
    void     *agc_dcb;          /* Live AGC DrawCommandBuffer handle (OptiAgcCbHead*) for sceAgcCbNop */
    uint32_t *dcb_ptr_before;   /* Game DCB write ptr immediately before original upscaler */
    uint32_t *dcb_ptr_after;    /* Game DCB write ptr immediately after original upscaler */
    uint32_t *dcb_end;          /* End/limit of current DCB chunk (agc_dcb->down) */
    uint32_t  dcb_room_words;   /* Remaining safe capacity in words at dcb_ptr_after */
    uint8_t   dcb_splice_depth; /* IB CALL nesting depth of dcb_splice_pkt (0=root, 1=IB1; >=2 REFUSED!) */
    uint8_t   dcb_splice_queue; /* OptiSpliceQueue (0=DCB allowed, 1=ACB STRICTLY REFUSED!) */
    uint8_t   dcb_split_mode;      /* In:  1 = stage standalone our_IB1 for B8-safe top-level IB1 split */
    uint8_t   dcb_split_skip_orig; /* Out: 1 = caller should skip original upscaler dispatch */
    uint8_t   dcb_split_coalesced;        /* Out: 1 = dcb_split_ib_va embeds [orig_pre | our_IB1 | orig_post | tail_fence] */
    uint8_t   dcb_split_coalesced_chains; /* Out: 1 = dcb_split_ib_va also embeds dcb_split_chain_vas[0..count-1] */
    uint8_t   dcb_split_keep_orig;        /* In:  1 = keep original dispatch running first (e.g. 2D_ARRAY slice-0 overwrite) */
    uint32_t *dcb_splice_pkt;      /* Sealed-DCB 5-dword PKT3_DISPATCH_DIRECT site */
    uint64_t  dcb_split_ib_va;     /* Out: GPU-mapped our_IB1 VA ready for SubmitDcb/MultiDcbs */
    uint32_t  dcb_split_ib_words;  /* Out: dword count of our_IB1 */
    uint32_t  dcb_split_src_words; /* In:  optional depth-0 game IB1 dword count for single-IB1 coalescing */
    uint64_t  dcb_split_src_va;    /* In:  optional depth-0 game IB1 VA (read-only copy into WB_ONION slot) */
    uint32_t  dcb_split_cut_off;   /* In:  optional depth-0 dispatch offset in dwords */
    uint32_t  dcb_split_cut_len;   /* In:  optional depth-0 dispatch length in dwords */
    const uint32_t *dcb_cs_sh_regs;        /* In: optional OPTI_CS_SH_REG_COUNT compute SH shadow [0x0204..0x024F] */
    const uint8_t  *dcb_cs_sh_valid;       /* In: optional OPTI_CS_SH_REG_COUNT validity mask */
    const uint64_t *dcb_split_chain_vas;   /* In: optional depth-0 prior IB1 CHAIN chunk VAs (trailing CHAIN stripped) */
    const uint32_t *dcb_split_chain_words; /* In: optional depth-0 prior IB1 CHAIN chunk dword counts */
    uint32_t        dcb_split_chain_count; /* In: optional count of prior IB1 CHAIN chunks */
    uint32_t        _pad_split_chain;
} OptiFrameInputs;

static inline void opti_frame_inputs_init(OptiFrameInputs *in) {
    if (!in) {
        return;
    }
    memset(in, 0, sizeof(*in));
    in->mv_scale_x          = 1.0f;
    in->mv_scale_y          = 1.0f;
    in->camera_near         = 0.1f;
    in->camera_far          = 10000.0f;
    in->camera_fov_y_rad    = 1.04719755f; /* ~60 deg default */
    in->pre_exposure        = 1.0f;
    in->frame_time_delta_ms = 33.333f;
    in->depth_inverted      = 1u;
}

/* =========================================================================
 * Dynamic Resolution Scaling (DRS) State
 * ========================================================================= */
typedef struct OptiDrsState {
    uint8_t  supported;
    uint8_t  active;
    uint8_t  mip_bias_supported;
    uint8_t  mip_bias_applied; /* CVar readback, not a texture quality measurement */
    float    current_screen_pct;
    float    min_screen_pct;
    float    max_screen_pct;
    uint32_t target_render_w;
    uint32_t target_render_h;
} OptiDrsState;

/* =========================================================================
 * DCB / PM4 Auto-Probe Discovery Structures (Web UI /api/probe)
 * ========================================================================= */
typedef enum OptiProbeStatus {
    OPTI_PROBE_IDLE      = 0,
    OPTI_PROBE_ARMED     = 1,
    OPTI_PROBE_CAPTURING = 2,
    OPTI_PROBE_DONE      = 3,
    OPTI_PROBE_ERROR     = 4
} OptiProbeStatus;

typedef enum OptiProbeRole {
    OPTI_ROLE_UNKNOWN  = 0,
    OPTI_ROLE_COLOR    = 1,
    OPTI_ROLE_DEPTH    = 2,
    OPTI_ROLE_MV       = 3,
    OPTI_ROLE_OUTPUT   = 4,
    OPTI_ROLE_UI       = 5,
    OPTI_ROLE_REACTIVE = 6 /* Optional R8_UNORM reactive / exposure mask */
} OptiProbeRole;

static inline const char *opti_probe_role_str(uint32_t role) {
    switch (role) {
        case OPTI_ROLE_COLOR:    return "color";
        case OPTI_ROLE_DEPTH:    return "depth";
        case OPTI_ROLE_MV:       return "mv";
        case OPTI_ROLE_OUTPUT:   return "output";
        case OPTI_ROLE_UI:       return "ui";
        case OPTI_ROLE_REACTIVE: return "reactive";
        default:                 return "unknown";
    }
}

#define OPTI_PROBE_MAX_CANDIDATES 32u

typedef struct OptiProbeCandidate {
    OptiGfx10Desc desc;
    uint32_t      width;
    uint32_t      height;
    uint32_t      data_format;
    uint32_t      use_count;
    uint8_t       inferred_role; /* OptiProbeRole */
    uint8_t       swizzle_mode;  /* GFX10 SW_MODE tiling ((w[3] >> 20) & 0x1Fu) */
    uint8_t       _pad[2];
    float         confidence;    /* 0.0f .. 1.0f */
} OptiProbeCandidate;

typedef struct OptiProbeResult {
    uint32_t           status; /* OptiProbeStatus */
    uint32_t           total_submits;
    uint32_t           total_dispatches;
    uint32_t           total_tables;
    uint32_t           candidate_count;
    uint8_t            detected_pssr;
    uint8_t            detected_fsr2;
    uint8_t            detected_ue;
    uint8_t            truncated;
    OptiProbeCandidate candidates[OPTI_PROBE_MAX_CANDIDATES];
    char               suggested_adapter[32];
    char               summary[1024];
    uint32_t           detected_render_w;
    uint32_t           detected_render_h;
    uint32_t           detected_output_w;
    uint32_t           detected_output_h;
    char               detected_engine[32];
} OptiProbeResult;

/* =========================================================================
 * Adapter Context & Vtable Interface
 * ========================================================================= */
typedef struct OptiAdapterContext {
    const char               *title_id;
    const char               *game_version;
    uint64_t                  eboot_base;
    uint64_t                  eboot_size;
    uint32_t                  console_model; /* OptiConsoleModel */
    uint32_t                  fw_version;
    const OptiConfig         *config;
    const struct OptiProfile *active_profile;

    /*
     * Core frame callbacks invoked from the game's render thread.
     * STRICT CONTRACT: lock-free, zero-allocation, zero-syscall, zero-blocking!
     */
    void (*on_frame_before)(void *user, const OptiFrameInputs *inputs);
    /*
     * Invoked immediately after the game records its original upscaler.
     * Returns 1 if Prism5 inserted its inline PM4 block into the DCB, 0 otherwise.
     */
    int  (*on_frame_after)(void *user, OptiFrameInputs *inputs);
    void *user_data;

    /* Optional universal zero-INI dynsec GOT handoffs & shared IPC pointer (0/NULL if unset) */
    uint64_t agc_submit_dcb_got_va;
    uint64_t agc_submit_multi_dcb_got_va;
    uint64_t agc_submit_acb_got_va;
    uint64_t agc_submit_multi_acb_got_va;
    uint64_t gnm_submit_cb_got_va;
    uint64_t pssr_size_got_va;
    uint64_t pssr_write_got_va;
    void    *shared_state; /* OptiSharedState* for direct auto_diag reporting */
    uint32_t boot_flags;   /* OptiBootstrapFlags from resolved compat rules */
} OptiAdapterContext;

typedef struct OptiAdapter {
    OptiAdapterKind kind;
    const char     *name;
    int             priority; /* Higher wins: Profile=100, PSSR=80, FSR2=60, UE=40, Probe=10 */

    /* Returns 0 on match (writing 1..100 to *confidence_out), negative on no match. */
    int  (*detect)(const OptiAdapterContext *ctx, int *confidence_out);

    /* Installs hooks with strict byte verification. Returns 0 on success. */
    int  (*install)(OptiAdapterContext *ctx);

    /* Cleanly removes hooks and restores original state on detach/game close. */
    void (*uninstall)(OptiAdapterContext *ctx);

    /* Optional: adjust dynamic resolution scaling bounds (NULL if unsupported). */
    int  (*apply_drs)(OptiAdapterContext *ctx, float min_pct, float max_pct, float fixed_pct);

    /* Optional: query live DRS state (NULL if unsupported). */
    int  (*query_drs)(OptiAdapterContext *ctx, OptiDrsState *out);

    /* Optional: trigger one-shot read-only DCB/T# capture (adapter_probe). */
    int  (*trigger_probe)(OptiAdapterContext *ctx);

    /* Optional: retrieve latest Auto-Probe result. */
    int  (*get_probe_result)(const OptiAdapterContext *ctx, OptiProbeResult *out);
} OptiAdapter;

/* =========================================================================
 * Relocated x86-64 Detour Trampoline Descriptor (adapter_fsr / adapter_profile)
 * Enables safe function detours with guaranteed original-function passthrough
 * whenever upscaling is OFF, OOM-fallback, Rest-Mode paused, or ABI-mismatched.
 * ========================================================================= */
#define OPTI_TRAMPOLINE_MAX_STOLEN 32u
#define OPTI_TRAMPOLINE_STUB_SIZE  128u

typedef enum OptiTrampolineFlags {
    OPTI_TRAMP_FLAG_NONE        = 0u,
    OPTI_TRAMP_FLAG_INSTALLED   = (1u << 0), /* Jump patch active at target_addr */
    OPTI_TRAMP_FLAG_RIP_RELOC   = (1u << 1), /* At least one RIP-relative insn relocated */
    OPTI_TRAMP_FLAG_ABS64_JMP   = (1u << 2), /* 14-byte FF 25 [rip+0] + abs64 detour */
    OPTI_TRAMP_FLAG_REL32_JMP   = (1u << 3), /* 5-byte E9 rel32 detour (within +-2 GiB) */
    OPTI_TRAMP_FLAG_HOST_DRYRUN = (1u << 4)  /* Synthetic non-exec host verification */
} OptiTrampolineFlags;

typedef struct OptiTrampolineInfo {
    uint64_t target_addr;                             /* Original function entry VA */
    uint64_t detour_addr;                             /* Hook function VA */
    uint64_t stub_addr;                               /* RX trampoline VA (call original via this) */
    uint64_t resume_addr;                             /* target_addr + stolen_len */
    uint32_t stolen_len;                              /* Decoded prologue bytes stolen */
    uint32_t stub_len;                                /* Emitted bytes inside stub_addr */
    uint32_t stub_alloc_size;                         /* Mapped allocation size for cleanup */
    uint32_t flags;                                   /* Bitmask of OptiTrampolineFlags */
    uint32_t relocated_insns;                         /* Count of RIP-relative insns relocated */
    uint32_t _pad_tramp;
    uint8_t  orig_bytes[OPTI_TRAMPOLINE_MAX_STOLEN];  /* Saved original prologue bytes */
    uint8_t  patch_bytes[OPTI_TRAMPOLINE_MAX_STOLEN]; /* Jump bytes written to target_addr */
} OptiTrampolineInfo;

static inline void opti_trampoline_init(OptiTrampolineInfo *info) {
    if (!info) {
        return;
    }
    memset(info, 0, sizeof(*info));
}

/* x86-64 instruction-length decoder & relocated detour API (src/adapters/x86_trampoline.c) */
int opti_x86_decode_insn_len(const uint8_t *code,
                             size_t         max_len,
                             int           *is_rip_rel_out,
                             int           *disp_off_out);
int opti_trampoline_build(uint64_t            target_addr,
                          const uint8_t      *target_bytes,
                          size_t              max_bytes,
                          uint64_t            detour_addr,
                          uint64_t            stub_addr,
                          uint8_t            *stub_out,
                          size_t              stub_cap,
                          OptiTrampolineInfo *info_out);
int opti_trampoline_install(uint64_t            target_addr,
                            uint64_t            detour_addr,
                            OptiTrampolineInfo *info_out);
int opti_trampoline_uninstall(OptiTrampolineInfo *info);

/* =========================================================================
 * Adapter Manager Public API (implemented in src/adapters/adapter_manager.c)
 * ========================================================================= */
#define OPTI_MAX_ADAPTERS 16u

int                opti_adapter_register(const OptiAdapter *adapter);
void               opti_adapter_reset_registry(void);
void               opti_adapter_register_builtins(void);
const OptiAdapter *opti_adapter_select(const OptiAdapterContext *ctx, int *out_confidence);
int                opti_adapter_install_active(OptiAdapterContext *ctx);
void               opti_adapter_uninstall_active(OptiAdapterContext *ctx);
const OptiAdapter *opti_adapter_get_active(void);

/* Live read-only Auto-Probe capture feed & ready-to-save .ini generator (adapter_probe.c) */
typedef int (*OptiFgSubmitAppendFn)(void     *user,
                                    uint64_t  dcb_va,
                                    uint32_t  dcb_words,
                                    uint64_t *append_va_out,
                                    uint32_t *append_words_out);

void opti_probe_feed_frame(const OptiFrameInputs *inputs);
void opti_probe_reset_live_capture(void);
void opti_adapter_probe_on_flip_dcb(const void *dcb);
void opti_adapter_probe_set_fg_append(OptiFgSubmitAppendFn    cb,
                                      void                   *user,
                                      const volatile uint8_t *active_flag);
void opti_adapter_probe_set_oom_bypass(int bypass);
int  opti_probe_generate_ini(const OptiProbeResult *probe,
                             const char            *title_id,
                             const char            *game_name,
                             char                  *out_buf,
                             size_t                 out_cap);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_ADAPTER_H */
