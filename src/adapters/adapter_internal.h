/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Internal declarations and portable safe-memory / signature-scan helpers
 * shared across src/adapters/.
 */

#ifndef OPTI_ADAPTER_INTERNAL_H
#define OPTI_ADAPTER_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "adapter_api.h"

/* One sample per backoff window. Rotate its position after a PBZ array
 * rejection so periodic sibling DCBs cannot hide a separate 2D pass. */
static inline int opti_probe_discovery_due(uint64_t index, uint32_t misses, int rotate) {
    const unsigned shift = misses < 16u ? 4u : (misses < 48u ? 6u : 8u);
    const unsigned mask = (1u << shift) - 1u;
    return (index & mask) == (rotate ? ((index >> shift) & mask) : 0u);
}

/*
 * Disable Clang -fsanitize=function indirect-call prologue probes (which read
 * [fn_ptr - 8] for Clang RTTI magic) when invoking dynamically generated /
 * relocated machine-code trampoline stubs.
 */
#if defined(__clang__) && !defined(__PROSPERO__)
#if defined(__has_attribute)
#if __has_attribute(no_sanitize)
#define OPTI_NO_SAN_FUNC __attribute__((no_sanitize("function")))
#endif
#endif
#endif
#ifndef OPTI_NO_SAN_FUNC
#define OPTI_NO_SAN_FUNC
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Built-in Adapter Singletons
 * ========================================================================= */
const OptiAdapter *opti_adapter_profile_get(void);
const OptiAdapter *opti_adapter_pssr_get(void);
const OptiAdapter *opti_adapter_fsr_get(void);
const OptiAdapter *opti_adapter_ue_get(void);
const OptiAdapter *opti_adapter_probe_get(void);

/* =========================================================================
 * Portable Safe In-Process Memory Helpers (PS5 __PROSPERO__ & Host Tests)
 * ========================================================================= */
int    opti_mem_is_plausible_addr(uint64_t addr);
size_t opti_mem_readable_span(uint64_t addr, size_t max_len);
int    opti_mem_is_readable(uint64_t addr, size_t len);
int      opti_mem_is_writable(uint64_t addr, size_t len);
uint32_t opti_mem_query_prot(uint64_t addr);
int      opti_mem_read_safe(uint64_t addr, void *dst, size_t len);
int  opti_mem_write_safe(uint64_t addr, const void *src, size_t len);
int  opti_mem_write_relro_ptr(uint64_t slot_addr, uint64_t expected_val, uint64_t new_val);
int  opti_ps5_code_prot_valid(uint32_t prot, int *can_read_out);
void     opti_mem_vma_cache_invalidate(void);
void     opti_mem_vma_epoch_begin(void);
void     opti_mem_vma_epoch_end(void);
uint64_t opti_mem_vma_cache_hits(void);

#define OPTI_VMA_SCAN_DEFAULT_CAP (64u * 1024u * 1024u)

typedef int (*OptiReadableVmaCb)(const uint8_t *data,
                                 size_t         len,
                                 uint64_t       offset_from_base,
                                 void          *user);

int opti_mem_for_each_readable_vma(uintptr_t         base,
                                   size_t            size,
                                   size_t            max_read_bytes,
                                   OptiReadableVmaCb cb,
                                   void             *user);

const uint8_t *opti_mem_find_bytes(const uint8_t *buf,
                                   size_t         buf_len,
                                   const uint8_t *needle,
                                   size_t         needle_len);

const uint8_t *opti_mem_find_ascii_or_utf16le(const uint8_t *buf,
                                              size_t         buf_len,
                                              const char    *needle,
                                              int           *is_utf16_out);
int  opti_mem_verify_and_write_patch(uint64_t       addr,
                                     const uint8_t *expected,
                                     const uint8_t *patch,
                                     size_t         len,
                                     OptiMemReadFn  mem_read,
                                     OptiMemWriteFn mem_write,
                                     void          *mem_ctx,
                                     int           *already_applied_out);

/* =========================================================================
 * Masked Binary Signature Scanner (used by FSR2/3, UE, and Profiles)
 * ========================================================================= */
const uint8_t *opti_sigscan_buffer(const uint8_t *buf,
                                   size_t         buf_len,
                                   const uint8_t *pattern,
                                   const uint8_t *mask,
                                   size_t         pat_len);

int opti_sigscan_parse_pattern(const char *str,
                               uint8_t    *pattern_out,
                               uint8_t    *mask_out,
                               size_t      max_len,
                               uint8_t    *len_out);

/* =========================================================================
 * PSSR Adapter Helpers (ELF Dynamic GOT Scanner & Dispatch Extraction)
 * ========================================================================= */
typedef struct OptiPssrGotSlots {
    uint64_t size_query_slot_rva; /* libScePsml_mfsr2 NID ZLL31lzzxr4 or scePssr* */
    uint64_t cmd_write_slot_rva;  /* libScePsml_mfsr2 NID lrJwpLjKXRc or scePssrDispatch */
    uint64_t avail_check_slot_rva;/* Optional PSSR availability check GOT slot */
    uint32_t matched_imports;     /* Total PSSR-related imports discovered */
    char     lib_name[64];        /* "libScePssr" or "libScePsml_mfsr2" */
} OptiPssrGotSlots;

/*
 * Standard PSSR / libScePsml_mfsr2 dispatch parameter view used by adapter_pssr
 * to extract raw 8-dword GFX10 T# descriptors & temporal parameters.
 */
typedef struct OptiPssrDispatchParams {
    uint32_t color_desc[8];
    uint32_t depth_desc[8];
    uint32_t mv_desc[8];
    uint32_t reactive_desc[8];
    uint32_t exposure_desc[8];
    uint32_t output_desc[8];
    uint32_t render_width;
    uint32_t render_height;
    uint32_t output_width;
    uint32_t output_height;
    float    jitter_x;
    float    jitter_y;
    float    mv_scale_x;
    float    mv_scale_y;
    float    pre_exposure;
    float    frame_time_delta_ms;
    float    camera_near;
    float    camera_far;
    float    camera_fov_y_rad;
    uint8_t  reset;
    uint8_t  depth_inverted;
    uint8_t  mv_jittered;
    uint8_t  hdr_enabled;
    uint8_t  has_reactive;
    uint8_t  has_exposure;
    uint8_t  _pad[2];
} OptiPssrDispatchParams;

int opti_pssr_scan_elf_got(const uint8_t    *elf_image,
                           size_t            elf_len,
                           OptiPssrGotSlots *out_slots);

int opti_pssr_extract_inputs(const OptiPssrDispatchParams *params,
                             const OptiConfig             *cfg,
                             uint64_t                      frame_index,
                             OptiFrameInputs              *out_inputs);

int opti_pssr_dispatch_frame(OptiAdapterContext           *ctx,
                             const OptiPssrDispatchParams *params,
                             uint32_t                     *dcb_before,
                             uint32_t                     *dcb_after,
                             uint32_t                     *dcb_end);

const char *opti_pssr_adapter_last_diag(void);

/* =========================================================================
 * FSR 2.x / 3.x Adapter Helpers (SigScan & FfxFsr2DispatchDescription)
 * ========================================================================= */
typedef enum OptiFsrVersion {
    OPTI_FSR_VER_NONE = 0,
    OPTI_FSR_VER_2_X  = 2,
    OPTI_FSR_VER_3_X  = 3
} OptiFsrVersion;

typedef struct OptiFsrScanMatch {
    uint64_t offset;
    uint32_t version;        /* OptiFsrVersion */
    int      confidence;     /* 1..100 */
    uint8_t  is_string_only; /* 1 = string anchor only (not an executable prologue) */
    uint8_t  _pad_match[3];
    char     rule_name[48];
} OptiFsrScanMatch;

/* Mirror of AMD FidelityFX FfxFsr2DispatchDescription / FfxFsr3UpscalerDispatchDescription */
typedef struct OptiFfxResource {
    void    *resource; /* Pointer to AGC texture object or raw 8-dword T# descriptor */
    uint32_t tsharp[8];/* Optional inline 8-dword GFX10 T# (if resource == NULL) */
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint8_t  has_inline_tsharp;
    uint8_t  _pad[3];
} OptiFfxResource;

typedef struct OptiFfxDispatchDesc {
    void           *command_list;
    OptiFfxResource color;
    OptiFfxResource depth;
    OptiFfxResource motion_vectors;
    OptiFfxResource exposure;
    OptiFfxResource reactive;
    OptiFfxResource transparency_and_composition;
    OptiFfxResource output;
    float           jitter_x;
    float           jitter_y;
    float           mv_scale_x;
    float           mv_scale_y;
    uint32_t        render_width;
    uint32_t        render_height;
    uint8_t         enable_sharpening;
    uint8_t         reset;
    uint8_t         depth_inverted;
    uint8_t         mv_jittered;
    float           sharpness;
    float           frame_time_delta_ms;
    float           pre_exposure;
    float           camera_near;
    float           camera_far;
    float           camera_fov_y_rad;
    float           view_space_to_meters;
} OptiFfxDispatchDesc;

int opti_fsr_scan_buffer(const uint8_t     *buf,
                         size_t             buf_len,
                         const OptiProfile *profile,
                         OptiFsrScanMatch  *out_match);

int opti_fsr_validate_dispatch_desc(const OptiFfxDispatchDesc *desc);

int opti_fsr_extract_inputs(const OptiFfxDispatchDesc *desc,
                            const OptiConfig          *cfg,
                            uint64_t                   frame_index,
                            OptiFrameInputs           *out_inputs);

int opti_fsr_dispatch_frame(OptiAdapterContext        *ctx,
                            const OptiFfxDispatchDesc *desc);

int                       opti_fsr_is_trampoline_active(void);
const OptiTrampolineInfo *opti_fsr_get_trampoline_info(void);
const char               *opti_fsr_adapter_last_diag(void);
int                       opti_fsr_adapter_was_unhooked(void);

/* Two-phase trampoline teardown (restore bytes first, release stub after drain) */
int  opti_trampoline_restore_target(OptiTrampolineInfo *info);
void opti_trampoline_release_stub(OptiTrampolineInfo *info);

/* =========================================================================
 * Unreal Engine 4/5 Adapter Helpers (IConsoleManager CVar Scanner & DRS)
 * ========================================================================= */
typedef struct OptiUeCvarSlot {
    const char *name;
    float      *value_ptr; /* Live float pointer inside TConsoleVariableData or Ref */
    float       original_value;
    uint8_t     found;
    uint8_t     is_int;
    uint8_t     is_shadowed_pair; /* 1 = TConsoleVariableData<T> ShadowedValue[2] pair */
    uint8_t     _pad;
    int32_t    *int_ptr;
    int32_t     original_int;
} OptiUeCvarSlot;

typedef struct OptiUeScanResult {
    int            engine_major; /* 0 = unknown, 4 = UE4, 5 = UE5 */
    int            engine_minor; /* -1 = unknown, else 0..99 */
    int            confidence;
    uint64_t       cvar_anchor_offsets[6];
    uint32_t       anchors_found;
    uint8_t        has_fsr2_plugin;
    uint8_t        has_fsr3_plugin;
    uint8_t        has_tsr;
    uint8_t        has_nanite;
    uint8_t        has_lumen;
    uint8_t        _pad[3];
    char           version_str[32];
    OptiUeCvarSlot screen_pct;
    OptiUeCvarSlot drs_min;
    OptiUeCvarSlot drs_max;
    OptiUeCvarSlot taa_upscaler;
    OptiUeCvarSlot tsr_async_compute;
    OptiUeCvarSlot mip_bias;
} OptiUeScanResult;

int opti_ue_scan_buffer(const uint8_t     *buf,
                        size_t             buf_len,
                        const OptiProfile *profile,
                        OptiUeScanResult  *out_result);

int opti_ue_scan_ctx(const OptiAdapterContext *ctx,
                     OptiUeScanResult         *out_result);

int opti_ue_discover_live_cvars(const OptiAdapterContext *ctx,
                                OptiUeScanResult         *res);

void opti_ue_sync_upscaler_config(const OptiConfig *cfg);

const char *opti_ue_adapter_last_diag(void);

void opti_ue_bind_live_cvars(float   *screen_pct_ptr,
                             float   *drs_min_ptr,
                             float   *drs_max_ptr,
                             int32_t *taa_upscaler_ptr);

/* =========================================================================
 * DCB / PM4 Auto-Probe & Universal Engine Fingerprinter Helpers
 * ========================================================================= */
/* Exact Sony PS5 sceAgcDriverSubmitDcb ABI (verified against ps5vk_queue.c) */
typedef struct OptiProbeAgcSubmitDesc {
    const uint32_t *words;
    uint32_t        word_count;
    uint32_t        _pad;
} OptiProbeAgcSubmitDesc;

typedef struct OptiEngineFingerprint {
    char    engine[48];
    char    upscaler[32];
    char    signals[256];
    int     ue_major;
    int     ue_minor;
    uint8_t has_pssr;
    uint8_t has_fsr3;
    uint8_t has_fsr2;
    uint8_t has_ue_tsr;
    uint8_t has_ue_taau;
    uint8_t has_ue_nanite;
    uint8_t has_ue_lumen;
    uint8_t has_ue_drs;
} OptiEngineFingerprint;

void opti_probe_fingerprint_ctx(const OptiAdapterContext *ctx,
                                OptiEngineFingerprint    *out_fp);
void opti_probe_reset_caches(void);
void opti_probe_request_rediscovery(void);
void opti_probe_worker_poll(const OptiAdapterContext *ctx);
int  opti_probe_is_splice_armed(void);
uint64_t opti_probe_live_sample_count(void);
void opti_probe_continue_capture(void);
const char *opti_probe_adapter_last_diag(void);
void opti_probe_classify_tsharp(const uint32_t words[8],
                                uint32_t       display_w,
                                uint32_t       display_h,
                                uint8_t       *out_role,
                                float         *out_confidence);

int opti_probe_analyze_pm4(const uint32_t  *words,
                           size_t           word_count,
                           uint32_t         display_w,
                           uint32_t         display_h,
                           OptiProbeResult *out_result);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_ADAPTER_INTERNAL_H */
