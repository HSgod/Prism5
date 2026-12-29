/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Single-ELF resident loader & process-injection subsystem API:
 *  - Firmware profile resolution with generic untested-FW fallback
 *  - XOM-safe 4 KiB page-split cross-process memory R/W & byte-verified patching
 *  - Collision-safe code-cave allocator (.eh_frame tail & .text padding scanner)
 *  - Universal PS5 game process watcher (sysctl + sceKernelGetAppInfo)
 *  - Clean reload handoff via loopback HTTP + PID/start-time generation lock
 */

#ifndef OPTI_LOADER_INTERNAL_H
#define OPTI_LOADER_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#include "core/core_internal.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"
#include "loader/hfw03_budget.h"
#include "gpu/gy06_capture.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Firmware Profiles & Untested-FW Support (fw_profile.c)
 * ========================================================================= */
typedef struct OptiFwProfile {
    uint32_t    fw_packed;       /* e.g. 0x11400000 for 11.40; 0 for generic */
    const char *name;            /* e.g. "11.40", "generic" */
    uint8_t     tested;          /* 1 = verified full session; 0 = generic/untested */
    uint8_t     dmem_type;       /* Direct memory type (default 12) */
    uint8_t     extra_disp_bufs; /* Extra display buffers when FG active (default 4) */
    uint8_t     _pad;
} OptiFwProfile;

uint32_t             opti_fw_get_raw_version(void);
const OptiFwProfile *opti_fw_resolve_profile(uint32_t raw_fw);
void                 opti_fw_format_version(uint32_t raw_fw, char *out, size_t out_cap);

/* =========================================================================
 * 2. XOM-Safe Paged Memory R/W & Collision-Safe Code-Cave Allocator (mem_rw.c)
 * ========================================================================= */
#define OPTI_CAVE_MARGIN_BYTES 32u
#define OPTI_CAVE_ALIGN_BYTES  64u

typedef struct OptiCaveRange {
    uint64_t va;
    uint32_t len;
    uint32_t _pad;
} OptiCaveRange;

typedef struct OptiCaveSlot {
    const char *name;
    uint64_t    preferred_va; /* 0 = any free aligned stretch */
    uint32_t    len;
    uint32_t    _pad;
    uint64_t    assigned_va;  /* Output VA (0 = no room) */
} OptiCaveSlot;

typedef struct OptiProcMemCtx {
    int32_t pid;
} OptiProcMemCtx;

/* Injectable 4 KiB-paged R/W & tiered write callbacks (host-testable PS5 policy) */
typedef int (*OptiRawCopyinFn)(void *ctx, uint64_t addr, const void *buf, size_t len);
typedef int (*OptiRawCopyoutFn)(void *ctx, uint64_t addr, void *dst, size_t len);
typedef int (*OptiGetProtFn)(void *ctx, uint64_t page, size_t span);
typedef int (*OptiSetProtFn)(void *ctx, uint64_t page, size_t span, int prot);
typedef int (*OptiProcAliveFn)(void *ctx);
typedef void (*OptiRetrySleepFn)(void *ctx);

typedef struct OptiMemWriteOps {
    OptiRawCopyinFn  kernel_copyin;
    OptiRawCopyinFn  mdbg_copyin;
    OptiRawCopyoutFn kernel_copyout;
    OptiRawCopyoutFn mdbg_copyout;
    OptiGetProtFn    get_prot;
    OptiSetProtFn    set_prot;
    OptiProcAliveFn  is_alive;
    OptiRetrySleepFn sleep_retry;
} OptiMemWriteOps;

int opti_mem_copyin_paged(OptiRawCopyinFn fn,
                          void           *ctx,
                          uint64_t        addr,
                          const void     *src,
                          size_t          len);
int opti_mem_copyout_paged(OptiRawCopyoutFn fn,
                           void            *ctx,
                           uint64_t         addr,
                           void            *dst,
                           size_t           len);
int opti_mem_write_tiered(const OptiMemWriteOps *ops,
                          void                  *ctx,
                          uint64_t               addr,
                          const void            *src,
                          size_t                 len,
                          uint32_t               max_attempts);

int opti_proc_mem_read(int32_t pid, uint64_t addr, void *dst, size_t len);
int opti_proc_mem_write(int32_t pid, uint64_t addr, const void *src, size_t len);

/* Adapter-compatible OptiMemReadFn / OptiMemWriteFn wrappers (ctx = OptiProcMemCtx*) */
int opti_loader_mem_read_cb(void *ctx, uint64_t addr, void *dst, size_t len);
int opti_loader_mem_write_cb(void *ctx, uint64_t addr, const void *src, size_t len);
int opti_loader_mem_read_once_cb(void *ctx, uint64_t addr, void *dst, size_t len);
int opti_loader_mem_write_once_cb(void *ctx, uint64_t addr, const void *src, size_t len);

/* Strict byte-verified single-site patch: 0=applied, 1=already applied, -1=err, -2=mismatch */
int opti_proc_patch_verified(int32_t        pid,
                             uint64_t       addr,
                             const uint8_t *expected,
                             const uint8_t *replacement,
                             size_t         len);

/* Collision-safe padding scanner (pure C11, host-testable) */
uint8_t opti_cave_detect_pad_byte(const uint8_t *area, size_t area_len);
int     opti_cave_place_slots(uint64_t             area_va,
                              const uint8_t       *area_bytes,
                              size_t               area_len,
                              const OptiCaveRange *reserved,
                              size_t               reserved_count,
                              OptiCaveSlot        *slots,
                              size_t               slot_count);

/* PS5 dynamic main-module bounds + .eh_frame / .text cave discovery (zero hardcoded game RVAs) */
typedef struct OptiPs5EbootInfo {
    uint64_t eboot_base;
    uint64_t eboot_size;       /* Covers max(mapsize, (data_base + data_size) - mapbase) */
    uint64_t text_size;
    uint64_t data_base;
    uint64_t data_size;
    uint64_t pltgot;
    uint64_t pltgot_size;      /* Optional bounded .got.plt span from dynsec.pltrela (0 = default) */
    uint64_t relro_end;            /* 16 KiB-aligned PT_GNU_RELRO end VA (0 if unavailable) */
    uint64_t set_flip_rate_got_va; /* Alias for dynsec_got[OPTI_DYNHOOK_SET_FLIP_RATE] */
    uint64_t cave_va;
    size_t   cave_len;
    uint8_t  cave_is_eh_frame;     /* 1 = reserved .eh_frame tail, 0 = .text padding cave */
    uint8_t  has_dynsec_got_map;   /* 1 = kernel dynsec single-pass NID scan succeeded */
    uint8_t  dmem_got_map_complete;/* 1 = required dynsec DMEM relocation tables read completely */
    uint8_t  _pad[5];

    /* Universal 14-slot dynsec NID -> GOT map + unmatched graphics NIDs + loaded PRXs */
    uint64_t              dynsec_got[OPTI_AUTO_DIAG_MAX_HOOKS];
    uint64_t              dmem_get_size_got_va;   /* libkernel sceKernelGetDirectMemorySize (pO96TwzOm5E) */
    uint64_t              dmem_avail_got_va;      /* libkernel sceKernelAvailableDirectMemorySize (C0f7TJcbfac) */
    uint64_t              dmem_alloc_got_va;      /* libkernel sceKernelAllocateDirectMemory (rTXw65xmLIA) */
    uint64_t              dmem_alloc_main_got_va; /* libkernel sceKernelAllocateMainDirectMemory (B+vc2AO2Zrc) */
    uint64_t              dmem_map_got_va;        /* libkernel sceKernelMapDirectMemory (L-Q3LEjIbgA) */
    uint64_t              vo_configure_output_got_va; /* libSceVideoOut sceVideoOutConfigureOutput (w0hLuNarQxY) */
    uint32_t              unmatched_count;
    uint32_t              _pad_unm;
    OptiUnmatchedNidEntry unmatched_gfx_nids[OPTI_AUTO_DIAG_MAX_UNMATCHED];
    char                  loaded_gfx_prxs[256];
} OptiPs5EbootInfo;

/* Pure-C11, host-testable PS5 dynlib/dynsec address & ELF table parsers */
int      opti_ps5_is_kernel_addr(uint64_t addr);
uint64_t opti_ps5_normalize_eboot_addr(uint64_t val, uint64_t mapbase, uint64_t span);
uint64_t opti_ps5_relocate_elf_vaddr(uint64_t val,
                                     uint64_t mapbase,
                                     uint64_t vaddrbase,
                                     uint64_t span);
uint64_t opti_ps5_find_pt_load1_vaddr(const uint8_t *hdr_bytes,
                                      size_t         hdr_len,
                                      uint64_t       mapbase,
                                      uint64_t       vaddrbase,
                                      uint64_t       span);
uint64_t opti_ps5_find_relro_end_vaddr(const uint8_t *hdr_bytes,
                                       size_t         hdr_len,
                                       uint64_t       mapbase,
                                       uint64_t       vaddrbase,
                                       uint64_t       span);
uint64_t opti_ps5_relocate_pltgot_vaddr(uint64_t val,
                                        uint64_t mapbase,
                                        uint64_t vaddrbase,
                                        uint64_t text_size,
                                        uint64_t data_base,
                                        uint64_t data_size,
                                        uint64_t span);
uint64_t opti_ps5_parse_dynamic_pltgot(const uint8_t *dyn_bytes,
                                       size_t         dyn_len,
                                       uint64_t       mapbase,
                                       uint64_t       vaddrbase,
                                       uint64_t       span);
uint64_t opti_ps5_parse_dynamic_pltgot_ex(const uint8_t *dyn_bytes,
                                          size_t         dyn_len,
                                          uint64_t       mapbase,
                                          uint64_t       vaddrbase,
                                          uint64_t       text_size,
                                          uint64_t       data_base,
                                          uint64_t       data_size,
                                          uint64_t       span);
void     opti_ps5_scan_pltrela_bounds(const uint8_t *rela_bytes,
                                      size_t         rela_len,
                                      uint64_t       mapbase,
                                      uint64_t       vaddrbase,
                                      uint64_t       span,
                                      uint64_t      *min_va_inout,
                                      uint64_t      *max_end_inout);
void     opti_ps5_scan_pltrela_bounds_ex(const uint8_t *rela_bytes,
                                         size_t         rela_len,
                                         uint64_t       mapbase,
                                         uint64_t       vaddrbase,
                                         uint64_t       text_size,
                                         uint64_t       data_base,
                                         uint64_t       data_size,
                                         uint64_t       span,
                                         uint64_t      *min_va_inout,
                                         uint64_t      *max_end_inout);
uint64_t opti_ps5_find_got_by_nid(const uint8_t *rela_bytes,
                                  size_t         rela_len,
                                  const uint8_t *sym_bytes,
                                  size_t         sym_len,
                                  const char    *str_bytes,
                                  size_t         str_len,
                                  const char    *nid_prefix,
                                  uint64_t       mapbase,
                                  uint64_t       vaddrbase,
                                  uint64_t       text_size,
                                  uint64_t       data_base,
                                  uint64_t       data_size,
                                  uint64_t       span);
/* Resolve a NID from .pltrela first and fall back to .rela when the first
 * candidate is absent or rejected by is_valid (NULL = accept any candidate).
 * is_valid returns >0 valid, 0 confirmed-invalid page, <0 protection-read
 * error/unknown. Only a confirmed-invalid primary may try the bounded
 * mapbase+r_offset fallback, and only when allow_direct_got_fallback is set;
 * protection-read errors never fall back. */
uint64_t opti_ps5_find_got_by_nid_checked(const uint8_t *pltrela_bytes,
                                          size_t         pltrela_len,
                                          const uint8_t *rela_bytes,
                                          size_t         rela_len,
                                          const uint8_t *sym_bytes,
                                          size_t         sym_len,
                                          const char    *str_bytes,
                                          size_t         str_len,
                                          const char    *nid_prefix,
                                          uint64_t       mapbase,
                                          uint64_t       vaddrbase,
                                          uint64_t       text_size,
                                          uint64_t       data_base,
                                          uint64_t       data_size,
                                          uint64_t       span,
                                          int          (*is_valid)(void *ctx, uint64_t got_va),
                                          void          *ctx,
                                          int            allow_direct_got_fallback);

/* Single-pass multi-NID dynsec scanner over BOTH pltrela AND rela (14 Sony SDK hooks +
 * up to 48 unmatched libSceAgc/VideoOut/Gnm/Pssr/Psml graphics NIDs for diagnostics). */
typedef struct OptiDynsecNidSpec {
    const char *name;
    const char *nid;
} OptiDynsecNidSpec;

extern const OptiDynsecNidSpec g_opti_dynsec_nid_specs[OPTI_AUTO_DIAG_MAX_HOOKS];

uint32_t opti_ps5_scan_dynsec_nids(const uint8_t         *pltrela_bytes,
                                   size_t                 pltrela_len,
                                   const uint8_t         *rela_bytes,
                                   size_t                 rela_len,
                                   const uint8_t         *sym_bytes,
                                   size_t                 sym_len,
                                   const char            *str_bytes,
                                   size_t                 str_len,
                                   const uint8_t         *dyn_bytes,
                                   size_t                 dyn_len,
                                   uint64_t               mapbase,
                                   uint64_t               vaddrbase,
                                   uint64_t               text_size,
                                   uint64_t               data_base,
                                   uint64_t               data_size,
                                   uint64_t               span,
                                   uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                   OptiUnmatchedNidEntry *unmatched_out,
                                   uint32_t               unmatched_cap,
                                   uint32_t              *unmatched_count_out);
/* Validation-backed variant: when the primary relocated candidate is confirmed
 * invalid by is_valid (<0 means protection-read error and never falls back)
 * and allow_direct_got_fallback is set, only a bounded mapbase+r_offset direct
 * candidate is retried and must itself pass is_valid before use. */
uint32_t opti_ps5_scan_dynsec_nids_checked(const uint8_t         *pltrela_bytes,
                                           size_t                 pltrela_len,
                                           const uint8_t         *rela_bytes,
                                           size_t                 rela_len,
                                           const uint8_t         *sym_bytes,
                                           size_t                 sym_len,
                                           const char            *str_bytes,
                                           size_t                 str_len,
                                           const uint8_t         *dyn_bytes,
                                           size_t                 dyn_len,
                                           uint64_t               mapbase,
                                           uint64_t               vaddrbase,
                                           uint64_t               text_size,
                                           uint64_t               data_base,
                                           uint64_t               data_size,
                                           uint64_t               span,
                                           int    (*is_valid)(void *ctx, uint64_t got_va),
                                           void                  *valid_ctx,
                                           int                    allow_direct_got_fallback,
                                           uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                           OptiUnmatchedNidEntry *unmatched_out,
                                           uint32_t               unmatched_cap,
                                           uint32_t              *unmatched_count_out);

/* Fast single-pass scanner for the 4 libkernel DMEM GOT slots + 4 rtld sibling GOT slots. */
uint32_t opti_ps5_scan_dmem_nids(const uint8_t *rela_bytes,
                                 size_t         rela_len,
                                 const uint8_t *sym_bytes,
                                 size_t         sym_len,
                                 const char    *str_bytes,
                                 size_t         str_len,
                                 uint64_t       mapbase,
                                 uint64_t       vaddrbase,
                                 uint64_t       text_size,
                                 uint64_t       data_base,
                                 uint64_t       data_size,
                                 uint64_t       span,
                                 uint64_t       dmem_out[4],
                                 uint64_t       sib_out[4]);
uint32_t opti_ps5_scan_dmem_nids_checked(const uint8_t *rela_bytes,
                                         size_t         rela_len,
                                         const uint8_t *sym_bytes,
                                         size_t         sym_len,
                                         const char    *str_bytes,
                                         size_t         str_len,
                                         uint64_t       mapbase,
                                         uint64_t       vaddrbase,
                                         uint64_t       text_size,
                                         uint64_t       data_base,
                                         uint64_t       data_size,
                                         uint64_t       span,
                                         int    (*is_valid)(void *ctx, uint64_t got_va),
                                         void          *valid_ctx,
                                         int            allow_direct_got_fallback,
                                         uint64_t       dmem_out[4],
                                         uint64_t       sib_out[4]);

/* Image-base-relative dynsec GOT fallback scope: only the confirmed Metaphor
 * ReFantazio PPSA20800 01.013.000 Base layout, never other titles/versions. */
static inline int opti_ps5_metaphor_reloc_scope(const char *title_id,
                                                const char *game_version,
                                                uint32_t    console_model) {
    return console_model == (uint32_t)OPTI_CONSOLE_BASE &&
           title_id && strcmp(title_id, "PPSA20800") == 0 &&
           game_version && strcmp(game_version, "01.013.000") == 0;
}

int opti_eboot_discover_dmem_fast_ps5(int32_t pid, OptiPs5EbootInfo *out,
                                      int allow_direct_got_fallback);
int opti_eboot_discover_ps5(int32_t pid, OptiPs5EbootInfo *out,
                            int allow_direct_got_fallback);
int opti_cave_discover_ps5(int32_t   pid,
                           uint64_t *eboot_base_out,
                           uint64_t *eboot_size_out,
                           uint64_t *cave_va_out,
                           size_t   *cave_len_out);
int opti_cave_make_exec_ps5(int32_t pid, uint64_t cave_va, size_t cave_len);

/* =========================================================================
 * 3. Universal PS5 Game Process Watcher (proc_watch.c)
 * ========================================================================= */
typedef struct OptiWatchedProc {
    int32_t          pid;
    OptiProcRunState run_state;
    char             title_id[16];
    char             comm[32];
} OptiWatchedProc;

/* The HDMI request precedes the in-game low-memory check. Avoid changing
 * output on these titles when the loader already sees critical pressure. */
static inline int opti_skip_early_120(int defer, int known, uint64_t free_bytes) {
    return defer && known && free_bytes <= (UINT64_C(96) << 20);
}

static inline int opti_gta_title_id(const char *title) {
    return title && (!strcmp(title, "PPSA38500") || !strcmp(title, "PPSA01547"));
}

/* Verified param.json game identity for the whole attach. The first
 * successful read is authoritative; later failed reads never erase it and
 * later successful reads only fill fields that were still empty. Reset when
 * a new game attach starts or teardown completes. */
typedef struct OptiParamIdentityCache {
    char    name[128];
    char    version[32];
    char    path[192];
    uint8_t known;
} OptiParamIdentityCache;

static inline void opti_param_identity_reset(OptiParamIdentityCache *cache) {
    if (cache) {
        memset(cache, 0, sizeof(*cache));
    }
}

static inline void opti_param_identity_copy_first(char *dst, size_t cap, const char *src) {
    size_t n;
    if (!dst || cap == 0u || !src || !src[0] || dst[0] != '\0') {
        return;
    }
    n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static inline int opti_param_identity_merge(OptiParamIdentityCache *cache,
                                            int                     read_ok,
                                            const char              *name,
                                            const char              *version,
                                            const char              *path) {
    if (!cache) {
        return 0;
    }
    if (!read_ok) {
        return cache->known ? 1 : 0;
    }
    opti_param_identity_copy_first(cache->name, sizeof(cache->name), name);
    opti_param_identity_copy_first(cache->version, sizeof(cache->version), version);
    opti_param_identity_copy_first(cache->path, sizeof(cache->path), path);
    cache->known = 1u;
    return 1;
}

static inline const char *opti_param_identity_version(const OptiParamIdentityCache *cache) {
    return (cache && cache->known) ? cache->version : "";
}

/* One verified game-version identity per attach; later failed reads never
 * erase an already verified version. */
typedef struct OptiGtaVersionCache {
    char    version[32];
    uint8_t known;
} OptiGtaVersionCache;

static inline void opti_gta_version_reset(OptiGtaVersionCache *cache) {
    if (cache) {
        memset(cache, 0, sizeof(*cache));
    }
}

static inline int opti_gta_version_merge(OptiGtaVersionCache *cache, int read_ok,
                                         const char *version) {
    if (!cache) {
        return 0;
    }
    if (!read_ok || !version || version[0] == '\0') {
        return cache->known ? 1 : 0;
    }
    if (!cache->known || cache->version[0] == '\0') {
        size_t n = strlen(version);
        if (n >= sizeof(cache->version)) {
            n = sizeof(cache->version) - 1u;
        }
        memcpy(cache->version, version, n);
        cache->version[n] = '\0';
        cache->known      = 1u;
    }
    return 1;
}

/* gta-vi offsets/hooks were verified on 01.002.x, not 01.003.001 (embedded or
 * disk copy). Unknown identity also fails closed; known 01.002.x keeps profile. */
static inline int opti_profile_unverified_gta_1003(const char *title, const char *version,
                                                   const char *profile_id) {
    return title && profile_id &&
           !strcmp(title, "PPSA38500") && !strcmp(profile_id, "gta-vi") &&
           (!version || version[0] == '\0' || !strcmp(version, "01.003.001"));
}

/* GTA VI 01.003.001 has no verified profile memory sites. Never auto-apply
 * the generic early-diet GOT hook there; missing identification also fails
 * closed before any risky automation. Known 01.002.x keeps existing behavior. */
static inline int opti_gta_1003_generic_diet_blocked(const char *title, const char *version) {
    if (!opti_gta_title_id(title)) {
        return 0;
    }
    return !version || version[0] == '\0' || !strcmp(version, "01.003.001");
}

/* Keep native timing on the reported revision if its profile is incomplete.
 * Unknown GTA identity also keeps native timing instead of forcing 120 Hz. */
static inline int opti_keep_native_refresh(int guarded, const char *title,
        const char *version, unsigned applied, unsigned skipped) {
    if (!guarded || !opti_gta_title_id(title) || (applied != 0u && skipped == 0u)) {
        return 0;
    }
    return !version || version[0] == '\0' || !strcmp(version, "01.003.001");
}

/* Only expire the pre-module watch after observing the game still running.
 * Time spent in teardown, a delayed exit, or a game already gone is not
 * evidence of a good boot. Applies to every title. */
#define OPTI_EARLY_DIET_BOOT_WATCH_MS 20000u
static inline int opti_early_diet_boot_watch_elapsed(OptiProcRunState state,
                                                     uint64_t start_ms, uint64_t now_ms) {
    return state == OPTI_PROC_RUNNING && start_ms && now_ms > start_ms &&
           now_ms - start_ms > OPTI_EARLY_DIET_BOOT_WATCH_MS;
}

static inline int opti_early_diet_boot_watch_should_clear(int boot_watch, int injected,
                                                          uint32_t loader_spawned,
                                                          OptiProcRunState state,
                                                          uint64_t start_ms,
                                                          uint64_t now_ms) {
    return boot_watch && !injected && loader_spawned == 0u &&
           opti_early_diet_boot_watch_elapsed(state, start_ms, now_ms);
}

/* A successful module injection still needs the zero-frame rollback watch
 * whenever an early diet is active. Exact HFW03 uses its own cut marker and
 * must arm the watch only when that cut was actually installed; other dieted
 * titles and GY25 keep the existing generic/gy12 arming rules. */
static inline int opti_early_diet_boot_watch_should_arm_after_inject(int dmem_diet_hooked,
                                                                     int hfw_target,
                                                                     uint32_t hfw03_cut_mib,
                                                                     int gy12_active) {
    return (dmem_diet_hooked && (!hfw_target || hfw03_cut_mib != 0u)) || gy12_active;
}

/* Diagnostic opt-in only after an explicit idle save. A stored OFF profile
 * alone must never change normal startup or suppress profile loading. */
static inline int opti_deferred_start_title(uint32_t model, const char *title) {
    return model == OPTI_CONSOLE_BASE &&
           (!strcmp(title, "PPSA25286") || !strcmp(title, "PPSA20396"));
}

static inline int opti_wait_for_effect(uint32_t model, const char *title, int edited_idle,
                                       const OptiConfig *cfg) {
    return edited_idle && opti_deferred_start_title(model, title) &&
           cfg->fg_mode == OPTI_FG_OFF && cfg->upscaler == OPTI_UPSCALER_OFF;
}

/*
 * Non-blocking co-existence guard: a newly launched title may be held in SSTOP
 * briefly while another boot-time tuner runs. Poll it from the daemon loop
 * instead of sleeping for seconds inside one iteration, and attach only after
 * a full 250 ms running settle window. Log the paused notice once per PID.
 */
#define OPTI_COEXIST_SETTLE_MS   250u
#define OPTI_COEXIST_POLL_GAP_MS 250u

typedef struct OptiCoexistGuard {
    int32_t  pid;
    uint8_t  paused_logged;
    uint8_t  gap_pending;
    uint8_t  _pad[2];
    uint64_t resumed_ms;
    uint64_t last_step_ms;
} OptiCoexistGuard;

static inline void opti_coexist_guard_reset(OptiCoexistGuard *g) {
    if (g) {
        memset(g, 0, sizeof(*g));
    }
}

/* Preserve the per-PID state when the daemon skips polling for a moment.
 * The next RUNNING sample must confirm a fresh full settle window. */
static inline void opti_coexist_guard_gap(OptiCoexistGuard *g) {
    if (g && g->pid != 0) {
        g->gap_pending = 1u;
    }
}

static inline int opti_coexist_guard_step(OptiCoexistGuard *g,
                                          int32_t           pid,
                                          OptiProcRunState  state,
                                          uint64_t          now_ms,
                                          int              *newly_paused,
                                          int              *newly_resumed) {
    if (newly_paused) {
        *newly_paused = 0;
    }
    if (newly_resumed) {
        *newly_resumed = 0;
    }
    if (!g || pid <= 0) {
        return 0;
    }
    if (g->pid != pid) {
        memset(g, 0, sizeof(*g));
        g->pid = pid;
        g->last_step_ms = now_ms ? now_ms : 1u;
    }
    {
        const int gap = g->gap_pending ||
                        (g->last_step_ms != 0u && now_ms > g->last_step_ms &&
                         now_ms - g->last_step_ms > OPTI_COEXIST_POLL_GAP_MS);
        if (gap) {
            g->gap_pending = 0u;
            if (state == OPTI_PROC_RUNNING && g->paused_logged) {
                g->resumed_ms = now_ms ? now_ms : 1u;
            }
        }
        g->last_step_ms = now_ms ? now_ms : 1u;
    }
    if (state == OPTI_PROC_SUSPENDED) {
        g->resumed_ms = 0u;
        if (!g->paused_logged) {
            g->paused_logged = 1u;
            if (newly_paused) {
                *newly_paused = 1;
            }
        }
        return 1;
    }
    if (state != OPTI_PROC_RUNNING) {
        opti_coexist_guard_reset(g);
        return 0;
    }
    if (!g->paused_logged) {
        opti_coexist_guard_reset(g);
        return 0;
    }
    if (g->resumed_ms == 0u) {
        g->resumed_ms = now_ms ? now_ms : 1u;
        if (newly_resumed) {
            *newly_resumed = 1;
        }
    }
    if (now_ms >= g->resumed_ms && now_ms - g->resumed_ms < OPTI_COEXIST_SETTLE_MS) {
        return 1;
    }
    opti_coexist_guard_reset(g);
    return 0;
}

void             opti_loader_raise_privileges(void);
void             opti_loader_set_process_name(const char *name);
void             opti_loader_notify(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));
int              opti_proc_looks_like_game_title(const char *s);
int              opti_proc_extract_title_id(const void *app_info_buf,
                                            size_t      buf_len,
                                            char        out_title[16]);
int              opti_proc_find_active_game(OptiWatchedProc *out);
int              opti_proc_find_active_game_ex(const char *data_dir, OptiWatchedProc *out);
OptiProcRunState opti_proc_query_state(int32_t pid);

/* Lightweight PS5 param.json parser & multi-path reader (extracts real game title + version) */
int opti_proc_parse_param_json(const char *json,
                               size_t      json_len,
                               char        out_name[128],
                               char        out_ver[32]);
int opti_proc_is_media_app_param_json(const char *json, size_t json_len);
int opti_proc_is_media_app_in_root(const char *root_prefix, const char *title_id);
int opti_proc_is_media_app(const char *title_id);
int opti_proc_read_param_json_in_root(const char *root_prefix,
                                      const char *title_id,
                                      char        out_name[128],
                                      char        out_ver[32],
                                      char        out_path[192]);
int opti_proc_read_param_json(const char *title_id,
                              char        out_name[128],
                              char        out_ver[32],
                              char        out_path[192]);
/* Read param.json and merge into the per-attach identity cache. Returns 1
 * when a verified identity is available after the attempt, 0 when unknown.
 * The _in_root variant exists for deterministic host tests of the same path. */
int opti_param_identity_read_cached_in_root(OptiParamIdentityCache *cache,
                                            const char             *root_prefix,
                                            const char             *title_id);
int opti_param_identity_read_cached(OptiParamIdentityCache *cache,
                                    const char             *title_id);

/* =========================================================================
 * 4. Reload Handoff via PID / Start-Time Lock & Port (handoff.c)
 * ========================================================================= */
typedef struct OptiHandoffLock {
    char     pid_path[512];
    int32_t  self_pid;
    int64_t  self_start_us;
} OptiHandoffLock;

int64_t opti_handoff_proc_start_us(int32_t pid);
int     opti_handoff_request_prev_exit(uint16_t port, int timeout_ms);
int     opti_handoff_claim(OptiHandoffLock *lock, const char *data_dir, uint16_t http_port);
int     opti_handoff_was_superseded(const OptiHandoffLock *lock);
void    opti_handoff_release(const OptiHandoffLock *lock);

/* =========================================================================
 * 5. ELF64 PIE/SCE Module Relocator & Self-Injector (module_inject.c)
 * ========================================================================= */
#define OPTI_ELF_MAX_NEEDED 32u

typedef struct OptiElfModulePlan {
    uint64_t lo_va;
    uint64_t hi_va;
    uint64_t total_size;       /* 16 KiB aligned span from lo_va to hi_va */
    uint64_t entry_rva;        /* e_entry - lo_va */
    uint64_t dynlibdata_off;   /* PT_SCE_DYNLIBDATA file offset (0 for SysV) */
    uint64_t dynlibdata_sz;
    uint64_t strtab_off;
    uint64_t strsz;
    uint64_t symtab_off;
    uint64_t symsz;
    uint64_t rela_off;
    uint64_t relasz;
    uint64_t jmprel_off;
    uint64_t pltrelsz;
    uint64_t init_array_rva;
    uint64_t init_array_sz;
    uint32_t pt_load_count;
    uint32_t needed_count;
    uint32_t needed_str_off[OPTI_ELF_MAX_NEEDED];
    uint16_t needed_mod_id[OPTI_ELF_MAX_NEEDED];
    uint8_t  is_sce_module;
    uint8_t  _pad[3];
} OptiElfModulePlan;

typedef struct OptiElfRelocReport {
    uint32_t relatives_applied;
    uint32_t locals_applied;
    uint32_t imports_resolved;
    uint32_t weak_zeroed;
    uint32_t imports_failed;
    uint32_t _pad;
    uint64_t fnv1a_checksum;
} OptiElfRelocReport;

typedef int (*OptiElfResolveImportFn)(void       *ctx,
                                      const char *soname,
                                      const char *nid,
                                      const char *raw_sym,
                                      uint64_t   *addr_out);

#define OPTI_FORCE120_MAX_SLOTS 4u

typedef struct OptiForce120Data {
    uint64_t fn_open;         /* +0x00: sceVideoOutOpen */
    uint64_t fn_is_supported; /* +0x08: sceVideoOutIsOutputSupported */
    uint64_t fn_configure;    /* +0x10: sceVideoOutConfigureOutput */
    uint32_t status;          /* +0x18: 0=pending, 1=120Hz active, 2=60Hz fallback */
    uint32_t last_game_mode;  /* +0x1C: last mode passed by game to ConfigureOutput */
    uint32_t cfg_calls;       /* +0x20: number of intercepted ConfigureOutput calls */
    uint32_t open_calls;      /* +0x24: number of intercepted sceVideoOutOpen calls */
    int32_t  last_handle;     /* +0x28: last handle returned by sceVideoOutOpen */
    int32_t  last_sup_rc;     /* +0x2C: last sceVideoOutIsOutputSupported(15) return code */
    int32_t  last_cfg_rc;     /* +0x30: last sceVideoOutConfigureOutput(15) return code */
    int32_t  last_bus_type;   /* +0x34: last busType passed to sceVideoOutOpen */
} OptiForce120Data;

/* Position-independent x86-64 loader thread handoff block (strictly 768 B; hot fields <= 0x7F for disp8) */
typedef struct OptiInjectHandoff {
    uint32_t spawned;           /* +0x000: atomic one-shot spawn flag (0 -> 1) */
    int32_t  fallback_errno;    /* +0x004: FlexibleMemory SCE rc, or mmap sentinel (-1/-2/-3) */
    uint64_t stage;             /* +0x008: 1 = region mapped; 0xE1 = alloc failed */
    uint64_t image_size;        /* +0x010: Aligned module span in bytes */
    uint64_t dms_end;           /* +0x018: Direct memory ceiling for sceKernelAllocateDirectMemory */
    int64_t  alloc_errno;       /* +0x020: Last Direct Memory return code (or open/read error) */
    uint64_t alloc_method;      /* +0x028: 1 = DirectMemory, 2 = mmap, 3 = FlexibleMemory */
    uint64_t image_ready;       /* +0x030: Daemon -> thread: image file written */
    uint64_t image_loaded;      /* +0x038: Thread -> daemon: 1=ok, 2=short, 3=open failed, 4=copyin */
    uint64_t exec_ready;        /* +0x040: Daemon -> thread: kernel_mprotect RWX verified */
    uint64_t abort_flag;        /* +0x048: Daemon -> thread: abort cleanly */
    uint64_t fn_alloc_direct;   /* +0x050: sceKernelAllocateDirectMemory */
    uint64_t fn_map_direct;     /* +0x058: sceKernelMapDirectMemory */
    uint64_t fn_map_flex;       /* +0x060: sceKernelMapFlexibleMemory (libkernel IWIBBdTHit4) */
    uint64_t fn_mmap;           /* +0x068: mmap (libkernel/libc fallback) */
    uint64_t fn_usleep;         /* +0x070: sceKernelUsleep */
    uint64_t fn_get_dmem_size;  /* +0x078: sceKernelGetDirectMemorySize */
    uint64_t load_base;         /* +0x080: Allocated RW module base VA in game process */
    uint64_t image_checksum;    /* +0x088: Thread -> daemon: FNV-1a 64-bit checksum */
    uint64_t called;            /* +0x090: Thread -> daemon: module_start returned */
    int64_t  call_result;       /* +0x098: Thread -> daemon: module_start return code */
    uint64_t entry_rva;         /* +0x0A0: module_start RVA */
    uint64_t init_array_rva;    /* +0x0A8: DT_INIT_ARRAY RVA (0 if none) */
    uint64_t init_array_cnt;    /* +0x0B0: Number of uint64_t entries in DT_INIT_ARRAY */
    uint64_t tid;               /* +0x0B8: ScePthread handle */
    uint64_t fn_pthread_create; /* +0x0C0: scePthreadCreate */
    uint64_t fn_open;           /* +0x0C8: open */
    uint64_t fn_read;           /* +0x0D0: read */
    uint64_t fn_close;          /* +0x0D8: close */
    uint64_t fn_release_direct; /* +0x0E0: sceKernelReleaseDirectMemory */
    uint64_t orig_flip_va;      /* +0x0E8: active trigger target VA (indirect tail-jump) */

    char     thread_name[16];   /* +0x0F0: "Prism5Loader" (13 B incl. NUL) */
    char     img_path[256];     /* +0x100 */
    char     boot_path[248];    /* +0x200: Path to <data_dir>/prism5_boot.bin */
    uint64_t boot_va;           /* +0x2F8: Direct OptiModuleBootstrap* VA (sandbox copyin) */
} OptiInjectHandoff;

typedef struct OptiDmemDietData {
    uint64_t fn_get_size;       /* +0x00: real sceKernelGetDirectMemorySize */
    uint64_t fn_avail;          /* +0x08: real sceKernelAvailableDirectMemorySize */
    uint64_t fn_alloc;          /* +0x10: real sceKernelAllocateDirectMemory */
    uint64_t real_total;        /* +0x18: real total Direct Memory observed in target */
    uint64_t capped_total;      /* +0x20: 2 MiB-aligned (real_total - cut_bytes), 0 = inactive */
    uint64_t cut_bytes;         /* +0x28: soft reserved bytes kept free for Prism5 */
    uint32_t get_calls;         /* +0x30: intercepted GetDirectMemorySize call count */
    uint32_t clamp_calls;       /* +0x34: intercepted Available/Allocate/AllocateMain range clamps */
    uint64_t fn_alloc_main;     /* +0x38: real sceKernelAllocateMainDirectMemory */
    uint64_t rescue_ceiling;    /* +0x40: hard ceiling = 2 MiB-aligned (real_total - floor_bytes) */
    uint64_t floor_bytes;       /* +0x48: hard reserve floor enforced even on rescue retries */
    uint32_t alloc_calls;       /* +0x50: total intercepted AllocateDirectMemory calls */
    uint32_t main_calls;        /* +0x54: total intercepted AllocateMainDirectMemory calls */
    uint32_t rescue_calls;      /* +0x58: bounded rescue retries against rescue_ceiling */
    uint32_t rescue_fail_calls; /* +0x5C: rescue retries stopped by hard rescue_ceiling floor */
    uint64_t fn_lazy_init;      /* +0x60: get_va + OPTI_DMEM_GET_LAZY_INIT_OFF (self-init when get_calls==0) */
    uint64_t fn_va_guard;       /* +0x68: optional 1-shot 32-bit VA window reservation core (0 if inactive) */
} OptiDmemDietData;

typedef struct OptiVaWinGuardData {
    uint64_t orig_fn[4];        /* +0x00..+0x18: up to 4 hooked libkernel orig targets */
    uint64_t fn_reserve_vr;     /* +0x20: sceKernelReserveVirtualRange (7oxv3PPCumo) */
    uint64_t fn_munmap;         /* +0x28: sceKernelMunmap */
    uint64_t reserved_va;       /* +0x30: OUT: confirmed VA inside [0x2_0002_0000..0x3_0000_0000) */
    uint64_t reserved_len;      /* +0x38: OUT: confirmed reserved bytes (32 MiB or 0) */
    uint32_t state;             /* +0x40: 0=armed, 1=running, 2=ok, 3=failed */
    int32_t  last_rc;           /* +0x44: OUT: sceKernelReserveVirtualRange rc */
    uint64_t target_va;         /* +0x48: 0x2_FE00_0000 */
    uint64_t target_len;        /* +0x50: 32 MiB (0x02000000) */
    uint64_t _pad;              /* +0x58: 16B alignment -> total 96 bytes */
} OptiVaWinGuardData;

#define OPTI_VA_GUARD_MAX_SLOTS 4u
#define OPTI_VA_GUARD_TARGET_VA UINT64_C(0x2FE000000)
#define OPTI_VA_GUARD_TARGET_LEN (UINT64_C(32) << 20)

/* Byte offset of the callable lazy-init core inside opti_inject_emit_dmem_get_hook() */
#define OPTI_DMEM_GET_LAZY_INIT_OFF 14u

#define OPTI_MAX_SANDBOX_MOUNTS 4u

typedef struct OptiInjectSession {
    int32_t  target_pid;
    uint8_t  injected;
    uint8_t  got_hooked;
    uint8_t  force120_hooked;
    uint8_t  force120_status; /* 0=off, 1=120Hz active, 2=60Hz fallback, 3=armed/pending */
    uint8_t  early_reg_hooked;
    uint8_t  early_reg_gy06;  /* 1 = GY06 journal layout uses the full 2048 B tail */
    uint8_t  dmem_diet_hooked;
    uint8_t  va_guard_hooked;
    uint8_t  alloc_method;    /* 1 = Direct Memory, 2 = mmap fallback, 3 = Flexible Memory */
    uint8_t  loader_spawned;  /* 1 = one-shot flip/submit trigger fired in target */
    int32_t  last_error;      /* 0 = ok/idle, negative = opti_injector_attach rc */
    uint32_t force120_got_count;
    uint32_t va_guard_count;
    uint64_t flip_got_va;
    uint64_t orig_flip_va;
    uint64_t reg_bufs_got_va;
    uint64_t orig_reg_bufs_va;
    uint64_t early_reg_got_va;
    uint64_t early_reg_orig_va;
    uint64_t early_reg_stub_va;
    uint64_t early_reg_data_va;
    uint64_t dmem_get_got_va;
    uint64_t dmem_get_orig_va;
    uint64_t dmem_get_stub_va;
    uint64_t dmem_avail_got_va;
    uint64_t dmem_avail_orig_va;
    uint64_t dmem_avail_stub_va;
    uint64_t dmem_alloc_got_va;
    uint64_t dmem_alloc_orig_va;
    uint64_t dmem_alloc_stub_va;
    uint64_t dmem_alloc_main_got_va;
    uint64_t dmem_alloc_main_orig_va;
    uint64_t dmem_alloc_main_stub_va;
    uint64_t dmem_diet_data_va;
    uint64_t dmem_diet_cut_bytes;
    uint64_t va_guard_got_va[OPTI_VA_GUARD_MAX_SLOTS];
    uint64_t va_guard_orig_va[OPTI_VA_GUARD_MAX_SLOTS];
    uint64_t va_guard_stub_va[OPTI_VA_GUARD_MAX_SLOTS];
    uint64_t va_guard_data_va;
    uint64_t va_guard_once_va;
    uint64_t set_flip_rate_got_va;
    uint64_t orig_set_flip_rate_va;
    uint64_t force120_got_vas[OPTI_FORCE120_MAX_SLOTS];
    uint64_t orig_vo_open_va;
    uint64_t force120_cfg_got_va;
    uint64_t orig_vo_configure_va;
    uint64_t force120_cfg_stub_va;
    uint64_t force120_data_va;
    uint64_t handoff_va;
    uint64_t module_load_base;
    uint64_t module_total_size;
    uint64_t remote_boot_va;       /* In-game OptiModuleBootstrap VA (sandbox copyin fallback) */
    uint64_t remote_shm_va;        /* In-game shadow OptiSharedState VA (sandbox copyin fallback) */
    uint32_t remote_log_cursor;    /* Next remote OptiLogRing write_idx bridged into daemon shm */
    uint32_t remote_cfg_gen;       /* Last OptiConfig.generation pushed to remote_shm_va */
    uint32_t remote_last_tel_seq;  /* Last remote telemetry_seq imported into daemon shm */
    uint32_t remote_last_ad_seq;   /* Last remote auto_diag_seq imported into daemon shm */
    uint32_t remote_last_prb_seq;  /* Last remote probe_seq imported into daemon shm */
    uint32_t sandbox_mount_count;  /* Active nullfs mountpoints recorded in sandbox_mount_paths */
    uint64_t tier2_got[OPTI_AUTO_DIAG_MAX_HOOKS];
    char     last_detail[96]; /* Human-readable attach/failure diagnostic */
    char     sandbox_mount_paths[OPTI_MAX_SANDBOX_MOUNTS][256]; /* Per-game nullfs mountpoints */
    char     game_data_dir[128];      /* In-sandbox path prefix (e.g. /data/prism5, /temp0/prism5) */
    char     img_path[576];
    char     boot_path[576];
} OptiInjectSession;

/* Largest cave-tail region occupied by installed loader early hooks:
 *   va_guard [end-2560, end-2048), dmem_diet [end-2048, end-1280),
 *   early_reg [end-1280, end-768) or GY06 [end-2048, end-784),
 *   force120 [end-768, end).
 * GY06 therefore requires the full 2048 B tail even when the generic
 * 1280 B early_reg reserve would otherwise be selected. */
static inline size_t opti_cave_tail_reserve_bytes(int va_guard_hooked,
                                                  int dmem_diet_hooked,
                                                  int early_reg_hooked,
                                                  int early_reg_gy06,
                                                  int force120_hooked,
                                                  int force120_cfg_hooked) {
    size_t reserve = 0u;
    if (va_guard_hooked) {
        reserve = 2560u;
    }
    if (dmem_diet_hooked && reserve < 2048u) {
        reserve = 2048u;
    }
    if (early_reg_hooked) {
        const size_t early = early_reg_gy06 ? (size_t)OPTI_GY06_CAVE_TAIL : 1280u;
        if (reserve < early) {
            reserve = early;
        }
    }
    if ((force120_hooked || force120_cfg_hooked) && reserve < 768u) {
        reserve = 768u;
    }
    return reserve;
}

uint64_t opti_fnv1a64(const void *data, size_t len);
int      opti_elf_decode_sce_id(const char *s);
int      opti_elf_plan_module(const uint8_t     *elf,
                              size_t             elf_len,
                              OptiElfModulePlan *out);
int      opti_elf_assemble_and_relocate(const uint8_t           *elf,
                                        size_t                   elf_len,
                                        const OptiElfModulePlan *plan,
                                        uint64_t                 load_base,
                                        OptiElfResolveImportFn   resolve_fn,
                                        void                    *resolve_ctx,
                                        uint8_t                 *img_out,
                                        size_t                   img_cap,
                                        OptiElfRelocReport      *rep_out);

#define OPTI_MOD_P5MZ_HDR_BYTES 24u

int      opti_inflate_raw(const uint8_t *src,
                          size_t         src_len,
                          uint8_t       *dst,
                          size_t         dst_cap,
                          size_t        *out_len);
int      opti_injector_decode_module_blob(const uint8_t  *blob,
                                          size_t          blob_len,
                                          const uint8_t **data_out,
                                          size_t         *size_out,
                                          int            *must_free_out);
int      opti_injector_get_embedded_module(const char     *data_dir,
                                           const uint8_t **data_out,
                                           size_t         *size_out,
                                           int            *must_free_out);
size_t   opti_inject_emit_flip_hook(uint8_t *buf,
                                    size_t   cap,
                                    uint64_t handoff_va,
                                    uint64_t thread_stub_va);
size_t   opti_inject_emit_loader_thread(uint8_t *buf, size_t cap);
size_t   opti_inject_emit_force120_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_force120_cfg_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_early_reg_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_gy06_reg_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_dmem_get_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_dmem_clamp_hook(uint8_t *buf, size_t cap, uint64_t data_va, int is_alloc);
size_t   opti_inject_emit_dmem_alloc_main_hook(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_va_guard_core(uint8_t *buf, size_t cap, uint64_t data_va);
size_t   opti_inject_emit_va_guard_wrap(uint8_t  *buf,
                                        size_t    cap,
                                        uint64_t  data_va,
                                        uint64_t  core_va,
                                        uint32_t  slot_idx);

/* Preserve existing v2 .nodiet markers: real boot failures share the same
 * record as any potential false positive and must stay protected. */
#define OPTI_EARLY_DIET_POLICY_VER 2u

int      opti_title_has_early_diet_nodiet(const char *data_dir, const char *title_id);

/* One shared HFW03 launch decision for the early and deferred hooks: diet
 * OFF, Force 120 Hz, disk I/O suppression and any authoritative v2+ .nodiet
 * marker all suppress the cut without touching the marker files. */
static inline uint32_t opti_hfw03_selected_cut_mib(const char *data_dir,
                                                    const char *title_id,
                                                    uint32_t    diet_mode,
                                                    int         force120,
                                                    int         allow_disk) {
    if (!data_dir || !data_dir[0] || !title_id || !title_id[0] ||
        diet_mode == (uint32_t)OPTI_MEM_DIET_OFF || force120 || !allow_disk ||
        opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0u;
    }
    return opti_hfw03_cut_mib(data_dir);
}

/* Exact HFW Base with an unresolved/versionless identity read: suppress
 * generic early-diet automation until a later successful read identifies the
 * build. The exact 01.030.000 revision is owned by HFW03; known non-target
 * revisions and PS5 Pro retain the existing generic behavior. */
static inline int opti_hfw_identity_unknown_base(uint32_t model, const char *title,
                                                 const char *version) {
    return model == (uint32_t)OPTI_CONSOLE_BASE && title &&
           strcmp(title, OPTI_HFW_TITLE_ID) == 0 &&
           (!version || version[0] == '\0');
}

static inline int opti_hfw_generic_diet_blocked(uint32_t model, const char *title,
                                                const char *version) {
    if (model != (uint32_t)OPTI_CONSOLE_BASE || !title ||
        strcmp(title, OPTI_HFW_TITLE_ID) != 0) {
        return 0;
    }
    if (!version || version[0] == '\0') {
        return 1;
    }
    return opti_title_is_hfw_base(model, title, version);
}

static inline int opti_generic_early_diet_allowed(uint32_t model, const char *title,
                                                  const char *version,
                                                  uint32_t    diet_mode,
                                                  int         auto_flag_present,
                                                  int         nodiet) {
    if (diet_mode == (uint32_t)OPTI_MEM_DIET_OFF || nodiet ||
        opti_hfw_generic_diet_blocked(model, title, version)) {
        return 0;
    }
    if (diet_mode == (uint32_t)OPTI_MEM_DIET_ON) {
        return 1;
    }
    if (diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO) {
        return auto_flag_present ? 1 : 0;
    }
    return 0;
}

/* Tight-DMEM flag learning and 768->1024 MiB escalation are ordinary memory
 * automation too: hold them off for exact HFW Base while its identity is
 * unknown/versionless. Identification resumes the existing behavior. */
static inline int opti_tight_dmem_automation_allowed(uint32_t model, const char *title,
                                                     const char *version) {
    return !opti_hfw_identity_unknown_base(model, title, version);
}

int      opti_title_should_arm_auto_early_diet(const char *data_dir, const char *title_id);
uint64_t opti_title_early_diet_cut_bytes(const char *data_dir, const char *title_id);
uint64_t opti_title_early_diet_max_cut_bytes(const char *data_dir, const char *title_id);
int      opti_title_mark_tight_dmem(const char *data_dir,
                                    const char *title_id,
                                    uint32_t    free_mib,
                                    int         allow_disk);
int      opti_title_escalate_tight_dmem(const char *data_dir,
                                        const char *title_id,
                                        uint32_t    free_mib,
                                        int         allow_disk);
int      opti_title_mark_early_diet_crash(const char *data_dir,
                                          const char *title_id,
                                          int         allow_disk);
int      opti_title_handle_early_diet_crash(const char *data_dir,
                                            const char *title_id,
                                            uint64_t    failed_cut_bytes,
                                            int         allow_disk);
int      opti_early_diet_teardown_is_boot_crash(int                         injected,
                                                uint32_t                    loader_spawned,
                                                int                         saw_frames,
                                                uint64_t                    attach_done_ms,
                                                uint64_t                    now_ms,
                                                uint64_t                    game_heartbeat_ms,
                                                uint32_t                    cfg_upscaler,
                                                uint32_t                    cfg_fg_mode,
                                                const OptiRuntimeTelemetry *last_tel);
/* Same classifier with an explicit active-early-cut flag: HFW03 OFF/OFF
 * zero-frame boots must still roll back while clean exit/heartbeat/standby
 * exemptions remain in force. */
int      opti_early_diet_teardown_is_boot_crash_ex(int                         injected,
                                                   uint32_t                    loader_spawned,
                                                   int                         saw_frames,
                                                   uint64_t                    attach_done_ms,
                                                   uint64_t                    now_ms,
                                                   uint64_t                    game_heartbeat_ms,
                                                   uint32_t                    cfg_upscaler,
                                                   uint32_t                    cfg_fg_mode,
                                                   const OptiRuntimeTelemetry *last_tel,
                                                   int                         early_diet_cut_active);
#define OPTI_DMEM_DIET_EARLY_RETRY_LIMIT 3u
typedef enum OptiDmemDietLookupPlan {
    OPTI_DMEM_DIET_LOOKUP_SCAN   = 0, /* incomplete dynsec data: bounded GOT scan fallback */
    OPTI_DMEM_DIET_LOOKUP_DIRECT = 1, /* complete dynsec map: resolve discovered slots only */
    OPTI_DMEM_DIET_LOOKUP_SKIP   = 2  /* complete dynsec map with no resolved candidate slots */
} OptiDmemDietLookupPlan;
typedef enum OptiDmemDietResolveResult {
    OPTI_DMEM_DIET_RESOLVE_HOOK  = 0,
    OPTI_DMEM_DIET_RESOLVE_RETRY = 1,
    OPTI_DMEM_DIET_RESOLVE_SKIP  = 2
} OptiDmemDietResolveResult;
int                       opti_dmem_diet_tables_complete(int sym_str_ok,
                                                         int pltrela_present,
                                                         int pltrela_read_ok,
                                                         int rela_present,
                                                         int rela_read_ok);
OptiDmemDietLookupPlan    opti_dmem_diet_lookup_plan(int      dmem_tables_complete,
                                                     uint32_t candidate_count);
OptiDmemDietResolveResult opti_dmem_diet_resolve_result(OptiDmemDietLookupPlan plan,
                                                        uint32_t usable_count);
int                       opti_dmem_diet_early_should_retry(uint32_t completed_attempts);
uint64_t opti_dmem_diet_floor_bytes(uint64_t cut_bytes);
uint64_t opti_dmem_diet_on_cut_bytes(uint64_t title_max_cut_bytes, uint32_t cfg_upscaler);
int      opti_dmem_diet_rtld_ready(int      have_get,
                                   int      get_external,
                                   int      have_avail,
                                   int      avail_external,
                                   int      have_alloc,
                                   int      alloc_external,
                                   int      relro_locked,
                                   uint32_t sibling_bound_steps);
int      opti_early_reg_rtld_ready(int      have_reg_got,
                                   int      reg_external,
                                   int      real_fn_ready,
                                   int      relro_locked,
                                   uint32_t sibling_bound_steps);
int      opti_injector_install_early_dmem_diet(OptiInjectSession      *sess,
                                               int32_t                 pid,
                                               const OptiPs5EbootInfo *eboot,
                                               uint64_t                daemon_dmem_total,
                                               uint64_t                cut_bytes,
                                               int                    *early_frozen_inout);
int      opti_injector_install_early_va_guard(OptiInjectSession      *sess,
                                              int32_t                 pid,
                                              const OptiPs5EbootInfo *eboot,
                                              int                     wait_rtld);
void     opti_injector_unhook_va_guard_gots(OptiInjectSession *sess, int32_t pid);
void     opti_injector_finish_va_guard(OptiInjectSession *sess,
                                       int32_t            pid,
                                       uint64_t          *rsv_va_out,
                                       uint64_t          *rsv_bytes_out);
int      opti_injector_recheck_dmem_diet(OptiInjectSession      *sess,
                                         int32_t                 pid,
                                         const OptiPs5EbootInfo *eboot);
int      opti_injector_install_force120(OptiInjectSession      *sess,
                                        int32_t                 pid,
                                        const OptiPs5EbootInfo *eboot);
int      opti_injector_install_early_reg(OptiInjectSession      *sess,
                                         int32_t                 pid,
                                         const OptiPs5EbootInfo *eboot,
                                         const OptiProfile      *profile);
int      opti_injector_install_gy06_reg(OptiInjectSession      *sess,
                                        int32_t                 pid,
                                        const OptiPs5EbootInfo *eboot,
                                        const OptiProfile      *profile);
uint8_t  opti_injector_poll_force120(OptiInjectSession *sess);

int      opti_injector_attach(OptiInjectSession         *sess,
                              int32_t                    pid,
                              const OptiPs5EbootInfo    *eboot,
                              const char                *data_dir,
                              const OptiModuleBootstrap *boot,
                              OptiSharedState           *daemon_shm);
void     opti_injector_merge_remote_shm(OptiInjectSession     *sess,
                                        OptiSharedState       *local_shm,
                                        const OptiSharedState *remote_snap,
                                        int                    tel_ok,
                                        int                    ad_ok,
                                        int                    prb_ok);
int      opti_injector_sync_remote_shm(OptiInjectSession *sess,
                                       OptiSharedState   *local_shm,
                                       OptiSharedState   *remote_scratch,
                                       uint32_t           lifecycle_state,
                                       uint32_t           rest_mode_state,
                                       uint64_t           now_ms);
void     opti_injector_populate_auto_diag(const OptiInjectSession *sess,
                                          int32_t                  pid,
                                          const OptiPs5EbootInfo  *eboot,
                                          OptiAutoDiag            *diag);
void     opti_injector_detach(OptiInjectSession *sess,
                              int                target_already_exiting,
                              int                allow_disk_io);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_LOADER_INTERNAL_H */
