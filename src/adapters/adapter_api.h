/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Public bridge API exported by src/adapters/ for the loader daemon,
 * stability core, Web UI, and host unit tests.
 */

#ifndef OPTI_ADAPTER_API_H
#define OPTI_ADAPTER_API_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_config.h"
#include "opti_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional cross-process memory access callbacks (NULL = direct in-process access). */
typedef int (*OptiMemReadFn)(void *ctx, uint64_t addr, void *dst, size_t len);
typedef int (*OptiMemWriteFn)(void *ctx, uint64_t addr, const void *src, size_t len);

/*
 * Profile resolution cascade:
 *   1. <profiles_dir>/<TitleID>.ini (exact filename)
 *   2. Any INI file under <profiles_dir> matching title_id (non-wildcard)
 *   3. Embedded profile matching title_id (non-wildcard)
 *   4. <profiles_dir>/default.ini (wildcard override)
 *   5. Embedded default.ini ("*" fallback)
 * Returns 0 on success, negative on invalid arguments or failure.
 */
int opti_profile_resolve_for_title(const char  *title_id,
                                   const char  *profiles_dir,
                                   OptiProfile *out);

/* Save a validated INI profile to <profiles_dir>/<TitleID>.ini. */
int opti_profile_save_ini(const char *profiles_dir,
                          const char *title_id,
                          const char *ini_text,
                          size_t      ini_len);

/* Enumerate built-in embedded profiles shipped inside the single ELF. */
size_t opti_profile_embedded_count(void);
int    opti_profile_embedded_at(size_t       index,
                                const char **filename_out,
                                const char **title_hint_out,
                                const char **ini_text_out,
                                size_t      *ini_len_out);

/*
 * Advisory fingerprint verification (never aborts patching on mismatch;
 * individual patches still strictly verify their own expected bytes!).
 * Returns number of matched fingerprints, or negative on invalid arguments.
 */
int opti_profile_verify_fingerprints(const OptiProfile *prof,
                                     uint64_t           eboot_base,
                                     uint64_t           eboot_size,
                                     OptiMemReadFn      mem_read,
                                     void              *mem_ctx,
                                     uint32_t          *matched_out,
                                     uint32_t          *total_out);

/* Returns 1 if the profile defines at least one mem_diet byte patch for console_model. */
int opti_profile_has_mem_diet_patches(const OptiProfile *prof, uint32_t console_model);

/*
 * Strictly byte-verified patch applier.
 * SAFETY RULE: Every patch site is verified byte-for-byte against patch.expected[]
 * before writing. If bytes already match patch.patch[], it is counted as already applied
 * (idempotent). On ANY other byte mismatch or bounds failure, the site is logged & skipped
 * cleanly without touching memory.
 */
int opti_profile_apply_patches(const OptiProfile *prof,
                               uint64_t           eboot_base,
                               uint64_t           eboot_size,
                               uint32_t           console_model,
                               const OptiConfig  *cfg,
                               OptiMemReadFn      mem_read,
                               OptiMemWriteFn     mem_write,
                               void              *mem_ctx,
                               uint32_t          *applied_out,
                               uint32_t          *skipped_out);

/* diet_applied requires every enabled site, including readback. */
#define OPTI_DIET_ROLLBACK_FAILED (-2)
int opti_profile_apply_patches_ex(const OptiProfile *prof,
                               uint64_t           eboot_base,
                               uint64_t           eboot_size,
                               uint32_t           console_model,
                               const OptiConfig  *cfg,
                               OptiMemReadFn      mem_read,
                               OptiMemWriteFn     mem_write,
                               void              *mem_ctx,
                               uint32_t          *applied_out,
                               uint32_t          *skipped_out,
                               uint8_t           *diet_applied);

/* Cleanly reverts patches whose current bytes match patch.patch[]. */
int opti_profile_revert_patches(const OptiProfile *prof,
                                uint64_t           eboot_base,
                                uint64_t           eboot_size,
                                OptiMemReadFn      mem_read,
                                OptiMemWriteFn     mem_write,
                                void              *mem_ctx,
                                uint32_t          *reverted_out);

/* Helper: trigger / read DCB Auto-Probe regardless of which adapter is active. */
int opti_adapter_trigger_probe(OptiAdapterContext *ctx);
int opti_adapter_get_probe_result(const OptiAdapterContext *ctx, OptiProbeResult *out);

/* Helper: apply / query live DRS through the active adapter (or companion UE adapter). */
int opti_adapter_apply_drs(OptiAdapterContext *ctx,
                           float               min_pct,
                           float               max_pct,
                           float               fixed_pct);
int opti_adapter_query_drs(OptiAdapterContext *ctx, OptiDrsState *out);

/* Helper: propagate runtime config changes (e.g. UE5 r.TSR.AsyncCompute=0) to active/companion adapters. */
void opti_adapter_sync_config(OptiAdapterContext *ctx, const OptiConfig *cfg);

/* Helper: returns 1 if an active relocated x86-64 detour trampoline is installed. */
int opti_adapter_is_trampoline_active(void);

/* Diagnostic string describing the most recent profile vtable resolve/install outcome. */
const char *opti_profile_adapter_last_diag(void);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_ADAPTER_API_H */
