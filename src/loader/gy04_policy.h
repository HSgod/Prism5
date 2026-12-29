/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_GY04_POLICY_H
#define OPTI_GY04_POLICY_H
#include <stddef.h>
#include <stdint.h>
#include "opti_config.h"

#define OPTI_GY04_TITLE "PPSA26344"
#define OPTI_GY04_VERSION "02.002.000"
#define OPTI_GY04_CUT_BYTES (UINT64_C(256) << 20)
#define OPTI_GY04_BUDGET_RVA UINT64_C(0x942545)
#define OPTI_GY04_STARTED_RVA UINT64_C(0x461e740)
#define OPTI_GY04_CALLER_RVA UINT64_C(0xc3e767)
#define OPTI_GY04_FLAG_SET_RVA UINT64_C(0x9423a2)
#define OPTI_GY04_EXPECT_BASE UINT64_C(0x400000)
#define OPTI_GY04_STATIC_TEXT_BYTES UINT64_C(0x17e8d0c) /* executable PT_LOAD p_memsz from supplied SELF */
#define OPTI_GY04_PATCH_INDEX 5u
#define OPTI_GY04_ORIGINAL_BYTE 0xbfu
#define OPTI_GY04_REPLACEMENT_BYTE 0xafu

/* Minimal main-module map snapshot, no GOT/cave discovery. */
typedef struct OptiGy04Bounds {
    uint64_t base, image_size, text_size, raw_text_size, data_base, data_size;
    int text_from_vma;
    const char *stage;
} OptiGy04Bounds;
/* rc=1 usable dynlib text extent, 0 needs independent executable VMA proof,
 * -1 incomplete/invalid mapping. No guessed extent on metadata failure. */
int opti_gy04_bounds_from_dynlib(uint64_t mapbase, uint64_t mapsize,
    uint64_t textsize, uint64_t database, uint64_t datasize, OptiGy04Bounds *out);
int opti_gy04_bounds_confirm_vmas(OptiGy04Bounds *b, int budget_prot,
    int caller_prot, int flag_set_prot, int started_prot);
int opti_gy04_discover_bounds_ps5(int32_t pid, OptiGy04Bounds *out);
int opti_gy04_poll_finished(int va_done, int local_done);

typedef int (*OptiGy04Read)(void *, uint64_t, void *, size_t);
typedef int (*OptiGy04Write)(void *, uint64_t, const void *, size_t);

typedef enum OptiGy04Result {
    OPTI_GY04_APPLIED = 1,
    OPTI_GY04_NOT_READY = 0, /* no write; early scan may retry */
    OPTI_GY04_INELIGIBLE = -1,
    OPTI_GY04_MISMATCH = -2,
    OPTI_GY04_TOO_LATE = -3,
    OPTI_GY04_CHANGED_AFTER_CLAIM = -6,
    OPTI_GY04_WRITE_UNCERTAIN = -7
} OptiGy04Result;

/* 1 exact target; -1 target title/Base but unknown version (block global diet);
 * 0 unrelated (stock behavior). */
int opti_gy04_scope(const char *title, const char *version, uint32_t model);
int opti_gy04_config_ok(uint32_t diet, uint32_t upscaler, uint32_t fg,
                        uint32_t force120, int allow_disk, int fresh_idle);
const char *opti_gy04_result_name(OptiGy04Result rc);
/* GY25: apply the bounded 256 MiB budget cut automatically (same exact scope,
 * signature preflight and read-back; no marker files). */
OptiGy04Result opti_gy25_apply_auto(const char *title, const char *version, uint32_t model,
    uint32_t diet, uint32_t upscaler, uint32_t force120, int allow_disk, uint64_t base,
    uint64_t image_size, uint64_t text_size, OptiGy04Read rd, OptiGy04Write wr,
    void *ctx, const char **stage);
#endif
