/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#include "gy04_policy.h"
#include <string.h>

/* Exact, minimal signatures from the user-supplied 02.002.000 executable.
 * movabs r13,-5124 MiB -> -5380 MiB, one immediate byte only.
 * Caller LEA fixes the object address; the function sets object+0x200 on entry. */
static const uint8_t k_budget[] = {0x49,0xbd,0,0,0xc0,0xbf,0xfe,0xff,0xff,0xff};
static const uint8_t k_caller[] = {0x4c,0x8d,0x35,0xd2,0xfd,0x9d,0x03,
    0x48,0x89,0xfb,0x4c,0x89,0xf7,0xe8,0x07,0x3c,0xd0,0xff};
static const uint8_t k_flag_set[] = {0xc6,0x87,0x00,0x02,0x00,0x00,0x01};

int opti_gy04_bounds_from_dynlib(uint64_t mapbase, uint64_t mapsize,
    uint64_t textsize, uint64_t database, uint64_t datasize, OptiGy04Bounds *out) {
    const uint64_t max_span=UINT64_C(0x80000000);
    uint64_t db=0, span=mapsize;
    if (!out) return -1;
    memset(out,0,sizeof(*out));
    out->base=mapbase; out->image_size=mapsize; out->raw_text_size=textsize;
    out->stage="mapping_bounds";
    if (mapbase != OPTI_GY04_EXPECT_BASE || mapsize < 0x10000u || mapsize > max_span)
        return -1;
    if (database && datasize && datasize <= max_span) {
        if (database >= mapbase && database-mapbase < max_span) db=database;
        else if (database < mapsize) db=mapbase+database;
        if (db >= mapbase && db-mapbase <= max_span-datasize) {
            uint64_t end=db-mapbase+datasize;
            if (end > span) span=end;
            out->data_base=db; out->data_size=datasize;
        }
    }
    out->image_size=span;
    if (span <= OPTI_GY04_STARTED_RVA) return -1;
    if (!out->data_base) {
        /* Main image itself covers the flag, but no data extent yet.
         * Require independent VMA checks, not a guessed BSS mapping. */
        out->stage="data_metadata_incomplete";
        return 0;
    }
    if (out->data_base < mapbase || out->data_base-mapbase > OPTI_GY04_STARTED_RVA ||
        OPTI_GY04_STARTED_RVA-(out->data_base-mapbase) >= out->data_size) {
        out->stage="mapping_flag_outside_data";
        return -1;
    }
    if (textsize >= OPTI_GY04_CALLER_RVA+sizeof(k_caller) && textsize <= span &&
        textsize <= out->data_base-mapbase) {
        out->text_size=textsize; out->stage="dynlib_text_ready"; return 1;
    }
    out->stage="text_metadata_incomplete";
    return 0;
}
int opti_gy04_bounds_confirm_vmas(OptiGy04Bounds *b,int budget_prot,
    int caller_prot,int flag_set_prot,int started_prot) {
    if (!b || b->base != OPTI_GY04_EXPECT_BASE ||
        b->image_size <= OPTI_GY04_STARTED_RVA ||
        (b->data_base && (b->data_base < b->base ||
        b->data_base-b->base < OPTI_GY04_STATIC_TEXT_BYTES ||
        b->data_base-b->base > OPTI_GY04_STARTED_RVA ||
        OPTI_GY04_STARTED_RVA-(b->data_base-b->base) >= b->data_size)))
        return 0;
    /* PROT_EXEC=4; data must be writable and not executable. */
    if (budget_prot < 0 || caller_prot < 0 || flag_set_prot < 0 ||
        started_prot < 0 || !(budget_prot&4) || !(caller_prot&4) ||
        !(flag_set_prot&4) || !(started_prot&2) || (started_prot&4)) {
        b->stage="text_vma_confirmation_failed";
        return 0;
    }
    b->text_size=OPTI_GY04_STATIC_TEXT_BYTES;
    b->text_from_vma=1; b->stage="vma_text_ready"; return 1;
}
int opti_gy04_poll_finished(int va_done, int local_done) {
    return va_done && local_done;
}

int opti_gy04_scope(const char *title, const char *version, uint32_t model) {
    if (!title || strcmp(title, OPTI_GY04_TITLE) || model != OPTI_CONSOLE_BASE)
        return 0;
    if (!version || !*version) return -1;
    return strcmp(version, OPTI_GY04_VERSION) == 0;
}
int opti_gy04_config_ok(uint32_t diet, uint32_t upscaler, uint32_t fg,
                        uint32_t force120, int allow_disk, int fresh_idle) {
    return diet == OPTI_MEM_DIET_AUTO && upscaler == OPTI_UPSCALER_OFF &&
           fg == OPTI_FG_OFF && !force120 && allow_disk && fresh_idle;
}

const char *opti_gy04_result_name(OptiGy04Result rc) {
    switch (rc) {
    case OPTI_GY04_APPLIED: return "applied_verified";
    case OPTI_GY04_NOT_READY: return "read_or_mapping_not_ready";
    case OPTI_GY04_INELIGIBLE: return "ineligible_config_or_target";
    case OPTI_GY04_MISMATCH: return "signature_mismatch_or_foreign_patch";
    case OPTI_GY04_TOO_LATE: return "native_pool_already_started";
    case OPTI_GY04_CHANGED_AFTER_CLAIM: return "state_changed_after_marker_no_write";
    case OPTI_GY04_WRITE_UNCERTAIN: return "write_or_readback_uncertain_no_retry";
    default: return "unknown";
    }
}

static OptiGy04Result preflight(uint64_t base, OptiGy04Read rd, void *ctx, const char **stage) {
    uint8_t buf[sizeof(k_caller)], started = 0xff;
    *stage="budget_read";
    if (rd(ctx, base + OPTI_GY04_BUDGET_RVA, buf, sizeof(k_budget)) != 0)
        return OPTI_GY04_NOT_READY;
    *stage="budget_signature";
    if (memcmp(buf, k_budget, sizeof(k_budget))) return OPTI_GY04_MISMATCH;
    *stage="caller_read";
    if (rd(ctx, base + OPTI_GY04_CALLER_RVA, buf, sizeof(k_caller)) != 0)
        return OPTI_GY04_NOT_READY;
    *stage="caller_signature";
    if (memcmp(buf, k_caller, sizeof(k_caller))) return OPTI_GY04_MISMATCH;
    *stage="flag_set_read";
    if (rd(ctx, base + OPTI_GY04_FLAG_SET_RVA, buf, sizeof(k_flag_set)) != 0)
        return OPTI_GY04_NOT_READY;
    *stage="flag_set_signature";
    if (memcmp(buf, k_flag_set, sizeof(k_flag_set))) return OPTI_GY04_MISMATCH;
    *stage="started_flag_read";
    if (rd(ctx, base + OPTI_GY04_STARTED_RVA, &started, 1) != 0)
        return OPTI_GY04_NOT_READY;
    *stage="started_flag_value";
    if (started != 0) return OPTI_GY04_TOO_LATE;
    *stage="preflight_pass";
    return OPTI_GY04_APPLIED;
}

OptiGy04Result opti_gy25_apply_auto(const char *title, const char *version, uint32_t model,
    uint32_t diet, uint32_t upscaler, uint32_t force120, int allow_disk, uint64_t base,
    uint64_t image_size, uint64_t text_size, OptiGy04Read rd, OptiGy04Write wr,
    void *ctx, const char **stage) {
    uint8_t verify[sizeof(k_budget)], expected[sizeof(k_budget)];
    const uint8_t replacement = OPTI_GY04_REPLACEMENT_BYTE;
    OptiGy04Result rc;
    int wrc;
    const char *ignored_stage=NULL;
    if (!stage) stage=&ignored_stage;
    *stage="eligibility";
    if (opti_gy04_scope(title, version, model) != 1 || !rd || !wr ||
        diet != OPTI_MEM_DIET_AUTO || upscaler != OPTI_UPSCALER_OFF ||
        force120 || !allow_disk)
        return OPTI_GY04_INELIGIBLE;
    *stage="trial_bounds";
    if (base != OPTI_GY04_EXPECT_BASE || base > UINT64_MAX - image_size ||
        text_size > image_size || text_size < OPTI_GY04_CALLER_RVA + sizeof(k_caller) ||
        image_size <= OPTI_GY04_STARTED_RVA)
        return OPTI_GY04_NOT_READY;
    rc = preflight(base, rd, ctx, stage);
    if (rc != OPTI_GY04_APPLIED) return rc;
    /* GY25 has no marker files but keeps Douglas's double preflight: repeat
     * identity, signature and started-flag checks immediately before writing. */
    *stage = "marker";
    if (preflight(base, rd, ctx, stage) != OPTI_GY04_APPLIED)
        return OPTI_GY04_CHANGED_AFTER_CLAIM;
    /* One byte, either old or new is a valid signed immediate. No SIGSTOP,
     * no live pool resizing and no retry/rollback after an uncertain write. */
    wrc = wr(ctx, base + OPTI_GY04_BUDGET_RVA + OPTI_GY04_PATCH_INDEX,
             &replacement, sizeof(replacement));
    memcpy(expected, k_budget, sizeof(expected));
    expected[OPTI_GY04_PATCH_INDEX] = replacement;
    *stage="write_readback";
    if (rd(ctx, base + OPTI_GY04_BUDGET_RVA, verify, sizeof(verify)) != 0)
        return OPTI_GY04_WRITE_UNCERTAIN;
    *stage="write_signature";
    if (memcmp(verify, expected, sizeof(verify))) return OPTI_GY04_WRITE_UNCERTAIN;
    *stage="write_result";
    if (wrc != 0) return OPTI_GY04_WRITE_UNCERTAIN;
    *stage="write_verified";
    return OPTI_GY04_APPLIED;
}
