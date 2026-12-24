/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Unreal Engine 4 / 5 IConsoleManager CVar Scanner & Live DRS / TSR Adapter.
 * Discovers standard Unreal Engine console variables (r.ScreenPercentage,
 * r.DynamicRes.MinScreenPercentage, r.DynamicRes.MaxScreenPercentage,
 * r.TemporalAA.Upscaler) in both ASCII and UTF-16LE eboot strings and
 * enables live Dynamic Resolution Scaling bounds tuning with clean restoration.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "opti_ipc.h"
#include "adapter_internal.h"

/* =========================================================================
 * ASCII & UTF-16LE Anchor Search + UE Release Version Extractor
 * ========================================================================= */
static const uint8_t *opti_find_ascii_or_utf16le(const uint8_t *buf,
                                                 size_t         buf_len,
                                                 const char    *needle,
                                                 int           *is_utf16_out) {
    return opti_mem_find_ascii_or_utf16le(buf, buf_len, needle, is_utf16_out);
}

static void opti_ue_parse_release_tag(const uint8_t    *buf,
                                      size_t            buf_len,
                                      const char       *tag,
                                      int               expected_major,
                                      OptiUeScanResult *res) {
    int            is_utf16 = 0;
    const uint8_t *hit;
    size_t         stride;
    size_t         tlen;
    size_t         pos;
    int            maj = 0;
    int            min = -1;

    if (!buf || !tag || !res) {
        return;
    }
    hit = opti_find_ascii_or_utf16le(buf, buf_len, tag, &is_utf16);
    if (!hit) {
        return;
    }
    tlen   = strlen(tag);
    stride = is_utf16 ? 2u : 1u;
    pos    = (size_t)(hit - buf) + tlen * stride;
    if (res->engine_major < expected_major) {
        res->engine_major = expected_major;
    }

    /* Extract "5.4" / "4.27" right after "++UE5+Release-" / "++UE4+Release-" */
    if (pos + 3u * stride <= buf_len) {
        uint8_t c0 = buf[pos];
        uint8_t c1 = buf[pos + stride];
        uint8_t c2 = buf[pos + 2u * stride];
        int     z0 = !is_utf16 || (buf[pos + 1u] == 0u && buf[pos + stride + 1u] == 0u &&
                                   buf[pos + 2u * stride + 1u] == 0u);
        if (z0 && c0 >= '0' && c0 <= '9' && c1 == '.' && c2 >= '0' && c2 <= '9') {
            maj = (int)(c0 - '0');
            min = (int)(c2 - '0');
            if (pos + 4u * stride <= buf_len) {
                uint8_t c3 = buf[pos + 3u * stride];
                int     z3 = !is_utf16 || (buf[pos + 3u * stride + 1u] == 0u);
                if (z3 && c3 >= '0' && c3 <= '9') {
                    min = min * 10 + (int)(c3 - '0');
                }
            }
            if (maj == expected_major) {
                res->engine_major = maj;
                res->engine_minor = min;
                snprintf(res->version_str, sizeof(res->version_str),
                         "UE%u.%u", (unsigned)maj, (unsigned)min);
            }
        }
    }
    if (res->version_str[0] == '\0') {
        snprintf(res->version_str, sizeof(res->version_str),
                 "UE%u", (unsigned)(res->engine_major > 0 ? res->engine_major : 0));
    }
}

static void opti_ue_scan_chunk(const uint8_t     *buf,
                               size_t             buf_len,
                               uint64_t           base_offset,
                               const OptiProfile *profile,
                               OptiUeScanResult  *res) {
    const char    *cvar_sp;
    const char    *cvar_min;
    const char    *cvar_max;
    const char    *anchors[6];
    uint32_t       i;
    const uint8_t *hit;

    if (!buf || buf_len < 16u || !res) {
        return;
    }

    cvar_sp  = (profile && profile->ue_cvar_screen_pct[0]) ? profile->ue_cvar_screen_pct : "r.ScreenPercentage";
    cvar_min = (profile && profile->ue_cvar_drs_min[0])    ? profile->ue_cvar_drs_min    : "r.DynamicRes.MinScreenPercentage";
    cvar_max = (profile && profile->ue_cvar_drs_max[0])    ? profile->ue_cvar_drs_max    : "r.DynamicRes.MaxScreenPercentage";

    anchors[0] = cvar_sp;
    anchors[1] = cvar_min;
    anchors[2] = cvar_max;
    anchors[3] = "r.TemporalAA.Upscaler";
    anchors[4] = "r.TSR.History.ScreenPercentage";
    anchors[5] = "r.FidelityFX.FSR2.Enabled";

    res->screen_pct.name   = cvar_sp;
    res->drs_min.name      = cvar_min;
    res->drs_max.name      = cvar_max;
    res->taa_upscaler.name = "r.TemporalAA.Upscaler";

    for (i = 0u; i < 6u; ++i) {
        if (res->cvar_anchor_offsets[i] != 0u) {
            continue;
        }
        hit = opti_find_ascii_or_utf16le(buf, buf_len, anchors[i], NULL);
        if (hit) {
            uint64_t off = base_offset + (uint64_t)(hit - buf);
            res->cvar_anchor_offsets[i] = off ? off : 1u; /* Keep non-zero sentinel if at offset 0 */
            res->anchors_found++;
            if (i == 4u) {
                res->has_tsr      = 1u;
                res->engine_major = 5;
            } else if (i == 5u) {
                res->has_fsr2_plugin = 1u;
            }
        }
    }

    if (!res->has_tsr && opti_find_ascii_or_utf16le(buf, buf_len, "r.TSR.", NULL) != NULL) {
        res->has_tsr      = 1u;
        res->engine_major = 5;
    }
    if (!res->has_nanite && opti_find_ascii_or_utf16le(buf, buf_len, "r.Nanite.", NULL) != NULL) {
        res->has_nanite   = 1u;
        res->engine_major = 5;
    }
    if (!res->has_lumen && opti_find_ascii_or_utf16le(buf, buf_len, "r.Lumen.", NULL) != NULL) {
        res->has_lumen    = 1u;
        res->engine_major = 5;
    }
    if (!res->has_fsr3_plugin &&
        opti_find_ascii_or_utf16le(buf, buf_len, "r.FidelityFX.FSR3", NULL) != NULL) {
        res->has_fsr3_plugin = 1u;
    }
    if (res->engine_minor < 0) {
        opti_ue_parse_release_tag(buf, buf_len, "++UE5+Release-", 5, res);
        if (res->engine_major < 5 && res->engine_minor < 0) {
            opti_ue_parse_release_tag(buf, buf_len, "++UE4+Release-", 4, res);
        }
    }
}

static int opti_ue_finalize_scan(OptiUeScanResult *res) {
    uint32_t sig_count;
    if (!res) {
        return -1;
    }
    sig_count = res->anchors_found + (uint32_t)res->has_nanite + (uint32_t)res->has_lumen +
                (uint32_t)(res->has_tsr && res->cvar_anchor_offsets[4] == 0u ? 1u : 0u);
    if (sig_count == 0u && res->engine_major == 0) {
        return -1;
    }
    if (res->engine_major == 0) {
        res->engine_major = 4;
    }
    if (res->version_str[0] == '\0') {
        unsigned emaj = (res->engine_major > 0 && res->engine_major < 100) ? (unsigned)res->engine_major : 0u;
        if (res->engine_minor >= 0 && res->engine_minor < 100) {
            snprintf(res->version_str, sizeof(res->version_str),
                     "UE%u.%u", emaj, (unsigned)res->engine_minor);
        } else {
            snprintf(res->version_str, sizeof(res->version_str), "UE%u", emaj);
        }
    }
    res->confidence = 40 + (int)(sig_count * 10u);
    if (res->confidence > 95) {
        res->confidence = 95;
    }
    return 0;
}

int opti_ue_scan_buffer(const uint8_t     *buf,
                        size_t             buf_len,
                        const OptiProfile *profile,
                        OptiUeScanResult  *out_result) {
    if (!buf || buf_len < 32u || !out_result) {
        return -1;
    }
    memset(out_result, 0, sizeof(*out_result));
    out_result->engine_minor = -1;
    opti_ue_scan_chunk(buf, buf_len, 0u, profile, out_result);
    return opti_ue_finalize_scan(out_result);
}

typedef struct OptiUeVmaScanCtx {
    const OptiProfile *profile;
    OptiUeScanResult  *res;
} OptiUeVmaScanCtx;

static int opti_ue_vma_cb(const uint8_t *data,
                          size_t         len,
                          uint64_t       offset_from_base,
                          void          *user) {
    OptiUeVmaScanCtx *sc = (OptiUeVmaScanCtx *)user;
    if (!sc || !sc->res || !data || len < 16u) {
        return 0;
    }
    opti_ue_scan_chunk(data, len, offset_from_base, sc->profile, sc->res);
    /* Early exit once version + all UE5 TSR/Nanite/Lumen + DRS anchors are already found */
    if (sc->res->anchors_found >= 5u && sc->res->has_tsr &&
        sc->res->has_nanite && sc->res->has_lumen && sc->res->engine_minor >= 0) {
        return 1;
    }
    return 0;
}

int opti_ue_scan_ctx(const OptiAdapterContext *ctx,
                     OptiUeScanResult         *out_result) {
    OptiUeVmaScanCtx sc;
    if (!ctx || !out_result || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        return -1;
    }
    memset(out_result, 0, sizeof(*out_result));
    out_result->engine_minor = -1;
    sc.profile = ctx->active_profile;
    sc.res     = out_result;
    (void)opti_mem_for_each_readable_vma((uintptr_t)ctx->eboot_base,
                                         (size_t)ctx->eboot_size,
                                         OPTI_VMA_SCAN_DEFAULT_CAP,
                                         opti_ue_vma_cb,
                                         &sc);
    return opti_ue_finalize_scan(out_result);
}

/* =========================================================================
 * Live UE CVar DRS Controller State
 * ========================================================================= */
typedef struct OptiUeAdapterState {
    int                installed;
    uint8_t            tsr_async_forced_zero;
    uint8_t            live_scan_attempted;
    uint8_t            mip_owned;
    float              mip_base;
    float              mip_last;
    OptiAdapterContext ctx;
    OptiUeScanResult   scan;
    OptiDrsState       drs;
} OptiUeAdapterState;

static OptiUeAdapterState g_ue_state;
static char               g_ue_last_diag[192];

const char *opti_ue_adapter_last_diag(void) {
    return g_ue_last_diag;
}

static int opti_ue_ptr_readable(const void *p, size_t len) {
    uint64_t addr = (uint64_t)(uintptr_t)p;
    return p != NULL && ((addr & 3ull) == 0ull) && opti_mem_is_readable(addr, len);
}

static int opti_ue_ptr_writable(const void *p, size_t len) {
    uint64_t addr = (uint64_t)(uintptr_t)p;
    return p != NULL && ((addr & 3ull) == 0ull) && opti_mem_is_writable(addr, len);
}

static int opti_ue_f32_finite(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

static void opti_ue_write_float_slot(const OptiUeCvarSlot *slot, float val) {
    size_t   need;
    uint32_t bits = 0u;
    if (!slot || !slot->found || !slot->value_ptr) {
        return;
    }
    need = slot->is_shadowed_pair ? (2u * sizeof(float)) : sizeof(float);
    if (!opti_ue_ptr_writable(slot->value_ptr, need)) {
        return;
    }
    memcpy(&bits, &val, sizeof(bits));
    __atomic_store_n((uint32_t *)slot->value_ptr, bits, __ATOMIC_RELEASE);
    if (slot->is_shadowed_pair) {
        __atomic_store_n(((uint32_t *)slot->value_ptr) + 1u, bits, __ATOMIC_RELEASE);
    }
}

static void opti_ue_write_int_slot(const OptiUeCvarSlot *slot, int32_t val) {
    size_t need;
    if (!slot || !slot->found || !slot->int_ptr) {
        return;
    }
    need = slot->is_shadowed_pair ? (2u * sizeof(int32_t)) : sizeof(int32_t);
    if (!opti_ue_ptr_writable(slot->int_ptr, need)) {
        return;
    }
    __atomic_store_n(&slot->int_ptr[0], val, __ATOMIC_RELEASE);
    if (slot->is_shadowed_pair) {
        __atomic_store_n(&slot->int_ptr[1], val, __ATOMIC_RELEASE);
    }
}

/* =========================================================================
 * XOM-Safe FConsoleManager::ConsoleObjects Live CVar Discovery & Calibration
 * ========================================================================= */
enum {
    OPTI_UE_ANC_SHADOW_RES = 0,
    OPTI_UE_ANC_MAX_ANISO,
    OPTI_UE_ANC_DETAIL_MODE,
    OPTI_UE_ANC_AA_METHOD,
    OPTI_UE_ANC_VSYNC,
    OPTI_UE_ANC_MB_QUAL,
    OPTI_UE_ANC_AO_LEVELS,
    OPTI_UE_ANC_TONEMAP_Q,
    OPTI_UE_ANC_TSR_ASYNC,
    OPTI_UE_ANC_TAA_UPSCALER,
    OPTI_UE_ANC_INT_COUNT,

    OPTI_UE_ANC_SCREEN_PCT = OPTI_UE_ANC_INT_COUNT,
    OPTI_UE_ANC_DRS_MIN,
    OPTI_UE_ANC_DRS_MAX,
    OPTI_UE_ANC_VIEW_DIST,
    OPTI_UE_ANC_LOD_SCALE,
    OPTI_UE_ANC_MIP_BIAS,
    OPTI_UE_ANC_TOTAL
};

typedef struct OptiUeAnchorObj {
    uint64_t obj_va;
    uint64_t vptr;
    uint8_t  found;
    uint8_t  is_float;
    uint8_t  _pad[6];
} OptiUeAnchorObj;

typedef struct OptiUeLiveWalkCtx {
    uint64_t        eb_base;
    uint64_t        eb_end;
    const char     *names[OPTI_UE_ANC_TOTAL];
    OptiUeAnchorObj anchors[OPTI_UE_ANC_TOTAL];
    uint32_t        cand_probes;
    uint32_t        matched_anchors;
    int             found_mgr;
} OptiUeLiveWalkCtx;

static int opti_ue_ascii_tolower(int c) {
    return (c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c;
}

static int opti_ue_read_fstring_ascii(uint64_t str_data_va,
                                      int32_t  arr_num,
                                      int32_t  arr_max,
                                      char    *out,
                                      size_t   out_cap) {
    uint16_t buf[96];
    int32_t  n_chars;
    int32_t  i;

    if (!out || out_cap < 4u || arr_num < 3 || arr_num > 95 ||
        arr_max < arr_num || arr_max > 512 ||
        (str_data_va & 1ull) != 0ull || !opti_mem_is_plausible_addr(str_data_va)) {
        return 0;
    }
    if (opti_mem_readable_span(str_data_va, (size_t)arr_num * sizeof(uint16_t)) <
        (size_t)arr_num * sizeof(uint16_t)) {
        return 0;
    }
    memcpy(buf, (const void *)(uintptr_t)str_data_va, (size_t)arr_num * sizeof(uint16_t));
    if (buf[arr_num - 1] != 0u) {
        return 0;
    }
    n_chars = arr_num - 1;
    if ((size_t)n_chars >= out_cap) {
        return 0;
    }
    for (i = 0; i < n_chars; ++i) {
        if (buf[i] < 0x20u || buf[i] > 0x7Eu) {
            return 0;
        }
        out[i] = (char)(buf[i] & 0x7Fu);
    }
    out[n_chars] = '\0';
    return n_chars;
}

static int opti_ue_str_ieq(const char *a, const char *b) {
    if (!a || !b) {
        return 0;
    }
    while (*a != '\0' && *b != '\0') {
        if (opti_ue_ascii_tolower((unsigned char)*a) !=
            opti_ue_ascii_tolower((unsigned char)*b)) {
            return 0;
        }
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0') ? 1 : 0;
}

static int opti_ue_vtable_valid(uint64_t vptr, uint64_t eb_base, uint64_t eb_end) {
    uint64_t fns[4];
    uint32_t k;

    if ((vptr & 7ull) != 0ull || vptr < eb_base || vptr + sizeof(fns) > eb_end ||
        !opti_mem_is_readable(vptr, sizeof(fns))) {
        return 0;
    }
    memcpy(fns, (const void *)(uintptr_t)vptr, sizeof(fns));
    for (k = 0u; k < 4u; ++k) {
        if (fns[k] < eb_base || fns[k] >= eb_end) {
            return 0;
        }
#ifdef __PROSPERO__
        if (!opti_ps5_code_prot_valid(opti_mem_query_prot(fns[k]), NULL)) {
            return 0;
        }
#endif
    }
    return 1;
}

static int opti_ue_int_anchor_domain_ok(uint32_t idx, int32_t v, int *is_nonzero_sig_out) {
    int nz = 0;
    int ok = 0;
    switch (idx) {
        case OPTI_UE_ANC_SHADOW_RES:
            ok = (v >= 256 && v <= 8192 && (v & (v - 1)) == 0);
            nz = ok;
            break;
        case OPTI_UE_ANC_MAX_ANISO:
            ok = (v >= 1 && v <= 16);
            nz = ok;
            break;
        case OPTI_UE_ANC_DETAIL_MODE:
            ok = (v >= 0 && v <= 3);
            nz = (v > 0);
            break;
        case OPTI_UE_ANC_AA_METHOD:
            ok = (v >= 0 && v <= 5);
            nz = (v > 0);
            break;
        case OPTI_UE_ANC_VSYNC:
            ok = (v >= 0 && v <= 1);
            nz = (v != 0);
            break;
        case OPTI_UE_ANC_MB_QUAL:
            ok = (v >= 0 && v <= 4);
            nz = (v > 0);
            break;
        case OPTI_UE_ANC_AO_LEVELS:
            ok = (v >= -1 && v <= 4);
            nz = (v != 0);
            break;
        case OPTI_UE_ANC_TONEMAP_Q:
            ok = (v >= 0 && v <= 5);
            nz = (v > 0);
            break;
        case OPTI_UE_ANC_TSR_ASYNC:
            ok = (v >= 0 && v <= 3);
            nz = (v > 0);
            break;
        case OPTI_UE_ANC_TAA_UPSCALER:
            ok = (v >= 0 && v <= 1);
            nz = (v > 0);
            break;
        default:
            ok = 0;
            break;
    }
    if (is_nonzero_sig_out) {
        *is_nonzero_sig_out = nz;
    }
    return ok;
}

static int opti_ue_float_anchor_domain_ok(uint32_t idx, float v, int *is_nonzero_sig_out) {
    int nz = 0;
    int ok = 0;
    if (!opti_ue_f32_finite(v)) {
        if (is_nonzero_sig_out) {
            *is_nonzero_sig_out = 0;
        }
        return 0;
    }
    switch (idx) {
        case OPTI_UE_ANC_SCREEN_PCT:
            ok = (v == 0.0f || (v >= 10.0f && v <= 200.0f));
            nz = (v >= 10.0f);
            break;
        case OPTI_UE_ANC_DRS_MIN:
            ok = (v >= 20.0f && v <= 100.0f);
            nz = ok;
            break;
        case OPTI_UE_ANC_DRS_MAX:
            ok = (v >= 25.0f && v <= 200.0f);
            nz = ok;
            break;
        case OPTI_UE_ANC_VIEW_DIST:
        case OPTI_UE_ANC_LOD_SCALE:
            ok = (v >= 0.1f && v <= 10.0f);
            nz = ok;
            break;
        case OPTI_UE_ANC_MIP_BIAS:
            ok = (v >= -10.0f && v <= 10.0f);
            nz = (v != 0.0f);
            break;
        default:
            ok = 0;
            break;
    }
    if (is_nonzero_sig_out) {
        *is_nonzero_sig_out = nz;
    }
    return ok;
}

static int opti_ue_try_console_map(OptiUeLiveWalkCtx *wc,
                                   uint64_t           arr_data,
                                   int32_t            arr_num,
                                   int32_t            arr_max) {
    int32_t  probe_n;
    int32_t  walk_n;
    int32_t  i;
    uint32_t cvar_like = 0u;
    uint32_t matched   = 0u;

    if (arr_num < 4 || arr_num > 65536 || arr_max < arr_num || arr_max > 65536 ||
        (arr_data & 7ull) != 0ull || !opti_mem_is_plausible_addr(arr_data)) {
        return 0;
    }
    probe_n = arr_num < 64 ? arr_num : 64;
    if (opti_mem_readable_span(arr_data, (size_t)probe_n * 32u) < (size_t)probe_n * 32u) {
        return 0;
    }

    /* Quick filter: require >= 3 valid UTF-16LE CVar-like names with '.' in first 64 slots */
    for (i = 0; i < probe_n; ++i) {
        const uint8_t *elem = (const uint8_t *)(uintptr_t)(arr_data + (uint64_t)i * 32ull);
        uint64_t       sptr = 0u;
        int32_t        snum = 0;
        int32_t        smax = 0;
        uint64_t       obj  = 0u;
        char           name[96];

        memcpy(&sptr, elem + 0u, 8u);
        memcpy(&snum, elem + 8u, 4u);
        memcpy(&smax, elem + 12u, 4u);
        memcpy(&obj, elem + 16u, 8u);
        if ((obj & 7ull) == 0ull && opti_mem_is_plausible_addr(obj) &&
            opti_ue_read_fstring_ascii(sptr, snum, smax, name, sizeof(name)) > 0 &&
            strchr(name, '.') != NULL) {
            cvar_like++;
            if (cvar_like >= 3u) {
                break;
            }
        }
    }
    if (cvar_like < 3u) {
        return 0;
    }

    memset(wc->anchors, 0, sizeof(wc->anchors));
    walk_n = arr_num < 32768 ? arr_num : 32768;
    for (i = 0; i < walk_n; ++i) {
        uint64_t elem_va = arr_data + (uint64_t)i * 32ull;
        uint64_t sptr    = 0u;
        int32_t  snum    = 0;
        int32_t  smax    = 0;
        uint64_t obj     = 0u;
        uint64_t obj_vt  = 0u;
        char     name[96];
        uint32_t a;

        if ((i & 127) == 0) {
            int32_t rem = walk_n - i;
            size_t  blk = (size_t)(rem < 128 ? rem : 128) * 32u;
            if (opti_mem_readable_span(elem_va, blk) < blk) {
                break;
            }
        }
        memcpy(&sptr, (const uint8_t *)(uintptr_t)(elem_va + 0u), 8u);
        memcpy(&snum, (const uint8_t *)(uintptr_t)(elem_va + 8u), 4u);
        memcpy(&smax, (const uint8_t *)(uintptr_t)(elem_va + 12u), 4u);
        memcpy(&obj, (const uint8_t *)(uintptr_t)(elem_va + 16u), 8u);
        if ((obj & 7ull) != 0ull || !opti_mem_is_plausible_addr(obj) ||
            opti_ue_read_fstring_ascii(sptr, snum, smax, name, sizeof(name)) == 0) {
            continue;
        }
        for (a = 0u; a < OPTI_UE_ANC_TOTAL; ++a) {
            if (wc->anchors[a].found || !wc->names[a]) {
                continue;
            }
            if (opti_ue_str_ieq(name, wc->names[a])) {
                if (opti_mem_is_readable(obj, 0xC0u)) {
                    memcpy(&obj_vt, (const void *)(uintptr_t)obj, sizeof(obj_vt));
                    if (opti_ue_vtable_valid(obj_vt, wc->eb_base, wc->eb_end)) {
                        wc->anchors[a].obj_va   = obj;
                        wc->anchors[a].vptr     = obj_vt;
                        wc->anchors[a].found    = 1u;
                        wc->anchors[a].is_float = (a >= OPTI_UE_ANC_INT_COUNT) ? 1u : 0u;
                        matched++;
                    }
                }
                break;
            }
        }
    }

    if (matched >= 3u) {
        wc->matched_anchors = matched;
        wc->found_mgr       = 1;
        return 1;
    }
    return 0;
}

static int opti_ue_try_console_mgr_candidate(OptiUeLiveWalkCtx *wc, uint64_t mgr_va) {
    uint64_t vptr = 0u;
    uint32_t moff;

    if ((mgr_va & 7ull) != 0ull || !opti_mem_is_plausible_addr(mgr_va) ||
        opti_mem_readable_span(mgr_va, 0x50u) < 0x50u) {
        return 0;
    }
    memcpy(&vptr, (const void *)(uintptr_t)mgr_va, sizeof(vptr));
    if (!opti_ue_vtable_valid(vptr, wc->eb_base, wc->eb_end)) {
        return 0;
    }
    for (moff = 0x08u; moff <= 0x40u; moff += 8u) {
        uint64_t arr_data = 0u;
        int32_t  arr_num  = 0;
        int32_t  arr_max  = 0;
        memcpy(&arr_data, (const uint8_t *)(uintptr_t)(mgr_va + moff), 8u);
        memcpy(&arr_num, (const uint8_t *)(uintptr_t)(mgr_va + moff + 8u), 4u);
        memcpy(&arr_max, (const uint8_t *)(uintptr_t)(mgr_va + moff + 12u), 4u);
        if (opti_ue_try_console_map(wc, arr_data, arr_num, arr_max)) {
            return 1;
        }
    }
    return 0;
}

static int opti_ue_live_rw_vma_cb(const uint8_t *data,
                                  size_t         len,
                                  uint64_t       offset_from_base,
                                  void          *user) {
    OptiUeLiveWalkCtx *wc = (OptiUeLiveWalkCtx *)user;
    size_t             off;
    (void)offset_from_base;

    if (!wc || wc->found_mgr || !data || len < 16u) {
        return wc && wc->found_mgr ? 1 : 0;
    }
#ifdef __PROSPERO__
    /* Strictly scan ONLY RW (.data/.bss) eboot VMAs — never XOM .text or huge .rodata */
    if ((opti_mem_query_prot((uint64_t)(uintptr_t)data) & 3u) != 3u) {
        return 0;
    }
#endif
    for (off = 0u; off + 8u <= len && wc->cand_probes < 65536u; off += 8u) {
        uint64_t ptr = 0u;
        memcpy(&ptr, data + off, sizeof(ptr));
        if (ptr < UINT64_C(0x100000) || (ptr & 7ull) != 0ull || (ptr >> 48) != 0ull) {
            continue;
        }
        wc->cand_probes++;
        if (ptr >= wc->eb_base && ptr + 32ull <= wc->eb_end) {
            if (opti_ue_try_console_mgr_candidate(wc, (uint64_t)(uintptr_t)(data + off))) {
                return 1;
            }
        }
        if (opti_ue_try_console_mgr_candidate(wc, ptr)) {
            return 1;
        }
    }
    return 0;
}

static int opti_ue_calibrate_int_slot(const OptiUeLiveWalkCtx *wc,
                                      uint32_t                 target_idx,
                                      OptiUeCvarSlot          *slot_out) {
    uint32_t group[OPTI_UE_ANC_INT_COUNT];
    uint32_t gn = 0u;
    uint32_t a;
    uint32_t off;
    uint64_t target_vt;
    int      ref_match_off = -1;
    uint32_t ref_matches   = 0u;
    int      sh_match_off  = -1;
    uint32_t sh_matches    = 0u;

    if (!wc || !slot_out || target_idx >= OPTI_UE_ANC_INT_COUNT ||
        !wc->anchors[target_idx].found) {
        return 0;
    }
    target_vt = wc->anchors[target_idx].vptr;
    for (a = 0u; a < OPTI_UE_ANC_INT_COUNT; ++a) {
        if (wc->anchors[a].found && wc->anchors[a].vptr == target_vt) {
            group[gn++] = a;
        }
    }
    if (gn < 2u) {
        return 0; /* Require >= 2 same-vtable anchors for unambiguous layout calibration */
    }

    /* Pass 1: FConsoleVariableRef<int32_t> (pointer into eboot RW .data/.bss) */
    for (off = 0x20u; off <= 0x80u; off += 8u) {
        uint64_t seen_p[OPTI_UE_ANC_INT_COUNT];
        uint32_t gi;
        int      all_ok   = 1;
        int      has_nz   = 0;
        int      distinct = 1;

        for (gi = 0u; gi < gn; ++gi) {
            uint32_t ai = group[gi];
            uint64_t rp = 0u;
            int32_t  v  = 0;
            int      nz = 0;
            uint32_t prev;
            memcpy(&rp, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off), 8u);
            if ((rp & 3ull) != 0ull || rp < wc->eb_base || rp + 4ull > wc->eb_end ||
                !opti_mem_is_writable(rp, sizeof(int32_t))) {
                all_ok = 0;
                break;
            }
            for (prev = 0u; prev < gi; ++prev) {
                if (seen_p[prev] == rp) {
                    distinct = 0;
                    break;
                }
            }
            if (!distinct) {
                all_ok = 0;
                break;
            }
            seen_p[gi] = rp;
            memcpy(&v, (const void *)(uintptr_t)rp, sizeof(v));
            if (!opti_ue_int_anchor_domain_ok(ai, v, &nz)) {
                all_ok = 0;
                break;
            }
            if (nz) {
                has_nz = 1;
            }
        }
        if (all_ok && has_nz) {
            ref_match_off = (int)off;
            ref_matches++;
        }
    }
    if (ref_matches == 1u && ref_match_off >= 0) {
        uint64_t rp = 0u;
        int32_t  v  = 0;
        memcpy(&rp, (const uint8_t *)(uintptr_t)(wc->anchors[target_idx].obj_va + (uint32_t)ref_match_off), 8u);
        memcpy(&v, (const void *)(uintptr_t)rp, sizeof(v));
        slot_out->int_ptr          = (int32_t *)(uintptr_t)rp;
        slot_out->original_int     = v;
        slot_out->is_int           = 1u;
        slot_out->is_shadowed_pair = 0u;
        slot_out->found            = 1u;
        return 1;
    }

    /* Pass 2: FConsoleVariable<int32_t> inline TConsoleVariableData<int32_t> ShadowedValue[2] */
    for (off = 0x20u; off <= 0xB8u; off += 4u) {
        uint32_t gi;
        int      all_ok = 1;
        int      has_nz = 0;

        for (gi = 0u; gi < gn; ++gi) {
            uint32_t ai = group[gi];
            int32_t  v0 = 0;
            int32_t  v1 = 0;
            int      nz = 0;
            if (!opti_mem_is_writable(wc->anchors[ai].obj_va + off, 2u * sizeof(int32_t))) {
                all_ok = 0;
                break;
            }
            memcpy(&v0, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off), 4u);
            memcpy(&v1, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off + 4u), 4u);
            if (v0 != v1 || !opti_ue_int_anchor_domain_ok(ai, v0, &nz)) {
                all_ok = 0;
                break;
            }
            if (nz) {
                has_nz = 1;
            }
        }
        if (all_ok && has_nz) {
            sh_match_off = (int)off;
            sh_matches++;
        }
    }
    if (sh_matches == 1u && sh_match_off >= 0) {
        int32_t *ip = (int32_t *)(uintptr_t)(wc->anchors[target_idx].obj_va + (uint32_t)sh_match_off);
        slot_out->int_ptr          = ip;
        slot_out->original_int     = ip[0];
        slot_out->is_int           = 1u;
        slot_out->is_shadowed_pair = 1u;
        slot_out->found            = 1u;
        return 1;
    }
    return 0;
}

static int opti_ue_calibrate_float_slot(const OptiUeLiveWalkCtx *wc,
                                        uint32_t                 target_idx,
                                        OptiUeCvarSlot          *slot_out) {
    uint32_t group[OPTI_UE_ANC_TOTAL - OPTI_UE_ANC_INT_COUNT];
    uint32_t gn = 0u;
    uint32_t a;
    uint32_t off;
    uint64_t target_vt;
    int      ref_match_off = -1;
    uint32_t ref_matches   = 0u;
    int      sh_match_off  = -1;
    uint32_t sh_matches    = 0u;

    if (!wc || !slot_out || target_idx < OPTI_UE_ANC_INT_COUNT ||
        target_idx >= OPTI_UE_ANC_TOTAL || !wc->anchors[target_idx].found) {
        return 0;
    }
    target_vt = wc->anchors[target_idx].vptr;
    for (a = OPTI_UE_ANC_INT_COUNT; a < OPTI_UE_ANC_TOTAL; ++a) {
        if (wc->anchors[a].found && wc->anchors[a].vptr == target_vt) {
            group[gn++] = a;
        }
    }
    if (gn < 2u) {
        return 0;
    }

    /* Pass 1: FConsoleVariableRef<float> */
    for (off = 0x20u; off <= 0x80u; off += 8u) {
        uint64_t seen_p[OPTI_UE_ANC_TOTAL - OPTI_UE_ANC_INT_COUNT];
        uint32_t gi;
        int      all_ok = 1;
        int      has_nz = 0;

        for (gi = 0u; gi < gn; ++gi) {
            uint32_t ai = group[gi];
            uint64_t rp = 0u;
            float    v  = 0.0f;
            int      nz = 0;
            uint32_t prev;
            memcpy(&rp, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off), 8u);
            if ((rp & 3ull) != 0ull || rp < wc->eb_base || rp + 4ull > wc->eb_end ||
                !opti_mem_is_writable(rp, sizeof(float))) {
                all_ok = 0;
                break;
            }
            for (prev = 0u; prev < gi; ++prev) {
                if (seen_p[prev] == rp) {
                    all_ok = 0;
                    break;
                }
            }
            if (!all_ok) {
                break;
            }
            seen_p[gi] = rp;
            memcpy(&v, (const void *)(uintptr_t)rp, sizeof(v));
            if (!opti_ue_float_anchor_domain_ok(ai, v, &nz)) {
                all_ok = 0;
                break;
            }
            if (nz) {
                has_nz = 1;
            }
        }
        if (all_ok && has_nz) {
            ref_match_off = (int)off;
            ref_matches++;
        }
    }
    if (ref_matches == 1u && ref_match_off >= 0) {
        uint64_t rp = 0u;
        float    v  = 0.0f;
        memcpy(&rp, (const uint8_t *)(uintptr_t)(wc->anchors[target_idx].obj_va + (uint32_t)ref_match_off), 8u);
        memcpy(&v, (const void *)(uintptr_t)rp, sizeof(v));
        slot_out->value_ptr        = (float *)(uintptr_t)rp;
        slot_out->original_value   = v;
        slot_out->is_int           = 0u;
        slot_out->is_shadowed_pair = 0u;
        slot_out->found            = 1u;
        return 1;
    }

    /* Pass 2: FConsoleVariable<float> inline TConsoleVariableData<float> ShadowedValue[2] */
    for (off = 0x20u; off <= 0xB8u; off += 4u) {
        uint32_t gi;
        int      all_ok = 1;
        int      has_nz = 0;

        for (gi = 0u; gi < gn; ++gi) {
            uint32_t ai = group[gi];
            float    v0 = 0.0f;
            float    v1 = 0.0f;
            int      nz = 0;
            if (!opti_mem_is_writable(wc->anchors[ai].obj_va + off, 2u * sizeof(float))) {
                all_ok = 0;
                break;
            }
            memcpy(&v0, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off), 4u);
            memcpy(&v1, (const uint8_t *)(uintptr_t)(wc->anchors[ai].obj_va + off + 4u), 4u);
            if (!opti_ue_f32_finite(v0) || !opti_ue_f32_finite(v1) ||
                v0 != v1 || !opti_ue_float_anchor_domain_ok(ai, v0, &nz)) {
                all_ok = 0;
                break;
            }
            if (nz) {
                has_nz = 1;
            }
        }
        if (all_ok && has_nz) {
            sh_match_off = (int)off;
            sh_matches++;
        }
    }
    if (sh_matches == 1u && sh_match_off >= 0) {
        float *fp = (float *)(uintptr_t)(wc->anchors[target_idx].obj_va + (uint32_t)sh_match_off);
        slot_out->value_ptr        = fp;
        slot_out->original_value   = fp[0];
        slot_out->is_int           = 0u;
        slot_out->is_shadowed_pair = 1u;
        slot_out->found            = 1u;
        return 1;
    }
    return 0;
}

int opti_ue_discover_live_cvars(const OptiAdapterContext *ctx,
                                OptiUeScanResult         *res) {
    OptiUeLiveWalkCtx wc;
    int               resolved = 0;

    if (!ctx || !res || ctx->eboot_base == 0u || ctx->eboot_size < 64u) {
        return 0;
    }
    memset(&wc, 0, sizeof(wc));
    wc.eb_base = ctx->eboot_base;
    wc.eb_end  = ctx->eboot_base + ctx->eboot_size;
    if (wc.eb_end < wc.eb_base) {
        return 0;
    }

    wc.names[OPTI_UE_ANC_SHADOW_RES]   = "r.Shadow.MaxResolution";
    wc.names[OPTI_UE_ANC_MAX_ANISO]    = "r.MaxAnisotropy";
    wc.names[OPTI_UE_ANC_DETAIL_MODE]  = "r.DetailMode";
    wc.names[OPTI_UE_ANC_AA_METHOD]    = "r.AntiAliasingMethod";
    wc.names[OPTI_UE_ANC_VSYNC]        = "r.VSync";
    wc.names[OPTI_UE_ANC_MB_QUAL]      = "r.MotionBlurQuality";
    wc.names[OPTI_UE_ANC_AO_LEVELS]    = "r.AmbientOcclusionLevels";
    wc.names[OPTI_UE_ANC_TONEMAP_Q]    = "r.Tonemapper.Quality";
    wc.names[OPTI_UE_ANC_TSR_ASYNC]    = "r.TSR.AsyncCompute";
    wc.names[OPTI_UE_ANC_TAA_UPSCALER] = "r.TemporalAA.Upscaler";
    wc.names[OPTI_UE_ANC_SCREEN_PCT]   = (res->screen_pct.name && res->screen_pct.name[0])
                                             ? res->screen_pct.name
                                             : "r.ScreenPercentage";
    wc.names[OPTI_UE_ANC_DRS_MIN]      = (res->drs_min.name && res->drs_min.name[0])
                                             ? res->drs_min.name
                                             : "r.DynamicRes.MinScreenPercentage";
    wc.names[OPTI_UE_ANC_DRS_MAX]      = (res->drs_max.name && res->drs_max.name[0])
                                             ? res->drs_max.name
                                             : "r.DynamicRes.MaxScreenPercentage";
    wc.names[OPTI_UE_ANC_VIEW_DIST]    = "r.ViewDistanceScale";
    wc.names[OPTI_UE_ANC_LOD_SCALE]    = "r.StaticMeshLODDistanceScale";
    wc.names[OPTI_UE_ANC_MIP_BIAS]     = "r.MipMapLODBias";
    res->tsr_async_compute.name        = "r.TSR.AsyncCompute";

    opti_mem_vma_epoch_begin();
    (void)opti_mem_for_each_readable_vma((uintptr_t)ctx->eboot_base,
                                         (size_t)ctx->eboot_size,
                                         OPTI_VMA_SCAN_DEFAULT_CAP,
                                         opti_ue_live_rw_vma_cb,
                                         &wc);
    if (wc.found_mgr) {
        if (!res->tsr_async_compute.found &&
            opti_ue_calibrate_int_slot(&wc, OPTI_UE_ANC_TSR_ASYNC, &res->tsr_async_compute)) {
            resolved++;
        }
        if (!res->taa_upscaler.found &&
            opti_ue_calibrate_int_slot(&wc, OPTI_UE_ANC_TAA_UPSCALER, &res->taa_upscaler)) {
            resolved++;
        }
        if (!res->screen_pct.found &&
            opti_ue_calibrate_float_slot(&wc, OPTI_UE_ANC_SCREEN_PCT, &res->screen_pct)) {
            resolved++;
        }
        if (!res->drs_min.found &&
            opti_ue_calibrate_float_slot(&wc, OPTI_UE_ANC_DRS_MIN, &res->drs_min)) {
            resolved++;
        }
        if (!res->drs_max.found &&
            opti_ue_calibrate_float_slot(&wc, OPTI_UE_ANC_DRS_MAX, &res->drs_max)) {
            resolved++;
        }
        if (!res->mip_bias.found &&
            opti_ue_calibrate_float_slot(&wc, OPTI_UE_ANC_MIP_BIAS, &res->mip_bias)) {
            resolved++;
        }
    }
    opti_mem_vma_epoch_end();
    return resolved;
}

/* Only the existing UE graphics adapter can supply this optional setting.
 * Never accumulate offsets or undo a subsequent game-side quality change. */
static int ue_mip_value(float *out) {
    const OptiUeCvarSlot *s = &g_ue_state.scan.mip_bias;
    const size_t bytes = sizeof(float) * (s->is_shadowed_pair ? 2u : 1u);
    if (!s->found || s->is_int || !opti_ue_ptr_readable(s->value_ptr, bytes) ||
        !opti_ue_ptr_writable(s->value_ptr, bytes)) return 0;
    const float *v = s->value_ptr;
    *out = v[0];
    return opti_ue_f32_finite(*out) && *out >= -15.0f && *out <= 15.0f &&
           (!s->is_shadowed_pair || *out == v[1]);
}

static void ue_sync_mip_bias(float offset) {
    OptiUeAdapterState *s = &g_ue_state;
    float current;
    if (!opti_ue_f32_finite(offset) || (!offset && !s->mip_owned) ||
        !ue_mip_value(&current)) return;
    if (s->mip_owned && current != s->mip_last) {
        s->mip_owned = 0u;
        return;
    }
    if (!s->mip_owned) s->mip_base = current;
    const float target = opti_clampf(s->mip_base + opti_clampf(offset, -4.0f, 4.0f),
                                     -15.0f, 15.0f);
    if (current != target) opti_ue_write_float_slot(&s->scan.mip_bias, target);
    if (ue_mip_value(&current) && current == target) {
        s->mip_last = target;
        s->mip_owned = offset != 0.0f;
    }
}

void opti_ue_sync_upscaler_config(const OptiConfig *cfg) {
    OptiSharedState *shm;
    int              want_up;

    if (!g_ue_state.installed) {
        return;
    }
    want_up = opti_config_needs_dcb_work(cfg);

    /* Deferred single retry if FConsoleManager wasn't populated during early boot attach */
    if (want_up && !g_ue_state.scan.tsr_async_compute.found && !g_ue_state.live_scan_attempted) {
        g_ue_state.live_scan_attempted = 1u;
        (void)opti_ue_discover_live_cvars(&g_ue_state.ctx, &g_ue_state.scan);
    }

    ue_sync_mip_bias(cfg ? cfg->mip_lod_bias_offset : 0.0f);
    shm = (OptiSharedState *)g_ue_state.ctx.shared_state;
    if (want_up) {
        if (g_ue_state.scan.tsr_async_compute.found &&
            !g_ue_state.tsr_async_forced_zero &&
            g_ue_state.scan.tsr_async_compute.int_ptr != NULL &&
            opti_ue_ptr_readable(g_ue_state.scan.tsr_async_compute.int_ptr, sizeof(int32_t))) {
            int32_t cur = __atomic_load_n(&g_ue_state.scan.tsr_async_compute.int_ptr[0], __ATOMIC_ACQUIRE);
            if (cur != 0) {
                g_ue_state.scan.tsr_async_compute.original_int = cur;
                opti_ue_write_int_slot(&g_ue_state.scan.tsr_async_compute, 0);
                g_ue_state.tsr_async_forced_zero = 1u;
                opti_probe_request_rediscovery();
                if (shm && opti_ipc_is_valid(shm)) {
                    char line[OPTI_LOG_LINE_LEN];
                    snprintf(line, sizeof(line),
                             "[autodetect] ue_cvar: r.TSR.AsyncCompute %d -> 0 (forced DCB TSR)",
                             (int)cur);
                    opti_ipc_log_push(shm, line);
                }
            }
        }
    } else if (g_ue_state.tsr_async_forced_zero) {
        if (g_ue_state.scan.tsr_async_compute.found) {
            opti_ue_write_int_slot(&g_ue_state.scan.tsr_async_compute,
                                   g_ue_state.scan.tsr_async_compute.original_int);
            if (shm && opti_ipc_is_valid(shm)) {
                char line[OPTI_LOG_LINE_LEN];
                snprintf(line, sizeof(line),
                         "[autodetect] ue_cvar: r.TSR.AsyncCompute restored -> %d",
                         (int)g_ue_state.scan.tsr_async_compute.original_int);
                opti_ipc_log_push(shm, line);
            }
        }
        g_ue_state.tsr_async_forced_zero = 0u;
    }
}

void opti_ue_bind_live_cvars(float   *screen_pct_ptr,
                             float   *drs_min_ptr,
                             float   *drs_max_ptr,
                             int32_t *taa_upscaler_ptr) {
    memset(&g_ue_state.scan.screen_pct, 0, sizeof(g_ue_state.scan.screen_pct));
    memset(&g_ue_state.scan.drs_min, 0, sizeof(g_ue_state.scan.drs_min));
    memset(&g_ue_state.scan.drs_max, 0, sizeof(g_ue_state.scan.drs_max));
    memset(&g_ue_state.scan.taa_upscaler, 0, sizeof(g_ue_state.scan.taa_upscaler));

    if (opti_ue_ptr_readable(screen_pct_ptr, sizeof(float))) {
        g_ue_state.scan.screen_pct.value_ptr      = screen_pct_ptr;
        g_ue_state.scan.screen_pct.original_value = *screen_pct_ptr;
        g_ue_state.scan.screen_pct.found          = 1u;
    }
    if (opti_ue_ptr_readable(drs_min_ptr, sizeof(float))) {
        g_ue_state.scan.drs_min.value_ptr      = drs_min_ptr;
        g_ue_state.scan.drs_min.original_value = *drs_min_ptr;
        g_ue_state.scan.drs_min.found          = 1u;
    }
    if (opti_ue_ptr_readable(drs_max_ptr, sizeof(float))) {
        g_ue_state.scan.drs_max.value_ptr      = drs_max_ptr;
        g_ue_state.scan.drs_max.original_value = *drs_max_ptr;
        g_ue_state.scan.drs_max.found          = 1u;
    }
    if (opti_ue_ptr_readable(taa_upscaler_ptr, sizeof(int32_t))) {
        g_ue_state.scan.taa_upscaler.int_ptr      = taa_upscaler_ptr;
        g_ue_state.scan.taa_upscaler.original_int = *taa_upscaler_ptr;
        g_ue_state.scan.taa_upscaler.is_int       = 1u;
        g_ue_state.scan.taa_upscaler.found        = 1u;
    }
}

static int opti_ue_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    OptiUeScanResult res;
    if (!ctx || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        snprintf(g_ue_last_diag, sizeof(g_ue_last_diag), "no_eboot_range");
        return -1;
    }
    if (opti_ue_scan_ctx(ctx, &res) == 0) {
        if (confidence_out) {
            *confidence_out = res.confidence;
        }
        snprintf(g_ue_last_diag, sizeof(g_ue_last_diag),
                 "%.16s (anchors=%u tsr=%u nanite=%u lumen=%u)",
                 res.version_str[0] ? res.version_str : "UE",
                 (unsigned)res.anchors_found,
                 (unsigned)(res.has_tsr ? 1u : 0u),
                 (unsigned)(res.has_nanite ? 1u : 0u),
                 (unsigned)(res.has_lumen ? 1u : 0u));
        return 0;
    }
    snprintf(g_ue_last_diag, sizeof(g_ue_last_diag), "no_ue_cvars_in_readable_vmas");
    return -1;
}

static int opti_ue_install(OptiAdapterContext *ctx) {
    OptiUeScanResult res;
    OptiUeCvarSlot   prev_sp, prev_min, prev_max, prev_taa;

    if (!ctx || ctx->eboot_base == 0u || ctx->eboot_size < 32u) {
        snprintf(g_ue_last_diag, sizeof(g_ue_last_diag), "no_eboot_range");
        return -1;
    }
    if (opti_ue_scan_ctx(ctx, &res) != 0) {
        snprintf(g_ue_last_diag, sizeof(g_ue_last_diag), "no_ue_cvars_in_readable_vmas");
        return -1;
    }

    /* Preserve any live CVar pointers previously bound before install */
    prev_sp  = g_ue_state.scan.screen_pct;
    prev_min = g_ue_state.scan.drs_min;
    prev_max = g_ue_state.scan.drs_max;
    prev_taa = g_ue_state.scan.taa_upscaler;

    g_ue_state.ctx                   = *ctx;
    g_ue_state.scan                  = res;
    g_ue_state.tsr_async_forced_zero = 0u;
    g_ue_state.live_scan_attempted   = 0u;
    if (prev_sp.found) {
        g_ue_state.scan.screen_pct = prev_sp;
    }
    if (prev_min.found) {
        g_ue_state.scan.drs_min = prev_min;
    }
    if (prev_max.found) {
        g_ue_state.scan.drs_max = prev_max;
    }
    if (prev_taa.found) {
        g_ue_state.scan.taa_upscaler = prev_taa;
    }

    (void)opti_ue_discover_live_cvars(ctx, &g_ue_state.scan);

    memset(&g_ue_state.drs, 0, sizeof(g_ue_state.drs));
    g_ue_state.drs.supported          = 1u;
    g_ue_state.drs.min_screen_pct     = ctx->active_profile ? ctx->active_profile->default_drs_min_pct : 50.0f;
    g_ue_state.drs.max_screen_pct     = ctx->active_profile ? ctx->active_profile->default_drs_max_pct : 75.0f;
    g_ue_state.drs.current_screen_pct = g_ue_state.drs.max_screen_pct;
    g_ue_state.installed              = 1;

    snprintf(g_ue_last_diag, sizeof(g_ue_last_diag),
             "%.16s companion_drs (anchors=%u tsr=%u nanite=%u lumen=%u live_cvars=%u tsr_ac=%u)",
             res.version_str[0] ? res.version_str : "UE",
             (unsigned)res.anchors_found,
             (unsigned)(res.has_tsr ? 1u : 0u),
             (unsigned)(res.has_nanite ? 1u : 0u),
             (unsigned)(res.has_lumen ? 1u : 0u),
             (unsigned)((g_ue_state.scan.screen_pct.found ? 1u : 0u) +
                        (g_ue_state.scan.drs_min.found ? 1u : 0u) +
                        (g_ue_state.scan.drs_max.found ? 1u : 0u) +
                        (g_ue_state.scan.taa_upscaler.found ? 1u : 0u) +
                        (g_ue_state.scan.tsr_async_compute.found ? 1u : 0u)),
             (unsigned)(g_ue_state.scan.tsr_async_compute.found ? 1u : 0u));

    opti_ue_sync_upscaler_config(ctx->config);

    if (ctx->config && ctx->config->drs_override_enabled) {
        (void)opti_adapter_ue_get()->apply_drs(ctx,
                                               ctx->config->drs_min_pct,
                                               ctx->config->drs_max_pct,
                                               ctx->config->render_scale_pct);
    }
    return 0;
}

static void opti_ue_uninstall(OptiAdapterContext *ctx) {
    (void)ctx;
    if (!g_ue_state.installed) {
        return;
    }
    /* Restore original UE CVar values cleanly and drop all process pointers */
    opti_ue_sync_upscaler_config(NULL);
    if (g_ue_state.scan.screen_pct.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.screen_pct, g_ue_state.scan.screen_pct.original_value);
    }
    if (g_ue_state.scan.drs_min.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.drs_min, g_ue_state.scan.drs_min.original_value);
    }
    if (g_ue_state.scan.drs_max.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.drs_max, g_ue_state.scan.drs_max.original_value);
    }
    if (g_ue_state.scan.taa_upscaler.found) {
        opti_ue_write_int_slot(&g_ue_state.scan.taa_upscaler, g_ue_state.scan.taa_upscaler.original_int);
    }
    memset(&g_ue_state.ctx, 0, sizeof(g_ue_state.ctx));
    memset(&g_ue_state.scan, 0, sizeof(g_ue_state.scan));
    memset(&g_ue_state.drs, 0, sizeof(g_ue_state.drs));
    g_ue_state.tsr_async_forced_zero = 0u;
    g_ue_state.live_scan_attempted   = 0u;
    g_ue_state.mip_owned = 0u;
    g_ue_state.installed             = 0;
}

static int opti_ue_apply_drs(OptiAdapterContext *ctx,
                             float               min_pct,
                             float               max_pct,
                             float               fixed_pct) {
    float cmin;
    float cmax;
    float ccur;

    (void)ctx;
    if (!g_ue_state.installed) {
        return -1;
    }

    if (!opti_ue_f32_finite(min_pct)) {
        min_pct = 50.0f;
    }
    if (!opti_ue_f32_finite(max_pct)) {
        max_pct = 75.0f;
    }
    if (!opti_ue_f32_finite(fixed_pct)) {
        fixed_pct = 0.0f;
    }

    cmin = opti_clampf(min_pct, 25.0f, 100.0f);
    cmax = opti_clampf(max_pct, cmin, 100.0f);
    ccur = (fixed_pct > 0.0f) ? opti_clampf(fixed_pct, 25.0f, 100.0f) : cmax;

    if (g_ue_state.scan.drs_min.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.drs_min, cmin);
    }
    if (g_ue_state.scan.drs_max.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.drs_max, cmax);
    }
    if (g_ue_state.scan.screen_pct.found) {
        opti_ue_write_float_slot(&g_ue_state.scan.screen_pct, ccur);
    }

    g_ue_state.drs.supported          = 1u;
    g_ue_state.drs.active             = 1u;
    g_ue_state.drs.min_screen_pct     = cmin;
    g_ue_state.drs.max_screen_pct     = cmax;
    g_ue_state.drs.current_screen_pct = ccur;
    return 0;
}

static int opti_ue_query_drs(OptiAdapterContext *ctx, OptiDrsState *out) {
    (void)ctx;
    if (!out || !g_ue_state.installed) {
        return -1;
    }
    *out = g_ue_state.drs;
    float bias = 0.0f;
    out->mip_bias_supported = (uint8_t)ue_mip_value(&bias);
    out->mip_bias_applied = out->mip_bias_supported && g_ue_state.mip_owned &&
                            bias == g_ue_state.mip_last;
    if (g_ue_state.scan.screen_pct.found &&
        opti_ue_ptr_readable(g_ue_state.scan.screen_pct.value_ptr, sizeof(float))) {
        out->current_screen_pct = *g_ue_state.scan.screen_pct.value_ptr;
    }
    if (g_ue_state.scan.drs_min.found &&
        opti_ue_ptr_readable(g_ue_state.scan.drs_min.value_ptr, sizeof(float))) {
        out->min_screen_pct = *g_ue_state.scan.drs_min.value_ptr;
    }
    if (g_ue_state.scan.drs_max.found &&
        opti_ue_ptr_readable(g_ue_state.scan.drs_max.value_ptr, sizeof(float))) {
        out->max_screen_pct = *g_ue_state.scan.drs_max.value_ptr;
    }
    return 0;
}

static const OptiAdapter k_opti_adapter_ue = {
    OPTI_ADAPTER_UE,
    "ue_cvar",
    20,
    opti_ue_detect,
    opti_ue_install,
    opti_ue_uninstall,
    opti_ue_apply_drs,
    opti_ue_query_drs,
    NULL,
    NULL
};

const OptiAdapter *opti_adapter_ue_get(void) {
    return &k_opti_adapter_ue;
}
