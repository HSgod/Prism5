/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-fgng graph-pack runner, GPL-3.0-or-later)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * LSFG 4 graph-pack manager for Prism5.
 *
 * The pack is a user-supplied file (/data/prism5/lsfg4.ngp) generated locally
 * from the user's own Lossless Scaling installation by Swordpdf's ps5-fgng
 * pack builder. This file does not contain or ship any pack or proprietary
 * shader. It reads the file, verifies its SHA-256 against a static allow-list
 * of verified packs, runs ng_graph_check/open/place before any GPU memory is
 * allocated, clears the work images, and emits bounded PM4 variants of one
 * logical frame for the existing swapchain FG pipeline.
 */
#include "fg_lsfg4.h"
#include "fg_lsfg4_packs.h"

#include "core/sha256.h"
#include "ps5vk/ps5vk_opti.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Only packs present in the pinned table generated from Swordpdf's public
 * LSFG 4 builder manifest are accepted. The SHA-256 identifies dimensions and
 * Flow Scale automatically; Flow Scale is not a runtime/UI option. */
_Static_assert(OPTI_LSFG4_PACK_COUNT == 228u, "verified LSFG 4 table must hold 3 x 76 packs");
_Static_assert(sizeof(k_lsfg4_verified_packs) / sizeof(k_lsfg4_verified_packs[0]) ==
                   OPTI_LSFG4_PACK_COUNT,
               "verified LSFG 4 table size mismatch");

#define OPTI_LSFG4_FIXED_ALIGN  (UINT64_C(0x10000))
#define OPTI_LSFG4_RING_OPEN    (64u) /* candidate variants per frame <= 4*4; 4 frames in flight */
#define OPTI_LSFG4_CACHE_PATH_MAX 260u

#ifndef __PROSPERO__
static char             g_lsfg_test_path[OPTI_LSFG4_CACHE_PATH_MAX];
static int              g_lsfg_test_allowed_active;
static OptiLsfg4PackInfo g_lsfg_test_allowed;
#endif

typedef struct OptiLsfg4BudgetCache {
    int                  valid; /* attempted for path (success or cached failure) */
    int                  ok;
    char                 path[OPTI_LSFG4_CACHE_PATH_MAX];
    OptiLsfg4BudgetInfo  info;
} OptiLsfg4BudgetCache;
static OptiLsfg4BudgetCache g_lsfg_budget_cache;

struct OptiLsfg4 {
    OptiGpuDmemOps dmem;
    int            has_dmem;

    uint8_t       *file;
    uint32_t       file_bytes;
    struct ng_graph graph;
    int            graph_open;

    uint8_t       *fixed_cpu;
    uint64_t       fixed_bytes;
    uint64_t       fixed_cap;
    int64_t        fixed_phys;
    uint8_t        fixed_owned;

    uint8_t       *work_cpu;
    uint64_t       work_bytes;
    int64_t        work_phys;
    uint8_t        work_owned;

    OptiLsfg4Reason reason;
    char            detail[96];

    uint32_t       frame_w;
    uint32_t       frame_h;
    uint32_t       flow_scale;
    uint32_t       passes_per_frame;
    uint32_t       max_words;
    uint32_t       max_adds;

    int            step_active;
    int            force_restart;
    uint64_t       step_token;
    uint32_t       step_state_before;
    uint32_t       step_frames_before;
    uint32_t       step_state_after;
    uint32_t       step_frames_after;
    uint32_t       step_max_adds;
    uint8_t        step_hdr;
    uint32_t       next_ring_slot;
    uint32_t       step_variants;

    uint64_t       steps_built;
    uint64_t       restarts;
};

static uint64_t lsfg_up(uint64_t v, uint64_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

static const char *lsfg_reason_name_raw(OptiLsfg4Reason reason) {
    switch (reason) {
        case OPTI_LSFG4_OK:                  return "ok";
        case OPTI_LSFG4_ERR_NOT_READY:       return "not ready";
        case OPTI_LSFG4_ERR_NO_FILE:         return "pack missing";
        case OPTI_LSFG4_ERR_READ:            return "pack read failed";
        case OPTI_LSFG4_ERR_TOO_LARGE:       return "pack too large";
        case OPTI_LSFG4_ERR_UNTRUSTED_HASH:  return "unknown pack";
        case OPTI_LSFG4_ERR_BAD_PACK:        return "invalid pack";
        case OPTI_LSFG4_ERR_WRONG_SIZE:      return "wrong pack dimensions";
        case OPTI_LSFG4_ERR_FIT:             return "pack exceeds graph limits";
        case OPTI_LSFG4_ERR_FIXED_VA:        return "fixed part outside shader 32-bit reach";
        case OPTI_LSFG4_ERR_NO_MEMORY:       return "out of memory";
        case OPTI_LSFG4_ERR_ALLOC:           return "GPU-visible allocation failed";
        case OPTI_LSFG4_ERR_BLOCK:           return "pack block build failed";
        default:                             return "unavailable";
    }
}

uint32_t opti_lsfg4_pack_count(void) {
    return OPTI_LSFG4_PACK_COUNT;
}

int opti_lsfg4_pack_get(uint32_t index, OptiLsfg4PackInfo *out) {
    if (index >= OPTI_LSFG4_PACK_COUNT || !out) {
        return -1;
    }
    *out = k_lsfg4_verified_packs[index];
    return 0;
}

int opti_lsfg4_pack_find(const uint8_t sha256[OPTI_LSFG4_PACK_SHA256_BYTES],
                         OptiLsfg4PackInfo *out) {
    uint32_t i;
    if (!sha256) {
        return -1;
    }
    for (i = 0u; i < OPTI_LSFG4_PACK_COUNT; ++i) {
        if (memcmp(sha256, k_lsfg4_verified_packs[i].sha256,
                   OPTI_LSFG4_PACK_SHA256_BYTES) == 0) {
            if (out) {
                *out = k_lsfg4_verified_packs[i];
            }
            return 0;
        }
    }
    return -1;
}

static int lsfg_find_allowed_pack(const uint8_t sha256[OPTI_LSFG4_PACK_SHA256_BYTES],
                                  OptiLsfg4PackInfo *out) {
    if (opti_lsfg4_pack_find(sha256, out) == 0) {
        return 0;
    }
#ifndef __PROSPERO__
    if (g_lsfg_test_allowed_active &&
        memcmp(sha256, g_lsfg_test_allowed.sha256, OPTI_LSFG4_PACK_SHA256_BYTES) == 0) {
        if (out) {
            *out = g_lsfg_test_allowed;
        }
        return 0;
    }
#endif
    return -1;
}

const char *opti_lsfg4_default_path(void) {
#ifndef __PROSPERO__
    if (g_lsfg_test_path[0]) {
        return g_lsfg_test_path;
    }
#endif
    return OPTI_LSFG4_DEFAULT_PATH;
}

void opti_lsfg4_budget_cache_reset(void) {
    memset(&g_lsfg_budget_cache, 0, sizeof(g_lsfg_budget_cache));
}

#ifndef __PROSPERO__
void opti_lsfg4_test_set_default_path(const char *path) {
    g_lsfg_test_path[0] = '\0';
    if (path && path[0]) {
        snprintf(g_lsfg_test_path, sizeof(g_lsfg_test_path), "%s", path);
    }
    opti_lsfg4_budget_cache_reset();
}

void opti_lsfg4_test_set_allowed_pack(const uint8_t sha256[OPTI_LSFG4_PACK_SHA256_BYTES],
                                      uint32_t width, uint32_t height, uint32_t flow_scale) {
    memset(&g_lsfg_test_allowed, 0, sizeof(g_lsfg_test_allowed));
    if (sha256) {
        memcpy(g_lsfg_test_allowed.sha256, sha256, OPTI_LSFG4_PACK_SHA256_BYTES);
    }
    g_lsfg_test_allowed.width = width;
    g_lsfg_test_allowed.height = height;
    g_lsfg_test_allowed.flow_scale = flow_scale;
    g_lsfg_test_allowed_active = 1;
    opti_lsfg4_budget_cache_reset();
}

void opti_lsfg4_test_clear_allowed_pack(void) {
    memset(&g_lsfg_test_allowed, 0, sizeof(g_lsfg_test_allowed));
    g_lsfg_test_allowed_active = 0;
    opti_lsfg4_budget_cache_reset();
}
#endif

static int lsfg_fail(OptiLsfg4 *s, OptiLsfg4Reason reason, const char *detail) {
    if (!s) {
        return -1;
    }
    s->reason = reason;
    s->detail[0] = '\0';
    if (detail && detail[0]) {
        snprintf(s->detail, sizeof(s->detail), "%s", detail);
    } else {
        snprintf(s->detail, sizeof(s->detail), "%s", lsfg_reason_name_raw(reason));
    }
    return -1;
}

const char *opti_lsfg4_reason_name(OptiLsfg4Reason reason) {
    return lsfg_reason_name_raw(reason);
}

static int lsfg_cache_path_fits(const char *path) {
    size_t n;
    if (!path || !path[0]) {
        return 0;
    }
    n = strlen(path);
    return n < sizeof(g_lsfg_budget_cache.path);
}

static void lsfg_budget_cache_store_ok(const char *path, const OptiLsfg4BudgetInfo *info) {
    if (!info || !lsfg_cache_path_fits(path)) {
        return;
    }
    g_lsfg_budget_cache.valid = 1;
    g_lsfg_budget_cache.ok = 1;
    snprintf(g_lsfg_budget_cache.path, sizeof(g_lsfg_budget_cache.path), "%s", path);
    g_lsfg_budget_cache.info = *info;
}

static void lsfg_budget_cache_store_fail(const char *path) {
    if (!lsfg_cache_path_fits(path)) {
        return;
    }
    g_lsfg_budget_cache.valid = 1;
    g_lsfg_budget_cache.ok = 0;
    snprintf(g_lsfg_budget_cache.path, sizeof(g_lsfg_budget_cache.path), "%s", path);
    memset(&g_lsfg_budget_cache.info, 0, sizeof(g_lsfg_budget_cache.info));
}

static void lsfg_unmap_one(const OptiLsfg4 *s, void *va, int64_t phys, uint64_t bytes, uint8_t owned) {
    if (!s || !owned || !va) {
        return;
    }
    if (s->has_dmem && s->dmem.unmap_release) {
        s->dmem.unmap_release(s->dmem.ctx, phys, va, bytes);
        return;
    }
    free(va);
}

static void lsfg_release_resources(OptiLsfg4 *s) {
    if (!s) {
        return;
    }
    if (s->fixed_cpu) {
        lsfg_unmap_one(s, s->fixed_cpu, s->fixed_phys, s->fixed_cap, s->fixed_owned);
    }
    if (s->work_cpu) {
        lsfg_unmap_one(s, s->work_cpu, s->work_phys, s->work_bytes, s->work_owned);
    }
    free(s->file);
    s->file            = NULL;
    s->file_bytes      = 0u;
    s->fixed_cpu       = NULL;
    s->fixed_bytes     = 0u;
    s->fixed_cap       = 0u;
    s->fixed_phys      = -1;
    s->fixed_owned     = 0u;
    s->work_cpu        = NULL;
    s->work_bytes      = 0u;
    s->work_phys       = -1;
    s->work_owned      = 0u;
    s->graph_open      = 0;
    s->step_active     = 0;
    s->force_restart   = 0;
    s->frame_w         = 0u;
    s->frame_h         = 0u;
    s->flow_scale      = 0u;
    s->passes_per_frame = 0u;
    s->max_words       = 0u;
    s->max_adds        = 0u;
    s->next_ring_slot  = 0u;
    s->steps_built     = 0u;
    s->restarts        = 0u;
    memset(&s->graph, 0, sizeof(s->graph));
}

OptiLsfg4 *opti_lsfg4_create(const OptiGpuDmemOps *dmem) {
    OptiLsfg4 *s = (OptiLsfg4 *)calloc(1u, sizeof(*s));
    if (!s) {
        return NULL;
    }
    if (dmem) {
        s->dmem     = *dmem;
        s->has_dmem = (dmem->alloc_map != NULL) ? 1 : 0;
    }
    s->fixed_phys = -1;
    s->work_phys  = -1;
    s->reason     = OPTI_LSFG4_ERR_NOT_READY;
    snprintf(s->detail, sizeof(s->detail), "%s", lsfg_reason_name_raw(s->reason));
    return s;
}

void opti_lsfg4_destroy(OptiLsfg4 *s) {
    if (!s) {
        return;
    }
    lsfg_release_resources(s);
    free(s);
    /* A destroyed backend is a generator re-init boundary: re-probe the pack
     * path once on the next scheduler decision instead of reusing stale size. */
    opti_lsfg4_budget_cache_reset();
}

int opti_lsfg4_ready(const OptiLsfg4 *s) {
    return s && s->graph_open && s->fixed_cpu && s->work_cpu && s->reason == OPTI_LSFG4_OK;
}

OptiLsfg4Reason opti_lsfg4_reason(const OptiLsfg4 *s) {
    return s ? s->reason : OPTI_LSFG4_ERR_NOT_READY;
}

void opti_lsfg4_format_status(const OptiLsfg4 *s, char *buf, size_t cap) {
    if (!buf || cap == 0u) {
        return;
    }
    if (!s) {
        snprintf(buf, cap, "LSFG4: engine not initialized");
        return;
    }
    if (s->reason == OPTI_LSFG4_OK) {
        if (s->flow_scale > 0u) {
            snprintf(buf, cap,
                     "LSFG4: ready (%ux%u, flow %u%%, %u passes, work %u MiB, file %u bytes)",
                     (unsigned)s->frame_w, (unsigned)s->frame_h,
                     (unsigned)s->flow_scale, (unsigned)s->passes_per_frame,
                     (unsigned)(s->work_bytes >> 20), (unsigned)s->file_bytes);
        } else {
            snprintf(buf, cap, "LSFG4: ready (%ux%u, %u passes, work %u MiB, file %u bytes)",
                     (unsigned)s->frame_w, (unsigned)s->frame_h,
                     (unsigned)s->passes_per_frame,
                     (unsigned)(s->work_bytes >> 20), (unsigned)s->file_bytes);
        }
    } else {
        snprintf(buf, cap, "LSFG4 unavailable: %s",
                 s->detail[0] ? s->detail : lsfg_reason_name_raw(s->reason));
    }
}

uint32_t opti_lsfg4_frame_width(const OptiLsfg4 *s)  { return s ? s->frame_w : 0u; }
uint32_t opti_lsfg4_frame_height(const OptiLsfg4 *s) { return s ? s->frame_h : 0u; }
uint32_t opti_lsfg4_flow_scale(const OptiLsfg4 *s)   { return s ? s->flow_scale : 0u; }
uint32_t opti_lsfg4_graph_passes(const OptiLsfg4 *s) { return s ? s->passes_per_frame : 0u; }
uint32_t opti_lsfg4_max_words(const OptiLsfg4 *s)      { return s ? s->max_words : 0u; }
uint32_t opti_lsfg4_max_adds(const OptiLsfg4 *s)       { return s ? s->max_adds : 0u; }
uint64_t opti_lsfg4_work_bytes(const OptiLsfg4 *s)     { return s ? s->work_bytes : 0u; }
uint64_t opti_lsfg4_fixed_bytes(const OptiLsfg4 *s)    { return s ? s->fixed_bytes : 0u; }
uint64_t opti_lsfg4_alloc_bytes(const OptiLsfg4 *s) {
    if (!s || !s->fixed_cpu || !s->work_cpu) {
        return 0u;
    }
    return s->fixed_cap + s->work_bytes;
}
uint32_t opti_lsfg4_file_bytes(const OptiLsfg4 *s)     { return s ? s->file_bytes : 0u; }
void opti_lsfg4_run_stats(const OptiLsfg4 *s, uint64_t *steps, uint64_t *restarts) {
    if (steps)    { *steps = s ? s->steps_built : 0u; }
    if (restarts) { *restarts = s ? s->restarts : 0u; }
}

static uint64_t lsfg_align_up_u64(uint64_t v, uint64_t align) {
    if (align == 0u || (align & (align - 1u)) != 0u || v > UINT64_MAX - (align - 1u)) {
        return 0u;
    }
    return (v + (align - 1u)) & ~(align - 1u);
}

/* Find the next completely unmapped aligned hole inside [start, hi). Existing
 * VMAs reported by query_span are skipped by their end address; every 16 KiB
 * PS5 page of a candidate is checked so an existing mapping can never be
 * overwritten. Without query_span the caller probes hints blindly with
 * MAP_NO_OVERWRITE (0x90), which is also safe against existing VMAs. */
static uint64_t lsfg_find_hole(const OptiLsfg4MapCallbacks *ops,
                               uint64_t                     start,
                               uint64_t                     hi,
                               uint64_t                     bytes,
                               uint64_t                     align) {
    const uint64_t page = UINT64_C(0x4000);
    uint64_t       cand;
    uint64_t       probes = 0u;
    uint64_t       max_probes;

    if (!ops || bytes == 0u || align == 0u || hi < bytes || start > hi - bytes) {
        return 0u;
    }
    cand = lsfg_align_up_u64(start, align);
    if (cand == 0u || cand > hi - bytes) {
        return 0u;
    }
    if (!ops->query_span) {
        return cand;
    }
    max_probes = ((hi - start) / page) + 8u;
    while (cand <= hi - bytes) {
        uint64_t probe = cand;
        int      blocked = 0;
        while (probe < cand + bytes) {
            uint64_t ms = 0u, me = 0u;
            uint32_t prot = 0u;
            if (probes >= max_probes) {
                return 0u;
            }
            probes++;
            if (ops->query_span(ops->ctx, probe, &ms, &me, &prot) == 0) {
                uint64_t next;
                if (me >= hi) {
                    return 0u;
                }
                if (me > probe) {
                    next = lsfg_align_up_u64(me, align);
                } else {
                    next = lsfg_align_up_u64(probe + page, align);
                }
                if (next == 0u || next <= cand) {
                    next = cand + align;
                    if (next <= cand) {
                        return 0u;
                    }
                }
                cand = next;
                blocked = 1;
                break;
            }
            if (cand + bytes - probe <= page) {
                break;
            }
            probe += page;
        }
        if (!blocked) {
            return cand;
        }
        if (cand > hi - bytes) {
            return 0u;
        }
    }
    return 0u;
}

static int lsfg_try_map_at(const OptiLsfg4MapCallbacks *ops,
                           uint64_t                     hint,
                           uint64_t                     bytes,
                           uint64_t                     align,
                           int64_t                      phys,
                           uint64_t                     lo,
                           uint64_t                     hi,
                           void                       **va_out) {
    static const int32_t k_flags[2] = { 0x90, 0 };
    uint32_t             fi;

    if (!ops || !ops->map_direct || !va_out || hi < bytes) {
        return 0;
    }
    for (fi = 0u; fi < 2u; ++fi) {
        void   *va = (void *)(uintptr_t)hint;
        int32_t rc = ops->map_direct(ops->ctx, &va, bytes, 0x33, k_flags[fi], phys, align);
        if (rc == 0 && va != NULL) {
            const uint64_t v = (uint64_t)(uintptr_t)va;
            if (v >= lo && v <= hi - bytes && (v & 0xffu) == 0u) {
                *va_out = va;
                return 1;
            }
            if (ops->unmap) {
                ops->unmap(ops->ctx, va, bytes);
            }
        }
    }
    return 0;
}

int opti_lsfg4_map_in_range(const OptiLsfg4MapCallbacks *ops,
                            uint64_t                     bytes,
                            uint64_t                     align,
                            uint64_t                     lo,
                            uint64_t                     hi,
                            int64_t                     *phys_out,
                            void                       **va_out) {
    static const int32_t k_types[2] = { 0, 12 };
    uint64_t             aligns[3];
    uint32_t             n_aligns = 0u;
    uint32_t             ai, ti;
    uint64_t             start;

    if (phys_out) { *phys_out = -1; }
    if (va_out)   { *va_out   = NULL; }
    if (!ops || !ops->alloc_phys || !ops->map_direct || !phys_out || !va_out ||
        bytes == 0u || align < 256u || (align & (align - 1u)) != 0u) {
        return -1;
    }
    if (lo >= hi || hi - lo < bytes) {
        return -1;
    }
    start = lsfg_align_up_u64(lo, align);
    if (start == 0u || start >= hi || hi - start < bytes) {
        return -1;
    }

    /* Vary physical allocation alignment/type: first the requested alignment
     * (at least 128 KiB), then 2 MiB, then 64 KiB. */
    aligns[n_aligns++] = (align > UINT64_C(0x20000)) ? align : UINT64_C(0x20000);
    if (aligns[0] != UINT64_C(0x200000)) {
        aligns[n_aligns++] = UINT64_C(0x200000);
    }
    if (align != aligns[0] && align != UINT64_C(0x200000)) {
        aligns[n_aligns++] = align;
    }

    for (ai = 0u; ai < n_aligns; ++ai) {
        for (ti = 0u; ti < 2u; ++ti) {
            int64_t  phys = -1;
            uint64_t hint = start;
            uint32_t attempts = 0u;
            if (ops->alloc_phys(ops->ctx, bytes, aligns[ai], k_types[ti], &phys) != 0 ||
                phys < 0) {
                continue;
            }
            while (attempts < 8u) {
                uint64_t hole = lsfg_find_hole(ops, hint, hi, bytes, align);
                void    *va   = NULL;
                if (hole == 0u) {
                    break;
                }
                attempts++;
                if (lsfg_try_map_at(ops, hole, bytes, align, phys, start, hi, &va)) {
                    *phys_out = phys;
                    *va_out   = va;
                    return 0;
                }
                if (hole > hi - align || hole > UINT64_MAX - align) {
                    break;
                }
                hint = hole + align;
            }
            if (ops->release_phys) {
                ops->release_phys(ops->ctx, phys, bytes);
            }
        }
    }
    return -1;
}

static int lsfg_dmem_alloc(OptiLsfg4 *s, uint64_t bytes, uint64_t align,
                           uint64_t min_va, uint64_t max_va,
                           void **va_out, int64_t *phys_out, uint8_t *owned) {
    *va_out   = NULL;
    *phys_out = -1;
    *owned    = 0u;
    if (s->has_dmem && s->dmem.alloc_map) {
        void   *va   = NULL;
        int64_t phys = -1;
        if (s->dmem.alloc_map(s->dmem.ctx, bytes, align, min_va, max_va,
                              &phys, &va) != 0 || !va) {
            return -1;
        }
        *va_out   = va;
        *phys_out = phys;
        *owned    = 1u;
        return 0;
    }
    {
        void *p = NULL;
        if (posix_memalign(&p, (size_t)(align < sizeof(void *) ? sizeof(void *) : align), (size_t)bytes) != 0 || !p) {
            return -1;
        }
        *va_out = p;
        *owned  = 1u;
        return 0;
    }
}

static int lsfg_fixed_reach(const OptiLsfg4 *s, uint64_t gpu, uint64_t bytes) {
    return gpu && (gpu & 0xffu) == 0u &&
           (uint32_t)(gpu >> 32) == s->graph.address32_hi &&
           bytes > 0u && gpu + bytes - 1u >= gpu &&
           (uint32_t)((gpu + bytes - 1u) >> 32) == s->graph.address32_hi;
}

/* Safe VA window for the graph fixed part: inside the pack shaders' 32-bit
 * address32_hi segment, skipping the first 128 KiB to avoid low/null pages.
 * For the verified pack (address32_hi == 2): [0x2_0002_0000, 0x3_0000_0000). */
static int lsfg_fixed_bounds(const OptiLsfg4 *s, uint64_t *lo_out, uint64_t *hi_out) {
    uint64_t lo, hi;
    if (!s || !lo_out || !hi_out || s->graph.address32_hi == 0xFFFFFFFFu) {
        return -1;
    }
    lo = ((uint64_t)s->graph.address32_hi << 32) + UINT64_C(0x20000);
    hi = ((uint64_t)s->graph.address32_hi << 32) + UINT64_C(0x100000000);
    if (lo >= hi) {
        return -1;
    }
    *lo_out = lo;
    *hi_out = hi;
    return 0;
}

static int lsfg_prep_fail(OptiLsfg4Reason *reason_out, char *detail_out, size_t detail_cap,
                          OptiLsfg4Reason reason, const char *detail) {
    if (reason_out) {
        *reason_out = reason;
    }
    if (detail_out && detail_cap > 0u) {
        snprintf(detail_out, detail_cap, "%s",
                 (detail && detail[0]) ? detail : lsfg_reason_name_raw(reason));
    }
    return -1;
}

/* Validate the pack and lay out its graph on the CPU only. This computes the
 * exact aligned fixed/work allocation requirement shared by the scheduler
 * probe and the real loader; it never allocates GPU-visible memory. */
static int lsfg_prepare_from_buffer(const uint8_t *data, uint32_t len,
                                    const uint8_t *allowed_hash,
                                    uint32_t frame_w, uint32_t frame_h,
                                    struct ng_graph *graph,
                                    OptiLsfg4BudgetInfo *info,
                                    OptiLsfg4Reason *reason_out,
                                    char *detail_out, size_t detail_cap) {
    uint8_t digest[OPTI_SHA256_BYTES];
    OptiLsfg4PackInfo table_info;
    const struct ngp_header *h;
    uint32_t expected_w = 0u, expected_h = 0u, flow_scale = 0u;
    uint32_t passes = 0u, max_words = 0u, li;
    uint64_t fixed_bytes, fixed_cap, work_raw, work_bytes;
    int allowed = 0;
    int rc;

    if (!graph || !info) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_NOT_READY, "probe arguments missing");
    }
    memset(graph, 0, sizeof(*graph));
    memset(info, 0, sizeof(*info));
    if (!data || len == 0u) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_NOT_READY, "no pack bytes");
    }
    if (len > OPTI_LSFG4_PACK_FILE_MAX) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_TOO_LARGE, "file exceeds 640 KiB limit");
    }

    opti_sha256(data, len, digest);
    if (allowed_hash) {
        allowed = (memcmp(digest, allowed_hash, sizeof(digest)) == 0);
        expected_w = frame_w ? frame_w : OPTI_LSFG4_FRAME_W;
        expected_h = frame_h ? frame_h : OPTI_LSFG4_FRAME_H;
    } else if (lsfg_find_allowed_pack(digest, &table_info) == 0) {
        allowed = 1;
        expected_w = table_info.width;
        expected_h = table_info.height;
        flow_scale = table_info.flow_scale;
        if (frame_w && frame_h &&
            (frame_w != expected_w || frame_h != expected_h)) {
            char d[64];
            snprintf(d, sizeof(d), "pack %ux%u != game buffer %ux%u",
                     (unsigned)expected_w, (unsigned)expected_h,
                     (unsigned)frame_w, (unsigned)frame_h);
            return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                                  OPTI_LSFG4_ERR_WRONG_SIZE, d);
        }
    }
    if (!allowed) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_UNTRUSTED_HASH,
                              "unknown pack (SHA-256 not verified)");
    }
    if (len < sizeof(struct ngp_header)) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_BAD_PACK, "truncated header");
    }
    h = (const struct ngp_header *)(const void *)data;
    if (h->magic != NGP_MAGIC) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_BAD_PACK, "bad magic");
    }
    if (h->frame_w != expected_w || h->frame_h != expected_h) {
        char d[64];
        snprintf(d, sizeof(d), "pack %ux%u != game buffer %ux%u",
                 (unsigned)h->frame_w, (unsigned)h->frame_h,
                 (unsigned)expected_w, (unsigned)expected_h);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_WRONG_SIZE, d);
    }
    rc = ng_graph_check(data, len);
    if (rc != 0) {
        char d[48];
        snprintf(d, sizeof(d), "validation failed (ng_graph_check=%d)", rc);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_BAD_PACK, d);
    }
    rc = ng_graph_open(graph, data, len, expected_w, expected_h, 2u,
                       OPTI_LSFG4_RING_OPEN, OPTI_LSFG4_FIXED_ALIGN);
    if (rc != 0) {
        if (rc == -100) {
            return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                                  OPTI_LSFG4_ERR_WRONG_SIZE, "graph frame size mismatch");
        }
        {
            char d[48];
            snprintf(d, sizeof(d), "ng_graph_open=%d", rc);
            return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                                  OPTI_LSFG4_ERR_FIT, d);
        }
    }

    fixed_bytes = graph->fixed_bytes;
    if (fixed_bytes == 0u || fixed_bytes > OPTI_LSFG4_FIXED_MAX) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_FIT, "fixed part exceeds 16 MiB cap");
    }
    fixed_cap = lsfg_align_up_u64(fixed_bytes, OPTI_LSFG4_FIXED_ALIGN);
    work_raw = graph->images_bytes;
    work_bytes = lsfg_align_up_u64(work_raw ? work_raw : 1u, OPTI_LSFG4_FIXED_ALIGN);
    if (fixed_cap == 0u || work_bytes == 0u ||
        fixed_cap > UINT64_MAX - work_bytes) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_FIT, "graph memory size overflow");
    }
    for (li = 0u; li < graph->pack->list_count; ++li) {
        const struct ngp_list *l = &graph->lists[li];
        const uint32_t w = ng_graph_list_words(graph, li, 1);
        if (l->pass_count > passes) {
            passes = l->pass_count;
        }
        if (l->kind == NGP_REAL) {
            uint32_t add_max = 0u, al;
            for (al = 0u; al < graph->pack->list_count; ++al) {
                const struct ngp_list *la = &graph->lists[al];
                if (la->kind == NGP_ADDED_LIST) {
                    const uint32_t aw = ng_graph_list_words(graph, al, 1);
                    if (aw > add_max) {
                        add_max = aw;
                    }
                }
            }
            if (w + 2u * add_max > max_words) {
                max_words = w + 2u * add_max;
            }
        }
    }
    max_words += 32u;
    if (max_words > 32768u) {
        char d[48];
        snprintf(d, sizeof(d), "pack needs %u words > 32768", (unsigned)max_words);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_FIT, d);
    }

    info->fixed_raw_bytes  = fixed_bytes;
    info->fixed_alloc_bytes = fixed_cap;
    info->work_raw_bytes   = work_raw;
    info->work_bytes       = work_bytes;
    info->total_bytes      = fixed_cap + work_bytes;
    info->width            = expected_w;
    info->height           = expected_h;
    info->flow_scale       = flow_scale;
    info->passes           = passes;
    info->max_words        = max_words;
    info->max_adds         = 2u;
    return 0;
}

static int lsfg_read_file_bytes(const char *path, uint8_t **buf_out, uint32_t *len_out,
                                OptiLsfg4Reason *reason_out, char *detail_out,
                                size_t detail_cap) {
    FILE *f;
    uint8_t *buf = NULL;
    size_t n = 0u;
    void *raw = NULL;
    if (buf_out) { *buf_out = NULL; }
    if (len_out) { *len_out = 0u; }
    if (!path || !path[0]) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_NO_FILE, "pack path not set");
    }
    f = fopen(path, "rb");
    if (!f) {
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_NO_FILE, "pack missing");
    }
    if (posix_memalign(&raw, 16u,
                       (size_t)OPTI_LSFG4_PACK_FILE_MAX + 17u) != 0 || !raw) {
        fclose(f);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_ALLOC, "file read buffer allocation failed");
    }
    buf = (uint8_t *)raw;
    while (n <= (size_t)OPTI_LSFG4_PACK_FILE_MAX) {
        const size_t got = fread(buf + n, 1u,
                                 (size_t)OPTI_LSFG4_PACK_FILE_MAX + 1u - n, f);
        n += got;
        if (got == 0u) {
            break;
        }
    }
    if (ferror(f)) {
        fclose(f);
        free(buf);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_READ, "fread failed");
    }
    fclose(f);
    if (n > (size_t)OPTI_LSFG4_PACK_FILE_MAX) {
        free(buf);
        return lsfg_prep_fail(reason_out, detail_out, detail_cap,
                              OPTI_LSFG4_ERR_TOO_LARGE, "file exceeds 640 KiB limit");
    }
    if (buf_out) { *buf_out = buf; } else { free(buf); }
    if (len_out) { *len_out = (uint32_t)n; }
    return 0;
}

static int lsfg_open_and_place(OptiLsfg4 *s, const uint8_t *data, uint32_t len,
                               const uint8_t *allowed_hash, uint32_t frame_w, uint32_t frame_h,
                               uint64_t work_reserve, uint8_t *test_fixed, uint64_t test_fixed_cap,
                               uint8_t *test_work, uint64_t test_work_cap,
                               const char *cache_path) {
    OptiLsfg4BudgetInfo budget;
    OptiLsfg4Reason prep_reason = OPTI_LSFG4_ERR_NOT_READY;
    char prep_detail[96];
    uint8_t *file_copy = NULL;
    uint64_t fixed_bytes, fixed_cap, work_bytes;

    if (!s || !data || len == 0u) {
        return lsfg_fail(s, OPTI_LSFG4_ERR_NOT_READY, "no pack bytes");
    }
    if (len > OPTI_LSFG4_PACK_FILE_MAX) {
        if (cache_path) {
            lsfg_budget_cache_store_fail(cache_path);
        }
        return lsfg_fail(s, OPTI_LSFG4_ERR_TOO_LARGE, "file exceeds 640 KiB limit");
    }

    /* 1. Validate/check/open on an aligned private copy; helper performs all
     * pack validation on the CPU only before any GPU-visible allocation. */
    {
        void *p = NULL;
        if (posix_memalign(&p, 16u, (size_t)lsfg_up((uint64_t)len, 16u)) != 0 || !p) {
            return lsfg_fail(s, OPTI_LSFG4_ERR_ALLOC, "file copy allocation failed");
        }
        file_copy = (uint8_t *)p;
        memcpy(file_copy, data, len);
    }
    prep_detail[0] = '\0';
    if (lsfg_prepare_from_buffer(file_copy, len, allowed_hash, frame_w, frame_h,
                                 &s->graph, &budget, &prep_reason,
                                 prep_detail, sizeof(prep_detail)) != 0) {
        if (cache_path) {
            lsfg_budget_cache_store_fail(cache_path);
        }
        free(file_copy);
        memset(&s->graph, 0, sizeof(s->graph));
        return lsfg_fail(s, prep_reason, prep_detail);
    }
    if (cache_path) {
        lsfg_budget_cache_store_ok(cache_path, &budget);
    }
    s->file             = file_copy;
    s->file_bytes       = (uint32_t)len;
    s->graph_open       = 1;
    s->frame_w          = budget.width;
    s->frame_h          = budget.height;
    s->flow_scale       = budget.flow_scale;
    s->passes_per_frame = budget.passes;
    s->max_words        = budget.max_words;
    s->max_adds         = budget.max_adds;

    /* 2. Allocate and place the GPU fixed part only after structural checks. */
    fixed_bytes = budget.fixed_raw_bytes;
    fixed_cap   = budget.fixed_alloc_bytes;
    if (test_fixed) {
        if (test_fixed_cap < fixed_bytes ||
            !lsfg_fixed_reach(s, (uint64_t)(uintptr_t)test_fixed, fixed_bytes)) {
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_FIXED_VA, "test fixed buffer out of shader reach");
        }
        s->fixed_cpu   = test_fixed;
        s->fixed_bytes = fixed_bytes;
        s->fixed_cap   = fixed_cap;
        s->fixed_phys  = -1;
        s->fixed_owned = 0u;
    } else if (s->has_dmem && s->dmem.alloc_map) {
        uint64_t lo = 0u, hi = 0u;
        void   *va   = NULL;
        int64_t phys = -1;
        uint8_t owned = 0u;
        if (lsfg_fixed_bounds(s, &lo, &hi) != 0) {
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_FIXED_VA, "invalid shader address32_hi window");
        }
        /* The allocator owns hinted high-range scanning/retries inside [lo,hi);
         * a single bounded request avoids repeating the same failing mapping. */
        if (lsfg_dmem_alloc(s, fixed_cap, OPTI_LSFG4_FIXED_ALIGN, lo, hi,
                            &va, &phys, &owned) != 0 ||
            !lsfg_fixed_reach(s, (uint64_t)(uintptr_t)va, fixed_bytes)) {
            if (va) {
                lsfg_unmap_one(s, va, phys, fixed_cap, owned);
            }
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_FIXED_VA,
                             "no mapping inside pack shader address32_hi window");
        }
        s->fixed_cpu   = (uint8_t *)va;
        s->fixed_bytes = fixed_bytes;
        s->fixed_cap   = fixed_cap;
        s->fixed_phys  = phys;
        s->fixed_owned = owned;
    } else {
        void   *va   = NULL;
        int64_t phys = -1;
        uint8_t owned = 0u;
        if (lsfg_dmem_alloc(s, fixed_cap, OPTI_LSFG4_FIXED_ALIGN, 0u, 0u,
                            &va, &phys, &owned) != 0 ||
            !lsfg_fixed_reach(s, (uint64_t)(uintptr_t)va, fixed_bytes)) {
            if (va) {
                lsfg_unmap_one(s, va, phys, fixed_cap, owned);
            }
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_FIXED_VA, "host fixed buffer outside address range");
        }
        s->fixed_cpu   = (uint8_t *)va;
        s->fixed_bytes = fixed_bytes;
        s->fixed_cap   = fixed_cap;
        s->fixed_phys  = phys;
        s->fixed_owned = owned;
    }

    /* 3. Work images: check free headroom, allocate, clear and flush before first use. */
    work_bytes = budget.work_bytes;
    if (s->has_dmem && s->dmem.avail_bytes) {
        uint64_t free_bytes = 0u;
        if (s->dmem.avail_bytes(s->dmem.ctx, &free_bytes) == 0 &&
            free_bytes < work_bytes + work_reserve) {
            const uint64_t need_bytes = work_bytes + work_reserve;
            const uint64_t need_mib = (need_bytes + (UINT64_C(1) << 20) - 1u) >> 20;
            const uint64_t free_mib = free_bytes >> 20;
            char d[64];
            snprintf(d, sizeof(d), "out of memory: need %u MiB, free %u MiB",
                     (unsigned)need_mib, (unsigned)free_mib);
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_NO_MEMORY, d);
        }
    }
    if (test_work) {
        if (!test_work || test_work_cap < work_bytes || ((uintptr_t)test_work & (OPTI_LSFG4_FIXED_ALIGN - 1u)) != 0u) {
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_ALLOC, "test work buffer invalid");
        }
        s->work_cpu   = test_work;
        s->work_bytes = work_bytes;
        s->work_phys  = -1;
        s->work_owned = 0u;
    } else {
        void   *va   = NULL;
        int64_t phys = -1;
        uint8_t owned = 0u;
        if (lsfg_dmem_alloc(s, work_bytes, OPTI_LSFG4_FIXED_ALIGN, 0u, 0u,
                            &va, &phys, &owned) != 0) {
            lsfg_release_resources(s);
            return lsfg_fail(s, OPTI_LSFG4_ERR_ALLOC, "work image allocation failed");
        }
        s->work_cpu   = (uint8_t *)va;
        s->work_bytes = work_bytes;
        s->work_phys  = phys;
        s->work_owned = owned;
    }
    memset(s->work_cpu, 0, (size_t)work_bytes);
    opti_ps5vk_flush_cache(s->work_cpu, (size_t)work_bytes);

    if (ng_graph_place(&s->graph, s->fixed_cpu, (uint64_t)(uintptr_t)s->fixed_cpu,
                       (uint64_t)(uintptr_t)s->work_cpu) != 0) {
        lsfg_release_resources(s);
        return lsfg_fail(s, OPTI_LSFG4_ERR_FIXED_VA, "ng_graph_place rejected fixed/images placement");
    }
    opti_ps5vk_flush_cache(s->fixed_cpu, (size_t)s->fixed_bytes);

    s->reason = OPTI_LSFG4_OK;
    s->detail[0] = '\0';
    s->step_active = 0;
    s->force_restart = 0;
    s->next_ring_slot = 1u; /* first ng_graph_frame increments place to 1 */
    return 0;
}

static int lsfg_read_file(OptiLsfg4 *s, const char *path) {
    uint8_t *buf = NULL;
    uint32_t len = 0u;
    OptiLsfg4Reason reason = OPTI_LSFG4_ERR_NOT_READY;
    char detail[96];
    int rc;
    if (!s || !path || !path[0]) {
        return lsfg_fail(s, OPTI_LSFG4_ERR_NO_FILE, "pack path not set");
    }
    detail[0] = '\0';
    if (lsfg_read_file_bytes(path, &buf, &len, &reason, detail, sizeof(detail)) != 0) {
        lsfg_budget_cache_store_fail(path);
        return lsfg_fail(s, reason, detail);
    }
    rc = lsfg_open_and_place(s, buf, len, NULL, 0u, 0u,
                             OPTI_LSFG4_WORK_RESERVE, NULL, 0u, NULL, 0u, path);
    free(buf);
    return rc;
}

int opti_lsfg4_budget_probe_path(const char *path, OptiLsfg4BudgetInfo *out) {
    const char *p = (path && path[0]) ? path : opti_lsfg4_default_path();
    uint8_t *buf = NULL;
    uint32_t len = 0u;
    OptiLsfg4Reason reason = OPTI_LSFG4_ERR_NOT_READY;
    char detail[96];
    char dummy[96];
    struct ng_graph *graph;
    OptiLsfg4BudgetInfo info;
    int cacheable, rc;

    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (!p || !p[0]) {
        return -1;
    }
    cacheable = lsfg_cache_path_fits(p);
    if (cacheable && g_lsfg_budget_cache.valid &&
        strcmp(g_lsfg_budget_cache.path, p) == 0) {
        if (g_lsfg_budget_cache.ok) {
            if (out) {
                *out = g_lsfg_budget_cache.info;
            }
            return 0;
        }
        return -1;
    }
    detail[0] = '\0';
    dummy[0] = '\0';
    if (lsfg_read_file_bytes(p, &buf, &len, &reason, dummy, sizeof(dummy)) != 0) {
        if (cacheable) {
            lsfg_budget_cache_store_fail(p);
        }
        return -1;
    }
    graph = (struct ng_graph *)calloc(1u, sizeof(*graph));
    if (!graph) {
        free(buf);
        if (cacheable) {
            lsfg_budget_cache_store_fail(p);
        }
        return -1;
    }
    memset(&info, 0, sizeof(info));
    rc = lsfg_prepare_from_buffer(buf, len, NULL, 0u, 0u, graph, &info,
                                  &reason, detail, sizeof(detail));
    free(graph);
    free(buf);
    if (rc != 0) {
        if (cacheable) {
            lsfg_budget_cache_store_fail(p);
        }
        return -1;
    }
    if (cacheable) {
        lsfg_budget_cache_store_ok(p, &info);
    }
    if (out) {
        *out = info;
    }
    return 0;
}

int opti_lsfg4_load_path(OptiLsfg4 *s, const char *path) {
    if (!s) {
        return -1;
    }
    lsfg_release_resources(s);
    s->reason = OPTI_LSFG4_ERR_NOT_READY;
    snprintf(s->detail, sizeof(s->detail), "%s", lsfg_reason_name_raw(s->reason));
    return lsfg_read_file(s, (path && path[0]) ? path : opti_lsfg4_default_path());
}

int opti_lsfg4_load_bytes_for_test(OptiLsfg4 *s, const void *data, size_t len,
                                   const uint8_t *allowed_hash, uint32_t frame_w, uint32_t frame_h,
                                   uint64_t work_reserve, uint8_t *fixed_buf, uint64_t fixed_cap,
                                   uint8_t *work_buf, uint64_t work_cap) {
    if (!s) {
        return -1;
    }
    lsfg_release_resources(s);
    s->reason = OPTI_LSFG4_ERR_NOT_READY;
    snprintf(s->detail, sizeof(s->detail), "%s", lsfg_reason_name_raw(s->reason));
    if (!data || len == 0u || len > (size_t)OPTI_LSFG4_PACK_FILE_MAX) {
        return lsfg_fail(s, OPTI_LSFG4_ERR_TOO_LARGE, "pack length invalid");
    }
    return lsfg_open_and_place(s, (const uint8_t *)data, (uint32_t)len, allowed_hash,
                               frame_w ? frame_w : (allowed_hash ? OPTI_LSFG4_FRAME_W : 0u),
                               frame_h ? frame_h : (allowed_hash ? OPTI_LSFG4_FRAME_H : 0u),
                               work_reserve, fixed_buf, fixed_cap, work_buf, work_cap, NULL);
}

int opti_lsfg4_begin_step(OptiLsfg4 *s, uint64_t token, int restart, uint8_t hdr, uint32_t multiplier) {
    uint32_t states;
    if (!s || !opti_lsfg4_ready(s)) {
        return 0;
    }
    if (s->step_active && s->step_token == token && !restart && !s->force_restart) {
        return 1;
    }
    if (restart || s->force_restart) {
        if (s->steps_built > 0u) {
            s->restarts++;
        }
        ng_graph_restart(&s->graph);
        s->force_restart = 0;
    }
    states = s->graph.pack->states;
    s->step_state_before  = s->graph.state;
    s->step_frames_before = s->graph.frames;
    s->step_token         = token;
    s->step_hdr           = hdr;
    s->step_max_adds      = (multiplier >= 3u) ? 2u : 1u;
    if (s->step_max_adds > s->graph.slots) {
        s->step_max_adds = s->graph.slots;
    }
    if (s->step_max_adds == 0u) {
        s->step_max_adds = 1u;
    }
    s->step_state_after  = (s->step_state_before + states - 1u) % states;
    s->step_frames_after = (s->step_frames_before < 0xffffffffu) ? (s->step_frames_before + 1u) : s->step_frames_before;
    s->graph.state  = s->step_state_after;
    s->graph.frames = s->step_frames_after;
    s->step_variants = 0u;
    s->step_active   = 1;
    s->steps_built++;
    return 1;
}

void opti_lsfg4_abort_step(OptiLsfg4 *s) {
    if (!s) {
        return;
    }
    s->step_active   = 0;
    s->force_restart = 1;
}

uint32_t opti_lsfg4_emit_variant(OptiLsfg4 *s,
                                 uint64_t token,
                                 const struct ng_image *newer,
                                 const struct ng_image *older,
                                 const struct ng_image *added,
                                 uint32_t added_count,
                                 uint32_t *dst_words,
                                 uint32_t max_words,
                                 uint32_t *adds_out) {
    struct ng_graph_io io;
    float phase[2];
    uint32_t slot, count, n, i, words = 0u;
    struct ng_words w;
    const struct ng_image *scratch;
    if (adds_out) {
        *adds_out = 0u;
    }
    if (!s || !opti_lsfg4_ready(s) || !s->step_active || s->step_token != token ||
        !newer || !older || !added || !dst_words || max_words == 0u) {
        return 0u;
    }
    count = added_count;
    if (count == 0u) count = 1u;
    if (count > s->step_max_adds) count = s->step_max_adds;
    if (count > 2u) count = 2u;
    if (count > s->graph.slots) count = s->graph.slots;
    if (count == 0u) {
        return 0u;
    }
    if (s->step_variants >= s->graph.ring) {
        return 0u;
    }

    memset(&io, 0, sizeof(io));
    if (count == 2u) {
        phase[0] = 1.0f / 3.0f;
        phase[1] = 2.0f / 3.0f;
    } else {
        phase[0] = 0.5f;
    }
    scratch = (s->step_frames_before == 0u && count > 1u) ? &added[1] : &added[0];
    io.newer   = newer;
    io.older   = older;
    io.scratch = scratch;
    io.added   = added;
    io.phase   = phase;
    io.count   = count;

    slot = s->next_ring_slot % s->graph.ring;
    s->next_ring_slot = (slot + 1u) % s->graph.ring;
    s->graph.state  = s->step_state_before;
    s->graph.frames = s->step_frames_before;
    s->graph.place  = (slot + s->graph.ring - 1u) % s->graph.ring;
    n = ng_graph_frame(&s->graph, s->fixed_cpu, (uint64_t)(uintptr_t)s->fixed_cpu, &io);
    if (n == 0u) {
        s->graph.state  = s->step_state_after;
        s->graph.frames = s->step_frames_after;
        return 0u;
    }
    w.at = dst_words;
    w.end = dst_words + max_words;
    w.overflow = 0;
    for (i = 0u; i < n; ++i) {
        if (ng_graph_emit(&s->graph, (uint64_t)(uintptr_t)s->fixed_cpu, i, &w, 1) != 0 ||
            w.overflow || w.at > w.end) {
            s->graph.state  = s->step_state_after;
            s->graph.frames = s->step_frames_after;
            return 0u;
        }
    }
    words = (uint32_t)(w.at - dst_words);
    if (adds_out) {
        *adds_out = ng_graph_adds(&s->graph);
    }
    opti_ps5vk_flush_cache(s->fixed_cpu + s->graph.ring_at +
                               (uint64_t)s->graph.place * s->graph.ring_step,
                           (size_t)s->graph.ring_step);
    s->step_variants++;
    s->graph.state  = s->step_state_after;
    s->graph.frames = s->step_frames_after;
    s->graph.place  = slot;
    return words;
}
