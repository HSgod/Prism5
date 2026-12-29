/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-fgng graph-pack runner, GPL-3.0-or-later)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Optional LSFG 4 frame generator backed by a user-supplied, SHA-256
 * allow-listed graph pack (/data/prism5/lsfg4.ngp). Prism5 carries no
 * Lossless Scaling code, DLL, shader, or pack; only the generic graph-pack
 * runner and validation logic live here.
 */
#ifndef OPTI_GPU_FG_LSFG4_H
#define OPTI_GPU_FG_LSFG4_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_config.h"
#include "../../third_party/ps5-fgng/gpu/ng_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_LSFG4_FRAME_W          3840u /* Reference pack dimensions; runtime uses loaded pack size */
#define OPTI_LSFG4_FRAME_H          2160u
#define OPTI_LSFG4_PACK_COUNT       228u  /* 3 sizes x Flow Scale 25..100 verified hashes */
#define OPTI_LSFG4_FLOW_SCALE_MIN   25u
#define OPTI_LSFG4_FLOW_SCALE_MAX   100u
#define OPTI_LSFG4_PACK_SHA256_BYTES 32u
#define OPTI_LSFG4_PACK_FILE_MAX    (640u * 1024u)
#define OPTI_LSFG4_WORK_RESERVE     (UINT64_C(64) << 20)
#define OPTI_LSFG4_FIXED_MIN        (UINT64_C(64) * 1024u)
#define OPTI_LSFG4_FIXED_MAX        (16u * 1024u * 1024u)
/* Conservative scheduler fallback only when no verified pack can be probed. */
#define OPTI_LSFG4_FALLBACK_BUDGET_BYTES (UINT64_C(68) << 20)

#ifdef __PROSPERO__
#define OPTI_LSFG4_DEFAULT_PATH     "/data/prism5/lsfg4.ngp"
#else
#define OPTI_LSFG4_DEFAULT_PATH     "./prism5_data/lsfg4.ngp"
#endif

/* Minimal Direct Memory abstraction supplied by the in-process module on PS5.
 * Host builds leave this NULL and use ordinary aligned heap buffers. */
typedef struct OptiGpuDmemOps {
    void    *ctx;
    int32_t (*avail_bytes)(void *ctx, uint64_t *out_free);
    /* min_va/max_va == 0: any GPU-visible mapping is acceptable (work images).
     * min_va/max_va != 0: the returned VA range must lie completely inside
     * [min_va, max_va) (graph fixed part inside the pack shaders' 32-bit range). */
    int32_t (*alloc_map)(void *ctx, uint64_t bytes, uint64_t align,
                         uint64_t min_va, uint64_t max_va,
                         int64_t *phys_out, void **va_out);
    void    (*unmap_release)(void *ctx, int64_t phys, void *va, uint64_t bytes);
} OptiGpuDmemOps;

/* Hardware-independent fixed-window mapper. The PS5 module supplies kernel
 * callbacks; host tests supply synthetic ones. It scans for a free VA hole
 * inside [lo, hi), retries distinct hints with MAP_FIXED|NO_OVERWRITE (0x90)
 * and advisory hint (0), validates every returned range strictly, unmaps
 * out-of-range results, and allocates physical Direct Memory in several
 * alignments/types without repeating the same failing mapping. */
typedef struct OptiLsfg4MapCallbacks {
    void   *ctx;
    /* Returns 0 with the existing VMA span [start,end) and protection when
     * addr lies inside a mapped/reserved range; non-zero when unmapped.
     * NULL means protection queries are unavailable (bounded blind scan). */
    int32_t (*query_span)(void *ctx, uint64_t addr,
                          uint64_t *start, uint64_t *end, uint32_t *prot);
    int32_t (*alloc_phys)(void *ctx, uint64_t bytes, uint64_t align,
                          int32_t type, int64_t *phys_out);
    int32_t (*map_direct)(void *ctx, void **va, uint64_t bytes,
                          int32_t prot, int32_t flags, int64_t phys,
                          uint64_t align);
    void    (*release_phys)(void *ctx, int64_t phys, uint64_t bytes);
    void    (*unmap)(void *ctx, void *va, uint64_t bytes);
} OptiLsfg4MapCallbacks;

int        opti_lsfg4_map_in_range(const OptiLsfg4MapCallbacks *ops,
                                   uint64_t bytes,
                                   uint64_t align,
                                   uint64_t lo,
                                   uint64_t hi,
                                   int64_t *phys_out,
                                   void **va_out);

typedef enum OptiLsfg4Reason {
    OPTI_LSFG4_OK = 0,
    OPTI_LSFG4_ERR_NOT_READY,
    OPTI_LSFG4_ERR_NO_FILE,
    OPTI_LSFG4_ERR_READ,
    OPTI_LSFG4_ERR_TOO_LARGE,
    OPTI_LSFG4_ERR_UNTRUSTED_HASH,
    OPTI_LSFG4_ERR_BAD_PACK,
    OPTI_LSFG4_ERR_WRONG_SIZE,
    OPTI_LSFG4_ERR_FIT,
    OPTI_LSFG4_ERR_FIXED_VA,
    OPTI_LSFG4_ERR_NO_MEMORY,
    OPTI_LSFG4_ERR_ALLOC,
    OPTI_LSFG4_ERR_BLOCK
} OptiLsfg4Reason;

typedef struct OptiLsfg4 OptiLsfg4;

/* One locally verified pack identity from Swordpdf's public LSFG 4 builder
 * manifest (GPL-3.0-or-later). The table stores only SHA-256, graph frame
 * dimensions, and Flow Scale; packs/DLLs are never bundled or fetched. */
typedef struct OptiLsfg4PackInfo {
    uint8_t  sha256[OPTI_LSFG4_PACK_SHA256_BYTES];
    uint32_t width;
    uint32_t height;
    uint32_t flow_scale;
} OptiLsfg4PackInfo;

uint32_t opti_lsfg4_pack_count(void);
int      opti_lsfg4_pack_get(uint32_t index, OptiLsfg4PackInfo *out);
int      opti_lsfg4_pack_find(const uint8_t sha256[OPTI_LSFG4_PACK_SHA256_BYTES],
                              OptiLsfg4PackInfo *out);

/* Verified, CPU-only memory requirement of one pack layout. All byte counts
 * mirror the real loader allocations; fixed_alloc_bytes/work_bytes include the
 * 64 KiB GPU-visible allocation alignment. No GPU memory is allocated here. */
typedef struct OptiLsfg4BudgetInfo {
    uint64_t fixed_raw_bytes;
    uint64_t fixed_alloc_bytes;
    uint64_t work_raw_bytes;
    uint64_t work_bytes;
    uint64_t total_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t flow_scale;
    uint32_t passes;
    uint32_t max_words;
    uint32_t max_adds;
} OptiLsfg4BudgetInfo;

const char *opti_lsfg4_default_path(void);
/* Probe/caches the verified pack requirement for scheduler decisions. File I/O
 * happens only on first probe for a path or after explicit cache reset; repeated
 * calls are pure cached-memory reads. Returns 0 for a valid pack, -1 otherwise. */
int        opti_lsfg4_budget_probe_path(const char *path, OptiLsfg4BudgetInfo *out);
void       opti_lsfg4_budget_cache_reset(void);

OptiLsfg4 *opti_lsfg4_create(const OptiGpuDmemOps *dmem);
void       opti_lsfg4_destroy(OptiLsfg4 *s);

int        opti_lsfg4_load_path(OptiLsfg4 *s, const char *path);
int        opti_lsfg4_load_bytes_for_test(OptiLsfg4 *s,
                                          const void *data,
                                          size_t len,
                                          const uint8_t *allowed_hash,
                                          uint32_t frame_w,
                                          uint32_t frame_h,
                                          uint64_t work_reserve,
                                          uint8_t *fixed_buf,
                                          uint64_t fixed_cap,
                                          uint8_t *work_buf,
                                          uint64_t work_cap);
int        opti_lsfg4_ready(const OptiLsfg4 *s);
OptiLsfg4Reason opti_lsfg4_reason(const OptiLsfg4 *s);
const char *opti_lsfg4_reason_name(OptiLsfg4Reason reason);
void       opti_lsfg4_format_status(const OptiLsfg4 *s, char *buf, size_t cap);

uint32_t   opti_lsfg4_frame_width(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_frame_height(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_flow_scale(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_graph_passes(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_max_words(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_max_adds(const OptiLsfg4 *s);
uint64_t   opti_lsfg4_work_bytes(const OptiLsfg4 *s);
uint64_t   opti_lsfg4_fixed_bytes(const OptiLsfg4 *s);
/* Actual GPU-visible bytes owned by this loaded instance (aligned fixed+work). */
uint64_t   opti_lsfg4_alloc_bytes(const OptiLsfg4 *s);
uint32_t   opti_lsfg4_file_bytes(const OptiLsfg4 *s);
void       opti_lsfg4_run_stats(const OptiLsfg4 *s, uint64_t *steps, uint64_t *restarts);

#ifndef __PROSPERO__
/* Host-test seams for synthetic path probes/re-init and cache invalidation. */
void       opti_lsfg4_test_set_default_path(const char *path);
void       opti_lsfg4_test_set_allowed_pack(const uint8_t sha256[OPTI_LSFG4_PACK_SHA256_BYTES],
                                            uint32_t width, uint32_t height, uint32_t flow_scale);
void       opti_lsfg4_test_clear_allowed_pack(void);
#endif

/* One logical real frame can have several swapchain-buffer/scanout-rotation
 * variants. begin_step snapshots the graph state and advances it once; every
 * emit_variant call uses its own ring place but the same logical history. */
int        opti_lsfg4_begin_step(OptiLsfg4 *s,
                                 uint64_t token,
                                 int restart,
                                 uint8_t hdr,
                                 uint32_t multiplier);
void       opti_lsfg4_abort_step(OptiLsfg4 *s);
uint32_t   opti_lsfg4_emit_variant(OptiLsfg4 *s,
                                   uint64_t token,
                                   const struct ng_image *newer,
                                   const struct ng_image *older,
                                   const struct ng_image *added,
                                   uint32_t added_count,
                                   uint32_t *dst_words,
                                   uint32_t max_words,
                                   uint32_t *adds_out);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_GPU_FG_LSFG4_H */
