/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room Direct-Memory compile heap & dedicated worker-thread stack helper
 * for the Prism5 injectable in-process PS5 GPU module.
 *
 * Prevents CE-108255-1 (SIGSEGV) during libps5vk / Mesa NIR+ACO shader
 * compilation inside memory-tight PS5 games (e.g. Base PS5 GTA VI):
 *  1. 36 MiB Large Pool (>= 256 KiB, 16 KiB-aligned, best-fit extent reuse with
 *     immediate coalescing) serves and reuses ONE 32 MiB libps5vk compiler stack
 *     across unlimited vkCreateComputePipelines() calls with zero leak.
 *  2. 28 MiB Scoped Compile-Time Small-Block Arena (< 256 KiB, segregated size
 *     classes 16 B..256 KiB + bump fallback, auto-reset when live == 0) active
 *     whenever process-global atomic compile_scope > 0 (covering child compiler
 *     pthreads) AND as an automatic OOM fallback if system malloc returns NULL.
 *  3. Dedicated 2 MiB Direct-Memory worker stack (separate mapping) with strict
 *     from_worker_thread detach lifetime safety.
 *
 * Pure C11, zero libm imports, and fully host-testable under ASan/UBSan via
 * OptiModuleHeapSysOps / OptiWorkerStackOps.
 */

#ifndef OPTI_MODULE_HEAP_H
#define OPTI_MODULE_HEAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_MOD_HEAP_TOTAL_BYTES           (64u * 1024u * 1024u) /* 64 MiB DM chunk (abundant) */
#define OPTI_MOD_HEAP_LARGE_BYTES           (36u * 1024u * 1024u) /* 36 MiB large pool */
#define OPTI_MOD_HEAP_ARENA_BYTES           (28u * 1024u * 1024u) /* 28 MiB small arena */
#define OPTI_MOD_HEAP_COMPACT_TOTAL_BYTES   (40u * 1024u * 1024u) /* 40 MiB Base PS5 tight tier */
#define OPTI_MOD_HEAP_COMPACT_LARGE_BYTES   (32u * 1024u * 1024u) /* 32 MiB large + 8 MiB arena */
#define OPTI_MOD_HEAP_TIER_FULL_MIN_FREE    (UINT64_C(450) << 20) /* >= 450 MiB free -> 64 MiB */
#define OPTI_MOD_HEAP_TIER_COMPACT_MIN_FREE (UINT64_C(224) << 20) /* 224..449 MiB -> 40 MiB; <224 -> 0 */
#define OPTI_MOD_HEAP_LARGE_MIN             (256u * 1024u)        /* >= 256 KiB -> large pool */
#define OPTI_MOD_HEAP_PAGE_SIZE             (16u * 1024u)         /* 16 KiB PS5 page */
#define OPTI_MOD_HEAP_LARGE_MAX_EXTENTS     64u
#define OPTI_MOD_HEAP_ARENA_CLASSES         100u
#define OPTI_MOD_HEAP_WORKER_STACK_BYTES    (2u * 1024u * 1024u)  /* 2 MiB worker stack */

typedef struct OptiModuleHeapSysOps {
    void *(*sys_malloc)(size_t size, void *ctx);
    void  (*sys_free)(void *ptr, void *ctx);
    void *(*sys_calloc)(size_t n, size_t size, void *ctx);
    void *(*sys_realloc)(void *ptr, size_t size, void *ctx);
    int   (*sys_posix_memalign)(void **memptr, size_t alignment, size_t size, void *ctx);
    void  *ctx;
} OptiModuleHeapSysOps;

typedef struct OptiModuleHeapLargeExtent {
    size_t  off;
    size_t  cap;
    uint8_t in_use;
    uint8_t _pad[7];
} OptiModuleHeapLargeExtent;

typedef struct OptiModuleHeapStats {
    uint8_t  ready;
    uint8_t  accepting;
    uint8_t  skipped_unmap_live;
    uint8_t  _pad;
    uint32_t large_live_count;
    uint32_t large_allocs;
    uint32_t large_reuses;
    uint32_t arena_live_count;
    uint32_t arena_resets;
    uint32_t oom_fallbacks;
    size_t   chunk_bytes;
    size_t   large_live_bytes;
    size_t   large_peak_bytes;
    size_t   arena_used_bytes;
    size_t   arena_live_bytes;
    size_t   arena_peak_bytes;
} OptiModuleHeapStats;

typedef struct OptiModuleHeap {
    volatile char             lock;
    uint8_t                   ready;
    uint8_t                   accepting;
    uint8_t                   skipped_unmap_live;
    volatile int              compile_scope;

    uint8_t                  *chunk_base;
    size_t                    chunk_bytes;
    int64_t                   chunk_phys;
    uint64_t                  fn_release_direct;
    uint8_t                   owns_ps5_dm;
    uint8_t                   _pad0[7];

    /* 36 MiB Large Pool (best-fit coalescing extent table) */
    uint8_t                  *large_base;
    size_t                    large_bytes;
    OptiModuleHeapLargeExtent extents[OPTI_MOD_HEAP_LARGE_MAX_EXTENTS];
    uint32_t                  extent_count;
    uint32_t                  large_live_count;
    uint32_t                  large_allocs;
    uint32_t                  large_reuses;
    size_t                    large_live_bytes;
    size_t                    large_peak_bytes;

    /* 28 MiB Scoped Compile-Time Small-Block Arena */
    uint8_t                  *arena_base;
    size_t                    arena_bytes;
    size_t                    arena_used;
    size_t                    arena_live_bytes;
    size_t                    arena_peak_bytes;
    uint32_t                  arena_live_count;
    uint32_t                  arena_resets;
    uint32_t                  oom_fallbacks;
    void                     *arena_free[OPTI_MOD_HEAP_ARENA_CLASSES];

    OptiModuleHeapSysOps      sys;
} OptiModuleHeap;

/* Reusable Direct-Memory worker stack handle (kept separate from 64 MiB compile chunk) */
typedef struct OptiWorkerStackOps {
    int  (*alloc_stack)(size_t bytes, void **va_out, int64_t *phys_out, void *ctx);
    void (*free_stack)(void *va, int64_t phys, size_t bytes, void *ctx);
    void *ctx;
} OptiWorkerStackOps;

typedef struct OptiWorkerStack {
    void               *va;
    int64_t             phys;
    size_t              bytes;
    uint64_t            fn_release_direct;
    uint8_t             active;
    uint8_t             uses_ps5_dm;
    uint8_t             _pad[6];
    OptiWorkerStackOps  ops;
} OptiWorkerStack;

/* Instance API (unit-testable on host with mock backing memory & mock sys ops) */
int   opti_mod_heap_init_buffer(OptiModuleHeap             *h,
                                void                       *backing_mem,
                                size_t                      backing_bytes,
                                size_t                      large_bytes,
                                const OptiModuleHeapSysOps *sys_ops);
int   opti_mod_heap_shutdown_instance(OptiModuleHeap *h);
void  opti_mod_heap_scope(OptiModuleHeap *h, int delta);
void *opti_mod_heap_malloc(OptiModuleHeap *h, size_t size);
void  opti_mod_heap_free(OptiModuleHeap *h, void *ptr);
void *opti_mod_heap_calloc(OptiModuleHeap *h, size_t n, size_t size);
void *opti_mod_heap_realloc(OptiModuleHeap *h, void *ptr, size_t size);
int   opti_mod_heap_posix_memalign(OptiModuleHeap *h, void **memptr, size_t alignment, size_t size);
void *opti_mod_heap_aligned_alloc(OptiModuleHeap *h, size_t alignment, size_t size);
void  opti_mod_heap_stats(OptiModuleHeap *h, OptiModuleHeapStats *out);

/* Pure C11 adaptive tier selection & idle trim (host-testable!) */
uint32_t opti_module_heap_select_tier(uint64_t free_bytes,
                                      int      free_known,
                                      size_t  *total_bytes_out,
                                      size_t  *large_bytes_out);
int      opti_module_heap_can_reinit_compact(uint64_t free_bytes, int free_known);
int      opti_mod_heap_trim_idle_instance(OptiModuleHeap *h, size_t *trimmed_bytes_out);

/* Process-global PS5 Direct-Memory compile heap singleton */
void     opti_module_heap_set_prefer_high_band(int enable);
uint32_t opti_module_heap_build_search_starts(int64_t total,
                                              size_t  bytes,
                                              int     prefer_high_band,
                                              int64_t out_starts[3]);
int      opti_module_heap_init_ps5_adaptive(uint64_t fn_alloc_direct,
                                            uint64_t fn_map_direct,
                                            uint64_t fn_release_direct,
                                            uint64_t dmem_total_bytes,
                                            uint64_t free_bytes,
                                            int      free_known);
int      opti_module_heap_init_ps5(uint64_t fn_alloc_direct,
                                   uint64_t fn_map_direct,
                                   uint64_t fn_release_direct,
                                   uint64_t dmem_total_bytes);
int      opti_module_heap_trim_idle(void);
uint32_t opti_module_heap_current_mib(void);
int      opti_module_heap_shutdown(void);
void     opti_module_heap_compile_scope(int delta);
void     opti_module_heap_get_stats(OptiModuleHeapStats *out);

/* Dedicated 2 MiB worker stack lifecycle (enforces from_worker_thread safety!) */
int   opti_worker_stack_alloc(OptiWorkerStack          *stk,
                              size_t                    bytes,
                              uint64_t                  fn_alloc_direct,
                              uint64_t                  fn_map_direct,
                              uint64_t                  fn_release_direct,
                              uint64_t                  dmem_total_bytes,
                              const OptiWorkerStackOps *mock_ops);
/* Returns 1 if unmapped/released, 0 if intentionally deferred (from_worker_thread != 0 or inactive). */
int   opti_worker_stack_release(OptiWorkerStack *stk, int from_worker_thread);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_MODULE_HEAP_H */
