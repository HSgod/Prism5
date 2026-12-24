/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room Direct-Memory compile heap & dedicated worker-thread stack for
 * Prism5's injectable PS5 GPU module (adapted from ps5-vicefx Direct-Memory
 * compile arena concept, GPL-3.0).
 *
 * Strictly zero libm imports, lock-safe under multi-threaded Mesa/ACO shader
 * compilation, and host unit-testable with mock backing buffers & mock libc ops.
 */

#include "module_heap.h"

#include <string.h>

#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
#include "core/core_internal.h"
#endif

#define OPTI_ARENA_MAGIC      0xA7E4u
#define OPTI_ARENA_FREE_MAGIC 0xDFEEu

typedef struct OptiArenaHdr {
    uint32_t cap;
    uint16_t cls;
    uint16_t magic;
    uint64_t pad;
} OptiArenaHdr;

_Static_assert(sizeof(OptiArenaHdr) == 16u, "OptiArenaHdr must be 16 bytes for 16B alignment");

typedef int32_t (*OptiHeapAllocDirectFn)(int64_t, int64_t, size_t, size_t, int, int64_t *);
typedef int32_t (*OptiHeapMapDirectFn)(void **, size_t, int, int, int64_t, size_t);
typedef int32_t (*OptiHeapReleaseDirectFn)(int64_t, size_t);

#ifdef __PROSPERO__
extern int64_t sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t *)
    __attribute__((weak));
extern int32_t sceKernelMapDirectMemory(void **, size_t, int, int, int64_t, size_t)
    __attribute__((weak));
extern int32_t sceKernelReleaseDirectMemory(int64_t, size_t) __attribute__((weak));
extern int32_t sceKernelMunmap(void *, size_t) __attribute__((weak));
#endif

static OptiModuleHeap g_mod_heap;

static void heap_lock(OptiModuleHeap *h) {
    while (__atomic_test_and_set(&h->lock, __ATOMIC_ACQUIRE)) {
        /* spin */
    }
}

static void heap_unlock(OptiModuleHeap *h) {
    __atomic_clear(&h->lock, __ATOMIC_RELEASE);
}

static size_t align_up_sz(size_t v, size_t align) {
    if (align <= 1u) {
        return v;
    }
    if (v > ((size_t)-1) - (align - 1u)) {
        return 0u; /* overflow */
    }
    return (v + align - 1u) & ~(align - 1u);
}

static int is_pow2_sz(size_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

/* =========================================================================
 * Segregated Size Classes (16 B..1024 B in 16 B steps, then 1/4-pow2 -> 256 KiB)
 * ========================================================================= */
static uint32_t arena_size_class(size_t size, size_t *cap_out) {
    unsigned msb;
    size_t   step;
    size_t   cap;

    if (size <= 1024u) {
        const size_t k = (size > 0u) ? ((size + 15u) >> 4u) : 1u;
        *cap_out = k << 4u;
        return (uint32_t)k; /* 1..64 */
    }
    msb  = 63u - (unsigned)__builtin_clzll((unsigned long long)(size - 1u));
    step = (size_t)1u << (msb - 2u);
    cap  = (size + step - 1u) & ~(step - 1u);
    *cap_out = cap;
    return 64u + (msb - 10u) * 4u + (uint32_t)((cap >> (msb - 2u)) - 4u); /* 65..96 */
}

static int ptr_in_range(const void *p, const uint8_t *base, size_t bytes) {
    const uintptr_t pv = (uintptr_t)p;
    const uintptr_t bv = (uintptr_t)base;
    return (base != NULL && bytes > 0u && pv >= bv && (pv - bv) < bytes) ? 1 : 0;
}

/* =========================================================================
 * Large Pool (36 MiB, >= 256 KiB, best-fit coalescing extent allocator)
 * ========================================================================= */
static void large_coalesce_locked(OptiModuleHeap *h) {
    uint32_t i = 0u;
    while (i + 1u < h->extent_count) {
        if (!h->extents[i].in_use && !h->extents[i + 1u].in_use &&
            h->extents[i].off + h->extents[i].cap == h->extents[i + 1u].off) {
            h->extents[i].cap += h->extents[i + 1u].cap;
            if (i + 2u < h->extent_count) {
                memmove(&h->extents[i + 1u], &h->extents[i + 2u],
                        (size_t)(h->extent_count - (i + 2u)) * sizeof(h->extents[0]));
            }
            h->extent_count--;
        } else {
            i++;
        }
    }
}

static void *large_alloc(OptiModuleHeap *h, size_t size, size_t align) {
    size_t   eff_align;
    size_t   need;
    uint32_t best_idx = OPTI_MOD_HEAP_LARGE_MAX_EXTENTS;
    size_t   best_cap = (size_t)-1;
    size_t   best_lead = 0u;
    void    *ret = NULL;
    uint32_t i;

    if (!h || !__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&h->accepting, __ATOMIC_RELAXED)) {
        return NULL;
    }
    if (size == 0u) {
        size = 1u;
    }
    eff_align = is_pow2_sz(align) && align > OPTI_MOD_HEAP_PAGE_SIZE
                    ? align
                    : OPTI_MOD_HEAP_PAGE_SIZE;
    need = align_up_sz(size, OPTI_MOD_HEAP_PAGE_SIZE);
    if (need == 0u) {
        return NULL;
    }

    heap_lock(h);
    if (!h->ready || !h->accepting || !h->large_base || need > h->large_bytes) {
        heap_unlock(h);
        return NULL;
    }

    for (i = 0u; i < h->extent_count; ++i) {
        const OptiModuleHeapLargeExtent *e = &h->extents[i];
        uintptr_t raw_va;
        uintptr_t al_va;
        size_t    lead;
        if (e->in_use || e->cap < need) {
            continue;
        }
        raw_va = (uintptr_t)h->large_base + e->off;
        al_va  = (raw_va + eff_align - 1u) & ~(eff_align - 1u);
        if (al_va < raw_va) {
            continue;
        }
        lead = (size_t)(al_va - raw_va);
        if (lead > e->cap || (e->cap - lead) < need) {
            continue;
        }
        if (e->cap < best_cap) {
            best_cap  = e->cap;
            best_idx  = i;
            best_lead = lead;
        }
    }

    if (best_idx < h->extent_count) {
        uint32_t idx = best_idx;
        size_t   trail;

        /* Split leading alignment gap if present and extent table has room */
        if (best_lead > 0u) {
            if (h->extent_count >= OPTI_MOD_HEAP_LARGE_MAX_EXTENTS) {
                heap_unlock(h);
                return NULL;
            }
            memmove(&h->extents[idx + 1u], &h->extents[idx],
                    (size_t)(h->extent_count - idx) * sizeof(h->extents[0]));
            h->extent_count++;
            h->extents[idx].cap       = best_lead;
            h->extents[idx].in_use    = 0u;
            h->extents[idx + 1u].off += best_lead;
            h->extents[idx + 1u].cap -= best_lead;
            idx++;
        }

        /* Split trailing slack (>= 16 KiB) if extent table has room */
        trail = h->extents[idx].cap - need;
        if (trail >= OPTI_MOD_HEAP_PAGE_SIZE &&
            h->extent_count < OPTI_MOD_HEAP_LARGE_MAX_EXTENTS) {
            memmove(&h->extents[idx + 2u], &h->extents[idx + 1u],
                    (size_t)(h->extent_count - (idx + 1u)) * sizeof(h->extents[0]));
            h->extent_count++;
            h->extents[idx + 1u].off    = h->extents[idx].off + need;
            h->extents[idx + 1u].cap    = trail;
            h->extents[idx + 1u].in_use = 0u;
            h->extents[idx].cap         = need;
        }

        h->extents[idx].in_use = 1u;
        if (h->large_allocs > 0u) {
            h->large_reuses++;
        }
        h->large_allocs++;
        h->large_live_count++;
        h->large_live_bytes += h->extents[idx].cap;
        if (h->large_live_bytes > h->large_peak_bytes) {
            h->large_peak_bytes = h->large_live_bytes;
        }
        ret = (void *)(h->large_base + h->extents[idx].off);
    }

    heap_unlock(h);
    return ret;
}

static size_t large_query_cap_locked(const OptiModuleHeap *h, const void *ptr, uint32_t *idx_out) {
    uint32_t i;
    size_t   off;
    if (!ptr_in_range(ptr, h->large_base, h->large_bytes)) {
        return 0u;
    }
    off = (size_t)((const uint8_t *)ptr - h->large_base);
    for (i = 0u; i < h->extent_count; ++i) {
        if (h->extents[i].in_use && h->extents[i].off == off) {
            if (idx_out) {
                *idx_out = i;
            }
            return h->extents[i].cap;
        }
    }
    return 0u;
}

static int large_free(OptiModuleHeap *h, void *ptr) {
    uint32_t idx = 0u;
    size_t   cap;

    if (!h || !ptr) {
        return 0;
    }
    heap_lock(h);
    if (!ptr_in_range(ptr, h->large_base, h->large_bytes)) {
        heap_unlock(h);
        return 0;
    }
    cap = large_query_cap_locked(h, ptr, &idx);
    if (cap > 0u) {
        h->extents[idx].in_use = 0u;
        if (h->large_live_count > 0u) {
            h->large_live_count--;
        }
        if (h->large_live_bytes >= cap) {
            h->large_live_bytes -= cap;
        } else {
            h->large_live_bytes = 0u;
        }
        large_coalesce_locked(h);
    }
    heap_unlock(h);
    /* Always claim pointer in large_base range so Sony libc free() NEVER sees a DM pointer */
    return 1;
}

/* =========================================================================
 * Scoped Compile-Time Small-Block Arena (28 MiB, < 256 KiB)
 * ========================================================================= */
static void *arena_alloc(OptiModuleHeap *h, size_t size) {
    size_t   cap = 0u;
    uint32_t cls;
    void    *p = NULL;

    if (!h || !__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&h->accepting, __ATOMIC_RELAXED) ||
        size >= OPTI_MOD_HEAP_LARGE_MIN) {
        return NULL;
    }

    cls = arena_size_class(size, &cap);
    if (cls >= OPTI_MOD_HEAP_ARENA_CLASSES) {
        return NULL;
    }

    heap_lock(h);
    if (!h->ready || !h->accepting || !h->arena_base) {
        heap_unlock(h);
        return NULL;
    }

    p = h->arena_free[cls];
    if (p) {
        OptiArenaHdr *hdr = ((OptiArenaHdr *)p) - 1;
        h->arena_free[cls] = *(void **)p;
        hdr->magic         = OPTI_ARENA_MAGIC;
        cap                = (size_t)hdr->cap;
    } else if (h->arena_used + sizeof(OptiArenaHdr) + cap <= h->arena_bytes) {
        OptiArenaHdr *hdr = (OptiArenaHdr *)(void *)(h->arena_base + h->arena_used);
        h->arena_used += sizeof(OptiArenaHdr) + cap;
        hdr->cap   = (uint32_t)cap;
        hdr->cls   = (uint16_t)cls;
        hdr->magic = OPTI_ARENA_MAGIC;
        hdr->pad   = 0u;
        p          = (void *)(hdr + 1);
    } else {
        /* Fallback: borrow a free block from a larger class (pass 0: <= 4x + 4 KiB; pass 1: any) */
        int pass;
        for (pass = 0; pass < 2 && !p; ++pass) {
            uint32_t c;
            for (c = cls + 1u; c < OPTI_MOD_HEAP_ARENA_CLASSES && !p; ++c) {
                void         *b = h->arena_free[c];
                OptiArenaHdr *bh;
                if (!b) {
                    continue;
                }
                bh = ((OptiArenaHdr *)b) - 1;
                if (pass == 0 && (size_t)bh->cap > cap * 4u + 4096u) {
                    break;
                }
                h->arena_free[c] = *(void **)b;
                bh->magic        = OPTI_ARENA_MAGIC;
                p                = b;
                cap              = (size_t)bh->cap;
            }
        }
    }

    if (p) {
        h->arena_live_count++;
        h->arena_live_bytes += cap;
        if (h->arena_live_bytes > h->arena_peak_bytes) {
            h->arena_peak_bytes = h->arena_live_bytes;
        }
    }
    heap_unlock(h);
    return p;
}

static size_t arena_query_cap_locked(const OptiModuleHeap *h, const void *ptr) {
    const uint8_t      *q = (const uint8_t *)ptr;
    const OptiArenaHdr *hdr;
    if (!h->arena_base || h->arena_used < sizeof(OptiArenaHdr)) {
        return 0u;
    }
    if (q < h->arena_base + sizeof(OptiArenaHdr) ||
        q >= h->arena_base + h->arena_used ||
        (((uintptr_t)q) & 15u) != 0u) {
        return 0u;
    }
    hdr = ((const OptiArenaHdr *)ptr) - 1;
    if (hdr->magic != OPTI_ARENA_MAGIC || hdr->cls >= OPTI_MOD_HEAP_ARENA_CLASSES) {
        return 0u;
    }
    return (size_t)hdr->cap;
}

static int arena_free(OptiModuleHeap *h, void *ptr) {
    size_t cap;

    if (!h || !ptr) {
        return 0;
    }
    heap_lock(h);
    if (!ptr_in_range(ptr, h->arena_base, h->arena_bytes)) {
        heap_unlock(h);
        return 0;
    }
    cap = arena_query_cap_locked(h, ptr);
    if (cap > 0u) {
        OptiArenaHdr *hdr = ((OptiArenaHdr *)ptr) - 1;
        hdr->magic              = OPTI_ARENA_FREE_MAGIC;
        *(void **)ptr           = h->arena_free[hdr->cls];
        h->arena_free[hdr->cls] = ptr;
        if (h->arena_live_bytes >= cap) {
            h->arena_live_bytes -= cap;
        } else {
            h->arena_live_bytes = 0u;
        }
        if (h->arena_live_count > 0u) {
            h->arena_live_count--;
        }
        if (h->arena_live_count == 0u) {
            h->arena_used = 0u;
            memset(h->arena_free, 0, sizeof(h->arena_free));
            h->arena_resets++;
        }
    }
    heap_unlock(h);
    /* Always claim pointer in arena_base range so Sony libc free() NEVER sees a DM pointer */
    return 1;
}

static int arena_scope_active(const OptiModuleHeap *h) {
    return (h &&
            __atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&h->accepting, __ATOMIC_RELAXED) &&
            __atomic_load_n(&h->compile_scope, __ATOMIC_ACQUIRE) > 0)
               ? 1
               : 0;
}

/* =========================================================================
 * Public Instance Allocator API (Used by BOTH PS5 __wrap_* and Host Tests)
 * ========================================================================= */
int opti_mod_heap_init_buffer(OptiModuleHeap             *h,
                              void                       *backing_mem,
                              size_t                      backing_bytes,
                              size_t                      large_bytes,
                              const OptiModuleHeapSysOps *sys_ops) {
    uint8_t *base;
    uintptr_t aligned_va;
    size_t    lead;
    size_t    usable;

    if (!h || !backing_mem || backing_bytes < (2u * 1024u * 1024u)) {
        return -1;
    }
    memset(h, 0, sizeof(*h));
    if (sys_ops) {
        h->sys = *sys_ops;
    }

    aligned_va = ((uintptr_t)backing_mem + OPTI_MOD_HEAP_PAGE_SIZE - 1u) &
                 ~(uintptr_t)(OPTI_MOD_HEAP_PAGE_SIZE - 1u);
    lead = (size_t)(aligned_va - (uintptr_t)backing_mem);
    if (lead >= backing_bytes) {
        return -2;
    }
    base   = (uint8_t *)aligned_va;
    usable = (backing_bytes - lead) & ~(OPTI_MOD_HEAP_PAGE_SIZE - 1u);
    if (usable < (1u * 1024u * 1024u)) {
        return -2;
    }

    if (large_bytes == 0u || large_bytes >= usable) {
        large_bytes = (usable / 2u) & ~(OPTI_MOD_HEAP_PAGE_SIZE - 1u);
    } else {
        large_bytes &= ~(OPTI_MOD_HEAP_PAGE_SIZE - 1u);
    }

    h->chunk_base        = (uint8_t *)backing_mem;
    h->chunk_bytes       = backing_bytes;
    h->chunk_phys        = -1;
    h->large_base        = base;
    h->large_bytes       = large_bytes;
    h->extents[0].off    = 0u;
    h->extents[0].cap    = large_bytes;
    h->extents[0].in_use = 0u;
    h->extent_count      = 1u;

    h->arena_base        = base + large_bytes;
    h->arena_bytes       = usable - large_bytes;
    h->arena_used        = 0u;
    h->ready             = 1u;
    h->accepting         = 1u;
    return 0;
}

int opti_mod_heap_shutdown_instance(OptiModuleHeap *h) {
    int had_live = 0;

    if (!h) {
        return 0;
    }
    heap_lock(h);
    __atomic_store_n(&h->accepting, 0u, __ATOMIC_RELEASE);
    if (h->large_live_count > 0u || h->arena_live_count > 0u) {
        /* Guardrail: NEVER unmap/clear DM ranges while any allocation is still live! */
        h->skipped_unmap_live = 1u;
        had_live = 1;
        heap_unlock(h);
        return -1;
    }
    __atomic_store_n(&h->ready, 0u, __ATOMIC_RELEASE);
    h->chunk_base   = NULL;
    h->chunk_bytes  = 0u;
    h->large_base   = NULL;
    h->large_bytes  = 0u;
    h->arena_base   = NULL;
    h->arena_bytes  = 0u;
    h->extent_count = 0u;
    heap_unlock(h);
    return had_live ? -1 : 0;
}

uint32_t opti_module_heap_select_tier(uint64_t free_bytes,
                                      int      free_known,
                                      size_t  *total_bytes_out,
                                      size_t  *large_bytes_out) {
    size_t   total = OPTI_MOD_HEAP_TOTAL_BYTES;
    size_t   large = OPTI_MOD_HEAP_LARGE_BYTES;
    uint32_t mib   = 64u;

    if (free_known) {
        if (free_bytes >= OPTI_MOD_HEAP_TIER_FULL_MIN_FREE) {
            total = OPTI_MOD_HEAP_TOTAL_BYTES;
            large = OPTI_MOD_HEAP_LARGE_BYTES;
            mib   = 64u;
        } else if (free_bytes >= OPTI_MOD_HEAP_TIER_COMPACT_MIN_FREE) {
            total = OPTI_MOD_HEAP_COMPACT_TOTAL_BYTES;
            large = OPTI_MOD_HEAP_COMPACT_LARGE_BYTES;
            mib   = 40u;
        } else {
            total = 0u;
            large = 0u;
            mib   = 0u;
        }
    }

    if (total_bytes_out) {
        *total_bytes_out = total;
    }
    if (large_bytes_out) {
        *large_bytes_out = large;
    }
    return mib;
}

int opti_mod_heap_trim_idle_instance(OptiModuleHeap *h, size_t *trimmed_bytes_out) {
    size_t trimmed = 0u;

    if (trimmed_bytes_out) {
        *trimmed_bytes_out = 0u;
    }
    if (!h) {
        return 0;
    }

    heap_lock(h);
    if (!h->ready || !h->chunk_base || h->chunk_bytes == 0u) {
        heap_unlock(h);
        return 0;
    }
    if (__atomic_load_n(&h->compile_scope, __ATOMIC_ACQUIRE) > 0 ||
        h->large_live_count > 0u || h->arena_live_count > 0u) {
        heap_unlock(h);
        return 0;
    }

    trimmed = h->chunk_bytes;
    __atomic_store_n(&h->accepting, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&h->ready, 0u, __ATOMIC_RELEASE);
    h->chunk_base   = NULL;
    h->chunk_bytes  = 0u;
    h->chunk_phys   = -1;
    h->large_base   = NULL;
    h->large_bytes  = 0u;
    h->arena_base   = NULL;
    h->arena_bytes  = 0u;
    h->arena_used   = 0u;
    h->extent_count = 0u;
    memset(h->arena_free, 0, sizeof(h->arena_free));
    heap_unlock(h);

    if (trimmed_bytes_out) {
        *trimmed_bytes_out = trimmed;
    }
    return 1;
}

void opti_mod_heap_scope(OptiModuleHeap *h, int delta) {
    if (!h || delta == 0) {
        return;
    }
    __atomic_add_fetch(&h->compile_scope, delta, __ATOMIC_ACQ_REL);
}

void *opti_mod_heap_malloc(OptiModuleHeap *h, size_t size) {
    void *p;

    if (!h) {
        return NULL;
    }
    if (size >= OPTI_MOD_HEAP_LARGE_MIN) {
        p = large_alloc(h, size, OPTI_MOD_HEAP_PAGE_SIZE);
        if (p) {
            return p;
        }
    } else if (arena_scope_active(h)) {
        p = arena_alloc(h, size);
        if (p) {
            return p;
        }
    }

    if (h->sys.sys_malloc) {
        p = h->sys.sys_malloc(size, h->sys.ctx);
        if (p) {
            return p;
        }
    }

    /* Automatic OOM fallback when system heap refuses an allocation */
    if (size < OPTI_MOD_HEAP_LARGE_MIN) {
        p = arena_alloc(h, size);
    } else {
        p = large_alloc(h, size, OPTI_MOD_HEAP_PAGE_SIZE);
    }
    if (p) {
        __atomic_fetch_add(&h->oom_fallbacks, 1u, __ATOMIC_RELAXED);
    }
    return p;
}

void opti_mod_heap_free(OptiModuleHeap *h, void *ptr) {
    if (!h || !ptr) {
        return;
    }
    if (arena_free(h, ptr)) {
        return;
    }
    if (large_free(h, ptr)) {
        return;
    }
    if (h->sys.sys_free) {
        h->sys.sys_free(ptr, h->sys.ctx);
    }
}

void *opti_mod_heap_calloc(OptiModuleHeap *h, size_t n, size_t size) {
    size_t total;
    void  *p;

    if (!h) {
        return NULL;
    }
    if (n != 0u && size > ((size_t)-1) / n) {
        return NULL;
    }
    total = n * size;

    if (total >= OPTI_MOD_HEAP_LARGE_MIN) {
        p = large_alloc(h, total, OPTI_MOD_HEAP_PAGE_SIZE);
        if (p) {
            memset(p, 0, total);
            return p;
        }
    } else if (arena_scope_active(h)) {
        p = arena_alloc(h, total);
        if (p) {
            memset(p, 0, total > 0u ? total : 1u);
            return p;
        }
    }

    if (h->sys.sys_calloc) {
        p = h->sys.sys_calloc(n, size, h->sys.ctx);
        if (p) {
            return p;
        }
    }

    if (total < OPTI_MOD_HEAP_LARGE_MIN) {
        p = arena_alloc(h, total);
    } else {
        p = large_alloc(h, total, OPTI_MOD_HEAP_PAGE_SIZE);
    }
    if (p) {
        memset(p, 0, total > 0u ? total : 1u);
        __atomic_fetch_add(&h->oom_fallbacks, 1u, __ATOMIC_RELAXED);
    }
    return p;
}

void *opti_mod_heap_realloc(OptiModuleHeap *h, void *ptr, size_t size) {
    size_t old_cap = 0u;
    int    in_dm   = 0;
    int    in_arena = 0;

    if (!h) {
        return NULL;
    }
    if (!ptr) {
        return opti_mod_heap_malloc(h, size);
    }
    if (size == 0u) {
        opti_mod_heap_free(h, ptr);
        return NULL;
    }

    heap_lock(h);
    if (ptr_in_range(ptr, h->arena_base, h->arena_bytes)) {
        old_cap  = arena_query_cap_locked(h, ptr);
        in_dm    = 1;
        in_arena = 1;
    } else if (ptr_in_range(ptr, h->large_base, h->large_bytes)) {
        old_cap = large_query_cap_locked(h, ptr, NULL);
        in_dm   = 1;
    }
    heap_unlock(h);

    if (in_dm) {
        void  *q;
        size_t copy_n;
        if (old_cap == 0u) {
            return NULL;
        }
        if (in_arena && size <= old_cap) {
            return ptr;
        }
        if (!in_arena && size <= old_cap && size >= OPTI_MOD_HEAP_LARGE_MIN) {
            return ptr;
        }
        q = opti_mod_heap_malloc(h, size);
        if (!q) {
            return NULL;
        }
        copy_n = (old_cap < size) ? old_cap : size;
        if (copy_n > 0u) {
            memcpy(q, ptr, copy_n);
        }
        opti_mod_heap_free(h, ptr);
        return q;
    }

    if (h->sys.sys_realloc) {
        return h->sys.sys_realloc(ptr, size, h->sys.ctx);
    }
    return NULL;
}

int opti_mod_heap_posix_memalign(OptiModuleHeap *h,
                                 void          **memptr,
                                 size_t          alignment,
                                 size_t          size) {
    void *p;
    int   rc;

    if (!h || !memptr || alignment < sizeof(void *) || !is_pow2_sz(alignment)) {
        return 22; /* EINVAL */
    }

    if (size >= OPTI_MOD_HEAP_LARGE_MIN ||
        (alignment > 16u && (arena_scope_active(h) || !h->sys.sys_posix_memalign))) {
        p = large_alloc(h, size > 0u ? size : 1u, alignment);
        if (p) {
            *memptr = p;
            return 0;
        }
    }
    if (alignment <= 16u && size < OPTI_MOD_HEAP_LARGE_MIN && arena_scope_active(h)) {
        p = arena_alloc(h, size);
        if (p) {
            *memptr = p;
            return 0;
        }
    }

    if (h->sys.sys_posix_memalign) {
        rc = h->sys.sys_posix_memalign(memptr, alignment, size, h->sys.ctx);
        if (rc == 0) {
            return 0;
        }
    }

    /* Automatic OOM fallback */
    if (alignment <= 16u && size < OPTI_MOD_HEAP_LARGE_MIN) {
        p = arena_alloc(h, size);
    } else {
        p = large_alloc(h, size > 0u ? size : 1u, alignment);
    }
    if (p) {
        *memptr = p;
        __atomic_fetch_add(&h->oom_fallbacks, 1u, __ATOMIC_RELAXED);
        return 0;
    }
    return 12; /* ENOMEM */
}

void *opti_mod_heap_aligned_alloc(OptiModuleHeap *h, size_t alignment, size_t size) {
    void *p = NULL;
    if (!h || !is_pow2_sz(alignment)) {
        return NULL;
    }
    /* C11 aligned_alloc permits power-of-2 alignments < sizeof(void *) (1, 2, 4). */
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
    if (opti_mod_heap_posix_memalign(h, &p, alignment, size) != 0) {
        return NULL;
    }
    return p;
}

void opti_mod_heap_stats(OptiModuleHeap *h, OptiModuleHeapStats *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!h) {
        return;
    }
    heap_lock(h);
    out->ready              = h->ready;
    out->accepting          = h->accepting;
    out->skipped_unmap_live = h->skipped_unmap_live;
    out->large_live_count   = h->large_live_count;
    out->large_allocs       = h->large_allocs;
    out->large_reuses       = h->large_reuses;
    out->arena_live_count   = h->arena_live_count;
    out->arena_resets       = h->arena_resets;
    out->oom_fallbacks      = __atomic_load_n(&h->oom_fallbacks, __ATOMIC_RELAXED);
    out->chunk_bytes        = h->chunk_bytes;
    out->large_live_bytes   = h->large_live_bytes;
    out->large_peak_bytes   = h->large_peak_bytes;
    out->arena_used_bytes   = h->arena_used;
    out->arena_live_bytes   = h->arena_live_bytes;
    out->arena_peak_bytes   = h->arena_peak_bytes;
    heap_unlock(h);
}

/* =========================================================================
 * PS5 Direct-Memory Allocation Helper (3-tier FW 13.60 safe)
 * ========================================================================= */
static volatile uint8_t g_heap_prefer_high_band = 0u;

void opti_module_heap_set_prefer_high_band(int enable) {
    __atomic_store_n(&g_heap_prefer_high_band, enable ? 1u : 0u, __ATOMIC_RELEASE);
}

uint32_t opti_module_heap_build_search_starts(int64_t total,
                                              size_t  bytes,
                                              int     prefer_high_band,
                                              int64_t out_starts[3]) {
    uint32_t n = 0u;
    if (!out_starts || total <= 0) {
        return 0u;
    }
    if (prefer_high_band && total > (int64_t)(UINT64_C(512) << 20)) {
        const int64_t s256 = (total - (int64_t)(UINT64_C(256) << 20)) & ~INT64_C(0x1FFFFF);
        const int64_t s384 = (total - (int64_t)(UINT64_C(384) << 20)) & ~INT64_C(0x1FFFFF);
        if (s256 > 0 && (uint64_t)(total - s256) >= (uint64_t)bytes) {
            out_starts[n++] = s256;
        }
        if (s384 > 0 && s384 < s256 && (uint64_t)(total - s384) >= (uint64_t)bytes) {
            out_starts[n++] = s384;
        }
    }
    out_starts[n++] = 0;
    return n;
}

#ifdef __PROSPERO__
static int ps5_dm_alloc_chunk(size_t    bytes,
                              size_t    pref_align,
                              uint64_t  fn_alloc_direct,
                              uint64_t  fn_map_direct,
                              uint64_t  fn_release_direct,
                              uint64_t  dmem_total_bytes,
                              void    **va_out,
                              int64_t  *phys_out) {
    const OptiHeapAllocDirectFn   alloc_fn =
        (fn_alloc_direct != 0u) ? (OptiHeapAllocDirectFn)(uintptr_t)fn_alloc_direct
                                : sceKernelAllocateDirectMemory;
    const OptiHeapMapDirectFn     map_fn =
        (fn_map_direct != 0u) ? (OptiHeapMapDirectFn)(uintptr_t)fn_map_direct
                              : sceKernelMapDirectMemory;
    const OptiHeapReleaseDirectFn rel_fn =
        (fn_release_direct != 0u) ? (OptiHeapReleaseDirectFn)(uintptr_t)fn_release_direct
                                  : sceKernelReleaseDirectMemory;
    static const int k_types[3]  = { 0, 12, 0 };
    const size_t     k_aligns[3] = {
        pref_align > 0u ? pref_align : 0x200000u,
        0x20000u,
        0x4000u
    };
    int64_t total = 0;
    int     k;

    if (!va_out || !phys_out || bytes == 0u || !alloc_fn || !map_fn) {
        return -1;
    }
    *va_out   = NULL;
    *phys_out = -1;

    if (sceKernelGetDirectMemorySize) {
        total = sceKernelGetDirectMemorySize();
    }
    if (total <= 0 && dmem_total_bytes > 0u) {
        total = (int64_t)dmem_total_bytes;
    }
    if (total <= 0) {
        return -2;
    }

    {
        int64_t  starts[3];
        uint32_t n_starts;
        uint32_t si;
        n_starts = opti_module_heap_build_search_starts(
            total,
            bytes,
            (int)__atomic_load_n(&g_heap_prefer_high_band, __ATOMIC_ACQUIRE),
            starts);
        for (si = 0u; si < n_starts; ++si) {
            for (k = 0; k < 3; ++k) {
                int64_t phys = -1;
                void   *va   = NULL;
                if (alloc_fn(starts[si], total, bytes, k_aligns[k], k_types[k], &phys) == 0) {
                    if (map_fn(&va, bytes, 0x33, 0, phys, k_aligns[k]) == 0 && va != NULL) {
                        *va_out   = va;
                        *phys_out = phys;
                        return 0;
                    }
                    if (rel_fn) {
                        (void)rel_fn(phys, bytes);
                    }
                }
            }
        }
    }
    return -3;
}

static void ps5_dm_free_chunk(void *va, int64_t phys, size_t bytes, uint64_t fn_release_direct) {
    const OptiHeapReleaseDirectFn rel_fn =
        (fn_release_direct != 0u) ? (OptiHeapReleaseDirectFn)(uintptr_t)fn_release_direct
                                  : sceKernelReleaseDirectMemory;
    if (va && bytes > 0u && sceKernelMunmap) {
        (void)sceKernelMunmap(va, bytes);
    }
    if (phys >= 0 && bytes > 0u && rel_fn) {
        (void)rel_fn(phys, bytes);
    }
}
#endif /* __PROSPERO__ */

/* =========================================================================
 * PS5 Link-Time --wrap Allocator Hooks (OPTI_IN_MODULE + __PROSPERO__ ONLY)
 * ========================================================================= */
#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)

extern void *__real_malloc(size_t size);
extern void  __real_free(void *ptr);
extern void *__real_calloc(size_t n, size_t size);
extern void *__real_realloc(void *ptr, size_t size);
extern int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);

static void *ps5_sys_malloc(size_t size, void *ctx) {
    (void)ctx;
    return __real_malloc(size);
}
static void ps5_sys_free(void *ptr, void *ctx) {
    (void)ctx;
    __real_free(ptr);
}
static void *ps5_sys_calloc(size_t n, size_t size, void *ctx) {
    (void)ctx;
    return __real_calloc(n, size);
}
static void *ps5_sys_realloc(void *ptr, size_t size, void *ctx) {
    (void)ctx;
    return __real_realloc(ptr, size);
}
static int ps5_sys_posix_memalign(void **memptr, size_t alignment, size_t size, void *ctx) {
    (void)ctx;
    return __real_posix_memalign(memptr, alignment, size);
}

static const OptiModuleHeapSysOps k_ps5_sys_ops = {
    ps5_sys_malloc,
    ps5_sys_free,
    ps5_sys_calloc,
    ps5_sys_realloc,
    ps5_sys_posix_memalign,
    NULL
};

static volatile int g_ps5_sys_ready = 0;

static void ensure_ps5_sys_ops(void) {
    if (__atomic_load_n(&g_ps5_sys_ready, __ATOMIC_ACQUIRE) == 0) {
        heap_lock(&g_mod_heap);
        if (!g_mod_heap.sys.sys_malloc) {
            g_mod_heap.sys = k_ps5_sys_ops;
        }
        __atomic_store_n(&g_ps5_sys_ready, 1, __ATOMIC_RELEASE);
        heap_unlock(&g_mod_heap);
    }
}

__attribute__((used))
void *__wrap_malloc(size_t size) {
    ensure_ps5_sys_ops();
    return opti_mod_heap_malloc(&g_mod_heap, size);
}

__attribute__((used))
void __wrap_free(void *ptr) {
    ensure_ps5_sys_ops();
    opti_mod_heap_free(&g_mod_heap, ptr);
}

__attribute__((used))
void *__wrap_calloc(size_t n, size_t size) {
    ensure_ps5_sys_ops();
    return opti_mod_heap_calloc(&g_mod_heap, n, size);
}

__attribute__((used))
void *__wrap_realloc(void *ptr, size_t size) {
    ensure_ps5_sys_ops();
    return opti_mod_heap_realloc(&g_mod_heap, ptr, size);
}

__attribute__((used))
int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size) {
    ensure_ps5_sys_ops();
    return opti_mod_heap_posix_memalign(&g_mod_heap, memptr, alignment, size);
}

__attribute__((used))
void *__wrap_aligned_alloc(size_t alignment, size_t size) {
    ensure_ps5_sys_ops();
    return opti_mod_heap_aligned_alloc(&g_mod_heap, alignment, size);
}

__attribute__((used))
void *__wrap_memalign(size_t alignment, size_t size) {
    return __wrap_aligned_alloc(alignment, size);
}

#endif /* __PROSPERO__ && OPTI_IN_MODULE */

/* =========================================================================
 * Process-Global Compile Heap Singleton (PS5 + Host Stub)
 * ========================================================================= */
_Static_assert(offsetof(OptiModuleHeap, chunk_base) < offsetof(OptiModuleHeap, sys),
               "OptiModuleHeap layout expects chunk_base before sys");

#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
static uint64_t     g_heap_dm_alloc      = 0u;
static uint64_t     g_heap_dm_map        = 0u;
static uint64_t     g_heap_dm_release    = 0u;
static uint64_t     g_heap_dm_total      = 0u;
static int          g_heap_dm_configured = 0;
static volatile int g_heap_trimmed       = 0;
static volatile int g_heap_reinit_busy   = 0;
#endif

int opti_module_heap_init_ps5_adaptive(uint64_t fn_alloc_direct,
                                       uint64_t fn_map_direct,
                                       uint64_t fn_release_direct,
                                       uint64_t dmem_total_bytes,
                                       uint64_t free_bytes,
                                       int      free_known) {
#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    void   *va          = NULL;
    int64_t phys        = -1;
    size_t  total_bytes = 0u;
    size_t  large_bytes = 0u;
    int     rc;

    g_heap_dm_alloc      = fn_alloc_direct;
    g_heap_dm_map        = fn_map_direct;
    g_heap_dm_release    = fn_release_direct;
    g_heap_dm_total      = dmem_total_bytes;
    g_heap_dm_configured = 1;

    if (__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
        return 0;
    }

    if (opti_module_heap_select_tier(free_bytes, free_known, &total_bytes, &large_bytes) == 0u ||
        total_bytes == 0u) {
        ensure_ps5_sys_ops();
        __atomic_store_n(&g_heap_trimmed, 0, __ATOMIC_RELEASE);
        return 1; /* Intentionally skipped (< 224 MiB free); system heap active */
    }

    rc = ps5_dm_alloc_chunk(total_bytes,
                            0x200000u,
                            fn_alloc_direct,
                            fn_map_direct,
                            fn_release_direct,
                            dmem_total_bytes,
                            &va,
                            &phys);
    if ((rc != 0 || !va) && total_bytes > OPTI_MOD_HEAP_COMPACT_TOTAL_BYTES) {
        /* Fragmentation fallback: retry compact 40 MiB tier before system-heap fallback */
        total_bytes = OPTI_MOD_HEAP_COMPACT_TOTAL_BYTES;
        large_bytes = OPTI_MOD_HEAP_COMPACT_LARGE_BYTES;
        va          = NULL;
        phys        = -1;
        rc = ps5_dm_alloc_chunk(total_bytes,
                                0x200000u,
                                fn_alloc_direct,
                                fn_map_direct,
                                fn_release_direct,
                                dmem_total_bytes,
                                &va,
                                &phys);
    }
    if (rc != 0 || !va) {
        ensure_ps5_sys_ops();
        return rc != 0 ? rc : -1;
    }
    {
        OptiModuleHeap tmp;
        int            init_ok = 0;
        if (opti_mod_heap_init_buffer(&tmp,
                                      va,
                                      total_bytes,
                                      large_bytes,
                                      &k_ps5_sys_ops) == 0) {
            tmp.chunk_phys        = phys;
            tmp.fn_release_direct = fn_release_direct;
            tmp.owns_ps5_dm       = 1u;
            heap_lock(&g_mod_heap);
            if (!g_mod_heap.ready) {
                /*
                 * Copy ONLY the body [chunk_base .. sys) under lock:
                 *  - NEVER touch g_mod_heap.lock (avoid C11 data race while held)
                 *  - NEVER clobber g_mod_heap.compile_scope (atomic across threads)
                 *  - NEVER overwrite already-published g_mod_heap.sys
                 */
                const size_t body_off = offsetof(OptiModuleHeap, chunk_base);
                const size_t body_end = offsetof(OptiModuleHeap, sys);
                memcpy((uint8_t *)&g_mod_heap + body_off,
                       (const uint8_t *)&tmp + body_off,
                       body_end - body_off);
                if (!g_mod_heap.sys.sys_malloc) {
                    g_mod_heap.sys = k_ps5_sys_ops;
                }
                g_mod_heap.skipped_unmap_live = 0u;
                __atomic_store_n(&g_mod_heap.accepting, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&g_mod_heap.ready, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&g_ps5_sys_ready, 1, __ATOMIC_RELEASE);
                __atomic_store_n(&g_heap_trimmed, 0, __ATOMIC_RELEASE);
                init_ok = 1;
            }
            heap_unlock(&g_mod_heap);
        }
        if (!init_ok) {
            ps5_dm_free_chunk(va, phys, total_bytes, fn_release_direct);
            ensure_ps5_sys_ops();
            return -4;
        }
    }
    return 0;
#else
    (void)fn_alloc_direct;
    (void)fn_map_direct;
    (void)fn_release_direct;
    (void)dmem_total_bytes;
    (void)free_bytes;
    (void)free_known;
    return 0;
#endif
}

int opti_module_heap_init_ps5(uint64_t fn_alloc_direct,
                              uint64_t fn_map_direct,
                              uint64_t fn_release_direct,
                              uint64_t dmem_total_bytes) {
    return opti_module_heap_init_ps5_adaptive(fn_alloc_direct,
                                              fn_map_direct,
                                              fn_release_direct,
                                              dmem_total_bytes,
                                              0u,
                                              0);
}

int opti_module_heap_trim_idle(void) {
#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    void    *va    = NULL;
    int64_t  phys  = -1;
    size_t   bytes = 0u;
    uint64_t rel   = 0u;
    uint8_t  owns  = 0u;

    if (!__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    heap_lock(&g_mod_heap);
    if (!g_mod_heap.ready || !g_mod_heap.chunk_base || g_mod_heap.chunk_bytes == 0u ||
        __atomic_load_n(&g_mod_heap.compile_scope, __ATOMIC_ACQUIRE) > 0 ||
        g_mod_heap.large_live_count > 0u || g_mod_heap.arena_live_count > 0u) {
        heap_unlock(&g_mod_heap);
        return 0;
    }
    va    = g_mod_heap.chunk_base;
    phys  = g_mod_heap.chunk_phys;
    bytes = g_mod_heap.chunk_bytes;
    rel   = g_mod_heap.fn_release_direct;
    owns  = g_mod_heap.owns_ps5_dm;

    __atomic_store_n(&g_mod_heap.accepting, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mod_heap.ready, 0u, __ATOMIC_RELEASE);
    g_mod_heap.chunk_base   = NULL;
    g_mod_heap.chunk_bytes  = 0u;
    g_mod_heap.chunk_phys   = -1;
    g_mod_heap.owns_ps5_dm  = 0u;
    g_mod_heap.large_base   = NULL;
    g_mod_heap.large_bytes  = 0u;
    g_mod_heap.arena_base   = NULL;
    g_mod_heap.arena_bytes  = 0u;
    g_mod_heap.arena_used   = 0u;
    g_mod_heap.extent_count = 0u;
    memset(g_mod_heap.arena_free, 0, sizeof(g_mod_heap.arena_free));
    heap_unlock(&g_mod_heap);

    if (owns && va && bytes > 0u) {
        ps5_dm_free_chunk(va, phys, bytes, rel);
    }
    __atomic_store_n(&g_heap_trimmed, 1, __ATOMIC_RELEASE);
    return 1;
#else
    size_t trimmed = 0u;
    return opti_mod_heap_trim_idle_instance(&g_mod_heap, &trimmed);
#endif
}

uint32_t opti_module_heap_current_mib(void) {
    size_t bytes = 0u;
    if (!__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
        return 0u;
    }
    heap_lock(&g_mod_heap);
    if (g_mod_heap.ready) {
        bytes = g_mod_heap.chunk_bytes;
    }
    heap_unlock(&g_mod_heap);
    return (uint32_t)(bytes >> 20);
}

int opti_module_heap_shutdown(void) {
#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    void    *va;
    int64_t  phys;
    size_t   bytes;
    uint64_t rel;
    uint8_t  owns;

    __atomic_store_n(&g_heap_trimmed, 0, __ATOMIC_RELEASE);
    g_heap_dm_configured = 0;

    if (!__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    heap_lock(&g_mod_heap);
    va    = g_mod_heap.chunk_base;
    phys  = g_mod_heap.chunk_phys;
    bytes = g_mod_heap.chunk_bytes;
    rel   = g_mod_heap.fn_release_direct;
    owns  = g_mod_heap.owns_ps5_dm;
    heap_unlock(&g_mod_heap);

    if (opti_mod_heap_shutdown_instance(&g_mod_heap) != 0) {
        return -1; /* Live allocations remain; skip unmap to avoid UAF CE-108255-1 */
    }
    g_mod_heap.owns_ps5_dm = 0u;
    if (owns && va && bytes > 0u) {
        ps5_dm_free_chunk(va, phys, bytes, rel);
    }
    return 0;
#else
    return opti_mod_heap_shutdown_instance(&g_mod_heap);
#endif
}

int opti_module_heap_can_reinit_compact(uint64_t free_bytes, int free_known) {
    return (free_known && free_bytes >= OPTI_MOD_HEAP_TIER_COMPACT_MIN_FREE) ? 1 : 0;
}

void opti_module_heap_compile_scope(int delta) {
#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    /* Lazy re-init of compact compile heap if trimmed idle before a subsequent backend switch */
    if (delta > 0 &&
        g_heap_dm_configured &&
        __atomic_load_n(&g_heap_trimmed, __ATOMIC_ACQUIRE) &&
        !__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&g_heap_reinit_busy, &expected, 1, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (!__atomic_load_n(&g_mod_heap.ready, __ATOMIC_ACQUIRE)) {
                OptiDmemSnapshot snap;
                opti_dmem_probe(NULL, 0, &snap);
                if (opti_module_heap_can_reinit_compact(snap.total_free_bytes,
                                                        (int)snap.free_probe_ok)) {
                    /* Re-acquire compact 40 MiB tier ONLY when live free DMEM >= 224 MiB */
                    (void)opti_module_heap_init_ps5_adaptive(g_heap_dm_alloc,
                                                             g_heap_dm_map,
                                                             g_heap_dm_release,
                                                             g_heap_dm_total,
                                                             OPTI_MOD_HEAP_TIER_COMPACT_MIN_FREE,
                                                             1);
                }
            }
            __atomic_store_n(&g_heap_reinit_busy, 0, __ATOMIC_RELEASE);
        }
    }
#endif
    opti_mod_heap_scope(&g_mod_heap, delta);
}

void opti_module_heap_get_stats(OptiModuleHeapStats *out) {
    opti_mod_heap_stats(&g_mod_heap, out);
}

/* =========================================================================
 * Dedicated 2 MiB Worker Stack Helper (Strict Detach Lifetime Safety)
 * ========================================================================= */
int opti_worker_stack_alloc(OptiWorkerStack          *stk,
                            size_t                    bytes,
                            uint64_t                  fn_alloc_direct,
                            uint64_t                  fn_map_direct,
                            uint64_t                  fn_release_direct,
                            uint64_t                  dmem_total_bytes,
                            const OptiWorkerStackOps *mock_ops) {
    if (!stk || bytes == 0u) {
        return -1;
    }
    memset(stk, 0, sizeof(*stk));
    stk->phys = -1;

    if (mock_ops && mock_ops->alloc_stack) {
        if (mock_ops->alloc_stack(bytes, &stk->va, &stk->phys, mock_ops->ctx) != 0 || !stk->va) {
            return -2;
        }
        stk->bytes       = bytes;
        stk->active      = 1u;
        stk->uses_ps5_dm = 0u;
        stk->ops         = *mock_ops;
        return 0;
    }

#ifdef __PROSPERO__
    if (ps5_dm_alloc_chunk(bytes,
                           0x200000u,
                           fn_alloc_direct,
                           fn_map_direct,
                           fn_release_direct,
                           dmem_total_bytes,
                           &stk->va,
                           &stk->phys) == 0 && stk->va != NULL) {
        stk->bytes             = bytes;
        stk->fn_release_direct = fn_release_direct;
        stk->active            = 1u;
        stk->uses_ps5_dm       = 1u;
        return 0;
    }
    return -3;
#else
    (void)fn_alloc_direct;
    (void)fn_map_direct;
    (void)fn_release_direct;
    (void)dmem_total_bytes;
    return -1;
#endif
}

int opti_worker_stack_release(OptiWorkerStack *stk, int from_worker_thread) {
    if (!stk || !stk->active || !stk->va) {
        return 0;
    }
    /*
     * CRITICAL DETACH LIFETIME RULE:
     * NEVER unmap the worker thread's own stack while executing on it!
     * Only unmap & release when called externally (from_worker_thread == 0)
     * AFTER pthread_join() has completed.
     */
    if (from_worker_thread != 0) {
        return 0;
    }
    if (stk->ops.free_stack) {
        stk->ops.free_stack(stk->va, stk->phys, stk->bytes, stk->ops.ctx);
    }
#ifdef __PROSPERO__
    else if (stk->uses_ps5_dm) {
        ps5_dm_free_chunk(stk->va, stk->phys, stk->bytes, stk->fn_release_direct);
    }
#endif
    stk->va     = NULL;
    stk->phys   = -1;
    stk->bytes  = 0u;
    stk->active = 0u;
    return 1;
}
