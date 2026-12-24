/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx emutls_simple.cpp & fsr4_wavefix.inc)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * In-process PS5 module runtime support:
 *  1. GFX10 compute wave-ID fix (prism5_code_flush):
 *     libpsbc emits GFX10.3 TG_SIZE bits 20-24 (s_bfe_u32 sN, sN, 0x50014) which
 *     read as 0 on PS5 RDNA2 silicon, breaking gl_LocalInvocationIndex on wave 1+.
 *     CI renames ps5vk_flush_cpu_cache -> prism5_code_flush inside ps5vk_compute.o
 *     so every compiled compute pipeline is patched to bits 6-11 (0x60006) before
 *     flushing CPU caches.
 *  2. Process-global emulated TLS (__emutls_get_address):
 *     Avoids libkernel pthread_setspecific NULL+0x70 faults inside injected game
 *     threads when Mesa/ACO compiles SPIR-V shaders.
 */

#include "module_internal.h"
#include "ps5vk/ps5vk_opti.h"

#include <stdlib.h>
#include <string.h>

static volatile uint32_t g_wf_seen    = 0u;
static volatile uint32_t g_wf_patched = 0u;
static volatile uint32_t g_wf_sites   = 0u;
static volatile uint32_t g_wf_left    = 0u;

uint32_t opti_module_patch_wave_id_words(uint32_t *words, size_t word_count) {
    size_t   i;
    uint32_t fixed = 0u;
    uint32_t left  = 0u;

    if (!words || word_count < 2u) {
        return 0u;
    }

    for (i = 0u; i + 1u < word_count; ++i) {
        /* s_bfe_u32 sDst, sSrc, literal (opcode 0x9380FF00 mask) + 0x00050014 */
        if ((words[i] & 0xFF80FF00u) == 0x9380FF00u &&
            words[i + 1u] == 0x00050014u) {
            words[i + 1u] = 0x00060006u;
            fixed++;
            i++;
        }
    }
    for (i = 0u; i < word_count; ++i) {
        if (words[i] == 0x00050014u) {
            left++;
        }
    }

    __atomic_fetch_add(&g_wf_seen, 1u, __ATOMIC_RELAXED);
    if (fixed > 0u) {
        __atomic_fetch_add(&g_wf_patched, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_wf_sites, fixed, __ATOMIC_RELAXED);
    }
    if (left > 0u) {
        __atomic_fetch_add(&g_wf_left, left, __ATOMIC_RELAXED);
    }
    return fixed;
}

void opti_module_wavefix_stats(OptiWaveFixStats *out) {
    if (!out) {
        return;
    }
    out->flushes_seen      = __atomic_load_n(&g_wf_seen, __ATOMIC_RELAXED);
    out->pipelines_patched = __atomic_load_n(&g_wf_patched, __ATOMIC_RELAXED);
    out->sites_patched     = __atomic_load_n(&g_wf_sites, __ATOMIC_RELAXED);
    out->sites_unmatched   = __atomic_load_n(&g_wf_left, __ATOMIC_RELAXED);
}

#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)

/*
 * Intercepted flush from ps5vk_compute.o (--redefine-sym
 * ps5vk_flush_cpu_cache=prism5_code_flush): patches RDNA2 wave-ID extract
 * instruction on aligned compute pipeline code mappings (>= 64 B, 256 B aligned)
 * and forwards to the real driver cache flush.
 */
__attribute__((used))
void prism5_code_flush(const void *address, size_t bytes) {
    if (address && bytes >= 64u && (((uintptr_t)address) & 0xFFu) == 0u) {
        (void)opti_module_patch_wave_id_words((uint32_t *)(uintptr_t)address,
                                              bytes / sizeof(uint32_t));
    }
    opti_ps5vk_flush_cache(address, bytes);
}

/*
 * Process-global emulated TLS replacement for LLVM -mllvm -emulated-tls.
 * Matches Clang/LLVM emutls control struct layout on x86_64-sie-ps5:
 *   { uint64_t size; uint64_t align; union { uintptr_t index; void *addr; } object; void *value; }
 */
#define OPTI_EMUTLS_MAX_SLOTS 512u

typedef struct OptiEmutlsControl {
    uint64_t size;
    uint64_t align;
    union {
        uintptr_t index;
        void     *address;
    } object;
    void *value;
} OptiEmutlsControl;

static void          *g_emutls_slots[OPTI_EMUTLS_MAX_SLOTS];
static uint64_t       g_emutls_count = 0u;
static volatile char  g_emutls_lock  = 0;

__attribute__((visibility("default")))
void *__emutls_get_address(void *control) {
    OptiEmutlsControl *c = (OptiEmutlsControl *)control;
    uintptr_t          idx;
    void              *ptr;

    if (!c) {
        return NULL;
    }

    idx = __atomic_load_n(&c->object.index, __ATOMIC_ACQUIRE);
    if (idx == 0u) {
        while (__atomic_test_and_set(&g_emutls_lock, __ATOMIC_ACQUIRE)) {
            /* spin */
        }
        idx = c->object.index;
        if (idx == 0u) {
            if (g_emutls_count >= OPTI_EMUTLS_MAX_SLOTS) {
                __atomic_clear(&g_emutls_lock, __ATOMIC_RELEASE);
                abort();
            }
            idx = (uintptr_t)(++g_emutls_count);
            __atomic_store_n(&c->object.index, idx, __ATOMIC_RELEASE);
        }
        __atomic_clear(&g_emutls_lock, __ATOMIC_RELEASE);
    }

    ptr = __atomic_load_n(&g_emutls_slots[idx - 1u], __ATOMIC_ACQUIRE);
    if (!ptr) {
        while (__atomic_test_and_set(&g_emutls_lock, __ATOMIC_ACQUIRE)) {
            /* spin */
        }
        ptr = g_emutls_slots[idx - 1u];
        if (!ptr) {
            uint64_t size  = c->size ? c->size : 1u;
            uint64_t align = c->align;
            void    *raw;

            if (align < sizeof(void *)) {
                align = sizeof(void *);
            }
            if ((align & (align - 1u)) != 0u) {
                align = 16u;
            }
            raw = malloc((size_t)(size + align));
            if (!raw) {
                __atomic_clear(&g_emutls_lock, __ATOMIC_RELEASE);
                abort();
            }
            ptr = (void *)(((uintptr_t)raw + (uintptr_t)align - 1u) &
                           ~((uintptr_t)align - 1u));
            if (c->value) {
                memcpy(ptr, c->value, (size_t)size);
            } else {
                memset(ptr, 0, (size_t)size);
            }
            __atomic_store_n(&g_emutls_slots[idx - 1u], ptr, __ATOMIC_RELEASE);
        }
        __atomic_clear(&g_emutls_lock, __ATOMIC_RELEASE);
    }
    return ptr;
}

#endif /* __PROSPERO__ && OPTI_IN_MODULE */
