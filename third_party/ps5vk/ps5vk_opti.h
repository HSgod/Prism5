/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Mihawk-99 (libps5vk / PS5 Mesa Vulkan driver)
 * Copyright (C) 2026 Swordpdf (ps5-mvfg inline DCB & raw-view extensions)
 * Copyright (C) 2026 windystrife (ps5-vicefx FSR4 extensions)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Lightweight C interface header for libps5vk's PS5-specific compute extensions:
 *   - ps5vk_ps5_set_raw_view: binds a raw 8-dword GFX10 T# image descriptor
 *   - ps5vk_ps5_build_inline: lowers a recorded Vulkan compute command buffer
 *     into an inline PM4 word stream for DCB insertion with completion marker
 *   - ps5vk_flush_cpu_cache: flushes CPU cachelines (CLFLUSHOPT/CLFLUSH + MFENCE)
 *   - ps5vk_ps5_set_pool: registers a direct-memory pool for zero-EAGAIN mapping
 *
 * On PS5 (__PROSPERO__), these symbols resolve against libps5vk.ps5.a when the
 * Vulkan driver archive is linked, or remain safely NULL via weak linkage when
 * running in loader-only / dry-run mode. On host builds, clean deterministic
 * stubs allow full unit testing of the PM4 ring and GPU pipeline.
 */

#ifndef OPTI_PS5VK_H
#define OPTI_PS5VK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles matching Vulkan ABI (64-bit dispatchable / non-dispatchable) */
typedef void     *OptiVkCommandBuffer;
typedef uint64_t  OptiVkImageView;

/* PM4 packet constants verified in driver/ps5vk_private.h & ps5vk_queue.c */
#define OPTI_PS5VK_PKT3_NOP1              0xFFFF1000u
#define OPTI_PS5VK_RELEASE_MEM_HDR        0xC0064900u
#define OPTI_PS5VK_BARRIER_EVENT_WORD     0x0000C52Du
/* BOTTOM_OF_PIPE_TS (0x28) | EVENT_INDEX=5 | GCR_CNTL=0x30F (gl2Wb|gl2Inv|gl1Inv|glvInv|glmInv|glmWb) */
#define OPTI_PS5VK_BARRIER_EOP_FULL_WORD  0x0030F528u
#define OPTI_PS5VK_BARRIER_DATA_SEL       0x20000000u
#define OPTI_PS5VK_TS_EVENT_WORD          0x0030C528u
#define OPTI_PS5VK_TS_DATA_SEL            0x63000000u
#define OPTI_PS5VK_WAIT_REG_MEM64_HDR     0xC0079300u
#define OPTI_PS5VK_WAIT_GEQUAL_PFP        0x06000115u
#define OPTI_PS5VK_WAIT_GEQUAL_ME         0x06000015u
#define OPTI_PS5VK_WAIT_POLL_INTERVAL     0x00000010u

#ifdef __PROSPERO__

void ps5vk_ps5_set_raw_view(OptiVkImageView view, const uint32_t words[8])
    __attribute__((weak));

uint32_t ps5vk_ps5_build_inline(OptiVkCommandBuffer cmd_buf,
                                uint32_t           *dst,
                                uint32_t            max_words,
                                const void         *wait_address,
                                uint32_t            wait_value,
                                uint32_t           *marker,
                                uint32_t            marker_value)
    __attribute__((weak));

void ps5vk_flush_cpu_cache(const void *address, size_t bytes)
    __attribute__((weak));

void ps5vk_ps5_set_pool(void *base, uint64_t bytes)
    __attribute__((weak));

static inline int opti_ps5vk_available(void) {
    return (ps5vk_ps5_set_raw_view != NULL && ps5vk_ps5_build_inline != NULL) ? 1 : 0;
}

static inline void opti_ps5vk_set_raw_view(OptiVkImageView view, const uint32_t words[8]) {
    if (ps5vk_ps5_set_raw_view) {
        ps5vk_ps5_set_raw_view(view, words);
    }
}

static inline uint32_t opti_ps5vk_build_inline(OptiVkCommandBuffer cmd_buf,
                                               uint32_t           *dst,
                                               uint32_t            max_words,
                                               const void         *wait_address,
                                               uint32_t            wait_value,
                                               uint32_t           *marker,
                                               uint32_t            marker_value) {
    if (ps5vk_ps5_build_inline) {
        return ps5vk_ps5_build_inline(cmd_buf, dst, max_words, wait_address,
                                      wait_value, marker, marker_value);
    }
    return 0u;
}

static inline void opti_ps5vk_flush_cache(const void *address, size_t bytes) {
    if (ps5vk_flush_cpu_cache) {
        ps5vk_flush_cpu_cache(address, bytes);
    } else if (address && bytes > 0u) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
}

static inline void opti_ps5vk_set_pool(void *base, uint64_t bytes) {
    if (ps5vk_ps5_set_pool) {
        ps5vk_ps5_set_pool(base, bytes);
    }
}

#else /* Host / unit-test build */

static inline int opti_ps5vk_available(void) {
    return 0;
}

static inline void opti_ps5vk_set_raw_view(OptiVkImageView view, const uint32_t words[8]) {
    (void)view;
    (void)words;
}

/*
 * Host deterministic PM4 builder stub: emits a valid opening RELEASE_MEM +
 * WAIT_REG_MEM64 barrier pair (17 dwords) and a completion RELEASE_MEM (8 dwords)
 * so host unit tests exercise barrier rewriting, timestamp bracketing, and ring
 * insertion end-to-end without PS5 hardware.
 */
static inline uint32_t opti_ps5vk_build_inline(OptiVkCommandBuffer cmd_buf,
                                               uint32_t           *dst,
                                               uint32_t            max_words,
                                               const void         *wait_address,
                                               uint32_t            wait_value,
                                               uint32_t           *marker,
                                               uint32_t            marker_value) {
    uint32_t       idx = 0u;
    const uint64_t mk  = (uint64_t)(uintptr_t)marker;
    (void)cmd_buf;
    if (!dst || !marker || max_words < 34u) {
        return 0u;
    }
    if (wait_address) {
        const uint64_t wa = (uint64_t)(uintptr_t)wait_address;
        dst[idx++] = OPTI_PS5VK_WAIT_REG_MEM64_HDR;
        dst[idx++] = OPTI_PS5VK_WAIT_GEQUAL_ME;
        dst[idx++] = (uint32_t)wa;
        dst[idx++] = (uint32_t)(wa >> 32);
        dst[idx++] = wait_value;
        dst[idx++] = 0u;
        dst[idx++] = 0xFFFFFFFFu;
        dst[idx++] = 0xFFFFFFFFu;
        dst[idx++] = OPTI_PS5VK_WAIT_POLL_INTERVAL;
    }
    /* Synthetic in-stream compute dispatch + 17-word ps5vk barrier */
    dst[idx++] = 0xC0031500u; /* DISPATCH_DIRECT (5 words) */
    dst[idx++] = 1u;
    dst[idx++] = 1u;
    dst[idx++] = 1u;
    dst[idx++] = 0x00000001u;
    /* 17-word barrier (8-word RELEASE_MEM + 9-word WAIT_REG_MEM64) */
    dst[idx++] = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst[idx++] = OPTI_PS5VK_BARRIER_EVENT_WORD;
    dst[idx++] = OPTI_PS5VK_BARRIER_DATA_SEL;
    dst[idx++] = 0u; /* fence lo (rewritten by pipeline) */
    dst[idx++] = 0u; /* fence hi */
    dst[idx++] = 1u; /* fence val */
    dst[idx++] = 0u;
    dst[idx++] = 0u;
    dst[idx++] = OPTI_PS5VK_WAIT_REG_MEM64_HDR;
    dst[idx++] = OPTI_PS5VK_WAIT_GEQUAL_PFP;
    dst[idx++] = 0u;
    dst[idx++] = 0u;
    dst[idx++] = 1u;
    dst[idx++] = 0u;
    dst[idx++] = 0xFFFFFFFFu;
    dst[idx++] = 0xFFFFFFFFu;
    dst[idx++] = OPTI_PS5VK_WAIT_POLL_INTERVAL;
    /* Completion marker RELEASE_MEM (8 words) */
    dst[idx++] = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst[idx++] = OPTI_PS5VK_BARRIER_EVENT_WORD;
    dst[idx++] = OPTI_PS5VK_BARRIER_DATA_SEL;
    dst[idx++] = (uint32_t)mk;
    dst[idx++] = (uint32_t)(mk >> 32);
    dst[idx++] = marker_value;
    dst[idx++] = 0u;
    dst[idx++] = 0u;
    return idx;
}

static inline void opti_ps5vk_flush_cache(const void *address, size_t bytes) {
    (void)address;
    (void)bytes;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static inline void opti_ps5vk_set_pool(void *base, uint64_t bytes) {
    (void)base;
    (void)bytes;
}

#endif /* __PROSPERO__ */

#ifdef __cplusplus
}
#endif

#endif /* OPTI_PS5VK_H */
