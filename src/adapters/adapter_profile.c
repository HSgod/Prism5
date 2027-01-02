/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * External/embedded game profile parser, strict byte-verified patch engine,
 * portable safe memory helpers, and profile-driven generic vtable hook adapter.
 *
 * Byte-verification safety & RELRO vtable swap methodology adapted from
 * ps5-mvfg / ps5-vicefx (GPL-3.0).
 */

#if !defined(_POSIX_C_SOURCE) && !defined(__PROSPERO__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__) && !defined(__PROSPERO__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#if !defined(__PROSPERO__)
#if defined(__SANITIZE_ADDRESS__)
#define OPTI_HOST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define OPTI_HOST_ASAN 1
#endif
#endif
#endif
#ifdef OPTI_HOST_ASAN
#include <sanitizer/asan_interface.h>
#endif

#include "adapter_internal.h"
#include "../../profiles/profiles_embedded.h"

#ifdef __PROSPERO__
extern int sceKernelQueryMemoryProtection(void     *addr,
                                          void    **start,
                                          void    **end,
                                          uint32_t *prot) __attribute__((weak));
extern uint64_t sceKernelGetTscFrequency(void) __attribute__((weak));
#define OPTI_PAGE_SIZE 0x4000ull
#else
#define OPTI_PAGE_SIZE 0x1000ull
#endif

/* =========================================================================
 * Zero-Syscall Monotonic Clock (RDTSC + Cached TSC Freq on PS5; CLOCK_MONOTONIC on Host)
 * ========================================================================= */
#ifdef __PROSPERO__
static uint64_t g_opti_tsc_freq = 0u;
#endif

void opti_adapter_init_clock(void) {
#ifdef __PROSPERO__
    if (__atomic_load_n(&g_opti_tsc_freq, __ATOMIC_ACQUIRE) == 0u) {
        uint64_t f = sceKernelGetTscFrequency ? sceKernelGetTscFrequency() : 0u;
        if (f < 100000000ull || f > 10000000000ull) {
            f = 3200000000ull; /* Safe PS5 Zen 2 fallback */
        }
        __atomic_store_n(&g_opti_tsc_freq, f, __ATOMIC_RELEASE);
    }
#endif
}

uint64_t opti_adapter_now_ns(void) {
#if defined(__PROSPERO__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t freq = __atomic_load_n(&g_opti_tsc_freq, __ATOMIC_ACQUIRE);
    uint32_t lo   = 0u;
    uint32_t hi   = 0u;
    uint64_t ticks;
    uint64_t sec;
    uint64_t rem;
    if (freq == 0u) {
        opti_adapter_init_clock();
        freq = __atomic_load_n(&g_opti_tsc_freq, __ATOMIC_ACQUIRE);
        if (freq == 0u) {
            freq = 3200000000ull;
        }
    }
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    ticks = ((uint64_t)hi << 32) | (uint64_t)lo;
    sec   = ticks / freq;
    rem   = ticks % freq;
    return sec * 1000000000ull + (rem * 1000000000ull) / freq;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }
    return 0u;
#endif
}

/* =========================================================================
 * Portable String & Hex Helpers (Strict C11, Zero POSIX Extensions Required)
 * ========================================================================= */
static int opti_ascii_tolower(int c) {
    if (c >= 'A' && c <= 'Z') {
        return c + ('a' - 'A');
    }
    return c;
}

static int opti_strcasecmp_local(const char *a, const char *b) {
    if (!a || !b) {
        return (a == b) ? 0 : (a ? 1 : -1);
    }
    while (*a && *b) {
        int ca = opti_ascii_tolower((unsigned char)*a);
        int cb = opti_ascii_tolower((unsigned char)*b);
        if (ca != cb) {
            return ca - cb;
        }
        ++a;
        ++b;
    }
    return opti_ascii_tolower((unsigned char)*a) - opti_ascii_tolower((unsigned char)*b);
}

static void opti_copy_str(char *dst, size_t dst_size, const char *src) {
    size_t n;
    if (!dst || dst_size == 0u) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    n = strlen(src);
    if (n >= dst_size) {
        n = dst_size - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static char *opti_trim_inplace(char *s) {
    size_t len;
    if (!s) {
        return s;
    }
    while (*s && isspace((unsigned char)*s)) {
        ++s;
    }
    len = strlen(s);
    while (len > 0u && isspace((unsigned char)s[len - 1u])) {
        s[--len] = '\0';
    }
    if (len >= 2u && ((s[0] == '"' && s[len - 1u] == '"') ||
                      (s[0] == '\'' && s[len - 1u] == '\''))) {
        s[len - 1u] = '\0';
        ++s;
    }
    return s;
}

static int opti_hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static int opti_parse_hex_bytes(const char *str,
                                uint8_t    *out,
                                size_t      max_len,
                                uint8_t    *len_out) {
    size_t      count = 0u;
    const char *p     = str;
    if (!str || !out || !len_out || max_len == 0u) {
        return -1;
    }
    while (*p) {
        int hi, lo;
        while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == ':')) {
            ++p;
        }
        if (!*p) {
            break;
        }
        if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
            p += 2;
        }
        hi = opti_hex_nibble(p[0]);
        lo = p[1] ? opti_hex_nibble(p[1]) : -1;
        if (hi < 0 || lo < 0 || count >= max_len) {
            return -1;
        }
        out[count++] = (uint8_t)((hi << 4) | lo);
        p += 2;
    }
    if (count == 0u) {
        return -1;
    }
    *len_out = (uint8_t)count;
    return 0;
}

static int opti_parse_u64(const char *s, uint64_t *out) {
    char              *end = NULL;
    unsigned long long v;
    if (!s || !*s || !out) {
        return -1;
    }
    errno = 0;
    v     = strtoull(s, &end, 0);
    if (errno != 0 || end == s) {
        return -1;
    }
    while (*end && isspace((unsigned char)*end)) {
        ++end;
    }
    if (*end != '\0') {
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

static int opti_parse_i64(const char *s, int64_t *out) {
    char     *end = NULL;
    long long v;
    if (!s || !*s || !out) {
        return -1;
    }
    errno = 0;
    v     = strtoll(s, &end, 0);
    if (errno != 0 || end == s) {
        return -1;
    }
    while (*end && isspace((unsigned char)*end)) {
        ++end;
    }
    if (*end != '\0') {
        return -1;
    }
    *out = (int64_t)v;
    return 0;
}

static int opti_parse_f32(const char *s, float *out) {
    char  *end = NULL;
    double v;
    if (!s || !*s || !out) {
        return -1;
    }
    errno = 0;
    v     = strtod(s, &end);
    if (errno != 0 || end == s || v != v) {
        return -1;
    }
    *out = (float)v;
    return 0;
}

/* =========================================================================
 * Masked Binary Signature Scanner (Shared Across Adapters)
 * ========================================================================= */
const uint8_t *opti_mem_find_bytes(const uint8_t *buf,
                                   size_t         buf_len,
                                   const uint8_t *needle,
                                   size_t         needle_len) {
    const uint8_t *cur;
    size_t         rem;
    if (!buf || !needle || needle_len == 0u || buf_len < needle_len) {
        return NULL;
    }
    cur = buf;
    rem = (buf_len - needle_len) + 1u;
    while (rem > 0u) {
        const uint8_t *hit = (const uint8_t *)memchr(cur, (int)needle[0], rem);
        if (!hit) {
            return NULL;
        }
        if (needle_len == 1u || memcmp(hit + 1u, needle + 1u, needle_len - 1u) == 0) {
            return hit;
        }
        rem -= (size_t)(hit - cur) + 1u;
        cur  = hit + 1u;
    }
    return NULL;
}

const uint8_t *opti_mem_find_ascii_or_utf16le(const uint8_t *buf,
                                              size_t         buf_len,
                                              const char    *needle,
                                              int           *is_utf16_out) {
    uint8_t        pat16[128];
    size_t         nlen;
    size_t         i;
    const uint8_t *hit;

    if (is_utf16_out) {
        *is_utf16_out = 0;
    }
    if (!buf || !needle || needle[0] == '\0') {
        return NULL;
    }
    nlen = strlen(needle);
    if (nlen == 0u || nlen > 63u) {
        return NULL;
    }

    hit = opti_mem_find_bytes(buf, buf_len, (const uint8_t *)needle, nlen);
    if (hit) {
        return hit;
    }

    if (buf_len < nlen * 2u) {
        return NULL;
    }
    for (i = 0u; i < nlen; ++i) {
        pat16[2u * i]      = (uint8_t)needle[i];
        pat16[2u * i + 1u] = 0x00u;
    }
    hit = opti_mem_find_bytes(buf, buf_len, pat16, nlen * 2u);
    if (hit && is_utf16_out) {
        *is_utf16_out = 1;
    }
    return hit;
}

const uint8_t *opti_sigscan_buffer(const uint8_t *buf,
                                   size_t         buf_len,
                                   const uint8_t *pattern,
                                   const uint8_t *mask,
                                   size_t         pat_len) {
    size_t i, j, limit;
    if (!buf || !pattern || !mask || pat_len == 0u || buf_len < pat_len) {
        return NULL;
    }
    limit = buf_len - pat_len;
    if (mask[0] == 0xFFu) {
        size_t pos = 0u;
        while (pos <= limit) {
            const uint8_t *hit = (const uint8_t *)memchr(buf + pos, (int)pattern[0], (limit - pos) + 1u);
            int            matched = 1;
            if (!hit) {
                return NULL;
            }
            i = (size_t)(hit - buf);
            for (j = 1u; j < pat_len; ++j) {
                if (mask[j] != 0u && ((buf[i + j] & mask[j]) != (pattern[j] & mask[j]))) {
                    matched = 0;
                    break;
                }
            }
            if (matched) {
                return hit;
            }
            pos = i + 1u;
        }
        return NULL;
    }
    for (i = 0u; i <= limit; ++i) {
        int matched = 1;
        for (j = 0u; j < pat_len; ++j) {
            if (mask[j] != 0u && ((buf[i + j] & mask[j]) != (pattern[j] & mask[j]))) {
                matched = 0;
                break;
            }
        }
        if (matched) {
            return buf + i;
        }
    }
    return NULL;
}

int opti_sigscan_parse_pattern(const char *str,
                               uint8_t    *pattern_out,
                               uint8_t    *mask_out,
                               size_t      max_len,
                               uint8_t    *len_out) {
    size_t      count = 0u;
    const char *p     = str;
    if (!str || !pattern_out || !mask_out || !len_out || max_len == 0u) {
        return -1;
    }
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) {
            ++p;
        }
        if (!*p) {
            break;
        }
        if (count >= max_len) {
            return -1;
        }
        if (p[0] == '?') {
            pattern_out[count] = 0x00u;
            mask_out[count]    = 0x00u;
            ++count;
            ++p;
            if (*p == '?') {
                ++p;
            }
        } else {
            int hi, lo;
            if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
                p += 2;
            }
            hi = opti_hex_nibble(p[0]);
            lo = p[1] ? opti_hex_nibble(p[1]) : -1;
            if (hi < 0 || lo < 0) {
                return -1;
            }
            pattern_out[count] = (uint8_t)((hi << 4) | lo);
            mask_out[count]    = 0xFFu;
            ++count;
            p += 2;
        }
    }
    if (count == 0u) {
        return -1;
    }
    *len_out = (uint8_t)count;
    return 0;
}

/* =========================================================================
 * Portable Safe Memory Helpers (PS5 __PROSPERO__ & Host Unit Tests)
 * Lock-Free, munmap-Safe 2-Tier VMA Protection Cache (64 slots = 2048 B BSS)
 * ========================================================================= */
#define OPTI_VMA_CACHE_SLOTS  64u
#define OPTI_VMA_LARGE_BYTES  (1024ull * 1024ull)
#define OPTI_VMA_LARGE_TTL_NS UINT64_C(250000000) /* 250 ms TTL for >= 1 MiB pools */

typedef struct OptiVmaCacheSlot {
    uint64_t start;
    uint64_t end;
    uint64_t stamp_ns; /* Large (>= 1 MiB): timestamp ns; Small (< 1 MiB): epoch_id */
    uint32_t gen;      /* Matches g_vma_cache_gen */
    uint16_t prot;     /* bit0 = R, bit1 = W */
    uint8_t  is_small; /* 1 = < 1 MiB (epoch-scoped), 0 = >= 1 MiB (TTL-scoped) */
    uint8_t  valid;
} OptiVmaCacheSlot;

#define OPTI_VMA_EPOCH_THREADS 64u
#define OPTI_VMA_DEPTH_BUSY    0x80000000u

typedef struct OptiVmaThreadEpoch {
    volatile uint64_t tid;
    volatile uint32_t depth;
    uint32_t          _pad;
    volatile uint64_t epoch_id;
} OptiVmaThreadEpoch;

static volatile uint32_t  g_vma_cache_seq        = 0u;
static volatile uint32_t  g_vma_cache_gen        = 1u;
static volatile uint64_t  g_vma_epoch_id         = 1u;
static volatile uint32_t  g_vma_cache_mru        = 0u;
static volatile uint32_t  g_vma_cache_next_evict = 0u;
static volatile uint64_t  g_vma_cache_hits_ctr   = 0u;
static OptiVmaCacheSlot   g_vma_cache[OPTI_VMA_CACHE_SLOTS];
static OptiVmaThreadEpoch g_vma_thread_epochs[OPTI_VMA_EPOCH_THREADS];

static uint64_t opti_vma_cur_tid(void) {
    uint64_t tid = (uint64_t)(uintptr_t)pthread_self();
    return (tid != 0u) ? tid : 1u;
}

static uint64_t opti_vma_next_epoch_id(void) {
    uint64_t eid = __atomic_add_fetch(&g_vma_epoch_id, 1u, __ATOMIC_ACQ_REL);
    if (eid == 0u) {
        eid = __atomic_add_fetch(&g_vma_epoch_id, 1u, __ATOMIC_ACQ_REL);
    }
    return eid;
}

static OptiVmaThreadEpoch *opti_vma_find_slot(uint64_t tid) {
    uint32_t i;
    for (i = 0u; i < OPTI_VMA_EPOCH_THREADS; ++i) {
        if (__atomic_load_n(&g_vma_thread_epochs[i].tid, __ATOMIC_ACQUIRE) == tid) {
            return &g_vma_thread_epochs[i];
        }
    }
    return NULL;
}

void opti_mem_vma_cache_invalidate(void) {
    uint32_t g = __atomic_add_fetch(&g_vma_cache_gen, 1u, __ATOMIC_ACQ_REL);
    if (g == 0u) {
        (void)__atomic_add_fetch(&g_vma_cache_gen, 1u, __ATOMIC_ACQ_REL);
    }
    (void)__atomic_fetch_add(&g_vma_epoch_id, 1u, __ATOMIC_ACQ_REL);
}

void opti_mem_vma_epoch_begin(void) {
    const uint64_t tid = opti_vma_cur_tid();
    uint32_t       i;

    /* Fast path: nested (re-entrant) epoch on a slot already owned by this thread.
     * Ownership invariant: a slot holds tid != 0 only while depth >= 1 (or BUSY during
     * acquire/release), and opti_mem_vma_epoch_end() clears tid = 0 under BUSY before
     * returning depth to 0 - so no other thread can steal or mutate this thread's slot. */
    for (i = 0u; i < OPTI_VMA_EPOCH_THREADS; ++i) {
        OptiVmaThreadEpoch *te = &g_vma_thread_epochs[i];
        if (__atomic_load_n(&te->tid, __ATOMIC_ACQUIRE) == tid) {
            uint32_t d = __atomic_load_n(&te->depth, __ATOMIC_ACQUIRE);
            while (d > 0u && (d & OPTI_VMA_DEPTH_BUSY) == 0u) {
                if (d == (OPTI_VMA_DEPTH_BUSY - 1u)) {
                    return;
                }
                if (__atomic_compare_exchange_n(&te->depth, &d, d + 1u,
                                                0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    return;
                }
            }
        }
    }
    /* Claim a free slot (depth == 0, tid == 0) atomically via OPTI_VMA_DEPTH_BUSY */
    for (i = 0u; i < OPTI_VMA_EPOCH_THREADS; ++i) {
        OptiVmaThreadEpoch *te = &g_vma_thread_epochs[i];
        if (__atomic_load_n(&te->depth, __ATOMIC_ACQUIRE) == 0u) {
            uint32_t zdep = 0u;
            if (__atomic_compare_exchange_n(&te->depth, &zdep, OPTI_VMA_DEPTH_BUSY,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                if (__atomic_load_n(&te->tid, __ATOMIC_ACQUIRE) == 0u) {
                    __atomic_store_n(&te->epoch_id, opti_vma_next_epoch_id(), __ATOMIC_RELEASE);
                    __atomic_store_n(&te->tid, tid, __ATOMIC_RELEASE);
                    __atomic_store_n(&te->depth, 1u, __ATOMIC_RELEASE);
                    return;
                }
                __atomic_store_n(&te->depth, 0u, __ATOMIC_RELEASE);
            }
        }
    }
}

void opti_mem_vma_epoch_end(void) {
    const uint64_t      my_tid = opti_vma_cur_tid();
    OptiVmaThreadEpoch *te     = opti_vma_find_slot(my_tid);
    uint32_t            prev;
    if (!te) {
        return;
    }
    prev = __atomic_load_n(&te->depth, __ATOMIC_ACQUIRE);
    for (;;) {
        if (prev == 0u || (prev & OPTI_VMA_DEPTH_BUSY) != 0u ||
            __atomic_load_n(&te->tid, __ATOMIC_ACQUIRE) != my_tid) {
            return;
        }
        if (prev == 1u) {
            if (__atomic_compare_exchange_n(&te->depth, &prev, OPTI_VMA_DEPTH_BUSY,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                __atomic_store_n(&te->epoch_id, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&te->tid, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&te->depth, 0u, __ATOMIC_RELEASE);
                return;
            }
        } else {
            if (__atomic_compare_exchange_n(&te->depth, &prev, prev - 1u,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                return;
            }
        }
    }
}

uint64_t opti_mem_vma_cache_hits(void) {
    return __atomic_load_n(&g_vma_cache_hits_ctr, __ATOMIC_RELAXED);
}

#ifdef OPTI_HOST_ASAN
#ifdef __APPLE__
extern uintptr_t __asan_shadow_memory_dynamic_address;
#endif

static int opti_mem_is_asan_shadow(uint64_t addr) {
    static size_t s_scale  = 0u;
    static size_t s_offset = 0u;
    static int    s_init   = 0;
    uint64_t      sh_lo;
    uint64_t      sh_hi;
    if (addr >= UINT64_C(0x0000800000000000)) {
        return 1;
    }
    if (!__atomic_load_n(&s_init, __ATOMIC_ACQUIRE)) {
        size_t sc  = 0u;
        size_t off = 0u;
        __asan_get_shadow_mapping(&sc, &off);
#ifdef __APPLE__
        /* On macOS, linking -lpthread pulls libSystem.B.dylib ahead of the ASan
         * runtime so libSystem's stub __asan_get_shadow_mapping() writes 0, 0.
         * Fall back to the live ASan runtime dynamic shadow base symbol. */
        if (off == 0u && __asan_shadow_memory_dynamic_address != 0u) {
            off = (size_t)__asan_shadow_memory_dynamic_address;
            if (sc == 0u) {
                sc = 3u;
            }
        }
#endif
        s_scale  = sc;
        s_offset = off;
        __atomic_store_n(&s_init, 1, __ATOMIC_RELEASE);
    }
    if (s_offset == 0u || s_scale >= 48u) {
        return 0;
    }
    sh_lo = ((uint64_t)s_offset >= 0x10000ull) ? ((uint64_t)s_offset - 0x10000ull) : (uint64_t)s_offset;
    sh_hi = (uint64_t)s_offset + (UINT64_C(0x00007FFFFFFFFFFF) >> s_scale);
    return (addr >= sh_lo && addr <= sh_hi) ? 1 : 0;
}
#endif

int opti_mem_is_plausible_addr(uint64_t addr) {
#ifdef __PROSPERO__
    return addr >= 0x10000ull && addr < 0x0000800000000000ull;
#else
    if (addr < 0x1000ull) {
        return 0;
    }
#ifdef OPTI_HOST_ASAN
    if (opti_mem_is_asan_shadow(addr)) {
        return 0;
    }
#endif
    return 1;
#endif
}

static int opti_vma_probe_os(uint64_t  addr,
                             uint64_t *start_out,
                             uint64_t *end_out,
                             uint32_t *prot_out) {
#ifdef __PROSPERO__
    void    *ms = NULL;
    void    *me = NULL;
    uint32_t p  = 0u;
    if (!sceKernelQueryMemoryProtection) {
        return 0;
    }
    if (sceKernelQueryMemoryProtection((void *)(uintptr_t)addr, &ms, &me, &p) != 0) {
        return 0;
    }
    if ((uint64_t)(uintptr_t)ms > addr || (uint64_t)(uintptr_t)me <= addr) {
        return 0;
    }
    *start_out = (uint64_t)(uintptr_t)ms;
    *end_out   = (uint64_t)(uintptr_t)me;
    *prot_out  = p & 3u;
    return 1;
#elif defined(__APPLE__)
    mach_vm_address_t              r_addr = (mach_vm_address_t)addr;
    mach_vm_size_t                 r_size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t         cnt = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t                    obj = MACH_PORT_NULL;
    kern_return_t                  kr;
    uint64_t                       mend;
    uint32_t                       p = 0u;

    kr = mach_vm_region(mach_task_self(), &r_addr, &r_size,
                        VM_REGION_BASIC_INFO_64,
                        (vm_region_info_t)&info, &cnt, &obj);
    if (obj != MACH_PORT_NULL) {
        mach_port_deallocate(mach_task_self(), obj);
    }
    if (kr != KERN_SUCCESS || (uint64_t)r_addr > addr || r_size == 0) {
        return 0;
    }
    mend = (uint64_t)r_addr + (uint64_t)r_size;
    if (mend <= addr) {
        return 0;
    }
    if ((info.protection & VM_PROT_READ) != 0) {
        p |= 1u;
    }
    if ((info.protection & VM_PROT_WRITE) != 0) {
        p |= 2u;
    }
    *start_out = (uint64_t)r_addr;
    *end_out   = mend;
    *prot_out  = p;
    return 1;
#elif defined(__linux__)
    FILE *mf = fopen("/proc/self/maps", "r");
    char  line[512];
    int   found = 0;
    if (!mf) {
        return 0;
    }
    while (fgets(line, (int)sizeof(line), mf) != NULL) {
        unsigned long long lo = 0ull;
        unsigned long long hi = 0ull;
        char               perms[8];
        if (strchr(line, '\n') == NULL) {
            int ch;
            while ((ch = fgetc(mf)) != '\n' && ch != EOF) {
            }
        }
        memset(perms, 0, sizeof(perms));
        if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) {
            continue;
        }
        if ((uint64_t)hi <= addr) {
            continue;
        }
        if ((uint64_t)lo > addr) {
            break;
        }
        *start_out = (uint64_t)lo;
        *end_out   = (uint64_t)hi;
        *prot_out  = (perms[0] == 'r' ? 1u : 0u) | (perms[1] == 'w' ? 2u : 0u);
        found      = 1;
        break;
    }
    fclose(mf);
    return found;
#else
    (void)addr;
    *start_out = addr;
    *end_out   = addr + 4096ull;
    *prot_out  = 3u;
    return 1;
#endif
}

static int opti_vma_slot_matches(const OptiVmaCacheSlot *sl,
                                 uint64_t                addr,
                                 uint32_t                cur_gen,
                                 uint32_t                cur_depth,
                                 uint64_t                cur_eid,
                                 uint64_t               *now_ns_io) {
    if (!sl->valid || sl->gen != cur_gen || addr < sl->start || addr >= sl->end) {
        return 0;
    }
    if (sl->is_small) {
        return (cur_depth > 0u && sl->stamp_ns == cur_eid) ? 1 : 0;
    }
    if (*now_ns_io == 0u) {
        *now_ns_io = opti_adapter_now_ns();
    }
    if (*now_ns_io == 0u || *now_ns_io < sl->stamp_ns) {
        return 0;
    }
    return ((*now_ns_io - sl->stamp_ns) < OPTI_VMA_LARGE_TTL_NS) ? 1 : 0;
}

static int opti_vma_query_cached(uint64_t  addr,
                                 uint64_t *start_out,
                                 uint64_t *end_out,
                                 uint32_t *prot_out) {
    const uint64_t      my_tid    = opti_vma_cur_tid();
    OptiVmaThreadEpoch *te        = opti_vma_find_slot(my_tid);
    uint32_t            cur_gen   = __atomic_load_n(&g_vma_cache_gen, __ATOMIC_ACQUIRE);
    uint32_t            raw_dep   = te ? __atomic_load_n(&te->depth, __ATOMIC_ACQUIRE) : 0u;
    uint32_t            cur_depth =
        (te && (raw_dep & OPTI_VMA_DEPTH_BUSY) == 0u &&
         __atomic_load_n(&te->tid, __ATOMIC_ACQUIRE) == my_tid)
            ? raw_dep
            : 0u;
    uint64_t            cur_eid   = (te && cur_depth > 0u)
                                        ? __atomic_load_n(&te->epoch_id, __ATOMIC_ACQUIRE)
                                        : 0u;
    uint64_t            now_ns    = 0u;
    uint32_t tries;
    uint64_t ms   = 0u;
    uint64_t me   = 0u;
    uint32_t prot = 0u;

    /* Lock-free seqlock lookup (MRU slot first -> ~8 ns L1 hit, never blocks!) */
    for (tries = 0u; tries < 2u; ++tries) {
        uint32_t s1 = __atomic_load_n(&g_vma_cache_seq, __ATOMIC_ACQUIRE);
        uint32_t s2;
        uint32_t mru;
        int      hit   = 0;
        uint32_t hit_i = 0u;
        uint64_t h_ms  = 0u;
        uint64_t h_me  = 0u;
        uint32_t h_pr  = 0u;

        if ((s1 & 1u) != 0u) {
            continue;
        }
        mru = __atomic_load_n(&g_vma_cache_mru, __ATOMIC_RELAXED) & (OPTI_VMA_CACHE_SLOTS - 1u);
        {
            OptiVmaCacheSlot sl = g_vma_cache[mru];
            if (opti_vma_slot_matches(&sl, addr, cur_gen, cur_depth, cur_eid, &now_ns)) {
                hit   = 1;
                hit_i = mru;
                h_ms  = sl.start;
                h_me  = sl.end;
                h_pr  = sl.prot;
            }
        }
        if (!hit) {
            uint32_t idx;
            for (idx = 0u; idx < OPTI_VMA_CACHE_SLOTS; ++idx) {
                OptiVmaCacheSlot sl;
                if (idx == mru) {
                    continue;
                }
                sl = g_vma_cache[idx];
                if (opti_vma_slot_matches(&sl, addr, cur_gen, cur_depth, cur_eid, &now_ns)) {
                    hit   = 1;
                    hit_i = idx;
                    h_ms  = sl.start;
                    h_me  = sl.end;
                    h_pr  = sl.prot;
                    break;
                }
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        s2 = __atomic_load_n(&g_vma_cache_seq, __ATOMIC_ACQUIRE);
        if (s1 == s2) {
            if (hit) {
                if (hit_i != mru) {
                    __atomic_store_n(&g_vma_cache_mru, hit_i, __ATOMIC_RELAXED);
                }
                (void)__atomic_fetch_add(&g_vma_cache_hits_ctr, 1u, __ATOMIC_RELAXED);
                *start_out = h_ms;
                *end_out   = h_me;
                *prot_out  = h_pr;
                return 1;
            }
            break;
        }
    }

    if (!opti_vma_probe_os(addr, &ms, &me, &prot)) {
        return 0;
    }

    /* Only cache readable VMAs: on PS5 (__PROSPERO__), scope ALL VMAs strictly to the active
     * submit epoch so UE5/Decima level-load munmap() pools can never hit a stale 250 ms entry! */
    if ((prot & 1u) != 0u && me > ms) {
        uint8_t is_small;
#ifdef __PROSPERO__
        is_small = 1u;
#else
        is_small = ((me - ms) < OPTI_VMA_LARGE_BYTES) ? 1u : 0u;
#endif
        if (!is_small || (cur_depth > 0u && cur_eid != 0u)) {
            uint32_t s = __atomic_load_n(&g_vma_cache_seq, __ATOMIC_RELAXED);
            if ((s & 1u) == 0u &&
                __atomic_compare_exchange_n(&g_vma_cache_seq, &s, s + 1u, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t w_gen   = __atomic_load_n(&g_vma_cache_gen, __ATOMIC_ACQUIRE);
                uint32_t w_depth = cur_depth;
                uint64_t w_eid   = cur_eid;
                __atomic_thread_fence(__ATOMIC_RELEASE);
                if (!is_small || (w_depth > 0u && w_eid != 0u)) {
                    uint32_t dst = OPTI_VMA_CACHE_SLOTS;
                    uint32_t k;
                    if (!is_small && now_ns == 0u) {
                        now_ns = opti_adapter_now_ns();
                    }
                    for (k = 0u; k < OPTI_VMA_CACHE_SLOTS; ++k) {
                        if (!g_vma_cache[k].valid || g_vma_cache[k].gen != w_gen) {
                            if (dst == OPTI_VMA_CACHE_SLOTS) {
                                dst = k;
                            }
                        } else if (g_vma_cache[k].start == ms && g_vma_cache[k].end == me) {
                            dst = k;
                            break;
                        }
                    }
                    if (dst == OPTI_VMA_CACHE_SLOTS) {
                        dst = __atomic_fetch_add(&g_vma_cache_next_evict, 1u, __ATOMIC_RELAXED) &
                              (OPTI_VMA_CACHE_SLOTS - 1u);
                    }
                    g_vma_cache[dst].start    = ms;
                    g_vma_cache[dst].end      = me;
                    g_vma_cache[dst].stamp_ns = is_small ? w_eid : now_ns;
                    g_vma_cache[dst].gen      = w_gen;
                    g_vma_cache[dst].prot     = (uint16_t)(prot & 3u);
                    g_vma_cache[dst].is_small = is_small;
                    g_vma_cache[dst].valid    = 1u;
                    __atomic_store_n(&g_vma_cache_mru, dst, __ATOMIC_RELAXED);
                }
                __atomic_store_n(&g_vma_cache_seq, s + 2u, __ATOMIC_RELEASE);
            }
        }
    }

    *start_out = ms;
    *end_out   = me;
    *prot_out  = prot;
    return 1;
}

size_t opti_mem_readable_span(uint64_t addr, size_t max_len) {
    if (!opti_mem_is_plausible_addr(addr) || max_len == 0u) {
        return 0u;
    }
#if defined(__PROSPERO__) || defined(__APPLE__) || defined(__linux__)
    {
        size_t   covered = 0u;
        unsigned hops;
        for (hops = 0u; hops < 64u && covered < max_len; ++hops) {
            uint64_t ms   = 0u;
            uint64_t me   = 0u;
            uint32_t prot = 0u;
            uint64_t cur  = addr + (uint64_t)covered;
            size_t   chunk;
            if (cur < addr || !opti_mem_is_plausible_addr(cur)) {
                break;
            }
            if (!opti_vma_query_cached(cur, &ms, &me, &prot)) {
                break;
            }
            if ((prot & 1u) == 0u || ms > cur || me <= cur) {
                break;
            }
            chunk = (size_t)(me - cur);
            if (chunk > max_len - covered) {
                chunk = max_len - covered;
            }
#ifdef OPTI_HOST_ASAN
            if (chunk > 0u && opti_mem_is_asan_shadow(cur + (uint64_t)chunk - 1ull)) {
                break;
            }
#endif
            covered += chunk;
        }
#ifdef OPTI_HOST_ASAN
        if (covered > 0u) {
            void *poison = __asan_region_is_poisoned((void *)(uintptr_t)addr, covered);
            if (poison != NULL) {
                uintptr_t p_va = (uintptr_t)poison;
                uintptr_t a_va = (uintptr_t)addr;
                covered        = (p_va > a_va) ? (size_t)(p_va - a_va) : 0u;
            }
        }
#endif
        return covered;
    }
#else
    return max_len;
#endif
}

int opti_mem_is_readable(uint64_t addr, size_t len) {
    if (!opti_mem_is_plausible_addr(addr) || len == 0u) {
        return 0;
    }
    if (addr + (uint64_t)len < addr) {
        return 0;
    }
    return opti_mem_readable_span(addr, len) >= len ? 1 : 0;
}

int opti_mem_for_each_readable_vma(uintptr_t         base,
                                   size_t            size,
                                   size_t            max_read_bytes,
                                   OptiReadableVmaCb cb,
                                   void             *user) {
    uint64_t cur;
    uint64_t range_end;
    size_t   cap;
    size_t   total_read = 0u;

    if (!cb || size == 0u || !opti_mem_is_plausible_addr((uint64_t)base)) {
        return -1;
    }
    cur       = (uint64_t)base;
    range_end = cur + (uint64_t)size;
    if (range_end < cur) {
        return -1;
    }
    cap = (max_read_bytes == 0u) ? (size_t)OPTI_VMA_SCAN_DEFAULT_CAP : max_read_bytes;

#ifdef __PROSPERO__
    if (!sceKernelQueryMemoryProtection) {
        return -1;
    }
    {
        unsigned hops;
        unsigned unmapped_streak = 0u;
        for (hops = 0u; hops < 512u && cur < range_end && total_read < cap; ++hops) {
            void    *start = NULL;
            void    *end   = NULL;
            uint32_t prot  = 0u;
            uint64_t mend;
            uint64_t next_cur;
            size_t   chunk;
            int      cb_rc;

            if (sceKernelQueryMemoryProtection((void *)(uintptr_t)cur, &start, &end, &prot) != 0) {
                /* Skip bounded unmapped gaps (e.g. guard pages between PT_LOAD segments) */
                uint64_t step = (unmapped_streak < 16u) ? OPTI_PAGE_SIZE : (256ull * 1024ull);
                uint64_t aligned;
                unmapped_streak++;
                if (unmapped_streak > 64u) {
                    break;
                }
                aligned = (cur + step) & ~(OPTI_PAGE_SIZE - 1ull);
                if (aligned <= cur || aligned >= range_end) {
                    break;
                }
                cur = aligned;
                continue;
            }
            unmapped_streak = 0u;
            mend            = (uint64_t)(uintptr_t)end;
            if (mend <= cur) {
                break;
            }
            next_cur = (mend > range_end) ? range_end : mend;

            /* PS5 XOM (--x, prot=0x4/0x14) or PROT_NONE (0x0): jump straight to VMA end in 1 syscall! */
            if ((prot & 1u) == 0u) {
                cur = next_cur;
                continue;
            }

            chunk = (size_t)(next_cur - cur);
            if (chunk > cap - total_read) {
                chunk = cap - total_read;
            }
            cb_rc = cb((const uint8_t *)(uintptr_t)cur, chunk, cur - (uint64_t)base, user);
            total_read += chunk;
            if (cb_rc != 0) {
                return cb_rc;
            }
            cur = next_cur;
        }
        return 0;
    }
#elif defined(__APPLE__)
    {
        unsigned hops;
        for (hops = 0u; hops < 512u && cur < range_end && total_read < cap; ++hops) {
            mach_vm_address_t              r_addr = (mach_vm_address_t)cur;
            mach_vm_size_t                 r_size = 0;
            vm_region_basic_info_data_64_t info;
            mach_msg_type_number_t         cnt = VM_REGION_BASIC_INFO_COUNT_64;
            mach_port_t                    obj = MACH_PORT_NULL;
            kern_return_t                  kr;
            uint64_t                       vma_end;
            uint64_t                       next_cur;
            size_t                         chunk;
            int                            cb_rc;

            kr = mach_vm_region(mach_task_self(), &r_addr, &r_size,
                                VM_REGION_BASIC_INFO_64,
                                (vm_region_info_t)&info, &cnt, &obj);
            if (obj != MACH_PORT_NULL) {
                mach_port_deallocate(mach_task_self(), obj);
            }
            if (kr != KERN_SUCCESS || r_size == 0) {
                break;
            }
            if ((uint64_t)r_addr >= range_end) {
                break;
            }
            if ((uint64_t)r_addr > cur) {
                cur = (uint64_t)r_addr;
            }
            vma_end = (uint64_t)r_addr + (uint64_t)r_size;
            if (vma_end <= cur) {
                break;
            }
            next_cur = (vma_end > range_end) ? range_end : vma_end;

            if ((info.protection & VM_PROT_READ) == 0) {
                cur = next_cur;
                continue;
            }

            chunk = (size_t)(next_cur - cur);
            if (chunk > cap - total_read) {
                chunk = cap - total_read;
            }
            cb_rc = cb((const uint8_t *)(uintptr_t)cur, chunk, cur - (uint64_t)base, user);
            total_read += chunk;
            if (cb_rc != 0) {
                return cb_rc;
            }
            cur = next_cur;
        }
        return 0;
    }
#elif defined(__linux__)
    {
        FILE *mf = fopen("/proc/self/maps", "r");
        char  line[512];
        if (!mf) {
            return -1;
        }
        while (cur < range_end && total_read < cap && fgets(line, (int)sizeof(line), mf) != NULL) {
            unsigned long long lo = 0ull;
            unsigned long long hi = 0ull;
            char               perms[8];
            uint64_t           next_cur;
            size_t             chunk;
            int                cb_rc;

            if (strchr(line, '\n') == NULL) {
                int ch;
                while ((ch = fgetc(mf)) != '\n' && ch != EOF) {
                }
            }
            memset(perms, 0, sizeof(perms));
            if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) {
                continue;
            }
            if ((uint64_t)hi <= cur) {
                continue;
            }
            if ((uint64_t)lo >= range_end) {
                break;
            }
            if ((uint64_t)lo > cur) {
                cur = (uint64_t)lo;
            }
            next_cur = ((uint64_t)hi > range_end) ? range_end : (uint64_t)hi;
            if (perms[0] != 'r') {
                cur = next_cur;
                continue;
            }
            chunk = (size_t)(next_cur - cur);
            if (chunk > cap - total_read) {
                chunk = cap - total_read;
            }
            cb_rc = cb((const uint8_t *)(uintptr_t)cur, chunk, cur - (uint64_t)base, user);
            total_read += chunk;
            if (cb_rc != 0) {
                fclose(mf);
                return cb_rc;
            }
            cur = next_cur;
        }
        fclose(mf);
        return 0;
    }
#else
    {
        size_t chunk = (size > cap) ? cap : size;
        return cb((const uint8_t *)(uintptr_t)base, chunk, 0u, user);
    }
#endif
}

int opti_mem_is_writable(uint64_t addr, size_t len) {
    if (!opti_mem_is_plausible_addr(addr) || len == 0u) {
        return 0;
    }
    if (addr + (uint64_t)len < addr) {
        return 0;
    }
#if defined(__PROSPERO__) || defined(__APPLE__) || defined(__linux__)
    {
        size_t   covered = 0u;
        unsigned hops;
        for (hops = 0u; hops < 64u && covered < len; ++hops) {
            uint64_t ms   = 0u;
            uint64_t me   = 0u;
            uint32_t prot = 0u;
            uint64_t cur  = addr + (uint64_t)covered;
            size_t   chunk;
            if (cur < addr) {
                return 0;
            }
            if (!opti_vma_query_cached(cur, &ms, &me, &prot)) {
                return 0;
            }
            if ((prot & 3u) != 3u || ms > cur || me <= cur) {
                return 0;
            }
            chunk = (size_t)(me - cur);
            if (chunk > len - covered) {
                chunk = len - covered;
            }
            covered += chunk;
        }
        return covered >= len ? 1 : 0;
    }
#else
    return 1;
#endif
}

uint32_t opti_mem_query_prot(uint64_t addr) {
    if (!opti_mem_is_plausible_addr(addr)) {
        return 0u;
    }
#ifdef __PROSPERO__
    if (sceKernelQueryMemoryProtection) {
        void    *start = NULL;
        void    *end   = NULL;
        uint32_t prot  = 0u;
        if (sceKernelQueryMemoryProtection((void *)(uintptr_t)addr, &start, &end, &prot) != 0) {
            return 0u;
        }
        return prot;
    }
#endif
    return opti_mem_is_readable(addr, 4u) ? 3u : 0u;
}

int opti_mem_read_safe(uint64_t addr, void *dst, size_t len) {
    if (!dst || len == 0u || !opti_mem_is_readable(addr, len)) {
        return -1;
    }
    memcpy(dst, (const void *)(uintptr_t)addr, len);
    return 0;
}

int opti_mem_write_safe(uint64_t addr, const void *src, size_t len) {
    if (!src || len == 0u || !opti_mem_is_plausible_addr(addr) ||
        addr + (uint64_t)len < addr) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        uint64_t page_mask = OPTI_PAGE_SIZE - 1ull;
        uint64_t page      = addr & ~page_mask;
        size_t   span      = (size_t)(((addr + (uint64_t)len + page_mask) & ~page_mask) - page);
        void    *ms        = NULL;
        void    *me        = NULL;
        uint32_t orig_prot = 0u;
        int      cpu_prot  = 0;
        int      need_lift = 1;
        if (!sceKernelQueryMemoryProtection ||
            sceKernelQueryMemoryProtection((void *)(uintptr_t)addr, &ms, &me, &orig_prot) != 0 ||
            (uint64_t)(uintptr_t)ms > addr ||
            addr + (uint64_t)len > (uint64_t)(uintptr_t)me) {
            return -1;
        }
        cpu_prot = (int)(orig_prot & 7u);
        if ((cpu_prot & (PROT_READ | PROT_WRITE)) == (PROT_READ | PROT_WRITE)) {
            need_lift = 0;
        }
        if (need_lift) {
            if (mprotect((void *)(uintptr_t)page, span, PROT_READ | PROT_WRITE) != 0) {
                const uint64_t mask4 = 0xFFFull;
                const uint64_t page4 = addr & ~mask4;
                const size_t   span4 = (size_t)(((addr + (uint64_t)len + mask4) & ~mask4) - page4);
                if (mprotect((void *)(uintptr_t)page4, span4, PROT_READ | PROT_WRITE) != 0) {
                    return -1;
                }
                page = page4;
                span = span4;
            }
        }
        memcpy((void *)(uintptr_t)addr, src, len);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (need_lift) {
            (void)mprotect((void *)(uintptr_t)page, span, cpu_prot);
        }
    }
#else
    memcpy((void *)(uintptr_t)addr, src, len);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
    opti_mem_vma_cache_invalidate();
    return 0;
}

int opti_mem_write_relro_ptr(uint64_t slot_addr, uint64_t expected_val, uint64_t new_val) {
    uint64_t cur = 0u;
    uint64_t rb  = 0u;
    if ((slot_addr & 7ull) != 0ull || !opti_mem_is_readable(slot_addr, sizeof(cur))) {
        return -1;
    }
    memcpy(&cur, (const void *)(uintptr_t)slot_addr, sizeof(cur));
    if (cur != expected_val) {
        return -2; /* Byte/pointer verification failed — refuse to write! */
    }
#ifdef __PROSPERO__
    {
        uint64_t page      = slot_addr & ~(OPTI_PAGE_SIZE - 1ull);
        size_t   span      = (size_t)OPTI_PAGE_SIZE;
        void    *ms        = NULL;
        void    *me        = NULL;
        uint32_t orig_prot = 0u;
        int      cpu_prot  = 0;
        int      need_lift = 1;
        if (!sceKernelQueryMemoryProtection ||
            sceKernelQueryMemoryProtection((void *)(uintptr_t)slot_addr, &ms, &me, &orig_prot) != 0 ||
            (uint64_t)(uintptr_t)ms > slot_addr ||
            slot_addr + sizeof(uint64_t) > (uint64_t)(uintptr_t)me) {
            return -1;
        }
        cpu_prot = (int)(orig_prot & 7u);
        if ((cpu_prot & (PROT_READ | PROT_WRITE)) == (PROT_READ | PROT_WRITE)) {
            need_lift = 0;
        }
        if (need_lift) {
            if (mprotect((void *)(uintptr_t)page, span, PROT_READ | PROT_WRITE) != 0) {
                const uint64_t page4 = slot_addr & ~0xFFFull;
                const size_t   span4 = 0x1000u;
                if (mprotect((void *)(uintptr_t)page4, span4, PROT_READ | PROT_WRITE) != 0) {
                    return -3;
                }
                page = page4;
                span = span4;
            }
        }
        __atomic_store_n((volatile uint64_t *)(uintptr_t)slot_addr, new_val, __ATOMIC_SEQ_CST);
        if (need_lift) {
            (void)mprotect((void *)(uintptr_t)page, span, cpu_prot);
        }
    }
#else
    __atomic_store_n((volatile uint64_t *)(uintptr_t)slot_addr, new_val, __ATOMIC_SEQ_CST);
#endif
    memcpy(&rb, (const void *)(uintptr_t)slot_addr, sizeof(rb));
    opti_mem_vma_cache_invalidate();
    return (rb == new_val) ? 0 : -1;
}

int opti_mem_verify_and_write_patch(uint64_t       addr,
                                    const uint8_t *expected,
                                    const uint8_t *patch,
                                    size_t         len,
                                    OptiMemReadFn  mem_read,
                                    OptiMemWriteFn mem_write,
                                    void          *mem_ctx,
                                    int           *already_applied_out) {
    uint8_t cur[OPTI_PROFILE_MAX_PATCH_BYTES];
    uint8_t rb[OPTI_PROFILE_MAX_PATCH_BYTES];
    int     rc;

    if (already_applied_out) {
        *already_applied_out = 0;
    }
    if (!expected || !patch || len == 0u || len > OPTI_PROFILE_MAX_PATCH_BYTES) {
        return -1;
    }
    rc = mem_read ? mem_read(mem_ctx, addr, cur, len) : opti_mem_read_safe(addr, cur, len);
    if (rc != 0) {
        return -1;
    }
    if (memcmp(cur, patch, len) == 0) {
        if (already_applied_out) {
            *already_applied_out = 1;
        }
        return 0; /* Already patched cleanly (idempotent) */
    }
    if (memcmp(cur, expected, len) != 0) {
        return -2; /* Strict byte verification FAILED — skip safely! */
    }
    rc = mem_write ? mem_write(mem_ctx, addr, patch, len) : opti_mem_write_safe(addr, patch, len);
    if (rc != 0) {
        return -1;
    }
    rc = mem_read ? mem_read(mem_ctx, addr, rb, len) : opti_mem_read_safe(addr, rb, len);
    if (rc != 0 || memcmp(rb, patch, len) != 0) {
        return -1;
    }
    return 0;
}

/* =========================================================================
 * Profile Enum Parsing & Formatting Helpers
 * ========================================================================= */
static uint32_t opti_parse_adapter_kind(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_ADAPTER_NONE;
    }
    if (opti_strcasecmp_local(v, "profile") == 0) {
        return (uint32_t)OPTI_ADAPTER_PROFILE;
    }
    if (opti_strcasecmp_local(v, "pssr_got") == 0 || opti_strcasecmp_local(v, "pssr") == 0) {
        return (uint32_t)OPTI_ADAPTER_PSSR;
    }
    if (opti_strcasecmp_local(v, "fsr2_sigscan") == 0 ||
        opti_strcasecmp_local(v, "fsr2") == 0 ||
        opti_strcasecmp_local(v, "fsr") == 0) {
        return (uint32_t)OPTI_ADAPTER_FSR2;
    }
    if (opti_strcasecmp_local(v, "ue_cvar") == 0 || opti_strcasecmp_local(v, "ue") == 0) {
        return (uint32_t)OPTI_ADAPTER_UE;
    }
    if (opti_strcasecmp_local(v, "dcb_probe") == 0 || opti_strcasecmp_local(v, "probe") == 0) {
        return (uint32_t)OPTI_ADAPTER_PROBE;
    }
    return (uint32_t)OPTI_ADAPTER_NONE;
}

static uint32_t opti_parse_upscaler_type(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_UPSCALER_FSR31;
    }
    if (opti_strcasecmp_local(v, "off") == 0) {
        return (uint32_t)OPTI_UPSCALER_OFF;
    }
    if (opti_strcasecmp_local(v, "fsr31") == 0 || opti_strcasecmp_local(v, "fsr3") == 0) {
        return (uint32_t)OPTI_UPSCALER_FSR31;
    }
    if (opti_strcasecmp_local(v, "fsr31_sharp") == 0 || opti_strcasecmp_local(v, "fsr31-sharp") == 0) {
        return (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    }
    if (opti_strcasecmp_local(v, "fsr4_full") == 0 || opti_strcasecmp_local(v, "fsr4") == 0) {
        return (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    }
    if (opti_strcasecmp_local(v, "pssr") == 0) {
        return (uint32_t)OPTI_UPSCALER_PSSR;
    }
    if (opti_strcasecmp_local(v, "custom_ml") == 0) {
        return (uint32_t)OPTI_UPSCALER_CUSTOM_ML;
    }
    return (uint32_t)OPTI_UPSCALER_FSR31;
}

static uint32_t opti_parse_quality_preset(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_QUALITY_QUALITY;
    }
    if (opti_strcasecmp_local(v, "native_aa") == 0 || opti_strcasecmp_local(v, "native") == 0) {
        return (uint32_t)OPTI_QUALITY_NATIVE_AA;
    }
    if (opti_strcasecmp_local(v, "ultra_quality") == 0) {
        return (uint32_t)OPTI_QUALITY_ULTRA_QUALITY;
    }
    if (opti_strcasecmp_local(v, "quality") == 0) {
        return (uint32_t)OPTI_QUALITY_QUALITY;
    }
    if (opti_strcasecmp_local(v, "balanced") == 0) {
        return (uint32_t)OPTI_QUALITY_BALANCED;
    }
    if (opti_strcasecmp_local(v, "performance") == 0 || opti_strcasecmp_local(v, "perf") == 0) {
        return (uint32_t)OPTI_QUALITY_PERFORMANCE;
    }
    if (opti_strcasecmp_local(v, "ultra_perf") == 0 || opti_strcasecmp_local(v, "ultra_performance") == 0) {
        return (uint32_t)OPTI_QUALITY_ULTRA_PERF;
    }
    if (opti_strcasecmp_local(v, "custom_drs") == 0 || opti_strcasecmp_local(v, "drs") == 0) {
        return (uint32_t)OPTI_QUALITY_CUSTOM_DRS;
    }
    return (uint32_t)OPTI_QUALITY_QUALITY;
}

static const char *opti_quality_id_str(uint32_t q) {
    switch (q) {
        case OPTI_QUALITY_NATIVE_AA:     return "native_aa";
        case OPTI_QUALITY_ULTRA_QUALITY: return "ultra_quality";
        case OPTI_QUALITY_QUALITY:       return "quality";
        case OPTI_QUALITY_BALANCED:      return "balanced";
        case OPTI_QUALITY_PERFORMANCE:   return "performance";
        case OPTI_QUALITY_ULTRA_PERF:    return "ultra_perf";
        case OPTI_QUALITY_CUSTOM_DRS:    return "custom_drs";
        default:                         return "quality";
    }
}

static uint32_t opti_parse_fg_mode(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_FG_OFF;
    }
    if (opti_strcasecmp_local(v, "fsr3_fg") == 0 || opti_strcasecmp_local(v, "fsr3") == 0) {
        return (uint32_t)OPTI_FG_FSR3;
    }
    if (opti_strcasecmp_local(v, "motion") == 0) {
        return (uint32_t)OPTI_FG_MOTION;
    }
    if (opti_strcasecmp_local(v, "lsfg4") == 0 || opti_strcasecmp_local(v, "lsfg") == 0) {
        return (uint32_t)OPTI_FG_LSFG;
    }
    return (uint32_t)OPTI_FG_OFF;
}

static uint32_t opti_parse_jitter_sign(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_JITTER_GAME;
    }
    if (opti_strcasecmp_local(v, "neg_x") == 0) {
        return (uint32_t)OPTI_JITTER_NEG_X;
    }
    if (opti_strcasecmp_local(v, "neg_y") == 0) {
        return (uint32_t)OPTI_JITTER_NEG_Y;
    }
    if (opti_strcasecmp_local(v, "neg_xy") == 0) {
        return (uint32_t)OPTI_JITTER_NEG_XY;
    }
    return (uint32_t)OPTI_JITTER_GAME;
}

static const char *opti_jitter_sign_str(uint32_t j) {
    switch (j) {
        case OPTI_JITTER_NEG_X:  return "neg_x";
        case OPTI_JITTER_NEG_Y:  return "neg_y";
        case OPTI_JITTER_NEG_XY: return "neg_xy";
        default:                 return "game";
    }
}

static uint32_t opti_parse_mem_diet(const char *v) {
    if (!v) {
        return (uint32_t)OPTI_MEM_DIET_AUTO;
    }
    if (opti_strcasecmp_local(v, "on") == 0 || strcmp(v, "1") == 0) {
        return (uint32_t)OPTI_MEM_DIET_ON;
    }
    if (opti_strcasecmp_local(v, "off") == 0 || strcmp(v, "0") == 0) {
        return (uint32_t)OPTI_MEM_DIET_OFF;
    }
    return (uint32_t)OPTI_MEM_DIET_AUTO;
}

static uint8_t opti_parse_patch_category(const char *v) {
    if (!v) {
        return (uint8_t)OPTI_PATCH_CAT_GENERAL;
    }
    if (opti_strcasecmp_local(v, "mem_diet") == 0) {
        return (uint8_t)OPTI_PATCH_CAT_MEM_DIET;
    }
    if (opti_strcasecmp_local(v, "pssr_ctrl") == 0 || opti_strcasecmp_local(v, "pssr") == 0) {
        return (uint8_t)OPTI_PATCH_CAT_PSSR_CTRL;
    }
    if (opti_strcasecmp_local(v, "stability") == 0) {
        return (uint8_t)OPTI_PATCH_CAT_STABILITY;
    }
    if (opti_strcasecmp_local(v, "fps") == 0) {
        return (uint8_t)OPTI_PATCH_CAT_FPS;
    }
    return (uint8_t)OPTI_PATCH_CAT_GENERAL;
}

static const char *opti_patch_category_str(uint8_t cat) {
    switch (cat) {
        case OPTI_PATCH_CAT_MEM_DIET:  return "mem_diet";
        case OPTI_PATCH_CAT_PSSR_CTRL: return "pssr_ctrl";
        case OPTI_PATCH_CAT_STABILITY: return "stability";
        case OPTI_PATCH_CAT_FPS:       return "fps";
        default:                       return "general";
    }
}

static uint8_t opti_parse_required_model(const char *v) {
    if (!v) {
        return 0u;
    }
    if (opti_strcasecmp_local(v, "base") == 0 || strcmp(v, "1") == 0) {
        return 1u;
    }
    if (opti_strcasecmp_local(v, "pro") == 0 || strcmp(v, "2") == 0) {
        return 2u;
    }
    return 0u;
}

static const char *opti_required_model_str(uint8_t m) {
    if (m == 1u) {
        return "base";
    }
    if (m == 2u) {
        return "pro";
    }
    return "any";
}

static uint8_t opti_parse_dcb_source(const char *v) {
    if (!v) {
        return (uint8_t)OPTI_DCB_SRC_NONE;
    }
    if (opti_strcasecmp_local(v, "tls_ctx") == 0 || strcmp(v, "1") == 0) {
        return (uint8_t)OPTI_DCB_SRC_TLS_CTX;
    }
    if (opti_strcasecmp_local(v, "arg_direct") == 0 || strcmp(v, "2") == 0) {
        return (uint8_t)OPTI_DCB_SRC_ARG_DIRECT;
    }
    if (opti_strcasecmp_local(v, "arg_deref") == 0 || strcmp(v, "3") == 0) {
        return (uint8_t)OPTI_DCB_SRC_ARG_DEREF;
    }
    return (uint8_t)OPTI_DCB_SRC_NONE;
}

static const char *opti_dcb_source_str(uint8_t src) {
    switch (src) {
        case OPTI_DCB_SRC_TLS_CTX:    return "tls_ctx";
        case OPTI_DCB_SRC_ARG_DIRECT: return "arg_direct";
        case OPTI_DCB_SRC_ARG_DEREF:  return "arg_deref";
        default:                      return "none";
    }
}

/* =========================================================================
 * Public Profile Schema Functions (include/opti_profile.h)
 * ========================================================================= */
void opti_profile_init(OptiProfile *prof) {
    if (!prof) {
        return;
    }
    memset(prof, 0, sizeof(*prof));
    prof->preferred_adapter        = (uint32_t)OPTI_ADAPTER_PSSR;
    prof->fallback_adapter         = (uint32_t)OPTI_ADAPTER_PROBE;
    prof->default_upscaler         = (uint32_t)OPTI_UPSCALER_FSR31;
    prof->default_quality          = (uint32_t)OPTI_QUALITY_QUALITY;
    prof->default_fg_mode          = (uint32_t)OPTI_FG_OFF;
    prof->default_fg_multiplier    = (uint32_t)OPTI_FG_MULT_X2;
    prof->default_drs_min_pct      = 50.0f;
    prof->default_drs_max_pct      = 75.0f;
    prof->default_rcas_sharpness   = 0.35f;
    prof->default_jitter_sign      = (uint32_t)OPTI_JITTER_GAME;
    prof->default_mv_scale_x       = 1.0f;
    prof->default_mv_scale_y       = 1.0f;
    prof->default_depth_inverted   = 1u;
    prof->default_skip_original    = 0u;
    prof->default_mem_diet         = (uint32_t)OPTI_MEM_DIET_AUTO;
    prof->mem_diet_cut_mib         = 1024u;
    prof->reserved_vram_budget_mib = 512u;
    opti_copy_str(prof->ue_cvar_screen_pct, sizeof(prof->ue_cvar_screen_pct), "r.ScreenPercentage");
    opti_copy_str(prof->ue_cvar_drs_min, sizeof(prof->ue_cvar_drs_min), "r.DynamicRes.MinScreenPercentage");
    opti_copy_str(prof->ue_cvar_drs_max, sizeof(prof->ue_cvar_drs_max), "r.DynamicRes.MaxScreenPercentage");
    prof->vtable_hook.output_arg_index = 0u;
    prof->vtable_hook.output_deref_obj = 1u;
    prof->vtable_hook.this_arg_index   = 1u;
}

int opti_profile_clean_fallback(OptiProfile *out, const char *game_name,
                                const char *game_version) {
    if (!out) {
        return -1;
    }
    opti_profile_init(out);
    opti_copy_str(out->id, sizeof(out->id), "default");
    opti_copy_str(out->game_name, sizeof(out->game_name),
                  (game_name && game_name[0] != '\0') ? game_name : "Generic PS5 Title");
    if (game_version && game_version[0] != '\0') {
        opti_copy_str(out->min_game_version, sizeof(out->min_game_version), game_version);
    }
    opti_copy_str(out->title_ids[0], sizeof(out->title_ids[0]), "*");
    out->title_id_count    = 1u;
    out->is_wildcard       = 1u;
    out->is_embedded       = 1u;
    out->fingerprint_count = 0u;
    out->sig_count         = 0u;
    out->patch_count       = 0u;
    memset(&out->vtable_hook, 0, sizeof(out->vtable_hook));
    out->vtable_hook.output_deref_obj = 1u;
    out->vtable_hook.this_arg_index   = 1u;
    return 0;
}

int opti_profile_validate_title_id(const char *title_id) {
    size_t i, len;
    if (!title_id || title_id[0] == '\0') {
        return 0;
    }
    len = strlen(title_id);
    if (len == 0u || len > 31u) {
        return 0;
    }
    if (strcmp(title_id, ".") == 0 || strcmp(title_id, "..") == 0) {
        return 0;
    }
    if (title_id[0] == '-' || title_id[0] == '.') {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)title_id[i];
        int           ok = (c >= 'A' && c <= 'Z') ||
                           (c >= 'a' && c <= 'z') ||
                           (c >= '0' && c <= '9') ||
                           c == '_' || c == '-';
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

int opti_profile_matches_title(const OptiProfile *prof, const char *title_id) {
    uint32_t i;
    if (!prof || !title_id || title_id[0] == '\0') {
        return 0;
    }
    for (i = 0u; i < prof->title_id_count && i < OPTI_PROFILE_MAX_TITLE_IDS; ++i) {
        if (strcmp(prof->title_ids[i], "*") == 0) {
            return 1;
        }
        if (opti_strcasecmp_local(prof->title_ids[i], title_id) == 0) {
            return 1;
        }
    }
    return prof->is_wildcard ? 1 : 0;
}

static int opti_profile_matches_exact(const OptiProfile *prof, const char *title_id) {
    uint32_t i;
    if (!prof || !title_id || title_id[0] == '\0') {
        return 0;
    }
    for (i = 0u; i < prof->title_id_count && i < OPTI_PROFILE_MAX_TITLE_IDS; ++i) {
        if (strcmp(prof->title_ids[i], "*") != 0 &&
            opti_strcasecmp_local(prof->title_ids[i], title_id) == 0) {
            return 1;
        }
    }
    return 0;
}

static void opti_parse_title_id_list(OptiProfile *out, const char *val) {
    char  buf[256];
    char *p;
    opti_copy_str(buf, sizeof(buf), val);
    out->title_id_count = 0u;
    out->is_wildcard    = 0u;
    p                   = buf;
    while (*p && out->title_id_count < OPTI_PROFILE_MAX_TITLE_IDS) {
        char *comma = strchr(p, ',');
        char *tok;
        if (comma) {
            *comma = '\0';
        }
        tok = opti_trim_inplace(p);
        if (tok[0] != '\0') {
            if (strcmp(tok, "*") == 0) {
                out->is_wildcard = 1u;
                opti_copy_str(out->title_ids[out->title_id_count++], 16u, "*");
            } else if (opti_profile_validate_title_id(tok)) {
                opti_copy_str(out->title_ids[out->title_id_count++], 16u, tok);
            }
        }
        if (!comma) {
            break;
        }
        p = comma + 1;
    }
}

static void opti_parse_desc_chain(OptiVtableHookSpec *vt, const char *val) {
    char  buf[128];
    char *p;
    opti_copy_str(buf, sizeof(buf), val);
    vt->desc_chain_len = 0u;
    p                  = buf;
    while (*p && vt->desc_chain_len < OPTI_PROFILE_MAX_DESC_CHAIN) {
        char    *comma = strchr(p, ',');
        char    *tok;
        uint64_t off = 0u;
        if (comma) {
            *comma = '\0';
        }
        tok = opti_trim_inplace(p);
        if (tok[0] != '\0' && opti_parse_u64(tok, &off) == 0) {
            vt->desc_chain_off[vt->desc_chain_len++] = (uint32_t)off;
        }
        if (!comma) {
            break;
        }
        p = comma + 1;
    }
}

int opti_profile_parse_ini(const char *text, size_t len, OptiProfile *out) {
    enum {
        SEC_NONE = 0,
        SEC_PROFILE,
        SEC_DEFAULTS,
        SEC_UE,
        SEC_VTABLE,
        SEC_FINGERPRINT,
        SEC_SIG,
        SEC_PATCH
    };

    int      sec     = SEC_NONE;
    uint32_t sec_idx = 0u;
    size_t   pos     = 0u;
    int      got_any = 0;
    uint8_t  patch_has_exp[OPTI_PROFILE_MAX_PATCHES];
    uint8_t  patch_has_new[OPTI_PROFILE_MAX_PATCHES];
    uint32_t pi;

    if (!text || !out) {
        return -1;
    }
    if (len == 0u) {
        len = strlen(text);
    }
    opti_profile_init(out);
    memset(patch_has_exp, 0, sizeof(patch_has_exp));
    memset(patch_has_new, 0, sizeof(patch_has_new));

    while (pos < len) {
        char   line[512];
        size_t lstart = pos;
        size_t llen;
        char  *s;
        char  *eq;

        while (pos < len && text[pos] != '\n' && text[pos] != '\r') {
            ++pos;
        }
        llen = pos - lstart;
        while (pos < len && (text[pos] == '\n' || text[pos] == '\r')) {
            ++pos;
        }
        if (llen >= sizeof(line)) {
            llen = sizeof(line) - 1u;
        }
        memcpy(line, text + lstart, llen);
        line[llen] = '\0';

        /* Strip comments unless inside quotes? Keep simple: leading # or ; */
        s = opti_trim_inplace(line);
        if (s[0] == '\0' || s[0] == '#' || s[0] == ';') {
            continue;
        }

        if (s[0] == '[') {
            char *rb = strchr(s, ']');
            if (!rb) {
                continue;
            }
            *rb = '\0';
            s   = opti_trim_inplace(s + 1);
            if (opti_strcasecmp_local(s, "profile") == 0) {
                sec = SEC_PROFILE;
            } else if (opti_strcasecmp_local(s, "defaults") == 0) {
                sec = SEC_DEFAULTS;
            } else if (opti_strcasecmp_local(s, "ue") == 0) {
                sec = SEC_UE;
            } else if (opti_strcasecmp_local(s, "vtable_hook") == 0 ||
                       opti_strcasecmp_local(s, "inject") == 0) {
                sec = SEC_VTABLE;
            } else if (strncmp(s, "fingerprint.", 12) == 0) {
                uint64_t idx = 0u;
                if (opti_parse_u64(s + 12, &idx) == 0 && idx < OPTI_PROFILE_MAX_FINGERPRINTS) {
                    sec     = SEC_FINGERPRINT;
                    sec_idx = (uint32_t)idx;
                    if (sec_idx >= out->fingerprint_count) {
                        out->fingerprint_count = sec_idx + 1u;
                    }
                } else {
                    sec = SEC_NONE;
                }
            } else if (strncmp(s, "sig.", 4) == 0) {
                uint64_t idx = 0u;
                if (opti_parse_u64(s + 4, &idx) == 0 && idx < OPTI_PROFILE_MAX_SIGS) {
                    sec     = SEC_SIG;
                    sec_idx = (uint32_t)idx;
                    if (sec_idx >= out->sig_count) {
                        out->sig_count = sec_idx + 1u;
                    }
                } else {
                    sec = SEC_NONE;
                }
            } else if (strncmp(s, "patch.", 6) == 0) {
                uint64_t idx = 0u;
                if (opti_parse_u64(s + 6, &idx) == 0 && idx < OPTI_PROFILE_MAX_PATCHES) {
                    sec     = SEC_PATCH;
                    sec_idx = (uint32_t)idx;
                    if (sec_idx >= out->patch_count) {
                        out->patch_count = sec_idx + 1u;
                    }
                    out->patches[sec_idx].enabled_by_default = 1u;
                } else {
                    sec = SEC_NONE;
                }
            } else {
                sec = SEC_NONE;
            }
            continue;
        }

        eq = strchr(s, '=');
        if (!eq) {
            continue;
        }
        *eq = '\0';
        {
            char    *k   = opti_trim_inplace(s);
            char    *v   = opti_trim_inplace(eq + 1);
            uint64_t u64 = 0u;
            float    f32 = 0.0f;
            got_any      = 1;

            switch (sec) {
                case SEC_PROFILE:
                    if (opti_strcasecmp_local(k, "id") == 0) {
                        opti_copy_str(out->id, sizeof(out->id), v);
                    } else if (opti_strcasecmp_local(k, "game_name") == 0) {
                        opti_copy_str(out->game_name, sizeof(out->game_name), v);
                    } else if (opti_strcasecmp_local(k, "title_ids") == 0 ||
                               opti_strcasecmp_local(k, "title_id") == 0) {
                        opti_parse_title_id_list(out, v);
                    } else if (opti_strcasecmp_local(k, "engine") == 0) {
                        opti_copy_str(out->engine, sizeof(out->engine), v);
                    } else if (opti_strcasecmp_local(k, "min_game_version") == 0) {
                        opti_copy_str(out->min_game_version, sizeof(out->min_game_version), v);
                    } else if (opti_strcasecmp_local(k, "preferred_adapter") == 0) {
                        out->preferred_adapter = opti_parse_adapter_kind(v);
                    } else if (opti_strcasecmp_local(k, "fallback_adapter") == 0) {
                        out->fallback_adapter = opti_parse_adapter_kind(v);
                    } else if (opti_strcasecmp_local(k, "notes") == 0) {
                        opti_copy_str(out->notes, sizeof(out->notes), v);
                    }
                    break;

                case SEC_DEFAULTS:
                    if (opti_strcasecmp_local(k, "upscaler") == 0) {
                        out->default_upscaler = opti_parse_upscaler_type(v);
                    } else if (opti_strcasecmp_local(k, "quality") == 0) {
                        out->default_quality = opti_parse_quality_preset(v);
                    } else if (opti_strcasecmp_local(k, "fg_mode") == 0) {
                        out->default_fg_mode = opti_parse_fg_mode(v);
                    } else if (opti_strcasecmp_local(k, "fg_multiplier") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->default_fg_multiplier = (u64 == 3u) ? 3u : 2u;
                    } else if (opti_strcasecmp_local(k, "drs_min_pct") == 0 &&
                               opti_parse_f32(v, &f32) == 0) {
                        out->default_drs_min_pct = opti_clampf(f32, 25.0f, 100.0f);
                    } else if (opti_strcasecmp_local(k, "drs_max_pct") == 0 &&
                               opti_parse_f32(v, &f32) == 0) {
                        out->default_drs_max_pct = opti_clampf(f32, 25.0f, 100.0f);
                    } else if (opti_strcasecmp_local(k, "rcas_sharpness") == 0 &&
                               opti_parse_f32(v, &f32) == 0) {
                        out->default_rcas_sharpness = opti_clampf(f32, 0.0f, 1.0f);
                    } else if (opti_strcasecmp_local(k, "jitter_sign") == 0) {
                        out->default_jitter_sign = opti_parse_jitter_sign(v);
                    } else if (opti_strcasecmp_local(k, "mv_scale_x") == 0 &&
                               opti_parse_f32(v, &f32) == 0) {
                        out->default_mv_scale_x = opti_clampf(f32, -4.0f, 4.0f);
                    } else if (opti_strcasecmp_local(k, "mv_scale_y") == 0 &&
                               opti_parse_f32(v, &f32) == 0) {
                        out->default_mv_scale_y = opti_clampf(f32, -4.0f, 4.0f);
                    } else if (opti_strcasecmp_local(k, "depth_inverted") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->default_depth_inverted = u64 ? 1u : 0u;
                    } else if (opti_strcasecmp_local(k, "skip_original") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->default_skip_original = u64 ? 1u : 0u;
                    } else if (opti_strcasecmp_local(k, "mem_diet") == 0) {
                        out->default_mem_diet = opti_parse_mem_diet(v);
                    } else if (opti_strcasecmp_local(k, "mem_diet_cut_mib") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->mem_diet_cut_mib = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "reserved_vram_budget_mib") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->reserved_vram_budget_mib = u64;
                    }
                    break;

                case SEC_UE:
                    if (opti_strcasecmp_local(k, "cvar_screen_pct") == 0) {
                        opti_copy_str(out->ue_cvar_screen_pct, sizeof(out->ue_cvar_screen_pct), v);
                    } else if (opti_strcasecmp_local(k, "cvar_drs_min") == 0) {
                        opti_copy_str(out->ue_cvar_drs_min, sizeof(out->ue_cvar_drs_min), v);
                    } else if (opti_strcasecmp_local(k, "cvar_drs_max") == 0) {
                        opti_copy_str(out->ue_cvar_drs_max, sizeof(out->ue_cvar_drs_max), v);
                    }
                    break;

                case SEC_VTABLE:
                    if (opti_strcasecmp_local(k, "enabled") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.enabled = u64 ? 1u : 0u;
                    } else if (opti_strcasecmp_local(k, "apply_slot") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.apply_slot = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "size_slot") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.size_slot = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "input_color_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.input_color_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "input_depth_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.input_depth_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "input_mv_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.input_mv_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "input_reset_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.input_reset_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "input_fov_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.input_fov_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "desc_chain") == 0) {
                        opti_parse_desc_chain(&out->vtable_hook, v);
                    } else if (opti_strcasecmp_local(k, "active_upscaler_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.active_upscaler_rva = u64;
                    } else if (opti_strcasecmp_local(k, "primary_vtable_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.primary_vtable_rva = u64;
                    } else if (opti_strcasecmp_local(k, "fallback_vtable_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.fallback_vtable_rva = u64;
                    } else if (opti_strcasecmp_local(k, "apply_orig_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.apply_orig_rva = u64;
                    } else if (opti_strcasecmp_local(k, "fallback_apply_orig_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.fallback_apply_orig_rva = u64;
                    } else if (opti_strcasecmp_local(k, "reset_pending_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.reset_pending_rva = u64;
                    } else if (opti_strcasecmp_local(k, "in_reset_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.in_reset_rva = u64;
                    } else if (opti_strcasecmp_local(k, "flip_stub_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.flip_stub_rva = u64;
                    } else if (opti_strcasecmp_local(k, "flip_got_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.flip_got_rva = u64;
                    } else if (opti_strcasecmp_local(k, "flip_is_agc_dcb") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.flip_is_agc_dcb = u64 ? 1u : 0u;
                    } else if (opti_strcasecmp_local(k, "reg_bufs_stub_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.reg_bufs_stub_rva = u64;
                    } else if (opti_strcasecmp_local(k, "reg_bufs_got_rva") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.reg_bufs_got_rva = u64;
                    } else if (opti_strcasecmp_local(k, "output_arg_index") == 0 && opti_parse_u64(v, &u64) == 0 && u64 < 6u) {
                        out->vtable_hook.output_arg_index = (uint8_t)u64;
                    } else if (opti_strcasecmp_local(k, "output_deref_obj") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.output_deref_obj = u64 ? 1u : 0u;
                    } else if (opti_strcasecmp_local(k, "output_obj_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.output_obj_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "this_arg_index") == 0 && opti_parse_u64(v, &u64) == 0 && u64 < 6u) {
                        out->vtable_hook.this_arg_index = (uint8_t)u64;
                    } else if (opti_strcasecmp_local(k, "this_render_w_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.this_render_w_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "this_render_h_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.this_render_h_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "this_output_w_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.this_output_w_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "this_output_h_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.this_output_h_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "jitter_x_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.jitter_x_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "jitter_y_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.jitter_y_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "dcb_source") == 0) {
                        out->vtable_hook.dcb_source = opti_parse_dcb_source(v);
                    } else if (opti_strcasecmp_local(k, "dcb_tls_off") == 0) {
                        int64_t i64 = 0;
                        if (opti_parse_i64(v, &i64) == 0) {
                            out->vtable_hook.dcb_tls_off = (int32_t)i64;
                        }
                    } else if (opti_strcasecmp_local(k, "dcb_ctx_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.dcb_ctx_off = (uint32_t)u64;
                    } else if (opti_strcasecmp_local(k, "dcb_arg_index") == 0 && opti_parse_u64(v, &u64) == 0 && u64 < 6u) {
                        out->vtable_hook.dcb_arg_index = (uint8_t)u64;
                    } else if (opti_strcasecmp_local(k, "dcb_off") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->vtable_hook.dcb_off = (uint32_t)u64;
                    }
                    break;

                case SEC_FINGERPRINT:
                    if (opti_strcasecmp_local(k, "offset") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->fingerprints[sec_idx].offset = u64;
                    } else if (opti_strcasecmp_local(k, "bytes") == 0) {
                        uint8_t flen = 0u;
                        if (opti_parse_hex_bytes(v, out->fingerprints[sec_idx].bytes,
                                                 sizeof(out->fingerprints[sec_idx].bytes),
                                                 &flen) == 0) {
                            out->fingerprints[sec_idx].length = flen;
                        }
                    }
                    break;

                case SEC_SIG:
                    if (opti_strcasecmp_local(k, "name") == 0) {
                        opti_copy_str(out->sigs[sec_idx].name, sizeof(out->sigs[sec_idx].name), v);
                    } else if (opti_strcasecmp_local(k, "pattern") == 0) {
                        uint8_t slen = 0u;
                        if (opti_sigscan_parse_pattern(v, out->sigs[sec_idx].pattern,
                                                       out->sigs[sec_idx].mask,
                                                       sizeof(out->sigs[sec_idx].pattern),
                                                       &slen) == 0) {
                            out->sigs[sec_idx].length = slen;
                        }
                    } else if (opti_strcasecmp_local(k, "disp_offset") == 0) {
                        out->sigs[sec_idx].disp_offset = (int32_t)strtol(v, NULL, 0);
                    }
                    break;

                case SEC_PATCH:
                    if (opti_strcasecmp_local(k, "name") == 0) {
                        opti_copy_str(out->patches[sec_idx].name, sizeof(out->patches[sec_idx].name), v);
                    } else if (opti_strcasecmp_local(k, "offset") == 0 && opti_parse_u64(v, &u64) == 0) {
                        out->patches[sec_idx].offset = u64;
                    } else if (opti_strcasecmp_local(k, "expected") == 0) {
                        uint8_t elen = 0u;
                        if (opti_parse_hex_bytes(v, out->patches[sec_idx].expected,
                                                 OPTI_PROFILE_MAX_PATCH_BYTES, &elen) == 0) {
                            patch_has_exp[sec_idx] = 1u;
                            if (out->patches[sec_idx].length == 0u) {
                                out->patches[sec_idx].length = elen;
                            } else if (out->patches[sec_idx].length != elen) {
                                /* Mismatched expected vs patch length: invalidate patch safely */
                                out->patches[sec_idx].length = 0u;
                                patch_has_exp[sec_idx]       = 0u;
                            }
                        }
                    } else if (opti_strcasecmp_local(k, "patch") == 0) {
                        uint8_t plen = 0u;
                        if (opti_parse_hex_bytes(v, out->patches[sec_idx].patch,
                                                 OPTI_PROFILE_MAX_PATCH_BYTES, &plen) == 0) {
                            patch_has_new[sec_idx] = 1u;
                            if (out->patches[sec_idx].length == 0u) {
                                out->patches[sec_idx].length = plen;
                            } else if (out->patches[sec_idx].length != plen) {
                                out->patches[sec_idx].length = 0u;
                                patch_has_new[sec_idx]       = 0u;
                            }
                        }
                    } else if (opti_strcasecmp_local(k, "category") == 0) {
                        out->patches[sec_idx].category = opti_parse_patch_category(v);
                    } else if (opti_strcasecmp_local(k, "required_model") == 0) {
                        out->patches[sec_idx].required_model = opti_parse_required_model(v);
                    } else if (opti_strcasecmp_local(k, "enabled_by_default") == 0 &&
                               opti_parse_u64(v, &u64) == 0) {
                        out->patches[sec_idx].enabled_by_default = u64 ? 1u : 0u;
                    }
                    break;

                default:
                    break;
            }
        }
    }

    /* Strictly require BOTH expected and patch bytes for every byte-verified patch */
    for (pi = 0u; pi < out->patch_count && pi < OPTI_PROFILE_MAX_PATCHES; ++pi) {
        if (!patch_has_exp[pi] || !patch_has_new[pi]) {
            out->patches[pi].length = 0u;
        }
    }

    if (out->default_drs_min_pct > out->default_drs_max_pct) {
        out->default_drs_max_pct = out->default_drs_min_pct;
    }
    if (!got_any || (out->title_id_count == 0u && out->id[0] == '\0')) {
        return -1;
    }
    return 0;
}

static int opti_sb_append(char *buf, size_t cap, size_t *pos, const char *s) {
    size_t n;
    if (!buf || !pos || !s) {
        return -1;
    }
    n = strlen(s);
    if (*pos + n >= cap) {
        return -1;
    }
    memcpy(buf + *pos, s, n);
    *pos += n;
    buf[*pos] = '\0';
    return 0;
}

static void opti_format_hex_bytes(const uint8_t *bytes, size_t len, char *out, size_t cap) {
    size_t i, p = 0u;
    if (!out || cap == 0u) {
        return;
    }
    out[0] = '\0';
    for (i = 0u; i < len; ++i) {
        int n = snprintf(out + p, cap - p, i == 0u ? "%02X" : " %02X", (unsigned)bytes[i]);
        if (n <= 0 || p + (size_t)n >= cap) {
            break;
        }
        p += (size_t)n;
    }
}

int opti_profile_serialize_ini(const OptiProfile *prof, char *buf, size_t buf_size) {
    char     line[512];
    char     hex1[128];
    char     hex2[128];
    size_t   pos = 0u;
    uint32_t i;

    if (!prof || !buf || buf_size < 64u) {
        return -1;
    }
    buf[0] = '\0';

    if (opti_sb_append(buf, buf_size, &pos, "[profile]\n") != 0) {
        return -1;
    }
    snprintf(line, sizeof(line), "id = %s\ngame_name = %s\n", prof->id, prof->game_name);
    if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
        return -1;
    }
    if (opti_sb_append(buf, buf_size, &pos, "title_ids = ") != 0) {
        return -1;
    }
    for (i = 0u; i < prof->title_id_count && i < OPTI_PROFILE_MAX_TITLE_IDS; ++i) {
        if (i > 0u && opti_sb_append(buf, buf_size, &pos, ", ") != 0) {
            return -1;
        }
        if (opti_sb_append(buf, buf_size, &pos, prof->title_ids[i]) != 0) {
            return -1;
        }
    }
    snprintf(line, sizeof(line),
             "\nengine = %s\nmin_game_version = %s\npreferred_adapter = %s\nfallback_adapter = %s\nnotes = %s\n\n",
             prof->engine, prof->min_game_version,
             opti_adapter_kind_name(prof->preferred_adapter),
             opti_adapter_kind_name(prof->fallback_adapter),
             prof->notes);
    if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
        return -1;
    }

    snprintf(line, sizeof(line),
             "[defaults]\n"
             "upscaler = %s\n"
             "quality = %s\n"
             "fg_mode = %s\n"
             "fg_multiplier = %u\n"
             "drs_min_pct = %.2f\n"
             "drs_max_pct = %.2f\n"
             "rcas_sharpness = %.2f\n"
             "jitter_sign = %s\n"
             "mv_scale_x = %.3f\n"
             "mv_scale_y = %.3f\n"
             "depth_inverted = %u\n"
             "skip_original = %u\n"
             "mem_diet = %s\n"
             "mem_diet_cut_mib = %u\n"
             "reserved_vram_budget_mib = %llu\n\n",
             opti_upscaler_id(prof->default_upscaler),
             opti_quality_id_str(prof->default_quality),
             opti_fg_mode_id(prof->default_fg_mode),
             (unsigned)prof->default_fg_multiplier,
             (double)prof->default_drs_min_pct,
             (double)prof->default_drs_max_pct,
             (double)prof->default_rcas_sharpness,
             opti_jitter_sign_str(prof->default_jitter_sign),
             (double)prof->default_mv_scale_x,
             (double)prof->default_mv_scale_y,
             (unsigned)prof->default_depth_inverted,
             (unsigned)prof->default_skip_original,
             opti_mem_diet_name(prof->default_mem_diet),
             (unsigned)prof->mem_diet_cut_mib,
             (unsigned long long)prof->reserved_vram_budget_mib);
    if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
        return -1;
    }

    snprintf(line, sizeof(line),
             "[ue]\ncvar_screen_pct = %s\ncvar_drs_min = %s\ncvar_drs_max = %s\n\n",
             prof->ue_cvar_screen_pct, prof->ue_cvar_drs_min, prof->ue_cvar_drs_max);
    if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
        return -1;
    }

    if (prof->vtable_hook.enabled) {
        const OptiVtableHookSpec *vt = &prof->vtable_hook;
        snprintf(line, sizeof(line),
                 "[vtable_hook]\n"
                 "enabled = 1\n"
                 "active_upscaler_rva = 0x%llx\n"
                 "primary_vtable_rva = 0x%llx\n"
                 "fallback_vtable_rva = 0x%llx\n"
                 "apply_slot = %u\n"
                 "size_slot = %u\n"
                 "apply_orig_rva = 0x%llx\n"
                 "fallback_apply_orig_rva = 0x%llx\n"
                 "input_color_off = 0x%x\n"
                 "input_depth_off = 0x%x\n"
                 "input_mv_off = 0x%x\n"
                 "input_reset_off = 0x%x\n"
                 "input_fov_off = 0x%x\n",
                 (unsigned long long)vt->active_upscaler_rva,
                 (unsigned long long)vt->primary_vtable_rva,
                 (unsigned long long)vt->fallback_vtable_rva,
                 (unsigned)vt->apply_slot, (unsigned)vt->size_slot,
                 (unsigned long long)vt->apply_orig_rva,
                 (unsigned long long)vt->fallback_apply_orig_rva,
                 (unsigned)vt->input_color_off, (unsigned)vt->input_depth_off,
                 (unsigned)vt->input_mv_off, (unsigned)vt->input_reset_off,
                 (unsigned)vt->input_fov_off);
        if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
            return -1;
        }
        if (vt->desc_chain_len > 0u) {
            if (opti_sb_append(buf, buf_size, &pos, "desc_chain = ") != 0) {
                return -1;
            }
            for (i = 0u; i < vt->desc_chain_len && i < OPTI_PROFILE_MAX_DESC_CHAIN; ++i) {
                snprintf(line, sizeof(line), i == 0u ? "0x%x" : ", 0x%x", (unsigned)vt->desc_chain_off[i]);
                if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
                    return -1;
                }
            }
            if (opti_sb_append(buf, buf_size, &pos, "\n") != 0) {
                return -1;
            }
        }
        snprintf(line, sizeof(line),
                 "output_arg_index = %u\n"
                 "output_deref_obj = %u\n"
                 "output_obj_off = 0x%x\n"
                 "this_arg_index = %u\n"
                 "this_render_w_off = 0x%x\n"
                 "this_render_h_off = 0x%x\n"
                 "this_output_w_off = 0x%x\n"
                 "this_output_h_off = 0x%x\n"
                 "jitter_x_off = 0x%x\n"
                 "jitter_y_off = 0x%x\n"
                 "dcb_source = %s\n"
                 "dcb_tls_off = %d\n"
                 "dcb_ctx_off = 0x%x\n"
                 "dcb_arg_index = %u\n"
                 "dcb_off = 0x%x\n"
                 "reset_pending_rva = 0x%llx\n"
                 "in_reset_rva = 0x%llx\n",
                 (unsigned)vt->output_arg_index,
                 (unsigned)vt->output_deref_obj,
                 (unsigned)vt->output_obj_off,
                 (unsigned)vt->this_arg_index,
                 (unsigned)vt->this_render_w_off,
                 (unsigned)vt->this_render_h_off,
                 (unsigned)vt->this_output_w_off,
                 (unsigned)vt->this_output_h_off,
                 (unsigned)vt->jitter_x_off,
                 (unsigned)vt->jitter_y_off,
                 opti_dcb_source_str(vt->dcb_source),
                 (int)vt->dcb_tls_off,
                 (unsigned)vt->dcb_ctx_off,
                 (unsigned)vt->dcb_arg_index,
                 (unsigned)vt->dcb_off,
                 (unsigned long long)vt->reset_pending_rva,
                 (unsigned long long)vt->in_reset_rva);
        if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
            return -1;
        }
        if (vt->flip_stub_rva != 0u || vt->flip_got_rva != 0u || vt->flip_is_agc_dcb != 0u) {
            snprintf(line, sizeof(line),
                     "flip_stub_rva = 0x%llx\nflip_got_rva = 0x%llx\nflip_is_agc_dcb = %u\n",
                     (unsigned long long)vt->flip_stub_rva,
                     (unsigned long long)vt->flip_got_rva,
                     (unsigned)vt->flip_is_agc_dcb);
            if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
                return -1;
            }
        }
        if (vt->reg_bufs_stub_rva != 0u || vt->reg_bufs_got_rva != 0u) {
            snprintf(line, sizeof(line),
                     "reg_bufs_stub_rva = 0x%llx\nreg_bufs_got_rva = 0x%llx\n",
                     (unsigned long long)vt->reg_bufs_stub_rva,
                     (unsigned long long)vt->reg_bufs_got_rva);
            if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
                return -1;
            }
        }
        if (opti_sb_append(buf, buf_size, &pos, "\n") != 0) {
            return -1;
        }
    } else if (prof->vtable_hook.flip_stub_rva != 0u || prof->vtable_hook.flip_got_rva != 0u ||
               prof->vtable_hook.flip_is_agc_dcb != 0u ||
               prof->vtable_hook.reg_bufs_stub_rva != 0u || prof->vtable_hook.reg_bufs_got_rva != 0u) {
        if (opti_sb_append(buf, buf_size, &pos, "[inject]\n") != 0) {
            return -1;
        }
        if (prof->vtable_hook.flip_stub_rva != 0u || prof->vtable_hook.flip_got_rva != 0u ||
            prof->vtable_hook.flip_is_agc_dcb != 0u) {
            snprintf(line, sizeof(line),
                     "flip_stub_rva = 0x%llx\nflip_got_rva = 0x%llx\nflip_is_agc_dcb = %u\n",
                     (unsigned long long)prof->vtable_hook.flip_stub_rva,
                     (unsigned long long)prof->vtable_hook.flip_got_rva,
                     (unsigned)prof->vtable_hook.flip_is_agc_dcb);
            if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
                return -1;
            }
        }
        if (prof->vtable_hook.reg_bufs_stub_rva != 0u || prof->vtable_hook.reg_bufs_got_rva != 0u) {
            snprintf(line, sizeof(line),
                     "reg_bufs_stub_rva = 0x%llx\nreg_bufs_got_rva = 0x%llx\n",
                     (unsigned long long)prof->vtable_hook.reg_bufs_stub_rva,
                     (unsigned long long)prof->vtable_hook.reg_bufs_got_rva);
            if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
                return -1;
            }
        }
        if (opti_sb_append(buf, buf_size, &pos, "\n") != 0) {
            return -1;
        }
    }

    for (i = 0u; i < prof->fingerprint_count && i < OPTI_PROFILE_MAX_FINGERPRINTS; ++i) {
        if (prof->fingerprints[i].length == 0u) {
            continue;
        }
        opti_format_hex_bytes(prof->fingerprints[i].bytes, prof->fingerprints[i].length,
                              hex1, sizeof(hex1));
        snprintf(line, sizeof(line), "[fingerprint.%u]\noffset = 0x%llx\nbytes = %s\n\n",
                 (unsigned)i, (unsigned long long)prof->fingerprints[i].offset, hex1);
        if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
            return -1;
        }
    }

    for (i = 0u; i < prof->sig_count && i < OPTI_PROFILE_MAX_SIGS; ++i) {
        uint8_t j;
        size_t  hp = 0u;
        if (prof->sigs[i].length == 0u) {
            continue;
        }
        hex1[0] = '\0';
        for (j = 0u; j < prof->sigs[i].length; ++j) {
            int n;
            if (prof->sigs[i].mask[j] == 0u) {
                n = snprintf(hex1 + hp, sizeof(hex1) - hp, j == 0u ? "??" : " ??");
            } else {
                n = snprintf(hex1 + hp, sizeof(hex1) - hp, j == 0u ? "%02X" : " %02X",
                             (unsigned)prof->sigs[i].pattern[j]);
            }
            if (n <= 0 || hp + (size_t)n >= sizeof(hex1)) {
                break;
            }
            hp += (size_t)n;
        }
        snprintf(line, sizeof(line), "[sig.%u]\nname = %s\npattern = %s\ndisp_offset = %d\n\n",
                 (unsigned)i, prof->sigs[i].name, hex1, (int)prof->sigs[i].disp_offset);
        if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
            return -1;
        }
    }

    for (i = 0u; i < prof->patch_count && i < OPTI_PROFILE_MAX_PATCHES; ++i) {
        const OptiBytePatch *p = &prof->patches[i];
        if (p->length == 0u) {
            continue;
        }
        opti_format_hex_bytes(p->expected, p->length, hex1, sizeof(hex1));
        opti_format_hex_bytes(p->patch, p->length, hex2, sizeof(hex2));
        snprintf(line, sizeof(line),
                 "[patch.%u]\n"
                 "name = %s\n"
                 "offset = 0x%llx\n"
                 "expected = %s\n"
                 "patch = %s\n"
                 "category = %s\n"
                 "required_model = %s\n"
                 "enabled_by_default = %u\n\n",
                 (unsigned)i, p->name, (unsigned long long)p->offset,
                 hex1, hex2, opti_patch_category_str(p->category),
                 opti_required_model_str(p->required_model),
                 (unsigned)p->enabled_by_default);
        if (opti_sb_append(buf, buf_size, &pos, line) != 0) {
            return -1;
        }
    }

    return (int)pos;
}

/* =========================================================================
 * Embedded Profile Access & Disk Resolution Cascade
 * ========================================================================= */
size_t opti_profile_embedded_count(void) {
    return OPTI_EMBEDDED_PROFILE_COUNT;
}

int opti_profile_embedded_at(size_t       index,
                             const char **filename_out,
                             const char **title_hint_out,
                             const char **ini_text_out,
                             size_t      *ini_len_out) {
    if (index >= OPTI_EMBEDDED_PROFILE_COUNT) {
        return -1;
    }
    if (filename_out) {
        *filename_out = k_opti_embedded_profiles[index].filename;
    }
    if (title_hint_out) {
        *title_hint_out = k_opti_embedded_profiles[index].title_hint;
    }
    if (ini_text_out) {
        *ini_text_out = k_opti_embedded_profiles[index].ini_text;
    }
    if (ini_len_out) {
        *ini_len_out = k_opti_embedded_profiles[index].ini_len;
    }
    return 0;
}

static int opti_profile_load_file(const char *path, OptiProfile *out) {
    FILE  *f;
    long   sz;
    char  *buf;
    size_t got;
    int    rc;

    if (!path || !out) {
        return -1;
    }
    f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    sz = ftell(f);
    if (sz <= 0 || sz > (256L * 1024L) || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return -1;
    }
    got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    rc       = opti_profile_parse_ini(buf, got, out);
    free(buf);
    if (rc == 0) {
        out->is_embedded = 0u;
    }
    return rc;
}

int opti_profile_resolve_for_title(const char  *title_id,
                                   const char  *profiles_dir,
                                   OptiProfile *out) {
    const char *dir = (profiles_dir && profiles_dir[0] != '\0') ? profiles_dir : OPTI_DEFAULT_PROFILES_DIR;
    char        path[384];
    size_t      i;
    OptiProfile tmp;

    if (!out) {
        return -1;
    }

    /* 1. Direct disk override: <profiles_dir>/<TitleID>.ini */
    if (title_id && opti_profile_validate_title_id(title_id)) {
        if (snprintf(path, sizeof(path), "%s/%s.ini", dir, title_id) < (int)sizeof(path) &&
            opti_profile_load_file(path, &tmp) == 0 && opti_profile_matches_exact(&tmp, title_id)) {
            *out = tmp;
            return 0;
        }
    }

    /* 2. Scan disk <profiles_dir> INI files for multi-TitleID profiles (e.g. PPSA07784 in PPSA07783.ini) */
    if (title_id && title_id[0] != '\0') {
        DIR *d = opendir(dir);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                size_t nlen = strlen(de->d_name);
                if (nlen < 5u || opti_strcasecmp_local(de->d_name + nlen - 4u, ".ini") != 0) {
                    continue;
                }
                if (de->d_name[0] == '.') {
                    continue;
                }
                if (snprintf(path, sizeof(path), "%s/%s", dir, de->d_name) < (int)sizeof(path) &&
                    opti_profile_load_file(path, &tmp) == 0 && opti_profile_matches_exact(&tmp, title_id)) {
                    closedir(d);
                    *out = tmp;
                    return 0;
                }
            }
            closedir(d);
        }
    }

    /* 3. Embedded built-in profiles (exact non-wildcard match) */
    if (title_id && title_id[0] != '\0') {
        for (i = 0u; i < OPTI_EMBEDDED_PROFILE_COUNT; ++i) {
            if (opti_profile_parse_ini(k_opti_embedded_profiles[i].ini_text,
                                       k_opti_embedded_profiles[i].ini_len, &tmp) == 0 &&
                opti_profile_matches_exact(&tmp, title_id)) {
                tmp.is_embedded = 1u;
                *out            = tmp;
                return 0;
            }
        }
    }

    /* 4. Disk wildcard override: <profiles_dir>/default.ini */
    if (snprintf(path, sizeof(path), "%s/default.ini", dir) < (int)sizeof(path) &&
        opti_profile_load_file(path, &tmp) == 0) {
        *out = tmp;
        return 0;
    }

    /* 5. Embedded wildcard fallback ("*") */
    for (i = 0u; i < OPTI_EMBEDDED_PROFILE_COUNT; ++i) {
        if (opti_profile_parse_ini(k_opti_embedded_profiles[i].ini_text,
                                   k_opti_embedded_profiles[i].ini_len, &tmp) == 0 &&
            tmp.is_wildcard) {
            tmp.is_embedded = 1u;
            *out            = tmp;
            return 0;
        }
    }

    opti_profile_init(out);
    opti_copy_str(out->id, sizeof(out->id), "default");
    opti_copy_str(out->game_name, sizeof(out->game_name), "Generic PS5 Title");
    opti_copy_str(out->title_ids[0], sizeof(out->title_ids[0]), "*");
    out->title_id_count = 1u;
    out->is_wildcard    = 1u;
    out->is_embedded    = 1u;
    return 0;
}

int opti_profile_save_ini(const char *profiles_dir,
                          const char *title_id,
                          const char *ini_text,
                          size_t      ini_len) {
    OptiProfile parsed;
    char        path[384];
    FILE       *f;
    const char *dir = (profiles_dir && profiles_dir[0] != '\0') ? profiles_dir : OPTI_DEFAULT_PROFILES_DIR;

    if (!opti_profile_validate_title_id(title_id) || !ini_text || ini_len == 0u || ini_len > (256u * 1024u)) {
        return -1;
    }
    if (opti_profile_parse_ini(ini_text, ini_len, &parsed) != 0) {
        return -2;
    }
    (void)mkdir(dir, 0755);
    if (snprintf(path, sizeof(path), "%s/%s.ini", dir, title_id) >= (int)sizeof(path)) {
        return -1;
    }
    f = fopen(path, "wb");
    if (!f) {
        return -1;
    }
    if (fwrite(ini_text, 1u, ini_len, f) != ini_len) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

/* =========================================================================
 * Advisory Fingerprints & Strict Byte-Verified Patch Engine
 * ========================================================================= */
int opti_profile_verify_fingerprints(const OptiProfile *prof,
                                     uint64_t           eboot_base,
                                     uint64_t           eboot_size,
                                     OptiMemReadFn      mem_read,
                                     void              *mem_ctx,
                                     uint32_t          *matched_out,
                                     uint32_t          *total_out) {
    uint32_t i;
    uint32_t matched = 0u;
    uint32_t total   = 0u;

    if (!prof || eboot_base == 0u) {
        return -1;
    }
    for (i = 0u; i < prof->fingerprint_count && i < OPTI_PROFILE_MAX_FINGERPRINTS; ++i) {
        const OptiFingerprint *fp = &prof->fingerprints[i];
        uint8_t                buf[16];
        int                    rc;
        if (fp->length == 0u || fp->length > sizeof(buf)) {
            continue;
        }
        ++total;
        if (eboot_size > 0u && (fp->offset >= eboot_size || fp->length > eboot_size - fp->offset)) {
            continue;
        }
        if (eboot_base + fp->offset < eboot_base) {
            continue;
        }
        rc = mem_read ? mem_read(mem_ctx, eboot_base + fp->offset, buf, fp->length)
                      : opti_mem_read_safe(eboot_base + fp->offset, buf, fp->length);
        if (rc == 0 && memcmp(buf, fp->bytes, fp->length) == 0) {
            ++matched;
        }
    }
    if (matched_out) {
        *matched_out = matched;
    }
    if (total_out) {
        *total_out = total;
    }
    return (int)matched;
}

static int opti_patch_model_matches(const OptiBytePatch *p, uint32_t console_model) {
    if (p->required_model == 1u) {
        /* Treat OPTI_CONSOLE_UNKNOWN conservatively as Base PS5 for mem_diet patches so
         * Base PS5 never OOMs if model probing is unavailable; never apply Base-only
         * byte patches on a confirmed PS5 Pro. */
        if (p->category == OPTI_PATCH_CAT_MEM_DIET) {
            return (console_model == (uint32_t)OPTI_CONSOLE_BASE ||
                    console_model == (uint32_t)OPTI_CONSOLE_UNKNOWN) ? 1 : 0;
        }
        return (console_model == (uint32_t)OPTI_CONSOLE_BASE) ? 1 : 0;
    }
    if (p->required_model == 2u) {
        return (console_model == (uint32_t)OPTI_CONSOLE_PRO) ? 1 : 0;
    }
    return 1;
}

int opti_profile_has_mem_diet_patches(const OptiProfile *prof, uint32_t console_model) {
    uint32_t i;
    if (!prof) {
        return 0;
    }
    for (i = 0u; i < prof->patch_count && i < OPTI_PROFILE_MAX_PATCHES; ++i) {
        const OptiBytePatch *p = &prof->patches[i];
        if (p->category == OPTI_PATCH_CAT_MEM_DIET &&
            p->length > 0u && p->length <= OPTI_PROFILE_MAX_PATCH_BYTES &&
            opti_patch_model_matches(p, console_model)) {
            return 1;
        }
    }
    return 0;
}

static int opti_patch_should_apply(const OptiBytePatch *p,
                                   uint32_t             console_model,
                                   const OptiConfig    *cfg) {
    if (p->category != OPTI_PATCH_CAT_MEM_DIET &&
        (p->length == 0u || p->length > OPTI_PROFILE_MAX_PATCH_BYTES)) return 0;
    if (!opti_patch_model_matches(p, console_model)) {
        return 0;
    }
    if (cfg && !cfg->enable_game_patches && p->category != OPTI_PATCH_CAT_MEM_DIET) {
        return 0;
    }
    if (p->category == OPTI_PATCH_CAT_MEM_DIET) {
        uint32_t mode = cfg ? cfg->mem_diet_mode : (uint32_t)OPTI_MEM_DIET_AUTO;
        if (mode == (uint32_t)OPTI_MEM_DIET_OFF) {
            return 0;
        }
        if (mode == (uint32_t)OPTI_MEM_DIET_ON) {
            return 1; /* Explicitly forced ON for matching console model */
        }
        /* AUTO: apply on Base PS5 (or Unknown conservatively so Base PS5 never OOMs),
         * or on Pro when PSSR is selected */
        if (console_model == (uint32_t)OPTI_CONSOLE_BASE ||
            console_model == (uint32_t)OPTI_CONSOLE_UNKNOWN) {
            return 1;
        }
        if (console_model == (uint32_t)OPTI_CONSOLE_PRO && cfg &&
            cfg->upscaler == (uint32_t)OPTI_UPSCALER_PSSR) {
            return 1;
        }
        return 0;
    }
    if (!p->enabled_by_default) {
        return 0;
    }
    return 1;
}

int opti_profile_apply_patches(const OptiProfile *prof,
                               uint64_t           eboot_base,
                               uint64_t           eboot_size,
                               uint32_t           console_model,
                               const OptiConfig  *cfg,
                               OptiMemReadFn      mem_read,
                               OptiMemWriteFn     mem_write,
                               void              *mem_ctx,
                               uint32_t          *applied_out,
                               uint32_t          *skipped_out) {
    return opti_profile_apply_patches_ex(prof, eboot_base, eboot_size, console_model, cfg,
                                         mem_read, mem_write, mem_ctx, applied_out, skipped_out, NULL);
}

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
                               uint8_t           *diet_applied) {
    uint32_t i, applied = 0u, skipped = 0u, count = 0u;
    int valid = 1, rollback_failed = 0;
    OptiProfile *undo = NULL;
    if (diet_applied) *diet_applied = 0u;
    if (!prof || !eboot_base || prof->patch_count > OPTI_PROFILE_MAX_PATCHES) return -1;

    /* Preflight the entire diet before touching any site. Keep pre-existing
     * patches out of our rollback list, including on repeated attachment. */
    for (i = 0; i < prof->patch_count; ++i) {
        const OptiBytePatch *p = &prof->patches[i];
        uint8_t cur[OPTI_PROFILE_MAX_PATCH_BYTES];
        uint64_t addr = eboot_base + p->offset;
        if (p->category != OPTI_PATCH_CAT_MEM_DIET ||
            !opti_patch_should_apply(p, console_model, cfg)) continue;
        ++count;
        if (!valid) continue;
        if (!undo) undo = calloc(1, sizeof(*undo));
        if (!undo || !p->length || p->length > sizeof(cur) || addr < eboot_base || addr + p->length < addr ||
            (eboot_size && (p->offset >= eboot_size || p->length > eboot_size - p->offset))) {
            valid = 0;
            continue;
        }
        /* Preserve the early demand-page retry only for failed reads.
         * Byte mismatch and failed writes are terminal for this batch. */
        for (unsigned attempt = 0; attempt < 2; ++attempt) {
            if (!(mem_read ? mem_read(mem_ctx, addr, cur, p->length) :
                             opti_mem_read_safe(addr, cur, p->length))) break;
            if (attempt) {
                valid = 0;
                break;
            }
#ifdef __PROSPERO__
            struct timespec delay = {0, 10000000L};
            (void)nanosleep(&delay, NULL);
#endif
        }
        if (valid && memcmp(cur, p->patch, p->length)) {
            if (memcmp(cur, p->expected, p->length)) valid = 0;
            else undo->patches[undo->patch_count++] = *p;
        }
    }
    if (count && valid) {
        for (i = 0; i < undo->patch_count; ++i) {
            const OptiBytePatch *p = &undo->patches[i];
            int already = 0;
            if (opti_mem_verify_and_write_patch(eboot_base + p->offset, p->expected,
                    p->patch, p->length, mem_read, mem_write, mem_ctx, &already) || already) {
                /* Include a failed write whose readback failed, but never
                 * restore a site that another writer had already changed. */
                undo->patch_count = i + (already ? 0u : 1u);
                uint32_t reverted = 0;
                if (opti_profile_revert_patches(undo, eboot_base, eboot_size, mem_read,
                                                mem_write, mem_ctx, &reverted) || reverted < i)
                    rollback_failed = 1;
                /* A failed write may have changed only part of the final site. */
                for (uint32_t j = 0; j < undo->patch_count; ++j) {
                    const OptiBytePatch *q = &undo->patches[j];
                    uint8_t cur[OPTI_PROFILE_MAX_PATCH_BYTES];
                    uint64_t addr = eboot_base + q->offset;
                    if ((mem_read ? mem_read(mem_ctx, addr, cur, q->length) :
                                    opti_mem_read_safe(addr, cur, q->length)) ||
                        memcmp(cur, q->expected, q->length)) rollback_failed = 1;
                }
                valid = 0;
                break;
            }
        }
        if (valid) {
            applied = count;
            if (diet_applied) *diet_applied = 1u;
        }
    }
    if (!valid) skipped = count;
    free(undo);

    for (i = 0u; i < prof->patch_count && i < OPTI_PROFILE_MAX_PATCHES; ++i) {
        const OptiBytePatch *p = &prof->patches[i];
        int                  already = 0;
        int                  rc;

        if (p->category == OPTI_PATCH_CAT_MEM_DIET || !opti_patch_should_apply(p, console_model, cfg)) {
            continue;
        }
        if (eboot_size > 0u && (p->offset >= eboot_size || p->length > eboot_size - p->offset)) {
            ++skipped;
            continue;
        }
        if (eboot_base + p->offset < eboot_base) {
            ++skipped;
            continue;
        }
        rc = opti_mem_verify_and_write_patch(eboot_base + p->offset,
                                             p->expected, p->patch, p->length,
                                             mem_read, mem_write, mem_ctx, &already);
        if (rc == -1) {
            /* Retry once on transient early-boot demand-page/COW I/O error (NEVER on -2 byte mismatch) */
#ifdef __PROSPERO__
            {
                struct timespec ts;
                ts.tv_sec  = 0;
                ts.tv_nsec = 10000000L;
                (void)nanosleep(&ts, NULL);
            }
#endif
            rc = opti_mem_verify_and_write_patch(eboot_base + p->offset,
                                                 p->expected, p->patch, p->length,
                                                 mem_read, mem_write, mem_ctx, &already);
        }
        if (rc == 0) {
            ++applied;
        } else {
            ++skipped;
        }
    }
    if (applied_out) {
        *applied_out = applied;
    }
    if (skipped_out) {
        *skipped_out = skipped;
    }
    return rollback_failed ? OPTI_DIET_ROLLBACK_FAILED : 0;
}

int opti_profile_revert_patches(const OptiProfile *prof,
                                uint64_t           eboot_base,
                                uint64_t           eboot_size,
                                OptiMemReadFn      mem_read,
                                OptiMemWriteFn     mem_write,
                                void              *mem_ctx,
                                uint32_t          *reverted_out) {
    uint32_t i;
    uint32_t reverted = 0u;

    if (!prof || eboot_base == 0u) {
        return -1;
    }
    for (i = 0u; i < prof->patch_count && i < OPTI_PROFILE_MAX_PATCHES; ++i) {
        const OptiBytePatch *p = &prof->patches[i];
        int                  already = 0;
        int                  rc;
        if (p->length == 0u || p->length > OPTI_PROFILE_MAX_PATCH_BYTES) {
            continue;
        }
        if (eboot_size > 0u && (p->offset >= eboot_size || p->length > eboot_size - p->offset)) {
            continue;
        }
        if (eboot_base + p->offset < eboot_base) {
            continue;
        }
        /* Revert swaps expected & patch: only writes original bytes back if patched bytes match */
        rc = opti_mem_verify_and_write_patch(eboot_base + p->offset,
                                             p->patch, p->expected, p->length,
                                             mem_read, mem_write, mem_ctx, &already);
        if (rc == 0 && !already) {
            ++reverted;
        }
    }
    if (reverted_out) {
        *reverted_out = reverted;
    }
    return 0;
}

/* =========================================================================
 * Profile-Driven Generic Vtable Hook Adapter (Zero Hardcoding!)
 * ========================================================================= */
typedef uint64_t (*OptiVtableApplyFn)(uint64_t a, uint64_t b, uint64_t c,
                                      uint64_t d, uint64_t e, uint64_t f);

typedef struct OptiProfileHookState {
    int                installed;
    uint32_t           inflight;
    int                is_primary;
    OptiAdapterContext ctx;
    OptiVtableHookSpec spec;
    uint64_t           hooked_slot_addr;
    uint64_t           orig_apply_addr;
    uint64_t           frame_counter;
    uint64_t           last_ts_ns;
    uint64_t           cached_fs_base;
    uint64_t           cached_tls_ctx;
    uint64_t           cached_dcb_va;
    float              last_fov;
    uint32_t           last_rw;
    uint32_t           last_rh;
    OptiDrsState       drs;
} OptiProfileHookState;

static OptiProfileHookState g_prof_hook;

#ifndef __PROSPERO__
static uint64_t g_opti_test_tls_base = 0u;

void opti_profile_set_test_tls_base(uint64_t base) {
    g_opti_test_tls_base = base;
}
#endif

static uint64_t opti_rt_read_tls_base(void) {
#if defined(__PROSPERO__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t fs_base = 0u;
    __asm__ volatile("mov %%fs:0, %0" : "=r"(fs_base));
    return fs_base;
#elif !defined(__PROSPERO__)
    return g_opti_test_tls_base;
#else
    return 0u;
#endif
}

static uint64_t opti_rt_load_u64(uint64_t p, uint64_t off) {
    uint64_t addr = p + off;
    if (!opti_mem_is_plausible_addr(p) || addr < p ||
        !opti_mem_is_plausible_addr(addr) || (addr & 7ull) != 0ull) {
        return 0u;
    }
    return *(const volatile uint64_t *)(uintptr_t)addr;
}

static uint32_t opti_rt_load_u32(uint64_t p, uint64_t off) {
    uint64_t addr = p + off;
    if (!opti_mem_is_plausible_addr(p) || addr < p ||
        !opti_mem_is_plausible_addr(addr) || (addr & 3ull) != 0ull) {
        return 0u;
    }
    return *(const volatile uint32_t *)(uintptr_t)addr;
}

static int opti_agc_cb_head_valid(const OptiAgcCbHead *cb) {
    if (!cb) {
        return 0;
    }
    return cb->bottom != NULL &&
           cb->bottom <= cb->up &&
           cb->up <= cb->down &&
           (uint64_t)(cb->down - cb->bottom) <= (64u << 20);
}

static OptiAgcCbHead *opti_rt_resolve_agc_dcb(OptiProfileHookState *st,
                                              const uint64_t        args[6]) {
    uint64_t cb_va = 0u;

    if (!st) {
        return NULL;
    }
    switch (st->spec.dcb_source) {
        case OPTI_DCB_SRC_TLS_CTX: {
            uint64_t fs_base = opti_rt_read_tls_base();
            uint64_t slot;
            uint64_t ctx = 0u;
            if (!opti_mem_is_plausible_addr(fs_base)) {
                return NULL;
            }
            slot = (uint64_t)((int64_t)fs_base + (int64_t)st->spec.dcb_tls_off);
            if (!opti_mem_is_plausible_addr(slot) || (slot & 7ull) != 0ull) {
                return NULL;
            }
            if (fs_base == st->cached_fs_base && fs_base != 0u) {
                ctx = *(const volatile uint64_t *)(uintptr_t)slot;
                if (ctx != st->cached_tls_ctx) {
                    if (!opti_mem_is_plausible_addr(ctx) ||
                        !opti_mem_is_readable(ctx + (uint64_t)st->spec.dcb_ctx_off,
                                              sizeof(OptiAgcCbHead))) {
                        return NULL;
                    }
                    st->cached_tls_ctx = ctx;
                }
            } else {
                if (!opti_mem_is_readable(slot, sizeof(uint64_t))) {
                    return NULL;
                }
                ctx = *(const volatile uint64_t *)(uintptr_t)slot;
                if (!opti_mem_is_plausible_addr(ctx) ||
                    !opti_mem_is_readable(ctx + (uint64_t)st->spec.dcb_ctx_off,
                                          sizeof(OptiAgcCbHead))) {
                    return NULL;
                }
                st->cached_fs_base = fs_base;
                st->cached_tls_ctx = ctx;
            }
            cb_va = ctx + (uint64_t)st->spec.dcb_ctx_off;
            break;
        }
        case OPTI_DCB_SRC_ARG_DIRECT: {
            uint64_t base = (st->spec.dcb_arg_index < 6u) ? args[st->spec.dcb_arg_index] : 0u;
            if (!opti_mem_is_plausible_addr(base)) {
                return NULL;
            }
            cb_va = base + (uint64_t)st->spec.dcb_off;
            if (cb_va != st->cached_dcb_va) {
                if (!opti_mem_is_readable(cb_va, sizeof(OptiAgcCbHead))) {
                    return NULL;
                }
                st->cached_dcb_va = cb_va;
            }
            break;
        }
        case OPTI_DCB_SRC_ARG_DEREF: {
            uint64_t base = (st->spec.dcb_arg_index < 6u) ? args[st->spec.dcb_arg_index] : 0u;
            cb_va         = opti_rt_load_u64(base, (uint64_t)st->spec.dcb_off);
            if (!opti_mem_is_plausible_addr(cb_va)) {
                return NULL;
            }
            if (cb_va != st->cached_dcb_va) {
                if (!opti_mem_is_readable(cb_va, sizeof(OptiAgcCbHead))) {
                    return NULL;
                }
                st->cached_dcb_va = cb_va;
            }
            break;
        }
        default:
            return NULL;
    }

    if ((cb_va & 7ull) != 0ull) {
        return NULL;
    }
    return (OptiAgcCbHead *)(uintptr_t)cb_va;
}

static void opti_rt_read_this_dims(const OptiVtableHookSpec *spec,
                                   uint64_t                  this_ptr,
                                   OptiFrameInputs          *in) {
    if (!spec || !in || !opti_mem_is_plausible_addr(this_ptr)) {
        return;
    }
    if (spec->this_render_w_off != 0u && spec->this_render_h_off != 0u) {
        uint32_t lw = opti_rt_load_u32(this_ptr, (uint64_t)spec->this_render_w_off);
        uint32_t lh = opti_rt_load_u32(this_ptr, (uint64_t)spec->this_render_h_off);
        if (lw >= 320u && lw <= 7680u && lh >= 180u && lh <= 4320u) {
            in->render_width  = lw;
            in->render_height = lh;
        }
    }
    if (spec->this_output_w_off != 0u && spec->this_output_h_off != 0u) {
        uint32_t ow = opti_rt_load_u32(this_ptr, (uint64_t)spec->this_output_w_off);
        uint32_t oh = opti_rt_load_u32(this_ptr, (uint64_t)spec->this_output_h_off);
        if (ow >= 320u && ow <= 7680u && oh >= 180u && oh <= 4320u) {
            in->output_width  = ow;
            in->output_height = oh;
        }
    }
}

static int opti_rt_chase_tsharp(uint64_t                  obj_ptr,
                                const OptiVtableHookSpec *spec,
                                OptiGfx10Desc            *out) {
    uint64_t cur = obj_ptr;
    uint32_t i;
    if (!out || !spec || !opti_mem_is_plausible_addr(cur)) {
        return 0;
    }
    for (i = 0u; i < spec->desc_chain_len && i < OPTI_PROFILE_MAX_DESC_CHAIN; ++i) {
        cur = opti_rt_load_u64(cur, spec->desc_chain_off[i]);
        if (!opti_mem_is_plausible_addr(cur)) {
            return 0;
        }
    }
    if ((cur & 3ull) != 0ull) {
        return 0;
    }
    for (i = 0u; i < 8u; ++i) {
        out->words[i] = *(const volatile uint32_t *)(uintptr_t)(cur + (uint64_t)i * 4u);
    }
    out->desc_addr = cur;
    out->valid     = (opti_tsharp_base_addr(out->words) != 0u) ? 1u : 0u;
    return out->valid ? 1 : 0;
}

/*
 * STRICT RENDER-THREAD CONTRACT: lock-free, zero-alloc, zero-syscall (steady-state), zero-I/O!
 */
static uint64_t opti_profile_vtable_apply_trampoline(uint64_t a, uint64_t b, uint64_t c,
                                                     uint64_t d, uint64_t e, uint64_t f) {
    OptiProfileHookState *st = &g_prof_hook;
    uint64_t              orig_fn;
    uint64_t              args[6];
    uint64_t              this_ptr;
    uint64_t              out_arg;
    OptiAgcCbHead        *cb;
    OptiFrameInputs       in;
    uint64_t              r;

    __atomic_fetch_add(&st->inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&st->orig_apply_addr, __ATOMIC_ACQUIRE);
    if (!__atomic_load_n(&st->installed, __ATOMIC_ACQUIRE)) {
        r = orig_fn ? ((OptiVtableApplyFn)(uintptr_t)orig_fn)(a, b, c, d, e, f) : 0u;
        __atomic_fetch_sub(&st->inflight, 1u, __ATOMIC_RELEASE);
        return r;
    }

    args[0] = a; args[1] = b; args[2] = c;
    args[3] = d; args[4] = e; args[5] = f;

    opti_frame_inputs_init(&in);
    in.frame_index  = ++st->frame_counter;
    in.timestamp_ns = opti_adapter_now_ns();
    in.adapter_kind = (uint8_t)OPTI_ADAPTER_PROFILE;

    if (st->last_ts_ns != 0u && in.timestamp_ns > st->last_ts_ns) {
        float dt_ms = (float)((double)(in.timestamp_ns - st->last_ts_ns) * 1e-6);
        if (dt_ms > 0.5f && dt_ms < 500.0f) {
            in.frame_time_delta_ms = dt_ms;
        }
    }
    st->last_ts_ns = in.timestamp_ns;

    this_ptr = (st->spec.this_arg_index < 6u) ? args[st->spec.this_arg_index] : b;
    out_arg  = (st->spec.output_arg_index < 6u) ? args[st->spec.output_arg_index] : a;

    if (opti_mem_is_plausible_addr(c)) {
        uint64_t color_obj = opti_rt_load_u64(c, st->spec.input_color_off);
        uint64_t depth_obj = opti_rt_load_u64(c, st->spec.input_depth_off);
        uint64_t mv_obj    = opti_rt_load_u64(c, st->spec.input_mv_off);

        (void)opti_rt_chase_tsharp(color_obj, &st->spec, &in.color);
        (void)opti_rt_chase_tsharp(depth_obj, &st->spec, &in.depth);
        (void)opti_rt_chase_tsharp(mv_obj, &st->spec, &in.motion_vectors);

        if (in.color.valid) {
            in.render_width  = opti_tsharp_width(in.color.words);
            in.render_height = opti_tsharp_height(in.color.words);
        }

        if (st->spec.input_reset_off != 0u &&
            c + st->spec.input_reset_off >= c &&
            opti_mem_is_plausible_addr(c + st->spec.input_reset_off)) {
            uint8_t reset_flag = *(const volatile uint8_t *)(uintptr_t)(c + st->spec.input_reset_off);
            if (reset_flag != 0u) {
                in.reset = 1u;
            }
        }
        if (st->spec.input_fov_off != 0u) {
            uint32_t fbits = opti_rt_load_u32(c, st->spec.input_fov_off);
            float    fov   = 0.0f;
            memcpy(&fov, &fbits, sizeof(fov));
            if (fov > 0.05f && fov < 3.14f) {
                in.camera_fov_y_rad = fov;
                if (st->last_fov > 0.0f && fabsf(fov - st->last_fov) > 0.25f) {
                    in.reset = 1u;
                }
                st->last_fov = fov;
            }
        }
    }

    /* Authoritative DRS render & output viewport dims from upscaler 'this' (when configured) */
    opti_rt_read_this_dims(&st->spec, this_ptr, &in);
    if (st->last_rw != 0u && in.render_width != 0u &&
        (in.render_width != st->last_rw || in.render_height != st->last_rh)) {
        in.reset = 1u;
    }

    /*
     * Pass raw game mv_scale (1.0, 1.0) and jitter; per-user calibration
     * overrides (cfg->jitter_sign, cfg->mv_scale_{x,y}) are applied once in
     * src/gpu/backends_upscale.c (opti_gpu_fill_upscale_ubo).
     */
    if (st->ctx.config) {
        in.depth_inverted = st->ctx.config->depth_inverted;
        in.mv_jittered    = st->ctx.config->mv_jittered;
    }

    /* Resolve live AGC DrawCommandBuffer BEFORE calling original upscaler */
    cb = opti_rt_resolve_agc_dcb(st, args);
    if (opti_agc_cb_head_valid(cb)) {
        in.agc_dcb        = (void *)cb;
        in.dcb_ptr_before = cb->up;
        in.dcb_ptr_after  = cb->up;
        in.dcb_end        = cb->down;
        in.dcb_room_words = (uint32_t)(cb->down - cb->up);
    }

    if (st->ctx.on_frame_before) {
        st->ctx.on_frame_before(st->ctx.user_data, &in);
    }

    /* Re-snapshot cb->up right before orig_apply (excludes any pre-timestamp packet) */
    if (opti_agc_cb_head_valid(cb)) {
        in.dcb_ptr_before = cb->up;
    }

    r = orig_fn ? ((OptiVtableApplyFn)(uintptr_t)orig_fn)(a, b, c, d, e, f) : 0u;

    /* Capture post-apply DCB write pointer & remaining headroom */
    if (opti_agc_cb_head_valid(cb)) {
        in.agc_dcb        = (void *)cb;
        in.dcb_ptr_after  = cb->up;
        in.dcb_end        = cb->down;
        in.dcb_room_words = (uint32_t)(cb->down - cb->up);
    } else {
        in.agc_dcb        = NULL;
        in.dcb_ptr_before = NULL;
        in.dcb_ptr_after  = NULL;
        in.dcb_end        = NULL;
        in.dcb_room_words = 0u;
    }

    /* Extract true Output T# using profile-configured output arg + deref chain */
    if (opti_mem_is_plausible_addr(out_arg)) {
        uint64_t out_obj = st->spec.output_deref_obj
                               ? opti_rt_load_u64(out_arg, (uint64_t)st->spec.output_obj_off)
                               : (out_arg + (uint64_t)st->spec.output_obj_off);
        if (opti_rt_chase_tsharp(out_obj, &st->spec, &in.output)) {
            in.output_width  = opti_tsharp_width(in.output.words);
            in.output_height = opti_tsharp_height(in.output.words);
        }
    }

    /* Re-read authoritative viewport dims & post-apply subpixel jitter from upscaler 'this' */
    opti_rt_read_this_dims(&st->spec, this_ptr, &in);
    if (in.render_width != 0u) {
        if (st->last_rw != 0u &&
            (in.render_width != st->last_rw || in.render_height != st->last_rh)) {
            in.reset = 1u;
        }
        st->last_rw = in.render_width;
        st->last_rh = in.render_height;
    }

    if (opti_mem_is_plausible_addr(this_ptr) &&
        st->spec.jitter_x_off != 0u && st->spec.jitter_y_off != 0u) {
        uint32_t jxb = opti_rt_load_u32(this_ptr, (uint64_t)st->spec.jitter_x_off);
        uint32_t jyb = opti_rt_load_u32(this_ptr, (uint64_t)st->spec.jitter_y_off);
        float    jx  = 0.0f;
        float    jy  = 0.0f;
        memcpy(&jx, &jxb, sizeof(jx));
        memcpy(&jy, &jyb, sizeof(jy));
        in.jitter_x = (jx == jx && jx > -1.0f && jx < 1.0f) ? jx : 0.0f;
        in.jitter_y = (jy == jy && jy > -1.0f && jy < 1.0f) ? jy : 0.0f;
    }

    opti_probe_feed_frame(&in);

    if (__atomic_load_n(&st->installed, __ATOMIC_ACQUIRE) && st->ctx.on_frame_after) {
        (void)st->ctx.on_frame_after(st->ctx.user_data, &in);
    }
    __atomic_fetch_sub(&st->inflight, 1u, __ATOMIC_RELEASE);
    return r;
}

static char g_prof_last_diag[192];

const char *opti_profile_adapter_last_diag(void) {
    return g_prof_last_diag;
}

int opti_ps5_code_prot_valid(uint32_t prot, int *can_read_out) {
    if ((prot & 4u) == 0u) {
        if (can_read_out) {
            *can_read_out = 0;
        }
        return 0; /* Reject NONE / RO / RW (non-executable) */
    }
    if (can_read_out) {
        *can_read_out = ((prot & 1u) != 0u) ? 1 : 0;
    }
    return 1; /* Accept PS5 XOM (--x = 4 / 0x14), RX (5), and RWX (7) */
}

/* Validates that an already-hooked vtable target (e.g. ViceTuner exec-counter or FG stub)
 * points to executable code (XOM-safe on PS5, r-x + non-pad on readable pages) before chaining. */
static int vtable_target_looks_like_code(uint64_t addr, int *qrc_out, uint32_t *prot_out) {
    uint8_t code[16];
    size_t  i;
    int     all_00 = 1;
    int     all_cc = 1;
    int     all_90 = 1;
    int     all_ff = 1;

    if (qrc_out) {
        *qrc_out = 0;
    }
    if (prot_out) {
        *prot_out = 0u;
    }
    if (!opti_mem_is_plausible_addr(addr) || addr + sizeof(code) < addr) {
        return 0;
    }
#ifdef __PROSPERO__
    {
        void    *ms       = NULL;
        void    *me       = NULL;
        uint32_t prot     = 0u;
        int      qrc      = -1;
        int      can_read = 0;
        if (!sceKernelQueryMemoryProtection) {
            if (qrc_out) {
                *qrc_out = -2;
            }
            return 0; /* Fail closed when kernel protection query is unavailable */
        }
        qrc = sceKernelQueryMemoryProtection((void *)(uintptr_t)addr, &ms, &me, &prot);
        if (qrc_out) {
            *qrc_out = qrc;
        }
        if (prot_out) {
            *prot_out = prot;
        }
        if (qrc != 0 ||
            (uint64_t)(uintptr_t)ms > addr ||
            addr + sizeof(code) > (uint64_t)(uintptr_t)me ||
            !opti_ps5_code_prot_valid(prot, &can_read)) {
            return 0;
        }
        if (!can_read) {
            /* PS5 XOM (--x, prot & 7 == 4): eboot.bin / .prx .text tail (e.g. ViceTuner
             * PAUSE120_CAVE_RVA or FG_RUNTIME_BLOB) is execute-only and cannot be CPU-read.
             * Kernel verified PROT_EXEC across [addr, addr + 16), so accept cleanly! */
            return 1;
        }
    }
#elif defined(__linux__)
    {
        /*
         * Linux msync(..., MS_ASYNC) returns 0 even on PROT_NONE VMAs (such as
         * ASan's ShadowGap covering 0xDEADBEEF), which would SEGV inside memcpy.
         * Inspect /proc/self/maps directly and require PROT_READ | PROT_EXEC
         * across [addr, addr + sizeof(code)) for exact parity with PS5.
         */
        FILE    *mf       = fopen("/proc/self/maps", "r");
        uint64_t cur      = addr;
        uint64_t need_end = addr + sizeof(code);
        char     line[512];
        if (!mf) {
            return 0;
        }
        while (cur < need_end && fgets(line, (int)sizeof(line), mf) != NULL) {
            unsigned long long lo = 0ull;
            unsigned long long hi = 0ull;
            char               perms[8];
            if (strchr(line, '\n') == NULL) {
                int ch;
                while ((ch = fgetc(mf)) != '\n' && ch != EOF) {
                }
            }
            memset(perms, 0, sizeof(perms));
            if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) {
                continue;
            }
            if ((uint64_t)hi <= cur) {
                continue;
            }
            if ((uint64_t)lo > cur) {
                break; /* /proc/self/maps is sorted ascending -> unmapped gap */
            }
            if (perms[0] != 'r' || perms[2] != 'x') {
                cur = 0u;
                break;
            }
            cur = ((uint64_t)hi >= need_end) ? need_end : (uint64_t)hi;
        }
        fclose(mf);
        if (cur < need_end) {
            return 0;
        }
    }
#elif defined(__APPLE__)
    {
        /*
         * macOS msync(..., MS_ASYNC) likewise returns 0 on PROT_NONE pages.
         * Query mach_vm_region() and require VM_PROT_READ | VM_PROT_EXECUTE
         * across [addr, addr + sizeof(code)) for exact parity with PS5 & Linux.
         */
        uint64_t cur      = addr;
        uint64_t need_end = addr + sizeof(code);
        while (cur < need_end) {
            mach_vm_address_t              r_addr = (mach_vm_address_t)cur;
            mach_vm_size_t                 r_size = 0;
            vm_region_basic_info_data_64_t info;
            mach_msg_type_number_t         cnt = VM_REGION_BASIC_INFO_COUNT_64;
            mach_port_t                    obj = MACH_PORT_NULL;
            kern_return_t                  kr;
            kr = mach_vm_region(mach_task_self(), &r_addr, &r_size,
                                VM_REGION_BASIC_INFO_64,
                                (vm_region_info_t)&info, &cnt, &obj);
            if (obj != MACH_PORT_NULL) {
                mach_port_deallocate(mach_task_self(), obj);
            }
            if (kr != KERN_SUCCESS || (uint64_t)r_addr > cur || r_size == 0) {
                return 0;
            }
            if ((info.protection & (VM_PROT_READ | VM_PROT_EXECUTE)) !=
                (VM_PROT_READ | VM_PROT_EXECUTE)) {
                return 0;
            }
            if ((uint64_t)r_addr + (uint64_t)r_size <= cur) {
                return 0;
            }
            cur = ((uint64_t)r_addr + (uint64_t)r_size >= need_end)
                      ? need_end
                      : ((uint64_t)r_addr + (uint64_t)r_size);
        }
    }
#else
    {
        long     pg_l = sysconf(_SC_PAGESIZE);
        uint64_t ps   = (pg_l > 0) ? (uint64_t)pg_l : 4096ull;
        uint64_t pg   = addr & ~(ps - 1ull);
        uint64_t end  = (addr + sizeof(code) + ps - 1ull) & ~(ps - 1ull);
        if (end <= pg || msync((void *)(uintptr_t)pg, (size_t)(end - pg), MS_ASYNC) != 0) {
            return 0;
        }
    }
#endif
    if (opti_mem_read_safe(addr, code, sizeof(code)) != 0) {
        return 0;
    }
    for (i = 0u; i < sizeof(code); ++i) {
        if (code[i] != 0x00u) { all_00 = 0; }
        if (code[i] != 0xCCu) { all_cc = 0; }
        if (code[i] != 0x90u) { all_90 = 0; }
        if (code[i] != 0xFFu) { all_ff = 0; }
    }
    return (!all_00 && !all_cc && !all_90 && !all_ff) ? 1 : 0;
}

static int opti_profile_resolve_vtable_slot(const OptiAdapterContext *ctx,
                                            uint64_t                 *slot_addr_out,
                                            uint64_t                 *expected_orig_out,
                                            int                      *is_primary_out,
                                            int                      *is_chained_out,
                                            uint32_t                 *target_prot_out) {
    const OptiVtableHookSpec *vt;
    uint64_t                  active_ptr = 0u;
    uint64_t                  vptr       = 0u;
    uint64_t                  primary_vt;
    uint64_t                  fallback_vt;
    uint64_t                  slot_addr;
    uint64_t                  expected_fn;
    uint64_t                  cur_fn      = 0u;
    int                       is_chained  = 0;
    int                       qrc         = 0;
    uint32_t                  prot        = 0u;

    if (is_chained_out) {
        *is_chained_out = 0;
    }
    if (target_prot_out) {
        *target_prot_out = 0u;
    }
    if (!ctx || !ctx->active_profile || !ctx->active_profile->vtable_hook.enabled || ctx->eboot_base == 0u) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "disabled base=0x%llx", (unsigned long long)(ctx ? ctx->eboot_base : 0ull));
        return -1;
    }
    vt = &ctx->active_profile->vtable_hook;
    if (vt->active_upscaler_rva == 0u || vt->apply_slot > 256u) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "bad_spec rva=0x%llx slot=%u",
                 (unsigned long long)vt->active_upscaler_rva, (unsigned)vt->apply_slot);
        return -1;
    }
    if (ctx->eboot_size > 0u &&
        (vt->active_upscaler_rva >= ctx->eboot_size ||
         ctx->eboot_size - vt->active_upscaler_rva < 8u)) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "rva_oob rva=0x%llx size=0x%llx",
                 (unsigned long long)vt->active_upscaler_rva, (unsigned long long)ctx->eboot_size);
        return -1;
    }
    if (ctx->eboot_base + vt->active_upscaler_rva < ctx->eboot_base) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag), "rva_overflow");
        return -1;
    }
    if (opti_mem_read_safe(ctx->eboot_base + vt->active_upscaler_rva, &active_ptr, sizeof(active_ptr)) != 0 ||
        !opti_mem_is_plausible_addr(active_ptr)) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "active_unready active_ptr=0x%llx", (unsigned long long)active_ptr);
        return -1;
    }
    if (opti_mem_read_safe(active_ptr, &vptr, sizeof(vptr)) != 0) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "vptr_read_fail active_ptr=0x%llx", (unsigned long long)active_ptr);
        return -1;
    }

    primary_vt  = ctx->eboot_base + vt->primary_vtable_rva;
    fallback_vt = ctx->eboot_base + vt->fallback_vtable_rva;
    if (vt->primary_vtable_rva != 0u && primary_vt >= ctx->eboot_base && vptr == primary_vt) {
        slot_addr   = primary_vt + (uint64_t)vt->apply_slot * 8ull;
        expected_fn = ctx->eboot_base + vt->apply_orig_rva;
        if (is_primary_out) {
            *is_primary_out = 1;
        }
    } else if (vt->fallback_vtable_rva != 0u && fallback_vt >= ctx->eboot_base && vptr == fallback_vt) {
        slot_addr   = fallback_vt + (uint64_t)vt->apply_slot * 8ull;
        expected_fn = ctx->eboot_base + vt->fallback_apply_orig_rva;
        if (is_primary_out) {
            *is_primary_out = 0;
        }
    } else {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "vptr_mismatch active=0x%llx vptr=0x%llx prim=0x%llx fb=0x%llx",
                 (unsigned long long)active_ptr, (unsigned long long)vptr,
                 (unsigned long long)primary_vt, (unsigned long long)fallback_vt);
        return -1;
    }

    if ((slot_addr & 7ull) != 0ull || slot_addr < vptr ||
        opti_mem_read_safe(slot_addr, &cur_fn, sizeof(cur_fn)) != 0) {
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "slot_read_fail slot=0x%llx vptr=0x%llx",
                 (unsigned long long)slot_addr, (unsigned long long)vptr);
        return -1;
    }
    if (cur_fn == (uint64_t)(uintptr_t)&opti_profile_vtable_apply_trampoline) {
        /* Self-reattach: preserve the real chained target without recursion */
        const uint64_t saved = g_prof_hook.orig_apply_addr;
        if (saved != 0u && saved != cur_fn) {
            if (saved != expected_fn) {
                is_chained = 1;
            }
            expected_fn = saved;
        }
    } else if (cur_fn != expected_fn) {
        /* Co-existing tool (e.g. ViceTuner exec-counter or FG stub in PS5 XOM .text tail)
         * already hooked this strictly verified vtable slot: validate and chain safely! */
        if (!vtable_target_looks_like_code(cur_fn, &qrc, &prot)) {
            snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                     "bad_code_target slot=0x%llx cur=0x%llx exp=0x%llx qrc=%d prot=0x%x",
                     (unsigned long long)slot_addr, (unsigned long long)cur_fn,
                     (unsigned long long)expected_fn, qrc, (unsigned)prot);
            return -1;
        }
        is_chained  = 1;
        expected_fn = cur_fn;
    }
    if (is_chained_out) {
        *is_chained_out = is_chained;
    }
    if (target_prot_out) {
        *target_prot_out = prot;
    }
    if (slot_addr_out) {
        *slot_addr_out = slot_addr;
    }
    if (expected_orig_out) {
        *expected_orig_out = expected_fn;
    }
    return 0;
}

static int opti_profile_adapter_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    uint64_t slot_addr = 0u;
    uint64_t orig_fn   = 0u;
    int      is_prim   = 0;

    if (!ctx || !ctx->active_profile || !ctx->active_profile->vtable_hook.enabled) {
        return -1;
    }
    if (opti_profile_resolve_vtable_slot(ctx, &slot_addr, &orig_fn, &is_prim, NULL, NULL) == 0) {
        if (confidence_out) {
            *confidence_out = 98;
        }
        return 0;
    }
    return -1;
}

static void opti_profile_adapter_uninstall(OptiAdapterContext *ctx);

static int opti_profile_adapter_install(OptiAdapterContext *ctx) {
    uint64_t slot_addr   = 0u;
    uint64_t orig_fn     = 0u;
    int      is_prim     = 0;
    int      is_chained  = 0;
    uint32_t target_prot = 0u;
    uint64_t hook_addr   = (uint64_t)(uintptr_t)&opti_profile_vtable_apply_trampoline;
    int      wrc;

    if (!ctx || !ctx->active_profile) {
        return -1;
    }
    /* Idempotent re-attach: cleanly restore previous vtable slot before re-installing */
    if (__atomic_load_n(&g_prof_hook.installed, __ATOMIC_ACQUIRE)) {
        opti_profile_adapter_uninstall(ctx);
    }
    if (opti_profile_resolve_vtable_slot(ctx, &slot_addr, &orig_fn, &is_prim, &is_chained, &target_prot) != 0) {
        return -1;
    }

    memset(&g_prof_hook, 0, sizeof(g_prof_hook));
    opti_adapter_init_clock();
    g_prof_hook.ctx              = *ctx;
    g_prof_hook.spec             = ctx->active_profile->vtable_hook;
    g_prof_hook.hooked_slot_addr = slot_addr;
    g_prof_hook.orig_apply_addr  = orig_fn;
    g_prof_hook.is_primary       = is_prim;

    __atomic_store_n(&g_prof_hook.installed, 1, __ATOMIC_RELEASE);
    errno = 0;
    wrc   = opti_mem_write_relro_ptr(slot_addr, orig_fn, hook_addr);
    if (wrc != 0) {
        const int err_no = errno;
        __atomic_store_n(&g_prof_hook.installed, 0, __ATOMIC_RELEASE);
        snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
                 "relro_write_fail slot=0x%llx orig=0x%llx rc=%d errno=%d",
                 (unsigned long long)slot_addr, (unsigned long long)orig_fn, wrc, err_no);
        return -1;
    }
    snprintf(g_prof_last_diag, sizeof(g_prof_last_diag),
             "attached_%s_%s slot=0x%llx orig=0x%llx prot=0x%x",
             is_chained ? "chained" : "native",
             is_prim ? "primary" : "fallback",
             (unsigned long long)slot_addr,
             (unsigned long long)orig_fn,
             (unsigned)target_prot);
    return 0;
}

static void opti_profile_adapter_uninstall(OptiAdapterContext *ctx) {
    uint64_t hook_addr = (uint64_t)(uintptr_t)&opti_profile_vtable_apply_trampoline;
    uint32_t spins;
    (void)ctx;
    if (!__atomic_load_n(&g_prof_hook.installed, __ATOMIC_ACQUIRE)) {
        return;
    }
    __atomic_store_n(&g_prof_hook.installed, 0, __ATOMIC_RELEASE);
    if (g_prof_hook.hooked_slot_addr != 0u && g_prof_hook.orig_apply_addr != 0u) {
        (void)opti_mem_write_relro_ptr(g_prof_hook.hooked_slot_addr,
                                       hook_addr,
                                       g_prof_hook.orig_apply_addr);
    }
    for (spins = 0u; spins < 50000u; ++spins) {
        if (__atomic_load_n(&g_prof_hook.inflight, __ATOMIC_ACQUIRE) == 0u) {
            break;
        }
        sched_yield();
    }
    if (__atomic_load_n(&g_prof_hook.inflight, __ATOMIC_ACQUIRE) == 0u) {
        memset(&g_prof_hook.ctx, 0, sizeof(g_prof_hook.ctx));
        memset(&g_prof_hook.spec, 0, sizeof(g_prof_hook.spec));
        memset(&g_prof_hook.drs, 0, sizeof(g_prof_hook.drs));
        g_prof_hook.hooked_slot_addr = 0u;
        g_prof_hook.orig_apply_addr  = 0u;
        g_prof_hook.cached_fs_base   = 0u;
        g_prof_hook.cached_tls_ctx   = 0u;
        g_prof_hook.cached_dcb_va    = 0u;
        g_prof_hook.last_ts_ns       = 0u;
        g_prof_hook.last_fov         = 0.0f;
        g_prof_hook.last_rw          = 0u;
        g_prof_hook.last_rh          = 0u;
    }
}

static int opti_profile_adapter_apply_drs(OptiAdapterContext *ctx,
                                          float               min_pct,
                                          float               max_pct,
                                          float               fixed_pct) {
    uint8_t in_reset = 1u;
    uint8_t pending  = 1u;
    if (!g_prof_hook.installed || !ctx || ctx->eboot_base == 0u ||
        g_prof_hook.spec.reset_pending_rva == 0u || g_prof_hook.spec.in_reset_rva == 0u) {
        return -1;
    }
    g_prof_hook.drs.supported          = 1u;
    g_prof_hook.drs.active             = 1u;
    g_prof_hook.drs.min_screen_pct     = opti_clampf(min_pct, 25.0f, 100.0f);
    g_prof_hook.drs.max_screen_pct     = opti_clampf(max_pct, g_prof_hook.drs.min_screen_pct, 100.0f);
    g_prof_hook.drs.current_screen_pct = (fixed_pct > 0.0f)
                                             ? opti_clampf(fixed_pct, 25.0f, 100.0f)
                                             : g_prof_hook.drs.max_screen_pct;
    if (opti_mem_read_safe(ctx->eboot_base + g_prof_hook.spec.in_reset_rva, &in_reset, 1u) == 0 &&
        opti_mem_read_safe(ctx->eboot_base + g_prof_hook.spec.reset_pending_rva, &pending, 1u) == 0 &&
        in_reset == 0u && pending == 0u) {
        uint8_t one = 1u;
        (void)opti_mem_write_safe(ctx->eboot_base + g_prof_hook.spec.reset_pending_rva, &one, 1u);
    }
    return 0;
}

static int opti_profile_adapter_query_drs(OptiAdapterContext *ctx, OptiDrsState *out) {
    (void)ctx;
    if (!out || !g_prof_hook.installed) {
        return -1;
    }
    *out                 = g_prof_hook.drs;
    out->target_render_w = g_prof_hook.last_rw;
    out->target_render_h = g_prof_hook.last_rh;
    return 0;
}

static const OptiAdapter k_opti_adapter_profile = {
    OPTI_ADAPTER_PROFILE,
    "profile",
    100,
    opti_profile_adapter_detect,
    opti_profile_adapter_install,
    opti_profile_adapter_uninstall,
    opti_profile_adapter_apply_drs,
    opti_profile_adapter_query_drs,
    NULL,
    NULL
};

const OptiAdapter *opti_adapter_profile_get(void) {
    return &k_opti_adapter_profile;
}
