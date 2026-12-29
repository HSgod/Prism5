/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_GY25_SEGMENT_H
#define OPTI_GY25_SEGMENT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_config.h"

/* GY25: a present DCB smaller than the LSFG block is not the end of the road on
 * AGC: sceAgcCbNop goes through the title's own out-of-space callback, which
 * opens a new command chunk. Split the recorded PM4 at packet boundaries and
 * reserve it piece by piece. Every piece is reserved BEFORE any word is copied:
 * if AGC refuses one, only inert NOPs remain and nothing partial can execute. */
#define GY25_SEG_WORDS 1024u
#define GY25_SEG_MAX   64u
#define GY25_NOP1      0xFFFF1000u

static inline uint32_t opti_gy25_packet_words(const uint32_t *w, uint32_t left) {
    const uint32_t h = w[0];
    uint32_t       n;
    if ((h >> 30) == 2u || h == GY25_NOP1) {
        return 1u;
    }
    if ((h >> 30) != 3u) {
        return 0u;
    }
    n = ((h >> 16) & 0x3FFFu) + 2u;
    return n <= left ? n : 0u;
}

static inline int opti_gy25_segmented_copy(void *dcb, uint32_t *(*cb_nop)(void *, uint32_t),
                                           const uint32_t *src, uint32_t n,
                                           const uint32_t *bar_offs, uint32_t bar_count,
                                           uint32_t *fence_counter,
                                           void (*flush)(const void *, size_t), uint32_t *segs_out) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    uint32_t      *dst[GY25_SEG_MAX];
    uint32_t       at[GY25_SEG_MAX];
    uint32_t       len[GY25_SEG_MAX];
    uint32_t       segs = 0u, pos = 0u, i, b;

    if (!cb || !cb_nop || !src || n == 0u) {
        return 1;
    }
    /* Plan first: a malformed stream must not consume any command space. */
    while (pos < n) {
        uint32_t take = 0u;
        while (pos + take < n) {
            const uint32_t pk = opti_gy25_packet_words(src + pos + take, n - pos - take);
            if (pk == 0u) {
                return 1; /* not a whole PM4 stream */
            }
            if (take != 0u && take + pk > GY25_SEG_WORDS) {
                break;
            }
            if (pk > GY25_SEG_WORDS) {
                return 1;
            }
            take += pk;
        }
        if (segs >= GY25_SEG_MAX) {
            return 2;
        }
        at[segs]    = pos;
        len[segs++] = take;
        pos += take;
    }
    for (i = 0u; i < segs; ++i) {
        size_t delta;
        dst[i] = cb_nop(dcb, len[i]);
        if (dst[i] == NULL || cb->up == NULL || cb->up < dst[i]) {
            return 3; /* title could not supply another chunk */
        }
        delta = (size_t)(cb->up - dst[i]);
        if (delta != (size_t)len[i] && delta != (size_t)len[i] + 1u) {
            return 4;
        }
        if (delta == (size_t)len[i] + 1u) {
            dst[i][len[i]] = GY25_NOP1;
        }
    }
    for (i = 0u; i < segs; ++i) {
        memcpy(dst[i], src + at[i], (size_t)len[i] * sizeof(uint32_t));
    }
    for (b = 0u; b < bar_count; ++b) {
        const uint32_t off = bar_offs[b];
        uint32_t       fv, k;
        if (off + 17u > n) {
            continue;
        }
        fv = __atomic_add_fetch(fence_counter, 1u, __ATOMIC_ACQ_REL);
        for (k = 5u; k <= 12u; k += 7u) {
            for (i = 0u; i < segs; ++i) {
                if (off + k >= at[i] && off + k < at[i] + len[i]) {
                    dst[i][off + k - at[i]] = fv;
                    break;
                }
            }
        }
    }
    if (flush) {
        for (i = 0u; i < segs; ++i) {
            flush(dst[i], (size_t)len[i] * sizeof(uint32_t));
        }
    }
    if (segs_out) {
        *segs_out = segs;
    }
    return 0;
}

/* GY26: keep an already running LSFG when only the re-estimate wants it off. */
#define GY26_MIN_REAL_FREE (UINT64_C(32) << 20)
static inline int opti_gy26_keep_running_lsfg(uint32_t requested, uint32_t running,
                                              uint32_t effective, int probe_ok,
                                              uint64_t real_free) {
    return requested == (uint32_t)OPTI_FG_LSFG && running == (uint32_t)OPTI_FG_LSFG &&
           effective == (uint32_t)OPTI_FG_OFF && probe_ok && real_free >= GY26_MIN_REAL_FREE;
}

#endif
