/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_HFW10_QUEUE_H
#define OPTI_HFW10_QUEUE_H
#include <stdint.h>

/* HFW10: Horizon paces itself on the number of flips still pending in VideoOut. With frame
 * generation each game frame is two flips, so the game waited for the real one as well. This
 * tracks where each game frame starts in the flip sequence, to report pending game frames. */
#define OPTI_HFW10_RING 16u
typedef struct OptiHfw10Queue {
    volatile uint64_t first[OPTI_HFW10_RING]; /* flip number of the first flip of frame seq */
    volatile uint64_t subm;                   /* newest frame with a flip submitted */
    volatile uint64_t paired_seq;             /* newest frame whose first submitted flip was generated */
    volatile uint32_t calls, adjusted, installed;
    uint64_t          orig_va, clock_va;
    volatile uint64_t flip_time; /* as reported to the game */
    volatile uint32_t gate_us;
} OptiHfw10Queue;

/* Present Worker, right after a flip was counted: flips = flips submitted so far. */
static inline void opti_hfw10_note(OptiHfw10Queue *q, uint64_t seq, uint64_t flips) {
    if (seq == 0u || flips == 0u || __atomic_load_n(&q->subm, __ATOMIC_RELAXED) == seq) return;
    __atomic_store_n(&q->first[seq % OPTI_HFW10_RING], flips - 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&q->subm, seq, __ATOMIC_RELEASE);
}

/* Pending game frames, or -1 to use the raw number. *after = flips shown since the first flip
 * of the frame on screen (1 = its real frame is already up). flips must be read before pending. */
static inline int32_t opti_hfw10_pending(const OptiHfw10Queue *q, uint64_t pub, uint64_t worker_done,
                                         uint64_t flips, uint32_t pending, uint32_t *after) {
    const uint64_t subm = __atomic_load_n(&q->subm, __ATOMIC_ACQUIRE);
    const uint64_t shown = flips > pending ? flips - pending : 0u;
    const uint64_t sent = subm > worker_done ? subm : worker_done;
    uint64_t s = subm, n = pub > sent ? pub - sent : 0u;
    uint32_t i;
    *after = 0u;
    if (subm == 0u || flips <= __atomic_load_n(&q->first[subm % OPTI_HFW10_RING], __ATOMIC_ACQUIRE)) return -1;
    for (i = 0u; i < 8u && s > 0u; ++i, --s) {
        const uint64_t f = __atomic_load_n(&q->first[s % OPTI_HFW10_RING], __ATOMIC_ACQUIRE);
        if (f < shown) {
            const uint64_t d = shown - 1u - f;
            *after = d > 3u ? 0u : (uint32_t)d;
            break;
        }
        n++;
    }
    return n > 16u ? -1 : (int32_t)n;
}
#endif
