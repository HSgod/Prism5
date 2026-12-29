/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final host tests.
 */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "gpu/hfw10_queue.h"

/* 60 Hz FIFO, one flip per VBlank (two without generation: flip rate 1). The game releases the
 * end of a frame when its queue view is empty AND 28.5 ms passed since the last flip it sees;
 * the flip is submitted 2.4 ms later, 3.9 ms with generation. The 28.5 ms is an assumption
 * that reproduces 30 FPS without generation. Unit: 0.1 ms. */
static double vblanks_per_frame(int fg, int view) {
    OptiHfw10Queue q; memset(&q, 0, sizeof(q));
    uint64_t flips = 0, shown = 0, seq = 0, next_vb = 167, t = 0, submit_at = 0, start = 0, last = 0;
    int building = 0;
    for (; seq < 400; ++t) {
        if (t == next_vb) {
            next_vb += 167;
            if (shown < flips && (fg || t - last >= 330)) { shown++; last = t; }
        }
        if (!building) {
            uint32_t after = 0; int32_t pend = (int32_t)(flips - shown); int64_t seen = (int64_t)last;
            if (view) {
                const int32_t v = opti_hfw10_pending(&q, seq, seq, flips, (uint32_t)pend, &after);
                if (v >= 0) { pend = v; seen -= (int64_t)after * 167 + 25; }
            }
            if (pend == 0 && (int64_t)t - seen >= 285) { building = 1; submit_at = t + (fg ? 39 : 24); }
        } else if (t >= submit_at) {
            seq++;
            for (int k = 0; k < (fg ? 2 : 1); ++k) { flips++; opti_hfw10_note(&q, seq, flips); }
            building = 0;
            if (seq == 100) start = t;
        }
    }
    return (double)(t - start) / 167.0 / 300.0;
}

int main(void) {
    OptiHfw10Queue q; uint32_t after;
    memset(&q, 0, sizeof(q));
    assert(opti_hfw10_pending(&q, 5, 5, 0, 0, &after) == -1);           /* nothing tracked: raw */
    opti_hfw10_note(&q, 1, 1);                                          /* real-only frame */
    opti_hfw10_note(&q, 2, 2); opti_hfw10_note(&q, 2, 3);               /* generated + real */
    opti_hfw10_note(&q, 3, 4); opti_hfw10_note(&q, 3, 5);
    assert(q.first[2] == 1 && q.first[3] == 3 && q.subm == 3);
    assert(opti_hfw10_pending(&q, 3, 3, 5, 4, &after) == 2 && after == 0);
    assert(opti_hfw10_pending(&q, 3, 3, 5, 3, &after) == 1 && after == 0); /* generated 2 up */
    assert(opti_hfw10_pending(&q, 3, 3, 5, 2, &after) == 1 && after == 1); /* real 2 up */
    assert(opti_hfw10_pending(&q, 3, 3, 5, 1, &after) == 0 && after == 0);
    assert(opti_hfw10_pending(&q, 3, 3, 5, 0, &after) == 0 && after == 1);
    assert(opti_hfw10_pending(&q, 4, 3, 5, 0, &after) == 1);            /* one still on the GPU */
    assert(opti_hfw10_pending(&q, 4, 4, 5, 0, &after) == 0);            /* frame 4 dropped: never stuck */
    assert(opti_hfw10_pending(&q, 3, 3, 0, 1, &after) == -1);           /* counters restarted: raw */
    for (uint32_t p = 0; p < 40; ++p) assert(opti_hfw10_pending(&q, 3, 3, 5, p, &after) <= 3);
    {
        const double off = vblanks_per_frame(0, 0), raw = vblanks_per_frame(1, 0), fix = vblanks_per_frame(1, 1);
        printf("model VBlanks/frame: off=%.2f FG raw=%.2f FG fixed=%.2f\n", off, raw, fix);
        assert(off > 1.9 && off < 2.1 && raw >= 2.9 && fix > 1.9 && fix < 2.1);
        printf("[PASS] HFW10 queue view, bounded, never stuck\n");
    }
    return 0;
}
