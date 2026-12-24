/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx fsr4_f4_pm4.h)
 * Copyright (C) 2026 Mihawk-99 (libps5vk / Mesa GFX10 PM4 definitions)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Safe PM4 command-stream walker and dispatch NOP skipper.
 *
 * WAIT_REG_MEM (0x3C) SAFETY RULE (zero GPU hang guarantee):
 * When Prism5 NOPs the game's original upscaler dispatches, nothing those
 * shaders would have written lands in memory. A WAIT_REG_MEM that depends on a
 * shader write would stall the AMD GFX10 command processor forever (GPU hang).
 * Therefore a WAIT_REG_MEM is kept ONLY when ALL four conditions hold on the
 * exact words of the current frame's range:
 *   1. 7-word packet, only known Mesa control bits (0x00000137), function in
 *      {== (3), != (4), >= (5)}, MEM_SPACE == 1 (memory, never register),
 *      4-byte aligned address;
 *   2. An earlier KEPT CP-side writer in the same range writes that address
 *      (8-word RELEASE_MEM 32/64-bit value, or 7-word DMA_DATA immediate fill);
 *   3. The LAST kept packet before the wait that may overlap that address is
 *      such a deterministic writer (timestamps, memory-to-memory DMA copies,
 *      EVENT_WRITE_EOP/_EOS, or unknown layouts taint the range -> refused);
 *   4. (written_value & mask) <function> reference evaluates TRUE.
 * Any failure refuses the entire range so the original upscaler runs untouched.
 */

#include "gpu_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define OPTI_PM4_MAX_WAIT   4u
#define OPTI_PM4_MAX_WR     8u
#define OPTI_WAIT_CTL_KNOWN 0x00000137u /* FUNCTION[2:0] | MEM_SPACE[5:4] | ENGINE[8] */

typedef struct OptiCpWrite {
    uint32_t at;
    uint32_t op;
    uint64_t addr;
    uint64_t span; /* Upper bound of bytes that MAY be written (~0ull = anywhere) */
    uint64_t sure; /* Bytes whose exact value is known (0 = unknown) */
    uint32_t lo;
    uint32_t hi;
    uint8_t  fill;
} OptiCpWrite;

static uint32_t wait_func(uint32_t ctl)   { return ctl & 7u; }
static uint32_t wait_space(uint32_t ctl)  { return (ctl >> 4) & 3u; }
static uint32_t rel_dst(uint32_t w2)      { return (w2 >> 16) & 3u; }
static uint32_t rel_data(uint32_t w2)     { return (w2 >> 29) & 7u; }
static uint32_t dma_dst(uint32_t ctl)     { return (ctl >> 20) & 3u; }
static uint32_t dma_src(uint32_t ctl)     { return (ctl >> 29) & 3u; }

static int wait_passes(uint32_t func, uint32_t v, uint32_t mask, uint32_t ref) {
    const uint32_t m = v & mask;
    switch (func) {
        case 3u: return m == ref;
        case 4u: return m != ref;
        case 5u: return m >= ref;
        default: return 0;
    }
}

/*
 * Classifies EVERY kept packet that can write memory so the wait verifier
 * never misses an intervening clobber. Unknown layouts taint all memory.
 */
static int extract_cp_write(const uint32_t *p,
                            uint32_t        op,
                            uint32_t        size,
                            uint32_t        at,
                            OptiCpWrite    *o) {
    memset(o, 0, sizeof(*o));
    o->at = at;
    o->op = op;

    if (op == 0x47u || op == 0x48u) {
        /* EVENT_WRITE_EOP / _EOS: unknown layout/value -> taint everywhere */
        o->span = ~UINT64_C(0);
        return 1;
    }
    if (op == 0x46u) {
        /* EVENT_WRITE: 2 words = event only (no memory write); >=4 words = counter write */
        if (size <= 2u) {
            return 0;
        }
        if (size == 4u) {
            o->addr = (uint64_t)p[2] | ((uint64_t)p[3] << 32);
            o->span = 4096u;
        } else {
            o->span = ~UINT64_C(0);
        }
        return 1;
    }
    if (op == 0x49u) {
        /* RELEASE_MEM: 8 words on PS5 GFX10 */
        if (size != 8u) {
            o->span = ~UINT64_C(0);
            return 1;
        }
        const uint32_t dst  = rel_dst(p[2]);
        const uint32_t data = rel_data(p[2]);
        if (data == 0u) {
            return 0; /* Discard: no memory write */
        }
        if (dst >= 2u) {
            o->span = ~UINT64_C(0);
            return 1;
        }
        o->addr = (uint64_t)p[3] | ((uint64_t)p[4] << 32);
        o->span = 8u;
        if (data == 1u) {
            o->span = 4u;
            o->sure = 4u;
            o->lo   = p[5];
        } else if (data == 2u) {
            o->sure = 8u;
            o->lo   = p[5];
            o->hi   = p[6];
        }
        /* data == 3 (timestamp) or other: span=8, sure=0 (value unknown -> refuses wait) */
        return 1;
    }
    if (op == 0x50u && size == 7u) {
        /* DMA_DATA */
        const uint32_t dst = dma_dst(p[1]);
        const uint32_t src = dma_src(p[1]);
        if (dst == 1u) {
            return 0; /* GDS, not memory */
        }
        if (dst == 2u) {
            o->span = ~UINT64_C(0);
            return 1;
        }
        const uint64_t n26 = (uint64_t)(p[6] & 0x03FFFFFFu);
        const uint64_t n21 = (uint64_t)(p[6] & 0x001FFFFFu);
        o->addr = (uint64_t)p[4] | ((uint64_t)p[5] << 32);
        o->span = n26;
        if ((dst == 0u || dst == 3u) && src == 2u && n26 == n21) {
            o->sure = n21;
            o->lo   = p[2];
            o->fill = 1u;
        }
        return n26 != 0u;
    }
    return 0;
}

static int cp_write_overlaps(const OptiCpWrite *w, uint64_t addr) {
    if (w->span == ~UINT64_C(0)) {
        return 1;
    }
    if (addr > UINT64_MAX - 4u || w->addr > UINT64_MAX - w->span) {
        return 1; /* Wraparound conservative taint */
    }
    return (addr + 4u > w->addr) && (addr < w->addr + w->span);
}

static int cp_write_value_at(const OptiCpWrite *w, uint64_t addr, uint32_t *val_out) {
    uint64_t off;
    if (addr < w->addr || (addr - w->addr) > w->sure || (w->sure - (addr - w->addr)) < 4u) {
        return 0;
    }
    off = addr - w->addr;
    if (w->fill) {
        if ((off & 3u) != 0u) {
            return 0;
        }
        *val_out = w->lo;
        return 1;
    }
    if (off == 0u) {
        *val_out = w->lo;
        return 1;
    }
    if (off == 4u) {
        *val_out = w->hi;
        return 1;
    }
    return 0;
}

/* Returns 1 if WAIT_REG_MEM (0x3C) is provably safe to keep, 0 if refused. */
static int judge_wait_reg_mem(const uint32_t    *p,
                              uint32_t           size,
                              const OptiCpWrite *wr,
                              uint32_t           nwr) {
    uint32_t ctl;
    uint32_t fn;
    uint64_t addr;
    uint32_t ref;
    uint32_t mask;
    uint32_t k;

    if (size != 7u) {
        return 0;
    }
    ctl  = p[1];
    addr = (uint64_t)p[2] | ((uint64_t)p[3] << 32);
    ref  = p[4];
    mask = p[5];
    fn   = wait_func(ctl);

    if ((ctl & ~OPTI_WAIT_CTL_KNOWN) != 0u || fn < 3u || fn > 5u || wait_space(ctl) != 1u) {
        return 0;
    }
    if ((addr & 3u) != 0u) {
        return 0;
    }

    for (k = nwr; k-- > 0u;) {
        uint32_t v = 0u;
        if (!cp_write_overlaps(&wr[k], addr)) {
            continue;
        }
        if (!cp_write_value_at(&wr[k], addr, &v)) {
            return 0; /* Last writer's value unknown */
        }
        return wait_passes(fn, v, mask, ref);
    }
    return 0; /* No earlier kept writer in this range */
}

/* 0 = kept, 1 = dispatch, 2 = refused, 3 = unknown */
static uint32_t classify_pkt3(uint32_t op, uint32_t size) {
    switch (op) {
        case 0x15u: /* DISPATCH_DIRECT (5 words) */
            return (size == 5u) ? 1u : 3u;
        case 0x16u: /* DISPATCH_INDIRECT (3 words) */
            return (size == 3u) ? 1u : 3u;
        case 0x10u: /* NOP */
        case 0x11u: /* SET_BASE */
        case 0x63u: /* AGC table loads */
        case 0x64u:
        case 0x9Fu:
        case 0x68u: /* SET_CONFIG_REG */
        case 0x69u: /* SET_CONTEXT_REG */
        case 0x76u: /* SET_SH_REG */
        case 0x77u: /* SET_SH_REG_OFFSET */
        case 0x79u: /* SET_UCONFIG_REG */
        case 0x7Au: /* SET_UCONFIG_REG_INDEX */
        case 0x9Bu: /* SET_SH_REG_INDEX */
        case 0x46u: /* EVENT_WRITE */
        case 0x47u: /* EVENT_WRITE_EOP */
        case 0x48u: /* EVENT_WRITE_EOS */
        case 0x49u: /* RELEASE_MEM */
        case 0x58u: /* ACQUIRE_MEM */
            return 0u;
        case 0x50u: /* DMA_DATA (only 7-word form is safe) */
            return (size == 7u) ? 0u : 2u;
        case 0x3Fu: /* INDIRECT_BUFFER */
        case 0x33u: /* INDIRECT_BUFFER_CONST */
        case 0x3Cu: /* WAIT_REG_MEM (verified separately by judge_wait_reg_mem) */
        case 0x93u: /* WAIT_REG_MEM64 */
        case 0x37u: /* WRITE_DATA */
        case 0x40u: /* COPY_DATA */
        case 0x41u: /* CP_DMA */
        case 0x22u: /* COND_EXEC */
        case 0x23u: /* PRED_EXEC */
        case 0x24u: /* DRAW_* */
        case 0x25u:
        case 0x27u:
        case 0x2Cu:
        case 0x2Du:
        case 0x2Eu:
        case 0x30u:
        case 0x35u:
        case 0x38u:
            return 2u;
        default:
            return 3u;
    }
}

void opti_pm4_walk(const uint32_t    *words,
                   size_t             word_count,
                   OptiPm4WalkReport *report_out) {
    OptiCpWrite wr[OPTI_PM4_MAX_WR];
    uint32_t    nwr     = 0u;
    uint32_t    i       = 0u;
    int         refused = 0;
    uint32_t    n;

    if (!report_out) {
        return;
    }
    memset(report_out, 0, sizeof(*report_out));

    if (!words || word_count == 0u || word_count > OPTI_PM4_MAX_WORDS) {
        report_out->verdict = (uint32_t)OPTI_PM4_LONG;
        return;
    }

    n = (uint32_t)word_count;
    while (i < n) {
        const uint32_t h    = words[i];
        const uint32_t type = h >> 30;
        const uint32_t size = (type == 2u || h == OPTI_PM4_NOP1)
                                  ? 1u
                                  : (((h >> 16) & 0x3FFFu) + 2u);
        uint32_t cls        = 0u;
        uint32_t op         = 0u;

        if (type == 1u || size > (n - i)) {
            report_out->verdict         = (uint32_t)OPTI_PM4_BROKEN;
            report_out->words_walked    = i;
            report_out->refused_opcode  = h;
            report_out->refused_at_word = i;
            return;
        }

        report_out->packet_count++;

        if (h == OPTI_PM4_NOP1 || type == 2u) {
            cls = 0u;
        } else if (type == 0u) {
            cls = 3u;
            op  = 0u;
        } else {
            op  = (h >> 8) & 0xFFu;
            cls = classify_pkt3(op, size);
            if (cls == 1u) {
                if (report_out->dispatch_count < OPTI_PM4_MAX_DISPATCHES) {
                    report_out->dispatch_offsets[report_out->dispatch_count] = i;
                    report_out->dispatch_sizes[report_out->dispatch_count]   = size;
                }
                report_out->dispatch_count++;
            } else if (op == 0x3Cu) {
                report_out->wait_count++;
                if (report_out->wait_count <= OPTI_PM4_MAX_WAIT &&
                    judge_wait_reg_mem(words + i, size, wr, nwr)) {
                    cls = 0u;
                } else {
                    cls = 2u;
                }
            } else if (cls == 0u &&
                       (op == 0x49u || op == 0x50u || op == 0x46u ||
                        op == 0x47u || op == 0x48u)) {
                OptiCpWrite cw;
                if (extract_cp_write(words + i, op, size, i, &cw)) {
                    if (nwr == OPTI_PM4_MAX_WR) {
                        memmove(&wr[0], &wr[1], sizeof(wr[0]) * (OPTI_PM4_MAX_WR - 1u));
                        nwr--;
                    }
                    wr[nwr++] = cw;
                }
            }
        }

        if (cls >= 2u && !refused) {
            refused                     = 1;
            report_out->refused_opcode  = op;
            report_out->refused_at_word = i;
        }
        i += size;
    }

    report_out->words_walked = n;
    if (refused) {
        report_out->verdict = (uint32_t)OPTI_PM4_REFUSED;
    } else if (report_out->dispatch_count == 0u) {
        report_out->verdict = (uint32_t)OPTI_PM4_NODISP;
    } else if (report_out->dispatch_count > OPTI_PM4_MAX_DISPATCHES) {
        report_out->verdict = (uint32_t)OPTI_PM4_MANYDISP;
    } else {
        report_out->verdict = (uint32_t)OPTI_PM4_OK;
    }
}

uint32_t opti_pm4_nop_dispatches(uint32_t                *words,
                                 size_t                   word_count,
                                 const OptiPm4WalkReport *report) {
    uint32_t d;
    if (!words || !report || report->verdict != (uint32_t)OPTI_PM4_OK) {
        return 0u;
    }
    if (report->dispatch_count == 0u || report->dispatch_count > OPTI_PM4_MAX_DISPATCHES) {
        return 0u;
    }
    for (d = 0u; d < report->dispatch_count; ++d) {
        const uint32_t off = report->dispatch_offsets[d];
        const uint32_t sz  = report->dispatch_sizes[d];
        if ((size_t)off >= word_count || (size_t)off + (size_t)sz > word_count) {
            return 0u; /* Safety abort before mutating anything out of bounds */
        }
    }
    for (d = 0u; d < report->dispatch_count; ++d) {
        const uint32_t off = report->dispatch_offsets[d];
        /* Preserve COUNT field [29:16] and switch opcode [15:8] to Type-3 NOP (0x10) */
        words[off] = (words[off] & 0x3FFF0000u) | 0xC0001000u;
    }
    return report->dispatch_count;
}

int opti_pm4_dispatches_match_8x8(const uint32_t          *words,
                                  size_t                   word_count,
                                  const OptiPm4WalkReport *report,
                                  uint32_t                 rw,
                                  uint32_t                 rh,
                                  uint32_t                 ow,
                                  uint32_t                 oh) {
    const uint32_t rgx = (rw + 7u) / 8u;
    const uint32_t rgy = (rh + 7u) / 8u;
    const uint32_t ogx = (ow + 7u) / 8u;
    const uint32_t ogy = (oh + 7u) / 8u;
    uint32_t       d;

    if (!words || !report || report->verdict != (uint32_t)OPTI_PM4_OK ||
        report->dispatch_count == 0u) {
        return 0;
    }
    for (d = 0u; d < report->dispatch_count; ++d) {
        const uint32_t off = report->dispatch_offsets[d];
        if ((size_t)off + 5u > word_count) {
            return 0;
        }
        if (((words[off] >> 8) & 0xFFu) != 0x15u) {
            return 0;
        }
        {
            const uint32_t gx = words[off + 1u];
            const uint32_t gy = words[off + 2u];
            const uint32_t gz = words[off + 3u];
            const int is_render = (gx == rgx && gy == rgy && gz == 1u);
            const int is_output = (gx == ogx && gy == ogy && gz == 1u);
            if (!is_render && !is_output) {
                return 0;
            }
        }
    }
    return 1;
}
