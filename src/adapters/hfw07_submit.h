/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_HFW07_SUBMIT_H
#define OPTI_HFW07_SUBMIT_H
#include <stdint.h>
#include <string.h>
#include "opti_config.h"

/* HFW07: Horizon Forbidden West PPSA17905 01.030.000, PS5 Base only.
 * The only SubmitDcb call in this executable (0x403ab0) always passes one
 * descriptor on its own stack: { u64 address, u32 words, u8 0 }, words in
 * 1..0xfffff. The generic reader also asks the kernel whether the command
 * memory is readable; here only the range is needed, so it is never read. */
static inline int opti_hfw07_scope(const char *title, const char *version, uint32_t model) {
    return title && version && model == (uint32_t)OPTI_CONSOLE_BASE &&
           strcmp(title, "PPSA17905") == 0 && strcmp(version, "01.030.000") == 0;
}
static inline int opti_hfw07_parse(uint64_t desc, uint64_t *va, uint32_t *words) {
    uint64_t v;
    uint32_t w;
    if (desc < 0x10000u || (desc & 7u) != 0u) return 0;
    memcpy(&v, (const void *)(uintptr_t)desc, sizeof(v)); /* the real call reads it next */
    memcpy(&w, (const void *)(uintptr_t)(desc + 8u), sizeof(w));
    if (v < 0x10000u || (v & 3u) != 0u || v >= UINT64_C(0x800000000000) || w == 0u || w > 0xFFFFFu) return 0;
    *va = v;
    *words = w;
    return 1;
}
#endif
