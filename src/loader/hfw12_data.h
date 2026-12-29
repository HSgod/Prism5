/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_HFW12_DATA_H
#define OPTI_HFW12_DATA_H
#include <stdint.h>

/* HFW12: Horizon Forbidden West PPSA17905 01.030.000, PS5 Base only.
 * Writable data starts at 0x324C000. The page-protection search can land on
 * a later writable run; the import table is then taken as data-relative and
 * every hook address is wrong. Only the exact scope at its fixed base is
 * corrected. */
#define OPTI_HFW12_BASE      UINT64_C(0x400000)
#define OPTI_HFW12_DATA      UINT64_C(0x324C000)
#define OPTI_HFW12_DATA_MAX  UINT64_C(0x3250000)

/* Set by the daemon only for the exact HFW Base/01.030.000 launch. */
extern int g_opti_hfw12_want;

static inline uint64_t opti_hfw12_data_base(int want, uint64_t mapbase, uint64_t rw_base) {
    return (want && mapbase == OPTI_HFW12_BASE &&
            (rw_base == 0u || rw_base > OPTI_HFW12_DATA_MAX))
               ? OPTI_HFW12_DATA
               : rw_base;
}
#endif
