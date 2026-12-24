/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-mvfg fw_profiles.h)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * PS5 firmware profile table with generic untested-FW fallback.
 * Never refuses a console solely for running an unlisted firmware version;
 * returns FW_GENERIC (tested = 0) so Prism5 logs it clearly and runs safely.
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "loader_internal.h"

#include <stdio.h>
#include <string.h>

#ifdef __PROSPERO__
#include <ps5/kernel.h>
#endif

static const OptiFwProfile k_fw_profiles[] = {
    { 0x04500000u, "4.50",  0u, 12u, 4u, 0u },
    { 0x11400000u, "11.40", 1u, 12u, 4u, 0u },
    { 0x11600000u, "11.60", 0u, 12u, 4u, 0u },
    { 0x12020000u, "12.02", 1u, 12u, 4u, 0u },
    { 0x13000000u, "13.00", 1u, 12u, 4u, 0u },
    { 0x13420000u, "13.42", 1u, 12u, 4u, 0u },
    { 0x13600000u, "13.60", 0u, 12u, 4u, 0u },
    /* Firmware 14.xx support is limited to the exact versions present in the
     * ps5-payload-sdk v0.50 + pinned CRT kernel offset switch
     * (dfcd88c5b30c6afd60a8ee771e46fef23e6a6aa0): 14.00, 14.10, 14.20, 14.22,
     * 14.23, 14.40 and 14.42. Marked known (tested=0): toolchain/CRT compile
     * support only, not a full-session device test. Do not guess future
     * versions; anything else falls through to generic-untested. */
    { 0x14000000u, "14.00", 0u, 12u, 4u, 0u },
    { 0x14100000u, "14.10", 0u, 12u, 4u, 0u },
    { 0x14200000u, "14.20", 0u, 12u, 4u, 0u },
    { 0x14220000u, "14.22", 0u, 12u, 4u, 0u },
    { 0x14230000u, "14.23", 0u, 12u, 4u, 0u },
    { 0x14400000u, "14.40", 0u, 12u, 4u, 0u },
    { 0x14420000u, "14.42", 0u, 12u, 4u, 0u },
};

static const OptiFwProfile k_fw_generic = {
    0u, "generic-untested", 0u, 12u, 4u, 0u
};

uint32_t opti_fw_get_raw_version(void) {
#ifdef __PROSPERO__
    return kernel_get_fw_version();
#else
    return 0x11400000u; /* Host simulation default: 11.40 */
#endif
}

const OptiFwProfile *opti_fw_resolve_profile(uint32_t raw_fw) {
    const uint32_t masked = raw_fw & 0xFFFF0000u;
    size_t         i;

    if (masked == 0u) {
        return NULL; /* Unreadable firmware version */
    }
    for (i = 0u; i < sizeof(k_fw_profiles) / sizeof(k_fw_profiles[0]); ++i) {
        if (k_fw_profiles[i].fw_packed == masked) {
            return &k_fw_profiles[i];
        }
    }
    return &k_fw_generic;
}

void opti_fw_format_version(uint32_t raw_fw, char *out, size_t out_cap) {
    const OptiFwProfile *prof;
    unsigned int         maj;
    unsigned int         min;

    if (!out || out_cap == 0u) {
        return;
    }
    if ((raw_fw & 0xFFFF0000u) == 0u) {
        snprintf(out, out_cap, "unknown");
        return;
    }
    maj  = (unsigned int)((raw_fw >> 24) & 0xFFu);
    min  = (unsigned int)((raw_fw >> 16) & 0xFFu);
    prof = opti_fw_resolve_profile(raw_fw);
    if (prof && prof->fw_packed != 0u) {
        snprintf(out, out_cap, "%x.%02x (%s)", maj, min, prof->tested ? "tested" : "known");
    } else {
        snprintf(out, out_cap, "%x.%02x (generic)", maj, min);
    }
}
