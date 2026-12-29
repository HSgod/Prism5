/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#include "loader/hfw03_budget.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include "core/core_internal.h"

static int marker_path(const char *data_dir, char *out, size_t cap) {
    if (!data_dir || !data_dir[0]) return -1;
    const int n = snprintf(out, cap, "%s/tight_dmem/PPSA17905.hfw03", data_dir);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

int opti_hfw03_signature_ok(const uint8_t bytes[OPTI_HFW03_SIG_BYTES]) {
    static const uint8_t want[OPTI_HFW03_SIG_BYTES] = { 0x48, 0x05, 0x00, 0xC0, 0xFF, 0xFC };
    return bytes && memcmp(bytes, want, sizeof(want)) == 0;
}

uint32_t opti_hfw03_cut_mib(const char *data_dir) {
    char     path[600];
    unsigned v = 0u;
    FILE    *f;
    int      got;
    if (marker_path(data_dir, path, sizeof(path)) != 0) return 0u;
    f = fopen(path, "r");
    if (!f) return errno == ENOENT ? OPTI_HFW03_CUT_MIB : 0u;
    got = fscanf(f, "next_mib=%u", &v);
    (void)fclose(f);
    return (got == 1 && v == OPTI_HFW03_CUT_MIB) ? v : 0u;
}

int opti_hfw03_step_down(const char *data_dir, uint32_t failed_mib, int allow_disk) {
    char           path[600], dir[560];
    const uint32_t next = failed_mib > OPTI_HFW03_CUT_MIB ? OPTI_HFW03_CUT_MIB : 0u;
    FILE          *f;
    int            ok;
    if (!allow_disk || failed_mib == 0u || marker_path(data_dir, path, sizeof(path)) != 0 ||
        snprintf(dir, sizeof(dir), "%.540s/tight_dmem", data_dir) >= (int)sizeof(dir)) return -1;
    (void)opti_core_mkdir_p(dir);
    f = fopen(path, "w");
    if (!f) return -1;
    ok = fprintf(f, "next_mib=%u\n", (unsigned)next) > 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? (int)next : -1;
}

static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8u); return v; }

int opti_hfw03_format(const uint8_t t[OPTI_HFW03_TABLE_LEN], char *out, size_t cap) {
    size_t len;
    if (!t || !out || cap < 64u || t[0] != 1u || rd64(t + 8u) == 0u) return 0;
    len = (size_t)snprintf(out, cap, "budget game=%lluM direct=%lluM pools", (unsigned long long)(rd64(t + 8u) >> 20),
                           (unsigned long long)(rd64(t + 0x18u) >> 20));
    for (uint32_t k = 0u; k < OPTI_HFW03_POOLS && len < cap; ++k) {
        const uint8_t *p = t + 0x28u + k * 0x48u; /* base, size, max, align, kind */
        len += (size_t)snprintf(out + len, cap - len, " %llu/%llu%s", (unsigned long long)(rd64(p + 8u) >> 20),
                                (unsigned long long)(rd64(p + 16u) >> 20), (p[0x20] & 0x80u) ? "d" : "");
    }
    return 1;
}
