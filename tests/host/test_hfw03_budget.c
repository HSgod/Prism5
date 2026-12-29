/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final host tests.
 */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "loader/hfw03_budget.h"
static void put(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
int main(void) {
    char d[64], p[128], b[200];
    snprintf(d, sizeof(d), "/tmp/hfw03_%d", (int)getpid());
    snprintf(p, sizeof(p), "%s/tight_dmem/PPSA17905.hfw03", d);
    /* 192 -> 0, then stays at 0; the marker left by earlier builds still means 192 */
    assert(opti_hfw03_cut_mib(d) == 192 && opti_hfw03_cut_mib("") == 0 && opti_hfw03_cut_mib(NULL) == 0);
    assert(opti_hfw03_step_down(d, 192, 0) == -1 && opti_hfw03_cut_mib(d) == 192);
    assert(opti_hfw03_step_down(d, 256, 1) == 192 && opti_hfw03_cut_mib(d) == 192);
    assert(opti_hfw03_step_down(d, 192, 1) == 0 && opti_hfw03_cut_mib(d) == 0);
    assert(opti_hfw03_step_down(d, 0, 1) == -1);
    FILE *f = fopen(p, "w"); assert(f); fputs("next_mib=4096\n", f); fclose(f);
    assert(opti_hfw03_cut_mib(d) == 0); /* damaged marker is safe */
    unlink(p); assert(opti_hfw03_cut_mib(d) == 192);
    uint8_t s[6] = { 0x48, 0x05, 0x00, 0xC0, 0xFF, 0xFC };
    assert(opti_hfw03_signature_ok(s)); s[5] = 0xEC; assert(!opti_hfw03_signature_ok(s));
    uint8_t t[OPTI_HFW03_TABLE_LEN] = {0};
    assert(!opti_hfw03_format(t, b, sizeof(b)));
    t[0] = 1; put(t + 8, UINT64_C(12240) << 20); put(t + 0x18, UINT64_C(1847) << 20);
    put(t + 0x28 + 7 * 0x48 + 8, UINT64_C(8000) << 20); put(t + 0x28 + 7 * 0x48 + 16, UINT64_C(8000) << 20);
    t[0x28 + 3 * 0x48 + 0x20] = 0x82;
    assert(opti_hfw03_format(t, b, sizeof(b)) && strstr(b, "game=12240M direct=1847M") && strstr(b, "0/0d") && strstr(b, " 8000/8000"));
    for (int k = 0; k < 8; k++) { put(t + 0x28 + k * 0x48 + 8, ~UINT64_C(0)); put(t + 0x28 + k * 0x48 + 16, ~UINT64_C(0)); }
    memset(b, 7, sizeof(b)); assert(opti_hfw03_format(t, b, 100) && strlen(b) < 100 && b[100] == 7);
    printf("[PASS] HFW03 tiers, safe marker, signature, bounded table format\n");
    return 0;
}
