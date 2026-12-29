/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_HFW03_BUDGET_H
#define OPTI_HFW03_BUDGET_H
#include <stddef.h>
#include <stdint.h>

/* HFW03: small Direct Memory cut for the exact HFW01 scope only.
 * The game computes: main pool = total - 48 MiB - 1847 MiB - fixed pools (+173 MiB,
 * capped at 8000 MiB). Lowering the reported total shrinks that pool and leaves
 * the top of memory untouched. Tiers step down after a crash at boot. */
#define OPTI_HFW03_CUT_MIB    192u /* 512 and 256 crash the game at boot; 192 confirmed on console */
#define OPTI_HFW03_SIG_VA     UINT64_C(0x677749) /* add rax,-0x3004000 */
#define OPTI_HFW03_SIG_BYTES  6u
#define OPTI_HFW03_TABLE_VA   UINT64_C(0x3cd8c70)
#define OPTI_HFW03_TABLE_LEN  0x268u
#define OPTI_HFW03_POOLS      8u

int      opti_hfw03_signature_ok(const uint8_t bytes[OPTI_HFW03_SIG_BYTES]);
/* Cut for this launch: 192 or 0 MiB. An unreadable marker means 0. */
uint32_t opti_hfw03_cut_mib(const char *data_dir);
/* Records a boot crash; returns the cut for the next launch, or -1 on error. */
int      opti_hfw03_step_down(const char *data_dir, uint32_t failed_mib, int allow_disk);
/* One log line from the game's own table. Returns 0 while it is not filled in. */
int      opti_hfw03_format(const uint8_t table[OPTI_HFW03_TABLE_LEN], char *out, size_t cap);
#endif
