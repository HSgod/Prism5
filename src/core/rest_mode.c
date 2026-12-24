/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Lilpez & melon0918 (LPZ-Framegen v1.3.5/1.3.6 power_state.h)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Rest-Mode warning hook & safe GPU drain/pause state machine.
 *
 * Monitors PS5 system event flags SceSystemStateMgrInfo & SceSystemStateMgrStatus:
 *  - Detects early suspend bits (0x40000 / 0x80000 ~130 ms BEFORE game freeze)
 *    plus 0x200000 | 0x400 | 0x200 | 0x100 so GPU submission pauses and disk I/O
 *    quiesces BEFORE the kernel suspends the system (preventing rest-mode panics).
 *  - Fail-open design: if event flags fail to open on an unfamiliar firmware,
 *    returns OPTI_POWER_UNSUPPORTED and keeps rendering normally.
 *  - Dual false-alarm guards (LPZ v1.3.6):
 *      Lock 1: never fires suspend until normal working state (info == 1000 &&
 *              !(status & mask)) has been observed at least once; >= 8 initial
 *              non-normal reads auto-disable monitoring on that firmware.
 *      Lock 2: if a suspend warning stays raised for >= 3000 ms while the game
 *              process has NOT entered SSTOP, records those spurious bits in
 *              ignored_bits (or disables monitoring if info != 1000) and resumes.
 */

#include "core_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __PROSPERO__
extern int sceKernelOpenEventFlag(intptr_t *ef, const char *name) __attribute__((weak));
extern int sceKernelPollEventFlag(intptr_t  ef,
                                  uint64_t  bits,
                                  unsigned  mode,
                                  uint64_t *result) __attribute__((weak));
extern int sceKernelCloseEventFlag(intptr_t ef) __attribute__((weak));
#endif

static const uint32_t k_sce_kernel_ebusy = 0x80020010u;

static int default_open_flag(void *ctx, intptr_t *ef_out, const char *name) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelOpenEventFlag && ef_out && name) {
        return sceKernelOpenEventFlag(ef_out, name);
    }
    return -1;
#else
    (void)ef_out;
    (void)name;
    return -1; /* Unavailable on host unless mocked via OptiPowerOps */
#endif
}

static int default_poll_flag(void     *ctx,
                             intptr_t  ef,
                             uint64_t  bits,
                             unsigned  mode,
                             uint64_t *res) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelPollEventFlag && res) {
        return sceKernelPollEventFlag(ef, bits, mode, res);
    }
    return -1;
#else
    (void)ef;
    (void)bits;
    (void)mode;
    if (res) {
        *res = 0u;
    }
    return -1;
#endif
}

static int default_close_flag(void *ctx, intptr_t ef) {
    (void)ctx;
#ifdef __PROSPERO__
    if (sceKernelCloseEventFlag && ef != 0) {
        return sceKernelCloseEventFlag(ef);
    }
    return 0;
#else
    (void)ef;
    return 0;
#endif
}

static int read_power_flags(OptiRestMonitor *mon, uint64_t out[2]) {
    int i;
    for (i = 0; i < 2; ++i) {
        uint64_t v = 0u;
        int      rc = mon->ops.poll_flag(mon->ops.ctx, mon->ef[i], UINT64_MAX, 2u, &v);
        /* Status event flag with zero bits set returns EBUSY (0x80020010) -> normal 0 */
        if (rc != 0 && !(i == 1 && (uint32_t)rc == k_sce_kernel_ebusy)) {
            return -1;
        }
        if (rc != 0) {
            v = 0u;
        }
        out[i] = v;
    }
    mon->last_info   = out[0];
    mon->last_status = out[1];
    return 0;
}

void opti_rest_init(OptiRestMonitor *mon, const OptiPowerOps *ops) {
    static const char *const k_names[2] = {
        "SceSystemStateMgrInfo",
        "SceSystemStateMgrStatus"
    };
    int i;

    if (!mon) {
        return;
    }
    memset(mon, 0, sizeof(*mon));

    if (ops) {
        mon->ops = *ops;
    }
    if (!mon->ops.open_flag) {
        mon->ops.open_flag = default_open_flag;
    }
    if (!mon->ops.poll_flag) {
        mon->ops.poll_flag = default_poll_flag;
    }
    if (!mon->ops.close_flag) {
        mon->ops.close_flag = default_close_flag;
    }

    for (i = 0; i < 2; ++i) {
        intptr_t ef = 0;
        if (mon->ops.open_flag(mon->ops.ctx, &ef, k_names[i]) == 0) {
            mon->ef[i] = ef;
            mon->open_mask |= (uint8_t)(1u << i);
        }
    }

    mon->state = (mon->open_mask == 3u)
                     ? (uint32_t)OPTI_POWER_RUNNING
                     : (uint32_t)OPTI_POWER_UNSUPPORTED;
}

void opti_rest_close(OptiRestMonitor *mon) {
    int i;
    if (!mon) {
        return;
    }
    for (i = 0; i < 2; ++i) {
        if ((mon->open_mask & (1u << i)) != 0u && mon->ops.close_flag) {
            (void)mon->ops.close_flag(mon->ops.ctx, mon->ef[i]);
            mon->ef[i] = 0;
        }
    }
    mon->open_mask = 0u;
}

uint32_t opti_rest_poll(OptiRestMonitor *mon,
                        int              game_proc_suspended,
                        uint64_t         now_ms,
                        int              auto_pause_enabled) {
    uint64_t v[2];
    int      system_ok = 1;

    if (!mon) {
        return (uint32_t)OPTI_POWER_UNSUPPORTED;
    }

    if (!auto_pause_enabled) {
        if (game_proc_suspended) {
            mon->state = (uint32_t)OPTI_POWER_SUSPENDED;
        } else {
            mon->state = (mon->open_mask == 3u && !mon->disabled_weird)
                             ? (uint32_t)OPTI_POWER_RUNNING
                             : (uint32_t)OPTI_POWER_UNSUPPORTED;
        }
        return mon->state;
    }

    /* Direct process suspension (SSTOP) always places us into SUSPENDED */
    if (game_proc_suspended) {
        if (mon->state != (uint32_t)OPTI_POWER_SUSPENDED) {
            mon->pause_count++;
        }
        /* Real SSTOP confirms genuine rest mode — reset Lock 3 false-alarm flap window */
        mon->flap_count           = 0u;
        mon->flap_window_start_ms = 0u;
        mon->suspect_bits         = 0u;
        mon->suspect_info_bad     = 0u;
        mon->state                = (uint32_t)OPTI_POWER_SUSPENDED;
        return mon->state;
    }

    /* If event flags are unavailable or disabled by Lock 1/2, fail open */
    if (mon->open_mask != 3u || mon->disabled_weird) {
        if (mon->state == (uint32_t)OPTI_POWER_SUSPENDED) {
            mon->state = (uint32_t)OPTI_POWER_RESUMING;
        } else {
            mon->state = (uint32_t)OPTI_POWER_UNSUPPORTED;
        }
        return mon->state;
    }

    if (read_power_flags(mon, v) != 0) {
        /* Transient read error: fail open */
        return mon->state;
    }

    if ((uint16_t)v[0] == 1000u && (v[1] & OPTI_REST_EVENT_MASK & ~mon->ignored_bits) == 0u) {
        mon->seen_ok = 1u;
        system_ok    = 1;
    } else if (!mon->seen_ok) {
        /* Lock 1: unfamiliar firmware baseline -> disable after 8 consecutive weird reads */
        if (++mon->bad_init_count >= OPTI_REST_BAD_INIT_LIMIT) {
            mon->disabled_weird = 1u;
            mon->state          = (uint32_t)OPTI_POWER_UNSUPPORTED;
            return mon->state;
        }
        system_ok = 1;
    } else {
        system_ok = 0;
    }

    if (!system_ok) {
        const uint64_t offending = v[1] & OPTI_REST_EVENT_MASK & ~mon->ignored_bits;
        const uint8_t  info_bad  = ((uint16_t)v[0] != 1000u) ? 1u : 0u;
        if (mon->state == (uint32_t)OPTI_POWER_RUNNING ||
            mon->state == (uint32_t)OPTI_POWER_RESUMING) {
            mon->state            = (uint32_t)OPTI_POWER_SUSPENDING;
            mon->suspend_warn_ms  = now_ms;
            mon->suspect_bits     = offending;
            mon->suspect_info_bad = info_bad;
            mon->pause_count++;
            return mon->state;
        }
        mon->suspect_bits     |= offending;
        mon->suspect_info_bad |= info_bad;
        /* Lock 2: 3s elapsed without game freezing -> false alarm recovery */
        if (mon->state == (uint32_t)OPTI_POWER_SUSPENDING &&
            now_ms >= mon->suspend_warn_ms &&
            (now_ms - mon->suspend_warn_ms) >= OPTI_REST_FALSE_ALARM_MS) {
            if ((uint16_t)v[0] != 1000u) {
                mon->disabled_weird = 1u;
                mon->state          = (uint32_t)OPTI_POWER_UNSUPPORTED;
            } else {
                const uint64_t bad = v[1] & OPTI_REST_EVENT_MASK & ~mon->ignored_bits;
                if (bad != 0u) {
                    mon->ignored_bits |= bad;
                } else {
                    mon->disabled_weird = 1u;
                }
                mon->state = mon->disabled_weird ? (uint32_t)OPTI_POWER_UNSUPPORTED
                                                 : (uint32_t)OPTI_POWER_RESUMING;
            }
            mon->suspect_bits     = 0u;
            mon->suspect_info_bad = 0u;
            mon->false_alarm_count++;
            return mon->state;
        }
        return mon->state;
    }

    /* System flags back to normal */
    if (mon->state == (uint32_t)OPTI_POWER_SUSPENDING) {
        /* Lock 3: rapid <3s SUSPENDING->RESUMING flaps without SSTOP (e.g. FW 8.00 status noise) */
        if (mon->flap_count == 0u || now_ms < mon->flap_window_start_ms ||
            (now_ms - mon->flap_window_start_ms) > OPTI_REST_FLAP_WINDOW_MS) {
            mon->flap_window_start_ms = now_ms;
            mon->flap_count           = 1u;
        } else if (mon->flap_count < 255u) {
            mon->flap_count++;
        }
        if (mon->flap_count >= OPTI_REST_FLAP_LIMIT) {
            if (mon->suspect_info_bad) {
                mon->disabled_weird = 1u;
            } else if (mon->suspect_bits != 0u) {
                mon->ignored_bits |= mon->suspect_bits;
            } else {
                mon->disabled_weird = 1u;
            }
            mon->false_alarm_count++;
            mon->flap_count       = 0u;
            mon->suspect_bits     = 0u;
            mon->suspect_info_bad = 0u;
            mon->state            = mon->disabled_weird ? (uint32_t)OPTI_POWER_UNSUPPORTED
                                                        : (uint32_t)OPTI_POWER_RESUMING;
            return mon->state;
        }
        mon->suspect_bits     = 0u;
        mon->suspect_info_bad = 0u;
        mon->state            = (uint32_t)OPTI_POWER_RESUMING;
    } else if (mon->state == (uint32_t)OPTI_POWER_SUSPENDED) {
        mon->state = (uint32_t)OPTI_POWER_RESUMING;
    } else if (mon->state == (uint32_t)OPTI_POWER_RESUMING) {
        mon->state = (uint32_t)OPTI_POWER_RUNNING;
    } else {
        mon->state = (uint32_t)OPTI_POWER_RUNNING;
    }
    return mon->state;
}

int opti_rest_is_paused(const OptiRestMonitor *mon) {
    if (!mon) {
        return 0;
    }
    return (mon->state == (uint32_t)OPTI_POWER_SUSPENDING ||
            mon->state == (uint32_t)OPTI_POWER_SUSPENDED)
               ? 1
               : 0;
}

int opti_rest_allow_disk_io(const OptiRestMonitor *mon) {
    return opti_rest_is_paused(mon) ? 0 : 1;
}
