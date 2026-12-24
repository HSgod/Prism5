/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean game-close detection & teardown state machine.
 * Inspired by LPZ-Framegen (Lilpez, GPL-3.0-or-later) & ps5-mvfg (Swordpdf):
 *  - Detects P_WEXIT / SZOMB / ESRCH (OPTI_PROC_EXITING / OPTI_PROC_GONE) and
 *    immediately stops touching game memory while cleanly draining local state.
 *  - Pauses GPU submission on OPTI_POWER_SUSPENDING / OPTI_POWER_SUSPENDED and
 *    resumes cleanly once the console wakes.
 *  - Enforces a quiet settle window after game exit so PS5 finishes tearing down
 *    the old process before the daemon re-arms for the next launch.
 */

#include "core_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define OPTI_DEFAULT_SETTLE_MS 3500u

static void set_state(OptiLifecycle *lc, uint32_t next, const char *reason) {
    if (!lc || lc->state == next) {
        return;
    }
    const uint32_t prev = lc->state;
    lc->state           = next;
    if (lc->hooks.on_state_change) {
        lc->hooks.on_state_change(lc->hooks.user, prev, next, reason ? reason : "");
    }
}

void opti_lifecycle_init(OptiLifecycle *lc, const OptiLifecycleHooks *hooks) {
    if (!lc) {
        return;
    }
    memset(lc, 0, sizeof(*lc));
    lc->state           = (uint32_t)OPTI_STATE_IDLE;
    lc->attached_pid    = -1;
    lc->settle_delay_ms = OPTI_DEFAULT_SETTLE_MS;
    if (hooks) {
        lc->hooks = *hooks;
    }
}

int opti_lifecycle_begin_attach(OptiLifecycle *lc,
                                int32_t        pid,
                                const char    *title_id,
                                uint64_t       now_ms) {
    if (!lc || pid <= 0 || !title_id || !title_id[0]) {
        return -1;
    }
    if (lc->state != (uint32_t)OPTI_STATE_IDLE &&
        lc->state != (uint32_t)OPTI_STATE_ERROR) {
        return -1;
    }
    lc->attached_pid      = pid;
    lc->attached_since_ms = now_ms;
    lc->gpu_paused        = 0u;
    lc->hooks_installed   = 0u;
    memset(lc->attached_title, 0, sizeof(lc->attached_title));
    strncpy(lc->attached_title, title_id, sizeof(lc->attached_title) - 1u);
    set_state(lc, (uint32_t)OPTI_STATE_ATTACHING, "game_detected");
    return 0;
}

void opti_lifecycle_mark_active(OptiLifecycle *lc) {
    if (!lc) {
        return;
    }
    lc->hooks_installed = 1u;
    lc->gpu_paused      = 0u;
    set_state(lc, (uint32_t)OPTI_STATE_ACTIVE, "hooks_active");
}

void opti_lifecycle_mark_error(OptiLifecycle *lc, const char *reason) {
    if (!lc) {
        return;
    }
    set_state(lc, (uint32_t)OPTI_STATE_ERROR, reason ? reason : "recoverable_fault");
}

void opti_lifecycle_force_detach(OptiLifecycle *lc, int target_exiting, uint64_t now_ms) {
    if (!lc) {
        return;
    }
    if (lc->state == (uint32_t)OPTI_STATE_IDLE) {
        return;
    }
    set_state(lc, (uint32_t)OPTI_STATE_DETACHING,
              target_exiting ? "game_closing" : "forced_detach");
    if (!lc->gpu_paused && lc->hooks.on_pause_gpu) {
        lc->hooks.on_pause_gpu(lc->hooks.user);
        lc->gpu_paused = 1u;
    }
    if (lc->hooks.on_drain_and_teardown) {
        lc->hooks.on_drain_and_teardown(lc->hooks.user, target_exiting ? 1 : 0);
    }
    lc->hooks_installed   = 0u;
    lc->gpu_paused        = 0u;
    lc->attached_pid      = -1;
    lc->attached_title[0] = '\0';
    lc->detached_at_ms    = now_ms;
    set_state(lc, (uint32_t)OPTI_STATE_IDLE, "detached_clean");
}

uint32_t opti_lifecycle_tick(OptiLifecycle   *lc,
                             OptiProcRunState proc_state,
                             uint32_t         rest_state,
                             uint64_t         now_ms) {
    if (!lc) {
        return (uint32_t)OPTI_STATE_IDLE;
    }

    if (lc->state == (uint32_t)OPTI_STATE_IDLE) {
        return lc->state;
    }

    /* Clean game-close detection: NEVER touch game memory once EXITING or GONE */
    if (proc_state == OPTI_PROC_GONE || proc_state == OPTI_PROC_EXITING) {
        opti_lifecycle_force_detach(lc, 1, now_ms);
        return lc->state;
    }

    /* Rest-mode suspend warning or SSTOP: pause GPU immediately before freeze */
    const int want_pause = (proc_state == OPTI_PROC_SUSPENDED) ||
                           (rest_state == (uint32_t)OPTI_POWER_SUSPENDING) ||
                           (rest_state == (uint32_t)OPTI_POWER_SUSPENDED);

    if (want_pause) {
        if (!lc->gpu_paused) {
            if (lc->hooks.on_pause_gpu) {
                lc->hooks.on_pause_gpu(lc->hooks.user);
            }
            lc->gpu_paused = 1u;
        }
        if (lc->state == (uint32_t)OPTI_STATE_ACTIVE ||
            lc->state == (uint32_t)OPTI_STATE_ATTACHING) {
            set_state(lc, (uint32_t)OPTI_STATE_PAUSED_REST, "rest_mode_pause");
        }
        return lc->state;
    }

    /* Resume cleanly when console and game are running again */
    if (lc->state == (uint32_t)OPTI_STATE_PAUSED_REST &&
        proc_state == OPTI_PROC_RUNNING &&
        (rest_state == (uint32_t)OPTI_POWER_RUNNING ||
         rest_state == (uint32_t)OPTI_POWER_RESUMING ||
         rest_state == (uint32_t)OPTI_POWER_UNSUPPORTED)) {
        if (lc->gpu_paused) {
            if (lc->hooks.on_resume_gpu) {
                lc->hooks.on_resume_gpu(lc->hooks.user);
            }
            lc->gpu_paused = 0u;
        }
        set_state(lc,
                  lc->hooks_installed ? (uint32_t)OPTI_STATE_ACTIVE
                                      : (uint32_t)OPTI_STATE_ATTACHING,
                  "rest_mode_resumed");
    }

    return lc->state;
}

int opti_lifecycle_can_rearm(const OptiLifecycle *lc, uint64_t now_ms) {
    if (!lc || lc->state != (uint32_t)OPTI_STATE_IDLE) {
        return 0;
    }
    if (lc->detached_at_ms == 0u) {
        return 1;
    }
    if (now_ms < lc->detached_at_ms) {
        return 1;
    }
    return (now_ms - lc->detached_at_ms) >= (uint64_t)lc->settle_delay_ms ? 1 : 0;
}
