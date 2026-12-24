/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Internal interface for the Prism5 injectable in-process PS5 GPU module
 * (src/module/). Compiled into the embedded PIE/SCE PRX module with
 * OPTI_IN_MODULE=1 & OPTI_HAVE_PS5VK=1, and also host-testable under ASan/UBSan.
 */

#ifndef OPTI_MODULE_INTERNAL_H
#define OPTI_MODULE_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * PS5 Compute Wave-ID Fix & Emulated TLS Runtime Helpers (module_runtime.c)
 * ========================================================================= */
static inline const char *opti_low_dmem_reason(uint32_t flags, uint32_t mode) {
    if (flags & OPTI_BOOT_FLAG_DIET_BLOCKED_NODIET) return "early diet blocked by .nodiet";
    if (flags & OPTI_BOOT_FLAG_MEM_DIET) return "diet active, still low";
    if (mode == OPTI_MEM_DIET_OFF) return "diet OFF in settings";
    return "no active diet at startup";
}

static inline int opti_dmem_recovered(int known, uint64_t largest, uint64_t budget) {
    return known && largest > (UINT64_C(96) << 20) && budget > 0;
}

static inline int opti_swap_available(int captured, int changing, int unsupported) {
    return captured && !changing && !unsupported;
}

static inline int opti_wait_for_game_buffers(int wait_swap, uint32_t requested,
                                                 uint32_t active, int captured) {
    return wait_swap && requested != OPTI_FG_OFF && active == OPTI_FG_OFF && !captured;
}

/* Filter only the module-local copy. Keep the saved post-FX choices
 * for other upscalers and games. */
static inline void opti_apply_local_compat(uint32_t flags, OptiConfig *cfg) {
    if (flags & OPTI_BOOT_FLAG_NATIVE_REFRESH) cfg->force_120hz = 0;
    if ((flags & OPTI_BOOT_FLAG_NATIVE_PSSR) && cfg->upscaler == OPTI_UPSCALER_PSSR) {
        cfg->rcas_enabled = 0;
        cfg->color_grade_enabled = 0;
        cfg->split_compare_pct = 0;
    }
}

static inline int opti_prime_fg_first(uint32_t flags, const OptiConfig *cfg,
        uint32_t active_up, uint64_t hooks, uint64_t presented) {
    return (flags & OPTI_BOOT_FLAG_FG_FIRST) && cfg->upscaler == OPTI_UPSCALER_FSR31 &&
        cfg->fg_mode == OPTI_FG_FSR3 && cfg->fg_multiplier == OPTI_FG_MULT_X2 &&
        active_up == OPTI_UPSCALER_OFF && hooks < 900u && !presented;
}

/* Only use fresh, distinct native flip samples. Never throttle a 120 Hz
 * display or infer a 60 FPS game from a menu after the cadence drops. */
typedef struct OptiNativeCadence {
    uint64_t last_sample;
    unsigned high, low;
    int hold;
} OptiNativeCadence;

static inline int opti_native_cadence_hold(OptiNativeCadence *c, int eligible,
                                            uint64_t sample, uint32_t mfps) {
    if (!eligible || !sample || sample < c->last_sample) {
        *c = (OptiNativeCadence){0};
        return 0;
    }
    if (sample == c->last_sample) return c->hold;
    if (c->last_sample && sample - c->last_sample > UINT64_C(500000000)) {
        *c = (OptiNativeCadence){0};
    }
    c->last_sample = sample;
    c->high = (mfps >= 57000u && mfps <= 63000u) ? c->high + 1u : 0u;
    c->low = (mfps < 48000u || mfps > 66000u) ? c->low + 1u : 0u;
    if (c->high >= 6u) c->hold = 1;
    if (c->low >= 6u) c->hold = 0;
    return c->hold;
}

/* Worker-only diagnostic history. Never part of the shared IPC layout. */
typedef struct OptiDisplayTrace {
    uint32_t previous;
    uint8_t count;
} OptiDisplayTrace;

int opti_display_trace_changed(OptiDisplayTrace *trace, const char *title, uint32_t model,
                               const OptiRuntimeTelemetry *tel, uint8_t append_state);

typedef struct OptiWaveFixStats {
    uint32_t flushes_seen;
    uint32_t pipelines_patched;
    uint32_t sites_patched;
    uint32_t sites_unmatched;
} OptiWaveFixStats;

/*
 * Patches libpsbc GFX10.3 wave-ID bitfield extract (s_bfe_u32 sN, sN, 0x50014)
 * to PS5 ordered wave-ID field (0x60006). Pure C11, host unit-testable.
 * Returns number of sites patched.
 */
uint32_t opti_module_patch_wave_id_words(uint32_t *words, size_t word_count);
void     opti_module_wavefix_stats(OptiWaveFixStats *out);

/* =========================================================================
 * In-Process GPU Module Lifecycle (module_main.c)
 * ========================================================================= */
int  opti_module_host_start(OptiModuleBootstrap *boot);
int  opti_module_host_tick(void);
void opti_module_host_stop(void);
int  opti_module_is_running(void);
void opti_module_host_advance_swap_warmup_ms(uint64_t delta_ms);
int  opti_module_eval_compile_heap_trim(uint32_t console_model,
                                        uint64_t total_free_bytes,
                                        int      free_probe_ok,
                                        uint32_t upscaler_type,
                                        int      live_ready,
                                        int      flip_pacer_init,
                                        uint32_t fg_mode,
                                        int      fg_oom_disabled,
                                        int      swap_fg_ready,
                                        int     *immediate_out,
                                        int     *idle_standby_out);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_MODULE_INTERNAL_H */
