/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit tests for the injectable in-process GPU module (src/module/):
 *   - OptiModuleBootstrap magic/version/size validation
 *   - PS5 RDNA2 compute wave-ID instruction patcher (0x50014 -> 0x60006)
 *   - Full host in-process module start -> tick -> telemetry readiness -> stop
 *     lifecycle under ASan/UBSan
 */

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#include "adapters/adapter_api.h"
#include "core/core_internal.h"
#include "gpu/flip_pacer.h"
#include "gpu/gpu_internal.h"
#include "gpu/vk_context.h"
#include "ps5vk/ps5vk_opti.h"
#include "module/module_heap.h"
#include "module/module_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static OPTI_TEST_NOINLINE void test_bootstrap_validation(void) {
    static OptiModuleBootstrap boot;
    opti_bootstrap_init(&boot);
    assert(opti_bootstrap_is_valid(&boot) == 1);
    assert(boot.magic == OPTI_BOOTSTRAP_MAGIC);
    assert(boot.version == OPTI_BOOTSTRAP_VERSION);
    assert(boot.struct_size == (uint32_t)sizeof(OptiModuleBootstrap));

    boot.magic ^= 1u;
    assert(opti_bootstrap_is_valid(&boot) == 0);
    boot.magic = OPTI_BOOTSTRAP_MAGIC;
    boot.version = 999u;
    assert(opti_bootstrap_is_valid(&boot) == 0);
}

static OPTI_TEST_NOINLINE void test_wave_id_patcher(void) {
    /* Synthetic GFX10.3 compute shader machine code containing two s_bfe_u32 0x50014 sites */
    uint32_t code[16] = {
        0xBF800000u, /* s_nop 0 */
        0x9380FF05u, /* s_bfe_u32 s0, s5, literal */
        0x00050014u, /* literal: bits 20..24 (GFX10.3 -> must patch to 0x00060006) */
        0xBF800000u,
        0x9385FF0Au, /* s_bfe_u32 s5, s10, literal */
        0x00050014u, /* literal: must patch to 0x00060006 */
        0x12345678u, /* unrelated instruction */
        0x00050014u, /* unrelated constant (preceding word is NOT s_bfe_u32) -> must NOT patch */
        0xBF810000u, /* s_endpgm */
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    };

    uint32_t patched = opti_module_patch_wave_id_words(code, 16u);
    assert(patched == 2u);
    assert(code[2] == 0x00060006u);
    assert(code[5] == 0x00060006u);
    assert(code[7] == 0x00050014u); /* untouched */

    /* Re-running is idempotent */
    assert(opti_module_patch_wave_id_words(code, 16u) == 0u);
}

static OPTI_TEST_NOINLINE void test_host_module_lifecycle_and_readiness(void) {
    OptiSharedState *shm = opti_core_ipc_create();
    assert(shm != NULL);

    static OptiProfile prof;
    assert(opti_profile_resolve_for_title("PPSA07783", NULL, &prof) == 0);
    assert(prof.is_wildcard == 1u);

    static OptiModuleBootstrap boot;
    opti_bootstrap_init(&boot);
    boot.shared_state_va   = (uint64_t)(uintptr_t)shm;
    boot.shared_state_size = (uint32_t)sizeof(OptiSharedState);
    boot.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    boot.dmem_total_bytes  = UINT64_C(13654) << 20;
    boot.dmem_budget_bytes = UINT64_C(2048) << 20;
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA07783");
    boot.active_profile = prof;

    assert(opti_module_host_start(&boot) == 0);
    assert(opti_module_is_running() == 1);

    /* Tick once with FSR 3.1 active */
    assert(opti_module_host_tick() == 0);
    OptiRuntimeTelemetry tel;
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.module_injected == 1u);
    assert(tel.dmem_free_known == 1u);
    assert(tel.inject_error == 0);
    assert(strcmp(tel.inject_detail, "in-process GPU module active") == 0);

    /* Switch upscaler to OFF via IPC (Safe Reset scenario) and tick again:
     * module stays alive and cleans up without crashing or deadlock. */
    OptiConfig cfg;
    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;
    opti_ipc_write_config(shm, &cfg);
    assert(opti_module_host_tick() == 0);

    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.module_injected == 1u);
    assert(tel.active_upscaler == (uint32_t)OPTI_UPSCALER_OFF);

    opti_module_host_stop();
    assert(opti_module_is_running() == 0);

    opti_core_ipc_destroy(shm);
}

/* Mock pre-resolved sceKernelAvailableDirectMemorySize & delayed-attach adapter */
static int g_mock_avail_calls = 0;
static int32_t mock_sce_avail_direct(int64_t  start,
                                     int64_t  end,
                                     size_t   align,
                                     int64_t *phys_out,
                                     size_t  *size_out) {
    (void)end;
    (void)align;
    g_mock_avail_calls++;
    if (start > 0 || !phys_out || !size_out) {
        return -1;
    }
    *phys_out = (int64_t)(UINT64_C(1) << 30);
    *size_out = (size_t)(UINT64_C(768) << 20);
    return 0;
}

static int      g_delayed_game_ready    = 0;
static int      g_delayed_installs      = 0;
static uint64_t g_delayed_multi_acb_got = 0u;

static int delayed_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    (void)ctx;
    if (confidence_out) {
        *confidence_out = 95;
    }
    return 0;
}

static int delayed_install(OptiAdapterContext *ctx) {
    if (!g_delayed_game_ready) {
        return -1; /* Game hasn't constructed its upscaler yet during splash screen */
    }
    g_delayed_multi_acb_got = ctx ? ctx->agc_submit_multi_acb_got_va : 0u;
    g_delayed_installs++;
    return 0;
}

static void delayed_uninstall(OptiAdapterContext *ctx) {
    (void)ctx;
}

static const OptiAdapter g_mock_delayed_adapter = {
    OPTI_ADAPTER_PROFILE,
    "delayed_profile",
    100,
    delayed_detect,
    delayed_install,
    delayed_uninstall,
    NULL,
    NULL,
    NULL,
    NULL
};

static OPTI_TEST_NOINLINE void test_gy_recovered_identity_without_gy12_stays_fail_closed(void) {
    OptiSharedState            *shm = opti_core_ipc_create();
    static OptiModuleBootstrap  boot;
    OptiRuntimeTelemetry        tel;
    OptiConfig                  cfg;
    char                        lines[32][OPTI_LOG_LINE_LEN];
    size_t                      nlog;
    size_t                      li;
    int                         found_log = 0;

    assert(shm != NULL);
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.force_120hz   = 1u;
    opti_ipc_write_config(shm, &cfg);

    /* GY fail->recovery supplies exact 02.002.000 identity to the module but
     * startup never applied GY25/GY06, so GY12_ACTIVE is absent. The module
     * must force OFF/OFF/120Hz-off and skip pacer/adapters instead of
     * enabling Yotei hooks without the verified cut. */
    opti_bootstrap_init(&boot);
    boot.shared_state_va   = (uint64_t)(uintptr_t)shm;
    boot.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    boot.dmem_total_bytes  = UINT64_C(12400) << 20;
    boot.dmem_budget_bytes = UINT64_C(2048) << 20;
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA26344");
    snprintf(boot.game_version, sizeof(boot.game_version), "02.002.000");
    snprintf(boot.param_version, sizeof(boot.param_version), "02.002.000");
    opti_profile_init(&boot.active_profile);
    assert(opti_module_host_start(&boot) == 0);
    assert(opti_module_host_tick() == 0);

    nlog = opti_ipc_log_copy_recent(shm, lines, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(lines[li],
                   "Yotei: memory cut not active; Vulkan/pacer/adapters skipped") != NULL) {
            found_log = 1;
            break;
        }
    }
    assert(found_log == 1);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.module_injected == 1u);
    assert(tel.active_upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(tel.active_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(tel.flip_pacer_active == 0u);
    assert(tel.fg_buffers_registered == 0u);
    opti_module_host_stop();
    opti_core_ipc_destroy(shm);
}

static OPTI_TEST_NOINLINE void test_delayed_adapter_retry_and_preresolved_dmem(void) {
    OptiSharedState            *shm = opti_core_ipc_create();
    static OptiModuleBootstrap  boot;
    OptiRuntimeTelemetry tel;
    struct timespec      ts = { 0, 520000000L }; /* 520 ms > 500 ms retry window */

    assert(shm != NULL);
    g_mock_avail_calls      = 0;
    g_delayed_game_ready    = 0;
    g_delayed_installs      = 0;
    g_delayed_multi_acb_got = 0u;

    /* Register ONLY the delayed adapter so initial install fails cleanly */
    opti_adapter_reset_registry();
    assert(opti_adapter_register(&g_mock_delayed_adapter) == 0);

    opti_bootstrap_init(&boot);
    boot.shared_state_va             = (uint64_t)(uintptr_t)shm;
    boot.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    boot.dmem_total_bytes            = UINT64_C(12438) << 20;
    boot.dmem_budget_bytes           = 0u; /* Must pick up real in-game budget from fn_avail_direct! */
    boot.fn_avail_direct             = (uint64_t)(uintptr_t)mock_sce_avail_direct;
    boot.agc_submit_multi_acb_got_va = UINT64_C(0xBD83B88);
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA38500");
    opti_profile_init(&boot.active_profile);

    assert(opti_module_host_start(&boot) == 0);
    assert(g_mock_avail_calls > 0);
    assert(g_delayed_installs == 0);

    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.dmem_free_known == 1u);
    assert(tel.dmem_free_bytes == (UINT64_C(768) << 20));

    /* Game finishes loading and constructs upscaler -> immediate tick is rate-limited */
    g_delayed_game_ready = 1;
    assert(opti_module_host_tick() == 0);
    assert(g_delayed_installs == 0);

    /* After 500 ms retry interval, module attaches the delayed adapter cleanly */
    (void)nanosleep(&ts, NULL);
    assert(opti_module_host_tick() == 0);
    assert(g_delayed_installs == 1);
    assert(g_delayed_multi_acb_got == UINT64_C(0xBD83B88));

    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.active_adapter == (uint32_t)OPTI_ADAPTER_PROFILE);
    assert(strcmp(tel.active_adapter_name, "delayed_profile") == 0);

    opti_module_host_stop();
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_core_ipc_destroy(shm);
}

/* =========================================================================
 * Stage 3 Hardware-Safe FG HDMI Flip Pacer & Module Integration Tests
 * ========================================================================= */
typedef struct MockVoEnv {
    uint64_t now_ns;
    uint32_t gpu_label;
    uint32_t orig_calls;
    uint32_t release_mem_calls;
    uint32_t submit_calls;
    uint32_t wait_vblank_calls;
    int32_t  last_flip_rate;
    uint32_t set_flip_rate_calls;
    int32_t  pending_flips;
    int32_t  current_buf;
    int32_t  busy_buf_once;
    uint32_t queue_full_budget;
    uint32_t vblank_step_ns;
    int      fail_flush_once;
    OptiFlipPacer *pause_on_sleep;
    int32_t  submitted_bufs[32];
    int32_t  submitted_modes[32];
    int64_t  submitted_args[32];
    uint64_t submitted_ts[32];
    uint32_t submitted_count;
    uint32_t fake_pkt_word;
} MockVoEnv;

static MockVoEnv g_mock_vo;

static uint32_t *mock_vo_agc_cb_nop(void *dcb, uint32_t dwords) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    uint32_t      *p;
    if (!cb || !cb->up || !cb->down || (size_t)(cb->down - cb->up) < (size_t)dwords) {
        return NULL;
    }
    p       = cb->up;
    cb->up += dwords;
    return p;
}

static uint64_t mock_orig_agc_set_flip(void    *dcb,
                                       int32_t  handle,
                                       int32_t  buf_idx,
                                       int32_t  flip_mode,
                                       int64_t  flip_arg,
                                       uint64_t r9) {
    (void)dcb; (void)handle; (void)buf_idx; (void)flip_mode; (void)flip_arg; (void)r9;
    g_mock_vo.orig_calls++;
    return (uint64_t)(uintptr_t)&g_mock_vo.fake_pkt_word;
}

static uint32_t *mock_agc_release_mem(void *dcb, uint8_t event, int16_t ctrl, uint64_t a,
                                      int8_t b, void *c, uint32_t d, uint64_t e,
                                      uint16_t f, uint16_t g, int8_t h, int32_t i) {
    (void)dcb; (void)ctrl; (void)a; (void)b; (void)d; (void)f; (void)g; (void)h; (void)i;
    g_mock_vo.release_mem_calls++;
    if (event == 45u && g_mock_vo.fail_flush_once) {
        g_mock_vo.fail_flush_once = 0;
        return NULL;
    }
    if (event == 40u && c != NULL) {
        /* Simulate GPU retiring the bottom-of-pipe label cleanly */
        *(volatile uint32_t *)c = (uint32_t)e;
    }
    return &g_mock_vo.fake_pkt_word;
}

static int32_t mock_vo_submit_flip(int32_t handle, int32_t buf_idx, int32_t mode, int64_t arg) {
    (void)handle;
    g_mock_vo.submit_calls++;
    if (g_mock_vo.queue_full_budget > 0u) {
        g_mock_vo.queue_full_budget--;
        return OPTI_VO_FLIP_QUEUE_FULL;
    }
    if (g_mock_vo.submitted_count < 32u) {
        const uint32_t idx = g_mock_vo.submitted_count++;
        g_mock_vo.submitted_bufs[idx]  = buf_idx;
        g_mock_vo.submitted_modes[idx] = mode;
        g_mock_vo.submitted_args[idx]  = arg;
        g_mock_vo.submitted_ts[idx]    = g_mock_vo.now_ns;
    }
    return 0;
}

static int32_t mock_vo_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_mock_vo.pending_flips) << 32;
    if (g_mock_vo.busy_buf_once >= 0) {
        st[7] = (uint64_t)(uint32_t)g_mock_vo.busy_buf_once;
    } else {
        st[7] = (uint64_t)(uint32_t)g_mock_vo.current_buf;
    }
    if (g_mock_vo.pending_flips > 0) {
        g_mock_vo.pending_flips--;
    }
    return 0;
}

static int32_t mock_vo_wait_vblank(int32_t handle) {
    (void)handle;
    g_mock_vo.wait_vblank_calls++;
    g_mock_vo.busy_buf_once = -1; /* Vblank retires on-screen busy buffer cleanly */
    g_mock_vo.now_ns += (g_mock_vo.vblank_step_ns > 0u) ? (uint64_t)g_mock_vo.vblank_step_ns
                                                        : UINT64_C(16683333);
    return 0;
}

static int32_t mock_vo_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle;
    g_mock_vo.last_flip_rate = rate;
    g_mock_vo.set_flip_rate_calls++;
    return 0;
}

static uint64_t mock_vo_now_ns(void *ctx) {
    (void)ctx;
    g_mock_vo.now_ns += UINT64_C(100000);
    return g_mock_vo.now_ns;
}

static void mock_vo_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_mock_vo.now_ns += (uint64_t)us * UINT64_C(1000);
    if (g_mock_vo.pause_on_sleep) {
        OptiFlipPacer *tp = g_mock_vo.pause_on_sleep;
        g_mock_vo.pause_on_sleep = NULL;
        opti_flip_pacer_pause(tp);
    }
}

static OPTI_TEST_NOINLINE void test_flip_pacer_state_machine_and_safety(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    uint64_t            mock_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint32_t            fake_dcb[16];
    int32_t             gen_bufs[2] = { 8, 9 };
    OptiAgcSetFlipFn    got_fn;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    g_mock_vo.now_ns         = UINT64_C(1000000000);
    g_mock_vo.last_flip_rate = 1;
    g_mock_vo.busy_buf_once  = -1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va     = (uint64_t)(uintptr_t)&mock_got;
    cfg.orig_flip_va    = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    cfg.gpu_label_va    = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
    cfg.flip_is_agc_dcb = 1u;
    cfg.spawn_thread    = 0u; /* deterministic synchronous worker stepping */

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem    = mock_agc_release_mem;
    ops.vo_submit_flip     = mock_vo_submit_flip;
    ops.vo_get_flip_status = mock_vo_get_flip_status;
    ops.vo_wait_vblank     = mock_vo_wait_vblank;
    ops.vo_set_flip_rate   = mock_vo_set_flip_rate;
    ops.now_ns             = mock_vo_now_ns;
    ops.sleep_us           = mock_vo_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.hook_installed == 1u);
    assert(mock_got != cfg.orig_flip_va); /* GOT slot hooked */
    assert(opti_flip_pacer_is_active(&pacer) == 0);

    /* 1. FG OFF: transparent passthrough through GOT hook straight to orig_flip */
    got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
    assert(got_fn(fake_dcb, 5, 0, 1, 100, 0) != 0u);
    assert(g_mock_vo.orig_calls == 1u);
    assert(g_mock_vo.submit_calls == 0u);

    /* 2. Enable FG x2 + register gen buffers -> Frame 1 real-only, Frame 2 gen+real + queue-full retry */
    opti_flip_pacer_set_gen_buffers(&pacer, gen_bufs, 2u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    assert(opti_flip_pacer_is_active(&pacer) == 1);

    /* Frame 1: real-only safe handoff */
    assert(got_fn(fake_dcb, 5, 0, 1, 101, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo.submitted_count == 1u);
    assert(g_mock_vo.submitted_bufs[0] == 0); /* real game buf 0 */

    /* Frame 2: trigger back-pressure (pending=3) and VO_FLIP_QUEUE_FULL retry (2 fulls) */
    g_mock_vo.pending_flips     = 3;
    g_mock_vo.queue_full_budget = 2u;
    assert(got_fn(fake_dcb, 5, 1, 1, 102, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.fg_flips_presented == 1u);
    assert(st.real_flips_presented == 2u);
    assert(st.queue_full_retries == 2u);
    assert(st.backpressure_waits >= 1u);
    assert(g_mock_vo.last_flip_rate == 0); /* unlocked to 60 Hz for FG */
    assert(g_mock_vo.submitted_bufs[1] == 8); /* gen buf 8 first */
    assert(g_mock_vo.submitted_bufs[2] == 1); /* real game buf 1 second */
    /* Non-HFW titles must not maintain HFW10 queue/pair tracking. */
    assert(pacer.cfg.hfw_base == 0u);
    assert(pacer.hfw10.subm == 0u && pacer.hfw10.paired_seq == 0u);
    assert(pacer.hfw10.first[1] == 0u && pacer.hfw10.first[2] == 0u);

    /* 3. Rest Mode pause MUST restore flip rate to 1 and pass through immediately */
    opti_flip_pacer_pause(&pacer);
    assert(opti_flip_pacer_is_active(&pacer) == 0);
    assert(g_mock_vo.last_flip_rate == 1);
    assert(got_fn(fake_dcb, 5, 0, 1, 103, 0) != 0u);
    assert(g_mock_vo.orig_calls == 2u);

    /* 3b. Color flush (event 45) returning NULL MUST fall straight back to orig_flip */
    opti_flip_pacer_resume(&pacer);
    g_mock_vo.fail_flush_once = 1;
    {
        const uint32_t rm_before   = g_mock_vo.release_mem_calls;
        const uint32_t orig_before = g_mock_vo.orig_calls;
        assert(got_fn(fake_dcb, 5, 0, 1, 1031, 0) != 0u);
        assert(g_mock_vo.release_mem_calls == rm_before + 1u); /* did NOT emit event 40 after NULL flush */
        assert(g_mock_vo.orig_calls == orig_before + 1u);
    }

    /* 3c. Rest Mode pause arriving DURING back-pressure sleep MUST fall back to orig_flip */
    g_mock_vo.pending_flips  = 3;
    g_mock_vo.pause_on_sleep = &pacer;
    {
        const uint32_t orig_before = g_mock_vo.orig_calls;
        assert(got_fn(fake_dcb, 5, 1, 1, 1032, 0) != 0u);
        assert(g_mock_vo.orig_calls == orig_before + 1u);
        assert(opti_flip_pacer_is_active(&pacer) == 0);
    }

    /* 4. Resume + worker lag safety valve (>= 6 frames behind -> auto-pause + passthrough;
     *    3..5 queued frames stay active for graceful worker catch-up!) */
    opti_flip_pacer_resume(&pacer);
    assert(opti_flip_pacer_is_active(&pacer) == 1);
    assert(got_fn(fake_dcb, 5, 0, 1, 104, 0) != 0u); /* pub - done = 1 */
    assert(got_fn(fake_dcb, 5, 1, 1, 105, 0) != 0u); /* pub - done = 2 */
    assert(got_fn(fake_dcb, 5, 0, 1, 106, 0) != 0u); /* pub - done = 3 (graceful catch-up) */
    assert(got_fn(fake_dcb, 5, 1, 1, 107, 0) != 0u); /* pub - done = 4 (graceful catch-up) */
    assert(got_fn(fake_dcb, 5, 0, 1, 108, 0) != 0u); /* pub - done = 5 (graceful catch-up) */
    assert(got_fn(fake_dcb, 5, 1, 1, 109, 0) != 0u); /* pub - done = 6 (still enqueued cleanly) */
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.lag_auto_pauses == 0u);
    {
        const uint32_t orig_before = g_mock_vo.orig_calls;
        assert(got_fn(fake_dcb, 5, 0, 1, 110, 0) != 0u); /* >= 6 behind -> lag auto-pause -> orig_flip */
        opti_flip_pacer_get_stats(&pacer, &st);
        assert(st.lag_auto_pauses == 1u);
        assert(g_mock_vo.orig_calls == orig_before + 1u);
    }

    /* 5. Shutdown MUST restore original GOT slot & drain queued real flips */
    opti_flip_pacer_shutdown(&pacer);
    assert(mock_got == cfg.orig_flip_va);
    assert(pacer.hook_installed == 0u);
}

static OPTI_TEST_NOINLINE void test_module_flip_pacer_telemetry_and_rest_mode(void) {
    OptiSharedState            *shm = opti_core_ipc_create();
    static OptiModuleBootstrap  boot;
    OptiRuntimeTelemetry tel;
    OptiConfig           cfg;
    uint64_t             mock_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;

    assert(shm != NULL);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    opti_bootstrap_init(&boot);
    boot.shared_state_va   = (uint64_t)(uintptr_t)shm;
    boot.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    boot.dmem_total_bytes  = UINT64_C(13654) << 20;
    boot.dmem_budget_bytes = UINT64_C(2048) << 20;
    boot.flip_got_va       = (uint64_t)(uintptr_t)&mock_got;
    boot.orig_flip_va      = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    boot.flip_is_agc_dcb   = 1u;
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA38500");
    opti_profile_init(&boot.active_profile);

    assert(opti_module_host_start(&boot) == 0);
    assert(mock_got != boot.orig_flip_va);

    /* Default FG is OFF -> flip_pacer_active == 0 */
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);

    /* Enable MOTION FG via IPC -> flip_pacer_active becomes 1, but uncaptured swapchain
     * MUST fail closed (capture_source == NONE, format_matched == 0, ZERO strobe!) */
    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode  = (uint32_t)OPTI_FG_MOTION;
    opti_ipc_write_config(shm, &cfg);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 1u);
    assert(tel.fg_buffers_registered == 0u);
    assert(tel.fg_capture_source == (uint8_t)OPTI_FG_CAPTURE_NONE);
    assert(tel.fg_format_matched == 0u);
    assert(strstr(tel.fg_pacer_detail, "swapchain") != NULL);

    /* Seed loader + adapter fields in OptiAutoDiag and verify module tick updates
     * ONLY module-owned DMEM/OF/degradation fields in-place without clobbering! */
    {
        static OptiAutoDiag seed_diag;
        static OptiAutoDiag got_diag;
        memset(&seed_diag, 0, sizeof(seed_diag));
        snprintf(seed_diag.param_json_name, sizeof(seed_diag.param_json_name), "Phantom Blade Zero");
        snprintf(seed_diag.detected_engine, sizeof(seed_diag.detected_engine), "UE5.4");
        seed_diag.dcb_submits_seen = 77u;
        seed_diag.hook_count       = 1u;
        seed_diag.dmem_total_mib   = 99999u;
        snprintf(seed_diag.dynsec_hooks[0].name, sizeof(seed_diag.dynsec_hooks[0].name), "sceAgcDriverSubmitDcb");
        opti_ipc_write_auto_diag(shm, &seed_diag);

        assert(opti_module_host_tick() == 0);
        memset(&got_diag, 0, sizeof(got_diag));
        assert(opti_ipc_read_auto_diag(shm, &got_diag) == 0);
        assert(strcmp(got_diag.param_json_name, "Phantom Blade Zero") == 0);
        assert(strcmp(got_diag.detected_engine, "UE5.4") == 0);
        assert(got_diag.dcb_submits_seen == 77u);
        assert(got_diag.hook_count == 1u);
        assert(strcmp(got_diag.dynsec_hooks[0].name, "sceAgcDriverSubmitDcb") == 0);
        assert(got_diag.dmem_total_mib > 0u && got_diag.dmem_total_mib != 99999u);
    }

    /* Simulate Rest Mode -> flip_pacer_active drops immediately to 0 */
    tel.rest_mode_state = (uint32_t)OPTI_POWER_SUSPENDING;
    opti_ipc_write_telemetry(shm, &tel);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);

    /* Stop module -> original flip GOT MUST be restored cleanly */
    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);
    opti_core_ipc_destroy(shm);
}

/* =========================================================================
 * Stage 4 Two-Tier VideoOut Scanout Registration & Safe Unregister Tests
 * ========================================================================= */
typedef struct MockScanoutEnv {
    /* Scanouts are opaque, but the submit path writes full command blocks. */
    uint8_t  mem[4][OPTI_FLIP_VO_SUBMIT_BYTES];
    uint32_t alloc_count;
    uint64_t last_alloc_bytes;
    uint32_t free_count;
    uint32_t reg_calls;
    uint32_t unreg_calls;
    int32_t  reg_rc;
    int32_t  unreg_rc;
    int32_t  is_pending_count;
    int32_t  last_reg_set;
    int32_t  last_reg_start;
    int32_t  last_reg_count;
    void    *last_reg_meta_ext0;
    uint32_t last_attr_w;
    uint32_t last_attr_h;
    uint64_t last_attr_fmt;
} MockScanoutEnv;

static MockScanoutEnv g_mock_sc;

static int32_t mock_sc_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align,
                                  int64_t *phys_out, void **va_out) {
    uint32_t s = g_mock_sc.alloc_count % 4u;
    (void)ctx; (void)align;
    g_mock_sc.alloc_count++;
    g_mock_sc.last_alloc_bytes = bytes;
    *phys_out = (int64_t)(0x40000000 + s * 0x2000000);
    *va_out   = g_mock_sc.mem[s];
    return 0;
}

static void mock_sc_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx; (void)phys; (void)va; (void)bytes;
    g_mock_sc.free_count++;
}

static void mock_sc_set_attr2(void *attr80, uint64_t fmt, uint32_t tile, uint32_t w, uint32_t h,
                              uint64_t opt, uint32_t dcc, uint64_t r4) {
    (void)tile; (void)opt; (void)dcc; (void)r4;
    g_mock_sc.last_attr_fmt = fmt;
    g_mock_sc.last_attr_w   = w;
    g_mock_sc.last_attr_h   = h;
    memcpy((uint8_t *)attr80 + 0x20u, &fmt, sizeof(fmt));
}

static int32_t mock_sc_reg_bufs2(int32_t handle, int32_t set, int32_t start, void *bufs,
                                 int32_t count, void *attr80, int32_t cat, void *opt) {
    (void)handle; (void)attr80; (void)cat; (void)opt;
    g_mock_sc.reg_calls++;
    g_mock_sc.last_reg_set   = set;
    g_mock_sc.last_reg_start = start;
    g_mock_sc.last_reg_count = count;
    if (bufs && count >= 1) {
        const OptiVideoOutBuffer *vb = (const OptiVideoOutBuffer *)bufs;
        if (count >= 3) {
            g_mock_sc.last_reg_meta_ext0 = vb[2].metadata;
        } else {
            g_mock_sc.last_reg_meta_ext0 = vb[0].metadata;
        }
    }
    if (set > 0 && g_mock_sc.reg_rc != 0) {
        return g_mock_sc.reg_rc;
    }
    return (set == 0 && g_mock_sc.reg_rc != 0 && count > 2) ? g_mock_sc.reg_rc : 0;
}

static int32_t mock_sc_get_res_status_4k(int32_t handle, void *status_out) {
    uint32_t *res = (uint32_t *)status_out;
    (void)handle;
    /* Fill full 48 bytes (12 dwords) to verify 64-byte stack buffer (no 16B stack overflow!) */
    memset(res, 0xA5, 48u);
    res[0] = 3840u;
    res[1] = 2160u;
    return 0;
}

static int32_t mock_sc_unreg_bufs(int32_t handle, int32_t set) {
    (void)handle; (void)set;
    g_mock_sc.unreg_calls++;
    return g_mock_sc.unreg_rc;
}

static int32_t mock_sc_is_pending(int32_t handle) {
    (void)handle;
    if (g_mock_sc.is_pending_count > 0) {
        g_mock_sc.is_pending_count--;
        return 1;
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_stage5_flip_pacer_swapchain_parity_and_anti_strobe(int failed_drain) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    OptiGfx10Desc       desc;
    OptiGfx10Desc       swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc       sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t             gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t             bidx = -1;
    uint32_t            sw = 0u, sh = 0u, sgen = 0u, scnt = 0u;
    int32_t             sstart = 0;
    uint8_t             shdr = 0u;
    uint64_t            mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t            mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    uint32_t            dcb_buf[512];
    OptiAgcCbHead       cb;
    OptiAgcSetFlipFn    got_fn;
    OptiVoRegisterBufs2Fn reg_fn;
    OptiVideoOutBuffer  game_bufs[2];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t            sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    uint8_t             fake_meta = 0x7Cu;
    void               *fg_state = NULL;
    OptiBackendInitParams fg_ip;
    OptiConfig          ocfg;
    OptiFrameInputs     fin;
    uint32_t            blk_words[OPTI_FLIP_FG_MAX_WORDS];
    uint32_t            blk_n;
    uint32_t            fence_f2 = 0u;
    uint32_t            fence_f4 = 0u;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_mock_vo.now_ns         = UINT64_C(1000000000);
    g_mock_vo.last_flip_rate = 1;
    g_mock_vo.busy_buf_once  = -1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va      = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    cfg.reg_bufs_got_va  = (uint64_t)(uintptr_t)&mock_reg_got;
    cfg.orig_reg_bufs_va = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    cfg.gpu_label_va     = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
    cfg.mem_budget_bytes = UINT64_C(256) << 20; /* Fits 6 x 32 MiB (4K) = 192 MiB */
    cfg.flip_is_agc_dcb  = 1u;

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = mock_agc_release_mem;
    ops.agc_cb_nop            = mock_vo_agc_cb_nop;
    ops.vo_submit_flip        = mock_vo_submit_flip;
    ops.vo_get_flip_status    = mock_vo_get_flip_status;
    ops.vo_wait_vblank        = mock_vo_wait_vblank;
    ops.vo_set_flip_rate      = mock_vo_set_flip_rate;
    ops.vo_set_buf_attr2      = mock_sc_set_attr2;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.vo_is_flip_pending    = mock_sc_is_pending;
    ops.vo_get_res_status     = mock_sc_get_res_status_4k;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;
    ops.now_ns                = mock_vo_now_ns;
    ops.sleep_us              = mock_vo_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_flip_got;
    reg_fn = (OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got;

    /* 1. MID-SESSION FAIL-CLOSED ANTI-STROBE: before RegisterBuffers2 fires, TAA2U hints
     *    2560x1440 -> MUST NOT allocate/register mismatched 1440p buffers or hijack flips! */
    cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[512]; cb.up = &dcb_buf[0]; cb.down = &dcb_buf[512];
    opti_flip_pacer_set_scanout_hint(&pacer, 2560u, 1440u, 0u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(g_mock_sc.alloc_count == 0u);
    assert(got_fn(&cb, 9, 0, 1, 1, 0) != 0u);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.buffers_registered == 0u);
    assert(st.swap_captured == 0u);
    assert(st.capture_source == (uint8_t)OPTI_FG_CAPTURE_NONE);
    assert(st.format_matched == 0u);
    assert(st.fg_flips_presented == 0u);
    assert(st.passthrough_flips == 1u);
    assert(strstr(st.detail, "swapchain") != NULL);

    /* 2. POST-TONEMAP SWAPCHAIN CAPTURE via RegisterBuffers2 (4K SDR, exact game attr80 + meta):
     *    MUST resolve 3840x2160 (NOT overridden by TAA2U 1440p hint!) and register set=3 start=14! */
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data     = (void *)(uintptr_t)0x300000000ULL;
    game_bufs[0].metadata = &fake_meta;
    game_bufs[1].data     = (void *)(uintptr_t)0x302000000ULL; /* 32 MiB stride */
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));

    assert(reg_fn(9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(g_mock_sc.alloc_count == OPTI_FLIP_SCANOUT_COUNT);
    assert(g_mock_sc.last_alloc_bytes == (UINT64_C(32) << 20)); /* 128x128 64KB_R_X tile aligned! */
    assert(g_mock_sc.last_reg_set == OPTI_FLIP_REG_SET_SEPARATE);
    assert(g_mock_sc.last_reg_start == 10); /* 6-buf separate set starts at [10..15] */
    assert(g_mock_sc.last_reg_meta_ext0 == &fake_meta);

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.buffers_registered == 1u);
    assert(st.reg_tier == 1u);
    assert(st.swap_captured == 1u);
    assert(st.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);
    assert(st.format_matched == 1u);
    assert(st.scanout_width == 3840u && st.scanout_height == 2160u);
    assert(st.scanout_hdr == 0u);
    assert(st.swap_buf_count == 2u);
    assert(strstr(st.detail, "swapchain") != NULL);
    assert(opti_flip_pacer_get_scanout_target(&pacer, 0u, &desc, &bidx, &sw, &sh, &shdr) == 1);
    assert(desc.valid == 1u && bidx == 10 && sw == 3840u && sh == 2160u && shdr == 0u);

    /* 3. Build post-tonemap swapchain FG blocks & verify PS5VK_PS5_RAW_VIEWS <= 4 peak + 0 leaked! */
    opti_fg_backend_register_builtins();
    opti_config_init_defaults(&ocfg);
    ocfg.fg_mode = (uint32_t)OPTI_FG_MOTION;
    memset(&fg_ip, 0, sizeof(fg_ip));
    fg_ip.output_width  = 3840u;
    fg_ip.output_height = 2160u;
    assert(g_opti_fg_motion.init(&fg_state, &fg_ip) == 0);
    opti_frame_inputs_init(&fin);
    fin.render_width  = 1920u; fin.render_height = 1080u;
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x5555u;
    fin.depth.valid          = 1u; fin.depth.words[0]          = 0x6666u;

    assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                              swap_descs, sc_descs, gen_bufs,
                                              &sw, &sh, &shdr) == 1);
    assert(scnt == 2u && sw == 3840u && sh == 2160u &&
           gen_bufs[0] == 10 && gen_bufs[1] == 11 && gen_bufs[2] == 12 &&
           gen_bufs[3] == 13 && gen_bufs[4] == 14 && gen_bufs[5] == 15);
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    {
        uint32_t c;
        for (c = 0u; c < scnt; ++c) {
            const uint32_t prev = (c + scnt - 1u) % scnt;
            blk_n = opti_gpu_fg_prepare_swapchain_block(fg_state, &fin, &ocfg, c,
                                                        &swap_descs[prev], &swap_descs[c],
                                                        &sc_descs[c & 1u], NULL,
                                                        sw, sh, shdr, 0u, c + 1u,
                                                        blk_words, OPTI_FLIP_FG_MAX_WORDS);
            assert(blk_n > 0u);
            opti_flip_pacer_set_swap_fg_slot(&pacer, c, (int32_t)prev,
                                             gen_bufs[c & 1u], -1, blk_words, blk_n);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_MOTION,
                                          (uint32_t)OPTI_FG_MULT_X2,
                                          opti_gpu_fg_compute_cfg_hash(&fin, &ocfg, shdr),
                                          &fin.motion_vectors, &fin.depth, 1u);
    assert(opti_gpu_fg_peak_raw_views(fg_state) <= 4u);
    assert(opti_gpu_fg_active_raw_views(fg_state) == 0u);

    /* 4. Frame 1 real-only handoff; Frame 2 flip-time inline FG + HSYNC->VSYNC clamp +
     *    per-buffer busy wait + fg_arg=flip_arg-1 + >= 14 ms vblank pacing gap! */
    cb.up = &dcb_buf[0];
    assert(got_fn(&cb, 9, 0, 2, 101, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo.submitted_count == 1u && g_mock_vo.submitted_bufs[0] == 0);

    cb.up = &dcb_buf[0];
    g_mock_vo.busy_buf_once = gen_bufs[1]; /* Simulate gen_buf[1] on-screen once -> must wait until idle! */
    assert(got_fn(&cb, 9, 1, 2 /* HSYNC */, 102, 0) != 0u);
    assert(cb.up > cb.bottom); /* Swapchain FG PM4 words landed inside flip DCB! */
    /* Verify prepended opening 17-word EOP+WAIT_REG_MEM64 barrier at offset 0 BEFORE Pass 1! */
    assert(pacer.swap_fg_barrier_count[1][0] >= 2u);
    assert(pacer.swap_fg_barrier_offs[1][0][0] == 0u);
    assert(dcb_buf[0] == OPTI_PS5VK_RELEASE_MEM_HDR);
    assert(dcb_buf[1] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD);
    assert(dcb_buf[8] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
    assert(pacer.last_fg_gpu_label > 0u);
    fence_f2 = dcb_buf[5]; /* Opening barrier fence value stamped for Frame 2 */
    assert(fence_f2 > 0u && dcb_buf[12] == fence_f2);
    assert(dcb_buf[pacer.swap_fg_barrier_offs[1][0][1] + 5u] > fence_f2);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo.submitted_count == 3u);
    assert(g_mock_vo.submitted_bufs[1] == gen_bufs[1] && g_mock_vo.submitted_bufs[2] == 1);
    assert(g_mock_vo.submitted_modes[1] == 1 && g_mock_vo.submitted_modes[2] == 1); /* HSYNC -> VSYNC */
    assert(g_mock_vo.submitted_args[1] == 101 && g_mock_vo.submitted_args[2] == 102); /* fg_arg = arg-1 */
    /* VSYNC flips submit back-to-back into VideoOut hardware VSYNC FIFO (zero 15.5 ms sleep!) */
    assert(g_mock_vo.submitted_ts[2] - g_mock_vo.submitted_ts[1] < UINT64_C(1000000));

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.flip_fg_injected == 1u);
    assert(st.flip_mode_clamps == 1u);
    assert(st.busy_buf_waits >= 1u);
    assert(st.pace_sleeps == 0u);

    /* 5. Frame 3: camera cut -> MUST hold real-only (zero stale strobe!) */
    cb.up = &dcb_buf[0];
    opti_flip_pacer_notify_camera_cut(&pacer);
    assert(got_fn(&cb, 9, 0, 1, 103, 0) != 0u);
    assert(cb.up == cb.bottom); /* No FG inline block injected on camera cut */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo.submitted_count == 4u && g_mock_vo.submitted_bufs[3] == 0);

    /* 6. Frame 4: reuse cached swapchain FG block -> opening & internal barriers MUST strictly advance! */
    cb.up = &dcb_buf[0];
    assert(got_fn(&cb, 9, 1, 1, 104, 0) != 0u);
    fence_f4 = dcb_buf[5];
    assert(fence_f4 > fence_f2); /* Strictly monotonic -> ZERO stale WAIT_REG_MEM64! */
    assert(dcb_buf[pacer.swap_fg_barrier_offs[1][1][1] + 5u] > fence_f4);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

#ifndef OPTI_HAVE_PS5VK
    /* Real registration must survive a failed device wait even after the
     * independent display label has retired. Exercise FG off and pause. */
    {
        static OptiGpuPipeline pipe;
        static OptiVkContext vk;
        assert(opti_gpu_pipeline_init(&pipe, OPTI_CONSOLE_BASE) == 0);
        pipe.vk_ctx = &vk;
        vk.ready = 1u;
        vk.host_wait_idle_result = -4;
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);
        opti_gpu_pipeline_suspend_scanout(&pipe, 0);
        assert(pacer.buffers_registered && !g_mock_sc.unreg_calls && !g_mock_sc.free_count);
        opti_gpu_pipeline_suspend_scanout(&pipe, 1);
        assert(pipe.paused && pacer.buffers_registered && !g_mock_sc.unreg_calls && !g_mock_sc.free_count);
        vk.host_wait_idle_result = 0;
        pipe.wukong_base = 1u;
        {
            static OptiGpuPipeline wk;
            wk.wukong_base = 1;
            wk.upscaler_type = OPTI_UPSCALER_FSR31;
            wk.fg_mode = OPTI_FG_FSR3;
            wk.fg_multiplier = OPTI_FG_MULT_X2;
            wk.fg_out_w = 3840;
            wk.fg_out_h = 2160;
            assert(opti_can_keep_swap_fg(&wk, wk.upscaler_type, wk.fg_mode, 2, 3840, 2160));
            assert(!opti_can_keep_swap_fg(&wk, wk.upscaler_type, wk.fg_mode, 2, 1920, 1080));
            assert(!opti_can_keep_swap_fg(&wk, wk.upscaler_type, OPTI_FG_OFF, 2, 3840, 2160));
            assert(!opti_can_keep_swap_fg(&wk, wk.upscaler_type, wk.fg_mode, 3, 3840, 2160));
            wk.wukong_base = 0;
            assert(!opti_can_keep_swap_fg(&wk, wk.upscaler_type, wk.fg_mode, 2, 3840, 2160));
        }
        pipe.gpu_drain_timeout_ms = 2u;
        pipe.last_submitted_tail_fence = 1u;
        pipe.gpu_tail_fence_mem = 0u;
        opti_gpu_pipeline_suspend_scanout(&pipe, 0);
        assert(pacer.buffers_registered && !g_mock_sc.unreg_calls && !g_mock_sc.free_count);
        pipe.gpu_tail_fence_mem = 1u;
        opti_gpu_pipeline_suspend_scanout(&pipe, 0);
        assert(!pacer.buffers_registered && g_mock_sc.unreg_calls == 1u);
        assert(g_mock_sc.free_count == OPTI_FLIP_SCANOUT_COUNT);
        assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
        assert(pacer.buffers_registered);
        g_mock_sc.unreg_calls = 0u;
        g_mock_sc.free_count = 0u;
        opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
        assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    }
#endif

    /* 7. Unregister under OPTI_VIDEO_OUT_BUSY must drain pending flips & NEVER munmap while held */
    g_mock_sc.is_pending_count = 3;
    g_mock_sc.unreg_rc         = OPTI_VIDEO_OUT_BUSY;
    opti_flip_pacer_unregister_buffers(&pacer, 0);
    assert(g_mock_sc.is_pending_count == 0);
    assert(g_mock_sc.unreg_calls == 1u);
    assert(g_mock_sc.free_count == 0u); /* tolerated BUSY without premature munmap */

    /* Re-register via saved game_attr80 (zero relaunch!) & verify clean unreg DOES release DMEM */
    g_mock_sc.unreg_rc = 0;
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    opti_flip_pacer_unregister_buffers(&pacer, 0);
    assert(g_mock_sc.unreg_calls == 2u);
    assert(g_mock_sc.free_count == OPTI_FLIP_SCANOUT_COUNT);

    /* Re-register and simulate OPTI_VIDEO_OUT_BUSY on FINAL shutdown -> MUST NOT munmap! */
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    if (failed_drain) {
        g_mock_sc.unreg_rc = 0;
        opti_flip_pacer_shutdown_after_drain(&pacer, 0);
        assert(g_mock_sc.unreg_calls == 2u);
    } else {
        g_mock_sc.unreg_rc = OPTI_VIDEO_OUT_BUSY;
        opti_flip_pacer_shutdown(&pacer);
        assert(g_mock_sc.unreg_calls == 3u);
    }
    assert(g_mock_sc.free_count == OPTI_FLIP_SCANOUT_COUNT);
    assert(pacer.scanout_alloc_count == 0u);
    assert(mock_flip_got == cfg.orig_flip_va);
    assert(mock_reg_got == cfg.orig_reg_bufs_va);
    g_opti_fg_motion.shutdown(fg_state);
}

static OPTI_TEST_NOINLINE void test_stage4_flip_pacer_tier_b_ridealong(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    uint64_t            mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t            mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    OptiVoRegisterBufs2Fn reg_fn;
    OptiVideoOutBuffer  game_bufs[2];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t            hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint8_t             fake_meta = 0x5Au;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_mock_vo.busy_buf_once = -1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va      = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    cfg.reg_bufs_got_va  = (uint64_t)(uintptr_t)&mock_reg_got;
    cfg.orig_reg_bufs_va = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    cfg.gpu_label_va     = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
    cfg.flip_is_agc_dcb  = 1u;

    memset(&ops, 0, sizeof(ops));
    ops.vo_set_buf_attr2      = mock_sc_set_attr2;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.reg_hook_installed == 1u);
    assert(mock_reg_got != cfg.orig_reg_bufs_va);

    /* First RegisterBuffers2 with separate sets rejected (0x8029000B) -> must record rc & free VRAM */
    g_mock_sc.reg_rc = (int32_t)0x8029000B;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data     = (void *)(uintptr_t)0x200000000ULL;
    game_bufs[0].metadata = &fake_meta;
    game_bufs[1].data     = (void *)(uintptr_t)0x202000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    reg_fn = (OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got;
    assert(reg_fn(4, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(g_mock_sc.free_count == OPTI_FLIP_SCANOUT_COUNT);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.buffers_registered == 0u);
    assert(st.swap_captured == 1u);
    assert(strcmp(st.detail, "fallback: RegisterBuffers2 rc=0x8029000b") == 0);

    /* Next RegisterBuffers2 falls back cleanly to set-0 ride-along append with exact HDR10 attr80! */
    g_mock_sc.reg_rc           = 0;
    g_mock_sc.last_alloc_bytes = 0u;
    assert(reg_fn(4, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(g_mock_sc.last_alloc_bytes == (UINT64_C(32) << 20)); /* 4K-safe 32 MiB! */
    assert(g_mock_sc.last_reg_count == 2 + (int32_t)OPTI_FLIP_SCANOUT_COUNT);
    assert(g_mock_sc.last_reg_meta_ext0 == &fake_meta); /* FW 13.00+ metadata mirrored! */

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.buffers_registered == 1u);
    assert(st.reg_tier == 2u);
    assert(st.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);
    assert(st.format_matched == 1u);
    assert(st.scanout_width == 3840u && st.scanout_height == 2160u);
    assert(st.scanout_hdr == 1u);
    assert(strstr(st.detail, "ride-along") != NULL);

    /* Shutdown MUST restore BOTH GOT slots, NEVER unregister game's set 0, and NEVER munmap set 0! */
    {
        const uint32_t frees_before = g_mock_sc.free_count;
        opti_flip_pacer_shutdown(&pacer);
        assert(g_mock_sc.unreg_calls == 0u);
        assert(g_mock_sc.free_count == frees_before); /* ZERO dmem_free on live set 0! */
        assert(pacer.scanout_alloc_count == 0u);
        assert(mock_flip_got == cfg.orig_flip_va);
        assert(mock_reg_got == cfg.orig_reg_bufs_va);
    }
}

static OPTI_TEST_NOINLINE void test_stage5_triple_buffer_and_x3_swapchain_fg(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    OptiGfx10Desc       swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc       sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t             gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    uint32_t            sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
    int32_t             sstart = 0;
    uint8_t             shdr = 0u;
    uint64_t            mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t            mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    OptiVideoOutBuffer  game_bufs[3];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t            hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint32_t            dcb_buf[512];
    OptiAgcCbHead       cb;
    void               *fg_state = NULL;
    OptiBackendInitParams fg_ip;
    OptiConfig          ocfg;
    OptiFrameInputs     fin;
    uint32_t            blk_words[OPTI_FLIP_FG_MAX_WORDS];
    uint32_t            c;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_mock_vo.now_ns         = UINT64_C(2000000000);
    g_mock_vo.busy_buf_once  = -1;
    g_mock_vo.vblank_step_ns = 8341666u; /* 120 Hz display */

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va           = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    cfg.reg_bufs_got_va       = (uint64_t)(uintptr_t)&mock_reg_got;
    cfg.orig_reg_bufs_va      = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
    cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
    cfg.flip_is_agc_dcb       = 1u;
    cfg.hdmi_120hz_boot_state = 1u; /* 120 Hz active */

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = mock_agc_release_mem;
    ops.agc_cb_nop            = mock_vo_agc_cb_nop;
    ops.vo_submit_flip        = mock_vo_submit_flip;
    ops.vo_get_flip_status    = mock_vo_get_flip_status;
    ops.vo_wait_vblank        = mock_vo_wait_vblank;
    ops.vo_set_flip_rate      = mock_vo_set_flip_rate;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;
    ops.now_ns                = mock_vo_now_ns;
    ops.sleep_us              = mock_vo_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 1);

    /* Triple-buffered 1440p HDR10 swapchain (16 MiB stride -> inferred 2560x1440!) */
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x400000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x401000000ULL; /* +16 MiB */
    game_bufs[2].data = (void *)(uintptr_t)0x402000000ULL; /* +32 MiB */
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    assert(((OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got)(7, 0, 0, game_bufs, 3, attr80, 0, NULL) == 0);
    assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                              swap_descs, sc_descs, gen_bufs,
                                              &sw, &sh, &shdr) == 1);
    assert(scnt == 3u && sw == 2560u && sh == 1440u && shdr == 1u);

    opti_config_init_defaults(&ocfg);
    ocfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    ocfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    memset(&fg_ip, 0, sizeof(fg_ip));
    fg_ip.output_width  = sw;
    fg_ip.output_height = sh;
    assert(g_opti_fg_fsr3.init(&fg_state, &fg_ip) == 0);
    opti_frame_inputs_init(&fin);
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x7777u;
    fin.depth.valid          = 1u; fin.depth.words[0]          = 0x8888u;

    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (c = 0u; c < scnt; ++c) {
        const uint32_t prev = (c + scnt - 1u) % scnt;
        const uint32_t n    = opti_gpu_fg_prepare_swapchain_block(fg_state, &fin, &ocfg, c,
                                                                  &swap_descs[prev], &swap_descs[c],
                                                                  &sc_descs[0], &sc_descs[1],
                                                                  sw, sh, shdr, 0u, c + 1u,
                                                                  blk_words, OPTI_FLIP_FG_MAX_WORDS);
        assert(n > 0u);
        opti_flip_pacer_set_swap_fg_slot(&pacer, c, (int32_t)prev,
                                         gen_bufs[0], gen_bufs[1], blk_words, n);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X3,
                                          opti_gpu_fg_compute_cfg_hash(&fin, &ocfg, shdr),
                                          &fin.motion_vectors, &fin.depth, 1u);
    assert(opti_gpu_fg_peak_raw_views(fg_state) <= 4u);
    assert(opti_gpu_fg_active_raw_views(fg_state) == 0u);

    /* Flip cycle 0 -> 1 -> 2 -> 0: Frame 1 real-only; Frame 2 emits gen[0], gen[1], real[1] */
    cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[512]; cb.down = &dcb_buf[512];
    cb.up = &dcb_buf[0];
    assert(((OptiAgcSetFlipFn)(uintptr_t)mock_flip_got)(&cb, 7, 0, 1, 200, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    cb.up = &dcb_buf[0];
    assert(((OptiAgcSetFlipFn)(uintptr_t)mock_flip_got)(&cb, 7, 1, 1, 201, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo.submitted_count == 4u); /* real 0, gen[0], gen[1], real 1 */
    assert(g_mock_vo.submitted_bufs[1] == gen_bufs[0] && g_mock_vo.submitted_bufs[2] == gen_bufs[1] &&
           g_mock_vo.submitted_bufs[3] == 1);
    /* 120 Hz VSYNC/VRR x3 (40->120) evenly spaces gen0 -> gen1 -> real at ~120 Hz VBlank (~8.34-8.54 ms)! */
    assert(g_mock_vo.submitted_ts[2] - g_mock_vo.submitted_ts[1] >= UINT64_C(8000000) &&
           g_mock_vo.submitted_ts[2] - g_mock_vo.submitted_ts[1] <= UINT64_C(8700000));
    assert(g_mock_vo.submitted_ts[3] - g_mock_vo.submitted_ts[2] >= UINT64_C(8000000) &&
           g_mock_vo.submitted_ts[3] - g_mock_vo.submitted_ts[2] <= UINT64_C(8700000));

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.fg_flips_presented == 2u);
    assert(st.real_flips_presented == 2u);
    assert(st.refresh_hz == 120u);

    /* Preserve all three real frames. A policy change after enqueue must
     * not affect an older slot. Exercise both models and both title paths. */
    const OptiFlipSlot ready = pacer.ring[2];
    g_mock_vo.current_buf   = -1;
    g_mock_vo.busy_buf_once = -1;
    for (unsigned mode = 0; mode < 2; ++mode) {
        for (unsigned backlog = 0u; backlog <= 1u; ++backlog) {
            const uint64_t seq = pacer.worker_done + 1u;
            OptiFlipSlot *slot = &pacer.ring[seq % OPTI_FLIP_RING_SIZE];
            const uint64_t start_ns = g_mock_vo.now_ns;
            *slot = ready;
            slot->seq = seq;
            slot->flip_mode = mode;
            slot->use_gpu_label = 0;
            pacer.cfg.gta_x3_cadence = 1;
            pacer.refresh_measured = pacer.adaptive_verified_120 = 1;
            pacer.game_raw_flip_rate = 3;
            pacer.stat_hook_real_mfps = 29970;
            pacer.smooth_period_ns = 25000000;
            pacer.pub_seq = seq + backlog;
            g_mock_vo.submitted_count = 0;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_mock_vo.submitted_count == 3);
            if (backlog == 1u) {
                /* A queued frame starts without a pacing wait before gen0. */
                assert(g_mock_vo.submitted_ts[0] - start_ns <= UINT64_C(2000000));
                assert(pacer.worker_done + 1u == pacer.pub_seq);
            }
            for (unsigned k = 1; k < 3; ++k) {
                uint64_t dt = g_mock_vo.submitted_ts[k] - g_mock_vo.submitted_ts[k-1];
                assert(dt >= 10800000 && dt <= 11500000);
            }
            pacer.pub_seq = pacer.worker_done;
        }
    }
    /* A 120 Hz VRR panel is classified 120 Hz with adaptive_verified_120=0.
     * GTA VI 30->90 must still use the even 11.12 ms deadlines in both modes. */
    {
        const uint8_t saved_adaptive = pacer.adaptive_verified_120;
        const uint8_t saved_vrr      = pacer.vrr_verified_120;
        for (unsigned mode = 0; mode < 2; ++mode) {
            const uint64_t seq = pacer.worker_done + 1u;
            OptiFlipSlot *slot = &pacer.ring[seq % OPTI_FLIP_RING_SIZE];
            *slot = ready;
            slot->seq = seq;
            slot->flip_mode = mode;
            slot->use_gpu_label = 0;
            pacer.cfg.gta_x3_cadence = 1;
            pacer.refresh_measured = 1;
            pacer.adaptive_verified_120 = 0;
            pacer.vrr_verified_120 = 1;
            pacer.game_raw_flip_rate = 3;
            pacer.stat_hook_real_mfps = 29970;
            pacer.smooth_period_ns = 25000000;
            pacer.pub_seq = seq;
            g_mock_vo.current_buf   = -1;
            g_mock_vo.busy_buf_once = -1;
            g_mock_vo.submitted_count = 0;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_mock_vo.submitted_count == 3);
            for (unsigned k = 1; k < 3; ++k) {
                uint64_t dt = g_mock_vo.submitted_ts[k] - g_mock_vo.submitted_ts[k-1];
                assert(dt >= 10800000 && dt <= 11500000);
            }
            pacer.pub_seq = pacer.worker_done;
        }
        pacer.adaptive_verified_120 = saved_adaptive;
        pacer.vrr_verified_120 = saved_vrr;
        pacer.cfg.gta_x3_cadence = 0;
    }
    /* 40 -> 120 immediate mode uses base_per/3 (~8.34 ms) instead of the
     * vblank-gap fallback, for both explicit rate 2 and 40 FPS rate 1. */
    {
        const uint8_t saved_adaptive = pacer.adaptive_verified_120;
        const uint8_t saved_vrr      = pacer.vrr_verified_120;
        for (unsigned rate1 = 0u; rate1 <= 1u; ++rate1) {
            const uint64_t seq = pacer.worker_done + 1u;
            OptiFlipSlot *slot = &pacer.ring[seq % OPTI_FLIP_RING_SIZE];
            *slot = ready;
            slot->seq = seq;
            slot->flip_mode = 0;
            slot->use_gpu_label = 0;
            pacer.cfg.gta_x3_cadence = 1;
            pacer.refresh_measured = 1;
            pacer.adaptive_verified_120 = 0;
            pacer.vrr_verified_120 = 1;
            pacer.game_raw_flip_rate = rate1 ? 1 : 2;
            pacer.stat_hook_real_mfps = 39960;
            pacer.smooth_period_ns = 25000000;
            pacer.pub_seq = seq;
            g_mock_vo.current_buf   = -1;
            g_mock_vo.busy_buf_once = -1;
            g_mock_vo.submitted_count = 0;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_mock_vo.submitted_count == 3);
            for (unsigned k = 1; k < 3; ++k) {
                uint64_t dt = g_mock_vo.submitted_ts[k] - g_mock_vo.submitted_ts[k-1];
                assert(dt >= 8100000 && dt <= 8800000);
            }
            pacer.pub_seq = pacer.worker_done;
        }
        pacer.adaptive_verified_120 = saved_adaptive;
        pacer.vrr_verified_120 = saved_vrr;
        pacer.cfg.gta_x3_cadence = 0;
    }
    /* Immediate mode with two queued frames: low_latency OFF keeps the normal
     * unpaced catch-up (all three flips immediately), while low_latency ON
     * skips generated flips and presents only the real frame. */
    for (unsigned ll = 0u; ll <= 1u; ++ll) {
        const uint64_t seq = pacer.worker_done + 1u;
        OptiFlipSlot *slot = &pacer.ring[seq % OPTI_FLIP_RING_SIZE];
        const uint64_t start_ns = g_mock_vo.now_ns;
        *slot = ready;
        slot->seq = seq;
        slot->flip_mode = 0; /* immediate */
        slot->use_gpu_label = 0;
        slot->low_latency = (uint8_t)ll;
        pacer.cfg.gta_x3_cadence = 1;
        pacer.refresh_measured = pacer.adaptive_verified_120 = 1;
        pacer.game_raw_flip_rate = 3;
        pacer.stat_hook_real_mfps = 29970;
        pacer.smooth_period_ns = 25000000;
        pacer.pub_seq = seq + 2u;
        g_mock_vo.submitted_count = 0;
        {
            const uint32_t pace_before = pacer.stat_pace_sleeps;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            if (ll == 0u) {
                assert(g_mock_vo.submitted_count == 3u);
            } else {
                const int32_t expect_real =
                    ready.real_buf_idx >= 0 ? ready.real_buf_idx : ready.game_buf_idx;
                assert(g_mock_vo.submitted_count == 1u);
                assert(g_mock_vo.submitted_bufs[0] == expect_real);
            }
            assert(pacer.stat_pace_sleeps == pace_before);
            assert(g_mock_vo.now_ns - start_ns < UINT64_C(2000000));
        }
        pacer.pub_seq = pacer.worker_done;
    }
    /* Burst catch-up: with three newer frames queued, present only the real
     * frame immediately so the worker drains without growing lag. */
    for (unsigned mode = 0; mode < 2; ++mode) {
        const uint64_t seq = pacer.worker_done + 1u;
        OptiFlipSlot *slot = &pacer.ring[seq % OPTI_FLIP_RING_SIZE];
        const uint64_t start_ns = g_mock_vo.now_ns;
        *slot = ready;
        slot->seq = seq;
        slot->flip_mode = mode;
        slot->use_gpu_label = 0;
        pacer.cfg.gta_x3_cadence = 1;
        pacer.refresh_measured = pacer.adaptive_verified_120 = 1;
        pacer.game_raw_flip_rate = 3;
        pacer.stat_hook_real_mfps = 29970;
        pacer.smooth_period_ns = 25000000;
        pacer.pub_seq = seq + 3u;
        g_mock_vo.submitted_count = 0;
        {
            const uint32_t pace_before = pacer.stat_pace_sleeps;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_mock_vo.submitted_count == 1u);
            assert(pacer.stat_pace_sleeps == pace_before);
            assert(g_mock_vo.now_ns - start_ns < UINT64_C(1000000));
        }
        pacer.pub_seq = pacer.worker_done;
    }
    pacer.cfg.gta_x3_cadence = 0;
    pacer.game_raw_flip_rate = 0;
    pacer.smooth_period_ns = 0;
    for (unsigned trial = 0u; trial < 16u; ++trial) {
        const uint64_t start = pacer.worker_done;
        const int pro = (trial & 1u) != 0;
        const int gta = (trial & 2u) != 0;
        const int enabled = (trial & 4u) != 0;
        const int motion = (trial & 8u) != 0;
        g_mock_vo.submitted_count = 0u;
        ocfg.fg_low_latency = enabled;
        pacer.cfg.gta_vi_base = gta && !pro;
        pacer.fg_low_latency = opti_config_low_latency(&ocfg,
            motion ? OPTI_FG_MOTION : OPTI_FG_FSR3, pacer.cfg.gta_vi_base);
        for (unsigned j = 1u; j <= 3u; ++j) {
            OptiFlipSlot *slot = &pacer.ring[(start + j) % OPTI_FLIP_RING_SIZE];
            *slot = ready;
            slot->seq = start + j;
            slot->low_latency = pacer.fg_low_latency;
            slot->game_buf_idx = j % 3u;
            slot->gen_count = j == 1u ? (motion ? 1u : 2u) : 0u;
        }
        pacer.pub_seq = start + 3u;
        pacer.fg_low_latency ^= 1u;
        const unsigned generated = motion ? 1u : (enabled ? 0u : 2u);
        for (unsigned j = 1u; j <= 3u; ++j) {
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_mock_vo.submitted_count == generated + j);
            assert(g_mock_vo.submitted_bufs[generated + j - 1u] == (int)(j % 3u));
        }
    }

    opti_flip_pacer_shutdown(&pacer);
    g_opti_fg_fsr3.shutdown(fg_state);
}

static OPTI_TEST_NOINLINE void test_stage6_5000_frame_pacing_and_gpu_timestamps(void) {
    /*
     * Stress test: 2,500 real frames @ 60 Hz x2 (~5,000 total HDMI flips) AND
     * 2,500 real frames @ 120 Hz x3 (~7,500 total HDMI flips), verifying:
     *   - Opening & closing 100 MHz GPU timestamp packets bracket swapchain FG
     *   - Accurate EMA-smoothed fg_gpu_ms, generated_fps, pacer_real_fps, total_fps
     *   - Zero lost real flips, zero stale/black flips, bounded queue depth <= 2
     *   - Immediate 0.0 decay when FG is disabled / paused
     */
    static const uint32_t k_frames_each = 2500u;
    int                   pass;

    for (pass = 0; pass < 2; ++pass) {
        const int             is_120_x3 = (pass == 1);
        const uint32_t        mult      = is_120_x3 ? (uint32_t)OPTI_FG_MULT_X3 : (uint32_t)OPTI_FG_MULT_X2;
        const uint32_t        fg_mode   = is_120_x3 ? (uint32_t)OPTI_FG_FSR3 : (uint32_t)OPTI_FG_MOTION;
        const uint32_t        swap_cnt  = is_120_x3 ? 3u : 2u;
        const uint64_t        gpu_ticks = is_120_x3 ? UINT64_C(310000) : UINT64_C(185000); /* 3.10ms / 1.85ms @ 100MHz */
        const uint64_t        frame_ns  = is_120_x3 ? UINT64_C(25000000) : UINT64_C(33366666); /* 40Hz / 30Hz base */
        static OptiFlipPacer  pacer;
        OptiFlipPacerConfig   cfg;
        OptiFlipPacerOps      ops;
        OptiFlipPacerStats    st;
        OptiGfx10Desc         swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
        OptiGfx10Desc         sc_descs[OPTI_FLIP_SCANOUT_COUNT];
        int32_t               gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
        uint32_t              sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
        int32_t               sstart = 0;
        uint8_t               shdr = 0u;
        uint64_t              mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        uint64_t              mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        OptiVideoOutBuffer    game_bufs[3];
        uint8_t               attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t              fmt = is_120_x3 ? OPTI_VIDEO_OUT_FMT_HDR10 : OPTI_VIDEO_OUT_FMT_SDR;
        uint32_t              dcb_buf[512];
        OptiAgcCbHead         cb;
        void                 *fg_state = NULL;
        const OptiFgBackend  *fg_be    = is_120_x3 ? &g_opti_fg_fsr3 : &g_opti_fg_motion;
        OptiBackendInitParams fg_ip;
        OptiConfig            ocfg;
        OptiFrameInputs       fin;
        static uint32_t       blk_words[OPTI_FLIP_FG_MAX_WORDS];
        uint32_t              c;
        uint32_t              f;
        uint32_t              cuts_expected = 0u;
        uint64_t              sim_gpu_clock = UINT64_C(100000000);
        uint32_t              prev_open_fence = 0u;

        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        g_mock_vo.now_ns         = UINT64_C(10000000000);
        g_mock_vo.busy_buf_once  = -1;
        g_mock_vo.vblank_step_ns = is_120_x3 ? 8341666u : 16683333u;

        memset(&cfg, 0, sizeof(cfg));
        cfg.flip_got_va           = (uint64_t)(uintptr_t)&mock_flip_got;
        cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        cfg.reg_bufs_got_va       = (uint64_t)(uintptr_t)&mock_reg_got;
        cfg.orig_reg_bufs_va      = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
        cfg.flip_is_agc_dcb       = 1u;
        cfg.hdmi_120hz_boot_state = is_120_x3 ? 1u : 0u;

        memset(&ops, 0, sizeof(ops));
        ops.agc_release_mem       = mock_agc_release_mem;
        ops.agc_cb_nop            = mock_vo_agc_cb_nop;
        ops.vo_submit_flip        = mock_vo_submit_flip;
        ops.vo_get_flip_status    = mock_vo_get_flip_status;
        ops.vo_wait_vblank        = mock_vo_wait_vblank;
        ops.vo_set_flip_rate      = mock_vo_set_flip_rate;
        ops.vo_register_buffers2  = mock_sc_reg_bufs2;
        ops.vo_unregister_buffers = mock_sc_unreg_bufs;
        ops.dmem_alloc            = mock_sc_dmem_alloc;
        ops.dmem_free             = mock_sc_dmem_free;
        ops.now_ns                = mock_vo_now_ns;
        ops.sleep_us              = mock_vo_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, mult, 0);

        memset(game_bufs, 0, sizeof(game_bufs));
        game_bufs[0].data = (void *)(uintptr_t)0x600000000ULL;
        game_bufs[1].data = (void *)(uintptr_t)(is_120_x3 ? 0x601000000ULL : 0x602000000ULL);
        game_bufs[2].data = (void *)(uintptr_t)0x602000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &fmt, sizeof(fmt));

        assert(((OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got)(
                   8, 0, 0, game_bufs, (int32_t)swap_cnt, attr80, 0, NULL) == 0);
        assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                                  swap_descs, sc_descs, gen_bufs,
                                                  &sw, &sh, &shdr) == 1);
        assert(scnt == swap_cnt);

        opti_config_init_defaults(&ocfg);
        ocfg.fg_mode       = fg_mode;
        ocfg.fg_multiplier = mult;
        memset(&fg_ip, 0, sizeof(fg_ip));
        fg_ip.output_width  = sw;
        fg_ip.output_height = sh;
        assert(fg_be->init(&fg_state, &fg_ip) == 0);
        opti_frame_inputs_init(&fin);
        fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x1234u;
        fin.depth.valid          = 1u; fin.depth.words[0]          = 0x5678u;

        opti_flip_pacer_begin_swap_fg_update(&pacer);
        for (c = 0u; c < scnt; ++c) {
            const uint32_t prev = (c + scnt - 1u) % scnt;
            const uint32_t n    = opti_gpu_fg_prepare_swapchain_block(
                fg_state, &fin, &ocfg, c,
                &swap_descs[prev], &swap_descs[c],
                is_120_x3 ? &sc_descs[0] : &sc_descs[c & 1u],
                is_120_x3 ? &sc_descs[1] : NULL,
                sw, sh, shdr, 0u, c + 1u, blk_words, OPTI_FLIP_FG_MAX_WORDS);
            assert(n > 0u);
            opti_flip_pacer_set_swap_fg_slot(&pacer, c, (int32_t)prev,
                                             is_120_x3 ? gen_bufs[0] : gen_bufs[c & 1u],
                                             is_120_x3 ? gen_bufs[1] : -1,
                                             blk_words, n);
        }
        opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, fg_mode, mult,
                                              opti_gpu_fg_compute_cfg_hash(&fin, &ocfg, shdr),
                                              &fin.motion_vectors, &fin.depth, 1u);
        assert(opti_gpu_fg_peak_raw_views(fg_state) <= 4u);
        assert(opti_gpu_fg_active_raw_views(fg_state) == 0u);

        cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[512]; cb.down = &dcb_buf[512];
        for (f = 0u; f < k_frames_each; ++f) {
            const uint32_t cur_buf    = f % swap_cnt;
            const uint64_t frame_base = UINT64_C(10000000000) + (uint64_t)f * frame_ns;
            const int      is_cut     = (!is_120_x3 && f > 0u && (f % 250u) == 0u);

            if (g_mock_vo.now_ns < frame_base) {
                g_mock_vo.now_ns = frame_base;
            }
            if (is_cut) {
                opti_flip_pacer_notify_camera_cut(&pacer);
                cuts_expected++;
            }

            cb.up = &dcb_buf[0];
            g_mock_vo.submitted_count = 0u; /* prevent overflow of 32-entry debug log */
            assert(((OptiAgcSetFlipFn)(uintptr_t)mock_flip_got)(
                       &cb, 8, (int32_t)cur_buf, 1, (int64_t)(f + 10u), 0) != 0u);

            /* Verify opening barrier + 100 MHz GPU timestamp packet layout & monotonic fence */
            if (f > 0u && !is_cut) {
                const uint32_t nwords = (uint32_t)(cb.up - cb.bottom);
                assert(nwords >= 40u);
                assert(dcb_buf[0] == OPTI_PS5VK_RELEASE_MEM_HDR);
                assert(dcb_buf[8] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
                assert(dcb_buf[5] > prev_open_fence);
                prev_open_fence = dcb_buf[5];
                /* Opening 100 MHz timestamp at word 17, closing 100 MHz timestamp at tail */
                assert(dcb_buf[17] == OPTI_PS5VK_RELEASE_MEM_HDR);
                assert(dcb_buf[18] == OPTI_PS5VK_TS_EVENT_WORD);
                assert(dcb_buf[nwords - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR);
                assert(dcb_buf[nwords - 7u] == OPTI_PS5VK_TS_EVENT_WORD);

                /* Simulate GPU writing 100 MHz start/end timestamps before bottom-of-pipe label */
                pacer.fg_ts_start_mem[cur_buf] = sim_gpu_clock;
                pacer.fg_ts_end_mem[cur_buf]   = sim_gpu_clock + gpu_ticks;
                sim_gpu_clock                 += UINT64_C(3300000);
            }

            /* Bounded queue depth <= 2 throughout entire 5,000-frame run */
            assert((pacer.pub_seq - pacer.worker_done) <= 2u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }

        opti_flip_pacer_get_stats(&pacer, &st);
        assert(st.real_flips_presented == k_frames_each);
        assert(st.fg_flips_presented == (uint64_t)(k_frames_each - 1u - cuts_expected) * (uint64_t)(mult - 1u));
        assert(st.lag_auto_pauses == 0u);
        assert(st.label_timeouts == 0u);
        assert(st.fg_ts_samples == (uint64_t)(k_frames_each - 1u - cuts_expected));
        if (!is_120_x3) {
            assert(st.fg_gpu_ms >= 1.75f && st.fg_gpu_ms <= 1.95f);
            assert(st.pacer_real_fps >= 28.0f && st.pacer_real_fps <= 32.0f);
            assert(st.generated_fps >= 28.0f && st.generated_fps <= 32.0f);
            assert((st.pacer_real_fps + st.generated_fps) >= 56.0f &&
                   (st.pacer_real_fps + st.generated_fps) <= 64.0f);
        } else {
            assert(st.fg_gpu_ms >= 3.00f && st.fg_gpu_ms <= 3.20f);
            assert(st.pacer_real_fps >= 37.0f && st.pacer_real_fps <= 43.0f);
            assert(st.generated_fps >= 74.0f && st.generated_fps <= 86.0f);
            assert((st.pacer_real_fps + st.generated_fps) >= 111.0f &&
                   (st.pacer_real_fps + st.generated_fps) <= 129.0f);
        }

        /* Turning FG OFF MUST immediately clear live fg_gpu_ms and generated_fps to 0.0 */
        opti_flip_pacer_set_enabled(&pacer, 0, mult, 0);
        opti_flip_pacer_get_stats(&pacer, &st);
        assert(st.fg_gpu_ms == 0.0f);
        assert(st.generated_fps == 0.0f);

        opti_flip_pacer_shutdown(&pacer);
        assert(g_mock_sc.alloc_count == g_mock_sc.free_count); /* ZERO leaked scanout VRAM! */
        fg_be->shutdown(fg_state);
    }
}

static struct {
    int32_t  last_rate;
    uint32_t rate_calls;
    int32_t  supp_rc;
    int32_t  cfg_rc;
    uint32_t supp_calls;
    uint32_t cfg_calls;
} g_mock_120;

static int32_t mock_120_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle;
    g_mock_120.last_rate = rate;
    g_mock_120.rate_calls++;
    return 0;
}

static int32_t mock_120_is_output_supported(int32_t handle, uint32_t mode,
                                            const void *a, const void *b, const void *c) {
    (void)handle; (void)a; (void)b; (void)c;
    assert(mode == 15u);
    g_mock_120.supp_calls++;
    return g_mock_120.supp_rc;
}

static int32_t mock_120_configure_output(int32_t handle, uint32_t mode,
                                         const void *a, const void *b, const void *c) {
    (void)handle; (void)a; (void)b; (void)c;
    assert(mode == 15u);
    g_mock_120.cfg_calls++;
    return g_mock_120.cfg_rc;
}

static OPTI_TEST_NOINLINE void test_universal_120hz_and_set_flip_rate_crash_guard(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    uint64_t            mock_sfr_got = (uint64_t)(uintptr_t)mock_120_set_flip_rate;
    OptiVoSetFlipRateFn sfr_fn;

    memset(&g_mock_120, 0, sizeof(g_mock_120));
    g_mock_120.last_rate = -1;
    g_mock_120.supp_rc   = 1;
    g_mock_120.cfg_rc    = 0;

    memset(&cfg, 0, sizeof(cfg));
    cfg.set_flip_rate_got_va  = (uint64_t)(uintptr_t)&mock_sfr_got;
    cfg.orig_set_flip_rate_va = (uint64_t)(uintptr_t)mock_120_set_flip_rate;

    memset(&ops, 0, sizeof(ops));
    ops.vo_set_flip_rate       = mock_120_set_flip_rate;
    ops.vo_is_output_supported = mock_120_is_output_supported;
    ops.vo_configure_output    = mock_120_configure_output;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.set_rate_hook_installed == 1u);
    assert(mock_sfr_got != cfg.orig_set_flip_rate_va);

    /* 1a. Pure passthrough (FG OFF & 120 Hz not requested) MUST leave SetFlipRate unmodified! */
    sfr_fn = (OptiVoSetFlipRateFn)(uintptr_t)mock_sfr_got;
    assert(sfr_fn(5, 3) == 0);
    assert(g_mock_120.last_rate == 3);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.set_rate_hook_installed == 1u);
    assert(st.flip_rate_clamps == 0u);
    assert(st.last_handle == 5);

    /* 1b. With FG active, 120 Hz SetFlipRate >= 3 crash guard MUST clamp rate 3/4 down to 1! */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    assert(sfr_fn(5, 3) == 0);
    assert(g_mock_120.last_rate == 1);
    assert(sfr_fn(5, 4) == 0);
    assert(g_mock_120.last_rate == 1);
    assert(sfr_fn(5, 2) == 0);
    assert(g_mock_120.last_rate == 2);

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.set_rate_hook_installed == 1u);
    assert(st.flip_rate_clamps == 2u);
    assert(st.last_handle == 5);

    /* 2. While FG flip-rate unlock is active, game's SetFlipRate(1) MUST stay unlocked at 0 */
    pacer.flip_rate_unlocked = 1u;
    assert(sfr_fn(5, 1) == 0);
    assert(g_mock_120.last_rate == 0);

    /* Turning FG OFF MUST restore the game's remembered safe rate (1)! */
    opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X2, 1);
    assert(g_mock_120.last_rate == 1);

    /* 3. Universal live HDMI 120 Hz negotiation (supported -> state=1, refresh=120) */
    assert(opti_flip_pacer_request_120hz(&pacer, 1) == 1);
    assert(g_mock_120.supp_calls == 1u);
    assert(g_mock_120.cfg_calls == 1u);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.hdmi_120hz_state == 1u);
    assert(st.refresh_hz == 120u);

    /* Shutdown MUST restore SetFlipRate GOT slot cleanly */
    opti_flip_pacer_shutdown(&pacer);
    assert(mock_sfr_got == cfg.orig_set_flip_rate_va);

    /* 4. Safe 60 Hz fallback when display does not support 120 Hz */
    memset(&g_mock_120, 0, sizeof(g_mock_120));
    g_mock_120.supp_rc = 0;
    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    pacer.last_handle = 6;
    assert(opti_flip_pacer_request_120hz(&pacer, 1) == 0);
    assert(g_mock_120.supp_calls == 1u);
    assert(g_mock_120.cfg_calls == 0u);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.hdmi_120hz_state == 2u);
    assert(st.refresh_hz == 60u);
    opti_flip_pacer_shutdown(&pacer);
}

static OptiAdapterContext *g_mock_3d_ctx = NULL;
static int test_mock_3d_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    (void)ctx;
    if (confidence_out) {
        *confidence_out = 100;
    }
    return 0;
}
static int test_mock_3d_install(OptiAdapterContext *ctx) {
    g_mock_3d_ctx = ctx;
    return 0;
}
static void test_mock_3d_uninstall(OptiAdapterContext *ctx) {
    (void)ctx;
    g_mock_3d_ctx = NULL;
}

static OPTI_TEST_NOINLINE void test_loading_screen_warmup_gate(void) {
    OptiSharedState            *shm = opti_core_ipc_create();
    static OptiModuleBootstrap  boot;
    OptiRuntimeTelemetry tel;
    OptiConfig           cfg;
    OptiEarlySwapData    early;
    uint64_t             hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint64_t             mock_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    OptiAgcSetFlipFn     got_fn;
    uint32_t             fake_dcb[16];
    uint32_t             i;

    assert(shm != NULL);
    memset(&early, 0, sizeof(early));
    early.magic      = OPTI_EARLY_SWAP_MAGIC;
    early.handle     = 7;
    early.set_index  = 0;
    early.buf_count  = 2;
    early.buf_va[0]  = UINT64_C(0x800000000);
    early.buf_va[1]  = UINT64_C(0x802000000);
    memcpy(early.attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    /* Case 1: Profile expects 3D vtable frames (e.g. PPSA38500) + persisted FSR3 x3 FG at boot:
     * MUST stay in transparent passthrough ("standby (waiting for 3D frames)") while frames_processed == 0! */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    opti_ipc_write_config(shm, &cfg);

    opti_bootstrap_init(&boot);
    boot.shared_state_va    = (uint64_t)(uintptr_t)shm;
    boot.console_model      = (uint32_t)OPTI_CONSOLE_BASE;
    boot.dmem_total_bytes   = UINT64_C(12400) << 20;
    boot.dmem_budget_bytes  = UINT64_C(560) << 20;
    boot.flip_got_va        = (uint64_t)(uintptr_t)&mock_got;
    boot.orig_flip_va       = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    boot.early_swap_data_va = (uint64_t)(uintptr_t)&early;
    boot.flip_is_agc_dcb    = 1u;
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA38500");
    opti_profile_init(&boot.active_profile);
    boot.active_profile.vtable_hook.enabled = 1u;

    assert(opti_module_host_start(&boot) == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);
    assert(tel.fg_buffers_registered == 0u);
    assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);
    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);

    /* Case 2: Zero-INI game (vtable_hook.enabled == 0, PROBE adapter) with early_swap=1:
     * MUST wait for BOTH >= 300 passthrough flips AND >= 5 seconds since swapchain capture! */
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    boot.active_profile.vtable_hook.enabled = 0u;
    assert(opti_module_host_start(&boot) == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);
    assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);

    got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
    for (i = 0u; i < 299u; ++i) {
        (void)got_fn(fake_dcb, 7, (int32_t)(i & 1u), 1, (int64_t)i, 0);
    }
    assert(g_mock_vo.orig_calls == 299u); /* All 299 boot/logo flips passed straight through! */
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);

    /* 300th flip with < 5s elapsed MUST STILL stay in standby (prevents uncapped logo freeze!) */
    (void)got_fn(fake_dcb, 7, 1, 1, 299, 0);
    assert(g_mock_vo.orig_calls == 300u);
    opti_module_host_advance_swap_warmup_ms(4900u);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);

    /* Reaching >= 5000 ms elapsed AND >= 300 hooks arms Flip Pacer cleanly! */
    opti_module_host_advance_swap_warmup_ms(200u);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 1u);

    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);

    /* Case 2b: elapsed time alone must NEVER be treated as 3D detection.
     * With zero game flips/frames processed, even 20 s since capture stays
     * in standby (ACS menu/loading late-activation safety). */
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    boot.active_profile.vtable_hook.enabled = 0u;
    assert(opti_module_host_start(&boot) == 0);
    opti_module_host_advance_swap_warmup_ms(20000u);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);
    assert(tel.fg_buffers_registered == 0u);
    assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);
    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);

    /* Case 3 (ViceTuner co-existence / passive fallback): profile has vtable_hook.enabled == 1,
     * yet adapter fell back to passive dcb_probe (frames_processed == 0) -> MUST stay standby
     * past 299 flips / < 5s, report truthful live real_fps > 0, and unlock at 300 flips + >= 5s! */
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    boot.active_profile.vtable_hook.enabled = 1u;
    assert(opti_module_host_start(&boot) == 0);
    got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
    for (i = 0u; i < 299u; ++i) {
        (void)got_fn(fake_dcb, 7, (int32_t)(i & 1u), 1, (int64_t)i, 0);
        if (i == 240u || i == 270u) {
            struct timespec ts = { 0, 2000000L }; /* 2 ms spacing inside rolling 64-sample window */
            (void)nanosleep(&ts, NULL);
        }
    }
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);
    assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);
    assert(tel.gpu.real_fps > 0.01f);
    assert(tel.gpu.generated_fps == 0.0f);

    /* 300th flip + >= 5s unlocks passive co-existence warmup cleanly! */
    (void)got_fn(fake_dcb, 7, 1, 1, 299, 0);
    opti_module_host_advance_swap_warmup_ms(5100u);
    assert(opti_module_host_tick() == 0);
    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 1u);

    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);

    /* Case 4 (Active 3D MV adapter + MOTION FG during 2D boot/loading zoom-in): NEVER bypass on
     * hooks_seen >= 180; MUST stay in standby past 200 flips while frames_proc == 0 OR
     * motion_vectors.valid == 0, then arm cleanly as soon as frames_proc >= 16 AND mv_valid == 1! */
    {
        static OptiAdapter mock_3d_ad;
        memset(&mock_3d_ad, 0, sizeof(mock_3d_ad));
        mock_3d_ad.kind     = OPTI_ADAPTER_PROFILE;
        mock_3d_ad.name     = "mock_3d_profile";
        mock_3d_ad.priority = 999;
        mock_3d_ad.detect    = test_mock_3d_detect;
        mock_3d_ad.install  = test_mock_3d_install;
        mock_3d_ad.uninstall = test_mock_3d_uninstall;

        cfg.fg_mode = (uint32_t)OPTI_FG_MOTION;
        opti_ipc_write_config(shm, &cfg);

        g_mock_3d_ctx = NULL;
        opti_adapter_reset_registry();
        opti_adapter_register(&mock_3d_ad);
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        boot.active_profile.vtable_hook.enabled = 1u;
        assert(opti_module_host_start(&boot) == 0);
        assert(g_mock_3d_ctx != NULL && g_mock_3d_ctx->on_frame_after != NULL);

        got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
        for (i = 0u; i < 200u; ++i) {
            (void)got_fn(fake_dcb, 7, (int32_t)(i & 1u), 1, (int64_t)i, 0);
        }
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 0u);
        assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);

        /* Pump 16 frames WITHOUT motion vectors -> MOTION FG MUST stay in standby! */
        for (i = 0u; i < 16u; ++i) {
            OptiFrameInputs fin;
            opti_frame_inputs_init(&fin);
            fin.frame_index           = i + 1u;
            fin.render_width          = 2560u;
            fin.render_height         = 1440u;
            fin.output_width          = 2560u;
            fin.output_height         = 1440u;
            fin.motion_vectors.valid  = 0u;
            (void)g_mock_3d_ctx->on_frame_after(g_mock_3d_ctx->user_data, &fin);
        }
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 0u);

        /* Next 3D frame delivers valid motion vectors -> Flip Pacer arms cleanly! */
        {
            OptiFrameInputs fin;
            opti_frame_inputs_init(&fin);
            fin.frame_index          = 17u;
            fin.render_width         = 2560u;
            fin.render_height        = 1440u;
            fin.output_width         = 2560u;
            fin.output_height        = 1440u;
            fin.motion_vectors.valid = 1u;
            (void)g_mock_3d_ctx->on_frame_after(g_mock_3d_ctx->user_data, &fin);
        }
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 1u);

        opti_module_host_stop();
        assert(mock_got == boot.orig_flip_va);

        /* Case 4b (Standalone Optical-Flow OPTI_FG_FSR3 on 3D adapter without MVs):
         * MUST arm as soon as frames_proc >= 16 even when motion_vectors.valid == 0! */
        cfg.fg_mode = (uint32_t)OPTI_FG_FSR3;
        opti_ipc_write_config(shm, &cfg);
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        assert(opti_module_host_start(&boot) == 0);
        for (i = 0u; i < 16u; ++i) {
            OptiFrameInputs fin;
            opti_frame_inputs_init(&fin);
            fin.frame_index          = i + 1u;
            fin.render_width         = 2560u;
            fin.render_height        = 1440u;
            fin.output_width         = 2560u;
            fin.output_height        = 1440u;
            fin.motion_vectors.valid = 0u;
            (void)g_mock_3d_ctx->on_frame_after(g_mock_3d_ctx->user_data, &fin);
        }
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 1u);
        opti_module_host_stop();
        assert(mock_got == boot.orig_flip_va);

        /* Case 4c (Transient 1..15 MV frames deadlock check): MOTION FG with 5 MV frames (< 16)
         * MUST still unlock via the 300-flip + 5s safety fallback instead of deadlocking forever! */
        cfg.fg_mode = (uint32_t)OPTI_FG_MOTION;
        opti_ipc_write_config(shm, &cfg);
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        assert(opti_module_host_start(&boot) == 0);
        got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
        for (i = 0u; i < 5u; ++i) {
            OptiFrameInputs fin;
            opti_frame_inputs_init(&fin);
            fin.frame_index          = i + 1u;
            fin.render_width         = 2560u;
            fin.render_height        = 1440u;
            fin.output_width         = 2560u;
            fin.output_height        = 1440u;
            fin.motion_vectors.valid = 1u;
            (void)g_mock_3d_ctx->on_frame_after(g_mock_3d_ctx->user_data, &fin);
        }
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 0u);
        for (i = 0u; i < 300u; ++i) {
            (void)got_fn(fake_dcb, 7, (int32_t)(i & 1u), 1, (int64_t)i, 0);
        }
        opti_module_host_advance_swap_warmup_ms(5100u);
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 1u);
        opti_module_host_stop();
        assert(mock_got == boot.orig_flip_va);

        /* Case 5 (Runtime zero-3D safety fallback): 3D adapter attached (e.g. dormant PSSR GOT
         * on PS5 Pro when player picked Quality TSR mode -> frames_proc == 0) MUST stay in
         * standby below 300 hooks / 5s, and engage standalone Optical-Flow FG at >= 300 & >= 5s! */
        cfg.fg_mode = (uint32_t)OPTI_FG_FSR3;
        opti_ipc_write_config(shm, &cfg);
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        assert(opti_module_host_start(&boot) == 0);
        got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
        for (i = 0u; i < 299u; ++i) {
            (void)got_fn(fake_dcb, 7, (int32_t)(i & 1u), 1, (int64_t)i, 0);
        }
        opti_module_host_advance_swap_warmup_ms(4900u);
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 0u);
        assert(strcmp(tel.fg_pacer_detail, "standby (waiting for 3D frames)") == 0);

        (void)got_fn(fake_dcb, 7, 1, 1, 299, 0);
        opti_module_host_advance_swap_warmup_ms(200u);
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.flip_pacer_active == 1u);

        opti_module_host_stop();
        assert(mock_got == boot.orig_flip_va);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
    }
    opti_core_ipc_destroy(shm);
}

/* =========================================================================
 * Stage 14: Fix #1A (VBlank gap cap) + Catch #1 (4-buf x3 ping-pong, 2-buf
 * tight-VRAM x3->x2 fallback, pub-done <= 1 gate) + Catch #3 (external FG)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_stage14_x3_vblank_cap_4buf_pingpong_fallback_and_ext_fg(void) {
    /* Part A: 120 Hz x3 with slow ft_ewma_ns (35 ms) MUST cap inter-flip gap <= vblank (8.34 ms),
     * toggle 4-buffer ping-pong pairs [12,13] <-> [14,15], and gate on (pub - done) <= 1! */
    {
        static OptiFlipPacer pacer;
        OptiFlipPacerConfig  cfg;
        OptiFlipPacerOps    ops;
        OptiGfx10Desc       swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
        OptiGfx10Desc       sc_descs[OPTI_FLIP_SCANOUT_COUNT];
        int32_t             gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
        uint32_t            sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
        int32_t             sstart = 0;
        uint8_t             shdr = 0u;
        uint64_t            mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        uint64_t            mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        OptiVideoOutBuffer  game_bufs[3];
        uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t            hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
        uint32_t            dcb_buf[512];
        OptiAgcCbHead       cb;
        void               *fg_state = NULL;
        OptiBackendInitParams fg_ip;
        OptiConfig          ocfg;
        OptiFrameInputs     fin;
        uint32_t            blk_words[OPTI_FLIP_FG_MAX_WORDS];
        uint32_t            c, par;
        OptiAgcSetFlipFn    got_fn;

        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        g_mock_vo.now_ns         = UINT64_C(5000000000);
        g_mock_vo.busy_buf_once  = -1;
        g_mock_vo.vblank_step_ns = 8341666u; /* 120 Hz display */

        memset(&cfg, 0, sizeof(cfg));
        cfg.flip_got_va           = (uint64_t)(uintptr_t)&mock_flip_got;
        cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        cfg.reg_bufs_got_va       = (uint64_t)(uintptr_t)&mock_reg_got;
        cfg.orig_reg_bufs_va      = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
        cfg.mem_budget_bytes      = UINT64_C(256) << 20; /* 4 x 16 MiB = 64 MiB fits easily */
        cfg.flip_is_agc_dcb       = 1u;
        cfg.hdmi_120hz_boot_state = 1u;

        memset(&ops, 0, sizeof(ops));
        ops.agc_release_mem       = mock_agc_release_mem;
        ops.agc_cb_nop            = mock_vo_agc_cb_nop;
        ops.vo_submit_flip        = mock_vo_submit_flip;
        ops.vo_get_flip_status    = mock_vo_get_flip_status;
        ops.vo_wait_vblank        = mock_vo_wait_vblank;
        ops.vo_set_flip_rate      = mock_vo_set_flip_rate;
        ops.vo_register_buffers2  = mock_sc_reg_bufs2;
        ops.vo_unregister_buffers = mock_sc_unreg_bufs;
        ops.dmem_alloc            = mock_sc_dmem_alloc;
        ops.dmem_free             = mock_sc_dmem_free;
        ops.now_ns                = mock_vo_now_ns;
        ops.sleep_us              = mock_vo_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 1);
        /* Seed 35.09 ms EWMA (the exact #331 Fix 2C death-spiral trap value!) */
        __atomic_store_n(&pacer.antilag.ft_ewma_ns, UINT64_C(35090000), __ATOMIC_RELEASE);

        memset(game_bufs, 0, sizeof(game_bufs));
        game_bufs[0].data = (void *)(uintptr_t)0x500000000ULL;
        game_bufs[1].data = (void *)(uintptr_t)0x501000000ULL; /* 16 MiB -> 2560x1440 */
        game_bufs[2].data = (void *)(uintptr_t)0x502000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

        assert(((OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got)(7, 0, 0, game_bufs, 3, attr80, 0, NULL) == 0);
        assert(g_mock_sc.alloc_count == OPTI_FLIP_SCANOUT_COUNT);
        assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                                  swap_descs, sc_descs, gen_bufs,
                                                  &sw, &sh, &shdr) == 1);
        assert(scnt == 3u && gen_bufs[0] == 10 && gen_bufs[1] == 11 &&
               gen_bufs[2] == 12 && gen_bufs[3] == 13 &&
               gen_bufs[4] == 14 && gen_bufs[5] == 15);

        opti_config_init_defaults(&ocfg);
        ocfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        ocfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
        memset(&fg_ip, 0, sizeof(fg_ip));
        fg_ip.output_width  = sw;
        fg_ip.output_height = sh;
        assert(g_opti_fg_fsr3.init(&fg_state, &fg_ip) == 0);
        opti_frame_inputs_init(&fin);
        fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x7101u;
        fin.depth.valid          = 1u; fin.depth.words[0]          = 0x7102u;

        /* Pre-record 2 parities: par=0 -> [12,13], par=1 -> [14,15] */
        opti_flip_pacer_begin_swap_fg_update(&pacer);
        for (c = 0u; c < scnt; ++c) {
            const uint32_t prev = (c + scnt - 1u) % scnt;
            for (par = 0u; par < OPTI_FLIP_SWAP_FG_PARITIES; ++par) {
                const uint32_t n = opti_gpu_fg_prepare_swapchain_block(
                    fg_state, &fin, &ocfg, c * 2u + par,
                    &swap_descs[prev], &swap_descs[c],
                    &sc_descs[par * 2u], &sc_descs[par * 2u + 1u],
                    sw, sh, shdr, 0u, c * 2u + par + 1u,
                    blk_words, OPTI_FLIP_FG_MAX_WORDS);
                assert(n > 0u);
                opti_flip_pacer_set_swap_fg_slot_ex(&pacer, c, par, (int32_t)prev,
                                                    gen_bufs[par * 2u], gen_bufs[par * 2u + 1u],
                                                    blk_words, n);
            }
        }
        opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_FSR3,
                                              (uint32_t)OPTI_FG_MULT_X3,
                                              opti_gpu_fg_compute_cfg_hash(&fin, &ocfg, shdr),
                                              &fin.motion_vectors, &fin.depth, 1u);

        got_fn    = (OptiAgcSetFlipFn)(uintptr_t)mock_flip_got;
        cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[512]; cb.down = &dcb_buf[512];

        /* Flip 1 (cur=0): real-only handoff */
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 0, 1, 300, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);

        /* Flip 2 (cur=1, par=0): emits [gen[0], gen[1], real 1] with gap STRICTLY <= 120 Hz vblank! */
        g_mock_vo.submitted_count = 0u;
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 1, 1, 301, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_mock_vo.submitted_count == 3u);
        assert(g_mock_vo.submitted_bufs[0] == gen_bufs[0] && g_mock_vo.submitted_bufs[1] == gen_bufs[1] &&
               g_mock_vo.submitted_bufs[2] == 1);
        assert(g_mock_vo.submitted_ts[1] - g_mock_vo.submitted_ts[0] >= UINT64_C(8000000) &&
               g_mock_vo.submitted_ts[1] - g_mock_vo.submitted_ts[0] <= UINT64_C(8700000));
        assert(g_mock_vo.submitted_ts[2] - g_mock_vo.submitted_ts[1] >= UINT64_C(8000000) &&
               g_mock_vo.submitted_ts[2] - g_mock_vo.submitted_ts[1] <= UINT64_C(8700000));

        /* Flip 3 (cur=2, par=1): MUST ping-pong to [gen[2], gen[3], real 2] (NEVER overwrite [gen[0], gen[1]]!) */
        g_mock_vo.submitted_count = 0u;
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 2, 1, 302, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_mock_vo.submitted_count == 3u);
        assert(g_mock_vo.submitted_bufs[0] == gen_bufs[2] && g_mock_vo.submitted_bufs[1] == gen_bufs[3] &&
               g_mock_vo.submitted_bufs[2] == 2);

        /* Flip 4 (cur=0, par=0): alternates cleanly back to [gen[0], gen[1], real 0]! */
        g_mock_vo.submitted_count = 0u;
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 0, 1, 303, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_mock_vo.submitted_count == 3u);
        assert(g_mock_vo.submitted_bufs[0] == gen_bufs[0] && g_mock_vo.submitted_bufs[1] == gen_bufs[1] &&
               g_mock_vo.submitted_bufs[2] == 0);

        /* Catch #1C: (pub - done) <= 1u anti-tearing gate!
         * Queue Flip 5 (in_flight == 0 -> injects), Flip 6 (in_flight == 1 -> injects),
         * Flip 7 (in_flight == 2 -> MUST SKIP FG injection -> cb.up == cb.bottom)! */
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 1, 1, 304, 0) != 0u);
        assert(cb.up > cb.bottom);
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 2, 1, 305, 0) != 0u);
        assert(cb.up > cb.bottom);
        cb.up = &dcb_buf[0];
        assert(got_fn(&cb, 7, 0, 1, 306, 0) != 0u);
        assert(cb.up == cb.bottom); /* in_flight == 2 -> skipped FG so live scanout pair is never clobbered! */
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }

        opti_flip_pacer_shutdown(&pacer);
        g_opti_fg_fsr3.shutdown(fg_state);
    }

    /* Part B: Tight 4K budget (64 MiB = 2 x 32 MiB) MUST gracefully fall back to 2 buffers
     * and cap OptiGpuPipeline x3 -> x2 (alternating 12 <-> 13 cleanly on 3-buffer swapchain)! */
    {
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig    fpc;
        OptiFlipPacerOps       fpo;
        static OptiGpuPipeline pipe;
        OptiDmemSnapshot    dmem;
        OptiConfig          ocfg;
        OptiGfx10Desc       swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
        OptiGfx10Desc       sc_descs[OPTI_FLIP_SCANOUT_COUNT];
        int32_t             gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
        uint32_t            sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
        int32_t             sstart = 0;
        uint8_t             shdr = 0u;
        uint64_t            mock_flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        uint64_t            mock_reg_got  = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        OptiVideoOutBuffer  game_bufs[3];
        uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t            sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;

        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        g_mock_vo.now_ns        = UINT64_C(9000000000);
        g_mock_vo.busy_buf_once = -1;

        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_got_va      = (uint64_t)(uintptr_t)&mock_flip_got;
        fpc.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        fpc.reg_bufs_got_va  = (uint64_t)(uintptr_t)&mock_reg_got;
        fpc.orig_reg_bufs_va = (uint64_t)(uintptr_t)mock_sc_reg_bufs2;
        fpc.gpu_label_va     = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
        fpc.mem_budget_bytes = UINT64_C(64) << 20; /* Fits 2 x 32 MiB (4K), NOT 4 x 32 MiB! */
        fpc.flip_is_agc_dcb  = 1u;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = mock_agc_release_mem;
        fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
        fpo.vo_submit_flip        = mock_vo_submit_flip;
        fpo.vo_get_flip_status    = mock_vo_get_flip_status;
        fpo.vo_wait_vblank        = mock_vo_wait_vblank;
        fpo.vo_set_flip_rate      = mock_vo_set_flip_rate;
        fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
        fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
        fpo.dmem_alloc            = mock_sc_dmem_alloc;
        fpo.dmem_free             = mock_sc_dmem_free;
        fpo.now_ns                = mock_vo_now_ns;
        fpo.sleep_us              = mock_vo_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

        memset(game_bufs, 0, sizeof(game_bufs));
        game_bufs[0].data = (void *)(uintptr_t)0x600000000ULL;
        game_bufs[1].data = (void *)(uintptr_t)0x602000000ULL; /* 32 MiB -> 4K */
        game_bufs[2].data = (void *)(uintptr_t)0x604000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));

        assert(((OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got)(9, 0, 0, game_bufs, 3, attr80, 0, NULL) == 0);
        assert(g_mock_sc.alloc_count == 2u); /* Graceful 2-buffer fallback! */
        assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                                  swap_descs, sc_descs, gen_bufs,
                                                  &sw, &sh, &shdr) == 1);
        assert(sc_descs[0].valid == 1u && sc_descs[1].valid == 1u);
        assert(sc_descs[2].valid == 0u && sc_descs[3].valid == 0u);
        assert(gen_bufs[0] == 12 && gen_bufs[1] == 13 && gen_bufs[2] == -1 && gen_bufs[3] == -1);

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);
        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(1024) << 20;
        dmem.safe_budget_bytes = UINT64_C(768) << 20;
        opti_config_init_defaults(&ocfg);
        ocfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
        ocfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        ocfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

        assert(opti_gpu_worker_tick(&pipe, &ocfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);
        assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2); /* Capped x3 -> x2 cleanly! */
        assert(pacer.swap_fg_gen_buf0[0][0] == 12 && pacer.swap_fg_gen_buf1[0][0] == -1);
        assert(pacer.swap_fg_gen_buf0[0][1] == 13 && pacer.swap_fg_gen_buf1[0][1] == -1);

        opti_gpu_pipeline_shutdown(&pipe);
        opti_flip_pacer_shutdown(&pacer);
    }

    /* Part C (Catch #3): External FG (flip_got_va == 0) keeps Prism5 Flip Pacer in standby
     * ("standby (external FG active)") while Prism5 Upscaler remains active! */
    {
        OptiSharedState            *shm = opti_core_ipc_create();
        static OptiModuleBootstrap  boot;
        OptiRuntimeTelemetry tel;
        OptiConfig           cfg;

        assert(shm != NULL);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();

        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode  = (uint32_t)OPTI_FG_FSR3;
        opti_ipc_write_config(shm, &cfg);

        opti_bootstrap_init(&boot);
        boot.shared_state_va   = (uint64_t)(uintptr_t)shm;
        boot.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
        boot.dmem_total_bytes  = UINT64_C(13654) << 20;
        boot.dmem_budget_bytes = UINT64_C(1024) << 20;
        boot.flip_got_va       = 0u; /* Zeroed by module_inject external FG guard! */
        boot.orig_flip_va      = 0u;
        snprintf(boot.title_id, sizeof(boot.title_id), "PPSA38500");
        opti_profile_init(&boot.active_profile);

        assert(opti_module_host_start(&boot) == 0);
        assert(opti_module_host_tick() == 0);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.active_upscaler == (uint32_t)OPTI_UPSCALER_FSR31);
        assert(tel.flip_pacer_active == 0u);
        assert(tel.fg_buffers_registered == 0u);
        assert(strcmp(tel.fg_pacer_detail, "standby (external FG active)") == 0);

        opti_module_host_stop();
        opti_core_ipc_destroy(shm);
    }
}

typedef struct MockHeapSysCtx {
    int      fail_oom;
    uint32_t malloc_calls;
    uint32_t free_calls;
    uint32_t calloc_calls;
    uint32_t realloc_calls;
    uint32_t memalign_calls;
} MockHeapSysCtx;

static void *mock_heap_sys_malloc(size_t sz, void *ctx) {
    MockHeapSysCtx *c = (MockHeapSysCtx *)ctx;
    c->malloc_calls++;
    if (c->fail_oom) {
        return NULL;
    }
    return malloc(sz);
}

static void mock_heap_sys_free(void *p, void *ctx) {
    MockHeapSysCtx *c = (MockHeapSysCtx *)ctx;
    c->free_calls++;
    free(p);
}

static void *mock_heap_sys_calloc(size_t n, size_t sz, void *ctx) {
    MockHeapSysCtx *c = (MockHeapSysCtx *)ctx;
    c->calloc_calls++;
    if (c->fail_oom) {
        return NULL;
    }
    return calloc(n, sz);
}

static void *mock_heap_sys_realloc(void *p, size_t sz, void *ctx) {
    MockHeapSysCtx *c = (MockHeapSysCtx *)ctx;
    c->realloc_calls++;
    if (c->fail_oom) {
        return NULL;
    }
    return realloc(p, sz);
}

static int mock_heap_sys_memalign(void **memptr, size_t align, size_t sz, void *ctx) {
    MockHeapSysCtx *c = (MockHeapSysCtx *)ctx;
    c->memalign_calls++;
    if (c->fail_oom) {
        return 12;
    }
    return posix_memalign(memptr, align, sz);
}

typedef struct MockWorkerStackCtx {
    uint32_t alloc_calls;
    uint32_t free_calls;
} MockWorkerStackCtx;

static int mock_wstack_alloc(size_t bytes, void **va_out, int64_t *phys_out, void *ctx) {
    MockWorkerStackCtx *c = (MockWorkerStackCtx *)ctx;
    void               *p = malloc(bytes);
    if (!p) {
        return -1;
    }
    c->alloc_calls++;
    *va_out   = p;
    *phys_out = 0x1000000;
    return 0;
}

static void mock_wstack_free(void *va, int64_t phys, size_t bytes, void *ctx) {
    MockWorkerStackCtx *c = (MockWorkerStackCtx *)ctx;
    (void)phys;
    (void)bytes;
    c->free_calls++;
    free(va);
}

static OPTI_TEST_NOINLINE void test_module_compile_heap_and_worker_stack(void) {
    uint8_t             *backing;
    OptiModuleHeap       heap;
    OptiModuleHeapStats  st;
    MockHeapSysCtx       mctx;
    OptiModuleHeapSysOps sops;
    uint32_t             i;
    void                *first_32m = NULL;

    /* Allocate 64 MiB + 16 KiB backing buffer so inner 16 KiB alignment always keeps full 64 MiB */
    backing = (uint8_t *)malloc(OPTI_MOD_HEAP_TOTAL_BYTES + OPTI_MOD_HEAP_PAGE_SIZE);
    assert(backing != NULL);

    memset(&mctx, 0, sizeof(mctx));
    memset(&sops, 0, sizeof(sops));
    sops.sys_malloc         = mock_heap_sys_malloc;
    sops.sys_free           = mock_heap_sys_free;
    sops.sys_calloc         = mock_heap_sys_calloc;
    sops.sys_realloc        = mock_heap_sys_realloc;
    sops.sys_posix_memalign = mock_heap_sys_memalign;
    sops.ctx                = &mctx;

    assert(opti_mod_heap_init_buffer(&heap,
                                     backing,
                                     OPTI_MOD_HEAP_TOTAL_BYTES + OPTI_MOD_HEAP_PAGE_SIZE,
                                     OPTI_MOD_HEAP_LARGE_BYTES,
                                     &sops) == 0);

    /* 1. 20 sequential 32 MiB libps5vk compile-stack cycles: 100% reuse, 0 leak, 16 KiB aligned */
    for (i = 0u; i < 20u; ++i) {
        void *stk = opti_mod_heap_malloc(&heap, 32u * 1024u * 1024u);
        assert(stk != NULL);
        assert(((uintptr_t)stk & (OPTI_MOD_HEAP_PAGE_SIZE - 1u)) == 0u);
        assert((uint8_t *)stk >= heap.large_base &&
               (uint8_t *)stk + (32u * 1024u * 1024u) <= heap.large_base + heap.large_bytes);
        if (i == 0u) {
            first_32m = stk;
        } else {
            assert(stk == first_32m); /* Coalesced back to offset 0 every single cycle */
        }
        ((uint8_t *)stk)[0]                       = (uint8_t)(0xA0u + i);
        ((uint8_t *)stk)[32u * 1024u * 1024u - 1] = (uint8_t)(0x50u + i);
        opti_mod_heap_free(&heap, stk);
    }
    assert(mctx.malloc_calls == 0u && mctx.free_calls == 0u);
    opti_mod_heap_stats(&heap, &st);
    assert(st.large_live_count == 0u && st.large_live_bytes == 0u);
    assert(st.large_allocs == 20u && st.large_reuses == 19u);

    /* Aligned large allocation via posix_memalign (256 KiB aligned) + C11 aligned_alloc clamp */
    {
        void *ap = NULL;
        void *aa1;
        void *aa2;
        void *aa4;
        assert(opti_mod_heap_posix_memalign(&heap, &ap, 256u * 1024u, 512u * 1024u) == 0);
        assert(ap != NULL && (((uintptr_t)ap) & (256u * 1024u - 1u)) == 0u);
        opti_mod_heap_free(&heap, ap);
        /* Large-pool double-free MUST remain a harmless no-op */
        opti_mod_heap_free(&heap, ap);
        opti_mod_heap_stats(&heap, &st);
        assert(st.large_live_count == 0u && st.large_live_bytes == 0u);
        assert(opti_mod_heap_posix_memalign(&heap, &ap, 24u, 128u) == 22); /* EINVAL non-pow2 */

        /* C11 aligned_alloc permits 1/2/4-byte alignments (clamped to sizeof(void *)) */
        opti_mod_heap_scope(&heap, 1);
        aa1 = opti_mod_heap_aligned_alloc(&heap, 1u, 32u);
        aa2 = opti_mod_heap_aligned_alloc(&heap, 2u, 64u);
        aa4 = opti_mod_heap_aligned_alloc(&heap, 4u, 128u);
        assert(aa1 != NULL && aa2 != NULL && aa4 != NULL);
        assert(opti_mod_heap_aligned_alloc(&heap, 0u, 32u) == NULL);
        assert(opti_mod_heap_aligned_alloc(&heap, 3u, 32u) == NULL);
        opti_mod_heap_free(&heap, aa1);
        opti_mod_heap_free(&heap, aa2);
        opti_mod_heap_free(&heap, aa4);
        opti_mod_heap_scope(&heap, -1);
    }

    /* 2. Outside compile scope, small blocks pass through to system heap; foreign free forwarded */
    {
        void *sys_p = opti_mod_heap_malloc(&heap, 6800u);
        assert(sys_p != NULL && mctx.malloc_calls == 1u);
        assert((uint8_t *)sys_p < backing ||
               (uint8_t *)sys_p >= backing + OPTI_MOD_HEAP_TOTAL_BYTES + OPTI_MOD_HEAP_PAGE_SIZE);
        opti_mod_heap_free(&heap, sys_p);
        assert(mctx.free_calls == 1u);

        /* Foreign pointer allocated directly via system malloc (simulating strdup) */
        void *dup_p = malloc(128u);
        assert(dup_p != NULL);
        opti_mod_heap_free(&heap, dup_p);
        assert(mctx.free_calls == 2u);
    }

    /* 3. Inside compile scope, small blocks (16 B..200 KiB) use 28 MiB DM arena & auto-reset */
    {
        static const size_t k_sizes[7] = { 16u, 64u, 512u, 1024u, 6800u, 65536u, 200000u };
        void               *ptrs[7];
        const uint32_t      sys_before = mctx.malloc_calls;

        opti_mod_heap_scope(&heap, 1);
        for (i = 0u; i < 7u; ++i) {
            ptrs[i] = opti_mod_heap_malloc(&heap, k_sizes[i]);
            assert(ptrs[i] != NULL);
            assert((((uintptr_t)ptrs[i]) & 15u) == 0u);
            assert((uint8_t *)ptrs[i] >= heap.arena_base &&
                   (uint8_t *)ptrs[i] < heap.arena_base + heap.arena_bytes);
            memset(ptrs[i], (int)(0x30u + i), k_sizes[i]);
        }
        assert(mctx.malloc_calls == sys_before);
        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 7u && st.arena_live_bytes > 250000u);

        for (i = 0u; i < 7u; ++i) {
            opti_mod_heap_free(&heap, ptrs[i]);
        }
        opti_mod_heap_scope(&heap, -1);

        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 0u && st.arena_used_bytes == 0u && st.arena_resets >= 1u);
    }

    /* 3b. Arena double-free immunity (no free-list cycle, no live_count underflow, safe reuse) */
    {
        void          *p1;
        void          *p2;
        void          *p3;
        void          *p4;
        const uint32_t frees_before = mctx.free_calls;

        opti_mod_heap_scope(&heap, 1);
        p1 = opti_mod_heap_malloc(&heap, 128u);
        p2 = opti_mod_heap_malloc(&heap, 128u);
        assert(p1 != NULL && p2 != NULL && p1 != p2);
        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 2u);

        /* Free p1 twice while p2 stays live: second free MUST be a harmless no-op */
        opti_mod_heap_free(&heap, p1);
        opti_mod_heap_free(&heap, p1);
        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 1u);
        assert(mctx.free_calls == frees_before); /* Never forwarded DM pointer to system free */
        assert(opti_mod_heap_realloc(&heap, p1, 256u) == NULL); /* Freed header rejected */

        /* Re-allocating twice MUST pop p1 once (restoring live magic) then bump a fresh block */
        p3 = opti_mod_heap_malloc(&heap, 128u);
        p4 = opti_mod_heap_malloc(&heap, 128u);
        assert(p3 == p1 && p4 != NULL && p4 != p1 && p4 != p2);
        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 3u);

        opti_mod_heap_free(&heap, p2);
        opti_mod_heap_free(&heap, p3);
        opti_mod_heap_free(&heap, p4);
        opti_mod_heap_stats(&heap, &st);
        assert(st.arena_live_count == 0u && st.arena_used_bytes == 0u);
        {
            const uint32_t resets_after = st.arena_resets;
            /* Stale double-free after arena auto-reset MUST also be a harmless no-op */
            opti_mod_heap_free(&heap, p4);
            opti_mod_heap_stats(&heap, &st);
            assert(st.arena_live_count == 0u && st.arena_resets == resets_after);
            assert(mctx.free_calls == frees_before);
        }
        opti_mod_heap_scope(&heap, -1);
    }

    /* 4. Cross-domain realloc (arena -> arena -> large -> arena) preserving exact payload bytes */
    {
        uint8_t *p;
        opti_mod_heap_scope(&heap, 1);
        p = (uint8_t *)opti_mod_heap_malloc(&heap, 128u);
        assert(p != NULL);
        for (i = 0u; i < 128u; ++i) { p[i] = (uint8_t)(i ^ 0x5Au); }

        /* Grow within arena */
        p = (uint8_t *)opti_mod_heap_realloc(&heap, p, 4096u);
        assert(p != NULL && p >= heap.arena_base && p < heap.arena_base + heap.arena_bytes);
        for (i = 0u; i < 128u; ++i) { assert(p[i] == (uint8_t)(i ^ 0x5Au)); }

        /* Promote arena -> large pool (>= 256 KiB) */
        p = (uint8_t *)opti_mod_heap_realloc(&heap, p, 512u * 1024u);
        assert(p != NULL && p >= heap.large_base && p < heap.large_base + heap.large_bytes);
        for (i = 0u; i < 128u; ++i) { assert(p[i] == (uint8_t)(i ^ 0x5Au)); }

        /* Demote large pool -> arena (< 256 KiB) */
        p = (uint8_t *)opti_mod_heap_realloc(&heap, p, 256u);
        assert(p != NULL && p >= heap.arena_base && p < heap.arena_base + heap.arena_bytes);
        for (i = 0u; i < 128u; ++i) { assert(p[i] == (uint8_t)(i ^ 0x5Au)); }

        opti_mod_heap_free(&heap, p);
        opti_mod_heap_scope(&heap, -1);
    }

    /* 5. Automatic OOM fallback when system heap refuses small malloc/calloc outside compile scope */
    {
        uint8_t       *a;
        uint8_t       *b;
        const uint32_t frees_before = mctx.free_calls;

        mctx.fail_oom = 1;
        a = (uint8_t *)opti_mod_heap_malloc(&heap, 6800u);
        b = (uint8_t *)opti_mod_heap_calloc(&heap, 100u, 64u);
        assert(a != NULL && b != NULL);
        assert(a >= heap.arena_base && a < heap.arena_base + heap.arena_bytes);
        assert(b >= heap.arena_base && b < heap.arena_base + heap.arena_bytes);
        for (i = 0u; i < 6400u; ++i) { assert(b[i] == 0u); }
        opti_mod_heap_stats(&heap, &st);
        assert(st.oom_fallbacks >= 2u);

        opti_mod_heap_free(&heap, a);
        opti_mod_heap_free(&heap, b);
        assert(mctx.free_calls == frees_before); /* Never forwarded DM pointers to system free */
        mctx.fail_oom = 0;
    }

    /* 6. Safe teardown guardrail: refuse unmap while any DM allocation is still live */
    {
        void *live_p;
        opti_mod_heap_scope(&heap, 1);
        live_p = opti_mod_heap_malloc(&heap, 1024u);
        opti_mod_heap_scope(&heap, -1);
        assert(live_p != NULL);
        assert(opti_mod_heap_shutdown_instance(&heap) != 0);
        opti_mod_heap_stats(&heap, &st);
        assert(st.skipped_unmap_live == 1u && st.accepting == 0u);
        /* Late free still succeeds safely, then shutdown finishes cleanly */
        opti_mod_heap_free(&heap, live_p);
        assert(opti_mod_heap_shutdown_instance(&heap) == 0);
    }

    free(backing);

    /* 7. Dedicated 2 MiB worker stack detach lifetime safety (from_worker_thread=1 vs 0) */
    {
        OptiWorkerStack    ws;
        MockWorkerStackCtx wctx;
        OptiWorkerStackOps wops;

        memset(&wctx, 0, sizeof(wctx));
        memset(&wops, 0, sizeof(wops));
        wops.alloc_stack = mock_wstack_alloc;
        wops.free_stack  = mock_wstack_free;
        wops.ctx         = &wctx;

        assert(opti_worker_stack_alloc(&ws, OPTI_MOD_HEAP_WORKER_STACK_BYTES,
                                       0u, 0u, 0u, 0u, &wops) == 0);
        assert(ws.active == 1u && ws.va != NULL && wctx.alloc_calls == 1u);

        /* Detaching from worker thread itself MUST NOT unmap its own stack! */
        assert(opti_worker_stack_release(&ws, 1) == 0);
        assert(ws.active == 1u && ws.va != NULL && wctx.free_calls == 0u);

        /* External teardown after pthread_join unmaps cleanly */
        assert(opti_worker_stack_release(&ws, 0) == 1);
        assert(ws.active == 0u && ws.va == NULL && wctx.free_calls == 1u);
    }

    /* 8. Wave 1 adaptive DMEM compile heap tier selection & idle trim safety */
    {
        size_t total_b = 0u, large_b = 0u;
        /* Unknown free -> full 64 MiB */
        assert(opti_module_heap_select_tier(0u, 0, &total_b, &large_b) == 64u);
        assert(total_b == OPTI_MOD_HEAP_TOTAL_BYTES && large_b == OPTI_MOD_HEAP_LARGE_BYTES);
        /* Abundant >= 450 MiB -> 64 MiB */
        assert(opti_module_heap_select_tier(UINT64_C(512) << 20, 1, &total_b, &large_b) == 64u);
        assert(total_b == OPTI_MOD_HEAP_TOTAL_BYTES && large_b == OPTI_MOD_HEAP_LARGE_BYTES);
        /* Tight Base PS5 160..449 MiB -> 40 MiB compact (32 large + 8 arena) */
        assert(opti_module_heap_select_tier(UINT64_C(240) << 20, 1, &total_b, &large_b) == 40u);
        assert(total_b == OPTI_MOD_HEAP_COMPACT_TOTAL_BYTES &&
               large_b == OPTI_MOD_HEAP_COMPACT_LARGE_BYTES);
        /* Critical < 160 MiB -> 0 (system heap fallback) */
        assert(opti_module_heap_select_tier(UINT64_C(120) << 20, 1, &total_b, &large_b) == 0u);
        assert(total_b == 0u && large_b == 0u);

        /* Idle trim refuses while compile_scope > 0 or any large/arena block is live,
         * and trims cleanly returning trimmed bytes when completely idle! */
        {
            const size_t   backing_sz = 4u * 1024u * 1024u;
            uint8_t       *buf        = (uint8_t *)calloc(1u, backing_sz);
            OptiModuleHeap h2;
            size_t         trimmed    = 0u;
            void          *lp;
            void          *sp;
            assert(buf != NULL);
            assert(opti_mod_heap_init_buffer(&h2, buf, backing_sz, 2u * 1024u * 1024u, &sops) == 0);

            /* Refuses during compile_scope */
            opti_mod_heap_scope(&h2, 1);
            assert(opti_mod_heap_trim_idle_instance(&h2, &trimmed) == 0 && trimmed == 0u);
            sp = opti_mod_heap_malloc(&h2, 128u);
            assert(sp != NULL);
            opti_mod_heap_scope(&h2, -1);

            /* Refuses while arena block is live */
            assert(opti_mod_heap_trim_idle_instance(&h2, &trimmed) == 0);
            opti_mod_heap_free(&h2, sp);

            /* Refuses while large block is live */
            lp = opti_mod_heap_malloc(&h2, 512u * 1024u);
            assert(lp != NULL);
            assert(opti_mod_heap_trim_idle_instance(&h2, &trimmed) == 0);
            opti_mod_heap_free(&h2, lp);

            /* Idle: trims cleanly and subsequent allocations fall back to sys ops seamlessly */
            assert(opti_mod_heap_trim_idle_instance(&h2, &trimmed) == 1);
            assert(trimmed == backing_sz && h2.ready == 0u && h2.chunk_base == NULL);
            sp = opti_mod_heap_malloc(&h2, 64u);
            assert(sp != NULL);
            opti_mod_heap_free(&h2, sp);
            free(buf);
        }
    }
}

static volatile uint32_t *g_mock_vo_sub_label_ptr    = NULL;
static uint32_t           g_mock_vo_sub_calls        = 0u;
static uint32_t           g_mock_vo_sub_last_words   = 0u;
static uint32_t           g_mock_vo_sub_last_lbl     = 0u;
static uint32_t           g_mock_vo_suspend_calls    = 0u;
static OptiFlipPacer     *g_mock_vo_suspend_pacer    = NULL;
static int                g_mock_vo_suspend_set_stop = 0;

static int32_t mock_agc_submit_dcb_ok(const OptiAgcSubmitDesc *desc) {
    if (!desc || !desc->words || desc->word_count < 8u) {
        return -1;
    }
    g_mock_vo_sub_calls++;
    g_mock_vo_sub_last_words = desc->word_count;
    /* Closing 8-word EOP RELEASE_MEM packet MUST flush GL2_WB|GL2_INV and write label_val at -3 */
    assert(desc->words[desc->word_count - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR);
    assert(desc->words[desc->word_count - 7u] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD);
    g_mock_vo_sub_last_lbl = desc->words[desc->word_count - 3u];
    if (g_mock_vo_sub_label_ptr) {
        __atomic_store_n(g_mock_vo_sub_label_ptr, g_mock_vo_sub_last_lbl, __ATOMIC_RELEASE);
    }
    return 0;
}

static int32_t mock_agc_suspend_point_ok(void) {
    g_mock_vo_suspend_calls++;
    if (g_mock_vo_suspend_pacer) {
        /* Must NEVER block inside agc_suspend_point while holding swap_fg_readers/vo_submit_pending */
        assert(__atomic_load_n(&g_mock_vo_suspend_pacer->swap_fg_readers, __ATOMIC_SEQ_CST) == 0);
        assert(__atomic_load_n(&g_mock_vo_suspend_pacer->vo_submit_pending, __ATOMIC_SEQ_CST) == 0);
        assert(__atomic_load_n(&g_mock_vo_suspend_pacer->last_fg_gpu_label, __ATOMIC_SEQ_CST) != 0u);
        if (g_mock_vo_suspend_set_stop) {
            __atomic_store_n(&g_mock_vo_suspend_pacer->stop_flag, 1, __ATOMIC_RELEASE);
        }
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_wave1_vo_submit_flip_fg(unsigned dual) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps    ops;
    OptiFlipPacerStats  st;
    OptiVideoOutBuffer  game_bufs[2];
    OptiGfx10Desc       swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc       sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t             gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint32_t            hdr_fmt = 0x80002200u;
    volatile uint32_t   gpu_label = 0u;
    uint32_t            sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
    int32_t             sstart = 0;
    uint8_t             shdr = 0u;
    uint32_t            blk_words[128];
    uint32_t            c, par;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    g_mock_vo.busy_buf_once = -1;
    g_mock_vo.current_buf   = -1;
    g_mock_vo.now_ns        = UINT64_C(2000000000);
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_mock_vo_sub_label_ptr    = &gpu_label;
    g_mock_vo_sub_calls        = 0u;
    g_mock_vo_sub_last_words   = 0u;
    g_mock_vo_sub_last_lbl     = 0u;
    g_mock_vo_suspend_calls    = 0u;
    g_mock_vo_suspend_pacer    = &pacer;
    g_mock_vo_suspend_set_stop = 0;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_is_agc_dcb = dual != 0;
    cfg.pbz_base = dual == 1;
    cfg.pbz_pro = dual == 2;
    cfg.crimson_base = dual == 3;
    if (dual) {
        cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        cfg.orig_alt_vo_flip_va = (uint64_t)(uintptr_t)mock_vo_submit_flip;
    }
    cfg.spawn_thread    = 0u;
    cfg.gpu_label_va    = (uint64_t)(uintptr_t)&gpu_label;

    memset(&ops, 0, sizeof(ops));
    ops.agc_submit_dcb        = mock_agc_submit_dcb_ok;
    ops.agc_suspend_point     = mock_agc_suspend_point_ok;
    ops.vo_submit_flip        = mock_vo_submit_flip;
    ops.vo_get_flip_status    = mock_vo_get_flip_status;
    ops.vo_wait_vblank        = mock_vo_wait_vblank;
    ops.vo_set_flip_rate      = mock_vo_set_flip_rate;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;
    ops.now_ns                = mock_vo_now_ns;
    ops.sleep_us              = mock_vo_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x500000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x502000000ULL; /* 32 MiB stride -> 4K */
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                              swap_descs, sc_descs, gen_bufs,
                                              &sw, &sh, &shdr) == 1);
    assert(scnt == 2u && gen_bufs[0] == 10 && gen_bufs[1] == 11 &&
           gen_bufs[2] == 12 && gen_bufs[3] == 13 &&
           gen_bufs[4] == 14 && gen_bufs[5] == 15);

    /* Load x2 swapchain blocks with owned real_copy (par0:[gen0, real=gen1], par1:[gen2, real=gen3]) */
    for (c = 0u; c < 32u; ++c) { blk_words[c] = OPTI_PM4_NOP1; }
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (c = 0u; c < scnt; ++c) {
        const uint32_t prev = (c + scnt - 1u) % scnt;
        for (par = 0u; par < OPTI_FLIP_SWAP_FG_PARITIES; ++par) {
            opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, par, (int32_t)prev,
                                                  gen_bufs[par * 2u], -1, gen_bufs[par * 2u + 1u],
                                                  blk_words, 32u);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0xABCDu, NULL, NULL, 1u);

    if (dual) {
        assert(pacer.reg_handle == 9);
        opti_flip_pacer_on_agc_set_flip(&pacer, NULL, 7, 0, 1, 0, 0);
        assert(g_mock_vo.orig_calls == 1 && !pacer.pub_seq);
    }
    /* Frame 1 (cur=0): first real frame handoff */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 500) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 0u);

    /* Frame 2 (cur=1): submits DCB via agc_submit_dcb, waits label, flips gen[0] + owned real=gen[1]! */
    g_mock_vo.submitted_count = 0u;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 501) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 1u && g_mock_vo_suspend_calls == (dual ? 0u : 1u));
    assert(g_mock_vo_sub_last_words > 40u && g_mock_vo_sub_last_lbl == 1u);
    assert(g_mock_vo.submitted_count == 2u);
    assert(g_mock_vo.submitted_bufs[0] == gen_bufs[0] && g_mock_vo.submitted_bufs[1] == gen_bufs[1]); /* Owned real_copy! */

    if (dual) {
        assert(!pacer.ring_prod_lock && pacer.stat_fg_presented == 1);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_mock_sc.free_count == g_mock_sc.alloc_count);
        g_mock_vo_suspend_pacer = NULL;
        g_mock_vo_sub_label_ptr = NULL;
        return;
    }
    /* Frame 3 (cur=0): ping-pongs to gen[2] + owned real=gen[3] (NEVER flips game_buf 0/1!) */
    g_mock_vo.submitted_count = 0u;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 502) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 2u && g_mock_vo_suspend_calls == 2u);
    assert(g_mock_vo.submitted_count == 2u);
    assert(g_mock_vo.submitted_bufs[0] == gen_bufs[2] && g_mock_vo.submitted_bufs[1] == gen_bufs[3]);

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.fg_flips_presented == 2u && st.real_flips_presented == 3u && st.flip_fg_injected == 2u);

    /* Frame 4 (cur=1): Rest Mode pause AFTER enqueue MUST bail worker submit to safe real passthrough */
    g_mock_vo.submitted_count = 0u;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 503) == 0);
    assert(__atomic_load_n(&pacer.vo_submit_pending, __ATOMIC_SEQ_CST) == 1);
    opti_flip_pacer_pause(&pacer);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 2u); /* ZERO GPU submit while paused! */
    assert(__atomic_load_n(&pacer.vo_submit_pending, __ATOMIC_SEQ_CST) == 0);
    assert(g_mock_vo.submitted_count == 1u && g_mock_vo.submitted_bufs[0] == 1);
    opti_flip_pacer_resume(&pacer);

    /* Post-resume warmup handoff (resume clears prev_game_buf to -1) */
    g_mock_vo.submitted_count = 0u;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 504) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 2u);

    /* Frame 5 (cur=0): stop_flag during label wait MUST return timed-out (1) and skip unready FG flip */
    g_mock_vo.submitted_count  = 0u;
    g_mock_vo_sub_label_ptr    = NULL; /* Leave label unretired */
    g_mock_vo_suspend_set_stop = 1;    /* Trip stop_flag right before pacer_wait_gpu_label_at() */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 505) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_mock_vo_sub_calls == 3u);
    assert(g_mock_vo.submitted_count == 1u && g_mock_vo.submitted_bufs[0] == 0); /* Real-only, no blank FG */
    assert(__atomic_load_n(&pacer.stat_label_timeouts, __ATOMIC_RELAXED) == 0u);
    assert(__atomic_load_n(&pacer.gpu_fault_paused, __ATOMIC_ACQUIRE) == 0);
    __atomic_store_n(&gpu_label, g_mock_vo_sub_last_lbl, __ATOMIC_RELEASE);
    g_mock_vo_suspend_set_stop = 0;
    g_mock_vo_suspend_pacer    = NULL;

    /* Clean shutdown frees BOTH 4 scanout bufs AND 2 lazy DM staging bufs (zero leak!) */
    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == OPTI_FLIP_SCANOUT_COUNT + OPTI_FLIP_VO_SUBMIT_SLOTS);
    assert(g_mock_sc.free_count == g_mock_sc.alloc_count);
    g_mock_vo_sub_label_ptr = NULL;
}

/* =========================================================================
 * VSYNC Back-to-Back Submit, Owned-Scanout Real-Flip Fallback & Strict FIFO
 * Drain Before Passthrough (eliminates "cofanie klatki" & UE5 boot deadlock)
 * ========================================================================= */
typedef struct FifoOrderEnv {
    pthread_mutex_t mu;
    int32_t         reject_buf_id;
    int32_t         sub_bufs[32];
    int64_t         sub_args[32];
    uint64_t        sub_ts[32];
    uint32_t        sub_count;
    volatile uint32_t gpu_label;
    uint64_t        fake_now_ns;
    int             use_real_clock;
} FifoOrderEnv;

static FifoOrderEnv g_fifo_env;

static uint64_t mock_fifo_now_ns(void *ctx) {
    (void)ctx;
    if (g_fifo_env.use_real_clock) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
    return g_fifo_env.fake_now_ns;
}

static void mock_fifo_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    if (g_fifo_env.use_real_clock) {
        struct timespec ts;
        ts.tv_sec  = (time_t)(us / 1000000u);
        ts.tv_nsec = (long)((us % 1000000u) * 1000u);
        (void)nanosleep(&ts, NULL);
    } else {
        g_fifo_env.fake_now_ns += (uint64_t)us * UINT64_C(1000);
    }
}

static int32_t mock_fifo_submit_flip(int32_t handle, int32_t buf_idx, int32_t mode, int64_t arg) {
    (void)handle; (void)mode;
    if (g_fifo_env.reject_buf_id >= 0 && buf_idx == g_fifo_env.reject_buf_id) {
        return -1; /* Non-busy VideoOut rejection (e.g. separate set unavailable on splash screen) */
    }
    pthread_mutex_lock(&g_fifo_env.mu);
    if (g_fifo_env.sub_count < 32u) {
        g_fifo_env.sub_bufs[g_fifo_env.sub_count] = buf_idx;
        g_fifo_env.sub_args[g_fifo_env.sub_count] = arg;
        g_fifo_env.sub_ts[g_fifo_env.sub_count]   = mock_fifo_now_ns(NULL);
        g_fifo_env.sub_count++;
    }
    pthread_mutex_unlock(&g_fifo_env.mu);
    return 0;
}

static uint64_t mock_fifo_orig_agc_flip(void *dcb, int32_t h, int32_t buf,
                                        int32_t mode, int64_t arg, uint64_t r9) {
    (void)dcb; (void)h; (void)mode; (void)r9;
    pthread_mutex_lock(&g_fifo_env.mu);
    if (g_fifo_env.sub_count < 32u) {
        g_fifo_env.sub_bufs[g_fifo_env.sub_count] = buf;
        g_fifo_env.sub_args[g_fifo_env.sub_count] = arg;
        g_fifo_env.sub_ts[g_fifo_env.sub_count]   = mock_fifo_now_ns(NULL);
        g_fifo_env.sub_count++;
    }
    pthread_mutex_unlock(&g_fifo_env.mu);
    return 1u;
}

static uint32_t *mock_fifo_agc_release_mem(void *cb, uint8_t ev, int16_t ctrl, uint64_t a,
                                           int8_t b, void *va, uint32_t dsel, uint64_t data,
                                           uint16_t x, uint16_t g, int8_t y, int32_t z) {
    static uint32_t dummy_pkt[8];
    (void)cb; (void)ev; (void)ctrl; (void)a; (void)b; (void)dsel; (void)x; (void)g; (void)y; (void)z;
    if (!g_fifo_env.use_real_clock && va != NULL) {
        __atomic_store_n((volatile uint32_t *)va, (uint32_t)data, __ATOMIC_RELEASE);
    }
    return dummy_pkt;
}

static void *mock_delayed_gpu_retire_thread(void *arg) {
    uint32_t target = *(uint32_t *)arg;
    struct timespec ts = { 0, 8000000L }; /* 8 ms simulated GPU frame completion */
    (void)nanosleep(&ts, NULL);
    __atomic_store_n(&g_fifo_env.gpu_label, target, __ATOMIC_RELEASE);
    return NULL;
}

static OPTI_TEST_NOINLINE void test_vsync_backtoback_fallback_and_fifo_drain(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    OptiFlipPacerStats   st;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    OptiGfx10Desc        swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc        sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t              gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    uint32_t             sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
    int32_t              sstart = 0;
    uint8_t              shdr = 0u;
    uint32_t             blk_words[32];
    uint32_t             dcb_buf[256];
    OptiAgcCbHead        cb;
    uint32_t             c, par;

    memset(&g_fifo_env, 0, sizeof(g_fifo_env));
    pthread_mutex_init(&g_fifo_env.mu, NULL);
    g_fifo_env.reject_buf_id  = -1;
    g_fifo_env.fake_now_ns    = UINT64_C(20000000000);
    g_fifo_env.use_real_clock = 0;
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));

    memset(&cfg, 0, sizeof(cfg));
    cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_fifo_orig_agc_flip;
    cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_fifo_env.gpu_label;
    cfg.flip_is_agc_dcb       = 1u;
    cfg.hdmi_120hz_boot_state = 0u; /* 60 Hz display */

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = mock_fifo_agc_release_mem;
    ops.agc_cb_nop            = mock_vo_agc_cb_nop;
    ops.vo_submit_flip        = mock_fifo_submit_flip;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;
    ops.now_ns                = mock_fifo_now_ns;
    ops.sleep_us              = mock_fifo_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x500000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x502000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                              swap_descs, sc_descs, gen_bufs,
                                              &sw, &sh, &shdr) == 1);
    for (c = 0u; c < 32u; ++c) { blk_words[c] = OPTI_PM4_NOP1; }
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (c = 0u; c < scnt; ++c) {
        const uint32_t prev = (c + scnt - 1u) % scnt;
        for (par = 0u; par < OPTI_FLIP_SWAP_FG_PARITIES; ++par) {
            opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, par, (int32_t)prev,
                                                  gen_bufs[par * 2u], -1, gen_bufs[par * 2u + 1u],
                                                  blk_words, 32u);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x1111u, NULL, NULL, 1u);

    cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[256]; cb.down = &dcb_buf[256];

    /* 1. 60 Hz VSYNC back-to-back submit: ZERO 15.5 ms software sleep between gen[0] and real=gen[1]! */
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 10, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    g_fifo_env.sub_count = 0u;
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 11, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_fifo_env.sub_count == 2u);
    assert(g_fifo_env.sub_bufs[0] == gen_bufs[0] && g_fifo_env.sub_bufs[1] == gen_bufs[1]);
    assert(g_fifo_env.sub_ts[1] == g_fifo_env.sub_ts[0]); /* ZERO 15.5 ms gap sleep on 60 Hz VSYNC! */

    /* 1b. Non-VSYNC immediate mode (flip_mode == 0) STILL applies software vblank spacing */
    g_fifo_env.sub_count = 0u;
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 0, 12, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_fifo_env.sub_count == 2u);
    assert(g_fifo_env.sub_bufs[0] == gen_bufs[2] && g_fifo_env.sub_bufs[1] == gen_bufs[3]);
    assert(g_fifo_env.sub_ts[1] > g_fifo_env.sub_ts[0]);

    /* 2. Mandatory game_buf_idx fallback when owned real_present_idx is rejected by VideoOut! */
    g_fifo_env.reject_buf_id = gen_bufs[1]; /* Reject owned real buffer on next pair [gen0, gen1] */
    g_fifo_env.sub_count     = 0u;
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 13, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_fifo_env.sub_count == 2u);
    assert(g_fifo_env.sub_bufs[0] == gen_bufs[0]);
    assert(g_fifo_env.sub_bufs[1] == 1 && g_fifo_env.sub_args[1] == 13); /* Fell back to game_buf 1! */
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(pacer.lag_paused == 1);
    assert(strcmp(st.detail, "auto-paused (scanout fallback)") == 0);
    g_fifo_env.reject_buf_id = -1;
    opti_flip_pacer_clear_auto_pause(&pacer);

    /* 3. Strict multi-threaded FIFO drain before orig_fn passthrough (ZERO N+2 -> N jumps!) */
    opti_flip_pacer_shutdown(&pacer);
    g_fifo_env.use_real_clock = 1;
    g_fifo_env.gpu_label      = 0u;
    g_fifo_env.sub_count      = 0u;
    cfg.spawn_thread          = 1u;
    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    {
        pthread_t retire_th;
        uint32_t  target_lbl;

        /* Enqueue Frame 100 and Frame 101 while GPU label hasn't retired yet */
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 100, 0) != 0u);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 101, 0) != 0u);
        target_lbl = pacer.label_counter;

        /* Retire GPU labels after 8 ms on background thread; disable FG immediately on render thread
         * so Frame 102 enters passthrough -> MUST drain 100 & 101 BEFORE calling orig_fn(102)! */
        assert(pthread_create(&retire_th, NULL, mock_delayed_gpu_retire_thread, &target_lbl) == 0);
        opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X2, 0);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 102, 0) != 0u);
        assert(pthread_join(retire_th, NULL) == 0);

        /* Verify strict chronological ordering: 100 -> 101 -> 102 (NEVER 102 before 100/101!) */
        pthread_mutex_lock(&g_fifo_env.mu);
        assert(g_fifo_env.sub_count >= 3u);
        assert(g_fifo_env.sub_args[g_fifo_env.sub_count - 3u] == 100);
        assert(g_fifo_env.sub_args[g_fifo_env.sub_count - 2u] == 101);
        assert(g_fifo_env.sub_args[g_fifo_env.sub_count - 1u] == 102);
        pthread_mutex_unlock(&g_fifo_env.mu);
    }

    opti_flip_pacer_shutdown(&pacer);
    pthread_mutex_destroy(&g_fifo_env.mu);
}

/* =========================================================================
 * 120 Hz VRR Smooth Pacing, 6-Buf Disjoint Rotations + Per-Buffer Release,
 * Drift-Free Anti-Lag due_flip, & Graceful 3..5 Backlog Catch-Up
 * ========================================================================= */
typedef struct VrrTestEnv {
    uint32_t       tail_sleeps;
    uint32_t       late_wake;
    uint64_t       now_ns;
    int32_t        cur_disp;
    int32_t        pending;
    int32_t        last_rate;
    uint32_t       sub_count;
    int32_t        sub_bufs[32];
    uint64_t       sub_ts[32];
    uint64_t       in_use_after_first_gen;
    OptiFlipPacer *watch_pacer;
    int32_t        watch_buf_slot;
    uint32_t       vblank_step_ns;
    volatile uint32_t gpu_label;
} VrrTestEnv;

static VrrTestEnv g_vrr_env;

static uint64_t mock_vrr_now_ns(void *ctx) {
    (void)ctx;
    return g_vrr_env.now_ns;
}

static void mock_vrr_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    if (us == 1250u) g_vrr_env.tail_sleeps++;
    if (g_vrr_env.late_wake == 1u && g_vrr_env.sub_count == 1u && us < 2000u) {
        g_vrr_env.now_ns += UINT64_C(1250000);
        g_vrr_env.late_wake = 2u;
    }
    g_vrr_env.now_ns += (uint64_t)us * UINT64_C(1000);
}

static int32_t mock_vrr_wait_vblank(int32_t handle) {
    (void)handle;
    g_vrr_env.now_ns += (g_vrr_env.vblank_step_ns > 0u) ? (uint64_t)g_vrr_env.vblank_step_ns
                                                        : UINT64_C(8341666);
    return 0;
}

static int32_t mock_vrr_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle;
    g_vrr_env.last_rate = rate;
    return 0;
}

static int32_t mock_vrr_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_vrr_env.pending) << 32;
    st[7] = (uint64_t)(uint32_t)g_vrr_env.cur_disp;
    return 0;
}

static int32_t mock_vrr_submit_flip(int32_t handle, int32_t buf_idx, int32_t mode, int64_t arg) {
    (void)handle; (void)mode; (void)arg;
    if (g_vrr_env.sub_count < 32u) {
        g_vrr_env.sub_bufs[g_vrr_env.sub_count] = buf_idx;
        g_vrr_env.sub_ts[g_vrr_env.sub_count]   = g_vrr_env.now_ns;
        g_vrr_env.sub_count++;
    }
    if (g_vrr_env.watch_pacer != NULL && g_vrr_env.watch_buf_slot >= 0 &&
        g_vrr_env.sub_count == 2u) {
        /* Read gen_buf_in_use_seq of gen0 BEFORE gen1 finishes -> must already be CAS-released to 0! */
        g_vrr_env.in_use_after_first_gen = __atomic_load_n(
            &g_vrr_env.watch_pacer->gen_buf_in_use_seq[g_vrr_env.watch_buf_slot],
            __ATOMIC_ACQUIRE);
    }
    g_vrr_env.cur_disp = buf_idx;
    return 0;
}

static uint32_t *mock_vrr_release_mem(void *cb, uint8_t ev, int16_t ctrl, uint64_t a,
                                      int8_t b, void *va, uint32_t dsel, uint64_t data,
                                      uint16_t x, uint16_t g, int8_t y, int32_t z) {
    static uint32_t pkt[8];
    (void)cb; (void)ev; (void)ctrl; (void)a; (void)b; (void)dsel; (void)x; (void)g; (void)y; (void)z;
    if (ev == 40u && va != NULL) {
        __atomic_store_n((volatile uint32_t *)va, (uint32_t)data, __ATOMIC_RELEASE);
    }
    return pkt;
}

static OPTI_TEST_NOINLINE void test_vrr_120hz_pacing_6buf_disjoint_antilag_due_flip_and_catchup(void) {
    static OptiFlipPacer   pacer;
    static OptiGpuPipeline pipe;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiFlipPacerStats     st;
    OptiDmemSnapshot       dmem;
    OptiConfig             ocfg;
    OptiVideoOutBuffer     game_bufs[3];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint32_t               dcb_buf[2048];
    OptiAgcCbHead          cb;
    uint32_t               i;

    opti_fg_backend_register_builtins();

    /* 1. 120 Hz VRR sub-frame spacing: 30->60 x2 (16.68 ms), 30->90 x3 (11.12 ms),
     *    40->120 x3 (8.34 ms), AND 60 Hz 30->60 x2 (0 ms VSYNC back-to-back)! */
    {
        static const struct {
            uint32_t hz;
            uint32_t mult;
            int32_t  raw_rate;
            uint64_t expect_min_ns;
            uint64_t expect_max_ns;
        } k_modes[5] = {
            { 120u, OPTI_FG_MULT_X2, 3, UINT64_C(16600000), UINT64_C(16720000) }, /* 30->60 x2 */
            { 120u, OPTI_FG_MULT_X3, 3, UINT64_C(11080000), UINT64_C(11160000) }, /* 30->90 x3 */
            { 120u, OPTI_FG_MULT_X3, 2, UINT64_C( 8300000), UINT64_C( 8360000) }, /* 40->120 x3 */
            {  60u, OPTI_FG_MULT_X2, 1, UINT64_C(       0), UINT64_C(       0) }, /* 60 Hz VSYNC = 0 sleep */
            { 120u, OPTI_FG_MULT_X3, 2, UINT64_C(8300000), UINT64_C(8360000) } /* late wake */
        };
        uint32_t m;
        for (m = 0u; m < 5u; ++m) {
            uint32_t blk_words[32];
            uint32_t c;
            memset(&g_vrr_env, 0, sizeof(g_vrr_env));
            memset(&g_mock_sc, 0, sizeof(g_mock_sc));
            g_vrr_env.now_ns         = UINT64_C(5000000000);
            g_vrr_env.cur_disp       = -1;
            g_vrr_env.vblank_step_ns = (k_modes[m].hz >= 100u) ? 8341666u : 16683333u;

            memset(&fpc, 0, sizeof(fpc));
            fpc.gpu_label_va          = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
            fpc.flip_is_agc_dcb       = 1u;
            fpc.hdmi_120hz_boot_state = (k_modes[m].hz >= 100u) ? 1u : 0u;
            fpc.mem_budget_bytes      = UINT64_C(256) << 20;

            memset(&fpo, 0, sizeof(fpo));
            fpo.agc_release_mem       = mock_vrr_release_mem;
            fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
            fpo.vo_submit_flip        = mock_vrr_submit_flip;
            fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
            fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
            fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
            fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
            fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
            fpo.dmem_alloc            = mock_sc_dmem_alloc;
            fpo.dmem_free             = mock_sc_dmem_free;
            fpo.now_ns                = mock_vrr_now_ns;
            fpo.sleep_us              = mock_vrr_sleep_us;

            assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
            opti_flip_pacer_set_enabled(&pacer, 1, k_modes[m].mult, 0);
            (void)opti_flip_pacer_on_set_flip_rate(&pacer, 9, k_modes[m].raw_rate);
            assert(pacer.game_raw_flip_rate == k_modes[m].raw_rate);

            memset(game_bufs, 0, sizeof(game_bufs));
            game_bufs[0].data = (void *)(uintptr_t)0x700000000ULL;
            game_bufs[1].data = (void *)(uintptr_t)0x702000000ULL;
            memset(attr80, 0, sizeof(attr80));
            memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
            assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);

            for (c = 0u; c < 32u; ++c) { blk_words[c] = OPTI_PM4_NOP1; }
            opti_flip_pacer_begin_swap_fg_update(&pacer);
            for (c = 0u; c < 2u; ++c) {
                const int32_t prev = (int32_t)(c ^ 1u);
                if (k_modes[m].mult == OPTI_FG_MULT_X3) {
                    opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, 0u, prev, 10, 11, 12, blk_words, 32u);
                    opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, 1u, prev, 13, 14, 15, blk_words, 32u);
                } else {
                    opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, 0u, prev, 10, -1, 11, blk_words, 32u);
                    opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, 1u, prev, 12, -1, 13, blk_words, 32u);
                    opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, 2u, prev, 14, -1, 15, blk_words, 32u);
                }
            }
            opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                                  k_modes[m].mult, 0x2222u, NULL, NULL, 1u);

            cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[2048]; cb.down = &dcb_buf[2048];
            cb.up     = &dcb_buf[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 10, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);

            g_vrr_env.sub_count = 0u;
            g_vrr_env.tail_sleeps = 0u;
            g_vrr_env.late_wake = m == 4u;
            g_vrr_env.now_ns   += UINT64_C(34000000); /* Advance past base period so worker pacing is isolated */
            cb.up               = &dcb_buf[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 11, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);

            /* The stationary mock clock converts the final spin into a sleep.
             * Two generated frames have two timed gaps. 60 Hz VSYNC has none. */
            if (m == 4u) {
                assert(g_vrr_env.late_wake == 2u);
            } else {
                assert(g_vrr_env.tail_sleeps == (k_modes[m].hz < 100u ? 0u : k_modes[m].mult - 1u));
            }
            if (k_modes[m].mult == OPTI_FG_MULT_X3) {
                const uint64_t g01 = g_vrr_env.sub_ts[1] - g_vrr_env.sub_ts[0];
                const uint64_t g1r = g_vrr_env.sub_ts[2] - g_vrr_env.sub_ts[1];
                assert(g_vrr_env.sub_count == 3u);
                assert(g01 >= k_modes[m].expect_min_ns && g01 <= k_modes[m].expect_max_ns);
                assert(g1r >= k_modes[m].expect_min_ns && g1r <= k_modes[m].expect_max_ns);
            } else {
                const uint64_t g0r = g_vrr_env.sub_ts[1] - g_vrr_env.sub_ts[0];
                assert(g_vrr_env.sub_count == 2u);
                assert(g0r >= k_modes[m].expect_min_ns && g0r <= k_modes[m].expect_max_ns);
                opti_flip_pacer_get_stats(&pacer, &st);
                if (k_modes[m].hz < 100u) {
                    assert(st.pace_sleeps == 0u); /* 60 Hz VSYNC MUST stay strictly 0 sleep! */
                } else {
                    assert(st.pace_sleeps >= 1u);
                }
            }
            opti_flip_pacer_shutdown(&pacer);
        }
    }

    /* 2. 6-buffer disjoint x2 (3 pairs, 0 busy_buf_waits while cur_disp holds prev real) +
     *    6-buffer disjoint x3 (2 triples + per-buffer in_use_seq CAS release) +
     *    4-buffer (128 MiB) & 2-buffer (64 MiB) graceful VRAM fallbacks! */
    {
        memset(&g_vrr_env, 0, sizeof(g_vrr_env));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        g_vrr_env.now_ns         = UINT64_C(6000000000);
        g_vrr_env.cur_disp       = -1;
        g_vrr_env.vblank_step_ns = 16683333u; /* 60 Hz PBZ cadence */

        memset(&fpc, 0, sizeof(fpc));
        fpc.gpu_label_va     = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
        fpc.flip_is_agc_dcb  = 1u;
        fpc.mem_budget_bytes = UINT64_C(256) << 20; /* 6 x 32 MiB = 192 MiB fits */

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = mock_vrr_release_mem;
        fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
        fpo.vo_submit_flip        = mock_vrr_submit_flip;
        fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
        fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
        fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
        fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
        fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
        fpo.dmem_alloc            = mock_sc_dmem_alloc;
        fpo.dmem_free             = mock_sc_dmem_free;
        fpo.now_ns                = mock_vrr_now_ns;
        fpo.sleep_us              = mock_vrr_sleep_us;

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        memset(game_bufs, 0, sizeof(game_bufs));
        game_bufs[0].data = (void *)(uintptr_t)0x710000000ULL;
        game_bufs[1].data = (void *)(uintptr_t)0x712000000ULL; /* 32 MiB -> 4K */
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
        assert(g_mock_sc.alloc_count == 6u);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(1024) << 20;
        dmem.safe_budget_bytes = UINT64_C(768) << 20;
        opti_config_init_defaults(&ocfg);
        ocfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
        ocfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        ocfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
        assert(opti_gpu_worker_tick(&pipe, &ocfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_rot_count == 3u);

        cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[2048]; cb.down = &dcb_buf[2048];
        /* Flip 1: warmup handoff; Flip 2: presents rot0 [10,11] -> cur_disp = 11 live on HDMI! */
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_vrr_env.cur_disp == 11);

        /* Flip 3 queued in GPU (in_flight == 1, holds rot1 [12,13]); Flip 4 arrives while
         * cur_disp STILL holds 11 AND rot1 [12,13] is in flight -> picks rot2 [14,15] with 0 busy waits! */
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
        assert(cb.up > cb.bottom);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 4, 0) != 0u);
        assert(cb.up > cb.bottom);
        opti_flip_pacer_get_stats(&pacer, &st);
        assert(st.busy_buf_waits == 0u);
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }

        /* Switch to 120 Hz x3 on 6 buffers -> 2 completely disjoint triples [10,11,12] & [13,14,15]
         * AND verify per-buffer gen_buf_in_use_seq CAS release immediately after gen0 submit! */
        __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
        pacer.vblank_ns         = UINT64_C(8341666);
        g_vrr_env.vblank_step_ns = 8341666u;
        ocfg.fg_multiplier      = (uint32_t)OPTI_FG_MULT_X3;
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        assert(opti_gpu_worker_tick(&pipe, &ocfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_rot_count == 2u);
        assert(pacer.swap_fg_gen_buf0[0][0] == 10 && pacer.swap_fg_gen_buf1[0][0] == 11 &&
               pacer.swap_fg_real_buf[0][0] == 12);
        assert(pacer.swap_fg_gen_buf0[0][1] == 13 && pacer.swap_fg_gen_buf1[0][1] == 14 &&
               pacer.swap_fg_real_buf[0][1] == 15);

        g_vrr_env.sub_count              = 0u;
        g_vrr_env.watch_pacer            = &pacer;
        g_vrr_env.watch_buf_slot         = 0;
        g_vrr_env.in_use_after_first_gen = UINT64_MAX;
        g_vrr_env.cur_disp               = 15; /* Make rot0 [10,11,12] clean & selected */
        __atomic_store_n(&pacer.swap_fg_out_parity, 0u, __ATOMIC_RELEASE);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 5, 0) != 0u);
        assert(cb.up > cb.bottom);
        assert(pacer.gen_buf_in_use_seq[0] == pacer.pub_seq); /* Stamped before worker submit */
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_vrr_env.sub_count == 3u && g_vrr_env.sub_bufs[0] == 10);
        assert(g_vrr_env.in_use_after_first_gen == 0u); /* CAS-released immediately after gen0 flip! */
        assert(pacer.gen_buf_in_use_seq[0] == 0u && pacer.gen_buf_in_use_seq[1] == 0u &&
               pacer.gen_buf_in_use_seq[2] == 0u);
        g_vrr_env.watch_pacer = NULL;

        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);

        /* 128 MiB 4K budget -> graceful 4-buffer fallback ([12..15], 4-rot x3) */
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        fpc.mem_budget_bytes      = UINT64_C(128) << 20;
        fpc.hdmi_120hz_boot_state = 1u;
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
        assert(g_mock_sc.alloc_count == 4u && pacer.gen_buf_count == 4u);
        assert(pacer.gen_bufs[0] == 12 && pacer.gen_bufs[3] == 15 && pacer.gen_bufs[4] == -1);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);
        assert(opti_gpu_worker_tick(&pipe, &ocfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_rot_count == 4u);
        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);
    }

    /* 3. Drift-free due_flip with fg_antilag == 1 + 120 Hz SetFlipRate(3):
     *    Anti-Lag short sleep MUST NOT bypass due_flip floor, and last_flip_ns MUST NOT drift! */
    {
        uint64_t t_base;
        uint32_t blk_words[32];
        memset(&g_vrr_env, 0, sizeof(g_vrr_env));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        g_vrr_env.now_ns         = UINT64_C(7000000000);
        g_vrr_env.cur_disp       = -1;
        g_vrr_env.vblank_step_ns = 8341666u;

        memset(&fpc, 0, sizeof(fpc));
        fpc.gpu_label_va          = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
        fpc.flip_is_agc_dcb       = 1u;
        fpc.hdmi_120hz_boot_state = 1u;
        fpc.mem_budget_bytes      = UINT64_C(256) << 20;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = mock_vrr_release_mem;
        fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
        fpo.vo_submit_flip        = mock_vrr_submit_flip;
        fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
        fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
        fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
        fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
        fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
        fpo.dmem_alloc            = mock_sc_dmem_alloc;
        fpo.dmem_free             = mock_sc_dmem_free;
        fpo.now_ns                = mock_vrr_now_ns;
        fpo.sleep_us              = mock_vrr_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1 /* fg_antilag=1 */);
        (void)opti_flip_pacer_on_set_flip_rate(&pacer, 9, 3); /* 30 FPS on 120 Hz -> 33.366664 ms */
        assert(pacer.game_raw_flip_rate == 3 && pacer.game_flip_rate == 1);

        memset(game_bufs, 0, sizeof(game_bufs));
        game_bufs[0].data = (void *)(uintptr_t)0x720000000ULL;
        game_bufs[1].data = (void *)(uintptr_t)0x722000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
        for (i = 0u; i < 32u; ++i) { blk_words[i] = OPTI_PM4_NOP1; }
        opti_flip_pacer_begin_swap_fg_update(&pacer);
        for (i = 0u; i < 2u; ++i) {
            opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 0u, (int32_t)(i ^ 1u), 10, -1, 11, blk_words, 32u);
            opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 1u, (int32_t)(i ^ 1u), 12, -1, 13, blk_words, 32u);
            opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 2u, (int32_t)(i ^ 1u), 14, -1, 15, blk_words, 32u);
        }
        opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                              (uint32_t)OPTI_FG_MULT_X2, 0x3333u, NULL, NULL, 1u);

        __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);

        /* Flip 0 (real-only handoff) + Flip 1 (first FG flip -> unlocks flip_rate_unlocked == 1!) */
        cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[2048]; cb.down = &dcb_buf[2048];
        cb.up     = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 20, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        g_vrr_env.now_ns += UINT64_C(34000000);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 21, 0) != 0u);
        t_base = pacer.last_flip_ns;
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(pacer.flip_rate_unlocked == 1u);

        /* Seed Anti-Lag so compute_sleep_ns sleeps partially (< 33.37 ms eff_per): due_flip MUST finish! */
        __atomic_store_n(&pacer.antilag.ft_ewma_ns, UINT64_C(15000000), __ATOMIC_RELEASE);
        pacer.antilag.ren_cpu_ns  = UINT64_C(4000000);
        pacer.antilag.gpu_dt_ns   = UINT64_C(8000000);
        pacer.antilag.last_gpu_ns = g_vrr_env.now_ns;

        for (i = 1u; i <= 5u; ++i) {
            const uint64_t expect_due = t_base + (uint64_t)i * (UINT64_C(8341666) * 4u);
            /* Strictly monotonic arrival ~18 ms after last_flip_ns (15.37 ms before due_flip!) */
            if (g_vrr_env.now_ns < pacer.last_flip_ns + UINT64_C(18000000)) {
                g_vrr_env.now_ns = pacer.last_flip_ns + UINT64_C(18000000);
            }
            cb.up = &dcb_buf[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (int32_t)((i + 1u) & 1u), 1,
                                                   (int64_t)(21u + i), 0) != 0u);
            /* Full 33.366664 ms floor enforced despite Anti-Lag sleep AND zero phase drift! */
            assert(g_vrr_env.now_ns + UINT64_C(2000) >= expect_due);
            assert(pacer.last_flip_ns == expect_due);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        assert(pacer.antilag.sleeps >= 1u); /* Proves Anti-Lag actually slept AND due_flip still ran! */

        /* 4. Graceful 3..5 frame burst catch-up (NO lag_paused, NO flip-rate reset, skips Gen for 1 frame!)
         *    vs >= 6 queued frames hard lag_paused! */
        g_vrr_env.now_ns   += UINT64_C(50000000);
        g_vrr_env.last_rate = 0; /* Unlocked */
        for (i = 0u; i < 4u; ++i) {
            g_vrr_env.now_ns += UINT64_C(35000000);
            cb.up             = &dcb_buf[0];
            /* Alternate cleanly from Subtest 3's final buf_idx (0) -> 1, 0, 1, 0! */
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (int32_t)((i + 1u) & 1u), 1,
                                                   (int64_t)(100u + i), 0) != 0u);
            assert(pacer.lag_paused == 0);
        }
        assert(pacer.pub_seq - pacer.worker_done == 4u);
        /* Step oldest slot while backlog == 3 (pub_now > slot.seq + 2): skips Gen, presents Real immediately! */
        g_vrr_env.sub_count = 0u;
        {
            const uint64_t t0 = g_vrr_env.now_ns;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_vrr_env.sub_count == 1u);          /* Real only, Gen gracefully skipped! */
            assert(g_vrr_env.now_ns == t0);             /* Zero pacing sleep during catch-up! */
            assert(pacer.lag_paused == 0);              /* NO 250 ms lag_paused blackout! */
            assert(pacer.flip_rate_unlocked == 1u && g_vrr_env.last_rate == 0); /* NO flip-rate reset! */
        }
        /* Next slot has backlog == 2 (pub_now == slot.seq + 2): Gen resumes automatically! */
        g_vrr_env.sub_count = 0u;
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_vrr_env.sub_count == 2u); /* Gen + Real resumed cleanly! */
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }
        assert(pacer.lag_paused == 0 && pacer.stat_lag_pauses == 0u);

        opti_flip_pacer_shutdown(&pacer);
    }
}

/* =========================================================================
 * Generated flip cancellation during waits/retries after pause, disable or
 * stop. Real frames must still be presented and owned buffers released.
 * ========================================================================= */
typedef struct GenCancelEnv {
    uint64_t       now_ns;
    uint32_t       vblank_step_ns;
    int32_t        cur_disp;
    int32_t        last_rate;
    uint32_t       sub_count;
    int32_t        sub_bufs[32];
    uint64_t       sub_ts[32];
    uint32_t       wait_calls;
    uint32_t       sleep_calls;
    int32_t        queue_full_buf;
    uint32_t       queue_full_left;
    uint32_t       target_buf_calls;
    OptiFlipPacer *pacer;
    uint8_t        action_kind; /* 1 = pause, 2 = disable, 3 = stop */
    uint32_t       action_after_sub;
    uint8_t        action_on_wait_vblank;
    uint8_t        action_done;
} GenCancelEnv;

static GenCancelEnv g_gce;
static uint32_t     g_gce_label;
static uint32_t     g_gce_dcb[2048];
static uint32_t     g_gce_blk[32];
static OptiAgcCbHead g_gce_cb;

static void gce_apply_action(void) {
    OptiFlipPacer *p = g_gce.pacer;
    if (!p || g_gce.action_kind == 0u || g_gce.action_done ||
        g_gce.sub_count != g_gce.action_after_sub) {
        return;
    }
    g_gce.action_done = 1u;
    if (g_gce.action_kind == 1u) {
        opti_flip_pacer_pause(p);
    } else if (g_gce.action_kind == 2u) {
        opti_flip_pacer_set_enabled(p, 0, (uint32_t)OPTI_FG_MULT_X3, 0);
    } else {
        __atomic_store_n(&p->stop_flag, 1u, __ATOMIC_RELEASE);
    }
}

static uint64_t gce_now_ns(void *ctx) {
    (void)ctx;
    return g_gce.now_ns;
}

static void gce_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_gce.sleep_calls++;
    if (!g_gce.action_on_wait_vblank) {
        gce_apply_action();
    }
    g_gce.now_ns += (uint64_t)us * UINT64_C(1000);
}

static int32_t gce_wait_vblank(int32_t handle) {
    (void)handle;
    g_gce.wait_calls++;
    if (g_gce.action_on_wait_vblank) {
        gce_apply_action();
    }
    g_gce.now_ns += g_gce.vblank_step_ns;
    return 0;
}

static int32_t gce_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[7] = (uint64_t)(uint32_t)g_gce.cur_disp;
    return 0;
}

static int32_t gce_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle;
    g_gce.last_rate = rate;
    return 0;
}

static int32_t gce_submit_flip(int32_t handle, int32_t buf_idx, int32_t mode, int64_t arg) {
    (void)handle; (void)mode; (void)arg;
    if (buf_idx == g_gce.queue_full_buf) {
        g_gce.target_buf_calls++;
        if (g_gce.queue_full_left > 0u) {
            g_gce.queue_full_left--;
            return OPTI_VO_FLIP_QUEUE_FULL;
        }
    }
    if (g_gce.sub_count < 32u) {
        g_gce.sub_bufs[g_gce.sub_count] = buf_idx;
        g_gce.sub_ts[g_gce.sub_count]   = g_gce.now_ns;
        g_gce.sub_count++;
    }
    g_gce.cur_disp = buf_idx;
    return 0;
}

static void gce_setup_pacer(OptiFlipPacer *pacer) {
    OptiFlipPacerConfig fpc;
    OptiFlipPacerOps    fpo;
    OptiVideoOutBuffer  gbs[2];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t            hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint32_t            c;

    memset(&g_gce, 0, sizeof(g_gce));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_gce.now_ns         = UINT64_C(7000000000);
    g_gce.vblank_step_ns = 8341666u;
    g_gce.cur_disp       = -1;
    g_gce.queue_full_buf = -1;
    g_gce.pacer          = pacer;

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&g_gce_label;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.hdmi_120hz_boot_state = 1u;
    fpc.mem_budget_bytes      = UINT64_C(256) << 20;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_vrr_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = gce_submit_flip;
    fpo.vo_get_flip_status    = gce_get_flip_status;
    fpo.vo_wait_vblank        = gce_wait_vblank;
    fpo.vo_set_flip_rate      = gce_set_flip_rate;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = gce_now_ns;
    fpo.sleep_us              = gce_sleep_us;

    assert(opti_flip_pacer_init(pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
    (void)opti_flip_pacer_on_set_flip_rate(pacer, 9, 3);
    memset(gbs, 0, sizeof(gbs));
    gbs[0].data = (void *)(uintptr_t)0x700000000ULL;
    gbs[1].data = (void *)(uintptr_t)0x702000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(pacer, 9, 0, 0, gbs, 2, attr80, 0, NULL) == 0);

    for (c = 0u; c < 32u; ++c) {
        g_gce_blk[c] = OPTI_PM4_NOP1;
    }
    opti_flip_pacer_begin_swap_fg_update(pacer);
    for (c = 0u; c < 2u; ++c) {
        const int32_t prev = (int32_t)(c ^ 1u);
        opti_flip_pacer_set_swap_fg_slot_real(pacer, c, 0u, prev, 10, 11, 12, g_gce_blk, 32u);
        opti_flip_pacer_set_swap_fg_slot_real(pacer, c, 1u, prev, 13, 14, 15, g_gce_blk, 32u);
    }
    opti_flip_pacer_commit_swap_fg_update(pacer, pacer->swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X3, 0x2222u, NULL, NULL, 1u);
    __atomic_store_n(&pacer->refresh_measured, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer->adaptive_verified_120, 1u, __ATOMIC_RELEASE);

    memset(&g_gce_cb, 0, sizeof(g_gce_cb));
    g_gce_cb.bottom = &g_gce_dcb[0];
    g_gce_cb.top    = &g_gce_dcb[2048];
    g_gce_cb.down   = &g_gce_dcb[2048];
    g_gce_cb.up     = &g_gce_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(pacer, &g_gce_cb, 9, 0, 1, 10, 0) != 0u);
    assert(opti_flip_pacer_step_worker(pacer) == 1);
    g_gce.now_ns += UINT64_C(34000000);
}

static OPTI_TEST_NOINLINE void test_pacer_generated_flip_cancel(void) {
    static OptiFlipPacer pacer;
    uint32_t kind;
    int      retry;

    for (kind = 1u; kind <= 3u; ++kind) {
        for (retry = 0; retry < 2; ++retry) {
            OptiFlipPacerStats st;
            uint64_t           seq2;
            OptiFlipSlot      *slot;
            int32_t            g0, g1, rbuf;
            uint32_t           i;
            uint32_t           gen_before, real_before;

            gce_setup_pacer(&pacer);
            g_gce.sub_count     = 0u;
            g_gce.action_kind   = (uint8_t)kind;
            g_gce.action_after_sub = 1u;
            g_gce.action_on_wait_vblank = (uint8_t)(retry ? 1 : 0);
            g_gce.action_done   = 0u;

            g_gce_cb.up = &g_gce_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &g_gce_cb, 9, 1, 1, 11, 0) != 0u);
            seq2 = __atomic_load_n(&pacer.pub_seq, __ATOMIC_ACQUIRE);
            slot = &pacer.ring[seq2 % OPTI_FLIP_RING_SIZE];
            g0   = slot->gen_buf_idx;
            g1   = slot->gen_buf_idx2;
            rbuf = slot->real_buf_idx;
            assert(g0 >= 0 && g1 >= 0 && rbuf >= 0);
            if (retry) {
                g_gce.queue_full_buf  = g1;
                g_gce.queue_full_left = 1u;
            }
            opti_flip_pacer_get_stats(&pacer, &st);
            gen_before  = st.fg_flips_presented;
            real_before = st.real_flips_presented;
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(g_gce.action_done == 1u);
            assert(g_gce.sub_count == 2u);
            assert(g_gce.sub_bufs[0] == g0);
            assert(g_gce.sub_bufs[1] == rbuf);
            assert(g_gce.sub_bufs[1] != g1);
            if (retry) {
                assert(g_gce.target_buf_calls == 1u);
                assert(pacer.stat_queue_full_retries == 1u);
            }
            opti_flip_pacer_get_stats(&pacer, &st);
            assert(st.fg_flips_presented == gen_before + 1u);
            assert(st.real_flips_presented == real_before + 1u);
            for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
                assert(__atomic_load_n(&pacer.gen_buf_in_use_seq[i], __ATOMIC_ACQUIRE) == 0u);
            }
            if (kind == 2u) {
                assert(pacer.enabled == 0u);
            }
            opti_flip_pacer_shutdown(&pacer);
            assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
        }
    }
}

/* =========================================================================
 * Universal UE5 120 Hz HDMI Negotiation: ConfigureOutput GOT Hook,
 * Pre-RegisterBuffers2 Promotion & Non-Blocking Delayed HDMI Re-Measure
 * ========================================================================= */
typedef struct Ue5Force120Env {
    uint64_t    now_ns;
    uint64_t    vblank_step_ns;
    int32_t     supp_with_opts_ret;
    int32_t     supp_null_ret;
    int32_t     cfg_with_opts_ret;
    int32_t     cfg_null_ret;
    int32_t     cfg_orig_ret;
    uint32_t    supp_calls;
    uint32_t    cfg_calls;
    uint32_t    reg_calls;
    uint32_t    cfg_calls_at_reg0;
    uint32_t    sleep_calls;
    uint64_t    sleep_total_us;
    int32_t     last_cfg_handle;
    uint32_t    last_cfg_mode;
    const void *last_cfg_a;
    const void *last_cfg_b;
    const void *last_cfg_c;
} Ue5Force120Env;

static Ue5Force120Env g_ue5_120;

static uint64_t ue5_120_now_ns(void *ctx) {
    (void)ctx;
    return g_ue5_120.now_ns;
}

static void ue5_120_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_ue5_120.sleep_calls++;
    g_ue5_120.sleep_total_us += (uint64_t)us;
    g_ue5_120.now_ns += (uint64_t)us * UINT64_C(1000);
}

static int32_t ue5_120_wait_vblank(int32_t handle) {
    (void)handle;
    g_ue5_120.now_ns += g_ue5_120.vblank_step_ns;
    return 0;
}

static int32_t ue5_120_is_supported(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    (void)handle;
    g_ue5_120.supp_calls++;
    if (mode != 15u) {
        return 0;
    }
    return (a || b || c) ? g_ue5_120.supp_with_opts_ret : g_ue5_120.supp_null_ret;
}

static int32_t ue5_120_configure(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    g_ue5_120.cfg_calls++;
    g_ue5_120.last_cfg_handle = handle;
    g_ue5_120.last_cfg_mode   = mode;
    g_ue5_120.last_cfg_a      = a;
    g_ue5_120.last_cfg_b      = b;
    g_ue5_120.last_cfg_c      = c;
    if (mode == 15u) {
        return (a || b || c) ? g_ue5_120.cfg_with_opts_ret : g_ue5_120.cfg_null_ret;
    }
    return g_ue5_120.cfg_orig_ret;
}

static int32_t ue5_120_reg_bufs2(int32_t handle,
                                 int32_t set_index,
                                 int32_t start_index,
                                 void   *buffers,
                                 int32_t count,
                                 void   *attr80,
                                 int32_t category,
                                 void   *option) {
    (void)handle; (void)start_index; (void)buffers; (void)count;
    (void)attr80; (void)category; (void)option;
    g_ue5_120.reg_calls++;
    if (set_index == 0) {
        g_ue5_120.cfg_calls_at_reg0 = g_ue5_120.cfg_calls;
    }
    return 0;
}

static int32_t ue5_120_submit_flip(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    (void)handle; (void)buf_idx; (void)flip_mode; (void)flip_arg;
    return 0;
}

static int32_t ue5_120_fake_boot_stub(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    (void)handle; (void)mode; (void)a; (void)b; (void)c;
    return -99;
}

static OPTI_TEST_NOINLINE void test_ue5_configure_output_hook_pre_regbuf2_and_delayed_remeasure(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    uint64_t             mock_cfg_got;
    uint64_t             mock_reg_got;
    uint64_t             mock_flip_got;
    OptiVoConfigureOutFn got_cfg;
    OptiVoRegisterBufs2Fn got_reg;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    const uint32_t       opt_a   = 0xAABBCCDDu;
    const uint32_t       opt_b   = 0x11223344u;
    uint32_t             i;

    /* 1. ConfigureOutput GOT hook (including seamless boot-stub expected_va handoff):
     *    promote preserving opts -> fallback to NULL opts -> fail-closed -> OFF passthrough -> restore */
    memset(&g_ue5_120, 0, sizeof(g_ue5_120));
    g_ue5_120.now_ns         = UINT64_C(10000000000);
    g_ue5_120.vblank_step_ns = UINT64_C(16666666);

    mock_cfg_got  = (uint64_t)(uintptr_t)ue5_120_fake_boot_stub;
    mock_reg_got  = (uint64_t)(uintptr_t)ue5_120_reg_bufs2;
    mock_flip_got = (uint64_t)(uintptr_t)ue5_120_submit_flip;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va                  = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.orig_flip_va                 = (uint64_t)(uintptr_t)ue5_120_submit_flip;
    cfg.reg_bufs_got_va              = (uint64_t)(uintptr_t)&mock_reg_got;
    cfg.orig_reg_bufs_va             = (uint64_t)(uintptr_t)ue5_120_reg_bufs2;
    cfg.configure_output_got_va      = (uint64_t)(uintptr_t)&mock_cfg_got;
    cfg.orig_configure_output_va     = (uint64_t)(uintptr_t)ue5_120_configure;
    cfg.configure_output_expected_va = (uint64_t)(uintptr_t)ue5_120_fake_boot_stub;
    cfg.flip_is_agc_dcb              = 0u;
    cfg.hdmi_120hz_boot_state        = 0u;

    memset(&ops, 0, sizeof(ops));
    ops.vo_submit_flip         = ue5_120_submit_flip;
    ops.vo_wait_vblank         = ue5_120_wait_vblank;
    ops.vo_is_output_supported = ue5_120_is_supported;
    ops.vo_configure_output    = ue5_120_configure;
    ops.vo_register_buffers2   = ue5_120_reg_bufs2;
    ops.now_ns                 = ue5_120_now_ns;
    ops.sleep_us               = ue5_120_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.cfg_hook_installed == 1u);
    assert(mock_cfg_got != (uint64_t)(uintptr_t)ue5_120_fake_boot_stub);
    assert(mock_cfg_got != cfg.orig_configure_output_va);
    got_cfg = (OptiVoConfigureOutFn)(uintptr_t)mock_cfg_got;

    /* 1a. force_120hz == 0 -> transparent passthrough with ZERO IsOutputSupported calls */
    g_ue5_120.cfg_orig_ret = 0;
    assert(got_cfg(7, 0u, &opt_a, NULL, NULL) == 0);
    assert(g_ue5_120.supp_calls == 0u && g_ue5_120.cfg_calls == 1u);
    assert(g_ue5_120.last_cfg_mode == 0u && g_ue5_120.last_cfg_a == &opt_a);
    assert(pacer.game_last_cfg_mode == 0u && pacer.stat_cfg_output_calls == 1u);

    /* Enable force_120hz (handle already observed via cfg hook, reset tried so we test hook path) */
    __atomic_store_n(&pacer.hdmi_120hz_requested, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hdmi_120hz_state, 3u, __ATOMIC_RELEASE);

    /* 1b. mode=0 with non-NULL opt_a -> promotes to (15, &opt_a, NULL, NULL) */
    g_ue5_120.supp_calls         = 0u;
    g_ue5_120.cfg_calls          = 0u;
    g_ue5_120.supp_with_opts_ret = 1;
    g_ue5_120.cfg_with_opts_ret  = 0;
    assert(got_cfg(7, 0u, &opt_a, NULL, NULL) == 0);
    assert(g_ue5_120.last_cfg_mode == 15u && g_ue5_120.last_cfg_a == &opt_a);
    assert(pacer.hdmi_120hz_state == 1u && pacer.refresh_hz == 120u);
    assert(pacer.refresh_settle_flips == 3u && pacer.refresh_remeasure_left == 2u);

    /* 1c. (15, &opt_a, &opt_b, NULL) rejected -> falls back cleanly to (15, NULL, NULL, NULL) */
    g_ue5_120.supp_with_opts_ret = 0;
    g_ue5_120.supp_null_ret      = 1;
    g_ue5_120.cfg_null_ret       = 0;
    assert(got_cfg(7, 2u, &opt_a, &opt_b, NULL) == 0);
    assert(g_ue5_120.last_cfg_mode == 15u && g_ue5_120.last_cfg_a == NULL && g_ue5_120.last_cfg_b == NULL);
    assert(pacer.hdmi_120hz_state == 1u && pacer.game_last_cfg_mode == 2u);

    /* 1d. Mode 15 unsupported -> fail-closed transparent forward (7, 0, &opt_a, &opt_b, NULL) */
    g_ue5_120.supp_with_opts_ret = 0;
    g_ue5_120.supp_null_ret      = 0;
    g_ue5_120.cfg_orig_ret       = 17;
    assert(got_cfg(7, 0u, &opt_a, &opt_b, NULL) == 17);
    assert(g_ue5_120.last_cfg_mode == 0u && g_ue5_120.last_cfg_a == &opt_a && g_ue5_120.last_cfg_b == &opt_b);

    opti_flip_pacer_shutdown(&pacer);
    assert(mock_cfg_got == cfg.orig_configure_output_va); /* Restored cleanly to real Sony entrypoint! */

    /* 2. Pre-RegisterBuffers2 120 Hz negotiation + 3. Non-blocking delayed HDMI re-measure (+1.5 s) */
    memset(&g_ue5_120, 0, sizeof(g_ue5_120));
    g_ue5_120.now_ns         = UINT64_C(20000000000);
    g_ue5_120.vblank_step_ns = UINT64_C(16666666); /* TV initially still at 60 Hz while relocking */
    g_ue5_120.supp_null_ret  = 1;
    g_ue5_120.cfg_null_ret   = 0;
    mock_cfg_got             = (uint64_t)(uintptr_t)ue5_120_configure;
    mock_reg_got             = (uint64_t)(uintptr_t)ue5_120_reg_bufs2;
    mock_flip_got            = (uint64_t)(uintptr_t)ue5_120_submit_flip;
    cfg.configure_output_expected_va = 0u;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    /* Arm force_120hz BEFORE any flip (last_handle == -1 -> armed state 3, refresh_hz == 60) */
    assert(opti_flip_pacer_request_120hz(&pacer, 1) == 0);
    assert(pacer.hdmi_120hz_requested == 1u && pacer.hdmi_120hz_state == 3u && pacer.refresh_hz == 60u);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x610000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x611000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    /* Set-0 RegisterBuffers2 MUST invoke ConfigureOutput(15) STRICTLY BEFORE forwarding orig_fn! */
    got_reg = (OptiVoRegisterBufs2Fn)(uintptr_t)mock_reg_got;
    assert(got_reg(7, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(g_ue5_120.reg_calls == 1u);
    assert(g_ue5_120.cfg_calls_at_reg0 == 1u); /* Proves pre-RegisterBuffers2 ordering! */
    assert(g_ue5_120.last_cfg_mode == 15u);
    assert(pacer.hdmi_120hz_state == 1u && pacer.refresh_hz == 120u);
    assert(pacer.refresh_settle_flips == 3u && pacer.refresh_remeasure_left == 2u);

    /* Enable pacer with manual gen buffers so step_worker runs real flips & refresh measurement */
    {
        const int32_t manual_gen[2] = { 10, 11 };
        opti_flip_pacer_set_gen_buffers(&pacer, manual_gen, 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

        /* Pump 4 flips at 16.67 ms vblank (3 settle flips + 1 initial measurement):
         * truthfully settles to 60 Hz (state=2) and schedules non-blocking re-measure at +1.5 s! */
        for (i = 0u; i < 4u; ++i) {
            assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, (int32_t)(i & 1u), 1, (int64_t)(i + 1u)) == 0);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        assert(pacer.refresh_measured == 1u);
        assert(pacer.refresh_hz == 60u);
        assert(pacer.hdmi_120hz_state == 2u);
        assert(pacer.refresh_remeasure_left == 1u);
        assert(pacer.refresh_remeasure_at_ns > g_ue5_120.now_ns);
        assert(g_ue5_120.sleep_total_us < UINT64_C(100000)); /* Non-blocking: never stalls 1.5 s in usleep! */

        /* +500 ms (< 1.5 s): still 60 Hz, not yet re-armed */
        g_ue5_120.now_ns += UINT64_C(500000000);
        assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 0, 1, 10) == 0);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(pacer.refresh_hz == 60u && pacer.refresh_remeasure_left == 1u);

        /* TV finishes HDMI 120 Hz relock (8.34 ms vblank) and +1.1 s elapses (total +1.6 s >= 1.5 s):
         * next flip automatically re-measures and promotes to 120 Hz (state=1, left=0)! */
        g_ue5_120.vblank_step_ns = UINT64_C(8341666);
        g_ue5_120.now_ns        += UINT64_C(1100000000);
        assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 1, 1, 11) == 0);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(pacer.refresh_measured == 1u);
        assert(pacer.refresh_hz == 120u);
        assert(pacer.hdmi_120hz_state == 1u);
        assert(pacer.refresh_remeasure_left == 0u);
        assert(pacer.refresh_remeasure_at_ns == 0u);
        assert(g_ue5_120.sleep_total_us < UINT64_C(200000));
    }

    opti_flip_pacer_shutdown(&pacer);
    assert(mock_cfg_got == cfg.orig_configure_output_va);
}

/* =========================================================================
 * 120 Hz 6-Buffer Pipelined FG x3 (gpu_done_seq vs worker_done, oldest-rot
 * selection, 4-VBlank 120 Hz idle wait, exact 2.0x generated flips, 0 drops)
 * ========================================================================= */
typedef struct X3PipeEnv {
    OptiFlipPacer *pacer;
    uint64_t       now_ns;
    uint32_t       gpu_label;
    uint32_t       submitted_count;
    int32_t        submitted_bufs[16];
    uint64_t       submitted_ts[16];
    int32_t        cur_disp_buf;
    int32_t        pending_flips;
    uint32_t       vblank_waits;
    int            step_worker_on_vblank;
} X3PipeEnv;

static X3PipeEnv g_x3p;

static uint64_t x3p_now_ns(void *ctx) {
    (void)ctx;
    return g_x3p.now_ns;
}

static void x3p_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_x3p.now_ns += (uint64_t)us * UINT64_C(1000);
}

static uint32_t *x3p_agc_release_mem(void *dcb, uint8_t event, int16_t ctrl, uint64_t a,
                                     int8_t b, void *c, uint32_t d, uint64_t e,
                                     uint16_t f, uint16_t g, int8_t h, int32_t i) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    (void)ctrl; (void)a; (void)b; (void)d; (void)f; (void)g; (void)h; (void)i;
    if (event == 40u && c != NULL) {
        *(volatile uint32_t *)c = (uint32_t)e;
    }
    return cb ? cb->up : &g_x3p.gpu_label;
}

static uint32_t *x3p_agc_cb_nop(void *dcb, uint32_t n_dwords) {
    OptiAgcCbHead *cb  = (OptiAgcCbHead *)dcb;
    uint32_t      *dst = cb->up;
    cb->up += n_dwords;
    return dst;
}

static int32_t x3p_submit_flip(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    (void)handle; (void)flip_mode; (void)flip_arg;
    if (g_x3p.submitted_count < 16u) {
        g_x3p.submitted_bufs[g_x3p.submitted_count] = buf_idx;
        g_x3p.submitted_ts[g_x3p.submitted_count]   = g_x3p.now_ns;
    }
    g_x3p.submitted_count++;
    g_x3p.cur_disp_buf = buf_idx;
    return 0;
}

static int32_t x3p_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_x3p.pending_flips) << 32;
    st[7] = (uint64_t)(uint32_t)g_x3p.cur_disp_buf;
    return 0;
}

static int32_t x3p_wait_vblank(int32_t handle) {
    (void)handle;
    g_x3p.vblank_waits++;
    g_x3p.now_ns += UINT64_C(8341666);
    if (g_x3p.step_worker_on_vblank && g_x3p.pacer != NULL) {
        /* Simulate Present Worker finishing Real(N) on VBlank 1 and starting Gen1(N+1) on VBlank 2 */
        if (g_x3p.vblank_waits == 1u) {
            (void)opti_flip_pacer_step_worker(g_x3p.pacer);
        } else if (g_x3p.vblank_waits == 2u) {
            (void)opti_flip_pacer_step_worker(g_x3p.pacer);
        }
    }
    return 0;
}

static int32_t x3p_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle; (void)rate;
    return 0;
}

static int32_t x3p_reg_bufs2(int32_t handle, int32_t set_index, int32_t start_index,
                             void *buffers, int32_t count, void *attr80,
                             int32_t category, void *option) {
    (void)handle; (void)set_index; (void)start_index; (void)buffers;
    (void)count; (void)attr80; (void)category; (void)option;
    return 0;
}

static int32_t x3p_unreg_bufs(int32_t handle, int32_t attr_idx) {
    (void)handle; (void)attr_idx;
    return 0;
}

static int32_t x3p_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align,
                              int64_t *phys_out, void **va_out) {
    static uint64_t bump = UINT64_C(0x900000000);
    (void)ctx; (void)align;
    *va_out   = (void *)(uintptr_t)bump;
    *phys_out = (int64_t)bump;
    bump     += bytes + UINT64_C(0x20000);
    return 0;
}

static void x3p_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx; (void)phys; (void)va; (void)bytes;
}

static OPTI_TEST_NOINLINE void test_120hz_6buf_x3_pipelined_gpu_done_seq_and_zero_drops(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             hdr_fmt   = OPTI_VIDEO_OUT_FMT_HDR10;
    uint64_t             flip_got  = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t             reg_got   = (uint64_t)(uintptr_t)x3p_reg_bufs2;
    uint32_t             dcb_buf[2048];
    uint32_t             blk_words[32];
    OptiAgcCbHead        cb;
    uint32_t             i;
    uint64_t             gen_total = 0u;
    uint64_t             real_total = 0u;

    memset(&g_x3p, 0, sizeof(g_x3p));
    g_x3p.pacer        = &pacer;
    g_x3p.now_ns       = UINT64_C(30000000000);
    g_x3p.cur_disp_buf = -1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
    cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    cfg.reg_bufs_got_va       = (uint64_t)(uintptr_t)&reg_got;
    cfg.orig_reg_bufs_va      = (uint64_t)(uintptr_t)x3p_reg_bufs2;
    cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_x3p.gpu_label;
    cfg.mem_budget_bytes      = UINT64_C(384) << 20;
    cfg.flip_is_agc_dcb       = 1u;
    cfg.hdmi_120hz_boot_state = 1u;

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = x3p_agc_release_mem;
    ops.agc_cb_nop            = x3p_agc_cb_nop;
    ops.vo_submit_flip        = x3p_submit_flip;
    ops.vo_get_flip_status    = x3p_get_flip_status;
    ops.vo_wait_vblank        = x3p_wait_vblank;
    ops.vo_set_flip_rate      = x3p_set_flip_rate;
    ops.vo_register_buffers2  = x3p_reg_bufs2;
    ops.vo_unregister_buffers = x3p_unreg_bufs;
    ops.dmem_alloc            = x3p_dmem_alloc;
    ops.dmem_free             = x3p_dmem_free;
    ops.now_ns                = x3p_now_ns;
    ops.sleep_us              = x3p_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x700000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x701000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(((OptiVoRegisterBufs2Fn)(uintptr_t)reg_got)(9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);

    /* Configure 6-buf x3 disjoint 2-rotation table: Rot 0 [10,11,12], Rot 1 [13,14,15] */
    memset(blk_words, 0, sizeof(blk_words));
    for (i = 0u; i < 32u; ++i) { blk_words[i] = OPTI_PM4_NOP1; }
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (i = 0u; i < 2u; ++i) {
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 0u, (int32_t)(i ^ 1u), 10, 11, 12, blk_words, 32u);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 1u, (int32_t)(i ^ 1u), 13, 14, 15, blk_words, 32u);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X3, 0x9999u, NULL, NULL, 1u);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);
    pacer.smooth_period_ns = UINT64_C(33366664); /* 30 FPS -> 90 FPS (step = 11.12 ms) */

    cb.bottom = &dcb_buf[0]; cb.top = &dcb_buf[2048]; cb.down = &dcb_buf[2048];

    /* Flip 1 (seq=1): real-only handoff */
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.gpu_done_seq == 1u && pacer.worker_done == 1u);

    /* Simulate exact GTA VI / PBZ 120 Hz x3 pipelining across 8 frames:
     * Frame N finishes GPU EOP (gpu_done_seq == N, worker_done == N-1), Frame N+1 is in GPU
     * (pub == N+1, opposite rotation), and Frame N+2 arrives while worker finishes N & starts N+1!
     * MUST inject x3 on EVERY SINGLE frame (0 drops, exact 2.0x generated flips)! */
    /* Seed Frame 2 (Rot 0) and Frame 3 (Rot 1): simulate Frame 2 GPU retired (gpu_done_seq == 2,
     * worker_done == 1) so Frame 3 claims Rot 1, then Frame 4 arrives with pub - worker_done == 2
     * yet gpu_in_flight = pub - gpu_done_seq == 1 <= 1! */
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
    assert(pacer.ring[2u % OPTI_FLIP_RING_SIZE].gen_count == 2u);
    /* Frame 2's GPU EOP retired while Present Worker is still pacing its 22.24 ms window: */
    __atomic_store_n(&pacer.gpu_done_seq, 2u, __ATOMIC_RELEASE);

    /* Frame 3 arrives while worker_done == 1 (pub - worker_done == 1, gpu_in_flight == 0): claims Rot 1! */
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
    assert(pacer.ring[3u % OPTI_FLIP_RING_SIZE].gen_count == 2u);
    assert(pacer.ring[3u % OPTI_FLIP_RING_SIZE].gen_buf_idx == 13);

    /* Now pump Frames 4..11 with worker_done 2 behind pub (pub - worker_done == 2, gpu_in_flight == 1):
     * oldest rotation (Rot N) is picked, 4-VBlank wait lets worker complete N & start N+1 -> 0 drops! */
    g_x3p.step_worker_on_vblank = 1;
    for (i = 4u; i <= 11u; ++i) {
        const uint64_t prev_gen  = pacer.stat_fg_presented;
        const uint64_t prev_real = pacer.stat_real_presented;
        g_x3p.vblank_waits       = 0u;
        g_x3p.submitted_count    = 0u;
        /* Mark oldest queued slot's GPU EOP done (simulating GPU finishing 22 ms before worker_done!) */
        __atomic_store_n(&pacer.gpu_done_seq, (uint64_t)(i - 2u), __ATOMIC_RELEASE);
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (int32_t)((i - 1u) & 1u), 1,
                                               (int64_t)i, 0) != 0u);
        /* MUST inject x3 (gen_count == 2) with ZERO drops despite pub - worker_done == 2! */
        assert(pacer.ring[i % OPTI_FLIP_RING_SIZE].gen_count == 2u);
        assert(pacer.ring[i % OPTI_FLIP_RING_SIZE].gen_buf_idx >= 0 &&
               pacer.ring[i % OPTI_FLIP_RING_SIZE].gen_buf_idx2 >= 0);
        gen_total  += (pacer.stat_fg_presented - prev_gen);
        real_total += (pacer.stat_real_presented - prev_real);
    }
    g_x3p.step_worker_on_vblank = 0;
    /* Drain remaining 2 queued x3 slots cleanly */
    while (opti_flip_pacer_step_worker(&pacer) == 1) {
    }
    /* Frames 2..11 (10 x3 frames) MUST present EXACTLY 20 generated flips for 10 real flips (2.0x)! */
    assert(pacer.stat_fg_presented == 20u);
    assert(pacer.stat_real_presented == 11u); /* 1 handoff + 10 x3 frames */
    assert(gen_total > 0u && real_total > 0u);

    /* Catch #1C safety preserved: start with both rotations off-screen; if GPU does NOT retire
     * (gpu_done_seq lags by 2), Seq 12 & 13 claim Rot 0/1 cleanly and Seq 14 MUST refuse injection! */
    __atomic_fetch_add(&pacer.vo_flips_submitted, 2u, __ATOMIC_RELEASE);
    g_x3p.cur_disp_buf = 0;
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 20, 0) != 0u); /* seq=12 (gpu_in_flight=0) */
    assert(pacer.ring[12u % OPTI_FLIP_RING_SIZE].gen_count == 2u);
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 21, 0) != 0u); /* seq=13 (gpu_in_flight=1) */
    assert(pacer.ring[13u % OPTI_FLIP_RING_SIZE].gen_count == 2u);
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 22, 0) != 0u); /* seq=14 (gpu_in_flight=2 > 1!) */
    assert(pacer.ring[14u % OPTI_FLIP_RING_SIZE].gen_count == 0u); /* Safe refusal: zero tearing! */
    while (opti_flip_pacer_step_worker(&pacer) == 1) {
    }

    opti_flip_pacer_shutdown(&pacer);
    assert(pacer.gpu_done_seq == 0u);
}

static OPTI_TEST_NOINLINE void test_vrr_lfc_refresh_measure_preserves_120hz(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    const int32_t        manual_gen[2] = { 10, 11 };

    memset(&g_ue5_120, 0, sizeof(g_ue5_120));
    g_ue5_120.now_ns         = UINT64_C(40000000000);
    g_ue5_120.vblank_step_ns = UINT64_C(20845000); /* PBZ 48 Hz VRR LFC (20,845 us) */

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_is_agc_dcb       = 0u;
    cfg.spawn_thread          = 0u;
    cfg.hdmi_120hz_boot_state = 1u; /* Confirmed 120 Hz HDMI VRR */

    memset(&ops, 0, sizeof(ops));
    ops.vo_submit_flip = ue5_120_submit_flip;
    ops.vo_wait_vblank = ue5_120_wait_vblank;
    ops.now_ns         = ue5_120_now_ns;
    ops.sleep_us       = ue5_120_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    opti_flip_pacer_set_gen_buffers(&pacer, manual_gen, 2u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.refresh_settle_flips, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_remeasure_left, 2u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_measured, 0u, __ATOMIC_RELEASE);

    /* 1. 20,845 us (48 Hz VRR LFC) with hdmi_120hz_state == 1 MUST preserve 120 Hz! */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 0, 1, 1) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.refresh_measured == 1u);
    assert(pacer.refresh_hz == 120u);
    assert(pacer.hdmi_120hz_state == 1u);
    assert(pacer.vblank_ns == UINT64_C(8341666));
    assert(pacer.base_flip_rate == 2);
    assert(pacer.period_ns == UINT64_C(8341666) * 3u);
    assert(pacer.refresh_remeasure_left == 0u);
    assert(pacer.refresh_remeasure_at_ns == 0u);
    assert(!pacer.adaptive_verified_120 && pacer.vrr_verified_120);

    /* 2. 13,500 us (74 Hz mid-VRR) with hdmi_120hz_state == 1 MUST also preserve 120 Hz! */
    g_ue5_120.vblank_step_ns = UINT64_C(13500000);
    __atomic_store_n(&pacer.refresh_measured, 0u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 1, 1, 2) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.refresh_measured == 1u);
    assert(pacer.refresh_hz == 120u);
    assert(pacer.hdmi_120hz_state == 1u);
    assert(pacer.vblank_ns == UINT64_C(8341666));
    assert(!pacer.adaptive_verified_120 && pacer.vrr_verified_120);

    /* 3. Fixed 60 Hz panel (16,667 us in [15.5, 17.5] ms) MUST still truthfully detect 60 Hz! */
    g_ue5_120.vblank_step_ns = UINT64_C(16667000);
    __atomic_store_n(&pacer.refresh_measured, 0u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 0, 1, 3) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.refresh_measured == 1u);
    assert(pacer.refresh_hz == 60u);
    assert(pacer.hdmi_120hz_state == 2u);
    assert(pacer.vblank_ns == UINT64_C(16667000));
    assert(pacer.base_flip_rate == 1);
    assert(!pacer.adaptive_verified_120 && !pacer.vrr_verified_120);

    /* 4. Native 120 Hz vblank (8,341 us) promotes back to 120 Hz cleanly! */
    g_ue5_120.vblank_step_ns = UINT64_C(8341666);
    __atomic_store_n(&pacer.refresh_measured, 0u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 1, 1, 4) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.refresh_measured == 1u);
    assert(pacer.refresh_hz == 120u);
    assert(pacer.hdmi_120hz_state == 1u);
    assert(pacer.adaptive_verified_120 && !pacer.vrr_verified_120);

    opti_flip_pacer_shutdown(&pacer);
}

#ifndef __PROSPERO__
extern void opti_module_host_set_vk_unavail(int unavail);
#endif

static OPTI_TEST_NOINLINE void test_vk_stub_fail_closed_standby_and_init_log(void) {
    OptiSharedState            *shm = opti_core_ipc_create();
    static OptiModuleBootstrap  boot;
    static OptiAutoDiag         diag;
    OptiRuntimeTelemetry        tel;
    OptiConfig                  cfg;
    uint64_t                    mock_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint32_t                    fake_dcb[16];
    char                        lines[16][OPTI_LOG_LINE_LEN];
    size_t                      nlog;
    size_t                      li;
    int                         found_init_log = 0;

    assert(shm != NULL);
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    opti_bootstrap_init(&boot);
    boot.shared_state_va   = (uint64_t)(uintptr_t)shm;
    boot.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    boot.dmem_total_bytes  = UINT64_C(12400) << 20;
    boot.dmem_budget_bytes = UINT64_C(2048) << 20;
    boot.flip_got_va       = (uint64_t)(uintptr_t)&mock_got;
    boot.orig_flip_va      = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    boot.flip_is_agc_dcb   = 1u;
    snprintf(boot.title_id, sizeof(boot.title_id), "PPSA34547");
    opti_profile_init(&boot.active_profile);

#ifndef __PROSPERO__
    opti_module_host_set_vk_unavail(1);
#endif
    assert(opti_module_host_start(&boot) == 0);

    /* 1. Verify init log includes vkres=%d pool=%uM perr=0x%x agcrc=0x%x dmem_rc=0x%x diagnostics */
    nlog = opti_ipc_log_copy_recent(shm, lines, 16u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(lines[li], "vk=stub rc=-1 vkres=-3 pool=0M perr=0x0 agcrc=0x0 dmem_rc=0x") != NULL) {
            found_init_log = 1;
            break;
        }
    }
    assert(found_init_log == 1);
    /* Zero flip GOT hooks installed under vk=stub safe standby when force_120hz == 0 */
    assert(mock_got == boot.orig_flip_va);

    /* 2. Request FSR 3.1 + FSR 3.1 FG while vk=stub -> MUST stay 100% transparent passthrough,
     *    allocate 0 scanout bufs, set standby detail, and report truthful degradation reason! */
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    opti_ipc_write_config(shm, &cfg);
    assert(opti_module_host_tick() == 0);

    assert(opti_ipc_read_telemetry(shm, &tel) == 0);
    assert(tel.flip_pacer_active == 0u);
    assert(tel.fg_buffers_registered == 0u);
    assert(tel.oom_fallback_triggered == 0u);
    assert(tel.fg_oom_disabled == 0u);
    assert(strcmp(tel.fg_pacer_detail, "standby (Vulkan unavailable)") == 0);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strstr(diag.degradation_reason, "Vulkan unavailable (vk=stub, vkres=-3)") != NULL);

    /* Flip hook MUST forward directly to original AgcDcbSetFlip (never swallow!) */
    {
        OptiAgcSetFlipFn got_fn = (OptiAgcSetFlipFn)(uintptr_t)mock_got;
        const uint32_t   before = g_mock_vo.orig_calls;
        memset(fake_dcb, 0, sizeof(fake_dcb));
        assert(got_fn(fake_dcb, 7, 0, 1, 1, 0) != 0u);
        assert(g_mock_vo.orig_calls == before + 1u);
    }

    /* 3. Switching back to OFF / OFF clears degradation reason cleanly */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;
    opti_ipc_write_config(shm, &cfg);
    assert(opti_module_host_tick() == 0);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.degradation_reason[0] == '\0');

#ifndef __PROSPERO__
    opti_module_host_set_vk_unavail(0);
#endif
    opti_module_host_stop();
    assert(mock_got == boot.orig_flip_va);
    opti_core_ipc_destroy(shm);
}

typedef struct VoRetryEnv {
    OptiFlipPacer    *pacer;
    volatile uint32_t gpu_label;
    uint64_t          now_ns;
    int32_t           cur_disp_buf;
    int32_t           pending_flips;
    int32_t           last_flip_rate;
    uint32_t          set_flip_rate_calls;
    uint32_t          vblank_waits;
    uint32_t          readers_seen_in_vblank;
    int               step_worker_on_vblank;
    int               pause_on_vblank;
} VoRetryEnv;

static VoRetryEnv g_voret;

static int32_t voret_submit_flip(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    (void)handle; (void)flip_mode; (void)flip_arg;
    g_voret.cur_disp_buf = buf_idx;
    return 0;
}

static int32_t voret_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_voret.pending_flips) << 32;
    st[7] = (uint64_t)(uint32_t)g_voret.cur_disp_buf;
    return 0;
}

static int32_t voret_wait_vblank(int32_t handle) {
    (void)handle;
    g_voret.vblank_waits++;
    g_voret.now_ns += UINT64_C(8341666);
    if (g_voret.pacer != NULL) {
        if (__atomic_load_n(&g_voret.pacer->swap_fg_readers, __ATOMIC_SEQ_CST) != 0) {
            g_voret.readers_seen_in_vblank++;
        }
        if (g_voret.step_worker_on_vblank) {
            (void)opti_flip_pacer_step_worker(g_voret.pacer);
        }
        if (g_voret.pause_on_vblank) {
            opti_flip_pacer_pause(g_voret.pacer);
        }
    }
    return 0;
}

static int32_t voret_set_flip_rate(int32_t handle, int32_t rate) {
    (void)handle;
    g_voret.last_flip_rate = rate;
    g_voret.set_flip_rate_calls++;
    return 0;
}

static uint64_t voret_now_ns(void *ctx) {
    (void)ctx;
    g_voret.now_ns += UINT64_C(100000);
    return g_voret.now_ns;
}

static void voret_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_voret.now_ns += (uint64_t)us * UINT64_C(1000);
}

static OPTI_TEST_NOINLINE void test_vo_submit_flip_busy_rotations_retry(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    OptiFlipPacerStats   st;
    OptiVideoOutBuffer   game_bufs[3];
    OptiGfx10Desc        swap_descs[OPTI_FLIP_MAX_SWAP_BUFS];
    OptiGfx10Desc        sc_descs[OPTI_FLIP_SCANOUT_COUNT];
    int32_t              gen_bufs[OPTI_FLIP_SCANOUT_COUNT];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint32_t             hdr_fmt = 0x80002200u;
    uint32_t             blk_words[64];
    uint32_t             sgen = 0u, scnt = 0u, sw = 0u, sh = 0u;
    int32_t              sstart = 0;
    uint8_t              shdr = 0u;
    uint32_t             c, rot, f;

    memset(&g_voret, 0, sizeof(g_voret));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_voret.pacer          = &pacer;
    g_voret.now_ns         = UINT64_C(30000000000);
    g_voret.cur_disp_buf   = -1;
    g_voret.pending_flips  = 0;
    g_voret.last_flip_rate = 1;
    g_mock_vo_sub_label_ptr = &g_voret.gpu_label;
    g_mock_vo_sub_calls     = 0u;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flip_is_agc_dcb       = 0u; /* Non-AGC sceVideoOutSubmitFlip path (GT7) */
    cfg.spawn_thread          = 0u;
    cfg.gpu_label_va          = (uint64_t)(uintptr_t)&g_voret.gpu_label;
    cfg.hdmi_120hz_boot_state = 1u;

    memset(&ops, 0, sizeof(ops));
    ops.agc_submit_dcb        = mock_agc_submit_dcb_ok;
    ops.vo_submit_flip        = voret_submit_flip;
    ops.vo_get_flip_status    = voret_get_flip_status;
    ops.vo_wait_vblank        = voret_wait_vblank;
    ops.vo_set_flip_rate      = voret_set_flip_rate;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = mock_sc_dmem_alloc;
    ops.dmem_free             = mock_sc_dmem_free;
    ops.now_ns                = voret_now_ns;
    ops.sleep_us              = voret_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    pacer.game_flip_rate = 1;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x600000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x602000000ULL;
    game_bufs[2].data = (void *)(uintptr_t)0x604000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 3, attr80, 0, NULL) == 0);
    assert(opti_flip_pacer_get_swapchain_info(&pacer, &sgen, &scnt, &sstart,
                                              swap_descs, sc_descs, gen_bufs,
                                              &sw, &sh, &shdr) == 1);
    assert(scnt == 3u && gen_bufs[0] == 10 && gen_bufs[1] == 11 &&
           gen_bufs[2] == 12 && gen_bufs[3] == 13 &&
           gen_bufs[4] == 14 && gen_bufs[5] == 15);

    /* Load 6-buf x2 disjoint 3-rotation table: Rot 0 [10,11], Rot 1 [12,13], Rot 2 [14,15] */
    for (c = 0u; c < 32u; ++c) { blk_words[c] = OPTI_PM4_NOP1; }
    assert(opti_flip_pacer_begin_swap_fg_update(&pacer) == 1);
    for (c = 0u; c < scnt; ++c) {
        const uint32_t prev = (c + scnt - 1u) % scnt;
        for (rot = 0u; rot < 3u; ++rot) {
            assert(opti_flip_pacer_set_swap_fg_slot_real(&pacer, c, rot, (int32_t)prev,
                                                         gen_bufs[rot * 2u], -1, gen_bufs[rot * 2u + 1u],
                                                         blk_words, 32u) == 1);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, sgen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0xCAFEu, NULL, NULL, 1u);
    assert(pacer.swap_fg_rot_count == 3u);

    /* (1) All 3 rotations busy on VoSubmitFlip -> waits 1 vblank outside swap_fg_readers and claims Rot 0 */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 100) == 0); /* Flip 1 warmup */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 101) == 0); /* Flip 2 -> Rot 0 [10,11] */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_voret.cur_disp_buf == 11 && g_voret.last_flip_rate == 0);
    assert(__atomic_load_n(&pacer.flip_rate_unlocked, __ATOMIC_ACQUIRE) == 1u);

    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 2, 1, 102) == 0); /* Flip 3 -> Rot 1 [12,13] */
    __atomic_store_n(&pacer.gpu_done_seq, 3u, __ATOMIC_RELEASE);          /* Mid-pacing sleep */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 103) == 0); /* Flip 4 -> Rot 2 [14,15] */

    /* All 3 rotations busy (Rot 0 on HDMI, Rot 1 & Rot 2 queued in ring): Flip 5 MUST wait 1 vblank and succeed */
    g_voret.vblank_waits           = 0u;
    g_voret.readers_seen_in_vblank = 0u;
    g_voret.step_worker_on_vblank  = 1;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 104) == 0); /* Flip 5 */
    g_voret.step_worker_on_vblank  = 0;

    assert(g_voret.vblank_waits == 1u);
    assert(g_voret.readers_seen_in_vblank == 0u);
    assert(__atomic_load_n(&pacer.stat_busy_buf_waits, __ATOMIC_RELAXED) >= 1u);
    assert(__atomic_load_n(&pacer.swap_fg_readers, __ATOMIC_SEQ_CST) == 0);
    assert(pacer.ring[5u % OPTI_FLIP_RING_SIZE].gen_count == 1u);
    assert(pacer.ring[5u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 1u);
    assert(pacer.ring[5u % OPTI_FLIP_RING_SIZE].gen_buf_idx == 10);
    assert(pacer.ring[5u % OPTI_FLIP_RING_SIZE].real_buf_idx == 11);

    /* Pump Flips 6..9 + drain worker -> 0 dropped FG frames across all 8 post-warmup frames! */
    g_voret.step_worker_on_vblank = 1;
    for (f = 6u; f <= 9u; ++f) {
        assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, (int32_t)((f - 1u) % 3u), 1, (int64_t)(100u + f)) == 0);
        (void)opti_flip_pacer_step_worker(&pacer);
    }
    g_voret.step_worker_on_vblank = 0;
    while (opti_flip_pacer_step_worker(&pacer) == 1) {}

    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.real_flips_presented == 9u && st.fg_flips_presented == 8u);
    assert(g_voret.last_flip_rate == 0 && __atomic_load_n(&pacer.flip_rate_unlocked, __ATOMIC_ACQUIRE) == 1u);

    /* (2) vo_wait_vblank == NULL with all 3 rotations busy MUST fail closed without hanging,
     *     and the transient 1-frame real-only skip MUST NOT thrash SetFlipRate back to 1! */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 110) == 0); /* Flip 10 */
    __atomic_store_n(&pacer.gpu_done_seq, 10u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 111) == 0); /* Flip 11 */
    pacer.ops.vo_wait_vblank = NULL;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 2, 1, 112) == 0); /* Flip 12 -> busy skip */
    assert(__atomic_load_n(&pacer.pub_seq, __ATOMIC_ACQUIRE) == 12u);
    assert(pacer.ring[12u % OPTI_FLIP_RING_SIZE].gen_count == 0u);
    assert(pacer.ring[12u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 0u);
    assert(__atomic_load_n(&pacer.swap_fg_readers, __ATOMIC_SEQ_CST) == 0);
    while (opti_flip_pacer_step_worker(&pacer) == 1) {}
    assert(g_voret.last_flip_rate == 0 && __atomic_load_n(&pacer.flip_rate_unlocked, __ATOMIC_ACQUIRE) == 1u);

    /* (3) Mid-wait opti_flip_pacer_pause MUST abort Pass 2 cleanly, leak 0 vo_submit_pending, and restore flip rate */
    pacer.ops.vo_wait_vblank = voret_wait_vblank;
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 113) == 0); /* Flip 13 -> owned real on HDMI */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 114) == 0); /* Flip 14 */
    __atomic_store_n(&pacer.gpu_done_seq, 14u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 2, 1, 115) == 0); /* Flip 15 */
    {
        const int pend_before = __atomic_load_n(&pacer.vo_submit_pending, __ATOMIC_SEQ_CST);
        g_voret.vblank_waits           = 0u;
        g_voret.readers_seen_in_vblank = 0u;
        g_voret.step_worker_on_vblank  = 0;
        g_voret.pause_on_vblank        = 1;
        assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 116) == 0); /* Flip 16 -> aborted mid-wait */
        g_voret.pause_on_vblank        = 0;
        assert(g_voret.vblank_waits == 1u);
        assert(g_voret.readers_seen_in_vblank == 0u);
        assert(pacer.ring[16u % OPTI_FLIP_RING_SIZE].gen_count == 0u);
        assert(pacer.ring[16u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 0u);
        assert(__atomic_load_n(&pacer.vo_submit_pending, __ATOMIC_SEQ_CST) == pend_before);
        assert(__atomic_load_n(&pacer.swap_fg_readers, __ATOMIC_SEQ_CST) == 0);
        assert(g_voret.last_flip_rate == 1);
    }

    while (opti_flip_pacer_step_worker(&pacer) == 1) {}
    assert(__atomic_load_n(&pacer.vo_submit_pending, __ATOMIC_SEQ_CST) == 0);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == OPTI_FLIP_SCANOUT_COUNT + OPTI_FLIP_VO_SUBMIT_SLOTS);
    assert(g_mock_sc.free_count == g_mock_sc.alloc_count);
    g_mock_vo_sub_label_ptr = NULL;
    g_voret.pacer           = NULL;
}

static uint64_t g_med_vb_now_ns = 0u;
static uint64_t g_med_vb_steps[12];
static uint32_t g_med_vb_len = 0u;
static uint32_t g_med_vb_idx = 0u;

static uint64_t mock_med_now_ns(void *ctx) {
    (void)ctx;
    return g_med_vb_now_ns;
}

static void test_adaptive_fg(void) {
    static OptiFlipPacer p;
    memset(&p, 0, sizeof(p));
    p.ops.now_ns = mock_med_now_ns;
    p.refresh_measured = p.swap_fg_ready = 1u;
    p.swap_fg_built_mode = OPTI_FG_FSR3;
    p.stat_gen_mfps = p.stat_real_mfps = 40000u;
    p.refresh_hz = 60u;
    assert(opti_flip_pacer_adaptive_mult(&p, 0, 3) == 3u);
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 3) == 2u);
    p.refresh_hz = 120u;
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 3) == 2u);
    p.adaptive_verified_120 = 1u;
    p.pub_seq = 1u;
    for (unsigned i = 1; i <= 42u; ++i) {
        g_med_vb_now_ns = p.stat_fps_last_ns = i * UINT64_C(100000000);
        assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == 2u);
    }
    /* Waiting on the same fresh sample must not require another frame.
     * Each safety guard still applies after the observation window. */
    p.worker_done = p.gpu_done_seq = 1u;
    p.swap_fg_readers = 1;
    g_med_vb_now_ns += UINT64_C(5000000);
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == 2u);
    p.swap_fg_readers = 0;
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == 3u);
    assert(opti_flip_pacer_adaptive_mult(&p, 0, 2) == 2u);
    g_med_vb_now_ns += UINT64_C(600000000);
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == 2u);
    for (unsigned i = 0; i <= 30u; ++i) {
        g_med_vb_now_ns += UINT64_C(100000000);
        p.stat_fps_last_ns = g_med_vb_now_ns;
        assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == (i == 30u ? 3u : 2u));
    }
    for (unsigned i = 0; i < 80u; ++i) {
        p.stat_real_mfps = i < 55u ? (i & 1u ? 48000u : 44000u) : 60000u;
        g_med_vb_now_ns += UINT64_C(100000000);
        p.stat_fps_last_ns = g_med_vb_now_ns;
        assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == (i < 70u ? 3u : 2u));
    }
    assert(opti_flip_pacer_adaptive_mult(&p, 0, 3) == 3u);
    g_med_vb_now_ns = 0u;
}

static void mock_med_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_med_vb_now_ns += (uint64_t)us * UINT64_C(1000);
}

static int32_t mock_med_wait_vblank(int32_t handle) {
    (void)handle;
    if (g_med_vb_len > 0u) {
        const uint32_t k = (g_med_vb_idx < g_med_vb_len) ? g_med_vb_idx : (g_med_vb_len - 1u);
        g_med_vb_now_ns += g_med_vb_steps[k];
        g_med_vb_idx++;
    } else {
        g_med_vb_now_ns += UINT64_C(16667000);
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_small_dcb_passthrough_antilag_gate_and_median_refresh(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[2048];
    static uint32_t      blk_words[200];
    OptiFlipPacerConfig  fpc;
    OptiFlipPacerOps     fpo;
    OptiFlipPacerStats   fst;
    OptiAgcCbHead        cb;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);
    uint64_t             flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint32_t             i;

    /* 1. Small present DCB (room=120 < min_w+72=305) with fg_antilag=1 on 60 Hz double-buffered
     *    swapchain MUST pass straight through to orig_fn with ZERO Anti-Lag sleeps and ZERO worker
     *    hijack, latch standby after 4 flips, and auto-recover cleanly if DCB headroom returns! */
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_vrr_env.now_ns         = UINT64_C(9000000000);
    g_vrr_env.cur_disp       = -1;
    g_vrr_env.vblank_step_ns = UINT64_C(16667000);

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.hdmi_120hz_boot_state = 0u;
    fpc.mem_budget_bytes      = UINT64_C(256) << 20;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_vrr_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = mock_vrr_submit_flip;
    fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
    fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
    fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = mock_vrr_now_ns;
    fpo.sleep_us              = mock_vrr_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1 /* fg_antilag=1 */);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x730000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x732000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);

    for (i = 0u; i < 200u; ++i) {
        blk_words[i] = OPTI_PM4_NOP1;
    }
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (i = 0u; i < 2u; ++i) {
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 0u, (int32_t)(i ^ 1u), 10, -1, 11, blk_words, 200u);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 1u, (int32_t)(i ^ 1u), 12, -1, 13, blk_words, 200u);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 2u, (int32_t)(i ^ 1u), 14, -1, 15, blk_words, 200u);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x4444u, NULL, NULL, 1u);
    /* Recorded body plus opening barrier and two GPU timestamps. */
    const uint32_t recorded_words = 200u + 17u + 2u * 8u;
    assert(pacer.swap_fg_min_words == recorded_words);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);

    /* Simulate Cyberpunk 2077 small present DCB: room = 120 dwords (< 200 + 72) */
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    for (i = 0u; i < 6u; ++i) {
        g_vrr_env.now_ns += UINT64_C(16667000);
        cb.up             = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (int32_t)(i & 1u), 1, (int64_t)(10u + i), 0) != 0u);
    }
    assert(g_mock_vo.orig_calls == 6u);
    assert(pacer.pub_seq == 0u);              /* ZERO worker hijack */
    assert(pacer.antilag.sleeps == 0u);       /* ZERO Anti-Lag slowdown */
    assert(pacer.diag_fg_reject_code == 1u);
    assert(pacer.diag_fg_reject_n == recorded_words);
    assert(pacer.diag_fg_reject_room == 120u);
    assert(pacer.small_dcb_standby == 1u);
    assert(opti_flip_pacer_is_active(&pacer) == 0);
    /* Periodic 50 ms set_enabled(1) MUST preserve truthful small-DCB standby detail */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(strcmp(fst.detail, "standby: small present DCB") == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.diag_fg_reject_logged == 1u);

    /* Auto-recovery when a large present DCB (room=2048) arrives */
    cb.top  = &dcb_buf[2048];
    cb.down = &dcb_buf[2048];
    cb.up   = &dcb_buf[0];
    g_vrr_env.now_ns += UINT64_C(16667000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 20, 0) != 0u);
    assert(pacer.small_dcb_standby == 0u);
    assert(pacer.pub_seq == 1u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    opti_flip_pacer_shutdown(&pacer);

    /* 2. Preemption-immune median refresh_measure: on a 60 Hz panel, a single thread preemption
     *    yielding a short 8.5 ms (or 4.023 ms) interval + paired long interval MUST NEVER falsely
     *    classify 60 Hz as 120 Hz! */
    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_is_agc_dcb       = 0u;
    fpc.spawn_thread          = 0u;
    fpc.hdmi_120hz_boot_state = 0u;

    memset(&fpo, 0, sizeof(fpo));
    fpo.vo_submit_flip = ue5_120_submit_flip;
    fpo.vo_wait_vblank = mock_med_wait_vblank;
    fpo.now_ns         = mock_med_now_ns;
    fpo.sleep_us       = mock_med_sleep_us;

    g_med_vb_now_ns   = UINT64_C(50000000000);
    g_med_vb_idx      = 0u;
    g_med_vb_len      = 9u;
    g_med_vb_steps[0] = UINT64_C(16667000); /* warmup */
    g_med_vb_steps[1] = UINT64_C(8500000);  /* dangerous preemption short dt in [6,11] ms! */
    g_med_vb_steps[2] = UINT64_C(24834000); /* paired long dt */
    for (i = 3u; i < 9u; ++i) {
        g_med_vb_steps[i] = UINT64_C(16667000);
    }

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    {
        const int32_t manual_gen[2] = { 10, 11 };
        opti_flip_pacer_set_gen_buffers(&pacer, manual_gen, 2u);
    }
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.refresh_settle_flips, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_measured, 0u, __ATOMIC_RELEASE);

    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 7, 0, 1, 1) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.refresh_measured == 1u);
    assert(pacer.refresh_hz == 60u);
    assert(pacer.hdmi_120hz_state == 0u);
    assert(pacer.vblank_ns == UINT64_C(16667000));
    opti_flip_pacer_shutdown(&pacer);
}

typedef struct MockRtAppSubEnv {
    uint32_t calls;
    uint64_t vas[8];
    uint32_t wcs[8];
    int64_t  fail_on_second;
} MockRtAppSubEnv;

static MockRtAppSubEnv g_rtapp_sub;

static uint32_t *pbz_lazy_chunk;
static unsigned pbz_lazy_opens;
static unsigned pbz_lazy_words = 120u;

static uint32_t *mock_rtapp_release_mem(void *dcb, uint8_t ev, int16_t ctrl, uint64_t a,
                                        int8_t b, void *va, uint32_t dsel, uint64_t data,
                                        uint16_t x, uint16_t g, int8_t y, int32_t z) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    uint32_t      *p;
    (void)ctrl; (void)a; (void)b; (void)dsel; (void)x; (void)g; (void)y; (void)z;
    if (pbz_lazy_chunk && cb && ev == 45u) {
        ++pbz_lazy_opens;
        assert(!cb->up);
        cb->bottom = cb->up = pbz_lazy_chunk;
        cb->down = cb->top = pbz_lazy_chunk + pbz_lazy_words;
    }
    if (!cb || !cb->up || !cb->down || (size_t)(cb->down - cb->up) < 8u) {
        return NULL;
    }
    p       = cb->up;
    cb->up += 8u;
    if (ev == 40u && va != NULL) {
        __atomic_store_n((volatile uint32_t *)va, (uint32_t)data, __ATOMIC_RELEASE);
    }
    return p;
}

static int64_t mock_rtapp_submit_dcb_s16(uint64_t a0, uint64_t a1, uint64_t a2,
                                         uint64_t a3, uint64_t a4, uint64_t a5) {
    const OptiAgcSubmitDesc *d = (const OptiAgcSubmitDesc *)(uintptr_t)a0;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5;
    if (d && g_rtapp_sub.calls < 8u) {
        g_rtapp_sub.vas[g_rtapp_sub.calls] = (uint64_t)(uintptr_t)d->words;
        g_rtapp_sub.wcs[g_rtapp_sub.calls] = d->word_count;
    }
    g_rtapp_sub.calls++;
    if (g_rtapp_sub.fail_on_second && g_rtapp_sub.calls == 2u) {
        return -1;
    }
    /* Simulate GPU executing closing 17w EOP RELEASE_MEM + PFP WAIT_REG_MEM64 at tail of appended FG IB1 */
    if (d && d->words && d->word_count >= 17u &&
        d->words[d->word_count - 17u] == OPTI_PS5VK_RELEASE_MEM_HDR &&
        d->words[d->word_count - 9u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR) {
        const uint64_t va = ((uint64_t)d->words[d->word_count - 13u] << 32) |
                            (uint64_t)d->words[d->word_count - 14u];
        const uint32_t lv = d->words[d->word_count - 12u];
        if (va != 0u) {
            __atomic_store_n((volatile uint32_t *)(uintptr_t)va, lv, __ATOMIC_RELEASE);
        }
    } else if (d && d->words && d->word_count >= 8u &&
               d->words[d->word_count - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR) {
        const uint64_t va = ((uint64_t)d->words[d->word_count - 4u] << 32) |
                            (uint64_t)d->words[d->word_count - 5u];
        const uint32_t lv = d->words[d->word_count - 3u];
        if (va != 0u) {
            __atomic_store_n((volatile uint32_t *)(uintptr_t)va, lv, __ATOMIC_RELEASE);
        }
    }
    return 0;
}

static OptiFlipPacer *pbz_switch_on_flip;
static uint64_t mock_pbz_native_cursor(void *dcb, int32_t handle, int32_t idx,
                                       int32_t mode, int64_t arg, uint64_t r9) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    (void)handle; (void)idx; (void)mode; (void)r9;
    g_mock_vo.orig_calls++;
    if (pbz_switch_on_flip) pbz_switch_on_flip->swap_gen++;
    cb->up = cb->bottom + 8;
    return (uint64_t)(uintptr_t)(arg ? cb->bottom + 4 : cb->up);
}

static OPTI_TEST_NOINLINE void test_small_dcb_render_thread_ib1_append(int late_cursor) {
    const int lazy_open = late_cursor == 9 || late_cursor == 10;
    if (lazy_open) late_cursor = late_cursor == 9 ? 1 : 6;
    const int reset_before_submit = late_cursor == 7 || late_cursor == 8;
    if (reset_before_submit) late_cursor = late_cursor == 7 ? 1 : 6;
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    /* Match both reported PBZ block sizes including opening fence and timestamps. */
    static uint32_t      blk_words[2429u - 17u - 16u];
    const uint32_t body_words = late_cursor ? (late_cursor == 5 ? 2429u : 2361u) - 33u : 200u;
    OptiFlipPacerConfig  fpc;
    OptiFlipPacerOps     fpo;
    OptiFlipPacerStats   fst;
    OptiAdapterContext   actx;
    OptiConfig           acfg;
    OptiAgcCbHead        cb;
    OptiAgcSubmitDesc    sdesc;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt  = UINT64_C(0x8000000022000000);
    uint64_t             flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t             s16_got  = (uint64_t)(uintptr_t)mock_rtapp_submit_dcb_s16;
    uint32_t             i;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    memset(&g_rtapp_sub, 0, sizeof(g_rtapp_sub));
    g_vrr_env.now_ns         = UINT64_C(12000000000);
    g_vrr_env.cur_disp       = -1;
    g_vrr_env.vblank_step_ns = UINT64_C(16667000);

    for (i = 0u; i < 120u; ++i) {
        dcb_buf[i] = OPTI_PM4_NOP1;
    }
    for (i = 0u; i < body_words; ++i) {
        blk_words[i] = OPTI_PM4_NOP1;
    }

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va          = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.hdmi_120hz_boot_state = 0u;
    fpc.mem_budget_bytes      = UINT64_C(256) << 20;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_rtapp_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = mock_vrr_submit_flip;
    fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
    fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
    fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = mock_vrr_now_ns;
    fpo.sleep_us              = mock_vrr_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x740000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x742000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);

    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (i = 0u; i < 2u; ++i) {
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 0u, (int32_t)(i ^ 1u), 10, -1, 11, blk_words, body_words);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 1u, (int32_t)(i ^ 1u), 12, -1, 13, blk_words, body_words);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 2u, (int32_t)(i ^ 1u), 14, -1, 15, blk_words, body_words);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x5555u, NULL, NULL, 1u);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);

    assert(pacer.swap_fg_min_words == body_words + 17u + 16u);

    if (late_cursor == 11 || late_cursor == 12 || late_cursor == 13) {
        /* pbfix: presentations already rise at rt=0/0. No prior SubmitDcb
         * match, staging slots or artificial write cursor on either flip. */
        static uint32_t fresh[2][4096];
        pacer.cfg.empty_present = late_cursor == 13;
        pacer.cfg.pbz_base = late_cursor == 11;
        pacer.cfg.pbz_pro = late_cursor == 12;
        pbz_lazy_words = 4096u;
        pbz_lazy_opens = 0u;
        for (i = 0; i < 2u; ++i) {
            memset(&cb, 0, sizeof(cb));
            pbz_lazy_chunk = fresh[i];
            g_vrr_env.now_ns += UINT64_C(34000000);
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (int32_t)(1u-i), 1, 0, 0) != 0u);
            assert(pbz_lazy_opens == i + 1u);
            assert(!pacer.rt_append_state && !pacer.rt_append_probes);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        pbz_lazy_chunk = NULL;
        pbz_lazy_words = 120u;
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.fg_flips_presented == 1u && fst.flip_fg_injected == 1u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
        return;
    }

    /* Install dcb_probe with Upscaler == OFF (idle bypass active!) and wire FG submit-append */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&acfg);
    acfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    memset(&actx, 0, sizeof(actx));
    actx.title_id              = "PPSA03974";
    actx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    actx.config                = &acfg;
    actx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&actx) == 0);
    opti_adapter_probe_set_fg_append(opti_flip_pacer_on_submit_dcb_rt, &pacer, &pacer.rt_append_active);

    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];

    if (late_cursor == 5 || late_cursor == 6) {
        pacer.cfg.pbz_pro = 1u;
        pacer.fg_multiplier = late_cursor == 5 ? OPTI_FG_MULT_X3 : OPTI_FG_MULT_X2;
    } else if (late_cursor == 4) {
        pacer.cfg.pbz_pro = 1u;
        cb.up = dcb_buf;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(pacer.rt_append_active && pacer.rt_append_probes == 1u);
        /* A separate chunk must not invalidate the outstanding probe. */
        static uint32_t other_words[120];
        OptiAgcCbHead other = {other_words, other_words + 120, NULL, other_words + 120};
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &other, 9, 0, 1, 1, 0) != 0u);
        assert(pacer.rt_append_active && pacer.rt_append_probe_va == (uintptr_t)dcb_buf);
        cb.up = NULL;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(!pacer.rt_append_active && !pacer.rt_append_probe_va);
        assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uintptr_t)dcb_buf, 1u, NULL, NULL) == -1);
        assert(!pacer.rt_append_need_bufs && pacer.rt_append_probes == 1u);
        assert(g_mock_vo.orig_calls == 3u && !pacer.pub_seq);
        g_mock_vo.orig_calls = 0u;
    } else {
        /* PBZ: four missed menu probes, invalid boundary, then a confirmed game DCB. */
        pacer.cfg.pbz_base = 1u;
        cb.up = dcb_buf;
        for (unsigned k = 0; k < 5u; ++k) {
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        }
        assert(pacer.rt_append_state == 4u && !pacer.rt_append_active);
        cb.up = NULL;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(!pacer.rt_append_state && !pacer.rt_append_probes && !pacer.rt_append_active);
        assert(g_mock_vo.orig_calls == 6u && !pacer.pub_seq);
        g_mock_vo.orig_calls = 0u;
    }
    if (late_cursor && late_cursor != 4) {
        /* PBZ rc=4/probes=0: native callback may create a valid cursor. Reject
         * an end pointer, accept only an aligned packet inside the written range. */
        pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
        const uint32_t menu_gen = pacer.swap_gen;
        pbz_switch_on_flip = &pacer;
        cb.up = NULL;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) == (uint64_t)(uintptr_t)(dcb_buf + 4));
        assert(!pacer.rt_append_active && !pacer.rt_append_probes && !pacer.pub_seq && g_mock_vo.orig_calls == 1u);
        pbz_switch_on_flip = NULL;
        pacer.swap_gen = menu_gen;
        g_mock_vo.orig_calls = 0u;
        cb.up = NULL;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 0, 0) == (uint64_t)(uintptr_t)(dcb_buf + 8));
        assert(!pacer.rt_append_active && !pacer.rt_append_probes);
        cb.up = NULL;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) == (uint64_t)(uintptr_t)(dcb_buf + 4));
        assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 1u);
        assert(g_mock_vo.orig_calls == 2u && !pacer.pub_seq && cb.up == dcb_buf + 8);
        assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 4u, NULL, NULL) == 0);
        assert(!pacer.rt_append_need_bufs);
        pacer.swap_gen++;
        assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uintptr_t)dcb_buf, 120u, NULL, NULL) == -1);
        assert(!pacer.rt_append_need_bufs && pacer.rt_append_state == 1u);
        pacer.swap_gen = menu_gen;
        if (late_cursor == 1 || late_cursor >= 5) {
            /* The reported Pro session switched to x2. */
            pacer.fg_multiplier = OPTI_FG_MULT_X2;
            pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        } else {
            /* A usable head can return immediately after miss four, or later. */
            const unsigned last = late_cursor == 3 ? 4u : 8u;
            for (unsigned k = 2u; k <= last; ++k) {
                cb.up = NULL;
                assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) ==
                       (uint64_t)(uintptr_t)(dcb_buf + 4));
                assert(g_mock_vo.orig_calls == k + 1u && !pacer.pub_seq);
                assert(pacer.rt_append_probes == (k < 4u ? k : 4u));
                assert(pacer.rt_append_active == (k <= 4u));
            }
            if (last == 8u) {
                assert(pacer.rt_append_state == 5u && !pacer.rt_append_probe_va);
                (void)opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 120u, NULL, NULL);
                assert(pacer.rt_append_state == 5u && !pacer.rt_append_need_bufs);
            } else {
                assert(pacer.rt_append_state == 1u && pacer.rt_append_active);
            }
            pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
            cb.up = dcb_buf;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
            assert(g_mock_vo.orig_calls == last + 2u && !pacer.pub_seq);
            assert(!pacer.pbz_last_probe_late);
            assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 1u && pacer.rt_append_active);
        }
    } else {
        /* 1. Exercise the normal probe, then confirm via the actual SubmitDcb hook. */
        cb.up = &dcb_buf[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(pacer.rt_append_state == 1u && pacer.rt_append_active == 1u && g_mock_vo.orig_calls == 1u);
    }
    sdesc.words      = dcb_buf;
    sdesc.word_count = 120u;
    sdesc._pad       = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(pacer.rt_append_state == 2u && pacer.rt_append_need_bufs == 1u &&
           pacer.rt_append_active == 0u && g_rtapp_sub.calls == 1u);

    /* 2. Worker allocates 2x64 KiB WB_ONION staging slots off the render thread */
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.vo_submit_ready == 1u && pacer.rt_append_need_bufs == 0u);

    if (late_cursor == 1 || late_cursor == 5 || late_cursor == 6) {
        /* Base and Pro: a confirmed packet does not make the next missing head writable. */
        const unsigned calls = g_mock_vo.orig_calls;
        const uint32_t before = g_vrr_env.sub_count;
        pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
        for (unsigned k = 0; k < 24u; ++k) {
            cb.up = NULL;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) ==
                   (uintptr_t)(dcb_buf + 4));
            assert(g_mock_vo.orig_calls == calls + k + 1u && !pacer.pub_seq);
            assert(pacer.rt_append_state == 2u && pacer.rt_append_probes == 1u);
            assert(!pacer.rt_append_active && !pacer.rt_append_need_bufs);
            assert(g_vrr_env.sub_count == before);
        }
        assert(strstr(pacer.detail, "invalid present DCB head") != NULL);
        pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    }

    /* 3. Flip 1 (real-only handoff next_seq==1) + Flip 2 (first appended FG frame next_seq==2!) */
    cb.up = &dcb_buf[0];
    if (lazy_open) {
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_opens = 0u;
        cb.up = NULL;
    }
    g_vrr_env.now_ns += UINT64_C(16667000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    memset(&g_rtapp_sub, 0, sizeof(g_rtapp_sub));
    cb.up = &dcb_buf[0];
    if (lazy_open) memset(&cb, 0, sizeof(cb));
    g_vrr_env.now_ns += UINT64_C(34000000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
    if (lazy_open) {
        assert(pbz_lazy_opens == 2u);
        pbz_lazy_chunk = NULL;
    }
    assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)&dcb_buf[0]);
    assert(pacer.rt_append_active == 1u);
    assert(pacer.diag_fg_fallback_used == 1u);
    assert(cb.up == &dcb_buf[8]); /* Only opening 8w CB-flush in small DCB; closing label is in appended IB1! */

    if (reset_before_submit) {
        const uint32_t staged = pacer.last_fg_gpu_label;
        const uint32_t submitted = g_vrr_env.sub_count;
        const uint32_t native = g_mock_vo.orig_calls;
        assert(staged && staged != g_vrr_env.gpu_label);
        cb.up = NULL;
        pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 4, 0) == (uintptr_t)(dcb_buf + 4));
        assert(g_mock_vo.orig_calls == native + 1u);
        assert(!pacer.rt_append_match_va && !pacer.rt_append_active);
        assert(pacer.rt_rejected_label == staged && pacer.last_fg_gpu_label != staged);
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
        assert(g_rtapp_sub.calls == 1u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_vrr_env.sub_count == submitted + 1u && g_vrr_env.sub_bufs[submitted] == 0);
        assert(!pacer.stat_label_timeouts && pacer.worker_done == pacer.pub_seq);
        goto cleanup_rt_append;
    }

    /* Same-thread SubmitDcb appends the recorded FG block plus its closing 17w EOP+PFP barrier! */
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_rtapp_sub.calls == 2u);
    assert(g_rtapp_sub.vas[0] == (uint64_t)(uintptr_t)dcb_buf && g_rtapp_sub.wcs[0] == 120u);
    assert(g_rtapp_sub.vas[1] == (uint64_t)(uintptr_t)pacer.vo_submit_va[0] &&
           g_rtapp_sub.wcs[1] == body_words + 17u + 2u * 8u + 17u);
    {
        const uint32_t *app_w = (const uint32_t *)pacer.vo_submit_va[0];
        const uint32_t  app_n = g_rtapp_sub.wcs[1];
        assert(app_w[app_n - 17u] == OPTI_PS5VK_RELEASE_MEM_HDR);
        assert(app_w[app_n - 9u]  == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
        assert(app_w[app_n - 8u]  == OPTI_PS5VK_WAIT_GEQUAL_PFP);
        assert(app_w[app_n - 5u]  == app_w[app_n - 12u]); /* WAIT ref_lo == RELEASE_MEM lbl */
    }
    assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);

    /* Worker presents generated + real_copy scanout buffers cleanly! */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(fst.fg_flips_presented == 1u);
    assert(fst.flip_fg_injected == 1u);

    /* Both clocks must expire. A stalled status must not mutate the queue. */
    {
        const uint64_t saved_now = g_vrr_env.now_ns;
        pacer.cfg.pbz_base = 0u;
        pacer.cfg.wukong_base = 1u;
        pacer.stat_fps_last_ns = saved_now;
        pacer.stat_hook_fps_last_ns = saved_now;
        g_vrr_env.now_ns += UINT64_C(1500000000);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strncmp(fst.detail, "presenting ", 11u) == 0);
        g_vrr_env.now_ns++;
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strcmp(fst.detail, "waiting: no recent game or FG flips") == 0);
        assert(fst.generated_fps == 0.0f && fst.fg_flips_presented == 1u);
        pacer.stat_hook_fps_last_ns = g_vrr_env.now_ns;
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strncmp(fst.detail, "presenting ", 11u) == 0);
        pacer.stat_hook_fps_last_ns = saved_now;
        pacer.cfg.wukong_base = 0u;
        pacer.cfg.pbz_base = 1u;
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strncmp(fst.detail, "presenting ", 11u) == 0);
        g_vrr_env.now_ns = saved_now;
    }

    /* 4. Append submit error immediately latches fail-closed state=3 -> clean orig_fn passthrough */
    memset(&g_rtapp_sub, 0, sizeof(g_rtapp_sub));
    const uint32_t previous_label = pacer.last_fg_gpu_label;
    assert(previous_label && previous_label == g_vrr_env.gpu_label);
    g_rtapp_sub.fail_on_second = 1;
    cb.up = &dcb_buf[0];
    g_vrr_env.now_ns += UINT64_C(34000000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 4, 0) != 0u);
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(pacer.rt_append_state == 3u && pacer.rt_append_active == 0u);
    assert(pacer.rt_rejected_label != 0u && pacer.rt_rejected_label != previous_label);
    for (unsigned i = 0; i < OPTI_FLIP_VO_SUBMIT_SLOTS; ++i) {
        assert(pacer.vo_submit_slot_lbl[i] != pacer.rt_rejected_label);
    }
    assert(pacer.last_fg_gpu_label == previous_label && g_vrr_env.gpu_label == previous_label);

cleanup_rt_append:

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&actx);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
}

/* =========================================================================
 * LSFG 4 aligned staging slots + Crimson first-registration capture tests
 * ========================================================================= */
typedef struct StagingTestEnv {
    uint8_t  mem[8][OPTI_FLIP_LSFG_VO_SUBMIT_BYTES];
    uint32_t alloc_calls;
    uint32_t successful_allocs;
    uint32_t free_calls;
    uint32_t live_count;
    uint32_t fail_call;
    uint64_t last_alloc_bytes;
    uint64_t last_alloc_align;
    struct {
        void    *va;
        int64_t  phys;
        uint64_t bytes;
        uint64_t align;
        int      live;
    } rec[16];
} StagingTestEnv;

static StagingTestEnv g_stg_env;

static void staging_env_reset(void) {
    memset(&g_stg_env, 0, sizeof(g_stg_env));
}

static int32_t staging_mock_alloc(void *ctx, uint64_t bytes, uint64_t align,
                                  int64_t *phys_out, void **va_out) {
    uint32_t call = g_stg_env.alloc_calls++;
    uint32_t rec  = g_stg_env.successful_allocs;
    (void)ctx;
    if (g_stg_env.fail_call != 0u && call + 1u == g_stg_env.fail_call) {
        *phys_out = -1;
        *va_out   = NULL;
        return -9;
    }
    assert(bytes > 0u && rec < 8u);
    g_stg_env.last_alloc_bytes = bytes;
    g_stg_env.last_alloc_align = align;
    g_stg_env.rec[rec].va    = g_stg_env.mem[rec];
    g_stg_env.rec[rec].phys  = (int64_t)(0x50000000ULL + (uint64_t)rec * 0x40000ULL);
    g_stg_env.rec[rec].bytes = bytes;
    g_stg_env.rec[rec].align = align;
    g_stg_env.rec[rec].live  = 1;
    g_stg_env.successful_allocs++;
    g_stg_env.live_count++;
    *phys_out = g_stg_env.rec[rec].phys;
    *va_out   = g_stg_env.rec[rec].va;
    return 0;
}

static void staging_mock_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    uint32_t i;
    (void)ctx;
    for (i = 0u; i < g_stg_env.successful_allocs; ++i) {
        if (g_stg_env.rec[i].live && g_stg_env.rec[i].va == va &&
            g_stg_env.rec[i].phys == phys) {
            assert(bytes == g_stg_env.rec[i].bytes);
            assert(g_stg_env.rec[i].align == 0x10000u || g_stg_env.rec[i].align == 0x200000u);
            g_stg_env.rec[i].live = 0;
            g_stg_env.free_calls++;
            assert(g_stg_env.live_count > 0u);
            g_stg_env.live_count--;
            return;
        }
    }
    assert(0 && "free of unknown/duplicate staging buffer");
}

static uint32_t staging_init_pacer(OptiFlipPacer *pacer, OptiFlipPacerConfig *fpc,
                                   uint8_t crimson_base, uint8_t pbz_base) {
    OptiFlipPacerOps ops;
    memset(fpc, 0, sizeof(*fpc));
    fpc->orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc->gpu_label_va     = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc->flip_is_agc_dcb  = 1u;
    fpc->spawn_thread     = 0u;
    fpc->mem_budget_bytes = UINT64_C(256) << 20;
    fpc->crimson_base     = crimson_base;
    fpc->pbz_base         = pbz_base;
    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = mock_rtapp_release_mem;
    ops.agc_cb_nop            = mock_vo_agc_cb_nop;
    ops.vo_submit_flip        = mock_vrr_submit_flip;
    ops.vo_get_flip_status    = mock_vrr_get_flip_status;
    ops.vo_wait_vblank        = mock_vrr_wait_vblank;
    ops.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = staging_mock_alloc;
    ops.dmem_free             = staging_mock_free;
    ops.now_ns                = mock_vrr_now_ns;
    ops.sleep_us              = mock_vrr_sleep_us;
    return opti_flip_pacer_init(pacer, fpc, &ops);
}

static OPTI_TEST_NOINLINE void test_lsfg4_staging_alignment_type_and_lifecycle(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  fpc;
    int                  types[3];

    /* 1. Arithmetic + memory type selection (64 KiB allocator quantum). */
    assert(OPTI_FLIP_VO_SUBMIT_BYTES == UINT64_C(0x10000));
    assert(OPTI_FLIP_VO_SUBMIT_ALIGN == UINT64_C(0x10000));
    assert(((uint64_t)(OPTI_FLIP_LSFG_MAX_WORDS + 17u) * sizeof(uint32_t)) == UINT64_C(131140));
    assert(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES == UINT64_C(0x30000));
    assert(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES == UINT64_C(196608));
    assert(opti_flip_pacer_dmem_type_order(OPTI_FLIP_VO_SUBMIT_BYTES, 0x10000u, types) == 1);
    assert(types[0] == 0 && types[1] == 0 && types[2] == 12);
    assert(opti_flip_pacer_dmem_type_order(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES, 0x10000u, types) == 1);
    assert(types[0] == 0 && types[1] == 0 && types[2] == 12);
    assert(opti_flip_pacer_dmem_type_order(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES, 0x20000u, types) == 0);
    assert(types[0] == 12 && types[1] == 12 && types[2] == 0);
    assert(opti_flip_pacer_dmem_type_order((uint64_t)OPTI_FLIP_LSFG_MAX_WORDS * 4u, 0x10000u, types) == 0);
    assert(types[0] == 12 && types[1] == 12 && types[2] == 0);
    assert(opti_flip_pacer_dmem_type_order(4096u, 0x10000u, types) == 0);
    assert(types[0] == 12 && types[1] == 12 && types[2] == 0);

    /* 2. Two aligned slots, no live resize across mode/generator resets. */
    staging_env_reset();
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    assert(staging_init_pacer(&pacer, &fpc, 1u, 0u) == 0);
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(g_stg_env.alloc_calls == 2u && g_stg_env.successful_allocs == 2u);
    assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    assert(g_stg_env.last_alloc_align == OPTI_FLIP_VO_SUBMIT_ALIGN);
    assert(pacer.vo_submit_ready == 1u && pacer.vo_submit_bytes == 0x30000u);
    assert(pacer.vo_submit_va[0] != NULL && pacer.vo_submit_va[1] != NULL);
    assert(pacer.vo_submit_va[0] != pacer.vo_submit_va[1]);
    {
        void *const va0 = pacer.vo_submit_va[0];
        void *const va1 = pacer.vo_submit_va[1];
        /* No resize when the build mode or generator switches/reset while live. */
        __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_LSFG, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        opti_flip_pacer_clear_swap_fg_blocks(&pacer);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == va0 && pacer.vo_submit_va[1] == va1);
        assert(pacer.vo_submit_bytes == 0x30000u);

        /* Unfinished GPU work: keep both slots alive, then free exact size. */
        __atomic_store_n(&pacer.vo_submit_pending, 1u, __ATOMIC_SEQ_CST);
        opti_flip_pacer_unregister_buffers(&pacer, 1);
        assert(g_stg_env.free_calls == 0u && g_stg_env.live_count == 2u);
        assert(pacer.vo_submit_ready == 1u && pacer.vo_submit_va[0] == va0 &&
               pacer.vo_submit_va[1] == va1);
        __atomic_store_n(&pacer.vo_submit_pending, 0u, __ATOMIC_SEQ_CST);
        opti_flip_pacer_unregister_buffers(&pacer, 1);
        assert(g_stg_env.free_calls == 2u && g_stg_env.live_count == 0u);
        assert(pacer.vo_submit_ready == 0u && pacer.vo_submit_bytes == 0u);
    }
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);

    /* 3. Partial OOM cleanup frees the first slot at the exact aligned size. */
    staging_env_reset();
    assert(staging_init_pacer(&pacer, &fpc, 0u, 1u) == 0);
    g_stg_env.fail_call = 2u;
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 1u);
    assert(g_stg_env.live_count == 0u);
    assert(pacer.vo_submit_ready == 0u && pacer.vo_submit_bytes == 0u);
    assert(__atomic_load_n(&pacer.rt_append_state, __ATOMIC_ACQUIRE) == 3u);
    assert(__atomic_load_n(&pacer.rt_append_active, __ATOMIC_ACQUIRE) == 0u);
    g_stg_env.fail_call = 0u;
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(g_stg_env.alloc_calls == 4u && g_stg_env.live_count == 2u);
    assert(pacer.vo_submit_ready == 1u && pacer.vo_submit_bytes == 0x30000u);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
    assert(g_stg_env.free_calls == 3u);

    /* 4. Legacy/other titles keep 64 KiB slots; live switch to LSFG fails closed
     *    without freeing or resizing the existing slots. PBZ/Crimson reserve
     *    192 KiB from their first FSR allocation. */
    staging_env_reset();
    assert(staging_init_pacer(&pacer, &fpc, 0u, 0u) == 0);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(g_stg_env.alloc_calls == 2u && g_stg_env.last_alloc_bytes == OPTI_FLIP_VO_SUBMIT_BYTES);
    assert(pacer.vo_submit_ready == 1u && pacer.vo_submit_bytes == 0x10000u);
    {
        void *const va0 = pacer.vo_submit_va[0];
        void *const va1 = pacer.vo_submit_va[1];
        __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_LSFG, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_state, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == va0 && pacer.vo_submit_va[1] == va1);
        assert(pacer.vo_submit_bytes == 0x10000u);
        assert(__atomic_load_n(&pacer.rt_append_state, __ATOMIC_ACQUIRE) == 3u);
    }
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u && g_stg_env.free_calls == 2u);

    staging_env_reset();
    assert(staging_init_pacer(&pacer, &fpc, 0u, 1u) == 0);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.vo_submit_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
}

static OPTI_TEST_NOINLINE void test_pbz_fsr_start_lsfg_switch_and_oom(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  fpc;
    static const struct {
        uint8_t pbz_base;
        uint8_t pbz_pro;
    } cases[2] = {
        { 1u, 0u },
        { 0u, 1u }
    };
    uint32_t ci;

    for (ci = 0u; ci < 2u; ++ci) {
        void *va0;
        void *va1;

        staging_env_reset();
        memset(&g_vrr_env, 0, sizeof(g_vrr_env));
        memset(&g_mock_sc, 0, sizeof(g_mock_sc));
        assert(staging_init_pacer(&pacer, &fpc, 0u, cases[ci].pbz_base) == 0);
        pacer.cfg.pbz_base = cases[ci].pbz_base;
        pacer.cfg.pbz_pro  = cases[ci].pbz_pro;

        /* Start in FSR3 with the PBZ small-DCB path: both Base and Pro must
         * reserve the full LSFG staging slot size before any live switch. */
        __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(pacer.vo_submit_ready == 1u);
        assert(pacer.vo_submit_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 0u);
        assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        va0 = pacer.vo_submit_va[0];
        va1 = pacer.vo_submit_va[1];

        /* Live FSR3 -> LSFG x2 switch reuses the existing GPU-visible slots;
         * no resize/free is attempted and staging stays ready. */
        __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_LSFG, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_state, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(pacer.vo_submit_ready == 1u);
        assert(pacer.vo_submit_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        assert(pacer.vo_submit_va[0] == va0 && pacer.vo_submit_va[1] == va1);
        assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 0u);
        assert(__atomic_load_n(&pacer.rt_append_state, __ATOMIC_ACQUIRE) == 0u);

        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u && g_stg_env.free_calls == 2u);
    }

    /* OOM on the second Pro staging slot fails closed, releases the first
     * slot at the reserved size, and never leaks or leaves stale readiness. */
    staging_env_reset();
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    assert(staging_init_pacer(&pacer, &fpc, 0u, 0u) == 0);
    pacer.cfg.pbz_pro = 1u;
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    g_stg_env.fail_call = 2u;
    __atomic_store_n(&pacer.rt_append_need_bufs, 1u, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(g_stg_env.alloc_calls == 2u && g_stg_env.free_calls == 1u);
    assert(g_stg_env.successful_allocs == 1u && g_stg_env.live_count == 0u);
    assert(pacer.vo_submit_ready == 0u && pacer.vo_submit_bytes == 0u);
    assert(__atomic_load_n(&pacer.rt_append_state, __ATOMIC_ACQUIRE) == 3u);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
}

static OPTI_TEST_NOINLINE void test_crimson_first_registration_and_hdr_reregistration(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  fpc;
    OptiFlipPacerOps     fpo;
    OptiFlipPacerStats   fst;
    OptiVideoOutBuffer   gb_sdr[3];
    OptiVideoOutBuffer   gb_hdr[3];
    uint8_t              attr_sdr[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint8_t              attr_hdr[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);
    uint64_t             hdr_fmt = UINT64_C(0x8100000022000000);
    uint32_t             i;

    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    g_vrr_env.now_ns = UINT64_C(30000000000);
    memset(&fpc, 0, sizeof(fpc));
    fpc.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.crimson_base     = 1u;
    fpc.gpu_label_va     = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc.flip_is_agc_dcb  = 1u;
    fpc.mem_budget_bytes = UINT64_C(256) << 20;
    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_rtapp_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = mock_vrr_submit_flip;
    fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
    fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
    fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    fpo.vo_set_buf_attr2      = mock_sc_set_attr2;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = mock_vrr_now_ns;
    fpo.sleep_us              = mock_vrr_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);

    memset(gb_sdr, 0, sizeof(gb_sdr));
    memset(gb_hdr, 0, sizeof(gb_hdr));
    for (i = 0u; i < 3u; ++i) {
        gb_sdr[i].data = (void *)(uintptr_t)(UINT64_C(0x740000000) + (uint64_t)i * UINT64_C(0x2000000));
        gb_hdr[i].data = (void *)(uintptr_t)(UINT64_C(0x780000000) + (uint64_t)i * UINT64_C(0x2000000));
    }
    memset(attr_sdr, 0, sizeof(attr_sdr));
    memset(attr_hdr, 0, sizeof(attr_hdr));
    memcpy(attr_sdr + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    memcpy(attr_hdr + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    /* When the module is attached before registration (e.g. early startup),
     * FG OFF must still capture the first RegisterBuffers2 so enabling LSFG
     * later needs no second registration/HDR toggle. Deferred OFF/OFF attach
     * remains unchanged in the loader and is regression-tested separately. */
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, gb_sdr, 3, attr_sdr, 0, NULL) == 0);
    assert(pacer.swap_captured == 1u && pacer.game_attr80_valid == 1u);
    assert(pacer.buffers_registered == 0u && g_mock_sc.alloc_count == 0u);
    assert(pacer.scanout_width == 3840u && pacer.scanout_height == 2160u && pacer.scanout_hdr == 0u);

    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(pacer.buffers_registered == 1u && pacer.reg_tier == 1u);
    assert(g_mock_sc.alloc_count > 0u && g_mock_sc.free_count == 0u);
    assert(pacer.reg_handle == 9);

    /* HDR re-registration: tear down the old FG set and register a fresh one
     * with the new native attr/format, no leak after final shutdown. */
    {
        const uint32_t old_allocs = g_mock_sc.alloc_count;
        const uint32_t gen_before = pacer.swap_gen;
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, gb_hdr, 3, attr_hdr, 0, NULL) == 0);
        assert(pacer.swap_gen == gen_before + 1u);
        assert(pacer.scanout_hdr == 1u && pacer.format_matched == 1u);
        assert(pacer.buffers_registered == 1u && pacer.reg_tier == 1u);
        assert(g_mock_sc.unreg_calls >= 1u);
        assert(g_mock_sc.free_count == old_allocs);
        assert(g_mock_sc.alloc_count == old_allocs * 2u);
        assert(pacer.game_buf0_metadata == gb_hdr[0].metadata);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.swap_reconfigs >= 1u);
    }

    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
}

/* Recorded block = 17w opening barrier + 8w start TS + body + 8w end TS = 21,971 words. */
#define PBZ_LSFG_TEST_BODY_WORDS    21938u
#define PBZ_LSFG_TEST_RECORDED_WORDS (PBZ_LSFG_TEST_BODY_WORDS + 17u + 16u)
/* Verified FGNG 4K x3 worst-case graph frame = 22,072 words. */
#define PBZ_LSFG_X3_MAX_BODY_WORDS   22072u
static uint32_t g_pbz_lsfg_body[PBZ_LSFG_TEST_BODY_WORDS];
static uint32_t g_pbz_lsfg_x3_max_body[PBZ_LSFG_X3_MAX_BODY_WORDS];

static void pbz_lsfg_publish_block_mult(OptiFlipPacer *pacer, uint32_t body_words,
                                        uint32_t adds, uint32_t mult) {
    uint32_t c;
    uint32_t r;
    assert(opti_flip_pacer_begin_lsfg_update(pacer) == 1);
    for (c = 0u; c < pacer->swap_buf_count; ++c) {
        for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
            assert(opti_flip_pacer_set_swap_fg_slot_real_ex(
                       pacer, c, r, (int32_t)(c ^ 1u), pacer->gen_bufs[0], -1,
                       pacer->gen_bufs[1], g_pbz_lsfg_body, body_words,
                       (uint8_t)adds, 1u) == 1);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(pacer, pacer->swap_gen, (uint32_t)OPTI_FG_LSFG,
                                          mult, 0x7777u, NULL, NULL, 1u);
    assert(pacer->swap_fg_ready == 1u && pacer->lsfg_ready_gen != 0u);
}

static void pbz_lsfg_publish_block(OptiFlipPacer *pacer, uint32_t body_words, uint32_t adds) {
    pbz_lsfg_publish_block_mult(pacer, body_words, adds, (uint32_t)OPTI_FG_MULT_X2);
}

static OPTI_TEST_NOINLINE void test_fg_reject_latest_event_and_mode_reset(void) {
    static OptiFlipPacer pacer;
    static uint32_t      fsr_body[200];
    static uint32_t      dcb_buf[2048];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);
    OptiSharedState     *shm;
    char                 lines[32][OPTI_LOG_LINE_LEN];
    size_t               nlog;
    size_t               li;
    int                  saw_code7 = 0;
    int                  saw_code1 = 0;
    int                  saw_standby4 = 0;
    int                  saw_standby1 = 0;
    int                  saw_stale_standby = 0;
    uint32_t             epoch_before;
    uint32_t             epoch_after;
    uint32_t             cur;
    uint32_t             i;

    shm = opti_core_ipc_create();
    assert(shm != NULL);
    opti_core_log_init(shm, NULL, (uint8_t)OPTI_LOG_INFO);

    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    g_vrr_env.now_ns          = UINT64_C(50000000000);
    g_vrr_env.cur_disp        = -1;
    g_vrr_env.vblank_step_ns  = UINT64_C(20845000); /* PB0 48 Hz VRR LFC cadence */
    for (i = 0u; i < 200u; ++i) fsr_body[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < 2048u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    assert(staging_init_pacer(&pacer, &fpc, 0u, 0u) == 0);
    pacer.cfg.pbz_base = 0u;
    pacer.cfg.pbz_pro  = 1u;
    pacer.cfg.hdmi_120hz_boot_state = 1u;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x740000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x742000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);

    /* Six owned buffers: two disjoint x3 triples [10,11,12] / [13,14,15]. */
    assert(opti_flip_pacer_begin_swap_fg_update(&pacer) == 1);
    for (cur = 0u; cur < 2u; ++cur) {
        assert(opti_flip_pacer_set_swap_fg_slot_real(
                   &pacer, cur, 0u, (int32_t)(cur ^ 1u), 10, 11, 12, fsr_body, 200u) == 1);
        assert(opti_flip_pacer_set_swap_fg_slot_real(
                   &pacer, cur, 1u, (int32_t)(cur ^ 1u), 13, 14, 15, fsr_body, 200u) == 1);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X3, 0x5151u, NULL, NULL, 1u);
    assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_rot_count == 2u);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.vrr_verified_120, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    pacer.base_flip_rate = 2;
    pacer.period_ns      = UINT64_C(8341666) * 3u;
    pacer.vblank_ns      = UINT64_C(8341666);

    memset(&cb, 0, sizeof(cb));
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[2048];
    cb.down   = &dcb_buf[2048];

    /* Frame 1 handoff + Frame 2 inline x3 keep two frames in flight. Frame 3
     * then hits the 6-buffer x3 one-in-flight limit and records code 7. */
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
    cb.up = &dcb_buf[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
    assert(pacer.diag_fg_reject_code == 7u && pacer.diag_fg_reject_n == 0u &&
           pacer.diag_fg_reject_room == 0u);
    (void)opti_flip_pacer_step_worker(&pacer);
    while (opti_flip_pacer_step_worker(&pacer) == 1) {
    }
    assert(pacer.diag_fg_reject_logged == 1u);

    nlog = opti_ipc_log_copy_recent(shm, lines, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(lines[li], "agc_fg_diag: fb=0 code=7 n=0 room=0") != NULL) {
            saw_code7 = 1;
        }
    }
    assert(saw_code7 == 1);

    /* Periodic set_enabled with the same multiplier must not reset diagnostics. */
    epoch_before = __atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
    assert(__atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE) == epoch_before);
    assert(pacer.diag_fg_reject_logged == 1u && pacer.diag_fg_reject_code == 7u);

    /* FSR x3 -> LSFG x3 is a real mode change: diagnostics reset without
     * touching active render state. Four small/invalid present DCBs then leave
     * the latest event (code 4, n=21,971, room=0), not the stale FSR code 7. */
    pbz_lsfg_publish_block_mult(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 2u,
                                (uint32_t)OPTI_FG_MULT_X3);
    epoch_after = __atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE);
    assert(epoch_after > epoch_before);
    assert(pacer.diag_fg_reject_logged == 0u);
    assert(pacer.small_dcb_logged == 0u && pacer.small_dcb_standby == 0u);
    assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);

    for (i = 0u; i < 4u; ++i) {
        if (i > 0u) {
            pbz_lsfg_publish_block_mult(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 2u,
                                        (uint32_t)OPTI_FG_MULT_X3);
        }
        assert(__atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE) == epoch_after);
        memset(&cb, 0, sizeof(cb));
        cb.bottom = &dcb_buf[0];
        cb.top    = &dcb_buf[120];
        cb.down   = &dcb_buf[120];
        cb.up     = NULL; /* invalid/empty present head -> small-DCB code 4 */
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, (i & 1u) ? 0 : 1,
                                               1, (int64_t)(100u + i), 0) != 0u);
        assert(pacer.diag_fg_reject_code == 4u);
        assert(pacer.diag_fg_reject_n == PBZ_LSFG_TEST_RECORDED_WORDS);
        assert(pacer.diag_fg_reject_room == 0u);
        if (i < 3u) {
            assert(pacer.small_dcb_standby == 0u);
        }
    }
    assert(pacer.small_dcb_standby == 1u);
    assert(pacer.diag_fg_reject_logged == 0u && pacer.small_dcb_logged == 0u);

    /* Different reject in the SAME epoch before the worker services the log:
     * code 1 with 8 words of room still updates the general latest-reject
     * snapshot, but the standby log must keep the entry snapshot (code 4). */
    pbz_lsfg_publish_block_mult(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 2u,
                                (uint32_t)OPTI_FG_MULT_X3);
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &dcb_buf[0];
    cb.up     = &dcb_buf[0];
    cb.down   = &dcb_buf[8];
    cb.top    = &dcb_buf[8];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 120, 0) != 0u);
    assert(pacer.diag_fg_reject_code == 1u);
    assert(pacer.diag_fg_reject_n == PBZ_LSFG_TEST_RECORDED_WORDS);
    assert(pacer.diag_fg_reject_room == 8u);
    assert(pacer.small_dcb_standby == 1u);
    assert(pacer.diag_fg_reject_logged == 0u && pacer.small_dcb_logged == 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.diag_fg_reject_logged == 1u && pacer.small_dcb_logged == 1u);

    nlog = opti_ipc_log_copy_recent(shm, lines, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(lines[li], "agc_fg_diag: fb=0 code=1 n=21971 room=8") != NULL) {
            saw_code1 = 1;
        }
        if (strstr(lines[li], "small_dcb_standby: rc=4 min_w=21971 room=0") != NULL) {
            saw_standby4 = 1;
        }
        if (strstr(lines[li], "small_dcb_standby: rc=1") != NULL ||
            strstr(lines[li], "small_dcb_standby: rc=7") != NULL) {
            saw_standby1 = 1;
        }
        if (strstr(lines[li], "small_dcb_standby: rc=7") != NULL) {
            saw_stale_standby = 1;
        }
    }
    assert(saw_code1 == 1);
    assert(saw_standby4 == 1);
    assert(saw_standby1 == 0);
    assert(saw_stale_standby == 0);

    /* LSFG x3 -> x2 is a real multiplier change: clear standby/log/probe state
     * so the active x2 route can re-probe without a restart. */
    epoch_before = __atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    epoch_after = __atomic_load_n(&pacer.diag_fg_epoch, __ATOMIC_ACQUIRE);
    assert(epoch_after > epoch_before);
    assert(pacer.small_dcb_standby == 0u);
    assert(pacer.small_dcb_logged == 0u && pacer.diag_fg_reject_logged == 0u);
    assert(pacer.diag_fg_fallback_used == 0u);
    assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);

    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
    opti_core_log_init(NULL, NULL, (uint8_t)OPTI_LOG_INFO);
    opti_core_ipc_destroy(shm);
}

static void pbz_pro_publish_fsr(OptiFlipPacer *p, const uint32_t *body,
                                uint32_t body_words, uint32_t mult, uint32_t hash) {
    uint32_t cur;
    uint32_t rot;
    const uint32_t rot_count = (mult >= 3u) ? 2u : 3u;
    assert(p && p->swap_buf_count == 2u && p->gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
    assert(opti_flip_pacer_begin_swap_fg_update(p) == 1);
    for (cur = 0u; cur < 2u; ++cur) {
        for (rot = 0u; rot < rot_count; ++rot) {
            if (mult >= 3u) {
                const uint32_t g = rot * 3u;
                assert(opti_flip_pacer_set_swap_fg_slot_real(
                           p, cur, rot, (int32_t)(cur ^ 1u),
                           p->gen_bufs[g], p->gen_bufs[g + 1u], p->gen_bufs[g + 2u],
                           body, body_words) == 1);
            } else {
                const uint32_t r = rot * 2u;
                assert(opti_flip_pacer_set_swap_fg_slot_real(
                           p, cur, rot, (int32_t)(cur ^ 1u),
                           p->gen_bufs[r], -1, p->gen_bufs[r + 1u],
                           body, body_words) == 1);
            }
        }
    }
    opti_flip_pacer_commit_swap_fg_update(p, p->swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          mult, hash, NULL, NULL, 1u);
    assert(p->swap_fg_ready == 1u && p->swap_fg_rot_count == rot_count);
}

static void pbz_publish_lsfg(OptiFlipPacer *p, const uint32_t *body,
                             uint32_t body_words, uint32_t mult, uint32_t adds) {
    const uint32_t nb = __atomic_load_n(&p->gen_buf_count, __ATOMIC_ACQUIRE);
    const int      x3 = mult >= (uint32_t)OPTI_FG_MULT_X3;
    uint32_t       cur;
    uint32_t       rot;
    uint32_t       rot_count;

    assert(p && p->swap_buf_count == 2u &&
           nb >= OPTI_FLIP_SCANOUT_MIN && nb <= OPTI_FLIP_SCANOUT_COUNT);
    if (x3 && nb >= OPTI_FLIP_SCANOUT_4BUF) {
        rot_count = (nb >= OPTI_FLIP_SCANOUT_COUNT) ? 2u : OPTI_FLIP_SWAP_FG_ROTATIONS;
    } else if (x3) {
        rot_count = OPTI_FLIP_SWAP_FG_PARITIES;
    } else {
        rot_count = (nb >= OPTI_FLIP_SCANOUT_COUNT) ? 3u : OPTI_FLIP_SWAP_FG_PARITIES;
    }
    assert(adds <= (x3 ? 2u : 1u));
    assert(opti_flip_pacer_begin_lsfg_update(p) == 1);
    for (cur = 0u; cur < 2u; ++cur) {
        for (rot = 0u; rot < rot_count; ++rot) {
            uint32_t g0;
            uint32_t g1 = 0u;
            int32_t  b0 = -1;
            int32_t  b1 = -1;
            if (x3 && nb >= OPTI_FLIP_SCANOUT_COUNT) {
                g0 = rot * 3u;
                g1 = g0 + 1u;
            } else if (x3 && nb >= OPTI_FLIP_SCANOUT_4BUF) {
                g0 = (rot * 3u) % OPTI_FLIP_SCANOUT_4BUF;
                g1 = (g0 + 1u) % OPTI_FLIP_SCANOUT_4BUF;
            } else if (x3) {
                g0 = rot % nb;
                g1 = (rot + 1u) % nb;
            } else if (nb >= OPTI_FLIP_SCANOUT_COUNT) {
                g0 = rot * 2u;
            } else if (nb >= OPTI_FLIP_SCANOUT_4BUF) {
                g0 = rot * 2u;
            } else {
                g0 = rot;
            }
            if (adds > 0u && g0 < nb) {
                b0 = p->gen_bufs[g0];
            }
            if (adds >= 2u && g1 < nb) {
                b1 = p->gen_bufs[g1];
            }
            assert(opti_flip_pacer_set_swap_fg_slot_real_ex(
                       p, cur, rot, (int32_t)(cur ^ 1u), b0, b1, -1,
                       body, body_words, (uint8_t)adds, 1u) == 1);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(p, p->swap_gen, (uint32_t)OPTI_FG_LSFG,
                                          mult, 0x7777u, NULL, NULL, 1u);
    assert(p->swap_fg_ready == 1u && p->lsfg_ready_gen != 0u &&
           p->swap_fg_rot_count == rot_count);
}

static void pbz_pro_publish_lsfg(OptiFlipPacer *p, const uint32_t *body,
                                 uint32_t body_words, uint32_t mult, uint32_t adds) {
    pbz_publish_lsfg(p, body, body_words, mult, adds);
}

static void pbz_seq_init(OptiFlipPacer *p, OptiFlipPacerConfig *fpc,
                         uint32_t mult, int pro, uint64_t mem_budget_bytes,
                         const uint32_t *dcb_buf) {
    OptiVideoOutBuffer game_bufs[2];
    uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    const uint64_t      sdr_fmt = UINT64_C(0x8000000022000000);

    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    pbz_lazy_chunk     = NULL;
    pbz_lazy_words     = 120u;
    pbz_switch_on_flip = NULL;
    g_vrr_env.now_ns         = UINT64_C(60000000000);
    g_vrr_env.cur_disp       = -1;
    g_vrr_env.vblank_step_ns = UINT64_C(20845000); /* 120 Hz VRR LFC */
    assert(staging_init_pacer(p, fpc, 0u, 0u) == 0);
    p->cfg.mem_budget_bytes = mem_budget_bytes;
    p->cfg.pbz_base        = pro ? 0u : 1u;
    p->cfg.pbz_pro         = pro ? 1u : 0u;
    p->cfg.empty_present   = 0u;
    p->cfg.hdmi_120hz_boot_state = 1u;
    p->cfg.orig_flip_va    = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
    opti_flip_pacer_set_enabled(p, 1, mult, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x740000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x742000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(p, 9, 0, 0, game_bufs, 2,
                                                attr80, 0, NULL) == 0);
    assert(p->gen_buf_count >= OPTI_FLIP_SCANOUT_MIN);
    assert(p->gen_bufs[0] >= 0 && p->gen_bufs[p->gen_buf_count - 1u] >= 0);
    __atomic_store_n(&p->refresh_measured, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->vrr_verified_120, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->refresh_hz, 120u, __ATOMIC_RELEASE);
    p->base_flip_rate = 2;
    p->period_ns      = UINT64_C(8341666) * 3u;
    p->vblank_ns      = UINT64_C(8341666);
    (void)dcb_buf;
}

static void pbz_pro_init_seq(OptiFlipPacer *p, OptiFlipPacerConfig *fpc,
                             uint32_t mult, const uint32_t *dcb_buf) {
    pbz_seq_init(p, fpc, mult, 1, UINT64_C(256) << 20, dcb_buf);
    assert(p->gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
}

static void pbz_probe_confirm_valid(OptiFlipPacer *p, uint32_t *dcb_buf,
                                    int32_t buf_idx, int64_t arg) {
    OptiAgcCbHead cb;
    const uint32_t orig_before = g_mock_vo.orig_calls;
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &dcb_buf[0];
    cb.up     = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    assert(opti_flip_pacer_on_agc_set_flip(p, &cb, 9, buf_idx, 1, arg, 0) != 0u);
    assert(g_mock_vo.orig_calls == orig_before + 1u);
    assert(p->rt_append_state == 1u && p->rt_append_active == 1u &&
           p->rt_append_probes == 1u);
    assert(p->rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[0]);
    assert(opti_flip_pacer_on_submit_dcb_rt(p, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            NULL, NULL) == -1);
    assert(p->rt_append_state == 2u && p->rt_append_active == 0u &&
           p->rt_append_need_bufs == 1u);
}

static void pbz_pro_probe_confirm(OptiFlipPacer *p, uint32_t *dcb_buf,
                                  int32_t buf_idx, int64_t arg) {
    OptiAgcCbHead cb;
    const uint32_t orig_before = g_mock_vo.orig_calls;
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    cb.up     = NULL;
    assert(opti_flip_pacer_on_agc_set_flip(p, &cb, 9, buf_idx, 1, arg, 0) != 0u);
    assert(g_mock_vo.orig_calls == orig_before + 1u);
    assert(p->rt_append_state == 1u && p->rt_append_active == 1u &&
           p->rt_append_probes == 1u);
    assert(p->rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[4]);
    assert(opti_flip_pacer_on_submit_dcb_rt(p, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            NULL, NULL) == -1);
    assert(p->rt_append_state == 2u && p->rt_append_active == 0u &&
           p->rt_append_need_bufs == 1u);
}

static void pbz_assert_worker_order(OptiFlipPacer *p, uint32_t expect_gen,
                                    uint32_t expect_real) {
    const uint64_t seq = __atomic_load_n(&p->pub_seq, __ATOMIC_ACQUIRE);
    const OptiFlipSlot slot = p->ring[seq % OPTI_FLIP_RING_SIZE];
    uint64_t fg0;
    uint64_t real0;
    uint64_t inj0;
    uint32_t i;

    assert(seq > 0u && slot.seq == seq);
    assert(slot.gen_count == expect_gen);
    if (expect_gen >= 1u) {
        assert(slot.gen_buf_idx >= 0);
    }
    if (expect_gen >= 2u) {
        assert(slot.gen_buf_idx2 >= 0 && slot.gen_buf_idx2 != slot.gen_buf_idx);
    }
    fg0   = __atomic_load_n(&p->stat_fg_presented, __ATOMIC_RELAXED);
    real0 = __atomic_load_n(&p->stat_real_presented, __ATOMIC_RELAXED);
    inj0  = __atomic_load_n(&p->stat_flip_fg_injected, __ATOMIC_RELAXED);
    g_vrr_env.sub_count = 0u;
    assert(opti_flip_pacer_step_worker(p) == 1);
    assert(g_vrr_env.sub_count == expect_gen + (expect_real ? 1u : 0u));
    for (i = 0u; i < expect_gen; ++i) {
        const int32_t eb = (i == 0u) ? slot.gen_buf_idx : slot.gen_buf_idx2;
        assert(g_vrr_env.sub_bufs[i] == eb);
        if (i > 0u) {
            assert(g_vrr_env.sub_bufs[i] != g_vrr_env.sub_bufs[0]);
        }
    }
    if (expect_real) {
        const int32_t er =
            (slot.real_buf_idx >= 0) ? slot.real_buf_idx : slot.game_buf_idx;
        assert(g_vrr_env.sub_bufs[expect_gen] == er);
        if (expect_gen > 0u) {
            assert(g_vrr_env.sub_bufs[expect_gen] != g_vrr_env.sub_bufs[0]);
        }
        if (expect_gen > 1u) {
            assert(g_vrr_env.sub_bufs[expect_gen] != g_vrr_env.sub_bufs[1]);
        }
    }
    for (i = 1u; i < g_vrr_env.sub_count; ++i) {
        assert(g_vrr_env.sub_ts[i] >= g_vrr_env.sub_ts[i - 1u]);
    }
    assert(__atomic_load_n(&p->stat_fg_presented, __ATOMIC_RELAXED) == fg0 + expect_gen);
    assert(__atomic_load_n(&p->stat_real_presented, __ATOMIC_RELAXED) == real0 + expect_real);
    assert(__atomic_load_n(&p->stat_flip_fg_injected, __ATOMIC_RELAXED) == inj0);
    assert(__atomic_load_n(&p->worker_done, __ATOMIC_ACQUIRE) == seq);
}

static void pbz_pro_handoff_empty(OptiFlipPacer *p, uint32_t *dcb_buf,
                                  int32_t buf_idx, int64_t arg) {
    OptiAgcCbHead cb;
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(p, &cb, 9, buf_idx, 1, arg, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u);
    assert(p->pub_seq > 0u &&
           p->ring[p->pub_seq % OPTI_FLIP_RING_SIZE].gen_count == 0u);
    assert(p->rt_append_match_va == 0u && p->rt_append_active == 0u);
    pbz_assert_worker_order(p, 0u, 1u);
}

static uint64_t pbz_pro_stage_empty_ex(OptiFlipPacer *p, uint32_t *dcb_buf,
                                       int32_t buf_idx, int64_t arg,
                                       uint32_t expect_adds, uint32_t *app_words_out,
                                       int complete_gpu) {
    OptiAgcCbHead cb;
    uint64_t      ib_va;
    uint64_t      app_va = 0u;
    uint32_t      app_w  = 0u;
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(p, &cb, 9, buf_idx, 1, arg, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u);
    assert(p->rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
    assert(p->rt_append_active == 1u);
    assert(p->rt_append_ib_va != 0u && p->rt_append_ib_words > 17u);
    assert(p->rt_append_ib_words <= (uint32_t)(OPTI_FLIP_LSFG_VO_SUBMIT_BYTES / sizeof(uint32_t)));
    assert(p->ring[p->pub_seq % OPTI_FLIP_RING_SIZE].gen_count == expect_adds);
    ib_va = p->rt_append_ib_va;
    assert(opti_flip_pacer_on_submit_dcb_rt(p, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            &app_va, &app_w) == 1);
    assert(app_va == ib_va && app_w == p->rt_append_ib_words);
    assert(p->rt_append_match_va == 0u && p->rt_append_active == 0u);
    if (complete_gpu) {
        g_vrr_env.gpu_label = p->last_fg_gpu_label;
    }
    if (app_words_out) {
        *app_words_out = app_w;
    }
    return ib_va;
}

static uint64_t pbz_pro_stage_empty(OptiFlipPacer *p, uint32_t *dcb_buf,
                                    int32_t buf_idx, int64_t arg,
                                    uint32_t expect_adds, uint32_t *app_words_out) {
    return pbz_pro_stage_empty_ex(p, dcb_buf, buf_idx, arg, expect_adds,
                                  app_words_out, 1);
}

static void pbz_pro_service_stage(OptiFlipPacer *p) {
    assert(opti_flip_pacer_step_worker(p) == 0);
    assert(p->vo_submit_ready == 1u && p->vo_submit_bytes == (uint32_t)OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
}

static void pbz_pro_limit_empty(OptiFlipPacer *p, uint32_t *dcb_buf,
                                int32_t buf_idx, int64_t arg) {
    OptiAgcCbHead cb;
    const uint64_t pub_before = p->pub_seq;
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(p, &cb, 9, buf_idx, 1, arg, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u);
    assert(p->pub_seq == pub_before + 1u);
    assert(p->ring[p->pub_seq % OPTI_FLIP_RING_SIZE].gen_count == 0u);
    assert(p->rt_append_match_va == 0u && p->rt_append_active == 0u);
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_x3_sequence_6buf_120hz_base_pro(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    static uint32_t      fsr_body[200];
    OptiFlipPacerConfig  fpc;
    uint32_t             i;
    uint32_t             pro;
    uint32_t             app_words = 0u;
    uint32_t             reg_calls0;
    uint32_t             alloc_calls0;
    uint32_t             live0;
    void                *stg_va0;
    void                *stg_va1;
    uint64_t             fg0;
    uint64_t             real0;
    uint64_t             inj0;
    uint32_t             pub0;

    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < 200u; ++i) fsr_body[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    for (pro = 0u; pro < 2u; ++pro) {
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        assert(pacer.swap_fg_rot_count == 2u);
        reg_calls0 = g_mock_sc.reg_calls;
        live0 = g_stg_env.live_count;

        /* Start in FSR x3 with 6 owned buffers: Base/Pro probe once,
         * SubmitDcb confirms, and the full 192 KiB staging slots are reserved. */
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X3, 0x6001u);
        if (pro) {
            pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 1);
        } else {
            pbz_probe_confirm_valid(&pacer, dcb_buf, 0, 1);
        }
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count + 2u);
        assert(g_stg_env.live_count == live0 + 2u);
        assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        alloc_calls0 = g_stg_env.alloc_calls;
        stg_va0 = pacer.vo_submit_va[0];
        stg_va1 = pacer.vo_submit_va[1];

        /* First real flip after registration is the real-only handoff. */
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 2);
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X3, 0x6002u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 3, 2u, &app_words);
        assert(app_words == (uint32_t)pacer.swap_fg_min_words + 17u);
        pbz_assert_worker_order(&pacer, 2u, 1u);

        /* FSR x3 -> LSFG x3: fresh probe, existing 192 KiB slots reused, and
         * the worker presents two different generated frames in order before
         * the original game buffer. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        assert(pacer.swap_fg_rot_count == 2u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 10);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == stg_va0 && pacer.vo_submit_va[1] == stg_va1);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 11, 2u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 2u, 1u);
        assert(pacer.small_dcb_standby == 0u);
        assert(g_mock_sc.reg_calls == reg_calls0);

        /* Stale x3-built block left live across x3 -> x2 config switch must
         * stay fail-closed (safe original frame), then a fresh x2 block
         * recovers through the x2 route with the same staging slots. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        assert(pacer.small_dcb_standby == 0u);
        pub0 = (uint32_t)pacer.pub_seq;
        {
            OptiAgcCbHead  cb;
            const uint32_t orig_before = g_mock_vo.orig_calls;
            memset(&cb, 0, sizeof(cb));
            cb.bottom = &dcb_buf[0];
            cb.top    = &dcb_buf[120];
            cb.down   = &dcb_buf[120];
            cb.up     = NULL;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 30, 0) != 0u);
            assert(g_mock_vo.orig_calls == orig_before + 1u);
            assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
            assert(pacer.rt_append_active == 0u);
            assert(pacer.pub_seq == pub0);
            assert(pacer.swap_fg_ready == 0u); /* stale claim retired */
        }
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == stg_va0 && pacer.vo_submit_va[1] == stg_va1);

        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        assert(pacer.swap_fg_rot_count == 3u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 31);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == stg_va0 && pacer.vo_submit_va[1] == stg_va1);
        assert(g_mock_sc.reg_calls == reg_calls0);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 32, 1u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 1u, 1u);
        assert(pacer.small_dcb_standby == 0u);

        /* Stale x2-built block across x2 -> x3 must fail closed too (safe
         * original), retire its claim, then a fresh x3 block recovers. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        pub0 = (uint32_t)pacer.pub_seq;
        {
            OptiAgcCbHead  cb;
            const uint32_t orig_before = g_mock_vo.orig_calls;
            memset(&cb, 0, sizeof(cb));
            cb.bottom = &dcb_buf[0];
            cb.top    = &dcb_buf[120];
            cb.down   = &dcb_buf[120];
            cb.up     = NULL;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 33, 0) != 0u);
            assert(g_mock_vo.orig_calls == orig_before + 1u);
            assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
            assert(pacer.rt_append_active == 0u);
            assert(pacer.pub_seq == pub0 && pacer.swap_fg_ready == 0u);
        }
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        assert(pacer.swap_fg_rot_count == 2u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 35);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 36, 2u, &app_words);
        pbz_assert_worker_order(&pacer, 2u, 1u);
        assert(pacer.swap_fg_built_mode == (uint32_t)OPTI_FG_LSFG);
        assert(pacer.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
        assert(__atomic_load_n(&pacer.refresh_hz, __ATOMIC_ACQUIRE) == 120u);
        assert(__atomic_load_n(&pacer.vrr_verified_120, __ATOMIC_ACQUIRE) == 1u);
        {
            OptiFlipPacerStats st;
            opti_flip_pacer_get_stats(&pacer, &st);
            assert(strncmp(st.detail, "presenting 3x swapchain", 23u) == 0);
        }

        /* LSFG x3 -> FSR x2 -> FSR x3: preserve FSR small-DCB path. */
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X2, 0x6005u);
        assert(pacer.swap_fg_rot_count == 3u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 40);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 41, 1u, &app_words);
        pbz_assert_worker_order(&pacer, 1u, 1u);

        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X3, 0x6006u);
        assert(pacer.swap_fg_rot_count == 2u);
        if (pro) {
            pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 45);
        } else {
            pbz_probe_confirm_valid(&pacer, dcb_buf, 0, 45);
        }
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        for (i = 0u; i < 3u; ++i) {
            fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
            real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
            inj0  = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
            (void)pbz_pro_stage_empty(&pacer, dcb_buf, (int32_t)((i + 1u) & 1u),
                                      50 + (int64_t)i, 2u, &app_words);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0 + 2u);
            assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 1u);
            assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj0 + 1u);
        }

        /* Two-frame in-flight handling and limits:
         * 6-buffer x2 has three rotations (max_in_flight=2): two queued frames both
         * append/present, while in_flight==3 refuses staging.
         * 6-buffer x3 has two rotations (max_in_flight=1): two queued frames both
         * append/present (in_flight 0 then 1), while in_flight==2 refuses. */
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X2, 0x6007u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 70);
        pbz_pro_service_stage(&pacer);
        assert(pacer.swap_fg_rot_count == 3u);
        for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
            __atomic_store_n(&pacer.gen_buf_last_flip[i], -1, __ATOMIC_RELEASE);
            __atomic_store_n(&pacer.gen_buf_in_use_seq[i], 0u, __ATOMIC_RELEASE);
        }
        g_vrr_env.cur_disp = -1;
        g_vrr_env.pending  = 0;
        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        pub0  = (uint32_t)pacer.pub_seq;
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 71, 1u, &app_words);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 72, 1u, &app_words);
        assert(pacer.pub_seq == pub0 + 2u);
        assert(pacer.ring[(pub0 + 1u) % OPTI_FLIP_RING_SIZE].gen_buf_idx !=
               pacer.ring[(pub0 + 2u) % OPTI_FLIP_RING_SIZE].gen_buf_idx);
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0 + 2u);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 2u);

        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        pub0  = (uint32_t)pacer.pub_seq;
        assert(pub0 >= 3u);
        __atomic_store_n(&pacer.gpu_done_seq, (uint64_t)(pub0 - 3u), __ATOMIC_RELEASE);
        pbz_pro_limit_empty(&pacer, dcb_buf, 1, 73);
        assert(pacer.pub_seq == pub0 + 1u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 1u);

        /* x3 6-buffer limit: two queued frames admitted, in_flight==2 refused. */
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X3, 0x6008u);
        assert(pacer.swap_fg_rot_count == 2u);
        if (pro) {
            pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 80);
        } else {
            pbz_probe_confirm_valid(&pacer, dcb_buf, 0, 80);
        }
        pbz_pro_service_stage(&pacer);
        for (i = 0u; i < OPTI_FLIP_MAX_GEN_BUFS; ++i) {
            __atomic_store_n(&pacer.gen_buf_last_flip[i], -1, __ATOMIC_RELEASE);
            __atomic_store_n(&pacer.gen_buf_in_use_seq[i], 0u, __ATOMIC_RELEASE);
        }
        g_vrr_env.cur_disp = -1;
        g_vrr_env.pending  = 0;
        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        pub0  = (uint32_t)pacer.pub_seq;
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 81, 2u, &app_words);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 82, 2u, &app_words);
        assert(pacer.pub_seq == pub0 + 2u);
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0 + 4u);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 2u);

        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        pub0  = (uint32_t)pacer.pub_seq;
        assert(pub0 >= 2u);
        __atomic_store_n(&pacer.gpu_done_seq, (uint64_t)(pub0 - 2u), __ATOMIC_RELEASE);
        pbz_pro_limit_empty(&pacer, dcb_buf, 1, 83);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 1u);

        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
    }
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_cold_x2_x3_base_pro(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    uint32_t             i;
    uint32_t             pro;
    uint32_t             app_words = 0u;
    uint32_t             alloc_calls0;
    void                *stg_va0;
    void                *stg_va1;
    uint64_t             ib_va = 0u;

    assert(PBZ_LSFG_TEST_RECORDED_WORDS == 21971u);
    assert(PBZ_LSFG_X3_MAX_BODY_WORDS + 17u + 16u <= OPTI_FLIP_LSFG_MAX_WORDS);
    assert((size_t)(PBZ_LSFG_X3_MAX_BODY_WORDS + 17u + 16u + 17u) * sizeof(uint32_t) <=
           OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_X3_MAX_BODY_WORDS; ++i) {
        g_pbz_lsfg_x3_max_body[i] = OPTI_PM4_NOP1;
    }
    g_pbz_lsfg_x3_max_body[0] = 0xA5000001u;
    g_pbz_lsfg_x3_max_body[PBZ_LSFG_X3_MAX_BODY_WORDS - 1u] = 0xA5000002u;

    for (pro = 0u; pro < 2u; ++pro) {
        /* Cold LSFG x2 on PB0 Base/Pro: probe -> SubmitDcb -> allocate 192 KiB ->
         * open cursor -> append -> present generated then original at 120 Hz VRR. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X2, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        assert(pacer.swap_fg_rot_count == 3u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 1);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count + 2u);
        assert(pacer.vo_submit_bytes == (uint32_t)OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        alloc_calls0 = g_stg_env.alloc_calls;
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 2);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 3, 1u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 1u, 1u);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        assert(__atomic_load_n(&pacer.refresh_hz, __ATOMIC_ACQUIRE) == 120u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);

        /* Cold LSFG x3 on PB0 Base/Pro at the verified 22,072-word worst-case
         * frame: one 192 KiB PB0 staging slot holds the whole block as one
         * top-level IB1 (17w opening barrier + 8w start TS + 22,072w body +
         * 8w end TS + 17w closing barrier = 22,122 words / 88,488 bytes). */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_x3_max_body, PBZ_LSFG_X3_MAX_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        assert(pacer.swap_fg_rot_count == 2u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 10);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count + 2u);
        assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        assert(pacer.vo_submit_bytes == (uint32_t)OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        alloc_calls0 = g_stg_env.alloc_calls;
        stg_va0 = pacer.vo_submit_va[0];
        stg_va1 = pacer.vo_submit_va[1];
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_x3_max_body, PBZ_LSFG_X3_MAX_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 11);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_x3_max_body, PBZ_LSFG_X3_MAX_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        ib_va = pbz_pro_stage_empty(&pacer, dcb_buf, 0, 12, 2u, &app_words);
        assert(app_words == PBZ_LSFG_X3_MAX_BODY_WORDS + 17u + 16u + 17u);
        assert(app_words == 22122u);
        assert((size_t)app_words * sizeof(uint32_t) <= OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        assert((size_t)app_words * sizeof(uint32_t) <= (size_t)pacer.vo_submit_bytes);
        assert(app_words <= OPTI_FLIP_LSFG_MAX_WORDS);
        assert(ib_va == (uint64_t)(uintptr_t)stg_va0 ||
               ib_va == (uint64_t)(uintptr_t)stg_va1);
        {
            const uint32_t *ib     = (const uint32_t *)(uintptr_t)ib_va;
            const uint32_t  n_rec  = PBZ_LSFG_X3_MAX_BODY_WORDS + 17u + 16u;
            assert(ib[0] == OPTI_PS5VK_RELEASE_MEM_HDR); /* opening 17w barrier */
            assert(ib[17u + 8u] == g_pbz_lsfg_x3_max_body[0]);
            assert(ib[17u + 8u + PBZ_LSFG_X3_MAX_BODY_WORDS - 1u] ==
                   g_pbz_lsfg_x3_max_body[PBZ_LSFG_X3_MAX_BODY_WORDS - 1u]);
            assert(ib[n_rec] == OPTI_PS5VK_RELEASE_MEM_HDR); /* closing 17w barrier */
            assert(ib[n_rec + 8u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
            assert(ib[n_rec + 5u] == pacer.last_fg_gpu_label);
            assert(n_rec + 17u == app_words);
        }
        pbz_assert_worker_order(&pacer, 2u, 1u);
        assert(pacer.small_dcb_standby == 0u);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        assert(pacer.vo_submit_va[0] == stg_va0 && pacer.vo_submit_va[1] == stg_va1);
        assert(__atomic_load_n(&pacer.refresh_hz, __ATOMIC_ACQUIRE) == 120u);
        assert(__atomic_load_n(&pacer.vrr_verified_120, __ATOMIC_ACQUIRE) == 1u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
    }
}

static OPTI_TEST_NOINLINE void test_pbz_mode_change_preserves_active_append(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    static uint32_t      fsr_body[200];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    uint32_t             i;
    uint64_t             ib_before;
    uint32_t             words_before;
    uint32_t             label_before;
    uint64_t             app_va = 0u;
    uint32_t             app_words = 0u;
    void                *stg_va0;
    uint32_t             epoch_before;

    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < 200u; ++i) fsr_body[i] = OPTI_PM4_NOP1;
    pbz_pro_init_seq(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, dcb_buf);
    pbz_pro_publish_fsr(&pacer, fsr_body, 200u, (uint32_t)OPTI_FG_MULT_X3, 0x7001u);
    pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 1);
    pbz_pro_service_stage(&pacer);
    stg_va0 = pacer.vo_submit_va[0];
    pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 2);

    /* Stage frame 2 but leave it awaiting SubmitDcb: active append state. */
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u);
    assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
    assert(pacer.rt_append_active == 1u && pacer.rt_append_state == 2u);
    assert(pacer.rt_append_ib_va != 0u && pacer.rt_append_ib_words > 17u);
    ib_before     = pacer.rt_append_ib_va;
    words_before  = pacer.rt_append_ib_words;
    label_before  = pacer.last_fg_gpu_label;
    epoch_before  = pacer.diag_fg_epoch;

    /* Multiplier change (set_enabled) and mode change (commit) must reset
     * diagnostics but must not cancel the staged append or roll back its label. */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(pacer.diag_fg_epoch != epoch_before);
    assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
    assert(pacer.rt_append_active == 1u && pacer.rt_append_state == 2u);
    assert(pacer.rt_append_ib_va == ib_before && pacer.rt_append_ib_words == words_before);
    assert(pacer.last_fg_gpu_label == label_before);
    epoch_before = pacer.diag_fg_epoch;
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_LSFG,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x7001u,
                                          NULL, NULL, 1u);
    assert(pacer.diag_fg_epoch != epoch_before);
    assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
    assert(pacer.rt_append_active == 1u && pacer.rt_append_state == 2u);
    assert(pacer.rt_append_ib_va == ib_before && pacer.rt_append_ib_words == words_before);
    assert(pacer.last_fg_gpu_label == label_before);

    /* SubmitDcb still consumes the exact staged IB1 with no rejected label. */
    assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            &app_va, &app_words) == 1);
    assert(app_va == ib_before && app_words == words_before);
    assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);
    assert(pacer.rt_rejected_label == 0u && pacer.last_fg_gpu_label == label_before);
    assert(pacer.vo_submit_va[0] == stg_va0);

    g_vrr_env.gpu_label = pacer.last_fg_gpu_label;
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    /* On the next safe render hook (after SubmitDcb consumed the append), the
     * lazy epoch reset retires the old probe/state budget. */
    pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, NULL, 9, 0, 1, 4, 0) != 0u);
    assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);
    assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
    assert(pacer.rt_append_cfg_epoch == pacer.diag_fg_epoch);

    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
}

static OPTI_TEST_NOINLINE void test_pbz_base_lsfg_x2_stage_and_append(int pro) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);
    uint32_t             i;
    uint64_t             ib_va;
    uint64_t             appended_va = 0u;
    uint32_t             appended_words = 0u;

    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    g_vrr_env.now_ns = UINT64_C(40000000000);
    g_vrr_env.vblank_step_ns = UINT64_C(16667000);
    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    assert(staging_init_pacer(&pacer, &fpc, 0u, pro ? 0u : 1u) == 0);
    pacer.cfg.pbz_base = pro ? 0u : 1u;
    pacer.cfg.pbz_pro  = pro ? 1u : 0u;
    pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x740000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x742000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u && pacer.gen_buf_count > 0u);

    /* 1. First invalid present (code 4, n=21,971): native SetFlip observation only. */
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    cb.up     = NULL;
    g_mock_vo.orig_calls = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) ==
           (uint64_t)(uintptr_t)&dcb_buf[4]);
    assert(g_mock_vo.orig_calls == 1u);
    assert(pacer.rt_append_state == 1u && pacer.rt_append_active == 1u);
    assert(pacer.rt_append_probes == 1u);
    assert(pacer.rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[4]);
    assert(pacer.rt_append_need_bufs == 0u && pacer.vo_submit_ready == 0u);
    assert(pacer.pub_seq == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(pacer.swap_fg_ready == 0u);

    /* 2. SubmitDcb confirms the written packet range -> state 2 + lazy allocation. */
    assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            NULL, NULL) == -1);
    assert(pacer.rt_append_state == 2u && pacer.rt_append_active == 0u);
    assert(pacer.rt_append_need_bufs == 1u && pacer.rt_append_probes == 1u);
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.vo_submit_ready == 1u && pacer.vo_submit_bytes == 0x30000u);
    assert(pacer.rt_append_need_bufs == 0u);
    assert(g_stg_env.last_alloc_bytes == OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    assert(g_stg_env.last_alloc_align == OPTI_FLIP_VO_SUBMIT_ALIGN);

    /* 3. Empty cursor admitted ONLY after confirmed probe + staging allocation.
     *    First present is a real-only handoff (next_seq == 1). */
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    g_vrr_env.now_ns += UINT64_C(16667000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u && pacer.pub_seq == 1u);
    assert(pacer.rt_append_state == 2u && pacer.rt_append_match_va == 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    /* 4. Second present stages the full 21,971-word block (+17 closing words)
     *    into one 192 KiB slot and passes it to SubmitDcb as a top-level IB1. */
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    g_vrr_env.now_ns += UINT64_C(16667000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 1u && pacer.pub_seq == 2u);
    assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
    assert(pacer.rt_append_active == 1u);
    assert(PBZ_LSFG_TEST_RECORDED_WORDS == 21971u);
    assert(pacer.rt_append_ib_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
    assert((size_t)pacer.rt_append_ib_words * sizeof(uint32_t) > 0x10000u);
    assert((size_t)pacer.rt_append_ib_words * sizeof(uint32_t) <= OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
    ib_va = pacer.rt_append_ib_va;
    assert(ib_va == (uint64_t)(uintptr_t)pacer.vo_submit_va[0] ||
           ib_va == (uint64_t)(uintptr_t)pacer.vo_submit_va[1]);
    {
        const uint32_t *ib = (const uint32_t *)(uintptr_t)ib_va;
        const uint32_t  n  = PBZ_LSFG_TEST_RECORDED_WORDS;
        assert(ib[0] == OPTI_PS5VK_RELEASE_MEM_HDR);
        assert(ib[n] == OPTI_PS5VK_RELEASE_MEM_HDR);
        assert(ib[n + 8u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
        assert(ib[n + 5u] == pacer.last_fg_gpu_label);
    }
    assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            &appended_va, &appended_words) == 1);
    assert(appended_va == ib_va);
    assert(appended_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
    assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);

    /* Simulate GPU retiring the staged closing label, then clean teardown. */
    g_vrr_env.gpu_label = pacer.last_fg_gpu_label;
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
    assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
}

static void pbz_lsfg_negative_case(uint8_t pbz_base, uint8_t pbz_pro, uint32_t mult) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);

    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    g_vrr_env.now_ns = UINT64_C(41000000000);
    memset(dcb_buf, 0, sizeof(dcb_buf));
    assert(staging_init_pacer(&pacer, &fpc, 0u, pbz_base) == 0);
    pacer.cfg.pbz_base = pbz_base;
    pacer.cfg.pbz_pro = pbz_pro;
    pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    opti_flip_pacer_set_enabled(&pacer, 1, mult, 0);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x744000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x746000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    pbz_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS, mult,
                     mult >= (uint32_t)OPTI_FG_MULT_X3 ? 2u : 1u);
    assert(pacer.swap_fg_ready == 1u);

    /* Invalid/empty head must stay on the original fail-closed route. */
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    cb.up     = NULL;
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    g_mock_vo.orig_calls = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(g_mock_vo.orig_calls == 1u);
    assert(pbz_lazy_opens == 0u);
    assert(pacer.rt_append_probes == 0u && pacer.rt_append_need_bufs == 0u);
    assert(pacer.rt_append_state == 0u && pacer.rt_append_active == 0u);
    assert(pacer.vo_submit_ready == 0u && pacer.pub_seq == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);

    /* Empty cursor too: still never opened by the scoped LSFG route. */
    pbz_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS, mult,
                     mult >= (uint32_t)OPTI_FG_MULT_X3 ? 2u : 1u);
    memset(&cb, 0, sizeof(cb));
    g_mock_vo.orig_calls = 0u;
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_opens = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 2, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(g_mock_vo.orig_calls == 1u && pbz_lazy_opens == 0u);
    assert(pacer.vo_submit_ready == 0u && pacer.rt_append_probes == 0u);

    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_scope_capacity_and_fail_closed(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);

    /* Negative gates: ambiguous both-console flags and unrelated titles
     * keep the original fail-closed behavior for both x2 and x3. Base/Pro
     * LSFG x2/x3 positives are covered by the dedicated route tests. */
    pbz_lsfg_negative_case(1u, 1u, (uint32_t)OPTI_FG_MULT_X2); /* ambiguous x2 */
    pbz_lsfg_negative_case(1u, 1u, (uint32_t)OPTI_FG_MULT_X3); /* ambiguous x3 */
    pbz_lsfg_negative_case(0u, 0u, (uint32_t)OPTI_FG_MULT_X2); /* other title x2 */
    pbz_lsfg_negative_case(0u, 0u, (uint32_t)OPTI_FG_MULT_X3); /* other title x3 */

    /* Without matching SubmitDcb confirmation, a stale probe must not open the cursor. */
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    pbz_lazy_chunk = NULL;
    g_vrr_env.now_ns = UINT64_C(42000000000);
    memset(dcb_buf, 0, sizeof(dcb_buf));
    assert(staging_init_pacer(&pacer, &fpc, 0u, 1u) == 0);
    pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x748000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x74A000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    cb.up     = NULL;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 1u);
    /* Skip SubmitDcb; next present invalidates the stale probe and stays passthrough. */
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    cb.up = NULL;
    g_vrr_env.now_ns += UINT64_C(16667000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 2, 0) != 0u);
    /* The stale probe was expired and replaced by a new observation; still no
     * cursor open or staging allocation without a matching SubmitDcb. */
    assert(pacer.rt_append_probes == 2u && pacer.rt_append_state == 1u);
    assert(pacer.rt_append_active == 1u);
    assert(pacer.rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[4]);
    assert(pacer.pub_seq == 0u && pacer.vo_submit_ready == 0u);
    assert(pacer.rt_append_need_bufs == 0u);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);

    /* OOM on the second 192 KiB slot fails closed and frees the first slot. */
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    g_vrr_env.now_ns = UINT64_C(43000000000);
    memset(dcb_buf, 0, sizeof(dcb_buf));
    assert(staging_init_pacer(&pacer, &fpc, 0u, 1u) == 0);
    pacer.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_pbz_native_cursor;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x74C000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x74E000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    cb.bottom = &dcb_buf[0];
    cb.top    = &dcb_buf[120];
    cb.down   = &dcb_buf[120];
    cb.up     = NULL;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    assert(opti_flip_pacer_on_submit_dcb_rt(&pacer, (uint64_t)(uintptr_t)dcb_buf, 120u,
                                            NULL, NULL) == -1);
    assert(pacer.rt_append_state == 2u && pacer.rt_append_need_bufs == 1u);
    g_stg_env.fail_call = g_stg_env.alloc_calls + 2u;
    assert(opti_flip_pacer_step_worker(&pacer) == 0);
    assert(pacer.rt_append_state == 3u && pacer.rt_append_active == 0u);
    assert(pacer.vo_submit_ready == 0u && pacer.vo_submit_bytes == 0u);
    assert(g_stg_env.live_count == pacer.scanout_alloc_count);
    /* Next present cannot open empty cursor after allocation failure. */
    pbz_lsfg_publish_block(&pacer, PBZ_LSFG_TEST_BODY_WORDS, 1u);
    memset(&cb, 0, sizeof(cb));
    pbz_lazy_chunk = dcb_buf;
    pbz_lazy_words = 120u;
    pbz_lazy_opens = 0u;
    g_mock_vo.orig_calls = 0u;
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 2, 0) != 0u);
    pbz_lazy_chunk = NULL;
    assert(pbz_lazy_opens == 0u && g_mock_vo.orig_calls == 1u);
    assert(pacer.pub_seq == 0u);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_stg_env.live_count == 0u);
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_x3_buffers_hz_and_fallback(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    uint32_t             i;
    uint32_t             pro;
    uint32_t             app_words = 0u;
    uint32_t             alloc_calls0;

    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    for (pro = 0u; pro < 2u; ++pro) {
        /* A. Four owned buffers at 120 Hz is the x3 minimum and must work. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(160) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_4BUF);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        assert(pacer.swap_fg_rot_count == OPTI_FLIP_SWAP_FG_ROTATIONS);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 1);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count + 2u);
        assert(pacer.vo_submit_bytes == (uint32_t)OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        alloc_calls0 = g_stg_env.alloc_calls;
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 2);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 3, 2u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 2u, 1u);
        assert(pacer.small_dcb_standby == 0u);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);

        /* B. Only two owned buffers: x3 built block is refused (no probe,
         * cursor open, staging allocation or ring publication); a fresh x2
         * block still recovers through the x2 route. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(90) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_MIN);
        alloc_calls0 = g_stg_env.alloc_calls;
        assert(alloc_calls0 == pacer.scanout_alloc_count);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        memset(&cb, 0, sizeof(cb));
        cb.bottom = &dcb_buf[0];
        cb.top    = &dcb_buf[120];
        cb.down   = &dcb_buf[120];
        cb.up     = NULL;
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_words = 120u;
        pbz_lazy_opens = 0u;
        g_mock_vo.orig_calls = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 10, 0) != 0u);
        pbz_lazy_chunk = NULL;
        assert(g_mock_vo.orig_calls == 1u && pbz_lazy_opens == 0u);
        assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
        assert(pacer.rt_append_active == 0u);
        assert(pacer.vo_submit_ready == 0u && pacer.pub_seq == 0u);
        assert(pacer.swap_fg_ready == 0u);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);

        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        assert(pacer.swap_fg_rot_count == OPTI_FLIP_SWAP_FG_PARITIES);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 11);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 + 2u);
        assert(pacer.vo_submit_bytes == (uint32_t)OPTI_FLIP_LSFG_VO_SUBMIT_BYTES);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 12);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 13, 1u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 1u, 1u);
        assert(pacer.small_dcb_standby == 0u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);

        /* C. 60 Hz with six owned buffers: x3 is refused, x2 fallback works. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        __atomic_store_n(&pacer.refresh_hz, 60u, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.vrr_verified_120, 0u, __ATOMIC_RELEASE);
        alloc_calls0 = g_stg_env.alloc_calls;
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        memset(&cb, 0, sizeof(cb));
        cb.bottom = &dcb_buf[0];
        cb.top    = &dcb_buf[120];
        cb.down   = &dcb_buf[120];
        cb.up     = NULL;
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_words = 120u;
        pbz_lazy_opens = 0u;
        g_mock_vo.orig_calls = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 20, 0) != 0u);
        pbz_lazy_chunk = NULL;
        assert(g_mock_vo.orig_calls == 1u && pbz_lazy_opens == 0u);
        assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
        assert(pacer.rt_append_active == 0u);
        assert(pacer.vo_submit_ready == 0u && pacer.pub_seq == 0u);
        assert(pacer.swap_fg_ready == 0u);
        assert(g_stg_env.alloc_calls == alloc_calls0 && g_stg_env.free_calls == 0u);

        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 21);
        pbz_pro_service_stage(&pacer);
        assert(g_stg_env.alloc_calls == alloc_calls0 + 2u);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 22);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X2, 1u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 0, 23, 1u, &app_words);
        assert(app_words == PBZ_LSFG_TEST_RECORDED_WORDS + 17u);
        pbz_assert_worker_order(&pacer, 1u, 1u);
        assert(__atomic_load_n(&pacer.refresh_hz, __ATOMIC_ACQUIRE) == 60u);
        assert(pacer.small_dcb_standby == 0u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
    }
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_x3_no_confirm_stale_probe_and_oom(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    uint32_t             i;
    uint32_t             pro;

    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    for (pro = 0u; pro < 2u; ++pro) {
        /* A. Without matching SubmitDcb confirmation, x3 probes are observed
         * natively but never open the cursor or allocate staging. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        memset(&cb, 0, sizeof(cb));
        cb.bottom = &dcb_buf[0];
        cb.top    = &dcb_buf[120];
        cb.down   = &dcb_buf[120];
        cb.up     = NULL;
        g_mock_vo.orig_calls = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
        assert(g_mock_vo.orig_calls == 1u);
        assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 1u);
        assert(pacer.rt_append_active == 1u);
        assert(pacer.rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[4]);
        assert(pacer.vo_submit_ready == 0u && pacer.rt_append_need_bufs == 0u);
        assert(pacer.pub_seq == 0u && pacer.swap_fg_ready == 0u);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count);

        /* Skip SubmitDcb: next present expires the stale probe, observes a
         * replacement, and still never opens the cursor. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        cb.up = NULL;
        g_vrr_env.now_ns += UINT64_C(16667000);
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 2, 0) != 0u);
        assert(g_mock_vo.orig_calls == 2u);
        assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 2u);
        assert(pacer.rt_append_active == 1u);
        assert(pacer.rt_append_probe_va == (uint64_t)(uintptr_t)&dcb_buf[4]);
        assert(pacer.vo_submit_ready == 0u && pacer.pub_seq == 0u);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count);

        /* An empty cursor must remain closed too. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        memset(&cb, 0, sizeof(cb));
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_words = 120u;
        pbz_lazy_opens = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
        pbz_lazy_chunk = NULL;
        assert(pbz_lazy_opens == 0u && g_mock_vo.orig_calls == 3u);
        assert(pacer.pub_seq == 0u && pacer.vo_submit_ready == 0u);
        assert(pacer.rt_append_state == 1u && pacer.rt_append_probes == 2u);
        assert(pacer.rt_append_active == 0u && pacer.rt_append_probe_va == 0u);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);

        /* B. OOM on the second 192 KiB x3 staging slot fails closed, frees the
         * first slot, and never opens a cursor on the next present. */
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 10);
        assert(pacer.rt_append_state == 2u && pacer.rt_append_need_bufs == 1u);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count);
        g_stg_env.fail_call = g_stg_env.alloc_calls + 2u;
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(pacer.rt_append_state == 3u && pacer.rt_append_active == 0u);
        assert(pacer.rt_append_need_bufs == 0u);
        assert(pacer.vo_submit_ready == 0u && pacer.vo_submit_bytes == 0u);
        assert(g_stg_env.alloc_calls == pacer.scanout_alloc_count + 2u);
        assert(g_stg_env.free_calls == 1u);
        assert(g_stg_env.live_count == pacer.scanout_alloc_count);

        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        memset(&cb, 0, sizeof(cb));
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_words = 120u;
        pbz_lazy_opens = 0u;
        g_mock_vo.orig_calls = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 20, 0) != 0u);
        pbz_lazy_chunk = NULL;
        assert(g_mock_vo.orig_calls == 1u && pbz_lazy_opens == 0u);
        assert(pacer.pub_seq == 0u && pacer.rt_append_state == 3u);
        assert(pacer.rt_append_active == 0u && pacer.vo_submit_ready == 0u);
        opti_flip_pacer_shutdown(&pacer);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
    }
}

static OPTI_TEST_NOINLINE void test_pbz_lsfg_x3_delayed_reset_teardown(void) {
    static OptiFlipPacer pacer;
    static uint32_t      dcb_buf[120];
    OptiFlipPacerConfig  fpc;
    OptiAgcCbHead        cb;
    uint32_t             i;
    uint32_t             pro;
    uint32_t             app_words = 0u;
    uint64_t             fg0;
    uint64_t             real0;
    uint64_t             seq;
    OptiFlipSlot         slot;
    uint32_t             label_before;
    uint32_t             staged_label;

    for (i = 0u; i < 120u; ++i) dcb_buf[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < PBZ_LSFG_TEST_BODY_WORDS; ++i) g_pbz_lsfg_body[i] = OPTI_PM4_NOP1;

    for (pro = 0u; pro < 2u; ++pro) {
        pbz_seq_init(&pacer, &fpc, (uint32_t)OPTI_FG_MULT_X3, (int)pro,
                     UINT64_C(256) << 20, dcb_buf);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        pbz_pro_probe_confirm(&pacer, dcb_buf, 0, 1);
        pbz_pro_service_stage(&pacer);
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        pbz_pro_handoff_empty(&pacer, dcb_buf, 1, 2);

        /* Delayed GPU: stage x3 frame 2 but leave the closing GPU label
         * unretired. Worker must present only the original game frame (no
         * generated pair) and record one bounded label timeout. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        (void)pbz_pro_stage_empty_ex(&pacer, dcb_buf, 0, 3, 2u, &app_words, 0);
        seq  = __atomic_load_n(&pacer.pub_seq, __ATOMIC_ACQUIRE);
        slot = pacer.ring[seq % OPTI_FLIP_RING_SIZE];
        assert(slot.seq == seq && slot.gen_count == 2u);
        assert(slot.gen_buf_idx >= 0 && slot.gen_buf_idx2 >= 0 &&
               slot.gen_buf_idx != slot.gen_buf_idx2);
        assert(pacer.last_fg_gpu_label != g_vrr_env.gpu_label);
        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        g_vrr_env.sub_count = 0u;
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_vrr_env.sub_count == 1u);
        assert(g_vrr_env.sub_bufs[0] == slot.game_buf_idx);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 1u);
        assert(pacer.stat_label_timeouts == 1u);
        assert(pacer.gpu_fault_paused == 0);
        assert(__atomic_load_n(&pacer.worker_done, __ATOMIC_ACQUIRE) == seq);

        /* Delayed completion catches up; the next x3 frame presents the full
         * distinct generated pair in order before the original frame. */
        g_vrr_env.gpu_label = pacer.last_fg_gpu_label;
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        (void)pbz_pro_stage_empty(&pacer, dcb_buf, 1, 4, 2u, &app_words);
        pbz_assert_worker_order(&pacer, 2u, 1u);
        assert(pacer.consec_label_timeouts == 0u);

        /* Reset path: pause clears diagnostics/probe state and rolls back an
         * unclaimed staged x3 append/label while keeping allocated slots. */
        pbz_pro_publish_lsfg(&pacer, g_pbz_lsfg_body, PBZ_LSFG_TEST_BODY_WORDS,
                             (uint32_t)OPTI_FG_MULT_X3, 2u);
        label_before = pacer.last_fg_gpu_label;
        memset(&cb, 0, sizeof(cb));
        pbz_lazy_chunk = dcb_buf;
        pbz_lazy_words = 120u;
        pbz_lazy_opens = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 5, 0) != 0u);
        pbz_lazy_chunk = NULL;
        assert(pbz_lazy_opens == 1u);
        assert(pacer.rt_append_match_va == (uint64_t)(uintptr_t)dcb_buf);
        assert(pacer.rt_append_active == 1u && pacer.rt_append_state == 2u);
        staged_label = pacer.last_fg_gpu_label;
        assert(staged_label != label_before);
        fg0   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        real0 = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);

        opti_flip_pacer_pause(&pacer);
        assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);
        assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
        assert(pacer.rt_append_need_bufs == 0u);
        assert(pacer.rt_rejected_label == staged_label);
        assert(pacer.last_fg_gpu_label == label_before);
        assert(pacer.vo_submit_ready == 1u);
        assert(g_stg_env.free_calls == 0u);
        assert(pacer.small_dcb_standby == 0u);

        opti_flip_pacer_resume(&pacer);
        /* Teardown drains the cancelled unclaimed slot as original-only and
         * releases both 192 KiB staging slots plus all scanout buffers. */
        opti_flip_pacer_shutdown(&pacer);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg0);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real0 + 1u);
        assert(g_stg_env.live_count == 0u);
        assert(g_stg_env.free_calls == g_stg_env.successful_allocs);
    }
}

static OPTI_TEST_NOINLINE void test_fp16_64bpp_swapchain_fail_closed_and_recovery(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  fpc;
    OptiFlipPacerOps     fpo;
    OptiFlipPacerStats   fst;
    OptiEarlySwapData    early;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             fp16_fmt = UINT64_C(0xC001000622000000);
    uint64_t             sdr_fmt  = UINT64_C(0x8000000022000000);
    uint64_t             flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    g_vrr_env.now_ns   = UINT64_C(20000000000);
    g_vrr_env.cur_disp = -1;

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va      = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.gpu_label_va     = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc.flip_is_agc_dcb  = 1u;
    fpc.mem_budget_bytes = UINT64_C(256) << 20;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_rtapp_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = mock_vrr_submit_flip;
    fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
    fpo.vo_wait_vblank        = mock_vrr_wait_vblank;
    fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = mock_vrr_now_ns;
    fpo.sleep_us              = mock_vrr_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);

    /* 1. Seed 64-bpp FP16 early swapchain (007 First Light 0xC001000622000000) -> fail closed with 0 DMEM allocs */
    memset(&early, 0, sizeof(early));
    early.magic     = OPTI_EARLY_SWAP_MAGIC;
    early.handle    = 9;
    early.set_index = 0;
    early.buf_count = 2;
    early.buf_va[0] = 0x740000000ULL;
    early.buf_va[1] = 0x744000000ULL;
    memcpy(early.attr80 + 0x20u, &fp16_fmt, sizeof(fp16_fmt));
    assert(opti_flip_pacer_seed_early_swapchain(&pacer, &early) == 0);
    assert(pacer.swap_unsupported_fmt == 1u);
    assert(pacer.swap_hdr_confirmed == 1u);

    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(g_mock_sc.alloc_count == 0u);
    assert(pacer.buffers_registered == 0u);
    assert(pacer.separate_set_failed == 0u);
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(strstr(fst.detail, "FP16 swapchain unsupported") != NULL);

    /* 007 queue model: two native GPU flips already pending. Standby must never
     * inject a CPU SubmitFlip or switch presentation ownership; the native flip
     * hook remains the sole submission and the pending native queue is intact. */
    {
        OptiAgcCbHead cb;
        memset(&cb, 0, sizeof(cb));
        g_mock_vo.pending_flips = 2;
        g_mock_vo.current_buf   = 0;
        g_mock_vo.orig_calls    = 0u;
        g_mock_vo.submit_calls  = 0u;
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 7, 0) != 0u);
        assert(g_mock_vo.orig_calls == 1u);
        assert(g_mock_vo.submit_calls == 0u);
        assert(g_mock_vo.pending_flips == 2);
        assert(pacer.buffers_registered == 0u);
        assert(pacer.vo_submit_ready == 0u);
        assert(pacer.pub_seq == 0u);
    }

    /* 2. Reconfigure to supported 32-bpp SDR swapchain -> clears guard and registers FG buffers cleanly */
    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x750000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x752000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);
    assert(pacer.swap_unsupported_fmt == 0u);
    assert(pacer.buffers_registered == 1u);
    assert(g_mock_sc.alloc_count > 0u);

    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
}

static OptiFlipPacer *g_gen_bump_pacer = NULL;
static int            g_gen_bump_armed = 0;

static int32_t mock_gen_bump_wait_vblank(int32_t handle) {
    (void)handle;
    g_vrr_env.now_ns += UINT64_C(16667000);
    if (g_gen_bump_armed && g_gen_bump_pacer != NULL) {
        uint32_t j;
        g_gen_bump_armed = 0;
        /* Simulate buffer retiring + swapchain generation bump arriving during VBlank wait */
        for (j = 0u; j < OPTI_FLIP_MAX_GEN_BUFS; ++j) {
            g_gen_bump_pacer->gen_buf_in_use_seq[j] = 0u;
        }
        g_vrr_env.cur_disp = -1;
        g_vrr_env.pending  = 0;
        __atomic_fetch_add(&g_gen_bump_pacer->swap_gen, 1u, __ATOMIC_RELEASE);
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_rt_append_cancel_gen_change_and_single_thread_alloc(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static OptiFlipPacer pacer;
    static uint32_t      dcb_small[120];
    static uint32_t      dcb_large[4096];
    static uint32_t      blk_words[200];
    OptiFlipPacerConfig  fpc;
    OptiFlipPacerOps     fpo;
    OptiAdapterContext   actx;
    OptiConfig           acfg;
    OptiAgcCbHead        cb;
    OptiAgcSubmitDesc    sdesc;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt  = UINT64_C(0x8000000022000000);
    uint64_t             flip_got = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    uint64_t             s16_got  = (uint64_t)(uintptr_t)mock_rtapp_submit_dcb_s16;
    uint32_t             i;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    memset(&g_rtapp_sub, 0, sizeof(g_rtapp_sub));
    g_vrr_env.now_ns         = UINT64_C(25000000000);
    g_vrr_env.cur_disp       = -1;
    g_vrr_env.vblank_step_ns = UINT64_C(16667000);
    g_gen_bump_pacer         = &pacer;
    g_gen_bump_armed         = 0;

    for (i = 0u; i < 120u; ++i) dcb_small[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < 4096u; ++i) dcb_large[i] = OPTI_PM4_NOP1;
    for (i = 0u; i < 200u; ++i) blk_words[i] = OPTI_PM4_NOP1;

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va      = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va     = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.gpu_label_va     = (uint64_t)(uintptr_t)&g_vrr_env.gpu_label;
    fpc.flip_is_agc_dcb  = 1u;
    fpc.mem_budget_bytes = UINT64_C(256) << 20;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = mock_rtapp_release_mem;
    fpo.agc_cb_nop            = mock_vo_agc_cb_nop;
    fpo.vo_submit_flip        = mock_vrr_submit_flip;
    fpo.vo_get_flip_status    = mock_vrr_get_flip_status;
    fpo.vo_wait_vblank        = mock_gen_bump_wait_vblank;
    fpo.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    fpo.vo_register_buffers2  = mock_sc_reg_bufs2;
    fpo.vo_unregister_buffers = mock_sc_unreg_bufs;
    fpo.dmem_alloc            = mock_sc_dmem_alloc;
    fpo.dmem_free             = mock_sc_dmem_free;
    fpo.now_ns                = mock_vrr_now_ns;
    fpo.sleep_us              = mock_vrr_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)0x760000000ULL;
    game_bufs[1].data = (void *)(uintptr_t)0x762000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2, attr80, 0, NULL) == 0);

    opti_flip_pacer_begin_swap_fg_update(&pacer);
    for (i = 0u; i < 2u; ++i) {
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 0u, (int32_t)(i ^ 1u), 10, -1, 11, blk_words, 200u);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 1u, (int32_t)(i ^ 1u), 12, -1, 13, blk_words, 200u);
        opti_flip_pacer_set_swap_fg_slot_real(&pacer, i, 2u, (int32_t)(i ^ 1u), 14, -1, 15, blk_words, 200u);
    }
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x5555u, NULL, NULL, 1u);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&acfg);
    acfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    memset(&actx, 0, sizeof(actx));
    actx.title_id              = "PPSA03974";
    actx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    actx.config                = &acfg;
    actx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&actx) == 0);
    opti_adapter_probe_set_fg_append(opti_flip_pacer_on_submit_dcb_rt, &pacer, &pacer.rt_append_active);

    /* 1. Single-thread vo_submit allocation (Item 10): small DCB probe sets rt_append_need_bufs,
     * transitioning to a large DCB on render thread MUST NOT allocate vo_submit buffers; worker owns alloc! */
    cb.bottom = &dcb_small[0];
    cb.top    = &dcb_small[120];
    cb.down   = &dcb_small[120];
    cb.up     = &dcb_small[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 1, 0) != 0u);
    sdesc.words      = dcb_small;
    sdesc.word_count = 120u;
    sdesc._pad       = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(pacer.rt_append_need_bufs == 1u && pacer.vo_submit_ready == 0u);

    {
        const uint32_t allocs_before = g_mock_sc.alloc_count;
        OptiAgcCbHead  cb_big;
        cb_big.bottom = &dcb_large[0];
        cb_big.top    = &dcb_large[4096];
        cb_big.down   = &dcb_large[4096];
        cb_big.up     = &dcb_large[0];
        g_vrr_env.now_ns += UINT64_C(16667000);
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb_big, 9, 1, 1, 2, 0) != 0u);
        assert(g_mock_sc.alloc_count == allocs_before); /* Render thread MUST NOT allocate vo_submit bufs */
        assert(pacer.vo_submit_ready == 0u);
    }

    /* Worker thread allocates vo_submit_va[] cleanly */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.vo_submit_ready == 1u && pacer.rt_append_need_bufs == 0u);
    while (opti_flip_pacer_step_worker(&pacer) > 0) {}

    /* 2. Cancel before SubmitDcb claims IB1 (Item 7): rolls back unclaimed label so drain succeeds! */
    g_vrr_env.gpu_label     = 8u;
    pacer.last_fg_gpu_label = 8u;
    pacer.label_counter     = 8u;
    cb.up = &dcb_small[0];
    g_vrr_env.now_ns += UINT64_C(34000000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 3, 0) != 0u);
    assert(pacer.rt_append_match_va != 0u);
    assert(pacer.last_fg_gpu_label == 9u);

    /* Pause/cancel BEFORE SubmitDcb ever sees dcb_small -> must roll back last_fg_gpu_label 9 -> 8 */
    opti_flip_pacer_pause(&pacer);
    assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);
    assert(pacer.last_fg_gpu_label == 8u);
    assert(opti_flip_pacer_drain_gpu(&pacer, 10u) == 1);

    /* 2b. Unclaimed small-DCB append followed by large-DCB flip MUST cancel match_va & roll back label! */
    opti_flip_pacer_resume(&pacer);
    cb.up = &dcb_small[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 4, 0) != 0u);
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(pacer.rt_append_state == 2u);
    while (opti_flip_pacer_step_worker(&pacer) > 0) {}

    g_vrr_env.gpu_label     = 20u;
    pacer.last_fg_gpu_label = 20u;
    pacer.label_counter     = 20u;
    cb.up = &dcb_small[0];
    g_vrr_env.now_ns += UINT64_C(34000000);
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 5, 0) != 0u);
    assert(pacer.rt_append_match_va != 0u && pacer.last_fg_gpu_label == 21u);

    {
        OptiAgcCbHead cb_big;
        cb_big.bottom = &dcb_large[0];
        cb_big.top    = &dcb_large[4096];
        cb_big.down   = &dcb_large[4096];
        cb_big.up     = &dcb_large[0];
        g_vrr_env.now_ns += UINT64_C(34000000);
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb_big, 9, 1, 1, 6, 0) != 0u);
        assert(pacer.rt_append_match_va == 0u && pacer.rt_append_active == 0u);
        assert(pacer.rt_rejected_label == 21u);
    }
    /* Advance GPU label to cover the large-DCB flip (label 10) and confirm zero timeouts */
    g_vrr_env.gpu_label = pacer.last_fg_gpu_label;
    while (opti_flip_pacer_step_worker(&pacer) > 0) {}
    assert(pacer.gpu_fault_paused == 0 && pacer.consec_label_timeouts == 0u);

    /* 3. Generation change during vblank wait in small-DCB append path (Item 9): must skip FG cleanly! */
    opti_flip_pacer_pause(&pacer);
    opti_flip_pacer_resume(&pacer);
    /* Re-arm probe -> state 2 */
    cb.up = &dcb_small[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 1, 1, 7, 0) != 0u);
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(pacer.rt_append_state == 2u);
    while (opti_flip_pacer_step_worker(&pacer) > 0) {}

    /* Mark all 3 rotations' target buffers busy on HDMI so pacer_wait_target_bufs_idle triggers */
    __atomic_store_n(&pacer.vo_flips_submitted, 1u, __ATOMIC_RELEASE);
    g_vrr_env.pending  = 1;
    g_vrr_env.cur_disp = 10;
    {
        uint32_t j;
        for (j = 0u; j < OPTI_FLIP_MAX_GEN_BUFS; ++j) {
            pacer.gen_buf_in_use_seq[j] = pacer.worker_done + 10u;
        }
    }
    g_gen_bump_armed = 1;
    {
        const uint64_t fg_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_ACQUIRE);
        cb.up = &dcb_small[0];
        g_vrr_env.now_ns += UINT64_C(34000000);
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &cb, 9, 0, 1, 8, 0) != 0u);
        assert(g_gen_bump_armed == 0); /* Confirm wait callback fired and bumped swap_gen */
        assert(pacer.rt_append_match_va == 0u); /* Must skip FG staging after generation changed */
        assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_ACQUIRE) == fg_before);
    }

    g_gen_bump_pacer = NULL;
    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&actx);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_mock_sc.alloc_count == g_mock_sc.free_count);
}

static OPTI_TEST_NOINLINE void test_checked_gpu_shutdown_respects_flip_pacer_drain(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    uint32_t               gpu_label = 8u;
    uint64_t               flip_got  = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;

    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    g_vrr_env.now_ns = UINT64_C(30000000000);

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va     = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va    = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
    fpc.gpu_label_va    = (uint64_t)(uintptr_t)&gpu_label;
    fpc.flip_is_agc_dcb = 1u;

    memset(&fpo, 0, sizeof(fpo));
    fpo.now_ns   = mock_vrr_now_ns;
    fpo.sleep_us = mock_vrr_sleep_us;

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.gpu_drain_timeout_ms = 5u;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode  = (uint32_t)OPTI_FG_FSR3;
    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.total_bytes       = UINT64_C(12288) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;
    dmem.free_probe_ok     = 1u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg != NULL && pipe.upscaler != NULL);

    /* Simulate active in-flight FG work on flip_pacer (gpu_label=8 < target=9):
     * checked shutdown MUST return 0 and preserve live backend handles instead of UAFing! */
    __atomic_store_n(&pacer.last_fg_gpu_label, 9u, __ATOMIC_SEQ_CST);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe) == 0);
    assert(pipe.fg != NULL && pipe.upscaler != NULL);

    /* Once GPU retires label 9, checked shutdown drains cleanly and returns 1 */
    __atomic_store_n(&gpu_label, 9u, __ATOMIC_RELEASE);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe) == 1);
    assert(pipe.fg == NULL && pipe.upscaler == NULL);

    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
}

static OPTI_TEST_NOINLINE void test_vk_win_rsv_validation_and_lifecycle(void) {
    OptiVkContext vk;

    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FE000000), UINT64_C(32) << 20) == 1);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x200020000), UINT64_C(2) << 20) == 1);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FC000000), UINT64_C(64) << 20) == 1);

    /* Reject page-0 (0x2_0000_0000), straddling 0x3_0000_0000, wrong hi, unaligned, too small/large */
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x200000000), UINT64_C(32) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FF000000), UINT64_C(32) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x300000000), UINT64_C(32) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x1FE000000), UINT64_C(32) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FE001000), UINT64_C(32) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FE000000), UINT64_C(1) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(UINT64_C(0x2FA000000), UINT64_C(66) << 20) == 0);
    assert(opti_vk_win_rsv_is_valid(0u, 0u) == 0);

    /* Host stub opti_vk_ctx_init_ex accepts valid reservation metadata and shutdown clears it */
    assert(opti_vk_ctx_init_ex(&vk, UINT64_C(2048) << 20,
                               UINT64_C(0x2FE000000), UINT64_C(32) << 20) == -1);
    assert(vk.win_rsv_va == UINT64_C(0x2FE000000));
    assert(vk.win_rsv_bytes == (UINT64_C(32) << 20));
    opti_vk_ctx_shutdown(&vk);
    assert(vk.win_rsv_va == 0u && vk.win_rsv_bytes == 0u);

    /* Invalid reservation is ignored cleanly */
    assert(opti_vk_ctx_init_ex(&vk, UINT64_C(2048) << 20,
                               UINT64_C(0x300000000), UINT64_C(32) << 20) == -1);
    assert(vk.win_rsv_va == 0u && vk.win_rsv_bytes == 0u);
    opti_vk_ctx_shutdown(&vk);
}

static OPTI_TEST_NOINLINE void test_compile_heap_trim_policy_idle_and_low_dmem(void) {
    int imm  = 0;
    int idle = 0;

    /* Base PS5 unarmed probe (upscaler=OFF, fg=OFF, abundant 7303 MiB): idle standby trims */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(7303) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 1);
    assert(imm == 0 && idle == 1);

    /* Base PS5 with FG actively pending build and abundant DMEM: hold compile heap */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(4096) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 0, 0,
                                              &imm, &idle) == 0);

    /* Base PS5 once FG finishes building (swap_fg_ready=1): settled trims */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(4096) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 0, 1,
                                              &imm, &idle) == 1);
    assert(imm == 0 && idle == 0);

    /* Base PS5 low DMEM (<= 384 MiB, incl. exact 384 MiB diet floor): immediate trim */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(300) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 0, 0,
                                              &imm, &idle) == 1);
    assert(imm == 1);
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(384) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 0, 0,
                                              &imm, &idle) == 1);
    assert(imm == 1);
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(385) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 0, 0,
                                              &imm, &idle) == 0);

    /* Base PS5 with blocked FG (OOM/FP16/reg-failed) & Upscaler OFF trims on idle standby */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(2048) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_FSR3, 1, 0,
                                              &imm, &idle) == 1);
    assert(imm == 0 && idle == 1);

    /* High-band DMEM search range builder prefers [total-256M, total-384M, 0] under early diet */
    {
        int64_t  starts[3];
        uint32_t n;
        const int64_t base_total = (int64_t)(UINT64_C(11936) << 20);
        n = opti_module_heap_build_search_starts(base_total, (size_t)(40u << 20), 1, starts);
        assert(n == 3u);
        assert(starts[0] == (int64_t)(UINT64_C(11680) << 20));
        assert(starts[1] == (int64_t)(UINT64_C(11552) << 20));
        assert(starts[2] == 0);

        n = opti_module_heap_build_search_starts(base_total, (size_t)(40u << 20), 0, starts);
        assert(n == 1u && starts[0] == 0);

        /* Request > 256 MiB skips 256 MiB band and tries 384 MiB band then 0 */
        n = opti_module_heap_build_search_starts(base_total, (size_t)(300u << 20), 1, starts);
        assert(n == 2u);
        assert(starts[0] == (int64_t)(UINT64_C(11552) << 20));
        assert(starts[1] == 0);
    }

    /* Base PS5 active upscaler build (live_ready=0) with abundant DMEM: hold compile heap */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(2048) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_FSR31, 0,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 0);

    /* Base PS5 settled upscaler (live_ready=1): trims after settle window */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(2048) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_FSR31, 1,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 1);
    assert(imm == 0 && idle == 0);

    /* PS5 Pro with abundant DMEM keeps compile heap; < 384 MiB trims immediately */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_PRO,
                                              UINT64_C(4096) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 0);
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_PRO,
                                              UINT64_C(256) << 20, 1,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 1);
    assert(imm == 1);

    /* Unknown free DMEM never trims */
    assert(opti_module_eval_compile_heap_trim((uint32_t)OPTI_CONSOLE_BASE,
                                              UINT64_C(128) << 20, 0,
                                              (uint32_t)OPTI_UPSCALER_OFF, 0,
                                              1, (uint32_t)OPTI_FG_OFF, 0, 0,
                                              &imm, &idle) == 0);
}

static OPTI_TEST_NOINLINE void test_title_display_transitions(void) {
    static OptiRuntimeTelemetry tel;
    OptiDisplayTrace tr = {0};
    const uint32_t base = OPTI_CONSOLE_BASE;
    assert(!opti_display_trace_changed(&tr, "PPSA38500", base, &tel, 0));
    assert(!opti_display_trace_changed(&tr, "PPSA02572", base, &tel, 0));
    assert(!opti_display_trace_changed(&tr, "PPSA20397", OPTI_CONSOLE_PRO, &tel, 0));
    assert(!opti_display_trace_changed(&tr, "PPSA345790", base, &tel, 0));
    assert(!tr.count);
    tel.display_refresh_hz = 60u;
    assert(opti_display_trace_changed(&tr, "PPSA20397", base, &tel, 0));
    tel.hdmi_120hz_state = 3u;
    assert(opti_display_trace_changed(&tr, "PPSA20397", base, &tel, 0));
    assert(tel.display_refresh_hz == 60u && !tel.active_fg_mode && !tel.active_upscaler);
    tr.count = 0u;
    tel.hdmi_120hz_state = 0u;
    tel.active_fg_mode = OPTI_FG_FSR3;
    tel.active_fg_multiplier = OPTI_FG_MULT_X2;
    assert(opti_display_trace_changed(&tr, "PPSA20396", base, &tel, 0));
    assert(!opti_display_trace_changed(&tr, "PPSA20396", base, &tel, 1));
    tr.count = 0u;
    tel.display_refresh_hz = 120u;
    assert(opti_display_trace_changed(&tr, "PPSA01317", base, &tel, 0));
    tel.fg_flips_presented = 417u;
    assert(opti_display_trace_changed(&tr, "PPSA01317", base, &tel, 0));
    tel.fg_flips_presented++;
    assert(!opti_display_trace_changed(&tr, "PPSA01317", base, &tel, 0));
    tr.count = 0u;
    assert(opti_display_trace_changed(&tr, "PPSA17599", base, &tel, 0));
    tel.active_fg_mode = OPTI_FG_OFF;
    tel.active_upscaler = OPTI_UPSCALER_FSR4_FULL;
    assert(opti_display_trace_changed(&tr, "PPSA17599", base, &tel, 0));
    assert(tel.fg_flips_presented == 418u);
    tr.count = 0u;
    tel.active_fg_mode = OPTI_FG_FSR3;
    tel.active_upscaler = OPTI_UPSCALER_OFF;
    assert(opti_display_trace_changed(&tr, "PPSA23226", base, &tel, 0));
    strcpy(tel.fg_pacer_detail, "waiting: no recent game or FG flips");
    assert(opti_display_trace_changed(&tr, "PPSA23226", base, &tel, 0));
    assert(!opti_display_trace_changed(&tr, "PPSA23226", base, &tel, 0));
    tel.fg_pacer_detail[0] = 0;
    assert(opti_display_trace_changed(&tr, "PPSA23226", base, &tel, 0));
    for (unsigned model = base; model <= OPTI_CONSOLE_PRO; ++model) {
        tr.count = 0u;
        for (unsigned k = 0; k < 12u; ++k)
            assert(opti_display_trace_changed(&tr, "PPSA34579", model, &tel, k % 2u) == (k < 8u));
        tr.count = 0u;
        memset(&tel, 0, sizeof(tel));
        tel.display_refresh_hz = 60u;
        assert(!opti_display_trace_changed(&tr, "PPSA252860", model, &tel, 0));
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        tel.fg_buffers_registered = 1u;
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        assert(!opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 1));
        tel.fg_flips_presented = 1u;
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        tel.fg_flips_presented = 86u;
        assert(!opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        tel.active_upscaler = OPTI_UPSCALER_FSR4_FULL;
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        tel.hdr_active = 1u;
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        tel.display_refresh_hz = 120u;
        assert(opti_display_trace_changed(&tr, "PPSA25286", model, &tel, 0));
        assert(tr.count == 6u);
    }
}

static void test_pbz_final_menu_sample_reset(void) {
    static OptiFlipPacer p;
    static uint32_t words[120];
    for (unsigned variant = 0; variant < 4; ++variant) {
        OptiAgcCbHead cb = {words, words + 120, words, words + 120};
        memset(&p, 0, sizeof(p));
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        p.cfg.pbz_base = variant == 0 || variant == 3;
        p.cfg.pbz_pro = !p.cfg.pbz_base;
        p.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        p.cfg.gpu_label_va = (uint64_t)(uintptr_t)&g_mock_vo.gpu_label;
        p.ops.vo_submit_flip = mock_vo_submit_flip;
        p.ops.agc_cb_nop = mock_vo_agc_cb_nop;
        p.ops.agc_release_mem = mock_agc_release_mem;
        p.ops.dmem_alloc = mock_sc_dmem_alloc;
        p.ops.now_ns = mock_vo_now_ns;
        p.enabled = p.swap_captured = p.swap_fg_ready = 1;
        p.reg_handle = 9;
        p.gen_buf_count = 2;
        p.swap_fg_min_words = 2361;
        p.swap_fg_built_mode = OPTI_FG_FSR3;
        p.fg_multiplier = (variant & 1u) ? OPTI_FG_MULT_X2 : OPTI_FG_MULT_X3;
        for (unsigned i = 0; i < 4; ++i)
            opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 0, 1, 0, 0);
        assert(p.rt_append_probes == 4 && p.rt_append_active);
        for (unsigned i = 0; i < 2; ++i) {
            cb.up = NULL;
            opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 0, 1, 0, 0);
            assert(!p.rt_append_probe_va && !p.rt_append_active && !p.rt_append_need_bufs);
            cb.up = words + 8;
            opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 1, 1, 0, 0);
            if (!i) {
                assert(p.rt_append_active && p.rt_append_probe_va == (uintptr_t)cb.up);
                assert(p.rt_append_state == 1);
                if (variant == 3) {
                    /* Base x2 already restarts its own budget. A fresh sample
                     * still cannot activate FG without a matching submit. */
                    assert(p.rt_append_probes == 1 && !p.pbz_reset_retry);
                    assert(!p.pub_seq && !p.rt_append_need_bufs && g_mock_vo.orig_calls == 6);
                    break;
                }
                assert(p.rt_append_probes == 4);
            }
        }
        if (variant != 3) {
            assert(p.rt_append_state == 3 && !p.rt_append_active);
            assert(!p.pub_seq && !p.rt_append_need_bufs && g_mock_vo.orig_calls == 8);
        }
    }
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
}

static void test_output_scoped_agc_priority(void) {
    static OptiFlipPacer p;
    for (unsigned variant = 0; variant < 4; ++variant) {
        const unsigned scoped = variant != 0;
        memset(&p, 0, sizeof(p));
        memset(&g_mock_vo, 0, sizeof(g_mock_vo));
        p.cfg.pbz_base = variant == 1;
        p.cfg.pbz_pro = variant == 2;
        p.cfg.crimson_base = variant == 3;
        p.cfg.flip_is_agc_dcb = 1;
        p.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_orig_agc_set_flip;
        p.cfg.orig_alt_vo_flip_va = (uint64_t)(uintptr_t)mock_vo_submit_flip;
        p.reg_handle = 9;
        p.prev_game_buf = -1;
        /* Even with FG off, only the selected source may update history. */
        opti_flip_pacer_on_agc_set_flip(&p, NULL, 7, 0, 1, 0, 0);
        assert(p.stat_hooks_seen == 0 && p.agc_flips_seen == 1);
        opti_flip_pacer_on_vo_submit_flip(&p, 9, 1, 1, 0);
        assert(p.stat_hooks_seen == scoped);
        assert(p.prev_game_buf == (scoped ? 1 : -1));
        opti_flip_pacer_on_agc_set_flip(&p, NULL, 9, 2, 1, 0, 0);
        opti_flip_pacer_on_agc_set_flip(&p, NULL, 7, 0, 1, 0, 0);
        opti_flip_pacer_on_vo_submit_flip(&p, 9, 0, 1, 0);
        assert(p.stat_hooks_seen == scoped + 1 && p.prev_game_buf == 2);
        p.reg_handle = -1;
        opti_flip_pacer_on_vo_submit_flip(&p, 0, 1, 1, 0);
        assert(p.prev_game_buf == 2);
        p.reg_handle = 0;
        opti_flip_pacer_on_vo_submit_flip(&p, 0, 1, 1, 0);
        assert(p.prev_game_buf == (scoped ? 1 : 2));
        opti_flip_pacer_on_agc_set_flip(&p, NULL, 0, 0, 1, 0, 0);
        opti_flip_pacer_on_vo_submit_flip(&p, 0, 2, 1, 0);
        assert(p.prev_game_buf == 0 && p.pub_seq == 0);
        assert(g_mock_vo.orig_calls == 4 && g_mock_vo.submit_calls == 5);
    }
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
}

static uint64_t refresh_test_ns, refresh_test_step;
static unsigned refresh_calls, refresh_fail_at;
static uint64_t refresh_test_clock(void *ctx) {
    (void)ctx;
    return refresh_test_ns;
}

static int32_t refresh_test_wait(int32_t handle) {
    assert(handle == 9);
    if (++refresh_calls == refresh_fail_at) return -1;
    refresh_test_ns += refresh_test_step;
    return 0;
}

static void test_incomplete_refresh_measurement(void) {
    static OptiFlipPacer p;
    for (unsigned fail = 1; fail <= 4; ++fail) {
        memset(&p, 0, sizeof(p));
        p.ops.vo_wait_vblank = refresh_test_wait;
        p.ops.now_ns = refresh_test_clock;
        p.last_handle = 9;
        p.refresh_hz = 60;
        refresh_test_ns = 1000000000;
        refresh_test_step = 8341666;
        refresh_calls = 0;
        refresh_fail_at = fail;
        ++p.stat_passthrough;
        assert(opti_flip_pacer_step_worker(&p) == 0);
        assert(!p.adaptive_verified_120 && p.refresh_hz == 60);
        assert(!p.refresh_measured && p.refresh_invalid_retries == 1);
        refresh_fail_at = 0;
        for (unsigned i = 0; i < 5; ++i) {
            ++p.stat_passthrough;
            assert(opti_flip_pacer_step_worker(&p) == 0);
        }
        assert(p.refresh_measured && p.adaptive_verified_120 && p.refresh_hz == 120);
        assert(p.refresh_invalid_retries == 0);
    }
    const uint64_t intervals[] = {16667000, 13500000, 20845000, 8341666};
    for (unsigned i = 0; i < 4; ++i) {
        refresh_test_step = intervals[i];
        p.refresh_measured = 0;
        ++p.stat_passthrough;
        assert(opti_flip_pacer_step_worker(&p) == 0);
        assert(p.refresh_measured && p.refresh_hz == (i ? 120u : 60u));
        assert(p.adaptive_verified_120 == (i == 3));
        assert(p.vrr_verified_120 == (i == 1 || i == 2));
    }
    /* A persistent error must not keep the worker sampling forever. */
    p.refresh_measured = 0;
    refresh_fail_at = 3;
    for (unsigned i = 0; i < 25; ++i) {
        refresh_calls = 0;
        ++p.stat_passthrough;
        assert(opti_flip_pacer_step_worker(&p) == 0);
    }
    assert(p.refresh_measured && !p.adaptive_verified_120 && !p.vrr_verified_120 && !refresh_calls);
}

static void test_vrr_120hz_verified_pacing_gates(void) {
    static OptiFlipPacer p;
    memset(&p, 0, sizeof(p));
    p.ops.vo_wait_vblank = refresh_test_wait;
    p.ops.now_ns = refresh_test_clock;
    p.last_handle = 9;
    p.refresh_hz = 60;
    refresh_test_ns = 1000000000;
    refresh_test_step = 20845000; /* 48 Hz VRR LFC */
    refresh_calls = refresh_fail_at = 0;
    ++p.stat_passthrough;
    assert(opti_flip_pacer_step_worker(&p) == 0);
    assert(p.refresh_measured && p.refresh_hz == 120u);
    assert(!p.adaptive_verified_120 && p.vrr_verified_120);
    assert(!p.verified_native_60);

    /* Wukong prefer60 and GTA VI gta_x3 use the VRR-verified 120 Hz marker
     * while leaving adaptive Auto-FG gated on the tight native sample. */
    p.cfg.prefer60 = 1;
    p.cfg.gta_x3_cadence = 1;
    p.game_raw_flip_rate = 1;
    p.hdmi_120hz_forced = 1;
    p.stat_hook_real_mfps = 29970;
    assert(opti_flip_pacer_base_period_ns(&p, 2) == UINT64_C(8341666) * 2u);
    p.stat_hook_real_mfps = 39960;
    assert(opti_flip_pacer_base_period_ns(&p, 3) == UINT64_C(8341666) * 3u);
    assert(opti_flip_pacer_adaptive_mult(&p, 1, 2) == 2u);
    assert(p.adaptive_reason && strcmp(p.adaptive_reason, "120 Hz unverified") == 0);

    __atomic_store_n(&p.vrr_verified_120, 0u, __ATOMIC_RELEASE);
    p.stat_hook_real_mfps = 29970;
    assert(opti_flip_pacer_base_period_ns(&p, 2) == UINT64_C(8341666) * 4u);
    p.stat_hook_real_mfps = 39960;
    assert(opti_flip_pacer_base_period_ns(&p, 3) == UINT64_C(8341666) * 4u);
}

static int32_t test_display_result;
static uint32_t test_display_mode;
static int32_t test_display_config(int32_t handle, uint32_t mode, const void *a,
                                   const void *b, const void *c) {
    (void)handle; (void)a; (void)b; (void)c;
    test_display_mode = mode;
    return test_display_result;
}

static void test_display_passthrough(void) {
    static OptiFlipPacer p;
    for (unsigned variant = 0; variant < 5; ++variant) {
        memset(&p, 0, sizeof(p));
        p.cfg.acs_base = variant != 0 && variant != 4;
        p.cfg.crimson_base = variant == 4;
        p.enabled = variant == 2;
        p.hdmi_120hz_requested = variant == 3;
        p.last_handle = p.reg_handle = 9;
        p.ops.vo_wait_vblank = refresh_test_wait;
        p.ops.now_ns = refresh_test_clock;
        refresh_test_ns = 1000000000;
        refresh_test_step = 16667000;
        refresh_calls = refresh_fail_at = 0;
        ++p.stat_passthrough;
        assert(!opti_flip_pacer_step_worker(&p));
        if (variant == 1) {
            assert(!refresh_calls && !p.refresh_measured);
            opti_flip_pacer_set_enabled(&p, 1, 2, 0);
            ++p.stat_passthrough;
            assert(!opti_flip_pacer_step_worker(&p));
        }
        assert(refresh_calls == ((variant == 0 || variant == 3) ? 9 : 4));
        assert(p.refresh_measured && p.refresh_hz == 60 && p.verified_native_60);
    }

    p.ops.vo_configure_output = test_display_config;
    p.ops.vo_set_flip_rate = mock_vo_set_flip_rate;
    p.game_flip_rate = p.game_raw_flip_rate = 1;
    p.game_last_cfg_mode = 4;
    p.hdmi_120hz_forced = p.flip_rate_unlocked = p.enabled = 1;
    test_display_result = 0;
    assert(!opti_flip_pacer_on_configure_output(&p, 7, 15, NULL, NULL, NULL));
    assert(test_display_mode == 15 && p.last_handle == 9 && p.game_last_cfg_mode == 4);
    assert(p.hdmi_120hz_forced && !p.stat_cfg_output_calls);
    assert(!opti_flip_pacer_on_set_flip_rate(&p, 7, 2));
    assert(g_mock_vo.last_flip_rate == 2 && p.last_handle == 9);
    assert(p.game_flip_rate == 1 && p.game_raw_flip_rate == 1);
    test_display_result = -10;
    assert(opti_flip_pacer_on_configure_output(&p, 9, 15, NULL, NULL, NULL) == -10);
    assert(p.hdmi_120hz_forced && p.game_last_cfg_mode == 4);
    test_display_result = 0;
    assert(!opti_flip_pacer_on_configure_output(&p, 9, 15, NULL, NULL, NULL));
    assert(!p.hdmi_120hz_forced && p.game_last_cfg_mode == 15);
    assert(!opti_flip_pacer_on_set_flip_rate(&p, 9, 2));
    assert(g_mock_vo.last_flip_rate == 0 && p.game_flip_rate == 2);
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
}

static unsigned stalled_sleeps;
static void test_stalled_sleep(void *ctx, uint32_t us) {
    (void)ctx;
    assert(us == 200u);
    ++stalled_sleeps;
    assert(stalled_sleeps <= 750u);
}

static void test_stalled_passthrough_clock(void) {
    static OptiFlipPacer p;
    memset(&p, 0, sizeof(p));
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
    p.worker_spawned = 1;
    p.pub_seq = 1;
    p.reg_handle = 9;
    p.cfg.orig_flip_va = (uint64_t)(uintptr_t)mock_vo_submit_flip;
    p.ops.now_ns = refresh_test_clock;
    p.ops.sleep_us = test_stalled_sleep;
    refresh_test_ns = 1000000000;
    stalled_sleeps = 0;
    assert(!opti_flip_pacer_on_vo_submit_flip(&p, 9, 0, 1, 0));
    assert(stalled_sleeps == 750 && !p.worker_done && p.pub_seq == 1);
    assert(g_mock_vo.submit_calls == 1);
    memset(&g_mock_vo, 0, sizeof(g_mock_vo));
}

static struct {
    int32_t  rc;
    uint32_t calls;
    int32_t  last_handle;
    uint64_t next[16];
} g_hfw_gfs;

static int32_t mock_hfw_get_flip_status(int32_t handle, uint64_t st[16]) {
    g_hfw_gfs.calls++;
    g_hfw_gfs.last_handle = handle;
    if (g_hfw_gfs.rc != 0) {
        return g_hfw_gfs.rc;
    }
    if (st) {
        memcpy(st, g_hfw_gfs.next, sizeof(g_hfw_gfs.next));
    }
    return 0;
}

static uint64_t mock_hfw_flip_target(void *dcb, int32_t handle, int32_t buf,
                                     int32_t mode, int64_t arg, uint64_t r9) {
    (void)dcb; (void)handle; (void)buf; (void)mode; (void)arg; (void)r9;
    return 0u;
}

static uint64_t hfw_expected_back(uint64_t vb_ns, uint64_t tsc_hz, uint32_t after) {
    const uint64_t us = (uint64_t)after * (vb_ns ? vb_ns : UINT64_C(16683333)) / 1000u +
                        UINT64_C(2500);
    return us * (tsc_hz / 1000u) / 1000u;
}

static OPTI_TEST_NOINLINE void test_hfw_get_flip_status_pair_view(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    OptiFlipPacerStats   st;
    uint64_t             mock_gfs_got;
    uint64_t             mock_flip_got;
    uint64_t             mock_clk_got;
    OptiVoGetFlipStatusFn gfs_fn;
    uint64_t             stbuf[16];
    uint32_t             i;
    const uint64_t       tsc_hz = UINT64_C(1596300119);
    const uint64_t       vb_ns  = UINT64_C(16683333);

    memset(&g_hfw_gfs, 0, sizeof(g_hfw_gfs));
    memset(&cfg, 0, sizeof(cfg));
    memset(&ops, 0, sizeof(ops));
    mock_gfs_got  = (uint64_t)(uintptr_t)mock_hfw_get_flip_status;
    mock_flip_got = (uint64_t)(uintptr_t)mock_hfw_flip_target;
    mock_clk_got  = UINT64_C(0x1234500);
    cfg.hfw_base                = 1u;
    cfg.flip_got_va             = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.orig_flip_va            = (uint64_t)(uintptr_t)mock_hfw_flip_target;
    cfg.flip_is_agc_dcb         = 0u;
    cfg.hfw10_status_got_va     = (uint64_t)(uintptr_t)&mock_gfs_got;
    cfg.hfw10_clock_got_va      = (uint64_t)(uintptr_t)&mock_clk_got;
    cfg.hfw10_image_lo          = 0u;
    cfg.hfw10_image_hi          = 0u;
    cfg.tsc_hz                  = tsc_hz;
    ops.vo_get_flip_status      = mock_hfw_get_flip_status;
    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.hook_installed == 1u);
    assert(pacer.hfw10.installed == 1u);
    assert(pacer.hfw10.clock_va == mock_clk_got);
    assert(mock_gfs_got != (uint64_t)(uintptr_t)mock_hfw_get_flip_status);
    assert(pacer.ops.vo_get_flip_status == mock_hfw_get_flip_status);
    opti_flip_pacer_get_stats(&pacer, &st);
    assert(st.get_status_hook_installed == 1u);

    /* Simulate a live x2 swapchain pair presentation on handle 5. */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    pacer.reg_handle = 5;
    pacer.last_handle = 5;
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    pacer.vblank_ns = vb_ns;
    gfs_fn = (OptiVoGetFlipStatusFn)(uintptr_t)mock_gfs_got;

    for (i = 0u; i < 16u; ++i) {
        g_hfw_gfs.next[i] = 0x1000u + i;
    }
    g_hfw_gfs.next[5] = 100000000u; /* reported TSC flip time */
    g_hfw_gfs.next[6] = (UINT64_C(2) << 32) | 0x12345678u; /* raw pending=2 */
    g_hfw_gfs.next[7] = 2u;     /* currentBuffer */
    g_hfw_gfs.rc      = 0;

    /* Untracked raw pending=1 must stay 1 (never a false 0 before a pair is
     * actually tracked), and the raw answer is returned unchanged. */
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 2u && stbuf[5] == 100000000u);
    for (i = 0u; i < OPTI_HFW10_RING; ++i) {
        __atomic_store_n(&pacer.hfw10.first[i], 0u, __ATOMIC_RELAXED);
    }
    pacer.hfw10.subm = 0u;
    g_hfw_gfs.next[6] = (UINT64_C(1) << 32) | 0x55u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 1u && (stbuf[6] & 0xFFFFFFFFull) == 0x55u);
    assert(stbuf[5] == 100000000u); /* no pair tracking -> no time view */

    /* Track frames 1 (real-only), 2 and 3 (generated + real). */
    pacer.vo_flips_submitted = 5u;
    opti_hfw10_note(&pacer.hfw10, 1u, 1u);
    opti_hfw10_note(&pacer.hfw10, 2u, 2u);
    opti_hfw10_note(&pacer.hfw10, 2u, 3u);
    opti_hfw10_note(&pacer.hfw10, 3u, 4u);
    opti_hfw10_note(&pacer.hfw10, 3u, 5u);
    pacer.pub_seq = 3u;
    pacer.worker_done = 3u;
    __atomic_store_n(&pacer.hfw10.paired_seq, 3u, __ATOMIC_RELEASE);

    /* 2 raw pending flips = one game frame pending; last shown flip is the
     * real flip of frame 2, one flip after its generated frame. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(2) << 32) | 0x12345678u;
    g_hfw_gfs.next[7] = 2u;
    assert(gfs_fn(5, stbuf) == 0);
    assert(g_hfw_gfs.calls == 3u && g_hfw_gfs.last_handle == 5);
    assert((stbuf[6] >> 32) == 1u);
    assert((stbuf[6] & 0xFFFFFFFFull) == 0x12345678ull);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 1u));
    assert(stbuf[7] == 2u && stbuf[0] == 0x1000u && stbuf[15] == 0x100fu);

    /* Raw pending=1 with a tracked frame whose generated flip is already on
     * screen completes that game frame; the reported time moves back only the
     * 2.5 ms generator cost. Untracked raw pending=1 above was left at 1. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(1) << 32) | 0x55u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 0u && (stbuf[6] & 0xFFFFFFFFull) == 0x55u);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 0u));
    /* Raw pending=0 with real frame 3 already shown. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = 0x66u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 0u);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 1u));
    /* Do not underflow/wrap the TSC when it is smaller than the offset. */
    g_hfw_gfs.next[5] = 1u;
    g_hfw_gfs.next[6] = 0x66u;
    assert(gfs_fn(5, stbuf) == 0);
    assert(stbuf[5] == 1u);
    /* Four raw pending flips = two game frames pending, and the pair view is
     * not a blind divide-by-two. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(4) << 32) | 0x77u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 2u);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 0u));

    /* Other VideoOut handle always gets raw status/result. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(7) << 32) | 0xAAu;
    assert(gfs_fn(6, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);

    /* Non-zero original return leaves status untouched. */
    g_hfw_gfs.rc = -5;
    memset(stbuf, 0xA5, sizeof(stbuf));
    assert(gfs_fn(5, stbuf) == -5);
    assert(stbuf[5] == 0xA5A5A5A5A5A5A5A5ull &&
           stbuf[6] == 0xA5A5A5A5A5A5A5A5ull);
    g_hfw_gfs.rc = 0;

    /* Native-only states (warmup/skip/OOM/fallback/switch/off/paused/stopped/
     * x3/menu/small-DCB) return the original answer: no pair change, no time shift. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(7) << 32) | 0xBBu;

    /* LSFG retire clears swap_fg_ready after the block is consumed while the
     * generated+real pair is still pending: the latest submitted frame is still
     * paired, so the pair view MUST remain active. */
    __atomic_store_n(&pacer.swap_fg_ready, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hfw10.paired_seq, 3u, __ATOMIC_RELEASE);
    g_hfw_gfs.next[6] = (UINT64_C(2) << 32) | 0xB1u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 1u && (stbuf[6] & 0xFFFFFFFFull) == 0xB1ull);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 1u));

    /* A native-only latest frame (worker-side skip or a real-only slot after a
     * paired frame) must return raw even while swap_fg_ready/fg_presenting_active
     * are still set. */
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hfw10.paired_seq, 0u, __ATOMIC_RELEASE);
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(7) << 32) | 0xBBu;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.hfw10.paired_seq, 3u, __ATOMIC_RELEASE);

    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_OFF, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 0u, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);

    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);

    pacer.cfg.hfw_base = 0u;
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    pacer.cfg.hfw_base = 1u;

    opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hfw10.paired_seq, pacer.hfw10.subm, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.menu_bypass_active, 1u, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.menu_bypass_active, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.small_dcb_standby, 1u, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.small_dcb_standby, 0u, __ATOMIC_RELEASE);

    opti_flip_pacer_pause(&pacer);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    opti_flip_pacer_resume(&pacer);
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hfw10.paired_seq, pacer.hfw10.subm, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.lag_paused, 1, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.lag_paused, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.gpu_fault_paused, 1, __ATOMIC_RELEASE);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);
    __atomic_store_n(&pacer.gpu_fault_paused, 0, __ATOMIC_RELEASE);

    /* Generator switch clears swap_fg blocks -> raw status until a new pair is live. */
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.hfw10.paired_seq, pacer.hfw10.subm, __ATOMIC_RELEASE);
    opti_flip_pacer_clear_swap_fg_blocks(&pacer);
    assert(gfs_fn(5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 7u && stbuf[5] == 100000000u);

    /* Hook restore on shutdown. */
    opti_flip_pacer_shutdown(&pacer);
    assert(mock_gfs_got == (uint64_t)(uintptr_t)mock_hfw_get_flip_status);
    assert(pacer.hfw10.installed == 0u);
    assert(mock_flip_got == (uint64_t)(uintptr_t)mock_hfw_flip_target);

    /* Non-HFW title never installs the GetFlipStatus hook. */
    memset(&g_hfw_gfs, 0, sizeof(g_hfw_gfs));
    mock_gfs_got  = (uint64_t)(uintptr_t)mock_hfw_get_flip_status;
    mock_flip_got = (uint64_t)(uintptr_t)mock_hfw_flip_target;
    cfg.hfw_base = 0u;
    cfg.flip_got_va = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.hfw10_status_got_va = (uint64_t)(uintptr_t)&mock_gfs_got;
    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.hfw10.installed == 0u);
    assert(mock_gfs_got == (uint64_t)(uintptr_t)mock_hfw_get_flip_status);
    opti_flip_pacer_shutdown(&pacer);

    /* Direct handler fallback through ops when no GOT VA is configured:
     * raw untracked pending=1 stays 1. */
    cfg.hfw_base = 1u;
    cfg.flip_got_va = 0u;
    cfg.orig_flip_va = 0u;
    cfg.hfw10_status_got_va = 0u;
    cfg.hfw10_clock_got_va = 0u;
    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    pacer.reg_handle = 5;
    pacer.last_handle = 5;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    __atomic_store_n(&pacer.swap_fg_ready, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.swap_fg_built_mode, (uint32_t)OPTI_FG_FSR3, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.fg_presenting_active, 1u, __ATOMIC_RELEASE);
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(1) << 32) | 0xCCu;
    assert(opti_flip_pacer_on_get_flip_status(&pacer, 5, stbuf) == 0);
    assert((stbuf[6] >> 32) == 1u && (stbuf[6] & 0xFFFFFFFFull) == 0xCCu);
    assert(stbuf[5] == 100000000u);
    opti_flip_pacer_shutdown(&pacer);
}

static int32_t mock_agc_submit_dcb_fail(const OptiAgcSubmitDesc *desc) {
    (void)desc;
    return -1;
}

static void hfw_lsfg_publish_block_with_bufs(OptiFlipPacer *pacer, int32_t gen0, int32_t real,
                                             const uint32_t *body, uint32_t body_words) {
    uint32_t c;
    uint32_t r;
    assert(opti_flip_pacer_begin_lsfg_update(pacer) == 1);
    for (c = 0u; c < pacer->swap_buf_count; ++c) {
        for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
            assert(opti_flip_pacer_set_swap_fg_slot_real_ex(
                       pacer, c, r, (int32_t)(c ^ 1u), gen0, -1, real, body, body_words,
                       1u, 1u) == 1);
        }
    }
    opti_flip_pacer_commit_swap_fg_update(pacer, pacer->swap_gen, (uint32_t)OPTI_FG_LSFG,
                                          (uint32_t)OPTI_FG_MULT_X2, 0x7777u, NULL, NULL, 1u);
    assert(pacer->swap_fg_ready == 1u && pacer->lsfg_ready_gen != 0u);
}

static OPTI_TEST_NOINLINE void test_hfw_lsfg_worker_retire_pair_and_skip(void) {
    static OptiFlipPacer pacer;
    static uint32_t      body[64];
    OptiFlipPacerConfig  cfg;
    OptiFlipPacerOps     ops;
    OptiVideoOutBuffer   game_bufs[2];
    uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t             sdr_fmt = UINT64_C(0x8000000022000000);
    uint64_t             mock_flip_got;
    uint64_t             mock_gfs_got;
    uint64_t             mock_clk_got = UINT64_C(0x1234600);
    volatile uint32_t    gpu_label = 0u;
    OptiVoGetFlipStatusFn gfs_fn;
    uint64_t             stbuf[16];
    uint32_t             i;
    const uint64_t       tsc_hz = UINT64_C(1596300119);
    const uint64_t       vb_ns  = UINT64_C(16683333);

    memset(&g_hfw_gfs, 0, sizeof(g_hfw_gfs));
    memset(&g_vrr_env, 0, sizeof(g_vrr_env));
    memset(&g_mock_sc, 0, sizeof(g_mock_sc));
    staging_env_reset();
    g_vrr_env.now_ns         = UINT64_C(50000000000);
    g_vrr_env.cur_disp       = -1;
    g_vrr_env.vblank_step_ns = vb_ns;
    for (i = 0u; i < 64u; ++i) body[i] = OPTI_PM4_NOP1;
    g_mock_vo_sub_label_ptr = &gpu_label;
    g_mock_vo_sub_calls     = 0u;

    mock_flip_got = (uint64_t)(uintptr_t)mock_vrr_submit_flip;
    mock_gfs_got  = (uint64_t)(uintptr_t)mock_hfw_get_flip_status;
    memset(&cfg, 0, sizeof(cfg));
    cfg.orig_flip_va          = (uint64_t)(uintptr_t)mock_vrr_submit_flip;
    cfg.flip_got_va           = (uint64_t)(uintptr_t)&mock_flip_got;
    cfg.gpu_label_va          = (uint64_t)(uintptr_t)&gpu_label;
    cfg.flip_is_agc_dcb       = 0u;
    cfg.spawn_thread          = 0u;
    cfg.mem_budget_bytes      = UINT64_C(256) << 20;
    cfg.hfw_base              = 1u;
    cfg.hfw10_status_got_va   = (uint64_t)(uintptr_t)&mock_gfs_got;
    cfg.hfw10_clock_got_va    = (uint64_t)(uintptr_t)&mock_clk_got;
    cfg.hfw10_image_lo        = 0u;
    cfg.hfw10_image_hi        = 0u;
    cfg.tsc_hz                = tsc_hz;

    memset(&ops, 0, sizeof(ops));
    ops.agc_release_mem       = mock_rtapp_release_mem;
    ops.agc_cb_nop            = mock_vo_agc_cb_nop;
    ops.agc_submit_dcb        = mock_agc_submit_dcb_ok;
    ops.vo_submit_flip        = mock_vrr_submit_flip;
    ops.vo_get_flip_status    = mock_hfw_get_flip_status;
    ops.vo_wait_vblank        = mock_vrr_wait_vblank;
    ops.vo_set_flip_rate      = mock_vrr_set_flip_rate;
    ops.vo_register_buffers2  = mock_sc_reg_bufs2;
    ops.vo_unregister_buffers = mock_sc_unreg_bufs;
    ops.dmem_alloc            = staging_mock_alloc;
    ops.dmem_free             = staging_mock_free;
    ops.now_ns                = mock_vrr_now_ns;
    ops.sleep_us              = mock_vrr_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &cfg, &ops) == 0);
    assert(pacer.hook_installed == 1u && pacer.hfw10.installed == 1u);
    assert(pacer.ops.vo_get_flip_status == mock_hfw_get_flip_status);
    pacer.vblank_ns = vb_ns;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(game_bufs, 0, sizeof(game_bufs));
    game_bufs[0].data = (void *)(uintptr_t)UINT64_C(0x740000000);
    game_bufs[1].data = (void *)(uintptr_t)UINT64_C(0x742000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, game_bufs, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u && pacer.gen_buf_count > 0u);

    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = 0u;
    g_hfw_gfs.next[7] = 0u;

    /* Warmup frame 1: native-only handoff (no LSFG block published yet). */
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 100) == 0);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(g_vrr_env.sub_count == 1u);
    assert(pacer.vo_flips_submitted == 1u);
    assert(pacer.hfw10.subm == 1u && pacer.hfw10.paired_seq == 0u);
    g_vrr_env.sub_count = 0u;

    /* Frame 2: publish LSFG block; hook claims it (worker submits block and
     * retires the claim before VideoOut flips are submitted). */
    hfw_lsfg_publish_block_with_bufs(&pacer, pacer.gen_bufs[0], pacer.gen_bufs[1],
                                     body, 64u);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 1, 1, 101) == 0);
    assert(pacer.ring[2u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 1u);
    assert(pacer.ring[2u % OPTI_FLIP_RING_SIZE].gen_count == 1u);
    assert(pacer.swap_fg_ready == 1u && pacer.lsfg_claims == 1u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u && pacer.lsfg_claims == 0u);
    assert(pacer.vo_flips_submitted == 3u);
    assert(g_vrr_env.sub_count == 2u && g_vrr_env.sub_bufs[0] == pacer.gen_bufs[0] &&
           g_vrr_env.sub_bufs[1] == pacer.gen_bufs[1]);
    assert(pacer.hfw10.subm == 2u && pacer.hfw10.paired_seq == 2u);

    /* GetFlipStatus BEFORE any next LSFG build: swap_fg_ready is 0 after
     * retire but the submitted generated+real pair is still pending. */
    gfs_fn = (OptiVoGetFlipStatusFn)(uintptr_t)mock_gfs_got;
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(2) << 32) | 0xA1u;
    g_hfw_gfs.next[7] = 1u;
    assert(gfs_fn(9, stbuf) == 0);
    assert((stbuf[6] >> 32) == 1u && (stbuf[6] & 0xFFFFFFFFull) == 0xA1u);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 0u));
    /* Raw pending=1 with the generated flip shown completes the game frame. */
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(1) << 32) | 0xA2u;
    assert(gfs_fn(9, stbuf) == 0);
    assert((stbuf[6] >> 32) == 0u && (stbuf[6] & 0xFFFFFFFFull) == 0xA2u);
    assert(stbuf[5] == 100000000u - hfw_expected_back(vb_ns, tsc_hz, 0u));

    /* Frame 3: a paired slot whose LSFG block submit fails falls back to a
     * single native frame. It must not be treated as a pair (raw pending/time)
     * even though fg_presenting_active/swap_fg_built_mode remain live. */
    g_hfw_gfs.next[6] = 0u;
    g_hfw_gfs.next[7] = 1u;
    hfw_lsfg_publish_block_with_bufs(&pacer, pacer.gen_bufs[2], pacer.gen_bufs[3],
                                     body, 64u);
    assert(opti_flip_pacer_on_vo_submit_flip(&pacer, 9, 0, 1, 102) == 0);
    assert(pacer.ring[3u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 1u);
    assert(pacer.ring[3u % OPTI_FLIP_RING_SIZE].gen_count == 1u);
    pacer.ops.agc_submit_dcb = mock_agc_submit_dcb_fail;
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u && pacer.lsfg_claims == 0u);
    assert(pacer.vo_flips_submitted == 4u);
    assert(pacer.hfw10.subm == 3u && pacer.hfw10.paired_seq == 2u);
    assert(__atomic_load_n(&pacer.fg_presenting_active, __ATOMIC_ACQUIRE) == 1u);
    g_hfw_gfs.next[5] = 100000000u;
    g_hfw_gfs.next[6] = (UINT64_C(1) << 32) | 0xE1u;
    assert(gfs_fn(9, stbuf) == 0);
    assert((stbuf[6] >> 32) == 1u && (stbuf[6] & 0xFFFFFFFFull) == 0xE1u);
    assert(stbuf[5] == 100000000u);

    opti_flip_pacer_shutdown(&pacer);
    assert(mock_gfs_got == (uint64_t)(uintptr_t)mock_hfw_get_flip_status);
    assert(mock_flip_got == (uint64_t)(uintptr_t)mock_vrr_submit_flip);
    assert(g_stg_env.live_count == 0u);
    g_mock_vo_sub_label_ptr = NULL;
}

int main(void) {
    assert(strstr(opti_low_dmem_reason(OPTI_BOOT_FLAG_DIET_BLOCKED_NODIET, OPTI_MEM_DIET_ON), ".nodiet"));
    {
        assert(opti_dmem_recovered(1, 128u << 20, 80u << 20));
        assert(!opti_dmem_recovered(1, 96u << 20, 48u << 20));
        assert(!opti_dmem_recovered(0, 128u << 20, 80u << 20));
        assert(!opti_dmem_recovered(1, 128u << 20, 0));
        OptiGfx10Desc view = {0};
        view.valid = 1;
        view.words[1] = 3u << 30;
        view.words[2] = (2847u >> 2) | (1599u << 14);
        assert(opti_view_fits(&view, 1878, 1057));
        assert(opti_view_fits(&view, 2848, 1600));
        assert(!opti_view_fits(&view, 3840, 2160));
        assert(!opti_view_jump(0, 1878) && !opti_view_jump(1878, 1856));
        assert(opti_view_jump(1878, 1536) && opti_view_jump(1536, 1878));
        assert(opti_swap_available(1, 0, 0));
        assert(!opti_swap_available(1, 1, 0));
        assert(!opti_swap_available(1, 0, 1));
        assert(!opti_swap_available(0, 0, 0));
        assert(opti_wait_for_game_buffers(1, 1, OPTI_FG_OFF, 0));
        assert(!opti_wait_for_game_buffers(1, 1, OPTI_FG_OFF, 1));
        assert(!opti_wait_for_game_buffers(1, 1, 1, 0));
        assert(!opti_wait_for_game_buffers(1, OPTI_FG_OFF, OPTI_FG_OFF, 0));
        assert(!opti_wait_for_game_buffers(0, 1, OPTI_FG_OFF, 0));
        static OptiFlipPacer p;
        p.refresh_hz = 120;
        p.vblank_ns = 8342000;
        p.game_raw_flip_rate = 1;
        p.hdmi_120hz_forced = 1;
        p.refresh_measured = p.adaptive_verified_120 = 1;
        p.stat_hook_real_mfps = 29970;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 33368000);
        p.cfg.gta_x3_cadence = 1;
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 33368000);
        p.stat_hook_real_mfps = 39960;
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 25026000);
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 33368000);
        p.game_raw_flip_rate = 3;
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 33368000);
        p.game_raw_flip_rate = 1;
        p.adaptive_verified_120 = 0;
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 33368000);
        p.vrr_verified_120 = 1;
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 25026000);
        p.vrr_verified_120 = 0;
        p.adaptive_verified_120 = 1;
        p.cfg.gta_x3_cadence = 0;
        p.stat_hook_real_mfps = 29970;
        p.cfg.prefer60 = 1;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 16684000);
        assert(opti_flip_pacer_base_period_ns(&p, 3) == 33368000);
        p.adaptive_verified_120 = 0;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 33368000);
        p.vrr_verified_120 = 1;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 16684000);
        p.vrr_verified_120 = 0;
        p.adaptive_verified_120 = 1;
        p.game_raw_flip_rate = 3;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 33368000);
        p.game_raw_flip_rate = 2;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 25026000);
        p.refresh_hz = 60;
        p.vblank_ns = 16684000;
        p.game_raw_flip_rate = 1;
        assert(opti_flip_pacer_base_period_ns(&p, 2) == 33368000);
        assert(opti_half_mv_grid(1, 0, 1920, 1080, 960, 540));
        assert(!opti_half_mv_grid(0, 0, 1920, 1080, 960, 540));
        assert(!opti_half_mv_grid(1, 0, 1920, 1080, 1920, 1080));
        assert(!opti_half_mv_grid(1, OPTI_FSR_FLAG_MV_DISPLAY_RES, 1920, 1080, 960, 540));
        OptiConfig local;
        opti_config_init_defaults(&local);
        local.upscaler = OPTI_UPSCALER_PSSR;
        local.rcas_enabled = local.color_grade_enabled = 1;
        local.split_compare_pct = 50;
        local.force_120hz = 1;
        opti_apply_local_compat(0, &local);
        assert(local.force_120hz);
        opti_apply_local_compat(OPTI_BOOT_FLAG_NATIVE_REFRESH, &local);
        assert(!local.force_120hz);
        assert(opti_config_needs_dcb_work(&local));
        opti_apply_local_compat(OPTI_BOOT_FLAG_NATIVE_PSSR, &local);
        assert(!opti_config_needs_dcb_work(&local) && local.upscaler == OPTI_UPSCALER_PSSR);
        local.upscaler = OPTI_UPSCALER_FSR31;
        local.fg_mode = OPTI_FG_FSR3;
        local.fg_multiplier = OPTI_FG_MULT_X2;
        assert(opti_prime_fg_first(OPTI_BOOT_FLAG_FG_FIRST, &local, OPTI_UPSCALER_OFF, 300, 0));
        assert(!opti_prime_fg_first(OPTI_BOOT_FLAG_FG_FIRST, &local, OPTI_UPSCALER_OFF, 300, 1));
        assert(!opti_prime_fg_first(OPTI_BOOT_FLAG_FG_FIRST, &local, OPTI_UPSCALER_OFF, 900, 0));
        assert(!opti_prime_fg_first(0, &local, OPTI_UPSCALER_OFF, 300, 0));
        OptiNativeCadence c = {0};
        for (unsigned i = 1; i < 6; ++i) {
            assert(!opti_native_cadence_hold(&c, 1, i, 59940));
            assert(!opti_native_cadence_hold(&c, 1, i, 59940));
        }
        assert(opti_native_cadence_hold(&c, 1, 6, 59940));
        for (unsigned i = 7; i < 12; ++i)
            assert(opti_native_cadence_hold(&c, 1, i, 30000));
        assert(!opti_native_cadence_hold(&c, 1, 12, 30000));
        for (unsigned i = 13; i <= 18; ++i)
            (void)opti_native_cadence_hold(&c, 1, i, 60000);
        assert(c.hold && !opti_native_cadence_hold(&c, 0, 19, 60000));
    }
    assert(strstr(opti_low_dmem_reason(0u, OPTI_MEM_DIET_OFF), "OFF in settings"));
    assert(strstr(opti_low_dmem_reason(OPTI_BOOT_FLAG_MEM_DIET, OPTI_MEM_DIET_AUTO), "diet active"));
    assert(strstr(opti_low_dmem_reason(0u, OPTI_MEM_DIET_AUTO), "no active diet"));
    test_stalled_passthrough_clock();
    test_display_passthrough();
    test_incomplete_refresh_measurement();
    test_vrr_120hz_verified_pacing_gates();
    test_output_scoped_agc_priority();
    test_pbz_final_menu_sample_reset();
    test_title_display_transitions();
    test_bootstrap_validation();
    test_wave_id_patcher();
    test_host_module_lifecycle_and_readiness();
    test_gy_recovered_identity_without_gy12_stays_fail_closed();
    test_delayed_adapter_retry_and_preresolved_dmem();
    test_flip_pacer_state_machine_and_safety();
    test_module_flip_pacer_telemetry_and_rest_mode();
    test_stage5_flip_pacer_swapchain_parity_and_anti_strobe(0);
    test_stage5_flip_pacer_swapchain_parity_and_anti_strobe(1);
    test_stage4_flip_pacer_tier_b_ridealong();
    test_stage5_triple_buffer_and_x3_swapchain_fg();
    test_stage6_5000_frame_pacing_and_gpu_timestamps();
    test_universal_120hz_and_set_flip_rate_crash_guard();
    test_hfw_get_flip_status_pair_view();
    test_hfw_lsfg_worker_retire_pair_and_skip();
    test_loading_screen_warmup_gate();
    test_stage14_x3_vblank_cap_4buf_pingpong_fallback_and_ext_fg();
    test_module_compile_heap_and_worker_stack();
    for (unsigned dual = 0; dual <= 3; ++dual) test_wave1_vo_submit_flip_fg(dual);
    test_vsync_backtoback_fallback_and_fifo_drain();
    test_vrr_120hz_pacing_6buf_disjoint_antilag_due_flip_and_catchup();
    test_pacer_generated_flip_cancel();
    test_ue5_configure_output_hook_pre_regbuf2_and_delayed_remeasure();
    test_120hz_6buf_x3_pipelined_gpu_done_seq_and_zero_drops();
    test_vo_submit_flip_busy_rotations_retry();
    test_vrr_lfc_refresh_measure_preserves_120hz();
    test_vk_stub_fail_closed_standby_and_init_log();
    test_small_dcb_passthrough_antilag_gate_and_median_refresh();
    test_small_dcb_render_thread_ib1_append(0);
    test_small_dcb_render_thread_ib1_append(1);
    test_small_dcb_render_thread_ib1_append(2);
    test_small_dcb_render_thread_ib1_append(3);
    test_small_dcb_render_thread_ib1_append(4);
    test_small_dcb_render_thread_ib1_append(5);
    test_small_dcb_render_thread_ib1_append(6);
    test_small_dcb_render_thread_ib1_append(7);
    test_small_dcb_render_thread_ib1_append(8);
    test_small_dcb_render_thread_ib1_append(9);
    test_small_dcb_render_thread_ib1_append(10);
    test_small_dcb_render_thread_ib1_append(11);
    test_small_dcb_render_thread_ib1_append(12);
    test_small_dcb_render_thread_ib1_append(13);
    test_lsfg4_staging_alignment_type_and_lifecycle();
    test_pbz_fsr_start_lsfg_switch_and_oom();
    test_crimson_first_registration_and_hdr_reregistration();
    test_pbz_base_lsfg_x2_stage_and_append(0);
    test_pbz_base_lsfg_x2_stage_and_append(1);
    test_pbz_lsfg_scope_capacity_and_fail_closed();
    test_fg_reject_latest_event_and_mode_reset();
    test_pbz_lsfg_x3_sequence_6buf_120hz_base_pro();
    test_pbz_lsfg_cold_x2_x3_base_pro();
    test_pbz_lsfg_x3_buffers_hz_and_fallback();
    test_pbz_lsfg_x3_no_confirm_stale_probe_and_oom();
    test_pbz_lsfg_x3_delayed_reset_teardown();
    test_pbz_mode_change_preserves_active_append();
    test_adaptive_fg();
    test_fp16_64bpp_swapchain_fail_closed_and_recovery();
    test_rt_append_cancel_gen_change_and_single_thread_alloc();
    test_checked_gpu_shutdown_respects_flip_pacer_drain();
    test_vk_win_rsv_validation_and_lifecycle();
    test_compile_heap_trim_policy_idle_and_low_dmem();
    printf("PASS: test_module_bootstrap (bootstrap, wave-ID patcher, delayed attach, DMEM ops, Stage 4 Tier A/B, 120Hz/SetFlipRate guard, UE5 ConfigureOutput GOT/pre-RegBuf2/delayed re-measure, VRR LFC 120Hz preservation, vk=stub fail-closed standby/init-log, 120Hz 6-buf pipelined x3 2.0x/gpu_done_seq, loading-screen warmup gate, 6-buf disjoint/4-buf/2-buf fallback/vblank cap/in-flight gate, external FG standby, DM compile heap/adaptive tier/idle trim, non-AGC SubmitFlip FG, VSYNC/fallback/FIFO-drain, and 120Hz VRR pacing/drift-free anti-lag/graceful catch-up verified)\n");
    return 0;
}
