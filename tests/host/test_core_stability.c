/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit tests for the PS5 stability subsystem (src/core/):
 *   - Base PS5 (~12.15 GiB) vs PS5 Pro (~13.33 GiB) Direct Memory detection
 *   - -1 GiB Direct Memory diet & OOM fallback cascade (FG x3->x2->OFF, then upscaler->OFF)
 *   - Rest-mode early warning monitor (LPZ-Framegen v1.3.5/1.3.6 Lock 1/2 false-alarm recovery)
 *   - Clean game-close teardown & lifecycle state machine
 *   - Config INI persistence & disk I/O suppression during suspend
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

#include "opti_config.h"
#include "opti_ipc.h"
#include "core/core_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

/* =========================================================================
 * 1. Direct Memory Model Detection, -1 GiB Diet & OOM Fallback Cascade
 * ========================================================================= */
typedef struct MockDmem {
    int64_t total_bytes;
    size_t  free_bytes;
} MockDmem;

static int64_t mock_get_total_dmem(void *ctx) {
    return ((MockDmem *)ctx)->total_bytes;
}

static int32_t mock_avail_dmem(void *ctx, int64_t start, int64_t end,
                               size_t align, int64_t *out_addr, size_t *out_size) {
    MockDmem *m = (MockDmem *)ctx;
    (void)end;
    (void)align;
    if (start > 0 || m->free_bytes == 0u) {
        return -1;
    }
    *out_addr = 0x10000000;
    *out_size = m->free_bytes;
    return 0;
}

static int32_t mock_avail_dmem_enomem(void *ctx, int64_t start, int64_t end,
                                      size_t align, int64_t *out_addr, size_t *out_size) {
    (void)ctx;
    (void)start;
    (void)end;
    (void)align;
    (void)out_addr;
    (void)out_size;
    return (int32_t)0x8002000Cu; /* SCE_KERNEL_ERROR_ENOMEM: 0 free >= 16 KiB blocks */
}

static int32_t mock_avail_dmem_eagain(void *ctx, int64_t start, int64_t end,
                                      size_t align, int64_t *out_addr, size_t *out_size) {
    (void)ctx;
    (void)start;
    (void)end;
    (void)align;
    (void)out_addr;
    (void)out_size;
    return (int32_t)0x80020023u; /* SCE_KERNEL_ERROR_EAGAIN: 0 free DMEM on FW 13.60 */
}

static OPTI_TEST_NOINLINE void test_dmem_model_and_oom_cascade(void) {
    assert(opti_dmem_detect_model(UINT64_C(4) << 30) == (uint32_t)OPTI_CONSOLE_UNKNOWN);
    assert(opti_dmem_detect_model(UINT64_C(12438) << 20) == (uint32_t)OPTI_CONSOLE_BASE);
    assert(opti_dmem_detect_model(UINT64_C(13654) << 20) == (uint32_t)OPTI_CONSOLE_PRO);

    /* Auto diet: Base PS5 -> ON, Pro without PSSR -> OFF, Pro with PSSR -> ON */
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_BASE, OPTI_MEM_DIET_AUTO, 0) == 1);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_UNKNOWN, OPTI_MEM_DIET_AUTO, 0) == 1);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_UNKNOWN, OPTI_MEM_DIET_OFF, 0) == 0);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_PRO, OPTI_MEM_DIET_AUTO, 0) == 0);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_PRO, OPTI_MEM_DIET_AUTO, 1) == 1);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_PRO, OPTI_MEM_DIET_ON, 0) == 1);
    assert(opti_dmem_should_enable_diet(OPTI_CONSOLE_BASE, OPTI_MEM_DIET_OFF, 1) == 0);

    /* Probe Base PS5 with tight free Direct Memory (240 MiB free -> 160 MiB above 80 MiB floor) */
    MockDmem mock = { (int64_t)(UINT64_C(12438) << 20), (size_t)(240u << 20) };
    OptiDmemOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.get_total_dmem = mock_get_total_dmem;
    ops.available_dmem = mock_avail_dmem;
    ops.ctx            = &mock;
    opti_dmem_set_ops(&ops);

    OptiConfig cfg;
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

    OptiDmemSnapshot snap;
    opti_dmem_probe(&cfg, 0, &snap);
    assert(snap.console_model == (uint32_t)OPTI_CONSOLE_BASE);
    assert(snap.diet_active == 1u);
    assert(snap.free_probe_ok == 1u);
    assert(snap.avail_probe_rc == 0);

    /* Case A: 164 MiB safe budget: upscaler=48 MiB, FG x2=96 MiB (fits: 144 <= 164), FG x3=180 MiB (too big) */
    OptiBudgetDecision dec;
    opti_dmem_evaluate_budget(&snap, &cfg, 48u << 20, 96u << 20, 180u << 20, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_FSR3);
    assert(dec.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(dec.fg_downgraded_x2 == 1u);
    assert(dec.fg_oom_disabled == 0u);
    assert(dec.oom_fallback_triggered == 0u);

    /* PB0 retains scaling if removing it cannot restore x3. */
    opti_dmem_preserve_pbz_fg(&snap, &cfg, 96u << 20, 180u << 20, &dec);
    assert(dec.effective_upscaler == OPTI_UPSCALER_FSR31);
    assert(dec.effective_fg_multiplier == OPTI_FG_MULT_X2);
    opti_dmem_evaluate_budget(&snap, &cfg, 48u << 20, 140u << 20, 200u << 20, &dec);
    assert(dec.effective_fg_mode == OPTI_FG_OFF);
    opti_dmem_preserve_pbz_fg(&snap, &cfg, 140u << 20, 200u << 20, &dec);
    assert(dec.effective_fg_mode == OPTI_FG_FSR3 && dec.effective_fg_multiplier == OPTI_FG_MULT_X2);
    assert(dec.effective_upscaler == OPTI_UPSCALER_OFF && cfg.upscaler == OPTI_UPSCALER_FSR31);
    assert(dec.fg_oom_disabled == 0u && dec.oom_fallback_triggered == 1u);

    /* Case B: FG x2 needs 140 MiB (48+140=188 > 164) -> FG auto-disables first, upscaler stays active */
    opti_dmem_evaluate_budget(&snap, &cfg, 48u << 20, 140u << 20, 200u << 20, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(dec.fg_oom_disabled == 1u);
    assert(dec.oom_fallback_triggered == 0u);

    /* Case C: Both upscaler (300 MiB) and FG (180 MiB) exceed 160 MiB -> both fall back to OFF */
    opti_dmem_evaluate_budget(&snap, &cfg, 300u << 20, 180u << 20, 240u << 20, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(dec.oom_fallback_triggered == 1u);
    assert(dec.fg_oom_disabled == 1u);

    /* Case D: Unavailable free DMEM probe (free_bytes == 0 -> available_dmem returns -1,
     * matching external prism5.elf daemon on PS5 FW 13.60) MUST NOT trip false OOM! */
    mock.free_bytes = 0u;
    opti_dmem_probe(&cfg, 0, &snap);
    assert(snap.console_model == (uint32_t)OPTI_CONSOLE_BASE);
    assert(snap.diet_active == 1u);
    assert(snap.free_probe_ok == 0u);
    assert(snap.avail_probe_rc != 0);
    assert(snap.total_free_bytes == 0u);
    assert(snap.safe_budget_bytes == 0u);

    opti_dmem_evaluate_budget(&snap, &cfg, 136u << 20, 96u << 20, 152u << 20, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_FSR3);
    assert(dec.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    assert(dec.oom_fallback_triggered == 0u);
    assert(dec.fg_oom_disabled == 0u);

    /* Case E: Even when free_probe_ok == 0, PSSR MUST still be refused on Base PS5! */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_PSSR;
    opti_dmem_evaluate_budget(&snap, &cfg, 16u << 20, 0u, 0u, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(dec.oom_fallback_triggered == 1u);

    /* Case F: SCE_KERNEL_ERROR_ENOMEM (0x8002000c) inside a live game means 0 bytes free
     * (known exhausted DMEM), so free_probe_ok MUST be 1 with 0 free bytes & preserved rc! */
    ops.available_dmem = mock_avail_dmem_enomem;
    opti_dmem_set_ops(&ops);
    opti_dmem_probe(&cfg, 0, &snap);
    assert(snap.free_probe_ok == 1u);
    assert((uint32_t)snap.avail_probe_rc == 0x8002000Cu);
    assert(snap.total_free_bytes == 0u);
    assert(snap.largest_free_bytes == 0u);
    assert(snap.safe_budget_bytes == 0u);

    /* Case G: SCE_KERNEL_ERROR_EAGAIN (0x80020023, e.g. PS5 Pro FW 13.60 100%-allocated DMEM)
     * MUST likewise report free_probe_ok == 1 with 0 free bytes & preserved rc! */
    ops.available_dmem = mock_avail_dmem_eagain;
    opti_dmem_set_ops(&ops);
    opti_dmem_probe(&cfg, 0, &snap);
    assert(snap.free_probe_ok == 1u);
    assert((uint32_t)snap.avail_probe_rc == 0x80020023u);
    assert(snap.total_free_bytes == 0u);
    assert(snap.largest_free_bytes == 0u);
    assert(snap.safe_budget_bytes == 0u);

    opti_dmem_set_ops(NULL);
}

static OPTI_TEST_NOINLINE void test_stage6_base_ps5_oom_degradation_ladder_and_recovery(void) {
    /*
     * Base PS5 (~12.15 GiB, -1 GiB diet active, 80 MiB safety floor) progressive OOM
     * degradation ladder:
     *   FG x3 (abundant) -> FG x2 (moderate) -> FG OFF (tight) -> Upscaler OFF (critical)
     *   -> clean automatic recovery back to Upscaler + FG x3 when VRAM headroom returns!
     */
    const uint64_t up_est = UINT64_C(96)  << 20; /* FSR 3.1.6 Ultra / FSR 3.1.6 */
    const uint64_t fg_x2  = UINT64_C(88)  << 20; /* MOTION / FSR3 FG x2 */
    const uint64_t fg_x3  = UINT64_C(148) << 20; /* FSR3 FG x3 */
    MockDmem       mock   = { (int64_t)(UINT64_C(12438) << 20), (size_t)(512u << 20) };
    OptiDmemOps    ops;
    OptiConfig     cfg;
    OptiDmemSnapshot snap;
    OptiBudgetDecision dec;

    memset(&ops, 0, sizeof(ops));
    ops.get_total_dmem = mock_get_total_dmem;
    ops.available_dmem = mock_avail_dmem;
    ops.ctx            = &mock;
    opti_dmem_set_ops(&ops);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

    /* Step 1: Abundant (512 MiB free -> 432 MiB safe) -> Upscaler + FG x3 active */
    opti_dmem_probe(&cfg, 0, &snap);
    assert(snap.console_model == (uint32_t)OPTI_CONSOLE_BASE && snap.diet_active == 1u);
    opti_dmem_evaluate_budget(&snap, &cfg, up_est, fg_x2, fg_x3, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_FSR3);
    assert(dec.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    assert(dec.fg_downgraded_x2 == 0u && dec.fg_oom_disabled == 0u && dec.oom_fallback_triggered == 0u);

    /* Step 2: Moderate pressure (280 MiB free -> 200 MiB safe; 96+148=244 > 200, 96+88=184 <= 200) -> FG x3 -> x2 */
    mock.free_bytes = (size_t)(280u << 20);
    opti_dmem_probe(&cfg, 0, &snap);
    opti_dmem_evaluate_budget(&snap, &cfg, up_est, fg_x2, fg_x3, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_FSR3);
    assert(dec.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(dec.fg_downgraded_x2 == 1u && dec.fg_oom_disabled == 0u && dec.oom_fallback_triggered == 0u);

    /* Step 3: Tight pressure (200 MiB free -> 120 MiB safe; 96 <= 120, 96+88=184 > 120) -> FG -> OFF, upscaler stays */
    mock.free_bytes = (size_t)(200u << 20);
    opti_dmem_probe(&cfg, 0, &snap);
    opti_dmem_evaluate_budget(&snap, &cfg, up_est, fg_x2, fg_x3, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(dec.fg_oom_disabled == 1u && dec.oom_fallback_triggered == 0u);

    /* Step 4: Critical pressure (112 MiB free -> 32 MiB safe; 96 > 32) -> Upscaler -> OFF */
    mock.free_bytes = (size_t)(112u << 20);
    opti_dmem_probe(&cfg, 0, &snap);
    opti_dmem_evaluate_budget(&snap, &cfg, up_est, fg_x2, fg_x3, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(dec.fg_oom_disabled == 1u && dec.oom_fallback_triggered == 1u);

    /* Step 5: Headroom recovers (512 MiB free) -> full Upscaler + FG x3 cleanly restored! */
    mock.free_bytes = (size_t)(512u << 20);
    opti_dmem_probe(&cfg, 0, &snap);
    opti_dmem_evaluate_budget(&snap, &cfg, up_est, fg_x2, fg_x3, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(dec.effective_fg_mode == (uint32_t)OPTI_FG_FSR3);
    assert(dec.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    assert(dec.fg_downgraded_x2 == 0u && dec.fg_oom_disabled == 0u && dec.oom_fallback_triggered == 0u);

    opti_dmem_set_ops(NULL);
}

static OPTI_TEST_NOINLINE void test_non_root_permissions(void) {
    char            dir_path[128];
    char            shm_path[160];
    struct stat     st;
    OptiSharedState *shm;
    const mode_t    old_mask = umask(0077); /* Strict umask simulating root daemon */

    snprintf(dir_path, sizeof(dir_path), "/tmp/prism5_perm_test_%d/sub", (int)getpid());
    assert(opti_core_mkdir_p(dir_path) == 0);
    assert(stat(dir_path, &st) == 0);
    assert((st.st_mode & 0777) == 0777);

    snprintf(shm_path, sizeof(shm_path), "%s/ipc.shm", dir_path);
    shm = opti_core_ipc_open_shared(shm_path, 1);
    assert(shm != NULL);
    assert(stat(shm_path, &st) == 0);
    assert((st.st_mode & 0666) == 0666);

    opti_core_ipc_close_shared(shm);
    (void)unlink(shm_path);
    (void)rmdir(dir_path);
    snprintf(dir_path, sizeof(dir_path), "/tmp/prism5_perm_test_%d", (int)getpid());
    (void)rmdir(dir_path);
    (void)umask(old_mask);
}

/* =========================================================================
 * 2. Rest-Mode Early Warning Monitor & Lock 1/2 False-Alarm Guards
 * ========================================================================= */
typedef struct MockPower {
    uint64_t info_val;
    uint64_t status_val;
    int      fail_open;
} MockPower;

static int mock_open_flag(void *ctx, intptr_t *ef_out, const char *name) {
    MockPower *p = (MockPower *)ctx;
    if (p->fail_open) {
        return -1;
    }
    *ef_out = (strstr(name, "Info") != NULL) ? 1 : 2;
    return 0;
}

static int mock_poll_flag(void *ctx, intptr_t ef, uint64_t bits, unsigned mode, uint64_t *res) {
    MockPower *p = (MockPower *)ctx;
    (void)bits;
    (void)mode;
    *res = (ef == 1) ? p->info_val : p->status_val;
    return 0;
}

static int mock_close_flag(void *ctx, intptr_t ef) {
    (void)ctx;
    (void)ef;
    return 0;
}

static OPTI_TEST_NOINLINE void test_rest_mode_guard(void) {
    MockPower mp = { 1000u, 0u, 0 };
    OptiPowerOps pops = { mock_open_flag, mock_poll_flag, mock_close_flag, &mp };
    OptiRestMonitor mon;
    opti_rest_init(&mon, &pops);

    /* Normal state establishes Lock 1 (seen_ok == 1) */
    uint32_t st = opti_rest_poll(&mon, 0, 1000u, 1);
    assert(st == (uint32_t)OPTI_POWER_RUNNING);
    assert(opti_rest_is_paused(&mon) == 0);
    assert(opti_rest_allow_disk_io(&mon) == 1);

    /* Early warning bit 0x40000 fires -> immediately SUSPENDING & blocks disk I/O */
    mp.status_val = 0x40000u;
    st = opti_rest_poll(&mon, 0, 1100u, 1);
    assert(st == (uint32_t)OPTI_POWER_SUSPENDING);
    assert(opti_rest_is_paused(&mon) == 1);
    assert(opti_rest_allow_disk_io(&mon) == 0);

    /* Game process suspends -> SUSPENDED */
    st = opti_rest_poll(&mon, 1, 1300u, 1);
    assert(st == (uint32_t)OPTI_POWER_SUSPENDED);

    /* Wake from rest mode -> RUNNING */
    mp.status_val = 0u;
    st = opti_rest_poll(&mon, 0, 5000u, 1);
    assert(st == (uint32_t)OPTI_POWER_RUNNING || st == (uint32_t)OPTI_POWER_RESUMING);
    st = opti_rest_poll(&mon, 0, 5100u, 1);
    assert(st == (uint32_t)OPTI_POWER_RUNNING);

    /* Lock 2 false alarm: bit 0x100 stuck for > 3000ms while game is NOT suspended -> auto-masked */
    mp.status_val = 0x100u;
    st = opti_rest_poll(&mon, 0, 6000u, 1);
    assert(st == (uint32_t)OPTI_POWER_SUSPENDING);
    st = opti_rest_poll(&mon, 0, 9500u, 1);
    assert(st == (uint32_t)OPTI_POWER_RESUMING);
    assert((mon.ignored_bits & 0x100u) != 0u);
    assert(mon.false_alarm_count >= 1u);
    st = opti_rest_poll(&mon, 0, 9600u, 1);
    assert(st == (uint32_t)OPTI_POWER_RUNNING);

    opti_rest_close(&mon);

    /* Lock 3 rapid <3s false-alarm flap guard (FW 8.00 flickering status bit without SSTOP) */
    {
        uint32_t flap;
        mp.fail_open  = 0;
        mp.info_val   = 1000u;
        mp.status_val = 0u;
        opti_rest_init(&mon, &pops);
        assert(opti_rest_poll(&mon, 0, 1000u, 1) == (uint32_t)OPTI_POWER_RUNNING);

        for (flap = 0u; flap < 3u; ++flap) {
            const uint64_t t0 = 2000u + (uint64_t)flap * 5000u;
            mp.status_val = 0x200u;
            assert(opti_rest_poll(&mon, 0, t0, 1) == (uint32_t)OPTI_POWER_SUSPENDING);
            mp.status_val = 0u;
            assert(opti_rest_poll(&mon, 0, t0 + 500u, 1) == (uint32_t)OPTI_POWER_RESUMING);
            assert(opti_rest_poll(&mon, 0, t0 + 600u, 1) == (uint32_t)OPTI_POWER_RUNNING);
        }
        /* After 3 rapid flaps without SSTOP, bit 0x200 must be auto-masked! */
        assert((mon.ignored_bits & 0x200u) != 0u);
        assert(mon.false_alarm_count >= 1u);
        mp.status_val = 0x200u;
        assert(opti_rest_poll(&mon, 0, 20000u, 1) == (uint32_t)OPTI_POWER_RUNNING);
        opti_rest_close(&mon);
    }

    /* Fail-open when event flags cannot be opened on untested FW */
    mp.fail_open = 1;
    opti_rest_init(&mon, &pops);
    st = opti_rest_poll(&mon, 0, 1000u, 1);
    assert(st == (uint32_t)OPTI_POWER_UNSUPPORTED);
    assert(opti_rest_is_paused(&mon) == 0);
    opti_rest_close(&mon);
}

/* =========================================================================
 * 3. Clean Game-Close Teardown Lifecycle Machine
 * ========================================================================= */
typedef struct LifecycleCounters {
    int pauses;
    int resumes;
    int teardowns;
    int last_exiting;
} LifecycleCounters;

static void lc_pause(void *u)   { ((LifecycleCounters *)u)->pauses++; }
static void lc_resume(void *u)  { ((LifecycleCounters *)u)->resumes++; }
static void lc_teardown(void *u, int exiting) {
    LifecycleCounters *c = (LifecycleCounters *)u;
    c->teardowns++;
    c->last_exiting = exiting;
}

static OPTI_TEST_NOINLINE void test_lifecycle_teardown(void) {
    LifecycleCounters cnt;
    memset(&cnt, 0, sizeof(cnt));
    OptiLifecycleHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.on_pause_gpu          = lc_pause;
    hooks.on_resume_gpu         = lc_resume;
    hooks.on_drain_and_teardown = lc_teardown;
    hooks.user                  = &cnt;

    OptiLifecycle lc;
    opti_lifecycle_init(&lc, &hooks);
    assert(lc.state == (uint32_t)OPTI_STATE_IDLE);

    assert(opti_lifecycle_begin_attach(&lc, 1234, "PPSA07783", 1000u) == 0);
    assert(lc.state == (uint32_t)OPTI_STATE_ATTACHING);
    opti_lifecycle_mark_active(&lc);
    assert(lc.state == (uint32_t)OPTI_STATE_ACTIVE);

    /* Rest mode pauses GPU cleanly */
    assert(opti_lifecycle_tick(&lc, OPTI_PROC_RUNNING, OPTI_POWER_SUSPENDING, 2000u) == (uint32_t)OPTI_STATE_PAUSED_REST);
    assert(cnt.pauses == 1);

    /* Wake resumes GPU cleanly */
    assert(opti_lifecycle_tick(&lc, OPTI_PROC_RUNNING, OPTI_POWER_RUNNING, 3000u) == (uint32_t)OPTI_STATE_ACTIVE);
    assert(cnt.resumes == 1);

    /* Game exit triggers clean drain & teardown -> IDLE */
    assert(opti_lifecycle_tick(&lc, OPTI_PROC_EXITING, OPTI_POWER_RUNNING, 4000u) == (uint32_t)OPTI_STATE_IDLE);
    assert(cnt.teardowns == 1);
    assert(cnt.last_exiting == 1);

    /* Settle window respected before re-arming */
    assert(opti_lifecycle_can_rearm(&lc, 4050u) == 0);
    assert(opti_lifecycle_can_rearm(&lc, 4000u + lc.settle_delay_ms + 10u) == 1);
}

/* =========================================================================
 * 4. Config INI Persistence & Disk Suppression
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_config_persistence(void) {
    OptiConfig a;
    OptiConfig b;
    opti_config_init_defaults(&a);
    a.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    a.quality_preset         = (uint32_t)OPTI_QUALITY_BALANCED;
    a.fg_mode                = (uint32_t)OPTI_FG_MOTION;
    a.fg_multiplier          = (uint32_t)OPTI_FG_MULT_X2;
    a.rcas_sharpness         = 0.55f;
    a.drs_min_pct            = 55.0f;
    a.drs_max_pct            = 68.0f;
    a.skip_original_upscaler = 1u;
    a.mem_diet_mode          = (uint32_t)OPTI_MEM_DIET_ON;

    char buf[4096];
    int  len = opti_config_serialize_ini(&a, buf, sizeof(buf));
    assert(len > 0);

    opti_config_init_defaults(&b);
    assert(opti_config_parse_ini(buf, (size_t)len, &b) == 0);
    assert(b.upscaler == a.upscaler);
    assert(b.quality_preset == a.quality_preset);
    assert(b.fg_mode == a.fg_mode);
    assert(b.fg_multiplier == a.fg_multiplier);
    assert(b.skip_original_upscaler == 1u);
    assert(b.mem_diet_mode == a.mem_diet_mode);

    /* Save suppressed cleanly when allow_disk_io == 0 (rest mode active!) */
    char tmp_path[] = "/tmp/opti_cfg_test_XXXXXX";
    int  fd         = mkstemp(tmp_path);
    assert(fd >= 0);
    close(fd);
    unlink(tmp_path);

    assert(opti_config_save_file(tmp_path, &a, 0) != 0 || access(tmp_path, F_OK) != 0);
    assert(opti_config_save_file(tmp_path, &a, 1) == 0);
    opti_config_init_defaults(&b);
    assert(opti_config_load_file(tmp_path, &b) == 0);
    assert(b.upscaler == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    unlink(tmp_path);
}

static OPTI_TEST_NOINLINE void test_stage7_split_compare_config_and_ini(void) {
    OptiConfig cfg;
    OptiConfig parsed;
    char       ini[4096];
    int        len;

    /* Default is strictly 0 (OFF) */
    opti_config_init_defaults(&cfg);
    assert(cfg.split_compare_pct == 0u);

    /* Clamping enforces 0..99 */
    cfg.split_compare_pct = 50u;
    opti_config_clamp(&cfg);
    assert(cfg.split_compare_pct == 50u);

    cfg.split_compare_pct = 99u;
    opti_config_clamp(&cfg);
    assert(cfg.split_compare_pct == 99u);

    cfg.split_compare_pct = 150u;
    opti_config_clamp(&cfg);
    assert(cfg.split_compare_pct == 99u);

    cfg.split_compare_pct = 255u;
    opti_config_clamp(&cfg);
    assert(cfg.split_compare_pct == 99u);

    /* INI serialize + parse round-trip under [post] */
    cfg.split_compare_pct = 50u;
    len = opti_config_serialize_ini(&cfg, ini, sizeof(ini));
    assert(len > 0);
    assert(strstr(ini, "split_compare_pct = 50") != NULL);

    opti_config_init_defaults(&parsed);
    assert(opti_config_parse_ini(ini, (size_t)len, &parsed) == 0);
    assert(parsed.split_compare_pct == 50u);

    /* Out-of-range and negative INI values clamp safely to 99 and 0 */
    {
        static const char k_hi[]  = "[post]\nsplit_compare_pct = 250\n";
        static const char k_neg[] = "[post]\nsplit_compare_pct = -15\n";
        opti_config_init_defaults(&parsed);
        assert(opti_config_parse_ini(k_hi, strlen(k_hi), &parsed) == 0);
        assert(parsed.split_compare_pct == 99u);

        opti_config_init_defaults(&parsed);
        parsed.split_compare_pct = 42u;
        assert(opti_config_parse_ini(k_neg, strlen(k_neg), &parsed) == 0);
        assert(parsed.split_compare_pct == 0u);

        /* http_port > 65535 must clamp to 65535, never wrap modulo 65536 (74323 -> 8787) */
        {
            static const char k_port_hi[] = "[webui]\nhttp_port = 74323\n";
            static const char k_port_lo[] = "[webui]\nhttp_port = 80\n";
            opti_config_init_defaults(&parsed);
            assert(opti_config_parse_ini(k_port_hi, strlen(k_port_hi), &parsed) == 0);
            assert(parsed.http_port == 65535u);
            opti_config_init_defaults(&parsed);
            assert(opti_config_parse_ini(k_port_lo, strlen(k_port_lo), &parsed) == 0);
            assert(parsed.http_port == (uint16_t)OPTI_DEFAULT_HTTP_PORT);
        }
    }
}

static OPTI_TEST_NOINLINE void test_wave1_adaptive_dmem_headroom_and_profile_defaults(void) {
    MockDmem           mock = { (int64_t)(UINT64_C(12438) << 20), 0u };
    OptiDmemOps        ops;
    OptiConfig         cfg;
    OptiDmemSnapshot   snap;
    OptiBudgetDecision dec;
    uint64_t           prev_budget = 0u;
    static const uint32_t k_free_mibs[] = { 32u, 48u, 64u, 96u, 160u, 204u, 240u, 319u, 320u, 400u, 480u, 512u, 544u, 1024u };
    size_t             i;

    memset(&ops, 0, sizeof(ops));
    ops.get_total_dmem = mock_get_total_dmem;
    ops.available_dmem = mock_avail_dmem;
    ops.ctx            = &mock;
    opti_dmem_set_ops(&ops);

    opti_config_init_defaults(&cfg);

    /* 1. Monotonic relaxed Base PS5 headroom: <=48 -> 0, <320 -> free-48, >=320 -> max(272, free-256) */
    for (i = 0u; i < sizeof(k_free_mibs) / sizeof(k_free_mibs[0]); ++i) {
        mock.free_bytes = (size_t)((uint64_t)k_free_mibs[i] << 20);
        opti_dmem_probe(&cfg, 0, &snap);
        assert(snap.free_probe_ok == 1u);
        assert(snap.safe_budget_bytes >= prev_budget); /* Strictly monotonic — zero cliff at 320 MiB! */
        prev_budget = snap.safe_budget_bytes;
        if (k_free_mibs[i] <= 48u) {
            assert(snap.safe_budget_bytes == 0u);
        } else if (k_free_mibs[i] == 204u) {
            assert(snap.safe_budget_bytes == (UINT64_C(156) << 20));
        } else if (k_free_mibs[i] == 240u) {
            assert(snap.safe_budget_bytes == (UINT64_C(192) << 20));
        } else if (k_free_mibs[i] == 320u) {
            assert(snap.safe_budget_bytes == (UINT64_C(272) << 20));
        } else if (k_free_mibs[i] == 512u) {
            assert(snap.safe_budget_bytes == (UINT64_C(272) << 20));
        } else if (k_free_mibs[i] == 544u) {
            assert(snap.safe_budget_bytes == (UINT64_C(288) << 20));
        } else if (k_free_mibs[i] == 1024u) {
            assert(snap.safe_budget_bytes == (UINT64_C(768) << 20));
        }
    }

    /* 2. Actionable degradation_reason populated for every downgrade / OOM fallback path */
    mock.free_bytes = (size_t)(240u << 20);
    opti_dmem_probe(&cfg, 0, &snap);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    opti_dmem_evaluate_budget(&snap, &cfg, 48u << 20, 96u << 20, 180u << 20, &dec);
    assert(dec.fg_downgraded_x2 == 1u && strstr(dec.degradation_reason, "3x->2x") != NULL);

    opti_dmem_evaluate_budget(&snap, &cfg, 48u << 20, 140u << 20, 200u << 20, &dec);
    assert(dec.fg_oom_disabled == 1u && strstr(dec.degradation_reason, "FG disabled") != NULL);

    opti_dmem_evaluate_budget(&snap, &cfg, 300u << 20, 180u << 20, 240u << 20, &dec);
    assert(dec.oom_fallback_triggered == 1u && dec.fg_oom_disabled == 1u);
    assert(strstr(dec.degradation_reason, "OOM") != NULL);

    cfg.upscaler = (uint32_t)OPTI_UPSCALER_PSSR;
    opti_dmem_evaluate_budget(&snap, &cfg, 16u << 20, 0u, 0u, &dec);
    assert(dec.effective_upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(strstr(dec.degradation_reason, "PSSR") != NULL);

    opti_dmem_set_ops(NULL);

    /* 3. P0-B profile calibration defaults propagation (non-wildcard applies neg_xy; wildcard no-op) */
    {
        OptiProfile prof;
        memset(&prof, 0, sizeof(prof));
        prof.is_wildcard            = 0u;
        prof.default_jitter_sign    = (uint32_t)OPTI_JITTER_NEG_XY;
        prof.default_depth_inverted = 1u;
        prof.default_mv_scale_x     = 1.0f;
        prof.default_mv_scale_y     = -1.0f;

        opti_config_init_defaults(&cfg);
        assert(cfg.jitter_sign == (uint32_t)OPTI_JITTER_GAME);
        opti_config_apply_profile_defaults(&cfg, &prof);
        assert(cfg.jitter_sign == (uint32_t)OPTI_JITTER_NEG_XY);
        assert(cfg.depth_inverted == 1u);
        assert(cfg.mv_scale_x > 0.99f && cfg.mv_scale_y < -0.99f);

        /* Wildcard profile MUST NOT clobber user config */
        prof.is_wildcard         = 1u;
        prof.default_jitter_sign = (uint32_t)OPTI_JITTER_NEG_X;
        opti_config_apply_profile_defaults(&cfg, &prof);
        assert(cfg.jitter_sign == (uint32_t)OPTI_JITTER_NEG_XY);
    }
}

static OPTI_TEST_NOINLINE void test_title_override_freshness_guard(void) {
    char           dir_path[128];
    char           cfg_path[192];
    char           ov_path[192];
    OptiConfig     cfg_global;
    OptiConfig     cfg_ov;
    OptiConfig     loaded;
    struct utimbuf ut;

    snprintf(dir_path, sizeof(dir_path), "/tmp/prism5_ov_fresh_%d", (int)getpid());
    assert(opti_core_mkdir_p(dir_path) == 0);
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.ini", dir_path);
    snprintf(ov_path,  sizeof(ov_path),  "%s/PPSA23226.override.ini", dir_path);

    {
        FILE *file = fopen(cfg_path, "wb");
        assert(file && fclose(file) == 0);
        opti_config_init_defaults(&loaded);
        loaded.upscaler = OPTI_UPSCALER_OFF;
        assert(opti_config_load_file(cfg_path, &loaded) < 0);
        file = fopen(cfg_path, "wb");
        assert(file && fputs("upscaler = fsr31\n", file) >= 0);
        assert(fseek(file, 16383, SEEK_SET) == 0 && fputc('x', file) != EOF);
        assert(fclose(file) == 0);
        assert(opti_config_load_file(cfg_path, &loaded) < 0);
        assert(loaded.upscaler == OPTI_UPSCALER_OFF);
    }

    /* Older per-title override had FSR4_FULL + NATIVE_AA; newer global config set OFF */
    opti_config_init_defaults(&cfg_ov);
    cfg_ov.reconstruct_1800 = 1u;
    cfg_ov.adaptive_fg = 1u;
    cfg_ov.fsr_int8_optimized = 1u;
    cfg_ov.fg_low_latency = 1u;
    cfg_ov.upscaler       = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg_ov.quality_preset = (uint32_t)OPTI_QUALITY_NATIVE_AA;
    assert(opti_config_save_title_override(dir_path, "PPSA23226", &cfg_ov, 1) == 0);

    opti_config_init_defaults(&cfg_global);
    cfg_global.upscaler       = (uint32_t)OPTI_UPSCALER_OFF;
    cfg_global.quality_preset = (uint32_t)OPTI_QUALITY_QUALITY;
    assert(opti_config_save_file(cfg_path, &cfg_global, 1) == 0);

    ut.actime  = 1700000000;
    ut.modtime = 1700000000;
    assert(utime(ov_path, &ut) == 0);
    ut.actime  = 1700000100;
    ut.modtime = 1700000100;
    assert(utime(cfg_path, &ut) == 0);

    /* Global config.ini is newer -> stale override MUST be skipped (returns 1, upscaler stays OFF)! */
    opti_config_init_defaults(&loaded);
    assert(opti_config_load_file(cfg_path, &loaded) == 0);
    assert(loaded.upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(opti_config_load_title_override_if_newer(dir_path, "PPSA23226", cfg_path, &loaded) == 1);
    assert(loaded.upscaler == (uint32_t)OPTI_UPSCALER_OFF);

    /* When per-title override is newer than global config -> override loads cleanly (returns 0)! */
    ut.actime  = 1700000200;
    ut.modtime = 1700000200;
    assert(utime(ov_path, &ut) == 0);
    assert(opti_config_load_title_override_if_newer(dir_path, "PPSA23226", cfg_path, &loaded) == 0);
    assert(loaded.upscaler == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(loaded.quality_preset == (uint32_t)OPTI_QUALITY_NATIVE_AA);
    assert(loaded.reconstruct_1800 == 1u);
    assert(loaded.adaptive_fg == 1u);
    assert(loaded.fsr_int8_optimized == 1u);
    assert(loaded.fg_low_latency == 1u);
    opti_config_init_defaults(&loaded);
    assert(opti_config_load_file(cfg_path, &loaded) == 0);
    assert(!loaded.fg_low_latency);
    const char legacy[] = "gta_low_latency = 1\n";
    assert(!opti_config_parse_ini(legacy, sizeof(legacy) - 1u, &loaded));
    assert(!loaded.fg_low_latency && opti_config_low_latency(&loaded, OPTI_FG_FSR3, 1));
    assert(!opti_config_low_latency(&loaded, OPTI_FG_FSR3, 0));
    assert(!opti_config_low_latency(&loaded, OPTI_FG_MOTION, 1));

    (void)unlink(ov_path);
    (void)unlink(cfg_path);
    (void)rmdir(dir_path);
}

static void test_log_rotation(void) {
    char path[] = "/tmp/prism5-log-XXXXXX";
    char prev[128];
    int fd = mkstemp(path);
    assert(fd >= 0);
    assert(write(fd, "A", 1) == 1);
    close(fd);
    snprintf(prev, sizeof(prev), "%s.prev", path);
    opti_core_log_init(NULL, path, 0);
    opti_core_log_init(NULL, path, 0);
    FILE *f = fopen(path, "wb");
    assert(f && fclose(f) == 0);
    opti_core_log_init(NULL, path, 0);
    f = fopen(prev, "rb");
    assert(f && fgetc(f) == 'A');
    fclose(f);
    opti_core_log_init(NULL, NULL, 0);
    unlink(path);
    unlink(prev);
}

int main(void) {
    test_log_rotation();
    test_dmem_model_and_oom_cascade();
    test_stage6_base_ps5_oom_degradation_ladder_and_recovery();
    test_non_root_permissions();
    test_rest_mode_guard();
    test_lifecycle_teardown();
    test_config_persistence();
    test_title_override_freshness_guard();
    test_stage7_split_compare_config_and_ini();
    test_wave1_adaptive_dmem_headroom_and_profile_defaults();
    printf("PASS: test_core_stability (Base/Pro diet, OOM fallback, rest-mode Lock 1/2/3, lifecycle, config & override freshness, split-compare, adaptive headroom & profile defaults verified)\n");
    return 0;
}
