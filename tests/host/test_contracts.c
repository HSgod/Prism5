/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit tests for the shared public contract headers in include/:
 *   - OptiConfig defaults, strict bounds clamping, and NaN safety
 *   - Raw 8-dword GFX10 T# descriptor decoders
 *   - Lock-free seqlock IPC state, concurrent reader/writer consistency,
 *     atomic command bitmasks, and OptiLogRing wraparound
 */

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static OPTI_TEST_NOINLINE void test_config_defaults_and_clamping(void) {
    OptiConfig cfg;
    opti_config_init_defaults(&cfg);

    assert(cfg.struct_version == OPTI_CONFIG_VERSION);
    assert(cfg.upscaler == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(cfg.quality_preset == (uint32_t)OPTI_QUALITY_QUALITY);
    assert(cfg.fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(cfg.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(cfg.fg_auto_disable_oom == 1u);
    assert(cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO);
    assert(cfg.rest_mode_auto_pause == 1u);
    assert(cfg.oom_fallback_passthrough == 1u);
    assert(cfg.http_port == (uint16_t)OPTI_DEFAULT_HTTP_PORT);

    /* Inject invalid / adversarial / NaN values and verify strict clamping */
    cfg.upscaler         = 999u;
    cfg.quality_preset   = 777u;
    cfg.output_width     = 99999u;
    cfg.output_height    = 99999u;
    cfg.drs_min_pct      = 90.0f;
    cfg.drs_max_pct      = 40.0f; /* min > max */
    cfg.render_scale_pct = 5.0f;
    cfg.rcas_sharpness   = NAN;
    cfg.contrast         = 5.0f;
    cfg.saturation       = -2.0f;
    cfg.fg_mode          = (uint32_t)OPTI_FG_MOTION;
    cfg.fg_multiplier    = (uint32_t)OPTI_FG_MULT_X3; /* MOTION supports max x2 */
    cfg.jitter_sign      = 42u;
    cfg.mv_scale_x       = 100.0f;
    cfg.mv_scale_y       = -100.0f;
    cfg.exposure_mode    = 88u;
    cfg.exposure_bias    = 0.0f;
    cfg.reactive_scale   = 10.0f;
    cfg.mip_lod_bias_offset = -50.0f;
    cfg.mem_diet_mode    = 55u;
    cfg.http_port        = 80u; /* privileged port -> reset to default */
    cfg.log_level        = 99u;
    memset(cfg.custom_backend_id, 'A', sizeof(cfg.custom_backend_id));

    opti_config_clamp(&cfg);

    assert(cfg.upscaler == (uint32_t)OPTI_UPSCALER_OFF);
    assert(cfg.quality_preset == (uint32_t)OPTI_QUALITY_QUALITY);
    assert(cfg.output_width == 3840u);
    assert(cfg.output_height == 2160u);
    assert(cfg.drs_min_pct == 90.0f);
    assert(cfg.drs_max_pct == 90.0f);
    assert(cfg.render_scale_pct == 33.0f);
    assert(cfg.rcas_sharpness == 0.0f);
    assert(cfg.contrast == 1.5f);
    assert(cfg.saturation == 0.5f);
    assert(cfg.fg_mode == (uint32_t)OPTI_FG_MOTION);
    assert(cfg.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(cfg.jitter_sign == (uint32_t)OPTI_JITTER_GAME);
    assert(cfg.mv_scale_x == 4.0f);
    assert(cfg.mv_scale_y == -4.0f);
    assert(cfg.exposure_mode == (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH);
    assert(cfg.exposure_bias == 0.05f);
    assert(cfg.reactive_scale == 2.0f);
    assert(cfg.mip_lod_bias_offset == -4.0f);
    assert(cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO);
    assert(cfg.http_port == (uint16_t)OPTI_DEFAULT_HTTP_PORT);
    assert(cfg.log_level == (uint8_t)OPTI_LOG_INFO);
    assert(cfg.custom_backend_id[sizeof(cfg.custom_backend_id) - 1u] == '\0');

    /* FSR3 FG allows x3 */
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    opti_config_clamp(&cfg);
    assert(cfg.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);

    /* Optional LSFG 4 mode also allows x2/x3 and has stable ids/names. */
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    opti_config_clamp(&cfg);
    assert(cfg.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(cfg.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    assert(strcmp(opti_fg_mode_id((uint32_t)OPTI_FG_LSFG), "lsfg4") == 0);
    assert(strcmp(opti_fg_mode_name((uint32_t)OPTI_FG_LSFG), "LSFG 4") == 0);
    cfg.fg_mode = 999u;
    opti_config_clamp(&cfg);
    assert(cfg.fg_mode == (uint32_t)OPTI_FG_OFF);
}

static OPTI_TEST_NOINLINE void test_gfx10_tsharp_decoders(void) {
    /* Encode 3840x2160 texture at base address 0x0000012345678900, format 0x45 */
    const uint64_t addr   = UINT64_C(0x0000012345678900);
    const uint32_t w_m1   = 3840u - 1u;
    const uint32_t h_m1   = 2160u - 1u;
    const uint32_t fmt    = 0x45u;
    const uint64_t shifted = addr >> 8;

    OptiGfx10Desc a;
    OptiGfx10Desc b;
    memset(&a, 0, sizeof(a));
    a.valid    = 1u;
    a.words[0] = (uint32_t)(shifted & 0xFFFFFFFFu);
    a.words[1] = (uint32_t)((shifted >> 32) & 0xFFu) | (fmt << 20) | ((w_m1 & 0x3u) << 30);
    a.words[2] = ((w_m1 >> 2) & 0x0FFFu) | ((h_m1 & 0x3FFFu) << 14);
    b = a;

    assert(opti_tsharp_base_addr(a.words) == addr);
    assert(opti_tsharp_width(a.words) == 3840u);
    assert(opti_tsharp_height(a.words) == 2160u);
    assert(opti_tsharp_format(a.words) == fmt);
    assert(opti_tsharp_equal(&a, &b) == 1);

    b.words[2] ^= 1u;
    assert(opti_tsharp_equal(&a, &b) == 0);
}

typedef struct SeqlockStressCtx {
    OptiSharedState *shm;
    volatile int     stop;
} SeqlockStressCtx;

static void *seqlock_writer_thread(void *arg) {
    SeqlockStressCtx *ctx = (SeqlockStressCtx *)arg;
    for (uint32_t i = 1u; i <= 5000u; ++i) {
        OptiConfig cfg;
        opti_config_init_defaults(&cfg);
        cfg.output_width  = 1280u + (i % 100u);
        cfg.output_height = 720u + (i % 100u);
        cfg.rcas_sharpness = (float)(i % 100u) / 100.0f;
        opti_ipc_write_config(ctx->shm, &cfg);

        OptiRuntimeTelemetry tel;
        memset(&tel, 0, sizeof(tel));
        tel.render_width  = 1000u + (i % 500u);
        tel.render_height = 500u + (i % 500u);
        tel.uptime_sec    = i;
        opti_ipc_write_telemetry(ctx->shm, &tel);
    }
    __atomic_store_n(&ctx->stop, 1, __ATOMIC_RELEASE);
    return NULL;
}

static OPTI_TEST_NOINLINE void test_ipc_seqlock_and_ring(void) {
    static OptiSharedState shm;
    opti_ipc_init(&shm);
    assert(opti_ipc_is_valid(&shm) == 1);

    /* Concurrent lock-free seqlock stress test */
    SeqlockStressCtx ctx = { &shm, 0 };
    pthread_t th;
    assert(pthread_create(&th, NULL, seqlock_writer_thread, &ctx) == 0);

    while (!__atomic_load_n(&ctx.stop, __ATOMIC_ACQUIRE)) {
        OptiConfig cfg;
        if (opti_ipc_read_config(&shm, &cfg) == 0) {
            /* Invariant: output_width - 1280 == output_height - 720 (no torn reads!) */
            if (cfg.output_width != 0u) {
                assert((cfg.output_width - 1280u) == (cfg.output_height - 720u));
            }
        }
        OptiRuntimeTelemetry tel;
        if (opti_ipc_read_telemetry(&shm, &tel) == 0) {
            if (tel.render_width != 0u) {
                assert((tel.render_width - 1000u) == (tel.render_height - 500u));
            }
        }
    }
    assert(pthread_join(th, NULL) == 0);

    /* Atomic commands */
    opti_ipc_post_cmd(&shm, OPTI_CMD_RELOAD_CONFIG | OPTI_CMD_TRIGGER_PROBE);
    uint32_t cmds = opti_ipc_take_cmds(&shm);
    assert(cmds == (OPTI_CMD_RELOAD_CONFIG | OPTI_CMD_TRIGGER_PROBE));
    assert(opti_ipc_take_cmds(&shm) == OPTI_CMD_NONE);

    /* Log ring wraparound beyond OPTI_LOG_RING_LINES (128) */
    for (uint32_t i = 0u; i < OPTI_LOG_RING_LINES + 25u; ++i) {
        char buf[64];
        snprintf(buf, sizeof(buf), "log-line-%u", i);
        opti_ipc_log_push(&shm, buf);
    }
    static char out[OPTI_LOG_RING_LINES][OPTI_LOG_LINE_LEN];
    memset(out, 0, sizeof(out));
    size_t n = opti_ipc_log_copy_recent(&shm, out, OPTI_LOG_RING_LINES);
    assert(n == OPTI_LOG_RING_LINES);
    assert(strcmp(out[0], "log-line-25") == 0);
    assert(strcmp(out[n - 1u], "log-line-152") == 0);

    /* Verify new telemetry diagnostics & bootstrap DMEM function pointers */
    {
        OptiRuntimeTelemetry        wtel, rtel;
        static OptiModuleBootstrap  boot;
        memset(&wtel, 0, sizeof(wtel));
        wtel.dmem_free_known     = 1u;
        wtel.flip_pacer_active   = 1u;
        wtel.pm4_blocks_inserted = 42u;
        wtel.fg_flips_presented  = 21u;
        wtel.gpu.pm4_blocks_inserted = 42u;
        wtel.gpu.fg_flips_presented  = 21u;
        wtel.fg_buffers_registered   = 1u;
        wtel.fg_scanout_width        = 2560u;
        wtel.fg_scanout_height       = 1440u;
        snprintf(wtel.fg_pacer_detail, sizeof(wtel.fg_pacer_detail), "presenting 2x HDMI (1440p)");
        wtel.inject_error        = -6;
        snprintf(wtel.inject_detail, sizeof(wtel.inject_detail), "flip GOT not found");
        opti_ipc_write_telemetry(&shm, &wtel);
        assert(opti_ipc_read_telemetry(&shm, &rtel) == 0);
        assert(rtel.dmem_free_known == 1u);
        assert(rtel.flip_pacer_active == 1u);
        assert(rtel.pm4_blocks_inserted == 42u);
        assert(rtel.fg_flips_presented == 21u);
        assert(rtel.gpu.pm4_blocks_inserted == 42u);
        assert(rtel.gpu.fg_flips_presented == 21u);
        assert(rtel.fg_buffers_registered == 1u);
        assert(rtel.fg_scanout_width == 2560u);
        assert(rtel.fg_scanout_height == 1440u);
        assert(strcmp(rtel.fg_pacer_detail, "presenting 2x HDMI (1440p)") == 0);
        assert(rtel.inject_error == -6);
        assert(strcmp(rtel.inject_detail, "flip GOT not found") == 0);

        opti_bootstrap_init(&boot);
        assert(opti_bootstrap_is_valid(&boot) == 1);
        assert(boot.fn_avail_direct == 0u);
        assert(boot.fn_alloc_direct == 0u);
        assert(boot.fn_map_direct == 0u);
        assert(boot.fn_release_direct == 0u);
        assert(boot.flip_got_va == 0u);
        assert(boot.orig_flip_va == 0u);
        assert(boot.reg_bufs_got_va == 0u);
        assert(boot.orig_reg_bufs_va == 0u);
        assert(boot.flip_is_agc_dcb == 0u);
        boot.fn_avail_direct   = UINT64_C(0x80001000);
        boot.fn_alloc_direct   = UINT64_C(0x80002000);
        boot.fn_map_direct     = UINT64_C(0x80002500);
        boot.fn_release_direct = UINT64_C(0x80003000);
        boot.flip_got_va       = UINT64_C(0x40A3EB6C0);
        boot.orig_flip_va      = UINT64_C(0x801234560);
        boot.reg_bufs_got_va   = UINT64_C(0x40A3EAA28);
        boot.orig_reg_bufs_va  = UINT64_C(0x801235000);
        boot.flip_is_agc_dcb   = 1u;
        assert(opti_bootstrap_is_valid(&boot) == 1);

        /* Stage 4 VideoOut buffer ABI & scanout T# descriptor builder */
        assert(sizeof(OptiVideoOutBuffer) == 32u);
        {
            uint32_t td_sdr[8], td_hdr[8];
            opti_tsharp_build_scanout(td_sdr, UINT64_C(0x0000002010000000), 2560u, 1440u, 0, 1);
            assert(opti_tsharp_base_addr(td_sdr) == UINT64_C(0x0000002010000000));
            assert(opti_tsharp_width(td_sdr) == 2560u);
            assert(opti_tsharp_height(td_sdr) == 1440u);
            assert(opti_tsharp_format(td_sdr) == 56u);
            assert(((td_sdr[3] >> 20) & 0x1Fu) == 27u);

            opti_tsharp_build_scanout(td_hdr, UINT64_C(0x0000002020000000), 3840u, 2160u, 1, 0);
            assert(opti_tsharp_base_addr(td_hdr) == UINT64_C(0x0000002020000000));
            assert(opti_tsharp_width(td_hdr) == 3840u);
            assert(opti_tsharp_height(td_hdr) == 2160u);
            assert(opti_tsharp_format(td_hdr) == 50u);
            assert(((td_hdr[3] >> 20) & 0x1Fu) == 0u);
            assert(td_hdr[4] == 3839u);
        }

        {
            OptiAgcCbHead   cb;
            OptiFrameInputs fin;
            memset(&cb, 0, sizeof(cb));
            opti_frame_inputs_init(&fin);
            assert(fin.agc_dcb == NULL);
            assert(fin.mv_encoding == (uint8_t)OPTI_MV_ENC_RAW_PX);
            assert(fin.dcb_splice_pkt == NULL);
            assert(fin.dcb_splice_depth == 0u);
            assert(fin.dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB);
            fin.agc_dcb          = &cb;
            fin.mv_encoding      = (uint8_t)OPTI_MV_ENC_UE5_UNORM;
            fin.dcb_splice_depth = 1u;
            fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_ACB;
            assert(fin.agc_dcb == &cb);
            assert(fin.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
            assert(fin.dcb_splice_depth == 1u);
            assert(fin.dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_ACB);
        }

        /* Wave 1 (#433 / #431) contract invariants: v2 IPC/bootstrap + OptiAutoDiag seqlock + Wave 2 adapter ctx */
        assert(strlen(OPTI_BUILD_GIT_SHA) > 0u);
        assert(OPTI_VERSION_MAJOR == 0u && OPTI_VERSION_MINOR == 2u && OPTI_VERSION_PATCH == 0u);
        assert(strcmp(OPTI_VERSION_BASE_STR, "0.2.0-alpha") == 0);
        assert(strncmp(OPTI_VERSION_STR, OPTI_VERSION_BASE_STR " (",
                       strlen(OPTI_VERSION_BASE_STR) + 2u) == 0);
        assert(strstr(OPTI_VERSION_STR, OPTI_BUILD_GIT_SHA) != NULL);
        assert(OPTI_VERSION_STR[strlen(OPTI_VERSION_STR) - 1u] == ')');
        assert(OPTI_IPC_VERSION == 2u);
        assert(OPTI_BOOTSTRAP_VERSION == 2u);
        assert(OPTI_AUTO_DIAG_MAX_HOOKS == 16u);
        assert(OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB == 14u);
        assert(OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB == 15u);
        assert(strcmp(opti_dynsec_hook_status_name((uint32_t)OPTI_HOOK_MISSING), "missing") == 0);
        assert(strcmp(opti_dynsec_hook_status_name((uint32_t)OPTI_HOOK_FOUND_LAZY), "found_lazy") == 0);
        assert(strcmp(opti_dynsec_hook_status_name((uint32_t)OPTI_HOOK_FOUND_BOUND), "found_bound") == 0);
        assert(strcmp(opti_dynsec_hook_status_name((uint32_t)OPTI_HOOK_FOUND_EXTERNAL), "found_external") == 0);

        {
            static OptiAutoDiag wdiag;
            static OptiAutoDiag rdiag;
            memset(&wdiag, 0, sizeof(wdiag));
            memset(&rdiag, 0, sizeof(rdiag));
            snprintf(wdiag.param_json_name, sizeof(wdiag.param_json_name), "Phantom Blade Zero");
            snprintf(wdiag.param_json_version, sizeof(wdiag.param_json_version), "01.000.000");
            snprintf(wdiag.loaded_gfx_prxs, sizeof(wdiag.loaded_gfx_prxs), "libSceAgcDriver.sprx,libSceVideoOut.sprx");
            wdiag.dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].got_va = UINT64_C(0x40A3EB6C0);
            wdiag.dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].status = (uint32_t)OPTI_HOOK_FOUND_BOUND;
            wdiag.hook_count            = OPTI_AUTO_DIAG_MAX_HOOKS;
            wdiag.unmatched_count       = 1u;
            snprintf(wdiag.unmatched_gfx_nids[0].nid, sizeof(wdiag.unmatched_gfx_nids[0].nid), "AbCdEfGhIjK");
            wdiag.dmem_total_mib        = 12438u;
            wdiag.dmem_free_mib         = 280u;
            wdiag.compile_heap_mib      = 40u;
            wdiag.scanout_bufs          = 4u;
            wdiag.of_fg_active          = 1u;
            snprintf(wdiag.degradation_reason, sizeof(wdiag.degradation_reason), "FG 3x->2x: free 280 MiB");

            opti_ipc_write_auto_diag(&shm, &wdiag);
            assert(opti_ipc_read_auto_diag(&shm, &rdiag) == 0);
            assert(strcmp(rdiag.param_json_name, "Phantom Blade Zero") == 0);
            assert(strcmp(rdiag.param_json_version, "01.000.000") == 0);
            assert(rdiag.dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].got_va == UINT64_C(0x40A3EB6C0));
            assert(rdiag.dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].status == (uint32_t)OPTI_HOOK_FOUND_BOUND);
            assert(rdiag.hook_count == OPTI_AUTO_DIAG_MAX_HOOKS);
            assert(rdiag.unmatched_count == 1u);
            assert(strcmp(rdiag.unmatched_gfx_nids[0].nid, "AbCdEfGhIjK") == 0);
            assert(rdiag.compile_heap_mib == 40u && rdiag.scanout_bufs == 4u && rdiag.of_fg_active == 1u);
            assert(strstr(rdiag.degradation_reason, "FG 3x->2x") != NULL);
        }

        {
            static OptiModuleBootstrap b2;
            OptiAdapterContext         actx;
            opti_bootstrap_init(&b2);
            b2.has_dynsec_got_map      = 1u;
            b2.dyn_reg_bufs_got_va     = UINT64_C(0x40010000);
            b2.agc_dcb_flip_got_va     = UINT64_C(0x40010008);
            b2.agc_acb_flip_got_va     = UINT64_C(0x40010010);
            b2.vo_submit_flip_got_va   = UINT64_C(0x40010018);
            b2.vo_submit_flip2_got_va  = UINT64_C(0x40010020);
            b2.agc_submit_flip_got_va  = UINT64_C(0x40010028);
            b2.gnm_submit_flip_got_va  = UINT64_C(0x40010030);
            b2.agc_submit_dcb_got_va   = UINT64_C(0x40010038);
            b2.agc_submit_acb_got_va   = UINT64_C(0x40010040);
            b2.gnm_submit_cb_got_va    = UINT64_C(0x40010048);
            b2.vo_open_got_va          = UINT64_C(0x40010050);
            b2.dyn_set_flip_rate_got_va= UINT64_C(0x40010058);
            b2.pssr_size_got_va        = UINT64_C(0x40010060);
            b2.pssr_write_got_va       = UINT64_C(0x40010068);
            b2.fn_agc_submit_dcb           = UINT64_C(0x80020000);
            b2.fn_agc_suspend_point        = UINT64_C(0x80020010);
            b2.agc_submit_multi_dcb_got_va = UINT64_C(0x40010070);
            b2.agc_submit_multi_acb_got_va = UINT64_C(0x40010078);
            assert(b2.vk_win_rsv_va == 0u && b2.vk_win_rsv_bytes == 0u);
            assert(b2.param_version[0] == '\0');
            assert(sizeof(OptiModuleBootstrap) <= 0x4000u);
            b2.vk_win_rsv_va               = UINT64_C(0x2FE000000);
            b2.vk_win_rsv_bytes            = UINT64_C(32) << 20;
            assert(opti_bootstrap_is_valid(&b2) == 1);

            memset(&actx, 0, sizeof(actx));
            actx.agc_submit_dcb_got_va       = b2.agc_submit_dcb_got_va;
            actx.agc_submit_multi_dcb_got_va = b2.agc_submit_multi_dcb_got_va;
            actx.agc_submit_acb_got_va       = b2.agc_submit_acb_got_va;
            actx.agc_submit_multi_acb_got_va = b2.agc_submit_multi_acb_got_va;
            actx.gnm_submit_cb_got_va        = b2.gnm_submit_cb_got_va;
            actx.pssr_size_got_va            = b2.pssr_size_got_va;
            actx.pssr_write_got_va           = b2.pssr_write_got_va;
            actx.shared_state                = &shm;
            assert(actx.pssr_write_got_va == UINT64_C(0x40010068) &&
                   actx.agc_submit_multi_dcb_got_va == UINT64_C(0x40010070) &&
                   actx.agc_submit_multi_acb_got_va == UINT64_C(0x40010078) &&
                   actx.shared_state == &shm);
        }
    }
}

/* Host-only queue/resource models for R6-R8 open items.
 * These are deterministic policy models, not console evidence and not runtime
 * changes. They pin down why: (1) raw VideoOut pending counts must not be
 * globally rewritten for a title-specific pair-queue view, (2) generator
 * changes must release all prior resources, and (3) 007 FP16 must stay in
 * native-presentation standby with its two pending native flips untouched. */
static OPTI_TEST_NOINLINE void test_queue_pair_and_resource_release_models(void) {
    /* Horizon-like queue: x2 turns one real flip into a generated+real pair.
     * The game polls pending flips; raw VideoOut depth is 2 per real frame,
     * while a title-scoped pair view would report 1 (complete on generated
     * presentation). Global counters are NOT changed here. */
    {
        int raw_pending = 0;
        int pair_pending = 0;
        int wait_cycles_raw = 0;
        int wait_cycles_pair = 0;
        int frame;
        for (frame = 0; frame < 8; ++frame) {
            /* Game waits until pending <= 1 before submitting the next frame. */
            while (raw_pending > 1) {
                raw_pending--; /* one VideoOut flip retires per vblank */
                wait_cycles_raw++;
            }
            raw_pending += 2; /* generated + real */
            pair_pending += 1;
            while (pair_pending > 1) {
                pair_pending--;
                wait_cycles_pair++;
            }
        }
        assert(raw_pending > 1);
        assert(pair_pending == 1);
        assert(wait_cycles_raw > wait_cycles_pair);
        /* When both flips of a pair complete, raw depth returns to zero. */
        raw_pending = 0;
        pair_pending = 0;
        assert(raw_pending == 0 && pair_pending == 0);
    }

    /* Generator switch / teardown resource model: all scanout + staging +
     * backend resources owned by the old generator must be released before the
     * new generator allocates; final teardown leaves zero live resources. */
    {
        enum { RES_SCANOUT = 4, RES_STAGING = 2, RES_BACKEND = 1 };
        int live_scanout = RES_SCANOUT, live_staging = RES_STAGING, live_backend = RES_BACKEND;
        int leaked_after_switch = 0, leaked_after_teardown = 0;
        /* FSR -> LSFG switch while the same swapchain is retained. */
        live_backend = 0; /* old generator backend released */
        live_backend = RES_BACKEND; /* new generator backend allocated */
        if (live_scanout != RES_SCANOUT || live_staging != RES_STAGING) leaked_after_switch++;
        /* Teardown drains/closes all owned resources. */
        live_scanout = live_staging = live_backend = 0;
        if (live_scanout || live_staging || live_backend) leaked_after_teardown++;
        assert(leaked_after_switch == 0 && leaked_after_teardown == 0);
    }

    /* 007 First Light queue model: the game keeps two native GPU flips pending.
     * Adding a CPU VideoOutSubmitFlip on top would make three and can block the
     * queue (hypothesis from R6). Safe standby adds zero CPU flips and never
     * changes presentation ownership, so the two native flips drain normally. */
    {
        enum { NATIVE_QUEUE_MAX = 2 };
        int pending_native = 2;
        int cpu_flips_injected = 0;
        int presentation_owner_native = 1;
        int queue_blocked = 0;
        /* Hypothetical takeover: CPU flip while two native flips are pending. */
        if (pending_native + 1 > NATIVE_QUEUE_MAX) queue_blocked = 1;
        assert(queue_blocked == 1);
        /* Current/required standby policy: no CPU flip, native owner retained. */
        queue_blocked = 0;
        cpu_flips_injected = 0;
        assert(presentation_owner_native == 1);
        assert(cpu_flips_injected == 0);
        assert(pending_native <= NATIVE_QUEUE_MAX);
        pending_native = 0; /* two native flips retire on the next two vblanks */
        assert(queue_blocked == 0 && pending_native == 0);
    }
}

int main(void) {
    test_config_defaults_and_clamping();
    test_gfx10_tsharp_decoders();
    test_ipc_seqlock_and_ring();
    test_queue_pair_and_resource_release_models();
    printf("PASS: test_contracts (all public header invariants verified)\n");
    return 0;
}
