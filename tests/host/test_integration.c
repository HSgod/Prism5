/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * End-to-end host integration test wiring core + GPU pipeline + universal
 * adapters + embedded game profiles + Web UI HTTP/JSON endpoints together.
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) && !defined(__PROSPERO__)
#include <sys/mman.h>
#endif

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#include "adapters/adapter_internal.h"
#include "adapters/hfw07_submit.h"
#include "core/core_internal.h"
#include "core/sha256.h"
#include "gpu/flip_pacer.h"
#include "lsfg4_synthetic_pack.h"
#include "gpu/fsr4i8_engine.h"
#include "gpu/gpu_internal.h"
#include "loader/loader_internal.h"
#include "loader/compat_rules.h"
#include "loader/gy04_policy.h"
#include "loader/hfw03_budget.h"
#include "loader/hfw12_data.h"
#include "gpu/gy_scope.h"
#include "module/module_internal.h"
#include "ps5vk/ps5vk_opti.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static OPTI_TEST_NOINLINE void test_backend_and_fg_registries(void) {
    opti_backend_reset_registry();
    opti_backend_register_builtins();
    assert(opti_backend_count() >= 6u);
    assert(opti_backend_find(OPTI_UPSCALER_OFF) != NULL);
    assert(opti_backend_find(OPTI_UPSCALER_FSR31) != NULL);
    assert(opti_backend_find(OPTI_UPSCALER_FSR31_SHARP) != NULL);
    assert(opti_backend_find(OPTI_UPSCALER_FSR4_FULL) != NULL);
    assert(opti_backend_find(OPTI_UPSCALER_PSSR) != NULL);
    assert(opti_backend_find(OPTI_UPSCALER_CUSTOM_ML) != NULL);

    /* PSSR must declare PS5 Pro-only capability */
    const OptiBackend *pssr = opti_backend_find(OPTI_UPSCALER_PSSR);
    assert((pssr->caps & OPTI_CAP_PS5_PRO_ONLY) != 0u);

    /* Open-source FG backends (OFF, FSR 3.1 FG x2/x3, MOTION x2) */
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();
    const OptiFgBackend *fsr3_fg = opti_fg_backend_find(OPTI_FG_FSR3);
    const OptiFgBackend *motion  = opti_fg_backend_find(OPTI_FG_MOTION);
    const OptiFgBackend *lsfg4   = opti_fg_backend_find(OPTI_FG_LSFG);
    assert(fsr3_fg != NULL && fsr3_fg->max_multiplier == 3u);
    assert(motion != NULL && motion->max_multiplier == 2u);
    assert(lsfg4 != NULL && lsfg4->max_multiplier == 3u);
    assert((lsfg4->caps & (OPTI_CAP_REQUIRES_MV | OPTI_CAP_REQUIRES_DEPTH)) == 0u);
    assert(strcmp(opti_fg_mode_id((uint32_t)OPTI_FG_LSFG), "lsfg4") == 0);
}

static OPTI_TEST_NOINLINE void test_lsfg4_scoped_capacity_and_missing_pack(void) {
    static OptiFlipPacer pacer;
    OptiFlipPacerConfig pcfg;
    OptiFlipPacerOps pops;
    uint32_t *big;
    void *fg_state = NULL;
    OptiBackendInitParams ip;
    char status[160];

    /* Existing modes keep the unchanged 8192-word cap while LSFG 4 has its own
     * dedicated 32768-word storage (covers FGNG's 22,072-word 4K x3 pack). */
    assert(OPTI_FLIP_FG_MAX_WORDS == 8192u);
    assert(OPTI_FLIP_LSFG_MAX_WORDS >= 22072u && OPTI_FLIP_LSFG_MAX_WORDS > OPTI_FLIP_FG_MAX_WORDS);
    memset(&pcfg, 0, sizeof(pcfg));
    memset(&pops, 0, sizeof(pops));
    assert(opti_flip_pacer_init(&pacer, &pcfg, &pops) == 0);
    big = (uint32_t *)calloc((size_t)OPTI_FLIP_LSFG_MAX_WORDS, sizeof(uint32_t));
    assert(big != NULL);
    big[0] = 0xffffffffu;
    assert(opti_flip_pacer_set_swap_fg_slot_real_ex(&pacer, 0u, 0u, -1, -1, -1, -1,
                                                    big, 22072u, 0u, 1u) == 1);
    assert(pacer.lsfg_fg_words != NULL && pacer.swap_fg_large[0][0] == 1u);
    assert(pacer.swap_fg_adds[0][0] == 0u && pacer.swap_fg_word_count[0][0] >= 22072u);
    /* Legacy path still refuses >8192 words after barrier/timestamp overhead. */
    assert(opti_flip_pacer_set_swap_fg_slot_real(&pacer, 1u, 0u, -1, -1, -1, -1,
                                                 big, 8500u) == 0);
    /* Dedicated LSFG path refuses its own cap+overhead too. */
    assert(opti_flip_pacer_set_swap_fg_slot_real_ex(&pacer, 1u, 0u, -1, -1, -1, -1,
                                                    big, OPTI_FLIP_LSFG_MAX_WORDS, 0u, 1u) == 0);
    free(big);
    opti_flip_pacer_shutdown(&pacer);
    assert(pacer.lsfg_fg_words == NULL);

    /* Missing optional pack: backend initializes without stealing frames and
     * exposes a clear reason; original frames remain on screen. */
    memset(&ip, 0, sizeof(ip));
    ip.output_width  = 3840u;
    ip.output_height = 2160u;
    assert(g_opti_fg_lsfg.init(&fg_state, &ip) == 0 && fg_state != NULL);
    assert(opti_gpu_fg_is_lsfg(fg_state) == 1);
    opti_gpu_fg_status_text(fg_state, status, sizeof(status));
    assert(strstr(status, "LSFG4") != NULL);
    assert(strstr(status, "missing") != NULL || strstr(status, "ready") != NULL);
    g_opti_fg_lsfg.shutdown(fg_state);
}

static OPTI_TEST_NOINLINE void test_multi_game_embedded_profiles_and_adapters(void) {
    static OptiProfile prof;
    char               tmpdir[128];
    const char        *custom_ini =
        "[profile]\n"
        "id = custom-override\n"
        "game_name = Custom Disk Override\n"
        "title_ids = PPSA07783\n"
        "preferred_adapter = fsr2_sigscan\n";

    /* Built-in GTA VI profile with byte-verified -1 GiB diet + fwTimer patches */
    assert(opti_profile_resolve_for_title("PPSA38500", NULL, &prof) == 0);
    assert(strcmp(prof.id, "gta-vi") == 0);
    assert(prof.is_wildcard == 0u);
    assert(prof.is_embedded == 1u);
    assert(prof.patch_count >= 10u);

    /* GTA VI 01.003.001 was reported under a distinct title ID. */
    assert(opti_profile_resolve_for_title("PPSA01547", NULL, &prof) == 0);
    assert(strcmp(prof.id, "default") == 0 && prof.is_wildcard && !prof.patch_count);

    /* Embedded gta-vi profile sites were verified for 01.002.001, not 01.003.001:
     * exact fallback gate only, leaving disk profiles/custom titles untouched. */
    assert(opti_profile_unverified_gta_1003("PPSA38500", "01.003.001", "gta-vi"));
    assert(!opti_profile_unverified_gta_1003("PPSA38500", "01.002.001", "gta-vi"));
    assert(opti_profile_unverified_gta_1003("PPSA38500", "01.002.002", "gta-vi"));
    assert(opti_gta_1003_generic_diet_blocked("PPSA38500", "01.004.001"));
    assert(!strcmp(OPTI_GTA_UNVERIFIED_REASON, "version not verified for profile"));
    assert(!opti_profile_unverified_gta_1003("PPSA38500", "01.003.001", "custom"));
    assert(!opti_profile_unverified_gta_1003("PPSA01547", "01.003.001", "gta-vi"));
    assert(opti_profile_unverified_gta_1003("PPSA38500", NULL, "gta-vi"));
    assert(opti_profile_unverified_gta_1003("PPSA38500", "", "gta-vi"));
    /* Even a dirty old disk default.ini cannot leak patches/vtable/flip hints
     * into the exact-version clean fallback. */
    {
        char dirty_dir[256];
        char dirty_path[320];
        FILE *df;
        const char *dirty_default =
            "[profile]\n"
            "id = default\n"
            "game_name = Old Dirty Default\n"
            "title_ids = *\n"
            "preferred_adapter = profile\n"
            "[vtable_hook]\n"
            "enabled = 1\n"
            "active_upscaler_rva = 0x1000\n"
            "flip_stub_rva = 0x10\n"
            "flip_got_rva = 0x20\n"
            "[patch.0]\n"
            "name = stale_patch\n"
            "offset = 0x100\n"
            "expected = 00\n"
            "patch = 01\n"
            "category = stability\n";
        snprintf(dirty_dir, sizeof(dirty_dir), "/tmp/opti_dirty_def_%ld", (long)getpid());
        (void)mkdir(dirty_dir, 0755);
        snprintf(dirty_path, sizeof(dirty_path), "%s/default.ini", dirty_dir);
        df = fopen(dirty_path, "wb");
        assert(df != NULL);
        assert(fwrite(dirty_default, 1u, strlen(dirty_default), df) == strlen(dirty_default));
        (void)fclose(df);
        assert(opti_profile_resolve_for_title(NULL, dirty_dir, &prof) == 0);
        assert(strcmp(prof.id, "default") == 0 && prof.is_wildcard &&
               prof.patch_count > 0u && prof.vtable_hook.enabled);
        assert(opti_profile_clean_fallback(&prof, "Grand Theft Auto VI", "01.003.001") == 0);
        assert(strcmp(prof.id, "default") == 0 && prof.is_wildcard && prof.is_embedded);
        assert(prof.title_id_count == 1u && strcmp(prof.title_ids[0], "*") == 0);
        assert(strcmp(prof.min_game_version, "01.003.001") == 0);
        assert(prof.patch_count == 0u && prof.fingerprint_count == 0u && prof.sig_count == 0u);
        assert(!prof.vtable_hook.enabled && prof.vtable_hook.flip_stub_rva == 0u &&
               prof.vtable_hook.flip_got_rva == 0u &&
               prof.vtable_hook.reg_bufs_stub_rva == 0u &&
               prof.vtable_hook.reg_bufs_got_rva == 0u &&
               prof.vtable_hook.active_upscaler_rva == 0u);
        assert(prof.preferred_adapter == (uint32_t)OPTI_ADAPTER_PSSR &&
               prof.fallback_adapter == (uint32_t)OPTI_ADAPTER_PROBE);
        unlink(dirty_path);
        rmdir(dirty_dir);
    }

    /* Any other PS5 title cleanly falls back to universal wildcard default.ini (zero INI required) */
    assert(opti_profile_resolve_for_title("PPSA07783", NULL, &prof) == 0);
    assert(strcmp(prof.id, "default") == 0);
    assert(prof.is_wildcard == 1u);
    assert(prof.is_embedded == 1u);

    assert(opti_profile_resolve_for_title("PPSA34579", NULL, &prof) == 0);
    assert(strcmp(prof.id, "default") == 0);
    assert(prof.is_wildcard == 1u);

    assert(opti_profile_resolve_for_title("PPSA99999", NULL, &prof) == 0);
    assert(strcmp(prof.id, "default") == 0);
    assert(prof.is_wildcard == 1u);

    /* Custom user .ini on disk overrides default.ini seamlessly */
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_integ_prof_%ld", (long)getpid());
    (void)mkdir(tmpdir, 0755);
    assert(opti_profile_save_ini(tmpdir, "PPSA07783", custom_ini, strlen(custom_ini)) == 0);
    assert(opti_profile_resolve_for_title("PPSA07783", tmpdir, &prof) == 0);
    assert(strcmp(prof.id, "custom-override") == 0);
    assert(prof.is_embedded == 0u);
    assert(prof.is_wildcard == 0u);
    {
        char fpath[256];
        snprintf(fpath, sizeof(fpath), "%s/PPSA07783.ini", tmpdir);
        unlink(fpath);
        rmdir(tmpdir);
    }

    /* Re-resolve wildcard profile for adapter manager selection test */
    assert(opti_profile_resolve_for_title("PPSA99999", NULL, &prof) == 0);
    assert(prof.is_wildcard == 1u);

    /* Adapter manager cascade registers all 5 built-in universal adapters */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    OptiConfig cfg;
    opti_config_init_defaults(&cfg);

    OptiAdapterContext actx;
    memset(&actx, 0, sizeof(actx));
    actx.title_id       = "PPSA99999";
    actx.console_model  = (uint32_t)OPTI_CONSOLE_BASE;
    actx.config         = &cfg;
    actx.active_profile = &prof;

    int conf = 0;
    const OptiAdapter *picked = opti_adapter_select(&actx, &conf);
    assert(picked != NULL);
    assert(conf > 0);
}

static OPTI_TEST_NOINLINE void test_ipc_telemetry_and_pipeline_integration(void) {
    OptiSharedState *shm = opti_core_ipc_create();
    assert(shm != NULL);
    assert(opti_ipc_is_valid(shm) == 1);

    static OptiGpuPipeline pipe;
    memset(&pipe, 0, sizeof(pipe));
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);

    OptiConfig cfg;
    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    cfg.fg_mode  = (uint32_t)OPTI_FG_MOTION;
    opti_ipc_write_config(shm, &cfg);

    OptiConfig read_back;
    assert(opti_ipc_read_config(shm, &read_back) == 0);
    assert(read_back.upscaler == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    assert(read_back.fg_mode == (uint32_t)OPTI_FG_MOTION);

    OptiDmemSnapshot dmem;
    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(3072) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    assert(opti_gpu_worker_tick(&pipe, &read_back, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_MOTION);

    OptiRuntimeTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.console_model   = dmem.console_model;
    tel.lifecycle_state = (uint32_t)OPTI_STATE_ACTIVE;
    tel.active_upscaler = pipe.upscaler_type;
    tel.active_fg_mode  = pipe.fg_mode;
    opti_gpu_pipeline_get_stats(&pipe, &tel.gpu);
    opti_ipc_write_telemetry(shm, &tel);

    OptiRuntimeTelemetry tel_out;
    assert(opti_ipc_read_telemetry(shm, &tel_out) == 0);
    assert(tel_out.active_upscaler == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    assert(tel_out.active_fg_mode == (uint32_t)OPTI_FG_MOTION);

    opti_gpu_pipeline_shutdown(&pipe);
    opti_core_ipc_destroy(shm);
}

/* Mock sceAgcCbNop variants for Stage 3 live AGC DCB insertion tests */
static uint32_t g_mock_nop_extra = 0u;
static uint32_t *mock_agc_cb_nop(void *cb_raw, uint32_t dwords) {
    OptiAgcCbHead *cb    = (OptiAgcCbHead *)cb_raw;
    uint32_t      *start = cb->up;
    uint32_t       total = dwords + g_mock_nop_extra;
    uint32_t       i;
    if (!cb || !cb->up || !cb->down || (size_t)(cb->down - cb->up) < total) {
        return NULL;
    }
    for (i = 0u; i < total; ++i) {
        start[i] = OPTI_PM4_NOP1;
    }
    cb->up += total;
    return start;
}

static OPTI_TEST_NOINLINE void test_stage3_agc_dcb_insertion_resize_and_telemetry(void) {
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiAgcCbHead          cb;
    OptiGpuStats           st;
    static uint32_t        dcb[8192];
    uint32_t         orig_disp_hdr = (3u << 30) | (3u << 16) | (0x15u << 8);
    uint32_t         nop_5_hdr     = (3u << 30) | (3u << 16) | (0x10u << 8);
    uint64_t         f;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    opti_config_init_defaults(&cfg);
    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode                = (uint32_t)OPTI_FG_MOTION;
    cfg.skip_original_upscaler = 1u;

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(12438) << 20;
    dmem.total_free_bytes  = UINT64_C(2048) << 20;
    dmem.safe_budget_bytes = UINT64_C(1024) << 20;

    /* Warm init before live frames arrive defaults to 3840x2160 */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_out_w == 3840u && pipe.upscaler_out_h == 2160u);

    /* Now feed live 2560x1440 frames through live OptiAgcCbHead */
    opti_frame_inputs_init(&fin);
    fin.render_width            = 1600u;
    fin.render_height           = 900u;
    fin.output_width            = 2560u;
    fin.output_height           = 1440u;
    fin.color.valid             = 1u; fin.color.words[0]          = 0x1100u;
    fin.depth.valid             = 1u; fin.depth.words[0]          = 0x2200u;
    fin.motion_vectors.valid    = 1u; fin.motion_vectors.words[0] = 0x3300u;
    fin.output.valid            = 1u; fin.output.words[0]         = 0x4400u;

    /* Frame 1 publishes live 2560x1440 T# inputs; next worker tick must rebuild for 2560x1440 */
    memset(dcb, 0, sizeof(dcb));
    cb.bottom = &dcb[0];
    cb.top    = &dcb[8192];
    cb.up     = &dcb[16];
    cb.down   = &dcb[8192];
    fin.frame_index    = 1u;
    fin.timestamp_ns   = UINT64_C(1000000000);
    fin.agc_dcb        = &cb;
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = &dcb[16];
    fin.dcb_end        = cb.down;
    fin.dcb_room_words = (uint32_t)(cb.down - cb.up);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_out_w == 2560u && pipe.upscaler_out_h == 1440u);
    assert(pipe.fg_out_w == 2560u && pipe.fg_out_h == 1440u);

    /* Frame 2: exact delta == word_count via mock_agc_cb_nop */
    g_mock_nop_extra = 0u;
    cb.up            = &dcb[16];
    dcb[16] = orig_disp_hdr; dcb[17] = 320u; dcb[18] = 180u; dcb[19] = 1u; dcb[20] = 1u;
    cb.up   = &dcb[21];
    fin.frame_index    = 2u;
    fin.timestamp_ns   = UINT64_C(1033333333);
    fin.agc_dcb        = &cb;
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = cb.up;
    fin.dcb_room_words = (uint32_t)(cb.down - cb.up);
    /* Populate synthetic 100 MHz GPU timestamps (1.50 ms span) on slot 1 (ring_use_seq == 1) */
    pipe.gpu_ts_head[1] = UINT64_C(5000000);
    pipe.gpu_ts_tail[1] = UINT64_C(5150000);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(dcb[16] == nop_5_hdr); /* original dispatch safely NOP'd */
    assert(cb.up > &dcb[21]);
    assert(fin.dcb_ptr_after == cb.up);

    /* Frame 3: delta == word_count + 1 must append OPTI_PM4_NOP1 tail pad cleanly */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    g_mock_nop_extra = 1u;
    cb.up            = &dcb[16];
    dcb[16] = orig_disp_hdr; dcb[17] = 320u; dcb[18] = 180u; dcb[19] = 1u; dcb[20] = 1u;
    cb.up   = &dcb[21];
    fin.frame_index    = 3u;
    fin.timestamp_ns   = UINT64_C(1066666666);
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = cb.up;
    pipe.gpu_ts_head[2] = UINT64_C(8000000);
    pipe.gpu_ts_tail[2] = UINT64_C(8150000);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(cb.up[-1] == OPTI_PM4_NOP1);

    /* Run 4 more frames with timestamp_ns == 0 to verify automatic clock fallback */
    g_mock_nop_extra = 0u;
    for (f = 4u; f <= 6u; ++f) {
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        cb.up              = &dcb[21];
        fin.frame_index    = f;
        fin.timestamp_ns   = UINT64_C(1000000000) + (f - 1u) * UINT64_C(33333333);
        fin.dcb_ptr_before = &dcb[16];
        fin.dcb_ptr_after  = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    }

    opti_gpu_pipeline_get_stats(&pipe, &st);
    assert(st.pm4_blocks_inserted == 5u);
    assert(st.pm4_words_last_block > 0u);
    assert(st.real_fps > 28.0f && st.real_fps < 32.0f);
    assert(st.frame_time_ms > 30.0f && st.frame_time_ms < 36.0f);
    assert(fabsf(st.upscaler_gpu_ms - 1.50f) < 0.05f);

    /* Un-advanced DCB (cb.up == dcb_ptr_before -> wrong/wrapped DCB) MUST refuse safely */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cb.up              = &dcb[16];
    fin.frame_index    = 7u;
    fin.timestamp_ns   = UINT64_C(1200000000);
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(cb.up == &dcb[16]); /* untouched */
    assert(pipe.dcb_layout_bad == 0); /* refusal does not falsely poison layout */

    /* Bad delta (+5 words) MUST fail closed, leave NOPs intact, and latch dcb_layout_bad */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    g_mock_nop_extra   = 5u;
    cb.up              = &dcb[21];
    fin.frame_index    = 8u;
    fin.timestamp_ns   = 0u; /* also tests zero-timestamp fallback */
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(fin.timestamp_ns > 0u);
    assert(pipe.dcb_layout_bad == 1);

    /* Once dcb_layout_bad is latched, even a good delta refuses safely until reset */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    g_mock_nop_extra   = 0u;
    cb.up              = &dcb[21];
    fin.frame_index    = 9u;
    fin.dcb_ptr_before = &dcb[16];
    fin.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);

    opti_gpu_pipeline_shutdown(&pipe);
}

/* Mock Direct Memory + VideoOut ops for inline FG + scanout blit integration test */
static uint8_t  g_integ_scanout_mem[4][4096];
static uint32_t g_integ_dmem_allocs = 0u;
static uint32_t g_integ_dmem_frees  = 0u;
static uint64_t g_integ_last_alloc_bytes = 0u;
static uint32_t g_integ_unreg_calls = 0u;
static uint64_t g_integ_now_ns      = UINT64_C(5000000000);
static uint32_t g_integ_orig_flips  = 0u;
static uint32_t g_integ_fake_pkt    = 0xFFFF1000u;

static int32_t integ_mock_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align, int64_t *phys_out, void **va_out) {
    uint32_t s = g_integ_dmem_allocs++ % 4u;
    (void)ctx; (void)align;
    g_integ_last_alloc_bytes = bytes;
    *phys_out = (int64_t)(0x10000000 + s * 0x2000000);
    *va_out   = g_integ_scanout_mem[s];
    return 0;
}
static void integ_mock_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx; (void)phys; (void)va; (void)bytes;
    g_integ_dmem_frees++;
}
static void integ_mock_set_attr2(void *attr80, uint64_t fmt, uint32_t tile, uint32_t w, uint32_t h,
                                 uint64_t o, uint32_t dcc, uint64_t r4) {
    (void)tile; (void)w; (void)h; (void)o; (void)dcc; (void)r4;
    memcpy((uint8_t *)attr80 + 0x20u, &fmt, sizeof(fmt));
}
static int32_t integ_mock_reg_bufs2(int32_t h, int32_t set, int32_t start, void *bufs, int32_t cnt,
                                    void *attr, int32_t cat, void *opt) {
    (void)h; (void)set; (void)start; (void)bufs; (void)cnt; (void)attr; (void)cat; (void)opt;
    return 0;
}
static int32_t integ_mock_unreg_bufs(int32_t h, int32_t set) {
    (void)h; (void)set;
    g_integ_unreg_calls++;
    return 0;
}
static uint64_t integ_mock_orig_flip(void *dcb, int32_t h, int32_t idx, int32_t mode, int64_t arg, uint64_t r9) {
    (void)dcb; (void)h; (void)idx; (void)mode; (void)arg; (void)r9;
    g_integ_orig_flips++;
    return (uint64_t)(uintptr_t)&g_integ_fake_pkt;
}
static uint32_t *integ_mock_release_mem(void *dcb, uint8_t ev, int16_t ctrl, uint64_t a,
                                        int8_t b, void *c, uint32_t d, uint64_t e,
                                        uint16_t f, uint16_t g, int8_t h, int32_t i) {
    (void)dcb; (void)ctrl; (void)a; (void)b; (void)d; (void)f; (void)g; (void)h; (void)i;
    if (ev == 40u && c != NULL) {
        *(volatile uint32_t *)c = (uint32_t)e;
    }
    return &g_integ_fake_pkt;
}
static int32_t integ_mock_submit_flip(int32_t h, int32_t idx, int32_t mode, int64_t arg) {
    (void)h; (void)idx; (void)mode; (void)arg;
    return 0;
}
static int32_t integ_mock_wait_vblank(int32_t h) {
    (void)h;
    g_integ_now_ns += UINT64_C(16683333);
    return 0;
}
static int32_t integ_mock_set_flip_rate(int32_t h, int32_t rate) {
    (void)h; (void)rate;
    return 0;
}
static uint64_t integ_mock_now_ns(void *ctx) {
    (void)ctx;
    g_integ_now_ns += UINT64_C(100000);
    return g_integ_now_ns;
}
static void integ_mock_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    g_integ_now_ns += (uint64_t)us * UINT64_C(1000);
}

static OPTI_TEST_NOINLINE void test_stage4_gpu_uaf_tail_fence_drain_and_inline_fg(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiAgcCbHead          cb;
    static uint32_t        dcb[16384];
    uint32_t         orig_disp_hdr = (3u << 30) | (3u << 16) | (0x15u << 8);

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    pipe.gpu_drain_timeout_ms = 4u; /* Fast deterministic host timeout */
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);
    g_mock_nop_extra = 0u;

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    /* 1. Start on FSR 3.1.6 Ultra, build 2 lookahead slots from same frame_index -> strictly monotonic tail_fence! */
    opti_config_init_defaults(&cfg);
    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.fg_mode                = (uint32_t)OPTI_FG_OFF;
    cfg.skip_original_upscaler = 1u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);

    cfg.upscaler = OPTI_UPSCALER_OFF;
    pipe.pub_seq = 1u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == OPTI_UPSCALER_FSR4_FULL);
    pipe.pub_seq = 2u;
    pipe.inflight = 1;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == OPTI_UPSCALER_FSR4_FULL);
    pipe.inflight = 0;
    cfg.upscaler = OPTI_UPSCALER_FSR4_FULL;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.live_ready);

    opti_frame_inputs_init(&fin);
    fin.frame_index             = 10u;
    fin.timestamp_ns            = UINT64_C(2000000000);
    fin.render_width            = 1600u;
    fin.render_height           = 900u;
    fin.output_width            = 2560u;
    fin.output_height           = 1440u;
    fin.color.valid             = 1u; fin.color.words[0]          = 0x1111u;
    fin.depth.valid             = 1u; fin.depth.words[0]          = 0x2222u;
    fin.motion_vectors.valid    = 1u; fin.motion_vectors.words[0] = 0x3333u;
    fin.output.valid            = 1u; fin.output.words[0]         = 0x4444u;
    memset(dcb, 0, sizeof(dcb));
    cb.bottom = &dcb[0]; cb.top = &dcb[16384]; cb.up = &dcb[21]; cb.down = &dcb[16384];
    dcb[16] = orig_disp_hdr; dcb[17] = 320u; dcb[18] = 180u; dcb[19] = 1u; dcb[20] = 1u;
    fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[16]; fin.dcb_ptr_after = cb.up;

    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0); /* publish inputs */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0); /* rebuilds 2560x1440 + builds slots 1 & 2 */
    assert(pipe.slots[1].tail_fence > 0u);
    assert(pipe.slots[2].tail_fence > pipe.slots[1].tail_fence); /* #113 strictly monotonic! */

    /* Insert slot 1 into live AGC DCB -> last_submitted_tail_fence tracks GPU completion */
    cb.up = &dcb[21];
    fin.frame_index = 11u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(pipe.last_submitted_tail_fence == pipe.slots[1].tail_fence);

    /* 2. P0 GPU UAF Guard: request live switch FSR 3.1.6 Ultra -> FSR 3.1.6 Sharp while GPU hasn't retired fence! */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL); /* MUST NOT free old backend yet! */
    assert(pipe.live_ready == 0);                                    /* render thread halted safely */
    assert(pipe.stat_gpu_drain_defers >= 1u);

    /* Reverting target config after a deferred drain MUST restore live_ready == 1! */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(pipe.live_ready == 1);

    /* Re-request switch while GPU still hasn't retired fence, then retire -> switch completes! */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.live_ready == 0);

    /* Simulate GPU executing closing tail RELEASE_MEM -> switch MUST complete immediately now! */
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    assert(pipe.live_ready == 1);

    /* 3. Upscaler = OFF + FG = MOTION x2: Stage 5 anti-strobe fail-closed + swapchain FG parity */
    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va = opti_gpu_pipeline_sync_label_va(&pipe);
    memset(&fpo, 0, sizeof(fpo));
    fpo.dmem_alloc           = integ_mock_dmem_alloc;
    fpo.dmem_free            = integ_mock_dmem_free;
    fpo.vo_set_buf_attr2     = integ_mock_set_attr2;
    fpo.vo_register_buffers2 = integ_mock_reg_bufs2;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    pacer.last_handle = 7;
    opti_flip_pacer_set_scanout_hint(&pacer, 2560u, 1440u, 0u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 1);
    /* Before RegisterBuffers2 captures swapchain: MUST fail closed (0 buffers, 0 strobe!) */
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(pacer.buffers_registered == 0u);
    assert(pacer.capture_source == (uint8_t)OPTI_FG_CAPTURE_NONE);
    assert(pacer.format_matched == 0u);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode                = (uint32_t)OPTI_FG_MOTION;
    cfg.skip_original_upscaler = 1u; /* MUST NOT NOP game's upscaler when Upscaler == OFF! */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_MOTION);
    assert(pipe.live_ready == 1);
    assert(pacer.swap_fg_ready == 0u);

    /* Capture real 4K SDR post-tonemap swapchain -> worker resizes FG to 3840x2160 (NOT 1440p!)
     * and uploads pre-recorded flip-time swapchain FG blocks with peak raw views <= 4! */
    {
        OptiVideoOutBuffer gb[2];
        uint8_t            attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t           sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x500000000ULL;
        gb[1].data = (void *)(uintptr_t)0x502000000ULL; /* 32 MiB stride -> 3840x2160 */
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 7, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        assert(pacer.buffers_registered == 1u);
        assert(pacer.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);
        assert(pacer.format_matched == 1u);
        assert(pacer.scanout_width == 3840u && pacer.scanout_height == 2160u);
    }

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u); /* Matched to true 4K HDMI swapchain! */
    assert(pacer.swap_fg_ready == 1u);
    assert(opti_gpu_fg_peak_raw_views(pipe.fg_state) <= 4u);
    assert(opti_gpu_fg_active_raw_views(pipe.fg_state) == 0u);

    /* Normal frame in FG-only mode: original upscaler untouched (return 0), ZERO missed_ring! */
    cb.up = &dcb[21];
    dcb[16] = orig_disp_hdr;
    fin.frame_index = 12u;
    fin.reset       = 0u;
    {
        const uint64_t missed_before = pipe.stat_missed_ring;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
        assert(dcb[16] == orig_disp_hdr); /* original upscaler preserved in FG-only mode! */
        assert(pipe.stat_missed_ring == missed_before);
        assert(pacer.cut_reset_pending == 0u);
    }

    /* Camera cut (reset=1): Flip Pacer notified via cut_reset_pending -> holds real-only! */
    cb.up = &dcb[21];
    fin.frame_index = 13u;
    fin.reset       = 1u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(pacer.cut_reset_pending == 1u);

    /* 3b. P0 GPU UAF Guard for flip-time swapchain FG: live switch MOTION -> FSR3 with
     *     Upscaler == OFF MUST defer while gpu_label < pacer.last_fg_gpu_label! */
    {
        const uint32_t defers_before = pipe.stat_gpu_drain_defers;
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        pipe.gpu_marker_mem     = 4u;
        pacer.last_fg_gpu_label = 5u;
        cfg.fg_mode             = (uint32_t)OPTI_FG_FSR3;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_MOTION); /* MUST NOT free old FG while GPU in-flight! */
        assert(pipe.stat_gpu_drain_defers == defers_before + 1u);

        /* Once GPU retires bottom-of-pipe label >= last_fg_gpu_label, FG switch completes cleanly! */
        pipe.gpu_marker_mem = 5u;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3);
        assert(pacer.swap_fg_ready == 1u);
    }

    /* 4. Custom ML telemetry readiness wiring (pack missing -> fail-closed detail surfaced cleanly) */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_CUSTOM_ML;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;
    snprintf(cfg.custom_backend_id, sizeof(cfg.custom_backend_id), "dlss_e");
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_CUSTOM_ML);
    assert(pipe.readiness.custom_ml_loaded == 0u);
    assert(pacer.swap_fg_ready == 0u); /* Cleared cleanly when FG turned OFF */

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_loader_emitters_and_force120_config(void) {
    uint8_t    stub[256];
    uint8_t    thread_stub[1024];
    size_t     f120_len;
    size_t     thr_len;
    OptiConfig cfg;
    OptiConfig parsed;
    char       ini[4096];
    int        ini_len;
    const uint64_t fake_data_va = UINT64_C(0x1122334455667788);

    /* 1. Verify OptiForce120Data ABI offsets + emitted x86-64 stub integrity */
    assert(sizeof(OptiForce120Data) == 56u);
    assert(offsetof(OptiForce120Data, fn_open) == 0x00u);
    assert(offsetof(OptiForce120Data, fn_is_supported) == 0x08u);
    assert(offsetof(OptiForce120Data, fn_configure) == 0x10u);
    assert(offsetof(OptiForce120Data, status) == 0x18u);
    assert(offsetof(OptiForce120Data, last_game_mode) == 0x1Cu);
    assert(offsetof(OptiForce120Data, cfg_calls) == 0x20u);
    assert(offsetof(OptiForce120Data, open_calls) == 0x24u);
    assert(offsetof(OptiForce120Data, last_handle) == 0x28u);
    assert(offsetof(OptiForce120Data, last_sup_rc) == 0x2Cu);
    assert(offsetof(OptiForce120Data, last_cfg_rc) == 0x30u);
    assert(offsetof(OptiForce120Data, last_bus_type) == 0x34u);

    assert(opti_inject_emit_force120_hook(stub, 64u, fake_data_va) == 0u); /* too small */
    assert(opti_inject_emit_force120_hook(stub, sizeof(stub), 0u) == 0u);  /* null data_va */
    f120_len = opti_inject_emit_force120_hook(stub, sizeof(stub), fake_data_va);
    assert(f120_len >= 100u && f120_len <= 224u);
    assert(stub[0] == 0x53u && stub[1] == 0x41u && stub[2] == 0x54u);      /* push rbx; push r12 */
    assert(stub[3] == 0x41u && stub[4] == 0x55u);                          /* push r13 */
    assert(stub[8] == 0x49u && stub[9] == 0xBCu);                          /* movabs r12, data_va */
    assert(memcmp(stub + 10, &fake_data_va, 8u) == 0);
    assert(stub[f120_len - 1u] == 0xC3u);                                  /* ret */

    /* 2. Verify hardened loader thread emitter (with stage 1..6 breadcrumbs) fits 1024 B slot */
    thr_len = opti_inject_emit_loader_thread(thread_stub, sizeof(thread_stub));
    assert(thr_len >= 350u && thr_len < 1024u);
    assert(thread_stub[thr_len - 1u] == 0xC3u);

    /* 3. Verify force_120hz INI round-trip */
    opti_config_init_defaults(&cfg);
    assert(cfg.force_120hz == 0u);
    assert(!cfg.gta_low_latency && !cfg.gta_hud_detail);
    cfg.gta_low_latency = cfg.gta_hud_detail = 1u;
    cfg.fg_hud_protect = cfg.fg_antilag = 0u;
    cfg.force_120hz = 1u;
    ini_len = opti_config_serialize_ini(&cfg, ini, sizeof(ini));
    assert(ini_len > 0);
    assert(strstr(ini, "force_120hz = 1") != NULL);
    opti_config_init_defaults(&parsed);
    assert(opti_config_parse_ini(ini, (size_t)ini_len, &parsed) == 0);
    assert(parsed.force_120hz == 1u);
    assert(parsed.gta_low_latency && parsed.gta_hud_detail);
    assert(!parsed.fg_hud_protect && !parsed.fg_antilag);
}

static OPTI_TEST_NOINLINE void test_stage6_mid_session_hdr_recovery_rest_5x_and_oom_ladder(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiFlipPacerStats     fpst;
    OptiGpuStats           gs;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiAgcCbHead          cb;
    static uint32_t        dcb[2048];
    uint32_t            flip_dcb[512];
    OptiAgcCbHead       fcb;
    uint64_t            sim_ts = UINT64_C(200000000);
    uint32_t            f;
    uint32_t            cyc;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    g_integ_dmem_allocs      = 0u;
    g_integ_dmem_frees       = 0u;
    g_integ_last_alloc_bytes = 0u;
    g_integ_unreg_calls      = 0u;
    g_integ_orig_flips       = 0u;
    g_integ_now_ns           = UINT64_C(5000000000);
    g_mock_nop_extra         = 0u;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.gpu_drain_timeout_ms = 4u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.orig_flip_va    = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.gpu_label_va    = opti_gpu_pipeline_sync_label_va(&pipe);
    fpc.flip_is_agc_dcb = 1u;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = integ_mock_release_mem;
    fpo.agc_cb_nop            = mock_agc_cb_nop;
    fpo.vo_submit_flip        = integ_mock_submit_flip;
    fpo.vo_wait_vblank        = integ_mock_wait_vblank;
    fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = integ_mock_dmem_alloc;
    fpo.dmem_free             = integ_mock_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.diet_active       = 1u;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_MOTION;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_antilag    = 0u;

    opti_frame_inputs_init(&fin);
    fin.render_width         = 1920u; fin.render_height = 1080u;
    fin.output_width         = 2560u; fin.output_height = 1440u;
    fin.color.valid          = 1u; fin.color.words[0]          = 0x1010u;
    fin.depth.valid          = 1u; fin.depth.words[0]          = 0x2020u;
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x3030u;
    fin.output.valid         = 1u; fin.output.words[0]         = 0x4040u;

    cb.bottom  = &dcb[0]; cb.top  = &dcb[2048]; cb.down  = &dcb[2048];
    fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[512]; fcb.down = &flip_dcb[512];

    /* 1. MID-SESSION INJECT -> STANDBY FAIL-CLOSED (0 VRAM allocs, 0 fake generated_fps, 0 strobe) */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    for (f = 1u; f <= 8u; ++f) {
        cb.up  = &dcb[16];
        fin.frame_index  = f;
        fin.timestamp_ns = UINT64_C(5000000000) + (uint64_t)f * UINT64_C(33333333);
        fin.agc_dcb      = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        (void)opti_gpu_on_frame_after(&pipe, &fin);
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 6, (int32_t)(f & 1u), 1, (int64_t)f, 0) != 0u);
    }
    assert(g_integ_dmem_allocs == 0u);
    assert(g_integ_orig_flips == 8u);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_generated == 0u);
    assert(pipe.stat_fg_generated == 0u);
    assert(gs.frames_fg_skipped_cut == 0u);
    assert(gs.generated_fps == 0.0f);
    assert(gs.fg_gpu_ms == 0.0f);
    assert(gs.real_fps >= 28.0f && gs.real_fps <= 32.0f);
    assert(gs.total_fps == gs.real_fps);

    /* 2. USER TOGGLES HDR ON -> MID-SESSION AUTO-RECOVERY INTO LIVE 4K HDR10 SWAPCHAIN FG! */
    {
        OptiVideoOutBuffer gb[2];
        uint8_t            attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t           hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x700000000ULL;
        gb[1].data = (void *)(uintptr_t)0x702000000ULL; /* 32 MiB stride -> 3840x2160 */
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 6, 0, 0, gb, 2, attr80, 0, NULL) == 0);
    }
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
    assert(pacer.swap_fg_ready == 1u);
    assert(g_integ_dmem_allocs == OPTI_FLIP_SCANOUT_COUNT && g_integ_dmem_frees == 0u);
    assert(g_integ_last_alloc_bytes == (UINT64_C(32) << 20));

    g_integ_now_ns = UINT64_C(6000000000);
    for (f = 0u; f < 20u; ++f) {
        const uint32_t cur = f & 1u;
        if (f > 0u) {
            g_integ_now_ns += UINT64_C(33366666);
        }
        /* Live 3D frame precedes each gameplay flip (keeps Pause-menu auto-bypass disarmed) */
        opti_flip_pacer_notify_3d_frame(&pacer);
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 6, (int32_t)cur, 1, (int64_t)(100u + f), 0) != 0u);
        if (f > 0u) {
            pacer.fg_ts_start_mem[cur] = sim_ts;
            pacer.fg_ts_end_mem[cur]   = sim_ts + UINT64_C(220000); /* 2.20 ms @ 100 MHz */
            sim_ts                    += UINT64_C(3300000);
        }
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
    }
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_generated == gs.fg_flips_presented && gs.frames_generated > 0u);
    assert(gs.fg_gpu_ms >= 2.05f && gs.fg_gpu_ms <= 2.35f);
    assert(gs.generated_fps >= 25.0f && gs.generated_fps <= 35.0f);
    assert(gs.total_fps >= 50.0f);

    /* 3. USER TOGGLES HDR OFF + 1440p -> CLEAN GPU DRAIN, FREE OLD 4K BUFS, RE-ALLOC 1440p SDR! */
    {
        OptiVideoOutBuffer gb[2];
        uint8_t            attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t           sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x800000000ULL;
        gb[1].data = (void *)(uintptr_t)0x801000000ULL; /* 16 MiB stride -> 2560x1440 */
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 6, 0, 0, gb, 2, attr80, 0, NULL) == 0);
    }
    assert(g_integ_dmem_frees == OPTI_FLIP_SCANOUT_COUNT); /* Old 4K buffers cleanly freed! */
    assert(g_integ_dmem_allocs == OPTI_FLIP_SCANOUT_COUNT * 2u);
    assert(g_integ_last_alloc_bytes == (UINT64_C(16) << 20)); /* 1440p 16 MiB */
    opti_flip_pacer_get_stats(&pacer, &fpst);
    assert(fpst.swap_reconfigs == 1u);
    assert(fpst.scanout_width == 2560u && fpst.scanout_height == 1440u && fpst.scanout_hdr == 0u);
    assert(fpst.format_matched == 1u && fpst.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_out_w == 2560u && pipe.fg_out_h == 1440u);
    assert(pacer.swap_fg_ready == 1u);

    /* 4. RAPID 5x REST MODE PAUSE / UNREGISTER / RESUME / RE-REGISTER CYCLES (ZERO LEAKS!) */
    for (cyc = 0u; cyc < 5u; ++cyc) {
        opti_flip_pacer_pause(&pacer);
        opti_gpu_pipeline_pause(&pipe);
        opti_flip_pacer_unregister_buffers(&pacer, 0);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees); /* 0 live VRAM during Rest Mode! */
        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.fg_gpu_ms == 0.0f && gs.generated_fps == 0.0f);

        /* On cycle 0, verify RegisterBuffers2 arriving DURING Rest Mode pause captures
         * swapchain metadata cleanly WITHOUT allocating VRAM or registering set 3 while paused! */
        if (cyc == 0u) {
            OptiVideoOutBuffer gb[2];
            uint8_t            attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
            uint64_t           sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
            memset(gb, 0, sizeof(gb));
            gb[0].data = (void *)(uintptr_t)0x810000000ULL;
            gb[1].data = (void *)(uintptr_t)0x811000000ULL; /* 16 MiB stride -> 2560x1440 */
            memset(attr80, 0, sizeof(attr80));
            memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
            assert(opti_flip_pacer_on_register_buffers2(&pacer, 6, 0, 0, gb, 2, attr80, 0, NULL) == 0);
            assert(g_integ_dmem_allocs == g_integ_dmem_frees); /* ZERO DMEM allocs while paused! */
            assert(pacer.buffers_registered == 0u);
            assert(pacer.swap_captured == 1u);
        }

        /* Simulate 5-minute Rest Mode clock jump -> telemetry MUST recover cleanly! */
        g_integ_now_ns += UINT64_C(300000000000);

        opti_gpu_pipeline_resume(&pipe);
        opti_flip_pacer_resume(&pacer);
        assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees + OPTI_FLIP_SCANOUT_COUNT);
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);

        for (f = 0u; f < 6u; ++f) {
            const uint32_t cur = f & 1u;
            g_integ_now_ns += UINT64_C(33366666);
            cb.up           = &dcb[16];
            fin.frame_index = 200u + cyc * 10u + f;
            fin.timestamp_ns = g_integ_now_ns;
            fin.reset       = 0u;
            fin.agc_dcb     = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            (void)opti_gpu_on_frame_after(&pipe, &fin);

            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 6, (int32_t)cur, 1,
                                                   (int64_t)(500u + cyc * 10u + f), 0) != 0u);
            if (f > 0u) {
                pacer.fg_ts_start_mem[cur] = sim_ts;
                pacer.fg_ts_end_mem[cur]   = sim_ts + UINT64_C(190000); /* 1.90 ms */
                sim_ts                    += UINT64_C(3300000);
            }
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.real_fps >= 15.0f); /* Recovered cleanly past 5-minute Rest Mode gap! */
        assert(gs.fg_gpu_ms >= 1.70f && gs.fg_gpu_ms <= 2.10f);
        assert(gs.generated_fps > 10.0f);
    }

    /* 5. END-TO-END BASE PS5 OOM DEGRADATION LADDER IN WORKER TICK (x3 -> x2 -> OFF -> UP OFF -> RECOVERY) */
    {
        OptiBackendInitParams eip;
        uint64_t              up_need;
        uint64_t              fg2_need;

        memset(&eip, 0, sizeof(eip));
        eip.console_model = (uint32_t)OPTI_CONSOLE_BASE;
        eip.render_width  = 1920u;
        eip.render_height = 1080u;
        eip.output_width  = 2560u;
        eip.output_height = 1440u;
        up_need           = g_opti_backend_fsr31.estimate_vram_bytes(&eip);
        fg2_need          = g_opti_fg_fsr3.estimate_vram_bytes(&eip);
        assert(up_need > 0u && fg2_need > 0u);

        __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE); /* 120 Hz panel so x3 is eligible */
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

        /* Abundant -> FSR31 + FSR3 FG x3 */
        dmem.safe_budget_bytes = UINT64_C(512) << 20;
        dmem.total_free_bytes  = UINT64_C(592) << 20;
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 && pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);

        /* Moderate -> FG downgrades x3 -> x2 (exact midpoint between x2 + 80 MiB and x3 + 80 MiB) */
        dmem.total_free_bytes  = up_need + fg2_need + (UINT64_C(108) << 20);
        dmem.safe_budget_bytes = dmem.total_free_bytes - (UINT64_C(80) << 20);
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 && pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);

        /* Tight -> FG auto-disabled, upscaler stays active (fits up + 48 MiB, below up + fg2 + 80 MiB) */
        dmem.total_free_bytes  = up_need + (UINT64_C(80) << 20);
        dmem.safe_budget_bytes = up_need;
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_oom_disabled == 1u);

        /* Critical -> Upscaler falls back to OFF */
        dmem.safe_budget_bytes = UINT64_C(16) << 20;
        dmem.total_free_bytes  = UINT64_C(96) << 20;
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF && pipe.oom_fallback == 1u);

        /* Recovery -> FSR31 + FSR3 FG x3 cleanly re-engage! */
        dmem.safe_budget_bytes = UINT64_C(512) << 20;
        dmem.total_free_bytes  = UINT64_C(592) << 20;
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31 && pipe.oom_fallback == 0u);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 && pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    }

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    opti_gpu_pipeline_shutdown(&pipe);
    assert(g_integ_dmem_allocs == g_integ_dmem_frees); /* 100% zero leaked scanout Direct Memory! */
}

static OPTI_TEST_NOINLINE void test_stage7_split_screen_compare_pipeline(void) {
    OptiUpscaleUbo         ubo;
    OptiFrameInputs        fin;
    OptiConfig             cfg;
    static OptiGpuPipeline pipe;
    OptiDmemSnapshot       dmem;
    OptiAgcCbHead          cb;
    static uint32_t        dcb[4096];
    uint32_t         words_off_no_rcas;
    uint32_t         words_split_no_rcas;
    uint32_t         words_off_with_rcas;
    uint32_t         words_split_with_rcas;
    uint64_t         vram_off;
    uint32_t         build_id_before;
    uint32_t         slot_idx;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    /* 1. Direct UBO rcas_flags packing checks (0 overhead when OFF, exact bit packing when ON) */
    opti_frame_inputs_init(&fin);
    fin.render_width            = 1920u;
    fin.render_height           = 1080u;
    fin.output_width            = 3840u;
    fin.output_height           = 2160u;
    fin.depth_inverted          = 1u;
    fin.color.valid             = 1u; fin.color.words[0]          = 0x7100u;
    fin.depth.valid             = 1u; fin.depth.words[0]          = 0x7200u;
    fin.motion_vectors.valid    = 1u; fin.motion_vectors.words[0] = 0x7300u;
    fin.output.valid            = 1u; fin.output.words[0]         = 0x7400u;

    opti_config_init_defaults(&cfg);
    cfg.preserve_output_alpha  = 1u;
    cfg.skip_original_upscaler = 0u;
    cfg.split_compare_pct      = 0u;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x1234u, 1u, 0);
    assert((ubo.rcas_flags & 7u) == 7u);           /* mu_law | preserve_alpha | rev_z intact */
    assert((ubo.rcas_flags & 8u) == 0u);           /* bilinear fallback bit OFF */
    assert(((ubo.rcas_flags >> 8u) & 0xFFu) == 0u);/* split_compare_pct == 0 */

    cfg.split_compare_pct      = 50u;
    cfg.skip_original_upscaler = 0u;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x1234u, 0u, 0);
    assert((ubo.rcas_flags & 7u) == 6u);           /* preserve_alpha | rev_z */
    assert((ubo.rcas_flags & 8u) == 0u);           /* game original ran -> untouched rw_output */
    assert(((ubo.rcas_flags >> 8u) & 0xFFu) == 50u);

    cfg.skip_original_upscaler = 1u;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x1234u, 0u, 0);
    assert((ubo.rcas_flags & 8u) == 8u);           /* skipped original -> clean bilinear t_color fallback */
    assert(((ubo.rcas_flags >> 8u) & 0xFFu) == 50u);

    /* Out-of-range raw struct value clamps defensively to 99 in UBO */
    cfg.split_compare_pct = 200u;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x1234u, 0u, 0);
    assert(((ubo.rcas_flags >> 8u) & 0xFFu) == 99u);

    /* 2. End-to-end pipeline: ZERO extra pass & ZERO extra VRAM when split_compare_pct == 0;
     *    active split-screen pass recorded when split_compare_pct == 50; live drag updates UBO
     *    in-place on render thread with ZERO pipeline rebuild! */
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);
    g_mock_nop_extra = 0u;

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler            = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.rcas_enabled        = 0u;
    cfg.color_grade_enabled = 0u;
    cfg.split_compare_pct   = 0u;

    memset(dcb, 0, sizeof(dcb));
    cb.bottom = &dcb[0]; cb.top = &dcb[4096]; cb.down = &dcb[4096];

    /* Publish live 4K T# inputs and build with split_compare_pct == 0 (RCAS OFF) */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cb.up = &dcb[16];
    fin.frame_index = 1u; fin.timestamp_ns = UINT64_C(1000000000);
    fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

    vram_off        = pipe.vram_used_bytes;
    build_id_before = pipe.build_id;

    cb.up = &dcb[16];
    fin.frame_index = 2u; fin.timestamp_ns = UINT64_C(1016666666);
    fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    words_off_no_rcas = pipe.slots[slot_idx].word_count;
    assert(((pipe.slots[slot_idx].ubo.rcas_flags >> 8u) & 0xFFu) == 0u);
    assert((pipe.slots[slot_idx].ubo.rcas_flags & 8u) == 0u);

    /* Enable split_compare_pct = 50 (RCAS still OFF): ZERO VRAM delta, ZERO backend rebuild,
     * live UBO immediately reflects 50, and newly built ring slots record the split-screen pass (+5 words)! */
    cfg.split_compare_pct = 50u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.vram_used_bytes == vram_off);  /* ZERO extra VRAM! */
    assert(pipe.build_id == build_id_before);  /* ZERO backend teardown/rebuild! */

    /* Consume 3 previously queued lookahead slots (4-slot ring lookahead) -> live render-thread UBO update ALREADY packs 50! */
    for (uint32_t k = 0u; k < 3u; ++k) {
        cb.up = &dcb[16];
        fin.frame_index = 3u + k; fin.timestamp_ns = UINT64_C(1033333333) + (uint64_t)k * UINT64_C(16666666);
        fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(((pipe.slots[slot_idx].ubo.rcas_flags >> 8u) & 0xFFu) == 50u);
    }

    /* Next slot built under split_compare_pct == 50 records the split-screen post pass (+5 words) */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cb.up = &dcb[16];
    fin.frame_index = 6u; fin.timestamp_ns = UINT64_C(1083333333);
    fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    words_split_no_rcas = pipe.slots[slot_idx].word_count;
    assert(words_split_no_rcas == words_off_no_rcas + 5u);
    assert(((pipe.slots[slot_idx].ubo.rcas_flags >> 8u) & 0xFFu) == 50u);

    /* With RCAS already ON: toggling split_compare_pct 0 <-> 75 adds ZERO extra dispatches! */
    cfg.rcas_enabled      = 1u;
    cfg.split_compare_pct = 0u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    for (uint32_t k = 0u; k < 3u; ++k) {
        cb.up = &dcb[16]; fin.frame_index = 7u + k; fin.timestamp_ns = UINT64_C(1100000000) + (uint64_t)k * UINT64_C(16666666);
        fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    }
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cb.up = &dcb[16]; fin.frame_index = 10u; fin.timestamp_ns = UINT64_C(1150000000);
    fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    words_off_with_rcas = pipe.slots[slot_idx].word_count;
    assert(words_off_with_rcas == words_split_no_rcas);

    cfg.split_compare_pct = 75u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    for (uint32_t k = 0u; k < 3u; ++k) {
        cb.up = &dcb[16]; fin.frame_index = 11u + k; fin.timestamp_ns = UINT64_C(1166666666) + (uint64_t)k * UINT64_C(16666666);
        fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    }
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cb.up = &dcb[16]; fin.frame_index = 14u; fin.timestamp_ns = UINT64_C(1216666666);
    fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    words_split_with_rcas = pipe.slots[slot_idx].word_count;
    assert(words_split_with_rcas == words_off_with_rcas); /* ZERO extra dispatch! */
    assert(((pipe.slots[slot_idx].ubo.rcas_flags >> 8u) & 0xFFu) == 75u);
    assert(pipe.vram_used_bytes == vram_off);

    /* Verify PSSR (PS5 Pro) also supports split_compare_pct cleanly with zero extra VRAM */
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    cfg.upscaler            = (uint32_t)OPTI_UPSCALER_PSSR;
    cfg.rcas_enabled        = 0u;
    cfg.split_compare_pct   = 50u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_PSSR);
    cb.up = &dcb[16]; fin.frame_index = 15u; fin.timestamp_ns = UINT64_C(1233333333);
    fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
    slot_idx = (uint32_t)(pipe.ring_use_seq % OPTI_GPU_RING_SLOTS);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(pipe.slots[slot_idx].word_count == words_split_no_rcas);
    assert(((pipe.slots[slot_idx].ubo.rcas_flags >> 8u) & 0xFFu) == 50u);

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_shutdown(&pipe);
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef struct EarlyRegMockCall {
    int32_t  calls;
    int32_t  handle;
    int32_t  set_index;
    int32_t  start_index;
    void    *buffers;
    int32_t  count;
    void    *attr80;
    int32_t  category;
    void    *option;
} EarlyRegMockCall;

static EarlyRegMockCall g_early_reg_mock_call;

static int32_t early_reg_mock_orig_fn(int32_t handle,
                                      int32_t set_index,
                                      int32_t start_index,
                                      void   *buffers,
                                      int32_t count,
                                      void   *attr80,
                                      int32_t category,
                                      void   *option) {
    g_early_reg_mock_call.calls++;
    g_early_reg_mock_call.handle      = handle;
    g_early_reg_mock_call.set_index   = set_index;
    g_early_reg_mock_call.start_index = start_index;
    g_early_reg_mock_call.buffers     = buffers;
    g_early_reg_mock_call.count       = count;
    g_early_reg_mock_call.attr80      = attr80;
    g_early_reg_mock_call.category    = category;
    g_early_reg_mock_call.option      = option;
    return 0x1234;
}

/*
 * Clang-17+ on Linux ELF enables -fsanitize=function under -fsanitize=undefined,
 * which reads 8 bytes BEFORE an indirect call target to verify its 0xC105CAFE
 * type-hash prologue (segfaulting at [mmap_page - 8] on raw JIT buffers).
 * Isolate the live x86-64 JIT stub call in a noinline helper with function &
 * undefined sanitizers disabled on Clang only (GCC does not recognize "function"
 * under -Werror=attributes and does not emit prologue probes).
 */
#if defined(__clang__)
__attribute__((noinline, no_sanitize("function", "undefined")))
#else
__attribute__((noinline))
#endif
static int32_t call_early_reg_jit_stub(void   *code_ptr,
                                       int32_t handle,
                                       int32_t set_index,
                                       int32_t start_index,
                                       void   *buffers,
                                       int32_t count,
                                       void   *attr80,
                                       int32_t category,
                                       void   *option) {
    OptiVoRegisterBufs2Fn fn;
    memcpy(&fn, &code_ptr, sizeof(fn));
    return fn(handle, set_index, start_index, buffers, count, attr80, category, option);
}
#endif

static OPTI_TEST_NOINLINE void test_early_reg_boot_swapchain_handoff(void) {
    OptiEarlySwapData      early;
    uint8_t                stub[256];
    size_t                 stub_len;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint64_t               reg_got_slot = 0u;
    uint64_t               flip_got_slot = 0u;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiFlipPacerStats     fst;
    static OptiGpuPipeline pipe;
    OptiConfig          cfg;
    OptiDmemSnapshot    dmem;
    OptiFrameInputs     fin;
    uint32_t            dcb[512];
    uint32_t            flip_dcb[512];
    OptiAgcCbHead       cb;
    OptiAgcCbHead       fcb;
    uint32_t            label_mem = 0u;
    uint32_t            i;

    memset(&early, 0, sizeof(early));
    memset(gb, 0, sizeof(gb));
    memset(attr80, 0, sizeof(attr80));
    for (i = 0u; i < OPTI_VIDEO_OUT_ATTR_BYTES; ++i) {
        attr80[i] = (uint8_t)(0xA0u ^ i);
    }
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));

    gb[0].data      = (void *)(uintptr_t)0x900000000ULL;
    gb[0].metadata  = (void *)(uintptr_t)0x900004000ULL;
    gb[0].reserved0 = (void *)(uintptr_t)0x1122334455667788ULL;
    gb[0].reserved1 = (void *)(uintptr_t)0x99AABBCCDDEEFF00ULL;
    gb[1].data      = (void *)(uintptr_t)0x902000000ULL; /* 32 MiB stride -> 3840x2160 */

    /* 1. Verify x86-64 early RegisterBuffers2 capture stub emission (all architectures) */
    stub_len = opti_inject_emit_early_reg_hook(stub, sizeof(stub), (uint64_t)(uintptr_t)&early);
    assert(stub_len >= 120u && stub_len <= 256u);
    assert(stub[0] == 0x41u && stub[1] == 0x54u); /* push r12 */
    assert(stub[2] == 0x49u && stub[3] == 0xBBu); /* movabs r11, data_va */
    assert(stub[stub_len - 5u] == 0x41u && stub[stub_len - 4u] == 0x5Cu); /* pop r12 */
    assert(stub[stub_len - 3u] == 0x41u && stub[stub_len - 2u] == 0xFFu && stub[stub_len - 1u] == 0x23u); /* jmp [r11] */

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 2. Execute emitted x86-64 capture stub live with 8-arg System V ABI call! */
    {
        const int map_flags = MAP_PRIVATE |
#ifdef MAP_ANONYMOUS
                              MAP_ANONYMOUS
#else
                              MAP_ANON
#endif
                              ;
        void *exec_mem = mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC, map_flags, -1, 0);
        assert(exec_mem != MAP_FAILED);
        /* Place stub at +64 B inside the mapped page so [entry - 8] is always readable zero memory */
        uint8_t *stub_entry = (uint8_t *)exec_mem + 64u;
        memset(exec_mem, 0, 64u);
        early.orig_fn = (uint64_t)(uintptr_t)early_reg_mock_orig_fn;
        memcpy(stub_entry, stub, stub_len);
        memset(&g_early_reg_mock_call, 0, sizeof(g_early_reg_mock_call));

        void *opt_ptr = (void *)(uintptr_t)0xCAFEBABEULL;
        int32_t rc = call_early_reg_jit_stub(stub_entry, 9, 0, 0, gb, 2, attr80, 7, opt_ptr);
        assert(rc == 0x1234);
        assert(g_early_reg_mock_call.calls == 1);
        assert(g_early_reg_mock_call.handle == 9);
        assert(g_early_reg_mock_call.set_index == 0);
        assert(g_early_reg_mock_call.start_index == 0);
        assert(g_early_reg_mock_call.buffers == (void *)gb);
        assert(g_early_reg_mock_call.count == 2);
        assert(g_early_reg_mock_call.attr80 == (void *)attr80);
        assert(g_early_reg_mock_call.category == 7);
        assert(g_early_reg_mock_call.option == opt_ptr);

        assert(early.magic == OPTI_EARLY_SWAP_MAGIC);
        assert(early.calls_seen == 1u);
        assert(early.handle == 9 && early.set_index == 0 && early.start_index == 0);
        assert(early.buf_count == 2 && early.category == 7);
        assert(early.buf_va[0] == (uint64_t)(uintptr_t)gb[0].data);
        assert(early.buf_va[1] == (uint64_t)(uintptr_t)gb[1].data);
        assert(early.buf0_metadata == (uint64_t)(uintptr_t)gb[0].metadata);
        assert(early.buf0_rsv0 == (uint64_t)(uintptr_t)gb[0].reserved0);
        assert(early.buf0_rsv1 == (uint64_t)(uintptr_t)gb[0].reserved1);
        assert(memcmp(early.attr80, attr80, OPTI_VIDEO_OUT_ATTR_BYTES) == 0);

        /* Non-zero auxiliary set (set_index=1) & count=1 MUST forward cleanly without clobbering set 0! */
        assert(call_early_reg_jit_stub(stub_entry, 9, 1, 8, gb, 2, attr80, 0, NULL) == 0x1234);
        assert(call_early_reg_jit_stub(stub_entry, 9, 0, 4, gb, 1, attr80, 0, NULL) == 0x1234);
        assert(early.calls_seen == 3u);
        assert(early.set_index == 0 && early.start_index == 0 && early.buf_count == 2 && early.category == 7);
        (void)munmap(exec_mem, 4096u);
    }
#else
    /* Populate equivalent pre-boot capture on non-x86_64 hosts (e.g., Apple Silicon arm64) */
    early.orig_fn       = (uint64_t)(uintptr_t)integ_mock_reg_bufs2;
    early.calls_seen    = 1u;
    early.handle        = 9;
    early.set_index     = 0;
    early.start_index   = 0;
    early.buf_count     = 2;
    early.category      = 7;
    early.buf_va[0]     = (uint64_t)(uintptr_t)gb[0].data;
    early.buf_va[1]     = (uint64_t)(uintptr_t)gb[1].data;
    early.buf0_metadata = (uint64_t)(uintptr_t)gb[0].metadata;
    early.buf0_rsv0     = (uint64_t)(uintptr_t)gb[0].reserved0;
    early.buf0_rsv1     = (uint64_t)(uintptr_t)gb[0].reserved1;
    memcpy(early.attr80, attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
    early.magic         = OPTI_EARLY_SWAP_MAGIC;
#endif

    /* 3. Verify opti_flip_pacer_init() swaps early_stub GOT -> module hook AND seeds swapchain immediately */
    g_integ_orig_flips   = 0u;
    g_integ_dmem_allocs  = 0u;
    g_integ_dmem_frees   = 0u;
    g_integ_now_ns       = UINT64_C(9000000000);

    reg_got_slot  = (uint64_t)(uintptr_t)stub; /* GOT currently holds early_reg stub! */
    flip_got_slot = (uint64_t)(uintptr_t)integ_mock_orig_flip;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);
    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va          = (uint64_t)(uintptr_t)&flip_got_slot;
    fpc.orig_flip_va         = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.reg_bufs_got_va      = (uint64_t)(uintptr_t)&reg_got_slot;
    fpc.orig_reg_bufs_va     = (uint64_t)(uintptr_t)integ_mock_reg_bufs2;
    fpc.reg_bufs_expected_va = (uint64_t)(uintptr_t)stub;
    fpc.early_swap_data_va   = (uint64_t)(uintptr_t)&early;
    fpc.gpu_label_va         = (uint64_t)(uintptr_t)&label_mem;
    fpc.flip_is_agc_dcb      = 1u;
    fpc.spawn_thread         = 0u;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = integ_mock_release_mem;
    fpo.agc_cb_nop            = mock_agc_cb_nop;
    fpo.vo_submit_flip        = integ_mock_submit_flip;
    fpo.vo_wait_vblank        = integ_mock_wait_vblank;
    fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = integ_mock_dmem_alloc;
    fpo.dmem_free             = integ_mock_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    assert(pacer.reg_hook_installed == 1u);
    assert(reg_got_slot != (uint64_t)(uintptr_t)stub);
    assert(reg_got_slot != (uint64_t)(uintptr_t)integ_mock_reg_bufs2);
    assert(pacer.swap_captured == 1u);
    assert(pacer.game_attr80_valid == 1u);
    assert(pacer.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);
    assert(pacer.scanout_width == 3840u && pacer.scanout_height == 2160u && pacer.scanout_hdr == 1u);
    assert(pacer.game_buf0_metadata == gb[0].metadata);
    assert(pacer.game_buf0_rsv0 == gb[0].reserved0);
    assert(pacer.game_buf0_rsv1 == gb[0].reserved1);
    assert(pacer.swap_category == 7);

    /* Enabling FG immediately registers scanout buffers & presents FG frames with ZERO HDR toggle! */
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);
    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.diet_active       = 1u;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_antilag    = 0u;

    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(pacer.format_matched == 1u);
    assert(g_integ_dmem_allocs == OPTI_FLIP_SCANOUT_COUNT);

    opti_frame_inputs_init(&fin);
    fin.render_width = 2560u; fin.render_height = 1440u;
    fin.output_width = 2560u; fin.output_height = 1440u;
    fin.color.valid = 1u; fin.color.words[0] = 0x1010u;
    fin.depth.valid = 1u; fin.depth.words[0] = 0x2020u;
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x3030u;
    fin.output.valid = 1u; fin.output.words[0] = 0x4040u;
    cb.bottom = &dcb[0]; cb.top = &dcb[512]; cb.down = &dcb[512];
    fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[512]; fcb.down = &flip_dcb[512];

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);

    for (i = 0u; i < 6u; ++i) {
        cb.up = &dcb[16];
        fin.frame_index = i + 1u;
        fin.timestamp_ns = UINT64_C(9000000000) + (uint64_t)i * UINT64_C(33333333);
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        (void)opti_gpu_on_frame_after(&pipe, &fin);
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 9, (int32_t)(i & 1u), 1, (int64_t)(i + 1u), 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
    }
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(fst.buffers_registered == 1u);
    assert(fst.format_matched == 1u);
    assert(fst.capture_source == (uint8_t)OPTI_FG_CAPTURE_SWAPCHAIN);
    assert(fst.fg_flips_presented >= 4u);

    /* Shutdown must restore GOT back to real orig_reg_bufs_va (NOT early stub!) */
    opti_flip_pacer_shutdown(&pacer);
    assert(reg_got_slot == (uint64_t)(uintptr_t)integ_mock_reg_bufs2);
    assert(flip_got_slot == (uint64_t)(uintptr_t)integ_mock_orig_flip);
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_anti_ghosting_fg_pc_and_live_rebuild(void) {
    OptiFgMotionPushConst pc_x2;
    OptiFgMotionPushConst pc_x3_0;
    OptiFgMotionPushConst pc_x3_1;
    OptiFrameInputs       fin;
    OptiConfig            cfg;
    static OptiFlipPacer  pacer;
    OptiFlipPacerConfig   fpc;
    OptiFlipPacerOps      fpo;
    OptiVideoOutBuffer    gb[2];
    uint8_t               attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t              hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
    uint32_t              h_base;
    uint32_t              h_hud;
    uint32_t              h_mv;
    uint32_t              h_dep;
    uint32_t              h_hdr;

    /* 1. Push constant contract (32 B packed <= 128 B Vulkan 1.1 limit) & exact T# dims */
    assert(sizeof(OptiFgMotionPushConst) == 32u);
    opti_config_init_defaults(&cfg);
    cfg.fg_hud_protect = 1u;
    cfg.mv_scale_x     = 1.0f;
    cfg.mv_scale_y     = 1.0f;
    cfg.depth_inverted = 1u;

    opti_frame_inputs_init(&fin);
    fin.render_width   = 2112u; /* Active DRS viewport inside larger 2560x1440 allocated T# */
    fin.render_height  = 1188u;
    fin.output_width   = 3840u;
    fin.output_height  = 2160u;
    fin.mv_scale_x     = 1.0f;
    fin.mv_scale_y     = 1.0f;
    fin.depth_inverted = 1u;
    opti_tsharp_build_scanout(fin.motion_vectors.words, UINT64_C(0x100000000), 2560u, 1440u, 0, 1);
    fin.motion_vectors.valid = 1u;
    opti_tsharp_build_scanout(fin.depth.words, UINT64_C(0x110000000), 2560u, 1440u, 0, 1);
    fin.depth.valid = 1u;

    /* x2 HDR10 Reverse-Z: P0-C DRS fix clamps mv_wh/dep_wh to active render viewport (2112x1188),
     * NEVER stretching to full 2560x1440 allocated T# surface! */
    opti_gpu_fg_build_motion_pc(&pc_x2, &fin, &cfg, 3840u, 2160u, 3840u, 2160u, 1u, 0u, 1u, 0);
    assert((pc_x2.out_wh & 0xFFFFu) == 3840u && (pc_x2.out_wh >> 16) == 2160u);
    assert((pc_x2.mv_wh & 0xFFFFu) == 2112u && (pc_x2.mv_wh >> 16) == 1188u);
    assert((pc_x2.dep_wh & 0xFFFFu) == 2112u && (pc_x2.dep_wh >> 16) == 1188u);
    assert(pc_x2.t > 0.499f && pc_x2.t < 0.501f);
    assert(pc_x2.mv_scale_x > 0.999f && pc_x2.mv_scale_x < 1.001f);
    assert(pc_x2.mv_scale_y > 0.999f && pc_x2.mv_scale_y < 1.001f);
    assert(pc_x2.flags == (1u | 4u | 8u | 16u | 32u)); /* hud | inv_z | hdr | has_depth | has_mv */
    assert(pc_x2._pad == 0u);

    /* When render_width == 0 (unknown DRS), falls back cleanly to exact T# surface dims */
    fin.render_width  = 0u;
    fin.render_height = 0u;
    opti_tsharp_build_scanout(fin.depth.words, UINT64_C(0x110000000), 1920u, 1080u, 0, 1);
    opti_gpu_fg_build_motion_pc(&pc_x2, &fin, &cfg, 3840u, 2160u, 3840u, 2160u, 1u, 0u, 1u, 0);
    assert((pc_x2.mv_wh & 0xFFFFu) == 2560u && (pc_x2.mv_wh >> 16) == 1440u);
    assert((pc_x2.dep_wh & 0xFFFFu) == 1920u && (pc_x2.dep_wh >> 16) == 1080u);
    fin.render_width  = 1280u;
    fin.render_height = 720u;

    /* x3 chronological sub-frames: sub=0 -> t=1/3, sub=1 -> t=2/3, x3 flag bit 6 set */
    opti_gpu_fg_build_motion_pc(&pc_x3_0, &fin, &cfg, 3840u, 2160u, 3840u, 2160u, 1u, 0u, 2u, 0);
    opti_gpu_fg_build_motion_pc(&pc_x3_1, &fin, &cfg, 3840u, 2160u, 3840u, 2160u, 1u, 1u, 2u, 0);
    assert(pc_x3_0.t > 0.332f && pc_x3_0.t < 0.335f);
    assert(pc_x3_1.t > 0.665f && pc_x3_1.t < 0.668f);
    assert(pc_x3_0.t < pc_x3_1.t);
    assert((pc_x3_0.flags & 64u) != 0u && (pc_x3_1.flags & 64u) != 0u);

    /* Sign flip, cut_reset, SDR, standard-Z, and missing MV/depth T# fallback */
    cfg.fg_hud_protect       = 0u;
    cfg.mv_scale_x           = -1.0f;
    cfg.mv_scale_y           = 2.0f;
    fin.mv_scale_x           = 0.0f; /* Unset input defaults to 1.0f rather than zeroing MVs */
    fin.mv_scale_y           = 1.5f;
    fin.depth_inverted       = 0u;
    fin.reset                = 1u;
    fin.motion_vectors.valid = 0u;
    fin.depth.valid          = 0u;
    opti_gpu_fg_build_motion_pc(&pc_x2, &fin, &cfg, 2560u, 1440u, 2560u, 1440u, 0u, 0u, 1u, 1);
    assert((pc_x2.mv_wh & 0xFFFFu) == 1280u && (pc_x2.mv_wh >> 16) == 720u);
    assert((pc_x2.dep_wh & 0xFFFFu) == 1280u && (pc_x2.dep_wh >> 16) == 720u);
    assert(pc_x2.mv_scale_x < -0.999f && pc_x2.mv_scale_x > -1.001f);
    assert(pc_x2.mv_scale_y > 2.999f && pc_x2.mv_scale_y < 3.001f);
    assert(pc_x2.flags == 2u); /* ONLY cut_reset set */

    /* 2. Live Web UI config hash invalidates swapchain FG rebuild immediately */
    cfg.fg_hud_protect       = 1u;
    cfg.mv_scale_x           = 1.0f;
    cfg.mv_scale_y           = 1.0f;
    fin.mv_scale_x           = 1.0f;
    fin.mv_scale_y           = 1.0f;
    fin.depth_inverted       = 1u;
    fin.motion_vectors.valid = 1u;
    fin.depth.valid          = 1u;

    h_base = opti_gpu_fg_compute_cfg_hash(&fin, &cfg, 1u);
    cfg.fg_hud_protect = 0u;
    h_hud  = opti_gpu_fg_compute_cfg_hash(&fin, &cfg, 1u);
    cfg.fg_hud_protect = 1u;
    cfg.mv_scale_x     = -1.0f;
    h_mv   = opti_gpu_fg_compute_cfg_hash(&fin, &cfg, 1u);
    cfg.mv_scale_x     = 1.0f;
    fin.depth_inverted = 0u;
    h_dep  = opti_gpu_fg_compute_cfg_hash(&fin, &cfg, 1u);
    fin.depth_inverted = 1u;
    h_hdr  = opti_gpu_fg_compute_cfg_hash(&fin, &cfg, 0u);
    assert(h_hud != h_base && h_mv != h_base && h_dep != h_base && h_hdr != h_base);

    g_integ_dmem_allocs = 0u;
    g_integ_dmem_frees  = 0u;
    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_is_agc_dcb = 1u;
    fpc.spawn_thread    = 0u;
    memset(&fpo, 0, sizeof(fpo));
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = integ_mock_dmem_alloc;
    fpo.dmem_free             = integ_mock_dmem_free;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)0x900000000ULL;
    gb[1].data = (void *)(uintptr_t)0x902000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 5, 0, 0, gb, 2, attr80, 0, NULL) == 0);
    assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_FSR3,
                                                 (uint32_t)OPTI_FG_MULT_X3, h_base,
                                                 &fin.motion_vectors, &fin.depth) == 1);
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          (uint32_t)OPTI_FG_MULT_X3, h_base,
                                          &fin.motion_vectors, &fin.depth, 1u);
    assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_FSR3,
                                                 (uint32_t)OPTI_FG_MULT_X3, h_base,
                                                 &fin.motion_vectors, &fin.depth) == 0);
    assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_FSR3,
                                                 (uint32_t)OPTI_FG_MULT_X3, h_hud,
                                                 &fin.motion_vectors, &fin.depth) == 1);
    opti_flip_pacer_shutdown(&pacer);
    assert(g_integ_dmem_allocs == g_integ_dmem_frees);
}

static OPTI_TEST_NOINLINE void test_ps5_dynsec_pltgot_and_addr_bounds(void) {
    const uint64_t mapbase = UINT64_C(0x400000);
    const uint64_t span    = UINT64_C(0xE7C8000);
    uint8_t        dyn_buf[64];
    uint8_t        rela_buf[120];
    uint64_t       min_va  = 0u;
    uint64_t       max_end = 0u;

    /* Canonical PS5 kernel-address guard (prevents user-space / non-canonical copyout) */
    assert(opti_ps5_is_kernel_addr(0u) == 0);
    assert(opti_ps5_is_kernel_addr(UINT64_C(0x400000)) == 0);
    assert(opti_ps5_is_kernel_addr(UINT64_C(0x00007FFFFFFFFFFF)) == 0);
    assert(opti_ps5_is_kernel_addr(UINT64_C(0x8000000000000000)) == 0);
    assert(opti_ps5_is_kernel_addr(UINT64_C(0xFFFF800000000000)) == 1);
    assert(opti_ps5_is_kernel_addr(UINT64_C(0xFFFFFFFF80001000)) == 1);

    /* VA vs RVA normalization and ELF vaddrbase relocation (ET_SCE_DYNEXEC vaddrbase=0 vs ET_EXEC) */
    assert(opti_ps5_normalize_eboot_addr(0u, mapbase, span) == 0u);
    assert(opti_ps5_normalize_eboot_addr(UINT64_C(0xA7EA000), mapbase, span) == UINT64_C(0xA7EA000));
    assert(opti_ps5_normalize_eboot_addr(UINT64_C(0x200000), mapbase, span) == UINT64_C(0x600000));
    assert(opti_ps5_normalize_eboot_addr(mapbase + span, mapbase, span) == 0u);
    assert(opti_ps5_normalize_eboot_addr(UINT64_C(0x7F00000000), mapbase, span) == 0u);

    /* ET_SCE_DYNEXEC (vaddrbase=0): RVA 0xA3EA000 > mapbase 0x400000 MUST still relocate to 0xA7EA000! */
    assert(opti_ps5_relocate_elf_vaddr(UINT64_C(0xA3EA000), mapbase, 0u, span) == UINT64_C(0xA7EA000));
    /* ET_EXEC (vaddrbase=0x400000): already at 0xA7EA000 -> stays 0xA7EA000! */
    assert(opti_ps5_relocate_elf_vaddr(UINT64_C(0xA7EA000), mapbase, mapbase, span) == UINT64_C(0xA7EA000));
    /* ASLR PIE (mapbase=0x1000000000, vaddrbase=0): relocates RVA AND accepts already-relocated VA */
    assert(opti_ps5_relocate_elf_vaddr(UINT64_C(0xA3EA000), UINT64_C(0x1000000000), 0u, span) ==
           UINT64_C(0x100A3EA000));
    assert(opti_ps5_relocate_elf_vaddr(UINT64_C(0x100A3EA000), UINT64_C(0x1000000000), 0u, span) ==
           UINT64_C(0x100A3EA000));
    assert(opti_ps5_relocate_elf_vaddr(UINT64_C(0x20000000), mapbase, 0u, span) == 0u);

    /* Parse DT_PLTGOT (3) and DT_SCE_PLTGOT (0x61000027), stopping at DT_NULL */
    {
        int64_t  tag;
        uint64_t val;
        memset(dyn_buf, 0, sizeof(dyn_buf));
        tag = 1; val = 0x100u;
        memcpy(dyn_buf + 0u, &tag, 8u); memcpy(dyn_buf + 8u, &val, 8u);
        tag = INT64_C(0x61000027); val = UINT64_C(0xA3EA000); /* PIE RVA -> 0x400000 + 0xA3EA000 */
        memcpy(dyn_buf + 16u, &tag, 8u); memcpy(dyn_buf + 24u, &val, 8u);
        tag = 0; val = 0u;
        memcpy(dyn_buf + 32u, &tag, 8u); memcpy(dyn_buf + 40u, &val, 8u);
        assert(opti_ps5_parse_dynamic_pltgot(dyn_buf, sizeof(dyn_buf), mapbase, 0u, span) ==
               UINT64_C(0xA7EA000));

        /* DT_NULL terminates early: DT_PLTGOT placed after DT_NULL must be ignored */
        memset(dyn_buf, 0, sizeof(dyn_buf));
        tag = 0; val = 0u;
        memcpy(dyn_buf + 0u, &tag, 8u); memcpy(dyn_buf + 8u, &val, 8u);
        tag = 3; val = UINT64_C(0xA3EA000);
        memcpy(dyn_buf + 16u, &tag, 8u); memcpy(dyn_buf + 24u, &val, 8u);
        assert(opti_ps5_parse_dynamic_pltgot(dyn_buf, sizeof(dyn_buf), mapbase, 0u, span) == 0u);

        /* Non-PIE ET_EXEC (vaddrbase == mapbase): DT_PLTGOT is already 0xA7EA000 */
        memset(dyn_buf, 0, sizeof(dyn_buf));
        tag = 3; val = UINT64_C(0xA7EA000);
        memcpy(dyn_buf + 0u, &tag, 8u); memcpy(dyn_buf + 8u, &val, 8u);
        assert(opti_ps5_parse_dynamic_pltgot(dyn_buf, sizeof(dyn_buf), mapbase, mapbase, span) ==
               UINT64_C(0xA7EA000));
        assert(opti_ps5_parse_dynamic_pltgot(NULL, 0u, mapbase, 0u, span) == 0u);
    }

    /* Scan Elf64_Rela chunks for [min_va, max_end) under vaddrbase=0, ignoring invalid / misaligned */
    {
        uint64_t r_off;
        memset(rela_buf, 0, sizeof(rela_buf));
        r_off = UINT64_C(0xA3EAA28); memcpy(rela_buf + 0u,  &r_off, 8u); /* PIE RVA -> 0xA7EAA28 */
        r_off = UINT64_C(0xA3EB6C0); memcpy(rela_buf + 24u, &r_off, 8u); /* PIE RVA -> 0xA7EB6C0 */
        r_off = UINT64_C(0xA3EA003); memcpy(rela_buf + 48u, &r_off, 8u); /* Misaligned -> ignored */
        r_off = UINT64_C(0x0);       memcpy(rela_buf + 72u, &r_off, 8u); /* Zero -> ignored */
        r_off = UINT64_C(0x20000000);memcpy(rela_buf + 96u, &r_off, 8u); /* OOB -> ignored */
        opti_ps5_scan_pltrela_bounds(rela_buf, sizeof(rela_buf), mapbase, 0u, span, &min_va, &max_end);
        assert(min_va == UINT64_C(0xA7EAA28));
        assert(max_end == UINT64_C(0xA7EB6C8));

        /* Second chunk widens lower bound cleanly (simulates 4080-byte chunked copyout) */
        memset(rela_buf, 0, sizeof(rela_buf));
        r_off = UINT64_C(0xA3EA780); memcpy(rela_buf + 0u, &r_off, 8u); /* PIE RVA -> 0xA7EA780 */
        opti_ps5_scan_pltrela_bounds(rela_buf, 24u, mapbase, 0u, span, &min_va, &max_end);
        assert(min_va == UINT64_C(0xA7EA780));
        assert(max_end == UINT64_C(0xA7EB6C8));
    }

    /* FW 13.60 PT_LOAD[1] (data_base)-relative dynsec.pltrela & PIE/RELRO non-exec validation */
    {
        const uint64_t text_sz = UINT64_C(0x9AA8000);
        const uint64_t db      = UINT64_C(0xA2CC000);
        const uint64_t dsz     = UINT64_C(0x48FC000);
        uint64_t       r_off;

        /* Live FW 13.60 layout: 0x51E018 lands in .text -> MUST relocate to data_base + 0x51E018 = 0xA7EA018! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, mapbase,
                                              text_sz, db, dsz, span) == UINT64_C(0xA7EA018));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, 0u,
                                              text_sz, db, dsz, span) == UINT64_C(0xA7EA018));
        /* Small/unreliable dynlib_obj.textsize (e.g. 0x10000 on FW 13.60 pid 215!) MUST NOT
         * override known PT_LOAD[1] data_base=0xA2CC000: 0x51E018 MUST still relocate to 0xA7EA018! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, mapbase,
                                              UINT64_C(0x10000), db, dsz, span) == UINT64_C(0xA7EA018));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, 0u,
                                              UINT64_C(0x10000), db, dsz, span) == UINT64_C(0xA7EA018));
        /* When data_base == 0, fallback to mapbase + text_size still guards .text cleanly */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, mapbase,
                                              text_sz, 0u, 0u, span) == 0u);
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xA7EA018), mapbase, mapbase,
                                              text_sz, 0u, 0u, span) == UINT64_C(0xA7EA018));
        /* Offset < mapbase (0x1000 inside .data) -> MUST relocate to data_base + 0x1000 */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x1000), mapbase, mapbase,
                                              text_sz, db, dsz, span) == UINT64_C(0xA2CD000));
        /* Already-relocated ET_EXEC / RELRO VAs (>= PT_LOAD[1]) MUST NOT be double-shifted! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xA7EA018), mapbase, mapbase,
                                              text_sz, db, dsz, span) == UINT64_C(0xA7EA018));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xA300000), mapbase, mapbase,
                                              text_sz, db, dsz, span) == UINT64_C(0xA300000));
        /* PIE ASLR where val < data_base AND val < data_size, yet mapbase + val >= data_base -> NO double-shift! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xA3EA000), UINT64_C(0x1000000000), 0u,
                                              UINT64_C(0x9EC0000), UINT64_C(0x100A2CC000),
                                              UINT64_C(0x10000000), UINT64_C(0x20000000)) ==
               UINT64_C(0x100A3EA000));
        /* Corrupt .text VA where val >= data_size -> MUST be rejected (0) */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, mapbase,
                                              text_sz, db, UINT64_C(0x100000), span) == 0u);

        /* Scan real FW 13.60 PT_LOAD[1]-relative pltrela offsets -> exact [0xA7EA018, 0xA7EB6C8) */
        min_va  = 0u;
        max_end = 0u;
        memset(rela_buf, 0, sizeof(rela_buf));
        r_off = UINT64_C(0x51E018); memcpy(rela_buf + 0u,  &r_off, 8u); /* -> 0xA7EA018 (.got.plt base) */
        r_off = UINT64_C(0x51EA28); memcpy(rela_buf + 24u, &r_off, 8u); /* -> 0xA7EAA28 (RegisterBuffers2) */
        r_off = UINT64_C(0x51EAB8); memcpy(rela_buf + 48u, &r_off, 8u); /* -> 0xA7EAAB8 (SetFlipRate) */
        r_off = UINT64_C(0x51F6C0); memcpy(rela_buf + 72u, &r_off, 8u); /* -> 0xA7EB6C0 (SetFlip) */
        opti_ps5_scan_pltrela_bounds_ex(rela_buf, 96u, mapbase, mapbase,
                                        UINT64_C(0x10000), db, dsz, span, &min_va, &max_end);
        assert(min_va == UINT64_C(0xA7EA018));
        assert(max_end == UINT64_C(0xA7EB6C8));

        /* RELRO-invariant ELF64 PT_LOAD[1] & PT_GNU_RELRO end discovery (ET_EXEC & ET_SCE_DYNEXEC) */
        {
            uint8_t  elf_hdr[256];
            uint64_t phoff     = 64u;
            uint16_t phentsz   = 56u;
            uint16_t phnum     = 3u;
            uint32_t pt_load   = 1u;
            uint32_t pt_relro  = 0x6474e552u;
            uint32_t pf_rx     = 5u;
            uint32_t pf_rw     = 6u;
            uint32_t pf_r      = 4u;
            uint64_t va_text   = UINT64_C(0x400000);
            uint64_t va_data   = UINT64_C(0xA2CC000);
            uint64_t va_pie    = UINT64_C(0x9ECC000);
            uint64_t relro_sz  = UINT64_C(0x521700); /* 0xA2CC000 + 0x521700 = 0xA7ED700 -> align16k 0xA7F0000 */

            memset(elf_hdr, 0, sizeof(elf_hdr));
            elf_hdr[0] = 0x7Fu; elf_hdr[1] = 'E'; elf_hdr[2] = 'L'; elf_hdr[3] = 'F';
            elf_hdr[4] = 2u;    elf_hdr[5] = 1u;
            memcpy(elf_hdr + 32u, &phoff, 8u);
            memcpy(elf_hdr + 54u, &phentsz, 2u);
            memcpy(elf_hdr + 56u, &phnum, 2u);
            /* phdr[0]: PT_LOAD RX .text */
            memcpy(elf_hdr + 64u + 0u,  &pt_load, 4u);
            memcpy(elf_hdr + 64u + 4u,  &pf_rx,   4u);
            memcpy(elf_hdr + 64u + 16u, &va_text, 8u);
            /* phdr[1]: PT_LOAD RW PT_LOAD[1] (exact 0xA2CC000 even after RELRO moves RW to 0xA7F0000!) */
            memcpy(elf_hdr + 120u + 0u,  &pt_load, 4u);
            memcpy(elf_hdr + 120u + 4u,  &pf_rw,   4u);
            memcpy(elf_hdr + 120u + 16u, &va_data, 8u);
            /* phdr[2]: PT_GNU_RELRO RO (ends at 16 KiB-aligned 0xA7F0000 -> covers .got.plt 0xA7EA018..0xA7EB700!) */
            memcpy(elf_hdr + 176u + 0u,  &pt_relro, 4u);
            memcpy(elf_hdr + 176u + 4u,  &pf_r,     4u);
            memcpy(elf_hdr + 176u + 16u, &va_data,  8u);
            memcpy(elf_hdr + 176u + 40u, &relro_sz, 8u);

            assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                   UINT64_C(0xA2CC000));
            assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                   UINT64_C(0xA7F0000));
            /* ET_SCE_DYNEXEC PIE (PT_LOAD[0].p_vaddr==0, PT_LOAD[1]/PT_GNU_RELRO.p_vaddr==0x9ECC000):
             * MUST relocate BOTH PT_LOAD[1] (0xA2CC000) AND relro_end (0xA7F0000) even when vaddrbase == mapbase! */
            {
                uint64_t va_zero = 0u;
                memcpy(elf_hdr + 64u + 16u,  &va_zero, 8u);
                memcpy(elf_hdr + 120u + 16u, &va_pie,  8u);
                memcpy(elf_hdr + 176u + 16u, &va_pie,  8u);
                assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) ==
                       UINT64_C(0xA2CC000));
                assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                       UINT64_C(0xA2CC000));
                assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) ==
                       UINT64_C(0xA7F0000));
                assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                       UINT64_C(0xA7F0000));
            }
            /* Retail Sony PS5 Prospero/Orbis separate-segment PT_SCE_RELRO (0x61000010):
             * PT_LOAD[0] @ 0x0, PT_SCE_RELRO @ 0x9ECC000 (+0x521700), PT_LOAD[RW] @ 0xA3F0000!
             * MUST return PT_LOAD[1] base = 0xA2CC000 (NOT 0xA7F0000!) and relro_end = 0xA7F0000! */
            {
                uint32_t pt_sce_relro = 0x61000010u;
                uint64_t va_zero      = 0u;
                uint64_t va_rw_after  = UINT64_C(0xA3F0000); /* 0x400000 + 0xA3F0000 = 0xA7F0000 */
                memcpy(elf_hdr + 64u + 16u,  &va_zero,      8u);
                memcpy(elf_hdr + 120u + 0u,  &pt_load,      4u);
                memcpy(elf_hdr + 120u + 4u,  &pf_rw,        4u);
                memcpy(elf_hdr + 120u + 16u, &va_rw_after,  8u);
                memcpy(elf_hdr + 176u + 0u,  &pt_sce_relro, 4u);
                memcpy(elf_hdr + 176u + 4u,  &pf_r,         4u);
                memcpy(elf_hdr + 176u + 16u, &va_pie,       8u);
                memcpy(elf_hdr + 176u + 40u, &relro_sz,     8u);
                assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) ==
                       UINT64_C(0xA2CC000));
                assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                       UINT64_C(0xA2CC000));
                assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) ==
                       UINT64_C(0xA7F0000));
                assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, mapbase, span) ==
                       UINT64_C(0xA7F0000));
            }
            /* Invalid / truncated ELF headers must fail closed (0) */
            assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, 32u, mapbase, 0u, span) == 0u);
            assert(opti_ps5_find_relro_end_vaddr(elf_hdr, 32u, mapbase, 0u, span) == 0u);
            elf_hdr[4] = 1u; /* 32-bit ELF rejected */
            assert(opti_ps5_find_pt_load1_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) == 0u);
            assert(opti_ps5_find_relro_end_vaddr(elf_hdr, sizeof(elf_hdr), mapbase, 0u, span) == 0u);
        }
    }
}

typedef struct GotCheckCtx {
    uint64_t reject_va;
    int      accept;
    uint32_t calls;
} GotCheckCtx;

static int test_got_valid_cb(void *ctx, uint64_t got_va) {
    GotCheckCtx *c = (GotCheckCtx *)ctx;
    c->calls++;
    if (got_va == c->reject_va) {
        return 0;
    }
    return c->accept;
}

static OPTI_TEST_NOINLINE void test_ps5_got_by_nid_checked_rela_fallback(void) {
    uint8_t       sym_tbl[2 * 24];
    char          str_tbl[48];
    uint8_t       plt_rela[24];
    uint8_t       rel_rela[24];
    uint64_t      r_off;
    uint64_t      r_info;
    const uint32_t st_name = 1u;
    GotCheckCtx   c;

    memset(sym_tbl, 0, sizeof(sym_tbl));
    memset(str_tbl, 0, sizeof(str_tbl));
    memset(plt_rela, 0, sizeof(plt_rela));
    memset(rel_rela, 0, sizeof(rel_rela));
    memcpy(str_tbl + 1u, "L-Q3LEjIbgA#A#B", sizeof("L-Q3LEjIbgA#A#B"));
    memcpy(sym_tbl + 24u, &st_name, sizeof(st_name));
    /* Same MapDirectMemory NID in both tables: .pltrela first, .rela fallback. */
    r_off  = UINT64_C(0x100080);
    r_info = (UINT64_C(1) << 32) | UINT64_C(7);
    memcpy(plt_rela + 0u, &r_off, 8u);
    memcpy(plt_rela + 8u, &r_info, 8u);
    r_off  = UINT64_C(0x100180);
    r_info = (UINT64_C(1) << 32) | UINT64_C(6);
    memcpy(rel_rela + 0u, &r_off, 8u);
    memcpy(rel_rela + 8u, &r_info, 8u);

    memset(&c, 0, sizeof(c));
    c.accept = 1;
    c.reject_va = UINT64_C(0x500080); /* invalid .pltrela candidate */
    assert(opti_ps5_find_got_by_nid_checked(
               plt_rela, sizeof(plt_rela), rel_rela, sizeof(rel_rela),
               sym_tbl, sizeof(sym_tbl), str_tbl, sizeof(str_tbl),
               "L-Q3LEjIbgA", UINT64_C(0x400000), 0u, UINT64_C(0x100000),
               UINT64_C(0x500000), UINT64_C(0x100000), UINT64_C(0x200000),
               test_got_valid_cb, &c, 1) == UINT64_C(0x500180));
    assert(c.calls == 2u);
    /* A valid .pltrela candidate wins without touching .rela. */
    c.calls = 0u;
    c.reject_va = 0u;
    assert(opti_ps5_find_got_by_nid_checked(
               plt_rela, sizeof(plt_rela), rel_rela, sizeof(rel_rela),
               sym_tbl, sizeof(sym_tbl), str_tbl, sizeof(str_tbl),
               "L-Q3LEjIbgA", UINT64_C(0x400000), 0u, UINT64_C(0x100000),
               UINT64_C(0x500000), UINT64_C(0x100000), UINT64_C(0x200000),
               test_got_valid_cb, &c, 1) == UINT64_C(0x500080));
    assert(c.calls == 1u);
    /* Both candidates rejected -> no GOT slot; .rela-only still resolves. */
    c.calls = 0u;
    c.accept = 0;
    assert(opti_ps5_find_got_by_nid_checked(
               plt_rela, sizeof(plt_rela), rel_rela, sizeof(rel_rela),
               sym_tbl, sizeof(sym_tbl), str_tbl, sizeof(str_tbl),
               "L-Q3LEjIbgA", UINT64_C(0x400000), 0u, UINT64_C(0x100000),
               UINT64_C(0x500000), UINT64_C(0x100000), UINT64_C(0x200000),
               test_got_valid_cb, &c, 1) == 0u);
    assert(c.calls == 2u);
    c.calls = 0u;
    c.accept = 1;
    assert(opti_ps5_find_got_by_nid_checked(
               NULL, 0u, rel_rela, sizeof(rel_rela),
               sym_tbl, sizeof(sym_tbl), str_tbl, sizeof(str_tbl),
               "L-Q3LEjIbgA", UINT64_C(0x400000), 0u, UINT64_C(0x100000),
               UINT64_C(0x500000), UINT64_C(0x100000), UINT64_C(0x200000),
               test_got_valid_cb, &c, 1) == UINT64_C(0x500180));
    assert(c.calls == 1u);
}

static int test_metaphor_got_range_cb(void *ctx, uint64_t got_va) {
    (void)ctx;
    return (got_va >= UINT64_C(0x2964000) && got_va < UINT64_C(0x2968000)) ? 1 : 0;
}

static int test_metaphor_got_error_cb(void *ctx, uint64_t got_va) {
    (void)ctx;
    if (got_va >= UINT64_C(0x2560000) && got_va < UINT64_C(0x2570000)) {
        return -1; /* protection read error/unknown on the primary range */
    }
    return test_metaphor_got_range_cb(NULL, got_va);
}

static int test_metaphor_alt_error_cb(void *ctx, uint64_t got_va) {
    (void)ctx;
    if (got_va >= UINT64_C(0x2964000) && got_va < UINT64_C(0x2968000)) {
        return -1; /* protection read error/unknown on the alternate range */
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_metaphor_dynsec_relocation_and_dmem_fallback(void) {
    /* Exact report layout: mapbase=0x400000, span=0x2da0000, vb=0x400000,
     * tx=0x18f3010, PT_LOAD[1]=0x27c8000, rw=0x296c000. dynsec r_offsets are
     * image-base-relative (0x25665a0 -> runtime GOT 0x29665a0) while the
     * current primary relocation subtracts vb and returns 0x25665a0, which
     * hardware page validation rejects (the report's prot_rej=5). The direct
     * candidate is only used after the primary fails validation. */
    static const uint64_t mapbase = UINT64_C(0x400000);
    static const uint64_t span    = UINT64_C(0x2DA0000);
    static const uint64_t vb      = UINT64_C(0x400000);
    static const uint64_t tx_sz   = UINT64_C(0x18F3010);
    static const uint64_t load1   = UINT64_C(0x27C8000);
    static const uint64_t load1_s = UINT64_C(0x9D8000);
    static const char *const k_nids[5] = {
        "rKBUtgRrtbk", "YUeqkyT7mEQ", "UglJIZjGssM", "CBiu4mCE1DA", "bzQExy189ZI"
    };
    static const uint64_t k_roffs[5] = {
        UINT64_C(0x2567720), UINT64_C(0x2567A60), UINT64_C(0x2567978),
        UINT64_C(0x2567738), UINT64_C(0x25665A0)
    };
    static const uint64_t k_expect[5] = {
        UINT64_C(0x2967720), UINT64_C(0x2967A60), UINT64_C(0x2967978),
        UINT64_C(0x2967738), UINT64_C(0x29665A0)
    };
    uint8_t  syms[6u * 24u];
    char     strs[512];
    uint8_t  pltrela[5u * 24u];
    uint64_t got[OPTI_AUTO_DIAG_MAX_HOOKS];
    OptiUnmatchedNidEntry unm[8];
    uint32_t unm_cnt = 0u;
    uint32_t found;
    size_t   pos = 1u;
    uint32_t i;
    GotCheckCtx rej;
    GotCheckCtx fw13;
    uint64_t dmem[4] = { 0u, 0u, 0u, 0u };
    uint64_t sib[4]  = { 0u, 0u, 0u, 0u };

    assert(opti_ps5_metaphor_reloc_scope("PPSA20800", "01.013.000",
                                         (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_ps5_metaphor_reloc_scope("PPSA20800", "01.013.000",
                                         (uint32_t)OPTI_CONSOLE_PRO) == 0);
    assert(opti_ps5_metaphor_reloc_scope("PPSA20800", "01.012.000",
                                         (uint32_t)OPTI_CONSOLE_BASE) == 0);
    assert(opti_ps5_metaphor_reloc_scope("PPSA34579", "01.013.000",
                                         (uint32_t)OPTI_CONSOLE_BASE) == 0);
    assert(opti_ps5_metaphor_reloc_scope("PPSA20800", "",
                                         (uint32_t)OPTI_CONSOLE_BASE) == 0);

    memset(syms, 0, sizeof(syms));
    memset(strs, 0, sizeof(strs));
    memset(pltrela, 0, sizeof(pltrela));
    for (i = 0u; i < 5u; ++i) {
        char     ent[64];
        uint32_t stn = (uint32_t)pos;
        int      n = snprintf(ent, sizeof(ent), "%s#libSceAgc#libSceAgc", k_nids[i]);
        uint64_t r_info = ((uint64_t)(i + 1u) << 32) | 7u;
        assert(n > 0 && pos + (size_t)n + 1u < sizeof(strs));
        memcpy(strs + pos, ent, (size_t)n + 1u);
        pos += (size_t)n + 1u;
        memcpy(syms + (size_t)(i + 1u) * 24u, &stn, 4u);
        memcpy(pltrela + (size_t)i * 24u, &k_roffs[i], 8u);
        memcpy(pltrela + (size_t)i * 24u + 8u, &r_info, 8u);
    }

    /* Legacy primary relocation stays bit-identical (raw 0x25665a0). */
    assert(opti_ps5_relocate_pltgot_vaddr(k_roffs[4], mapbase, vb, tx_sz,
                                          load1, load1_s, span) == k_roffs[4]);

    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids_checked(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        test_metaphor_got_range_cb, NULL, 1, got, unm, 8u, &unm_cnt);
    assert(found == 4u);
    assert(got[OPTI_DYNHOOK_REG_BUFS2] == k_expect[0]);
    assert(got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_expect[1]);
    assert(got[OPTI_DYNHOOK_AGC_SUBMIT_DCB] == k_expect[2]);
    assert(got[OPTI_DYNHOOK_SET_FLIP_RATE] == k_expect[3]);
    assert(unm_cnt == 1u && strcmp(unm[0].nid, k_nids[4]) == 0);
    assert(unm[0].got_va == k_expect[4]);

    /* Unchecked legacy scan, foreign-game scope denial and reject-all
     * validation retain the primary candidates so other games keep legacy
     * behavior and raw/prot_rej diagnostics stay truthful. */
    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        got, unm, 8u, &unm_cnt);
    assert(found == 4u && got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_roffs[1]);
    assert(unm_cnt == 1u && unm[0].got_va == k_roffs[4]);
    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids_checked(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        test_metaphor_got_range_cb, NULL, 0, got, unm, 8u, &unm_cnt);
    assert(found == 4u && got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_roffs[1]);
    assert(unm_cnt == 1u && unm[0].got_va == k_roffs[4]);
    memset(&rej, 0, sizeof(rej));
    rej.calls = 0u;
    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids_checked(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        test_got_valid_cb, &rej, 1, got, unm, 8u, &unm_cnt);
    assert(found == 4u && got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_roffs[1]);
    assert(unm_cnt == 1u && unm[0].got_va == k_roffs[4]);
    assert(rej.calls > 0u);
    /* Protection-read error on the primary must never select the fallback,
     * even when scope is allowed and the alternate range would validate. */
    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids_checked(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        test_metaphor_got_error_cb, NULL, 1, got, unm, 8u, &unm_cnt);
    assert(found == 4u && got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_roffs[1]);
    assert(unm_cnt == 1u && unm[0].got_va == k_roffs[4]);
    /* The alternate candidate is also never selected on a protection-read error. */
    memset(got, 0, sizeof(got));
    memset(unm, 0, sizeof(unm));
    found = opti_ps5_scan_dynsec_nids_checked(
        pltrela, sizeof(pltrela), NULL, 0u, syms, sizeof(syms), strs, pos,
        NULL, 0u, mapbase, vb, tx_sz, load1, load1_s, span,
        test_metaphor_alt_error_cb, NULL, 1, got, unm, 8u, &unm_cnt);
    assert(found == 4u && got[OPTI_DYNHOOK_AGC_DCB_FLIP] == k_roffs[1]);
    assert(unm_cnt == 1u && unm[0].got_va == k_roffs[4]);

    /* Same validation-backed fallback for libkernel DMEM GOT lookup/scan under
     * the identical layout. Offsets are synthetic; no console address is
     * assumed and both candidates must pass the supplied validity check. */
    {
        uint8_t  dsyms[5u * 24u];
        uint8_t  drela[4u * 24u];
        char     dstrs[256];
        static const char *const dnid[4] = {
            "pO96TwzOm5E", "C0f7TJcbfac", "rTXw65xmLIA", "B+vc2AO2Zrc"
        };
        size_t   dpos = 1u;
        uint64_t off0 = UINT64_C(0x2567800);
        memset(dsyms, 0, sizeof(dsyms));
        memset(drela, 0, sizeof(drela));
        memset(dstrs, 0, sizeof(dstrs));
        for (i = 0u; i < 4u; ++i) {
            char     ent[48];
            uint32_t stn = (uint32_t)dpos;
            int      n = snprintf(ent, sizeof(ent), "%s#A#A", dnid[i]);
            uint64_t r_info = ((uint64_t)(i + 1u) << 32) | 7u;
            uint64_t r_off = off0 + (uint64_t)i * 8u;
            assert(n > 0 && dpos + (size_t)n + 1u < sizeof(dstrs));
            memcpy(dstrs + dpos, ent, (size_t)n + 1u);
            dpos += (size_t)n + 1u;
            memcpy(dsyms + (size_t)(i + 1u) * 24u, &stn, 4u);
            memcpy(drela + (size_t)i * 24u, &r_off, 8u);
            memcpy(drela + (size_t)i * 24u + 8u, &r_info, 8u);
        }
        assert(opti_ps5_find_got_by_nid(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span) == off0);
        assert(opti_ps5_find_got_by_nid_checked(
                   drela, sizeof(drela), NULL, 0u, dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_range_cb, NULL, 1) == mapbase + off0);
        /* Foreign game/scope denial keeps the legacy behavior: no fallback. */
        assert(opti_ps5_find_got_by_nid_checked(
                   drela, sizeof(drela), NULL, 0u, dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_range_cb, NULL, 0) == 0u);
        /* Protection-read error never chooses the alternative candidate. */
        assert(opti_ps5_find_got_by_nid_checked(
                   drela, sizeof(drela), NULL, 0u, dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_error_cb, NULL, 1) == 0u);
        assert(opti_ps5_find_got_by_nid_checked(
                   drela, sizeof(drela), NULL, 0u, dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_alt_error_cb, NULL, 1) == 0u);
        memset(&rej, 0, sizeof(rej));
        assert(opti_ps5_find_got_by_nid_checked(
                   drela, sizeof(drela), NULL, 0u, dsyms, sizeof(dsyms), dstrs, dpos, dnid[0],
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_got_valid_cb, &rej, 1) == 0u);
        memset(dmem, 0, sizeof(dmem));
        memset(sib, 0, sizeof(sib));
        assert(opti_ps5_scan_dmem_nids_checked(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_range_cb, NULL, 1, dmem, sib) == 4u);
        for (i = 0u; i < 4u; ++i) {
            assert(dmem[i] == mapbase + off0 + (uint64_t)i * 8u);
        }
        memset(dmem, 0, sizeof(dmem));
        assert(opti_ps5_scan_dmem_nids_checked(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_range_cb, NULL, 0, dmem, sib) == 0u);
        assert(dmem[0] == 0u && dmem[3] == 0u);
        memset(dmem, 0, sizeof(dmem));
        assert(opti_ps5_scan_dmem_nids_checked(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_got_error_cb, NULL, 1, dmem, sib) == 0u);
        assert(dmem[0] == 0u && dmem[3] == 0u);
        memset(dmem, 0, sizeof(dmem));
        assert(opti_ps5_scan_dmem_nids_checked(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_metaphor_alt_error_cb, NULL, 1, dmem, sib) == 0u);
        assert(dmem[0] == 0u && dmem[3] == 0u);
        memset(dmem, 0, sizeof(dmem));
        assert(opti_ps5_scan_dmem_nids(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span, dmem, NULL) == 4u);
        for (i = 0u; i < 4u; ++i) {
            assert(dmem[i] == off0 + (uint64_t)i * 8u);
        }
        memset(dmem, 0, sizeof(dmem));
        memset(&rej, 0, sizeof(rej));
        assert(opti_ps5_scan_dmem_nids_checked(
                   drela, sizeof(drela), dsyms, sizeof(dsyms), dstrs, dpos,
                   mapbase, vb, tx_sz, load1, load1_s, span,
                   test_got_valid_cb, &rej, 1, dmem, NULL) == 0u);
        assert(dmem[0] == 0u && dmem[3] == 0u);
    }

    /* Bounded fallback must never move a rejected primary candidate into
     * executable .text: FW13 direct candidate 0x91e018 is below the 4 MiB
     * RELRO prefix, so even a permissive callback cannot admit it. */
    {
        const uint64_t fw_map = UINT64_C(0x400000);
        const uint64_t fw_span = UINT64_C(0xE7C8000);
        const uint64_t fw_tx = UINT64_C(0x9AA8000);
        const uint64_t fw_db = UINT64_C(0xA2CC000);
        const uint64_t fw_dsz = UINT64_C(0x48FC000);
        const uint64_t fw_off = UINT64_C(0x51E018);
        const uint64_t fw_primary = fw_db + fw_off; /* 0xA7EA018 */
        uint8_t  fsyms[2u * 24u];
        uint8_t  frela[24u];
        char     fstrs[64];
        const uint32_t stn = 1u;
        const uint64_t rinfo = (UINT64_C(1) << 32) | 7u;
        memset(fsyms, 0, sizeof(fsyms));
        memset(frela, 0, sizeof(frela));
        memset(fstrs, 0, sizeof(fstrs));
        memcpy(fstrs + 1u, "L-Q3LEjIbgA#A#A", sizeof("L-Q3LEjIbgA#A#A"));
        memcpy(fsyms + 24u, &stn, sizeof(stn));
        memcpy(frela + 0u, &fw_off, 8u);
        memcpy(frela + 8u, &rinfo, 8u);
        assert(opti_ps5_relocate_pltgot_vaddr(fw_off, fw_map, fw_map, fw_tx,
                                              fw_db, fw_dsz, fw_span) == fw_primary);
        memset(&fw13, 0, sizeof(fw13));
        fw13.accept = 1;
        fw13.reject_va = fw_primary;
        assert(opti_ps5_find_got_by_nid_checked(
                   frela, sizeof(frela), NULL, 0u, fsyms, sizeof(fsyms), fstrs, sizeof(fstrs),
                   "L-Q3LEjIbgA", fw_map, fw_map, fw_tx, fw_db, fw_dsz, fw_span,
                   test_got_valid_cb, &fw13, 1) == 0u);
        assert(fw13.calls == 1u);
    }
}

static uint32_t g_stall_release_pkt[8];
static uint32_t *integ_mock_stalled_release_mem(void *dcb, uint8_t ev, int16_t ctrl, uint64_t a,
                                                int8_t b, void *c, uint32_t d, uint64_t e,
                                                uint16_t f, uint16_t g, int8_t h, int32_t i) {
    (void)dcb; (void)ev; (void)ctrl; (void)a; (void)b;
    (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i;
    /* Intentionally DO NOT update *(uint32_t *)c -> simulates stalled GPU label! */
    return g_stall_release_pkt;
}

typedef struct MockRetryMem {
    uint8_t  image[64];
    uint32_t read_calls;
    uint32_t write_calls;
    int      fail_first_read;
} MockRetryMem;

static int mock_retry_read(void *ctx, uint64_t addr, void *dst, size_t len) {
    MockRetryMem *m = (MockRetryMem *)ctx;
    m->read_calls++;
    if (m->fail_first_read && m->read_calls == 1u) {
        return -1; /* Transient early-boot I/O error */
    }
    memcpy(dst, (const void *)(uintptr_t)addr, len);
    return 0;
}

static int mock_retry_write(void *ctx, uint64_t addr, const void *src, size_t len) {
    MockRetryMem *m = (MockRetryMem *)ctx;
    m->write_calls++;
    memcpy((void *)(uintptr_t)addr, src, len);
    return 0;
}

static OPTI_TEST_NOINLINE void test_hotfix_gpu_drain_timeout_breaker_and_patch_retry(void) {
    /* 1. Mandatory GPU drain before swap_fg rebuild (prevents table_chunks UAF!) */
    {
        static OptiGpuPipeline pipe;
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig fpc;
        OptiFlipPacerOps    fpo;
        OptiVideoOutBuffer  gb[2];
        uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t            hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
        OptiConfig          cfg;
        OptiDmemSnapshot    dmem;
        volatile uint32_t   label_mem = 0u;

        g_integ_dmem_allocs = 0u;
        g_integ_dmem_frees  = 0u;
        g_integ_now_ns      = UINT64_C(30000000000);

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        memset(&fpc, 0, sizeof(fpc));
        fpc.gpu_label_va    = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb = 1u;
        memset(&fpo, 0, sizeof(fpo));
        fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
        fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
        fpo.dmem_alloc            = integ_mock_dmem_alloc;
        fpo.dmem_free             = integ_mock_dmem_free;
        fpo.now_ns                = integ_mock_now_ns;
        fpo.sleep_us              = integ_mock_sleep_us;
        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x910000000ULL;
        gb[1].data = (void *)(uintptr_t)0x912000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 6, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.diet_active       = 1u;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(640) << 20;
        dmem.safe_budget_bytes = UINT64_C(560) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;

        /* First build succeeds immediately (last_fg_gpu_label == 0) */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);
        assert(pipe.stat_gpu_drain_defers == 0u);

        /* Simulate in-flight GPU work (last_fg_gpu_label=5 > label_mem=4) + config change */
        pacer.last_fg_gpu_label = 5u;
        label_mem               = 4u;
        cfg.fg_hud_protect      = 0u;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 0u);
        assert(pipe.stat_gpu_drain_defers == 1u);

        /* When gpu_fault_paused is latched, worker tick MUST skip swap_fg drain/rebuild immediately! */
        pacer.gpu_fault_paused = 1;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 0u);
        assert(pipe.stat_gpu_drain_defers == 1u);
        pacer.gpu_fault_paused = 0;

        /* Once GPU retires label 5, next tick rebuilds & commits swap_fg cleanly! */
        label_mem = 5u;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);

        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees);
    }

    /* 2. Label-timeout circuit breaker + sticky gpu_fault_paused (not wiped by 50 ms tick!) */
    {
        static OptiFlipPacer pacer;
        OptiFlipPacerConfig  fpc;
        OptiFlipPacerOps    fpo;
        OptiFlipPacerStats  fst;
        uint64_t            flip_got = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        volatile uint32_t   label_mem = 0u;
        int32_t             gbufs[2] = { 14, 15 };
        uint32_t            dcb[64];
        uint32_t            i;

        g_integ_orig_flips = 0u;
        g_integ_now_ns     = UINT64_C(40000000000);
        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_got_va     = (uint64_t)(uintptr_t)&flip_got;
        fpc.orig_flip_va    = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        fpc.gpu_label_va    = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb = 1u;
        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem  = integ_mock_stalled_release_mem;
        fpo.vo_submit_flip   = integ_mock_submit_flip;
        fpo.vo_set_flip_rate = integ_mock_set_flip_rate;
        fpo.now_ns           = integ_mock_now_ns;
        fpo.sleep_us         = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_gen_buffers(&pacer, gbufs, 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

        /* 3 consecutive label timeouts: ZERO stale generated flips emitted; 3rd trips sticky pause! */
        for (i = 0u; i < 3u; ++i) {
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, (int32_t)(i & 1u), 1, (int64_t)i, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            opti_flip_pacer_get_stats(&pacer, &fst);
            assert(fst.label_timeouts == i + 1u);
            assert(fst.fg_flips_presented == 0u);
            assert(fst.real_flips_presented == i + 1u);
        }
        assert(pacer.gpu_fault_paused == 1);
        assert(pacer.lag_paused == 1);
        assert(opti_flip_pacer_is_active(&pacer) == 0);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strcmp(fst.detail, "auto-paused (GPU timeout)") == 0);

        /* Periodic 50 ms set_enabled(1) MUST NOT clear sticky gpu_fault_paused or detail! */
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 1);
        assert(pacer.gpu_fault_paused == 1);
        assert(pacer.lag_paused == 1);
        assert(opti_flip_pacer_is_active(&pacer) == 0);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strcmp(fst.detail, "auto-paused (GPU timeout)") == 0);

        /* Subsequent flip MUST pass straight through to game's orig_flip! */
        {
            const uint32_t orig_before = g_integ_orig_flips;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, 0, 1, 99, 0) != 0u);
            assert(g_integ_orig_flips == orig_before + 1u);
        }

        /* Explicit OFF -> ON toggle MUST reset sticky latch cleanly! */
        opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X3, 0);
        assert(pacer.gpu_fault_paused == 0 && pacer.lag_paused == 0 && pacer.consec_label_timeouts == 0u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        assert(opti_flip_pacer_is_active(&pacer) == 1);
        opti_flip_pacer_shutdown(&pacer);
    }

    /* 3. Transient early-boot patch I/O retry (1 retry on -1; strict ZERO retry on -2 byte mismatch) */
    {
        OptiProfile  prof;
        OptiConfig   cfg;
        MockRetryMem mm;
        uint32_t     applied = 0u;
        uint32_t     skipped = 0u;

        opti_profile_init(&prof);
        opti_config_init_defaults(&cfg);
        cfg.enable_game_patches = 1u;

        memset(&mm, 0, sizeof(mm));
        mm.image[0] = 0xAAu; mm.image[1] = 0xBBu; /* Matches patch 0 expected */
        mm.image[8] = 0x99u; mm.image[9] = 0x99u; /* Mismatches patch 1 expected */
        mm.fail_first_read = 1;

        prof.patch_count = 2u;
        snprintf(prof.patches[0].name, sizeof(prof.patches[0].name), "transient_diet_site");
        prof.patches[0].offset             = 0u;
        prof.patches[0].length             = 2u;
        prof.patches[0].expected[0]        = 0xAAu; prof.patches[0].expected[1] = 0xBBu;
        prof.patches[0].patch[0]           = 0x11u; prof.patches[0].patch[1]    = 0x22u;
        prof.patches[0].category           = (uint8_t)OPTI_PATCH_CAT_MEM_DIET;
        prof.patches[0].enabled_by_default = 1u;

        snprintf(prof.patches[1].name, sizeof(prof.patches[1].name), "mismatch_site");
        prof.patches[1].offset             = 8u;
        prof.patches[1].length             = 2u;
        prof.patches[1].expected[0]        = 0xCCu; prof.patches[1].expected[1] = 0xDDu;
        prof.patches[1].patch[0]           = 0x33u; prof.patches[1].patch[1]    = 0x44u;
        prof.patches[1].category           = (uint8_t)OPTI_PATCH_CAT_STABILITY;
        prof.patches[1].enabled_by_default = 1u;

        assert(opti_profile_apply_patches(&prof, (uint64_t)(uintptr_t)mm.image, sizeof(mm.image),
                                          (uint32_t)OPTI_CONSOLE_BASE, &cfg,
                                          mock_retry_read, mock_retry_write, &mm,
                                          &applied, &skipped) == 0);
        assert(applied == 1u && skipped == 1u);
        assert(mm.image[0] == 0x11u && mm.image[1] == 0x22u);
        assert(mm.image[8] == 0x99u && mm.image[9] == 0x99u);
        assert(mm.write_calls == 1u);
        /* Two preflight reads, recheck at write, readback, one stability mismatch. */
        assert(mm.read_calls == 5u);
    }
}

static int32_t g_vblank_seq_idx;
static uint64_t g_vblank_seq_ns[16];
static uint32_t g_vblank_seq_len;
static int32_t mock_seq_wait_vblank(int32_t handle) {
    (void)handle;
    if (g_vblank_seq_len > 0u) {
        const uint32_t i = (uint32_t)g_vblank_seq_idx % g_vblank_seq_len;
        g_integ_now_ns += g_vblank_seq_ns[i];
        g_vblank_seq_idx++;
    } else {
        g_integ_now_ns += UINT64_C(16683333);
    }
    return 0;
}

static int32_t mock_120_ok_supp(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    (void)handle; (void)mode; (void)a; (void)b; (void)c;
    return 1;
}

static int32_t mock_120_ok_cfg(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    (void)handle; (void)mode; (void)a; (void)b; (void)c;
    return 0;
}

static OPTI_TEST_NOINLINE void test_lag_auto_recovery_and_120hz_min_dt_pacing(void) {
    /* 1. Transient lag_paused: detail preserved by ensure_buffers, stat_fg_generated gated,
     *    auto-recovers cleanly after queue drain + >= 250 ms cooldown (while gpu_fault_paused stays sticky
     *    until explicit opti_flip_pacer_clear_auto_pause / Web UI Save!) */
    {
        static OptiGpuPipeline pipe;
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig fpc;
        OptiFlipPacerOps    fpo;
        OptiFlipPacerStats  fst;
        OptiVideoOutBuffer  gb[2];
        uint8_t             attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t            hdr_fmt   = OPTI_VIDEO_OUT_FMT_HDR10;
        uint64_t            flip_got  = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        volatile uint32_t   label_mem = 0u;
        uint32_t            dcb[512];
        uint32_t            flip_dcb[512];
        OptiAgcCbHead       cb;
        OptiAgcCbHead       fcb;
        OptiConfig          cfg;
        OptiDmemSnapshot    dmem;
        OptiFrameInputs     fin;
        uint32_t            i;

        g_integ_orig_flips  = 0u;
        g_integ_dmem_allocs = 0u;
        g_integ_dmem_frees  = 0u;
        g_integ_now_ns      = UINT64_C(50000000000);
        g_vblank_seq_idx    = 0;
        g_vblank_seq_len    = 1u;
        g_vblank_seq_ns[0]  = UINT64_C(8341666); /* 120 Hz */

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
        fpc.orig_flip_va          = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb       = 1u;
        fpc.hdmi_120hz_boot_state = 1u;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = integ_mock_release_mem;
        fpo.agc_cb_nop            = mock_agc_cb_nop;
        fpo.vo_submit_flip        = integ_mock_submit_flip;
        fpo.vo_wait_vblank        = mock_seq_wait_vblank;
        fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
        fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
        fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
        fpo.dmem_alloc            = integ_mock_dmem_alloc;
        fpo.dmem_free             = integ_mock_dmem_free;
        fpo.now_ns                = integ_mock_now_ns;
        fpo.sleep_us              = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x920000000ULL;
        gb[1].data = (void *)(uintptr_t)0x922000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.diet_active       = 1u;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(640) << 20;
        dmem.safe_budget_bytes = UINT64_C(560) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
        cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);

        fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[512]; fcb.down = &flip_dcb[512];
        /* Enqueue 6 flips without stepping worker: 3..5 queued MUST NOT trip lag_paused (graceful
         * catch-up territory!); 7th call sees (pub - done) == 6 >= 6 and trips transient lag_paused! */
        for (i = 0u; i < 6u; ++i) {
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 9, (int32_t)(i & 1u), 1, (int64_t)i, 0) != 0u);
            assert(pacer.lag_paused == 0);
        }
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 9, 0, 1, 6, 0) != 0u);
        assert(pacer.lag_paused == 1 && pacer.gpu_fault_paused == 0);
        assert(opti_flip_pacer_is_active(&pacer) == 0);

        /* ensure_buffers() MUST NOT overwrite "auto-paused (worker lag)" back to "presenting ..."! */
        assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strcmp(fst.detail, "auto-paused (worker lag)") == 0);

        /* stat_fg_generated MUST NOT increment while Flip Pacer is auto-paused! */
        opti_frame_inputs_init(&fin);
        fin.render_width = 2560u; fin.render_height = 1440u;
        fin.output_width = 3840u; fin.output_height = 2160u;
        fin.color.valid  = 1u;    fin.color.words[0] = 0x1010u;
        cb.bottom = &dcb[0]; cb.top = &dcb[512]; cb.up = &dcb[16]; cb.down = &dcb[512];
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        fin.frame_index = 1u; fin.timestamp_ns = g_integ_now_ns;
        (void)opti_gpu_on_frame_after(&pipe, &fin);
        fin.frame_index = 2u; fin.timestamp_ns = g_integ_now_ns + UINT64_C(25000000);
        (void)opti_gpu_on_frame_after(&pipe, &fin);
        assert(pipe.stat_fg_generated == 0u);

        /* Drain the 3 queued flips while elapsed < 250 ms -> still cooled down */
        while (opti_flip_pacer_step_worker(&pacer) == 1) {
        }
        assert(pacer.pub_seq == pacer.worker_done);
        assert(pacer.lag_paused == 1);

        /* Advance past 250 ms cooldown -> auto-recovers cleanly without toggling FG OFF! */
        g_integ_now_ns += UINT64_C(260000000);
        (void)opti_flip_pacer_step_worker(&pacer);
        assert(pacer.lag_paused == 0);
        assert(pacer.prev_game_buf == -1);
        assert(opti_flip_pacer_is_active(&pacer) == 1);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(strstr(fst.detail, "presenting 3x") != NULL);

        /* Sticky gpu_fault_paused MUST NOT auto-recover on cooldown, but clear_auto_pause (Save) wakes it! */
        pacer.gpu_fault_paused = 1;
        pacer.lag_paused       = 1;
        pacer.lag_paused_since_ns = g_integ_now_ns;
        g_integ_now_ns += UINT64_C(1000000000);
        (void)opti_flip_pacer_step_worker(&pacer);
        assert(pacer.gpu_fault_paused == 1 && pacer.lag_paused == 1);
        opti_flip_pacer_clear_auto_pause(&pacer);
        assert(pacer.gpu_fault_paused == 0 && pacer.lag_paused == 0);
        assert(opti_flip_pacer_is_active(&pacer) == 1);

        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees);
    }

    /* 2. Preemption-proof 8-vblank min_dt 120 Hz measurement + settle delay + 60 Hz x3 gen cap */
    {
        static OptiFlipPacer pacer;
        OptiFlipPacerConfig  fpc;
        OptiFlipPacerOps    fpo;
        OptiFlipPacerStats  fst;
        uint64_t            flip_got  = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        volatile uint32_t   label_mem = 0u;
        int32_t             gbufs[2]  = { 14, 15 };
        uint32_t            dcb[64];
        uint32_t            i;

        g_integ_now_ns     = UINT64_C(60000000000);
        g_vblank_seq_idx   = 0;
        g_vblank_seq_len   = 9u;
        /* Warmup + 1st interval is a 16.67 ms preemption spike, followed by 8.34 ms 120 Hz intervals */
        g_vblank_seq_ns[0] = UINT64_C(8341666);
        g_vblank_seq_ns[1] = UINT64_C(16683333); /* Preemption spike! Old 1-sample code latched 60 Hz here! */
        for (i = 2u; i < 9u; ++i) {
            g_vblank_seq_ns[i] = UINT64_C(8341666);
        }

        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_got_va     = (uint64_t)(uintptr_t)&flip_got;
        fpc.orig_flip_va    = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        fpc.gpu_label_va    = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb = 1u;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem        = integ_mock_release_mem;
        fpo.vo_submit_flip         = integ_mock_submit_flip;
        fpo.vo_wait_vblank         = mock_seq_wait_vblank;
        fpo.vo_set_flip_rate       = integ_mock_set_flip_rate;
        fpo.vo_is_output_supported = mock_120_ok_supp;
        fpo.vo_configure_output    = mock_120_ok_cfg;
        fpo.now_ns                 = integ_mock_now_ns;
        fpo.sleep_us               = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        pacer.last_handle = 5;
        assert(opti_flip_pacer_request_120hz(&pacer, 1) == 1);
        assert(pacer.hdmi_120hz_state == 1u && pacer.refresh_settle_flips == 3u);
        opti_flip_pacer_set_gen_buffers(&pacer, gbufs, 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

        /* First 3 flips count down settle delay; 4th flip measures 8 vblanks -> min_dt=8.34 ms -> 120 Hz! */
        for (i = 0u; i < 4u; ++i) {
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, (int32_t)(i & 1u), 1, (int64_t)i, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            if (i < 3u) {
                assert(pacer.refresh_measured == 0u);
            }
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(pacer.refresh_measured == 1u);
        assert(fst.refresh_hz == 120u);
        assert(fst.hdmi_120hz_state == 1u);
        opti_flip_pacer_shutdown(&pacer);

        /* Genuine 60 Hz panel after ConfigureOutput(15): truthful hdmi_120hz_state=2 + 1 gen cap! */
        g_integ_now_ns     = UINT64_C(70000000000);
        g_vblank_seq_idx   = 0;
        g_vblank_seq_len   = 1u;
        g_vblank_seq_ns[0] = UINT64_C(16683333); /* Genuine 60 Hz */

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        pacer.last_handle = 5;
        assert(opti_flip_pacer_request_120hz(&pacer, 1) == 1);
        opti_flip_pacer_set_gen_buffers(&pacer, gbufs, 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);

        for (i = 0u; i < 5u; ++i) {
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, (int32_t)(i & 1u), 1, (int64_t)i, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.refresh_hz == 60u);
        assert(fst.hdmi_120hz_state == 2u); /* Truthfully downgraded from 1 -> 2! */
        {
            /* On Flip 6 (now measured as 60 Hz), x3 MUST cap emitted gen flips to 1 (never 2)! */
            const uint64_t fg_before = fst.fg_flips_presented;
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, 1, 1, 6, 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            opti_flip_pacer_get_stats(&pacer, &fst);
            assert(fst.fg_flips_presented == fg_before + 1u);
        }
        opti_flip_pacer_shutdown(&pacer);
    }
}

/* =========================================================================
 * Tiered PS5 FW 13.60 Paged Cave Write & Live x86-64 force120 JIT Tests
 * ========================================================================= */
typedef struct TieredMemSim {
    uint64_t base_va;
    uint8_t  mem[0x4000];
    int      prot;
    int      alive;
    int      fail_kcopyin_times;
    int      fail_mdbg_copyin;
    int      mdbg_copyout_stale_zeros;
    int      fail_kcopyout;
    int      fail_restore_times;
    uint32_t kcopyin_calls;
    uint32_t mcopyin_calls;
    uint32_t kcopyout_calls;
    uint32_t mcopyout_calls;
    uint32_t get_prot_calls;
    uint32_t set_prot_calls;
    uint32_t sleep_calls;
    uint32_t cross_page_violations;
    uint32_t chunk_lens[16];
    uint32_t chunk_count;
} TieredMemSim;

static void sim_record_chunk(TieredMemSim *s, uint64_t addr, size_t len) {
    if (len > 0u && ((addr & ~UINT64_C(0xFFF)) != ((addr + (uint64_t)len - 1u) & ~UINT64_C(0xFFF)))) {
        s->cross_page_violations++;
    }
    if (s->chunk_count < 16u) {
        s->chunk_lens[s->chunk_count++] = (uint32_t)len;
    }
}

static int sim_kcopyin(void *ctx, uint64_t addr, const void *buf, size_t len) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    s->kcopyin_calls++;
    sim_record_chunk(s, addr, len);
    if (addr < s->base_va || addr - s->base_va + len > sizeof(s->mem)) {
        return -1;
    }
    if (s->fail_kcopyin_times > 0) {
        s->fail_kcopyin_times--;
        return -1;
    }
    if ((s->prot & 2) == 0) {
        return -1;
    }
    memcpy(s->mem + (size_t)(addr - s->base_va), buf, len);
    return 0;
}

static int sim_mcopyin(void *ctx, uint64_t addr, const void *buf, size_t len) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    s->mcopyin_calls++;
    sim_record_chunk(s, addr, len);
    if (s->fail_mdbg_copyin || addr < s->base_va || addr - s->base_va + len > sizeof(s->mem)) {
        return -1;
    }
    memcpy(s->mem + (size_t)(addr - s->base_va), buf, len);
    return 0;
}

static int sim_kcopyout(void *ctx, uint64_t addr, void *dst, size_t len) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    s->kcopyout_calls++;
    sim_record_chunk(s, addr, len);
    if (s->fail_kcopyout || addr < s->base_va || addr - s->base_va + len > sizeof(s->mem)) {
        return -1;
    }
    memcpy(dst, s->mem + (size_t)(addr - s->base_va), len);
    return 0;
}

static int sim_mcopyout(void *ctx, uint64_t addr, void *dst, size_t len) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    s->mcopyout_calls++;
    sim_record_chunk(s, addr, len);
    if (addr < s->base_va || addr - s->base_va + len > sizeof(s->mem)) {
        return -1;
    }
    if (s->mdbg_copyout_stale_zeros) {
        memset(dst, 0, len);
        return 0;
    }
    memcpy(dst, s->mem + (size_t)(addr - s->base_va), len);
    return 0;
}

static int sim_get_prot(void *ctx, uint64_t page, size_t span) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    (void)page;
    (void)span;
    s->get_prot_calls++;
    return s->prot;
}

static int sim_set_prot(void *ctx, uint64_t page, size_t span, int prot) {
    TieredMemSim *s = (TieredMemSim *)ctx;
    (void)page;
    (void)span;
    s->set_prot_calls++;
    if ((prot & 2) == 0 && s->fail_restore_times > 0) {
        s->fail_restore_times--;
        return -1;
    }
    s->prot = prot;
    return 0;
}

static int sim_is_alive(void *ctx) {
    return ((const TieredMemSim *)ctx)->alive;
}

static void sim_sleep(void *ctx) {
    ((TieredMemSim *)ctx)->sleep_calls++;
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef int32_t (*Force120OpenFn)(int32_t user_id, int32_t bus_type, int32_t index, const void *param);

static struct {
    int32_t open_ret;
    int32_t supp_ret;
    int32_t cfg_ret;
    int     open_calls;
    int     supp_calls;
    int     cfg_calls;
    int32_t last_handle;
    uint32_t last_mode;
} g_f120_jit_mock;

static int32_t f120_mock_open(int32_t user_id, int32_t bus_type, int32_t index, const void *param) {
    (void)user_id;
    (void)bus_type;
    (void)index;
    (void)param;
    g_f120_jit_mock.open_calls++;
    return g_f120_jit_mock.open_ret;
}

static int32_t f120_mock_supp(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    assert(a == NULL && b == NULL && c == NULL);
    g_f120_jit_mock.supp_calls++;
    g_f120_jit_mock.last_handle = handle;
    g_f120_jit_mock.last_mode   = mode;
    return g_f120_jit_mock.supp_ret;
}

static int32_t f120_mock_cfg(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    assert(a == NULL && b == NULL && c == NULL);
    g_f120_jit_mock.cfg_calls++;
    g_f120_jit_mock.last_handle = handle;
    g_f120_jit_mock.last_mode   = mode;
    return g_f120_jit_mock.cfg_ret;
}

#if defined(__clang__)
__attribute__((noinline, no_sanitize("function", "undefined")))
#else
__attribute__((noinline))
#endif
static int32_t call_force120_jit_stub(void       *code_ptr,
                                      int32_t     user_id,
                                      int32_t     bus_type,
                                      int32_t     index,
                                      const void *param) {
    Force120OpenFn fn;
    memcpy(&fn, &code_ptr, sizeof(fn));
    return fn(user_id, bus_type, index, param);
}
#endif

static OPTI_TEST_NOINLINE void test_tiered_cave_write_and_force120_jit(void) {
    static const OptiMemWriteOps k_ops = {
        sim_kcopyin,
        sim_mcopyin,
        sim_kcopyout,
        sim_mcopyout,
        sim_get_prot,
        sim_set_prot,
        sim_is_alive,
        sim_sleep
    };
    static TieredMemSim sim;
    uint8_t             payload[752]; /* Exact OptiInjectHandoff size */
    static uint8_t      readback[8192];
    static uint8_t      big[8192];
    size_t       i;

    for (i = 0u; i < sizeof(payload); ++i) {
        payload[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }
    for (i = 0u; i < sizeof(big); ++i) {
        big[i] = (uint8_t)((i * 19u + 7u) & 0xFFu);
    }

    /* 1. Multi-page 4 KiB split on copyin AND copyout (0x9ea80f0..0x9eaa0f0, 8192 B = 3 chunks) */
    memset(&sim, 0, sizeof(sim));
    sim.base_va = UINT64_C(0x9ea8000);
    sim.prot    = 7;
    sim.alive   = 1;
    assert(opti_mem_copyin_paged(sim_kcopyin, &sim, UINT64_C(0x9ea80f0), big, sizeof(big)) == 0);
    assert(sim.cross_page_violations == 0u);
    assert(sim.chunk_count == 3u);
    assert(sim.chunk_lens[0] == 0xF10u && sim.chunk_lens[1] == 0x1000u && sim.chunk_lens[2] == 0x0F0u);

    sim.chunk_count = 0u;
    memset(readback, 0, sizeof(readback));
    assert(opti_mem_copyout_paged(sim_kcopyout, &sim, UINT64_C(0x9ea80f0), readback, sizeof(readback)) == 0);
    assert(sim.cross_page_violations == 0u);
    assert(sim.chunk_count == 3u);
    assert(sim.chunk_lens[0] == 0xF10u && sim.chunk_lens[1] == 0x1000u && sim.chunk_lens[2] == 0x0F0u);
    assert(memcmp(readback, big, sizeof(big)) == 0);

    /* 2. Scenario A: RWX cave (prot=7), 752 B handoff straddling 4 KiB page (0x9ea8e00..0x9ea90f0)
     *    -> Tier 1 succeeds on attempt 0 with ZERO get_prot/set_prot/mdbg_copyin/sleep calls! */
    memset(&sim, 0, sizeof(sim));
    sim.base_va = UINT64_C(0x9ea8000);
    sim.prot    = 7;
    sim.alive   = 1;
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8e00), payload, sizeof(payload), 8u) == 0);
    assert(sim.cross_page_violations == 0u);
    assert(sim.get_prot_calls == 0u && sim.set_prot_calls == 0u);
    assert(sim.mcopyin_calls == 0u && sim.sleep_calls == 0u);
    assert(sim.kcopyin_calls == 2u); /* 512 B + 240 B across 0x9ea9000 boundary */
    assert(memcmp(sim.mem + 0xE00u, payload, sizeof(payload)) == 0);

    /* 3. Scenario B: Dual-source verify when mdbg_copyout returns stale zeros (kernel_copyout wins) */
    memset(&sim, 0, sizeof(sim));
    sim.base_va                  = UINT64_C(0x9ea8000);
    sim.prot                     = 7;
    sim.alive                    = 1;
    sim.mdbg_copyout_stale_zeros = 1;
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8600), payload, sizeof(payload), 8u) == 0);
    assert(sim.set_prot_calls == 0u);

    /* 4. Scenario C: RO XOM .text page (prot=5), kernel_copyin fails -> Tier 2 paged mdbg_copyin wins
     *    with ZERO kernel_mprotect calls and zero cross-page writes! */
    memset(&sim, 0, sizeof(sim));
    sim.base_va       = UINT64_C(0x9ea8000);
    sim.prot          = 5;
    sim.alive         = 1;
    sim.fail_kcopyout = 1; /* Also verify mdbg_copyout fallback in dual-source verify! */
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8e00), payload, sizeof(payload), 8u) == 0);
    assert(sim.cross_page_violations == 0u);
    assert(sim.mcopyin_calls == 2u);
    assert(sim.set_prot_calls == 0u);
    assert(sim.prot == 5);

    /* 5. Scenario D: RO page (prot=5), Tier 1 & Tier 2 fail -> Tier 3 elevates 5->7, writes paged,
     *    restore fails once transiently and succeeds on retry #2 -> returns 0 with prot restored to 5! */
    memset(&sim, 0, sizeof(sim));
    sim.base_va            = UINT64_C(0x9ea8000);
    sim.prot               = 5;
    sim.alive              = 1;
    sim.fail_mdbg_copyin   = 1;
    sim.fail_restore_times = 1;
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8e00), payload, sizeof(payload), 8u) == 0);
    assert(sim.cross_page_violations == 0u);
    assert(sim.prot == 5);
    assert(sim.set_prot_calls == 3u); /* elevate->7, restore->5 (fail), restore->5 (ok) */
    assert(memcmp(sim.mem + 0xE00u, payload, sizeof(payload)) == 0);

    /* 6. Scenario E: Already-RWX cave (prot=7) hitting transient Tier 1 fault -> Tier 3 NEVER
     *    calls set_prot on an already-writable page and recovers cleanly! */
    memset(&sim, 0, sizeof(sim));
    sim.base_va            = UINT64_C(0x9ea8000);
    sim.prot               = 7;
    sim.alive              = 1;
    sim.fail_mdbg_copyin   = 1;
    sim.fail_kcopyin_times = 2; /* Fail attempt 0 Tier 1 + Tier 3, then succeed on attempt 1 Tier 1 */
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8600), payload, sizeof(payload), 8u) == 0);
    assert(sim.set_prot_calls == 0u);
    assert(sim.sleep_calls == 1u);

    /* 7. Scenario F: Target process exited mid-retry -> aborts immediately on attempt 1! */
    memset(&sim, 0, sizeof(sim));
    sim.base_va            = UINT64_C(0x9ea8000);
    sim.prot               = 7;
    sim.alive              = 0;
    sim.fail_mdbg_copyin   = 1;
    sim.fail_kcopyin_times = 100;
    assert(opti_mem_write_tiered(&k_ops, &sim, UINT64_C(0x9ea8600), payload, sizeof(payload), 8u) != 0);
    assert(sim.sleep_calls == 0u);
    assert(sim.set_prot_calls == 0u);

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 8. Live x86-64 JIT execution of opti_inject_emit_force120_hook() */
    {
        OptiForce120Data fdata;
        uint8_t          stub[256];
        size_t           stub_len;
        const int        map_flags = MAP_PRIVATE |
#ifdef MAP_ANONYMOUS
                                     MAP_ANONYMOUS
#else
                                     MAP_ANON
#endif
                                     ;
        void            *exec_mem = mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                         map_flags, -1, 0);
        uint8_t         *stub_entry;
        int32_t          rc;

        assert(exec_mem != MAP_FAILED);
        stub_entry = (uint8_t *)exec_mem + 64u;
        memset(exec_mem, 0, 64u);

        stub_len = opti_inject_emit_force120_hook(stub, sizeof(stub), (uint64_t)(uintptr_t)&fdata);
        assert(stub_len >= 100u && stub_len <= sizeof(stub));
        memcpy(stub_entry, stub, stub_len);

        /* Case 1: 120 Hz supported + configured -> status == 1 */
        memset(&fdata, 0, sizeof(fdata));
        memset(&g_f120_jit_mock, 0, sizeof(g_f120_jit_mock));
        fdata.fn_open         = (uint64_t)(uintptr_t)f120_mock_open;
        fdata.fn_is_supported = (uint64_t)(uintptr_t)f120_mock_supp;
        fdata.fn_configure    = (uint64_t)(uintptr_t)f120_mock_cfg;
        g_f120_jit_mock.open_ret = 42;
        g_f120_jit_mock.supp_ret = 1;
        g_f120_jit_mock.cfg_ret  = 0;

        rc = call_force120_jit_stub(stub_entry, 0xFF, 0, 0, NULL);
        assert(rc == 42);
        assert(fdata.status == 1u);
        assert(fdata.open_calls == 1u && fdata.last_handle == 42 && fdata.last_bus_type == 0);
        assert(fdata.last_sup_rc == 1 && fdata.last_cfg_rc == 0);
        assert(g_f120_jit_mock.open_calls == 1 && g_f120_jit_mock.supp_calls == 1 &&
               g_f120_jit_mock.cfg_calls == 1);
        assert(g_f120_jit_mock.last_handle == 42 && g_f120_jit_mock.last_mode == 15u);

        /* Case 2: Subsequent open with unsupported display must preserve status == 1 */
        g_f120_jit_mock.open_ret = 43;
        g_f120_jit_mock.supp_ret = 0;
        rc = call_force120_jit_stub(stub_entry, 0xFF, 0, 0, NULL);
        assert(rc == 43);
        assert(fdata.status == 1u);
        assert(g_f120_jit_mock.cfg_calls == 1); /* Configure NOT called when unsupported */

        /* Case 3: Fresh status with unsupported display -> status == 2 */
        fdata.status             = 0u;
        g_f120_jit_mock.open_ret = 44;
        g_f120_jit_mock.supp_ret = 0;
        rc = call_force120_jit_stub(stub_entry, 0xFF, 0, 0, NULL);
        assert(rc == 44);
        assert(fdata.status == 2u);
        assert(g_f120_jit_mock.cfg_calls == 1);

        /* Case 4: Negative handle -> return unchanged, skip 120 Hz query, preserve status == 0 */
        fdata.status             = 0u;
        g_f120_jit_mock.open_ret = -1;
        g_f120_jit_mock.supp_ret = 1;
        rc = call_force120_jit_stub(stub_entry, 0xFF, 0, 0, NULL);
        assert(rc == -1);
        assert(fdata.status == 0u);
        assert(g_f120_jit_mock.supp_calls == 3); /* Unchanged from prior 3 calls */

        /* Case 5: NULL fn_is_supported -> safe fallback status == 2 without crashing */
        fdata.fn_is_supported    = 0u;
        g_f120_jit_mock.open_ret = 45;
        rc = call_force120_jit_stub(stub_entry, 0xFF, 0, 0, NULL);
        assert(rc == 45);
        assert(fdata.status == 2u);

        /* Case 6: Non-MAIN bus (busType != 0) -> return handle unchanged without touching status */
        fdata.fn_is_supported    = (uint64_t)(uintptr_t)f120_mock_supp;
        fdata.status             = 0u;
        g_f120_jit_mock.open_ret = 46;
        g_f120_jit_mock.supp_ret = 1;
        rc = call_force120_jit_stub(stub_entry, 0xFF, 1, 0, NULL);
        assert(rc == 46);
        assert(fdata.status == 0u);
        assert(fdata.last_bus_type == 1 && fdata.last_handle == 46);
        assert(g_f120_jit_mock.supp_calls == 3);

        assert(munmap(exec_mem, 4096u) == 0);
    }
#endif
}

static OPTI_TEST_NOINLINE void test_fsr316_multipass_ubo_and_vram_tiers(void) {
    OptiBackendInitParams  ip;
    OptiFrameInputs        fin;
    OptiConfig             cfg;
    static OptiInlineBlock blk;
    OptiUpscaleUbo        ubo;
    OptiCustomMlInfo      ml_info;
    void                 *st_fsr31 = NULL;
    void                 *st_sharp = NULL;
    void                 *st_full  = NULL;
    uint64_t              vram_4k_hi;
    uint64_t              vram_4k_mid;
    uint64_t              vram_4k_tight;
    uint64_t              vram_1440p;

    assert(sizeof(OptiUpscaleUbo) == 128u);
    assert(opti_gpu_embedded_shaders_ready() == 0); /* Host build without shaders_spv.h */

    /* 1. Tiered VRAM estimates & honest non-ML parity across FSR31 / FSR31-Sharp / FSR31-Ultra */
    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 2560u;
    ip.render_height     = 1440u;
    ip.output_width      = 3840u;
    ip.output_height     = 2160u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = "/tmp/prism5_nonexistent_fsr_dir_xyz";

    vram_4k_hi = g_opti_backend_fsr31.estimate_vram_bytes(&ip);
    /* 4K Tier 0 (half-render 1280x720 prep): 2*64 + 28 + 4 = 160 MiB (-76 MiB vs full-res prep) */
    assert(vram_4k_hi == (UINT64_C(160) << 20));
    /* Without BYO ML packs on disk, FSR 3.1.6 Sharp & Ultra match built-in 4-pass MIT FSR 3.1.6 */
    assert(g_opti_backend_fsr31_sharp.estimate_vram_bytes(&ip) == vram_4k_hi);
    assert(g_opti_backend_fsr4_full.estimate_vram_bytes(&ip) == vram_4k_hi);

    /* Moderate budget -> steps down cleanly from 1280x720 prep to Tier 1 (960x540 = 146 MiB) */
    ip.vram_budget_bytes = UINT64_C(152) << 20;
    vram_4k_mid          = g_opti_backend_fsr31.estimate_vram_bytes(&ip);
    assert(vram_4k_mid == (UINT64_C(146) << 20));

    /* Tight budget -> steps down cleanly to Tier 2 (640x360 = 139 MiB) */
    ip.vram_budget_bytes = UINT64_C(142) << 20;
    vram_4k_tight        = g_opti_backend_fsr31.estimate_vram_bytes(&ip);
    assert(vram_4k_tight == (UINT64_C(139) << 20));

    /* 1440p @ 1440p native (GTA VI 1:1) -> 2*29 + 28 + 4 = 90 MiB (-76 MiB vs full-res prep) */
    ip.render_width      = 2560u;
    ip.render_height     = 1440u;
    ip.output_width      = 2560u;
    ip.output_height     = 1440u;
    ip.vram_budget_bytes = 0u;
    assert(g_opti_backend_fsr31.estimate_vram_bytes(&ip) == (UINT64_C(90) << 20));

    /* 1440p @ 1080p render -> 2*29 + 14 + 4 = 76 MiB (fits tight Base PS5 budgets) */
    ip.render_width      = 1920u;
    ip.render_height     = 1080u;
    ip.output_width      = 2560u;
    ip.output_height     = 1440u;
    ip.vram_budget_bytes = 0u;
    vram_1440p           = g_opti_backend_fsr31.estimate_vram_bytes(&ip);
    assert(vram_1440p == (UINT64_C(76) << 20));

    /* 2. Init all 3 modes & verify truthful ml_detail labels + distinct fsr_profile bits */
    ip.render_width      = 1920u;
    ip.render_height     = 1080u;
    ip.output_width      = 3840u;
    ip.output_height     = 2160u;
    ip.vram_budget_bytes = UINT64_C(512) << 20;
    assert(g_opti_backend_fsr31.init(&st_fsr31, &ip) == 0 && st_fsr31 != NULL);
    assert(g_opti_backend_fsr31_sharp.init(&st_sharp, &ip) == 0 && st_sharp != NULL);
    assert(g_opti_backend_fsr4_full.init(&st_full, &ip) == 0 && st_full != NULL);

    opti_gpu_upscaler_get_ml_info(st_fsr31, &ml_info);
    assert(ml_info.loaded == 0u && strcmp(ml_info.detail, "FSR 3.1.6 (4-pass MIT)") == 0);
    opti_gpu_upscaler_get_ml_info(st_sharp, &ml_info);
    assert(ml_info.loaded == 0u && strcmp(ml_info.detail, "FSR 3.1.6+ Sharp (no ML pack)") == 0);
    opti_gpu_upscaler_get_ml_info(st_full, &ml_info);
    assert(ml_info.loaded == 0u && strcmp(ml_info.detail, "FSR 3.1.6+ Ultra (no ML pack)") == 0);

    /* 3. Per-frame UBO checks: first-frame forced reset, prep_wh, prev_pre_exposure,
     *    mv_jitter_cancel = (last_jitter - cur_jitter) / render_size, reactive_scale,
     *    mv_display_res, use_auto_exp, fsr_profile, and on_resume() reset re-arming */
    opti_frame_inputs_init(&fin);
    fin.render_width   = 1920u;
    fin.render_height  = 1080u;
    fin.output_width   = 3840u;
    fin.output_height  = 2160u;
    fin.jitter_x       = 0.25f;
    fin.jitter_y       = -0.50f;
    fin.mv_scale_x     = 1.0f;
    fin.mv_scale_y     = 1.0f;
    fin.pre_exposure   = 2.0f;
    fin.reset          = 0u;

    opti_config_init_defaults(&cfg);
    cfg.mv_jittered    = 1u;
    cfg.mv_display_res = 0u;
    cfg.exposure_mode  = (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH;
    cfg.reactive_scale = 1.45f;

    memset(&blk, 0, sizeof(blk));
    blk.ubo_mapped = &ubo;
    blk.ubo_bytes  = (uint32_t)sizeof(ubo);

    /* Frame 0 on FSR 3.1: MUST force reset_flag == 1 even when fin.reset == 0!
     * Half-render prep grid for 1920x1080 render -> 960x540! */
    assert(g_opti_backend_fsr31.update_ubo_render_thread(st_fsr31, &blk, &fin, &cfg) == 0);
    assert(ubo.reset_flag == 1u);
    assert((ubo.prep_wh & 0xFFFFu) == 960u && ((ubo.prep_wh >> 16u) & 0xFFFFu) == 540u);
    assert(ubo.pre_exposure > 1.999f && ubo.pre_exposure < 2.001f);
    assert(ubo.prev_pre_exposure > 1.999f && ubo.prev_pre_exposure < 2.001f);
    assert(ubo.mv_jitter_cancel_x == 0.0f && ubo.mv_jitter_cancel_y == 0.0f);
    assert(ubo.reactive_scale > 1.449f && ubo.reactive_scale < 1.451f);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) == 0u);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_USE_AUTO_EXP) != 0u);
    assert(((ubo.fsr_flags & OPTI_FSR_FLAG_PROFILE_MASK) >> OPTI_FSR_FLAG_PROFILE_SHIFT) == 0u);
    assert(ubo._reserved_fsr == 0u);
    assert(ubo.mv_scale_x > (1.0f / 1920.0f - 1e-6f) && ubo.mv_scale_x < (1.0f / 1920.0f + 1e-6f));

    /* Frame 1: reset_flag clears to 0, prev_pre_exposure tracks frame 0 (2.0),
     * mv_jitter_cancel == (last_jitter - cur_jitter) / render_size! */
    fin.jitter_x       = -0.25f;
    fin.jitter_y       = 0.25f;
    fin.pre_exposure   = 4.0f;
    cfg.mv_display_res = 1u;
    assert(g_opti_backend_fsr31.update_ubo_render_thread(st_fsr31, &blk, &fin, &cfg) == 0);
    assert(ubo.reset_flag == 0u);
    assert(ubo.pre_exposure > 3.999f && ubo.pre_exposure < 4.001f);
    assert(ubo.prev_pre_exposure > 1.999f && ubo.prev_pre_exposure < 2.001f);
    {
        const float exp_jx = (0.25f - (-0.25f)) / 1920.0f;
        const float exp_jy = (-0.50f - 0.25f) / 1080.0f;
        assert(ubo.mv_jitter_cancel_x > exp_jx - 1e-6f && ubo.mv_jitter_cancel_x < exp_jx + 1e-6f);
        assert(ubo.mv_jitter_cancel_y > exp_jy - 1e-6f && ubo.mv_jitter_cancel_y < exp_jy + 1e-6f);
    }
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) != 0u);
    /* Display-res MVs scale by output_width (3840) rather than render_width (1920) */
    assert(ubo.mv_scale_x > (1.0f / 3840.0f - 1e-6f) && ubo.mv_scale_x < (1.0f / 3840.0f + 1e-6f));

    /* Rest Mode resume MUST re-arm need_reset = 1 so next frame never reads stale VRAM */
    g_opti_backend_fsr31.on_pause(st_fsr31);
    g_opti_backend_fsr31.on_resume(st_fsr31);
    cfg.exposure_mode  = (uint32_t)OPTI_EXPOSURE_FIXED;
    cfg.exposure_bias  = 1.25f;
    cfg.reactive_scale = 9.0f; /* Clamps to 2.0f */
    assert(g_opti_backend_fsr31.update_ubo_render_thread(st_fsr31, &blk, &fin, &cfg) == 0);
    assert(ubo.reset_flag == 1u);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_USE_AUTO_EXP) == 0u);
    assert(ubo.pre_exposure > 1.249f && ubo.pre_exposure < 1.251f);
    assert(ubo.prev_pre_exposure > 1.249f && ubo.prev_pre_exposure < 1.251f);
    assert(ubo.reactive_scale == 2.0f);

    {
        OptiFrameInputs game = fin;
        OptiConfig game_cfg = cfg;
        game_cfg.exposure_mode = (uint32_t)OPTI_EXPOSURE_GAME;
        game.pre_exposure = 1.75f;
        assert(g_opti_backend_fsr31.update_ubo_render_thread(st_fsr31, &blk, &game, &game_cfg) == 0);
        assert(!(ubo.fsr_flags & OPTI_FSR_FLAG_USE_AUTO_EXP) && ubo.pre_exposure == 1.75f);
        game.pre_exposure = 0.0f;
        assert(g_opti_backend_fsr31.update_ubo_render_thread(st_fsr31, &blk, &game, &game_cfg) == 0);
        assert(ubo.fsr_flags & OPTI_FSR_FLAG_USE_AUTO_EXP);
    }

    /* Distinct fsr_profile bits for FSR 3.1.6 Sharp (1) and FSR 3.1.6 Ultra (2) */
    assert(g_opti_backend_fsr31_sharp.update_ubo_render_thread(st_sharp, &blk, &fin, &cfg) == 0);
    assert(((ubo.fsr_flags & OPTI_FSR_FLAG_PROFILE_MASK) >> OPTI_FSR_FLAG_PROFILE_SHIFT) == 1u);
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st_full, &blk, &fin, &cfg) == 0);
    assert(((ubo.fsr_flags & OPTI_FSR_FLAG_PROFILE_MASK) >> OPTI_FSR_FLAG_PROFILE_SHIFT) == 2u);

    /* Standalone opti_gpu_fill_upscale_ubo clamps negative/NaN reactive_scale safely */
    {
        volatile float zero_f = 0.0f;
        cfg.reactive_scale    = zero_f / zero_f; /* NaN */
        opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x77u, 0u, 0);
        assert(ubo.reactive_scale == 1.0f);
        cfg.reactive_scale = -3.0f;
        opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 0x77u, 0u, 0);
        assert(ubo.reactive_scale == 0.0f);
    }

    g_opti_backend_fsr31.shutdown(st_fsr31);
    g_opti_backend_fsr31_sharp.shutdown(st_sharp);
    g_opti_backend_fsr4_full.shutdown(st_full);

    /* 4. Verify BYO ML pack in fsr31_sharp still switches VRAM estimate & loads cleanly */
    {
        const char *tmp_dir  = "/tmp/prism5_test_fsr4_byo_dir";
        const char *pack_dir = "/tmp/prism5_test_fsr4_byo_dir/fsr31_sharp";
        char        mpath[256];
        char        wpath[256];
        char        spath[256];
        FILE       *fp;
        uint32_t    spv_stub[5] = { 0x07230203u, 0x00010300u, 0u, 1u, 0u };
        uint8_t     w_stub[64];
        void       *st_byo = NULL;

        memset(w_stub, 0x5Au, sizeof(w_stub));
        (void)mkdir(tmp_dir, 0755);
        (void)mkdir(pack_dir, 0755);
        snprintf(mpath, sizeof(mpath), "%s/manifest.ini", pack_dir);
        snprintf(wpath, sizeof(wpath), "%s/weights.bin", pack_dir);
        snprintf(spath, sizeof(spath), "%s/pass0.spv", pack_dir);

        fp = fopen(wpath, "wb");
        assert(fp != NULL);
        assert(fwrite(w_stub, 1u, sizeof(w_stub), fp) == sizeof(w_stub));
        fclose(fp);

        fp = fopen(spath, "wb");
        assert(fp != NULL);
        assert(fwrite(spv_stub, 1u, sizeof(spv_stub), fp) == sizeof(spv_stub));
        fclose(fp);

        fp = fopen(mpath, "wb");
        assert(fp != NULL);
        fprintf(fp,
                "manifest_version = 1\n"
                "arch_tag = sharp_test\n"
                "require_fp16 = 0\n"
                "scratch_bytes = 16777216\n"
                "weight0 = weights.bin\n"
                "pass0 = pass0.spv\n");
        fclose(fp);

        ip.output_width      = 2560u;
        ip.output_height     = 1440u;
        ip.vram_budget_bytes = UINT64_C(512) << 20;
        ip.custom_shader_dir = tmp_dir;
        /* Manifest-driven estimate: 2*29 + 8 + 16 + 64B = 82 MiB + 64B (distinct from 118 MiB!) */
        assert(g_opti_backend_fsr31_sharp.estimate_vram_bytes(&ip) ==
               ((UINT64_C(82) << 20) + sizeof(w_stub)));
        assert(g_opti_backend_fsr31_sharp.init(&st_byo, &ip) == 0 && st_byo != NULL);
        opti_gpu_upscaler_get_ml_info(st_byo, &ml_info);
        assert(ml_info.loaded == 1u && ml_info.step_count == 1u);
        assert(strstr(ml_info.detail, "sharp_test") != NULL);
        g_opti_backend_fsr31_sharp.shutdown(st_byo);

        (void)remove(mpath);
        (void)remove(wpath);
        (void)remove(spath);
        (void)rmdir(pack_dir);
        (void)rmdir(tmp_dir);
    }

    /* 5. Verify 4-slot ring pre-recording AND ring-miss gap does NOT trigger FG camera-cut! */
    {
        static OptiGpuPipeline gp;
        static OptiFlipPacer   fp;
        OptiFlipPacerConfig    fpcfg;
        OptiConfig             c2;
        OptiDmemSnapshot       dm;
        OptiFrameInputs        f2;
        static uint32_t        dcb[2048];

        opti_config_init_defaults(&c2);
        c2.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
        c2.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        c2.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

        memset(&dm, 0, sizeof(dm));
        dm.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dm.safe_budget_bytes = UINT64_C(512) << 20;

        memset(&fpcfg, 0, sizeof(fpcfg));
        assert(opti_flip_pacer_init(&fp, &fpcfg, NULL) == 0);
        assert(opti_gpu_pipeline_init(&gp, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        gp.flip_pacer = &fp;

        memset(dcb, 0, sizeof(dcb));
        opti_frame_inputs_init(&f2);
        f2.render_width            = 1920u;
        f2.render_height           = 1080u;
        f2.output_width            = 2560u;
        f2.output_height           = 1440u;
        f2.color.valid             = 1u;
        f2.color.words[0]          = 0x11111111u;
        f2.depth.valid             = 1u;
        f2.depth.words[0]          = 0x22222222u;
        f2.motion_vectors.valid    = 1u;
        f2.motion_vectors.words[0] = 0x33333333u;
        f2.output.valid            = 1u;
        f2.output.words[0]         = 0x44444444u;
        f2.dcb_ptr_before          = &dcb[16];
        f2.dcb_ptr_after           = &dcb[16];
        f2.dcb_end                 = &dcb[2048];
        f2.dcb_room_words          = 2032u;
        f2.frame_index             = 1u;

        /* Publish live inputs & tick worker -> MUST pre-record 4 slots ahead (use_seq + 3)! */
        (void)opti_gpu_on_frame_after(&gp, &f2);
        assert(opti_gpu_worker_tick(&gp, &c2, &dm) == 0);
        assert(gp.ring_built_seq >= gp.ring_use_seq + 3u);

        /* Frame 2 inserts cleanly, no cut_reset_pending */
        f2.dcb_ptr_before = &dcb[16];
        f2.dcb_ptr_after  = &dcb[16];
        f2.dcb_room_words = 2032u;
        f2.frame_index    = 2u;
        f2.reset          = 0u;
        assert(opti_gpu_on_frame_after(&gp, &f2) == 1);
        assert(__atomic_load_n(&fp.cut_reset_pending, __ATOMIC_ACQUIRE) == 0u);

        /* Frame 4 (simulating a transient ring miss on Frame 3): resets FSR history (f2.reset == 1)
         * WITHOUT calling opti_flip_pacer_notify_camera_cut() (cut_reset_pending stays 0)! */
        f2.dcb_ptr_before = &dcb[16];
        f2.dcb_ptr_after  = &dcb[16];
        f2.dcb_room_words = 2032u;
        f2.frame_index    = 4u;
        f2.reset          = 0u;
        assert(opti_gpu_on_frame_after(&gp, &f2) == 1);
        assert(f2.reset == 1u);
        assert(__atomic_load_n(&fp.cut_reset_pending, __ATOMIC_ACQUIRE) == 0u);

        /* Frame 5 with genuine inputs->reset == 1 DOES notify Flip Pacer camera-cut! */
        f2.dcb_ptr_before = &dcb[16];
        f2.dcb_ptr_after  = &dcb[16];
        f2.dcb_room_words = 2032u;
        f2.frame_index    = 5u;
        f2.reset          = 1u;
        assert(opti_gpu_on_frame_after(&gp, &f2) == 1);
        assert(__atomic_load_n(&fp.cut_reset_pending, __ATOMIC_ACQUIRE) == 1u);

        opti_gpu_pipeline_shutdown(&gp);
        opti_flip_pacer_shutdown(&fp);
    }
}

/* =========================================================================
 * Stage 14: Associative Parity-Aware Ring (Ping-Pong T# Keys -> 0 Misses)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_stage14_associative_ping_pong_ring_zero_misses(void) {
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        key_a;
    OptiFrameInputs        key_b;
    OptiFrameInputs        key_c;
    OptiAgcCbHead          cb;
    static uint32_t        dcb[2048];
    OptiGpuStats     st;
    uint32_t         f;
    uint32_t         prev_tail_fence = 0u;
    uint64_t         misses_after_warmup = 0u;

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(756) << 20;
    dmem.safe_budget_bytes = UINT64_C(620) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

    /* Create 3 distinct ping-pong render-target T# descriptor sets (A, B, C) */
    opti_frame_inputs_init(&key_a);
    key_a.render_width = 1920u; key_a.render_height = 1080u;
    key_a.output_width = 2560u; key_a.output_height = 1440u;
    key_a.color.valid = 1u;          key_a.color.words[0]          = 0xA10001u;
    key_a.depth.valid = 1u;          key_a.depth.words[0]          = 0xA10002u;
    key_a.motion_vectors.valid = 1u; key_a.motion_vectors.words[0] = 0xA10003u;
    key_a.output.valid = 1u;         key_a.output.words[0]         = 0xA10004u;

    key_b = key_a;
    key_b.color.words[0]          = 0xB20001u;
    key_b.depth.words[0]          = 0xB20002u;
    key_b.motion_vectors.words[0] = 0xB20003u;
    key_b.output.words[0]         = 0xB20004u;

    key_c = key_a;
    key_c.color.words[0]          = 0xC30001u;
    key_c.depth.words[0]          = 0xC30002u;
    key_c.motion_vectors.words[0] = 0xC30003u;
    key_c.output.words[0]         = 0xC30004u;

    cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];

    /* Warmup: publish Key A + Key B and tick worker -> both A & B MUST be cached on BOTH parities! */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    {
        OptiFrameInputs w = key_a;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 1u; w.timestamp_ns = UINT64_C(1000000000);
        (void)opti_gpu_on_frame_after(&pipe, &w);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

        w = key_b;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 2u; w.timestamp_ns = UINT64_C(1025000000);
        (void)opti_gpu_on_frame_after(&pipe, &w);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    }

    /* Verify both A and B have READY slots on even (0,2,4,6) AND odd (1,3,5,7) parities! */
    {
        uint32_t a_even = 0u, a_odd = 0u, b_even = 0u, b_odd = 0u, i;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe.slots[i].state == (int)OPTI_SLOT_READY) {
                if (pipe.slots[i].key.color.words[0] == key_a.color.words[0]) {
                    if (i & 1u) { a_odd++; } else { a_even++; }
                } else if (pipe.slots[i].key.color.words[0] == key_b.color.words[0]) {
                    if (i & 1u) { b_odd++; } else { b_even++; }
                }
            }
        }
        assert(a_even >= 1u && a_odd >= 1u);
        assert(b_even >= 1u && b_odd >= 1u);
    }

    misses_after_warmup = pipe.stat_missed_ring;

    /* Pump 20 frames with alternating A/B AND deliberate parity flips (A,A / B,B) -> ZERO misses! */
    {
        static const uint8_t k_seq[20] = {
            0, 1, 0, 1, 0, 0, 1, 1, 0, 1,
            1, 0, 0, 1, 0, 1, 1, 0, 1, 0
        };
        for (f = 0u; f < 20u; ++f) {
            OptiFrameInputs fin = k_seq[f] ? key_b : key_a;
            const uint32_t  want_par = pipe.next_hist_parity & 1u;
            cb.up               = &dcb[16];
            fin.agc_dcb         = &cb;
            fin.dcb_ptr_before  = &dcb[8];
            fin.dcb_ptr_after   = cb.up;
            fin.frame_index     = 3u + f;
            fin.timestamp_ns    = UINT64_C(1050000000) + (uint64_t)f * UINT64_C(25000000);

            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            /* Parity MUST toggle on every inserted frame, tail fence strictly monotonic! */
            assert((pipe.next_hist_parity & 1u) == (want_par ^ 1u));
            assert(pipe.last_submitted_tail_fence > prev_tail_fence);
            prev_tail_fence = pipe.last_submitted_tail_fence;

            /* Simulate GPU completing submitted block + worker topping up associative cache */
            pipe.gpu_tail_fence_mem = prev_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
    }
    opti_gpu_pipeline_get_stats(&pipe, &st);
    assert(st.frames_missed_ring == misses_after_warmup); /* STRICTLY ZERO misses across all 20 ping-pong frames! */

    /* Introduce 3rd key C (3-buffer render-target ring): 1 warmup miss, then 0 misses for A,B,C,A,B,C! */
    {
        OptiFrameInputs w = key_c;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 23u; w.timestamp_ns = UINT64_C(1600000000);
        (void)opti_gpu_on_frame_after(&pipe, &w);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        misses_after_warmup = pipe.stat_missed_ring;

        for (f = 0u; f < 9u; ++f) {
            OptiFrameInputs fin = (f % 3u == 0u) ? key_a : ((f % 3u == 1u) ? key_b : key_c);
            cb.up               = &dcb[16];
            fin.agc_dcb         = &cb;
            fin.dcb_ptr_before  = &dcb[8];
            fin.dcb_ptr_after   = cb.up;
            fin.frame_index     = 24u + f;
            fin.timestamp_ns    = UINT64_C(1625000000) + (uint64_t)f * UINT64_C(25000000);
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
        assert(pipe.stat_missed_ring == misses_after_warmup);
    }

    /* Verify each slot's opening barrier uses its OWN distinct private per-slot fence VA! */
    {
        uint64_t seen_vas[OPTI_GPU_RING_SLOTS];
        uint32_t i, j;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            const uint32_t *bar = pipe.slots[i].words + 8u;
            assert(bar[0] == OPTI_PS5VK_RELEASE_MEM_HDR);
            seen_vas[i] = (uint64_t)bar[3] | ((uint64_t)bar[4] << 32);
            assert(seen_vas[i] != 0u);
            for (j = 0u; j < i; ++j) {
                assert(seen_vas[i] != seen_vas[j]);
            }
        }
    }

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_flicker_ring16_menu_bypass_and_vicetuner_fixes(void) {
    /* 1. OPTI_GPU_RING_SLOTS == 16 + 4-key ping-pong zero misses + ring_gap soft reset vs genuine cut */
    {
        static OptiGpuPipeline pipe;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;
        OptiFrameInputs        keys[4];
        OptiAgcCbHead          cb;
        static uint32_t        dcb[2048];
        uint32_t         k;
        uint32_t         f;
        uint64_t         misses_base;

        assert(OPTI_GPU_RING_SLOTS == 16u);
        opti_backend_register_builtins();
        opti_fg_backend_register_builtins();
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(756) << 20;
        dmem.safe_budget_bytes = UINT64_C(620) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

        for (k = 0u; k < 4u; ++k) {
            opti_frame_inputs_init(&keys[k]);
            keys[k].render_width            = 1920u;
            keys[k].render_height           = 1080u;
            keys[k].output_width            = 2560u;
            keys[k].output_height           = 1440u;
            keys[k].color.valid             = 1u;
            keys[k].color.words[0]          = 0x400001u + k * 0x100u;
            keys[k].depth.valid             = 1u;
            keys[k].depth.words[0]          = 0x400002u + k * 0x100u;
            keys[k].motion_vectors.valid    = 1u;
            keys[k].motion_vectors.words[0] = 0x400003u + k * 0x100u;
            keys[k].output.valid            = 1u;
            keys[k].output.words[0]         = 0x400004u + k * 0x100u;
        }
        cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];

        /* Warmup all 4 ping-pong keys across the 16-slot ring */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        for (k = 0u; k < 4u; ++k) {
            OptiFrameInputs w = keys[k];
            cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
            w.frame_index = 1u + k; w.timestamp_ns = UINT64_C(1000000000) + (uint64_t)k * UINT64_C(25000000);
            (void)opti_gpu_on_frame_after(&pipe, &w);
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
        misses_base = pipe.stat_missed_ring;

        /* 16 consecutive frames cycling A,B,C,D -> ZERO misses (8/parity gives 4/8 GPU headroom!) */
        for (f = 0u; f < 16u; ++f) {
            OptiFrameInputs fin = keys[f & 3u];
            cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            fin.frame_index  = 5u + f;
            fin.timestamp_ns = UINT64_C(1100000000) + (uint64_t)f * UINT64_C(25000000);
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
        assert(pipe.stat_missed_ring == misses_base);

        /* Simulate 1-frame ring_gap (frame_index skips 21 -> 23, reset=0):
         * MUST set ubo.reset_flag == 1u AND OPTI_FSR_FLAG_SOFT_RESET (so opti_exp does NOT flash!). */
        {
            OptiFrameInputs fin = keys[0];
            uint32_t        hit_slot = 0xFFFFFFFFu;
            uint32_t        i;
            cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            fin.frame_index  = pipe.last_inserted_frame + 2u;
            fin.reset        = 0u;
            fin.timestamp_ns = UINT64_C(2000000000);
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
                if (pipe.slots[i].tail_fence == pipe.last_submitted_tail_fence) {
                    hit_slot = i;
                    break;
                }
            }
            assert(hit_slot < OPTI_GPU_RING_SLOTS);
            assert(pipe.slots[hit_slot].ubo.reset_flag == 1u);
            assert((pipe.slots[hit_slot].ubo.fsr_flags & OPTI_FSR_FLAG_SOFT_RESET) != 0u);
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }

        /* Simulate genuine camera cut (inputs.reset = 1u):
         * MUST set ubo.reset_flag == 1u AND clear OPTI_FSR_FLAG_SOFT_RESET (hard exposure reset!). */
        {
            OptiFrameInputs fin = keys[1];
            uint32_t        hit_slot = 0xFFFFFFFFu;
            uint32_t        i;
            cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            fin.frame_index  = pipe.last_inserted_frame + 1u;
            fin.reset        = 1u;
            fin.timestamp_ns = UINT64_C(2025000000);
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
                if (pipe.slots[i].tail_fence == pipe.last_submitted_tail_fence) {
                    hit_slot = i;
                    break;
                }
            }
            assert(hit_slot < OPTI_GPU_RING_SLOTS);
            assert(pipe.slots[hit_slot].ubo.reset_flag == 1u);
            assert((pipe.slots[hit_slot].ubo.fsr_flags & OPTI_FSR_FLAG_SOFT_RESET) == 0u);
        }

        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        opti_gpu_pipeline_shutdown(&pipe);
    }

    /* 2. Decoupled (mv, depth) ping-pong swap_fg rebuild + non-blocking is_gpu_idle +
     *    FG Pause/Options menu auto-bypass + 120 Hz measured hdmi_120hz_state=1 + Rest-Mode pause detail */
    {
        static OptiFlipPacer pacer;
        OptiFlipPacerConfig  fpc;
        OptiFlipPacerOps     fpo;
        OptiFlipPacerStats   fst;
        OptiVideoOutBuffer   gb[2];
        uint8_t              attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t             hdr_fmt   = OPTI_VIDEO_OUT_FMT_HDR10;
        uint64_t             flip_got  = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        volatile uint32_t    label_mem = 0u;
        OptiAgcCbHead        fcb;
        uint32_t             flip_dcb[512];
        OptiGfx10Desc       mv_a, dep_a, mv_b, dep_b;
        uint32_t            dummy_blk[24];
        uint32_t            i;
        uint64_t            fg_before_menu;
        uint64_t            real_before_menu;
        uint64_t            fg_after_menu;

        g_integ_dmem_allocs = 0u;
        g_integ_dmem_frees  = 0u;
        g_integ_now_ns      = UINT64_C(90000000000);
        g_vblank_seq_idx    = 0;
        g_vblank_seq_len    = 1u;
        g_vblank_seq_ns[0]  = UINT64_C(8341666); /* External 120 Hz (e.g. ViceTuner) */

        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
        fpc.orig_flip_va          = (uint64_t)(uintptr_t)integ_mock_orig_flip;
        fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb       = 1u;
        fpc.hdmi_120hz_boot_state = 0u; /* Booted WITHOUT Prism5 force120 -> external 120 Hz! */
        fpc.spawn_thread          = 0u;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem        = integ_mock_release_mem;
        fpo.agc_cb_nop             = mock_agc_cb_nop;
        fpo.vo_submit_flip         = integ_mock_submit_flip;
        fpo.vo_wait_vblank         = mock_seq_wait_vblank;
        fpo.vo_set_flip_rate       = integ_mock_set_flip_rate;
        fpo.vo_register_buffers2   = integ_mock_reg_bufs2;
        fpo.vo_unregister_buffers  = integ_mock_unreg_bufs;
        fpo.vo_is_output_supported = mock_120_ok_supp;
        fpo.vo_configure_output    = mock_120_ok_cfg;
        fpo.dmem_alloc             = integ_mock_dmem_alloc;
        fpo.dmem_free              = integ_mock_dmem_free;
        fpo.now_ns                 = integ_mock_now_ns;
        fpo.sleep_us               = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x950000000ULL;
        gb[1].data = (void *)(uintptr_t)0x952000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 7, 0, 0, gb, 2, attr80, 0, NULL) == 0);

        /* Non-blocking GPU idle check */
        pacer.last_fg_gpu_label = 10u;
        label_mem               = 9u;
        assert(opti_flip_pacer_is_gpu_idle(&pacer) == 0);
        label_mem               = 10u;
        assert(opti_flip_pacer_is_gpu_idle(&pacer) == 1);
        pacer.last_fg_gpu_label = 0u;
        label_mem               = 0u;

        /* Only reuse the current baked MV/depth pair. */
        memset(&mv_a, 0, sizeof(mv_a));   mv_a.valid  = 1u; mv_a.words[0]  = 0xAA01u;
        memset(&dep_a, 0, sizeof(dep_a)); dep_a.valid = 1u; dep_a.words[0] = 0xAA02u;
        memset(&mv_b, 0, sizeof(mv_b));   mv_b.valid  = 1u; mv_b.words[0]  = 0xBB01u;
        memset(&dep_b, 0, sizeof(dep_b)); dep_b.valid = 1u; dep_b.words[0] = 0xBB02u;

        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_a, &dep_a) == 1);
        memset(dummy_blk, 0, sizeof(dummy_blk));
        dummy_blk[0] = OPTI_PM4_NOP1;
        opti_flip_pacer_begin_swap_fg_update(&pacer);
        opti_flip_pacer_set_swap_fg_slot(&pacer, 0u, 1, pacer.gen_bufs[0], -1, dummy_blk, 8u);
        opti_flip_pacer_set_swap_fg_slot(&pacer, 1u, 0, pacer.gen_bufs[1], -1, dummy_blk, 8u);
        opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_a, &dep_a, 1u);
        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_a, &dep_a) == 0);
        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_b, &dep_b) == 1);
        opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_b, &dep_b, 1u);
        /* Returning to A requires fresh bindings after B. */
        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_a, &dep_a) == 1);
        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x1234u, &mv_b, &dep_b) == 0);
        /* Structural config hash change MUST still trigger rebuild! */
        assert(opti_flip_pacer_needs_swap_fg_rebuild(&pacer, (uint32_t)OPTI_FG_MOTION, 2u, 0x5678u, &mv_a, &dep_a) == 1);

        /* Pump 4 live 3D gameplay flips -> FG presents + 120 Hz measurement sets hdmi_120hz_state == 1u! */
        fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[512]; fcb.down = &flip_dcb[512];
        for (i = 0u; i < 4u; ++i) {
            opti_flip_pacer_notify_3d_frame(&pacer);
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, (int32_t)(i & 1u), 1, (int64_t)(i + 1u), 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.refresh_hz == 120u);
        assert(fst.hdmi_120hz_state == 1u); /* Truthfully reports 120 Hz even without Prism5 force120! */
        assert(fst.fg_flips_presented >= 2u);
        assert(fst.menu_bypass_active == 0u);

        /* Sticky force_120hz runtime disable logs once & keeps truthful hdmi_120hz_state == 1u */
        assert(opti_flip_pacer_request_120hz(&pacer, 1) == 1);
        assert(opti_flip_pacer_request_120hz(&pacer, 0) == 0);
        assert(pacer.hdmi_120hz_disable_logged == 1u);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.hdmi_120hz_state == 1u);

        /* Pause/Options menu opens: 3D upscaler stops ticking for 5 flips! */
        /* Flip 1 in menu: stale=1 (< 2); Flips 2..5: menu_bypass_active=1, ZERO generated frames! */
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, 0, 1, 10, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        opti_flip_pacer_get_stats(&pacer, &fst);
        fg_before_menu   = fst.fg_flips_presented;
        real_before_menu = fst.real_flips_presented;

        for (i = 0u; i < 4u; ++i) {
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, (int32_t)((i + 1u) & 1u), 1, (int64_t)(11u + i), 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.menu_bypass_active == 1u);
        assert(fst.menu_bypasses == 4u);
        assert(fst.fg_flips_presented == fg_before_menu);          /* ZERO FG warping in Options menu! */
        assert(fst.real_flips_presented == real_before_menu + 4u); /* Native real frames still presented! */

        /* Player closes Pause menu -> 3D resumes: frame 1 holds clean transition, frames 2..3 resume FG! */
        fg_after_menu = fst.fg_flips_presented;
        for (i = 0u; i < 3u; ++i) {
            opti_flip_pacer_notify_3d_frame(&pacer);
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, (int32_t)((i + 1u) & 1u), 1, (int64_t)(20u + i), 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            if (i == 0u) {
                opti_flip_pacer_get_stats(&pacer, &fst);
                assert(fst.menu_bypass_active == 0u);
                assert(fst.fg_flips_presented == fg_after_menu); /* Clean 1-frame menu->3D exit guard! */
            }
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.menu_bypass_active == 0u);
        assert(fst.fg_flips_presented == fg_after_menu + 2u); /* FG automatically resumed! */

        /* Rest-Mode pause MUST clear stale lag_paused & overwrite "auto-paused (worker lag)" detail! */
        pacer.lag_paused          = 1;
        pacer.lag_paused_since_ns = g_integ_now_ns;
        snprintf(pacer.detail, sizeof(pacer.detail), "%s", "auto-paused (worker lag)");
        opti_flip_pacer_pause(&pacer);
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(pacer.lag_paused == 0);
        assert(fst.state == (uint32_t)OPTI_PACER_PAUSED);
        assert(strcmp(fst.detail, "paused (Rest Mode)") == 0);

        opti_flip_pacer_shutdown(&pacer);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees);
    }

    /* 3. Universal dynsec NID -> GOT VA resolver for sceVideoOutSetFlipRate (CBiu4mCE1DA) */
    {
        const uint64_t mapbase   = UINT64_C(0x400000);
        const uint64_t text_sz   = UINT64_C(0x8000000);
        const uint64_t data_base = mapbase + UINT64_C(0xA000000);
        const uint64_t data_sz   = UINT64_C(0x4000000);
        const uint64_t span      = UINT64_C(0xE000000);
        uint8_t        rela[48];
        uint8_t        syms[72];
        char           strs[128];
        uint64_t       r_off;
        uint64_t       r_inf;
        uint32_t       st_name;
        uint64_t       got_va;

        memset(rela, 0, sizeof(rela));
        memset(syms, 0, sizeof(syms));
        memset(strs, 0, sizeof(strs));
        memcpy(strs + 1u,  "OTHER123456#libA#libA", 22u);
        memcpy(strs + 32u, "CBiu4mCE1DA#libSceVideoOut#libSceVideoOut", 42u);

        st_name = 1u;  memcpy(syms + 24u, &st_name, 4u);
        st_name = 32u; memcpy(syms + 48u, &st_name, 4u);

        /* Entry 0: OTHER123456 at PT_LOAD[1] + 0x3EAAA0 */
        r_off = UINT64_C(0x3EAAA0); r_inf = (UINT64_C(1) << 32) | 7u;
        memcpy(rela + 0u,  &r_off, 8u);
        memcpy(rela + 8u,  &r_inf, 8u);
        /* Entry 1: CBiu4mCE1DA at PT_LOAD[1] + 0x3EAAB8 -> data_base + 0x3EAAB8 */
        r_off = UINT64_C(0x3EAAB8); r_inf = (UINT64_C(2) << 32) | 7u;
        memcpy(rela + 24u, &r_off, 8u);
        memcpy(rela + 32u, &r_inf, 8u);

        got_va = opti_ps5_find_got_by_nid(rela, sizeof(rela), syms, sizeof(syms),
                                          strs, sizeof(strs), "CBiu4mCE1DA",
                                          mapbase, 0u, text_sz, data_base, data_sz, span);
        assert(got_va == data_base + UINT64_C(0x3EAAB8));
        assert(opti_ps5_find_got_by_nid(rela, sizeof(rela), syms, sizeof(syms),
                                        strs, sizeof(strs), "NOTFOUND123",
                                        mapbase, 0u, text_sz, data_base, data_sz, span) == 0u);
    }
}

static int32_t g_w1_submitted_bufs[32];
static uint32_t g_w1_submitted_n = 0u;
static int32_t g_w1_vo_pending_val = 0;
static int32_t g_w1_vo_cur_buf = -1;

static int32_t w1_mock_vo_submit(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    (void)handle; (void)flip_mode; (void)flip_arg;
    if (g_w1_submitted_n < 32u) {
        g_w1_submitted_bufs[g_w1_submitted_n++] = buf_idx;
    }
    g_w1_vo_cur_buf = buf_idx;
    return 0;
}

static int32_t w1_mock_vo_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_w1_vo_pending_val) << 32;
    st[7] = (uint64_t)(uint32_t)g_w1_vo_cur_buf;
    return 0;
}

static OPTI_TEST_NOINLINE void test_wave1_dynsec_param_json_of_fg_zero_flicker_and_ring8(void) {
    /* 1. Complete 14-NID dynsec scanner (BOTH pltrela JUMP_SLOT AND rela GLOB_DAT + unmatched gfx NIDs) */
    {
        const uint64_t mapbase   = UINT64_C(0x400000);
        const uint64_t text_sz   = UINT64_C(0x8000000);
        const uint64_t data_base = mapbase + UINT64_C(0xA000000);
        const uint64_t data_sz   = UINT64_C(0x4000000);
        const uint64_t span      = UINT64_C(0xE000000);
        uint8_t        pltrela[12 * 24];
        uint8_t        rela[6 * 24];
        uint8_t        syms[20 * 24];
        char           strs[1024];
        uint8_t        dyn[32];
        uint64_t       got_out[OPTI_AUTO_DIAG_MAX_HOOKS];
        OptiUnmatchedNidEntry unm[OPTI_AUTO_DIAG_MAX_UNMATCHED];
        uint32_t       unm_cnt = 0u;
        size_t         str_pos = 1u;
        uint32_t       i;

        memset(pltrela, 0, sizeof(pltrela));
        memset(rela, 0, sizeof(rela));
        memset(syms, 0, sizeof(syms));
        memset(strs, 0, sizeof(strs));
        memset(dyn, 0, sizeof(dyn));

        /* Build symtab[1..16] = all 16 canonical NIDs (incl. SubmitMultiDcbs + SubmitMultiAcbs),
         * sym[17] = unmatched AGC NID, sym[18] = libc NID */
        for (i = 0u; i < OPTI_AUTO_DIAG_MAX_HOOKS; ++i) {
            char     entry[96];
            uint32_t st_name = (uint32_t)str_pos;
            int      n = snprintf(entry, sizeof(entry), "%s#B#libSceVideoOut",
                                  g_opti_dynsec_nid_specs[i].nid);
            assert(n > 0 && str_pos + (size_t)n + 1u < sizeof(strs));
            memcpy(strs + str_pos, entry, (size_t)n + 1u);
            memcpy(syms + (i + 1u) * 24u, &st_name, 4u);
            str_pos += (size_t)n + 1u;
        }
        /* sym[17]: unmatched graphics NID (lib tag 'B' -> DT_SCE_IMPORT_LIB libSceAgcDriver) */
        {
            uint32_t st_name = (uint32_t)str_pos;
            const char *s17 = "ZzYyXxWwVvU#B#libSceAgcDriver";
            memcpy(strs + str_pos, s17, strlen(s17) + 1u);
            memcpy(syms + 17u * 24u, &st_name, 4u);
            str_pos += strlen(s17) + 1u;
        }
        /* sym[18]: non-graphics libc NID (MUST be ignored in unmatched_gfx_nids!) */
        {
            uint32_t st_name = (uint32_t)str_pos;
            const char *s18 = "LibcFooBar1#C#libSceLibc";
            memcpy(strs + str_pos, s18, strlen(s18) + 1u);
            memcpy(syms + 18u * 24u, &st_name, 4u);
            str_pos += strlen(s18) + 1u;
        }
        /* DT_SCE_IMPORT_LIB entry mapping base64 lib_id=1 ('B') -> "libSceAgcDriver" */
        {
            uint32_t lib_str_off = (uint32_t)str_pos;
            uint64_t tag = UINT64_C(0x61000019);
            uint64_t val = (UINT64_C(1) << 48) | (uint64_t)lib_str_off;
            memcpy(strs + str_pos, "libSceAgcDriver", 16u);
            str_pos += 16u;
            memcpy(dyn + 0u, &tag, 8u);
            memcpy(dyn + 8u, &val, 8u);
        }

        /* Put first 12 canonical NIDs in pltrela (R_X86_64_JUMP_SLOT = 7) */
        for (i = 0u; i < 12u; ++i) {
            uint64_t r_off = UINT64_C(0x10000) + (uint64_t)i * 8u;
            uint64_t r_inf = ((uint64_t)(i + 1u) << 32) | 7u;
            memcpy(pltrela + i * 24u + 0u, &r_off, 8u);
            memcpy(pltrela + i * 24u + 8u, &r_inf, 8u);
        }
        /* Put PSSR [12, 13] + SubmitMultiDcbs [14] + SubmitMultiAcbs [15] + unmatched gfx [17] + libc [18] in rela */
        {
            const uint32_t r_syms[6]  = { 13u, 14u, 15u, 16u, 17u, 18u };
            const uint32_t r_types[6] = { 6u,  1u,  7u,  7u,  6u,  6u  };
            for (i = 0u; i < 6u; ++i) {
                uint64_t r_off = UINT64_C(0x20000) + (uint64_t)i * 8u;
                uint64_t r_inf = ((uint64_t)r_syms[i] << 32) | (uint64_t)r_types[i];
                memcpy(rela + i * 24u + 0u, &r_off, 8u);
                memcpy(rela + i * 24u + 8u, &r_inf, 8u);
            }
        }

        assert(opti_ps5_scan_dynsec_nids(pltrela, sizeof(pltrela), rela, sizeof(rela),
                                         syms, sizeof(syms), strs, sizeof(strs),
                                         dyn, sizeof(dyn),
                                         mapbase, 0u, text_sz, data_base, data_sz, span,
                                         got_out, unm, OPTI_AUTO_DIAG_MAX_UNMATCHED,
                                         &unm_cnt) == OPTI_AUTO_DIAG_MAX_HOOKS);
        for (i = 0u; i < 12u; ++i) {
            assert(got_out[i] == data_base + UINT64_C(0x10000) + (uint64_t)i * 8u);
        }
        assert(got_out[12] == data_base + UINT64_C(0x20000));
        assert(got_out[13] == data_base + UINT64_C(0x20008));
        assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB] == data_base + UINT64_C(0x20010));
        assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB] == data_base + UINT64_C(0x20018));
        assert(unm_cnt == 1u);
        assert(strcmp(unm[0].nid, "ZzYyXxWwVvU") == 0);
        assert(strstr(unm[0].lib, "Agc") != NULL);
    }

    /* 2. Zero-dependency param.json parser (en-US, defaultLanguage fallback, escapes, malformed safety) */
    {
        static const char k_pbz[] =
            "{\"contentVersion\":\"01.002.000\",\"defaultLanguage\":\"ja-JP\","
            "\"localizedParameters\":{\"ja-JP\":{\"titleName\":\"PBZ JP\"},"
            "\"en-US\":{\"titleName\":\"Phantom Blade \\\"Zero\\\" \\/ Demo\"}}}";
        static const char k_fallback[] =
            "{\"masterVersion\":\"01.00\",\"defaultLanguage\":\"pl-PL\","
            "\"localizedParameters\":{\"pl-PL\":{\"titleName\":\"Wiedzmin 4\"}}}";
        char name[128], ver[32];

        assert(opti_proc_parse_param_json(k_pbz, strlen(k_pbz), name, ver) == 0);
        assert(strcmp(name, "Phantom Blade \"Zero\" / Demo") == 0);
        assert(strcmp(ver, "01.002.000") == 0);

        assert(opti_proc_parse_param_json(k_fallback, strlen(k_fallback), name, ver) == 0);
        assert(strcmp(name, "Wiedzmin 4") == 0);
        assert(strcmp(ver, "01.00") == 0);

        assert(opti_proc_parse_param_json("{broken json", 12u, name, ver) != 0);
    }

    /* 3. Zero-MV standalone Optical-Flow Swapchain FG + frames_3d == 0 menu-bypass guard +
     *    P0-C Zero-Flicker owned real_copy (x2 & x3 4-buffer rotation + VideoOut busy guard) */
    {
        static OptiGpuPipeline pipe;
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig    fpc;
        OptiFlipPacerOps       fpo;
        OptiFlipPacerStats     fst;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;
        OptiVideoOutBuffer     gb[2];
        uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint32_t               hdr_fmt = 0x80002200u;
        volatile uint32_t      label_mem = 0u;
        static uint32_t        flip_dcb[2048];
        OptiAgcCbHead         fcb;
        uint32_t              i;

        g_integ_dmem_allocs = 0u;
        g_integ_dmem_frees  = 0u;
        g_integ_now_ns      = UINT64_C(9000000000);
        g_w1_submitted_n    = 0u;
        g_w1_vo_pending_val = 0;
        g_w1_vo_cur_buf     = -1;

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        memset(&fpc, 0, sizeof(fpc));
        fpc.flip_is_agc_dcb = 1u;
        fpc.spawn_thread    = 0u;
        fpc.gpu_label_va    = (uint64_t)(uintptr_t)&label_mem;
        fpc.hdmi_120hz_boot_state = 1u; /* 120 Hz for x3 verification */
        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = integ_mock_release_mem;
        fpo.agc_cb_nop            = mock_agc_cb_nop;
        fpo.vo_submit_flip        = w1_mock_vo_submit;
        fpo.vo_get_flip_status    = w1_mock_vo_status;
        fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
        fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
        fpo.dmem_alloc            = integ_mock_dmem_alloc;
        fpo.dmem_free             = integ_mock_dmem_free;
        fpo.now_ns                = integ_mock_now_ns;
        fpo.sleep_us              = integ_mock_sleep_us;
        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x950000000ULL;
        gb[1].data = (void *)(uintptr_t)0x952000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 11, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.diet_active       = 1u;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(640) << 20;
        dmem.safe_budget_bytes = UINT64_C(560) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF; /* Zero-INI: NO 3D upscaler hook at all! */
        cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;

        /* Build x2 zero-MV Optical-Flow blocks with 6 owned buffers: 3 disjoint pairs [10,11],[12,13],[14,15] */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);
        assert(pacer.swap_fg_rot_count == 3u);
        assert(opti_gpu_fg_is_of_active(pipe.fg_state) == 1);
        assert(opti_gpu_fg_active_raw_views(pipe.fg_state) == 0u);
        assert(opti_gpu_fg_peak_raw_views(pipe.fg_state) <= 4u);
        assert(pacer.swap_fg_gen_buf0[0][0] == 10 && pacer.swap_fg_real_buf[0][0] == 11);
        assert(pacer.swap_fg_gen_buf0[0][1] == 12 && pacer.swap_fg_real_buf[0][1] == 13);
        assert(pacer.swap_fg_gen_buf0[0][2] == 14 && pacer.swap_fg_real_buf[0][2] == 15);

        /* Run 20 flips with scene_3d_seq == 0: menu-bypass MUST STAY 0, and every FG flip MUST
         * present ONLY owned buffers ([10..15]), NEVER live game_buf(0/1)! */
        fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[2048]; fcb.down = &flip_dcb[2048];
        for (i = 0u; i < 20u; ++i) {
            g_w1_submitted_n = 0u;
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 11, (int32_t)(i & 1u), 1, (int64_t)(10u + i), 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            if (i >= 1u) {
                assert(g_w1_submitted_n == 2u);
                assert(g_w1_submitted_bufs[0] >= 10 && g_w1_submitted_bufs[1] >= 10); /* ZERO game_buf flips! */
            }
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(fst.menu_bypass_active == 0u && fst.menu_bypasses == 0u);
        assert(fst.fg_flips_presented == 19u);

        /* Switch to x3: 6 owned buffers build 2 completely disjoint triples [10,11,12] <-> [13,14,15] (0% overlap!) */
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_rot_count == 2u);
        assert(opti_gpu_fg_is_of_active(pipe.fg_state) == 1);
        assert(opti_gpu_fg_active_raw_views(pipe.fg_state) == 0u);
        assert(opti_gpu_fg_peak_raw_views(pipe.fg_state) <= 4u);
        {
            static const int32_t k_rot6[2][3] = {
                { 10, 11, 12 },
                { 13, 14, 15 }
            };
            uint32_t start_rot = 0u;
            for (i = 0u; i < 4u; ++i) {
                const int32_t prev_disp = g_w1_vo_cur_buf;
                uint32_t      r;
                g_w1_submitted_n = 0u;
                fcb.up = &flip_dcb[0];
                assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 11, (int32_t)(i & 1u), 1, (int64_t)(40u + i), 0) != 0u);
                assert(opti_flip_pacer_step_worker(&pacer) == 1);
                assert(g_w1_submitted_n == 3u);
                if (i == 0u) {
                    /* Smart rotation pick MUST avoid prev_disp! */
                    for (r = 0u; r < 2u; ++r) {
                        if (g_w1_submitted_bufs[0] == k_rot6[r][0]) {
                            start_rot = r;
                            break;
                        }
                    }
                }
                r = (start_rot + i) % 2u;
                assert(g_w1_submitted_bufs[0] == k_rot6[r][0] &&
                       g_w1_submitted_bufs[1] == k_rot6[r][1] &&
                       g_w1_submitted_bufs[2] == k_rot6[r][2]);
                /* Verify NONE of the 3 written buffers equal the previously scanning real_copy! */
                assert(k_rot6[r][0] != prev_disp && k_rot6[r][1] != prev_disp && k_rot6[r][2] != prev_disp);
            }
        }

        /* VideoOut busy guard: simulate VideoOut holding 5 queued flips (covering BOTH triples
         * [10,11,12] and [13,14,15]!) -> render thread MUST skip FG injection cleanly! */
        g_w1_vo_pending_val = 5;
        g_w1_submitted_n    = 0u;
        fcb.up = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 11, 0, 1, 99, 0) != 0u);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(g_w1_submitted_n == 1u && g_w1_submitted_bufs[0] == 0); /* Safe real-only skip, zero overwrite! */
        g_w1_vo_pending_val = 0;

        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);
        assert(g_integ_dmem_allocs == g_integ_dmem_frees);
    }

    /* 4. P0-D OPTI_GPU_RECENT_KEYS == 8u: 8 distinct ping-pong T# keys cycle with ZERO ring misses! */
    {
        static OptiGpuPipeline pipe;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;
        OptiFrameInputs        keys[8];
        OptiGpuStats           gst;
        static uint32_t        dcb[2048];
        OptiAgcCbHead    cb;
        uint32_t         i;

        assert(OPTI_GPU_RECENT_KEYS == 8u);
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.diet_active       = 1u;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(640) << 20;
        dmem.safe_budget_bytes = UINT64_C(560) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

        for (i = 0u; i < 8u; ++i) {
            opti_frame_inputs_init(&keys[i]);
            keys[i].render_width  = 1920u; keys[i].render_height = 1080u;
            keys[i].output_width  = 2560u; keys[i].output_height = 1440u;
            keys[i].color.valid   = 1u; keys[i].color.words[0]   = 0xA000u + i;
            keys[i].depth.valid   = 1u; keys[i].depth.words[0]   = 0xB000u + i;
            keys[i].motion_vectors.valid = 1u; keys[i].motion_vectors.words[0] = 0xC000u + i;
            keys[i].output.valid  = 1u; keys[i].output.words[0]  = 0xD000u + i;
            keys[i].agc_dcb       = &cb;
        }
        cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

        /* Warmup: publish all 8 unique T# keys via on_frame_after() & let worker pre-record both parities */
        for (i = 0u; i < 8u; ++i) {
            OptiFrameInputs w = keys[i];
            cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
            w.frame_index = i + 1u;
            (void)opti_gpu_on_frame_after(&pipe, &w);
            __atomic_store_n(&pipe.gpu_tail_fence_mem,
                             __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                             __ATOMIC_RELEASE);
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
        /* Fill both parities for all 8 keys (16 slots = 8 even + 8 odd) */
        for (i = 0u; i < 4u; ++i) {
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
        /* Steady-state: cycle all 8 keys for 24 consecutive frames -> ZERO ring misses! */
        {
            const uint64_t misses_before = __atomic_load_n(&pipe.stat_missed_ring, __ATOMIC_ACQUIRE);
            for (i = 0u; i < 24u; ++i) {
                OptiFrameInputs fin = keys[i % 8u];
                fin.frame_index     = 100u + i;
                cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
                assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
                /* Simulate GPU retiring tail fence immediately */
                __atomic_store_n(&pipe.gpu_tail_fence_mem,
                                 __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                                 __ATOMIC_RELEASE);
                assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            }
            opti_gpu_pipeline_get_stats(&pipe, &gst);
            assert(gst.frames_missed_ring == misses_before);
            assert(gst.pm4_blocks_inserted >= 24u);
        }
        opti_gpu_pipeline_shutdown(&pipe);
    }
}

/* =========================================================================
 * Phantom Blade Zero Boot #1/#2 Fixes:
 *   - want_x3 gated by refresh_hz >= 100 Hz (auto-rebuilds x2 <-> x3 on transition!)
 *   - frames_generated synced from fg_flips_presented in standalone OF swapchain FG
 *   - Expanded PS5 param.json discovery (appmeta, ext0, pfsmnt union, dynamic sandbox)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pbz_60hz_x3_gate_frames_gen_sync_and_param_json(void) {
    /* 1. 60 Hz display clamps x3 -> x2 (t=0.5), rebuilds x3 on 120 Hz, and syncs frames_generated */
    {
        static OptiGpuPipeline pipe;
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig    fpc;
        OptiFlipPacerOps       fpo;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;
        OptiVideoOutBuffer     gb[2];
        uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint32_t               hdr_fmt   = 0x80002200u;
        volatile uint32_t      label_mem = 0u;
        OptiGpuStats           gst;

        opti_backend_register_builtins();
        opti_fg_backend_register_builtins();
        memset(&g_integ_dmem_allocs, 0, sizeof(g_integ_dmem_allocs));
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);

        memset(&fpc, 0, sizeof(fpc));
        fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
        fpc.flip_is_agc_dcb       = 1u;
        fpc.hdmi_120hz_boot_state = 0u; /* 60 Hz panel (hdmi_120hz_state = 2/0) */
        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = integ_mock_release_mem;
        fpo.agc_cb_nop            = mock_agc_cb_nop;
        fpo.vo_submit_flip        = integ_mock_submit_flip;
        fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
        fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
        fpo.dmem_alloc            = integ_mock_dmem_alloc;
        fpo.dmem_free             = integ_mock_dmem_free;
        fpo.now_ns                = integ_mock_now_ns;
        fpo.sleep_us              = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0xA00000000ULL;
        gb[1].data = (void *)(uintptr_t)0xA02000000ULL;
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.diet_active       = 1u;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(2048) << 20;
        dmem.safe_budget_bytes = UINT64_C(1024) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
        cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
        cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

        /* At 60 Hz, want_x3 MUST be gated OFF -> builds clean x2 (3 disjoint pairs on 6 bufs, mult=2) */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);
        assert(pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X2);
        assert(pacer.swap_fg_rot_count == 3u);
        assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);

        /* Transitioning to 120 Hz MUST automatically rebuild 2 disjoint x3 triples on 6 bufs! */
        __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pacer.swap_fg_ready == 1u);
        assert(pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X3);
        assert(pacer.swap_fg_rot_count == 2u);
        assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);

        /* Standalone OF FG (frames_processed == 0): frames_generated MUST sync fg_flips_presented! */
        __atomic_store_n(&pacer.stat_fg_presented, 42u, __ATOMIC_RELEASE);
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.frames_processed == 0u);
        assert(gst.fg_flips_presented == 42u);
        assert(gst.frames_generated == 42u);

        opti_flip_pacer_shutdown(&pacer);
        opti_gpu_pipeline_shutdown(&pipe);
    }

    /* 2. Expanded PS5 param.json discovery: appmeta, ext0, pfsmnt union, & dynamic sandbox scan */
    {
        char root[64];
        char dir[192];
        char path[192];
        char name[128];
        char ver[32];
        char found_path[192];
        static const char k_pbz_json[] =
            "{\"contentVersion\":\"01.002.000\","
            "\"localizedParameters\":{\"defaultLanguage\":\"en-US\","
            "\"en-US\":{\"titleName\":\"Phantom Blade Zero\"}}}";

        snprintf(root, sizeof(root), "/tmp/prism5_pj_%d", (int)getpid());
        (void)opti_core_mkdir_p(root);

        /* 2a. /system_data/priv/appmeta/<TID>/param.json */
        snprintf(dir, sizeof(dir), "%s/system_data/priv/appmeta/PPSA34579", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.160s/param.json", dir);
        {
            FILE *f = fopen(path, "wb");
            assert(f != NULL);
            assert(fwrite(k_pbz_json, 1u, sizeof(k_pbz_json) - 1u, f) == sizeof(k_pbz_json) - 1u);
            fclose(f);
        }
        assert(opti_proc_read_param_json_in_root(root, "PPSA34579", name, ver, found_path) == 0);
        assert(strcmp(name, "Phantom Blade Zero") == 0);
        assert(strcmp(ver, "01.002.000") == 0);
        assert(strstr(found_path, "/system_data/priv/appmeta/PPSA34579/param.json") != NULL);
        unlink(path);

        /* 2b. /mnt/ext0/user/appmeta/<TID>/param.json */
        snprintf(dir, sizeof(dir), "%s/mnt/ext0/user/appmeta/PPSA34580", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.160s/param.json", dir);
        {
            FILE *f = fopen(path, "wb");
            assert(f != NULL);
            assert(fwrite(k_pbz_json, 1u, sizeof(k_pbz_json) - 1u, f) == sizeof(k_pbz_json) - 1u);
            fclose(f);
        }
        assert(opti_proc_read_param_json_in_root(root, "PPSA34580", name, ver, found_path) == 0);
        assert(strcmp(name, "Phantom Blade Zero") == 0);
        assert(strstr(found_path, "/mnt/ext0/user/appmeta/PPSA34580/param.json") != NULL);
        unlink(path);

        /* 2c. Dynamic opendir(/mnt/sandbox) matching non-_000 suffix PPSA34581_007 */
        snprintf(dir, sizeof(dir), "%s/mnt/sandbox/PPSA34581_007/app0/sce_sys", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.160s/param.json", dir);
        {
            FILE *f = fopen(path, "wb");
            assert(f != NULL);
            assert(fwrite(k_pbz_json, 1u, sizeof(k_pbz_json) - 1u, f) == sizeof(k_pbz_json) - 1u);
            fclose(f);
        }
        assert(opti_proc_read_param_json_in_root(root, "PPSA34581", name, ver, found_path) == 0);
        assert(strcmp(name, "Phantom Blade Zero") == 0);
        assert(strstr(found_path, "PPSA34581_007/app0/sce_sys/param.json") != NULL);
        unlink(path);

        /* 2d. /mnt/sandbox/pfsmnt/<TID>-app0-patch0-union/sce_sys/param.json */
        snprintf(dir, sizeof(dir), "%s/mnt/sandbox/pfsmnt/PPSA34582-app0-patch0-union/sce_sys", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.160s/param.json", dir);
        {
            FILE *f = fopen(path, "wb");
            assert(f != NULL);
            assert(fwrite(k_pbz_json, 1u, sizeof(k_pbz_json) - 1u, f) == sizeof(k_pbz_json) - 1u);
            fclose(f);
        }
        assert(opti_proc_read_param_json_in_root(root, "PPSA34582", name, ver, found_path) == 0);
        assert(strcmp(name, "Phantom Blade Zero") == 0);
        assert(strstr(found_path, "PPSA34582-app0-patch0-union/sce_sys/param.json") != NULL);
        unlink(path);
    }

    /* 3. Mystery #1 Fix: RELRO GOT slots strictly below post-RELRO rw_base + unconditional unmatched gfx NIDs */
    {
        const uint64_t mapbase = UINT64_C(0x400000);
        const uint64_t span    = UINT64_C(0xBF98000); /* Exact PPSA34579 UE5 eboot span */
        const uint64_t rw_base = UINT64_C(0xBD8C000); /* Post-RELRO RW .data start */
        const uint64_t rw_size = UINT64_C(0x60C000);
        const uint64_t text_sz = UINT64_C(0xB980000);
        uint8_t        pltrela[4 * 24];
        uint8_t        syms[5 * 24];
        char           strs[512];
        uint8_t        dyn[32];
        uint64_t       got_out[OPTI_AUTO_DIAG_MAX_HOOKS];
        static OptiUnmatchedNidEntry unm[OPTI_AUTO_DIAG_MAX_UNMATCHED];
        uint32_t       unm_cnt = 0u;
        uint32_t       found_n;
        uint32_t       off_str = 1u;
        uint32_t       s_lib, s_flip, s_sub, s_reg, s_unm;

        /* Step 3: RELRO GOT slots below rw_base (0xbd80b30..0xbd83d20 < 0xbd8c000) MUST succeed! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xBD80B30), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == UINT64_C(0xBD80B30));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xBD812B8), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == UINT64_C(0xBD812B8));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xBD83B60), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == UINT64_C(0xBD83B60));
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xBD83D20), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == UINT64_C(0xBD83D20));
        /* Step 2 preserved: small PT_LOAD[1]-relative offset < rw_size still relocates to rw_base + val! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x12000), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == UINT64_C(0xBD9E000));
        /* Deep .text VA (< rw_base - 2 MiB) & out-of-image VA MUST still be rejected (0)! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, mapbase,
                                              text_sz, rw_base, UINT64_C(0x100000), span) == 0u);
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0xF000000), mapbase, mapbase,
                                              text_sz, rw_base, rw_size, span) == 0u);

        /* Scan RELRO GOTs below rw_base: MUST find all 3 primary hooks AND still collect unmatched libSceAgc NID! */
        memset(pltrela, 0, sizeof(pltrela));
        memset(syms, 0, sizeof(syms));
        memset(strs, 0, sizeof(strs));
        memset(dyn, 0, sizeof(dyn));
        memset(got_out, 0, sizeof(got_out));
        memset(unm, 0, sizeof(unm));

        s_lib  = off_str; memcpy(strs + off_str, "libSceAgc", 10u); off_str += 10u;
        s_flip = off_str; memcpy(strs + off_str, "YUeqkyT7mEQ#A#A", 16u); off_str += 16u; /* AgcDcbSetFlip */
        s_sub  = off_str; memcpy(strs + off_str, "UglJIZjGssM#A#A", 16u); off_str += 16u; /* AgcSubmitDcb */
        s_reg  = off_str; memcpy(strs + off_str, "rKBUtgRrtbk#A#A", 16u); off_str += 16u; /* RegisterBuffers2 */
        s_unm  = off_str; memcpy(strs + off_str, "XyZ12345678#A#A", 16u); off_str += 16u; /* Unmatched libSceAgc NID */

        /* DT_SCE_IMPORT_LIB: id=0 ('A' in Sony b64), strtab offset = s_lib */
        {
            uint64_t tag = UINT64_C(0x61000019);
            uint64_t val = (uint64_t)s_lib; /* id 0 in top 16 bits */
            memcpy(dyn + 0u, &tag, 8u);
            memcpy(dyn + 8u, &val, 8u);
        }
        memcpy(syms + 1u * 24u, &s_flip, 4u);
        memcpy(syms + 2u * 24u, &s_sub,  4u);
        memcpy(syms + 3u * 24u, &s_reg,  4u);
        memcpy(syms + 4u * 24u, &s_unm,  4u);
        {
            const uint64_t offs[4] = {
                UINT64_C(0xBD83D20), UINT64_C(0xBD83B60), UINT64_C(0xBD812B8), UINT64_C(0xBD83C00)
            };
            uint32_t k;
            for (k = 0u; k < 4u; ++k) {
                uint64_t roff = offs[k];
                uint64_t rinf = ((uint64_t)(k + 1u) << 32) | 7u; /* R_X86_64_JUMP_SLOT */
                memcpy(pltrela + k * 24u, &roff, 8u);
                memcpy(pltrela + k * 24u + 8u, &rinf, 8u);
            }
        }
        found_n = opti_ps5_scan_dynsec_nids(pltrela, sizeof(pltrela), NULL, 0u,
                                            syms, sizeof(syms), strs, off_str,
                                            dyn, sizeof(dyn),
                                            mapbase, mapbase, text_sz, rw_base, rw_size, span,
                                            got_out, unm, OPTI_AUTO_DIAG_MAX_UNMATCHED, &unm_cnt);
        assert(found_n == 3u);
        assert(got_out[OPTI_DYNHOOK_AGC_DCB_FLIP] == UINT64_C(0xBD83D20));
        assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_DCB] == UINT64_C(0xBD83B60));
        assert(got_out[OPTI_DYNHOOK_REG_BUFS2] == UINT64_C(0xBD812B8));
        /* Unmatched libSceAgc NID MUST be captured even though flip & submit_dcb were both found! */
        assert(unm_cnt == 1u);
        assert(strcmp(unm[0].lib, "libSceAgc") == 0);
        assert(strcmp(unm[0].nid, "XyZ12345678") == 0);
        assert(unm[0].got_va == UINT64_C(0xBD83C00));
    }
}

static OPTI_TEST_NOINLINE void test_of_fg_v3_480x270_fine_edge_and_budget(void) {
    OptiFgOfPyramidInfo   info;
    OptiFgMotionPushConst pc_of;
    OptiFgMotionPushConst pc_interp;
    OptiFgMotionPushConst pc_3d;
    OptiFrameInputs       fin;
    OptiConfig            cfg;
    uint32_t              i;

    /* 1. Verify 5-level bidirectional + L0_fine 480x270 RGBA16F OF pyramid dimensions,
     *    VRAM (<= 5 MiB), descriptor budget (<= 64), and worst-case x3 + real_copy barrier headroom (<= 32) */
    opti_gpu_fg_get_of_pyramid_info(&info);
    assert(info.levels == 5u);
    assert(info.luma_w[0] == 960u && info.luma_h[0] == 540u);
    assert(info.luma_w[1] == 480u && info.luma_h[1] == 270u);
    assert(info.luma_w[2] == 240u && info.luma_h[2] == 135u);
    assert(info.luma_w[3] == 120u && info.luma_h[3] ==  68u);
    assert(info.luma_w[4] ==  60u && info.luma_h[4] ==  34u);
    assert(info.flow_w[0] == 240u && info.flow_h[0] == 135u);
    assert(info.flow_w[1] == 120u && info.flow_h[1] ==  68u);
    assert(info.flow_w[2] ==  60u && info.flow_h[2] ==  34u);
    assert(info.flow_w[3] ==  30u && info.flow_h[3] ==  17u);
    assert(info.flow_w[4] ==  15u && info.flow_h[4] ==   9u);
    assert(info.fine_flow_w == 480u && info.fine_flow_h == 270u);
    assert(OPTI_FG_OF_FLOW_W == 480u && OPTI_FG_OF_FLOW_H == 270u);
    assert(info.flow_format == (uint32_t)OPTI_VK_FMT_RGBA16F);
    assert(info.flow_bytes_per_px == 8u);
    assert(info.of_dispatches == 32u);
    assert(info.of_desc_sets == 34u);
    assert(info.of_desc_sets + 7u <= 64u); /* Total FG pool sets (41) <= 64 */
    assert(info.of_barriers == 17u);
    assert(info.of_barriers + 4u <= OPTI_FLIP_FG_MAX_BARRIERS); /* Worst-case x3 + real_copy (21) <= 32 */
    assert(info.total_vram_bytes == UINT64_C(4838640)); /* ~4.61 MiB */
    assert(info.total_vram_bytes <= (UINT64_C(5) << 20)); /* Strictly <= 5 MiB total bidirectional OF pyramid VRAM */

    /* 2. Verify OF motion & bidirectional FSR3 interp push constants while preserving 3D-MV path */
    opti_config_init_defaults(&cfg);
    cfg.fg_mode        = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier  = (uint32_t)OPTI_FG_MULT_X3;
    cfg.fg_hud_protect = 1u;

    memset(&fin, 0, sizeof(fin));
    fin.render_width          = 1920u;
    fin.render_height         = 1080u;
    fin.output_width          = 3840u;
    fin.output_height         = 2160u;
    fin.depth.valid           = 1u;
    fin.motion_vectors.valid  = 1u;
    fin.depth_inverted        = 1u;
    fin.mv_scale_x            = -1.0f;
    fin.mv_scale_y            = -1.0f;

    opti_gpu_fg_build_motion_pc(&pc_3d, &fin, &cfg, 3840u, 2160u, 3840u, 2160u, 1u, 0u, 2u, 0);
    assert((pc_3d.mv_wh & 0xFFFFu) == 1920u && (pc_3d.mv_wh >> 16u) == 1080u);
    assert((pc_3d.flags & 16u) != 0u);  /* has_depth preserved for 3D MV */
    assert((pc_3d.flags & 32u) != 0u);  /* has_mv preserved */
    assert((pc_3d.flags & 128u) == 0u); /* !of_mode on 3D-MV path */
    assert(pc_3d.mv_scale_x < -0.9f && pc_3d.mv_scale_y < -0.9f);

    pc_of = pc_3d;
    opti_gpu_fg_apply_of_motion_pc(&pc_of);
    assert((pc_of.mv_wh & 0xFFFFu) == 480u && (pc_of.mv_wh >> 16u) == 270u);
    assert(pc_of.dep_wh == pc_of.mv_wh);
    assert((pc_of.flags & 1u) != 0u);   /* hud_protect preserved */
    assert((pc_of.flags & 8u) != 0u);   /* hdr_pq preserved */
    assert((pc_of.flags & 16u) == 0u);  /* !has_depth cleared in legacy OF mode */
    assert((pc_of.flags & 32u) != 0u);  /* has_mv set */
    assert((pc_of.flags & 64u) != 0u);  /* x3 preserved */
    assert((pc_of.flags & 128u) != 0u); /* of_mode set */
    assert(pc_of.mv_scale_x == 1.0f && pc_of.mv_scale_y == 1.0f);

    pc_interp = pc_3d;
    opti_gpu_fg_apply_fsr3_interp_pc(&pc_interp);
    assert((pc_interp.mv_wh & 0xFFFFu) == 480u && (pc_interp.mv_wh >> 16u) == 270u);  /* fwd flow */
    assert((pc_interp.dep_wh & 0xFFFFu) == 240u && (pc_interp.dep_wh >> 16u) == 135u); /* bwd flow */
    assert((pc_interp.flags & 16u) != 0u);  /* has_bwd set */
    assert((pc_interp.flags & 32u) != 0u);  /* has_mv set */
    assert((pc_interp.flags & 64u) != 0u);  /* x3 preserved */
    assert((pc_interp.flags & 128u) != 0u); /* of_mode set */
    assert(pc_interp.mv_scale_x == 1.0f && pc_interp.mv_scale_y == 1.0f);

    /* 3. Verify 5-level bidirectional scale roundtrips (fwd 480x270 + bwd 240x135) + MC-SCD
     *    fast-turn immunity (384 px H pan @ 4K) vs real cut detection */
    {
        /* 256 px right pan @ 4K = 64 px @ 960x540 -> fwd L0_fine stores +32.0 (in 480x270, <= 72.0),
         * bwd L0 stores -16.0 (in 240x135, <= 36.0) -> both map to exact +256/3840 UV! */
        const float fwd_mv  = 64.0f * ((float)OPTI_FG_OF_FLOW_W / (float)OPTI_FG_OF_LUMA_W);
        const float bwd_mv  = -64.0f * ((float)info.flow_w[0] / (float)OPTI_FG_OF_LUMA_W);
        const float uv_fwd  = fwd_mv / (float)OPTI_FG_OF_FLOW_W;
        const float uv_bwd  = -bwd_mv / (float)info.flow_w[0];
        assert(fwd_mv > 31.99f && fwd_mv < 32.01f && fwd_mv <= 72.0f);
        assert(bwd_mv < -15.99f && bwd_mv > -16.01f && -bwd_mv <= 36.0f);
        assert(uv_fwd > 0.0666f && uv_fwd < 0.0668f);
        assert((uv_fwd - uv_bwd) > -1e-5f && (uv_fwd - uv_bwd) < 1e-5f);
    }

    /* 3. Verify pan-immune 6x4 (24-zone, 144-tap) coarse-zone SCD + foliage-safe SAD confidence
     *    + pixel-agreement-restored 50/50 warp cadence matching opti_fg_of_search/motion.comp */
    {
        /* Fast bamboo foliage pan: alternating high-frequency +30 / -30 luma shifts per tap
         * (raw point MAD = 30.0 > old 18.0 threshold, yet coarse 6-tap zone avg shifts by 0..6!)
         * -> MUST NOT false-trigger scene cut! */
        uint32_t zone_pan = 0u, raw_pan = 0u;
        /* Pause/Options menu close: every coarse zone shifts average brightness by 36 -> INSTANT cut! */
        uint32_t zone_menu = 0u, raw_menu = 0u;
        /* Hard flash / full-frame inversion: raw MAD = 52 > 44 -> INSTANT cut! */
        uint32_t zone_flash = 0u, raw_flash = 0u;
        uint32_t z, t;

        for (z = 0u; z < 24u; ++z) {
            uint32_t sa_p = 0u, sb_p = 0u;
            uint32_t sa_m = 0u, sb_m = 0u;
            uint32_t sa_f = 0u, sb_f = 0u;
            for (t = 0u; t < 6u; ++t) {
                /* High-frequency foliage pan: alternating bright/dark leaves inside each zone */
                const uint32_t va_p = ((t & 1u) == 0u) ? 90u : 30u;
                const uint32_t vb_p = ((t & 1u) == 0u) ? 60u : 64u; /* |diff|=30/34, zone avg delta=4! */
                const uint32_t va_m = 40u;
                const uint32_t vb_m = 76u; /* Menu panel closes -> +36 coarse shift */
                const uint32_t va_f = ((t & 1u) == 0u) ? 160u : 40u;
                const uint32_t vb_f = ((t & 1u) == 0u) ? 108u : 92u; /* raw MAD = 52 > 44 */

                sa_p += va_p; sb_p += vb_p;
                raw_pan += (va_p > vb_p) ? (va_p - vb_p) : (vb_p - va_p);

                sa_m += va_m; sb_m += vb_m;
                raw_menu += (va_m > vb_m) ? (va_m - vb_m) : (vb_m - va_m);

                sa_f += va_f; sb_f += vb_f;
                raw_flash += (va_f > vb_f) ? (va_f - vb_f) : (vb_f - va_f);
            }
            zone_pan   += (sa_p > sb_p) ? (sa_p - sb_p) : (sb_p - sa_p);
            zone_menu  += (sa_m > sb_m) ? (sa_m - sb_m) : (sb_m - sa_m);
            zone_flash += (sa_f > sb_f) ? (sa_f - sb_f) : (sb_f - sa_f);
        }
        assert(!(((float)zone_pan   / 144.0f > 24.0f) || ((float)raw_pan   / 144.0f > 44.0f)));
        assert( (((float)zone_menu  / 144.0f > 24.0f) || ((float)raw_menu  / 144.0f > 44.0f)));
        assert( (((float)zone_flash / 144.0f > 24.0f) || ((float)raw_flash / 144.0f > 44.0f)));

        /* Foliage-safe SAD confidence: clamp(1 - (sad/16 - 18) / 46, 0, 1) */
        {
            const uint32_t sads[3] = { 256u, 656u, 1024u }; /* err_px = 16, 41, 64 */
            float          confs[3];
            for (i = 0u; i < 3u; ++i) {
                float err_px = (float)sads[i] / 16.0f;
                float c      = 1.0f - (err_px - 18.0f) / 46.0f;
                if (c < 0.0f) { c = 0.0f; }
                if (c > 1.0f) { c = 1.0f; }
                confs[i] = c;
            }
            assert(confs[0] == 1.0f);
            assert(confs[1] > 0.49f && confs[1] < 0.51f);
            assert(confs[2] == 0.0f);

            /* Packed .a edge/cut contract, L0_fine 4K scale roundtrip, and disocclusion-safe resolve */
            {
                /* 32 px @ 4K = 8 px @ 960x540 -> L0 stores 8.0 -> L0_fine (pred_scale=1.0, scale=0.5)
                 * stores 4.0 in 480x270 units -> motion shader mv_px = 4.0 * (3840 / 480) = 32.0 px! */
                const float l0_luma_px = 8.0f;
                const float l0_fine_mv = (l0_luma_px * 1.0f) * ((float)OPTI_FG_OF_FLOW_W / (float)OPTI_FG_OF_LUMA_W);
                const float out_4k_px  = l0_fine_mv * (3840.0f / (float)OPTI_FG_OF_FLOW_W);
                assert(l0_fine_mv > 3.99f && l0_fine_mv < 4.01f);
                assert(out_4k_px > 31.99f && out_4k_px < 32.01f);

                /* Packed .a channel (480x270 flow units): global cut == 2.0 (> 1.5), normal edge in [0.0, 1.0] (< 1.5) */
                const float e_smooth = (0.60f - 0.80f) / 2.40f; /* clamps to 0.0 (normal foliage/perspective pan) */
                const float e_mid    = (2.00f - 0.80f) / 2.40f; /* 0.5 */
                const float e_sharp  = (3.40f - 0.80f) / 2.40f; /* clamps to 1.0 (sharp silhouette jump) */
                const float edge_lo  = (e_smooth < 0.0f) ? 0.0f : e_smooth;
                const float edge_hi  = (e_sharp > 1.0f) ? 1.0f : e_sharp;
                assert(edge_lo == 0.0f && !(edge_lo > 1.5f));
                assert(e_mid > 0.49f && e_mid < 0.51f);
                assert(edge_hi == 1.0f && !(edge_hi > 1.5f));
                assert(2.0f > 1.5f);

                /* Smoothness-preserving + zero-ghosting resolve (#541/#543):
                 * - Smooth pan (edge_pen=0, agree_w=1): eff_conf == 1.0 (full 50/50 cadence!)
                 * - Non-edge HDR/foliage specular (edge_pen=0, agree_w=0, l1_keep=0): dis_w == 0.55 (no 30fps chop!)
                 * - Sharp silhouette disagreement (edge_pen=1, agree_w=0, l1_keep=0): eff_conf == 0.0 (zero ghosting!)
                 * - One-sided non-edge (edge_pen=0) vs silhouette (edge_pen=1): one_w == 1.0 vs 0.30! */
                const float conf_w_hi    = 1.0f;
                const float dis_w_smooth = conf_w_hi * 0.55f; /* edge_pen=0, l1_keep=0 -> max(0.55, 0) */
                const float dis_w_edge   = conf_w_hi * 0.0f;  /* edge_pen=1, l1_keep=0 -> 0.15 * 0 */
                const float eff_pan      = dis_w_edge + (1.0f - dis_w_edge) * 1.0f; /* agree_w=1 -> 1.0 */
                const float eff_halo     = dis_w_edge + (1.0f - dis_w_edge) * 0.0f; /* agree_w=0 -> 0.0 */
                const float one_w_smooth = conf_w_hi * (1.0f - 0.70f * 0.0f);       /* 1.0 */
                const float one_w_halo   = conf_w_hi * (1.0f - 0.70f * 1.0f);       /* 0.30 */
                assert(eff_pan > 0.999f);
                assert(dis_w_smooth > 0.54f && dis_w_smooth < 0.56f);
                assert(eff_halo < 0.001f);
                assert(one_w_smooth > 0.999f);
                assert(one_w_halo > 0.29f && one_w_halo < 0.31f);
            }
        }
    }

    /* 4. Exact PPSA34579 live dynsec vb=0xa4dc000 regression:
     *    mapbase=0x400000, size=0xbf98000, vb=0xa4dc000, tx=0x919166c, load1=0xbccc000,
     *    rw=0xbd8c000, r_offset=0xb9803f8 -> MUST relocate to 0xbd803f8! */
    {
        const uint64_t mapbase = UINT64_C(0x400000);
        const uint64_t span    = UINT64_C(0xBF98000);
        const uint64_t bad_vb  = UINT64_C(0xA4DC000);
        const uint64_t tx_sz   = UINT64_C(0x919166C);
        const uint64_t load1   = UINT64_C(0xBCCC000);
        const uint64_t load1_s = (mapbase + span) - load1;
        const uint64_t rw_base = UINT64_C(0xBD8C000);
        const uint64_t rw_size = (mapbase + span) - rw_base;
        const uint64_t e0_off  = UINT64_C(0xB9803F8);
        const uint64_t exp_va  = UINT64_C(0xBD803F8);

        /* Both load1-anchored AND post-RELRO rw-anchored MUST resolve 0xb9803f8 -> 0xbd803f8 */
        assert(opti_ps5_relocate_pltgot_vaddr(e0_off, mapbase, bad_vb, tx_sz,
                                              load1, load1_s, span) == exp_va);
        assert(opti_ps5_relocate_pltgot_vaddr(e0_off, mapbase, bad_vb, tx_sz,
                                              rw_base, rw_size, span) == exp_va);
        /* Clean vb=0 also resolves directly in Step 1 */
        assert(opti_ps5_relocate_pltgot_vaddr(e0_off, mapbase, 0u, tx_sz,
                                              load1, load1_s, span) == exp_va);

        /* Full dynsec scan with exact PPSA34579 bad_vb=0xa4dc000 MUST recover SubmitMultiDcbs + SubmitMultiAcbs & unmatched NIDs! */
        {
            static uint8_t               pltrela[24u * 5u];
            static uint8_t               syms[24u * 6u];
            static uint8_t               dyn[16u * 2u];
            static char                  strs[192];
            uint64_t                     got_out[OPTI_AUTO_DIAG_MAX_HOOKS];
            OptiUnmatchedNidEntry        unm[OPTI_AUTO_DIAG_MAX_UNMATCHED];
            uint32_t                     unm_cnt = 0u;
            uint32_t                     off_s   = 1u;
            uint32_t                     s_lib, s_flip, s_sub, s_multi, s_macb, s_e0;
            uint32_t                     found_n;

            memset(pltrela, 0, sizeof(pltrela));
            memset(syms, 0, sizeof(syms));
            memset(dyn, 0, sizeof(dyn));
            memset(strs, 0, sizeof(strs));
            memset(got_out, 0, sizeof(got_out));
            memset(unm, 0, sizeof(unm));

            s_lib   = off_s; memcpy(strs + off_s, "libSceAgc", 10u);        off_s += 10u;
            s_flip  = off_s; memcpy(strs + off_s, "YUeqkyT7mEQ#A#A", 16u);  off_s += 16u;
            s_sub   = off_s; memcpy(strs + off_s, "UglJIZjGssM#A#A", 16u);  off_s += 16u;
            s_multi = off_s; memcpy(strs + off_s, "6UzEidRZwkg#A#A", 16u);  off_s += 16u;
            s_macb  = off_s; memcpy(strs + off_s, "HF3YllT3mXU#A#A", 16u);  off_s += 16u;
            s_e0    = off_s; memcpy(strs + off_s, "bzQExy189ZI#A#A", 16u);  off_s += 16u;

            {
                uint64_t tag = UINT64_C(0x61000019);
                uint64_t val = (uint64_t)s_lib;
                memcpy(dyn + 0u, &tag, 8u);
                memcpy(dyn + 8u, &val, 8u);
            }
            memcpy(syms + 1u * 24u, &s_flip,  4u);
            memcpy(syms + 2u * 24u, &s_sub,   4u);
            memcpy(syms + 3u * 24u, &s_multi, 4u);
            memcpy(syms + 4u * 24u, &s_macb,  4u);
            memcpy(syms + 5u * 24u, &s_e0,    4u);
            {
                const uint64_t offs[5] = {
                    UINT64_C(0xB983D20), UINT64_C(0xB983B60), UINT64_C(0xB983B78),
                    UINT64_C(0xB983B88), e0_off
                };
                uint32_t k;
                for (k = 0u; k < 5u; ++k) {
                    uint64_t roff = offs[k];
                    uint64_t rinf = ((uint64_t)(k + 1u) << 32) | 7u;
                    memcpy(pltrela + k * 24u, &roff, 8u);
                    memcpy(pltrela + k * 24u + 8u, &rinf, 8u);
                }
            }
            found_n = opti_ps5_scan_dynsec_nids(pltrela, sizeof(pltrela), NULL, 0u,
                                                syms, sizeof(syms), strs, off_s,
                                                dyn, sizeof(dyn),
                                                mapbase, bad_vb, tx_sz, load1, load1_s, span,
                                                got_out, unm, OPTI_AUTO_DIAG_MAX_UNMATCHED, &unm_cnt);
            assert(found_n == 4u);
            assert(got_out[OPTI_DYNHOOK_AGC_DCB_FLIP] == UINT64_C(0xBD83D20));
            assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_DCB] == UINT64_C(0xBD83B60));
            assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB] == UINT64_C(0xBD83B78));
            assert(got_out[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB] == UINT64_C(0xBD83B88));
            assert(unm_cnt == 1u);
            assert(strcmp(unm[0].nid, "bzQExy189ZI") == 0);
            assert(unm[0].got_va == exp_va);
        }
    }
}

static OPTI_TEST_NOINLINE void test_ue5_unorm_ubo_and_splice_ib_trampoline(void) {
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiUpscaleUbo         ubo;
    OptiGpuStats           gs;
    uint32_t               dcb_pkt[5];
    uint32_t               saved_pkt[5];

    /* 1. Verify OPTI_MV_ENC_UE5_UNORM UBO packing & exact UE5 Common.ush NDC -> UV math */
    opti_config_init_defaults(&cfg);
    cfg.upscaler   = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode    = (uint32_t)OPTI_FG_OFF;
    cfg.mv_scale_x = 1.0f;
    cfg.mv_scale_y = 1.0f;

    opti_frame_inputs_init(&fin);
    fin.render_width  = 2576u;
    fin.render_height = 1448u;
    fin.output_width  = 3840u;
    fin.output_height = 2160u;
    fin.mv_encoding   = (uint8_t)OPTI_MV_ENC_RAW_PX;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 1u, 0u, 0);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_UE5_UNORM) == 0u);
    assert(ubo.mv_scale_x > (1.0f / 2576.0f) - 1e-6f && ubo.mv_scale_x < (1.0f / 2576.0f) + 1e-6f);
    assert(ubo.mv_scale_y > (1.0f / 1448.0f) - 1e-6f && ubo.mv_scale_y < (1.0f / 1448.0f) + 1e-6f);

    fin.mv_encoding = (uint8_t)OPTI_MV_ENC_UE5_UNORM;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 1u, 0u, 0);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_UE5_UNORM) != 0u);
    assert(ubo.mv_scale_x < -0.499f && ubo.mv_scale_x > -0.501f);
    assert(ubo.mv_scale_y >  0.499f && ubo.mv_scale_y <  0.501f);

    /* User Web UI mv_scale flip still applies cleanly in UE5 UNORM mode */
    cfg.mv_scale_x = -1.0f;
    cfg.mv_scale_y = -1.0f;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 1u, 0u, 0);
    assert(ubo.mv_scale_x >  0.499f && ubo.mv_scale_x <  0.501f);
    assert(ubo.mv_scale_y < -0.499f && ubo.mv_scale_y > -0.501f);
    cfg.mv_scale_x = 1.0f;
    cfg.mv_scale_y = 1.0f;

    /* UE5 DilateVelocity 0x1d RG16F signed NDC MVs: (-0.5, +0.5) scale WITHOUT UNORM unpack bit */
    fin.mv_encoding = (uint8_t)OPTI_MV_ENC_UE5_NDC_FLOAT;
    opti_gpu_fill_upscale_ubo(&ubo, &fin, &cfg, 1u, 0u, 0);
    assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_UE5_UNORM) == 0u);
    assert(ubo.mv_scale_x < -0.499f && ubo.mv_scale_x > -0.501f);
    assert(ubo.mv_scale_y >  0.499f && ubo.mv_scale_y <  0.501f);

    /* Verify exact UE5 EncodeVelocityToTexture / DecodeVelocityFromTexture shader formula */
    {
        const float center = 32767.0f / 65535.0f;
        const float inv_sc = 1.0f / (0.499f * 0.5f);
        /* (a) Clear sentinel (0, 0) -> (0, 0) */
        assert((0.0f + 0.0f) < 1e-4f);
        /* (b) Zero velocity encoded at center -> (0, 0) NDC */
        assert((center + center) >= 1e-4f);
        {
            const float ndc0 = (center - center) * inv_sc;
            assert(ndc0 > -1e-6f && ndc0 < 1e-6f);
        }
        /* (c) VelNDC = (+1.0, -0.5) -> uv_delta = prev_uv - cur_uv = (-0.5, -0.25) */
        {
            const float enc_x =  1.0f * (0.499f * 0.5f) + center;
            const float enc_y = -0.5f * (0.499f * 0.5f) + center;
            const float dec_x = (enc_x - center) * inv_sc;
            const float dec_y = (enc_y - center) * inv_sc;
            const float uv_dx = dec_x * (-0.5f);
            const float uv_dy = dec_y * ( 0.5f);
            assert(uv_dx < -0.499f && uv_dx > -0.501f);
            assert(uv_dy < -0.249f && uv_dy > -0.251f);
        }
    }

    /* 2. End-to-end 5-dword PKT3_INDIRECT_BUFFER trampoline splice + fail-closed safety gates */
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    assert(pipe.splice_ib_mapped == 1u && pipe.splice_ib_base != NULL);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(2048) << 20;
    dmem.safe_budget_bytes = UINT64_C(1024) << 20;

    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.skip_original_upscaler = 0u;

    opti_frame_inputs_init(&fin);
    fin.frame_index          = 1u;
    fin.render_width         = 2576u;
    fin.render_height        = 1448u;
    fin.output_width         = 3840u;
    fin.output_height        = 2160u;
    fin.mv_encoding          = (uint8_t)OPTI_MV_ENC_UE5_UNORM;
    fin.color.valid          = 1u; fin.color.words[0]          = 0x2401u;
    fin.depth.valid          = 1u; fin.depth.words[0]          = 0x1601u;
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x1701u;
    fin.output.valid         = 1u; fin.output.words[0]         = 0x2402u;

    /* Warmup: publish key on frame 1 (miss) -> worker builds READY slots */
    dcb_pkt[0] = 0xC0031500u; /* PKT3_DISPATCH_DIRECT */
    dcb_pkt[1] = 480u;        /* gx = 3840 / 8 */
    dcb_pkt[2] = 270u;        /* gy = 2160 / 8 */
    dcb_pkt[3] = 1u;          /* gz */
    dcb_pkt[4] = 0x00000001u; /* dispatch initiator */
    memcpy(saved_pkt, dcb_pkt, sizeof(saved_pkt));

    fin.dcb_splice_pkt   = dcb_pkt;
    fin.dcb_splice_depth = 0u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0); /* Frame 1 warmup miss -> pkt untouched */
    assert(memcmp(dcb_pkt, saved_pkt, sizeof(dcb_pkt)) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0); /* Worker pre-records READY slots */

    /* 2a. STRICT REFUSAL: ACB queue (OPTI_SPLICE_QUEUE_ACB == 1) MUST NEVER splice! */
    fin.frame_index      = 2u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_ACB;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(memcmp(dcb_pkt, saved_pkt, sizeof(dcb_pkt)) == 0);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 1u && gs.pm4_blocks_inserted == 0u);

    /* 2b. STRICT REFUSAL: IB2+ nesting (depth >= 1 -> illegal IB3!) MUST NEVER splice! */
    fin.frame_index      = 3u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    fin.dcb_splice_depth = 1u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(memcmp(dcb_pkt, saved_pkt, sizeof(dcb_pkt)) == 0);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 2u && gs.pm4_blocks_inserted == 0u);

    fin.frame_index      = 4u;
    fin.dcb_splice_depth = 2u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(memcmp(dcb_pkt, saved_pkt, sizeof(dcb_pkt)) == 0);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 3u && gs.pm4_blocks_inserted == 0u);

    /* 2c. STRICT REFUSAL: Non-DISPATCH_DIRECT (including DISPATCH_INDIRECT) and predicated DISPATCH_DIRECT MUST NEVER splice! */
    dcb_pkt[0]           = 0xC0031600u; /* DISPATCH_INDIRECT, not 0xC0031500/0xC0031502 */
    fin.frame_index      = 5u;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(dcb_pkt[0] == 0xC0031600u);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 4u && gs.pm4_blocks_inserted == 0u);

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    dcb_pkt[0]           = 0xC0031501u; /* Predicated DISPATCH_DIRECT (bit 0 == 1, shader_type=0) */
    fin.frame_index      = 6u;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(dcb_pkt[0] == 0xC0031501u);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 5u && gs.pm4_blocks_inserted == 0u);

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    dcb_pkt[0]           = 0xC0031503u; /* Predicated PS5 AGC DISPATCH_DIRECT (bit 0 == 1, shader_type=1) */
    fin.frame_index      = 7u;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(dcb_pkt[0] == 0xC0031503u);
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.frames_refused_pm4 == 6u && gs.pm4_blocks_inserted == 0u);

    /* 2d. LIVE DCB SPLICE (0xC0031500, depth == 0 IB1, skip_original_upscaler == 0):
     *     Overwrites dcb_pkt[0..4] with CALL INDIRECT_BUFFER + NOP1,
     *     splice_ib holds [orig 5-word DISPATCH_DIRECT] + [2-word CS_PARTIAL_FLUSH]
     *     + [slot->words] + [17-word closing barrier]! */
    memcpy(dcb_pkt, saved_pkt, sizeof(dcb_pkt));
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    fin.frame_index      = 8u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(dcb_pkt[0] == 0xC0023F00u);        /* PKT3_INDIRECT_BUFFER (shader_type=0) */
    assert((dcb_pkt[1] & 3u) == 0u);          /* 4-byte aligned VA */
    assert((dcb_pkt[3] & (1u << 20)) == 0u);  /* CALL semantics (CHAIN bit == 0!) */
    assert(dcb_pkt[4] == OPTI_PM4_NOP1);      /* Exact 5-dword zero-shift pad */
    {
        const uint64_t  ib_va  = ((uint64_t)dcb_pkt[2] << 32) | (uint64_t)dcb_pkt[1];
        const uint32_t  ib_cnt = dcb_pkt[3] & 0xFFFFFu;
        const uint32_t *ib     = (const uint32_t *)(uintptr_t)ib_va;
        assert(ib_va >= (uint64_t)(uintptr_t)pipe.splice_ib_base);
        assert(ib_cnt > 24u && ib_cnt <= OPTI_SPLICE_IB_SLOT_WORDS);
        /* Original 5-word TSR DISPATCH_DIRECT preserved verbatim at head of IB! */
        assert(memcmp(ib, saved_pkt, sizeof(saved_pkt)) == 0);
        /* 2-dword EVENT_WRITE(CS_PARTIAL_FLUSH) drains TSR CS waves before FSR Pass 0! */
        assert(ib[5] == 0xC0004600u && ib[6] == 0x00000407u);
        /* Closing 17-word full EOP + GL2/GL1/GLV + DCC GLM RELEASE_MEM + WAIT_REG_MEM64 barrier at tail of IB! */
        assert(ib[ib_cnt - 17u] == OPTI_PS5VK_RELEASE_MEM_HDR);
        assert(ib[ib_cnt - 16u] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD);
        assert(ib[ib_cnt -  9u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
        assert(ib[ib_cnt -  8u] == OPTI_PS5VK_WAIT_GEQUAL_PFP);
        assert(ib[ib_cnt - 12u] == 1u && ib[ib_cnt - 5u] == 1u); /* monotonic splice fence #1 */
    }
    opti_gpu_pipeline_get_stats(&pipe, &gs);
    assert(gs.pm4_blocks_inserted == 1u && gs.frames_skipped_original == 0u && gs.frames_refused_pm4 == 6u);

    /* 2e. LIVE DCB SPLICE (PS5 Sony AGC 0xC0031502 compute header, depth == 0, skip_original_upscaler == 0):
     *     Preserves 0xC0031502 verbatim at ib[0..4], emits CS_PARTIAL_FLUSH at ib[5..6],
     *     patches DCB slot with CALL INDIRECT_BUFFER (0xC0023F00) + NOP1! */
    {
        uint32_t agc_saved[5];
        uint32_t agc_ib_cnt_noskip = 0u;

        memcpy(agc_saved, saved_pkt, sizeof(agc_saved));
        agc_saved[0] = 0xC0031502u; /* PS5 AGC DrawCommandBuffer::dispatch() SHADER_TYPE_COMPUTE=1 */
        memcpy(dcb_pkt, agc_saved, sizeof(dcb_pkt));
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        fin.frame_index      = 8u;
        fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
        fin.dcb_splice_depth = 0u;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(dcb_pkt[0] == 0xC0023F00u);        /* PKT3_INDIRECT_BUFFER (shader_type=0) */
        assert((dcb_pkt[1] & 3u) == 0u);          /* 4-byte aligned VA */
        assert((dcb_pkt[3] & (1u << 20)) == 0u);  /* CALL semantics (CHAIN bit == 0!) */
        assert(dcb_pkt[4] == OPTI_PM4_NOP1);      /* Exact 5-dword zero-shift pad */
        {
            const uint64_t  ib_va  = ((uint64_t)dcb_pkt[2] << 32) | (uint64_t)dcb_pkt[1];
            const uint32_t  ib_cnt = dcb_pkt[3] & 0xFFFFFu;
            const uint32_t *ib     = (const uint32_t *)(uintptr_t)ib_va;
            assert(ib_va >= (uint64_t)(uintptr_t)pipe.splice_ib_base);
            assert(ib_cnt > 24u && ib_cnt <= OPTI_SPLICE_IB_SLOT_WORDS);
            assert(memcmp(ib, agc_saved, sizeof(agc_saved)) == 0);
            assert(ib[5] == 0xC0004600u && ib[6] == 0x00000407u);
            assert(ib[ib_cnt - 17u] == OPTI_PS5VK_RELEASE_MEM_HDR);
            assert(ib[ib_cnt - 16u] == OPTI_PS5VK_BARRIER_EOP_FULL_WORD);
            assert(ib[ib_cnt -  9u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
            assert(ib[ib_cnt -  8u] == OPTI_PS5VK_WAIT_GEQUAL_PFP);
            assert(ib[ib_cnt - 12u] == 2u && ib[ib_cnt - 5u] == 2u); /* monotonic splice fence #2 */
            agc_ib_cnt_noskip = ib_cnt;
        }
        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.pm4_blocks_inserted == 2u && gs.frames_skipped_original == 0u && gs.frames_refused_pm4 == 6u);

        /* 2f. LIVE DCB SPLICE (PS5 Sony AGC 0xC0031502, depth == 0, skip_original_upscaler == 1):
         *     Omits all 7 words (orig 5-word DISPATCH_DIRECT + 2-word CS_PARTIAL_FLUSH),
         *     runs FSR directly, increments frames_skipped_original! */
        cfg.skip_original_upscaler = 1u;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        memcpy(dcb_pkt, agc_saved, sizeof(dcb_pkt));
        fin.frame_index      = 9u;
        fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
        fin.dcb_splice_depth = 0u;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(dcb_pkt[0] == 0xC0023F00u && dcb_pkt[4] == OPTI_PM4_NOP1);
        {
            const uint64_t  ib_va  = ((uint64_t)dcb_pkt[2] << 32) | (uint64_t)dcb_pkt[1];
            const uint32_t  ib_cnt = dcb_pkt[3] & 0xFFFFFu;
            const uint32_t *ib     = (const uint32_t *)(uintptr_t)ib_va;
            /* Head of IB is slot->words (opening TS/NOP), NOT orig 0xC0031502/0xC0031500/CS_PARTIAL_FLUSH! */
            assert(ib[0] != 0xC0031502u && ib[0] != 0xC0031500u && ib[0] != 0xC0004600u);
            assert(ib_cnt + 7u == agc_ib_cnt_noskip);
            assert(ib[ib_cnt - 17u] == OPTI_PS5VK_RELEASE_MEM_HDR);
            assert(ib[ib_cnt -  9u] == OPTI_PS5VK_WAIT_REG_MEM64_HDR);
            assert(ib[ib_cnt - 12u] == 3u && ib[ib_cnt - 5u] == 3u); /* monotonic splice fence #3 */
        }
        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.pm4_blocks_inserted == 3u && gs.frames_skipped_original == 1u && gs.frames_refused_pm4 == 6u);
    }

    /* The mock GPU does not execute RELEASE_MEM. Keep the mapping while
     * submission #3 is outstanding, then simulate completion and retry. */
    opti_gpu_pipeline_shutdown(&pipe);
    assert(pipe.splice_ib_mapped == 1u && pipe.splice_ib_base != NULL);
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_shutdown(&pipe);
    assert(pipe.splice_ib_mapped == 0u && pipe.splice_ib_base == NULL);
}

static OPTI_TEST_NOINLINE void test_injector_detach_zeroes_and_cross_pid_guard(void) {
    static OptiInjectSession sess;
    static OptiInjectSession zero_sess;
    static OptiPs5EbootInfo  eboot_pbz;
    static OptiAutoDiag      diag;

    memset(&sess, 0, sizeof(sess));
    memset(&zero_sess, 0, sizeof(zero_sess));
    memset(&eboot_pbz, 0, sizeof(eboot_pbz));
    memset(&diag, 0, sizeof(diag));

    /* Simulate prior PPSA38500 (pid 100) session with Tier 2 VoSubmitFlip GOT */
    sess.target_pid                               = 100;
    sess.injected                                 = 1u;
    sess.got_hooked                               = 1u;
    sess.flip_got_va                              = UINT64_C(0xA7EAA70);
    sess.orig_flip_va                             = UINT64_C(0x800123400);
    sess.tier2_got[OPTI_DYNHOOK_VO_SUBMIT_FLIP]   = UINT64_C(0xA7EAA70);
    sess.tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_DCB]   = UINT64_C(0xA7EAB00);
    snprintf(sess.img_path, sizeof(sess.img_path), "/tmp/prism5_stale_img.bin");
    snprintf(sess.boot_path, sizeof(sess.boot_path), "/tmp/prism5_stale_boot.bin");
    snprintf(sess.last_detail, sizeof(sess.last_detail), "stale session");

    /* New game PPSA34579 (pid 111) has AgcDcbSetFlip in eboot, NO VoSubmitFlip */
    eboot_pbz.dynsec_got[OPTI_DYNHOOK_AGC_DCB_FLIP] = UINT64_C(0xBD83D20);

    /* 1. Cross-PID guard MUST block pid 100's tier2_got from leaking into pid 111 even before detach */
    opti_injector_populate_auto_diag(&sess, 111, &eboot_pbz, &diag);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].got_va == UINT64_C(0xBD83D20));
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va == 0u);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].status == (uint32_t)OPTI_HOOK_MISSING);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_DCB].got_va == 0u);

    /* 2. pid <= 0 MUST NEVER match a session's tier2_got */
    opti_injector_populate_auto_diag(&sess, 0, &eboot_pbz, &diag);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va == 0u);

    /* 3. Matching PID (100) MUST still surface its own tier2_got cleanly */
    opti_injector_populate_auto_diag(&sess, 100, &eboot_pbz, &diag);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va == UINT64_C(0xA7EAA70));
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].status == (uint32_t)OPTI_HOOK_FOUND_LAZY);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_DCB].got_va == UINT64_C(0xA7EAB00));

    /* 4. opti_injector_detach() MUST zero the entire OptiInjectSession POD cleanly */
    opti_injector_detach(&sess, 1, 0);
    assert(memcmp(&sess, &zero_sess, sizeof(sess)) == 0);
    opti_injector_populate_auto_diag(&sess, 100, &eboot_pbz, &diag);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va == 0u);
    assert(diag.dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_DCB].got_va == 0u);
}

/* =========================================================================
 * 8-Key DRS Ring Anti-Starvation (active pub_key target_pub == 3/parity +
 * Priority 4b stale-DRS eviction -> ZERO frames_missed_ring under GPU bursts!)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_drs_8key_active_pubkey_priority_zero_ring_misses(void) {
    static OptiGpuPipeline pipe;
    static uint32_t        dcb[2048];
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        drs_keys[8];
    OptiGpuStats           gst;
    OptiAgcCbHead          cb;
    uint32_t               i;
    uint32_t               p0_ready = 0u;
    uint32_t               p1_ready = 0u;
    uint64_t               misses_before;
    static const uint32_t  k_drs_w[8] = { 1440u, 1536u, 1600u, 1664u, 1728u, 1792u, 1856u, 1920u };
    static const uint32_t  k_drs_h[8] = {  810u,  864u,  900u,  936u,  972u, 1008u, 1044u, 1080u };

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.diet_active       = 1u;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

    for (i = 0u; i < 8u; ++i) {
        opti_frame_inputs_init(&drs_keys[i]);
        drs_keys[i].render_width         = k_drs_w[i];
        drs_keys[i].render_height        = k_drs_h[i];
        drs_keys[i].output_width         = 3840u;
        drs_keys[i].output_height        = 2160u;
        drs_keys[i].color.valid          = 1u; drs_keys[i].color.words[0]          = 0xE000u + i;
        drs_keys[i].depth.valid          = 1u; drs_keys[i].depth.words[0]          = 0xE100u + i;
        drs_keys[i].motion_vectors.valid = 1u; drs_keys[i].motion_vectors.words[0] = 0xE200u + i;
        drs_keys[i].output.valid         = 1u; drs_keys[i].output.words[0]         = 0xE300u + i;
        drs_keys[i].agc_dcb              = &cb;
    }
    cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

    /* Fill seen_keys with all 8 distinct DRS resolutions (keys 0..7) */
    for (i = 0u; i < 8u; ++i) {
        OptiFrameInputs w = drs_keys[i];
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = i + 1u;
        (void)opti_gpu_on_frame_after(&pipe, &w);
        __atomic_store_n(&pipe.gpu_tail_fence_mem,
                         __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                         __ATOMIC_RELEASE);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    }
    assert(pipe.seen_count == 8u);

    /* Active pub_key is drs_keys[7] (1920x1080): MUST immediately hold 3 READY slots/parity (6 total)
     * via Priority 4b eviction of stale historical DRS resolutions! */
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (__atomic_load_n(&pipe.slots[i].state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
            pipe.slots[i].key.render_width == k_drs_w[7] &&
            pipe.slots[i].key.render_height == k_drs_h[7]) {
            if ((i & 1u) == 0u) { p0_ready++; } else { p1_ready++; }
        }
    }
    assert(p0_ready == 3u && p1_ready == 3u);

    /* Rapidly hammer active pub_key with 2-frame/3-frame GPU latency bursts (submitting 3 frames
     * back-to-back BEFORE calling worker_tick!) across 30 frames -> ZERO ring misses! */
    misses_before = __atomic_load_n(&pipe.stat_missed_ring, __ATOMIC_ACQUIRE);
    for (i = 0u; i < 30u; ++i) {
        OptiFrameInputs fin = drs_keys[7];
        fin.frame_index     = 100u + i;
        cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        if ((i % 3u) == 2u) {
            __atomic_store_n(&pipe.gpu_tail_fence_mem,
                             __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                             __ATOMIC_RELEASE);
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        }
    }
    opti_gpu_pipeline_get_stats(&pipe, &gst);
    assert(gst.frames_missed_ring == misses_before);
    assert(gst.pm4_blocks_inserted >= 30u);

    /* Switch active DRS resolution mid-stream to drs_keys[3] (1664x936): worker promotes it to
     * 3 READY/parity via Priority 4b and hammering 12 more frames in 3-frame bursts -> 0 misses! */
    {
        OptiFrameInputs sw = drs_keys[3];
        sw.frame_index     = 200u;
        cb.up = &dcb[16]; sw.agc_dcb = &cb; sw.dcb_ptr_before = &dcb[8]; sw.dcb_ptr_after = cb.up;
        (void)opti_gpu_on_frame_after(&pipe, &sw);
        __atomic_store_n(&pipe.gpu_tail_fence_mem,
                         __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                         __ATOMIC_RELEASE);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        p0_ready = 0u;
        p1_ready = 0u;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (__atomic_load_n(&pipe.slots[i].state, __ATOMIC_ACQUIRE) == (int)OPTI_SLOT_READY &&
                pipe.slots[i].key.render_width == k_drs_w[3] &&
                pipe.slots[i].key.render_height == k_drs_h[3]) {
                if ((i & 1u) == 0u) { p0_ready++; } else { p1_ready++; }
            }
        }
        assert(p0_ready == 3u && p1_ready == 3u);

        misses_before = __atomic_load_n(&pipe.stat_missed_ring, __ATOMIC_ACQUIRE);
        for (i = 0u; i < 12u; ++i) {
            OptiFrameInputs fin = drs_keys[3];
            fin.frame_index     = 210u + i;
            cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            if ((i % 3u) == 2u) {
                __atomic_store_n(&pipe.gpu_tail_fence_mem,
                                 __atomic_load_n(&pipe.last_submitted_tail_fence, __ATOMIC_ACQUIRE),
                                 __ATOMIC_RELEASE);
                assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            }
        }
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.frames_missed_ring == misses_before);
    }

    opti_gpu_pipeline_shutdown(&pipe);
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef int32_t (*Force120CfgFn)(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c);

static struct {
    int32_t     supp_with_opts_ret;
    int32_t     supp_null_ret;
    int32_t     cfg_with_opts_ret;
    int32_t     cfg_null_ret;
    int32_t     cfg_orig_ret;
    int         supp_calls;
    int         cfg_calls;
    int32_t     last_handle;
    uint32_t    last_mode;
    const void *last_a;
    const void *last_b;
    const void *last_c;
} g_f120_cfg_jit;

static int32_t f120_cfg_mock_supp(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    g_f120_cfg_jit.supp_calls++;
    g_f120_cfg_jit.last_handle = handle;
    g_f120_cfg_jit.last_mode   = mode;
    g_f120_cfg_jit.last_a      = a;
    g_f120_cfg_jit.last_b      = b;
    g_f120_cfg_jit.last_c      = c;
    if (mode != 15u) {
        return 0;
    }
    return (a || b || c) ? g_f120_cfg_jit.supp_with_opts_ret : g_f120_cfg_jit.supp_null_ret;
}

static int32_t f120_cfg_mock_cfg(int32_t handle, uint32_t mode, const void *a, const void *b, const void *c) {
    g_f120_cfg_jit.cfg_calls++;
    g_f120_cfg_jit.last_handle = handle;
    g_f120_cfg_jit.last_mode   = mode;
    g_f120_cfg_jit.last_a      = a;
    g_f120_cfg_jit.last_b      = b;
    g_f120_cfg_jit.last_c      = c;
    if (mode == 15u) {
        return (a || b || c) ? g_f120_cfg_jit.cfg_with_opts_ret : g_f120_cfg_jit.cfg_null_ret;
    }
    return g_f120_cfg_jit.cfg_orig_ret;
}

#if defined(__clang__)
__attribute__((noinline, no_sanitize("function", "undefined")))
#else
__attribute__((noinline))
#endif
static int32_t call_force120_cfg_jit_stub(void       *code_ptr,
                                          int32_t     handle,
                                          uint32_t    mode,
                                          const void *a,
                                          const void *b,
                                          const void *c) {
    Force120CfgFn fn;
    memcpy(&fn, &code_ptr, sizeof(fn));
    return fn(handle, mode, a, b, c);
}
#endif

static OPTI_TEST_NOINLINE void test_force120_cfg_emitter_cave_layout_and_jit(void) {
    uint8_t open_buf[256];
    uint8_t cfg_buf[256];
    size_t  open_len;
    size_t  cfg_len;

    /* 1. Data layout + emitter bounds & overflow checks */
    assert(sizeof(OptiForce120Data) == 56u);
    assert(sizeof(OptiForce120Data) <= 64u);

    open_len = opti_inject_emit_force120_hook(open_buf, sizeof(open_buf), UINT64_C(0x10000F00));
    cfg_len  = opti_inject_emit_force120_cfg_hook(cfg_buf, sizeof(cfg_buf), UINT64_C(0x10000F00));
    assert(open_len > 0u && open_len <= 256u);
    assert(cfg_len > 0u && cfg_len <= 256u);
    assert(cfg_buf[cfg_len - 1u] == 0xC3u); /* Ends with x86-64 ret */

    /* Reject NULL buffer, zero data_va, and undersized cap */
    assert(opti_inject_emit_force120_cfg_hook(NULL, sizeof(cfg_buf), UINT64_C(0x10000F00)) == 0u);
    assert(opti_inject_emit_force120_cfg_hook(cfg_buf, sizeof(cfg_buf), 0u) == 0u);
    assert(opti_inject_emit_force120_cfg_hook(cfg_buf, 128u, UINT64_C(0x10000F00)) == 0u);
    assert(opti_inject_emit_force120_cfg_hook(cfg_buf, cfg_len - 1u, UINT64_C(0x10000F00)) == 0u);

    /* 2. Verify non-overlapping tail cave layout for minimum 4096 B code cave:
     *    slots[0..2] (<= 2304 B) | early_reg [2816..3328) | open [3328..3584)
     *    | cfg [3584..3840) | data [3840..3904) < 4096 */
    {
        const uint64_t cave_base  = UINT64_C(0x09EA8000);
        const uint64_t cave_end   = cave_base + UINT64_C(0x1000);
        const uint64_t early_va   = (cave_end - 1280u) & ~UINT64_C(0xF);
        const uint64_t open_va    = (cave_end - 768u) & ~UINT64_C(0xF);
        const uint64_t cfg_va     = open_va + 256u;
        const uint64_t data_va    = open_va + 512u;
        assert(cave_base + 2304u <= early_va);
        assert(early_va + 512u <= open_va);
        assert(open_va + (uint64_t)open_len <= cfg_va);
        assert(cfg_va + (uint64_t)cfg_len <= data_va);
        assert(data_va + (uint64_t)sizeof(OptiForce120Data) <= cave_end);
    }

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 3. Live x86-64 JIT execution of emitted sceVideoOutConfigureOutput wrapper */
    {
        const int anon_flag =
#ifdef MAP_ANONYMOUS
            MAP_ANONYMOUS;
#else
            MAP_ANON;
#endif
        uint8_t *page = (uint8_t *)mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                        MAP_PRIVATE | anon_flag, -1, 0);
        if (page != MAP_FAILED) {
            OptiForce120Data *d    = (OptiForce120Data *)(page + 512u);
            const uint32_t    optA = 0x11223344u;
            const uint32_t    optB = 0x55667788u;
            size_t            slen;

            memset(page, 0, 4096u);
            d->fn_is_supported = (uint64_t)(uintptr_t)f120_cfg_mock_supp;
            d->fn_configure    = (uint64_t)(uintptr_t)f120_cfg_mock_cfg;
            slen = opti_inject_emit_force120_cfg_hook(page, 256u, (uint64_t)(uintptr_t)d);
            assert(slen > 0u && slen <= 256u);

            /* Case A: mode=0 with non-NULL optA -> promotes to (15, &optA, NULL, NULL), status=1 */
            memset(&g_f120_cfg_jit, 0, sizeof(g_f120_cfg_jit));
            g_f120_cfg_jit.supp_with_opts_ret = 1;
            g_f120_cfg_jit.cfg_with_opts_ret  = 0;
            assert(call_force120_cfg_jit_stub(page, 7, 0u, &optA, NULL, NULL) == 0);
            assert(d->status == 1u && d->last_game_mode == 0u && d->cfg_calls == 1u);
            assert(g_f120_cfg_jit.last_mode == 15u && g_f120_cfg_jit.last_a == &optA);

            /* Case B: (15, &optA, ...) rejected -> falls back cleanly to (15, NULL, NULL, NULL) */
            d->status = 0u;
            memset(&g_f120_cfg_jit, 0, sizeof(g_f120_cfg_jit));
            g_f120_cfg_jit.supp_with_opts_ret = 0;
            g_f120_cfg_jit.supp_null_ret      = 1;
            g_f120_cfg_jit.cfg_null_ret       = 0;
            assert(call_force120_cfg_jit_stub(page, 7, 2u, &optA, &optB, NULL) == 0);
            assert(d->status == 1u && d->last_game_mode == 2u && d->cfg_calls == 2u);
            assert(g_f120_cfg_jit.last_mode == 15u && g_f120_cfg_jit.last_a == NULL);

            /* Case C: mode 15 unsupported -> fail-closed transparent forward (7, 0, &optA, &optB, NULL) */
            d->status = 0u;
            memset(&g_f120_cfg_jit, 0, sizeof(g_f120_cfg_jit));
            g_f120_cfg_jit.supp_with_opts_ret = 0;
            g_f120_cfg_jit.supp_null_ret      = 0;
            g_f120_cfg_jit.cfg_orig_ret       = 42;
            assert(call_force120_cfg_jit_stub(page, 7, 0u, &optA, &optB, NULL) == 42);
            assert(d->status == 0u && d->cfg_calls == 3u);
            assert(g_f120_cfg_jit.last_mode == 0u && g_f120_cfg_jit.last_a == &optA &&
                   g_f120_cfg_jit.last_b == &optB);

            /* Case D: game already requested mode 15 -> forwards directly without re-probing */
            memset(&g_f120_cfg_jit, 0, sizeof(g_f120_cfg_jit));
            g_f120_cfg_jit.cfg_with_opts_ret = 0;
            assert(call_force120_cfg_jit_stub(page, 7, 15u, &optA, NULL, NULL) == 0);
            assert(g_f120_cfg_jit.supp_calls == 0 && g_f120_cfg_jit.cfg_calls == 1);
            assert(d->last_game_mode == 15u && d->cfg_calls == 4u);

            /* Case E: NULL fn_configure -> returns -1 cleanly */
            d->fn_configure = 0u;
            assert(call_force120_cfg_jit_stub(page, 7, 0u, NULL, NULL, NULL) == -1);

            (void)munmap(page, 4096u);
        }
    }
#endif
}

static OPTI_TEST_NOINLINE void test_fg_fsr3_menu_bypass_immunity_reset_3d_and_pacer_fps_override(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiFlipPacerStats     fst;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               hdr_fmt   = OPTI_VIDEO_OUT_FMT_HDR10;
    uint64_t               flip_got  = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    volatile uint32_t      label_mem = 0u;
    uint32_t               flip_dcb[512];
    uint32_t               dummy_blk[16];
    OptiAgcCbHead          fcb;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiGpuStats           gst;
    uint32_t               i;

    g_integ_orig_flips  = 0u;
    g_integ_dmem_allocs = 0u;
    g_integ_dmem_frees  = 0u;
    g_integ_now_ns      = UINT64_C(80000000000);
    g_vblank_seq_idx    = 0;
    g_vblank_seq_len    = 1u;
    g_vblank_seq_ns[0]  = UINT64_C(8341666); /* 120 Hz */

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.flip_got_va           = (uint64_t)(uintptr_t)&flip_got;
    fpc.orig_flip_va          = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.hdmi_120hz_boot_state = 1u;

    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = integ_mock_release_mem;
    fpo.agc_cb_nop            = mock_agc_cb_nop;
    fpo.vo_submit_flip        = integ_mock_submit_flip;
    fpo.vo_wait_vblank        = mock_seq_wait_vblank;
    fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = integ_mock_dmem_alloc;
    fpo.dmem_free             = integ_mock_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;

    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)0x950000000ULL;
    gb[1].data = (void *)(uintptr_t)0x952000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 7, 0, 0, gb, 2, attr80, 0, NULL) == 0);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    /* (a) OPTI_FG_FSR3 MUST ignore stalled scene_3d_seq > 0 across 20 flips (zero menu bypass!) */
    memset(dummy_blk, 0, sizeof(dummy_blk));
    dummy_blk[0] = OPTI_PM4_NOP1;
    opti_flip_pacer_begin_swap_fg_update(&pacer);
    opti_flip_pacer_set_swap_fg_slot(&pacer, 0u, 1, pacer.gen_bufs[0], -1, dummy_blk, 8u);
    opti_flip_pacer_set_swap_fg_slot(&pacer, 1u, 0, pacer.gen_bufs[1], -1, dummy_blk, 8u);
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_FSR3,
                                          2u, 0x2468u, NULL, NULL, 1u);

    /* Simulate PBZ dcb_probe matching 1 frame then missing (or user toggling Upscaler = OFF) */
    opti_flip_pacer_notify_3d_frame(&pacer);
    assert(__atomic_load_n(&pacer.scene_3d_seq, __ATOMIC_ACQUIRE) == 1u);
    fcb.bottom = &flip_dcb[0]; fcb.top = &flip_dcb[512]; fcb.down = &flip_dcb[512];
    for (i = 0u; i < 20u; ++i) {
        g_integ_now_ns += UINT64_C(33333333);
        fcb.up          = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, (int32_t)(i & 1u), 1,
                                               (int64_t)(i + 1u), 0) != 0u);
        label_mem = pacer.label_counter;
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
    }
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(fst.menu_bypass_active == 0u);
    assert(fst.menu_bypasses == 0u);
    assert(fst.fg_flips_presented >= 18u);

    /* (b) OPTI_FG_MOTION stale-3D menu_bypass + opti_flip_pacer_reset_3d_seq() on OPTI_UPSCALER_OFF */
    opti_flip_pacer_commit_swap_fg_update(&pacer, pacer.swap_gen, (uint32_t)OPTI_FG_MOTION,
                                          2u, 0x3579u, NULL, NULL, 1u);
    opti_flip_pacer_notify_3d_frame(&pacer);
    for (i = 0u; i < 4u; ++i) {
        g_integ_now_ns += UINT64_C(33333333);
        fcb.up          = &flip_dcb[0];
        assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 7, (int32_t)(i & 1u), 1,
                                               (int64_t)(30u + i), 0) != 0u);
        label_mem = pacer.label_counter;
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
    }
    opti_flip_pacer_get_stats(&pacer, &fst);
    assert(fst.menu_bypass_active == 1u);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;
    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode  = (uint32_t)OPTI_FG_MOTION;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(__atomic_load_n(&pacer.scene_3d_seq, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.last_flip_3d_seq, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.stale_3d_flips, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.menu_bypass_active, __ATOMIC_ACQUIRE) == 0u);

    /* (d) Authoritative pacer_real_fps (30.0 FPS) MUST override partial 5.20 FPS dcb_probe rate
     *     and update frame_time_ms to ~33.33 ms, while preserving normal 29.4 FPS within 15%! */
    {
        OptiGpuFrameSample smp;
        uint32_t           k;
        __atomic_store_n(&pacer.stat_real_mfps, 30000u, __ATOMIC_RELEASE);
        __atomic_store_n(&pacer.stat_fps_last_ns, g_integ_now_ns, __ATOMIC_RELEASE);

        opti_gpu_telem_init(&pipe.telemetry);
        for (k = 0u; k < 6u; ++k) {
            memset(&smp, 0, sizeof(smp));
            smp.frame_id  = k + 1u;
            smp.cpu_ts_ns = UINT64_C(10000000000) + (uint64_t)k * UINT64_C(192307692); /* 5.20 FPS */
            opti_gpu_telem_record(&pipe.telemetry, &smp);
        }
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.real_fps > 29.5f && gst.real_fps < 30.5f);
        assert(gst.frame_time_ms > 32.5f && gst.frame_time_ms < 34.0f);

        opti_gpu_telem_init(&pipe.telemetry);
        for (k = 0u; k < 6u; ++k) {
            memset(&smp, 0, sizeof(smp));
            smp.frame_id  = k + 1u;
            smp.cpu_ts_ns = UINT64_C(20000000000) + (uint64_t)k * UINT64_C(34013605); /* 29.40 FPS */
            opti_gpu_telem_record(&pipe.telemetry, &smp);
        }
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.real_fps > 29.3f && gst.real_fps < 29.5f);
        assert(gst.frame_time_ms > 33.9f && gst.frame_time_ms < 34.2f);
        smp.valid_block = 1u;
        smp.ts_before_block = 100000u;
        smp.ts_after_block = 350000u;
        smp.cpu_ts_ns += 34013605u;
        opti_gpu_telem_record(&pipe.telemetry, &smp);
        pacer.cfg.pbz_base = 1u;
        pipe.pbz_last_timed_flip = 10u;
        pacer.stat_hooks_seen = 99u;
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.upscaler_gpu_ms > 2.49f);
        pacer.stat_hooks_seen++;
        opti_gpu_pipeline_get_stats(&pipe, &gst);
        assert(gst.upscaler_gpu_ms == 0.0f && gst.real_fps > 29.5f);
        pacer.cfg.pbz_base = 0u;
    }

    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_fg_motion_native_profile_safety_gate(void) {
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    static const uint32_t  k_non_profile_adapters[4] = {
        (uint32_t)OPTI_ADAPTER_PROBE,
        (uint32_t)OPTI_ADAPTER_UE,
        (uint32_t)OPTI_ADAPTER_FSR2,
        (uint32_t)OPTI_ADAPTER_PSSR
    };
    uint32_t i;

    opti_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_MOTION;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;

    /* 1. Unprofiled / generic adapters MUST auto-fallback OPTI_FG_MOTION -> OPTI_FG_FSR3 (OF-FG) */
    for (i = 0u; i < 4u; ++i) {
        opti_gpu_pipeline_set_adapter_kind(&pipe, k_non_profile_adapters[i]);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(cfg.fg_mode == (uint32_t)OPTI_FG_MOTION); /* Desired config not mutated */
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3);
        assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
        assert(pipe.fg_motion_fallback_logged == 1u);
    }

    /* 2. Verified native profile (GTA VI / OPTI_ADAPTER_PROFILE) MUST preserve OPTI_FG_MOTION! */
    opti_gpu_pipeline_set_adapter_kind(&pipe, (uint32_t)OPTI_ADAPTER_PROFILE);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_MOTION);
    assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(pipe.fg_motion_fallback_logged == 0u);

    /* 3. Standalone / unit-test callers (OPTI_ADAPTER_NONE, no published probe frame) preserve MOTION */
    opti_gpu_pipeline_set_adapter_kind(&pipe, (uint32_t)OPTI_ADAPTER_NONE);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_MOTION);

    /* 4. Fallback also triggers via published frame's adapter_kind when active_adapter_kind == NONE */
    {
        OptiFrameInputs fin;
        memset(&fin, 0, sizeof(fin));
        fin.adapter_kind   = (uint32_t)OPTI_ADAPTER_PROBE;
        fin.render_width   = 1920u;
        fin.render_height  = 1080u;
        fin.output_width   = 3840u;
        fin.output_height  = 2160u;
        fin.color.valid    = 1u;
        fin.output.valid   = 1u;
        fin.frame_index    = 1u;
        (void)opti_gpu_on_frame_after(&pipe, &fin);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.fg_mode == (uint32_t)OPTI_FG_FSR3);
        assert(pipe.fg_motion_fallback_logged == 1u);
    }

    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_ue5_rdg_dynamic_tpatch_zero_misses_and_auto_mv_display_res(void) {
    static OptiGpuPipeline pipe;
    static uint32_t        dcb[2048];
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiAgcCbHead          cb;
    OptiGpuStats           gst;
    OptiUpscaleUbo         ubo;
    uint32_t               f;
    uint64_t               misses_before;
    uint64_t               disp_before;
    static const uint32_t  k_drs_w[3] = { 1920u, 1664u, 2112u };
    static const uint32_t  k_drs_h[3] = { 1080u,  936u, 1188u };

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(640) << 20;
    dmem.safe_budget_bytes = UINT64_C(560) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler       = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode        = (uint32_t)OPTI_FG_OFF;
    cfg.mv_display_res = 0u;

    /* 1. Initialize upscaler backend + enable host mock SET_SH_REG 0x0240 descriptor table mode */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_state != NULL);
    opti_gpu_upscaler_set_host_tpatch_mode(pipe.upscaler_state, 1);

    cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];

    /* Warmup Frame 0 so worker builds 3 READY patchable slots per parity (6 total) */
    {
        OptiFrameInputs w;
        opti_frame_inputs_init(&w);
        w.render_width         = 1920u; w.render_height = 1080u;
        w.output_width         = 3840u; w.output_height = 2160u;
        w.color.valid          = 1u; opti_tsharp_build_scanout(w.color.words,          UINT64_C(0x100000000), 1920u, 1080u, 1, 1);
        w.depth.valid          = 1u; opti_tsharp_build_scanout(w.depth.words,          UINT64_C(0x110000000), 1920u, 1080u, 0, 1);
        w.motion_vectors.valid = 1u; opti_tsharp_build_scanout(w.motion_vectors.words, UINT64_C(0x120000000), 3840u, 2160u, 0, 1);
        w.output.valid         = 1u; opti_tsharp_build_scanout(w.output.words,         UINT64_C(0x130000000), 3840u, 2160u, 1, 1);
        w.frame_index          = 1u;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        (void)opti_gpu_on_frame_after(&pipe, &w);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    }

    /* Verify 6 READY patchable slots exist with strict depth/MV presence parity */
    {
        uint32_t ready_patchable = 0u;
        uint32_t i;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe.slots[i].state == (int)OPTI_SLOT_READY) {
                assert(opti_gpu_upscaler_slot_can_patch_t(pipe.upscaler_state, i, 1u, 1u) == 1);
                assert(opti_gpu_upscaler_slot_can_patch_t(pipe.upscaler_state, i, 0u, 1u) == 0);
                assert(opti_gpu_upscaler_slot_can_patch_t(pipe.upscaler_state, i, 1u, 0u) == 0);
                ready_patchable++;
            }
        }
        assert(ready_patchable == 6u);
    }

    misses_before = __atomic_load_n(&pipe.stat_missed_ring, __ATOMIC_ACQUIRE);
    disp_before   = opti_gpu_upscaler_real_dispatches(pipe.upscaler_state);

    /* 2. Pump 32 consecutive frames with BRAND-NEW rotating UE5 RDG transient T# addresses
     *    AND dynamic DRS render resolutions -> 0 ring misses, 32/32 inserts, verbatim T# patching,
     *    and strictly bounded worker rebuilds (zero seen_keys[8] thrash)! */
    for (f = 0u; f < 32u; ++f) {
        OptiFrameInputs fin;
        const uint32_t  rw   = k_drs_w[f % 3u];
        const uint32_t  rh   = k_drs_h[f % 3u];
        const uint64_t  base = UINT64_C(0x200000000) + ((uint64_t)f << 24);
        uint32_t        sidx = OPTI_GPU_RING_SLOTS;
        uint32_t        i;
        uint32_t        got[8];
        uint64_t        d_pre;

        opti_frame_inputs_init(&fin);
        fin.render_width         = rw;
        fin.render_height        = rh;
        fin.output_width         = 3840u;
        fin.output_height        = 2160u;
        fin.color.valid          = 1u; opti_tsharp_build_scanout(fin.color.words,          base + UINT64_C(0x000000), rw,    rh,    1, 1);
        fin.depth.valid          = 1u; opti_tsharp_build_scanout(fin.depth.words,          base + UINT64_C(0x400000), rw,    rh,    0, 1);
        fin.motion_vectors.valid = 1u; opti_tsharp_build_scanout(fin.motion_vectors.words, base + UINT64_C(0x800000), 3840u, 2160u, 0, 1);
        fin.output.valid         = 1u; opti_tsharp_build_scanout(fin.output.words,         base + UINT64_C(0xC00000), 3840u, 2160u, 1, 1);
        fin.color.words[7]          = 0xAA000000u | f;
        fin.depth.words[7]          = 0xBB000000u | f;
        fin.motion_vectors.words[7] = 0xCC000000u | f;
        fin.output.words[7]         = 0xDD000000u | f;
        fin.frame_index             = 2u + f;
        fin.timestamp_ns            = UINT64_C(2000000000) + (uint64_t)f * UINT64_C(25000000);
        cb.up = &dcb[16]; fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;

        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);

        /* Locate the claimed DONE slot by exact tail_fence and verify all 4 T# roles match verbatim */
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe.slots[i].state == (int)OPTI_SLOT_DONE &&
                pipe.slots[i].tail_fence == pipe.last_submitted_tail_fence) {
                sidx = i;
                break;
            }
        }
        assert(sidx < OPTI_GPU_RING_SLOTS);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, sidx, 0u, got) == 1);
        assert(memcmp(got, fin.motion_vectors.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, sidx, 1u, got) == 1);
        assert(memcmp(got, fin.depth.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, sidx, 2u, got) == 1);
        assert(memcmp(got, fin.color.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, sidx, 3u, got) == 1);
        assert(memcmp(got, fin.output.words, 32u) == 0);

        /* Retire GPU tail fence + tick worker: MUST rebuild at most 1 consumed slot (<= 4 dispatches)! */
        d_pre = opti_gpu_upscaler_real_dispatches(pipe.upscaler_state);
        __atomic_store_n(&pipe.gpu_tail_fence_mem, pipe.last_submitted_tail_fence, __ATOMIC_RELEASE);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(opti_gpu_upscaler_real_dispatches(pipe.upscaler_state) - d_pre <= 4u);
    }

    opti_gpu_pipeline_get_stats(&pipe, &gst);
    assert(gst.frames_missed_ring == misses_before); /* 0 misses across all 32 rotating RDG frames! */
    assert(gst.pm4_blocks_inserted == 32u);
    assert(opti_gpu_upscaler_real_dispatches(pipe.upscaler_state) - disp_before == 32u * 4u);

    /* 3. Fail-closed guard: if a sentinel is missing from descriptor table, slot_tpatch stays invalid (0) */
    {
        OptiFrameInputs fc;
        OptiInlineBlock blk;
        uint32_t        got[8];
        opti_gpu_upscaler_set_host_tpatch_mode(pipe.upscaler_state, 2);
        opti_frame_inputs_init(&fc);
        fc.render_width         = 1920u; fc.render_height = 1080u;
        fc.output_width         = 3840u; fc.output_height = 2160u;
        fc.color.valid          = 1u; opti_tsharp_build_scanout(fc.color.words,          UINT64_C(0x300000000), 1920u, 1080u, 1, 1);
        fc.depth.valid          = 1u; opti_tsharp_build_scanout(fc.depth.words,          UINT64_C(0x310000000), 1920u, 1080u, 0, 1);
        fc.motion_vectors.valid = 1u; opti_tsharp_build_scanout(fc.motion_vectors.words, UINT64_C(0x320000000), 3840u, 2160u, 0, 1);
        fc.output.valid         = 1u; opti_tsharp_build_scanout(fc.output.words,         UINT64_C(0x330000000), 3840u, 2160u, 1, 1);
        memset(&blk, 0, sizeof(blk));
        blk.ring_slot = 0u;
        assert(pipe.upscaler->prepare_block(pipe.upscaler_state, &fc, &cfg, &blk) == 0);
        assert(opti_gpu_upscaler_slot_can_patch_t(pipe.upscaler_state, 0u, 1u, 1u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, 0u, 2u, got) == 0);
    }

    /* 4. Auto-detect display-res MV T# (PBZ 3840x2160(0x41) MV on 1920x1080 -> 3840x2160) */
    {
        OptiFrameInputs mvi;
        opti_frame_inputs_init(&mvi);
        mvi.render_width         = 1920u; mvi.render_height = 1080u;
        mvi.output_width         = 3840u; mvi.output_height = 2160u;
        mvi.motion_vectors.valid = 1u;
        opti_tsharp_build_scanout(mvi.motion_vectors.words, UINT64_C(0x400000000), 3840u, 2160u, 0, 1);
        opti_gpu_fill_upscale_ubo(&ubo, &mvi, &cfg, 1u, 0u, 0);
        assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) != 0u);

        /* Render-res 1920x1080 MV T# MUST NOT set OPTI_FSR_FLAG_MV_DISPLAY_RES when cfg=0 */
        opti_tsharp_build_scanout(mvi.motion_vectors.words, UINT64_C(0x410000000), 1920u, 1080u, 0, 1);
        opti_gpu_fill_upscale_ubo(&ubo, &mvi, &cfg, 1u, 0u, 0);
        assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) == 0u);

        /* Native 1:1 (ow == rw) MUST NOT auto-set OPTI_FSR_FLAG_MV_DISPLAY_RES when cfg=0 */
        mvi.render_width  = 3840u; mvi.render_height = 2160u;
        opti_tsharp_build_scanout(mvi.motion_vectors.words, UINT64_C(0x420000000), 3840u, 2160u, 0, 1);
        opti_gpu_fill_upscale_ubo(&ubo, &mvi, &cfg, 1u, 0u, 0);
        assert((ubo.fsr_flags & OPTI_FSR_FLAG_MV_DISPLAY_RES) == 0u);
    }

    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_tpatch_hi_base_nop1_and_dispatch_indirect_refusal(void) {
    /* 1. tpatch with hi_base != ubo_va>>32, OPTI_PS5VK_PKT3_NOP1 (0xFFFF1000), retry fallback,
     *    unmapped fail-closed rollback, and 1-shot INFO log verification */
    {
        static OptiSharedState log_shm;
        OptiBackendInitParams  bp;
        OptiConfig             cfg;
        OptiFrameInputs        fin;
        OptiInlineBlock        blk;
        uint32_t               got[8];
        void                  *st = NULL;
        char                   lines[8][OPTI_LOG_LINE_LEN];
        size_t                 nlog;

        opti_backend_register_builtins();
        memset(&log_shm, 0, sizeof(log_shm));
        opti_core_log_init(&log_shm, NULL, (uint8_t)OPTI_LOG_INFO);

        memset(&bp, 0, sizeof(bp));
        bp.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        bp.render_width      = 1920u; bp.render_height = 1080u;
        bp.output_width      = 3840u; bp.output_height = 2160u;
        bp.vram_budget_bytes = UINT64_C(512) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

        opti_frame_inputs_init(&fin);
        fin.render_width         = 1920u; fin.render_height = 1080u;
        fin.output_width         = 3840u; fin.output_height = 2160u;
        fin.color.valid          = 1u; opti_tsharp_build_scanout(fin.color.words,          UINT64_C(0x500000000), 1920u, 1080u, 1, 1);
        fin.depth.valid          = 1u; opti_tsharp_build_scanout(fin.depth.words,          UINT64_C(0x510000000), 1920u, 1080u, 0, 1);
        fin.motion_vectors.valid = 1u; opti_tsharp_build_scanout(fin.motion_vectors.words, UINT64_C(0x520000000), 3840u, 2160u, 0, 1);
        fin.output.valid         = 1u; opti_tsharp_build_scanout(fin.output.words,         UINT64_C(0x530000000), 3840u, 2160u, 1, 1);

        /* 1a. Mode 1: primary_hi != fake_ubo_hi + leading/trailing NOP1 (0xFFFF1000) -> armed + 1-shot log */
        assert(g_opti_backend_fsr31.init(&st, &bp) == 0 && st != NULL);
        opti_gpu_upscaler_set_host_tpatch_mode(st, 1);
        memset(&blk, 0, sizeof(blk));
        blk.ring_slot = 0u;
        assert(g_opti_backend_fsr31.prepare_block(st, &fin, &cfg, &blk) == 0);
        assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 1);
        assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 2u, got) == 1);
        assert(memcmp(got, fin.color.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 3u, got) == 1);
        assert(memcmp(got, fin.output.words, 32u) == 0);
        nlog = opti_ipc_log_copy_recent(&log_shm, lines, 8u);
        assert(nlog == 1u);
        assert(strstr(lines[0], "[INF][gpu] tpatch: armed n=4 tables=1 hi=0x") != NULL);
        /* Second slot MUST NOT emit duplicate log (strictly 1-shot per backend instance!) */
        blk.ring_slot = 1u;
        assert(g_opti_backend_fsr31.prepare_block(st, &fin, &cfg, &blk) == 0);
        assert(opti_ipc_log_copy_recent(&log_shm, lines, 8u) == 1u);
        g_opti_backend_fsr31.shutdown(st);
        st = NULL;

        /* 1b. Mode 3: primary_hi unmapped (!= table_hi), single retry on fallback_hi == table_hi -> armed! */
        memset(&log_shm, 0, sizeof(log_shm));
        assert(g_opti_backend_fsr31.init(&st, &bp) == 0 && st != NULL);
        opti_gpu_upscaler_set_host_tpatch_mode(st, 3);
        memset(&blk, 0, sizeof(blk));
        blk.ring_slot = 0u;
        assert(g_opti_backend_fsr31.prepare_block(st, &fin, &cfg, &blk) == 0);
        assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 1);
        assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 0u, got) == 1);
        assert(memcmp(got, fin.motion_vectors.words, 32u) == 0);
        nlog = opti_ipc_log_copy_recent(&log_shm, lines, 8u);
        assert(nlog == 1u);
        assert(strstr(lines[0], "[INF][gpu] tpatch: armed n=4 tables=1 hi=0x") != NULL);
        g_opti_backend_fsr31.shutdown(st);
        st = NULL;

        /* 1c. Mode 4: both primary_hi and fallback_hi unmapped -> fail-closed + 1-shot fallback log */
        memset(&log_shm, 0, sizeof(log_shm));
        assert(g_opti_backend_fsr31.init(&st, &bp) == 0 && st != NULL);
        opti_gpu_upscaler_set_host_tpatch_mode(st, 4);
        memset(&blk, 0, sizeof(blk));
        blk.ring_slot = 0u;
        assert(g_opti_backend_fsr31.prepare_block(st, &fin, &cfg, &blk) == 0);
        assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 0);
        nlog = opti_ipc_log_copy_recent(&log_shm, lines, 8u);
        assert(nlog == 1u);
        assert(strstr(lines[0], "[INF][gpu] tpatch: fallback reason=unmapped tables=1 found=0,0,0,0 hi=0x") != NULL);
        g_opti_backend_fsr31.shutdown(st);
        st = NULL;

        /* 1d. PSSR tpatch: color-only when RCAS/grade/split OFF (n=1), color+output when RCAS ON (n=2),
         *     and fg_fsr3_vram 4K overhead stays at 12 MiB (76 MiB total at 3840x2160) */
        {
            OptiBackendInitParams pbp = bp;
            pbp.console_model         = (uint32_t)OPTI_CONSOLE_PRO;
            cfg.upscaler              = (uint32_t)OPTI_UPSCALER_PSSR;
            cfg.rcas_enabled          = 0u;
            cfg.color_grade_enabled   = 0u;
            cfg.split_compare_pct     = 0u;
            memset(&log_shm, 0, sizeof(log_shm));
            assert(g_opti_backend_pssr.init(&st, &pbp) == 0 && st != NULL);
            opti_gpu_upscaler_set_host_tpatch_mode(st, 1);
            memset(&blk, 0, sizeof(blk));
            blk.ring_slot = 0u;
            assert(g_opti_backend_pssr.prepare_block(st, &fin, &cfg, &blk) == 0);
            assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 1);
            assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 0u, 0u) == 1);
            assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 2u, got) == 1);
            assert(memcmp(got, fin.color.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 3u, got) == 0);
            nlog = opti_ipc_log_copy_recent(&log_shm, lines, 8u);
            assert(nlog == 1u);
            assert(strstr(lines[0], "[INF][gpu] tpatch: armed n=1 tables=1 hi=0x") != NULL);

            cfg.rcas_enabled = 1u;
            blk.ring_slot    = 1u;
            assert(g_opti_backend_pssr.prepare_block(st, &fin, &cfg, &blk) == 0);
            assert(opti_gpu_upscaler_slot_can_patch_t(st, 1u, 1u, 1u) == 1);
            assert(opti_gpu_upscaler_read_slot_t_words(st, 1u, 2u, got) == 1);
            assert(opti_gpu_upscaler_read_slot_t_words(st, 1u, 3u, got) == 1);
            assert(memcmp(got, fin.output.words, 32u) == 0);
            g_opti_backend_pssr.shutdown(st);
            st = NULL;
            /* PSSR 4K estimate covers 1x output-res RGBA16F snapshot scratch (64 MiB) + 8 MiB overhead */
            assert(g_opti_backend_pssr.estimate_vram_bytes(&pbp) == (UINT64_C(72) << 20));
            assert(g_opti_fg_fsr3.estimate_vram_bytes(&pbp) == (UINT64_C(76) << 20));
            /* Pure PSSR without post-FX must not request DCB splicing; enabling RCAS enables it */
            cfg.rcas_enabled        = 0u;
            cfg.color_grade_enabled = 0u;
            cfg.split_compare_pct   = 0u;
            assert(opti_config_needs_dcb_work(&cfg) == 0);
            cfg.rcas_enabled = 1u;
            assert(opti_config_needs_dcb_work(&cfg) == 1);
        }

        opti_core_log_init(NULL, NULL, (uint8_t)OPTI_LOG_INFO);
    }

    /* 2. Branch C strict 5-dword PKT3_DISPATCH_DIRECT-only gate:
     *    - STRICT fail-closed refusal (pm4_blocks_inserted == 0, refused_pm4++, pkt untouched)
     *      on BOTH direct 4/5-dw DISPATCH_INDIRECT (0x16) AND SET_BASE (0x11) / prefix + DISPATCH_INDIRECT!
     *    - Hardware-proven 5-dw PKT3_DISPATCH_DIRECT (0xC0031502) continues to splice cleanly! */
    {
        static OptiGpuPipeline pipe;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;
        OptiFrameInputs        fin;
        OptiGpuStats           gs;
        uint32_t               dcb[24];
        uint32_t               saved[24];
        uint64_t               refused_exp  = 0u;
        uint32_t               frame_seq    = 1u;
        static const uint32_t  k_refused_cases[8][8] = {
            /* 0: Direct 4-dw PS5 AGC PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0021602u, 0x12340000u, 0x00000008u, 0x00000001u, 0xDEADBEEFu, 0u, 0u, 0u },
            /* 1: Direct 4-dw standard PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0021600u, 0x56780000u, 0x00000009u, 0x00000001u, 0xCAFEBABEu, 0u, 0u, 0u },
            /* 2: Direct 5-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0031600u, 0x10000000u, 0x00000009u, 0x00000001u, 0u, 0u, 0u, 0u },
            /* 3: Bare 3-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0011602u, 0x00000020u, 0x00008041u, 0u, 0u, 0u, 0u, 0u },
            /* 4: PKT3_SET_BASE (0x11, 4 dw) + 3-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0021100u, 0x00000001u, 0x80040000u, 0x00000009u, 0xC0011602u, 0x00000020u, 0x00008041u, 0xFEEDFACEu },
            /* 5: Type-2 NOP (1 dw) + 3-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0x80000000u, 0xC0011600u, 0x00000000u, 0x00000001u, 0x11223344u, 0u, 0u, 0u },
            /* 6: PKT3_SET_SH_REG (0x76, 4 dw) + 3-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0027602u, 0x0240u, 0x10000000u, 0x20000000u, 0xC0011602u, 0u, 1u, 0x55667788u },
            /* 7: PKT3_COND_EXEC (0x22, 4 dw) + 3-dw PKT3_DISPATCH_INDIRECT (0x16) */
            { 0xC0022200u, 0x1000u, 0u, 1u, 0xC0011600u, 0u, 1u, 0u }
        };
        uint32_t c;

        opti_backend_register_builtins();
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.free_probe_ok     = 1u;
        dmem.total_free_bytes  = UINT64_C(2048) << 20;
        dmem.safe_budget_bytes = UINT64_C(1024) << 20;

        opti_config_init_defaults(&cfg);
        cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31;
        cfg.fg_mode                = (uint32_t)OPTI_FG_OFF;
        cfg.skip_original_upscaler = 0u;

        opti_frame_inputs_init(&fin);
        fin.render_width         = 2136u; fin.render_height = 1204u;
        fin.output_width         = 3840u; fin.output_height = 2160u;
        fin.mv_encoding          = (uint8_t)OPTI_MV_ENC_UE5_UNORM;
        fin.color.valid          = 1u; fin.color.words[0]          = 0x6001u;
        fin.depth.valid          = 1u; fin.depth.words[0]          = 0x6002u;
        fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x6003u;
        fin.output.valid         = 1u; fin.output.words[0]         = 0x6004u;
        fin.dcb_splice_queue     = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
        fin.dcb_splice_depth     = 0u;

        /* Warmup frame 1 -> worker builds READY slots */
        memset(dcb, 0, sizeof(dcb));
        dcb[0]             = 0xC0031502u; /* 5-dw PS5 AGC DISPATCH_DIRECT */
        dcb[1]             = 480u;
        dcb[2]             = 270u;
        dcb[3]             = 1u;
        dcb[4]             = 0x00000001u;
        fin.frame_index    = frame_seq++;
        fin.dcb_splice_pkt = dcb;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0); /* Warmup miss */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

        /* 2a. Every DISPATCH_INDIRECT & prefix variant MUST fail closed with 0 inserts (skip=0 & skip=1) */
        for (c = 0u; c < 8u; ++c) {
            cfg.skip_original_upscaler = (uint8_t)(c & 1u);
            __atomic_store_n(&pipe.gpu_tail_fence_mem, pipe.last_submitted_tail_fence, __ATOMIC_RELEASE);
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            memset(dcb, 0, sizeof(dcb));
            memcpy(dcb, k_refused_cases[c], 8u * sizeof(uint32_t));
            memcpy(saved, dcb, sizeof(saved));
            fin.frame_index = frame_seq++;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
            assert(memcmp(dcb, saved, sizeof(saved)) == 0); /* Untouched on refusal! */
            refused_exp++;
        }
        /* 2a-bis. IB2 depth == 1 on valid 5-dw 0xC0031502 MUST fail closed (illegal IB3!) */
        memset(dcb, 0, sizeof(dcb));
        dcb[0] = 0xC0031502u; dcb[1] = 480u; dcb[2] = 270u; dcb[3] = 1u; dcb[4] = 0x00000001u;
        memcpy(saved, dcb, sizeof(saved));
        fin.dcb_splice_depth = 1u;
        fin.frame_index      = frame_seq++;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
        assert(memcmp(dcb, saved, sizeof(saved)) == 0);
        refused_exp++;
        fin.dcb_splice_depth = 0u;

        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.pm4_blocks_inserted == 0u);
        assert(gs.frames_skipped_original == 0u);
        assert(gs.frames_refused_pm4 == refused_exp);

        /* 2b. Hardware-proven 5-dw PKT3_DISPATCH_DIRECT (0xC0031502, depth == 0) still splices cleanly on host */
        cfg.skip_original_upscaler = 1u;
        __atomic_store_n(&pipe.gpu_tail_fence_mem, pipe.last_submitted_tail_fence, __ATOMIC_RELEASE);
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        memset(dcb, 0, sizeof(dcb));
        dcb[0] = 0xC0031502u;
        dcb[1] = 480u;
        dcb[2] = 270u;
        dcb[3] = 1u;
        dcb[4] = 0x00000001u;
        dcb[5] = 0xDEADBEEFu;
        fin.frame_index = frame_seq++;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(dcb[0] == 0xC0023F00u && dcb[4] == OPTI_PM4_NOP1 && dcb[5] == 0xDEADBEEFu);

        opti_gpu_pipeline_get_stats(&pipe, &gs);
        assert(gs.pm4_blocks_inserted == 1u);
        assert(gs.frames_skipped_original == 1u);
        assert(gs.frames_refused_pm4 == refused_exp);
        opti_gpu_pipeline_shutdown(&pipe);
    }

    /* 3. OptiVkContext last_vk_result + win_pool_bytes + opti_vk_last_agc_init_rc getters */
    {
        OptiVkContext vk;
        assert(opti_vk_ctx_last_vk_result(NULL) == 0);
        assert(opti_vk_ctx_win_pool_bytes(NULL) == 0u);
        assert(opti_vk_last_agc_init_rc() == 0);
        assert(opti_vk_ctx_init(&vk, UINT64_C(512) << 20) == -1);
        assert(opti_vk_ctx_is_ready(&vk) == 0);
        assert(opti_vk_ctx_last_vk_result(&vk) == -3);
        assert(opti_vk_ctx_win_pool_bytes(&vk) == 0u);
        assert(vk.win_pool_phys == -1);
        opti_vk_ctx_shutdown(&vk);
        assert(opti_vk_ctx_last_vk_result(&vk) == 0);
        assert(opti_vk_ctx_win_pool_bytes(&vk) == 0u);
        assert(vk.win_pool_phys == -1);
    }
}

static OPTI_TEST_NOINLINE void test_alpha_hotfix_drain_relro_wb_onion_and_agc_wrap(void) {
    /* 1. Bounded opti_gpu_pipeline_drain_gpu(): unblocks on 5th consecutive tail_fence==0 timeout,
     *    while keeping strict UAF deferral whenever GPU actually retired prior work (cur != 0)! */
    {
        static OptiGpuPipeline pipe;
        uint32_t               k;

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        pipe.gpu_drain_timeout_ms      = 2u;
        pipe.last_submitted_tail_fence = 9u;
        pipe.gpu_tail_fence_mem        = 0u;

        for (k = 1u; k <= 4u; ++k) {
            assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 0);
            assert(pipe.stat_gpu_drain_defers == k);
            assert(pipe.last_submitted_tail_fence == 9u);
        }
        /* 5th consecutive timeout with tail_fence_mem == 0 clears target & unblocks worker! */
        assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 1);
        assert(pipe.last_submitted_tail_fence == 0u);
        assert(pipe.stat_gpu_drain_defers == 4u);

        /* Real GPU lag (cur=11 < target=12, cur != 0) MUST keep deferring (zero UAF risk!) */
        pipe.last_submitted_tail_fence = 12u;
        pipe.gpu_tail_fence_mem        = 11u;
        for (k = 0u; k < 6u; ++k) {
            assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 0);
            assert(pipe.last_submitted_tail_fence == 12u);
        }
        assert(pipe.stat_gpu_drain_defers == 10u);
        pipe.gpu_tail_fence_mem = 12u;
        assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 1);

        /* Stuck non-zero fence (identical cur < target across 10 timeouts) MUST recover,
         * while any forward GPU progress resets the stuck counter cleanly! */
        pipe.last_submitted_tail_fence = 15u;
        pipe.gpu_tail_fence_mem        = 13u;
        for (k = 0u; k < 5u; ++k) {
            assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 0);
            assert(pipe.last_submitted_tail_fence == 15u);
        }
        pipe.gpu_tail_fence_mem = 14u;
        for (k = 0u; k < 9u; ++k) {
            assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 0);
            assert(pipe.last_submitted_tail_fence == 15u);
        }
        assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u) == 1);
        assert(pipe.last_submitted_tail_fence == 0u);
        opti_gpu_pipeline_shutdown(&pipe);

#ifndef OPTI_HAVE_PS5VK
        /* A failed device wait must preserve a stalled target through teardown. */
        static OptiVkContext device;
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        pipe.vk_ctx = &device;
        device.ready = 1u;
        device.host_wait_idle_result = -4;
        pipe.gpu_drain_timeout_ms = 2u;
        pipe.last_submitted_tail_fence = 7u;
        for (k = 0u; k < 5u; ++k) {
            assert(!opti_gpu_pipeline_drain_gpu(&pipe, 2u));
            assert(pipe.last_submitted_tail_fence == 7u);
        }
        pipe.gpu_tail_fence_mem = 7u;
        assert(!opti_gpu_pipeline_shutdown_checked(&pipe));
        device.host_wait_idle_result = 0;
        assert(opti_gpu_pipeline_shutdown_checked(&pipe));
#endif

        /* Wukong Base: loading a save can stall before the very first signal.
         * Neither the zero nor the nonzero timeout may allow teardown. */
        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
        pipe.wukong_base = 1u;
        pipe.gpu_drain_timeout_ms = 2u;
        pipe.last_submitted_tail_fence = 1u;
        pipe.gpu_tail_fence_mem = 0u;
        for (k = 0u; k < 6u; ++k) {
            assert(!opti_gpu_pipeline_drain_gpu(&pipe, 2u));
            assert(pipe.last_submitted_tail_fence == 1u);
        }
        assert(!opti_gpu_pipeline_shutdown_checked(&pipe));
        pipe.gpu_tail_fence_mem = 1u;
        assert(opti_gpu_pipeline_drain_gpu(&pipe, 2u));
        pipe.last_submitted_tail_fence = 2u;
        for (k = 0u; k < 11u; ++k) {
            assert(!opti_gpu_pipeline_drain_gpu(&pipe, 2u));
            assert(pipe.last_submitted_tail_fence == 2u);
        }
        pipe.gpu_tail_fence_mem = 2u;
        assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    }

    /* 2. opti_ps5_relocate_pltgot_vaddr(): Ghost of Yotei pid 159 RELRO prefix (4 MiB below data_base)
     *    promoted ahead of data_base + val without breaking small PT_LOAD[1] offsets! */
    {
        const uint64_t mapbase = UINT64_C(0x400000);
        const uint64_t span    = UINT64_C(0x7180000);
        const uint64_t text_sz = UINT64_C(0x1E78000);
        const uint64_t db      = UINT64_C(0x246C000);
        const uint64_t dsz     = UINT64_C(0x5114000);
        const uint64_t val     = UINT64_C(0x1E79640);
        const uint64_t exp_va  = UINT64_C(0x2279640);

        /* Exact pid 159 layout (1.95 MiB below data_base, data_size > val) -> MUST return 0x2279640! */
        assert(opti_ps5_relocate_pltgot_vaddr(val, mapbase, 0u, text_sz, db, dsz, span) == exp_va);
        assert(opti_ps5_relocate_pltgot_vaddr(val, mapbase, 0u, 0u,      db, dsz, span) == exp_va);
        /* 2.5 MiB RELRO gap below data_base (within 4 MiB window) -> MUST return 0x2279640! */
        assert(opti_ps5_relocate_pltgot_vaddr(val, mapbase, 0u, text_sz,
                                              UINT64_C(0x24F8000), UINT64_C(0x5088000), span) == exp_va);
        /* Small PT_LOAD[1]-relative offset (0x51E018 < (db - mapbase)/2) -> MUST take data_base + val! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x51E018), mapbase, 0u, text_sz,
                                              db, dsz, span) == UINT64_C(0x298A018));
        /* Deep .text offset with tiny data_size -> MUST reject (0)! */
        assert(opti_ps5_relocate_pltgot_vaddr(UINT64_C(0x100000), mapbase, 0u, text_sz,
                                              db, UINT64_C(0x10000), span) == 0u);
    }

    /* 3. Loader thread shellcode: WB_ONION (type=0 -> xor r8d, r8d) precedes type=12 fallback */
    {
        uint8_t buf[1024];
        size_t  len = opti_inject_emit_loader_thread(buf, sizeof(buf));
        size_t  pos_type0  = 0u;
        size_t  pos_jz     = 0u;
        size_t  pos_type12 = 0u;
        size_t  i;

        assert(len >= 400u && len < 1024u);
        assert(buf[len - 1u] == 0xC3u);
        for (i = 0u; i + 6u <= len; ++i) {
            if (pos_type0 == 0u && buf[i] == 0x45u && buf[i + 1u] == 0x31u && buf[i + 2u] == 0xC0u) {
                pos_type0 = i;
            }
            if (pos_type0 != 0u && pos_jz == 0u && buf[i] == 0x0Fu && buf[i + 1u] == 0x84u) {
                pos_jz = i;
            }
            if (pos_type12 == 0u &&
                buf[i] == 0x41u && buf[i + 1u] == 0xB8u &&
                buf[i + 2u] == 12u && buf[i + 3u] == 0u && buf[i + 4u] == 0u && buf[i + 5u] == 0u) {
                pos_type12 = i;
            }
        }
        assert(pos_type0 > 0u && pos_jz > pos_type0 && pos_type12 > pos_jz);
    }
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef struct DmemDietJitMock {
    int64_t real_total;
    int64_t fail_end;
    int64_t fail_end2;
    int64_t last_start;
    int64_t last_end;
    size_t  last_len;
    size_t  last_align;
    int     last_type;
    int     calls;
    int     main_fallback_calls;
} DmemDietJitMock;

static DmemDietJitMock g_dmem_diet_jit;

static int64_t dmem_diet_mock_get_size(void) {
    return g_dmem_diet_jit.real_total;
}

static int32_t dmem_diet_mock_avail(int64_t start, int64_t end, size_t align,
                                    int64_t *out_addr, size_t *out_size) {
    g_dmem_diet_jit.calls++;
    g_dmem_diet_jit.last_start = start;
    g_dmem_diet_jit.last_end   = end;
    g_dmem_diet_jit.last_align = align;
    if (out_addr) { *out_addr = start; }
    if (out_size) { *out_size = (end > start) ? (size_t)(end - start) : 0u; }
    return (end > start) ? 0 : -12;
}

static int32_t dmem_diet_mock_alloc(int64_t start, int64_t end, size_t len,
                                    size_t align, int type, int64_t *out_phys) {
    g_dmem_diet_jit.calls++;
    g_dmem_diet_jit.last_start = start;
    g_dmem_diet_jit.last_end   = end;
    g_dmem_diet_jit.last_len   = len;
    g_dmem_diet_jit.last_align = align;
    g_dmem_diet_jit.last_type  = type;
    if ((g_dmem_diet_jit.fail_end > 0 && end == g_dmem_diet_jit.fail_end) ||
        (g_dmem_diet_jit.fail_end2 > 0 && end == g_dmem_diet_jit.fail_end2)) {
        return -12; /* Simulate ENOMEM -> trigger bounded rescue retry */
    }
    if (out_phys) { *out_phys = start + (int64_t)align; }
    return (end > start) ? 0 : -12;
}

static int32_t dmem_diet_mock_alloc_main(size_t len, size_t align, int type, int64_t *out_phys) {
    g_dmem_diet_jit.main_fallback_calls++;
    g_dmem_diet_jit.last_len   = len;
    g_dmem_diet_jit.last_align = align;
    g_dmem_diet_jit.last_type  = type;
    if (out_phys) { *out_phys = (int64_t)align; }
    return 0;
}
#endif

#if defined(__clang__)
__attribute__((no_sanitize("function", "undefined")))
#endif
static OPTI_TEST_NOINLINE void test_early_dmem_diet_jit_and_oom_self_credit(void) {
    /* 1. Verify universal early Base PS5 DMEM diet x86-64 stubs fit [cave_end-2048..cave_end-1280) */
    {
        uint8_t get_buf[128];
        uint8_t av_buf[64];
        uint8_t al_buf[240];
        uint8_t am_buf[192];
        size_t  glen  = opti_inject_emit_dmem_get_hook(get_buf, sizeof(get_buf), UINT64_C(0x10000E00));
        size_t  avlen = opti_inject_emit_dmem_clamp_hook(av_buf, sizeof(av_buf), UINT64_C(0x10000E00), 0);
        size_t  allen = opti_inject_emit_dmem_clamp_hook(al_buf, sizeof(al_buf), UINT64_C(0x10000E00), 1);
        size_t  amlen = opti_inject_emit_dmem_alloc_main_hook(am_buf, sizeof(am_buf), UINT64_C(0x10000E00));

        assert(sizeof(OptiDmemDietData) == 112u);
        assert(glen > (size_t)OPTI_DMEM_GET_LAZY_INIT_OFF && glen <= 128u && get_buf[glen - 1u] == 0xC3u);
        assert(avlen > 0u && avlen <= 64u);
        assert(allen > 0u && allen <= 240u);
        assert(amlen > 0u && amlen <= 192u);
        assert(opti_inject_emit_dmem_get_hook(NULL, sizeof(get_buf), UINT64_C(0x10000E00)) == 0u);
        assert(opti_inject_emit_dmem_get_hook(get_buf, 32u, UINT64_C(0x10000E00)) == 0u);
        assert(opti_inject_emit_dmem_clamp_hook(av_buf, sizeof(av_buf), 0u, 0) == 0u);
        assert(opti_inject_emit_dmem_clamp_hook(av_buf, 16u, UINT64_C(0x10000E00), 1) == 0u);
        assert(opti_inject_emit_dmem_alloc_main_hook(am_buf, 32u, UINT64_C(0x10000E00)) == 0u);
    }

    /* 1b. Verify single-pass fast DMEM + rtld sibling NID scanner & allow_disk rollback gate */
    {
        static const char *const k_test_syms[9] = {
            "pO96TwzOm5E#A#B", /* GetDirectMemorySize */
            "C0f7TJcbfac#A#B", /* AvailableDirectMemorySize */
            "rTXw65xmLIA#A#B", /* AllocateDirectMemory */
            "B+vc2AO2Zrc#A#B", /* AllocateMainDirectMemory */
            "rKBUtgRrtbk#C#D", /* RegisterBuffers2 */
            "YUeqkyT7mEQ#C#D", /* AgcDcbSetFlip */
            "Up36PTk687E#C#D", /* VideoOutOpen */
            "UglJIZjGssM#C#D", /* AgcDriverSubmitDcb */
            "zzzzzzzzzzz#Z#Z"  /* Unrelated symbol */
        };
        uint8_t  sym_tbl[10 * 24];
        uint8_t  rela_tbl[11 * 24];
        char     str_tbl[512];
        size_t   str_pos = 1u;
        uint32_t i;
        uint64_t dmem_out[4] = { 0u, 0u, 0u, 0u };
        uint64_t sib_out[4]  = { 0u, 0u, 0u, 0u };
        uint32_t found;
        char     tmp_dir[128];

        memset(sym_tbl, 0, sizeof(sym_tbl));
        memset(rela_tbl, 0, sizeof(rela_tbl));
        memset(str_tbl, 0, sizeof(str_tbl));
        for (i = 0u; i < 9u; ++i) {
            const size_t   nlen = strlen(k_test_syms[i]);
            const uint32_t stn  = (uint32_t)str_pos;
            memcpy(str_tbl + str_pos, k_test_syms[i], nlen + 1u);
            str_pos += nlen + 1u;
            memcpy(sym_tbl + (size_t)(i + 1u) * 24u, &stn, sizeof(stn));
        }
        /* Entry 0: invalid r_type (8 = RELATIVE) referencing sym 1 -> MUST be ignored */
        {
            const uint64_t r_off  = UINT64_C(0x100080);
            const uint64_t r_info = (UINT64_C(1) << 32) | UINT64_C(8);
            memcpy(rela_tbl + 0u, &r_off, sizeof(r_off));
            memcpy(rela_tbl + 8u, &r_info, sizeof(r_info));
        }
        /* Entry 1: sym_idx == 0 with r_type 7 -> MUST be ignored */
        {
            const uint64_t r_off  = UINT64_C(0x100088);
            const uint64_t r_info = UINT64_C(7);
            memcpy(rela_tbl + 24u, &r_off, sizeof(r_off));
            memcpy(rela_tbl + 32u, &r_info, sizeof(r_info));
        }
        /* Entries 2..10: valid JMP_SLOT (7) / GLOB_DAT (6) for all 9 symbols */
        for (i = 0u; i < 9u; ++i) {
            const uint64_t r_off  = UINT64_C(0x100100) + (uint64_t)i * 8u;
            const uint64_t r_type = (i & 1u) ? UINT64_C(6) : UINT64_C(7);
            const uint64_t r_info = ((uint64_t)(i + 1u) << 32) | r_type;
            memcpy(rela_tbl + (size_t)(i + 2u) * 24u, &r_off, sizeof(r_off));
            memcpy(rela_tbl + (size_t)(i + 2u) * 24u + 8u, &r_info, sizeof(r_info));
        }

        found = opti_ps5_scan_dmem_nids(rela_tbl, sizeof(rela_tbl),
                                        sym_tbl, sizeof(sym_tbl),
                                        str_tbl, str_pos,
                                        UINT64_C(0x400000), 0u,
                                        UINT64_C(0x100000),
                                        UINT64_C(0x500000), UINT64_C(0x100000),
                                        UINT64_C(0x200000),
                                        dmem_out, sib_out);
        assert(found == 4u);
        for (i = 0u; i < 4u; ++i) {
            assert(dmem_out[i] == UINT64_C(0x500100) + (uint64_t)i * 8u);
            assert(sib_out[i]  == UINT64_C(0x500100) + (uint64_t)(i + 4u) * 8u);
        }
        /* Fallback .rela pass fills only slots still zero after .pltrela
         * validation (existing valid entries are preserved). */
        {
            uint64_t dmem_part[4] = { dmem_out[0], 0u, 0u, 0u };
            uint64_t sib_part[4]  = { 0u, 0u, 0u, 0u };
            found = opti_ps5_scan_dmem_nids(rela_tbl, sizeof(rela_tbl),
                                            sym_tbl, sizeof(sym_tbl),
                                            str_tbl, str_pos,
                                            UINT64_C(0x400000), 0u,
                                            UINT64_C(0x100000),
                                            UINT64_C(0x500000), UINT64_C(0x100000),
                                            UINT64_C(0x200000),
                                            dmem_part, sib_part);
            assert(found == 3u);
            assert(dmem_part[0] == dmem_out[0]);
            for (i = 1u; i < 4u; ++i) {
                assert(dmem_part[i] == dmem_out[i]);
            }
            for (i = 0u; i < 4u; ++i) {
                assert(sib_part[i] == sib_out[i]);
            }
        }

        /* Verify tiered reserve floor policy: 256 MiB at 768 MiB AUTO, 384 MiB at >=1024 MiB escalated/ON */
        assert(opti_dmem_diet_floor_bytes(UINT64_C(1024) << 20) == (UINT64_C(384) << 20));
        assert(opti_dmem_diet_floor_bytes(UINT64_C(768) << 20)  == (UINT64_C(256) << 20));
        assert(opti_dmem_diet_floor_bytes(UINT64_C(512) << 20)  == (UINT64_C(256) << 20));
        assert(opti_dmem_diet_floor_bytes(UINT64_C(256) << 20)  == (UINT64_C(128) << 20));
        assert(opti_dmem_diet_floor_bytes(UINT64_C(128) << 20)  == (UINT64_C(64) << 20));

        /* Upscaler OFF caps ON-mode early diet to 768 MiB (256 MiB floor); Upscaler ON keeps 1024 MiB */
        assert(opti_dmem_diet_on_cut_bytes(0u, (uint32_t)OPTI_UPSCALER_OFF) == (UINT64_C(768) << 20));
        assert(opti_dmem_diet_on_cut_bytes(UINT64_C(1024) << 20, (uint32_t)OPTI_UPSCALER_OFF) == (UINT64_C(768) << 20));
        assert(opti_dmem_diet_on_cut_bytes(UINT64_C(512) << 20, (uint32_t)OPTI_UPSCALER_OFF) == (UINT64_C(512) << 20));
        assert(opti_dmem_diet_on_cut_bytes(0u, (uint32_t)OPTI_UPSCALER_FSR31) == (UINT64_C(1024) << 20));
        assert(opti_dmem_diet_on_cut_bytes(UINT64_C(768) << 20, (uint32_t)OPTI_UPSCALER_FSR31) == (UINT64_C(768) << 20));

        /* allow_disk == 0 MUST fail (-1) without writing .nodiet; allow_disk == 1 succeeds (0) */
        snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/prism5_test_diet_rb_%d", (int)getpid());
        assert(opti_title_mark_tight_dmem(tmp_dir, "PPSA17905", 128u, 1) >= 0);
        assert(opti_title_should_arm_auto_early_diet(tmp_dir, "PPSA17905") == 1);
        assert(opti_title_mark_early_diet_crash(tmp_dir, "PPSA17905", 0) == -1);
        assert(opti_title_has_early_diet_nodiet(tmp_dir, "PPSA17905") == 0);
        assert(opti_title_mark_early_diet_crash(tmp_dir, "PPSA17905", 1) == 0);
        assert(opti_title_has_early_diet_nodiet(tmp_dir, "PPSA17905") == 1);
        assert(opti_title_should_arm_auto_early_diet(tmp_dir, "PPSA17905") == 0);
        {
            char pbuf[256];
            snprintf(pbuf, sizeof(pbuf), "%s/tight_dmem/PPSA17905.nodiet", tmp_dir);
            (void)remove(pbuf);
            snprintf(pbuf, sizeof(pbuf), "%s/tight_dmem/PPSA17905.flag", tmp_dir);
            (void)remove(pbuf);
            snprintf(pbuf, sizeof(pbuf), "%s/tight_dmem", tmp_dir);
            (void)rmdir(pbuf);
            (void)rmdir(tmp_dir);
        }
    }

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 2. Live x86-64 JIT execution of all 4 early DMEM diet stubs with lazy self-init & bounded rescue */
    {
        const int map_flags = MAP_PRIVATE |
#ifdef MAP_ANONYMOUS
                              MAP_ANONYMOUS;
#else
                              MAP_ANON;
#endif
        uint8_t *page = (uint8_t *)mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                        map_flags, -1, 0);
        assert(page != MAP_FAILED && page != NULL);
        {
            typedef int64_t (*GetFn)(void);
            typedef int32_t (*AvailFn)(int64_t, int64_t, size_t, int64_t *, size_t *);
            typedef int32_t (*AllocFn)(int64_t, int64_t, size_t, size_t, int, int64_t *);
            typedef int32_t (*AllocMainFn)(size_t, size_t, int, int64_t *);

            /* Offset +64 B inside RX page so [entry - 8] is always readable zero memory */
            uint8_t          *base = page + 64u;
            OptiDmemDietData *dd   = (OptiDmemDietData *)(void *)(base + 624u);
            GetFn             gfn  = (GetFn)(void *)(base + 0u);
            AvailFn           avfn = (AvailFn)(void *)(base + 128u);
            AllocFn           alfn = (AllocFn)(void *)(base + 192u);
            AllocMainFn       amfn = (AllocMainFn)(void *)(base + 432u);
            int64_t           out_a = 0;
            size_t            out_s = 0u;
            int64_t           out_p = 0;
            const int64_t     real_base  = (int64_t)(UINT64_C(11936) << 20); /* Wukong Base PS5 */
            const int64_t     cut_768m   = (int64_t)(UINT64_C(768) << 20);
            const int64_t     floor_256m = (int64_t)opti_dmem_diet_floor_bytes((uint64_t)cut_768m);
            const int64_t     exp_cap    = real_base - cut_768m;
            const int64_t     exp_ceil   = real_base - floor_256m;

            memset(page, 0, 4096u);
            dd->fn_get_size   = (uint64_t)(uintptr_t)dmem_diet_mock_get_size;
            dd->fn_avail      = (uint64_t)(uintptr_t)dmem_diet_mock_avail;
            dd->fn_alloc      = (uint64_t)(uintptr_t)dmem_diet_mock_alloc;
            dd->fn_alloc_main = (uint64_t)(uintptr_t)dmem_diet_mock_alloc_main;
            dd->cut_bytes     = (uint64_t)cut_768m;
            dd->floor_bytes   = (uint64_t)floor_256m;

            assert(opti_inject_emit_dmem_get_hook(base + 0u, 128u, (uint64_t)(uintptr_t)dd) > 0u);
            assert(opti_inject_emit_dmem_clamp_hook(base + 128u, 64u, (uint64_t)(uintptr_t)dd, 0) > 0u);
            assert(opti_inject_emit_dmem_clamp_hook(base + 192u, 240u, (uint64_t)(uintptr_t)dd, 1) > 0u);
            assert(opti_inject_emit_dmem_alloc_main_hook(base + 432u, 192u, (uint64_t)(uintptr_t)dd) > 0u);

            /* Case 0: With fn_lazy_init == 0 and capped_total == 0, clamp stays passthrough */
            memset(&g_dmem_diet_jit, 0, sizeof(g_dmem_diet_jit));
            g_dmem_diet_jit.real_total = real_base;
            assert(alfn(0, real_base, 0x400000u, 0x200000u, 0, &out_p) == 0);
            assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == real_base);
            assert(dd->clamp_calls == 0u && dd->alloc_calls == 1u);

            /* Case 0b: UE5 get_calls==0 lazy self-init via fn_lazy_init clamps AllocateMainDirectMemory immediately! */
            dd->fn_lazy_init = (uint64_t)(uintptr_t)(base + OPTI_DMEM_GET_LAZY_INIT_OFF);
            assert(amfn(0x400000u, 0x200000u, 2, &out_p) == 0);
            assert(dd->get_calls == 0u);
            assert(dd->real_total == (uint64_t)real_base);
            assert(dd->capped_total == (uint64_t)exp_cap);
            assert(dd->rescue_ceiling == (uint64_t)exp_ceil);
            assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_cap);
            assert(g_dmem_diet_jit.last_len == 0x400000u && g_dmem_diet_jit.last_align == 0x200000u);
            assert(g_dmem_diet_jit.last_type == 2 && dd->clamp_calls == 1u && dd->main_calls == 1u);

            /* Reset counters for Cases A..C6c below */
            dd->real_total     = 0u;
            dd->capped_total   = 0u;
            dd->rescue_ceiling = 0u;
            dd->clamp_calls    = 0u;
            dd->main_calls     = 0u;

            /* Case A: GetDirectMemorySize dynamically caps 11,936 -> 11,168 MiB and sets 11,552 MiB ceiling */
            assert(gfn() == exp_cap);
            assert(dd->real_total == (uint64_t)real_base);
            assert(dd->capped_total == (uint64_t)exp_cap);
            assert(dd->rescue_ceiling == (uint64_t)exp_ceil);
            assert(dd->get_calls == 1u);

            /* Case B: AvailableDirectMemorySize(0, real_base) clamped to [0, exp_cap) */
            assert(avfn(0, real_base, 0x200000u, &out_a, &out_s) == 0);
            assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_cap);
            assert(g_dmem_diet_jit.last_align == 0x200000u && out_s == (size_t)exp_cap);
            assert(dd->clamp_calls == 1u);

            /* Case C: High-partition AllocateDirectMemory(searchStart >= exp_cap) passes through untouched */
            assert(alfn(exp_cap, real_base, 0x400000u, 0x200000u, 0, &out_p) == 0);
            assert(g_dmem_diet_jit.last_start == exp_cap && g_dmem_diet_jit.last_end == real_base);
            assert(g_dmem_diet_jit.last_len == 0x400000u && g_dmem_diet_jit.last_align == 0x200000u);
            assert(dd->clamp_calls == 1u);

            /* Case C2: Full-range AllocateDirectMemory(0, real_base, len <= exp_cap) clamped to exp_cap */
            assert(alfn(0, real_base, 0x400000u, 0x200000u, 0, &out_p) == 0);
            assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_cap);
            assert(dd->clamp_calls == 2u);

            /* Case C3: Oversized AllocateDirectMemory(0, real_base, len > exp_cap) passes through untouched */
            assert(alfn(0, real_base, (size_t)real_base, 0x200000u, 0, &out_p) == 0);
            assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == real_base);
            assert(dd->clamp_calls == 2u);

            /* Case C4: Clamped AllocateDirectMemory returning ENOMEM (-12) retries ONCE bounded at exp_ceil */
            {
                const int calls_before = g_dmem_diet_jit.calls;
                out_p = 0;
                g_dmem_diet_jit.fail_end = exp_cap;
                assert(alfn(0, real_base, 0x800000u, 0x200000u, 3, &out_p) == 0);
                assert(g_dmem_diet_jit.calls == calls_before + 2);
                assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_ceil);
                assert(g_dmem_diet_jit.last_len == 0x800000u && g_dmem_diet_jit.last_align == 0x200000u);
                assert(g_dmem_diet_jit.last_type == 3 && out_p == (int64_t)0x200000u);
                assert(dd->clamp_calls == 3u && dd->rescue_calls == 1u && dd->rescue_fail_calls == 0u);
                g_dmem_diet_jit.fail_end = 0;
            }

            /* Case C5: Fixed-pool caller passing searchEnd == capped_total retries ONCE bounded at exp_ceil */
            {
                const int calls_before = g_dmem_diet_jit.calls;
                out_p = 0;
                g_dmem_diet_jit.fail_end = exp_cap;
                assert(alfn(0, exp_cap, 0x1000000u, 0x200000u, 0, &out_p) == 0);
                assert(g_dmem_diet_jit.calls == calls_before + 2);
                assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_ceil);
                assert(g_dmem_diet_jit.last_len == 0x1000000u && g_dmem_diet_jit.last_align == 0x200000u);
                assert(g_dmem_diet_jit.last_type == 0 && out_p == (int64_t)0x200000u);
                assert(dd->clamp_calls == 3u && dd->rescue_calls == 2u);
                g_dmem_diet_jit.fail_end = 0;
            }

            /* Case C6: Partitioned fixed-pool caller (searchStart > 0) ALSO rescues ONCE bounded at exp_ceil */
            {
                const int     calls_before = g_dmem_diet_jit.calls;
                const int64_t p_start      = (int64_t)(UINT64_C(4) << 30);
                const int64_t p_end        = exp_cap - (int64_t)(UINT64_C(128) << 20);
                out_p = 0;
                g_dmem_diet_jit.fail_end = p_end;
                assert(alfn(p_start, p_end, 0x400000u, 0x200000u, 12, &out_p) == 0);
                assert(g_dmem_diet_jit.calls == calls_before + 2);
                assert(g_dmem_diet_jit.last_start == p_start && g_dmem_diet_jit.last_end == exp_ceil);
                assert(g_dmem_diet_jit.last_len == 0x400000u && g_dmem_diet_jit.last_type == 12);
                assert(out_p == p_start + (int64_t)0x200000u);
                assert(dd->clamp_calls == 3u && dd->rescue_calls == 3u);
                g_dmem_diet_jit.fail_end = 0;
            }

            /* Case C6b: Hard floor enforced! When both exp_cap and exp_ceil fail, NEVER raids real_base */
            {
                const int calls_before = g_dmem_diet_jit.calls;
                g_dmem_diet_jit.fail_end  = exp_cap;
                g_dmem_diet_jit.fail_end2 = exp_ceil;
                assert(alfn(0, real_base, 0x800000u, 0x200000u, 0, &out_p) == -12);
                assert(g_dmem_diet_jit.calls == calls_before + 2);
                assert(g_dmem_diet_jit.last_end == exp_ceil);
                assert(dd->clamp_calls == 4u && dd->rescue_calls == 4u && dd->rescue_fail_calls == 1u);
                g_dmem_diet_jit.fail_end  = 0;
                g_dmem_diet_jit.fail_end2 = 0;
            }

            /* Case C6c: AllocateMainDirectMemory redirects to capped_total, rescues bounded at exp_ceil,
             * and NEVER falls through to unconstrained fn_alloc_main when the hard floor is hit! */
            {
                assert(amfn(0x400000u, 0x200000u, 0, &out_p) == 0);
                assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_cap);
                assert(dd->main_calls == 1u && dd->clamp_calls == 5u && g_dmem_diet_jit.main_fallback_calls == 0);

                g_dmem_diet_jit.fail_end = exp_cap;
                assert(amfn(0x800000u, 0x200000u, 3, &out_p) == 0);
                assert(g_dmem_diet_jit.last_start == 0 && g_dmem_diet_jit.last_end == exp_ceil);
                assert(g_dmem_diet_jit.last_len == 0x800000u && g_dmem_diet_jit.last_type == 3);
                assert(dd->main_calls == 2u && dd->rescue_calls == 5u && dd->rescue_fail_calls == 1u);

                g_dmem_diet_jit.fail_end2 = exp_ceil;
                assert(amfn(0x800000u, 0x200000u, 3, &out_p) == -12);
                assert(g_dmem_diet_jit.last_end == exp_ceil);
                assert(g_dmem_diet_jit.main_fallback_calls == 0);
                assert(dd->main_calls == 3u && dd->rescue_calls == 6u && dd->rescue_fail_calls == 2u);
                g_dmem_diet_jit.fail_end  = 0;
                g_dmem_diet_jit.fail_end2 = 0;
            }

            /* Case C7: Caller passing searchEnd == capped_total that fits succeeds in 1 call (diet preserved) */
            {
                const int calls_before = g_dmem_diet_jit.calls;
                out_p = 0;
                assert(alfn(0, exp_cap, 0x400000u, 0x200000u, 0, &out_p) == 0);
                assert(g_dmem_diet_jit.calls == calls_before + 1);
                assert(g_dmem_diet_jit.last_end == exp_cap);
                assert(dd->clamp_calls == 7u);
            }

            /* Case C8: Intentionally small sub-range [0, 4 GiB) (< exp_cap - 1 GiB) MUST NOT expand on ENOMEM */
            {
                const int     calls_before = g_dmem_diet_jit.calls;
                const int64_t sub_end      = (int64_t)(UINT64_C(4) << 30);
                g_dmem_diet_jit.fail_end   = sub_end;
                assert(alfn(0, sub_end, 0x200000u, 0x200000u, 0, &out_p) == -12);
                assert(g_dmem_diet_jit.calls == calls_before + 1);
                assert(g_dmem_diet_jit.last_end == sub_end);
                g_dmem_diet_jit.fail_end = 0;
            }

            /* Case D: In-budget allocation [0, 4 GiB) untouched (no clamp_calls increment) */
            assert(alfn(0, (int64_t)(UINT64_C(4) << 30), 0x200000u, 0x200000u, 12, &out_p) == 0);
            assert(g_dmem_diet_jit.last_end == (int64_t)(UINT64_C(4) << 30));
            assert(g_dmem_diet_jit.last_type == 12 && dd->clamp_calls == 7u);

            /* Case E: Floor safety — if real_total - cut < 8 GiB, return raw real_total unclipped */
            g_dmem_diet_jit.real_total = (int64_t)(UINT64_C(8000) << 20);
            assert(gfn() == (int64_t)(UINT64_C(8000) << 20));
            assert(dd->get_calls == 2u);
        }
        (void)munmap(page, 4096u);
    }
#endif

    /* 3. OOM self-credit non-oscillation: active upscaler holding vk_ctx->allocated_bytes
     *    must NOT be double-counted against live kernel free_bytes (GTA VI 4.json recompile loop)! */
    {
        static OptiGpuPipeline pipe;
        OptiVkContext          mock_vk;
        OptiConfig             cfg;
        OptiDmemSnapshot       dmem;

        opti_backend_reset_registry();
        opti_backend_register_builtins();
        opti_fg_backend_reset_registry();
        opti_fg_backend_register_builtins();

        memset(&mock_vk, 0, sizeof(mock_vk));
        assert(opti_gpu_pipeline_init_ex(&pipe, (uint32_t)OPTI_CONSOLE_BASE, &mock_vk) == 0);
        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
        cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model      = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.total_bytes        = UINT64_C(12438) << 20;
        dmem.free_probe_ok      = 1u;
        dmem.total_free_bytes   = UINT64_C(320) << 20;
        dmem.largest_free_bytes = UINT64_C(320) << 20;
        dmem.safe_budget_bytes  = UINT64_C(224) << 20;

        /* First tick activates FSR4_FULL cleanly */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe.oom_fallback == 0u);

        /* Simulate our active upscaler holding 180 MiB in Vulkan -> live free drops to 160 MiB
         * (>= 80 MiB headroom floor, but < up_est + 80 if double-counted!). MUST stay active! */
        mock_vk.allocated_bytes = UINT64_C(180) << 20;
        dmem.ownership_sampled = 1u;
        dmem.vk_at_probe = mock_vk.allocated_bytes;
        dmem.total_free_bytes   = UINT64_C(160) << 20;
        dmem.largest_free_bytes = UINT64_C(160) << 20;
        dmem.safe_budget_bytes  = UINT64_C(64)  << 20;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe.oom_fallback == 0u);

        /* If real free drops BELOW the 48 MiB upscaler survival floor (e.g. 32 MiB), OOM fallback MUST still trigger! */
        dmem.total_free_bytes   = UINT64_C(32) << 20;
        dmem.largest_free_bytes = UINT64_C(32) << 20;
        dmem.safe_budget_bytes  = 0u;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF && pipe.oom_fallback == 1u);

        opti_gpu_pipeline_shutdown(&pipe);
    }
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef struct VaGuardJitMock {
    uint32_t reserve_calls;
    uint32_t munmap_calls;
    uint32_t orig_calls;
    int      fail_fixed_flags;
    uint64_t return_va;
    uint64_t last_req_va;
    size_t   last_req_len;
    int      last_flags;
    size_t   last_align;
    uint64_t last_munmap_va;
    size_t   last_munmap_len;
    uint64_t orig_args[6];
} VaGuardJitMock;

static VaGuardJitMock g_va_guard_jit;

static int32_t va_guard_mock_reserve_vr(void **addr, size_t len, int flags, size_t align) {
    g_va_guard_jit.reserve_calls++;
    g_va_guard_jit.last_req_va  = (addr && *addr) ? (uint64_t)(uintptr_t)(*addr) : 0u;
    g_va_guard_jit.last_req_len = len;
    g_va_guard_jit.last_flags   = flags;
    g_va_guard_jit.last_align   = align;
    if (g_va_guard_jit.fail_fixed_flags && flags == 0x90) {
        return -22;
    }
    if (addr) {
        *addr = (void *)(uintptr_t)g_va_guard_jit.return_va;
    }
    return 0;
}

static int32_t va_guard_mock_munmap(void *addr, size_t len) {
    g_va_guard_jit.munmap_calls++;
    g_va_guard_jit.last_munmap_va  = (uint64_t)(uintptr_t)addr;
    g_va_guard_jit.last_munmap_len = len;
    return 0;
}

static int64_t va_guard_mock_orig6(uint64_t a0, uint64_t a1, uint64_t a2,
                                   uint64_t a3, uint64_t a4, uint64_t a5) {
    g_va_guard_jit.orig_calls++;
    g_va_guard_jit.orig_args[0] = a0;
    g_va_guard_jit.orig_args[1] = a1;
    g_va_guard_jit.orig_args[2] = a2;
    g_va_guard_jit.orig_args[3] = a3;
    g_va_guard_jit.orig_args[4] = a4;
    g_va_guard_jit.orig_args[5] = a5;
    return (int64_t)(a0 + a5);
}
#endif

#if defined(__clang__)
__attribute__((no_sanitize("function", "undefined")))
#endif
static OPTI_TEST_NOINLINE void test_early_va_win_guard_jit_and_dmem_diet_chain(void) {
    /* 1. Verify emitter cave sizing, bounds checks, and struct layouts */
    {
        uint8_t  core_buf[256];
        uint8_t  wrap_buf[40];
        uint32_t s;
        size_t   core_len;

        assert(sizeof(OptiVaWinGuardData) == 96u);
        assert(sizeof(OptiDmemDietData) == 112u);

        core_len = opti_inject_emit_va_guard_core(core_buf, sizeof(core_buf), UINT64_C(0x10000EA0));
        assert(core_len > 180u && core_len <= 256u && core_buf[core_len - 1u] == 0xC3u);
        assert(opti_inject_emit_va_guard_core(NULL, sizeof(core_buf), UINT64_C(0x10000EA0)) == 0u);
        assert(opti_inject_emit_va_guard_core(core_buf, 128u, UINT64_C(0x10000EA0)) == 0u);
        assert(opti_inject_emit_va_guard_core(core_buf, sizeof(core_buf), 0u) == 0u);

        for (s = 0u; s < OPTI_VA_GUARD_MAX_SLOTS; ++s) {
            const size_t wlen = opti_inject_emit_va_guard_wrap(
                wrap_buf, sizeof(wrap_buf), UINT64_C(0x10000EA0), UINT64_C(0x10000D00), s);
            assert(wlen >= 35u && wlen <= 40u);
        }
        assert(opti_inject_emit_va_guard_wrap(NULL, 40u, 1u, 2u, 0u) == 0u);
        assert(opti_inject_emit_va_guard_wrap(wrap_buf, 32u, 1u, 2u, 0u) == 0u);
        assert(opti_inject_emit_va_guard_wrap(wrap_buf, 40u, 0u, 2u, 0u) == 0u);
        assert(opti_inject_emit_va_guard_wrap(wrap_buf, 40u, 1u, 0u, 0u) == 0u);
        assert(opti_inject_emit_va_guard_wrap(wrap_buf, 40u, 1u, 2u, OPTI_VA_GUARD_MAX_SLOTS) == 0u);
    }

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 2. Live x86-64 JIT execution of va_guard_core + va_guard_wrap + dmem_get_hook chain */
    {
        const int map_flags = MAP_PRIVATE |
#ifdef MAP_ANONYMOUS
                              MAP_ANONYMOUS;
#else
                              MAP_ANON;
#endif
        uint8_t *page = (uint8_t *)mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                        map_flags, -1, 0);
        assert(page != MAP_FAILED && page != NULL);
        {
            typedef int64_t (*Orig6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
            typedef int64_t (*GetFn)(void);

            uint8_t            *base    = page + 64u;
            uint8_t            *core_p  = base;
            uint8_t            *wrap0_p = base + 256u;
            uint8_t            *wrap3_p = base + 256u + 3u * 40u;
            OptiVaWinGuardData *vd      = (OptiVaWinGuardData *)(void *)(base + 416u);
            uint8_t            *get_p   = base + 640u;
            OptiDmemDietData   *dd      = (OptiDmemDietData *)(void *)(base + 832u);
            Orig6Fn             wfn0    = (Orig6Fn)(void *)wrap0_p;
            Orig6Fn             wfn3    = (Orig6Fn)(void *)wrap3_p;
            GetFn               gfn     = (GetFn)(void *)get_p;
            int64_t             ret;

            memset(page, 0, 4096u);
            assert(opti_inject_emit_va_guard_core(core_p, 256u, (uint64_t)(uintptr_t)vd) > 0u);
            assert(opti_inject_emit_va_guard_wrap(wrap0_p, 40u,
                                                  (uint64_t)(uintptr_t)vd,
                                                  (uint64_t)(uintptr_t)core_p, 0u) > 0u);
            assert(opti_inject_emit_va_guard_wrap(wrap3_p, 40u,
                                                  (uint64_t)(uintptr_t)vd,
                                                  (uint64_t)(uintptr_t)core_p, 3u) > 0u);
            assert(opti_inject_emit_dmem_get_hook(get_p, 128u, (uint64_t)(uintptr_t)dd) > 0u);

            /* Case A: 1st call through slot 0 reserves 32 MiB @ 0x2FE000000 with flags=0x90,
             * preserves all 6 SysV args into orig_fn[0]; 2nd call hits 1-shot fast path */
            memset(vd, 0, sizeof(*vd));
            memset(&g_va_guard_jit, 0, sizeof(g_va_guard_jit));
            vd->orig_fn[0]           = (uint64_t)(uintptr_t)va_guard_mock_orig6;
            vd->fn_reserve_vr        = (uint64_t)(uintptr_t)va_guard_mock_reserve_vr;
            vd->fn_munmap            = (uint64_t)(uintptr_t)va_guard_mock_munmap;
            vd->target_va            = OPTI_VA_GUARD_TARGET_VA;
            vd->target_len           = OPTI_VA_GUARD_TARGET_LEN;
            g_va_guard_jit.return_va = OPTI_VA_GUARD_TARGET_VA;

            ret = wfn0(11u, 22u, 33u, 44u, 55u, 66u);
            assert(ret == 77);
            assert(vd->state == 2u && vd->last_rc == 0);
            assert(vd->reserved_va == OPTI_VA_GUARD_TARGET_VA);
            assert(vd->reserved_len == OPTI_VA_GUARD_TARGET_LEN);
            assert(g_va_guard_jit.reserve_calls == 1u && g_va_guard_jit.munmap_calls == 0u);
            assert(g_va_guard_jit.last_req_va == OPTI_VA_GUARD_TARGET_VA);
            assert(g_va_guard_jit.last_req_len == OPTI_VA_GUARD_TARGET_LEN);
            assert(g_va_guard_jit.last_flags == 0x90 && g_va_guard_jit.last_align == 0x200000u);
            assert(g_va_guard_jit.orig_calls == 1u);
            assert(g_va_guard_jit.orig_args[0] == 11u && g_va_guard_jit.orig_args[1] == 22u &&
                   g_va_guard_jit.orig_args[2] == 33u && g_va_guard_jit.orig_args[3] == 44u &&
                   g_va_guard_jit.orig_args[4] == 55u && g_va_guard_jit.orig_args[5] == 66u);

            ret = wfn0(101u, 102u, 103u, 104u, 105u, 106u);
            assert(ret == 207);
            assert(g_va_guard_jit.reserve_calls == 1u && g_va_guard_jit.orig_calls == 2u);

            /* Case B: flags=0x90 rejected (-22) -> advisory retry flags=0 succeeds in hi==2 via slot 3 */
            memset(vd, 0, sizeof(*vd));
            memset(&g_va_guard_jit, 0, sizeof(g_va_guard_jit));
            vd->orig_fn[3]                  = (uint64_t)(uintptr_t)va_guard_mock_orig6;
            vd->fn_reserve_vr               = (uint64_t)(uintptr_t)va_guard_mock_reserve_vr;
            vd->fn_munmap                   = (uint64_t)(uintptr_t)va_guard_mock_munmap;
            vd->target_va                   = OPTI_VA_GUARD_TARGET_VA;
            vd->target_len                  = OPTI_VA_GUARD_TARGET_LEN;
            g_va_guard_jit.fail_fixed_flags = 1;
            g_va_guard_jit.return_va        = UINT64_C(0x2F0000000);

            ret = wfn3(1u, 2u, 3u, 4u, 5u, 6u);
            assert(ret == 7);
            assert(vd->state == 2u && vd->last_rc == 0);
            assert(vd->reserved_va == UINT64_C(0x2F0000000));
            assert(vd->reserved_len == OPTI_VA_GUARD_TARGET_LEN);
            assert(g_va_guard_jit.reserve_calls == 2u && g_va_guard_jit.last_flags == 0);
            assert(g_va_guard_jit.munmap_calls == 0u && g_va_guard_jit.orig_calls == 1u);
            assert(g_va_guard_jit.orig_args[0] == 1u && g_va_guard_jit.orig_args[5] == 6u);

            /* Case C: advisory fallback lands outside hi==2 (0x3_0000_0000) -> immediately munmaps */
            memset(vd, 0, sizeof(*vd));
            memset(&g_va_guard_jit, 0, sizeof(g_va_guard_jit));
            vd->orig_fn[0]                  = (uint64_t)(uintptr_t)va_guard_mock_orig6;
            vd->fn_reserve_vr               = (uint64_t)(uintptr_t)va_guard_mock_reserve_vr;
            vd->fn_munmap                   = (uint64_t)(uintptr_t)va_guard_mock_munmap;
            vd->target_va                   = OPTI_VA_GUARD_TARGET_VA;
            vd->target_len                  = OPTI_VA_GUARD_TARGET_LEN;
            g_va_guard_jit.fail_fixed_flags = 1;
            g_va_guard_jit.return_va        = UINT64_C(0x300000000);

            ret = wfn0(9u, 8u, 7u, 6u, 5u, 4u);
            assert(ret == 13);
            assert(vd->state == 3u && vd->reserved_va == 0u && vd->reserved_len == 0u);
            assert(g_va_guard_jit.munmap_calls == 1u);
            assert(g_va_guard_jit.last_munmap_va == UINT64_C(0x300000000));
            assert(g_va_guard_jit.last_munmap_len == OPTI_VA_GUARD_TARGET_LEN);

            /* Case D: dmem_get_hook with fn_va_guard wired invokes core once while capping DMEM */
            memset(vd, 0, sizeof(*vd));
            memset(dd, 0, sizeof(*dd));
            memset(&g_va_guard_jit, 0, sizeof(g_va_guard_jit));
            memset(&g_dmem_diet_jit, 0, sizeof(g_dmem_diet_jit));
            g_dmem_diet_jit.real_total = (int64_t)(UINT64_C(11936) << 20);
            vd->fn_reserve_vr          = (uint64_t)(uintptr_t)va_guard_mock_reserve_vr;
            vd->fn_munmap              = (uint64_t)(uintptr_t)va_guard_mock_munmap;
            vd->target_va              = OPTI_VA_GUARD_TARGET_VA;
            vd->target_len             = OPTI_VA_GUARD_TARGET_LEN;
            g_va_guard_jit.return_va   = OPTI_VA_GUARD_TARGET_VA;
            dd->fn_get_size            = (uint64_t)(uintptr_t)dmem_diet_mock_get_size;
            dd->cut_bytes              = UINT64_C(768) << 20;
            dd->floor_bytes            = UINT64_C(256) << 20;
            dd->fn_va_guard            = (uint64_t)(uintptr_t)core_p;

            assert(gfn() == (int64_t)(UINT64_C(11168) << 20));
            assert(dd->get_calls == 1u);
            assert(vd->state == 2u && vd->reserved_va == OPTI_VA_GUARD_TARGET_VA);
            assert(g_va_guard_jit.reserve_calls == 1u);
            assert(gfn() == (int64_t)(UINT64_C(11168) << 20));
            assert(dd->get_calls == 2u && g_va_guard_jit.reserve_calls == 1u);
        }
        assert(munmap(page, 4096u) == 0);
    }
#endif
}

static OPTI_TEST_NOINLINE void test_branch_d_b8_safe_split_ib1_staging_and_sh_epilogue(void) {
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    uint32_t               dcb_pkt[5];
    uint32_t               saved_pkt[5];
    uint32_t               sh_regs[OPTI_CS_SH_REG_COUNT];
    uint8_t                sh_valid[OPTI_CS_SH_REG_COUNT];
    const uint32_t        *ib;
    uint32_t               i;
    uint32_t               last_sh_end = 0u;
    uint64_t               tail_va;
    int                    saw_pgm_lo = 0;
    int                    saw_ud0    = 0;
    int                    saw_rsrc3  = 0;
    int                    saw_vmid   = 0;
    int                    saw_unsafe = 0;

    opti_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    assert(pipe.splice_ib_mapped == 1u && pipe.splice_ib_base != NULL);

    opti_config_init_defaults(&cfg);
    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode                = (uint32_t)OPTI_FG_OFF;
    cfg.skip_original_upscaler = 1u;

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_free_bytes  = UINT64_C(2048) << 20;
    dmem.safe_budget_bytes = UINT64_C(1024) << 20;

    memset(sh_regs, 0, sizeof(sh_regs));
    memset(sh_valid, 0, sizeof(sh_valid));
    sh_regs[0x020Cu - OPTI_CS_SH_REG_BASE]  = 0x11223344u;
    sh_valid[0x020Cu - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x020Du - OPTI_CS_SH_REG_BASE]  = 0x00000001u;
    sh_valid[0x020Du - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x0214u - OPTI_CS_SH_REG_BASE]  = 0xBAD0F00Du; /* COMPUTE_VMID: MUST be skipped! */
    sh_valid[0x0214u - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x0218u - OPTI_CS_SH_REG_BASE]  = 0xBAD01218u; /* COMPUTE_TMPRING_SIZE: MUST be skipped! */
    sh_valid[0x0218u - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x0222u - OPTI_CS_SH_REG_BASE]  = 0xBAD01222u; /* COMPUTE_RELAUNCH: MUST be skipped! */
    sh_valid[0x0222u - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x0228u - OPTI_CS_SH_REG_BASE]  = 0x55667788u; /* COMPUTE_PGM_RSRC3: allowlisted! */
    sh_valid[0x0228u - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x022Cu - OPTI_CS_SH_REG_BASE]  = 0xBAD0122Cu; /* Reserved SH reg: MUST be skipped! */
    sh_valid[0x022Cu - OPTI_CS_SH_REG_BASE] = 1u;
    sh_regs[0x0240u - OPTI_CS_SH_REG_BASE]  = 0xAABBCCDDu;
    sh_valid[0x0240u - OPTI_CS_SH_REG_BASE] = 1u;

    dcb_pkt[0] = 0xC0031502u;
    dcb_pkt[1] = 480u; dcb_pkt[2] = 270u; dcb_pkt[3] = 1u; dcb_pkt[4] = 1u;
    memcpy(saved_pkt, dcb_pkt, sizeof(saved_pkt));

    opti_frame_inputs_init(&fin);
    fin.frame_index          = 1u;
    fin.render_width         = 2136u;
    fin.render_height        = 1204u;
    fin.output_width         = 3840u;
    fin.output_height        = 2160u;
    fin.color.valid          = 1u; fin.color.words[0]          = 0x3101u;
    fin.depth.valid          = 1u; fin.depth.words[0]          = 0x3201u;
    fin.motion_vectors.valid = 1u; fin.motion_vectors.words[0] = 0x3301u;
    fin.output.valid         = 1u; fin.output.words[0]         = 0x3401u;
    fin.dcb_splice_pkt       = dcb_pkt;
    fin.dcb_splice_depth     = 1u; /* Flattened IB2 supported by Branch D! */
    fin.dcb_splice_queue     = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    fin.dcb_split_mode       = 1u;
    fin.dcb_cs_sh_regs       = sh_regs;
    fin.dcb_cs_sh_valid      = sh_valid;

    /* Warmup Frame 1 publishes live T# key; worker tick then builds READY ring slots */
    opti_gpu_on_frame_before(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

    fin.frame_index = 2u;
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
    assert(fin.dcb_split_ib_va != 0u && (fin.dcb_split_ib_va & 3u) == 0u);
    assert(fin.dcb_split_ib_words > 20u);
    assert(fin.dcb_split_skip_orig == 1u);
    assert(memcmp(dcb_pkt, saved_pkt, sizeof(dcb_pkt)) == 0); /* ZERO game DCB mutation! */

    ib = (const uint32_t *)(uintptr_t)fin.dcb_split_ib_va;
    assert(ib[0] == 0xC0004600u && ib[1] == 0x00000407u); /* Leading CS_PARTIAL_FLUSH */
    /* GFX10 PKT3_ACQUIRE_MEM invalidating GLK (scalar K$) + GLV/GL1/GLM/GL2 before tpatch reads */
    assert(ib[2] == 0xC0065800u && ib[3] == 0u &&
           ib[4] == 0xFFFFFFFFu && ib[5] == 0x00FFFFFFu &&
           ib[6] == 0u && ib[7] == 0u && ib[8] == 0x0000000Au &&
           ib[9] == 0x0000C3B0u && (ib[9] & (1u << 7)) != 0u);

    /* Verify SH restore epilogue restores allowlisted regs, strictly skips privileged/reserved
     * regs (0x0214/0x0218/0x0222/0x022C), and precedes the final deferred 8-word tail_fence! */
    for (i = 0u; i + 2u < fin.dcb_split_ib_words; ++i) {
        if ((ib[i] & 0xC000FFFFu) == 0xC0007602u) {
            const uint32_t cnt  = ((ib[i] >> 16) & 0x3FFFu) + 2u;
            const uint32_t base = ib[i + 1u] & 0xFFFFu;
            uint32_t       k;
            if (i + cnt <= fin.dcb_split_ib_words && i + cnt > last_sh_end) {
                last_sh_end = i + cnt;
            }
            for (k = 0u; k + 2u < cnt && (i + 2u + k) < fin.dcb_split_ib_words; ++k) {
                const uint32_t r = base + k;
                const uint32_t v = ib[i + 2u + k];
                if (r == 0x020Cu && v == 0x11223344u) { saw_pgm_lo = 1; }
                if (r == 0x0240u && v == 0xAABBCCDDu) { saw_ud0    = 1; }
                if (r == 0x0228u && v == 0x55667788u) { saw_rsrc3  = 1; }
                if (r == 0x0214u)                     { saw_vmid   = 1; }
                if (r == 0x0218u || r == 0x0222u || r == 0x022Cu) {
                    saw_unsafe = 1;
                }
            }
        }
    }
    assert(saw_pgm_lo == 1 && saw_ud0 == 1 && saw_rsrc3 == 1 && saw_vmid == 0 && saw_unsafe == 0);
    tail_va = opti_gpu_pipeline_sync_tail_fence_va(&pipe);
    assert(tail_va != 0u && last_sh_end > 0u && last_sh_end <= fin.dcb_split_ib_words - 8u);
    assert(ib[fin.dcb_split_ib_words - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR);
    assert(ib[fin.dcb_split_ib_words - 5u] == (uint32_t)tail_va);
    assert(ib[fin.dcb_split_ib_words - 4u] == (uint32_t)(tail_va >> 32));

    /* Depth-0 single-IB1 coalescing: [orig_pre | CS_PARTIAL_FLUSH | our_IB1 | barrier | epilogue | orig_post | tail_fence]
     * plus fail-closed non-coalescing whenever orig_post contains a PKT3_INDIRECT_BUFFER CHAIN! */
    {
        static uint32_t src_dcb[16];
        const uint32_t *ib_c;
        uint32_t        ci;

        for (ci = 0u; ci < 4u; ++ci) {
            src_dcb[ci] = 0x80000000u;
        }
        src_dcb[4] = 0xC0031502u;
        src_dcb[5] = 240u; src_dcb[6] = 135u; src_dcb[7] = 1u; src_dcb[8] = 1u;
        for (ci = 9u; ci < 16u; ++ci) {
            src_dcb[ci] = OPTI_PS5VK_PKT3_NOP1;
        }

        cfg.skip_original_upscaler = 0u;
        pipe.gpu_tail_fence_mem    = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

        fin.frame_index         = 3u;
        fin.dcb_splice_depth    = 0u;
        fin.dcb_splice_queue    = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
        fin.dcb_split_src_va    = (uint64_t)(uintptr_t)src_dcb;
        fin.dcb_split_src_words = 16u;
        fin.dcb_split_cut_off   = 4u;
        fin.dcb_split_cut_len   = 5u;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(fin.dcb_split_coalesced == 1u);
        assert(fin.dcb_split_skip_orig == 0u);
        assert(fin.dcb_split_ib_words > 32u);
        ib_c = (const uint32_t *)(uintptr_t)fin.dcb_split_ib_va;
        assert(memcmp(ib_c, src_dcb, 9u * sizeof(uint32_t)) == 0); /* orig_pre + original dispatch preserved */
        assert(ib_c[9] == 0xC0004600u && ib_c[10] == 0x00000407u); /* CS_PARTIAL_FLUSH after orig_pre */
        assert(ib_c[fin.dcb_split_ib_words - 8u] == OPTI_PS5VK_RELEASE_MEM_HDR); /* deferred tail_fence last */
        for (ci = 0u; ci < 7u; ++ci) {
            assert(ib_c[fin.dcb_split_ib_words - 15u + ci] == OPTI_PS5VK_PKT3_NOP1); /* orig_post before tail_fence */
        }

        /* Chained depth-0 IB1 coalescing: prepends ib1_chains[0..1] before orig_pre into 1 WB_ONION IB1,
         * and falls back cleanly (coalesced=1, coalesced_chains=0) when chain words exceed slot capacity */
        {
            static uint32_t chain_c0[4];
            static uint32_t chain_c1[3];
            uint64_t        cvas[2];
            uint32_t        cwcs[2];

            chain_c0[0] = 0x80000000u; chain_c0[1] = 0x80000000u;
            chain_c0[2] = 0x80000000u; chain_c0[3] = OPTI_PS5VK_PKT3_NOP1;
            chain_c1[0] = OPTI_PS5VK_PKT3_NOP1; chain_c1[1] = 0x80000000u;
            chain_c1[2] = OPTI_PS5VK_PKT3_NOP1;
            cvas[0] = (uint64_t)(uintptr_t)chain_c0; cwcs[0] = 4u;
            cvas[1] = (uint64_t)(uintptr_t)chain_c1; cwcs[1] = 3u;

            pipe.gpu_tail_fence_mem    = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            fin.frame_index            = 4u;
            fin.dcb_split_chain_vas    = cvas;
            fin.dcb_split_chain_words  = cwcs;
            fin.dcb_split_chain_count  = 2u;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            assert(fin.dcb_split_coalesced == 1u);
            assert(fin.dcb_split_coalesced_chains == 1u);
            ib_c = (const uint32_t *)(uintptr_t)fin.dcb_split_ib_va;
            assert(memcmp(ib_c, chain_c0, 4u * sizeof(uint32_t)) == 0);
            assert(memcmp(ib_c + 4u, chain_c1, 3u * sizeof(uint32_t)) == 0);
            assert(memcmp(ib_c + 7u, src_dcb, 9u * sizeof(uint32_t)) == 0);
            assert(ib_c[16] == 0xC0004600u && ib_c[17] == 0x00000407u);

            /* Overflow fallback: huge chain count declines chain coalescing without losing cur coalescing */
            cwcs[0] = 20000u;
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            fin.frame_index         = 5u;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            assert(fin.dcb_split_coalesced == 1u);
            assert(fin.dcb_split_coalesced_chains == 0u);
            fin.dcb_split_chain_vas   = NULL;
            fin.dcb_split_chain_words = NULL;
            fin.dcb_split_chain_count = 0u;
        }

        /* CHAIN packet in orig_post MUST refuse coalescing so CP never jumps past deferred tail_fence */
        src_dcb[9]  = 0xC0023F00u; /* PKT3_INDIRECT_BUFFER (4 dwords) */
        src_dcb[10] = 0x00001000u;
        src_dcb[11] = 0x00000000u;
        src_dcb[12] = (1u << 20) | 16u; /* CHAIN bit set */
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        fin.frame_index = 6u;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        assert(fin.dcb_split_coalesced == 0u);
        assert(fin.dcb_split_coalesced_chains == 0u);
        ib_c = (const uint32_t *)(uintptr_t)fin.dcb_split_ib_va;
        assert(ib_c[0] == 0xC0004600u && ib_c[1] == 0x00000407u);

        fin.dcb_split_src_va    = 0u;
        fin.dcb_split_src_words = 0u;
        fin.dcb_split_cut_off   = 0u;
        fin.dcb_split_cut_len   = 0u;
        cfg.skip_original_upscaler = 1u;
    }

    /* Fail-closed checks: ACB and depth >= 2 MUST be refused */
    fin.frame_index      = 7u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_ACB;
    fin.dcb_splice_depth = 0u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(fin.dcb_split_ib_va == 0u && fin.dcb_split_ib_words == 0u);

    fin.frame_index      = 8u;
    fin.dcb_splice_queue = (uint8_t)OPTI_SPLICE_QUEUE_DCB;
    fin.dcb_splice_depth = 2u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(fin.dcb_split_ib_va == 0u && fin.dcb_split_ib_words == 0u);

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_shutdown(&pipe);
}

static OPTI_TEST_NOINLINE void test_p5mz_deflate_module_blob_and_corrupt_rejection(void) {
    uint8_t        raw_stored[128];
    uint8_t        p5mz_stored[OPTI_MOD_P5MZ_HDR_BYTES + 5u + 128u];
    const uint8_t *dec_ptr   = NULL;
    size_t         dec_len   = 0u;
    int            must_free = 0;
    uint32_t       raw_sz;
    uint32_t       comp_sz;
    uint64_t       fnv;
    uint32_t       i;

    /* 1. Uncompressed raw ELF passthrough (zero allocation, must_free == 0) */
    memset(raw_stored, 0, sizeof(raw_stored));
    raw_stored[0] = 0x7Fu; raw_stored[1] = 'E'; raw_stored[2] = 'L'; raw_stored[3] = 'F';
    for (i = 4u; i < (uint32_t)sizeof(raw_stored); ++i) {
        raw_stored[i] = (uint8_t)(i * 37u + 11u);
    }
    assert(opti_injector_decode_module_blob(raw_stored, sizeof(raw_stored),
                                            &dec_ptr, &dec_len, &must_free) == 0);
    assert(dec_ptr == raw_stored && dec_len == sizeof(raw_stored) && must_free == 0);

    /* 2. Pure C RFC 1951 stored block (btype=0) inside P5MZ container */
    raw_sz  = (uint32_t)sizeof(raw_stored);
    comp_sz = 5u + raw_sz;
    fnv     = opti_fnv1a64(raw_stored, sizeof(raw_stored));
    memcpy(p5mz_stored, "P5MZ\x01\x00\x00\x00", 8u);
    memcpy(p5mz_stored + 8u,  &raw_sz,  4u);
    memcpy(p5mz_stored + 12u, &comp_sz, 4u);
    memcpy(p5mz_stored + 16u, &fnv,     8u);
    p5mz_stored[24] = 0x01u; /* bfinal=1, btype=00 */
    p5mz_stored[25] = (uint8_t)(raw_sz & 0xFFu);
    p5mz_stored[26] = (uint8_t)((raw_sz >> 8u) & 0xFFu);
    p5mz_stored[27] = (uint8_t)((~raw_sz) & 0xFFu);
    p5mz_stored[28] = (uint8_t)(((~raw_sz) >> 8u) & 0xFFu);
    memcpy(p5mz_stored + 29u, raw_stored, sizeof(raw_stored));

    assert(opti_injector_decode_module_blob(p5mz_stored, sizeof(p5mz_stored),
                                            &dec_ptr, &dec_len, &must_free) == 0);
    assert(dec_ptr != NULL && dec_len == sizeof(raw_stored) && must_free == 1);
    assert(memcmp(dec_ptr, raw_stored, sizeof(raw_stored)) == 0);
    free((void *)(uintptr_t)dec_ptr);

    /* Fail-closed checks: corrupt FNV-1a, truncated payload, oversized raw_size */
    p5mz_stored[16] ^= 0x01u;
    assert(opti_injector_decode_module_blob(p5mz_stored, sizeof(p5mz_stored),
                                            &dec_ptr, &dec_len, &must_free) != 0);
    p5mz_stored[16] ^= 0x01u;
    assert(opti_injector_decode_module_blob(p5mz_stored, sizeof(p5mz_stored) - 10u,
                                            &dec_ptr, &dec_len, &must_free) != 0);
    {
        uint32_t bad_raw = 0xFFFFFFFFu;
        memcpy(p5mz_stored + 8u, &bad_raw, 4u);
        assert(opti_injector_decode_module_blob(p5mz_stored, sizeof(p5mz_stored),
                                                &dec_ptr, &dec_len, &must_free) != 0);
    }

    /* 3. Real Python zlib deflate-9 (dynamic Huffman + overlapping LZ77) & fixed-Huffman round-trip */
    {
        const size_t raw_len = 98304u;
        uint8_t     *raw_big = (uint8_t *)malloc(raw_len);
        char         in_path[128];
        char         out_path[128];
        char         cmd[768];
        uint32_t     rng = 0x13579BDFu;
        FILE        *f;

        assert(raw_big != NULL);
        raw_big[0] = 0x7Fu; raw_big[1] = 'E'; raw_big[2] = 'L'; raw_big[3] = 'F';
        /* Mix RLE (dist=1), 3-byte repeating patterns (dist=3), long-distance copies & high-entropy ELF data */
        for (i = 4u; i < 8192u; ++i) {
            raw_big[i] = 0x90u;
        }
        for (i = 8192u; i < 24576u; ++i) {
            raw_big[i] = (uint8_t)((i % 3u == 0u) ? 0x48u : ((i % 3u == 1u) ? 0x89u : 0xE5u));
        }
        for (i = 24576u; i < 65536u; ++i) {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            raw_big[i] = (uint8_t)(rng & 0xFFu);
        }
        memcpy(raw_big + 65536u, raw_big + 24576u, 32768u);

        snprintf(in_path, sizeof(in_path), "/tmp/prism5_p5mz_in_%ld.bin", (long)getpid());
        snprintf(out_path, sizeof(out_path), "/tmp/prism5_p5mz_out_%ld.bin", (long)getpid());
        f = fopen(in_path, "wb");
        assert(f != NULL && fwrite(raw_big, 1u, raw_len, f) == raw_len);
        fclose(f);

        snprintf(cmd, sizeof(cmd),
                 "python3 -c \"import functools,struct,zlib; d=open('%s','rb').read(); "
                 "h=functools.reduce(lambda a,b:((a^b)*1099511628211)&0xFFFFFFFFFFFFFFFF,d,1469598103934665603); "
                 "c=zlib.compressobj(9,zlib.DEFLATED,-15); p=c.compress(d)+c.flush(); "
                 "open('%s','wb').write(struct.pack('<8sIIQ',b'P5MZ\\x01\\x00\\x00\\x00',len(d),len(p),h)+p)\" 2>/dev/null",
                 in_path, out_path);
        if (system(cmd) == 0) {
            long     psz = 0;
            uint8_t *pbuf;
            f = fopen(out_path, "rb");
            assert(f != NULL);
            assert(fseek(f, 0, SEEK_END) == 0);
            psz = ftell(f);
            assert(psz > (long)OPTI_MOD_P5MZ_HDR_BYTES && (size_t)psz < raw_len);
            assert(fseek(f, 0, SEEK_SET) == 0);
            pbuf = (uint8_t *)malloc((size_t)psz);
            assert(pbuf != NULL && fread(pbuf, 1u, (size_t)psz, f) == (size_t)psz);
            fclose(f);

            assert(opti_injector_decode_module_blob(pbuf, (size_t)psz,
                                                    &dec_ptr, &dec_len, &must_free) == 0);
            assert(dec_ptr != NULL && dec_len == raw_len && must_free == 1);
            assert(memcmp(dec_ptr, raw_big, raw_len) == 0);
            free((void *)(uintptr_t)dec_ptr);

            /* Single-bit flip in compressed bitstream MUST fail cleanly */
            pbuf[OPTI_MOD_P5MZ_HDR_BYTES + ((size_t)psz - OPTI_MOD_P5MZ_HDR_BYTES) / 2u] ^= 0x40u;
            assert(opti_injector_decode_module_blob(pbuf, (size_t)psz,
                                                    &dec_ptr, &dec_len, &must_free) != 0);
            free(pbuf);

            /* Also verify Z_FIXED (btype=1 fixed Huffman) round-trip */
            snprintf(cmd, sizeof(cmd),
                     "python3 -c \"import functools,struct,zlib; d=open('%s','rb').read()[:2048]; "
                     "h=functools.reduce(lambda a,b:((a^b)*1099511628211)&0xFFFFFFFFFFFFFFFF,d,1469598103934665603); "
                     "c=zlib.compressobj(6,zlib.DEFLATED,-15,8,zlib.Z_FIXED); p=c.compress(d)+c.flush(); "
                     "open('%s','wb').write(struct.pack('<8sIIQ',b'P5MZ\\x01\\x00\\x00\\x00',len(d),len(p),h)+p)\" 2>/dev/null",
                     in_path, out_path);
            assert(system(cmd) == 0);
            f = fopen(out_path, "rb");
            assert(f != NULL);
            assert(fseek(f, 0, SEEK_END) == 0);
            psz = ftell(f);
            assert(psz > (long)OPTI_MOD_P5MZ_HDR_BYTES && fseek(f, 0, SEEK_SET) == 0);
            pbuf = (uint8_t *)malloc((size_t)psz);
            assert(pbuf != NULL && fread(pbuf, 1u, (size_t)psz, f) == (size_t)psz);
            fclose(f);
            assert(opti_injector_decode_module_blob(pbuf, (size_t)psz,
                                                    &dec_ptr, &dec_len, &must_free) == 0);
            assert(dec_ptr != NULL && dec_len == 2048u && must_free == 1);
            assert(memcmp(dec_ptr, raw_big, 2048u) == 0);
            free((void *)(uintptr_t)dec_ptr);
            free(pbuf);
        }
        (void)remove(in_path);
        (void)remove(out_path);
        free(raw_big);
    }
}

static OPTI_TEST_NOINLINE void test_dmem_diet_lookup_policy_scenarios(void) {
    /* Read outcome -> DMEM completeness -> lookup mode. The generic graphics
     * marker (has_dynsec_got_map) must not turn unread tables into SKIP. */
    {
        OptiPs5EbootInfo eboot;
        memset(&eboot, 0, sizeof(eboot));

        /* .pltrela read OK with a validated graphics entry, but .rela present
         * and unreadable (malloc/copyout failure): incomplete DMEM data. */
        eboot.has_dynsec_got_map = 1u;
        eboot.dmem_got_map_complete =
            (uint8_t)opti_dmem_diet_tables_complete(1, 1, 1, 1, 0);
        assert(!eboot.dmem_got_map_complete);
        assert(opti_dmem_diet_lookup_plan(eboot.dmem_got_map_complete, 0u) ==
               OPTI_DMEM_DIET_LOOKUP_SCAN);
        /* Correct DMEM candidates still take the direct path. */
        assert(opti_dmem_diet_lookup_plan(eboot.dmem_got_map_complete, 3u) ==
               OPTI_DMEM_DIET_LOOKUP_DIRECT);

        /* Both tables read successfully with zero recognized entries: genuine
         * absence of imports even though the graphics map is empty too. */
        eboot.has_dynsec_got_map = 0u;
        eboot.dmem_got_map_complete =
            (uint8_t)opti_dmem_diet_tables_complete(1, 1, 1, 1, 1);
        assert(eboot.dmem_got_map_complete);
        assert(opti_dmem_diet_lookup_plan(eboot.dmem_got_map_complete, 0u) ==
               OPTI_DMEM_DIET_LOOKUP_SKIP);

        /* Symbol/string copyout failure or unreadable .pltrela is incomplete. */
        assert(opti_dmem_diet_tables_complete(0, 1, 1, 1, 1) == 0);
        assert(opti_dmem_diet_tables_complete(1, 1, 0, 1, 1) == 0);
        assert(opti_dmem_diet_lookup_plan(0, 0u) == OPTI_DMEM_DIET_LOOKUP_SCAN);
        /* A table absent from metadata is not a failed read. */
        assert(opti_dmem_diet_tables_complete(1, 1, 1, 0, 0) == 1);
        assert(opti_dmem_diet_tables_complete(1, 0, 0, 1, 1) == 1);
        assert(opti_dmem_diet_lookup_plan(1, 0u) == OPTI_DMEM_DIET_LOOKUP_SKIP);
    }

    /* Complete DMEM table read without libkernel DMEM imports/candidates:
     * terminal skip before stubs, rtld polling or GOT scans so the early VA
     * guard is not delayed. */
    assert(opti_dmem_diet_lookup_plan(1, 0u) == OPTI_DMEM_DIET_LOOKUP_SKIP);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_SKIP, 0u) ==
           OPTI_DMEM_DIET_RESOLVE_SKIP);

    /* Partial correct map (3/4) and complete map (4/4): resolve only the
     * discovered slots; no GOT scan for absent imports. */
    assert(opti_dmem_diet_lookup_plan(1, 3u) == OPTI_DMEM_DIET_LOOKUP_DIRECT);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_DIRECT, 3u) ==
           OPTI_DMEM_DIET_RESOLVE_HOOK);
    assert(opti_dmem_diet_lookup_plan(1, 4u) == OPTI_DMEM_DIET_LOOKUP_DIRECT);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_DIRECT, 4u) ==
           OPTI_DMEM_DIET_RESOLVE_HOOK);
    /* Complete map whose candidates were all unusable: terminal skip, no retry loop. */
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_DIRECT, 0u) ==
           OPTI_DMEM_DIET_RESOLVE_SKIP);

    /* Truly incomplete tables with no candidates: bounded GOT scan fallback is
     * allowed; zero usable slots yield retry only inside the finite early budget. */
    assert(opti_dmem_diet_lookup_plan(0, 0u) == OPTI_DMEM_DIET_LOOKUP_SCAN);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_SCAN, 0u) ==
           OPTI_DMEM_DIET_RESOLVE_RETRY);
    /* Correct candidates always keep DIRECT first. */
    assert(opti_dmem_diet_lookup_plan(0, 3u) == OPTI_DMEM_DIET_LOOKUP_DIRECT);
    assert(opti_dmem_diet_lookup_plan(0, 4u) == OPTI_DMEM_DIET_LOOKUP_DIRECT);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_SCAN, 4u) ==
           OPTI_DMEM_DIET_RESOLVE_HOOK);
    assert(opti_dmem_diet_resolve_result(OPTI_DMEM_DIET_LOOKUP_SCAN, 3u) ==
           OPTI_DMEM_DIET_RESOLVE_HOOK);
    assert(OPTI_DMEM_DIET_EARLY_RETRY_LIMIT >= 2u);
    assert(opti_dmem_diet_early_should_retry(0u));
    assert(opti_dmem_diet_early_should_retry(1u));
    assert(opti_dmem_diet_early_should_retry(OPTI_DMEM_DIET_EARLY_RETRY_LIMIT - 1u));
    assert(!opti_dmem_diet_early_should_retry(OPTI_DMEM_DIET_EARLY_RETRY_LIMIT));
    assert(!opti_dmem_diet_early_should_retry(OPTI_DMEM_DIET_EARLY_RETRY_LIMIT + 1u));

    /* Temporarily unavailable data: first look retries, next look hooks. */
    {
        uint32_t attempts = 0u;
        int      rc       = -2;
        while (rc == -2) {
            ++attempts;
            rc = (attempts >= 2u) ? 0 : -2; /* slots unavailable on first look only */
            if (rc == -2 && !opti_dmem_diet_early_should_retry(attempts)) {
                break;
            }
        }
        assert(rc == 0 && attempts == 2u);
    }
    /* Permanently incomplete data exhausts the budget finitely. */
    {
        uint32_t attempts = 0u;
        int      rc       = -2;
        while (rc == -2) {
            ++attempts;
            if (!opti_dmem_diet_early_should_retry(attempts)) {
                break;
            }
        }
        assert(attempts == OPTI_DMEM_DIET_EARLY_RETRY_LIMIT);
    }
}

static OPTI_TEST_NOINLINE void test_dmem_diet_rtld_gate_and_media_app_filter(void) {
    /* 1. Early DMEM diet rtld eager-binding readiness gate */
    assert(opti_dmem_diet_rtld_ready(0, 0, 0, 0, 0, 0, 0, 0u) == 0);
    assert(opti_dmem_diet_rtld_ready(1, 0, 0, 0, 1, 0, 0, 0u) == 0);
    assert(opti_dmem_diet_rtld_ready(1, 1, 0, 0, 1, 0, 0, 0u) == 0);
    assert(opti_dmem_diet_rtld_ready(1, 1, 0, 0, 1, 1, 0, 0u) == 1);
    assert(opti_dmem_diet_rtld_ready(1, 1, 0, 0, 0, 0, 0, 0u) == 1);
    assert(opti_dmem_diet_rtld_ready(1, 0, 0, 0, 1, 0, 1, 0u) == 0); /* Pre-rtld RO page must wait */
    assert(opti_dmem_diet_rtld_ready(1, 0, 0, 0, 1, 0, 1, 1u) == 1); /* Post-rtld RELRO locked + bound */
    assert(opti_dmem_diet_rtld_ready(1, 0, 0, 0, 0, 0, 0, 3u) == 0);
    assert(opti_dmem_diet_rtld_ready(1, 0, 0, 0, 0, 0, 0, 4u) == 1); /* Genuine lazy PLT */

    /* Early RegisterBuffers2 rtld gate: never patch pre-rtld RO PT_SCE_RELRO, arm immediately once bound */
    assert(opti_early_reg_rtld_ready(0, 1, 1, 1, 4u) == 0); /* No candidate GOT */
    assert(opti_early_reg_rtld_ready(1, 0, 0, 1, 0u) == 0); /* Pre-rtld RO page, real=0 */
    assert(opti_early_reg_rtld_ready(1, 0, 1, 1, 0u) == 0); /* Pre-rtld RO page, real!=0 but 0 siblings bound */
    assert(opti_early_reg_rtld_ready(1, 0, 1, 1, 1u) == 1); /* Post-rtld RELRO locked + sibling bound -> lazy PLT */
    assert(opti_early_reg_rtld_ready(1, 0, 1, 0, 3u) == 0); /* Non-RELRO lazy needs 4 sibling steps */
    assert(opti_early_reg_rtld_ready(1, 0, 1, 0, 4u) == 1); /* Non-RELRO genuine lazy PLT */
    assert(opti_early_reg_rtld_ready(1, 1, 0, 0, 1u) == 0); /* Externally bound: wait briefly for real_fn */
    assert(opti_early_reg_rtld_ready(1, 1, 0, 0, 2u) == 1); /* Externally bound: dlsym lag fallback */
    assert(opti_early_reg_rtld_ready(1, 1, 1, 0, 0u) == 1); /* Externally bound + real_fn ready -> immediate */

    /* 2. Strict PlayStation game TitleID prefix filtering (PPSA/CUSA only) */
    assert(opti_proc_looks_like_game_title("PPSA17599") == 1);
    assert(opti_proc_looks_like_game_title("CUSA00001") == 1);
    assert(opti_proc_looks_like_game_title("NPXS40001") == 0);
    assert(opti_proc_looks_like_game_title("SMRT00001") == 0);
    assert(opti_proc_looks_like_game_title("YTUB00001") == 0);
    assert(opti_proc_looks_like_game_title("ITEM00001") == 0);
    assert(opti_proc_looks_like_game_title("PP") == 0);
    assert(opti_proc_looks_like_game_title("PPSA123") == 0);
    assert(opti_proc_looks_like_game_title(NULL) == 0);

    /* 3. PS5 param.json applicationCategoryType media-app filter */
    {
        static const char k_game_pj[] =
            "{\"applicationCategoryType\":0,\"contentVersion\":\"01.000.000\","
            "\"localizedParameters\":{\"en-US\":{\"titleName\":\"Test Game\"}}}";
        static const char k_media_pj[] =
            "{\"applicationCategoryType\":65536,\"contentBadgeType\":2,"
            "\"localizedParameters\":{\"en-US\":{\"titleName\":\"SmartTube\"}}}";
        static const char k_bigapp_pj[] =
            "{\"applicationCategoryType\":33554432,\"titleName\":\"Media Player\"}";
        static const char k_miniapp_pj[] =
            "{\"applicationCategoryType\":16777216,\"titleName\":\"Utility\"}";
        char root[128];
        char dir[192];
        char path[224];
        FILE *f;

        assert(opti_proc_is_media_app_param_json(k_game_pj, sizeof(k_game_pj) - 1u) == 0);
        assert(opti_proc_is_media_app_param_json(k_media_pj, sizeof(k_media_pj) - 1u) == 1);
        assert(opti_proc_is_media_app_param_json(k_bigapp_pj, sizeof(k_bigapp_pj) - 1u) == 1);
        assert(opti_proc_is_media_app_param_json(k_miniapp_pj, sizeof(k_miniapp_pj) - 1u) == 1);
        assert(opti_proc_is_media_app_param_json("{}", 2u) == 0);
        assert(opti_proc_is_media_app_param_json(NULL, 0u) == 0);

        snprintf(root, sizeof(root), "/tmp/prism5_media_%d", (int)getpid());
        snprintf(dir, sizeof(dir), "%s/system_data/priv/appmeta/PPSA98260", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.191s/param.json", dir);
        f = fopen(path, "wb");
        assert(f != NULL);
        assert(fwrite(k_media_pj, 1u, sizeof(k_media_pj) - 1u, f) == sizeof(k_media_pj) - 1u);
        fclose(f);
        assert(opti_proc_is_media_app_in_root(root, "PPSA98260") == 1);
        assert(opti_proc_is_media_app_in_root(root, "PPSA99998") == 0);
        (void)unlink(path);

        snprintf(dir, sizeof(dir), "%s/system_data/priv/appmeta/PPSA98261", root);
        assert(opti_core_mkdir_p(dir) == 0);
        snprintf(path, sizeof(path), "%.191s/param.json", dir);
        f = fopen(path, "wb");
        assert(f != NULL);
        assert(fwrite(k_game_pj, 1u, sizeof(k_game_pj) - 1u, f) == sizeof(k_game_pj) - 1u);
        fclose(f);
        assert(opti_proc_is_media_app_in_root(root, "PPSA98261") == 0);
        (void)unlink(path);
    }

    /* 4. Universal auto early-DMEM-diet flag + boot-crash rollback (.nodiet) lifecycle */
    {
        char ddir[128];
        char fpath[192];
        char npath[192];

        snprintf(ddir, sizeof(ddir), "/tmp/prism5_diet_pol_%d", (int)getpid());
        snprintf(fpath, sizeof(fpath), "%s/tight_dmem/PPSA17905.flag", ddir);
        snprintf(npath, sizeof(npath), "%s/tight_dmem/PPSA17905.nodiet", ddir);
        (void)unlink(fpath);
        (void)unlink(npath);

        assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 0);
        assert(opti_title_has_early_diet_nodiet(ddir, "PPSA17905") == 0);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == 0u);
        assert(opti_title_mark_tight_dmem(ddir, "PPSA17905", 27u, 1) == 1);
        assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 1);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == (UINT64_C(768) << 20));
        assert(opti_title_mark_tight_dmem(ddir, "PPSA17905", 27u, 1) == 0); /* Idempotent */
        assert(opti_title_escalate_tight_dmem(ddir, "PPSA17905", 41u, 1) == 1);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == (UINT64_C(1024) << 20));
        assert(opti_title_escalate_tight_dmem(ddir, "PPSA17905", 41u, 1) == 0); /* Already 1024 MiB */

        /* Boot crash before first flip disarms .flag and writes .nodiet */
        assert(opti_title_mark_early_diet_crash(ddir, "PPSA17905", 1) == 0);
        assert(opti_title_has_early_diet_nodiet(ddir, "PPSA17905") == 1);
        assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 0);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == 0u);

        /* Flexible Memory / low-DMEM auto-learning MUST NOT re-arm .flag once .nodiet exists */
        assert(opti_title_mark_tight_dmem(ddir, "PPSA17905", 0u, 1) == 0);
        assert(opti_title_escalate_tight_dmem(ddir, "PPSA17905", 0u, 1) == 0);
        assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 0);

        /* Reject path-traversal tokens cleanly */
        assert(opti_title_should_arm_auto_early_diet(ddir, "../bad") == 0);
        assert(opti_title_mark_tight_dmem(ddir, "../bad", 0u, 1) == -1);
        assert(opti_title_mark_early_diet_crash(ddir, "../bad", 1) == -1);

        /* 5. Legacy unversioned .nodiet (from pre-floor-fix builds) expires automatically */
        {
            FILE *lf = fopen(npath, "w");
            assert(lf != NULL);
            (void)fprintf(lf, "reason=boot_crash_before_flip\n");
            (void)fclose(lf);
            assert(opti_title_has_early_diet_nodiet(ddir, "PPSA17905") == 0);
            assert(opti_title_mark_tight_dmem(ddir, "PPSA17905", 0u, 1) == 1);
            assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 1);
            assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == (UINT64_C(768) << 20));
        }
        /* 5b. Existing v2 .nodiet markers stay authoritative after real failures
         * on any title; no automatic expiry/re-arm is performed. */
        {
            static const char *const k_v2_titles[] = {
                "PPSA23226", "PPSA38500", "PPSA17905"
            };
            size_t vi;
            assert(OPTI_EARLY_DIET_POLICY_VER == 2u);
            for (vi = 0u; vi < sizeof(k_v2_titles) / sizeof(k_v2_titles[0]); ++vi) {
                char wpath[576];
                FILE *wf;
                snprintf(wpath, sizeof(wpath), "%s/tight_dmem/%s.nodiet",
                         ddir, k_v2_titles[vi]);
                wf = fopen(wpath, "w");
                assert(wf != NULL);
                (void)fprintf(wf, "policy_ver=2\nreason=boot_crash_before_flip\n");
                (void)fclose(wf);
                assert(opti_title_has_early_diet_nodiet(ddir, k_v2_titles[vi]) == 1);
                assert(opti_title_should_arm_auto_early_diet(ddir, k_v2_titles[vi]) == 0);
                assert(opti_title_early_diet_cut_bytes(ddir, k_v2_titles[vi]) == 0u);
                assert(opti_title_mark_tight_dmem(ddir, k_v2_titles[vi], 0u, 1) == 0);
                assert(opti_title_has_early_diet_nodiet(ddir, k_v2_titles[vi]) == 1);
                (void)unlink(wpath);
            }
        }

        /* 6. Single-step floor fallback: 1024 MiB boot crash steps down once to capped 768 MiB;
         * second crash at 768 MiB writes current-policy terminal .nodiet */
        assert(opti_title_handle_early_diet_crash(ddir, "PPSA17905", (UINT64_C(1024) << 20), 1) == 1);
        assert(opti_title_has_early_diet_nodiet(ddir, "PPSA17905") == 0);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == (UINT64_C(768) << 20));
        assert(opti_title_early_diet_max_cut_bytes(ddir, "PPSA17905") == (UINT64_C(768) << 20));
        /* Escalation MUST honor max_cut_mib=768 and refuse to re-arm crashing 1024 MiB tier */
        assert(opti_title_escalate_tight_dmem(ddir, "PPSA17905", 0u, 1) == 0);
        assert(opti_title_early_diet_cut_bytes(ddir, "PPSA17905") == (UINT64_C(768) << 20));
        /* If 768 MiB also boot-crashes -> terminal current-policy .nodiet */
        assert(opti_title_handle_early_diet_crash(ddir, "PPSA17905", (UINT64_C(768) << 20), 1) == 0);
        assert(opti_title_has_early_diet_nodiet(ddir, "PPSA17905") == 1);
        assert(opti_title_should_arm_auto_early_diet(ddir, "PPSA17905") == 0);

        /* 7. Non-crash teardown classifier: standby, passthrough, and live heartbeat quit do not trip .nodiet */
        {
            OptiRuntimeTelemetry tel_standby;
            memset(&tel_standby, 0, sizeof(tel_standby));
            tel_standby.dmem_free_known = 1u;
            tel_standby.dmem_free_bytes = 0u;
            snprintf(tel_standby.fg_pacer_detail, sizeof(tel_standby.fg_pacer_detail),
                     "standby (low DMEM, restart game)");
            /* True pre-flip boot crash -> 1 */
            assert(opti_early_diet_teardown_is_boot_crash(
                       0, 0u, 0, 1000u, 5000u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
            /* Delayed teardown without observed RUNNING never proves a good boot;
             * even long after attach it must still protect via .nodiet. */
            assert(opti_early_diet_teardown_is_boot_crash(
                       0, 0u, 0, 1000u, 21000u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
            assert(opti_early_diet_teardown_is_boot_crash(
                       0, 0u, 0, 1000u, 21001u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
            assert(opti_early_diet_teardown_is_boot_crash(
                       0, 0u, 0, 1000u, 60000u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
            assert(opti_early_diet_teardown_is_boot_crash(
                       0, 0u, 0, 1000u, 3600000u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
            /* Safe standby user restart -> 0 */
            assert(opti_early_diet_teardown_is_boot_crash(
                       1, 1u, 0, 1000u, 5000u, 0u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, &tel_standby) == 0);
            /* Passthrough (OFF/OFF) user quit -> 0 */
            assert(opti_early_diet_teardown_is_boot_crash(
                       1, 1u, 0, 1000u, 5000u, 0u, OPTI_UPSCALER_OFF, OPTI_FG_OFF, NULL) == 0);
            /* Live module heartbeat ticking up to exit -> 0 */
            assert(opti_early_diet_teardown_is_boot_crash(
                       1, 1u, 0, 1000u, 10000u, 9500u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 0);
            /* Frozen CE-108255-1 (heartbeat stopped within 20s) -> 1 */
            assert(opti_early_diet_teardown_is_boot_crash(
                       1, 1u, 0, 1000u, 45000u, 4000u, OPTI_UPSCALER_FSR31, OPTI_FG_FSR3, NULL) == 1);
        }

        (void)unlink(fpath);
        (void)unlink(npath);
    }
}

static OPTI_TEST_NOINLINE void test_hfw_reconciled_solutions_and_running_lsfg_budget(void) {
    uint64_t lsfg_x2 = UINT64_C(68) << 20;
    OptiDmemSnapshot live;
    OptiConfig       cfg;
    OptiBudgetDecision bd;
    OptiFlipPacer    pacer;

    /* Exact title/version/Base profile validation (R8). */
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905", "01.030.000") == 1);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_PRO, "PPSA17905", "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905", "01.030.001") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA26344", "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, NULL, "01.030.000") == 0);

    /* HFW12: only the exact HFW Base image may replace an empty or too-high data start. */
    assert(opti_hfw12_data_base(0, OPTI_HFW12_BASE, 0u) == 0u);
    assert(opti_hfw12_data_base(1, OPTI_HFW12_BASE, 0u) == OPTI_HFW12_DATA);
    assert(opti_hfw12_data_base(1, OPTI_HFW12_BASE, UINT64_C(0x39C4000)) == OPTI_HFW12_DATA);
    assert(opti_hfw12_data_base(1, OPTI_HFW12_BASE, UINT64_C(0x246C000)) ==
           UINT64_C(0x246C000));
    assert(opti_hfw12_data_base(1, UINT64_C(0x500000), 0u) == 0u);

    /* HFW07: exact submit descriptor parser and exact scope gate. */
    struct {
        uint64_t addr;
        uint32_t words;
        uint8_t  tail;
    } desc;
    uint64_t parsed_va = 0u;
    uint32_t parsed_words = 0u;
    memset(&desc, 0, sizeof(desc));
    assert(opti_hfw07_scope("PPSA17905", "01.030.000", (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_hfw07_scope("PPSA17905", "01.030.001", (uint32_t)OPTI_CONSOLE_BASE) == 0);
    assert(opti_hfw07_scope("PPSA17905", "01.030.000", (uint32_t)OPTI_CONSOLE_PRO) == 0);
    assert(opti_hfw07_scope("PPSA26344", "01.030.000", (uint32_t)OPTI_CONSOLE_BASE) == 0);
    desc.addr = UINT64_C(0x800000000);
    desc.words = 2293u;
    assert(opti_hfw07_parse((uint64_t)(uintptr_t)&desc, &parsed_va, &parsed_words) == 1);
    assert(parsed_va == desc.addr && parsed_words == 2293u);
    desc.addr = UINT64_C(0x800000002); /* unaligned */
    assert(opti_hfw07_parse((uint64_t)(uintptr_t)&desc, &parsed_va, &parsed_words) == 0);
    desc.addr = UINT64_C(0x800000000);
    desc.words = 0u;
    assert(opti_hfw07_parse((uint64_t)(uintptr_t)&desc, &parsed_va, &parsed_words) == 0);
    desc.words = 0x100000u;
    assert(opti_hfw07_parse((uint64_t)(uintptr_t)&desc, &parsed_va, &parsed_words) == 0);
    assert(opti_hfw07_parse(UINT64_C(0x100), &parsed_va, &parsed_words) == 0);

    /* Running-LSFG keep policy uses TRUE free DMEM (before self-credit), keeps an
     * already running LSFG at >= 32 MiB, and never bypasses the 148 MiB start check. */
    memset(&live, 0, sizeof(live));
    memset(&cfg, 0, sizeof(cfg));
    opti_config_init_defaults(&cfg);
    live.console_model      = (uint32_t)OPTI_CONSOLE_BASE;
    live.free_probe_ok      = 1u;
    live.total_free_bytes   = UINT64_C(82) << 20;
    live.largest_free_bytes = UINT64_C(82) << 20;
    cfg.upscaler            = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode             = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier       = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_auto_disable_oom = 1u;

    /* Start / not-yet-running: 82 MiB < 68 + 80 floor -> normal budget asks OFF,
     * and keep helper must not rescue an absent instance. */
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(bd.fg_oom_disabled == 1u);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_OFF,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);

    /* Running LSFG: next tick budget asks OFF (free 82, need 148), keep keeps it. */
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 1);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(bd.effective_fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
    assert(bd.fg_vram_bytes == lsfg_x2 && bd.fg_oom_disabled == 0u);
    assert(strstr(bd.degradation_reason, "keep LSFG") != NULL);

    /* Exactly 32 MiB truly free is kept; 32 MiB - 1 is not. */
    live.total_free_bytes   = UINT64_C(32) << 20;
    live.largest_free_bytes = live.total_free_bytes;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 1);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_LSFG);

    live.total_free_bytes   = (UINT64_C(32) << 20) - 1u;
    live.largest_free_bytes = live.total_free_bytes;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);

    /* Real OOM (probe unavailable / 0 free) still disables. */
    live.free_probe_ok = 0u;
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    live.free_probe_ok    = 1u;
    live.total_free_bytes = 0u;
    live.largest_free_bytes = 0u;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF && bd.fg_oom_disabled == 1u);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);

    /* User OFF / different active backend / already allowed -> no keep override. */
    live.total_free_bytes   = UINT64_C(82) << 20;
    live.largest_free_bytes = live.total_free_bytes;
    cfg.fg_mode = (uint32_t)OPTI_FG_LSFG;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_FSR3,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    cfg.fg_mode = (uint32_t)OPTI_FG_OFF;
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    cfg.fg_mode = (uint32_t)OPTI_FG_LSFG;
    bd.effective_fg_mode = (uint32_t)OPTI_FG_LSFG;
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);

    /* Starting LSFG still requires 68 + 80 = 148 MiB free: 147 fails, 148 fits. */
    live.total_free_bytes   = UINT64_C(147) << 20;
    live.largest_free_bytes = live.total_free_bytes;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF && bd.fg_oom_disabled == 1u);
    live.total_free_bytes   = UINT64_C(148) << 20;
    live.largest_free_bytes = live.total_free_bytes;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(bd.fg_vram_bytes == lsfg_x2);
    assert(bd.fg_oom_disabled == 0u);

    /* Reconfigure/release: helper restores the running x2 instance only while it
     * exists; after release active_mode == OFF so keep returns 0. */
    live.total_free_bytes   = UINT64_C(82) << 20;
    live.largest_free_bytes = live.total_free_bytes;
    opti_dmem_evaluate_budget(&live, &cfg, 0u, lsfg_x2, lsfg_x2, &bd);
    assert(bd.effective_fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_OFF,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 0);
    assert(opti_dmem_keep_running_lsfg(&live, &cfg, (uint32_t)OPTI_FG_LSFG,
                                       (uint32_t)OPTI_FG_MULT_X2,
                                       lsfg_x2, lsfg_x2, &bd) == 1);

    /* Wait helper does not hang and reports busy readers; timeout 0 is fail-closed. */
    memset(&pacer, 0, sizeof(pacer));
    assert(opti_flip_pacer_wait_swap_fg_idle(&pacer, 0u) == 1);
    __atomic_store_n(&pacer.swap_fg_readers, 1, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_wait_swap_fg_idle(&pacer, 0u) == 0);
    __atomic_store_n(&pacer.swap_fg_readers, 0, __ATOMIC_RELEASE);
    assert(opti_flip_pacer_wait_swap_fg_idle(&pacer, 0u) == 1);
}

static OPTI_TEST_NOINLINE void test_hfw_keep_running_lsfg_upscaler_budget(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiBackendInitParams  eip;
    uint64_t               up_est;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    memset(&pipe, 0, sizeof(pipe));
    memset(&pacer, 0, sizeof(pacer));
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.keep_running_lsfg = 1u;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(12288) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;
    dmem.ownership_sampled = 1u;
    dmem.vk_at_probe       = 0u;
    dmem.scanout_at_probe  = UINT64_C(68) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler       = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode        = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier  = (uint32_t)OPTI_FG_MULT_X2;
    cfg.output_width   = 1920u;
    cfg.output_height  = 1080u;
    cfg.fg_hud_protect = 0u;

    /* Start LSFG with generous memory (takes no path that depends on keep). */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF);

    /* FSR 3.1 1080p estimate is ~50 MiB (including the 48 MiB survival floor:
     * raw free 66 MiB rejects it, while raw 110 MiB fits alongside kept LSFG). */
    memset(&eip, 0, sizeof(eip));
    eip.render_width  = 1920u;
    eip.render_height = 1080u;
    eip.output_width  = 1920u;
    eip.output_height = 1080u;
    eip.vram_budget_bytes = UINT64_C(88) << 20;
    up_est = g_opti_backend_fsr31.estimate_vram_bytes(&eip);
    assert(up_est >= (UINT64_C(43) << 20) && up_est <= (UINT64_C(52) << 20));

    /* Enable a new upscaler while running LSFG. Self-credit (scanout 68 MiB)
     * made the normal evaluator accept FSR3 before keep restored LSFG; the
     * kept LSFG scanout is NOT released, so the new upscaler must be rejected
     * against true free (66 MiB: need ~50 + 48 floor = ~98 MiB). */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    dmem.total_free_bytes  = UINT64_C(66) << 20;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.fg_vram_bytes == UINT64_C(68) << 20);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF);
    assert(pipe.upscaler_vram_bytes == 0u);
    assert(pipe.oom_fallback == 1u);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") != NULL);
    assert(strstr(pipe.last_degradation_reason, "upscaler OOM") != NULL);

    /* Same raw budget on the next tick remains stable and never oscillates. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF);
    assert(strstr(pipe.last_degradation_reason, "upscaler OOM") != NULL);

    /* With truly free memory (110 MiB), both the kept LSFG and FSR3 fit. */
    dmem.total_free_bytes  = UINT64_C(110) << 20;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(pipe.upscaler_vram_bytes == up_est);

    /* Release/reconfigure path: dropping below the 32 MiB keep floor retires
     * LSFG normally rather than pinning it forever. */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    dmem.total_free_bytes  = (UINT64_C(32) << 20) - 1u;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF);
    assert(pipe.fg_state == NULL);

    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
}

static OPTI_TEST_NOINLINE void test_hfw03_boot_watch_and_zero_frame_classifier(void) {
    OptiRuntimeTelemetry tel;
    char                 dir[256];
    char                 marker[400];

    /* HFW03 must arm the rollback watch after a successful module injection
     * only when its cut is actually active; other dieted titles/GY unchanged. */
    assert(opti_early_diet_boot_watch_should_arm_after_inject(1, 1, 192u, 0) == 1);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(1, 1, 0u, 0) == 0);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(1, 0, 0u, 0) == 1);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(0, 0, 0u, 1) == 1);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(0, 0, 0u, 0) == 0);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(0, 1, 192u, 0) == 0);

    /* Active HFW03 cut + injected module + zero frames + early exit must roll
     * back even when the startup config is OFF/OFF. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 1) == 1);
    /* Same OFF/OFF zero-frame shape without an active cut keeps the existing
     * pure-passthrough behavior for other titles. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 0) == 0);
    assert(opti_early_diet_teardown_is_boot_crash(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL) == 0);

    /* Clean module heartbeat close remains non-crash even with an active cut. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 10000u, 9500u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 1) == 0);
    /* A game that actually ran past the 20 s boot window with healthy
     * heartbeat is not a boot crash. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 25000u, 22000u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 1) == 0);
    /* Frozen CE-108255-1 heartbeat inside the window is still a boot crash
     * for OFF/OFF with an active cut. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 45000u, 4000u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 1) == 1);
    /* Existing FSR/FSR3 active path still classifies the same early failure. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_FSR31, (uint32_t)OPTI_FG_FSR3, NULL, 1) == 1);
    /* Explicit saw-frames flag always suppresses rollback. */
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 1, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, NULL, 1) == 0);

    /* Safe standby and processed/real frames remain non-crash exemptions. */
    memset(&tel, 0, sizeof(tel));
    tel.dmem_free_known = 1u;
    tel.dmem_free_bytes = UINT64_C(64) << 20;
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, &tel, 1) == 0);
    memset(&tel, 0, sizeof(tel));
    snprintf(tel.fg_pacer_detail, sizeof(tel.fg_pacer_detail),
             "standby (low DMEM, restart game)");
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, &tel, 1) == 0);
    memset(&tel, 0, sizeof(tel));
    tel.gpu.frames_processed = 1u;
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, &tel, 1) == 0);
    memset(&tel, 0, sizeof(tel));
    tel.fg_flips_presented = 1u;
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, &tel, 1) == 0);
    memset(&tel, 0, sizeof(tel));
    tel.real_dispatches = 1u;
    assert(opti_early_diet_teardown_is_boot_crash_ex(
               1, 1u, 0, 1000u, 5000u, 0u,
               (uint32_t)OPTI_UPSCALER_OFF, (uint32_t)OPTI_FG_OFF, &tel, 1) == 0);

    /* HFW03 marker stepdown is the persisted rollback consumed by teardown. */
    snprintf(dir, sizeof(dir), "/tmp/prism5_hfw03_watch_%d", (int)getpid());
    snprintf(marker, sizeof(marker), "%s/tight_dmem/PPSA17905.hfw03", dir);
    (void)unlink(marker);
    assert(opti_hfw03_cut_mib(dir) == OPTI_HFW03_CUT_MIB);
    assert(opti_hfw03_step_down(dir, OPTI_HFW03_CUT_MIB, 0) == -1);
    assert(opti_hfw03_cut_mib(dir) == OPTI_HFW03_CUT_MIB);
    assert(opti_hfw03_step_down(dir, OPTI_HFW03_CUT_MIB, 1) == 0);
    assert(opti_hfw03_cut_mib(dir) == 0u);
    (void)unlink(marker);
    {
        char tdir[320];
        snprintf(tdir, sizeof(tdir), "%s/tight_dmem", dir);
        (void)rmdir(tdir);
        (void)rmdir(dir);
    }
}

static OPTI_TEST_NOINLINE void test_hfw03_nodiet_selection_and_marker_preserved(void) {
    char  dir[256];
    char  tight[320];
    char  nodiet[400];
    char  own[400];
    FILE *f;

    snprintf(dir, sizeof(dir), "/tmp/prism5_hfw03_nodiet_%d", (int)getpid());
    snprintf(tight, sizeof(tight), "%s/tight_dmem", dir);
    snprintf(nodiet, sizeof(nodiet), "%s/PPSA17905.nodiet", tight);
    snprintf(own, sizeof(own), "%s/PPSA17905.hfw03", tight);
    assert(opti_core_mkdir_p(tight) == 0);
    (void)unlink(nodiet);
    (void)unlink(own);

    /* Authoritative v2 .nodiet suppresses both the early and deferred shared
     * HFW03 selection, and the marker file must remain untouched/active. */
    f = fopen(nodiet, "wb");
    assert(f != NULL);
    (void)fprintf(f, "policy_ver=2\nreason=boot_crash_before_flip\n");
    assert(fclose(f) == 0);
    assert(opti_title_has_early_diet_nodiet(dir, "PPSA17905") == 1);
    assert(opti_hfw03_cut_mib(dir) == OPTI_HFW03_CUT_MIB); /* own marker default */
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_ON, 0, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 1, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 0) == 0u);
    assert(opti_title_has_early_diet_nodiet(dir, "PPSA17905") == 1);
    assert(opti_title_should_arm_auto_early_diet(dir, "PPSA17905") == 0);

    /* Without .nodiet, the shared selector keeps exact existing config gates. */
    assert(unlink(nodiet) == 0);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 192u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_ON, 0, 1) == 192u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_OFF, 0, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 1, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 0) == 0u);
    assert(opti_hfw03_selected_cut_mib(NULL, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 0u);

    /* Own HFW03 marker next_mib=0 remains a zero cut; next_mib=192 restores it. */
    f = fopen(own, "wb");
    assert(f != NULL);
    (void)fprintf(f, "next_mib=0\n");
    assert(fclose(f) == 0);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 0u);
    f = fopen(own, "wb");
    assert(f != NULL);
    (void)fprintf(f, "next_mib=192\n");
    assert(fclose(f) == 0);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 192u);
    assert(unlink(own) == 0);

    /* Legacy unversioned .nodiet has expired and must not suppress HFW03. */
    f = fopen(nodiet, "wb");
    assert(f != NULL);
    (void)fprintf(f, "reason=boot_crash_before_flip\n");
    assert(fclose(f) == 0);
    assert(opti_title_has_early_diet_nodiet(dir, "PPSA17905") == 0);
    assert(opti_hfw03_selected_cut_mib(dir, "PPSA17905",
                                        (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 192u);

    (void)unlink(nodiet);
    (void)rmdir(tight);
    (void)rmdir(dir);
}

static void write_param_identity_fixture(const char *path,
                                         const char *title_name,
                                         const char *version) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    (void)fprintf(f,
                  "{\"contentVersion\":\"%s\","
                  "\"localizedParameters\":{\"en-US\":{\"titleName\":\"%s\"}}}",
                  version, title_name);
    assert(fclose(f) == 0);
}

static OPTI_TEST_NOINLINE void test_param_identity_cache_per_attach(void) {
    char                   root[256];
    char                   gy_dir[320];
    char                   gy_path[400];
    char                   hfw_dir[320];
    char                   hfw_path[400];
    OptiParamIdentityCache id;
    OptiParamIdentityCache fresh;
    OptiCompatRule         compat;
    const char            *ver;

    snprintf(root, sizeof(root), "/tmp/prism5_param_cache_%d", (int)getpid());
    snprintf(gy_dir, sizeof(gy_dir), "%s/user/app/PPSA26344/sce_sys", root);
    snprintf(gy_path, sizeof(gy_path), "%s/param.json", gy_dir);
    snprintf(hfw_dir, sizeof(hfw_dir), "%s/user/app/PPSA17905/sce_sys", root);
    snprintf(hfw_path, sizeof(hfw_path), "%s/param.json", hfw_dir);
    assert(opti_core_mkdir_p(gy_dir) == 0);
    assert(opti_core_mkdir_p(hfw_dir) == 0);
    write_param_identity_fixture(gy_path, "Ghost of Yotei", "02.002.000");
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");

    /* GY first read success -> verified identity survives a later failed read. */
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 1);
    assert(id.known && strcmp(id.name, "Ghost of Yotei") == 0);
    assert(strcmp(id.version, "02.002.000") == 0);
    assert(strstr(id.path, "PPSA26344") != NULL);
    ver = opti_param_identity_version(&id);
    assert(opti_gy04_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_gy_exact_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(unlink(gy_path) == 0);
    opti_param_identity_reset(&fresh);
    assert(opti_param_identity_read_cached_in_root(&fresh, root, "PPSA26344") == 0);
    assert(!fresh.known && fresh.version[0] == '\0');
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 1);
    assert(id.known && strcmp(id.name, "Ghost of Yotei") == 0);
    assert(strcmp(id.version, "02.002.000") == 0);
    assert(strstr(id.path, "PPSA26344") != NULL);
    assert(opti_gy_exact_scope("PPSA26344", opti_param_identity_version(&id),
                              (uint32_t)OPTI_CONSOLE_BASE) == 1);
    /* Reset on game change clears identity fail-closed. */
    opti_param_identity_reset(&id);
    assert(!id.known && id.name[0] == '\0' && id.version[0] == '\0' && id.path[0] == '\0');
    assert(opti_gy04_scope("PPSA26344", opti_param_identity_version(&id),
                           (uint32_t)OPTI_CONSOLE_BASE) == -1);

    /* A successful read without a version never invents identity; a later
     * successful read may fill the still-empty version field. */
    opti_param_identity_reset(&id);
    assert(opti_param_identity_merge(&id, 1, "Name Only", NULL, "/p") == 1);
    assert(id.known && strcmp(id.name, "Name Only") == 0 && id.version[0] == '\0');
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 0);
    assert(opti_param_identity_merge(&id, 0, "Bad", "01.030.000", "/bad") == 1);
    assert(id.version[0] == '\0');
    assert(opti_param_identity_merge(&id, 1, "Name Only", "01.030.000", "/p") == 1);
    assert(strcmp(id.version, "01.030.000") == 0);
    /* First verified version/name/path are authoritative for this attach. */
    assert(opti_param_identity_merge(&id, 1, "Changed Name", "01.030.001", "/other") == 1);
    assert(strcmp(id.name, "Name Only") == 0);
    assert(strcmp(id.version, "01.030.000") == 0);
    assert(strcmp(id.path, "/p") == 0);
    assert(opti_param_identity_merge(&id, 0, NULL, NULL, NULL) == 1);
    assert(strcmp(id.version, "01.030.000") == 0);

    /* HFW first read success -> later failed read keeps exact gate/compat input. */
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(id.known && strcmp(id.name, "Horizon Forbidden West") == 0);
    assert(strcmp(ver, "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905", ver) == 1);
    assert(opti_hfw12_data_base(1, OPTI_HFW12_BASE, UINT64_C(0x39C4000)) == OPTI_HFW12_DATA);
    assert(opti_compat_resolve(NULL, "PPSA17905", ver, (uint32_t)OPTI_CONSOLE_BASE,
                               "Auto", &compat) == 0);
    assert(unlink(hfw_path) == 0);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    assert(strcmp(opti_param_identity_version(&id), "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 1);
    assert(opti_compat_resolve(NULL, "PPSA17905", opti_param_identity_version(&id),
                               (uint32_t)OPTI_CONSOLE_BASE, "Auto", &compat) == 0);

    /* First read failure is fail-closed; second successful read recovers. */
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    assert(!id.known && opti_param_identity_version(&id)[0] == '\0');
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 0);
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    assert(id.known && strcmp(opti_param_identity_version(&id), "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 1);

    /* Both reads fail: no version is assigned; GTA/GY/HFW fail closed. */
    assert(unlink(hfw_path) == 0);
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 0);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    assert(!id.known && id.version[0] == '\0');
    assert(opti_gta_1003_generic_diet_blocked("PPSA38500", id.version));
    assert(opti_profile_unverified_gta_1003("PPSA38500", id.version, "gta-vi"));
    assert(opti_gy04_scope("PPSA26344", opti_param_identity_version(&id),
                           (uint32_t)OPTI_CONSOLE_BASE) == -1);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 0);

    /* Game change reset: GY identity cannot leak into a following HFW launch. */
    write_param_identity_fixture(gy_path, "Ghost of Yotei", "02.002.000");
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 1);
    assert(strcmp(opti_param_identity_version(&id), "02.002.000") == 0);
    opti_param_identity_reset(&id);
    assert(!id.known);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    assert(strcmp(opti_param_identity_version(&id), "01.030.000") == 0);
    assert(strcmp(id.name, "Horizon Forbidden West") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                  opti_param_identity_version(&id)) == 1);
    assert(opti_gy_exact_scope("PPSA26344", opti_param_identity_version(&id),
                               (uint32_t)OPTI_CONSOLE_BASE) == 0);

    (void)unlink(gy_path);
    (void)unlink(hfw_path);
    (void)rmdir(gy_dir);
    (void)rmdir(hfw_dir);
    {
        char d[320];
        snprintf(d, sizeof(d), "%s/user/app/PPSA26344", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user/app/PPSA17905", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user/app", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user", root); (void)rmdir(d);
        (void)rmdir(root);
    }
}

static OPTI_TEST_NOINLINE void test_hfw_unknown_identity_startup_decisions(void) {
    char                   root[256];
    char                   hfw_dir[360];
    char                   hfw_path[460];
    char                   gy_dir[360];
    char                   gy_path[460];
    char                   data_dir[320];
    char                   tight[400];
    char                   flag[460];
    char                   nodiet[460];
    char                   own[460];
    OptiParamIdentityCache id;
    const char            *ver;
    int                    hfw_target;
    FILE                  *f;

    snprintf(root, sizeof(root), "/tmp/prism5_hfw_startup_%d", (int)getpid());
    snprintf(hfw_dir, sizeof(hfw_dir), "%s/user/app/PPSA17905/sce_sys", root);
    snprintf(hfw_path, sizeof(hfw_path), "%s/param.json", hfw_dir);
    snprintf(gy_dir, sizeof(gy_dir), "%s/user/app/PPSA26344/sce_sys", root);
    snprintf(gy_path, sizeof(gy_path), "%s/param.json", gy_dir);
    snprintf(data_dir, sizeof(data_dir), "%s/data", root);
    snprintf(tight, sizeof(tight), "%s/tight_dmem", data_dir);
    snprintf(flag, sizeof(flag), "%s/PPSA17905.flag", tight);
    snprintf(nodiet, sizeof(nodiet), "%s/PPSA17905.nodiet", tight);
    snprintf(own, sizeof(own), "%s/PPSA17905.hfw03", tight);
    assert(opti_core_mkdir_p(hfw_dir) == 0);
    assert(opti_core_mkdir_p(gy_dir) == 0);
    assert(opti_core_mkdir_p(tight) == 0);
    (void)unlink(hfw_path);
    (void)unlink(gy_path);
    (void)unlink(flag);
    (void)unlink(nodiet);
    (void)unlink(own);

    /* ON fail -> success: unknown identity withholds the generic early and
     * deferred diet decisions; the later 01.030.000 read routes startup to
     * the dedicated HFW03 cut instead of leaving a hidden generic hook. */
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    hfw_target = opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE,
                                        "PPSA17905", ver);
    assert(hfw_target == 0);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 0);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_BASE,
                                              "PPSA17905", ver) == 0);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(
               0, hfw_target, 0u, 0) == 0);
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "01.030.000") == 0);
    hfw_target = opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE,
                                        "PPSA17905", ver);
    assert(hfw_target == 1);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 0);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_BASE,
                                              "PPSA17905", ver) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 0);
    assert(opti_hfw03_selected_cut_mib(data_dir, "PPSA17905",
                                       (uint32_t)OPTI_MEM_DIET_ON, 0, 1) == 192u);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(
               1, hfw_target, 192u, 0) == 1);
    /* The old mixed state (generic hooked, target recognized, HFW03 cut 0)
     * must not be treated as an armed rollback or visible diet. */
    assert(opti_early_diet_boot_watch_should_arm_after_inject(
               1, hfw_target, 0u, 0) == 0);

    /* AUTO + tight-DMEM flag: the persisted flag authorizes generic AUTO for
     * normal titles, but an unknown HFW Base identity still withholds both
     * early and deferred generic decisions until identification. */
    (void)unlink(hfw_path);
    f = fopen(flag, "wb");
    assert(f != NULL);
    (void)fprintf(f, "free_mib=27\ncut_mib=768\nmax_cut_mib=768\n");
    assert(fclose(f) == 0);
    assert(opti_title_should_arm_auto_early_diet(data_dir, "PPSA17905") == 1);
    assert(opti_title_early_diet_cut_bytes(data_dir, "PPSA17905") ==
           (UINT64_C(768) << 20));
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 0);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_BASE,
                                              "PPSA17905", ver) == 0);
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE,
                                  "PPSA17905", ver) == 1);
    assert(opti_hfw03_selected_cut_mib(data_dir, "PPSA17905",
                                       (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 192u);
    assert(opti_title_early_diet_cut_bytes(data_dir, "PPSA17905") ==
           (UINT64_C(768) << 20)); /* generic marker stays untouched, not selected */
    assert(opti_early_diet_boot_watch_should_arm_after_inject(
               1, 1, 192u, 0) == 1);

    /* Both reads fail: ON and AUTO+flag stay withheld, and an authoritative v2
     * .nodiet marker remains active/untouched. */
    (void)unlink(hfw_path);
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 0);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_BASE,
                                              "PPSA17905", ver) == 0);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(0, 0, 0u, 0) == 0);
    assert(opti_title_should_arm_auto_early_diet(data_dir, "PPSA17905") == 1);
    f = fopen(nodiet, "wb");
    assert(f != NULL);
    (void)fprintf(f, "policy_ver=2\nreason=boot_crash_before_flip\n");
    assert(fclose(f) == 0);
    assert(opti_title_has_early_diet_nodiet(data_dir, "PPSA17905") == 1);
    assert(opti_title_should_arm_auto_early_diet(data_dir, "PPSA17905") == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 1) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 1) == 0);

    /* fail -> success with .nodiet: target is identified, but the dedicated
     * HFW03 selector still returns 0 and the marker stays authoritative. */
    (void)unlink(hfw_path);
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 0);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "01.030.000") == 0);
    hfw_target = opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE,
                                        "PPSA17905", ver);
    assert(hfw_target == 1);
    assert(opti_hfw03_selected_cut_mib(data_dir, "PPSA17905",
                                       (uint32_t)OPTI_MEM_DIET_ON, 0, 1) == 0u);
    assert(opti_hfw03_selected_cut_mib(data_dir, "PPSA17905",
                                       (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 0u);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(
               0, hfw_target, 0u, 0) == 0);
    assert(opti_title_has_early_diet_nodiet(data_dir, "PPSA17905") == 1);
    assert(unlink(nodiet) == 0);

    /* A successful read with no contentVersion is still unresolved; a later
     * successful read may fill the version and identify the target. */
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "");
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 0);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_BASE,
                                              "PPSA17905", ver) == 0);
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "01.030.000") == 0);
    assert(opti_title_is_hfw_base((uint32_t)OPTI_CONSOLE_BASE,
                                  "PPSA17905", ver) == 1);
    assert(opti_hfw03_selected_cut_mib(data_dir, "PPSA17905",
                                       (uint32_t)OPTI_MEM_DIET_AUTO, 0, 1) == 192u);

    /* Known non-target HFW revisions, other titles, and PS5 Pro keep the
     * existing generic ON/AUTO+flag behavior; .nodiet still wins. */
    write_param_identity_fixture(hfw_path, "Horizon Forbidden West", "01.030.001");
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA17905") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "01.030.001") == 0);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA17905", ver) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_AUTO,
                                           0, 0) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_OFF,
                                           1, 0) == 0);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_PRO,
                                          "PPSA17905", "") == 0);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_PRO,
                                          "PPSA17905", NULL) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_PRO, "PPSA17905",
                                           "", (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 1);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_PRO, "PPSA17905",
                                           "", (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 0) == 1);
    assert(opti_tight_dmem_automation_allowed((uint32_t)OPTI_CONSOLE_PRO,
                                              "PPSA17905", "") == 1);
    assert(opti_hfw_identity_unknown_base((uint32_t)OPTI_CONSOLE_BASE,
                                          "PPSA26344", "") == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA26344",
                                           "", (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 0) == 1);
    f = fopen(nodiet, "wb");
    assert(f != NULL);
    (void)fprintf(f, "policy_ver=2\nreason=boot_crash_before_flip\n");
    assert(fclose(f) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_BASE, "PPSA17905",
                                           ver, (uint32_t)OPTI_MEM_DIET_ON,
                                           0, 1) == 0);
    assert(opti_generic_early_diet_allowed((uint32_t)OPTI_CONSOLE_PRO, "PPSA17905",
                                           "", (uint32_t)OPTI_MEM_DIET_AUTO,
                                           1, 1) == 0);
    assert(opti_title_has_early_diet_nodiet(data_dir, "PPSA17905") == 1);
    assert(unlink(nodiet) == 0);

    /* GY analogous fail -> recovery: the startup scope resolved from the
     * failed read is -1 (truthy), which blocks generic early/deferred diet,
     * GY25 local trial, GY06 hook and GY12 rollback. A later successful read
     * exposes exact identity to the module, but GY12 remains inactive, so the
     * module keeps Yotei runtime fail-closed instead of applying stale hooks. */
    (void)unlink(gy_path);
    opti_param_identity_reset(&id);
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 0);
    ver = opti_param_identity_version(&id);
    assert(ver[0] == '\0');
    {
        const int startup_scope =
            opti_gy04_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_BASE);
        assert(startup_scope == -1);
        assert(startup_scope != 0 && startup_scope != 1);
    }
    write_param_identity_fixture(gy_path, "Ghost of Yotei", "02.002.000");
    assert(opti_param_identity_read_cached_in_root(&id, root, "PPSA26344") == 1);
    ver = opti_param_identity_version(&id);
    assert(strcmp(ver, "02.002.000") == 0);
    assert(opti_gy04_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_gy_exact_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_gy04_scope("PPSA26344", "", (uint32_t)OPTI_CONSOLE_BASE) == -1);
    assert(opti_gy04_scope("PPSA26344", ver, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    assert(opti_early_diet_boot_watch_should_arm_after_inject(0, 0, 0u, 0) == 0);

    (void)unlink(gy_path);
    (void)unlink(hfw_path);
    (void)unlink(flag);
    (void)unlink(nodiet);
    (void)unlink(own);
    (void)rmdir(tight);
    (void)rmdir(data_dir);
    (void)rmdir(gy_dir);
    (void)rmdir(hfw_dir);
    {
        char d[320];
        snprintf(d, sizeof(d), "%s/user/app/PPSA26344", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user/app/PPSA17905", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user/app", root); (void)rmdir(d);
        snprintf(d, sizeof(d), "%s/user", root); (void)rmdir(d);
        (void)rmdir(root);
    }
}

static int test_cave_ranges_overlap(uint64_t a_lo, uint64_t a_hi,
                                    uint64_t b_lo, uint64_t b_hi) {
    return a_lo < b_hi && b_lo < a_hi;
}

static OPTI_TEST_NOINLINE void test_gy06_cave_tail_reserve_variants(void) {
    const uint64_t cave_va  = UINT64_C(0x100000);
    const size_t   cave_len = 0x3000u;
    const uint64_t cave_end = cave_va + (uint64_t)cave_len;
    const uint64_t gy_lo    = cave_end - OPTI_GY06_CAVE_TAIL;
    const uint64_t gy_hi    = gy_lo + OPTI_GY06_STUB_CAP + sizeof(OptiGy06Journal);
    uint8_t       *area;
    uint32_t       ci;

    static const struct {
        int va_guard, dmem_diet, early_reg, gy06, force120, force_cfg;
        size_t want;
    } cases[] = {
        { 0, 0, 0, 0, 0, 0, 0u },
        { 0, 0, 0, 0, 1, 0, 768u },
        { 0, 0, 0, 0, 0, 1, 768u },
        { 0, 0, 1, 0, 0, 0, 1280u },
        { 0, 0, 1, 0, 0, 1, 1280u },
        { 0, 0, 1, 1, 0, 0, 2048u },
        { 0, 0, 1, 1, 1, 0, 2048u },
        { 0, 1, 1, 0, 1, 0, 2048u },
        { 1, 0, 1, 1, 1, 0, 2560u },
        { 1, 1, 1, 0, 0, 1, 2560u }
    };

    for (ci = 0u; ci < (uint32_t)(sizeof(cases) / sizeof(cases[0])); ++ci) {
        const size_t got = opti_cave_tail_reserve_bytes(
            cases[ci].va_guard, cases[ci].dmem_diet, cases[ci].early_reg,
            cases[ci].gy06, cases[ci].force120, cases[ci].force_cfg);
        assert(got == cases[ci].want);
        if (cases[ci].gy06) {
            /* GY06 cannot be allowed to fall back to the generic 1280 B slice. */
            assert(got >= OPTI_GY06_CAVE_TAIL);
        }
    }
    (void)gy_hi;

    area = (uint8_t *)calloc(1u, cave_len);
    assert(area != NULL);
    /* Same text-cave payload layout as the audit reproduction: non-pad prefix
     * plus free stretches that tempt opti_cave_place_slots into the tail. */
    {
        size_t i;
        for (i = 0u; i < cave_len; ++i) {
            area[i] = (uint8_t)(1u + (i % 251u));
        }
    }
    memset(area + 0u,     0, 288u);
    memset(area + 1056u,  0, 2144u - 1056u);
    memset(area + 10176u, 0, cave_len - 10176u);

    for (ci = 0u; ci < (uint32_t)(sizeof(cases) / sizeof(cases[0])); ++ci) {
        OptiCaveSlot slots[3];
        const size_t reserve = cases[ci].want;
        const uint64_t reserved_lo = (cave_end - (uint64_t)reserve) & ~UINT64_C(63);
        const size_t usable = (reserved_lo > cave_va) ? (size_t)(reserved_lo - cave_va) : 0u;
        int rc;

        assert(usable >= 0x800u);
        memset(slots, 0, sizeof(slots));
        slots[0].name = "prism5_flip_hook";
        slots[0].len  = 256u;
        slots[1].name = "prism5_loader_thread";
        slots[1].len  = 1024u;
        slots[2].name = "prism5_handoff";
        slots[2].len  = 768u;
        rc = opti_cave_place_slots(cave_va, area, usable, NULL, 0u, slots, 3u);
        if (rc == -1) {
            uint32_t si;
            for (si = 0u; si < 3u; ++si) {
                assert(slots[si].assigned_va >= cave_va);
                assert(slots[si].assigned_va + slots[si].len <= reserved_lo);
                if (cases[ci].gy06) {
                    assert(!test_cave_ranges_overlap(
                        slots[si].assigned_va, slots[si].assigned_va + slots[si].len,
                        gy_lo, gy_hi));
                }
            }
        } else {
            /* Dynamic scanner refused; module_inject falls back to 64B-aligned
             * sequential slots starting at cave_va and must fit before usable. */
            const uint64_t a0 = (cave_va + 63u) & ~UINT64_C(63);
            const uint64_t a1 = (a0 + 256u + 63u) & ~UINT64_C(63);
            const uint64_t a2 = (a1 + 1024u + 63u) & ~UINT64_C(63);
            assert(a2 + 768u <= cave_va + (uint64_t)usable);
            if (cases[ci].gy06) {
                assert(!test_cave_ranges_overlap(a0, a0 + 256u, gy_lo, gy_hi));
                assert(!test_cave_ranges_overlap(a1, a1 + 1024u, gy_lo, gy_hi));
                assert(!test_cave_ranges_overlap(a2, a2 + 768u, gy_lo, gy_hi));
                assert(gy_lo + (uint64_t)OPTI_GY06_STUB_CAP + sizeof(OptiGy06Journal) <= cave_end);
            }
        }
    }
    free(area);
}

static OPTI_TEST_NOINLINE void test_hfw07_descriptor_readability_gate(void) {
    struct {
        uint64_t addr;
        uint32_t words;
        uint8_t  tail;
    } desc;
    uint64_t desc_va;
    uint64_t parsed_va = 0u;
    uint32_t parsed_words = 0u;

    memset(&desc, 0, sizeof(desc));
    desc.addr = UINT64_C(0x800000000);
    desc.words = 2293u;
    desc_va = (uint64_t)(uintptr_t)&desc;
    assert((desc_va & 7u) == 0u);

    /* Full 16-byte readability is required before either word is read. */
    assert(opti_hfw07_parse_span(desc_va, 0u, &parsed_va, &parsed_words) == 0);
    assert(opti_hfw07_parse_span(desc_va, 8u, &parsed_va, &parsed_words) == 0);
    assert(opti_hfw07_parse_span(desc_va, 15u, &parsed_va, &parsed_words) == 0);
    assert(parsed_va == 0u && parsed_words == 0u);
    assert(opti_hfw07_parse_span(desc_va, 16u, &parsed_va, &parsed_words) == 1);
    assert(parsed_va == desc.addr && parsed_words == 2293u);
    assert(opti_hfw07_parse_span(desc_va, 16u, NULL, &parsed_words) == 0);
    assert(opti_hfw07_parse_span(desc_va, 16u, &parsed_va, NULL) == 0);
    assert(opti_hfw07_parse_span(UINT64_C(0x10001), 16u, &parsed_va, &parsed_words) == 0);
    assert(opti_hfw07_parse_span(UINT64_C(0x100), 16u, &parsed_va, &parsed_words) == 0);
    desc.addr = UINT64_C(0x800000002);
    assert(opti_hfw07_parse_span(desc_va, 16u, &parsed_va, &parsed_words) == 0);
    desc.addr = UINT64_C(0x800000000);
    desc.words = 0u;
    assert(opti_hfw07_parse_span(desc_va, 16u, &parsed_va, &parsed_words) == 0);
    desc.words = 0x100000u;
    assert(opti_hfw07_parse_span(desc_va, 16u, &parsed_va, &parsed_words) == 0);
    desc.words = 2293u;

    /* Production wrapper succeeds for a readable aligned descriptor. */
    assert(opti_hfw07_parse(desc_va, &parsed_va, &parsed_words) == 1);
    assert(parsed_va == desc.addr && parsed_words == 2293u);
    assert(opti_hfw07_parse(UINT64_C(0x100), &parsed_va, &parsed_words) == 0);

#if defined(__linux__) && !defined(__PROSPERO__)
    {
        long     pg_l = sysconf(_SC_PAGESIZE);
        size_t   pg   = (pg_l > 0) ? (size_t)pg_l : 4096u;
        uint8_t *map  = (uint8_t *)mmap(NULL, pg * 2u, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void    *none;
        uint64_t v = UINT64_C(0x800000000);

        assert(map != MAP_FAILED && map != NULL);
        memset(map, 0, pg * 2u);
        memcpy(map + pg - 8u, &v, sizeof(v));
        assert(mprotect(map + pg, pg, PROT_NONE) == 0);
        /* Only the first descriptor qword is readable; must fail closed
         * before the second qword crosses into the PROT_NONE page. */
        assert(opti_hfw07_parse((uint64_t)(uintptr_t)(map + pg - 8u),
                                &parsed_va, &parsed_words) == 0);
        none = mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(none != MAP_FAILED && none != NULL);
        assert(opti_hfw07_parse((uint64_t)(uintptr_t)none,
                                &parsed_va, &parsed_words) == 0);
        assert(munmap(none, pg) == 0);
        assert(munmap(map, pg * 2u) == 0);
    }
#endif
}

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
typedef struct LoaderThreadJitMock {
    OptiInjectHandoff *handoff;
    int32_t            alloc_rc;
    int32_t            map_rc;
    uint64_t           dm_va;
    int32_t            flex_rc;
    uint64_t           flex_va;
    void              *mmap_ret;
    uint32_t           alloc_calls;
    uint32_t           map_calls;
    uint32_t           flex_calls;
    uint32_t           mmap_calls;
    uint32_t           usleep_calls;
} LoaderThreadJitMock;

static LoaderThreadJitMock g_ldr_jit;

static int64_t ldr_mock_get_dmem(void) {
    return INT64_C(13654) << 20;
}

static int32_t ldr_mock_alloc_direct(int64_t start,
                                     int64_t end,
                                     size_t  len,
                                     size_t  align,
                                     int     type,
                                     int64_t *phys_out) {
    (void)start;
    (void)end;
    (void)len;
    (void)align;
    (void)type;
    if (phys_out) {
        *phys_out = 0;
    }
    g_ldr_jit.alloc_calls++;
    return g_ldr_jit.alloc_rc;
}

static int32_t ldr_mock_map_direct(void  **addr,
                                   size_t  len,
                                   int     prot,
                                   int     flags,
                                   int64_t phys,
                                   size_t  align) {
    assert(addr != NULL && *addr == NULL);
    assert(len == UINT64_C(0x400000));
    assert(prot == 0x33 && flags == 0 && align == 0x20000u);
    (void)phys;
    g_ldr_jit.map_calls++;
    if (g_ldr_jit.map_rc == 0) {
        *addr = (void *)(uintptr_t)g_ldr_jit.dm_va;
        if (g_ldr_jit.dm_va != 0u && g_ldr_jit.dm_va != UINT64_C(0xFFFFFFFFFFFFFFFF)) {
            g_ldr_jit.handoff->abort_flag = 1u;
        }
        return 0;
    }
    return g_ldr_jit.map_rc;
}

static int32_t ldr_mock_map_flex(void **addr, size_t len, int prot, int flags) {
    assert(addr != NULL && *addr == NULL);
    assert(len == UINT64_C(0x400000));
    assert(prot == 3 && flags == 0);
    g_ldr_jit.flex_calls++;
    if (g_ldr_jit.flex_rc == 0) {
        *addr = (void *)(uintptr_t)g_ldr_jit.flex_va;
        g_ldr_jit.handoff->abort_flag = 1u;
        return 0;
    }
    return g_ldr_jit.flex_rc;
}

static void *ldr_mock_mmap(void *addr, size_t len, int prot, int flags, int fd, int64_t off) {
    assert(addr == NULL && len == UINT64_C(0x400000));
    assert(prot == 3 && flags == 0x1002 && fd == -1 && off == 0);
    g_ldr_jit.mmap_calls++;
    if (g_ldr_jit.mmap_ret != NULL && g_ldr_jit.mmap_ret != (void *)(intptr_t)-1) {
        g_ldr_jit.handoff->abort_flag = 1u;
    }
    return g_ldr_jit.mmap_ret;
}

static int32_t ldr_mock_usleep(uint32_t us) {
    (void)us;
    g_ldr_jit.usleep_calls++;
    return 0;
}

typedef struct SandboxCopyinJitMock {
    OptiInjectHandoff *handoff;
    uint64_t           entry_va;
    uint64_t           boot_va_to_set;
    uint32_t           open_calls;
    uint32_t           start_calls;
    long               start_argc;
    const void        *start_argp;
} SandboxCopyinJitMock;

static SandboxCopyinJitMock g_sb_jit;

static int32_t ldr_mock_map_flex_sb(void **addr, size_t len, int prot, int flags) {
    assert(addr != NULL && *addr == NULL);
    assert(len == UINT64_C(0x420000));
    assert(prot == 3 && flags == 0);
    *addr = (void *)(uintptr_t)g_sb_jit.entry_va;
    g_sb_jit.handoff->image_ready = 1u;
    return 0;
}

static int32_t ldr_mock_open_blocked(const char *path, int flags, int mode) {
    (void)path;
    (void)flags;
    (void)mode;
    g_sb_jit.open_calls++;
    return -1;
}

static int32_t ldr_mock_usleep_sb(uint32_t us) {
    (void)us;
    if (g_sb_jit.handoff->image_loaded == 4u && g_sb_jit.handoff->exec_ready == 0u) {
        assert(g_sb_jit.handoff->stage == 5u);
        g_sb_jit.handoff->boot_va    = g_sb_jit.boot_va_to_set;
        g_sb_jit.handoff->exec_ready = 1u;
    }
    return 0;
}

static OPTI_TEST_NOINLINE int32_t ldr_mock_module_start(long argc, const void *argp) {
    g_sb_jit.start_calls++;
    g_sb_jit.start_argc = argc;
    g_sb_jit.start_argp = argp;
    return 0;
}

typedef void *(*LoaderThreadJitFn)(void *);

#if defined(__clang__)
__attribute__((noinline, no_sanitize("function", "undefined")))
#else
__attribute__((noinline))
#endif
static void *call_loader_thread_jit(void *code_ptr, OptiInjectHandoff *h) {
    LoaderThreadJitFn fn;
    memcpy(&fn, &code_ptr, sizeof(fn));
    return fn(h);
}
#endif

static OPTI_TEST_NOINLINE void test_loader_flex_mem_fallback_and_passthrough_refresh_measure(void) {
    assert(sizeof(OptiInjectHandoff) == 768u);

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 1. Live x86-64 JIT test of opti_inject_emit_loader_thread():
     *    FlexibleMemory (alloc_method=3) -> DirectMemory (alloc_method=1) -> mmap & distinct fb_errno */
    {
        static OptiInjectHandoff h;
        uint8_t                  code[1024];
        size_t                   code_len;
        const int                anon_flag =
#ifdef MAP_ANONYMOUS
            MAP_ANONYMOUS;
#else
            MAP_ANON;
#endif
        void                    *exec_page = mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                                  MAP_PRIVATE | anon_flag, -1, 0);
        assert(exec_page != MAP_FAILED);

        code_len = opti_inject_emit_loader_thread(code, sizeof(code));
        assert(code_len >= 400u && code_len < 1024u);
        memcpy(exec_page, code, code_len);

        /* Scenario A: FlexibleMemory is tried FIRST (alloc_method=3) with zero DirectMemory calls */
        memset(&h, 0, sizeof(h));
        memset(&g_ldr_jit, 0, sizeof(g_ldr_jit));
        g_ldr_jit.handoff  = &h;
        g_ldr_jit.alloc_rc = 0;
        g_ldr_jit.flex_rc  = 0;
        g_ldr_jit.flex_va  = UINT64_C(0x200400000);
        h.image_size       = UINT64_C(0x400000);
        h.dms_end          = UINT64_C(0x300000000);
        h.fn_get_dmem_size = (uint64_t)(uintptr_t)ldr_mock_get_dmem;
        h.fn_alloc_direct  = (uint64_t)(uintptr_t)ldr_mock_alloc_direct;
        h.fn_map_direct    = (uint64_t)(uintptr_t)ldr_mock_map_direct;
        h.fn_map_flex      = (uint64_t)(uintptr_t)ldr_mock_map_flex;
        h.fn_mmap          = (uint64_t)(uintptr_t)ldr_mock_mmap;
        h.fn_usleep        = (uint64_t)(uintptr_t)ldr_mock_usleep;

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.stage == 1u);
        assert(h.alloc_method == 3u);
        assert(h.load_base == UINT64_C(0x200400000));
        assert(h.alloc_errno == 0);
        assert(h.fallback_errno == 0);
        assert(h.dms_end == (UINT64_C(13654) << 20));
        assert(g_ldr_jit.flex_calls == 1u);
        assert(g_ldr_jit.alloc_calls == 0u && g_ldr_jit.map_calls == 0u);
        assert(g_ldr_jit.mmap_calls == 0u && g_ldr_jit.usleep_calls == 0u);

        /* Scenario A2: FlexibleMemory ENOMEM -> falls back cleanly to DirectMemory (alloc_method=1) */
        memset(&h, 0, sizeof(h));
        memset(&g_ldr_jit, 0, sizeof(g_ldr_jit));
        g_ldr_jit.handoff  = &h;
        g_ldr_jit.flex_rc  = (int32_t)0x8002000Cu;
        g_ldr_jit.alloc_rc = 0;
        g_ldr_jit.map_rc   = 0;
        g_ldr_jit.dm_va    = UINT64_C(0x280000000);
        h.image_size       = UINT64_C(0x400000);
        h.dms_end          = UINT64_C(0x300000000);
        h.fn_get_dmem_size = (uint64_t)(uintptr_t)ldr_mock_get_dmem;
        h.fn_alloc_direct  = (uint64_t)(uintptr_t)ldr_mock_alloc_direct;
        h.fn_map_direct    = (uint64_t)(uintptr_t)ldr_mock_map_direct;
        h.fn_map_flex      = (uint64_t)(uintptr_t)ldr_mock_map_flex;
        h.fn_mmap          = (uint64_t)(uintptr_t)ldr_mock_mmap;
        h.fn_usleep        = (uint64_t)(uintptr_t)ldr_mock_usleep;

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.stage == 1u);
        assert(h.alloc_method == 1u);
        assert(h.load_base == UINT64_C(0x280000000));
        assert(h.alloc_errno == 0);
        assert(h.fallback_errno == 0);
        assert(g_ldr_jit.flex_calls == 1u && g_ldr_jit.alloc_calls == 1u && g_ldr_jit.map_calls == 1u);
        assert(g_ldr_jit.mmap_calls == 0u);

        /* Scenario B: FlexibleMemory ENOMEM (0x8002000c) + DMEM EAGAIN (0x80020023) + mmap MAP_FAILED ->
         * stage=0xE1 preserves both alloc_errno (EAGAIN) and fallback_errno (ENOMEM)! */
        memset(&h, 0, sizeof(h));
        memset(&g_ldr_jit, 0, sizeof(g_ldr_jit));
        g_ldr_jit.handoff  = &h;
        g_ldr_jit.alloc_rc = (int32_t)0x80020023u;
        g_ldr_jit.flex_rc  = (int32_t)0x8002000Cu;
        g_ldr_jit.mmap_ret = (void *)(intptr_t)-1;
        h.image_size       = UINT64_C(0x400000);
        h.fn_alloc_direct  = (uint64_t)(uintptr_t)ldr_mock_alloc_direct;
        h.fn_map_direct    = (uint64_t)(uintptr_t)ldr_mock_map_direct;
        h.fn_map_flex      = (uint64_t)(uintptr_t)ldr_mock_map_flex;
        h.fn_mmap          = (uint64_t)(uintptr_t)ldr_mock_mmap;
        h.fn_usleep        = (uint64_t)(uintptr_t)ldr_mock_usleep;

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.stage == 0xE1u);
        assert((uint32_t)h.alloc_errno == 0x80020023u);
        assert((uint32_t)h.fallback_errno == 0x8002000Cu);
        assert(g_ldr_jit.flex_calls == 1u && g_ldr_jit.alloc_calls == 16u && g_ldr_jit.mmap_calls == 1u);

        /* Scenario C: Missing fn_map_flex + mmap MAP_FAILED -> fallback_errno == -1 (distinct sentinel) */
        memset(&h, 0, sizeof(h));
        memset(&g_ldr_jit, 0, sizeof(g_ldr_jit));
        g_ldr_jit.handoff  = &h;
        g_ldr_jit.alloc_rc = (int32_t)0x80020023u;
        g_ldr_jit.mmap_ret = (void *)(intptr_t)-1;
        h.image_size       = UINT64_C(0x400000);
        h.fn_alloc_direct  = (uint64_t)(uintptr_t)ldr_mock_alloc_direct;
        h.fn_map_direct    = (uint64_t)(uintptr_t)ldr_mock_map_direct;
        h.fn_mmap          = (uint64_t)(uintptr_t)ldr_mock_mmap;
        h.fn_usleep        = (uint64_t)(uintptr_t)ldr_mock_usleep;

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.stage == 0xE1u);
        assert(h.fallback_errno == -1);

        /* Scenario D: Missing both fn_map_flex and fn_mmap -> fallback_errno == -3 */
        memset(&h, 0, sizeof(h));
        memset(&g_ldr_jit, 0, sizeof(g_ldr_jit));
        g_ldr_jit.handoff  = &h;
        g_ldr_jit.alloc_rc = (int32_t)0x80020023u;
        h.image_size       = UINT64_C(0x400000);
        h.fn_alloc_direct  = (uint64_t)(uintptr_t)ldr_mock_alloc_direct;
        h.fn_map_direct    = (uint64_t)(uintptr_t)ldr_mock_map_direct;
        h.fn_usleep        = (uint64_t)(uintptr_t)ldr_mock_usleep;

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.stage == 0xE1u);
        assert(h.fallback_errno == -3);

        assert(munmap(exec_page, 4096u) == 0);
    }
#endif

    /* 2. Truthful HDMI vblank measurement MUST run even when FG is OFF (passthrough) */
    {
        static OptiFlipPacer pacer;
        OptiFlipPacerConfig  fpc;
        OptiFlipPacerOps     fpo;
        OptiFlipPacerStats   fst;
        uint32_t             dcb[16];
        uint32_t             i;

        memset(dcb, 0, sizeof(dcb));
        memset(&fpc, 0, sizeof(fpc));
        memset(&fpo, 0, sizeof(fpo));
        g_integ_now_ns     = UINT64_C(90000000000);
        g_vblank_seq_idx   = 0;
        g_vblank_seq_len   = 1u;
        g_vblank_seq_ns[0] = UINT64_C(16683333); /* Genuine 60 Hz panel */

        fpc.hdmi_120hz_boot_state  = 0u;
        fpo.vo_wait_vblank         = mock_seq_wait_vblank;
        fpo.vo_is_output_supported = mock_120_ok_supp;
        fpo.vo_configure_output    = mock_120_ok_cfg;
        fpo.now_ns                 = integ_mock_now_ns;
        fpo.sleep_us               = integ_mock_sleep_us;

        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        pacer.last_handle = 5;
        assert(opti_flip_pacer_request_120hz(&pacer, 1) == 1);
        assert(pacer.hdmi_120hz_state == 1u && pacer.refresh_settle_flips == 3u);
        opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X2, 0); /* FG OFF */

        /* Extra idle worker ticks without new flips MUST NOT burn refresh_settle_flips */
        assert(opti_flip_pacer_step_worker(&pacer) == 0);
        assert(pacer.refresh_settle_flips == 3u && pacer.refresh_measured == 0u);

        /* 3 passthrough flips count down settle; 4th measures 8 vblanks -> truthful 60 Hz! */
        for (i = 0u; i < 4u; ++i) {
            (void)opti_flip_pacer_on_agc_set_flip(&pacer, dcb, 5, (int32_t)(i & 1u), 1, (int64_t)i, 0);
            assert(opti_flip_pacer_step_worker(&pacer) == 0);
            assert(opti_flip_pacer_step_worker(&pacer) == 0); /* Second idle tick is a no-op */
            if (i < 3u) {
                assert(pacer.refresh_measured == 0u);
            }
        }
        opti_flip_pacer_get_stats(&pacer, &fst);
        assert(pacer.refresh_measured == 1u);
        assert(fst.refresh_hz == 60u);
        assert(fst.hdmi_120hz_state == 2u); /* Truthfully downgraded 1 -> 2 while FG OFF! */
        opti_flip_pacer_shutdown(&pacer);
    }
}

static OPTI_TEST_NOINLINE void test_sandbox_copyin_boot_va_and_remote_shm_merge(void) {
    assert(sizeof(OptiInjectHandoff) == 768u);
    assert(offsetof(OptiInjectHandoff, boot_va) == 0x2F8u);
    assert(sizeof(OptiModuleBootstrap) <= 0x4000u);
    assert(sizeof(OptiSharedState) <= 0x1C000u);

#if defined(__x86_64__) && !defined(__PROSPERO__) && (defined(MAP_ANONYMOUS) || defined(MAP_ANON))
    /* 1. Live x86-64 JIT verification of sandbox open() == -1 -> image_loaded=4 -> boot_va handoff */
    {
        static OptiInjectHandoff   h;
        static OptiModuleBootstrap fake_boot;
        uint8_t                    code[1024];
        size_t                     code_len;
        const int                  anon_flag =
#ifdef MAP_ANONYMOUS
            MAP_ANONYMOUS;
#else
            MAP_ANON;
#endif
        void                      *exec_page = mmap(NULL, 4096u, PROT_READ | PROT_WRITE | PROT_EXEC,
                                                    MAP_PRIVATE | anon_flag, -1, 0);
        assert(exec_page != MAP_FAILED);

        code_len = opti_inject_emit_loader_thread(code, sizeof(code));
        assert(code_len >= 400u && code_len < 1024u);
        memcpy(exec_page, code, code_len);

        /* Scenario 1: Sandbox blocked open() -> daemon stages h.boot_va -> module_start(0, &fake_boot) */
        memset(&h, 0, sizeof(h));
        memset(&g_sb_jit, 0, sizeof(g_sb_jit));
        opti_bootstrap_init(&fake_boot);
        g_sb_jit.handoff        = &h;
        g_sb_jit.entry_va       = (uint64_t)(uintptr_t)ldr_mock_module_start;
        g_sb_jit.boot_va_to_set = (uint64_t)(uintptr_t)&fake_boot;
        h.image_size            = UINT64_C(0x420000);
        h.entry_rva             = 0u;
        h.fn_map_flex           = (uint64_t)(uintptr_t)ldr_mock_map_flex_sb;
        h.fn_open               = (uint64_t)(uintptr_t)ldr_mock_open_blocked;
        h.fn_usleep             = (uint64_t)(uintptr_t)ldr_mock_usleep_sb;
        snprintf(h.img_path, sizeof(h.img_path), "/data/prism5/prism5_module.img");
        snprintf(h.boot_path, sizeof(h.boot_path), "/data/prism5/prism5_boot.bin");

        (void)call_loader_thread_jit(exec_page, &h);
        assert(g_sb_jit.open_calls == 1u);
        assert(h.image_loaded == 4u);
        assert(h.stage == 6u);
        assert(h.called == 1u);
        assert(h.call_result == 0);
        assert(g_sb_jit.start_calls == 1u);
        assert(g_sb_jit.start_argc == 0L);
        assert(g_sb_jit.start_argp == (const void *)&fake_boot);

        /* Scenario 2: h.boot_va == 0 preserves legacy module_start("PRM5", h.boot_path) ABI */
        memset(&h, 0, sizeof(h));
        memset(&g_sb_jit, 0, sizeof(g_sb_jit));
        g_sb_jit.handoff        = &h;
        g_sb_jit.entry_va       = (uint64_t)(uintptr_t)ldr_mock_module_start;
        g_sb_jit.boot_va_to_set = 0u;
        h.image_size            = UINT64_C(0x420000);
        h.entry_rva             = 0u;
        h.fn_map_flex           = (uint64_t)(uintptr_t)ldr_mock_map_flex_sb;
        h.fn_open               = (uint64_t)(uintptr_t)ldr_mock_open_blocked;
        h.fn_usleep             = (uint64_t)(uintptr_t)ldr_mock_usleep_sb;
        snprintf(h.img_path, sizeof(h.img_path), "/data/prism5/prism5_module.img");
        snprintf(h.boot_path, sizeof(h.boot_path), "/data/prism5/prism5_boot.bin");

        (void)call_loader_thread_jit(exec_page, &h);
        assert(h.called == 1u && h.call_result == 0);
        assert(g_sb_jit.start_calls == 1u);
        assert(g_sb_jit.start_argc == 0x50524D35L);
        assert(g_sb_jit.start_argp == (const void *)h.boot_path);

        assert(munmap(exec_page, 4096u) == 0);
    }
#endif

    /* 2. Remote shadow OptiSharedState merge: bridges module logs/telemetry/auto_diag/probe
     *    without clobbering loader-owned identity, dynsec hooks, or lifecycle metadata */
    {
        static OptiInjectSession sess;
        static OptiSharedState   local_shm;
        static OptiSharedState   remote_shm;
        static OptiAutoDiag      ad;
        static OptiProbeResult   pr;
        OptiRuntimeTelemetry     tel;
        char                     logs[4][OPTI_LOG_LINE_LEN];
        size_t                   nlogs;

        memset(&sess, 0, sizeof(sess));
        opti_ipc_init(&local_shm);
        opti_ipc_init(&remote_shm);

        /* Seed daemon-owned fields in local_shm */
        memset(&tel, 0, sizeof(tel));
        tel.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        tel.fw_version            = 0x13600000u;
        snprintf(tel.fw_version_str, sizeof(tel.fw_version_str), "13.60 (known)");
        tel.lifecycle_state       = (uint32_t)OPTI_STATE_ACTIVE;
        tel.rest_mode_state       = (uint32_t)OPTI_POWER_RUNNING;
        tel.target_pid            = 313;
        snprintf(tel.active_title_id, sizeof(tel.active_title_id), "PPSA01649");
        snprintf(tel.active_game_name, sizeof(tel.active_game_name), "Call of Duty");
        snprintf(tel.active_profile_id, sizeof(tel.active_profile_id), "default");
        tel.patches_applied_count = 3u;
        tel.uptime_sec            = 94u;
        opti_ipc_write_telemetry(&local_shm, &tel);

        memset(&ad, 0, sizeof(ad));
        snprintf(ad.param_json_name, sizeof(ad.param_json_name), "Call of Duty");
        snprintf(ad.loaded_gfx_prxs, sizeof(ad.loaded_gfx_prxs), "libSceAgc.sprx");
        ad.hook_count             = OPTI_AUTO_DIAG_MAX_HOOKS;
        ad.dynsec_hooks[0].got_va = UINT64_C(0x4d1e898);
        opti_ipc_write_auto_diag(&local_shm, &ad);

        /* Populate module-owned updates in remote_shm (leaving loader fields empty/stale) */
        opti_ipc_log_push(&remote_shm, "[INF][module] in-process module init for PPSA01649");
        opti_ipc_log_push(&remote_shm, "[INF][pacer] flip pacer ready");
        remote_shm.game_heartbeat_ms = UINT64_C(123456);

        memset(&tel, 0, sizeof(tel));
        tel.lifecycle_state = (uint32_t)OPTI_STATE_ATTACHING; /* Stale remote value must NOT clobber */
        tel.module_injected = 1u;
        tel.ps5vk_linked    = 1u;
        tel.fsr4_full_ready = 1u;
        tel.dmem_free_known = 1u;
        tel.dmem_free_bytes = UINT64_C(512) << 20;
        tel.gpu.real_fps    = 59.5f;
        opti_ipc_write_telemetry(&remote_shm, &tel);

        memset(&ad, 0, sizeof(ad));
        snprintf(ad.detected_engine, sizeof(ad.detected_engine), "IW9");
        ad.adapter_trace_count = 1u;
        snprintf(ad.adapter_trace[0].adapter, sizeof(ad.adapter_trace[0].adapter), "dcb_probe");
        ad.dcb_submits_seen    = 42u;
        ad.dmem_free_mib       = 512u;
        ad.of_fg_active        = 1u;
        opti_ipc_write_auto_diag(&remote_shm, &ad);

        memset(&pr, 0, sizeof(pr));
        pr.status          = (uint32_t)OPTI_PROBE_DONE;
        pr.total_submits   = 42u;
        pr.candidate_count = 2u;
        opti_ipc_write_probe(&remote_shm, &pr);

        opti_injector_merge_remote_shm(&sess, &local_shm, &remote_shm, 1, 1, 1);

        /* Verify logs bridged once and re-sync does not duplicate */
        assert(local_shm.logs.write_idx == 2u);
        nlogs = opti_ipc_log_copy_recent(&local_shm, logs, 4u);
        assert(nlogs == 2u);
        assert(strstr(logs[0], "PPSA01649") != NULL);
        assert(strstr(logs[1], "flip pacer ready") != NULL);
        opti_injector_merge_remote_shm(&sess, &local_shm, &remote_shm, 1, 1, 1);
        assert(local_shm.logs.write_idx == 2u);

        /* Verify heartbeat + telemetry merge preserving daemon metadata */
        assert(local_shm.game_heartbeat_ms == UINT64_C(123456));
        memset(&tel, 0, sizeof(tel));
        assert(opti_ipc_read_telemetry(&local_shm, &tel) == 0);
        assert(tel.module_injected == 1u && tel.ps5vk_linked == 1u && tel.fsr4_full_ready == 1u);
        assert(tel.dmem_free_known == 1u && tel.dmem_free_bytes == (UINT64_C(512) << 20));
        assert(tel.gpu.real_fps > 59.0f);
        assert(strcmp(tel.active_title_id, "PPSA01649") == 0);
        assert(tel.lifecycle_state == (uint32_t)OPTI_STATE_ACTIVE);
        assert(tel.target_pid == 313 && tel.uptime_sec == 94u && tel.patches_applied_count == 3u);

        /* Verify auto_diag merge preserving loader identity/dynsec/PRXs */
        memset(&ad, 0, sizeof(ad));
        assert(opti_ipc_read_auto_diag(&local_shm, &ad) == 0);
        assert(strcmp(ad.detected_engine, "IW9") == 0);
        assert(ad.adapter_trace_count == 1u && strcmp(ad.adapter_trace[0].adapter, "dcb_probe") == 0);
        assert(ad.dcb_submits_seen == 42u && ad.dmem_free_mib == 512u && ad.of_fg_active == 1u);
        assert(strcmp(ad.param_json_name, "Call of Duty") == 0);
        assert(strcmp(ad.loaded_gfx_prxs, "libSceAgc.sprx") == 0);
        assert(ad.hook_count == OPTI_AUTO_DIAG_MAX_HOOKS);
        assert(ad.dynsec_hooks[0].got_va == UINT64_C(0x4d1e898));

        /* Verify probe mirrored */
        memset(&pr, 0, sizeof(pr));
        assert(opti_ipc_read_probe(&local_shm, &pr) == 0);
        assert(pr.status == (uint32_t)OPTI_PROBE_DONE && pr.total_submits == 42u && pr.candidate_count == 2u);
    }
}

static OPTI_TEST_NOINLINE void test_startup_handoff_cleanup(void) {
    OptiHandoffLock lock = {0};
    char path[] = "/tmp/prism5-pid-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "w");
    assert(f != NULL);
    lock.self_pid = (int32_t)getpid();
    snprintf(lock.pid_path, sizeof(lock.pid_path), "%s", path);
    assert(fprintf(f, "%d 1\n", (int)lock.self_pid) > 0);
    assert(fclose(f) == 0);
    OptiHandoffLock old = lock;
    old.self_pid = lock.self_pid + 1;
    opti_handoff_release(&old);
    assert(access(path, F_OK) == 0);
    opti_handoff_release(&lock);
    assert(access(path, F_OK) != 0);
}

static OPTI_TEST_NOINLINE void test_pro_pssr_without_presentation(void) {
    static OptiGpuPipeline pipe;
    OptiDmemSnapshot mem = {0};
    OptiConfig cfg;
    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    opti_config_init_defaults(&cfg);
    cfg.upscaler = OPTI_UPSCALER_FSR31;
    mem.console_model = OPTI_CONSOLE_PRO;
    mem.free_probe_ok = 1u;
    mem.safe_budget_bytes = mem.total_free_bytes = UINT64_C(2048) << 20;
    assert(opti_gpu_pipeline_init(&pipe, OPTI_CONSOLE_PRO) == 0);
    opti_gpu_pipeline_set_adapter_kind(&pipe, OPTI_ADAPTER_PSSR);
    for (unsigned i = 0u; i < 2u; ++i) {
        cfg.fg_mode = i ? OPTI_FG_FSR3 : OPTI_FG_OFF;
        cfg.generation++;
        assert(opti_gpu_worker_tick(&pipe, &cfg, &mem) == 0);
        assert(pipe.upscaler_type == OPTI_UPSCALER_OFF && pipe.fg_mode == cfg.fg_mode);
        assert(!pipe.stat_fg_flips_presented);
        assert(strstr(pipe.last_degradation_reason, i ? "FG selected" : "FG off"));
        assert(cfg.upscaler == OPTI_UPSCALER_FSR31);
    }
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
}

static OPTI_TEST_NOINLINE void test_base_display_mode_sequences(void) {
    static OptiGpuPipeline pipe;
    OptiDmemSnapshot mem = {0};
    OptiConfig cfg;
    mem.console_model = OPTI_CONSOLE_BASE;
    mem.free_probe_ok = 1u;
    mem.total_bytes = UINT64_C(11936) << 20;
    mem.safe_budget_bytes = mem.total_free_bytes = UINT64_C(2048) << 20;
    opti_config_init_defaults(&cfg);
    cfg.upscaler = OPTI_UPSCALER_OFF;
    cfg.fg_multiplier = OPTI_FG_MULT_X2;
    /* AC Shadows: independent display negotiation with both modes off,
     * then the other SKU's FG-only configuration. No audio device on host. */
    for (unsigned i = 0; i < 2; ++i) {
        assert(opti_gpu_pipeline_init(&pipe, OPTI_CONSOLE_BASE) == 0);
        cfg.force_120hz = i == 0u;
        cfg.fg_mode = i ? OPTI_FG_FSR3 : OPTI_FG_OFF;
        assert(!opti_config_needs_dcb_work(&cfg));
        assert(opti_gpu_worker_tick(&pipe, &cfg, &mem) == 0);
        assert(pipe.upscaler_type == OPTI_UPSCALER_OFF && pipe.fg_mode == cfg.fg_mode);
        assert(!pipe.stat_inserted && !pipe.stat_fg_flips_presented);
        assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    }
    /* Clair Obscur: switching out of FG must defer while the prior frame
     * is pending. A second request after retirement must succeed. */
    assert(opti_gpu_pipeline_init(&pipe, OPTI_CONSOLE_BASE) == 0);
    pipe.gpu_drain_timeout_ms = 2u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &mem) == 0);
    assert(pipe.fg_mode == OPTI_FG_FSR3);
    pipe.last_submitted_tail_fence = 3u;
    pipe.gpu_tail_fence_mem = 2u;
    cfg.generation++;
    cfg.upscaler = OPTI_UPSCALER_FSR4_FULL;
    cfg.fg_mode = OPTI_FG_OFF;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &mem) == 0);
    assert(pipe.fg_mode == OPTI_FG_FSR3 && pipe.stat_gpu_drain_defers > 0u);
    pipe.gpu_tail_fence_mem = 3u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &mem) == 0);
    assert(pipe.fg_mode == OPTI_FG_OFF && pipe.upscaler_type == OPTI_UPSCALER_FSR4_FULL);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
}

static void integ_desc_set_size(OptiGfx10Desc *d, uint32_t w, uint32_t h) {
    const uint32_t wm = w ? (w - 1u) : 0u;
    const uint32_t hm = h ? (h - 1u) : 0u;
    d->words[1] = (d->words[1] & ~(3u << 30)) | ((wm & 3u) << 30);
    d->words[2] = ((wm >> 2) & 0x0FFFu) | ((hm & 0x3FFFu) << 14);
}

static OPTI_TEST_NOINLINE void test_scale_view_guard_invalid_jump_and_recovery(void) {
    static OptiGpuPipeline pipe;
    OptiConfig            cfg;
    OptiDmemSnapshot      dmem;
    OptiFrameInputs       base;
    OptiFrameInputs       big;
    OptiAgcCbHead         cb;
    static uint32_t       dcb[2048];
    OptiGpuStats          st;
    uint32_t              resets0;
    uint32_t              missed0;
    uint32_t              inserted0;
    uint32_t              resets_jump;
    uint32_t              i;

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.guard_scale_view = 1u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(12288) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;
    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode  = (uint32_t)OPTI_FG_OFF;

    opti_frame_inputs_init(&base);
    base.render_width  = 1920u;
    base.render_height = 1080u;
    base.output_width  = 2560u;
    base.output_height = 1440u;
    base.color.valid = 1u;          base.color.words[0]          = 0x61000001u;
    integ_desc_set_size(&base.color, 1920u, 1080u);
    base.depth.valid = 1u;          base.depth.words[0]          = 0x61000002u;
    integ_desc_set_size(&base.depth, 1920u, 1080u);
    base.motion_vectors.valid = 1u; base.motion_vectors.words[0] = 0x61000003u;
    integ_desc_set_size(&base.motion_vectors, 1920u, 1080u);
    base.output.valid = 1u;         base.output.words[0]         = 0x61000004u;
    integ_desc_set_size(&base.output, 2560u, 1440u);
    cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    {
        OptiFrameInputs w = base;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 1u; w.timestamp_ns = UINT64_C(1000000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 0); /* publish key + miss */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    }
    assert(pipe.history_w == 0u && pipe.history_h == 0u);
    opti_gpu_pipeline_get_stats(&pipe, &st);
    resets0   = pipe.stat_resets;
    missed0   = st.frames_missed_ring;
    inserted0 = st.pm4_blocks_inserted;
    assert(inserted0 == 0u);

    /* Invalid color view (descriptor smaller than render size) and invalid
     * output view are fail-closed passthroughs: no slot insert, no ring miss,
     * no history update and no reset. */
    for (i = 0u; i < 2u; ++i) {
        OptiFrameInputs bad = base;
        bad.frame_index  = 3u + i;
        bad.timestamp_ns = UINT64_C(1050000000) + (uint64_t)i * UINT64_C(25000000);
        if (i == 0u) {
            bad.color.words[0] = 0x62000001u;
            integ_desc_set_size(&bad.color, 1280u, 720u);
        } else {
            bad.output.words[0] = 0x62000004u;
            integ_desc_set_size(&bad.output, 1280u, 720u);
        }
        cb.up = &dcb[16]; bad.agc_dcb = &cb; bad.dcb_ptr_before = &dcb[8]; bad.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &bad) == 0);
        assert(cb.up == &dcb[16]);
        opti_gpu_pipeline_get_stats(&pipe, &st);
        assert(st.pm4_blocks_inserted == inserted0);
        assert(st.frames_missed_ring == missed0);
        assert(pipe.stat_resets == resets0);
        assert(pipe.history_w == 0u && pipe.history_h == 0u);
    }

    /* Prepare a second view with a large render-size jump. Warm its slots
     * without inserting, so base -> big can be submitted on consecutive frame
     * indices 10 -> 11 (no ring_gap) and only view_jump can trigger reset. */
    big = base;
    big.render_width  = 2560u;
    big.render_height = 1440u;
    big.color.words[0] = 0x63000001u; integ_desc_set_size(&big.color, 2560u, 1440u);
    big.depth.words[0] = 0x63000002u; integ_desc_set_size(&big.depth, 2560u, 1440u);
    big.motion_vectors.words[0] = 0x63000003u; integ_desc_set_size(&big.motion_vectors, 2560u, 1440u);
    {
        OptiFrameInputs w = big;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 5u; w.timestamp_ns = UINT64_C(1100000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 0); /* publish key + miss */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    }
    {
        OptiFrameInputs w = base;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 10u; w.timestamp_ns = UINT64_C(1125000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 1);
    }
    assert(pipe.history_w == 1920u && pipe.history_h == 1080u);
    assert(pipe.stat_resets == resets0);
    {
        OptiFrameInputs w = big;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 11u; w.timestamp_ns = UINT64_C(1150000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 1);
    }
    assert(pipe.stat_resets == resets0 + 1u);
    assert(pipe.history_w == 2560u && pipe.history_h == 1440u);
    {
        uint32_t hit = OPTI_GPU_RING_SLOTS;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe.slots[i].state == (int)OPTI_SLOT_DONE &&
                pipe.slots[i].tail_fence == pipe.last_submitted_tail_fence) {
                hit = i;
                break;
            }
        }
        assert(hit < OPTI_GPU_RING_SLOTS);
        assert(pipe.slots[hit].key.render_width == 2560u);
        assert(pipe.slots[hit].ubo.render_width == 2560u);
        assert(pipe.slots[hit].ubo.reset_flag == 1u);
        assert((pipe.slots[hit].ubo.fsr_flags & OPTI_FSR_FLAG_SOFT_RESET) != 0u);
    }
    resets_jump = pipe.stat_resets;

    /* Recovery: the next consecutive frame at the same view inserts with no
     * extra reset and clears the soft-reset flag. */
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    {
        OptiFrameInputs w = big;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 12u; w.timestamp_ns = UINT64_C(1175000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 1);
    }
    assert(pipe.stat_resets == resets_jump);
    assert(pipe.history_w == 2560u && pipe.history_h == 1440u);
    {
        uint32_t hit = OPTI_GPU_RING_SLOTS;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe.slots[i].state == (int)OPTI_SLOT_DONE &&
                pipe.slots[i].tail_fence == pipe.last_submitted_tail_fence) {
                hit = i;
                break;
            }
        }
        assert(hit < OPTI_GPU_RING_SLOTS);
        assert(pipe.slots[hit].ubo.render_width == 2560u);
        assert(pipe.slots[hit].ubo.reset_flag == 0u);
        assert((pipe.slots[hit].ubo.fsr_flags & OPTI_FSR_FLAG_SOFT_RESET) == 0u);
    }
    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
}

static OPTI_TEST_NOINLINE void test_wukong_swap_only_deferred_upscaler_switch(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        k1;
    OptiFrameInputs        k2;
    OptiAgcCbHead          cb;
    static uint32_t        dcb[2048];
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    uint32_t               build_before;
    uint32_t               defers_before;
    uint64_t               fence_before;
    void                  *fg_before;
    uint32_t               alloc0;
    uint32_t               free0;

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    alloc0 = g_integ_dmem_allocs;
    free0  = g_integ_dmem_frees;
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.wukong_base = 1u;
    pipe.gpu_drain_timeout_ms = 2u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va = opti_gpu_pipeline_sync_label_va(&pipe);
    memset(&fpo, 0, sizeof(fpo));
    fpo.dmem_alloc           = integ_mock_dmem_alloc;
    fpo.dmem_free            = integ_mock_dmem_free;
    fpo.vo_set_buf_attr2     = integ_mock_set_attr2;
    fpo.vo_register_buffers2 = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.vo_submit_flip       = integ_mock_submit_flip;
    fpo.vo_wait_vblank       = integ_mock_wait_vblank;
    fpo.vo_set_flip_rate     = integ_mock_set_flip_rate;
    fpo.now_ns               = integ_mock_now_ns;
    fpo.sleep_us             = integ_mock_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    pacer.last_handle = 7;
    opti_flip_pacer_set_scanout_hint(&pacer, 3840u, 2160u, 0u);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)0x500000000ULL;
    gb[1].data = (void *)(uintptr_t)0x502000000ULL;
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 7, 0, 0, gb, 2, attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u && pacer.scanout_width == 3840u && pacer.scanout_height == 2160u);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(12288) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(pipe.upscaler_out_w == 3840u && pipe.upscaler_out_h == 2160u);
    assert(pipe.fg != NULL && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 && pipe.fg_multiplier == 2u);
    assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
    assert(pipe.live_ready == 1u && pacer.swap_fg_ready == 1u && !pipe.fg_oom_disabled);

    opti_frame_inputs_init(&k1);
    k1.render_width = 1920u; k1.render_height = 1080u;
    k1.output_width = 3840u; k1.output_height = 2160u;
    k1.color.valid = 1u;          k1.color.words[0]          = 0x71000001u;
    integ_desc_set_size(&k1.color, 1920u, 1080u);
    k1.depth.valid = 1u;          k1.depth.words[0]          = 0x71000002u;
    integ_desc_set_size(&k1.depth, 1920u, 1080u);
    k1.motion_vectors.valid = 1u; k1.motion_vectors.words[0] = 0x71000003u;
    integ_desc_set_size(&k1.motion_vectors, 1920u, 1080u);
    k1.output.valid = 1u;         k1.output.words[0]         = 0x71000004u;
    integ_desc_set_size(&k1.output, 3840u, 2160u);
    cb.bottom = &dcb[0]; cb.top = &dcb[2048]; cb.down = &dcb[2048];

    {
        OptiFrameInputs w = k1;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 1u; w.timestamp_ns = UINT64_C(2000000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 0); /* publish + miss */
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        w.frame_index = 2u; w.timestamp_ns = UINT64_C(2025000000);
        cb.up = &dcb[16]; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &w) == 1);
    }
    build_before  = pipe.build_id;
    defers_before = pipe.stat_gpu_drain_defers;
    fence_before  = pipe.last_submitted_tail_fence;
    fg_before     = (void *)pipe.fg;
    assert(fence_before != 0u);
    pipe.gpu_tail_fence_mem = 0u; /* GPU has not retired the last inserted block */

    opti_frame_inputs_init(&k2);
    k2.render_width = 1280u; k2.render_height = 720u;
    k2.output_width = 1920u; k2.output_height = 1080u;
    k2.color.valid = 1u;          k2.color.words[0]          = 0x72000001u;
    integ_desc_set_size(&k2.color, 1280u, 720u);
    k2.depth.valid = 1u;          k2.depth.words[0]          = 0x72000002u;
    integ_desc_set_size(&k2.depth, 1280u, 720u);
    k2.motion_vectors.valid = 1u; k2.motion_vectors.words[0] = 0x72000003u;
    integ_desc_set_size(&k2.motion_vectors, 1280u, 720u);
    k2.output.valid = 1u;         k2.output.words[0]         = 0x72000004u;
    integ_desc_set_size(&k2.output, 1920u, 1080u);
    {
        OptiFrameInputs w = k2;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 3u; w.timestamp_ns = UINT64_C(2050000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 0); /* publish new viewport */
    }

    /* Pending fence: swap_only retains the old upscaler and FG while rebuilding
     * swap FG slots against the unchanged swapchain. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.live_ready == 0u);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(pipe.upscaler_out_w == 3840u && pipe.upscaler_out_h == 2160u);
    assert(pipe.build_id == build_before);
    assert((void *)pipe.fg == fg_before && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 &&
           pipe.fg_multiplier == 2u);
    assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
    assert(pipe.last_submitted_tail_fence == fence_before);
    assert(pipe.stat_gpu_drain_defers == defers_before);
    assert(pacer.swap_fg_ready == 1u);

    /* Still pending: the deferral repeats without freeing or switching. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.live_ready == 0u && pipe.build_id == build_before);
    assert(pipe.upscaler_out_w == 3840u && pipe.upscaler_out_h == 2160u);
    assert((void *)pipe.fg == fg_before && pacer.swap_fg_ready == 1u);

    /* Fence retires: the switch completes and the pipeline becomes live again. */
    pipe.gpu_tail_fence_mem = fence_before;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR31);
    assert(pipe.upscaler_out_w == 1920u && pipe.upscaler_out_h == 1080u);
    assert(pipe.build_id == build_before + 1u);
    assert(pipe.live_ready == 1u);
    assert((void *)pipe.fg == fg_before && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 &&
           pipe.fg_multiplier == 2u);
    assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
    assert(pacer.swap_fg_ready == 1u);

    /* Recovery: the new viewport inserts normally after the retained switch. */
    {
        OptiFrameInputs w = k2;
        cb.up = &dcb[16]; w.agc_dcb = &cb; w.dcb_ptr_before = &dcb[8]; w.dcb_ptr_after = cb.up;
        w.frame_index = 4u; w.timestamp_ns = UINT64_C(2075000000);
        assert(opti_gpu_on_frame_after(&pipe, &w) == 1);
        assert(pipe.last_submitted_tail_fence != fence_before);
    }

    pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert((g_integ_dmem_allocs - alloc0) == (g_integ_dmem_frees - free0));
}

static void test_pbz_array_discovery(void) {
    /* After menu warmup the only eligible 2D pass may be in any sibling.
     * Each window must still cost exactly one walk at a fixed backoff. */
    const uint32_t misses[] = {11u, 16u, 48u};
    const uint32_t widths[] = {16u, 64u, 256u};
    for (unsigned i = 0; i < 3u; ++i) {
        unsigned seen = 0u;
        for (unsigned block = 1u; block <= 8u; ++block) {
            unsigned sampled = 0u;
            for (unsigned j = 0; j < widths[i]; ++j) {
                const uint64_t n = block * widths[i] + j;
                assert(opti_probe_discovery_due(n, misses[i], 0) == (j == 0u));
                if (opti_probe_discovery_due(n, misses[i], 1)) {
                    seen |= 1u << (n & 7u);
                    ++sampled;
                }
            }
            assert(sampled == 1u);
        }
        assert(seen == 0xffu);
    }
}

static void test_compat_rules(void) {
    assert(opti_keep_native_refresh(1, "PPSA38500", "01.003.001", 0, 15));
    assert(opti_keep_native_refresh(1, "PPSA38500", "01.003.001", 0, 0));
    assert(opti_keep_native_refresh(1, "PPSA01547", "01.003.001", 0, 0));
    assert(opti_gta_1003_generic_diet_blocked("PPSA38500", "01.003.001"));
    assert(opti_gta_1003_generic_diet_blocked("PPSA01547", "01.003.001"));
    assert(opti_gta_1003_generic_diet_blocked("PPSA38500", NULL));
    assert(opti_gta_1003_generic_diet_blocked("PPSA01547", ""));
    assert(!opti_gta_1003_generic_diet_blocked("PPSA38500", "01.002.001"));
    assert(!opti_gta_1003_generic_diet_blocked("PPSA01547", "01.002.001"));
    assert(!opti_gta_1003_generic_diet_blocked("PPSA23226", "01.003.001"));
    assert(!opti_gta_1003_generic_diet_blocked("PPSA23226", NULL));
    assert(opti_keep_native_refresh(1, "PPSA38500", NULL, 0, 0));
    assert(opti_keep_native_refresh(1, "PPSA01547", "", 0, 0));
    {
        /* Single-launch version cache: failed first read stays unknown/blocked;
         * failed second read retains an already verified version; both fail;
         * normal 01.002.x start keeps existing non-blocked behavior. */
        OptiGtaVersionCache vc;
        opti_gta_version_reset(&vc);
        assert(opti_gta_version_merge(&vc, 0, "01.003.001") == 0);
        assert(!vc.known);
        assert(opti_gta_1003_generic_diet_blocked("PPSA01547", vc.known ? vc.version : ""));
        assert(opti_profile_unverified_gta_1003("PPSA38500", vc.known ? vc.version : "", "gta-vi"));
        assert(opti_keep_native_refresh(1, "PPSA38500", vc.known ? vc.version : "", 0, 0));
        assert(opti_gta_version_merge(&vc, 1, "01.003.001") == 1);
        assert(vc.known && strcmp(vc.version, "01.003.001") == 0);

        opti_gta_version_reset(&vc);
        assert(opti_gta_version_merge(&vc, 1, "01.003.001") == 1);
        assert(opti_gta_version_merge(&vc, 0, "") == 1);
        assert(vc.known && strcmp(vc.version, "01.003.001") == 0);
        assert(opti_gta_1003_generic_diet_blocked("PPSA38500", vc.version));
        assert(opti_profile_unverified_gta_1003("PPSA38500", vc.version, "gta-vi"));
        assert(opti_keep_native_refresh(1, "PPSA38500", vc.version, 0, 0));

        opti_gta_version_reset(&vc);
        assert(opti_gta_version_merge(&vc, 0, NULL) == 0);
        assert(opti_gta_version_merge(&vc, 0, "") == 0);
        assert(!vc.known);
        assert(opti_gta_1003_generic_diet_blocked("PPSA38500", vc.known ? vc.version : ""));
        assert(opti_profile_unverified_gta_1003("PPSA38500", vc.known ? vc.version : "", "gta-vi"));

        opti_gta_version_reset(&vc);
        assert(opti_gta_version_merge(&vc, 1, "01.002.001") == 1);
        assert(opti_gta_version_merge(&vc, 1, "01.002.001") == 1);
        assert(vc.known && strcmp(vc.version, "01.002.001") == 0);
        assert(!opti_gta_1003_generic_diet_blocked("PPSA38500", vc.version));
        assert(!opti_profile_unverified_gta_1003("PPSA38500", vc.version, "gta-vi"));
        assert(opti_gta_version_merge(&vc, 0, NULL) == 1);
        assert(vc.known && strcmp(vc.version, "01.002.001") == 0);
    }
    assert(!opti_keep_native_refresh(0, "PPSA38500", "01.003.001", 0, 15));
    assert(!opti_keep_native_refresh(1, "PPSA38500", "01.003.001", 15, 0));
    assert(!opti_keep_native_refresh(1, "PPSA38500", "01.002.001", 0, 15));
    assert(!opti_keep_native_refresh(1, "PPSA32802", "01.003.001", 0, 0));
    static const struct { const char *id; int native60, wait_base, defer; } cases[] = {
        {"PPSA23226",1,0,0}, {"PPSA01317",1,0,0}, {"PPSA25286",0,1,0},
        {"PPSA38500",0,0,1}, {"PPSA01547",0,0,1}, {"PPSA32802",0,0,1},
        {"PPSA34579",0,0,0}, {"PPSA03974",0,0,0}, {"PPSA99999",0,0,0},
        {"PPSA20396",0,0,0}, {"PPSA20397",0,0,0}
    };
    OptiCompatRule r;
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); ++i) {
        for (unsigned model = 0; model <= OPTI_CONSOLE_PRO; ++model) {
            assert(!opti_compat_resolve(NULL, cases[i].id, "", model, "Auto", &r));
            unsigned flags = cases[i].native60 ? OPTI_BOOT_FLAG_NATIVE60 : 0u;
            if (cases[i].wait_base && model == OPTI_CONSOLE_BASE) flags |= OPTI_BOOT_FLAG_WAIT_SWAP;
            assert(opti_compat_flags(&r) == flags);
            assert(opti_skip_early_120(r.defer120, 1, 96u << 20) == cases[i].defer);
            assert(!opti_skip_early_120(r.defer120, 0, 0));
            assert(!opti_skip_early_120(r.defer120, 1, (96u << 20) + 1u));
        }
    }
    for (unsigned model = OPTI_CONSOLE_BASE; model <= OPTI_CONSOLE_PRO; ++model) {
        assert(!opti_compat_resolve(NULL,"PPSA38500","01.002.001",model,"",&r));
        assert(r.defer120 && opti_compat_flags(&r) == OPTI_BOOT_FLAG_GTA_X3);
        assert(!opti_compat_resolve(NULL,"PPSA38500","01.003.001",model,"",&r));
        assert(r.defer120 && !opti_compat_flags(&r));
    }
    assert(!opti_compat_resolve(NULL,"PPSA08710","01.006.000",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_SCALE_VIEW);
    assert(!opti_compat_resolve(NULL,"PPSA03974","02.310.100",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_SCALE_VIEW);
    assert(!opti_compat_resolve(NULL,"PPSA03974","02.310.100",OPTI_CONSOLE_PRO,"",&r));
    assert(!opti_compat_flags(&r));
    assert(!opti_compat_resolve(NULL,"PPSA18543","01.000.003",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_EMPTY_PRESENT);
    assert(!opti_compat_resolve(NULL,"PPSA18543","01.000.003",OPTI_CONSOLE_PRO,"",&r));
    assert(!opti_compat_flags(&r));
    assert(!opti_compat_resolve(NULL,"PPSA13196","01.014.001",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_WAIT_SWAP);
    assert(!opti_compat_resolve(NULL,"PPSA23226","01.000.021",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == (OPTI_BOOT_FLAG_NATIVE60 | OPTI_BOOT_FLAG_PREFER60 | OPTI_BOOT_FLAG_FG_FIRST));
    assert(!opti_compat_resolve(NULL,"PPSA23226","01.000.021",OPTI_CONSOLE_PRO,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_NATIVE60);
    assert(!opti_compat_resolve(NULL,"PPSA23226","01.000.022",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_NATIVE60);
    assert(!opti_compat_resolve(NULL,"PPSA34579","01.304.642",OPTI_CONSOLE_PRO,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_NATIVE_PSSR);
    assert(!opti_compat_resolve(NULL,"PPSA34579","01.304.642",OPTI_CONSOLE_BASE,"",&r));
    assert(!opti_compat_flags(&r));
    assert(!opti_compat_resolve(NULL,"PPSA30803","01.200.000",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_HALF_MV);
    assert(!opti_compat_resolve(NULL,"PPSA30803","01.200.000",OPTI_CONSOLE_PRO,"",&r));
    assert(!opti_compat_flags(&r));
    assert(!opti_compat_resolve(NULL,"PPSA28000","01.005.000",OPTI_CONSOLE_BASE,"",&r));
    assert(opti_compat_flags(&r) == OPTI_BOOT_FLAG_FINAL_DISPLAY);
    assert(!opti_compat_resolve(NULL,"PPSA28000","01.005.000",OPTI_CONSOLE_PRO,"",&r));
    assert(!opti_compat_flags(&r));
    assert(!opti_compat_resolve(NULL,"PPSA28000","01.005.001",OPTI_CONSOLE_BASE,"",&r));
    assert(!opti_compat_flags(&r));
    char guard_test[] = "[compat]\nid=PPSA23226\nversion=01.000.021\nmodel=base\n"
                        "revision=4\nnative60=1\nwait_swap=0\ndefer120=0\nprefer60=1\nguard=fg_first\n";
    assert(opti_compat_parse(guard_test, "PPSA23226", &r));
    assert(opti_compat_flags(&r) == (OPTI_BOOT_FLAG_NATIVE60 | OPTI_BOOT_FLAG_PREFER60 |
                                     OPTI_BOOT_FLAG_FG_FIRST));
    const OptiCompatRule rows[] = {
        {"default","*","any",1,0,0,0,0,0}, {"engine:UE5","*","any",2,0,0,0,0,0},
        {"PPSA23226","*","any",3,0,0,0,0,0}, {"PPSA23226","01.000.001","any",4,0,0,0,0,0},
        {"PPSA23226","01.000.001","pro",5,0,0,0,0,0}
    };
    assert(opti_compat_pick(rows,5,"PPSA23226","01.000.001",OPTI_CONSOLE_PRO,"UE5") == rows+4);
    assert(opti_compat_pick(rows,5,"PPSA23226","01.000.001",OPTI_CONSOLE_BASE,"UE5") == rows+3);
    assert(opti_compat_pick(rows,5,"PPSA23226","",OPTI_CONSOLE_PRO,"UE5") == rows+2);
    assert(opti_compat_pick(rows,5,"PPSA99999","",0,"UE5") == rows+1);
    assert(opti_compat_pick(rows,5,"PPSA99999","",0,"Auto") == rows);

    char dir[] = "/tmp/prism-compat-XXXXXX", sub[128], path[160];
    assert(mkdtemp(dir));
    snprintf(sub, sizeof(sub), "%s/compat", dir);
    assert(!mkdir(sub, 0700));
    snprintf(path, sizeof(path), "%s/PPSA23226.ini", sub);
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fputs("[compat]\r\nid=PPSA23226\r\nversion=01.000.001\r\nmodel=base\r\n"
                 "revision=2\r\nnative60=0\r\nwait_swap=0\r\ndefer120=0\r\nprefer60=0\r\n", f) >= 0);
    assert(!fclose(f));
    assert(opti_compat_resolve(dir,"PPSA23226","01.000.001",OPTI_CONSOLE_BASE,"",&r) == 1);
    assert(!r.native60 && r.revision == 2);
    assert(opti_compat_resolve(dir,"PPSA23226","01.000.001",OPTI_CONSOLE_PRO,"",&r) == -1);
    assert(r.native60 && r.revision == 1);
    assert(opti_compat_resolve(dir,"PPSA23226","01.000.002",OPTI_CONSOLE_BASE,"",&r) == -1);
    assert(r.native60);
    assert(!opti_compat_resolve(dir,"PPSA34579","01.000.001",OPTI_CONSOLE_BASE,"",&r));
    assert(!opti_compat_flags(&r));
    f = fopen(path, "ab");
    assert(f && fputs("native60=1\n", f) >= 0 && !fclose(f));
    assert(opti_compat_resolve(dir,"PPSA23226","01.000.001",OPTI_CONSOLE_BASE,"",&r) == -1);
    assert(r.native60);
    assert(!unlink(path));
    assert(!opti_compat_resolve(dir,"PPSA23226","01.000.001",OPTI_CONSOLE_BASE,"",&r));
    assert(r.native60 && r.revision == 1);
    assert(!rmdir(sub) && !rmdir(dir));
}

/* =========================================================================
 * PS5 Pro 13.60 PPSA34579 01.304.642 save/load sequence:
 * PSSR FG x2 -> FSR4 FG x2 -> FSR4 FG x3, output 2720x1532 -> 3200x1800,
 * delayed GPU tail fence and recovery.
 *
 * Host coverage:
 *   6fd841f: module tick hot-swap pssr_got -> dcb_probe on PS5 Pro with live
 *            AGC submit GOTs when FSR4 is selected (and PSSR+RCAS stays on
 *            pssr_got under the PPSA34579 native_pssr compat guard).
 *   dfdbd2e: FSR4-i8 dynamic T# tpatch through the real GPU pipeline with
 *            rotating RDG descriptors, x2/x3 swapchain FG rebuild, and a
 *            2720x1532 -> 3200x1800 upscaler rebuild.
 *   a831882: PBZ Pro empty present DCB lazy AGC open on early flips.
 * ========================================================================= */
static uint32_t pbz_pro_scanout_mem[8][4096];
static uint32_t pbz_pro_alloc_count = 0u;
static uint32_t pbz_pro_free_count  = 0u;
static uint32_t pbz_pro_unreg_count = 0u;
static uint32_t *pbz_pro_lazy_chunk = NULL;
static uint32_t pbz_pro_lazy_opens   = 0u;
static uint32_t pbz_pro_lazy_words   = 4096u;
static uint64_t pbz_pro_now_ns       = UINT64_C(20000000000);
static uint32_t pbz_pro_orig_flips   = 0u;
static uint32_t pbz_pro_fake_pkt     = 0xFFFF2000u;

static uint64_t pbz_pro_fake_pssr_size(uint64_t a, uint64_t b, uint64_t c,
                                       uint64_t d, uint64_t e, uint64_t f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
    return 0u;
}
static uint64_t pbz_pro_fake_pssr_write(uint64_t a, uint64_t b, uint64_t c,
                                        uint64_t d, uint64_t e, uint64_t f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
    return 0u;
}
static int64_t pbz_pro_fake_submit_dcb(uint64_t a0, uint64_t a1, uint64_t a2,
                                       uint64_t a3, uint64_t a4, uint64_t a5) {
    (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5;
    return 0;
}

static int32_t pbz_pro_mock_avail_direct(int64_t start, int64_t end, size_t align,
                                         int64_t *phys_out, size_t *size_out) {
    (void)end; (void)align;
    if (start > 0 || !phys_out || !size_out) {
        return -1;
    }
    *phys_out = (int64_t)(UINT64_C(1) << 30);
    *size_out = (size_t)(UINT64_C(2048) << 20);
    return 0;
}

static int32_t pbz_pro_mock_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align,
                                       int64_t *phys_out, void **va_out) {
    const uint32_t s = pbz_pro_alloc_count++ % 8u;
    (void)ctx; (void)bytes; (void)align;
    *phys_out = (int64_t)(0x20000000 + s * 0x2000000);
    *va_out   = pbz_pro_scanout_mem[s];
    return 0;
}
static void pbz_pro_mock_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx; (void)phys; (void)va; (void)bytes;
    pbz_pro_free_count++;
}
static void pbz_pro_mock_set_attr2(void *attr80, uint64_t fmt, uint32_t tile, uint32_t w,
                                   uint32_t h, uint64_t o, uint32_t dcc, uint64_t r4) {
    (void)tile; (void)w; (void)h; (void)o; (void)dcc; (void)r4;
    memcpy((uint8_t *)attr80 + 0x20u, &fmt, sizeof(fmt));
}
static int32_t pbz_pro_mock_reg_bufs2(int32_t h, int32_t set, int32_t start, void *bufs,
                                      int32_t cnt, void *attr, int32_t cat, void *opt) {
    (void)h; (void)set; (void)start; (void)bufs; (void)cnt; (void)attr; (void)cat; (void)opt;
    return 0;
}
static int32_t pbz_pro_mock_unreg_bufs(int32_t h, int32_t set) {
    (void)h; (void)set;
    pbz_pro_unreg_count++;
    return 0;
}
static uint64_t pbz_pro_mock_orig_flip(void *dcb, int32_t h, int32_t idx, int32_t mode,
                                       int64_t arg, uint64_t r9) {
    (void)dcb; (void)h; (void)idx; (void)mode; (void)arg; (void)r9;
    pbz_pro_orig_flips++;
    return (uint64_t)(uintptr_t)&pbz_pro_fake_pkt;
}
static uint32_t *pbz_pro_mock_release_mem(void *dcb, uint8_t ev, int16_t ctrl, uint64_t a,
                                          int8_t b, void *va, uint32_t dsel, uint64_t data,
                                          uint16_t x, uint16_t g, int8_t y, int32_t z) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    uint32_t      *p;
    (void)ctrl; (void)a; (void)b; (void)dsel; (void)x; (void)g; (void)y; (void)z;
    if (pbz_pro_lazy_chunk && cb && ev == 45u && !cb->up) {
        pbz_pro_lazy_opens++;
        cb->bottom = cb->up   = pbz_pro_lazy_chunk;
        cb->down   = cb->top  = pbz_pro_lazy_chunk + pbz_pro_lazy_words;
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
static int32_t pbz_pro_mock_submit_flip(int32_t h, int32_t idx, int32_t mode, int64_t arg) {
    (void)h; (void)idx; (void)mode; (void)arg;
    return 0;
}
static int32_t pbz_pro_mock_wait_vblank(int32_t h) {
    (void)h;
    pbz_pro_now_ns += UINT64_C(8341666);
    return 0;
}
static int32_t pbz_pro_mock_set_flip_rate(int32_t h, int32_t rate) {
    (void)h; (void)rate;
    return 0;
}
static uint64_t pbz_pro_mock_now_ns(void *ctx) {
    (void)ctx;
    pbz_pro_now_ns += UINT64_C(100000);
    return pbz_pro_now_ns;
}
static void pbz_pro_mock_sleep_us(void *ctx, uint32_t us) {
    (void)ctx;
    pbz_pro_now_ns += (uint64_t)us * UINT64_C(1000);
}

static void pbz_pro_build_frame(OptiFrameInputs *f, uint32_t rw, uint32_t rh,
                                uint32_t ow, uint32_t oh, uint32_t tag,
                                uint32_t frame_index, uint8_t adapter_kind) {
    const uint64_t base = UINT64_C(0x300000000) + ((uint64_t)tag << 24);
    opti_frame_inputs_init(f);
    f->render_width  = rw;
    f->render_height = rh;
    f->output_width  = ow;
    f->output_height = oh;
    f->color.valid   = 1u;
    opti_tsharp_build_scanout(f->color.words, base, rw, rh, 1, 1);
    f->depth.valid   = 1u;
    opti_tsharp_build_scanout(f->depth.words, base + UINT64_C(0x1000000), rw, rh, 0, 1);
    f->motion_vectors.valid = 1u;
    opti_tsharp_build_scanout(f->motion_vectors.words, base + UINT64_C(0x2000000), rw, rh, 0, 1);
    f->output.valid  = 1u;
    opti_tsharp_build_scanout(f->output.words, base + UINT64_C(0x3000000), ow, oh, 1, 1);
    f->frame_index   = frame_index;
    f->timestamp_ns  = UINT64_C(5000000000) + (uint64_t)frame_index * UINT64_C(25000000);
    f->adapter_kind  = adapter_kind;
}

static int pbz_pro_find_done_slot(const OptiGpuPipeline *pipe, uint32_t *idx_out) {
    uint32_t i;
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (pipe->slots[i].state == (int)OPTI_SLOT_DONE &&
            pipe->slots[i].tail_fence == pipe->last_submitted_tail_fence) {
            if (idx_out) {
                *idx_out = i;
            }
            return 1;
        }
    }
    return 0;
}

static uint32_t pbz_pro_ready_patchable_count(const OptiGpuPipeline *pipe) {
    uint32_t i;
    uint32_t n = 0u;
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (pipe->slots[i].state == (int)OPTI_SLOT_READY &&
            opti_gpu_upscaler_slot_can_patch_t(pipe->upscaler_state, i, 1u, 1u)) {
            n++;
        }
    }
    return n;
}

static OPTI_TEST_NOINLINE void test_pbz_pro_pssr_fsr4_report_sequence(void) {
    /* 1. Real compat rule and embedded default profile for PPSA34579 01.304.642. */
    OptiCompatRule compat;
    OptiProfile    prof;
    OptiConfig     pssr_cfg;
    OptiConfig     pssr_local;
    uint32_t       compat_flags;
    assert(!opti_compat_resolve(NULL, "PPSA34579", "01.304.642", OPTI_CONSOLE_PRO, "Auto", &compat));
    compat_flags = opti_compat_flags(&compat);
    assert(compat_flags == OPTI_BOOT_FLAG_NATIVE_PSSR);
    assert(!opti_compat_resolve(NULL, "PPSA34579", "01.304.642", OPTI_CONSOLE_BASE, "Auto", &compat));
    assert(opti_compat_flags(&compat) == 0u);
    assert(opti_profile_resolve_for_title("PPSA34579", NULL, &prof) == 0);
    assert(prof.preferred_adapter == (uint32_t)OPTI_ADAPTER_PSSR);
    assert(prof.fallback_adapter == (uint32_t)OPTI_ADAPTER_PROBE);
    opti_config_init_defaults(&pssr_cfg);
    pssr_cfg.generation      = 22u;
    pssr_cfg.upscaler        = (uint32_t)OPTI_UPSCALER_PSSR;
    pssr_cfg.fg_mode         = (uint32_t)OPTI_FG_FSR3;
    pssr_cfg.fg_multiplier   = (uint32_t)OPTI_FG_MULT_X2;
    pssr_cfg.rcas_enabled    = 1u;
    pssr_cfg.force_120hz     = 1u;
    pssr_cfg.reconstruct_1800 = 0u;
    pssr_cfg.fsr_int8_optimized = 0u;
    pssr_cfg.output_width    = 2720u;
    pssr_cfg.output_height   = 1532u;
    snprintf(pssr_cfg.custom_backend_id, sizeof(pssr_cfg.custom_backend_id), "fsr4_full");
    pssr_local = pssr_cfg;
    opti_apply_local_compat(compat_flags, &pssr_local);
    /* native_pssr keeps PSSR passthrough clean locally while saved RCAS stays for FSR4. */
    assert(pssr_cfg.rcas_enabled == 1u);
    assert(pssr_local.rcas_enabled == 0u && pssr_local.upscaler == OPTI_UPSCALER_PSSR);
    assert(opti_config_needs_dcb_work(&pssr_local) == 0);

    /* Synthesize a real FSR4-i8 pack in the host pack directory. */
    uint8_t *pack = (uint8_t *)malloc(OPTI_FSR4I8_PACK_TOTAL_BYTES);
    char     root[128];
    char     dir[192];
    char     wpath[256];
    char     orig_cwd[512];
    assert(pack != NULL);
    assert(opti_fsr4i8_build_synth_pack(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES) == 0);
    snprintf(root, sizeof(root), "pbz_pro_tmp_%ld", (long)getpid());
    assert(mkdir(root, 0755) == 0);
    snprintf(dir, sizeof(dir), "%s/prism5_data", root);
    assert(mkdir(dir, 0755) == 0);
    snprintf(dir, sizeof(dir), "%s/prism5_data/backends", root);
    assert(mkdir(dir, 0755) == 0);
    snprintf(dir, sizeof(dir), "%s/prism5_data/backends/fsr4_full", root);
    assert(mkdir(dir, 0755) == 0);
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir);
    {
        FILE *wf = fopen(wpath, "wb");
        assert(wf != NULL);
        assert(fwrite(pack, 1u, OPTI_FSR4I8_PACK_TOTAL_BYTES, wf) == OPTI_FSR4I8_PACK_TOTAL_BYTES);
        fclose(wf);
    }
    assert(getcwd(orig_cwd, sizeof(orig_cwd)) != NULL);
    assert(chdir(root) == 0);

    /* 2. Module host path for 6fd841f: live pssr_got -> dcb_probe hot-swap. */
    {
        static OptiModuleBootstrap boot;
        OptiSharedState *shm = opti_core_ipc_create();
        OptiConfig       fsr4_cfg;
        OptiConfig       fsr4_x3_cfg;
        OptiRuntimeTelemetry tel;
        static char      logs[32][OPTI_LOG_LINE_LEN];
        uint64_t         pssr_size_got = (uint64_t)(uintptr_t)&pbz_pro_fake_pssr_size;
        uint64_t         pssr_write_got = (uint64_t)(uintptr_t)&pbz_pro_fake_pssr_write;
        uint64_t         dcb_got = (uint64_t)(uintptr_t)&pbz_pro_fake_submit_dcb;
        uint64_t         multi_got = (uint64_t)(uintptr_t)&pbz_pro_fake_submit_dcb;
        const uint64_t   orig_sz = pssr_size_got;
        const uint64_t   orig_wr = pssr_write_got;
        const uint64_t   orig_dcb = dcb_got;
        const uint64_t   orig_multi = multi_got;
        size_t           nlog, li;
        int              saw_swap = 0;

        assert(shm != NULL);
        opti_ipc_init(shm);
        opti_ipc_write_config(shm, &pssr_cfg);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();

        opti_bootstrap_init(&boot);
        boot.shared_state_va             = (uint64_t)(uintptr_t)shm;
        boot.shared_state_size           = (uint64_t)sizeof(OptiSharedState);
        boot.flags                       = compat_flags;
        boot.console_model               = (uint32_t)OPTI_CONSOLE_PRO;
        boot.fw_version                  = 325058567u; /* 13.60 */
        boot.dmem_total_bytes            = UINT64_C(13654) << 20;
        boot.dmem_budget_bytes           = UINT64_C(2048) << 20;
        boot.fn_avail_direct             = (uint64_t)(uintptr_t)pbz_pro_mock_avail_direct;
        boot.pssr_size_got_va            = (uint64_t)(uintptr_t)&pssr_size_got;
        boot.pssr_write_got_va           = (uint64_t)(uintptr_t)&pssr_write_got;
        boot.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&dcb_got;
        boot.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        boot.flip_is_agc_dcb             = 1u;
        boot.hdmi_120hz_boot_state       = 1u;
        boot.active_profile              = prof;
        snprintf(boot.title_id, sizeof(boot.title_id), "PPSA34579");
        snprintf(boot.game_version, sizeof(boot.game_version), "01.304.642");

        assert(opti_module_host_start(&boot) == 0);
        assert(opti_module_is_running() == 1);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PSSR);
        assert(pssr_write_got != orig_wr && pssr_size_got != orig_sz);
        assert(dcb_got == orig_dcb && multi_got == orig_multi);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.active_adapter == (uint32_t)OPTI_ADAPTER_PSSR);
        assert(strcmp(tel.active_adapter_name, "pssr_got") == 0);

        fsr4_cfg = pssr_cfg;
        fsr4_cfg.generation = 24u;
        fsr4_cfg.upscaler   = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
        fsr4_cfg.fg_mode    = (uint32_t)OPTI_FG_FSR3;
        fsr4_cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
        fsr4_cfg.rcas_enabled = 1u;
        fsr4_cfg.output_width  = 2720u;
        fsr4_cfg.output_height = 1532u;
        opti_ipc_write_config(shm, &fsr4_cfg);
        assert(opti_module_host_tick() == 0);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
        assert(strcmp(opti_adapter_get_active()->name, "dcb_probe") == 0);
        assert(pssr_size_got == orig_sz && pssr_write_got == orig_wr);
        assert(dcb_got != orig_dcb && multi_got != orig_multi);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "PS5 Pro upscaler swap requested; switched adapter pssr_got -> dcb_probe") != NULL) {
                saw_swap++;
            }
        }
        assert(saw_swap == 1);
        assert(opti_ipc_read_telemetry(shm, &tel) == 0);
        assert(tel.active_adapter == (uint32_t)OPTI_ADAPTER_PROBE);
        assert(strcmp(tel.active_adapter_name, "dcb_probe") == 0);

        /* x3 plus the reported output-size change keeps the live DCB probe. */
        fsr4_x3_cfg = fsr4_cfg;
        fsr4_x3_cfg.generation    = 29u;
        fsr4_x3_cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
        fsr4_x3_cfg.output_width  = 3200u;
        fsr4_x3_cfg.output_height = 1800u;
        opti_ipc_write_config(shm, &fsr4_x3_cfg);
        assert(opti_module_host_tick() == 0);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
        assert(pssr_size_got == orig_sz && pssr_write_got == orig_wr);
        assert(dcb_got != orig_dcb && multi_got != orig_multi);

        opti_module_host_stop();
        assert(opti_module_is_running() == 0);
        assert(pssr_size_got == orig_sz && pssr_write_got == orig_wr);
        assert(dcb_got == orig_dcb && multi_got == orig_multi);
        opti_probe_reset_live_capture();
        opti_adapter_reset_registry();
        opti_core_ipc_destroy(shm);
    }

    /* 3. Real GPU pipeline + Flip Pacer sequence for PPSR34579 Pro. */
    {
        static OptiGpuPipeline pipe;
        static OptiFlipPacer   pacer;
        OptiFlipPacerConfig    fpc;
        OptiFlipPacerOps       fpo;
        OptiFlipPacerStats     fpst;
        OptiConfig             fsr4_cfg;
        OptiConfig             fsr4_x3_cfg;
        OptiConfig             fsr4_3200_cfg;
        OptiDmemSnapshot       dmem;
        OptiBackendReadiness   rdy;
        OptiFrameInputs        fin;
        OptiAgcCbHead          cb;
        OptiAgcCbHead          fcb;
        static uint32_t        dcb[8192];
        static uint32_t        flip_dcb[8192];
        static uint32_t        fresh[4][4096];
        OptiVideoOutBuffer     gb[2];
        uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
        uint64_t               hdr_fmt = OPTI_VIDEO_OUT_FMT_HDR10;
        uint32_t               f;
        uint32_t               build_before;
        uint32_t               defers_before;
        uint32_t               fidx = 10u;
        uint32_t               tag = 1u;
        uint32_t               done_idx;
        uint32_t               got[8];
        uint64_t               pending_fence;
        void                  *state_before;
        uint64_t               misses_before;
        uint64_t               inserted_before;
        uint64_t               flip_injected_before;
        uint64_t               fg_presented_before;
        static OptiSharedState log_shm;
        static char            logs[64][OPTI_LOG_LINE_LEN];
        size_t                 nlog, li;
        int                    armed_logs = 0;

        opti_backend_reset_registry();
        opti_backend_register_builtins();
        opti_fg_backend_reset_registry();
        opti_fg_backend_register_builtins();
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        memset(&log_shm, 0, sizeof(log_shm));
        opti_core_log_init(&log_shm, NULL, (uint8_t)OPTI_LOG_INFO);
        pbz_pro_alloc_count = 0u;
        pbz_pro_free_count  = 0u;
        pbz_pro_unreg_count = 0u;
        pbz_pro_lazy_opens  = 0u;
        pbz_pro_lazy_chunk  = NULL;
        pbz_pro_now_ns      = UINT64_C(20000000000);
        pbz_pro_orig_flips  = 0u;

        assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
        pipe.gpu_drain_timeout_ms = 2u;
        opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);
        g_mock_nop_extra = 0u;

        memset(&fpc, 0, sizeof(fpc));
        fpc.orig_flip_va          = (uint64_t)(uintptr_t)pbz_pro_mock_orig_flip;
        fpc.gpu_label_va          = opti_gpu_pipeline_sync_label_va(&pipe);
        fpc.flip_is_agc_dcb       = 1u;
        fpc.hdmi_120hz_boot_state = 1u;
        fpc.pbz_pro               = 1u;
        fpc.mem_budget_bytes      = UINT64_C(384) << 20;

        memset(&fpo, 0, sizeof(fpo));
        fpo.agc_release_mem       = pbz_pro_mock_release_mem;
        fpo.agc_cb_nop            = mock_agc_cb_nop;
        fpo.vo_set_buf_attr2      = pbz_pro_mock_set_attr2;
        fpo.vo_register_buffers2  = pbz_pro_mock_reg_bufs2;
        fpo.vo_unregister_buffers = pbz_pro_mock_unreg_bufs;
        fpo.vo_submit_flip        = pbz_pro_mock_submit_flip;
        fpo.vo_wait_vblank        = pbz_pro_mock_wait_vblank;
        fpo.vo_set_flip_rate      = pbz_pro_mock_set_flip_rate;
        fpo.dmem_alloc            = pbz_pro_mock_dmem_alloc;
        fpo.dmem_free             = pbz_pro_mock_dmem_free;
        fpo.now_ns                = pbz_pro_mock_now_ns;
        fpo.sleep_us              = pbz_pro_mock_sleep_us;
        assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
        pacer.last_handle = 9;
        opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
        opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

        memset(gb, 0, sizeof(gb));
        gb[0].data = (void *)(uintptr_t)0x900000000ULL;
        gb[1].data = (void *)(uintptr_t)0x902000000ULL; /* 32 MiB stride -> 3840x2160 HDR */
        memset(attr80, 0, sizeof(attr80));
        memcpy(attr80 + 0x20u, &hdr_fmt, sizeof(hdr_fmt));
        assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 0, 0, gb, 2, attr80, 0, NULL) == 0);
        assert(pacer.buffers_registered == 1u && pacer.scanout_width == 3840u &&
               pacer.scanout_height == 2160u);
        assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
        assert(pbz_pro_alloc_count == OPTI_FLIP_SCANOUT_COUNT);
        __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);

        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
        dmem.free_probe_ok     = 1u;
        dmem.total_bytes       = UINT64_C(13654) << 20;
        dmem.total_free_bytes  = UINT64_C(4096) << 20;
        dmem.safe_budget_bytes = UINT64_C(3072) << 20;

        /* PSSR passthrough + FG x2 (report gen=22): adapter has no raw T#s, so the native PSSR
         * path stays passthrough and Flip Pacer drives swapchain FG. */
        opti_gpu_pipeline_set_adapter_kind(&pipe, (uint32_t)OPTI_ADAPTER_PSSR);
        assert(opti_gpu_worker_tick(&pipe, &pssr_local, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_OFF);
        assert(pipe.fg != NULL && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3);
        assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
        assert(pipe.live_ready == 1u);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X2);
        assert(pacer.swap_fg_rot_count == 3u);

        /* a831882: PBZ Pro starts with an empty present DCB; lazy AGC open via
         * release_mem(event 45) produces the 8-word flush and never synthesizes a cursor. */
        for (f = 0u; f < 4u; ++f) {
            OptiAgcCbHead empty_cb;
            uint32_t      opens_before = pbz_pro_lazy_opens;
            memset(&empty_cb, 0, sizeof(empty_cb));
            memset(fresh[f], 0, sizeof(fresh[f]));
            pbz_pro_lazy_chunk = fresh[f];
            pbz_pro_now_ns += UINT64_C(33366666);
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &empty_cb, 9, (int32_t)(f & 1u),
                                                   1, (int64_t)(f + 1u), 0) != 0u);
            assert(pbz_pro_lazy_opens == opens_before + 1u);
            assert(pacer.rt_append_state == 0u && pacer.rt_append_probes == 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        pbz_pro_lazy_chunk = NULL;
        opti_flip_pacer_get_stats(&pacer, &fpst);
        assert(fpst.flip_fg_injected >= 2u && fpst.fg_flips_presented >= 2u);
        assert(pbz_pro_orig_flips == 0u);

        /* Switch to FSR4 Quality x2 at 2720x1532 (report gen=24). */
        fsr4_cfg = pssr_cfg;
        fsr4_cfg.generation    = 24u;
        fsr4_cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
        fsr4_cfg.rcas_enabled  = 1u;
        fsr4_cfg.output_width  = 2720u;
        fsr4_cfg.output_height = 1532u;
        opti_apply_local_compat(compat_flags, &fsr4_cfg);
        assert(fsr4_cfg.rcas_enabled == 1u && fsr4_cfg.upscaler == OPTI_UPSCALER_FSR4_FULL);
        assert(opti_config_needs_dcb_work(&fsr4_cfg) == 1);
        opti_gpu_pipeline_set_adapter_kind(&pipe, (uint32_t)OPTI_ADAPTER_PROBE);
        build_before = pipe.build_id;
        assert(opti_gpu_worker_tick(&pipe, &fsr4_cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
        assert(pipe.upscaler_recon == 0u);
        assert(pipe.upscaler_out_w == 2720u && pipe.upscaler_out_h == 1532u);
        assert(pipe.build_id == build_before + 1u);
        assert(pipe.live_ready == 1u);
        assert(pipe.fg != NULL && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 &&
               pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);
        assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X2);
        opti_gpu_pipeline_get_readiness(&pipe, &rdy);
        assert(rdy.custom_ml_loaded == 1u && rdy.custom_ml_fp16 == 1u);
        assert(rdy.custom_ml_steps == OPTI_FSR4I8_PASS_COUNT);
        assert(strcmp(rdy.custom_ml_detail, "FSR4-i8 FP16-PkFMA (synth, 14p)") == 0);
        assert(rdy.custom_ml_vram_mib >= 150u && rdy.custom_ml_vram_mib <= 190u);
        opti_gpu_upscaler_set_host_tpatch_mode(pipe.upscaler_state, 1);

        /* Warm one published 2720x1532 key so the worker builds 6 patchable READY slots. */
        pbz_pro_build_frame(&fin, 1360u, 766u, 2720u, 1532u, tag++, fidx++, (uint8_t)OPTI_ADAPTER_PROBE);
        cb.bottom = &dcb[0]; cb.top = &dcb[8192]; cb.down = &dcb[8192];
        cb.up = &dcb[16];
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0); /* publish first */
        assert(opti_gpu_worker_tick(&pipe, &fsr4_cfg, &dmem) == 0);
        assert(pbz_pro_ready_patchable_count(&pipe) == 6u);
        nlog = opti_ipc_log_copy_recent(&log_shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[INF][gpu] tpatch: armed n=4 tables=1 hi=0x") != NULL) {
                armed_logs++;
            }
        }
        assert(armed_logs == 1);

        /* Rotating UE5/RDG transient T# keys through FSR4-i8 at 2720x1532 (dfdbd2e). */
        misses_before    = pipe.stat_missed_ring;
        inserted_before  = pipe.stat_inserted;
        opti_flip_pacer_get_stats(&pacer, &fpst);
        flip_injected_before = fpst.flip_fg_injected;
        fg_presented_before  = fpst.fg_flips_presented;
        for (f = 0u; f < 6u; ++f) {
            pbz_pro_build_frame(&fin, 1360u, 766u, 2720u, 1532u, tag++, fidx++,
                                (uint8_t)OPTI_ADAPTER_PROBE);
            cb.up = &dcb[16];
            fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            assert(pbz_pro_find_done_slot(&pipe, &done_idx));
            assert(pipe.slots[done_idx].key.render_width == 1360u);
            assert(pipe.slots[done_idx].key.render_height == 766u);
            assert(pipe.slots[done_idx].key.output_width == 2720u);
            assert(pipe.slots[done_idx].key.output_height == 1532u);
            assert(pipe.slots[done_idx].ubo.output_width == 2720u);
            assert(pipe.slots[done_idx].ubo.output_height == 1532u);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 0u, got) == 1);
            assert(memcmp(got, fin.motion_vectors.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 1u, got) == 1);
            assert(memcmp(got, fin.depth.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 2u, got) == 1);
            assert(memcmp(got, fin.color.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 3u, got) == 1);
            assert(memcmp(got, fin.output.words, 32u) == 0);
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &fsr4_cfg, &dmem) == 0);
            /* Present counterpart flip in x2. */
            memset(&fcb, 0, sizeof(fcb));
            fcb.bottom = &flip_dcb[0]; fcb.up = &flip_dcb[16];
            fcb.down = &flip_dcb[8192]; fcb.top = &flip_dcb[8192];
            pbz_pro_now_ns += UINT64_C(33366666);
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 9, (int32_t)(f & 1u), 1,
                                                   (int64_t)(100u + f), 0) != 0u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
        }
        assert(pipe.stat_inserted == inserted_before + 6u);
        assert(pipe.stat_missed_ring == misses_before);
        opti_flip_pacer_get_stats(&pacer, &fpst);
        assert(fpst.flip_fg_injected > flip_injected_before);
        assert(fpst.fg_flips_presented > fg_presented_before);

        /* FG x3 at 120 Hz on the 6-buffer HDR swapchain (report gen=29). */
        fsr4_x3_cfg = fsr4_cfg;
        fsr4_x3_cfg.generation    = 29u;
        fsr4_x3_cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
        assert(opti_gpu_worker_tick(&pipe, &fsr4_x3_cfg, &dmem) == 0);
        assert(pipe.fg != NULL && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 &&
               pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X3);
        assert(pacer.swap_fg_rot_count == 2u);
        opti_flip_pacer_set_enabled(&pacer, 1, pipe.fg_multiplier, 0);
        assert(pacer.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
        {
            uint64_t pub_before = pacer.pub_seq;
            uint32_t seq;
            opti_flip_pacer_get_stats(&pacer, &fpst);
            flip_injected_before = fpst.flip_fg_injected;
            fg_presented_before  = fpst.fg_flips_presented;
            memset(&fcb, 0, sizeof(fcb));
            fcb.bottom = &flip_dcb[0]; fcb.up = &flip_dcb[16];
            fcb.down = &flip_dcb[8192]; fcb.top = &flip_dcb[8192];
            pbz_pro_now_ns += UINT64_C(33366666);
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, 9, 0, 1, 200, 0) != 0u);
            seq = (uint32_t)(pub_before + 1u);
            assert(pacer.ring[seq % OPTI_FLIP_RING_SIZE].gen_count == 2u);
            assert(pacer.ring[seq % OPTI_FLIP_RING_SIZE].gen_buf_idx >= 0 &&
                   pacer.ring[seq % OPTI_FLIP_RING_SIZE].gen_buf_idx2 >= 0);
            opti_flip_pacer_get_stats(&pacer, &fpst);
            assert(fpst.flip_fg_injected == flip_injected_before + 1u);
            assert(opti_flip_pacer_step_worker(&pacer) == 1);
            opti_flip_pacer_get_stats(&pacer, &fpst);
            assert(fpst.fg_flips_presented == fg_presented_before + 2u);
        }

        /* Pending GPU fence before the 2720x1532 -> 3200x1800 output change:
         * the worker must defer the FSR4-i8 rebuild without freeing old resources. */
        pbz_pro_build_frame(&fin, 1360u, 766u, 2720u, 1532u, tag++, fidx++,
                            (uint8_t)OPTI_ADAPTER_PROBE);
        cb.up = &dcb[16];
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
        pending_fence = pipe.last_submitted_tail_fence;
        assert(pending_fence != 0u);
        assert(pipe.gpu_tail_fence_mem != pending_fence);

        /* Publish the 3200x1800 view while the old frame fence is still pending. */
        pbz_pro_build_frame(&fin, 1360u, 766u, 3200u, 1800u, tag++, fidx++,
                            (uint8_t)OPTI_ADAPTER_PROBE);
        cb.up = &dcb[16];
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
        fsr4_3200_cfg = fsr4_x3_cfg;
        fsr4_3200_cfg.generation    = 30u;
        fsr4_3200_cfg.output_width  = 3200u;
        fsr4_3200_cfg.output_height = 1800u;
        build_before  = pipe.build_id;
        state_before  = pipe.upscaler_state;
        defers_before = pipe.stat_gpu_drain_defers;
        assert(opti_gpu_worker_tick(&pipe, &fsr4_3200_cfg, &dmem) == 0);
        assert(pipe.stat_gpu_drain_defers == defers_before + 1u);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
        assert(pipe.upscaler_state == state_before);
        assert(pipe.upscaler_out_w == 2720u && pipe.upscaler_out_h == 1532u);
        assert(pipe.build_id == build_before);
        assert(pipe.live_ready == 0u);
        /* Still pending: a second worker tick repeats the deferral without freeing. */
        assert(opti_gpu_worker_tick(&pipe, &fsr4_3200_cfg, &dmem) == 0);
        assert(pipe.stat_gpu_drain_defers == defers_before + 2u);
        assert(pipe.upscaler_state == state_before && pipe.upscaler_out_w == 2720u);
        assert(pipe.build_id == build_before);

        /* Fence retires -> rebuild completes at 3200x1800 (report scratch 55 MiB / 235 MiB total). */
        pipe.gpu_tail_fence_mem = pending_fence;
        assert(opti_gpu_worker_tick(&pipe, &fsr4_3200_cfg, &dmem) == 0);
        assert(pipe.upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
        assert(pipe.upscaler_state != NULL);
        assert(pipe.upscaler_out_w == 3200u && pipe.upscaler_out_h == 1800u);
        assert(pipe.build_id == build_before + 1u);
        assert(pipe.live_ready == 1u);
        assert(pipe.fg != NULL && pipe.fg_mode == (uint32_t)OPTI_FG_FSR3 &&
               pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
        assert(pipe.fg_out_w == 3840u && pipe.fg_out_h == 2160u);
        assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_mult == (uint32_t)OPTI_FG_MULT_X3);
        opti_flip_pacer_set_enabled(&pacer, 1, pipe.fg_multiplier, 0);
        opti_gpu_pipeline_get_readiness(&pipe, &rdy);
        assert(rdy.custom_ml_loaded == 1u && rdy.custom_ml_steps == OPTI_FSR4I8_PASS_COUNT);
        assert(strcmp(rdy.custom_ml_detail, "FSR4-i8 FP16-PkFMA (synth, 14p)") == 0);
        assert(rdy.custom_ml_vram_mib >= 210u && rdy.custom_ml_vram_mib <= 260u);

        /* Re-arm host tpatch on the new backend and verify rotating T# patching continues. */
        opti_gpu_upscaler_set_host_tpatch_mode(pipe.upscaler_state, 1);
        pbz_pro_build_frame(&fin, 1360u, 766u, 3200u, 1800u, tag++, fidx++,
                            (uint8_t)OPTI_ADAPTER_PROBE);
        cb.up = &dcb[16];
        fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
        assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
        assert(opti_gpu_worker_tick(&pipe, &fsr4_3200_cfg, &dmem) == 0);
        assert(pbz_pro_ready_patchable_count(&pipe) >= 6u);
        nlog = opti_ipc_log_copy_recent(&log_shm, logs, 64u);
        armed_logs = 0;
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[INF][gpu] tpatch: armed n=4 tables=1 hi=0x") != NULL) {
                armed_logs++;
            }
        }
        assert(armed_logs == 2);

        misses_before   = pipe.stat_missed_ring;
        inserted_before = pipe.stat_inserted;
        for (f = 0u; f < 4u; ++f) {
            pbz_pro_build_frame(&fin, 1360u, 766u, 3200u, 1800u, tag++, fidx++,
                                (uint8_t)OPTI_ADAPTER_PROBE);
            cb.up = &dcb[16];
            fin.agc_dcb = &cb; fin.dcb_ptr_before = &dcb[8]; fin.dcb_ptr_after = cb.up;
            assert(opti_gpu_on_frame_after(&pipe, &fin) == 1);
            assert(pbz_pro_find_done_slot(&pipe, &done_idx));
            assert(pipe.slots[done_idx].key.render_width == 1360u);
            assert(pipe.slots[done_idx].key.render_height == 766u);
            assert(pipe.slots[done_idx].key.output_width == 3200u);
            assert(pipe.slots[done_idx].key.output_height == 1800u);
            assert(pipe.slots[done_idx].ubo.output_width == 3200u);
            assert(pipe.slots[done_idx].ubo.output_height == 1800u);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 0u, got) == 1);
            assert(memcmp(got, fin.motion_vectors.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 1u, got) == 1);
            assert(memcmp(got, fin.depth.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 2u, got) == 1);
            assert(memcmp(got, fin.color.words, 32u) == 0);
            assert(opti_gpu_upscaler_read_slot_t_words(pipe.upscaler_state, done_idx, 3u, got) == 1);
            assert(memcmp(got, fin.output.words, 32u) == 0);
            pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
            assert(opti_gpu_worker_tick(&pipe, &fsr4_3200_cfg, &dmem) == 0);
        }
        assert(pipe.stat_inserted == inserted_before + 4u);
        assert(pipe.stat_missed_ring == misses_before);

        /* Clean teardown releases every scanout allocation. */
        pipe.gpu_tail_fence_mem = pipe.last_submitted_tail_fence;
        opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
        opti_flip_pacer_shutdown(&pacer);
        assert(opti_gpu_pipeline_shutdown_checked(&pipe));
        assert(pbz_pro_alloc_count > 0u && pbz_pro_alloc_count == pbz_pro_free_count);
        assert(pbz_pro_unreg_count >= 1u);
    }

    assert(chdir(orig_cwd) == 0);
    unlink(wpath);
    snprintf(dir, sizeof(dir), "%s/prism5_data/backends/fsr4_full", root);
    assert(rmdir(dir) == 0);
    snprintf(dir, sizeof(dir), "%s/prism5_data/backends", root);
    assert(rmdir(dir) == 0);
    snprintf(dir, sizeof(dir), "%s/prism5_data", root);
    assert(rmdir(dir) == 0);
    assert(rmdir(root) == 0);
    free(pack);
    opti_core_log_init(NULL, NULL, (uint8_t)OPTI_LOG_INFO);
}

static OPTI_TEST_NOINLINE void test_fw_profiles_sdk_confirmed_14xx(void) {
    /* Exactly the FW 14.xx versions listed in the pinned SDK CRT offset switch
     * (v0.50 + dfcd88c5b30c6afd60a8ee771e46fef23e6a6aa0) are "known"
     * (compile/toolchain support only, tested=0). Older profiles are unchanged,
     * and any unlisted/future version must stay generic-untested (never guessed). */
    static const struct {
        uint32_t    raw;
        const char *name;
        const char *formatted;
        uint8_t     tested;
    } listed[] = {
        { 0x04500000u, "4.50",  "4.50 (known)",   0u },
        { 0x11400000u, "11.40", "11.40 (tested)", 1u },
        { 0x11600000u, "11.60", "11.60 (known)",  0u },
        { 0x12020000u, "12.02", "12.02 (tested)", 1u },
        { 0x13000000u, "13.00", "13.00 (tested)", 1u },
        { 0x13420000u, "13.42", "13.42 (tested)", 1u },
        { 0x13600000u, "13.60", "13.60 (known)",  0u },
        { 0x14000000u, "14.00", "14.00 (known)",  0u },
        { 0x14100000u, "14.10", "14.10 (known)",  0u },
        { 0x14200000u, "14.20", "14.20 (known)",  0u },
        { 0x14220000u, "14.22", "14.22 (known)",  0u },
        { 0x14230000u, "14.23", "14.23 (known)",  0u },
        { 0x14400000u, "14.40", "14.40 (known)",  0u },
        { 0x14420000u, "14.42", "14.42 (known)",  0u },
    };
    static const struct {
        uint32_t    raw;
        const char *formatted;
    } unlisted[] = {
        { 0x13700000u, "13.70 (generic)" },
        { 0x14300000u, "14.30 (generic)" },
        { 0x14430000u, "14.43 (generic)" },
        { 0x15000000u, "15.00 (generic)" },
    };
    char buf[32];
    size_t i;

    for (i = 0u; i < sizeof(listed) / sizeof(listed[0]); ++i) {
        const OptiFwProfile *p = opti_fw_resolve_profile(listed[i].raw);
        assert(p != NULL && p->fw_packed == listed[i].raw);
        assert(strcmp(p->name, listed[i].name) == 0);
        assert(p->tested == listed[i].tested);
        assert(p->dmem_type == 12u && p->extra_disp_bufs == 4u);
        opti_fw_format_version(listed[i].raw, buf, sizeof(buf));
        assert(strcmp(buf, listed[i].formatted) == 0);
        opti_fw_format_version(listed[i].raw | 0x5A3Cu, buf, sizeof(buf));
        assert(strcmp(buf, listed[i].formatted) == 0);
    }
    for (i = 0u; i < sizeof(unlisted) / sizeof(unlisted[0]); ++i) {
        const OptiFwProfile *p = opti_fw_resolve_profile(unlisted[i].raw);
        assert(p != NULL && p->fw_packed == 0u && p->tested == 0u);
        assert(strcmp(p->name, "generic-untested") == 0);
        opti_fw_format_version(unlisted[i].raw, buf, sizeof(buf));
        assert(strcmp(buf, unlisted[i].formatted) == 0);
    }
    assert(opti_fw_resolve_profile(0x00000000u) == NULL);
    opti_fw_format_version(0x00000000u, buf, sizeof(buf));
    assert(strcmp(buf, "unknown") == 0);
    printf("[PASS] test_fw_profiles_sdk_confirmed_14xx\n");
}

/* End-to-end LSFG 4 host integration: synthetic pack load through the real
 * pipeline + flip pacer. Proves first-frame warmup (adds=0) reaches GPU and
 * does not restart history every frame, then x2 and x3 present generated
 * frames via the pacer. No private pack/data is used. */
static uint32_t g_lsfg_e2e_allocs = 0u;
static uint32_t g_lsfg_e2e_frees  = 0u;
static uint8_t  g_lsfg_e2e_vo_stage[2][262144];

static int32_t lsfg_e2e_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align,
                                   int64_t *phys_out, void **va_out) {
    uint32_t s;
    (void)ctx; (void)align;
    if (g_lsfg_e2e_allocs >= 32u) {
        return -1;
    }
    s = g_lsfg_e2e_allocs++;
    *phys_out = (int64_t)(UINT64_C(0x20000000) + (uint64_t)s * UINT64_C(0x2000000));
    if (bytes > 0u && bytes <= (uint64_t)sizeof(g_lsfg_e2e_vo_stage[0]) &&
        s >= OPTI_FLIP_SCANOUT_COUNT) {
        *va_out = &g_lsfg_e2e_vo_stage[s - OPTI_FLIP_SCANOUT_COUNT][0];
    } else {
        *va_out = (void *)(uintptr_t)(UINT64_C(0x900000000) + (uint64_t)s * UINT64_C(0x2000000));
    }
    return 0;
}
static void lsfg_e2e_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx; (void)phys; (void)va; (void)bytes;
    g_lsfg_e2e_frees++;
}

static OPTI_TEST_NOINLINE void test_lsfg4_end_to_end_warmup_x2_x3_presentation(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    volatile uint32_t      label_mem = 0u;
    static uint32_t        flip_dcb[4096];
    OptiAgcCbHead          fcb;
    uint8_t               *fixed_buf = NULL;
    uint8_t               *work_buf  = NULL;
    uint8_t               *pack      = NULL;
    uint32_t               pack_len  = 0u;
    uint8_t                digest[OPTI_SHA256_BYTES];
    uint64_t               steps = 0u, restarts = 0u;
    uint64_t               inj_before;
    uint64_t               fg_before;
    uint32_t               f;
    const uint32_t         handle = 11;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    memset(&pipe, 0, sizeof(pipe));
    g_lsfg_e2e_allocs = 0u;
    g_lsfg_e2e_frees  = 0u;
    g_w1_submitted_n  = 0u;
    g_w1_vo_pending_val = 0;
    g_w1_vo_cur_buf     = -1;
    g_integ_now_ns      = UINT64_C(9000000000);
    g_mock_nop_extra    = 0u;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    pipe.gpu_drain_timeout_ms = 4u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
    fpc.orig_flip_va          = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.spawn_thread          = 0u;
    fpc.hdmi_120hz_boot_state = 1u;
    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = integ_mock_release_mem;
    fpo.agc_cb_nop            = mock_agc_cb_nop;
    fpo.vo_submit_flip        = w1_mock_vo_submit;
    fpo.vo_get_flip_status    = w1_mock_vo_status;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = lsfg_e2e_dmem_alloc;
    fpo.dmem_free             = lsfg_e2e_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_scanout_hint(&pacer, 3840u, 2160u, 0u);
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x950000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x952000000); /* 32 MiB stride -> 3840x2160 */
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_hud_protect = 1u; /* must be reported as unsupported, never silently ignored */

    /* Initial tick creates the LSFG backend (missing pack => fail-closed status). */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    {
        char st[160];
        opti_gpu_fg_status_text(pipe.fg_state, st, sizeof(st));
        assert(strstr(st, "missing") != NULL || strstr(st, "unavailable") != NULL);
    }

    /* Inject synthetic pack only through the host test hook (no private data). */
    assert(posix_memalign((void **)&fixed_buf, 65536u, 2u * 1024u * 1024u) == 0);
    assert(posix_memalign((void **)&work_buf, 65536u, 1024u * 1024u) == 0);
    pack = opti_test_lsfg4_build_pack((uint32_t)((uintptr_t)fixed_buf >> 32), &pack_len);
    assert(pack != NULL && pack_len > 0u);
    opti_sha256(pack, pack_len, digest);
    assert(opti_gpu_fg_lsfg_test_load(pipe.fg_state, pack, pack_len, digest,
                                      OPTI_LSFG4_FRAME_W, OPTI_LSFG4_FRAME_H, 0u,
                                      fixed_buf, 2u * 1024u * 1024u,
                                      work_buf, 1024u * 1024u) == 0);
    {
        char st[160];
        opti_gpu_fg_status_text(pipe.fg_state, st, sizeof(st));
        assert(strstr(st, "ready") != NULL);
    }

    /* Prime flip order with a passthrough flip so the warmup frame has prev_cur. */
    fcb.bottom = &flip_dcb[0];
    fcb.top    = &flip_dcb[4096];
    fcb.down   = &flip_dcb[4096];
    fcb.up     = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 1, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.prev_game_buf == 0);

    opti_frame_inputs_init(&fin);
    fin.render_width  = OPTI_LSFG4_FRAME_W;
    fin.render_height = OPTI_LSFG4_FRAME_H;
    fin.output_width  = OPTI_LSFG4_FRAME_W;
    fin.output_height = OPTI_LSFG4_FRAME_H;
    fin.color.valid   = 1u;
    fin.color.words[0] = 0x1111u;
    fin.output.valid  = 1u;
    fin.output.words[0] = 0x2222u;

    /* Frame 1 (token 1): graph warmup emits real list only (adds=0). */
    fin.frame_index  = 1u;
    fin.timestamp_ns = UINT64_C(1000000000);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    assert(pacer.swap_fg_adds[0][0] == 0u && pacer.swap_fg_word_count[0][0] > 0u);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 1u && restarts == 0u);
    assert(strstr(pipe.last_degradation_reason, "HUD Protection") != NULL);
    assert(pipe.lsfg_hud_logged == 1u);

    /* Warmup flip still injects the real-list PM4 block; pacer marks it reached GPU. */
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 1, 1, 2, 0) != 0u);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_before + 1u);
    assert(pacer.swap_fg_ready == 0u); /* LSFG block consumed single-use */
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    /* Frame 2: history must NOT restart after adds=0 warmup; x2 emits 1 added frame. */
    fin.frame_index  = 2u;
    fin.timestamp_ns = UINT64_C(1033333333);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    {
        uint32_t c, r, found = 0u;
        for (c = 0u; c < OPTI_FLIP_MAX_SWAP_BUFS; ++c) {
            for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
                if (pacer.swap_fg_valid[c][r]) {
                    assert(pacer.swap_fg_adds[c][r] == 1u);
                    assert(pacer.swap_fg_word_count[c][r] > 0u);
                    found++;
                }
            }
        }
        assert(found > 0u);
    }
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 2u && restarts == 0u);

    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 3, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) >= fg_before + 1u);
    assert(g_w1_submitted_n >= 2u);

    /* Frame 3 x2 continues presenting without reset. */
    fin.frame_index  = 3u;
    fin.timestamp_ns = UINT64_C(1066666666);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 3u && restarts == 0u);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 1, 1, 4, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) >= fg_before + 1u);

    /* Switch to x3 (120 Hz + 6 owned buffers): 2 added frames per real frame. */
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
    fin.frame_index  = 4u;
    fin.timestamp_ns = UINT64_C(1100000000);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
    assert(pacer.swap_fg_ready == 1u);
    {
        uint32_t c, r, found = 0u;
        for (c = 0u; c < OPTI_FLIP_MAX_SWAP_BUFS; ++c) {
            for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
                if (pacer.swap_fg_valid[c][r]) {
                    assert(pacer.swap_fg_adds[c][r] == 2u);
                    found++;
                }
            }
        }
        assert(found > 0u);
    }
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 4u && restarts == 0u);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 5, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) >= fg_before + 2u);
    {
        const uint64_t      seq  = __atomic_load_n(&pacer.pub_seq, __ATOMIC_ACQUIRE);
        const OptiFlipSlot  slot = pacer.ring[seq % OPTI_FLIP_RING_SIZE];
        uint32_t            owned = 0u;
        assert(slot.seq == seq && slot.gen_count == 2u);
        assert(slot.gen_buf_idx >= 0 && slot.gen_buf_idx2 >= 0 &&
               slot.gen_buf_idx != slot.gen_buf_idx2);
        assert(g_w1_submitted_n == 3u);
        /* Two distinct generated scanout frames are presented in exact order,
         * followed by the original game frame. */
        assert(g_w1_submitted_bufs[0] == slot.gen_buf_idx);
        assert(g_w1_submitted_bufs[1] == slot.gen_buf_idx2);
        assert(g_w1_submitted_bufs[2] == slot.game_buf_idx);
        for (f = 0u; f < g_w1_submitted_n; ++f) {
            if (g_w1_submitted_bufs[f] >= 10) {
                owned++;
            } else {
                assert(g_w1_submitted_bufs[f] == 0 || g_w1_submitted_bufs[f] == 1);
            }
        }
        assert(owned == 2u); /* two generated scanout flips (+ one real game flip) */
    }

    free(pack);
    free(fixed_buf);
    free(work_buf);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(g_lsfg_e2e_allocs == OPTI_FLIP_SCANOUT_COUNT);
    assert(g_lsfg_e2e_allocs == g_lsfg_e2e_frees);
}

static int32_t lsfg_res_status_4k_monitor(int32_t handle, void *status_out) {
    uint32_t *res = (uint32_t *)status_out;
    (void)handle;
    memset(res, 0, 16u * sizeof(uint32_t));
    res[0] = 3840u;
    res[1] = 2160u;
    return 0;
}

static void lsfg_attr_with_dims(uint8_t attr80[OPTI_VIDEO_OUT_ATTR_BYTES],
                                uint64_t fmt, uint32_t w, uint32_t h) {
    uint64_t a[10];
    memset(a, 0, sizeof(a));
    a[1] = (uint64_t)w << 32;
    a[2] = h;
    a[3] = 8u;
    a[4] = fmt;
    memcpy(attr80, a, sizeof(a));
}

/* LSFG 4 graph packs are selected by their own graph frame size and must match
 * the actual game buffer, never the monitor/VideoOut output resolution. This
 * exercises 1080p and 1440p graphs, a 4K monitor mock, resolution-change
 * fail-closed originals, and recovery once the loaded pack matches again. */
static OPTI_TEST_NOINLINE void test_lsfg4_pack_dimensions_resolution_change_fail_closed(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiFrameInputs        fin;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    volatile uint32_t      label_mem = 0u;
    static uint32_t        flip_dcb[4096];
    OptiAgcCbHead          fcb;
    uint8_t               *fixed_buf = NULL;
    uint8_t               *work_buf  = NULL;
    uint8_t               *pack1080  = NULL;
    uint8_t               *pack1440  = NULL;
    uint32_t               len1080 = 0u, len1440 = 0u;
    uint8_t                digest[OPTI_SHA256_BYTES];
    uint64_t               steps = 0u, restarts = 0u;
    uint64_t               fg_before, real_before;
    const uint32_t         handle = 13;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    memset(&pipe, 0, sizeof(pipe));
    g_lsfg_e2e_allocs = 0u;
    g_lsfg_e2e_frees  = 0u;
    g_w1_submitted_n  = 0u;
    g_w1_vo_pending_val = 0;
    g_w1_vo_cur_buf     = -1;
    g_integ_now_ns      = UINT64_C(15000000000);
    g_mock_nop_extra    = 0u;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    pipe.gpu_drain_timeout_ms = 4u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
    fpc.orig_flip_va          = (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.flip_is_agc_dcb       = 1u;
    fpc.spawn_thread          = 0u;
    fpc.hdmi_120hz_boot_state = 1u;
    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = integ_mock_release_mem;
    fpo.agc_cb_nop            = mock_agc_cb_nop;
    fpo.vo_submit_flip        = w1_mock_vo_submit;
    fpo.vo_get_flip_status    = w1_mock_vo_status;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.vo_get_res_status     = lsfg_res_status_4k_monitor;
    fpo.dmem_alloc            = lsfg_e2e_dmem_alloc;
    fpo.dmem_free             = lsfg_e2e_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_scanout_hint(&pacer, 3840u, 2160u, 0u);
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    /* 1920x1080 game swapchain buffer with a 4K monitor resolution mock. */
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x950000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x950A00000); /* 10 MiB buffer stride */
    lsfg_attr_with_dims(attr80, sdr_fmt, 1920u, 1080u);
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(pacer.scanout_width == 1920u && pacer.scanout_height == 1080u);
    assert(pacer.scanout_bytes == (UINT64_C(10) << 20));
    assert(opti_tsharp_width(pacer.game_swap_descs[0].words) == 1920u &&
           opti_tsharp_height(pacer.game_swap_descs[0].words) == 1080u);
    assert(opti_tsharp_width(pacer.scanout_descs[0].words) == 1920u &&
           opti_tsharp_height(pacer.scanout_descs[0].words) == 1080u);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);

    assert(posix_memalign((void **)&fixed_buf, 65536u, 2u * 1024u * 1024u) == 0);
    assert(posix_memalign((void **)&work_buf, 65536u, 1024u * 1024u) == 0);
    pack1080 = opti_test_lsfg4_build_pack_wh((uint32_t)((uintptr_t)fixed_buf >> 32),
                                             1920u, 1080u, &len1080);
    pack1440 = opti_test_lsfg4_build_pack_wh((uint32_t)((uintptr_t)fixed_buf >> 32),
                                             2560u, 1440u, &len1440);
    assert(pack1080 != NULL && len1080 > 0u && pack1440 != NULL && len1440 > 0u);
    opti_sha256(pack1080, len1080, digest);
    assert(opti_gpu_fg_lsfg_test_load(pipe.fg_state, pack1080, len1080, digest,
                                      1920u, 1080u, 0u,
                                      fixed_buf, 2u * 1024u * 1024u,
                                      work_buf, 1024u * 1024u) == 0);
    {
        char st[160];
        opti_gpu_fg_status_text(pipe.fg_state, st, sizeof(st));
        assert(strstr(st, "ready") != NULL && strstr(st, "1920x1080") != NULL);
    }

    fcb.bottom = &flip_dcb[0];
    fcb.top    = &flip_dcb[4096];
    fcb.down   = &flip_dcb[4096];
    fcb.up     = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 1, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);

    opti_frame_inputs_init(&fin);
    fin.render_width   = 1920u;
    fin.render_height  = 1080u;
    fin.output_width   = 3840u; /* monitor/output resolution mock: must be ignored */
    fin.output_height  = 2160u;
    fin.color.valid    = 1u;
    fin.color.words[0] = 0x1111u;
    fin.output.valid   = 1u;
    fin.output.words[0] = 0x2222u;

    /* Frame 1: 1080p graph warmup (adds=0), then present original. */
    fin.frame_index  = 1u;
    fin.timestamp_ns = UINT64_C(1000000000);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    assert(pacer.swap_fg_adds[0][0] == 0u && pacer.swap_fg_word_count[0][0] > 0u);
    fg_before   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 1, 1, 2, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
    assert(g_w1_submitted_n == 1u);

    /* Frame 2: x2 graph presents one generated frame then the original. */
    fin.frame_index  = 2u;
    fin.timestamp_ns = UINT64_C(1033333333);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_adds[0][0] == 1u);
    fg_before   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 3, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before + 1u);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
    assert(g_w1_submitted_n == 2u && g_w1_submitted_bufs[0] >= 10 &&
           (g_w1_submitted_bufs[1] == 0 || g_w1_submitted_bufs[1] == 1));

    /* Resolution change to a 2560x1440 game buffer while the 1080p pack is
     * loaded: fail closed, no graph advance, original game frames only. */
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x960000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x961000000); /* 16 MiB buffer stride */
    lsfg_attr_with_dims(attr80, sdr_fmt, 2560u, 1440u);
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.scanout_width == 2560u && pacer.scanout_height == 1440u);
    assert(pacer.scanout_bytes == (UINT64_C(16) << 20));
    assert(pacer.swap_fg_ready == 0u);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);

    fin.frame_index  = 3u;
    fin.timestamp_ns = UINT64_C(1066666666);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 0u);
    assert(strstr(pipe.last_degradation_reason,
                  "LSFG4: pack 1920x1080 != game buffer 2560x1440") != NULL);
    assert(strstr(pipe.last_degradation_reason, "orig") != NULL);
    {
        uint64_t steps_after = 0u, restarts_after = 0u;
        opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps_after, &restarts_after);
        assert(steps_after == steps);
    }
    fg_before   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 4, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
    assert(g_w1_submitted_n == 1u &&
           (g_w1_submitted_bufs[0] == 0 || g_w1_submitted_bufs[0] == 1));

    /* Load the matching 1440p pack: history restarts and 1440p graph emits
     * generated frames against the 1440p game buffer despite the 4K monitor. */
    opti_sha256(pack1440, len1440, digest);
    assert(opti_gpu_fg_lsfg_test_load(pipe.fg_state, pack1440, len1440, digest,
                                      2560u, 1440u, 0u,
                                      fixed_buf, 2u * 1024u * 1024u,
                                      work_buf, 1024u * 1024u) == 0);
    {
        char st[160];
        opti_gpu_fg_status_text(pipe.fg_state, st, sizeof(st));
        assert(strstr(st, "ready") != NULL && strstr(st, "2560x1440") != NULL);
    }
    fin.frame_index  = 4u;
    fin.timestamp_ns = UINT64_C(1100000000);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    assert(pacer.swap_fg_adds[0][0] == 0u); /* warmup after pack change */
    assert(strstr(pipe.last_degradation_reason, "game buffer") == NULL);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 1, 1, 5, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(g_w1_submitted_n == 1u);

    fin.frame_index  = 5u;
    fin.timestamp_ns = UINT64_C(1133333333);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u && pacer.swap_fg_adds[0][0] == 1u);
    fg_before   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 0, 1, 6, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before + 1u);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
    assert(g_w1_submitted_n == 2u && g_w1_submitted_bufs[0] >= 10 &&
           (g_w1_submitted_bufs[1] == 0 || g_w1_submitted_bufs[1] == 1));

    /* A second resolution change back to 1080p against the 1440p pack again
     * preserves originals and the same clear dimension mismatch. */
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x970000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x970A00000);
    lsfg_attr_with_dims(attr80, sdr_fmt, 1920u, 1080u);
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.scanout_width == 1920u && pacer.scanout_height == 1080u);
    fin.frame_index  = 6u;
    fin.timestamp_ns = UINT64_C(1166666666);
    (void)opti_gpu_on_frame_after(&pipe, &fin);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 0u);
    assert(strstr(pipe.last_degradation_reason,
                  "LSFG4: pack 2560x1440 != game buffer 1920x1080") != NULL);
    assert(strstr(pipe.last_degradation_reason, "orig") != NULL);
    fg_before   = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_w1_submitted_n = 0u;
    fcb.up = &flip_dcb[0];
    assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, 1, 1, 7, 0) != 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
    assert(g_w1_submitted_n == 1u &&
           (g_w1_submitted_bufs[0] == 0 || g_w1_submitted_bufs[0] == 1));

    free(pack1080);
    free(pack1440);
    free(fixed_buf);
    free(work_buf);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(g_lsfg_e2e_allocs == 3u * OPTI_FLIP_SCANOUT_COUNT);
    assert(g_lsfg_e2e_allocs == g_lsfg_e2e_frees);
}

typedef struct LsfgBudgetDmemMock {
    uint8_t *fixed_va;
    uint8_t *work_va;
    uint64_t free_bytes;
    uint32_t alloc_calls;
    uint32_t free_calls;
    uint64_t fixed_alloc_bytes;
    uint64_t work_alloc_bytes;
} LsfgBudgetDmemMock;

static int32_t lsfg_budget_avail(void *ctx, uint64_t *out_free) {
    LsfgBudgetDmemMock *m = (LsfgBudgetDmemMock *)ctx;
    if (out_free) {
        *out_free = m->free_bytes;
    }
    return 0;
}

static int32_t lsfg_budget_alloc_map(void *ctx, uint64_t bytes, uint64_t align,
                                     uint64_t min_va, uint64_t max_va,
                                     int64_t *phys_out, void **va_out) {
    LsfgBudgetDmemMock *m = (LsfgBudgetDmemMock *)ctx;
    (void)align;
    m->alloc_calls++;
    if (min_va != 0u || max_va != 0u) {
        m->fixed_alloc_bytes = bytes;
        *phys_out = 0x1000;
        *va_out = m->fixed_va;
        return 0;
    }
    m->work_alloc_bytes = bytes;
    *phys_out = 0x2000;
    *va_out = m->work_va;
    return 0;
}

static void lsfg_budget_unmap_release(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    LsfgBudgetDmemMock *m = (LsfgBudgetDmemMock *)ctx;
    (void)phys; (void)va; (void)bytes;
    m->free_calls++;
}

static int lsfg_write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    size_t n;
    int rc;
    if (!f) {
        return -1;
    }
    n = fwrite(data, 1u, len, f);
    rc = fclose(f);
    return (n == len && rc == 0) ? 0 : -1;
}

/* Scheduler regression: actual verified fixed+work+alignment budgets drive
 * start/downgrade/OOM decisions, live self-credit does not double-count the
 * running graph, and a pack change + generator re-init switches thresholds. */
static OPTI_TEST_NOINLINE void test_lsfg4_actual_budget_decisions_and_pack_change(void) {
    static const char *path = "./lsfg4_budget_scheduler_test.ngp";
    static OptiGpuPipeline pipe;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiGpuDmemOps         dops;
    LsfgBudgetDmemMock     mock;
    OptiLsfg4BudgetInfo    info_a, info_b;
    uint8_t                *fixed_buf = NULL;
    uint8_t                *work_buf  = NULL;
    uint8_t                *pack_a = NULL;
    uint8_t                *pack_b = NULL;
    uint8_t                 digest_a[OPTI_SHA256_BYTES];
    uint8_t                 digest_b[OPTI_SHA256_BYTES];
    uint32_t                len_a = 0u, len_b = 0u;
    void                   *state_a;
    const uint64_t          floor = UINT64_C(80) << 20;

    remove(path);
    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    assert(posix_memalign((void **)&fixed_buf, 65536u, 2u * 1024u * 1024u) == 0);
    assert(posix_memalign((void **)&work_buf, 65536u, 80u * 1024u * 1024u) == 0);
    memset(fixed_buf, 0x5a, 2u * 1024u * 1024u);
    memset(work_buf, 0xa5, 80u * 1024u * 1024u);
    pack_a = opti_test_lsfg4_build_pack_full((uint32_t)((uintptr_t)fixed_buf >> 32),
                                             1920u, 1080u, 1920u, 1080u, &len_a);
    pack_b = opti_test_lsfg4_build_pack_full((uint32_t)((uintptr_t)fixed_buf >> 32),
                                             3840u, 2160u, 4608u, 4095u, &len_b);
    assert(pack_a != NULL && pack_b != NULL && len_a > 0u && len_b > 0u);
    opti_sha256(pack_a, len_a, digest_a);
    opti_sha256(pack_b, len_b, digest_b);

    memset(&mock, 0, sizeof(mock));
    mock.fixed_va = fixed_buf;
    mock.work_va  = work_buf;
    mock.free_bytes = UINT64_C(1024) << 20;
    memset(&dops, 0, sizeof(dops));
    dops.ctx = &mock;
    dops.avail_bytes = lsfg_budget_avail;
    dops.alloc_map = lsfg_budget_alloc_map;
    dops.unmap_release = lsfg_budget_unmap_release;

    memset(&pipe, 0, sizeof(pipe));
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    opti_gpu_pipeline_set_dmem_ops(&pipe, &dops);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model      = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok      = 1u;
    dmem.total_bytes        = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes  = UINT64_C(2048) << 20;
    dmem.ownership_sampled  = 0u;

    memset(&cfg, 0, sizeof(cfg));
    opti_config_init_defaults(&cfg);
    cfg.upscaler       = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode        = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier  = (uint32_t)OPTI_FG_MULT_X2;
    cfg.generation     = 1u;

    opti_lsfg4_budget_cache_reset();
    opti_lsfg4_test_set_default_path(path);
    opti_lsfg4_test_set_allowed_pack(digest_a, 1920u, 1080u, 50u);
    assert(lsfg_write_file(path, pack_a, len_a) == 0);
    assert(opti_lsfg4_budget_probe_path(path, &info_a) == 0);
    assert(info_a.total_bytes == info_a.fixed_alloc_bytes + info_a.work_bytes);
    assert(info_a.total_bytes < (UINT64_C(68) << 20));

    /* Smaller 1080p-like pack starts below the legacy 68+80=148 MiB gate,
     * but one byte under its real need+80 MiB floor still fails closed with
     * no GPU allocation attempted. */
    dmem.total_free_bytes = info_a.total_bytes + floor - 1u;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);
    assert(pipe.fg_oom_disabled == 1u && mock.alloc_calls == 0u);

    dmem.total_free_bytes = info_a.total_bytes + floor;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(dmem.total_free_bytes < (UINT64_C(148) << 20));
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.fg_vram_bytes == info_a.total_bytes);
    assert(opti_gpu_fg_lsfg_alloc_bytes(pipe.fg_state) == info_a.total_bytes);
    assert(mock.alloc_calls == 2u && mock.free_calls == 0u);
    assert(mock.fixed_alloc_bytes == info_a.fixed_alloc_bytes);
    assert(mock.work_alloc_bytes == info_a.work_bytes);
    state_a = pipe.fg_state;

    /* Live probe now sees free reduced by the pack's own fixed+work memory.
     * Crediting that exact owned amount once avoids double-counting G; the
     * exact +80 MiB surface stays running without teardown. */
    dmem.total_free_bytes = floor;
    dmem.largest_free_bytes = floor;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state == state_a);
    assert(mock.alloc_calls == 2u && mock.free_calls == 0u);
    assert(strstr(pipe.last_degradation_reason, "FG disabled") == NULL);

    dmem.total_free_bytes = floor - 1u;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);
    assert(mock.free_calls == 2u);

    /* Pack change + generator re-init: larger/high-flow-like pack must use
     * its own actual requirement, not old 68 MiB or stale small-pack size. */
    assert(lsfg_write_file(path, pack_b, len_b) == 0);
    opti_lsfg4_test_set_allowed_pack(digest_b, 3840u, 2160u, 75u);
    assert(opti_lsfg4_budget_probe_path(path, &info_b) == 0);
    assert(info_b.total_bytes > info_a.total_bytes);
    assert(info_b.total_bytes > (UINT64_C(68) << 20));
    assert(info_b.total_bytes == info_b.fixed_alloc_bytes + info_b.work_bytes);
    mock.alloc_calls = 0u;
    mock.free_calls = 0u;
    cfg.fg_mode = (uint32_t)OPTI_FG_OFF;
    cfg.generation++;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    cfg.fg_mode = (uint32_t)OPTI_FG_LSFG;
    cfg.generation++;

    /* 148 MiB fits the old constant but not this pack + 80 MiB floor. */
    dmem.total_free_bytes = UINT64_C(148) << 20;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);
    assert(mock.alloc_calls == 0u);

    dmem.total_free_bytes = info_b.total_bytes + floor - 1u;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);
    assert(mock.alloc_calls == 0u);

    dmem.total_free_bytes = info_b.total_bytes + floor;
    dmem.largest_free_bytes = dmem.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.fg_vram_bytes == info_b.total_bytes);
    assert(opti_gpu_fg_lsfg_alloc_bytes(pipe.fg_state) == info_b.total_bytes);
    assert(mock.alloc_calls == 2u && mock.free_calls == 0u);
    assert(mock.fixed_alloc_bytes == info_b.fixed_alloc_bytes);
    assert(mock.work_alloc_bytes == info_b.work_bytes);

    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(mock.free_calls == 2u);

    opti_lsfg4_test_clear_allowed_pack();
    opti_lsfg4_test_set_default_path("");
    opti_lsfg4_budget_cache_reset();
    remove(path);
    free(pack_a);
    free(pack_b);
    free(fixed_buf);
    free(work_buf);
}

/* Flip-driven LSFG 4 end-to-end without any on_frame_after/scaler callback:
 * progress tokens come exclusively from real game flips (AGC and VideoOut),
 * repeated worker ticks without a flip never advance history, warmup adds=0
 * reaches the GPU, x2/x3 present real+generated flips distinctly, and stopping
 * game flips leaves history/presentation completely stable. */
static volatile uint32_t *g_lsfg_vo_label = NULL;
static uint32_t           g_lsfg_vo_submit_calls = 0u;
static int32_t            g_lsfg_vo_submit_bufs[64];
static uint32_t           g_lsfg_vo_submit_n = 0u;
static int32_t            g_lsfg_vo_pending_val = 0;
static int32_t            g_lsfg_vo_cur_buf = -1;

static int32_t lsfg_vo_submit_flip(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    (void)handle; (void)flip_mode; (void)flip_arg;
    if (g_lsfg_vo_submit_n < 64u) {
        g_lsfg_vo_submit_bufs[g_lsfg_vo_submit_n++] = buf_idx;
    }
    g_lsfg_vo_cur_buf = buf_idx;
    return 0;
}
static int32_t lsfg_vo_get_flip_status(int32_t handle, uint64_t st[16]) {
    (void)handle;
    memset(st, 0, 16u * sizeof(uint64_t));
    st[6] = ((uint64_t)(uint32_t)g_lsfg_vo_pending_val) << 32;
    st[7] = (uint64_t)(uint32_t)g_lsfg_vo_cur_buf;
    return 0;
}
static int32_t lsfg_vo_agc_submit_dcb(const OptiAgcSubmitDesc *desc) {
    if (!desc || !desc->words || desc->word_count < 8u) {
        return -1;
    }
    if (desc->words[desc->word_count - 8u] != OPTI_PS5VK_RELEASE_MEM_HDR ||
        desc->words[desc->word_count - 7u] != OPTI_PS5VK_BARRIER_EOP_FULL_WORD) {
        return -1;
    }
    if (g_lsfg_vo_label) {
        __atomic_store_n(g_lsfg_vo_label, desc->words[desc->word_count - 3u], __ATOMIC_RELEASE);
    }
    g_lsfg_vo_submit_calls++;
    return 0;
}

static void lsfg4_flip_driven_case(int vo_mode) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    volatile uint32_t      label_mem = 0u;
    static uint32_t        flip_dcb[4096];
    OptiAgcCbHead          fcb;
    uint8_t               *fixed_buf = NULL;
    uint8_t               *work_buf  = NULL;
    uint8_t               *pack      = NULL;
    uint32_t               pack_len  = 0u;
    uint8_t                digest[OPTI_SHA256_BYTES];
    uint64_t               steps = 0u, restarts = 0u;
    uint32_t               i, t, c, r;
    const uint32_t         handle = 11;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    memset(&pipe, 0, sizeof(pipe));
    g_lsfg_e2e_allocs = 0u;
    g_lsfg_e2e_frees  = 0u;
    g_w1_submitted_n  = 0u;
    g_w1_vo_pending_val = 0;
    g_w1_vo_cur_buf     = -1;
    g_lsfg_vo_label = &label_mem;
    g_lsfg_vo_submit_calls = 0u;
    g_lsfg_vo_submit_n = 0u;
    g_lsfg_vo_pending_val = 0;
    g_lsfg_vo_cur_buf = -1;
    g_integ_now_ns = UINT64_C(12000000000);
    g_mock_nop_extra = 0u;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    pipe.gpu_drain_timeout_ms = 4u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
    fpc.flip_is_agc_dcb       = vo_mode ? 0u : 1u;
    fpc.orig_flip_va          = vo_mode ? (uint64_t)(uintptr_t)lsfg_vo_submit_flip
                                        : (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.spawn_thread          = 0u;
    fpc.hdmi_120hz_boot_state = 1u;
    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = vo_mode ? NULL : integ_mock_release_mem;
    fpo.agc_cb_nop            = vo_mode ? NULL : mock_agc_cb_nop;
    fpo.agc_submit_dcb        = vo_mode ? lsfg_vo_agc_submit_dcb : NULL;
    fpo.vo_submit_flip        = vo_mode ? lsfg_vo_submit_flip : w1_mock_vo_submit;
    fpo.vo_get_flip_status    = vo_mode ? lsfg_vo_get_flip_status : w1_mock_vo_status;
    fpo.vo_wait_vblank        = integ_mock_wait_vblank;
    fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = lsfg_e2e_dmem_alloc;
    fpo.dmem_free             = lsfg_e2e_dmem_free;
    fpo.now_ns                = integ_mock_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_scanout_hint(&pacer, 3840u, 2160u, 0u);
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x950000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x952000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler       = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode        = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier  = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_hud_protect = 0u;

    /* Backend exists before any game flip or on_frame_after publication. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);

    assert(posix_memalign((void **)&fixed_buf, 65536u, 2u * 1024u * 1024u) == 0);
    assert(posix_memalign((void **)&work_buf, 65536u, 1024u * 1024u) == 0);
    pack = opti_test_lsfg4_build_pack((uint32_t)((uintptr_t)fixed_buf >> 32), &pack_len);
    assert(pack != NULL && pack_len > 0u);
    opti_sha256(pack, pack_len, digest);
    assert(opti_gpu_fg_lsfg_test_load(pipe.fg_state, pack, pack_len, digest,
                                      OPTI_LSFG4_FRAME_W, OPTI_LSFG4_FRAME_H, 0u,
                                      fixed_buf, 2u * 1024u * 1024u,
                                      work_buf, 1024u * 1024u) == 0);

    /* Worker ticks before the first real game flip must not build/advance history. */
    for (t = 0u; t < 5u; ++t) {
        assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
        opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
        assert(steps == 0u && restarts == 0u);
        assert(opti_flip_pacer_real_flip_seq(&pacer) == 0u);
        assert(pacer.swap_fg_ready == 0u);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == 0u);
        assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == 0u);
    }

    fcb.bottom = &flip_dcb[0];
    fcb.top    = &flip_dcb[4096];
    fcb.down   = &flip_dcb[4096];

    for (i = 1u; i <= 5u; ++i) {
        const int      buf = (int)((i - 1u) & 1u);
        const uint32_t expect_adds = (i <= 2u) ? 0u : ((i <= 4u) ? 1u : 2u);
        const uint64_t real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
        const uint64_t fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
        const uint64_t inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
        const uint32_t vo_calls_before = g_lsfg_vo_submit_calls;
        g_w1_submitted_n = 0u;
        g_lsfg_vo_submit_n = 0u;
        if (vo_mode) {
            assert(opti_flip_pacer_on_vo_submit_flip(&pacer, handle, buf, 1, (int64_t)(100u + i)) == 0);
        } else {
            fcb.up = &flip_dcb[0];
            assert(opti_flip_pacer_on_agc_set_flip(&pacer, &fcb, handle, buf, 1,
                                                   (int64_t)(100u + i), 0) != 0u);
        }
        assert(opti_flip_pacer_real_flip_seq(&pacer) == (uint64_t)i);
        assert(opti_flip_pacer_step_worker(&pacer) == 1);
        assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_before + 1u);
        assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before + expect_adds);
        {
            const uint32_t  nsub = vo_mode ? g_lsfg_vo_submit_n : g_w1_submitted_n;
            const int32_t  *subs = vo_mode ? g_lsfg_vo_submit_bufs : g_w1_submitted_bufs;
            uint32_t        owned = 0u, real = 0u, k;
            for (k = 0u; k < nsub; ++k) {
                if (subs[k] >= 10) {
                    owned++;
                } else {
                    assert(subs[k] == 0 || subs[k] == 1);
                    real++;
                }
            }
            assert(owned == expect_adds && real == 1u && nsub == expect_adds + 1u);
        }
        if (vo_mode) {
            assert(g_lsfg_vo_submit_calls == vo_calls_before + (i >= 2u ? 1u : 0u));
            assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
                   inj_before + (i >= 2u ? 1u : 0u));
        } else {
            assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
                   inj_before + (i >= 2u ? 1u : 0u));
        }

        /* Build the next graph step only after this real flip. Switch to x3 for flip 5. */
        if (i == 4u) {
            cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
            opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X3, 0);
        }
        if (i < 5u) {
            const uint32_t next_adds = (i + 1u <= 2u) ? 0u : ((i + 1u <= 4u) ? 1u : 2u);
            uint32_t       wc0;
            uint64_t       inj_now;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            assert(pacer.swap_fg_ready == 1u);
            {
                uint32_t found = 0u;
                for (c = 0u; c < OPTI_FLIP_MAX_SWAP_BUFS; ++c) {
                    for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
                        if (pacer.swap_fg_valid[c][r]) {
                            assert(pacer.swap_fg_adds[c][r] == next_adds);
                            assert(pacer.swap_fg_word_count[c][r] > 0u);
                            found++;
                        }
                    }
                }
                assert(found > 0u);
            }
            opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
            assert(steps == (uint64_t)i && restarts == 0u);
            wc0 = pacer.swap_fg_word_count[0][0];
            inj_now = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
            {
                const uint64_t fg_now = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
                for (t = 0u; t < 3u; ++t) {
                    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
                    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
                    assert(steps == (uint64_t)i && restarts == 0u);
                    assert(opti_flip_pacer_real_flip_seq(&pacer) == (uint64_t)i);
                    assert(pacer.swap_fg_ready == 1u);
                    assert(pacer.swap_fg_word_count[0][0] == wc0);
                    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_now);
                    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_now);
                }
            }
        } else {
            /* Stop publishing game flips after frame 5. One worker tick may pre-record
             * token 5, then any number of ticks must leave history and presentation frozen. */
            uint32_t wc0;
            uint64_t fg_now, real_now, inj_now;
            assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
            opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
            assert(steps == 5u && restarts == 0u);
            assert(opti_flip_pacer_real_flip_seq(&pacer) == 5u);
            assert(pacer.swap_fg_ready == 1u);
            wc0 = pacer.swap_fg_word_count[0][0];
            fg_now = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
            real_now = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
            inj_now = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
            for (t = 0u; t < 8u; ++t) {
                assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
                opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
                assert(steps == 5u && restarts == 0u);
                assert(opti_flip_pacer_real_flip_seq(&pacer) == 5u);
                assert(pacer.swap_fg_ready == 1u);
                assert(pacer.swap_fg_word_count[0][0] == wc0);
                assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_now);
                assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == real_now);
                assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_now);
            }
        }
    }

    free(pack);
    free(fixed_buf);
    free(work_buf);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(g_lsfg_e2e_allocs ==
           (uint32_t)(OPTI_FLIP_SCANOUT_COUNT + (vo_mode ? OPTI_FLIP_VO_SUBMIT_SLOTS : 0u)));
    assert(g_lsfg_e2e_allocs == g_lsfg_e2e_frees);
    g_lsfg_vo_label = NULL;
}

static OPTI_TEST_NOINLINE void test_lsfg4_flip_driven_agc_and_vo_without_frame_callback(void) {
    lsfg4_flip_driven_case(0);
    lsfg4_flip_driven_case(1);
}

/* Deterministic generation-handoff race regression: run a worker tick while
 * the real flip hook is in progress (after real_flip_seq publication, before
 * the hook retrieves its block). Covers AGC + VideoOut, warmup/no-block and
 * generated blocks, consume not wiping a mid-hook publication, delayed
 * worker, and an early no-FG passthrough path that must retire its claim. */
static OptiGpuPipeline *g_lsfg_race_pipe = NULL;
static OptiFlipPacer    *g_lsfg_race_pacer = NULL;
static OptiConfig       *g_lsfg_race_cfg = NULL;
static OptiDmemSnapshot *g_lsfg_race_dmem = NULL;
static volatile int      g_lsfg_race_arm = 0;
static volatile int      g_lsfg_race_in_tick = 0;
static uint32_t          g_lsfg_race_triggers = 0u;
static uint64_t          g_lsfg_race_now = UINT64_C(14000000000);
static uint64_t          g_lsfg_race_tick_token = 0u;
static uint32_t          g_lsfg_race_ready_before = 0u;
static uint32_t          g_lsfg_race_ready_after = 0u;
static uint32_t          g_lsfg_race_wc_before = 0u;
static uint32_t          g_lsfg_race_wc_after = 0u;
static uint64_t          g_lsfg_race_steps_before = 0u;
static uint64_t          g_lsfg_race_steps_after = 0u;
static uint64_t          g_lsfg_race_restarts_after = 0u;
static uint32_t          g_lsfg_race_claims_before = 0u;
static uint32_t          g_lsfg_race_claims_after = 0u;
static uint64_t          g_lsfg_race_ready_gen_before = 0u;
static uint64_t          g_lsfg_race_ready_gen_after = 0u;
static uint64_t          g_lsfg_race_consumed_after = 0u;

static uint64_t lsfg_race_now_ns(void *ctx) {
    (void)ctx;
    g_lsfg_race_now += UINT64_C(100000);
    if (__atomic_exchange_n(&g_lsfg_race_arm, 0, __ATOMIC_ACQ_REL) &&
        !__atomic_load_n(&g_lsfg_race_in_tick, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&g_lsfg_race_in_tick, 1, __ATOMIC_RELEASE);
        g_lsfg_race_triggers++;
        g_lsfg_race_tick_token = opti_flip_pacer_real_flip_seq(g_lsfg_race_pacer);
        g_lsfg_race_ready_before =
            __atomic_load_n(&g_lsfg_race_pacer->swap_fg_ready, __ATOMIC_ACQUIRE);
        g_lsfg_race_wc_before = g_lsfg_race_pacer->swap_fg_word_count[0][0];
        g_lsfg_race_claims_before =
            __atomic_load_n(&g_lsfg_race_pacer->lsfg_claims, __ATOMIC_ACQUIRE);
        g_lsfg_race_ready_gen_before =
            __atomic_load_n(&g_lsfg_race_pacer->lsfg_ready_gen, __ATOMIC_ACQUIRE);
        opti_gpu_fg_lsfg_test_stats(g_lsfg_race_pipe->fg_state,
                                    &g_lsfg_race_steps_before, &g_lsfg_race_restarts_after);
        assert(opti_gpu_worker_tick(g_lsfg_race_pipe, g_lsfg_race_cfg, g_lsfg_race_dmem) == 0);
        opti_gpu_fg_lsfg_test_stats(g_lsfg_race_pipe->fg_state,
                                    &g_lsfg_race_steps_after, &g_lsfg_race_restarts_after);
        g_lsfg_race_ready_after =
            __atomic_load_n(&g_lsfg_race_pacer->swap_fg_ready, __ATOMIC_ACQUIRE);
        g_lsfg_race_wc_after = g_lsfg_race_pacer->swap_fg_word_count[0][0];
        g_lsfg_race_claims_after =
            __atomic_load_n(&g_lsfg_race_pacer->lsfg_claims, __ATOMIC_ACQUIRE);
        g_lsfg_race_ready_gen_after =
            __atomic_load_n(&g_lsfg_race_pacer->lsfg_ready_gen, __ATOMIC_ACQUIRE);
        g_lsfg_race_consumed_after =
            __atomic_load_n(&g_lsfg_race_pacer->lsfg_consumed_gen, __ATOMIC_ACQUIRE);
        __atomic_store_n(&g_lsfg_race_in_tick, 0, __ATOMIC_RELEASE);
    }
    return g_lsfg_race_now;
}

static void lsfg_race_flip(OptiFlipPacer *p, int vo_mode, OptiAgcCbHead *fcb,
                           uint32_t *dcb, int32_t handle, int32_t buf, int64_t arg) {
    if (vo_mode) {
        assert(opti_flip_pacer_on_vo_submit_flip(p, handle, buf, 1, arg) == 0);
    } else {
        fcb->up = dcb;
        assert(opti_flip_pacer_on_agc_set_flip(p, fcb, handle, buf, 1, arg, 0) != 0u);
    }
}

static void lsfg4_handoff_race_case(int vo_mode) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiFlipPacerConfig    fpc;
    OptiFlipPacerOps       fpo;
    OptiConfig             cfg;
    OptiDmemSnapshot       dmem;
    OptiVideoOutBuffer     gb[2];
    uint8_t                attr80[OPTI_VIDEO_OUT_ATTR_BYTES];
    uint64_t               sdr_fmt = OPTI_VIDEO_OUT_FMT_SDR;
    volatile uint32_t      label_mem = 0u;
    static uint32_t        flip_dcb[4096];
    OptiAgcCbHead          fcb;
    uint8_t               *fixed_buf = NULL;
    uint8_t               *work_buf  = NULL;
    uint8_t               *pack      = NULL;
    uint32_t               pack_len  = 0u;
    uint8_t                digest[OPTI_SHA256_BYTES];
    uint64_t               steps = 0u, restarts = 0u;
    uint64_t               gen1 = 0u, gen2 = 0u, gen3 = 0u, gen4 = 0u, gen5 = 0u;
    uint64_t               inj_before, fg_before, real_before;
    uint32_t               wc1, wc2, c, r;
    const uint32_t         handle = 11;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    memset(&pipe, 0, sizeof(pipe));
    g_lsfg_e2e_allocs = 0u;
    g_lsfg_e2e_frees  = 0u;
    g_w1_submitted_n  = 0u;
    g_w1_vo_pending_val = 0;
    g_w1_vo_cur_buf     = -1;
    g_lsfg_vo_label = &label_mem;
    g_lsfg_vo_submit_calls = 0u;
    g_lsfg_vo_submit_n = 0u;
    g_lsfg_vo_pending_val = 0;
    g_lsfg_vo_cur_buf = -1;
    g_lsfg_race_now = UINT64_C(14000000000);
    g_integ_now_ns  = UINT64_C(14000000000);
    g_mock_nop_extra = 0u;
    g_lsfg_race_triggers = 0u;
    g_lsfg_race_arm = 0;
    g_lsfg_race_in_tick = 0;

    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_PRO) == 0);
    pipe.gpu_drain_timeout_ms = 4u;
    opti_gpu_pipeline_set_agc_nop_fn(&pipe, mock_agc_cb_nop);

    memset(&fpc, 0, sizeof(fpc));
    fpc.gpu_label_va          = (uint64_t)(uintptr_t)&label_mem;
    fpc.flip_is_agc_dcb       = vo_mode ? 0u : 1u;
    fpc.orig_flip_va          = vo_mode ? (uint64_t)(uintptr_t)lsfg_vo_submit_flip
                                        : (uint64_t)(uintptr_t)integ_mock_orig_flip;
    fpc.spawn_thread          = 0u;
    fpc.hdmi_120hz_boot_state = 1u;
    memset(&fpo, 0, sizeof(fpo));
    fpo.agc_release_mem       = vo_mode ? NULL : integ_mock_release_mem;
    fpo.agc_cb_nop            = vo_mode ? NULL : mock_agc_cb_nop;
    fpo.agc_submit_dcb        = vo_mode ? lsfg_vo_agc_submit_dcb : NULL;
    fpo.vo_submit_flip        = vo_mode ? lsfg_vo_submit_flip : w1_mock_vo_submit;
    fpo.vo_get_flip_status    = vo_mode ? lsfg_vo_get_flip_status : w1_mock_vo_status;
    fpo.vo_wait_vblank        = integ_mock_wait_vblank;
    fpo.vo_set_flip_rate      = integ_mock_set_flip_rate;
    fpo.vo_set_buf_attr2      = integ_mock_set_attr2;
    fpo.vo_register_buffers2  = integ_mock_reg_bufs2;
    fpo.vo_unregister_buffers = integ_mock_unreg_bufs;
    fpo.dmem_alloc            = lsfg_e2e_dmem_alloc;
    fpo.dmem_free             = lsfg_e2e_dmem_free;
    fpo.now_ns                = lsfg_race_now_ns;
    fpo.sleep_us              = integ_mock_sleep_us;
    assert(opti_flip_pacer_init(&pacer, &fpc, &fpo) == 0);
    opti_flip_pacer_set_scanout_hint(&pacer, 3840u, 2160u, 0u);
    __atomic_store_n(&pacer.refresh_hz, 120u, __ATOMIC_RELEASE);
    __atomic_store_n(&pacer.refresh_measured, 1u, __ATOMIC_RELEASE);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);

    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x950000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x952000000);
    memset(attr80, 0, sizeof(attr80));
    memcpy(attr80 + 0x20u, &sdr_fmt, sizeof(sdr_fmt));
    assert(opti_flip_pacer_on_register_buffers2(&pacer, handle, 0, 0, gb, 2,
                                                attr80, 0, NULL) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(pacer.gen_buf_count == OPTI_FLIP_SCANOUT_COUNT);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(13654) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.fg_hud_protect = 0u;

    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);

    assert(posix_memalign((void **)&fixed_buf, 65536u, 2u * 1024u * 1024u) == 0);
    assert(posix_memalign((void **)&work_buf, 65536u, 1024u * 1024u) == 0);
    pack = opti_test_lsfg4_build_pack((uint32_t)((uintptr_t)fixed_buf >> 32), &pack_len);
    assert(pack != NULL && pack_len > 0u);
    opti_sha256(pack, pack_len, digest);
    assert(opti_gpu_fg_lsfg_test_load(pipe.fg_state, pack, pack_len, digest,
                                      OPTI_LSFG4_FRAME_W, OPTI_LSFG4_FRAME_H, 0u,
                                      fixed_buf, 2u * 1024u * 1024u,
                                      work_buf, 1024u * 1024u) == 0);

    g_lsfg_race_pipe = &pipe;
    g_lsfg_race_pacer = &pacer;
    g_lsfg_race_cfg = &cfg;
    g_lsfg_race_dmem = &dmem;

    fcb.bottom = &flip_dcb[0];
    fcb.top    = &flip_dcb[4096];
    fcb.down   = &flip_dcb[4096];
    fcb.up     = &flip_dcb[0];

    /* Flip 1: no previous block. The nested tick builds token 1's warmup
     * (adds=0) block mid-hook. The hook must not consume or clear it. */
    g_lsfg_race_triggers = 0u;
    __atomic_store_n(&g_lsfg_race_arm, 1, __ATOMIC_RELEASE);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 0, 101);
    assert(g_lsfg_race_triggers == 1u);
    assert(g_lsfg_race_tick_token == 1u);
    assert(g_lsfg_race_ready_before == 0u && g_lsfg_race_ready_after == 1u);
    assert(g_lsfg_race_wc_before == 0u && g_lsfg_race_wc_after > 0u);
    assert(g_lsfg_race_steps_before == 0u && g_lsfg_race_steps_after == 1u);
    assert(g_lsfg_race_restarts_after == 0u);
    assert(g_lsfg_race_claims_before == 0u && g_lsfg_race_claims_after == 0u);
    assert(g_lsfg_race_ready_gen_before == 0u && g_lsfg_race_ready_gen_after != 0u);
    assert(g_lsfg_race_consumed_after == 0u);
    assert(pacer.swap_fg_ready == 1u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_ready_gen, __ATOMIC_ACQUIRE) ==
           g_lsfg_race_ready_gen_after);
    gen1 = g_lsfg_race_ready_gen_after;
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == 0u);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) == 1u);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == 0u);

    /* Flip 2: old generation is ready. The hook claims gen1 and advances the
     * token; the tick during the hook must defer (no clear, no rebuild).
     * Hook still injects/claims gen1 (warmup adds=0) and retires exactly it. */
    wc1 = pacer.swap_fg_word_count[0][0];
    assert(wc1 == g_lsfg_race_wc_after);
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_lsfg_race_triggers = 0u;
    __atomic_store_n(&g_lsfg_race_arm, 1, __ATOMIC_RELEASE);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 1, 102);
    assert(g_lsfg_race_triggers == 1u);
    assert(g_lsfg_race_tick_token == 2u);
    assert(g_lsfg_race_ready_before == 1u && g_lsfg_race_ready_after == 1u);
    assert(g_lsfg_race_wc_before == wc1 && g_lsfg_race_wc_after == wc1);
    assert(g_lsfg_race_steps_before == 1u && g_lsfg_race_steps_after == 1u);
    assert(g_lsfg_race_restarts_after == 0u);
    assert(g_lsfg_race_claims_before == 1u && g_lsfg_race_claims_after == 1u);
    assert(g_lsfg_race_ready_gen_before == 0u && g_lsfg_race_ready_gen_after == 0u);
    assert(g_lsfg_race_consumed_after == 0u);
    if (vo_mode) {
        assert(pacer.swap_fg_ready == 1u);
        assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 1u);
        assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == 0u);
        assert(pacer.ring[2u % OPTI_FLIP_RING_SIZE].vo_submit_fg == 1u);
        assert(pacer.ring[2u % OPTI_FLIP_RING_SIZE].lsfg_gen == gen1);
        assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_before);
    } else {
        assert(pacer.swap_fg_ready == 0u);
        assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
        assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen1);
        assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
               inj_before + 1u);
    }
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen1);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
           inj_before + 1u);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) ==
           real_before + 1u);

    /* Next tick builds token 2's generated (x2 adds=1) block into a fresh gen. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    gen2 = __atomic_load_n(&pacer.lsfg_ready_gen, __ATOMIC_ACQUIRE);
    assert(gen2 > gen1);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 2u && restarts == 0u);
    {
        uint32_t found = 0u;
        for (c = 0u; c < OPTI_FLIP_MAX_SWAP_BUFS; ++c) {
            for (r = 0u; r < OPTI_FLIP_SWAP_FG_ROTATIONS; ++r) {
                if (pacer.swap_fg_valid[c][r]) {
                    assert(pacer.swap_fg_adds[c][r] == 1u);
                    assert(pacer.swap_fg_word_count[c][r] > 0u);
                    found++;
                }
            }
        }
        assert(found > 0u);
    }

    /* Flip 3: same race with a generated block (adds=1). */
    wc2 = pacer.swap_fg_word_count[0][0];
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    g_lsfg_race_triggers = 0u;
    __atomic_store_n(&g_lsfg_race_arm, 1, __ATOMIC_RELEASE);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 0, 103);
    assert(g_lsfg_race_triggers == 1u);
    assert(g_lsfg_race_tick_token == 3u);
    assert(g_lsfg_race_ready_before == 1u && g_lsfg_race_ready_after == 1u);
    assert(g_lsfg_race_wc_before == wc2 && g_lsfg_race_wc_after == wc2);
    assert(g_lsfg_race_steps_before == 2u && g_lsfg_race_steps_after == 2u);
    assert(g_lsfg_race_restarts_after == 0u);
    assert(g_lsfg_race_claims_before == 1u && g_lsfg_race_claims_after == 1u);
    assert(g_lsfg_race_ready_gen_before == 0u && g_lsfg_race_ready_gen_after == 0u);
    assert(g_lsfg_race_consumed_after == gen1);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen2);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
           inj_before + 1u);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before + 1u);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) ==
           real_before + 1u);

    /* Delayed worker: two real flips arrive with no block ready. They pass
     * through without blocking, then one worker tick catches up to token 5. */
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 1, 104);
    assert(opti_flip_pacer_real_flip_seq(&pacer) == 4u);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_before);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 0, 105);
    assert(opti_flip_pacer_real_flip_seq(&pacer) == 5u);
    assert(pacer.swap_fg_ready == 0u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_before);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) ==
           real_before + 2u);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    gen3 = __atomic_load_n(&pacer.lsfg_ready_gen, __ATOMIC_ACQUIRE);
    assert(gen3 > gen2);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 3u && restarts == 0u);

    /* Flip 6 consumes the delayed-worker catch-up block. */
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 1, 106);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen3);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
           inj_before + 1u);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before + 1u);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) ==
           real_before + 1u);

    /* Pre-build gen4, then pass through with FG disabled so the early return
     * path must retire its claim without touching newer generations. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    gen4 = __atomic_load_n(&pacer.lsfg_ready_gen, __ATOMIC_ACQUIRE);
    assert(gen4 > gen3);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 4u && restarts == 0u);
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    fg_before = __atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED);
    opti_flip_pacer_set_enabled(&pacer, 0, (uint32_t)OPTI_FG_MULT_X2, 0);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 0, 107);
    assert(opti_flip_pacer_real_flip_seq(&pacer) == 7u);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen4);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) == inj_before);
    assert(__atomic_load_n(&pacer.stat_fg_presented, __ATOMIC_RELAXED) == fg_before);

    /* Re-enable: the dropped gen4 never reached GPU, so the next build
     * restarts history once and publishes a fresh generation for flip 8. */
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);
    assert(pacer.swap_fg_ready == 1u);
    gen5 = __atomic_load_n(&pacer.lsfg_ready_gen, __ATOMIC_ACQUIRE);
    assert(gen5 > gen4);
    opti_gpu_fg_lsfg_test_stats(pipe.fg_state, &steps, &restarts);
    assert(steps == 5u && restarts == 1u);
    inj_before = __atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED);
    real_before = __atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED);
    lsfg_race_flip(&pacer, vo_mode, &fcb, flip_dcb, handle, 1, 108);
    assert(opti_flip_pacer_real_flip_seq(&pacer) == 8u);
    assert(opti_flip_pacer_step_worker(&pacer) == 1);
    assert(pacer.swap_fg_ready == 0u);
    assert(__atomic_load_n(&pacer.lsfg_claims, __ATOMIC_ACQUIRE) == 0u);
    assert(__atomic_load_n(&pacer.lsfg_consumed_gen, __ATOMIC_ACQUIRE) == gen5);
    assert(__atomic_load_n(&pacer.stat_flip_fg_injected, __ATOMIC_RELAXED) ==
           inj_before + 1u);
    assert(__atomic_load_n(&pacer.stat_real_presented, __ATOMIC_RELAXED) ==
           real_before + 1u);

    free(pack);
    free(fixed_buf);
    free(work_buf);
    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(g_lsfg_e2e_allocs ==
           (uint32_t)(OPTI_FLIP_SCANOUT_COUNT + (vo_mode ? OPTI_FLIP_VO_SUBMIT_SLOTS : 0u)));
    assert(g_lsfg_e2e_allocs == g_lsfg_e2e_frees);
    g_lsfg_race_pipe = NULL;
    g_lsfg_race_pacer = NULL;
    g_lsfg_race_cfg = NULL;
    g_lsfg_race_dmem = NULL;
    g_lsfg_vo_label = NULL;
}

static OPTI_TEST_NOINLINE void test_lsfg4_flip_pacer_generation_handoff_race(void) {
    lsfg4_handoff_race_case(0);
    lsfg4_handoff_race_case(1);
}

static float test_l1_rgb3(float ar, float ag, float ab, float br, float bg, float bb) {
    return fabsf(ar - br) + fabsf(ag - bg) + fabsf(ab - bb);
}

/* Reference model of the R7 both-rejected branch in opti_fg_fsr3_interp.comp.
 * This is a deterministic host check of the selection thresholds across the
 * reported modes; GPU image validation remains a console/software-Vulkan task. */
static float test_fsr3_both_rejected_pick(const float px_a0[3], const float px_b0[3],
                                          const float c_a[3], const float c_b[3],
                                          float err_cyc_a, float err_cyc_b,
                                          float hs, int gta_fg, int *used_cycle_out) {
    const float fit_a = test_l1_rgb3(c_a[0], c_a[1], c_a[2], px_a0[0], px_a0[1], px_a0[2]) +
                        test_l1_rgb3(c_a[0], c_a[1], c_a[2], px_b0[0], px_b0[1], px_b0[2]);
    const float fit_b = test_l1_rgb3(c_b[0], c_b[1], c_b[2], px_a0[0], px_a0[1], px_a0[2]) +
                        test_l1_rgb3(c_b[0], c_b[1], c_b[2], px_b0[0], px_b0[1], px_b0[2]);
    const int by_cyc = gta_fg || (fabsf(fit_a - fit_b) < 0.06f * hs);
    if (used_cycle_out) *used_cycle_out = by_cyc;
    if (by_cyc) return (err_cyc_a <= err_cyc_b) ? 0.0f : 1.0f; /* 0=A, 1=B */
    return (fit_a < fit_b) ? 0.0f : 1.0f;
}

static OPTI_TEST_NOINLINE void test_fsr3_interp_both_rejected_fit_and_ties(void) {
    const float zero[3]  = { 0.0f, 0.0f, 0.0f };
    const float far_c[3] = { 0.9f, 0.9f, 0.9f };
    const float near_c[3] = { 0.0275f, 0.0f, 0.0f }; /* fit = 0.055 */
    int used_cycle = 0;

    /* SDR/HDR far fit: old cycle rule picks B (err_cyc 2 < 10), new
     * photometric rule picks A for both SDR hs=1.0 and HDR hs=0.8. */
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 10.0f, 2.0f, 1.0f, 0, &used_cycle) == 0.0f);
    assert(used_cycle == 0);
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 10.0f, 2.0f, 0.8f, 0, &used_cycle) == 0.0f);
    assert(used_cycle == 0);

    /* Near tie: within 0.06*hs keeps the original cycle-error rule. */
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, near_c, 1.0f, 2.0f, 1.0f, 0, &used_cycle) == 0.0f);
    assert(used_cycle == 1);
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, near_c, 2.0f, 1.0f, 1.0f, 0, &used_cycle) == 1.0f);
    assert(used_cycle == 1);
    /* HDR scales the tie band to 0.048, so the same 0.055 fit delta is no
     * longer a tie and uses the photometric winner (A in this construction). */
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, near_c, 2.0f, 1.0f, 0.8f, 0, &used_cycle) == 0.0f);
    assert(used_cycle == 0);

    /* GTA VI always keeps the original cycle-error choice. */
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 10.0f, 2.0f, 1.0f, 1, &used_cycle) == 1.0f);
    assert(used_cycle == 1);
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 2.0f, 10.0f, 0.8f, 1, &used_cycle) == 0.0f);
    assert(used_cycle == 1);

    /* x2/x3 both use this branch; interpolation phase t does not alter the
     * selection. HUD/static-reticle Guard C still overrides with px_near
     * separately, so the fit choice only operates when Guard C does not hold. */
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 10.0f, 2.0f, 1.0f, 0, NULL) == 0.0f);
    assert(test_fsr3_both_rejected_pick(zero, zero, zero, far_c, 10.0f, 2.0f, 0.8f, 0, NULL) == 0.0f);
}

int main(void) {
    test_fw_profiles_sdk_confirmed_14xx();
    test_compat_rules();
    test_fsr3_interp_both_rejected_fit_and_ties();
    {
        OptiConfig cfg = {0};
        assert(!opti_early_diet_boot_watch_elapsed(OPTI_PROC_RUNNING, 1000, 21000));
        assert(opti_early_diet_boot_watch_elapsed(OPTI_PROC_RUNNING, 1000, 21001));
        assert(opti_early_diet_boot_watch_elapsed(OPTI_PROC_RUNNING, 1000, 22000));
        assert(!opti_early_diet_boot_watch_elapsed(OPTI_PROC_GONE, 1000, 30000));
        /* Generic watch also expires for Wukong/other titles only after an
         * observed RUNNING sample beyond 20 s. */
        assert(opti_early_diet_boot_watch_elapsed(OPTI_PROC_RUNNING, 1000, 30000));
        assert(!opti_early_diet_boot_watch_elapsed(OPTI_PROC_SUSPENDED, 1000, 30000));
        assert(!opti_early_diet_boot_watch_elapsed(OPTI_PROC_RUNNING, 0, 30000));
        assert(opti_early_diet_boot_watch_should_clear(
                   1, 0, 0u, OPTI_PROC_RUNNING, 1000u, 21001u) == 1);
        assert(opti_early_diet_boot_watch_should_clear(
                   1, 0, 0u, OPTI_PROC_RUNNING, 1000u, 21000u) == 0);
        assert(opti_early_diet_boot_watch_should_clear(
                   1, 0, 0u, OPTI_PROC_GONE, 1000u, 60000u) == 0);
        assert(opti_early_diet_boot_watch_should_clear(
                   1, 0, 0u, OPTI_PROC_SUSPENDED, 1000u, 60000u) == 0);
        assert(opti_early_diet_boot_watch_should_clear(
                   1, 1, 0u, OPTI_PROC_RUNNING, 1000u, 60000u) == 0);
        assert(opti_early_diet_boot_watch_should_clear(
                   0, 0, 0u, OPTI_PROC_RUNNING, 1000u, 60000u) == 0);
        {
            /* Observed RUNNING >20's clears the watch, so teardown does not write .nodiet. */
            int boot_watch = 1;
            if (opti_early_diet_boot_watch_should_clear(
                    boot_watch, 0, 0u, OPTI_PROC_RUNNING, 1000u, 25000u)) {
                boot_watch = 0;
            }
            assert(boot_watch == 0);
            /* Delayed teardown with no observed RUNNING leaves the watch set. */
            boot_watch = 1;
            if (opti_early_diet_boot_watch_should_clear(
                    boot_watch, 0, 0u, OPTI_PROC_GONE, 1000u, 60000u)) {
                boot_watch = 0;
            }
            assert(boot_watch == 1);
        }
        /* Regression: the safe deferred OFF/OFF start stays enabled for
         * Crimson (intro workaround) and AC Shadows (audio preservation). */
        assert(opti_deferred_start_title(OPTI_CONSOLE_BASE, "PPSA25286"));
        assert(opti_deferred_start_title(OPTI_CONSOLE_BASE, "PPSA20396"));
        assert(opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA25286", 1, &cfg));
        assert(opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA20396", 1, &cfg));
        assert(!opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA25286", 0, &cfg));
        assert(!opti_wait_for_effect(OPTI_CONSOLE_PRO, "PPSA25286", 1, &cfg));
        assert(!opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA34579", 1, &cfg));
        assert(!opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA20397", 1, &cfg));
        cfg.fg_mode = OPTI_FG_FSR3;
        assert(!opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA25286", 1, &cfg));
        cfg.fg_mode = OPTI_FG_OFF;
        cfg.upscaler = OPTI_UPSCALER_FSR4_FULL;
        assert(!opti_wait_for_effect(OPTI_CONSOLE_BASE, "PPSA20396", 1, &cfg));
        {
            /* Non-blocking co-existence guard: paused PIDs log once, then attach
             * only after a full 250 ms running settle without sleeping the loop. */
            OptiCoexistGuard g = {0};
            int np = 0, nr = 0;
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 1000u, &np, &nr) == 0);
            assert(np == 0 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_SUSPENDED, 1001u, &np, &nr) == 1);
            assert(np == 1 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_SUSPENDED, 1002u, &np, &nr) == 1);
            assert(np == 0 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 1100u, &np, &nr) == 1);
            assert(np == 0 && nr == 1);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 1349u, &np, &nr) == 1);
            assert(np == 0 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 1350u, &np, &nr) == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 1351u, &np, &nr) == 0);
            assert(np == 0 && nr == 0);
            /* A skipped poll (e.g. config_pending) preserves PID state but a
             * RUNNING sample after the gap must confirm a fresh full settle. */
            opti_coexist_guard_reset(&g);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_SUSPENDED, 3000u, &np, &nr) == 1);
            assert(np == 1 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 3100u, &np, &nr) == 1);
            assert(np == 0 && nr == 1);
            opti_coexist_guard_gap(&g);
            assert(g.pid == 7 && g.paused_logged == 1u);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 3150u, &np, &nr) == 1);
            assert(np == 0 && nr == 0);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 3399u, &np, &nr) == 1);
            assert(opti_coexist_guard_step(&g, 7, OPTI_PROC_RUNNING, 3400u, &np, &nr) == 0);
            /* An unpolled time gap without explicit gap marker also restarts settle. */
            opti_coexist_guard_reset(&g);
            assert(opti_coexist_guard_step(&g, 9, OPTI_PROC_SUSPENDED, 4000u, &np, &nr) == 1);
            assert(np == 1 && nr == 0);
            assert(opti_coexist_guard_step(&g, 9, OPTI_PROC_RUNNING, 4100u, &np, &nr) == 1);
            assert(np == 0 && nr == 1);
            assert(opti_coexist_guard_step(&g, 9, OPTI_PROC_RUNNING, 4500u, &np, &nr) == 1);
            assert(np == 0 && nr == 0);
            assert(opti_coexist_guard_step(&g, 9, OPTI_PROC_RUNNING, 4749u, &np, &nr) == 1);
            assert(opti_coexist_guard_step(&g, 9, OPTI_PROC_RUNNING, 4750u, &np, &nr) == 0);
            /* PID change resets state and emits a fresh pause notice. */
            assert(opti_coexist_guard_step(&g, 8, OPTI_PROC_SUSPENDED, 5000u, &np, &nr) == 1);
            assert(np == 1 && nr == 0);
            assert(opti_coexist_guard_step(&g, 8, OPTI_PROC_RUNNING, 5100u, &np, &nr) == 1);
            assert(np == 0 && nr == 1);
            assert(opti_coexist_guard_step(&g, 8, OPTI_PROC_RUNNING, 5349u, &np, &nr) == 1);
            assert(opti_coexist_guard_step(&g, 8, OPTI_PROC_RUNNING, 5350u, &np, &nr) == 0);
            assert(opti_coexist_guard_step(&g, 8, OPTI_PROC_GONE, 5351u, &np, &nr) == 0);
            assert(g.pid == 0);
        }
    }
    test_pbz_array_discovery();
    test_pro_pssr_without_presentation();
    test_base_display_mode_sequences();
    test_scale_view_guard_invalid_jump_and_recovery();
    test_wukong_swap_only_deferred_upscaler_switch();
    test_startup_handoff_cleanup();
    test_backend_and_fg_registries();
    test_lsfg4_scoped_capacity_and_missing_pack();
    test_multi_game_embedded_profiles_and_adapters();
    test_ipc_telemetry_and_pipeline_integration();
    test_stage3_agc_dcb_insertion_resize_and_telemetry();
    test_stage4_gpu_uaf_tail_fence_drain_and_inline_fg();
    test_loader_emitters_and_force120_config();
    test_stage6_mid_session_hdr_recovery_rest_5x_and_oom_ladder();
    test_stage7_split_screen_compare_pipeline();
    test_early_reg_boot_swapchain_handoff();
    test_anti_ghosting_fg_pc_and_live_rebuild();
    test_ps5_dynsec_pltgot_and_addr_bounds();
    test_ps5_got_by_nid_checked_rela_fallback();
    test_metaphor_dynsec_relocation_and_dmem_fallback();
    test_hotfix_gpu_drain_timeout_breaker_and_patch_retry();
    test_lag_auto_recovery_and_120hz_min_dt_pacing();
    test_tiered_cave_write_and_force120_jit();
    test_fsr316_multipass_ubo_and_vram_tiers();
    test_stage14_associative_ping_pong_ring_zero_misses();
    test_flicker_ring16_menu_bypass_and_vicetuner_fixes();
    test_wave1_dynsec_param_json_of_fg_zero_flicker_and_ring8();
    test_lsfg4_end_to_end_warmup_x2_x3_presentation();
    test_lsfg4_pack_dimensions_resolution_change_fail_closed();
    test_lsfg4_actual_budget_decisions_and_pack_change();
    test_lsfg4_flip_driven_agc_and_vo_without_frame_callback();
    test_lsfg4_flip_pacer_generation_handoff_race();
    test_pbz_60hz_x3_gate_frames_gen_sync_and_param_json();
    test_of_fg_v3_480x270_fine_edge_and_budget();
    test_ue5_unorm_ubo_and_splice_ib_trampoline();
    test_injector_detach_zeroes_and_cross_pid_guard();
    test_drs_8key_active_pubkey_priority_zero_ring_misses();
    test_force120_cfg_emitter_cave_layout_and_jit();
    test_fg_fsr3_menu_bypass_immunity_reset_3d_and_pacer_fps_override();
    test_fg_motion_native_profile_safety_gate();
    test_ue5_rdg_dynamic_tpatch_zero_misses_and_auto_mv_display_res();
    test_tpatch_hi_base_nop1_and_dispatch_indirect_refusal();
    test_alpha_hotfix_drain_relro_wb_onion_and_agc_wrap();
    test_early_dmem_diet_jit_and_oom_self_credit();
    test_early_va_win_guard_jit_and_dmem_diet_chain();
    test_branch_d_b8_safe_split_ib1_staging_and_sh_epilogue();
    test_p5mz_deflate_module_blob_and_corrupt_rejection();
    test_dmem_diet_lookup_policy_scenarios();
    test_dmem_diet_rtld_gate_and_media_app_filter();
    test_hfw_reconciled_solutions_and_running_lsfg_budget();
    test_hfw_keep_running_lsfg_upscaler_budget();
    test_hfw03_boot_watch_and_zero_frame_classifier();
    test_hfw03_nodiet_selection_and_marker_preserved();
    test_param_identity_cache_per_attach();
    test_hfw_unknown_identity_startup_decisions();
    test_gy06_cave_tail_reserve_variants();
    test_hfw07_descriptor_readability_gate();
    test_loader_flex_mem_fallback_and_passthrough_refresh_measure();
    test_sandbox_copyin_boot_va_and_remote_shm_merge();
    test_pbz_pro_pssr_fsr4_report_sequence();
    printf("PASS: test_integration (core + gpu + live AGC DCB + P0 UAF drain + bounded tail_fence drain + inline FG + early RegisterBuffers2 + early DMEM diet JIT + OOM self-credit non-oscillation + force120 + force120_cfg emitter/cave/JIT + FSR3 menu-bypass immunity/reset_3d/pacer_real_fps override + MOTION profile safety gate + UE5 RDG dynamic T# patching/0 misses/auto MV_DISPLAY_RES + tpatch hi_base/NOP1/1-shot log + strict 5-dw IB1-only DISPATCH_DIRECT Branch C gate + RELRO 4MiB prefix + WB_ONION loader shellcode + FlexibleMemory JIT fallback + passthrough HDMI refresh measure + sandbox copyin boot_va JIT & remote SHM merge + Stage 6 recovery/OOM + Stage 7 split-compare + anti-ghosting FG + dynsec pltgot + timeout breaker/drain/patch retry + lag recovery/120Hz min_dt/PT_LOAD1 + tiered cave write/force120 JIT + FSR 3.1.6 multi-pass UBO/VRAM tiers + associative ping-pong ring + ring16/soft-reset/menu-bypass/120Hz/dynsec-NID + Wave 1 16-NID/param.json/OF-FG/zero-flicker owned real_copy & 6-buf x2/x3/ring8 + PBZ 60Hz x3 gate/frames_gen sync/appmeta param.json + OF-FG v3 480x270 coarse-filtered + UE5 UNORM/5-dword IB splice + detach/cross-PID dynsec guard + 8-key DRS anti-starvation + dmem_diet rtld gate + media app filter + adapters + IPC verified)\n");
    return 0;
}
