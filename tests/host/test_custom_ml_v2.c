/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host ASan/UBSan unit test suite for Prism5 Custom ML v2 (manifest_version = 2)
 * Vulkan compute graph parser, kernel reuse across 64+ steps, grid calculation,
 * push-constant packing, require_fp16 fail-closed guard, manifest-driven VRAM
 * estimation, and scripts/pack_dlss_byo.py --dry-run round-trip validation.
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "opti_backend.h"
#include "opti_config.h"
#include "gpu/d4rk_engine.h"
#include "gpu/fsr4i8_engine.h"
#include "gpu/gpu_internal.h"
#include "gpu/vk_context.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static void write_file_bytes(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(data, 1u, len, f) == len);
    fclose(f);
}

static void write_dummy_spv(const char *path) {
    static const uint32_t k_spv[8] = {
        0x07230203u, 0x00010300u, 0u, 1u, 0u, 0u, 0u, 0u
    };
    write_file_bytes(path, k_spv, sizeof(k_spv));
}

static void rm_rf_tmp(const char *dir) {
    char cmd[512];
    if (!dir || strncmp(dir, "/tmp/prism5_ml_test_", 20u) != 0) {
        return;
    }
    if (snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir) < (int)sizeof(cmd)) {
        int rc = system(cmd);
        (void)rc;
    }
}

/* =========================================================================
 * Test 1: Legacy v1 Manifest Backwards Compatibility & Security Rejections
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_manifest_v1_compat(void) {
    const char *v1_ini =
        "# Legacy Custom ML v1 manifest\n"
        "scratch_bytes = 8388608\n"
        "weight0 = w_enc.bin\n"
        "weight1 = w_dec.bin\n"
        "pass0 = pass0.spv\n"
        "pass1 = pass1.spv\n"
        "pass2 = pass2.spv\n";
    OptiMlManifestV2 m;

    assert(opti_ml_parse_manifest_str(v1_ini, &m) == 0);
    assert(m.manifest_version == OPTI_ML_MANIFEST_V1);
    assert(strcmp(m.arch_tag, "custom") == 0);
    assert(m.require_fp16 == 0u);
    assert(m.scratch_bytes == (UINT64_C(8) << 20));
    assert(m.weight_count == 2u);
    assert(strcmp(m.weight_files[0], "w_enc.bin") == 0);
    assert(strcmp(m.weight_files[1], "w_dec.bin") == 0);
    assert(m.kernel_count == 3u);
    assert(m.step_count == 3u);
    assert(strcmp(m.kernel_files[0], "pass0.spv") == 0);
    assert(m.steps[2].kernel_idx == 2u);
    assert(m.steps[2].grid_basis == (uint32_t)OPTI_ML_GRID_OUTPUT);
    assert(m.steps[2].push_bytes == 0u);

    /* Reject unsupported version, path traversal, and oversized scratch */
    assert(opti_ml_parse_manifest_str("manifest_version = 99\npass0 = a.spv\n", &m) < 0);
    assert(opti_ml_parse_manifest_str("pass0 = ../escape.spv\n", &m) < 0);
    assert(opti_ml_parse_manifest_str("weight0 = /etc/passwd\npass0 = a.spv\n", &m) < 0);
    assert(opti_ml_parse_manifest_str("scratch_bytes = 999999999\npass0 = a.spv\n", &m) < 0);
    assert(opti_ml_parse_manifest_str("extra_history_count = 32\npass0 = a.spv\n", &m) < 0);
    assert(opti_ml_parse_manifest_str("# empty\n", &m) < 0);
    printf("[PASS] test_manifest_v1_compat\n");
}

/* =========================================================================
 * Test 2: v2 Manifest Parsing, 4 Kernels Reused Across 72 Steps & Push Packing
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_manifest_v2_kernel_reuse_72_steps(void) {
    char             *ini = (char *)calloc(1u, 32768u);
    size_t            pos = 0u;
    OptiMlManifestV2  m;
    OptiMlStepPush    push;
    uint32_t          i;

    assert(ini != NULL);
    pos += (size_t)snprintf(ini + pos, 32768u - pos,
                            "manifest_version = 2\n"
                            "arch_tag = swin_k\n"
                            "require_fp16 = 1\n"
                            "scratch_bytes = 16777216\n"
                            "extra_history_count = 1\n"
                            "weight0 = weights.bin\n"
                            "kernel0 = builtin:opti_ml_conv1x1\n"
                            "kernel1 = builtin:opti_ml_conv3x3\n"
                            "kernel2 = builtin:opti_ml_swin_attn\n"
                            "kernel3 = builtin:opti_ml_dfn_reconstruct\n");

    for (i = 0u; i < 72u; ++i) {
        const uint32_t ki    = (i == 71u) ? 3u : (i % 3u);
        const char    *basis = (i == 71u) ? "output" : ((i % 7u == 0u) ? "fixed" : "render");
        const uint32_t div   = (i == 71u) ? 1u : ((i % 2u) ? 2u : 4u);
        const uint32_t woff  = i * 128u;
        const char    *skp   = (i % 4u == 0u) ? "none" : "4096";
        const uint32_t flags = (uint32_t)(OPTI_ML_FLAG_ACT_GELU |
                                          ((i & 1u) ? OPTI_ML_FLAG_SWAP_SCRATCH : 0u));
        pos += (size_t)snprintf(ini + pos, 32768u - pos,
                                "step%u = %u,%s,%u,%u,8,8,1,%u,%u,%u,%u,%s,32,32,0x%x,%u\n",
                                (unsigned)i, (unsigned)ki, basis, (unsigned)div, (unsigned)div,
                                (unsigned)woff, (unsigned)(woff + 64u),
                                (unsigned)(i * 16u), (unsigned)(i * 32u),
                                skp, (unsigned)flags, (unsigned)(100u + i));
    }

    assert(opti_ml_parse_manifest_str(ini, &m) == 0);
    assert(m.manifest_version == OPTI_ML_MANIFEST_V2);
    assert(strcmp(m.arch_tag, "swin_k") == 0);
    assert(m.require_fp16 == 1u);
    assert(m.scratch_bytes == (UINT64_C(16) << 20));
    assert(m.extra_history_count == 1u);
    assert(m.kernel_count == 4u);
    assert(m.step_count == 72u);
    assert(strcmp(m.kernel_files[2], "builtin:opti_ml_swin_attn") == 0);

    /* Verify push-constant packing on step 0 (skip=none) and step 71 (output DFN) */
    assert(m.steps[0].push_bytes == (uint32_t)sizeof(OptiMlStepPush));
    memcpy(&push, m.steps[0].push_data, sizeof(push));
    assert(push.w_off == 0u);
    assert(push.b_off == 64u);
    assert(push.skip_off == OPTI_ML_OFFSET_NONE);
    assert(push.c_in == 32u && push.c_out == 32u);
    assert(push.flags == (uint32_t)OPTI_ML_FLAG_ACT_GELU);
    assert(push.param0 == 100u);

    memcpy(&push, m.steps[71].push_data, sizeof(push));
    assert(m.steps[71].kernel_idx == 3u);
    assert(m.steps[71].grid_basis == (uint32_t)OPTI_ML_GRID_OUTPUT);
    assert(push.w_off == 71u * 128u);
    assert(push.skip_off == 4096u);
    assert((push.flags & (uint32_t)OPTI_ML_FLAG_SWAP_SCRATCH) != 0u);
    assert(push.param0 == 171u);

    /* Reject invalid kernel_idx, malformed step tuple, and sparse step holes */
    assert(opti_ml_parse_manifest_str(
        "manifest_version = 2\nkernel0 = builtin:opti_ml_conv1x1\n"
        "step0 = 5,render,1,1,8,8,1,0,none,0,0,none,16,16,0\n", &m) < 0);
    assert(opti_ml_parse_manifest_str(
        "manifest_version = 2\nkernel0 = builtin:opti_ml_conv1x1\n"
        "step0 = 0,render,1,1,8\n", &m) < 0);
    assert(opti_ml_parse_manifest_str(
        "manifest_version = 2\nkernel0 = builtin:opti_ml_conv1x1\n"
        "step1 = 0,render,1,1,8,8,1,0,none,0,0,none,16,16,0\n", &m) < 0);

    free(ini);
    printf("[PASS] test_manifest_v2_kernel_reuse_72_steps\n");
}

/* =========================================================================
 * Test 3: Per-Step Grid Calculation (RENDER, OUTPUT, FIXED)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_step_grid_calculation(void) {
    OptiMlStepDesc s;
    uint32_t       gx = 0u, gy = 0u, gz = 0u, aw = 0u, ah = 0u;

    /* RENDER basis /2 on 1920x1080 with 8x8 tile -> active 960x540 -> 120x68 */
    memset(&s, 0, sizeof(s));
    s.grid_basis = (uint32_t)OPTI_ML_GRID_RENDER;
    s.div_x = 2u; s.div_y = 2u; s.tile_x = 8u; s.tile_y = 8u; s.gz = 1u;
    opti_ml_step_compute_grid(&s, 1920u, 1080u, 3840u, 2160u, &gx, &gy, &gz, &aw, &ah);
    assert(aw == 960u && ah == 540u);
    assert(gx == 120u && gy == 68u && gz == 1u);

    /* RENDER basis /8 on 1280x720 with 8x8 tile -> active 160x90 -> 20x12 */
    s.div_x = 8u; s.div_y = 8u;
    opti_ml_step_compute_grid(&s, 1280u, 720u, 2560u, 1440u, &gx, &gy, &gz, &aw, &ah);
    assert(aw == 160u && ah == 90u);
    assert(gx == 20u && gy == 12u && gz == 1u);

    /* OUTPUT basis /1 on 3840x2160 with 16x16 tile -> 240x135 */
    s.grid_basis = (uint32_t)OPTI_ML_GRID_OUTPUT;
    s.div_x = 1u; s.div_y = 1u; s.tile_x = 16u; s.tile_y = 16u; s.gz = 2u;
    opti_ml_step_compute_grid(&s, 1920u, 1080u, 3840u, 2160u, &gx, &gy, &gz, &aw, &ah);
    assert(aw == 3840u && ah == 2160u);
    assert(gx == 240u && gy == 135u && gz == 2u);

    /* FIXED basis passes tile_x/tile_y/gz directly */
    s.grid_basis = (uint32_t)OPTI_ML_GRID_FIXED;
    s.tile_x = 32u; s.tile_y = 16u; s.gz = 4u;
    opti_ml_step_compute_grid(&s, 1920u, 1080u, 3840u, 2160u, &gx, &gy, &gz, &aw, &ah);
    assert(gx == 32u && gy == 16u && gz == 4u);
    assert(aw == 32u && ah == 16u);
    printf("[PASS] test_step_grid_calculation\n");
}

/* =========================================================================
 * Test 4: require_fp16 Fail-Closed Guard, Missing Packs & Custom ML Info
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_require_fp16_guard_and_lifecycle(void) {
    char                   root[128];
    char                   pack_fp16[192];
    char                   pack_fp32[192];
    char                   fpath[256];
    uint8_t                weights[1024];
    OptiBackendInitParams  ip;
    OptiVkContext          vk_no_fp16;
    OptiVkContext          vk_yes_fp16;
    OptiFrameInputs        fin;
    OptiConfig             cfg;
    OptiInlineBlock        blk;
    OptiCustomMlInfo       info;
    void                  *st = NULL;
    const char            *m_req1 =
        "manifest_version = 2\n"
        "arch_tag = cnn_e\n"
        "require_fp16 = 1\n"
        "scratch_bytes = 4194304\n"
        "weight0 = weights.bin\n"
        "kernel0 = builtin:opti_ml_conv1x1\n"
        "kernel1 = custom_head.spv\n"
        "step0 = 0,render,1,1,8,8,1,0,none,0,0,none,16,16,66\n"
        "step1 = 1,output,1,1,8,8,1,64,none,0,0,none,16,4,384\n";
    const char            *m_req0 =
        "manifest_version = 2\n"
        "arch_tag = custom_cnn\n"
        "require_fp16 = 0\n"
        "scratch_bytes = 4194304\n"
        "weight0 = weights.bin\n"
        "kernel0 = builtin:opti_ml_conv1x1\n"
        "step0 = 0,output,1,1,8,8,1,0,none,0,0,none,16,4,192\n";

    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld", (long)getpid());
    snprintf(pack_fp16, sizeof(pack_fp16), "%s/dlss_e", root);
    snprintf(pack_fp32, sizeof(pack_fp32), "%s/open_cnn", root);
    (void)mkdir(root, 0755);
    (void)mkdir(pack_fp16, 0755);
    (void)mkdir(pack_fp32, 0755);
    memset(weights, 0x3Cu, sizeof(weights));

    snprintf(fpath, sizeof(fpath), "%s/manifest.ini", pack_fp16);
    write_file_bytes(fpath, m_req1, strlen(m_req1));
    snprintf(fpath, sizeof(fpath), "%s/weights.bin", pack_fp16);
    write_file_bytes(fpath, weights, sizeof(weights));
    snprintf(fpath, sizeof(fpath), "%s/custom_head.spv", pack_fp16);
    write_dummy_spv(fpath);

    snprintf(fpath, sizeof(fpath), "%s/manifest.ini", pack_fp32);
    write_file_bytes(fpath, m_req0, strlen(m_req0));
    snprintf(fpath, sizeof(fpath), "%s/weights.bin", pack_fp32);
    write_file_bytes(fpath, weights, sizeof(weights));

    memset(&vk_no_fp16, 0, sizeof(vk_no_fp16));
    memset(&vk_yes_fp16, 0, sizeof(vk_yes_fp16));
    vk_yes_fp16.fp16_storage_ready = 1u;
    vk_yes_fp16.fp16_arith_ready   = 1u;

    opti_config_init_defaults(&cfg);
    opti_frame_inputs_init(&fin);
    fin.render_width  = 1280u;
    fin.render_height = 720u;
    fin.output_width  = 2560u;
    fin.output_height = 1440u;

    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 1280u;
    ip.render_height     = 720u;
    ip.output_width      = 2560u;
    ip.output_height     = 1440u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = root;
    ip.custom_backend_id = "dlss_e";

    /* Case A: require_fp16 = 1 with NULL vk_ctx -> MUST fail closed! */
    ip.vk_ctx = NULL;
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 0u);
    assert(info.fp16_active == 0u);
    assert(info.step_count == 0u);
    assert(strstr(info.detail, "FP16 required") != NULL);
    memset(&blk, 0, sizeof(blk));
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) < 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    /* Case B: require_fp16 = 1 with FP16-disabled vk_ctx -> MUST fail closed! */
    ip.vk_ctx = &vk_no_fp16;
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 0u && strstr(info.detail, "FP16 required") != NULL);
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) < 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    /* Case C: require_fp16 = 1 with FP16-capable vk_ctx -> loads & prepares cleanly! */
    ip.vk_ctx = &vk_yes_fp16;
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 1u);
    assert(info.fp16_active == 1u);
    assert(info.manifest_version == 2u);
    assert(info.step_count == 2u);
    assert(strstr(info.detail, "FP16") != NULL);
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
    assert(blk.word_count > 0u);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    /* Case D: require_fp16 = 0 with NULL vk_ctx -> loads cleanly in FP32-pack mode! */
    ip.vk_ctx            = NULL;
    ip.custom_backend_id = "open_cnn";
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 1u && info.fp16_active == 0u && info.step_count == 1u);
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    /* Case E: Missing pack -> fails closed cleanly with helpful detail */
    ip.custom_backend_id = "nonexistent_pack";
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 0u && strstr(info.detail, "pack missing") != NULL);
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) < 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    rm_rf_tmp(root);
    printf("[PASS] test_require_fp16_guard_and_lifecycle\n");
}

/* =========================================================================
 * Test 5: Manifest-Driven VRAM Estimation & Base PS5 Budget Enforcement
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_manifest_driven_vram_estimate(void) {
    char                  root[128];
    char                  light_dir[192];
    char                  heavy_dir[192];
    char                  fpath[256];
    uint8_t              *big_w;
    uint64_t              est_light;
    uint64_t              est_heavy;
    OptiBackendInitParams ip;
    void                 *st = NULL;
    const char           *m_light =
        "manifest_version = 2\n"
        "arch_tag = cnn_e\n"
        "require_fp16 = 0\n"
        "scratch_bytes = 8388608\n"
        "extra_history_count = 0\n"
        "weight0 = weights.bin\n"
        "kernel0 = builtin:opti_ml_conv1x1\n"
        "step0 = 0,output,1,1,8,8,1,0,none,0,0,none,16,4,192\n";
    const char           *m_heavy =
        "manifest_version = 2\n"
        "arch_tag = swin_k\n"
        "require_fp16 = 0\n"
        "scratch_bytes = 67108864\n"
        "extra_history_count = 2\n"
        "weight0 = weights.bin\n"
        "kernel0 = builtin:opti_ml_conv1x1\n"
        "step0 = 0,output,1,1,8,8,1,0,none,0,0,none,16,4,192\n";

    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld_vram", (long)getpid());
    snprintf(light_dir, sizeof(light_dir), "%s/light", root);
    snprintf(heavy_dir, sizeof(heavy_dir), "%s/heavy", root);
    (void)mkdir(root, 0755);
    (void)mkdir(light_dir, 0755);
    (void)mkdir(heavy_dir, 0755);

    big_w = (uint8_t *)calloc(1u, 4u << 20);
    assert(big_w != NULL);

    snprintf(fpath, sizeof(fpath), "%s/manifest.ini", light_dir);
    write_file_bytes(fpath, m_light, strlen(m_light));
    snprintf(fpath, sizeof(fpath), "%s/weights.bin", light_dir);
    write_file_bytes(fpath, big_w, 1u << 20); /* 1 MiB */

    snprintf(fpath, sizeof(fpath), "%s/manifest.ini", heavy_dir);
    write_file_bytes(fpath, m_heavy, strlen(m_heavy));
    snprintf(fpath, sizeof(fpath), "%s/weights.bin", heavy_dir);
    write_file_bytes(fpath, big_w, 4u << 20); /* 4 MiB */
    free(big_w);

    est_light = opti_ml_estimate_pack_vram_bytes(root, "light", 2560u, 1440u);
    est_heavy = opti_ml_estimate_pack_vram_bytes(root, "heavy", 2560u, 1440u);

    /* Heavy has 2x64MiB scratch (+112 MiB), +2 extra 1440p RGBA16F (~58 MiB), +3 MiB weights */
    assert(est_light > (UINT64_C(60) << 20) && est_light < (UINT64_C(110) << 20));
    assert(est_heavy > est_light + (UINT64_C(150) << 20));

    /* Enforce tight Base PS5 budget: light fits, heavy is cleanly rejected (-2) */
    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 1280u;
    ip.render_height     = 720u;
    ip.output_width      = 2560u;
    ip.output_height     = 1440u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = root;
    ip.vram_budget_bytes = est_light + (UINT64_C(8) << 20);

    ip.custom_backend_id = "heavy";
    assert(g_opti_backend_custom_ml.estimate_vram_bytes(&ip) == est_heavy);
    assert(g_opti_backend_custom_ml.init(&st, &ip) == -2);
    assert(st == NULL);

    ip.custom_backend_id = "light";
    assert(g_opti_backend_custom_ml.estimate_vram_bytes(&ip) == est_light);
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    g_opti_backend_custom_ml.shutdown(st);

    rm_rf_tmp(root);
    printf("[PASS] test_manifest_driven_vram_estimate\n");
}

/* =========================================================================
 * Test 6: End-to-End scripts/pack_dlss_byo.py --dry-run Round-Trip (E & K)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pack_dlss_byo_dry_run_roundtrip(void) {
    char                   root[128];
    char                   dir_e[192];
    char                   dir_k[192];
    char                   cmd[512];
    char                   mpath[256];
    char                   wpath[256];
    struct stat            sb;
    OptiMlManifestV2       me;
    OptiMlManifestV2       mk;
    OptiVkContext          vk_fp16;
    OptiBackendInitParams  ip;
    OptiCustomMlInfo       info;
    OptiFrameInputs        fin;
    OptiConfig             cfg;
    OptiInlineBlock        blk;
    void                  *st = NULL;
    uint32_t               i;

    if (stat("scripts/pack_dlss_byo.py", &sb) != 0) {
        printf("[SKIP] test_pack_dlss_byo_dry_run_roundtrip (run from repo root)\n");
        return;
    }

    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld_byo", (long)getpid());
    snprintf(dir_e, sizeof(dir_e), "%s/dlss_e", root);
    snprintf(dir_k, sizeof(dir_k), "%s/dlss_k", root);
    (void)mkdir(root, 0755);

    snprintf(cmd, sizeof(cmd),
             "python3 scripts/pack_dlss_byo.py --preset e --dry-run --out '%s' >/dev/null",
             dir_e);
    assert(system(cmd) == 0);

    snprintf(cmd, sizeof(cmd),
             "python3 scripts/pack_dlss_byo.py --preset k --dry-run --out '%s' >/dev/null",
             dir_k);
    assert(system(cmd) == 0);

    /* Parse & validate Preset E (cnn_e) */
    snprintf(mpath, sizeof(mpath), "%s/manifest.ini", dir_e);
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir_e);
    assert(opti_ml_parse_manifest_file(mpath, &me) == 0);
    assert(stat(wpath, &sb) == 0 && sb.st_size > 0 && (sb.st_size % 4) == 0);
    assert(me.manifest_version == OPTI_ML_MANIFEST_V2);
    assert(strcmp(me.arch_tag, "cnn_e") == 0);
    assert(me.require_fp16 == 1u);
    assert(me.kernel_count == 3u && me.step_count == 24u);
    for (i = 0u; i < me.step_count; ++i) {
        OptiMlStepPush p;
        memcpy(&p, me.steps[i].push_data, sizeof(p));
        assert(p.w_off < (uint32_t)(sb.st_size / 4));
        if (p.b_off != OPTI_ML_OFFSET_NONE) {
            assert(p.b_off < (uint32_t)(sb.st_size / 4));
        }
        assert(p.src_off < (uint32_t)(me.scratch_bytes / 4u));
        assert(p.dst_off < (uint32_t)(me.scratch_bytes / 4u));
        if (p.skip_off != OPTI_ML_OFFSET_NONE) {
            assert(p.skip_off < (uint32_t)(me.scratch_bytes / 4u));
        }
    }

    /* Parse & validate Preset K (swin_k) */
    snprintf(mpath, sizeof(mpath), "%s/manifest.ini", dir_k);
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir_k);
    assert(opti_ml_parse_manifest_file(mpath, &mk) == 0);
    assert(stat(wpath, &sb) == 0 && sb.st_size > 0 && (sb.st_size % 4) == 0);
    assert(mk.manifest_version == OPTI_ML_MANIFEST_V2);
    assert(strcmp(mk.arch_tag, "swin_k") == 0);
    assert(mk.require_fp16 == 1u);
    assert(mk.kernel_count == 4u && mk.step_count == 48u);

    /* Load both packs through g_opti_backend_custom_ml with FP16 enabled */
    memset(&vk_fp16, 0, sizeof(vk_fp16));
    vk_fp16.fp16_storage_ready = 1u;
    vk_fp16.fp16_arith_ready   = 1u;
    opti_config_init_defaults(&cfg);
    opti_frame_inputs_init(&fin);
    fin.render_width  = 1280u; fin.render_height = 720u;
    fin.output_width  = 2560u; fin.output_height = 1440u;

    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 1280u; ip.render_height = 720u;
    ip.output_width      = 2560u; ip.output_height = 1440u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = root;
    ip.vk_ctx            = &vk_fp16;

    ip.custom_backend_id = "dlss_e";
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 1u && info.fp16_active == 1u && info.step_count == 24u);
    assert(info.vram_mib > 100u);
    memset(&blk, 0, sizeof(blk));
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    ip.custom_backend_id = "dlss_k";
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 1u && info.fp16_active == 1u && info.step_count == 48u);
    memset(&blk, 0, sizeof(blk));
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
    g_opti_backend_custom_ml.shutdown(st);

    rm_rf_tmp(root);
    printf("[PASS] test_pack_dlss_byo_dry_run_roundtrip\n");
}

/* =========================================================================
 * Test 7: countervolts/d4r Preset K Engine (D4RK0002 + D4RKP501 + Arena)
 * ========================================================================= */
static void write_le32_buf(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static uint32_t alloc_synth_d4rk_span(uint32_t *cursor_f16, uint32_t elems) {
    uint32_t aligned_cur = (*cursor_f16 + 15u) & ~15u;
    *cursor_f16 = aligned_cur + ((elems + 15u) & ~15u);
    return aligned_cur;
}

static OPTI_TEST_NOINLINE void test_d4rk_preset_k_engine(void) {
    uint8_t             offsets_buf[OPTI_D4RK_OFFSETS_FILE_BYTES];
    uint32_t            ly_off[OPTI_D4RK_LAYERS][OPTI_D4RK_OFFSETS_PER_LAYER];
    uint32_t            cursor_f16 = 0u;
    uint32_t            i;
    uint32_t            h;
    uint32_t            ch;
    size_t              w_bytes;
    uint16_t           *w_f16;
    uint8_t            *lut_16;
    uint8_t             lut_1[OPTI_D4RK_TABLE_BYTES];
    OptiD4rkModel       model;
    char                err[128];
    OptiD4rkShape       shape;
    OptiD4rkLayerGeom   win[OPTI_D4RK_LAYERS];
    uint32_t            grp_trim[OPTI_D4RK_LAYERS][2];
    uint32_t            grp_full[OPTI_D4RK_LAYERS][2];
    OptiD4rkArenaLayout arena;
    OptiD4rkDispatchItem plan[48];
    uint32_t            n_disp;
    char                root[128];
    char                raw_dir[192];
    char                pack_dir[192];
    char                fpath[256];
    char                cmd[512];
    struct stat         sb;
    OptiBackendInitParams ip;
    OptiCustomMlInfo    info;
    OptiFrameInputs     fin;
    OptiConfig          cfg;
    OptiInlineBlock     blk;
    void               *st = NULL;

    /* 1. Build a complete 11-layer synthetic D4RK0002 model with unique sentinels */
    memset(ly_off, 0, sizeof(ly_off));
    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        const uint32_t c  = g_opti_d4rk_channels[i];
        const uint32_t nh = g_opti_d4rk_heads[i];
        ly_off[i][0] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
        ly_off[i][1] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
        ly_off[i][2] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
        ly_off[i][3] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
        for (h = 0u; h < nh; ++h) {
            ly_off[i][4u + 5u * h] = alloc_synth_d4rk_span(&cursor_f16, c * 32u);
            ly_off[i][5u + 5u * h] = alloc_synth_d4rk_span(&cursor_f16, c * 32u);
            ly_off[i][6u + 5u * h] = alloc_synth_d4rk_span(&cursor_f16, c * 32u);
            ly_off[i][7u + 5u * h] = alloc_synth_d4rk_span(&cursor_f16, 4096u);
            ly_off[i][8u + 5u * h] = alloc_synth_d4rk_span(&cursor_f16, 32u * c);
        }
        for (ch = 0u; ch < c / 8u; ++ch) {
            ly_off[i][44u + 3u * ch] = alloc_synth_d4rk_span(&cursor_f16, c * 32u);
            ly_off[i][45u + 3u * ch] = alloc_synth_d4rk_span(&cursor_f16, 512u);
            ly_off[i][46u + 3u * ch] = alloc_synth_d4rk_span(&cursor_f16, 32u * c);
        }
        if (i < 5u) {
            const uint32_t mn = (g_opti_d4rk_merged[i] + 15u) & ~15u;
            ly_off[i][104] = alloc_synth_d4rk_span(&cursor_f16, 4u * c * mn);
            ly_off[i][105] = alloc_synth_d4rk_span(&cursor_f16, 16u * mn);
        }
        if (i >= 6u) {
            const uint32_t cl = g_opti_d4rk_channels[i - 1u];
            ly_off[i][104] = alloc_synth_d4rk_span(&cursor_f16, cl * 4u * c);
            ly_off[i][105] = alloc_synth_d4rk_span(&cursor_f16, 16u * 4u * c);
        }
        if (i == 0u) {
            ly_off[i][106] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
            ly_off[i][107] = alloc_synth_d4rk_span(&cursor_f16, 16u * c);
        }
        if (i == 10u) {
            ly_off[i][106] = alloc_synth_d4rk_span(&cursor_f16, c * 48u);
            ly_off[i][107] = alloc_synth_d4rk_span(&cursor_f16, 16u * 48u);
        }
    }

    w_bytes = (size_t)cursor_f16 * 2u;
    w_f16   = (uint16_t *)calloc(cursor_f16, sizeof(uint16_t));
    lut_16  = (uint8_t *)calloc(1u, OPTI_D4RK_FULL_LUT_BYTES);
    assert(w_f16 != NULL && lut_16 != NULL);
    memset(lut_1, 0x3Cu, sizeof(lut_1));
    memset(lut_16, 0x3Cu, OPTI_D4RK_FULL_LUT_BYTES);

    /* Fill enc0 embed_w [16x32] and head0 Q [32x32] with coordinate-tagged sentinels */
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t col = 0u; col < 32u; ++col) {
            w_f16[ly_off[0][106] + r * 32u + col] = (uint16_t)(0x1000u | (r << 6u) | col);
        }
    }
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t col = 0u; col < 32u; ++col) {
            w_f16[ly_off[0][4] + r * 32u + col] = (uint16_t)(0x2000u | (r << 5u) | col);
        }
    }
    /* Fill non-matrix tensors (g1, bo, attn table, b1, embed_b) with sequential sentinels */
    for (uint32_t k = 0u; k < 16u * 32u; ++k) {
        w_f16[ly_off[0][0] + k]   = (uint16_t)(0xA000u + k); /* g1 */
        w_f16[ly_off[0][1] + k]   = (uint16_t)(0xB000u + k); /* bo */
        w_f16[ly_off[0][107] + k] = (uint16_t)(0xC000u + k); /* embed_b */
    }
    for (uint32_t k = 0u; k < 4096u; ++k) {
        w_f16[ly_off[0][7] + k] = (uint16_t)(0xD000u + k); /* [64][64] attention table */
    }
    for (uint32_t k = 0u; k < 512u; ++k) {
        w_f16[ly_off[0][45] + k] = (uint16_t)(0xE000u + k); /* MLP b1 */
    }

    memcpy(offsets_buf, "D4RK0002", 8u);
    write_le32_buf(offsets_buf + 8u, OPTI_D4RK_LAYERS);
    write_le32_buf(offsets_buf + 12u, (uint32_t)w_bytes);
    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        for (uint32_t j = 0u; j < OPTI_D4RK_OFFSETS_PER_LAYER; ++j) {
            write_le32_buf(offsets_buf + 16u + (i * OPTI_D4RK_OFFSETS_PER_LAYER + j) * 4u,
                           ly_off[i][j]);
        }
    }

    /* 2. Load valid 16-table & 1-table models + verify selective matrix-only interleave */
    assert(opti_d4rk_load_from_buffers(offsets_buf, sizeof(offsets_buf),
                                       (const uint8_t *)w_f16, w_bytes,
                                       lut_16, OPTI_D4RK_FULL_LUT_BYTES,
                                       &model, err, sizeof(err)) == 0);
    assert(model.ssbo_blob != NULL);
    assert(model.lut_table_count == 16u);
    assert((model.lut_word_off * 4u) >= w_bytes);
    assert((model.offsets_word_off * 4u) >= (model.lut_word_off * 4u) + OPTI_D4RK_FULL_LUT_BYTES);

    {
        const uint16_t *packed = (const uint16_t *)(const void *)model.ssbo_blob;
        /* Verify 2D matrices (embed_w & Q) ARE row-pair interleaved (2i, 2i+1) */
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t col = 0u; col < 32u; ++col) {
                const uint32_t pair = r >> 1u;
                const uint32_t half = r & 1u;
                const uint16_t expect = (uint16_t)(0x1000u | (r << 6u) | col);
                assert(packed[ly_off[0][106] + (pair * 32u + col) * 2u + half] == expect);
            }
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            for (uint32_t col = 0u; col < 32u; ++col) {
                const uint32_t pair = r >> 1u;
                const uint32_t half = r & 1u;
                const uint16_t expect = (uint16_t)(0x2000u | (r << 5u) | col);
                assert(packed[ly_off[0][4] + (pair * 32u + col) * 2u + half] == expect);
            }
        }
        /* Verify non-matrix tensors (g1, bo, embed_b, [64][64] attn table, b1) are UNTOUCHED! */
        for (uint32_t k = 0u; k < 16u * 32u; ++k) {
            assert(packed[ly_off[0][0] + k] == (uint16_t)(0xA000u + k));
            assert(packed[ly_off[0][1] + k] == (uint16_t)(0xB000u + k));
            assert(packed[ly_off[0][107] + k] == (uint16_t)(0xC000u + k));
        }
        for (uint32_t k = 0u; k < 4096u; ++k) {
            assert(packed[ly_off[0][7] + k] == (uint16_t)(0xD000u + k));
        }
        for (uint32_t k = 0u; k < 512u; ++k) {
            assert(packed[ly_off[0][45] + k] == (uint16_t)(0xE000u + k));
        }
    }
    opti_d4rk_model_free(&model);

    /* 1-table LUT also accepted */
    assert(opti_d4rk_load_from_buffers(offsets_buf, sizeof(offsets_buf),
                                       (const uint8_t *)w_f16, w_bytes,
                                       lut_1, sizeof(lut_1),
                                       &model, err, sizeof(err)) == 0);
    assert(model.lut_table_count == 1u);
    opti_d4rk_model_free(&model);

    /* 3. Malformed rejections: bad magic, wrong count, truncated weights, unaligned, OOB, bad LUT */
    {
        uint8_t bad_off[OPTI_D4RK_OFFSETS_FILE_BYTES];
        memcpy(bad_off, offsets_buf, sizeof(bad_off));
        bad_off[7] = '1'; /* D4RK0001 */
        assert(opti_d4rk_load_from_buffers(bad_off, sizeof(bad_off),
                                           (const uint8_t *)w_f16, w_bytes,
                                           lut_1, sizeof(lut_1), &model, err, sizeof(err)) < 0);

        memcpy(bad_off, offsets_buf, sizeof(bad_off));
        write_le32_buf(bad_off + 8u, 10u); /* count != 11 */
        assert(opti_d4rk_load_from_buffers(bad_off, sizeof(bad_off),
                                           (const uint8_t *)w_f16, w_bytes,
                                           lut_1, sizeof(lut_1), &model, err, sizeof(err)) < 0);

        /* Truncated weights */
        assert(opti_d4rk_load_from_buffers(offsets_buf, sizeof(offsets_buf),
                                           (const uint8_t *)w_f16, w_bytes - 32u,
                                           lut_1, sizeof(lut_1), &model, err, sizeof(err)) < 0);

        /* Bad LUT size */
        assert(opti_d4rk_load_from_buffers(offsets_buf, sizeof(offsets_buf),
                                           (const uint8_t *)w_f16, w_bytes,
                                           lut_1, 12345u, &model, err, sizeof(err)) < 0);

        /* Unaligned tensor offset (slot 0 += 2) */
        memcpy(bad_off, offsets_buf, sizeof(bad_off));
        write_le32_buf(bad_off + 16u, ly_off[0][0] + 2u);
        assert(opti_d4rk_load_from_buffers(bad_off, sizeof(bad_off),
                                           (const uint8_t *)w_f16, w_bytes,
                                           lut_1, sizeof(lut_1), &model, err, sizeof(err)) < 0);

        /* OOB tensor offset */
        memcpy(bad_off, offsets_buf, sizeof(bad_off));
        write_le32_buf(bad_off + 16u, cursor_f16);
        assert(opti_d4rk_load_from_buffers(bad_off, sizeof(bad_off),
                                           (const uint8_t *)w_f16, w_bytes,
                                           lut_1, sizeof(lut_1), &model, err, sizeof(err)) < 0);
    }

    /* 4. Geometry, Cycle[8][2], trimming, kReconstructionTable, Arena <= 128 MiB, 45-step plan */
    {
        static const uint32_t k_res[3][2] = {
            { 1920u, 1080u }, { 2560u, 1440u }, { 3840u, 2160u }
        };
        for (uint32_t r = 0u; r < 3u; ++r) {
            assert(opti_d4rk_make_shape(k_res[r][0], k_res[r][1], &shape) == 0);
            assert(opti_d4rk_compute_arena(k_res[r][0], k_res[r][1],
                                           w_bytes + OPTI_D4RK_FULL_LUT_BYTES + 8192u, &arena) == 0);
            assert(arena.act_a_bytes > 0u && arena.act_a_bytes <= OPTI_D4RK_MAX_SSBO_BYTES);
            assert(arena.act_b_bytes > 0u && arena.act_b_bytes <= OPTI_D4RK_MAX_SSBO_BYTES);
            assert(arena.total_vram_bytes > (UINT64_C(90) << 20));
            assert(arena.total_vram_bytes < (UINT64_C(520) << 20));
        }
    }

    assert(opti_d4rk_make_shape(2560u, 1440u, &shape) == 0);
    assert(shape.tok_w == 640u && shape.tok_h == 384u);
    opti_d4rk_make_windows(&shape, 0u, win);
    assert(win[5].sx == 0 && win[5].sy == 2);
    assert(win[4].sx == 4 && win[4].sy == 0);
    assert(win[6].sx == 4 && win[6].sy == 0);
    opti_d4rk_make_windows(&shape, 7u, win);
    assert(win[5].sx == 6 && win[5].sy == 3);
    opti_d4rk_layer_groups(&shape, win, 1, grp_trim);
    opti_d4rk_layer_groups(&shape, win, 0, grp_full);
    assert(grp_trim[10][1] <= grp_full[10][1] && grp_trim[10][1] > 0u);

    /* Exact d4r kReconstructionTable: even index in [0..14] rising with scale ratio */
    assert(opti_d4rk_recon_table(2560u, 1440u, 2560u, 1440u) == 4u);  /* 1.0x -> 4 */
    assert(opti_d4rk_recon_table(2560u, 1440u, 1707u, 960u) == 10u);  /* 1.5x -> 10 */
    assert(opti_d4rk_recon_table(2560u, 1440u, 1280u, 720u) == 14u);  /* 2.0x -> 14 */
    assert(opti_d4rk_recon_table(2560u, 1440u, 854u, 480u) == 14u);   /* 3.0x -> clamped 14 */

    /* 45-step network plan: exact count + zero aliasing on every dispatch */
    assert(opti_d4rk_compute_arena(2560u, 1440u, w_bytes + 600000u, &arena) == 0);
    n_disp = opti_d4rk_build_net_plan(&shape, &arena, 1024u, 3u, plan);
    assert(n_disp == 45u);
    for (i = 0u; i < n_disp; ++i) {
        assert(plan[i].gx > 0u && plan[i].gy > 0u);
        assert(plan[i].pc.layer_idx < OPTI_D4RK_LAYERS);
        if (plan[i].shader_id == 2u) {
            assert(plan[i].gz == g_opti_d4rk_heads[plan[i].pc.layer_idx]);
        } else {
            assert(plan[i].gz == 1u);
        }
        assert(plan[i].pc.offsets_word_off == 1024u);
        if (plan[i].shader_id == 1u) {
            /* Pre/post writes to distinct ActA destination */
            assert(plan[i].pc.src_off != plan[i].pc.dst_off);
        }
        if (plan[i].shader_id == 3u && plan[i].pc.mode == OPTI_D4RK_PM_CHUNK_MLP) {
            /* Reads ActB[y_off], writes ActA[dst_off] (two distinct SSBOs) */
            assert(plan[i].pc.y_off == arena.y_off);
            assert((uint64_t)plan[i].pc.dst_off * 4u < arena.act_a_bytes);
        }
    }

    /* 5. End-to-end backend lifecycle: raw D4RK0002 drop-in + packed D4RKP501 + OOM guard */
    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld_d4rk", (long)getpid());
    snprintf(raw_dir, sizeof(raw_dir), "%s/d4r_raw", root);
    snprintf(pack_dir, sizeof(pack_dir), "%s/dlss_k", root);
    (void)mkdir(root, 0755);
    (void)mkdir(raw_dir, 0755);

    snprintf(fpath, sizeof(fpath), "%s/offsets.bin", raw_dir);
    write_file_bytes(fpath, offsets_buf, sizeof(offsets_buf));
    snprintf(fpath, sizeof(fpath), "%s/weights.bin", raw_dir);
    write_file_bytes(fpath, w_f16, w_bytes);
    snprintf(fpath, sizeof(fpath), "%s/lut.bin", raw_dir);
    write_file_bytes(fpath, lut_1, sizeof(lut_1));
    assert(opti_d4rk_dir_has_model(raw_dir) == 1);

    opti_config_init_defaults(&cfg);
    opti_frame_inputs_init(&fin);
    fin.render_width  = 1707u; fin.render_height = 960u;
    fin.output_width  = 2560u; fin.output_height = 1440u;

    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 1707u; ip.render_height = 960u;
    ip.output_width      = 2560u; ip.output_height = 1440u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = root;
    ip.custom_backend_id = "d4r_raw";

    assert(g_opti_backend_custom_ml.estimate_vram_bytes(&ip) ==
           opti_d4rk_estimate_vram_bytes(2560u, 1440u));
    assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded == 1u);
    assert(info.step_count == OPTI_D4RK_DISPATCH_COUNT);
    assert(strstr(info.detail, "d4r_k 11L (1tbl)") != NULL);
    memset(&blk, 0, sizeof(blk));
    assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
    g_opti_backend_custom_ml.shutdown(st);
    st = NULL;

    /* Tight-budget OOM guard refuses cleanly (-2) with zero leak */
    ip.vram_budget_bytes = UINT64_C(64) << 20;
    assert(g_opti_backend_custom_ml.init(&st, &ip) == -2);
    assert(st == NULL);
    ip.vram_budget_bytes = 0u;

    /* Packed D4RKP501 via scripts/pack_dlss_byo.py --preset k --d4r-synth */
    if (stat("scripts/pack_dlss_byo.py", &sb) == 0) {
        snprintf(cmd, sizeof(cmd),
                 "python3 scripts/pack_dlss_byo.py --preset k --d4r-synth --out '%s' >/dev/null",
                 pack_dir);
        assert(system(cmd) == 0);
        assert(opti_d4rk_dir_has_model(pack_dir) == 1);

        ip.custom_backend_id = "dlss_k";
        assert(g_opti_backend_custom_ml.init(&st, &ip) == 0 && st != NULL);
        opti_gpu_upscaler_get_ml_info(st, &info);
        assert(info.loaded == 1u);
        assert(info.step_count == OPTI_D4RK_DISPATCH_COUNT);
        assert(strstr(info.detail, "d4r_k 11L (16tbl)") != NULL);
        memset(&blk, 0, sizeof(blk));
        assert(g_opti_backend_custom_ml.prepare_block(st, &fin, &cfg, &blk) == 0);
        g_opti_backend_custom_ml.shutdown(st);
        st = NULL;
    }

    free(w_f16);
    free(lut_16);
    rm_rf_tmp(root);
    printf("[PASS] test_d4rk_preset_k_engine\n");
}

/* =========================================================================
 * Test 8: Clean-Room BYO AMD FSR 4 INT8 (FSR4P501) Engine, Arena & Packer
 * ========================================================================= */
static int ranges_overlap_u64(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return (a0 < b1 && b0 < a1) ? 1 : 0;
}

static void assert_fsr4i8_arena_valid(uint32_t ow, uint32_t oh, uint64_t expected_scratch) {
    OptiFsr4i8ArenaLayout ar;
    uint32_t              p;
    uint64_t              enc2_a0, enc2_a1;
    uint64_t              enc3_a0, enc3_a1;

    assert(opti_fsr4i8_compute_arena(ow, oh, &ar) == 0);
    assert((ar.w_pad & 7u) == 0u && ar.w_pad >= ow);
    assert((ar.h_pad & 7u) == 0u && ar.h_pad >= oh);
    assert(ar.scratch_bytes <= OPTI_FSR4I8_MAX_SSBO_BYTES);
    if (expected_scratch > 0u) {
        assert(ar.scratch_bytes == expected_scratch);
    }

    enc2_a0 = (uint64_t)ar.dst_word_off[2] * 4u;
    enc2_a1 = enc2_a0 + ar.l1_pixels * 16u;
    enc3_a0 = (uint64_t)ar.dst_word_off[5] * 4u;
    enc3_a1 = enc3_a0 + (ar.l1_pixels / 4u) * 32u;

    /* Verify skip offsets match producer outputs exactly */
    assert(ar.skip_word_off[9] == ar.dst_word_off[5]);
    assert(ar.skip_word_off[11] == ar.dst_word_off[2]);

    /* Verify every pass src/dst/skip fits in scratch and has zero illegal overlap */
    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        static const uint32_t k_in_mult[OPTI_FSR4I8_PASS_COUNT] = {
            0u, 16u, 16u, 16u, 8u, 8u, 8u, 4u, 4u, 4u, 8u, 8u, 16u, 16u
        };
        static const uint32_t k_out_mult[OPTI_FSR4I8_PASS_COUNT] = {
            16u, 16u, 16u, 8u, 8u, 8u, 4u, 4u, 4u, 8u, 8u, 16u, 16u, 0u
        };
        const uint64_t s0 = (uint64_t)ar.src_word_off[p] * 4u;
        const uint64_t s1 = s0 + ar.l1_pixels * k_in_mult[p];
        const uint64_t d0 = (uint64_t)ar.dst_word_off[p] * 4u;
        const uint64_t d1 = d0 + ar.l1_pixels * k_out_mult[p];

        if (k_in_mult[p] > 0u) {
            assert(s1 <= ar.scratch_bytes);
        }
        if (k_out_mult[p] > 0u) {
            assert(d1 <= ar.scratch_bytes);
        }
        if (k_in_mult[p] > 0u && k_out_mult[p] > 0u) {
            assert(!ranges_overlap_u64(s0, s1, d0, d1));
        }
        /* enc2_skip must remain untouched throughout P3..P11 */
        if (p >= 3u && p <= 11u && k_out_mult[p] > 0u) {
            assert(!ranges_overlap_u64(d0, d1, enc2_a0, enc2_a1));
        }
        /* enc3_skip must remain untouched throughout P6..P9 */
        if (p >= 6u && p <= 9u && k_out_mult[p] > 0u) {
            assert(!ranges_overlap_u64(d0, d1, enc3_a0, enc3_a1));
        }
    }
}

static OPTI_TEST_NOINLINE void test_fsr4i8_engine_and_byo_packer(void) {
    uint8_t               *pack;
    uint8_t               *bad;
    OptiFsr4i8PackHeader   hdr;
    OptiFsr4i8Model        model;
    OptiFsr4i8ArenaLayout  arena;
    OptiFsr4i8DispatchItem plan[OPTI_FSR4I8_PASS_COUNT];
    char                   err[128];
    uint32_t               p;
    uint32_t               k;
    char                   root[128];
    char                   dir_full[192];
    char                   dir_sharp[192];
    char                   dir_custom[192];
    char                   wpath[320];
    char                   cmd[512];
    struct stat            sb;
    OptiBackendInitParams  ip;
    OptiCustomMlInfo       info;
    OptiFrameInputs        fin;
    OptiConfig             cfg;
    OptiInlineBlock        blk;
    OptiUpscaleUbo         ubo;
    void                  *st = NULL;

    /* 1. Binary struct sizes & bit-exact INT8 -> FP16(w/128) LUT math */
    assert(sizeof(OptiFsr4i8PackHeader) == 64u);
    assert(sizeof(OptiFsr4i8PassMeta) == 128u);
    assert(sizeof(OptiFsr4i8Push) == 112u);
    assert(opti_fsr4i8_i8_to_fp16_div128(0)    == 0x0000u);
    assert(opti_fsr4i8_i8_to_fp16_div128(1)    == 0x2000u); /* +1/128 */
    assert(opti_fsr4i8_i8_to_fp16_div128(-1)   == 0xA000u); /* -1/128 */
    assert(opti_fsr4i8_i8_to_fp16_div128(64)   == 0x3800u); /* +0.5   */
    assert(opti_fsr4i8_i8_to_fp16_div128(-64)  == 0xB800u); /* -0.5   */
    assert(opti_fsr4i8_i8_to_fp16_div128(-128) == 0xBC00u); /* -1.0   */
    assert(opti_fsr4i8_i8_to_fp16_div128(127)  == 0x3BF0u); /* 127/128 */

    /* 2. Exact zero-overlap arena checks at 1080p, 1440p, 4K & odd DRS 1366x768 */
    assert_fsr4i8_arena_valid(1920u, 1080u, UINT64_C(20736000)); /* 19.78 MiB exact */
    assert_fsr4i8_arena_valid(2560u, 1440u, UINT64_C(36864000)); /* 35.16 MiB exact */
    assert_fsr4i8_arena_valid(3840u, 2160u, UINT64_C(82944000)); /* 79.10 MiB <= 128 MiB */
    assert_fsr4i8_arena_valid(1366u, 768u,  0u);
    assert(opti_fsr4i8_compute_arena(32u, 32u, &arena) != 0);

    /* fsr_int8_optimized (UBO bit 0) only gates POST's early padded-subpixel
     * CT2D skip (px >= out_w || py >= out_h). After the always-on in_bounds
     * cell exit, such subpixels exist iff 2*w1 x 2*h1 = w_pad x h_pad exceeds
     * output_w x output_h, i.e. a dimension is not a multiple of 8. Standard
     * 1080p/1440p/1800p/4K outputs have zero padded subpixels (flag is a no-op);
     * even DRS targets like 1366x768 and 1600x900 are reachable. */
    {
        static const uint32_t pad_cases[][3] = {
            { 3840u, 2160u, 0u },
            { 2560u, 1440u, 0u },
            { 3200u, 1800u, 0u },
            { 1366u, 768u, 1368u * 768u - 1366u * 768u },
            { 1600u, 900u, 1600u * 904u - 1600u * 900u }
        };
        for (unsigned i = 0; i < sizeof(pad_cases) / sizeof(pad_cases[0]); ++i) {
            uint64_t padded;
            assert(opti_fsr4i8_compute_arena(pad_cases[i][0], pad_cases[i][1], &arena) == 0);
            assert((uint64_t)arena.w1 * 2u == (uint64_t)arena.w_pad);
            assert((uint64_t)arena.h1 * 2u == (uint64_t)arena.h_pad);
            padded = (uint64_t)arena.w_pad * (uint64_t)arena.h_pad -
                     (uint64_t)pad_cases[i][0] * (uint64_t)pad_cases[i][1];
            assert(padded == (uint64_t)pad_cases[i][2]);
        }
    }

    /* 3. Build deterministic zero-AMD-data synth pack & validate load + 14-pass plan */
    pack = (uint8_t *)malloc(OPTI_FSR4I8_PACK_TOTAL_BYTES);
    bad  = (uint8_t *)malloc(OPTI_FSR4I8_PACK_TOTAL_BYTES);
    assert(pack != NULL && bad != NULL);
    assert(opti_fsr4i8_build_synth_pack(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES) == 0);
    assert(opti_fsr4i8_validate_pack_buffer(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES, &hdr, err, sizeof(err)) == 0);
    assert(hdr.version == OPTI_FSR4I8_VERSION && hdr.pass_count == OPTI_FSR4I8_PASS_COUNT);
    assert(hdr.preset_id == OPTI_FSR4I8_PRESET_SYNTH);

    assert(opti_fsr4i8_load_from_buffer(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES, &model, err, sizeof(err)) == 0);
    assert(model.ssbo_blob != NULL && model.ssbo_bytes == OPTI_FSR4I8_SSBO_TOTAL_BYTES);
    /* Synthetic resolution sweep, excluding any final resize or live old arena. */
    {
        static const uint32_t cases[][4] = {
            {3200u, 1800u, 196300u, 246367264u}, {2880u, 1620u, 159345u, 200517664u},
            {2560u, 1440u, 125120u, 159276064u}, {1920u, 1080u, 70770u, 91538464u},
            {3840u, 2160u, 281640u, 352812064u}
        };
        for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            assert(!opti_fsr4i8_compute_arena(cases[i][0], cases[i][1], &arena));
            assert(opti_fsr4i8_build_plan(&model, &arena, plan) == 14u);
            unsigned groups = 0;
            for (p = 0; p < 14u; ++p) groups += plan[p].gx * plan[p].gy;
            assert(groups == cases[i][2] && arena.total_vram_bytes == cases[i][3]);
            assert(plan[13].gx * 16u >= cases[i][0] && plan[13].gy * 16u >= cases[i][1]);
        }
    }
    assert(opti_fsr4i8_compute_arena(3840u, 2160u, &arena) == 0);
    assert(opti_fsr4i8_build_plan(&model, &arena, plan) == OPTI_FSR4I8_PASS_COUNT);
    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        const OptiFsr4i8PassMeta *pm = &model.passes[p];
        assert(plan[p].pass_idx == p);
        assert(plan[p].shader_id < OPTI_FSR4I8_SHADER_COUNT);
        assert(plan[p].gx > 0u && plan[p].gy > 0u && plan[p].gz == 1u);
        /* Verify all scratch offsets are strictly 16-byte (4-word) aligned and shifted >> 2u into uvec4 indices */
        assert((arena.src_word_off[p] & 3u) == 0u);
        assert((arena.dst_word_off[p] & 3u) == 0u);
        assert((arena.skip_word_off[p] & 3u) == 0u);
        assert(plan[p].pc.src_w_off  == (arena.src_word_off[p] >> 2u));
        assert(plan[p].pc.dst_w_off  == (arena.dst_word_off[p] >> 2u));
        assert(plan[p].pc.skip_w_off == (arena.skip_word_off[p] >> 2u));
        for (k = 0u; k < 4u; ++k) {
            if (pm->w_bytes[k] > 0u) {
                const uint32_t expected_w_word = (p == 0u)
                    ? (OPTI_FSR4I8_SSBO_P0_WORD_OFF + (pm->w_off[k] / 4u))
                    : (OPTI_FSR4I8_SSBO_FP16_WORD_OFF + (pm->w_off[k] / 2u));
                assert((expected_w_word & 3u) == 0u);
                assert(plan[p].pc.w_off[k] == (expected_w_word >> 2u));
            }
            if (pm->b_count[k] > 0u) {
                const uint32_t expected_b_word = OPTI_FSR4I8_SSBO_BIAS_WORD_OFF + (pm->b_off[k] / 4u);
                assert((expected_b_word & 3u) == 0u);
                assert(plan[p].pc.b_off[k] == (expected_b_word >> 2u));
            }
            assert(plan[p].pc.w_off[k] < OPTI_FSR4I8_SSBO_TOTAL_UVEC4);
            assert(plan[p].pc.b_off[k] < OPTI_FSR4I8_SSBO_TOTAL_UVEC4);
            assert(plan[p].pc.s_mul[k] == plan[p].pc.s_mul[k]);
        }
        /* Verify Win A folded 128.0f s_mul scaling parity (exact a_i8 * (w_i8/128) * 128*s_a*s_w) */
        if (pm->op_kind == OPTI_FSR4I8_OP_CNB || pm->op_kind == OPTI_FSR4I8_OP_FNB) {
            uint32_t j;
            for (j = 0u; j < 3u; ++j) {
                const float expect = 128.0f * pm->act_scale[j] * pm->w_scale[j];
                const float diff   = plan[p].pc.s_mul[j] - expect;
                assert(diff > -1e-6f && diff < 1e-6f);
            }
        } else if (pm->op_kind == OPTI_FSR4I8_OP_CONV2S2) {
            const float expect = 128.0f * pm->act_scale[0] * pm->w_scale[0];
            const float diff   = plan[p].pc.s_mul[0] - expect;
            assert(diff > -1e-6f && diff < 1e-6f);
        } else if (pm->op_kind == OPTI_FSR4I8_OP_FNB_CT2D || pm->op_kind == OPTI_FSR4I8_OP_POST) {
            uint32_t j;
            for (j = 0u; j < 4u; ++j) {
                const float expect = 128.0f * pm->act_scale[j] * pm->w_scale[j];
                const float diff   = plan[p].pc.s_mul[j] - expect;
                assert(diff > -1e-6f && diff < 1e-6f);
            }
        }
        /* Verify exact 8x8 (CNB/CONV2S2/POST) vs 8x4 (PRE/FNB/FNB_CT2D) dispatch grids */
        {
            const uint32_t tile_y = (pm->op_kind == OPTI_FSR4I8_OP_CNB ||
                                     pm->op_kind == OPTI_FSR4I8_OP_CONV2S2 ||
                                     pm->op_kind == OPTI_FSR4I8_OP_POST)
                                        ? 8u
                                        : 4u;
            uint32_t disp_w = arena.w1;
            uint32_t disp_h = arena.h1;
            if (p == 3u || p == 4u || p == 5u || p == 10u || p == 11u) {
                disp_w = arena.w2;
                disp_h = arena.h2;
            } else if (p == 6u || p == 7u || p == 8u || p == 9u) {
                disp_w = arena.w3;
                disp_h = arena.h3;
            }
            assert(plan[p].gx == (disp_w + 7u) / 8u);
            assert(plan[p].gy == (disp_h + tile_y - 1u) / tile_y);
        }
        /* Verify bit-exact contiguous tile8 weight repacking across all 35 tensors (123,392 FP16 weights) */
        {
            const uint32_t *ssbo_w = (const uint32_t *)(const void *)model.ssbo_blob;
            uint32_t        s_idx;
            for (s_idx = 0u; s_idx < 4u; ++s_idx) {
                uint32_t nblk = 0u, nf = 0u, ku4 = 0u;
                uint32_t b, f, kk, lane;
                if (pm->w_bytes[s_idx] == 0u) {
                    continue;
                }
                if (pm->op_kind == OPTI_FSR4I8_OP_PRE) {
                    nblk = 1u; nf = 16u; ku4 = 4u;
                } else if (pm->op_kind == OPTI_FSR4I8_OP_CNB || pm->op_kind == OPTI_FSR4I8_OP_POST) {
                    if (s_idx == 0u)      { nblk = 1u; nf = 16u; ku4 = 18u; }
                    else if (s_idx == 1u) { nblk = 1u; nf = 32u; ku4 = 2u; }
                    else if (s_idx == 2u) { nblk = 1u; nf = 16u; ku4 = 4u; }
                    else                  { nblk = 4u; nf = 8u;  ku4 = 2u; }
                } else if (pm->op_kind == OPTI_FSR4I8_OP_CONV2S2) {
                    nblk = 1u; nf = pm->c_out; ku4 = pm->c_in >> 1u;
                } else {
                    if (s_idx == 0u)      { nblk = 1u; nf = pm->c_in >> 1u; ku4 = 18u; }
                    else if (s_idx == 1u) { nblk = 1u; nf = pm->c_in * 2u;  ku4 = pm->c_in >> 3u; }
                    else if (s_idx == 2u) { nblk = 1u; nf = pm->c_in;       ku4 = pm->c_in >> 2u; }
                    else                  { nblk = 4u; nf = pm->c_out;      ku4 = pm->c_in >> 3u; }
                }
                for (b = 0u; b < nblk; ++b) {
                    const uint32_t bbase = b * nf * ku4;
                    for (f = 0u; f < nf; ++f) {
                        for (kk = 0u; kk < ku4; ++kk) {
                            const uint32_t src_u4 = bbase + f * ku4 + kk;
                            const uint32_t dst_u4 = plan[p].pc.w_off[s_idx] +
                                                    bbase + (f & ~7u) * ku4 + kk * 8u + (f & 7u);
                            for (lane = 0u; lane < 4u; ++lane) {
                                uint32_t expect_word;
                                if (p == 0u) {
                                    const size_t off = OPTI_FSR4I8_P0_FP16_OFF + pm->w_off[s_idx] +
                                                       (size_t)src_u4 * 16u + (size_t)lane * 4u;
                                    memcpy(&expect_word, pack + off, 4u);
                                } else {
                                    const size_t   off = OPTI_FSR4I8_I8_WEIGHTS_OFF + pm->w_off[s_idx] +
                                                         (size_t)src_u4 * 8u + (size_t)lane * 2u;
                                    const uint16_t h0  = opti_fsr4i8_i8_to_fp16_div128((int8_t)pack[off]);
                                    const uint16_t h1  = opti_fsr4i8_i8_to_fp16_div128((int8_t)pack[off + 1u]);
                                    expect_word = (uint32_t)h0 | ((uint32_t)h1 << 16u);
                                }
                                assert(ssbo_w[(size_t)dst_u4 * 4u + lane] == expect_word);
                            }
                        }
                    }
                }
            }
        }
    }
    assert(opti_fsr4i8_repack_tile8(NULL, 1u, 16u, 4u) != 0);
    {
        uint32_t dummy[16];
        memset(dummy, 0, sizeof(dummy));
        assert(opti_fsr4i8_repack_tile8(dummy, 0u, 16u, 4u) != 0);
        assert(opti_fsr4i8_repack_tile8(dummy, 1u, 12u, 4u) != 0);
    }
    opti_fsr4i8_model_free(&model);

    /* 4. Strict fail-closed rejection on corrupt magic/size/checksum/NaN-scale/zero-scale/Inf-bias */
    assert(opti_fsr4i8_validate_pack_buffer(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES - 4u, NULL, err, sizeof(err)) != 0);

    memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    bad[0] = 'X';
    assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);

    memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    bad[OPTI_FSR4I8_I8_WEIGHTS_OFF + 17u] ^= 0x5Au; /* breaks FNV-1a */
    assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);

    /* A foreign operator is not compatible even with valid size and checksum. */
    {
        OptiFsr4i8PassMeta foreign;
        const size_t off = OPTI_FSR4I8_PASS_TABLE_OFF + sizeof(foreign);
        memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
        memcpy(&foreign, bad + off, sizeof(foreign));
        foreign.op_kind = 99u;
        memcpy(bad + off, &foreign, sizeof(foreign));
        const uint32_t checksum = opti_fsr4i8_fnv1a32(bad + OPTI_FSR4I8_PACK_HDR_BYTES,
            OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
        memcpy(bad + 60u, &checksum, sizeof(checksum));
        assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);
        assert(opti_fsr4i8_validate_pack_buffer(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) == 0);
    }

    /* Corrupt act_scale[0] = 0.0f on P1 with recomputed FNV-1a -> must reject */
    {
        OptiFsr4i8PassMeta pm1;
        uint32_t           new_fnv;
        memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
        memcpy(&pm1, bad + OPTI_FSR4I8_PASS_TABLE_OFF + sizeof(pm1), sizeof(pm1));
        pm1.act_scale[0] = 0.0f;
        memcpy(bad + OPTI_FSR4I8_PASS_TABLE_OFF + sizeof(pm1), &pm1, sizeof(pm1));
        new_fnv = opti_fsr4i8_fnv1a32(bad + OPTI_FSR4I8_PACK_HDR_BYTES,
                                      OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
        memcpy(bad + 60u, &new_fnv, 4u);
        assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);

        /* NaN w_scale[0] on P1 -> must reject */
        uint32_t nan_bits = 0x7FC00000u;
        memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
        memcpy(&pm1, bad + OPTI_FSR4I8_PASS_TABLE_OFF + sizeof(pm1), sizeof(pm1));
        memcpy(&pm1.w_scale[0], &nan_bits, 4u);
        memcpy(bad + OPTI_FSR4I8_PASS_TABLE_OFF + sizeof(pm1), &pm1, sizeof(pm1));
        new_fnv = opti_fsr4i8_fnv1a32(bad + OPTI_FSR4I8_PACK_HDR_BYTES,
                                      OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
        memcpy(bad + 60u, &new_fnv, 4u);
        assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);

        /* +Inf FP32 bias -> must reject */
        uint32_t inf_bits = 0x7F800000u;
        memcpy(bad, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
        memcpy(bad + OPTI_FSR4I8_BIASES_F32_OFF + 16u, &inf_bits, 4u);
        new_fnv = opti_fsr4i8_fnv1a32(bad + OPTI_FSR4I8_PACK_HDR_BYTES,
                                      OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
        memcpy(bad + 60u, &new_fnv, 4u);
        assert(opti_fsr4i8_validate_pack_buffer(bad, OPTI_FSR4I8_PACK_TOTAL_BYTES, NULL, err, sizeof(err)) != 0);
    }

    /* 5. Live backend integration across fsr4_full, fsr31_sharp, and custom_ml + RCAS Mu-Law bit */
    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld_fsr4i8", (long)getpid());
    snprintf(dir_full, sizeof(dir_full), "%s/fsr4_full", root);
    snprintf(dir_sharp, sizeof(dir_sharp), "%s/fsr31_sharp", root);
    snprintf(dir_custom, sizeof(dir_custom), "%s/my_fsr4", root);
    (void)mkdir(root, 0755);
    (void)mkdir(dir_full, 0755);
    (void)mkdir(dir_sharp, 0755);

    /* Drop standalone weights.bin (no manifest.ini) into fsr4_full and fsr31_sharp */
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir_full);
    write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir_sharp);
    write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    assert(opti_fsr4i8_dir_has_model(dir_full) == 1);

    /* Generate third pack via scripts/pack_fsr4_byo.py --synth --out */
    if (stat("scripts/pack_fsr4_byo.py", &sb) == 0) {
        snprintf(cmd, sizeof(cmd),
                 "python3 scripts/pack_fsr4_byo.py --synth --out '%s' >/dev/null",
                 dir_custom);
        assert(system(cmd) == 0);
        snprintf(cmd, sizeof(cmd),
                 "python3 scripts/pack_fsr4_byo.py --inspect '%s/weights.bin' >/dev/null",
                 dir_custom);
        assert(system(cmd) == 0);
    } else {
        (void)mkdir(dir_custom, 0755);
        snprintf(wpath, sizeof(wpath), "%s/weights.bin", dir_custom);
        write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    }

    opti_config_init_defaults(&cfg);
    cfg.rcas_enabled = 1u;
    opti_frame_inputs_init(&fin);
    fin.render_width = 2560u; fin.render_height = 1440u;
    fin.output_width = 3840u; fin.output_height = 2160u;

    memset(&ip, 0, sizeof(ip));
    ip.render_width      = 2560u; ip.render_height = 1440u;
    ip.output_width      = 3840u; ip.output_height = 2160u;
    ip.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ip.custom_shader_dir = root;

    /* Check all 3 backend slots (fsr4_full, fsr31_sharp, custom_ml) */
    {
        const OptiBackend *backends[3] = {
            &g_opti_backend_fsr4_full,
            &g_opti_backend_fsr31_sharp,
            &g_opti_backend_custom_ml
        };
        uint32_t bi;
        for (bi = 0u; bi < 3u; ++bi) {
            ip.custom_backend_id = (bi == 2u) ? "my_fsr4" : NULL;
            assert(backends[bi]->estimate_vram_bytes(&ip) ==
                   opti_fsr4i8_estimate_vram_bytes(3840u, 2160u));
            assert(backends[bi]->init(&st, &ip) == 0 && st != NULL);
            opti_gpu_upscaler_get_ml_info(st, &info);
            assert(info.loaded == 1u);
            assert(info.fp16_active == 1u);
            assert(info.step_count == OPTI_FSR4I8_PASS_COUNT);
            assert(strcmp(info.detail, "FSR4-i8 FP16-PkFMA (synth, 14p)") == 0);

            memset(&blk, 0, sizeof(blk));
            assert(backends[bi]->prepare_block(st, &fin, &cfg, &blk) == 0);
            memset(&ubo, 0, sizeof(ubo));
            blk.ubo_mapped = &ubo;
            assert(backends[bi]->update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
            assert(ubo._reserved_fsr == 0u);
            cfg.fsr_int8_optimized = 1u;
            assert(backends[bi]->update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
            assert(ubo._reserved_fsr == 1u);
            cfg.fsr_int8_optimized = 0u;
            assert(backends[bi]->update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
            assert(ubo._reserved_fsr == 0u);
            /* Fixed-exposure FSR4 can omit opti_exp only without color grade. */
            {
                OptiConfig ecfg;
                opti_config_init_defaults(&ecfg);
                ecfg.exposure_mode = (uint32_t)OPTI_EXPOSURE_FIXED;
                ecfg.color_grade_enabled = 0u;
                assert(opti_gpu_fsr4i8_exp_pass_needed(&ecfg) == 0);
                ecfg.color_grade_enabled = 1u;
                assert(opti_gpu_fsr4i8_exp_pass_needed(&ecfg) == 1);
                ecfg.color_grade_enabled = 0u;
                ecfg.exposure_mode = (uint32_t)OPTI_EXPOSURE_AUTO_SMOOTH;
                assert(opti_gpu_fsr4i8_exp_pass_needed(&ecfg) == 1);
                ecfg.exposure_mode = (uint32_t)OPTI_EXPOSURE_GAME;
                assert(opti_gpu_fsr4i8_exp_pass_needed(&ecfg) == 1);
                assert(opti_gpu_fsr4i8_exp_pass_needed(NULL) == 1);
            }
            /* Guardrail #3: RCAS Mu-Law decode bit MUST be set on all 3 slots! */
            assert((ubo.rcas_flags & 1u) == 1u);

            /* Exercise dynamic tpatch on FSR4-i8 (fsr4_full, fsr31_sharp, custom_ml) for rotating RDG titles */
            {
                OptiFrameInputs tfin = fin;
                OptiConfig      tcfg = cfg;
                tfin.color.valid          = 1u; tfin.color.words[0]          = 0x10101010u;
                tfin.output.valid         = 1u; tfin.output.words[0]         = 0x20202020u;
                tfin.depth.valid          = 1u; tfin.depth.words[0]          = 0x30303030u;
                tfin.motion_vectors.valid = 1u; tfin.motion_vectors.words[0] = 0x40404040u;

                opti_gpu_upscaler_set_host_tpatch_mode(st, 1);
                memset(&blk, 0, sizeof(blk));
                assert(backends[bi]->prepare_block(st, &tfin, &tcfg, &blk) == 0);
                assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 1);
                assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 0u, 1u) == 0);
                assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 0u) == 0);

                /* Must also arm tpatch with output patching when RCAS/grade/split are OFF */
                tcfg.rcas_enabled        = 0u;
                tcfg.color_grade_enabled = 0u;
                tcfg.split_compare_pct   = 0u;
                memset(&blk, 0, sizeof(blk));
                assert(backends[bi]->prepare_block(st, &tfin, &tcfg, &blk) == 0);
                assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 1);
                tfin.color.words[0]  = 0x55555555u;
                tfin.output.words[0] = 0x66666666u;
                assert(opti_gpu_upscaler_patch_slot_t_rt(st, 0u, &tfin) == 0);

                /* Corrupt DCC metadata VA (>=1 TiB) must fail closed atomically without mutating color/output */
                {
                    OptiFrameInputs bad_tfin = tfin;
                    uint32_t        rd_col[8];
                    bad_tfin.color.words[0]          = 0x77777777u;
                    bad_tfin.motion_vectors.words[6] = 0x007B0000u;
                    bad_tfin.motion_vectors.words[7] = 0x91B00204u;
                    assert(opti_gpu_upscaler_patch_slot_t_rt(st, 0u, &bad_tfin) != 0);
                    assert(opti_gpu_upscaler_read_slot_t_words(st, 0u, 2u, rd_col) == 1);
                    assert(rd_col[0] == 0x55555555u);
                }

                /* Missing output sentinel must fail closed cleanly */
                opti_gpu_upscaler_set_host_tpatch_mode(st, 2);
                memset(&blk, 0, sizeof(blk));
                assert(backends[bi]->prepare_block(st, &tfin, &cfg, &blk) == 0);
                assert(opti_gpu_upscaler_slot_can_patch_t(st, 0u, 1u, 1u) == 0);
                opti_gpu_upscaler_set_host_tpatch_mode(st, 0);
            }

            backends[bi]->on_pause(st);
            assert(backends[bi]->prepare_block(st, &fin, &cfg, &blk) != 0);
            backends[bi]->on_resume(st);
            assert(backends[bi]->prepare_block(st, &fin, &cfg, &blk) == 0);
            backends[bi]->shutdown(st);
            st = NULL;
        }
    }

    ip.custom_backend_id = NULL;
    ip.reconstruct_1800 = 1u;
    fin.reset = 0u;
    cfg.rcas_enabled = 0u;
    assert(g_opti_backend_fsr4_full.init(&st, &ip) == 0 && st);
    opti_gpu_upscaler_get_ml_info(st, &info);
    assert(info.loaded && strstr(info.detail, "1800p to 2160p"));
    memset(&blk, 0, sizeof(blk));
    assert(g_opti_backend_fsr4_full.prepare_block(st, &fin, &cfg, &blk) == 0);
    blk.ubo_mapped = &ubo;
    for (unsigned k = 0; k < 3u; ++k) {
        fin.render_width = k == 2u ? 1920u : 2560u;
        fin.render_height = k == 2u ? 1080u : 1440u;
        assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
        assert(ubo.output_width == 3200u && ubo.output_height == 1800u && ubo._reserved_fsr == 2u);
        assert(ubo.reset_flag == (k != 1u));
    }
    /* Small DRS nudges (<12.5%) must preserve temporal history in recon_1800 mode */
    fin.render_width = 1984u;
    fin.render_height = 1116u;
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
    assert(ubo.reset_flag == 0u);
    /* Verify SSOT GFX10 T# DCC metadata VA validator & 2D_ARRAY slice-0 normalizer */
    {
        OptiGfx10Desc td;
        memset(&td, 0, sizeof(td));
        td.valid = 1u;
        td.words[0] = 0x30932600u;
        td.words[1] = 0xC4100000u;
        td.words[2] = 0x018FC2C7u;
        td.words[3] = 0xD1B00FACu; /* 2D_ARRAY */
        td.words[4] = 0x00000002u; /* 3 slices */
        td.words[6] = 0x007B0000u; /* COMPRESSION_EN set */
        td.words[7] = 0x00309565u; /* Valid 0x3095650000 DCC metadata VA */
        assert(opti_tsharp_dcc_meta_valid(td.words) == 1);
        td.words[7] = 0x91B00204u; /* Non-canonical 0x91b002040000 -> MUST reject */
        assert(opti_tsharp_dcc_meta_valid(td.words) == 0);
        td.words[6] = 0u; /* Uncompressed ignores w[7] */
        assert(opti_tsharp_dcc_meta_valid(td.words) == 1);
        assert(opti_tsharp_normalize_2d_slice0(&td) == 1);
        assert(opti_tsharp_img_type(td.words) == 9u && (td.words[4] & 0x1FFFu) == 0u);
        assert(opti_tsharp_normalize_2d_slice0(&td) == 0);
    }
    cfg.fsr_int8_optimized = 1u;
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
    assert(ubo._reserved_fsr == 3u);
    cfg.fsr_int8_optimized = 0u;
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
    assert(ubo._reserved_fsr == 2u);
    fin.render_width = 3200u;
    fin.render_height = 1800u;
    assert(opti_gpu_recon_accepts_input(st, &fin));
    fin.render_width++;
    assert(!opti_gpu_recon_accepts_input(st, &fin));
    assert(g_opti_backend_fsr4_full.prepare_block(st, &fin, &cfg, &blk) != 0);
    fin.render_width--;
    fin.render_height++;
    assert(!opti_gpu_recon_accepts_input(st, &fin));
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) != 0);
    fin.render_height--;
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) == 0);
    assert(ubo.reset_flag);
    fin.output_width = 2560u;
    assert(g_opti_backend_fsr4_full.prepare_block(st, &fin, &cfg, &blk) != 0);
    assert(g_opti_backend_fsr4_full.update_ubo_render_thread(st, &blk, &fin, &cfg) != 0);
    g_opti_backend_fsr4_full.shutdown(st);
    st = NULL;
    fin.output_width = 3840u;
    fin.render_width = 2560u;
    fin.render_height = 1440u;
    ip.reconstruct_1800 = 0u;
    cfg.rcas_enabled = 1u;

    /* Tight-budget OOM guard refuses cleanly (-2) */
    ip.custom_backend_id = "my_fsr4";
    ip.vram_budget_bytes = UINT64_C(32) << 20;
    assert(g_opti_backend_custom_ml.init(&st, &ip) == -2);
    assert(st == NULL);

    /* 6. Win E: Verify OptiGpuPipeline live telemetry reports custom_ml_loaded & detail on FSR4_FULL / FSR31_SHARP */
    {
        char                 orig_cwd[512];
        char                 pipe_root[192];
        char                 pdir[256];
        OptiGpuPipeline     *pipe = (OptiGpuPipeline *)calloc(1u, sizeof(OptiGpuPipeline));
        OptiDmemSnapshot     dmem;
        OptiBackendReadiness rdy;

        assert(pipe != NULL);
        assert(getcwd(orig_cwd, sizeof(orig_cwd)) != NULL);
        snprintf(pipe_root, sizeof(pipe_root), "%s/pipe_cwd", root);
        (void)mkdir(pipe_root, 0755);
        snprintf(pdir, sizeof(pdir), "%s/prism5_data", pipe_root);
        (void)mkdir(pdir, 0755);
        snprintf(pdir, sizeof(pdir), "%s/prism5_data/backends", pipe_root);
        (void)mkdir(pdir, 0755);
        snprintf(pdir, sizeof(pdir), "%s/prism5_data/backends/fsr4_full", pipe_root);
        (void)mkdir(pdir, 0755);
        snprintf(wpath, sizeof(wpath), "%s/weights.bin", pdir);
        write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
        snprintf(pdir, sizeof(pdir), "%s/prism5_data/backends/fsr31_sharp", pipe_root);
        (void)mkdir(pdir, 0755);
        snprintf(wpath, sizeof(wpath), "%s/weights.bin", pdir);
        write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);

        assert(chdir(pipe_root) == 0);
        memset(&dmem, 0, sizeof(dmem));
        dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
        dmem.total_free_bytes  = UINT64_C(2048) << 20;
        dmem.free_probe_ok     = 1u;
        dmem.safe_budget_bytes = UINT64_C(1024) << 20;

        opti_backend_reset_registry();
        opti_backend_register_builtins();
        opti_fg_backend_reset_registry();
        opti_fg_backend_register_builtins();
        assert(opti_gpu_pipeline_init(pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);

        /* FSR4_FULL with BYO pack -> readiness reports custom_ml_loaded=1, 14 steps, FSR4-i8 detail */
        opti_config_init_defaults(&cfg);
        cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
        cfg.output_width  = 2560u;
        cfg.output_height = 1440u;
        assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
        opti_gpu_pipeline_get_readiness(pipe, &rdy);
        assert(rdy.custom_ml_loaded == 1u);
        assert(rdy.custom_ml_fp16 == 1u);
        assert(rdy.custom_ml_steps == OPTI_FSR4I8_PASS_COUNT);
        assert(rdy.custom_ml_vram_mib >= 140u && rdy.custom_ml_vram_mib <= 170u);
        assert(strcmp(rdy.custom_ml_detail, "FSR4-i8 FP16-PkFMA (synth, 14p)") == 0);

        fin.render_width = 3328u;
        fin.render_height = 1872u;
        assert(opti_gpu_recon_accepts_input(pipe->upscaler_state, &fin));
        fin.render_width = 2560u;
        fin.render_height = 1440u;

        /* Combined FSR4-i8 + FG OFF/x2/x3: FG can toggle off/x2/x3 while the
         * active 14-pass INT8 upscaler state and build ID remain untouched. */
        {
            void    *up_before;
            uint32_t build_before;
            cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
            cfg.fg_mode       = (uint32_t)OPTI_FG_OFF;
            cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
            cfg.generation++;
            assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
            assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL &&
                   pipe->upscaler_state != NULL);
            assert(pipe->fg_state == NULL && pipe->fg_mode == (uint32_t)OPTI_FG_OFF);
            up_before    = pipe->upscaler_state;
            build_before = pipe->build_id;

            cfg.fg_mode       = (uint32_t)OPTI_FG_FSR3;
            cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
            cfg.generation++;
            assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
            assert(pipe->upscaler_state == up_before && pipe->build_id == build_before);
            assert(pipe->fg != NULL && pipe->fg_mode == (uint32_t)OPTI_FG_FSR3 &&
                   pipe->fg_multiplier == (uint32_t)OPTI_FG_MULT_X2);

            cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X3;
            cfg.generation++;
            assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
            assert(pipe->upscaler_state == up_before && pipe->build_id == build_before);
            assert(pipe->fg != NULL && pipe->fg_mode == (uint32_t)OPTI_FG_FSR3 &&
                   pipe->fg_multiplier == (uint32_t)OPTI_FG_MULT_X3);
            opti_gpu_pipeline_get_readiness(pipe, &rdy);
            assert(rdy.custom_ml_loaded == 1u && rdy.custom_ml_fp16 == 1u);
            assert(rdy.custom_ml_steps == OPTI_FSR4I8_PASS_COUNT);

            cfg.fg_mode = (uint32_t)OPTI_FG_OFF;
            cfg.generation++;
            assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
            assert(pipe->upscaler_state == up_before && pipe->build_id == build_before);
            assert(pipe->fg_state == NULL && pipe->fg_mode == (uint32_t)OPTI_FG_OFF);
        }

        /* FSR31_SHARP with BYO pack -> readiness also reports custom_ml_loaded=1, 14 steps, FSR4-i8 detail */
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31_SHARP;
        assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
        opti_gpu_pipeline_get_readiness(pipe, &rdy);
        assert(rdy.custom_ml_loaded == 1u);
        assert(rdy.custom_ml_steps == OPTI_FSR4I8_PASS_COUNT);
        assert(strcmp(rdy.custom_ml_detail, "FSR4-i8 FP16-PkFMA (synth, 14p)") == 0);

        /* Switching to FSR31 clears custom_ml_loaded & detail cleanly */
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
        opti_gpu_pipeline_get_readiness(pipe, &rdy);
        assert(rdy.custom_ml_loaded == 0u);
        assert(rdy.custom_ml_steps == 0u);
        assert(rdy.custom_ml_detail[0] == '\0');

        opti_gpu_pipeline_shutdown(pipe);
        free(pipe);
        assert(chdir(orig_cwd) == 0);
    }

    free(pack);
    free(bad);
    rm_rf_tmp(root);
    printf("[PASS] test_fsr4i8_engine_and_byo_packer\n");
}

static uint32_t *ml_mock_agc_nop(void *cb_raw, uint32_t dwords) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)cb_raw;
    uint32_t      *start;
    uint32_t       i;
    if (!cb || !cb->up || !cb->down || (size_t)(cb->down - cb->up) < (size_t)dwords) {
        return NULL;
    }
    start = cb->up;
    for (i = 0u; i < dwords; ++i) {
        start[i] = OPTI_PM4_NOP1;
    }
    cb->up += dwords;
    return start;
}

static void ml_test_build_frame(OptiFrameInputs *f, uint32_t rw, uint32_t rh,
                                uint32_t ow, uint32_t oh, uint32_t tag, uint32_t frame_index) {
    const uint64_t base = UINT64_C(0x300000000) + ((uint64_t)tag << 28);
    opti_frame_inputs_init(f);
    f->render_width  = rw;
    f->render_height = rh;
    f->output_width  = ow;
    f->output_height = oh;
    f->color.valid = 1u;
    opti_tsharp_build_scanout(f->color.words, base, rw, rh, 1, 1);
    f->depth.valid = 1u;
    opti_tsharp_build_scanout(f->depth.words, base + UINT64_C(0x1000000), rw, rh, 0, 1);
    f->motion_vectors.valid = 1u;
    opti_tsharp_build_scanout(f->motion_vectors.words, base + UINT64_C(0x2000000), rw, rh, 0, 1);
    f->output.valid = 1u;
    opti_tsharp_build_scanout(f->output.words, base + UINT64_C(0x3000000), ow, oh, 1, 1);
    f->frame_index  = frame_index;
    f->timestamp_ns = UINT64_C(4000000000) + (uint64_t)frame_index * UINT64_C(25000000);
}

static OPTI_TEST_NOINLINE void test_fsr4_recon_1800_slot_guard(void) {
    char                  root[160];
    char                  dpath[224];
    char                  wpath[256];
    char                  orig_cwd[512];
    uint8_t              *pack;
    OptiGpuPipeline      *pipe = NULL;
    OptiConfig            cfg;
    OptiDmemSnapshot      dmem;
    OptiFrameInputs       f;
    OptiAgcCbHead         cb;
    static uint32_t       dcb[2048];
    OptiCustomMlInfo      info;
    OptiPipelineKey       saved_key;
    OptiUpscaleUbo        saved_ubo;
    uint32_t              saved_words[4][8];
    uint32_t              saved_key_d[4][8];
    OptiPipelineKey       saved_ready_key;
    OptiUpscaleUbo        saved_ready_ubo;
    uint32_t              got[8];
    uint32_t              ready_idx = OPTI_GPU_RING_SLOTS;
    uint32_t              ready_idx_d = OPTI_GPU_RING_SLOTS;
    uint32_t              hit;
    uint32_t              i;
    uint32_t              r;
    uint32_t              inserted_before;
    uint64_t              fence_before_d;
    static const uint32_t bad_w[2] = { 3201u, 3200u };
    static const uint32_t bad_h[2] = { 1800u, 1801u };

    pack = (uint8_t *)malloc(OPTI_FSR4I8_PACK_TOTAL_BYTES);
    assert(pack != NULL);
    assert(opti_fsr4i8_build_synth_pack(pack, OPTI_FSR4I8_PACK_TOTAL_BYTES) == 0);
    snprintf(root, sizeof(root), "/tmp/prism5_ml_test_%ld_recon", (long)getpid());
    (void)mkdir(root, 0755);
    snprintf(dpath, sizeof(dpath), "%s/prism5_data", root);
    (void)mkdir(dpath, 0755);
    snprintf(dpath, sizeof(dpath), "%s/prism5_data/backends", root);
    (void)mkdir(dpath, 0755);
    snprintf(dpath, sizeof(dpath), "%s/prism5_data/backends/fsr4_full", root);
    (void)mkdir(dpath, 0755);
    snprintf(wpath, sizeof(wpath), "%s/weights.bin", dpath);
    write_file_bytes(wpath, pack, OPTI_FSR4I8_PACK_TOTAL_BYTES);
    assert(getcwd(orig_cwd, sizeof(orig_cwd)) != NULL);
    assert(chdir(root) == 0);

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();
    pipe = (OptiGpuPipeline *)calloc(1u, sizeof(*pipe));
    assert(pipe != NULL);
    assert(opti_gpu_pipeline_init(pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    opti_gpu_pipeline_set_agc_nop_fn(pipe, ml_mock_agc_nop);

    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.free_probe_ok     = 1u;
    dmem.total_bytes       = UINT64_C(12288) << 20;
    dmem.total_free_bytes  = UINT64_C(4096) << 20;
    dmem.safe_budget_bytes = UINT64_C(2048) << 20;
    opti_config_init_defaults(&cfg);
    cfg.upscaler           = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.reconstruct_1800   = 1u;
    cfg.rcas_enabled       = 0u;
    cfg.color_grade_enabled = 0u;
    cfg.split_compare_pct  = 0u;
    cfg.fg_mode            = (uint32_t)OPTI_FG_OFF;
    cfg.output_width       = 3840u;
    cfg.output_height      = 2160u;
    assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
    assert(pipe->upscaler_recon == 1u && pipe->upscaler_state != NULL);
    /* Verify fsr4_full_estimate_vram honors reconstruct_1800 (235 MiB vs 336 MiB). */
    {
        OptiBackendInitParams est_ip;
        memset(&est_ip, 0, sizeof(est_ip));
        est_ip.render_width     = 2848u;
        est_ip.render_height    = 1600u;
        est_ip.output_width     = 3840u;
        est_ip.output_height    = 2160u;
        est_ip.console_model    = (uint32_t)OPTI_CONSOLE_BASE;
        est_ip.reconstruct_1800 = 1u;
        assert(g_opti_backend_fsr4_full.estimate_vram_bytes(&est_ip) ==
               opti_fsr4i8_estimate_vram_bytes(3200u, 1800u));
        est_ip.reconstruct_1800 = 0u;
        assert(g_opti_backend_fsr4_full.estimate_vram_bytes(&est_ip) ==
               opti_fsr4i8_estimate_vram_bytes(3840u, 2160u));
    }
    opti_gpu_upscaler_get_ml_info(pipe->upscaler_state, &info);
    assert(info.loaded && strstr(info.detail, "1800p") != NULL);
    opti_gpu_upscaler_set_host_tpatch_mode(pipe->upscaler_state, 1);

    cb.bottom = &dcb[0];
    cb.top    = &dcb[2048];
    cb.down   = &dcb[2048];

    /* Warm a READY patchable slot for 2560x1440 -> 3840x2160. */
    ml_test_build_frame(&f, 2560u, 1440u, 3840u, 2160u, 1u, 1u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 0);
    assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (pipe->slots[i].state == (int)OPTI_SLOT_READY &&
            opti_gpu_upscaler_slot_can_patch_t(pipe->upscaler_state, i, 1u, 1u)) {
            ready_idx = i;
            break;
        }
    }
    assert(ready_idx < OPTI_GPU_RING_SLOTS);
    saved_key = pipe->slots[ready_idx].key;
    saved_ubo = pipe->slots[ready_idx].ubo;
    for (r = 0u; r < 4u; ++r) {
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, ready_idx, r, got) == 1);
        memcpy(saved_words[r], got, sizeof(got));
    }
    inserted_before = (uint32_t)pipe->stat_inserted;

    /* Rejected input above the 3200x1800 limit with the same output size:
     * must not pick or patch the READY slot, insert, or touch its UBO/T#. */
    ml_test_build_frame(&f, 3328u, 1872u, 3840u, 2160u, 2u, 2u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 0);
    assert(cb.up == &dcb[16]);
    assert((uint32_t)pipe->stat_inserted == inserted_before);
    assert(pipe->last_submitted_tail_fence == 0u);
    assert(pipe->slots[ready_idx].state == (int)OPTI_SLOT_READY);
    assert(memcmp(&pipe->slots[ready_idx].key, &saved_key, sizeof(saved_key)) == 0);
    assert(memcmp(&pipe->slots[ready_idx].ubo, &saved_ubo, sizeof(saved_ubo)) == 0);
    for (r = 0u; r < 4u; ++r) {
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, ready_idx, r, got) == 1);
        assert(memcmp(got, saved_words[r], sizeof(got)) == 0);
    }
    assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    assert(pipe->slots[ready_idx].state == (int)OPTI_SLOT_READY);
    assert(memcmp(&pipe->slots[ready_idx].key, &saved_key, sizeof(saved_key)) == 0);
    assert(memcmp(&pipe->slots[ready_idx].ubo, &saved_ubo, sizeof(saved_ubo)) == 0);
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        assert(pipe->slots[i].state != (int)OPTI_SLOT_IN_USE);
    }

    /* Exact boundary 3200x1800 is accepted, patches a READY slot and updates
     * its UBO to the new render size. */
    ml_test_build_frame(&f, 3200u, 1800u, 3840u, 2160u, 3u, 3u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 1);
    assert((uint32_t)pipe->stat_inserted == inserted_before + 1u);
    {
        const uint64_t fence_c = pipe->last_submitted_tail_fence;
        assert(fence_c != 0u);
        hit = OPTI_GPU_RING_SLOTS;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe->slots[i].state == (int)OPTI_SLOT_DONE &&
                pipe->slots[i].tail_fence == fence_c) {
                hit = i;
                break;
            }
        }
        assert(hit < OPTI_GPU_RING_SLOTS);
        assert(pipe->slots[hit].key.render_width == 3200u);
        assert(pipe->slots[hit].key.render_height == 1800u);
        assert(pipe->slots[hit].key.output_width == 3840u);
        assert(pipe->slots[hit].key.output_height == 2160u);
        assert(pipe->slots[hit].ubo.render_width == 3200u);
        assert(pipe->slots[hit].ubo.render_height == 1800u);
        assert(pipe->slots[hit].ubo.output_width == 3200u);
        assert(pipe->slots[hit].ubo.output_height == 1800u);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 0u, got) == 1);
        assert(memcmp(got, f.motion_vectors.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 1u, got) == 1);
        assert(memcmp(got, f.depth.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 2u, got) == 1);
        assert(memcmp(got, f.color.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 3u, got) == 1);
        assert(memcmp(got, f.output.words, 32u) == 0);
        pipe->gpu_tail_fence_mem = fence_c;
        assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    }

    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        if (pipe->slots[i].state == (int)OPTI_SLOT_READY &&
            opti_gpu_upscaler_slot_can_patch_t(pipe->upscaler_state, i, 1u, 1u)) {
            ready_idx_d = i;
            break;
        }
    }
    assert(ready_idx_d < OPTI_GPU_RING_SLOTS);
    saved_ready_key = pipe->slots[ready_idx_d].key;
    saved_ready_ubo = pipe->slots[ready_idx_d].ubo;
    for (r = 0u; r < 4u; ++r) {
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, ready_idx_d, r, got) == 1);
        memcpy(saved_key_d[r], got, sizeof(got));
    }
    inserted_before = (uint32_t)pipe->stat_inserted;
    fence_before_d  = pipe->last_submitted_tail_fence;

    /* One pixel above each boundary dimension stays rejected: no slot
     * selection, patching, insertion or UBO change. */
    for (i = 0u; i < 2u; ++i) {
        ml_test_build_frame(&f, bad_w[i], bad_h[i], 3840u, 2160u, 4u + i, 4u + i);
        cb.up = &dcb[16];
        f.agc_dcb = &cb;
        f.dcb_ptr_before = &dcb[8];
        f.dcb_ptr_after  = cb.up;
        assert(opti_gpu_on_frame_after(pipe, &f) == 0);
        assert(cb.up == &dcb[16]);
        assert((uint32_t)pipe->stat_inserted == inserted_before);
        assert(pipe->last_submitted_tail_fence == fence_before_d);
        assert(pipe->slots[ready_idx_d].state == (int)OPTI_SLOT_READY);
        assert(memcmp(&pipe->slots[ready_idx_d].key, &saved_ready_key, sizeof(saved_ready_key)) == 0);
        assert(memcmp(&pipe->slots[ready_idx_d].ubo, &saved_ready_ubo, sizeof(saved_ready_ubo)) == 0);
        for (r = 0u; r < 4u; ++r) {
            assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, ready_idx_d, r, got) == 1);
            assert(memcmp(got, saved_key_d[r], sizeof(got)) == 0);
        }
    }
    assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    assert(pipe->slots[ready_idx_d].state == (int)OPTI_SLOT_READY);
    assert(memcmp(&pipe->slots[ready_idx_d].key, &saved_ready_key, sizeof(saved_ready_key)) == 0);
    for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
        assert(pipe->slots[i].state != (int)OPTI_SLOT_IN_USE);
    }

    /* Recovery: an accepted 2560x1440 input patches a READY slot cleanly and
     * subsequent same-view frames keep inserting with the updated UBO. */
    ml_test_build_frame(&f, 2560u, 1440u, 3840u, 2160u, 6u, 6u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 1);
    assert((uint32_t)pipe->stat_inserted == inserted_before + 1u);
    {
        const uint64_t fence_e = pipe->last_submitted_tail_fence;
        assert(fence_e > fence_before_d);
        hit = OPTI_GPU_RING_SLOTS;
        for (i = 0u; i < OPTI_GPU_RING_SLOTS; ++i) {
            if (pipe->slots[i].state == (int)OPTI_SLOT_DONE &&
                pipe->slots[i].tail_fence == fence_e) {
                hit = i;
                break;
            }
        }
        assert(hit < OPTI_GPU_RING_SLOTS);
        assert(pipe->slots[hit].key.render_width == 2560u);
        assert(pipe->slots[hit].key.render_height == 1440u);
        assert(pipe->slots[hit].ubo.render_width == 2560u);
        assert(pipe->slots[hit].ubo.render_height == 1440u);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 0u, got) == 1);
        assert(memcmp(got, f.motion_vectors.words, 32u) == 0);
        assert(opti_gpu_upscaler_read_slot_t_words(pipe->upscaler_state, hit, 2u, got) == 1);
        assert(memcmp(got, f.color.words, 32u) == 0);
        pipe->gpu_tail_fence_mem = fence_e;
        assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    }
    ml_test_build_frame(&f, 2560u, 1440u, 3840u, 2160u, 6u, 7u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 1);

    /* With recon_1800 active and split_compare_pct > 0, skip_original_upscaler
     * must NOT nop/skip the original upscaler (left half relies on it). */
    pipe->gpu_tail_fence_mem = pipe->last_submitted_tail_fence;
    cfg.skip_original_upscaler = 1u;
    cfg.split_compare_pct      = 50u;
    assert(opti_gpu_worker_tick(pipe, &cfg, &dmem) == 0);
    assert(pipe->upscaler_recon == 1u);
    dcb[8]  = 0xC0031500u;
    dcb[9]  = 480u;
    dcb[10] = 270u;
    dcb[11] = 1u;
    dcb[12] = 1u;
    dcb[13] = 0xFFFF1000u;
    dcb[14] = 0xFFFF1000u;
    dcb[15] = 0xFFFF1000u;
    ml_test_build_frame(&f, 2560u, 1440u, 3840u, 2160u, 6u, 8u);
    cb.up = &dcb[16];
    f.agc_dcb = &cb;
    f.dcb_ptr_before = &dcb[8];
    f.dcb_ptr_after  = cb.up;
    assert(opti_gpu_on_frame_after(pipe, &f) == 1);
    assert(pipe->stat_skipped_orig == 0u);
    assert(dcb[8] == 0xC0031500u);

    /* With a published 4K frame (have_pub=1), test Base PS5 tight-DMEM reconstruct_1800
     * precedence over rcas_enabled, 425/480 MiB hysteresis, and self-credited non-oscillation. */
    {
        OptiDmemSnapshot tight_dmem = dmem;
        OptiConfig       tight_cfg  = cfg;
        pipe->gpu_tail_fence_mem      = pipe->last_submitted_tail_fence;
        tight_cfg.rcas_enabled        = 1u;
        tight_cfg.split_compare_pct   = 50u;
        tight_dmem.ownership_sampled  = 1u;
        tight_dmem.vk_at_probe        = pipe->upscaler_vram_bytes;
        /* True-free = 105 + 235 = 340 MiB (< 425 MiB) -> stays 1800p recon even with rcas=1. */
        tight_dmem.total_free_bytes   = UINT64_C(105) << 20;
        tight_dmem.largest_free_bytes = UINT64_C(105) << 20;
        tight_dmem.safe_budget_bytes  = UINT64_C(84) << 20;
        assert(opti_gpu_worker_tick(pipe, &tight_cfg, &tight_dmem) == 0);
        assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL);
        assert(pipe->upscaler_recon == 1u);
        assert(pipe->oom_fallback == 0u);

        /* Hysteresis hold: true-free = 215 + 235 = 450 MiB (< 480 MiB) -> stays 1800p recon. */
        tight_dmem.vk_at_probe        = pipe->upscaler_vram_bytes;
        tight_dmem.total_free_bytes   = UINT64_C(215) << 20;
        tight_dmem.largest_free_bytes = UINT64_C(215) << 20;
        tight_dmem.safe_budget_bytes  = UINT64_C(172) << 20;
        assert(opti_gpu_worker_tick(pipe, &tight_cfg, &tight_dmem) == 0);
        assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe->oom_fallback == 0u);
        assert(pipe->upscaler_recon == 1u);

        /* Exit hysteresis at >= 480 MiB true-free (raw 265 + 235 = 500 MiB) -> native 4K + RCAS. */
        tight_dmem.vk_at_probe        = pipe->upscaler_vram_bytes;
        tight_dmem.total_free_bytes   = UINT64_C(265) << 20;
        tight_dmem.largest_free_bytes = UINT64_C(265) << 20;
        tight_dmem.safe_budget_bytes  = UINT64_C(212) << 20;
        assert(opti_gpu_worker_tick(pipe, &tight_cfg, &tight_dmem) == 0);
        assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe->oom_fallback == 0u);
        assert(pipe->upscaler_recon == 0u);

        /* Non-oscillation: native 4K (~336 MiB) active + raw free 364 MiB
         * (true self-credited free = 700 MiB >= 425 MiB) -> MUST stay native 4K (no flap!). */
        tight_dmem.vk_at_probe        = pipe->upscaler_vram_bytes;
        tight_dmem.total_free_bytes   = UINT64_C(364) << 20;
        tight_dmem.largest_free_bytes = UINT64_C(364) << 20;
        tight_dmem.safe_budget_bytes  = UINT64_C(291) << 20;
        assert(opti_gpu_worker_tick(pipe, &tight_cfg, &tight_dmem) == 0);
        assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe->oom_fallback == 0u);
        assert(pipe->upscaler_recon == 0u);

        /* Re-enter tight-DMEM (< 425 MiB): raw free 64 + 336 = 400 MiB -> drops cleanly to 1800p! */
        tight_dmem.vk_at_probe        = pipe->upscaler_vram_bytes;
        tight_dmem.total_free_bytes   = UINT64_C(64) << 20;
        tight_dmem.largest_free_bytes = UINT64_C(64) << 20;
        tight_dmem.safe_budget_bytes  = UINT64_C(51) << 20;
        assert(opti_gpu_worker_tick(pipe, &tight_cfg, &tight_dmem) == 0);
        assert(pipe->upscaler_type == (uint32_t)OPTI_UPSCALER_FSR4_FULL && pipe->oom_fallback == 0u);
        assert(pipe->upscaler_recon == 1u);
    }

    pipe->gpu_tail_fence_mem = pipe->last_submitted_tail_fence;
    assert(opti_gpu_pipeline_shutdown_checked(pipe));
    free(pipe);
    assert(chdir(orig_cwd) == 0);
    rm_rf_tmp(root);
    free(pack);
    printf("[PASS] test_fsr4_recon_1800_slot_guard\n");
}

static uint32_t test_f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static void test_recon_weights(float t, float w[4]) {
    const float q = t * t;
    const float c = q * t;
    w[0] = -0.5f * t + q - 0.5f * c;
    w[1] = 1.0f - 2.5f * q + 1.5f * c;
    w[2] = 0.5f * t + 2.0f * q - 1.5f * c;
    w[3] = -0.5f * q + 0.5f * c;
}

/* Values are multiples of 1/64, exactly representable in binary16, so the
 * packed-FP16 LDS cache in opti_rcas.comp must preserve them bit-exactly. */
static void test_recon_color(int x, int y, float out[3]) {
    const uint32_t a = (uint32_t)(x * 3 + y * 5) + 1u;
    out[0] = (float)(a % 64u) / 64.0f;
    out[1] = (float)((a * 3u + 7u) % 64u) / 64.0f;
    out[2] = (float)((a * 7u + 11u) % 64u) / 64.0f;
}

static void test_decode_mulaw3(float ml[3], float out[3]) {
    for (uint32_t c = 0u; c < 3u; ++c) {
        float v = ml[c] * 12.288703f;
        if (v < -28.8539f) v = -28.8539f;
        if (v > 28.8539f) v = 28.8539f;
        float ex = exp2f(v);
        out[c] = (ex - 1.0f) * (1.0f / 150.0f);
        if (out[c] < 0.0f) out[c] = 0.0f;
    }
}

static void test_recon_direct(int px, int py, float out[3]) {
    const float sx = (float)px + 0.5f;
    const float sy = (float)py + 0.5f;
    const float ux = sx * (5.0f / 6.0f) - 0.5f;
    const float uy = sy * (5.0f / 6.0f) - 0.5f;
    const int   ox = (int)floorf(ux);
    const int   oy = (int)floorf(uy);
    float wx[4], wy[4];
    test_recon_weights(ux - (float)ox, wx);
    test_recon_weights(uy - (float)oy, wy);
    float lo[3] = {2.3f, 2.3f, 2.3f}, hi[3] = {0.0f, 0.0f, 0.0f};
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 4; ++j) {
        float row[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 4; ++i) {
            int qx = ox + i - 1, qy = oy + j - 1;
            if (qx < 0) qx = 0;
            if (qx > 3199) qx = 3199;
            if (qy < 0) qy = 0;
            if (qy > 1799) qy = 1799;
            float v[3];
            test_recon_color(qx, qy, v);
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                for (uint32_t c = 0u; c < 3u; ++c) {
                    if (v[c] < lo[c]) lo[c] = v[c];
                    if (v[c] > hi[c]) hi[c] = v[c];
                }
            }
            for (uint32_t c = 0u; c < 3u; ++c) row[c] += v[c] * wx[i];
        }
        for (uint32_t c = 0u; c < 3u; ++c) sum[c] += row[c] * wy[j];
    }
    for (uint32_t c = 0u; c < 3u; ++c) {
        if (sum[c] < lo[c]) sum[c] = lo[c];
        if (sum[c] > hi[c]) sum[c] = hi[c];
    }
    test_decode_mulaw3(sum, out);
}

static void test_recon_cached(int px, int py, int bx, int by, int pw,
                              const float patch[10][10][3], float out[3]) {
    const float ux = ((float)px + 0.5f) * (5.0f / 6.0f) - 0.5f;
    const float uy = ((float)py + 0.5f) * (5.0f / 6.0f) - 0.5f;
    const int   ox = (int)floorf(ux);
    const int   oy = (int)floorf(uy);
    float wx[4], wy[4];
    test_recon_weights(ux - (float)ox, wx);
    test_recon_weights(uy - (float)oy, wy);
    float lo[3] = {2.3f, 2.3f, 2.3f}, hi[3] = {0.0f, 0.0f, 0.0f};
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 4; ++j) {
        float row[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 4; ++i) {
            int qx = ox + i - 1, qy = oy + j - 1;
            if (qx < 0) qx = 0;
            if (qx > 3199) qx = 3199;
            if (qy < 0) qy = 0;
            if (qy > 1799) qy = 1799;
            const int lx = qx - bx;
            const int ly = qy - by;
            assert(lx >= 0 && lx < pw && ly >= 0 && ly < 10);
            const float *v = patch[ly][lx];
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                for (uint32_t c = 0u; c < 3u; ++c) {
                    if (v[c] < lo[c]) lo[c] = v[c];
                    if (v[c] > hi[c]) hi[c] = v[c];
                }
            }
            for (uint32_t c = 0u; c < 3u; ++c) row[c] += v[c] * wx[i];
        }
        for (uint32_t c = 0u; c < 3u; ++c) sum[c] += row[c] * wy[j];
    }
    for (uint32_t c = 0u; c < 3u; ++c) {
        if (sum[c] < lo[c]) sum[c] = lo[c];
        if (sum[c] > hi[c]) sum[c] = hi[c];
    }
    test_decode_mulaw3(sum, out);
}

static float test_gauss_w(float dist, float sc) {
    const float x = dist * sc;
    float arg = x * x * -3.2654935f;
    if (arg < -28.8539f) arg = -28.8539f;
    if (arg > 0.0f) arg = 0.0f;
    return exp2f(arg);
}

/* CPU mirror of opti_fsr4i8_pre.comp input_upscale_4tap: loop reference vs
 * branch-hoisted/unrolled expression order must agree bit-for-bit. */
static void test_p0_upscale_equivalence(void) {
    float col[16][16][3];
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            const uint32_t a = (uint32_t)(x * 5 + y * 7) + 3u;
            col[y][x][0] = (float)(a % 49u) / 16.0f;
            col[y][x][1] = (float)((a * 3u + 1u) % 49u) / 16.0f;
            col[y][x][2] = (float)((a * 11u + 5u) % 49u) / 16.0f;
        }
    }
    for (int case_i = 0; case_i < 32; ++case_i) {
        const int p0x = (case_i * 3) % 11;
        const int p0y = (case_i * 5) % 11;
        const float wx0 = test_gauss_w((float)((case_i % 9) - 4) * 0.25f, 0.6f);
        const float wx1 = test_gauss_w((float)((case_i % 9) - 3) * 0.25f, 0.6f);
        const float wy0 = test_gauss_w((float)((case_i % 7) - 3) * 0.25f, 0.5f);
        const float wy1 = test_gauss_w((float)((case_i % 7) - 2) * 0.25f, 0.5f);
        float sum_ref[3] = {0.0f, 0.0f, 0.0f}, sum_opt[3] = {0.0f, 0.0f, 0.0f};
        float wsum_ref = 0.0f, wsum_opt = 0.0f;
        float cw_ref = 0.0f, cw_opt = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            const float wy = (dy == 0) ? wy0 : wy1;
            for (int dx = 0; dx < 2; ++dx) {
                const float wx = (dx == 0) ? wx0 : wx1;
                const float w = wx * wy;
                const float *c = col[p0y + dy][p0x + dx];
                for (uint32_t ch = 0u; ch < 3u; ++ch) sum_ref[ch] += c[ch] * w;
                wsum_ref += w;
                cw_ref = (w > cw_ref) ? w : cw_ref;
            }
        }
        const float w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;
        {
            const float *c = col[p0y][p0x];
            for (uint32_t ch = 0u; ch < 3u; ++ch) sum_opt[ch] += c[ch] * w00;
            wsum_opt += w00; cw_opt = (w00 > cw_opt) ? w00 : cw_opt;
        }
        {
            const float *c = col[p0y][p0x + 1];
            for (uint32_t ch = 0u; ch < 3u; ++ch) sum_opt[ch] += c[ch] * w01;
            wsum_opt += w01; cw_opt = (w01 > cw_opt) ? w01 : cw_opt;
        }
        {
            const float *c = col[p0y + 1][p0x];
            for (uint32_t ch = 0u; ch < 3u; ++ch) sum_opt[ch] += c[ch] * w10;
            wsum_opt += w10; cw_opt = (w10 > cw_opt) ? w10 : cw_opt;
        }
        {
            const float *c = col[p0y + 1][p0x + 1];
            for (uint32_t ch = 0u; ch < 3u; ++ch) sum_opt[ch] += c[ch] * w11;
            wsum_opt += w11; cw_opt = (w11 > cw_opt) ? w11 : cw_opt;
        }
        const float den_ref = (wsum_ref > 1e-6f) ? wsum_ref : 1e-6f;
        const float den_opt = (wsum_opt > 1e-6f) ? wsum_opt : 1e-6f;
        for (uint32_t ch = 0u; ch < 3u; ++ch) {
            assert(test_f32_bits(sum_ref[ch] / den_ref) ==
                   test_f32_bits(sum_opt[ch] / den_opt));
        }
        assert(test_f32_bits(cw_ref) == test_f32_bits(cw_opt));
    }
}

static OPTI_TEST_NOINLINE void test_fsr4i8_shader_opt_equivalence(void) {
    /* 1. RCAS 1800p cache: all 4K workgroups fit within the 10x10 LDS patch,
     * and cached 4x4 Catmull-Rom matches direct texelFetch pixel-for-pixel. */
    for (int gy = 0; gy < 270; ++gy) {
        for (int gx = 0; gx < 480; ++gx) {
            const float p0x = (float)(gx * 8);
            const float p0y = (float)(gy * 8);
            const float ux0 = (p0x + 0.5f) * (5.0f / 6.0f) - 0.5f;
            const float uy0 = (p0y + 0.5f) * (5.0f / 6.0f) - 0.5f;
            const float ux1 = (p0x + 7.5f) * (5.0f / 6.0f) - 0.5f;
            const float uy1 = (p0y + 7.5f) * (5.0f / 6.0f) - 0.5f;
            const int bx = (int)floorf(ux0) - 1;
            const int by = (int)floorf(uy0) - 1;
            const int ex = (int)floorf(ux1) + 2;
            const int ey = (int)floorf(uy1) + 2;
            const int pw = ex - bx + 1;
            const int ph = ey - by + 1;
            assert(pw > 0 && pw <= 10 && ph > 0 && ph <= 10);
        }
    }
    {
        static const int wgs[7][2] = {
            {0, 0}, {479, 0}, {0, 269}, {479, 269}, {123, 77}, {240, 135}, {17, 239}
        };
        for (uint32_t wi = 0u; wi < 7u; ++wi) {
            const int gx = wgs[wi][0], gy = wgs[wi][1];
            const float p0x = (float)(gx * 8), p0y = (float)(gy * 8);
            const float ux0 = (p0x + 0.5f) * (5.0f / 6.0f) - 0.5f;
            const float uy0 = (p0y + 0.5f) * (5.0f / 6.0f) - 0.5f;
            const float ux1 = (p0x + 7.5f) * (5.0f / 6.0f) - 0.5f;
            const float uy1 = (p0y + 7.5f) * (5.0f / 6.0f) - 0.5f;
            const int bx = (int)floorf(ux0) - 1;
            const int by = (int)floorf(uy0) - 1;
            const int ex = (int)floorf(ux1) + 2;
            const int ey = (int)floorf(uy1) + 2;
            const int pw = ex - bx + 1, ph = ey - by + 1;
            float patch[10][10][3];
            memset(patch, 0, sizeof(patch));
            for (int y = 0; y < ph; ++y) {
                for (int x = 0; x < pw; ++x) {
                    int qx = bx + x, qy = by + y;
                    if (qx < 0) qx = 0;
                    if (qx > 3199) qx = 3199;
                    if (qy < 0) qy = 0;
                    if (qy > 1799) qy = 1799;
                    test_recon_color(qx, qy, patch[y][x]);
                }
            }
            for (uint32_t py = 0u; py < 8u; ++py) {
                for (uint32_t px = 0u; px < 8u; ++px) {
                    const int tx = gx * 8 + (int)px;
                    const int ty = gy * 8 + (int)py;
                    float direct[3], cached[3];
                    test_recon_direct(tx, ty, direct);
                    test_recon_cached(tx, ty, bx, by, pw, patch, cached);
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        assert(test_f32_bits(direct[c]) == test_f32_bits(cached[c]));
                    }
                }
            }
        }
    }
    test_p0_upscale_equivalence();

    /* 2. FNB/FNB_CT2D Stage 3 paired-output loop: for both C=32 and C=64,
     * each old per-16-channel pass selects exactly the same weight/bias/
     * residual slots as the paired pass (same accumulation order). */
    {
        static const uint32_t cs[2] = { 32u, 64u };
        for (uint32_t ci = 0; ci < 2u; ++ci) {
            const uint32_t C = cs[ci];
            const uint32_t c_v4 = C >> 4u;
            const uint32_t half_v4 = C >> 5u;
            const uint32_t w2_str = C >> 2u;
            const uint32_t w_base = 1000u;
            const uint32_t b_base = 2000u;
            for (uint32_t vi = 0u; vi < c_v4; ++vi) {
                const uint32_t old_fg = vi * 16u;
                const uint32_t old_w0 = w_base + old_fg * w2_str;
                const uint32_t old_w1 = old_w0 + 8u * w2_str;
                const uint32_t old_b  = b_base + (old_fg >> 2u);
                const uint32_t old_hi = vi >= half_v4 ? 1u : 0u;
                const uint32_t old_res =
                    (half_v4 == 1u) ? (vi == 0u ? 0u : 2u)
                                    : (vi == 0u ? 0u : (vi == 1u ? 1u : (vi == 2u ? 2u : 3u)));
                const uint32_t pvi = vi & ~1u;
                const uint32_t pfg = pvi * 16u;
                const uint32_t w_a0 = w_base + pfg * w2_str;
                const uint32_t w_a1 = w_a0 + 8u * w2_str;
                const uint32_t w_b0 = w_a0 + 16u * w2_str;
                const uint32_t w_b1 = w_b0 + 8u * w2_str;
                const uint32_t b_a  = b_base + (pfg >> 2u);
                const uint32_t b_b  = b_a + 4u;
                const uint32_t is_b = vi & 1u;
                const uint32_t new_w0 = is_b ? w_b0 : w_a0;
                const uint32_t new_w1 = is_b ? w_b1 : w_a1;
                const uint32_t new_b  = is_b ? b_b : b_a;
                const uint32_t new_hi = ((pvi + is_b) >= half_v4) ? 1u : 0u;
                const uint32_t pair_hi = pvi >= 2u ? 1u : 0u;
                const uint32_t new_res =
                    (half_v4 == 1u) ? (is_b ? 2u : 0u)
                                    : (is_b ? (pair_hi ? 3u : 1u) : (pair_hi ? 2u : 0u));
                assert(old_w0 == new_w0 && old_w1 == new_w1);
                assert(old_b == new_b && old_hi == new_hi && old_res == new_res);
            }
        }
    }
    printf("[PASS] test_fsr4i8_shader_opt_equivalence\n");
}

int main(void) {
    test_manifest_v1_compat();
    test_manifest_v2_kernel_reuse_72_steps();
    test_step_grid_calculation();
    test_require_fp16_guard_and_lifecycle();
    test_manifest_driven_vram_estimate();
    test_pack_dlss_byo_dry_run_roundtrip();
    test_d4rk_preset_k_engine();
    test_fsr4i8_engine_and_byo_packer();
    test_fsr4_recon_1800_slot_guard();
    test_fsr4i8_shader_opt_equivalence();
    printf("ALL 9 CUSTOM ML V2 + D4R PRESET K + FSR4 INT8 UNIT TEST SUITES PASSED!\n");
    return 0;
}
