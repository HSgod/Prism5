/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit test suite for Prism5 universal input adapters,
 * external/embedded profile parser, byte-verification safety engine,
 * PSSR ELF GOT scanner, FSR2/3 SigScan, UE4/5 CVar DRS, DCB Auto-Probe,
 * and adapter manager routing.
 */

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#if defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#elif defined(__linux__)
#define MAP_ANONYMOUS 0x20
#else
#define MAP_ANONYMOUS 0x1000
#endif
#endif

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"
#include "adapter_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

/* =========================================================================
 * Helper: Build a Valid 8-Dword GFX10 2D Image Resource T# Descriptor
 * ========================================================================= */
static void make_gfx10_tsharp(uint32_t out[8],
                              uint64_t gpu_base_256b,
                              uint32_t width,
                              uint32_t height,
                              uint32_t fmt) {
    uint64_t shifted = gpu_base_256b >> 8;
    uint32_t wm1     = width - 1u;
    uint32_t hm1     = height - 1u;
    memset(out, 0, 8u * sizeof(uint32_t));
    out[0] = (uint32_t)(shifted & 0xFFFFFFFFull);
    out[1] = (uint32_t)((shifted >> 32) & 0xFFu) |
             ((fmt & 0x1FFu) << 20) |
             ((wm1 & 0x3u) << 30);
    out[2] = ((wm1 >> 2) & 0xFFFu) |
             ((hm1 & 0x3FFFu) << 14);
    out[3] = (9u << 28) | 0x00B00FACu; /* TYPE=9 (2D image) */
}

/* =========================================================================
 * Test 1: TitleID Validation & Path-Traversal Defense
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_title_id_validation(void) {
    assert(opti_profile_validate_title_id("PPSA07783") == 1);
    assert(opti_profile_validate_title_id("PPSA07784") == 1);
    assert(opti_profile_validate_title_id("PPSA38500") == 1);
    assert(opti_profile_validate_title_id("custom_title-01") == 1);

    assert(opti_profile_validate_title_id(NULL) == 0);
    assert(opti_profile_validate_title_id("") == 0);
    assert(opti_profile_validate_title_id(".") == 0);
    assert(opti_profile_validate_title_id("..") == 0);
    assert(opti_profile_validate_title_id("../PPSA07783") == 0);
    assert(opti_profile_validate_title_id("PPSA07783/../../etc/passwd") == 0);
    assert(opti_profile_validate_title_id("PPSA\\bad") == 0);
    assert(opti_profile_validate_title_id(".hidden") == 0);
    assert(opti_profile_validate_title_id("-leadingdash") == 0);
    assert(opti_profile_validate_title_id("has space") == 0);
    assert(opti_profile_validate_title_id("bad\nchar") == 0);
    assert(opti_profile_validate_title_id("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456") == 0);
    printf("[PASS] test_title_id_validation\n");
}

/* =========================================================================
 * Test 2: Embedded Profiles, Multi-TitleID Resolution & Disk Override
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_embedded_profiles_and_resolution(void) {
    OptiProfile prof;
    char        tmpdir[128];
    const char *override_ini =
        "[profile]\n"
        "id = jedi-custom\n"
        "game_name = Jedi Custom Override\n"
        "title_ids = PPSA07783, PPSA07784\n"
        "preferred_adapter = fsr2_sigscan\n"
        "[defaults]\n"
        "upscaler = fsr31_sharp\n"
        "rcas_sharpness = 0.55\n";

    assert(opti_profile_embedded_count() == 2u);

    /* Any non-profiled PS5 game falls back cleanly to embedded wildcard default.ini */
    assert(opti_profile_resolve_for_title("PPSA07783", "/nonexistent_dir_opti", &prof) == 0);
    assert(strcmp(prof.id, "default") == 0);
    assert(prof.is_embedded == 1u);
    assert(prof.is_wildcard == 1u);
    assert(prof.preferred_adapter == (uint32_t)OPTI_ADAPTER_PSSR);
    assert(prof.fallback_adapter == (uint32_t)OPTI_ADAPTER_PROBE);
    assert(fabsf(prof.default_drs_min_pct - 50.0f) < 0.01f);
    assert(fabsf(prof.default_drs_max_pct - 75.0f) < 0.01f);

    assert(opti_profile_resolve_for_title("PPSA34579", "/nonexistent_dir_opti", &prof) == 0);
    assert(strcmp(prof.id, "default") == 0);
    assert(prof.is_wildcard == 1u);

    /* Grand Theft Auto VI (PPSA38500) */
    assert(opti_profile_resolve_for_title("PPSA38500", "/nonexistent_dir_opti", &prof) == 0);
    assert(strcmp(prof.id, "gta-vi") == 0);
    assert(prof.is_embedded == 1u);
    assert(prof.is_wildcard == 0u);
    assert(prof.preferred_adapter == (uint32_t)OPTI_ADAPTER_PROFILE);
    assert(prof.vtable_hook.enabled == 1u);
    assert(prof.vtable_hook.apply_slot == 13u);
    assert(prof.vtable_hook.size_slot == 10u);
    assert(prof.vtable_hook.desc_chain_len == 3u);
    assert(prof.vtable_hook.desc_chain_off[0] == 0x08u);
    assert(prof.vtable_hook.desc_chain_off[1] == 0x28u);
    assert(prof.vtable_hook.desc_chain_off[2] == 0x18u);
    assert(prof.vtable_hook.output_arg_index == 0u);
    assert(prof.vtable_hook.output_deref_obj == 1u);
    assert(prof.vtable_hook.output_obj_off == 0x00u);
    assert(prof.vtable_hook.this_arg_index == 1u);
    assert(prof.vtable_hook.this_render_w_off == 0x44u);
    assert(prof.vtable_hook.this_render_h_off == 0x48u);
    assert(prof.vtable_hook.this_output_w_off == 0x4cu);
    assert(prof.vtable_hook.this_output_h_off == 0x50u);
    assert(prof.vtable_hook.jitter_x_off == 0xf8u);
    assert(prof.vtable_hook.jitter_y_off == 0xfcu);
    assert(prof.vtable_hook.dcb_source == (uint8_t)OPTI_DCB_SRC_TLS_CTX);
    assert(prof.vtable_hook.dcb_tls_off == -0x28);
    assert(prof.vtable_hook.dcb_ctx_off == 0x12610u);
    assert(prof.vtable_hook.flip_stub_rva == 0x8f69210ull);
    assert(prof.vtable_hook.flip_got_rva == 0xa3eb6c0ull);
    assert(prof.vtable_hook.flip_is_agc_dcb == 1u);
    assert(prof.vtable_hook.reg_bufs_stub_rva == 0x8f678e0ull);
    assert(prof.vtable_hook.reg_bufs_got_rva == 0xa3eaa28ull);
    assert(prof.fingerprint_count == 2u);
    assert(prof.patch_count == 15u); /* 10 Base PS5 -1 GiB diet sites + 1 closefix + 4 ViceTuner fwTimer floors */
    assert(strcmp(prof.patches[11].name, "fwtimer_floor") == 0 && prof.patches[11].offset == 0x03f73ecdull);
    assert(strcmp(prof.patches[12].name, "fwtimer_floor2") == 0 && prof.patches[12].offset == 0x041ec831ull);
    assert(strcmp(prof.patches[13].name, "fwtimer_min_frame_sec") == 0 && prof.patches[13].offset == 0x0abab49cull);
    assert(strcmp(prof.patches[14].name, "fwtimer_target_frame_sec") == 0 && prof.patches[14].offset == 0x0abab4a0ull);
    assert(prof.default_jitter_sign == (uint32_t)OPTI_JITTER_NEG_XY);

    /* Unknown title resolves to wildcard '*' fallback */
    assert(opti_profile_resolve_for_title("PPSA99999", "/nonexistent_dir_opti", &prof) == 0);
    assert(prof.is_wildcard == 1u);
    assert(strcmp(prof.id, "default") == 0);

    /* Disk override takes precedence over default.ini (including multi-TitleID scan) & path traversal is rejected */
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_test_profiles_%ld", (long)getpid());
    (void)mkdir(tmpdir, 0755);
    assert(opti_profile_save_ini(tmpdir, "../escape", override_ini, strlen(override_ini)) < 0);
    assert(opti_profile_save_ini(tmpdir, "PPSA07783", override_ini, strlen(override_ini)) == 0);

    assert(opti_profile_resolve_for_title("PPSA07783", tmpdir, &prof) == 0);
    assert(prof.is_embedded == 0u);
    assert(prof.is_wildcard == 0u);
    assert(strcmp(prof.id, "jedi-custom") == 0);
    assert(prof.default_upscaler == (uint32_t)OPTI_UPSCALER_FSR31_SHARP);
    assert(fabsf(prof.default_rcas_sharpness - 0.55f) < 0.01f);

    /* Secondary TitleID listed inside the custom override INI resolves cleanly too */
    assert(opti_profile_resolve_for_title("PPSA07784", tmpdir, &prof) == 0);
    assert(prof.is_embedded == 0u);
    assert(prof.is_wildcard == 0u);
    assert(strcmp(prof.id, "jedi-custom") == 0);

    /* Cleanup */
    {
        char fpath[256];
        snprintf(fpath, sizeof(fpath), "%s/PPSA07783.ini", tmpdir);
        unlink(fpath);
        rmdir(tmpdir);
    }
    printf("[PASS] test_embedded_profiles_and_resolution\n");
}

/* =========================================================================
 * Test 3: Profile Serialization Round-Trip & Strict Patch Validation
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_ini_roundtrip_and_malformed_patch(void) {
    OptiProfile orig;
    OptiProfile reparsed;
    char        buf[16384];
    int         n;
    const char *bad_patch_ini =
        "[profile]\n"
        "id = badtest\n"
        "title_ids = PPSA11111\n"
        "[patch.0]\n"
        "name = missing_expected\n"
        "offset = 0x100\n"
        "patch = 90 90 90 90\n";

    assert(opti_profile_resolve_for_title("PPSA38500", "/nonexistent_dir_opti", &orig) == 0);
    n = opti_profile_serialize_ini(&orig, buf, sizeof(buf));
    assert(n > 200);
    assert(opti_profile_parse_ini(buf, (size_t)n, &reparsed) == 0);

    assert(strcmp(reparsed.id, orig.id) == 0);
    assert(reparsed.vtable_hook.enabled == orig.vtable_hook.enabled);
    assert(reparsed.vtable_hook.active_upscaler_rva == orig.vtable_hook.active_upscaler_rva);
    assert(reparsed.vtable_hook.apply_orig_rva == orig.vtable_hook.apply_orig_rva);
    assert(reparsed.vtable_hook.output_arg_index == 0u);
    assert(reparsed.vtable_hook.output_deref_obj == 1u);
    assert(reparsed.vtable_hook.this_arg_index == 1u);
    assert(reparsed.vtable_hook.this_render_w_off == 0x44u);
    assert(reparsed.vtable_hook.this_render_h_off == 0x48u);
    assert(reparsed.vtable_hook.this_output_w_off == 0x4cu);
    assert(reparsed.vtable_hook.this_output_h_off == 0x50u);
    assert(reparsed.vtable_hook.jitter_x_off == 0xf8u);
    assert(reparsed.vtable_hook.jitter_y_off == 0xfcu);
    assert(reparsed.vtable_hook.dcb_source == (uint8_t)OPTI_DCB_SRC_TLS_CTX);
    assert(reparsed.vtable_hook.dcb_tls_off == -0x28);
    assert(reparsed.vtable_hook.dcb_ctx_off == 0x12610u);
    assert(reparsed.vtable_hook.flip_stub_rva == 0x8f69210ull);
    assert(reparsed.vtable_hook.flip_got_rva == 0xa3eb6c0ull);
    assert(reparsed.vtable_hook.flip_is_agc_dcb == 1u);
    assert(reparsed.vtable_hook.reg_bufs_stub_rva == 0x8f678e0ull);
    assert(reparsed.vtable_hook.reg_bufs_got_rva == 0xa3eaa28ull);
    assert(reparsed.patch_count == orig.patch_count);
    assert(reparsed.patches[0].offset == orig.patches[0].offset);
    assert(reparsed.patches[0].length == orig.patches[0].length);
    assert(memcmp(reparsed.patches[0].expected, orig.patches[0].expected, orig.patches[0].length) == 0);
    assert(memcmp(reparsed.patches[0].patch, orig.patches[0].patch, orig.patches[0].length) == 0);

    /* Patch missing expected bytes MUST be invalidated (length == 0) */
    assert(opti_profile_parse_ini(bad_patch_ini, strlen(bad_patch_ini), &reparsed) == 0);
    assert(reparsed.patches[0].length == 0u);

    /* Standalone [inject] section round-trip (without [vtable_hook] enabled) */
    {
        const char *inject_ini =
            "[profile]\n"
            "id = inject-hint-test\n"
            "title_ids = PPSA22222\n"
            "[inject]\n"
            "flip_stub_rva = 0x123400\n"
            "flip_got_rva = 0x567800\n"
            "flip_is_agc_dcb = 1\n"
            "reg_bufs_stub_rva = 0x223400\n"
            "reg_bufs_got_rva = 0x667800\n";
        OptiProfile p1, p2;
        assert(opti_profile_parse_ini(inject_ini, strlen(inject_ini), &p1) == 0);
        assert(p1.vtable_hook.enabled == 0u);
        assert(p1.vtable_hook.flip_stub_rva == 0x123400ull);
        assert(p1.vtable_hook.flip_got_rva == 0x567800ull);
        assert(p1.vtable_hook.flip_is_agc_dcb == 1u);
        assert(p1.vtable_hook.reg_bufs_stub_rva == 0x223400ull);
        assert(p1.vtable_hook.reg_bufs_got_rva == 0x667800ull);
        n = opti_profile_serialize_ini(&p1, buf, sizeof(buf));
        assert(n > 64);
        assert(opti_profile_parse_ini(buf, (size_t)n, &p2) == 0);
        assert(p2.vtable_hook.flip_stub_rva == 0x123400ull);
        assert(p2.vtable_hook.flip_got_rva == 0x567800ull);
        assert(p2.vtable_hook.flip_is_agc_dcb == 1u);
        assert(p2.vtable_hook.reg_bufs_stub_rva == 0x223400ull);
        assert(p2.vtable_hook.reg_bufs_got_rva == 0x667800ull);
    }
    /* Standalone [inject] section with ONLY reg_bufs hints */
    {
        const char *reg_only_ini =
            "[profile]\n"
            "id = reg-hint-only\n"
            "title_ids = PPSA22223\n"
            "[inject]\n"
            "reg_bufs_stub_rva = 0x333400\n"
            "reg_bufs_got_rva = 0x777800\n";
        OptiProfile p1, p2;
        assert(opti_profile_parse_ini(reg_only_ini, strlen(reg_only_ini), &p1) == 0);
        assert(p1.vtable_hook.enabled == 0u);
        assert(p1.vtable_hook.reg_bufs_stub_rva == 0x333400ull);
        assert(p1.vtable_hook.reg_bufs_got_rva == 0x777800ull);
        n = opti_profile_serialize_ini(&p1, buf, sizeof(buf));
        assert(n > 64);
        assert(opti_profile_parse_ini(buf, (size_t)n, &p2) == 0);
        assert(p2.vtable_hook.reg_bufs_stub_rva == 0x333400ull);
        assert(p2.vtable_hook.reg_bufs_got_rva == 0x777800ull);
    }
    printf("[PASS] test_ini_roundtrip_and_malformed_patch\n");
}

/* =========================================================================
 * Test 4: Strict Byte-Verified Patch Engine (Base/Pro Diet & Mismatch Skip)
 * ========================================================================= */
typedef struct FakeProcMem {
    uint8_t *base;
    size_t   size;
    uint32_t read_calls;
    uint32_t write_calls;
} FakeProcMem;

static int fake_mem_read(void *ctx, uint64_t addr, void *dst, size_t len) {
    FakeProcMem *m   = (FakeProcMem *)ctx;
    uint64_t     off = addr - (uint64_t)(uintptr_t)m->base;
    if (off > m->size || len > m->size - off) {
        return -1;
    }
    memcpy(dst, m->base + off, len);
    m->read_calls++;
    return 0;
}

static int fake_mem_write(void *ctx, uint64_t addr, const void *src, size_t len) {
    FakeProcMem *m   = (FakeProcMem *)ctx;
    uint64_t     off = addr - (uint64_t)(uintptr_t)m->base;
    if (off > m->size || len > m->size - off) {
        return -1;
    }
    memcpy(m->base + off, src, len);
    m->write_calls++;
    return 0;
}

static int fail_fifth_write(void *ctx, uint64_t addr, const void *src, size_t len) {
    FakeProcMem *m = ctx;
    if (addr == (uint64_t)(uintptr_t)m->base + 32u) return -1;
    return fake_mem_write(ctx, addr, src, len);
}

static int fail_rollback(void *ctx, uint64_t addr, const void *src, size_t len) {
    FakeProcMem *m = ctx;
    if (m->write_calls >= 4) return -1;
    return fake_mem_write(ctx, addr, src, len);
}

static OPTI_TEST_NOINLINE void test_byte_verified_patch_safety(void) {
    uint8_t     image[4096];
    FakeProcMem proc = {image, sizeof(image), 0u, 0u};
    OptiProfile prof;
    OptiConfig  cfg;
    uint32_t    applied = 0u, skipped = 0u, reverted = 0u;
    uint32_t    fp_matched = 0u, fp_total = 0u;
    const uint8_t orig_diet[8]  = {0x00, 0x00, 0xC0, 0x85, 0x01, 0x00, 0x00, 0x00};
    const uint8_t new_diet[8]   = {0x00, 0x00, 0xC0, 0x45, 0x01, 0x00, 0x00, 0x00};
    const uint8_t orig_stab[1]  = {0x20};
    const uint8_t new_stab[1]   = {0x01};
    const uint8_t fp_bytes[4]   = {0xC4, 0xE2, 0x79, 0x18};

    memset(image, 0xAA, sizeof(image));
    memcpy(image + 0x100, orig_diet, 8u);
    memcpy(image + 0x200, orig_stab, 1u);
    memcpy(image + 0x300, fp_bytes, 4u);

    opti_profile_init(&prof);
    prof.fingerprint_count      = 1u;
    prof.fingerprints[0].offset = 0x300u;
    prof.fingerprints[0].length = 4u;
    memcpy(prof.fingerprints[0].bytes, fp_bytes, 4u);

    prof.patch_count                  = 2u;
    prof.patches[0].offset            = 0x100u;
    prof.patches[0].length            = 8u;
    prof.patches[0].category          = (uint8_t)OPTI_PATCH_CAT_MEM_DIET;
    prof.patches[0].required_model    = 1u; /* Base PS5 */
    prof.patches[0].enabled_by_default= 1u;
    memcpy(prof.patches[0].expected, orig_diet, 8u);
    memcpy(prof.patches[0].patch, new_diet, 8u);

    prof.patches[1].offset            = 0x200u;
    prof.patches[1].length            = 1u;
    prof.patches[1].category          = (uint8_t)OPTI_PATCH_CAT_STABILITY;
    prof.patches[1].required_model    = 0u; /* Any */
    prof.patches[1].enabled_by_default= 1u;
    memcpy(prof.patches[1].expected, orig_stab, 1u);
    memcpy(prof.patches[1].patch, new_stab, 1u);

    opti_config_init_defaults(&cfg);

    /* Advisory fingerprint matches */
    assert(opti_profile_verify_fingerprints(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                            fake_mem_read, &proc, &fp_matched, &fp_total) == 1);
    assert(fp_matched == 1u && fp_total == 1u);

    /* Model-aware mem_diet patch presence helper */
    assert(opti_profile_has_mem_diet_patches(&prof, (uint32_t)OPTI_CONSOLE_BASE) == 1);
    assert(opti_profile_has_mem_diet_patches(&prof, (uint32_t)OPTI_CONSOLE_UNKNOWN) == 1);
    assert(opti_profile_has_mem_diet_patches(&prof, (uint32_t)OPTI_CONSOLE_PRO) == 0);

    /* PS5 Pro + AUTO diet + FSR31: skips Base-only -1 GiB diet, applies stability fix */
    assert(opti_profile_apply_patches(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                      (uint32_t)OPTI_CONSOLE_PRO, &cfg,
                                      fake_mem_read, fake_mem_write, &proc,
                                      &applied, &skipped) == 0);
    assert(applied == 1u && skipped == 0u);
    assert(memcmp(image + 0x100, orig_diet, 8u) == 0); /* Untouched on Pro */
    assert(image[0x200] == 0x01u);

    /* PS5 Pro + forced ON diet MUST still respect required_model = base (never corrupt Pro!) */
    cfg.mem_diet_mode = (uint32_t)OPTI_MEM_DIET_ON;
    assert(opti_profile_apply_patches(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                      (uint32_t)OPTI_CONSOLE_PRO, &cfg,
                                      fake_mem_read, fake_mem_write, &proc,
                                      &applied, &skipped) == 0);
    assert(applied == 1u && skipped == 0u);
    assert(memcmp(image + 0x100, orig_diet, 8u) == 0);
    cfg.mem_diet_mode = (uint32_t)OPTI_MEM_DIET_AUTO;

    /* Base PS5 + AUTO diet: applies -1 GiB diet + idempotent stability fix */
    assert(opti_profile_apply_patches(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                      (uint32_t)OPTI_CONSOLE_BASE, &cfg,
                                      fake_mem_read, fake_mem_write, &proc,
                                      &applied, &skipped) == 0);
    assert(applied == 2u && skipped == 0u);
    assert(memcmp(image + 0x100, new_diet, 8u) == 0);

    /* Revert restores both cleanly */
    assert(opti_profile_revert_patches(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                       fake_mem_read, fake_mem_write, &proc, &reverted) == 0);
    assert(reverted == 2u);
    assert(memcmp(image + 0x100, orig_diet, 8u) == 0);
    assert(image[0x200] == 0x20u);

    /* CRITICAL SAFETY TEST: Corrupt 1 byte of expected data -> MUST SKIP & NOT WRITE! */
    image[0x103] = 0x99u;
    image[0x200] = 0x77u;
    proc.write_calls = 0u;
    assert(opti_profile_apply_patches(&prof, (uint64_t)(uintptr_t)image, sizeof(image),
                                      (uint32_t)OPTI_CONSOLE_BASE, &cfg,
                                      fake_mem_read, fake_mem_write, &proc,
                                      &applied, &skipped) == 0);
    assert(applied == 0u && skipped == 2u);
    assert(proc.write_calls == 0u);
    assert(image[0x103] == 0x99u && image[0x200] == 0x77u);
    prof.patch_count = 10u;
    for (unsigned i = 0; i < 10; ++i) {
        prof.patches[i] = prof.patches[0];
        prof.patches[i].offset = i * 8u;
        memcpy(image + i * 8u, orig_diet, 8u);
    }
    uint8_t complete = 1;
    image[79] ^= 1u;
    assert(!opti_profile_apply_patches_ex(&prof, (uintptr_t)image, sizeof(image), OPTI_CONSOLE_BASE,
        &cfg, fake_mem_read, fake_mem_write, &proc, &applied, &skipped, &complete));
    assert(!complete && !applied && skipped == 10 && !proc.write_calls);
    image[79] ^= 1u;
    assert(!opti_profile_apply_patches_ex(&prof, (uintptr_t)image, sizeof(image), OPTI_CONSOLE_BASE,
        &cfg, fake_mem_read, fail_fifth_write, &proc, &applied, &skipped, &complete));
    assert(!complete && !applied && skipped == 10 && proc.write_calls == 8);
    for (unsigned i = 0; i < 10; ++i) assert(!memcmp(image + i * 8u, orig_diet, 8u));
    assert(!opti_profile_apply_patches_ex(&prof, (uintptr_t)image, sizeof(image), OPTI_CONSOLE_BASE,
        &cfg, fake_mem_read, fake_mem_write, &proc, &applied, &skipped, &complete));
    assert(complete && applied == 10 && !skipped);
    proc.write_calls = 0;
    for (unsigned i = 0; i < 10; ++i) memcpy(image + i * 8u, orig_diet, 8u);
    assert(opti_profile_apply_patches_ex(&prof, (uintptr_t)image, sizeof(image), OPTI_CONSOLE_BASE,
        &cfg, fake_mem_read, fail_rollback, &proc, &applied, &skipped, &complete) == OPTI_DIET_ROLLBACK_FAILED);
    assert(!complete && skipped == 10 && proc.write_calls == 4);
    printf("[PASS] test_byte_verified_patch_safety\n");
}

/* =========================================================================
 * Test 5: Profile Vtable Hook Live Capture & Mismatch Refusal
 * ========================================================================= */
typedef struct FakeFrameCapture {
    int             before_calls;
    int             after_calls;
    OptiFrameInputs last_before;
    OptiFrameInputs last_after;
} FakeFrameCapture;

static void cb_frame_before(void *user, const OptiFrameInputs *in) {
    FakeFrameCapture *cap = (FakeFrameCapture *)user;
    cap->before_calls++;
    cap->last_before = *in;
}

static int cb_frame_after(void *user, OptiFrameInputs *in) {
    FakeFrameCapture *cap = (FakeFrameCapture *)user;
    cap->after_calls++;
    cap->last_after = *in;
    return 1;
}

extern void opti_profile_set_test_tls_base(uint64_t base);

static uint64_t       g_fake_orig_calls = 0u;
static OptiAgcCbHead *g_fake_orig_cb    = NULL;
static float          g_fake_orig_jx    = 0.25f;
static float          g_fake_orig_jy    = -0.375f;
static uint64_t fake_orig_vtable_apply(uint64_t a, uint64_t b, uint64_t c,
                                       uint64_t d, uint64_t e, uint64_t f) {
    (void)a; (void)c; (void)d; (void)e; (void)f;
    g_fake_orig_calls++;
    /* Simulate game upscaler recording 32 PM4 words into its AGC DCB and updating jitter */
    if (g_fake_orig_cb && g_fake_orig_cb->up + 32u <= g_fake_orig_cb->down) {
        g_fake_orig_cb->up += 32u;
    }
    if (b != 0u) {
        memcpy((uint8_t *)(uintptr_t)b + 0xf8u, &g_fake_orig_jx, 4u);
        memcpy((uint8_t *)(uintptr_t)b + 0xfcu, &g_fake_orig_jy, 4u);
    }
    return 0x12345678ull;
}

typedef struct FakeTexObj {
    uint64_t pad0;
    void    *lvl1; /* +0x08 */
} FakeTexObj;

typedef struct FakeTexLvl1 {
    uint8_t pad[0x28];
    void   *lvl2; /* +0x28 */
} FakeTexLvl1;

typedef struct FakeTexLvl2 {
    uint8_t  pad[0x18];
    uint32_t *tsharp_ptr; /* +0x18 */
} FakeTexLvl2;

static OPTI_TEST_NOINLINE void test_profile_vtable_hook(void) {
    uint8_t           eboot[4096];
    uint64_t          base = (uint64_t)(uintptr_t)eboot;
    OptiProfile       prof;
    OptiConfig        cfg;
    OptiAdapterContext ctx;
    FakeFrameCapture  cap;
    const OptiAdapter *pa = opti_adapter_profile_get();
    int               conf = 0;

    /* Synthetic upscaler object & vtable inside eboot buffer (room for this+0xfc jitter) */
    uint64_t active_obj_off = 0x100u;
    uint64_t active_ptr_off = 0x080u;
    uint64_t vtable_off     = 0x400u;
    uint64_t orig_fn_addr   = (uint64_t)(uintptr_t)&fake_orig_vtable_apply;

    /* Synthetic 3-level descriptor chain: obj -> +8 -> +0x28 -> +0x18 -> uint32_t[8] */
    uint32_t    t_col[8], t_dep[8], t_mv[8], t_out[8];
    FakeTexLvl2 l2[4];
    FakeTexLvl1 l1[4];
    FakeTexObj  obj[4];
    uint8_t     inputs_struct[128];
    uint64_t    out_ret_slot[2];
    float       fov = 1.1f;

    /* Synthetic TLS + render-thread context + live OptiAgcCbHead */
    uint64_t    tls_block[16];
    uint8_t     tls_ctx[512];
    uint32_t    dcb_words[512];
    OptiAgcCbHead *cb_head;

    memset(eboot, 0, sizeof(eboot));
    memset(&cap, 0, sizeof(cap));
    memset(l2, 0, sizeof(l2));
    memset(l1, 0, sizeof(l1));
    memset(obj, 0, sizeof(obj));
    memset(inputs_struct, 0, sizeof(inputs_struct));
    memset(tls_block, 0, sizeof(tls_block));
    memset(tls_ctx, 0, sizeof(tls_ctx));
    memset(dcb_words, 0, sizeof(dcb_words));

    /* Color T# allocated at 2560x1440 while active DRS viewport in upscaler 'this' is 1920x1080 -> 2560x1440 */
    make_gfx10_tsharp(t_col, 0x100000000ull, 2560u, 1440u, 75u);
    make_gfx10_tsharp(t_dep, 0x110000000ull, 2560u, 1440u, 39u);
    make_gfx10_tsharp(t_mv,  0x120000000ull, 2560u, 1440u, 34u);
    make_gfx10_tsharp(t_out, 0x130000000ull, 2560u, 1440u, 75u);

    l2[0].tsharp_ptr = t_col; l1[0].lvl2 = &l2[0]; obj[0].lvl1 = &l1[0];
    l2[1].tsharp_ptr = t_dep; l1[1].lvl2 = &l2[1]; obj[1].lvl1 = &l1[1];
    l2[2].tsharp_ptr = t_mv;  l1[2].lvl2 = &l2[2]; obj[2].lvl1 = &l1[2];
    l2[3].tsharp_ptr = t_out; l1[3].lvl2 = &l2[3]; obj[3].lvl1 = &l1[3];

    {
        uint64_t p0 = (uint64_t)(uintptr_t)&obj[0];
        uint64_t p1 = (uint64_t)(uintptr_t)&obj[1];
        uint64_t p2 = (uint64_t)(uintptr_t)&obj[2];
        memcpy(inputs_struct + 0x00u, &p0, 8u);
        memcpy(inputs_struct + 0x08u, &p1, 8u);
        memcpy(inputs_struct + 0x28u, &p2, 8u);
        inputs_struct[0x3du] = 1u; /* camera cut reset flag */
        memcpy(inputs_struct + 0x48u, &fov, 4u);
    }
    out_ret_slot[0] = (uint64_t)(uintptr_t)&obj[3];

    /* Wire up TLS slot [fs_base - 0x28] -> tls_ctx, AGC DCB head at tls_ctx + 0x100 */
    {
        uint64_t ctx_va = (uint64_t)(uintptr_t)tls_ctx;
        uint64_t fs_va  = (uint64_t)(uintptr_t)&tls_block[8];
        memcpy((uint8_t *)(uintptr_t)(fs_va - 0x28u), &ctx_va, 8u);
        cb_head         = (OptiAgcCbHead *)(void *)(tls_ctx + 0x100u);
        cb_head->bottom = dcb_words;
        cb_head->top    = dcb_words;
        cb_head->up     = dcb_words;
        cb_head->down   = dcb_words + 512u;
        opti_profile_set_test_tls_base(fs_va);
        g_fake_orig_cb = cb_head;
    }

    /* Wire up active ptr -> object -> vtable[13] = fake_orig_vtable_apply + DRS dims at +0x44..+0x50 */
    {
        uint64_t obj_addr = base + active_obj_off;
        uint64_t vt_addr  = base + vtable_off;
        uint32_t lw = 1920u, lh = 1080u, ow = 2560u, oh = 1440u;
        memcpy(eboot + active_ptr_off, &obj_addr, 8u);
        memcpy(eboot + active_obj_off, &vt_addr, 8u);
        memcpy(eboot + active_obj_off + 0x44u, &lw, 4u);
        memcpy(eboot + active_obj_off + 0x48u, &lh, 4u);
        memcpy(eboot + active_obj_off + 0x4cu, &ow, 4u);
        memcpy(eboot + active_obj_off + 0x50u, &oh, 4u);
        memcpy(eboot + vtable_off + 13u * 8u, &orig_fn_addr, 8u);
    }

    opti_profile_init(&prof);
    prof.preferred_adapter                   = (uint32_t)OPTI_ADAPTER_PROFILE;
    prof.vtable_hook.enabled                 = 1u;
    prof.vtable_hook.active_upscaler_rva     = active_ptr_off;
    prof.vtable_hook.fallback_vtable_rva     = vtable_off;
    prof.vtable_hook.apply_slot              = 13u;
    prof.vtable_hook.fallback_apply_orig_rva = orig_fn_addr - base;
    prof.vtable_hook.input_color_off         = 0x00u;
    prof.vtable_hook.input_depth_off         = 0x08u;
    prof.vtable_hook.input_mv_off            = 0x28u;
    prof.vtable_hook.input_reset_off         = 0x3du;
    prof.vtable_hook.input_fov_off           = 0x48u;
    prof.vtable_hook.desc_chain_len          = 3u;
    prof.vtable_hook.desc_chain_off[0]       = 0x08u;
    prof.vtable_hook.desc_chain_off[1]       = 0x28u;
    prof.vtable_hook.desc_chain_off[2]       = 0x18u;
    prof.vtable_hook.output_arg_index        = 0u;
    prof.vtable_hook.output_deref_obj        = 1u;
    prof.vtable_hook.output_obj_off          = 0x00u;
    prof.vtable_hook.this_arg_index          = 1u;
    prof.vtable_hook.this_render_w_off       = 0x44u;
    prof.vtable_hook.this_render_h_off       = 0x48u;
    prof.vtable_hook.this_output_w_off       = 0x4cu;
    prof.vtable_hook.this_output_h_off       = 0x50u;
    prof.vtable_hook.jitter_x_off            = 0xf8u;
    prof.vtable_hook.jitter_y_off            = 0xfcu;
    prof.vtable_hook.dcb_source              = (uint8_t)OPTI_DCB_SRC_TLS_CTX;
    prof.vtable_hook.dcb_tls_off             = -0x28;
    prof.vtable_hook.dcb_ctx_off             = 0x100u;

    opti_config_init_defaults(&cfg);
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id        = "PPSA38500";
    ctx.eboot_base      = base;
    ctx.eboot_size      = sizeof(eboot);
    ctx.config          = &cfg;
    ctx.active_profile  = &prof;
    ctx.on_frame_before = cb_frame_before;
    ctx.on_frame_after  = cb_frame_after;
    ctx.user_data       = &cap;

    assert(pa->detect(&ctx, &conf) == 0 && conf == 98);
    assert(pa->install(&ctx) == 0);

    /* Invoke the hooked vtable slot directly! */
    {
        typedef uint64_t (*ApplyFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
        uint64_t hooked_fn = 0u;
        uint64_t rv;
        memcpy(&hooked_fn, eboot + vtable_off + 13u * 8u, 8u);
        assert(hooked_fn != orig_fn_addr);
        g_fake_orig_calls = 0u;
        g_fake_orig_jx    = 0.25f;
        g_fake_orig_jy    = -0.375f;
        rv = ((ApplyFn)(uintptr_t)hooked_fn)((uint64_t)(uintptr_t)out_ret_slot,
                                             base + active_obj_off,
                                             (uint64_t)(uintptr_t)inputs_struct,
                                             0u, 0u, 0u);
        assert(rv == 0x12345678ull);
        assert(g_fake_orig_calls == 1u);
        assert(cap.before_calls == 1 && cap.after_calls == 1);
        assert(cap.last_before.timestamp_ns > 0u);
        assert(cap.last_before.agc_dcb == (void *)cb_head);
        assert(cap.last_before.dcb_ptr_before == dcb_words);
        assert(cap.last_before.color.valid == 1u);
        assert(cap.last_before.depth.valid == 1u);
        assert(cap.last_before.motion_vectors.valid == 1u);
        assert(cap.last_before.render_width == 1920u && cap.last_before.render_height == 1080u);
        assert(cap.last_before.reset == 1u);
        assert(cap.last_after.timestamp_ns > 0u);
        assert(cap.last_after.agc_dcb == (void *)cb_head);
        assert(cap.last_after.dcb_ptr_before == dcb_words);
        assert(cap.last_after.dcb_ptr_after == dcb_words + 32u);
        assert(cap.last_after.dcb_end == dcb_words + 512u);
        assert(cap.last_after.dcb_room_words == 512u - 32u);
        assert(cap.last_after.output.valid == 1u);
        assert(cap.last_after.render_width == 1920u && cap.last_after.render_height == 1080u);
        assert(cap.last_after.output_width == 2560u && cap.last_after.output_height == 1440u);
        assert(fabsf(cap.last_after.jitter_x - 0.25f) < 0.001f);
        assert(fabsf(cap.last_after.jitter_y - (-0.375f)) < 0.001f);

        /* Verify out-of-range jitter (>= 1.0) is sanitized cleanly to 0.0f */
        g_fake_orig_jx = 2.5f;
        g_fake_orig_jy = -1.5f;
        (void)((ApplyFn)(uintptr_t)hooked_fn)((uint64_t)(uintptr_t)out_ret_slot,
                                              base + active_obj_off,
                                              (uint64_t)(uintptr_t)inputs_struct,
                                              0u, 0u, 0u);
        assert(cap.last_after.jitter_x == 0.0f && cap.last_after.jitter_y == 0.0f);
    }

    /* Uninstall restores exact original vtable pointer */
    pa->uninstall(&ctx);
    g_fake_orig_cb = NULL;
    opti_profile_set_test_tls_base(0u);
    {
        uint64_t restored = 0u;
        memcpy(&restored, eboot + vtable_off + 13u * 8u, 8u);
        assert(restored == orig_fn_addr);
    }

    /* Mismatched slot pointer MUST be refused */
    {
        uint64_t wrong = 0xDEADBEEFull;
        memcpy(eboot + vtable_off + 13u * 8u, &wrong, 8u);
        assert(pa->detect(&ctx, &conf) < 0);
        assert(pa->install(&ctx) < 0);
    }
    printf("[PASS] test_profile_vtable_hook\n");
}

/* =========================================================================
 * Test 6: Universal libScePssr.sprx / libScePsml_mfsr2 ELF GOT Hook
 * ========================================================================= */
static void build_synthetic_pssr_elf(uint8_t *buf, size_t cap,
                                     uint64_t size_got_rva,
                                     uint64_t write_got_rva) {
    /*
     * Synthetic 64-bit ELF layout:
     *   0x000..0x03f : ELF64 header
     *   0x040..0x0af : 2 Phdrs (PT_LOAD covering entire image, PT_DYNAMIC at 0x100)
     *   0x100..0x1ff : Dynamic entries (STRTAB, STRSZ, SYMTAB, JMPREL, PLTRELSZ, DT_SCE_IMPORT_LIB)
     *   0x200..0x2ff : String table ("\0libScePsml_mfsr2\0ZLL31lzzxr4#B#A\0lrJwpLjKXRc#B#A\0")
     *   0x300..0x35f : Symbol table (0: null, 1: ZLL31lzzxr4#B#A, 2: lrJwpLjKXRc#B#A)
     *   0x400..0x42f : Rela table (2 GOT relocations at size_got_rva and write_got_rva)
     */
    uint64_t phoff     = 0x40u;
    uint16_t phentsize = 56u;
    uint16_t phnum     = 2u;
    uint32_t pt_load   = 1u;
    uint32_t pt_dyn    = 2u;
    uint64_t dyn_off   = 0x100u;
    uint64_t str_off   = 0x200u;
    uint64_t sym_off   = 0x300u;
    uint64_t jmp_off   = 0x400u;
    uint64_t file_sz   = (uint64_t)cap;
    size_t   so        = 1u;
    uint32_t lib_str_o, sym1_str_o, sym2_str_o;

    memset(buf, 0, cap);
    buf[0] = 0x7Fu; buf[1] = 'E'; buf[2] = 'L'; buf[3] = 'F'; buf[4] = 2u;
    memcpy(buf + 0x20u, &phoff, 8u);
    memcpy(buf + 0x36u, &phentsize, 2u);
    memcpy(buf + 0x38u, &phnum, 2u);

    /* Phdr 0: PT_LOAD */
    memcpy(buf + phoff + 0u,  &pt_load, 4u);
    memcpy(buf + phoff + 32u, &file_sz, 8u);
    memcpy(buf + phoff + 40u, &file_sz, 8u);

    /* Phdr 1: PT_DYNAMIC */
    {
        uint64_t dyn_sz = 16u * 10u;
        memcpy(buf + phoff + 56u + 0u,  &pt_dyn, 4u);
        memcpy(buf + phoff + 56u + 8u,  &dyn_off, 8u);
        memcpy(buf + phoff + 56u + 16u, &dyn_off, 8u);
        memcpy(buf + phoff + 56u + 32u, &dyn_sz, 8u);
        memcpy(buf + phoff + 56u + 40u, &dyn_sz, 8u);
    }

    /* Strings */
    lib_str_o = (uint32_t)so;
    memcpy(buf + str_off + so, "libScePsml_mfsr2", 17u); so += 17u;
    sym1_str_o = (uint32_t)so;
    memcpy(buf + str_off + so, "ZLL31lzzxr4#B#A", 16u);  so += 16u;
    sym2_str_o = (uint32_t)so;
    memcpy(buf + str_off + so, "lrJwpLjKXRc#B#A", 16u);  so += 16u;

    /* Dynamic entries (lib id 1 = 'B' in Sony base64 alphabet!) */
    {
        struct { uint64_t tag, val; } dyns[7] = {
            {5ull, str_off},
            {10ull, 0x100ull},
            {6ull, sym_off},
            {23ull, jmp_off},
            {2ull, 48ull},
            {0x61000049ull, ((uint64_t)1u << 48) | (uint64_t)lib_str_o},
            {0ull, 0ull}
        };
        memcpy(buf + dyn_off, dyns, sizeof(dyns));
    }

    /* Symbols (24 bytes each: st_name at +0, st_shndx=0 undefined) */
    memcpy(buf + sym_off + 24u, &sym1_str_o, 4u);
    memcpy(buf + sym_off + 48u, &sym2_str_o, 4u);

    /* Rela entries (24 bytes each: r_offset, r_info=(sym_idx<<32)|7, r_addend) */
    {
        struct { uint64_t r_off, r_info; int64_t r_add; } relas[2] = {
            {size_got_rva,  ((uint64_t)1u << 32) | 7ull, 0},
            {write_got_rva, ((uint64_t)2u << 32) | 7ull, 0}
        };
        memcpy(buf + jmp_off, relas, sizeof(relas));
    }
}

static uint64_t fake_pssr_size_fn(uint64_t a, uint64_t b, uint64_t c,
                                  uint64_t d, uint64_t e, uint64_t f) {
    (void)a; (void)c; (void)d; (void)e; (void)f;
    if (b) {
        *(uint32_t *)(uintptr_t)b = 128u;
    }
    return 0u;
}

static int g_pssr_call_order[4];
static int g_pssr_call_idx = 0;

static void cb_pssr_before_order(void *user, const OptiFrameInputs *in) {
    FakeFrameCapture *cap = (FakeFrameCapture *)user;
    cap->before_calls++;
    cap->last_before = *in;
    if (g_pssr_call_idx < 4) {
        g_pssr_call_order[g_pssr_call_idx++] = 1; /* before */
    }
}

static int cb_pssr_after_advance(void *user, OptiFrameInputs *in) {
    FakeFrameCapture *cap = (FakeFrameCapture *)user;
    cap->after_calls++;
    if (g_pssr_call_idx < 4) {
        g_pssr_call_order[g_pssr_call_idx++] = 3; /* after */
    }
    if (in->dcb_ptr_after && in->dcb_room_words >= 64u) {
        in->dcb_ptr_after += 64u;
        cap->last_after = *in;
        return 1;
    }
    cap->last_after = *in;
    return 1;
}

static uint64_t fake_pssr_write_fn(uint64_t a, uint64_t b, uint64_t c,
                                   uint64_t d, uint64_t e, uint64_t f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
    if (g_pssr_call_idx < 4) {
        g_pssr_call_order[g_pssr_call_idx++] = 2; /* orig write */
    }
    return 0u;
}

static OPTI_TEST_NOINLINE void test_pssr_got_scanner_and_dispatch(void) {
    uint8_t               elf[4096];
    const uint64_t        size_rva  = 0x600u;
    const uint64_t        write_rva = 0x608u;
    uint64_t              orig_sz   = (uint64_t)(uintptr_t)&fake_pssr_size_fn;
    uint64_t              orig_wr   = (uint64_t)(uintptr_t)&fake_pssr_write_fn;
    OptiPssrGotSlots      slots;
    OptiAdapterContext    ctx;
    OptiConfig            cfg;
    FakeFrameCapture      cap;
    OptiPssrDispatchParams p;
    const OptiAdapter    *pssr = opti_adapter_pssr_get();
    int                   conf = 0;

    build_synthetic_pssr_elf(elf, sizeof(elf), size_rva, write_rva);
    memcpy(elf + size_rva, &orig_sz, 8u);
    memcpy(elf + write_rva, &orig_wr, 8u);

    assert(opti_pssr_scan_elf_got(elf, sizeof(elf), &slots) == 0);
    assert(slots.matched_imports == 2u);
    assert(slots.size_query_slot_rva == size_rva);
    assert(slots.cmd_write_slot_rva == write_rva);
    assert(strcmp(slots.lib_name, "libScePsml_mfsr2") == 0);

    opti_config_init_defaults(&cfg);
    cfg.upscaler    = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.jitter_sign = (uint32_t)OPTI_JITTER_NEG_XY;
    cfg.mv_scale_x  = 2.0f;
    cfg.mv_scale_y  = -2.0f;

    memset(&cap, 0, sizeof(cap));
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id        = "PPSA07783";
    ctx.eboot_base      = (uint64_t)(uintptr_t)elf;
    ctx.eboot_size      = sizeof(elf);
    ctx.config          = &cfg;
    ctx.on_frame_before = cb_pssr_before_order;
    ctx.on_frame_after  = cb_pssr_after_advance;
    ctx.user_data       = &cap;

    assert(pssr->detect(&ctx, &conf) == 0 && conf == 95);
    assert(pssr->install(&ctx) == 0);

    /* Verify GOT slots were swapped, size hook adds headroom, and write hook ordering + span advance */
    {
        typedef uint64_t (*Fn6)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
        struct { uint32_t *ptr; uint32_t words; } span;
        uint32_t dcb_buf[256];
        uint64_t cur_sz = 0u, cur_wr = 0u;
        uint32_t words_needed = 0u;
        memcpy(&cur_sz, elf + size_rva, 8u);
        memcpy(&cur_wr, elf + write_rva, 8u);
        assert(cur_sz != orig_sz && cur_wr != orig_wr);
        assert(((Fn6)(uintptr_t)cur_sz)(0u, (uint64_t)(uintptr_t)&words_needed, 0u, 0u, 0u, 0u) == 0u);
        assert(words_needed == 128u + 4096u);

        span.ptr   = dcb_buf;
        span.words = 256u;
        g_pssr_call_idx = 0;
        memset(g_pssr_call_order, 0, sizeof(g_pssr_call_order));
        assert(((Fn6)(uintptr_t)cur_wr)(0u, (uint64_t)(uintptr_t)&span, 0u, 0u, 0u, 0u) == 0u);
        /* Strictly ordered: before (1) -> orig_write (2) -> after (3), and span advanced by 64 words */
        assert(g_pssr_call_idx == 3);
        assert(g_pssr_call_order[0] == 1 && g_pssr_call_order[1] == 2 && g_pssr_call_order[2] == 3);
        assert(span.ptr == dcb_buf + 64u);
        assert(span.words == 256u - 64u);
    }

    /* Dispatch frame extraction passes raw game jitter & MV scale (calibration runs once in GPU UBO) */
    memset(&cap, 0, sizeof(cap));
    memset(&p, 0, sizeof(p));
    make_gfx10_tsharp(p.color_desc, 0x200000000ull, 2240u, 1260u, 75u);
    make_gfx10_tsharp(p.depth_desc, 0x210000000ull, 2240u, 1260u, 39u);
    make_gfx10_tsharp(p.mv_desc,    0x220000000ull, 2240u, 1260u, 34u);
    make_gfx10_tsharp(p.output_desc,0x230000000ull, 3840u, 2160u, 75u);
    p.jitter_x   = 0.25f;
    p.jitter_y   = -0.50f;
    p.mv_scale_x = 1.0f;
    p.mv_scale_y = -1.0f;
    assert(opti_pssr_dispatch_frame(&ctx, &p, NULL, NULL, NULL) == 1);
    assert(cap.before_calls == 1 && cap.after_calls == 1);
    assert(cap.last_before.render_width == 2240u && cap.last_before.render_height == 1260u);
    assert(cap.last_before.output_width == 3840u && cap.last_before.output_height == 2160u);
    assert(fabsf(cap.last_before.jitter_x - 0.25f) < 0.001f);
    assert(fabsf(cap.last_before.jitter_y - (-0.50f)) < 0.001f);
    assert(fabsf(cap.last_before.mv_scale_x - 1.0f) < 0.001f);
    assert(fabsf(cap.last_before.mv_scale_y - (-1.0f)) < 0.001f);

    /* Uninstall restores both GOT slots cleanly */
    pssr->uninstall(&ctx);
    {
        uint64_t cur_sz = 0u, cur_wr = 0u;
        memcpy(&cur_sz, elf + size_rva, 8u);
        memcpy(&cur_wr, elf + write_rva, 8u);
        assert(cur_sz == orig_sz && cur_wr == orig_wr);
    }
    printf("[PASS] test_pssr_got_scanner_and_dispatch\n");
}

/* =========================================================================
 * Test 7: FSR 2.x / 3.x Binary Signature Scanner & Dispatch Extraction
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_fsr_sigscan_and_extraction(void) {
    uint8_t            buf[2048];
    OptiProfile        jedi;
    OptiFsrScanMatch   match;
    OptiFfxDispatchDesc desc;
    OptiFrameInputs    in;
    OptiConfig         cfg;
    const uint8_t      fsr2_prologue[] = {
        0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56,
        0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC,
        0x88, 0x02, 0x00, 0x00, 0x48, 0x85, 0xFF, 0x74,
        0x42, 0x48, 0x85, 0xF6, 0x74, 0x3D
    };
    const uint8_t      fsr3_prologue[] = {
        0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56,
        0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC,
        0x40, 0x03, 0x00, 0x00, 0x48, 0x85, 0xFF, 0x0F,
        0x84, 0x10, 0x01, 0x00, 0x00, 0x48, 0x85, 0xF6
    };

    static const char k_custom_fsr2_sig_ini[] =
        "[profile]\n"
        "id = custom-fsr2\n"
        "game_name = Custom FSR2 Test\n"
        "title_ids = PPSA07783\n"
        "preferred_adapter = pssr_got\n"
        "fallback_adapter = fsr2_sigscan\n"
        "[sig.0]\n"
        "name = ffxFsr2ContextDispatch_ue4\n"
        "pattern = 55 48 89 E5 41 57 41 56 41 55 41 54 53 48 81 EC ?? ?? 00 00 48 85 FF 74 ?? 48 85 F6 74\n"
        "disp_offset = 0\n";

    assert(opti_profile_parse_ini(k_custom_fsr2_sig_ini, sizeof(k_custom_fsr2_sig_ini) - 1u, &jedi) == 0);
    assert(jedi.sig_count == 1u);

    /* Non-matching buffer returns -1 */
    memset(buf, 0xCC, sizeof(buf));
    assert(opti_fsr_scan_buffer(buf, sizeof(buf), &jedi, &match) < 0);

    /* FSR 2.2 UE4 signature hit via custom profile [sig.0] rule */
    memcpy(buf + 0x240u, fsr2_prologue, sizeof(fsr2_prologue));
    assert(opti_fsr_scan_buffer(buf, sizeof(buf), &jedi, &match) == 0);
    assert(match.offset == 0x240u);
    assert(match.version == (uint32_t)OPTI_FSR_VER_2_X);
    assert(match.confidence == 95);

    /* Built-in FSR 3.x signature hit without profile */
    memset(buf, 0x90, sizeof(buf));
    memcpy(buf + 0x480u, fsr3_prologue, sizeof(fsr3_prologue));
    assert(opti_fsr_scan_buffer(buf, sizeof(buf), NULL, &match) == 0);
    assert(match.offset == 0x480u);
    assert(match.version == (uint32_t)OPTI_FSR_VER_3_X);
    assert(match.confidence == 92);

    /* Dispatch description extraction */
    memset(&desc, 0, sizeof(desc));
    make_gfx10_tsharp(desc.color.tsharp, 0x300000000ull, 1920u, 1080u, 75u);
    desc.color.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.depth.tsharp, 0x310000000ull, 1920u, 1080u, 39u);
    desc.depth.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.motion_vectors.tsharp, 0x320000000ull, 1920u, 1080u, 34u);
    desc.motion_vectors.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.reactive.tsharp, 0x330000000ull, 1920u, 1080u, 56u);
    desc.reactive.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.output.tsharp, 0x340000000ull, 3840u, 2160u, 75u);
    desc.output.has_inline_tsharp = 1u;
    desc.render_width      = 1920u;
    desc.render_height     = 1080u;
    desc.jitter_x          = 0.125f;
    desc.jitter_y          = -0.375f;
    desc.mv_scale_x        = -1920.0f;
    desc.mv_scale_y        = -1080.0f;
    desc.enable_sharpening = 1u;
    desc.sharpness         = 0.45f;
    desc.reset             = 1u;

    opti_config_init_defaults(&cfg);
    assert(opti_fsr_extract_inputs(&desc, &cfg, 42u, &in) == 0);
    assert(in.frame_index == 42u);
    assert(in.color.valid && in.depth.valid && in.motion_vectors.valid && in.reactive_mask.valid && in.output.valid);
    assert(in.render_width == 1920u && in.output_width == 3840u);
    assert(fabsf(in.game_sharpness - 0.45f) < 0.001f);
    assert(in.reset == 1u);
    printf("[PASS] test_fsr_sigscan_and_extraction\n");
}

/* =========================================================================
 * Test 8: Unreal Engine 4/5 UTF-16LE CVar Scanner & Live DRS Control
 * ========================================================================= */
static size_t write_utf16le(uint8_t *dst, const char *ascii) {
    size_t i, n = strlen(ascii);
    for (i = 0u; i < n; ++i) {
        dst[2u * i]      = (uint8_t)ascii[i];
        dst[2u * i + 1u] = 0u;
    }
    dst[2u * n]      = 0u;
    dst[2u * n + 1u] = 0u;
    return (n + 1u) * 2u;
}

static OPTI_TEST_NOINLINE void test_ue_cvar_scanner_and_drs(void) {
    uint8_t            eboot[2048];
    size_t             off = 0x100u;
    OptiUeScanResult   scan;
    OptiAdapterContext ctx;
    OptiDrsState       drs;
    float              cvar_sp  = 67.0f;
    float              cvar_min = 57.0f;
    float              cvar_max = 67.0f;
    int32_t            cvar_taa = 1;
    const OptiAdapter *ue = opti_adapter_ue_get();

    memset(eboot, 0, sizeof(eboot));
    off += write_utf16le(eboot + off, "r.ScreenPercentage");
    off += write_utf16le(eboot + off, "r.DynamicRes.MinScreenPercentage");
    off += write_utf16le(eboot + off, "r.DynamicRes.MaxScreenPercentage");
    off += write_utf16le(eboot + off, "r.FidelityFX.FSR2.Enabled");

    assert(opti_ue_scan_buffer(eboot, sizeof(eboot), NULL, &scan) == 0);
    assert(scan.engine_major == 4);
    assert(scan.has_fsr2_plugin == 1u);
    assert(scan.anchors_found == 4u);

    /* Add UE5 TSR anchor and verify UE5 detection */
    (void)write_utf16le(eboot + off, "r.TSR.History.ScreenPercentage");
    assert(opti_ue_scan_buffer(eboot, sizeof(eboot), NULL, &scan) == 0);
    assert(scan.engine_major == 5);
    assert(scan.has_tsr == 1u);

    /* Bind live CVars, install, apply clamped DRS, query, uninstall & verify restore */
    opti_ue_bind_live_cvars(&cvar_sp, &cvar_min, &cvar_max, &cvar_taa);
    memset(&ctx, 0, sizeof(ctx));
    ctx.eboot_base = (uint64_t)(uintptr_t)eboot;
    ctx.eboot_size = sizeof(eboot);
    assert(ue->install(&ctx) == 0);
    assert(ue->apply_drs(&ctx, 10.0f, 150.0f, 60.0f) == 0);
    assert(fabsf(cvar_min - 25.0f) < 0.01f);  /* Clamped to 25.0 */
    assert(fabsf(cvar_max - 100.0f) < 0.01f); /* Clamped to 100.0 */
    assert(fabsf(cvar_sp  - 60.0f) < 0.01f);

    assert(ue->query_drs(&ctx, &drs) == 0);
    assert(drs.supported == 1u && drs.active == 1u);
    assert(fabsf(drs.current_screen_pct - 60.0f) < 0.01f);

    ue->uninstall(&ctx);
    assert(fabsf(cvar_sp  - 67.0f) < 0.01f);
    assert(fabsf(cvar_min - 57.0f) < 0.01f);
    assert(fabsf(cvar_max - 67.0f) < 0.01f);
    printf("[PASS] test_ue_cvar_scanner_and_drs\n");
}

/* =========================================================================
 * Test 9: Read-Only DCB / PM4 Auto-Probe Walker & GFX10 T# Classifier
 * ========================================================================= */
static uint32_t pm4_hdr3(uint32_t op, uint32_t total_words) {
    return (3u << 30) | (((total_words - 2u) & 0x3FFFu) << 16) | ((op & 0xFFu) << 8);
}

static OPTI_TEST_NOINLINE void test_dcb_probe_pm4_and_classifier(void) {
    /* 4096-byte descriptor table holding 5 aligned 32-byte GFX10 T# descriptors */
    static uint32_t table[1024];
    uint32_t        ib_cmd[16];
    uint32_t        cmd[32];
    uint64_t        tbl_addr = (uint64_t)(uintptr_t)table;
    uint64_t        ib_addr  = (uint64_t)(uintptr_t)ib_cmd;
    OptiProbeResult res;
    uint32_t        i;
    int             saw_color = 0, saw_depth = 0, saw_mv = 0, saw_out = 0, saw_ui = 0;

    memset(table, 0, sizeof(table));
    make_gfx10_tsharp(&table[0],  0x400000000ull, 1920u, 1080u, 75u); /* HDR Color */
    make_gfx10_tsharp(&table[8],  0x410000000ull, 1920u, 1080u, 39u); /* D32 Depth */
    make_gfx10_tsharp(&table[16], 0x420000000ull, 1920u, 1080u, 34u); /* RG16F MV */
    make_gfx10_tsharp(&table[24], 0x430000000ull, 3840u, 2160u, 75u); /* 4K Output */
    make_gfx10_tsharp(&table[32], 0x440000000ull, 3840u, 2160u, 56u); /* 4K RGBA8 UI */

    /* Secondary IB containing 1 dispatch + a self-loop CHAIN (tests cycle protection!) */
    memset(ib_cmd, 0, sizeof(ib_cmd));
    ib_cmd[0] = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT */
    ib_cmd[1] = 240u; ib_cmd[2] = 135u; ib_cmd[3] = 1u; ib_cmd[4] = 1u;
    ib_cmd[5] = pm4_hdr3(0x3Fu, 4u); /* INDIRECT_BUFFER back to itself */
    ib_cmd[6] = (uint32_t)(ib_addr & 0xFFFFFFFFull);
    ib_cmd[7] = (uint32_t)((ib_addr >> 32) & 0xFFFFu);
    ib_cmd[8] = 9u;

    /* Primary DCB: SET_SH_REG CS_UD0..1 = table, DISPATCH_DIRECT, INDIRECT_BUFFER -> ib_cmd */
    memset(cmd, 0, sizeof(cmd));
    cmd[0] = pm4_hdr3(0x76u, 4u); /* SET_SH_REG */
    cmd[1] = 0x240u;              /* COMPUTE_USER_DATA_0 */
    cmd[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    cmd[3] = (uint32_t)((tbl_addr >> 32) & 0xFFFFu);
    cmd[4] = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT */
    cmd[5] = 480u; cmd[6] = 270u; cmd[7] = 1u; cmd[8] = 1u;
    cmd[9]  = pm4_hdr3(0x3Fu, 4u); /* INDIRECT_BUFFER */
    cmd[10] = (uint32_t)(ib_addr & 0xFFFFFFFFull);
    cmd[11] = (uint32_t)((ib_addr >> 32) & 0xFFFFu);
    cmd[12] = 9u;

    assert(opti_probe_analyze_pm4(cmd, 13u, 3840u, 2160u, &res) == 0);
    assert(res.status == (uint32_t)OPTI_PROBE_DONE);
    assert(res.total_dispatches == 2u);
    assert(res.total_tables == 1u);
    assert(res.candidate_count == 5u);

    for (i = 0u; i < res.candidate_count; ++i) {
        switch (res.candidates[i].inferred_role) {
            case OPTI_ROLE_COLOR:  saw_color = 1; break;
            case OPTI_ROLE_DEPTH:  saw_depth = 1; break;
            case OPTI_ROLE_MV:     saw_mv    = 1; break;
            case OPTI_ROLE_OUTPUT: saw_out   = 1; break;
            case OPTI_ROLE_UI:     saw_ui    = 1; break;
            default: break;
        }
    }
    assert(saw_color && saw_depth && saw_mv && saw_out && saw_ui);
    printf("[PASS] test_dcb_probe_pm4_and_classifier\n");
}

/* =========================================================================
 * Test 10: Adapter Manager Cascade & Companion UE DRS Routing
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_adapter_manager_routing(void) {
    uint8_t            pro_eboot[4096];
    uint8_t            base_eboot[4096];
    uint8_t            unknown_eboot[1024];
    const uint64_t     size_rva  = 0x600u;
    const uint64_t     write_rva = 0x608u;
    uint64_t           orig_sz   = (uint64_t)(uintptr_t)&fake_pssr_size_fn;
    uint64_t           orig_wr   = (uint64_t)(uintptr_t)&fake_pssr_write_fn;
    const uint8_t      fsr2_prologue[] = {
        0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56,
        0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC,
        0x88, 0x02, 0x00, 0x00, 0x48, 0x85, 0xFF, 0x74,
        0x42, 0x48, 0x85, 0xF6, 0x74, 0x3D
    };
    OptiProfile        jedi;
    OptiAdapterContext ctx;
    OptiDrsState       drs;
    OptiProbeResult    probe_res;
    float              sp = 67.0f, dmin = 57.0f, dmax = 67.0f;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    assert(opti_profile_resolve_for_title("PPSA07783", "/nonexistent_dir_opti", &jedi) == 0);

    /* Case A: Jedi: Survivor on PS5 Pro (PSSR GOT + FSR2 + UE4) -> picks PSSR + companion UE DRS! */
    build_synthetic_pssr_elf(pro_eboot, sizeof(pro_eboot), size_rva, write_rva);
    memcpy(pro_eboot + size_rva, &orig_sz, 8u);
    memcpy(pro_eboot + write_rva, &orig_wr, 8u);
    memcpy(pro_eboot + 0x700u, fsr2_prologue, sizeof(fsr2_prologue));
    (void)write_utf16le(pro_eboot + 0x800u, "r.ScreenPercentage");
    opti_ue_bind_live_cvars(&sp, &dmin, &dmax, NULL);

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id       = "PPSA07783";
    ctx.eboot_base     = (uint64_t)(uintptr_t)pro_eboot;
    ctx.eboot_size     = sizeof(pro_eboot);
    ctx.console_model  = (uint32_t)OPTI_CONSOLE_PRO;
    ctx.active_profile = &jedi;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PSSR);
    /* Companion UE DRS works seamlessly even while PSSR is active! */
    assert(opti_adapter_apply_drs(&ctx, 55.0f, 67.0f, 62.0f) == 0);
    assert(opti_adapter_query_drs(&ctx, &drs) == 0 && fabsf(drs.current_screen_pct - 62.0f) < 0.01f);
    opti_adapter_uninstall_active(&ctx);
    assert(opti_adapter_get_active() == NULL);
    assert(fabsf(sp - 67.0f) < 0.01f);

    /* Case B: Jedi: Survivor on Base PS5 (NO PSSR, has FSR2 + UE4) -> cascades to FSR2 + UE DRS! */
    memset(base_eboot, 0x90, sizeof(base_eboot));
    memcpy(base_eboot + 0x200u, fsr2_prologue, sizeof(fsr2_prologue));
    (void)write_utf16le(base_eboot + 0x400u, "r.ScreenPercentage");
    opti_ue_bind_live_cvars(&sp, &dmin, &dmax, NULL);
    ctx.eboot_base    = (uint64_t)(uintptr_t)base_eboot;
    ctx.eboot_size    = sizeof(base_eboot);
    ctx.console_model = (uint32_t)OPTI_CONSOLE_BASE;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_FSR2);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(opti_adapter_apply_drs(&ctx, 50.0f, 65.0f, 58.0f) == 0);
    assert(fabsf(sp - 58.0f) < 0.01f);
    opti_adapter_uninstall_active(&ctx);
    assert(opti_adapter_is_trampoline_active() == 0);
    assert(memcmp(base_eboot + 0x200u, fsr2_prologue, sizeof(fsr2_prologue)) == 0);

    /* Case C: Unknown game with zero recognized symbols -> falls back cleanly to DCB Auto-Probe */
    memset(unknown_eboot, 0, sizeof(unknown_eboot));
    ctx.title_id       = "PPSA99999";
    ctx.eboot_base     = (uint64_t)(uintptr_t)unknown_eboot;
    ctx.eboot_size     = sizeof(unknown_eboot);
    ctx.active_profile = NULL;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(opti_adapter_get_probe_result(&ctx, &probe_res) == 0);
    assert(probe_res.status == (uint32_t)OPTI_PROBE_DONE);
    assert(strcmp(probe_res.suggested_adapter, "dcb_probe") == 0);
    opti_adapter_uninstall_active(&ctx);

    printf("[PASS] test_adapter_manager_routing\n");
}

/* =========================================================================
 * Test 11: Embedded Profiles Integrity & Universal Wildcard Fallback
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_embedded_profiles_integrity_and_wildcard_fallback(void) {
    static const struct {
        const char *title_id;
        const char *expected_id;
        const char *expected_engine;
        uint32_t    expected_pref;
        uint8_t     expected_wildcard;
    } k_cases[] = {
        {"PPSA38500", "gta-vi",  "RAGE9", OPTI_ADAPTER_PROFILE, 0u},
        {"PPSA07783", "default", "Auto",  OPTI_ADAPTER_PSSR,    1u},
        {"PPSA34579", "default", "Auto",  OPTI_ADAPTER_PSSR,    1u},
        {"PPSA03974", "default", "Auto",  OPTI_ADAPTER_PSSR,    1u},
        {"PPSA99999", "default", "Auto",  OPTI_ADAPTER_PSSR,    1u},
    };
    char   seen_ids[8][32];
    char   seen_tids[16][16];
    size_t seen_id_n  = 0u;
    size_t seen_tid_n = 0u;
    size_t i, j, k;

    /* Exactly 2 embedded profiles ship inside prism5.elf: PPSA38500.ini + default.ini */
    assert(opti_profile_embedded_count() == 2u);

    /* Ensure every raw embedded INI parses cleanly with unique valid TitleIDs & zero rogue RVAs */
    for (i = 0u; i < opti_profile_embedded_count(); ++i) {
        const char *fname = NULL;
        const char *hint  = NULL;
        const char *ini   = NULL;
        size_t      len   = 0u;
        OptiProfile p;
        assert(opti_profile_embedded_at(i, &fname, &hint, &ini, &len) == 0);
        assert(fname != NULL && ini != NULL && len > 0u);
        assert(opti_profile_parse_ini(ini, len, &p) == 0);
        assert(p.id[0] != '\0' && p.game_name[0] != '\0' && p.engine[0] != '\0' && p.title_id_count >= 1u);

        /* Unique profile id check */
        for (j = 0u; j < seen_id_n; ++j) {
            assert(strcmp(seen_ids[j], p.id) != 0);
        }
        assert(seen_id_n < 8u);
        snprintf(seen_ids[seen_id_n++], 32u, "%s", p.id);

        /* Unique valid TitleID check across all embedded profiles */
        for (k = 0u; k < p.title_id_count; ++k) {
            const char *tid = p.title_ids[k];
            if (strcmp(tid, "*") != 0) {
                assert(opti_profile_validate_title_id(tid) == 1);
                assert(strncmp(tid, "PPSA", 4u) == 0 && strlen(tid) == 9u);
            }
            for (j = 0u; j < seen_tid_n; ++j) {
                assert(strcmp(seen_tids[j], tid) != 0);
            }
            assert(seen_tid_n < 16u);
            snprintf(seen_tids[seen_tid_n++], 16u, "%s", tid);
        }

        /* Only verified profile-vtable title (gta-vi) carries vtable_hook RVAs & byte patches */
        if (strcmp(p.id, "gta-vi") == 0) {
            assert(p.vtable_hook.enabled == 1u);
            assert(p.patch_count >= 10u);
        } else {
            assert(strcmp(p.id, "default") == 0);
            assert(p.is_wildcard == 1u);
            assert(p.vtable_hook.enabled == 0u);
            assert(p.patch_count == 0u);
        }
    }

    for (i = 0u; i < sizeof(k_cases) / sizeof(k_cases[0]); ++i) {
        OptiProfile p;
        assert(opti_profile_resolve_for_title(k_cases[i].title_id, "/nonexistent_dir_opti", &p) == 0);
        assert(strcmp(p.id, k_cases[i].expected_id) == 0);
        assert(strcmp(p.engine, k_cases[i].expected_engine) == 0);
        assert(p.preferred_adapter == k_cases[i].expected_pref);
        assert(p.is_wildcard == k_cases[i].expected_wildcard);
        assert(p.is_embedded == 1u);
    }
    printf("[PASS] test_embedded_profiles_integrity_and_wildcard_fallback\n");
}

/* =========================================================================
 * Test 12: x86-64 Instruction-Length Decoder (Legacy, REX, 0F, VEX, ModRM/SIB)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_x86_instruction_decoder(void) {
    int rip = 0, doff = -1;

    /* 1-byte push rbp, nop, ret */
    {
        const uint8_t b1[] = {0x55u};
        const uint8_t b2[] = {0x90u};
        const uint8_t b3[] = {0xC3u};
        assert(opti_x86_decode_insn_len(b1, sizeof(b1), &rip, &doff) == 1 && rip == 0);
        assert(opti_x86_decode_insn_len(b2, sizeof(b2), &rip, &doff) == 1 && rip == 0);
        assert(opti_x86_decode_insn_len(b3, sizeof(b3), &rip, &doff) == 1 && rip == 0);
    }
    /* REX + ModRM + imm32/imm64 */
    {
        const uint8_t mov_rbp_rsp[] = {0x48u, 0x89u, 0xE5u};
        const uint8_t push_r15[]    = {0x41u, 0x57u};
        const uint8_t sub_rsp[]     = {0x48u, 0x81u, 0xECu, 0x88u, 0x02u, 0x00u, 0x00u};
        const uint8_t movabs_rax[]  = {0x48u, 0xB8u, 1, 2, 3, 4, 5, 6, 7, 8};
        assert(opti_x86_decode_insn_len(mov_rbp_rsp, sizeof(mov_rbp_rsp), &rip, &doff) == 3 && rip == 0);
        assert(opti_x86_decode_insn_len(push_r15, sizeof(push_r15), &rip, &doff) == 2 && rip == 0);
        assert(opti_x86_decode_insn_len(sub_rsp, sizeof(sub_rsp), &rip, &doff) == 7 && rip == 0);
        assert(opti_x86_decode_insn_len(movabs_rax, sizeof(movabs_rax), &rip, &doff) == 10 && rip == 0);
    }
    /* 2-byte 0F, SIB+disp8, endbr64, 3-byte 0F 38 / 0F 3A */
    {
        const uint8_t nop5[]    = {0x0Fu, 0x1Fu, 0x44u, 0x00u, 0x00u};
        const uint8_t endbr64[] = {0xF3u, 0x0Fu, 0x1Eu, 0xFAu};
        const uint8_t je_rel32[]= {0x0Fu, 0x84u, 0x10u, 0x00u, 0x00u, 0x00u};
        const uint8_t pshufb[]  = {0x66u, 0x0Fu, 0x38u, 0x00u, 0xC1u};
        const uint8_t palignr[] = {0x66u, 0x0Fu, 0x3Au, 0x0Fu, 0xC1u, 0x04u};
        assert(opti_x86_decode_insn_len(nop5, sizeof(nop5), &rip, &doff) == 5 && rip == 0);
        assert(opti_x86_decode_insn_len(endbr64, sizeof(endbr64), &rip, &doff) == 4 && rip == 0);
        assert(opti_x86_decode_insn_len(je_rel32, sizeof(je_rel32), &rip, &doff) == 6 && rip == 3 && doff == 2);
        assert(opti_x86_decode_insn_len(pshufb, sizeof(pshufb), &rip, &doff) == 5 && rip == 0);
        assert(opti_x86_decode_insn_len(palignr, sizeof(palignr), &rip, &doff) == 6 && rip == 0);
    }
    /* VEX 2-byte & 3-byte (PS5 Zen 2 AVX2) */
    {
        const uint8_t vmovss_rip[] = {0xC5u, 0xFAu, 0x10u, 0x05u, 0x20u, 0x01u, 0x00u, 0x00u};
        const uint8_t vbcast_rip[] = {0xC4u, 0xE2u, 0x79u, 0x18u, 0x05u, 0x23u, 0x0Cu, 0x99u, 0x03u};
        const uint8_t vzeroupper[] = {0xC5u, 0xF8u, 0x77u};
        assert(opti_x86_decode_insn_len(vmovss_rip, sizeof(vmovss_rip), &rip, &doff) == 8 && rip == 1 && doff == 4);
        assert(opti_x86_decode_insn_len(vbcast_rip, sizeof(vbcast_rip), &rip, &doff) == 9 && rip == 1 && doff == 5);
        assert(opti_x86_decode_insn_len(vzeroupper, sizeof(vzeroupper), &rip, &doff) == 3 && rip == 0);
    }
    /* RIP-relative ModRM + trailing immediate, Group 3 F7, CALL/JMP/Jcc */
    {
        const uint8_t mov_rip_imm32[] = {0x48u, 0xC7u, 0x05u, 0x10u, 0x00u, 0x00u, 0x00u, 1, 0, 0, 0};
        const uint8_t cmp_rip_imm8[]  = {0x80u, 0x3Du, 0x20u, 0x00u, 0x00u, 0x00u, 0x00u};
        const uint8_t test_f7[]       = {0xF7u, 0xC7u, 0x01u, 0x00u, 0x00u, 0x00u};
        const uint8_t not_f7[]        = {0xF7u, 0xD7u};
        const uint8_t call_rel32[]    = {0xE8u, 0x10u, 0x00u, 0x00u, 0x00u};
        const uint8_t jz_rel8[]       = {0x74u, 0x22u};
        assert(opti_x86_decode_insn_len(mov_rip_imm32, sizeof(mov_rip_imm32), &rip, &doff) == 11 && rip == 1 && doff == 3);
        assert(opti_x86_decode_insn_len(cmp_rip_imm8, sizeof(cmp_rip_imm8), &rip, &doff) == 7 && rip == 1 && doff == 2);
        assert(opti_x86_decode_insn_len(test_f7, sizeof(test_f7), &rip, &doff) == 6 && rip == 0);
        assert(opti_x86_decode_insn_len(not_f7, sizeof(not_f7), &rip, &doff) == 2 && rip == 0);
        assert(opti_x86_decode_insn_len(call_rel32, sizeof(call_rel32), &rip, &doff) == 5 && rip == 2 && doff == 1);
        assert(opti_x86_decode_insn_len(jz_rel8, sizeof(jz_rel8), &rip, &doff) == 2 && rip == 4 && doff == 1);
    }
    /* Fail-closed checks: invalid 64-bit op, truncated RIP disp, illegal REX+VEX */
    {
        const uint8_t invalid64[] = {0x06u};
        const uint8_t trunc_rip[] = {0x48u, 0x8Bu, 0x05u, 0x11u, 0x22u};
        const uint8_t bad_rex_v[] = {0x48u, 0xC5u, 0xF8u, 0x77u};
        assert(opti_x86_decode_insn_len(invalid64, sizeof(invalid64), &rip, &doff) == -1);
        assert(opti_x86_decode_insn_len(trunc_rip, sizeof(trunc_rip), &rip, &doff) == -1);
        assert(opti_x86_decode_insn_len(bad_rex_v, sizeof(bad_rex_v), &rip, &doff) == -1);
    }
    printf("[PASS] test_x86_instruction_decoder\n");
}

/* =========================================================================
 * Test 13: RIP-Relative Relocation Math & Fail-Closed Guardrails
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_x86_trampoline_relocation(void) {
    uint8_t            stub[OPTI_TRAMPOLINE_STUB_SIZE];
    OptiTrampolineInfo info;

    /* Case A: Near REL32 detour with RIP-relative mov rax, [rip+0x1000] */
    {
        const uint64_t target = 0x0000000100001000ull;
        const uint64_t detour = 0x0000000100010000ull;
        const uint64_t stub_a = 0x0000000100020000ull;
        const uint8_t  code[] = {
            0x48u, 0x8Bu, 0x05u, 0x00u, 0x10u, 0x00u, 0x00u, /* mov rax, [rip+0x1000] -> abs 0x100002007 */
            0xC3u
        };
        int32_t  reloc_disp = 0;
        uint64_t resolved;
        assert(opti_trampoline_build(target, code, sizeof(code), detour, stub_a, stub, sizeof(stub), &info) == 0);
        assert((info.flags & (uint32_t)OPTI_TRAMP_FLAG_REL32_JMP) != 0u);
        assert((info.flags & (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC) != 0u);
        assert(info.stolen_len == 7u);
        assert(info.relocated_insns == 1u);
        assert(info.patch_bytes[0] == 0xE9u && info.patch_bytes[5] == 0x90u && info.patch_bytes[6] == 0x90u);
        memcpy(&reloc_disp, stub + 3u, 4u);
        resolved = (stub_a + 7ull) + (uint64_t)(int64_t)reloc_disp;
        assert(resolved == target + 7ull + 0x1000ull);
    }

    /* Case B: Far ABS64 detour (>2 GiB) with VEX RIP-rel + CALL rel32 + JZ rel8 */
    {
        const uint64_t target = 0x0000000100001000ull;
        const uint64_t detour = 0x0000000500002000ull; /* +16 GiB away -> requires 14-byte abs64 */
        const uint64_t stub_a = 0x0000000100050000ull; /* near target for VEX RIP-rel */
        const uint8_t  code[] = {
            0xC5u, 0xFAu, 0x10u, 0x05u, 0x40u, 0x00u, 0x00u, 0x00u, /* 8B: vmovss xmm0, [rip+0x40] */
            0xE8u, 0x80u, 0x00u, 0x00u, 0x00u,                      /* 5B: call +0x80 (abs target+13+0x80) */
            0x74u, 0x30u,                                           /* 2B: jz +0x30 (abs target+15+0x30) */
            0x90u, 0x90u
        };
        int32_t  d_vex = 0, d_call = 0, d_jz = 0;
        assert(opti_trampoline_build(target, code, sizeof(code), detour, stub_a, stub, sizeof(stub), &info) == 0);
        assert((info.flags & (uint32_t)OPTI_TRAMP_FLAG_ABS64_JMP) != 0u);
        assert(info.stolen_len == 15u);
        assert(info.relocated_insns == 3u);
        assert(info.patch_bytes[0] == 0xFFu && info.patch_bytes[1] == 0x25u && info.patch_bytes[14] == 0x90u);

        /* Verify all 3 relocated instructions land on exact original targets */
        memcpy(&d_vex, stub + 4u, 4u);
        assert((stub_a + 8ull) + (uint64_t)(int64_t)d_vex == (target + 8ull + 0x40ull));
        memcpy(&d_call, stub + 8u + 1u, 4u);
        assert((stub_a + 13ull) + (uint64_t)(int64_t)d_call == (target + 13ull + 0x80ull));
        /* jz rel8 widened to 0F 84 rel32 at stub+13 (length 6) */
        assert(stub[13] == 0x0Fu && stub[14] == 0x84u);
        memcpy(&d_jz, stub + 15u, 4u);
        assert((stub_a + 19ull) + (uint64_t)(int64_t)d_jz == (target + 15ull + 0x30ull));
    }

    /* Case C: Fail-closed checks */
    {
        /* 1. RIP-relative ModRM when stub is > 2 GiB away -> MUST fail */
        const uint8_t rip_code[] = {0x48u, 0x8Bu, 0x05u, 0x00u, 0x10u, 0x00u, 0x00u, 0xC3u};
        assert(opti_trampoline_build(0x0000000100001000ull, rip_code, sizeof(rip_code),
                                     0x0000000100010000ull, 0x0000000800000000ull,
                                     stub, sizeof(stub), &info) < 0);

        /* 2. Function shorter than 5-byte detour (early RET) -> MUST fail */
        const uint8_t tiny_ret[] = {0x31u, 0xC0u, 0xC3u, 0xCCu, 0xCCu, 0xCCu};
        assert(opti_trampoline_build(0x0000000100001000ull, tiny_ret, sizeof(tiny_ret),
                                     0x0000000100010000ull, 0x0000000100020000ull,
                                     stub, sizeof(stub), &info) < 0);

        /* 3. Short jump looping back inside stolen bytes -> MUST fail */
        const uint8_t loop_in[] = {0x90u, 0x90u, 0x90u, 0x74u, 0xFBu, 0x90u}; /* jz -5 -> offset 0 */
        assert(opti_trampoline_build(0x0000000100001000ull, loop_in, sizeof(loop_in),
                                     0x0000000100010000ull, 0x0000000100020000ull,
                                     stub, sizeof(stub), &info) < 0);

        /* 4. Unconditional 5-byte JMP thunk when 14-byte ABS64 detour is needed -> MUST fail */
        const uint8_t jmp_thunk[] = {
            0xE9u, 0x40u, 0x00u, 0x00u, 0x00u,
            0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu, 0xCCu
        };
        assert(opti_trampoline_build(0x0000000100001000ull, jmp_thunk, sizeof(jmp_thunk),
                                     0x0000000500002000ull, 0x0000000100020000ull,
                                     stub, sizeof(stub), &info) < 0);

        /* 5. Indirect PLT/GOT jmp qword ptr [rip+disp32] (FF 25 ...) under 14-byte detour -> MUST fail */
        const uint8_t got_jmp_thunk[] = {
            0xFFu, 0x25u, 0x00u, 0x10u, 0x00u, 0x00u,
            0x90u, 0x90u, 0x90u, 0x90u, 0x90u, 0x90u, 0x90u, 0x90u, 0x90u
        };
        assert(opti_trampoline_build(0x0000000100001000ull, got_jmp_thunk, sizeof(got_jmp_thunk),
                                     0x0000000500002000ull, 0x0000000100020000ull,
                                     stub, sizeof(stub), &info) < 0);

        /* 6. REX-prefixed indirect jmp r8 (41 FF E0) before min_patch_len -> MUST fail */
        const uint8_t reg_jmp_thunk[] = {
            0x41u, 0xFFu, 0xE0u, 0x90u, 0x90u, 0x90u
        };
        assert(opti_trampoline_build(0x0000000100001000ull, reg_jmp_thunk, sizeof(reg_jmp_thunk),
                                     0x0000000100010000ull, 0x0000000100020000ull,
                                     stub, sizeof(stub), &info) < 0);
    }
    printf("[PASS] test_x86_trampoline_relocation\n");
}

/* =========================================================================
 * Test 14: FSR2/3 Strict ABI Validation + Live Executable x86-64 Trampoline
 * ========================================================================= */
#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__PROSPERO__)
static int32_t            g_live_rip_const = 42;
static OptiTrampolineInfo g_live_tramp_info;
static int                g_live_hook_enabled = 1;
static int                g_live_hook_hits    = 0;

static OPTI_NO_SAN_FUNC int32_t call_live_code(uint64_t addr, int32_t x) {
    typedef int32_t (*LiveFn)(int32_t);
    LiveFn fn = (LiveFn)(uintptr_t)addr;
    return fn(x);
}

static OPTI_NO_SAN_FUNC int32_t live_x86_detour(int32_t x) {
    int32_t base_val;
    g_live_hook_hits++;
    base_val = call_live_code(g_live_tramp_info.stub_addr, x);
    return g_live_hook_enabled ? (base_val + 1000) : base_val;
}
#endif

static OPTI_TEST_NOINLINE void test_fsr_abi_and_live_trampoline(void) {
    OptiFfxDispatchDesc desc;

    /* Valid desc passes strict ABI validation */
    memset(&desc, 0, sizeof(desc));
    make_gfx10_tsharp(desc.color.tsharp, 0x300000000ull, 1920u, 1080u, 75u);
    desc.color.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.depth.tsharp, 0x310000000ull, 1920u, 1080u, 39u);
    desc.depth.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.motion_vectors.tsharp, 0x320000000ull, 1920u, 1080u, 34u);
    desc.motion_vectors.has_inline_tsharp = 1u;
    make_gfx10_tsharp(desc.output.tsharp, 0x340000000ull, 3840u, 2160u, 75u);
    desc.output.has_inline_tsharp = 1u;
    desc.render_width        = 1920u;
    desc.render_height       = 1080u;
    desc.jitter_x            = 0.25f;
    desc.jitter_y            = -0.25f;
    desc.mv_scale_x          = -1920.0f;
    desc.mv_scale_y          = -1080.0f;
    desc.frame_time_delta_ms = 33.3f;
    desc.camera_fov_y_rad    = 1.047f;
    assert(opti_fsr_validate_dispatch_desc(&desc) == 0);

    /* Reject NaN jitter, bogus dimensions, missing output T#, invalid FOV, negative dt */
    {
        OptiFfxDispatchDesc bad      = desc;
        uint32_t            nan_bits = 0x7FC00000u; /* IEEE-754 quiet NaN (no float-div-by-zero UBSan) */
        memcpy(&bad.jitter_x, &nan_bits, sizeof(nan_bits));
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);

        bad               = desc;
        bad.render_width  = 64u;
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);

        bad                            = desc;
        bad.output.has_inline_tsharp   = 0u;
        bad.output.resource            = NULL;
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);

        bad                  = desc;
        bad.camera_fov_y_rad = 5.0f;
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);

        bad                     = desc;
        bad.frame_time_delta_ms = -1.0f;
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);
    }

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__PROSPERO__)
    /*
     * Live executable x86-64 trampoline verification on Linux x86-64 CI runners!
     * Emits a real x86-64 function with a RIP-relative load:
     *   mov eax, dword ptr [rip + disp32]   (6 bytes -> loads g_live_rip_const)
     *   add eax, edi                        (2 bytes)
     *   nop; nop; nop; nop; nop; nop; nop   (7 bytes padding for abs64 if needed)
     *   ret                                 (1 byte)
     */
    {
        size_t   pg   = (size_t)sysconf(_SC_PAGESIZE);
        uint8_t *page = (uint8_t *)mmap(NULL, pg, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        uint8_t *fn;
        int64_t  d;
        int32_t  disp32;
        assert(page != MAP_FAILED);
        memset(page, 0xCC, pg);
        /* Place fn at page+16 so [fn - 8] is safely inside the RX page under Clang -fsanitize=function */
        fn = page + 16u;
        /* Place constant inside same page (+0x100) so RIP-relative load is guaranteed in rel32 range */
        memcpy(fn + 0x100u, &g_live_rip_const, 4u);
        d      = (int64_t)((uintptr_t)(fn + 0x100u) - (uintptr_t)(fn + 6u));
        disp32 = (int32_t)d;
        fn[0]  = 0x8Bu;
        fn[1]  = 0x05u;
        memcpy(fn + 2u, &disp32, 4u);
        fn[6]  = 0x01u;
        fn[7]  = 0xF8u; /* add eax, edi */
        memset(fn + 8u, 0x90, 16u);
        fn[24] = 0xC3u; /* ret */
        assert(mprotect(page, pg, PROT_READ | PROT_EXEC) == 0);
        __builtin___clear_cache((char *)fn, (char *)fn + 32);

        /* Baseline before hook */
        assert(call_live_code((uint64_t)(uintptr_t)fn, 7) == 49);

        /* Install relocated trampoline */
        opti_trampoline_init(&g_live_tramp_info);
        assert(opti_trampoline_install((uint64_t)(uintptr_t)fn,
                                       (uint64_t)(uintptr_t)&live_x86_detour,
                                       &g_live_tramp_info) == 0);
        assert((g_live_tramp_info.flags & (uint32_t)OPTI_TRAMP_FLAG_INSTALLED) != 0u);
        assert((g_live_tramp_info.flags & (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC) != 0u);

        /* Active hook intercepts AND invokes relocated RIP-relative original */
        g_live_hook_hits    = 0;
        g_live_hook_enabled = 1;
        assert(call_live_code((uint64_t)(uintptr_t)fn, 7) == 1049);
        assert(g_live_hook_hits == 1);

        /* OFF passthrough returns exact original value via relocated stub */
        g_live_hook_enabled = 0;
        assert(call_live_code((uint64_t)(uintptr_t)fn, 7) == 49);
        assert(g_live_hook_hits == 2);

        /* Uninstall restores original bytes and executes natively without hook */
        assert(opti_trampoline_uninstall(&g_live_tramp_info) == 0);
        assert(call_live_code((uint64_t)(uintptr_t)fn, 7) == 49);
        assert(g_live_hook_hits == 2);
        (void)munmap(page, pg);
    }
#endif
    printf("[PASS] test_fsr_abi_and_live_trampoline\n");
}

/* =========================================================================
 * Test 15: PS5 VideoOut Scanout T# Builder (SDR/HDR10, 64KB_R_X / Linear)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_scanout_tsharp_builder(void) {
    uint32_t       d[8];
    const uint64_t addr4k   = 0x208000000ull; /* 2 MiB aligned Direct Memory VA */
    const uint64_t addr1440 = 0x20C200000ull;
    const uint64_t addr1080 = 0x210400000ull;

    assert(sizeof(OptiVideoOutBuffer) == 32u);

    /* 1. 4K SDR 64KB_R_X tiled */
    memset(d, 0xAA, sizeof(d));
    opti_tsharp_build_scanout(d, addr4k, 3840u, 2160u, 0, 1);
    assert(opti_tsharp_base_addr(d) == addr4k);
    assert(opti_tsharp_width(d) == 3840u);
    assert(opti_tsharp_height(d) == 2160u);
    assert(opti_tsharp_format(d) == 56u);
    assert(((d[3] >> 20) & 0x1Fu) == 27u);
    assert(((d[3] >> 28) & 0xFu) == 9u);
    assert(d[4] == 0u);

    /* 2. 1440p HDR10 64KB_R_X tiled */
    memset(d, 0xAA, sizeof(d));
    opti_tsharp_build_scanout(d, addr1440, 2560u, 1440u, 1, 1);
    assert(opti_tsharp_base_addr(d) == addr1440);
    assert(opti_tsharp_width(d) == 2560u);
    assert(opti_tsharp_height(d) == 1440u);
    assert(opti_tsharp_format(d) == 50u);
    assert(((d[3] >> 20) & 0x1Fu) == 27u);
    assert(d[4] == 0u);

    /* 3. 1080p SDR linear (pitch_texels - 1 in word4) */
    memset(d, 0xAA, sizeof(d));
    opti_tsharp_build_scanout(d, addr1080, 1920u, 1080u, 0, 0);
    assert(opti_tsharp_base_addr(d) == addr1080);
    assert(opti_tsharp_width(d) == 1920u);
    assert(opti_tsharp_height(d) == 1080u);
    assert(opti_tsharp_format(d) == 56u);
    assert(((d[3] >> 20) & 0x1Fu) == 0u);
    assert(d[4] == 1919u);

    /* 4. Null/zero-dim safety */
    opti_tsharp_build_scanout(NULL, addr4k, 1920u, 1080u, 0, 1);
    memset(d, 0x55, sizeof(d));
    opti_tsharp_build_scanout(d, addr4k, 0u, 1080u, 0, 1);
    assert(d[0] == 0x55555555u);
    opti_tsharp_build_scanout(d, addr4k, 1920u, 0u, 0, 1);
    assert(d[0] == 0x55555555u);
    printf("[PASS] test_scanout_tsharp_builder\n");
}

/* =========================================================================
 * Test 16: Stage 6 Real PM4/T# Auto-Probe Classifier, Live Capture Feed,
 *          Multi-Engine Detection & Rich Round-Trip .ini Generation
 * ========================================================================= */
static void make_gfx10_tsharp_sw(uint32_t out[8],
                                 uint64_t gpu_base_256b,
                                 uint32_t width,
                                 uint32_t height,
                                 uint32_t fmt,
                                 uint32_t sw_mode) {
    make_gfx10_tsharp(out, gpu_base_256b, width, height, fmt);
    out[3] = (9u << 28) | ((sw_mode & 0x1Fu) << 20) | 0x00000FACu;
}

static OPTI_TEST_NOINLINE void test_probe_live_pm4_roles_engine_and_ini_roundtrip(void) {
    static uint32_t table[1024];
    uint32_t        pm4[32];
    uint64_t        tbl_addr = (uint64_t)(uintptr_t)table;
    OptiProbeResult res;
    OptiFrameInputs live_in;
    OptiAdapterContext ctx;
    OptiConfig      cfg;
    OptiProfile     parsed;
    char            ini_buf[4096];
    char            tmpdir[128];
    uint32_t        i;
    float           best_depth_conf  = 0.0f;
    float           shadow_conf      = 1.0f;
    int             saw_color = 0, saw_depth = 0, saw_mv = 0, saw_out = 0, saw_reactive = 0;

    opti_probe_reset_live_capture();

    /* Build descriptor table with Color, Depth, MV, Output, Reactive + square shadowmap distractor */
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x500000000ull, 1920u, 1080u, 45u, 27u); /* R11G11B10F Color */
    make_gfx10_tsharp_sw(&table[8],  0x510000000ull, 1920u, 1080u, 39u, 27u); /* D32_FLOAT Depth */
    make_gfx10_tsharp_sw(&table[16], 0x520000000ull, 1920u, 1080u, 34u, 27u); /* RG16F MV */
    make_gfx10_tsharp_sw(&table[24], 0x530000000ull, 3840u, 2160u, 75u, 27u); /* 4K RGBA16F Output */
    make_gfx10_tsharp_sw(&table[32], 0x540000000ull, 1920u, 1080u,  1u, 27u); /* R8_UNORM Reactive */
    make_gfx10_tsharp_sw(&table[40], 0x550000000ull, 2048u, 2048u, 39u, 27u); /* Square shadowmap */

    /* Build PM4 stream binding CS user-data table followed by fullscreen 4K 16x16 DISPATCH_DIRECT */
    memset(pm4, 0, sizeof(pm4));
    pm4[0] = pm4_hdr3(0x76u, 4u); /* SET_SH_REG */
    pm4[1] = 0x0240u;             /* COMPUTE_USER_DATA_0 */
    pm4[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    pm4[3] = (uint32_t)(tbl_addr >> 32);
    pm4[4] = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT */
    pm4[5] = 240u;                /* 240 * 16 = 3840 */
    pm4[6] = 135u;                /* 135 * 16 = 2160 */
    pm4[7] = 1u;
    pm4[8] = 1u;

    assert(opti_probe_analyze_pm4(pm4, 9u, 3840u, 2160u, &res) == 0);
    assert(res.status == (uint32_t)OPTI_PROBE_DONE);
    assert(res.total_submits == 1u);
    assert(res.total_dispatches == 1u);
    assert(res.total_tables == 1u);
    assert(res.candidate_count >= 6u);
    assert(res.detected_render_w == 1920u && res.detected_render_h == 1080u);
    assert(res.detected_output_w == 3840u && res.detected_output_h == 2160u);

    for (i = 0u; i < res.candidate_count; ++i) {
        const OptiProbeCandidate *c = &res.candidates[i];
        assert(c->swizzle_mode == 27u);
        if (c->inferred_role == (uint8_t)OPTI_ROLE_COLOR && c->width == 1920u) {
            saw_color = 1;
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH && c->width == 1920u) {
            saw_depth       = 1;
            best_depth_conf = c->confidence;
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_DEPTH && c->width == 2048u) {
            shadow_conf = c->confidence;
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_MV && c->width == 1920u) {
            saw_mv = 1;
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_OUTPUT && c->width == 3840u) {
            saw_out = 1;
        } else if (c->inferred_role == (uint8_t)OPTI_ROLE_REACTIVE && c->width == 1920u) {
            saw_reactive = 1;
        }
    }
    assert(saw_color && saw_depth && saw_mv && saw_out && saw_reactive);
    assert(best_depth_conf > shadow_conf + 0.30f); /* Real 16:9 depth strictly outranks square shadowmap */

    /* Feed live active-adapter frame + PM4 stream and verify opti_adapter_trigger_probe() populates truthfully */
    opti_frame_inputs_init(&live_in);
    live_in.adapter_kind   = (uint8_t)OPTI_ADAPTER_PROFILE;
    live_in.render_width   = 1920u;
    live_in.render_height  = 1080u;
    live_in.output_width   = 3840u;
    live_in.output_height  = 2160u;
    memcpy(live_in.color.words, &table[0], 32u);
    live_in.color.valid = 1u;
    memcpy(live_in.depth.words, &table[8], 32u);
    live_in.depth.valid = 1u;
    memcpy(live_in.motion_vectors.words, &table[16], 32u);
    live_in.motion_vectors.valid = 1u;
    memcpy(live_in.output.words, &table[24], 32u);
    live_in.output.valid = 1u;
    memcpy(live_in.reactive_mask.words, &table[32], 32u);
    live_in.reactive_mask.valid = 1u;
    live_in.dcb_ptr_before = pm4;
    live_in.dcb_ptr_after  = pm4 + 9u;
    opti_probe_feed_frame(&live_in);

    /* Multi-engine signature verification (RAGE9, REEngine, Northlight, REDengine4, Zouna, UE5) */
    {
        static const struct {
            const char *anchor;
            const char *expected_engine;
        } k_eng_cases[] = {
            { "rage::grcDevice",  "RAGE9"      },
            { "via::render::Env", "REEngine"   },
            { "NorthlightCore",   "Northlight" },
            { "REDengine4_PS5",   "REDengine4" },
            { "ZounaRenderer",    "Zouna"      }
        };
        size_t e;
        opti_config_init_defaults(&cfg);
        for (e = 0u; e < sizeof(k_eng_cases) / sizeof(k_eng_cases[0]); ++e) {
            uint8_t eboot[512];
            memset(eboot, 0, sizeof(eboot));
            memcpy(eboot + 64u, k_eng_cases[e].anchor, strlen(k_eng_cases[e].anchor) + 1u);
            memset(&ctx, 0, sizeof(ctx));
            ctx.title_id   = "PPSA38500";
            ctx.eboot_base = (uint64_t)(uintptr_t)eboot;
            ctx.eboot_size = sizeof(eboot);
            ctx.config     = &cfg;
            assert(opti_adapter_trigger_probe(&ctx) == 0);
            assert(opti_adapter_get_probe_result(&ctx, &res) == 0);
            assert(strcmp(res.detected_engine, k_eng_cases[e].expected_engine) == 0);
            assert(res.total_submits >= 1u);
            assert(res.total_dispatches >= 1u);
            assert(res.total_tables >= 1u);
            assert(res.candidate_count >= 5u);
            assert(res.detected_render_w == 1920u && res.detected_output_w == 3840u);
        }
    }

    /* Generate rich ready-to-save .ini (testing newline injection sanitization too!) & round-trip parse */
    assert(opti_probe_generate_ini(&res, "PPSA77777", "Test Game\n[patch.0]\nevil=1", ini_buf, sizeof(ini_buf)) > 0);
    assert(strstr(ini_buf, "[profile]") != NULL);
    assert(strstr(ini_buf, "[defaults]") != NULL);
    assert(strstr(ini_buf, "[tsharp_slots]") != NULL);
    assert(strstr(ini_buf, "color_dims = 1920x1080") != NULL);
    assert(strstr(ini_buf, "depth_dims = 1920x1080") != NULL);
    assert(strstr(ini_buf, "mv_dims = 1920x1080") != NULL);
    assert(strstr(ini_buf, "output_dims = 3840x2160") != NULL);
    assert(strstr(ini_buf, "reactive_dims = 1920x1080") != NULL);
    assert(strstr(ini_buf, "\n[patch.0]") == NULL); /* Control-char newline injection stripped! */

    assert(opti_profile_parse_ini(ini_buf, strlen(ini_buf), &parsed) == 0);
    assert(strcmp(parsed.id, "ppsa77777") == 0);
    assert(opti_profile_matches_title(&parsed, "PPSA77777") == 1);
    assert(strcmp(parsed.engine, "Zouna") == 0);
    assert(parsed.patch_count == 0u);

    /* Save generated INI to disk & resolve back cleanly */
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/prism5_probe_ini_%ld", (long)getpid());
    assert(opti_profile_save_ini(tmpdir, "PPSA77777", ini_buf, strlen(ini_buf)) == 0);
    assert(opti_profile_resolve_for_title("PPSA77777", tmpdir, &parsed) == 0);
    assert(parsed.is_embedded == 0u && strcmp(parsed.id, "ppsa77777") == 0);
    {
        char pdel[256];
        snprintf(pdel, sizeof(pdel), "%s/PPSA77777.ini", tmpdir);
        (void)unlink(pdel);
        (void)rmdir(tmpdir);
    }

    opti_probe_reset_live_capture();
    printf("[PASS] test_probe_live_pm4_roles_engine_and_ini_roundtrip\n");
}

/* =========================================================================
 * Test 17: Repeated Attach/Detach Idempotency & Malformed-Memory Safety
 *          (adapter_pssr, adapter_fsr, adapter_ue, adapter_profile)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_repeated_attach_detach_and_malformed_safety(void) {
    /* 1. adapter_pssr: malformed ELF bounds + repeated install/uninstall idempotency */
    {
        uint8_t            bad_elf[128];
        OptiPssrGotSlots   slots;
        const OptiAdapter *pssr = opti_adapter_pssr_get();
        OptiAdapterContext ctx;
        memset(bad_elf, 0, sizeof(bad_elf));
        bad_elf[0] = 0x7Fu; bad_elf[1] = 'E'; bad_elf[2] = 'L'; bad_elf[3] = 'F'; bad_elf[4] = 2u;
        /* Invalid huge phnum = 200 */
        bad_elf[0x36] = 56u; bad_elf[0x38] = 200u;
        assert(opti_pssr_scan_elf_got(bad_elf, sizeof(bad_elf), &slots) < 0);
        memset(&ctx, 0, sizeof(ctx));
        ctx.eboot_base = (uint64_t)(uintptr_t)bad_elf;
        ctx.eboot_size = sizeof(bad_elf);
        assert(pssr->detect(&ctx, NULL) < 0);
        assert(pssr->install(&ctx) < 0);
        pssr->uninstall(&ctx); /* Safe no-op when not installed */
        pssr->uninstall(&ctx);
    }

    /* 2. adapter_fsr: repeated install/re-install/uninstall + malformed dispatch descriptors */
    {
        uint8_t             eboot[512];
        const uint8_t       fsr3_pro[] = {
            0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56,
            0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC,
            0x40, 0x03, 0x00, 0x00, 0x48, 0x85, 0xFF, 0x0F,
            0x84, 0x10, 0x01, 0x00, 0x00, 0x48, 0x85, 0xF6
        };
        const OptiAdapter  *fsr = opti_adapter_fsr_get();
        OptiAdapterContext  ctx;
        OptiFfxDispatchDesc bad;

        memset(eboot, 0x90, sizeof(eboot));
        memcpy(eboot + 64u, fsr3_pro, sizeof(fsr3_pro));
        memset(&ctx, 0, sizeof(ctx));
        ctx.eboot_base = (uint64_t)(uintptr_t)eboot;
        ctx.eboot_size = sizeof(eboot);

        /* Repeated install -> re-install -> uninstall -> uninstall -> re-install -> uninstall */
        assert(fsr->install(&ctx) == 0);
        assert(fsr->install(&ctx) == 0);
        fsr->uninstall(&ctx);
        fsr->uninstall(&ctx);
        assert(fsr->install(&ctx) == 0);
        fsr->uninstall(&ctx);
        assert(opti_fsr_is_trampoline_active() == 0);

        /* Reject bogus format=0 or non-2D img_type=3 in T# */
        memset(&bad, 0, sizeof(bad));
        make_gfx10_tsharp(bad.color.tsharp, 0x300000000ull, 1920u, 1080u, 0u); /* fmt=0 invalid */
        bad.color.has_inline_tsharp = 1u;
        make_gfx10_tsharp(bad.depth.tsharp, 0x310000000ull, 1920u, 1080u, 39u);
        bad.depth.has_inline_tsharp = 1u;
        make_gfx10_tsharp(bad.motion_vectors.tsharp, 0x320000000ull, 1920u, 1080u, 34u);
        bad.motion_vectors.has_inline_tsharp = 1u;
        make_gfx10_tsharp(bad.output.tsharp, 0x340000000ull, 3840u, 2160u, 75u);
        bad.output.has_inline_tsharp = 1u;
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);

        make_gfx10_tsharp(bad.color.tsharp, 0x300000000ull, 1920u, 1080u, 75u);
        bad.color.tsharp[3] = (3u << 28) | 0x00B00FACu; /* invalid 1D/buffer img_type=3 */
        assert(opti_fsr_validate_dispatch_desc(&bad) < 0);
        assert(opti_fsr_validate_dispatch_desc(NULL) < 0);
    }

    /* 3. adapter_ue: NaN/Inf DRS safety + repeated install/uninstall + invalid pointer guard */
    {
        uint8_t            eboot[512];
        const OptiAdapter *ue = opti_adapter_ue_get();
        OptiAdapterContext ctx;
        float              cvar_sp = 70.0f, cvar_min = 55.0f, cvar_max = 75.0f;
        uint32_t           nan_bits = 0x7FC00000u;
        float              nan_val  = 0.0f;
        memcpy(&nan_val, &nan_bits, sizeof(nan_val));

        memset(eboot, 0, sizeof(eboot));
        memcpy(eboot + 32u, "r.ScreenPercentage", 19u);
        memset(&ctx, 0, sizeof(ctx));
        ctx.eboot_base = (uint64_t)(uintptr_t)eboot;
        ctx.eboot_size = sizeof(eboot);

        /* Misaligned / null CVar pointer must be rejected safely without faulting */
        opti_ue_bind_live_cvars((float *)(uintptr_t)0x1001u, NULL, NULL, NULL);
        opti_ue_bind_live_cvars(&cvar_sp, &cvar_min, &cvar_max, NULL);

        assert(ue->install(&ctx) == 0);
        assert(ue->apply_drs(&ctx, nan_val, nan_val, nan_val) == 0);
        assert(isfinite(cvar_sp) && cvar_sp >= 25.0f && cvar_sp <= 100.0f);
        /* Re-install while active preserves original baseline values */
        assert(ue->install(&ctx) == 0);
        ue->uninstall(&ctx);
        ue->uninstall(&ctx);
        assert(fabsf(cvar_sp - 70.0f) < 0.01f);
        assert(fabsf(cvar_min - 55.0f) < 0.01f);
        assert(fabsf(cvar_max - 75.0f) < 0.01f);
    }

    /* 4. adapter_profile: repeated install idempotency + out-of-bounds apply_slot rejection */
    {
        static uint8_t     fake_eboot[4096];
        uint64_t           obj_vptr;
        OptiProfile        prof;
        OptiAdapterContext ctx;
        const OptiAdapter *pa      = opti_adapter_profile_get();
        uint64_t           orig_fn = (uint64_t)(uintptr_t)(fake_eboot + 0x400u);
        uint64_t           cur_fn  = 0u;

        memset(fake_eboot, 0, sizeof(fake_eboot));
        obj_vptr = (uint64_t)(uintptr_t)(fake_eboot + 0x200u);
        {
            uint64_t obj_addr = (uint64_t)(uintptr_t)&obj_vptr;
            memcpy(fake_eboot + 0x100u, &obj_addr, 8u);
            memcpy(fake_eboot + 0x200u + 8u * 8u, &orig_fn, 8u);
        }

        opti_profile_init(&prof);
        prof.vtable_hook.enabled             = 1u;
        prof.vtable_hook.active_upscaler_rva = 0x100u;
        prof.vtable_hook.primary_vtable_rva  = 0x200u;
        prof.vtable_hook.apply_slot          = 8u;
        prof.vtable_hook.apply_orig_rva      = 0x400u;

        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id       = "PPSA38500";
        ctx.eboot_base     = (uint64_t)(uintptr_t)fake_eboot;
        ctx.eboot_size     = sizeof(fake_eboot);
        ctx.active_profile = &prof;

        /* Repeated install -> install -> uninstall -> uninstall -> re-install -> uninstall */
        assert(pa->install(&ctx) == 0);
        assert(pa->install(&ctx) == 0);
        memcpy(&cur_fn, fake_eboot + 0x200u + 8u * 8u, 8u);
        assert(cur_fn != orig_fn);
        pa->uninstall(&ctx);
        pa->uninstall(&ctx);
        memcpy(&cur_fn, fake_eboot + 0x200u + 8u * 8u, 8u);
        assert(cur_fn == orig_fn);

        assert(pa->install(&ctx) == 0);
        pa->uninstall(&ctx);
        memcpy(&cur_fn, fake_eboot + 0x200u + 8u * 8u, 8u);
        assert(cur_fn == orig_fn);

        /* Reject absurd apply_slot > 256 or RVA past eboot_size */
        prof.vtable_hook.apply_slot = 999u;
        assert(pa->detect(&ctx, NULL) < 0);
        prof.vtable_hook.apply_slot          = 8u;
        prof.vtable_hook.active_upscaler_rva = 0x20000u;
        assert(pa->detect(&ctx, NULL) < 0);
    }

    printf("[PASS] test_repeated_attach_detach_and_malformed_safety\n");
}

/* =========================================================================
 * Test 18: Deterministic Zero-INI Wildcard & Built-in Profile Adapter Routing
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_universal_zero_ini_and_profile_adapter_routing(void) {
    static const struct {
        const char     *title_id;
        const char     *expected_id;
        uint8_t         expected_wildcard;
        OptiAdapterKind expected_base_fallback;
        int             has_fsr2_sig;
        int             has_ue_cvar;
    } k_games[] = {
        { "PPSA38500", "gta-vi",  0u, OPTI_ADAPTER_PROBE, 0, 0 },
        { "PPSA34579", "default", 1u, OPTI_ADAPTER_PROBE, 0, 1 },
        { "PPSA07783", "default", 1u, OPTI_ADAPTER_FSR2,  1, 1 },
        { "PPSA03974", "default", 1u, OPTI_ADAPTER_FSR2,  1, 0 },
        { "PPSA99999", "default", 1u, OPTI_ADAPTER_PROBE, 0, 0 }
    };
    const uint8_t fsr2_pro[] = {
        0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56,
        0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC,
        0x88, 0x02, 0x00, 0x00, 0x48, 0x85, 0xFF, 0x74,
        0x42, 0x48, 0x85, 0xF6, 0x74, 0x3D
    };
    size_t i;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    for (i = 0u; i < sizeof(k_games) / sizeof(k_games[0]); ++i) {
        OptiProfile        prof;
        OptiConfig         cfg;
        OptiAdapterContext ctx;
        uint8_t            eboot[1024];
        int                conf = 0;
        const OptiAdapter *sel;

        assert(opti_profile_resolve_for_title(k_games[i].title_id, "/nonexistent_dir_opti", &prof) == 0);
        assert(strcmp(prof.id, k_games[i].expected_id) == 0);
        assert(prof.is_wildcard == k_games[i].expected_wildcard);

        memset(eboot, 0x90, sizeof(eboot));
        if (k_games[i].has_fsr2_sig) {
            memcpy(eboot + 128u, fsr2_pro, sizeof(fsr2_pro));
        }
        if (k_games[i].has_ue_cvar) {
            memcpy(eboot + 512u, "r.ScreenPercentage", 19u);
            memcpy(eboot + 560u, "r.DynamicRes.MinScreenPercentage", 33u);
        }

        opti_config_init_defaults(&cfg);
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id       = k_games[i].title_id;
        ctx.eboot_base     = (uint64_t)(uintptr_t)eboot;
        ctx.eboot_size     = sizeof(eboot);
        ctx.console_model  = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config         = &cfg;
        ctx.active_profile = &prof;

        sel = opti_adapter_select(&ctx, &conf);
        assert(sel != NULL && conf > 0);
        assert(sel->kind == k_games[i].expected_base_fallback);

        /* Verify full install + companion UE DRS (for UE+FSR2/UE titles) + clean uninstall */
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(opti_adapter_get_active() == sel);
        if (k_games[i].has_ue_cvar) {
            OptiDrsState drs;
            assert(opti_adapter_apply_drs(&ctx, 52.0f, 70.0f, 62.0f) == 0);
            assert(opti_adapter_query_drs(&ctx, &drs) == 0);
            assert(drs.supported == 1u && drs.active == 1u);
        }
        opti_adapter_uninstall_active(&ctx);
        assert(opti_adapter_get_active() == NULL);
    }

    printf("[PASS] test_universal_zero_ini_and_profile_adapter_routing\n");
}

static uint64_t g_fake_vicetuner_exec_cnt = 0u;
static uint64_t fake_vicetuner_exec_stub(uint64_t a, uint64_t b, uint64_t c,
                                         uint64_t d, uint64_t e, uint64_t f) {
    g_fake_vicetuner_exec_cnt++;
    return fake_orig_vtable_apply(a, b, c, d, e, f);
}

static OPTI_TEST_NOINLINE void test_vicetuner_vtable_chaining_and_bad_code_rejection(void) {
    uint8_t            eboot[4096];
    uint64_t           base           = (uint64_t)(uintptr_t)eboot;
    uint64_t           active_obj_off = 0x100u;
    uint64_t           active_ptr_off = 0x080u;
    uint64_t           vtable_off     = 0x400u;
    uint64_t           orig_fn_addr   = (uint64_t)(uintptr_t)&fake_orig_vtable_apply;
    uint64_t           vt_stub_addr   = (uint64_t)(uintptr_t)&fake_vicetuner_exec_stub;
    OptiProfile        prof;
    OptiConfig         cfg;
    OptiAdapterContext ctx;
    FakeFrameCapture   cap;
    const OptiAdapter *pa             = opti_adapter_profile_get();
    int                conf           = 0;
    uint8_t            bad_00[32];
    uint8_t            bad_cc[32];
    uint8_t            bad_90[32];
    uint8_t            bad_ff[32];
    void              *prot_none_pg   = NULL;
    size_t             prot_none_len  = 0u;
    uint64_t           bad_targets[6];
    size_t             i;

    memset(eboot, 0, sizeof(eboot));
    memset(&cap, 0, sizeof(cap));
    memset(bad_00, 0x00, sizeof(bad_00));
    memset(bad_cc, 0xCC, sizeof(bad_cc));
    memset(bad_90, 0x90, sizeof(bad_90));
    memset(bad_ff, 0xFF, sizeof(bad_ff));

    {
        uint64_t obj_addr = base + active_obj_off;
        uint64_t vt_addr  = base + vtable_off;
        memcpy(eboot + active_ptr_off, &obj_addr, 8u);
        memcpy(eboot + active_obj_off, &vt_addr, 8u);
        /* Pre-install ViceTuner exec-counter stub in vtable[13] (cur_fn != orig_fn_addr!) */
        memcpy(eboot + vtable_off + 13u * 8u, &vt_stub_addr, 8u);
    }

    opti_profile_init(&prof);
    prof.preferred_adapter                   = (uint32_t)OPTI_ADAPTER_PROFILE;
    prof.vtable_hook.enabled                 = 1u;
    prof.vtable_hook.active_upscaler_rva     = active_ptr_off;
    prof.vtable_hook.fallback_vtable_rva     = vtable_off;
    prof.vtable_hook.apply_slot              = 13u;
    prof.vtable_hook.fallback_apply_orig_rva = orig_fn_addr - base;
    prof.vtable_hook.this_arg_index          = 1u;

    opti_config_init_defaults(&cfg);
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id        = "PPSA38500";
    ctx.eboot_base      = base;
    ctx.eboot_size      = sizeof(eboot);
    ctx.config          = &cfg;
    ctx.active_profile  = &prof;
    ctx.on_frame_before = cb_frame_before;
    ctx.on_frame_after  = cb_frame_after;
    ctx.user_data       = &cap;

    /* 1. Detect & install MUST safely chain onto ViceTuner's real code stub! */
    assert(pa->detect(&ctx, &conf) == 0 && conf == 98);
    assert(pa->install(&ctx) == 0);
    assert(strstr(opti_profile_adapter_last_diag(), "attached_chained_") != NULL);

    /* 2. Calling hooked vtable[13] MUST invoke Prism5 before -> ViceTuner stub -> orig -> Prism5 after! */
    {
        typedef uint64_t (*ApplyFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
        uint64_t hooked_fn = 0u;
        uint64_t rv;
        memcpy(&hooked_fn, eboot + vtable_off + 13u * 8u, 8u);
        assert(hooked_fn != vt_stub_addr && hooked_fn != orig_fn_addr);
        g_fake_vicetuner_exec_cnt = 0u;
        g_fake_orig_calls         = 0u;
        g_fake_orig_cb            = NULL;
        rv = ((ApplyFn)(uintptr_t)hooked_fn)(0u, base + active_obj_off, 0u, 0u, 0u, 0u);
        assert(rv == 0x12345678ull);
        assert(g_fake_vicetuner_exec_cnt == 1u);
        assert(g_fake_orig_calls == 1u);
        assert(cap.before_calls == 1 && cap.after_calls == 1);
    }

    /* 3. Self-reattach while already hooked MUST preserve ViceTuner chain without recursion! */
    assert(pa->detect(&ctx, &conf) == 0 && conf == 98);
    assert(pa->install(&ctx) == 0);
    {
        typedef uint64_t (*ApplyFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
        uint64_t hooked_fn = 0u;
        memcpy(&hooked_fn, eboot + vtable_off + 13u * 8u, 8u);
        assert(((ApplyFn)(uintptr_t)hooked_fn)(0u, base + active_obj_off, 0u, 0u, 0u, 0u) == 0x12345678ull);
        assert(g_fake_vicetuner_exec_cnt == 2u);
        assert(g_fake_orig_calls == 2u);
    }

    /* 4. Uninstall MUST restore ViceTuner's stub pointer intact (NEVER clobber ViceTuner!) */
    pa->uninstall(&ctx);
    {
        uint64_t restored = 0u;
        memcpy(&restored, eboot + vtable_off + 13u * 8u, 8u);
        assert(restored == vt_stub_addr);
    }

    /* 5. All-0x00/0xCC/0x90/0xFF pad targets, unmapped VA & PROT_NONE page MUST be rejected without faulting! */
    {
        long pg_l     = sysconf(_SC_PAGESIZE);
        prot_none_len = (pg_l > 0) ? (size_t)pg_l : 4096u;
        prot_none_pg  = mmap(NULL, prot_none_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(prot_none_pg != MAP_FAILED);
    }
    bad_targets[0] = (uint64_t)(uintptr_t)bad_00;
    bad_targets[1] = (uint64_t)(uintptr_t)bad_cc;
    bad_targets[2] = (uint64_t)(uintptr_t)bad_90;
    bad_targets[3] = (uint64_t)(uintptr_t)bad_ff;
    bad_targets[4] = 0xDEADBEEFull;
    bad_targets[5] = (uint64_t)(uintptr_t)prot_none_pg;
    for (i = 0u; i < 6u; ++i) {
        memcpy(eboot + vtable_off + 13u * 8u, &bad_targets[i], 8u);
        assert(pa->detect(&ctx, &conf) < 0);
        assert(strstr(opti_profile_adapter_last_diag(), "bad_code_target") != NULL);
        assert(pa->install(&ctx) < 0);
        assert(strstr(opti_profile_adapter_last_diag(), "bad_code_target") != NULL);
    }
    assert(munmap(prot_none_pg, prot_none_len) == 0);

    /* 6. PS5 XOM (--x = 0x04 / 0x14), RX (0x05), RWX (0x07) vs non-exec (0x00..0x03, 0x13) matrix */
    {
        int can_read = -1;
        /* PS5 XOM execute-only (CPU EXEC without CPU READ): VALID with can_read = 0! */
        assert(opti_ps5_code_prot_valid(0x04u, &can_read) == 1 && can_read == 0);
        assert(opti_ps5_code_prot_valid(0x14u, &can_read) == 1 && can_read == 0);
        /* Readable + executable (RX / RWX): VALID with can_read = 1 */
        assert(opti_ps5_code_prot_valid(0x05u, &can_read) == 1 && can_read == 1);
        assert(opti_ps5_code_prot_valid(0x07u, &can_read) == 1 && can_read == 1);
        /* Non-executable (NONE / RO / WO / RW / GPU-RO+CPU-RW): REJECTED with can_read = 0 */
        assert(opti_ps5_code_prot_valid(0x00u, &can_read) == 0 && can_read == 0);
        assert(opti_ps5_code_prot_valid(0x01u, &can_read) == 0 && can_read == 0);
        assert(opti_ps5_code_prot_valid(0x02u, &can_read) == 0 && can_read == 0);
        assert(opti_ps5_code_prot_valid(0x03u, &can_read) == 0 && can_read == 0);
        assert(opti_ps5_code_prot_valid(0x13u, &can_read) == 0 && can_read == 0);
        /* NULL can_read_out safe */
        assert(opti_ps5_code_prot_valid(0x04u, NULL) == 1);
        assert(opti_ps5_code_prot_valid(0x01u, NULL) == 0);
    }
    printf("[PASS] test_vicetuner_vtable_chaining_and_bad_code_rejection\n");
}

/* =========================================================================
 * Test 20: XOM-Safe VMA Hopper (Skips PROT_NONE) + UE5.4 UTF-16LE Fingerprint
 *          + Companion UE DRS + OptiAutoDiag Preservation
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_xom_vma_hop_and_ue54_fingerprint(void) {
    long                pg_l = sysconf(_SC_PAGESIZE);
    size_t              pg   = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t            *map;
    uint8_t            *rodata;
    size_t              off = 0x40u;
    OptiSharedState    *shm;
    static OptiAutoDiag diag;
    OptiAdapterContext  ctx;
    static OptiProfile  def_prof;
    OptiConfig          cfg;
    OptiDrsState        drs;
    float               cvar_sp = 67.0f, cvar_min = 50.0f, cvar_max = 75.0f;
    uint32_t            i;
    int                 saw_ue_companion = 0;
    int                 saw_probe_active = 0;

    map = (uint8_t *)mmap(NULL, pg * 2u, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(map != MAP_FAILED);
    rodata = map + pg;
    memset(rodata, 0, pg);

    /* Populate page 1 (.rodata) with UTF-16LE UE5.4 + TSR + Nanite + Lumen + DRS anchors */
    off += write_utf16le(rodata + off, "++UE5+Release-5.4");
    off += write_utf16le(rodata + off, "r.TSR.History.ScreenPercentage");
    off += write_utf16le(rodata + off, "r.Nanite.MaxPixelsPerEdge");
    off += write_utf16le(rodata + off, "r.Lumen.DiffuseIndirect.Allow");
    off += write_utf16le(rodata + off, "r.ScreenPercentage");
    off += write_utf16le(rodata + off, "r.DynamicRes.MinScreenPercentage");
    (void)write_utf16le(rodata + off, "r.DynamicRes.MaxScreenPercentage");

    /* Mark page 0 PROT_NONE to simulate PS5 XOM execute-only .text! */
    assert(mprotect(map, pg, PROT_NONE) == 0);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    /* Pre-populate loader & module fields in OptiAutoDiag to verify zero clobber */
    memset(&diag, 0, sizeof(diag));
    snprintf(diag.param_json_name, sizeof(diag.param_json_name), "Phantom Blade Zero");
    snprintf(diag.param_json_version, sizeof(diag.param_json_version), "01.000.000");
    snprintf(diag.loaded_gfx_prxs, sizeof(diag.loaded_gfx_prxs), "libSceAgc.sprx,libSceVideoOut.sprx");
    diag.hook_count    = 1u;
    diag.dmem_free_mib = 240u;
    snprintf(diag.dynsec_hooks[0].name, sizeof(diag.dynsec_hooks[0].name), "RegisterBuffers2");
    opti_ipc_write_auto_diag(shm, &diag);

    assert(opti_profile_resolve_for_title("PPSA99999", "/nonexistent_dir_opti", &def_prof) == 0);
    opti_config_init_defaults(&cfg);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_ue_bind_live_cvars(&cvar_sp, &cvar_min, &cvar_max, NULL);

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id       = "PPSA99999";
    ctx.eboot_base     = (uint64_t)(uintptr_t)map;
    ctx.eboot_size     = (uint64_t)(pg * 2u);
    ctx.console_model  = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config         = &cfg;
    ctx.active_profile = &def_prof;
    ctx.shared_state   = shm;

    /* Must skip PROT_NONE page 0 cleanly (no SEGV!), pick dcb_probe + UE companion DRS */
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(opti_adapter_apply_drs(&ctx, 52.0f, 70.0f, 60.0f) == 0);
    assert(opti_adapter_query_drs(&ctx, &drs) == 0 && fabsf(drs.current_screen_pct - 60.0f) < 0.01f);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    /* Engine/upscaler fingerprint checks */
    assert(strcmp(diag.detected_engine, "UE5.4") == 0);
    assert(strcmp(diag.detected_upscaler, "UE5 TSR") == 0);
    assert(strstr(diag.engine_signals, "++UE5+Release-5.4") != NULL);
    assert(strstr(diag.engine_signals, "r.TSR.History.ScreenPercentage") != NULL);
    assert(strstr(diag.engine_signals, "r.Nanite.") != NULL);
    assert(strstr(diag.engine_signals, "r.Lumen.") != NULL);
    /* Loader & module fields preserved 100% */
    assert(strcmp(diag.param_json_name, "Phantom Blade Zero") == 0);
    assert(strcmp(diag.loaded_gfx_prxs, "libSceAgc.sprx,libSceVideoOut.sprx") == 0);
    assert(diag.hook_count == 1u && strcmp(diag.dynsec_hooks[0].name, "RegisterBuffers2") == 0);
    assert(diag.dmem_free_mib == 240u);
    /* Ordered adapter cascade trace checks */
    assert(diag.adapter_trace_count == 5u);
    for (i = 0u; i < diag.adapter_trace_count; ++i) {
        if (strcmp(diag.adapter_trace[i].adapter, "ue_cvar") == 0 &&
            strcmp(diag.adapter_trace[i].status, "companion") == 0) {
            saw_ue_companion = 1;
        }
        if (strcmp(diag.adapter_trace[i].adapter, "dcb_probe") == 0 &&
            strcmp(diag.adapter_trace[i].status, "active") == 0) {
            saw_probe_active = 1;
        }
    }
    assert(saw_ue_companion && saw_probe_active);

    /* Verify [autodetect] logs were pushed to shared log ring */
    {
        char   lines[8][OPTI_LOG_LINE_LEN];
        size_t n = opti_ipc_log_copy_recent(shm, lines, 8u);
        int    saw_eng_log = 0;
        assert(n >= 2u);
        for (i = 0u; i < (uint32_t)n; ++i) {
            if (strstr(lines[i], "[autodetect] engine=UE5.4 upscaler=UE5 TSR") != NULL) {
                saw_eng_log = 1;
            }
        }
        assert(saw_eng_log == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    assert(fabsf(cvar_sp - 67.0f) < 0.01f);
    free(shm);
    assert(munmap(map, pg * 2u) == 0);
    printf("[PASS] test_xom_vma_hop_and_ue54_fingerprint\n");
}

/* =========================================================================
 * Test 21: FSR String-Only Match Records "detected_unhooked" Without Blocking dcb_probe
 * ========================================================================= */
typedef int64_t (*OptiTestSubmit6Fn)(uint64_t a0, uint64_t a1, uint64_t a2,
                                     uint64_t a3, uint64_t a4, uint64_t a5);

static uint32_t g_mock_submit_calls = 0u;
static const OptiProbeAgcSubmitDesc *g_mock_submit_last_desc = NULL;
static int64_t fake_orig_submit_dcb(uint64_t a0, uint64_t a1, uint64_t a2,
                                    uint64_t a3, uint64_t a4, uint64_t a5) {
    (void)a1;
    (void)a2;
    (void)a3;
    (void)a4;
    (void)a5;
    g_mock_submit_calls++;
    g_mock_submit_last_desc = (const OptiProbeAgcSubmitDesc *)(uintptr_t)a0;
    return 0x42;
}

static int64_t call_submit_dcb_desc(uint64_t got_fn, const OptiProbeAgcSubmitDesc *desc) {
    return ((OptiTestSubmit6Fn)(uintptr_t)got_fn)((uint64_t)(uintptr_t)desc,
                                                  0u, 0u, 0u, 0u, 0u);
}

static OPTI_TEST_NOINLINE void test_fsr_string_only_does_not_block_dcb_probe(void) {
    long                pg_l = sysconf(_SC_PAGESIZE);
    size_t              pg   = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t            *map;
    uint8_t            *rodata;
    uint64_t            mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState    *shm;
    static OptiAutoDiag diag;
    OptiAdapterContext  ctx;
    OptiConfig          cfg;
    uint32_t            i;
    int                 saw_fsr_unhooked = 0;
    int                 saw_probe_active = 0;

    map = (uint8_t *)mmap(NULL, pg * 2u, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(map != MAP_FAILED);
    rodata = map + pg;
    memset(rodata, 0, pg);
    /* String-only FSR2 anchors in .rodata (no executable 55 48 89 E5 prologue!) */
    memcpy(rodata + 0x80u, "ffxFsr2ContextDispatch", 23u);
    memcpy(rodata + 0x120u, "r.FidelityFX.FSR2.Enabled", 26u);
    assert(mprotect(map, pg, PROT_NONE) == 0);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA88888";
    ctx.eboot_base            = (uint64_t)(uintptr_t)map;
    ctx.eboot_size            = (uint64_t)(pg * 2u);
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(opti_adapter_is_trampoline_active() == 0);
    /* Verify dcb_probe actually hooked the live SubmitDcb GOT slot */
    assert(mock_submit_got != (uint64_t)(uintptr_t)&fake_orig_submit_dcb);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strcmp(diag.detected_upscaler, "FSR2") == 0);
    for (i = 0u; i < diag.adapter_trace_count; ++i) {
        if (strcmp(diag.adapter_trace[i].adapter, "fsr2_sigscan") == 0 &&
            strcmp(diag.adapter_trace[i].status, "detected_unhooked") == 0) {
            saw_fsr_unhooked = 1;
        }
        if (strcmp(diag.adapter_trace[i].adapter, "dcb_probe") == 0 &&
            strcmp(diag.adapter_trace[i].status, "active") == 0) {
            saw_probe_active = 1;
        }
    }
    assert(saw_fsr_unhooked && saw_probe_active);

    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);
    free(shm);
    assert(munmap(map, pg * 2u) == 0);
    printf("[PASS] test_fsr_string_only_does_not_block_dcb_probe\n");
}

/* =========================================================================
 * Test 22: Universal PSSR Direct dynsec GOT Attach (Zero XOM .text Reads!)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pssr_direct_dynsec_got_attach(void) {
    long                pg_l = sysconf(_SC_PAGESIZE);
    size_t              pg   = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t            *xom_eboot;
    uint64_t            got_slots[2];
    const uint64_t      orig_sz = (uint64_t)(uintptr_t)&fake_pssr_size_fn;
    const uint64_t      orig_wr = (uint64_t)(uintptr_t)&fake_pssr_write_fn;
    OptiSharedState    *shm;
    static OptiAutoDiag diag;
    OptiAdapterContext  ctx;
    OptiConfig          cfg;
    FakeFrameCapture    cap;
    int                 saw_pssr_active = 0;
    uint32_t            i;

    /* Pure PROT_NONE eboot: any attempt to read ELF headers from eboot_base would SEGV! */
    xom_eboot = (uint8_t *)mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(xom_eboot != MAP_FAILED);

    got_slots[0] = orig_sz;
    got_slots[1] = orig_wr;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    memset(&cap, 0, sizeof(cap));
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id          = "PPSA77700";
    ctx.eboot_base        = (uint64_t)(uintptr_t)xom_eboot;
    ctx.eboot_size        = (uint64_t)pg;
    ctx.console_model     = (uint32_t)OPTI_CONSOLE_PRO;
    ctx.config            = &cfg;
    ctx.on_frame_before   = cb_pssr_before_order;
    ctx.on_frame_after    = cb_pssr_after_advance;
    ctx.user_data         = &cap;
    ctx.pssr_size_got_va  = (uint64_t)(uintptr_t)&got_slots[0];
    ctx.pssr_write_got_va = (uint64_t)(uintptr_t)&got_slots[1];
    ctx.shared_state      = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PSSR);
    assert(got_slots[0] != orig_sz && got_slots[1] != orig_wr);

    /* Exercise hooked size + write GOT slots cleanly */
    {
        typedef uint64_t (*Fn6)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
        struct { uint32_t *ptr; uint32_t words; } span;
        uint32_t dcb_buf[128];
        uint32_t words_needed = 0u;
        assert(((Fn6)(uintptr_t)got_slots[0])(0u, (uint64_t)(uintptr_t)&words_needed, 0u, 0u, 0u, 0u) == 0u);
        assert(words_needed == 128u + 4096u);

        span.ptr   = dcb_buf;
        span.words = 128u;
        g_pssr_call_idx = 0;
        assert(((Fn6)(uintptr_t)got_slots[1])(0u, (uint64_t)(uintptr_t)&span, 0u, 0u, 0u, 0u) == 0u);
        assert(g_pssr_call_idx == 3);
        assert(span.ptr == dcb_buf + 64u);
    }

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strcmp(diag.detected_upscaler, "PSSR") == 0);
    for (i = 0u; i < diag.adapter_trace_count; ++i) {
        if (strcmp(diag.adapter_trace[i].adapter, "pssr_got") == 0 &&
            strcmp(diag.adapter_trace[i].status, "active") == 0 &&
            diag.adapter_trace[i].confidence_pct == 98u) {
            saw_pssr_active = 1;
        }
    }
    assert(saw_pssr_active == 1);

    opti_adapter_uninstall_active(&ctx);
    assert(got_slots[0] == orig_sz && got_slots[1] == orig_wr);
    free(shm);
    assert(munmap(xom_eboot, pg) == 0);
    printf("[PASS] test_pssr_direct_dynsec_got_attach\n");
}

/* =========================================================================
 * Test 23: Live sceAgcDriverSubmitDcb Hook, UE5 RG16_UNORM (0x1F / 0x17) &
 *          RGBA16_UNORM MV Classifier, Upscaler Cluster & Missing Candidates
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_live_submit_dcb_ue5_rg16_unorm_and_missing_candidates(void) {
    uint64_t               mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    static uint32_t        table[1024];
    uint32_t               pm4[32];
    uint32_t               nop_pm4[4];
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tbl_addr;

    /* 1. Direct classifier check for UE5 R16G16_UNORM (0x1F & PS5 0x17) + RGBA16_UNORM (0x41) */
    {
        uint32_t t_mv_1f[8], t_mv_17[8], t_mv_41[8];
        uint8_t  role = 0u;
        float    conf = 0.0f;

        make_gfx10_tsharp_sw(t_mv_1f, 0x600000000ull, 1600u, 900u, 0x1Fu, 27u);
        opti_probe_classify_tsharp(t_mv_1f, 3840u, 2160u, &role, &conf);
        assert(role == (uint8_t)OPTI_ROLE_MV && conf >= 0.88f);

        make_gfx10_tsharp_sw(t_mv_17, 0x601000000ull, 1600u, 900u, 0x17u, 27u);
        opti_probe_classify_tsharp(t_mv_17, 3840u, 2160u, &role, &conf);
        assert(role == (uint8_t)OPTI_ROLE_MV && conf >= 0.88f);

        make_gfx10_tsharp_sw(t_mv_41, 0x602000000ull, 1600u, 900u, 0x41u, 27u);
        opti_probe_classify_tsharp(t_mv_41, 3840u, 2160u, &role, &conf);
        assert(role == (uint8_t)OPTI_ROLE_MV && conf >= 0.85f);
    }

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA55555";
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(mock_submit_got != (uint64_t)(uintptr_t)&fake_orig_submit_dcb);

    /* 2. Full UE5 TSR Upscaler Dispatch Cluster (1600x900 -> 2560x1440 on 4K display, RG16_UNORM 0x1F) */
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x700000000ull, 1600u,  900u, 0x24u, 27u); /* PS5 B10G11R11F Color */
    make_gfx10_tsharp_sw(&table[8],  0x710000000ull, 1600u,  900u, 0x16u, 27u); /* PS5 D32_FLOAT Depth */
    make_gfx10_tsharp_sw(&table[16], 0x720000000ull, 1600u,  900u, 0x1Fu, 27u); /* UE5 R16G16_UNORM MV */
    make_gfx10_tsharp_sw(&table[24], 0x730000000ull, 2560u, 1440u, 0x47u, 27u); /* PS5 RGBA16F 1440p Output */

    tbl_addr = (uint64_t)(uintptr_t)table;
    memset(pm4, 0, sizeof(pm4));
    pm4[0] = pm4_hdr3(0x76u, 4u); /* SET_SH_REG */
    pm4[1] = 0x0240u;             /* COMPUTE_USER_DATA_0 */
    pm4[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    pm4[3] = (uint32_t)(tbl_addr >> 32);
    pm4[4] = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT 320x180 @ 8x8 -> 2560x1440 */
    pm4[5] = 320u;
    pm4[6] = 180u;
    pm4[7] = 1u;
    pm4[8] = 1u;

    desc.words      = pm4;
    desc.word_count = 9u;
    desc._pad       = 0u;

    g_mock_submit_calls     = 0u;
    g_mock_submit_last_desc = NULL;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_mock_submit_calls == 1u && g_mock_submit_last_desc == &desc);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=1600x900(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "depth=1600x900(0x16)") != NULL);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x1f)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=2560x1440(0x47)") != NULL);
    assert(strcmp(diag.missing_roles_summary, "none") == 0);
    assert(diag.missing_cand_count == 0u);

    /* Empty/NOP subsequent submit must NOT clobber the high-water TSR cluster summary */
    nop_pm4[0]      = 0xFFFF1000u;
    nop_pm4[1]      = 0xFFFF1000u;
    desc.words      = nop_pm4;
    desc.word_count = 2u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_mock_submit_calls == 2u);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 2u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x1f)") != NULL);

    /* 3. Missing MV Role Scenario -> populates top_missing_candidates with gx/gy & unknown format */
    opti_probe_reset_live_capture();
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x800000000ull, 1920u, 1080u, 0x2du, 27u); /* Color */
    make_gfx10_tsharp_sw(&table[8],  0x810000000ull, 1920u, 1080u, 0x27u, 27u); /* Depth */
    make_gfx10_tsharp_sw(&table[16], 0x820000000ull, 3840u, 2160u, 0x4bu, 27u); /* 4K Output */
    make_gfx10_tsharp_sw(&table[24], 0x830000000ull, 1920u, 1080u, 0x77u, 27u); /* Unknown MV candidate #1 */
    make_gfx10_tsharp_sw(&table[32], 0x840000000ull, 1920u, 1080u, 0x78u, 27u); /* Unknown MV candidate #2 */

    pm4[5]          = 240u; /* 240 * 16 = 3840 */
    pm4[6]          = 135u; /* 135 * 16 = 2160 */
    desc.words      = pm4;
    desc.word_count = 9u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);
    assert(diag.dcb_clusters_found == 0u);
    assert(strcmp(diag.missing_roles_summary, "mv") == 0);
    assert(diag.missing_cand_count >= 2u);
    assert(strcmp(diag.top_missing_candidates[0].role, "mv") == 0);
    assert(diag.top_missing_candidates[0].width == 1920u);
    assert(diag.top_missing_candidates[0].height == 1080u);
    assert(diag.top_missing_candidates[0].format == 0x77u ||
           diag.top_missing_candidates[0].format == 0x78u);
    assert(diag.top_missing_candidates[0].swizzle == 27u);
    assert(diag.top_missing_candidates[0].dispatch_gx == 240u);
    assert(diag.top_missing_candidates[0].dispatch_gy == 135u);

    /* 4. Uninstall cleanly restores original sceAgcDriverSubmitDcb GOT pointer */
    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);

    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_live_submit_dcb_ue5_rg16_unorm_and_missing_candidates\n");
}

/* =========================================================================
 * Test 24: Read-Only Flip-DCB Probe Fallback (UE5 libSceAgc Wrapper Bypass)
 *          + Alignment/Bounds Guards + Auto-Yield When SubmitDcb Fires
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_flip_dcb_probe_fallback_and_guards(void) {
    uint64_t               mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    static uint32_t        table[1024];
    uint32_t               pm4[32];
    uint32_t               nop_pm4[4];
    OptiAgcCbHead          cb;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tbl_addr;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    shm = (OptiSharedState *)calloc(1u, sizeof(OptiSharedState));
    assert(shm != NULL);
    opti_ipc_init(shm);

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* 1. Safety guards: NULL, unaligned, bottom >= up, up > down, oversized wc -> zero crash & 0 submits */
    opti_adapter_probe_on_flip_dcb(NULL);
    opti_adapter_probe_on_flip_dcb((const void *)((uintptr_t)&cb + 1u));
    memset(&cb, 0, sizeof(cb));
    opti_adapter_probe_on_flip_dcb(&cb);
    cb.bottom = &pm4[8]; cb.up = &pm4[4]; cb.down = &pm4[32];
    opti_adapter_probe_on_flip_dcb(&cb);
    cb.bottom = &pm4[0]; cb.up = &pm4[12]; cb.down = &pm4[8];
    opti_adapter_probe_on_flip_dcb(&cb);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 0u);

    /* 2. Valid AGC flip DCB containing UE5 TSR compute cluster (PS5 RDNA2 0x17 RG16_UNORM MV!) */
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x700000000ull, 1600u,  900u, 0x24u, 27u); /* B10G11R11F Color */
    make_gfx10_tsharp_sw(&table[8],  0x710000000ull, 1600u,  900u, 0x16u, 27u); /* D32_FLOAT Depth */
    make_gfx10_tsharp_sw(&table[16], 0x720000000ull, 1600u,  900u, 0x17u, 27u); /* PS5 R16G16_UNORM MV */
    make_gfx10_tsharp_sw(&table[24], 0x730000000ull, 2560u, 1440u, 0x47u, 27u); /* RGBA16F Output */

    tbl_addr = (uint64_t)(uintptr_t)table;
    memset(pm4, 0, sizeof(pm4));
    pm4[0] = pm4_hdr3(0x76u, 4u); /* SET_SH_REG */
    pm4[1] = 0x0240u;             /* COMPUTE_USER_DATA_0 */
    pm4[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    pm4[3] = (uint32_t)(tbl_addr >> 32);
    pm4[4] = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT 320x180 @ 8x8 -> 2560x1440 */
    pm4[5] = 320u;
    pm4[6] = 180u;
    pm4[7] = 1u;
    pm4[8] = 1u;

    cb.bottom = &pm4[0];
    cb.up     = &pm4[9];
    cb.top    = &pm4[32];
    cb.down   = &pm4[32];

    opti_adapter_probe_on_flip_dcb(&cb);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x17)") != NULL);

    /* 3. Once real SubmitDcb fires, flip-DCB fallback MUST yield cleanly (fast 1-load skip!) */
    nop_pm4[0]      = 0xFFFF1000u;
    nop_pm4[1]      = 0xFFFF1000u;
    desc.words      = nop_pm4;
    desc.word_count = 2u;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);

    opti_adapter_probe_on_flip_dcb(&cb);
    opti_adapter_probe_on_flip_dcb(&cb);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u); /* Flip fallback did NOT increment submits_seen or dispatches! */
    assert(diag.dcb_dispatches_seen == 1u);

    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);
    opti_probe_reset_live_capture();

    /* 4. One-time flip_dcb diagnostic log: 0-word empty flip DCB logs status=empty (0 submits,
     *    never reads beyond up!), and a subsequent non-empty flip DCB STILL analyzes cleanly! */
    {
        static char logs[16][OPTI_LOG_LINE_LEN];
        size_t      nlog, li;
        int         saw_empty = 0;

        opti_ipc_init(shm);
        assert(opti_adapter_install_active(&ctx) == 0);
        cb.bottom = &pm4[0];
        cb.up     = &pm4[0]; /* 0-word empty flip stub */
        cb.top    = &pm4[32];
        cb.down   = &pm4[32];
        opti_adapter_probe_on_flip_dcb(&cb);
        opti_adapter_probe_on_flip_dcb(&cb); /* Second call must NOT spam duplicate first_call */
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        assert(diag.dcb_submits_seen == 0u);

        nlog = opti_ipc_log_copy_recent(shm, logs, 16u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "flip_dcb: first_call") != NULL &&
                strstr(logs[li], "wc=0 status=empty") != NULL) {
                saw_empty++;
            }
        }
        assert(saw_empty == 1);

        /* Follow-up valid non-empty flip DCB STILL succeeds cleanly after empty first_call! */
        cb.up = &pm4[9];
        opti_adapter_probe_on_flip_dcb(&cb);
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        assert(diag.dcb_submits_seen == 1u);
        assert(diag.dcb_clusters_found == 1u);

        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    free(shm);
    printf("[PASS] test_flip_dcb_probe_fallback_and_guards\n");
}

/* =========================================================================
 * Test 25: Base PS5 PSSR Pro-Only Gate + sceAgcDriverSubmitMultiDcbs 6-Arg
 *          Transparent Passthrough Probe (Layout A & Layout B + UE5 TSR)
 * ========================================================================= */
static uint32_t g_mock_multi_calls = 0u;
static uint64_t g_mock_multi_args[6];
static int64_t fake_orig_submit_multi_dcbs(uint64_t a0, uint64_t a1, uint64_t a2,
                                           uint64_t a3, uint64_t a4, uint64_t a5) {
    g_mock_multi_calls++;
    g_mock_multi_args[0] = a0;
    g_mock_multi_args[1] = a1;
    g_mock_multi_args[2] = a2;
    g_mock_multi_args[3] = a3;
    g_mock_multi_args[4] = a4;
    g_mock_multi_args[5] = a5;
    return INT64_C(0x1337CAFE);
}

static OPTI_TEST_NOINLINE void test_pssr_base_ps5_skip_and_submit_multi_dcbs_probe(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    long                   pg_l    = sysconf(_SC_PAGESIZE);
    size_t                 pg      = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t               *xom_eb;
    uint64_t               pssr_got[2];
    uint64_t               multi_got;
    const uint64_t         orig_sz    = (uint64_t)(uintptr_t)&fake_pssr_size_fn;
    const uint64_t         orig_wr    = (uint64_t)(uintptr_t)&fake_pssr_write_fn;
    const uint64_t         orig_multi = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[16][OPTI_LOG_LINE_LEN];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    static uint32_t        table[1024];
    static uint32_t        bloom_tbl[1024];
    uint32_t               pm4_nop[4];
    uint32_t               pm4_tsr[32];
    uint32_t               pm4_bloom[16];
    OptiProbeAgcSubmitDesc descs[3];
    uint64_t               tbl_addr;
    uint64_t               bloom_addr;
    size_t                 nlog, li;
    int                    saw_pssr_skipped = 0;
    int                    saw_lay_a        = 0;
    int                    saw_lay_b        = 0;
    uint32_t               i;

    xom_eb = (uint8_t *)mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(xom_eb != MAP_FAILED);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    pssr_got[0] = orig_sz;
    pssr_got[1] = orig_wr;
    multi_got   = orig_multi;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.eboot_base                  = (uint64_t)(uintptr_t)xom_eb;
    ctx.eboot_size                  = (uint64_t)pg;
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.pssr_size_got_va            = (uint64_t)(uintptr_t)&pssr_got[0];
    ctx.pssr_write_got_va           = (uint64_t)(uintptr_t)&pssr_got[1];
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    ctx.shared_state                = shm;

    /* 1. On Base PS5, pssr_got MUST be skipped ("skipped_ps5_base_pssr_pro_only") and
     *    dcb_probe MUST attach & hook sceAgcDriverSubmitMultiDcbs cleanly! */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(pssr_got[0] == orig_sz && pssr_got[1] == orig_wr); /* PSSR GOTs untouched on Base! */
    assert(multi_got != orig_multi);                           /* SubmitMultiDcbs GOT hooked! */

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    for (i = 0u; i < diag.adapter_trace_count; ++i) {
        if (strcmp(diag.adapter_trace[i].adapter, "pssr_got") == 0 &&
            strcmp(diag.adapter_trace[i].status, "skipped") == 0 &&
            strstr(diag.adapter_trace[i].reason, "skipped_ps5_base_pssr_pro_only") != NULL) {
            saw_pssr_skipped = 1;
        }
    }
    assert(saw_pssr_skipped == 1);

    /* Build UE5 TSR PM4 batch:
     *   [0] Type-3 NOP,
     *   [1] TSR cluster w/ R16G16_UNORM (0x17) MV (high score),
     *   [2] trailing 1-texture Bloom/UI compute dispatch (MUST NOT clobber TSR when armed==1!) */
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x700000000ull, 1600u,  900u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&table[8],  0x710000000ull, 1600u,  900u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&table[16], 0x720000000ull, 1600u,  900u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&table[24], 0x730000000ull, 2560u, 1440u, 0x47u, 27u);
    tbl_addr = (uint64_t)(uintptr_t)table;

    memset(bloom_tbl, 0, sizeof(bloom_tbl));
    make_gfx10_tsharp_sw(&bloom_tbl[0], 0x740000000ull, 1920u, 1080u, 0x24u, 27u);
    bloom_addr = (uint64_t)(uintptr_t)bloom_tbl;

    pm4_nop[0] = 0xFFFF1000u;
    pm4_nop[1] = 0xFFFF1000u;
    memset(pm4_tsr, 0, sizeof(pm4_tsr));
    pm4_tsr[0] = pm4_hdr3(0x76u, 4u);
    pm4_tsr[1] = 0x0240u;
    pm4_tsr[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    pm4_tsr[3] = (uint32_t)(tbl_addr >> 32);
    pm4_tsr[4] = pm4_hdr3(0x15u, 5u);
    pm4_tsr[5] = 320u;
    pm4_tsr[6] = 180u;
    pm4_tsr[7] = 1u;
    pm4_tsr[8] = 1u;

    memset(pm4_bloom, 0, sizeof(pm4_bloom));
    pm4_bloom[0] = pm4_hdr3(0x76u, 4u);
    pm4_bloom[1] = 0x0240u;
    pm4_bloom[2] = (uint32_t)(bloom_addr & 0xFFFFFFFFull);
    pm4_bloom[3] = (uint32_t)(bloom_addr >> 32);
    pm4_bloom[4] = pm4_hdr3(0x15u, 5u);
    pm4_bloom[5] = 240u;
    pm4_bloom[6] = 135u;
    pm4_bloom[7] = 1u;
    pm4_bloom[8] = 1u;

    descs[0].words      = pm4_nop;
    descs[0].word_count = 2u;
    descs[0]._pad       = 0u;
    descs[1].words      = pm4_tsr;
    descs[1].word_count = 9u;
    descs[1]._pad       = 0u;
    descs[2].words      = pm4_bloom;
    descs[2].word_count = 9u;
    descs[2]._pad       = 0u;

    /* 2. Layout A: (descs, count=3, a2..a5) -> all 6 args forwarded verbatim + TSR preserved past Bloom! */
    g_mock_multi_calls = 0u;
    assert(((MultiFn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)descs, 3u,
                                           0xAAu, 0xBBu, 0xCCu, 0xDDu) == INT64_C(0x1337CAFE));
    assert(g_mock_multi_calls == 1u);
    assert(g_mock_multi_args[0] == (uint64_t)(uintptr_t)descs && g_mock_multi_args[1] == 3u);
    assert(g_mock_multi_args[2] == 0xAAu && g_mock_multi_args[3] == 0xBBu &&
           g_mock_multi_args[4] == 0xCCu && g_mock_multi_args[5] == 0xDDu);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 2u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x17)") != NULL);

    nlog = opti_ipc_log_copy_recent(shm, logs, 16u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "multi_dcb:") != NULL &&
            strstr(logs[li], "lay=A16 n=3") != NULL) {
            saw_lay_a++;
        }
    }
    assert(saw_lay_a == 1);

    /* Uninstall restores SubmitMultiDcbs GOT cleanly */
    opti_adapter_uninstall_active(&ctx);
    assert(multi_got == orig_multi);
    opti_probe_reset_live_capture();

    /* 3. Layout B: (count=3, descs, a2..a5) -> all 6 args forwarded + TSR preserved + lay=B16! */
    opti_ipc_init(shm);
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(multi_got != orig_multi);
    g_mock_multi_calls = 0u;
    assert(((MultiFn)(uintptr_t)multi_got)(3u, (uint64_t)(uintptr_t)descs,
                                           0x11u, 0x22u, 0x33u, 0x44u) == INT64_C(0x1337CAFE));
    assert(g_mock_multi_calls == 1u);
    assert(g_mock_multi_args[0] == 3u && g_mock_multi_args[1] == (uint64_t)(uintptr_t)descs);
    assert(g_mock_multi_args[2] == 0x11u && g_mock_multi_args[5] == 0x44u);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 2u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x17)") != NULL);

    nlog = opti_ipc_log_copy_recent(shm, logs, 16u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "multi_dcb:") != NULL &&
            strstr(logs[li], "lay=B16 n=3") != NULL) {
            saw_lay_b++;
        }
    }
    assert(saw_lay_b == 1);

    opti_adapter_uninstall_active(&ctx);
    assert(multi_got == orig_multi);
    opti_probe_reset_live_capture();

    /* 4. On PS5 Pro with upscaler=OFF/plain PSSR, pssr_got STILL attaches via dynsec at 98% confidence! */
    ctx.console_model = (uint32_t)OPTI_CONSOLE_PRO;
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    opti_ipc_init(shm);
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active() != NULL);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PSSR);
    assert(pssr_got[1] != orig_wr);
    opti_adapter_uninstall_active(&ctx);
    assert(pssr_got[0] == orig_sz && pssr_got[1] == orig_wr);

    /* 5. On PS5 Pro with FSR 4 / FSR 3.1 replacement or PSSR+RCAS requested AND live DCB submit GOTs
     *    present (e.g. Phantom Blade Zero), dcb_probe MUST beat pssr_got so T# splice works! */
    {
        OptiProfile def_prof;
        opti_profile_init(&def_prof);
        def_prof.preferred_adapter = (uint32_t)OPTI_ADAPTER_PSSR;
        def_prof.fallback_adapter  = (uint32_t)OPTI_ADAPTER_PROBE;
        ctx.active_profile         = &def_prof;

        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
        opti_ipc_init(shm);
        opti_probe_reset_live_capture();
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
        assert(multi_got != orig_multi);
        assert(pssr_got[0] == orig_sz && pssr_got[1] == orig_wr);
        opti_adapter_uninstall_active(&ctx);
        assert(multi_got == orig_multi);

        cfg.upscaler     = (uint32_t)OPTI_UPSCALER_PSSR;
        cfg.rcas_enabled = 1u;
        opti_ipc_init(shm);
        opti_probe_reset_live_capture();
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
        opti_adapter_uninstall_active(&ctx);
        assert(multi_got == orig_multi);

        cfg.rcas_enabled = 0u;
        opti_ipc_init(shm);
        opti_probe_reset_live_capture();
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(opti_adapter_get_active() != NULL);
        assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PSSR);
        opti_adapter_uninstall_active(&ctx);
        assert(pssr_got[0] == orig_sz && pssr_got[1] == orig_wr);
        ctx.active_profile = NULL;
    }

    free(shm);
    assert(munmap(xom_eb, pg) == 0);
    printf("[PASS] test_pssr_base_ps5_skip_and_submit_multi_dcbs_probe\n");
}

/* =========================================================================
 * Test 26: Base PS5 detected_upscaler == "UE5 TSR" + OptiFpCache console_model
 *          Invalidation (Pro & Unknown Preserve "PSSR")
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_base_ps5_ue5_tsr_upscaler_label_and_fp_cache_invalidation(void) {
    uint8_t              *eb64;
    OptiSharedState      *shm;
    uint64_t              pssr_got[2];
    const uint64_t        orig_sz = (uint64_t)(uintptr_t)&fake_pssr_size_fn;
    const uint64_t        orig_wr = (uint64_t)(uintptr_t)&fake_pssr_write_fn;
    OptiAdapterContext    ctx;
    OptiConfig            cfg;
    OptiEngineFingerprint fp;
    static OptiAutoDiag   diag;
    static OptiProbeResult probe_res;

    eb64 = (uint8_t *)calloc(1u, 65536u);
    assert(eb64 != NULL);
    memcpy(eb64 + 128u,  "++UE5+Release-5.4", 18u);
    memcpy(eb64 + 512u,  "r.TSR.History.ScreenPercentage", 31u);
    memcpy(eb64 + 1024u, "libScePssr", 11u);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);
    snprintf(shm->auto_diag.loaded_gfx_prxs, sizeof(shm->auto_diag.loaded_gfx_prxs),
             "libSceAgc.sprx,libScePssr.sprx");

    opti_config_init_defaults(&cfg);
    pssr_got[0] = orig_sz;
    pssr_got[1] = orig_wr;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id          = "PPSA34579";
    ctx.eboot_base        = (uint64_t)(uintptr_t)eb64;
    ctx.eboot_size        = 65536u;
    ctx.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config            = &cfg;
    ctx.pssr_size_got_va  = (uint64_t)(uintptr_t)&pssr_got[0];
    ctx.pssr_write_got_va = (uint64_t)(uintptr_t)&pssr_got[1];
    ctx.shared_state      = shm;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    /* 1. Base PS5: universal PSSR GOT/PRX/string must NOT label upscaler as "PSSR" */
    opti_probe_fingerprint_ctx(&ctx, &fp);
    assert(strcmp(fp.engine, "UE5.4") == 0);
    assert(strcmp(fp.upscaler, "UE5 TSR") == 0);
    assert(fp.has_pssr == 0u);
    assert(strstr(fp.signals, "pssr_got(pro_only)") != NULL);
    assert(strstr(fp.signals, "libScePssr(pro_only)") != NULL);

    /* Manager + probe trigger on Base PS5 report "UE5 TSR" and detected_pssr == 0 */
    assert(opti_adapter_install_active(&ctx) == 0);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strcmp(diag.detected_engine, "UE5.4") == 0);
    assert(strcmp(diag.detected_upscaler, "UE5 TSR") == 0);

    memset(&probe_res, 0, sizeof(probe_res));
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(opti_adapter_get_probe_result(&ctx, &probe_res) == 0);
    assert(probe_res.detected_pssr == 0u);
    assert(probe_res.detected_ue == 1u);
    assert(strstr(probe_res.summary, "UE5.4/UE5 TSR") != NULL);
    opti_adapter_uninstall_active(&ctx);

    /* 2. Switching to PS5 Pro WITHOUT resetting caches MUST invalidate OptiFpCache! */
    ctx.console_model = (uint32_t)OPTI_CONSOLE_PRO;
    opti_probe_fingerprint_ctx(&ctx, &fp);
    assert(fp.has_pssr == 1u);
    assert(strcmp(fp.upscaler, "PSSR") == 0);
    assert(strstr(fp.signals, "pssr_got") != NULL);
    assert(strstr(fp.signals, "pro_only") == NULL);

    /* 3. Switching to UNKNOWN console WITHOUT resetting caches preserves PSSR detection */
    ctx.console_model = (uint32_t)OPTI_CONSOLE_UNKNOWN;
    opti_probe_fingerprint_ctx(&ctx, &fp);
    assert(fp.has_pssr == 1u);
    assert(strcmp(fp.upscaler, "PSSR") == 0);

    /* 4. Switching back to BASE WITHOUT resetting caches restores "UE5 TSR" */
    ctx.console_model = (uint32_t)OPTI_CONSOLE_BASE;
    opti_probe_fingerprint_ctx(&ctx, &fp);
    assert(fp.has_pssr == 0u);
    assert(strcmp(fp.upscaler, "UE5 TSR") == 0);

    opti_probe_reset_live_capture();
    free(shm);
    free(eb64);
    printf("[PASS] test_base_ps5_ue5_tsr_upscaler_label_and_fp_cache_invalidation\n");
}

/* =========================================================================
 * Test 27: sceAgcDriverSubmitMultiDcbs Layout D (D_par dwords & bytes, D_a0,
 *          and raw forensic a1d=... logging)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_submit_multi_dcbs_layout_d_parallel_and_a1d_log(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               multi_got;
    const uint64_t         orig_multi = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[16][OPTI_LOG_LINE_LEN];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    static uint32_t        table[1024];
    static uint32_t        bloom_tbl[1024];
    uint32_t               pm4_nop[4];
    uint32_t               pm4_tsr[32];
    uint32_t               pm4_bloom[16];
    uint64_t               ptrs[3];
    uint32_t               sizes_dw[3];
    OptiProbeAgcSubmitDesc descs[2];
    uint32_t               dummy_ctx[4];
    uint64_t               raw_a0[8];
    uint32_t               raw_a1[2];
    uint64_t               tbl_addr;
    uint64_t               bloom_addr;
    size_t                 nlog, li;
    int                    saw_match;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_config_init_defaults(&cfg);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  0x700000000ull, 1600u,  900u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&table[8],  0x710000000ull, 1600u,  900u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&table[16], 0x720000000ull, 1600u,  900u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&table[24], 0x730000000ull, 2560u, 1440u, 0x47u, 27u);
    tbl_addr = (uint64_t)(uintptr_t)table;

    memset(bloom_tbl, 0, sizeof(bloom_tbl));
    make_gfx10_tsharp_sw(&bloom_tbl[0], 0x740000000ull, 1920u, 1080u, 0x24u, 27u);
    bloom_addr = (uint64_t)(uintptr_t)bloom_tbl;

    pm4_nop[0] = 0xFFFF1000u;
    pm4_nop[1] = 0xFFFF1000u;
    memset(pm4_tsr, 0, sizeof(pm4_tsr));
    pm4_tsr[0] = pm4_hdr3(0x76u, 4u);
    pm4_tsr[1] = 0x0240u;
    pm4_tsr[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    pm4_tsr[3] = (uint32_t)(tbl_addr >> 32);
    pm4_tsr[4] = pm4_hdr3(0x15u, 5u);
    pm4_tsr[5] = 320u;
    pm4_tsr[6] = 180u;
    pm4_tsr[7] = 1u;
    pm4_tsr[8] = 1u;

    memset(pm4_bloom, 0, sizeof(pm4_bloom));
    pm4_bloom[0] = pm4_hdr3(0x76u, 4u);
    pm4_bloom[1] = 0x0240u;
    pm4_bloom[2] = (uint32_t)(bloom_addr & 0xFFFFFFFFull);
    pm4_bloom[3] = (uint32_t)(bloom_addr >> 32);
    pm4_bloom[4] = pm4_hdr3(0x15u, 5u);
    pm4_bloom[5] = 240u;
    pm4_bloom[6] = 135u;
    pm4_bloom[7] = 1u;
    pm4_bloom[8] = 1u;

    multi_got = orig_multi;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    ctx.shared_state                = shm;

    /* 1. Layout D_par (parallel ptrs=a0, dword sizes=a1, count=a2=3) */
    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(multi_got != orig_multi);

    ptrs[0]     = (uint64_t)(uintptr_t)pm4_nop;
    ptrs[1]     = (uint64_t)(uintptr_t)pm4_tsr;
    ptrs[2]     = (uint64_t)(uintptr_t)pm4_bloom;
    sizes_dw[0] = 2u;
    sizes_dw[1] = 9u;
    sizes_dw[2] = 9u;

    g_mock_multi_calls = 0u;
    assert(((MultiFn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                           (uint64_t)(uintptr_t)sizes_dw,
                                           3u, 0x33u, 0x44u, 0x55u) == INT64_C(0x1337CAFE));
    assert(g_mock_multi_calls == 1u);
    assert(g_mock_multi_args[0] == (uint64_t)(uintptr_t)ptrs &&
           g_mock_multi_args[1] == (uint64_t)(uintptr_t)sizes_dw &&
           g_mock_multi_args[2] == 3u && g_mock_multi_args[5] == 0x55u);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 2u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "mv=1600x900(0x17)") != NULL);

    nlog      = opti_ipc_log_copy_recent(shm, logs, 16u);
    saw_match = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "multi_dcb:") != NULL &&
            strstr(logs[li], "lay=D_par n=3 wc0=2") != NULL &&
            strstr(logs[li], "a1d=0x2,0x9") != NULL) {
            saw_match++;
        }
    }
    assert(saw_match == 1);
    opti_adapter_uninstall_active(&ctx);
    assert(multi_got == orig_multi);
    opti_probe_reset_live_capture();

    /* 2. Layout D_par with 4-byte-aligned BYTE sizes on zero-tailed buffer (count=1) */
    {
        uint32_t *exact_pm4 = (uint32_t *)calloc(36u, sizeof(uint32_t));
        uint64_t *exact_ptr = (uint64_t *)malloc(sizeof(uint64_t));
        uint32_t *exact_sz  = (uint32_t *)malloc(sizeof(uint32_t));
        assert(exact_pm4 != NULL && exact_ptr != NULL && exact_sz != NULL);
        memcpy(exact_pm4, pm4_tsr, 9u * sizeof(uint32_t));
        *exact_ptr = (uint64_t)(uintptr_t)exact_pm4;
        *exact_sz  = 9u * sizeof(uint32_t); /* 36 bytes (0x24); tail words [9..35] are 0 (non-PM4) */

        opti_ipc_init(shm);
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(((MultiFn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)exact_ptr,
                                               (uint64_t)(uintptr_t)exact_sz,
                                               1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        assert(diag.dcb_submits_seen == 1u);
        assert(diag.dcb_dispatches_seen == 1u);
        assert(diag.dcb_clusters_found == 1u);

        nlog      = opti_ipc_log_copy_recent(shm, logs, 16u);
        saw_match = 0;
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "multi_dcb:") != NULL &&
                strstr(logs[li], "lay=D_par n=1 wc0=9") != NULL &&
                strstr(logs[li], "a1d=0x24") != NULL) {
                saw_match++;
            }
        }
        assert(saw_match == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
        free(exact_sz);
        free(exact_ptr);
        free(exact_pm4);
    }

    /* 3. Layout D_a0: desc array in a0, non-size ctx ptr in a1, count=2 in a2 */
    descs[0].words      = pm4_nop;
    descs[0].word_count = 2u;
    descs[0]._pad       = 0u;
    descs[1].words      = pm4_tsr;
    descs[1].word_count = 9u;
    descs[1]._pad       = 0u;
    dummy_ctx[0]        = 0xCAFE0001u;
    dummy_ctx[1]        = 0xBEEF0002u;
    dummy_ctx[2]        = 0u;
    dummy_ctx[3]        = 0u;

    opti_ipc_init(shm);
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(((MultiFn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)descs,
                                           (uint64_t)(uintptr_t)dummy_ctx,
                                           2u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    nlog      = opti_ipc_log_copy_recent(shm, logs, 16u);
    saw_match = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "multi_dcb:") != NULL &&
            strstr(logs[li], "lay=D_a0 n=2") != NULL &&
            strstr(logs[li], "a1d=0xcafe0001,0xbeef0002") != NULL) {
            saw_match++;
        }
    }
    assert(saw_match == 1);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();

    /* 4. Unrecognized raw layout logs BOTH q0..q2 and a1d=d0,d1 for Boot #1 forensics */
    memset(raw_a0, 0, sizeof(raw_a0));
    raw_a0[0] = UINT64_C(0x10ff7001a4);
    raw_a0[1] = UINT64_C(0x4b2139);
    raw_a0[2] = 0u;
    raw_a0[3] = UINT64_C(0xbf86830);
    raw_a1[0] = 0x50d24u;
    raw_a1[1] = 0xdeadbeefu;

    opti_ipc_init(shm);
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(((MultiFn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)raw_a0,
                                           (uint64_t)(uintptr_t)raw_a1,
                                           1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    nlog      = opti_ipc_log_copy_recent(shm, logs, 16u);
    saw_match = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "multi_dcb:") != NULL &&
            strstr(logs[li], "lay=raw") != NULL &&
            strstr(logs[li], "a1d=0x50d24,0xdeadbeef") != NULL) {
            saw_match++;
        }
    }
    assert(saw_match == 1);
    opti_adapter_uninstall_active(&ctx);
    assert(multi_got == orig_multi);

    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_submit_multi_dcbs_layout_d_parallel_and_a1d_log\n");
}

/* =========================================================================
 * Test 28: UE5 RDG Pooled 2720x1532 Sub-Rect Cluster (gx=322, gy=181),
 *          0x38 GBuffer Rejection, >65K-Word Tail Walk Cap, & 1-Time Forensic Log
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_ue5_rdg_pooled_2720x1532_cluster_and_tail_walk_cap(void) {
    uint64_t               mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[16][OPTI_LOG_LINE_LEN];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    static uint32_t        table[1024];
    static uint32_t        no_dmv_tbl[1024];
    uint32_t              *tail_pm4;
    const uint32_t         tail_len = 70000u; /* > old 65536 OPTI_PROBE_LIVE_WALK_CAP */
    uint32_t               short_pm4[16];
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tbl_addr;
    uint32_t               i;
    size_t                 nlog, li;
    int                    cluster_log_hits;

    /* 1. Verify sub-4K fmt=0x38 (56, RGBA8_UNORM UE5 GBuffer) is NOT OPTI_ROLE_OUTPUT */
    {
        uint32_t t_gbuf[8];
        uint32_t t_ui[8];
        uint8_t  role = 0u;
        float    conf = 0.0f;

        make_gfx10_tsharp_sw(t_gbuf, UINT64_C(0x1050000000), 2720u, 1532u, 0x38u, 27u);
        opti_probe_classify_tsharp(t_gbuf, 3840u, 2160u, &role, &conf);
        assert(role == (uint8_t)OPTI_ROLE_UNKNOWN && conf < 0.50f);

        make_gfx10_tsharp_sw(t_ui, UINT64_C(0x1060000000), 3840u, 2160u, 0x38u, 27u);
        opti_probe_classify_tsharp(t_ui, 3840u, 2160u, &role, &conf);
        assert(role == (uint8_t)OPTI_ROLE_UI && conf >= 0.84f);
    }

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    tail_pm4 = (uint32_t *)calloc((size_t)tail_len, sizeof(uint32_t));
    assert(tail_pm4 != NULL);
    for (i = 0u; i < tail_len; ++i) {
        tail_pm4[i] = 0xFFFF1000u; /* Type-3 1-word NOP padding */
    }

    opti_config_init_defaults(&cfg);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* 2. Build UE5 RDG pooled 2720x1532 TSR dispatch at tail (>65536 words) with gx=322, gy=181 */
    memset(table, 0, sizeof(table));
    make_gfx10_tsharp_sw(&table[0],  UINT64_C(0x1010000000), 2720u, 1532u, 0x24u, 27u); /* HDR Color #1 */
    make_gfx10_tsharp_sw(&table[8],  UINT64_C(0x1020000000), 2720u, 1532u, 0x16u, 27u); /* D32_FLOAT Depth */
    make_gfx10_tsharp_sw(&table[16], UINT64_C(0x1030000000), 2720u, 1532u, 0x41u, 27u); /* RGBA16_UNORM MV */
    make_gfx10_tsharp_sw(&table[24], UINT64_C(0x1040000000), 2720u, 1532u, 0x24u, 27u); /* HDR Output #2 */
    make_gfx10_tsharp_sw(&table[32], UINT64_C(0x1050000000), 2720u, 1532u, 0x38u, 27u); /* GBuffer RGBA8 */

    tbl_addr             = (uint64_t)(uintptr_t)table;
    tail_pm4[69990u]     = pm4_hdr3(0x76u, 4u); /* SET_SH_REG */
    tail_pm4[69991u]     = 0x0240u;             /* COMPUTE_USER_DATA_0 */
    tail_pm4[69992u]     = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    tail_pm4[69993u]     = (uint32_t)(tbl_addr >> 32);
    tail_pm4[69994u]     = pm4_hdr3(0x15u, 5u); /* DISPATCH_DIRECT 322x181 -> 2576x1448 inside 2720x1532 */
    tail_pm4[69995u]     = 322u;
    tail_pm4[69996u]     = 181u;
    tail_pm4[69997u]     = 1u;
    tail_pm4[69998u]     = 1u;

    desc.words      = tail_pm4;
    desc.word_count = tail_len;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "depth=2720x1532(0x16)") != NULL);
    assert(strstr(diag.matched_roles_summary, "mv=2720x1532(0x41)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "0x38") == NULL);
    assert(strcmp(diag.missing_roles_summary, "none") == 0);
    assert(diag.missing_cand_count == 0u);

    /* Second identical submit with explicit manual probe (armed == 1): still walks >65536 words
     * and detects cluster (no double-promotion) without spamming cluster log */
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 2u);

    nlog             = opti_ipc_log_copy_recent(shm, logs, 16u);
    cluster_log_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] cluster 322x181") != NULL &&
            strstr(logs[li], "c=2720x1532(0x24)@1010000000") != NULL &&
            strstr(logs[li], "d=2720x1532(0x16)@1020000000") != NULL &&
            strstr(logs[li], "m=2720x1532(0x41)@1030000000") != NULL &&
            strstr(logs[li], "o=2720x1532(0x24)@1040000000") != NULL) {
            cluster_log_hits++;
        }
    }
    assert(cluster_log_hits == 1);

    /* 3. Negative check: 2 distinct same-res HDR buffers WITHOUT Depth+MV must NOT promote to output */
    opti_probe_reset_live_capture();
    memset(no_dmv_tbl, 0, sizeof(no_dmv_tbl));
    make_gfx10_tsharp_sw(&no_dmv_tbl[0], UINT64_C(0x1010000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&no_dmv_tbl[8], UINT64_C(0x1040000000), 2720u, 1532u, 0x24u, 27u);
    tbl_addr     = (uint64_t)(uintptr_t)no_dmv_tbl;
    memset(short_pm4, 0, sizeof(short_pm4));
    short_pm4[0] = pm4_hdr3(0x76u, 4u);
    short_pm4[1] = 0x0240u;
    short_pm4[2] = (uint32_t)(tbl_addr & 0xFFFFFFFFull);
    short_pm4[3] = (uint32_t)(tbl_addr >> 32);
    short_pm4[4] = pm4_hdr3(0x15u, 5u);
    short_pm4[5] = 322u;
    short_pm4[6] = 181u;
    short_pm4[7] = 1u;
    short_pm4[8] = 1u;

    desc.words      = short_pm4;
    desc.word_count = 9u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(strstr(diag.missing_roles_summary, "output") != NULL);

    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);
    opti_probe_reset_live_capture();
    free(tail_pm4);
    free(shm);
    printf("[PASS] test_ue5_rdg_pooled_2720x1532_cluster_and_tail_walk_cap\n");
}

/* =========================================================================
 * Test 29: UE5 1536 B Descriptor Table (UAV Output at Byte Offset 640 > 256)
 *          + Immunity to 40 Preceding 0.99-Confidence GBuffer Evictions
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_ue5_1536b_uav_offset_and_40_gbuffer_eviction_immunity(void) {
    uint64_t               mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[16][OPTI_LOG_LINE_LEN];
    static uint32_t        gbuf_tbl[1024]; /* 4096 B table filled with 40 early GBuffer/Lumen T#s */
    static uint32_t        tsr_tbl[1024];  /* 4096 B UE5 TSR table with UAV Output at byte offset 640 */
    static uint32_t        dcb[512];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               gbuf_va;
    uint64_t               tsr_va;
    uint32_t               k;
    uint32_t               pos;
    size_t                 nlog, li;
    int                    saw_cluster = 0;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* Saturate OptiProbeResult.candidates[32] with 40 distinct 4K high-confidence T#s in early pass */
    memset(gbuf_tbl, 0, sizeof(gbuf_tbl));
    for (k = 0u; k < 40u; ++k) {
        uint64_t base = UINT64_C(0x1100000000) + ((uint64_t)k << 20);
        uint32_t fmt  = (k & 1u) ? 0x16u : 0x24u; /* D32_FLOAT / B10G11R11F (conf ~0.95..0.99) */
        make_gfx10_tsharp_sw(&gbuf_tbl[k * 8u], base, 2720u, 1532u, fmt, 27u);
    }

    /* UE5 TSR table: SRVs at offsets 0, 128, 256; RWTexture2D TSROutput UAV at offset 640 (> 256!) */
    memset(tsr_tbl, 0, sizeof(tsr_tbl));
    make_gfx10_tsharp_sw(&tsr_tbl[0u / 4u],   UINT64_C(0x1210000000), 2720u, 1532u, 0x24u, 27u); /* Color SRV */
    make_gfx10_tsharp_sw(&tsr_tbl[128u / 4u], UINT64_C(0x1220000000), 2720u, 1532u, 0x16u, 27u); /* Depth SRV */
    make_gfx10_tsharp_sw(&tsr_tbl[256u / 4u], UINT64_C(0x1230000000), 2720u, 1532u, 0x17u, 27u); /* DilatedVelocity */
    make_gfx10_tsharp_sw(&tsr_tbl[640u / 4u], UINT64_C(0x1240000000), 2720u, 1532u, 0x24u, 27u); /* TSROutput UAV @ 640B */

    gbuf_va = (uint64_t)(uintptr_t)gbuf_tbl;
    tsr_va  = (uint64_t)(uintptr_t)tsr_tbl;

    for (k = 0u; k < 512u; ++k) {
        dcb[k] = 0xFFFF1000u;
    }
    pos = 0u;
    /* Pass 1: early GBuffer/Lumen dispatch saturating whole-frame candidates[32] */
    dcb[pos++] = pm4_hdr3(0x76u, 4u);
    dcb[pos++] = 0x0240u;
    dcb[pos++] = (uint32_t)(gbuf_va & 0xFFFFFFFFull);
    dcb[pos++] = (uint32_t)(gbuf_va >> 32);
    dcb[pos++] = pm4_hdr3(0x15u, 5u);
    dcb[pos++] = 322u;
    dcb[pos++] = 181u;
    dcb[pos++] = 1u;
    dcb[pos++] = 1u;
    /* Pass 2: tail UE5 TSR dispatch with UAV at offset 640 B */
    dcb[pos++] = pm4_hdr3(0x76u, 4u);
    dcb[pos++] = 0x0240u;
    dcb[pos++] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
    dcb[pos++] = (uint32_t)(tsr_va >> 32);
    dcb[pos++] = pm4_hdr3(0x15u, 5u);
    dcb[pos++] = 322u;
    dcb[pos++] = 181u;
    dcb[pos++] = 1u;
    dcb[pos++] = 1u;

    desc.words      = dcb;
    desc.word_count = 512u;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "depth=2720x1532(0x16)") != NULL);
    assert(strstr(diag.matched_roles_summary, "mv=2720x1532(0x17)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=2720x1532(0x24)") != NULL);
    assert(strcmp(diag.missing_roles_summary, "none") == 0);

    nlog = opti_ipc_log_copy_recent(shm, logs, 16u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] cluster 322x181 DCB:0") != NULL &&
            strstr(logs[li], "o=2720x1532(0x24)@1240000000") != NULL) {
            saw_cluster++;
        }
    }
    assert(saw_cluster == 1);

    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_ue5_1536b_uav_offset_and_40_gbuffer_eviction_immunity\n");
}

/* =========================================================================
 * Test 30: Tiny-Kick Non-Starvation + Read-Only SubmitAcb & SubmitMultiAcbs
 *          Hooks (NEVER Splice ACB!) + Per-Queue top_disp Forensic Log
 * ========================================================================= */
static uint32_t g_mock_acb_calls = 0u;
static uint64_t g_mock_acb_args[6];
static int64_t fake_orig_submit_acb(uint64_t a0, uint64_t a1, uint64_t a2,
                                    uint64_t a3, uint64_t a4, uint64_t a5) {
    g_mock_acb_calls++;
    g_mock_acb_args[0] = a0; g_mock_acb_args[1] = a1; g_mock_acb_args[2] = a2;
    g_mock_acb_args[3] = a3; g_mock_acb_args[4] = a4; g_mock_acb_args[5] = a5;
    return INT64_C(0x55AA1234);
}

static uint32_t g_mock_multi_acb_calls = 0u;
static uint64_t g_mock_multi_acb_args[6];
static int64_t fake_orig_submit_multi_acbs(uint64_t a0, uint64_t a1, uint64_t a2,
                                           uint64_t a3, uint64_t a4, uint64_t a5) {
    g_mock_multi_acb_calls++;
    g_mock_multi_acb_args[0] = a0; g_mock_multi_acb_args[1] = a1; g_mock_multi_acb_args[2] = a2;
    g_mock_multi_acb_args[3] = a3; g_mock_multi_acb_args[4] = a4; g_mock_multi_acb_args[5] = a5;
    return INT64_C(0x77BB5678);
}

static uint32_t        g_probe_splice_before_calls = 0u;
static uint32_t        g_probe_splice_after_calls  = 0u;
static OptiFrameInputs g_probe_splice_last_in;

static void cb_probe_splice_before(void *user, const OptiFrameInputs *in) {
    (void)user;
    (void)in;
    g_probe_splice_before_calls++;
}

static int cb_probe_splice_after(void *user, OptiFrameInputs *in) {
    (void)user;
    g_probe_splice_after_calls++;
    if (in) {
        g_probe_splice_last_in = *in;
    }
    return 1;
}

static OPTI_TEST_NOINLINE void test_tiny_kick_no_starvation_acb_readonly_and_top_disp_log(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    const uint64_t         orig_dcb       = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    const uint64_t         orig_multi_dcb = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    const uint64_t         orig_acb       = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    const uint64_t         orig_multi_acb = (uint64_t)(uintptr_t)&fake_orig_submit_multi_acbs;
    uint64_t               dcb_got        = orig_dcb;
    uint64_t               mdcb_got       = orig_multi_dcb;
    uint64_t               acb_got        = orig_acb;
    uint64_t               macb_got       = orig_multi_acb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[32][OPTI_LOG_LINE_LEN];
    static uint32_t        tsr_tbl[1024];
    static uint32_t        partial_tbl[1024];
    static uint32_t        tiny_kick[137];
    static uint32_t        big_dcb[512];
    static uint32_t        big_acb[512];
    static uint32_t        partial_acb[512];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               ptrs[1];
    uint32_t               sizes[1];
    uint64_t               tsr_va;
    uint64_t               part_va;
    uint32_t               i;
    size_t                 nlog, li;
    int                    saw_acb_log = 0, saw_macb_log = 0, saw_acb_cl = 0, saw_top_disp = 0;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(tsr_tbl, 0, sizeof(tsr_tbl));
    make_gfx10_tsharp_sw(&tsr_tbl[0u / 4u],   UINT64_C(0x1310000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[64u / 4u],  UINT64_C(0x1320000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[128u / 4u], UINT64_C(0x1330000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[640u / 4u], UINT64_C(0x1340000000), 2720u, 1532u, 0x47u, 27u);
    tsr_va = (uint64_t)(uintptr_t)tsr_tbl;

    memset(partial_tbl, 0, sizeof(partial_tbl));
    make_gfx10_tsharp_sw(&partial_tbl[0u],  UINT64_C(0x1410000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&partial_tbl[8u],  UINT64_C(0x1420000000), 2720u, 1532u, 0x16u, 27u);
    part_va = (uint64_t)(uintptr_t)partial_tbl;

    for (i = 0u; i < 137u; ++i) {
        tiny_kick[i] = 0xFFFF1000u; /* 137-word empty fence kick matching PBZ wc0=137 */
    }
    for (i = 0u; i < 512u; ++i) {
        big_dcb[i]     = 0xFFFF1000u;
        big_acb[i]     = 0xFFFF1000u;
        partial_acb[i] = 0xFFFF1000u;
    }
    big_dcb[0] = pm4_hdr3(0x76u, 4u); big_dcb[1] = 0x0240u;
    big_dcb[2] = (uint32_t)(tsr_va & 0xFFFFFFFFull); big_dcb[3] = (uint32_t)(tsr_va >> 32);
    big_dcb[4] = pm4_hdr3(0x15u, 5u); big_dcb[5] = 322u; big_dcb[6] = 181u; big_dcb[7] = 1u; big_dcb[8] = 1u;

    memcpy(big_acb, big_dcb, sizeof(big_acb));

    partial_acb[0] = pm4_hdr3(0x76u, 4u); partial_acb[1] = 0x0240u;
    partial_acb[2] = (uint32_t)(part_va & 0xFFFFFFFFull); partial_acb[3] = (uint32_t)(part_va >> 32);
    partial_acb[4] = pm4_hdr3(0x15u, 5u); partial_acb[5] = 322u; partial_acb[6] = 181u; partial_acb[7] = 1u; partial_acb[8] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.on_frame_before             = cb_probe_splice_before;
    ctx.on_frame_after              = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&mdcb_got;
    ctx.agc_submit_acb_got_va       = (uint64_t)(uintptr_t)&acb_got;
    ctx.agc_submit_multi_acb_got_va = (uint64_t)(uintptr_t)&macb_got;
    ctx.shared_state                = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(dcb_got != orig_dcb && mdcb_got != orig_multi_dcb &&
           acb_got != orig_acb && macb_got != orig_multi_acb);

    /* 1. Fire 40 tiny 137-word SubmitMultiDcbs (D_par) kicks -> MUST NOT starve big 512-word DCB! */
    ptrs[0]  = (uint64_t)(uintptr_t)tiny_kick;
    sizes[0] = 137u;
    for (i = 0u; i < 40u; ++i) {
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    }
    desc.words      = big_dcb;
    desc.word_count = 512u;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);

    /* 2. SubmitAcb + SubmitMultiAcbs read-only hooks: forward 6 args, detect ACB cluster, NEVER splice! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_mock_acb_calls            = 0u;
    g_mock_multi_acb_calls      = 0u;
    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;

    desc.words      = big_acb;
    desc.word_count = 512u;
    for (i = 0u; i < 5u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc,
                                             0x11u, 0x22u, 0x33u, 0x44u, 0x55u) == INT64_C(0x55AA1234));
    }
    assert(g_mock_acb_calls == 5u);
    assert(g_mock_acb_args[0] == (uint64_t)(uintptr_t)&desc && g_mock_acb_args[5] == 0x55u);
    assert(g_probe_splice_after_calls == 0u); /* IRONCLAD: ACB MUST NEVER SPLICE! */

    ptrs[0]  = (uint64_t)(uintptr_t)big_acb;
    sizes[0] = 512u;
    assert(((MultiFn)(uintptr_t)macb_got)((uint64_t)(uintptr_t)ptrs,
                                          (uint64_t)(uintptr_t)sizes,
                                          1u, 0xAAu, 0xBBu, 0xCCu) == INT64_C(0x77BB5678));
    assert(g_mock_multi_acb_calls == 1u);
    assert(g_mock_multi_acb_args[0] == (uint64_t)(uintptr_t)ptrs &&
           g_mock_multi_acb_args[1] == (uint64_t)(uintptr_t)sizes &&
           g_mock_multi_acb_args[2] == 1u && g_mock_multi_acb_args[5] == 0xCCu);
    assert(g_probe_splice_after_calls == 0u); /* IRONCLAD: MultiAcb MUST NEVER SPLICE! */

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 6u);

    nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "acb: a0=") != NULL && strstr(logs[li], "lay=S16") != NULL) {
            saw_acb_log++;
        }
        if (strstr(logs[li], "multi_acb: a0=") != NULL && strstr(logs[li], "lay=D_par") != NULL) {
            saw_macb_log++;
        }
        if (strstr(logs[li], "[autodetect] cluster 322x181 ACB:0") != NULL) {
            saw_acb_cl++;
        }
    }
    assert(saw_acb_log == 1 && saw_macb_log == 1 && saw_acb_cl == 1);

    /* 3. Per-queue top_disp 1-time forensic dump after 8 large ACB submits with 0 clusters */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    desc.words      = partial_acb;
    desc.word_count = 512u;
    for (i = 0u; i < 10u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc,
                                             0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] top_disp q=ACB 322x181 d=0") != NULL &&
            strstr(logs[li], "2720x1532(0x24)") != NULL &&
            strstr(logs[li], "2720x1532(0x16)") != NULL) {
            saw_top_disp++;
        }
    }
    assert(saw_top_disp == 1);

    /* 4. Uninstall cleanly restores ALL 4 GOT slots */
    opti_adapter_uninstall_active(&ctx);
    assert(dcb_got == orig_dcb && mdcb_got == orig_multi_dcb &&
           acb_got == orig_acb && macb_got == orig_multi_acb);

    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_tiny_kick_no_starvation_acb_readonly_and_top_disp_log\n");
}

/* =========================================================================
 * Test 31: Zero-INI DCB UE5 TSR Auto-Splice (3-Hit Lock + Fast-Path Every Frame
 *          + CHAIN vs CALL IB Depth <= 1 Gate + Fail-Closed on Depth >= 2 / OFF)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_zero_ini_dcb_ue5_tsr_auto_splice_and_ib_depth_guards(void) {
    uint64_t               mock_submit_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static char            logs[32][OPTI_LOG_LINE_LEN];
    static uint32_t        tsr_tbl[1024];
    static uint32_t        root_dcb[512];
    static uint32_t        sibling_dcb[512]; /* Large non-TSR UE5 Shadow/GBuffer/Lumen DCB */
    static uint32_t        chain_ib[64];
    static uint32_t        call_ib1[64];
    static uint32_t        call_ib2[64];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    OptiProbeAgcSubmitDesc sib_desc;
    uint64_t               tsr_va;
    uint32_t               i;
    size_t                 nlog, li;
    int                    saw_armed = 0;
    int                    saw_d2_cl = 0;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 2560u;
    cfg.output_height = 1440u;

    memset(tsr_tbl, 0, sizeof(tsr_tbl));
    make_gfx10_tsharp_sw(&tsr_tbl[0u / 4u],   UINT64_C(0x1510000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[64u / 4u],  UINT64_C(0x1520000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[128u / 4u], UINT64_C(0x1530000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[640u / 4u], UINT64_C(0x1540000000), 2720u, 1532u, 0x24u, 27u);
    tsr_va = (uint64_t)(uintptr_t)tsr_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&mock_submit_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* 1. Multi-DCB UE5 frame simulation (call_depth=0):
     *    Interleave 8 large non-TSR DCBs between each TSR frame during discovery AND 12 large
     *    non-TSR DCBs after arming -> MUST still arm on TSR #3, stay armed on TSR #4, and fast-path! */
    for (i = 0u; i < 512u; ++i) {
        root_dcb[i]    = 0xFFFF1000u;
        sibling_dcb[i] = 0xFFFF1000u;
    }
    root_dcb[10] = pm4_hdr3(0x76u, 4u);
    root_dcb[11] = 0x0240u;
    root_dcb[12] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
    root_dcb[13] = (uint32_t)(tsr_va >> 32);
    root_dcb[14] = pm4_hdr3(0x15u, 5u); /* Exact 0xC0031500 target at &root_dcb[14] */
    root_dcb[15] = 322u;
    root_dcb[16] = 181u;
    root_dcb[17] = 1u;
    root_dcb[18] = 1u;

    desc.words          = root_dcb;
    desc.word_count     = 512u;
    desc._pad           = 0u;
    sib_desc.words      = sibling_dcb;
    sib_desc.word_count = 512u;
    sib_desc._pad       = 0u;

    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    /* TSR #1 -> 8 non-TSR sibling large DCBs -> TSR #2 -> 8 non-TSR sibling large DCBs */
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 0u);
    for (i = 0u; i < 8u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &sib_desc) == 0x42);
    }
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 0u);
    for (i = 0u; i < 8u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &sib_desc) == 0x42);
    }

    /* TSR #3: 3rd TSR hit despite 16 interleaved non-TSR DCBs -> auto-arms & splices! */
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_probe_splice_before_calls == 1u && g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.frame_index == 1u);
    assert(g_probe_splice_last_in.dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB);
    assert(g_probe_splice_last_in.dcb_splice_depth == 0u);
    assert(g_probe_splice_last_in.dcb_splice_pkt == &root_dcb[14]);
    assert(g_probe_splice_last_in.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
    assert(g_probe_splice_last_in.render_width == 2576u && g_probe_splice_last_in.render_height == 1448u);
    assert(g_probe_splice_last_in.output_width == 2576u && g_probe_splice_last_in.output_height == 1448u);
    assert(g_probe_splice_last_in.jitter_x == 0.0f && g_probe_splice_last_in.jitter_y == 0.0f);
    assert(g_probe_splice_last_in.depth_inverted == 1u);

    /* Interleave 12 non-TSR large DCBs AFTER arming -> MUST stay armed and splice TSR #4! */
    for (i = 0u; i < 12u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &sib_desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 1u);
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 2u);
    assert(g_probe_splice_last_in.frame_index == 2u);

    /* 30 more TSR frames (well past 48-submit full-sample window!): fast-path MUST splice EVERY frame! */
    for (i = 0u; i < 30u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 32u);
    assert(g_probe_splice_last_in.frame_index == 32u);

    /* Fail-closed when user sets upscaler = OFF */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 32u);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;

    nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 322x181 2576x1448->2576x1448 mv=0x17 d=0") != NULL) {
            saw_armed++;
        }
    }
    assert(saw_armed == 1);

    /* 2. CHAIN bit (1<<20) does NOT increment call_depth: root -> CHAIN -> CALL IB1 => call_depth == 1 (ALLOWED!) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;

    for (i = 0u; i < 64u; ++i) {
        chain_ib[i] = 0xFFFF1000u;
        call_ib1[i] = 0xFFFF1000u;
    }
    call_ib1[0] = pm4_hdr3(0x76u, 4u);
    call_ib1[1] = 0x0240u;
    call_ib1[2] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
    call_ib1[3] = (uint32_t)(tsr_va >> 32);
    call_ib1[4] = pm4_hdr3(0x15u, 5u);
    call_ib1[5] = 322u; call_ib1[6] = 181u; call_ib1[7] = 1u; call_ib1[8] = 1u;

    /* chain_ib calls call_ib1 (bit 20 == 0 -> CALL, call_depth 0 -> 1) */
    {
        uint64_t ib1_va = (uint64_t)(uintptr_t)call_ib1;
        chain_ib[0] = pm4_hdr3(0x3Fu, 4u);
        chain_ib[1] = (uint32_t)(ib1_va & 0xFFFFFFFFull);
        chain_ib[2] = (uint32_t)((ib1_va >> 32) & 0xFFFFu);
        chain_ib[3] = 16u; /* CHAIN bit 20 == 0 -> CALL */
    }
    /* root_dcb chains to chain_ib (bit 20 == 1 -> CHAIN, call_depth stays 0!) */
    for (i = 0u; i < 512u; ++i) {
        root_dcb[i] = 0xFFFF1000u;
    }
    {
        uint64_t ch_va = (uint64_t)(uintptr_t)chain_ib;
        root_dcb[0] = pm4_hdr3(0x3Fu, 4u);
        root_dcb[1] = (uint32_t)(ch_va & 0xFFFFFFFFull);
        root_dcb[2] = (uint32_t)((ch_va >> 32) & 0xFFFFu);
        root_dcb[3] = 16u | (1u << 20); /* CHAIN bit 20 == 1 -> call_depth stays 0! */
    }
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.dcb_splice_depth == 1u);
    assert(g_probe_splice_last_in.dcb_splice_pkt == &call_ib1[4]);

    /* 3. Nested CALL IB1 -> CALL IB2 (call_depth == 2): probe detects cluster, STRICTLY REFUSES to splice! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;

    for (i = 0u; i < 64u; ++i) {
        call_ib1[i] = 0xFFFF1000u;
        call_ib2[i] = 0xFFFF1000u;
    }
    call_ib2[0] = pm4_hdr3(0x76u, 4u);
    call_ib2[1] = 0x0240u;
    call_ib2[2] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
    call_ib2[3] = (uint32_t)(tsr_va >> 32);
    call_ib2[4] = pm4_hdr3(0x15u, 5u);
    call_ib2[5] = 322u; call_ib2[6] = 181u; call_ib2[7] = 1u; call_ib2[8] = 1u;

    {
        uint64_t ib2_va = (uint64_t)(uintptr_t)call_ib2;
        uint64_t ib1_va = (uint64_t)(uintptr_t)call_ib1;
        call_ib1[0] = pm4_hdr3(0x3Fu, 4u);
        call_ib1[1] = (uint32_t)(ib2_va & 0xFFFFFFFFull);
        call_ib1[2] = (uint32_t)((ib2_va >> 32) & 0xFFFFu);
        call_ib1[3] = 16u; /* CALL -> call_depth 1 -> 2 */

        for (i = 0u; i < 512u; ++i) {
            root_dcb[i] = 0xFFFF1000u;
        }
        root_dcb[0] = pm4_hdr3(0x3Fu, 4u);
        root_dcb[1] = (uint32_t)(ib1_va & 0xFFFFFFFFull);
        root_dcb[2] = (uint32_t)((ib1_va >> 32) & 0xFFFFu);
        root_dcb[3] = 16u; /* CALL -> call_depth 0 -> 1 */
    }
    for (i = 0u; i < 5u; ++i) {
        assert(call_submit_dcb_desc(mock_submit_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 0u); /* IRONCLAD: call_depth >= 2 NEVER SPLICES! */

    nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] cluster 322x181 DCB:2") != NULL) {
            saw_d2_cl++;
        }
    }
    assert(saw_d2_cl == 1);

    opti_adapter_uninstall_active(&ctx);
    assert(mock_submit_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_zero_ini_dcb_ue5_tsr_auto_splice_and_ib_depth_guards\n");
}

/* =========================================================================
 * Test 32: PBZ Live ABI Fixes — Layout E_qpar / S_qdir, No 4x is_bytes
 *          Truncation, Type-2 NOPs, UE5 TSRHistory vs TSROutput UAV Tie-Break,
 *          DCB HDR vs ACB 0x32 Scoring/Logs, qstats, & IB-Chained DCB Sampling
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pbz_live_abi_eqpar_no_4x_trunc_type2_uav_tiebreak_and_qstats(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got   = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               mdcb_got  = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    uint64_t               acb_got   = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    uint64_t               macb_got  = (uint64_t)(uintptr_t)&fake_orig_submit_multi_acbs;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        uav_tbl[1024];
    static uint32_t        sdr32_tbl[1024];
    static uint32_t        hdr_tbl[1024];
    static uint32_t        part_tbl[1024];
    static uint32_t        tail_512[512];
    static uint32_t        acb_512[512];
    static uint32_t        dcb_sdr32[512];
    static uint32_t        dcb_uav[512];
    static uint32_t        small_ib_root[16];
    static uint32_t        chained_ib_512[512];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               ptrs[2];
    uint32_t               sizes[2];
    uint64_t               uav_va, sdr32_va, hdr_va, part_va, ib_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Table 1: UE5 TSRHistory SRV (0x1640000000) + TSROutput UAV (0x1650000000) same 3840x2160 0x24 */
    memset(uav_tbl, 0, sizeof(uav_tbl));
    make_gfx10_tsharp_sw(&uav_tbl[0u / 4u],   UINT64_C(0x1610000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&uav_tbl[64u / 4u],  UINT64_C(0x1620000000), 1920u, 1080u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&uav_tbl[128u / 4u], UINT64_C(0x1630000000), 1920u, 1080u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&uav_tbl[192u / 4u], UINT64_C(0x1640000000), 3840u, 2160u, 0x24u, 27u); /* TSRHistory SRV */
    make_gfx10_tsharp_sw(&uav_tbl[640u / 4u], UINT64_C(0x1650000000), 3840u, 2160u, 0x24u, 27u); /* TSROutput UAV */
    uav_va = (uint64_t)(uintptr_t)uav_tbl;

    /* Table 2: Non-HDR 0x32 cluster (like ACB/tonemap pass) */
    memset(sdr32_tbl, 0, sizeof(sdr32_tbl));
    make_gfx10_tsharp_sw(&sdr32_tbl[0u / 4u],   UINT64_C(0x1710000000), 2720u, 1532u, 0x32u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[64u / 4u],  UINT64_C(0x1720000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[128u / 4u], UINT64_C(0x1730000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[640u / 4u], UINT64_C(0x1740000000), 2720u, 1532u, 0x32u, 27u);
    sdr32_va = (uint64_t)(uintptr_t)sdr32_tbl;

    /* Table 3: Genuine DCB HDR 0x24 -> 0x47 4K TSR cluster */
    memset(hdr_tbl, 0, sizeof(hdr_tbl));
    make_gfx10_tsharp_sw(&hdr_tbl[0u / 4u],   UINT64_C(0x1810000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&hdr_tbl[64u / 4u],  UINT64_C(0x1820000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&hdr_tbl[128u / 4u], UINT64_C(0x1830000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&hdr_tbl[640u / 4u], UINT64_C(0x1840000000), 3840u, 2160u, 0x47u, 27u);
    hdr_va = (uint64_t)(uintptr_t)hdr_tbl;

    /* Table 4: Partial dispatch (Color + Depth only -> 0 clusters, triggers top_disp) */
    memset(part_tbl, 0, sizeof(part_tbl));
    make_gfx10_tsharp_sw(&part_tbl[0u / 4u],  UINT64_C(0x1910000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&part_tbl[64u / 4u], UINT64_C(0x1920000000), 2720u, 1532u, 0x16u, 27u);
    part_va = (uint64_t)(uintptr_t)part_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.on_frame_before             = cb_probe_splice_before;
    ctx.on_frame_after              = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&mdcb_got;
    ctx.agc_submit_acb_got_va       = (uint64_t)(uintptr_t)&acb_got;
    ctx.agc_submit_multi_acb_got_va = (uint64_t)(uintptr_t)&macb_got;
    ctx.shared_state                = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* (a) + (c): SubmitMultiAcbs Layout E_qpar (queue_id=0x20, ptrs, sizes_dw, count=1)
     *            with Type-2 NOP (0x80000000) at word 0 & stack residual 82761 in ptrs[1]
     *            MUST beat B16, log lay=E_qpar + a3=0x1, walk the ACB, and NEVER splice! */
    for (i = 0u; i < 512u; ++i) {
        acb_512[i] = 0xFFFF1000u;
    }
    acb_512[0] = 0x80000000u; /* Type-2 NOP header! */
    acb_512[1] = pm4_hdr3(0x76u, 4u); acb_512[2] = 0x0240u;
    acb_512[3] = (uint32_t)(sdr32_va & 0xFFFFFFFFull); acb_512[4] = (uint32_t)(sdr32_va >> 32);
    acb_512[5] = pm4_hdr3(0x15u, 5u); acb_512[6] = 322u; acb_512[7] = 181u; acb_512[8] = 1u; acb_512[9] = 1u;
    /* Second 0x32 cluster inside the same ACB to prove even 2 ACB 0x32 clusters cannot beat 1 DCB HDR! */
    acb_512[10] = pm4_hdr3(0x15u, 5u); acb_512[11] = 322u; acb_512[12] = 181u; acb_512[13] = 1u; acb_512[14] = 1u;

    ptrs[0]  = (uint64_t)(uintptr_t)acb_512;
    ptrs[1]  = UINT64_C(82761); /* Exact PBZ RHIThread stack residual that used to fool B16! */
    sizes[0] = 512u;
    sizes[1] = 0u;

    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(((MultiFn)(uintptr_t)macb_got)(0x20u,
                                              (uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u) == INT64_C(0x77BB5678));
    }
    assert(g_probe_splice_after_calls == 0u); /* IRONCLAD: ACB NEVER SPLICES! */

    /* Single SubmitAcb S_qdir (queue_id=0x20, words_va, size_dw=512) */
    assert(((MultiFn)(uintptr_t)acb_got)(0x20u,
                                         (uint64_t)(uintptr_t)acb_512,
                                         512u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    assert(g_probe_splice_after_calls == 0u);

    {
        int saw_eqpar = 0, saw_sqdir = 0, saw_acb_32 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "multi_acb:") != NULL &&
                strstr(logs[li], "a3=0x1") != NULL &&
                strstr(logs[li], "lay=E_qpar n=1 wc0=512 w0=0x80000000") != NULL &&
                strstr(logs[li], "a2d=0x200") != NULL) {
                saw_eqpar++;
            }
            if (strstr(logs[li], "acb:") != NULL &&
                strstr(logs[li], "lay=S_qdir n=1 wc0=512 w0=0x80000000") != NULL) {
                saw_sqdir++;
            }
            if (strstr(logs[li], "[autodetect] cluster 322x181 ACB:0") != NULL &&
                strstr(logs[li], "(0x32)") != NULL) {
                saw_acb_32++;
            }
        }
        assert(saw_eqpar == 1 && saw_sqdir == 1 && saw_acb_32 == 1);
    }

    /* (b) + (c): 4-aligned 512-dword DCB via SubmitMultiDcbs (D_par) with Type-2 NOP at word 0
     *            and TSR dispatch at words 400..408 (well past 512>>2 = 128!) MUST NOT be truncated 4x! */
    for (i = 0u; i < 512u; ++i) {
        tail_512[i] = 0xFFFF1000u;
    }
    tail_512[0]   = 0x80000000u; /* Type-2 NOP */
    tail_512[400] = pm4_hdr3(0x76u, 4u); tail_512[401] = 0x0240u;
    tail_512[402] = (uint32_t)(hdr_va & 0xFFFFFFFFull); tail_512[403] = (uint32_t)(hdr_va >> 32);
    tail_512[404] = pm4_hdr3(0x15u, 5u); tail_512[405] = 480u; tail_512[406] = 270u;
    tail_512[407] = 1u; tail_512[408] = 1u;

    /* (e): First submit a DCB 0x32 cluster, THEN submit the tail_512 DCB HDR (0x24/0x47) cluster!
     *      Verify DCB HDR beats BOTH ACB 0x32 (x2 clusters!) and DCB 0x32 in best_score AND emits
     *      separate ACB, DCB(0x32), and DCB-HDR(0x24/0x47) cluster log lines! */
    for (i = 0u; i < 512u; ++i) {
        dcb_sdr32[i] = 0xFFFF1000u;
    }
    dcb_sdr32[0] = pm4_hdr3(0x76u, 4u); dcb_sdr32[1] = 0x0240u;
    dcb_sdr32[2] = (uint32_t)(sdr32_va & 0xFFFFFFFFull); dcb_sdr32[3] = (uint32_t)(sdr32_va >> 32);
    dcb_sdr32[4] = pm4_hdr3(0x15u, 5u); dcb_sdr32[5] = 322u; dcb_sdr32[6] = 181u; dcb_sdr32[7] = 1u; dcb_sdr32[8] = 1u;

    desc.words      = dcb_sdr32;
    desc.word_count = 512u;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);

    ptrs[0]  = (uint64_t)(uintptr_t)tail_512;
    sizes[0] = 512u; /* 4-aligned dword count! Must stay wc0=512 (NOT 128!) */
    assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                          (uint64_t)(uintptr_t)sizes,
                                          1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x47)") != NULL);

    {
        int saw_mdcb_512 = 0, saw_dcb_32 = 0, saw_dcb_hdr = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "multi_dcb:") != NULL &&
                strstr(logs[li], "lay=D_par n=1 wc0=512 w0=0x80000000") != NULL) {
                saw_mdcb_512++;
            }
            if (strstr(logs[li], "[autodetect] cluster 322x181 DCB:0") != NULL &&
                strstr(logs[li], "(0x32)") != NULL) {
                saw_dcb_32++;
            }
            if (strstr(logs[li], "[autodetect] cluster 480x270 DCB:0") != NULL &&
                strstr(logs[li], "c=2720x1532(0x24)") != NULL &&
                strstr(logs[li], "o=3840x2160(0x47)") != NULL) {
                saw_dcb_hdr++;
            }
        }
        assert(saw_mdcb_512 == 1 && saw_dcb_32 == 1 && saw_dcb_hdr == 1);
    }

    /* (d): UE5 TSRHistory SRV (0x1640000000) + TSROutput UAV (0x1650000000) tie-break:
     *      OPTI_ROLE_OUTPUT MUST pick the later UAV (0x1650000000) in BOTH cluster log AND splice! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    for (i = 0u; i < 512u; ++i) {
        dcb_uav[i] = 0xFFFF1000u;
    }
    dcb_uav[0] = pm4_hdr3(0x76u, 4u); dcb_uav[1] = 0x0240u;
    dcb_uav[2] = (uint32_t)(uav_va & 0xFFFFFFFFull); dcb_uav[3] = (uint32_t)(uav_va >> 32);
    dcb_uav[4] = pm4_hdr3(0x15u, 5u); dcb_uav[5] = 480u; dcb_uav[6] = 270u; dcb_uav[7] = 1u; dcb_uav[8] = 1u;

    desc.words      = dcb_uav;
    desc.word_count = 512u;
    desc._pad       = 0u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 1u);
    {
        uint64_t out_base = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                             (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
        assert(out_base == UINT64_C(0x1650000000)); /* Later TSROutput UAV, NOT TSRHistory 0x1640000000! */
    }
    {
        int saw_uav_cl = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] cluster 480x270 DCB:0") != NULL &&
                strstr(logs[li], "o=3840x2160(0x24)@1650000000") != NULL) {
                saw_uav_cl++;
            }
        }
        assert(saw_uav_cl == 1);
    }

    /* (f) + qstats: Small (< 256 words) IB-chaining DCBs MUST NOT starve (1..64 + mod 7),
     *               MUST count as large via words_walked >= 256, unlock top_disp q=DCB,
     *               and emit 1-time [autodetect] qstats: once total submits >= 128! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);

    for (i = 0u; i < 512u; ++i) {
        chained_ib_512[i] = 0xFFFF1000u;
    }
    chained_ib_512[0] = pm4_hdr3(0x76u, 4u); chained_ib_512[1] = 0x0240u;
    chained_ib_512[2] = (uint32_t)(part_va & 0xFFFFFFFFull); chained_ib_512[3] = (uint32_t)(part_va >> 32);
    chained_ib_512[4] = pm4_hdr3(0x15u, 5u); chained_ib_512[5] = 322u; chained_ib_512[6] = 181u;
    chained_ib_512[7] = 1u; chained_ib_512[8] = 1u;

    for (i = 0u; i < 16u; ++i) {
        small_ib_root[i] = 0xFFFF1000u;
    }
    ib_va             = (uint64_t)(uintptr_t)chained_ib_512;
    small_ib_root[12] = pm4_hdr3(0x3Fu, 4u);
    small_ib_root[13] = (uint32_t)(ib_va & 0xFFFFFFFFull);
    small_ib_root[14] = (uint32_t)((ib_va >> 32) & 0xFFFFu);
    small_ib_root[15] = 512u | (1u << 20); /* Tail CHAIN bit 20 == 1 -> d=0, words_walked = 16 + 512 = 528 */

    desc.words      = small_ib_root;
    desc.word_count = 16u; /* < 256 root word_count! */
    desc._pad       = 0u;
    for (i = 0u; i < 70u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    /* Submits 1..16 + backoff sample at 64 (16 misses -> every 64th) == 17 dispatches walked! */
    assert(diag.dcb_dispatches_seen == 17u);

    /* Push past 128 submits (to 150, crossing 128) so 1-time qstats fires cleanly */
    for (i = 0u; i < 80u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        int saw_td_dcb = 0, saw_qstats = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] top_disp q=DCB 322x181 d=0") != NULL &&
                strstr(logs[li], "2720x1532(0x24)") != NULL) {
                saw_td_dcb++;
            }
            if (strstr(logs[li], "[autodetect] qstats: dcb=s") != NULL &&
                strstr(logs[li], "/w528/") != NULL &&
                strstr(logs[li], " acb=s0/l0/w0/d0/c0") != NULL) {
                saw_qstats++;
            }
        }
        assert(saw_td_dcb == 1 && saw_qstats == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_pbz_live_abi_eqpar_no_4x_trunc_type2_uav_tiebreak_and_qstats\n");
}

/* =========================================================================
 * Test 33: Multi-Pass UE5 TSR Same-DCB Sticky Depth/MV Inheritance, 103-Word
 *          IB-Chained Fast-Path Refresh, 0x24 UAV vs 0x47 History Parity,
 *          16x16/32x8 Active-Rect Guard, Non-Upscale Rejection, & hdr_disp Log
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_ue5_multipass_sticky_depth_mv_103w_ib_fastpath_and_hdr_disp(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               mdcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        dilate_tbl[1024];
    static uint32_t        tsr_hist_tbl[1024];
    static uint32_t        tsr_dirmv_tbl[1024];
    static uint32_t        bloom_tbl[1024];
    static uint32_t        root_103[103];
    static uint32_t        main_ib[512];
    static uint32_t        no_pass1_ib[512];
    static uint32_t        bloom_ib[512];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    uint64_t               ptrs[1];
    uint32_t               sizes[1];
    uint64_t               dil_va, tsr_va, dirmv_va, bloom_va, ib_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Pass 1 table (TSRDilateVelocityCS @ 340x192): SceneDepth (0x16) + GBufferVelocity (0x41) */
    memset(dilate_tbl, 0, sizeof(dilate_tbl));
    make_gfx10_tsharp_sw(&dilate_tbl[0u / 4u],  UINT64_C(0x1A10000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&dilate_tbl[64u / 4u], UINT64_C(0x1A20000000), 2720u, 1532u, 0x41u, 27u);
    dil_va = (uint64_t)(uintptr_t)dilate_tbl;

    /* Pass 2 table (TSRUpdateHistoryCS @ 240x135 16x16): NO 0x16 Depth, NO direct MV!
     * Includes half-res 1360x766 (0x24), full 2720x1532 SceneColor (0x24),
     * earlier 3840x2160 TSRHistory SRV (0x47), and later 3840x2160 TSROutput UAV (0x24)! */
    memset(tsr_hist_tbl, 0, sizeof(tsr_hist_tbl));
    make_gfx10_tsharp_sw(&tsr_hist_tbl[0u / 4u],   UINT64_C(0x1B00000000), 1360u,  766u, 0x24u, 27u); /* Half-res decoy */
    make_gfx10_tsharp_sw(&tsr_hist_tbl[64u / 4u],  UINT64_C(0x1B10000000), 2720u, 1532u, 0x24u, 27u); /* SceneColor */
    make_gfx10_tsharp_sw(&tsr_hist_tbl[128u / 4u], UINT64_C(0x1B20000000), 3840u, 2160u, 0x47u, 27u); /* TSRHistory SRV */
    make_gfx10_tsharp_sw(&tsr_hist_tbl[640u / 4u], UINT64_C(0x1B30000000), 3840u, 2160u, 0x24u, 27u); /* TSROutput UAV */
    tsr_va = (uint64_t)(uintptr_t)tsr_hist_tbl;

    /* Variant table: direct 0x17 DilatedVelocity + sticky Depth (inh=1) for 32x8 wave tiles (120x270) */
    memset(tsr_dirmv_tbl, 0, sizeof(tsr_dirmv_tbl));
    make_gfx10_tsharp_sw(&tsr_dirmv_tbl[0u / 4u],   UINT64_C(0x1C10000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tsr_dirmv_tbl[64u / 4u],  UINT64_C(0x1C20000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tsr_dirmv_tbl[640u / 4u], UINT64_C(0x1C30000000), 3840u, 2160u, 0x47u, 27u);
    dirmv_va = (uint64_t)(uintptr_t)tsr_dirmv_tbl;

    /* Same-res Bloom/Lumen table (2720x1532 0x24 -> 2720x1532 0x47, NO Depth/MV): MUST NOT upscale-inherit! */
    memset(bloom_tbl, 0, sizeof(bloom_tbl));
    make_gfx10_tsharp_sw(&bloom_tbl[0u / 4u],   UINT64_C(0x1D10000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&bloom_tbl[640u / 4u], UINT64_C(0x1D20000000), 2720u, 1532u, 0x47u, 27u);
    bloom_va = (uint64_t)(uintptr_t)bloom_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.on_frame_before             = cb_probe_splice_before;
    ctx.on_frame_after              = cb_probe_splice_after;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&mdcb_got;
    ctx.shared_state                = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Build 512-word gameplay IB: Pass 1 (340x192 DilateVelocity) -> Pass 2 (240x135 16x16 TSRUpdateHistory) */
    for (i = 0u; i < 512u; ++i) {
        main_ib[i] = 0xFFFF1000u;
    }
    main_ib[0]  = pm4_hdr3(0x76u, 4u); main_ib[1]  = 0x0240u;
    main_ib[2]  = (uint32_t)(dil_va & 0xFFFFFFFFull); main_ib[3]  = (uint32_t)(dil_va >> 32);
    main_ib[4]  = pm4_hdr3(0x15u, 5u); main_ib[5]  = 340u; main_ib[6]  = 192u; main_ib[7] = 1u; main_ib[8] = 1u;
    main_ib[20] = pm4_hdr3(0x76u, 4u); main_ib[21] = 0x0240u;
    main_ib[22] = (uint32_t)(tsr_va & 0xFFFFFFFFull); main_ib[23] = (uint32_t)(tsr_va >> 32);
    main_ib[24] = pm4_hdr3(0x15u, 5u); main_ib[25] = 240u; main_ib[26] = 135u; main_ib[27] = 1u; main_ib[28] = 1u;

    /* 103-word root DCB (exact PBZ live w=103 < 256!) chaining into main_ib via CHAIN bit 20 */
    for (i = 0u; i < 103u; ++i) {
        root_103[i] = 0xFFFF1000u;
    }
    ib_va       = (uint64_t)(uintptr_t)main_ib;
    root_103[0] = pm4_hdr3(0x3Fu, 4u);
    root_103[1] = (uint32_t)(ib_va & 0xFFFFFFFFull);
    root_103[2] = (uint32_t)((ib_va >> 32) & 0xFFFFu);
    root_103[3] = 512u | (1u << 20); /* CHAIN bit 20 == 1 -> call_depth == 0 */

    ptrs[0]  = (uint64_t)(uintptr_t)root_103;
    sizes[0] = 103u;

    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    /* 1. Frames 1..3: 3-hit arming on inherited sticky Depth+MV, verifying 0x24 UAV & no 16x16 mis-crop! */
    for (i = 0u; i < 3u; ++i) {
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    }
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.dcb_splice_pkt == &main_ib[24]);
    assert(g_probe_splice_last_in.dcb_splice_depth == 0u);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
    {
        uint64_t col_b = (((uint64_t)(g_probe_splice_last_in.color.words[1] & 0xFFu) << 32) |
                          (uint64_t)g_probe_splice_last_in.color.words[0]) << 8;
        uint64_t dep_b = (((uint64_t)(g_probe_splice_last_in.depth.words[1] & 0xFFu) << 32) |
                          (uint64_t)g_probe_splice_last_in.depth.words[0]) << 8;
        uint64_t mv_b  = (((uint64_t)(g_probe_splice_last_in.motion_vectors.words[1] & 0xFFu) << 32) |
                          (uint64_t)g_probe_splice_last_in.motion_vectors.words[0]) << 8;
        uint64_t out_b = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                          (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
        assert(col_b == UINT64_C(0x1B10000000)); /* Full 2720x1532 SceneColor, NOT 1360x766 decoy! */
        assert(dep_b == UINT64_C(0x1A10000000)); /* Inherited same-DCB SceneDepth! */
        assert(mv_b  == UINT64_C(0x1A20000000)); /* Inherited same-DCB GBufferVelocity! */
        assert(out_b == UINT64_C(0x1B30000000)); /* Later 0x24 TSROutput UAV beats earlier 0x47 History SRV! */
    }
    {
        int saw_armed = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 240x135 2720x1532->3840x2160 mv=0x41 d=0 inh=3") != NULL) {
                saw_armed++;
            }
        }
        assert(saw_armed == 1);
    }

    /* 2. Frames 4..20 (well into fast-path on 103-word root DCB!): rotate RDG Depth & MV base addrs!
     *    Fast-path MUST run on 103-word DCB, refresh sticky Depth/MV to Frame-N addrs, & splice every frame! */
    for (i = 0u; i < 17u; ++i) {
        uint64_t rot_dep = UINT64_C(0x1E00000000) + ((uint64_t)i << 24);
        uint64_t rot_mv  = UINT64_C(0x1F00000000) + ((uint64_t)i << 24);
        make_gfx10_tsharp_sw(&dilate_tbl[0u / 4u],  rot_dep, 2720u, 1532u, 0x16u, 27u);
        make_gfx10_tsharp_sw(&dilate_tbl[64u / 4u], rot_mv,  2720u, 1532u, 0x41u, 27u);

        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
        assert(g_probe_splice_after_calls == 2u + i);
        {
            uint64_t dep_b = (((uint64_t)(g_probe_splice_last_in.depth.words[1] & 0xFFu) << 32) |
                              (uint64_t)g_probe_splice_last_in.depth.words[0]) << 8;
            uint64_t mv_b  = (((uint64_t)(g_probe_splice_last_in.motion_vectors.words[1] & 0xFFu) << 32) |
                              (uint64_t)g_probe_splice_last_in.motion_vectors.words[0]) << 8;
            assert(dep_b == rot_dep); /* Fresh Frame-N Depth, NEVER stale Frame 3 address! */
            assert(mv_b  == rot_mv);  /* Fresh Frame-N MV, NEVER stale Frame 3 address! */
        }
    }

    /* 3. Fail-closed if Pass 1 (DilateVelocity) did NOT run on this DCB -> MUST NOT splice! */
    for (i = 0u; i < 512u; ++i) {
        no_pass1_ib[i] = 0xFFFF1000u;
    }
    no_pass1_ib[20] = pm4_hdr3(0x76u, 4u); no_pass1_ib[21] = 0x0240u;
    no_pass1_ib[22] = (uint32_t)(tsr_va & 0xFFFFFFFFull); no_pass1_ib[23] = (uint32_t)(tsr_va >> 32);
    no_pass1_ib[24] = pm4_hdr3(0x15u, 5u); no_pass1_ib[25] = 240u; no_pass1_ib[26] = 135u;
    no_pass1_ib[27] = 1u; no_pass1_ib[28] = 1u;

    ib_va       = (uint64_t)(uintptr_t)no_pass1_ib;
    root_103[1] = (uint32_t)(ib_va & 0xFFFFFFFFull);
    root_103[2] = (uint32_t)((ib_va >> 32) & 0xFFFFu);
    assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                          (uint64_t)(uintptr_t)sizes,
                                          1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    assert(g_probe_splice_after_calls == 18u); /* Unchanged — failed closed cleanly! */

    /* 4. 32x8 rectangular tile (120x270 -> 3840x2160) with direct 0x17 MV + sticky Depth (inh=1) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    make_gfx10_tsharp_sw(&dilate_tbl[0u / 4u],  UINT64_C(0x1A10000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&dilate_tbl[64u / 4u], UINT64_C(0x1A20000000), 2720u, 1532u, 0x41u, 27u);
    main_ib[22] = (uint32_t)(dirmv_va & 0xFFFFFFFFull); main_ib[23] = (uint32_t)(dirmv_va >> 32);
    main_ib[25] = 120u; main_ib[26] = 270u; /* 120*32=3840, 270*8=2160 (32x8 tile!) */
    ib_va       = (uint64_t)(uintptr_t)main_ib;
    root_103[1] = (uint32_t)(ib_va & 0xFFFFFFFFull);
    root_103[2] = (uint32_t)((ib_va >> 32) & 0xFFFFu);

    for (i = 0u; i < 3u; ++i) {
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    }
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    {
        int saw_32x8_inh1 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 120x270 2720x1532->3840x2160 mv=0x17 d=0 inh=1") != NULL) {
                saw_32x8_inh1++;
            }
        }
        assert(saw_32x8_inh1 == 1);
    }

    /* 5. Bloom / Lumen same-res (2720x1532 -> 2720x1532) pass MUST NOT trigger sticky inheritance,
     *    AND after >= 64 DCB dispatches with 0 DCB-HDR clusters, emits 1-time hdr_disp forensic log! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;

    for (i = 0u; i < 512u; ++i) {
        bloom_ib[i] = 0xFFFF1000u;
    }
    bloom_ib[0]  = pm4_hdr3(0x76u, 4u); bloom_ib[1]  = 0x0240u;
    bloom_ib[2]  = (uint32_t)(dil_va & 0xFFFFFFFFull); bloom_ib[3]  = (uint32_t)(dil_va >> 32);
    bloom_ib[4]  = pm4_hdr3(0x15u, 5u); bloom_ib[5]  = 340u; bloom_ib[6]  = 192u; bloom_ib[7] = 1u; bloom_ib[8] = 1u;
    bloom_ib[20] = pm4_hdr3(0x76u, 4u); bloom_ib[21] = 0x0240u;
    bloom_ib[22] = (uint32_t)(bloom_va & 0xFFFFFFFFull); bloom_ib[23] = (uint32_t)(bloom_va >> 32);
    bloom_ib[24] = pm4_hdr3(0x15u, 5u); bloom_ib[25] = 340u; bloom_ib[26] = 192u; bloom_ib[27] = 1u; bloom_ib[28] = 1u;
    bloom_ib[40] = pm4_hdr3(0x15u, 5u); bloom_ib[41] = 340u; bloom_ib[42] = 192u; bloom_ib[43] = 1u; bloom_ib[44] = 1u;
    bloom_ib[50] = pm4_hdr3(0x15u, 5u); bloom_ib[51] = 340u; bloom_ib[52] = 192u; bloom_ib[53] = 1u; bloom_ib[54] = 1u;

    ib_va       = (uint64_t)(uintptr_t)bloom_ib;
    root_103[1] = (uint32_t)(ib_va & 0xFFFFFFFFull);
    root_103[2] = (uint32_t)((ib_va >> 32) & 0xFFFFu);

    for (i = 0u; i < 40u; ++i) { /* 17 sampled submits * 4 dispatches = 68 >= 64 DCB dispatches! */
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs,
                                              (uint64_t)(uintptr_t)sizes,
                                              1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);

    {
        int saw_hdr_disp = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_disp DCB 340x192 d=0 cands=") != NULL &&
                strstr(logs[li], "2720x1532(0x24)") != NULL &&
                strstr(logs[li], "2720x1532(0x47)") != NULL) {
                saw_hdr_disp++;
            }
        }
        assert(saw_hdr_disp == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_ue5_multipass_sticky_depth_mv_103w_ib_fastpath_and_hdr_disp\n");
}

/* =========================================================================
 * Test 34: 2048-Table / 4096-Seen Live Budget (600+ Tables Before Tail TSR)
 *          & Non-Silent hdr_disp DCB none + Gameplay Upgrade + top_disp q=DCB
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_ue5_2048_table_budget_tail_tsr_and_hdr_disp_none_upgrade(void) {
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static OptiProbeResult probe_res;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        dummy_tbls[728][8]; /* 600 unique 32B tables + 128*32=4096B ASan tail pad */
    static uint32_t        tsr_tbl[1024];
    static uint32_t        sdr32_tbl[1024];
    static uint32_t        hdr2_tbl[1024];
    static uint32_t        big_dcb[6000];
    static uint32_t        sdr32_dcb[32];
    static uint32_t        hdr2_dcb[32];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tsr_va, sdr32_va, hdr2_va;
    uint32_t               i, w;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(dummy_tbls, 0, sizeof(dummy_tbls));
    memset(tsr_tbl, 0, sizeof(tsr_tbl));
    make_gfx10_tsharp_sw(&tsr_tbl[0u / 4u],   UINT64_C(0x2110000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[64u / 4u],  UINT64_C(0x2120000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[128u / 4u], UINT64_C(0x2130000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tsr_tbl[640u / 4u], UINT64_C(0x2140000000), 3840u, 2160u, 0x47u, 27u);
    tsr_va = (uint64_t)(uintptr_t)tsr_tbl;

    /* Non-HDR 0x32 cluster table (0 true-HDR T#s!) */
    memset(sdr32_tbl, 0, sizeof(sdr32_tbl));
    make_gfx10_tsharp_sw(&sdr32_tbl[0u / 4u],   UINT64_C(0x2210000000), 1920u, 1080u, 0x32u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[64u / 4u],  UINT64_C(0x2220000000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[128u / 4u], UINT64_C(0x2230000000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&sdr32_tbl[640u / 4u], UINT64_C(0x2240000000), 3840u, 2160u, 0x32u, 27u);
    sdr32_va = (uint64_t)(uintptr_t)sdr32_tbl;

    /* 2-HDR gameplay dispatch (no Depth/MV -> 0 HDR clusters, upgrades hdr_disp[0]) */
    memset(hdr2_tbl, 0, sizeof(hdr2_tbl));
    make_gfx10_tsharp_sw(&hdr2_tbl[0u / 4u],   UINT64_C(0x2310000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&hdr2_tbl[640u / 4u], UINT64_C(0x2320000000), 2720u, 1532u, 0x47u, 27u);
    hdr2_va = (uint64_t)(uintptr_t)hdr2_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* 1. 600 unique descriptor tables (> old 512 budget!) BEFORE TSR at the DCB tail! */
    w = 0u;
    for (i = 0u; i < 600u; ++i) {
        uint64_t dva = (uint64_t)(uintptr_t)&dummy_tbls[i][0];
        big_dcb[w++] = pm4_hdr3(0x76u, 4u);
        big_dcb[w++] = 0x0240u;
        big_dcb[w++] = (uint32_t)(dva & 0xFFFFFFFFull);
        big_dcb[w++] = (uint32_t)(dva >> 32);
        big_dcb[w++] = pm4_hdr3(0x15u, 5u);
        big_dcb[w++] = 160u;
        big_dcb[w++] = 90u;
        big_dcb[w++] = 1u;
        big_dcb[w++] = 1u;
    }
    /* Dispatch #601 at DCB tail: genuine HDR TSR cluster */
    big_dcb[w++] = pm4_hdr3(0x76u, 4u);
    big_dcb[w++] = 0x0240u;
    big_dcb[w++] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
    big_dcb[w++] = (uint32_t)(tsr_va >> 32);
    big_dcb[w++] = pm4_hdr3(0x15u, 5u);
    big_dcb[w++] = 480u;
    big_dcb[w++] = 270u;
    big_dcb[w++] = 1u;
    big_dcb[w++] = 1u;

    desc.words      = big_dcb;
    desc.word_count = w;
    desc._pad       = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x47)") != NULL);

    memset(&probe_res, 0, sizeof(probe_res));
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(opti_adapter_get_probe_result(&ctx, &probe_res) == 0);
    assert(probe_res.total_tables >= 601u);
    assert(probe_res.truncated == 0u);

    /* 2. 64+ DCB dispatches with 0 true-HDR T#s (even with 0x32 clusters!):
     *    - top_disp q=DCB is NOT suppressed by 0x32 cluster
     *    - hdr_disp DCB none (tbl=... trunc=0) logs once (never silent!)
     *    - Later 2-HDR gameplay dispatch triggers the 1-time upgrade hdr_disp log! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);

    for (i = 0u; i < 32u; ++i) {
        sdr32_dcb[i] = 0xFFFF1000u;
        hdr2_dcb[i]  = 0xFFFF1000u;
    }
    sdr32_dcb[0] = pm4_hdr3(0x76u, 4u); sdr32_dcb[1] = 0x0240u;
    sdr32_dcb[2] = (uint32_t)(sdr32_va & 0xFFFFFFFFull); sdr32_dcb[3] = (uint32_t)(sdr32_va >> 32);
    sdr32_dcb[4]  = pm4_hdr3(0x15u, 5u); sdr32_dcb[5]  = 480u; sdr32_dcb[6]  = 270u; sdr32_dcb[7]  = 1u; sdr32_dcb[8]  = 1u;
    sdr32_dcb[9]  = pm4_hdr3(0x15u, 5u); sdr32_dcb[10] = 480u; sdr32_dcb[11] = 270u; sdr32_dcb[12] = 1u; sdr32_dcb[13] = 1u;
    sdr32_dcb[14] = pm4_hdr3(0x15u, 5u); sdr32_dcb[15] = 480u; sdr32_dcb[16] = 270u; sdr32_dcb[17] = 1u; sdr32_dcb[18] = 1u;
    sdr32_dcb[19] = pm4_hdr3(0x15u, 5u); sdr32_dcb[20] = 480u; sdr32_dcb[21] = 270u; sdr32_dcb[22] = 1u; sdr32_dcb[23] = 1u;

    hdr2_dcb[0]  = pm4_hdr3(0x76u, 4u); hdr2_dcb[1]  = 0x0240u;
    hdr2_dcb[2]  = (uint32_t)(hdr2_va & 0xFFFFFFFFull); hdr2_dcb[3]  = (uint32_t)(hdr2_va >> 32);
    hdr2_dcb[4]  = pm4_hdr3(0x15u, 5u); hdr2_dcb[5]  = 340u; hdr2_dcb[6]  = 192u; hdr2_dcb[7] = 1u; hdr2_dcb[8] = 1u;

    desc.words      = sdr32_dcb;
    desc.word_count = 32u;
    for (i = 0u; i < 64u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }

    /* Now arrive in gameplay with 2-HDR dispatch (sampled at submit #128 under 1-in-64 backoff) */
    desc.words      = hdr2_dcb;
    desc.word_count = 32u;
    for (i = 0u; i < 64u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }

    {
        int saw_none = 0, saw_upg = 0, saw_td_dcb = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_disp DCB none (tbl=1 trunc=0)") != NULL) {
                saw_none++;
            }
            if (strstr(logs[li], "[autodetect] hdr_disp DCB 340x192 d=0 cands=") != NULL &&
                strstr(logs[li], "2720x1532(0x24)") != NULL &&
                strstr(logs[li], "2720x1532(0x47)") != NULL) {
                saw_upg++;
            }
            if (strstr(logs[li], "[autodetect] top_disp q=DCB 480x270 d=0") != NULL) {
                saw_td_dcb++;
            }
        }
        assert(saw_none == 1 && saw_upg == 1 && saw_td_dcb == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_ue5_2048_table_budget_tail_tsr_and_hdr_disp_none_upgrade\n");
}

/* =========================================================================
 * Test 35: RDNA2 SH Opcodes (0x9B/0x77/0x63 Contiguous), 1-Level Nested SRT
 *          + Fast-Path Refresh, Masked V# Ptr + Inline 8-Dword T#, & cs_diag
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_rdna2_sh_opcodes_nested_srt_inline_tsharp_masked_ptr_and_cs_diag(void) {
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        full_tsr_tbl[1024];
    static uint32_t        root_srt[1024];
    static uint32_t        sub_srt_a[256];
    static uint32_t        sub_srt_b[256];
    static uint32_t        cdm_tbl[1024];
    static uint32_t        ps_hdr_tbl[1024];
    static uint32_t        sh63_buf[8];
    static uint8_t         sony_pair_tbl[16u * 8u];
    static uint32_t        dcb_buf[64];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               full_va, root_va, sub_a_va, sub_b_va, cdm_va, ps_va, sh63_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Full 4-role HDR TSR table */
    memset(full_tsr_tbl, 0, sizeof(full_tsr_tbl));
    make_gfx10_tsharp_sw(&full_tsr_tbl[0u / 4u],   UINT64_C(0x2410000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&full_tsr_tbl[64u / 4u],  UINT64_C(0x2420000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&full_tsr_tbl[128u / 4u], UINT64_C(0x2430000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&full_tsr_tbl[640u / 4u], UINT64_C(0x2440000000), 3840u, 2160u, 0x47u, 27u);
    full_va = (uint64_t)(uintptr_t)full_tsr_tbl;

    /* 2-level nested SRT: root_srt has Color+Depth + 64-bit sub-table ptr at offset 256 */
    memset(root_srt, 0, sizeof(root_srt));
    memset(sub_srt_a, 0, sizeof(sub_srt_a));
    memset(sub_srt_b, 0, sizeof(sub_srt_b));
    make_gfx10_tsharp_sw(&root_srt[0u / 4u],   UINT64_C(0x2510000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&root_srt[64u / 4u],  UINT64_C(0x2520000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sub_srt_a[0u / 4u],  UINT64_C(0x2530000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&sub_srt_a[64u / 4u], UINT64_C(0x2540000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&sub_srt_b[0u / 4u],  UINT64_C(0x2550000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&sub_srt_b[64u / 4u], UINT64_C(0x2560000000), 3840u, 2160u, 0x47u, 27u);
    root_va  = (uint64_t)(uintptr_t)root_srt;
    sub_a_va = (uint64_t)(uintptr_t)sub_srt_a;
    sub_b_va = (uint64_t)(uintptr_t)sub_srt_b;
    memcpy(&root_srt[256u / 4u], &sub_a_va, sizeof(sub_a_va));

    /* Color + Depth + MV table (Output provided inline in CS_UD[0..7]!) */
    memset(cdm_tbl, 0, sizeof(cdm_tbl));
    make_gfx10_tsharp_sw(&cdm_tbl[0u / 4u],   UINT64_C(0x2610000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&cdm_tbl[64u / 4u],  UINT64_C(0x2620000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&cdm_tbl[128u / 4u], UINT64_C(0x2630000000), 2720u, 1532u, 0x17u, 27u);
    cdm_va = (uint64_t)(uintptr_t)cdm_tbl;

    /* PS_UD table with 2 true-HDR T#s (counted in cs_diag ps=, NEVER feeds compute clusters!) */
    memset(ps_hdr_tbl, 0, sizeof(ps_hdr_tbl));
    make_gfx10_tsharp_sw(&ps_hdr_tbl[0u / 4u],  UINT64_C(0x2710000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&ps_hdr_tbl[64u / 4u], UINT64_C(0x2720000000), 3840u, 2160u, 0x47u, 27u);
    ps_va = (uint64_t)(uintptr_t)ps_hdr_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* 1. PKT3_SET_SH_REG_INDEX (0x9B) */
    for (i = 0u; i < 64u; ++i) { dcb_buf[i] = 0xFFFF1000u; }
    dcb_buf[0] = pm4_hdr3(0x9Bu, 4u); dcb_buf[1] = 0x0240u;
    dcb_buf[2] = (uint32_t)(full_va & 0xFFFFFFFFull); dcb_buf[3] = (uint32_t)(full_va >> 32);
    dcb_buf[4] = pm4_hdr3(0x15u, 5u); dcb_buf[5] = 480u; dcb_buf[6] = 270u; dcb_buf[7] = 1u; dcb_buf[8] = 1u;
    desc.words = dcb_buf; desc.word_count = 64u; desc._pad = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0 && diag.dcb_clusters_found == 1u);

    /* 2. PKT3_SET_SH_REG_OFFSET (0x77) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    dcb_buf[0] = pm4_hdr3(0x77u, 4u); dcb_buf[1] = 0x0240u;
    dcb_buf[2] = (uint32_t)(full_va & 0xFFFFFFFFull); dcb_buf[3] = (uint32_t)(full_va >> 32);
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0 && diag.dcb_clusters_found == 1u);

    /* 3. PKT3_LOAD_SH_REG_INDEX (0x63) contiguous GFX10 dword load (bit 31 == 0) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    memset(sh63_buf, 0, sizeof(sh63_buf));
    sh63_buf[0] = (uint32_t)(full_va & 0xFFFFFFFFull);
    sh63_buf[1] = (uint32_t)(full_va >> 32);
    sh63_va     = (uint64_t)(uintptr_t)sh63_buf;
    for (i = 0u; i < 64u; ++i) { dcb_buf[i] = 0xFFFF1000u; }
    dcb_buf[0] = pm4_hdr3(0x63u, 5u);
    dcb_buf[1] = (uint32_t)(sh63_va & 0xFFFFFFFFull);
    dcb_buf[2] = (uint32_t)(sh63_va >> 32);
    dcb_buf[3] = 0x0240u; /* bit 31 == 0 -> contiguous load into CS_UD[0..] */
    dcb_buf[4] = 2u;      /* 2 dwords */
    dcb_buf[5] = pm4_hdr3(0x15u, 5u); dcb_buf[6] = 480u; dcb_buf[7] = 270u; dcb_buf[8] = 1u; dcb_buf[9] = 1u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0 && diag.dcb_clusters_found == 1u);

    /* 3b. Sony 0x63 8-byte (u16 reg, u32 val) pair table with words[3]==0 & words[4]==16 MUST NOT collide! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    memset(sony_pair_tbl, 0, sizeof(sony_pair_tbl));
    {
        uint16_t r0 = 0x0240u;
        uint16_t r1 = 0x0241u;
        uint32_t v0 = (uint32_t)(full_va & 0xFFFFFFFFull);
        uint32_t v1 = (uint32_t)(full_va >> 32);
        uint64_t pt_va = (uint64_t)(uintptr_t)sony_pair_tbl;
        memcpy(sony_pair_tbl + 0u, &r0, sizeof(r0));
        memcpy(sony_pair_tbl + 4u, &v0, sizeof(v0));
        memcpy(sony_pair_tbl + 8u, &r1, sizeof(r1));
        memcpy(sony_pair_tbl + 12u, &v1, sizeof(v1));
        dcb_buf[0] = pm4_hdr3(0x63u, 5u);
        dcb_buf[1] = (uint32_t)(pt_va & 0xFFFFFFFFull);
        dcb_buf[2] = (uint32_t)(pt_va >> 32);
        dcb_buf[3] = 0u;  /* reg_off == 0 -> MUST fall through to Sony 8-byte pair loop! */
        dcb_buf[4] = 16u; /* 16 pairs (13..64 range that used to collide with touches_ps!) */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0 && diag.dcb_clusters_found == 1u);

    /* 4. 1-level nested SRT sub-table (depth 0 -> 1) + 3-hit arm + fast-path refresh on Frames 4..20 */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    for (i = 0u; i < 64u; ++i) { dcb_buf[i] = 0xFFFF1000u; }
    dcb_buf[0] = pm4_hdr3(0x76u, 4u); dcb_buf[1] = 0x0240u;
    dcb_buf[2] = (uint32_t)(root_va & 0xFFFFFFFFull); dcb_buf[3] = (uint32_t)(root_va >> 32);
    dcb_buf[4] = pm4_hdr3(0x15u, 5u); dcb_buf[5] = 480u; dcb_buf[6] = 270u; dcb_buf[7] = 1u; dcb_buf[8] = 1u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 1u);
    {
        uint64_t ob = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                       (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
        assert(ob == UINT64_C(0x2540000000));
    }
    /* Rotate nested sub-table pointer in root_srt to sub_srt_b and push well into fast-path! */
    memcpy(&root_srt[256u / 4u], &sub_b_va, sizeof(sub_b_va));
    for (i = 0u; i < 15u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == 2u + i);
        {
            uint64_t ob = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
            assert(ob == UINT64_C(0x2560000000)); /* Fresh rotated nested sub-table T#! */
        }
    }

    /* 5. Inline 8-dword T# in CS_UD[0..7] + masked V# high-word pointer in CS_UD[8..9] */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    for (i = 0u; i < 64u; ++i) { dcb_buf[i] = 0xFFFF1000u; }
    {
        uint32_t inline_out[8];
        make_gfx10_tsharp_sw(inline_out, UINT64_C(0x2640000000), 3840u, 2160u, 0x47u, 27u);
        dcb_buf[0] = pm4_hdr3(0x76u, 12u); /* 10 dwords into CS_UD[0..9] */
        dcb_buf[1] = 0x0240u;
        for (i = 0u; i < 8u; ++i) {
            dcb_buf[2u + i] = inline_out[i];
        }
        dcb_buf[10] = (uint32_t)(cdm_va & 0xFFFFFFFFull);
        dcb_buf[11] = ((uint32_t)(cdm_va >> 32) & 0xFFFFu) | 0x40000000u; /* Masked V# high bits! */
        dcb_buf[12] = pm4_hdr3(0x15u, 5u); dcb_buf[13] = 480u; dcb_buf[14] = 270u;
        dcb_buf[15] = 1u; dcb_buf[16] = 1u;
    }
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x47)") != NULL);

    /* 6. [autodetect] cs_diag: accuracy across 0x76/0x9B/0x77/0x63_contig, PS_UD HDR, 1D & Indirect */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    sh63_buf[0] = 0x00000055u;
    sh63_buf[1] = 0x00000066u;
    for (i = 0u; i < 64u; ++i) { dcb_buf[i] = 0xFFFF1000u; }
    /* 0x76 PS_UD[0..1] -> ps_hdr_tbl (2 true-HDR T#s) */
    dcb_buf[0]  = pm4_hdr3(0x76u, 4u); dcb_buf[1]  = 0x000Cu;
    dcb_buf[2]  = (uint32_t)(ps_va & 0xFFFFFFFFull); dcb_buf[3] = (uint32_t)(ps_va >> 32);
    /* 0x9B CS_UD[0..1] = 0x11, 0x22 */
    dcb_buf[4]  = pm4_hdr3(0x9Bu, 4u); dcb_buf[5]  = 0x0240u; dcb_buf[6] = 0x11u; dcb_buf[7] = 0x22u;
    /* 0x77 CS_UD[2..3] = 0x33, 0x44 */
    dcb_buf[8]  = pm4_hdr3(0x77u, 4u); dcb_buf[9]  = 0x0242u; dcb_buf[10] = 0x33u; dcb_buf[11] = 0x44u;
    /* 0x63 contiguous CS_UD[4..5] = 0x55, 0x66 */
    dcb_buf[12] = pm4_hdr3(0x63u, 5u);
    dcb_buf[13] = (uint32_t)(sh63_va & 0xFFFFFFFFull); dcb_buf[14] = (uint32_t)(sh63_va >> 32);
    dcb_buf[15] = 0x0244u; dcb_buf[16] = 2u;
    /* 1 fullscreen 2D 0x15 + 1 linear 1D 0x15 + 1 0x16 DISPATCH_INDIRECT = 3 dispatches/DCB */
    dcb_buf[17] = pm4_hdr3(0x15u, 5u); dcb_buf[18] = 480u;  dcb_buf[19] = 270u; dcb_buf[20] = 1u; dcb_buf[21] = 1u;
    dcb_buf[22] = pm4_hdr3(0x15u, 5u); dcb_buf[23] = 2048u; dcb_buf[24] = 1u;   dcb_buf[25] = 1u; dcb_buf[26] = 1u;
    dcb_buf[27] = pm4_hdr3(0x16u, 3u); dcb_buf[28] = 0u;    dcb_buf[29] = 0u;

    /* 384 submits -> 22 sampled submits (1..16 + 64..384) * 3 dispatches = 66 >= 64 dispatches, 0 HDR clusters */
    for (i = 0u; i < 384u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0 && diag.dcb_clusters_found == 0u);
    {
        int saw_cs_diag = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li],
                       "[autodetect] cs_diag: dir=44 ind=22 f=22 d1=22 sh=22/22/22/22 cs=132 ps=44 ud=11,22,33,44,55,66,0,0") != NULL) {
                saw_cs_diag++;
            }
        }
        assert(saw_cs_diag == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_rdna2_sh_opcodes_nested_srt_inline_tsharp_masked_ptr_and_cs_diag\n");
}

/* =========================================================================
 * Test 36: disp_cands[96] Priority Eviction, PS5 0x84 HDR Format, Dual-Queue
 *          ACB hdr_gp/cs_gp/cs_hi (100% Read-Only), 1D & gz=2 Read-Only Probing,
 *          and Gameplay Re-Trigger (B16..B22) After Menu Diagnostic Burn
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_disp_cand_96_eviction_fmt84_acb_hdr_gp_nonstd_diag_and_gameplay_retrigger(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        root_evict[1024];
    static uint32_t        sub_sh1[256];
    static uint32_t        sub_sh2[256];
    static uint32_t        sub_sh3[256];
    static uint32_t        sub_tsr[256];
    static uint32_t        fmt84_tbl[1024];
    static uint32_t        acb_hdr_tbl[1024];
    static uint32_t        nonstd_tbl[1024];
    static uint32_t        menu_tbl[1024];
    static uint32_t        gp_hdr_tbl[1024];
    static uint32_t        dcb_small[64];
    static uint32_t        dcb_big[1024];
    static uint32_t        acb_big[1024];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               root_va, s1_va, s2_va, s3_va, stsr_va;
    uint64_t               f84_va, acb_va, nonstd_va, menu_va, gphdr_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* 1. Build 100 unique 512x512 UNKNOWN (0x38) shadow/LUT T#s across root + 3 sub-tables (> 96 cap!),
     *    followed by a 4th sub-table with genuine TSR HDR Color + Depth + MV + Output! */
    memset(root_evict, 0, sizeof(root_evict));
    memset(sub_sh1, 0, sizeof(sub_sh1));
    memset(sub_sh2, 0, sizeof(sub_sh2));
    memset(sub_sh3, 0, sizeof(sub_sh3));
    memset(sub_tsr, 0, sizeof(sub_tsr));
    /* Put 30 shadow T#s in root_evict [0..959], plus 32 each in sub_sh1/2/3 = 126 UNKNOWN T#s (> 96!) */
    for (i = 0u; i < 30u; ++i) {
        make_gfx10_tsharp_sw(&root_evict[i * 8u], UINT64_C(0x3000000000) + ((uint64_t)i << 16), 512u, 512u, 0x38u, 27u);
    }
    for (i = 0u; i < 32u; ++i) {
        make_gfx10_tsharp_sw(&sub_sh1[i * 8u], UINT64_C(0x3100000000) + ((uint64_t)i << 16), 512u, 512u, 0x38u, 27u);
        make_gfx10_tsharp_sw(&sub_sh2[i * 8u], UINT64_C(0x3200000000) + ((uint64_t)i << 16), 512u, 512u, 0x38u, 27u);
        make_gfx10_tsharp_sw(&sub_sh3[i * 8u], UINT64_C(0x3300000000) + ((uint64_t)i << 16), 512u, 512u, 0x38u, 27u);
    }
    make_gfx10_tsharp_sw(&sub_tsr[0u / 4u],   UINT64_C(0x3410000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&sub_tsr[64u / 4u],  UINT64_C(0x3420000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sub_tsr[128u / 4u], UINT64_C(0x3430000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&sub_tsr[192u / 4u], UINT64_C(0x3440000000), 3840u, 2160u, 0x47u, 27u);

    root_va = (uint64_t)(uintptr_t)root_evict;
    s1_va   = (uint64_t)(uintptr_t)sub_sh1;
    s2_va   = (uint64_t)(uintptr_t)sub_sh2;
    s3_va   = (uint64_t)(uintptr_t)sub_sh3;
    stsr_va = (uint64_t)(uintptr_t)sub_tsr;
    memcpy(&root_evict[1024u / 4u], &s1_va,   sizeof(s1_va));
    memcpy(&root_evict[1032u / 4u], &s2_va,   sizeof(s2_va));
    memcpy(&root_evict[1040u / 4u], &s3_va,   sizeof(s3_va));
    memcpy(&root_evict[1048u / 4u], &stsr_va, sizeof(stsr_va));

    /* 2. PS5 0x84 (E5B9G9R9_UFLOAT) true-HDR table */
    memset(fmt84_tbl, 0, sizeof(fmt84_tbl));
    make_gfx10_tsharp_sw(&fmt84_tbl[0u / 4u],   UINT64_C(0x3510000000), 2720u, 1532u, 0x84u, 27u);
    make_gfx10_tsharp_sw(&fmt84_tbl[64u / 4u],  UINT64_C(0x3520000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&fmt84_tbl[128u / 4u], UINT64_C(0x3530000000), 2720u, 1532u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&fmt84_tbl[640u / 4u], UINT64_C(0x3540000000), 3840u, 2160u, 0x84u, 27u);
    f84_va = (uint64_t)(uintptr_t)fmt84_tbl;

    /* 3. ACB true-HDR 2-surface table (no Depth/MV) */
    memset(acb_hdr_tbl, 0, sizeof(acb_hdr_tbl));
    make_gfx10_tsharp_sw(&acb_hdr_tbl[0u / 4u],   UINT64_C(0x3610000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&acb_hdr_tbl[640u / 4u], UINT64_C(0x3620000000), 3840u, 2160u, 0x47u, 27u);
    acb_va = (uint64_t)(uintptr_t)acb_hdr_tbl;

    /* 4. Non-upscaling 4K-only 1D & gz=2 table (4 roles, same-res 4K — MUST NOT form spliceable cluster!) */
    memset(nonstd_tbl, 0, sizeof(nonstd_tbl));
    make_gfx10_tsharp_sw(&nonstd_tbl[0u / 4u],   UINT64_C(0x3710000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&nonstd_tbl[64u / 4u],  UINT64_C(0x3720000000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&nonstd_tbl[128u / 4u], UINT64_C(0x3730000000), 3840u, 2160u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&nonstd_tbl[640u / 4u], UINT64_C(0x3740000000), 3840u, 2160u, 0x47u, 27u);
    nonstd_va = (uint64_t)(uintptr_t)nonstd_tbl;

    /* 5. Menu-only table (1080p/4K non-HDR 0x32 only) + Gameplay 2-HDR table */
    memset(menu_tbl, 0, sizeof(menu_tbl));
    make_gfx10_tsharp_sw(&menu_tbl[0u / 4u],   UINT64_C(0x3810000000), 1920u, 1080u, 0x32u, 27u);
    make_gfx10_tsharp_sw(&menu_tbl[640u / 4u], UINT64_C(0x3820000000), 3840u, 2160u, 0x32u, 27u);
    menu_va = (uint64_t)(uintptr_t)menu_tbl;

    memset(gp_hdr_tbl, 0, sizeof(gp_hdr_tbl));
    make_gfx10_tsharp_sw(&gp_hdr_tbl[0u / 4u],   UINT64_C(0x3910000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&gp_hdr_tbl[640u / 4u], UINT64_C(0x3920000000), 3840u, 2160u, 0x47u, 27u);
    gphdr_va = (uint64_t)(uintptr_t)gp_hdr_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Subtest 1: disp_cands[96] priority eviction beats 126 early 512x512 UNKNOWN shadow T#s! */
    for (i = 0u; i < 64u; ++i) { dcb_small[i] = 0xFFFF1000u; }
    dcb_small[0] = pm4_hdr3(0x76u, 4u); dcb_small[1] = 0x0240u;
    dcb_small[2] = (uint32_t)(root_va & 0xFFFFFFFFull); dcb_small[3] = (uint32_t)(root_va >> 32);
    dcb_small[4] = pm4_hdr3(0x15u, 5u); dcb_small[5] = 480u; dcb_small[6] = 270u; dcb_small[7] = 1u; dcb_small[8] = 1u;
    desc.words = dcb_small; desc.word_count = 64u; desc._pad = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x47)") != NULL);

    /* Subtest 2: PS5 0x84 (E5B9G9R9_UFLOAT) recognized as true HDR and arms DCB splice! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    dcb_small[2] = (uint32_t)(f84_va & 0xFFFFFFFFull); dcb_small[3] = (uint32_t)(f84_va >> 32);
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 1u);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x84)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x84)") != NULL);

    /* Subtest 3: ACB hdr_gp + cs_gp + cs_hi capture (100% READ-ONLY — splice_after == 0!) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { acb_big[i] = 0xFFFF1000u; }
    acb_big[0]  = pm4_hdr3(0x76u, 4u); acb_big[1]  = 0x0240u;
    acb_big[2]  = (uint32_t)(acb_va & 0xFFFFFFFFull); acb_big[3] = (uint32_t)(acb_va >> 32);
    acb_big[4]  = pm4_hdr3(0x76u, 4u); acb_big[5]  = 0x0248u;
    acb_big[6]  = 0x89u; acb_big[7]  = 0x9bu; /* CS_UD[8..9] (odd non-ptrs) -> cs_hi ud8=89,9b,... */
    acb_big[8]  = pm4_hdr3(0x15u, 5u); acb_big[9]  = 480u;  acb_big[10] = 270u; acb_big[11] = 1u; acb_big[12] = 1u;
    acb_big[13] = pm4_hdr3(0x15u, 5u); acb_big[14] = 4096u; acb_big[15] = 1u;   acb_big[16] = 1u; acb_big[17] = 1u;
    desc.words = acb_big; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    assert(g_probe_splice_after_calls == 0u); /* IRONCLAD: ACB NEVER SPLICES! */
    {
        int saw_hdr_acb = 0, saw_cs_acb = 0, saw_hi_acb = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_gp ACB 480x270x1 d=0 n=2 cands=") != NULL &&
                strstr(logs[li], "3840x2160(0x47)") != NULL &&
                strstr(logs[li], "2720x1532(0x24)") != NULL) {
                saw_hdr_acb++;
            }
            if (strstr(logs[li], "[autodetect] cs_gp ACB:") != NULL) {
                saw_cs_acb++;
            }
            if (strstr(logs[li], "[autodetect] cs_hi ACB: ud8=89,9b,0,0,0,0,0,0 fg=4096x1x1") != NULL) {
                saw_hi_acb++;
            }
        }
        assert(saw_hdr_acb == 1 && saw_cs_acb == 1 && saw_hi_acb == 1);
    }

    /* Subtest 4: 4K-only 1D (4096x1x1) & gz=2 (240x135x2) read-only probing populates hdr_gp + fg=, NEVER clusters/splices! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { dcb_big[i] = 0xFFFF1000u; }
    dcb_big[0]  = pm4_hdr3(0x76u, 4u); dcb_big[1]  = 0x0240u;
    dcb_big[2]  = (uint32_t)(nonstd_va & 0xFFFFFFFFull); dcb_big[3] = (uint32_t)(nonstd_va >> 32);
    dcb_big[4]  = pm4_hdr3(0x15u, 5u); dcb_big[5]  = 4096u; dcb_big[6]  = 1u;   dcb_big[7]  = 1u; dcb_big[8]  = 1u;
    dcb_big[9]  = pm4_hdr3(0x15u, 5u); dcb_big[10] = 240u;  dcb_big[11] = 135u; dcb_big[12] = 2u; dcb_big[13] = 1u;
    desc.words = dcb_big; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_nonstd_hdr = 0, saw_fg = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_gp DCB 4096x1x1 d=0 n=4 cands=") != NULL &&
                strstr(logs[li], "3840x2160(0x47)") != NULL) {
                saw_nonstd_hdr++;
            }
            if (strstr(logs[li], "[autodetect] cs_hi DCB:") != NULL &&
                strstr(logs[li], "fg=240x135x2,4096x1x1") != NULL) {
                saw_fg++;
            }
        }
        assert(saw_nonstd_hdr == 1 && saw_fg == 1);
    }

    /* Subtest 5: Gameplay re-trigger (B16..B22) AFTER menu burns B13 (hdr_disp none) & B15 (cs_diag)! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    /* Menu phase: 16 small submits (wc=64 < 1024), 4 dispatches each (64 total) -> burns B13 & B15! */
    for (i = 0u; i < 64u; ++i) { dcb_small[i] = 0xFFFF1000u; }
    dcb_small[0]  = pm4_hdr3(0x76u, 4u); dcb_small[1]  = 0x0240u;
    dcb_small[2]  = (uint32_t)(menu_va & 0xFFFFFFFFull); dcb_small[3] = (uint32_t)(menu_va >> 32);
    dcb_small[4]  = pm4_hdr3(0x15u, 5u); dcb_small[5]  = 480u; dcb_small[6]  = 270u; dcb_small[7]  = 1u; dcb_small[8]  = 1u;
    dcb_small[9]  = pm4_hdr3(0x15u, 5u); dcb_small[10] = 480u; dcb_small[11] = 270u; dcb_small[12] = 1u; dcb_small[13] = 1u;
    dcb_small[14] = pm4_hdr3(0x15u, 5u); dcb_small[15] = 480u; dcb_small[16] = 270u; dcb_small[17] = 1u; dcb_small[18] = 1u;
    dcb_small[19] = pm4_hdr3(0x15u, 5u); dcb_small[20] = 480u; dcb_small[21] = 270u; dcb_small[22] = 1u; dcb_small[23] = 1u;
    desc.words = dcb_small; desc.word_count = 64u;
    for (i = 0u; i < 16u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    /* Gameplay phase: large submits (wc=1024) with 2720x1532(0x24) + 3840x2160(0x47) + ud8..15
     * across exponential backoff until gp_submits_seen[0] reaches 48 (fires B16 + B22 qstats_gp!) */
    for (i = 0u; i < 1024u; ++i) { dcb_big[i] = 0xFFFF1000u; }
    dcb_big[0]  = pm4_hdr3(0x76u, 4u);  dcb_big[1]  = 0x0240u;
    dcb_big[2]  = (uint32_t)(gphdr_va & 0xFFFFFFFFull); dcb_big[3] = (uint32_t)(gphdr_va >> 32);
    dcb_big[4]  = pm4_hdr3(0x76u, 10u); dcb_big[5]  = 0x0248u;
    dcb_big[6]  = 0xa1u; dcb_big[7]  = 0xa3u; dcb_big[8]  = 0xa5u; dcb_big[9]  = 0xa7u;
    dcb_big[10] = 0xa9u; dcb_big[11] = 0xabu; dcb_big[12] = 0xadu; dcb_big[13] = 0xafu;
    dcb_big[14] = pm4_hdr3(0x15u, 5u);  dcb_big[15] = 480u; dcb_big[16] = 270u; dcb_big[17] = 1u; dcb_big[18] = 1u;
    dcb_big[19] = pm4_hdr3(0x15u, 5u);  dcb_big[20] = 480u; dcb_big[21] = 270u; dcb_big[22] = 1u; dcb_big[23] = 1u;
    dcb_big[24] = pm4_hdr3(0x15u, 5u);  dcb_big[25] = 480u; dcb_big[26] = 270u; dcb_big[27] = 1u; dcb_big[28] = 1u;
    desc.words = dcb_big; desc.word_count = 1024u;
    for (i = 0u; i < 6400u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        int saw_menu_none = 0, saw_menu_cs = 0, saw_gp_hdr = 0, saw_gp_cs = 0, saw_gp_hi = 0, saw_gp_qst = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_disp DCB none") != NULL) { saw_menu_none++; }
            if (strstr(logs[li], "[autodetect] cs_diag:") != NULL) { saw_menu_cs++; }
            if (strstr(logs[li], "[autodetect] hdr_gp DCB 480x270x1 d=0 n=2 cands=") != NULL &&
                strstr(logs[li], "3840x2160(0x47)") != NULL) { saw_gp_hdr++; }
            if (strstr(logs[li], "[autodetect] cs_gp DCB:") != NULL) { saw_gp_cs++; }
            if (strstr(logs[li], "[autodetect] cs_hi DCB: ud8=a1,a3,a5,a7,a9,ab,ad,af") != NULL) { saw_gp_hi++; }
            if (strstr(logs[li], "[autodetect] qstats_gp: dcb=s") != NULL) { saw_gp_qst++; }
        }
        assert(saw_menu_none == 1 && saw_menu_cs == 1 &&
               saw_gp_hdr == 1 && saw_gp_cs == 1 && saw_gp_hi == 1 && saw_gp_qst == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_disp_cand_96_eviction_fmt84_acb_hdr_gp_nonstd_diag_and_gameplay_retrigger\n");
}

/* =========================================================================
 * Test 37: 4B-Stride 4096B SRT + Depth-2 GFX10 V# UB Traversal, Safe 1D
 *          Tile-Matched DCB:0 Splicing vs 4K-Only Fail-Closed, Deduped
 *          hdr_gp + hdr_ud/hdr_u8, 108-Indirect ACB Read-Only, Empty Boot
 *          DCB gameplay_seen Guard, and Square-Atlas OUTPUT Fix
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_srt_4b_4k_vsharp_1d_dcb_splice_square_fix_and_boot_gp_gate(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        root_tbl[1024];
    static uint32_t        ub_d1[256];
    static uint32_t        ub_d2[64];
    static uint32_t        tbl_4k_only[1024];
    static uint32_t        tbl_empty[1024];
    static uint32_t        tbl_ind90[1024];
    static uint32_t        sq_tbl[1024];
    static uint32_t        dcb_small[64];
    static uint32_t        dcb_1d_4k[1024];
    static uint32_t        acb_ind_buf[1024];
    static uint32_t        acb_1d_buf[1024];
    static uint32_t        boot_dcb[1584];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               root_va, ub1_va, ub2_va, tbl4k_va, empty_va, ind90_va, sq_va;
    uint32_t               i, pos;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* 1. Build 4096 B root_tbl with:
     *    - 4-byte misaligned Depth 2720x1532(0x16) at byte offset 4
     *    - 8-byte misaligned MV    2720x1532(0x41) at byte offset 40
     *    - Tail Output             3840x2160(0x47) at byte offset 3200 (> 2048 B!)
     *    - Depth-0 -> Depth-1 structured GFX10 V# UB (stride=16, num_records=64 -> 1024 B) at offset 256
     *    - Depth-1 -> Depth-2 raw GFX10 V# UB (stride=0, num_records=256 -> 256 B) pointing to ub_d2[64]
     *    - Depth-2 4-byte misaligned SceneColor 2720x1532(0x24) at byte offset 4 inside ub_d2! */
    memset(root_tbl, 0, sizeof(root_tbl));
    memset(ub_d1, 0, sizeof(ub_d1));
    memset(ub_d2, 0, sizeof(ub_d2));
    make_gfx10_tsharp_sw(&root_tbl[4u / 4u],    UINT64_C(0x4010000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&root_tbl[40u / 4u],   UINT64_C(0x4020000000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&root_tbl[3200u / 4u], UINT64_C(0x4040000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&ub_d2[4u / 4u],       UINT64_C(0x4030000000), 2720u, 1532u, 0x24u, 27u);

    root_va = (uint64_t)(uintptr_t)root_tbl;
    ub1_va  = (uint64_t)(uintptr_t)ub_d1;
    ub2_va  = (uint64_t)(uintptr_t)ub_d2;

    /* Depth-0 -> Depth-1 GFX10 V# (stride=16 in bits[29:16], num_records=64 -> ext=1024, TYPE=0, FORMAT=4, DST_SEL=0xFAC) */
    root_tbl[256u / 4u + 0u] = (uint32_t)(ub1_va & 0xFFFFFFFFull);
    root_tbl[256u / 4u + 1u] = (uint32_t)((ub1_va >> 32) & 0xFFFFull) | (16u << 16);
    root_tbl[256u / 4u + 2u] = 64u;
    root_tbl[256u / 4u + 3u] = 0x20004FACu;

    /* Depth-1 -> Depth-2 GFX10 raw V# (stride=0, num_records=256 -> ext=256 B ASan-clamped!) */
    ub_d1[16u / 4u + 0u] = (uint32_t)(ub2_va & 0xFFFFFFFFull);
    ub_d1[16u / 4u + 1u] = (uint32_t)((ub2_va >> 32) & 0xFFFFull);
    ub_d1[16u / 4u + 2u] = 256u;
    ub_d1[16u / 4u + 3u] = 0x20004FACu;

    /* 2. Build 4K-only table: 4x distinct-VA 3840x2160(0x47) + 0x24 + 0x1d + 0x41 + 0x1 (n=8, 5 unique) */
    memset(tbl_4k_only, 0, sizeof(tbl_4k_only));
    make_gfx10_tsharp_sw(&tbl_4k_only[0u / 4u],   UINT64_C(0x4110000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[32u / 4u],  UINT64_C(0x4120000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[64u / 4u],  UINT64_C(0x4130000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[96u / 4u],  UINT64_C(0x4140000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[128u / 4u], UINT64_C(0x4150000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[160u / 4u], UINT64_C(0x4160000000), 3840u, 2160u, 0x1du, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[192u / 4u], UINT64_C(0x4170000000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_only[224u / 4u], UINT64_C(0x4180000000), 3840u, 2160u, 0x01u, 27u);
    tbl4k_va = (uint64_t)(uintptr_t)tbl_4k_only;

    /* 3. Empty table + indirect #90 table (2560x1440->3840x2160) + square-atlas 2304x2304 table */
    memset(tbl_empty, 0, sizeof(tbl_empty));
    empty_va = (uint64_t)(uintptr_t)tbl_empty;

    memset(tbl_ind90, 0, sizeof(tbl_ind90));
    make_gfx10_tsharp_sw(&tbl_ind90[0u / 4u],   UINT64_C(0x4210000000), 2560u, 1440u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_ind90[32u / 4u],  UINT64_C(0x4220000000), 2560u, 1440u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_ind90[64u / 4u],  UINT64_C(0x4230000000), 2560u, 1440u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tbl_ind90[96u / 4u],  UINT64_C(0x4240000000), 3840u, 2160u, 0x47u, 27u);
    ind90_va = (uint64_t)(uintptr_t)tbl_ind90;

    memset(sq_tbl, 0, sizeof(sq_tbl));
    make_gfx10_tsharp_sw(&sq_tbl[0u / 4u],   UINT64_C(0x4310000000), 2304u, 2304u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&sq_tbl[32u / 4u],  UINT64_C(0x4320000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&sq_tbl[64u / 4u],  UINT64_C(0x4330000000), 1920u, 1080u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sq_tbl[96u / 4u],  UINT64_C(0x4340000000), 1920u, 1080u, 0x17u, 27u);
    sq_va = (uint64_t)(uintptr_t)sq_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Subtest 1: 4B & 8B misaligned T#s + 3200 B offset + depth-1 & depth-2 GFX10 V# UB discovery! */
    for (i = 0u; i < 64u; ++i) { dcb_small[i] = 0xFFFF1000u; }
    dcb_small[0] = pm4_hdr3(0x76u, 4u); dcb_small[1] = 0x0240u;
    dcb_small[2] = (uint32_t)(root_va & 0xFFFFFFFFull); dcb_small[3] = (uint32_t)(root_va >> 32);
    dcb_small[4] = pm4_hdr3(0x15u, 5u); dcb_small[5] = 480u; dcb_small[6] = 270u; dcb_small[7] = 1u; dcb_small[8] = 1u;
    desc.words = dcb_small; desc.word_count = 64u; desc._pad = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 1u);
    assert(strstr(diag.matched_roles_summary, "color=2720x1532(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "depth=2720x1532(0x16)") != NULL);
    assert(strstr(diag.matched_roles_summary, "mv=2720x1532(0x41)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x47)") != NULL);

    /* Subtest 2a: Safe 1D Tile-Matched DCB:0 (4080x1x1) Strict Upscale Locks & Splices + Fast-Path Refresh! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    dcb_small[5] = 4080u; dcb_small[6] = 1u; dcb_small[7] = 1u; dcb_small[8] = 1u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    /* Submits 1..3 lock & arm on #3 (splice_after==1); submit #4 exercises fast_match_only (splice_after==2)! */
    assert(g_probe_splice_after_calls == 2u);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.dcb_splice_depth == 0u);
    assert(g_probe_splice_last_in.dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB);
    {
        int saw_armed_1d = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 4080x1 2720x1532->3840x2160 mv=0x41 d=0 inh=0") != NULL) {
                saw_armed_1d++;
            }
        }
        assert(saw_armed_1d == 1);
    }

    /* Subtest 2b: 4K-Only Non-Upscaling DCB:0 (4080x1x1) Strictly Fail-Closes + Deduped hdr_gp & hdr_ud/hdr_u8! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { dcb_1d_4k[i] = 0xFFFF1000u; }
    dcb_1d_4k[0]  = pm4_hdr3(0x76u, 6u); dcb_1d_4k[1]  = 0x0240u;
    dcb_1d_4k[2]  = (uint32_t)(tbl4k_va & 0xFFFFFFFFull); dcb_1d_4k[3] = (uint32_t)(tbl4k_va >> 32);
    dcb_1d_4k[4]  = 0x11u; dcb_1d_4k[5]  = 0x23u; /* Odd non-ptr constants in CS_UD[2..3] */
    dcb_1d_4k[6]  = pm4_hdr3(0x76u, 4u); dcb_1d_4k[7]  = 0x0248u;
    dcb_1d_4k[8]  = 0xc1u; dcb_1d_4k[9]  = 0xd3u; /* Odd non-ptr constants in CS_UD[8..9] */
    dcb_1d_4k[10] = pm4_hdr3(0x15u, 5u); dcb_1d_4k[11] = 4080u; dcb_1d_4k[12] = 1u; dcb_1d_4k[13] = 1u; dcb_1d_4k[14] = 1u;
    dcb_1d_4k[15] = pm4_hdr3(0x15u, 5u); dcb_1d_4k[16] = 4080u; dcb_1d_4k[17] = 1u; dcb_1d_4k[18] = 1u; dcb_1d_4k[19] = 1u;
    desc.words = dcb_1d_4k; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_dedup_gp = 0, saw_hdr_ud = 0, saw_hdr_u8 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li],
                       "[autodetect] hdr_gp DCB 4080x1x1 d=0 n=8 cands="
                       "3840x2160(0x47),3840x2160(0x24),3840x2160(0x1d),3840x2160(0x41),3840x2160(0x1)") != NULL) {
                saw_dedup_gp++;
            }
            if (strstr(logs[li], "[autodetect] hdr_ud DCB 4080x1 u0=") != NULL &&
                strstr(logs[li], ",11,23,0,0,0,0") != NULL) {
                saw_hdr_ud++;
            }
            if (strstr(logs[li], "[autodetect] hdr_u8 DCB 4080x1 u8=c1,d3,0,0,0,0,0,0") != NULL) {
                saw_hdr_u8++;
            }
        }
        assert(saw_dedup_gp == 1 && saw_hdr_ud == 1 && saw_hdr_u8 == 1);
    }

    /* Subtest 3a: ACB 108 PKT3_DISPATCH_INDIRECT (true-HDR at indirect #90!) detected read-only, NEVER splices! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { acb_ind_buf[i] = 0xFFFF1000u; }
    pos = 0u;
    acb_ind_buf[pos++] = pm4_hdr3(0x76u, 4u); acb_ind_buf[pos++] = 0x0240u;
    acb_ind_buf[pos++] = (uint32_t)(empty_va & 0xFFFFFFFFull); acb_ind_buf[pos++] = (uint32_t)(empty_va >> 32);
    for (i = 0u; i < 89u; ++i) {
        acb_ind_buf[pos++] = pm4_hdr3(0x16u, 3u); acb_ind_buf[pos++] = 0u; acb_ind_buf[pos++] = 0u;
    }
    /* Indirect #90 binds full 2560x1440->3840x2160 HDR TSR table! */
    acb_ind_buf[pos++] = pm4_hdr3(0x76u, 4u); acb_ind_buf[pos++] = 0x0240u;
    acb_ind_buf[pos++] = (uint32_t)(ind90_va & 0xFFFFFFFFull); acb_ind_buf[pos++] = (uint32_t)(ind90_va >> 32);
    acb_ind_buf[pos++] = pm4_hdr3(0x16u, 3u); acb_ind_buf[pos++] = 0u; acb_ind_buf[pos++] = 0u;
    acb_ind_buf[pos++] = pm4_hdr3(0x76u, 4u); acb_ind_buf[pos++] = 0x0240u;
    acb_ind_buf[pos++] = (uint32_t)(empty_va & 0xFFFFFFFFull); acb_ind_buf[pos++] = (uint32_t)(empty_va >> 32);
    for (i = 0u; i < 18u; ++i) {
        acb_ind_buf[pos++] = pm4_hdr3(0x16u, 3u); acb_ind_buf[pos++] = 0u; acb_ind_buf[pos++] = 0u;
    }
    assert(pos < 1024u);
    desc.words = acb_ind_buf; desc.word_count = 1024u;
    for (i = 0u; i < 12u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_ind90_hdr = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_gp ACB 0x0x0 d=0 n=4 cands=") != NULL &&
                strstr(logs[li], "3840x2160(0x47)") != NULL &&
                strstr(logs[li], "2560x1440(0x24)") != NULL) {
                saw_ind90_hdr++;
            }
        }
        assert(saw_ind90_hdr == 1);
    }

    /* Subtest 3b: ACB 4080x1x1 with full strict-upscaling TSR table remains 100% READ-ONLY (NEVER clusters/splices!) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { acb_1d_buf[i] = 0xFFFF1000u; }
    acb_1d_buf[0]  = pm4_hdr3(0x76u, 4u); acb_1d_buf[1]  = 0x0240u;
    acb_1d_buf[2]  = (uint32_t)(root_va & 0xFFFFFFFFull); acb_1d_buf[3] = (uint32_t)(root_va >> 32);
    acb_1d_buf[4]  = pm4_hdr3(0x15u, 5u); acb_1d_buf[5]  = 4080u; acb_1d_buf[6]  = 1u; acb_1d_buf[7]  = 1u; acb_1d_buf[8]  = 1u;
    acb_1d_buf[9]  = pm4_hdr3(0x15u, 5u); acb_1d_buf[10] = 4080u; acb_1d_buf[11] = 1u; acb_1d_buf[12] = 1u; acb_1d_buf[13] = 1u;
    desc.words = acb_1d_buf; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_acb_1d = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_gp ACB 4080x1x1 d=0 n=4 cands=") != NULL &&
                strstr(logs[li], "3840x2160(0x47)") != NULL &&
                strstr(logs[li], "2720x1532(0x24)") != NULL) {
                saw_acb_1d++;
            }
        }
        assert(saw_acb_1d == 1);
    }

    /* Subtest 4a: Empty 1584-word Boot/Clear DCB (disp=0, tbl=0) NEVER prematurely latches gameplay_seen! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    for (i = 0u; i < 1584u; ++i) { boot_dcb[i] = 0xFFFF1000u; }
    desc.words = boot_dcb; desc.word_count = 1584u;
    for (i = 0u; i < 20u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            assert(strstr(logs[li], "hdr_gp") == NULL);
            assert(strstr(logs[li], "cs_gp") == NULL);
            assert(strstr(logs[li], "qstats_gp") == NULL);
        }
    }

    /* Subtest 4b: Square 2304x2304(0x24) reflection atlas NEVER promoted to OPTI_ROLE_OUTPUT! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 64u; ++i) { dcb_small[i] = 0xFFFF1000u; }
    dcb_small[0] = pm4_hdr3(0x76u, 4u); dcb_small[1] = 0x0240u;
    dcb_small[2] = (uint32_t)(sq_va & 0xFFFFFFFFull); dcb_small[3] = (uint32_t)(sq_va >> 32);
    dcb_small[4] = pm4_hdr3(0x15u, 5u); dcb_small[5] = 144u; dcb_small[6] = 144u; dcb_small[7] = 1u; dcb_small[8] = 1u;
    desc.words = dcb_small; desc.word_count = 64u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);
    assert(strstr(diag.matched_roles_summary, "output=2304x2304") == NULL);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_srt_4b_4k_vsharp_1d_dcb_splice_square_fix_and_boot_gp_gate\n");
}

/* =========================================================================
 * Test 38: PS5 AGC 0xC0031502u (SHADER_TYPE=1) Live DCB Splice Unlock,
 *          trampoline_active Telemetry Wiring, Predicated 0xC0031501/03
 *          1-Shot splice_rej (B23), and ACB 0xC0031502u Read-Only Guard
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_agc_0xc0031502_splice_trampoline_active_and_splice_rej(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    OptiSharedState       *shm;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        pbz_tbl[1024];
    static uint32_t        dcb_pkt[64];
    static uint32_t        acb_pkt[64];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tbl_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Exact live PBZ 5bb092f 480x270 DCB:0 cluster:
     *   Color=3200x1800(0x24), Depth=3840x2160(0x16), MV=3840x2160(0x41), Output=3840x2160(0x24) */
    memset(pbz_tbl, 0, sizeof(pbz_tbl));
    make_gfx10_tsharp_sw(&pbz_tbl[0u / 4u],   UINT64_C(0x1314200000), 3200u, 1800u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&pbz_tbl[32u / 4u],  UINT64_C(0x131fe00000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&pbz_tbl[64u / 4u],  UINT64_C(0x11fe4f0000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&pbz_tbl[96u / 4u],  UINT64_C(0x11fbe40000), 3840u, 2160u, 0x24u, 27u);
    tbl_va = (uint64_t)(uintptr_t)pbz_tbl;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_probe_is_splice_armed() == 0);
    assert(opti_adapter_is_trampoline_active() == 0);

    /* Subtest 1: PS5 AGC 0xC0031502u (SHADER_TYPE=1) arms after 3 DCB hits + lights up trampoline_active! */
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    for (i = 0u; i < 64u; ++i) { dcb_pkt[i] = 0xFFFF1000u; }
    dcb_pkt[0] = pm4_hdr3(0x76u, 4u); dcb_pkt[1] = 0x0240u;
    dcb_pkt[2] = (uint32_t)(tbl_va & 0xFFFFFFFFull); dcb_pkt[3] = (uint32_t)(tbl_va >> 32);
    dcb_pkt[4] = 0xC0031502u; /* PS5 AGC DrawCommandBuffer::dispatch() SHADER_TYPE=1! */
    dcb_pkt[5] = 480u; dcb_pkt[6] = 270u; dcb_pkt[7] = 1u; dcb_pkt[8] = 1u;
    desc.words = dcb_pkt; desc.word_count = 64u; desc._pad = 0u;

    for (i = 0u; i < 2u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(opti_adapter_is_trampoline_active() == 0);
    assert(g_probe_splice_after_calls == 0u);

    /* Hit #3 locks & arms; Hit #4 exercises fast_match_only with 0xC0031502u! */
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 3200u && g_probe_splice_last_in.render_height == 1800u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
    assert(g_probe_splice_last_in.dcb_splice_depth == 0u);
    assert(g_probe_splice_last_in.dcb_splice_queue == (uint8_t)OPTI_SPLICE_QUEUE_DCB);

    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 2u);

    /* Subtest 2a: Predicated 0xC0031501u strictly rejected + 1-shot splice_rej (B23)! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    dcb_pkt[4] = 0xC0031501u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(opti_adapter_is_trampoline_active() == 0);
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_rej_01 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li],
                       "[autodetect] splice_rej: 480x270 d=0 hdr=0xc0031501 wr=1 prot=0x3 3200x1800->3840x2160") != NULL) {
                saw_rej_01++;
            }
        }
        assert(saw_rej_01 == 1);
    }

    /* Subtest 2b: Predicated 0xC0031503u strictly rejected + 1-shot splice_rej (B23)! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    dcb_pkt[4] = 0xC0031503u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(opti_adapter_is_trampoline_active() == 0);
    assert(g_probe_splice_after_calls == 0u);
    {
        int saw_rej_03 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li],
                       "[autodetect] splice_rej: 480x270 d=0 hdr=0xc0031503 wr=1 prot=0x3 3200x1800->3840x2160") != NULL) {
                saw_rej_03++;
            }
        }
        assert(saw_rej_03 == 1);
    }

    /* Subtest 3: ACB 0xC0031502u remains 100% READ-ONLY (splice_armed == 0, 0 splice_after, 0 splice_rej)! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 64u; ++i) { acb_pkt[i] = 0xFFFF1000u; }
    acb_pkt[0] = pm4_hdr3(0x76u, 4u); acb_pkt[1] = 0x0240u;
    acb_pkt[2] = (uint32_t)(tbl_va & 0xFFFFFFFFull); acb_pkt[3] = (uint32_t)(tbl_va >> 32);
    acb_pkt[4] = 0xC0031502u;
    acb_pkt[5] = 480u; acb_pkt[6] = 270u; acb_pkt[7] = 1u; acb_pkt[8] = 1u;
    desc.words = acb_pkt; desc.word_count = 64u;
    for (i = 0u; i < 4u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(opti_adapter_is_trampoline_active() == 0);
    assert(g_probe_splice_after_calls == 0u);
    {
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            assert(strstr(logs[li], "splice_rej:") == NULL);
        }
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_agc_0xc0031502_splice_trampoline_active_and_splice_rej\n");
}

/* =========================================================================
 * Test 39: Strict Display-Res Output Gate (Half-Res 2064x1 Rejection on 4K),
 *          Ping-Pong-Proof Multi-Site sites[4] + splice_prog (B24),
 *          Zero-Phase-Lock Burst Sampler (7-DCB/Frame Slot 5), 1080p Match,
 *          Crazy-Aspect 0x84 Guard, & Post-B18 Zero ACB Contention
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_display_res_gate_multisite_streak_burst_sampler_and_aspect_guard(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        tbl_half[1024];
    static uint32_t        tbl_4k[1024];
    static uint32_t        tbl_1080p[1024];
    static uint32_t        tbl_bogus[1024];
    static uint32_t        tbl_acb_hdr[1024];
    static uint32_t        dcb_half[64];
    static uint32_t        dcb_4k_a[64];
    static uint32_t        dcb_4k_b[64];
    static uint32_t        dcb_nop[64];
    static uint32_t        dcb_1080p[64];
    static uint32_t        dcb_bogus[64];
    static uint32_t        acb_big[1024];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    OptiProbeAgcSubmitDesc desc_a, desc_b, desc_nop;
    uint64_t               half_va, k4_va, p1080_va, bogus_va, acbh_va;
    uint32_t               i, f;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Exact live PBZ ef2cc64 half-res 2064x1 table: 1360x766 -> 2720x1532 (NOT 4K display output!) */
    memset(tbl_half, 0, sizeof(tbl_half));
    make_gfx10_tsharp_sw(&tbl_half[0u / 4u],  UINT64_C(0x11f8930000), 1360u,  766u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_half[32u / 4u], UINT64_C(0x1200b20000), 1360u,  766u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_half[64u / 4u], UINT64_C(0x11f5f70000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_half[96u / 4u], UINT64_C(0x1464200000), 2720u, 1532u, 0x24u, 27u);
    half_va = (uint64_t)(uintptr_t)tbl_half;

    /* Exact live PBZ 4K 480x270 TSR table: 3200x1800 -> 3840x2160 */
    memset(tbl_4k, 0, sizeof(tbl_4k));
    make_gfx10_tsharp_sw(&tbl_4k[0u / 4u],  UINT64_C(0x1314200000), 3200u, 1800u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k[32u / 4u], UINT64_C(0x131fe00000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k[64u / 4u], UINT64_C(0x11fe4f0000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k[96u / 4u], UINT64_C(0x11fbe40000), 3840u, 2160u, 0x24u, 27u);
    k4_va = (uint64_t)(uintptr_t)tbl_4k;

    /* 1080p table: 1280x720 -> 1920x1080 */
    memset(tbl_1080p, 0, sizeof(tbl_1080p));
    make_gfx10_tsharp_sw(&tbl_1080p[0u / 4u],  UINT64_C(0x5110000000), 1280u,  720u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_1080p[32u / 4u], UINT64_C(0x5120000000), 1280u,  720u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_1080p[64u / 4u], UINT64_C(0x5130000000), 1280u,  720u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tbl_1080p[96u / 4u], UINT64_C(0x5140000000), 1920u, 1080u, 0x47u, 27u);
    p1080_va = (uint64_t)(uintptr_t)tbl_1080p;

    /* Crazy-aspect constant-buffer 0x84 false matches from live pid 128 */
    memset(tbl_bogus, 0, sizeof(tbl_bogus));
    make_gfx10_tsharp_sw(&tbl_bogus[0u / 4u],  UINT64_C(0x5210000000), 5056u,  800u, 0x84u, 27u);
    make_gfx10_tsharp_sw(&tbl_bogus[32u / 4u], UINT64_C(0x5220000000), 6246u, 3721u, 0x84u, 27u);
    bogus_va = (uint64_t)(uintptr_t)tbl_bogus;

    /* ACB 2-HDR table for post-B18 contention check */
    memset(tbl_acb_hdr, 0, sizeof(tbl_acb_hdr));
    make_gfx10_tsharp_sw(&tbl_acb_hdr[0u / 4u],  UINT64_C(0x5310000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_hdr[32u / 4u], UINT64_C(0x5320000000), 3840u, 2160u, 0x47u, 27u);
    acbh_va = (uint64_t)(uintptr_t)tbl_acb_hdr;

    for (i = 0u; i < 64u; ++i) {
        dcb_half[i]  = 0xFFFF1000u;
        dcb_4k_a[i]  = 0xFFFF1000u;
        dcb_4k_b[i]  = 0xFFFF1000u;
        dcb_nop[i]   = 0xFFFF1000u;
        dcb_1080p[i] = 0xFFFF1000u;
        dcb_bogus[i] = 0xFFFF1000u;
    }
    dcb_half[0] = pm4_hdr3(0x76u, 4u); dcb_half[1] = 0x0240u;
    dcb_half[2] = (uint32_t)(half_va & 0xFFFFFFFFull); dcb_half[3] = (uint32_t)(half_va >> 32);
    dcb_half[4] = 0xC0031502u; dcb_half[5] = 2064u; dcb_half[6] = 1u; dcb_half[7] = 1u; dcb_half[8] = 1u;

    dcb_4k_a[0] = pm4_hdr3(0x76u, 4u); dcb_4k_a[1] = 0x0240u;
    dcb_4k_a[2] = (uint32_t)(k4_va & 0xFFFFFFFFull); dcb_4k_a[3] = (uint32_t)(k4_va >> 32);
    dcb_4k_a[4] = 0xC0031502u; dcb_4k_a[5] = 480u; dcb_4k_a[6] = 270u; dcb_4k_a[7] = 1u; dcb_4k_a[8] = 1u;

    dcb_4k_b[0] = pm4_hdr3(0x76u, 4u); dcb_4k_b[1] = 0x0240u;
    dcb_4k_b[2] = (uint32_t)(k4_va & 0xFFFFFFFFull); dcb_4k_b[3] = (uint32_t)(k4_va >> 32);
    dcb_4k_b[4] = 0xC0031502u; dcb_4k_b[5] = 240u; dcb_4k_b[6] = 135u; dcb_4k_b[7] = 1u; dcb_4k_b[8] = 1u;

    dcb_1080p[0] = pm4_hdr3(0x76u, 4u); dcb_1080p[1] = 0x0240u;
    dcb_1080p[2] = (uint32_t)(p1080_va & 0xFFFFFFFFull); dcb_1080p[3] = (uint32_t)(p1080_va >> 32);
    dcb_1080p[4] = 0xC0031502u; dcb_1080p[5] = 240u; dcb_1080p[6] = 135u; dcb_1080p[7] = 1u; dcb_1080p[8] = 1u;

    dcb_bogus[0] = pm4_hdr3(0x76u, 4u); dcb_bogus[1] = 0x0240u;
    dcb_bogus[2] = (uint32_t)(bogus_va & 0xFFFFFFFFull); dcb_bogus[3] = (uint32_t)(bogus_va >> 32);
    dcb_bogus[4] = 0xC0031502u; dcb_bogus[5] = 480u; dcb_bogus[6] = 270u; dcb_bogus[7] = 1u; dcb_bogus[8] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Subtest 1: Half-res 2064x1 (1360x766->2720x1532) rejected on 4K without burning q_hdr_bit/B23/B24;
     *            then 480x270 (3200x1800->3840x2160) logs cluster + splice_prog (B24) and arms on hit #3! */
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_half; desc.word_count = 64u; desc._pad = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(g_probe_splice_after_calls == 0u);
    {
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            assert(strstr(logs[li], "splice_rej:") == NULL);
            assert(strstr(logs[li], "splice_prog:") == NULL);
        }
    }

    desc_a.words = dcb_4k_a; desc_a.word_count = 64u; desc_a._pad = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42);
    assert(opti_probe_is_splice_armed() == 0);
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42);
    assert(opti_probe_is_splice_armed() == 0);
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42);
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    {
        int saw_4k_cl = 0, saw_prog = 0, saw_arm = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] cluster 480x270 DCB:0") != NULL &&
                strstr(logs[li], "o=3840x2160(0x24)") != NULL) {
                saw_4k_cl++;
            }
            if (strstr(logs[li], "[autodetect] splice_prog: 480x270 3200x1800->3840x2160 s=1/3 inh=0") != NULL) {
                saw_prog++;
            }
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 480x270 3200x1800->3840x2160") != NULL) {
                saw_arm++;
            }
        }
        assert(saw_4k_cl == 1 && saw_prog == 1 && saw_arm == 1);
    }

    /* Subtest 2: Ping-pong-proof sites[4] arms cleanly across alternating 480x270 & 240x135 4K DCBs! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc_b.words = dcb_4k_b; desc_b.word_count = 64u; desc_b._pad = 0u;
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42); /* A=1 */
    assert(call_submit_dcb_desc(dcb_got, &desc_b) == 0x42); /* B=1 (A stays 1!) */
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42); /* A=2 */
    assert(call_submit_dcb_desc(dcb_got, &desc_b) == 0x42); /* B=2 (A stays 2!) */
    assert(opti_probe_is_splice_armed() == 0);
    assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42); /* A=3 -> ARMED! */
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);

    /* Subtest 3: Zero-phase-lock burst sampler sweeps 7-DCB/frame workload past submit 64 (TSR at slot 5 of 7)! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc_nop.words = dcb_nop; desc_nop.word_count = 64u; desc_nop._pad = 0u;
    /* Burn submits 1..64 with non-TSR NOPs (past initial 64-submit window!) */
    for (i = 0u; i < 64u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc_nop) == 0x42);
    }
    /* Now submit 220 frames x 7 DCBs (gcd(64, 7) == 1 under backoff!) with TSR strictly at sub_n % 7 == 5! */
    for (f = 0u; f < 220u; ++f) {
        for (i = 0u; i < 7u; ++i) {
            if (i == 3u) { /* sub_n = 68, 75, 82, 89, 96, ... -> ALL have sub_n % 7 == 5 (!= 0)! */
                assert(call_submit_dcb_desc(dcb_got, &desc_a) == 0x42);
            } else {
                assert(call_submit_dcb_desc(dcb_got, &desc_nop) == 0x42);
            }
        }
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls >= 1u);

    /* Subtest 4: 1080p display (1920x1080) still arms cleanly on 1280x720 -> 1920x1080! */
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    cfg.output_width  = 1920u;
    cfg.output_height = 1080u;
    assert(opti_adapter_install_active(&ctx) == 0);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_1080p; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 1280u && g_probe_splice_last_in.render_height == 720u);
    assert(g_probe_splice_last_in.output_width == 1920u && g_probe_splice_last_in.output_height == 1080u);

    /* Subtest 5a: Bogus 5056x800(0x84) / 6246x3721(0x84) NEVER pollute hdr_disp or latch gameplay_seen! */
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;
    assert(opti_adapter_install_active(&ctx) == 0);
    desc.words = dcb_bogus; desc.word_count = 64u;
    for (i = 0u; i < 20u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            assert(strstr(logs[li], "hdr_gp") == NULL);
            assert(strstr(logs[li], "5056x800") == NULL);
            assert(strstr(logs[li], "6246x3721") == NULL);
        }
    }

    /* Subtest 5b: Read-only ACB stops walking (0 lock contention!) once B18 gameplay burst fires! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 1024u; ++i) { acb_big[i] = 0xFFFF1000u; }
    acb_big[0]  = pm4_hdr3(0x76u, 4u); acb_big[1]  = 0x0240u;
    acb_big[2]  = (uint32_t)(acbh_va & 0xFFFFFFFFull); acb_big[3] = (uint32_t)(acbh_va >> 32);
    acb_big[4]  = 0xC0031502u; acb_big[5]  = 480u; acb_big[6]  = 270u; acb_big[7]  = 1u; acb_big[8]  = 1u;
    acb_big[9]  = 0xC0031502u; acb_big[10] = 480u; acb_big[11] = 270u; acb_big[12] = 1u; acb_big[13] = 1u;
    desc.words = acb_big; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 32u);
    /* Submit 100 MORE large ACBs after B18 fired -> MUST walk 0 more dispatches (zero seq contention!) */
    for (i = 0u; i < 100u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 32u);
    assert(g_probe_splice_after_calls == 0u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_display_res_gate_multisite_streak_burst_sampler_and_aspect_guard\n");
}

/* =========================================================================
 * Test 40: Dual-4K True-HDR Pass 2b Fallback (Direct Depth+MV Guarded),
 *          Strict-Upscale Priority & Live Lock Upgrade, & 1-Shot Late-Gameplay
 *          DCB Census (B25, sample_seq >= 2200..2500)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_dual_4k_hdr_fallback_strict_upscale_upgrade_and_late_census(void) {
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        tbl_dual4k[1024];
    static uint32_t        tbl_bloom4k[1024];
    static uint32_t        tbl_strict[1024];
    static uint32_t        dcb_dual4k[64];
    static uint32_t        dcb_bloom4k[64];
    static uint32_t        dcb_1d_4k[64];
    static uint32_t        dcb_both[64];
    static uint32_t        dcb_strict[64];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               dual_va, bloom_va, strict_va;
    uint32_t               i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* 1. Exact live PBZ 4d7f417 dual-4K DCB:0 table:
     *    SRV 3840x2160(0x24)@1360000000 + Depth 0x16 + MV 0x41 + UAV 3840x2160(0x24)@135a600000 */
    memset(tbl_dual4k, 0, sizeof(tbl_dual4k));
    make_gfx10_tsharp_sw(&tbl_dual4k[0u / 4u],  UINT64_C(0x1360000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k[32u / 4u], UINT64_C(0x1320600000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k[64u / 4u], UINT64_C(0x11feaf0000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k[96u / 4u], UINT64_C(0x135a600000), 3840u, 2160u, 0x24u, 27u);
    dual_va = (uint64_t)(uintptr_t)tbl_dual4k;

    /* 2. Bloom/Tonemap 4K table (2 distinct 3840x2160(0x24), NO Depth/MV — MUST fail closed!) */
    memset(tbl_bloom4k, 0, sizeof(tbl_bloom4k));
    make_gfx10_tsharp_sw(&tbl_bloom4k[0u / 4u],  UINT64_C(0x1410000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_bloom4k[32u / 4u], UINT64_C(0x1420000000), 3840u, 2160u, 0x24u, 27u);
    bloom_va = (uint64_t)(uintptr_t)tbl_bloom4k;

    /* 3. Strict-upscaling 2720x1532 -> 3840x2160 table */
    memset(tbl_strict, 0, sizeof(tbl_strict));
    make_gfx10_tsharp_sw(&tbl_strict[0u / 4u],  UINT64_C(0x1510000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[32u / 4u], UINT64_C(0x1520000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[64u / 4u], UINT64_C(0x1530000000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[96u / 4u], UINT64_C(0x1540000000), 3840u, 2160u, 0x47u, 27u);
    strict_va = (uint64_t)(uintptr_t)tbl_strict;

    for (i = 0u; i < 64u; ++i) {
        dcb_dual4k[i]  = 0xFFFF1000u;
        dcb_bloom4k[i] = 0xFFFF1000u;
        dcb_1d_4k[i]   = 0xFFFF1000u;
        dcb_both[i]    = 0xFFFF1000u;
        dcb_strict[i]  = 0xFFFF1000u;
    }
    dcb_dual4k[0] = pm4_hdr3(0x76u, 4u); dcb_dual4k[1] = 0x0240u;
    dcb_dual4k[2] = (uint32_t)(dual_va & 0xFFFFFFFFull); dcb_dual4k[3] = (uint32_t)(dual_va >> 32);
    dcb_dual4k[4] = 0xC0031502u; dcb_dual4k[5] = 480u; dcb_dual4k[6] = 270u; dcb_dual4k[7] = 1u; dcb_dual4k[8] = 1u;

    dcb_bloom4k[0] = pm4_hdr3(0x76u, 4u); dcb_bloom4k[1] = 0x0240u;
    dcb_bloom4k[2] = (uint32_t)(bloom_va & 0xFFFFFFFFull); dcb_bloom4k[3] = (uint32_t)(bloom_va >> 32);
    dcb_bloom4k[4] = 0xC0031502u; dcb_bloom4k[5] = 480u; dcb_bloom4k[6] = 270u; dcb_bloom4k[7] = 1u; dcb_bloom4k[8] = 1u;

    dcb_1d_4k[0] = pm4_hdr3(0x76u, 4u); dcb_1d_4k[1] = 0x0240u;
    dcb_1d_4k[2] = (uint32_t)(dual_va & 0xFFFFFFFFull); dcb_1d_4k[3] = (uint32_t)(dual_va >> 32);
    dcb_1d_4k[4] = 0xC0031502u; dcb_1d_4k[5] = 4080u; dcb_1d_4k[6] = 1u; dcb_1d_4k[7] = 1u; dcb_1d_4k[8] = 1u;

    /* Strict upscale (240x135) BEFORE dual-4K (480x270) in same DCB: strict (6500+W) MUST beat dual-4K (5000+W)! */
    dcb_both[0]  = pm4_hdr3(0x76u, 4u); dcb_both[1]  = 0x0240u;
    dcb_both[2]  = (uint32_t)(strict_va & 0xFFFFFFFFull); dcb_both[3]  = (uint32_t)(strict_va >> 32);
    dcb_both[4]  = 0xC0031502u; dcb_both[5]  = 240u; dcb_both[6]  = 135u; dcb_both[7]  = 1u; dcb_both[8]  = 1u;
    dcb_both[9]  = pm4_hdr3(0x76u, 4u); dcb_both[10] = 0x0240u;
    dcb_both[11] = (uint32_t)(dual_va & 0xFFFFFFFFull);   dcb_both[12] = (uint32_t)(dual_va >> 32);
    dcb_both[13] = 0xC0031502u; dcb_both[14] = 480u; dcb_both[15] = 270u; dcb_both[16] = 1u; dcb_both[17] = 1u;

    dcb_strict[0] = pm4_hdr3(0x76u, 4u); dcb_strict[1] = 0x0240u;
    dcb_strict[2] = (uint32_t)(strict_va & 0xFFFFFFFFull); dcb_strict[3] = (uint32_t)(strict_va >> 32);
    dcb_strict[4] = 0xC0031502u; dcb_strict[5] = 240u; dcb_strict[6] = 135u; dcb_strict[7] = 1u; dcb_strict[8] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Subtest 1: Dual-4K DCB:0 480x270 (distinct SRV + UAV 0x24 + Depth + MV) arms on hit #3 & fast-paths #4! */
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_dual4k; desc.word_count = 64u; desc._pad = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 2u); /* #3 arms+splices, #4 fast-paths! */
    assert(g_probe_splice_last_in.render_width == 3840u && g_probe_splice_last_in.render_height == 2160u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
    {
        uint64_t col_va = (((uint64_t)(g_probe_splice_last_in.color.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.color.words[0]) << 8;
        uint64_t out_va = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
        assert(col_va == UINT64_C(0x1360000000));
        assert(out_va == UINT64_C(0x135a600000));
        assert(col_va != out_va);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strstr(diag.matched_roles_summary, "color=3840x2160(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=3840x2160(0x24)") != NULL);
    assert(strcmp(diag.missing_roles_summary, "none") == 0);

    /* Subtest 2: Same-res 4K without Depth/MV (Bloom/Tonemap) AND 1D 4K-only (4080x1x1) strictly fail closed! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_bloom4k; desc.word_count = 64u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    desc.words = dcb_1d_4k; desc.word_count = 64u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_clusters_found == 0u);
    assert(opti_probe_is_splice_armed() == 0);
    assert(g_probe_splice_after_calls == 0u);

    /* Subtest 3a: Strict-upscaling (2720x1532->3840x2160) outscores dual-4K in same DCB! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_both; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);

    /* Subtest 3b: Armed dual-4K lock cleanly upgrades to strict-upscaling 240x135 after 3 periodic full hits! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_dual4k; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_last_in.render_width == 3840u);
    /* Submit strict-upscaling 240x135 across 96 submits (sub_n = 32, 64, 96 hit periodic full walks -> upgrade!) */
    desc.words = dcb_strict; desc.word_count = 64u;
    for (i = 0u; i < 96u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    /* One more submit verifies fast-path now matches upgraded 240x135 (2720x1532 -> 3840x2160)! */
    {
        uint32_t before_fp = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_fp + 1u);
        assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
        assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    }
    {
        int saw_init_arm = 0, saw_upg_arm = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 480x270 3840x2160->3840x2160") != NULL) {
                saw_init_arm++;
            }
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 240x135 2720x1532->3840x2160") != NULL) {
                saw_upg_arm++;
            }
        }
        assert(saw_init_arm == 1 && saw_upg_arm == 1);
    }

    /* Subtest 4: Late-gameplay DCB census (B25) across submits 2200..2500 emits census_h & census_c ONCE! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_dual4k; desc.word_count = 64u;
    for (i = 0u; i < 2600u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        int saw_ch = 0, saw_cc = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] census_h:") != NULL &&
                strstr(logs[li], "480x270x1(h2:3840x2160->3840x2160,d1,m1,n") != NULL) {
                saw_ch++;
            }
            if (strstr(logs[li], "[autodetect] census_c:") != NULL &&
                strstr(logs[li], "480x270(3840x2160[24]->3840x2160[24],n") != NULL) {
                saw_cc++;
            }
        }
        assert(saw_ch == 1 && saw_cc == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_dual_4k_hdr_fallback_strict_upscale_upgrade_and_late_census\n");
}

/* =========================================================================
 * Test 41: Iterative CHAIN (16 Segments @ call_depth==0 + Self-Loop Cycle),
 *          Pass 2b Dual-4K w/ 1920x1080(0x32) (& <4K True-HDR Preserved),
 *          & Menu-Proof Late-Gameplay 4-Probe Locator (B27: gp_acb_h,
 *          gp_dcb_4k, gp_ps CB_COLOR0+PS_UD, gp_2064 @base_hi, Auto-Reset,
 *          1-Shot, & Post-B27 Zero ACB Contention)
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_iterative_chain_pass2b_dual4k_and_b27_four_probe_locator(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
    OptiSharedState       *shm;
    static OptiAutoDiag    diag;
    static OptiProbeResult probe_res;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        chain_segs[16][16];
    static uint32_t        chain_loop[16];
    static uint32_t        tbl_strict[1024];
    static uint32_t        tbl_dual4k_32[1024];
    static uint32_t        tbl_sub4k_vs_dual[1024];
    static uint32_t        tbl_dual4k_menu[1024];
    static uint32_t        tbl_menu_single[1024];
    static uint32_t        tbl_acb_b18[1024];
    static uint32_t        tbl_acb_gp_dir[1024];
    static uint32_t        tbl_acb_gp_ind[1024];
    static uint32_t        tbl_dcb4k[1024];
    static uint32_t        tbl_ps_hdr[1024];
    static uint32_t        tbl_2064[1024];
    static uint32_t        dcb_dual4k_32[64];
    static uint32_t        dcb_sub4k_vs_dual[64];
    static uint32_t        dcb_dual4k_menu[64];
    static uint32_t        dcb_menu_ps[64];
    static uint32_t        dcb_gp_c0[16];
    static uint32_t        dcb_gp_c1[16];
    static uint32_t        dcb_gp_c2[16];
    static uint32_t        dcb_gp_tail[64];
    static uint32_t        acb_b18_big[1024];
    static uint32_t        acb_menu_small[64];
    static uint32_t        acb_gp_small[64];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               strict_va, d4k32_va, sub_vs_va, d4km_va, menus_va;
    uint64_t               acbb18_va, acbdir_va, acbind_va, dcb4k_va, pshdr_va, t2064_va;
    uint32_t               i, s, p;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Strict upscale table for 16-segment CHAIN test: 2720x1532(0x24) -> 3840x2160(0x47) */
    memset(tbl_strict, 0, sizeof(tbl_strict));
    make_gfx10_tsharp_sw(&tbl_strict[0u / 4u],  UINT64_C(0x1510000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[32u / 4u], UINT64_C(0x1520000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[64u / 4u], UINT64_C(0x1530000000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[96u / 4u], UINT64_C(0x1540000000), 3840u, 2160u, 0x47u, 27u);
    strict_va = (uint64_t)(uintptr_t)tbl_strict;

    /* 16-segment CHAIN (hops 0..15 > OPTI_PROBE_LIVE_MAX_DEPTH=8!) ending with TSR dispatch at call_depth==0 */
    for (s = 0u; s < 16u; ++s) {
        for (i = 0u; i < 16u; ++i) { chain_segs[s][i] = 0xFFFF1000u; }
    }
    for (s = 0u; s < 15u; ++s) {
        uint64_t next_va = (uint64_t)(uintptr_t)chain_segs[s + 1u];
        chain_segs[s][0] = pm4_hdr3(0x3Fu, 4u);
        chain_segs[s][1] = (uint32_t)(next_va & 0xFFFFFFFFull);
        chain_segs[s][2] = (uint32_t)((next_va >> 32) & 0xFFFFu);
        chain_segs[s][3] = 16u | (1u << 20); /* CHAIN bit 20 == 1 */
    }
    chain_segs[15][0] = pm4_hdr3(0x76u, 4u);
    chain_segs[15][1] = 0x0240u;
    chain_segs[15][2] = (uint32_t)(strict_va & 0xFFFFFFFFull);
    chain_segs[15][3] = (uint32_t)(strict_va >> 32);
    chain_segs[15][4] = 0xC0031502u;
    chain_segs[15][5] = 240u; chain_segs[15][6] = 135u; chain_segs[15][7] = 1u; chain_segs[15][8] = 1u;

    /* Self-loop CHAIN buffer (cycle safety check!) */
    for (i = 0u; i < 16u; ++i) { chain_loop[i] = 0xFFFF1000u; }
    {
        uint64_t loop_va = (uint64_t)(uintptr_t)chain_loop;
        chain_loop[0] = pm4_hdr3(0x76u, 4u);
        chain_loop[1] = 0x0240u;
        chain_loop[2] = (uint32_t)(strict_va & 0xFFFFFFFFull);
        chain_loop[3] = (uint32_t)(strict_va >> 32);
        chain_loop[4] = 0xC0031502u;
        chain_loop[5] = 240u; chain_loop[6] = 135u; chain_loop[7] = 1u; chain_loop[8] = 1u;
        chain_loop[9]  = pm4_hdr3(0x3Fu, 4u);
        chain_loop[10] = (uint32_t)(loop_va & 0xFFFFFFFFull);
        chain_loop[11] = (uint32_t)((loop_va >> 32) & 0xFFFFu);
        chain_loop[12] = 16u | (1u << 20); /* Self-loop CHAIN! */
    }

    /* Pass 2b table A: exact live PBZ 31b88b8 480x270 (dual 4K 0x24 + Depth + MV + 1920x1080 0x32!) */
    memset(tbl_dual4k_32, 0, sizeof(tbl_dual4k_32));
    make_gfx10_tsharp_sw(&tbl_dual4k_32[0u / 4u],   UINT64_C(0x1360000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_32[32u / 4u],  UINT64_C(0x1320600000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_32[64u / 4u],  UINT64_C(0x11feaf0000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_32[96u / 4u],  UINT64_C(0x135a600000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_32[128u / 4u], UINT64_C(0x1370000000), 1920u, 1080u, 0x32u, 27u);
    d4k32_va = (uint64_t)(uintptr_t)tbl_dual4k_32;

    /* Pass 2b table B: dual 4K 0x24 + genuine <4K true-HDR 2720x1532(0x24) -> MUST NOT override! */
    memset(tbl_sub4k_vs_dual, 0, sizeof(tbl_sub4k_vs_dual));
    make_gfx10_tsharp_sw(&tbl_sub4k_vs_dual[0u / 4u],   UINT64_C(0x1360000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_sub4k_vs_dual[32u / 4u],  UINT64_C(0x1320600000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_sub4k_vs_dual[64u / 4u],  UINT64_C(0x11feaf0000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_sub4k_vs_dual[96u / 4u],  UINT64_C(0x135a600000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_sub4k_vs_dual[128u / 4u], UINT64_C(0x1380000000), 2720u, 1532u, 0x24u, 27u);
    sub_vs_va = (uint64_t)(uintptr_t)tbl_sub4k_vs_dual;

    /* Non-strict menu dual-4K table (arms splice_armed=1 while splice_strict_armed=0!) */
    memset(tbl_dual4k_menu, 0, sizeof(tbl_dual4k_menu));
    make_gfx10_tsharp_sw(&tbl_dual4k_menu[0u / 4u],  UINT64_C(0x1610000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_menu[32u / 4u], UINT64_C(0x1620000000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_menu[64u / 4u], UINT64_C(0x1630000000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k_menu[96u / 4u], UINT64_C(0x1640000000), 3840u, 2160u, 0x24u, 27u);
    d4km_va = (uint64_t)(uintptr_t)tbl_dual4k_menu;

    /* Menu-only single-4K table (NO <disp true-HDR!) */
    memset(tbl_menu_single, 0, sizeof(tbl_menu_single));
    make_gfx10_tsharp_sw(&tbl_menu_single[0u / 4u],  UINT64_C(0x1710000000), 3840u, 2160u, 0x24u, 27u);
    menus_va = (uint64_t)(uintptr_t)tbl_menu_single;

    /* ACB B18 menu-only 2x4K table (NO <disp true-HDR!) */
    memset(tbl_acb_b18, 0, sizeof(tbl_acb_b18));
    make_gfx10_tsharp_sw(&tbl_acb_b18[0u / 4u],  UINT64_C(0x1810000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_b18[32u / 4u], UINT64_C(0x1820000000), 3840u, 2160u, 0x47u, 27u);
    acbb18_va = (uint64_t)(uintptr_t)tbl_acb_b18;

    /* Probe A ACB gameplay direct table: 2720x1532(0x24) -> 3840x2160(0x47) + Depth + MV */
    memset(tbl_acb_gp_dir, 0, sizeof(tbl_acb_gp_dir));
    make_gfx10_tsharp_sw(&tbl_acb_gp_dir[0u / 4u],  UINT64_C(0x1910000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_gp_dir[32u / 4u], UINT64_C(0x1920000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_gp_dir[64u / 4u], UINT64_C(0x1930000000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_gp_dir[96u / 4u], UINT64_C(0x1940000000), 3840u, 2160u, 0x47u, 27u);
    acbdir_va = (uint64_t)(uintptr_t)tbl_acb_gp_dir;

    /* Probe A ACB gameplay indirect 0x16 table: 2720x1532(0x24) -> 3840x2160(0x32) (hdr_distinct==1!) */
    memset(tbl_acb_gp_ind, 0, sizeof(tbl_acb_gp_ind));
    make_gfx10_tsharp_sw(&tbl_acb_gp_ind[0u / 4u],  UINT64_C(0x1950000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_acb_gp_ind[32u / 4u], UINT64_C(0x1960000000), 3840u, 2160u, 0x32u, 27u);
    acbind_va = (uint64_t)(uintptr_t)tbl_acb_gp_ind;

    /* Probe B DCB cross-res table: 2720x1532(0x24) -> 3840x2160(0x32) (hdr_distinct==1!) + Depth */
    memset(tbl_dcb4k, 0, sizeof(tbl_dcb4k));
    make_gfx10_tsharp_sw(&tbl_dcb4k[0u / 4u],  UINT64_C(0x1A10000000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dcb4k[32u / 4u], UINT64_C(0x1A20000000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_dcb4k[64u / 4u], UINT64_C(0x1A30000000), 3840u, 2160u, 0x32u, 27u);
    dcb4k_va = (uint64_t)(uintptr_t)tbl_dcb4k;

    /* Probe C PS_UD table: 2720x1532(0x24) true-HDR read by Pixel Shader outputting to 4K CB_COLOR0 fmt=9 */
    memset(tbl_ps_hdr, 0, sizeof(tbl_ps_hdr));
    make_gfx10_tsharp_sw(&tbl_ps_hdr[0u / 4u], UINT64_C(0x1B10000000), 2720u, 1532u, 0x24u, 27u);
    pshdr_va = (uint64_t)(uintptr_t)tbl_ps_hdr;

    /* Probe D 2064x1x1 3-HDR table: 1360x766[47]@11f893 + 2720x1532[24]@146420 + 2720x1532[47]@147000 + D + MV */
    memset(tbl_2064, 0, sizeof(tbl_2064));
    make_gfx10_tsharp_sw(&tbl_2064[0u / 4u],   UINT64_C(0x11f8930000), 1360u,  766u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_2064[32u / 4u],  UINT64_C(0x1200b20000), 1360u,  766u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_2064[64u / 4u],  UINT64_C(0x11f5f70000), 2720u, 1532u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_2064[96u / 4u],  UINT64_C(0x1464200000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_2064[128u / 4u], UINT64_C(0x1470000000), 2720u, 1532u, 0x47u, 27u);
    t2064_va = (uint64_t)(uintptr_t)tbl_2064;

    for (i = 0u; i < 64u; ++i) {
        dcb_dual4k_32[i]     = 0xFFFF1000u;
        dcb_sub4k_vs_dual[i] = 0xFFFF1000u;
        dcb_dual4k_menu[i]   = 0xFFFF1000u;
        dcb_menu_ps[i]       = 0xFFFF1000u;
        dcb_gp_tail[i]       = 0xFFFF1000u;
        acb_menu_small[i]    = 0xFFFF1000u;
        acb_gp_small[i]      = 0xFFFF1000u;
    }
    for (i = 0u; i < 16u; ++i) {
        dcb_gp_c0[i] = 0xFFFF1000u;
        dcb_gp_c1[i] = 0xFFFF1000u;
        dcb_gp_c2[i] = 0xFFFF1000u;
    }

    dcb_dual4k_32[0] = pm4_hdr3(0x76u, 4u); dcb_dual4k_32[1] = 0x0240u;
    dcb_dual4k_32[2] = (uint32_t)(d4k32_va & 0xFFFFFFFFull); dcb_dual4k_32[3] = (uint32_t)(d4k32_va >> 32);
    dcb_dual4k_32[4] = 0xC0031502u; dcb_dual4k_32[5] = 480u; dcb_dual4k_32[6] = 270u; dcb_dual4k_32[7] = 1u; dcb_dual4k_32[8] = 1u;

    dcb_sub4k_vs_dual[0] = pm4_hdr3(0x76u, 4u); dcb_sub4k_vs_dual[1] = 0x0240u;
    dcb_sub4k_vs_dual[2] = (uint32_t)(sub_vs_va & 0xFFFFFFFFull); dcb_sub4k_vs_dual[3] = (uint32_t)(sub_vs_va >> 32);
    dcb_sub4k_vs_dual[4] = 0xC0031502u; dcb_sub4k_vs_dual[5] = 480u; dcb_sub4k_vs_dual[6] = 270u; dcb_sub4k_vs_dual[7] = 1u; dcb_sub4k_vs_dual[8] = 1u;

    dcb_dual4k_menu[0] = pm4_hdr3(0x76u, 4u); dcb_dual4k_menu[1] = 0x0240u;
    dcb_dual4k_menu[2] = (uint32_t)(d4km_va & 0xFFFFFFFFull); dcb_dual4k_menu[3] = (uint32_t)(d4km_va >> 32);
    dcb_dual4k_menu[4] = 0xC0031502u; dcb_dual4k_menu[5] = 480u; dcb_dual4k_menu[6] = 270u; dcb_dual4k_menu[7] = 1u; dcb_dual4k_menu[8] = 1u;

    /* Menu DCB: 4K CB_COLOR0 draw with 3840x2160-only PS_UD (NO <disp true-HDR!) */
    p = 0u;
    dcb_menu_ps[p++] = pm4_hdr3(0x69u, 3u); dcb_menu_ps[p++] = 0x008Eu; dcb_menu_ps[p++] = 0xFu;
    dcb_menu_ps[p++] = pm4_hdr3(0x69u, 3u); dcb_menu_ps[p++] = 0x031Cu; dcb_menu_ps[p++] = (10u << 2);
    dcb_menu_ps[p++] = pm4_hdr3(0x69u, 3u); dcb_menu_ps[p++] = 0x03B0u;
    dcb_menu_ps[p++] = ((3840u - 1u) << 14) | (2160u - 1u);
    dcb_menu_ps[p++] = pm4_hdr3(0x76u, 4u); dcb_menu_ps[p++] = 0x000Cu;
    dcb_menu_ps[p++] = (uint32_t)(menus_va & 0xFFFFFFFFull); dcb_menu_ps[p++] = (uint32_t)(menus_va >> 32);
    dcb_menu_ps[p++] = pm4_hdr3(0x2Du, 3u); dcb_menu_ps[p++] = 3u; dcb_menu_ps[p++] = 2u;

    /* Gameplay 3-hop CHAIN DCB carrying Probe B (240x135), Probe C (PS m=3), & Probe D (2064x1x1) */
    {
        uint64_t c1_va = (uint64_t)(uintptr_t)dcb_gp_c1;
        uint64_t c2_va = (uint64_t)(uintptr_t)dcb_gp_c2;
        uint64_t ct_va = (uint64_t)(uintptr_t)dcb_gp_tail;
        dcb_gp_c0[0] = pm4_hdr3(0x3Fu, 4u);
        dcb_gp_c0[1] = (uint32_t)(c1_va & 0xFFFFFFFFull);
        dcb_gp_c0[2] = (uint32_t)((c1_va >> 32) & 0xFFFFu);
        dcb_gp_c0[3] = 16u | (1u << 20);
        dcb_gp_c1[0] = pm4_hdr3(0x3Fu, 4u);
        dcb_gp_c1[1] = (uint32_t)(c2_va & 0xFFFFFFFFull);
        dcb_gp_c1[2] = (uint32_t)((c2_va >> 32) & 0xFFFFu);
        dcb_gp_c1[3] = 16u | (1u << 20);
        dcb_gp_c2[0] = pm4_hdr3(0x3Fu, 4u);
        dcb_gp_c2[1] = (uint32_t)(ct_va & 0xFFFFFFFFull);
        dcb_gp_c2[2] = (uint32_t)((ct_va >> 32) & 0xFFFFu);
        dcb_gp_c2[3] = 64u | (1u << 20);
    }
    p = 0u;
    /* Probe B dispatch: 240x135x1 (2720x1532[24]->3840x2160[32], d1, m0) */
    dcb_gp_tail[p++] = pm4_hdr3(0x76u, 4u); dcb_gp_tail[p++] = 0x0240u;
    dcb_gp_tail[p++] = (uint32_t)(dcb4k_va & 0xFFFFFFFFull); dcb_gp_tail[p++] = (uint32_t)(dcb4k_va >> 32);
    dcb_gp_tail[p++] = 0xC0031502u;
    dcb_gp_tail[p++] = 240u; dcb_gp_tail[p++] = 135u; dcb_gp_tail[p++] = 1u; dcb_gp_tail[p++] = 1u;
    /* Probe C draw: SET_CONTEXT_REG 0x69 4K CB_COLOR0 fmt=9 + PS_UD 2720x1532[24] + DRAW_INDEX_AUTO 0x2D */
    dcb_gp_tail[p++] = pm4_hdr3(0x69u, 3u); dcb_gp_tail[p++] = 0x008Eu; dcb_gp_tail[p++] = 0xFu;
    dcb_gp_tail[p++] = pm4_hdr3(0x69u, 3u); dcb_gp_tail[p++] = 0x031Cu; dcb_gp_tail[p++] = (9u << 2);
    dcb_gp_tail[p++] = pm4_hdr3(0x69u, 3u); dcb_gp_tail[p++] = 0x03B0u;
    dcb_gp_tail[p++] = ((3840u - 1u) << 14) | (2160u - 1u);
    dcb_gp_tail[p++] = pm4_hdr3(0x76u, 4u); dcb_gp_tail[p++] = 0x000Cu;
    dcb_gp_tail[p++] = (uint32_t)(pshdr_va & 0xFFFFFFFFull); dcb_gp_tail[p++] = (uint32_t)(pshdr_va >> 32);
    dcb_gp_tail[p++] = pm4_hdr3(0x2Du, 3u); dcb_gp_tail[p++] = 3u; dcb_gp_tail[p++] = 2u;
    /* Probe D dispatch: 2064x1x1 (3 distinct true-HDR + Depth 1360x766[16] + MV 2720x1532[41]) */
    dcb_gp_tail[p++] = pm4_hdr3(0x76u, 4u); dcb_gp_tail[p++] = 0x0240u;
    dcb_gp_tail[p++] = (uint32_t)(t2064_va & 0xFFFFFFFFull); dcb_gp_tail[p++] = (uint32_t)(t2064_va >> 32);
    dcb_gp_tail[p++] = 0xC0031502u;
    dcb_gp_tail[p++] = 2064u; dcb_gp_tail[p++] = 1u; dcb_gp_tail[p++] = 1u; dcb_gp_tail[p++] = 1u;
    assert(p <= 64u);

    /* Large ACB to trigger B18 cleanly (16 submits x 2 dispatches = 32 dispatches -> B18 fires!) */
    for (i = 0u; i < 1024u; ++i) { acb_b18_big[i] = 0xFFFF1000u; }
    acb_b18_big[0]  = pm4_hdr3(0x76u, 4u); acb_b18_big[1]  = 0x0240u;
    acb_b18_big[2]  = (uint32_t)(acbb18_va & 0xFFFFFFFFull); acb_b18_big[3] = (uint32_t)(acbb18_va >> 32);
    acb_b18_big[4]  = 0xC0031502u; acb_b18_big[5]  = 160u; acb_b18_big[6]  = 90u; acb_b18_big[7]  = 1u; acb_b18_big[8]  = 1u;
    acb_b18_big[9]  = 0xC0031502u; acb_b18_big[10] = 160u; acb_b18_big[11] = 90u; acb_b18_big[12] = 1u; acb_b18_big[13] = 1u;

    /* Menu ACB during 2200..2349 (160x90x1 menu contamination that MUST be wiped by auto-reset!) */
    acb_menu_small[0] = pm4_hdr3(0x76u, 4u); acb_menu_small[1] = 0x0240u;
    acb_menu_small[2] = (uint32_t)(acbb18_va & 0xFFFFFFFFull); acb_menu_small[3] = (uint32_t)(acbb18_va >> 32);
    acb_menu_small[4] = 0xC0031502u; acb_menu_small[5] = 160u; acb_menu_small[6] = 90u; acb_menu_small[7] = 1u; acb_menu_small[8] = 1u;

    /* Gameplay ACB (Probe A): direct 480x270x1 (2720x1532->3840x2160[47]) + indirect 0x16 (2720x1532->3840x2160[32]) */
    p = 0u;
    acb_gp_small[p++] = pm4_hdr3(0x76u, 4u); acb_gp_small[p++] = 0x0240u;
    acb_gp_small[p++] = (uint32_t)(acbdir_va & 0xFFFFFFFFull); acb_gp_small[p++] = (uint32_t)(acbdir_va >> 32);
    acb_gp_small[p++] = 0xC0031502u;
    acb_gp_small[p++] = 480u; acb_gp_small[p++] = 270u; acb_gp_small[p++] = 1u; acb_gp_small[p++] = 1u;
    acb_gp_small[p++] = pm4_hdr3(0x76u, 4u); acb_gp_small[p++] = 0x0240u;
    acb_gp_small[p++] = (uint32_t)(acbind_va & 0xFFFFFFFFull); acb_gp_small[p++] = (uint32_t)(acbind_va >> 32);
    acb_gp_small[p++] = pm4_hdr3(0x16u, 3u); acb_gp_small[p++] = 0u; acb_gp_small[p++] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* Subtest 1: 16-segment iterative CHAIN reaches segment #16 at call_depth==0 + self-loop CHAIN safety */
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = chain_segs[0]; desc.word_count = 16u; desc._pad = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 2u); /* #3 arms+splices, #4 fast-paths through all 16 CHAIN segments! */
    assert(g_probe_splice_last_in.dcb_splice_depth == 0u);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);

    memset(&probe_res, 0, sizeof(probe_res));
    assert(opti_probe_analyze_pm4(chain_loop, 16u, 3840u, 2160u, &probe_res) == 0);
    assert(probe_res.status == (uint32_t)OPTI_PROBE_DONE);
    assert(probe_res.total_dispatches == 1u); /* Self-loop CHAIN stops cleanly on hop #1! */

    /* Subtest 2a: Pass 2b Dual-4K true-HDR wins even when 1920x1080(0x32) is present */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_dual4k_32; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 3840u && g_probe_splice_last_in.output_width == 3840u);
    {
        uint64_t col_va = (((uint64_t)(g_probe_splice_last_in.color.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.color.words[0]) << 8;
        uint64_t out_va = (((uint64_t)(g_probe_splice_last_in.output.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.output.words[0]) << 8;
        assert(col_va == UINT64_C(0x1360000000));
        assert(out_va == UINT64_C(0x135a600000));
    }

    /* Subtest 2b: Genuine <4K true-HDR (2720x1532[24]) is NEVER overridden by Dual-4K fallback! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_sub4k_vs_dual; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_last_in.render_width == 2720u && g_probe_splice_last_in.render_height == 1532u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    {
        uint64_t col_va = (((uint64_t)(g_probe_splice_last_in.color.words[1] & 0xFFu) << 32) |
                           (uint64_t)g_probe_splice_last_in.color.words[0]) << 8;
        assert(col_va == UINT64_C(0x1380000000));
    }

    /* Subtests 3, 4, 5, 6: B18 shutdown -> non-strict dual-4K arm -> menu contamination (2200..2349) ->
     *                      gameplay auto-reset (2350) -> 1-in-5 ACB re-open (direct+0x16, read-only) +
     *                      DCB Probe B (hdr_distinct==1 0x32) + PS Probe C (CB_COLOR0 fmt=9 m=3) +
     *                      2064x1x1 Probe D (3-HDR @base_hi) -> 1-shot B27 -> post-B27 0% ACB overhead! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;

    /* 3a: Fire B18 on 16 large ACBs, then verify 10 more ACBs walk 0 dispatches (B18 gate active!) */
    desc.words = acb_b18_big; desc.word_count = 1024u;
    for (i = 0u; i < 16u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 32u);
    for (i = 0u; i < 10u; ++i) {
        assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 32u);

    /* 3b: Arm non-strict menu dual-4K (splice_armed==1, splice_strict_armed==0) */
    desc.words = dcb_dual4k_menu; desc.word_count = 64u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);

    /* 3c: Advance total_sub_n from 29 to 2349 with menu-only DCB + menu ACB (pollutes gp_loc at 2200..2349!) */
    for (i = 0u; i < 2320u; ++i) {
        if ((i & 3u) == 0u) {
            desc.words = acb_menu_small; desc.word_count = 64u;
            assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
        } else {
            desc.words = dcb_menu_ps; desc.word_count = 64u;
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        }
    }
    assert(g_probe_splice_after_calls == 1u); /* Menu ACB/PS never splice! */

    /* 3d: Gameplay starts at total_sub_n == 2350! Trigger explicit manual probe for ACB (since loc_win_open
     * is gated behind armed != 0u so background gameplay never triggers a 2200..3000 ACB stutter storm!),
     * let DCB samples auto-reset & populate Probe B/C/D, and emit 1-shot B27! */
    for (i = 0u; i < 350u; ++i) {
        if ((i & 1u) == 0u) {
            desc.words = dcb_gp_c0; desc.word_count = 16u;
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        } else {
            if (i == 101u || i == 103u) {
                /* Explicit armed probe captures gameplay ACB into gp_loc after auto-reset! */
                assert(opti_adapter_trigger_probe(&ctx) == 0);
            }
            desc.words = acb_gp_small; desc.word_count = 64u;
            assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
        }
    }
    assert(g_probe_splice_after_calls == 1u); /* ACB + Probe B/C/D strictly read-only! */

    /* 3e: Post-B27 zero ACB overhead + 1-shot B27 verification past total_sub_n > 3100 */
    {
        uint64_t disp_after_b27;
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        disp_after_b27 = diag.dcb_dispatches_seen;

        desc.words = acb_gp_small; desc.word_count = 64u;
        for (i = 0u; i < 60u; ++i) {
            assert(((MultiFn)(uintptr_t)acb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
        }
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        assert(diag.dcb_dispatches_seen == disp_after_b27); /* 0% ACB walks after B27! */

        desc.words = dcb_gp_c0; desc.word_count = 16u;
        for (i = 0u; i < 500u; ++i) {
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        }
    }

    /* Verify all 4 B27 lines appeared EXACTLY ONCE with exact Probe A/B/C/D payloads & ZERO menu pollution! */
    {
        int saw_acb = 0, saw_dcb4k = 0, saw_ps = 0, saw_2064 = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] gp_acb_h(") != NULL) {
                saw_acb++;
                assert(strstr(logs[li], "480x270x1(h2:2720x1532->3840x2160[47],d1,m1,n") != NULL);
                assert(strstr(logs[li], "0x0x0(h1:2720x1532->3840x2160[32],d0,m0,n") != NULL);
                assert(strstr(logs[li], "160x90x1") == NULL); /* Menu auto-reset wiped 160x90x1! */
            }
            if (strstr(logs[li], "[autodetect] gp_dcb_4k(") != NULL) {
                saw_dcb4k++;
                assert(strstr(logs[li], ",ib3,tr0):") != NULL);
                assert(strstr(logs[li], "240x135x1(2720x1532[24]->3840x2160[32],d1,m0,n") != NULL);
            }
            if (strstr(logs[li], "[autodetect] gp_ps:") != NULL) {
                saw_ps++;
                assert(strstr(logs[li], "c=2720x1532[24] cb=3840x2160[9] m=3 n=") != NULL);
            }
            if (strstr(logs[li], "[autodetect] gp_2064(") != NULL) {
                saw_2064++;
                assert(strstr(logs[li], "gp_2064(2064x1,n") != NULL);
                assert(strstr(logs[li], "1360x766[47]@11f893") != NULL);
                assert(strstr(logs[li], "2720x1532[24]@146420") != NULL);
                assert(strstr(logs[li], "2720x1532[47]@147000") != NULL);
                assert(strstr(logs[li], "d=1360x766[16] m=2720x1532[41]") != NULL);
            }
        }
        assert(saw_acb == 1 && saw_dcb4k == 1 && saw_ps == 1 && saw_2064 == 1);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_iterative_chain_pass2b_dual4k_and_b27_four_probe_locator\n");
}

/* =========================================================================
 * Test 42: VMA Protection Cache (2-Tier Large TTL + Small Epoch Safety),
 *          0x64 / Non-CS 0x63 Fallthrough Fix, 480x270 Multi-Pass PBZ
 *          Disambiguation + CS_PGM Pinning + Early-Exit + 960x540 Fail-Closed,
 *          Same-Grid Dual-4K -> Strict Upgrade, & Shader-Permutation Self-Heal
 * ========================================================================= */
typedef struct VmaEpochStressArg {
    uint64_t addr;
    size_t   pg;
    uint32_t iters;
} VmaEpochStressArg;

static void *vma_epoch_stress_worker(void *arg) {
    const VmaEpochStressArg *st = (const VmaEpochStressArg *)arg;
    uint32_t                 it;
    for (it = 0u; it < st->iters; ++it) {
        opti_mem_vma_epoch_begin();
        opti_mem_vma_epoch_begin();
        assert(opti_mem_readable_span(st->addr, st->pg) == st->pg);
        opti_mem_vma_epoch_end();
        assert(opti_mem_readable_span(st->addr, st->pg) == st->pg);
        opti_mem_vma_epoch_end();
        /* Extra unmatched end() must remain a safe no-op */
        opti_mem_vma_epoch_end();
    }
    return NULL;
}

static OPTI_TEST_NOINLINE void test_vma_cache_fastpath_tsr_pgm_pinning_and_self_heal(void) {
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiSharedState       *shm;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    static uint32_t        tbl_tsr[1024];
    static uint32_t        tbl_bloom960[1024];
    static uint32_t        tbl_tonemap32[1024];
    static uint32_t        tbl_post4k[1024];
    static uint32_t        dcb_bloom960[64];
    static uint32_t        dcb_pbz_4pass[96];
    static uint32_t        trail_ib[64];
    static uint32_t        dcb_poison_64_63[64];
    static uint32_t        dcb_menu4k[320];
    static uint32_t        dcb_tsr_v1[320];
    static uint32_t        dcb_tsr_v2[320];
    static uint32_t        dcb_sibling_nop[320];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tsr_va, bloom_va, tm32_va, post4k_va;
    uint32_t               pass1_pkt_idx;
    uint32_t               chain_off;
    uint32_t               i, p;
    size_t                 nlog, li;

    /* 1. Lock-free 2-tier VMA protection cache: large >= 1 MiB TTL, small < 1 MiB epoch-only, invalidate, mprotect */
    {
        long     pg_l        = sysconf(_SC_PAGESIZE);
        size_t   pg          = (pg_l > 0) ? (size_t)pg_l : 4096u;
        size_t   big_sz      = 2u * 1024u * 1024u;
        size_t   small_sz    = pg * 2u;
        size_t   small_total = pg * 4u;
        uint8_t *big_map     = (uint8_t *)mmap(NULL, big_sz, PROT_READ | PROT_WRITE,
                                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        /* Sandwich small_map between two PROT_NONE guard pages so Linux's top-down
         * mmap allocator can never coalesce small_map into an adjacent >= 1 MiB VMA. */
        uint8_t *small_base  = (uint8_t *)mmap(NULL, small_total, PROT_NONE,
                                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        uint8_t *small_map;
        uint64_t h0, h1, h2, h3;
        assert(big_map != MAP_FAILED && small_base != MAP_FAILED);
        small_map = small_base + pg;
        assert(mprotect(small_map, small_sz, PROT_READ | PROT_WRITE) == 0);

        opti_mem_vma_cache_invalidate();
        h0 = opti_mem_vma_cache_hits();
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)big_map, 4096u) == 4096u);
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)big_map + 4096u, 4096u) == 4096u);
        h1 = opti_mem_vma_cache_hits();
        assert(h1 > h0);
        assert(opti_mem_is_writable((uint64_t)(uintptr_t)big_map, 4096u) == 1);
        assert(opti_mem_vma_cache_hits() > h1);

        /* O(1) invalidate forces miss on next probe, then hits again */
        opti_mem_vma_cache_invalidate();
        h2 = opti_mem_vma_cache_hits();
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)big_map, 4096u) == 4096u);
        assert(opti_mem_vma_cache_hits() == h2);
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)big_map, 4096u) == 4096u);
        assert(opti_mem_vma_cache_hits() == h2 + 1u);

        /* Small VMA (< 1 MiB): never cached outside epoch; cached inside epoch; instant mprotect(PROT_NONE) safety */
        h3 = opti_mem_vma_cache_hits();
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
        assert(opti_mem_vma_cache_hits() == h3);

        opti_mem_vma_epoch_begin();
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
        assert(opti_mem_is_writable((uint64_t)(uintptr_t)small_map, pg) == 1);
        assert(opti_mem_vma_cache_hits() >= h3 + 2u);
        opti_mem_vma_epoch_end();

        /* Nested epoch depth + >64 concurrent thread churn must never leak depth or brick slots */
        {
            uint64_t          h4;
            pthread_t         ths[72];
            VmaEpochStressArg warg;
            uint32_t          ti;

            opti_mem_vma_epoch_begin();
            opti_mem_vma_epoch_begin();
            h4 = opti_mem_vma_cache_hits();
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_vma_cache_hits() >= h4 + 1u);
            opti_mem_vma_epoch_end(); /* depth 2 -> 1: still inside same epoch */
            h4 = opti_mem_vma_cache_hits();
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_vma_cache_hits() >= h4 + 1u);
            opti_mem_vma_epoch_end(); /* depth 1 -> 0: slot freed cleanly */
            h4 = opti_mem_vma_cache_hits();
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_vma_cache_hits() == h4);

            warg.addr  = (uint64_t)(uintptr_t)small_map;
            warg.pg    = pg;
            warg.iters = 12u;
            for (ti = 0u; ti < 72u; ++ti) {
                assert(pthread_create(&ths[ti], NULL, vma_epoch_stress_worker, &warg) == 0);
            }
            for (ti = 0u; ti < 72u; ++ti) {
                assert(pthread_join(ths[ti], NULL) == 0);
            }

            /* After 72 threads (> 64 epoch slots) finish, slots must be clean and reusable */
            h4 = opti_mem_vma_cache_hits();
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_vma_cache_hits() == h4);
            opti_mem_vma_epoch_begin();
            h4 = opti_mem_vma_cache_hits();
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == pg);
            assert(opti_mem_vma_cache_hits() >= h4 + 1u);
            opti_mem_vma_epoch_end();
        }

        assert(mprotect(small_map, pg, PROT_NONE) == 0);
        assert(opti_mem_readable_span((uint64_t)(uintptr_t)small_map, pg) == 0u);
        assert(opti_mem_is_writable((uint64_t)(uintptr_t)small_map, pg) == 0);

        assert(munmap(big_map, big_sz) == 0);
        assert(munmap(small_base, small_total) == 0);
    }

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Pass 1 TSR table: 1920x1080(0x24) -> 3840x2160(0x24) + Depth 0x16 + MV 0x41 */
    memset(tbl_tsr, 0, sizeof(tbl_tsr));
    make_gfx10_tsharp_sw(&tbl_tsr[0u / 4u],  UINT64_C(0x2110000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[32u / 4u], UINT64_C(0x2120000000), 1920u, 1080u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[64u / 4u], UINT64_C(0x2130000000), 1920u, 1080u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[96u / 4u], UINT64_C(0x2140000000), 3840u, 2160u, 0x24u, 27u);
    tsr_va = (uint64_t)(uintptr_t)tbl_tsr;

    /* Pass 2 Quarter-res Bloom table: 960x540(0x24) -> 3840x2160(0x24) + Depth + MV (25% < 45% -> REJECTED!) */
    memset(tbl_bloom960, 0, sizeof(tbl_bloom960));
    make_gfx10_tsharp_sw(&tbl_bloom960[0u / 4u],  UINT64_C(0x2210000000),  960u,  540u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_bloom960[32u / 4u], UINT64_C(0x2220000000),  960u,  540u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_bloom960[64u / 4u], UINT64_C(0x2230000000),  960u,  540u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_bloom960[96u / 4u], UINT64_C(0x2240000000), 3840u, 2160u, 0x24u, 27u);
    bloom_va = (uint64_t)(uintptr_t)tbl_bloom960;

    /* Pass 3 Non-HDR 0x32 Tonemap table: 1920x1080(0x32) -> 3840x2160(0x32) + Depth + MV */
    memset(tbl_tonemap32, 0, sizeof(tbl_tonemap32));
    make_gfx10_tsharp_sw(&tbl_tonemap32[0u / 4u],  UINT64_C(0x2310000000), 1920u, 1080u, 0x32u, 27u);
    make_gfx10_tsharp_sw(&tbl_tonemap32[32u / 4u], UINT64_C(0x2320000000), 1920u, 1080u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_tonemap32[64u / 4u], UINT64_C(0x2330000000), 1920u, 1080u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_tonemap32[96u / 4u], UINT64_C(0x2340000000), 3840u, 2160u, 0x32u, 27u);
    tm32_va = (uint64_t)(uintptr_t)tbl_tonemap32;

    /* Pass 4 Dual-4K Post/Menu table: 3840x2160(0x47) -> 3840x2160(0x24) + Depth + MV */
    memset(tbl_post4k, 0, sizeof(tbl_post4k));
    make_gfx10_tsharp_sw(&tbl_post4k[0u / 4u],  UINT64_C(0x2410000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_post4k[32u / 4u], UINT64_C(0x2420000000), 3840u, 2160u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_post4k[64u / 4u], UINT64_C(0x2430000000), 3840u, 2160u, 0x41u, 27u);
    make_gfx10_tsharp_sw(&tbl_post4k[96u / 4u], UINT64_C(0x2440000000), 3840u, 2160u, 0x24u, 27u);
    post4k_va = (uint64_t)(uintptr_t)tbl_post4k;

    for (i = 0u; i < 64u; ++i) {
        dcb_bloom960[i]     = 0xFFFF1000u;
        trail_ib[i]         = 0xFFFF1000u;
        dcb_poison_64_63[i] = 0xFFFF1000u;
    }
    for (i = 0u; i < 96u; ++i) { dcb_pbz_4pass[i] = 0xFFFF1000u; }
    for (i = 0u; i < 320u; ++i) {
        dcb_menu4k[i]      = 0xFFFF1000u;
        dcb_tsr_v1[i]      = 0xFFFF1000u;
        dcb_tsr_v2[i]      = 0xFFFF1000u;
        dcb_sibling_nop[i] = 0xFFFF1000u;
    }

    /* Standalone 960x540->4K bloom DCB */
    p = 0u;
    dcb_bloom960[p++] = pm4_hdr3(0x76u, 4u); dcb_bloom960[p++] = 0x020Cu;
    dcb_bloom960[p++] = 0x00002200u; dcb_bloom960[p++] = 0x00000001u;
    dcb_bloom960[p++] = pm4_hdr3(0x76u, 4u); dcb_bloom960[p++] = 0x0240u;
    dcb_bloom960[p++] = (uint32_t)(bloom_va & 0xFFFFFFFFull); dcb_bloom960[p++] = (uint32_t)(bloom_va >> 32);
    dcb_bloom960[p++] = 0xC0031502u;
    dcb_bloom960[p++] = 480u; dcb_bloom960[p++] = 270u; dcb_bloom960[p++] = 1u; dcb_bloom960[p++] = 1u;

    /* Trailing IB (chained AFTER Pass 4 in fast-path to prove immediate early-exit after Pass 1!) */
    p = 0u;
    trail_ib[p++] = pm4_hdr3(0x76u, 4u); trail_ib[p++] = 0x020Cu;
    trail_ib[p++] = 0x00001100u; trail_ib[p++] = 0x00000001u; /* Same PGM_TSR! */
    trail_ib[p++] = pm4_hdr3(0x76u, 4u); trail_ib[p++] = 0x0240u;
    trail_ib[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull); trail_ib[p++] = (uint32_t)(tsr_va >> 32);
    trail_ib[p++] = 0xC0031502u;
    trail_ib[p++] = 480u; trail_ib[p++] = 270u; trail_ib[p++] = 1u; trail_ib[p++] = 1u;

    /* Realistic 4-pass PBZ 480x270 DCB: TSR(1920x1080) + Bloom(960x540) + Tonemap(0x32) + Post(4K->4K) */
    p = 0u;
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x020Cu;
    dcb_pbz_4pass[p++] = 0x00001100u; dcb_pbz_4pass[p++] = 0x00000001u; /* PGM_TSR */
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x0240u;
    dcb_pbz_4pass[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull); dcb_pbz_4pass[p++] = (uint32_t)(tsr_va >> 32);
    pass1_pkt_idx      = p;
    dcb_pbz_4pass[p++] = 0xC0031502u;
    dcb_pbz_4pass[p++] = 480u; dcb_pbz_4pass[p++] = 270u; dcb_pbz_4pass[p++] = 1u; dcb_pbz_4pass[p++] = 1u;
    /* Pass 2: 960x540->4K Bloom @ PGM_BLOOM */
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x020Cu;
    dcb_pbz_4pass[p++] = 0x00002200u; dcb_pbz_4pass[p++] = 0x00000001u;
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x0240u;
    dcb_pbz_4pass[p++] = (uint32_t)(bloom_va & 0xFFFFFFFFull); dcb_pbz_4pass[p++] = (uint32_t)(bloom_va >> 32);
    dcb_pbz_4pass[p++] = 0xC0031502u;
    dcb_pbz_4pass[p++] = 480u; dcb_pbz_4pass[p++] = 270u; dcb_pbz_4pass[p++] = 1u; dcb_pbz_4pass[p++] = 1u;
    /* Pass 3: 1920x1080[0x32]->4K[0x32] Tonemap @ PGM_TONEMAP */
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x020Cu;
    dcb_pbz_4pass[p++] = 0x00003300u; dcb_pbz_4pass[p++] = 0x00000001u;
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x0240u;
    dcb_pbz_4pass[p++] = (uint32_t)(tm32_va & 0xFFFFFFFFull); dcb_pbz_4pass[p++] = (uint32_t)(tm32_va >> 32);
    dcb_pbz_4pass[p++] = 0xC0031502u;
    dcb_pbz_4pass[p++] = 480u; dcb_pbz_4pass[p++] = 270u; dcb_pbz_4pass[p++] = 1u; dcb_pbz_4pass[p++] = 1u;
    /* Pass 4: 4K[0x47]->4K[0x24] Post @ PGM_POST */
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x020Cu;
    dcb_pbz_4pass[p++] = 0x00004400u; dcb_pbz_4pass[p++] = 0x00000001u;
    dcb_pbz_4pass[p++] = pm4_hdr3(0x76u, 4u); dcb_pbz_4pass[p++] = 0x0240u;
    dcb_pbz_4pass[p++] = (uint32_t)(post4k_va & 0xFFFFFFFFull); dcb_pbz_4pass[p++] = (uint32_t)(post4k_va >> 32);
    dcb_pbz_4pass[p++] = 0xC0031502u;
    dcb_pbz_4pass[p++] = 480u; dcb_pbz_4pass[p++] = 270u; dcb_pbz_4pass[p++] = 1u; dcb_pbz_4pass[p++] = 1u;
    chain_off = p;
    assert(chain_off + 4u <= 96u);

    /* 0x64 + PS-only 0x63 poison-pointer DCB (must do 0 reads & 0 crashes in fast_match_only!) */
    p = 0u;
    dcb_poison_64_63[p++] = pm4_hdr3(0x64u, 5u);
    dcb_poison_64_63[p++] = 0xDEADB000u; dcb_poison_64_63[p++] = 0u;
    dcb_poison_64_63[p++] = 0x0100u;     dcb_poison_64_63[p++] = 2000u;
    dcb_poison_64_63[p++] = pm4_hdr3(0x64u, 5u);
    dcb_poison_64_63[p++] = 0xDEAD9000u; dcb_poison_64_63[p++] = 0u;
    dcb_poison_64_63[p++] = 0u;          dcb_poison_64_63[p++] = 2000u;
    dcb_poison_64_63[p++] = pm4_hdr3(0x63u, 5u);
    dcb_poison_64_63[p++] = 0xDEAD8000u; dcb_poison_64_63[p++] = 0u;
    dcb_poison_64_63[p++] = 0x000Cu;     dcb_poison_64_63[p++] = 2000u; /* PS-only contiguous! */
    dcb_poison_64_63[p++] = pm4_hdr3(0x76u, 4u); dcb_poison_64_63[p++] = 0x020Cu;
    dcb_poison_64_63[p++] = 0x00001100u; dcb_poison_64_63[p++] = 0x00000001u; /* PGM_TSR */
    dcb_poison_64_63[p++] = pm4_hdr3(0x76u, 4u); dcb_poison_64_63[p++] = 0x0240u;
    dcb_poison_64_63[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull); dcb_poison_64_63[p++] = (uint32_t)(tsr_va >> 32);
    dcb_poison_64_63[p++] = 0xC0031502u;
    dcb_poison_64_63[p++] = 480u; dcb_poison_64_63[p++] = 270u; dcb_poison_64_63[p++] = 1u; dcb_poison_64_63[p++] = 1u;

    /* Large (320 words >= 256) DCBs for same-grid upgrade + self-healing */
    p = 0u;
    dcb_menu4k[p++] = pm4_hdr3(0x76u, 4u); dcb_menu4k[p++] = 0x020Cu;
    dcb_menu4k[p++] = 0x00004400u; dcb_menu4k[p++] = 0x00000001u; /* PGM_MENU */
    dcb_menu4k[p++] = pm4_hdr3(0x76u, 4u); dcb_menu4k[p++] = 0x0240u;
    dcb_menu4k[p++] = (uint32_t)(post4k_va & 0xFFFFFFFFull); dcb_menu4k[p++] = (uint32_t)(post4k_va >> 32);
    dcb_menu4k[p++] = 0xC0031502u;
    dcb_menu4k[p++] = 480u; dcb_menu4k[p++] = 270u; dcb_menu4k[p++] = 1u; dcb_menu4k[p++] = 1u;

    p = 0u;
    dcb_tsr_v1[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr_v1[p++] = 0x020Cu;
    dcb_tsr_v1[p++] = 0x00001100u; dcb_tsr_v1[p++] = 0x00000001u; /* PGM_TSR */
    dcb_tsr_v1[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr_v1[p++] = 0x0240u;
    dcb_tsr_v1[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull); dcb_tsr_v1[p++] = (uint32_t)(tsr_va >> 32);
    dcb_tsr_v1[p++] = 0xC0031502u;
    dcb_tsr_v1[p++] = 480u; dcb_tsr_v1[p++] = 270u; dcb_tsr_v1[p++] = 1u; dcb_tsr_v1[p++] = 1u;

    p = 0u;
    dcb_tsr_v2[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr_v2[p++] = 0x020Cu;
    dcb_tsr_v2[p++] = 0x00005500u; dcb_tsr_v2[p++] = 0x00000001u; /* PGM_TSR_V2 */
    dcb_tsr_v2[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr_v2[p++] = 0x0240u;
    dcb_tsr_v2[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull); dcb_tsr_v2[p++] = (uint32_t)(tsr_va >> 32);
    dcb_tsr_v2[p++] = 0xC0031502u;
    dcb_tsr_v2[p++] = 480u; dcb_tsr_v2[p++] = 270u; dcb_tsr_v2[p++] = 1u; dcb_tsr_v2[p++] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);

    /* 3a. Standalone 960x540->4K quarter-res bloom MUST fail closed (25% < 45% TSR scale gate!) */
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_bloom960; desc.word_count = 64u; desc._pad = 0u;
    for (i = 0u; i < 5u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(g_probe_splice_after_calls == 0u);

    /* 3b. 4-pass PBZ 480x270 DCB locks 1920x1080[24]->4K @ PGM_TSR, early-exits before trail_ib, 0 resets! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_pbz_4pass; desc.word_count = 96u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.render_height == 1080u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.dcb_splice_pkt == &dcb_pbz_4pass[pass1_pkt_idx]);

    /* Append trailing CHAIN -> trail_ib (same PGM_TSR at &trail_ib[8]): fast-path MUST early-exit at Pass 1! */
    {
        uint64_t trail_va = (uint64_t)(uintptr_t)trail_ib;
        dcb_pbz_4pass[chain_off + 0u] = pm4_hdr3(0x3Fu, 4u);
        dcb_pbz_4pass[chain_off + 1u] = (uint32_t)(trail_va & 0xFFFFFFFFull);
        dcb_pbz_4pass[chain_off + 2u] = (uint32_t)((trail_va >> 32) & 0xFFFFu);
        dcb_pbz_4pass[chain_off + 3u] = 64u | (1u << 20);
    }
    for (i = 0u; i < 19u; ++i) {
        uint32_t before = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.dcb_splice_pkt == &dcb_pbz_4pass[pass1_pkt_idx]); /* Early-exit proved! */
        assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);
        assert(g_probe_splice_last_in.reset == 0u); /* Zero resolution bounces across frames 2..20! */
    }

    /* 2. 0x64 + PS-only 0x63 poison-pointer regression in fast_match_only -> 0 reads, 0 crashes, matches TSR! */
    desc.words = dcb_poison_64_63; desc.word_count = 64u;
    for (i = 0u; i < 5u; ++i) {
        uint32_t before = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);
    }

    /* 4. Same-grid Dual-4K -> strict-upscale upgrade + 100 sibling large DCBs + PGM_TSR -> PGM_TSR_V2 self-heal! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    /* 4a: Arm menu Dual-4K on 480x270 @ PGM_MENU */
    desc.words = dcb_menu4k; desc.word_count = 320u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_last_in.render_width == 3840u && g_probe_splice_last_in.output_width == 3840u);

    /* 4b: Feed gameplay 480x270 1920x1080->4K @ PGM_TSR across 32 submits -> same-grid strict upgrade! */
    desc.words = dcb_tsr_v1; desc.word_count = 320u;
    for (i = 0u; i < 32u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.render_height == 1080u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    {
        int saw_upg = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: armed DCB 480x270 1920x1080->3840x2160") != NULL) {
                saw_upg++;
            }
        }
        assert(saw_upg == 1);
    }
    /* Strict-lock anti-bounce: feeding menu 4K->4K DCB MUST NOT bounce back to 3840x2160! */
    {
        uint32_t before_m = g_probe_splice_after_calls;
        desc.words = dcb_menu4k; desc.word_count = 320u;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_m);
        assert(g_probe_splice_last_in.render_width == 1920u);
    }

    /* 4c: 100 sibling large non-TSR DCBs MUST NOT drop trampoline_active (100 < 256!) */
    desc.words = dcb_sibling_nop; desc.word_count = 320u;
    for (i = 0u; i < 100u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(opti_adapter_is_trampoline_active() == 1);
    }
    /* Re-confirm PGM_TSR hit resets miss_streak & re-pins PGM_TSR */
    {
        uint32_t before_r = g_probe_splice_after_calls;
        desc.words = dcb_tsr_v1; desc.word_count = 320u;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_r + 1u);
    }

    /* 4d: Shader permutation change PGM_TSR -> PGM_TSR_V2 self-heals at miss #16 & appends into 4-slot set! */
    {
        uint32_t before_v2 = g_probe_splice_after_calls;
        desc.words = dcb_tsr_v2; desc.word_count = 320u;
        for (i = 0u; i < 16u; ++i) {
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
            assert(opti_adapter_is_trampoline_active() == 1); /* Zero trampoline_active drop! */
        }
        assert(g_probe_splice_after_calls == before_v2); /* Misses 1..16 while pinned to PGM_TSR */
        /* Submit #17 self-heals & appends PGM_TSR_V2; #18 continues splicing PGM_TSR_V2! */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_v2 + 1u);
        assert(opti_adapter_is_trampoline_active() == 1);
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_v2 + 2u);
        /* Original PGM_TSR is retained in the 4-slot permutation set -> 0 misses when switching back! */
        desc.words = dcb_tsr_v1; desc.word_count = 320u;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_v2 + 3u);
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_vma_cache_fastpath_tsr_pgm_pinning_and_self_heal\n");
}

/* =========================================================================
 * Test 43: PBZ inh=1 DRS/Fallback Capture, inh=1->inh=0 CS_PGM Sync,
 *          4-Slot Shader Permutation Set, B28 Heal Log & Sibling min_wc Immunity
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pbz_inh_drs_fallback_pgm_sync_4slot_and_sibling_min_wc(void) {
    static uint32_t tbl_dep_1080[1024];
    static uint32_t tbl_dep_1440[1024];
    static uint32_t tbl_dep_1352[1024];
    static uint32_t tbl_dummy_nod[1024];
    static uint32_t tbl_tsr_inh_1080[1024];
    static uint32_t tbl_tsr_inh_1440[1024];
    static uint32_t tbl_tsr_inh_1352[1024];
    static uint32_t tbl_tsr_dir_1080[1024];
    static uint32_t dcb_inh_arm[320];
    static uint32_t dcb_inh_drs_1440[320];
    static uint32_t dcb_inh_fb_1352[320];
    static uint32_t dcb_dir_v1[320];
    static uint32_t dcb_dir_v2[320];
    static uint32_t dcb_sib_1024[1024];
    static char     logs[64][OPTI_LOG_LINE_LEN];
    const uint32_t  PGM_DEP     = 0x00110000u;
    const uint32_t  PGM_COND    = 0x00120000u;
    const uint32_t  PGM_DEP2    = 0x00130000u;
    const uint32_t  PGM_DUMMY   = 0x00140000u;
    const uint32_t  PGM_TSR_INH = 0x00210000u;
    const uint32_t  PGM_DIR     = 0x00310000u;
    const uint32_t  PGM_DIR_V2  = 0x00320000u;
    uint32_t       *dcb_big     = NULL;
    uint64_t        dcb_got     = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint8_t         dummy_eb[512];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               p, i;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Build SRTs for Depth producers & TSR passes */
    memset(tbl_dep_1080, 0, sizeof(tbl_dep_1080));
    make_gfx10_tsharp_sw(&tbl_dep_1080[0u], UINT64_C(0x3100000000), 1920u, 1080u, 0x16u, 11u);

    memset(tbl_dep_1440, 0, sizeof(tbl_dep_1440));
    make_gfx10_tsharp_sw(&tbl_dep_1440[0u], UINT64_C(0x3110000000), 2560u, 1440u, 0x16u, 11u);

    memset(tbl_dep_1352, 0, sizeof(tbl_dep_1352));
    make_gfx10_tsharp_sw(&tbl_dep_1352[0u], UINT64_C(0x3120000000), 2400u, 1352u, 0x16u, 11u);

    memset(tbl_dummy_nod, 0, sizeof(tbl_dummy_nod));
    make_gfx10_tsharp_sw(&tbl_dummy_nod[0u], UINT64_C(0x3130000000), 1920u, 1080u, 0x24u, 27u);

    /* inh=1 TSR tables: Color + MV + 4K Output (NO Depth -> inherits same-DCB sticky Depth!) */
    memset(tbl_tsr_inh_1080, 0, sizeof(tbl_tsr_inh_1080));
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1080[0u / 4u],  UINT64_C(0x3200000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1080[32u / 4u], UINT64_C(0x3210000000), 1920u, 1080u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1080[64u / 4u], UINT64_C(0x3220000000), 3840u, 2160u, 0x24u, 27u);

    memset(tbl_tsr_inh_1440, 0, sizeof(tbl_tsr_inh_1440));
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1440[0u / 4u],  UINT64_C(0x3230000000), 2560u, 1440u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1440[32u / 4u], UINT64_C(0x3240000000), 2560u, 1440u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1440[64u / 4u], UINT64_C(0x3250000000), 3840u, 2160u, 0x24u, 27u);

    memset(tbl_tsr_inh_1352, 0, sizeof(tbl_tsr_inh_1352));
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1352[0u / 4u],  UINT64_C(0x3260000000), 2400u, 1352u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1352[32u / 4u], UINT64_C(0x3270000000), 2400u, 1352u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr_inh_1352[64u / 4u], UINT64_C(0x3280000000), 3840u, 2160u, 0x24u, 27u);

    /* Direct inh=0 TSR table: Color + Depth + MV + 4K Output all directly bound */
    memset(tbl_tsr_dir_1080, 0, sizeof(tbl_tsr_dir_1080));
    make_gfx10_tsharp_sw(&tbl_tsr_dir_1080[0u / 4u],  UINT64_C(0x3300000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr_dir_1080[32u / 4u], UINT64_C(0x3310000000), 1920u, 1080u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr_dir_1080[64u / 4u], UINT64_C(0x3320000000), 1920u, 1080u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr_dir_1080[96u / 4u], UINT64_C(0x3330000000), 3840u, 2160u, 0x24u, 27u);

    /* DCB 1a (arm inh=1): 240x135 PGM_DEP -> conditional 120x68 PGM_COND (must NOT clobber!) -> 480x270 PGM_TSR_INH */
    for (i = 0u; i < 320u; ++i) dcb_inh_arm[i] = 0x80000000u;
    p = 0u;
    {
        uint64_t dep_va = (uint64_t)(uintptr_t)tbl_dep_1080;
        uint64_t tsr_va = (uint64_t)(uintptr_t)tbl_tsr_inh_1080;
        dcb_inh_arm[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_arm[p++] = 0x020Cu;
        dcb_inh_arm[p++] = PGM_DEP; dcb_inh_arm[p++] = 0x0001u;
        dcb_inh_arm[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_arm[p++] = 0x0240u;
        dcb_inh_arm[p++] = (uint32_t)(dep_va & 0xFFFFFFFFull);
        dcb_inh_arm[p++] = (uint32_t)((dep_va >> 32) & 0xFFFFu);
        dcb_inh_arm[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_arm[p++] = 240u; dcb_inh_arm[p++] = 135u; dcb_inh_arm[p++] = 1u; dcb_inh_arm[p++] = 1u;

        /* Late conditional equal-confidence depth pass (120x68 @ PGM_COND): strict '>' keeps 240x135 @ PGM_DEP! */
        dcb_inh_arm[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_arm[p++] = 0x020Cu;
        dcb_inh_arm[p++] = PGM_COND; dcb_inh_arm[p++] = 0x0001u;
        dcb_inh_arm[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_arm[p++] = 120u; dcb_inh_arm[p++] = 68u; dcb_inh_arm[p++] = 1u; dcb_inh_arm[p++] = 1u;

        dcb_inh_arm[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_arm[p++] = 0x020Cu;
        dcb_inh_arm[p++] = PGM_TSR_INH; dcb_inh_arm[p++] = 0x0001u;
        dcb_inh_arm[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_arm[p++] = 0x0240u;
        dcb_inh_arm[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
        dcb_inh_arm[p++] = (uint32_t)((tsr_va >> 32) & 0xFFFFu);
        dcb_inh_arm[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_arm[p++] = 480u; dcb_inh_arm[p++] = 270u; dcb_inh_arm[p++] = 1u; dcb_inh_arm[p++] = 1u;
    }

    /* DCB 1b (UE5 DRS shift to 2560x1440): depth grid changes 240x135 -> 320x180, SAME PGM_DEP! */
    for (i = 0u; i < 320u; ++i) dcb_inh_drs_1440[i] = 0x80000000u;
    p = 0u;
    {
        uint64_t dep_va = (uint64_t)(uintptr_t)tbl_dep_1440;
        uint64_t tsr_va = (uint64_t)(uintptr_t)tbl_tsr_inh_1440;
        dcb_inh_drs_1440[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_drs_1440[p++] = 0x020Cu;
        dcb_inh_drs_1440[p++] = PGM_DEP; dcb_inh_drs_1440[p++] = 0x0001u;
        dcb_inh_drs_1440[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_drs_1440[p++] = 0x0240u;
        dcb_inh_drs_1440[p++] = (uint32_t)(dep_va & 0xFFFFFFFFull);
        dcb_inh_drs_1440[p++] = (uint32_t)((dep_va >> 32) & 0xFFFFu);
        dcb_inh_drs_1440[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_drs_1440[p++] = 320u; dcb_inh_drs_1440[p++] = 180u; dcb_inh_drs_1440[p++] = 1u; dcb_inh_drs_1440[p++] = 1u;

        dcb_inh_drs_1440[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_drs_1440[p++] = 0x020Cu;
        dcb_inh_drs_1440[p++] = PGM_TSR_INH; dcb_inh_drs_1440[p++] = 0x0001u;
        dcb_inh_drs_1440[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_drs_1440[p++] = 0x0240u;
        dcb_inh_drs_1440[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
        dcb_inh_drs_1440[p++] = (uint32_t)((tsr_va >> 32) & 0xFFFFu);
        dcb_inh_drs_1440[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_drs_1440[p++] = 480u; dcb_inh_drs_1440[p++] = 270u; dcb_inh_drs_1440[p++] = 1u; dcb_inh_drs_1440[p++] = 1u;
    }

    /* DCB 1c (unknown depth grid 300x169 + new shader PGM_DEP2 after 2 dummy non-depth fullscreen passes -> bounded fallback!) */
    for (i = 0u; i < 320u; ++i) dcb_inh_fb_1352[i] = 0x80000000u;
    p = 0u;
    {
        uint64_t dum_va = (uint64_t)(uintptr_t)tbl_dummy_nod;
        uint64_t dep_va = (uint64_t)(uintptr_t)tbl_dep_1352;
        uint64_t tsr_va = (uint64_t)(uintptr_t)tbl_tsr_inh_1352;
        /* Two dummy fullscreen HDR passes with no Depth (fallback scans <= 12 until depth found) */
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x020Cu;
        dcb_inh_fb_1352[p++] = PGM_DUMMY; dcb_inh_fb_1352[p++] = 0x0001u;
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x0240u;
        dcb_inh_fb_1352[p++] = (uint32_t)(dum_va & 0xFFFFFFFFull);
        dcb_inh_fb_1352[p++] = (uint32_t)((dum_va >> 32) & 0xFFFFu);
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_fb_1352[p++] = 200u; dcb_inh_fb_1352[p++] = 113u; dcb_inh_fb_1352[p++] = 1u; dcb_inh_fb_1352[p++] = 1u;
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_fb_1352[p++] = 220u; dcb_inh_fb_1352[p++] = 124u; dcb_inh_fb_1352[p++] = 1u; dcb_inh_fb_1352[p++] = 1u;

        /* Brand-new depth producer: 300x169 @ PGM_DEP2 */
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x020Cu;
        dcb_inh_fb_1352[p++] = PGM_DEP2; dcb_inh_fb_1352[p++] = 0x0001u;
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x0240u;
        dcb_inh_fb_1352[p++] = (uint32_t)(dep_va & 0xFFFFFFFFull);
        dcb_inh_fb_1352[p++] = (uint32_t)((dep_va >> 32) & 0xFFFFu);
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_fb_1352[p++] = 300u; dcb_inh_fb_1352[p++] = 169u; dcb_inh_fb_1352[p++] = 1u; dcb_inh_fb_1352[p++] = 1u;

        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x020Cu;
        dcb_inh_fb_1352[p++] = PGM_TSR_INH; dcb_inh_fb_1352[p++] = 0x0001u;
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_fb_1352[p++] = 0x0240u;
        dcb_inh_fb_1352[p++] = (uint32_t)(tsr_va & 0xFFFFFFFFull);
        dcb_inh_fb_1352[p++] = (uint32_t)((tsr_va >> 32) & 0xFFFFu);
        dcb_inh_fb_1352[p++] = pm4_hdr3(0x15u, 5u); dcb_inh_fb_1352[p++] = 480u; dcb_inh_fb_1352[p++] = 270u; dcb_inh_fb_1352[p++] = 1u; dcb_inh_fb_1352[p++] = 1u;
    }

    /* DCB 2a & 2b: direct inh=0 480x270 TSR @ PGM_DIR and @ PGM_DIR_V2 */
    for (i = 0u; i < 320u; ++i) { dcb_dir_v1[i] = 0x80000000u; dcb_dir_v2[i] = 0x80000000u; }
    {
        uint64_t dir_va = (uint64_t)(uintptr_t)tbl_tsr_dir_1080;
        p = 0u;
        dcb_dir_v1[p++] = pm4_hdr3(0x76u, 4u); dcb_dir_v1[p++] = 0x020Cu;
        dcb_dir_v1[p++] = PGM_DIR; dcb_dir_v1[p++] = 0x0001u;
        dcb_dir_v1[p++] = pm4_hdr3(0x76u, 4u); dcb_dir_v1[p++] = 0x0240u;
        dcb_dir_v1[p++] = (uint32_t)(dir_va & 0xFFFFFFFFull);
        dcb_dir_v1[p++] = (uint32_t)((dir_va >> 32) & 0xFFFFu);
        dcb_dir_v1[p++] = pm4_hdr3(0x15u, 5u); dcb_dir_v1[p++] = 480u; dcb_dir_v1[p++] = 270u; dcb_dir_v1[p++] = 1u; dcb_dir_v1[p++] = 1u;

        p = 0u;
        dcb_dir_v2[p++] = pm4_hdr3(0x76u, 4u); dcb_dir_v2[p++] = 0x020Cu;
        dcb_dir_v2[p++] = PGM_DIR_V2; dcb_dir_v2[p++] = 0x0001u;
        dcb_dir_v2[p++] = pm4_hdr3(0x76u, 4u); dcb_dir_v2[p++] = 0x0240u;
        dcb_dir_v2[p++] = (uint32_t)(dir_va & 0xFFFFFFFFull);
        dcb_dir_v2[p++] = (uint32_t)((dir_va >> 32) & 0xFFFFu);
        dcb_dir_v2[p++] = pm4_hdr3(0x15u, 5u); dcb_dir_v2[p++] = 480u; dcb_dir_v2[p++] = 270u; dcb_dir_v2[p++] = 1u; dcb_dir_v2[p++] = 1u;
    }

    for (i = 0u; i < 1024u; ++i) dcb_sib_1024[i] = 0x80000000u;

    memset(dummy_eb, 0, sizeof(dummy_eb));
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34579";
    ctx.eboot_base            = (uint64_t)(uintptr_t)dummy_eb;
    ctx.eboot_size            = sizeof(dummy_eb);
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.shared_state          = shm;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.on_frame_after        = cb_probe_splice_after;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* Subtest 1: inh=1 DRS (1920x1080 -> 2560x1440 same PGM_DEP) + unknown grid/PC bounded fallback (300x169 PGM_DEP2) */
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    memset(&desc, 0, sizeof(desc));
    desc.words = dcb_inh_arm; desc.word_count = 320u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);

    /* DRS shifts depth grid 240x135 -> 320x180 (same PGM_DEP): fast_match_only hits 10/10! */
    desc.words = dcb_inh_drs_1440; desc.word_count = 320u;
    for (i = 0u; i < 10u; ++i) {
        uint32_t before = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.render_width == 2560u && g_probe_splice_last_in.render_height == 1440u);
        assert(opti_adapter_is_trampoline_active() == 1);
    }

    /* Unknown grid 300x169 + new shader PGM_DEP2: bounded fallback captures fresh depth -> 10/10 hits! */
    desc.words = dcb_inh_fb_1352; desc.word_count = 320u;
    for (i = 0u; i < 10u; ++i) {
        uint32_t before = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.render_width == 2400u && g_probe_splice_last_in.render_height == 1352u);
        assert(opti_adapter_is_trampoline_active() == 1);
    }

    /* Subtest 2: inh=1 -> inh=0 sync resets & syncs locked_cs_pgms to PGM_DIR (zero deadlock!),
     * then PGM_DIR_V2 heals at miss #16 (B28 log) & alternating PGM_DIR <-> PGM_DIR_V2 hits 20/20! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    /* Arm inh=1 on 480x270 @ PGM_TSR_INH (submits 1..3), advance to 255 on inh=1 */
    desc.words = dcb_inh_arm; desc.word_count = 320u;
    for (i = 0u; i < 255u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);

    /* Submit #256 hits periodic full walk (sub_n & 255 == 0) with direct inh=0 @ PGM_DIR -> syncs cs_pgms! */
    desc.words = dcb_dir_v1; desc.word_count = 320u;
    for (i = 0u; i < 10u; ++i) {
        uint32_t before = g_probe_splice_after_calls;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);
        assert(opti_adapter_is_trampoline_active() == 1);
    }

    /* Switch to 2nd shader permutation PGM_DIR_V2 -> misses 1..16, heals on #17 (B28 log) & appends! */
    {
        uint32_t before_v2 = g_probe_splice_after_calls;
        int      saw_heal  = 0;
        desc.words = dcb_dir_v2; desc.word_count = 320u;
        for (i = 0u; i < 16u; ++i) {
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
            assert(opti_adapter_is_trampoline_active() == 1);
        }
        assert(g_probe_splice_after_calls == before_v2);
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before_v2 + 1u);
        assert(opti_adapter_is_trampoline_active() == 1);

        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] ue5_splice: heal gx=480 gy=270 inh=0") != NULL) {
                saw_heal++;
            }
        }
        assert(saw_heal == 1);

        /* Alternate PGM_DIR <-> PGM_DIR_V2 for 20 submits -> 20/20 hits (0 misses!) */
        for (i = 0u; i < 20u; ++i) {
            uint32_t before = g_probe_splice_after_calls;
            desc.words = ((i & 1u) == 0u) ? dcb_dir_v1 : dcb_dir_v2;
            desc.word_count = 320u;
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
            assert(g_probe_splice_after_calls == before + 1u);
            assert(opti_adapter_is_trampoline_active() == 1);
        }
    }

    /* Subtest 3: locked_min_wc sibling-DCB immunity — arm on 16384-word DCB (min_wc=2048),
     * submit 300 (> 256!) sibling 1024-word non-TSR DCBs -> trampoline_active MUST stay 1! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));

    dcb_big = (uint32_t *)calloc(16384u, sizeof(uint32_t));
    assert(dcb_big != NULL);
    for (i = 0u; i < 16384u; ++i) dcb_big[i] = 0x80000000u;
    memcpy(dcb_big, dcb_dir_v1, 32u * sizeof(uint32_t));

    desc.words = dcb_big; desc.word_count = 16384u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(opti_adapter_is_trampoline_active() == 1);
    assert(g_probe_splice_after_calls == 1u);

    desc.words = dcb_sib_1024; desc.word_count = 1024u;
    for (i = 0u; i < 300u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(opti_probe_is_splice_armed() == 1);
        assert(opti_adapter_is_trampoline_active() == 1);
    }

    /* Main 16384-word DCB still immediately splices after 300 sibling DCBs! */
    {
        uint32_t before = g_probe_splice_after_calls;
        desc.words = dcb_big; desc.word_count = 16384u;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == before + 1u);
        assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);
    }

    free(dcb_big);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_pbz_inh_drs_fallback_pgm_sync_4slot_and_sibling_min_wc\n");
}

/* =========================================================================
 * Test 44: Zero-Cost Upscaler==OFF Bypass, 6-Arg Layout Cache, Exponential
 *          Discovery Backoff (<= 1/256), loc_win_open Armed Gate & 65536-Word
 *          Cumulative Multi-DCB Batch Walk Cap
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_idle_upscaler_off_bypass_layout_cache_backoff_and_batch_cap(void) {
    typedef int64_t (*MultiFn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t tbl_tsr[1024];
    static uint32_t tbl_non[1024];
    static uint32_t dcb_tsr[64];
    static uint32_t dcb_non[64];
    static uint32_t acb_non[64];
    static uint32_t dcb_nop16[16];
    static OptiAutoDiag diag;
    uint32_t       *big_dcbs[4] = { NULL, NULL, NULL, NULL };
    uint64_t        ptrs[4];
    uint32_t        sizes[4];
    OptiProbeAgcSubmitDesc descs_a16[2];
    uint64_t        dcb_got  = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint64_t        mdcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
    uint64_t        macb_got = (uint64_t)(uintptr_t)&fake_orig_submit_multi_acbs;
    uint8_t         dummy_eb[512];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               i;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    memset(tbl_tsr, 0, sizeof(tbl_tsr));
    make_gfx10_tsharp_sw(&tbl_tsr[0u / 4u],  UINT64_C(0x4100000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[32u / 4u], UINT64_C(0x4110000000), 1920u, 1080u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[64u / 4u], UINT64_C(0x4120000000), 1920u, 1080u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[96u / 4u], UINT64_C(0x4130000000), 3840u, 2160u, 0x24u, 27u);

    memset(tbl_non, 0, sizeof(tbl_non));
    make_gfx10_tsharp_sw(&tbl_non[0u / 4u], UINT64_C(0x4140000000), 1920u, 1080u, 0x24u, 27u);

    for (i = 0u; i < 64u; ++i) {
        dcb_tsr[i] = 0xFFFF1000u;
        dcb_non[i] = 0xFFFF1000u;
        acb_non[i] = 0xFFFF1000u;
    }
    for (i = 0u; i < 16u; ++i) {
        dcb_nop16[i] = 0xFFFF1000u;
    }
    {
        uint64_t tsr_va = (uint64_t)(uintptr_t)tbl_tsr;
        uint64_t non_va = (uint64_t)(uintptr_t)tbl_non;
        dcb_tsr[0] = pm4_hdr3(0x76u, 4u); dcb_tsr[1] = 0x0240u;
        dcb_tsr[2] = (uint32_t)(tsr_va & 0xFFFFFFFFull); dcb_tsr[3] = (uint32_t)((tsr_va >> 32) & 0xFFFFu);
        dcb_tsr[4] = pm4_hdr3(0x15u, 5u); dcb_tsr[5] = 480u; dcb_tsr[6] = 270u; dcb_tsr[7] = 1u; dcb_tsr[8] = 1u;

        dcb_non[0] = pm4_hdr3(0x76u, 4u); dcb_non[1] = 0x0240u;
        dcb_non[2] = (uint32_t)(non_va & 0xFFFFFFFFull); dcb_non[3] = (uint32_t)((non_va >> 32) & 0xFFFFu);
        dcb_non[4] = pm4_hdr3(0x15u, 5u); dcb_non[5] = 160u; dcb_non[6] = 90u; dcb_non[7] = 1u; dcb_non[8] = 1u;

        acb_non[0] = pm4_hdr3(0x76u, 4u); acb_non[1] = 0x0240u;
        acb_non[2] = (uint32_t)(non_va & 0xFFFFFFFFull); acb_non[3] = (uint32_t)((non_va >> 32) & 0xFFFFu);
        acb_non[4] = pm4_hdr3(0x15u, 5u); acb_non[5] = 160u; acb_non[6] = 90u; acb_non[7] = 1u; acb_non[8] = 1u;
    }

    /* Subtest 1: Upscaler == OFF + !armed -> 0 WC reads / 0 dispatches across SubmitDcb, SubmitMultiDcbs, SubmitMultiAcbs;
     * explicit armed == 1 manual probe still captures cleanly! */
    memset(dummy_eb, 0, sizeof(dummy_eb));
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    g_probe_splice_after_calls = 0u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA34579";
    ctx.eboot_base                  = (uint64_t)(uintptr_t)dummy_eb;
    ctx.eboot_size                  = sizeof(dummy_eb);
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.shared_state                = shm;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&dcb_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&mdcb_got;
    ctx.agc_submit_multi_acb_got_va = (uint64_t)(uintptr_t)&macb_got;
    ctx.on_frame_after              = cb_probe_splice_after;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    memset(&desc, 0, sizeof(desc));
    desc.words = dcb_tsr; desc.word_count = 64u;
    ptrs[0]  = (uint64_t)(uintptr_t)dcb_tsr; sizes[0] = 64u;
    ptrs[1]  = (uint64_t)(uintptr_t)acb_non; sizes[1] = 64u;
    {
        struct {
            const uint32_t *bottom;
            const uint32_t *top;
            const uint32_t *up;
            const uint32_t *down;
        } flip_head;
        flip_head.bottom = dcb_tsr;
        flip_head.top    = dcb_tsr + 64u;
        flip_head.up     = dcb_tsr + 64u;
        flip_head.down   = dcb_tsr + 64u;
        for (i = 0u; i < 20u; ++i) {
            opti_adapter_probe_on_flip_dcb(&flip_head);
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
            assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs, (uint64_t)(uintptr_t)sizes,
                                                  1u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
            assert(((MultiFn)(uintptr_t)macb_got)(0x20u, (uint64_t)(uintptr_t)&ptrs[1],
                                                  (uint64_t)(uintptr_t)&sizes[1], 1u, 0u, 0u) == INT64_C(0x77BB5678));
        }
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 0u);
    assert(diag.dcb_dispatches_seen == 0u);
    assert(diag.dcb_clusters_found == 0u);
    assert(g_probe_splice_after_calls == 0u);

    /* Explicit manual probe (armed == 1) STILL captures cleanly even while Upscaler == OFF! */
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);
    assert(diag.dcb_clusters_found == 1u);
    /* Subsequent submits with Upscaler == OFF (now !armed) resume 0 WC walks immediately! */
    for (i = 0u; i < 10u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u);
    assert(diag.dcb_dispatches_seen == 1u);

    /* Subtest 2: O(1) cached 6-arg layout (D_par / E_qpar) + automatic cache fallback on layout change (A16) */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    ptrs[0] = (uint64_t)(uintptr_t)dcb_non; sizes[0] = 64u;
    ptrs[1] = (uint64_t)(uintptr_t)dcb_non; sizes[1] = 64u;
    for (i = 0u; i < 5u; ++i) {
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs, (uint64_t)(uintptr_t)sizes,
                                              2u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 10u);

    /* Switch same multi-DCB hook to A16 descriptor array -> O(1) cache misses cleanly, re-detects A16! */
    memset(descs_a16, 0, sizeof(descs_a16));
    descs_a16[0].words = dcb_non; descs_a16[0].word_count = 64u;
    descs_a16[1].words = dcb_non; descs_a16[1].word_count = 64u;
    assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)descs_a16, 2u, 0u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 12u);

    /* Subtest 3: Exponential discovery backoff reduces unlocked sampling to <= 1/256 after 48 misses
     * AND loc_win_open stays quiet past submit 2200 when !armed! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    desc.words = dcb_non; desc.word_count = 64u;
    for (i = 0u; i < 3072u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    {
        uint64_t disp_before;
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        disp_before = diag.dcb_dispatches_seen;

        for (i = 0u; i < 1024u; ++i) {
            assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        }
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        assert((diag.dcb_dispatches_seen - disp_before) == 4u); /* Exact 4/1024 = 1/256 backoff! */
    }

    /* Subtest 4: Shared cumulative 262144-word batch cap across multi-DCB batch (!armed) */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    /* Burn initial armed==1 slot on submit #1 with a tiny 16-word NOP DCB */
    desc.words = dcb_nop16; desc.word_count = 16u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);

    /* Allocate 4x 80,000-word DCBs (320,000 total words > 262,144 cap!), each with 1 dispatch at word 79,990 */
    {
        uint64_t non_va = (uint64_t)(uintptr_t)tbl_non;
        uint32_t bi;
        for (bi = 0u; bi < 4u; ++bi) {
            uint32_t j;
            big_dcbs[bi] = (uint32_t *)calloc(80000u, sizeof(uint32_t));
            assert(big_dcbs[bi] != NULL);
            for (j = 0u; j < 80000u; ++j) {
                big_dcbs[bi][j] = 0xFFFF1000u;
            }
            big_dcbs[bi][79990u] = pm4_hdr3(0x76u, 4u);
            big_dcbs[bi][79991u] = 0x0240u;
            big_dcbs[bi][79992u] = (uint32_t)(non_va & 0xFFFFFFFFull);
            big_dcbs[bi][79993u] = (uint32_t)((non_va >> 32) & 0xFFFFu);
            big_dcbs[bi][79994u] = pm4_hdr3(0x15u, 5u);
            big_dcbs[bi][79995u] = 160u;
            big_dcbs[bi][79996u] = 90u;
            big_dcbs[bi][79997u] = 1u;
            big_dcbs[bi][79998u] = 1u;
            ptrs[bi]  = (uint64_t)(uintptr_t)big_dcbs[bi];
            sizes[bi] = 80000u;
        }
        assert(((MultiFn)(uintptr_t)mdcb_got)((uint64_t)(uintptr_t)ptrs, (uint64_t)(uintptr_t)sizes,
                                              4u, 0u, 0u, 0u) == INT64_C(0x1337CAFE));
        memset(&diag, 0, sizeof(diag));
        assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
        /* DCBs 0..2 (240K) complete -> 3 dispatches; DCB 3 capped at remaining 22,144 words (< 79,990) -> 0!
         * Total == 3 (NOT 4)! */
        assert(diag.dcb_dispatches_seen == 3u);

        for (bi = 0u; bi < 4u; ++bi) {
            free(big_dcbs[bi]);
        }
    }

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_idle_upscaler_off_bypass_layout_cache_backoff_and_batch_cap\n");
}

/* =========================================================================
 * Test 45: PBZ Strict-Upscale Site Anti-Hijacking & Discovery Preference,
 *          Display-Res 3840x2160 Sticky MV Inheritance, & 120-Sub-IB Chain
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pbz_strict_site_no_hijack_display_res_sticky_mv_and_160_ib_chain(void) {
    static uint32_t tbl_strict[1024];
    static uint32_t tbl_dual4k[1024];
    static uint32_t tbl_dm_disp_mv[1024];
    static uint32_t tbl_dm_both_mv[1024];
    static uint32_t tbl_tsr_co_only[1024];
    static uint32_t dcb_strict[320];
    static uint32_t dcb_strict_alt[3][320];
    static uint32_t dcb_dual4k[320];
    static uint32_t dcb_inh_disp_mv[320];
    static uint32_t dcb_inh_both_mv[320];
    static uint32_t root_120_ib[512];
    static uint32_t sub_ibs[120][32];
    const uint32_t  PGM_STRICT  = 0x00410000u;
    const uint32_t  PGM_DUAL4K  = 0x00420000u;
    const uint32_t  PGM_DM_PROD = 0x00430000u;
    const uint32_t  PGM_TSR_INH = 0x00440000u;
    uint64_t        dcb_got     = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint8_t         dummy_eb[512];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               i, p;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    /* Strict upscale PBZ TSR table: 1920x1080(0x24) -> 3840x2160(0x24), d=1920x1080(0x16), m=3840x2160(0x41) */
    memset(tbl_strict, 0, sizeof(tbl_strict));
    make_gfx10_tsharp_sw(&tbl_strict[0u / 4u],  UINT64_C(0x5100000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_strict[32u / 4u], UINT64_C(0x5110000000), 1920u, 1080u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_strict[64u / 4u], UINT64_C(0x5120000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_strict[96u / 4u], UINT64_C(0x5130000000), 3840u, 2160u, 0x24u, 27u);

    /* Non-strict dual-4K post-process table: 3840x2160(0x47) -> 3840x2160(0x24), d=3840x2160(0x16), m=3840x2160(0x1d) */
    memset(tbl_dual4k, 0, sizeof(tbl_dual4k));
    make_gfx10_tsharp_sw(&tbl_dual4k[0u / 4u],  UINT64_C(0x5140000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_dual4k[32u / 4u], UINT64_C(0x5150000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dual4k[64u / 4u], UINT64_C(0x5160000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_dual4k[96u / 4u], UINT64_C(0x5170000000), 3840u, 2160u, 0x24u, 27u);

    /* Sticky producer table with 1920x1080 Depth + display-res 3840x2160(0x41) MV ONLY */
    memset(tbl_dm_disp_mv, 0, sizeof(tbl_dm_disp_mv));
    make_gfx10_tsharp_sw(&tbl_dm_disp_mv[0u / 4u],  UINT64_C(0x5200000000), 1920u, 1080u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dm_disp_mv[32u / 4u], UINT64_C(0x5210000000), 3840u, 2160u, 0x41u, 11u);

    /* Sticky producer table with BOTH 1920x1080(0x41) MV and 3840x2160(0x41) MV (must prefer exact 1920x1080!) */
    memset(tbl_dm_both_mv, 0, sizeof(tbl_dm_both_mv));
    make_gfx10_tsharp_sw(&tbl_dm_both_mv[0u / 4u],  UINT64_C(0x5220000000), 1920u, 1080u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dm_both_mv[32u / 4u], UINT64_C(0x5230000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_dm_both_mv[64u / 4u], UINT64_C(0x5240000000), 1920u, 1080u, 0x41u, 11u);

    /* TSR Color+Output ONLY table (must inherit Depth + MV from earlier same-DCB producer!) */
    memset(tbl_tsr_co_only, 0, sizeof(tbl_tsr_co_only));
    make_gfx10_tsharp_sw(&tbl_tsr_co_only[0u / 4u],  UINT64_C(0x5250000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr_co_only[32u / 4u], UINT64_C(0x5260000000), 3840u, 2160u, 0x24u, 27u);

    /* Build dcb_strict (480x270) + 3 distinct strict-upscale 4K-covering alt grids (240x135, 120x270, 480x135) */
    for (i = 0u; i < 320u; ++i) {
        dcb_strict[i] = 0x80000000u;
        dcb_dual4k[i] = 0x80000000u;
        dcb_strict_alt[0][i] = 0x80000000u;
        dcb_strict_alt[1][i] = 0x80000000u;
        dcb_strict_alt[2][i] = 0x80000000u;
    }
    {
        uint64_t sva = (uint64_t)(uintptr_t)tbl_strict;
        uint64_t dva = (uint64_t)(uintptr_t)tbl_dual4k;
        static const uint32_t alt_g[3][2] = { { 240u, 135u }, { 120u, 270u }, { 480u, 135u } };
        uint32_t k;

        p = 0u;
        dcb_strict[p++] = pm4_hdr3(0x76u, 4u); dcb_strict[p++] = 0x020Cu;
        dcb_strict[p++] = PGM_STRICT; dcb_strict[p++] = 0x0001u;
        dcb_strict[p++] = pm4_hdr3(0x76u, 4u); dcb_strict[p++] = 0x0240u;
        dcb_strict[p++] = (uint32_t)(sva & 0xFFFFFFFFull); dcb_strict[p++] = (uint32_t)((sva >> 32) & 0xFFFFu);
        dcb_strict[p++] = pm4_hdr3(0x15u, 5u);
        dcb_strict[p++] = 480u; dcb_strict[p++] = 270u; dcb_strict[p++] = 1u; dcb_strict[p++] = 1u;

        for (k = 0u; k < 3u; ++k) {
            p = 0u;
            dcb_strict_alt[k][p++] = pm4_hdr3(0x76u, 4u); dcb_strict_alt[k][p++] = 0x020Cu;
            dcb_strict_alt[k][p++] = PGM_STRICT + 0x100u * (k + 1u); dcb_strict_alt[k][p++] = 0x0001u;
            dcb_strict_alt[k][p++] = pm4_hdr3(0x76u, 4u); dcb_strict_alt[k][p++] = 0x0240u;
            dcb_strict_alt[k][p++] = (uint32_t)(sva & 0xFFFFFFFFull);
            dcb_strict_alt[k][p++] = (uint32_t)((sva >> 32) & 0xFFFFu);
            dcb_strict_alt[k][p++] = pm4_hdr3(0x15u, 5u);
            dcb_strict_alt[k][p++] = alt_g[k][0]; dcb_strict_alt[k][p++] = alt_g[k][1];
            dcb_strict_alt[k][p++] = 1u; dcb_strict_alt[k][p++] = 1u;
        }

        p = 0u;
        dcb_dual4k[p++] = pm4_hdr3(0x76u, 4u); dcb_dual4k[p++] = 0x020Cu;
        dcb_dual4k[p++] = PGM_DUAL4K; dcb_dual4k[p++] = 0x0001u;
        dcb_dual4k[p++] = pm4_hdr3(0x76u, 4u); dcb_dual4k[p++] = 0x0240u;
        dcb_dual4k[p++] = (uint32_t)(dva & 0xFFFFFFFFull); dcb_dual4k[p++] = (uint32_t)((dva >> 32) & 0xFFFFu);
        dcb_dual4k[p++] = pm4_hdr3(0x15u, 5u);
        dcb_dual4k[p++] = 480u; dcb_dual4k[p++] = 270u; dcb_dual4k[p++] = 1u; dcb_dual4k[p++] = 1u;
    }

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    memset(dummy_eb, 0, sizeof(dummy_eb));
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id             = "PPSA34579";
    ctx.console_model        = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config               = &cfg;
    ctx.shared_state         = shm;
    ctx.eboot_base           = (uint64_t)(uintptr_t)dummy_eb;
    ctx.eboot_size           = sizeof(dummy_eb);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.on_frame_before      = cb_probe_splice_before;
    ctx.on_frame_after       = cb_probe_splice_after;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* Subtest 1a: 480x270 3840x2160->3840x2160 CANNOT hijack 480x270 1920x1080->3840x2160 streak or arm early! */
    g_probe_splice_before_calls = 0u;
    g_probe_splice_after_calls  = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    memset(&desc, 0, sizeof(desc));
    desc.words = dcb_strict; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42); /* strict hit 1/3 */
    assert(g_probe_splice_after_calls == 0u);

    desc.words = dcb_dual4k; desc.word_count = 320u;
    for (i = 0u; i < 5u; ++i) { /* 5 hits of same-grid dual-4K (< 6 while active strict site has miss_streak < 16!) */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == 0u);
        assert(opti_probe_is_splice_armed() == 0);
    }

    desc.words = dcb_strict; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42); /* strict hit 2/3 */
    assert(g_probe_splice_after_calls == 0u);
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42); /* strict hit 3/3 -> ARMS strict upscale! */
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.render_height == 1080u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);

    /* Dual-4K MUST NOT splice once strict upscale is locked; strict fast-path DOES splice! */
    desc.words = dcb_dual4k; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 1u);
    desc.words = dcb_strict; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 2u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);

    /* Subtest 1b: Non-strict dual-4K MUST NEVER evict an active strict site when all 4 site slots are strict! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_strict; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    for (i = 0u; i < 3u; ++i) {
        desc.words = dcb_strict_alt[i]; desc.word_count = 320u;
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    desc.words = dcb_dual4k; desc.word_count = 320u;
    for (i = 0u; i < 6u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
        assert(g_probe_splice_after_calls == 0u);
        assert(opti_probe_is_splice_armed() == 0);
    }
    desc.words = dcb_strict; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42); /* hit 2/3 — NOT evicted! */
    assert(g_probe_splice_after_calls == 0u);
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42); /* hit 3/3 -> ARMS! */
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);

    /* Subtest 2: Sticky MV display-res (3840x2160) fallback for 1920x1080->3840x2160 TSR (+ exact 1920x1080 pref) */
    for (i = 0u; i < 320u; ++i) {
        dcb_inh_disp_mv[i] = 0x80000000u;
        dcb_inh_both_mv[i] = 0x80000000u;
    }
    {
        uint64_t dm_disp_va = (uint64_t)(uintptr_t)tbl_dm_disp_mv;
        uint64_t dm_both_va = (uint64_t)(uintptr_t)tbl_dm_both_mv;
        uint64_t co_va      = (uint64_t)(uintptr_t)tbl_tsr_co_only;

        p = 0u;
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_disp_mv[p++] = 0x020Cu;
        dcb_inh_disp_mv[p++] = PGM_DM_PROD; dcb_inh_disp_mv[p++] = 0x0001u;
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_disp_mv[p++] = 0x0240u;
        dcb_inh_disp_mv[p++] = (uint32_t)(dm_disp_va & 0xFFFFFFFFull);
        dcb_inh_disp_mv[p++] = (uint32_t)((dm_disp_va >> 32) & 0xFFFFu);
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x15u, 5u);
        dcb_inh_disp_mv[p++] = 480u; dcb_inh_disp_mv[p++] = 270u; dcb_inh_disp_mv[p++] = 1u; dcb_inh_disp_mv[p++] = 1u;
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_disp_mv[p++] = 0x020Cu;
        dcb_inh_disp_mv[p++] = PGM_TSR_INH; dcb_inh_disp_mv[p++] = 0x0001u;
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_disp_mv[p++] = 0x0240u;
        dcb_inh_disp_mv[p++] = (uint32_t)(co_va & 0xFFFFFFFFull);
        dcb_inh_disp_mv[p++] = (uint32_t)((co_va >> 32) & 0xFFFFu);
        dcb_inh_disp_mv[p++] = pm4_hdr3(0x15u, 5u);
        dcb_inh_disp_mv[p++] = 480u; dcb_inh_disp_mv[p++] = 270u; dcb_inh_disp_mv[p++] = 1u; dcb_inh_disp_mv[p++] = 1u;

        p = 0u;
        dcb_inh_both_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_both_mv[p++] = 0x020Cu;
        dcb_inh_both_mv[p++] = PGM_DM_PROD; dcb_inh_both_mv[p++] = 0x0001u;
        dcb_inh_both_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_both_mv[p++] = 0x0240u;
        dcb_inh_both_mv[p++] = (uint32_t)(dm_both_va & 0xFFFFFFFFull);
        dcb_inh_both_mv[p++] = (uint32_t)((dm_both_va >> 32) & 0xFFFFu);
        dcb_inh_both_mv[p++] = pm4_hdr3(0x15u, 5u);
        dcb_inh_both_mv[p++] = 480u; dcb_inh_both_mv[p++] = 270u; dcb_inh_both_mv[p++] = 1u; dcb_inh_both_mv[p++] = 1u;
        dcb_inh_both_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_both_mv[p++] = 0x020Cu;
        dcb_inh_both_mv[p++] = PGM_TSR_INH; dcb_inh_both_mv[p++] = 0x0001u;
        dcb_inh_both_mv[p++] = pm4_hdr3(0x76u, 4u); dcb_inh_both_mv[p++] = 0x0240u;
        dcb_inh_both_mv[p++] = (uint32_t)(co_va & 0xFFFFFFFFull);
        dcb_inh_both_mv[p++] = (uint32_t)((co_va >> 32) & 0xFFFFu);
        dcb_inh_both_mv[p++] = pm4_hdr3(0x15u, 5u);
        dcb_inh_both_mv[p++] = 480u; dcb_inh_both_mv[p++] = 270u; dcb_inh_both_mv[p++] = 1u; dcb_inh_both_mv[p++] = 1u;
    }

    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_inh_disp_mv; desc.word_count = 320u;
    for (i = 0u; i < 5u; ++i) { /* 3 hits arm strict lock + 2 fast-path splices */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 3u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.render_height == 1080u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(g_probe_splice_last_in.motion_vectors.valid == 1u);
    assert(opti_tsharp_width(g_probe_splice_last_in.motion_vectors.words) == 3840u);
    assert(opti_tsharp_height(g_probe_splice_last_in.motion_vectors.words) == 2160u);

    /* When BOTH render-res 1920x1080 MV and display-res 3840x2160 MV are sticky, exact 1920x1080 still wins! */
    desc.words = dcb_inh_both_mv; desc.word_count = 320u;
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(g_probe_splice_after_calls == 4u);
    assert(opti_tsharp_width(g_probe_splice_last_in.motion_vectors.words) == 1920u);
    assert(opti_tsharp_height(g_probe_splice_last_in.motion_vectors.words) == 1080u);

    /* Subtest 3: 120 sequential sub-IB calls (> old 48 BG / 64 FAST cap) reach TSR in BOTH !armed BG & fast-path! */
    for (i = 0u; i < 512u; ++i) {
        root_120_ib[i] = 0x80000000u;
    }
    for (i = 0u; i < 120u; ++i) {
        uint32_t j;
        for (j = 0u; j < 32u; ++j) {
            sub_ibs[i][j] = 0x80000000u;
        }
    }
    {
        uint64_t sva = (uint64_t)(uintptr_t)tbl_strict;
        p = 0u;
        sub_ibs[119][p++] = pm4_hdr3(0x76u, 4u); sub_ibs[119][p++] = 0x020Cu;
        sub_ibs[119][p++] = PGM_STRICT; sub_ibs[119][p++] = 0x0001u;
        sub_ibs[119][p++] = pm4_hdr3(0x76u, 4u); sub_ibs[119][p++] = 0x0240u;
        sub_ibs[119][p++] = (uint32_t)(sva & 0xFFFFFFFFull);
        sub_ibs[119][p++] = (uint32_t)((sva >> 32) & 0xFFFFu);
        sub_ibs[119][p++] = pm4_hdr3(0x15u, 5u);
        sub_ibs[119][p++] = 480u; sub_ibs[119][p++] = 270u; sub_ibs[119][p++] = 1u; sub_ibs[119][p++] = 1u;

        p = 0u;
        for (i = 0u; i < 120u; ++i) {
            uint64_t iba = (uint64_t)(uintptr_t)sub_ibs[i];
            root_120_ib[p++] = pm4_hdr3(0x3Fu, 4u);
            root_120_ib[p++] = (uint32_t)(iba & 0xFFFFFFFFull);
            root_120_ib[p++] = (uint32_t)((iba >> 32) & 0xFFFFu);
            root_120_ib[p++] = 32u; /* CALL (bit 20 == 0), 32 words */
        }
    }
    opti_probe_reset_live_capture(); /* armed == 0 -> exercises OPTI_PROBE_BG_IB_BUDGET (160) & FAST (192)! */
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = root_120_ib; desc.word_count = 512u;
    for (i = 0u; i < 5u; ++i) { /* Submits 1..3 (!armed BG) arm; submits 4..5 (fast-path) splice! */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 3u);
    assert(g_probe_splice_last_in.render_width == 1920u && g_probe_splice_last_in.output_width == 3840u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_pbz_strict_site_no_hijack_display_res_sticky_mv_and_160_ib_chain\n");
}

/* =========================================================================
 * Test 46: PKT3_DISPATCH_INDIRECT (0x16) Strictly Read-Only Diagnostic,
 *          300-IB Chained DCB Reaching End-of-Frame 480x270 TSR (tr=0),
 *          !armed Tiny/3D Table Skip, and GFX10 DCC Output SRV Guard
 * ========================================================================= */
static OPTI_TEST_NOINLINE void test_pbz_indirect_readonly_300_ib_no_trunc_and_dcc_output_guard(void) {
    static uint32_t        tbl_tsr[1024];
    static uint32_t        tbl_dcc_and_uav[1024];
    static uint32_t        tbl_dcc_only[1024];
    static uint32_t        tbl_dcc_writable[1024];
    static uint32_t        tbl_junk_pool[1160][8]; /* 1030 unique 32B dummy tables + 4096B ASan tail pad */
    static uint32_t        dcb_ind_readonly[320];
    static uint32_t        dcb_dcc_prefer[320];
    static uint32_t        dcb_dcc_only[320];
    static uint32_t        dcb_dcc_writable[320];
    static uint32_t        dcb_bg_junk[10240];
    static uint32_t        root_300_ib[1280];
    static uint32_t        sub_ibs[300][32];
    static OptiAutoDiag    diag;
    static OptiProbeResult probe_res;
    static char            logs[64][OPTI_LOG_LINE_LEN];
    const uint32_t         PGM_TSR = 0x00610000u;
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    uint8_t                dummy_eb[512];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               i, p;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    /* Uncompressed strict-upscale TSR table: 2136x1204(0x24) -> 3840x2160(0x24) */
    memset(tbl_tsr, 0, sizeof(tbl_tsr));
    make_gfx10_tsharp_sw(&tbl_tsr[0u / 4u],   UINT64_C(0x6400000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[32u / 4u],  UINT64_C(0x6410000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[64u / 4u],  UINT64_C(0x6420000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[96u / 4u],  UINT64_C(0x6430000000), 3840u, 2160u, 0x24u, 27u);

    /* Uncompressed Output UAV FIRST (@0x6500000000, bit28 META_DATA_ADDRESS_LO set to prove bit28 != DCC!),
     * DCC-writable UAV SECOND (@0x6580000000, bit21+bit20), read-only DCC SRV THIRD (@0x6600000000, bit21 only) */
    memset(tbl_dcc_and_uav, 0, sizeof(tbl_dcc_and_uav));
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[0u / 4u],   UINT64_C(0x6440000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[32u / 4u],  UINT64_C(0x6450000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[64u / 4u],  UINT64_C(0x6460000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[96u / 4u],  UINT64_C(0x6500000000), 3840u, 2160u, 0x24u, 27u);
    tbl_dcc_and_uav[96u / 4u + 6u] |= (1u << 28); /* META_DATA_ADDRESS_LO bit only (COMPRESSION_EN=0 -> uncompressed!) */
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[128u / 4u], UINT64_C(0x6580000000), 3840u, 2160u, 0x24u, 27u);
    tbl_dcc_and_uav[128u / 4u + 6u] |= (1u << 21) | (1u << 20); /* COMPRESSION_EN + WRITE_COMPRESS_ENABLE (rank 1) */
    make_gfx10_tsharp_sw(&tbl_dcc_and_uav[160u / 4u], UINT64_C(0x6600000000), 3840u, 2160u, 0x24u, 27u);
    tbl_dcc_and_uav[160u / 4u + 6u] |= (1u << 21); /* COMPRESSION_EN=1, WRITE_COMPRESS_ENABLE=0 -> read-only DCC SRV (rank 2) */

    /* ONLY a read-only DCC SRV (bit21=1, bit20=0): MUST be fail-closed refused by can_splice_dcb! */
    memset(tbl_dcc_only, 0, sizeof(tbl_dcc_only));
    make_gfx10_tsharp_sw(&tbl_dcc_only[0u / 4u],  UINT64_C(0x6470000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dcc_only[32u / 4u], UINT64_C(0x6480000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_only[64u / 4u], UINT64_C(0x6490000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_only[96u / 4u], UINT64_C(0x6700000000), 3840u, 2160u, 0x24u, 27u);
    tbl_dcc_only[96u / 4u + 6u] |= (1u << 21); /* Read-only DCC SRV */

    /* Legitimate RDNA2 DCC-writable UAV (bit21=1, bit20=1) as sole Output: MUST BE ALLOWED! */
    memset(tbl_dcc_writable, 0, sizeof(tbl_dcc_writable));
    make_gfx10_tsharp_sw(&tbl_dcc_writable[0u / 4u],  UINT64_C(0x64a0000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_dcc_writable[32u / 4u], UINT64_C(0x64b0000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_writable[64u / 4u], UINT64_C(0x64c0000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_dcc_writable[96u / 4u], UINT64_C(0x6800000000), 3840u, 2160u, 0x24u, 27u);
    tbl_dcc_writable[96u / 4u + 6u] |= (1u << 21) | (1u << 20); /* RDNA2 DCC-writable UAV */

    memset(tbl_junk_pool, 0, sizeof(tbl_junk_pool));

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    memset(dummy_eb, 0, sizeof(dummy_eb));
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id             = "PPSA34579";
    ctx.console_model        = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config               = &cfg;
    ctx.shared_state         = shm;
    ctx.eboot_base           = (uint64_t)(uintptr_t)dummy_eb;
    ctx.eboot_size           = sizeof(dummy_eb);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.on_frame_before      = cb_probe_splice_before;
    ctx.on_frame_after       = cb_probe_splice_after;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    /* Subtest 1: PKT3_DISPATCH_INDIRECT (0x16, both SET_BASE+3dw and 4dw) is strictly READ-ONLY diagnostic! */
    for (i = 0u; i < 320u; ++i) { dcb_ind_readonly[i] = 0x80000000u; }
    {
        uint64_t tva = (uint64_t)(uintptr_t)tbl_tsr;
        p = 0u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x76u, 4u); dcb_ind_readonly[p++] = 0x020Cu;
        dcb_ind_readonly[p++] = PGM_TSR; dcb_ind_readonly[p++] = 0x0001u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x76u, 4u); dcb_ind_readonly[p++] = 0x0240u;
        dcb_ind_readonly[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_ind_readonly[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_ind_readonly[p++] = pm4_hdr3(0x11u, 4u);
        dcb_ind_readonly[p++] = 1u; dcb_ind_readonly[p++] = 0x1000u; dcb_ind_readonly[p++] = 0x0002u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x16u, 3u) | 2u;
        dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 1u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x16u, 4u);
        dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 1u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x16u, 3u);
        dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 1u;
        dcb_ind_readonly[p++] = pm4_hdr3(0x16u, 4u);
        dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 0u; dcb_ind_readonly[p++] = 1u;
    }
    g_probe_splice_after_calls = 0u;
    memset(&desc, 0, sizeof(desc));
    desc.words = dcb_ind_readonly; desc.word_count = 320u;
    for (i = 0u; i < 16u; ++i) { /* 16 * 4 = 64 indirect dispatches -> triggers read-only hdr_disp log! */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_dispatches_seen == 64u); /* Read-only diagnostic still records dispatches */
    assert(diag.dcb_clusters_found == 0u);   /* NEVER forms a spliceable cluster */
    assert(g_probe_splice_after_calls == 0u);
    assert(opti_probe_is_splice_armed() == 0);
    {
        int saw_ind_hdr_diag = 0;
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "[autodetect] hdr_disp DCB 0x0 d=0") != NULL &&
                strstr(logs[li], "2136x1204(0x24)") != NULL &&
                strstr(logs[li], "3840x2160(0x24)") != NULL) {
                saw_ind_hdr_diag++;
            }
        }
        assert(saw_ind_hdr_diag == 1);
    }
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    memset(&probe_res, 0, sizeof(probe_res));
    assert(opti_adapter_get_probe_result(&ctx, &probe_res) == 0);
    assert(probe_res.total_dispatches > 0u && probe_res.total_tables >= 1u);

    /* Subtest 2: 300 sequential sub-IB calls (> old 160/192/256 IB caps!) reach end-of-frame 480x270
     * DISPATCH_DIRECT TSR with truncated == 0 and lock + fast-splice cleanly! */
    for (i = 0u; i < 1280u; ++i) { root_300_ib[i] = 0x80000000u; }
    for (i = 0u; i < 300u; ++i) {
        uint32_t j;
        for (j = 0u; j < 32u; ++j) { sub_ibs[i][j] = 0x80000000u; }
    }
    {
        uint64_t tva = (uint64_t)(uintptr_t)tbl_tsr;
        p = 0u;
        sub_ibs[299][p++] = pm4_hdr3(0x76u, 4u); sub_ibs[299][p++] = 0x020Cu;
        sub_ibs[299][p++] = PGM_TSR; sub_ibs[299][p++] = 0x0001u;
        sub_ibs[299][p++] = pm4_hdr3(0x76u, 4u); sub_ibs[299][p++] = 0x0240u;
        sub_ibs[299][p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        sub_ibs[299][p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        sub_ibs[299][p++] = pm4_hdr3(0x15u, 5u);
        sub_ibs[299][p++] = 480u; sub_ibs[299][p++] = 270u; sub_ibs[299][p++] = 1u; sub_ibs[299][p++] = 1u;

        p = 0u;
        for (i = 0u; i < 300u; ++i) {
            uint64_t iba = (uint64_t)(uintptr_t)sub_ibs[i];
            root_300_ib[p++] = pm4_hdr3(0x3Fu, 4u);
            root_300_ib[p++] = (uint32_t)(iba & 0xFFFFFFFFull);
            root_300_ib[p++] = (uint32_t)((iba >> 32) & 0xFFFFu);
            root_300_ib[p++] = 32u; /* CALL (bit 20 == 0), 32 words */
        }
    }
    opti_probe_reset_live_capture(); /* armed == 0 -> exercises OPTI_PROBE_BG_IB_BUDGET (512) & FAST (512)! */
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = root_300_ib; desc.word_count = 1280u;
    for (i = 0u; i < 5u; ++i) { /* Submits 1..3 (!armed BG) arm; submits 4..5 (fast-path) splice! */
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 3u);
    assert(g_probe_splice_last_in.render_width == 2136u && g_probe_splice_last_in.render_height == 1204u);
    assert(g_probe_splice_last_in.output_width == 3840u && g_probe_splice_last_in.output_height == 2160u);
    assert(opti_adapter_trigger_probe(&ctx) == 0);
    memset(&probe_res, 0, sizeof(probe_res));
    assert(opti_adapter_get_probe_result(&ctx, &probe_res) == 0);
    assert(probe_res.truncated == 0u); /* Zero mid-frame IB truncation at 300 IBs! */

    /* Subtest 3a: Pass 2a prefers uncompressed Output UAV (@0x6500000000) over later DCC-writable & DCC-RO SRVs! */
    for (i = 0u; i < 320u; ++i) {
        dcb_dcc_prefer[i]   = 0x80000000u;
        dcb_dcc_only[i]     = 0x80000000u;
        dcb_dcc_writable[i] = 0x80000000u;
    }
    {
        uint64_t pva = (uint64_t)(uintptr_t)tbl_dcc_and_uav;
        uint64_t ova = (uint64_t)(uintptr_t)tbl_dcc_only;
        uint64_t wva = (uint64_t)(uintptr_t)tbl_dcc_writable;
        p = 0u;
        dcb_dcc_prefer[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_prefer[p++] = 0x020Cu;
        dcb_dcc_prefer[p++] = PGM_TSR; dcb_dcc_prefer[p++] = 0x0001u;
        dcb_dcc_prefer[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_prefer[p++] = 0x0240u;
        dcb_dcc_prefer[p++] = (uint32_t)(pva & 0xFFFFFFFFull);
        dcb_dcc_prefer[p++] = (uint32_t)((pva >> 32) & 0xFFFFu);
        dcb_dcc_prefer[p++] = pm4_hdr3(0x15u, 5u);
        dcb_dcc_prefer[p++] = 480u; dcb_dcc_prefer[p++] = 270u; dcb_dcc_prefer[p++] = 1u; dcb_dcc_prefer[p++] = 1u;

        p = 0u;
        dcb_dcc_only[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_only[p++] = 0x020Cu;
        dcb_dcc_only[p++] = PGM_TSR; dcb_dcc_only[p++] = 0x0001u;
        dcb_dcc_only[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_only[p++] = 0x0240u;
        dcb_dcc_only[p++] = (uint32_t)(ova & 0xFFFFFFFFull);
        dcb_dcc_only[p++] = (uint32_t)((ova >> 32) & 0xFFFFu);
        dcb_dcc_only[p++] = pm4_hdr3(0x15u, 5u);
        dcb_dcc_only[p++] = 480u; dcb_dcc_only[p++] = 270u; dcb_dcc_only[p++] = 1u; dcb_dcc_only[p++] = 1u;

        p = 0u;
        dcb_dcc_writable[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_writable[p++] = 0x020Cu;
        dcb_dcc_writable[p++] = PGM_TSR; dcb_dcc_writable[p++] = 0x0001u;
        dcb_dcc_writable[p++] = pm4_hdr3(0x76u, 4u); dcb_dcc_writable[p++] = 0x0240u;
        dcb_dcc_writable[p++] = (uint32_t)(wva & 0xFFFFFFFFull);
        dcb_dcc_writable[p++] = (uint32_t)((wva >> 32) & 0xFFFFu);
        dcb_dcc_writable[p++] = pm4_hdr3(0x15u, 5u);
        dcb_dcc_writable[p++] = 480u; dcb_dcc_writable[p++] = 270u; dcb_dcc_writable[p++] = 1u; dcb_dcc_writable[p++] = 1u;
    }
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_dcc_prefer; desc.word_count = 320u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(opti_tsharp_base_addr(g_probe_splice_last_in.output.words) == UINT64_C(0x6500000000));
    assert((g_probe_splice_last_in.output.words[6] & (1u << 21)) == 0u);

    /* Subtest 3b: Fail-closed refusal when ONLY a read-only DCC SRV (bit21=1, bit20=0) exists! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_dcc_only; desc.word_count = 320u;
    for (i = 0u; i < 5u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(g_probe_splice_after_calls == 0u);
    assert(opti_probe_is_splice_armed() == 0);

    /* Subtest 3b2: Legitimate RDNA2 DCC-writable UAV (bit21=1, bit20=1) as sole Output IS ALLOWED! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_dcc_writable; desc.word_count = 320u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(opti_tsharp_base_addr(g_probe_splice_last_in.output.words) == UINT64_C(0x6800000000));
    assert((g_probe_splice_last_in.output.words[6] & ((1u << 21) | (1u << 20))) ==
           ((1u << 21) | (1u << 20)));

    /* Subtest 3c: !armed background discovery skips 1030 tiny 2D (64x36x1) & 3D (32x32x4) Lumen/VSM
     * dispatches so they NEVER exhaust OPTI_PROBE_BG_TBL_BUDGET (1024) before end-of-frame TSR! */
    for (i = 0u; i < 10240u; ++i) { dcb_bg_junk[i] = 0x80000000u; }
    p = 0u;
    for (i = 0u; i < 1030u; ++i) {
        uint64_t jva = (uint64_t)(uintptr_t)tbl_junk_pool[i];
        dcb_bg_junk[p++] = pm4_hdr3(0x76u, 4u); dcb_bg_junk[p++] = 0x0240u;
        dcb_bg_junk[p++] = (uint32_t)(jva & 0xFFFFFFFFull);
        dcb_bg_junk[p++] = (uint32_t)((jva >> 32) & 0xFFFFu);
        dcb_bg_junk[p++] = pm4_hdr3(0x15u, 5u);
        if ((i & 1u) == 0u) {
            dcb_bg_junk[p++] = 64u; dcb_bg_junk[p++] = 36u; dcb_bg_junk[p++] = 1u; dcb_bg_junk[p++] = 1u;
        } else {
            dcb_bg_junk[p++] = 32u; dcb_bg_junk[p++] = 32u; dcb_bg_junk[p++] = 4u; dcb_bg_junk[p++] = 1u;
        }
    }
    {
        uint64_t tva = (uint64_t)(uintptr_t)tbl_tsr;
        dcb_bg_junk[p++] = pm4_hdr3(0x76u, 4u); dcb_bg_junk[p++] = 0x020Cu;
        dcb_bg_junk[p++] = PGM_TSR; dcb_bg_junk[p++] = 0x0001u;
        dcb_bg_junk[p++] = pm4_hdr3(0x76u, 4u); dcb_bg_junk[p++] = 0x0240u;
        dcb_bg_junk[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_bg_junk[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_bg_junk[p++] = pm4_hdr3(0x15u, 5u);
        dcb_bg_junk[p++] = 480u; dcb_bg_junk[p++] = 270u; dcb_bg_junk[p++] = 1u; dcb_bg_junk[p++] = 1u;
    }
    opti_probe_reset_live_capture(); /* armed == 0 -> bg_discovery == 1 */
    opti_ipc_init(shm);
    g_probe_splice_after_calls = 0u;
    desc.words = dcb_bg_junk; desc.word_count = p + 16u;
    for (i = 0u; i < 3u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 2136u && g_probe_splice_last_in.output_width == 3840u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_pbz_indirect_readonly_300_ib_no_trunc_and_dcc_output_guard\n");
}

/* =========================================================================
 * Test 47: Unified 6-Arg VMA-Safe Single SubmitDcb Hook, Pre-Walk dcb1 ABI
 *          Telemetry (Bit 29), 6-Arg/64-Bit Return Forwarding, & Decima /
 *          Northlight Engine Fingerprinting (CONTROL Resonant PPSA34547)
 * ========================================================================= */
static uint32_t g_dcb6_calls = 0u;
static uint64_t g_dcb6_args[6];
static int64_t fake_orig_submit_dcb6(uint64_t a0, uint64_t a1, uint64_t a2,
                                     uint64_t a3, uint64_t a4, uint64_t a5) {
    g_dcb6_calls++;
    g_dcb6_args[0] = a0;
    g_dcb6_args[1] = a1;
    g_dcb6_args[2] = a2;
    g_dcb6_args[3] = a3;
    g_dcb6_args[4] = a4;
    g_dcb6_args[5] = a5;
    return INT64_C(0x1122334455667788);
}

static OPTI_TEST_NOINLINE void test_single_dcb_6arg_vma_safe_abi_log_before_walk_and_decima_northlight_fp(void) {
    static uint32_t        tbl_tsr[1024];
    static uint32_t        dcb_tsr[320];
    static char            logs[64][OPTI_LOG_LINE_LEN];
    const uint32_t         PGM_TSR = 0x00770000u;
    const int64_t          RET64   = INT64_C(0x1122334455667788);
    uint64_t               dcb_got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb6;
    uint8_t                dummy_eb[512];
    long                   pg_l    = sysconf(_SC_PAGESIZE);
    size_t                 pg      = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t               *prot_none_pg;
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               i, p;
    size_t                 nlog, li;
    int                    idx_dcb1, idx_walk, dcb1_hits;

    prot_none_pg = (uint8_t *)mmap(NULL, pg, PROT_NONE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(prot_none_pg != MAP_FAILED);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);

    /* Uncompressed strict-upscale TSR table: 2136x1204(0x24) -> 3840x2160(0x24) */
    memset(tbl_tsr, 0, sizeof(tbl_tsr));
    make_gfx10_tsharp_sw(&tbl_tsr[0u / 4u],  UINT64_C(0x7000000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_tsr[32u / 4u], UINT64_C(0x7010000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[64u / 4u], UINT64_C(0x7020000000), 3840u, 2160u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_tsr[96u / 4u], UINT64_C(0x7030000000), 3840u, 2160u, 0x24u, 27u);

    for (i = 0u; i < 320u; ++i) { dcb_tsr[i] = 0x80000000u; }
    {
        uint64_t tva = (uint64_t)(uintptr_t)tbl_tsr;
        p = 0u;
        dcb_tsr[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr[p++] = 0x020Cu;
        dcb_tsr[p++] = PGM_TSR; dcb_tsr[p++] = 0x0001u;
        dcb_tsr[p++] = pm4_hdr3(0x76u, 4u); dcb_tsr[p++] = 0x0240u;
        dcb_tsr[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_tsr[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_tsr[p++] = pm4_hdr3(0x15u, 5u);
        dcb_tsr[p++] = 480u; dcb_tsr[p++] = 270u; dcb_tsr[p++] = 1u; dcb_tsr[p++] = 1u;
    }

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    memset(dummy_eb, 0, sizeof(dummy_eb));
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA34547";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.shared_state          = shm;
    ctx.eboot_base            = (uint64_t)(uintptr_t)dummy_eb;
    ctx.eboot_size            = sizeof(dummy_eb);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;

    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);
    assert(dcb_got != (uint64_t)(uintptr_t)&fake_orig_submit_dcb6);

    /* (a1) Valid S16 {words, word_count}: 6-arg + 64-bit return forwarding, dcb1 log BEFORE PM4 walk */
    g_dcb6_calls               = 0u;
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    memset(&desc, 0, sizeof(desc));
    desc.words      = dcb_tsr;
    desc.word_count = 320u;
    {
        const uint64_t s0 = (uint64_t)(uintptr_t)&desc;
        const uint64_t s1 = UINT64_C(0x1111000000000001);
        const uint64_t s2 = UINT64_C(0x2222000000000002);
        const uint64_t s3 = UINT64_C(0x3333000000000003);
        const uint64_t s4 = UINT64_C(0x4444000000000004);
        const uint64_t s5 = UINT64_C(0x5555000000000005);
        int64_t        rc = ((OptiTestSubmit6Fn)(uintptr_t)dcb_got)(s0, s1, s2, s3, s4, s5);
        assert(rc == RET64);
        assert(g_dcb6_calls == 1u);
        assert(g_dcb6_args[0] == s0 && g_dcb6_args[1] == s1 && g_dcb6_args[2] == s2 &&
               g_dcb6_args[3] == s3 && g_dcb6_args[4] == s4 && g_dcb6_args[5] == s5);
    }
    nlog      = opti_ipc_log_copy_recent(shm, logs, 64u);
    idx_dcb1  = -1;
    idx_walk  = -1;
    dcb1_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] dcb1:") != NULL) {
            if (idx_dcb1 < 0) { idx_dcb1 = (int)li; }
            assert(strstr(logs[li], "lay=S16") != NULL);
            assert(strstr(logs[li], "wc0=320") != NULL);
            dcb1_hits++;
        } else if (idx_walk < 0 &&
                   (strstr(logs[li], "[autodetect] cluster ") != NULL ||
                    strstr(logs[li], "[autodetect] splice_prog:") != NULL ||
                    strstr(logs[li], "[autodetect] top_disp") != NULL)) {
            idx_walk = (int)li;
        }
    }
    assert(dcb1_hits == 1);
    assert(idx_dcb1 >= 0 && idx_walk >= 0 && idx_dcb1 < idx_walk);

    /* Submits #2 and #3: O(1) lay_cache[1] hit, 1-shot dcb1 log NOT repeated, TSR arms & splices */
    assert(((OptiTestSubmit6Fn)(uintptr_t)dcb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == RET64);
    assert(((OptiTestSubmit6Fn)(uintptr_t)dcb_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == RET64);
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    assert(g_probe_splice_last_in.render_width == 2136u && g_probe_splice_last_in.output_width == 3840u);
    nlog      = opti_ipc_log_copy_recent(shm, logs, 64u);
    dcb1_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] dcb1:") != NULL) { dcb1_hits++; }
    }
    assert(dcb1_hits == 1);

    /* (a2) Direct S_dir (words, word_count, ...) on single SubmitDcb also decodes, logs first, & splices */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_dcb6_calls               = 0u;
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 3u; ++i) {
        const uint64_t d0 = (uint64_t)(uintptr_t)dcb_tsr;
        const uint64_t d1 = 320u;
        const uint64_t d2 = UINT64_C(0xA000) + i;
        const uint64_t d3 = UINT64_C(0xB000) + i;
        const uint64_t d4 = UINT64_C(0xC000) + i;
        const uint64_t d5 = UINT64_C(0xD000) + i;
        assert(((OptiTestSubmit6Fn)(uintptr_t)dcb_got)(d0, d1, d2, d3, d4, d5) == RET64);
        assert(g_dcb6_args[0] == d0 && g_dcb6_args[1] == d1 && g_dcb6_args[2] == d2 &&
               g_dcb6_args[3] == d3 && g_dcb6_args[4] == d4 && g_dcb6_args[5] == d5);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls == 1u);
    nlog     = opti_ipc_log_copy_recent(shm, logs, 64u);
    idx_dcb1 = -1;
    idx_walk = -1;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] dcb1:") != NULL) {
            if (idx_dcb1 < 0) { idx_dcb1 = (int)li; }
            assert(strstr(logs[li], "lay=S_dir") != NULL);
        } else if (idx_walk < 0 &&
                   (strstr(logs[li], "[autodetect] cluster ") != NULL ||
                    strstr(logs[li], "[autodetect] splice_prog:") != NULL)) {
            idx_walk = (int)li;
        }
    }
    assert(idx_dcb1 >= 0 && idx_walk >= 0 && idx_dcb1 < idx_walk);

    /* (b) Active (Upscaler == FSR31, NOT idle-bypassed) with unmapped/garbage a0 (CONTROL Resonant repro!):
     *     MUST NEVER crash, MUST emit dcb1 raw_unrd log, MUST forward all 6 args + 64-bit return untouched! */
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    g_dcb6_calls               = 0u;
    g_probe_splice_after_calls = 0u;
    {
        const uint64_t bad_a0[5] = {
            (uint64_t)(uintptr_t)prot_none_pg,
            UINT64_C(0x0000400000001000),
            UINT64_C(0x1234),
            ((uint64_t)(uintptr_t)&desc) + 1u,
            0u
        };
        for (i = 0u; i < 5u; ++i) {
            const uint64_t b0 = bad_a0[i];
            const uint64_t b1 = UINT64_C(0xF100000000000000) | (uint64_t)i;
            const uint64_t b2 = UINT64_C(0xF200000000000000) | (uint64_t)i;
            const uint64_t b3 = UINT64_C(0xF300000000000000) | (uint64_t)i;
            const uint64_t b4 = UINT64_C(0xF400000000000000) | (uint64_t)i;
            const uint64_t b5 = UINT64_C(0xF500000000000000) | (uint64_t)i;
            int64_t        rc = ((OptiTestSubmit6Fn)(uintptr_t)dcb_got)(b0, b1, b2, b3, b4, b5);
            assert(rc == RET64);
            assert(g_dcb6_calls == i + 1u);
            assert(g_dcb6_args[0] == b0 && g_dcb6_args[1] == b1 && g_dcb6_args[2] == b2 &&
                   g_dcb6_args[3] == b3 && g_dcb6_args[4] == b4 && g_dcb6_args[5] == b5);
        }
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(g_probe_splice_after_calls == 0u);
    nlog      = opti_ipc_log_copy_recent(shm, logs, 64u);
    dcb1_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] dcb1:") != NULL) {
            assert(strstr(logs[li], "lay=raw_unrd") != NULL);
            dcb1_hits++;
        }
    }
    assert(dcb1_hits == 1);

    /* (a3) Upscaler == OFF 0-WC idle bypass on single SubmitDcb: 0 reads, 0 logs, 6-arg passthrough intact */
    opti_adapter_uninstall_active(&ctx);
    assert(dcb_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb6);
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
    opti_probe_reset_live_capture();
    opti_ipc_init(shm);
    assert(opti_adapter_install_active(&ctx) == 0);
    g_dcb6_calls = 0u;
    {
        const uint64_t o0 = (uint64_t)(uintptr_t)prot_none_pg;
        const uint64_t o1 = UINT64_C(0x901);
        const uint64_t o2 = UINT64_C(0x902);
        const uint64_t o3 = UINT64_C(0x903);
        const uint64_t o4 = UINT64_C(0x904);
        const uint64_t o5 = UINT64_C(0x905);
        assert(((OptiTestSubmit6Fn)(uintptr_t)dcb_got)(o0, o1, o2, o3, o4, o5) == RET64);
        assert(g_dcb6_calls == 1u);
        assert(g_dcb6_args[0] == o0 && g_dcb6_args[1] == o1 && g_dcb6_args[2] == o2 &&
               g_dcb6_args[3] == o3 && g_dcb6_args[4] == o4 && g_dcb6_args[5] == o5);
    }
    nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
    for (li = 0u; li < nlog; ++li) {
        assert(strstr(logs[li], "[autodetect] dcb1:") == NULL);
    }
    opti_adapter_uninstall_active(&ctx);
    assert(dcb_got == (uint64_t)(uintptr_t)&fake_orig_submit_dcb6);

    /* (c) Engine fingerprinting: "Decimal"/"Decimation" MUST NOT match Decima;
     *     "DecimaEngine" matches Decima; "RemedyEntertainment" (even alongside "Decimal") matches Northlight! */
    {
        struct {
            const char *payload;
            const char *title_id;
            const char *must_match;     /* NULL = verify must_not_match only */
            const char *must_not_match;
        } k_fp_cases[4] = {
            { "FixedDecimalFormat DecimationMeshLOD", "PPSA90001", NULL,         "Decima" },
            { "DecimaEngine::RenderGraph",            "PPSA90002", "Decima",     NULL     },
            { "Decimal Decimation RemedyEntertainment", "PPSA34547", "Northlight", "Decima" },
            { "NorthlightCoreRenderPipeline",         "PPSA90004", "Northlight", NULL     }
        };
        size_t ci;
        for (ci = 0u; ci < 4u; ++ci) {
            uint8_t               *img;
            uint8_t               *ro;
            OptiAdapterContext     fctx;
            OptiEngineFingerprint  fp;
            img = (uint8_t *)mmap(NULL, pg * 2u, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            assert(img != MAP_FAILED);
            ro = img + pg;
            memset(ro, 0, pg);
            memcpy(ro + 0x40u, k_fp_cases[ci].payload, strlen(k_fp_cases[ci].payload) + 1u);
            assert(mprotect(img, pg, PROT_NONE) == 0);

            memset(&fctx, 0, sizeof(fctx));
            fctx.title_id      = k_fp_cases[ci].title_id;
            fctx.console_model = (uint32_t)OPTI_CONSOLE_BASE;
            fctx.eboot_base    = (uint64_t)(uintptr_t)img;
            fctx.eboot_size    = (uint64_t)(pg * 2u);
            memset(&fp, 0, sizeof(fp));
            opti_probe_fingerprint_ctx(&fctx, &fp);

            if (k_fp_cases[ci].must_not_match != NULL) {
                assert(strcmp(fp.engine, k_fp_cases[ci].must_not_match) != 0);
            }
            if (k_fp_cases[ci].must_match != NULL) {
                assert(strcmp(fp.engine, k_fp_cases[ci].must_match) == 0);
            }
            assert(munmap(img, pg * 2u) == 0);
        }
    }

    opti_probe_reset_live_capture();
    free(shm);
    assert(munmap(prot_none_pg, pg) == 0);
    printf("[PASS] test_single_dcb_6arg_vma_safe_abi_log_before_walk_and_decima_northlight_fp\n");
}

/* =========================================================================
 * Test 48: [autodetect] engine= Logged & Published BEFORE cand->install()
 *          Runs (Even if install() Fails or Fires Immediate Live Hook!)
 * ========================================================================= */
static int g_pre_install_saw_engine_log  = 0;
static int g_pre_install_saw_engine_diag = 0;
static int g_pre_install_rc              = 0;

static int pre_install_order_detect(const OptiAdapterContext *ctx, int *out_confidence) {
    (void)ctx;
    if (out_confidence) { *out_confidence = 99; }
    return 0;
}

static int pre_install_order_install(OptiAdapterContext *ctx) {
    static char         ilogs[32][OPTI_LOG_LINE_LEN];
    static OptiAutoDiag idiag;
    OptiSharedState    *shm = ctx ? (OptiSharedState *)ctx->shared_state : NULL;
    size_t              n, i;

    if (shm && opti_ipc_is_valid(shm)) {
        n = opti_ipc_log_copy_recent(shm, ilogs, 32u);
        for (i = 0u; i < n; ++i) {
            if (strstr(ilogs[i], "[autodetect] engine=Northlight") != NULL) {
                g_pre_install_saw_engine_log = 1;
            }
        }
        memset(&idiag, 0, sizeof(idiag));
        if (opti_ipc_read_auto_diag(shm, &idiag) == 0 &&
            strcmp(idiag.detected_engine, "Northlight") == 0) {
            g_pre_install_saw_engine_diag = 1;
        }
        opti_ipc_log_push(shm, "[test] cand_install_entered");
    }
    return g_pre_install_rc;
}

static void pre_install_order_uninstall(OptiAdapterContext *ctx) {
    (void)ctx;
}

static const OptiAdapter k_pre_install_order_adapter = {
    .kind      = OPTI_ADAPTER_PROFILE,
    .name      = "pre_install_order_probe",
    .priority  = 120,
    .detect    = pre_install_order_detect,
    .install   = pre_install_order_install,
    .uninstall = pre_install_order_uninstall
};

static OPTI_TEST_NOINLINE void test_autodetect_engine_logged_and_published_before_cand_install(void) {
    static char         logs[32][OPTI_LOG_LINE_LEN];
    static OptiAutoDiag diag;
    long                pg_l = sysconf(_SC_PAGESIZE);
    size_t              pg   = (pg_l > 0) ? (size_t)pg_l : 4096u;
    uint8_t            *img;
    uint8_t            *ro;
    OptiSharedState    *shm;
    OptiAdapterContext  ctx;
    OptiConfig          cfg;
    size_t              nlog, li;
    int                 idx_engine, idx_install, idx_cascade, engine_hits;

    img = (uint8_t *)mmap(NULL, pg * 2u, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(img != MAP_FAILED);
    ro = img + pg;
    memset(ro, 0, pg);
    memcpy(ro + 0x80u, "Decimal RemedyEntertainment Northlight", 39u);
    assert(mprotect(img, pg, PROT_NONE) == 0);

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);
    opti_ipc_init(shm);
    opti_config_init_defaults(&cfg);

    /* Case 1: cand->install() succeeds — engine= log & auto_diag MUST already exist INSIDE install(),
     * and exact log order MUST be: [autodetect] engine= -> [test] cand_install_entered -> [autodetect] cascade: */
    opti_adapter_reset_registry();
    assert(opti_adapter_register(&k_pre_install_order_adapter) == 0);

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id      = "PPSA34547";
    ctx.console_model = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.eboot_base    = (uint64_t)(uintptr_t)img;
    ctx.eboot_size    = (uint64_t)(pg * 2u);
    ctx.config        = &cfg;
    ctx.shared_state  = shm;

    g_pre_install_saw_engine_log  = 0;
    g_pre_install_saw_engine_diag = 0;
    g_pre_install_rc              = 0;
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(g_pre_install_saw_engine_log == 1);
    assert(g_pre_install_saw_engine_diag == 1);

    nlog        = opti_ipc_log_copy_recent(shm, logs, 32u);
    idx_engine  = -1;
    idx_install = -1;
    idx_cascade = -1;
    engine_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] engine=Northlight") != NULL) {
            if (idx_engine < 0) { idx_engine = (int)li; }
            engine_hits++;
        } else if (strstr(logs[li], "[test] cand_install_entered") != NULL && idx_install < 0) {
            idx_install = (int)li;
        } else if (strstr(logs[li], "[autodetect] cascade: active=pre_install_order_probe") != NULL &&
                   idx_cascade < 0) {
            idx_cascade = (int)li;
        }
    }
    assert(engine_hits == 1);
    assert(idx_engine >= 0 && idx_install >= 0 && idx_cascade >= 0);
    assert(idx_engine < idx_install && idx_install < idx_cascade);

    /* Case 2: Re-calling install on the same eboot_base MUST NOT spam duplicate engine= logs */
    assert(opti_adapter_install_active(&ctx) == 0);
    nlog        = opti_ipc_log_copy_recent(shm, logs, 32u);
    engine_hits = 0;
    for (li = 0u; li < nlog; ++li) {
        if (strstr(logs[li], "[autodetect] engine=Northlight") != NULL) { engine_hits++; }
    }
    assert(engine_hits == 1);
    opti_adapter_uninstall_active(&ctx);

    /* Case 3: Even if cand->install() FAILS (returns -1), engine= was STILL logged & published BEFORE install! */
    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    assert(opti_adapter_register(&k_pre_install_order_adapter) == 0);
    g_pre_install_saw_engine_log  = 0;
    g_pre_install_saw_engine_diag = 0;
    g_pre_install_rc              = -1;
    assert(opti_adapter_install_active(&ctx) != 0);
    assert(g_pre_install_saw_engine_log == 1);
    assert(g_pre_install_saw_engine_diag == 1);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strcmp(diag.detected_engine, "Northlight") == 0);

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    free(shm);
    assert(munmap(img, pg * 2u) == 0);
    printf("[PASS] test_autodetect_engine_logged_and_published_before_cand_install\n");
}

static uint32_t g_split_rec_calls = 0u;
static uint32_t g_split_rec_seg_n = 0u;
static uint64_t g_split_rec_vas[32];
static uint32_t g_split_rec_wcs[32];
static uint32_t g_split_fake_our_ib[16];
static uint8_t  g_split_want_skip_orig = 1u;
static uint8_t  g_split_want_coalesced = 0u;
static uint32_t g_split_cb_hits        = 0u;
static uint32_t g_split_seen_pgm_lo    = 0u;
static uint32_t g_split_seen_ud0       = 0u;
static uint8_t  g_split_seen_ud0_valid = 0u;
static int64_t  g_split_fail_our_rc    = 0;

static int cb_probe_split_after(void *user, OptiFrameInputs *in) {
    (void)user;
    if (!in || in->dcb_split_mode != 1u || !in->dcb_cs_sh_regs || !in->dcb_cs_sh_valid) {
        return 0;
    }
    g_split_cb_hits++;
    if (in->dcb_cs_sh_valid[0x020Cu - OPTI_CS_SH_REG_BASE]) {
        g_split_seen_pgm_lo = in->dcb_cs_sh_regs[0x020Cu - OPTI_CS_SH_REG_BASE];
    }
    g_split_seen_ud0_valid = in->dcb_cs_sh_valid[0x0240u - OPTI_CS_SH_REG_BASE];
    if (g_split_seen_ud0_valid) {
        g_split_seen_ud0 = in->dcb_cs_sh_regs[0x0240u - OPTI_CS_SH_REG_BASE];
    }
    in->dcb_split_ib_va     = (uint64_t)(uintptr_t)g_split_fake_our_ib;
    in->dcb_split_ib_words  = 16u;
    in->dcb_split_skip_orig = g_split_want_skip_orig;
    if (g_split_want_coalesced && in->dcb_split_src_va != 0u && in->dcb_split_src_words > 0u) {
        in->dcb_split_coalesced = 1u;
    }
    return 1;
}

static int64_t fake_rec_submit_dcb_s16(uint64_t a0, uint64_t a1, uint64_t a2,
                                       uint64_t a3, uint64_t a4, uint64_t a5) {
    const OptiProbeAgcSubmitDesc *d = (const OptiProbeAgcSubmitDesc *)(uintptr_t)a0;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5;
    g_split_rec_calls++;
    if (d && g_split_rec_seg_n < 32u) {
        g_split_rec_vas[g_split_rec_seg_n] = (uint64_t)(uintptr_t)d->words;
        g_split_rec_wcs[g_split_rec_seg_n] = d->word_count;
        g_split_rec_seg_n++;
    }
    if (d && g_split_fail_our_rc != 0 &&
        (uint64_t)(uintptr_t)d->words == (uint64_t)(uintptr_t)g_split_fake_our_ib) {
        return g_split_fail_our_rc;
    }
    return 0;
}

static int64_t fake_rec_submit_multi_par(uint64_t a0, uint64_t a1, uint64_t a2,
                                         uint64_t a3, uint64_t a4, uint64_t a5) {
    const uint64_t *ptrs  = (const uint64_t *)(uintptr_t)a0;
    const uint32_t *sizes = (const uint32_t *)(uintptr_t)a1;
    uint32_t        cnt   = (uint32_t)a2;
    uint32_t        k;
    (void)a3; (void)a4; (void)a5;
    g_split_rec_calls++;
    for (k = 0u; k < cnt && g_split_rec_seg_n < 32u; ++k) {
        g_split_rec_vas[g_split_rec_seg_n] = ptrs[k];
        g_split_rec_wcs[g_split_rec_seg_n] = sizes[k];
        g_split_rec_seg_n++;
    }
    return 0;
}

static void write_utf16le_z(uint16_t *dst, const char *s, int32_t *out_num) {
    size_t i = 0u;
    while (s[i] != '\0') {
        dst[i] = (uint16_t)(unsigned char)s[i];
        ++i;
    }
    dst[i]   = 0u;
    *out_num = (int32_t)(i + 1u);
}

static OPTI_TEST_NOINLINE void test_b8_safe_ib1_split_and_ue_cvar_live_tsr_async_compute(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t tbl[1024];
    static uint32_t dcb_s16[64];
    static uint32_t dcb_s16_orig[64];
    static uint32_t dcb_cond[64];
    static uint32_t dcb_pred[64];
    static uint32_t ib1_root[64];
    static uint32_t ib2_sub[64];
    static uint32_t dummy_other[16];
    uint64_t        s16_got   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    uint64_t        multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               tva;
    uint32_t               i, p;

    memset(tbl, 0, sizeof(tbl));
    make_gfx10_tsharp_sw(&tbl[0u / 4u],  UINT64_C(0x5200000000), 2136u, 1204u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl[32u / 4u], UINT64_C(0x5210000000), 2136u, 1204u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl[64u / 4u], UINT64_C(0x5220000000), 2136u, 1204u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl[96u / 4u], UINT64_C(0x5230000000), 3840u, 2160u, 0x24u, 27u);
    tva = (uint64_t)(uintptr_t)tbl;

    for (i = 0u; i < 64u; ++i) {
        dcb_s16[i]  = 0x80000000u;
        dcb_cond[i] = 0x80000000u;
        dcb_pred[i] = 0x80000000u;
        ib1_root[i] = 0x80000000u;
        ib2_sub[i]  = 0x80000000u;
    }
    for (i = 0u; i < 16u; ++i) {
        dummy_other[i]         = 0x80000000u;
        g_split_fake_our_ib[i] = 0x80000000u;
    }

    /* DCB S16: [0..7]=SET_SH_REG, [8..12]=DISPATCH_DIRECT (5 dw), [13..63]=suffix NOPs */
    p = 0u;
    dcb_s16[p++] = pm4_hdr3(0x76u, 4u); dcb_s16[p++] = 0x020Cu;
    dcb_s16[p++] = 0x00771234u;         dcb_s16[p++] = 0x0001u;
    dcb_s16[p++] = pm4_hdr3(0x76u, 4u); dcb_s16[p++] = 0x0240u;
    dcb_s16[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_s16[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_s16[p++] = 0xC0031502u;
    dcb_s16[p++] = 480u; dcb_s16[p++] = 270u; dcb_s16[p++] = 1u; dcb_s16[p++] = 1u;
    assert(p == 13u);
    memcpy(dcb_s16_orig, dcb_s16, sizeof(dcb_s16));

    /* (1) S16 single-DCB split with skip_orig=1: 3 sequential segments, 0 game-DCB mutations */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                   = "PPSA17599";
    ctx.console_model              = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                     = &cfg;
    ctx.on_frame_after             = cb_probe_split_after;
    ctx.agc_submit_dcb_got_va      = (uint64_t)(uintptr_t)&s16_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);
    assert(opti_adapter_get_active()->kind == OPTI_ADAPTER_PROBE);

    g_split_want_skip_orig = 1u;
    g_split_cb_hits        = 0u;
    desc.words             = dcb_s16;
    desc.word_count        = 64u;
    desc._pad              = 0u;
    for (i = 0u; i < 4u; ++i) {
        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_split_cb_hits == 2u); /* Hit 3 arms+splits, Hit 4 fast-path splits */
    assert(g_split_seen_pgm_lo == 0x00771234u);
    assert(g_split_seen_ud0 == (uint32_t)(tva & 0xFFFFFFFFull));
    assert(g_split_rec_calls == 3u && g_split_rec_seg_n == 3u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)dcb_s16 && g_split_rec_wcs[0] == 8u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_split_rec_wcs[1] == 16u);
    assert(g_split_rec_vas[2] == (uint64_t)(uintptr_t)&dcb_s16[13] && g_split_rec_wcs[2] == 51u);
    assert(memcmp(dcb_s16, dcb_s16_orig, sizeof(dcb_s16)) == 0); /* ZERO game memory mutation! */

    /* (2) D_PAR multi-DCB split with call_depth==1 (IB2 flattened!) and skip_orig=0 -> atomic expansion */
    p = 0u;
    ib2_sub[p++] = pm4_hdr3(0x76u, 4u); ib2_sub[p++] = 0x020Cu;
    ib2_sub[p++] = 0x00771234u;         ib2_sub[p++] = 0x0001u;
    ib2_sub[p++] = pm4_hdr3(0x76u, 4u); ib2_sub[p++] = 0x0240u;
    ib2_sub[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    ib2_sub[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    ib2_sub[p++] = 0xC0031502u;
    ib2_sub[p++] = 480u; ib2_sub[p++] = 270u; ib2_sub[p++] = 1u; ib2_sub[p++] = 1u;
    assert(p == 13u);

    {
        uint64_t ib2_va = (uint64_t)(uintptr_t)ib2_sub;
        uint64_t ptrs[3];
        uint32_t sizes[3];
        /* ib1_root: [0..3]=NOPs, [4..7]=CALL ib2_sub(64), [8..63]=suffix NOPs */
        ib1_root[4] = pm4_hdr3(0x3Fu, 4u);
        ib1_root[5] = (uint32_t)(ib2_va & 0xFFFFFFFFull);
        ib1_root[6] = (uint32_t)((ib2_va >> 32) & 0xFFFFu);
        ib1_root[7] = 64u; /* CALL (bit 20 == 0) */

        ptrs[0]  = (uint64_t)(uintptr_t)dummy_other; sizes[0] = 16u;
        ptrs[1]  = (uint64_t)(uintptr_t)ib1_root;    sizes[1] = 64u;
        ptrs[2]  = (uint64_t)(uintptr_t)dummy_other; sizes[2] = 16u;

        g_split_want_skip_orig = 0u; /* Keep original dispatch before our_IB1 */
        g_split_rec_calls      = 0u;
        g_split_rec_seg_n      = 0u;
        assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                 (uint64_t)(uintptr_t)sizes,
                                                 3u, 0u, 0u, 0u) == 0);
        assert(g_split_rec_calls == 1u); /* ONE atomic SubmitMultiDcbs call! */
        assert(g_split_rec_seg_n == 7u); /* dummy0, ib1_pre(4), ib2_pre_incl(13), our_ib(16), ib2_suf(51), ib1_suf(56), dummy2 */
        assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)dummy_other && g_split_rec_wcs[0] == 16u);
        assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)ib1_root    && g_split_rec_wcs[1] == 4u);
        assert(g_split_rec_vas[2] == (uint64_t)(uintptr_t)ib2_sub     && g_split_rec_wcs[2] == 13u);
        assert(g_split_rec_vas[3] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_split_rec_wcs[3] == 16u);
        assert(g_split_rec_vas[4] == (uint64_t)(uintptr_t)&ib2_sub[13] && g_split_rec_wcs[4] == 51u);
        assert(g_split_rec_vas[5] == (uint64_t)(uintptr_t)&ib1_root[8] && g_split_rec_wcs[5] == 56u);
        assert(g_split_rec_vas[6] == (uint64_t)(uintptr_t)dummy_other && g_split_rec_wcs[6] == 16u);
    }

    /* (3) Fail-closed refusal on COND_EXEC (0x22) and predicated DISPATCH (bit 0) under SET_PREDICATION (0x20),
     *     while unpredicated GFX10 DISPATCH (0xC0031500/0xC0031502, bit 0 clear) MUST still split! */
    p = 0u;
    dcb_cond[p++] = pm4_hdr3(0x76u, 4u); dcb_cond[p++] = 0x020Cu;
    dcb_cond[p++] = 0x00771234u;         dcb_cond[p++] = 0x0001u;
    dcb_cond[p++] = pm4_hdr3(0x76u, 4u); dcb_cond[p++] = 0x0240u;
    dcb_cond[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_cond[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_cond[p++] = pm4_hdr3(0x22u, 5u); /* PKT3_COND_EXEC skipping next 8 dwords */
    dcb_cond[p++] = 0x1000u; dcb_cond[p++] = 0u; dcb_cond[p++] = 0u; dcb_cond[p++] = 8u;
    dcb_cond[p++] = 0xC0031502u;
    dcb_cond[p++] = 480u; dcb_cond[p++] = 270u; dcb_cond[p++] = 1u; dcb_cond[p++] = 1u;

    p = 0u;
    dcb_pred[p++] = pm4_hdr3(0x20u, 4u); /* GFX10 4-dword PKT3_SET_PREDICATION (op=1, non-zero VA) */
    dcb_pred[p++] = 0x10000000u; dcb_pred[p++] = 0x1000u; dcb_pred[p++] = 0x0001u;
    dcb_pred[p++] = pm4_hdr3(0x76u, 4u); dcb_pred[p++] = 0x020Cu;
    dcb_pred[p++] = 0x00771234u;         dcb_pred[p++] = 0x0001u;
    dcb_pred[p++] = pm4_hdr3(0x76u, 4u); dcb_pred[p++] = 0x0240u;
    dcb_pred[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_pred[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_pred[p++] = 0xC0031503u; /* bit 0 = 1 -> predicated dispatch MUST refuse */
    dcb_pred[p++] = 480u; dcb_pred[p++] = 270u; dcb_pred[p++] = 1u; dcb_pred[p++] = 1u;

    g_split_cb_hits   = 0u;
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    desc.words        = dcb_cond;
    desc.word_count   = 64u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 0u && g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);

    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    desc.words        = dcb_pred;
    desc.word_count   = 64u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 0u && g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);

    /* Unpredicated dispatch (0xC0031500, bit 0 clear) after SET_PREDICATION MUST split (Clair Obscur!) */
    dcb_pred[12]      = 0xC0031500u;
    g_split_cb_hits   = 0u;
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 1u && g_split_rec_calls == 3u && g_split_rec_seg_n == 3u);

    /* (3a2) Coalesced S16 depth-0 submit collapses 3 kicks -> 1 single aligned SubmitDcb call,
     *       and PKT3_SET_SH_REG_OFFSET (0x77) MUST NOT mark cs_sh_valid for raw 0x76 replay! */
    {
        static uint32_t dcb_sh77[64];
        uint32_t        qi;
        for (qi = 0u; qi < 64u; ++qi) {
            dcb_sh77[qi] = 0x80000000u;
        }
        p = 0u;
        dcb_sh77[p++] = pm4_hdr3(0x76u, 4u); dcb_sh77[p++] = 0x020Cu;
        dcb_sh77[p++] = 0x00771234u;         dcb_sh77[p++] = 0x0001u;
        dcb_sh77[p++] = pm4_hdr3(0x77u, 4u); dcb_sh77[p++] = 0x0240u;
        dcb_sh77[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_sh77[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_sh77[p++] = 0xC0031502u;
        dcb_sh77[p++] = 480u; dcb_sh77[p++] = 270u; dcb_sh77[p++] = 1u; dcb_sh77[p++] = 1u;

        g_split_want_coalesced = 1u;
        g_split_cb_hits        = 0u;
        g_split_rec_calls      = 0u;
        g_split_rec_seg_n      = 0u;
        g_split_seen_ud0_valid = 1u;
        desc.words             = dcb_sh77;
        desc.word_count        = 64u;
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        assert(g_split_cb_hits == 1u);
        assert(g_split_seen_ud0_valid == 0u); /* 0x77 offset write excluded from raw 0x76 restore */
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);
        assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)g_split_fake_our_ib &&
               g_split_rec_wcs[0] == 16u);
        g_split_want_coalesced = 0u;
        desc.words             = dcb_pred;
        desc.word_count        = 64u;
    }

    /* (3b) OOM bypass suppresses WC probe walks cleanly when armed==0 */
    opti_adapter_probe_set_oom_bypass(1);
    g_split_cb_hits   = 0u;
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 0u && g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);
    opti_adapter_probe_set_oom_bypass(0);

    /* (3b2) our_ib-only submit error must NOT leak to caller, MUST complete suffix, and MUST
     *       latch fail-closed split_faulted disarm on subsequent submits until reset! */
    g_split_fail_our_rc = -1;
    g_split_cb_hits     = 0u;
    g_split_rec_calls   = 0u;
    g_split_rec_seg_n   = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 1u && g_split_rec_calls == 3u && g_split_rec_seg_n == 3u);
    g_split_fail_our_rc = 0;
    g_split_cb_hits     = 0u;
    g_split_rec_calls   = 0u;
    g_split_rec_seg_n   = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_cb_hits == 0u && g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();

    /* (3c) Single SubmitAcb(queue_id=0x20, &single_desc, 64) MUST match S_q16 (n=1),
     *      NEVER B16 (n=32 out-of-bounds stack read -> Avatar/Crimson Desert fix)! */
    {
        uint64_t               acb_got = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
        OptiProbeAgcSubmitDesc single_acb;
        OptiSharedState       *shm_sq = (OptiSharedState *)calloc(1u, sizeof(*shm_sq));
        static char            sq_logs[16][OPTI_LOG_LINE_LEN];
        size_t                 nlog_sq;
        size_t                 li_sq;
        int                    saw_sq16 = 0;
        assert(shm_sq != NULL);
        opti_ipc_init(shm_sq);
        memset(&single_acb, 0, sizeof(single_acb));
        single_acb.words      = dcb_s16;
        single_acb.word_count = 64u;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id             = "PPSA01575";
        ctx.console_model        = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config               = &cfg;
        ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&acb_got;
        ctx.shared_state         = shm_sq;
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(((Submit6Fn)(uintptr_t)acb_got)(0x20u,
                                               (uint64_t)(uintptr_t)&single_acb,
                                               64u, 0u, 0u, 0u) == INT64_C(0x55AA1234));
        nlog_sq = opti_ipc_log_copy_recent(shm_sq, sq_logs, 16u);
        for (li_sq = 0u; li_sq < nlog_sq; ++li_sq) {
            if (strstr(sq_logs[li_sq], "acb:") != NULL &&
                strstr(sq_logs[li_sq], "lay=S_q16 n=1") != NULL) {
                saw_sq16 = 1;
            }
        }
        assert(saw_sq16 == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
        free(shm_sq);
    }

    /* (3d) Lazy .plt GOT targets inside [eboot_base, eboot_base+eboot_size) MUST NOT be hooked,
     *      and oom_bypass=1 MUST cap read-only flip-DCB probe walks to the bounded 32-sample
     *      diagnostic window and then auto-disarm/suppress further walks cleanly! */
    {
        static uint8_t   fake_lazy_eb[4096];
        uint64_t         lazy_acb_got = (uint64_t)(uintptr_t)(fake_lazy_eb + 0x100u);
        uint64_t         ext_dcb_got  = (uint64_t)(uintptr_t)&fake_orig_submit_acb;
        OptiAgcCbHead    cb_oom;
        OptiSharedState *shm_oom      = (OptiSharedState *)calloc(1u, sizeof(*shm_oom));
        static char      oom_logs[16][OPTI_LOG_LINE_LEN];
        size_t           after_window_logs;
        uint32_t         oi;
        assert(shm_oom != NULL);
        memset(fake_lazy_eb, 0, sizeof(fake_lazy_eb));
        opti_ipc_init(shm_oom);
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA34547";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.eboot_base            = (uint64_t)(uintptr_t)fake_lazy_eb;
        ctx.eboot_size            = (uint64_t)sizeof(fake_lazy_eb);
        ctx.config                = &cfg;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&ext_dcb_got;
        ctx.agc_submit_acb_got_va = (uint64_t)(uintptr_t)&lazy_acb_got;
        ctx.shared_state          = shm_oom;
        assert(opti_adapter_install_active(&ctx) == 0);
        assert(lazy_acb_got == (uint64_t)(uintptr_t)(fake_lazy_eb + 0x100u)); /* Lazy .plt stub skipped safely */
        assert(ext_dcb_got != (uint64_t)(uintptr_t)&fake_orig_submit_acb);    /* External slot hooked */

        opti_adapter_probe_set_oom_bypass(1);
        memset(&cb_oom, 0, sizeof(cb_oom));
        cb_oom.bottom = &dcb_s16[0];
        cb_oom.up     = &dcb_s16[16];
        cb_oom.down   = &dcb_s16[64];
        /* First armed flip capture runs read-only diagnostic and clears armed=0; subsequent flips bypass */
        opti_adapter_probe_on_flip_dcb(&cb_oom);
        assert(shm_oom->auto_diag.dcb_submits_seen == 1u);
        after_window_logs = opti_ipc_log_copy_recent(shm_oom, oom_logs, 16u);
        for (oi = 0u; oi < 8u; ++oi) {
            opti_adapter_probe_on_flip_dcb(&cb_oom);
        }
        assert(shm_oom->auto_diag.dcb_submits_seen == 1u);
        assert(opti_ipc_log_copy_recent(shm_oom, oom_logs, 16u) == after_window_logs);
        /* Even repeated rediscovery re-arms under OOM stay strictly bounded at 32 diagnostic samples */
        for (oi = 0u; oi < 35u; ++oi) {
            opti_probe_request_rediscovery();
            opti_adapter_probe_on_flip_dcb(&cb_oom);
        }
        assert(shm_oom->auto_diag.dcb_submits_seen == 32u);
        opti_adapter_probe_set_oom_bypass(0);

        opti_adapter_uninstall_active(&ctx);
        assert(ext_dcb_got == (uint64_t)(uintptr_t)&fake_orig_submit_acb);
        opti_probe_reset_live_capture();
        free(shm_oom);
    }

    /* (3e) Lazy-bound SubmitDcb / SubmitMultiDcbs GOTs MUST be retried idempotently
     *      from opti_probe_worker_poll() and opti_adapter_probe_on_flip_dcb() once rtld binds them. */
    {
        static uint8_t   fake_lazy_eb2[4096];
        const uint64_t   lazy_dcb_stub  = (uint64_t)(uintptr_t)(fake_lazy_eb2 + 0x100u);
        const uint64_t   lazy_mdcb_stub = (uint64_t)(uintptr_t)(fake_lazy_eb2 + 0x200u);
        const uint64_t   ext_dcb_fn     = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
        const uint64_t   ext_mdcb_fn    = (uint64_t)(uintptr_t)&fake_orig_submit_multi_dcbs;
        uint64_t         dcb_got        = lazy_dcb_stub;
        uint64_t         mdcb_got       = lazy_mdcb_stub;
        OptiAgcCbHead    cb_lz;
        OptiSharedState *shm_lz         = (OptiSharedState *)calloc(1u, sizeof(*shm_lz));
        static char      lz_logs[16][OPTI_LOG_LINE_LEN];
        size_t           n_before;
        size_t           n_after;
        assert(shm_lz != NULL);
        memset(fake_lazy_eb2, 0, sizeof(fake_lazy_eb2));
        opti_ipc_init(shm_lz);
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34547";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.eboot_base                  = (uint64_t)(uintptr_t)fake_lazy_eb2;
        ctx.eboot_size                  = (uint64_t)sizeof(fake_lazy_eb2);
        ctx.config                      = &cfg;
        ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&dcb_got;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&mdcb_got;
        ctx.shared_state                = shm_lz;

        assert(opti_adapter_install_active(&ctx) == 0);
        assert(dcb_got == lazy_dcb_stub);
        assert(mdcb_got == lazy_mdcb_stub);
        assert(strcmp(opti_probe_adapter_last_diag(), "passive_submit_got_unready") == 0);

        /* Repeated polls while still lazy must stay unhooked and emit zero log spam */
        n_before = opti_ipc_log_copy_recent(shm_lz, lz_logs, 16u);
        opti_probe_worker_poll(&ctx);
        opti_probe_worker_poll(&ctx);
        assert(dcb_got == lazy_dcb_stub);
        assert(mdcb_got == lazy_mdcb_stub);
        assert(opti_ipc_log_copy_recent(shm_lz, lz_logs, 16u) == n_before);

        /* Simulate rtld resolving SubmitMultiDcbs -> worker poll hooks it once */
        mdcb_got = ext_mdcb_fn;
        opti_probe_worker_poll(&ctx);
        assert(mdcb_got != ext_mdcb_fn);
        assert(dcb_got == lazy_dcb_stub);
        assert(strstr(opti_probe_adapter_last_diag(), "dcb=0 mdcb=1") != NULL);
        n_after = opti_ipc_log_copy_recent(shm_lz, lz_logs, 16u);
        assert(n_after == n_before + 1u);
        /* Idempotent second poll adds no duplicate log */
        opti_probe_worker_poll(&ctx);
        assert(opti_ipc_log_copy_recent(shm_lz, lz_logs, 16u) == n_after);

        /* Simulate rtld resolving SubmitDcb -> flip probe hooks it on first flip */
        dcb_got = ext_dcb_fn;
        memset(&cb_lz, 0, sizeof(cb_lz));
        cb_lz.bottom = &dcb_s16[0];
        cb_lz.up     = &dcb_s16[0];
        cb_lz.down   = &dcb_s16[64];
        opti_adapter_probe_on_flip_dcb(&cb_lz);
        assert(dcb_got != ext_dcb_fn);
        assert(strstr(opti_probe_adapter_last_diag(), "dcb=1 mdcb=1") != NULL);

        /* Uninstall must cleanly restore both lazily-hooked GOTs */
        opti_adapter_uninstall_active(&ctx);
        assert(dcb_got == ext_dcb_fn);
        assert(mdcb_got == ext_mdcb_fn);
        opti_probe_reset_live_capture();
        free(shm_lz);
    }

    /* (4) Synthetic UE5 FConsoleManager UTF-16LE walk + atomic r.TSR.AsyncCompute 1->0 & restore */
    {
        static uint8_t  fake_eboot[8192];
        static uint8_t  fake_mgr[128];
        static uint8_t  fake_objs[9][0xC0];
        static uint16_t fake_strs[9][64];
        static uint8_t  fake_tset[9 * 32];
        static const char *const k_names[9] = {
            "r.Shadow.MaxResolution",
            "r.MaxAnisotropy",
            "r.DetailMode",
            "r.TSR.AsyncCompute",
            "r.ViewDistanceScale",
            "r.ScreenPercentage",
            "r.DynamicRes.MinScreenPercentage",
            "r.DynamicRes.MaxScreenPercentage",
            "r.MipMapLODBias"
        };
        const int32_t ivals[4] = { 2048, 8, 2, 1 };
        const float   fvals[5] = { 1.0f, 75.0f, 50.0f, 100.0f, 1.0f };
        uint64_t      eb_va    = (uint64_t)(uintptr_t)fake_eboot;
        uint64_t      vt_mgr   = eb_va + 0x100u;
        uint64_t      vt_int   = eb_va + 0x140u;
        uint64_t      vt_flt   = eb_va + 0x180u;
        uint64_t      mgr_va   = (uint64_t)(uintptr_t)fake_mgr;
        uint64_t      tset_va  = (uint64_t)(uintptr_t)fake_tset;
        int32_t       tset_num = 9;
        int32_t       tset_max = 16;
        uint32_t      k;

        memset(fake_eboot, 0, sizeof(fake_eboot));
        memset(fake_mgr, 0, sizeof(fake_mgr));
        memset(fake_objs, 0, sizeof(fake_objs));
        memset(fake_strs, 0, sizeof(fake_strs));
        memset(fake_tset, 0, sizeof(fake_tset));

        /* Embed UE5 anchor strings so opti_ue_scan_ctx matches UE5 + TSR */
        memcpy(fake_eboot + 0x300u, "++UE5+Release-5.4", 18u);
        memcpy(fake_eboot + 0x340u, "r.ScreenPercentage", 19u);
        memcpy(fake_eboot + 0x380u, "r.TSR.History.ScreenPercentage", 31u);

        /* Populate 3 distinct vtables with 4 code pointers inside [eb_va, eb_va + sizeof) */
        for (k = 0u; k < 4u; ++k) {
            uint64_t fn = eb_va + 0x200u + (uint64_t)k * 16ull;
            memcpy(fake_eboot + 0x100u + k * 8u, &fn, 8u);
            memcpy(fake_eboot + 0x140u + k * 8u, &fn, 8u);
            memcpy(fake_eboot + 0x180u + k * 8u, &fn, 8u);
        }
        /* Store FConsoleManager *Singleton pointer inside eboot RW */
        memcpy(fake_eboot + 0x400u, &mgr_va, 8u);

        /* FConsoleManager: +0x00=vptr, +0x10=ConsoleObjects {Data, Num, Max} */
        memcpy(fake_mgr + 0x00u, &vt_mgr, 8u);
        memcpy(fake_mgr + 0x10u, &tset_va, 8u);
        memcpy(fake_mgr + 0x18u, &tset_num, 4u);
        memcpy(fake_mgr + 0x1Cu, &tset_max, 4u);

        /* Build 4 int32 ShadowedValue[2] CVars (+0x40) + 5 float ShadowedValue[2] CVars (+0x38) */
        for (k = 0u; k < 9u; ++k) {
            int32_t  snum = 0;
            int32_t  smax = 64;
            uint64_t sptr = (uint64_t)(uintptr_t)fake_strs[k];
            uint64_t optr = (uint64_t)(uintptr_t)fake_objs[k];
            write_utf16le_z(fake_strs[k], k_names[k], &snum);
            memcpy(fake_tset + k * 32u + 0u,  &sptr, 8u);
            memcpy(fake_tset + k * 32u + 8u,  &snum, 4u);
            memcpy(fake_tset + k * 32u + 12u, &smax, 4u);
            memcpy(fake_tset + k * 32u + 16u, &optr, 8u);
            if (k < 4u) {
                memcpy(fake_objs[k] + 0x00u, &vt_int, 8u);
                memcpy(fake_objs[k] + 0x40u, &ivals[k], 4u);
                memcpy(fake_objs[k] + 0x44u, &ivals[k], 4u);
            } else {
                memcpy(fake_objs[k] + 0x00u, &vt_flt, 8u);
                memcpy(fake_objs[k] + 0x38u, &fvals[k - 4u], 4u);
                memcpy(fake_objs[k] + 0x3Cu, &fvals[k - 4u], 4u);
            }
        }

        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_config_init_defaults(&cfg);
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;

        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id   = "PPSA34579";
        ctx.eboot_base = eb_va;
        ctx.eboot_size = sizeof(fake_eboot);
        ctx.config     = &cfg;

        /* dcb_probe attaches as primary (no SubmitDcb GOT -> passive), ue_cvar attaches as companion! */
        assert(opti_adapter_install_active(&ctx) == 0);
        {
            int32_t ac0 = -1, ac1 = -1;
            memcpy(&ac0, fake_objs[3] + 0x40u, 4u);
            memcpy(&ac1, fake_objs[3] + 0x44u, 4u);
            assert(ac0 == 0 && ac1 == 0); /* r.TSR.AsyncCompute atomically forced 1 -> 0! */
        }

        /* Switching upscaler -> OFF cleanly restores BOTH shadowed slots back to 1! */
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_OFF;
        opti_adapter_sync_config(&ctx, &cfg);
        {
            int32_t ac0 = -1, ac1 = -1;
            memcpy(&ac0, fake_objs[3] + 0x40u, 4u);
            memcpy(&ac1, fake_objs[3] + 0x44u, 4u);
            assert(ac0 == 1 && ac1 == 1);
        }

        /* Mip bias is relative to the game's setting and independent of DRS. */
        {
            OptiDrsState status = {0};
            float pair[2];
            assert(!opti_adapter_query_drs(&ctx, &status));
            assert(status.mip_bias_supported && !status.mip_bias_applied);
            cfg.mip_lod_bias_offset = -1.5f;
            opti_adapter_sync_config(&ctx, &cfg);
            opti_adapter_sync_config(&ctx, &cfg);
            memcpy(pair, fake_objs[8] + 0x38u, sizeof(pair));
            assert(pair[0] == -0.5f && pair[1] == -0.5f);
            assert(!opti_adapter_query_drs(&ctx, &status) && status.mip_bias_applied);
            cfg.mip_lod_bias_offset = 0.0f;
            opti_adapter_sync_config(&ctx, &cfg);
            memcpy(pair, fake_objs[8] + 0x38u, sizeof(pair));
            assert(pair[0] == 1.0f && pair[1] == 1.0f);
            cfg.mip_lod_bias_offset = 0.5f;
        }

        /* Re-enable FSR31 -> 0, then verify live DRS write + clean restore on uninstall! */
        cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
        opti_adapter_sync_config(&ctx, &cfg);
        assert(opti_adapter_apply_drs(&ctx, 60.0f, 90.0f, 80.0f) == 0);
        {
            float sp0 = 0.0f, sp1 = 0.0f;
            memcpy(&sp0, fake_objs[5] + 0x38u, 4u);
            memcpy(&sp1, fake_objs[5] + 0x3Cu, 4u);
            assert(sp0 == 80.0f && sp1 == 80.0f);
        }

        opti_adapter_uninstall_active(&ctx);
        {
            int32_t ac0 = -1, ac1 = -1;
            float   sp0 = 0.0f, sp1 = 0.0f;
            float mip[2];
            memcpy(mip, fake_objs[8] + 0x38u, sizeof(mip));
            assert(mip[0] == 1.0f && mip[1] == 1.0f);
            memcpy(&ac0, fake_objs[3] + 0x40u, 4u);
            memcpy(&ac1, fake_objs[3] + 0x44u, 4u);
            memcpy(&sp0, fake_objs[5] + 0x38u, 4u);
            memcpy(&sp1, fake_objs[5] + 0x3Cu, 4u);
            assert(ac0 == 1 && ac1 == 1);
            assert(sp0 == 75.0f && sp1 == 75.0f);
        }
    }

    printf("[PASS] test_b8_safe_ib1_split_and_ue_cvar_live_tsr_async_compute\n");
}

static OPTI_TEST_NOINLINE void test_draw_index_indirect_0x25_pred_exec_0x23_and_s16_seg_cap_no_false_arm(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t tbl[1024];
    static uint32_t ch_a0[64];
    static uint32_t ch_a1[64];
    static uint32_t dcb_p23[64];
    static uint32_t dcb_p23_ch0[64];
    static uint32_t dcb_p23_ch1[64];
    static uint32_t dcb_p23_end[64];
    static uint32_t chain5[5][64];
    static uint32_t dcb_sib0[64];
    static uint32_t dcb_sib1[64];
    static char     logs[32][OPTI_LOG_LINE_LEN];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint64_t               s16_got   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    uint64_t               multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    uint64_t               tva;
    uint32_t               i, k, p;
    size_t                 nlog, li;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);

    memset(tbl, 0, sizeof(tbl));
    make_gfx10_tsharp_sw(&tbl[0u / 4u],  UINT64_C(0x6200000000), 1920u, 1080u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl[32u / 4u], UINT64_C(0x6210000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl[64u / 4u], UINT64_C(0x6220000000), 1920u, 1080u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl[96u / 4u], UINT64_C(0x6230000000), 3840u, 2160u, 0x24u, 27u);
    tva = (uint64_t)(uintptr_t)tbl;

    for (i = 0u; i < 64u; ++i) {
        ch_a0[i]       = 0x80000000u;
        ch_a1[i]       = 0x80000000u;
        dcb_p23[i]     = 0x80000000u;
        dcb_p23_ch0[i] = 0x80000000u;
        dcb_p23_ch1[i] = 0x80000000u;
        dcb_p23_end[i] = 0x80000000u;
        dcb_sib0[i]    = 0x80000000u;
        dcb_sib1[i]    = 0x80000000u;
        for (k = 0u; k < 5u; ++k) {
            chain5[k][i] = 0x80000000u;
        }
    }
    for (i = 0u; i < 16u; ++i) {
        g_split_fake_our_ib[i] = 0x80000000u;
    }

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* (1) GT7 repro: PKT3_DRAW_INDEX_INDIRECT (0x25) with large data_offset before/after IB1 CHAIN
     *     MUST NOT poison cond_end / chain_in_cond / split.valid! */
    {
        const uint64_t a1_va = (uint64_t)(uintptr_t)ch_a1;
        int            saw_rej = 0;

        p = 0u;
        ch_a0[p++] = pm4_hdr3(0x25u, 5u); /* PKT3_DRAW_INDEX_INDIRECT */
        ch_a0[p++] = 0x2000u;             /* Indirect data_offset (previously misread as PRED_EXEC exec_dw!) */
        ch_a0[p++] = 0u; ch_a0[p++] = 0u; ch_a0[p++] = 0u;
        ch_a0[p++] = pm4_hdr3(0x3Fu, 4u); /* PKT3_INDIRECT_BUFFER CHAIN=1 */
        ch_a0[p++] = (uint32_t)(a1_va & 0xFFFFFFFFull);
        ch_a0[p++] = (uint32_t)((a1_va >> 32) & 0xFFFFu);
        ch_a0[p++] = (1u << 20) | 64u;

        p = 0u;
        ch_a1[p++] = pm4_hdr3(0x25u, 5u); /* Another PKT3_DRAW_INDEX_INDIRECT in chained chunk */
        ch_a1[p++] = 0x1234u;
        ch_a1[p++] = 0u; ch_a1[p++] = 0u; ch_a1[p++] = 0u;
        ch_a1[p++] = pm4_hdr3(0x76u, 4u); ch_a1[p++] = 0x020Cu;
        ch_a1[p++] = 0x00881234u;         ch_a1[p++] = 0x0001u;
        ch_a1[p++] = pm4_hdr3(0x76u, 4u); ch_a1[p++] = 0x0240u;
        ch_a1[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        ch_a1[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        ch_a1[p++] = 0xC0031500u;
        ch_a1[p++] = 480u; ch_a1[p++] = 270u; ch_a1[p++] = 1u; ch_a1[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA01317";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                = &cfg;
        ctx.shared_state          = shm;
        ctx.on_frame_after        = cb_probe_split_after;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_want_skip_orig = 1u;
        g_split_cb_hits        = 0u;
        g_split_fail_our_rc    = 0;
        memset(&desc, 0, sizeof(desc));
        desc.words      = ch_a0;
        desc.word_count = 64u;
        for (i = 0u; i < 4u; ++i) {
            g_split_rec_calls = 0u;
            g_split_rec_seg_n = 0u;
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_split_cb_hits == 2u);
        assert(g_split_rec_calls == 4u && g_split_rec_seg_n == 4u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL) {
                saw_rej = 1;
            }
        }
        assert(saw_rej == 0);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (2a) Real PKT3_PRED_EXEC (0x23) covering dispatch MUST refuse split and log sr=0x2 ch=0 seg=0/6 */
    {
        int saw_sr2 = 0;

        p = 0u;
        dcb_p23[p++] = pm4_hdr3(0x76u, 4u); dcb_p23[p++] = 0x020Cu;
        dcb_p23[p++] = 0x00881234u;         dcb_p23[p++] = 0x0001u;
        dcb_p23[p++] = pm4_hdr3(0x76u, 4u); dcb_p23[p++] = 0x0240u;
        dcb_p23[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_p23[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_p23[p++] = pm4_hdr3(0x23u, 2u); /* PKT3_PRED_EXEC covering next 8 dwords */
        dcb_p23[p++] = 8u;
        dcb_p23[p++] = 0xC0031500u;
        dcb_p23[p++] = 480u; dcb_p23[p++] = 270u; dcb_p23[p++] = 1u; dcb_p23[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA01317";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                = &cfg;
        ctx.shared_state          = shm;
        ctx.on_frame_after        = cb_probe_split_after;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        desc.words      = dcb_p23;
        desc.word_count = 64u;
        for (i = 0u; i < 4u; ++i) {
            g_split_rec_calls = 0u;
            g_split_rec_seg_n = 0u;
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 0);
        assert(g_split_cb_hits == 0u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL &&
                strstr(logs[li], "sp=0") != NULL &&
                strstr(logs[li], "sr=0x2 ch=0 seg=0/6") != NULL) {
                saw_sr2 = 1;
            }
        }
        assert(saw_sr2 == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (2b) Real PKT3_PRED_EXEC (0x23) covering IB1 CHAIN MUST refuse split and log sr=0x4 ch=1 seg=0/6 */
    {
        const uint64_t c1_va = (uint64_t)(uintptr_t)dcb_p23_ch1;
        int            saw_sr4 = 0;

        p = 0u;
        dcb_p23_ch0[p++] = pm4_hdr3(0x23u, 2u); /* PKT3_PRED_EXEC covering CHAIN */
        dcb_p23_ch0[p++] = 8u;
        dcb_p23_ch0[p++] = pm4_hdr3(0x3Fu, 4u);
        dcb_p23_ch0[p++] = (uint32_t)(c1_va & 0xFFFFFFFFull);
        dcb_p23_ch0[p++] = (uint32_t)((c1_va >> 32) & 0xFFFFu);
        dcb_p23_ch0[p++] = (1u << 20) | 64u;

        p = 0u;
        dcb_p23_ch1[p++] = pm4_hdr3(0x76u, 4u); dcb_p23_ch1[p++] = 0x020Cu;
        dcb_p23_ch1[p++] = 0x00881234u;         dcb_p23_ch1[p++] = 0x0001u;
        dcb_p23_ch1[p++] = pm4_hdr3(0x76u, 4u); dcb_p23_ch1[p++] = 0x0240u;
        dcb_p23_ch1[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_p23_ch1[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_p23_ch1[p++] = 0xC0031500u;
        dcb_p23_ch1[p++] = 480u; dcb_p23_ch1[p++] = 270u; dcb_p23_ch1[p++] = 1u; dcb_p23_ch1[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA01317";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                = &cfg;
        ctx.shared_state          = shm;
        ctx.on_frame_after        = cb_probe_split_after;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        desc.words      = dcb_p23_ch0;
        desc.word_count = 64u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 0);
        assert(g_split_cb_hits == 0u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL &&
                strstr(logs[li], "sp=0") != NULL &&
                strstr(logs[li], "sr=0x4 ch=1 seg=0/6") != NULL) {
                saw_sr4 = 1;
            }
        }
        assert(saw_sr4 == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (2c) Exact end boundary: PKT3_PRED_EXEC (0x23) with exec_dw=2 followed by 2 NOPs then dispatch MUST split */
    {
        p = 0u;
        dcb_p23_end[p++] = pm4_hdr3(0x76u, 4u); dcb_p23_end[p++] = 0x020Cu;
        dcb_p23_end[p++] = 0x00881234u;         dcb_p23_end[p++] = 0x0001u;
        dcb_p23_end[p++] = pm4_hdr3(0x76u, 4u); dcb_p23_end[p++] = 0x0240u;
        dcb_p23_end[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_p23_end[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_p23_end[p++] = pm4_hdr3(0x23u, 2u); /* size=2, exec_dw=2 -> cond_end = p_hdr + 4 */
        dcb_p23_end[p++] = 2u;
        dcb_p23_end[p++] = 0x80000000u;         /* NOP 1 inside PRED_EXEC */
        dcb_p23_end[p++] = 0x80000000u;         /* NOP 2 inside PRED_EXEC */
        dcb_p23_end[p++] = 0xC0031500u;         /* At exact cond_end -> NOT conditional */
        dcb_p23_end[p++] = 480u; dcb_p23_end[p++] = 270u; dcb_p23_end[p++] = 1u; dcb_p23_end[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA01317";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                = &cfg;
        ctx.shared_state          = shm;
        ctx.on_frame_after        = cb_probe_split_after;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        desc.words      = dcb_p23_end;
        desc.word_count = 64u;
        for (i = 0u; i < 4u; ++i) {
            g_split_rec_calls = 0u;
            g_split_rec_seg_n = 0u;
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_split_cb_hits == 2u);
        assert(g_split_rec_calls == 3u && g_split_rec_seg_n == 3u);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (3) S16 est_segs==7 > 6u MUST NOT false-arm splice_lock and logs sp=1 sr=0x0 ch=4 seg=7/6,
     *     while D_par multi-DCB splits the exact same 5-chunk IB1 chain atomically in 1 call! */
    {
        int saw_seg_cap = 0;

        for (k = 0u; k < 4u; ++k) {
            const uint64_t next_va = (uint64_t)(uintptr_t)chain5[k + 1u];
            p = 0u;
            chain5[k][p++] = 0x80000000u; /* Non-empty chunk prefix (2 dw) */
            chain5[k][p++] = 0x80000000u;
            chain5[k][p++] = pm4_hdr3(0x3Fu, 4u);
            chain5[k][p++] = (uint32_t)(next_va & 0xFFFFFFFFull);
            chain5[k][p++] = (uint32_t)((next_va >> 32) & 0xFFFFu);
            chain5[k][p++] = (1u << 20) | 64u;
        }
        p = 0u;
        chain5[4][p++] = pm4_hdr3(0x76u, 4u); chain5[4][p++] = 0x020Cu;
        chain5[4][p++] = 0x00881234u;         chain5[4][p++] = 0x0001u;
        chain5[4][p++] = pm4_hdr3(0x76u, 4u); chain5[4][p++] = 0x0240u;
        chain5[4][p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        chain5[4][p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        chain5[4][p++] = 0xC0031500u;
        chain5[4][p++] = 480u; chain5[4][p++] = 270u; chain5[4][p++] = 1u; chain5[4][p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id              = "PPSA01317";
        ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                = &cfg;
        ctx.shared_state          = shm;
        ctx.on_frame_after        = cb_probe_split_after;
        ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        desc.words      = chain5[0];
        desc.word_count = 64u;
        for (i = 0u; i < 4u; ++i) {
            g_split_rec_calls = 0u;
            g_split_rec_seg_n = 0u;
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 0);
        assert(opti_adapter_is_trampoline_active() == 0);
        assert(g_split_cb_hits == 0u);
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL &&
                strstr(logs[li], "sp=1") != NULL &&
                strstr(logs[li], "sr=0x0 ch=4 seg=7/6") != NULL) {
                saw_seg_cap = 1;
            }
        }
        assert(saw_seg_cap == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();

        /* Same 5-chunk IB1 chain via D_par SubmitMultiDcbs MUST arm & split atomically (7 segs in 1 call) */
        {
            uint64_t ptrs[1]  = { (uint64_t)(uintptr_t)chain5[0] };
            uint32_t sizes[1] = { 64u };

            opti_ipc_init(shm);
            opti_adapter_reset_registry();
            opti_adapter_register_builtins();
            opti_probe_reset_live_capture();
            multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
            memset(&ctx, 0, sizeof(ctx));
            ctx.title_id                    = "PPSA01317";
            ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
            ctx.config                      = &cfg;
            ctx.shared_state                = shm;
            ctx.on_frame_after              = cb_probe_split_after;
            ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
            assert(opti_adapter_install_active(&ctx) == 0);

            g_split_cb_hits = 0u;
            for (i = 0u; i < 4u; ++i) {
                g_split_rec_calls = 0u;
                g_split_rec_seg_n = 0u;
                assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                         (uint64_t)(uintptr_t)sizes,
                                                         1u, 0u, 0u, 0u) == 0);
            }
            assert(opti_probe_is_splice_armed() == 1);
            assert(g_split_cb_hits == 2u);
            assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 7u);
            opti_adapter_uninstall_active(&ctx);
            opti_probe_reset_live_capture();
        }
    }

    /* (4) Multi-DCB batch (D_par, cnt=2) with valid clusters in both di=0 and di=1:
     *     di=0 splits once per submit and di=1 MUST NOT emit spurious splice_rej! */
    {
        uint64_t ptrs[2];
        uint32_t sizes[2];
        int      saw_rej = 0;

        p = 0u;
        dcb_sib0[p++] = pm4_hdr3(0x76u, 4u); dcb_sib0[p++] = 0x020Cu;
        dcb_sib0[p++] = 0x00881234u;         dcb_sib0[p++] = 0x0001u;
        dcb_sib0[p++] = pm4_hdr3(0x76u, 4u); dcb_sib0[p++] = 0x0240u;
        dcb_sib0[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
        dcb_sib0[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
        dcb_sib0[p++] = 0xC0031500u;
        dcb_sib0[p++] = 480u; dcb_sib0[p++] = 270u; dcb_sib0[p++] = 1u; dcb_sib0[p++] = 1u;
        memcpy(dcb_sib1, dcb_sib0, sizeof(dcb_sib0));

        ptrs[0] = (uint64_t)(uintptr_t)dcb_sib0; sizes[0] = 64u;
        ptrs[1] = (uint64_t)(uintptr_t)dcb_sib1; sizes[1] = 64u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA01317";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_probe_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        for (i = 0u; i < 3u; ++i) {
            g_split_rec_calls = 0u;
            g_split_rec_seg_n = 0u;
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     2u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_split_cb_hits == 2u); /* Submit 2 arms+splits di=0 once; Submit 3 fast-path splits di=0 once */
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 4u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 32u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL) {
                saw_rej = 1;
            }
        }
        assert(saw_rej == 0);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    free(shm);
    printf("[PASS] test_draw_index_indirect_0x25_pred_exec_0x23_and_s16_seg_cap_no_false_arm\n");
}

static OPTI_TEST_NOINLINE void test_sub4k_exact_grid_fsr3_cluster_beats_render_res_pass(void) {
    static uint32_t tbl_wukong[64];
    static uint32_t dcb_wukong[64];
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(OptiSharedState));
    OptiAdapterContext ctx;
    OptiConfig cfg;
    OptiAutoDiag diag;
    OptiProbeAgcSubmitDesc desc;
    uint64_t dcb_got = (uint64_t)(uintptr_t)fake_orig_submit_dcb;
    uint64_t tbl_va;
    uint32_t i;

    assert(shm != NULL);
    opti_ipc_init(shm);
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Live Wukong UE5.0 FSR3 buffers: 2308x1300(0x24) -> 2564x1444(0x47) on 4K swapchain */
    memset(tbl_wukong, 0, sizeof(tbl_wukong));
    make_gfx10_tsharp_sw(&tbl_wukong[0u / 4u],  UINT64_C(0x30529a0000), 2308u, 1300u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_wukong[32u / 4u], UINT64_C(0x3051840000), 2308u, 1300u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_wukong[64u / 4u], UINT64_C(0x30557c0000), 2308u, 1300u, 0x17u, 27u);
    make_gfx10_tsharp_sw(&tbl_wukong[96u / 4u], UINT64_C(0x3152860000), 2564u, 1444u, 0x47u, 27u);
    tbl_va = (uint64_t)(uintptr_t)tbl_wukong;

    for (i = 0u; i < 64u; ++i) {
        dcb_wukong[i] = 0xFFFF1000u;
    }
    /* First dispatch: true 8x8 output-grid FSR3 pass (321x181 -> 2568x1448 covers 2564x1444) */
    dcb_wukong[0]  = pm4_hdr3(0x76u, 4u);
    dcb_wukong[1]  = 0x0240u;
    dcb_wukong[2]  = (uint32_t)(tbl_va & 0xFFFFFFFFull);
    dcb_wukong[3]  = (uint32_t)(tbl_va >> 32);
    dcb_wukong[4]  = 0xC0031502u;
    dcb_wukong[5]  = 321u;
    dcb_wukong[6]  = 181u;
    dcb_wukong[7]  = 1u;
    dcb_wukong[8]  = 1u;
    /* Later dispatch: 16x16 render-res pass (145x82 -> 2320x1312 matches 2308x1300, NOT 2564x1444!) */
    dcb_wukong[10] = 0xC0031502u;
    dcb_wukong[11] = 145u;
    dcb_wukong[12] = 82u;
    dcb_wukong[13] = 1u;
    dcb_wukong[14] = 1u;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA23226";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_before       = cb_probe_splice_before;
    ctx.on_frame_after        = cb_probe_splice_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&dcb_got;
    ctx.shared_state          = shm;

    assert(opti_adapter_install_active(&ctx) == 0);
    g_probe_splice_after_calls = 0u;
    memset(&g_probe_splice_last_in, 0, sizeof(g_probe_splice_last_in));
    desc.words = dcb_wukong; desc.word_count = 64u; desc._pad = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls >= 2u);
    assert(g_probe_splice_last_in.render_width == 2308u && g_probe_splice_last_in.render_height == 1300u);
    assert(g_probe_splice_last_in.output_width == 2564u && g_probe_splice_last_in.output_height == 1444u);

    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(strstr(diag.matched_roles_summary, "color=2308x1300(0x24)") != NULL);
    assert(strstr(diag.matched_roles_summary, "output=2564x1444(0x47)") != NULL);

    opti_adapter_uninstall_active(&ctx);
    assert(opti_probe_is_splice_armed() == 0);

    /* Round-trip re-attach WITHOUT resetting live capture (mirrors live FSR4 -> OFF/pssr_got -> FSR4):
     * opti_probe_uninstall MUST have unlocked splice_lock so re-installing dcb_probe cleanly re-arms
     * the O(1) per-frame fast splice path instead of getting stuck with splice_armed == 0! */
    assert(opti_adapter_install_active(&ctx) == 0);
    g_probe_splice_after_calls = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(call_submit_dcb_desc(dcb_got, &desc) == 0x42);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_probe_splice_after_calls >= 2u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_sub4k_exact_grid_fsr3_cluster_beats_render_res_pass\n");
}

static uint32_t g_deep_rec_calls = 0u;
static uint32_t g_deep_rec_seg_n = 0u;
static uint32_t g_deep_rec_chunk_cnts[8];
static uint64_t g_deep_rec_vas[256];
static uint32_t g_deep_rec_wcs[256];
static uint32_t g_pbz_last_out_type = 0u;
static uint64_t g_pbz_last_out_base = 0u;

static int cb_pbz_split_after(void *user, OptiFrameInputs *in) {
    (void)user;
    if (!in || in->dcb_split_mode != 1u || !in->dcb_cs_sh_regs || !in->dcb_cs_sh_valid) {
        return 0;
    }
    g_split_cb_hits++;
    assert(opti_tsharp_img_type(in->color.words) == 9u);
    g_pbz_last_out_type = (in->output.words[3] >> 28) & 15u;
    g_pbz_last_out_base = (((uint64_t)(in->output.words[1] & 0xFFu) << 32) |
                           (uint64_t)in->output.words[0]) << 8;
    in->dcb_split_ib_va     = (uint64_t)(uintptr_t)g_split_fake_our_ib;
    in->dcb_split_ib_words  = 16u;
    in->dcb_split_skip_orig = g_split_want_skip_orig;
    return 1;
}

static int64_t fake_rec_deep_multi_par(uint64_t a0, uint64_t a1, uint64_t a2,
                                       uint64_t a3, uint64_t a4, uint64_t a5) {
    const uint64_t *ptrs  = (const uint64_t *)(uintptr_t)a0;
    const uint32_t *sizes = (const uint32_t *)(uintptr_t)a1;
    uint32_t        cnt   = (uint32_t)a2;
    uint32_t        k;
    (void)a3; (void)a4; (void)a5;
    if (g_deep_rec_calls < 8u) {
        g_deep_rec_chunk_cnts[g_deep_rec_calls] = cnt;
    }
    g_deep_rec_calls++;
    for (k = 0u; k < cnt; ++k) {
        if (g_deep_rec_seg_n < 256u) {
            g_deep_rec_vas[g_deep_rec_seg_n] = ptrs[k];
            g_deep_rec_wcs[g_deep_rec_seg_n] = sizes[k];
        }
        g_deep_rec_seg_n++;
    }
    return 0;
}

static void make_gfx10_tsharp_array(uint32_t out[8],
                                    uint64_t gpu_base_256b,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t fmt,
                                    uint32_t slices) {
    make_gfx10_tsharp_sw(out, gpu_base_256b, width, height, fmt, 27u);
    out[3] = (out[3] & 0x0FFFFFFFu) | (13u << 28); /* SQ_RSRC_IMG_2D_ARRAY */
    out[4] = (out[4] & ~0x1FFFu) | ((slices > 0u ? (slices - 1u) : 0u) & 0x1FFFu);
}

static OPTI_TEST_NOINLINE void test_pbz_deep_ib1_chain_split_and_2d_array_anti_clobber(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t chain150[150][64];
    static uint32_t chain150_tail_orig[64];
    static uint32_t tbl_2d[1024];
    static uint32_t tbl_arr[1024];
    static uint32_t tbl_samebase[1024];
    static uint32_t dcb_cross[128];
    static uint32_t dcb_same[64];
    static uint32_t dcb_arr_only[64];
    static uint32_t root_evict[1024];
    static uint32_t sub_arr1[256];
    static uint32_t sub_arr2[256];
    static uint32_t sub_arr3[256];
    static uint32_t sub_out2d[256];
    static uint32_t dcb_evict[64];
    static char     logs[64][OPTI_LOG_LINE_LEN];
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    OptiAdapterContext ctx;
    OptiConfig cfg;
    uint64_t multi_got;
    uint64_t t2d_va;
    uint64_t tarr_va;
    uint32_t i;
    uint32_t k;
    uint32_t p;
    size_t   nlog;
    size_t   li;

    assert(shm != NULL);
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* PBZ Base 400x225 TSR buffers: 2720x1532(0x24) -> 3200x1800(0x24) */
    memset(tbl_2d, 0, sizeof(tbl_2d));
    make_gfx10_tsharp_sw(&tbl_2d[0u / 4u],  UINT64_C(0x1176720000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_2d[32u / 4u], UINT64_C(0x1172080000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_2d[64u / 4u], UINT64_C(0x117e540000), 2720u, 1532u, 0x1du, 27u);
    make_gfx10_tsharp_sw(&tbl_2d[96u / 4u], UINT64_C(0x14c1e00000), 3200u, 1800u, 0x24u, 27u);
    t2d_va = (uint64_t)(uintptr_t)tbl_2d;

    memset(tbl_arr, 0, sizeof(tbl_arr));
    make_gfx10_tsharp_sw(&tbl_arr[0u / 4u],    UINT64_C(0x1176720000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_arr[32u / 4u],   UINT64_C(0x1172080000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_arr[64u / 4u],   UINT64_C(0x117e540000), 2720u, 1532u, 0x1du, 27u);
    make_gfx10_tsharp_array(&tbl_arr[96u / 4u], UINT64_C(0x14d1e00000), 3200u, 1800u, 0x24u, 3u);
    tarr_va = (uint64_t)(uintptr_t)tbl_arr;

    /* (1) 150-chunk IB1 CHAIN (149 hops > old 64 cap & > 128 submit chunk) via D_par:
     *     MUST arm, submit 152 segs across 2 FIFO chunks (128 + 24), and leave game DCBs untouched! */
    for (k = 0u; k < 150u; ++k) {
        for (i = 0u; i < 64u; ++i) {
            chain150[k][i] = 0xFFFF1000u;
        }
    }
    for (k = 0u; k < 149u; ++k) {
        const uint64_t next_va = (uint64_t)(uintptr_t)chain150[k + 1u];
        p = 0u;
        chain150[k][p++] = 0x80000000u;
        chain150[k][p++] = 0x80000000u;
        chain150[k][p++] = pm4_hdr3(0x3Fu, 4u);
        chain150[k][p++] = (uint32_t)(next_va & 0xFFFFFFFFull);
        chain150[k][p++] = (uint32_t)((next_va >> 32) & 0xFFFFu);
        chain150[k][p++] = (1u << 20) | 64u;
    }
    p = 0u;
    chain150[149][p++] = pm4_hdr3(0x76u, 4u); chain150[149][p++] = 0x020Cu;
    chain150[149][p++] = 0x00881234u;         chain150[149][p++] = 0x0001u;
    chain150[149][p++] = pm4_hdr3(0x76u, 4u); chain150[149][p++] = 0x0240u;
    chain150[149][p++] = (uint32_t)(t2d_va & 0xFFFFFFFFull);
    chain150[149][p++] = (uint32_t)((t2d_va >> 32) & 0xFFFFu);
    chain150[149][p++] = 0xC0031500u;
    chain150[149][p++] = 400u; chain150[149][p++] = 225u; chain150[149][p++] = 1u; chain150[149][p++] = 1u;
    memcpy(chain150_tail_orig, chain150[149], sizeof(chain150_tail_orig));

    {
        uint64_t ptrs[1]  = { (uint64_t)(uintptr_t)chain150[0] };
        uint32_t sizes[1] = { 64u };
        int      saw_rej  = 0;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34579";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_pbz_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_want_skip_orig = 1u;
        g_split_cb_hits        = 0u;
        for (i = 0u; i < 4u; ++i) {
            g_deep_rec_calls = 0u;
            g_deep_rec_seg_n = 0u;
            memset(g_deep_rec_chunk_cnts, 0, sizeof(g_deep_rec_chunk_cnts));
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     1u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_split_cb_hits == 2u);
        assert(g_deep_rec_calls == 2u);
        assert(g_deep_rec_chunk_cnts[0] == 128u);
        assert(g_deep_rec_chunk_cnts[1] == 24u);
        assert(g_deep_rec_seg_n == 152u);
        assert(g_deep_rec_vas[0] == (uint64_t)(uintptr_t)chain150[0] && g_deep_rec_wcs[0] == 2u);
        assert(g_deep_rec_vas[148] == (uint64_t)(uintptr_t)chain150[148] && g_deep_rec_wcs[148] == 2u);
        assert(g_deep_rec_vas[149] == (uint64_t)(uintptr_t)chain150[149] && g_deep_rec_wcs[149] == 8u);
        assert(g_deep_rec_vas[150] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_deep_rec_wcs[150] == 16u);
        assert(g_deep_rec_vas[151] == (uint64_t)(uintptr_t)&chain150[149][13] && g_deep_rec_wcs[151] == 51u);
        assert(memcmp(chain150[149], chain150_tail_orig, sizeof(chain150_tail_orig)) == 0);
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL) {
                saw_rej = 1;
            }
        }
        assert(saw_rej == 0);

        /* (2) 70-chunk IB1 CHAIN (starting at chunk 80 -> 69 hops > old 64 cap, 72 segs <= 128):
         *     MUST submit in ONE single atomic SubmitMultiDcbs call! */
        ptrs[0] = (uint64_t)(uintptr_t)chain150[80];
        g_deep_rec_calls = 0u;
        g_deep_rec_seg_n = 0u;
        memset(g_deep_rec_chunk_cnts, 0, sizeof(g_deep_rec_chunk_cnts));
        assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                 (uint64_t)(uintptr_t)sizes,
                                                 1u, 0u, 0u, 0u) == 0);
        assert(g_deep_rec_calls == 1u);
        assert(g_deep_rec_chunk_cnts[0] == 72u);
        assert(g_deep_rec_seg_n == 72u);

        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (3) Cross-dispatch anti-clobber: earlier 400x225 t=9/9 SceneColorOutput followed by
     *     later 400x225 t=9/13 z=3 HistoryOutput.ColorArray MUST preserve t=9/9 and arm! */
    for (i = 0u; i < 128u; ++i) {
        dcb_cross[i] = 0xFFFF1000u;
    }
    p = 0u;
    dcb_cross[p++] = pm4_hdr3(0x76u, 4u); dcb_cross[p++] = 0x020Cu;
    dcb_cross[p++] = 0x00881234u;         dcb_cross[p++] = 0x0001u;
    dcb_cross[p++] = pm4_hdr3(0x76u, 4u); dcb_cross[p++] = 0x0240u;
    dcb_cross[p++] = (uint32_t)(t2d_va & 0xFFFFFFFFull);
    dcb_cross[p++] = (uint32_t)((t2d_va >> 32) & 0xFFFFu);
    dcb_cross[p++] = 0xC0031500u;
    dcb_cross[p++] = 400u; dcb_cross[p++] = 225u; dcb_cross[p++] = 1u; dcb_cross[p++] = 1u;
    dcb_cross[p++] = pm4_hdr3(0x76u, 4u); dcb_cross[p++] = 0x020Cu;
    dcb_cross[p++] = 0x00885678u;         dcb_cross[p++] = 0x0001u;
    dcb_cross[p++] = pm4_hdr3(0x76u, 4u); dcb_cross[p++] = 0x0240u;
    dcb_cross[p++] = (uint32_t)(tarr_va & 0xFFFFFFFFull);
    dcb_cross[p++] = (uint32_t)((tarr_va >> 32) & 0xFFFFu);
    dcb_cross[p++] = 0xC0031500u;
    dcb_cross[p++] = 400u; dcb_cross[p++] = 225u; dcb_cross[p++] = 1u; dcb_cross[p++] = 1u;

    {
        uint64_t ptrs[1]  = { (uint64_t)(uintptr_t)dcb_cross };
        uint32_t sizes[1] = { 128u };

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34579";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_pbz_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits     = 0u;
        g_pbz_last_out_type = 0u;
        g_pbz_last_out_base = 0u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     1u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_split_cb_hits == 2u);
        assert(g_pbz_last_out_type == 9u);
        assert(g_pbz_last_out_base == UINT64_C(0x14c1e00000));
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (4a) Same-base dedup upgrade: t=13 z=3 at 0x14c1e00000 FIRST, t=9 z=1 at SAME base SECOND */
    memset(tbl_samebase, 0, sizeof(tbl_samebase));
    make_gfx10_tsharp_sw(&tbl_samebase[0u / 4u],    UINT64_C(0x1176720000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_samebase[32u / 4u],   UINT64_C(0x1172080000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_samebase[64u / 4u],   UINT64_C(0x117e540000), 2720u, 1532u, 0x1du, 27u);
    make_gfx10_tsharp_array(&tbl_samebase[96u / 4u], UINT64_C(0x14c1e00000), 3200u, 1800u, 0x24u, 3u);
    make_gfx10_tsharp_sw(&tbl_samebase[128u / 4u],  UINT64_C(0x14c1e00000), 3200u, 1800u, 0x24u, 27u);
    for (i = 0u; i < 64u; ++i) {
        dcb_same[i] = 0xFFFF1000u;
    }
    {
        const uint64_t tsame_va = (uint64_t)(uintptr_t)tbl_samebase;
        uint64_t       ptrs[1]  = { (uint64_t)(uintptr_t)dcb_same };
        uint32_t       sizes[1] = { 64u };
        p = 0u;
        dcb_same[p++] = pm4_hdr3(0x76u, 4u); dcb_same[p++] = 0x020Cu;
        dcb_same[p++] = 0x00881234u;         dcb_same[p++] = 0x0001u;
        dcb_same[p++] = pm4_hdr3(0x76u, 4u); dcb_same[p++] = 0x0240u;
        dcb_same[p++] = (uint32_t)(tsame_va & 0xFFFFFFFFull);
        dcb_same[p++] = (uint32_t)((tsame_va >> 32) & 0xFFFFu);
        dcb_same[p++] = 0xC0031500u;
        dcb_same[p++] = 400u; dcb_same[p++] = 225u; dcb_same[p++] = 1u; dcb_same[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34579";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_pbz_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits     = 0u;
        g_pbz_last_out_type = 0u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     1u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_pbz_last_out_type == 9u);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (4b) disp_cands[96] eviction: 3 core roles + 93 t=13 HDR candidates fill all 96 slots;
     *      late-bound t=9 3200x1800 SceneColorOutput MUST evict a t=13 slot and arm! */
    memset(root_evict, 0, sizeof(root_evict));
    memset(sub_arr1, 0, sizeof(sub_arr1));
    memset(sub_arr2, 0, sizeof(sub_arr2));
    memset(sub_arr3, 0, sizeof(sub_arr3));
    memset(sub_out2d, 0, sizeof(sub_out2d));
    make_gfx10_tsharp_sw(&sub_arr1[0u / 4u],  UINT64_C(0x1176720000), 2720u, 1532u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&sub_arr1[32u / 4u], UINT64_C(0x1172080000), 2720u, 1532u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&sub_arr1[64u / 4u], UINT64_C(0x117e540000), 2720u, 1532u, 0x1du, 27u);
    for (k = 0u; k < 29u; ++k) {
        make_gfx10_tsharp_array(&sub_arr1[(96u + k * 32u) / 4u],
                                UINT64_C(0x1500000000) + (uint64_t)k * 0x100000ull,
                                1920u, 1080u, 0x24u, 3u);
    }
    for (k = 0u; k < 32u; ++k) {
        make_gfx10_tsharp_array(&sub_arr2[(k * 32u) / 4u],
                                UINT64_C(0x1600000000) + (uint64_t)k * 0x100000ull,
                                1920u, 1080u, 0x24u, 3u);
        make_gfx10_tsharp_array(&sub_arr3[(k * 32u) / 4u],
                                UINT64_C(0x1700000000) + (uint64_t)k * 0x100000ull,
                                1920u, 1080u, 0x24u, 3u);
    }
    make_gfx10_tsharp_sw(&sub_out2d[0u / 4u], UINT64_C(0x14c1e00000), 3200u, 1800u, 0x24u, 27u);
    {
        uint64_t p1 = (uint64_t)(uintptr_t)sub_arr1;
        uint64_t p2 = (uint64_t)(uintptr_t)sub_arr2;
        uint64_t p3 = (uint64_t)(uintptr_t)sub_arr3;
        uint64_t p4 = (uint64_t)(uintptr_t)sub_out2d;
        uint64_t rva = (uint64_t)(uintptr_t)root_evict;
        uint64_t ptrs[1]  = { (uint64_t)(uintptr_t)dcb_evict };
        uint32_t sizes[1] = { 64u };
        memcpy(&root_evict[0],  &p1, sizeof(p1));
        memcpy(&root_evict[4],  &p2, sizeof(p2));
        memcpy(&root_evict[8],  &p3, sizeof(p3));
        memcpy(&root_evict[12], &p4, sizeof(p4));
        for (i = 0u; i < 64u; ++i) {
            dcb_evict[i] = 0xFFFF1000u;
        }
        p = 0u;
        dcb_evict[p++] = pm4_hdr3(0x76u, 4u); dcb_evict[p++] = 0x020Cu;
        dcb_evict[p++] = 0x00881234u;         dcb_evict[p++] = 0x0001u;
        dcb_evict[p++] = pm4_hdr3(0x76u, 4u); dcb_evict[p++] = 0x0240u;
        dcb_evict[p++] = (uint32_t)(rva & 0xFFFFFFFFull);
        dcb_evict[p++] = (uint32_t)((rva >> 32) & 0xFFFFu);
        dcb_evict[p++] = 0xC0031500u;
        dcb_evict[p++] = 400u; dcb_evict[p++] = 225u; dcb_evict[p++] = 1u; dcb_evict[p++] = 1u;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34579";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_pbz_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits     = 0u;
        g_pbz_last_out_type = 0u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     1u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        assert(g_pbz_last_out_type == 9u);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* (5) Fail-closed safety: t=9/13-only dispatch MUST still refuse splice and log splice_rej! */
    for (i = 0u; i < 64u; ++i) {
        dcb_arr_only[i] = 0xFFFF1000u;
    }
    p = 0u;
    dcb_arr_only[p++] = pm4_hdr3(0x76u, 4u); dcb_arr_only[p++] = 0x020Cu;
    dcb_arr_only[p++] = 0x00881234u;         dcb_arr_only[p++] = 0x0001u;
    dcb_arr_only[p++] = pm4_hdr3(0x76u, 4u); dcb_arr_only[p++] = 0x0240u;
    dcb_arr_only[p++] = (uint32_t)(tarr_va & 0xFFFFFFFFull);
    dcb_arr_only[p++] = (uint32_t)((tarr_va >> 32) & 0xFFFFu);
    dcb_arr_only[p++] = 0xC0031500u;
    dcb_arr_only[p++] = 400u; dcb_arr_only[p++] = 225u; dcb_arr_only[p++] = 1u; dcb_arr_only[p++] = 1u;

    {
        uint64_t ptrs[1]  = { (uint64_t)(uintptr_t)dcb_arr_only };
        uint32_t sizes[1] = { 64u };
        int      saw_arr_rej = 0;

        opti_ipc_init(shm);
        opti_adapter_reset_registry();
        opti_adapter_register_builtins();
        opti_probe_reset_live_capture();
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        memset(&ctx, 0, sizeof(ctx));
        ctx.title_id                    = "PPSA34579";
        ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
        ctx.config                      = &cfg;
        ctx.shared_state                = shm;
        ctx.on_frame_after              = cb_pbz_split_after;
        ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
        assert(opti_adapter_install_active(&ctx) == 0);

        g_split_cb_hits = 0u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                     (uint64_t)(uintptr_t)sizes,
                                                     1u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 0);
        assert(g_split_cb_hits == 0u);
        nlog = opti_ipc_log_copy_recent(shm, logs, 64u);
        for (li = 0u; li < nlog; ++li) {
            if (strstr(logs[li], "splice_rej:") != NULL &&
                strstr(logs[li], "sp=1") != NULL &&
                strstr(logs[li], "t=9/13 z=1/3 sr=0x0") != NULL) {
                saw_arr_rej = 1;
            }
        }
        assert(saw_arr_rej == 1);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    /* a831882 report: one input slice, plain 2D output. Never change the game view. */
    make_gfx10_tsharp_array(tbl_arr, UINT64_C(0x1366000000), 1920u, 1080u, 0x24u, 1u);
    make_gfx10_tsharp_sw(tbl_arr + 8, UINT64_C(0x11f5b60000), 1920u, 1080u, 0x16u, 27u);
    make_gfx10_tsharp_sw(tbl_arr + 16, UINT64_C(0x12092e0000), 3840u, 2160u, 0x1du, 27u);
    make_gfx10_tsharp_sw(tbl_arr + 24, UINT64_C(0x11fcc40000), 3840u, 2160u, 0x24u, 27u);
    dcb_arr_only[9] = 480u;
    dcb_arr_only[10] = 270u;
    cfg.upscaler = OPTI_UPSCALER_FSR4_FULL;
    for (k = 0u; k < 3u; ++k) {
        uint64_t ptrs[1] = { (uint64_t)(uintptr_t)dcb_arr_only };
        uint32_t sizes[1] = { 64u };
        tbl_arr[4] = k == 1u ? 1u : (k == 2u ? 1u << 16 : 0u);
        opti_ipc_init(shm);
        multi_got = (uint64_t)(uintptr_t)&fake_rec_deep_multi_par;
        assert(opti_adapter_install_active(&ctx) == 0);
        g_split_cb_hits = 0u;
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                (uint64_t)(uintptr_t)sizes, 1u, 0u, 0u, 0u) == 0);
        }
        assert((g_split_cb_hits > 0u) == (k == 0u));
        assert(opti_tsharp_img_type(tbl_arr) == 13u);
        opti_adapter_uninstall_active(&ctx);
        opti_probe_reset_live_capture();
    }

    free(shm);
    printf("[PASS] test_pbz_deep_ib1_chain_split_and_2d_array_anti_clobber\n");
}

typedef struct TestChainFgAppendCtx {
    uint32_t state;       /* 1 = probe, 2 = active */
    uint64_t target_va;   /* VA inside chunk 2 */
    uint64_t app_ib_va;
    uint32_t app_ib_wc;
    uint32_t calls;
    uint32_t matched_probe;
    uint32_t matched_append;
} TestChainFgAppendCtx;

static int cb_test_chain_fg_append(void     *user,
                                   uint64_t  dcb_va,
                                   uint32_t  dcb_words,
                                   uint64_t *app_va_out,
                                   uint32_t *app_wc_out) {
    TestChainFgAppendCtx *c = (TestChainFgAppendCtx *)user;
    uint64_t              dcb_end;
    if (!c || dcb_va == 0u || dcb_words == 0u) {
        return 0;
    }
    c->calls++;
    dcb_end = dcb_va + (uint64_t)dcb_words * 4ull;
    if (c->target_va >= dcb_va && c->target_va < dcb_end) {
        if (c->state == 1u) {
            c->state = 2u;
            c->matched_probe++;
            return 0;
        }
        if (c->state == 2u && app_va_out && app_wc_out) {
            *app_va_out = c->app_ib_va;
            *app_wc_out = c->app_ib_wc;
            c->matched_append++;
            return 1;
        }
    }
    return 0;
}

static uint32_t g_cd_chain_cb_count        = 0u;
static uint8_t  g_cd_want_coalesce_chains  = 1u;

static int cb_crimson_chain_split_after(void *user, OptiFrameInputs *in) {
    (void)user;
    if (!in || in->dcb_split_mode != 1u || !in->dcb_cs_sh_regs || !in->dcb_cs_sh_valid) {
        return 0;
    }
    g_split_cb_hits++;
    g_cd_chain_cb_count            = in->dcb_split_chain_count;
    in->dcb_split_ib_va            = (uint64_t)(uintptr_t)g_split_fake_our_ib;
    in->dcb_split_ib_words         = 16u;
    in->dcb_split_skip_orig        = 1u;
    in->dcb_split_coalesced        = 1u;
    in->dcb_split_coalesced_chains = g_cd_want_coalesce_chains;
    return 1;
}

static OPTI_TEST_NOINLINE void test_crimson_chained_fg_append_and_s16_chain_coalesce(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t tbl_cd[1024];
    static uint32_t ch0[112];
    static uint32_t ch1[64];
    static uint32_t ch2[64];
    static uint32_t cyc0[32];
    static uint32_t cyc1[32];
    static uint32_t fg_app_ib[32];
    static uint32_t dummy_other[32];
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    OptiAdapterContext ctx;
    OptiConfig cfg;
    OptiProbeAgcSubmitDesc desc;
    TestChainFgAppendCtx fg_ctx;
    volatile uint8_t fg_active = 1u;
    uint64_t s16_got;
    uint64_t multi_got;
    uint64_t tcd_va;
    uint64_t ch1_va;
    uint64_t ch2_va;
    uint32_t i;
    uint32_t p;

    assert(shm != NULL);
    memset(fg_app_ib, 0, sizeof(fg_app_ib));
    for (i = 0u; i < 32u; ++i) {
        fg_app_ib[i]   = 0xFFFF1000u;
        dummy_other[i] = 0xFFFF1000u;
    }

    /* Crimson Desert 3-chunk chained S16 DCB: ch0(112w) -> ch1(64w) -> ch2(64w) */
    memset(tbl_cd, 0, sizeof(tbl_cd));
    make_gfx10_tsharp_sw(&tbl_cd[0u / 4u],  UINT64_C(0x201f3f0000), 2272u, 1280u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_cd[32u / 4u], UINT64_C(0x209de60000), 2272u, 1280u, 0x16u, 27u);
    make_gfx10_tsharp_sw(&tbl_cd[64u / 4u], UINT64_C(0x2070a8c000), 3840u, 2160u, 0x1du, 27u);
    make_gfx10_tsharp_sw(&tbl_cd[96u / 4u], UINT64_C(0x2083340000), 3840u, 2160u, 0x47u, 27u);
    tcd_va = (uint64_t)(uintptr_t)tbl_cd;
    ch1_va = (uint64_t)(uintptr_t)ch1;
    ch2_va = (uint64_t)(uintptr_t)ch2;

    for (i = 0u; i < 112u; ++i) { ch0[i] = 0xFFFF1000u; }
    for (i = 0u; i < 64u; ++i)  { ch1[i] = 0xFFFF1000u; ch2[i] = 0xFFFF1000u; }
    p = 0u;
    ch0[p++] = 0x80000000u;
    ch0[p++] = 0x80000000u;
    ch0[p++] = pm4_hdr3(0x3Fu, 4u);
    ch0[p++] = (uint32_t)(ch1_va & 0xFFFFFFFFull);
    ch0[p++] = (uint32_t)((ch1_va >> 32) & 0xFFFFu);
    ch0[p++] = (1u << 20) | 64u;

    p = 0u;
    ch1[p++] = 0x80000000u;
    ch1[p++] = pm4_hdr3(0x3Fu, 4u);
    ch1[p++] = (uint32_t)(ch2_va & 0xFFFFFFFFull);
    ch1[p++] = (uint32_t)((ch2_va >> 32) & 0xFFFFu);
    ch1[p++] = (1u << 20) | 64u;

    p = 0u;
    ch2[p++] = pm4_hdr3(0x76u, 4u); ch2[p++] = 0x020Cu;
    ch2[p++] = 0x00881234u;         ch2[p++] = 0x0001u;
    ch2[p++] = pm4_hdr3(0x76u, 4u); ch2[p++] = 0x0240u;
    ch2[p++] = (uint32_t)(tcd_va & 0xFFFFFFFFull);
    ch2[p++] = (uint32_t)((tcd_va >> 32) & 0xFFFFu);
    ch2[p++] = 0xC0031500u;
    ch2[p++] = 240u; ch2[p++] = 135u; ch2[p++] = 1u; ch2[p++] = 1u;

    /* (1) Chained S16 single-DCB rt_append with upscaler=OFF (probe 1->2 in chunk 2, then append!) */
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    s16_got   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA25286";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.shared_state                = shm;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&s16_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 1u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&ch2[20];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    desc.words      = ch0;
    desc.word_count = 112u;
    desc._pad       = 0u;

    /* Frame 1 (probe): matches chunk 2 -> state 1 -> 2, submits only original DCB */
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.state == 2u && fg_ctx.matched_probe == 1u && fg_ctx.matched_append == 0u);
    assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);

    /* Frame 2 (active): matches chunk 2 -> appends fg_app_ib right after original DCB */
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)ch0 && g_split_rec_wcs[0] == 112u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u);

    /* Cyclic CHAIN (cyc0 -> cyc1 -> cyc0) MUST terminate safely without hanging */
    for (i = 0u; i < 32u; ++i) { cyc0[i] = 0xFFFF1000u; cyc1[i] = 0xFFFF1000u; }
    {
        const uint64_t c0_va = (uint64_t)(uintptr_t)cyc0;
        const uint64_t c1_va = (uint64_t)(uintptr_t)cyc1;
        cyc0[0] = pm4_hdr3(0x3Fu, 4u);
        cyc0[1] = (uint32_t)(c1_va & 0xFFFFFFFFull);
        cyc0[2] = (uint32_t)((c1_va >> 32) & 0xFFFFu);
        cyc0[3] = (1u << 20) | 32u;
        cyc1[0] = pm4_hdr3(0x3Fu, 4u);
        cyc1[1] = (uint32_t)(c0_va & 0xFFFFFFFFull);
        cyc1[2] = (uint32_t)((c0_va >> 32) & 0xFFFFu);
        cyc1[3] = (1u << 20) | 32u;

        desc.words        = cyc0;
        desc.word_count   = 32u;
        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);
    }

    /* (2) Chained D_par multi-DCB rt_append: entry 1 is ch0->ch1->ch2 -> inserts fg_app_ib after entry 1 */
    {
        uint64_t ptrs[2]  = { (uint64_t)(uintptr_t)dummy_other, (uint64_t)(uintptr_t)ch0 };
        uint32_t sizes[2] = { 32u, 112u };
        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                 (uint64_t)(uintptr_t)sizes,
                                                 2u, 0u, 0u, 0u) == 0);
        assert(fg_ctx.matched_append == 2u);
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 3u);
        assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)dummy_other);
        assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)ch0);
        assert(g_split_rec_vas[2] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[2] == 32u);
    }

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();

    /* (3) Chained depth-0 S16 coalescing: coalesced_chains=1 collapses segs=3 -> segs=1;
     *     coalesced_chains=0 gracefully falls back to segs=3 (ch0_body, ch1_body, coalesced_ch2). */
    cfg.upscaler = (uint32_t)OPTI_UPSCALER_FSR31;
    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA25286";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.shared_state          = shm;
    ctx.on_frame_after        = cb_crimson_chain_split_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    desc.words                = ch0;
    desc.word_count           = 112u;
    g_split_cb_hits           = 0u;
    g_cd_chain_cb_count       = 0u;
    g_cd_want_coalesce_chains = 1u;
    for (i = 0u; i < 4u; ++i) {
        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_cd_chain_cb_count == 2u);
    assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 1u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_split_rec_wcs[0] == 16u);

    /* Fallback when pipeline declines chain coalescing (e.g. >16384w): keeps 3 segs */
    g_cd_want_coalesce_chains = 0u;
    g_split_rec_calls         = 0u;
    g_split_rec_seg_n         = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(g_split_rec_calls == 3u && g_split_rec_seg_n == 3u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)ch0 && g_split_rec_wcs[0] == 2u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)ch1 && g_split_rec_wcs[1] == 1u);
    assert(g_split_rec_vas[2] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_split_rec_wcs[2] == 16u);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_crimson_chained_fg_append_and_s16_chain_coalesce\n");
}

static OPTI_TEST_NOINLINE void test_locked_multi_submit_large_batch_no_layout_c_misparse(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t dcb_disp[16];
    static uint64_t ptrs80[80];
    static uint32_t sizes80[80];
    static uint64_t bogus_q[32];
    static uint32_t bogus_sizes[32];
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    OptiAdapterContext ctx;
    OptiConfig cfg;
    OptiAutoDiag diag;
    uint64_t multi_got;
    uint64_t sub_before;
    uint64_t disp_before;
    uint32_t i;

    assert(shm != NULL);
    for (i = 0u; i < 16u; ++i) {
        dcb_disp[i] = 0xFFFF1000u;
    }
    dcb_disp[0] = 0xC0031500u;
    dcb_disp[1] = 16u;
    dcb_disp[2] = 16u;
    dcb_disp[3] = 1u;
    dcb_disp[4] = 1u;

    for (i = 0u; i < 80u; ++i) {
        ptrs80[i]  = (uint64_t)(uintptr_t)dcb_disp;
        sizes80[i] = 16u;
    }
    memset(bogus_q, 0, sizeof(bogus_q));
    for (i = 0u; i < 32u; ++i) {
        bogus_sizes[i] = 16u;
    }
    /* Crafted a0 array that would falsely match Layout C (C_ptr) if lay_cache didn't block it */
    bogus_q[0] = (uint64_t)(uintptr_t)dcb_disp;
    bogus_q[1] = 16u;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA20397";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.shared_state                = shm;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    /* Submit #1 (n=17): locks lay_cache[0] to D_par */
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs80,
                                             (uint64_t)(uintptr_t)sizes80,
                                             17u, 0u, 0u, 0u) == 0);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == 1u && diag.dcb_dispatches_seen > 0u);
    sub_before  = diag.dcb_submits_seen;
    disp_before = diag.dcb_dispatches_seen;

    /* Submit #2 (n=80 > 64): handled safely on locked D_par (capped walk_cnt=32, no Layout C!) */
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs80,
                                             (uint64_t)(uintptr_t)sizes80,
                                             80u, 0u, 0u, 0u) == 0);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == sub_before + 1u);
    assert(diag.dcb_dispatches_seen > disp_before);
    sub_before  = diag.dcb_submits_seen;
    disp_before = diag.dcb_dispatches_seen;

    /* Submit #3 (n=300 > 256): MUST NOT fall through to Layout C (C_ptr) once D_par is locked */
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)bogus_q,
                                             (uint64_t)(uintptr_t)bogus_sizes,
                                             300u, 0u, 0u, 0u) == 0);
    memset(&diag, 0, sizeof(diag));
    assert(opti_ipc_read_auto_diag(shm, &diag) == 0);
    assert(diag.dcb_submits_seen == sub_before);
    assert(diag.dcb_dispatches_seen == disp_before);

    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_locked_multi_submit_large_batch_no_layout_c_misparse\n");
}

static int cb_test_chain_fg_stop_immediate(void     *user,
                                           uint64_t  dcb_va,
                                           uint32_t  dcb_words,
                                           uint64_t *app_va_out,
                                           uint32_t *app_wc_out) {
    uint32_t *calls = (uint32_t *)user;
    (void)dcb_va;
    (void)dcb_words;
    (void)app_va_out;
    (void)app_wc_out;
    if (calls) {
        (*calls)++;
    }
    return -1;
}

static OPTI_TEST_NOINLINE void test_fg_append_chain_compute_nop_64k_tail_and_stop_signal(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t nop_ch0[112];
    static uint32_t nop_ch1[64];
    static uint32_t big_ch0[16388];
    static uint32_t big_ch1[16388];
    static uint32_t big_ch2[64];
    static uint32_t fg_app_ib[32];
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    OptiAdapterContext ctx;
    OptiConfig cfg;
    OptiProbeAgcSubmitDesc desc;
    TestChainFgAppendCtx fg_ctx;
    volatile uint8_t fg_active = 1u;
    uint64_t s16_got;
    uint64_t multi_got;
    uint64_t va_tmp;
    uint32_t i;

    assert(shm != NULL);
    for (i = 0u; i < 32u; ++i)    { fg_app_ib[i] = 0xFFFF1000u; }
    for (i = 0u; i < 112u; ++i)   { nop_ch0[i]   = 0xFFFF1000u; }
    for (i = 0u; i < 64u; ++i)    { nop_ch1[i]   = 0xFFFF1000u; big_ch2[i] = 0xFFFF1000u; }
    for (i = 0u; i < 16388u; ++i) { big_ch0[i]   = 0x80000000u; big_ch1[i] = 0x80000000u; }

    /* (1) Compute-shader 1-dword NOP 0xFFFF1002u before CHAIN in forward-walk path (>32 trailing NOPs) */
    va_tmp     = (uint64_t)(uintptr_t)nop_ch1;
    nop_ch0[0] = 0xFFFF1002u;
    nop_ch0[1] = 0xFFFF1002u;
    nop_ch0[2] = pm4_hdr3(0x3Fu, 4u);
    nop_ch0[3] = (uint32_t)(va_tmp & 0xFFFFFFFFull);
    nop_ch0[4] = (uint32_t)((va_tmp >> 32) & 0xFFFFu);
    nop_ch0[5] = (1u << 20) | 64u;

    /* (2) Two >=64 KiB (16388w) AGC chunks chained at tail with trailing compute/Type-2 NOPs -> big_ch2 */
    va_tmp         = (uint64_t)(uintptr_t)big_ch1;
    big_ch0[16380] = pm4_hdr3(0x3Fu, 4u);
    big_ch0[16381] = (uint32_t)(va_tmp & 0xFFFFFFFFull);
    big_ch0[16382] = (uint32_t)((va_tmp >> 32) & 0xFFFFu);
    big_ch0[16383] = (1u << 20) | 16388u;
    big_ch0[16384] = 0xFFFF1002u;
    big_ch0[16385] = 0x80000000u;
    big_ch0[16386] = 0xFFFF1000u;
    big_ch0[16387] = 0xFFFF1002u;

    va_tmp         = (uint64_t)(uintptr_t)big_ch2;
    big_ch1[16380] = pm4_hdr3(0x3Fu, 4u) | 2u; /* shader_type=1 variant */
    big_ch1[16381] = (uint32_t)(va_tmp & 0xFFFFFFFFull);
    big_ch1[16382] = (uint32_t)((va_tmp >> 32) & 0xFFFFu);
    big_ch1[16383] = (1u << 20) | 64u;
    big_ch1[16384] = 0xFFFF1002u;
    big_ch1[16385] = 0xFFFF1002u;
    big_ch1[16386] = 0x80000000u;
    big_ch1[16387] = 0x80000000u;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    s16_got   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA25286";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.shared_state                = shm;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&s16_got;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    /* Test 1: 0xFFFF1002u compute NOP in forward walk does not abort before CHAIN */
    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&nop_ch1[12];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    desc.words        = nop_ch0;
    desc.word_count   = 112u;
    desc._pad         = 0u;
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u);

    /* Test 2: >=64 KiB multi-hop tail CHAIN matches chunk 2 in O(1) */
    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&big_ch2[10];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;

    desc.words        = big_ch0;
    desc.word_count   = 16388u;
    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&desc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)big_ch0 && g_split_rec_wcs[0] == 16388u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u);

    /* Test 3: Callback returning -1 immediately halts chain walk & multi-DCB scan */
    {
        uint32_t stop_calls = 0u;
        uint64_t ptrs[2]    = { (uint64_t)(uintptr_t)big_ch0, (uint64_t)(uintptr_t)nop_ch0 };
        uint32_t sizes[2]   = { 16388u, 112u };
        opti_adapter_probe_set_fg_append(cb_test_chain_fg_stop_immediate, &stop_calls, &fg_active);
        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs,
                                                 (uint64_t)(uintptr_t)sizes,
                                                 2u, 0u, 0u, 0u) == 0);
        assert(stop_calls == 1u); /* Stopped on chunk 0 of entry 0: zero chain hops, zero entry 1 scan! */
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 2u);
    }

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_fg_append_chain_compute_nop_64k_tail_and_stop_signal\n");
}

static int64_t fake_rec_submit_dcb_sdir(uint64_t a0, uint64_t a1, uint64_t a2,
                                        uint64_t a3, uint64_t a4, uint64_t a5) {
    (void)a2; (void)a3; (void)a4; (void)a5;
    g_split_rec_calls++;
    if (g_split_rec_seg_n < 32u) {
        g_split_rec_vas[g_split_rec_seg_n] = a0;
        g_split_rec_wcs[g_split_rec_seg_n] = (uint32_t)a1;
        g_split_rec_seg_n++;
    }
    return 0;
}

static int64_t fake_rec_submit_dcb_sqdir(uint64_t a0, uint64_t a1, uint64_t a2,
                                         uint64_t a3, uint64_t a4, uint64_t a5) {
    (void)a0; (void)a3; (void)a4; (void)a5;
    g_split_rec_calls++;
    if (g_split_rec_seg_n < 32u) {
        g_split_rec_vas[g_split_rec_seg_n] = a1;
        g_split_rec_wcs[g_split_rec_seg_n] = (uint32_t)a2;
        g_split_rec_seg_n++;
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_fg_append_single_sdir_byte_size_and_no_s16_misparse(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t        sdir_ch0[256];
    static uint32_t        sdir_ch1[64];
    static uint32_t        fg_app_ib[32];
    OptiSharedState       *shm;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    TestChainFgAppendCtx   fg_ctx;
    volatile uint8_t       fg_active = 1u;
    uint64_t               sdir_got  = 0u;
    uint64_t               sqdir_got = 0u;
    uint64_t               va_tmp;
    uint32_t               i;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);

    /* 64-dword (256-byte) direct PM4 chunk starting with SET_SH_REG (words[0..2] form a
     * plausible-but-unmapped 48-bit address 0x00001204C0027600 + small count 1u, which must
     * NEVER false-match S16!), ending in tail CHAIN to sdir_ch1, followed by zeros past word 64. */
    memset(sdir_ch0, 0, sizeof(sdir_ch0));
    for (i = 0u; i < 64u; ++i) { sdir_ch0[i] = 0x80000000u; sdir_ch1[i] = 0x80000000u; }
    for (i = 0u; i < 32u; ++i) { fg_app_ib[i] = 0x80000000u; }
    sdir_ch0[0] = 0xC0027600u; /* SET_SH_REG (4 words: hdr + reg + 2 values) */
    sdir_ch0[1] = 0x00001204u;
    sdir_ch0[2] = 0x00000001u;
    sdir_ch0[3] = 0x00000002u;
    va_tmp      = (uint64_t)(uintptr_t)sdir_ch1;
    sdir_ch0[60] = pm4_hdr3(0x3Fu, 4u);
    sdir_ch0[61] = (uint32_t)(va_tmp & 0xFFFFFFFFull);
    sdir_ch0[62] = (uint32_t)((va_tmp >> 32) & 0xFFFFu);
    sdir_ch0[63] = (1u << 20) | 64u;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* 1. S_DIR with byte size (256 bytes = 64 dwords) and Upscaler == OFF (uncached lay_cache[1]) */
    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    sdir_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_sdir;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA02572";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.shared_state          = shm;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&sdir_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&sdir_ch1[8];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)sdir_got)((uint64_t)(uintptr_t)sdir_ch0,
                                            64u * 4u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)sdir_ch0 && g_split_rec_wcs[0] == 256u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u * 4u);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);

    /* 2. S_QDIR with queue_id=3 and byte size (256 bytes = 64 dwords) */
    opti_probe_reset_live_capture();
    sqdir_got                 = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_sqdir;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&sqdir_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&sdir_ch1[8];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)sqdir_got)(3u, (uint64_t)(uintptr_t)sdir_ch0,
                                             64u * 4u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)sdir_ch0 && g_split_rec_wcs[0] == 256u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u * 4u);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_fg_append_single_sdir_byte_size_and_no_s16_misparse\n");
}

static uint64_t g_big_fg_vas[128];
static uint32_t g_big_fg_wcs[128];
static uint32_t g_big_fg_n      = 0u;
static uint32_t g_big_fg_calls  = 0u;
static uint64_t g_big_fg_last_q = 0u;

static int64_t fake_rec_submit_multi_big_par(uint64_t a0, uint64_t a1, uint64_t a2,
                                             uint64_t a3, uint64_t a4, uint64_t a5) {
    const uint64_t *ptrs  = (const uint64_t *)(uintptr_t)a0;
    const uint32_t *sizes = (const uint32_t *)(uintptr_t)a1;
    const uint32_t  cnt   = (uint32_t)a2;
    uint32_t        k;
    (void)a3; (void)a4; (void)a5;
    g_big_fg_calls++;
    for (k = 0u; k < cnt && g_big_fg_n < 128u; ++k) {
        g_big_fg_vas[g_big_fg_n] = ptrs[k];
        g_big_fg_wcs[g_big_fg_n] = sizes[k];
        g_big_fg_n++;
    }
    return 0;
}

static int64_t fake_rec_submit_multi_big_eqpar(uint64_t a0, uint64_t a1, uint64_t a2,
                                               uint64_t a3, uint64_t a4, uint64_t a5) {
    const uint64_t *ptrs  = (const uint64_t *)(uintptr_t)a1;
    const uint32_t *sizes = (const uint32_t *)(uintptr_t)a2;
    const uint32_t  cnt   = (uint32_t)a3;
    uint32_t        k;
    (void)a4; (void)a5;
    g_big_fg_calls++;
    g_big_fg_last_q = a0;
    for (k = 0u; k < cnt && g_big_fg_n < 128u; ++k) {
        g_big_fg_vas[g_big_fg_n] = ptrs[k];
        g_big_fg_wcs[g_big_fg_n] = sizes[k];
        g_big_fg_n++;
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_fg_append_large_batch_eqpar_and_s16_pm4_guard(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t      dcb_idle[16];
    static uint32_t      dcb_present[16];
    static uint32_t      fg_app_ib[32];
    static uint64_t      ptrs80[80];
    static uint32_t      sizes80[80];
    static uint32_t      non_pm4_mem[4];
    static uint32_t      sdir_with_ptr[64];
    OptiSharedState     *shm;
    OptiAdapterContext   ctx;
    OptiConfig           cfg;
    TestChainFgAppendCtx fg_ctx;
    volatile uint8_t     fg_active = 1u;
    uint64_t             multi_got = 0u;
    uint64_t             eq_got    = 0u;
    uint64_t             sdir_got  = 0u;
    uint32_t             i;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    assert(shm != NULL);

    for (i = 0u; i < 16u; ++i) {
        dcb_idle[i]    = 0x80000000u;
        dcb_present[i] = 0x80000000u;
    }
    for (i = 0u; i < 32u; ++i) {
        fg_app_ib[i] = 0x80000000u;
    }
    for (i = 0u; i < 80u; ++i) {
        ptrs80[i]  = (uint64_t)(uintptr_t)dcb_idle;
        sizes80[i] = 16u;
    }
    ptrs80[79] = (uint64_t)(uintptr_t)dcb_present;

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* 1. Large D_par batch (cnt=80 > 64) tail match (idx=79) with Upscaler == OFF */
    opti_ipc_init(shm);
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_big_par;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id                    = "PPSA23226";
    ctx.console_model               = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                      = &cfg;
    ctx.shared_state                = shm;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&dcb_present[4];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_big_fg_n     = 0u;
    g_big_fg_calls = 0u;
    assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs80,
                                             (uint64_t)(uintptr_t)sizes80,
                                             80u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_big_fg_calls == 2u && g_big_fg_n == 81u);
    assert(g_big_fg_vas[79] == (uint64_t)(uintptr_t)dcb_present);
    assert(g_big_fg_vas[80] == (uint64_t)(uintptr_t)fg_app_ib && g_big_fg_wcs[80] == 32u);

    /* 2. Large D_par batch (cnt=80 > 64) middle match (idx=40) -> prefix(41) + fg + suffix(39) */
    ptrs80[79] = (uint64_t)(uintptr_t)dcb_idle;
    ptrs80[40] = (uint64_t)(uintptr_t)dcb_present;
    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&dcb_present[4];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;

    g_big_fg_n     = 0u;
    g_big_fg_calls = 0u;
    assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs80,
                                             (uint64_t)(uintptr_t)sizes80,
                                             80u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_big_fg_calls == 3u && g_big_fg_n == 81u);
    assert(g_big_fg_vas[40] == (uint64_t)(uintptr_t)dcb_present);
    assert(g_big_fg_vas[41] == (uint64_t)(uintptr_t)fg_app_ib && g_big_fg_wcs[41] == 32u);
    assert(g_big_fg_vas[80] == (uint64_t)(uintptr_t)dcb_idle);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);

    /* 3. E_QPAR (queue_id=5, ptrs, sizes, cnt=80) middle match with Upscaler == OFF */
    opti_probe_reset_live_capture();
    eq_got                          = (uint64_t)(uintptr_t)&fake_rec_submit_multi_big_eqpar;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&eq_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&dcb_present[4];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_big_fg_n      = 0u;
    g_big_fg_calls  = 0u;
    g_big_fg_last_q = 0u;
    assert(((Submit6Fn)(uintptr_t)eq_got)(5u,
                                          (uint64_t)(uintptr_t)ptrs80,
                                          (uint64_t)(uintptr_t)sizes80,
                                          80u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_big_fg_calls == 3u && g_big_fg_n == 81u && g_big_fg_last_q == 5u);
    assert(g_big_fg_vas[41] == (uint64_t)(uintptr_t)fg_app_ib && g_big_fg_wcs[41] == 32u);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);

    /* 4. S_DIR whose words[0..1] happen to be a readable non-PM4 pointer must NOT false-match S16 */
    opti_probe_reset_live_capture();
    memset(non_pm4_mem, 0, sizeof(non_pm4_mem)); /* Type-0 (0x00000000): invalid PM4 start! */
    for (i = 0u; i < 64u; ++i) {
        sdir_with_ptr[i] = 0x80000000u;
    }
    {
        const uint64_t fake_ptr = (uint64_t)(uintptr_t)non_pm4_mem;
        memcpy(&sdir_with_ptr[0], &fake_ptr, sizeof(fake_ptr));
        sdir_with_ptr[2] = 16u;
    }
    sdir_got                        = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_sdir;
    ctx.agc_submit_multi_dcb_got_va = 0u;
    ctx.agc_submit_dcb_got_va       = (uint64_t)(uintptr_t)&sdir_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&sdir_with_ptr[12];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_split_rec_calls = 0u;
    g_split_rec_seg_n = 0u;
    assert(((Submit6Fn)(uintptr_t)sdir_got)((uint64_t)(uintptr_t)sdir_with_ptr,
                                            64u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_split_rec_calls == 2u && g_split_rec_seg_n == 2u);
    assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[1] == 32u);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    free(shm);
    printf("[PASS] test_fg_append_large_batch_eqpar_and_s16_pm4_guard\n");
}

static uint32_t g_big_fg_pads[128];

static int64_t fake_rec_submit_multi_big_lay_a(uint64_t a0, uint64_t a1, uint64_t a2,
                                               uint64_t a3, uint64_t a4, uint64_t a5) {
    const OptiProbeAgcSubmitDesc *descs = (const OptiProbeAgcSubmitDesc *)(uintptr_t)a0;
    const uint32_t                cnt   = (uint32_t)a1;
    uint32_t                      k;
    (void)a2; (void)a3; (void)a4; (void)a5;
    g_big_fg_calls++;
    for (k = 0u; k < cnt && g_big_fg_n < 128u; ++k) {
        g_big_fg_vas[g_big_fg_n]  = (uint64_t)(uintptr_t)descs[k].words;
        g_big_fg_wcs[g_big_fg_n]  = descs[k].word_count;
        g_big_fg_pads[g_big_fg_n] = descs[k]._pad;
        g_big_fg_n++;
    }
    return 0;
}

static OPTI_TEST_NOINLINE void test_half_res_color_guard_and_concurrent_split_fg_append(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t               tbl_half[64];
    static uint32_t               tbl_real[64];
    static uint32_t               tbl_pool[64];
    static uint32_t               dcb_half[64];
    static uint32_t               dcb_real[64];
    static uint32_t               dcb_pool[64];
    static uint32_t               dcb_idle[16];
    static uint32_t               dcb_present[16];
    static uint32_t               dcb_suffix[16];
    static uint32_t               fg_app_ib[32];
    static OptiProbeAgcSubmitDesc descs80[80];
    OptiAdapterContext            ctx;
    OptiConfig                    cfg;
    OptiProbeAgcSubmitDesc        sdesc;
    TestChainFgAppendCtx          fg_ctx;
    volatile uint8_t              fg_active = 1u;
    uint64_t                      s16_got   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    uint64_t                      multi_got = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    uint64_t                      laya_got  = (uint64_t)(uintptr_t)&fake_rec_submit_multi_big_lay_a;
    uint64_t                      tva;
    uint32_t                      i;
    uint32_t                      p;

    memset(tbl_half, 0, sizeof(tbl_half));
    make_gfx10_tsharp_sw(&tbl_half[0u / 4u],  UINT64_C(0x6100000000), 1600u,  900u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_half[32u / 4u], UINT64_C(0x6110000000), 2560u, 1440u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_half[64u / 4u], UINT64_C(0x6120000000), 2560u, 1440u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_half[96u / 4u], UINT64_C(0x6130000000), 3200u, 1800u, 0x24u, 27u);

    memset(tbl_real, 0, sizeof(tbl_real));
    make_gfx10_tsharp_sw(&tbl_real[0u / 4u],  UINT64_C(0x6200000000), 2560u, 1440u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_real[32u / 4u], UINT64_C(0x6210000000), 2560u, 1440u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_real[64u / 4u], UINT64_C(0x6220000000), 2560u, 1440u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_real[96u / 4u], UINT64_C(0x6230000000), 3200u, 1800u, 0x24u, 27u);

    memset(tbl_pool, 0, sizeof(tbl_pool));
    make_gfx10_tsharp_sw(&tbl_pool[0u / 4u],  UINT64_C(0x6300000000), 1920u, 1080u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_pool[32u / 4u], UINT64_C(0x6310000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_pool[64u / 4u], UINT64_C(0x6320000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_pool[96u / 4u], UINT64_C(0x6330000000), 3840u, 2160u, 0x24u, 27u);

    for (i = 0u; i < 64u; ++i) {
        dcb_half[i] = 0x80000000u;
        dcb_real[i] = 0x80000000u;
        dcb_pool[i] = 0x80000000u;
    }
    for (i = 0u; i < 16u; ++i) {
        dcb_idle[i]            = 0x80000000u;
        dcb_present[i]         = 0x80000000u;
        dcb_suffix[i]          = 0x80000000u;
        g_split_fake_our_ib[i] = 0x80000000u;
    }
    for (i = 0u; i < 32u; ++i) {
        fg_app_ib[i] = 0x80000000u;
    }

    tva = (uint64_t)(uintptr_t)tbl_half;
    p   = 0u;
    dcb_half[p++] = pm4_hdr3(0x76u, 4u); dcb_half[p++] = 0x020Cu;
    dcb_half[p++] = 0x00881111u;         dcb_half[p++] = 0x0001u;
    dcb_half[p++] = pm4_hdr3(0x76u, 4u); dcb_half[p++] = 0x0240u;
    dcb_half[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_half[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_half[p++] = 0xC0031502u;
    dcb_half[p++] = 200u; dcb_half[p++] = 113u; dcb_half[p++] = 1u; dcb_half[p++] = 1u;

    tva = (uint64_t)(uintptr_t)tbl_real;
    p   = 0u;
    dcb_real[p++] = pm4_hdr3(0x76u, 4u); dcb_real[p++] = 0x020Cu;
    dcb_real[p++] = 0x00882222u;         dcb_real[p++] = 0x0001u;
    dcb_real[p++] = pm4_hdr3(0x76u, 4u); dcb_real[p++] = 0x0240u;
    dcb_real[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_real[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_real[p++] = 0xC0031502u;
    dcb_real[p++] = 200u; dcb_real[p++] = 113u; dcb_real[p++] = 1u; dcb_real[p++] = 1u;

    tva = (uint64_t)(uintptr_t)tbl_pool;
    p   = 0u;
    dcb_pool[p++] = pm4_hdr3(0x76u, 4u); dcb_pool[p++] = 0x020Cu;
    dcb_pool[p++] = 0x00883333u;         dcb_pool[p++] = 0x0001u;
    dcb_pool[p++] = pm4_hdr3(0x76u, 4u); dcb_pool[p++] = 0x0240u;
    dcb_pool[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_pool[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_pool[p++] = 0xC0031502u;
    dcb_pool[p++] = 240u; dcb_pool[p++] = 135u; dcb_pool[p++] = 1u; dcb_pool[p++] = 1u;

    /* 1. Reject 1600x900(0x47) half-res pass when depth==mv==2560x1440 < 3200x1800, then accept 2560x1440->3200x1800 */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = "PPSA03974";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.config                = &cfg;
    ctx.on_frame_after        = cb_probe_split_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    g_split_cb_hits        = 0u;
    g_split_want_skip_orig = 0u;
    g_split_want_coalesced = 1u;
    sdesc.words            = dcb_half;
    sdesc.word_count       = 64u;
    sdesc._pad             = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 0);
    assert(g_split_cb_hits == 0u);

    sdesc.words = dcb_real;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_split_cb_hits >= 1u);
    opti_adapter_uninstall_active(&ctx);

    /* 2. Pooled-4K UE5 depth+mv (3840x2160 == out) with 1600x900 color MUST still arm & splice */
    opti_probe_reset_live_capture();
    s16_got                   = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);
    g_split_cb_hits = 0u;
    sdesc.words     = dcb_pool;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(g_split_cb_hits >= 1u);
    opti_adapter_uninstall_active(&ctx);

    /* 3. Large Layout-A batch (cnt=80) copies descriptor metadata from match_idx (40), NOT entry 0 */
    opti_probe_reset_live_capture();
    cfg.upscaler                    = (uint32_t)OPTI_UPSCALER_OFF;
    laya_got                        = (uint64_t)(uintptr_t)&fake_rec_submit_multi_big_lay_a;
    ctx.agc_submit_dcb_got_va       = 0u;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&laya_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    for (i = 0u; i < 80u; ++i) {
        descs80[i].words      = dcb_idle;
        descs80[i].word_count = 16u;
        descs80[i]._pad       = 0x11111111u;
    }
    descs80[40].words = dcb_present;
    descs80[40]._pad  = 0x22222222u;

    memset(&fg_ctx, 0, sizeof(fg_ctx));
    fg_ctx.state     = 2u;
    fg_ctx.target_va = (uint64_t)(uintptr_t)&dcb_present[4];
    fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
    fg_ctx.app_ib_wc = 32u;
    opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

    g_big_fg_n     = 0u;
    g_big_fg_calls = 0u;
    assert(((Submit6Fn)(uintptr_t)laya_got)((uint64_t)(uintptr_t)descs80, 80u, 0u, 0u, 0u, 0u) == 0);
    assert(fg_ctx.matched_append == 1u);
    assert(g_big_fg_calls == 3u && g_big_fg_n == 81u);
    assert(g_big_fg_vas[41] == (uint64_t)(uintptr_t)fg_app_ib);
    assert(g_big_fg_pads[41] == 0x22222222u);

    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);

    /* 4. Concurrent D_PAR split (idx=0) + mid-batch FG append (idx=1, suffix at idx=2) preserves FIFO order */
    opti_probe_reset_live_capture();
    cfg.upscaler                    = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    multi_got                       = (uint64_t)(uintptr_t)&fake_rec_submit_multi_par;
    ctx.agc_submit_multi_dcb_got_va = (uint64_t)(uintptr_t)&multi_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    {
        uint64_t ptrs3[3];
        uint32_t sizes3[3];
        ptrs3[0]  = (uint64_t)(uintptr_t)dcb_real;    sizes3[0] = 64u;
        ptrs3[1]  = (uint64_t)(uintptr_t)dcb_present; sizes3[1] = 16u;
        ptrs3[2]  = (uint64_t)(uintptr_t)dcb_suffix;  sizes3[2] = 16u;

        /* Arm 200x113 splice lock on D_PAR */
        for (i = 0u; i < 3u; ++i) {
            assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs3,
                                                     (uint64_t)(uintptr_t)sizes3,
                                                     3u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);

        memset(&fg_ctx, 0, sizeof(fg_ctx));
        fg_ctx.state     = 2u;
        fg_ctx.target_va = (uint64_t)(uintptr_t)&dcb_present[4];
        fg_ctx.app_ib_va = (uint64_t)(uintptr_t)fg_app_ib;
        fg_ctx.app_ib_wc = 32u;
        opti_adapter_probe_set_fg_append(cb_test_chain_fg_append, &fg_ctx, &fg_active);

        g_split_rec_calls = 0u;
        g_split_rec_seg_n = 0u;
        assert(((Submit6Fn)(uintptr_t)multi_got)((uint64_t)(uintptr_t)ptrs3,
                                                 (uint64_t)(uintptr_t)sizes3,
                                                 3u, 0u, 0u, 0u) == 0);
        assert(fg_ctx.matched_append == 1u);
        assert(g_split_rec_calls == 1u && g_split_rec_seg_n == 4u);
        assert(g_split_rec_vas[0] == (uint64_t)(uintptr_t)g_split_fake_our_ib && g_split_rec_wcs[0] == 16u);
        assert(g_split_rec_vas[1] == (uint64_t)(uintptr_t)dcb_present && g_split_rec_wcs[1] == 16u);
        assert(g_split_rec_vas[2] == (uint64_t)(uintptr_t)fg_app_ib && g_split_rec_wcs[2] == 32u);
        assert(g_split_rec_vas[3] == (uint64_t)(uintptr_t)dcb_suffix && g_split_rec_wcs[3] == 16u);
    }

    g_split_want_coalesced = 0u;
    g_split_want_skip_orig = 1u;
    opti_adapter_probe_set_fg_append(NULL, NULL, NULL);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    printf("[PASS] test_half_res_color_guard_and_concurrent_split_fg_append\n");
}

static int cb_capture_mv_split_after(void *user, OptiFrameInputs *in) {
    OptiFrameInputs *cap = (OptiFrameInputs *)user;
    if (!in || in->dcb_split_mode != 1u) {
        return 0;
    }
    if (cap) {
        *cap = *in;
    }
    in->dcb_split_ib_va    = (uint64_t)(uintptr_t)g_split_fake_our_ib;
    in->dcb_split_ib_words = 16u;
    in->dcb_split_coalesced = 1u;
    return 1;
}

static OPTI_TEST_NOINLINE void test_rg16f_mv_engine_gate(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t        tbl_rg16f[256];
    static uint32_t        tbl_unorm[256];
    static uint32_t        dcb_rg16f[64];
    static uint32_t        dcb_unorm[64];
    static char            fake_red4[128];
    static char            fake_ue5[128];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc sdesc;
    OptiFrameInputs        cap;
    uint64_t               s16_got;
    uint64_t               tva;
    uint32_t               i;
    uint32_t               p;

    memset(tbl_rg16f, 0, sizeof(tbl_rg16f));
    make_gfx10_tsharp_sw(&tbl_rg16f[0u / 4u],  UINT64_C(0x6400000000), 2272u, 1280u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_rg16f[32u / 4u], UINT64_C(0x6410000000), 2272u, 1280u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_rg16f[64u / 4u], UINT64_C(0x6420000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_rg16f[96u / 4u], UINT64_C(0x6430000000), 3840u, 2160u, 0x47u, 27u);

    memset(tbl_unorm, 0, sizeof(tbl_unorm));
    make_gfx10_tsharp_sw(&tbl_unorm[0u / 4u],  UINT64_C(0x6500000000), 2560u, 1440u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_unorm[32u / 4u], UINT64_C(0x6510000000), 2560u, 1440u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_unorm[64u / 4u], UINT64_C(0x6520000000), 2560u, 1440u, 0x17u, 11u);
    make_gfx10_tsharp_sw(&tbl_unorm[96u / 4u], UINT64_C(0x6530000000), 3840u, 2160u, 0x24u, 27u);

    for (i = 0u; i < 64u; ++i) {
        dcb_rg16f[i] = 0x80000000u;
        dcb_unorm[i] = 0x80000000u;
    }
    for (i = 0u; i < 16u; ++i) {
        g_split_fake_our_ib[i] = 0x80000000u;
    }

    tva = (uint64_t)(uintptr_t)tbl_rg16f;
    p   = 0u;
    dcb_rg16f[p++] = pm4_hdr3(0x76u, 4u); dcb_rg16f[p++] = 0x020Cu;
    dcb_rg16f[p++] = 0x00891111u;         dcb_rg16f[p++] = 0x0001u;
    dcb_rg16f[p++] = pm4_hdr3(0x76u, 4u); dcb_rg16f[p++] = 0x0240u;
    dcb_rg16f[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_rg16f[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_rg16f[p++] = 0xC0031502u;
    dcb_rg16f[p++] = 240u; dcb_rg16f[p++] = 135u; dcb_rg16f[p++] = 1u; dcb_rg16f[p++] = 1u;

    tva = (uint64_t)(uintptr_t)tbl_unorm;
    p   = 0u;
    dcb_unorm[p++] = pm4_hdr3(0x76u, 4u); dcb_unorm[p++] = 0x020Cu;
    dcb_unorm[p++] = 0x00892222u;         dcb_unorm[p++] = 0x0001u;
    dcb_unorm[p++] = pm4_hdr3(0x76u, 4u); dcb_unorm[p++] = 0x0240u;
    dcb_unorm[p++] = (uint32_t)(tva & 0xFFFFFFFFull);
    dcb_unorm[p++] = (uint32_t)((tva >> 32) & 0xFFFFu);
    dcb_unorm[p++] = 0xC0031502u;
    dcb_unorm[p++] = 240u; dcb_unorm[p++] = 135u; dcb_unorm[p++] = 1u; dcb_unorm[p++] = 1u;

    memset(fake_red4, 0, sizeof(fake_red4));
    memcpy(fake_red4, "REDengine4 CP2077", 17u);
    memset(fake_ue5, 0, sizeof(fake_ue5));
    memcpy(fake_ue5, "++UE5+Release-5.4 r.TSR.History", 31u);

    /* 1. Non-UE5 (REDengine4 / BlackSpace) with 0x1d RG16F MV -> RAW_PX (NOT UE5 NDC!) */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&ctx, 0, sizeof(ctx));
    memset(&cap, 0, sizeof(cap));
    ctx.title_id              = "PPSA25286";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.eboot_base            = (uint64_t)(uintptr_t)fake_red4;
    ctx.eboot_size            = sizeof(fake_red4);
    ctx.config                = &cfg;
    ctx.user_data             = &cap;
    ctx.on_frame_after        = cb_capture_mv_split_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    sdesc.words      = dcb_rg16f;
    sdesc.word_count = 64u;
    sdesc._pad       = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(cap.mv_encoding == (uint8_t)OPTI_MV_ENC_RAW_PX);
    opti_adapter_uninstall_active(&ctx);

    /* 2. UE5 with 0x1d RG16F MV -> OPTI_MV_ENC_UE5_NDC_FLOAT */
    opti_probe_reset_live_capture();
    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&cap, 0, sizeof(cap));
    ctx.title_id              = "PPSA08710";
    ctx.eboot_base            = (uint64_t)(uintptr_t)fake_ue5;
    ctx.eboot_size            = sizeof(fake_ue5);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(cap.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_NDC_FLOAT);
    opti_adapter_uninstall_active(&ctx);

    /* 3. UNORM 0x17 MV stays OPTI_MV_ENC_UE5_UNORM even when eboot has no UE string */
    opti_probe_reset_live_capture();
    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&cap, 0, sizeof(cap));
    ctx.eboot_base            = (uint64_t)(uintptr_t)fake_red4;
    ctx.eboot_size            = sizeof(fake_red4);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);
    sdesc.words = dcb_unorm;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(cap.mv_encoding == (uint8_t)OPTI_MV_ENC_UE5_UNORM);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    printf("[PASS] test_rg16f_mv_engine_gate\n");
}

static void put_cbv_f32(uint32_t *buf, uint32_t idx, float v) {
    memcpy(&buf[idx], &v, sizeof(v));
}

static OPTI_TEST_NOINLINE void test_ue5_cbv_active_drs_viewport_and_no_drs_reset(void) {
    typedef int64_t (*Submit6Fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    static uint32_t        srt[256];
    static uint32_t        view_cbv[1280]; /* 5120 B (>4096 B to verify overlapped chunk 2) */
    static uint32_t        globals_cbv[256];
    static uint32_t        red_cbv[128];
    static uint32_t        dcb_sh2[64];
    static char            fake_ue51[128];
    static char            fake_red4[128];
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc sdesc;
    OptiFrameInputs        cap;
    uint64_t               s16_got;
    uint64_t               srt_va;
    uint64_t               cbv_va;
    uint32_t               i;
    uint32_t               p;

    memset(srt, 0, sizeof(srt));
    make_gfx10_tsharp_sw(&srt[0u / 4u],  UINT64_C(0x30c61d0000), 2848u, 1600u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&srt[32u / 4u], UINT64_C(0x31aeac0000), 2848u, 1600u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&srt[64u / 4u], UINT64_C(0x3278ca0000), 2848u, 1600u, 0x17u, 11u);
    make_gfx10_tsharp_sw(&srt[96u / 4u], UINT64_C(0x324ff80000), 3840u, 2160u, 0x24u, 27u);

    /* Attach View CBV (5120 B, stride=16, count=320, w3=0x0004dfac) at SRT +128 B */
    memset(view_cbv, 0, sizeof(view_cbv));
    cbv_va = (uint64_t)(uintptr_t)view_cbv;
    srt[128u / 4u + 0u] = (uint32_t)(cbv_va & 0xFFFFFFFFull);
    srt[128u / 4u + 1u] = (uint32_t)((cbv_va >> 32) & 0xFFFFu) | (16u << 16);
    srt[128u / 4u + 2u] = 320u; /* 320 * 16 = 5120 bytes */
    srt[128u / 4u + 3u] = 0x0004dfacu;

    /* Populate UE5.1 View CBV across the 4096 B boundary (offset 4200 B): 1952x1098 in 2848x1600 */
    {
        uint32_t base_i = 1050u; /* 4200 B -> chunk 2 [3840..7936) */
        put_cbv_f32(view_cbv, base_i + 0u,  1952.0f);
        put_cbv_f32(view_cbv, base_i + 1u,  1098.0f);
        put_cbv_f32(view_cbv, base_i + 2u,  1.0f / 1952.0f);
        put_cbv_f32(view_cbv, base_i + 3u,  1.0f / 1098.0f);
        put_cbv_f32(view_cbv, base_i + 8u,  2848.0f);
        put_cbv_f32(view_cbv, base_i + 9u,  1600.0f);
        put_cbv_f32(view_cbv, base_i + 10u, 1.0f / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 11u, 1.0f / 1600.0f);
        put_cbv_f32(view_cbv, base_i + 12u, 0.5f / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 13u, 0.5f / 1600.0f);
        put_cbv_f32(view_cbv, base_i + 14u, (1952.0f - 0.5f) / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 15u, (1098.0f - 0.5f) / 1600.0f);
    }

    for (i = 0u; i < 64u; ++i) {
        dcb_sh2[i] = 0x80000000u;
    }
    for (i = 0u; i < 16u; ++i) {
        g_split_fake_our_ib[i] = 0x80000000u;
    }
    srt_va = (uint64_t)(uintptr_t)srt;
    p      = 0u;
    dcb_sh2[p++] = pm4_hdr3(0x76u, 4u); dcb_sh2[p++] = 0x020Cu;
    dcb_sh2[p++] = 0x008A1111u;         dcb_sh2[p++] = 0x0001u;
    dcb_sh2[p++] = pm4_hdr3(0x76u, 4u); dcb_sh2[p++] = 0x0240u;
    dcb_sh2[p++] = (uint32_t)(srt_va & 0xFFFFFFFFull);
    dcb_sh2[p++] = (uint32_t)((srt_va >> 32) & 0xFFFFu);
    dcb_sh2[p++] = 0xC0031502u;
    dcb_sh2[p++] = 480u; dcb_sh2[p++] = 270u; dcb_sh2[p++] = 1u; dcb_sh2[p++] = 1u;

    memset(fake_ue51, 0, sizeof(fake_ue51));
    memcpy(fake_ue51, "++UE5+Release-5.1 r.TSR.History", 31u);
    memset(fake_red4, 0, sizeof(fake_red4));
    memcpy(fake_red4, "REDengine4 CP2077", 17u);

    /* 1. Silent Hill 2 (UE5.1): 2848x1600 RDG pool -> extracts 1952x1098, then DRS drops to 1536x864 (reset==0!) */
    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR4_FULL;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&ctx, 0, sizeof(ctx));
    memset(&cap, 0, sizeof(cap));
    ctx.title_id              = "PPSA08710";
    ctx.console_model         = (uint32_t)OPTI_CONSOLE_BASE;
    ctx.eboot_base            = (uint64_t)(uintptr_t)fake_ue51;
    ctx.eboot_size            = sizeof(fake_ue51);
    ctx.config                = &cfg;
    ctx.user_data             = &cap;
    ctx.on_frame_after        = cb_capture_mv_split_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);

    sdesc.words      = dcb_sh2;
    sdesc.word_count = 64u;
    sdesc._pad       = 0u;
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(cap.render_width == 1952u && cap.render_height == 1098u);
    assert(cap.output_width == 3840u && cap.output_height == 2160u);
    assert(cap.reset == 0u);

    /* Live DRS drop to 1536x864 (40% of 4K): MUST update render dims WITHOUT setting reset=1! */
    {
        uint32_t base_i = 1050u;
        put_cbv_f32(view_cbv, base_i + 0u,  1536.0f);
        put_cbv_f32(view_cbv, base_i + 1u,  864.0f);
        put_cbv_f32(view_cbv, base_i + 2u,  1.0f / 1536.0f);
        put_cbv_f32(view_cbv, base_i + 3u,  1.0f / 864.0f);
        put_cbv_f32(view_cbv, base_i + 14u, (1536.0f - 0.5f) / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 15u, (864.0f - 0.5f) / 1600.0f);
    }
    memset(&cap, 0, sizeof(cap));
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(cap.render_width == 1536u && cap.render_height == 864u);
    assert(cap.output_width == 3840u && cap.output_height == 2160u);
    assert(cap.reset == 0u);

    /* Full-extent (2848x1600 active inside 2848x1600) MUST NOT crop */
    {
        uint32_t base_i = 1050u;
        put_cbv_f32(view_cbv, base_i + 0u,  2848.0f);
        put_cbv_f32(view_cbv, base_i + 1u,  1600.0f);
        put_cbv_f32(view_cbv, base_i + 2u,  1.0f / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 3u,  1.0f / 1600.0f);
        put_cbv_f32(view_cbv, base_i + 14u, (2848.0f - 0.5f) / 2848.0f);
        put_cbv_f32(view_cbv, base_i + 15u, (1600.0f - 0.5f) / 1600.0f);
    }
    memset(&cap, 0, sizeof(cap));
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(cap.render_width == 2848u && cap.render_height == 1600u);
    assert(cap.reset == 0u);

    /* 2. PSSL-stripped $Globals (INV2 + uint2 ViewportMax + UVViewportBilinearMax) + half-res TranslucencyInfo ignored */
    memset(globals_cbv, 0, sizeof(globals_cbv));
    put_cbv_f32(globals_cbv, 2u,  1.0f / 2848.0f);
    put_cbv_f32(globals_cbv, 3u,  1.0f / 1600.0f);
    globals_cbv[10u] = 1952u;
    globals_cbv[11u] = 1098u;
    put_cbv_f32(globals_cbv, 26u, (1952.0f - 0.5f) / 2848.0f);
    put_cbv_f32(globals_cbv, 27u, (1098.0f - 0.5f) / 1600.0f);
    /* Co-bound half-res TranslucencyInfo (976x549 inside 1424x800) must be ignored */
    put_cbv_f32(globals_cbv, 32u, 1424.0f);
    put_cbv_f32(globals_cbv, 33u, 800.0f);
    put_cbv_f32(globals_cbv, 34u, 1.0f / 1424.0f);
    put_cbv_f32(globals_cbv, 35u, 1.0f / 800.0f);
    put_cbv_f32(globals_cbv, 40u, 976.0f);
    put_cbv_f32(globals_cbv, 41u, 549.0f);
    put_cbv_f32(globals_cbv, 42u, 1.0f / 976.0f);
    put_cbv_f32(globals_cbv, 43u, 1.0f / 549.0f);

    cbv_va = (uint64_t)(uintptr_t)globals_cbv;
    srt[128u / 4u + 0u] = (uint32_t)(cbv_va & 0xFFFFFFFFull);
    srt[128u / 4u + 1u] = (uint32_t)((cbv_va >> 32) & 0xFFFFu) | (16u << 16);
    srt[128u / 4u + 2u] = 64u;
    srt[128u / 4u + 3u] = 0x0004dfacu;
    memset(&cap, 0, sizeof(cap));
    assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    assert(cap.render_width == 1952u && cap.render_height == 1098u);
    opti_adapter_uninstall_active(&ctx);

    /* PBZ Base menu lock expires on missing gameplay hits, then requires rediscovery. */
    const uint32_t fsr_modes[] = { OPTI_UPSCALER_FSR31, OPTI_UPSCALER_FSR31_SHARP, OPTI_UPSCALER_FSR4_FULL };
    for (size_t mode = 0; mode < sizeof(fsr_modes) / sizeof(fsr_modes[0]); ++mode) {
        opti_probe_reset_live_capture();
        s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
        ctx.title_id = "PPSA34579";
        cfg.upscaler = fsr_modes[mode];
        assert(opti_adapter_install_active(&ctx) == 0);
        for (i = 0u; i < 4u; ++i) {
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        for (i = 0u; i < 89u; ++i) opti_adapter_probe_on_flip_dcb(dcb_sh2);
        assert(opti_probe_is_splice_armed() == 1);
        opti_adapter_probe_on_flip_dcb(dcb_sh2);
        assert(opti_probe_is_splice_armed() == 0);
        for (i = 0u; i < 6u; ++i) {
            assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
        }
        assert(opti_probe_is_splice_armed() == 1);
        opti_adapter_uninstall_active(&ctx);
    }
    cfg.upscaler = OPTI_UPSCALER_FSR4_FULL;

    /* 3. Non-UE5 (REDengine4) with FullRes+HalfRes FrameConstants CBV MUST NOT crop */
    memset(red_cbv, 0, sizeof(red_cbv));
    put_cbv_f32(red_cbv, 0u, 2848.0f); put_cbv_f32(red_cbv, 1u, 1600.0f);
    put_cbv_f32(red_cbv, 2u, 1.0f / 2848.0f); put_cbv_f32(red_cbv, 3u, 1.0f / 1600.0f);
    put_cbv_f32(red_cbv, 4u, 1424.0f); put_cbv_f32(red_cbv, 5u, 800.0f);
    put_cbv_f32(red_cbv, 6u, 1.0f / 1424.0f); put_cbv_f32(red_cbv, 7u, 1.0f / 800.0f);
    cbv_va = (uint64_t)(uintptr_t)red_cbv;
    srt[128u / 4u + 0u] = (uint32_t)(cbv_va & 0xFFFFFFFFull);
    srt[128u / 4u + 1u] = (uint32_t)((cbv_va >> 32) & 0xFFFFu) | (16u << 16);
    srt[128u / 4u + 2u] = 32u;
    srt[128u / 4u + 3u] = 0x0004dfacu;

    opti_probe_reset_live_capture();
    s16_got = (uint64_t)(uintptr_t)&fake_rec_submit_dcb_s16;
    memset(&cap, 0, sizeof(cap));
    ctx.title_id              = "PPSA03974";
    ctx.eboot_base            = (uint64_t)(uintptr_t)fake_red4;
    ctx.eboot_size            = sizeof(fake_red4);
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&s16_got;
    assert(opti_adapter_install_active(&ctx) == 0);
    for (i = 0u; i < 4u; ++i) {
        assert(((Submit6Fn)(uintptr_t)s16_got)((uint64_t)(uintptr_t)&sdesc, 0u, 0u, 0u, 0u, 0u) == 0);
    }
    assert(opti_probe_is_splice_armed() == 1);
    assert(cap.render_width == 2848u && cap.render_height == 1600u);
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    printf("[PASS] test_ue5_cbv_active_drs_viewport_and_no_drs_reset\n");
}

static void ta_fill_nop1(uint32_t *dcb, uint32_t words) {
    uint32_t i;
    for (i = 0u; i < words; ++i) {
        dcb[i] = 0xFFFF1000u;
    }
}

static void ta_put_dispatch(uint32_t *dcb, uint32_t off, const void *tbl, uint32_t gx, uint32_t gy) {
    const uint64_t va = (uint64_t)(uintptr_t)tbl;
    dcb[off + 0u] = pm4_hdr3(0x76u, 4u);
    dcb[off + 1u] = 0x0240u;
    dcb[off + 2u] = (uint32_t)(va & 0xFFFFFFFFull);
    dcb[off + 3u] = (uint32_t)(va >> 32);
    dcb[off + 4u] = 0xC0031502u;
    dcb[off + 5u] = gx;
    dcb[off + 6u] = gy;
    dcb[off + 7u] = 1u;
    dcb[off + 8u] = 1u;
}

static int ta_run_probe_dcb_target(const char *title, uint32_t model, const char *version,
                            uint32_t    boot_flags,
                            uint32_t   *dcb,
                            uint32_t    word_count,
                            uint32_t    frames,
                            OptiFrameInputs *cap) {
    uint64_t               got = (uint64_t)(uintptr_t)&fake_orig_submit_dcb;
    OptiAdapterContext     ctx;
    OptiConfig             cfg;
    OptiProbeAgcSubmitDesc desc;
    uint32_t               i;
    int                    armed;

    opti_adapter_reset_registry();
    opti_adapter_register_builtins();
    opti_probe_reset_live_capture();
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;
    memset(&ctx, 0, sizeof(ctx));
    ctx.title_id              = title;
    ctx.console_model = model;
    ctx.game_version = version;
    ctx.config                = &cfg;
    ctx.boot_flags            = boot_flags;
    ctx.user_data             = cap;
    ctx.on_frame_after        = cb_capture_mv_split_after;
    ctx.agc_submit_dcb_got_va = (uint64_t)(uintptr_t)&got;
    memset(cap, 0, sizeof(*cap));
    assert(opti_adapter_install_active(&ctx) == 0);
    memset(&desc, 0, sizeof(desc));
    desc.words      = dcb;
    desc.word_count = word_count;
    for (i = 0u; i < frames; ++i) {
        assert(call_submit_dcb_desc(got, &desc) == 0x42);
    }
    armed = opti_probe_is_splice_armed();
    opti_adapter_uninstall_active(&ctx);
    opti_probe_reset_live_capture();
    return armed;
}

static int ta_run_probe_dcb(const char *title, uint32_t flags, uint32_t *dcb,
                            uint32_t words, uint32_t frames, OptiFrameInputs *cap) {
    return ta_run_probe_dcb_target(title, OPTI_CONSOLE_BASE, NULL, flags, dcb, words, frames, cap);
}

static OPTI_TEST_NOINLINE void test_splice_role_alias_and_subdisplay_display_pass_guards(void) {
    static uint32_t tbl_alias[1024];
    static uint32_t tbl_ok[1024];
    static uint32_t tbl_subvalid[1024];
    static uint32_t tbl_4k[1024];
    static uint32_t tbl_4k_sdr[1024];
    static uint32_t tbl_sub[1024];
    static uint32_t tbl_disp[1024];
    static uint32_t dcb_alias[128];
    static uint32_t dcb_ok[128];
    static uint32_t dcb_sub_only[128];
    static uint32_t dcb_dawn_sub[128];
    static uint32_t dcb_sa[128];
    static uint32_t dcb_as[128];
    static uint32_t dcb_s4[128];
    static uint32_t dcb_4s[128];
    static uint32_t dcb_ssdr[128];
    static uint32_t dcb_sdrs[128];
    static uint32_t dcb_dawn_sd[128];
    static uint32_t dcb_dawn_ds[128];
    OptiFrameInputs cap;
    uint32_t        i;
    int             armed;

    for (i = 0u; i < 16u; ++i) {
        g_split_fake_our_ib[i] = 0x80000000u;
    }

    /* PB0 Pro report startup cluster: color and MV descriptors shared one base address. */
    memset(tbl_alias, 0, sizeof(tbl_alias));
    make_gfx10_tsharp_sw(&tbl_alias[0u / 4u],  UINT64_C(0x7000000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_alias[32u / 4u], UINT64_C(0x7010000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_alias[64u / 4u], UINT64_C(0x7000000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_alias[96u / 4u], UINT64_C(0x7020000000), 3840u, 2160u, 0x24u, 27u);

    memset(tbl_ok, 0, sizeof(tbl_ok));
    make_gfx10_tsharp_sw(&tbl_ok[0u / 4u],  UINT64_C(0x7000000000), 3840u, 2160u, 0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_ok[32u / 4u], UINT64_C(0x7010000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_ok[64u / 4u], UINT64_C(0x7030000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_ok[96u / 4u], UINT64_C(0x7020000000), 3840u, 2160u, 0x24u, 27u);

    /* Valid Wukong-style sub-display cluster 2308x1300 -> 2564x1444 on 4K display. */
    memset(tbl_subvalid, 0, sizeof(tbl_subvalid));
    make_gfx10_tsharp_sw(&tbl_subvalid[0u / 4u],  UINT64_C(0x7300000000), 2308u, 1300u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_subvalid[32u / 4u], UINT64_C(0x7310000000), 2308u, 1300u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_subvalid[64u / 4u], UINT64_C(0x7320000000), 2308u, 1300u, 0x17u, 11u);
    make_gfx10_tsharp_sw(&tbl_subvalid[96u / 4u], UINT64_C(0x7330000000), 2564u, 1444u, 0x47u, 27u);

    /* Unrelated valid fullscreen 4K->4K pass with distinct allocations. */
    memset(tbl_4k, 0, sizeof(tbl_4k));
    make_gfx10_tsharp_sw(&tbl_4k[0u / 4u],  UINT64_C(0x7400000000), 3840u, 2160u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k[32u / 4u], UINT64_C(0x7410000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_4k[64u / 4u], UINT64_C(0x7420000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_4k[96u / 4u], UINT64_C(0x7430000000), 3840u, 2160u, 0x24u, 27u);

    /* Unrelated non-HDR fullscreen 4K->4K pass must not win over sub-display either. */
    memset(tbl_4k_sdr, 0, sizeof(tbl_4k_sdr));
    make_gfx10_tsharp_sw(&tbl_4k_sdr[0u / 4u],  UINT64_C(0x7440000000), 3840u, 2160u, 0x32u, 27u);
    make_gfx10_tsharp_sw(&tbl_4k_sdr[32u / 4u], UINT64_C(0x7450000000), 3840u, 2160u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_4k_sdr[64u / 4u], UINT64_C(0x7460000000), 3840u, 2160u, 0x1du, 11u);
    make_gfx10_tsharp_sw(&tbl_4k_sdr[96u / 4u], UINT64_C(0x7470000000), 3840u, 2160u, 0x32u, 27u);

    /* Dawnwalker report chain: sub-display 1423x800->2848x1600 + final 2D-array 2848x1600->3840x2160. */
    memset(tbl_sub, 0, sizeof(tbl_sub));
    make_gfx10_tsharp_sw(&tbl_sub[0u / 4u],  UINT64_C(0x7100000000), 1423u, 800u,  0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_sub[32u / 4u], UINT64_C(0x7110000000), 2848u, 1600u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_sub[64u / 4u], UINT64_C(0x7120000000), 2848u, 1600u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_sub[96u / 4u], UINT64_C(0x7130000000), 2848u, 1600u, 0x24u, 27u);
    memset(tbl_disp, 0, sizeof(tbl_disp));
    make_gfx10_tsharp_sw(&tbl_disp[0u / 4u],  UINT64_C(0x7140000000), 2848u, 1600u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_disp[32u / 4u], UINT64_C(0x7150000000), 2848u, 1600u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_disp[64u / 4u], UINT64_C(0x7160000000), 2848u, 1600u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_disp[96u / 4u], UINT64_C(0x7170000000), 3840u, 2160u, 0x24u, 27u);
    tbl_disp[96u / 4u + 3u] = (tbl_disp[96u / 4u + 3u] & 0x0FFFFFFFu) | (13u << 28);

    ta_fill_nop1(dcb_alias, 128u);
    ta_put_dispatch(dcb_alias, 0u, tbl_alias, 480u, 270u);
    ta_fill_nop1(dcb_ok, 128u);
    ta_put_dispatch(dcb_ok, 0u, tbl_ok, 480u, 270u);
    ta_fill_nop1(dcb_sub_only, 128u);
    ta_put_dispatch(dcb_sub_only, 0u, tbl_subvalid, 321u, 181u);
    ta_fill_nop1(dcb_dawn_sub, 128u);
    ta_put_dispatch(dcb_dawn_sub, 0u, tbl_sub, 178u, 100u);

    ta_fill_nop1(dcb_sa, 128u);
    ta_put_dispatch(dcb_sa, 0u, tbl_subvalid, 321u, 181u);
    ta_put_dispatch(dcb_sa, 20u, tbl_alias, 480u, 270u);
    ta_fill_nop1(dcb_as, 128u);
    ta_put_dispatch(dcb_as, 0u, tbl_alias, 480u, 270u);
    ta_put_dispatch(dcb_as, 20u, tbl_subvalid, 321u, 181u);

    ta_fill_nop1(dcb_s4, 128u);
    ta_put_dispatch(dcb_s4, 0u, tbl_subvalid, 321u, 181u);
    ta_put_dispatch(dcb_s4, 20u, tbl_4k, 480u, 270u);
    ta_fill_nop1(dcb_4s, 128u);
    ta_put_dispatch(dcb_4s, 0u, tbl_4k, 480u, 270u);
    ta_put_dispatch(dcb_4s, 20u, tbl_subvalid, 321u, 181u);

    ta_fill_nop1(dcb_ssdr, 128u);
    ta_put_dispatch(dcb_ssdr, 0u, tbl_subvalid, 321u, 181u);
    ta_put_dispatch(dcb_ssdr, 20u, tbl_4k_sdr, 480u, 270u);
    ta_fill_nop1(dcb_sdrs, 128u);
    ta_put_dispatch(dcb_sdrs, 0u, tbl_4k_sdr, 480u, 270u);
    ta_put_dispatch(dcb_sdrs, 20u, tbl_subvalid, 321u, 181u);

    ta_fill_nop1(dcb_dawn_sd, 128u);
    ta_put_dispatch(dcb_dawn_sd, 0u, tbl_sub, 178u, 100u);
    ta_put_dispatch(dcb_dawn_sd, 20u, tbl_disp, 480u, 270u);
    ta_fill_nop1(dcb_dawn_ds, 128u);
    ta_put_dispatch(dcb_dawn_ds, 0u, tbl_disp, 480u, 270u);
    ta_put_dispatch(dcb_dawn_ds, 20u, tbl_sub, 178u, 100u);

    /* 1. Aliased fullscreen cluster is rejected; valid distinct cluster still arms. */
    armed = ta_run_probe_dcb("PPSA34579", 0u, dcb_alias, 128u, 4u, &cap);
    assert(armed == 0);
    assert(cap.output_width == 0u && cap.output_height == 0u);
    armed = ta_run_probe_dcb("PPSA34579", 0u, dcb_ok, 128u, 4u, &cap);
    assert(armed == 1);
    assert(cap.output_width == 3840u && cap.output_height == 2160u);

    /* 2. Valid sub-display wins over unrelated 4K->4K in both orders. */
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_sub_only, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_s4, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_4s, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_ssdr, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_sdrs, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);

    /* 3. Fullscreen alias must not displace the correct sub-display candidate. */
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_sa, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_as, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 2308u && cap.output_width == 2564u);

    /* 4. Dawnwalker compat guard blocks the reported sub-display intermediate chain
     *    in both dispatch orders, while a sub-display pass alone remains eligible. */
    armed = ta_run_probe_dcb("PPSA28000", (uint32_t)OPTI_BOOT_FLAG_FINAL_DISPLAY,
                             dcb_dawn_sd, 128u, 5u, &cap);
    assert(armed == 0 && cap.output_width == 0u && cap.output_height == 0u);
    armed = ta_run_probe_dcb("PPSA28000", (uint32_t)OPTI_BOOT_FLAG_FINAL_DISPLAY,
                             dcb_dawn_ds, 128u, 5u, &cap);
    assert(armed == 0 && cap.output_width == 0u && cap.output_height == 0u);
    armed = ta_run_probe_dcb("PPSA28000", (uint32_t)OPTI_BOOT_FLAG_FINAL_DISPLAY,
                             dcb_dawn_sub, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 1423u && cap.output_width == 2848u);

    /* 5. The same report chain without the title compat flag keeps the normal
     *    existing score-based sub-display choice. */
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_dawn_sd, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 1423u && cap.output_width == 2848u);
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_dawn_ds, 128u, 4u, &cap);
    assert(armed == 1 && cap.render_width == 1423u && cap.output_width == 2848u);

    printf("[PASS] test_splice_role_alias_and_subdisplay_display_pass_guards\n");
}

static OPTI_TEST_NOINLINE void test_sh2_halfres_reject_and_4k_array_slice0_arm(void) {
    static uint32_t tbl_sh2_half[1024];
    static uint32_t tbl_sh2_4k[1024];
    static uint32_t dcb_half_only[128];
    static uint32_t dcb_half_then_4k[128];
    static uint32_t dcb_4k_then_half[128];
    OptiFrameInputs cap;
    uint32_t        i;
    int             armed;

    for (i = 0u; i < 16u; ++i) {
        g_split_fake_our_ib[i] = 0x80000000u;
    }

    /* Live SH2 PPSA08709 v01.007.000 Performance-mode half-res pass:
     * 240x135 dispatch, 1424x800 -> 1920x1080 color/out with 2848x1600 depth+mv (> out!). */
    memset(tbl_sh2_half, 0, sizeof(tbl_sh2_half));
    make_gfx10_tsharp_sw(&tbl_sh2_half[0u / 4u],  UINT64_C(0x7500000000), 1424u, 800u,  0x47u, 27u);
    make_gfx10_tsharp_sw(&tbl_sh2_half[32u / 4u], UINT64_C(0x7510000000), 2848u, 1600u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_sh2_half[64u / 4u], UINT64_C(0x7520000000), 2848u, 1600u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_sh2_half[96u / 4u], UINT64_C(0x7530000000), 1920u, 1080u, 0x47u, 27u);

    /* Live SH2 PPSA08709 true main UE5 TSR pass:
     * 480x270 dispatch, 2848x1600 -> 3840x2160, output is 2D_ARRAY (type=13, z=3, swz=27, dcc=0). */
    memset(tbl_sh2_4k, 0, sizeof(tbl_sh2_4k));
    make_gfx10_tsharp_sw(&tbl_sh2_4k[0u / 4u],  UINT64_C(0x7600000000), 2848u, 1600u, 0x24u, 27u);
    make_gfx10_tsharp_sw(&tbl_sh2_4k[32u / 4u], UINT64_C(0x7610000000), 2848u, 1600u, 0x16u, 11u);
    make_gfx10_tsharp_sw(&tbl_sh2_4k[64u / 4u], UINT64_C(0x7620000000), 2848u, 1600u, 0x41u, 11u);
    make_gfx10_tsharp_sw(&tbl_sh2_4k[96u / 4u], UINT64_C(0x7630000000), 3840u, 2160u, 0x24u, 27u);
    tbl_sh2_4k[96u / 4u + 3u] = (tbl_sh2_4k[96u / 4u + 3u] & 0x0FFFFFFFu) | (13u << 28);
    tbl_sh2_4k[96u / 4u + 4u] = (tbl_sh2_4k[96u / 4u + 4u] & ~0x1FFFu) | 2u; /* depth=3 (z-1=2) */

    ta_fill_nop1(dcb_half_only, 128u);
    ta_put_dispatch(dcb_half_only, 0u, tbl_sh2_half, 240u, 135u);

    ta_fill_nop1(dcb_half_then_4k, 128u);
    ta_put_dispatch(dcb_half_then_4k, 0u, tbl_sh2_half, 240u, 135u);
    ta_put_dispatch(dcb_half_then_4k, 20u, tbl_sh2_4k, 480u, 270u);

    ta_fill_nop1(dcb_4k_then_half, 128u);
    ta_put_dispatch(dcb_4k_then_half, 0u, tbl_sh2_4k, 480u, 270u);
    ta_put_dispatch(dcb_4k_then_half, 20u, tbl_sh2_half, 240u, 135u);

    /* 1. Half-res 1920x1080 pass with 2848x1600 depth+mv must NEVER arm. */
    armed = ta_run_probe_dcb_target("PPSA08709", OPTI_CONSOLE_BASE, "01.007.000", 0u, dcb_half_only, 128u, 5u, &cap);
    assert(armed == 0 && cap.output_width == 0u && cap.output_height == 0u);

    /* 2. SH2 PPSA08709 arms the true 480x270 2848x1600->3840x2160 TSR pass in both orders,
     *    rewrites output T# from 2D_ARRAY(13) -> 2D(9) slice-0 (depth=0), and forces keep_orig=1. */
    armed = ta_run_probe_dcb_target("PPSA08709", OPTI_CONSOLE_BASE, "01.007.000", 0u, dcb_half_then_4k, 128u, 5u, &cap);
    assert(armed == 1 && cap.render_width == 2848u && cap.render_height == 1600u);
    assert(cap.output_width == 3840u && cap.output_height == 2160u);
    assert(opti_tsharp_img_type(cap.output.words) == 9u);
    assert((cap.output.words[4] & 0x1FFFu) == 0u);
    assert(cap.dcb_split_keep_orig == 1u);

    armed = ta_run_probe_dcb_target("PPSA08709", OPTI_CONSOLE_BASE, "01.007.000", 0u, dcb_4k_then_half, 128u, 5u, &cap);
    assert(armed == 1 && cap.render_width == 2848u && cap.render_height == 1600u);
    assert(cap.output_width == 3840u && cap.output_height == 2160u);
    assert(opti_tsharp_img_type(cap.output.words) == 9u);
    assert((cap.output.words[4] & 0x1FFFu) == 0u);
    assert(cap.dcb_split_keep_orig == 1u);

    /* 3. Unrelated title must NOT opt into SH2 2D_ARRAY slice-0 reinterpretation. */
    armed = ta_run_probe_dcb("PPSA99999", 0u, dcb_half_then_4k, 128u, 5u, &cap);
    assert(armed == 0 && cap.output_width == 0u && cap.output_height == 0u);

    static const struct { const char *title; uint32_t model; const char *version; } other[] = {
        {"PPSA08709", OPTI_CONSOLE_PRO, "01.007.000"},
        {"PPSA08709", OPTI_CONSOLE_BASE, "01.006.000"},
        {"PPSA08709", OPTI_CONSOLE_BASE, NULL},
        {"PPSA08710", OPTI_CONSOLE_BASE, "01.007.000"},
    };
    for (i = 0; i < sizeof(other) / sizeof(other[0]); ++i) {
        armed = ta_run_probe_dcb_target(other[i].title, other[i].model, other[i].version,
                                         0u, dcb_half_then_4k, 128u, 5u, &cap);
        assert(!armed && !cap.output_width);
    }
    printf("[PASS] test_sh2_halfres_reject_and_4k_array_slice0_arm\n");
}

int main(void) {
    test_title_id_validation();
    test_embedded_profiles_and_resolution();
    test_ini_roundtrip_and_malformed_patch();
    test_byte_verified_patch_safety();
    test_profile_vtable_hook();
    test_vicetuner_vtable_chaining_and_bad_code_rejection();
    test_pssr_got_scanner_and_dispatch();
    test_fsr_sigscan_and_extraction();
    test_ue_cvar_scanner_and_drs();
    test_dcb_probe_pm4_and_classifier();
    test_adapter_manager_routing();
    test_embedded_profiles_integrity_and_wildcard_fallback();
    test_x86_instruction_decoder();
    test_x86_trampoline_relocation();
    test_fsr_abi_and_live_trampoline();
    test_scanout_tsharp_builder();
    test_probe_live_pm4_roles_engine_and_ini_roundtrip();
    test_repeated_attach_detach_and_malformed_safety();
    test_universal_zero_ini_and_profile_adapter_routing();
    test_xom_vma_hop_and_ue54_fingerprint();
    test_fsr_string_only_does_not_block_dcb_probe();
    test_pssr_direct_dynsec_got_attach();
    test_live_submit_dcb_ue5_rg16_unorm_and_missing_candidates();
    test_flip_dcb_probe_fallback_and_guards();
    test_pssr_base_ps5_skip_and_submit_multi_dcbs_probe();
    test_base_ps5_ue5_tsr_upscaler_label_and_fp_cache_invalidation();
    test_submit_multi_dcbs_layout_d_parallel_and_a1d_log();
    test_ue5_rdg_pooled_2720x1532_cluster_and_tail_walk_cap();
    test_ue5_1536b_uav_offset_and_40_gbuffer_eviction_immunity();
    test_tiny_kick_no_starvation_acb_readonly_and_top_disp_log();
    test_zero_ini_dcb_ue5_tsr_auto_splice_and_ib_depth_guards();
    test_pbz_live_abi_eqpar_no_4x_trunc_type2_uav_tiebreak_and_qstats();
    test_ue5_multipass_sticky_depth_mv_103w_ib_fastpath_and_hdr_disp();
    test_ue5_2048_table_budget_tail_tsr_and_hdr_disp_none_upgrade();
    test_rdna2_sh_opcodes_nested_srt_inline_tsharp_masked_ptr_and_cs_diag();
    test_disp_cand_96_eviction_fmt84_acb_hdr_gp_nonstd_diag_and_gameplay_retrigger();
    test_srt_4b_4k_vsharp_1d_dcb_splice_square_fix_and_boot_gp_gate();
    test_agc_0xc0031502_splice_trampoline_active_and_splice_rej();
    test_display_res_gate_multisite_streak_burst_sampler_and_aspect_guard();
    test_dual_4k_hdr_fallback_strict_upscale_upgrade_and_late_census();
    test_iterative_chain_pass2b_dual4k_and_b27_four_probe_locator();
    test_vma_cache_fastpath_tsr_pgm_pinning_and_self_heal();
    test_pbz_inh_drs_fallback_pgm_sync_4slot_and_sibling_min_wc();
    test_idle_upscaler_off_bypass_layout_cache_backoff_and_batch_cap();
    test_pbz_strict_site_no_hijack_display_res_sticky_mv_and_160_ib_chain();
    test_pbz_indirect_readonly_300_ib_no_trunc_and_dcc_output_guard();
    test_single_dcb_6arg_vma_safe_abi_log_before_walk_and_decima_northlight_fp();
    test_autodetect_engine_logged_and_published_before_cand_install();
    test_b8_safe_ib1_split_and_ue_cvar_live_tsr_async_compute();
    test_draw_index_indirect_0x25_pred_exec_0x23_and_s16_seg_cap_no_false_arm();
    test_sub4k_exact_grid_fsr3_cluster_beats_render_res_pass();
    test_pbz_deep_ib1_chain_split_and_2d_array_anti_clobber();
    test_crimson_chained_fg_append_and_s16_chain_coalesce();
    test_locked_multi_submit_large_batch_no_layout_c_misparse();
    test_fg_append_chain_compute_nop_64k_tail_and_stop_signal();
    test_fg_append_single_sdir_byte_size_and_no_s16_misparse();
    test_fg_append_large_batch_eqpar_and_s16_pm4_guard();
    test_half_res_color_guard_and_concurrent_split_fg_append();
    test_rg16f_mv_engine_gate();
    test_ue5_cbv_active_drs_viewport_and_no_drs_reset();
    test_splice_role_alias_and_subdisplay_display_pass_guards();
    test_sh2_halfres_reject_and_4k_array_slice0_arm();
    printf("ALL 62 ADAPTER UNIT TEST SUITES PASSED!\n");
    return 0;
}
