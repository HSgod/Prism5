/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Synthetic host tests for the optional LSFG 4 graph-pack runner
 * (src/gpu/fg_lsfg4.c). No proprietary pack, DLL, or shader is used: a small
 * made-up graph pack with 3840x2160 frame bindings and native-check-compatible
 * headers exercises validation order, hash allow-listing, memory placement,
 * x2/x3 phases, first-frame history warmup, restart/reset, and teardown.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/sha256.h"
#include "gpu/fg_lsfg4.h"
#include "gpu/gy25_segment.h"
#include "../../third_party/ps5-fgng/common/ng_pack.h"

static int fails;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); fails++; } } while (0)

static struct {
    struct ngs_header h;
    struct ngs_binding b[3];
    uint32_t pad[2];
    uint32_t code[4];
} lsfg_shader = {
    .h = {
        .magic = NGS_MAGIC, .header_bytes = 96, .code_bytes = 16, .wave_size = 32,
        .workgroup = { 8, 8, 1 }, .rsrc1 = 0x602c0001, .rsrc2 = 0x00000986,
        .user_words = 3, .table_user_word = 2, .table_bytes = 96,
        .address32_hi = 0, .binding_count = 3
    },
    .b = {
        { 0, NGS_UNIFORM_BUFFER, 16, 0 },
        { 1, NGS_SAMPLED_IMAGE, 48, 16 },
        { 2, NGS_STORAGE_IMAGE, 32, 64 }
    },
    .code = { 0xa0a0a0a0u, 0xa1a1a1a1u, 0xa2a2a2a2u, 0xa3a3a3a3u }
};

enum { LI_A, LI_NEWER, LI_ADDED, LI_OLDER, LI_SCRATCH, LI_IMAGES };
#define LSFG_W 3840u
#define LSFG_H 2160u

static const struct ngp_image lsfg_images[LI_IMAGES] = {
    [LI_A]       = { 64, 36, NGP_RGBA8, NGP_WORK, 0 },
    [LI_NEWER]   = { LSFG_W, LSFG_H, NGP_RGBA8, NGP_NEWER, 0 },
    [LI_ADDED]   = { LSFG_W, LSFG_H, NGP_RGBA8, NGP_ADDED, 0 },
    [LI_OLDER]   = { LSFG_W, LSFG_H, NGP_RGBA8, NGP_OLDER, 0 },
    [LI_SCRATCH] = { LSFG_W, LSFG_H, NGP_RGBA8, NGP_SCRATCH, 0 },
};

static const struct ngp_bind lsfg_binds[] = {
    /* real list state0: newer -> A, A -> scratch */
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_NEWER, 0 }, { 2, NGP_WRITE, 0, 0, LI_A, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_A, 0 }, { 2, NGP_WRITE, 0, 0, LI_SCRATCH, 0 },
    /* real list state1: older -> A, A -> scratch */
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_OLDER, 0 }, { 2, NGP_WRITE, 0, 0, LI_A, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_A, 0 }, { 2, NGP_WRITE, 0, 0, LI_SCRATCH, 0 },
    /* added state0 and state1: A -> added */
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_A, 0 }, { 2, NGP_WRITE, 0, 0, LI_ADDED, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, LI_A, 0 }, { 2, NGP_WRITE, 0, 0, LI_ADDED, 0 },
};

static const struct ngp_pass lsfg_passes[] = {
    { 0, 8, 5, 3, 0 }, { 0, 8, 5, 3, 3 },
    { 0, 8, 5, 3, 6 }, { 0, 8, 5, 3, 9 },
    { 0, 8, 5, 3, 12 }, { 0, 8, 5, 3, 15 },
};

static const struct ngp_list lsfg_lists[] = {
    { NGP_REAL, 0, 0, 0, 2 },
    { NGP_REAL, 1, 0, 2, 2 },
    { NGP_ADDED_LIST, 0, 0, 4, 1 },
    { NGP_ADDED_LIST, 1, 0, 5, 1 },
};

static const uint8_t lsfg_block[32] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 0, 0, 0, 0, 25, 26, 27, 28, 29, 30, 31, 32
};

static uint8_t *build_pack_full(uint32_t address32_hi, uint32_t frame_w, uint32_t frame_h,
                                uint32_t work_w, uint32_t work_h, uint32_t *out_bytes) {
    uint8_t *pack = (uint8_t *)calloc(1u, 0x4000u);
    uint32_t n = sizeof(struct ngp_header);
    struct ngp_header h;
    struct ngp_image images[LI_IMAGES];
    uint32_t shader_at;
    uint32_t i;
    memset(&h, 0, sizeof(h));
    if (!pack) {
        return NULL;
    }
    memcpy(images, lsfg_images, sizeof(images));
    for (i = 0u; i < LI_IMAGES; ++i) {
        if (images[i].role == NGP_WORK) {
            images[i].width  = (uint16_t)(work_w ? work_w : 64u);
            images[i].height = (uint16_t)(work_h ? work_h : 36u);
        } else {
            images[i].width  = (uint16_t)frame_w;
            images[i].height = (uint16_t)frame_h;
        }
    }
    h.magic = NGP_MAGIC;
    h.header_bytes = (uint32_t)sizeof(h);
    h.frame_w = frame_w;
    h.frame_h = frame_h;
    h.states = 2u;
    h.phase_at = 20u;
    h.image_count = LI_IMAGES;
    h.images_at = n;
    memcpy(pack + n, images, sizeof(images));
    n += (uint32_t)sizeof(images);
    n = (n + 3u) & ~3u;
    lsfg_shader.h.address32_hi = address32_hi;
    shader_at = (n + 15u) & ~15u;
    n = shader_at;
    memcpy(pack + n, &lsfg_shader, sizeof(lsfg_shader));
    n += (uint32_t)sizeof(lsfg_shader);
    h.shader_count = 1u;
    h.shaders_at = n;
    {
        struct ngp_shader sh = { shader_at, (uint32_t)sizeof(lsfg_shader) };
        memcpy(pack + n, &sh, sizeof(sh));
        n += (uint32_t)sizeof(sh);
    }
    h.list_count = 4u;
    h.lists_at = n;
    memcpy(pack + n, lsfg_lists, sizeof(lsfg_lists));
    n += (uint32_t)sizeof(lsfg_lists);
    h.pass_count = 6u;
    h.passes_at = n;
    memcpy(pack + n, lsfg_passes, sizeof(lsfg_passes));
    n += (uint32_t)sizeof(lsfg_passes);
    h.bind_count = (uint32_t)(sizeof(lsfg_binds) / sizeof(lsfg_binds[0]));
    h.binds_at = n;
    memcpy(pack + n, lsfg_binds, sizeof(lsfg_binds));
    n += (uint32_t)sizeof(lsfg_binds);
    h.block_bytes = sizeof(lsfg_block);
    h.block_at = n;
    memcpy(pack + n, lsfg_block, sizeof(lsfg_block));
    n += (uint32_t)sizeof(lsfg_block);
    h.file_bytes = n;
    memcpy(pack, &h, sizeof(h));
    h.sum = ngp_sum(pack, n);
    memcpy(pack, &h, sizeof(h));
    *out_bytes = n;
    return pack;
}

static uint8_t *build_pack_wh(uint32_t address32_hi, uint32_t frame_w, uint32_t frame_h,
                              uint32_t *out_bytes) {
    return build_pack_full(address32_hi, frame_w, frame_h, 64u, 36u, out_bytes);
}

static uint8_t *build_pack(uint32_t address32_hi, uint32_t *out_bytes) {
    return build_pack_wh(address32_hi, LSFG_W, LSFG_H, out_bytes);
}

static void test_sha256(void) {
    static const struct {
        const char *msg;
        const char *hex;
    } vec[] = {
        { "", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        { "abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        { "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" }
    };
    uint32_t i;
    for (i = 0u; i < sizeof(vec) / sizeof(vec[0]); ++i) {
        uint8_t digest[OPTI_SHA256_BYTES];
        char hex[65];
        uint32_t j;
        opti_sha256(vec[i].msg, strlen(vec[i].msg), digest);
        for (j = 0u; j < 32u; ++j) {
            snprintf(hex + j * 2u, 3u, "%02x", (unsigned)digest[j]);
        }
        CHECK(strcmp(hex, vec[i].hex) == 0);
    }
}

static void test_load_and_run(void) {
    const size_t fixed_cap = 2u * 1024u * 1024u;
    const size_t work_cap  = 1024u * 1024u;
    uint8_t *fixed_buf = NULL;
    uint8_t *work_buf  = NULL;
    uint32_t pack_len = 0u;
    uint8_t *pack;
    uint8_t digest[OPTI_SHA256_BYTES];
    uint8_t wrong[OPTI_SHA256_BYTES];
    uint8_t *fixed_test;
    uint8_t *work_test;
    OptiLsfg4 *s;
    struct ng_image newer, older, added[2];
    uint32_t words[8192];
    uint32_t adds, w;
    uint64_t token = 10u;

    CHECK(posix_memalign((void **)&fixed_buf, 65536u, fixed_cap) == 0 && fixed_buf != NULL);
    CHECK(posix_memalign((void **)&work_buf, 65536u, work_cap) == 0 && work_buf != NULL);
    memset(fixed_buf, 0x5a, fixed_cap);
    memset(work_buf, 0xa5, work_cap);
    pack = build_pack((uint32_t)((uintptr_t)fixed_buf >> 32), &pack_len);
    CHECK(pack != NULL && pack_len > 0u && pack_len < OPTI_LSFG4_PACK_FILE_MAX);
    opti_sha256(pack, pack_len, digest);
    memcpy(wrong, digest, sizeof(wrong));
    wrong[0] ^= 0xffu;

    s = opti_lsfg4_create(NULL);
    CHECK(s != NULL);
    /* Missing file preserves original frames and reports a clear reason. */
    CHECK(opti_lsfg4_load_path(s, "C:/nonexistent/prism5-lsfg4-test.ngp") != 0);
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_NO_FILE);
    {
        char status[160];
        opti_lsfg4_format_status(s, status, sizeof(status));
        CHECK(strstr(status, "missing") != NULL);
    }

    /* Verification happens before any GPU-visible/test memory is touched. */
    fixed_test = fixed_buf;
    work_test = work_buf;
    CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, wrong, LSFG_W, LSFG_H, 0u,
                                         fixed_test, fixed_cap,
                                         work_test, work_cap) != 0);
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_UNTRUSTED_HASH);
    CHECK(!opti_lsfg4_ready(s));
    CHECK(opti_lsfg4_fixed_bytes(s) == 0u && opti_lsfg4_work_bytes(s) == 0u);
    CHECK(fixed_buf[0] == 0x5au && work_buf[0] == 0xa5u);

    /* Bad structural pack with matching hash is rejected before allocation too. */
    {
        uint8_t *bad = (uint8_t *)malloc(pack_len);
        uint8_t bad_hash[OPTI_SHA256_BYTES];
        CHECK(bad != NULL);
        memcpy(bad, pack, pack_len);
        ((struct ngp_header *)(void *)bad)->file_bytes = pack_len - 4u;
        ((struct ngp_header *)(void *)bad)->sum = ngp_sum(bad, pack_len);
        opti_sha256(bad, pack_len, bad_hash);
        CHECK(opti_lsfg4_load_bytes_for_test(s, bad, pack_len, bad_hash, LSFG_W, LSFG_H, 0u,
                                             fixed_test, fixed_cap,
                                             work_test, work_cap) != 0);
        CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_BAD_PACK);
        CHECK(fixed_buf[0] == 0x5au && work_buf[0] == 0xa5u);
        free(bad);
    }
    /* Wrong frame size is rejected with its specific reason. */
    CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, 2560u, 1440u, 0u,
                                         fixed_test, fixed_cap,
                                         work_test, work_cap) != 0);
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_WRONG_SIZE);
    CHECK(fixed_buf[0] == 0x5au && work_buf[0] == 0xa5u);

    /* Valid allow-listed synthetic pack loads, clears work memory, and places graph. */
    CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, LSFG_W, LSFG_H, 0u,
                                         fixed_test, fixed_cap,
                                         work_test, work_cap) == 0);
    CHECK(opti_lsfg4_ready(s));
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_OK);
    CHECK(opti_lsfg4_graph_passes(s) == 2u);
    CHECK(opti_lsfg4_max_words(s) > 0u);
    CHECK(opti_lsfg4_fixed_bytes(s) > 0u);
    CHECK(opti_lsfg4_work_bytes(s) >= 65536u);
    CHECK(work_buf[0] == 0u && work_buf[12345u] == 0u);
    {
        char status[160];
        opti_lsfg4_format_status(s, status, sizeof(status));
        CHECK(strstr(status, "ready") != NULL);
    }

    ng_image_tiled(&newer, NG_FMT_RGBA8, LSFG_W, LSFG_H);
    newer.address = UINT64_C(0x300000000);
    ng_image_tiled(&older, NG_FMT_RGBA8, LSFG_W, LSFG_H);
    older.address = UINT64_C(0x302000000);
    ng_image_tiled(&added[0], NG_FMT_RGBA8, LSFG_W, LSFG_H);
    added[0].address = UINT64_C(0x304000000);
    ng_image_tiled(&added[1], NG_FMT_RGBA8, LSFG_W, LSFG_H);
    added[1].address = UINT64_C(0x306000000);

    /* First frame warms history and emits no added frame. */
    CHECK(opti_lsfg4_begin_step(s, token, 1, 0u, 2u) != 0);
    w = opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words,
                                (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
    CHECK(w > 0u && adds == 0u);
    CHECK(opti_lsfg4_emit_variant(s, token + 1u, &newer, &older, added, 1u, words,
                                  (uint32_t)(sizeof(words) / sizeof(words[0])), &adds) == 0u);

    /* x2 next frame emits one added frame. */
    token = 11u;
    CHECK(opti_lsfg4_begin_step(s, token, 0, 0u, 2u) != 0);
    w = opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words,
                                (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
    CHECK(w > 0u && adds == 1u);

    /* x3 emits two added frames with phases 1/3 and 2/3. */
    token = 12u;
    CHECK(opti_lsfg4_begin_step(s, token, 0, 0u, 3u) != 0);
    w = opti_lsfg4_emit_variant(s, token, &newer, &older, added, 2u, words,
                                (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
    CHECK(w > 0u && adds == 2u);
    CHECK(opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words,
                                  (uint32_t)(sizeof(words) / sizeof(words[0])), &adds) > 0u);

    /* HDR format change on a new step works with 10-bit descriptors. */
    token = 13u;
    ng_image_tiled(&newer, NG_FMT_RGB10A2, LSFG_W, LSFG_H);
    newer.address = UINT64_C(0x300000000);
    ng_image_tiled(&older, NG_FMT_RGB10A2, LSFG_W, LSFG_H);
    older.address = UINT64_C(0x302000000);
    ng_image_tiled(&added[0], NG_FMT_RGB10A2, LSFG_W, LSFG_H);
    added[0].address = UINT64_C(0x304000000);
    ng_image_tiled(&added[1], NG_FMT_RGB10A2, LSFG_W, LSFG_H);
    added[1].address = UINT64_C(0x306000000);
    CHECK(opti_lsfg4_begin_step(s, token, 1, 1u, 2u) != 0);
    w = opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words,
                                (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
    CHECK(w > 0u && adds == 0u);

    /* Abort forces the next begin to restart history (first frame again). */
    opti_lsfg4_abort_step(s);
    token = 14u;
    CHECK(opti_lsfg4_begin_step(s, token, 0, 1u, 2u) != 0);
    w = opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words,
                                (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
    CHECK(w > 0u && adds == 0u);
    /* A too-small word budget fails cleanly instead of overflowing. */
    token = 15u;
    CHECK(opti_lsfg4_begin_step(s, token, 0, 1u, 2u) != 0);
    CHECK(opti_lsfg4_emit_variant(s, token, &newer, &older, added, 1u, words, 8u, &adds) == 0u);

    opti_lsfg4_destroy(s);
    free(pack);
    free(fixed_buf);
    free(work_buf);
}

static unsigned hex_nibble(char c) {
    if (c >= '0' && c <= '9') return (unsigned)(c - '0');
    if (c >= 'a' && c <= 'f') return (unsigned)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (unsigned)(c - 'A' + 10);
    return 0u;
}

static void hex_to_hash(const char *hex, uint8_t out[OPTI_SHA256_BYTES]) {
    uint32_t i;
    for (i = 0u; i < OPTI_SHA256_BYTES; ++i) {
        out[i] = (uint8_t)((hex_nibble(hex[i * 2u]) << 4) | hex_nibble(hex[i * 2u + 1u]));
    }
}

static int status_fits_degradation(const char *status) {
    static const char k_suffix[] = "; original frames preserved";
    return status && strlen(status) + strlen(k_suffix) <= 95u;
}

static void test_verified_pack_table(void) {
    static const struct {
        const char *hex;
        uint32_t    w, h, flow;
    } known[] = {
        { "fc3bd9491dc22151fab0c4b1190567c445bd346669edc6ae3c355e52aee9f70a", 3840u, 2160u, 25u },
        { "2208c528f2a3ac5ab8f57bf0b6d609a645f12ddcd3d458560a2a098ea694603d", 3840u, 2160u, 33u },
        { "7c1cb46ecbb12c69514cc63f604bc85f57874dc9d04cfa45336556fa05df9a80", 3840u, 2160u, 50u },
        { "da65b7b8b2449a0f8d29bc27c11142515da5af2438132be18a411ed7e43c3ad2", 3840u, 2160u, 100u },
        { "03ee5189d4eb781947ba56af776f2decec1b29cbe0b4665efc0ef0c2f6f02d8c", 2560u, 1440u, 25u },
        { "53ef356c5626d47406b63cb1fa8368490016ed2dff0d7af162160fb7010022f5", 2560u, 1440u, 50u },
        { "e5a9a0c21cc9711b1ded5690a4cdcd63efdee5c85fb57c423c46d998a45c3af4", 2560u, 1440u, 100u },
        { "6540737fb39504ff8d2b6112a91736d2c2095146f41c5987e500e2dc26317c55", 1920u, 1080u, 25u },
        { "6c7ce5a926496946cef4f21bcc006725f9b5d27a8ca1bf621be2420878b435c8", 1920u, 1080u, 50u },
        { "7844dc97708589357ed8c825a362e0c21558f66920c82b3fd070a0fcf713ecac", 1920u, 1080u, 100u }
    };
    static const uint32_t res_w[3] = { 3840u, 2560u, 1920u };
    static const uint32_t res_h[3] = { 2160u, 1440u, 1080u };
    uint8_t  seen[3][76];
    uint8_t  canon[OPTI_LSFG4_PACK_COUNT * 44u];
    uint8_t  digest[OPTI_SHA256_BYTES];
    uint8_t  expected_digest[OPTI_SHA256_BYTES];
    uint32_t i, j, off = 0u;
    char     hex[65];

    memset(seen, 0, sizeof(seen));
    CHECK(opti_lsfg4_pack_count() == OPTI_LSFG4_PACK_COUNT);
    CHECK(OPTI_LSFG4_PACK_COUNT == 228u);
    for (i = 0u; i < OPTI_LSFG4_PACK_COUNT; ++i) {
        OptiLsfg4PackInfo p;
        OptiLsfg4PackInfo found;
        uint32_t r = 3u, f;
        CHECK(opti_lsfg4_pack_get(i, &p) == 0);
        for (j = 0u; j < 3u; ++j) {
            if (p.width == res_w[j] && p.height == res_h[j]) {
                r = j;
                break;
            }
        }
        CHECK(r < 3u);
        CHECK(p.flow_scale >= OPTI_LSFG4_FLOW_SCALE_MIN &&
              p.flow_scale <= OPTI_LSFG4_FLOW_SCALE_MAX);
        if (r < 3u) {
            f = p.flow_scale - OPTI_LSFG4_FLOW_SCALE_MIN;
            CHECK(f < 76u && seen[r][f] == 0u);
            if (f < 76u) {
                seen[r][f] = 1u;
            }
        }
        CHECK(opti_lsfg4_pack_find(p.sha256, &found) == 0);
        CHECK(memcmp(found.sha256, p.sha256, sizeof(p.sha256)) == 0 &&
              found.width == p.width && found.height == p.height &&
              found.flow_scale == p.flow_scale);
        memcpy(canon + off, p.sha256, sizeof(p.sha256));
        off += 32u;
        canon[off++] = (uint8_t)(p.width & 0xffu);
        canon[off++] = (uint8_t)((p.width >> 8) & 0xffu);
        canon[off++] = (uint8_t)((p.width >> 16) & 0xffu);
        canon[off++] = (uint8_t)((p.width >> 24) & 0xffu);
        canon[off++] = (uint8_t)(p.height & 0xffu);
        canon[off++] = (uint8_t)((p.height >> 8) & 0xffu);
        canon[off++] = (uint8_t)((p.height >> 16) & 0xffu);
        canon[off++] = (uint8_t)((p.height >> 24) & 0xffu);
        canon[off++] = (uint8_t)(p.flow_scale & 0xffu);
        canon[off++] = (uint8_t)((p.flow_scale >> 8) & 0xffu);
        canon[off++] = (uint8_t)((p.flow_scale >> 16) & 0xffu);
        canon[off++] = (uint8_t)((p.flow_scale >> 24) & 0xffu);
    }
    CHECK(off == (uint32_t)sizeof(canon));
    for (j = 0u; j < 3u; ++j) {
        for (i = 0u; i < 76u; ++i) {
            CHECK(seen[j][i] == 1u);
        }
    }
    opti_sha256(canon, sizeof(canon), digest);
    for (i = 0u; i < OPTI_SHA256_BYTES; ++i) {
        snprintf(hex + i * 2u, 3u, "%02x", (unsigned)digest[i]);
    }
    CHECK(strcmp(hex, "fe3406885d48a06957f55e2b16f17d6ea8e39913a3fa9ca7ade1a909030418d7") == 0);

    for (i = 0u; i < sizeof(known) / sizeof(known[0]); ++i) {
        OptiLsfg4PackInfo p;
        uint8_t h[OPTI_SHA256_BYTES];
        hex_to_hash(known[i].hex, h);
        CHECK(opti_lsfg4_pack_find(h, &p) == 0);
        CHECK(p.width == known[i].w && p.height == known[i].h &&
              p.flow_scale == known[i].flow);
    }
    {
        OptiLsfg4PackInfo p;
        uint8_t h[OPTI_SHA256_BYTES];
        hex_to_hash(known[2].hex, h);
        h[0] ^= 0x80u;
        CHECK(opti_lsfg4_pack_find(h, &p) != 0);
        memset(h, 0, sizeof(h));
        CHECK(opti_lsfg4_pack_find(h, &p) != 0);
        CHECK(opti_lsfg4_pack_find(NULL, &p) != 0);
    }
    {
        OptiLsfg4PackInfo p;
        CHECK(opti_lsfg4_pack_get(OPTI_LSFG4_PACK_COUNT, &p) != 0);
        CHECK(opti_lsfg4_pack_get(0u, NULL) != 0);
    }
    hex_to_hash("fe3406885d48a06957f55e2b16f17d6ea8e39913a3fa9ca7ade1a909030418d7",
                expected_digest);
    CHECK(memcmp(digest, expected_digest, sizeof(digest)) == 0);
}

typedef struct LsfgOomMock {
    uint64_t free_bytes;
    uint8_t *fixed_va;
    int      fail_work_alloc;
    uint32_t avail_calls;
    uint32_t alloc_calls;
    uint32_t unmap_calls;
    uint64_t unmapped_bytes;
} LsfgOomMock;

static int32_t lsfg_oom_avail(void *ctx, uint64_t *out_free) {
    LsfgOomMock *m = (LsfgOomMock *)ctx;
    m->avail_calls++;
    if (out_free) {
        *out_free = m->free_bytes;
    }
    return 0;
}

static int32_t lsfg_oom_alloc(void *ctx, uint64_t bytes, uint64_t align,
                             uint64_t min_va, uint64_t max_va,
                             int64_t *phys_out, void **va_out) {
    LsfgOomMock *m = (LsfgOomMock *)ctx;
    (void)align; (void)min_va; (void)max_va; (void)bytes;
    m->alloc_calls++;
    if (m->alloc_calls == 1u) {
        *phys_out = 0x1000;
        *va_out   = m->fixed_va;
        return 0;
    }
    if (m->fail_work_alloc) {
        *phys_out = -1;
        *va_out   = NULL;
        return -1;
    }
    *phys_out = 0x2000;
    *va_out   = m->fixed_va;
    return 0;
}

static void lsfg_oom_unmap(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    LsfgOomMock *m = (LsfgOomMock *)ctx;
    (void)phys; (void)va;
    m->unmap_calls++;
    m->unmapped_bytes += bytes;
}

static void test_variant_sizes_reasons_and_oom(void) {
    static const uint32_t dims[3][2] = {
        { 3840u, 2160u }, { 2560u, 1440u }, { 1920u, 1080u }
    };
    const size_t fixed_cap = 2u * 1024u * 1024u;
    const size_t work_cap  = 1024u * 1024u;
    uint8_t *fixed_buf = NULL;
    uint8_t *work_buf  = NULL;
    uint32_t i;

    CHECK(posix_memalign((void **)&fixed_buf, 65536u, fixed_cap) == 0 && fixed_buf != NULL);
    CHECK(posix_memalign((void **)&work_buf, 65536u, work_cap) == 0 && work_buf != NULL);

    for (i = 0u; i < 3u; ++i) {
        const uint32_t w = dims[i][0], h = dims[i][1];
        uint32_t pack_len = 0u;
        uint8_t *pack = build_pack_wh((uint32_t)((uintptr_t)fixed_buf >> 32), w, h, &pack_len);
        uint8_t digest[OPTI_SHA256_BYTES];
        OptiLsfg4 *s;
        struct ng_image newer, older, added[2];
        uint32_t words[8192];
        uint32_t adds = 0u, n = 0u;
        char status[160], dim_s[32];

        CHECK(pack != NULL && pack_len > 0u && pack_len < OPTI_LSFG4_PACK_FILE_MAX);
        opti_sha256(pack, pack_len, digest);
        s = opti_lsfg4_create(NULL);
        CHECK(s != NULL);
        CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, w, h, 0u,
                                             fixed_buf, fixed_cap, work_buf, work_cap) == 0);
        CHECK(opti_lsfg4_ready(s));
        CHECK(opti_lsfg4_frame_width(s) == w && opti_lsfg4_frame_height(s) == h);
        CHECK(opti_lsfg4_flow_scale(s) == 0u);
        CHECK(opti_lsfg4_graph_passes(s) == 2u);
        CHECK(opti_lsfg4_work_bytes(s) > 0u && opti_lsfg4_fixed_bytes(s) > 0u);
        opti_lsfg4_format_status(s, status, sizeof(status));
        snprintf(dim_s, sizeof(dim_s), "%ux%u", (unsigned)w, (unsigned)h);
        CHECK(strstr(status, "ready") != NULL && strstr(status, dim_s) != NULL);

        ng_image_tiled(&newer, NG_FMT_RGBA8, w, h);
        newer.address = UINT64_C(0x300000000);
        ng_image_tiled(&older, NG_FMT_RGBA8, w, h);
        older.address = UINT64_C(0x302000000);
        ng_image_tiled(&added[0], NG_FMT_RGBA8, w, h);
        added[0].address = UINT64_C(0x304000000);
        ng_image_tiled(&added[1], NG_FMT_RGBA8, w, h);
        added[1].address = UINT64_C(0x306000000);

        CHECK(opti_lsfg4_begin_step(s, 1u, 1, 0u, 3u) != 0);
        n = opti_lsfg4_emit_variant(s, 1u, &newer, &older, added, 2u, words,
                                    (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
        CHECK(n > 0u && adds == 0u);
        CHECK(opti_lsfg4_begin_step(s, 2u, 0, 0u, 3u) != 0);
        n = opti_lsfg4_emit_variant(s, 2u, &newer, &older, added, 2u, words,
                                    (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
        CHECK(n > 0u && adds == 2u);
        CHECK(opti_lsfg4_begin_step(s, 3u, 0, 0u, 2u) != 0);
        n = opti_lsfg4_emit_variant(s, 3u, &newer, &older, added, 1u, words,
                                    (uint32_t)(sizeof(words) / sizeof(words[0])), &adds);
        CHECK(n > 0u && adds == 1u);

        /* Explicitly mismatched requested game buffer dimensions fail closed. */
        if (i == 0u) {
            char wrong_status[160];
            CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, 2560u, 1440u, 0u,
                                                 fixed_buf, fixed_cap,
                                                 work_buf, work_cap) != 0);
            CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_WRONG_SIZE);
            opti_lsfg4_format_status(s, wrong_status, sizeof(wrong_status));
            CHECK(strstr(wrong_status, "pack 3840x2160 != game buffer 2560x1440") != NULL);
            CHECK(status_fits_degradation(wrong_status));

            /* Unknown pack (production table lookup) has its own clear reason. */
            CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, NULL, 0u, 0u, 0u,
                                                 fixed_buf, fixed_cap,
                                                 work_buf, work_cap) != 0);
            CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_UNTRUSTED_HASH);
            opti_lsfg4_format_status(s, wrong_status, sizeof(wrong_status));
            CHECK(strstr(wrong_status, "unknown pack (SHA-256 not verified)") != NULL);
            CHECK(strstr(wrong_status, "buffer") == NULL &&
                  strstr(wrong_status, "memory") == NULL);
            CHECK(status_fits_degradation(wrong_status));
        }
        opti_lsfg4_destroy(s);
        free(pack);
    }

    /* Real Direct-Memory headroom check: work images + 64 MiB game reserve.
     * OOM must report its own reason, release the fixed mapping, and never
     * attempt the work allocation. */
    {
        uint32_t pack_len = 0u;
        uint8_t *pack = build_pack_wh((uint32_t)((uintptr_t)fixed_buf >> 32),
                                      LSFG_W, LSFG_H, &pack_len);
        uint8_t digest[OPTI_SHA256_BYTES];
        OptiGpuDmemOps ops;
        LsfgOomMock mock;
        OptiLsfg4 *s;
        char status[160];

        CHECK(pack != NULL && pack_len > 0u);
        opti_sha256(pack, pack_len, digest);
        memset(&ops, 0, sizeof(ops));
        memset(&mock, 0, sizeof(mock));
        mock.free_bytes = UINT64_C(32) << 20;
        mock.fixed_va   = fixed_buf;
        ops.ctx = &mock;
        ops.avail_bytes = lsfg_oom_avail;
        ops.alloc_map = lsfg_oom_alloc;
        ops.unmap_release = lsfg_oom_unmap;
        s = opti_lsfg4_create(&ops);
        CHECK(s != NULL);
        CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, LSFG_W, LSFG_H,
                                             OPTI_LSFG4_WORK_RESERVE, NULL, 0u,
                                             NULL, 0u) != 0);
        CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_NO_MEMORY);
        CHECK(mock.avail_calls == 1u && mock.alloc_calls == 1u && mock.unmap_calls == 1u);
        CHECK(mock.unmapped_bytes >= 64u * 1024u);
        CHECK(opti_lsfg4_fixed_bytes(s) == 0u && opti_lsfg4_work_bytes(s) == 0u);
        opti_lsfg4_format_status(s, status, sizeof(status));
        CHECK(strstr(status, "out of memory") != NULL);
        CHECK(strstr(status, "free 32 MiB") != NULL);
        CHECK(status_fits_degradation(status));

        /* A work allocation failure after headroom passes is distinct from OOM. */
        memset(&mock, 0, sizeof(mock));
        mock.free_bytes = UINT64_C(512) << 20;
        mock.fixed_va   = fixed_buf;
        mock.fail_work_alloc = 1;
        CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest, LSFG_W, LSFG_H,
                                             OPTI_LSFG4_WORK_RESERVE, NULL, 0u,
                                             NULL, 0u) != 0);
        CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_ALLOC);
        CHECK(mock.alloc_calls == 2u && mock.unmap_calls == 1u);
        opti_lsfg4_format_status(s, status, sizeof(status));
        CHECK(strstr(status, "out of memory") == NULL);
        CHECK(strstr(status, "allocation failed") != NULL);
        CHECK(status_fits_degradation(status));
        opti_lsfg4_destroy(s);
        free(pack);
    }

    free(fixed_buf);
    free(work_buf);
}

static uint64_t test_align_64k(uint64_t v) {
    return (v + UINT64_C(0xffff)) & ~UINT64_C(0xffff);
}

static int write_test_file(const char *path, const void *data, size_t len) {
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

typedef struct LsfgLoadMock {
    uint8_t *fixed_va;
    uint8_t *work_va;
    uint32_t alloc_calls;
    uint32_t unmap_calls;
    uint64_t fixed_alloc_bytes;
    uint64_t work_alloc_bytes;
} LsfgLoadMock;

static int32_t lload_avail(void *ctx, uint64_t *out_free) {
    (void)ctx;
    if (out_free) {
        *out_free = UINT64_C(1024) << 20;
    }
    return 0;
}

static int32_t lload_alloc(void *ctx, uint64_t bytes, uint64_t align,
                           uint64_t min_va, uint64_t max_va,
                           int64_t *phys_out, void **va_out) {
    LsfgLoadMock *m = (LsfgLoadMock *)ctx;
    (void)align; (void)min_va; (void)max_va;
    m->alloc_calls++;
    if (m->alloc_calls == 1u) {
        m->fixed_alloc_bytes = bytes;
        *phys_out = 0x1000;
        *va_out = m->fixed_va;
        return 0;
    }
    if (m->alloc_calls == 2u) {
        m->work_alloc_bytes = bytes;
        *phys_out = 0x2000;
        *va_out = m->work_va;
        return 0;
    }
    *phys_out = -1;
    *va_out = NULL;
    return -1;
}

static void lload_unmap(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    LsfgLoadMock *m = (LsfgLoadMock *)ctx;
    (void)phys; (void)va; (void)bytes;
    m->unmap_calls++;
}

static void test_budget_probe_actual_alignment_and_cache(void) {
    static const char *path = "./lsfg4_budget_probe_test.ngp";
    const size_t fixed_cap = 2u * 1024u * 1024u;
    const size_t work_cap  = 16u * 1024u * 1024u;
    uint8_t *fixed_buf = NULL;
    uint8_t *work_buf  = NULL;
    uint8_t *pack_a = NULL;
    uint8_t *pack_b = NULL;
    uint32_t len_a = 0u, len_b = 0u;
    uint8_t digest_a[OPTI_SHA256_BYTES], digest_b[OPTI_SHA256_BYTES];
    OptiLsfg4BudgetInfo info_a, info_b, again;
    OptiGpuDmemOps ops;
    LsfgLoadMock mock;
    OptiLsfg4 *s;
    uint64_t raw_a;

    remove(path);
    CHECK(posix_memalign((void **)&fixed_buf, 65536u, fixed_cap) == 0 && fixed_buf != NULL);
    CHECK(posix_memalign((void **)&work_buf, 65536u, work_cap) == 0 && work_buf != NULL);

    /* Small (1080p-like) pack has a non-64KiB-aligned work image; larger
     * (4K/high-flow-like) pack needs materially more work memory. */
    pack_a = build_pack_full((uint32_t)((uintptr_t)fixed_buf >> 32),
                             1920u, 1080u, 1920u, 1080u, &len_a);
    pack_b = build_pack_full((uint32_t)((uintptr_t)fixed_buf >> 32),
                             3840u, 2160u, 4608u, 4095u, &len_b);
    CHECK(pack_a != NULL && pack_b != NULL && len_a > 0u && len_b > 0u);
    opti_sha256(pack_a, len_a, digest_a);
    opti_sha256(pack_b, len_b, digest_b);

    opti_lsfg4_budget_cache_reset();
    opti_lsfg4_test_set_default_path(path);
    opti_lsfg4_test_set_allowed_pack(digest_a, 1920u, 1080u, 50u);
    CHECK(write_test_file(path, pack_a, len_a) == 0);
    memset(&info_a, 0, sizeof(info_a));
    CHECK(opti_lsfg4_budget_probe_path(NULL, &info_a) == 0);
    raw_a = (uint64_t)1920u * 1080u * 4u;
    CHECK(info_a.width == 1920u && info_a.height == 1080u && info_a.flow_scale == 50u);
    CHECK(info_a.work_raw_bytes == test_align_64k(raw_a));
    CHECK(info_a.work_bytes == test_align_64k(raw_a));
    CHECK(info_a.fixed_raw_bytes > 0u && info_a.fixed_alloc_bytes > 0u);
    CHECK(info_a.fixed_alloc_bytes == test_align_64k(info_a.fixed_raw_bytes));
    CHECK(info_a.total_bytes == info_a.fixed_alloc_bytes + info_a.work_bytes);
    CHECK(info_a.passes == 2u && info_a.max_words > 0u && info_a.max_adds == 2u);

    /* Repeated scheduler probes are cache-only: overwriting the file without
     * invalidating the cache must keep returning the first verified layout. */
    CHECK(write_test_file(path, pack_b, len_b) == 0);
    memset(&again, 0, sizeof(again));
    CHECK(opti_lsfg4_budget_probe_path(NULL, &again) == 0);
    CHECK(memcmp(&again, &info_a, sizeof(info_a)) == 0);

    /* Explicit invalidation/re-init re-reads the path; the changed file is
     * unknown until its hash is allow-listed, then yields the larger budget. */
    opti_lsfg4_budget_cache_reset();
    CHECK(opti_lsfg4_budget_probe_path(NULL, &again) != 0);
    opti_lsfg4_test_set_allowed_pack(digest_b, 3840u, 2160u, 75u);
    CHECK(opti_lsfg4_budget_probe_path(NULL, &info_b) == 0);
    CHECK(info_b.width == 3840u && info_b.height == 2160u && info_b.flow_scale == 75u);
    CHECK(info_b.work_raw_bytes == test_align_64k((uint64_t)4608u * 4095u * 4u));
    CHECK(info_b.work_bytes == test_align_64k(info_b.work_raw_bytes));
    CHECK(info_b.fixed_alloc_bytes == test_align_64k(info_b.fixed_raw_bytes));
    CHECK(info_b.total_bytes == info_b.fixed_alloc_bytes + info_b.work_bytes);
    CHECK(info_b.total_bytes > info_a.total_bytes);

    /* The real loader allocates exactly the probed aligned fixed+work bytes;
     * path load also refreshes the same cached info, and destroy invalidates it. */
    opti_lsfg4_test_set_allowed_pack(digest_a, 1920u, 1080u, 50u);
    CHECK(write_test_file(path, pack_a, len_a) == 0);
    memset(&ops, 0, sizeof(ops));
    memset(&mock, 0, sizeof(mock));
    mock.fixed_va = fixed_buf;
    mock.work_va  = work_buf;
    ops.ctx = &mock;
    ops.avail_bytes = lload_avail;
    ops.alloc_map = lload_alloc;
    ops.unmap_release = lload_unmap;
    s = opti_lsfg4_create(&ops);
    CHECK(s != NULL);
    CHECK(opti_lsfg4_load_path(s, path) == 0);
    CHECK(opti_lsfg4_ready(s));
    CHECK(opti_lsfg4_alloc_bytes(s) == info_a.total_bytes);
    CHECK(opti_lsfg4_work_bytes(s) == info_a.work_bytes);
    CHECK(mock.alloc_calls == 2u && mock.unmap_calls == 0u);
    CHECK(mock.fixed_alloc_bytes == info_a.fixed_alloc_bytes);
    CHECK(mock.work_alloc_bytes == info_a.work_bytes);
    opti_lsfg4_destroy(s);
    CHECK(mock.unmap_calls == 2u);

    opti_lsfg4_test_clear_allowed_pack();
    opti_lsfg4_test_set_default_path("");
    opti_lsfg4_budget_cache_reset();
    remove(path);
    free(pack_a);
    free(pack_b);
    free(fixed_buf);
    free(work_buf);
}

typedef struct FixedMapMock {
    uint64_t occ_start[4];
    uint64_t occ_end[4];
    uint32_t occ_n;
    uint32_t fixed_rejects;
    int      advisory_wrong;
    uint32_t allocs;
    uint32_t releases;
    uint32_t maps;
    uint32_t unmaps;
    uint32_t fixed_calls;
    uint32_t advisory_calls;
    uint64_t last_unmapped;
    uint64_t hints[64];
    uint32_t hint_n;
} FixedMapMock;

static int32_t fm_query(void *ctx, uint64_t addr, uint64_t *start, uint64_t *end, uint32_t *prot) {
    FixedMapMock *m = (FixedMapMock *)ctx;
    uint32_t i;
    for (i = 0u; i < m->occ_n; ++i) {
        if (addr >= m->occ_start[i] && addr < m->occ_end[i]) {
            if (start) *start = m->occ_start[i];
            if (end) *end = m->occ_end[i];
            if (prot) *prot = 3u;
            return 0;
        }
    }
    return -1;
}
static int32_t fm_alloc(void *ctx, uint64_t bytes, uint64_t align, int32_t type, int64_t *phys) {
    FixedMapMock *m = (FixedMapMock *)ctx;
    (void)bytes; (void)align; (void)type;
    m->allocs++;
    *phys = (int64_t)(UINT64_C(0x10000000) + (uint64_t)m->allocs * UINT64_C(0x1000000));
    return 0;
}
static int32_t fm_map(void *ctx, void **va, uint64_t bytes, int32_t prot, int32_t flags,
                      int64_t phys, uint64_t align) {
    FixedMapMock *m = (FixedMapMock *)ctx;
    uint64_t hint = (uint64_t)(uintptr_t)(va ? *va : NULL);
    (void)prot; (void)phys; (void)align;
    m->maps++;
    if (flags == 0x90) {
        m->fixed_calls++;
    } else {
        m->advisory_calls++;
    }
    if (m->hint_n < 64u) {
        m->hints[m->hint_n++] = hint;
    }
    if (hint + bytes < hint) {
        return -1;
    }
    if (flags == 0x90) {
        if (m->fixed_rejects > 0u) {
            m->fixed_rejects--;
            return -1;
        }
        *va = (void *)(uintptr_t)hint;
        return 0;
    }
    if (m->advisory_wrong) {
        *va = (void *)(uintptr_t)UINT64_C(0x400020000);
        return 0;
    }
    *va = (void *)(uintptr_t)hint;
    return 0;
}
static void fm_release(void *ctx, int64_t phys, uint64_t bytes) {
    FixedMapMock *m = (FixedMapMock *)ctx;
    (void)phys; (void)bytes;
    m->releases++;
}
static void fm_unmap(void *ctx, void *va, uint64_t bytes) {
    FixedMapMock *m = (FixedMapMock *)ctx;
    (void)bytes;
    m->unmaps++;
    m->last_unmapped = (uint64_t)(uintptr_t)va;
}

static void test_fixed_map_hi32_window(void) {
    FixedMapMock m;
    OptiLsfg4MapCallbacks cb;
    int64_t phys = -1;
    void   *va = NULL;
    uint64_t lo = UINT64_C(0x200020000);
    uint64_t hi = UINT64_C(0x300000000);
    uint64_t bytes = UINT64_C(0x100000);
    uint64_t align = UINT64_C(0x10000);

    memset(&m, 0, sizeof(m));
    memset(&cb, 0, sizeof(cb));
    cb.ctx = &m;
    cb.query_span = fm_query;
    cb.alloc_phys = fm_alloc;
    cb.map_direct = fm_map;
    cb.release_phys = fm_release;
    cb.unmap = fm_unmap;

    /* Existing game VMA at the start of the address32_hi==2 window must be
     * skipped. The first MAP_FIXED attempt fails, advisory returns a wrong
     * out-of-range VA (must be rejected+unmapped), and the next distinct hint
     * succeeds with 0x90. */
    m.occ_n = 1u;
    m.occ_start[0] = UINT64_C(0x200020000);
    m.occ_end[0] = UINT64_C(0x200400000);
    m.fixed_rejects = 1u;
    m.advisory_wrong = 1;
    CHECK(opti_lsfg4_map_in_range(&cb, bytes, align, lo, hi, &phys, &va) == 0);
    CHECK(va != NULL);
    CHECK((uint64_t)(uintptr_t)va == UINT64_C(0x200410000));
    CHECK((uint64_t)(uintptr_t)va >= lo &&
          (uint64_t)(uintptr_t)va + bytes <= hi);
    CHECK(phys >= 0);
    CHECK(m.unmaps == 1u && m.last_unmapped == UINT64_C(0x400020000));
    CHECK(m.releases == 0u && m.allocs == 1u);
    CHECK(m.fixed_calls >= 2u && m.advisory_calls >= 1u);
    CHECK(m.hint_n >= 2u && m.hints[0] != m.hints[m.hint_n - 1u]);
    CHECK(m.hints[0] == UINT64_C(0x200400000));

    /* If every fixed mapping is rejected and advisory keeps returning an
     * out-of-range VA, the mapper must fail closed, release every physical
     * allocation, and unmap every rejected VA instead of repeatedly accepting
     * or returning the same wrong range. */
    memset(&m, 0, sizeof(m));
    cb.ctx = &m;
    m.fixed_rejects = 1000u;
    m.advisory_wrong = 1;
    phys = -1;
    va = NULL;
    CHECK(opti_lsfg4_map_in_range(&cb, bytes, align, lo, hi, &phys, &va) != 0);
    CHECK(va == NULL && phys < 0);
    CHECK(m.allocs > 0u && m.allocs == m.releases);
    CHECK(m.unmaps > 0u && m.fixed_calls > 0u && m.advisory_calls > 0u);

    /* Without protection queries, blind hints still scan distinct aligned
     * candidates and never accept an out-of-range advisory result. */
    memset(&m, 0, sizeof(m));
    cb.ctx = &m;
    cb.query_span = NULL;
    m.fixed_rejects = 1u;
    m.advisory_wrong = 1;
    phys = -1;
    va = NULL;
    CHECK(opti_lsfg4_map_in_range(&cb, bytes, align, lo, hi, &phys, &va) == 0);
    CHECK((uint64_t)(uintptr_t)va == UINT64_C(0x200030000));
    CHECK(m.unmaps == 1u);

    /* Invalid windows never allocate. */
    memset(&m, 0, sizeof(m));
    cb.ctx = &m;
    cb.query_span = fm_query;
    CHECK(opti_lsfg4_map_in_range(&cb, bytes, align, hi, hi, &phys, &va) != 0);
    CHECK(opti_lsfg4_map_in_range(&cb, hi, align, lo, hi, &phys, &va) != 0);
    CHECK(m.allocs == 0u);
}

typedef struct DmemBoundsMock {
    uint32_t calls;
    uint64_t min_va;
    uint64_t max_va;
    uint32_t unmaps;
    int      return_wrong;
} DmemBoundsMock;

static int32_t db_alloc(void *ctx, uint64_t bytes, uint64_t align,
                        uint64_t min_va, uint64_t max_va,
                        int64_t *phys, void **va) {
    DmemBoundsMock *m = (DmemBoundsMock *)ctx;
    (void)bytes; (void)align;
    m->calls++;
    m->min_va = min_va;
    m->max_va = max_va;
    if (m->return_wrong) {
        *phys = 0x1000;
        *va = (void *)(uintptr_t)UINT64_C(0x400020000);
        return 0;
    }
    *phys = -1;
    *va = NULL;
    return -1;
}
static void db_unmap(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    DmemBoundsMock *m = (DmemBoundsMock *)ctx;
    (void)phys; (void)va; (void)bytes;
    m->unmaps++;
}

static void test_fixed_bounds_request_for_address32_hi_2(void) {
    DmemBoundsMock dm;
    OptiGpuDmemOps ops;
    OptiLsfg4 *s;
    uint32_t pack_len = 0u;
    uint8_t *pack = build_pack(2u, &pack_len);
    uint8_t digest[OPTI_SHA256_BYTES];
    CHECK(pack != NULL && pack_len > 0u);
    opti_sha256(pack, pack_len, digest);
    memset(&ops, 0, sizeof(ops));
    memset(&dm, 0, sizeof(dm));
    ops.ctx = &dm;
    ops.alloc_map = db_alloc;
    ops.unmap_release = db_unmap;
    s = opti_lsfg4_create(&ops);
    CHECK(s != NULL);

    /* The verified-pack shape (address32_hi=2) requests [0x2_0002_0000,
     * 0x3_0000_0000) in one bounded allocation instead of repeating a generic
     * mapping that always returns the same wrong range. */
    CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest,
                                         LSFG_W, LSFG_H, 0u,
                                         NULL, 0u, NULL, 0u) != 0);
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_FIXED_VA);
    CHECK(dm.calls == 1u);
    CHECK(dm.min_va == UINT64_C(0x200020000));
    CHECK(dm.max_va == UINT64_C(0x300000000));
    CHECK(dm.unmaps == 0u);

    /* A broken allocator returning an out-of-window VA is unmapped once and
     * fails closed; it is not retried identically eight times. */
    dm.calls = 0u;
    dm.unmaps = 0u;
    dm.return_wrong = 1;
    CHECK(opti_lsfg4_load_bytes_for_test(s, pack, pack_len, digest,
                                         LSFG_W, LSFG_H, 0u,
                                         NULL, 0u, NULL, 0u) != 0);
    CHECK(opti_lsfg4_reason(s) == OPTI_LSFG4_ERR_FIXED_VA);
    CHECK(dm.calls == 1u && dm.unmaps == 1u);
    opti_lsfg4_destroy(s);
    free(pack);
}

/* GY25: a block larger than one command chunk must arrive whole and in order,
 * with the opening fence restamped, and nothing may execute on refusal. */
static uint32_t g_chunk[16][4096];
static unsigned g_chunk_i, g_chunk_limit;
static OptiAgcCbHead g_cb;
static uint32_t *seg_nop(void *dcb, uint32_t words) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    if (!cb->up || (size_t)(cb->down - cb->up) < words) {
        uint32_t *at;
        if (g_chunk_i >= g_chunk_limit) {
            return NULL;
        }
        at = g_chunk[g_chunk_i++];
        cb->bottom = cb->up = at;
        cb->down = cb->top = at + 4096;
    }
    {
        uint32_t *at = cb->up;
        memset(at, 0, words * 4u);
        cb->up += words;
        return at;
    }
}
static void test_gy26_keep(void) {
    const uint32_t L = OPTI_FG_LSFG, O = OPTI_FG_OFF;
    assert(opti_gy26_keep_running_lsfg(L, L, O, 1, UINT64_C(90) << 20));
    assert(!opti_gy26_keep_running_lsfg(L, O, O, 1, UINT64_C(90) << 20));
    assert(!opti_gy26_keep_running_lsfg(O, L, O, 1, UINT64_C(90) << 20));
    assert(!opti_gy26_keep_running_lsfg(L, L, O, 1, UINT64_C(16) << 20));
    assert(!opti_gy26_keep_running_lsfg(L, L, O, 0, UINT64_C(90) << 20));
}
static void test_gy25_segmented(void) {
    static uint32_t src[21971];
    static const uint32_t offs[1] = {0u};
    uint32_t n = 0, segs = 0, fence = 6u, seen = 0;
    unsigned c;
    while (n < 21971u) {
        if (21971u - n >= 9u) {
            unsigned k;
            src[n] = 0xC0000000u | (7u << 16) | 0x7600u;
            for (k = 1u; k < 9u; k++) {
                src[n + k] = n + k;
            }
            n += 9;
        } else {
            src[n++] = 0xFFFF1000u;
        }
    }
    g_chunk_i = 0; g_chunk_limit = 16; memset(&g_cb, 0, sizeof(g_cb));
    assert(opti_gy25_segmented_copy(&g_cb, seg_nop, src, n, offs, 1u, &fence, NULL, &segs) == 0);
    assert(segs > 20u && fence == 7u && g_chunk_i > 1u);
    for (c = 0u; c < g_chunk_i; c++) {
        uint32_t used = 0;
        while (used < 4096u && seen < n && g_chunk[c][used] != 0u) {
            uint32_t pk = opti_gy25_packet_words(src + seen, n - seen);
            uint32_t k;
            for (k = 0; k < pk; k++) {
                assert(g_chunk[c][used + k] == (seen + k == 5u || seen + k == 12u ? 7u : src[seen + k]));
            }
            used += pk; seen += pk;
        }
    }
    assert(seen == n);
    g_chunk_i = 0; g_chunk_limit = 2; memset(&g_cb, 0, sizeof(g_cb)); memset(g_chunk, 0, sizeof(g_chunk));
    assert(opti_gy25_segmented_copy(&g_cb, seg_nop, src, n, offs, 1u, &fence, NULL, &segs) == 3);
    for (c = 0; c < 2; c++) {
        unsigned k;
        for (k = 0; k < 4096; k++) assert(g_chunk[c][k] == 0u);
    }
    src[0] = 0u; /* type-0 header: refused before any reservation */
    g_chunk_i = 0; g_chunk_limit = 16; memset(&g_cb, 0, sizeof(g_cb));
    assert(opti_gy25_segmented_copy(&g_cb, seg_nop, src, n, offs, 1u, &fence, NULL, &segs) == 1);
    assert(g_chunk_i == 0u);
    puts("GY25 segmented command copy PASS");
}

int main(void) {
    test_gy25_segmented();
    test_gy26_keep();
    setvbuf(stdout, NULL, _IONBF, 0);
    test_sha256();
    test_verified_pack_table();
    test_variant_sizes_reasons_and_oom();
    test_budget_probe_actual_alignment_and_cache();
    test_load_and_run();
    test_fixed_map_hi32_window();
    test_fixed_bounds_request_for_address32_hi_2();
    {
        struct ng_image img;
        uint32_t w[8];
        memset(&img, 0xAB, sizeof(img));
        if (ng_image_tiled(&img, NG_FMT_RGB10A2, 3840u, 2160u) != 0 || img.dcc6 || img.dcc7) ++fails;
        img.dcc6 = 0x80610000u; img.dcc7 = 0x50071u;
        ng_desc_storage_image(w, &img);
        if (w[6] != 0x80610000u || w[7] != 0x50071u) ++fails;
        memset(&img, 0xAB, sizeof(img));
        if (ng_image_linear(&img, NG_FMT_RGBA8, 64u, 64u) != 0 || img.dcc6 || img.dcc7) ++fails;
    }
    if (fails) {
        printf("FAILED test_lsfg4: %d\n", fails);
        return 1;
    }
    printf("[PASS] test_lsfg4\n");
    return 0;
}
