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

static uint8_t *build_pack(uint32_t address32_hi, uint32_t *out_bytes) {
    uint8_t *pack = (uint8_t *)calloc(1u, 0x4000u);
    uint32_t n = sizeof(struct ngp_header);
    struct ngp_header h;
    uint32_t shader_at;
    memset(&h, 0, sizeof(h));
    if (!pack) {
        return NULL;
    }
    h.magic = NGP_MAGIC;
    h.header_bytes = (uint32_t)sizeof(h);
    h.frame_w = LSFG_W;
    h.frame_h = LSFG_H;
    h.states = 2u;
    h.phase_at = 20u;
    h.image_count = LI_IMAGES;
    h.images_at = n;
    memcpy(pack + n, lsfg_images, sizeof(lsfg_images));
    n += (uint32_t)sizeof(lsfg_images);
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
