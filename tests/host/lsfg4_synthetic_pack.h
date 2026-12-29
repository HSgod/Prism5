/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Synthetic LSFG 4 graph pack for host tests only. Contains no proprietary
 * shader, DLL, or pack data; the tiny shader bodies are arbitrary marker words
 * that exercise graph validation, memory placement, warmup (adds=0), and
 * x2/x3 added-frame emission through the real runner and pipeline.
 */
#ifndef OPTI_TEST_LSFG4_SYNTHETIC_PACK_H
#define OPTI_TEST_LSFG4_SYNTHETIC_PACK_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ps5-fgng/common/ng_pack.h"

static struct {
    struct ngs_header h;
    struct ngs_binding b[3];
    uint32_t pad[2];
    uint32_t code[4];
} opti_test_lsfg4_shader = {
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

enum {
    OPTI_TEST_LSFG_LI_A,
    OPTI_TEST_LSFG_LI_NEWER,
    OPTI_TEST_LSFG_LI_ADDED,
    OPTI_TEST_LSFG_LI_OLDER,
    OPTI_TEST_LSFG_LI_SCRATCH,
    OPTI_TEST_LSFG_LI_IMAGES
};
#define OPTI_TEST_LSFG_W 3840u
#define OPTI_TEST_LSFG_H 2160u

static const struct ngp_image opti_test_lsfg4_images[OPTI_TEST_LSFG_LI_IMAGES] = {
    [OPTI_TEST_LSFG_LI_A]       = { 64, 36, NGP_RGBA8, NGP_WORK, 0 },
    [OPTI_TEST_LSFG_LI_NEWER]   = { OPTI_TEST_LSFG_W, OPTI_TEST_LSFG_H, NGP_RGBA8, NGP_NEWER, 0 },
    [OPTI_TEST_LSFG_LI_ADDED]   = { OPTI_TEST_LSFG_W, OPTI_TEST_LSFG_H, NGP_RGBA8, NGP_ADDED, 0 },
    [OPTI_TEST_LSFG_LI_OLDER]   = { OPTI_TEST_LSFG_W, OPTI_TEST_LSFG_H, NGP_RGBA8, NGP_OLDER, 0 },
    [OPTI_TEST_LSFG_LI_SCRATCH] = { OPTI_TEST_LSFG_W, OPTI_TEST_LSFG_H, NGP_RGBA8, NGP_SCRATCH, 0 },
};

static const struct ngp_bind opti_test_lsfg4_binds[] = {
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_NEWER, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_SCRATCH, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_OLDER, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_SCRATCH, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_ADDED, 0 },
    { 0, NGP_BLOCK, 0, 0, 0, 0 }, { 1, NGP_READ, 0, 0, OPTI_TEST_LSFG_LI_A, 0 },
    { 2, NGP_WRITE, 0, 0, OPTI_TEST_LSFG_LI_ADDED, 0 },
};

static const struct ngp_pass opti_test_lsfg4_passes[] = {
    { 0, 8, 5, 3, 0 }, { 0, 8, 5, 3, 3 },
    { 0, 8, 5, 3, 6 }, { 0, 8, 5, 3, 9 },
    { 0, 8, 5, 3, 12 }, { 0, 8, 5, 3, 15 },
};

static const struct ngp_list opti_test_lsfg4_lists[] = {
    { NGP_REAL, 0, 0, 0, 2 },
    { NGP_REAL, 1, 0, 2, 2 },
    { NGP_ADDED_LIST, 0, 0, 4, 1 },
    { NGP_ADDED_LIST, 1, 0, 5, 1 },
};

static const uint8_t opti_test_lsfg4_block[32] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 0, 0, 0, 0, 25, 26, 27, 28, 29, 30, 31, 32
};

static uint8_t *opti_test_lsfg4_build_pack_full(uint32_t address32_hi, uint32_t frame_w,
                                                uint32_t frame_h, uint32_t work_w,
                                                uint32_t work_h, uint32_t *out_bytes) {
    uint8_t *pack = (uint8_t *)calloc(1u, 0x4000u);
    uint32_t n = (uint32_t)sizeof(struct ngp_header);
    struct ngp_header h;
    struct ngp_image images[OPTI_TEST_LSFG_LI_IMAGES];
    uint32_t shader_at;
    uint32_t i;
    memset(&h, 0, sizeof(h));
    if (!pack) {
        return NULL;
    }
    memcpy(images, opti_test_lsfg4_images, sizeof(images));
    for (i = 0u; i < OPTI_TEST_LSFG_LI_IMAGES; ++i) {
        if (images[i].role == NGP_WORK) {
            images[i].width  = (uint16_t)(work_w ? work_w : 64u);
            images[i].height = (uint16_t)(work_h ? work_h : 36u);
        } else {
            /* NEWER/ADDED/OLDER/SCRATCH must match the pack frame size. */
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
    h.image_count = OPTI_TEST_LSFG_LI_IMAGES;
    h.images_at = n;
    memcpy(pack + n, images, sizeof(images));
    n += (uint32_t)sizeof(images);
    n = (n + 3u) & ~3u;
    opti_test_lsfg4_shader.h.address32_hi = address32_hi;
    shader_at = (n + 15u) & ~15u;
    n = shader_at;
    memcpy(pack + n, &opti_test_lsfg4_shader, sizeof(opti_test_lsfg4_shader));
    n += (uint32_t)sizeof(opti_test_lsfg4_shader);
    h.shader_count = 1u;
    h.shaders_at = n;
    {
        struct ngp_shader sh = { shader_at, (uint32_t)sizeof(opti_test_lsfg4_shader) };
        memcpy(pack + n, &sh, sizeof(sh));
        n += (uint32_t)sizeof(sh);
    }
    h.list_count = 4u;
    h.lists_at = n;
    memcpy(pack + n, opti_test_lsfg4_lists, sizeof(opti_test_lsfg4_lists));
    n += (uint32_t)sizeof(opti_test_lsfg4_lists);
    h.pass_count = 6u;
    h.passes_at = n;
    memcpy(pack + n, opti_test_lsfg4_passes, sizeof(opti_test_lsfg4_passes));
    n += (uint32_t)sizeof(opti_test_lsfg4_passes);
    h.bind_count = (uint32_t)(sizeof(opti_test_lsfg4_binds) / sizeof(opti_test_lsfg4_binds[0]));
    h.binds_at = n;
    memcpy(pack + n, opti_test_lsfg4_binds, sizeof(opti_test_lsfg4_binds));
    n += (uint32_t)sizeof(opti_test_lsfg4_binds);
    h.block_bytes = sizeof(opti_test_lsfg4_block);
    h.block_at = n;
    memcpy(pack + n, opti_test_lsfg4_block, sizeof(opti_test_lsfg4_block));
    n += (uint32_t)sizeof(opti_test_lsfg4_block);
    h.file_bytes = n;
    memcpy(pack, &h, sizeof(h));
    h.sum = ngp_sum(pack, n);
    memcpy(pack, &h, sizeof(h));
    if (out_bytes) {
        *out_bytes = n;
    }
    return pack;
}

static uint8_t *opti_test_lsfg4_build_pack_wh(uint32_t address32_hi, uint32_t frame_w,
                                              uint32_t frame_h, uint32_t *out_bytes) {
    return opti_test_lsfg4_build_pack_full(address32_hi, frame_w, frame_h, 64u, 36u,
                                           out_bytes);
}

static uint8_t *opti_test_lsfg4_build_pack(uint32_t address32_hi, uint32_t *out_bytes) {
    return opti_test_lsfg4_build_pack_wh(address32_hi, OPTI_TEST_LSFG_W,
                                         OPTI_TEST_LSFG_H, out_bytes);
}

#endif /* OPTI_TEST_LSFG4_SYNTHETIC_PACK_H */
