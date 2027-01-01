/*
 * SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 countervolts and the d4r contributors
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Pure C11 implementation of the countervolts/d4r Preset K RDNA2 Vulkan 1.1
 * metadata loader, strict D4RK0002 / D4RKP501 validator, selective (2i, 2i+1)
 * matrix-only row-pair interleaver, 8-frame Cycle[8][2] window scheduler,
 * kLayerGroups(trim=1) dispatcher, and liveness-packed <= 128 MiB ActA/ActB
 * VRAM planner.
 */

#include "d4rk_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

_Static_assert(sizeof(OptiD4rkStagePush) == 64u, "OptiD4rkStagePush must be 64 bytes");
_Static_assert(sizeof(OptiD4rkNetPush) == 64u, "OptiD4rkNetPush must be 64 bytes");

#define OPTI_D4RK_MAX_WEIGHTS_FILE_BYTES (UINT64_C(32) << 20)

const uint32_t g_opti_d4rk_channels[OPTI_D4RK_LAYERS] = {
    32u, 64u, 64u, 96u, 128u, 160u, 128u, 96u, 64u, 64u, 32u
};

const uint32_t g_opti_d4rk_heads[OPTI_D4RK_LAYERS] = {
    2u, 2u, 2u, 4u, 4u, 8u, 4u, 4u, 2u, 2u, 2u
};

const uint32_t g_opti_d4rk_merged[5] = {
    64u, 64u, 96u, 128u, 160u
};

const uint8_t g_opti_d4rk_posattn[OPTI_D4RK_LAYERS] = {
    1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u
};

static const int32_t k_d4rk_cycle[8][2] = {
    { 0, 2 }, { 5, 6 }, { 4, 0 }, { 1, 4 },
    { 7, 5 }, { 2, 1 }, { 3, 7 }, { 6, 3 }
};

static uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static uint64_t align_1mib(uint64_t bytes) {
    return (bytes + UINT64_C(0xFFFFF)) & ~UINT64_C(0xFFFFF);
}

static int32_t d4rk_mirror(int32_t v, int32_t n) {
    int32_t a = (v < 0) ? -v : v;
    int32_t b = 2 * n - 2 - a;
    if (b < 0) {
        b = 0;
    }
    return (a < b) ? a : b;
}

static int32_t d4rk_tdiv2(int32_t v) {
    return (v < 0) ? -((-v) / 2) : (v / 2);
}

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u && msg) {
        snprintf(buf, cap, "%s", msg);
    }
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static uint8_t *read_file_bounded(const char *path, size_t max_bytes, size_t *len_out) {
    FILE    *f;
    long     sz;
    uint8_t *buf;

    if (!path || !len_out) {
        return NULL;
    }
    *len_out = 0u;
    f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0 || (size_t)sz > max_bytes || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

/* =========================================================================
 * Geometry, Window Schedule, Trimmed Groups, Reconstruction Table & Arena
 * ========================================================================= */
int opti_d4rk_make_shape(uint32_t output_w, uint32_t output_h, OptiD4rkShape *out) {
    uint32_t tw;
    uint32_t th;
    uint32_t i;

    if (!out || output_w < 256u || output_h < 256u || output_w > 4096u || output_h > 4096u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    tw = (((output_w + 3u) / 4u) + 31u) / 32u * 32u;
    th = (((output_h + 3u) / 4u) + 31u) / 32u * 32u;
    if (tw < 256u) {
        tw = 256u;
    }
    if (th < 256u) {
        th = 256u;
    }
    out->output_w = output_w;
    out->output_h = output_h;
    out->tok_w    = tw;
    out->tok_h    = th;
    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        const uint32_t scale = (i <= 5u) ? i : (10u - i);
        out->layers[i].w  = (int32_t)(tw >> scale);
        out->layers[i].h  = (int32_t)(th >> scale);
        out->layers[i].sx = 4;
        out->layers[i].sy = 4;
    }
    return 0;
}

void opti_d4rk_make_windows(const OptiD4rkShape *shape,
                            uint32_t             frame_slot,
                            OptiD4rkLayerGeom    out_layers[OPTI_D4RK_LAYERS]) {
    int32_t  x;
    int32_t  y;
    uint32_t depth;

    if (!shape || !out_layers) {
        return;
    }
    memcpy(out_layers, shape->layers, sizeof(shape->layers));
    x = k_d4rk_cycle[frame_slot & 7u][0];
    y = k_d4rk_cycle[frame_slot & 7u][1];
    for (depth = 0u; depth < 3u; ++depth) {
        out_layers[5u - depth].sx = x;
        out_layers[5u + depth].sx = x;
        out_layers[5u - depth].sy = y;
        out_layers[5u + depth].sy = y;
        x = (2 * x + 4) & 7;
        y = (2 * y + 4) & 7;
    }
}

static uint32_t calc_full_groups(int32_t sz, int32_t sh) {
    return (uint32_t)(sz + sh + 7) / 8u;
}

static uint32_t calc_clamped_windows(int32_t sz, int32_t sh, int32_t need) {
    const uint32_t full = calc_full_groups(sz, sh);
    uint32_t       w    = (uint32_t)(need + sh + 7) / 8u;
    if (w < 1u) {
        w = 1u;
    }
    if (w > full) {
        w = full;
    }
    return w;
}

static int32_t calc_reads_extent(int32_t sz, int32_t sh, uint32_t groups, int half) {
    int32_t  last = 0;
    int32_t  w;
    int32_t  t;
    const int32_t tmax = half ? 4 : 8;

    for (w = 0; w < (int32_t)groups; ++w) {
        const int32_t origin = 8 * w - sh;
        for (t = 0; t < tmax; ++t) {
            const int32_t r = half ? d4rk_mirror(d4rk_tdiv2(origin) + t, sz / 2)
                                   : d4rk_mirror(origin + t, sz);
            if (r > last) {
                last = r;
            }
        }
    }
    return last + 1;
}

void opti_d4rk_layer_groups(const OptiD4rkShape     *shape,
                            const OptiD4rkLayerGeom  windows[OPTI_D4RK_LAYERS],
                            int                      trim,
                            uint32_t                 out_groups[OPTI_D4RK_LAYERS][2]) {
    uint32_t a;
    uint32_t i;

    if (!shape || !windows || !out_groups) {
        return;
    }
    for (a = 0u; a < 2u; ++a) {
        int32_t out_dim;
        int32_t need;
        int32_t skip[5];
        int32_t merged;
        int32_t idx;

        for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
            const int32_t sz = a ? windows[i].h : windows[i].w;
            const int32_t sh = a ? windows[i].sy : windows[i].sx;
            out_groups[i][a] = calc_full_groups(sz, sh);
        }
        if (!trim) {
            continue;
        }
        memset(skip, 0, sizeof(skip));
        out_dim = (int32_t)(a ? shape->output_h : shape->output_w);
        need    = (out_dim + 3) / 4 + 2;
        if (need > (a ? windows[10].h : windows[10].w)) {
            need = a ? windows[10].h : windows[10].w;
        }
        for (idx = 10; idx >= 6; --idx) {
            const int32_t sz = a ? windows[idx].h : windows[idx].w;
            const int32_t sh = a ? windows[idx].sy : windows[idx].sx;
            out_groups[idx][a] = calc_clamped_windows(sz, sh, need);
            skip[10 - idx]     = calc_reads_extent(sz, sh, out_groups[idx][a], 0);
            need               = calc_reads_extent(sz, sh, out_groups[idx][a], 1);
        }
        {
            const int32_t sz = a ? windows[5].h : windows[5].w;
            const int32_t sh = a ? windows[5].sy : windows[5].sx;
            out_groups[5][a] = calc_clamped_windows(sz, sh, need);
            merged           = calc_reads_extent(sz, sh, out_groups[5][a], 0);
        }
        for (idx = 4; idx >= 0; --idx) {
            const int32_t sz = a ? windows[idx].h : windows[idx].w;
            const int32_t sh = a ? windows[idx].sy : windows[idx].sx;
            const int32_t req = (skip[idx] > 2 * merged) ? skip[idx] : (2 * merged);
            out_groups[idx][a] = calc_clamped_windows(sz, sh, req);
            merged             = calc_reads_extent(sz, sh, out_groups[idx][a], 0);
        }
    }
}

uint32_t opti_d4rk_recon_table(uint32_t output_w,
                               uint32_t output_h,
                               uint32_t render_w,
                               uint32_t render_h) {
    double ratio;
    double position;
    double even;

    if (output_w == 0u || output_h == 0u || render_w == 0u || render_h == 0u) {
        return 14u;
    }
    ratio    = sqrt(((double)output_w * (double)output_h) /
                    ((double)render_w * (double)render_h));
    position = (ratio - 0.5) * (28.0 / 3.0);
    even     = 2.0 * floor(position * 0.5 + 0.5);
    if (even < 0.0) {
        even = 0.0;
    }
    if (even > 14.0) {
        even = 14.0;
    }
    return (uint32_t)even;
}

int opti_d4rk_compute_arena(uint32_t             output_w,
                            uint32_t             output_h,
                            uint64_t             ssbo_bytes,
                            OptiD4rkArenaLayout *out) {
    OptiD4rkShape sh;
    uint32_t      cur = 0u;
    uint32_t      i;
    uint32_t      ao_words   = 0u;
    uint32_t      y_words    = 0u;
    uint32_t      head_words;
    uint32_t      act_a_words;
    uint32_t      act_b_words;
    uint64_t      hist_bytes;
    uint64_t      hires_bytes;
    uint64_t      feat_bytes;
    uint64_t      w_bytes;

    if (!out || opti_d4rk_make_shape(output_w, output_h, &sh) != 0) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    /* ActA layout:
     *   [skip0 (32ch /1)] [main_b (32ch /1)] [main_a (16ch /1 == 64ch /2)] [skip1..4]
     *   head (40ch /1) aliases [main_a .. end] once dec0 MLP completes (main_a & skip1..4 are dead). */
    out->skip_off[0] = cur;
    cur = align_up_u32(cur + (uint32_t)sh.layers[0].w * (uint32_t)sh.layers[0].h * (g_opti_d4rk_channels[0] / 2u), 64u);

    out->main_b_off = cur;
    cur = align_up_u32(cur + (uint32_t)sh.layers[0].w * (uint32_t)sh.layers[0].h * (g_opti_d4rk_channels[0] / 2u), 64u);

    out->main_a_off = cur;
    {
        const uint32_t w_in = (uint32_t)sh.layers[0].w * (uint32_t)sh.layers[0].h * 8u; /* 16 ch */
        const uint32_t w_l1 = (uint32_t)sh.layers[1].w * (uint32_t)sh.layers[1].h * (g_opti_d4rk_channels[1] / 2u);
        cur = align_up_u32(cur + (w_in > w_l1 ? w_in : w_l1), 64u);
    }

    for (i = 1u; i < 5u; ++i) {
        const uint32_t sw = (uint32_t)sh.layers[i].w * (uint32_t)sh.layers[i].h * (g_opti_d4rk_channels[i] / 2u);
        out->skip_off[i] = cur;
        cur = align_up_u32(cur + sw, 64u);
    }

    out->head_off = out->main_a_off;
    head_words    = align_up_u32((uint32_t)sh.layers[0].w * (uint32_t)sh.layers[0].h * 20u, 64u); /* 40 ch */
    act_a_words   = (out->head_off + head_words > cur) ? (out->head_off + head_words) : cur;

    /* ActB layout: [ao (max per-layer H*32 ch)] [y (max per-layer C ch)] */
    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        const uint32_t toks = (uint32_t)sh.layers[i].w * (uint32_t)sh.layers[i].h;
        const uint32_t ao_w = toks * g_opti_d4rk_heads[i] * 16u;
        const uint32_t y_w  = toks * (g_opti_d4rk_channels[i] / 2u);
        if (ao_w > ao_words) {
            ao_words = ao_w;
        }
        if (y_w > y_words) {
            y_words = y_w;
        }
    }
    out->ao_off = 0u;
    out->y_off  = align_up_u32(ao_words, 64u);
    act_b_words = align_up_u32(out->y_off + y_words, 64u);

    out->act_a_bytes = align_up_u64((uint64_t)act_a_words * 4u, 4096u);
    out->act_b_bytes = align_up_u64((uint64_t)act_b_words * 4u, 4096u);
    if (out->act_a_bytes > OPTI_D4RK_MAX_SSBO_BYTES ||
        out->act_b_bytes > OPTI_D4RK_MAX_SSBO_BYTES) {
        return -2; /* Exceeds libps5vk 128 MiB maxStorageBufferRange */
    }

    hist_bytes  = align_1mib((uint64_t)output_w * (uint64_t)output_h * 8u) * 2u;
    hires_bytes = align_1mib((uint64_t)output_w * (uint64_t)output_h * 8u) * 2u;
    feat_bytes  = align_1mib((uint64_t)sh.tok_w * (uint64_t)sh.tok_h * 8u) * 2u;
    w_bytes     = align_1mib(ssbo_bytes > 0u ? ssbo_bytes : (UINT64_C(5) << 20));

    out->total_vram_bytes = hist_bytes + hires_bytes + feat_bytes +
                            align_1mib(out->act_a_bytes) +
                            align_1mib(out->act_b_bytes) +
                            w_bytes + (UINT64_C(4) << 20);
    return 0;
}

uint64_t opti_d4rk_estimate_vram_bytes(uint32_t output_w, uint32_t output_h) {
    OptiD4rkArenaLayout arena;
    const uint32_t      ow = (output_w >= 256u && output_w <= 4096u) ? output_w : 2560u;
    const uint32_t      oh = (output_h >= 256u && output_h <= 4096u) ? output_h : 1440u;
    if (opti_d4rk_compute_arena(ow, oh, 0u, &arena) != 0) {
        return UINT64_C(512) << 20;
    }
    return arena.total_vram_bytes;
}

/* =========================================================================
 * Strict D4RK0002 / D4RKP501 Validation & Selective (2i, 2i+1) Matrix Interleave
 * ========================================================================= */
static int validate_span(uint32_t offset, uint64_t elements, size_t weight_bytes) {
    if ((offset & 15u) != 0u) {
        return -1; /* Must be 16-f16 (32-byte) aligned */
    }
    if (elements > (uint64_t)(weight_bytes / 2u) ||
        (uint64_t)offset > (uint64_t)(weight_bytes / 2u) - elements) {
        return -1;
    }
    return 0;
}

static int interleave_matrix_dot2(uint16_t  *weights_f16,
                                  size_t     weight_bytes,
                                  uint32_t   offset,
                                  uint32_t   k,
                                  uint32_t   n,
                                  uint16_t **scratch_io,
                                  size_t    *scratch_cap_io) {
    const uint64_t elems = (uint64_t)k * (uint64_t)n;
    uint16_t      *dst;
    uint16_t      *src;
    uint32_t       r;
    uint32_t       col;

    if ((k & 1u) != 0u || validate_span(offset, elems, weight_bytes) != 0) {
        return -1;
    }
    if (elems > *scratch_cap_io) {
        uint16_t *grown = (uint16_t *)realloc(*scratch_io, (size_t)elems * sizeof(uint16_t));
        if (!grown) {
            return -2;
        }
        *scratch_io     = grown;
        *scratch_cap_io = (size_t)elems;
    }
    src = weights_f16 + offset;
    dst = *scratch_io;
    /* Exact d4r k_frame.cpp interleaveDot2: word [(r/2)*n + col] packs (W[2*(r/2)][col], W[2*(r/2)+1][col]) */
    for (r = 0u; r < k; ++r) {
        const uint32_t pair = r >> 1u;
        const uint32_t half = r & 1u;
        for (col = 0u; col < n; ++col) {
            dst[(pair * n + col) * 2u + half] = src[r * n + col];
        }
    }
    memcpy(src, dst, (size_t)elems * sizeof(uint16_t));
    return 0;
}

void opti_d4rk_model_free(OptiD4rkModel *m) {
    if (!m) {
        return;
    }
    free(m->ssbo_blob);
    memset(m, 0, sizeof(*m));
}

int opti_d4rk_load_from_buffers(const uint8_t *offsets_buf,
                                size_t         offsets_len,
                                const uint8_t *weights_buf,
                                size_t         weights_len,
                                const uint8_t *lut_buf,
                                size_t         lut_len,
                                OptiD4rkModel *out,
                                char          *err_buf,
                                size_t         err_cap) {
    uint32_t  count;
    uint32_t  declared_wbytes;
    uint32_t  i;
    uint32_t  j;
    uint32_t  h;
    uint32_t  ch;
    size_t    lut_byte_off;
    size_t    offsets_byte_off;
    size_t    total_bytes;
    uint8_t  *blob;
    uint16_t *w_f16;
    uint16_t *tmp_mat     = NULL;
    size_t    tmp_mat_cap = 0u;

    if (!offsets_buf || !weights_buf || !lut_buf || !out) {
        set_err(err_buf, err_cap, "d4r_k null input");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    if (offsets_len != OPTI_D4RK_OFFSETS_FILE_BYTES ||
        memcmp(offsets_buf, "D4RK0002", 8u) != 0) {
        set_err(err_buf, err_cap, "d4r_k bad D4RK0002 offsets");
        return -2;
    }
    count           = read_le32(offsets_buf + 8u);
    declared_wbytes = read_le32(offsets_buf + 12u);
    if (count != OPTI_D4RK_LAYERS || declared_wbytes == 0u ||
        (declared_wbytes & 1u) != 0u ||
        (uint64_t)declared_wbytes > OPTI_D4RK_MAX_WEIGHTS_FILE_BYTES ||
        weights_len != (size_t)declared_wbytes) {
        set_err(err_buf, err_cap, "d4r_k invalid weights size");
        return -3;
    }
    if (lut_len != OPTI_D4RK_TABLE_BYTES && lut_len != OPTI_D4RK_FULL_LUT_BYTES) {
        set_err(err_buf, err_cap, "d4r_k invalid lut.bin size");
        return -4;
    }

    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        for (j = 0u; j < OPTI_D4RK_OFFSETS_PER_LAYER; ++j) {
            const size_t pos = 16u + ((size_t)i * OPTI_D4RK_OFFSETS_PER_LAYER + (size_t)j) * 4u;
            out->offsets[i][j] = read_le32(offsets_buf + pos);
        }
    }

    /* Unified SSBO layout: [weights(256B-aligned) | lut(256B-aligned) | offsets[11][108]] */
    lut_byte_off     = (size_t)align_up_u64((uint64_t)weights_len, 256u);
    offsets_byte_off = (size_t)align_up_u64((uint64_t)(lut_byte_off + lut_len), 256u);
    total_bytes      = (size_t)align_up_u64(
        (uint64_t)(offsets_byte_off + OPTI_D4RK_LAYERS * OPTI_D4RK_OFFSETS_PER_LAYER * 4u), 256u);

    blob = (uint8_t *)calloc(1u, total_bytes);
    if (!blob) {
        set_err(err_buf, err_cap, "d4r_k host OOM");
        return -5;
    }
    memcpy(blob, weights_buf, weights_len);
    memcpy(blob + lut_byte_off, lut_buf, lut_len);
    memcpy(blob + offsets_byte_off, out->offsets, sizeof(out->offsets));

    w_f16 = (uint16_t *)(void *)blob;

    /* Validate EVERY tensor span and selectively row-pair interleave ONLY 2D weight matrices!
     * NEVER interleave biases (bo, b2, b1, embed_b, merge_b, expand_b, head_b),
     * gains (g1, g2), or [64][64] attention bias tables (slot 7 + 5*h)! */
    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        const uint32_t *ly = out->offsets[i];
        const uint32_t  c  = g_opti_d4rk_channels[i];
        const uint32_t  nh = g_opti_d4rk_heads[i];

        /* Slots 0..3: g1, bo, g2, b2 (16 * C f16 each; NOT interleaved) */
        for (j = 0u; j < 4u; ++j) {
            if (validate_span(ly[j], (uint64_t)16u * c, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad gain/bias span");
                return -6;
            }
        }

        /* Per-head slots: Q, K, V [C x 32], table [64 x 64] (NOT interleaved), W_o [32 x C] */
        for (h = 0u; h < nh; ++h) {
            for (j = 0u; j < 3u; ++j) {
                if (interleave_matrix_dot2(w_f16, weights_len, ly[4u + 5u * h + j],
                                           c, 32u, &tmp_mat, &tmp_mat_cap) != 0) {
                    free(tmp_mat);
                    free(blob);
                    set_err(err_buf, err_cap, "d4r_k bad qkv span");
                    return -6;
                }
            }
            if (validate_span(ly[7u + 5u * h], 4096u, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad attn table span");
                return -6;
            }
            if (interleave_matrix_dot2(w_f16, weights_len, ly[8u + 5u * h],
                                       32u, c, &tmp_mat, &tmp_mat_cap) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad wo span");
                return -6;
            }
        }

        /* MLP chunks (C / 8): W1 [C x 32], b1 [16 x 32] (NOT interleaved), W2 [32 x C] */
        for (ch = 0u; ch < c / 8u; ++ch) {
            if (interleave_matrix_dot2(w_f16, weights_len, ly[44u + 3u * ch],
                                       c, 32u, &tmp_mat, &tmp_mat_cap) != 0 ||
                validate_span(ly[45u + 3u * ch], 512u, weights_len) != 0 ||
                interleave_matrix_dot2(w_f16, weights_len, ly[46u + 3u * ch],
                                       32u, c, &tmp_mat, &tmp_mat_cap) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad mlp span");
                return -6;
            }
        }

        /* Layer-specific pre/post tensors */
        if (i < 5u) {
            const uint32_t mn = align_up_u32(g_opti_d4rk_merged[i], 16u);
            if (interleave_matrix_dot2(w_f16, weights_len, ly[104], 4u * c, mn,
                                       &tmp_mat, &tmp_mat_cap) != 0 ||
                validate_span(ly[105], (uint64_t)16u * mn, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad merge span");
                return -6;
            }
        }
        if (i >= 6u) {
            const uint32_t cl = g_opti_d4rk_channels[i - 1u];
            if (interleave_matrix_dot2(w_f16, weights_len, ly[104], cl, 4u * c,
                                       &tmp_mat, &tmp_mat_cap) != 0 ||
                validate_span(ly[105], (uint64_t)16u * 4u * c, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad expand span");
                return -6;
            }
        }
        if (i == 0u) {
            if (interleave_matrix_dot2(w_f16, weights_len, ly[106], 16u, c,
                                       &tmp_mat, &tmp_mat_cap) != 0 ||
                validate_span(ly[107], (uint64_t)16u * c, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad embed span");
                return -6;
            }
        }
        if (i == 10u) {
            if (interleave_matrix_dot2(w_f16, weights_len, ly[106], c, 48u,
                                       &tmp_mat, &tmp_mat_cap) != 0 ||
                validate_span(ly[107], (uint64_t)16u * 48u, weights_len) != 0) {
                free(tmp_mat);
                free(blob);
                set_err(err_buf, err_cap, "d4r_k bad head span");
                return -6;
            }
        }
    }

    free(tmp_mat);
    out->ssbo_blob        = blob;
    out->ssbo_bytes       = total_bytes;
    out->weights_bytes    = (uint32_t)weights_len;
    out->lut_bytes        = (uint32_t)lut_len;
    out->lut_word_off     = (uint32_t)(lut_byte_off / 4u);
    out->lut_table_count  = (lut_len == OPTI_D4RK_FULL_LUT_BYTES) ? OPTI_D4RK_TABLE_COUNT : 1u;
    out->offsets_word_off = (uint32_t)(offsets_byte_off / 4u);
    return 0;
}

static int file_has_magic(const char *path, const char magic[8]) {
    FILE   *f;
    uint8_t hdr[8];
    if (!path || !magic) {
        return 0;
    }
    f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    if (fread(hdr, 1u, 8u, f) != 8u) {
        fclose(f);
        return 0;
    }
    fclose(f);
    return (memcmp(hdr, magic, 8u) == 0) ? 1 : 0;
}

int opti_d4rk_dir_has_model(const char *pack_dir) {
    char        p_off[576];
    char        p_w[576];
    char        p_lut[576];
    struct stat sb;

    if (!pack_dir || !pack_dir[0]) {
        return 0;
    }
    if (snprintf(p_w, sizeof(p_w), "%s/weights.bin", pack_dir) < (int)sizeof(p_w) &&
        file_has_magic(p_w, "D4RKP501")) {
        return 1;
    }
    if (snprintf(p_off, sizeof(p_off), "%s/offsets.bin", pack_dir) < (int)sizeof(p_off) &&
        snprintf(p_w, sizeof(p_w), "%s/weights.bin", pack_dir) < (int)sizeof(p_w) &&
        snprintf(p_lut, sizeof(p_lut), "%s/lut.bin", pack_dir) < (int)sizeof(p_lut) &&
        stat(p_off, &sb) == 0 && sb.st_size == (off_t)OPTI_D4RK_OFFSETS_FILE_BYTES &&
        stat(p_w, &sb) == 0 && sb.st_size > 0 &&
        stat(p_lut, &sb) == 0 &&
        (sb.st_size == (off_t)OPTI_D4RK_TABLE_BYTES || sb.st_size == (off_t)OPTI_D4RK_FULL_LUT_BYTES) &&
        file_has_magic(p_off, "D4RK0002")) {
        return 1;
    }
    return 0;
}

int opti_d4rk_load_pack_dir(const char    *pack_dir,
                            OptiD4rkModel *out,
                            char          *err_buf,
                            size_t         err_cap) {
    char     p_off[576];
    char     p_w[576];
    char     p_lut[576];
    uint8_t *w_raw   = NULL;
    size_t   w_len   = 0u;
    uint8_t *off_raw = NULL;
    size_t   off_len = 0u;
    uint8_t *lut_raw = NULL;
    size_t   lut_len = 0u;
    int      rc;

    if (!pack_dir || !pack_dir[0] || !out) {
        set_err(err_buf, err_cap, "d4r_k bad pack dir");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    if (snprintf(p_w, sizeof(p_w), "%s/weights.bin", pack_dir) >= (int)sizeof(p_w)) {
        set_err(err_buf, err_cap, "d4r_k path too long");
        return -1;
    }

    /* Mode 1: Single packed D4RKP501 weights.bin (browser Pack Manager 2-file format) */
    if (file_has_magic(p_w, "D4RKP501")) {
        uint32_t ob;
        uint32_t wb;
        uint32_t lb;
        size_t   w_off;
        size_t   l_off;

        w_raw = read_file_bounded(p_w, (size_t)OPTI_D4RK_MAX_WEIGHTS_FILE_BYTES, &w_len);
        if (!w_raw || w_len < OPTI_D4RK_PACK_HDR_BYTES) {
            free(w_raw);
            set_err(err_buf, err_cap, "d4r_k truncated D4RKP501");
            return -2;
        }
        ob    = read_le32(w_raw + 8u);
        wb    = read_le32(w_raw + 12u);
        lb    = read_le32(w_raw + 16u);
        w_off = (size_t)align_up_u64((uint64_t)OPTI_D4RK_PACK_HDR_BYTES + (uint64_t)ob, 256u);
        l_off = (size_t)align_up_u64((uint64_t)w_off + (uint64_t)wb, 256u);
        if (ob != OPTI_D4RK_OFFSETS_FILE_BYTES || wb == 0u ||
            (lb != OPTI_D4RK_TABLE_BYTES && lb != OPTI_D4RK_FULL_LUT_BYTES) ||
            w_off > w_len || wb > w_len - w_off ||
            l_off > w_len || lb > w_len - l_off) {
            free(w_raw);
            set_err(err_buf, err_cap, "d4r_k corrupt D4RKP501 bounds");
            return -3;
        }
        rc = opti_d4rk_load_from_buffers(w_raw + OPTI_D4RK_PACK_HDR_BYTES, ob,
                                         w_raw + w_off, wb,
                                         w_raw + l_off, lb,
                                         out, err_buf, err_cap);
        free(w_raw);
        if (rc == 0) {
            out->from_packed_bin = 1u;
        }
        return rc;
    }

    /* Mode 2: Raw d4r compile_k.py output (offsets.bin + weights.bin + lut.bin) */
    if (snprintf(p_off, sizeof(p_off), "%s/offsets.bin", pack_dir) >= (int)sizeof(p_off) ||
        snprintf(p_lut, sizeof(p_lut), "%s/lut.bin", pack_dir) >= (int)sizeof(p_lut)) {
        set_err(err_buf, err_cap, "d4r_k path too long");
        return -1;
    }
    off_raw = read_file_bounded(p_off, OPTI_D4RK_OFFSETS_FILE_BYTES + 64u, &off_len);
    if (!off_raw) {
        set_err(err_buf, err_cap, "d4r_k missing offsets.bin");
        return -2;
    }
    w_raw = read_file_bounded(p_w, (size_t)OPTI_D4RK_MAX_WEIGHTS_FILE_BYTES, &w_len);
    if (!w_raw) {
        free(off_raw);
        set_err(err_buf, err_cap, "d4r_k missing weights.bin");
        return -2;
    }
    lut_raw = read_file_bounded(p_lut, OPTI_D4RK_FULL_LUT_BYTES + 64u, &lut_len);
    if (!lut_raw) {
        free(off_raw);
        free(w_raw);
        set_err(err_buf, err_cap, "d4r_k missing lut.bin");
        return -2;
    }

    rc = opti_d4rk_load_from_buffers(off_raw, off_len, w_raw, w_len, lut_raw, lut_len,
                                     out, err_buf, err_cap);
    free(off_raw);
    free(w_raw);
    free(lut_raw);
    return rc;
}

/* =========================================================================
 * 45-Step Preset K Network Dispatch Plan (11 Layers, Ring Slot 0..7)
 * ========================================================================= */
static uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v < lo) { return lo; }
    if (v > hi) { return hi; }
    return v;
}

static uint32_t active_dim_from_groups(int32_t dim, int32_t shift, uint32_t groups) {
    int32_t end = (int32_t)(groups * 8u) - shift;
    if (end < 1) {
        end = 1;
    }
    if (end > dim) {
        end = dim;
    }
    return (uint32_t)end;
}

uint32_t opti_d4rk_build_net_plan(const OptiD4rkShape       *shape,
                                  const OptiD4rkArenaLayout *arena,
                                  uint32_t                   offsets_word_off,
                                  uint32_t                   ring_slot,
                                  OptiD4rkDispatchItem       out_items[48]) {
    OptiD4rkLayerGeom wins[OPTI_D4RK_LAYERS];
    uint32_t          groups[OPTI_D4RK_LAYERS][2];
    uint32_t          n = 0u;
    uint32_t          i;

    if (!shape || !arena || !out_items) {
        return 0u;
    }
    opti_d4rk_make_windows(shape, ring_slot & 7u, wins);
    opti_d4rk_layer_groups(shape, wins, 1, groups);

    for (i = 0u; i < OPTI_D4RK_LAYERS; ++i) {
        const uint32_t w   = (uint32_t)wins[i].w;
        const uint32_t h   = (uint32_t)wins[i].h;
        const int32_t  sx  = wins[i].sx;
        const int32_t  sy  = wins[i].sy;
        const uint32_t c   = g_opti_d4rk_channels[i];
        const uint32_t nh  = g_opti_d4rk_heads[i];
        const uint32_t gwx = groups[i][0];
        const uint32_t gwy = groups[i][1];
        const uint32_t act_w = active_dim_from_groups(wins[i].w, sx, gwx);
        const uint32_t act_h = active_dim_from_groups(wins[i].h, sy, gwy);
        const uint32_t act_toks = act_w * act_h;
        const uint32_t act_wh   = ((act_h & 0xFFFFu) << 16u) | (act_w & 0xFFFFu);
        const uint32_t flat_gx  = (act_toks + 63u) / 64u;
        uint32_t       x0_off;
        uint32_t       mlp_dst_off;

        /* Determine exact non-overlapping ActA offsets for layer i */
        if (i == 0u) {
            /* enc0: Embed(main_a -> main_b), MLP -> skip[0], Merge(skip[0] -> main_a) */
            x0_off      = arena->main_b_off;
            mlp_dst_off = arena->skip_off[0];
        } else if (i < 5u) {
            /* enc1..enc4: x0 alternates main_a (odd) / main_b (even), MLP -> skip[i] */
            x0_off      = (i & 1u) ? arena->main_a_off : arena->main_b_off;
            mlp_dst_off = arena->skip_off[i];
        } else if (i == 5u) {
            /* dec5 bottleneck: x0 in main_a -> MLP -> main_b */
            x0_off      = arena->main_a_off;
            mlp_dst_off = arena->main_b_off;
        } else if (i < 9u) {
            /* dec4..dec2: Expand(main_b + skip[10-i] -> main_a), MLP -> main_b */
            x0_off      = arena->main_a_off;
            mlp_dst_off = arena->main_b_off;
        } else if (i == 9u) {
            /* dec1: Expand(main_b + skip[1] -> main_a), MLP -> skip[1] (now dead) */
            x0_off      = arena->main_a_off;
            mlp_dst_off = arena->skip_off[1];
        } else {
            /* dec0: Expand(skip[1] + skip[0] -> main_b), MLP -> skip[0], Head -> head_off */
            x0_off      = arena->main_b_off;
            mlp_dst_off = arena->skip_off[0];
        }

        /* 1. Optional Pre-Pass: enc0 Embed or dec4..dec0 Expand+Skip */
        if (i == 0u) {
            OptiD4rkDispatchItem *it = &out_items[n++];
            memset(it, 0, sizeof(*it));
            it->shader_id           = 1u;
            it->gx                  = flat_gx;
            it->gy                  = 16u; /* Lanes per pre/post token. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PP_EMBED;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.x_dim            = 16u;
            it->pc.src_off          = arena->main_a_off;
            it->pc.dst_off          = x0_off;
            it->pc.active_wh        = act_wh;
        } else if (i >= 6u) {
            OptiD4rkDispatchItem *it = &out_items[n++];
            const uint32_t        enc_idx = 10u - i;
            const uint32_t        lo_src  = (i == 10u) ? arena->skip_off[1] : arena->main_b_off;
            memset(it, 0, sizeof(*it));
            it->shader_id           = 1u;
            it->gx                  = flat_gx;
            it->gy                  = 16u; /* Lanes per pre/post token. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PP_EXPAND_SKP;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.x_dim            = g_opti_d4rk_channels[i - 1u];
            it->pc.src_off          = lo_src;
            it->pc.dst_off          = x0_off;
            it->pc.skip_off         = arena->skip_off[enc_idx];
            it->pc.active_wh        = act_wh;
        }

        /* 2. Attention Pass: 1 WG = 8x8 window x 1 head (gz = nh), POSATTN fast path on enc0/enc1/dec0 */
        {
            OptiD4rkDispatchItem *it = &out_items[n++];
            memset(it, 0, sizeof(*it));
            it->shader_id           = 2u;
            it->gx                  = gwx;
            it->gy                  = gwy;
            it->gz                  = nh;
            it->pc.layer_idx        = i;
            it->pc.mode             = (uint32_t)g_opti_d4rk_posattn[i];
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.sx               = sx;
            it->pc.sy               = sy;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.src_off          = x0_off;
            it->pc.ao_off           = arena->ao_off;
            it->pc.active_wh        = act_wh;
        }

        /* 3. Attention Out Projection + Residual x0 -> ActB[y_off] */
        {
            OptiD4rkDispatchItem *it = &out_items[n++];
            memset(it, 0, sizeof(*it));
            it->shader_id           = 3u;
            it->gx                  = flat_gx;
            it->gy                  = 16u; /* Four tokens per group, 64 per X tile. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PM_OUT_PROJ;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.src_off          = x0_off;
            it->pc.ao_off           = arena->ao_off;
            it->pc.y_off            = arena->y_off;
            it->pc.active_wh        = act_wh;
        }

        /* 4. Fused Chunked MLP (256 B LDS, NO Norm2 before MLP) -> ActA[mlp_dst_off] */
        {
            OptiD4rkDispatchItem *it = &out_items[n++];
            memset(it, 0, sizeof(*it));
            it->shader_id           = 3u;
            it->gx                  = flat_gx;
            it->gy                  = 16u; /* Four tokens per group, 64 per X tile. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PM_CHUNK_MLP;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.dst_off          = mlp_dst_off;
            it->pc.y_off            = arena->y_off;
            it->pc.active_wh        = act_wh;
        }

        /* 5. Optional Post-Pass: enc0..enc4 Patch Merge or dec0 40-ch Head */
        if (i < 5u) {
            OptiD4rkDispatchItem *it    = &out_items[n++];
            const uint32_t        mw    = w / 2u;
            const uint32_t        mh    = h / 2u;
            const uint32_t        m_aw  = clamp_u32(act_w / 2u, 1u, mw);
            const uint32_t        m_ah  = clamp_u32(act_h / 2u, 1u, mh);
            const uint32_t        m_dst = (i & 1u) ? arena->main_b_off : arena->main_a_off;
            memset(it, 0, sizeof(*it));
            it->shader_id           = 1u;
            it->gx                  = (m_aw * m_ah + 63u) / 64u;
            it->gy                  = 16u; /* Lanes per pre/post token. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PP_MERGE;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = mw;
            it->pc.h                = mh;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.x_dim            = g_opti_d4rk_merged[i];
            it->pc.src_off          = mlp_dst_off;
            it->pc.dst_off          = m_dst;
            it->pc.active_wh        = ((m_ah & 0xFFFFu) << 16u) | (m_aw & 0xFFFFu);
        } else if (i == 10u) {
            OptiD4rkDispatchItem *it = &out_items[n++];
            memset(it, 0, sizeof(*it));
            it->shader_id           = 1u;
            it->gx                  = flat_gx;
            it->gy                  = 16u; /* Lanes per pre/post token. */
            it->gz                  = 1u;
            it->pc.layer_idx        = i;
            it->pc.mode             = OPTI_D4RK_PP_HEAD;
            it->pc.offsets_word_off = offsets_word_off;
            it->pc.w                = w;
            it->pc.h                = h;
            it->pc.c_dim            = c;
            it->pc.heads            = nh;
            it->pc.x_dim            = 40u;
            it->pc.src_off          = mlp_dst_off;
            it->pc.dst_off          = arena->head_off;
            it->pc.active_wh        = act_wh;
        }
    }
    return n;
}
