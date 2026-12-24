/*
 * SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 countervolts and the d4r contributors
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Pure C11 Preset K (countervolts/d4r) RDNA2 Vulkan 1.1 inference engine
 * metadata, D4RK0002 / D4RKP501 BYO pack validator, selective (2i, 2i+1)
 * matrix-only row-pair interleaver, trimmed window scheduler (Cycle[8][2] +
 * kLayerGroups), dynamic reconstruction-table selector, and liveness-packed
 * ActA/ActB (<= 128 MiB) VRAM planner for PS5 libps5vk.
 *
 * ZERO proprietary NVIDIA binaries, weights, or LUT tables are bundled.
 */

#ifndef OPTI_D4RK_ENGINE_H
#define OPTI_D4RK_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_D4RK_LAYERS             11u
#define OPTI_D4RK_OFFSETS_PER_LAYER  108u
#define OPTI_D4RK_OFFSETS_FILE_BYTES (16u + OPTI_D4RK_LAYERS * OPTI_D4RK_OFFSETS_PER_LAYER * 4u)
#define OPTI_D4RK_TABLE_BYTES        32768u
#define OPTI_D4RK_TABLE_COUNT        16u
#define OPTI_D4RK_FULL_LUT_BYTES     (OPTI_D4RK_TABLE_BYTES * OPTI_D4RK_TABLE_COUNT)
#define OPTI_D4RK_PACK_HDR_BYTES     32u
#define OPTI_D4RK_MAX_SSBO_BYTES     (UINT64_C(128) << 20) /* libps5vk maxStorageBufferRange */
#define OPTI_D4RK_DISPATCH_COUNT     50u                   /* 1 exp + 1 in + 45 net + 3 out */

/* Pre/Post shader modes (opti_d4rk_pre_post.comp) */
#define OPTI_D4RK_PP_EMBED      0u /* enc0: 16 -> 32 + ReLU */
#define OPTI_D4RK_PP_EXPAND_SKP 1u /* dec4..dec0: X -> 4C + skip */
#define OPTI_D4RK_PP_MERGE      2u /* enc0..enc4: 4C -> KMerged */
#define OPTI_D4RK_PP_HEAD       3u /* dec0: 32 -> 40 (weights have 48 cols) */

/* Proj/MLP shader modes (opti_d4rk_proj_mlp.comp) */
#define OPTI_D4RK_PM_OUT_PROJ   0u /* y = bo + sum_h (ao[h] @ W_o[h]) + x0 -> ActB[y] */
#define OPTI_D4RK_PM_CHUNK_MLP  1u /* out = y + b2 + sum_ch gelu(y@W1+b1)@W2 -> ActA[dst] */

typedef struct OptiD4rkLayerGeom {
    int32_t w;
    int32_t h;
    int32_t sx;
    int32_t sy;
} OptiD4rkLayerGeom;

typedef struct OptiD4rkShape {
    uint32_t          output_w;
    uint32_t          output_h;
    uint32_t          tok_w;
    uint32_t          tok_h;
    OptiD4rkLayerGeom layers[OPTI_D4RK_LAYERS];
} OptiD4rkShape;

/*
 * Liveness-packed ActA / ActB uint32-word (4-byte packed FP16x2) layout.
 * Strictly <= 128 MiB per SSBO even at 4K (ActA ~103.6 MiB, ActB ~95.6 MiB).
 */
typedef struct OptiD4rkArenaLayout {
    uint32_t skip_off[5]; /* ActA offsets for enc0..enc4 skips */
    uint32_t main_b_off;  /* ActA offset for 32ch full-res / ping-pong B */
    uint32_t main_a_off;  /* ActA offset for input / ping-pong A */
    uint32_t head_off;    /* ActA offset for dec0 40ch head (aliases dead main_a+skip1..4) */
    uint32_t ao_off;      /* ActB offset for per-head attention output */
    uint32_t y_off;       /* ActB offset for post-attention residual y */
    uint64_t act_a_bytes;
    uint64_t act_b_bytes;
    uint64_t total_vram_bytes;
} OptiD4rkArenaLayout;

/* Validated CPU-side Preset K model ready for unified Weights+LUT+Offsets SSBO upload */
typedef struct OptiD4rkModel {
    uint32_t  offsets[OPTI_D4RK_LAYERS][OPTI_D4RK_OFFSETS_PER_LAYER];
    uint8_t  *ssbo_blob;        /* Unified [weights(dot2) | pad256 | lut | pad256 | offsets] */
    size_t    ssbo_bytes;
    uint32_t  weights_bytes;
    uint32_t  lut_bytes;
    uint32_t  lut_word_off;     /* uint32 word offset of LUT inside ssbo_blob */
    uint32_t  lut_table_count;  /* 1 or 16 */
    uint32_t  offsets_word_off; /* uint32 word offset of offsets[11][108] inside ssbo_blob */
    uint8_t   from_packed_bin;  /* 1 = loaded from D4RKP501 weights.bin, 0 = raw d4r dir */
    uint8_t   _pad[3];
} OptiD4rkModel;

/* 64-byte (16 uint32) push constant for opti_d4rk_input, opti_d4rk_reconstruct, opti_d4rk_tokfeat */
typedef struct OptiD4rkStagePush {
    uint32_t tok_w;
    uint32_t tok_h;
    uint32_t buf_off;         /* main_a_off (input) or head_off (reconstruct / tokfeat) */
    uint32_t lut_word_off;    /* uint32 word offset of LUT inside buf_w */
    uint32_t lut_table_count; /* 1 or 16 */
    uint32_t flags;           /* bit 0: single-table clamp */
    float    sharpness;       /* default 1.37f (d4r k_frame.h) */
    uint32_t _pad[9];
} OptiD4rkStagePush;

/* 64-byte (16 uint32) push constant for opti_d4rk_pre_post, opti_d4rk_attn, opti_d4rk_proj_mlp */
typedef struct OptiD4rkNetPush {
    uint32_t layer_idx;        /* 0..10 */
    uint32_t mode;             /* PP_* or PM_* or posattn (0/1) */
    uint32_t offsets_word_off; /* uint32 word offset of offsets[11][108] in buf_w */
    uint32_t w;                /* layer token width */
    uint32_t h;                /* layer token height */
    int32_t  sx;               /* window shift X (0..7) */
    int32_t  sy;               /* window shift Y (0..7) */
    uint32_t c_dim;            /* KChannels[layer] */
    uint32_t heads;            /* KHeads[layer] */
    uint32_t x_dim;            /* KMerged[layer] (enc) or KChannels[layer-1] (dec) */
    uint32_t src_off;          /* ActA word offset of input / x0 */
    uint32_t dst_off;          /* ActA word offset of output */
    uint32_t skip_off;         /* ActA word offset of skip tensor (expand) */
    uint32_t ao_off;           /* ActB word offset of attention outputs */
    uint32_t y_off;            /* ActB word offset of residual stream y */
    uint32_t active_wh;        /* low16: active_w, high16: active_h (trimmed token bounds) */
} OptiD4rkNetPush;

/* Layer metadata tables (exact d4r Preset K shapes) */
extern const uint32_t g_opti_d4rk_channels[OPTI_D4RK_LAYERS];
extern const uint32_t g_opti_d4rk_heads[OPTI_D4RK_LAYERS];
extern const uint32_t g_opti_d4rk_merged[5];
extern const uint8_t  g_opti_d4rk_posattn[OPTI_D4RK_LAYERS];

/* Geometry, schedule, trimming, reconstruction table, and VRAM layout */
int      opti_d4rk_make_shape(uint32_t output_w, uint32_t output_h, OptiD4rkShape *out);
void     opti_d4rk_make_windows(const OptiD4rkShape *shape,
                                uint32_t             frame_slot,
                                OptiD4rkLayerGeom    out_layers[OPTI_D4RK_LAYERS]);
void     opti_d4rk_layer_groups(const OptiD4rkShape     *shape,
                                const OptiD4rkLayerGeom  windows[OPTI_D4RK_LAYERS],
                                int                      trim,
                                uint32_t                 out_groups[OPTI_D4RK_LAYERS][2]);
uint32_t opti_d4rk_recon_table(uint32_t output_w,
                               uint32_t output_h,
                               uint32_t render_w,
                               uint32_t render_h);
int      opti_d4rk_compute_arena(uint32_t             output_w,
                                 uint32_t             output_h,
                                 uint64_t             ssbo_bytes,
                                 OptiD4rkArenaLayout *out);
uint64_t opti_d4rk_estimate_vram_bytes(uint32_t output_w, uint32_t output_h);

/* Detection, validation, selective row-pair (2i, 2i+1) matrix interleave, and cleanup */
int  opti_d4rk_dir_has_model(const char *pack_dir);
int  opti_d4rk_load_from_buffers(const uint8_t *offsets_buf,
                                 size_t         offsets_len,
                                 const uint8_t *weights_buf,
                                 size_t         weights_len,
                                 const uint8_t *lut_buf,
                                 size_t         lut_len,
                                 OptiD4rkModel *out,
                                 char          *err_buf,
                                 size_t         err_cap);
int  opti_d4rk_load_pack_dir(const char    *pack_dir,
                             OptiD4rkModel *out,
                             char          *err_buf,
                             size_t         err_cap);
void opti_d4rk_model_free(OptiD4rkModel *m);

/* Builds the 45-step network dispatch plan for a given ring slot (0..7) */
typedef struct OptiD4rkDispatchItem {
    uint32_t        shader_id; /* 1=pre_post, 2=attn, 3=proj_mlp */
    uint32_t        gx;
    uint32_t        gy;
    uint32_t        gz;
    OptiD4rkNetPush pc;
} OptiD4rkDispatchItem;

uint32_t opti_d4rk_build_net_plan(const OptiD4rkShape       *shape,
                                  const OptiD4rkArenaLayout *arena,
                                  uint32_t                   offsets_word_off,
                                  uint32_t                   ring_slot,
                                  OptiD4rkDispatchItem       out_items[48]);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_D4RK_ENGINE_H */
