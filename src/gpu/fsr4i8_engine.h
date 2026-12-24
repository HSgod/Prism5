/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room C11 Vulkan 1.1 / Wave32 FP16-PkFMA inference engine metadata,
 * FSR4P501 BYO pack validator, bit-exact INT8 -> FP16(w/128) weight expander,
 * 14-pass liveness-packed scratch arena planner (<= 128 MiB single SSBO cap),
 * and Wave32 dispatch schedule builder for AMD FSR 4 INT8 (fsr4_model_v07_i8).
 *
 * ZERO AMD weights, initializers.bin, or raw HLSL blobs are bundled.
 */

#ifndef OPTI_FSR4I8_ENGINE_H
#define OPTI_FSR4I8_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPTI_FSR4I8_MAGIC             "FSR4P501"
#define OPTI_FSR4I8_VERSION           1u
#define OPTI_FSR4I8_PASS_COUNT        14u
#define OPTI_FSR4I8_SHADER_COUNT      6u

/* Exact FSR4P501 binary pack layout (131,936 bytes total) */
#define OPTI_FSR4I8_PACK_HDR_BYTES    64u
#define OPTI_FSR4I8_PASS_META_BYTES   128u
#define OPTI_FSR4I8_PASS_TABLE_OFF    64u
#define OPTI_FSR4I8_PASS_TABLE_BYTES  (OPTI_FSR4I8_PASS_COUNT * OPTI_FSR4I8_PASS_META_BYTES) /* 1792 B */
#define OPTI_FSR4I8_P0_FP16_OFF       1856u
#define OPTI_FSR4I8_P0_FP16_BYTES     1024u   /* 2*2*8*16 * 2 B */
#define OPTI_FSR4I8_I8_WEIGHTS_OFF    2880u
#define OPTI_FSR4I8_I8_WEIGHTS_BYTES  122880u /* P1..P13 canonical INT8 weights */
#define OPTI_FSR4I8_BIASES_F32_OFF    125760u
#define OPTI_FSR4I8_BIASES_F32_BYTES  6176u   /* 1544 FP32 biases * 4 B */
#define OPTI_FSR4I8_PACK_TOTAL_BYTES  131936u /* 64 + 1792 + 1024 + 122880 + 6176 */

/* Unified GPU weights+biases SSBO layout (252,960 B = 247.0 KiB, fits in RDNA2 L2; 16-byte aligned for uvec4) */
#define OPTI_FSR4I8_SSBO_P0_WORD_OFF   0u     /* 256 u32 words = 64 uvec4 (1,024 B P0 FP16 weights) */
#define OPTI_FSR4I8_SSBO_FP16_WORD_OFF 256u   /* 61,440 u32 words = 15,360 uvec4 (245,760 B P1..P13 FP16(i8/128)) */
#define OPTI_FSR4I8_SSBO_BIAS_WORD_OFF 61696u /* 1,544 u32 words = 386 uvec4 (6,176 B FP32 biases) */
#define OPTI_FSR4I8_SSBO_TOTAL_WORDS   63240u
#define OPTI_FSR4I8_SSBO_TOTAL_UVEC4   (OPTI_FSR4I8_SSBO_TOTAL_WORDS / 4u) /* 15,810 uvec4 */
#define OPTI_FSR4I8_SSBO_TOTAL_BYTES   (OPTI_FSR4I8_SSBO_TOTAL_WORDS * 4u) /* 252,960 B */
#define OPTI_FSR4I8_MAX_SSBO_BYTES     (UINT64_C(128) << 20) /* libps5vk maxStorageBufferRange */

/* Shader / op kind indices */
#define OPTI_FSR4I8_OP_PRE       0u /* opti_fsr4i8_pre.comp      (P0) */
#define OPTI_FSR4I8_OP_CNB       1u /* opti_fsr4i8_cnb.comp      (P1, P2, P12) */
#define OPTI_FSR4I8_OP_CONV2S2   2u /* opti_fsr4i8_conv2s2.comp  (P3, P6) */
#define OPTI_FSR4I8_OP_FNB       3u /* opti_fsr4i8_fnb.comp      (P4, P5, P7, P8, P10) */
#define OPTI_FSR4I8_OP_FNB_CT2D  4u /* opti_fsr4i8_fnb_ct2d.comp (P9, P11) */
#define OPTI_FSR4I8_OP_POST      5u /* opti_fsr4i8_post.comp     (P13) */

/* Pass metadata flags */
#define OPTI_FSR4I8_PF_DUAL_IN         (1u << 0)
#define OPTI_FSR4I8_PF_DUAL_OUT        (1u << 1)
#define OPTI_FSR4I8_PF_SKIP_ADD        (1u << 2)
/* Push-constant flags bit 21: set ONLY when opti_rcas.comp is recorded in the same PM4 block */
#define OPTI_FSR4I8_PC_FLAG_RCAS_PIPE  (1u << 21)

/* Header flags & preset IDs */
#define OPTI_FSR4I8_HDR_FLAG_SYNTH     (1u << 0)
#define OPTI_FSR4I8_PRESET_QUALITY     0u
#define OPTI_FSR4I8_PRESET_BALANCED    1u
#define OPTI_FSR4I8_PRESET_PERFORMANCE 2u
#define OPTI_FSR4I8_PRESET_NATIVE      3u
#define OPTI_FSR4I8_PRESET_DRS         4u
#define OPTI_FSR4I8_PRESET_ULTRA_PERF  5u
#define OPTI_FSR4I8_PRESET_SYNTH       0xFFu

/* 64-byte little-endian pack header (offset 0..63) */
typedef struct OptiFsr4i8PackHeader {
    char     magic[8];          /* "FSR4P501" */
    uint32_t version;           /* 1u */
    uint32_t pass_count;        /* 14u */
    uint32_t preset_id;         /* OPTI_FSR4I8_PRESET_* */
    uint32_t flags;             /* OPTI_FSR4I8_HDR_FLAG_* */
    uint32_t total_bytes;       /* 131936u */
    uint32_t pass_table_off;    /* 64u */
    uint32_t pass_table_bytes;  /* 1792u */
    uint32_t p0_fp16_off;       /* 1856u */
    uint32_t p0_fp16_bytes;     /* 1024u */
    uint32_t i8_weights_off;    /* 2880u */
    uint32_t i8_weights_bytes;  /* 122880u */
    uint32_t biases_f32_off;    /* 125760u */
    uint32_t biases_f32_bytes;  /* 6176u */
    uint32_t payload_fnv1a;     /* FNV-1a 32-bit over bytes [64..131936) */
} OptiFsr4i8PackHeader;

/* 128-byte per-pass descriptor (14 entries at [64..1856)) */
typedef struct OptiFsr4i8PassMeta {
    uint32_t pass_idx;       /* 0..13 */
    uint32_t op_kind;        /* OPTI_FSR4I8_OP_* */
    uint16_t c_in;           /* 7/16/32/64 */
    uint16_t c_out;          /* 8/16/32/64 */
    uint16_t groups;         /* 1 or 2 */
    uint16_t flags;          /* OPTI_FSR4I8_PF_* */
    uint32_t w_off[4];       /* byte offset in i8_weights (or p0_fp16 for P0) */
    uint32_t w_bytes[4];     /* byte size of each weight tensor */
    uint32_t b_off[4];       /* byte offset in biases_f32 */
    uint16_t b_count[4];     /* FP32 float count of each bias tensor */
    float    w_scale[4];     /* quantizationScale for weight tensors 0..3 */
    float    act_scale[6];   /* pass activation quantization scales */
    float    skip_scale;     /* skip tensor quantization scale (P9, P11) */
    uint32_t _pad[3];        /* reserved (0u) */
} OptiFsr4i8PassMeta;

/* 112-byte (28-dword) push constants shared by all 6 Wave32 compute shaders (<= 128 B cap) */
typedef struct OptiFsr4i8Push {
    uint32_t in_w;       /* input tensor width */
    uint32_t in_h;       /* input tensor height */
    uint32_t out_w;      /* output tensor width */
    uint32_t out_h;      /* output tensor height */
    uint32_t src_w_off;  /* scratch uvec4 (16-byte) index of input tensor */
    uint32_t dst_w_off;  /* scratch uvec4 (16-byte) index of output tensor */
    uint32_t skip_w_off; /* scratch uvec4 (16-byte) index of skip tensor (P9, P11) */
    uint32_t flags;      /* bits 0..7=c_in, 8..15=c_out, 16..19=groups, 20=dual_out */
    uint32_t w_off[4];   /* FP16 weight uvec4 (16-byte) indices inside weights SSBO */
    uint32_t b_off[4];   /* FP32 bias uvec4 (16-byte) indices inside weights SSBO */
    float    s_mul[4];   /* precomputed dot scales (128.0f * s_in * s_w; w stored as w_i8/128, a as fp16(a_i8)) */
    float    s_aux[6];   /* precomputed reciprocal requant & residual scales */
    float    s_extra[2]; /* [s_in1, skip_scale] for FNB_CT2D */
} OptiFsr4i8Push;

/* Exact zero-overlap 14-pass scratch arena layout (peak = 40 * L1 bytes, <= 128 MiB @ 4K) */
typedef struct OptiFsr4i8ArenaLayout {
    uint32_t output_w;
    uint32_t output_h;
    uint32_t w_pad;      /* (output_w + 7) & ~7 */
    uint32_t h_pad;      /* (output_h + 7) & ~7 */
    uint32_t w1;         /* w_pad / 2 */
    uint32_t h1;         /* h_pad / 2 */
    uint32_t w2;         /* w_pad / 4 */
    uint32_t h2;         /* h_pad / 4 */
    uint32_t w3;         /* w_pad / 8 */
    uint32_t h3;         /* h_pad / 8 */
    uint64_t l1_pixels;  /* (uint64_t)w1 * (uint64_t)h1 */
    uint64_t scratch_bytes;    /* 40 * l1_pixels */
    uint64_t total_vram_bytes; /* hist[2] + reproj + rec[2] + scratch + weights + headroom */
    uint32_t src_word_off[OPTI_FSR4I8_PASS_COUNT];
    uint32_t dst_word_off[OPTI_FSR4I8_PASS_COUNT];
    uint32_t skip_word_off[OPTI_FSR4I8_PASS_COUNT];
} OptiFsr4i8ArenaLayout;

typedef struct OptiFsr4i8Model {
    OptiFsr4i8PackHeader hdr;
    OptiFsr4i8PassMeta   passes[OPTI_FSR4I8_PASS_COUNT];
    uint8_t             *ssbo_blob;  /* Unified [p0_fp16 | P1..P13 fp16(i8/128) | biases_f32] */
    size_t               ssbo_bytes; /* OPTI_FSR4I8_SSBO_TOTAL_BYTES (252,960 B) */
    uint32_t             preset_id;
    uint8_t              is_synth;
    uint8_t              _pad[3];
} OptiFsr4i8Model;

typedef struct OptiFsr4i8DispatchItem {
    uint32_t       pass_idx;
    uint32_t       shader_id; /* OPTI_FSR4I8_OP_* (0..5) */
    uint32_t       gx;
    uint32_t       gy;
    uint32_t       gz;
    OptiFsr4i8Push pc;
} OptiFsr4i8DispatchItem;

const char *opti_fsr4i8_preset_name(uint32_t preset_id);
uint32_t    opti_fsr4i8_fnv1a32(const uint8_t *data, size_t len);
uint16_t    opti_fsr4i8_i8_to_fp16_div128(int8_t v);
int         opti_fsr4i8_repack_tile8(uint32_t *words,
                                     uint32_t  num_blocks,
                                     uint32_t  n_filters,
                                     uint32_t  k_uvec4);

int      opti_fsr4i8_compute_arena(uint32_t               output_w,
                                   uint32_t               output_h,
                                   OptiFsr4i8ArenaLayout *out);
uint64_t opti_fsr4i8_estimate_vram_bytes(uint32_t output_w, uint32_t output_h);

int  opti_fsr4i8_validate_pack_buffer(const uint8_t        *buf,
                                      size_t                len,
                                      OptiFsr4i8PackHeader *hdr_out,
                                      char                 *err_buf,
                                      size_t                err_cap);
int  opti_fsr4i8_dir_has_model(const char *pack_dir);
int  opti_fsr4i8_load_from_buffer(const uint8_t   *buf,
                                  size_t           len,
                                  OptiFsr4i8Model *out,
                                  char            *err_buf,
                                  size_t           err_cap);
int  opti_fsr4i8_load_pack_dir(const char      *pack_dir,
                               OptiFsr4i8Model *out,
                               char            *err_buf,
                               size_t           err_cap);
void opti_fsr4i8_model_free(OptiFsr4i8Model *m);

uint32_t opti_fsr4i8_build_plan(const OptiFsr4i8Model       *model,
                                const OptiFsr4i8ArenaLayout *arena,
                                OptiFsr4i8DispatchItem       out_items[OPTI_FSR4I8_PASS_COUNT]);

/* Generates a deterministic zero-AMD-data synthetic FSR4P501 pack for CI/host tests */
int opti_fsr4i8_build_synth_pack(uint8_t *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_FSR4I8_ENGINE_H */
