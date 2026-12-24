/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room C11 Vulkan 1.1 / Wave32 FP16-PkFMA engine for AMD FSR 4 INT8
 * (fsr4_model_v07_i8) BYO packs:
 *  - Strict FSR4P501 (131,936 B) header, section, FNV-1a checksum & scale validation
 *  - Bit-exact INT8 -> binary16(w / 128.0) expansion (0 libm imports, fits RDNA2 L2)
 *  - Zero-overlap 14-pass scratch arena planner (peak 40 * L1 B, 79.10 MiB @ 4K <= 128 MiB)
 *  - 14-pass Wave32 (8x4) dispatch planner with precomputed dot & reciprocal scales
 *
 * ZERO AMD weights, initializers.bin, or raw HLSL blobs are bundled.
 */

#include "fsr4i8_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(OptiFsr4i8PackHeader) == OPTI_FSR4I8_PACK_HDR_BYTES,
               "OptiFsr4i8PackHeader must be exactly 64 bytes");
_Static_assert(sizeof(OptiFsr4i8PassMeta) == OPTI_FSR4I8_PASS_META_BYTES,
               "OptiFsr4i8PassMeta must be exactly 128 bytes");
_Static_assert(sizeof(OptiFsr4i8Push) == 112u,
               "OptiFsr4i8Push must be 112 bytes (<= 128 B Vulkan 1.1 push cap)");
_Static_assert((OPTI_FSR4I8_SSBO_P0_WORD_OFF & 3u) == 0u &&
               (OPTI_FSR4I8_SSBO_FP16_WORD_OFF & 3u) == 0u &&
               (OPTI_FSR4I8_SSBO_BIAS_WORD_OFF & 3u) == 0u &&
               (OPTI_FSR4I8_SSBO_TOTAL_WORDS & 3u) == 0u,
               "FSR4I8 weights SSBO sections must be 16-byte (uvec4) aligned");

typedef struct Fsr4i8PassSpec {
    uint32_t op_kind;
    uint16_t c_in;
    uint16_t c_out;
    uint16_t groups;
    uint16_t flags;
    uint32_t w_bytes[4];
    uint16_t b_count[4];
    uint8_t  w_scale_n;
    uint8_t  act_scale_n;
    uint8_t  has_skip_scale;
} Fsr4i8PassSpec;

static const Fsr4i8PassSpec k_pass_specs[OPTI_FSR4I8_PASS_COUNT] = {
    /* P0  PRE      */ { OPTI_FSR4I8_OP_PRE,      7u,  16u, 1u, 0u,
                         { 1024u, 0u, 0u, 0u },        { 16u, 0u, 0u, 0u },   0u, 1u, 0u },
    /* P1  CNB      */ { OPTI_FSR4I8_OP_CNB,      16u, 16u, 1u, 0u,
                         { 2304u, 512u, 512u, 0u },    { 16u, 32u, 16u, 0u }, 3u, 4u, 0u },
    /* P2  CNB      */ { OPTI_FSR4I8_OP_CNB,      16u, 16u, 1u, 0u,
                         { 2304u, 512u, 512u, 0u },    { 16u, 32u, 16u, 0u }, 3u, 4u, 0u },
    /* P3  CONV2S2  */ { OPTI_FSR4I8_OP_CONV2S2,  16u, 32u, 1u, OPTI_FSR4I8_PF_DUAL_OUT,
                         { 2048u, 0u, 0u, 0u },        { 32u, 0u, 0u, 0u },   1u, 3u, 0u },
    /* P4  FNB 32   */ { OPTI_FSR4I8_OP_FNB,      32u, 32u, 1u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_DUAL_OUT,
                         { 2304u, 2048u, 2048u, 0u },  { 16u, 64u, 32u, 0u }, 3u, 5u, 0u },
    /* P5  FNB 32   */ { OPTI_FSR4I8_OP_FNB,      32u, 32u, 1u, OPTI_FSR4I8_PF_DUAL_IN,
                         { 2304u, 2048u, 2048u, 0u },  { 16u, 64u, 32u, 0u }, 3u, 5u, 0u },
    /* P6  CONV2S2  */ { OPTI_FSR4I8_OP_CONV2S2,  32u, 64u, 1u, OPTI_FSR4I8_PF_DUAL_OUT,
                         { 8192u, 0u, 0u, 0u },        { 64u, 0u, 0u, 0u },   1u, 3u, 0u },
    /* P7  FNB 64   */ { OPTI_FSR4I8_OP_FNB,      64u, 64u, 2u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_DUAL_OUT,
                         { 4608u, 8192u, 8192u, 0u },  { 32u, 128u, 64u, 0u }, 3u, 5u, 0u },
    /* P8  FNB 64   */ { OPTI_FSR4I8_OP_FNB,      64u, 64u, 2u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_DUAL_OUT,
                         { 4608u, 8192u, 8192u, 0u },  { 32u, 128u, 64u, 0u }, 3u, 5u, 0u },
    /* P9  FNB_CT2D */ { OPTI_FSR4I8_OP_FNB_CT2D, 64u, 32u, 2u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_DUAL_OUT | OPTI_FSR4I8_PF_SKIP_ADD,
                         { 4608u, 8192u, 8192u, 8192u }, { 32u, 128u, 64u, 32u }, 4u, 6u, 1u },
    /* P10 FNB 32   */ { OPTI_FSR4I8_OP_FNB,      32u, 32u, 1u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_DUAL_OUT,
                         { 2304u, 2048u, 2048u, 0u },  { 16u, 64u, 32u, 0u }, 3u, 5u, 0u },
    /* P11 FNB_CT2D */ { OPTI_FSR4I8_OP_FNB_CT2D, 32u, 16u, 1u, OPTI_FSR4I8_PF_DUAL_IN | OPTI_FSR4I8_PF_SKIP_ADD,
                         { 2304u, 2048u, 2048u, 2048u }, { 16u, 64u, 32u, 16u }, 4u, 6u, 1u },
    /* P12 CNB      */ { OPTI_FSR4I8_OP_CNB,      16u, 16u, 1u, 0u,
                         { 2304u, 512u, 512u, 0u },    { 16u, 32u, 16u, 0u }, 3u, 4u, 0u },
    /* P13 POST     */ { OPTI_FSR4I8_OP_POST,     16u, 8u,  1u, 0u,
                         { 2304u, 512u, 512u, 512u },  { 16u, 32u, 16u, 8u }, 4u, 4u, 0u },
};

static void set_err(char *err_buf, size_t err_cap, const char *msg) {
    size_t n;
    if (!err_buf || err_cap == 0u || !msg) {
        return;
    }
    n = strlen(msg);
    if (n >= err_cap) {
        n = err_cap - 1u;
    }
    memcpy(err_buf, msg, n);
    err_buf[n] = '\0';
}

static int is_valid_pos_scale(float s) {
    /* Pure bit/comparison finite positive check (0 libm imports, rejects NaN/Inf/<=0) */
    return (s == s) && (s > 1e-8f) && (s < 1e6f);
}

static int is_finite_f32(float f) {
    return (f == f) && (f > -1e20f) && (f < 1e20f);
}

const char *opti_fsr4i8_preset_name(uint32_t preset_id) {
    switch (preset_id) {
        case OPTI_FSR4I8_PRESET_QUALITY:     return "quality";
        case OPTI_FSR4I8_PRESET_BALANCED:    return "balanced";
        case OPTI_FSR4I8_PRESET_PERFORMANCE: return "performance";
        case OPTI_FSR4I8_PRESET_NATIVE:      return "native";
        case OPTI_FSR4I8_PRESET_DRS:         return "drs";
        case OPTI_FSR4I8_PRESET_ULTRA_PERF:  return "ultra_perf";
        case OPTI_FSR4I8_PRESET_SYNTH:       return "synth";
        default:                             return "custom";
    }
}

uint32_t opti_fsr4i8_fnv1a32(const uint8_t *data, size_t len) {
    uint32_t h = UINT32_C(0x811c9dc5);
    size_t   i;
    if (!data) {
        return h;
    }
    for (i = 0u; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= UINT32_C(0x01000193);
    }
    return h;
}

uint16_t opti_fsr4i8_i8_to_fp16_div128(int8_t v) {
    uint32_t sign;
    uint32_t mag;
    uint32_t msb = 0u;
    uint32_t tmp;
    uint32_t exp16;
    uint32_t mant16;

    if (v == 0) {
        return 0u;
    }
    sign = (v < 0) ? 0x8000u : 0u;
    mag  = (v < 0) ? (uint32_t)(-(int32_t)v) : (uint32_t)v; /* 1..128 */
    tmp  = mag;
    while (tmp > 1u) {
        tmp >>= 1u;
        msb++;
    }
    /* Value = mag * 2^-7 = (1 + frac) * 2^(msb - 7); IEEE-754 binary16 bias = 15 -> exp = 8 + msb (8..15) */
    exp16  = 8u + msb;
    mant16 = ((mag - (1u << msb)) << (10u - msb)) & 0x3FFu;
    return (uint16_t)(sign | (exp16 << 10u) | mant16);
}

int opti_fsr4i8_compute_arena(uint32_t               output_w,
                              uint32_t               output_h,
                              OptiFsr4i8ArenaLayout *out) {
    uint64_t ow;
    uint64_t oh;
    uint64_t wp;
    uint64_t hp;
    uint64_t w1, h1, l1;
    uint64_t scratch_b;
    uint64_t img_hist_b;
    uint64_t img_reproj_b;
    uint64_t img_rec_b;
    uint32_t l1_w; /* 1 * L1 bytes in uint32 words = L1 / 4; note: L1 is ALWAYS a multiple of 16! */

    if (!out || output_w < 64u || output_h < 64u || output_w > 7680u || output_h > 4320u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    ow = (uint64_t)output_w;
    oh = (uint64_t)output_h;
    wp = (ow + 7u) & ~UINT64_C(7);
    hp = (oh + 7u) & ~UINT64_C(7);
    w1 = wp / 2u;
    h1 = hp / 2u;
    l1 = w1 * h1; /* w1 and h1 are multiples of 4 -> l1 is always a multiple of 16 */

    scratch_b = UINT64_C(40) * l1;
    if (scratch_b == 0u || scratch_b > OPTI_FSR4I8_MAX_SSBO_BYTES) {
        return -2;
    }

    /* 1*L1 bytes = l1 / 4 uint32 words */
    l1_w = (uint32_t)(l1 / 4u);

    /* Exact zero-overlap 14-pass liveness schedule (in units of L1 bytes = l1_w uint32 words):
     *   P0  PRE:       dst = [0, 16)
     *   P1  CNB 16:    src = [0, 16)   dst = [16, 32)
     *   P2  CNB 16:    src = [16, 32)  dst = [0, 16)   <- enc2_skip live until P11
     *   P3  CONV2S2:   src = [0, 16)   dst = [16, 24)
     *   P4  FNB 32:    src = [16, 24)  dst = [24, 32)
     *   P5  FNB 32:    src = [24, 32)  dst = [16, 24)  <- enc3_skip live until P9
     *   P6  CONV2S2:   src = [16, 24)  dst = [24, 28)
     *   P7  FNB 64:    src = [24, 28)  dst = [28, 32)
     *   P8  FNB 64:    src = [28, 32)  dst = [24, 28)
     *   P9  FNB_CT2D:  src = [24, 28)  skip = [16, 24) dst = [28, 36) (enc3_skip freed)
     *   P10 FNB 32:    src = [28, 36)  dst = [16, 24)
     *   P11 FNB_CT2D:  src = [16, 24)  skip = [0, 16)  dst = [24, 40) (enc2_skip freed)
     *   P12 CNB 16:    src = [24, 40)  dst = [0, 16)
     *   P13 POST:      src = [0, 16)   -> rw_recurrent_out, rw_history_out, rw_output */
    out->src_word_off[0]  = 0u;           out->dst_word_off[0]  = 0u * l1_w;
    out->src_word_off[1]  = 0u * l1_w;    out->dst_word_off[1]  = 16u * l1_w;
    out->src_word_off[2]  = 16u * l1_w;   out->dst_word_off[2]  = 0u * l1_w;
    out->src_word_off[3]  = 0u * l1_w;    out->dst_word_off[3]  = 16u * l1_w;
    out->src_word_off[4]  = 16u * l1_w;   out->dst_word_off[4]  = 24u * l1_w;
    out->src_word_off[5]  = 24u * l1_w;   out->dst_word_off[5]  = 16u * l1_w;
    out->src_word_off[6]  = 16u * l1_w;   out->dst_word_off[6]  = 24u * l1_w;
    out->src_word_off[7]  = 24u * l1_w;   out->dst_word_off[7]  = 28u * l1_w;
    out->src_word_off[8]  = 28u * l1_w;   out->dst_word_off[8]  = 24u * l1_w;
    out->src_word_off[9]  = 24u * l1_w;   out->dst_word_off[9]  = 28u * l1_w; out->skip_word_off[9]  = 16u * l1_w;
    out->src_word_off[10] = 28u * l1_w;   out->dst_word_off[10] = 16u * l1_w;
    out->src_word_off[11] = 16u * l1_w;   out->dst_word_off[11] = 24u * l1_w; out->skip_word_off[11] = 0u * l1_w;
    out->src_word_off[12] = 24u * l1_w;   out->dst_word_off[12] = 0u * l1_w;
    out->src_word_off[13] = 0u * l1_w;    out->dst_word_off[13] = 0u;

    img_hist_b   = ow * oh * UINT64_C(8) * UINT64_C(2); /* 2 x RGBA16F Mu-Law history */
    img_reproj_b = ow * oh * UINT64_C(8);               /* 1 x RGBA16F reprojected color */
    img_rec_b    = ow * oh * UINT64_C(4) * UINT64_C(2); /* 2 x RGBA8 recurrent features */

    out->output_w         = output_w;
    out->output_h         = output_h;
    out->w_pad            = (uint32_t)wp;
    out->h_pad            = (uint32_t)hp;
    out->w1               = (uint32_t)w1;
    out->h1               = (uint32_t)h1;
    out->w2               = (uint32_t)(wp / 4u);
    out->h2               = (uint32_t)(hp / 4u);
    out->w3               = (uint32_t)(wp / 8u);
    out->h3               = (uint32_t)(hp / 8u);
    out->l1_pixels        = l1;
    out->scratch_bytes    = scratch_b;
    out->total_vram_bytes = img_hist_b + img_reproj_b + img_rec_b + scratch_b +
                            (uint64_t)OPTI_FSR4I8_SSBO_TOTAL_BYTES + (UINT64_C(4) << 20);
    return 0;
}

uint64_t opti_fsr4i8_estimate_vram_bytes(uint32_t output_w, uint32_t output_h) {
    OptiFsr4i8ArenaLayout arena;
    const uint32_t ow = (output_w >= 64u) ? output_w : 2560u;
    const uint32_t oh = (output_h >= 64u) ? output_h : 1440u;
    if (opti_fsr4i8_compute_arena(ow, oh, &arena) == 0) {
        return arena.total_vram_bytes;
    }
    return UINT64_C(160) << 20;
}

int opti_fsr4i8_validate_pack_buffer(const uint8_t        *buf,
                                     size_t                len,
                                     OptiFsr4i8PackHeader *hdr_out,
                                     char                 *err_buf,
                                     size_t                err_cap) {
    OptiFsr4i8PackHeader hdr;
    uint32_t             calc_fnv;
    uint32_t             p;
    size_t               i;

    if (!buf || len != OPTI_FSR4I8_PACK_TOTAL_BYTES) {
        set_err(err_buf, err_cap, "FSR4P501 size mismatch (expected 131936 bytes)");
        return -1;
    }
    memcpy(&hdr, buf, sizeof(hdr));
    if (memcmp(hdr.magic, OPTI_FSR4I8_MAGIC, 8u) != 0) {
        set_err(err_buf, err_cap, "bad FSR4P501 magic");
        return -2;
    }
    if (hdr.version != OPTI_FSR4I8_VERSION || hdr.pass_count != OPTI_FSR4I8_PASS_COUNT) {
        set_err(err_buf, err_cap, "unsupported FSR4P501 version or pass_count");
        return -3;
    }
    if (hdr.total_bytes != OPTI_FSR4I8_PACK_TOTAL_BYTES ||
        hdr.pass_table_off != OPTI_FSR4I8_PASS_TABLE_OFF ||
        hdr.pass_table_bytes != OPTI_FSR4I8_PASS_TABLE_BYTES ||
        hdr.p0_fp16_off != OPTI_FSR4I8_P0_FP16_OFF ||
        hdr.p0_fp16_bytes != OPTI_FSR4I8_P0_FP16_BYTES ||
        hdr.i8_weights_off != OPTI_FSR4I8_I8_WEIGHTS_OFF ||
        hdr.i8_weights_bytes != OPTI_FSR4I8_I8_WEIGHTS_BYTES ||
        hdr.biases_f32_off != OPTI_FSR4I8_BIASES_F32_OFF ||
        hdr.biases_f32_bytes != OPTI_FSR4I8_BIASES_F32_BYTES) {
        set_err(err_buf, err_cap, "corrupt FSR4P501 section offsets or sizes");
        return -4;
    }

    calc_fnv = opti_fsr4i8_fnv1a32(buf + OPTI_FSR4I8_PACK_HDR_BYTES,
                                   OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
    if (calc_fnv != hdr.payload_fnv1a) {
        set_err(err_buf, err_cap, "FSR4P501 payload FNV-1a checksum mismatch");
        return -5;
    }

    /* Validate every pass descriptor against canonical 14-pass fsr4_model_v07_i8 topology */
    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        OptiFsr4i8PassMeta     pm;
        const Fsr4i8PassSpec  *sp = &k_pass_specs[p];
        uint32_t               k;
        memcpy(&pm, buf + OPTI_FSR4I8_PASS_TABLE_OFF + (size_t)p * sizeof(pm), sizeof(pm));
        if (pm.pass_idx != p || pm.op_kind != sp->op_kind ||
            pm.c_in != sp->c_in || pm.c_out != sp->c_out || pm.groups != sp->groups) {
            set_err(err_buf, err_cap, "FSR4P501 pass topology mismatch");
            return -6;
        }
        for (k = 0u; k < 4u; ++k) {
            if (pm.w_bytes[k] != sp->w_bytes[k] || pm.b_count[k] != sp->b_count[k]) {
                set_err(err_buf, err_cap, "FSR4P501 tensor size mismatch");
                return -7;
            }
            if (pm.w_bytes[k] > 0u) {
                const uint32_t sec_sz    = (p == 0u) ? OPTI_FSR4I8_P0_FP16_BYTES : OPTI_FSR4I8_I8_WEIGHTS_BYTES;
                const uint32_t align_msk = (p == 0u) ? 15u : 7u; /* expanded FP16 must be 16-byte (uvec4) aligned */
                if ((pm.w_off[k] & align_msk) != 0u || pm.w_off[k] > sec_sz || pm.w_bytes[k] > sec_sz - pm.w_off[k]) {
                    set_err(err_buf, err_cap, "FSR4P501 weight offset misaligned or out of range");
                    return -8;
                }
            }
            if (pm.b_count[k] > 0u) {
                const uint32_t b_bytes = (uint32_t)pm.b_count[k] * 4u;
                if ((pm.b_off[k] & 15u) != 0u ||
                    pm.b_off[k] > OPTI_FSR4I8_BIASES_F32_BYTES ||
                    b_bytes > OPTI_FSR4I8_BIASES_F32_BYTES - pm.b_off[k]) {
                    set_err(err_buf, err_cap, "FSR4P501 bias offset misaligned or out of range");
                    return -9;
                }
            }
        }
        for (k = 0u; k < (uint32_t)sp->w_scale_n; ++k) {
            if (!is_valid_pos_scale(pm.w_scale[k])) {
                set_err(err_buf, err_cap, "FSR4P501 non-finite or non-positive weight scale");
                return -10;
            }
        }
        for (k = 0u; k < (uint32_t)sp->act_scale_n; ++k) {
            if (!is_valid_pos_scale(pm.act_scale[k])) {
                set_err(err_buf, err_cap, "FSR4P501 non-finite or non-positive activation scale");
                return -11;
            }
        }
        if (sp->has_skip_scale && !is_valid_pos_scale(pm.skip_scale)) {
            set_err(err_buf, err_cap, "FSR4P501 non-finite or non-positive skip scale");
            return -12;
        }
    }

    /* Reject NaN/Inf biases cleanly */
    for (i = 0u; i < OPTI_FSR4I8_BIASES_F32_BYTES / 4u; ++i) {
        float bf = 0.0f;
        memcpy(&bf, buf + OPTI_FSR4I8_BIASES_F32_OFF + i * 4u, 4u);
        if (!is_finite_f32(bf)) {
            set_err(err_buf, err_cap, "FSR4P501 contains non-finite bias value");
            return -13;
        }
    }

    if (hdr_out) {
        *hdr_out = hdr;
    }
    return 0;
}

int opti_fsr4i8_dir_has_model(const char *pack_dir) {
    char    path[640];
    FILE   *f;
    uint8_t magic[8];

    if (!pack_dir || !pack_dir[0]) {
        return 0;
    }
    if (snprintf(path, sizeof(path), "%s/weights.bin", pack_dir) >= (int)sizeof(path)) {
        return 0;
    }
    f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    memset(magic, 0, sizeof(magic));
    if (fread(magic, 1u, sizeof(magic), f) != sizeof(magic)) {
        fclose(f);
        return 0;
    }
    fclose(f);
    return (memcmp(magic, OPTI_FSR4I8_MAGIC, 8u) == 0) ? 1 : 0;
}

int opti_fsr4i8_repack_tile8(uint32_t *words,
                             uint32_t  num_blocks,
                             uint32_t  n_filters,
                             uint32_t  k_uvec4) {
    uint64_t  total_u4;
    uint32_t *tmp;
    uint32_t  b;
    uint32_t  fg;
    uint32_t  k;
    uint32_t  fi;

    if (!words || num_blocks == 0u || n_filters == 0u ||
        (n_filters & 7u) != 0u || k_uvec4 == 0u) {
        return -1;
    }
    total_u4 = (uint64_t)num_blocks * (uint64_t)n_filters * (uint64_t)k_uvec4;
    if (total_u4 == 0u || total_u4 > 65536u) {
        return -1;
    }
    tmp = (uint32_t *)malloc((size_t)total_u4 * 16u);
    if (!tmp) {
        return -2;
    }
    memcpy(tmp, words, (size_t)total_u4 * 16u);

    for (b = 0u; b < num_blocks; ++b) {
        const uint32_t block_base = b * n_filters * k_uvec4;
        for (fg = 0u; fg < n_filters; fg += 8u) {
            for (k = 0u; k < k_uvec4; ++k) {
                for (fi = 0u; fi < 8u; ++fi) {
                    const uint32_t src_u4 = block_base + (fg + fi) * k_uvec4 + k;
                    const uint32_t dst_u4 = block_base + fg * k_uvec4 + k * 8u + fi;
                    memcpy(words + (size_t)dst_u4 * 4u, tmp + (size_t)src_u4 * 4u, 16u);
                }
            }
        }
    }

    free(tmp);
    return 0;
}

static int repack_pass_tensor(uint32_t                 *words,
                              uint32_t                  pass_idx,
                              const OptiFsr4i8PassMeta *pm,
                              uint32_t                  slot,
                              uint32_t                  num_blocks,
                              uint32_t                  n_filters,
                              uint32_t                  k_uvec4) {
    uint32_t w_word;
    uint64_t expect_bytes;

    if (!words || !pm || slot >= 4u || pm->w_bytes[slot] == 0u) {
        return -1;
    }
    if (pass_idx == 0u) {
        w_word       = OPTI_FSR4I8_SSBO_P0_WORD_OFF + (pm->w_off[slot] / 4u);
        expect_bytes = (uint64_t)num_blocks * (uint64_t)n_filters * (uint64_t)k_uvec4 * 16u;
    } else {
        w_word       = OPTI_FSR4I8_SSBO_FP16_WORD_OFF + (pm->w_off[slot] / 2u);
        expect_bytes = (uint64_t)num_blocks * (uint64_t)n_filters * (uint64_t)k_uvec4 * 8u;
    }
    if ((w_word & 3u) != 0u || expect_bytes != (uint64_t)pm->w_bytes[slot]) {
        return -2;
    }
    if ((uint64_t)w_word + (uint64_t)num_blocks * (uint64_t)n_filters * (uint64_t)k_uvec4 * 4u >
        (uint64_t)OPTI_FSR4I8_SSBO_BIAS_WORD_OFF) {
        return -3;
    }
    return opti_fsr4i8_repack_tile8(words + w_word, num_blocks, n_filters, k_uvec4);
}

int opti_fsr4i8_load_from_buffer(const uint8_t   *buf,
                                 size_t           len,
                                 OptiFsr4i8Model *out,
                                 char            *err_buf,
                                 size_t           err_cap) {
    uint8_t       *blob;
    uint32_t      *words;
    const uint8_t *i8_src;
    uint32_t       p;
    size_t         k;

    if (!out) {
        set_err(err_buf, err_cap, "null output model");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    if (opti_fsr4i8_validate_pack_buffer(buf, len, &out->hdr, err_buf, err_cap) != 0) {
        return -2;
    }

    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        memcpy(&out->passes[p],
               buf + OPTI_FSR4I8_PASS_TABLE_OFF + (size_t)p * sizeof(OptiFsr4i8PassMeta),
               sizeof(OptiFsr4i8PassMeta));
    }

    blob = (uint8_t *)calloc(1u, OPTI_FSR4I8_SSBO_TOTAL_BYTES);
    if (!blob) {
        set_err(err_buf, err_cap, "OOM allocating FSR4P501 SSBO blob");
        return -3;
    }
    words = (uint32_t *)(void *)blob;

    /* 1. Copy P0 FP16 weights verbatim (words 0..255) */
    memcpy(words + OPTI_FSR4I8_SSBO_P0_WORD_OFF,
           buf + OPTI_FSR4I8_P0_FP16_OFF,
           OPTI_FSR4I8_P0_FP16_BYTES);

    /* 2. Bit-exact expand 122,880 INT8 weights -> 61,440 packed FP16x2 words (w / 128.0) */
    i8_src = buf + OPTI_FSR4I8_I8_WEIGHTS_OFF;
    for (k = 0u; k < OPTI_FSR4I8_I8_WEIGHTS_BYTES / 2u; ++k) {
        const uint16_t h0 = opti_fsr4i8_i8_to_fp16_div128((int8_t)i8_src[k * 2u]);
        const uint16_t h1 = opti_fsr4i8_i8_to_fp16_div128((int8_t)i8_src[k * 2u + 1u]);
        words[OPTI_FSR4I8_SSBO_FP16_WORD_OFF + k] = (uint32_t)h0 | ((uint32_t)h1 << 16u);
    }

    /* 3. Repack all 35 weight tensors into contiguous 8-filter tiles for RDNA2 SMEM/L1 coalescing
     *    (exact same byte count, 100% compatible with on-disk FSR4P501 weights.bin). */
    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        const OptiFsr4i8PassMeta *pm    = &out->passes[p];
        const uint32_t            c_in  = pm->c_in;
        const uint32_t            c_out = pm->c_out;
        int                       rrc   = 0;

        switch (pm->op_kind) {
            case OPTI_FSR4I8_OP_PRE:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, 16u, 4u);
                break;
            case OPTI_FSR4I8_OP_CNB:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, 16u, 18u);
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 1u, 1u, 32u, 2u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 2u, 1u, 16u, 4u); }
                break;
            case OPTI_FSR4I8_OP_CONV2S2:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, c_out, c_in >> 1u);
                break;
            case OPTI_FSR4I8_OP_FNB:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, c_in >> 1u, 18u);
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 1u, 1u, c_in * 2u, c_in >> 3u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 2u, 1u, c_in, c_in >> 2u); }
                break;
            case OPTI_FSR4I8_OP_FNB_CT2D:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, c_in >> 1u, 18u);
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 1u, 1u, c_in * 2u, c_in >> 3u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 2u, 1u, c_in, c_in >> 2u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 3u, 4u, c_out, c_in >> 3u); }
                break;
            case OPTI_FSR4I8_OP_POST:
                rrc = repack_pass_tensor(words, p, pm, 0u, 1u, 16u, 18u);
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 1u, 1u, 32u, 2u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 2u, 1u, 16u, 4u); }
                if (rrc == 0) { rrc = repack_pass_tensor(words, p, pm, 3u, 4u, 8u, 2u); }
                break;
            default:
                rrc = -4;
                break;
        }
        if (rrc != 0) {
            free(blob);
            set_err(err_buf, err_cap, "FSR4P501 tile8 weight repack failed");
            return -4;
        }
    }

    /* 4. Copy 1,544 FP32 biases verbatim (words 61696..63239) */
    memcpy(words + OPTI_FSR4I8_SSBO_BIAS_WORD_OFF,
           buf + OPTI_FSR4I8_BIASES_F32_OFF,
           OPTI_FSR4I8_BIASES_F32_BYTES);

    out->ssbo_blob  = blob;
    out->ssbo_bytes = OPTI_FSR4I8_SSBO_TOTAL_BYTES;
    out->preset_id  = out->hdr.preset_id;
    out->is_synth   = (uint8_t)((out->hdr.flags & OPTI_FSR4I8_HDR_FLAG_SYNTH) ? 1u : 0u);
    return 0;
}

int opti_fsr4i8_load_pack_dir(const char      *pack_dir,
                              OptiFsr4i8Model *out,
                              char            *err_buf,
                              size_t           err_cap) {
    char     path[640];
    FILE    *f;
    long     fsz;
    uint8_t *raw;
    int      rc;

    if (!pack_dir || !pack_dir[0] || !out) {
        set_err(err_buf, err_cap, "invalid pack_dir");
        return -1;
    }
    if (snprintf(path, sizeof(path), "%s/weights.bin", pack_dir) >= (int)sizeof(path)) {
        set_err(err_buf, err_cap, "weights.bin path too long");
        return -1;
    }
    f = fopen(path, "rb");
    if (!f) {
        set_err(err_buf, err_cap, "weights.bin not found");
        return -2;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        set_err(err_buf, err_cap, "fseek failed");
        return -3;
    }
    fsz = ftell(f);
    if (fsz != (long)OPTI_FSR4I8_PACK_TOTAL_BYTES || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        set_err(err_buf, err_cap, "weights.bin size mismatch (expected 131936 B FSR4P501)");
        return -4;
    }
    raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw) {
        fclose(f);
        set_err(err_buf, err_cap, "OOM reading weights.bin");
        return -5;
    }
    if (fread(raw, 1u, (size_t)fsz, f) != (size_t)fsz) {
        free(raw);
        fclose(f);
        set_err(err_buf, err_cap, "short read on weights.bin");
        return -6;
    }
    fclose(f);

    rc = opti_fsr4i8_load_from_buffer(raw, (size_t)fsz, out, err_buf, err_cap);
    free(raw);
    return rc;
}

void opti_fsr4i8_model_free(OptiFsr4i8Model *m) {
    if (!m) {
        return;
    }
    free(m->ssbo_blob);
    memset(m, 0, sizeof(*m));
}

static uint32_t div_ceil_u32(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

uint32_t opti_fsr4i8_build_plan(const OptiFsr4i8Model       *model,
                                const OptiFsr4i8ArenaLayout *arena,
                                OptiFsr4i8DispatchItem       out_items[OPTI_FSR4I8_PASS_COUNT]) {
    uint32_t p;

    if (!model || !arena || !out_items) {
        return 0u;
    }
    memset(out_items, 0, sizeof(OptiFsr4i8DispatchItem) * OPTI_FSR4I8_PASS_COUNT);

    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        const OptiFsr4i8PassMeta *pm = &model->passes[p];
        OptiFsr4i8DispatchItem   *it = &out_items[p];
        OptiFsr4i8Push           *pc = &it->pc;
        uint32_t                  k;
        uint32_t                  in_w = arena->w1, in_h = arena->h1;
        uint32_t                  out_w = arena->w1, out_h = arena->h1;
        uint32_t                  disp_w = arena->w1, disp_h = arena->h1;

        /* Determine per-pass pyramid dimensions (padded multiples of 8 -> exact 2:1 steps) */
        switch (p) {
            case 0u:  in_w = arena->output_w; in_h = arena->output_h; out_w = arena->w1; out_h = arena->h1; disp_w = arena->w1; disp_h = arena->h1; break;
            case 1u:
            case 2u:  in_w = arena->w1; in_h = arena->h1; out_w = arena->w1; out_h = arena->h1; disp_w = arena->w1; disp_h = arena->h1; break;
            case 3u:  in_w = arena->w1; in_h = arena->h1; out_w = arena->w2; out_h = arena->h2; disp_w = arena->w2; disp_h = arena->h2; break;
            case 4u:
            case 5u:  in_w = arena->w2; in_h = arena->h2; out_w = arena->w2; out_h = arena->h2; disp_w = arena->w2; disp_h = arena->h2; break;
            case 6u:  in_w = arena->w2; in_h = arena->h2; out_w = arena->w3; out_h = arena->h3; disp_w = arena->w3; disp_h = arena->h3; break;
            case 7u:
            case 8u:  in_w = arena->w3; in_h = arena->h3; out_w = arena->w3; out_h = arena->h3; disp_w = arena->w3; disp_h = arena->h3; break;
            case 9u:  in_w = arena->w3; in_h = arena->h3; out_w = arena->w2; out_h = arena->h2; disp_w = arena->w3; disp_h = arena->h3; break;
            case 10u: in_w = arena->w2; in_h = arena->h2; out_w = arena->w2; out_h = arena->h2; disp_w = arena->w2; disp_h = arena->h2; break;
            case 11u: in_w = arena->w2; in_h = arena->h2; out_w = arena->w1; out_h = arena->h1; disp_w = arena->w2; disp_h = arena->h2; break;
            case 12u: in_w = arena->w1; in_h = arena->h1; out_w = arena->w1; out_h = arena->h1; disp_w = arena->w1; disp_h = arena->h1; break;
            case 13u: in_w = arena->w1; in_h = arena->h1; out_w = arena->output_w; out_h = arena->output_h; disp_w = arena->w1; disp_h = arena->h1; break;
            default:  break;
        }

        {
            /* CNB, CONV2S2, POST run 8x8 (2 Wave32s/WG -> 16 waves/SIMD32 max occupancy);
             * PRE, FNB, FNB_CT2D run 8x4 (1 Wave32/WG, <=4 KiB LDS -> 8 waves/SIMD32). */
            const uint32_t tile_y = (pm->op_kind == OPTI_FSR4I8_OP_CNB ||
                                     pm->op_kind == OPTI_FSR4I8_OP_CONV2S2 ||
                                     pm->op_kind == OPTI_FSR4I8_OP_POST)
                                        ? 8u
                                        : 4u;
            it->pass_idx  = p;
            it->shader_id = pm->op_kind;
            it->gx        = div_ceil_u32(disp_w, 8u);
            it->gy        = div_ceil_u32(disp_h, tile_y);
            it->gz        = 1u;
        }

        /* All scratch/weight/bias word offsets are strictly 4-word (16-byte) aligned -> pass uvec4 indices (>> 2u). */
        if ((arena->src_word_off[p] & 3u) != 0u ||
            (arena->dst_word_off[p] & 3u) != 0u ||
            (arena->skip_word_off[p] & 3u) != 0u) {
            return 0u;
        }
        pc->in_w       = in_w;
        pc->in_h       = in_h;
        pc->out_w      = out_w;
        pc->out_h      = out_h;
        pc->src_w_off  = arena->src_word_off[p] >> 2u;
        pc->dst_w_off  = arena->dst_word_off[p] >> 2u;
        pc->skip_w_off = arena->skip_word_off[p] >> 2u;
        pc->flags      = ((uint32_t)pm->c_in & 0xFFu) |
                         (((uint32_t)pm->c_out & 0xFFu) << 8u) |
                         (((uint32_t)pm->groups & 0xFu) << 16u) |
                         (((pm->flags & OPTI_FSR4I8_PF_DUAL_OUT) != 0u ? 1u : 0u) << 20u);

        for (k = 0u; k < 4u; ++k) {
            if (pm->w_bytes[k] > 0u) {
                uint32_t w_word;
                if (p == 0u) {
                    w_word = OPTI_FSR4I8_SSBO_P0_WORD_OFF + (pm->w_off[k] / 4u);
                } else {
                    /* Each INT8 byte expands to 2 bytes (FP16), packed 2 FP16 per u32 -> off / 2 words */
                    w_word = OPTI_FSR4I8_SSBO_FP16_WORD_OFF + (pm->w_off[k] / 2u);
                }
                if ((w_word & 3u) != 0u) {
                    return 0u;
                }
                pc->w_off[k] = w_word >> 2u;
            }
            if (pm->b_count[k] > 0u) {
                const uint32_t b_word = OPTI_FSR4I8_SSBO_BIAS_WORD_OFF + (pm->b_off[k] / 4u);
                if ((b_word & 3u) != 0u) {
                    return 0u;
                }
                pc->b_off[k] = b_word >> 2u;
            }
        }

        /* Precompute 128.0f * act_scale * weight_scale and reciprocal output scales:
         * weights are stored as exact fp16(w_i8 / 128.0), activations as exact fp16(a_i8) in [-128..+127],
         * so inner FP16-PkFMA computes sum(a_i8 * w_i8 / 128.0) with max |lane_sum| <= 9,216 << 65,504. */
        switch (pm->op_kind) {
            case OPTI_FSR4I8_OP_PRE:
                pc->s_mul[0] = 1.0f / pm->act_scale[0]; /* inv_out_s */
                break;

            case OPTI_FSR4I8_OP_CNB:
                /* act_scale = [s_in, s0_out, s1_out, s_out] */
                pc->s_mul[0] = 128.0f * pm->act_scale[0] * pm->w_scale[0];
                pc->s_mul[1] = 128.0f * pm->act_scale[1] * pm->w_scale[1];
                pc->s_mul[2] = 128.0f * pm->act_scale[2] * pm->w_scale[2];
                pc->s_mul[3] = pm->act_scale[0]; /* residual s_in */
                pc->s_aux[0] = 1.0f / pm->act_scale[1]; /* inv_s0 */
                pc->s_aux[1] = 1.0f / pm->act_scale[2]; /* inv_s1 */
                pc->s_aux[2] = 1.0f / pm->act_scale[3]; /* inv_s_out */
                break;

            case OPTI_FSR4I8_OP_CONV2S2:
                /* act_scale = [s_in, q_out0, q_out1] */
                pc->s_mul[0] = 128.0f * pm->act_scale[0] * pm->w_scale[0];
                pc->s_mul[1] = 1.0f / pm->act_scale[1]; /* inv_q0 */
                pc->s_mul[2] = 1.0f / pm->act_scale[2]; /* inv_q1 */
                break;

            case OPTI_FSR4I8_OP_FNB:
                /* act_scale = [q_in0, q_in1, act_s, q_out0, q_out1] */
                pc->s_mul[0] = 128.0f * pm->act_scale[0] * pm->w_scale[0];
                pc->s_mul[1] = 128.0f * pm->act_scale[1] * pm->w_scale[1];
                pc->s_mul[2] = 128.0f * pm->act_scale[2] * pm->w_scale[2];
                pc->s_mul[3] = pm->act_scale[0]; /* residual q_in0 (first half) */
                pc->s_aux[0] = 1.0f / pm->act_scale[1]; /* inv_q_in1 (Conv0 -> concat half) */
                pc->s_aux[1] = 1.0f / pm->act_scale[2]; /* inv_act_s (PW1 ReLU) */
                pc->s_aux[2] = 1.0f / pm->act_scale[3]; /* inv_q_out0 */
                pc->s_aux[3] = 1.0f / pm->act_scale[4]; /* inv_q_out1 */
                pc->s_aux[4] = pm->act_scale[1];        /* residual q_in1 (second half) */
                break;

            case OPTI_FSR4I8_OP_FNB_CT2D:
                /* act_scale = [q_in0, q_in1, act_s, fnb_out_s, q_out0, q_out1] */
                pc->s_mul[0]   = 128.0f * pm->act_scale[0] * pm->w_scale[0];
                pc->s_mul[1]   = 128.0f * pm->act_scale[1] * pm->w_scale[1];
                pc->s_mul[2]   = 128.0f * pm->act_scale[2] * pm->w_scale[2];
                pc->s_mul[3]   = 128.0f * pm->act_scale[3] * pm->w_scale[3]; /* CT2D scale */
                pc->s_aux[0]   = 1.0f / pm->act_scale[1]; /* inv_q_in1 */
                pc->s_aux[1]   = 1.0f / pm->act_scale[2]; /* inv_act_s */
                pc->s_aux[2]   = 1.0f / pm->act_scale[3]; /* inv_fnb_out */
                pc->s_aux[3]   = 1.0f / pm->act_scale[4]; /* inv_q_out0 */
                pc->s_aux[4]   = 1.0f / pm->act_scale[5]; /* inv_q_out1 */
                pc->s_aux[5]   = pm->act_scale[0];        /* residual q_in0 */
                pc->s_extra[0] = pm->act_scale[1];        /* residual q_in1 */
                pc->s_extra[1] = pm->skip_scale;          /* skip add scale */
                break;

            case OPTI_FSR4I8_OP_POST:
                /* act_scale = [s_in, s0_out, s1_out, cnb_out_s] */
                pc->s_mul[0] = 128.0f * pm->act_scale[0] * pm->w_scale[0];
                pc->s_mul[1] = 128.0f * pm->act_scale[1] * pm->w_scale[1];
                pc->s_mul[2] = 128.0f * pm->act_scale[2] * pm->w_scale[2];
                pc->s_mul[3] = 128.0f * pm->act_scale[3] * pm->w_scale[3]; /* CT2D scale */
                pc->s_aux[0] = 1.0f / pm->act_scale[1]; /* inv_s0 */
                pc->s_aux[1] = 1.0f / pm->act_scale[2]; /* inv_s1 */
                pc->s_aux[2] = 1.0f / pm->act_scale[3]; /* inv_cnb_out */
                pc->s_aux[3] = pm->act_scale[0];        /* residual s_in */
                break;

            default:
                break;
        }
    }

    return OPTI_FSR4I8_PASS_COUNT;
}

int opti_fsr4i8_build_synth_pack(uint8_t *out_buf, size_t out_cap) {
    OptiFsr4i8PackHeader hdr;
    uint32_t             i8_cursor   = 0u;
    uint32_t             bias_cursor = 0u;
    uint32_t             p;
    size_t               i;

    if (!out_buf || out_cap < OPTI_FSR4I8_PACK_TOTAL_BYTES) {
        return -1;
    }
    memset(out_buf, 0, OPTI_FSR4I8_PACK_TOTAL_BYTES);

    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, OPTI_FSR4I8_MAGIC, 8u);
    hdr.version          = OPTI_FSR4I8_VERSION;
    hdr.pass_count       = OPTI_FSR4I8_PASS_COUNT;
    hdr.preset_id        = OPTI_FSR4I8_PRESET_SYNTH;
    hdr.flags            = OPTI_FSR4I8_HDR_FLAG_SYNTH;
    hdr.total_bytes      = OPTI_FSR4I8_PACK_TOTAL_BYTES;
    hdr.pass_table_off   = OPTI_FSR4I8_PASS_TABLE_OFF;
    hdr.pass_table_bytes = OPTI_FSR4I8_PASS_TABLE_BYTES;
    hdr.p0_fp16_off      = OPTI_FSR4I8_P0_FP16_OFF;
    hdr.p0_fp16_bytes    = OPTI_FSR4I8_P0_FP16_BYTES;
    hdr.i8_weights_off   = OPTI_FSR4I8_I8_WEIGHTS_OFF;
    hdr.i8_weights_bytes = OPTI_FSR4I8_I8_WEIGHTS_BYTES;
    hdr.biases_f32_off   = OPTI_FSR4I8_BIASES_F32_OFF;
    hdr.biases_f32_bytes = OPTI_FSR4I8_BIASES_F32_BYTES;

    for (p = 0u; p < OPTI_FSR4I8_PASS_COUNT; ++p) {
        OptiFsr4i8PassMeta    pm;
        const Fsr4i8PassSpec *sp = &k_pass_specs[p];
        uint32_t              k;

        memset(&pm, 0, sizeof(pm));
        pm.pass_idx = p;
        pm.op_kind  = sp->op_kind;
        pm.c_in     = sp->c_in;
        pm.c_out    = sp->c_out;
        pm.groups   = sp->groups;
        pm.flags    = sp->flags;

        for (k = 0u; k < 4u; ++k) {
            pm.w_bytes[k] = sp->w_bytes[k];
            pm.b_count[k] = sp->b_count[k];
            if (sp->w_bytes[k] > 0u) {
                if (p == 0u) {
                    pm.w_off[k] = 0u;
                } else {
                    pm.w_off[k] = i8_cursor;
                    i8_cursor  += sp->w_bytes[k];
                }
            }
            if (sp->b_count[k] > 0u) {
                pm.b_off[k]  = bias_cursor;
                bias_cursor += (uint32_t)sp->b_count[k] * 4u;
            }
            pm.w_scale[k] = (k < (uint32_t)sp->w_scale_n) ? 0.005f : 1.0f;
        }
        for (k = 0u; k < 6u; ++k) {
            pm.act_scale[k] = (k < (uint32_t)sp->act_scale_n) ? 0.02f : 0.0f;
        }
        pm.skip_scale = sp->has_skip_scale ? 0.02f : 0.0f;

        memcpy(out_buf + OPTI_FSR4I8_PASS_TABLE_OFF + (size_t)p * sizeof(pm), &pm, sizeof(pm));
    }

    /* Synthetic non-zero deterministic pattern (ZERO AMD weight data!) */
    for (i = 0u; i < OPTI_FSR4I8_P0_FP16_BYTES / 2u; ++i) {
        const uint16_t h = (i % 17u == 0u) ? 0x3400u : 0x0000u; /* +0.25f sparse identity */
        out_buf[OPTI_FSR4I8_P0_FP16_OFF + i * 2u]      = (uint8_t)(h & 0xFFu);
        out_buf[OPTI_FSR4I8_P0_FP16_OFF + i * 2u + 1u] = (uint8_t)(h >> 8u);
    }
    for (i = 0u; i < OPTI_FSR4I8_I8_WEIGHTS_BYTES; ++i) {
        out_buf[OPTI_FSR4I8_I8_WEIGHTS_OFF + i] = (uint8_t)(int8_t)((int)(i % 9u) - 4);
    }
    for (i = 0u; i < OPTI_FSR4I8_BIASES_F32_BYTES / 4u; ++i) {
        const float b = 0.0f;
        memcpy(out_buf + OPTI_FSR4I8_BIASES_F32_OFF + i * 4u, &b, 4u);
    }

    hdr.payload_fnv1a = opti_fsr4i8_fnv1a32(
        out_buf + OPTI_FSR4I8_PACK_HDR_BYTES,
        OPTI_FSR4I8_PACK_TOTAL_BYTES - OPTI_FSR4I8_PACK_HDR_BYTES);
    memcpy(out_buf, &hdr, sizeof(hdr));
    return 0;
}
