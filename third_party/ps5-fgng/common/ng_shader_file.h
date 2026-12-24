/* ng_shader_file.h - the compiled shader as NG carries it (.ngs).
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Written on the PC by tools/ngsc (SPIR-V -> PS5 GPU code), read on the console by the GPU layer. It holds
 * everything a dispatch needs, so the console needs no shader compiler:
 *
 *   struct ngs_header
 *   struct ngs_binding  x binding_count     (sorted by binding number)
 *   machine code        code_bytes          (starts at header_bytes, a multiple of 16)
 *
 * All values little-endian. The file is position-independent: the code is copied as it is, no relocation.
 */
#ifndef NG_SHADER_FILE_H
#define NG_SHADER_FILE_H

#include <stdint.h>

#define NGS_MAGIC   0x3153474eu /* "NGS1" */
#define NGS_NO_SLOT 0xffffffffu

enum ngs_binding_type {
    NGS_UNIFORM_BUFFER = 1, /* 16 bytes in the table */
    NGS_SAMPLED_IMAGE = 2,  /* 48 bytes: image + sampler */
    NGS_STORAGE_BUFFER = 3, /* 16 bytes */
    NGS_STORAGE_IMAGE = 4,  /* 32 bytes */
};

struct ngs_binding {
    uint8_t binding;  /* the GLSL binding number; the set is always 0 */
    uint8_t type;     /* enum ngs_binding_type */
    uint16_t stride;  /* bytes of this entry in the table */
    uint32_t offset;  /* of this entry in the table */
};

struct ngs_header {
    uint32_t magic;           /* NGS_MAGIC */
    uint32_t header_bytes;    /* where the code starts */
    uint32_t code_bytes;
    uint32_t wave_size;       /* 32 or 64 */
    uint32_t workgroup[3];    /* the shader's local size */
    uint32_t rsrc1, rsrc2, rsrc3; /* COMPUTE_PGM_RSRC1/2/3 as the compiler gives them */
    uint32_t user_words;      /* how many COMPUTE_USER_DATA words the shader reads (0..16) */
    uint32_t table_user_word; /* which user word takes the table address, or NGS_NO_SLOT */
    uint32_t table_bytes;     /* size of the resource table: the end of the last entry */
    uint32_t address32_hi;    /* the table must lie at an address with this upper half */
    uint32_t binding_count;
    uint32_t source_hash;     /* FNV-1a of the SPIR-V the code was made from */
};

#endif
