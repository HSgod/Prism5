/* ng_pack.h - a graph pack: a frame generator as a file.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * NG's own generators are code: their passes are written in core/, their shaders are part of the core. A pack is a
 * generator as data, for work NG does not carry itself: images of given sizes, shaders in NG's own file format
 * (ng_shader_file.h), and lists of passes that read and write those images. NG knows the shape only - what the
 * shaders compute is the business of whoever made the pack (tools/ngpack.py writes the file from a text).
 *
 * How it runs (gpu/ng_graph.h):
 *   - the graph has `states` states and starts in state 0. Every frame of the game moves it one state back
 *     (state 0 -> states - 1) and runs that state's REAL list; then each added frame runs that state's ADDED list.
 *     A graph that keeps the last frame's images swaps them this way: two states, each with the images' names
 *     exchanged.
 *   - a work image is zero when the graph starts and keeps what was written to it from frame to frame.
 *   - the block is `block_bytes` of settings every shader with a block binding reads. A REAL list's passes read it
 *     as the pack gives it; an ADDED list's passes read a copy in which the float at `phase_at` is where the added
 *     frame lies between the last two frames of the game (0 .. 1).
 *   - the first frame after a start has nothing before it: its added frames are not to be shown.
 *
 * All numbers little-endian, every table 4-aligned, every offset from the file's start.
 */
#ifndef NG_PACK_H
#define NG_PACK_H

#include <stdint.h>

#define NGP_MAGIC   0x3150474eu /* "NGP1" */
#define NGP_NONE    0xffffffffu
#define NGP_STATES_MAX 4u
#define NGP_BLOCK_MAX  256u
#define NGP_IMAGES_MAX 1024u
#define NGP_SHADERS_MAX 128u
#define NGP_PASSES_MAX 8192u

enum ngp_format { NGP_RGBA8, NGP_R8, NGP_RGBA16F, NGP_RG16F, NGP_R16F, NGP_FORMATS };

enum ngp_role {
    NGP_WORK,    /* the graph's own image */
    NGP_NEWER,   /* the game's newest frame as it is shown: read only, its format the display's */
    NGP_ADDED,   /* the added frame being made: written only, in an ADDED list; its format the display's */
    NGP_OLDER,   /* the game's frame before the newest, as it was shown: read only */
    NGP_SCRATCH, /* a frame nobody reads, for a store of a REAL list that has to go somewhere: written only */
    NGP_ROLES
};

enum ngp_list_kind { NGP_REAL, NGP_ADDED_LIST, NGP_LIST_KINDS };

enum ngp_bind_kind {
    NGP_BLOCK, /* the block, as a uniform buffer */
    NGP_READ,  /* an image, sampled */
    NGP_WRITE, /* an image, stored to */
    NGP_BIND_KINDS
};

struct ngp_header {
    uint32_t magic;
    uint32_t header_bytes; /* sizeof(struct ngp_header) */
    uint32_t file_bytes;
    uint32_t sum;          /* ngp_sum() of the whole file with this field as 0 */
    uint32_t frame_w, frame_h; /* the frame the pack was made for: every image that is not NGP_WORK has this size */
    uint32_t states;
    uint32_t image_count, images_at;   /* struct ngp_image */
    uint32_t shader_count, shaders_at; /* struct ngp_shader */
    uint32_t list_count, lists_at;     /* struct ngp_list: one REAL and one ADDED list for every state */
    uint32_t pass_count, passes_at;    /* struct ngp_pass */
    uint32_t bind_count, binds_at;     /* struct ngp_bind */
    uint32_t block_bytes, block_at;    /* a multiple of 16, at most NGP_BLOCK_MAX; 0 = no block */
    uint32_t phase_at;                 /* offset of the phase float in the block, or NGP_NONE */
    uint32_t reserved[4];              /* 0 */
};
_Static_assert(sizeof(struct ngp_header) == 96, "pack header size");

struct ngp_image {
    uint16_t width, height;
    uint8_t format; /* enum ngp_format; for an image that is not NGP_WORK the display's format is used in its place */
    uint8_t role;   /* enum ngp_role */
    uint16_t zero;
};

struct ngp_shader {
    uint32_t at, bytes; /* a .ngs file, 16-aligned in the pack */
};

struct ngp_list {
    uint8_t kind;  /* enum ngp_list_kind */
    uint8_t state;
    uint16_t zero;
    uint32_t first_pass, pass_count;
};

struct ngp_pass {
    uint16_t shader;
    uint16_t groups_x, groups_y; /* the dispatch, in thread groups */
    uint16_t bind_count;
    uint32_t first_bind;
};

struct ngp_bind {
    uint8_t binding; /* the shader's binding number */
    uint8_t kind;    /* enum ngp_bind_kind */
    uint8_t edge;    /* NGP_READ: 0 a sample outside reads the nearest texel, 1 it reads 0 */
    uint8_t nearest; /* NGP_READ: 0 bilinear, 1 nearest */
    uint16_t image;  /* NGP_READ, NGP_WRITE: index of the image */
    uint16_t zero;
};

/* FNV-1a, 32 bits, the four bytes of the header's sum field taken as 0 */
static inline uint32_t ngp_sum(const void *file, uint64_t bytes)
{
    const uint8_t *p = (const uint8_t *)file;
    uint32_t sum = 2166136261u;
    for (uint64_t i = 0; i < bytes; i++)
        sum = (sum ^ (i >= 12 && i < 16 ? 0u : p[i])) * 16777619u;
    return sum;
}

#endif
