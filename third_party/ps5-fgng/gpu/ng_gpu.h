/* ng_gpu.h - the GPU layer, part 1: the words.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * NG talks to the GPU with its own small layer in place of a Vulkan driver. It does exactly what frame
 * generation needs: describe a 2D image, describe a buffer, bind a precompiled compute shader, dispatch, wait.
 *
 * This part is pure: it only fills arrays of 32-bit words and touches no system call, so it is tested on the
 * PC word by word (tests/host/gpu_test.c). Memory, submission and display are part 2 (console only).
 *
 * Every constant here was measured on a console by the projects NG follows (ps5-mvfg and the driver it links,
 * GPL-3.0-or-later) or comes from the public AMD register database. Where a value is not yet confirmed by NG's
 * own console test, the comment says so.
 */
#ifndef NG_GPU_H
#define NG_GPU_H

#include <stdint.h>

#include "../common/ng_shader_file.h"

/* --- images --- */

enum ng_format {
    NG_FMT_RGBA8,    /* 8-bit colour, SDR frames */
    NG_FMT_RGB10A2,  /* 10-bit colour, HDR frames */
    NG_FMT_RGBA16F,
    NG_FMT_RG16F,    /* motion */
    NG_FMT_R16F,
    NG_FMT_R32F,     /* depth */
    NG_FMT_RG8,
    NG_FMT_R8,       /* masks */
    NG_FMT_COUNT
};

enum ng_layout {
    NG_LINEAR, /* rows one after the other, each row padded to 256 bytes. What NG's own images use first */
    NG_TILED,  /* the game's and the display's layout (64 KiB tiles, "64KB_R_X") */
};

struct ng_image {
    uint64_t address;  /* GPU-visible, low 8 bits zero */
    uint32_t width, height;
    uint32_t pitch;    /* linear only: texels from one row to the next */
    uint64_t bytes;
    uint8_t format;    /* enum ng_format */
    uint8_t layout;    /* enum ng_layout */
    /* Prism5 GY24 (Douglas Fernandes da Silva): compression words of a DCC
     * input frame; 0 = uncompressed. */
    uint32_t dcc6, dcc7;
};

unsigned ng_format_bytes(enum ng_format format); /* bytes of one texel */

/* Fill width, height, format, layout, pitch and bytes for a linear image. The address is set by whoever takes
 * the memory. Returns 0, or -1 for a size or format that cannot be described. */
int ng_image_linear(struct ng_image *image, enum ng_format format, uint32_t width, uint32_t height);

/* The same for the tiled layout: tiles of 64 KiB, 128 x 128 texels each, row after row. Four-byte texels only
 * (what the display and NG's frames have). */
int ng_image_tiled(struct ng_image *image, enum ng_format format, uint32_t width, uint32_t height);

/* Where texel (x, y) of such an image is, in bytes from its address. Measured on the console by the tile test
 * (core/tests.c); the CPU needs it only for tests and captures. */
uint64_t ng_tiled_offset(uint32_t width, uint32_t x, uint32_t y);

/* --- resource table entries --- */

enum ng_filter { NG_NEAREST, NG_BILINEAR };

/* What a sample outside the image reads */
enum ng_edge {
    NG_EDGE_CLAMP, /* the image's nearest texel */
    NG_EDGE_ZERO,  /* 0 in every channel (a transparent black border) */
};

void ng_desc_storage_image(uint32_t out[8], const struct ng_image *image);
void ng_desc_sampled_image(uint32_t out[12], const struct ng_image *image, enum ng_filter filter); /* clamp to edge */
void ng_desc_sampled_image_edge(uint32_t out[12], const struct ng_image *image, enum ng_filter filter,
                                enum ng_edge edge);
void ng_desc_uniform_buffer(uint32_t out[4], uint64_t address, uint32_t bytes); /* bytes: a multiple of 16 */
void ng_desc_storage_buffer(uint32_t out[4], uint64_t address, uint32_t bytes);

/* Where a shader's binding lives in its table, or 0 if the shader has no such binding (the compiler removes
 * what a shader does not use; the caller then writes nothing). */
const struct ngs_binding *ng_shader_binding(const struct ngs_header *shader, unsigned binding);

/* Check a .ngs file before use. Returns 0 or a negative reason. */
int ng_shader_check(const void *file, uint32_t file_bytes);

/* --- command words --- */

struct ng_words {
    uint32_t *at, *end;
    int overflow; /* set when something did not fit; nothing is written past end */
};

#define NG_DISPATCH_MAX_WORDS 64u
#define NG_BARRIER_WORDS      17u
/* The words ng_emit_dispatch_ex writes for a shader with `user_words` user data words (<= 16):
 * 5+5+4+4+3+3+(2+user)+4+4+6 registers, 5 the dispatch, 2 the flush when asked for */
#define NG_DISPATCH_WORDS(user_words, partial_flush) \
    (38u + ((user_words) ? 2u + (user_words) : 0u) + 5u + ((partial_flush) ? 2u : 0u))
#define NG_WAIT_WORDS         9u
#define NG_DONE_WORDS         8u
#define NG_STAMP_WORDS        8u

/* One compute dispatch: registers, user data (the table address), the dispatch itself, and the flush that holds
 * the command processor until its waves have finished.
 *   code   address of the shader's machine code, low 8 bits zero
 *   table  address of its resource table; its upper half must equal shader->address32_hi
 * Returns 0, -1 on a bad argument (nothing written), -2 if the words did not fit. */
int ng_emit_dispatch(struct ng_words *w, const struct ngs_header *shader, uint64_t code, uint64_t table,
                     uint32_t groups_x, uint32_t groups_y);

/* The same, the flush at its end only with partial_flush != 0. Without it the next dispatch's waves may start while
 * this one's still run: only for a dispatch followed by one that neither reads nor writes what this one writes, nor
 * writes what this one reads, inside one group of independent passes. The last dispatch of a group keeps its flush:
 * the barrier after the group then finds every wave of the group finished. */
int ng_emit_dispatch_ex(struct ng_words *w, const struct ngs_header *shader, uint64_t code, uint64_t table,
                        uint32_t groups_x, uint32_t groups_y, int partial_flush);

/* The barrier between two dispatches where the second reads what the first wrote: drops the stale L1 cache
 * lines and waits. `fence` is 8 bytes of GPU-visible memory; `value` must rise from one barrier to the next. */
void ng_emit_barrier(struct ng_words *w, uint64_t fence, uint32_t value);

/* The end of a block whose results the CPU reads: writes the GPU's L2 cache back to memory, then writes `value`
 * (32 bits) to `marker`. Without it the CPU can read memory the GPU has not written yet. */
void ng_emit_done(struct ng_words *w, uint64_t marker, uint32_t value);

/* The GPU's 64-bit clock written to `at` (8 bytes, 8-aligned) once every dispatch before it has finished: the
 * barrier's end-of-pipe event, with the clock as its data. It holds nothing up. Debug build: MOTION's GPU time by
 * pass group (core/motion.c) */
void ng_emit_stamp(struct ng_words *w, uint64_t at);

/* Hold the command processor until the 64-bit value at `address` is >= value. */
void ng_emit_wait(struct ng_words *w, uint64_t address, uint32_t value);

static inline uint32_t ng_groups(uint32_t pixels, uint32_t local)
{
    return (pixels + local - 1) / local;
}

#endif
