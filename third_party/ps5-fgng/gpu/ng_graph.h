/* ng_graph.h - the GPU layer, a graph pack (common/ng_pack.h) run: checked, laid out in two pieces of memory, its
 * resource tables written, its dispatches made.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Pure like ng_gpu.h: it fills memory it is given and arrays of words, and touches no system call
 * (tests/host/graph_test.c). The caller takes the memory, maps it for the GPU and puts the words into a command
 * buffer.
 *
 * The two pieces:
 *   fixed part   the fence of the barriers, the block, every shader's code, the tables that never change, then
 *                `ring` places: each holds the blocks of a frame's added frames and the tables that change with the
 *                frame (the game's frames, the added frame's own image). A frame takes the next place, so the GPU
 *                can still read the last frame's while this one's are written. It must lie where the shaders'
 *                32-bit pointers reach (ng_graph_reach): on the console, in NG's GPU block
 *   images       the pack's work images, one after the other, each at a multiple of `image_align` from the piece's
 *                start. Anywhere the GPU sees: a table names an image by its whole address
 * What ng_graph_frame writes lies in the frame's ring place: ring_at + place * ring_step, ring_step bytes.
 */
#ifndef NG_GRAPH_H
#define NG_GRAPH_H

#include "ng_gpu.h"
#include "../common/ng_pack.h"

#define NG_GRAPH_IMAGES_MAX  512u
#define NG_GRAPH_SHADERS_MAX 96u
#define NG_GRAPH_PASSES_MAX  2048u
#define NG_GRAPH_SLOTS_MAX   8u  /* added frames to one frame of the game */
/* Prism5 modification (feature/lsfg4): a larger ring is needed because OptiScaler
 * pre-records every swapchain-buffer/scanout-rotation candidate for a frame while
 * the graph history advances only once per real frame. Upstream 818e310 used 8. */
#define NG_GRAPH_RING_MAX    64u

struct ng_graph {
    const uint8_t *file; /* the pack, checked: it must stay where it is while the graph is used */
    const struct ngp_header *pack;
    const struct ngp_image *images;
    const struct ngp_shader *shaders;
    const struct ngp_list *lists;
    const struct ngp_pass *passes;
    const struct ngp_bind *binds;
    uint32_t slots, ring, image_align;
    uint32_t address32_hi; /* of every shader of the pack */
    /* the layout, bytes from the memory's start */
    uint32_t block_at, block_step;
    uint32_t ring_at, ring_step, ring_blocks, ring_real;
    uint32_t added_step;   /* the tables of one added frame */
    uint64_t fixed_bytes;  /* the fixed part */
    uint64_t images_bytes; /* the images' piece */
    uint64_t images_gpu;   /* where the GPU sees the images' piece (ng_graph_place) */
    uint32_t work_images;
    uint64_t work_bytes;   /* the work images' own bytes, without what the alignment adds */
    uint32_t code_at[NG_GRAPH_SHADERS_MAX];
    uint32_t image_at[NG_GRAPH_IMAGES_MAX]; /* a work image, in units of 256 bytes from the start of the images'
                                               piece; 0 for the others */
    uint32_t table_at[NG_GRAPH_PASSES_MAX]; /* a pass's table: from the fixed part's start, or (changing with the
                                               frame) from the start of its list's tables in a ring place */
    uint8_t pass_flags[NG_GRAPH_PASSES_MAX];
    uint8_t uses[NGP_ROLES]; /* the pack has an image of that role */
    uint16_t list_of[NGP_LIST_KINDS][NGP_STATES_MAX];
    /* the run */
    uint32_t state, place, frames, barrier_no;
    uint32_t frame_real, frame_added; /* the last frame's dispatches: the real list's, and of each added frame */
    uint32_t frame_count;             /* its added frames */
};

#define NG_GRAPH_BARRIER 1u /* a barrier before the pass: it reads or overwrites what a pass before it wrote */
#define NG_GRAPH_CHANGES 2u /* its table is written again every frame */

/* Check a pack file. 0, or a negative number that names the first thing found wrong (ng_graph.c). Nothing of the
 * file is trusted before this: every offset, index and count, each shader file, and that every pass gives each of its
 * shader's bindings what the shader expects there. */
int ng_graph_check(const void *file, uint64_t bytes);

/* Check the pack and lay it out for a frame of frame_w x frame_h, `slots` added frames at most to one frame of the
 * game and `ring` places. 0, or ng_graph_check's number, or -100 the pack is for another frame size, -101 a bad
 * argument, -102 more of something than this file's tables hold, -103 too much memory. */
int ng_graph_open(struct ng_graph *g, const void *file, uint64_t bytes, uint32_t frame_w, uint32_t frame_h,
                  uint32_t slots, uint32_t ring, uint32_t image_align);

/* Whether memory at GPU address `gpu` can hold the fixed part: inside the shaders' reach */
int ng_graph_reach(const struct ng_graph *g, uint64_t gpu);

/* A work image as the GPU sees it (once placed), or -1 for an image that is not the pack's own */
int ng_graph_image(const struct ng_graph *g, uint32_t index, struct ng_image *image);

/* Write the fixed part: `cpu` is where the CPU sees it, `gpu` where the GPU does; `images_gpu` is where the GPU sees
 * the images' piece (images_bytes of it, the caller's to zero). Starts the run anew (ng_graph_restart). 0, or -1 for
 * a fixed part out of the shaders' reach or images off their alignment (nothing written then) */
int ng_graph_place(struct ng_graph *g, uint8_t *cpu, uint64_t gpu, uint64_t images_gpu);

/* The next frame is a first one again: after frames of the game the graph did not see */
void ng_graph_restart(struct ng_graph *g);

/* The images of a frame that are not the pack's own, each of the pack's frame size */
struct ng_graph_io {
    const struct ng_image *newer;   /* the game's newest frame */
    const struct ng_image *older;   /* its frame before that; 0 where the pack has no NGP_OLDER image */
    const struct ng_image *scratch; /* a frame nobody reads now; 0 where the pack has no NGP_SCRATCH image. It may be
                                       added[0]: an ADDED list runs behind the REAL list */
    const struct ng_image *added;   /* [count] where the added frames go */
    const float *phase;             /* [count] where each lies between the two frames, 0 .. 1 */
    uint32_t count;                 /* <= slots */
};

/* One frame of the game. Moves the state, takes the next ring place and writes what changes with the frame. Returns
 * the frame's dispatches (the range of ng_graph_emit), or 0 for a missing image or one of another size than the
 * pack's frame (nothing changed then). The first frame after a start runs the real list alone: there is nothing to
 * add a frame from, and ng_graph_adds() says 0. */
uint32_t ng_graph_frame(struct ng_graph *g, uint8_t *cpu, uint64_t gpu, const struct ng_graph_io *io);

/* The added frames the last ng_graph_frame makes */
static inline uint32_t ng_graph_adds(const struct ng_graph *g)
{
    return g->frame_count;
}

/* The most words ng_graph_emit writes for one dispatch */
#define NG_GRAPH_EMIT_WORDS (NG_BARRIER_WORDS + NG_DISPATCH_MAX_WORDS)

/* The words ng_graph_emit writes for all of list `list` (0 .. the pack's list_count - 1): its dispatches with their
 * barriers and flushes, to the word. A frame's passes are its state's real list, and its added list once for each
 * added frame */
uint32_t ng_graph_list_words(const struct ng_graph *g, uint32_t list, int flush_each);

/* The words of dispatch `i` of the last frame: a barrier where one is due, then the dispatch. flush_each != 0: every
 * dispatch ends with its flush; 0: only the last one before a barrier and the last of all. 0, or a negative number */
int ng_graph_emit(struct ng_graph *g, uint64_t gpu, uint32_t i, struct ng_words *w, int flush_each);

#endif
