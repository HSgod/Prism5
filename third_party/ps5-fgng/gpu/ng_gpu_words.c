/* ng_gpu_words.c - the GPU layer, part 1: the words. Pure; see ng_gpu.h.
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "ng_gpu.h"

#include <stddef.h>

/* --- formats ---
 * `word`: the format number of the image descriptor (word 1, bits 20-28).
 * `select`: which stored channel each of x, y, z, w reads (word 3, bits 0-11); a missing channel reads 0, or 1
 * for w. */
#define SEL_R001 0x204u
#define SEL_RG01 0x22cu
#define SEL_RGBA 0xfacu

static const struct {
    uint8_t bytes;
    uint8_t word;
    uint16_t select;
} formats[NG_FMT_COUNT] = {
    [NG_FMT_RGBA8]   = { 4, 56, SEL_RGBA },
    [NG_FMT_RGB10A2] = { 4, 50, SEL_RGBA },
    [NG_FMT_RGBA16F] = { 8, 71, SEL_RGBA },
    [NG_FMT_RG16F]   = { 4, 29, SEL_RG01 },
    [NG_FMT_R16F]    = { 2, 13, SEL_R001 },
    [NG_FMT_R32F]    = { 4, 22, SEL_R001 },
    [NG_FMT_RG8]     = { 2, 14, SEL_RG01 },
    [NG_FMT_R8]      = { 1, 1, SEL_R001 },
};

#define ROW_ALIGN     256u   /* a linear image pads each row to this many bytes */
#define IMAGE_MAX     16384u /* the descriptor's size fields hold 14 bits */

unsigned ng_format_bytes(enum ng_format format)
{
    return (unsigned)format < NG_FMT_COUNT ? formats[format].bytes : 0;
}

int ng_image_linear(struct ng_image *image, enum ng_format format, uint32_t width, uint32_t height)
{
    if ((unsigned)format >= NG_FMT_COUNT || width == 0 || height == 0 || width > IMAGE_MAX || height > IMAGE_MAX)
        return -1;
    const uint32_t texel = formats[format].bytes;
    const uint32_t row = (width * texel + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN;
    image->address = 0;
    image->width = width;
    image->height = height;
    image->pitch = row / texel; /* ROW_ALIGN is a multiple of every texel size */
    image->bytes = (uint64_t)row * height;
    image->format = (uint8_t)format;
    image->layout = NG_LINEAR;
    image->dcc6 = image->dcc7 = 0;
    return 0;
}

#define TILE_TEXELS 128u
#define TILE_BYTES  0x10000u

int ng_image_tiled(struct ng_image *image, enum ng_format format, uint32_t width, uint32_t height)
{
    if ((unsigned)format >= NG_FMT_COUNT || formats[format].bytes != 4 || width == 0 || height == 0 ||
        width > IMAGE_MAX || height > IMAGE_MAX)
        return -1;
    image->address = 0;
    image->width = width;
    image->height = height;
    image->pitch = 0;
    image->bytes = (uint64_t)((width + TILE_TEXELS - 1) / TILE_TEXELS) * ((height + TILE_TEXELS - 1) / TILE_TEXELS) * TILE_BYTES;
    image->format = (uint8_t)format;
    image->layout = NG_TILED;
    image->dcc6 = image->dcc7 = 0;
    return 0;
}

uint64_t ng_tiled_offset(uint32_t width, uint32_t x, uint32_t y)
{
    const uint64_t tile = (uint64_t)(y / TILE_TEXELS) * ((width + TILE_TEXELS - 1) / TILE_TEXELS) + x / TILE_TEXELS;
    x &= TILE_TEXELS - 1, y &= TILE_TEXELS - 1;
    const uint32_t in_x = ((x << 2) & 0x0c) ^ ((x << 5) & 0x380) ^ ((x << 4) & 0x400) ^ ((x << 6) & 0x800) ^ ((x << 9) & 0xa000);
    const uint32_t in_y = ((y << 4) & 0x70) ^ ((y << 5) & 0xf00) ^ ((y << 9) & 0x1000) ^ ((y << 8) & 0x4000);
    return tile * TILE_BYTES + (in_x ^ in_y);
}

/* --- image descriptor ---
 * word 0   address bits 8-39
 * word 1   address bits 40+, format, the low two bits of (width - 1)
 * word 2   the rest of (width - 1), (height - 1), "resource level" bit
 * word 3   channel selectors, type 2D (9 << 28), and for a tiled image the tile mode 27 (64KB_R_X) at bit 20
 * word 4   linear image whose rows are padded: (pitch - 1)
 * word 5   one mip level
 * words 6, 7  zero
 */
#define IMG_RESOURCE_LEVEL 0x80000000u
#define IMG_TYPE_2D        0x90000000u
#define IMG_TILE_64K_R_X   0x01b00000u
#define IMG_ONE_LEVEL      0x00400000u

static void image_words(uint32_t out[8], const struct ng_image *image)
{
    const uint32_t w1 = image->width - 1, h1 = image->height - 1;
    out[0] = (uint32_t)(image->address >> 8);
    out[1] = ((uint32_t)formats[image->format].word << 20) | ((w1 & 3u) << 30) | (uint32_t)(image->address >> 40);
    out[2] = (w1 >> 2) | (h1 << 14) | IMG_RESOURCE_LEVEL;
    out[3] = IMG_TYPE_2D | (image->layout == NG_TILED ? IMG_TILE_64K_R_X : 0u) | formats[image->format].select;
    out[4] = image->layout == NG_LINEAR && image->pitch != image->width ? image->pitch - 1 : 0u;
    out[5] = IMG_ONE_LEVEL;
    out[6] = image->dcc6;
    out[7] = image->dcc7;
}

void ng_desc_storage_image(uint32_t out[8], const struct ng_image *image)
{
    image_words(out, image);
}

/* sampler: word 8 address modes (x, y, z: three bits each), word 9 the LOD range, word 10 the filter, word 11 the
 * border's colour type in bits 30-31.
 * Clamp to edge is 2 in each field. A border is 6 (the AMD register database's SQ_TEX_CLAMP_BORDER), and colour type
 * 0 is transparent black: a sample outside the image reads 0 in every channel, and a bilinear one at the edge mixes
 * with it. The driver ps5-mvfg linked made these words for a Vulkan sampler with a border, and its probe sampled
 * all three colour types on a console; NG's own console test has not run them yet */
#define SMP_CLAMP      (2u | (2u << 3) | (2u << 6))
#define SMP_BORDER     (6u | (6u << 3) | (6u << 6))
#define SMP_LOD_RANGE  0x00fff000u
#define SMP_NEAREST    0x08000000u
#define SMP_BILINEAR   0x09500000u
#define SMP_BORDER_TRANSPARENT_BLACK 0u

void ng_desc_sampled_image_edge(uint32_t out[12], const struct ng_image *image, enum ng_filter filter,
                                enum ng_edge edge)
{
    image_words(out, image);
    out[8] = edge == NG_EDGE_ZERO ? SMP_BORDER : SMP_CLAMP;
    out[9] = SMP_LOD_RANGE;
    out[10] = filter == NG_BILINEAR ? SMP_BILINEAR : SMP_NEAREST;
    out[11] = SMP_BORDER_TRANSPARENT_BLACK;
}

void ng_desc_sampled_image(uint32_t out[12], const struct ng_image *image, enum ng_filter filter)
{
    ng_desc_sampled_image_edge(out, image, filter, NG_EDGE_CLAMP);
}

/* buffers: address, then (uniform) element size 16 and element count, or (storage) the size in bytes */
#define BUF_UNIFORM_FLAGS 0x0004dfacu
#define BUF_STORAGE_FLAGS 0x31016facu

void ng_desc_uniform_buffer(uint32_t out[4], uint64_t address, uint32_t bytes)
{
    out[0] = (uint32_t)address;
    out[1] = (uint32_t)(address >> 32) | (16u << 16);
    out[2] = bytes / 16u;
    out[3] = BUF_UNIFORM_FLAGS;
}

void ng_desc_storage_buffer(uint32_t out[4], uint64_t address, uint32_t bytes)
{
    out[0] = (uint32_t)address;
    out[1] = (uint32_t)(address >> 32);
    out[2] = bytes;
    out[3] = BUF_STORAGE_FLAGS;
}

/* --- shader file --- */

static const struct ngs_binding *bindings_of(const struct ngs_header *shader)
{
    return (const struct ngs_binding *)(shader + 1);
}

const struct ngs_binding *ng_shader_binding(const struct ngs_header *shader, unsigned binding)
{
    const struct ngs_binding *b = bindings_of(shader);
    for (uint32_t i = 0; i < shader->binding_count; i++)
        if (b[i].binding == binding)
            return &b[i];
    return NULL;
}

int ng_shader_check(const void *file, uint32_t file_bytes)
{
    const struct ngs_header *s = file;
    if (file_bytes < sizeof *s || s->magic != NGS_MAGIC)
        return -1;
    if (s->binding_count > 128 || s->header_bytes % 16 != 0 ||
        s->header_bytes < sizeof *s + (uint64_t)s->binding_count * sizeof(struct ngs_binding))
        return -2;
    if (s->code_bytes == 0 || s->code_bytes % 4 != 0 || (uint64_t)s->header_bytes + s->code_bytes > file_bytes)
        return -3;
    if ((s->wave_size != 32 && s->wave_size != 64) || s->user_words > 16)
        return -4;
    if (s->workgroup[0] == 0 || s->workgroup[1] == 0 || s->workgroup[2] == 0)
        return -5;
    if (s->table_user_word != NGS_NO_SLOT && s->table_user_word >= s->user_words)
        return -6;
    if ((s->table_user_word == NGS_NO_SLOT) != (s->binding_count == 0))
        return -7;
    const struct ngs_binding *b = bindings_of(s);
    for (uint32_t i = 0; i < s->binding_count; i++) {
        const unsigned want = b[i].type == NGS_SAMPLED_IMAGE ? 48 : b[i].type == NGS_STORAGE_IMAGE ? 32 : 16;
        if (b[i].type < NGS_UNIFORM_BUFFER || b[i].type > NGS_STORAGE_IMAGE || b[i].stride != want ||
            b[i].offset % 16 != 0 || (uint64_t)b[i].offset + b[i].stride > s->table_bytes)
            return -8;
        if (i && b[i].binding <= b[i - 1].binding)
            return -9;
    }
    return 0;
}

/* --- command words --- */

static uint32_t *take(struct ng_words *w, uint32_t count)
{
    if (w->overflow || (uint64_t)(w->end - w->at) < count) {
        w->overflow = 1;
        return NULL;
    }
    uint32_t *p = w->at;
    w->at += count;
    return p;
}

/* SET_SH_REG: header with the value count, the register index (relative to 0xb000), the values */
static void sh_reg(uint32_t **at, uint32_t reg, const uint32_t *values, uint32_t count)
{
    uint32_t *p = *at;
    p[0] = 0xc0007600u | (count << 16);
    p[1] = (reg - 0xb000u) / 4u;
    for (uint32_t i = 0; i < count; i++)
        p[2 + i] = values[i];
    *at = p + 2 + count;
}

#define REG_COMPUTE_START       0xb810u /* COMPUTE_START_X/Y/Z */
#define REG_COMPUTE_NUM_THREAD  0xb81cu /* COMPUTE_NUM_THREAD_X/Y/Z */
#define REG_COMPUTE_PGM         0xb830u /* COMPUTE_PGM_LO/HI */
#define REG_COMPUTE_RSRC12      0xb848u /* COMPUTE_PGM_RSRC1/2 */
#define REG_COMPUTE_LIMITS      0xb854u /* COMPUTE_RESOURCE_LIMITS */
#define REG_COMPUTE_DEST_EN01   0xb858u /* COMPUTE_DESTINATION_EN_SE0/1 */
#define REG_COMPUTE_DEST_EN23   0xb864u /* COMPUTE_DESTINATION_EN_SE2/3 */
#define REG_COMPUTE_USER_ACCUM  0xb890u /* COMPUTE_USER_ACCUM_0..3 */
#define REG_COMPUTE_RSRC3       0xb8a0u /* COMPUTE_PGM_RSRC3 */
#define REG_COMPUTE_USER_DATA   0xb900u /* COMPUTE_USER_DATA_0.. */

#define OP_DISPATCH_DIRECT 0x15u
#define OP_EVENT_WRITE     0x46u
#define DISPATCH_ENABLE    0x0001u
#define DISPATCH_ORDERED   0x0040u
#define DISPATCH_WAVE32    0x8000u
#define EVENT_CS_PARTIAL_FLUSH 0x407u

int ng_emit_dispatch(struct ng_words *w, const struct ngs_header *s, uint64_t code, uint64_t table,
                     uint32_t groups_x, uint32_t groups_y)
{
    return ng_emit_dispatch_ex(w, s, code, table, groups_x, groups_y, 1);
}

int ng_emit_dispatch_ex(struct ng_words *w, const struct ngs_header *s, uint64_t code, uint64_t table,
                        uint32_t groups_x, uint32_t groups_y, int partial_flush)
{
    if ((code & 0xffu) != 0 || groups_x == 0 || groups_y == 0 || s->user_words > 16)
        return -1;
    uint32_t user[16] = { 0 };
    if (s->table_user_word != NGS_NO_SLOT) {
        if (s->table_user_word >= s->user_words || (uint32_t)(table >> 32) != s->address32_hi)
            return -1;
        user[s->table_user_word] = (uint32_t)table;
    }
    const uint32_t count = NG_DISPATCH_WORDS(s->user_words, partial_flush);
    uint32_t *at = take(w, count);
    if (!at)
        return -2;
    const uint32_t *const first = at;
    const uint32_t zero[4] = { 0, 0, 0, 0 };
    const uint32_t program[2] = { (uint32_t)(code >> 8), (uint32_t)(code >> 40) };
    const uint32_t rsrc12[2] = { s->rsrc1, s->rsrc2 };
    const uint32_t all[2] = { 0xffffffffu, 0xffffffffu };
    sh_reg(&at, REG_COMPUTE_START, zero, 3);
    sh_reg(&at, REG_COMPUTE_NUM_THREAD, s->workgroup, 3);
    sh_reg(&at, REG_COMPUTE_PGM, program, 2);
    sh_reg(&at, REG_COMPUTE_RSRC12, rsrc12, 2);
    sh_reg(&at, REG_COMPUTE_LIMITS, zero, 1);
    sh_reg(&at, REG_COMPUTE_RSRC3, &s->rsrc3, 1);
    if (s->user_words)
        sh_reg(&at, REG_COMPUTE_USER_DATA, user, s->user_words);
    sh_reg(&at, REG_COMPUTE_DEST_EN01, all, 2);
    sh_reg(&at, REG_COMPUTE_DEST_EN23, zero, 2);
    sh_reg(&at, REG_COMPUTE_USER_ACCUM, zero, 4);
    at[0] = 0xc0000000u | (3u << 16) | (OP_DISPATCH_DIRECT << 8);
    at[1] = groups_x;
    at[2] = groups_y;
    at[3] = 1;
    at[4] = DISPATCH_ENABLE | DISPATCH_ORDERED | (s->wave_size == 32 ? DISPATCH_WAVE32 : 0u);
    at += 5;
    if (partial_flush) {
        at[0] = 0xc0000000u | (OP_EVENT_WRITE << 8);
        at[1] = EVENT_CS_PARTIAL_FLUSH;
        at += 2;
    }
    (void)first;
    return (uint32_t)(at - first) == count ? 0 : -1;
}

/* WAIT_REG_MEM64: memory, "greater or equal", on the prefetch parser (what ps5-mvfg ships with; its notes say a
 * base PS5 on old firmware held such a wait until the next vblank, and that the micro engine, 0x06000015, did
 * not: to be measured on a base PS5), 64-bit address, reference, mask, poll interval */
#define WAIT_HEADER   0xc0079300u
#define WAIT_GEQUAL   0x06000115u
#define WAIT_POLL     0x40u

static void wait_words(uint32_t *p, uint64_t address, uint32_t value)
{
    p[0] = WAIT_HEADER;
    p[1] = WAIT_GEQUAL;
    p[2] = (uint32_t)address;
    p[3] = (uint32_t)(address >> 32);
    p[4] = value;
    p[5] = 0;
    p[6] = 0xffffffffu;
    p[7] = 0xffffffffu;
    p[8] = WAIT_POLL;
}

void ng_emit_wait(struct ng_words *w, uint64_t address, uint32_t value)
{
    uint32_t *p = take(w, NG_WAIT_WORDS);
    if (p)
        wait_words(p, address, value);
}

/* RELEASE_MEM: end-of-pipe event 45 with the cache action "invalidate GL1 and GLV", writing a 32-bit value to
 * memory; then the wait for that value */
#define RELEASE_HEADER 0xc0064900u
#define RELEASE_EVENT  0x0000c52du
#define RELEASE_DATA   0x20000000u

void ng_emit_barrier(struct ng_words *w, uint64_t fence, uint32_t value)
{
    uint32_t *p = take(w, NG_BARRIER_WORDS);
    if (!p)
        return;
    p[0] = RELEASE_HEADER;
    p[1] = RELEASE_EVENT;
    p[2] = RELEASE_DATA;
    p[3] = (uint32_t)fence;
    p[4] = (uint32_t)(fence >> 32);
    p[5] = value;
    p[6] = 0;
    p[7] = 0;
    wait_words(p + 8, fence, value);
}

/* RELEASE_MEM as the barrier's, with data select 3: the GPU's 64-bit clock counter in place of a value */
#define STAMP_DATA 0x60000000u

void ng_emit_stamp(struct ng_words *w, uint64_t at)
{
    uint32_t *p = take(w, NG_STAMP_WORDS);
    if (!p)
        return;
    p[0] = RELEASE_HEADER;
    p[1] = RELEASE_EVENT;
    p[2] = STAMP_DATA;
    p[3] = (uint32_t)at;
    p[4] = (uint32_t)(at >> 32);
    p[5] = 0;
    p[6] = 0;
    p[7] = 0;
}

/* RELEASE_MEM: end-of-pipe event 40 with the cache action "write L2 back and invalidate it" (control 0x30c),
 * writing a 32-bit value to memory */
#define DONE_EVENT 0x0030c528u

void ng_emit_done(struct ng_words *w, uint64_t marker, uint32_t value)
{
    uint32_t *p = take(w, NG_DONE_WORDS);
    if (!p)
        return;
    p[0] = RELEASE_HEADER;
    p[1] = DONE_EVENT;
    p[2] = RELEASE_DATA;
    p[3] = (uint32_t)marker;
    p[4] = (uint32_t)(marker >> 32);
    p[5] = value;
    p[6] = 0;
    p[7] = 0;
}
