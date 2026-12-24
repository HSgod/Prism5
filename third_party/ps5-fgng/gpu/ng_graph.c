/* ng_graph.c - a graph pack run (ng_graph.h).
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * No library call and no struct copied whole: this file is part of the core, which has neither.
 */
#include "ng_graph.h"

#define FIXED_ALIGN 256u /* the fence, the block, a shader's code (its address has the low 8 bits zero) */
#define TABLE_ALIGN 64u
#define PACK_MAX    0x4000000u /* 64 MiB: far above any pack, and offsets stay small */

static const uint8_t format_of[NGP_FORMATS] = {
    [NGP_RGBA8] = NG_FMT_RGBA8, [NGP_R8] = NG_FMT_R8, [NGP_RGBA16F] = NG_FMT_RGBA16F,
    [NGP_RG16F] = NG_FMT_RG16F, [NGP_R16F] = NG_FMT_R16F,
};

static uint64_t up(uint64_t value, uint64_t align) /* align: a power of two */
{
    return (value + align - 1) & ~(align - 1);
}

static int inside(const struct ngp_header *h, uint32_t at, uint64_t count, uint32_t size)
{
    return at % 4 == 0 && at >= h->header_bytes && (uint64_t)at + count * size <= h->file_bytes;
}

static const struct ngs_header *shader_at(const uint8_t *file, const struct ngp_shader *s)
{
    return (const struct ngs_header *)(const void *)(file + s->at);
}

static int kind_fits(uint32_t bind_kind, uint32_t ngs_type)
{
    return (bind_kind == NGP_BLOCK && ngs_type == NGS_UNIFORM_BUFFER) ||
           (bind_kind == NGP_READ && ngs_type == NGS_SAMPLED_IMAGE) ||
           (bind_kind == NGP_WRITE && ngs_type == NGS_STORAGE_IMAGE);
}

int ng_graph_check(const void *file, uint64_t bytes)
{
    const uint8_t *f = file;
    const struct ngp_header *h = file;
    if (((uintptr_t)file & 15u) != 0 || bytes < sizeof *h || h->magic != NGP_MAGIC)
        return -1;
    if (h->header_bytes != sizeof *h || h->file_bytes != bytes || bytes > PACK_MAX)
        return -2;
    if (ngp_sum(file, bytes) != h->sum)
        return -3;
    if (h->states == 0 || h->states > NGP_STATES_MAX || h->frame_w == 0 || h->frame_h == 0 || h->frame_w > 16384 ||
        h->frame_h > 16384)
        return -4;
    if (h->image_count == 0 || h->image_count > NGP_IMAGES_MAX || h->shader_count == 0 ||
        h->shader_count > NGP_SHADERS_MAX || h->pass_count == 0 || h->pass_count > NGP_PASSES_MAX ||
        h->list_count != 2 * h->states || h->bind_count > 64u * NGP_PASSES_MAX)
        return -5;
    if (!inside(h, h->images_at, h->image_count, sizeof(struct ngp_image)) ||
        !inside(h, h->shaders_at, h->shader_count, sizeof(struct ngp_shader)) ||
        !inside(h, h->lists_at, h->list_count, sizeof(struct ngp_list)) ||
        !inside(h, h->passes_at, h->pass_count, sizeof(struct ngp_pass)) ||
        !inside(h, h->binds_at, h->bind_count, sizeof(struct ngp_bind)))
        return -6;
    if (h->block_bytes % 16 != 0 || h->block_bytes > NGP_BLOCK_MAX ||
        (h->block_bytes && !inside(h, h->block_at, h->block_bytes, 1)))
        return -7;
    if (h->phase_at != NGP_NONE && (h->phase_at % 4 != 0 || (uint64_t)h->phase_at + 4 > h->block_bytes))
        return -8;
    for (unsigned i = 0; i < sizeof h->reserved / sizeof h->reserved[0]; i++)
        if (h->reserved[i] != 0)
            return -9;

    const struct ngp_image *images = (const void *)(f + h->images_at);
    for (uint32_t i = 0; i < h->image_count; i++) {
        const struct ngp_image *im = &images[i];
        if (im->width == 0 || im->height == 0 || im->width > 16384 || im->height > 16384 || im->format >= NGP_FORMATS ||
            im->role >= NGP_ROLES || im->zero != 0)
            return -10;
        if (im->role != NGP_WORK && (im->width != h->frame_w || im->height != h->frame_h))
            return -10;
    }

    const struct ngp_shader *shaders = (const void *)(f + h->shaders_at);
    uint32_t hi = 0;
    for (uint32_t i = 0; i < h->shader_count; i++) {
        if (shaders[i].at % 16 != 0 || !inside(h, shaders[i].at, shaders[i].bytes, 1) ||
            shaders[i].bytes < sizeof(struct ngs_header))
            return -11;
        if (ng_shader_check(f + shaders[i].at, shaders[i].bytes) != 0)
            return -12;
        const struct ngs_header *sh = shader_at(f, &shaders[i]);
        if (i == 0)
            hi = sh->address32_hi;
        if (sh->address32_hi != hi || sh->table_bytes > 0x4000)
            return -13;
    }

    /* the lists: one after the other over all the passes, one REAL and one ADDED for every state */
    const struct ngp_list *lists = (const void *)(f + h->lists_at);
    uint32_t seen[NGP_LIST_KINDS] = { 0, 0 }, next = 0;
    for (uint32_t i = 0; i < h->list_count; i++) {
        const struct ngp_list *l = &lists[i];
        if (l->kind >= NGP_LIST_KINDS || l->state >= h->states || l->zero != 0)
            return -14;
        if (l->first_pass != next || l->pass_count == 0 || l->pass_count > h->pass_count - next)
            return -15;
        next += l->pass_count;
        if (seen[l->kind] & (1u << l->state))
            return -16;
        seen[l->kind] |= 1u << l->state;
    }
    if (next != h->pass_count)
        return -15;

    const struct ngp_pass *passes = (const void *)(f + h->passes_at);
    const struct ngp_bind *binds = (const void *)(f + h->binds_at);
    for (uint32_t li = 0; li < h->list_count; li++) {
        const struct ngp_list *l = &lists[li];
        for (uint32_t p = l->first_pass; p < l->first_pass + l->pass_count; p++) {
            const struct ngp_pass *pass = &passes[p];
            if (pass->shader >= h->shader_count || pass->groups_x == 0 || pass->groups_y == 0 ||
                pass->first_bind > h->bind_count || pass->bind_count > h->bind_count - pass->first_bind)
                return -17;
            const struct ngs_header *sh = shader_at(f, &shaders[pass->shader]);
            uint32_t given = 0;
            for (uint32_t i = 0; i < pass->bind_count; i++) {
                const struct ngp_bind *b = &binds[pass->first_bind + i];
                if (b->kind >= NGP_BIND_KINDS || b->edge > 1 || b->nearest > 1 || b->zero != 0 ||
                    (i && b->binding <= b[-1].binding))
                    return -18;
                if (b->kind == NGP_BLOCK) {
                    if (h->block_bytes == 0 || b->image != 0 || b->edge || b->nearest)
                        return -18;
                } else {
                    if (b->image >= h->image_count || (b->kind == NGP_WRITE && (b->edge || b->nearest)))
                        return -18;
                    const uint32_t role = images[b->image].role;
                    /* the game's frames are never written, the added frame and the scratch never read; only an
                     * added frame's list has an added frame to write, and the scratch is a frame's list's (it may be
                     * the first added frame's memory) */
                    if (((role == NGP_NEWER || role == NGP_OLDER) && b->kind != NGP_READ) ||
                        ((role == NGP_ADDED || role == NGP_SCRATCH) && b->kind != NGP_WRITE) ||
                        (role == NGP_ADDED && l->kind != NGP_ADDED_LIST) || (role == NGP_SCRATCH && l->kind != NGP_REAL))
                        return -19;
                    for (uint32_t j = 0; j < i; j++) {
                        const struct ngp_bind *o = &binds[pass->first_bind + j];
                        if (o->kind != NGP_BLOCK && o->image == b->image && (o->kind == NGP_WRITE || b->kind == NGP_WRITE))
                            return -21; /* an image a pass writes is bound once */
                    }
                }
                const struct ngs_binding *at = ng_shader_binding(sh, b->binding);
                if (at) { /* a binding the compiler removed is simply not written */
                    if (!kind_fits(b->kind, at->type))
                        return -20;
                    given++;
                }
            }
            if (given != sh->binding_count)
                return -20; /* a binding of the shader the pass says nothing about */
        }
    }
    return 0;
}

/* The pass reads or overwrites what a pass since the last barrier wrote, or overwrites what one read */
static int needs_barrier(const struct ng_graph *g, const struct ngp_pass *pass, const uint32_t *read, const uint32_t *written)
{
    for (uint32_t i = 0; i < pass->bind_count; i++) {
        const struct ngp_bind *b = &g->binds[pass->first_bind + i];
        if (b->kind == NGP_BLOCK)
            continue;
        const uint32_t word = b->image / 32u, bit = 1u << (b->image % 32u);
        if ((written[word] & bit) || (b->kind == NGP_WRITE && (read[word] & bit)))
            return 1;
    }
    return 0;
}

int ng_graph_open(struct ng_graph *g, const void *file, uint64_t bytes, uint32_t frame_w, uint32_t frame_h,
                  uint32_t slots, uint32_t ring, uint32_t image_align)
{
    const int rc = ng_graph_check(file, bytes);
    if (rc != 0)
        return rc;
    const uint8_t *f = file;
    const struct ngp_header *h = file;
    if (slots == 0 || slots > NG_GRAPH_SLOTS_MAX || ring < 2 || ring > NG_GRAPH_RING_MAX || image_align < 256 ||
        (image_align & (image_align - 1)) != 0)
        return -101;
    if (h->frame_w != frame_w || h->frame_h != frame_h)
        return -100;
    if (h->image_count > NG_GRAPH_IMAGES_MAX || h->shader_count > NG_GRAPH_SHADERS_MAX ||
        h->pass_count > NG_GRAPH_PASSES_MAX)
        return -102;

    g->file = f;
    g->pack = h;
    g->images = (const void *)(f + h->images_at);
    g->shaders = (const void *)(f + h->shaders_at);
    g->lists = (const void *)(f + h->lists_at);
    g->passes = (const void *)(f + h->passes_at);
    g->binds = (const void *)(f + h->binds_at);
    g->slots = slots;
    g->ring = ring;
    g->image_align = image_align;
    g->address32_hi = shader_at(f, &g->shaders[0])->address32_hi;
    for (uint32_t i = 0; i < h->list_count; i++)
        g->list_of[g->lists[i].kind][g->lists[i].state] = (uint16_t)i;

    /* the fixed part: fence, block, code, the tables that never change */
    uint64_t at = FIXED_ALIGN;
    g->block_step = (uint32_t)up(h->block_bytes, TABLE_ALIGN);
    g->block_at = (uint32_t)at;
    at += up(h->block_bytes, FIXED_ALIGN);
    for (uint32_t i = 0; i < h->shader_count; i++) {
        g->code_at[i] = (uint32_t)at;
        at += up(shader_at(f, &g->shaders[i])->code_bytes, FIXED_ALIGN);
    }
    g->ring_real = 0;
    g->added_step = 0;
    for (uint32_t li = 0; li < h->list_count; li++) {
        const struct ngp_list *l = &g->lists[li];
        uint32_t read[NG_GRAPH_IMAGES_MAX / 32u], written[NG_GRAPH_IMAGES_MAX / 32u];
        uint32_t changing = 0;
        for (uint32_t i = 0; i < NG_GRAPH_IMAGES_MAX / 32u; i++)
            read[i] = written[i] = 0;
        for (uint32_t p = l->first_pass; p < l->first_pass + l->pass_count; p++) {
            const struct ngp_pass *pass = &g->passes[p];
            uint8_t flags = 0;
            if (p == l->first_pass || needs_barrier(g, pass, read, written)) {
                flags |= NG_GRAPH_BARRIER;
                for (uint32_t i = 0; i < NG_GRAPH_IMAGES_MAX / 32u; i++)
                    read[i] = written[i] = 0;
            }
            if (l->kind == NGP_ADDED_LIST)
                flags |= NG_GRAPH_CHANGES; /* its block and its image are the added frame's own */
            for (uint32_t i = 0; i < pass->bind_count; i++) {
                const struct ngp_bind *b = &g->binds[pass->first_bind + i];
                if (b->kind == NGP_BLOCK)
                    continue;
                (b->kind == NGP_WRITE ? written : read)[b->image / 32u] |= 1u << (b->image % 32u);
                if (g->images[b->image].role != NGP_WORK)
                    flags |= NG_GRAPH_CHANGES;
            }
            g->pass_flags[p] = flags;
            const uint32_t table = (uint32_t)up(shader_at(f, &g->shaders[pass->shader])->table_bytes, TABLE_ALIGN);
            if (flags & NG_GRAPH_CHANGES) {
                g->table_at[p] = changing;
                changing += table;
            } else {
                at = up(at, TABLE_ALIGN);
                g->table_at[p] = (uint32_t)at;
                at += table;
            }
        }
        if (l->kind == NGP_REAL && changing > g->ring_real)
            g->ring_real = changing;
        if (l->kind == NGP_ADDED_LIST && changing > g->added_step)
            g->added_step = changing;
    }
    g->ring_at = (uint32_t)up(at, FIXED_ALIGN);
    g->ring_blocks = slots * g->block_step;
    g->ring_step = (uint32_t)up((uint64_t)g->ring_blocks + g->ring_real + (uint64_t)slots * g->added_step, FIXED_ALIGN);
    g->fixed_bytes = (uint64_t)g->ring_at + (uint64_t)ring * g->ring_step;
    if (g->fixed_bytes > 0x10000000u)
        return -103;

    /* the work images, a piece of their own */
    at = 0;
    g->work_images = 0;
    g->work_bytes = 0;
    for (uint32_t i = 0; i < NGP_ROLES; i++)
        g->uses[i] = 0;
    for (uint32_t i = 0; i < h->image_count; i++) {
        g->image_at[i] = 0;
        g->uses[g->images[i].role] = 1;
        if (g->images[i].role != NGP_WORK)
            continue;
        struct ng_image image;
        if (ng_image_linear(&image, (enum ng_format)format_of[g->images[i].format], g->images[i].width,
                            g->images[i].height) != 0)
            return -103;
        g->image_at[i] = (uint32_t)(at >> 8);
        g->work_images++;
        g->work_bytes += image.bytes;
        at = up(at + image.bytes, image_align);
        if (at > 0x4000000000ull)
            return -103;
    }
    g->images_bytes = at;
    g->images_gpu = 0;
    ng_graph_restart(g);
    g->place = 0;
    g->barrier_no = 0;
    return 0;
}

int ng_graph_reach(const struct ng_graph *g, uint64_t gpu)
{
    return (gpu & 0xffu) == 0 && (uint32_t)(gpu >> 32) == g->address32_hi &&
           (uint32_t)((gpu + g->fixed_bytes - 1) >> 32) == g->address32_hi;
}

int ng_graph_image(const struct ng_graph *g, uint32_t index, struct ng_image *image)
{
    if (index >= g->pack->image_count || g->images[index].role != NGP_WORK)
        return -1;
    if (ng_image_linear(image, (enum ng_format)format_of[g->images[index].format], g->images[index].width,
                        g->images[index].height) != 0)
        return -1;
    image->address = g->images_gpu + ((uint64_t)g->image_at[index] << 8);
    return 0;
}

static void bytes_to(uint8_t *to, const void *from, uint64_t count)
{
    const uint8_t *src = from;
    for (uint64_t i = 0; i < count; i++)
        to[i] = src[i];
}

/* The table of pass `p` at `table`: every binding its shader kept. `block` is the block's GPU address; `io` and
 * `added` stand for the images that are not the pack's own (a table that never changes has neither) */
static void write_table(const struct ng_graph *g, uint8_t *table, uint32_t p, uint64_t block,
                        const struct ng_graph_io *io, const struct ng_image *added)
{
    const struct ngp_pass *pass = &g->passes[p];
    const struct ngs_header *sh = shader_at(g->file, &g->shaders[pass->shader]);
    for (uint32_t i = 0; i < pass->bind_count; i++) {
        const struct ngp_bind *b = &g->binds[pass->first_bind + i];
        const struct ngs_binding *at = ng_shader_binding(sh, b->binding);
        if (!at)
            continue;
        uint32_t words[12];
        uint32_t count = 4;
        if (b->kind == NGP_BLOCK) {
            ng_desc_uniform_buffer(words, block, g->pack->block_bytes);
        } else {
            struct ng_image own;
            const struct ng_image *image = &own;
            const uint32_t role = g->images[b->image].role;
            if (role == NGP_WORK)
                ng_graph_image(g, b->image, &own);
            else if (!io)
                image = 0;
            else
                image = role == NGP_NEWER ? io->newer : role == NGP_OLDER ? io->older : role == NGP_SCRATCH ? io->scratch : added;
            if (!image)
                continue; /* never: such a pass's table is one that changes */
            if (b->kind == NGP_READ) {
                ng_desc_sampled_image_edge(words, image, b->nearest ? NG_NEAREST : NG_BILINEAR,
                                           b->edge ? NG_EDGE_ZERO : NG_EDGE_CLAMP);
                count = 12;
            } else {
                ng_desc_storage_image(words, image);
                count = 8;
            }
        }
        bytes_to(table + at->offset, words, (uint64_t)count * 4);
    }
}

void ng_graph_restart(struct ng_graph *g)
{
    g->state = 0;
    g->frames = 0;
    g->frame_real = g->frame_added = g->frame_count = 0;
}

int ng_graph_place(struct ng_graph *g, uint8_t *cpu, uint64_t gpu, uint64_t images_gpu)
{
    const struct ngp_header *h = g->pack;
    if (!ng_graph_reach(g, gpu) || (images_gpu & (g->image_align - 1u)) != 0)
        return -1;
    g->images_gpu = images_gpu;
    for (uint64_t i = 0; i < g->fixed_bytes; i++)
        cpu[i] = 0;
    if (h->block_bytes)
        bytes_to(cpu + g->block_at, g->file + h->block_at, h->block_bytes);
    for (uint32_t i = 0; i < h->shader_count; i++) {
        const struct ngs_header *sh = shader_at(g->file, &g->shaders[i]);
        bytes_to(cpu + g->code_at[i], (const uint8_t *)sh + sh->header_bytes, sh->code_bytes);
    }
    for (uint32_t p = 0; p < h->pass_count; p++)
        if (!(g->pass_flags[p] & NG_GRAPH_CHANGES))
            write_table(g, cpu + g->table_at[p], p, gpu + g->block_at, 0, 0);
    ng_graph_restart(g);
    g->place = 0;
    return 0;
}

static int frame_sized(const struct ng_graph *g, const struct ng_image *image)
{
    return image && image->width == g->pack->frame_w && image->height == g->pack->frame_h;
}

uint32_t ng_graph_frame(struct ng_graph *g, uint8_t *cpu, uint64_t gpu, const struct ng_graph_io *io)
{
    const struct ngp_header *h = g->pack;
    const uint32_t count = io->count;
    if (!frame_sized(g, io->newer) || count > g->slots || (g->uses[NGP_OLDER] && !frame_sized(g, io->older)) ||
        (g->uses[NGP_SCRATCH] && !frame_sized(g, io->scratch)))
        return 0;
    for (uint32_t k = 0; k < count; k++)
        if (!frame_sized(g, &io->added[k]))
            return 0;
    g->state = (g->state + h->states - 1) % h->states;
    g->place = (g->place + 1) % g->ring;
    const uint64_t place = (uint64_t)g->ring_at + (uint64_t)g->place * g->ring_step;
    const struct ngp_list *real = &g->lists[g->list_of[NGP_REAL][g->state]];
    const struct ngp_list *add = &g->lists[g->list_of[NGP_ADDED_LIST][g->state]];
    for (uint32_t p = real->first_pass; p < real->first_pass + real->pass_count; p++)
        if (g->pass_flags[p] & NG_GRAPH_CHANGES)
            write_table(g, cpu + place + g->ring_blocks + g->table_at[p], p, gpu + g->block_at, io, 0);
    const uint32_t adds = g->frames == 0 ? 0 : count; /* a first frame has nothing before it */
    if (g->frames < 0xffffffffu)
        g->frames++;
    for (uint32_t k = 0; k < adds; k++) {
        const uint64_t block = place + (uint64_t)k * g->block_step;
        if (h->block_bytes) {
            bytes_to(cpu + block, g->file + h->block_at, h->block_bytes);
            if (h->phase_at != NGP_NONE)
                bytes_to(cpu + block + h->phase_at, &io->phase[k], 4);
        }
        const uint64_t tables = place + g->ring_blocks + g->ring_real + (uint64_t)k * g->added_step;
        for (uint32_t p = add->first_pass; p < add->first_pass + add->pass_count; p++)
            write_table(g, cpu + tables + g->table_at[p], p, gpu + block, io, &io->added[k]);
    }
    g->frame_real = real->pass_count;
    g->frame_added = add->pass_count;
    g->frame_count = adds;
    return g->frame_real + adds * g->frame_added;
}

uint32_t ng_graph_list_words(const struct ng_graph *g, uint32_t list, int flush_each)
{
    if (list >= g->pack->list_count)
        return 0;
    const struct ngp_list *l = &g->lists[list];
    uint32_t words = 0;
    for (uint32_t n = 0; n < l->pass_count; n++) {
        const uint32_t p = l->first_pass + n;
        const struct ngs_header *sh = shader_at(g->file, &g->shaders[g->passes[p].shader]);
        const int last = n + 1 == l->pass_count || (g->pass_flags[p + 1] & NG_GRAPH_BARRIER); /* as ng_graph_emit */
        words += ((g->pass_flags[p] & NG_GRAPH_BARRIER) ? NG_BARRIER_WORDS : 0u) + NG_DISPATCH_WORDS(sh->user_words, flush_each || last);
    }
    return words;
}

int ng_graph_emit(struct ng_graph *g, uint64_t gpu, uint32_t i, struct ng_words *w, int flush_each)
{
    const uint32_t total = g->frame_real + g->frame_count * g->frame_added;
    if (i >= total)
        return -1;
    const int is_added = i >= g->frame_real;
    const uint32_t slot = is_added ? (i - g->frame_real) / g->frame_added : 0;
    const uint32_t n = is_added ? (i - g->frame_real) % g->frame_added : i;
    const struct ngp_list *l = &g->lists[g->list_of[is_added ? NGP_ADDED_LIST : NGP_REAL][g->state]];
    const uint32_t p = l->first_pass + n;
    const struct ngp_pass *pass = &g->passes[p];
    const struct ngs_header *sh = shader_at(g->file, &g->shaders[pass->shader]);
    uint64_t table = gpu + g->table_at[p];
    if (g->pass_flags[p] & NG_GRAPH_CHANGES)
        table = gpu + g->ring_at + (uint64_t)g->place * g->ring_step + g->ring_blocks +
                (is_added ? g->ring_real + (uint64_t)slot * g->added_step : 0) + g->table_at[p];
    if (g->pass_flags[p] & NG_GRAPH_BARRIER)
        ng_emit_barrier(w, gpu, ++g->barrier_no);
    /* the last dispatch before a barrier keeps its flush: the barrier then finds every wave before it finished */
    const int last = n + 1 == l->pass_count || (g->pass_flags[p + 1] & NG_GRAPH_BARRIER);
    const int rc = ng_emit_dispatch_ex(w, sh, gpu + g->code_at[pass->shader], table, pass->groups_x, pass->groups_y,
                                       flush_each || last);
    return rc != 0 ? rc : w->overflow ? -2 : 0;
}
