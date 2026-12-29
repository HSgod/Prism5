/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 * Host tests for exact Ghost of Yotei Base/02.002.000 support:
 * GY06 journal pair capture, GY23/24 source DCC + owned metadata,
 * GY25 segmented injection safety, GY26 running-LSFG budget.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"
#include "core/core_internal.h"
#include "gpu/flip_pacer.h"
#include "gpu/gpu_internal.h"
#include "gpu/gy06_capture.h"
#include "gpu/gy25_segment.h"
#include "gpu/gy_scope.h"
size_t opti_inject_emit_gy06_reg_hook(uint8_t *buf, size_t cap, uint64_t data_va);

static uint8_t g_meta_buf[2][0x200000];
static uint32_t g_meta_alloc, g_meta_free;
static uint32_t g_scan_alloc, g_scan_free;
static uint32_t g_unreg_calls;
static uint64_t g_alloc_bytes_total;
static uint32_t g_current_buf = 3u;

typedef struct GyRegCall {
    int32_t set, start, count;
    void   *data[2];
    void   *metadata[2];
    void   *reserved0[2];
    uint8_t attr[OPTI_VIDEO_OUT_ATTR_BYTES];
} GyRegCall;
static GyRegCall g_reg_calls[16];
static uint32_t  g_reg_call_count;
static int       g_reg_reject_owned_once;
static int       g_reg_return_override;

static int32_t gy_mock_dmem_alloc(void *ctx, uint64_t bytes, uint64_t align,
                                  int64_t *phys_out, void **va_out) {
    (void)ctx;
    (void)align;
    g_alloc_bytes_total += bytes;
    if (bytes == (UINT64_C(0x200000))) {
        if (g_meta_alloc >= 2u) {
            return -1;
        }
        *phys_out = (int64_t)(0x11000000 + (int)g_meta_alloc * 0x200000);
        *va_out   = g_meta_buf[g_meta_alloc++];
        return 0;
    }
    if (bytes == (UINT64_C(32) << 20)) {
        const uint32_t s = g_scan_alloc++;
        *phys_out = (int64_t)(0x30000000 + (int64_t)s * 0x2000000);
        *va_out   = (void *)(uintptr_t)(UINT64_C(0x600000000) + (uint64_t)s * 0x2000000);
        return 0;
    }
    return -1;
}

static void gy_mock_dmem_free(void *ctx, int64_t phys, void *va, uint64_t bytes) {
    (void)ctx;
    (void)phys;
    (void)va;
    if (bytes == (UINT64_C(0x200000))) {
        g_meta_free++;
    } else if (bytes == (UINT64_C(32) << 20)) {
        g_scan_free++;
    }
}

static int32_t gy_mock_get_res_status(int32_t handle, void *status_out) {
    uint32_t *res = (uint32_t *)status_out;
    (void)handle;
    res[0] = 3840u;
    res[1] = 2160u;
    return 0;
}

static int32_t gy_mock_get_flip_status(int32_t handle, uint64_t status[16]) {
    (void)handle;
    memset(status, 0, 16u * sizeof(uint64_t));
    status[7] = (uint64_t)g_current_buf;
    return 0;
}

static void gy_mock_set_attr2(void *attr80, uint64_t fmt, uint32_t tile, uint32_t w,
                              uint32_t h, uint64_t o, uint32_t dcc, uint64_t r4) {
    uint64_t *a = (uint64_t *)attr80;
    (void)tile;
    (void)r4;
    memset(a, 0, OPTI_VIDEO_OUT_ATTR_BYTES);
    a[1] = (uint64_t)w << 32;
    a[2] = h;
    a[3] = o;
    a[4] = fmt;
    a[6] = dcc;
}

static int32_t gy_mock_register(int32_t handle, int32_t set, int32_t start, void *buffers,
                                int32_t count, void *attr80, int32_t category, void *option) {
    GyRegCall *c = NULL;
    (void)handle;
    (void)category;
    (void)option;
    if (g_reg_call_count < 16u) {
        c = &g_reg_calls[g_reg_call_count++];
        memset(c, 0, sizeof(*c));
        c->set = set;
        c->start = start;
        c->count = count;
        if (buffers && count >= 1) {
            const OptiVideoOutBuffer *gb = (const OptiVideoOutBuffer *)buffers;
            uint32_t i;
            for (i = 0u; i < 2u && i < (uint32_t)count; ++i) {
                c->data[i]      = gb[i].data;
                c->metadata[i]  = gb[i].metadata;
                c->reserved0[i] = gb[i].reserved0;
            }
        }
        if (attr80) {
            memcpy(c->attr, attr80, OPTI_VIDEO_OUT_ATTR_BYTES);
        }
    }
    if (g_reg_return_override != 0) {
        return g_reg_return_override;
    }
    if (g_reg_reject_owned_once && set == 3) {
        g_reg_reject_owned_once = 0;
        return (int32_t)0x8029001f;
    }
    return 0;
}

static int32_t gy_mock_unregister(int32_t handle, int32_t set) {
    (void)handle;
    (void)set;
    g_unreg_calls++;
    return 0;
}

static uint64_t g_mock_now_ns = UINT64_C(1000000000);
static uint64_t gy_mock_now_ns(void *ctx) {
    (void)ctx;
    return g_mock_now_ns += UINT64_C(1000000);
}

static uint32_t g_label_word;
static uint32_t g_fake_pkt[32];
static uint32_t g_orig_flip_calls;
static uint32_t g_vo_submit_calls;
static int32_t gy_mock_vo_submit_flip(int32_t handle, int32_t idx, int32_t mode, int64_t arg) {
    (void)handle; (void)idx; (void)mode; (void)arg;
    g_vo_submit_calls++;
    return 0;
}
static uint64_t gy_mock_orig_flip(void *dcb, int32_t handle, int32_t idx,
                                  int32_t mode, int64_t arg, uint64_t r9) {
    (void)dcb; (void)handle; (void)idx; (void)mode; (void)arg; (void)r9;
    g_orig_flip_calls++;
    return (uint64_t)(uintptr_t)g_fake_pkt;
}
static uint32_t *gy_mock_release_mem(void *dcb, uint8_t event, int16_t ctrl, uint64_t a,
                                     int8_t b, void *c, uint32_t d, uint64_t e,
                                     uint16_t f, uint16_t g, int8_t h, int32_t i) {
    (void)dcb; (void)event; (void)ctrl; (void)a; (void)b; (void)c; (void)d;
    (void)e; (void)f; (void)g; (void)h; (void)i;
    return g_fake_pkt;
}
static uint32_t g_seg_chunk[80][4096];
static unsigned g_seg_chunk_i, g_seg_chunk_limit;
static void gy_mock_seg_reset(unsigned limit) {
    g_seg_chunk_i = 0u;
    g_seg_chunk_limit = limit;
    memset(g_seg_chunk, 0, sizeof(g_seg_chunk));
}
static uint32_t *gy_mock_cb_nop(void *dcb, uint32_t words) {
    OptiAgcCbHead *cb = (OptiAgcCbHead *)dcb;
    uint32_t      *at;
    if (!cb || !words || words > 4096u) {
        return NULL;
    }
    if (!cb->up || (size_t)(cb->down - cb->up) < words) {
        if (g_seg_chunk_i >= g_seg_chunk_limit) {
            return NULL;
        }
        cb->bottom = cb->up = &g_seg_chunk[g_seg_chunk_i++][0];
        cb->down = cb->top = cb->bottom + 4096;
    }
    at = cb->up;
    memset(at, 0, (size_t)words * sizeof(uint32_t));
    cb->up += words;
    return at;
}
static void gy_reset_mocks(void) {
    g_meta_alloc = 0u;
    g_meta_free = 0u;
    g_scan_alloc = 0u;
    g_scan_free = 0u;
    g_unreg_calls = 0u;
    g_alloc_bytes_total = 0u;
    g_reg_call_count = 0u;
    g_reg_reject_owned_once = 0;
    g_reg_return_override = 0;
    g_current_buf = 3u;
    g_orig_flip_calls = 0u;
    g_vo_submit_calls = 0u;
    memset(g_fake_pkt, 0, sizeof(g_fake_pkt));
    memset(g_reg_calls, 0, sizeof(g_reg_calls));
    memset(g_meta_buf, 0x11, sizeof(g_meta_buf));
}

static void gy_test_attr(uint64_t attr[10], uint64_t fmt, uint64_t dcc) {
    memset(attr, 0, 10u * sizeof(uint64_t));
    attr[0] = 0u;
    attr[1] = UINT64_C(3840) << 32;
    attr[2] = 2160u;
    attr[3] = 8u;
    attr[4] = fmt;
    attr[5] = 0u;
    attr[6] = dcc;
    attr[7] = attr[8] = attr[9] = 0u;
}

static void gy_init_pacer(OptiFlipPacer *p, int gy12_active, const OptiGy06Journal *journal) {
    OptiFlipPacerConfig cfg;
    OptiFlipPacerOps    ops;
    memset(p, 0, sizeof(*p));
    memset(&cfg, 0, sizeof(cfg));
    memset(&ops, 0, sizeof(ops));
    cfg.gy05_capture         = 1u;
    cfg.gy06_journal         = journal != NULL ? 1u : 0u;
    cfg.gy12_active          = gy12_active ? 1u : 0u;
    cfg.early_swap_data_va   = journal ? (uint64_t)(uintptr_t)journal : 0u;
    cfg.gpu_label_va         = (uint64_t)(uintptr_t)&g_label_word;
    cfg.orig_flip_va         = (uint64_t)(uintptr_t)gy_mock_orig_flip;
    ops.vo_get_res_status    = gy_mock_get_res_status;
    ops.vo_get_flip_status   = gy_mock_get_flip_status;
    ops.vo_submit_flip       = gy_mock_vo_submit_flip;
    ops.agc_release_mem      = gy_mock_release_mem;
    ops.agc_cb_nop           = gy_mock_cb_nop;
    ops.vo_set_buf_attr2     = gy_mock_set_attr2;
    ops.vo_register_buffers2 = gy_mock_register;
    ops.vo_unregister_buffers = gy_mock_unregister;
    ops.dmem_alloc           = gy_mock_dmem_alloc;
    ops.dmem_free            = gy_mock_dmem_free;
    ops.now_ns               = gy_mock_now_ns;
    assert(opti_flip_pacer_init(p, &cfg, &ops) == 0);
}

static void make_journal(OptiGy06Journal *j, int overlap) {
    uint64_t attr[10];
    memset(j, 0, sizeof(*j));
    j->magic = OPTI_GY06_JOURNAL_MAGIC;
    j->next = 4u;
    j->orig_fn = UINT64_C(0x800541920);
    gy_test_attr(attr, UINT64_C(0x8100000022000000), 0x208u);
    j->entries[0].done = 1u; j->entries[0].rc = 0; j->entries[0].handle = 9;
    j->entries[0].set_index = 0; j->entries[0].start_index = 0; j->entries[0].count = 2;
    j->entries[1].done = 1u; j->entries[1].rc = 0; j->entries[1].handle = 9;
    j->entries[1].set_index = 1; j->entries[1].start_index = 2; j->entries[1].count = 2;
    j->entries[1].captured = 1u;
    j->entries[1].buf_va[0] = UINT64_C(0x740000000);
    j->entries[1].buf_va[1] = UINT64_C(0x742000000);
    j->entries[1].metadata = UINT64_C(0x760000000);
    memcpy(j->entries[1].attr80, attr, sizeof(attr));
    j->entries[2].done = 1u; j->entries[2].rc = 0; j->entries[2].handle = 9;
    j->entries[2].set_index = 2; j->entries[2].start_index = 4; j->entries[2].count = 2;
    j->entries[3] = j->entries[1];
    j->entries[3].buf_va[0] = UINT64_C(0x744000000);
    j->entries[3].buf_va[1] = UINT64_C(0x746000000);
    if (overlap) {
        j->entries[3].start_index = 3;
    }
}

static void test_gy06_journal_and_live_capture(void) {
    static OptiFlipPacer p;
    static OptiGy06Journal j;
    OptiVideoOutBuffer gb[2];
    uint64_t attr[10];
    uint64_t base[2];
    uint32_t gen = 0u, hdr = 0u;

    gy_reset_mocks();
    make_journal(&j, 0);
    assert(opti_gy06_survives(&j, 1u) == 0); /* later duplicate replaces it */
    assert(opti_gy06_survives(&j, 3u) == 1);
    gy_init_pacer(&p, 1, &j);
    p.reg_hook_installed = 1u;
    (void)opti_flip_pacer_step_worker(&p);
    assert(p.gy05_target_valid == 1u && p.swap_captured == 1u);
    assert(p.swap_set_index == 1 && p.swap_start_index == 2 && p.swap_buf_count == 2u);
    assert(p.scanout_width == 3840u && p.scanout_height == 2160u && p.scanout_hdr == 1u);
    assert((uint64_t)(uintptr_t)p.game_swap_va[0] == UINT64_C(0x744000000));
    assert((uint64_t)(uintptr_t)p.game_swap_va[1] == UINT64_C(0x746000000));
    assert(opti_flip_pacer_gy10_pair(&p, base, &gen, &hdr) == 1);
    assert(base[0] == UINT64_C(0x744000000) && base[1] == UINT64_C(0x746000000));
    assert(gen != 0u && hdr == 1u);
    opti_flip_pacer_shutdown(&p);

    /* Overlap invalidates the older surviving candidate completely. */
    gy_reset_mocks();
    make_journal(&j, 1);
    assert(opti_gy06_survives(&j, 1u) == 0);
    gy_init_pacer(&p, 1, &j);
    p.reg_hook_installed = 1u;
    (void)opti_flip_pacer_step_worker(&p);
    assert(p.gy05_target_valid == 0u && p.swap_captured == 0u);
    opti_flip_pacer_shutdown(&p);

    /* Live set 1 / start 2 / count 2 registration captures the exact pair. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x700000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x702000000);
    gy_test_attr(attr, UINT64_C(0x8000000022000000), 0u);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(p.gy05_target_valid == 1u && p.swap_captured == 1u && p.scanout_hdr == 0u);
    assert(g_reg_call_count == 1u && g_reg_calls[0].set == 1 &&
           g_reg_calls[0].start == 2 && g_reg_calls[0].count == 2);
    /* Wrong format invalidates the captured pair fail-closed. */
    attr[4] = UINT64_C(0x8100000022000001);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(p.gy05_target_valid == 0u && p.swap_captured == 0u);
    opti_flip_pacer_shutdown(&p);
    puts("GY06 journal/live pair capture PASS");
}

static void test_gy23_metadata_and_source_dcc(void) {
    static OptiFlipPacer p;
    OptiVideoOutBuffer gb[2];
    uint64_t attr[10], base[2];
    uint32_t gen = 0u, hdr = 0u;
    uint32_t i;

    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    memset(gb, 0, sizeof(gb));
    gb[0].data     = (void *)(uintptr_t)UINT64_C(0x700000000);
    gb[1].data     = (void *)(uintptr_t)UINT64_C(0x704000000);
    gb[0].metadata = (void *)(uintptr_t)UINT64_C(0x702000000); /* +32 MiB */
    gy_test_attr(attr, UINT64_C(0x8100000022000000), 0x208u);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(p.gy05_target_valid == 1u && p.scanout_hdr == 1u);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_FSR3) == 0);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_LSFG) == 0);
    assert(opti_flip_pacer_gy23_next(&p) == 2);
    assert(p.gy23_variant == 2u && p.gy12_source_gen == p.swap_gen);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_FSR3) == 1);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_LSFG) == 1);
    assert(opti_flip_pacer_gy10_pair(&p, base, &gen, &hdr) == 1);
    assert(base[0] == UINT64_C(0x700000000) && base[1] == UINT64_C(0x704000000));
    {
        const uint64_t meta[2] = { UINT64_C(0x702000000), UINT64_C(0x706000000) };
        for (i = 0u; i < 2u; ++i) {
            const uint32_t *w = p.game_swap_descs[i].words;
            assert(opti_tsharp_base_addr(w) == base[i]);
            assert(opti_tsharp_width(w) == 3840u && opti_tsharp_height(w) == 2160u);
            assert(opti_tsharp_format(w) == 50u && opti_tsharp_swizzle_mode(w) == 27u);
            assert(w[6] == ((2u << 15) | (1u << 21) | (1u << 22) |
                            ((uint32_t)((meta[i] >> 8) & 0xffu) << 24)));
            assert(w[7] == (uint32_t)(meta[i] >> 16));
        }
    }

    opti_flip_pacer_set_enabled(&p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    g_reg_call_count = 0u;
    g_meta_alloc = 0u; g_scan_alloc = 0u;
    g_meta_free = 0u; g_scan_free = 0u;
    assert(opti_flip_pacer_ensure_buffers(&p) == 0);
    assert(p.buffers_registered == 1u);
    assert(p.reg_set_index == 3 && p.reg_start_index == 12);
    assert(p.gen_buf_count == 2u && p.gen_bufs[0] == 12 && p.gen_bufs[1] == 13);
    assert(g_meta_alloc == 2u && g_scan_alloc == 2u);
    assert(p.scanout_alloc_count == 2u && p.scanout_bytes == (UINT64_C(32) << 20));
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == (UINT64_C(68) << 20));
    assert(g_reg_call_count == 1u && g_reg_calls[0].set == 3 &&
           g_reg_calls[0].start == 12 && g_reg_calls[0].count == 2);
    assert(g_reg_calls[0].metadata[0] == (uint8_t *)p.gy23_meta_va[0] + 0x8000u);
    assert(g_reg_calls[0].metadata[1] == (uint8_t *)p.gy23_meta_va[1] + 0x8000u);
    assert(g_reg_calls[0].reserved0[0] == NULL && g_reg_calls[0].reserved0[1] == NULL);
    {
        uint64_t reg_attr[10];
        memcpy(reg_attr, g_reg_calls[0].attr, sizeof(reg_attr));
        assert(reg_attr[6] == 0x208u);
    }
    /* Re-ensuring/re-applying the same generator never double-counts metadata
     * or reallocates already owned planes. */
    assert(opti_flip_pacer_ensure_buffers(&p) == 0);
    assert(opti_flip_pacer_gy23_next(&p) == 2);
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == (UINT64_C(68) << 20));
    assert(g_meta_alloc == 2u && g_scan_alloc == 2u &&
           g_meta_free == 0u && g_scan_free == 0u);
    for (i = 0u; i < 2u; ++i) {
        const uint8_t *m = (const uint8_t *)p.gy23_meta_va[i];
        assert(m != NULL && m[0] == 0xFFu && m[0x7FFFu] == 0xFFu &&
               m[0x8000u] == 0xFFu && m[(UINT64_C(0x200000)) - 1u] == 0xFFu);
    }
    opti_flip_pacer_shutdown(&p);
    assert(g_meta_free == 2u && g_scan_free == 2u);
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == 0u);

    /* Missing/out-of-range metadata delta fails closed before any allocation. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gb[0].metadata = (void *)(uintptr_t)(UINT64_C(0x700000000) + (UINT64_C(48) << 20));
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(opti_flip_pacer_gy23_next(&p) == 0);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_FSR3) == 0);
    opti_flip_pacer_set_enabled(&p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(&p) == 0);
    assert(p.buffers_registered == 0u && g_scan_alloc == 0u && g_meta_alloc == 0u);
    opti_flip_pacer_shutdown(&p);

    /* Uncompressed source (DCC word 0): GY09 native-built attr, no metadata. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gb[0].metadata = NULL;
    gy_test_attr(attr, UINT64_C(0x8000000022000000), 0u);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_FSR3) == 1);
    assert(opti_flip_pacer_gy12_source_ready(&p, OPTI_FG_LSFG) == 1);
    opti_flip_pacer_set_enabled(&p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    g_reg_call_count = 0u; g_meta_alloc = 0u; g_scan_alloc = 0u;
    assert(opti_flip_pacer_ensure_buffers(&p) == 0);
    assert(p.buffers_registered == 1u && p.reg_set_index == 3 && p.reg_start_index == 12);
    assert(g_meta_alloc == 0u && g_scan_alloc == 2u && g_reg_call_count == 1u);
    assert(p.scanout_alloc_count == 2u && p.scanout_bytes == (UINT64_C(32) << 20));
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == (UINT64_C(64) << 20));
    assert(g_reg_calls[0].metadata[0] == NULL && g_reg_calls[0].metadata[1] == NULL);
    assert(g_reg_calls[0].reserved0[0] == NULL && g_reg_calls[0].reserved0[1] == NULL);
    {
        uint64_t reg_attr[10];
        memcpy(reg_attr, g_reg_calls[0].attr, sizeof(reg_attr));
        assert(reg_attr[6] == 0u && reg_attr[4] == UINT64_C(0x8000000022000000));
    }
    opti_flip_pacer_shutdown(&p);
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == 0u);

    /* Partial GY23 metadata allocation failure releases the first plane,
     * scanouts, and ownership accounting without leaked credits. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gb[0].metadata = (void *)(uintptr_t)UINT64_C(0x702000000);
    gy_test_attr(attr, UINT64_C(0x8100000022000000), 0x208u);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(opti_flip_pacer_gy23_next(&p) == 2);
    opti_flip_pacer_set_enabled(&p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    g_meta_alloc = 1u; /* first plane succeeds, second fails */
    assert(opti_flip_pacer_ensure_buffers(&p) == -2);
    assert(p.buffers_registered == 0u && p.scanout_alloc_count == 0u);
    assert(p.gy23_meta_va[0] == NULL && p.gy23_meta_va[1] == NULL);
    assert(g_meta_alloc == 2u && g_meta_free == 1u);
    assert(g_scan_alloc == 2u && g_scan_free == 2u);
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == 0u);
    opti_flip_pacer_shutdown(&p);
    assert(opti_flip_pacer_owned_dmem_bytes(&p) == 0u);

    /* Native opt=0 registration refusal retries once with opt=8, fail-closed. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gy_test_attr(attr, UINT64_C(0x8000000022000000), 0u);
    assert(opti_flip_pacer_on_register_buffers2(&p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    opti_flip_pacer_set_enabled(&p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    g_reg_call_count = 0u; g_reg_reject_owned_once = 1;
    assert(opti_flip_pacer_ensure_buffers(&p) == 0);
    assert(p.buffers_registered == 1u && g_reg_call_count == 2u);
    assert(g_reg_calls[0].set == 3 && g_reg_calls[0].start == 12);
    assert(g_reg_calls[1].set == 3 && g_reg_calls[1].start == 12);
    {
        uint64_t a0[10], a1[10];
        memcpy(a0, g_reg_calls[0].attr, sizeof(a0));
        memcpy(a1, g_reg_calls[1].attr, sizeof(a1));
        assert(a0[3] == 0u && a1[3] == 8u);
    }
    opti_flip_pacer_shutdown(&p);

    /* DCC descriptor words reach the LSFG ng_image only through keep_src_dcc. */
    {
        OptiGfx10Desc desc;
        uint32_t out[8];
        uint64_t addr = 0u;
        memset(&desc, 0, sizeof(desc));
        opti_tsharp_build_scanout(desc.words, UINT64_C(0x700000000), 3840u, 2160u, 1, 1);
        desc.words[6] = 0x80610000u;
        desc.words[7] = 0x50071u;
        desc.valid = 1u;
        assert(opti_gpu_fg_test_lsfg_desc_image(&desc, 3840u, 2160u, 1u, 1u, out, &addr) == 0);
        assert(addr == UINT64_C(0x700000000) && out[6] == 0x80610000u && out[7] == 0x50071u);
        assert(opti_gpu_fg_test_lsfg_desc_image(&desc, 3840u, 2160u, 1u, 0u, out, &addr) == 0);
        assert(addr == UINT64_C(0x700000000) && out[6] == 0u && out[7] == 0u);
    }
    puts("GY23/GY24 metadata + source DCC + output registration PASS");
}

static void gy_init_pipe_for_lsfg(OptiGpuPipeline *pipe, OptiFlipPacer *pacer, int gy_gate) {
    memset(pipe, 0, sizeof(*pipe));
    memset(pacer, 0, sizeof(*pacer));
    assert(opti_gpu_pipeline_init(pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe->keep_running_lsfg = gy_gate ? 1u : 0u;
    pacer->cfg.gy12_active = gy_gate ? 1u : 0u;
    opti_gpu_pipeline_attach_flip_pacer(pipe, pacer);
}

static void gy_test_dmem(OptiDmemSnapshot *d, uint64_t free_mib) {
    memset(d, 0, sizeof(*d));
    d->console_model      = (uint32_t)OPTI_CONSOLE_BASE;
    d->free_probe_ok      = 1u;
    d->total_bytes        = UINT64_C(12288) << 20;
    d->total_free_bytes   = free_mib << 20;
    d->largest_free_bytes = d->total_free_bytes;
    d->safe_budget_bytes  = UINT64_C(2048) << 20;
    d->ownership_sampled  = 1u;
    d->vk_at_probe        = 0u;
    d->scanout_at_probe   = UINT64_C(64) << 20; /* 2 owned GY scanout buffers */
}

static void test_gy26_budget_hypothesis(void) {
    static OptiGpuPipeline pipe, pipe2, pipe3, pipe4, pipe5;
    static OptiFlipPacer   pacer, pacer2, pacer3, pacer4, pacer5;
    OptiConfig             cfg;
    OptiDmemSnapshot       dm, dm2, dm3, dm4, dm5;
    void                  *state_before;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    gy_init_pipe_for_lsfg(&pipe, &pacer, 1);
    gy_test_dmem(&dm, 4096u);
    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    /* Start LSFG while truly free memory satisfies 68 + 80 MiB. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.fg_vram_bytes == (UINT64_C(68) << 20));
    assert(opti_gpu_fg_test_keep_src_dcc(pipe.fg_state) == 1);
    state_before = pipe.fg_state;

    /* After LSFG owns its direct work memory (subtracted by live probe), the
     * normal evaluator credits only 64 MiB scanout: raw 82 + 64 = 146 < 148,
     * so it asks OFF. GY26 keep preserves the running instance at >=32 MiB. */
    dm.total_free_bytes   = UINT64_C(82) << 20;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state == state_before);
    assert(pipe.fg_vram_bytes == (UINT64_C(68) << 20));
    assert(pipe.fg_oom_disabled == 0u);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") != NULL);

    /* Next tick and same-mode reconfigure (new generation) stay stable. */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_state == state_before && pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    cfg.generation++;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_state == state_before && pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);

    /* Exact gate off: raw 82 no longer rescued and running LSFG is released. */
    gy_init_pipe_for_lsfg(&pipe2, &pacer2, 0);
    gy_test_dmem(&dm2, 4096u);
    {
        OptiConfig c2 = cfg;
        c2.generation = 1u;
        assert(opti_gpu_worker_tick(&pipe2, &c2, &dm2) == 0);
        assert(pipe2.fg_mode == (uint32_t)OPTI_FG_LSFG);
        assert(opti_gpu_fg_test_keep_src_dcc(pipe2.fg_state) == 0);
        dm2.total_free_bytes = UINT64_C(82) << 20;
        dm2.largest_free_bytes = dm2.total_free_bytes;
        assert(opti_gpu_worker_tick(&pipe2, &c2, &dm2) == 0);
        assert(pipe2.fg_mode == (uint32_t)OPTI_FG_OFF && pipe2.fg_state == NULL);
        assert(strstr(pipe2.last_degradation_reason, "GY26 fg change") != NULL ||
               pipe2.last_degradation_reason[0] != '\0');
    }

    /* User OFF/release: no request means LSFG is retired normally. */
    cfg.fg_mode = (uint32_t)OPTI_FG_OFF;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);

    /* Re-request at raw 82 cannot start without the 148 MiB start gate. */
    cfg.fg_mode = (uint32_t)OPTI_FG_LSFG;
    cfg.generation++;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_oom_disabled == 1u);

    /* Start gate fresh pipe: 147 MiB fails, 148 MiB starts. */
    gy_init_pipe_for_lsfg(&pipe3, &pacer3, 1);
    gy_test_dmem(&dm3, 147u);
    {
        OptiConfig c3 = cfg;
        c3.generation = 2u;
        assert(opti_gpu_worker_tick(&pipe3, &c3, &dm3) == 0);
        assert(pipe3.fg_mode == (uint32_t)OPTI_FG_OFF && pipe3.fg_oom_disabled == 1u);
        dm3.total_free_bytes = UINT64_C(148) << 20;
        dm3.largest_free_bytes = dm3.total_free_bytes;
        assert(opti_gpu_worker_tick(&pipe3, &c3, &dm3) == 0);
        assert(pipe3.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe3.fg_state != NULL);
    }

    /* Floor: exactly 32 MiB real free kept; 32 MiB - 1 retires. */
    gy_init_pipe_for_lsfg(&pipe4, &pacer4, 1);
    gy_test_dmem(&dm4, 148u);
    {
        OptiConfig c4 = cfg;
        c4.generation = 3u;
        assert(opti_gpu_worker_tick(&pipe4, &c4, &dm4) == 0);
        assert(pipe4.fg_mode == (uint32_t)OPTI_FG_LSFG);
        dm4.total_free_bytes = UINT64_C(32) << 20;
        dm4.largest_free_bytes = dm4.total_free_bytes;
        assert(opti_gpu_worker_tick(&pipe4, &c4, &dm4) == 0);
        assert(pipe4.fg_mode == (uint32_t)OPTI_FG_LSFG);
        dm4.total_free_bytes = (UINT64_C(32) << 20) - 1u;
        dm4.largest_free_bytes = dm4.total_free_bytes;
        assert(opti_gpu_worker_tick(&pipe4, &c4, &dm4) == 0);
        assert(pipe4.fg_mode == (uint32_t)OPTI_FG_OFF && pipe4.fg_state == NULL);
    }

    /* Real OOM/zero free releases; unavailable probe never uses keep helper. */
    gy_init_pipe_for_lsfg(&pipe5, &pacer5, 1);
    gy_test_dmem(&dm5, 148u);
    {
        OptiConfig c5 = cfg;
        c5.generation = 4u;
        OptiBudgetDecision bd;
        assert(opti_gpu_worker_tick(&pipe5, &c5, &dm5) == 0);
        assert(pipe5.fg_mode == (uint32_t)OPTI_FG_LSFG);
        dm5.total_free_bytes = 0u;
        dm5.largest_free_bytes = 0u;
        assert(opti_gpu_worker_tick(&pipe5, &c5, &dm5) == 0);
        assert(pipe5.fg_mode == (uint32_t)OPTI_FG_OFF && pipe5.fg_state == NULL);
        dm5.free_probe_ok = 0u;
        opti_dmem_evaluate_budget(&dm5, &c5, 0u, UINT64_C(68) << 20, UINT64_C(68) << 20, &bd);
        assert(opti_dmem_keep_running_lsfg(&dm5, &c5, (uint32_t)OPTI_FG_LSFG,
                                           (uint32_t)OPTI_FG_MULT_X2,
                                           UINT64_C(68) << 20, UINT64_C(68) << 20, &bd) == 0);
    }

    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    opti_gpu_pipeline_attach_flip_pacer(&pipe2, NULL);
    opti_gpu_pipeline_attach_flip_pacer(&pipe3, NULL);
    opti_gpu_pipeline_attach_flip_pacer(&pipe4, NULL);
    opti_gpu_pipeline_attach_flip_pacer(&pipe5, NULL);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    assert(opti_gpu_pipeline_shutdown_checked(&pipe2));
    assert(opti_gpu_pipeline_shutdown_checked(&pipe3));
    assert(opti_gpu_pipeline_shutdown_checked(&pipe4));
    assert(opti_gpu_pipeline_shutdown_checked(&pipe5));
    puts("GY26 running-LSFG budget before/after/reconfigure/release/OOM PASS");
}

static void test_gy23_metadata_budget_accounting(void) {
    static OptiGpuPipeline pipe;
    static OptiFlipPacer   pacer;
    OptiVideoOutBuffer     gb[2];
    uint64_t               attr[10];
    OptiConfig             cfg;
    OptiDmemSnapshot       dm;

    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    /* Real compressed GY23 registration allocates 2x32 MiB scanout + 2x2 MiB
     * metadata = 68 MiB pacer-owned DMEM. */
    gy_reset_mocks();
    gy_init_pacer(&pacer, 1, NULL);
    memset(gb, 0, sizeof(gb));
    gb[0].data     = (void *)(uintptr_t)UINT64_C(0x700000000);
    gb[1].data     = (void *)(uintptr_t)UINT64_C(0x704000000);
    gb[0].metadata = (void *)(uintptr_t)UINT64_C(0x702000000);
    gy_test_attr(attr, UINT64_C(0x8100000022000000), 0x208u);
    assert(opti_flip_pacer_on_register_buffers2(&pacer, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(opti_flip_pacer_gy23_next(&pacer) == 2);
    opti_flip_pacer_set_enabled(&pacer, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(&pacer) == 0);
    assert(pacer.buffers_registered == 1u);
    assert(opti_flip_pacer_owned_dmem_bytes(&pacer) == (UINT64_C(68) << 20));
    /* This host test drives only budget accounting; skip the swap-FG block
     * build path that would overwrite the degradation reason with missing-pack text. */
    pacer.swap_captured  = 0u;
    pacer.swap_buf_count = 0u;

    memset(&pipe, 0, sizeof(pipe));
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);
    pipe.keep_running_lsfg = 1u;
    opti_gpu_pipeline_attach_flip_pacer(&pipe, &pacer);

    opti_config_init_defaults(&cfg);
    cfg.upscaler      = (uint32_t)OPTI_UPSCALER_OFF;
    cfg.fg_mode       = (uint32_t)OPTI_FG_LSFG;
    cfg.fg_multiplier = (uint32_t)OPTI_FG_MULT_X2;
    cfg.output_width  = 3840u;
    cfg.output_height = 2160u;

    gy_test_dmem(&dm, 4096u);
    dm.ownership_sampled = 0u;
    dm.scanout_at_probe  = 0u;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG && pipe.fg_state != NULL);
    assert(pipe.fg_vram_bytes == (UINT64_C(68) << 20));

    /* The module probe snapshots pacer ownership via the shared helper, so
     * metadata is included once. Sampled ownership is paired with the sampled
     * free probe and must be used alone (never add current metadata on top). */
    dm.ownership_sampled  = 1u;
    dm.scanout_at_probe   = UINT64_C(64) << 20; /* stale scanout-only sample */
    dm.total_free_bytes   = UINT64_C(80) << 20;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") != NULL); /* 80+64<148 */
    dm.scanout_at_probe   = opti_flip_pacer_owned_dmem_bytes(&pacer);
    assert(dm.scanout_at_probe == (UINT64_C(68) << 20));
    dm.total_free_bytes   = UINT64_C(80) << 20;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") == NULL); /* 80+68=148 */
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") == NULL);
    dm.total_free_bytes   = UINT64_C(79) << 20;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") != NULL); /* 79+68<148 */

    /* 32 MiB keep floor remains based on true free memory with GY23 active. */
    dm.total_free_bytes   = UINT64_C(32) << 20;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_LSFG);
    assert(strstr(pipe.last_degradation_reason, "keep LSFG") != NULL);
    dm.total_free_bytes   = (UINT64_C(32) << 20) - 1u;
    dm.largest_free_bytes = dm.total_free_bytes;
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dm) == 0);
    assert(pipe.fg_mode == (uint32_t)OPTI_FG_OFF && pipe.fg_state == NULL);

    opti_gpu_pipeline_attach_flip_pacer(&pipe, NULL);
    assert(opti_gpu_pipeline_shutdown_checked(&pipe));
    opti_flip_pacer_shutdown(&pacer);
    assert(opti_flip_pacer_owned_dmem_bytes(&pacer) == 0u);
    assert(g_meta_free == 2u && g_scan_free == 2u);
    puts("GY23 metadata ownership alloc/switch/free + budget thresholds PASS");
}

static uint32_t *gy_pacer_prepare_big_lsfg(OptiFlipPacer *p, uint32_t n) {
    uint32_t *big = (uint32_t *)calloc(32768u, sizeof(uint32_t));
    uint32_t pos = 0u;
    assert(big != NULL);
    while (pos < n) {
        if (n - pos >= 9u) {
            uint32_t k;
            big[pos] = 0xC0000000u | (7u << 16) | 0x7600u;
            for (k = 1u; k < 9u; k++) {
                big[pos + k] = pos + k;
            }
            pos += 9u;
        } else {
            big[pos++] = 0xFFFF1000u;
        }
    }
    p->swap_captured = 1u;
    p->swap_gen = 1u;
    p->swap_buf_count = 2u;
    p->swap_start_index = 2;
    p->swap_set_index = 1;
    p->scanout_width = 3840u;
    p->scanout_height = 2160u;
    p->scanout_hdr = 0u;
    p->gy05_target_valid = 1u;
    p->prev_game_buf = 2; /* warmup flip uses buf 3; measured flip buf 2 -> slot 0, prev 3 */
    p->swap_fg_ready = 1u;
    p->swap_fg_built_gen = 1u;
    p->swap_fg_built_mode = (uint32_t)OPTI_FG_LSFG;
    p->swap_fg_mult = 2u;
    p->swap_fg_rot_count = 2u;
    p->swap_fg_out_parity = 0u;
    p->swap_fg_min_words = n;
    p->swap_fg_valid[0][0] = 1u;
    p->swap_fg_prev_idx[0][0] = 3;
    p->swap_fg_word_count[0][0] = n;
    p->swap_fg_adds[0][0] = 1u;
    p->swap_fg_gen_buf0[0][0] = 12;
    p->swap_fg_gen_buf1[0][0] = -1;
    p->swap_fg_real_buf[0][0] = -1;
    p->swap_fg_lsfg_gen[0][0] = 1u;
    p->swap_fg_large[0][0] = 1u;
    p->swap_fg_barrier_count[0][0] = 1u;
    p->swap_fg_barrier_offs[0][0][0] = 0u;
    p->lsfg_block_gen = 1u;
    p->lsfg_ready_gen = 1u;
    p->lsfg_fg_words = big;
    p->lsfg_fg_cap = 32768u;
    return big;
}

static void gy_test_pacer_with_owned_pair(OptiFlipPacer *p) {
    OptiVideoOutBuffer gb[2];
    uint64_t attr[10];
    memset(gb, 0, sizeof(gb));
    gb[0].data = (void *)(uintptr_t)UINT64_C(0x700000000);
    gb[1].data = (void *)(uintptr_t)UINT64_C(0x704000000);
    gy_test_attr(attr, UINT64_C(0x8000000022000000), 0u);
    assert(opti_flip_pacer_on_register_buffers2(p, 9, 1, 2, gb, 2, attr, 0, NULL) == 0);
    assert(p->gy05_target_valid && p->swap_captured);
    opti_flip_pacer_set_enabled(p, 1, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(opti_flip_pacer_ensure_buffers(p) == 0);
    assert(p->buffers_registered && p->gen_buf_count == 2u &&
           p->gen_bufs[0] == 12 && p->gen_bufs[1] == 13);
}

static void test_gy25_pacer_segmented_and_fallback(void) {
    static OptiFlipPacer p;
    static uint32_t body[256];
    uint32_t *big;
    OptiAgcCbHead cb;
    const uint32_t n = 21971u;
    uint64_t ret;

    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gy_test_pacer_with_owned_pair(&p);
    big = gy_pacer_prepare_big_lsfg(&p, n);
    gy_mock_seg_reset(64u);
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &body[0];
    cb.top    = &body[256];
    cb.up     = &body[16];
    cb.down   = &body[64]; /* 48 words room: too small for normal inline */
    g_seg_chunk_i = 0u;
    /* Flip 1 is the normal one-frame warmup (no injection yet). */
    assert(opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 3, 1, 99, 0) != 0u);
    assert(p.pub_seq == 1u && p.prev_game_buf == 3);
    /* Flip 2 has next_seq=2 and buf 2 after prev 3: segmented path runs. */
    p.swap_fg_ready = 1u;
    p.lsfg_ready_gen = 1u;
    p.swap_fg_built_mode = (uint32_t)OPTI_FG_LSFG;
    p.swap_fg_valid[0][0] = 1u;
    p.swap_fg_prev_idx[0][0] = 3;
    p.swap_fg_lsfg_gen[0][0] = 1u;
    g_seg_chunk_i = 0u;
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &body[0];
    cb.top    = &body[256];
    cb.up     = &body[16];
    cb.down   = &body[64];
    assert(opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 2, 1, 100, 0) != 0u);
    assert(p.gy25_seg_failed == 0u);
    assert(p.gy25_seg_count > 20u);
    assert(p.gy25_seg_words == n);
    assert(p.stat_flip_fg_injected == 1u);
    assert(p.swap_fg_fence_counter == 1u);
    /* Confirm the segmented destination is whole and in source order. */
    {
        uint32_t seen = 0u;
        unsigned c;
        for (c = 0u; c < g_seg_chunk_i && seen < n; ++c) {
            uint32_t used = 0u;
            while (used < 4096u && seen < n && g_seg_chunk[c][used] != 0u) {
                const uint32_t pk = opti_gy25_packet_words(big + seen, n - seen);
                uint32_t k;
                assert(pk > 0u && used + pk <= 4096u);
                for (k = 0u; k < pk; k++) {
                    const uint32_t expect = (seen + k == 5u || seen + k == 12u)
                                                ? 1u : big[seen + k];
                    assert(g_seg_chunk[c][used + k] == expect);
                }
                used += pk;
                seen += pk;
            }
        }
        assert(seen == n);
    }
    /* The next flip ring slot owns the generated scanout buffer. */
    {
        const OptiFlipSlot *s = &p.ring[p.pub_seq % OPTI_FLIP_RING_SIZE];
        assert(s->seq == p.pub_seq && s->gen_count == 1u && s->gen_buf_idx == 12);
    }
    opti_flip_pacer_shutdown(&p);

    /* Refusal: third chunk unavailable => only NOPs, no partial execution,
     * real-only frame queued, failure latched, and re-enable clears it. */
    gy_reset_mocks();
    gy_init_pacer(&p, 1, NULL);
    gy_test_pacer_with_owned_pair(&p);
    big = gy_pacer_prepare_big_lsfg(&p, n);
    gy_mock_seg_reset(2u);
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &body[0];
    cb.top    = &body[256];
    cb.up     = &body[16];
    cb.down   = &body[64];
    assert(opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 3, 1, 199, 0) != 0u);
    assert(p.pub_seq == 1u && p.prev_game_buf == 3);
    p.swap_fg_ready = 1u;
    p.lsfg_ready_gen = 1u;
    p.swap_fg_built_mode = (uint32_t)OPTI_FG_LSFG;
    p.swap_fg_valid[0][0] = 1u;
    p.swap_fg_prev_idx[0][0] = 3;
    p.swap_fg_lsfg_gen[0][0] = 1u;
    memset(&cb, 0, sizeof(cb));
    cb.bottom = &body[0];
    cb.top    = &body[256];
    cb.up     = &body[16];
    cb.down   = &body[64];
    gy_mock_seg_reset(2u);
    ret = opti_flip_pacer_on_agc_set_flip(&p, &cb, 9, 2, 1, 200, 0);
    assert(ret != 0u);
    assert(p.gy25_seg_failed == 3u); /* GY25 reason: no_chunk */
    assert(p.gy25_seg_count == 0u);
    assert(p.stat_flip_fg_injected == 0u);
    assert(p.prev_game_buf == 2);
    {
        const OptiFlipSlot *s = &p.ring[p.pub_seq % OPTI_FLIP_RING_SIZE];
        assert(s->seq == p.pub_seq && s->gen_count == 0u && s->gen_buf_idx < 0);
    }
    opti_flip_pacer_set_enabled(&p, 0, (uint32_t)OPTI_FG_MULT_X2, 0);
    assert(p.gy25_seg_failed == 0u);
    assert(p.gy25_seg_count == 0u);
    opti_flip_pacer_shutdown(&p);
    puts("GY25 pacer segmented injection + fail-closed fallback PASS");
}

static void test_gy06_emitter_and_scope(void) {
    uint8_t stub[OPTI_GY06_STUB_CAP];
    size_t len;
    assert(opti_inject_emit_gy06_reg_hook(stub, 16u, UINT64_C(0x1000)) == 0u);
    assert(opti_inject_emit_gy06_reg_hook(stub, sizeof(stub), 0u) == 0u);
    len = opti_inject_emit_gy06_reg_hook(stub, sizeof(stub), UINT64_C(0x12345678));
    assert(len > 100u && len <= OPTI_GY06_STUB_CAP);
    assert(stub[0] == 0x41u && stub[1] == 0x54u); /* push r12 */
    assert(stub[len - 5u] == 0x41u && stub[len - 4u] == 0x5cu &&
           stub[len - 3u] == 0x41u && stub[len - 2u] == 0xffu && stub[len - 1u] == 0x23u);
    assert(stub[2] == 0x49u && stub[3] == 0xbbu);
    assert(opti_gy_exact_scope("PPSA26344", "02.002.000", (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope("PPSA26344", NULL, (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope(NULL, "02.002.000", (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope("PPSA26344", "02.003.000", (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope("PPSA26344", "02.002.000 ", (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope("PPSA26344", "02.002.000", (uint32_t)OPTI_CONSOLE_PRO));
    assert(!opti_gy_exact_scope("PPSA263440", "02.002.000", (uint32_t)OPTI_CONSOLE_BASE));
    assert(!opti_gy_exact_scope("PPSA25286", "02.002.000", (uint32_t)OPTI_CONSOLE_BASE));
    puts("GY06 emitter + exact scope PASS");
}

int main(void) {
    test_gy06_journal_and_live_capture();
    test_gy23_metadata_and_source_dcc();
    test_gy25_pacer_segmented_and_fallback();
    test_gy26_budget_hypothesis();
    test_gy23_metadata_budget_accounting();
    test_gy06_emitter_and_scope();
    puts("[PASS] test_gy_pacer");
    return 0;
}
