/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit tests for the GPU pipeline:
 *   - Safe PM4 packet walker & WAIT_REG_MEM 4-condition verifier (zero GPU hang risk)
 *   - Same-length dispatch NOP replacement
 *   - 100 MHz GPU timestamp packet encoder & telemetry aggregation
 *   - Anti-Lag v3 analytical pre-input pacing & FG subframe interpolation ratios
 *   - 8-slot lock-free worker-ring inline DCB injection & rest-mode pause/resume
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "core/core_internal.h"
#include "gpu/gpu_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static uint32_t pkt3_hdr(uint32_t opcode, uint32_t total_words) {
    assert(total_words >= 2u);
    return (3u << 30) | ((total_words - 2u) << 16) | ((opcode & 0xFFu) << 8);
}

static void emit_dispatch_direct(uint32_t *buf, size_t *pos, uint32_t gx, uint32_t gy, uint32_t gz) {
    buf[(*pos)++] = pkt3_hdr(0x15u, 5u);
    buf[(*pos)++] = gx;
    buf[(*pos)++] = gy;
    buf[(*pos)++] = gz;
    buf[(*pos)++] = 0x00000001u;
}

static void emit_release_mem_val32(uint32_t *buf, size_t *pos, uint64_t addr, uint32_t val) {
    buf[(*pos)++] = pkt3_hdr(0x49u, 8u);
    buf[(*pos)++] = 0x0000C52Du; /* event word */
    buf[(*pos)++] = (1u << 29);  /* DATA_SEL = 1 (32-bit value), DST_SEL = 0 (memory) */
    buf[(*pos)++] = (uint32_t)(addr & 0xFFFFFFFFu);
    buf[(*pos)++] = (uint32_t)(addr >> 32);
    buf[(*pos)++] = val;
    buf[(*pos)++] = 0u;
    buf[(*pos)++] = 0u;
}

static void emit_release_mem_timestamp(uint32_t *buf, size_t *pos, uint64_t addr) {
    buf[(*pos)++] = pkt3_hdr(0x49u, 8u);
    buf[(*pos)++] = 0x0030C528u;
    buf[(*pos)++] = (3u << 29);  /* DATA_SEL = 3 (timestamp - unknown static value) */
    buf[(*pos)++] = (uint32_t)(addr & 0xFFFFFFFFu);
    buf[(*pos)++] = (uint32_t)(addr >> 32);
    buf[(*pos)++] = 0u;
    buf[(*pos)++] = 0u;
    buf[(*pos)++] = 0u;
}

static void emit_dma_data_imm(uint32_t *buf, size_t *pos, uint64_t dst_addr, uint32_t val, uint32_t bytes) {
    buf[(*pos)++] = pkt3_hdr(0x50u, 7u);
    /* CP_SYNC (31) | SRC_SEL=2 DATA (30:29) | DST_SEL=0 addr (21:20) */
    buf[(*pos)++] = (1u << 31) | (2u << 29);
    buf[(*pos)++] = val;
    buf[(*pos)++] = 0u;
    buf[(*pos)++] = (uint32_t)(dst_addr & 0xFFFFFFFFu);
    buf[(*pos)++] = (uint32_t)(dst_addr >> 32);
    buf[(*pos)++] = bytes & 0x1FFFFFu;
}

static void emit_wait_reg_mem(uint32_t *buf,
                              size_t   *pos,
                              uint32_t  func,
                              uint32_t  mem_space,
                              uint32_t  engine,
                              uint64_t  addr,
                              uint32_t  ref,
                              uint32_t  mask) {
    buf[(*pos)++] = pkt3_hdr(0x3Cu, 7u);
    buf[(*pos)++] = (func & 7u) | ((mem_space & 3u) << 4) | ((engine & 1u) << 8);
    buf[(*pos)++] = (uint32_t)(addr & 0xFFFFFFFFu);
    buf[(*pos)++] = (uint32_t)(addr >> 32);
    buf[(*pos)++] = ref;
    buf[(*pos)++] = mask;
    buf[(*pos)++] = 0x10u;
}

static OPTI_TEST_NOINLINE void test_pm4_safe_dispatch_nop(void) {
    uint32_t words[64];
    size_t   n = 0u;
    /* SET_SH_REG (0x76, 4 words) + DISPATCH_DIRECT (240x135 = 1920x1080 in 8x8 tiles) + NOP1 */
    words[n++] = pkt3_hdr(0x76u, 4u);
    words[n++] = 0x200u;
    words[n++] = 0x11112222u;
    words[n++] = 0x33334444u;
    emit_dispatch_direct(words, &n, 240u, 135u, 1u);
    words[n++] = OPTI_PM4_NOP1;

    OptiPm4WalkReport rep;
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_OK);
    assert(rep.dispatch_count == 1u);
    assert(rep.dispatch_offsets[0] == 4u);
    assert(rep.dispatch_sizes[0] == 5u);
    assert(opti_pm4_dispatches_match_8x8(words, n, &rep, 1920u, 1080u, 3840u, 2160u) == 1);

    uint32_t orig_set_reg = words[0];
    uint32_t nopped = opti_pm4_nop_dispatches(words, n, &rep);
    assert(nopped == 1u);
    assert(words[0] == orig_set_reg);
    /* Header at offset 4 must now be Type-3 NOP (opcode 0x10) of same length (5 words -> count=3) */
    assert(words[4] == pkt3_hdr(0x10u, 5u));
}

static OPTI_TEST_NOINLINE void test_pm4_wait_reg_mem_rules(void) {
    const uint64_t fence_addr = UINT64_C(0x0000001000040000);
    uint32_t       words[64];
    uint32_t       backup[64];
    size_t         n;
    OptiPm4WalkReport rep;

    /* Case 1: WAIT_REG_MEM satisfied by earlier RELEASE_MEM immediate 32-bit value -> OK */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_release_mem_val32(words, &n, fence_addr, 7u);
    emit_wait_reg_mem(words, &n, 5u /* >= */, 1u /* mem */, 1u /* PFP */, fence_addr, 7u, 0xFFFFFFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_OK);
    assert(rep.wait_count == 1u);

    /* Case 2: WAIT_REG_MEM satisfied by earlier DMA_DATA immediate fill -> OK */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_dma_data_imm(words, &n, fence_addr, 0xA5A50001u, 16u);
    emit_wait_reg_mem(words, &n, 3u /* == */, 1u /* mem */, 0u /* ME */, fence_addr, 1u, 0x0000FFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_OK);

    /* Case 3: WAIT_REG_MEM with NO prior CP write (shader-dependent wait!) -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_wait_reg_mem(words, &n, 3u, 1u, 1u, fence_addr, 1u, 0xFFFFFFFFu);
    memcpy(backup, words, n * sizeof(uint32_t));
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);
    assert(opti_pm4_nop_dispatches(words, n, &rep) == 0u);
    assert(memcmp(words, backup, n * sizeof(uint32_t)) == 0);

    /* Case 4: Prior RELEASE_MEM value does NOT satisfy wait (5 >= 9 is false) -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_release_mem_val32(words, &n, fence_addr, 5u);
    emit_wait_reg_mem(words, &n, 5u /* >= */, 1u, 1u, fence_addr, 9u, 0xFFFFFFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);

    /* Case 5: Intervening RELEASE_MEM timestamp clobbers fence address -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_release_mem_val32(words, &n, fence_addr, 9u);
    emit_release_mem_timestamp(words, &n, fence_addr);
    emit_wait_reg_mem(words, &n, 5u, 1u, 1u, fence_addr, 9u, 0xFFFFFFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);

    /* Case 6: Register wait (mem_space=0) -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_wait_reg_mem(words, &n, 3u, 0u /* reg */, 0u, 0x00001000u, 1u, 0xFFFFFFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);

    /* Case 7: Unaligned memory address -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 160u, 90u, 1u);
    emit_release_mem_val32(words, &n, fence_addr + 2u, 1u);
    emit_wait_reg_mem(words, &n, 3u, 1u, 1u, fence_addr + 2u, 1u, 0xFFFFFFFFu);
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);
}

static OPTI_TEST_NOINLINE void test_pm4_refused_and_malformed(void) {
    uint32_t          words[32] = {0};
    OptiPm4WalkReport rep;

    /* Empty range -> OPTI_PM4_LONG */
    opti_pm4_walk(words, 0u, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_LONG);

    /* INDIRECT_BUFFER (0x3F) -> REFUSED */
    size_t n = 0u;
    emit_dispatch_direct(words, &n, 64u, 64u, 1u);
    words[n++] = pkt3_hdr(0x3Fu, 4u);
    words[n++] = 0x1000u;
    words[n++] = 0u;
    words[n++] = 16u;
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);
    assert(rep.refused_opcode == 0x3Fu);

    /* COND_EXEC (0x22) -> REFUSED */
    n = 0u;
    emit_dispatch_direct(words, &n, 64u, 64u, 1u);
    words[n++] = pkt3_hdr(0x22u, 5u);
    words[n++] = 0u;
    words[n++] = 0u;
    words[n++] = 0u;
    words[n++] = 4u;
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_REFUSED);

    /* Truncated packet running past buffer end -> BROKEN */
    n = 0u;
    words[n++] = pkt3_hdr(0x15u, 5u);
    words[n++] = 1u;
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_BROKEN);

    /* Valid state packets with zero dispatches -> NODISP */
    n = 0u;
    words[n++] = OPTI_PM4_NOP1;
    opti_pm4_walk(words, n, &rep);
    assert(rep.verdict == (uint32_t)OPTI_PM4_NODISP);
}

static OPTI_TEST_NOINLINE void test_gpu_telemetry_and_antilag(void) {
    OptiGpuTelemetry telem;
    opti_gpu_telem_init(&telem);

    uint32_t ts_pkt[8];
    opti_gpu_telem_encode_ts_packet(ts_pkt, UINT64_C(0x0000001000200000));
    assert(ts_pkt[0] == pkt3_hdr(0x49u, 8u));
    assert(ts_pkt[3] == 0x00200000u);
    assert(ts_pkt[4] == 0x00000010u);

    for (uint64_t i = 0u; i < 10u; ++i) {
        OptiGpuFrameSample s;
        memset(&s, 0, sizeof(s));
        s.frame_id        = i + 1u;
        s.cpu_ts_ns       = (i + 1u) * UINT64_C(33333333); /* ~30 real FPS */
        s.ts_before_orig  = 1000000u;
        s.ts_before_block = 1150000u; /* 1.50 ms at 100 MHz */
        s.ts_after_block  = 1270000u; /* 1.20 ms at 100 MHz */
        s.ts_after_fg     = 1350000u; /* 0.80 ms at 100 MHz */
        s.generated_count = 1u;       /* x2 FG -> ~60 total FPS */
        s.valid_orig      = 1u;
        s.valid_block     = 1u;
        s.valid_fg        = 1u;
        opti_gpu_telem_record(&telem, &s);
    }

    OptiGpuStats st;
    opti_gpu_telem_compute(&telem, &st);
    assert(st.real_fps > 28.0f && st.real_fps < 32.0f);
    assert(st.total_fps > 56.0f && st.total_fps < 64.0f);
    assert(fabsf(st.upscaler_gpu_ms - 1.2f) < 0.05f);
    assert(fabsf(st.original_upscaler_gpu_ms - 1.5f) < 0.05f);

    OptiGpuFrameSample resumed = {0};
    resumed.cpu_ts_ns = 10u * UINT64_C(33333333) + UINT64_C(500000000);
    resumed.valid_rcas = 1u;
    resumed.ts_before_rcas = 1000u;
    resumed.ts_after_block = 101000u;
    opti_gpu_telem_record(&telem, &resumed);
    opti_gpu_telem_compute(&telem, &st);
    assert(st.frame_time_ms > 33.0f && st.rcas_gpu_ms == 1.0f && st.fg_gpu_ms > 0.0f);
    resumed.cpu_ts_ns += UINT64_C(501000000);
    resumed.valid_rcas = 0u;
    opti_gpu_telem_record(&telem, &resumed);
    opti_gpu_telem_compute(&telem, &st);
    assert(st.real_fps == 0.0f && st.frame_time_ms == 0.0f && st.original_upscaler_gpu_ms == 0.0f);
    assert(st.upscaler_gpu_ms == 0.0f && st.rcas_gpu_ms == 0.0f && st.fg_gpu_ms == 0.0f);
    resumed.cpu_ts_ns += UINT64_C(20000000);
    resumed.ts_before_block = 1000u;
    resumed.valid_block = 1u;
    opti_gpu_telem_record(&telem, &resumed);
    opti_gpu_telem_compute(&telem, &st);
    assert(st.real_fps == 50.0f && st.frame_time_ms == 20.0f && st.upscaler_gpu_ms == 1.0f);
    static OptiRuntimeTelemetry win;
    for (unsigned i = 1u; i < 20u; ++i) {
        resumed.cpu_ts_ns += i == 19u ? 60000000u : 30000000u;
        opti_gpu_telem_record(&telem, &resumed);
    }
    opti_gpu_telem_compute_window(&telem, &st, &win);
    assert(win.frame_intervals == 20u && win.frame_p50_cs_ms == 3000u);
    assert(win.frame_p95_cs_ms == 3000u && win.frame_p99_cs_ms == 6000u && win.frame_slow_count == 1u);
    resumed.cpu_ts_ns += 500000001u;
    opti_gpu_telem_record(&telem, &resumed);
    opti_gpu_telem_compute_window(&telem, &st, &win);
    assert(!win.frame_intervals);

    OptiAntiLag al;
    opti_antilag_init(&al);
    assert(opti_antilag_compute_sleep_ns(&al, 100000000u, 1u, 1u, 90000000u, 16666667u, 0) == 0u);
    assert(fabsf(opti_fg_subframe_t(1u, 2u) - 0.5f) < 0.001f);
    assert(fabsf(opti_fg_subframe_t(1u, 3u) - (1.0f / 3.0f)) < 0.001f);
    assert(fabsf(opti_fg_subframe_t(2u, 3u) - (2.0f / 3.0f)) < 0.001f);
}

static OPTI_TEST_NOINLINE void test_gpu_pipeline_worker_ring(void) {
    opti_backend_reset_registry();
    opti_backend_register_builtins();
    opti_fg_backend_reset_registry();
    opti_fg_backend_register_builtins();

    static OptiGpuPipeline pipe;
    memset(&pipe, 0, sizeof(pipe));
    assert(opti_gpu_pipeline_init(&pipe, (uint32_t)OPTI_CONSOLE_BASE) == 0);

    OptiConfig cfg;
    opti_config_init_defaults(&cfg);
    cfg.upscaler               = (uint32_t)OPTI_UPSCALER_FSR31;
    cfg.fg_mode                = (uint32_t)OPTI_FG_FSR3;
    cfg.fg_multiplier          = (uint32_t)OPTI_FG_MULT_X2;
    cfg.skip_original_upscaler = 1u;

    OptiDmemSnapshot dmem;
    memset(&dmem, 0, sizeof(dmem));
    dmem.console_model     = (uint32_t)OPTI_CONSOLE_BASE;
    dmem.total_bytes       = UINT64_C(12438) << 20;
    dmem.total_free_bytes  = UINT64_C(2048) << 20;
    dmem.safe_budget_bytes = UINT64_C(1024) << 20;

    /* Prepare synthetic DCB: 8 words reserved for before-timestamp + game's upscaler dispatch */
    static uint32_t dcb[8192];
    memset(dcb, 0, sizeof(dcb));
    size_t dpos = 8u;
    emit_dispatch_direct(dcb, &dpos, 160u, 90u, 1u);

    OptiFrameInputs fin;
    opti_frame_inputs_init(&fin);
    fin.frame_index             = 1u;
    fin.render_width            = 1280u;
    fin.render_height           = 720u;
    fin.output_width            = 3840u;
    fin.output_height           = 2160u;
    fin.color.valid             = 1u;
    fin.color.words[0]          = 0x1000u;
    fin.depth.valid             = 1u;
    fin.depth.words[0]          = 0x2000u;
    fin.motion_vectors.valid    = 1u;
    fin.motion_vectors.words[0] = 0x3000u;
    fin.output.valid            = 1u;
    fin.output.words[0]         = 0x4000u;
    fin.dcb_ptr_before          = &dcb[8];
    fin.dcb_ptr_after           = &dcb[dpos];
    fin.dcb_end                 = &dcb[8192];
    fin.dcb_room_words          = (uint32_t)(8192u - dpos);

    /* Frame 1 publishes live T# descriptors (returns 0 while ring warms up) -> worker builds slots */
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);
    assert(opti_gpu_worker_tick(&pipe, &cfg, &dmem) == 0);

    /* Frame 2 consumes ready inline PM4 block & safely NOPs original dispatch */
    dpos = 8u;
    emit_dispatch_direct(dcb, &dpos, 160u, 90u, 1u);
    fin.frame_index    = 2u;
    fin.dcb_ptr_before = &dcb[8];
    fin.dcb_ptr_after  = &dcb[dpos];
    int injected       = opti_gpu_on_frame_after(&pipe, &fin);
    assert(injected == 1);
    assert(dcb[8] == pkt3_hdr(0x10u, 5u)); /* original dispatch safely NOP'd */

    /* Rest-mode pause must suppress all DCB injection immediately */
    opti_gpu_pipeline_pause(&pipe);
    dpos = 8u;
    emit_dispatch_direct(dcb, &dpos, 160u, 90u, 1u);
    fin.frame_index   = 3u;
    fin.dcb_ptr_after = &dcb[dpos];
    assert(opti_gpu_on_frame_after(&pipe, &fin) == 0);

    opti_gpu_pipeline_resume(&pipe);
    OptiGpuStats st;
    opti_gpu_pipeline_get_stats(&pipe, &st);
    assert(st.frames_processed >= 1u);
    assert(st.frames_skipped_original >= 1u);

    opti_gpu_pipeline_shutdown(&pipe);
}

/* CPU model of the L4 scene-cut detector in opti_fg_of_search.comp.
 * Keep the serial shift order independent of the lane mapping. */
typedef struct { int zone, raw; } L4Sums;
typedef struct { int zone, raw, score, sx, sy; } L4Result;

static int l4_clamp(int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; }

static L4Sums l4_sample(const uint8_t *a, const uint8_t *b, int w, int h, int sx, int sy) {
    L4Sums sums = {0, 0};
    for (int z = 0; z < 16; ++z) {
        int delta = 0;
        for (int tap = 0; tap < 4; ++tap) {
            int x = l4_clamp(9 + 12 * (z % 4) + 6 * (tap % 2), w - 1);
            int y = l4_clamp(4 + 7 * (z / 4) + 4 * (tap / 2), h - 1);
            int ax = l4_clamp(x + sx, w - 1), ay = l4_clamp(y + sy, h - 1);
            int d = a[ay * w + ax] - b[y * w + x];
            delta += d;
            sums.raw += abs(d);
        }
        sums.zone += abs(delta);
    }
    return sums;
}

static L4Result l4_compare(const uint8_t *a, const uint8_t *b, int w, int h) {
    L4Result ref = {INT32_MAX, INT32_MAX, INT32_MAX, 0, 0};
    for (int y = -3; y <= 3; y += 3) {
        for (int x = -6; x <= 6; x += 3) {
            L4Sums s = l4_sample(a, b, w, h, x, y);
            int score = s.raw + 4 * (abs(x) + abs(y));
            if (s.zone < ref.zone) ref.zone = s.zone;
            if (s.raw < ref.raw) ref.raw = s.raw;
            if (score < ref.score) {
                ref.score = score;
                ref.sx = x;
                ref.sy = y;
            }
        }
    }
    int pixels = 0;
    for (int group = 0; group < 4; ++group) {
        L4Sums shared[15];
        int writers = 0;
        /* All lanes participate before the bounds return, including lanes
         * outside the last row of the 15 x 9 output. */
        for (int lane = 0; lane < 64; ++lane) {
            if (lane < 15) {
                shared[lane] = l4_sample(a, b, w, h, (lane % 5 - 2) * 3, (lane / 5 - 1) * 3);
                ++writers;
            }
        }
        assert(writers == 15);
        for (int lane = 0; lane < 64; ++lane) {
            if (8 * (group % 2) + lane % 8 >= 15 || 8 * (group / 2) + lane / 8 >= 9) continue;
            ++pixels;
            int zone = INT32_MAX, raw = INT32_MAX, best = INT32_MAX, winner = -1;
            for (int i = 0; i < 15; ++i) {
                if (shared[i].zone < zone) zone = shared[i].zone;
                if (shared[i].raw < raw) raw = shared[i].raw;
                int score = shared[i].raw + 12 * (abs(i % 5 - 2) + abs(i / 5 - 1));
                if (score < best) {
                    best = score;
                    winner = i;
                }
            }
            assert(zone == ref.zone && raw == ref.raw && best == ref.score);
            assert((winner % 5 - 2) * 3 == ref.sx && (winner / 5 - 1) * 3 == ref.sy);
            assert((zone > 24 * 64 || raw > 44 * 64) ==
                   (ref.zone / 64.0f > 24.0f || ref.raw / 64.0f > 44.0f));
        }
    }
    assert(pixels == 135);
    return ref;
}

static void test_l4_scene_cut(void) {
    uint8_t a[60 * 34], b[60 * 34];
    memset(a, 128, sizeof(a));
    for (int d = 24; d <= 25; ++d) {
        memset(b, 128 + d, sizeof(b));
        L4Result r = l4_compare(a, b, 60, 34);
        assert(r.zone == d * 64 && r.raw == r.zone);
    }
    for (int d = 44; d <= 45; ++d) {
        for (unsigned i = 0; i < sizeof(b); ++i) b[i] = 128 + (i % 12 < 6 ? d : -d);
        L4Result r = l4_compare(a, b, 60, 34);
        assert(!r.zone && r.raw == d * 64);
    }
    memset(b, 0, sizeof(b));
    memset(a, 255, sizeof(a));
    assert(l4_compare(a, b, 60, 34).zone == 255 * 64);
    for (unsigned i = 0; i < sizeof(a); ++i) a[i] = i % 6 ? 255 : 0;
    L4Result tie = l4_compare(a, b, 60, 34);
    assert(tie.sx == -3 && tie.sy == 0 && tie.score == 12); /* -3 precedes +3 */
    for (unsigned i = 0; i < sizeof(a); ++i) {
        a[i] = (uint8_t)(i * 73u);
        b[i] = (uint8_t)(i * 37u);
    }
    (void)l4_compare(a, b, 60, 34);
    (void)l4_compare(a, b, 15, 9);
    (void)l4_compare(a, b, 1, 1);
    puts("PASS: serial and cooperative L4 scene-cut detector");
}

int main(void) {
    test_l4_scene_cut();
    test_pm4_safe_dispatch_nop();
    test_pm4_wait_reg_mem_rules();
    test_pm4_refused_and_malformed();
    test_gpu_telemetry_and_antilag();
    test_gpu_pipeline_worker_ring();
    printf("PASS: test_pm4_walker (PM4 WAIT_REG_MEM safety, telemetry, and worker-ring verified)\n");
    return 0;
}
