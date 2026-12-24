/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx rstat_gpu.h)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Real 100 MHz GPU timestamp packet encoding and median-filtered GPU timing
 * & FPS telemetry (real FPS, generated FPS, total FPS, upscaler GPU ms,
 * original upscaler GPU ms, RCAS GPU ms, FG GPU ms).
 */

#include "gpu_internal.h"
#include "ps5vk/ps5vk_opti.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

void opti_gpu_telem_init(OptiGpuTelemetry *t) {
    if (!t) {
        return;
    }
    memset(t, 0, sizeof(*t));
}

void opti_gpu_telem_encode_ts_packet(uint32_t dst_words[8], uint64_t gpu_dst_addr) {
    if (!dst_words) {
        return;
    }
    dst_words[0] = OPTI_PS5VK_RELEASE_MEM_HDR;
    dst_words[1] = OPTI_PS5VK_TS_EVENT_WORD;
    dst_words[2] = OPTI_PS5VK_TS_DATA_SEL;
    dst_words[3] = (uint32_t)gpu_dst_addr;
    dst_words[4] = (uint32_t)(gpu_dst_addr >> 32);
    dst_words[5] = 0u;
    dst_words[6] = 0u;
    dst_words[7] = 0u;
}

void opti_gpu_telem_record(OptiGpuTelemetry *t, const OptiGpuFrameSample *s) {
    uint32_t w;
    uint32_t c;
    if (!t || !s) {
        return;
    }
    w = __atomic_load_n(&t->write_idx, __ATOMIC_RELAXED);
    t->samples[w % OPTI_GPU_TELEM_HISTORY] = *s;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&t->write_idx, w + 1u, __ATOMIC_RELEASE);
    c = __atomic_load_n(&t->count, __ATOMIC_RELAXED);
    if (c < OPTI_GPU_TELEM_HISTORY) {
        __atomic_store_n(&t->count, c + 1u, __ATOMIC_RELEASE);
    }
}

static float median_f32(float *vals, uint32_t n) {
    uint32_t i;
    if (n == 0u) {
        return 0.0f;
    }
    for (i = 1u; i < n; ++i) {
        const float x = vals[i];
        uint32_t    j = i;
        while (j > 0u && vals[j - 1u] > x) {
            vals[j] = vals[j - 1u];
            j--;
        }
        vals[j] = x;
    }
    return vals[n / 2u];
}

static int valid_span(uint64_t start, uint64_t end, float *ms_out) {
    if (start == 0u || end <= start) {
        return 0;
    }
    if ((end - start) >= OPTI_GPU_TS_SPAN_MAX) {
        return 0;
    }
    *ms_out = (float)((double)(end - start) * 1000.0 / (double)OPTI_GPU_TS_HZ);
    return 1;
}

void opti_gpu_telem_compute(const OptiGpuTelemetry *t, OptiGpuStats *out) {
    opti_gpu_telem_compute_window(t, out, NULL);
}

void opti_gpu_telem_compute_window(const OptiGpuTelemetry *t, OptiGpuStats *out, OptiRuntimeTelemetry *window) {
    float    ups_ms[OPTI_GPU_TELEM_HISTORY];
    float    orig_ms[OPTI_GPU_TELEM_HISTORY];
    float    rcas_ms[OPTI_GPU_TELEM_HISTORY];
    float    fg_ms[OPTI_GPU_TELEM_HISTORY];
    float    ft_ms[OPTI_GPU_TELEM_HISTORY];
    uint32_t n_ups     = 0u;
    uint32_t n_orig    = 0u;
    uint32_t n_rcas    = 0u;
    uint32_t n_fg      = 0u;
    uint32_t n_ft      = 0u;
    uint32_t valid_cpu = 0u;
    uint64_t total_gen = 0u;
    uint64_t first_cpu = 0u;
    uint64_t last_cpu  = 0u;
    uint64_t prev_cpu  = 0u;
    uint32_t start;
    uint32_t i;
    uint32_t snap_w;
    uint32_t snap_count;

    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (window) window->frame_intervals = 0u;
    if (!t) {
        return;
    }
    snap_w     = __atomic_load_n(&t->write_idx, __ATOMIC_ACQUIRE);
    snap_count = __atomic_load_n(&t->count, __ATOMIC_ACQUIRE);
    if (snap_count == 0u) {
        return;
    }
    if (snap_count > OPTI_GPU_TELEM_HISTORY) {
        snap_count = OPTI_GPU_TELEM_HISTORY;
    }

    start = snap_w - snap_count;
    for (i = 0u; i < snap_count; ++i) {
        const OptiGpuFrameSample s_copy = t->samples[(start + i) % OPTI_GPU_TELEM_HISTORY];
        const OptiGpuFrameSample *s     = &s_copy;
        float                     ms;

        if (s->cpu_ts_ns > 0u) {
            if (valid_cpu == 0u) {
                first_cpu = s->cpu_ts_ns;
                prev_cpu  = s->cpu_ts_ns;
                last_cpu  = s->cpu_ts_ns;
                valid_cpu = 1u;
            } else if (s->cpu_ts_ns > prev_cpu) {
                const uint64_t dt_ns = s->cpu_ts_ns - prev_cpu;
                if (dt_ns > UINT64_C(500000000)) {
                    /* Rest-mode suspend / pause gap (> 500 ms): restart FPS span cleanly
                     * so real_fps/total_fps recover immediately after wake! */
                    first_cpu = s->cpu_ts_ns;
                    valid_cpu = 1u;
                    total_gen = 0u;
                    /* Keep medians in the same interval as the FPS span. */
                    n_ft = n_orig = n_ups = n_rcas = n_fg = 0u;
                } else {
                    if (dt_ns >= UINT64_C(1000000) && dt_ns <= UINT64_C(250000000)) {
                        ft_ms[n_ft++] = (float)((double)dt_ns / 1000000.0);
                    }
                    total_gen += s->generated_count;
                    valid_cpu++;
                }
                prev_cpu = s->cpu_ts_ns;
                last_cpu = s->cpu_ts_ns;
            }
        }

        if (s->valid_orig && valid_span(s->ts_before_orig, s->ts_before_block, &ms)) {
            orig_ms[n_orig++] = ms;
        }
        if (s->valid_block) {
            const uint64_t ups_end = s->valid_rcas ? s->ts_before_rcas : s->ts_after_block;
            if (valid_span(s->ts_before_block, ups_end, &ms)) {
                ups_ms[n_ups++] = ms;
            }
        }
        if (s->valid_rcas && valid_span(s->ts_before_rcas, s->ts_after_block, &ms)) {
            rcas_ms[n_rcas++] = ms;
        }
        if (s->valid_fg && valid_span(s->ts_after_block, s->ts_after_fg, &ms)) {
            fg_ms[n_fg++] = ms;
        }
    }

    out->upscaler_gpu_ms          = median_f32(ups_ms, n_ups);
    out->original_upscaler_gpu_ms = median_f32(orig_ms, n_orig);
    out->rcas_gpu_ms              = median_f32(rcas_ms, n_rcas);
    out->fg_gpu_ms                = median_f32(fg_ms, n_fg);
    out->frame_time_ms            = median_f32(ft_ms, n_ft);

    /* median_f32 already sorted the bounded interval window. */
    if (window && n_ft) {
        window->frame_intervals = (uint8_t)n_ft;
        window->frame_p50_cs_ms = (uint16_t)(out->frame_time_ms * 100.0f + 0.5f);
        window->frame_p95_cs_ms = (uint16_t)(ft_ms[(95u * n_ft - 1u) / 100u] * 100.0f + 0.5f);
        window->frame_p99_cs_ms = (uint16_t)(ft_ms[(99u * n_ft - 1u) / 100u] * 100.0f + 0.5f);
        window->frame_slow_count = 0u;
        for (i = 0; i < n_ft; ++i) {
            if (ft_ms[i] > 1000.0f / 30.0f) ++window->frame_slow_count;
        }
    }

    if (valid_cpu >= 2u && last_cpu > first_cpu) {
        const double span_s = (double)(last_cpu - first_cpu) / 1e9;
        if (span_s > 0.001) {
            out->real_fps      = (float)((double)(valid_cpu - 1u) / span_s);
            out->generated_fps = (float)((double)total_gen / span_s);
            out->total_fps     = out->real_fps + out->generated_fps;
            if (out->frame_time_ms <= 0.0f && out->real_fps > 0.1f) {
                out->frame_time_ms = 1000.0f / out->real_fps;
            }
        }
    } else if (out->frame_time_ms > 0.01f) {
        out->real_fps  = 1000.0f / out->frame_time_ms;
        out->total_fps = out->real_fps;
    }
}
