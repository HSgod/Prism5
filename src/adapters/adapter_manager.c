/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Universal Adapter Manager & Orchestrator.
 * Selects and installs the best matching adapter for any running PS5 PPSA game
 * in cascade order:
 *   Profile (100) -> libScePssr GOT (80) -> FidelityFX FSR 2/3 SigScan (65)
 *                 -> DCB Auto-Probe (50) + Unreal Engine 4/5 CVar Companion DRS (20).
 *
 * Coordinates companion UE4/UE5 live DRS control whenever the primary adapter
 * (PSSR, FSR 2/3, or live DCB Auto-Probe) has no built-in DRS hook, runs the
 * XOM-safe engine/native-upscaler fingerprinter, and publishes ordered
 * cascade trace diagnostics into OptiSharedState.auto_diag.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "opti_ipc.h"
#include "adapter_internal.h"

typedef struct OptiAdapterManagerState {
    const OptiAdapter *adapters[OPTI_MAX_ADAPTERS];
    size_t             count;
    const OptiAdapter *active;
    const OptiAdapter *companion_drs; /* Optional UE DRS companion for PSSR/FSR2/Probe titles */
    char               last_fp_log_sig[128];
    char               last_log_sig[192];
} OptiAdapterManagerState;

static OptiAdapterManagerState g_mgr;

static void opti_mgr_copy_str(char *dst, size_t cap, const char *src) {
    size_t n;
    if (!dst || cap == 0u) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    if (n > 0u) {
        memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

static const char *opti_mgr_adapter_diag(OptiAdapterKind kind) {
    switch (kind) {
        case OPTI_ADAPTER_PROFILE: return opti_profile_adapter_last_diag();
        case OPTI_ADAPTER_PSSR:    return opti_pssr_adapter_last_diag();
        case OPTI_ADAPTER_FSR2:    return opti_fsr_adapter_last_diag();
        case OPTI_ADAPTER_UE:      return opti_ue_adapter_last_diag();
        case OPTI_ADAPTER_PROBE:   return opti_probe_adapter_last_diag();
        default:                   return "";
    }
}

int opti_adapter_register(const OptiAdapter *adapter) {
    size_t i;
    if (!adapter || !adapter->detect || !adapter->install || !adapter->uninstall) {
        return -1;
    }
    for (i = 0u; i < g_mgr.count; ++i) {
        if (g_mgr.adapters[i] == adapter || g_mgr.adapters[i]->kind == adapter->kind) {
            g_mgr.adapters[i] = adapter;
            return 0;
        }
    }
    if (g_mgr.count >= OPTI_MAX_ADAPTERS) {
        return -1;
    }
    g_mgr.adapters[g_mgr.count++] = adapter;
    return 0;
}

void opti_adapter_reset_registry(void) {
    memset(&g_mgr, 0, sizeof(g_mgr));
    opti_probe_reset_caches();
}

void opti_adapter_register_builtins(void) {
    (void)opti_adapter_register(opti_adapter_profile_get());
    (void)opti_adapter_register(opti_adapter_pssr_get());
    (void)opti_adapter_register(opti_adapter_fsr_get());
    (void)opti_adapter_register(opti_adapter_ue_get());
    (void)opti_adapter_register(opti_adapter_probe_get());
}

/*
 * On PS5 Pro titles that link libScePsml_mfsr2 AND expose live AGC DCB submit GOT slots
 * (e.g. UE5 games like Phantom Blade Zero), pssr_got cannot supply raw GFX10 T# descriptors
 * needed to replace the upscaler (FSR 3.1 / FSR 4 / DLSS) or run PSSR post-FX (RCAS / grade /
 * split compare). Demote pssr_got below dcb_probe whenever live DCB/PM4 splice is required.
 */
static int opti_mgr_wants_live_dcb_over_pssr(const OptiAdapterContext *ctx) {
    const OptiConfig *cfg;
    int               has_dcb_got;
    if (!ctx || !ctx->config) {
        return 0;
    }
    has_dcb_got = ((ctx->agc_submit_dcb_got_va != 0u && (ctx->agc_submit_dcb_got_va & 7ull) == 0u) ||
                   (ctx->agc_submit_multi_dcb_got_va != 0u && (ctx->agc_submit_multi_dcb_got_va & 7ull) == 0u));
    if (!has_dcb_got) {
        return 0;
    }
    cfg = ctx->config;
    if (cfg->upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
        cfg->upscaler != (uint32_t)OPTI_UPSCALER_PSSR) {
        return 1;
    }
    if (cfg->upscaler == (uint32_t)OPTI_UPSCALER_PSSR &&
        (cfg->rcas_enabled || cfg->color_grade_enabled || cfg->split_compare_pct > 0u)) {
        return 1;
    }
    return 0;
}

static int opti_adapter_score(const OptiAdapter        *adapter,
                              const OptiAdapterContext *ctx,
                              int                       confidence) {
    int       score         = (adapter->priority * 100) + confidence;
    const int dcb_over_pssr = opti_mgr_wants_live_dcb_over_pssr(ctx);
    if (ctx && ctx->active_profile) {
        if (ctx->active_profile->preferred_adapter != (uint32_t)OPTI_ADAPTER_NONE &&
            (uint32_t)adapter->kind == ctx->active_profile->preferred_adapter) {
            if (!(dcb_over_pssr && adapter->kind == OPTI_ADAPTER_PSSR)) {
                score += 50000;
            }
        } else if (ctx->active_profile->fallback_adapter != (uint32_t)OPTI_ADAPTER_NONE &&
                   (uint32_t)adapter->kind == ctx->active_profile->fallback_adapter) {
            /* Keep fallback boost below dcb_probe-vs-ue gap so companion UE never blocks live DCB probe */
            score += 1500;
        }
    }
    if (dcb_over_pssr && adapter->kind == OPTI_ADAPTER_PSSR) {
        /* Place pssr_got cleanly below dcb_probe (5000) and fsr2_sigscan (6500) */
        score -= 4000;
    }
    return score;
}

typedef struct OptiRankedAdapter {
    const OptiAdapter *adapter;
    int                confidence;
    int                score;
    int                trace_idx;
} OptiRankedAdapter;

static size_t opti_adapter_rank_all(const OptiAdapterContext *ctx,
                                    OptiRankedAdapter         ranked[OPTI_MAX_ADAPTERS],
                                    OptiAdapterTraceEntry    *traces,
                                    uint32_t                 *trace_count_out) {
    size_t   i, j, n = 0u;
    uint32_t tcnt = 0u;

    if (trace_count_out) {
        *trace_count_out = 0u;
    }
    if (!ctx) {
        return 0u;
    }
    if (g_mgr.count == 0u) {
        opti_adapter_register_builtins();
    }

    for (i = 0u; i < g_mgr.count; ++i) {
        const OptiAdapter *a      = g_mgr.adapters[i];
        int                conf   = 0;
        int                t_idx  = -1;
        int                det_rc;
        const char        *aname;
        const char        *diag;

        if (!a || !a->detect) {
            continue;
        }
        aname = a->name ? a->name : opti_adapter_kind_name((uint32_t)a->kind);

        if (traces && tcnt < OPTI_AUTO_DIAG_MAX_ADAPTERS) {
            t_idx = (int)tcnt++;
            memset(&traces[t_idx], 0, sizeof(traces[t_idx]));
            opti_mgr_copy_str(traces[t_idx].adapter, sizeof(traces[t_idx].adapter), aname);
        }

        det_rc = a->detect(ctx, &conf);
        diag   = opti_mgr_adapter_diag(a->kind);

        if (det_rc == 0 && conf > 0) {
            if (conf > 100) {
                conf = 100;
            }
            if (t_idx >= 0) {
                opti_mgr_copy_str(traces[t_idx].status, sizeof(traces[t_idx].status), "detected");
                traces[t_idx].confidence_pct = (uint32_t)conf;
                opti_mgr_copy_str(traces[t_idx].reason, sizeof(traces[t_idx].reason),
                                  (diag && diag[0]) ? diag : "matched");
            }
            ranked[n].adapter    = a;
            ranked[n].confidence = conf;
            ranked[n].score      = opti_adapter_score(a, ctx, conf);
            ranked[n].trace_idx  = t_idx;
            ++n;
        } else if (t_idx >= 0) {
            opti_mgr_copy_str(traces[t_idx].status, sizeof(traces[t_idx].status), "skipped");
            traces[t_idx].confidence_pct = 0u;
            opti_mgr_copy_str(traces[t_idx].reason, sizeof(traces[t_idx].reason),
                              (diag && diag[0]) ? diag : "not_detected");
        }
    }

    /* Insertion sort descending by score */
    for (i = 1u; i < n; ++i) {
        OptiRankedAdapter key = ranked[i];
        j                     = i;
        while (j > 0u && ranked[j - 1u].score < key.score) {
            ranked[j] = ranked[j - 1u];
            --j;
        }
        ranked[j] = key;
    }

    if (trace_count_out) {
        *trace_count_out = tcnt;
    }
    return n;
}

static void opti_mgr_publish_pre_install(const OptiAdapterContext    *ctx,
                                         const OptiEngineFingerprint *fp,
                                         const OptiAdapterTraceEntry *traces,
                                         uint32_t                     trace_count) {
    OptiSharedState *shm;
    uint32_t         odd_seq;
    uint32_t         n;
    char             fp_sig[128];

    if (!ctx || !ctx->shared_state) {
        return;
    }
    shm = (OptiSharedState *)ctx->shared_state;
    if (!opti_ipc_is_valid(shm)) {
        return;
    }

    n = trace_count <= OPTI_AUTO_DIAG_MAX_ADAPTERS ? trace_count : OPTI_AUTO_DIAG_MAX_ADAPTERS;

    /* Publish engine/upscaler identity + pre-install trace BEFORE any live hook is installed! */
    if (opti_seqlock_try_write_begin(&shm->auto_diag_seq, 256u, &odd_seq) != 0) return;
    if (fp) {
        opti_mgr_copy_str(shm->auto_diag.detected_engine,
                          sizeof(shm->auto_diag.detected_engine),
                          fp->engine);
        opti_mgr_copy_str(shm->auto_diag.detected_upscaler,
                          sizeof(shm->auto_diag.detected_upscaler),
                          fp->upscaler);
        opti_mgr_copy_str(shm->auto_diag.engine_signals,
                          sizeof(shm->auto_diag.engine_signals),
                          fp->signals);
    }
    shm->auto_diag.adapter_trace_count = n;
    memset(shm->auto_diag.adapter_trace, 0, sizeof(shm->auto_diag.adapter_trace));
    if (n > 0u && traces) {
        memcpy(shm->auto_diag.adapter_trace,
               traces,
               (size_t)n * sizeof(OptiAdapterTraceEntry));
    }
    opti_seqlock_write_end(&shm->auto_diag_seq, odd_seq);

    if (fp) {
        snprintf(fp_sig, sizeof(fp_sig), "%.32s|%.24s|%llx",
                 fp->engine,
                 fp->upscaler,
                 (unsigned long long)ctx->eboot_base);
        if (strcmp(g_mgr.last_fp_log_sig, fp_sig) != 0) {
            char line[OPTI_LOG_LINE_LEN];
            opti_mgr_copy_str(g_mgr.last_fp_log_sig, sizeof(g_mgr.last_fp_log_sig), fp_sig);
            snprintf(line, sizeof(line),
                     "[autodetect] engine=%.24s upscaler=%.24s signals=[%.80s]",
                     fp->engine,
                     fp->upscaler,
                     fp->signals[0] ? fp->signals : "none");
            opti_ipc_log_push(shm, line);
        }
    }
}

static void opti_mgr_publish_auto_diag(const OptiAdapterContext    *ctx,
                                       const OptiEngineFingerprint *fp,
                                       const OptiAdapterTraceEntry *traces,
                                       uint32_t                     trace_count) {
    OptiSharedState *shm;
    uint32_t         odd_seq;
    uint32_t         n;
    char             sig[192];
    const char      *act_name;
    const char      *comp_name;

    if (!ctx || !ctx->shared_state) {
        return;
    }
    shm = (OptiSharedState *)ctx->shared_state;
    if (!opti_ipc_is_valid(shm)) {
        return;
    }

    n = trace_count <= OPTI_AUTO_DIAG_MAX_ADAPTERS ? trace_count : OPTI_AUTO_DIAG_MAX_ADAPTERS;

    /* Update ONLY engine/upscaler identity + cascade trace in-place under auto_diag_seq,
     * preserving loader's param_json/dynsec/PRX/unmatched fields and module's DMEM fields! */
    if (opti_seqlock_try_write_begin(&shm->auto_diag_seq, 256u, &odd_seq) != 0) return;
    if (fp) {
        opti_mgr_copy_str(shm->auto_diag.detected_engine,
                          sizeof(shm->auto_diag.detected_engine),
                          fp->engine);
        opti_mgr_copy_str(shm->auto_diag.detected_upscaler,
                          sizeof(shm->auto_diag.detected_upscaler),
                          fp->upscaler);
        opti_mgr_copy_str(shm->auto_diag.engine_signals,
                          sizeof(shm->auto_diag.engine_signals),
                          fp->signals);
    }
    shm->auto_diag.adapter_trace_count = n;
    memset(shm->auto_diag.adapter_trace, 0, sizeof(shm->auto_diag.adapter_trace));
    if (n > 0u && traces) {
        memcpy(shm->auto_diag.adapter_trace,
               traces,
               (size_t)n * sizeof(OptiAdapterTraceEntry));
    }
    opti_seqlock_write_end(&shm->auto_diag_seq, odd_seq);

    /* Emit crisp [autodetect] cascade summary only when state changes (prevents 500 ms retry spam) */
    act_name  = g_mgr.active
                    ? (g_mgr.active->name ? g_mgr.active->name
                                          : opti_adapter_kind_name((uint32_t)g_mgr.active->kind))
                    : "none";
    comp_name = g_mgr.companion_drs
                    ? (g_mgr.companion_drs->name ? g_mgr.companion_drs->name
                                                 : opti_adapter_kind_name((uint32_t)g_mgr.companion_drs->kind))
                    : "none";
    snprintf(sig, sizeof(sig), "%.32s|%.24s|%.24s|%.24s|%llx",
             fp ? fp->engine : "Unknown",
             fp ? fp->upscaler : "Unknown",
             act_name,
             comp_name,
             (unsigned long long)ctx->eboot_base);
    if (strcmp(g_mgr.last_log_sig, sig) != 0) {
        char line[OPTI_LOG_LINE_LEN];
        opti_mgr_copy_str(g_mgr.last_log_sig, sizeof(g_mgr.last_log_sig), sig);
        snprintf(line, sizeof(line),
                 "[autodetect] cascade: active=%.24s companion=%.24s (%u adapters evaluated)",
                 act_name,
                 comp_name,
                 (unsigned)n);
        opti_ipc_log_push(shm, line);
    }
}

const OptiAdapter *opti_adapter_select(const OptiAdapterContext *ctx, int *out_confidence) {
    OptiRankedAdapter ranked[OPTI_MAX_ADAPTERS];
    size_t            n;

    if (out_confidence) {
        *out_confidence = 0;
    }
    n = opti_adapter_rank_all(ctx, ranked, NULL, NULL);
    if (n == 0u) {
        return NULL;
    }
    if (out_confidence) {
        *out_confidence = ranked[0].confidence;
    }
    return ranked[0].adapter;
}

int opti_adapter_install_active(OptiAdapterContext *ctx) {
    OptiRankedAdapter     ranked[OPTI_MAX_ADAPTERS];
    OptiAdapterTraceEntry traces[OPTI_AUTO_DIAG_MAX_ADAPTERS];
    OptiEngineFingerprint fp;
    uint32_t              trace_count = 0u;
    size_t                n, i;
    int                   rc = -1;

    if (!ctx) {
        return -1;
    }
    if (g_mgr.active) {
        opti_adapter_uninstall_active(ctx);
    }

    opti_probe_fingerprint_ctx(ctx, &fp);
    n = opti_adapter_rank_all(ctx, ranked, traces, &trace_count);
    opti_mgr_publish_pre_install(ctx, &fp, traces, trace_count);

    for (i = 0u; i < n; ++i) {
        const OptiAdapter *cand = ranked[i].adapter;
        int                tidx = ranked[i].trace_idx;
        const char        *diag;

        if (cand->install(ctx) == 0) {
            size_t k;
            g_mgr.active = cand;
            rc           = 0;
            diag         = opti_mgr_adapter_diag(cand->kind);
            if (tidx >= 0) {
                opti_mgr_copy_str(traces[tidx].status, sizeof(traces[tidx].status), "active");
                opti_mgr_copy_str(traces[tidx].reason, sizeof(traces[tidx].reason),
                                  (diag && diag[0]) ? diag : "attached");
            }

            /*
             * If primary adapter has no built-in DRS hook (PSSR, FSR2, or live DCB Probe)
             * and UE CVar adapter matched this binary, attach UE as companion DRS controller
             * cleanly without blocking primary upscaler/DCB hooking.
             */
            if (cand->apply_drs == NULL &&
                (cand->kind == OPTI_ADAPTER_PSSR ||
                 cand->kind == OPTI_ADAPTER_FSR2 ||
                 cand->kind == OPTI_ADAPTER_PROBE)) {
                for (k = 0u; k < n; ++k) {
                    if (ranked[k].adapter->kind == OPTI_ADAPTER_UE &&
                        ranked[k].adapter->apply_drs != NULL) {
                        int         utidx = ranked[k].trace_idx;
                        const char *udiag;
                        if (ranked[k].adapter->install(ctx) == 0) {
                            g_mgr.companion_drs = ranked[k].adapter;
                            udiag               = opti_mgr_adapter_diag(OPTI_ADAPTER_UE);
                            if (utidx >= 0) {
                                opti_mgr_copy_str(traces[utidx].status,
                                                  sizeof(traces[utidx].status),
                                                  "companion");
                                opti_mgr_copy_str(traces[utidx].reason,
                                                  sizeof(traces[utidx].reason),
                                                  (udiag && udiag[0]) ? udiag : "companion_drs");
                            }
                        } else if (utidx >= 0) {
                            udiag = opti_mgr_adapter_diag(OPTI_ADAPTER_UE);
                            opti_mgr_copy_str(traces[utidx].status,
                                              sizeof(traces[utidx].status),
                                              "install_failed");
                            opti_mgr_copy_str(traces[utidx].reason,
                                              sizeof(traces[utidx].reason),
                                              (udiag && udiag[0]) ? udiag : "install_failed");
                        }
                        break;
                    }
                }
            }

            /* Mark remaining unchosen detected candidates as standby */
            for (k = i + 1u; k < n; ++k) {
                int ridx = ranked[k].trace_idx;
                if (ridx >= 0 && strcmp(traces[ridx].status, "detected") == 0) {
                    opti_mgr_copy_str(traces[ridx].status, sizeof(traces[ridx].status), "standby");
                }
            }
            break;
        }

        /* Candidate detected but install declined/failed: record exact status & continue cascade */
        diag = opti_mgr_adapter_diag(cand->kind);
        if (tidx >= 0) {
            const char *st = (cand->kind == OPTI_ADAPTER_FSR2 && opti_fsr_adapter_was_unhooked())
                                 ? "detected_unhooked"
                                 : "install_failed";
            opti_mgr_copy_str(traces[tidx].status, sizeof(traces[tidx].status), st);
            opti_mgr_copy_str(traces[tidx].reason, sizeof(traces[tidx].reason),
                              (diag && diag[0]) ? diag : st);
        }
    }

    opti_mgr_publish_auto_diag(ctx, &fp, traces, trace_count);
    return rc;
}

void opti_adapter_uninstall_active(OptiAdapterContext *ctx) {
    if (g_mgr.companion_drs) {
        g_mgr.companion_drs->uninstall(ctx);
        g_mgr.companion_drs = NULL;
    }
    if (g_mgr.active) {
        g_mgr.active->uninstall(ctx);
        g_mgr.active = NULL;
    }
}

const OptiAdapter *opti_adapter_get_active(void) {
    return g_mgr.active;
}

int opti_adapter_trigger_probe(OptiAdapterContext *ctx) {
    const OptiAdapter *probe = opti_adapter_probe_get();
    if (!ctx) {
        return -1;
    }
    if (g_mgr.active && g_mgr.active->trigger_probe) {
        return g_mgr.active->trigger_probe(ctx);
    }
    return (probe && probe->trigger_probe) ? probe->trigger_probe(ctx) : -1;
}

int opti_adapter_get_probe_result(const OptiAdapterContext *ctx, OptiProbeResult *out) {
    const OptiAdapter *probe = opti_adapter_probe_get();
    if (!ctx || !out) {
        return -1;
    }
    if (g_mgr.active && g_mgr.active->get_probe_result) {
        return g_mgr.active->get_probe_result(ctx, out);
    }
    return (probe && probe->get_probe_result) ? probe->get_probe_result(ctx, out) : -1;
}

int opti_adapter_apply_drs(OptiAdapterContext *ctx,
                           float               min_pct,
                           float               max_pct,
                           float               fixed_pct) {
    if (!ctx) {
        return -1;
    }
    if (g_mgr.active && g_mgr.active->apply_drs) {
        return g_mgr.active->apply_drs(ctx, min_pct, max_pct, fixed_pct);
    }
    if (g_mgr.companion_drs && g_mgr.companion_drs->apply_drs) {
        return g_mgr.companion_drs->apply_drs(ctx, min_pct, max_pct, fixed_pct);
    }
    return -1;
}

int opti_adapter_query_drs(OptiAdapterContext *ctx, OptiDrsState *out) {
    if (!ctx || !out) {
        return -1;
    }
    /* Piggyback on the module worker's 50 ms telemetry poll to flush any deferred DCB diagnostics */
    opti_probe_worker_poll(ctx);
    if (g_mgr.active && g_mgr.active->query_drs) {
        return g_mgr.active->query_drs(ctx, out);
    }
    if (g_mgr.companion_drs && g_mgr.companion_drs->query_drs) {
        return g_mgr.companion_drs->query_drs(ctx, out);
    }
    return -1;
}

int opti_adapter_is_trampoline_active(void) {
    if (!g_mgr.active) {
        return 0;
    }
    if (g_mgr.active->kind == OPTI_ADAPTER_FSR2) {
        return opti_fsr_is_trampoline_active();
    }
    if (g_mgr.active->kind == OPTI_ADAPTER_PROBE) {
        return opti_probe_is_splice_armed();
    }
    return 0;
}

void opti_adapter_sync_config(OptiAdapterContext *ctx, const OptiConfig *cfg) {
    (void)ctx;
    if ((g_mgr.active && g_mgr.active->kind == OPTI_ADAPTER_UE) ||
        (g_mgr.companion_drs && g_mgr.companion_drs->kind == OPTI_ADAPTER_UE)) {
        opti_ue_sync_upscaler_config(cfg);
    }
}
