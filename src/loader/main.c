/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Prism5 single-payload standalone ELF (prism5.elf) resident daemon entry point.
 *
 * Orchestrates:
 *  - Privileges, single-instance reload handoff (port + start-time PID lock)
 *  - Persistent config (/data/prism5/config.ini) + per-title overrides
 *  - Embedded Web UI HTTP server (port 8787 + fallback) over lock-free IPC
 *  - Direct Memory -1 GiB diet & Base PS5 / PS5 Pro auto-detection
 *  - Rest-Mode warning monitor (LPZ-Framegen v1.3.5/1.3.6) & GPU drain/pause
 *  - Universal game watcher -> Profile -> PSSR GOT -> FSR2 SigScan -> UE -> Probe
 *  - Worker-ring GPU upscaler + built-in open-source Frame Generation pipeline
 *  - Clean game-close detection & teardown across repeated game launches
 */

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void daemon_sleep_ms(unsigned int ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

#include "opti_adapter.h"
#include "opti_backend.h"
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

#include "adapters/adapter_api.h"
#include "core/core_internal.h"
#include "gpu/gpu_internal.h"
#include "loader/loader_internal.h"
#include "loader/compat_rules.h"
#include "loader/gy04_policy.h"
#include "loader/hfw03_budget.h"
#include "loader/hfw12_data.h"
#include "webui/http_server.h"

#include <pthread.h>

static pthread_mutex_t g_config_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct OptiDaemon {
    char config_title[16];
    int config_pending;
    int retiring_pid;
    OptiSharedState   *shm;
    OptiConfig         cfg;
    OptiConfig         global_cfg;
    int                check_preserved_shm;
    OptiProfile        active_profile;
    OptiDmemSnapshot   dmem;
    OptiRestMonitor    rest;
    OptiLifecycle      lifecycle;
    OptiGpuPipeline    gpu;
    OptiAdapterContext adapter_ctx;
    OptiProcMemCtx     proc_mem_ctx;
    OptiHandoffLock     handoff;
    OptiInjectSession   inject;
    OptiPs5EbootInfo    eboot_info_scratch;
    OptiAutoDiag        auto_diag_scratch;
#ifdef __PROSPERO__
    OptiModuleBootstrap boot_scratch;
    OptiSharedState     remote_shm_scratch;
#endif

    char               config_path[576];
    char               data_dir[512];
    char               profiles_dir[576];
    char               logs_dir[576];
    char               shm_path[576];
    char               fw_str[32];
    uint32_t           fw_raw;
    uint64_t           start_ms;
    uint32_t           patches_applied;
    uint32_t           patches_skipped;
    uint64_t           cave_va;
    size_t             cave_len;
    volatile int       stop_requested;
    volatile int       idle_config_edited; /* 1 = user edited config while IDLE; do not revert via stale per-title override */
    uint8_t            tight_dmem_recorded;
    uint8_t            tight_dmem_escalated;
    uint8_t            mem_diet_patches_applied;
    uint8_t            dmem_diet_auto_armed;
    uint8_t            gpu_retiring;
    uint8_t            early_diet_boot_watch;
    uint8_t            early_diet_saw_frames;
    uint8_t            early_diet_saw_rest_suspend;
    uint32_t           hfw03_cut_mib;
    int                gy04_scope;
    int32_t            gy04_last_claim_pid;
    uint8_t            gy12_active;
    OptiParamIdentityCache param_identity;
    OptiGtaVersionCache gta_version;
    uint64_t           attach_done_ms;
} OptiDaemon;

static OptiDaemon *g_daemon = NULL;

static void handle_signal(int sig) {
    (void)sig;
    if (g_daemon) {
        __atomic_store_n(&g_daemon->stop_requested, 1, __ATOMIC_RELEASE);
    }
}

/* =========================================================================
 * Web UI Callbacks (background HTTP thread -> config / profiles / shutdown)
 * ========================================================================= */
/* Hold scope stable from HTTP validation through the last disk write. */
static int webui_begin_config_edit(void *user) {
    OptiDaemon *d = user;
    OptiRuntimeTelemetry tel;
    if (pthread_mutex_trylock(&g_config_mu) != 0) return 503;
    if (d->config_pending || opti_ipc_read_telemetry(d->shm, &tel) != 0) {
        pthread_mutex_unlock(&g_config_mu);
        return 503;
    }
    if (strncmp(tel.active_title_id, d->config_title, sizeof(d->config_title)) ||
        ((tel.lifecycle_state == OPTI_STATE_IDLE) != (d->config_title[0] == 0))) {
        pthread_mutex_unlock(&g_config_mu);
        return 409;
    }
    return 0;
}

static void webui_end_config_edit(void *user) {
    (void)user;
    pthread_mutex_unlock(&g_config_mu);
}

static int webui_on_config_saved(void *user, const OptiConfig *cfg) {
    OptiDaemon          *d = (OptiDaemon *)user;
    OptiRuntimeTelemetry tel;
    int                  allow_disk;
    char                 active_title[16];

    if (!d || !cfg) {
        return -1;
    }
    memset(&tel, 0, sizeof(tel));
    active_title[0] = '\0';
    /* Read telemetry lock-free via seqlock to avoid racing HTTP thread vs daemon loop */
    if (!d->shm || opti_ipc_read_telemetry(d->shm, &tel) != 0) return -1;
    allow_disk = tel.rest_mode_state != OPTI_POWER_SUSPENDING &&
                 tel.rest_mode_state != OPTI_POWER_SUSPENDED;
    if (!allow_disk) return -2;
    memcpy(active_title, d->config_title, sizeof(active_title) - 1u);
    active_title[sizeof(active_title) - 1u] = '\0';
    if (!active_title[0] && tel.lifecycle_state != OPTI_STATE_IDLE) return -1;
    if (active_title[0] != '\0') {
        /* Save ONLY the per-title override while a game is running so tweaking settings on
         * Game B never bumps global config.ini mtime and invalidates other games' overrides. */
        if (opti_config_save_title_override(d->profiles_dir,
                                            active_title,
                                            cfg,
                                            allow_disk) < 0) {
            const int err = errno;
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "webui",
                           "failed persisting title override for %s (errno=%d: %s)",
                           active_title, err, strerror(err));
            return -1;
        }
    } else {
        if (opti_config_save_file(d->config_path, cfg, allow_disk) < 0) {
            const int err = errno;
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "webui",
                           "failed persisting global config to %s (errno=%d: %s)",
                           d->config_path, err, strerror(err));
            return -1;
        }
        __atomic_store_n(&d->idle_config_edited, 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static void webui_on_shutdown_requested(void *user) {
    OptiDaemon *d = (OptiDaemon *)user;
    if (d) {
        __atomic_store_n(&d->stop_requested, 1, __ATOMIC_RELEASE);
    }
}

static size_t webui_list_builtin_profiles(void                  *user,
                                          OptiWebUiProfileEntry *out,
                                          size_t                 max_out) {
    const size_t total = opti_profile_embedded_count();
    size_t       i;
    size_t       written = 0u;
    (void)user;

    if (!out || max_out == 0u) {
        return 0u;
    }
    for (i = 0u; i < total && written < max_out; ++i) {
        const char *fname = NULL;
        const char *hint  = NULL;
        const char *ini   = NULL;
        size_t      ilen  = 0u;
        if (opti_profile_embedded_at(i, &fname, &hint, &ini, &ilen) == 0) {
            out[written].id          = fname ? fname : "builtin";
            out[written].game_name   = hint ? hint : "Built-in Profile";
            out[written].title_ids   = hint ? hint : "*";
            out[written].engine      = "Auto";
            out[written].ini_text    = ini;
            out[written].ini_len     = ilen;
            out[written].is_embedded = 1u;
            written++;
        }
    }
    return written;
}

static void webui_on_profiles_changed(void *user, const char *title_id) {
    OptiDaemon *d = (OptiDaemon *)user;
    if (d && d->shm) {
        opti_ipc_post_cmd(d->shm, (uint32_t)OPTI_CMD_RELOAD_PROFILES);
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "webui",
                       "profile updated for %s", title_id ? title_id : "(unknown)");
    }
}

static void webui_on_log_line(void *user, uint8_t level, const char *msg) {
    (void)user;
    if (!msg || !msg[0]) {
        return;
    }
    opti_core_logf(level, "webui", "%s", msg);
}

/* =========================================================================
 * Lifecycle Callbacks (Rest-Mode Pause/Resume & Clean Game-Close Teardown)
 * ========================================================================= */
static void lc_on_pause_gpu(void *user) {
    OptiDaemon *d = (OptiDaemon *)user;
    if (!d) {
        return;
    }
    opti_core_log_set_disk_enabled(0);
    opti_gpu_pipeline_pause(&d->gpu);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "rest", "GPU pipeline paused and drained");
}

static void lc_on_resume_gpu(void *user) {
    OptiDaemon *d = (OptiDaemon *)user;
    if (!d) {
        return;
    }
    opti_core_log_set_disk_enabled(1);
    opti_gpu_pipeline_resume(&d->gpu);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "rest", "GPU pipeline resumed after wake");
}

/* Only the loader thread and one game publish these snapshots. Wait for
 * EXITING -> GONE before recovery, and never overlap with the next game. */
static void recover_retired_writer(OptiDaemon *d) {
    if (!d->shm || d->retiring_pid <= 0 ||
        opti_proc_query_state(d->retiring_pid) != OPTI_PROC_GONE) return;
    OptiSharedState *s = d->shm;
    (void)opti_seqlock_recover_dead_owner(&s->telemetry_seq, &s->telemetry, sizeof(s->telemetry));
    (void)opti_seqlock_recover_dead_owner(&s->probe_seq, &s->probe, sizeof(s->probe));
    (void)opti_seqlock_recover_dead_owner(&s->auto_diag_seq, &s->auto_diag, sizeof(s->auto_diag));
    d->retiring_pid = 0;
}

static void lc_on_drain_and_teardown(void *user, int target_already_exiting) {
    OptiDaemon          *d = (OptiDaemon *)user;
    OptiRuntimeTelemetry end_tel;
    int                  have_end_tel = 0;
    uint32_t             end_free_mib = 0u;
    uint8_t              end_of_fg    = 0u;
    char                 end_deg[96];
    char                 end_title[16];
    if (!d) {
        return;
    }
    memset(&end_tel, 0, sizeof(end_tel));
    memset(end_deg, 0, sizeof(end_deg));
    memset(end_title, 0, sizeof(end_title));
    if (d->lifecycle.attached_title[0] != '\0') {
        snprintf(end_title, sizeof(end_title), "%.15s", d->lifecycle.attached_title);
    }
    if (d->inject.injected && d->shm) {
        if (opti_ipc_read_telemetry(d->shm, &end_tel) == 0) {
            have_end_tel = 1;
        }
        if (opti_ipc_read_auto_diag(d->shm, &d->auto_diag_scratch) == 0) {
            end_free_mib = d->auto_diag_scratch.dmem_free_mib;
            end_of_fg    = d->auto_diag_scratch.of_fg_active;
            if (d->auto_diag_scratch.degradation_reason[0] != '\0') {
                snprintf(end_deg, sizeof(end_deg), "%.95s", d->auto_diag_scratch.degradation_reason);
            }
        }
    }
    if (d->inject.injected && !target_already_exiting && d->shm) {
        OptiRuntimeTelemetry tel;
        int                  wait_i;
        memset(&tel, 0, sizeof(tel));
        uint32_t seq;
        int notified = opti_seqlock_try_write_begin(&d->shm->telemetry_seq, 256u, &seq) == 0;
        if (notified) {
            d->shm->telemetry.lifecycle_state = (uint32_t)OPTI_STATE_DETACHING;
            opti_seqlock_write_end(&d->shm->telemetry_seq, seq);
        } else {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "lifecycle", "Telemetry busy during detach");
        }
#ifdef __PROSPERO__
        if (d->inject.remote_shm_va != 0u) {
            (void)opti_injector_sync_remote_shm(&d->inject, d->shm, &d->remote_shm_scratch,
                                                (uint32_t)OPTI_STATE_DETACHING, d->rest.state,
                                                opti_core_now_ms());
        }
#endif
        /* Wait up to 2000 ms for in-process module to unregister VideoOut buffers & drain GPU */
        for (wait_i = 0; wait_i < 80; ++wait_i) {
            daemon_sleep_ms(25u);
            if (d->inject.target_pid > 0 &&
                opti_proc_query_state(d->inject.target_pid) == OPTI_PROC_GONE) {
                break;
            }
            if (!notified && opti_seqlock_try_write_begin(&d->shm->telemetry_seq, 256u, &seq) == 0) {
                d->shm->telemetry.lifecycle_state = (uint32_t)OPTI_STATE_DETACHING;
                opti_seqlock_write_end(&d->shm->telemetry_seq, seq);
                notified = 1;
            }
#ifdef __PROSPERO__
            if (d->inject.remote_shm_va != 0u) {
                (void)opti_injector_sync_remote_shm(&d->inject, d->shm, &d->remote_shm_scratch,
                                                    (uint32_t)OPTI_STATE_DETACHING, d->rest.state,
                                                    opti_core_now_ms());
            }
#endif
            memset(&tel, 0, sizeof(tel));
            if (opti_ipc_read_telemetry(d->shm, &tel) == 0 && tel.module_injected == 0u) {
                break;
            }
        }
    }
    if (target_already_exiting &&
        d->early_diet_boot_watch &&
        !d->early_diet_saw_rest_suspend &&
        d->lifecycle.attached_title[0] != '\0') {
        const uint64_t       now_ms     = opti_core_now_ms();
        const int            allow_disk = opti_rest_allow_disk_io(&d->rest);
        OptiRuntimeTelemetry last_tel;
        const OptiRuntimeTelemetry *tel_ptr = NULL;
        uint64_t             hb_ms      = 0u;

        memset(&last_tel, 0, sizeof(last_tel));
        if (d->inject.injected && d->shm) {
            hb_ms = __atomic_load_n(&d->shm->game_heartbeat_ms, __ATOMIC_ACQUIRE);
            if (opti_ipc_read_telemetry(d->shm, &last_tel) == 0) {
                tel_ptr = &last_tel;
            }
        }
        {
            int boot_crash = opti_early_diet_teardown_is_boot_crash_ex(
                d->inject.injected,
                d->inject.loader_spawned,
                (int)d->early_diet_saw_frames,
                d->attach_done_ms,
                now_ms,
                hb_ms,
                d->cfg.upscaler,
                d->cfg.fg_mode,
                tel_ptr,
                d->hfw03_cut_mib != 0u);
            if (!boot_crash && d->gy12_active && !d->early_diet_saw_frames) {
                /* GY starts with forced OFF/OFF, so the shared helper treats
                 * zero frames as legitimate passthrough. GY25 has no marker:
                 * still roll back a quick zero-frame boot failure unless
                 * telemetry proves frames or explicit low-DMEM safe standby. */
                int safe_standby = 0;
                if (tel_ptr) {
                    if (tel_ptr->gpu.frames_processed > 0u ||
                        tel_ptr->fg_flips_presented > 0u ||
                        tel_ptr->real_dispatches > 0u) {
                        safe_standby = 1;
                    } else if ((tel_ptr->dmem_free_known &&
                                tel_ptr->dmem_free_bytes <= (UINT64_C(96) << 20)) ||
                               strstr(tel_ptr->fg_pacer_detail, "low DMEM") != NULL) {
                        safe_standby = 1;
                    }
                }
                if (!safe_standby) {
                    const int early_exit =
                        (d->attach_done_ms == 0u ||
                         (now_ms >= d->attach_done_ms &&
                          now_ms - d->attach_done_ms <= 20000u)) ||
                        (d->inject.injected && d->attach_done_ms > 0u &&
                         (hb_ms == 0u || hb_ms < d->attach_done_ms ||
                          hb_ms - d->attach_done_ms <= 20000u));
                    const int clean_close =
                        d->inject.injected && d->attach_done_ms > 0u &&
                        hb_ms > d->attach_done_ms + 3000u &&
                        now_ms >= hb_ms && (now_ms - hb_ms) < 2500u;
                    if (early_exit && !clean_close) {
                        boot_crash = 1;
                    }
                }
            }
            if (boot_crash) {
            int crash_rc;
            if (allow_disk) {
                opti_core_log_set_disk_enabled(1);
            }
            if (d->hfw03_cut_mib != 0u) {
                const int next_cut = opti_hfw03_step_down(d->data_dir, d->hfw03_cut_mib,
                                                          allow_disk);
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "hfw03",
                               "boot crash with cut=%u MiB; next launch cut=%d MiB",
                               (unsigned)d->hfw03_cut_mib, next_cut);
                if (next_cut >= 0) {
                    opti_loader_notify("Prism5 disabled early diet for %s after boot crash; relaunch game",
                                       d->lifecycle.attached_title);
                }
            } else {
                crash_rc = opti_title_handle_early_diet_crash(d->data_dir,
                                                              d->lifecycle.attached_title,
                                                              d->inject.dmem_diet_cut_bytes,
                                                              allow_disk);
                if (crash_rc == 1) {
                    opti_loader_notify("Prism5 lowered early diet to 768 MiB for %s after boot crash; relaunch game",
                                       d->lifecycle.attached_title);
                } else if (crash_rc == 0) {
                    opti_loader_notify("Prism5 disabled early diet for %s after boot crash; relaunch game",
                                       d->lifecycle.attached_title);
                }
            }
            }
        }
    }
    {
        const int detached_pid = d->inject.target_pid;
        opti_injector_detach(&d->inject, target_already_exiting, opti_rest_allow_disk_io(&d->rest));
        if (detached_pid > 0 && (target_already_exiting ||
            opti_proc_query_state(detached_pid) == OPTI_PROC_GONE)) {
            d->retiring_pid = detached_pid;
            recover_retired_writer(d);
        }
    }
    d->gpu_retiring = !opti_gpu_pipeline_shutdown_checked(&d->gpu);
    if (d->gpu_retiring) {
        opti_core_logf(OPTI_LOG_WARN, "lifecycle", "GPU still busy, holding next game until drain completes");
    }
    if (!target_already_exiting) {
        opti_adapter_uninstall_active(&d->adapter_ctx);
        if (d->patches_applied > 0u && d->adapter_ctx.eboot_base != 0u) {
            uint32_t rev = 0u;
            (void)opti_profile_revert_patches(&d->active_profile,
                                              d->adapter_ctx.eboot_base,
                                              d->adapter_ctx.eboot_size,
                                              opti_loader_mem_read_cb,
                                              opti_loader_mem_write_cb,
                                              &d->proc_mem_ctx,
                                              &rev);
        }
    }
    memset(&d->active_profile, 0, sizeof(d->active_profile));
    if (d->shm) {
        memset(&d->auto_diag_scratch, 0, sizeof(d->auto_diag_scratch));
        (void)opti_ipc_try_write_auto_diag(d->shm, &d->auto_diag_scratch, 256u);
    }
    pthread_mutex_lock(&g_config_mu);
    d->config_title[0] = 0;
    d->cfg = d->global_cfg;
    if (d->shm) {
        __atomic_store_n(&d->shm->game_heartbeat_ms, 0u, __ATOMIC_RELEASE);
        d->config_pending = opti_ipc_try_write_config(d->shm, &d->cfg, 256u) != 0;
    }
    pthread_mutex_unlock(&g_config_mu);
    d->patches_applied          = 0u;
    d->patches_skipped          = 0u;
    d->cave_va                  = 0u;
    d->cave_len                 = 0u;
    d->tight_dmem_recorded      = 0u;
    d->tight_dmem_escalated     = 0u;
    d->mem_diet_patches_applied = 0u;
    d->dmem_diet_auto_armed        = 0u;
    d->early_diet_boot_watch       = 0u;
    d->early_diet_saw_frames       = 0u;
    d->early_diet_saw_rest_suspend = 0u;
    d->hfw03_cut_mib               = 0u;
    d->gy04_scope                  = 0;
    d->gy12_active                 = 0u;
    opti_param_identity_reset(&d->param_identity);
    opti_gta_version_reset(&d->gta_version);
    d->attach_done_ms              = 0u;
#ifdef __PROSPERO__
    g_opti_hfw12_want              = 0;
#endif
    opti_core_log_set_disk_enabled(1);
    if (have_end_tel) {
        const unsigned rfps = (end_tel.gpu.real_fps > 0.0f && end_tel.gpu.real_fps < 1000.0f)
                                  ? (unsigned)(end_tel.gpu.real_fps + 0.5f)
                                  : 0u;
        const unsigned gfps = (end_tel.gpu.generated_fps > 0.0f && end_tel.gpu.generated_fps < 1000.0f)
                                  ? (unsigned)(end_tel.gpu.generated_fps + 0.5f)
                                  : 0u;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "lifecycle",
                       "session_end: %s up=%u fg=%u reg=%u of=%u oom=%u/%u fps=%u/%u fgf=%llu free=%uM det=%.48s",
                       end_title[0] ? end_title : "?",
                       (unsigned)end_tel.active_upscaler,
                       (unsigned)end_tel.active_fg_mode,
                       (unsigned)end_tel.fg_buffers_registered,
                       (unsigned)end_of_fg,
                       (unsigned)end_tel.oom_fallback_triggered,
                       (unsigned)end_tel.fg_oom_disabled,
                       rfps,
                       gfps,
                       (unsigned long long)end_tel.fg_flips_presented,
                       (unsigned)end_free_mib,
                       end_tel.fg_pacer_detail[0] ? end_tel.fg_pacer_detail : "none");
        if (end_deg[0] != '\0') {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "lifecycle",
                           "session_deg: %.95s", end_deg);
        }
    }
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "lifecycle",
                   "%s (exiting=%d)", d->gpu_retiring ? "teardown pending GPU drain" : "clean teardown complete",
                   target_already_exiting);
}

static void lc_on_state_change(void *user, uint32_t old_st, uint32_t new_st, const char *reason) {
    const OptiDaemon *d = (const OptiDaemon *)user;
#ifdef __PROSPERO__
    if (d && new_st == (uint32_t)OPTI_STATE_ACTIVE && !d->inject.injected &&
        reason && strcmp(reason, "hooks_active") == 0) {
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "lifecycle",
                       "%s -> %s (patches-only fallback: inject rc=%d: %s)",
                       opti_lifecycle_state_name(old_st),
                       opti_lifecycle_state_name(new_st),
                       (int)d->inject.last_error,
                       d->inject.last_detail[0] ? d->inject.last_detail : "module not injected");
        return;
    }
#else
    (void)d;
#endif
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "lifecycle", "%s -> %s (%s)",
                   opti_lifecycle_state_name(old_st),
                   opti_lifecycle_state_name(new_st),
                   reason ? reason : "");
}

/* =========================================================================
 * Telemetry Publisher -> OptiSharedState (lock-free seqlock for Web UI)
 * ========================================================================= */
static void publish_telemetry(OptiDaemon *d, uint64_t now_ms) {
    OptiRuntimeTelemetry tel;
    OptiBackendReadiness rdy;
    const OptiAdapter   *ad      = opti_adapter_get_active();
    const int            is_idle = (d->lifecycle.state == (uint32_t)OPTI_STATE_IDLE);

    memset(&tel, 0, sizeof(tel));
    if (!is_idle && d->inject.injected) {
        /* Preserve live GPU/adapter/readiness fields published by the in-process module.
         * Never stamp module_injected=1 onto a torn/contended read! */
        if (opti_ipc_read_telemetry(d->shm, &tel) != 0) {
            __atomic_store_n(&d->shm->loader_heartbeat_ms, now_ms, __ATOMIC_RELEASE);
            return;
        }
        tel.module_injected = 1u;
    }

    tel.console_model   = d->dmem.console_model;
    tel.fw_version      = d->fw_raw;
    memset(tel.fw_version_str, 0, sizeof(tel.fw_version_str));
    strncpy(tel.fw_version_str, d->fw_str, sizeof(tel.fw_version_str) - 1u);

    tel.lifecycle_state = d->lifecycle.state;
    tel.rest_mode_state = d->rest.state;
    tel.target_pid      = is_idle ? 0 : d->lifecycle.attached_pid;

    memset(tel.active_title_id, 0, sizeof(tel.active_title_id));
    memset(tel.active_game_name, 0, sizeof(tel.active_game_name));
    memset(tel.active_profile_id, 0, sizeof(tel.active_profile_id));
    if (!is_idle) {
        strncpy(tel.active_title_id, d->lifecycle.attached_title, sizeof(tel.active_title_id) - 1u);
        strncpy(tel.active_game_name, d->active_profile.game_name, sizeof(tel.active_game_name) - 1u);
        strncpy(tel.active_profile_id, d->active_profile.id, sizeof(tel.active_profile_id) - 1u);
    }

    tel.patches_applied_count = is_idle ? 0u : (uint8_t)(d->patches_applied > 255u ? 255u : d->patches_applied);
    tel.patches_skipped_count = is_idle ? 0u : (uint8_t)(d->patches_skipped > 255u ? 255u : d->patches_skipped);
    tel.uptime_sec            = (now_ms >= d->start_ms) ? ((now_ms - d->start_ms) / 1000u) : 0u;

    if (is_idle || !d->inject.injected) {
        if (!is_idle && ad) {
            tel.active_adapter = (uint32_t)ad->kind;
            strncpy(tel.active_adapter_name,
                    ad->name ? ad->name : opti_adapter_kind_name((uint32_t)ad->kind),
                    sizeof(tel.active_adapter_name) - 1u);
        } else {
            tel.active_adapter = (uint32_t)OPTI_ADAPTER_NONE;
            strncpy(tel.active_adapter_name, "none", sizeof(tel.active_adapter_name) - 1u);
        }

        tel.active_upscaler = d->gpu.upscaler_type;
        strncpy(tel.active_upscaler_name, opti_upscaler_name(tel.active_upscaler),
                sizeof(tel.active_upscaler_name) - 1u);

        tel.active_fg_mode       = d->gpu.fg_mode;
        tel.active_fg_multiplier = d->gpu.fg_multiplier;
        strncpy(tel.active_fg_name, opti_fg_mode_name(tel.active_fg_mode),
                sizeof(tel.active_fg_name) - 1u);

        if (!is_idle) {
            tel.render_width  = d->gpu.pub_key.render_width;
            tel.render_height = d->gpu.pub_key.render_height;
            tel.output_width  = d->gpu.pub_key.output_width;
            tel.output_height = d->gpu.pub_key.output_height;
            tel.hdr_active    = d->gpu.pub_inputs.hdr_enabled;
        }

        {
            const int nodiet_blocked =
                (!is_idle && !d->inject.dmem_diet_hooked && d->mem_diet_patches_applied == 0u &&
                 opti_title_has_early_diet_nodiet(d->data_dir, d->lifecycle.attached_title))
                    ? 1
                    : 0;
            tel.mem_diet_active = (!d->gy04_scope && !nodiet_blocked &&
                                   (d->dmem.diet_active || d->inject.dmem_diet_hooked)) ? 1u : 0u;
        }
        tel.oom_fallback_triggered = is_idle ? 0u : d->gpu.oom_fallback;
        tel.fg_oom_disabled        = is_idle ? 0u : d->gpu.fg_oom_disabled;
        tel.dmem_free_known        = d->dmem.free_probe_ok;
        tel.dmem_total_bytes       = d->dmem.total_bytes;
        tel.dmem_free_bytes        = d->dmem.total_free_bytes;
        tel.dmem_reserved_bytes    = is_idle ? 0u : d->gpu.vram_used_bytes;

        opti_gpu_pipeline_get_readiness(&d->gpu, &rdy);
        if (!is_idle) {
            opti_gpu_pipeline_get_stats_window(&d->gpu, &tel.gpu, &tel);
        }
        tel.module_injected   = 0u;
        tel.ps5vk_linked      = rdy.ps5vk_linked;
        tel.fsr3_ready        = rdy.fsr3_ready;
        tel.fsr31_sharp_ready = rdy.fsr31_sharp_ready;
        tel.fsr4_full_ready   = rdy.fsr4_full_ready;
        tel.fg_ready          = rdy.fg_ready;
        tel.trampoline_active   = is_idle ? 0u : (uint8_t)(opti_adapter_is_trampoline_active() ? 1u : 0u);
        tel.flip_pacer_active      = 0u;
        tel.fg_buffers_registered  = 0u;
        tel.hdmi_120hz_state       = is_idle ? 0u : opti_injector_poll_force120(&d->inject);
        tel.set_flip_rate_hooked   = 0u;
        tel.fg_scanout_width       = 0u;
        tel.fg_scanout_height      = 0u;
        tel.display_refresh_hz     = (tel.hdmi_120hz_state == 1u) ? 120u : 60u;
        tel.flip_rate_clamps       = 0u;
        memset(tel.fg_pacer_detail, 0, sizeof(tel.fg_pacer_detail));
        if (is_idle) {
            strncpy(tel.fg_pacer_detail, "idle", sizeof(tel.fg_pacer_detail) - 1u);
        } else if (d->lifecycle.state != (uint32_t)OPTI_STATE_ACTIVE) {
            strncpy(tel.fg_pacer_detail, "idle", sizeof(tel.fg_pacer_detail) - 1u);
        } else if (d->inject.last_error != 0 && d->inject.last_error != -3) {
            strncpy(tel.fg_pacer_detail,
                    (tel.hdmi_120hz_state == 1u) ? "patches-only (120Hz unverified)"
                                                 : "patches-only (module not attached)",
                    sizeof(tel.fg_pacer_detail) - 1u);
        } else if (d->gpu.fg_mode == (uint32_t)OPTI_FG_OFF) {
            strncpy(tel.fg_pacer_detail, "standby (FG OFF)", sizeof(tel.fg_pacer_detail) - 1u);
        } else {
            strncpy(tel.fg_pacer_detail, "standby (external daemon)", sizeof(tel.fg_pacer_detail) - 1u);
        }
        tel.real_dispatches     = is_idle ? 0u : rdy.real_dispatches;
        tel.pm4_blocks_inserted = is_idle ? 0u : tel.gpu.pm4_blocks_inserted;
        tel.fg_flips_presented  = is_idle ? 0u : tel.gpu.fg_flips_presented;

        tel.inject_error = is_idle ? 0 : d->inject.last_error;
        memset(tel.inject_detail, 0, sizeof(tel.inject_detail));
        if (!is_idle) {
            strncpy(tel.inject_detail, d->inject.last_detail, sizeof(tel.inject_detail) - 1u);
        }

        if (!is_idle && ad && d->lifecycle.state == (uint32_t)OPTI_STATE_ACTIVE) {
            (void)opti_adapter_query_drs(&d->adapter_ctx, &tel.drs);
        }
    } else {
        const int stale_err_detail =
            (tel.inject_error != 0 ||
             tel.inject_detail[0] == '\0' ||
             strstr(tel.inject_detail, "failed") != NULL ||
             strstr(tel.inject_detail, "error") != NULL);
        tel.inject_error = 0;
        if (stale_err_detail && d->inject.last_detail[0] != '\0') {
            memset(tel.inject_detail, 0, sizeof(tel.inject_detail));
            strncpy(tel.inject_detail, d->inject.last_detail, sizeof(tel.inject_detail) - 1u);
        }
    }

    (void)opti_ipc_try_write_telemetry(d->shm, &tel, 256u);
    __atomic_store_n(&d->shm->loader_heartbeat_ms, now_ms, __ATOMIC_RELEASE);
}

#ifdef __PROSPERO__
/*
 * Fast zero-opendir check for titles with explicit byte-verified mem_diet patches
 * (e.g. GTA VI PPSA38500) so early GOT DMEM diet runs BEFORE heavy profile/disk I/O.
 */
static int loader_quick_has_mem_diet(const OptiDaemon *d,
                                     const char       *title_id,
                                     const char       *game_version,
                                     OptiProfile      *scratch) {
    size_t total;
    size_t i;

    if (!d || !title_id || title_id[0] == '\0' || !scratch) {
        return 0;
    }
    if (opti_profile_validate_title_id(title_id) && d->profiles_dir[0] != '\0') {
        char        path[576];
        struct stat st;
        if (snprintf(path, sizeof(path), "%.511s/%.15s.ini",
                     d->profiles_dir, title_id) < (int)sizeof(path) &&
            stat(path, &st) == 0 && st.st_size > 0 && st.st_size <= 65536) {
            FILE *f = fopen(path, "rb");
            if (f) {
                const size_t sz  = (size_t)st.st_size;
                char        *buf = (char *)malloc(sz + 1u);
                if (buf) {
                    const size_t got = fread(buf, 1u, sz, f);
                    buf[got]         = '\0';
                    (void)fclose(f);
                    if (got > 0u &&
                        opti_profile_parse_ini(buf, got, scratch) == 0 &&
                        !scratch->is_wildcard &&
                        opti_profile_matches_title(scratch, title_id)) {
                        if (opti_profile_unverified_gta_1003(title_id, game_version, scratch->id)) {
                            free(buf);
                            return 0;
                        }
                        free(buf);
                        return opti_profile_has_mem_diet_patches(scratch, d->dmem.console_model);
                    }
                    free(buf);
                } else {
                    (void)fclose(f);
                }
            }
        }
    }
    total = opti_profile_embedded_count();
    for (i = 0u; i < total; ++i) {
        const char *hint = NULL;
        const char *ini  = NULL;
        size_t      ilen = 0u;
        if (opti_profile_embedded_at(i, NULL, &hint, &ini, &ilen) != 0 ||
            !hint || !ini || ilen == 0u ||
            strcmp(hint, "*") == 0 || strstr(hint, title_id) == NULL) {
            continue;
        }
        if (opti_profile_parse_ini(ini, ilen, scratch) == 0 &&
            !scratch->is_wildcard &&
            opti_profile_matches_title(scratch, title_id)) {
            if (opti_profile_unverified_gta_1003(title_id, game_version, scratch->id)) {
                return 0; /* stale 01.002.x sites must not suppress the generic budget path */
            }
            return opti_profile_has_mem_diet_patches(scratch, d->dmem.console_model);
        }
    }
    return 0;
}
#endif

/* =========================================================================
 * Attach Routine for ANY Running PS5 Game
 * ========================================================================= */
static void attach_to_game(OptiDaemon            *d,
                           const OptiWatchedProc *proc,
                           uint64_t               now_ms) {
    OptiPs5EbootInfo *eboot_info      = &d->eboot_info_scratch;
    uint64_t          eboot_base      = 0u;
    uint64_t          eboot_size      = 0u;
    uint32_t          fp_matched      = 0u;
    uint32_t          fp_total        = 0u;
    const int         orig_allow_disk = opti_rest_allow_disk_io(&d->rest);
    int               hfw_target      = 0;
    int               allow_metaphor_got_reloc = 0;
#ifdef __PROSPERO__
    int               diet_skipped_nodiet = 0;
    int               gy04_target = 0;
    int               gy12_active = 0;
    const char       *gy_version = "";
#endif

    /* Defer synchronous log file I/O until AFTER early DMEM GOT hooks land */
    opti_core_log_set_disk_enabled(0);
    if (opti_lifecycle_begin_attach(&d->lifecycle, proc->pid, proc->title_id, now_ms) != 0) {
        opti_core_log_set_disk_enabled(orig_allow_disk);
        return;
    }
    d->tight_dmem_recorded         = 0u;
    d->tight_dmem_escalated        = 0u;
    d->mem_diet_patches_applied    = 0u;
    d->dmem_diet_auto_armed        = 0u;
    d->early_diet_boot_watch       = 0u;
    d->early_diet_saw_frames       = 0u;
    d->early_diet_saw_rest_suspend = 0u;
    d->hfw03_cut_mib               = 0u;
    d->gy04_scope                  = 0;
    d->gy12_active                 = 0u;
    opti_param_identity_reset(&d->param_identity);
    opti_gta_version_reset(&d->gta_version);
    d->attach_done_ms              = 0u;
#ifdef __PROSPERO__
    g_opti_hfw12_want              = 0;
    /* Resolve exact Ghost of Yotei identity before fast discovery and
     * live-module reattach. Unknown version blocks generic diet too. */
    if (d->dmem.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
        strcmp(proc->title_id, OPTI_GY04_TITLE) == 0) {
        (void)opti_param_identity_read_cached(&d->param_identity, proc->title_id);
        gy_version = opti_param_identity_version(&d->param_identity);
        gy04_target = opti_gy04_scope(proc->title_id, gy_version, d->dmem.console_model);
        d->gy04_scope = gy04_target;
        if (gy04_target) {
            d->tight_dmem_recorded  = 1u;
            d->tight_dmem_escalated = 1u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
                "GY04 pid=%d: native DMEM size preserved; generic diet and auto-escalation blocked (version=%s)",
                (int)proc->pid, gy_version[0] ? gy_version : "?");
        }
    }
    /* Live-module re-attach guard (daemon restart while game already hosts our module):
     * probe game_heartbeat_ms BEFORE zeroing SHM or re-injecting a duplicate module. */
    if (d->check_preserved_shm && d->shm && opti_ipc_is_valid(d->shm)) {
        d->check_preserved_shm = 0;
        const uint64_t hb0 = __atomic_load_n(&d->shm->game_heartbeat_ms, __ATOMIC_ACQUIRE);
        if (hb0 != 0u) {
            OptiRuntimeTelemetry live_tel;
            memset(&live_tel, 0, sizeof(live_tel));
            if (opti_ipc_read_telemetry(d->shm, &live_tel) == 0 &&
                (live_tel.target_pid == proc->pid || live_tel.target_pid == 0)) {
                daemon_sleep_ms(150u);
                if (__atomic_load_n(&d->shm->game_heartbeat_ms, __ATOMIC_ACQUIRE) > hb0) {
                    OptiConfig live_cfg;
                    opti_core_log_set_disk_enabled(orig_allow_disk);
                    opti_profile_init(&d->active_profile);
                    (void)opti_profile_resolve_for_title(proc->title_id, d->profiles_dir,
                                                         &d->active_profile);
                    (void)opti_param_identity_read_cached(&d->param_identity, proc->title_id);
                    if (d->param_identity.known &&
                        (strcmp(d->active_profile.id, "default") == 0 ||
                         d->active_profile.game_name[0] == '\0' ||
                         strstr(d->active_profile.game_name, "Generic PS5") != NULL)) {
                        if (d->param_identity.name[0] != '\0') {
                            snprintf(d->active_profile.game_name,
                                     sizeof(d->active_profile.game_name), "%.95s",
                                     d->param_identity.name);
                        }
                        if (d->param_identity.version[0] != '\0') {
                            snprintf(d->active_profile.min_game_version,
                                     sizeof(d->active_profile.min_game_version), "%.23s",
                                     d->param_identity.version);
                        }
                    }
                    pthread_mutex_lock(&g_config_mu);
                    snprintf(d->config_title, sizeof(d->config_title), "%.15s", proc->title_id);
                    pthread_mutex_unlock(&g_config_mu);
                    if (opti_ipc_read_config(d->shm, &live_cfg) == 0) {
                        d->cfg = live_cfg;
                    }
                    memset(&d->inject, 0, sizeof(d->inject));
                    d->inject.injected   = 1;
                    d->inject.target_pid = proc->pid;
                    d->inject.last_error = 0;
                    snprintf(d->inject.last_detail, sizeof(d->inject.last_detail),
                             "re-attached to running GPU module");
                    opti_lifecycle_mark_active(&d->lifecycle);
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                                   "re-attached to live in-process GPU module in %s (pid %d)",
                                   proc->title_id, (int)proc->pid);
                    return;
                }
            }
        }
    }
#endif
    if (d->shm) {
        __atomic_store_n(&d->shm->game_heartbeat_ms, 0u, __ATOMIC_RELEASE);
    }

#ifdef __PROSPERO__
    /* Read the GTA VI revision once per attach and reuse it everywhere below.
     * A failed later read must never erase a verified version or let risky
     * generic diet/profile automation run before identification. */
    if (opti_gta_title_id(proc->title_id)) {
        const int gv_ok = opti_param_identity_read_cached(&d->param_identity, proc->title_id);
        (void)opti_gta_version_merge(&d->gta_version, gv_ok,
                                     opti_param_identity_version(&d->param_identity));
        if (!d->gta_version.known) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "compat",
                           "GTA VI %s: version identification failed; risky diet/profile automation disabled until recognized",
                           proc->title_id);
        }
    }
    /* Exact Metaphor PPSA20800 01.013.000 Base is the only confirmed layout
     * where dynsec r_offset is image-base-relative while vaddrbase=0x400000.
     * Read its already-cheap param identity before fast discovery; all other
     * titles/versions keep the legacy relocation path. */
    if (d->dmem.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
        strcmp(proc->title_id, "PPSA20800") == 0) {
        (void)opti_param_identity_read_cached(&d->param_identity, proc->title_id);
    }
    allow_metaphor_got_reloc = opti_ps5_metaphor_reloc_scope(
        proc->title_id, opti_param_identity_version(&d->param_identity),
        d->dmem.console_model);
    /* Fast-path Universal Early Direct Memory Diet FIRST (before opti_dmem_probe,
     * opendir(profiles_dir), param.json, and 512-PRX discovery).
     * Uses tight non-stopping polling (ZERO SIGSTOP/SIGCONT signals so libScePad /
     * libSceUserService / SceHid IPC never suffers EINTR or controller focus loss!). */
    {
        OptiConfig live_cfg        = d->cfg;
        uint32_t   diet_mode       = d->cfg.mem_diet_mode;
        uint32_t   eff_upscaler    = d->cfg.upscaler;
        uint32_t   eff_force120    = live_cfg.force_120hz;
        const char *gta_ver        = d->gta_version.known ? d->gta_version.version : "";
        int        has_model_diet;
        uint64_t   cut_bytes       = 0u;
        int        want_early_diet = 0;
        int        gy_eligible     = 0;
        uint32_t   hfw03_cut_mib   = 0u;

        has_model_diet = loader_quick_has_mem_diet(d, proc->title_id, gta_ver,
                                                   &d->active_profile);

        /* Exact-title experimental profile needs the real param.json version
         * before the generic flag path. Read it only for the known HFW title
         * on PS5 Base so all other launches keep the fast no-disk path. */
        if (d->dmem.console_model == (uint32_t)OPTI_CONSOLE_BASE &&
            strcmp(proc->title_id, OPTI_HFW_TITLE_ID) == 0) {
            (void)opti_param_identity_read_cached(&d->param_identity, proc->title_id);
            hfw_target = opti_title_is_hfw_base(
                d->dmem.console_model, proc->title_id,
                opti_param_identity_version(&d->param_identity));
        }
        g_opti_hfw12_want = hfw_target;

        if (!has_model_diet) {
            if (d->shm && opti_ipc_read_config(d->shm, &live_cfg) == 0) {
                diet_mode    = live_cfg.mem_diet_mode;
                eff_upscaler = live_cfg.upscaler;
                eff_force120 = live_cfg.force_120hz;
            }
            if (!__atomic_load_n(&d->idle_config_edited, __ATOMIC_ACQUIRE)) {
                OptiConfig ov_cfg = live_cfg;
                if (opti_config_load_title_override_if_newer(d->profiles_dir, proc->title_id,
                                                             d->config_path, &ov_cfg) == 0) {
                    diet_mode    = ov_cfg.mem_diet_mode;
                    eff_upscaler = ov_cfg.upscaler;
                    eff_force120 = ov_cfg.force_120hz;
                }
            }
            {
                const char *early_identity_ver =
                    opti_param_identity_version(&d->param_identity);
                if (opti_hfw_identity_unknown_base(d->dmem.console_model, proc->title_id,
                                                    early_identity_ver)) {
                    if (opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id)) {
                        diet_skipped_nodiet = 1;
                    }
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
                        "HFW %s: version identification failed; generic early-diet automation suppressed until identified",
                        proc->title_id);
                }
            }
            if (opti_gta_1003_generic_diet_blocked(proc->title_id, gta_ver)) {
                if (opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id)) {
                    diet_skipped_nodiet = 1;
                }
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
                    "GTA VI %s: generic early-diet budget suppressed for %s (version='%s' unverified/unknown; native timing/safe standby preserved)",
                    gta_ver[0] ? gta_ver : "unknown", proc->title_id,
                    gta_ver[0] ? gta_ver : "unknown");
            } else if (gy04_target) {
                diet_skipped_nodiet =
                    opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id);
                gy_eligible = gy04_target == 1 &&
                              diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO &&
                              eff_upscaler == (uint32_t)OPTI_UPSCALER_OFF &&
                              !eff_force120 && orig_allow_disk &&
                              !diet_skipped_nodiet &&
                              d->gy04_last_claim_pid != proc->pid;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
                    "GY25 automatic cut eligible=%d (diet=%u upscaler=%u force120=%u nodiet=%d saved_fg=%u)",
                    gy_eligible, (unsigned)diet_mode, (unsigned)eff_upscaler,
                    (unsigned)eff_force120, diet_skipped_nodiet, (unsigned)live_cfg.fg_mode);
            } else if (diet_mode == (uint32_t)OPTI_MEM_DIET_ON) {
                const int nodiet = opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id);
                if (!opti_generic_early_diet_allowed(
                        d->dmem.console_model, proc->title_id,
                        opti_param_identity_version(&d->param_identity),
                        diet_mode, 0, nodiet)) {
                    if (nodiet) {
                        diet_skipped_nodiet = 1;
                    }
                } else {
                    const uint64_t max_cut = opti_title_early_diet_max_cut_bytes(d->data_dir, proc->title_id);
                    want_early_diet = 1;
                    cut_bytes       = opti_dmem_diet_on_cut_bytes(max_cut, eff_upscaler);
                }
            } else if (diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO) {
                const uint64_t auto_cut = opti_title_early_diet_cut_bytes(d->data_dir, proc->title_id);
                if (auto_cut > 0u &&
                    opti_generic_early_diet_allowed(
                        d->dmem.console_model, proc->title_id,
                        opti_param_identity_version(&d->param_identity),
                        diet_mode, 1,
                        opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id))) {
                    want_early_diet = 1;
                    cut_bytes       = (auto_cut >= (UINT64_C(512) << 20))
                                          ? auto_cut
                                          : (UINT64_C(768) << 20);
                }
            }
        }
        if (gy04_target && has_model_diet) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "compat",
                           "GY04: custom diet profile found; local trial disabled");
        }
        if (hfw_target) {
            /* HFW03: exact title/version/Base profile keeps its own marker and
             * instruction signature. Diet OFF, 120 Hz and authoritative v2+
             * .nodiet markers disable the cut without modifying the marker. */
            if (opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id)) {
                diet_skipped_nodiet = 1;
            }
            hfw03_cut_mib = opti_hfw03_selected_cut_mib(d->data_dir, proc->title_id,
                                                         diet_mode, (int)eff_force120,
                                                         orig_allow_disk);
            cut_bytes      = (uint64_t)hfw03_cut_mib << 20;
            want_early_diet = hfw03_cut_mib > 0u;
            if (hfw03_cut_mib > 0u) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                               "HFW03 early diet for %s %s: cut=%u MiB",
                               proc->title_id, OPTI_HFW_GAME_VERSION,
                               (unsigned)hfw03_cut_mib);
            }
        }
        /* Always run the fast non-stopping early boot loop so BOTH optional early DMEM diet
         * AND the zero-RAM 32 MiB 32-bit VA window guard (Northlight Engine) install before
         * the title's boot Direct Memory allocations fill [0x2_0002_0000 .. 0x3_0000_0000). */
        {
            int      fast_ready = 0;
            int      diet_done  = want_early_diet ? 0 : 1;
            int      va_done    = 0;
            int      gy_done    = !gy_eligible;
            int      disc_try;
            uint32_t diet_attempts = 0u;
            unsigned gy_attempts = 0u;
            const char *gy_stage = "not_attempted";
            const char *gy_first_stage = NULL;
            OptiGy04Bounds gy_bounds;
            OptiGy04Result gy_rc = OPTI_GY04_NOT_READY;
            memset(&gy_bounds, 0, sizeof(gy_bounds));
            d->proc_mem_ctx.pid = proc->pid;
            memset(eboot_info, 0, sizeof(*eboot_info));
            for (disc_try = 0; disc_try < 60; ++disc_try) {
                /* Local budget probe runs before the heavy GOT/cave discovery. */
                if (!gy_done) {
                    ++gy_attempts;
                    if (opti_gy04_discover_bounds_ps5(proc->pid, &gy_bounds) == 0) {
                        gy_rc = opti_gy25_apply_auto(proc->title_id, gy_version,
                            d->dmem.console_model, diet_mode, eff_upscaler, eff_force120,
                            orig_allow_disk, gy_bounds.base, gy_bounds.image_size,
                            gy_bounds.text_size, opti_loader_mem_read_once_cb,
                            opti_loader_mem_write_once_cb, &d->proc_mem_ctx, &gy_stage);
                        if (gy_rc == OPTI_GY04_APPLIED ||
                            gy_rc == OPTI_GY04_WRITE_UNCERTAIN) {
                            d->gy04_last_claim_pid = proc->pid;
                        }
                    } else {
                        gy_rc = OPTI_GY04_NOT_READY;
                        gy_stage = gy_bounds.stage;
                    }
                    if (!gy_first_stage) {
                        gy_first_stage = gy_stage;
                    }
                    gy_done = gy_rc != OPTI_GY04_NOT_READY;
                }
                if (!fast_ready && !va_done) {
                    if (opti_eboot_discover_dmem_fast_ps5(proc->pid, eboot_info,
                                                          allow_metaphor_got_reloc) == 0 &&
                        eboot_info->eboot_base != 0u && eboot_info->cave_va != 0u &&
                        (eboot_info->has_dynsec_got_map != 0u || disc_try >= 5)) {
                        fast_ready = 1;
                    }
                }
                if (fast_ready && !va_done) {
                    if (!diet_done) {
                        if (!gy04_target && hfw_target && hfw03_cut_mib != 0u) {
                            uint8_t sig[OPTI_HFW03_SIG_BYTES] = {0};
                            if (opti_proc_mem_read(proc->pid, OPTI_HFW03_SIG_VA,
                                                   sig, sizeof(sig)) != 0 ||
                                !opti_hfw03_signature_ok(sig)) {
                                opti_core_logf((uint8_t)OPTI_LOG_WARN, "hfw03",
                                               "code signature mismatch; no cut");
                                hfw03_cut_mib = 0u;
                                cut_bytes     = 0u;
                                diet_done     = 1;
                            }
                        }
                        if (!diet_done && hfw_target && hfw03_cut_mib == 0u) {
                            diet_done = 1;
                        }
                    }
                    if (!diet_done) {
                        const int diet_rc = opti_injector_install_early_dmem_diet(
                            &d->inject, proc->pid, eboot_info, d->dmem.total_bytes, cut_bytes, NULL);
                        ++diet_attempts;
                        if (diet_rc == 0 && hfw_target && hfw03_cut_mib != 0u) {
                            d->hfw03_cut_mib = hfw03_cut_mib;
                        }
                        if (diet_rc == 0 && diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO &&
                            !hfw_target && !gy04_target) {
                            d->dmem_diet_auto_armed = 1u;
                        }
                        if (diet_rc != -2) {
                            diet_done = 1; /* Hooked cleanly or permanent non-timing skip */
                        } else if (!opti_dmem_diet_early_should_retry(diet_attempts)) {
                            diet_done = 1; /* short incomplete fallback; arm early VA guard now */
                            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                           "dmem_diet: early incomplete fallback deferred after %u attempts",
                                           (unsigned)diet_attempts);
                        }
                    }
                    if (diet_done) {
                        const int va_rc = opti_injector_install_early_va_guard(
                            &d->inject, proc->pid, eboot_info,
                            d->inject.dmem_diet_hooked ? 0 : 1);
                        if (va_rc != -2) {
                            va_done = 1; /* permanent non-timing skip or guard armed */
                        }
                    }
                }
                if (opti_gy04_poll_finished(va_done, gy_done)) {
                    break;
                }
                {
                    const OptiProcRunState pst = opti_proc_query_state(proc->pid);
                    if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
                        break;
                    }
                }
                daemon_sleep_ms(2u);
            }
            if (gy_eligible) {
                opti_core_logf(gy_rc == OPTI_GY04_APPLIED ? OPTI_LOG_INFO : OPTI_LOG_WARN,
                    "compat",
                    "GY25 pid=%d: local_budget=%s rc=%d nominal_cut_mib=256 rva=%#llx automatic=1",
                    (int)proc->pid, opti_gy04_result_name(gy_rc), (int)gy_rc,
                    (unsigned long long)OPTI_GY04_BUDGET_RVA);
                opti_core_logf(OPTI_LOG_INFO, "compat",
                    "GY12: attempts=%u first=%s last=%s va_done=%d base=%#llx image=%#llx raw_text=%#llx verified_text=%#llx via_vma=%d",
                    gy_attempts, gy_first_stage ? gy_first_stage : "none",
                    gy_stage ? gy_stage : "none", va_done,
                    (unsigned long long)gy_bounds.base,
                    (unsigned long long)gy_bounds.image_size,
                    (unsigned long long)gy_bounds.raw_text_size,
                    (unsigned long long)gy_bounds.text_size,
                    (int)gy_bounds.text_from_vma);
                if (gy_rc == OPTI_GY04_APPLIED) {
                    uint8_t started = 0xff;
                    int st_rc;
                    gy12_active = 1;
                    d->gy12_active = 1u;
                    st_rc = opti_proc_mem_read(proc->pid,
                        gy_bounds.base + OPTI_GY04_STARTED_RVA, &started, 1);
                    opti_core_logf(OPTI_LOG_INFO, "compat",
                        "GY12: post-write native_pool_started=%u read_rc=%d (not proof of allocation)",
                        (unsigned)started, st_rc);
                }
            }
        }
    }
#endif

    opti_core_log_set_disk_enabled(opti_rest_allow_disk_io(&d->rest));
#ifdef __PROSPERO__
    if (diet_skipped_nodiet) {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "dmem_diet: skipped for %s (.nodiet active after prior boot crash)",
                       proc->title_id);
    }
#endif
    opti_dmem_probe(&d->cfg, 0, &d->dmem);

    /* 1. Resolve best profile (disk override -> embedded -> '*' fallback) */
    opti_profile_init(&d->active_profile);
    if (opti_profile_resolve_for_title(proc->title_id, d->profiles_dir, &d->active_profile) != 0) {
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                       "no profile matched %s; using wildcard defaults", proc->title_id);
    } else {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                       "matched profile '%s' (%s) for %s (pid %d)",
                       d->active_profile.id, d->active_profile.game_name,
                       proc->title_id, (int)proc->pid);
    }

    {
        memset(&d->auto_diag_scratch, 0, sizeof(d->auto_diag_scratch));
        (void)opti_param_identity_read_cached(&d->param_identity, proc->title_id);
        const int identity_known = d->param_identity.known;
        if (opti_gta_title_id(proc->title_id)) {
            (void)opti_gta_version_merge(&d->gta_version, identity_known,
                                         opti_param_identity_version(&d->param_identity));
        }
        if (identity_known) {
            snprintf(d->auto_diag_scratch.param_json_name,
                     sizeof(d->auto_diag_scratch.param_json_name), "%.127s",
                     d->param_identity.name);
            snprintf(d->auto_diag_scratch.param_json_version,
                     sizeof(d->auto_diag_scratch.param_json_version), "%.31s",
                     d->param_identity.version);
            snprintf(d->auto_diag_scratch.param_json_path,
                     sizeof(d->auto_diag_scratch.param_json_path), "%.191s",
                     d->param_identity.path);
            if (strcmp(d->active_profile.id, "default") == 0 ||
                d->active_profile.game_name[0] == '\0' ||
                strstr(d->active_profile.game_name, "Generic PS5") != NULL) {
                if (d->param_identity.name[0] != '\0') {
                    snprintf(d->active_profile.game_name,
                             sizeof(d->active_profile.game_name), "%.95s",
                             d->param_identity.name);
                }
                if (d->param_identity.version[0] != '\0') {
                    snprintf(d->active_profile.min_game_version,
                             sizeof(d->active_profile.min_game_version), "%.23s",
                             d->param_identity.version);
                }
            }
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "autodetect",
                           "identity: %s -> '%s' ver=%s (%s)",
                           proc->title_id, d->param_identity.name,
                           d->param_identity.version[0] ? d->param_identity.version : "?",
                           d->param_identity.path);
        }
        if (opti_gta_title_id(proc->title_id) && d->gta_version.known) {
            snprintf(d->auto_diag_scratch.param_json_version,
                     sizeof(d->auto_diag_scratch.param_json_version),
                     "%.31s", d->gta_version.version);
        }
    }
    const char *identity_ver = opti_param_identity_version(&d->param_identity);

    /* GTA VI 01.003.001 (or an unresolved GTA VI revision): gta-vi profile
     * carries 01.002.x patch/hook sites that cannot be trusted. Keep generic
     * adapters/calibration; known 01.002.x keeps the verified profile. */
    {
        const char *gta_ver = d->gta_version.known ? d->gta_version.version : "";
        if (opti_profile_unverified_gta_1003(proc->title_id, gta_ver,
                                             d->active_profile.id)) {
            char        old_id[32];
            OptiProfile fallback;
            snprintf(old_id, sizeof(old_id), "%.31s", d->active_profile.id);
            if (opti_profile_clean_fallback(&fallback, d->auto_diag_scratch.param_json_name,
                                            gta_ver) == 0) {
                d->active_profile = fallback;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                               "profile '%s' is not verified for %s %s; using clean wildcard fallback without patches/vtable/flip hints (disk default.ini ignored)",
                               old_id, proc->title_id, gta_ver[0] ? gta_ver : "(unknown)");
            }
        }
    }
    (void)opti_ipc_try_write_auto_diag(d->shm, &d->auto_diag_scratch, 256u);

#ifdef __PROSPERO__
    hfw_target = opti_title_is_hfw_base(d->dmem.console_model, proc->title_id,
                                        identity_ver);
    g_opti_hfw12_want = hfw_target;
    OptiCompatRule compat;
    const int compat_src = opti_compat_resolve(d->profiles_dir, proc->title_id,
        identity_ver, d->dmem.console_model,
        d->active_profile.engine, &compat);
    opti_core_logf(OPTI_LOG_INFO, "compat", "%s v%s policy=%s r%u %s native60=%u wait_swap=%u defer120=%u prefer60=%u guard=%u",
        proc->title_id, identity_ver, compat.id, compat.revision,
        compat_src > 0 ? "test" : (compat_src < 0 ? "test rejected, embedded" : "embedded"),
        (unsigned)compat.native60, (unsigned)compat.wait_swap, (unsigned)compat.defer120, (unsigned)compat.prefer60, (unsigned)compat.guard);
#endif

    pthread_mutex_lock(&g_config_mu);
    /* Reload global config, layer matched profile engine calibration defaults (e.g. GTA VI neg_xy),
     * then apply any per-title override ONLY if the user did not just change settings while IDLE
     * and the per-title override is at least as fresh as global config.ini! */
    {
        const int edited_idle = __atomic_exchange_n(&d->idle_config_edited, 0, __ATOMIC_ACQ_REL);
        if (edited_idle) {
            OptiConfig live_cfg;
            if (d->shm && opti_ipc_read_config(d->shm, &live_cfg) == 0) {
                d->cfg = live_cfg;
            }
            d->global_cfg = d->cfg;
            opti_config_apply_profile_defaults(&d->cfg, &d->active_profile);
            (void)opti_config_save_title_override(d->profiles_dir, proc->title_id, &d->cfg,
                                                  opti_rest_allow_disk_io(&d->rest));
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                           "kept fresh idle config for %s (upscaler=%s fg=%s)",
                           proc->title_id,
                           opti_upscaler_name(d->cfg.upscaler),
                           opti_fg_mode_name(d->cfg.fg_mode));
        } else {
            int ov_rc;
            opti_config_init_defaults(&d->cfg);
            (void)opti_config_load_file(d->config_path, &d->cfg);
            d->global_cfg = d->cfg;
            opti_config_apply_profile_defaults(&d->cfg, &d->active_profile);
            ov_rc = opti_config_load_title_override_if_newer(d->profiles_dir,
                                                             proc->title_id,
                                                             d->config_path,
                                                             &d->cfg);
            if (ov_rc == 1) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                               "skipped stale per-title override for %s (global config.ini is newer)",
                               proc->title_id);
            }
        }
        if (d->gy04_scope) {
            d->cfg.upscaler    = (uint32_t)OPTI_UPSCALER_OFF;
            d->cfg.fg_mode     = (uint32_t)OPTI_FG_OFF;
            d->cfg.force_120hz = 0u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
                           "GY04: startup config OFF/OFF/native refresh; activate FG only after 3D");
        }
        snprintf(d->config_title, sizeof(d->config_title), "%.15s", proc->title_id);
        d->config_pending = opti_ipc_try_write_config(d->shm, &d->cfg, 256u) != 0;
    }
    pthread_mutex_unlock(&g_config_mu);

    /* Publish 'attaching' + matched title/PID immediately so Web UI never appears stuck on 'idle' */
    publish_telemetry(d, opti_core_now_ms());

    /* 2. Discover full eboot bounds (incl. 16 graphics hooks, PRXs, .data/.got) & code cave */
    d->proc_mem_ctx.pid = proc->pid;
    {
        int disc_try;
        memset(eboot_info, 0, sizeof(*eboot_info));
        for (disc_try = 0; disc_try < 10; ++disc_try) {
            if (opti_eboot_discover_ps5(proc->pid, eboot_info, allow_metaphor_got_reloc) == 0 &&
                eboot_info->eboot_base != 0u) {
                break;
            }
            if (opti_proc_query_state(proc->pid) == OPTI_PROC_GONE) {
                break;
            }
            daemon_sleep_ms(25u);
        }
    }
    eboot_base  = eboot_info->eboot_base;
    eboot_size  = eboot_info->eboot_size;
    d->cave_va  = eboot_info->cave_va;
    d->cave_len = eboot_info->cave_len;
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                   "eboot base=%#llx size=%#llx data=%#llx/%#llx pltgot=%#llx/%#llx relro=%#llx cave=%#llx (%zu B eh=%u)",
                   (unsigned long long)eboot_base,
                   (unsigned long long)eboot_size,
                   (unsigned long long)eboot_info->data_base,
                   (unsigned long long)eboot_info->data_size,
                   (unsigned long long)eboot_info->pltgot,
                   (unsigned long long)eboot_info->pltgot_size,
                   (unsigned long long)eboot_info->relro_end,
                   (unsigned long long)d->cave_va,
                   d->cave_len,
                   (unsigned)eboot_info->cave_is_eh_frame);
    if (d->cave_va != 0u && d->cave_len > 0u) {
        (void)opti_cave_make_exec_ps5(proc->pid, d->cave_va, d->cave_len);
    }
    /* Publish dynsec 14-NID hook map + loaded graphics PRXs immediately into OptiAutoDiag */
    {
        opti_injector_populate_auto_diag(&d->inject, proc->pid, eboot_info, &d->auto_diag_scratch);
        d->auto_diag_scratch.dmem_total_mib         = (uint32_t)(d->dmem.total_bytes >> 20);
        d->auto_diag_scratch.dmem_free_mib          = (uint32_t)(d->dmem.total_free_bytes >> 20);
        d->auto_diag_scratch.dmem_largest_block_mib = (uint32_t)(d->dmem.largest_free_bytes >> 20);
        d->auto_diag_scratch.diet_applied           = ((!d->gy04_scope &&
                                                        (!hfw_target || d->hfw03_cut_mib != 0u)) &&
                                                       (d->inject.dmem_diet_hooked ||
                                                        d->mem_diet_patches_applied > 0u ||
                                                        (d->dmem.diet_active &&
                                                         !opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id))))
                                                          ? 1u
                                                          : 0u;
        (void)opti_ipc_try_write_auto_diag(d->shm, &d->auto_diag_scratch, 256u);
    }

    /* 3. Advisory build fingerprint check + fast byte-verified patches FIRST (incl. Base PS5 -1 GiB diet)
     * so mandatory Direct Memory diet sites land in milliseconds before optional boot GOT hooks. */
    (void)opti_profile_verify_fingerprints(&d->active_profile, eboot_base, eboot_size,
                                           opti_loader_mem_read_cb, &d->proc_mem_ctx,
                                           &fp_matched, &fp_total);
    if (fp_total > 0u) {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                       "fingerprints matched %u/%u (advisory)", fp_matched, fp_total);
    }

    d->patches_applied          = 0u;
    d->patches_skipped          = 0u;
    d->mem_diet_patches_applied = 0u;
    if (!d->gy04_scope && d->active_profile.patch_count > 0u) {
        const int has_model_diet = opti_profile_has_mem_diet_patches(&d->active_profile,
                                                                     d->dmem.console_model);
        /*
         * Always invoke opti_profile_apply_patches() even when general patches
         * are disabled so mandatory -1 GiB OPTI_PATCH_CAT_MEM_DIET sites still
         * execute per cfg->mem_diet_mode (adapter_profile.c gates general sites).
         */
        (void)opti_profile_apply_patches(&d->active_profile,
                                         eboot_base,
                                         eboot_size,
                                         d->dmem.console_model,
                                         &d->cfg,
                                         opti_loader_mem_read_cb,
                                         opti_loader_mem_write_cb,
                                         &d->proc_mem_ctx,
                                         &d->patches_applied,
                                         &d->patches_skipped);
        if (has_model_diet && d->dmem.diet_active && d->patches_applied > 0u) {
            if (d->patches_skipped == 0u) {
                d->mem_diet_patches_applied = 1u;
            } else {
                uint32_t mi;
                for (mi = 0u; mi < d->active_profile.patch_count && mi < OPTI_PROFILE_MAX_PATCHES; ++mi) {
                    const OptiBytePatch *mp = &d->active_profile.patches[mi];
                    uint8_t              cur[OPTI_PROFILE_MAX_PATCH_BYTES];
                    if (mp->category != OPTI_PATCH_CAT_MEM_DIET ||
                        mp->length == 0u || mp->length > OPTI_PROFILE_MAX_PATCH_BYTES) {
                        continue;
                    }
                    if (mp->required_model == 1u &&
                        d->dmem.console_model == (uint32_t)OPTI_CONSOLE_PRO) {
                        continue;
                    }
                    if (mp->required_model == 2u &&
                        d->dmem.console_model != (uint32_t)OPTI_CONSOLE_PRO) {
                        continue;
                    }
                    if (eboot_size > 0u &&
                        (mp->offset >= eboot_size || mp->length > eboot_size - mp->offset)) {
                        continue;
                    }
                    if (opti_loader_mem_read_cb(&d->proc_mem_ctx, eboot_base + mp->offset,
                                                cur, mp->length) == 0 &&
                        memcmp(cur, mp->patch, mp->length) == 0) {
                        d->mem_diet_patches_applied = 1u;
                        break;
                    }
                }
            }
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                       "byte-verified patches: applied=%u skipped=%u (diet=%u)",
                       d->patches_applied, d->patches_skipped, (unsigned)d->dmem.diet_active);
        if (d->patches_skipped > 0u) {
            uint32_t pi;
            for (pi = 0u; pi < d->active_profile.patch_count && pi < OPTI_PROFILE_MAX_PATCHES; ++pi) {
                const OptiBytePatch *pp = &d->active_profile.patches[pi];
                uint8_t              cur[OPTI_PROFILE_MAX_PATCH_BYTES];
                int                  rrc;
                if (pp->length == 0u || pp->length > OPTI_PROFILE_MAX_PATCH_BYTES) {
                    continue;
                }
                if (pp->category != OPTI_PATCH_CAT_MEM_DIET &&
                    (!d->cfg.enable_game_patches || !pp->enabled_by_default)) {
                    continue;
                }
                if (pp->category == OPTI_PATCH_CAT_MEM_DIET && !d->dmem.diet_active) {
                    continue;
                }
                if (pp->required_model == 1u && d->dmem.console_model != (uint32_t)OPTI_CONSOLE_BASE) {
                    continue;
                }
                if (pp->required_model == 2u && d->dmem.console_model != (uint32_t)OPTI_CONSOLE_PRO) {
                    continue;
                }
                if (eboot_size > 0u && (pp->offset >= eboot_size || pp->length > eboot_size - pp->offset)) {
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                                   "patch skipped: %s off=%#llx (rc=-3 out_of_bounds)",
                                   pp->name[0] ? pp->name : "unnamed",
                                   (unsigned long long)pp->offset);
                    continue;
                }
                rrc = opti_proc_mem_read(proc->pid, eboot_base + pp->offset, cur, pp->length);
                if (rrc != 0) {
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                                   "patch skipped: %s off=%#llx (rc=-1 read_io_err)",
                                   pp->name[0] ? pp->name : "unnamed",
                                   (unsigned long long)pp->offset);
                } else if (memcmp(cur, pp->patch, pp->length) != 0) {
                    const int is_mismatch = (memcmp(cur, pp->expected, pp->length) != 0);
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                                   "patch skipped: %s off=%#llx (rc=%d %s)",
                                   pp->name[0] ? pp->name : "unnamed",
                                   (unsigned long long)pp->offset,
                                   is_mismatch ? -2 : -1,
                                   is_mismatch ? "byte_mismatch" : "write_io_err");
                }
            }
        }
    }
    publish_telemetry(d, opti_core_now_ms());

#ifdef __PROSPERO__
    /* 3a. Deferred Universal Early Direct Memory Diet fallback if config loaded above enabled ON
     * (or if no model-applicable mem_diet byte patches applied and tight_dmem flag is armed). */
    const int deferred_nodiet = opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id);
    const int hfw_identity_unknown = opti_hfw_identity_unknown_base(
        d->dmem.console_model, proc->title_id, identity_ver);
    if (hfw_target) {
        if (!d->inject.dmem_diet_hooked && d->mem_diet_patches_applied == 0u &&
            d->cfg.mem_diet_mode != (uint32_t)OPTI_MEM_DIET_OFF &&
            !d->cfg.force_120hz && orig_allow_disk) {
            uint32_t cut_mib = opti_hfw03_selected_cut_mib(
                d->data_dir, proc->title_id, d->cfg.mem_diet_mode,
                (int)d->cfg.force_120hz, orig_allow_disk);
            uint8_t  sig[OPTI_HFW03_SIG_BYTES] = {0};
            if (cut_mib != 0u &&
                (opti_proc_mem_read(proc->pid, OPTI_HFW03_SIG_VA,
                                    sig, sizeof(sig)) != 0 ||
                 !opti_hfw03_signature_ok(sig))) {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "hfw03",
                               "code signature mismatch; no cut");
                cut_mib = 0u;
            }
            if (cut_mib != 0u) {
                if (d->inject.va_guard_hooked && d->inject.va_guard_count > 0u) {
                    opti_injector_unhook_va_guard_gots(&d->inject, proc->pid);
                }
                if (opti_injector_install_early_dmem_diet(&d->inject, proc->pid, eboot_info,
                                                          d->dmem.total_bytes,
                                                          (uint64_t)cut_mib << 20, NULL) == 0) {
                    d->hfw03_cut_mib = cut_mib;
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                                   "HFW03 deferred early diet for %s %s: cut=%u MiB",
                                   proc->title_id, identity_ver,
                                   (unsigned)cut_mib);
                    if (d->inject.va_guard_hooked && d->inject.va_guard_once_va != 0u &&
                        d->inject.dmem_diet_data_va != 0u) {
                        const uint64_t guard_fn = d->inject.va_guard_once_va;
                        (void)opti_proc_mem_write(proc->pid,
                                                  d->inject.dmem_diet_data_va +
                                                      offsetof(OptiDmemDietData, fn_va_guard),
                                                  &guard_fn, sizeof(guard_fn));
                    }
                }
            }
        } else if (d->inject.dmem_diet_hooked) {
            (void)opti_injector_recheck_dmem_diet(&d->inject, proc->pid, eboot_info);
        }
    } else if (gy04_target) {
        /* Exact Yotei target uses only the bounded local budget cut above;
         * never install a generic diet or auto-escalate memory. */
    } else if (opti_gta_1003_generic_diet_blocked(
                   proc->title_id,
                   d->gta_version.known ? d->gta_version.version : "")) {
        if (deferred_nodiet) {
            diet_skipped_nodiet = 1;
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
            "GTA VI %s: deferred generic early diet refused for %s (unverified/unknown memory profile)",
            d->gta_version.known ? d->gta_version.version : "(unknown)", proc->title_id);
    } else if (hfw_identity_unknown) {
        if (deferred_nodiet) {
            diet_skipped_nodiet = 1;
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "compat",
            "HFW %s: version identification failed; deferred generic early diet refused until identified",
            proc->title_id);
    } else if (!d->inject.dmem_diet_hooked && d->mem_diet_patches_applied == 0u &&
        opti_generic_early_diet_allowed(
            d->dmem.console_model, proc->title_id, identity_ver,
            d->cfg.mem_diet_mode,
            d->cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO
                ? opti_title_should_arm_auto_early_diet(d->data_dir, proc->title_id)
                : 0,
            deferred_nodiet)) {
        const uint64_t auto_cut  = opti_title_early_diet_cut_bytes(d->data_dir, proc->title_id);
        const uint64_t max_cut   = opti_title_early_diet_max_cut_bytes(d->data_dir, proc->title_id);
        const uint64_t on_cut    = opti_dmem_diet_on_cut_bytes(max_cut, d->cfg.upscaler);
        const uint64_t cut_bytes = (d->cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_ON)
                                       ? on_cut
                                       : (auto_cut >= (UINT64_C(512) << 20)
                                              ? auto_cut
                                              : (UINT64_C(768) << 20));
        if (d->inject.va_guard_hooked && d->inject.va_guard_count > 0u) {
            /* Restore va_win_guard GOT hooks before deferred dmem_diet reads stock GOTs */
            opti_injector_unhook_va_guard_gots(&d->inject, proc->pid);
        }
        if (opti_injector_install_early_dmem_diet(&d->inject, proc->pid, eboot_info,
                                                  d->dmem.total_bytes, cut_bytes, NULL) == 0) {
            if (d->cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_AUTO) {
                d->dmem_diet_auto_armed = 1u;
            }
            if (d->inject.va_guard_hooked && d->inject.va_guard_once_va != 0u &&
                d->inject.dmem_diet_data_va != 0u) {
                const uint64_t guard_fn = d->inject.va_guard_once_va;
                (void)opti_proc_mem_write(proc->pid,
                                          d->inject.dmem_diet_data_va +
                                              offsetof(OptiDmemDietData, fn_va_guard),
                                          &guard_fn, sizeof(guard_fn));
            }
        }
    } else if (!d->inject.dmem_diet_hooked && d->mem_diet_patches_applied == 0u &&
               d->cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_ON &&
               !diet_skipped_nodiet &&
               opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id)) {
        diet_skipped_nodiet = 1;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "dmem_diet: skipped for %s (.nodiet active after prior boot crash)",
                       proc->title_id);
    } else if (d->inject.dmem_diet_hooked) {
        /* Belt-and-suspenders guard if rtld relocated late after early SIGCONT */
        (void)opti_injector_recheck_dmem_diet(&d->inject, proc->pid, eboot_info);
    }
    if (!d->inject.va_guard_hooked) {
        /* Instant fallback using full eboot discovery if fast boot scan missed DMEM GOTs */
        (void)opti_injector_install_early_va_guard(&d->inject, proc->pid, eboot_info, 0);
    }

    /* 3b. Optional Universal HDMI 120 Hz Negotiator FIRST (games call sceVideoOutOpen before RegisterBuffers2!) */
    const int native_refresh = opti_keep_native_refresh(
        compat.defer120 && d->dmem.console_model == OPTI_CONSOLE_BASE, proc->title_id,
        identity_ver, d->patches_applied, d->patches_skipped);
    OptiDmemSnapshot display_mem = d->dmem;
    if (compat.defer120 && d->dmem.console_model == OPTI_CONSOLE_BASE && d->cfg.force_120hz && !native_refresh) {
        OptiDmemSnapshot fresh;
        opti_dmem_probe(&d->cfg, 0, &fresh);
        if (fresh.free_probe_ok) display_mem = fresh;
    }
    const int defer_120 = d->cfg.force_120hz && (native_refresh ||
        opti_skip_early_120(compat.defer120, display_mem.free_probe_ok, display_mem.total_free_bytes));
    if (native_refresh) {
        opti_core_logf(OPTI_LOG_INFO, "loader", "%s: keeping native refresh (unverified timing)",
                       proc->title_id);
    } else if (defer_120) {
        opti_core_logf(OPTI_LOG_INFO, "loader", "%s: deferring Force 120 Hz, only %u MiB free",
                       proc->title_id, (unsigned)(display_mem.total_free_bytes >> 20));
    } else if (d->cfg.force_120hz) {
        (void)opti_injector_install_force120(&d->inject, proc->pid, eboot_info);
    }

    /* 3c. Fast bounded early RegisterBuffers2 swapchain capture BEFORE the game's first flip */
    if (gy04_target == 1) {
        (void)opti_injector_install_gy06_reg(&d->inject, proc->pid, eboot_info, &d->active_profile);
    } else {
        (void)opti_injector_install_early_reg(&d->inject, proc->pid, eboot_info, &d->active_profile);
    }
    publish_telemetry(d, opti_core_now_ms());
#endif

    /* Publish unmatched graphics NIDs (incl. sceVideoOutConfigureOutput "w0hLuNarQxY") into SHM
     * BEFORE opti_injector_attach() so the injected module discovers its GOT VA immediately
     * without changing include/opti_ipc.h ABI! Also include GOT-scan fallback slot if discovered. */
    if (d->shm && (eboot_info->unmatched_count > 0u || d->inject.force120_cfg_got_va != 0u)) {
        uint32_t ucnt = (eboot_info->unmatched_count <= OPTI_AUTO_DIAG_MAX_UNMATCHED)
                            ? eboot_info->unmatched_count
                            : OPTI_AUTO_DIAG_MAX_UNMATCHED;
        uint32_t ui;
        int      has_cfg = 0;
        uint32_t odd_seq;
        if (opti_seqlock_try_write_begin(&d->shm->auto_diag_seq, 256u, &odd_seq) == 0) {
            if (ucnt > 0u) {
                memcpy(d->shm->auto_diag.unmatched_gfx_nids, eboot_info->unmatched_gfx_nids,
                       (size_t)ucnt * sizeof(OptiUnmatchedNidEntry));
            }
            for (ui = 0u; ui < ucnt; ++ui) {
                if (strcmp(d->shm->auto_diag.unmatched_gfx_nids[ui].nid, "w0hLuNarQxY") == 0) {
                    has_cfg = 1;
                    if (d->shm->auto_diag.unmatched_gfx_nids[ui].got_va == 0u &&
                        d->inject.force120_cfg_got_va != 0u) {
                        d->shm->auto_diag.unmatched_gfx_nids[ui].got_va = d->inject.force120_cfg_got_va;
                    }
                    break;
                }
            }
            if (!has_cfg && d->inject.force120_cfg_got_va != 0u && ucnt < OPTI_AUTO_DIAG_MAX_UNMATCHED) {
                memset(&d->shm->auto_diag.unmatched_gfx_nids[ucnt], 0, sizeof(OptiUnmatchedNidEntry));
                memcpy(d->shm->auto_diag.unmatched_gfx_nids[ucnt].nid, "w0hLuNarQxY", 12u);
                d->shm->auto_diag.unmatched_gfx_nids[ucnt].got_va = d->inject.force120_cfg_got_va;
                ucnt++;
            }
            d->shm->auto_diag.unmatched_count = ucnt;
            opti_seqlock_write_end(&d->shm->auto_diag_seq, odd_seq);
        }
    }

    /* 4. Initialize GPU worker-ring pipeline & cross-process safe adapter attach */
    opti_gpu_pipeline_init(&d->gpu, d->dmem.console_model);

    memset(&d->adapter_ctx, 0, sizeof(d->adapter_ctx));
    d->adapter_ctx.title_id        = d->lifecycle.attached_title;
    d->adapter_ctx.game_version    = identity_ver[0] != '\0'
                                         ? identity_ver
                                         : d->active_profile.min_game_version;
    d->adapter_ctx.eboot_base      = eboot_base;
    d->adapter_ctx.eboot_size      = eboot_size;
    d->adapter_ctx.console_model   = d->dmem.console_model;
    d->adapter_ctx.fw_version      = d->fw_raw;
    d->adapter_ctx.config          = &d->cfg;
    d->adapter_ctx.active_profile  = &d->active_profile;
    d->adapter_ctx.on_frame_before       = opti_gpu_on_frame_before;
    d->adapter_ctx.on_frame_after        = opti_gpu_on_frame_after;
    d->adapter_ctx.user_data             = &d->gpu;
    d->adapter_ctx.agc_submit_dcb_got_va       = eboot_info->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_DCB];
    d->adapter_ctx.agc_submit_multi_dcb_got_va = eboot_info->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB];
    d->adapter_ctx.agc_submit_acb_got_va       = eboot_info->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_ACB];
    d->adapter_ctx.agc_submit_multi_acb_got_va = eboot_info->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB];
    d->adapter_ctx.gnm_submit_cb_got_va        = eboot_info->dynsec_got[OPTI_DYNHOOK_GNM_SUBMIT_CB];
    d->adapter_ctx.pssr_size_got_va      = eboot_info->dynsec_got[OPTI_DYNHOOK_PSSR_SIZE];
    d->adapter_ctx.pssr_write_got_va     = eboot_info->dynsec_got[OPTI_DYNHOOK_PSSR_WRITE];
    d->adapter_ctx.shared_state          = d->shm;

#ifdef __PROSPERO__
    /*
     * Build OptiModuleBootstrap and self-inject the embedded libps5vk GPU module
     * into the target game PID via XOM-safe code-cave / dynamic flip-GOT handoff.
     * On fallback (e.g., loader-only build without embedded module), stay cleanly
     * in external-daemon mode (verified patches + -1 GiB diet active, zero crash).
     */
    {
        OptiModuleBootstrap *boot                = &d->boot_scratch;
        int                  diet_crash_notified = 0;
        opti_bootstrap_init(boot);
        boot->flags |= opti_compat_flags(&compat);
        if (gy12_active) boot->flags |= (uint32_t)OPTI_BOOT_FLAG_GY12_ACTIVE;
        if (compat.defer120 && d->dmem.console_model == OPTI_CONSOLE_BASE)
            boot->flags |= OPTI_BOOT_FLAG_RECHECK_DMEM;
        if (native_refresh) boot->flags |= OPTI_BOOT_FLAG_NATIVE_REFRESH;
        boot->console_model     = d->dmem.console_model;
        boot->fw_version        = d->fw_raw;
        boot->daemon_pid        = (int32_t)getpid();
        boot->target_pid        = proc->pid;
        boot->eboot_base        = eboot_base;
        boot->eboot_size        = eboot_size;
        boot->dmem_total_bytes  = d->dmem.total_bytes;
        boot->dmem_budget_bytes = d->dmem.safe_budget_bytes;
        {
            const int diet_blocked =
                (diet_skipped_nodiet ||
                 (!d->inject.dmem_diet_hooked && d->mem_diet_patches_applied == 0u &&
                  opti_title_has_early_diet_nodiet(d->data_dir, proc->title_id)))
                    ? 1
                    : 0;
            if ((d->inject.dmem_diet_hooked &&
                 (!hfw_target || d->hfw03_cut_mib != 0u)) ||
                d->mem_diet_patches_applied > 0u) {
                boot->flags |= (uint32_t)OPTI_BOOT_FLAG_MEM_DIET;
            } else if (diet_blocked) {
                boot->flags |= (uint32_t)OPTI_BOOT_FLAG_DIET_BLOCKED_NODIET;
            }
        }
        if (d->cfg.fg_mode != (uint32_t)OPTI_FG_OFF) {
            boot->flags |= (uint32_t)OPTI_BOOT_FLAG_ENABLE_FG;
        }
        if (d->cfg.force_120hz && !defer_120) {
            boot->flags |= (uint32_t)OPTI_BOOT_FLAG_FORCE_120HZ;
        }
#ifdef OPTI_HAVE_EMBEDDED_MODULE
        boot->flags |= (uint32_t)OPTI_BOOT_FLAG_PS5VK_LINK;
#endif
        strncpy(boot->shared_state_path, d->shm_path, sizeof(boot->shared_state_path) - 1u);
        strncpy(boot->title_id, d->lifecycle.attached_title, sizeof(boot->title_id) - 1u);
        strncpy(boot->game_version,
                identity_ver[0] != '\0' ? identity_ver : d->active_profile.min_game_version,
                sizeof(boot->game_version) - 1u);
        strncpy(boot->param_version, identity_ver, sizeof(boot->param_version) - 1u);
        strncpy(boot->data_dir, d->data_dir, sizeof(boot->data_dir) - 1u);
        boot->active_profile = d->active_profile;

        {
            if (d->inject.dmem_diet_hooked) {
                (void)opti_injector_recheck_dmem_diet(&d->inject, proc->pid, eboot_info);
            }
            const int inj_rc = opti_injector_attach(&d->inject, proc->pid, eboot_info,
                                                    d->data_dir, boot, d->shm);
            /* Refresh loader-owned hook map & loaded_gfx_prxs in-place under auto_diag_seq
             * AFTER graphics PRXs have loaded and Tier 2 dlsym+GOT scan finished (never
             * clobbering module DMEM or adapter cascade/DCB probe fields!). */
            memset(&d->auto_diag_scratch, 0, sizeof(d->auto_diag_scratch));
            opti_injector_populate_auto_diag(&d->inject, proc->pid, eboot_info, &d->auto_diag_scratch);
            if (d->shm) {
                uint32_t odd_seq;
                if (opti_seqlock_try_write_begin(&d->shm->auto_diag_seq, 256u, &odd_seq) == 0) {
                    d->shm->auto_diag.hook_count      = d->auto_diag_scratch.hook_count;
                    d->shm->auto_diag.unmatched_count = d->auto_diag_scratch.unmatched_count;
                    memcpy(d->shm->auto_diag.dynsec_hooks, d->auto_diag_scratch.dynsec_hooks,
                           sizeof(d->shm->auto_diag.dynsec_hooks));
                    memcpy(d->shm->auto_diag.unmatched_gfx_nids, d->auto_diag_scratch.unmatched_gfx_nids,
                           sizeof(d->shm->auto_diag.unmatched_gfx_nids));
                    if (d->auto_diag_scratch.loaded_gfx_prxs[0] != '\0') {
                        memcpy(d->shm->auto_diag.loaded_gfx_prxs, d->auto_diag_scratch.loaded_gfx_prxs,
                               sizeof(d->shm->auto_diag.loaded_gfx_prxs));
                    }
                    opti_seqlock_write_end(&d->shm->auto_diag_seq, odd_seq);
                }
            }
            if (inj_rc == 0) {
                if (opti_early_diet_boot_watch_should_arm_after_inject(
                        d->inject.dmem_diet_hooked, hfw_target,
                        d->hfw03_cut_mib, gy12_active)) {
                    d->early_diet_boot_watch = 1u;
                    d->attach_done_ms        = opti_core_now_ms();
                }
                if (d->inject.remote_shm_va != 0u && d->shm) {
                    (void)opti_injector_sync_remote_shm(&d->inject, d->shm, &d->remote_shm_scratch,
                                                        (uint32_t)OPTI_STATE_ACTIVE, d->rest.state,
                                                        now_ms);
                }
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                               "in-process GPU module live in %s (pid %d)",
                               proc->title_id, (int)proc->pid);
            } else {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                               "patches-only fallback for %s pid %d (inject rc=%d: %s)",
                               proc->title_id, (int)proc->pid, inj_rc, d->inject.last_detail);
                /* If loader_thread failed DMEM allocation (stage=0xe1 ENOMEM/EAGAIN),
                 * auto-arm tight_dmem/<TitleID>.flag on any console lacking mem_diet byte patches
                 * so the next launch frees 768 MiB via early DMEM diet! */
                if (inj_rc == -14 &&
                    strstr(d->inject.last_detail, "stage=0xe1") != NULL &&
                    d->mem_diet_patches_applied == 0u &&
                    !d->tight_dmem_recorded &&
                    opti_tight_dmem_automation_allowed(d->dmem.console_model,
                                                       proc->title_id,
                                                       identity_ver)) {
                    d->tight_dmem_recorded = 1u;
                    (void)opti_title_mark_tight_dmem(d->data_dir, proc->title_id, 0u,
                                                     opti_rest_allow_disk_io(&d->rest));
                }
                /* HFW03 boot-crash rollback uses its own marker (192 -> 0 MiB);
                 * other titles keep the generic .nodiet rollback below. */
                if (hfw_target && d->hfw03_cut_mib != 0u &&
                    d->inject.dmem_diet_hooked && !d->inject.injected &&
                    d->inject.loader_spawned == 0u) {
                    const OptiProcRunState post_st = opti_proc_query_state(proc->pid);
                    if (post_st == OPTI_PROC_GONE || post_st == OPTI_PROC_EXITING) {
                        const int next_cut = opti_hfw03_step_down(
                            d->data_dir, d->hfw03_cut_mib,
                            opti_rest_allow_disk_io(&d->rest));
                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "hfw03",
                                       "boot crash with cut=%u MiB; next launch cut=%d MiB",
                                       (unsigned)d->hfw03_cut_mib, next_cut);
                        if (next_cut >= 0) {
                            opti_loader_notify(
                                "Prism5 disabled early diet for %s after boot crash; relaunch game",
                                proc->title_id);
                            diet_crash_notified = 1;
                        }
                    } else {
                        d->early_diet_boot_watch = 1u;
                        d->attach_done_ms        = opti_core_now_ms();
                    }
                } else if (((d->inject.dmem_diet_hooked && !hfw_target) || gy12_active) &&
                           !d->inject.injected && d->inject.loader_spawned == 0u) {
                    const OptiProcRunState post_st = opti_proc_query_state(proc->pid);
                    if (post_st == OPTI_PROC_GONE || post_st == OPTI_PROC_EXITING) {
                        const int crash_rc = opti_title_handle_early_diet_crash(
                            d->data_dir, proc->title_id,
                            d->inject.dmem_diet_cut_bytes,
                            opti_rest_allow_disk_io(&d->rest));
                        if (crash_rc == 1) {
                            opti_loader_notify(
                                "Prism5 lowered early diet to 768 MiB for %s after boot crash; relaunch game",
                                proc->title_id);
                            diet_crash_notified = 1;
                        } else if (crash_rc == 0) {
                            opti_loader_notify(
                                "Prism5 disabled early diet for %s after boot crash; relaunch game",
                                proc->title_id);
                            diet_crash_notified = 1;
                        }
                    } else {
                        d->early_diet_boot_watch = 1u;
                        d->attach_done_ms        = opti_core_now_ms();
                    }
                }
            }
        }
        opti_lifecycle_mark_active(&d->lifecycle);
        if (d->inject.injected) {
            opti_loader_notify("Prism5 GPU module active on %s (%s)",
                               proc->title_id,
                               opti_upscaler_name(d->cfg.upscaler));
        } else if (!diet_crash_notified) {
            opti_loader_notify("Prism5 patches active on %s (inject rc=%d)",
                               proc->title_id,
                               (int)d->inject.last_error);
        }
    }
#else
    if (opti_adapter_install_active(&d->adapter_ctx) == 0) {
        opti_lifecycle_mark_active(&d->lifecycle);
        if (d->cfg.drs_override_enabled) {
            (void)opti_adapter_apply_drs(&d->adapter_ctx,
                                         d->cfg.drs_min_pct,
                                         d->cfg.drs_max_pct,
                                         d->cfg.render_scale_pct);
        }
        opti_loader_notify("Prism5 attached to %s (%s)",
                           proc->title_id,
                           opti_upscaler_name(d->cfg.upscaler));
    } else {
        opti_lifecycle_mark_error(&d->lifecycle, "adapter_install_failed");
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                       "no active adapter installed for %s; falling back to passthrough",
                       proc->title_id);
    }
#endif
}

static void process_ipc_commands(OptiDaemon *d) {
    uint32_t cmds;
    if (d->inject.injected) {
        /* Leave in-process commands (RESET_HISTORY / TRIGGER_PROBE) for the injected module */
        const uint32_t daemon_mask = (uint32_t)(OPTI_CMD_SHUTDOWN_DAEMON |
                                                OPTI_CMD_RELOAD_CONFIG |
                                                OPTI_CMD_RELOAD_PROFILES);
        cmds = __atomic_fetch_and(&d->shm->pending_cmds, ~daemon_mask, __ATOMIC_ACQ_REL) &
               daemon_mask;
    } else {
        cmds = opti_ipc_take_cmds(d->shm);
    }
    if (cmds == 0u) {
        return;
    }
    if ((cmds & (uint32_t)OPTI_CMD_SHUTDOWN_DAEMON) != 0u) {
        __atomic_store_n(&d->stop_requested, 1, __ATOMIC_RELEASE);
    }
    if ((cmds & (uint32_t)OPTI_CMD_RELOAD_CONFIG) != 0u) {
        OptiConfig updated;
        if (opti_ipc_read_config(d->shm, &updated) == 0) {
            d->cfg = updated;
            opti_core_log_set_level(d->cfg.log_level);
            if (d->lifecycle.state == (uint32_t)OPTI_STATE_ACTIVE && d->cfg.drs_override_enabled) {
                (void)opti_adapter_apply_drs(&d->adapter_ctx,
                                             d->cfg.drs_min_pct,
                                             d->cfg.drs_max_pct,
                                             d->cfg.render_scale_pct);
            }
        } else {
            /* The seqlock was busy. Do not lose the save that releases deferred startup. */
            opti_ipc_post_cmd(d->shm, OPTI_CMD_RELOAD_CONFIG);
        }
    }
    if ((cmds & (uint32_t)OPTI_CMD_RESET_HISTORY) != 0u) {
        opti_gpu_pipeline_request_reset(&d->gpu);
    }
    if ((cmds & (uint32_t)OPTI_CMD_RELOAD_PROFILES) != 0u &&
        d->lifecycle.attached_title[0] != '\0') {
        (void)opti_profile_resolve_for_title(d->lifecycle.attached_title,
                                             d->profiles_dir,
                                             &d->active_profile);
    }
    if ((cmds & (uint32_t)OPTI_CMD_TRIGGER_PROBE) != 0u) {
        OptiProbeResult pr;
        memset(&pr, 0, sizeof(pr));
        (void)opti_adapter_trigger_probe(&d->adapter_ctx);
        if (opti_adapter_get_probe_result(&d->adapter_ctx, &pr) == 0) {
            (void)opti_ipc_try_write_probe(d->shm, &pr, 256u);
        }
    }
}

int main(int argc, char **argv) {
    static OptiDaemon  daemon;
    OptiLifecycleHooks lc_hooks;
    OptiWebUiCallbacks ui_cbs;
    char               log_path[640];
    int                run_once = 0;
    int32_t            waiting_pid = 0;
    OptiCoexistGuard   coexist;
    int                i;

    memset(&coexist, 0, sizeof(coexist));

    memset(&daemon, 0, sizeof(daemon));
    g_daemon = &daemon;

    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, handle_signal);
    signal(SIGINT, handle_signal);

    strncpy(daemon.data_dir,     OPTI_DEFAULT_DATA_DIR,     sizeof(daemon.data_dir) - 1u);
    strncpy(daemon.config_path,  OPTI_DEFAULT_CONFIG_PATH,  sizeof(daemon.config_path) - 1u);
    strncpy(daemon.profiles_dir, OPTI_DEFAULT_PROFILES_DIR, sizeof(daemon.profiles_dir) - 1u);
    strncpy(daemon.logs_dir,     OPTI_DEFAULT_LOGS_DIR,     sizeof(daemon.logs_dir) - 1u);
    snprintf(daemon.shm_path,    sizeof(daemon.shm_path),   "%s/ipc.shm", daemon.data_dir);

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--once") == 0) {
            run_once = 1;
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            strncpy(daemon.config_path, argv[++i], sizeof(daemon.config_path) - 1u);
        } else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            strncpy(daemon.data_dir, argv[++i], sizeof(daemon.data_dir) - 1u);
            snprintf(daemon.config_path,  sizeof(daemon.config_path),  "%s/config.ini", daemon.data_dir);
            snprintf(daemon.profiles_dir, sizeof(daemon.profiles_dir), "%s/profiles",   daemon.data_dir);
            snprintf(daemon.logs_dir,     sizeof(daemon.logs_dir),     "%s/logs",       daemon.data_dir);
            snprintf(daemon.shm_path,     sizeof(daemon.shm_path),     "%s/ipc.shm",    daemon.data_dir);
        }
    }

    opti_loader_raise_privileges();
    opti_loader_set_process_name("Prism5");

    (void)opti_core_mkdir_p(daemon.data_dir);
    (void)opti_core_mkdir_p(daemon.profiles_dir);
    (void)opti_core_mkdir_p(daemon.logs_dir);

    opti_config_init_defaults(&daemon.cfg);
    (void)opti_config_load_file(daemon.config_path, &daemon.cfg);
    opti_config_clamp(&daemon.cfg);
    daemon.global_cfg = daemon.cfg;

    /* Run single-instance reload handoff BEFORE opening/initializing ipc.shm so we never wipe
     * a live daemon's or live in-process module's shared state mid-handoff. Stamp reload_handoff_pid
     * into any existing valid SHM first so the old daemon exits even if prism5.pid is unwritable. */
    if (!run_once) {
        OptiSharedState *prev_shm = opti_core_ipc_open_shared(daemon.shm_path, 0);
        int32_t prior = 0;
        int64_t prior_start = -1;
        if (prev_shm) {
            prior = (int32_t)__atomic_load_n(&prev_shm->reload_handoff_pid, __ATOMIC_ACQUIRE);
            if (prior > 0 && prior != (int32_t)getpid()) prior_start = opti_handoff_proc_start_us(prior);
            __atomic_store_n(&prev_shm->reload_handoff_pid, (uint32_t)getpid(), __ATOMIC_RELEASE);
            opti_core_ipc_close_shared(prev_shm);
        }
        if (opti_handoff_claim(&daemon.handoff, daemon.data_dir, daemon.cfg.http_port) != 0) {
            daemon.handoff.pid_path[0] = '\0';
        }
        /* A missing PID file must not skip the previous owner's drain. */
        if (prior_start > 0) {
            for (int attempt = 0; attempt < 30; ++attempt) {
                if (opti_handoff_proc_start_us(prior) != prior_start) break;
                daemon_sleep_ms(100u);
            }
            if (opti_handoff_proc_start_us(prior) == prior_start) {
                opti_handoff_release(&daemon.handoff);
                return 1;
            }
        }
    }

    {
        int preserved_live_shm = 0;
        daemon.shm = run_once ? opti_core_ipc_create() : opti_core_ipc_open_shared(daemon.shm_path, 0);
        if (daemon.shm) {
            const uint64_t hb0 = __atomic_load_n(&daemon.shm->game_heartbeat_ms, __ATOMIC_ACQUIRE);
            if (hb0 != 0u) {
                daemon_sleep_ms(120u);
                if (__atomic_load_n(&daemon.shm->game_heartbeat_ms, __ATOMIC_ACQUIRE) > hb0) {
                    preserved_live_shm = 1;
                }
            }
            if (!preserved_live_shm) {
                opti_ipc_init(daemon.shm);
            }
        } else if (!run_once) {
            daemon.shm = opti_core_ipc_open_shared(daemon.shm_path, 1);
        }
        if (!daemon.shm) {
            /* No shared state means the normal shutdown path will never run. */
            if (!run_once) opti_handoff_release(&daemon.handoff);
            return 1;
        }
        daemon.check_preserved_shm = preserved_live_shm;
        if (preserved_live_shm) {
            OptiRuntimeTelemetry live;
            if (opti_ipc_read_telemetry(daemon.shm, &live) == 0) {
                memcpy(daemon.config_title, live.active_title_id, sizeof(daemon.config_title));
                daemon.config_title[sizeof(daemon.config_title) - 1u] = 0;
            }
        }
        if (!run_once) {
            __atomic_store_n(&daemon.shm->reload_handoff_pid, (uint32_t)getpid(), __ATOMIC_RELEASE);
        }
        __atomic_fetch_and(&daemon.shm->pending_cmds,
                           ~(uint32_t)OPTI_CMD_SHUTDOWN_DAEMON,
                           __ATOMIC_ACQ_REL);
        if (!preserved_live_shm) {
            opti_ipc_write_config(daemon.shm, &daemon.cfg);
        }
    }

    snprintf(log_path, sizeof(log_path), "%s/prism5.log", daemon.logs_dir);
    opti_core_log_init(daemon.shm, run_once ? NULL : log_path, daemon.cfg.log_level);

    daemon.start_ms = opti_core_now_ms();
    daemon.fw_raw   = opti_fw_get_raw_version();
    opti_fw_format_version(daemon.fw_raw, daemon.fw_str, sizeof(daemon.fw_str));

    opti_dmem_probe(&daemon.cfg, 0, &daemon.dmem);
    opti_rest_init(&daemon.rest, NULL);

    opti_backend_register_builtins();
    opti_fg_backend_register_builtins();
    opti_adapter_register_builtins();

    memset(&lc_hooks, 0, sizeof(lc_hooks));
    lc_hooks.on_pause_gpu          = lc_on_pause_gpu;
    lc_hooks.on_resume_gpu         = lc_on_resume_gpu;
    lc_hooks.on_drain_and_teardown = lc_on_drain_and_teardown;
    lc_hooks.on_state_change       = lc_on_state_change;
    lc_hooks.user                  = &daemon;
    opti_lifecycle_init(&daemon.lifecycle, &lc_hooks);

    opti_gpu_pipeline_init(&daemon.gpu, daemon.dmem.console_model);

    memset(&ui_cbs, 0, sizeof(ui_cbs));
    ui_cbs.begin_config_edit = webui_begin_config_edit;
    ui_cbs.end_config_edit = webui_end_config_edit;
    ui_cbs.on_config_saved       = webui_on_config_saved;
    ui_cbs.on_shutdown_requested = webui_on_shutdown_requested;
    ui_cbs.list_builtin_profiles = webui_list_builtin_profiles;
    ui_cbs.on_profiles_changed   = webui_on_profiles_changed;
    ui_cbs.on_log_line           = webui_on_log_line;
    ui_cbs.user_data             = &daemon;
    opti_webui_set_callbacks(&ui_cbs);

    uint64_t webui_retry_ms         = 0u;
    uint64_t webui_retry_backoff_ms = 1000u;
    int      webui_last_err         = 0;

    if (!run_once) {
        const char *bind_str = daemon.cfg.http_lan_enabled ? "0.0.0.0" : "127.0.0.1";
        int         werr     = 0;
        if (opti_webui_start_ex(daemon.shm, daemon.cfg.http_port,
                                (int)daemon.cfg.http_lan_enabled, 1, &werr) == 0) {
            const uint16_t bound_port = opti_webui_active_port();
            const char    *diet_label =
                (daemon.cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_ON)
                    ? "ON"
                    : ((daemon.cfg.mem_diet_mode == (uint32_t)OPTI_MEM_DIET_OFF)
                           ? "OFF"
                           : (daemon.dmem.diet_active ? "AUTO(Base)" : "AUTO"));
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "daemon",
                           "Prism5 %s ready | %s | FW %s | Web UI %s:%u | -1GB diet=%s",
                           OPTI_VERSION_STR,
                           opti_console_model_name(daemon.dmem.console_model),
                           daemon.fw_str,
                           bind_str,
                           (unsigned)bound_port,
                           diet_label);
            opti_loader_notify("Prism5 %s ready (Web UI port %u)",
                               OPTI_VERSION_STR,
                               (unsigned)bound_port);
        } else {
            webui_last_err = werr;
            webui_retry_ms = opti_core_now_ms() + webui_retry_backoff_ms;
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "daemon",
                           "Prism5 %s headless | Web UI failed to bind %s:%u (errno=%d); will retry",
                           OPTI_VERSION_STR,
                           bind_str,
                           (unsigned)daemon.cfg.http_port,
                           werr);
        }
    }

    /* Main resident daemon loop */
    while (!__atomic_load_n(&daemon.stop_requested, __ATOMIC_ACQUIRE)) {
        const uint64_t   now_ms = opti_core_now_ms();
        OptiProcRunState pstate = OPTI_PROC_GONE;
        int              waiting_for_effect = 0;
        uint32_t         rstate;

        if (daemon.config_pending) {
            pthread_mutex_lock(&g_config_mu);
            daemon.config_pending = opti_ipc_try_write_config(daemon.shm, &daemon.cfg, 256u) != 0;
            pthread_mutex_unlock(&g_config_mu);
        }
        process_ipc_commands(&daemon);

        const uint32_t owner = __atomic_load_n(&daemon.shm->reload_handoff_pid, __ATOMIC_ACQUIRE);
        if (!run_once && (opti_webui_is_shutdown_requested() ||
                          opti_handoff_was_superseded(&daemon.handoff) ||
                          (owner != 0u && owner != (uint32_t)getpid()))) {
            break;
        }

        if (!run_once && !opti_webui_is_running() && !opti_rest_is_paused(&daemon.rest) &&
            now_ms >= webui_retry_ms) {
            const char *bind_str = daemon.cfg.http_lan_enabled ? "0.0.0.0" : "127.0.0.1";
            int         werr     = 0;
            /* Never attempt /api/shutdown handoff during background retries so a live daemon is never hijacked. */
            if (opti_webui_start_ex(daemon.shm, daemon.cfg.http_port,
                                    (int)daemon.cfg.http_lan_enabled, 0, &werr) == 0) {
                const uint16_t bound_port = opti_webui_active_port();
                webui_retry_backoff_ms    = 1000u;
                webui_retry_ms            = 0u;
                webui_last_err            = 0;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "daemon",
                               "Web UI bound after retry on %s:%u",
                               bind_str, (unsigned)bound_port);
                opti_loader_notify("Prism5 Web UI ready (port %u)", (unsigned)bound_port);
            } else {
                if (werr != webui_last_err) {
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "daemon",
                                   "Web UI retry failed on %s:%u (errno=%d); backing off",
                                   bind_str, (unsigned)daemon.cfg.http_port, werr);
                    webui_last_err = werr;
                }
                webui_retry_ms = now_ms + webui_retry_backoff_ms;
                if (webui_retry_backoff_ms < 5000u) {
                    webui_retry_backoff_ms *= 2u;
                    if (webui_retry_backoff_ms > 5000u) {
                        webui_retry_backoff_ms = 5000u;
                    }
                }
            }
        }

        if (daemon.lifecycle.attached_pid > 0) {
            pstate = opti_proc_query_state(daemon.lifecycle.attached_pid);
        }

        rstate = opti_rest_poll(&daemon.rest,
                                (pstate == OPTI_PROC_SUSPENDED) ? 1 : 0,
                                now_ms,
                                (int)daemon.cfg.rest_mode_auto_pause);
        if (daemon.lifecycle.attached_pid > 0 &&
            rstate == (uint32_t)OPTI_POWER_SUSPENDING) {
            daemon.early_diet_saw_rest_suspend = 1u;
        }

        opti_core_log_set_disk_enabled(opti_rest_allow_disk_io(&daemon.rest));

        if (daemon.lifecycle.state == OPTI_STATE_ACTIVE &&
            opti_early_diet_boot_watch_should_clear(daemon.early_diet_boot_watch,
                                                    daemon.inject.injected,
                                                    daemon.inject.loader_spawned,
                                                    pstate,
                                                    daemon.attach_done_ms, now_ms)) {
            daemon.early_diet_boot_watch = 0u;
            opti_core_logf(OPTI_LOG_INFO, "loader", "%s still running beyond boot watch, preserving diet policy",
                           daemon.lifecycle.attached_title);
        }
        (void)opti_lifecycle_tick(&daemon.lifecycle, pstate, rstate, now_ms);

        recover_retired_writer(&daemon);
        if (daemon.gpu_retiring && daemon.lifecycle.state == OPTI_STATE_IDLE &&
            !opti_rest_is_paused(&daemon.rest) && opti_gpu_pipeline_shutdown_checked(&daemon.gpu)) {
            daemon.gpu_retiring = 0u;
            opti_core_logf(OPTI_LOG_INFO, "lifecycle", "Delayed GPU drain complete");
        }
        /* Watch for any PS5 game when IDLE and settled */
        if (!run_once && !daemon.gpu_retiring && !daemon.retiring_pid && !daemon.config_pending &&
            daemon.lifecycle.state == (uint32_t)OPTI_STATE_IDLE &&
            daemon.cfg.auto_launch &&
            !opti_rest_is_paused(&daemon.rest) &&
            opti_lifecycle_can_rearm(&daemon.lifecycle, now_ms)) {
            OptiWatchedProc found;
            if (opti_proc_find_active_game_ex(daemon.data_dir, &found) > 0) {
                /*
                 * Co-existence guard: if another boot-time tuner (e.g. ViceTuner) is
                 * holding a newly-launched game in SSTOP while walking page tables,
                 * defer attach cleanly until it resumes OPTI_PROC_RUNNING + 250 ms
                 * settle window so kernel_mprotect never races DMAP page-table walks.
                 * Poll non-blockingly from the daemon loop so Web UI, config saves,
                 * telemetry and rest-mode monitoring stay responsive while waiting.
                 */
                int coexist_yield = 0;
                if (found.run_state == OPTI_PROC_SUSPENDED ||
                    found.run_state == OPTI_PROC_RUNNING) {
                    int newly_paused = 0;
                    coexist_yield = opti_coexist_guard_step(&coexist, found.pid,
                                                            found.run_state, now_ms,
                                                            &newly_paused, NULL);
                    if (newly_paused) {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                                       "detected %s (pid %d) paused at boot; yielding to co-existing tool",
                                       found.title_id, (int)found.pid);
                    }
                } else {
                    opti_coexist_guard_reset(&coexist);
                }
                if (coexist_yield) {
                    waiting_for_effect = 1;
                } else if (found.run_state == OPTI_PROC_RUNNING) {
                    /* A save can finish after process_ipc_commands, including while
                     * settling. Read the committed selection before deciding to start. */
                    int defer = 0;
                    if (opti_deferred_start_title(daemon.dmem.console_model, found.title_id)) {
                        OptiConfig saved;
                        if (pthread_mutex_trylock(&g_config_mu) != 0) {
                            daemon_sleep_ms(10u);
                            continue;
                        }
                        const int edited = __atomic_load_n(&daemon.idle_config_edited, __ATOMIC_ACQUIRE);
                        const int busy = edited && opti_ipc_read_config(daemon.shm, &saved) != 0;
                        if (edited && !busy) {
                            daemon.cfg = saved;
                            defer = !saved.auto_launch ||
                                    opti_wait_for_effect(daemon.dmem.console_model, found.title_id, edited, &saved);
                        }
                        pthread_mutex_unlock(&g_config_mu);
                        if (busy) {
                            daemon_sleep_ms(10u);
                            continue;
                        }
                    }
                    if (defer) {
                        waiting_for_effect = 1;
                        if (waiting_pid != found.pid) {
                            waiting_pid = found.pid;
                            opti_core_logf(OPTI_LOG_INFO, "loader",
                                           "%s deferred before attach, enable FG or scaling to start",
                                           found.title_id);
                        }
                    } else {
                        if (waiting_pid == found.pid) {
                            opti_core_logf(OPTI_LOG_INFO, "loader", "%s deferred attach released", found.title_id);
                        }
                        waiting_pid = 0;
                        attach_to_game(&daemon, &found, now_ms);
                    }
                }
            } else {
                opti_coexist_guard_gap(&coexist);
            }
        } else {
            opti_coexist_guard_gap(&coexist);
        }

        /* Tick local GPU worker when running without an injected in-process module */
        if (daemon.lifecycle.state == (uint32_t)OPTI_STATE_ACTIVE &&
            !daemon.inject.injected &&
            !opti_rest_is_paused(&daemon.rest)) {
            opti_dmem_probe(&daemon.cfg,
                            (daemon.cfg.upscaler == (uint32_t)OPTI_UPSCALER_PSSR) ? 1 : 0,
                            &daemon.dmem);
#ifndef __PROSPERO__
            (void)opti_gpu_worker_tick(&daemon.gpu, &daemon.cfg, &daemon.dmem);
#endif
        }

#ifdef __PROSPERO__
        /* Bridge shadow OptiSharedState when module was injected via sandbox kernel-copyin fallback */
        if ((daemon.lifecycle.state == (uint32_t)OPTI_STATE_ACTIVE ||
             daemon.lifecycle.state == (uint32_t)OPTI_STATE_PAUSED_REST) &&
            daemon.inject.injected &&
            daemon.inject.remote_shm_va != 0u &&
            daemon.shm != NULL) {
            (void)opti_injector_sync_remote_shm(&daemon.inject,
                                                daemon.shm,
                                                &daemon.remote_shm_scratch,
                                                daemon.lifecycle.state,
                                                daemon.rest.state,
                                                now_ms);
        }
#endif

        /* Universal tight-DMEM auto-learning & 768->1024 MiB escalation on any console without
         * active mem_diet byte patches: record <data_dir>/tight_dmem/<TitleID>.flag once free < 640 MiB
         * (or mmap fallback after Flex+DMEM exhaustion, or OOM), and keep watching separately for
         * < 160 MiB or active OOM fallback to escalate auto-diet from 768 MiB -> 1024 MiB on next launch! */
        if (daemon.lifecycle.state == (uint32_t)OPTI_STATE_ACTIVE &&
            daemon.inject.injected &&
            daemon.shm != NULL &&
            opti_tight_dmem_automation_allowed(
                daemon.dmem.console_model,
                daemon.lifecycle.attached_title,
                opti_param_identity_version(&daemon.param_identity)) &&
            !opti_gta_1003_generic_diet_blocked(
                daemon.lifecycle.attached_title,
                daemon.gta_version.known ? daemon.gta_version.version : "") &&
            ((daemon.early_diet_boot_watch && !daemon.early_diet_saw_frames) ||
             (daemon.mem_diet_patches_applied == 0u &&
              (!daemon.tight_dmem_recorded ||
               (daemon.dmem_diet_auto_armed && !daemon.tight_dmem_escalated))))) {
            OptiRuntimeTelemetry live_tel;
            memset(&live_tel, 0, sizeof(live_tel));
            if (opti_ipc_read_telemetry(daemon.shm, &live_tel) == 0) {
                if (daemon.early_diet_boot_watch && !daemon.early_diet_saw_frames &&
                    (live_tel.gpu.frames_processed > 0u ||
                     live_tel.fg_flips_presented > 0u ||
                     live_tel.real_dispatches > 0u ||
                     live_tel.gpu.real_fps > 5.0f)) {
                    daemon.early_diet_saw_frames = 1u;
                }
                if (daemon.mem_diet_patches_applied == 0u) {
                    const uint32_t report_mib =
                        live_tel.dmem_free_known ? (uint32_t)(live_tel.dmem_free_bytes >> 20) : 0u;
                    if (!daemon.tight_dmem_recorded) {
                        const int low_free_known =
                            (live_tel.dmem_free_known != 0u &&
                             live_tel.dmem_free_bytes < (UINT64_C(640) << 20)) ? 1 : 0;
                        /* Flexible Memory (alloc_method == 3) is tried FIRST before Direct Memory,
                         * so it is not a low-DMEM signal; only mmap fallback (alloc_method == 2,
                         * reached after Direct Memory fails) marks tight_dmem when free DMEM is
                         * unknown or < 640 MiB. */
                        const int non_dmem_fallback =
                            (daemon.inject.alloc_method == 2u &&
                             (!live_tel.dmem_free_known ||
                              live_tel.dmem_free_bytes < (UINT64_C(640) << 20))) ? 1 : 0;
                        const int low_dmem_oom =
                            ((live_tel.fg_oom_disabled != 0u ||
                              live_tel.oom_fallback_triggered != 0u) &&
                             (!live_tel.dmem_free_known ||
                              live_tel.dmem_free_bytes < (UINT64_C(640) << 20))) ? 1 : 0;
                        if (low_free_known || non_dmem_fallback || low_dmem_oom) {
                            daemon.tight_dmem_recorded = 1u;
                            (void)opti_title_mark_tight_dmem(daemon.data_dir,
                                                             daemon.lifecycle.attached_title,
                                                             report_mib,
                                                             opti_rest_allow_disk_io(&daemon.rest));
                        }
                    }
                    if (daemon.dmem_diet_auto_armed && !daemon.tight_dmem_escalated) {
                        const int severe_low =
                            (live_tel.dmem_free_known != 0u &&
                             live_tel.dmem_free_bytes < (UINT64_C(160) << 20)) ? 1 : 0;
                        const int active_oom =
                            (live_tel.oom_fallback_triggered != 0u ||
                             live_tel.fg_oom_disabled != 0u) ? 1 : 0;
                        if (severe_low || active_oom) {
                            daemon.tight_dmem_escalated = 1u;
                            (void)opti_title_escalate_tight_dmem(daemon.data_dir,
                                                                 daemon.lifecycle.attached_title,
                                                                 report_mib,
                                                                 opti_rest_allow_disk_io(&daemon.rest));
                        }
                    }
                }
            }
        }

        publish_telemetry(&daemon, now_ms);

        if (run_once) {
            break;
        }
        {
            const int fast_watch = (!waiting_for_effect && !daemon.gpu_retiring &&
                                    daemon.lifecycle.state == (uint32_t)OPTI_STATE_IDLE &&
                                    daemon.cfg.auto_launch &&
                                    !opti_rest_is_paused(&daemon.rest) &&
                                    opti_lifecycle_can_rearm(&daemon.lifecycle, now_ms));
            /* 333 Hz when actively watching for a game launch (no SIGSTOP); 20 Hz otherwise */
            daemon_sleep_ms(fast_watch ? 3u : 50u);
        }
    }

    opti_lifecycle_force_detach(&daemon.lifecycle, 0, opti_core_now_ms());
    opti_webui_stop();
    if (!run_once) {
        opti_handoff_release(&daemon.handoff);
    }
    opti_rest_close(&daemon.rest);
    opti_core_ipc_destroy(daemon.shm);
    g_daemon = NULL;
    return 0;
}
