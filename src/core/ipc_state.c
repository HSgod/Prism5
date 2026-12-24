/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Shared IPC state allocation, monotonic time source, and rotating logger
 * feeding both the lock-free OptiLogRing (for Web UI /api/logs & /api/report)
 * and the on-disk log file (automatically paused during PS5 Rest Mode!).
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "core_internal.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__PROSPERO__) && !defined(OPTI_IN_MODULE)
#include <ps5/klog.h>
#endif

#define OPTI_LOG_MAX_BYTES (2u * 1024u * 1024u) /* Rotate log at 2 MiB */
#define OPTI_MMAP_TRACK_MAX 8u

static OptiSharedState *g_log_shm         = NULL;
static char             g_log_path[512]   = "";
static volatile uint8_t g_log_level       = (uint8_t)OPTI_LOG_INFO;
static volatile int     g_log_disk_active = 1;
static pthread_mutex_t  g_log_disk_mu     = PTHREAD_MUTEX_INITIALIZER;
static void            *g_mmap_shms[OPTI_MMAP_TRACK_MAX];

static void track_mmap_add(void *ptr) {
    size_t i;
    pthread_mutex_lock(&g_log_disk_mu);
    for (i = 0u; i < OPTI_MMAP_TRACK_MAX; ++i) {
        if (!g_mmap_shms[i]) {
            g_mmap_shms[i] = ptr;
            break;
        }
    }
    pthread_mutex_unlock(&g_log_disk_mu);
}

static int track_mmap_take(void *ptr) {
    size_t i;
    int    found = 0;
    pthread_mutex_lock(&g_log_disk_mu);
    for (i = 0u; i < OPTI_MMAP_TRACK_MAX; ++i) {
        if (g_mmap_shms[i] == ptr) {
            g_mmap_shms[i] = NULL;
            found          = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_log_disk_mu);
    return found;
}

OptiSharedState *opti_core_ipc_create(void) {
    OptiSharedState *shm = (OptiSharedState *)calloc(1u, sizeof(OptiSharedState));
    if (shm) {
        opti_ipc_init(shm);
    }
    return shm;
}

OptiSharedState *opti_core_ipc_open_shared(const char *path, int create_and_init) {
    int   fd;
    void *mem;
    int   flags;

    if (!path || !path[0]) {
        return create_and_init ? opti_core_ipc_create() : NULL;
    }

    flags = O_RDWR | (create_and_init ? O_CREAT : 0);
    fd    = open(path, flags, 0666);
    if (fd < 0) {
        return create_and_init ? opti_core_ipc_create() : NULL;
    }

    if (create_and_init) {
        if (ftruncate(fd, (off_t)sizeof(OptiSharedState)) != 0) {
            close(fd);
            return opti_core_ipc_create();
        }
        /* Explicit chmod ignores root daemon umask so non-root PS5 game UID can open O_RDWR */
        (void)chmod(path, 0666);
    } else {
        struct stat st;
        if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(OptiSharedState)) {
            close(fd);
            return NULL;
        }
    }

    mem = mmap(NULL, sizeof(OptiSharedState), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED || !mem) {
        return create_and_init ? opti_core_ipc_create() : NULL;
    }

    if (create_and_init) {
        opti_ipc_init((OptiSharedState *)mem);
    } else if (!opti_ipc_is_valid((const OptiSharedState *)mem)) {
        (void)munmap(mem, sizeof(OptiSharedState));
        return NULL;
    }

    track_mmap_add(mem);
    return (OptiSharedState *)mem;
}

void opti_core_ipc_close_shared(OptiSharedState *shm) {
    if (!shm) {
        return;
    }
    if (g_log_shm == shm) {
        g_log_shm = NULL;
    }
    if (track_mmap_take(shm)) {
        (void)munmap(shm, sizeof(OptiSharedState));
    } else {
        free(shm);
    }
}

void opti_core_ipc_destroy(OptiSharedState *shm) {
    opti_core_ipc_close_shared(shm);
}

uint64_t opti_core_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

/* POSIX rename replaces the destination atomically. Keep the last useful
 * log if the source is missing, empty, or cannot be moved. */
static void rotate_log_locked(void) {
    char prev[544];
    struct stat st;
    int n = snprintf(prev, sizeof(prev), "%s.prev", g_log_path);
    if (n > 0 && (size_t)n < sizeof(prev) &&
        stat(g_log_path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        (void)rename(g_log_path, prev);
    }
}

void opti_core_log_init(OptiSharedState *shm, const char *log_path, uint8_t level) {
    pthread_mutex_lock(&g_log_disk_mu);
    g_log_shm = shm;
    __atomic_store_n(&g_log_level, level, __ATOMIC_RELEASE);
    if (log_path && log_path[0]) {
        memset(g_log_path, 0, sizeof(g_log_path));
        strncpy(g_log_path, log_path, sizeof(g_log_path) - 1u);
        rotate_log_locked();
    } else {
        g_log_path[0] = '\0';
    }
    pthread_mutex_unlock(&g_log_disk_mu);
}

void opti_core_log_set_level(uint8_t level) {
    __atomic_store_n(&g_log_level, level, __ATOMIC_RELEASE);
}

void opti_core_log_set_disk_enabled(int enabled) {
    __atomic_store_n(&g_log_disk_active, enabled ? 1 : 0, __ATOMIC_RELEASE);
}

static const char *level_str(uint8_t level) {
    switch (level) {
        case OPTI_LOG_ERROR: return "ERR";
        case OPTI_LOG_WARN:  return "WRN";
        case OPTI_LOG_INFO:  return "INF";
        default:             return "DBG";
    }
}

void opti_core_logf(uint8_t level, const char *tag, const char *fmt, ...) {
    char    msg[160];
    char    line[OPTI_LOG_LINE_LEN];
    va_list ap;

    if (level > __atomic_load_n(&g_log_level, __ATOMIC_ACQUIRE)) {
        return;
    }
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    snprintf(line, sizeof(line), "[%s][%s] %s",
             level_str(level), tag ? tag : "core", msg);

    if (g_log_shm) {
        opti_ipc_log_push(g_log_shm, line);
    }

#if defined(__PROSPERO__) && !defined(OPTI_IN_MODULE)
    klog_printf("Prism5: %s\n", line);
#endif

    if (__atomic_load_n(&g_log_disk_active, __ATOMIC_ACQUIRE) && g_log_path[0]) {
        pthread_mutex_lock(&g_log_disk_mu);
        FILE *f = fopen(g_log_path, "a");
        if (f) {
            long pos;
            fprintf(f, "%s\n", line);
            pos = ftell(f);
            fclose(f);
            if (pos > (long)OPTI_LOG_MAX_BYTES) {
                rotate_log_locked();
            }
        }
        pthread_mutex_unlock(&g_log_disk_mu);
    }
}
