/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Backend-agnostic registry for Prism5 upscalers (OptiBackend) and
 * built-in open-source Frame Generation backends (OptiFgBackend).
 * Allows pluggable BYO-SPIR-V ML backends (e.g. future XeSS DP4a) to register
 * dynamically without modifying core or loader code.
 */

#include "gpu_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const OptiBackend   *g_backends[OPTI_MAX_BACKENDS];
static size_t               g_backend_count = 0u;

static const OptiFgBackend *g_fg_backends[OPTI_MAX_BACKENDS];
static size_t               g_fg_backend_count = 0u;

int opti_backend_register(const OptiBackend *backend) {
    size_t i;
    if (!backend || !backend->id || !backend->id[0]) {
        return -1;
    }
    for (i = 0u; i < g_backend_count; ++i) {
        if (g_backends[i]->type == backend->type ||
            strcmp(g_backends[i]->id, backend->id) == 0) {
            g_backends[i] = backend;
            return 0;
        }
    }
    if (g_backend_count >= OPTI_MAX_BACKENDS) {
        return -1;
    }
    g_backends[g_backend_count++] = backend;
    return 0;
}

void opti_backend_reset_registry(void) {
    memset(g_backends, 0, sizeof(g_backends));
    g_backend_count = 0u;
}

void opti_backend_register_builtins(void) {
    (void)opti_backend_register(&g_opti_backend_off);
    (void)opti_backend_register(&g_opti_backend_fsr31);
    (void)opti_backend_register(&g_opti_backend_fsr31_sharp);
    (void)opti_backend_register(&g_opti_backend_fsr4_full);
    (void)opti_backend_register(&g_opti_backend_pssr);
    (void)opti_backend_register(&g_opti_backend_custom_ml);
}

const OptiBackend *opti_backend_find(uint32_t type) {
    size_t i;
    for (i = 0u; i < g_backend_count; ++i) {
        if (g_backends[i]->type == type) {
            return g_backends[i];
        }
    }
    return NULL;
}

const OptiBackend *opti_backend_find_by_id(const char *id) {
    size_t i;
    if (!id || !id[0]) {
        return NULL;
    }
    for (i = 0u; i < g_backend_count; ++i) {
        if (strcmp(g_backends[i]->id, id) == 0) {
            return g_backends[i];
        }
    }
    return NULL;
}

size_t opti_backend_count(void) {
    return g_backend_count;
}

const OptiBackend *opti_backend_at(size_t index) {
    if (index >= g_backend_count) {
        return NULL;
    }
    return g_backends[index];
}

int opti_fg_backend_register(const OptiFgBackend *backend) {
    size_t i;
    if (!backend || !backend->id || !backend->id[0]) {
        return -1;
    }
    for (i = 0u; i < g_fg_backend_count; ++i) {
        if (g_fg_backends[i]->mode == backend->mode ||
            strcmp(g_fg_backends[i]->id, backend->id) == 0) {
            g_fg_backends[i] = backend;
            return 0;
        }
    }
    if (g_fg_backend_count >= OPTI_MAX_BACKENDS) {
        return -1;
    }
    g_fg_backends[g_fg_backend_count++] = backend;
    return 0;
}

void opti_fg_backend_reset_registry(void) {
    memset(g_fg_backends, 0, sizeof(g_fg_backends));
    g_fg_backend_count = 0u;
}

void opti_fg_backend_register_builtins(void) {
    (void)opti_fg_backend_register(&g_opti_fg_off);
    (void)opti_fg_backend_register(&g_opti_fg_fsr3);
    (void)opti_fg_backend_register(&g_opti_fg_motion);
    (void)opti_fg_backend_register(&g_opti_fg_lsfg);
}

const OptiFgBackend *opti_fg_backend_find(uint32_t mode) {
    size_t i;
    for (i = 0u; i < g_fg_backend_count; ++i) {
        if (g_fg_backends[i]->mode == mode) {
            return g_fg_backends[i];
        }
    }
    return NULL;
}
