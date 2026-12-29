/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_GY_SCOPE_H
#define OPTI_GY_SCOPE_H

#include <string.h>
#include "opti_config.h"

/* Exact Ghost of Yotei Base/02.002.000 scope. Never a prefix mask or fallback
 * for another version, title, or console model. */
static inline int opti_gy_exact_scope(const char *title, const char *version, uint32_t model) {
    return title && version && model == (uint32_t)OPTI_CONSOLE_BASE &&
           strcmp(title, "PPSA26344") == 0 && strcmp(version, "02.002.000") == 0;
}

#endif
