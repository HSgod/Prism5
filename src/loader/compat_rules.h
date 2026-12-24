/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef OPTI_COMPAT_RULES_H
#define OPTI_COMPAT_RULES_H

#include <stdio.h>
#include <string.h>
#include "opti_config.h"
#include "opti_ipc.h"
#include "opti_profile.h"

/* Standalone presentation policy. No paths, memory addresses or code in a rule. */
enum { OPTI_GUARD_NONE, OPTI_GUARD_NATIVE_PSSR, OPTI_GUARD_HALF_MV, OPTI_GUARD_FG_FIRST, OPTI_GUARD_GTA_X3, OPTI_GUARD_EMPTY_PRESENT, OPTI_GUARD_SCALE_VIEW, OPTI_GUARD_FINAL_DISPLAY };
typedef struct OptiCompatRule {
    char id[40], version[16], model[5];
    unsigned revision;
    uint8_t native60, wait_swap, defer120, prefer60, guard;
} OptiCompatRule;

#include "../../profiles/compat_embedded.h"

static inline int opti_compat_rank(const OptiCompatRule *r, const char *title,
                                  const char *version, uint32_t model, const char *engine) {
    int score;
    if (!strcmp(r->id, title)) score = 12;
    else if (!strncmp(r->id, "engine:", 7) && engine && *engine &&
             strcmp(engine, "Auto") && strcmp(engine, "auto") &&
             !strcmp(r->id + 7, engine)) score = 8;
    else if (!strcmp(r->id, "default")) score = 4;
    else return 0;
    if (strcmp(r->version, "*")) {
        if (!version || !*version || strcmp(r->version, version)) return 0;
        score += 2;
    }
    if (strcmp(r->model, "any")) {
        if (!((model == OPTI_CONSOLE_BASE && !strcmp(r->model, "base")) ||
              (model == OPTI_CONSOLE_PRO && !strcmp(r->model, "pro")))) return 0;
        ++score;
    }
    return score;
}

static inline const OptiCompatRule *opti_compat_pick(const OptiCompatRule *rows, size_t count,
        const char *title, const char *version, uint32_t model, const char *engine) {
    const OptiCompatRule *best = NULL;
    int rank = 0;
    for (size_t i = 0; i < count; ++i) {
        const int score = opti_compat_rank(rows + i, title, version, model, engine);
        if (score > rank) {
            best = rows + i;
            rank = score;
        }
    }
    return best;
}

/* Test INIs use the same fixed field order as the embedded profiles.
 * Reject incomplete, duplicate, unknown and oversized fields as a unit. */
static inline int opti_compat_parse(char *text, const char *title, OptiCompatRule *out) {
    static const char *const keys[] = {
        "[compat]", "id=", "version=", "model=", "revision=", "native60=", "wait_swap=", "defer120=", "prefer60="
    };
    uint8_t guard = OPTI_GUARD_NONE;
    char *v[9];
    for (unsigned i = 0; i < 9; ++i) {
        char *end = strchr(text, '\n');
        size_t n = strlen(keys[i]);
        if (end) {
            if (end > text && end[-1] == '\r') end[-1] = 0;
            *end = 0;
        } else if (i != 8) return 0;
        if (strncmp(text, keys[i], n)) return 0;
        v[i] = text + n;
        if (end) text = end + 1;
        if (i == 8 && end && *text) {
            char *tail = strchr(text, '\n');
            if (tail) {
                if (tail[1]) return 0;
                if (tail > text && tail[-1] == '\r') --tail;
                *tail = 0;
            }
            if (!strcmp(text, "guard=native_pssr")) guard = OPTI_GUARD_NATIVE_PSSR;
            else if (!strcmp(text, "guard=half_mv")) guard = OPTI_GUARD_HALF_MV;
            else if (!strcmp(text, "guard=fg_first")) guard = OPTI_GUARD_FG_FIRST;
            else if (!strcmp(text, "guard=gta_x3")) guard = OPTI_GUARD_GTA_X3;
            else if (!strcmp(text, "guard=empty_present")) guard = OPTI_GUARD_EMPTY_PRESENT;
            else if (!strcmp(text, "guard=scale_view")) guard = OPTI_GUARD_SCALE_VIEW;
            else if (!strcmp(text, "guard=final_display")) guard = OPTI_GUARD_FINAL_DISPLAY;
            else if (strcmp(text, "guard=none")) return 0;
        }
    }
    if (*v[0] || strcmp(v[1], title) || strlen(title) >= sizeof(out->id) ||
        (strcmp(v[3], "any") && strcmp(v[3], "base") && strcmp(v[3], "pro"))) return 0;
    if (strcmp(v[2], "*")) {
        if (strlen(v[2]) != 10) return 0;
        for (int i = 0; i < 10; ++i)
            if ((i == 2 || i == 6) ? v[2][i] != '.' : (v[2][i] < '0' || v[2][i] > '9')) return 0;
    }
    if (!*v[4] || *v[4] == '0' || strlen(v[4]) > 5) return 0;
    unsigned revision = 0;
    for (char *p = v[4]; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        revision = 10u * revision + (unsigned)(*p - '0');
    }
    for (int i = 5; i < 9; ++i)
        if (strcmp(v[i], "0") && strcmp(v[i], "1")) return 0;
    memset(out, 0, sizeof(*out));
    memcpy(out->id, title, strlen(title) + 1);
    memcpy(out->version, v[2], strlen(v[2]) + 1);
    memcpy(out->model, v[3], strlen(v[3]) + 1);
    out->revision = revision;
    out->guard = guard;
    out->native60 = *v[5] == '1';
    out->wait_swap = *v[6] == '1';
    out->defer120 = *v[7] == '1';
    out->prefer60 = *v[8] == '1';
    return 1;
}

/* Return 1 for an external test, -1 for a rejected file, 0 for built-in rules. */
static inline int opti_compat_resolve(const char *dir, const char *title, const char *version,
                                    uint32_t model, const char *engine, OptiCompatRule *out) {
    const OptiCompatRule *r = opti_compat_pick(opti_compat_db,
        sizeof(opti_compat_db) / sizeof(opti_compat_db[0]), title, version, model, engine);
    *out = *r; /* generator requires an unconditional default */
    if (!dir || !*dir || !opti_profile_validate_title_id(title)) return 0;
    char path[640], buf[512];
    int n = snprintf(path, sizeof(path), "%s/compat/%s.ini", dir, title);
    if (n <= 0 || (size_t)n >= sizeof(path)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t len = fread(buf, 1, sizeof(buf), f);
    int ok = feof(f) && !ferror(f);
    if (fclose(f) || !ok || !len || len >= sizeof(buf) || memchr(buf, 0, len)) return -1;
    buf[len] = 0;
    OptiCompatRule test;
    if (!opti_compat_parse(buf, title, &test) ||
        !opti_compat_rank(&test, title, version, model, engine)) return -1;
    *out = test;
    return 1;
}

static inline uint32_t opti_compat_flags(const OptiCompatRule *r) {
    return (r->native60 ? OPTI_BOOT_FLAG_NATIVE60 : 0u) |
           (r->wait_swap ? OPTI_BOOT_FLAG_WAIT_SWAP : 0u) |
           (r->prefer60 ? OPTI_BOOT_FLAG_PREFER60 : 0u) |
           (r->guard == OPTI_GUARD_NATIVE_PSSR ? OPTI_BOOT_FLAG_NATIVE_PSSR : 0u) |
           (r->guard == OPTI_GUARD_HALF_MV ? OPTI_BOOT_FLAG_HALF_MV : 0u) |
           (r->guard == OPTI_GUARD_EMPTY_PRESENT ? OPTI_BOOT_FLAG_EMPTY_PRESENT : 0u) |
           (r->guard == OPTI_GUARD_SCALE_VIEW ? OPTI_BOOT_FLAG_SCALE_VIEW : 0u) |
           (r->guard == OPTI_GUARD_FINAL_DISPLAY ? OPTI_BOOT_FLAG_FINAL_DISPLAY : 0u) |
           (r->guard == OPTI_GUARD_GTA_X3 ? OPTI_BOOT_FLAG_GTA_X3 : 0u) |
           (r->guard == OPTI_GUARD_FG_FIRST ? OPTI_BOOT_FLAG_FG_FIRST : 0u);
}
#endif
