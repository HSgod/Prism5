/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-mvfg process watcher & authid elevation)
 * Copyright (C) 2026 Lilpez (LPZ-Framegen game_leaving / game_suspended)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Universal PS5 game process watcher (zero hardcoded TitleIDs).
 * Scans running eboot processes via sysctl(KERN_PROC_PROC) + sceKernelGetAppInfo(),
 * extracts any game TitleID (PPSAxxxxx / CUSAxxxxx, excluding NPXS system apps),
 * and accurately tracks RUNNING / SUSPENDED (SSTOP) / EXITING (P_WEXIT/SZOMB).
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "loader_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __PROSPERO__
#include <sys/syscall.h>
#include <sys/sysctl.h>
#include <sys/user.h>
#include <ps5/kernel.h>

#define OPTI_AUTHID_DEBUGGER UINT64_C(0x4800000000010003)

#ifndef P_WEXIT
#define P_WEXIT 0x02000
#endif
#ifndef SZOMB
#define SZOMB 5
#endif
#ifndef SSTOP
#define SSTOP 4
#endif

typedef struct OptiAppInfo {
    uint32_t app_id;
    uint32_t unknown1[2];
    uint32_t app_type;
    char     title_id[10];
    char     rest[0x200];
} OptiAppInfo;

typedef struct OptiNotifyRequest {
    char useless1[45];
    char message[3075];
} OptiNotifyRequest;

extern int sceKernelGetAppInfo(pid_t pid, OptiAppInfo *info) __attribute__((weak));
extern int sceKernelSendNotificationRequest(int, OptiNotifyRequest *, size_t, int) __attribute__((weak));
#endif

void opti_loader_raise_privileges(void) {
#ifdef __PROSPERO__
    static const uint8_t k_caps[16] = {
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu
    };
    const pid_t self = getpid();
    if (kernel_get_ucred_authid(self) != OPTI_AUTHID_DEBUGGER) {
        (void)kernel_set_ucred_authid(self, OPTI_AUTHID_DEBUGGER);
        (void)kernel_set_ucred_caps(self, k_caps);
    }
#endif
}

void opti_loader_set_process_name(const char *name) {
#if defined(__PROSPERO__) && defined(SYS_thr_set_name)
    if (name && name[0]) {
        (void)syscall(SYS_thr_set_name, -1, name);
    }
#else
    (void)name;
#endif
}

void opti_loader_notify(const char *fmt, ...) {
    char    msg[512];
    va_list ap;

    if (!fmt) {
        return;
    }
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

#ifdef __PROSPERO__
    if (sceKernelSendNotificationRequest) {
        OptiNotifyRequest req;
        memset(&req, 0, sizeof(req));
        snprintf(req.message, sizeof(req.message), "%s", msg);
        (void)sceKernelSendNotificationRequest(0, &req, sizeof(req), 0);
    }
#else
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "notify", "%s", msg);
#endif
}

/* Matches standard PlayStation game TitleIDs (PPSAxxxxx / CUSAxxxxx), skipping system & homebrew apps */
int opti_proc_looks_like_game_title(const char *s) {
    int i;
    if (!s) {
        return 0;
    }
    for (i = 0; i < 4; ++i) {
        if (s[i] < 'A' || s[i] > 'Z') {
            return 0;
        }
    }
    if (memcmp(s, "PPSA", 4u) != 0 && memcmp(s, "CUSA", 4u) != 0) {
        return 0; /* Reject NPXS system apps & non-PlayStation homebrew/media prefixes */
    }
    for (i = 4; i < 9; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return 0;
        }
    }
    return 1;
}

/*
 * Scans the entire sceKernelGetAppInfo() record because the exact TitleID byte
 * offset shifted between PS5 firmware generations (e.g. offset 16 vs 20).
 */
int opti_proc_extract_title_id(const void *app_info_buf,
                               size_t      buf_len,
                               char        out_title[16]) {
    const char *p = (const char *)app_info_buf;
    size_t      o;

    if (!p || buf_len < 9u || !out_title) {
        return -1;
    }
    memset(out_title, 0, 16u);
    for (o = 0u; o + 9u <= buf_len; ++o) {
        if (opti_proc_looks_like_game_title(p + o)) {
            memcpy(out_title, p + o, 9u);
            out_title[9] = '\0';
            return 0;
        }
    }
    return -1;
}

OptiProcRunState opti_proc_query_state(int32_t pid) {
    if (pid <= 0) {
        return OPTI_PROC_GONE;
    }
#ifdef __PROSPERO__
    {
        union {
            struct kinfo_proc ki;
            uint8_t           raw[4096];
        } u;
        size_t sz     = sizeof(u);
        int    mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PID, (int)pid };

        memset(&u, 0, sizeof(u));
        if (sysctl(mib, 4u, &u, &sz, NULL, 0u) != 0) {
            return (errno == ESRCH) ? OPTI_PROC_GONE : OPTI_PROC_RUNNING;
        }
        if (sz < __builtin_offsetof(struct kinfo_proc, ki_stat) + 1u ||
            u.ki.ki_pid != (pid_t)pid) {
            return OPTI_PROC_GONE;
        }
        if ((u.ki.ki_flag & P_WEXIT) != 0 || u.ki.ki_stat == SZOMB) {
            return OPTI_PROC_EXITING;
        }
        if (u.ki.ki_stat == SSTOP ||
            (u.ki.ki_flag & (0x20000 | 0x40000 | 0x80000)) != 0) {
            return OPTI_PROC_SUSPENDED;
        }
        return OPTI_PROC_RUNNING;
    }
#else
    return (pid == (int32_t)getpid()) ? OPTI_PROC_RUNNING : OPTI_PROC_GONE;
#endif
}

int opti_proc_find_active_game_ex(const char *data_dir, OptiWatchedProc *out) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->pid       = -1;
    out->run_state = OPTI_PROC_GONE;

#ifdef __PROSPERO__
    {
        typedef struct OptiMediaPidCache {
            int32_t pid;
            uint8_t is_media;
            uint8_t valid;
            char    title_id[16];
        } OptiMediaPidCache;
        static OptiMediaPidCache s_media_cache[16];
        static uint32_t          s_media_next = 0u;
        int      mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PROC, 0 };
        size_t   len    = 0u;
        uint8_t *buf;
        uint8_t *p;
        int      found  = 0;

        if (!sceKernelGetAppInfo) {
            return 0;
        }
        if (sysctl(mib, 4u, NULL, &len, NULL, 0u) != 0 || len == 0u) {
            return -1;
        }
        len += len / 4u + 4096u;
        buf  = (uint8_t *)malloc(len);
        if (!buf) {
            return -1;
        }
        if (sysctl(mib, 4u, buf, &len, NULL, 0u) != 0) {
            free(buf);
            return -1;
        }

        for (p = buf; p + sizeof(int) <= buf + len;) {
            const struct kinfo_proc *ki = (const struct kinfo_proc *)p;
            if (ki->ki_structsize <= 0) {
                break;
            }
            if (strstr(ki->ki_comm, "eboot") != NULL) {
                OptiAppInfo ai;
                char        tid[16];
                memset(&ai, 0, sizeof(ai));
                if (sceKernelGetAppInfo(ki->ki_pid, &ai) == 0 &&
                    opti_proc_extract_title_id(&ai, sizeof(ai), tid) == 0) {
                    const OptiProcRunState st = opti_proc_query_state((int32_t)ki->ki_pid);
                    if (st != OPTI_PROC_GONE && st != OPTI_PROC_EXITING) {
                        uint8_t  is_media = 0u;
                        int      cached   = 0;
                        uint32_t ci;
                        for (ci = 0u; ci < 16u; ++ci) {
                            if (s_media_cache[ci].valid &&
                                strcmp(s_media_cache[ci].title_id, tid) == 0) {
                                is_media = s_media_cache[ci].is_media;
                                cached   = 1;
                                break;
                            }
                        }
                        if (!cached) {
                            const uint32_t slot       = s_media_next++ & 15u;
                            int            known_game = 0;
                            /* Fast-path: tight_dmem/<TitleID>.flag is ONLY written for games that
                             * already passed media-app filtering; skip slow param.json/sandbox walk
                             * on relaunch so early DMEM diet wins the boot race (SmartTube-safe!). */
                            if (data_dir && data_dir[0] != '\0') {
                                char        flag_path[576];
                                struct stat fst;
                                if (snprintf(flag_path, sizeof(flag_path),
                                             "%.511s/tight_dmem/%.15s.flag",
                                             data_dir, tid) < (int)sizeof(flag_path) &&
                                    stat(flag_path, &fst) == 0) {
                                    known_game = 1;
                                }
                            }
                            is_media = known_game ? 0u : (opti_proc_is_media_app(tid) ? 1u : 0u);
                            s_media_cache[slot].pid      = (int32_t)ki->ki_pid;
                            s_media_cache[slot].is_media = is_media;
                            s_media_cache[slot].valid    = 1u;
                            memcpy(s_media_cache[slot].title_id, tid, sizeof(s_media_cache[slot].title_id));
                            if (is_media) {
                                opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                                               "skipping non-game media app %s (pid %d)",
                                               tid, (int)ki->ki_pid);
                            }
                        }
                        if (is_media) {
                            p += ki->ki_structsize;
                            continue;
                        }
                        /* Always prefer a live RUNNING game over a suspended background app */
                        if (!found || st == OPTI_PROC_RUNNING) {
                            out->pid       = (int32_t)ki->ki_pid;
                            out->run_state = st;
                            memcpy(out->title_id, tid, sizeof(out->title_id));
                            memset(out->comm, 0, sizeof(out->comm));
                            strncpy(out->comm, ki->ki_comm, sizeof(out->comm) - 1u);
                            found = 1;
                            if (st == OPTI_PROC_RUNNING) {
                                break;
                            }
                        }
                    }
                }
            }
            p += ki->ki_structsize;
        }
        free(buf);
        return found;
    }
#else
    (void)data_dir;
    return 0; /* No PS5 game running on host */
#endif
}

int opti_proc_find_active_game(OptiWatchedProc *out) {
    return opti_proc_find_active_game_ex(NULL, out);
}

/* =========================================================================
 * Lightweight PS5 param.json Title & Version Reader (Zero Dependencies)
 * ========================================================================= */
static const char *param_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        p++;
    }
    return p;
}

static const char *param_parse_json_str(const char *p,
                                        const char *end,
                                        char       *out,
                                        size_t      out_cap) {
    size_t w = 0u;
    if (!p || p >= end || *p != '"') {
        return NULL;
    }
    p++;
    while (p < end && *p != '"') {
        unsigned char ch = (unsigned char)*p++;
        if (ch == '\\' && p < end) {
            const char esc = *p++;
            switch (esc) {
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                case 'n':  ch = ' ';  break;
                case 'r':  ch = ' ';  break;
                case 't':  ch = ' ';  break;
                case 'u':
                    /* Decode basic ASCII \u00XX cleanly; replace non-ASCII with space/skip */
                    if (end - p >= 4) {
                        unsigned int code = 0u;
                        int          k;
                        int          ok = 1;
                        for (k = 0; k < 4; ++k) {
                            const char h = p[k];
                            unsigned int d = 0u;
                            if (h >= '0' && h <= '9')      { d = (unsigned int)(h - '0'); }
                            else if (h >= 'a' && h <= 'f') { d = (unsigned int)(10 + h - 'a'); }
                            else if (h >= 'A' && h <= 'F') { d = (unsigned int)(10 + h - 'A'); }
                            else { ok = 0; break; }
                            code = (code << 4) | d;
                        }
                        if (ok) {
                            p += 4;
                            if (code >= 0x20u && code < 0x7Fu) {
                                ch = (unsigned char)code;
                            } else {
                                continue;
                            }
                        }
                    }
                    break;
                default:
                    ch = (unsigned char)esc;
                    break;
            }
        }
        if (out && out_cap > 0u && w + 1u < out_cap && ch >= 0x20u) {
            out[w++] = (char)ch;
        }
    }
    if (out && out_cap > 0u) {
        out[w] = '\0';
    }
    return (p < end && *p == '"') ? (p + 1) : NULL;
}

/* Finds `"key" : "value"` inside [start, end) and copies value into out[out_cap]. */
static int param_find_string_field(const char *start,
                                   const char *end,
                                   const char *key,
                                   char       *out,
                                   size_t      out_cap) {
    const size_t klen = strlen(key);
    const char  *p    = start;
    if (!start || !end || end <= start || !key || !out || out_cap == 0u) {
        return -1;
    }
    while (p < end) {
        if (*p == '"') {
            char        kbuf[64];
            const char *after = param_parse_json_str(p, end, kbuf, sizeof(kbuf));
            if (!after) {
                return -1;
            }
            p = param_skip_ws(after, end);
            if (p < end && *p == ':') {
                p = param_skip_ws(p + 1, end);
                if (strlen(kbuf) == klen && strcmp(kbuf, key) == 0 && p < end && *p == '"') {
                    if (param_parse_json_str(p, end, out, out_cap) != NULL && out[0] != '\0') {
                        return 0;
                    }
                }
            }
            continue;
        }
        p++;
    }
    return -1;
}

/* Locates the `{ ... }` object slice belonging to `"key": { ... }` inside [start, end). */
static int param_find_object_slice(const char  *start,
                                   const char  *end,
                                   const char  *key,
                                   const char **obj_start_out,
                                   const char **obj_end_out) {
    const size_t klen = strlen(key);
    const char  *p    = start;
    if (!start || !end || end <= start || !key || !obj_start_out || !obj_end_out) {
        return -1;
    }
    while (p < end) {
        if (*p == '"') {
            char        kbuf[64];
            const char *after = param_parse_json_str(p, end, kbuf, sizeof(kbuf));
            if (!after) {
                return -1;
            }
            p = param_skip_ws(after, end);
            if (p < end && *p == ':') {
                p = param_skip_ws(p + 1, end);
                if (strlen(kbuf) == klen && strcmp(kbuf, key) == 0 && p < end && *p == '{') {
                    const char *os    = p;
                    int         depth = 0;
                    while (p < end) {
                        if (*p == '"') {
                            const char *s_end = param_parse_json_str(p, end, NULL, 0u);
                            if (!s_end) {
                                return -1;
                            }
                            p = s_end;
                            continue;
                        }
                        if (*p == '{') {
                            depth++;
                        } else if (*p == '}') {
                            depth--;
                            if (depth == 0) {
                                *obj_start_out = os;
                                *obj_end_out   = p + 1;
                                return 0;
                            }
                        }
                        p++;
                    }
                    return -1;
                }
            }
            continue;
        }
        p++;
    }
    return -1;
}

int opti_proc_parse_param_json(const char *json,
                               size_t      json_len,
                               char        out_name[128],
                               char        out_ver[32]) {
    const char *end;
    const char *loc_s = NULL;
    const char *loc_e = NULL;
    char        def_lang[32];
    int         got_name = 0;

    if (out_name) { out_name[0] = '\0'; }
    if (out_ver)  { out_ver[0]  = '\0'; }
    if (!json || json_len < 2u || !out_name) {
        return -1;
    }
    end = json + json_len;

    if (out_ver) {
        if (param_find_string_field(json, end, "contentVersion", out_ver, 32u) != 0) {
            (void)param_find_string_field(json, end, "masterVersion", out_ver, 32u);
        }
    }

    if (param_find_object_slice(json, end, "localizedParameters", &loc_s, &loc_e) == 0) {
        const char *lang_s = NULL;
        const char *lang_e = NULL;
        def_lang[0] = '\0';
        /* Priority 1: explicit en-US for clean ASCII/UTF-8 display, else defaultLanguage, else any */
        if (param_find_object_slice(loc_s + 1, loc_e, "en-US", &lang_s, &lang_e) == 0 &&
            param_find_string_field(lang_s + 1, lang_e, "titleName", out_name, 128u) == 0) {
            got_name = 1;
        }
        if (!got_name &&
            param_find_string_field(loc_s + 1, loc_e, "defaultLanguage", def_lang, sizeof(def_lang)) == 0 &&
            param_find_object_slice(loc_s + 1, loc_e, def_lang, &lang_s, &lang_e) == 0 &&
            param_find_string_field(lang_s + 1, lang_e, "titleName", out_name, 128u) == 0) {
            got_name = 1;
        }
        if (!got_name &&
            param_find_string_field(loc_s + 1, loc_e, "titleName", out_name, 128u) == 0) {
            got_name = 1;
        }
    } else if (param_find_string_field(json, end, "titleName", out_name, 128u) == 0) {
        got_name = 1;
    }

    return got_name ? 0 : -1;
}

/* Finds `"key" : <uint>` inside [start, end) and stores the parsed value in *val_out. */
static int param_find_uint_field(const char *start,
                                 const char *end,
                                 const char *key,
                                 uint64_t   *val_out) {
    const size_t klen = strlen(key);
    const char  *p    = start;
    if (!start || !end || end <= start || !key || !val_out) {
        return -1;
    }
    while (p < end) {
        if (*p == '"') {
            char        kbuf[64];
            const char *after = param_parse_json_str(p, end, kbuf, sizeof(kbuf));
            if (!after) {
                return -1;
            }
            p = param_skip_ws(after, end);
            if (p < end && *p == ':') {
                p = param_skip_ws(p + 1, end);
                if (strlen(kbuf) == klen && strcmp(kbuf, key) == 0 &&
                    p < end && *p >= '0' && *p <= '9') {
                    uint64_t v = 0u;
                    while (p < end && *p >= '0' && *p <= '9') {
                        const uint64_t d = (uint64_t)(*p - '0');
                        if (v > (UINT64_MAX - d) / 10u) {
                            return -1;
                        }
                        v = (v * 10u) + d;
                        p++;
                    }
                    *val_out = v;
                    return 0;
                }
            }
            continue;
        }
        p++;
    }
    return -1;
}

int opti_proc_is_media_app_param_json(const char *json, size_t json_len) {
    uint64_t cat = 0u;
    if (!json || json_len < 2u) {
        return 0;
    }
    if (param_find_uint_field(json, json + json_len, "applicationCategoryType", &cat) == 0) {
        /* PS5 param.json applicationCategoryType:
         *  0          = Game (Games shelf)
         *  0x10000    = Media / Utility application (Media row: YouTube, Netflix, Plex, SmartTube, etc.)
         *  0x1000000  = Mini App
         *  0x2000000  = Big App (non-game) */
        if ((cat & UINT64_C(0x10000)) != 0u ||
            cat == UINT64_C(0x1000000) ||
            cat == UINT64_C(0x2000000)) {
            return 1;
        }
    }
    return 0;
}

static int param_try_open_file_ex(const char *path,
                                  char        out_name[128],
                                  char        out_ver[32],
                                  char        out_path[192],
                                  int        *is_media_out) {
    FILE  *f;
    char  *buf;
    size_t nr = 0u;

    if (!path || !path[0]) {
        return -1;
    }
    f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    buf = (char *)malloc(65536u);
    if (buf) {
        nr      = fread(buf, 1u, 65535u, f);
        buf[nr] = '\0';
    }
    fclose(f);
    if (buf && nr > 2u) {
        const int name_ok = (!out_name || opti_proc_parse_param_json(buf, nr, out_name, out_ver) == 0);
        if (name_ok) {
            if (is_media_out) {
                *is_media_out = opti_proc_is_media_app_param_json(buf, nr);
            }
            if (out_path) {
                snprintf(out_path, 192u, "%.191s", path);
            }
            free(buf);
            return 0;
        }
    }
    free(buf);
    return -1;
}

static int param_try_scan_dir_ex(const char *dir_path,
                                 const char *prefix,
                                 const char *suffix,
                                 char        out_name[128],
                                 char        out_ver[32],
                                 char        out_path[192],
                                 int        *is_media_out) {
    DIR           *d;
    struct dirent *de;
    const size_t   plen    = strlen(prefix);
    uint32_t       checked = 0u;
    char           cand[192];

    if (!dir_path || !prefix || !suffix || plen == 0u) {
        return -1;
    }
    d = opendir(dir_path);
    if (!d) {
        return -1;
    }
    while ((de = readdir(d)) != NULL && checked < 256u) {
        checked++;
        if (de->d_name[0] == '.') {
            continue;
        }
        if (strncmp(de->d_name, prefix, plen) != 0) {
            continue;
        }
        if (snprintf(cand, sizeof(cand), "%.88s/%.60s/%.36s",
                     dir_path, de->d_name, suffix) < (int)sizeof(cand) &&
            param_try_open_file_ex(cand, out_name, out_ver, out_path, is_media_out) == 0) {
            closedir(d);
            return 0;
        }
    }
    closedir(d);
    return -1;
}

static int param_read_in_root_ex(const char *root_prefix,
                                 const char *title_id,
                                 char        out_name[128],
                                 char        out_ver[32],
                                 char        out_path[192],
                                 int        *is_media_out) {
    static const struct {
        const char *pre;
        const char *suf;
    } k_direct[] = {
        { "/system_data/priv/appmeta/", "/param.json" },
        { "/user/appmeta/",             "/param.json" },
        { "/mnt/ext0/user/appmeta/",    "/param.json" },
        { "/mnt/ext1/user/appmeta/",    "/param.json" },
        { "/mnt/sandbox/pfsmnt/",       "-app0-patch0-union/sce_sys/param.json" },
        { "/mnt/sandbox/pfsmnt/",       "-app0-nest/sce_sys/param.json" },
        { "/mnt/sandbox/pfsmnt/",       "-app0/sce_sys/param.json" },
        { "/mnt/sandbox/",              "_000/app0/sce_sys/param.json" },
        { "/system_ex/app/",            "/sce_sys/param.json" },
        { "/user/app/",                 "/sce_sys/param.json" }
    };
    const char *root = root_prefix ? root_prefix : "";
    char        cand[192];
    char        dir_path[128];
    char        pfx[32];
    size_t      i;

    if (out_name)     { out_name[0] = '\0'; }
    if (out_ver)      { out_ver[0]  = '\0'; }
    if (out_path)     { out_path[0] = '\0'; }
    if (is_media_out) { *is_media_out = 0; }
    if (!title_id || !opti_proc_looks_like_game_title(title_id)) {
        return -1;
    }

    for (i = 0u; i < sizeof(k_direct) / sizeof(k_direct[0]); ++i) {
        if (snprintf(cand, sizeof(cand), "%.64s%.32s%.15s%.40s",
                     root, k_direct[i].pre, title_id, k_direct[i].suf) < (int)sizeof(cand) &&
            param_try_open_file_ex(cand, out_name, out_ver, out_path, is_media_out) == 0) {
            return 0;
        }
    }

    /* Bounded dynamic sandbox scans for non-_000 sandbox IDs or versioned pfsmnt mounts */
    if (snprintf(dir_path, sizeof(dir_path), "%.64s/mnt/sandbox", root) < (int)sizeof(dir_path) &&
        snprintf(pfx, sizeof(pfx), "%.15s_", title_id) < (int)sizeof(pfx) &&
        param_try_scan_dir_ex(dir_path, pfx, "app0/sce_sys/param.json",
                              out_name, out_ver, out_path, is_media_out) == 0) {
        return 0;
    }
    if (snprintf(dir_path, sizeof(dir_path), "%.64s/mnt/sandbox/pfsmnt", root) < (int)sizeof(dir_path) &&
        snprintf(pfx, sizeof(pfx), "%.15s-app0", title_id) < (int)sizeof(pfx) &&
        param_try_scan_dir_ex(dir_path, pfx, "sce_sys/param.json",
                              out_name, out_ver, out_path, is_media_out) == 0) {
        return 0;
    }
    return -1;
}

int opti_proc_read_param_json_in_root(const char *root_prefix,
                                      const char *title_id,
                                      char        out_name[128],
                                      char        out_ver[32],
                                      char        out_path[192]) {
    if (!out_name) {
        return -1;
    }
    return param_read_in_root_ex(root_prefix, title_id, out_name, out_ver, out_path, NULL);
}

int opti_proc_is_media_app_in_root(const char *root_prefix, const char *title_id) {
    int is_media = 0;
    if (param_read_in_root_ex(root_prefix, title_id, NULL, NULL, NULL, &is_media) == 0) {
        return is_media;
    }
    return 0;
}

int opti_proc_is_media_app(const char *title_id) {
    return opti_proc_is_media_app_in_root("", title_id);
}

int opti_proc_read_param_json(const char *title_id,
                              char        out_name[128],
                              char        out_ver[32],
                              char        out_path[192]) {
    return opti_proc_read_param_json_in_root("", title_id, out_name, out_ver, out_path);
}

int opti_param_identity_read_cached_in_root(OptiParamIdentityCache *cache,
                                            const char             *root_prefix,
                                            const char             *title_id) {
    char name[128] = {0};
    char ver[32]   = {0};
    char path[192] = {0};
    const int ok = (opti_proc_read_param_json_in_root(root_prefix, title_id,
                                                      name, ver, path) == 0);
    return opti_param_identity_merge(cache, ok, name, ver, path);
}

int opti_param_identity_read_cached(OptiParamIdentityCache *cache,
                                    const char             *title_id) {
    return opti_param_identity_read_cached_in_root(cache, "", title_id);
}
