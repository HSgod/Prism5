/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Zero-dependency, single-ELF-embedded POSIX HTTP/1.1 server and browser
 * configurator REST API for Prism5.
 *
 * Clean-room GPL-3.0-or-later implementation with loopback /api/shutdown
 * handoff and PS5 rest-mode listener recovery.
 *
 * THREADING & SAFETY:
 *   - Runs exclusively in one lightweight background poll() thread (zero
 *     per-connection threads, minimal stack/RAM footprint for Base PS5).
 *   - NEVER touches or blocks the game's render thread; all live data flows
 *     through lock-free seqlock/atomic helpers in include/opti_ipc.h.
 *   - Compiles cleanly on both PS5 (__PROSPERO__) and Linux/macOS host builds.
 */

#if !defined(_POSIX_C_SOURCE) && !defined(__PROSPERO__) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "http_server.h"
#include "webui_assets.h"

#if defined(__has_include)
#if __has_include("../../profiles/profiles_embedded.h")
#include "../../profiles/profiles_embedded.h"
#define OPTI_WEBUI_HAVE_EMBEDDED_PROFILES 1
#endif
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define OPTI_CONN_IO_TIMEOUT_SEC   15
#define OPTI_JSON_MAX_BYTES        (2u * 1024u * 1024u)
#define OPTI_MAX_BUILTIN_PROFILES  32u
#define OPTI_MAX_DISK_PROFILES     64u
#define OPTI_MAX_DISK_BACKENDS     32u
#define OPTI_MAX_BACKEND_FILES     32u

#ifdef O_NOFOLLOW
#define OPTI_O_NOFOLLOW O_NOFOLLOW
#else
#define OPTI_O_NOFOLLOW 0
#endif

/* =========================================================================
 * Portable Utility Helpers (Zero Non-Standard Libc Assumptions)
 * ========================================================================= */
static void opti_sleep_ms(int ms) {
    struct timeval tv;
    if (ms <= 0) {
        return;
    }
    tv.tv_sec  = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    (void)select(0, NULL, NULL, NULL, &tv);
}

static uint64_t opti_monotonic_ms(void) {
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return ((uint64_t)ts.tv_sec * 1000u) + ((uint64_t)ts.tv_nsec / 1000000u);
    }
#endif
    return (uint64_t)time(NULL) * 1000u;
}

static int opti_ascii_tolower(int c) {
    if (c >= 'A' && c <= 'Z') {
        return c + ('a' - 'A');
    }
    return c;
}

static int opti_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) {
        return 0;
    }
    while (*a && *b) {
        if (opti_ascii_tolower((unsigned char)*a) != opti_ascii_tolower((unsigned char)*b)) {
            return 0;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static int opti_ascii_icontains(const char *haystack, const char *needle) {
    size_t nlen;
    if (!haystack || !needle || !needle[0]) {
        return 0;
    }
    nlen = strlen(needle);
    for (; *haystack; ++haystack) {
        size_t i = 0u;
        while (i < nlen && haystack[i] &&
               opti_ascii_tolower((unsigned char)haystack[i]) ==
                   opti_ascii_tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) {
            return 1;
        }
    }
    return 0;
}

static int opti_hex_digit(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void opti_copy_str(char *dst, size_t cap, const char *src) {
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
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static int opti_mkdir_p(const char *dir) {
    char   tmp[512];
    size_t len;
    size_t i;
    if (!dir || !dir[0]) {
        return -1;
    }
    len = strlen(dir);
    if (len >= sizeof(tmp)) {
        return -1;
    }
    memcpy(tmp, dir, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (i = 1u; i < len; ++i) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0777) != 0 && errno != EEXIST) {
                return -1;
            }
            if (strcmp(tmp, "/data") != 0) (void)chmod(tmp, 0777);
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0777) != 0 && errno != EEXIST) {
        return -1;
    }
    (void)chmod(tmp, 0777);
    return 0;
}

static int opti_mkdir_p_world(const char *dir) {
    char        tmp[512];
    size_t      len;
    size_t      i;
    struct stat st;
    if (!dir || !dir[0]) {
        return -1;
    }
    len = strlen(dir);
    if (len >= sizeof(tmp)) {
        return -1;
    }
    memcpy(tmp, dir, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (i = 1u; i < len; ++i) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0777) == 0) {
                if (strcmp(tmp, "/data") != 0) (void)chmod(tmp, 0777);
            } else if (errno != EEXIST) {
                return -1;
            }
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0777) == 0) {
        (void)chmod(tmp, 0777);
    } else if (errno != EEXIST) {
        return -1;
    }
    if (lstat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return -1;
    }
    (void)chmod(tmp, 0777);
    return 0;
}

static int opti_mkdir_world_nosymlink(const char *dir) {
    struct stat st;
    if (!dir || !dir[0]) {
        return -1;
    }
    if (lstat(dir, &st) == 0) {
        if (!S_ISDIR(st.st_mode)) {
            errno = ELOOP;
            return -1;
        }
        (void)chmod(dir, 0777);
        return 0;
    }
    if (errno != ENOENT) {
        return -1;
    }
    if (mkdir(dir, 0777) != 0 && errno != EEXIST) {
        return -1;
    }
    if (lstat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        errno = ELOOP;
        return -1;
    }
    (void)chmod(dir, 0777);
    return 0;
}

static int opti_set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) {
        return -1;
    }
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static ssize_t opti_sock_send(int fd, const void *buf, size_t len) {
#ifdef MSG_NOSIGNAL
    return send(fd, buf, len, MSG_NOSIGNAL);
#else
    return send(fd, buf, len, 0);
#endif
}

/* =========================================================================
 * Safe Dynamic String / JSON Builder
 * ========================================================================= */
typedef struct OptiStrBuf {
    char  *data;
    size_t len;
    size_t cap;
    int    err;
} OptiStrBuf;

static void opti_sb_init(OptiStrBuf *sb, size_t initial_cap) {
    sb->data = NULL;
    sb->len  = 0u;
    sb->cap  = 0u;
    sb->err  = 0;
    if (initial_cap < 256u) {
        initial_cap = 256u;
    }
    sb->data = (char *)malloc(initial_cap);
    if (!sb->data) {
        sb->err = 1;
        return;
    }
    sb->cap     = initial_cap;
    sb->data[0] = '\0';
}

static void opti_sb_free(OptiStrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len  = 0u;
    sb->cap  = 0u;
    sb->err  = 0;
}

static int opti_sb_reserve(OptiStrBuf *sb, size_t extra) {
    size_t need;
    size_t ncap;
    char  *nb;
    if (sb->err) {
        return -1;
    }
    if (extra > OPTI_JSON_MAX_BYTES || sb->len > OPTI_JSON_MAX_BYTES - extra) {
        sb->err = 1;
        return -1;
    }
    need = sb->len + extra + 1u;
    if (need <= sb->cap) {
        return 0;
    }
    ncap = sb->cap ? sb->cap : 256u;
    while (ncap < need) {
        if (ncap > OPTI_JSON_MAX_BYTES / 2u) {
            ncap = OPTI_JSON_MAX_BYTES + 1u;
            break;
        }
        ncap *= 2u;
    }
    if (ncap < need) {
        sb->err = 1;
        return -1;
    }
    nb = (char *)realloc(sb->data, ncap);
    if (!nb) {
        sb->err = 1;
        return -1;
    }
    sb->data = nb;
    sb->cap  = ncap;
    return 0;
}

static void opti_sb_append_n(OptiStrBuf *sb, const char *s, size_t n) {
    if (!s || n == 0u || opti_sb_reserve(sb, n) != 0) {
        return;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void opti_sb_append(OptiStrBuf *sb, const char *s) {
    if (s) {
        opti_sb_append_n(sb, s, strlen(s));
    }
}

static void opti_sb_append_char(OptiStrBuf *sb, char c) {
    if (opti_sb_reserve(sb, 1u) != 0) {
        return;
    }
    sb->data[sb->len++] = c;
    sb->data[sb->len]   = '\0';
}

static void opti_sb_appendf(OptiStrBuf *sb, const char *fmt, ...) {
    char    stack_buf[512];
    va_list ap;
    va_list ap2;
    int     n;
    if (sb->err) {
        return;
    }
    va_start(ap, fmt);
    va_copy(ap2, ap);
    n = vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        sb->err = 1;
        return;
    }
    if ((size_t)n < sizeof(stack_buf)) {
        va_end(ap2);
        opti_sb_append_n(sb, stack_buf, (size_t)n);
        return;
    }
    if (opti_sb_reserve(sb, (size_t)n) == 0) {
        vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap2);
        sb->len += (size_t)n;
    }
    va_end(ap2);
}

static void opti_sb_json_str_n(OptiStrBuf *sb, const char *s, size_t n) {
    size_t i;
    opti_sb_append_char(sb, '"');
    for (i = 0u; s && i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  opti_sb_append_n(sb, "\\\"", 2u); break;
            case '\\': opti_sb_append_n(sb, "\\\\", 2u); break;
            case '\b': opti_sb_append_n(sb, "\\b", 2u);  break;
            case '\f': opti_sb_append_n(sb, "\\f", 2u);  break;
            case '\n': opti_sb_append_n(sb, "\\n", 2u);  break;
            case '\r': opti_sb_append_n(sb, "\\r", 2u);  break;
            case '\t': opti_sb_append_n(sb, "\\t", 2u);  break;
            default:
                if (c < 0x20u) {
                    opti_sb_appendf(sb, "\\u%04x", (unsigned int)c);
                } else {
                    opti_sb_append_char(sb, (char)c);
                }
                break;
        }
    }
    opti_sb_append_char(sb, '"');
}

static void opti_sb_json_str(OptiStrBuf *sb, const char *s) {
    opti_sb_json_str_n(sb, s ? s : "", s ? strlen(s) : 0u);
}

static void opti_sb_json_cstr_bounded(OptiStrBuf *sb, const char *s, size_t max_len) {
    size_t n = 0u;
    if (s) {
        while (n < max_len && s[n] != '\0') {
            ++n;
        }
    }
    opti_sb_json_str_n(sb, s ? s : "", n);
}

static void opti_sb_json_float(OptiStrBuf *sb, double v, int precision) {
    if (!isfinite(v)) {
        v = 0.0;
    }
    opti_sb_appendf(sb, "%.*f", precision, v);
}

static void opti_sb_json_bool(OptiStrBuf *sb, int v) {
    opti_sb_append(sb, v ? "true" : "false");
}

static int opti_sb_copy_out(const OptiStrBuf *sb, char *out, size_t out_cap) {
    if (sb->err || !sb->data || !out || out_cap == 0u) {
        return -1;
    }
    if (sb->len >= out_cap) {
        return -1;
    }
    memcpy(out, sb->data, sb->len + 1u);
    return (int)sb->len;
}

/* =========================================================================
 * Strict TitleID / Profile Sanitization (Path Traversal Protection)
 * ========================================================================= */
int opti_webui_validate_title_id(const char *title_id) {
    size_t len;
    size_t i;
    if (!title_id || !title_id[0]) {
        return 0;
    }
    len = strlen(title_id);
    if (len == 0u || len > 32u) {
        return 0;
    }
    /* First char must be alphanumeric (blocks '.', '..', '-', '/', '\', '%') */
    if (!isalnum((unsigned char)title_id[0])) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)title_id[i];
        if (!(isalnum(c) || c == '_' || c == '-')) {
            return 0;
        }
    }
    return 1;
}

int opti_webui_safe_profile_path(const char *profiles_dir,
                                 const char *title_id,
                                 char       *out_path,
                                 size_t      out_cap) {
    size_t dlen;
    int    n;
    if (!profiles_dir || !profiles_dir[0] || !out_path || out_cap == 0u) {
        return -1;
    }
    if (!opti_webui_validate_title_id(title_id)) {
        return -1;
    }
    dlen = strlen(profiles_dir);
    while (dlen > 1u && profiles_dir[dlen - 1u] == '/') {
        --dlen;
    }
    n = snprintf(out_path, out_cap, "%.*s/%s.ini", (int)dlen, profiles_dir, title_id);
    if (n < 0 || (size_t)n >= out_cap) {
        out_path[0] = '\0';
        return -1;
    }
    return 0;
}

int opti_webui_validate_ini_content(const char *content,
                                    size_t      len,
                                    char       *err_buf,
                                    size_t      err_cap) {
    size_t i;
    int    has_non_ws = 0;
    if (!content || len == 0u) {
        opti_copy_str(err_buf, err_cap, "profile content is empty");
        return -1;
    }
    if (len > OPTI_WEBUI_MAX_PROFILE_BYTES) {
        opti_copy_str(err_buf, err_cap, "profile content exceeds 32 KiB limit");
        return -1;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)content[i];
        if (c == 0u) {
            opti_copy_str(err_buf, err_cap, "profile content contains NUL byte");
            return -1;
        }
        if ((c < 0x20u && c != '\n' && c != '\r' && c != '\t') || c == 0x7Fu) {
            opti_copy_str(err_buf, err_cap, "profile content contains disallowed control characters");
            return -1;
        }
        if (c > 0x20u) {
            has_non_ws = 1;
        }
    }
    if (!has_non_ws) {
        opti_copy_str(err_buf, err_cap, "profile content is whitespace only");
        return -1;
    }
    return 0;
}

static int opti_is_ascii_alnum(unsigned char c) {
    return (c >= '0' && c <= '9') ||
           (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z');
}

int opti_webui_validate_backend_id(const char *pack_id) {
    size_t i;
    size_t len;
    if (!pack_id || !pack_id[0]) {
        return 0;
    }
    len = strlen(pack_id);
    if (len < 1u || len > 48u) {
        return 0;
    }
    if (!opti_is_ascii_alnum((unsigned char)pack_id[0])) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)pack_id[i];
        if (!(opti_is_ascii_alnum(c) || c == '_' || c == '-')) {
            return 0;
        }
    }
    return 1;
}

#define OPTI_D4RK_OFFSETS_BYTES       4768u /* 16 B header + 11 * 108 * 4 B layer offsets */
#define OPTI_D4RK_LUT_1TBL_BYTES      32768u
#define OPTI_D4RK_LUT_16TBL_BYTES     524288u
#define OPTI_D4RK_LAYER_COUNT         11u

#define OPTI_FSR4I8_PACK_BYTES        131936u
#define OPTI_FSR4I8_HDR_BYTES         64u
#define OPTI_FSR4I8_PASS_COUNT        14u
#define OPTI_FSR4I8_PASS_ENTRY_BYTES  128u
#define OPTI_FSR4I8_PASS_TABLE_OFF    64u
#define OPTI_FSR4I8_PASS_TABLE_BYTES  1792u
#define OPTI_FSR4I8_P0_FP16_OFF       1856u
#define OPTI_FSR4I8_P0_FP16_BYTES     1024u
#define OPTI_FSR4I8_I8_WEIGHTS_OFF    2880u
#define OPTI_FSR4I8_I8_WEIGHTS_BYTES  122880u
#define OPTI_FSR4I8_BIASES_OFF        125760u
#define OPTI_FSR4I8_BIASES_BYTES      6176u

int opti_webui_validate_backend_filename(const char *filename, size_t *max_bytes_out) {
    size_t i;
    size_t len;
    if (!filename || !filename[0]) {
        return 0;
    }
    if (strcmp(filename, "manifest.ini") == 0) {
        if (max_bytes_out) {
            *max_bytes_out = OPTI_BACKEND_MAX_MANIFEST_BYTES;
        }
        return 1;
    }
    if (strcmp(filename, "weights.bin") == 0) {
        if (max_bytes_out) {
            *max_bytes_out = OPTI_BACKEND_MAX_WEIGHTS_BYTES;
        }
        return 1;
    }
    if (strcmp(filename, "offsets.bin") == 0) {
        if (max_bytes_out) {
            *max_bytes_out = OPTI_BACKEND_MAX_OFFSETS_BYTES;
        }
        return 1;
    }
    if (strcmp(filename, "lut.bin") == 0) {
        if (max_bytes_out) {
            *max_bytes_out = OPTI_BACKEND_MAX_LUT_BYTES;
        }
        return 1;
    }
    len = strlen(filename);
    /* Allow ONLY [A-Za-z0-9][A-Za-z0-9_.-]{0,58}.spv (<= 63 chars, fits OPTI_ML_TOKEN_LEN) */
    if (len < 5u || len >= OPTI_ML_TOKEN_LEN) {
        return 0;
    }
    if (strcmp(filename + len - 4u, ".spv") != 0) {
        return 0;
    }
    if (!opti_is_ascii_alnum((unsigned char)filename[0])) {
        return 0;
    }
    if (strstr(filename, "..") != NULL) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)filename[i];
        if (!(opti_is_ascii_alnum(c) || c == '_' || c == '.' || c == '-')) {
            return 0;
        }
    }
    if (max_bytes_out) {
        *max_bytes_out = OPTI_BACKEND_MAX_SPV_BYTES;
    }
    return 1;
}

static int opti_validate_backend_id(const char *id) {
    if (!id || !id[0]) {
        return 1; /* Empty allowed in config (means none selected) */
    }
    return opti_webui_validate_backend_id(id);
}

/* =========================================================================
 * HTTP/1.1 Parser & Chunked Decoder
 * ========================================================================= */
const char *opti_http_header_get(const OptiHttpRequest *req, const char *name) {
    size_t i;
    if (!req || !name) {
        return NULL;
    }
    for (i = 0u; i < req->header_count; ++i) {
        if (opti_ascii_ieq(req->headers[i].name, name)) {
            return req->headers[i].value;
        }
    }
    return NULL;
}

static int opti_url_decode(const char *s, size_t n, char *out, size_t out_cap, int plus_space) {
    size_t o = 0u;
    size_t i;
    if (!out || out_cap == 0u) {
        return 0;
    }
    for (i = 0u; i < n; ++i) {
        char ch = s[i];
        if (ch == '%' && i + 2u < n) {
            int hi = opti_hex_digit((unsigned char)s[i + 1u]);
            int lo = opti_hex_digit((unsigned char)s[i + 2u]);
            if (hi < 0 || lo < 0) {
                return 0;
            }
            ch = (char)((hi << 4) | lo);
            if (ch == '\0') {
                return 0;
            }
            i += 2u;
        } else if (ch == '+' && plus_space) {
            ch = ' ';
        }
        if (o + 1u >= out_cap) {
            return 0;
        }
        out[o++] = ch;
    }
    out[o] = '\0';
    return 1;
}

int opti_http_query_get(const char *query, const char *key, char *out, size_t out_cap) {
    size_t      klen;
    const char *p;
    if (!query || !key || !out || out_cap == 0u) {
        return 0;
    }
    klen = strlen(key);
    p    = query;
    while (*p) {
        const char *amp  = strchr(p, '&');
        size_t      plen = amp ? (size_t)(amp - p) : strlen(p);
        const char *eq   = (const char *)memchr(p, '=', plen);
        size_t      nlen = eq ? (size_t)(eq - p) : plen;
        char        name[128];
        if (nlen < sizeof(name) && opti_url_decode(p, nlen, name, sizeof(name), 1) &&
            strlen(name) == klen && memcmp(name, key, klen) == 0) {
            if (!eq) {
                out[0] = '\0';
                return 1;
            }
            return opti_url_decode(eq + 1, plen - nlen - 1u, out, out_cap, 1);
        }
        if (!amp) {
            break;
        }
        p = amp + 1;
    }
    return 0;
}

static int opti_find_header_end(const char *raw, size_t raw_len, size_t *end_off) {
    size_t i;
    if (raw_len < 4u) {
        return 0;
    }
    for (i = 0u; i + 3u < raw_len; ++i) {
        if (raw[i] == '\r' && raw[i + 1u] == '\n' &&
            raw[i + 2u] == '\r' && raw[i + 3u] == '\n') {
            *end_off = i + 4u;
            return 1;
        }
    }
    return 0;
}

static int opti_parse_u64_strict(const char *s, size_t n, uint64_t *out) {
    uint64_t val = 0u;
    size_t   i;
    if (!s || n == 0u) {
        return -1;
    }
    for (i = 0u; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return -1;
        }
        if (val > (UINT64_MAX - 9u) / 10u) {
            return -1;
        }
        val = val * 10u + (uint64_t)(s[i] - '0');
    }
    *out = val;
    return 0;
}

int opti_http_parse_request(const char      *raw,
                            size_t           raw_len,
                            OptiHttpRequest *out,
                            size_t          *header_bytes_out) {
    size_t      head_end = 0u;
    size_t      pos      = 0u;
    const char *line_end;
    size_t      line_len;
    const char *sp1;
    const char *sp2;
    size_t      mlen;
    size_t      tlen;
    size_t      vlen;
    const char *target;
    const char *qmark;
    size_t      path_len;
    const char *ver;

    if (!raw || !out) {
        return -400;
    }
    if (!opti_find_header_end(raw, raw_len, &head_end)) {
        if (raw_len >= OPTI_HTTP_MAX_HEADER_BYTES) {
            return -431;
        }
        return 0;
    }
    if (head_end > OPTI_HTTP_MAX_HEADER_BYTES) {
        return -431;
    }
    if (memchr(raw, '\0', head_end) != NULL) {
        return -400;
    }

    memset(out, 0, sizeof(*out));
    line_end = (const char *)memchr(raw, '\n', head_end);
    if (!line_end || line_end == raw || line_end[-1] != '\r') {
        return -400;
    }
    line_len = (size_t)(line_end - raw) - 1u;
    pos      = (size_t)(line_end - raw) + 1u;

    sp1 = (const char *)memchr(raw, ' ', line_len);
    if (!sp1 || sp1 == raw) {
        return -400;
    }
    mlen = (size_t)(sp1 - raw);
    if (mlen >= sizeof(out->method)) {
        return -400;
    }
    memcpy(out->method, raw, mlen);
    out->method[mlen] = '\0';

    if (!(strcmp(out->method, "GET") == 0 ||
          strcmp(out->method, "POST") == 0 ||
          strcmp(out->method, "HEAD") == 0 ||
          strcmp(out->method, "DELETE") == 0 ||
          strcmp(out->method, "OPTIONS") == 0)) {
        /* Distinguish valid HTTP token method (405) from garbage (400) */
        size_t k;
        for (k = 0u; k < mlen; ++k) {
            if (!isupper((unsigned char)out->method[k])) {
                return -400;
            }
        }
        return -405;
    }

    target = sp1 + 1;
    sp2    = (const char *)memchr(target, ' ', line_len - mlen - 1u);
    if (!sp2 || sp2 == target) {
        return -400;
    }
    tlen = (size_t)(sp2 - target);
    ver  = sp2 + 1;
    vlen = line_len - (size_t)(ver - raw);

    if (vlen != 8u || memcmp(ver, "HTTP/1.", 7u) != 0 || (ver[7] != '0' && ver[7] != '1')) {
        return -400;
    }
    out->http_minor = ver[7] - '0';
    out->keep_alive = (out->http_minor == 1) ? 1 : 0;

    if (target[0] != '/') {
        return -400;
    }
    qmark = (const char *)memchr(target, '?', tlen);
    if (qmark) {
        size_t qlen = tlen - (size_t)(qmark - target) - 1u;
        path_len    = (size_t)(qmark - target);
        if (qlen >= sizeof(out->query)) {
            return -414;
        }
        memcpy(out->query, qmark + 1, qlen);
        out->query[qlen] = '\0';
    } else {
        path_len = tlen;
    }
    if (path_len >= sizeof(out->path)) {
        return -414;
    }
    memcpy(out->path, target, path_len);
    out->path[path_len] = '\0';

    /* Parse header lines */
    while (pos < head_end - 2u) {
        const char *nl = (const char *)memchr(raw + pos, '\n', head_end - pos);
        size_t      hlen;
        const char *colon;
        size_t      nlen;
        const char *vstart;
        size_t      val_len;
        OptiHttpHeader *hdr;

        if (!nl || nl == raw + pos || nl[-1] != '\r') {
            return -400;
        }
        hlen = (size_t)(nl - (raw + pos)) - 1u;
        if (hlen == 0u) {
            break;
        }
        colon = (const char *)memchr(raw + pos, ':', hlen);
        if (!colon || colon == raw + pos) {
            return -400;
        }
        if (out->header_count >= OPTI_HTTP_MAX_HEADERS) {
            return -431;
        }
        nlen = (size_t)(colon - (raw + pos));
        if (nlen >= sizeof(out->headers[0].name)) {
            return -431;
        }
        vstart  = colon + 1;
        val_len = hlen - nlen - 1u;
        while (val_len > 0u && (*vstart == ' ' || *vstart == '\t')) {
            ++vstart;
            --val_len;
        }
        while (val_len > 0u && (vstart[val_len - 1u] == ' ' || vstart[val_len - 1u] == '\t')) {
            --val_len;
        }
        if (val_len >= sizeof(out->headers[0].value)) {
            return -431;
        }
        hdr = &out->headers[out->header_count++];
        memcpy(hdr->name, raw + pos, nlen);
        hdr->name[nlen] = '\0';
        memcpy(hdr->value, vstart, val_len);
        hdr->value[val_len] = '\0';

        if (opti_ascii_ieq(hdr->name, "Content-Length")) {
            uint64_t cl       = 0u;
            size_t   max_body = OPTI_HTTP_MAX_BODY_BYTES;
            if (strcmp(out->method, "POST") == 0 &&
                strcmp(out->path, "/api/backends/upload") == 0) {
                max_body = OPTI_BACKEND_MAX_WEIGHTS_BYTES;
            }
            if (opti_parse_u64_strict(hdr->value, val_len, &cl) != 0) {
                return -400;
            }
            if (out->has_content_length && out->content_length != (size_t)cl) {
                return -400;
            }
            if (cl > (uint64_t)max_body) {
                return -413;
            }
            out->has_content_length = 1;
            out->content_length     = (size_t)cl;
        } else if (opti_ascii_ieq(hdr->name, "Transfer-Encoding")) {
            if (opti_ascii_icontains(hdr->value, "chunked")) {
                out->chunked = 1;
            } else {
                return -400;
            }
        } else if (opti_ascii_ieq(hdr->name, "Connection")) {
            if (opti_ascii_icontains(hdr->value, "close")) {
                out->keep_alive = 0;
            } else if (opti_ascii_icontains(hdr->value, "keep-alive")) {
                out->keep_alive = 1;
            }
        }

        pos = (size_t)(nl - raw) + 1u;
    }

    /* RFC 9112 request smuggling protection: reject Content-Length + Transfer-Encoding */
    if (out->chunked && out->has_content_length) {
        return -400;
    }

    if (header_bytes_out) {
        *header_bytes_out = head_end;
    }
    return 1;
}

int opti_http_decode_chunked(const char *src,
                             size_t      src_len,
                             char       *dst,
                             size_t      dst_cap,
                             size_t     *out_len,
                             size_t     *consumed_out) {
    size_t pos = 0u;
    size_t out = 0u;
    if (!src || !dst || !out_len) {
        return -400;
    }
    for (;;) {
        const char *nl;
        size_t      llen;
        size_t      i;
        uint64_t    chunk_sz = 0u;
        int         digits   = 0;

        nl = (const char *)memchr(src + pos, '\n', src_len - pos);
        if (!nl) {
            return 0; /* Need more data */
        }
        if (nl == src + pos || nl[-1] != '\r') {
            return -400;
        }
        llen = (size_t)(nl - (src + pos)) - 1u;
        if (llen == 0u || llen > 64u) {
            return -400;
        }
        for (i = 0u; i < llen; ++i) {
            char c = src[pos + i];
            int  d;
            if (c == ';' || c == ' ' || c == '\t') {
                break; /* Chunk extension */
            }
            d = opti_hex_digit((unsigned char)c);
            if (d < 0) {
                return -400;
            }
            if (chunk_sz > (UINT64_MAX >> 4)) {
                return -413;
            }
            chunk_sz = (chunk_sz << 4) | (uint64_t)d;
            digits   = 1;
        }
        if (!digits) {
            return -400;
        }
        pos = (size_t)(nl - src) + 1u;

        if (chunk_sz == 0u) {
            /* Consume optional trailer headers until blank CRLF */
            for (;;) {
                const char *tnl = (const char *)memchr(src + pos, '\n', src_len - pos);
                size_t      tlen;
                if (!tnl) {
                    return 0;
                }
                if (tnl == src + pos || tnl[-1] != '\r') {
                    return -400;
                }
                tlen = (size_t)(tnl - (src + pos)) - 1u;
                pos  = (size_t)(tnl - src) + 1u;
                if (tlen == 0u) {
                    *out_len = out;
                    if (consumed_out) {
                        *consumed_out = pos;
                    }
                    return 1;
                }
            }
        }

        if (chunk_sz > dst_cap || out > dst_cap - (size_t)chunk_sz) {
            return -413;
        }
        if (src_len - pos < (size_t)chunk_sz + 2u) {
            return 0; /* Need more data */
        }
        memcpy(dst + out, src + pos, (size_t)chunk_sz);
        out += (size_t)chunk_sz;
        pos += (size_t)chunk_sz;
        if (src[pos] != '\r' || src[pos + 1u] != '\n') {
            return -400;
        }
        pos += 2u;
    }
}

/* =========================================================================
 * Zero-Dependency Strict JSON Parser (RFC 8259)
 * ========================================================================= */
typedef enum OptiJsonType {
    OPTI_JT_NULL   = 0,
    OPTI_JT_BOOL   = 1,
    OPTI_JT_NUMBER = 2,
    OPTI_JT_STRING = 3,
    OPTI_JT_OTHER  = 4
} OptiJsonType;

typedef struct OptiJsonReader {
    const char *p;
    const char *end;
    char       *err;
    size_t      err_cap;
} OptiJsonReader;

static void opti_jr_err(OptiJsonReader *r, const char *msg) {
    if (r->err && r->err_cap > 0u && r->err[0] == '\0') {
        opti_copy_str(r->err, r->err_cap, msg);
    }
}

static void opti_jr_ws(OptiJsonReader *r) {
    while (r->p < r->end) {
        char c = *r->p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++r->p;
        } else {
            break;
        }
    }
}

static int opti_jr_parse_string_sb(OptiJsonReader *r, OptiStrBuf *out) {
    if (r->p >= r->end || *r->p != '"') {
        opti_jr_err(r, "expected JSON string");
        return -1;
    }
    ++r->p;
    while (r->p < r->end) {
        unsigned char c = (unsigned char)*r->p++;
        if (c == '"') {
            return out->err ? -1 : 0;
        }
        if (c < 0x20u) {
            opti_jr_err(r, "unescaped control character in JSON string");
            return -1;
        }
        if (c == '\\') {
            unsigned char esc;
            if (r->p >= r->end) {
                opti_jr_err(r, "unterminated escape in JSON string");
                return -1;
            }
            esc = (unsigned char)*r->p++;
            switch (esc) {
                case '"':  opti_sb_append_char(out, '"');  break;
                case '\\': opti_sb_append_char(out, '\\'); break;
                case '/':  opti_sb_append_char(out, '/');  break;
                case 'b':  opti_sb_append_char(out, '\b'); break;
                case 'f':  opti_sb_append_char(out, '\f'); break;
                case 'n':  opti_sb_append_char(out, '\n'); break;
                case 'r':  opti_sb_append_char(out, '\r'); break;
                case 't':  opti_sb_append_char(out, '\t'); break;
                case 'u': {
                    unsigned int cp = 0u;
                    int          k;
                    if (r->end - r->p < 4) {
                        opti_jr_err(r, "short \\u escape in JSON string");
                        return -1;
                    }
                    for (k = 0; k < 4; ++k) {
                        int d = opti_hex_digit((unsigned char)r->p[k]);
                        if (d < 0) {
                            opti_jr_err(r, "invalid hex in \\u escape");
                            return -1;
                        }
                        cp = (cp << 4) | (unsigned int)d;
                    }
                    r->p += 4;
                    if (cp == 0u) {
                        opti_jr_err(r, "embedded NUL escape disallowed");
                        return -1;
                    } else if (cp < 0x80u) {
                        opti_sb_append_char(out, (char)cp);
                    } else if (cp < 0x800u) {
                        opti_sb_append_char(out, (char)(0xC0u | (cp >> 6)));
                        opti_sb_append_char(out, (char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        opti_sb_append_char(out, (char)(0xE0u | (cp >> 12)));
                        opti_sb_append_char(out, (char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        opti_sb_append_char(out, (char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    opti_jr_err(r, "invalid escape sequence in JSON string");
                    return -1;
            }
        } else {
            opti_sb_append_char(out, (char)c);
        }
        if (out->err) {
            opti_jr_err(r, "JSON string too large");
            return -1;
        }
    }
    opti_jr_err(r, "unterminated JSON string");
    return -1;
}

static int opti_jr_parse_number(OptiJsonReader *r, double *num_out, int *is_int_out) {
    const char *start = r->p;
    char        buf[128];
    size_t      len;
    char       *endp = NULL;
    double      val;
    int         is_int = 1;

    if (r->p < r->end && *r->p == '-') {
        ++r->p;
    }
    if (r->p >= r->end || !isdigit((unsigned char)*r->p)) {
        opti_jr_err(r, "invalid JSON number");
        return -1;
    }
    if (*r->p == '0') {
        ++r->p;
        if (r->p < r->end && isdigit((unsigned char)*r->p)) {
            opti_jr_err(r, "leading zero in JSON number");
            return -1;
        }
    } else {
        while (r->p < r->end && isdigit((unsigned char)*r->p)) {
            ++r->p;
        }
    }
    if (r->p < r->end && *r->p == '.') {
        is_int = 0;
        ++r->p;
        if (r->p >= r->end || !isdigit((unsigned char)*r->p)) {
            opti_jr_err(r, "invalid fraction in JSON number");
            return -1;
        }
        while (r->p < r->end && isdigit((unsigned char)*r->p)) {
            ++r->p;
        }
    }
    if (r->p < r->end && (*r->p == 'e' || *r->p == 'E')) {
        is_int = 0;
        ++r->p;
        if (r->p < r->end && (*r->p == '+' || *r->p == '-')) {
            ++r->p;
        }
        if (r->p >= r->end || !isdigit((unsigned char)*r->p)) {
            opti_jr_err(r, "invalid exponent in JSON number");
            return -1;
        }
        while (r->p < r->end && isdigit((unsigned char)*r->p)) {
            ++r->p;
        }
    }
    len = (size_t)(r->p - start);
    if (len == 0u || len >= sizeof(buf)) {
        opti_jr_err(r, "JSON number token too long");
        return -1;
    }
    memcpy(buf, start, len);
    buf[len] = '\0';
    errno    = 0;
    val      = strtod(buf, &endp);
    if (errno == ERANGE || !endp || *endp != '\0' || !isfinite(val)) {
        opti_jr_err(r, "non-finite or out-of-range JSON number");
        return -1;
    }
    if (num_out) {
        *num_out = val;
    }
    if (is_int_out) {
        *is_int_out = is_int;
    }
    return 0;
}

static int opti_jr_skip_value(OptiJsonReader *r, int depth) {
    if (depth > 16) {
        opti_jr_err(r, "JSON nesting too deep");
        return -1;
    }
    opti_jr_ws(r);
    if (r->p >= r->end) {
        opti_jr_err(r, "unexpected end of JSON");
        return -1;
    }
    if (*r->p == '"') {
        OptiStrBuf tmp;
        int        rc;
        opti_sb_init(&tmp, 64u);
        rc = opti_jr_parse_string_sb(r, &tmp);
        opti_sb_free(&tmp);
        return rc;
    }
    if (*r->p == '{') {
        ++r->p;
        opti_jr_ws(r);
        if (r->p < r->end && *r->p == '}') {
            ++r->p;
            return 0;
        }
        for (;;) {
            OptiStrBuf k;
            int        rc;
            opti_jr_ws(r);
            opti_sb_init(&k, 64u);
            rc = opti_jr_parse_string_sb(r, &k);
            opti_sb_free(&k);
            if (rc != 0) return -1;
            opti_jr_ws(r);
            if (r->p >= r->end || *r->p != ':') {
                opti_jr_err(r, "expected ':' in nested JSON object");
                return -1;
            }
            ++r->p;
            if (opti_jr_skip_value(r, depth + 1) != 0) return -1;
            opti_jr_ws(r);
            if (r->p < r->end && *r->p == ',') {
                ++r->p;
                continue;
            }
            if (r->p < r->end && *r->p == '}') {
                ++r->p;
                return 0;
            }
            opti_jr_err(r, "expected ',' or '}' in nested JSON object");
            return -1;
        }
    }
    if (*r->p == '[') {
        ++r->p;
        opti_jr_ws(r);
        if (r->p < r->end && *r->p == ']') {
            ++r->p;
            return 0;
        }
        for (;;) {
            if (opti_jr_skip_value(r, depth + 1) != 0) return -1;
            opti_jr_ws(r);
            if (r->p < r->end && *r->p == ',') {
                ++r->p;
                continue;
            }
            if (r->p < r->end && *r->p == ']') {
                ++r->p;
                return 0;
            }
            opti_jr_err(r, "expected ',' or ']' in JSON array");
            return -1;
        }
    }
    if (r->end - r->p >= 4 && memcmp(r->p, "true", 4) == 0) {
        r->p += 4;
        return 0;
    }
    if (r->end - r->p >= 5 && memcmp(r->p, "false", 5) == 0) {
        r->p += 5;
        return 0;
    }
    if (r->end - r->p >= 4 && memcmp(r->p, "null", 4) == 0) {
        r->p += 4;
        return 0;
    }
    if (*r->p == '-' || isdigit((unsigned char)*r->p)) {
        return opti_jr_parse_number(r, NULL, NULL);
    }
    opti_jr_err(r, "unexpected JSON token");
    return -1;
}

typedef int (*opti_json_kv_cb)(void        *user,
                               const char  *key,
                               OptiJsonType type,
                               int          bool_val,
                               double       num_val,
                               const char  *str_val,
                               size_t       str_len,
                               char        *err_buf,
                               size_t       err_cap);

static int opti_json_iterate_object(const char      *json,
                                    size_t           json_len,
                                    opti_json_kv_cb  cb,
                                    void            *user,
                                    char            *err_buf,
                                    size_t           err_cap) {
    OptiJsonReader r;
    if (err_buf && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (!json || json_len == 0u) {
        opti_copy_str(err_buf, err_cap, "empty JSON body");
        return -1;
    }
    r.p       = json;
    r.end     = json + json_len;
    r.err     = err_buf;
    r.err_cap = err_cap;

    opti_jr_ws(&r);
    if (r.p >= r.end || *r.p != '{') {
        opti_jr_err(&r, "expected JSON object '{'");
        return -1;
    }
    ++r.p;
    opti_jr_ws(&r);
    if (r.p < r.end && *r.p == '}') {
        ++r.p;
        opti_jr_ws(&r);
        if (r.p != r.end) {
            opti_jr_err(&r, "trailing characters after JSON object");
            return -1;
        }
        return 0;
    }

    for (;;) {
        OptiStrBuf   key_sb;
        OptiStrBuf   val_sb;
        OptiJsonType vtype    = OPTI_JT_NULL;
        int          bool_val = 0;
        double       num_val  = 0.0;
        int          rc       = 0;

        opti_jr_ws(&r);
        opti_sb_init(&key_sb, 64u);
        if (opti_jr_parse_string_sb(&r, &key_sb) != 0) {
            opti_sb_free(&key_sb);
            return -1;
        }
        opti_jr_ws(&r);
        if (r.p >= r.end || *r.p != ':') {
            opti_sb_free(&key_sb);
            opti_jr_err(&r, "expected ':' after key");
            return -1;
        }
        ++r.p;
        opti_jr_ws(&r);
        if (r.p >= r.end) {
            opti_sb_free(&key_sb);
            opti_jr_err(&r, "unexpected end after ':'");
            return -1;
        }

        opti_sb_init(&val_sb, 64u);
        if (*r.p == '"') {
            vtype = OPTI_JT_STRING;
            rc    = opti_jr_parse_string_sb(&r, &val_sb);
        } else if (r.end - r.p >= 4 && memcmp(r.p, "true", 4) == 0 &&
                   (r.end - r.p == 4 || !isalnum((unsigned char)r.p[4]))) {
            vtype    = OPTI_JT_BOOL;
            bool_val = 1;
            r.p += 4;
        } else if (r.end - r.p >= 5 && memcmp(r.p, "false", 5) == 0 &&
                   (r.end - r.p == 5 || !isalnum((unsigned char)r.p[5]))) {
            vtype    = OPTI_JT_BOOL;
            bool_val = 0;
            r.p += 5;
        } else if (r.end - r.p >= 4 && memcmp(r.p, "null", 4) == 0 &&
                   (r.end - r.p == 4 || !isalnum((unsigned char)r.p[4]))) {
            vtype = OPTI_JT_NULL;
            r.p += 4;
        } else if (*r.p == '-' || isdigit((unsigned char)*r.p)) {
            vtype = OPTI_JT_NUMBER;
            rc    = opti_jr_parse_number(&r, &num_val, NULL);
        } else if (*r.p == '{' || *r.p == '[') {
            vtype = OPTI_JT_OTHER;
            rc    = opti_jr_skip_value(&r, 1);
        } else {
            opti_jr_err(&r, "invalid JSON value");
            rc = -1;
        }

        if (rc == 0 && cb) {
            rc = cb(user, key_sb.data, vtype, bool_val, num_val,
                    val_sb.data ? val_sb.data : "", val_sb.len, err_buf, err_cap);
        }
        opti_sb_free(&val_sb);
        opti_sb_free(&key_sb);
        if (rc != 0) {
            return -1;
        }

        opti_jr_ws(&r);
        if (r.p < r.end && *r.p == ',') {
            ++r.p;
            continue;
        }
        if (r.p < r.end && *r.p == '}') {
            ++r.p;
            break;
        }
        opti_jr_err(&r, "expected ',' or '}' in JSON object");
        return -1;
    }

    opti_jr_ws(&r);
    if (r.p != r.end) {
        opti_jr_err(&r, "trailing data after JSON object");
        return -1;
    }
    return 0;
}

/* =========================================================================
 * Enum String Mapping Helpers (Consistent with include/opti_config.h)
 * ========================================================================= */
static const char *opti_quality_id(uint32_t preset) {
    switch (preset) {
        case OPTI_QUALITY_NATIVE_AA:     return "native_aa";
        case OPTI_QUALITY_ULTRA_QUALITY: return "ultra_quality";
        case OPTI_QUALITY_QUALITY:       return "quality";
        case OPTI_QUALITY_BALANCED:      return "balanced";
        case OPTI_QUALITY_PERFORMANCE:   return "performance";
        case OPTI_QUALITY_ULTRA_PERF:    return "ultra_perf";
        case OPTI_QUALITY_CUSTOM_DRS:    return "custom_drs";
        default:                         return "quality";
    }
}

static const char *opti_jitter_id(uint32_t sign) {
    switch (sign) {
        case OPTI_JITTER_GAME:   return "game";
        case OPTI_JITTER_NEG_X:  return "neg_x";
        case OPTI_JITTER_NEG_Y:  return "neg_y";
        case OPTI_JITTER_NEG_XY: return "neg_xy";
        default:                 return "game";
    }
}

static const char *opti_exposure_id(uint32_t mode) {
    switch (mode) {
        case OPTI_EXPOSURE_AUTO_SMOOTH: return "auto_smooth";
        case OPTI_EXPOSURE_AUTO_STEP:   return "auto_step";
        case OPTI_EXPOSURE_GAME:        return "game";
        case OPTI_EXPOSURE_FIXED:       return "fixed";
        default:                        return "auto_smooth";
    }
}

static const char *opti_log_level_id(uint8_t lvl) {
    switch (lvl) {
        case OPTI_LOG_ERROR: return "error";
        case OPTI_LOG_WARN:  return "warn";
        case OPTI_LOG_INFO:  return "info";
        case OPTI_LOG_DEBUG: return "debug";
        default:             return "info";
    }
}

static const char *opti_probe_status_name(uint32_t st) {
    switch (st) {
        case OPTI_PROBE_IDLE:      return "idle";
        case OPTI_PROBE_ARMED:     return "armed";
        case OPTI_PROBE_CAPTURING: return "capturing";
        case OPTI_PROBE_DONE:      return "done";
        case OPTI_PROBE_ERROR:     return "error";
        default:                   return "unknown";
    }
}

static const char *opti_probe_role_name(uint8_t role) {
    return opti_probe_role_str((uint32_t)role);
}

/* =========================================================================
 * JSON Serialization: Config, Status, Probe, Logs, Diagnostic Report
 * ========================================================================= */
static void opti_append_config_json(OptiStrBuf *sb, const OptiConfig *cfg, int include_ok, int clamped) {
    opti_sb_append_char(sb, '{');
    if (include_ok) {
        opti_sb_append(sb, "\"ok\":true,");
        if (clamped >= 0) {
            opti_sb_append(sb, "\"clamped\":");
            opti_sb_json_bool(sb, clamped);
            opti_sb_append_char(sb, ',');
        }
    }
    opti_sb_appendf(sb, "\"generation\":%u,", (unsigned int)cfg->generation);
    opti_sb_append(sb, "\"upscaler\":");
    opti_sb_json_str(sb, opti_upscaler_id(cfg->upscaler));
    opti_sb_appendf(sb, ",\"upscaler_num\":%u,\"upscaler_name\":", (unsigned int)cfg->upscaler);
    opti_sb_json_str(sb, opti_upscaler_name(cfg->upscaler));
    opti_sb_append(sb, ",\"quality_preset\":");
    opti_sb_json_str(sb, opti_quality_id(cfg->quality_preset));
    opti_sb_appendf(sb, ",\"quality_preset_num\":%u,\"output_width\":%u,\"output_height\":%u,",
                    (unsigned int)cfg->quality_preset,
                    (unsigned int)cfg->output_width,
                    (unsigned int)cfg->output_height);
    opti_sb_append(sb, "\"drs_override_enabled\":");
    opti_sb_json_bool(sb, cfg->drs_override_enabled);
    opti_sb_append(sb, ",\"drs_min_pct\":");
    opti_sb_json_float(sb, cfg->drs_min_pct, 2);
    opti_sb_append(sb, ",\"drs_max_pct\":");
    opti_sb_json_float(sb, cfg->drs_max_pct, 2);
    opti_sb_append(sb, ",\"render_scale_pct\":");
    opti_sb_json_float(sb, cfg->render_scale_pct, 2);
    opti_sb_append(sb, ",\"rcas_enabled\":");
    opti_sb_json_bool(sb, cfg->rcas_enabled);
    opti_sb_append(sb, ",\"rcas_sharpness\":");
    opti_sb_json_float(sb, cfg->rcas_sharpness, 3);
    opti_sb_append(sb, ",\"color_grade_enabled\":");
    opti_sb_json_bool(sb, cfg->color_grade_enabled);
    opti_sb_append(sb, ",\"contrast\":");
    opti_sb_json_float(sb, cfg->contrast, 3);
    opti_sb_append(sb, ",\"saturation\":");
    opti_sb_json_float(sb, cfg->saturation, 3);
    opti_sb_append(sb, ",\"fg_mode\":");
    opti_sb_json_str(sb, opti_fg_mode_id(cfg->fg_mode));
    opti_sb_appendf(sb, ",\"fg_mode_num\":%u,\"fg_mode_name\":", (unsigned int)cfg->fg_mode);
    opti_sb_json_str(sb, opti_fg_mode_name(cfg->fg_mode));
    opti_sb_appendf(sb, ",\"fg_multiplier\":%u,", (unsigned int)cfg->fg_multiplier);
    opti_sb_append(sb, "\"fg_hud_protect\":");
    opti_sb_json_bool(sb, cfg->fg_hud_protect);
    opti_sb_append(sb, ",\"fg_antilag\":");
    opti_sb_json_bool(sb, cfg->fg_antilag);
    opti_sb_append(sb, ",\"gta_hud_detail\":");
    opti_sb_json_bool(sb, cfg->gta_hud_detail);
    opti_sb_append(sb, ",\"reconstruct_1800\":");
    opti_sb_json_bool(sb, cfg->reconstruct_1800);
    opti_sb_append(sb, ",\"adaptive_fg\":");
    opti_sb_json_bool(sb, cfg->adaptive_fg);
    opti_sb_append(sb, ",\"fsr_int8_optimized\":");
    opti_sb_json_bool(sb, cfg->fsr_int8_optimized);
    opti_sb_append(sb, ",\"fg_low_latency\":");
    opti_sb_json_bool(sb, cfg->fg_low_latency);
    opti_sb_append(sb, ",\"gta_low_latency\":");
    opti_sb_json_bool(sb, cfg->gta_low_latency);
    opti_sb_append(sb, ",\"fg_auto_disable_oom\":");
    opti_sb_json_bool(sb, cfg->fg_auto_disable_oom);
    opti_sb_append(sb, ",\"force_120hz\":");
    opti_sb_json_bool(sb, cfg->force_120hz);
    opti_sb_append(sb, ",\"skip_original_upscaler\":");
    opti_sb_json_bool(sb, cfg->skip_original_upscaler);
    opti_sb_append(sb, ",\"gpu_timestamps_enabled\":");
    opti_sb_json_bool(sb, cfg->gpu_timestamps_enabled);
    opti_sb_append(sb, ",\"preserve_output_alpha\":");
    opti_sb_json_bool(sb, cfg->preserve_output_alpha);
    opti_sb_appendf(sb, ",\"split_compare_pct\":%u", (unsigned int)cfg->split_compare_pct);
    opti_sb_append(sb, ",\"jitter_sign\":");
    opti_sb_json_str(sb, opti_jitter_id(cfg->jitter_sign));
    opti_sb_append(sb, ",\"jitter_flip_x\":");
    opti_sb_json_bool(sb, (cfg->jitter_sign & 1u) != 0u);
    opti_sb_append(sb, ",\"jitter_flip_y\":");
    opti_sb_json_bool(sb, (cfg->jitter_sign & 2u) != 0u);
    opti_sb_append(sb, ",\"mv_scale_x\":");
    opti_sb_json_float(sb, cfg->mv_scale_x, 3);
    opti_sb_append(sb, ",\"mv_scale_y\":");
    opti_sb_json_float(sb, cfg->mv_scale_y, 3);
    opti_sb_append(sb, ",\"depth_inverted\":");
    opti_sb_json_bool(sb, cfg->depth_inverted);
    opti_sb_append(sb, ",\"mv_jittered\":");
    opti_sb_json_bool(sb, cfg->mv_jittered);
    opti_sb_append(sb, ",\"mv_display_res\":");
    opti_sb_json_bool(sb, cfg->mv_display_res);
    opti_sb_append(sb, ",\"exposure_mode\":");
    opti_sb_json_str(sb, opti_exposure_id(cfg->exposure_mode));
    opti_sb_append(sb, ",\"exposure_bias\":");
    opti_sb_json_float(sb, cfg->exposure_bias, 3);
    opti_sb_append(sb, ",\"reactive_scale\":");
    opti_sb_json_float(sb, cfg->reactive_scale, 3);
    opti_sb_append(sb, ",\"mip_lod_bias_offset\":");
    opti_sb_json_float(sb, cfg->mip_lod_bias_offset, 3);
    opti_sb_append(sb, ",\"mem_diet_mode\":");
    opti_sb_json_str(sb, opti_mem_diet_name(cfg->mem_diet_mode));
    opti_sb_append(sb, ",\"rest_mode_auto_pause\":");
    opti_sb_json_bool(sb, cfg->rest_mode_auto_pause);
    opti_sb_append(sb, ",\"auto_launch\":");
    opti_sb_json_bool(sb, cfg->auto_launch);
    opti_sb_append(sb, ",\"oom_fallback_passthrough\":");
    opti_sb_json_bool(sb, cfg->oom_fallback_passthrough);
    opti_sb_append(sb, ",\"enable_game_patches\":");
    opti_sb_json_bool(sb, cfg->enable_game_patches);
    opti_sb_appendf(sb, ",\"http_port\":%u,", (unsigned int)cfg->http_port);
    opti_sb_append(sb, "\"http_lan_enabled\":");
    opti_sb_json_bool(sb, cfg->http_lan_enabled);
    opti_sb_append(sb, ",\"log_level\":");
    opti_sb_json_str(sb, opti_log_level_id(cfg->log_level));
    opti_sb_append(sb, ",\"custom_backend_id\":");
    opti_sb_json_str(sb, cfg->custom_backend_id);
    opti_sb_append_char(sb, '}');
}

int opti_json_serialize_config(const OptiConfig *cfg, char *out, size_t out_cap) {
    OptiStrBuf sb;
    int        rc;
    if (!cfg || !out || out_cap == 0u) {
        return -1;
    }
    opti_sb_init(&sb, 1024u);
    opti_append_config_json(&sb, cfg, 1, -1);
    rc = opti_sb_copy_out(&sb, out, out_cap);
    opti_sb_free(&sb);
    return rc;
}

static void opti_append_auto_diag_json(OptiStrBuf         *sb,
                                       const OptiAutoDiag *ad,
                                       const char         *title_id) {
    uint32_t hook_n;
    uint32_t unm_n;
    uint32_t tr_n;
    uint32_t cand_n;
    uint32_t i;

    if (!ad) {
        opti_sb_append(sb, "{\"identity\":{\"title_id\":");
        opti_sb_json_str(sb, title_id ? title_id : "");
        opti_sb_append(sb, ",\"param_json_name\":\"\",\"param_json_version\":\"\",\"param_json_path\":\"\","
                           "\"detected_engine\":\"\",\"detected_upscaler\":\"\",\"engine_signals\":\"\","
                           "\"loaded_gfx_prxs\":\"\"},\"dynsec_hooks\":[],\"unmatched_gfx_nids\":[],"
                           "\"adapter_trace\":[],\"dcb_probe\":{\"submits_seen\":0,\"dispatches_seen\":0,"
                           "\"clusters_found\":0,\"matched_roles\":\"\",\"missing_roles\":\"\","
                           "\"top_missing_candidates\":[]},\"dmem_budget\":{\"total_mib\":0,\"free_mib\":0,"
                           "\"largest_block_mib\":0,\"diet_applied\":false,\"compile_heap_mib\":0,"
                           "\"upscaler_mib\":0,\"fg_mib\":0,\"scanout_bufs\":0,\"of_fg_active\":false,"
                           "\"degradation_reason\":\"\"}}");
        return;
    }

    hook_n = ad->hook_count;
    if (hook_n > OPTI_AUTO_DIAG_MAX_HOOKS) {
        hook_n = OPTI_AUTO_DIAG_MAX_HOOKS;
    }
    unm_n = ad->unmatched_count;
    if (unm_n > OPTI_AUTO_DIAG_MAX_UNMATCHED) {
        unm_n = OPTI_AUTO_DIAG_MAX_UNMATCHED;
    }
    tr_n = ad->adapter_trace_count;
    if (tr_n > OPTI_AUTO_DIAG_MAX_ADAPTERS) {
        tr_n = OPTI_AUTO_DIAG_MAX_ADAPTERS;
    }
    cand_n = ad->missing_cand_count;
    if (cand_n > OPTI_AUTO_DIAG_MAX_MISSING_CAND) {
        cand_n = OPTI_AUTO_DIAG_MAX_MISSING_CAND;
    }

    opti_sb_append(sb, "{\"identity\":{\"title_id\":");
    opti_sb_json_str(sb, title_id ? title_id : "");
    opti_sb_append(sb, ",\"param_json_name\":");
    opti_sb_json_cstr_bounded(sb, ad->param_json_name, sizeof(ad->param_json_name));
    opti_sb_append(sb, ",\"param_json_version\":");
    opti_sb_json_cstr_bounded(sb, ad->param_json_version, sizeof(ad->param_json_version));
    opti_sb_append(sb, ",\"param_json_path\":");
    opti_sb_json_cstr_bounded(sb, ad->param_json_path, sizeof(ad->param_json_path));
    opti_sb_append(sb, ",\"detected_engine\":");
    opti_sb_json_cstr_bounded(sb, ad->detected_engine, sizeof(ad->detected_engine));
    opti_sb_append(sb, ",\"detected_upscaler\":");
    opti_sb_json_cstr_bounded(sb, ad->detected_upscaler, sizeof(ad->detected_upscaler));
    opti_sb_append(sb, ",\"engine_signals\":");
    opti_sb_json_cstr_bounded(sb, ad->engine_signals, sizeof(ad->engine_signals));
    opti_sb_append(sb, ",\"loaded_gfx_prxs\":");
    opti_sb_json_cstr_bounded(sb, ad->loaded_gfx_prxs, sizeof(ad->loaded_gfx_prxs));

    opti_sb_append(sb, "},\"dynsec_hooks\":[");
    for (i = 0u; i < hook_n; ++i) {
        const OptiDynsecHookEntry *h = &ad->dynsec_hooks[i];
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_append(sb, "{\"name\":");
        opti_sb_json_cstr_bounded(sb, h->name, sizeof(h->name));
        opti_sb_append(sb, ",\"nid\":");
        opti_sb_json_cstr_bounded(sb, h->nid, sizeof(h->nid));
        opti_sb_append(sb, ",\"status\":");
        opti_sb_json_str(sb, opti_dynsec_hook_status_name(h->status));
        opti_sb_appendf(sb, ",\"got_va\":\"0x%llx\",\"target_va\":\"0x%llx\"}",
                        (unsigned long long)h->got_va,
                        (unsigned long long)h->target_va);
    }

    opti_sb_append(sb, "],\"unmatched_gfx_nids\":[");
    for (i = 0u; i < unm_n; ++i) {
        const OptiUnmatchedNidEntry *u = &ad->unmatched_gfx_nids[i];
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_append(sb, "{\"lib\":");
        opti_sb_json_cstr_bounded(sb, u->lib, sizeof(u->lib));
        opti_sb_append(sb, ",\"nid\":");
        opti_sb_json_cstr_bounded(sb, u->nid, sizeof(u->nid));
        opti_sb_appendf(sb, ",\"got_va\":\"0x%llx\"}", (unsigned long long)u->got_va);
    }

    opti_sb_append(sb, "],\"adapter_trace\":[");
    for (i = 0u; i < tr_n; ++i) {
        const OptiAdapterTraceEntry *t = &ad->adapter_trace[i];
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_append(sb, "{\"adapter\":");
        opti_sb_json_cstr_bounded(sb, t->adapter, sizeof(t->adapter));
        opti_sb_append(sb, ",\"status\":");
        opti_sb_json_cstr_bounded(sb, t->status, sizeof(t->status));
        opti_sb_appendf(sb, ",\"confidence_pct\":%u,\"reason\":",
                        (unsigned int)t->confidence_pct);
        opti_sb_json_cstr_bounded(sb, t->reason, sizeof(t->reason));
        opti_sb_append_char(sb, '}');
    }

    opti_sb_appendf(sb, "],\"dcb_probe\":{\"submits_seen\":%llu,\"dispatches_seen\":%llu,"
                        "\"clusters_found\":%u,\"matched_roles\":",
                    (unsigned long long)ad->dcb_submits_seen,
                    (unsigned long long)ad->dcb_dispatches_seen,
                    (unsigned int)ad->dcb_clusters_found);
    opti_sb_json_cstr_bounded(sb, ad->matched_roles_summary, sizeof(ad->matched_roles_summary));
    opti_sb_append(sb, ",\"missing_roles\":");
    opti_sb_json_cstr_bounded(sb, ad->missing_roles_summary, sizeof(ad->missing_roles_summary));
    opti_sb_append(sb, ",\"top_missing_candidates\":[");
    for (i = 0u; i < cand_n; ++i) {
        const OptiMissingRoleCandidate *c = &ad->top_missing_candidates[i];
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_append(sb, "{\"role\":");
        opti_sb_json_cstr_bounded(sb, c->role, sizeof(c->role));
        opti_sb_appendf(sb, ",\"width\":%u,\"height\":%u,\"format\":%u,\"swizzle\":%u,"
                            "\"base_addr\":\"0x%llx\",\"uses\":%u,\"gx\":%u,\"gy\":%u}",
                        (unsigned int)c->width,
                        (unsigned int)c->height,
                        (unsigned int)c->format,
                        (unsigned int)c->swizzle,
                        (unsigned long long)c->base_va,
                        (unsigned int)c->uses,
                        (unsigned int)c->dispatch_gx,
                        (unsigned int)c->dispatch_gy);
    }

    opti_sb_appendf(sb, "]},\"dmem_budget\":{\"total_mib\":%u,\"free_mib\":%u,"
                        "\"largest_block_mib\":%u,\"diet_applied\":",
                    (unsigned int)ad->dmem_total_mib,
                    (unsigned int)ad->dmem_free_mib,
                    (unsigned int)ad->dmem_largest_block_mib);
    opti_sb_json_bool(sb, ad->diet_applied != 0u);
    opti_sb_appendf(sb, ",\"compile_heap_mib\":%u,\"upscaler_mib\":%u,\"fg_mib\":%u,"
                        "\"scanout_bufs\":%u,\"of_fg_active\":",
                    (unsigned int)ad->compile_heap_mib,
                    (unsigned int)ad->upscaler_mib,
                    (unsigned int)ad->fg_mib,
                    (unsigned int)ad->scanout_bufs);
    opti_sb_json_bool(sb, ad->of_fg_active != 0u);
    opti_sb_append(sb, ",\"degradation_reason\":");
    opti_sb_json_cstr_bounded(sb, ad->degradation_reason, sizeof(ad->degradation_reason));
    opti_sb_append(sb, "}}");
}

static int opti_append_status_json(OptiStrBuf            *sb,
                                   const OptiSharedState *shm,
                                   uint16_t               http_port,
                                   int                    include_ok) {
    OptiRuntimeTelemetry tel;
    OptiConfig           cfg;
    OptiAutoDiag        *ad = NULL;
    const char          *adapter_str;
    const char          *upscaler_str;
    const char          *fg_str;
    double               dmem_tot_mib;
    double               dmem_free_mib;
    double               dmem_res_mib;
    double               vram_mib;

    uint32_t             eff_upscaler;
    uint32_t             eff_fg_mode;
    uint32_t             eff_fg_mult;

    memset(&tel, 0, sizeof(tel));
    opti_config_init_defaults(&cfg);
    if (shm) {
        int ti;
        int tel_ok = 0;
        int cfg_ok = 0;
        for (ti = 0; ti < 4; ++ti) {
            if (opti_ipc_read_telemetry(shm, &tel) == 0) {
                tel_ok = 1;
                break;
            }
        }
        if (!tel_ok) {
            return -1;
        }
        for (ti = 0; ti < 4; ++ti) {
            if (opti_ipc_read_config(shm, &cfg) == 0) {
                cfg_ok = 1;
                break;
            }
        }
        if (!cfg_ok) {
            return -1;
        }
        ad = (OptiAutoDiag *)calloc(1u, sizeof(*ad));
        if (ad && opti_ipc_read_auto_diag(shm, ad) != 0) {
            free(ad);
            ad = NULL;
        }
    }

    eff_upscaler = (tel.lifecycle_state != OPTI_STATE_IDLE || tel.active_upscaler_name[0])
                       ? tel.active_upscaler
                       : cfg.upscaler;
    eff_fg_mode  = (tel.lifecycle_state != OPTI_STATE_IDLE || tel.active_fg_name[0])
                       ? tel.active_fg_mode
                       : cfg.fg_mode;
    eff_fg_mult  = tel.active_fg_multiplier ? tel.active_fg_multiplier : cfg.fg_multiplier;

    adapter_str  = tel.active_adapter_name[0] ? tel.active_adapter_name : opti_adapter_kind_name(tel.active_adapter);
    upscaler_str = tel.active_upscaler_name[0] ? tel.active_upscaler_name : opti_upscaler_name(eff_upscaler);
    fg_str       = tel.active_fg_name[0] ? tel.active_fg_name : opti_fg_mode_name(eff_fg_mode);

    dmem_tot_mib  = (double)tel.dmem_total_bytes / (1024.0 * 1024.0);
    dmem_free_mib = (double)tel.dmem_free_bytes / (1024.0 * 1024.0);
    dmem_res_mib  = (double)tel.dmem_reserved_bytes / (1024.0 * 1024.0);
    vram_mib      = (double)tel.gpu.vram_used_bytes / (1024.0 * 1024.0);

    opti_sb_append_char(sb, '{');
    if (include_ok) {
        opti_sb_append(sb, "\"ok\":true,");
    }
    opti_sb_append(sb, "\"version\":");
    opti_sb_json_str(sb, OPTI_VERSION_STR);
    opti_sb_appendf(sb, ",\"http_port\":%u,\"config_generation\":%u,\"console_model\":",
                    (unsigned int)http_port, (unsigned int)cfg.generation);
    opti_sb_json_str(sb, opti_console_model_name(tel.console_model));
    opti_sb_appendf(sb, ",\"console_model_id\":%u,\"fw_version\":", (unsigned int)tel.console_model);
    opti_sb_json_str(sb, tel.fw_version_str[0] ? tel.fw_version_str : "unknown");
    opti_sb_appendf(sb, ",\"fw_version_raw\":%u,\"lifecycle_state\":", (unsigned int)tel.fw_version);
    opti_sb_json_str(sb, opti_lifecycle_state_name(tel.lifecycle_state));
    opti_sb_append(sb, ",\"rest_mode_state\":");
    opti_sb_json_str(sb, opti_rest_state_name(tel.rest_mode_state));
    opti_sb_appendf(sb, ",\"uptime_sec\":%llu,\"target_pid\":%d,\"title_id\":",
                    (unsigned long long)tel.uptime_sec, (int)tel.target_pid);
    opti_sb_json_str(sb, tel.active_title_id);
    opti_sb_append(sb, ",\"game_name\":");
    opti_sb_json_str(sb, tel.active_game_name);
    opti_sb_append(sb, ",\"profile_id\":");
    opti_sb_json_str(sb, tel.active_profile_id);
    opti_sb_append(sb, ",\"adapter\":");
    opti_sb_json_str(sb, adapter_str);
    opti_sb_appendf(sb, ",\"adapter_id\":%u,\"upscaler\":", (unsigned int)tel.active_adapter);
    opti_sb_json_str(sb, upscaler_str);
    opti_sb_append(sb, ",\"active_upscaler_name\":");
    opti_sb_json_str(sb, upscaler_str);
    opti_sb_append(sb, ",\"upscaler_id\":");
    opti_sb_json_str(sb, opti_upscaler_id(eff_upscaler));
    opti_sb_append(sb, ",\"fg_mode\":");
    opti_sb_json_str(sb, fg_str);
    opti_sb_append(sb, ",\"active_fg_name\":");
    opti_sb_json_str(sb, fg_str);
    opti_sb_append(sb, ",\"fg_mode_id\":");
    opti_sb_json_str(sb, opti_fg_mode_id(eff_fg_mode));
    opti_sb_appendf(sb, ",\"fg_multiplier\":%u,\"render_width\":%u,\"render_height\":%u,\"output_width\":%u,\"output_height\":%u,",
                    (unsigned int)eff_fg_mult,
                    (unsigned int)tel.render_width, (unsigned int)tel.render_height,
                    (unsigned int)tel.output_width, (unsigned int)tel.output_height);
    opti_sb_append(sb, "\"hdr_active\":");
    opti_sb_json_bool(sb, tel.hdr_active);
    opti_sb_append(sb, ",\"mem_diet_active\":");
    opti_sb_json_bool(sb, tel.mem_diet_active);
    opti_sb_append(sb, ",\"oom_fallback_triggered\":");
    opti_sb_json_bool(sb, tel.oom_fallback_triggered);
    opti_sb_append(sb, ",\"fg_oom_disabled\":");
    opti_sb_json_bool(sb, tel.fg_oom_disabled);
    opti_sb_append(sb, ",\"module_injected\":");
    opti_sb_json_bool(sb, tel.module_injected);
    opti_sb_append(sb, ",\"ps5vk_linked\":");
    opti_sb_json_bool(sb, tel.ps5vk_linked);
    opti_sb_append(sb, ",\"fsr3_ready\":");
    opti_sb_json_bool(sb, tel.fsr3_ready);
    opti_sb_append(sb, ",\"fsr31_sharp_ready\":");
    opti_sb_json_bool(sb, tel.fsr31_sharp_ready);
    opti_sb_append(sb, ",\"fsr4_full_ready\":");
    opti_sb_json_bool(sb, tel.fsr4_full_ready);
    opti_sb_append(sb, ",\"fg_ready\":");
    opti_sb_json_bool(sb, tel.fg_ready);
    opti_sb_append(sb, ",\"trampoline_active\":");
    opti_sb_json_bool(sb, tel.trampoline_active);
    opti_sb_append(sb, ",\"flip_pacer_active\":");
    opti_sb_json_bool(sb, tel.flip_pacer_active);
    opti_sb_append(sb, ",\"fg_buffers_registered\":");
    opti_sb_json_bool(sb, tel.fg_buffers_registered);
    opti_sb_appendf(sb, ",\"hdmi_120hz_state\":%u,\"set_flip_rate_hooked\":",
                    (unsigned int)tel.hdmi_120hz_state);
    opti_sb_json_bool(sb, tel.set_flip_rate_hooked);
    opti_sb_appendf(sb, ",\"display_refresh_hz\":%u,\"flip_rate_clamps\":%u,\"fg_scanout_width\":%u,\"fg_scanout_height\":%u,\"fg_pacer_detail\":",
                    (unsigned int)(tel.display_refresh_hz ? tel.display_refresh_hz : 60u),
                    (unsigned int)tel.flip_rate_clamps,
                    (unsigned int)tel.fg_scanout_width,
                    (unsigned int)tel.fg_scanout_height);
    tel.fg_pacer_detail[sizeof(tel.fg_pacer_detail) - 1u] = '\0';
    opti_sb_json_str(sb, tel.fg_pacer_detail);
    opti_sb_append(sb, ",\"fg_capture_source\":");
    opti_sb_json_str(sb, opti_fg_capture_source_name(tel.fg_capture_source));
    opti_sb_appendf(sb, ",\"fg_capture_source_num\":%u,\"fg_format_matched\":",
                    (unsigned int)tel.fg_capture_source);
    opti_sb_json_bool(sb, tel.fg_format_matched);
    opti_sb_append(sb, ",\"custom_ml_loaded\":");
    opti_sb_json_bool(sb, tel.custom_ml_loaded);
    opti_sb_append(sb, ",\"custom_ml_fp16_active\":");
    opti_sb_json_bool(sb, tel.custom_ml_fp16_active);
    opti_sb_appendf(sb, ",\"custom_ml_steps\":%u,\"custom_ml_vram_mib\":%u,\"custom_ml_detail\":",
                    (unsigned int)tel.custom_ml_steps,
                    (unsigned int)tel.custom_ml_vram_mib);
    tel.custom_ml_detail[sizeof(tel.custom_ml_detail) - 1u] = '\0';
    opti_sb_json_str(sb, tel.custom_ml_detail);
    opti_sb_append(sb, ",\"detected_engine\":");
    opti_sb_json_cstr_bounded(sb, ad ? ad->detected_engine : "",
                              sizeof(ad->detected_engine));
    opti_sb_append(sb, ",\"detected_upscaler\":");
    opti_sb_json_cstr_bounded(sb, ad ? ad->detected_upscaler : "",
                              sizeof(ad->detected_upscaler));
    opti_sb_append(sb, ",\"of_fg_active\":");
    opti_sb_json_bool(sb, ad ? (ad->of_fg_active != 0u) : 0);
    opti_sb_append(sb, ",\"degradation_reason\":");
    opti_sb_json_cstr_bounded(sb, ad ? ad->degradation_reason : "",
                              sizeof(ad->degradation_reason));
    free(ad);
    ad = NULL;
    opti_sb_appendf(sb, ",\"real_dispatches\":%llu,\"pm4_blocks_inserted\":%llu,\"fg_flips_presented\":%llu,\"inject_error\":%d,\"inject_detail\":",
                    (unsigned long long)(tel.real_dispatches ? tel.real_dispatches : tel.gpu.real_dispatches),
                    (unsigned long long)(tel.pm4_blocks_inserted ? tel.pm4_blocks_inserted : tel.gpu.pm4_blocks_inserted),
                    (unsigned long long)(tel.fg_flips_presented ? tel.fg_flips_presented : tel.gpu.fg_flips_presented),
                    (int)tel.inject_error);
    tel.inject_detail[sizeof(tel.inject_detail) - 1u] = '\0';
    opti_sb_json_str(sb, tel.inject_detail);
    opti_sb_appendf(sb, ",\"patches_applied\":%u,\"patches_skipped\":%u,",
                    (unsigned int)tel.patches_applied_count,
                    (unsigned int)tel.patches_skipped_count);

    /* Direct Memory object */
    opti_sb_appendf(sb, "\"dmem\":{\"total_bytes\":%llu,\"free_bytes\":%llu,\"reserved_bytes\":%llu,\"total_mib\":",
                    (unsigned long long)tel.dmem_total_bytes,
                    (unsigned long long)tel.dmem_free_bytes,
                    (unsigned long long)tel.dmem_reserved_bytes);
    opti_sb_json_float(sb, dmem_tot_mib, 1);
    opti_sb_append(sb, ",\"free_mib\":");
    opti_sb_json_float(sb, dmem_free_mib, 1);
    opti_sb_append(sb, ",\"reserved_mib\":");
    opti_sb_json_float(sb, dmem_res_mib, 1);
    opti_sb_append(sb, ",\"free_known\":");
    opti_sb_json_bool(sb, tel.dmem_free_known);
    opti_sb_append(sb, "},");

    /* GPU telemetry object */
    opti_sb_append(sb, "\"gpu\":{\"real_fps\":");
    opti_sb_json_float(sb, tel.gpu.real_fps, 2);
    opti_sb_append(sb, ",\"generated_fps\":");
    opti_sb_json_float(sb, tel.gpu.generated_fps, 2);
    opti_sb_append(sb, ",\"total_fps\":");
    opti_sb_json_float(sb, tel.gpu.total_fps, 2);
    opti_sb_append(sb, ",\"frame_time_ms\":");
    opti_sb_json_float(sb, tel.gpu.frame_time_ms, 2);
    opti_sb_appendf(sb, ",\"frame_intervals\":%u,\"fg_queue_depth\":%u",
                    (unsigned)tel.frame_intervals, (unsigned)tel.fg_queue_depth);
    if (tel.frame_intervals && tel.frame_p99_cs_ms) {
        opti_sb_append(sb, ",\"frame_p50_ms\":");
        opti_sb_json_float(sb, tel.frame_p50_cs_ms * 0.01f, 2);
        opti_sb_append(sb, ",\"frame_p95_ms\":");
        opti_sb_json_float(sb, tel.frame_p95_cs_ms * 0.01f, 2);
        opti_sb_append(sb, ",\"frame_p99_ms\":");
        opti_sb_json_float(sb, tel.frame_p99_cs_ms * 0.01f, 2);
        opti_sb_append(sb, ",\"low_1pct_fps\":");
        opti_sb_json_float(sb, 100000.0f / tel.frame_p99_cs_ms, 2);
        opti_sb_appendf(sb, ",\"frames_over_33ms\":%u", (unsigned)tel.frame_slow_count);
    }
    opti_sb_append(sb, ",\"upscaler_gpu_ms\":");
    opti_sb_json_float(sb, tel.gpu.upscaler_gpu_ms, 3);
    opti_sb_append(sb, ",\"original_upscaler_gpu_ms\":");
    opti_sb_json_float(sb, tel.gpu.original_upscaler_gpu_ms, 3);
    opti_sb_append(sb, ",\"rcas_gpu_ms\":");
    opti_sb_json_float(sb, tel.gpu.rcas_gpu_ms, 3);
    opti_sb_append(sb, ",\"fg_gpu_ms\":");
    opti_sb_json_float(sb, tel.gpu.fg_gpu_ms, 3);
    opti_sb_appendf(sb, ",\"frames_processed\":%llu,\"frames_generated\":%llu,"
                        "\"frames_fg_skipped_cut\":%llu,\"frames_skipped_original\":%llu,"
                        "\"frames_refused_pm4\":%llu,\"frames_missed_ring\":%llu,"
                        "\"history_resets\":%llu,\"vram_used_bytes\":%llu,\"vram_used_mib\":",
                    (unsigned long long)tel.gpu.frames_processed,
                    (unsigned long long)tel.gpu.frames_generated,
                    (unsigned long long)tel.gpu.frames_fg_skipped_cut,
                    (unsigned long long)tel.gpu.frames_skipped_original,
                    (unsigned long long)tel.gpu.frames_refused_pm4,
                    (unsigned long long)tel.gpu.frames_missed_ring,
                    (unsigned long long)tel.gpu.history_resets,
                    (unsigned long long)tel.gpu.vram_used_bytes);
    opti_sb_json_float(sb, vram_mib, 1);
    opti_sb_appendf(sb, ",\"pm4_words_last_block\":%llu,\"pm4_blocks_inserted\":%llu,\"real_dispatches\":%llu,\"fg_flips_presented\":%llu},",
                    (unsigned long long)tel.gpu.pm4_words_last_block,
                    (unsigned long long)(tel.gpu.pm4_blocks_inserted ? tel.gpu.pm4_blocks_inserted : tel.pm4_blocks_inserted),
                    (unsigned long long)tel.gpu.real_dispatches,
                    (unsigned long long)(tel.gpu.fg_flips_presented ? tel.gpu.fg_flips_presented : tel.fg_flips_presented));

    /* DRS object */
    opti_sb_append(sb, "\"drs\":{\"supported\":");
    opti_sb_json_bool(sb, tel.drs.supported);
    opti_sb_append(sb, ",\"mip_bias_supported\":");
    opti_sb_json_bool(sb, tel.drs.mip_bias_supported == 1u);
    opti_sb_append(sb, ",\"mip_bias_applied\":");
    opti_sb_json_bool(sb, tel.drs.mip_bias_applied == 1u);
    opti_sb_append(sb, ",\"active\":");
    opti_sb_json_bool(sb, tel.drs.active);
    opti_sb_append(sb, ",\"current_screen_pct\":");
    opti_sb_json_float(sb, tel.drs.current_screen_pct, 2);
    opti_sb_append(sb, ",\"min_screen_pct\":");
    opti_sb_json_float(sb, tel.drs.min_screen_pct, 2);
    opti_sb_append(sb, ",\"max_screen_pct\":");
    opti_sb_json_float(sb, tel.drs.max_screen_pct, 2);
    opti_sb_appendf(sb, ",\"target_render_w\":%u,\"target_render_h\":%u}}",
                    (unsigned int)tel.drs.target_render_w,
                    (unsigned int)tel.drs.target_render_h);
    return 0;
}

int opti_json_serialize_status(const OptiSharedState *shm,
                               uint16_t               http_port,
                               char                  *out,
                               size_t                 out_cap) {
    OptiStrBuf sb;
    int        rc;
    if (!out || out_cap == 0u) {
        return -1;
    }
    opti_sb_init(&sb, 2048u);
    if (opti_append_status_json(&sb, shm, http_port, 1) != 0) {
        opti_sb_free(&sb);
        return -1;
    }
    rc = opti_sb_copy_out(&sb, out, out_cap);
    opti_sb_free(&sb);
    return rc;
}

static void opti_build_probe_ini(OptiStrBuf            *ini,
                                 const OptiProbeResult *probe,
                                 const char            *active_title_id,
                                 const char            *active_game_name) {
    char *buf = (char *)malloc(8192u);
    if (buf) {
        int n = opti_probe_generate_ini(probe, active_title_id, active_game_name, buf, 8192u);
        if (n > 0) {
            opti_sb_append_n(ini, buf, (size_t)n);
            free(buf);
            return;
        }
        free(buf);
    }
    /* Minimal fallback if out of memory or buffer too small */
    opti_sb_append(ini, "# Prism5 Auto-Probe INI fallback\n[profile]\nid = ppsa00000\n");
}

static void opti_append_probe_json(OptiStrBuf            *sb,
                                   const OptiProbeResult *probe,
                                   const char            *active_title_id,
                                   const char            *active_game_name,
                                   int                    include_ok) {
    uint32_t   count = probe->candidate_count;
    uint32_t   i;
    OptiStrBuf ini;
    char       eng_buf[sizeof(probe->detected_engine)];

    if (count > OPTI_PROBE_MAX_CANDIDATES) {
        count = OPTI_PROBE_MAX_CANDIDATES;
    }
    memcpy(eng_buf, probe->detected_engine, sizeof(eng_buf));
    eng_buf[sizeof(eng_buf) - 1u] = '\0';

    opti_sb_append_char(sb, '{');
    if (include_ok) {
        opti_sb_append(sb, "\"ok\":true,");
    }
    opti_sb_append(sb, "\"status\":");
    opti_sb_json_str(sb, opti_probe_status_name(probe->status));
    opti_sb_appendf(sb, ",\"status_num\":%u,\"total_submits\":%u,\"total_dispatches\":%u,\"total_tables\":%u,",
                    (unsigned int)probe->status,
                    (unsigned int)probe->total_submits,
                    (unsigned int)probe->total_dispatches,
                    (unsigned int)probe->total_tables);
    opti_sb_append(sb, "\"detected_pssr\":");
    opti_sb_json_bool(sb, probe->detected_pssr);
    opti_sb_append(sb, ",\"detected_fsr2\":");
    opti_sb_json_bool(sb, probe->detected_fsr2);
    opti_sb_append(sb, ",\"detected_ue\":");
    opti_sb_json_bool(sb, probe->detected_ue);
    opti_sb_append(sb, ",\"truncated\":");
    opti_sb_json_bool(sb, probe->truncated);
    opti_sb_appendf(sb, ",\"detected_render_w\":%u,\"detected_render_h\":%u,"
                        "\"detected_output_w\":%u,\"detected_output_h\":%u,\"detected_engine\":",
                    (unsigned int)probe->detected_render_w,
                    (unsigned int)probe->detected_render_h,
                    (unsigned int)probe->detected_output_w,
                    (unsigned int)probe->detected_output_h);
    opti_sb_json_str(sb, eng_buf);
    opti_sb_append(sb, ",\"suggested_adapter\":");
    opti_sb_json_str(sb, probe->suggested_adapter);
    opti_sb_append(sb, ",\"summary\":");
    opti_sb_json_str(sb, probe->summary);
    opti_sb_append(sb, ",\"candidates\":[");

    for (i = 0u; i < count; ++i) {
        const OptiProbeCandidate *c = &probe->candidates[i];
        uint64_t                  base = opti_tsharp_base_addr(c->desc.words);
        int                       w;
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_appendf(sb, "{\"index\":%u,\"role\":", (unsigned int)i);
        opti_sb_json_str(sb, opti_probe_role_name(c->inferred_role));
        opti_sb_appendf(sb, ",\"role_num\":%u,\"width\":%u,\"height\":%u,\"format\":%u,\"format_hex\":\"0x%03x\","
                            "\"swizzle_mode\":%u,\"base_addr\":\"0x%016llx\",\"desc_addr\":\"0x%016llx\",\"use_count\":%u,\"confidence\":",
                        (unsigned int)c->inferred_role,
                        (unsigned int)c->width, (unsigned int)c->height,
                        (unsigned int)c->data_format, (unsigned int)c->data_format,
                        (unsigned int)c->swizzle_mode,
                        (unsigned long long)base,
                        (unsigned long long)c->desc.desc_addr,
                        (unsigned int)c->use_count);
        opti_sb_json_float(sb, c->confidence, 3);
        opti_sb_append(sb, ",\"words\":[");
        for (w = 0; w < 8; ++w) {
            opti_sb_appendf(sb, "%s\"0x%08x\"", w ? "," : "", (unsigned int)c->desc.words[w]);
        }
        opti_sb_append(sb, "]}");
    }
    opti_sb_append(sb, "],\"generated_ini\":");
    opti_sb_init(&ini, 512u);
    if (probe->status == OPTI_PROBE_DONE || count > 0u) {
        opti_build_probe_ini(&ini, probe, active_title_id, active_game_name);
        opti_sb_json_str_n(sb, ini.data ? ini.data : "", ini.len);
    } else {
        opti_sb_json_str(sb, "");
    }
    opti_sb_free(&ini);
    opti_sb_append_char(sb, '}');
}

int opti_json_serialize_probe(const OptiProbeResult *probe,
                              const char            *active_title_id,
                              char                  *out,
                              size_t                 out_cap) {
    OptiStrBuf sb;
    int        rc;
    if (!probe || !out || out_cap == 0u) {
        return -1;
    }
    opti_sb_init(&sb, 2048u);
    opti_append_probe_json(&sb, probe, active_title_id, NULL, 1);
    rc = opti_sb_copy_out(&sb, out, out_cap);
    opti_sb_free(&sb);
    return rc;
}

/* =========================================================================
 * Strict Config Update Deserialization & Bounds Clamping
 * ========================================================================= */
typedef struct OptiCfgParseCtx {
    OptiConfig cfg;
    int        clamped;
    int        reset_history;
    int        has_custom_backend_id;
    int        has_expected_title_id;
    char       expected_title_id[32];
    int        has_expected_generation;
    uint32_t   expected_generation;
} OptiCfgParseCtx;

static int opti_expect_bool(OptiJsonType type, int bval, double nval, uint8_t *out,
                            const char *key, char *err, size_t err_cap) {
    if (type == OPTI_JT_BOOL) {
        *out = bval ? 1u : 0u;
        return 0;
    }
    if (type == OPTI_JT_NUMBER && (nval == 0.0 || nval == 1.0)) {
        *out = (nval != 0.0) ? 1u : 0u;
        return 0;
    }
    snprintf(err, err_cap, "field '%.64s' must be a boolean", key);
    return -1;
}

static int opti_expect_float(OptiJsonType type, double nval, float *out,
                             const char *key, char *err, size_t err_cap) {
    if (type != OPTI_JT_NUMBER || !isfinite(nval)) {
        snprintf(err, err_cap, "field '%.64s' must be a finite number", key);
        return -1;
    }
    *out = (float)nval;
    return 0;
}

static int opti_expect_u32_clamped(OptiJsonType type, double nval, uint32_t lo, uint32_t hi,
                                   uint32_t *out, int *clamped,
                                   const char *key, char *err, size_t err_cap) {
    if (type != OPTI_JT_NUMBER || !isfinite(nval)) {
        snprintf(err, err_cap, "field '%.64s' must be a number", key);
        return -1;
    }
    if (nval < (double)lo) {
        *out     = lo;
        *clamped = 1;
    } else if (nval > (double)hi) {
        *out     = hi;
        *clamped = 1;
    } else {
        *out = (uint32_t)nval;
    }
    return 0;
}

static int opti_parse_upscaler_val(OptiJsonType type, double nval, const char *sval,
                                   uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval >= (double)OPTI_UPSCALER_COUNT || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid upscaler enum index");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "off") || opti_ascii_ieq(sval, "none"))            { *out = OPTI_UPSCALER_OFF;        return 0; }
        if (opti_ascii_ieq(sval, "fsr31") || opti_ascii_ieq(sval, "fsr 3.1") || opti_ascii_ieq(sval, "fsr3")) { *out = OPTI_UPSCALER_FSR31; return 0; }
        if (opti_ascii_ieq(sval, "fsr31_sharp") || opti_ascii_ieq(sval, "fsr31-sharp")) { *out = OPTI_UPSCALER_FSR31_SHARP; return 0; }
        if (opti_ascii_ieq(sval, "fsr4_full") || opti_ascii_ieq(sval, "fsr4")) { *out = OPTI_UPSCALER_FSR4_FULL; return 0; }
        if (opti_ascii_ieq(sval, "pssr"))                                           { *out = OPTI_UPSCALER_PSSR;       return 0; }
        if (opti_ascii_ieq(sval, "custom_ml") || opti_ascii_ieq(sval, "custom ml")) { *out = OPTI_UPSCALER_CUSTOM_ML;  return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported upscaler value");
    return -1;
}

static int opti_parse_quality_val(OptiJsonType type, double nval, const char *sval,
                                  uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval >= (double)OPTI_QUALITY_COUNT || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid quality_preset index");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "native_aa") || opti_ascii_ieq(sval, "native"))       { *out = OPTI_QUALITY_NATIVE_AA;     return 0; }
        if (opti_ascii_ieq(sval, "ultra_quality"))                                      { *out = OPTI_QUALITY_ULTRA_QUALITY; return 0; }
        if (opti_ascii_ieq(sval, "quality"))                                            { *out = OPTI_QUALITY_QUALITY;       return 0; }
        if (opti_ascii_ieq(sval, "balanced"))                                           { *out = OPTI_QUALITY_BALANCED;      return 0; }
        if (opti_ascii_ieq(sval, "performance") || opti_ascii_ieq(sval, "perf"))       { *out = OPTI_QUALITY_PERFORMANCE;   return 0; }
        if (opti_ascii_ieq(sval, "ultra_perf") || opti_ascii_ieq(sval, "ultra_performance")) { *out = OPTI_QUALITY_ULTRA_PERF; return 0; }
        if (opti_ascii_ieq(sval, "custom_drs") || opti_ascii_ieq(sval, "custom"))      { *out = OPTI_QUALITY_CUSTOM_DRS;    return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported quality_preset value");
    return -1;
}

static int opti_parse_fg_mode_val(OptiJsonType type, double nval, const char *sval,
                                  uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval >= (double)OPTI_FG_COUNT || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid fg_mode index");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "off") || opti_ascii_ieq(sval, "none")) { *out = OPTI_FG_OFF;    return 0; }
        if (opti_ascii_ieq(sval, "fsr3_fg") || opti_ascii_ieq(sval, "fsr3") || opti_ascii_ieq(sval, "fsr 3.1 fg")) { *out = OPTI_FG_FSR3; return 0; }
        if (opti_ascii_ieq(sval, "motion"))                              { *out = OPTI_FG_MOTION; return 0; }
        if (opti_ascii_ieq(sval, "lsfg4") || opti_ascii_ieq(sval, "lsfg")) { *out = OPTI_FG_LSFG; return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported fg_mode value");
    return -1;
}

static int opti_parse_jitter_val(OptiJsonType type, double nval, const char *sval,
                                 uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval > (double)OPTI_JITTER_NEG_XY || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid jitter_sign value");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "game"))   { *out = OPTI_JITTER_GAME;   return 0; }
        if (opti_ascii_ieq(sval, "neg_x"))  { *out = OPTI_JITTER_NEG_X;  return 0; }
        if (opti_ascii_ieq(sval, "neg_y"))  { *out = OPTI_JITTER_NEG_Y;  return 0; }
        if (opti_ascii_ieq(sval, "neg_xy")) { *out = OPTI_JITTER_NEG_XY; return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported jitter_sign value");
    return -1;
}

static int opti_parse_exposure_val(OptiJsonType type, double nval, const char *sval,
                                   uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval > (double)OPTI_EXPOSURE_FIXED || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid exposure_mode value");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "auto_smooth")) { *out = OPTI_EXPOSURE_AUTO_SMOOTH; return 0; }
        if (opti_ascii_ieq(sval, "auto_step"))   { *out = OPTI_EXPOSURE_AUTO_STEP;   return 0; }
        if (opti_ascii_ieq(sval, "game"))        { *out = OPTI_EXPOSURE_GAME;        return 0; }
        if (opti_ascii_ieq(sval, "fixed"))       { *out = OPTI_EXPOSURE_FIXED;       return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported exposure_mode value");
    return -1;
}

static int opti_parse_mem_diet_val(OptiJsonType type, double nval, const char *sval,
                                   uint32_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval > (double)OPTI_MEM_DIET_OFF || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid mem_diet_mode value");
            return -1;
        }
        *out = (uint32_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "auto")) { *out = OPTI_MEM_DIET_AUTO; return 0; }
        if (opti_ascii_ieq(sval, "on"))   { *out = OPTI_MEM_DIET_ON;   return 0; }
        if (opti_ascii_ieq(sval, "off"))  { *out = OPTI_MEM_DIET_OFF;  return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported mem_diet_mode value");
    return -1;
}

static int opti_parse_log_level_val(OptiJsonType type, double nval, const char *sval,
                                    uint8_t *out, char *err, size_t err_cap) {
    if (type == OPTI_JT_NUMBER) {
        if (nval < 0.0 || nval > (double)OPTI_LOG_DEBUG || floor(nval) != nval) {
            opti_copy_str(err, err_cap, "invalid log_level value");
            return -1;
        }
        *out = (uint8_t)nval;
        return 0;
    }
    if (type == OPTI_JT_STRING) {
        if (opti_ascii_ieq(sval, "error")) { *out = OPTI_LOG_ERROR; return 0; }
        if (opti_ascii_ieq(sval, "warn"))  { *out = OPTI_LOG_WARN;  return 0; }
        if (opti_ascii_ieq(sval, "info"))  { *out = OPTI_LOG_INFO;  return 0; }
        if (opti_ascii_ieq(sval, "debug")) { *out = OPTI_LOG_DEBUG; return 0; }
    }
    opti_copy_str(err, err_cap, "unsupported log_level value");
    return -1;
}

static int opti_cfg_kv_apply(void        *user,
                             const char  *key,
                             OptiJsonType type,
                             int          bval,
                             double       nval,
                             const char  *sval,
                             size_t       slen,
                             char        *err,
                             size_t       err_cap) {
    OptiCfgParseCtx *ctx = (OptiCfgParseCtx *)user;
    OptiConfig      *c   = &ctx->cfg;
    uint8_t          flag = 0u;
    uint32_t         u32  = 0u;

    (void)slen;

    if (strcmp(key, "upscaler") == 0) {
        if (type == OPTI_JT_STRING) {
            if (opti_ascii_ieq(sval, "dlss_e")) {
                c->upscaler = OPTI_UPSCALER_CUSTOM_ML;
                if (!ctx->has_custom_backend_id) {
                    opti_copy_str(c->custom_backend_id, sizeof(c->custom_backend_id), "dlss_e");
                }
                return 0;
            }
            if (opti_ascii_ieq(sval, "dlss_k")) {
                c->upscaler = OPTI_UPSCALER_CUSTOM_ML;
                if (!ctx->has_custom_backend_id) {
                    opti_copy_str(c->custom_backend_id, sizeof(c->custom_backend_id), "dlss_k");
                }
                return 0;
            }
            if (opti_ascii_ieq(sval, "dlss")) {
                c->upscaler = OPTI_UPSCALER_CUSTOM_ML;
                if (!ctx->has_custom_backend_id &&
                    !opti_ascii_ieq(c->custom_backend_id, "dlss_e") &&
                    !opti_ascii_ieq(c->custom_backend_id, "dlss_k")) {
                    opti_copy_str(c->custom_backend_id, sizeof(c->custom_backend_id), "dlss_e");
                }
                return 0;
            }
        }
        return opti_parse_upscaler_val(type, nval, sval, &c->upscaler, err, err_cap);
    }
    if (strcmp(key, "quality_preset") == 0) {
        return opti_parse_quality_val(type, nval, sval, &c->quality_preset, err, err_cap);
    }
    if (strcmp(key, "output_width") == 0) {
        return opti_expect_u32_clamped(type, nval, 0u, 7680u, &c->output_width, &ctx->clamped, key, err, err_cap);
    }
    if (strcmp(key, "output_height") == 0) {
        return opti_expect_u32_clamped(type, nval, 0u, 4320u, &c->output_height, &ctx->clamped, key, err, err_cap);
    }
    if (strcmp(key, "drs_override_enabled") == 0) {
        return opti_expect_bool(type, bval, nval, &c->drs_override_enabled, key, err, err_cap);
    }
    if (strcmp(key, "drs_min_pct") == 0) {
        return opti_expect_float(type, nval, &c->drs_min_pct, key, err, err_cap);
    }
    if (strcmp(key, "drs_max_pct") == 0) {
        return opti_expect_float(type, nval, &c->drs_max_pct, key, err, err_cap);
    }
    if (strcmp(key, "render_scale_pct") == 0) {
        return opti_expect_float(type, nval, &c->render_scale_pct, key, err, err_cap);
    }
    if (strcmp(key, "rcas_enabled") == 0) {
        return opti_expect_bool(type, bval, nval, &c->rcas_enabled, key, err, err_cap);
    }
    if (strcmp(key, "rcas_sharpness") == 0) {
        return opti_expect_float(type, nval, &c->rcas_sharpness, key, err, err_cap);
    }
    if (strcmp(key, "color_grade_enabled") == 0) {
        return opti_expect_bool(type, bval, nval, &c->color_grade_enabled, key, err, err_cap);
    }
    if (strcmp(key, "contrast") == 0) {
        return opti_expect_float(type, nval, &c->contrast, key, err, err_cap);
    }
    if (strcmp(key, "saturation") == 0) {
        return opti_expect_float(type, nval, &c->saturation, key, err, err_cap);
    }
    if (strcmp(key, "fg_mode") == 0) {
        return opti_parse_fg_mode_val(type, nval, sval, &c->fg_mode, err, err_cap);
    }
    if (strcmp(key, "fg_multiplier") == 0) {
        if (type == OPTI_JT_STRING) {
            if (opti_ascii_ieq(sval, "x2") || strcmp(sval, "2") == 0) { c->fg_multiplier = OPTI_FG_MULT_X2; return 0; }
            if (opti_ascii_ieq(sval, "x3") || strcmp(sval, "3") == 0) { c->fg_multiplier = OPTI_FG_MULT_X3; return 0; }
            opti_copy_str(err, err_cap, "fg_multiplier must be 2/3 or x2/x3");
            return -1;
        }
        if (type == OPTI_JT_NUMBER && isfinite(nval)) {
            if (nval == 2.0) { c->fg_multiplier = OPTI_FG_MULT_X2; return 0; }
            if (nval == 3.0) { c->fg_multiplier = OPTI_FG_MULT_X3; return 0; }
            c->fg_multiplier = (nval >= 2.5) ? OPTI_FG_MULT_X3 : OPTI_FG_MULT_X2;
            ctx->clamped     = 1;
            return 0;
        }
        opti_copy_str(err, err_cap, "fg_multiplier must be a number");
        return -1;
    }
    if (strcmp(key, "fg_hud_protect") == 0) {
        return opti_expect_bool(type, bval, nval, &c->fg_hud_protect, key, err, err_cap);
    }
    if (strcmp(key, "fg_antilag") == 0) {
        return opti_expect_bool(type, bval, nval, &c->fg_antilag, key, err, err_cap);
    }
    if (strcmp(key, "gta_hud_detail") == 0) {
        return opti_expect_bool(type, bval, nval, &c->gta_hud_detail, key, err, err_cap);
    }
    if (strcmp(key, "reconstruct_1800") == 0) {
        return opti_expect_bool(type, bval, nval, &c->reconstruct_1800, key, err, err_cap);
    }
    if (strcmp(key, "adaptive_fg") == 0) {
        return opti_expect_bool(type, bval, nval, &c->adaptive_fg, key, err, err_cap);
    }
    if (strcmp(key, "fsr_int8_optimized") == 0) {
        return opti_expect_bool(type, bval, nval, &c->fsr_int8_optimized, key, err, err_cap);
    }
    if (strcmp(key, "fg_low_latency") == 0) {
        return opti_expect_bool(type, bval, nval, &c->fg_low_latency, key, err, err_cap);
    }
    if (strcmp(key, "gta_low_latency") == 0) {
        return opti_expect_bool(type, bval, nval, &c->gta_low_latency, key, err, err_cap);
    }
    if (strcmp(key, "fg_auto_disable_oom") == 0) {
        return opti_expect_bool(type, bval, nval, &c->fg_auto_disable_oom, key, err, err_cap);
    }
    if (strcmp(key, "force_120hz") == 0) {
        return opti_expect_bool(type, bval, nval, &c->force_120hz, key, err, err_cap);
    }
    if (strcmp(key, "skip_original_upscaler") == 0) {
        return opti_expect_bool(type, bval, nval, &c->skip_original_upscaler, key, err, err_cap);
    }
    if (strcmp(key, "gpu_timestamps_enabled") == 0) {
        return opti_expect_bool(type, bval, nval, &c->gpu_timestamps_enabled, key, err, err_cap);
    }
    if (strcmp(key, "preserve_output_alpha") == 0) {
        return opti_expect_bool(type, bval, nval, &c->preserve_output_alpha, key, err, err_cap);
    }
    if (strcmp(key, "split_compare_pct") == 0) {
        if (opti_expect_u32_clamped(type, nval, 0u, 99u, &u32, &ctx->clamped, key, err, err_cap) != 0) {
            return -1;
        }
        c->split_compare_pct = (uint8_t)u32;
        return 0;
    }
    if (strcmp(key, "jitter_sign") == 0) {
        return opti_parse_jitter_val(type, nval, sval, &c->jitter_sign, err, err_cap);
    }
    if (strcmp(key, "jitter_flip_x") == 0) {
        if (opti_expect_bool(type, bval, nval, &flag, key, err, err_cap) != 0) return -1;
        c->jitter_sign = flag ? (c->jitter_sign | 1u) : (c->jitter_sign & ~1u);
        return 0;
    }
    if (strcmp(key, "jitter_flip_y") == 0) {
        if (opti_expect_bool(type, bval, nval, &flag, key, err, err_cap) != 0) return -1;
        c->jitter_sign = flag ? (c->jitter_sign | 2u) : (c->jitter_sign & ~2u);
        return 0;
    }
    if (strcmp(key, "mv_scale_x") == 0) {
        return opti_expect_float(type, nval, &c->mv_scale_x, key, err, err_cap);
    }
    if (strcmp(key, "mv_scale_y") == 0) {
        return opti_expect_float(type, nval, &c->mv_scale_y, key, err, err_cap);
    }
    if (strcmp(key, "depth_inverted") == 0) {
        return opti_expect_bool(type, bval, nval, &c->depth_inverted, key, err, err_cap);
    }
    if (strcmp(key, "mv_jittered") == 0) {
        return opti_expect_bool(type, bval, nval, &c->mv_jittered, key, err, err_cap);
    }
    if (strcmp(key, "mv_display_res") == 0) {
        return opti_expect_bool(type, bval, nval, &c->mv_display_res, key, err, err_cap);
    }
    if (strcmp(key, "exposure_mode") == 0) {
        return opti_parse_exposure_val(type, nval, sval, &c->exposure_mode, err, err_cap);
    }
    if (strcmp(key, "exposure_bias") == 0) {
        return opti_expect_float(type, nval, &c->exposure_bias, key, err, err_cap);
    }
    if (strcmp(key, "reactive_scale") == 0) {
        return opti_expect_float(type, nval, &c->reactive_scale, key, err, err_cap);
    }
    if (strcmp(key, "mip_lod_bias_offset") == 0) {
        return opti_expect_float(type, nval, &c->mip_lod_bias_offset, key, err, err_cap);
    }
    if (strcmp(key, "mem_diet_mode") == 0) {
        return opti_parse_mem_diet_val(type, nval, sval, &c->mem_diet_mode, err, err_cap);
    }
    if (strcmp(key, "rest_mode_auto_pause") == 0) {
        return opti_expect_bool(type, bval, nval, &c->rest_mode_auto_pause, key, err, err_cap);
    }
    if (strcmp(key, "auto_launch") == 0) {
        return opti_expect_bool(type, bval, nval, &c->auto_launch, key, err, err_cap);
    }
    if (strcmp(key, "oom_fallback_passthrough") == 0) {
        return opti_expect_bool(type, bval, nval, &c->oom_fallback_passthrough, key, err, err_cap);
    }
    if (strcmp(key, "enable_game_patches") == 0) {
        return opti_expect_bool(type, bval, nval, &c->enable_game_patches, key, err, err_cap);
    }
    if (strcmp(key, "http_port") == 0) {
        if (opti_expect_u32_clamped(type, nval, 1024u, 65535u, &u32, &ctx->clamped, key, err, err_cap) != 0) {
            return -1;
        }
        c->http_port = (uint16_t)u32;
        return 0;
    }
    if (strcmp(key, "http_lan_enabled") == 0) {
        return opti_expect_bool(type, bval, nval, &c->http_lan_enabled, key, err, err_cap);
    }
    if (strcmp(key, "log_level") == 0) {
        return opti_parse_log_level_val(type, nval, sval, &c->log_level, err, err_cap);
    }
    if (strcmp(key, "custom_backend_id") == 0) {
        if (type != OPTI_JT_STRING) {
            opti_copy_str(err, err_cap, "custom_backend_id must be a string");
            return -1;
        }
        if (!opti_validate_backend_id(sval)) {
            opti_copy_str(err, err_cap, "custom_backend_id contains invalid path or special chars");
            return -1;
        }
        opti_copy_str(c->custom_backend_id, sizeof(c->custom_backend_id), sval);
        ctx->has_custom_backend_id = 1;
        return 0;
    }
    if (strcmp(key, "reset_history") == 0) {
        if (opti_expect_bool(type, bval, nval, &flag, key, err, err_cap) != 0) return -1;
        ctx->reset_history = flag ? 1 : 0;
        return 0;
    }
    if (strcmp(key, "expected_title_id") == 0) {
        if (type != OPTI_JT_STRING) {
            opti_copy_str(err, err_cap, "expected_title_id must be a string");
            return -1;
        }
        opti_copy_str(ctx->expected_title_id, sizeof(ctx->expected_title_id), sval);
        ctx->has_expected_title_id = 1;
        return 0;
    }
    if (strcmp(key, "expected_generation") == 0) {
        if (type != OPTI_JT_NUMBER || !isfinite(nval) || nval < 0.0 ||
            nval > 4294967295.0 || (double)(uint32_t)nval != nval) {
            opti_copy_str(err, err_cap, "expected_generation must be an unsigned integer");
            return -1;
        }
        ctx->expected_generation     = (uint32_t)nval;
        ctx->has_expected_generation = 1;
        return 0;
    }
    /* Ignore read-only echoed fields from GET /api/config */
    return 0;
}

static int opti_json_parse_config_update_ctx(const char      *json,
                                             size_t           json_len,
                                             OptiConfig      *cfg_in_out,
                                             int              motion_allowed,
                                             OptiCfgParseCtx *ctx_out,
                                             char            *err_buf,
                                             size_t           err_cap) {
    OptiCfgParseCtx ctx;
    OptiConfig      before_clamp;

    if (!cfg_in_out) {
        opti_copy_str(err_buf, err_cap, "null config pointer");
        return -1;
    }
    memset(&ctx, 0, sizeof(ctx));
    ctx.cfg = *cfg_in_out;

    if (opti_json_iterate_object(json, json_len, opti_cfg_kv_apply, &ctx, err_buf, err_cap) != 0) {
        return -1;
    }

    if (!motion_allowed && ctx.cfg.fg_mode == (uint32_t)OPTI_FG_MOTION) {
        ctx.cfg.fg_mode = (uint32_t)OPTI_FG_FSR3;
    }

    before_clamp = ctx.cfg;
    opti_config_clamp(&ctx.cfg);
    if (memcmp(&before_clamp, &ctx.cfg, sizeof(OptiConfig)) != 0) {
        ctx.clamped = 1;
    }

    *cfg_in_out = ctx.cfg;
    if (ctx_out) {
        *ctx_out = ctx;
    }
    return 0;
}

static int opti_json_parse_config_update_ex(const char *json,
                                            size_t      json_len,
                                            OptiConfig *cfg_in_out,
                                            int         motion_allowed,
                                            int        *clamped_out,
                                            int        *reset_history_out,
                                            char       *err_buf,
                                            size_t      err_cap) {
    OptiCfgParseCtx ctx;
    if (opti_json_parse_config_update_ctx(json, json_len, cfg_in_out, motion_allowed,
                                          &ctx, err_buf, err_cap) != 0) {
        return -1;
    }
    if (clamped_out) {
        *clamped_out = ctx.clamped;
    }
    if (reset_history_out) {
        *reset_history_out = ctx.reset_history;
    }
    return 0;
}

int opti_json_parse_config_update(const char *json,
                                  size_t      json_len,
                                  OptiConfig *cfg_in_out,
                                  int        *clamped_out,
                                  int        *reset_history_out,
                                  char       *err_buf,
                                  size_t      err_cap) {
    return opti_json_parse_config_update_ex(json, json_len, cfg_in_out, 1,
                                            clamped_out, reset_history_out,
                                            err_buf, err_cap);
}

/* =========================================================================
 * Profile Upload JSON Parsing
 * ========================================================================= */
typedef struct OptiProfileUploadCtx {
    char       title_id[64];
    int        has_title_id;
    OptiStrBuf content;
    int        has_content;
} OptiProfileUploadCtx;

static int opti_profile_kv_apply(void        *user,
                                 const char  *key,
                                 OptiJsonType type,
                                 int          bval,
                                 double       nval,
                                 const char  *sval,
                                 size_t       slen,
                                 char        *err,
                                 size_t       err_cap) {
    OptiProfileUploadCtx *ctx = (OptiProfileUploadCtx *)user;
    (void)bval;
    (void)nval;
    if (strcmp(key, "title_id") == 0 || strcmp(key, "id") == 0) {
        if (type != OPTI_JT_STRING) {
            opti_copy_str(err, err_cap, "title_id must be a string");
            return -1;
        }
        opti_copy_str(ctx->title_id, sizeof(ctx->title_id), sval);
        ctx->has_title_id = 1;
        return 0;
    }
    if (strcmp(key, "content") == 0 || strcmp(key, "ini") == 0) {
        if (type != OPTI_JT_STRING) {
            opti_copy_str(err, err_cap, "content must be a string");
            return -1;
        }
        ctx->content.len = 0u;
        opti_sb_append_n(&ctx->content, sval, slen);
        if (ctx->content.err) {
            opti_copy_str(err, err_cap, "profile content allocation failed");
            return -1;
        }
        ctx->has_content = 1;
        return 0;
    }
    return 0;
}

/* =========================================================================
 * Server Struct & Connection State
 * ========================================================================= */
typedef struct OptiBackendUploadState {
    int     active;
    int     fd;
    int     keep_alive;
    int     is_manifest;
    int     is_spv;
    int     is_offsets;
    int     is_lut;
    size_t  expected_bytes;
    size_t  written_bytes;
    size_t  max_bytes;
    uint8_t spv_hdr[4];
    size_t  spv_hdr_len;
    uint8_t d4rk_hdr[16];
    size_t  d4rk_hdr_len;
    char    pack_id[64];
    char    filename[80];
    char    dst_path[448];
    char    tmp_path[464];
} OptiBackendUploadState;

typedef struct OptiHttpConn {
    int                    fd;
    int                    active;
    int                    peer_loopback;
    int                    close_after_send;
    char                   peer[64];
    uint64_t               last_activity_ms;

    char                  *rx_buf;
    size_t                 rx_len;
    size_t                 rx_cap;

    char                  *tx_buf;
    size_t                 tx_len;
    size_t                 tx_sent;

    OptiBackendUploadState upload;
} OptiHttpConn;

struct OptiWebUiServer {
    OptiSharedState   *shm;
    OptiWebUiCallbacks callbacks;
    OptiWebUiIoOps     io;
    char               bind_addr[64];
    char               data_dir[256];
    char               profiles_dir[256];
    char               logs_dir[256];
    char               backends_dir[280];
    uint16_t           port;
    int                listen_fd;
    int                headless;
    int                has_thread;
    pthread_t          thread;
    volatile int       running;
    volatile int       stopping;
    volatile int       shutdown_requested;
    volatile int       last_err;
    int                listener_errors;
    int                poll_errors;
    int                eaddrinuse_errors;
    int                drain_ticks;
    int                last_logged_err;
    uint64_t           reopen_backoff_ms;
    uint64_t           next_reopen_ms;
    uint64_t           last_health_check_ms;
    OptiHttpConn       conns[OPTI_HTTP_MAX_CONNS];
};

/* =========================================================================
 * Response Builders
 * ========================================================================= */
void opti_http_response_free(OptiHttpResponse *res) {
    if (!res) {
        return;
    }
    if (res->body_owned && res->body) {
        free(res->body);
    }
    res->body       = NULL;
    res->body_len   = 0u;
    res->body_owned = 0;
}

static void opti_res_set_sb(OptiHttpResponse *res, int status, const char *ctype, OptiStrBuf *sb) {
    opti_http_response_free(res);
    if (sb->err || !sb->data) {
        opti_sb_free(sb);
        res->status       = 500;
        res->content_type = "application/json; charset=utf-8";
        res->body         = (char *)"{\"ok\":false,\"error\":\"internal buffer error\"}";
        res->body_len     = strlen(res->body);
        res->body_owned   = 0;
        return;
    }
    res->status       = status;
    res->content_type = ctype;
    res->body         = sb->data;
    res->body_len     = sb->len;
    res->body_owned   = 1;
    sb->data          = NULL;
    sb->len           = 0u;
    sb->cap           = 0u;
}

static void opti_res_json_error(OptiHttpResponse *res, int status, const char *msg) {
    OptiStrBuf sb;
    opti_sb_init(&sb, 192u);
    opti_sb_append(&sb, "{\"ok\":false,\"error\":");
    opti_sb_json_str(&sb, msg ? msg : "error");
    opti_sb_append_char(&sb, '}');
    opti_res_set_sb(res, status, "application/json; charset=utf-8", &sb);
}

static void opti_res_static(OptiHttpResponse      *res,
                            const OptiHttpRequest *req,
                            const char            *ctype,
                            const unsigned char   *data,
                            size_t                 len,
                            const char            *etag) {
    const char *inm = opti_http_header_get(req, "If-None-Match");
    opti_http_response_free(res);
    snprintf(res->extra_headers, sizeof(res->extra_headers),
             "Cache-Control: public, max-age=60\r\nETag: %.64s\r\n", etag);
    if (inm && strcmp(inm, etag) == 0) {
        res->status       = 304;
        res->content_type = ctype;
        res->body         = NULL;
        res->body_len     = 0u;
        res->body_owned   = 0;
        return;
    }
    res->status       = 200;
    res->content_type = ctype;
    res->body         = (char *)(uintptr_t)data;
    res->body_len     = len;
    res->body_owned   = 0;
}

/* =========================================================================
 * Profile File Helpers (Disk + Built-in)
 * ========================================================================= */
static char *opti_read_file_bounded(const char *path, size_t max_bytes, size_t *out_len) {
    FILE  *f = fopen(path, "rb");
    long   sz;
    char  *buf;
    size_t got;
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz < 0 || (size_t)sz > max_bytes) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) {
        *out_len = got;
    }
    return buf;
}

static void opti_ini_extract_key(const char *ini, size_t len, const char *key,
                                 char *out, size_t out_cap) {
    size_t klen = strlen(key);
    size_t pos  = 0u;
    out[0] = '\0';
    if (!ini || len == 0u) {
        return;
    }
    while (pos < len) {
        size_t line_start = pos;
        size_t line_end   = pos;
        size_t s;
        size_t eq;
        while (line_end < len && ini[line_end] != '\n') {
            ++line_end;
        }
        pos = (line_end < len) ? (line_end + 1u) : len;
        while (line_end > line_start && (ini[line_end - 1u] == '\r' || ini[line_end - 1u] == ' ' || ini[line_end - 1u] == '\t')) {
            --line_end;
        }
        s = line_start;
        while (s < line_end && (ini[s] == ' ' || ini[s] == '\t')) {
            ++s;
        }
        if (s >= line_end || ini[s] == '#' || ini[s] == ';' || ini[s] == '[') {
            continue;
        }
        eq = s;
        while (eq < line_end && ini[eq] != '=') {
            ++eq;
        }
        if (eq >= line_end) {
            continue;
        }
        {
            size_t kend = eq;
            size_t vs   = eq + 1u;
            size_t vlen;
            while (kend > s && (ini[kend - 1u] == ' ' || ini[kend - 1u] == '\t')) {
                --kend;
            }
            if (kend - s != klen || memcmp(ini + s, key, klen) != 0) {
                continue;
            }
            while (vs < line_end && (ini[vs] == ' ' || ini[vs] == '\t')) {
                ++vs;
            }
            vlen = line_end - vs;
            if (vlen >= out_cap) {
                vlen = out_cap - 1u;
            }
            memcpy(out, ini + vs, vlen);
            out[vlen] = '\0';
            return;
        }
    }
}

static void opti_strip_ini_suffix(const char *src, char *out, size_t cap) {
    size_t len;
    opti_copy_str(out, cap, src ? src : "");
    len = strlen(out);
    if (len > 4u && strcmp(out + len - 4u, ".ini") == 0) {
        out[len - 4u] = '\0';
    }
}

static void opti_append_profiles_array(OptiStrBuf *sb, OptiWebUiServer *srv, const char *active_profile_id) {
    OptiWebUiProfileEntry builtins[OPTI_MAX_BUILTIN_PROFILES];
    size_t                nbuiltin = 0u;
    size_t                i;
    int                   emitted  = 0;
    DIR                  *dir;

    if (srv->callbacks.list_builtin_profiles) {
        nbuiltin = srv->callbacks.list_builtin_profiles(
            srv->callbacks.user_data, builtins, OPTI_MAX_BUILTIN_PROFILES);
        if (nbuiltin > OPTI_MAX_BUILTIN_PROFILES) {
            nbuiltin = OPTI_MAX_BUILTIN_PROFILES;
        }
    }

    opti_sb_append_char(sb, '[');

    /* Built-in profiles (via callback if supplied, else embedded ELF profiles) */
    if (nbuiltin > 0u) {
        for (i = 0u; i < nbuiltin; ++i) {
            const OptiWebUiProfileEntry *e = &builtins[i];
            char                         stem_id[64];
            char                         ini_id[64];
            char                         name_buf[96];
            char                         tids_buf[96];
            char                         eng_buf[48];
            char                         pref_ad[32];
            char                         fb_ad[32];
            char                         notes_buf[256];
            int                          is_active;

            opti_strip_ini_suffix(e->id, stem_id, sizeof(stem_id));
            opti_ini_extract_key(e->ini_text, e->ini_len, "id", ini_id, sizeof(ini_id));
            opti_ini_extract_key(e->ini_text, e->ini_len, "game_name", name_buf, sizeof(name_buf));
            opti_ini_extract_key(e->ini_text, e->ini_len, "title_ids", tids_buf, sizeof(tids_buf));
            opti_ini_extract_key(e->ini_text, e->ini_len, "engine", eng_buf, sizeof(eng_buf));
            opti_ini_extract_key(e->ini_text, e->ini_len, "preferred_adapter", pref_ad, sizeof(pref_ad));
            opti_ini_extract_key(e->ini_text, e->ini_len, "fallback_adapter", fb_ad, sizeof(fb_ad));
            opti_ini_extract_key(e->ini_text, e->ini_len, "notes", notes_buf, sizeof(notes_buf));

            is_active = (active_profile_id && active_profile_id[0] &&
                         (strcmp(active_profile_id, stem_id) == 0 ||
                          (ini_id[0] && strcmp(active_profile_id, ini_id) == 0) ||
                          (e->id && strcmp(active_profile_id, e->id) == 0)));
            if (emitted++) {
                opti_sb_append_char(sb, ',');
            }
            opti_sb_append(sb, "{\"id\":");
            opti_sb_json_str(sb, stem_id[0] ? stem_id : (ini_id[0] ? ini_id : "builtin"));
            opti_sb_append(sb, ",\"game_name\":");
            opti_sb_json_str(sb, name_buf[0] ? name_buf : (e->game_name ? e->game_name : ""));
            opti_sb_append(sb, ",\"title_ids\":");
            opti_sb_json_str(sb, tids_buf[0] ? tids_buf : (e->title_ids ? e->title_ids : ""));
            opti_sb_append(sb, ",\"engine\":");
            opti_sb_json_str(sb, eng_buf[0] ? eng_buf : (e->engine ? e->engine : "Auto"));
            opti_sb_append(sb, ",\"preferred_adapter\":");
            opti_sb_json_str(sb, pref_ad[0] ? pref_ad : "auto");
            opti_sb_append(sb, ",\"fallback_adapter\":");
            opti_sb_json_str(sb, fb_ad[0] ? fb_ad : "dcb_probe");
            opti_sb_append(sb, ",\"notes\":");
            opti_sb_json_str(sb, notes_buf);
            opti_sb_append(sb, ",\"source\":\"builtin\",\"size_bytes\":");
            opti_sb_appendf(sb, "%llu,\"active\":", (unsigned long long)e->ini_len);
            opti_sb_json_bool(sb, is_active);
            opti_sb_append_char(sb, '}');
        }
    }
#ifdef OPTI_WEBUI_HAVE_EMBEDDED_PROFILES
    else {
        for (i = 0u; i < (size_t)OPTI_EMBEDDED_PROFILE_COUNT; ++i) {
            const OptiEmbeddedProfile *ep = &k_opti_embedded_profiles[i];
            char                       id_buf[64];
            char                       name_buf[96];
            char                       tids_buf[96];
            char                       eng_buf[48];
            char                       pref_ad[32];
            char                       fb_ad[32];
            char                       notes_buf[256];
            int                        is_active;

            opti_ini_extract_key(ep->ini_text, ep->ini_len, "id", id_buf, sizeof(id_buf));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "game_name", name_buf, sizeof(name_buf));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "title_ids", tids_buf, sizeof(tids_buf));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "engine", eng_buf, sizeof(eng_buf));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "preferred_adapter", pref_ad, sizeof(pref_ad));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "fallback_adapter", fb_ad, sizeof(fb_ad));
            opti_ini_extract_key(ep->ini_text, ep->ini_len, "notes", notes_buf, sizeof(notes_buf));
            if (!id_buf[0]) {
                opti_copy_str(id_buf, sizeof(id_buf), ep->title_hint ? ep->title_hint : "default");
            }
            is_active = (active_profile_id && active_profile_id[0] &&
                         (strcmp(active_profile_id, id_buf) == 0 ||
                          (ep->title_hint && strcmp(active_profile_id, ep->title_hint) == 0)));
            if (emitted++) {
                opti_sb_append_char(sb, ',');
            }
            opti_sb_append(sb, "{\"id\":");
            opti_sb_json_str(sb, ep->title_hint && strcmp(ep->title_hint, "*") != 0 ? ep->title_hint : id_buf);
            opti_sb_append(sb, ",\"game_name\":");
            opti_sb_json_str(sb, name_buf[0] ? name_buf : id_buf);
            opti_sb_append(sb, ",\"title_ids\":");
            opti_sb_json_str(sb, tids_buf[0] ? tids_buf : (ep->title_hint ? ep->title_hint : ""));
            opti_sb_append(sb, ",\"engine\":");
            opti_sb_json_str(sb, eng_buf[0] ? eng_buf : "Auto");
            opti_sb_append(sb, ",\"preferred_adapter\":");
            opti_sb_json_str(sb, pref_ad[0] ? pref_ad : "auto");
            opti_sb_append(sb, ",\"fallback_adapter\":");
            opti_sb_json_str(sb, fb_ad[0] ? fb_ad : "dcb_probe");
            opti_sb_append(sb, ",\"notes\":");
            opti_sb_json_str(sb, notes_buf);
            opti_sb_append(sb, ",\"source\":\"builtin\",\"size_bytes\":");
            opti_sb_appendf(sb, "%llu,\"active\":", (unsigned long long)ep->ini_len);
            opti_sb_json_bool(sb, is_active);
            opti_sb_append_char(sb, '}');
        }
    }
#endif

    /* Disk custom profiles under profiles_dir */
    dir = opendir(srv->profiles_dir);
    if (dir) {
        struct dirent *de;
        size_t         seen = 0u;
        while ((de = readdir(dir)) != NULL && seen < OPTI_MAX_DISK_PROFILES) {
            const char *name = de->d_name;
            size_t      nlen = strlen(name);
            char        stem[64];
            char        fullpath[512];
            struct stat st;
            int         is_active;

            if (nlen <= 4u || nlen - 4u >= sizeof(stem)) {
                continue;
            }
            if (strcmp(name + nlen - 4u, ".ini") != 0) {
                continue;
            }
            memcpy(stem, name, nlen - 4u);
            stem[nlen - 4u] = '\0';
            if (!opti_webui_validate_title_id(stem)) {
                continue;
            }
            if (opti_webui_safe_profile_path(srv->profiles_dir, stem, fullpath, sizeof(fullpath)) != 0) {
                continue;
            }
            if (stat(fullpath, &st) != 0 || !S_ISREG(st.st_mode)) {
                continue;
            }
            ++seen;
            is_active = (active_profile_id && active_profile_id[0] &&
                         strcmp(active_profile_id, stem) == 0);
            if (emitted++) {
                opti_sb_append_char(sb, ',');
            }
            opti_sb_append(sb, "{\"id\":");
            opti_sb_json_str(sb, stem);
            opti_sb_append(sb, ",\"game_name\":");
            opti_sb_json_str(sb, stem);
            opti_sb_append(sb, ",\"title_ids\":");
            opti_sb_json_str(sb, stem);
            opti_sb_append(sb, ",\"engine\":\"Custom INI\",\"preferred_adapter\":\"profile\","
                               "\"fallback_adapter\":\"dcb_probe\",\"notes\":\"\","
                               "\"source\":\"custom\",\"size_bytes\":");
            opti_sb_appendf(sb, "%llu,\"active\":", (unsigned long long)st.st_size);
            opti_sb_json_bool(sb, is_active);
            opti_sb_append_char(sb, '}');
        }
        closedir(dir);
    }

    opti_sb_append_char(sb, ']');
}

/* =========================================================================
 * REST API Route Handlers
 * ========================================================================= */
static void opti_handle_get_profiles(OptiWebUiServer        *srv,
                                     const OptiHttpRequest  *req,
                                     OptiHttpResponse       *res) {
    char id_q[64];
    if (opti_http_query_get(req->query, "id", id_q, sizeof(id_q))) {
        char       path[512];
        char      *disk_buf = NULL;
        size_t     disk_len = 0u;
        OptiStrBuf sb;

        /* Allow "*" strictly for read-only lookup of built-in fallback; otherwise validate strictly */
        if (strcmp(id_q, "*") != 0 && !opti_webui_validate_title_id(id_q)) {
            opti_res_json_error(res, 400, "invalid profile id");
            return;
        }
        if (strcmp(id_q, "*") != 0 &&
            opti_webui_safe_profile_path(srv->profiles_dir, id_q, path, sizeof(path)) == 0) {
            disk_buf = opti_read_file_bounded(path, OPTI_WEBUI_MAX_PROFILE_BYTES, &disk_len);
        }
        if (disk_buf) {
            opti_sb_init(&sb, disk_len + 128u);
            opti_sb_append(&sb, "{\"ok\":true,\"id\":");
            opti_sb_json_str(&sb, id_q);
            opti_sb_append(&sb, ",\"source\":\"custom\",\"content\":");
            opti_sb_json_str_n(&sb, disk_buf, disk_len);
            opti_sb_append_char(&sb, '}');
            free(disk_buf);
            opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
            return;
        }
        if (srv->callbacks.list_builtin_profiles) {
            OptiWebUiProfileEntry builtins[OPTI_MAX_BUILTIN_PROFILES];
            size_t n = srv->callbacks.list_builtin_profiles(
                srv->callbacks.user_data, builtins, OPTI_MAX_BUILTIN_PROFILES);
            size_t i;
            for (i = 0u; i < n && i < OPTI_MAX_BUILTIN_PROFILES; ++i) {
                char stem_id[64];
                char ini_id[64];
                opti_strip_ini_suffix(builtins[i].id, stem_id, sizeof(stem_id));
                opti_ini_extract_key(builtins[i].ini_text, builtins[i].ini_len,
                                     "id", ini_id, sizeof(ini_id));
                if ((builtins[i].id && strcmp(builtins[i].id, id_q) == 0) ||
                    (stem_id[0] && strcmp(stem_id, id_q) == 0) ||
                    (ini_id[0] && strcmp(ini_id, id_q) == 0) ||
                    (builtins[i].title_ids && strcmp(builtins[i].title_ids, id_q) == 0)) {
                    opti_sb_init(&sb, builtins[i].ini_len + 128u);
                    opti_sb_append(&sb, "{\"ok\":true,\"id\":");
                    opti_sb_json_str(&sb, stem_id[0] ? stem_id : id_q);
                    opti_sb_append(&sb, ",\"source\":\"builtin\",\"content\":");
                    opti_sb_json_str_n(&sb, builtins[i].ini_text ? builtins[i].ini_text : "",
                                       builtins[i].ini_len);
                    opti_sb_append_char(&sb, '}');
                    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
                    return;
                }
            }
        }
#ifdef OPTI_WEBUI_HAVE_EMBEDDED_PROFILES
        else {
            size_t i;
            for (i = 0u; i < (size_t)OPTI_EMBEDDED_PROFILE_COUNT; ++i) {
                const OptiEmbeddedProfile *ep = &k_opti_embedded_profiles[i];
                char                       id_buf[64];
                opti_ini_extract_key(ep->ini_text, ep->ini_len, "id", id_buf, sizeof(id_buf));
                if ((ep->title_hint && strcmp(ep->title_hint, id_q) == 0) ||
                    (id_buf[0] && strcmp(id_buf, id_q) == 0)) {
                    opti_sb_init(&sb, ep->ini_len + 128u);
                    opti_sb_append(&sb, "{\"ok\":true,\"id\":");
                    opti_sb_json_str(&sb, id_q);
                    opti_sb_append(&sb, ",\"source\":\"builtin\",\"content\":");
                    opti_sb_json_str_n(&sb, ep->ini_text ? ep->ini_text : "", ep->ini_len);
                    opti_sb_append_char(&sb, '}');
                    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
                    return;
                }
            }
        }
#endif
        opti_res_json_error(res, 404, "profile not found");
        return;
    }

    {
        OptiRuntimeTelemetry tel;
        OptiStrBuf           sb;
        memset(&tel, 0, sizeof(tel));
        if (srv->shm) {
            (void)opti_ipc_read_telemetry(srv->shm, &tel);
        }
        opti_sb_init(&sb, 1024u);
        opti_sb_append(&sb, "{\"ok\":true,\"active_title_id\":");
        opti_sb_json_str(&sb, tel.active_title_id);
        opti_sb_append(&sb, ",\"active_profile_id\":");
        opti_sb_json_str(&sb, tel.active_profile_id);
        opti_sb_append(&sb, ",\"profiles_dir\":");
        opti_sb_json_str(&sb, srv->profiles_dir);
        opti_sb_append(&sb, ",\"profiles\":");
        opti_append_profiles_array(&sb, srv, tel.active_profile_id);
        opti_sb_append_char(&sb, '}');
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
    }
}

static int opti_webui_rest_blocks_disk_io(const OptiWebUiServer *srv) {
    OptiRuntimeTelemetry tel;
    if (!srv || !srv->shm) {
        return 0;
    }
    memset(&tel, 0, sizeof(tel));
    if (opti_ipc_read_telemetry(srv->shm, &tel) != 0) {
        return 0;
    }
    return (tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDING ||
            tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDED)
               ? 1
               : 0;
}

static void opti_handle_post_profile(OptiWebUiServer        *srv,
                                     const OptiHttpRequest  *req,
                                     OptiHttpResponse       *res,
                                     const char             *path_id) {
    char       title_id[64];
    OptiStrBuf ini_sb;
    char       err[160];
    char       dst_path[512];
    char       tmp_path[528];
    FILE      *f;
    OptiStrBuf sb;
    char       log_line[OPTI_LOG_LINE_LEN];

    if (opti_webui_rest_blocks_disk_io(srv)) {
        opti_res_json_error(res, 503, "disk writes paused during PS5 rest-mode suspension");
        return;
    }

    title_id[0] = '\0';
    err[0]      = '\0';
    opti_sb_init(&ini_sb, 512u);

    if (path_id && path_id[0]) {
        /* Raw INI body mode: POST /api/profiles/<TitleID> */
        opti_copy_str(title_id, sizeof(title_id), path_id);
        if (!req->body || req->body_len == 0u) {
            opti_sb_free(&ini_sb);
            opti_res_json_error(res, 400, "empty profile body");
            return;
        }
        opti_sb_append_n(&ini_sb, req->body, req->body_len);
    } else {
        /* JSON upload mode: POST /api/profiles {"title_id":"...","content":"..."} */
        OptiProfileUploadCtx up;
        memset(&up, 0, sizeof(up));
        opti_sb_init(&up.content, 512u);
        if (opti_json_iterate_object(req->body, req->body_len, opti_profile_kv_apply,
                                     &up, err, sizeof(err)) != 0) {
            opti_sb_free(&up.content);
            opti_sb_free(&ini_sb);
            opti_res_json_error(res, 400, err[0] ? err : "invalid JSON body");
            return;
        }
        if (!up.has_title_id || !up.has_content) {
            opti_sb_free(&up.content);
            opti_sb_free(&ini_sb);
            opti_res_json_error(res, 400, "JSON body must contain 'title_id' and 'content'");
            return;
        }
        opti_copy_str(title_id, sizeof(title_id), up.title_id);
        opti_sb_append_n(&ini_sb, up.content.data ? up.content.data : "", up.content.len);
        opti_sb_free(&up.content);
    }

    if (!opti_webui_validate_title_id(title_id)) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 400, "invalid title_id (path traversal or illegal chars rejected)");
        return;
    }
    if (opti_webui_validate_ini_content(ini_sb.data, ini_sb.len, err, sizeof(err)) != 0) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 400, err);
        return;
    }
    if (opti_webui_safe_profile_path(srv->profiles_dir, title_id, dst_path, sizeof(dst_path)) != 0) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 400, "failed to build safe profile path");
        return;
    }
    if (opti_mkdir_p(srv->profiles_dir) != 0) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 500, "cannot create profiles directory");
        return;
    }
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", dst_path) >= (int)sizeof(tmp_path)) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 500, "profile path too long");
        return;
    }

    f = fopen(tmp_path, "wb");
    if (!f) {
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 500, "cannot open temporary profile file for writing");
        return;
    }
    const size_t written = fwrite(ini_sb.data, 1u, ini_sb.len, f);
    if (fclose(f) != 0 || written != ini_sb.len) {
        (void)unlink(tmp_path);
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 500, "failed writing profile file");
        return;
    }
    if (rename(tmp_path, dst_path) != 0) {
        (void)unlink(tmp_path);
        opti_sb_free(&ini_sb);
        opti_res_json_error(res, 500, "failed committing profile file");
        return;
    }

    if (srv->shm) {
        opti_ipc_post_cmd(srv->shm, OPTI_CMD_RELOAD_PROFILES);
        snprintf(log_line, sizeof(log_line), "[INFO] [webui] Saved custom profile %.32s.ini (%zu bytes)",
                 title_id, ini_sb.len);
        opti_ipc_log_push(srv->shm, log_line);
    }
    if (srv->callbacks.on_profiles_changed) {
        srv->callbacks.on_profiles_changed(srv->callbacks.user_data, title_id);
    }

    opti_sb_init(&sb, 256u);
    opti_sb_append(&sb, "{\"ok\":true,\"title_id\":");
    opti_sb_json_str(&sb, title_id);
    opti_sb_append(&sb, ",\"filename\":");
    opti_sb_appendf(&sb, "\"%s.ini\",\"bytes\":%llu}", title_id, (unsigned long long)ini_sb.len);
    opti_sb_free(&ini_sb);
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static void opti_handle_delete_profile(OptiWebUiServer  *srv,
                                       OptiHttpResponse *res,
                                       const char       *path_id) {
    char       dst_path[512];
    OptiStrBuf sb;
    if (opti_webui_rest_blocks_disk_io(srv)) {
        opti_res_json_error(res, 503, "disk writes paused during PS5 rest-mode suspension");
        return;
    }
    if (!opti_webui_validate_title_id(path_id)) {
        opti_res_json_error(res, 400, "invalid title_id");
        return;
    }
    if (opti_webui_safe_profile_path(srv->profiles_dir, path_id, dst_path, sizeof(dst_path)) != 0) {
        opti_res_json_error(res, 400, "invalid profile path");
        return;
    }
    if (unlink(dst_path) != 0) {
        if (errno == ENOENT) {
            opti_res_json_error(res, 404, "custom profile not found");
        } else {
            opti_res_json_error(res, 500, "failed deleting custom profile");
        }
        return;
    }
    if (srv->shm) {
        char log_line[OPTI_LOG_LINE_LEN];
        opti_ipc_post_cmd(srv->shm, OPTI_CMD_RELOAD_PROFILES);
        snprintf(log_line, sizeof(log_line), "[INFO] [webui] Deleted custom profile %.32s.ini", path_id);
        opti_ipc_log_push(srv->shm, log_line);
    }
    if (srv->callbacks.on_profiles_changed) {
        srv->callbacks.on_profiles_changed(srv->callbacks.user_data, path_id);
    }
    opti_sb_init(&sb, 128u);
    opti_sb_append(&sb, "{\"ok\":true,\"deleted\":");
    opti_sb_json_str(&sb, path_id);
    opti_sb_append_char(&sb, '}');
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

/* =========================================================================
 * BYO Custom ML Pack Manager (/api/backends, /api/backends/upload, DELETE)
 * Self-contained manifest v1/v2 inspector & streaming 32 MiB uploader
 * (zero GPU_SRCS link dependency; strict allowlist + O_NOFOLLOW + Rest-Mode)
 * ========================================================================= */
typedef struct OptiBackendFileEntry {
    char     name[OPTI_ML_TOKEN_LEN];
    uint64_t size_bytes;
} OptiBackendFileEntry;

typedef struct OptiBackendPackMeta {
    char                 id[64];
    int                  manifest_valid;
    uint32_t             manifest_version;
    char                 arch_tag[OPTI_ML_ARCH_TAG_LEN];
    uint32_t             kernel_count;
    uint32_t             step_count;
    uint64_t             weight_bytes;
    uint64_t             scratch_bytes;
    uint8_t              require_fp16;
    char                 manifest_error[96];
    OptiBackendFileEntry files[OPTI_MAX_BACKEND_FILES];
    size_t               file_count;
} OptiBackendPackMeta;

static char *opti_read_file_bounded_nosymlink(const char *path, size_t max_bytes, size_t *out_len) {
    int         fd;
    struct stat st;
    char       *buf;
    size_t      total = 0u;
    size_t      want;

    fd = open(path, O_RDONLY | OPTI_O_NOFOLLOW);
    if (fd < 0) {
        return NULL;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > (uint64_t)max_bytes) {
        close(fd);
        return NULL;
    }
    want = (size_t)st.st_size;
    buf  = (char *)malloc(want + 1u);
    if (!buf) {
        close(fd);
        return NULL;
    }
    while (total < want) {
        ssize_t r = read(fd, buf + total, want - total);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return NULL;
        }
        if (r == 0) {
            break;
        }
        total += (size_t)r;
    }
    close(fd);
    buf[total] = '\0';
    if (out_len) {
        *out_len = total;
    }
    return buf;
}

static int opti_ml_safe_tok(const char *s, int allow_dot) {
    size_t i;
    if (!s || !s[0] || strlen(s) >= 60u) {
        return 0;
    }
    if (strstr(s, "..") != NULL) {
        return 0;
    }
    for (i = 0u; s[i]; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (!opti_is_ascii_alnum(c) && c != '_' && c != '-' && !(allow_dot && c == '.')) {
            return 0;
        }
    }
    return 1;
}

static int opti_ml_safe_kernel_tok(const char *s) {
    if (!s || !s[0] || strlen(s) >= OPTI_ML_TOKEN_LEN) {
        return 0;
    }
    if (strncmp(s, "builtin:", 8u) == 0) {
        return opti_ml_safe_tok(s + 8u, 0);
    }
    {
        size_t max_b = 0u;
        return (opti_webui_validate_backend_filename(s, &max_b) &&
                max_b == OPTI_BACKEND_MAX_SPV_BYTES)
                   ? 1
                   : 0;
    }
}

static int opti_ml_parse_dec_idx(const char *s, uint32_t max_excl, uint32_t *out) {
    uint64_t v = 0u;
    size_t   i;
    if (!s || !s[0] || !out) {
        return -1;
    }
    for (i = 0u; s[i]; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return -1;
        }
        v = v * 10u + (uint64_t)(s[i] - '0');
        if (v >= (uint64_t)max_excl) {
            return -1;
        }
    }
    *out = (uint32_t)v;
    return 0;
}

static int opti_ml_parse_u32_tok(const char *s, uint32_t *out) {
    char              *end = NULL;
    unsigned long long v;
    if (!s || !out) {
        return -1;
    }
    while (*s == ' ' || *s == '\t') {
        ++s;
    }
    if (!*s || *s == '-') {
        return -1;
    }
    errno = 0;
    v = strtoull(s, &end, 0);
    if (end == s || errno != 0) {
        return -1;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    if (*end != '\0' || v > 0xFFFFFFFFull) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int opti_ml_parse_off_tok(const char *s) {
    uint32_t dummy = 0u;
    while (*s == ' ' || *s == '\t') {
        ++s;
    }
    if (opti_ascii_ieq(s, "none") || strcmp(s, "-1") == 0) {
        return 0;
    }
    return opti_ml_parse_u32_tok(s, &dummy);
}

static int opti_ml_validate_step_v2(const char *val, uint32_t *kidx_out) {
    char     buf[384];
    char    *toks[20];
    uint32_t nt = 0u;
    char    *p;
    uint32_t kidx = 0u;
    uint32_t u32  = 0u;
    uint32_t i;

    if (!val || !kidx_out || strlen(val) >= sizeof(buf)) {
        return -1;
    }
    opti_copy_str(buf, sizeof(buf), val);
    p = buf;
    while (nt < 20u) {
        char *comma = strchr(p, ',');
        char *end;
        if (comma) {
            *comma = '\0';
        }
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        end = p + strlen(p);
        while (end > p && (end[-1] == ' ' || end[-1] == '\t')) {
            *--end = '\0';
        }
        toks[nt++] = p;
        if (!comma) {
            break;
        }
        p = comma + 1;
    }
    if (nt < 15u || nt > 19u) {
        return -1;
    }
    if (opti_ml_parse_u32_tok(toks[0], &kidx) != 0 || kidx >= OPTI_ML_MAX_KERNELS) {
        return -1;
    }
    if (!(opti_ascii_ieq(toks[1], "render") || strcmp(toks[1], "0") == 0 ||
          opti_ascii_ieq(toks[1], "output") || strcmp(toks[1], "1") == 0 ||
          opti_ascii_ieq(toks[1], "fixed")  || strcmp(toks[1], "2") == 0)) {
        return -1;
    }
    for (i = 2u; i <= 6u; ++i) {
        if (opti_ml_parse_u32_tok(toks[i], &u32) != 0) {
            return -1;
        }
    }
    for (i = 7u; i <= 11u; ++i) {
        if (opti_ml_parse_off_tok(toks[i]) != 0) {
            return -1;
        }
    }
    for (i = 12u; i < nt; ++i) {
        if (opti_ml_parse_u32_tok(toks[i], &u32) != 0) {
            return -1;
        }
    }
    *kidx_out = kidx;
    return 0;
}

static int opti_backend_safe_dir_path(const char *backends_dir,
                                      const char *pack_id,
                                      char       *out,
                                      size_t      cap) {
    char   base[280];
    size_t blen;
    int    n;
    if (!backends_dir || !backends_dir[0] || !opti_webui_validate_backend_id(pack_id) ||
        !out || cap == 0u) {
        return -1;
    }
    opti_copy_str(base, sizeof(base), backends_dir);
    blen = strlen(base);
    while (blen > 1u && base[blen - 1u] == '/') {
        base[--blen] = '\0';
    }
    n = snprintf(out, cap, "%s/%s", base, pack_id);
    if (n < 0 || (size_t)n >= cap) {
        return -1;
    }
    return 0;
}

static uint32_t opti_read_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int opti_d4rk_validate_hdr16(const uint8_t hdr[16], uint32_t *weight_size_out) {
    uint32_t count;
    uint32_t wsize;
    if (memcmp(hdr, "D4RK0002", 8u) != 0) {
        return 0;
    }
    count = opti_read_le32(hdr + 8u);
    wsize = opti_read_le32(hdr + 12u);
    if (count != OPTI_D4RK_LAYER_COUNT || wsize == 0u || (wsize & 1u) != 0u ||
        wsize > OPTI_ML_MAX_WEIGHT_BYTES) {
        return 0;
    }
    if (weight_size_out) {
        *weight_size_out = wsize;
    }
    return 1;
}

static const char *opti_fsr4i8_preset_name(uint32_t preset_id) {
    switch (preset_id) {
        case 0u:    return "quality";
        case 1u:    return "balanced";
        case 2u:    return "performance";
        case 3u:    return "native";
        case 4u:    return "drs";
        case 5u:    return "ultra_perf";
        case 0xFFu: return "synth";
        default:    return NULL;
    }
}

static int opti_f32_bits_is_finite(uint32_t bits) {
    return (bits & 0x7F800000u) != 0x7F800000u;
}

static int opti_f32_bits_is_pos_finite(uint32_t bits) {
    return ((bits & 0x80000000u) == 0u) &&
           ((bits & 0x7FFFFFFFu) != 0u) &&
           ((bits & 0x7F800000u) != 0x7F800000u);
}

static uint16_t opti_read_le16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8));
}

static uint32_t opti_fnv1a_32(const uint8_t *data, size_t len) {
    uint32_t h = 0x811c9dc5u;
    size_t   i;
    for (i = 0u; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= 0x01000193u;
    }
    return h;
}

static int opti_backend_inspect_fsr4i8_packed(const char          *pack_dir,
                                              uint64_t             disk_weights_bin_bytes,
                                              OptiBackendPackMeta *meta,
                                              uint32_t            *preset_id_out) {
    char        wpath[448];
    int         fd;
    struct stat wst;
    uint8_t     magic[8];
    ssize_t     got;
    uint8_t    *buf;
    size_t      off;
    uint32_t    ver;
    uint32_t    passes;
    uint32_t    preset_id;
    uint32_t    flags;
    uint32_t    total_bytes;
    uint32_t    pt_off;
    uint32_t    pt_bytes;
    uint32_t    p0_off;
    uint32_t    p0_bytes;
    uint32_t    i8_off;
    uint32_t    i8_bytes;
    uint32_t    b_off;
    uint32_t    b_bytes;
    uint32_t    want_fnv;
    uint32_t    got_fnv;
    uint32_t    i;
    uint32_t    j;

    if (disk_weights_bin_bytes < 8u) {
        return 0;
    }
    if (snprintf(wpath, sizeof(wpath), "%.359s/weights.bin", pack_dir) >= (int)sizeof(wpath)) {
        return 0;
    }
    fd = open(wpath, O_RDONLY | OPTI_O_NOFOLLOW);
    if (fd < 0) {
        return 0;
    }
    if (fstat(fd, &wst) != 0 || !S_ISREG(wst.st_mode)) {
        close(fd);
        return 0;
    }
    got = read(fd, magic, sizeof(magic));
    if (got != (ssize_t)sizeof(magic) || memcmp(magic, "FSR4P501", 8u) != 0) {
        close(fd);
        return 0;
    }

    meta->manifest_version = OPTI_ML_MANIFEST_V2;
    opti_copy_str(meta->arch_tag, sizeof(meta->arch_tag), "fsr4_i8");
    meta->kernel_count   = 6u;
    meta->step_count     = OPTI_FSR4I8_PASS_COUNT;
    meta->require_fp16   = 0u;
    meta->weight_bytes   = (uint64_t)wst.st_size;
    meta->manifest_valid = 0;

    if ((uint64_t)wst.st_size != (uint64_t)OPTI_FSR4I8_PACK_BYTES) {
        close(fd);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                      "invalid FSR4P501 size (expected 131936 B)");
        return 1;
    }

    buf = (uint8_t *)malloc(OPTI_FSR4I8_PACK_BYTES);
    if (!buf) {
        close(fd);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                      "out of memory validating FSR4P501");
        return 1;
    }
    memcpy(buf, magic, 8u);
    off = 8u;
    while (off < OPTI_FSR4I8_PACK_BYTES) {
        got = read(fd, buf + off, OPTI_FSR4I8_PACK_BYTES - off);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (got == 0) {
            break;
        }
        off += (size_t)got;
    }
    close(fd);
    if (off != OPTI_FSR4I8_PACK_BYTES) {
        free(buf);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                      "truncated FSR4P501 weights.bin");
        return 1;
    }

    ver         = opti_read_le32(buf + 8u);
    passes      = opti_read_le32(buf + 12u);
    preset_id   = opti_read_le32(buf + 16u);
    flags       = opti_read_le32(buf + 20u);
    total_bytes = opti_read_le32(buf + 24u);
    pt_off      = opti_read_le32(buf + 28u);
    pt_bytes    = opti_read_le32(buf + 32u);
    p0_off      = opti_read_le32(buf + 36u);
    p0_bytes    = opti_read_le32(buf + 40u);
    i8_off      = opti_read_le32(buf + 44u);
    i8_bytes    = opti_read_le32(buf + 48u);
    b_off       = opti_read_le32(buf + 52u);
    b_bytes     = opti_read_le32(buf + 56u);
    want_fnv    = opti_read_le32(buf + 60u);

    if (ver != 1u || passes != OPTI_FSR4I8_PASS_COUNT ||
        !opti_fsr4i8_preset_name(preset_id) || (flags & ~1u) != 0u ||
        total_bytes != OPTI_FSR4I8_PACK_BYTES ||
        pt_off != OPTI_FSR4I8_PASS_TABLE_OFF || pt_bytes != OPTI_FSR4I8_PASS_TABLE_BYTES ||
        p0_off != OPTI_FSR4I8_P0_FP16_OFF || p0_bytes != OPTI_FSR4I8_P0_FP16_BYTES ||
        i8_off != OPTI_FSR4I8_I8_WEIGHTS_OFF || i8_bytes != OPTI_FSR4I8_I8_WEIGHTS_BYTES ||
        b_off != OPTI_FSR4I8_BIASES_OFF || b_bytes != OPTI_FSR4I8_BIASES_BYTES) {
        free(buf);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                      "corrupt FSR4P501 header or section layout");
        return 1;
    }

    got_fnv = opti_fnv1a_32(buf + OPTI_FSR4I8_HDR_BYTES,
                            OPTI_FSR4I8_PACK_BYTES - OPTI_FSR4I8_HDR_BYTES);
    if (got_fnv != want_fnv) {
        free(buf);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                      "FSR4P501 FNV-1a checksum mismatch");
        return 1;
    }

    /* Validate all 14 pass entries: sequential pass_idx, op_kind, tensor bounds, and finite scales */
    for (i = 0u; i < OPTI_FSR4I8_PASS_COUNT; ++i) {
        const uint8_t *ent    = buf + OPTI_FSR4I8_PASS_TABLE_OFF +
                                (size_t)i * OPTI_FSR4I8_PASS_ENTRY_BYTES;
        uint32_t       op_k   = opti_read_le32(ent + 4u);
        uint32_t       sec_sz = (i == 0u) ? OPTI_FSR4I8_P0_FP16_BYTES : OPTI_FSR4I8_I8_WEIGHTS_BYTES;
        if (opti_read_le32(ent) != i || op_k > 5u) {
            free(buf);
            opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                          "corrupt FSR4P501 pass table index");
            return 1;
        }
        for (j = 0u; j < 4u; ++j) {
            uint32_t w_off   = opti_read_le32(ent + 16u + (size_t)j * 4u);
            uint32_t w_bytes = opti_read_le32(ent + 32u + (size_t)j * 4u);
            uint32_t b_off_e = opti_read_le32(ent + 48u + (size_t)j * 4u);
            uint32_t b_cnt   = (uint32_t)opti_read_le16(ent + 64u + (size_t)j * 2u);
            if (w_bytes > 0u) {
                if ((w_off & 3u) != 0u || w_off > sec_sz || w_bytes > sec_sz - w_off) {
                    free(buf);
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                                  "FSR4P501 weight offset out of range");
                    return 1;
                }
            }
            if (b_cnt > 0u) {
                uint32_t bb = b_cnt * 4u;
                if ((b_off_e & 3u) != 0u || b_off_e > OPTI_FSR4I8_BIASES_BYTES ||
                    bb > OPTI_FSR4I8_BIASES_BYTES - b_off_e) {
                    free(buf);
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                                  "FSR4P501 bias offset out of range");
                    return 1;
                }
            }
        }
        for (j = 0u; j < 11u; ++j) {
            if (!opti_f32_bits_is_finite(opti_read_le32(ent + 72u + (size_t)j * 4u))) {
                free(buf);
                opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                              "FSR4P501 contains non-finite scale");
                return 1;
            }
        }
        if (!opti_f32_bits_is_pos_finite(opti_read_le32(ent + 88u))) {
            free(buf);
            opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                          "FSR4P501 non-positive activation scale");
            return 1;
        }
    }

    /* Validate all 1544 FP32 biases are finite (no NaN/Inf) */
    for (i = 0u; i < OPTI_FSR4I8_BIASES_BYTES; i += 4u) {
        if (!opti_f32_bits_is_finite(opti_read_le32(buf + OPTI_FSR4I8_BIASES_OFF + i))) {
            free(buf);
            opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                          "FSR4P501 contains non-finite bias");
            return 1;
        }
    }

    free(buf);
    if (preset_id_out) {
        *preset_id_out = preset_id;
    }
    meta->manifest_error[0] = '\0';
    meta->manifest_valid    = 1;
    return 1;
}

static void opti_backend_maybe_autogen_fsr4i8_manifest(const char *backends_dir,
                                                       const char *pack_id,
                                                       size_t      written_bytes) {
    char                pack_dir[360];
    char                mpath[448];
    char                tpath[480];
    struct stat         mst;
    OptiBackendPackMeta probe;
    uint32_t            preset_id = 0u;
    const char         *pname;
    char                content[768];
    int                 n;
    int                 fd;
    size_t              off = 0u;
    size_t              len;

    if (written_bytes != OPTI_FSR4I8_PACK_BYTES) {
        return;
    }
    if (opti_backend_safe_dir_path(backends_dir, pack_id, pack_dir, sizeof(pack_dir)) != 0) {
        return;
    }
    if (snprintf(mpath, sizeof(mpath), "%.359s/manifest.ini", pack_dir) >= (int)sizeof(mpath) ||
        snprintf(tpath, sizeof(tpath), "%.359s/.manifest.fsr4.tmp", pack_dir) >= (int)sizeof(tpath)) {
        return;
    }
    if (lstat(mpath, &mst) == 0 || errno != ENOENT) {
        return; /* Do not overwrite an existing manifest.ini or symlink */
    }
    memset(&probe, 0, sizeof(probe));
    if (!opti_backend_inspect_fsr4i8_packed(pack_dir, (uint64_t)written_bytes, &probe, &preset_id) ||
        !probe.manifest_valid) {
        return;
    }
    pname = opti_fsr4i8_preset_name(preset_id);
    if (!pname) {
        pname = "custom";
    }
    n = snprintf(content, sizeof(content),
                 "# Auto-generated by Prism5 Web UI for FSR4P501 BYO weights.bin\n"
                 "manifest_version = 2\n"
                 "arch_tag = fsr4_i8\n"
                 "name = FSR4 INT8 (BYO - %s)\n"
                 "require_fp16 = 0\n"
                 "weight0 = weights.bin\n"
                 "kernel0 = opti_fsr4i8_pre.spv\n"
                 "kernel1 = opti_fsr4i8_conv2s2.spv\n"
                 "kernel2 = opti_fsr4i8_cnb.spv\n"
                 "kernel3 = opti_fsr4i8_fnb.spv\n"
                 "kernel4 = opti_fsr4i8_fnb_ct2d.spv\n"
                 "kernel5 = opti_fsr4i8_post.spv\n"
                 "step0 = 0,output,2,2,8,4,1,0,-1,0,0,-1,7,16,0\n",
                 pname);
    if (n <= 0 || (size_t)n >= sizeof(content)) {
        return;
    }
    len = (size_t)n;
    (void)unlink(tpath);
    fd = open(tpath, O_WRONLY | O_CREAT | O_EXCL | OPTI_O_NOFOLLOW, 0666);
    if (fd < 0) {
        return;
    }
    while (off < len) {
        ssize_t w = write(fd, content + off, len - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            (void)unlink(tpath);
            return;
        }
        off += (size_t)w;
    }
    (void)fchmod(fd, 0666);
    if (close(fd) != 0) {
        (void)unlink(tpath);
        return;
    }
    if (rename(tpath, mpath) != 0) {
        (void)unlink(tpath);
        return;
    }
    (void)chmod(mpath, 0666);
}

static int opti_backend_inspect_d4rk_packed(const char          *pack_dir,
                                            uint64_t             disk_weights_bin_bytes,
                                            OptiBackendPackMeta *meta) {
    char        wpath[448];
    int         fd;
    struct stat wst;
    uint8_t     hdr[48];
    ssize_t     got;
    uint32_t    ob;
    uint32_t    wb;
    uint32_t    lb;
    uint32_t    embed_w = 0u;
    uint64_t    w_off;
    uint64_t    l_off;

    if (disk_weights_bin_bytes < 8u) {
        return 0;
    }
    if (snprintf(wpath, sizeof(wpath), "%.359s/weights.bin", pack_dir) >= (int)sizeof(wpath)) {
        return 0;
    }
    fd = open(wpath, O_RDONLY | OPTI_O_NOFOLLOW);
    if (fd < 0) {
        return 0;
    }
    if (fstat(fd, &wst) != 0 || !S_ISREG(wst.st_mode)) {
        close(fd);
        return 0;
    }
    got = read(fd, hdr, sizeof(hdr));
    close(fd);
    if (got < 8 || memcmp(hdr, "D4RKP501", 8u) != 0) {
        return 0;
    }

    meta->manifest_version = OPTI_ML_MANIFEST_V2;
    opti_copy_str(meta->arch_tag, sizeof(meta->arch_tag), "d4r_k");
    meta->kernel_count   = 7u;
    meta->step_count     = 50u;
    meta->require_fp16   = 0u;
    meta->weight_bytes   = (uint64_t)wst.st_size;
    meta->manifest_valid = 0;

    if ((uint64_t)wst.st_size > (uint64_t)OPTI_ML_MAX_WEIGHT_BYTES) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "weights exceed 32 MiB cap");
        return 1;
    }
    if (got != (ssize_t)sizeof(hdr)) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "truncated D4RKP501 weights.bin");
        return 1;
    }
    ob    = opti_read_le32(hdr + 8u);
    wb    = opti_read_le32(hdr + 12u);
    lb    = opti_read_le32(hdr + 16u);
    w_off = ((uint64_t)32u + (uint64_t)ob + UINT64_C(255)) & ~UINT64_C(255);
    l_off = (w_off + (uint64_t)wb + UINT64_C(255)) & ~UINT64_C(255);
    if (ob != OPTI_D4RK_OFFSETS_BYTES || wb == 0u || (wb & 1u) != 0u ||
        wb > OPTI_ML_MAX_WEIGHT_BYTES ||
        (lb != OPTI_D4RK_LUT_1TBL_BYTES && lb != OPTI_D4RK_LUT_16TBL_BYTES) ||
        w_off > (uint64_t)wst.st_size || (uint64_t)wb > (uint64_t)wst.st_size - w_off ||
        l_off > (uint64_t)wst.st_size || (uint64_t)lb > (uint64_t)wst.st_size - l_off) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "corrupt D4RKP501 bounds");
        return 1;
    }
    if (!opti_d4rk_validate_hdr16(hdr + 32u, &embed_w) || embed_w != wb) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "corrupt D4RKP501 embedded D4RK0002 header");
        return 1;
    }
    meta->manifest_error[0] = '\0';
    meta->manifest_valid    = 1;
    return 1;
}

static void opti_backend_inspect_d4rk_raw(const char          *pack_dir,
                                          uint64_t             disk_weights_bin_bytes,
                                          OptiBackendPackMeta *meta) {
    char        opath[448];
    char        lpath[448];
    int         fd;
    struct stat ost;
    struct stat lst;
    uint8_t     hdr[16];
    ssize_t     got;
    uint32_t    expect_w = 0u;

    meta->manifest_version = OPTI_ML_MANIFEST_V2;
    opti_copy_str(meta->arch_tag, sizeof(meta->arch_tag), "d4r_k");
    meta->kernel_count  = 7u;
    meta->step_count    = 50u;
    meta->require_fp16  = 0u;
    meta->weight_bytes  = disk_weights_bin_bytes;
    meta->manifest_valid = 0;

    if (snprintf(opath, sizeof(opath), "%.359s/offsets.bin", pack_dir) >= (int)sizeof(opath) ||
        snprintf(lpath, sizeof(lpath), "%.359s/lut.bin", pack_dir) >= (int)sizeof(lpath)) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "d4r pack path too long");
        return;
    }
    fd = open(opath, O_RDONLY | OPTI_O_NOFOLLOW);
    if (fd < 0) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "offsets.bin unreadable");
        return;
    }
    if (fstat(fd, &ost) != 0 || !S_ISREG(ost.st_mode) || (uint64_t)ost.st_size != (uint64_t)OPTI_D4RK_OFFSETS_BYTES) {
        close(fd);
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid offsets.bin size (expected 4768 B)");
        return;
    }
    got = read(fd, hdr, sizeof(hdr));
    close(fd);
    if (got != (ssize_t)sizeof(hdr) || !opti_d4rk_validate_hdr16(hdr, &expect_w)) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid offsets.bin header (expected D4RK0002)");
        return;
    }
    if (disk_weights_bin_bytes == 0u) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "missing weights.bin");
        return;
    }
    if (disk_weights_bin_bytes != (uint64_t)expect_w) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "weights.bin size does not match offsets.bin");
        return;
    }
    if (lstat(lpath, &lst) != 0 || !S_ISREG(lst.st_mode) ||
        ((uint64_t)lst.st_size != (uint64_t)OPTI_D4RK_LUT_1TBL_BYTES &&
         (uint64_t)lst.st_size != (uint64_t)OPTI_D4RK_LUT_16TBL_BYTES)) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "missing or invalid lut.bin (32 KiB or 512 KiB)");
        return;
    }
    meta->manifest_error[0] = '\0';
    meta->manifest_valid    = 1;
}

static int opti_backend_inspect_pack(const char          *backends_dir,
                                     const char          *pack_id,
                                     OptiBackendPackMeta *meta) {
    char        pack_dir[360];
    char        manifest_path[448];
    struct stat st;
    DIR        *dir;
    char       *mtext = NULL;
    size_t      mlen  = 0u;
    uint64_t    disk_weights_bin_bytes = 0u;
    int         has_offsets_bin        = 0;

    memset(meta, 0, sizeof(*meta));
    opti_copy_str(meta->id, sizeof(meta->id), pack_id ? pack_id : "");

    if (opti_backend_safe_dir_path(backends_dir, pack_id, pack_dir, sizeof(pack_dir)) != 0) {
        return -1;
    }
    if (lstat(pack_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return -1;
    }

    /* Enumerate regular non-hidden files inside pack_dir (skipping symlinks & temp files) */
    dir = opendir(pack_dir);
    if (!dir) {
        return -1;
    }
    {
        struct dirent *de;
        while ((de = readdir(dir)) != NULL) {
            char        fpath[640];
            struct stat fst;
            if (de->d_name[0] == '.') {
                continue;
            }
            if (strlen(de->d_name) >= OPTI_ML_TOKEN_LEN) {
                continue;
            }
            if (snprintf(fpath, sizeof(fpath), "%.359s/%.63s", pack_dir, de->d_name) >= (int)sizeof(fpath)) {
                continue;
            }
            if (lstat(fpath, &fst) != 0 || !S_ISREG(fst.st_mode)) {
                continue;
            }
            if (strcmp(de->d_name, "weights.bin") == 0) {
                disk_weights_bin_bytes = (uint64_t)fst.st_size;
            } else if (strcmp(de->d_name, "offsets.bin") == 0) {
                has_offsets_bin = 1;
            }
            if (meta->file_count < OPTI_MAX_BACKEND_FILES) {
                OptiBackendFileEntry *fe = &meta->files[meta->file_count++];
                opti_copy_str(fe->name, sizeof(fe->name), de->d_name);
                fe->size_bytes = (uint64_t)fst.st_size;
            }
        }
    }
    closedir(dir);

    /* Inspect manifest.ini safely via O_NOFOLLOW; allow raw d4r k-model drop-in without manifest.ini */
    if (snprintf(manifest_path, sizeof(manifest_path), "%.359s/manifest.ini", pack_dir) >= (int)sizeof(manifest_path)) {
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "manifest path too long");
        meta->weight_bytes = disk_weights_bin_bytes;
        return 0;
    }
    mtext = opti_read_file_bounded_nosymlink(manifest_path, OPTI_BACKEND_MAX_MANIFEST_BYTES, &mlen);
    if (!mtext) {
        if (opti_backend_inspect_fsr4i8_packed(pack_dir, disk_weights_bin_bytes, meta, NULL)) {
            return 0;
        }
        if (opti_backend_inspect_d4rk_packed(pack_dir, disk_weights_bin_bytes, meta)) {
            return 0;
        }
        if (has_offsets_bin) {
            opti_backend_inspect_d4rk_raw(pack_dir, disk_weights_bin_bytes, meta);
            return 0;
        }
        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "manifest.ini missing or unreadable");
        meta->weight_bytes = disk_weights_bin_bytes;
        return 0;
    }

    {
        char        kernel_files[OPTI_ML_MAX_KERNELS][OPTI_ML_TOKEN_LEN];
        char        pass_files[OPTI_ML_MAX_KERNELS][OPTI_ML_TOKEN_LEN];
        char        weight_files[OPTI_ML_MAX_WEIGHTS][OPTI_ML_TOKEN_LEN];
        uint8_t     step_seen[OPTI_ML_MAX_STEPS];
        uint8_t     step_kidx[OPTI_ML_MAX_STEPS];
        uint32_t    pass_count   = 0u;
        uint32_t    weight_count = 0u;
        int         explicit_ver = 0;
        int         saw_v2_key   = 0;
        int         parse_ok     = 1;
        const char *p            = mtext;
        uint32_t    i;

        memset(kernel_files, 0, sizeof(kernel_files));
        memset(pass_files, 0, sizeof(pass_files));
        memset(weight_files, 0, sizeof(weight_files));
        memset(step_seen, 0, sizeof(step_seen));
        memset(step_kidx, 0, sizeof(step_kidx));
        meta->manifest_version = OPTI_ML_MANIFEST_V1;
        opti_copy_str(meta->arch_tag, sizeof(meta->arch_tag), "custom");

        while (*p && parse_ok) {
            char   line[512];
            size_t len = 0u;
            char  *s;
            char  *eq;
            char  *k;
            char  *v;
            char  *end;
            char  *cmt;

            while (*p && *p != '\n' && *p != '\r') {
                if (len + 1u < sizeof(line)) {
                    line[len++] = *p;
                }
                ++p;
            }
            while (*p == '\n' || *p == '\r') {
                ++p;
            }
            line[len] = '\0';

            cmt = strchr(line, '#');
            if (cmt) {
                *cmt = '\0';
            }
            cmt = strchr(line, ';');
            if (cmt) {
                *cmt = '\0';
            }
            s = line;
            while (*s == ' ' || *s == '\t') {
                ++s;
            }
            if (!*s || *s == '[') {
                continue;
            }
            eq = strchr(s, '=');
            if (!eq) {
                continue;
            }
            *eq = '\0';
            k   = s;
            v   = eq + 1;
            end = k + strlen(k);
            while (end > k && (end[-1] == ' ' || end[-1] == '\t')) {
                *--end = '\0';
            }
            while (*v == ' ' || *v == '\t') {
                ++v;
            }
            end = v + strlen(v);
            while (end > v && (end[-1] == ' ' || end[-1] == '\t')) {
                *--end = '\0';
            }

            if (opti_ascii_ieq(k, "manifest_version") || opti_ascii_ieq(k, "version")) {
                uint32_t mv = 0u;
                if (opti_ml_parse_u32_tok(v, &mv) != 0 ||
                    (mv != OPTI_ML_MANIFEST_V1 && mv != OPTI_ML_MANIFEST_V2)) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid manifest_version");
                    parse_ok = 0;
                } else {
                    meta->manifest_version = mv;
                    explicit_ver           = 1;
                }
            } else if (opti_ascii_ieq(k, "arch_tag") || opti_ascii_ieq(k, "arch")) {
                if (!opti_ml_safe_tok(v, 0) || strlen(v) >= OPTI_ML_ARCH_TAG_LEN) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid arch_tag");
                    parse_ok = 0;
                } else {
                    opti_copy_str(meta->arch_tag, sizeof(meta->arch_tag), v);
                }
            } else if (opti_ascii_ieq(k, "name")) {
                /* Optional human-readable display name metadata */
            } else if (opti_ascii_ieq(k, "require_fp16")) {
                if (strcmp(v, "1") == 0 || opti_ascii_ieq(v, "true") || opti_ascii_ieq(v, "yes")) {
                    meta->require_fp16 = 1u;
                } else if (strcmp(v, "0") == 0 || opti_ascii_ieq(v, "false") || opti_ascii_ieq(v, "no")) {
                    meta->require_fp16 = 0u;
                } else {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid require_fp16");
                    parse_ok = 0;
                }
            } else if (opti_ascii_ieq(k, "scratch_bytes")) {
                char              *eptr = NULL;
                unsigned long long sbv;
                errno = 0;
                sbv = strtoull(v, &eptr, 0);
                if (eptr == v || *eptr != '\0' || errno != 0 ||
                    sbv > (unsigned long long)OPTI_ML_MAX_SCRATCH_BYTES) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid scratch_bytes");
                    parse_ok = 0;
                } else {
                    meta->scratch_bytes = (uint64_t)sbv;
                }
            } else if (opti_ascii_ieq(k, "weights_file")) {
                if (!opti_ml_safe_tok(v, 1)) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid weights_file entry");
                    parse_ok = 0;
                } else {
                    opti_copy_str(weight_files[0], OPTI_ML_TOKEN_LEN, v);
                    if (weight_count < 1u) {
                        weight_count = 1u;
                    }
                }
            } else if (opti_ascii_ieq(k, "steps")) {
                uint32_t sc = 0u;
                if (opti_ml_parse_u32_tok(v, &sc) != 0 || sc == 0u || sc > OPTI_ML_MAX_STEPS) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid steps entry");
                    parse_ok = 0;
                }
            } else if (strncmp(k, "weight", 6u) == 0) {
                uint32_t idx = 0u;
                if (opti_ml_parse_dec_idx(k + 6u, OPTI_ML_MAX_WEIGHTS, &idx) != 0 ||
                    !opti_ml_safe_tok(v, 1)) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid weight entry");
                    parse_ok = 0;
                } else {
                    opti_copy_str(weight_files[idx], OPTI_ML_TOKEN_LEN, v);
                    if (idx + 1u > weight_count) {
                        weight_count = idx + 1u;
                    }
                }
            } else if (strncmp(k, "kernel", 6u) == 0) {
                uint32_t idx = 0u;
                if (opti_ml_parse_dec_idx(k + 6u, OPTI_ML_MAX_KERNELS, &idx) != 0 ||
                    !opti_ml_safe_kernel_tok(v)) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid kernel entry");
                    parse_ok = 0;
                } else {
                    opti_copy_str(kernel_files[idx], OPTI_ML_TOKEN_LEN, v);
                    if (idx + 1u > meta->kernel_count) {
                        meta->kernel_count = idx + 1u;
                    }
                    saw_v2_key = 1;
                }
            } else if (strncmp(k, "pass", 4u) == 0) {
                uint32_t idx = 0u;
                if (opti_ml_parse_dec_idx(k + 4u, OPTI_ML_MAX_KERNELS, &idx) != 0 ||
                    !opti_ml_safe_kernel_tok(v)) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid pass entry");
                    parse_ok = 0;
                } else {
                    opti_copy_str(pass_files[idx], OPTI_ML_TOKEN_LEN, v);
                    if (idx + 1u > pass_count) {
                        pass_count = idx + 1u;
                    }
                }
            } else if (strncmp(k, "step", 4u) == 0) {
                uint32_t idx = 0u;
                uint32_t ki  = 0u;
                if (opti_ml_parse_dec_idx(k + 4u, OPTI_ML_MAX_STEPS, &idx) != 0 ||
                    opti_ml_validate_step_v2(v, &ki) != 0) {
                    opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "invalid step entry");
                    parse_ok = 0;
                } else {
                    step_seen[idx] = 1u;
                    step_kidx[idx] = (uint8_t)ki;
                    if (idx + 1u > meta->step_count) {
                        meta->step_count = idx + 1u;
                    }
                    saw_v2_key = 1;
                }
            }
        }

        if (parse_ok && opti_ascii_ieq(meta->arch_tag, "fsr4_i8")) {
            /* Clean-room FSR 4 INT8 uses the fixed 6-shader / 14-pass Wave32 engine (FSR4P501 131936 B) */
            if (opti_backend_inspect_fsr4i8_packed(pack_dir, disk_weights_bin_bytes, meta, NULL)) {
                free(mtext);
                return 0;
            }
            meta->manifest_version = OPTI_ML_MANIFEST_V2;
            meta->kernel_count     = 6u;
            meta->step_count       = OPTI_FSR4I8_PASS_COUNT;
            meta->weight_bytes     = disk_weights_bin_bytes;
            meta->manifest_valid   = 0;
            opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                          "missing or invalid FSR4P501 weights.bin (expected 131936 B)");
            free(mtext);
            return 0;
        }

        if (parse_ok && opti_ascii_ieq(meta->arch_tag, "d4r_k")) {
            /* d4r Preset K uses the fixed 7-shader / 11-layer Swin engine (D4RKP501 packed or raw files) */
            if (opti_backend_inspect_d4rk_packed(pack_dir, disk_weights_bin_bytes, meta)) {
                free(mtext);
                return 0;
            }
            if (has_offsets_bin) {
                opti_backend_inspect_d4rk_raw(pack_dir, disk_weights_bin_bytes, meta);
                free(mtext);
                return 0;
            }
            meta->manifest_version = OPTI_ML_MANIFEST_V2;
            meta->kernel_count     = 7u;
            meta->step_count       = 50u;
            meta->weight_bytes     = disk_weights_bin_bytes;
            meta->manifest_valid   = 0;
            opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error),
                          "missing D4RKP501 weights.bin or raw offsets.bin + weights.bin + lut.bin");
            free(mtext);
            return 0;
        }

        if (parse_ok && !explicit_ver && saw_v2_key && pass_count == 0u) {
            meta->manifest_version = OPTI_ML_MANIFEST_V2;
        }

        if (parse_ok && meta->manifest_version == OPTI_ML_MANIFEST_V1) {
            if (pass_count == 0u) {
                opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "v1 manifest requires pass0");
                parse_ok = 0;
            } else {
                meta->kernel_count = pass_count;
                meta->step_count   = pass_count;
                for (i = 0u; i < pass_count; ++i) {
                    if (!pass_files[i][0]) {
                        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "sparse pass table");
                        parse_ok = 0;
                        break;
                    }
                    opti_copy_str(kernel_files[i], OPTI_ML_TOKEN_LEN, pass_files[i]);
                }
            }
        } else if (parse_ok) {
            if (meta->kernel_count == 0u || meta->step_count == 0u) {
                opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "v2 manifest requires kernel0 and step0");
                parse_ok = 0;
            } else {
                for (i = 0u; i < meta->step_count; ++i) {
                    uint32_t ki = step_kidx[i];
                    if (!step_seen[i] || ki >= meta->kernel_count || !kernel_files[ki][0]) {
                        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "sparse step or kernel reference");
                        parse_ok = 0;
                        break;
                    }
                }
            }
        }

        /* Verify referenced disk .spv kernels exist as regular non-symlink files */
        if (parse_ok) {
            for (i = 0u; i < meta->kernel_count; ++i) {
                if (!kernel_files[i][0] || strncmp(kernel_files[i], "builtin:", 8u) == 0) {
                    continue;
                }
                {
                    char        kpath[448];
                    struct stat kst;
                    if (snprintf(kpath, sizeof(kpath), "%.359s/%.63s", pack_dir, kernel_files[i]) >= (int)sizeof(kpath) ||
                        lstat(kpath, &kst) != 0 || !S_ISREG(kst.st_mode) ||
                        kst.st_size < 20 || (uint64_t)kst.st_size > (uint64_t)OPTI_BACKEND_MAX_SPV_BYTES) {
                        snprintf(meta->manifest_error, sizeof(meta->manifest_error),
                                 "missing or invalid kernel %.48s", kernel_files[i]);
                        parse_ok = 0;
                        break;
                    }
                }
            }
        }

        /* Verify referenced weight files exist and accumulate total weight_bytes */
        if (weight_count > 0u) {
            uint64_t total_w = 0u;
            for (i = 0u; i < weight_count; ++i) {
                char        wpath[448];
                struct stat wst;
                if (!weight_files[i][0]) {
                    if (parse_ok) {
                        opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "sparse weight table");
                        parse_ok = 0;
                    }
                    break;
                }
                if (snprintf(wpath, sizeof(wpath), "%.359s/%.63s", pack_dir, weight_files[i]) < (int)sizeof(wpath) &&
                    lstat(wpath, &wst) == 0 && S_ISREG(wst.st_mode) && wst.st_size > 0) {
                    total_w += (uint64_t)wst.st_size;
                } else if (parse_ok) {
                    snprintf(meta->manifest_error, sizeof(meta->manifest_error),
                             "missing weight file %.48s", weight_files[i]);
                    parse_ok = 0;
                }
            }
            meta->weight_bytes = total_w;
            if (parse_ok && total_w > (uint64_t)OPTI_ML_MAX_WEIGHT_BYTES) {
                opti_copy_str(meta->manifest_error, sizeof(meta->manifest_error), "weights exceed 32 MiB cap");
                parse_ok = 0;
            }
        } else {
            meta->weight_bytes = disk_weights_bin_bytes;
        }

        meta->manifest_valid = parse_ok ? 1 : 0;
    }

    free(mtext);
    return 0;
}

static void opti_append_backend_pack_json(OptiStrBuf *sb, const OptiBackendPackMeta *m) {
    size_t i;
    opti_sb_append(sb, "{\"id\":");
    opti_sb_json_str(sb, m->id);
    opti_sb_append(sb, ",\"manifest_valid\":");
    opti_sb_json_bool(sb, m->manifest_valid);
    opti_sb_appendf(sb, ",\"manifest_version\":%u,\"arch_tag\":", (unsigned int)m->manifest_version);
    opti_sb_json_str(sb, m->arch_tag);
    opti_sb_appendf(sb, ",\"kernel_count\":%u,\"step_count\":%u,"
                        "\"weight_bytes\":%llu,\"scratch_bytes\":%llu,\"require_fp16\":",
                    (unsigned int)m->kernel_count,
                    (unsigned int)m->step_count,
                    (unsigned long long)m->weight_bytes,
                    (unsigned long long)m->scratch_bytes);
    opti_sb_json_bool(sb, m->require_fp16);
    opti_sb_append(sb, ",\"manifest_error\":");
    opti_sb_json_str(sb, m->manifest_error);
    opti_sb_append(sb, ",\"files\":[");
    for (i = 0u; i < m->file_count; ++i) {
        if (i > 0u) {
            opti_sb_append_char(sb, ',');
        }
        opti_sb_append(sb, "{\"name\":");
        opti_sb_json_str(sb, m->files[i].name);
        opti_sb_appendf(sb, ",\"size_bytes\":%llu}", (unsigned long long)m->files[i].size_bytes);
    }
    opti_sb_append(sb, "]}");
}

static void opti_append_backends_array(OptiStrBuf *sb, const OptiWebUiServer *srv) {
    DIR        *dir;
    struct stat st;
    int         emitted = 0;

    opti_sb_append_char(sb, '[');
    if (!srv || !srv->backends_dir[0] || lstat(srv->backends_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        opti_sb_append_char(sb, ']');
        return;
    }
    dir = opendir(srv->backends_dir);
    if (!dir) {
        opti_sb_append_char(sb, ']');
        return;
    }
    {
        struct dirent *de;
        size_t         seen = 0u;
        while ((de = readdir(dir)) != NULL && seen < OPTI_MAX_DISK_BACKENDS) {
            OptiBackendPackMeta meta;
            if (!opti_webui_validate_backend_id(de->d_name)) {
                continue;
            }
            if (opti_backend_inspect_pack(srv->backends_dir, de->d_name, &meta) != 0) {
                continue;
            }
            ++seen;
            if (emitted++) {
                opti_sb_append_char(sb, ',');
            }
            opti_append_backend_pack_json(sb, &meta);
        }
    }
    closedir(dir);
    opti_sb_append_char(sb, ']');
}

static void opti_handle_get_backends(OptiWebUiServer *srv, OptiHttpResponse *res) {
    OptiConfig cfg;
    OptiStrBuf sb;
    opti_config_init_defaults(&cfg);
    if (srv->shm) {
        (void)opti_ipc_read_config(srv->shm, &cfg);
    }
    opti_sb_init(&sb, 1024u);
    opti_sb_append(&sb, "{\"ok\":true,\"backends_dir\":");
    opti_sb_json_str(&sb, srv->backends_dir);
    opti_sb_append(&sb, ",\"active_custom_backend_id\":");
    opti_sb_json_str(&sb, cfg.custom_backend_id);
    opti_sb_append(&sb, ",\"backends\":");
    opti_append_backends_array(&sb, srv);
    opti_sb_append_char(&sb, '}');
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static void opti_backend_upload_abort(OptiBackendUploadState *up) {
    if (!up) {
        return;
    }
    if (up->fd >= 0) {
        close(up->fd);
        up->fd = -1;
    }
    if (up->active && up->tmp_path[0]) {
        (void)unlink(up->tmp_path);
    }
    memset(up, 0, sizeof(*up));
    up->fd = -1;
}

static int opti_backend_upload_begin(OptiWebUiServer        *srv,
                                     const OptiHttpRequest  *req,
                                     size_t                  expected_bytes,
                                     OptiBackendUploadState *up,
                                     OptiHttpResponse       *res) {
    char        pack_id[64];
    char        filename[80];
    char        pack_dir[360];
    size_t      max_bytes = 0u;
    struct stat st;
    int         fd;

    memset(up, 0, sizeof(*up));
    up->fd = -1;

    if (opti_webui_rest_blocks_disk_io(srv)) {
        opti_res_json_error(res, 503, "disk writes paused during PS5 rest-mode suspension");
        return -1;
    }
    if (!opti_http_query_get(req->query, "id", pack_id, sizeof(pack_id)) ||
        !opti_webui_validate_backend_id(pack_id)) {
        opti_res_json_error(res, 400, "invalid pack id (expected [A-Za-z0-9_-]{1,48}, alphanumeric start)");
        return -1;
    }
    if (!opti_http_query_get(req->query, "file", filename, sizeof(filename)) ||
        !opti_webui_validate_backend_filename(filename, &max_bytes)) {
        opti_res_json_error(res, 400, "invalid filename (only manifest.ini, offsets.bin, weights.bin, lut.bin, or *.spv allowed)");
        return -1;
    }
    if (expected_bytes == 0u) {
        opti_res_json_error(res, 400, "empty file upload");
        return -1;
    }
    if (expected_bytes > max_bytes) {
        opti_res_json_error(res, 413, "uploaded file exceeds maximum allowed size for this file type");
        return -1;
    }
    if (strcmp(filename, "offsets.bin") == 0 && expected_bytes != (size_t)OPTI_D4RK_OFFSETS_BYTES) {
        opti_res_json_error(res, 400, "invalid offsets.bin size (expected 4768 bytes for D4RK0002)");
        return -1;
    }
    if (strcmp(filename, "lut.bin") == 0 &&
        expected_bytes != (size_t)OPTI_D4RK_LUT_1TBL_BYTES &&
        expected_bytes != (size_t)OPTI_D4RK_LUT_16TBL_BYTES) {
        opti_res_json_error(res, 400, "invalid lut.bin size (expected 32768 or 524288 bytes)");
        return -1;
    }
    if (max_bytes == OPTI_BACKEND_MAX_SPV_BYTES &&
        (expected_bytes < 20u || (expected_bytes % 4u) != 0u)) {
        opti_res_json_error(res, 400, "invalid SPIR-V size (must be >= 20 bytes and 4-byte aligned)");
        return -1;
    }
    if (opti_backend_safe_dir_path(srv->backends_dir, pack_id, pack_dir, sizeof(pack_dir)) != 0) {
        opti_res_json_error(res, 400, "backend pack path too long");
        return -1;
    }
    {
        static uint32_t g_upload_seq = 0u;
        uint32_t        useq         = __atomic_add_fetch(&g_upload_seq, 1u, __ATOMIC_RELAXED);
        if (snprintf(up->dst_path, sizeof(up->dst_path), "%.359s/%.63s", pack_dir, filename) >= (int)sizeof(up->dst_path) ||
            snprintf(up->tmp_path, sizeof(up->tmp_path), "%.359s/.%.63s.%u.tmp", pack_dir, filename, (unsigned int)useq) >= (int)sizeof(up->tmp_path)) {
            opti_res_json_error(res, 500, "backend file path too long");
            return -1;
        }
    }
    if (opti_mkdir_p_world(srv->backends_dir) != 0) {
        opti_res_json_error(res, 500, "cannot create backends directory");
        return -1;
    }
    if (opti_mkdir_world_nosymlink(pack_dir) != 0) {
        if (errno == ELOOP || errno == ENOTDIR) {
            opti_res_json_error(res, 400, "backend pack directory is a symlink or invalid");
        } else {
            opti_res_json_error(res, 500, "cannot create backend pack directory");
        }
        return -1;
    }
    if (lstat(up->dst_path, &st) == 0 && !S_ISREG(st.st_mode)) {
        opti_res_json_error(res, 400, "destination path is a symlink or non-regular file");
        return -1;
    }
    if (lstat(up->tmp_path, &st) == 0) {
        if (!S_ISREG(st.st_mode)) {
            opti_res_json_error(res, 400, "temporary upload path is a symlink or non-regular file");
            return -1;
        }
        (void)unlink(up->tmp_path);
    }

    fd = open(up->tmp_path, O_WRONLY | O_CREAT | O_EXCL | OPTI_O_NOFOLLOW, 0666);
    if (fd < 0) {
        if (errno == ELOOP) {
            opti_res_json_error(res, 400, "symlink rejected on upload target");
        } else {
            opti_res_json_error(res, 500, "cannot open temporary upload file");
        }
        return -1;
    }

    up->active         = 1;
    up->fd             = fd;
    up->keep_alive     = req->keep_alive;
    up->is_manifest    = (strcmp(filename, "manifest.ini") == 0) ? 1 : 0;
    up->is_spv         = (max_bytes == OPTI_BACKEND_MAX_SPV_BYTES) ? 1 : 0;
    up->is_offsets     = (strcmp(filename, "offsets.bin") == 0) ? 1 : 0;
    up->is_lut         = (strcmp(filename, "lut.bin") == 0) ? 1 : 0;
    up->expected_bytes = expected_bytes;
    up->written_bytes  = 0u;
    up->max_bytes      = max_bytes;
    opti_copy_str(up->pack_id, sizeof(up->pack_id), pack_id);
    opti_copy_str(up->filename, sizeof(up->filename), filename);
    return 0;
}

static int opti_backend_upload_write_chunk(OptiBackendUploadState *up,
                                           const char             *data,
                                           size_t                  len,
                                           OptiHttpResponse       *res) {
    size_t i;
    size_t off = 0u;

    if (!up || !up->active || up->fd < 0) {
        opti_res_json_error(res, 500, "upload stream inactive");
        return -1;
    }
    if (len == 0u) {
        return 0;
    }
    if (!data) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 400, "missing upload data");
        return -1;
    }
    if (len > up->expected_bytes - up->written_bytes) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 413, "upload exceeded declared size");
        return -1;
    }
    if (up->is_manifest) {
        for (i = 0u; i < len; ++i) {
            unsigned char c = (unsigned char)data[i];
            if (c == 0u || c == 0x7Fu || (c < 0x20u && c != '\n' && c != '\r' && c != '\t')) {
                opti_backend_upload_abort(up);
                opti_res_json_error(res, 400, "manifest.ini contains NUL or disallowed binary control bytes");
                return -1;
            }
        }
    }
    if (up->is_offsets && up->d4rk_hdr_len < 16u) {
        size_t take = 16u - up->d4rk_hdr_len;
        if (take > len) {
            take = len;
        }
        memcpy(up->d4rk_hdr + up->d4rk_hdr_len, data, take);
        up->d4rk_hdr_len += take;
        if (up->d4rk_hdr_len == 16u && !opti_d4rk_validate_hdr16(up->d4rk_hdr, NULL)) {
            opti_backend_upload_abort(up);
            opti_res_json_error(res, 400, "invalid offsets.bin header (expected D4RK0002 magic, 11 layers)");
            return -1;
        }
    }
    if (up->is_spv && up->spv_hdr_len < 4u) {
        size_t take = 4u - up->spv_hdr_len;
        if (take > len) {
            take = len;
        }
        memcpy(up->spv_hdr + up->spv_hdr_len, data, take);
        up->spv_hdr_len += take;
        if (up->spv_hdr_len == 4u) {
            uint32_t magic = ((uint32_t)up->spv_hdr[0]) |
                             ((uint32_t)up->spv_hdr[1] << 8) |
                             ((uint32_t)up->spv_hdr[2] << 16) |
                             ((uint32_t)up->spv_hdr[3] << 24);
            if (magic != 0x07230203u) {
                opti_backend_upload_abort(up);
                opti_res_json_error(res, 400, "invalid SPIR-V header (expected 0x07230203 magic)");
                return -1;
            }
        }
    }

    while (off < len) {
        ssize_t w = write(up->fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            opti_backend_upload_abort(up);
            opti_res_json_error(res, 500, "failed writing uploaded pack file");
            return -1;
        }
        off               += (size_t)w;
        up->written_bytes += (size_t)w;
    }
    return 0;
}

static void opti_backend_upload_finish(OptiWebUiServer        *srv,
                                       OptiBackendUploadState *up,
                                       OptiHttpResponse       *res) {
    struct stat         st;
    OptiBackendPackMeta meta;
    OptiStrBuf          sb;
    char                pack_id[64];
    char                filename[80];
    size_t              written;

    if (!up || !up->active || up->fd < 0) {
        opti_res_json_error(res, 500, "upload state invalid");
        return;
    }
    if (up->written_bytes != up->expected_bytes) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 400, "incomplete upload body");
        return;
    }
    (void)fchmod(up->fd, 0666);
    if (close(up->fd) != 0) {
        up->fd = -1;
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 500, "failed closing uploaded file");
        return;
    }
    up->fd = -1;
    (void)chmod(up->tmp_path, 0666);

    if (opti_webui_rest_blocks_disk_io(srv)) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 503, "disk writes paused during PS5 rest-mode suspension");
        return;
    }
    if (lstat(up->dst_path, &st) == 0 && !S_ISREG(st.st_mode)) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 400, "destination path is a symlink or non-regular file");
        return;
    }
    if (rename(up->tmp_path, up->dst_path) != 0) {
        opti_backend_upload_abort(up);
        opti_res_json_error(res, 500, "failed committing uploaded pack file");
        return;
    }
    (void)chmod(up->dst_path, 0666);

    opti_copy_str(pack_id, sizeof(pack_id), up->pack_id);
    opti_copy_str(filename, sizeof(filename), up->filename);
    written = up->written_bytes;

    memset(up, 0, sizeof(*up));
    up->fd = -1;

    if (strcmp(filename, "weights.bin") == 0 && !opti_webui_rest_blocks_disk_io(srv)) {
        opti_backend_maybe_autogen_fsr4i8_manifest(srv->backends_dir, pack_id, written);
    }

    if (srv->shm) {
        char log_line[OPTI_LOG_LINE_LEN];
        snprintf(log_line, sizeof(log_line),
                 "[INFO] [webui] Uploaded BYO pack %.48s/%.63s (%zu bytes)",
                 pack_id, filename, written);
        opti_ipc_log_push(srv->shm, log_line);
    }

    opti_sb_init(&sb, 512u);
    opti_sb_append(&sb, "{\"ok\":true,\"id\":");
    opti_sb_json_str(&sb, pack_id);
    opti_sb_append(&sb, ",\"file\":");
    opti_sb_json_str(&sb, filename);
    opti_sb_appendf(&sb, ",\"bytes\":%llu", (unsigned long long)written);
    if (opti_backend_inspect_pack(srv->backends_dir, pack_id, &meta) == 0) {
        opti_sb_append(&sb, ",\"pack\":");
        opti_append_backend_pack_json(&sb, &meta);
    }
    opti_sb_append_char(&sb, '}');
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static void opti_handle_post_backend_upload(OptiWebUiServer       *srv,
                                            const OptiHttpRequest *req,
                                            OptiHttpResponse      *res) {
    OptiBackendUploadState up;
    if (opti_backend_upload_begin(srv, req, req->body_len, &up, res) != 0) {
        return;
    }
    if (opti_backend_upload_write_chunk(&up, req->body, req->body_len, res) != 0) {
        return;
    }
    opti_backend_upload_finish(srv, &up, res);
}

static void opti_handle_delete_backend(OptiWebUiServer  *srv,
                                       OptiHttpResponse *res,
                                       const char       *pack_id) {
    char        pack_dir[360];
    struct stat st;
    DIR        *dir;
    size_t      removed = 0u;
    OptiStrBuf  sb;

    if (opti_webui_rest_blocks_disk_io(srv)) {
        opti_res_json_error(res, 503, "disk writes paused during PS5 rest-mode suspension");
        return;
    }
    if (!opti_webui_validate_backend_id(pack_id)) {
        opti_res_json_error(res, 400, "invalid pack id");
        return;
    }
    {
        size_t ci;
        for (ci = 0u; ci < OPTI_HTTP_MAX_CONNS; ++ci) {
            if (srv->conns[ci].active && srv->conns[ci].upload.active &&
                strcmp(srv->conns[ci].upload.pack_id, pack_id) == 0) {
                opti_res_json_error(res, 409, "cannot delete pack while an upload is in progress");
                return;
            }
        }
    }
    if (opti_backend_safe_dir_path(srv->backends_dir, pack_id, pack_dir, sizeof(pack_dir)) != 0) {
        opti_res_json_error(res, 400, "invalid backend pack path");
        return;
    }
    if (lstat(srv->backends_dir, &st) != 0) {
        opti_res_json_error(res, 404, "backend pack not found");
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        opti_res_json_error(res, 400, "backends root is not a real directory");
        return;
    }
    if (lstat(pack_dir, &st) != 0) {
        if (errno == ENOENT) {
            opti_res_json_error(res, 404, "backend pack not found");
        } else {
            opti_res_json_error(res, 500, "cannot stat backend pack");
        }
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        opti_res_json_error(res, 400, "refusing to delete symlink or non-directory");
        return;
    }

    dir = opendir(pack_dir);
    if (!dir) {
        opti_res_json_error(res, 500, "cannot open backend pack directory");
        return;
    }
    {
        struct dirent *de;
        while ((de = readdir(dir)) != NULL) {
            char        cpath[640];
            struct stat cst;
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) {
                continue;
            }
            if (strchr(de->d_name, '/') != NULL) {
                closedir(dir);
                opti_res_json_error(res, 400, "unexpected path separator in pack directory");
                return;
            }
            if (snprintf(cpath, sizeof(cpath), "%.359s/%.255s", pack_dir, de->d_name) >= (int)sizeof(cpath)) {
                closedir(dir);
                opti_res_json_error(res, 500, "pack child path too long");
                return;
            }
            if (lstat(cpath, &cst) != 0) {
                continue;
            }
            if (S_ISDIR(cst.st_mode)) {
                closedir(dir);
                opti_res_json_error(res, 400, "pack directory contains unexpected subdirectory");
                return;
            }
            if (unlink(cpath) != 0) {
                closedir(dir);
                opti_res_json_error(res, 500, "failed deleting pack file");
                return;
            }
            ++removed;
        }
    }
    closedir(dir);

    if (rmdir(pack_dir) != 0) {
        opti_res_json_error(res, 500, "failed removing backend pack directory");
        return;
    }
    if (srv->shm) {
        char log_line[OPTI_LOG_LINE_LEN];
        snprintf(log_line, sizeof(log_line), "[INFO] [webui] Deleted BYO pack %.48s (%zu files)",
                 pack_id, removed);
        opti_ipc_log_push(srv->shm, log_line);
    }

    opti_sb_init(&sb, 160u);
    opti_sb_append(&sb, "{\"ok\":true,\"deleted\":");
    opti_sb_json_str(&sb, pack_id);
    opti_sb_appendf(&sb, ",\"files_removed\":%llu}", (unsigned long long)removed);
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static void opti_handle_get_logs(OptiWebUiServer        *srv,
                                 const OptiHttpRequest  *req,
                                 OptiHttpResponse       *res) {
    char       (*lines)[OPTI_LOG_LINE_LEN];
    size_t       count = 0u;
    size_t       i;
    char         fmt[32];
    OptiStrBuf   sb;

    lines = (char (*)[OPTI_LOG_LINE_LEN])calloc(OPTI_LOG_RING_LINES, OPTI_LOG_LINE_LEN);
    if (!lines) {
        opti_res_json_error(res, 500, "out of memory");
        return;
    }
    if (srv->shm) {
        count = opti_ipc_log_copy_recent(srv->shm, lines, OPTI_LOG_RING_LINES);
    }

    if (opti_http_query_get(req->query, "format", fmt, sizeof(fmt)) && opti_ascii_ieq(fmt, "text")) {
        opti_sb_init(&sb, count * 64u + 64u);
        for (i = 0u; i < count; ++i) {
            opti_sb_append(&sb, lines[i]);
            opti_sb_append_char(&sb, '\n');
        }
        free(lines);
        opti_res_set_sb(res, 200, "text/plain; charset=utf-8", &sb);
        return;
    }

    opti_sb_init(&sb, count * 80u + 128u);
    opti_sb_appendf(&sb, "{\"ok\":true,\"count\":%llu,\"lines\":[", (unsigned long long)count);
    for (i = 0u; i < count; ++i) {
        if (i > 0u) {
            opti_sb_append_char(&sb, ',');
        }
        opti_sb_json_str(&sb, lines[i]);
    }
    opti_sb_append(&sb, "]}");
    free(lines);
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static void opti_handle_get_report(OptiWebUiServer *srv, OptiHttpResponse *res) {
    OptiConfig           cfg;
    OptiRuntimeTelemetry tel;
    OptiProbeResult      probe;
    OptiAutoDiag        *ad    = NULL;
    char               (*lines)[OPTI_LOG_LINE_LEN];
    size_t               count = 0u;
    size_t               i;
    OptiStrBuf           sb;

    opti_config_init_defaults(&cfg);
    memset(&tel, 0, sizeof(tel));
    memset(&probe, 0, sizeof(probe));
    ad    = (OptiAutoDiag *)calloc(1u, sizeof(*ad));
    lines = (char (*)[OPTI_LOG_LINE_LEN])calloc(OPTI_LOG_RING_LINES, OPTI_LOG_LINE_LEN);
    if (!ad || !lines) {
        free(ad);
        free(lines);
        opti_res_json_error(res, 500, "out of memory");
        return;
    }
    if (srv->shm) {
        int ti;
        int cfg_ok = 0;
        int tel_ok = 0;
        for (ti = 0; ti < 4; ++ti) {
            if (opti_ipc_read_config(srv->shm, &cfg) == 0) {
                cfg_ok = 1;
                break;
            }
        }
        for (ti = 0; ti < 4; ++ti) {
            if (opti_ipc_read_telemetry(srv->shm, &tel) == 0) {
                tel_ok = 1;
                break;
            }
        }
        if (!cfg_ok || !tel_ok) {
            free(ad);
            free(lines);
            opti_res_json_error(res, 503, "Telemetry busy, retry");
            return;
        }
        if (opti_ipc_read_probe(srv->shm, &probe) != 0) {
            memset(&probe, 0, sizeof(probe));
        }
        if (opti_ipc_read_auto_diag(srv->shm, ad) != 0) {
            memset(ad, 0, sizeof(*ad));
        }
        count = opti_ipc_log_copy_recent(srv->shm, lines, OPTI_LOG_RING_LINES);
    }

    opti_sb_init(&sb, 16384u);
    opti_sb_append(&sb, "{\"report_schema\":1,\"version\":");
    opti_sb_json_str(&sb, OPTI_VERSION_STR);
    opti_sb_appendf(&sb, ",\"http_port\":%u,\"status\":", (unsigned int)srv->port);
    if (opti_append_status_json(&sb, srv->shm, srv->port, 0) != 0) {
        opti_sb_free(&sb);
        free(ad);
        free(lines);
        opti_res_json_error(res, 503, "Telemetry busy, retry");
        return;
    }
    opti_sb_append(&sb, ",\"config\":");
    opti_append_config_json(&sb, &cfg, 0, -1);
    opti_sb_append(&sb, ",\"probe\":");
    opti_append_probe_json(&sb, &probe, tel.active_title_id, tel.active_game_name, 0);
    opti_sb_append(&sb, ",\"profiles\":");
    opti_append_profiles_array(&sb, srv, tel.active_profile_id);
    opti_sb_append(&sb, ",\"backends\":");
    opti_append_backends_array(&sb, srv);
    opti_sb_append(&sb, ",\"auto_diag\":");
    opti_append_auto_diag_json(&sb, ad, tel.active_title_id);
    opti_sb_append(&sb, ",\"logs\":[");
    for (i = 0u; i < count; ++i) {
        if (i > 0u) {
            opti_sb_append_char(&sb, ',');
        }
        opti_sb_json_str(&sb, lines[i]);
    }
    opti_sb_append(&sb, "]}");
    free(ad);
    free(lines);

    snprintf(res->extra_headers, sizeof(res->extra_headers),
             "Content-Disposition: attachment; filename=\"prism5-report.json\"\r\n"
             "Cache-Control: no-store\r\n");
    opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
}

static int opti_webui_motion_allowed(const OptiWebUiServer *srv) {
    OptiRuntimeTelemetry tel;
    if (!srv || !srv->shm) {
        return 1;
    }
    memset(&tel, 0, sizeof(tel));
    if (opti_ipc_read_telemetry(srv->shm, &tel) != 0) {
        return 1;
    }
    return !(tel.active_adapter != (uint32_t)OPTI_ADAPTER_NONE &&
             tel.active_adapter != (uint32_t)OPTI_ADAPTER_PROFILE);
}

/* =========================================================================
 * Main Request Router
 * ========================================================================= */
static void handle_request_inner(OptiWebUiServer *srv, const OptiHttpRequest *req,
                                 OptiHttpResponse *res);

void opti_webui_handle_request(OptiWebUiServer        *srv,
                               const OptiHttpRequest  *req,
                               OptiHttpResponse       *res) {
    if (!srv || !req || !res) return;
    if (srv->callbacks.begin_config_edit && srv->callbacks.end_config_edit &&
        strcmp(req->method, "POST") == 0 &&
        (!strcmp(req->path, "/api/config") || !strcmp(req->path, "/api/safe-reset"))) {
        int rc = srv->callbacks.begin_config_edit(srv->callbacks.user_data);
        if (rc) {
            memset(res, 0, sizeof(*res));
            opti_res_json_error(res, rc == 409 ? 409 : 503, "Game context changing; reload settings");
            return;
        }
        handle_request_inner(srv, req, res);
        srv->callbacks.end_config_edit(srv->callbacks.user_data);
        return;
    }
    handle_request_inner(srv, req, res);
}

static void handle_request_inner(OptiWebUiServer *srv, const OptiHttpRequest *req,
                                 OptiHttpResponse *res) {
    int is_get;
    int is_post;
    int is_delete;

    if (!srv || !req || !res) {
        return;
    }
    memset(res, 0, sizeof(*res));

    if (strcmp(req->method, "OPTIONS") == 0) {
        res->status       = 204;
        res->content_type = "text/plain";
        snprintf(res->extra_headers, sizeof(res->extra_headers),
                 "Allow: GET, POST, DELETE, HEAD, OPTIONS\r\nCache-Control: no-store\r\n");
        return;
    }

    is_get    = (strcmp(req->method, "GET") == 0 || strcmp(req->method, "HEAD") == 0);
    is_post   = (strcmp(req->method, "POST") == 0);
    is_delete = (strcmp(req->method, "DELETE") == 0);

    /* Static embedded Web UI assets */
    if (is_get && (strcmp(req->path, "/") == 0 || strcmp(req->path, "/index.html") == 0)) {
        opti_res_static(res, req, "text/html; charset=utf-8",
                        opti_asset_index_html, opti_asset_index_html_len, opti_asset_index_html_etag);
        return;
    }
    if (is_get && strcmp(req->path, "/style.css") == 0) {
        opti_res_static(res, req, "text/css; charset=utf-8",
                        opti_asset_style_css, opti_asset_style_css_len, opti_asset_style_css_etag);
        return;
    }
    if (is_get && strcmp(req->path, "/app.js") == 0) {
        opti_res_static(res, req, "application/javascript; charset=utf-8",
                        opti_asset_app_js, opti_asset_app_js_len, opti_asset_app_js_etag);
        return;
    }

    /* All API responses disable browser caching */
    snprintf(res->extra_headers, sizeof(res->extra_headers), "Cache-Control: no-store\r\n");

    if (is_get && strcmp(req->path, "/healthz") == 0) {
        OptiStrBuf sb;
        opti_sb_init(&sb, 64u);
        opti_sb_append(&sb, "{\"ok\":true}");
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
        return;
    }

    if (strcmp(req->path, "/api/status") == 0) {
        OptiStrBuf sb;
        if (!is_get) { opti_res_json_error(res, 405, "method not allowed"); return; }
        opti_sb_init(&sb, 2048u);
        if (opti_append_status_json(&sb, srv->shm, srv->port, 1) != 0) {
            opti_sb_free(&sb);
            opti_res_json_error(res, 503, "Telemetry busy, retry");
            return;
        }
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
        return;
    }

    if (strcmp(req->path, "/api/config") == 0) {
        OptiConfig cfg;
        uint32_t snapshot_seq = 0u;
        opti_config_init_defaults(&cfg);
        if (srv->shm && opti_ipc_read_config_snapshot(srv->shm, &cfg, &snapshot_seq) != 0) {
            opti_res_json_error(res, 503, "Configuration busy, retry");
            return;
        }
        if (is_get) {
            OptiStrBuf sb;
            opti_sb_init(&sb, 1024u);
            opti_append_config_json(&sb, &cfg, 1, -1);
            opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
            return;
        }
        if (is_post) {
            OptiCfgParseCtx parse_ctx;
            const uint32_t  before_gen     = cfg.generation;
            int             motion_allowed = opti_webui_motion_allowed(srv);
            char            err[160];
            OptiStrBuf      sb;

            err[0] = '\0';
            memset(&parse_ctx, 0, sizeof(parse_ctx));
            if (opti_json_parse_config_update_ctx(req->body, req->body_len, &cfg,
                                                  motion_allowed,
                                                  &parse_ctx, err, sizeof(err)) != 0) {
                opti_res_json_error(res, 400, err[0] ? err : "invalid config payload");
                return;
            }
            if (srv->shm && (parse_ctx.has_expected_generation || parse_ctx.has_expected_title_id)) {
                if (parse_ctx.has_expected_generation && before_gen != parse_ctx.expected_generation) {
                    opti_res_json_error(res, 409, "Settings changed on PS5; reload before applying");
                    return;
                }
                if (parse_ctx.has_expected_title_id) {
                    OptiRuntimeTelemetry cur_tel;
                    const char          *cur_tid;
                    memset(&cur_tel, 0, sizeof(cur_tel));
                    if (opti_ipc_read_telemetry(srv->shm, &cur_tel) != 0) {
                        opti_res_json_error(res, 503, "Telemetry busy, retry");
                        return;
                    }
                    cur_tid = (cur_tel.lifecycle_state == OPTI_STATE_IDLE) ? "" : cur_tel.active_title_id;
                    if (strcmp(cur_tid, parse_ctx.expected_title_id) != 0) {
                        opti_res_json_error(res, 409, "Active game changed; reload before applying");
                        return;
                    }
                }
            }
            if (srv->shm) {
                char log_line[OPTI_LOG_LINE_LEN];
                if (opti_ipc_commit_config(srv->shm, &cfg, snapshot_seq) != 0) {
                    opti_res_json_error(res, 409, "Configuration changed; reload settings");
                    return;
                }
                opti_ipc_post_cmd(srv->shm, OPTI_CMD_RELOAD_CONFIG |
                                                (parse_ctx.reset_history ? OPTI_CMD_RESET_HISTORY : 0u));
                snprintf(log_line, sizeof(log_line),
                         "[INFO] [webui] Config updated (gen=%u upscaler=%.24s fg=%.24s x%u diet=%.16s)",
                         (unsigned int)cfg.generation,
                         opti_upscaler_name(cfg.upscaler),
                         opti_fg_mode_name(cfg.fg_mode),
                         (unsigned int)cfg.fg_multiplier,
                         opti_mem_diet_name(cfg.mem_diet_mode));
                opti_ipc_log_push(srv->shm, log_line);
            }
            if (srv->callbacks.on_config_saved &&
                srv->callbacks.on_config_saved(srv->callbacks.user_data, &cfg) != 0) {
                opti_res_json_error(res, 503, "Applied in memory, but settings could not be saved");
                return;
            }
            opti_sb_init(&sb, 1024u);
            opti_append_config_json(&sb, &cfg, 1, parse_ctx.clamped);
            opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strcmp(req->path, "/api/profiles") == 0) {
        if (is_get) {
            opti_handle_get_profiles(srv, req, res);
            return;
        }
        if (is_post) {
            opti_handle_post_profile(srv, req, res, NULL);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strncmp(req->path, "/api/profiles/", 14u) == 0) {
        const char *raw_id = req->path + 14u;
        char        dec_id[128];
        if (!opti_url_decode(raw_id, strlen(raw_id), dec_id, sizeof(dec_id), 0)) {
            opti_res_json_error(res, 400, "malformed profile id encoding");
            return;
        }
        if (is_post) {
            opti_handle_post_profile(srv, req, res, dec_id);
            return;
        }
        if (is_delete) {
            opti_handle_delete_profile(srv, res, dec_id);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strcmp(req->path, "/api/backends") == 0) {
        if (is_get) {
            opti_handle_get_backends(srv, res);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strcmp(req->path, "/api/backends/upload") == 0) {
        if (is_post) {
            opti_handle_post_backend_upload(srv, req, res);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strncmp(req->path, "/api/backends/", 14u) == 0) {
        const char *raw_id = req->path + 14u;
        char        dec_id[128];
        if (!opti_url_decode(raw_id, strlen(raw_id), dec_id, sizeof(dec_id), 0)) {
            opti_res_json_error(res, 400, "malformed backend id encoding");
            return;
        }
        if (is_delete) {
            opti_handle_delete_backend(srv, res, dec_id);
            return;
        }
        opti_res_json_error(res, 405, "method not allowed");
        return;
    }

    if (strcmp(req->path, "/api/probe") == 0) {
        OptiStrBuf sb;
        if (!is_post) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        if (srv->shm) {
            OptiProbeResult probe;
            memset(&probe, 0, sizeof(probe));
            if (opti_ipc_read_probe(srv->shm, &probe) != 0) {
                opti_res_json_error(res, 503, "Auto-Probe busy, retry");
                return;
            }
            /* Only the producer publishes results. HTTP owns the request bit. */
            opti_ipc_post_cmd(srv->shm, OPTI_CMD_TRIGGER_PROBE);
            opti_ipc_log_push(srv->shm, "[INFO] [webui] Read-only DCB/T# Auto-Probe armed");
        }
        opti_sb_init(&sb, 96u);
        opti_sb_append(&sb, "{\"ok\":true,\"status\":\"armed\"}");
        opti_res_set_sb(res, 202, "application/json; charset=utf-8", &sb);
        return;
    }

    if (strcmp(req->path, "/api/probe/result") == 0) {
        OptiProbeResult      probe;
        OptiRuntimeTelemetry tel;
        OptiStrBuf           sb;
        if (!is_get) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        memset(&probe, 0, sizeof(probe));
        memset(&tel, 0, sizeof(tel));
        if (srv->shm) {
            if (opti_ipc_read_probe(srv->shm, &probe) != 0 ||
                opti_ipc_read_telemetry(srv->shm, &tel) != 0) {
                opti_res_json_error(res, 503, "Auto-Probe busy, retry");
                return;
            }
        }
        opti_sb_init(&sb, 2048u);
        opti_append_probe_json(&sb, &probe, tel.active_title_id, tel.active_game_name, 1);
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
        return;
    }

    if (strcmp(req->path, "/api/logs") == 0) {
        if (!is_get) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        opti_handle_get_logs(srv, req, res);
        return;
    }

    if (strcmp(req->path, "/api/report") == 0) {
        if (!is_get) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        opti_handle_get_report(srv, res);
        return;
    }

    if (strcmp(req->path, "/api/safe-reset") == 0) {
        OptiConfig cfg;
        uint32_t snapshot_seq = 0u;
        OptiStrBuf sb;
        if (!is_post) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        opti_config_init_defaults(&cfg);
        if (srv->shm && opti_ipc_read_config_snapshot(srv->shm, &cfg, &snapshot_seq) != 0) {
            opti_res_json_error(res, 503, "Configuration busy, retry");
            return;
        }
        cfg.upscaler               = (uint32_t)OPTI_UPSCALER_OFF;
        cfg.fg_mode                = (uint32_t)OPTI_FG_OFF;
        cfg.drs_override_enabled   = 0u;
        cfg.render_scale_pct       = 0.0f;
        cfg.skip_original_upscaler = 0u;
        cfg.split_compare_pct      = 0u;
        opti_config_clamp(&cfg);
        if (srv->shm) {
            if (opti_ipc_commit_config(srv->shm, &cfg, snapshot_seq) != 0) {
                opti_res_json_error(res, 409, "Configuration changed; reload settings");
                return;
            }
            opti_ipc_post_cmd(srv->shm, OPTI_CMD_RELOAD_CONFIG | OPTI_CMD_RESET_HISTORY);
            opti_ipc_log_push(srv->shm, "[WARN] [webui] One-click Safe Reset engaged (OFF / passthrough)");
        }
        if (srv->callbacks.on_config_saved &&
            srv->callbacks.on_config_saved(srv->callbacks.user_data, &cfg) != 0) {
            opti_res_json_error(res, 503, "Applied in memory, but settings could not be saved");
            return;
        }
        opti_sb_init(&sb, 1024u);
        opti_append_config_json(&sb, &cfg, 1, 0);
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
        return;
    }

    if (strcmp(req->path, "/api/shutdown") == 0) {
        OptiStrBuf sb;
        if (!is_post) {
            opti_res_json_error(res, 405, "method not allowed");
            return;
        }
        if (!req->peer_loopback) {
            opti_res_json_error(res, 403, "shutdown endpoint is loopback-only");
            return;
        }
        __atomic_store_n(&srv->shutdown_requested, 1, __ATOMIC_RELEASE);
        if (srv->shm) {
            opti_ipc_post_cmd(srv->shm, OPTI_CMD_SHUTDOWN_DAEMON);
            opti_ipc_log_push(srv->shm, "[INFO] [webui] Loopback /api/shutdown handoff accepted");
        }
        if (srv->callbacks.on_shutdown_requested) {
            srv->callbacks.on_shutdown_requested(srv->callbacks.user_data);
        }
        opti_sb_init(&sb, 96u);
        opti_sb_append(&sb, "{\"ok\":true,\"status\":\"shutting_down\"}");
        opti_res_set_sb(res, 200, "application/json; charset=utf-8", &sb);
        res->close_conn = 1;
        return;
    }

    opti_res_json_error(res, 404, "not found");
}

/* =========================================================================
 * HTTP Wire Formatting & Non-Blocking Connection State Machine
 * ========================================================================= */
static const char *opti_http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 414: return "URI Too Long";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

static void opti_conn_close_srv(OptiWebUiServer *srv, OptiHttpConn *c) {
    opti_backend_upload_abort(&c->upload);
    if (c->fd >= 0) {
        if (srv && srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, c->fd);
        } else {
            (void)close(c->fd);
        }
        c->fd = -1;
    }
    free(c->rx_buf);
    free(c->tx_buf);
    memset(c, 0, sizeof(*c));
    c->fd        = -1;
    c->upload.fd = -1;
}

static int opti_conn_queue_response(OptiHttpConn           *c,
                                    const OptiHttpResponse *res,
                                    int                     keep_alive,
                                    int                     head_only) {
    OptiStrBuf  hdr;
    const char *ctype = res->content_type ? res->content_type : "application/json; charset=utf-8";
    size_t      body_wire_len = (head_only || res->status == 204 || res->status == 304) ? 0u : res->body_len;
    size_t      total;
    char       *buf;

    if (res->close_conn) {
        keep_alive = 0;
    }
    opti_sb_init(&hdr, 512u);
    opti_sb_appendf(&hdr,
                    "HTTP/1.1 %d %s\r\n"
                    "Content-Type: %s\r\n"
                    "Content-Length: %llu\r\n"
                    "X-Content-Type-Options: nosniff\r\n"
                    "%s"
                    "Connection: %s\r\n\r\n",
                    res->status, opti_http_status_text(res->status),
                    ctype,
                    (unsigned long long)res->body_len,
                    res->extra_headers,
                    keep_alive ? "keep-alive" : "close");
    if (hdr.err || !hdr.data) {
        opti_sb_free(&hdr);
        return -1;
    }
    total = hdr.len + body_wire_len;
    buf   = (char *)malloc(total);
    if (!buf) {
        opti_sb_free(&hdr);
        return -1;
    }
    memcpy(buf, hdr.data, hdr.len);
    if (body_wire_len > 0u && res->body) {
        memcpy(buf + hdr.len, res->body, body_wire_len);
    }
    opti_sb_free(&hdr);

    free(c->tx_buf);
    c->tx_buf           = buf;
    c->tx_len           = total;
    c->tx_sent          = 0u;
    c->close_after_send = keep_alive ? 0 : 1;
    return 0;
}

static void opti_conn_queue_error(OptiWebUiServer *srv, OptiHttpConn *c, int status, const char *msg) {
    OptiHttpResponse res;
    int              qrc;
    memset(&res, 0, sizeof(res));
    opti_res_json_error(&res, status, msg);
    res.close_conn = 1;
    qrc = opti_conn_queue_response(c, &res, 0, 0);
    opti_http_response_free(&res);
    if (qrc != 0) {
        opti_conn_close_srv(srv, c);
    }
}

static void opti_conn_consume_rx(OptiHttpConn *c, size_t n) {
    if (n >= c->rx_len) {
        c->rx_len = 0u;
        return;
    }
    memmove(c->rx_buf, c->rx_buf + n, c->rx_len - n);
    c->rx_len -= n;
}

static void opti_conn_feed_upload(OptiWebUiServer *srv,
                                  OptiHttpConn    *c,
                                  const char      *data,
                                  size_t           len) {
    OptiHttpResponse res;
    int              qrc;
    memset(&res, 0, sizeof(res));
    snprintf(res.extra_headers, sizeof(res.extra_headers), "Cache-Control: no-store\r\n");
    if (opti_backend_upload_write_chunk(&c->upload, data, len, &res) != 0) {
        res.close_conn = 1;
        qrc = opti_conn_queue_response(c, &res, 0, 0);
        opti_http_response_free(&res);
        if (qrc != 0) {
            opti_conn_close_srv(srv, c);
        }
        return;
    }
    if (c->upload.written_bytes >= c->upload.expected_bytes) {
        int keep_alive = c->upload.keep_alive;
        opti_backend_upload_finish(srv, &c->upload, &res);
        qrc = opti_conn_queue_response(c, &res, keep_alive, 0);
        opti_http_response_free(&res);
        if (qrc != 0) {
            opti_conn_close_srv(srv, c);
        }
    }
}

static void opti_conn_process_rx(OptiWebUiServer *srv, OptiHttpConn *c) {
    OptiHttpRequest  req;
    OptiHttpResponse res;
    size_t           head_bytes = 0u;
    int              prc;
    int              qrc;
    char            *chunk_buf = NULL;
    size_t           consumed  = 0u;

    if (c->tx_buf != NULL || c->rx_len == 0u || c->upload.active) {
        return;
    }

    prc = opti_http_parse_request(c->rx_buf, c->rx_len, &req, &head_bytes);
    if (prc == 0) {
        return; /* Need more header bytes */
    }
    if (prc < 0) {
        opti_conn_queue_error(srv, c, -prc, opti_http_status_text(-prc));
        return;
    }

    opti_copy_str(req.peer, sizeof(req.peer), c->peer);
    req.peer_loopback = c->peer_loopback;
    req.is_head       = (strcmp(req.method, "HEAD") == 0) ? 1 : 0;

    /* Stream raw binary BYO pack uploads directly to disk without buffering 32 MiB in RAM */
    if (strcmp(req.method, "POST") == 0 &&
        strcmp(req.path, "/api/backends/upload") == 0 &&
        !req.chunked) {
        size_t expected = req.has_content_length ? req.content_length : 0u;
        memset(&res, 0, sizeof(res));
        snprintf(res.extra_headers, sizeof(res.extra_headers), "Cache-Control: no-store\r\n");
        if (opti_backend_upload_begin(srv, &req, expected, &c->upload, &res) != 0) {
            res.close_conn = 1;
            qrc = opti_conn_queue_response(c, &res, 0, 0);
            opti_http_response_free(&res);
            c->rx_len = 0u;
            if (qrc != 0) {
                opti_conn_close_srv(srv, c);
            }
            return;
        }
        {
            const char *expect = opti_http_header_get(&req, "Expect");
            if (expect && opti_ascii_icontains(expect, "100-continue")) {
                static const char CONT[] = "HTTP/1.1 100 Continue\r\n\r\n";
                (void)opti_sock_send(c->fd, CONT, sizeof(CONT) - 1u);
            }
        }
        opti_conn_consume_rx(c, head_bytes);
        if (c->rx_len > 0u) {
            size_t rem  = c->upload.expected_bytes - c->upload.written_bytes;
            size_t take = c->rx_len < rem ? c->rx_len : rem;
            opti_conn_feed_upload(srv, c, c->rx_buf, take);
            if (c->active) {
                opti_conn_consume_rx(c, take);
            }
        }
        return;
    }

    if (req.chunked) {
        size_t decoded_len = 0u;
        size_t chunk_used  = 0u;
        int    crc;
        chunk_buf = (char *)malloc(OPTI_HTTP_MAX_BODY_BYTES + 1u);
        if (!chunk_buf) {
            opti_conn_queue_error(srv, c, 500, "out of memory");
            return;
        }
        crc = opti_http_decode_chunked(c->rx_buf + head_bytes, c->rx_len - head_bytes,
                                       chunk_buf, OPTI_HTTP_MAX_BODY_BYTES,
                                       &decoded_len, &chunk_used);
        if (crc == 0) {
            free(chunk_buf);
            return; /* Wait for remaining chunks */
        }
        if (crc < 0) {
            free(chunk_buf);
            opti_conn_queue_error(srv, c, -crc, opti_http_status_text(-crc));
            return;
        }
        chunk_buf[decoded_len] = '\0';
        req.body               = chunk_buf;
        req.body_len           = decoded_len;
        consumed               = head_bytes + chunk_used;
    } else if (req.has_content_length) {
        if (c->rx_len - head_bytes < req.content_length) {
            return; /* Wait for full body */
        }
        req.body     = c->rx_buf + head_bytes;
        req.body_len = req.content_length;
        consumed     = head_bytes + req.content_length;
    } else {
        req.body     = "";
        req.body_len = 0u;
        consumed     = head_bytes;
    }

    memset(&res, 0, sizeof(res));
    opti_webui_handle_request(srv, &req, &res);
    qrc = opti_conn_queue_response(c, &res, req.keep_alive, req.is_head);
    opti_http_response_free(&res);
    free(chunk_buf);
    if (qrc != 0) {
        opti_conn_close_srv(srv, c);
        return;
    }
    opti_conn_consume_rx(c, consumed);
}

/* =========================================================================
 * Socket Listener, Handoff & Background Poll Thread
 * ========================================================================= */
int opti_webui_request_handoff(uint16_t port, int timeout_ms) {
    int                fd;
    struct sockaddr_in sa;
    struct timeval     tv;
    static const char  REQ[] =
        "POST /api/shutdown HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    char               resp[256];
    ssize_t            n;

    if (port == 0u) {
        return -1;
    }
    if (timeout_ms <= 0) {
        timeout_ms = 1500;
    }
    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
    {
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    }
#endif
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(0x7F000001u); /* 127.0.0.1 */

    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    if (opti_sock_send(fd, REQ, sizeof(REQ) - 1u) <= 0) {
        close(fd);
        return -1;
    }
    n = recv(fd, resp, sizeof(resp) - 1u, 0);
    close(fd);
    if (n <= 0) {
        return -1;
    }
    resp[n] = '\0';
    return (strstr(resp, "200") != NULL) ? 0 : -1;
}

static int opti_is_fatal_listener_errno(int err) {
    if (err == EBADF || err == EINVAL || err == EPIPE) {
        return 1;
    }
#ifdef ENOTSOCK
    if (err == ENOTSOCK) return 1;
#endif
#ifdef EOPNOTSUPP
    if (err == EOPNOTSUPP) return 1;
#endif
#ifdef ENETDOWN
    if (err == ENETDOWN) return 1;
#endif
#ifdef ENETRESET
    if (err == ENETRESET) return 1;
#endif
#ifdef ESHUTDOWN
    if (err == ESHUTDOWN) return 1;
#endif
#ifdef EHOSTDOWN
    if (err == EHOSTDOWN) return 1;
#endif
#ifdef ENETUNREACH
    if (err == ENETUNREACH) return 1;
#endif
    return 0;
}

static int opti_open_listener(const char *bind_addr, uint16_t port, int *err_out) {
    int                fd;
    int                one = 1;
    struct sockaddr_in sa;

    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err_out) *err_out = errno;
        return -1;
    }
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = htons(port);
    if (inet_pton(AF_INET, bind_addr, &sa.sin_addr) != 1) {
        close(fd);
        if (err_out) *err_out = EINVAL;
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(fd, 16) != 0) {
        int e = errno;
        close(fd);
        if (err_out) *err_out = e;
        return -1;
    }
    if (opti_set_nonblock(fd) != 0) {
        int e = errno ? errno : EIO;
        close(fd);
        if (err_out) *err_out = e;
        return -1;
    }
    if (err_out) {
        *err_out = 0;
    }
    return fd;
}

static int opti_default_open_listener(void *user, const char *bind_addr, uint16_t port, int *err_out) {
    (void)user;
    return opti_open_listener(bind_addr, port, err_out);
}

static int opti_default_close_fd(void *user, int fd) {
    (void)user;
    return close(fd);
}

static int opti_default_poll_fds(void   *user,
                                 int    *fds,
                                 short  *events,
                                 short  *revents,
                                 size_t  nfds,
                                 int     timeout_ms,
                                 int    *err_out) {
    struct pollfd pfds[OPTI_HTTP_MAX_CONNS + 1u];
    size_t        i;
    int           rc;

    (void)user;
    if (nfds > OPTI_HTTP_MAX_CONNS + 1u) {
        nfds = OPTI_HTTP_MAX_CONNS + 1u;
    }
    for (i = 0u; i < nfds; ++i) {
        short pe = 0;
        if ((events[i] & OPTI_POLL_IN) != 0)  pe |= POLLIN;
        if ((events[i] & OPTI_POLL_OUT) != 0) pe |= POLLOUT;
        pfds[i].fd      = fds[i];
        pfds[i].events  = pe;
        pfds[i].revents = 0;
        revents[i]      = 0;
    }
    rc = poll(pfds, (nfds_t)nfds, timeout_ms);
    if (rc < 0) {
        if (err_out) *err_out = errno;
        return -1;
    }
    if (err_out) *err_out = 0;
    for (i = 0u; i < nfds; ++i) {
        short pr = pfds[i].revents;
        short mr = 0;
        if ((pr & POLLIN) != 0)   mr |= OPTI_POLL_IN;
        if ((pr & POLLOUT) != 0)  mr |= OPTI_POLL_OUT;
        if ((pr & POLLERR) != 0)  mr |= OPTI_POLL_ERR;
        if ((pr & POLLHUP) != 0)  mr |= OPTI_POLL_HUP;
        if ((pr & POLLNVAL) != 0) mr |= OPTI_POLL_NVAL;
        revents[i] = mr;
    }
    return rc;
}

static int opti_default_accept_client(void   *user,
                                      int     listen_fd,
                                      int    *peer_loopback_out,
                                      char   *peer_out,
                                      size_t  peer_cap,
                                      int    *err_out) {
    struct sockaddr_in peer;
    socklen_t          plen = (socklen_t)sizeof(peer);
    int                cfd;

    (void)user;
    memset(&peer, 0, sizeof(peer));
    cfd = accept(listen_fd, (struct sockaddr *)&peer, &plen);
    if (cfd < 0) {
        if (err_out) *err_out = errno;
        return -1;
    }
    if (err_out) *err_out = 0;
    if (peer_loopback_out) {
        *peer_loopback_out = ((ntohl(peer.sin_addr.s_addr) >> 24) == 127u) ? 1 : 0;
    }
    if (peer_out && peer_cap > 0u) {
        if (!inet_ntop(AF_INET, &peer.sin_addr, peer_out, (socklen_t)peer_cap)) {
            opti_copy_str(peer_out, peer_cap, "0.0.0.0");
        }
    }
    return cfd;
}

static int opti_default_set_nonblock(void *user, int fd, int *err_out) {
    (void)user;
    if (opti_set_nonblock(fd) != 0) {
        if (err_out) *err_out = errno ? errno : EIO;
        return -1;
    }
    if (err_out) *err_out = 0;
    return 0;
}

static int opti_default_get_so_error(void *user, int fd, int *so_err_out) {
    int       so_err = 0;
    socklen_t len    = (socklen_t)sizeof(so_err);
    (void)user;
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) != 0) {
        if (so_err_out) *so_err_out = errno;
        return -1;
    }
    if (so_err_out) *so_err_out = so_err;
    return 0;
}

static int opti_default_fd_valid(void *user, int fd) {
    (void)user;
    return (fd >= 0 && fcntl(fd, F_GETFD) != -1) ? 1 : 0;
}

static uint64_t opti_default_now_ms(void *user) {
    (void)user;
    return opti_monotonic_ms();
}

static void opti_default_sleep_ms(void *user, int ms) {
    (void)user;
    opti_sleep_ms(ms);
}

static void opti_io_init_defaults(OptiWebUiIoOps *io) {
    memset(io, 0, sizeof(*io));
    io->open_listener = opti_default_open_listener;
    io->close_fd      = opti_default_close_fd;
    io->poll_fds      = opti_default_poll_fds;
    io->accept_client = opti_default_accept_client;
    io->set_nonblock  = opti_default_set_nonblock;
    io->get_so_error  = opti_default_get_so_error;
    io->fd_valid      = opti_default_fd_valid;
    io->now_ms        = opti_default_now_ms;
    io->sleep_ms      = opti_default_sleep_ms;
}

static void opti_webui_logf(const OptiWebUiServer *srv,
                            uint8_t                level,
                            const char            *fmt,
                            ...) {
    char    msg[160];
    va_list ap;

    if (!srv || !fmt) {
        return;
    }
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    if (srv->callbacks.on_log_line) {
        srv->callbacks.on_log_line(srv->callbacks.user_data, level, msg);
        return;
    }
    if (srv->shm) {
        char        line[OPTI_LOG_LINE_LEN];
        const char *tag = (level <= (uint8_t)OPTI_LOG_ERROR)
                              ? "ERROR"
                              : ((level == (uint8_t)OPTI_LOG_WARN) ? "WARN" : "INFO");
        snprintf(line, sizeof(line), "[%s] [webui] %s", tag, msg);
        opti_ipc_log_push(srv->shm, line);
    }
}

static void opti_server_drop_listener(OptiWebUiServer *srv, uint64_t next_try_ms, const char *reason, int err) {
    if (srv->listen_fd >= 0) {
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, srv->listen_fd);
        } else {
            (void)close(srv->listen_fd);
        }
        srv->listen_fd = -1;
    }
    srv->listener_errors = 0;
    srv->poll_errors     = 0;
    if (err != 0) {
        __atomic_store_n(&srv->last_err, err, __ATOMIC_RELEASE);
    }
    srv->next_reopen_ms = next_try_ms;
    if (reason) {
        opti_webui_logf(srv, (uint8_t)OPTI_LOG_WARN,
                        "HTTP listener on %.63s:%u lost (%.48s, errno=%d); scheduling reopen",
                        srv->bind_addr, (unsigned int)srv->port, reason, err);
    }
}

static int opti_server_open_listener(OptiWebUiServer *srv, int *err_out) {
    int fd;
    int err = 0;

    if (!srv || !srv->io.open_listener) {
        if (err_out) *err_out = EINVAL;
        return -1;
    }
    fd = srv->io.open_listener(srv->io.user, srv->bind_addr, srv->port, &err);
    if (fd < 0) {
        if (err_out) *err_out = err ? err : EIO;
        return -1;
    }
    if (srv->io.set_nonblock && srv->io.set_nonblock(srv->io.user, fd, &err) != 0) {
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, fd);
        } else {
            (void)close(fd);
        }
        if (err_out) *err_out = err ? err : EIO;
        return -1;
    }
    if (err_out) {
        *err_out = 0;
    }
    return fd;
}

static int opti_server_rest_paused(const OptiWebUiServer *srv) {
    OptiRuntimeTelemetry tel;
    if (!srv || !srv->shm) {
        return 0;
    }
    memset(&tel, 0, sizeof(tel));
    if (opti_ipc_read_telemetry(srv->shm, &tel) != 0) {
        return 0;
    }
    return (tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDING ||
            tel.rest_mode_state == (uint32_t)OPTI_POWER_SUSPENDED)
               ? 1
               : 0;
}

static void opti_server_sweep_idle(OptiWebUiServer *srv, uint64_t now_ms) {
    size_t         i;
    const uint64_t timeout_ms = (uint64_t)OPTI_CONN_IO_TIMEOUT_SEC * 1000u;
    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        if (srv->conns[i].active &&
            now_ms >= srv->conns[i].last_activity_ms &&
            (now_ms - srv->conns[i].last_activity_ms) > timeout_ms) {
            opti_conn_close_srv(srv, &srv->conns[i]);
        }
    }
}

/*
 * Returns:
 *   1  = accepted a client (or dropped bad/overflow client safely; listener OK)
 *   0  = benign EAGAIN/EWOULDBLOCK/EINTR
 *  -1  = transient accept() error (caller increments listener_errors)
 *  -2  = fatal listener accept() error (caller drops & reopens listener)
 */
static int opti_server_accept_one(OptiWebUiServer *srv, uint64_t now_ms, int *err_out) {
    int           cfd;
    int           aerr          = 0;
    int           nb_err        = 0;
    int           peer_loopback = 0;
    char          peer_str[64];
    int           one  = 1;
    size_t        i;
    OptiHttpConn *slot = NULL;

    peer_str[0] = '\0';
    cfd = srv->io.accept_client(srv->io.user, srv->listen_fd,
                                &peer_loopback, peer_str, sizeof(peer_str), &aerr);
    if (cfd < 0) {
        if (err_out) *err_out = aerr;
        if (aerr == EAGAIN || aerr == EWOULDBLOCK || aerr == EINTR) {
            return 0;
        }
        return opti_is_fatal_listener_errno(aerr) ? -2 : -1;
    }
    if (err_out) *err_out = 0;

    if (srv->io.set_nonblock && srv->io.set_nonblock(srv->io.user, cfd, &nb_err) != 0) {
        __atomic_store_n(&srv->last_err, nb_err ? nb_err : EIO, __ATOMIC_RELEASE);
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, cfd);
        } else {
            (void)close(cfd);
        }
        return 1;
    }

    if (srv->io.accept_client == opti_default_accept_client) {
        struct timeval tv;
        tv.tv_sec  = 5;
        tv.tv_usec = 0;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        (void)setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
        (void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    }

    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        if (!srv->conns[i].active) {
            slot = &srv->conns[i];
            break;
        }
    }
    if (!slot) {
        if (srv->io.accept_client == opti_default_accept_client) {
            static const char BUSY[] =
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                "Content-Length: 31\r\nConnection: close\r\n\r\n{\"ok\":false,\"error\":\"too busy\"}";
            (void)opti_sock_send(cfd, BUSY, sizeof(BUSY) - 1u);
        }
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, cfd);
        } else {
            (void)close(cfd);
        }
        return 1;
    }

    memset(slot, 0, sizeof(*slot));
    slot->fd               = cfd;
    slot->upload.fd        = -1;
    slot->active           = 1;
    slot->last_activity_ms = now_ms;
    slot->peer_loopback    = peer_loopback;
    opti_copy_str(slot->peer, sizeof(slot->peer), peer_str[0] ? peer_str : "0.0.0.0");
    return 1;
}

int opti_webui_server_poll_once(OptiWebUiServer *srv) {
    int      fds[OPTI_HTTP_MAX_CONNS + 1u];
    short    events[OPTI_HTTP_MAX_CONNS + 1u];
    short    revents[OPTI_HTTP_MAX_CONNS + 1u];
    int      slot_map[OPTI_HTTP_MAX_CONNS + 1u];
    size_t   nfds          = 0u;
    int      has_tx        = 0;
    size_t   i;
    int      rc;
    int      perr          = 0;
    uint64_t now_ms;
    int      shutting_down;

    if (!srv || __atomic_load_n(&srv->stopping, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    now_ms        = srv->io.now_ms ? srv->io.now_ms(srv->io.user) : opti_monotonic_ms();
    shutting_down = __atomic_load_n(&srv->shutdown_requested, __ATOMIC_ACQUIRE);

    /* Listener recovery state machine: retries same bind_addr:port with capped backoff */
    if (srv->listen_fd < 0 && !shutting_down) {
        if (opti_server_rest_paused(srv)) {
            srv->reopen_backoff_ms = 250u;
            srv->next_reopen_ms    = 0u;
            srv->eaddrinuse_errors = 0;
        } else if (now_ms >= srv->next_reopen_ms) {
            int err = 0;
            int nfd = opti_server_open_listener(srv, &err);
            if (nfd >= 0) {
                srv->listen_fd            = nfd;
                srv->listener_errors      = 0;
                srv->poll_errors          = 0;
                srv->eaddrinuse_errors    = 0;
                srv->reopen_backoff_ms    = 250u;
                srv->next_reopen_ms       = 0u;
                srv->last_health_check_ms = now_ms;
                srv->last_logged_err      = 0;
                __atomic_store_n(&srv->last_err, 0, __ATOMIC_RELEASE);
                opti_webui_logf(srv, (uint8_t)OPTI_LOG_INFO,
                                "Reopened HTTP listener on %.63s:%u",
                                srv->bind_addr, (unsigned int)srv->port);
            } else {
                uint64_t backoff = srv->reopen_backoff_ms ? srv->reopen_backoff_ms : 250u;
                __atomic_store_n(&srv->last_err, err, __ATOMIC_RELEASE);
                if (err == EADDRINUSE) {
                    ++srv->eaddrinuse_errors;
                    if (srv->eaddrinuse_errors == 1 || srv->eaddrinuse_errors >= 5) {
                        opti_webui_logf(srv, (uint8_t)OPTI_LOG_WARN,
                                        "Port %.63s:%u in use (EADDRINUSE, try %d/5); not hijacking",
                                        srv->bind_addr, (unsigned int)srv->port, srv->eaddrinuse_errors);
                    }
                    if (srv->eaddrinuse_errors >= 5) {
                        __atomic_store_n(&srv->stopping, 1, __ATOMIC_RELEASE);
                        return 0;
                    }
                } else {
                    srv->eaddrinuse_errors = 0;
                    if (err != srv->last_logged_err) {
                        opti_webui_logf(srv, (uint8_t)OPTI_LOG_WARN,
                                        "HTTP listener reopen failed on %.63s:%u (errno=%d); retrying",
                                        srv->bind_addr, (unsigned int)srv->port, err);
                        srv->last_logged_err = err;
                    }
                }
                srv->next_reopen_ms    = now_ms + backoff;
                srv->reopen_backoff_ms = (backoff < 2000u) ? ((backoff * 2u > 2000u) ? 2000u : (backoff * 2u)) : 2000u;
            }
        }
    }

    if (srv->listen_fd >= 0 && !shutting_down) {
        fds[nfds]      = srv->listen_fd;
        events[nfds]   = OPTI_POLL_IN;
        revents[nfds]  = 0;
        slot_map[nfds] = -1;
        ++nfds;
    }
    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        OptiHttpConn *c = &srv->conns[i];
        if (!c->active || c->fd < 0) {
            continue;
        }
        fds[nfds]      = c->fd;
        events[nfds]   = (c->tx_buf != NULL) ? OPTI_POLL_OUT : OPTI_POLL_IN;
        revents[nfds]  = 0;
        slot_map[nfds] = (int)i;
        if (c->tx_buf != NULL) {
            has_tx = 1;
        }
        ++nfds;
    }

    if (shutting_down && (!has_tx || srv->drain_ticks >= 5)) {
        return 0;
    }
    if (shutting_down) {
        ++srv->drain_ticks;
    }

    if (nfds == 0u) {
        int step_ms = 100;
        if (!shutting_down && srv->listen_fd < 0 && srv->next_reopen_ms > now_ms) {
            uint64_t rem = srv->next_reopen_ms - now_ms;
            if (rem < (uint64_t)step_ms) {
                step_ms = (int)rem;
            }
        }
        if (step_ms < 1) {
            step_ms = 1;
        }
        if (srv->io.sleep_ms) {
            srv->io.sleep_ms(srv->io.user, step_ms);
        }
        now_ms = srv->io.now_ms ? srv->io.now_ms(srv->io.user) : opti_monotonic_ms();
        opti_server_sweep_idle(srv, now_ms);
        return 1;
    }

    rc = srv->io.poll_fds(srv->io.user, fds, events, revents, nfds, 100, &perr);
    now_ms = srv->io.now_ms ? srv->io.now_ms(srv->io.user) : opti_monotonic_ms();

    if (rc < 0) {
        if (perr == EINTR) {
            return 1;
        }
        __atomic_store_n(&srv->last_err, perr, __ATOMIC_RELEASE);
        if (srv->io.fd_valid) {
            for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
                if (srv->conns[i].active && srv->conns[i].fd >= 0 &&
                    !srv->io.fd_valid(srv->io.user, srv->conns[i].fd)) {
                    opti_conn_close_srv(srv, &srv->conns[i]);
                }
            }
        }
        opti_server_sweep_idle(srv, now_ms);
        ++srv->poll_errors;
        if (srv->listen_fd >= 0 &&
            (opti_is_fatal_listener_errno(perr) ||
             srv->poll_errors >= 5 ||
             (srv->io.fd_valid && !srv->io.fd_valid(srv->io.user, srv->listen_fd)))) {
            opti_server_drop_listener(srv, now_ms, "poll error", perr);
        }
        if (srv->io.sleep_ms) {
            srv->io.sleep_ms(srv->io.user, 50);
        }
        return 1;
    }

    srv->poll_errors = 0;

    if (rc == 0 && srv->listen_fd >= 0 && !shutting_down && srv->io.get_so_error &&
        now_ms >= srv->last_health_check_ms &&
        (now_ms - srv->last_health_check_ms) >= 2000u) {
        int so_err = 0;
        srv->last_health_check_ms = now_ms;
        if (srv->io.get_so_error(srv->io.user, srv->listen_fd, &so_err) != 0 ||
            (so_err != 0 && opti_is_fatal_listener_errno(so_err))) {
            opti_server_drop_listener(srv, now_ms, "SO_ERROR health check", so_err);
        }
    }

    for (i = 0u; i < nfds; ++i) {
        short rev = revents[i];
        if (rev == 0) {
            continue;
        }
        if (slot_map[i] == -1) {
            if ((rev & OPTI_POLL_NVAL) != 0) {
                opti_server_drop_listener(srv, now_ms, "POLLNVAL", EBADF);
            } else if ((rev & (OPTI_POLL_ERR | OPTI_POLL_HUP)) != 0) {
                int so_err = 0;
                int fatal  = 0;
                if (srv->io.get_so_error) {
                    if (srv->io.get_so_error(srv->io.user, srv->listen_fd, &so_err) != 0 ||
                        (so_err != 0 && opti_is_fatal_listener_errno(so_err))) {
                        fatal = 1;
                    }
                }
                ++srv->listener_errors;
                if (fatal || srv->listener_errors >= 5) {
                    opti_server_drop_listener(srv, now_ms, "POLLERR/POLLHUP", so_err);
                } else if (srv->io.sleep_ms) {
                    srv->io.sleep_ms(srv->io.user, 20);
                }
            } else if ((rev & OPTI_POLL_IN) != 0) {
                int aerr = 0;
                int arc  = opti_server_accept_one(srv, now_ms, &aerr);
                if (arc > 0) {
                    srv->listener_errors = 0;
                } else if (arc == -2) {
                    opti_server_drop_listener(srv, now_ms, "fatal accept error", aerr);
                } else if (arc == -1) {
                    __atomic_store_n(&srv->last_err, aerr, __ATOMIC_RELEASE);
                    ++srv->listener_errors;
                    if (srv->listener_errors >= 5) {
                        opti_server_drop_listener(srv, now_ms, "repeated accept error", aerr);
                    } else if (srv->io.sleep_ms) {
                        srv->io.sleep_ms(srv->io.user, 20);
                    }
                }
            }
            continue;
        }

        {
            OptiHttpConn *c = &srv->conns[slot_map[i]];
            if (!c->active) {
                continue;
            }
            if ((rev & (OPTI_POLL_ERR | OPTI_POLL_NVAL)) != 0 ||
                ((rev & OPTI_POLL_HUP) != 0 && c->tx_buf != NULL)) {
                opti_conn_close_srv(srv, c);
                continue;
            }
            if ((rev & OPTI_POLL_OUT) != 0 && c->tx_buf != NULL) {
                ssize_t w = opti_sock_send(c->fd, c->tx_buf + c->tx_sent, c->tx_len - c->tx_sent);
                if (w > 0) {
                    c->tx_sent         += (size_t)w;
                    c->last_activity_ms = now_ms;
                    if (c->tx_sent >= c->tx_len) {
                        free(c->tx_buf);
                        c->tx_buf  = NULL;
                        c->tx_len  = 0u;
                        c->tx_sent = 0u;
                        if (c->close_after_send) {
                            opti_conn_close_srv(srv, c);
                            continue;
                        }
                        /* Handle pipelined request if already buffered */
                        if (c->rx_len > 0u) {
                            opti_conn_process_rx(srv, c);
                        }
                    }
                } else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    opti_conn_close_srv(srv, c);
                    continue;
                }
            }
            if ((rev & (OPTI_POLL_IN | OPTI_POLL_HUP)) != 0 && c->active && c->tx_buf == NULL) {
                char rx_tmp[4096];
                if (c->upload.active) {
                    size_t  rem  = c->upload.expected_bytes - c->upload.written_bytes;
                    size_t  want = rem < sizeof(rx_tmp) ? rem : sizeof(rx_tmp);
                    ssize_t r    = recv(c->fd, rx_tmp, want, 0);
                    if (r > 0) {
                        c->last_activity_ms = now_ms;
                        opti_conn_feed_upload(srv, c, rx_tmp, (size_t)r);
                    } else if (r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                        opti_conn_close_srv(srv, c);
                        continue;
                    }
                } else {
                    size_t  max_rx = OPTI_HTTP_MAX_HEADER_BYTES + OPTI_HTTP_MAX_BODY_BYTES + 2048u;
                    ssize_t r      = recv(c->fd, rx_tmp, sizeof(rx_tmp), 0);
                    if (r > 0) {
                        size_t need = c->rx_len + (size_t)r;
                        c->last_activity_ms = now_ms;
                        if (need > max_rx) {
                            opti_conn_queue_error(srv, c, 413, "Payload Too Large");
                        } else {
                            if (need > c->rx_cap) {
                                size_t ncap = c->rx_cap ? c->rx_cap * 2u : 8192u;
                                char  *nb;
                                while (ncap < need) {
                                    ncap *= 2u;
                                }
                                if (ncap > max_rx) {
                                    ncap = max_rx;
                                }
                                nb = (char *)realloc(c->rx_buf, ncap);
                                if (!nb) {
                                    opti_conn_close_srv(srv, c);
                                    continue;
                                }
                                c->rx_buf = nb;
                                c->rx_cap = ncap;
                            }
                            memcpy(c->rx_buf + c->rx_len, rx_tmp, (size_t)r);
                            c->rx_len += (size_t)r;
                            opti_conn_process_rx(srv, c);
                        }
                    } else if (r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                        opti_conn_close_srv(srv, c);
                        continue;
                    }
                }
            }
        }
    }

    opti_server_sweep_idle(srv, now_ms);
    return 1;
}

static void *opti_server_thread(void *arg) {
    OptiWebUiServer *srv = (OptiWebUiServer *)arg;
    size_t           i;

    while (opti_webui_server_poll_once(srv) > 0) {
    }

    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        if (srv->conns[i].active) {
            opti_conn_close_srv(srv, &srv->conns[i]);
        }
    }
    if (srv->listen_fd >= 0) {
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, srv->listen_fd);
        } else {
            (void)close(srv->listen_fd);
        }
        srv->listen_fd = -1;
    }
    __atomic_store_n(&srv->running, 0, __ATOMIC_RELEASE);
    return NULL;
}

/* =========================================================================
 * Server Creation, Start, Stop & Singleton Daemon Wrappers
 * ========================================================================= */
static OptiWebUiServer *opti_webui_alloc(const OptiWebUiOptions *opts) {
    OptiWebUiServer *srv;
    size_t           i;
    if (!opts) {
        return NULL;
    }
    srv = (OptiWebUiServer *)calloc(1u, sizeof(*srv));
    if (!srv) {
        return NULL;
    }
    srv->shm               = opts->shm;
    srv->callbacks         = opts->callbacks;
    srv->listen_fd         = -1;
    srv->reopen_backoff_ms = 250u;
    opti_io_init_defaults(&srv->io);
    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        srv->conns[i].fd        = -1;
        srv->conns[i].upload.fd = -1;
    }
    opti_copy_str(srv->bind_addr, sizeof(srv->bind_addr),
                  (opts->bind_addr && opts->bind_addr[0]) ? opts->bind_addr : "0.0.0.0");
    opti_copy_str(srv->data_dir, sizeof(srv->data_dir),
                  (opts->data_dir && opts->data_dir[0]) ? opts->data_dir : OPTI_DEFAULT_DATA_DIR);
    opti_copy_str(srv->profiles_dir, sizeof(srv->profiles_dir),
                  (opts->profiles_dir && opts->profiles_dir[0]) ? opts->profiles_dir : OPTI_DEFAULT_PROFILES_DIR);
    opti_copy_str(srv->logs_dir, sizeof(srv->logs_dir),
                  (opts->logs_dir && opts->logs_dir[0]) ? opts->logs_dir : OPTI_DEFAULT_LOGS_DIR);
    if (opts->backends_dir && opts->backends_dir[0]) {
        opti_copy_str(srv->backends_dir, sizeof(srv->backends_dir), opts->backends_dir);
    } else if (opts->data_dir && opts->data_dir[0]) {
        snprintf(srv->backends_dir, sizeof(srv->backends_dir), "%.240s/backends", opts->data_dir);
    } else {
        opti_copy_str(srv->backends_dir, sizeof(srv->backends_dir), OPTI_DEFAULT_SHADERS_DIR);
    }
    srv->port = opts->port ? opts->port : (uint16_t)OPTI_DEFAULT_HTTP_PORT;
    return srv;
}

OptiWebUiServer *opti_webui_create_headless(const OptiWebUiOptions *opts) {
    OptiWebUiServer *srv = opti_webui_alloc(opts);
    if (srv) {
        srv->headless = 1;
        __atomic_store_n(&srv->running, 1, __ATOMIC_RELEASE);
    }
    return srv;
}

void opti_webui_destroy_headless(OptiWebUiServer *srv) {
    size_t i;
    if (!srv) {
        return;
    }
    for (i = 0u; i < OPTI_HTTP_MAX_CONNS; ++i) {
        if (srv->conns[i].active) {
            opti_conn_close_srv(srv, &srv->conns[i]);
        }
    }
    free(srv);
}

void opti_webui_server_set_io_ops(OptiWebUiServer *srv, const OptiWebUiIoOps *ops) {
    if (!srv) {
        return;
    }
    if (!ops) {
        opti_io_init_defaults(&srv->io);
        return;
    }
    srv->io = *ops;
    if (!srv->io.open_listener) srv->io.open_listener = opti_default_open_listener;
    if (!srv->io.close_fd)      srv->io.close_fd      = opti_default_close_fd;
    if (!srv->io.poll_fds)      srv->io.poll_fds      = opti_default_poll_fds;
    if (!srv->io.accept_client) srv->io.accept_client = opti_default_accept_client;
    if (!srv->io.set_nonblock)  srv->io.set_nonblock  = opti_default_set_nonblock;
    if (!srv->io.get_so_error)  srv->io.get_so_error  = opti_default_get_so_error;
    if (!srv->io.fd_valid)      srv->io.fd_valid      = opti_default_fd_valid;
    if (!srv->io.now_ms)        srv->io.now_ms        = opti_default_now_ms;
    if (!srv->io.sleep_ms)      srv->io.sleep_ms      = opti_default_sleep_ms;
}

void opti_webui_server_set_listen_fd_for_test(OptiWebUiServer *srv, int fd) {
    if (srv) {
        srv->listen_fd = fd;
    }
}

int opti_webui_server_get_listen_fd_for_test(const OptiWebUiServer *srv) {
    return srv ? srv->listen_fd : -1;
}

OptiWebUiServer *opti_webui_server_start_ex(const OptiWebUiOptions *opts, int *err_out) {
    OptiWebUiServer *srv;
    uint16_t         base_port;
    uint16_t         span;
    uint16_t         offset;
    int              fd = -1;
    int              err = 0;
    pthread_attr_t   attr;

    if (err_out) {
        *err_out = 0;
    }
    srv = opti_webui_alloc(opts);
    if (!srv) {
        if (err_out) *err_out = ENOMEM;
        return NULL;
    }
#ifdef SIGPIPE
    (void)signal(SIGPIPE, SIG_IGN);
#endif
    base_port = srv->port;
    span      = opts->fallback_ports ? opts->fallback_ports : (uint16_t)OPTI_WEBUI_FALLBACK_SPAN;

    /* Try primary port first; attempt clean loopback /api/shutdown handoff if busy */
    fd = opti_open_listener(srv->bind_addr, base_port, &err);
    if (fd < 0 && err == EADDRINUSE && opts->attempt_handoff) {
        int attempt;
        (void)opti_webui_request_handoff(base_port, 1200);
        for (attempt = 0; attempt < 15 && fd < 0; ++attempt) {
            opti_sleep_ms(100);
            fd = opti_open_listener(srv->bind_addr, base_port, &err);
        }
    }

    /* Automatic fallback ports (e.g. 8788..8795) if primary remains busy */
    if (fd < 0 && err == EADDRINUSE) {
        for (offset = 1u; offset <= span && (uint32_t)base_port + offset <= 65535u; ++offset) {
            uint16_t cand = (uint16_t)(base_port + offset);
            fd = opti_open_listener(srv->bind_addr, cand, &err);
            if (fd >= 0) {
                srv->port = cand;
                break;
            }
        }
    }

    if (fd < 0) {
        if (err_out) *err_out = err ? err : EIO;
        free(srv);
        return NULL;
    }

    srv->listen_fd            = fd;
    srv->last_health_check_ms = opti_monotonic_ms();
    __atomic_store_n(&srv->last_err, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&srv->running, 1, __ATOMIC_RELEASE);

    pthread_attr_init(&attr);
    (void)pthread_attr_setstacksize(&attr, 256u * 1024u);
    {
        int prc = pthread_create(&srv->thread, &attr, opti_server_thread, srv);
        if (prc != 0) {
            pthread_attr_destroy(&attr);
            close(srv->listen_fd);
            srv->listen_fd = -1;
            __atomic_store_n(&srv->running, 0, __ATOMIC_RELEASE);
            free(srv);
            if (err_out) *err_out = prc;
            return NULL;
        }
    }
    pthread_attr_destroy(&attr);
    srv->has_thread = 1;

    opti_webui_logf(srv, (uint8_t)OPTI_LOG_INFO,
                    "HTTP configurator listening on %.63s:%u",
                    srv->bind_addr, (unsigned int)srv->port);
    return srv;
}

OptiWebUiServer *opti_webui_server_start(const OptiWebUiOptions *opts) {
    return opti_webui_server_start_ex(opts, NULL);
}

void opti_webui_server_stop(OptiWebUiServer *srv) {
    if (!srv) {
        return;
    }
    __atomic_store_n(&srv->stopping, 1, __ATOMIC_RELEASE);
    if (srv->has_thread) {
        (void)pthread_join(srv->thread, NULL);
        srv->has_thread = 0;
    }
    if (srv->listen_fd >= 0) {
        if (srv->io.close_fd) {
            (void)srv->io.close_fd(srv->io.user, srv->listen_fd);
        } else {
            (void)close(srv->listen_fd);
        }
        srv->listen_fd = -1;
    }
    free(srv);
}

int opti_webui_server_is_running(const OptiWebUiServer *srv) {
    return srv ? __atomic_load_n(&srv->running, __ATOMIC_ACQUIRE) : 0;
}

uint16_t opti_webui_server_get_port(const OptiWebUiServer *srv) {
    return srv ? srv->port : 0u;
}

int opti_webui_server_last_error(const OptiWebUiServer *srv) {
    return srv ? __atomic_load_n(&srv->last_err, __ATOMIC_ACQUIRE) : 0;
}

int opti_webui_server_shutdown_requested(const OptiWebUiServer *srv) {
    return srv ? __atomic_load_n(&srv->shutdown_requested, __ATOMIC_ACQUIRE) : 0;
}

/* =========================================================================
 * Singleton Daemon Convenience API (for src/loader/main.c)
 * ========================================================================= */
static OptiWebUiServer   *g_singleton_srv      = NULL;
static OptiWebUiCallbacks g_singleton_cbs;
static int                g_singleton_last_err = 0;
static pthread_mutex_t    g_singleton_mtx      = PTHREAD_MUTEX_INITIALIZER;

void opti_webui_set_callbacks(const OptiWebUiCallbacks *cbs) {
    pthread_mutex_lock(&g_singleton_mtx);
    if (cbs) {
        g_singleton_cbs = *cbs;
        if (g_singleton_srv) {
            g_singleton_srv->callbacks = *cbs;
        }
    } else {
        memset(&g_singleton_cbs, 0, sizeof(g_singleton_cbs));
    }
    pthread_mutex_unlock(&g_singleton_mtx);
}

int opti_webui_start_ex(OptiSharedState *shm,
                        uint16_t         port,
                        int              lan_enabled,
                        int              attempt_handoff,
                        int             *err_out) {
    OptiWebUiOptions opts;
    OptiWebUiServer *srv;
    OptiWebUiServer *dead_srv = NULL;
    int              err      = 0;

    pthread_mutex_lock(&g_singleton_mtx);
    if (g_singleton_srv) {
        if (opti_webui_server_is_running(g_singleton_srv)) {
            pthread_mutex_unlock(&g_singleton_mtx);
            if (err_out) *err_out = 0;
            return 0;
        }
        /* Reap exited server thread before restarting */
        dead_srv        = g_singleton_srv;
        g_singleton_srv = NULL;
    }
    memset(&opts, 0, sizeof(opts));
    opts.shm             = shm;
    opts.bind_addr       = lan_enabled ? "0.0.0.0" : "127.0.0.1";
    opts.port            = port ? port : (uint16_t)OPTI_DEFAULT_HTTP_PORT;
    opts.fallback_ports  = (uint16_t)OPTI_WEBUI_FALLBACK_SPAN;
    opts.attempt_handoff = attempt_handoff ? 1u : 0u;
    opts.callbacks       = g_singleton_cbs;
    pthread_mutex_unlock(&g_singleton_mtx);

    if (dead_srv) {
        opti_webui_server_stop(dead_srv);
    }

    srv = opti_webui_server_start_ex(&opts, &err);

    pthread_mutex_lock(&g_singleton_mtx);
    if (srv) {
        if (g_singleton_srv) {
            pthread_mutex_unlock(&g_singleton_mtx);
            opti_webui_server_stop(srv);
            if (err_out) *err_out = 0;
            return 0;
        }
        g_singleton_srv      = srv;
        g_singleton_last_err = 0;
    } else {
        g_singleton_last_err = err;
    }
    pthread_mutex_unlock(&g_singleton_mtx);

    if (err_out) {
        *err_out = err;
    }
    return srv ? 0 : -1;
}

int opti_webui_start(OptiSharedState *shm, uint16_t port, int lan_enabled) {
    return opti_webui_start_ex(shm, port, lan_enabled, 1, NULL);
}

void opti_webui_stop(void) {
    OptiWebUiServer *srv;
    pthread_mutex_lock(&g_singleton_mtx);
    srv             = g_singleton_srv;
    g_singleton_srv = NULL;
    pthread_mutex_unlock(&g_singleton_mtx);
    if (srv) {
        opti_webui_server_stop(srv);
    }
}

int opti_webui_is_running(void) {
    int r = 0;
    pthread_mutex_lock(&g_singleton_mtx);
    if (g_singleton_srv) {
        r = opti_webui_server_is_running(g_singleton_srv);
    }
    pthread_mutex_unlock(&g_singleton_mtx);
    return r;
}

uint16_t opti_webui_active_port(void) {
    uint16_t p = 0u;
    pthread_mutex_lock(&g_singleton_mtx);
    if (g_singleton_srv && opti_webui_server_is_running(g_singleton_srv)) {
        p = opti_webui_server_get_port(g_singleton_srv);
    }
    pthread_mutex_unlock(&g_singleton_mtx);
    return p;
}

int opti_webui_last_error(void) {
    int e = 0;
    pthread_mutex_lock(&g_singleton_mtx);
    if (g_singleton_srv) {
        e = opti_webui_server_last_error(g_singleton_srv);
    } else {
        e = g_singleton_last_err;
    }
    pthread_mutex_unlock(&g_singleton_mtx);
    return e;
}

int opti_webui_is_shutdown_requested(void) {
    int r = 0;
    pthread_mutex_lock(&g_singleton_mtx);
    if (g_singleton_srv) {
        r = opti_webui_server_shutdown_requested(g_singleton_srv);
    }
    pthread_mutex_unlock(&g_singleton_mtx);
    return r;
}
