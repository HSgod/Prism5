/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Embedded zero-dependency POSIX HTTP/1.1 server & REST API for Prism5.
 * Runs exclusively in a background loader thread and communicates lock-free via
 * OptiSharedState (include/opti_ipc.h). Never blocks the game's render thread.
 */

#ifndef OPTI_WEBUI_HTTP_SERVER_H
#define OPTI_WEBUI_HTTP_SERVER_H

#include <stddef.h>
#include <stdint.h>

#include "opti_adapter.h"
#include "opti_config.h"
#include "opti_ipc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Limits & Constants
 * ========================================================================= */
#define OPTI_HTTP_MAX_HEADERS         32u
#define OPTI_HTTP_MAX_HEADER_BYTES    8192u
#define OPTI_HTTP_MAX_BODY_BYTES      65536u
#define OPTI_HTTP_MAX_METHOD_LEN      16u
#define OPTI_HTTP_MAX_PATH_LEN        256u
#define OPTI_HTTP_MAX_QUERY_LEN       512u
#define OPTI_HTTP_MAX_CONNS           16u
#define OPTI_WEBUI_MAX_PROFILE_BYTES      32768u
#define OPTI_WEBUI_FALLBACK_SPAN          8u
#define OPTI_BACKEND_MAX_MANIFEST_BYTES   (256u * 1024u)
#define OPTI_BACKEND_MAX_OFFSETS_BYTES    (64u * 1024u)
#define OPTI_BACKEND_MAX_LUT_BYTES        (1024u * 1024u)
#define OPTI_BACKEND_MAX_SPV_BYTES        (2u * 1024u * 1024u)
#define OPTI_BACKEND_MAX_WEIGHTS_BYTES    (32u * 1024u * 1024u)

/* =========================================================================
 * Built-in Profile Descriptor & Server Integration Callbacks
 * ========================================================================= */
typedef struct OptiWebUiProfileEntry {
    const char *id;
    const char *game_name;
    const char *title_ids;   /* Comma-separated TitleIDs, e.g. "PPSA07783,PPSA07784" */
    const char *engine;
    const char *ini_text;    /* Optional raw INI text (may be NULL) */
    size_t      ini_len;
    uint8_t     is_embedded;
    uint8_t     _pad[7];
} OptiWebUiProfileEntry;

typedef struct OptiWebUiCallbacks {
    /* Called after POST /api/config clamps & writes to IPC (e.g. persist config.ini). */
    int    (*on_config_saved)(void *user, const OptiConfig *cfg);
    /* Called when a loopback POST /api/shutdown handoff arrives. */
    void   (*on_shutdown_requested)(void *user);
    /* Optional enumerator for profiles compiled into the ELF. Returns count written. */
    size_t (*list_builtin_profiles)(void *user, OptiWebUiProfileEntry *out, size_t max_out);
    /* Called after a custom profile is saved or removed on disk. */
    void   (*on_profiles_changed)(void *user, const char *title_id);
    /* Optional structured logger (writes listener diagnostics to disk + IPC ring). */
    void   (*on_log_line)(void *user, uint8_t level, const char *msg);
    void    *user_data;
    /* Optional paired callbacks serialize POST through persistence with game changes. */
    int (*begin_config_edit)(void *user);
    void (*end_config_edit)(void *user);
} OptiWebUiCallbacks;

typedef struct OptiWebUiOptions {
    OptiSharedState   *shm;             /* Required: shared IPC state */
    const char        *bind_addr;       /* NULL -> "0.0.0.0" (or "127.0.0.1" if LAN disabled) */
    uint16_t           port;            /* 0 -> OPTI_DEFAULT_HTTP_PORT (8787) */
    uint16_t           fallback_ports;  /* 0 -> OPTI_WEBUI_FALLBACK_SPAN (try port..port+8) */
    const char        *data_dir;        /* NULL -> OPTI_DEFAULT_DATA_DIR */
    const char        *profiles_dir;    /* NULL -> OPTI_DEFAULT_PROFILES_DIR */
    const char        *logs_dir;        /* NULL -> OPTI_DEFAULT_LOGS_DIR */
    const char        *backends_dir;    /* NULL -> <data_dir>/backends (OPTI_DEFAULT_SHADERS_DIR) */
    uint8_t            attempt_handoff; /* 1 = send loopback POST /api/shutdown on EADDRINUSE */
    uint8_t            _pad[3];
    OptiWebUiCallbacks callbacks;
} OptiWebUiOptions;

typedef struct OptiWebUiServer OptiWebUiServer;

/* =========================================================================
 * Simple Singleton Daemon API (called directly by src/loader/main.c)
 * ========================================================================= */
int      opti_webui_start(OptiSharedState *shm, uint16_t port, int lan_enabled);
int      opti_webui_start_ex(OptiSharedState *shm,
                             uint16_t         port,
                             int              lan_enabled,
                             int              attempt_handoff,
                             int             *err_out);
void     opti_webui_stop(void);
int      opti_webui_is_running(void);
uint16_t opti_webui_active_port(void);
int      opti_webui_last_error(void);
int      opti_webui_is_shutdown_requested(void);
void     opti_webui_set_callbacks(const OptiWebUiCallbacks *cbs);

/* =========================================================================
 * Instance Lifecycle API (full options, custom dirs & host testing)
 * ========================================================================= */
OptiWebUiServer *opti_webui_server_start(const OptiWebUiOptions *opts);
OptiWebUiServer *opti_webui_server_start_ex(const OptiWebUiOptions *opts, int *err_out);
void             opti_webui_server_stop(OptiWebUiServer *srv);
int              opti_webui_server_is_running(const OptiWebUiServer *srv);
uint16_t         opti_webui_server_get_port(const OptiWebUiServer *srv);
int              opti_webui_server_last_error(const OptiWebUiServer *srv);
int              opti_webui_server_shutdown_requested(const OptiWebUiServer *srv);

/*
 * Sends a loopback-only POST /api/shutdown to 127.0.0.1:<port> so a newly sent
 * prism5.elf cleanly replaces an older running instance.
 * Returns 0 if the previous instance acknowledged HTTP 200, negative otherwise.
 */
int              opti_webui_request_handoff(uint16_t port, int timeout_ms);

/* =========================================================================
 * HTTP Request / Response Structures (also exposed for host unit tests)
 * ========================================================================= */
typedef struct OptiHttpHeader {
    char name[64];
    char value[256];
} OptiHttpHeader;

typedef struct OptiHttpRequest {
    char           method[OPTI_HTTP_MAX_METHOD_LEN];
    char           path[OPTI_HTTP_MAX_PATH_LEN];
    char           query[OPTI_HTTP_MAX_QUERY_LEN];
    char           peer[64];
    int            http_minor;
    int            keep_alive;
    int            chunked;
    int            has_content_length;
    size_t         content_length;
    int            peer_loopback;
    int            is_head;
    OptiHttpHeader headers[OPTI_HTTP_MAX_HEADERS];
    size_t         header_count;
    const char    *body;
    size_t         body_len;
} OptiHttpRequest;

typedef struct OptiHttpResponse {
    int         status;
    const char *content_type;
    char        extra_headers[512];
    char       *body;        /* Heap-allocated when body_owned == 1, else static asset */
    size_t      body_len;
    int         body_owned;
    int         close_conn;
} OptiHttpResponse;

/* =========================================================================
 * Testable Parser, Codec, Validator & Direct Router APIs
 * ========================================================================= */

/*
 * Parse HTTP/1.x request head from raw[0..raw_len).
 * Returns:
 *   1  = complete head parsed (*header_bytes_out set to offset after \r\n\r\n)
 *   0  = incomplete (need more bytes)
 *  -400, -405, -413, -414, -431 = corresponding HTTP error status
 */
int opti_http_parse_request(const char      *raw,
                            size_t           raw_len,
                            OptiHttpRequest *out,
                            size_t          *header_bytes_out);

/*
 * Decode HTTP/1.1 Transfer-Encoding: chunked payload.
 * Returns 1 when complete, 0 when more data needed, -400 malformed, -413 too large.
 */
int opti_http_decode_chunked(const char *src,
                             size_t      src_len,
                             char       *dst,
                             size_t      dst_cap,
                             size_t     *out_len,
                             size_t     *consumed_out);

const char *opti_http_header_get(const OptiHttpRequest *req, const char *name);
int         opti_http_query_get(const char *query, const char *key, char *out, size_t out_cap);

/* Strict TitleID / profile identifier sanitizer (blocks path traversal). Returns 1 if safe. */
int opti_webui_validate_title_id(const char *title_id);

/* Builds "<profiles_dir>/<title_id>.ini" strictly after validation. Returns 0 on success. */
int opti_webui_safe_profile_path(const char *profiles_dir,
                                 const char *title_id,
                                 char       *out_path,
                                 size_t      out_cap);

/* Validates uploaded profile INI text (size, NUL bytes, printable chars). Returns 0 if valid. */
int opti_webui_validate_ini_content(const char *content,
                                    size_t      len,
                                    char       *err_buf,
                                    size_t      err_cap);

/* Strict BYO Custom ML backend pack ID & filename validators (blocks traversal / .dll / .exe / .so / .prx). */
int opti_webui_validate_backend_id(const char *pack_id);
int opti_webui_validate_backend_filename(const char *filename, size_t *max_bytes_out);

/* JSON serialization & strict config deserialization / validation */
int opti_json_serialize_config(const OptiConfig *cfg, char *out, size_t out_cap);
int opti_json_serialize_status(const OptiSharedState *shm,
                               uint16_t               http_port,
                               char                  *out,
                               size_t                 out_cap);
int opti_json_serialize_probe(const OptiProbeResult *probe,
                              const char            *active_title_id,
                              char                  *out,
                              size_t                 out_cap);

/*
 * Parses a JSON object into cfg_in_out (partial updates supported), validates types & enums,
 * and clamps numeric fields via opti_config_clamp().
 * Sets *clamped_out = 1 if any value was clamped; *reset_history_out = 1 if requested.
 * Returns 0 on success, -1 on invalid JSON / bad types / unknown enum (err_buf populated).
 */
int opti_json_parse_config_update(const char *json,
                                  size_t      json_len,
                                  OptiConfig *cfg_in_out,
                                  int        *clamped_out,
                                  int        *reset_history_out,
                                  char       *err_buf,
                                  size_t      err_cap);

/* Direct in-process server creation (no listening socket) & request dispatch for unit tests */
OptiWebUiServer *opti_webui_create_headless(const OptiWebUiOptions *opts);
void             opti_webui_destroy_headless(OptiWebUiServer *srv);
void             opti_webui_handle_request(OptiWebUiServer        *srv,
                                           const OptiHttpRequest  *req,
                                           OptiHttpResponse       *res);
void             opti_http_response_free(OptiHttpResponse *res);

/* Portable poll event bits & deterministic I/O hook surface for host unit tests */
#define OPTI_POLL_IN   ((short)(1 << 0))
#define OPTI_POLL_OUT  ((short)(1 << 1))
#define OPTI_POLL_ERR  ((short)(1 << 2))
#define OPTI_POLL_HUP  ((short)(1 << 3))
#define OPTI_POLL_NVAL ((short)(1 << 4))

typedef struct OptiWebUiIoOps {
    int      (*open_listener)(void *user, const char *bind_addr, uint16_t port, int *err_out);
    int      (*close_fd)(void *user, int fd);
    int      (*poll_fds)(void   *user,
                         int    *fds,
                         short  *events,
                         short  *revents,
                         size_t  nfds,
                         int     timeout_ms,
                         int    *err_out);
    int      (*accept_client)(void   *user,
                              int     listen_fd,
                              int    *peer_loopback_out,
                              char   *peer_out,
                              size_t  peer_cap,
                              int    *err_out);
    int      (*set_nonblock)(void *user, int fd, int *err_out);
    int      (*get_so_error)(void *user, int fd, int *so_err_out);
    int      (*fd_valid)(void *user, int fd);
    uint64_t (*now_ms)(void *user);
    void     (*sleep_ms)(void *user, int ms);
    void      *user;
} OptiWebUiIoOps;

void opti_webui_server_set_io_ops(OptiWebUiServer *srv, const OptiWebUiIoOps *ops);
void opti_webui_server_set_listen_fd_for_test(OptiWebUiServer *srv, int fd);
int  opti_webui_server_get_listen_fd_for_test(const OptiWebUiServer *srv);
int  opti_webui_server_poll_once(OptiWebUiServer *srv);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_WEBUI_HTTP_SERVER_H */
