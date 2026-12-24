/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Host unit & loopback integration tests for Prism5 Web UI & HTTP server.
 * Verifies HTTP/1.1 parser, chunked decoding, JSON codec, strict config validation
 * & bounds clamping, profile upload path-traversal protection, all REST routes,
 * port fallback, and loopback-only /api/shutdown reload handoff.
 */

#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "http_server.h"
#include "opti_adapter.h"
#include "opti_config.h"
#include "opti_ipc.h"

#if defined(__GNUC__) || defined(__clang__)
#define OPTI_TEST_NOINLINE __attribute__((noinline))
#else
#define OPTI_TEST_NOINLINE
#endif

static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define ASSERT_TRUE(cond, msg) do {                                                \
    ++g_tests_run;                                                                 \
    if (!(cond)) {                                                                 \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
        ++g_tests_failed;                                                          \
        return;                                                                    \
    }                                                                              \
} while (0)

#define ASSERT_EQ_INT(a, b, msg) do {                                              \
    int _a = (int)(a), _b = (int)(b);                                              \
    ++g_tests_run;                                                                 \
    if (_a != _b) {                                                                \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %d, expected %d)\n",                \
                __FILE__, __LINE__, (msg), _a, _b);                                \
        ++g_tests_failed;                                                          \
        return;                                                                    \
    }                                                                              \
} while (0)

#define ASSERT_NEAR(a, b, eps, msg) do {                                           \
    double _a = (double)(a), _b = (double)(b);                                     \
    ++g_tests_run;                                                                 \
    if (fabs(_a - _b) > (eps)) {                                                   \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %.4f, expected %.4f)\n",            \
                __FILE__, __LINE__, (msg), _a, _b);                                \
        ++g_tests_failed;                                                          \
        return;                                                                    \
    }                                                                              \
} while (0)

static OPTI_TEST_NOINLINE void test_http_parser(void) {
    OptiHttpRequest req;
    size_t          hbytes = 0u;
    int             rc;
    char            val[64];

    /* 1. Valid GET with query string & headers */
    {
        const char *raw =
            "GET /api/profiles?id=PPSA07783&mode=raw%20text HTTP/1.1\r\n"
            "Host: 192.168.1.50:8787\r\n"
            "Connection: keep-alive\r\n"
            "X-Test:  hello world \r\n\r\n";
        rc = opti_http_parse_request(raw, strlen(raw), &req, &hbytes);
        ASSERT_EQ_INT(rc, 1, "parse valid GET");
        ASSERT_EQ_INT((int)hbytes, (int)strlen(raw), "header bytes match");
        ASSERT_TRUE(strcmp(req.method, "GET") == 0, "method GET");
        ASSERT_TRUE(strcmp(req.path, "/api/profiles") == 0, "path /api/profiles");
        ASSERT_EQ_INT(req.keep_alive, 1, "HTTP/1.1 keep-alive default");
        ASSERT_TRUE(opti_http_header_get(&req, "x-test") != NULL &&
                        strcmp(opti_http_header_get(&req, "x-test"), "hello world") == 0,
                    "case-insensitive header lookup & trim");
        ASSERT_TRUE(opti_http_query_get(req.query, "id", val, sizeof(val)) == 1 &&
                        strcmp(val, "PPSA07783") == 0,
                    "query id decode");
        ASSERT_TRUE(opti_http_query_get(req.query, "mode", val, sizeof(val)) == 1 &&
                        strcmp(val, "raw text") == 0,
                    "query percent decode");
    }

    /* 2. Incomplete header returns 0 */
    {
        const char *partial = "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        rc = opti_http_parse_request(partial, strlen(partial), &req, &hbytes);
        ASSERT_EQ_INT(rc, 0, "incomplete headers return 0");
    }

    /* 3. Request smuggling (Content-Length + Transfer-Encoding) rejected with 400 */
    {
        const char *smuggle =
            "POST /api/config HTTP/1.1\r\n"
            "Content-Length: 5\r\n"
            "Transfer-Encoding: chunked\r\n\r\n";
        rc = opti_http_parse_request(smuggle, strlen(smuggle), &req, &hbytes);
        ASSERT_EQ_INT(rc, -400, "CL + TE smuggling rejected");
    }

    /* 4. Oversized Content-Length rejected with 413 */
    {
        const char *big =
            "POST /api/profiles HTTP/1.1\r\n"
            "Content-Length: 99999999\r\n\r\n";
        rc = opti_http_parse_request(big, strlen(big), &req, &hbytes);
        ASSERT_EQ_INT(rc, -413, "oversized body rejected 413");
    }

    /* 5. Unsupported HTTP method rejected with 405 */
    {
        const char *put = "PUT /api/config HTTP/1.1\r\nHost: localhost\r\n\r\n";
        rc = opti_http_parse_request(put, strlen(put), &req, &hbytes);
        ASSERT_EQ_INT(rc, -405, "PUT returns 405");
    }

    /* 6. Embedded NUL in request rejected with 400 */
    {
        char nul_req[] = "GET /api/\0status HTTP/1.1\r\nHost: x\r\n\r\n";
        rc = opti_http_parse_request(nul_req, sizeof(nul_req) - 1u, &req, &hbytes);
        ASSERT_EQ_INT(rc, -400, "embedded NUL rejected 400");
    }

    /* 7. Oversized header block rejected with 431 */
    {
        char big_hdr[OPTI_HTTP_MAX_HEADER_BYTES + 64u];
        memset(big_hdr, 'A', sizeof(big_hdr));
        rc = opti_http_parse_request(big_hdr, sizeof(big_hdr), &req, &hbytes);
        ASSERT_EQ_INT(rc, -431, "oversized headers rejected 431");
    }

    /* 8. Chunked decoder valid + malformed + too large */
    {
        const char *chunked = "7\r\n{\"a\":1,\r\n6;ext=1\r\n\"b\":2}\r\n0\r\n\r\n";
        char        dst[64];
        size_t      out_len  = 0u;
        size_t      consumed = 0u;
        rc = opti_http_decode_chunked(chunked, strlen(chunked), dst, sizeof(dst) - 1u,
                                      &out_len, &consumed);
        ASSERT_EQ_INT(rc, 1, "chunked decode complete");
        dst[out_len] = '\0';
        ASSERT_TRUE(strcmp(dst, "{\"a\":1,\"b\":2}") == 0, "chunked body content");
        ASSERT_EQ_INT((int)consumed, (int)strlen(chunked), "chunked bytes consumed");

        rc = opti_http_decode_chunked("4\r\nabcd\r\n", 9u, dst, sizeof(dst) - 1u, &out_len, NULL);
        ASSERT_EQ_INT(rc, 0, "incomplete chunked returns 0");

        rc = opti_http_decode_chunked("ZZZZ\r\n", 6u, dst, sizeof(dst) - 1u, &out_len, NULL);
        ASSERT_EQ_INT(rc, -400, "invalid hex chunk size returns -400");

        rc = opti_http_decode_chunked("20\r\n", 4u, dst, 8u, &out_len, NULL);
        ASSERT_EQ_INT(rc, -413, "chunk exceeding cap returns -413");
    }
}

static OPTI_TEST_NOINLINE void test_config_validation_and_clamping(void) {
    OptiConfig cfg;
    char       err[128];
    char       json_out[4096];
    int        clamped = 0;
    int        reset_h = 0;
    int        rc;

    opti_config_init_defaults(&cfg);

    /* 1. Valid comprehensive update (upscaler + FG + DRS + RCAS + calibration + stability) */
    {
        const char *body =
            "{"
            "\"upscaler\":\"fsr31_sharp\","
            "\"quality_preset\":\"balanced\","
            "\"drs_override_enabled\":true,"
            "\"drs_min_pct\":55.0,"
            "\"drs_max_pct\":67.0,"
            "\"rcas_enabled\":true,"
            "\"rcas_sharpness\":0.42,"
            "\"fg_mode\":\"fsr3_fg\","
            "\"fg_multiplier\":3,"
            "\"fg_hud_protect\":true,"
            "\"fg_antilag\":true,"
            "\"skip_original_upscaler\":true,"
            "\"jitter_flip_x\":true,"
            "\"jitter_flip_y\":true,"
            "\"mv_scale_x\":-1.5,"
            "\"mv_scale_y\":2.0,"
            "\"depth_inverted\":false,"
            "\"exposure_mode\":\"fixed\","
            "\"exposure_bias\":1.25,"
            "\"mem_diet_mode\":\"on\","
            "\"rest_mode_auto_pause\":true,"
            "\"auto_launch\":false,"
            "\"reset_history\":true"
            "}";
        rc = opti_json_parse_config_update(body, strlen(body), &cfg, &clamped, &reset_h, err, sizeof(err));
        ASSERT_EQ_INT(rc, 0, "valid full config update");
        ASSERT_EQ_INT(clamped, 0, "valid values not clamped");
        ASSERT_EQ_INT(reset_h, 1, "reset_history flag captured");
        ASSERT_EQ_INT((int)cfg.upscaler, (int)OPTI_UPSCALER_FSR31_SHARP, "upscaler FSR 3.1.6 Sharp");
        ASSERT_EQ_INT((int)cfg.quality_preset, (int)OPTI_QUALITY_BALANCED, "quality Balanced");
        ASSERT_EQ_INT((int)cfg.fg_mode, (int)OPTI_FG_FSR3, "fg_mode FSR3");
        ASSERT_EQ_INT((int)cfg.fg_multiplier, (int)OPTI_FG_MULT_X3, "fg_multiplier x3");
        ASSERT_EQ_INT((int)cfg.jitter_sign, (int)OPTI_JITTER_NEG_XY, "jitter flip X+Y -> NEG_XY");
        ASSERT_EQ_INT((int)cfg.mem_diet_mode, (int)OPTI_MEM_DIET_ON, "mem_diet ON");
        ASSERT_NEAR(cfg.drs_min_pct, 55.0, 0.01, "drs_min_pct");
        ASSERT_NEAR(cfg.drs_max_pct, 67.0, 0.01, "drs_max_pct");
        ASSERT_NEAR(cfg.rcas_sharpness, 0.42, 0.005, "rcas_sharpness");
        ASSERT_NEAR(cfg.mv_scale_x, -1.5, 0.01, "mv_scale_x");
        ASSERT_EQ_INT((int)cfg.depth_inverted, 0, "depth_inverted false");
        ASSERT_EQ_INT((int)cfg.auto_launch, 0, "auto_launch false");
    }

    /* 2. Out-of-range bounds clamping (DRS min > max, RCAS > 1, MOTION x3 -> x2, port < 1024) */
    {
        const char *oob =
            "{"
            "\"drs_min_pct\":90.0,"
            "\"drs_max_pct\":40.0,"
            "\"rcas_sharpness\":9.5,"
            "\"mv_scale_x\":-99.0,"
            "\"fg_mode\":\"motion\","
            "\"fg_multiplier\":3,"
            "\"http_port\":80"
            "}";
        rc = opti_json_parse_config_update(oob, strlen(oob), &cfg, &clamped, &reset_h, err, sizeof(err));
        ASSERT_EQ_INT(rc, 0, "out-of-range numbers clamp cleanly");
        ASSERT_EQ_INT(clamped, 1, "clamped indicator set");
        ASSERT_NEAR(cfg.drs_min_pct, 90.0, 0.01, "drs_min kept at 90");
        ASSERT_NEAR(cfg.drs_max_pct, 90.0, 0.01, "drs_max raised to >= drs_min");
        ASSERT_NEAR(cfg.rcas_sharpness, 1.0, 0.001, "rcas_sharpness clamped to 1.0");
        ASSERT_NEAR(cfg.mv_scale_x, -4.0, 0.001, "mv_scale_x clamped to -4.0");
        ASSERT_EQ_INT((int)cfg.fg_mode, (int)OPTI_FG_MOTION, "fg_mode motion");
        ASSERT_EQ_INT((int)cfg.fg_multiplier, (int)OPTI_FG_MULT_X2, "MOTION x3 clamped to x2");
        ASSERT_EQ_INT((int)cfg.http_port, 1024, "http_port clamped to 1024");
    }

    /* 3. Strict rejections: unknown upscaler, bad types, path traversal in custom_backend_id, malformed JSON */
    {
        OptiConfig orig = cfg;
        rc = opti_json_parse_config_update("{\"upscaler\":\"dlss_fake\"}", 24u, &cfg, NULL, NULL, err, sizeof(err));
        ASSERT_EQ_INT(rc, -1, "unknown upscaler rejected");
        ASSERT_TRUE(memcmp(&orig, &cfg, sizeof(cfg)) == 0, "config unchanged on error");

        rc = opti_json_parse_config_update("{\"rcas_sharpness\":\"loud\"}", 25u, &cfg, NULL, NULL, err, sizeof(err));
        ASSERT_EQ_INT(rc, -1, "string for float rejected");

        rc = opti_json_parse_config_update("{\"drs_min_pct\":NaN}", 19u, &cfg, NULL, NULL, err, sizeof(err));
        ASSERT_EQ_INT(rc, -1, "NaN rejected");

        rc = opti_json_parse_config_update("{\"custom_backend_id\":\"../evil\"}", 31u, &cfg, NULL, NULL, err, sizeof(err));
        ASSERT_EQ_INT(rc, -1, "custom_backend_id traversal rejected");

        rc = opti_json_parse_config_update("{\"upscaler\":\"fsr31\"} trailing", 30u, &cfg, NULL, NULL, err, sizeof(err));
        ASSERT_EQ_INT(rc, -1, "trailing JSON junk rejected");
    }

    /* 4. JSON serialization produces valid JSON with special-char escaping & NaN guard */
    {
        cfg.rcas_sharpness = NAN;
        rc = opti_json_serialize_config(&cfg, json_out, sizeof(json_out));
        ASSERT_TRUE(rc > 0, "config JSON serialized");
        ASSERT_TRUE(strstr(json_out, "nan") == NULL && strstr(json_out, "NaN") == NULL,
                    "NaN never leaks into JSON");
        ASSERT_TRUE(strstr(json_out, "\"upscaler\":\"fsr31_sharp\"") != NULL,
                    "upscaler serialized");
    }
}

static OPTI_TEST_NOINLINE void test_profile_sanitization(void) {
    char path[256];
    char err[128];

    /* Valid IDs */
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA07783"), 1, "PPSA07783 valid");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA38500"), 1, "PPSA38500 valid");
    ASSERT_EQ_INT(opti_webui_validate_title_id("jedi-survivor_v2"), 1, "slug valid");

    /* Path traversal & malformed IDs MUST be rejected */
    ASSERT_EQ_INT(opti_webui_validate_title_id(""), 0, "empty rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("."), 0, "dot rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id(".."), 0, "dotdot rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("../etc/passwd"), 0, "traversal rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA07783/../../evil"), 0, "slash traversal rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA07783\\evil"), 0, "backslash rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA07783.ini"), 0, "dot extension rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("-leading"), 0, "leading hyphen rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA%2f00"), 0, "percent char rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("PPSA 07783"), 0, "space rejected");
    ASSERT_EQ_INT(opti_webui_validate_title_id("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456"), 0, ">32 chars rejected");

    ASSERT_EQ_INT(opti_webui_safe_profile_path("/tmp/prof", "PPSA07783", path, sizeof(path)), 0,
                  "safe path built");
    ASSERT_TRUE(strcmp(path, "/tmp/prof/PPSA07783.ini") == 0, "exact safe path");
    ASSERT_EQ_INT(opti_webui_safe_profile_path("/tmp/prof", "../evil", path, sizeof(path)), -1,
                  "unsafe path rejected");

    /* INI content checks */
    ASSERT_EQ_INT(opti_webui_validate_ini_content("[profile]\nid=test\n", 18u, err, sizeof(err)), 0,
                  "valid INI accepted");
    ASSERT_EQ_INT(opti_webui_validate_ini_content("   \n\t ", 6u, err, sizeof(err)), -1,
                  "whitespace-only INI rejected");
    {
        static const char bad_nul[11] = "[pro\0file]";
        ASSERT_EQ_INT(opti_webui_validate_ini_content(bad_nul, 10u, err, sizeof(err)), -1,
                      "embedded NUL INI rejected");
    }
    {
        static const char bad_ctrl[11] = "[pro\x07file]";
        ASSERT_EQ_INT(opti_webui_validate_ini_content(bad_ctrl, 10u, err, sizeof(err)), -1,
                      "control char INI rejected");
    }
}

typedef struct TestCbState {
    int  config_saved_calls;
    int  shutdown_calls;
    int  profiles_changed_calls;
    char last_profile_id[64];
} TestCbState;

static int test_on_cfg_saved(void *user, const OptiConfig *cfg) {
    TestCbState *st = (TestCbState *)user;
    (void)cfg;
    st->config_saved_calls++;
    return 0;
}

static void test_on_shutdown(void *user) {
    TestCbState *st = (TestCbState *)user;
    st->shutdown_calls++;
}

static void test_on_profiles_changed(void *user, const char *tid) {
    TestCbState *st = (TestCbState *)user;
    st->profiles_changed_calls++;
    snprintf(st->last_profile_id, sizeof(st->last_profile_id), "%s", tid ? tid : "");
}

static OPTI_TEST_NOINLINE void test_headless_routes_and_security(void) {
    static OptiSharedState shm;
    OptiWebUiOptions opts;
    OptiWebUiServer *srv;
    TestCbState      cb;
    char             tmpdir[128];
    char             profdir[192];
    OptiHttpRequest  req;
    OptiHttpResponse res;

    opti_ipc_init(&shm);
    memset(&cb, 0, sizeof(cb));
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_webui_test_%d", (int)getpid());
    snprintf(profdir, sizeof(profdir), "%s/profiles", tmpdir);
    (void)mkdir(tmpdir, 0755);

    /* Populate realistic PS5 telemetry + probe + log ring */
    {
        OptiRuntimeTelemetry tel;
        OptiProbeResult      prb;
        memset(&tel, 0, sizeof(tel));
        tel.console_model         = OPTI_CONSOLE_BASE;
        tel.fw_version            = 0x09600000u;
        snprintf(tel.fw_version_str, sizeof(tel.fw_version_str), "09.60");
        tel.lifecycle_state       = OPTI_STATE_ACTIVE;
        tel.rest_mode_state       = OPTI_POWER_RUNNING;
        tel.target_pid            = 1337;
        snprintf(tel.active_title_id, sizeof(tel.active_title_id), "PPSA07783");
        snprintf(tel.active_game_name, sizeof(tel.active_game_name), "Star Wars Jedi: Survivor \"RT\"");
        snprintf(tel.active_profile_id, sizeof(tel.active_profile_id), "PPSA07783");
        tel.active_adapter        = OPTI_ADAPTER_FSR2;
        snprintf(tel.active_adapter_name, sizeof(tel.active_adapter_name), "fsr2_sigscan");
        tel.active_upscaler       = OPTI_UPSCALER_FSR31;
        tel.active_fg_mode        = OPTI_FG_FSR3;
        tel.active_fg_multiplier  = OPTI_FG_MULT_X2;
        tel.render_width          = 2560u;
        tel.render_height         = 1440u;
        tel.output_width          = 3840u;
        tel.output_height         = 2160u;
        tel.mem_diet_active       = 1u;
        tel.dmem_free_known       = 1u;
        tel.dmem_total_bytes      = UINT64_C(12438) << 20;
        tel.dmem_free_bytes       = UINT64_C(1024) << 20;
        tel.dmem_reserved_bytes   = UINT64_C(11414) << 20;
        tel.gpu.real_fps          = 30.0f;
        tel.gpu.generated_fps     = 30.0f;
        tel.gpu.total_fps         = 60.0f;
        tel.gpu.upscaler_gpu_ms   = 1.45f;
        tel.gpu.pm4_words_last_block = 512u;
        tel.gpu.pm4_blocks_inserted  = 1116u;
        tel.gpu.real_dispatches   = 420u;
        tel.gpu.fg_flips_presented = 349u;
        tel.drs.supported         = 1u;
        tel.drs.active            = 1u;
        tel.drs.current_screen_pct = 66.7f;
        tel.module_injected       = 1u;
        tel.ps5vk_linked          = 1u;
        tel.fsr3_ready            = 1u;
        tel.fsr31_sharp_ready     = 1u;
        tel.fsr4_full_ready       = 0u;
        tel.fg_ready              = 1u;
        tel.trampoline_active     = 1u;
        tel.flip_pacer_active     = 1u;
        tel.fg_buffers_registered = 1u;
        tel.fg_scanout_width      = 2560u;
        tel.fg_scanout_height     = 1440u;
        tel.fg_capture_source     = OPTI_FG_CAPTURE_SWAPCHAIN;
        tel.fg_format_matched     = 1u;
        snprintf(tel.fg_pacer_detail, sizeof(tel.fg_pacer_detail), "presenting 2x HDMI (1440p)");
        tel.custom_ml_loaded      = 1u;
        tel.custom_ml_fp16_active = 1u;
        tel.custom_ml_steps       = 42u;
        tel.custom_ml_vram_mib    = 96u;
        snprintf(tel.custom_ml_detail, sizeof(tel.custom_ml_detail), "cnn_e ready");
        tel.real_dispatches       = 420u;
        tel.pm4_blocks_inserted   = 1116u;
        tel.fg_flips_presented    = 349u;
        tel.inject_error          = 0;
        snprintf(tel.inject_detail, sizeof(tel.inject_detail), "injected at 0x200000000");
        snprintf(tel.active_upscaler_name, sizeof(tel.active_upscaler_name), "FSR 3.1");
        snprintf(tel.active_fg_name, sizeof(tel.active_fg_name), "FSR 3.1 FG");
        opti_ipc_write_telemetry(&shm, &tel);

        memset(&prb, 0, sizeof(prb));
        prb.status           = OPTI_PROBE_DONE;
        prb.total_submits    = 14u;
        prb.total_dispatches = 96u;
        prb.total_tables     = 42u;
        prb.detected_fsr2    = 1u;
        prb.detected_ue      = 1u;
        prb.candidate_count  = 1u;
        prb.candidates[0].width         = 2560u;
        prb.candidates[0].height        = 1440u;
        prb.candidates[0].data_format   = 0x25u;
        prb.candidates[0].use_count     = 3u;
        prb.candidates[0].inferred_role = OPTI_ROLE_COLOR;
        prb.candidates[0].confidence    = 0.94f;
        snprintf(prb.suggested_adapter, sizeof(prb.suggested_adapter), "fsr2_sigscan");
        snprintf(prb.summary, sizeof(prb.summary), "Found 1 color candidate");
        opti_ipc_write_probe(&shm, &prb);

        opti_ipc_log_push(&shm, "[INFO] [core] Base PS5 detected; -1 GiB diet active");
        opti_ipc_log_push(&shm, "[WARN] [pm4] Refused 1 frame with unknown opcode");
    }

    memset(&opts, 0, sizeof(opts));
    opts.shm                            = &shm;
    opts.port                           = 8787u;
    opts.data_dir                       = tmpdir;
    opts.profiles_dir                   = profdir;
    opts.callbacks.on_config_saved      = test_on_cfg_saved;
    opts.callbacks.on_shutdown_requested = test_on_shutdown;
    opts.callbacks.on_profiles_changed  = test_on_profiles_changed;
    opts.callbacks.user_data            = &cb;

    srv = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "headless server created");

    /* 1. Embedded static UI assets */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET / returns 200");
    ASSERT_TRUE(res.body_len > 1000u && strstr(res.body, "Prism") != NULL, "embedded HTML served");
    opti_http_response_free(&res);

    snprintf(req.path, sizeof(req.path), "/style.css");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /style.css returns 200");
    ASSERT_TRUE(res.body_len > 500u, "embedded CSS served");
    opti_http_response_free(&res);

    snprintf(req.path, sizeof(req.path), "/app.js");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /app.js returns 200");
    ASSERT_TRUE(res.body_len > 1000u, "embedded JS served");
    opti_http_response_free(&res);

    /* 2. GET /api/status (JSON escaping + telemetry + GPU readiness fields) */
    snprintf(req.path, sizeof(req.path), "/api/status");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/status 200");
    ASSERT_TRUE(strstr(res.body, "\"title_id\":\"PPSA07783\"") != NULL, "status has TitleID");
    ASSERT_TRUE(strstr(res.body, "Survivor \\\"RT\\\"") != NULL, "status escapes quotes safely");
    ASSERT_TRUE(strstr(res.body, "\"mem_diet_active\":true") != NULL, "status has mem diet");
    ASSERT_TRUE(strstr(res.body, "\"generated_fps\":30.00") != NULL, "status has generated FPS");
    ASSERT_TRUE(strstr(res.body, "\"module_injected\":true") != NULL, "status has module_injected");
    ASSERT_TRUE(strstr(res.body, "\"ps5vk_linked\":true") != NULL, "status has ps5vk_linked");
    ASSERT_TRUE(strstr(res.body, "\"fsr3_ready\":true") != NULL, "status has fsr3_ready");
    ASSERT_TRUE(strstr(res.body, "\"fsr31_sharp_ready\":true") != NULL, "status has fsr31_sharp_ready");
    ASSERT_TRUE(strstr(res.body, "\"fsr4_full_ready\":false") != NULL, "status has fsr4_full_ready");
    ASSERT_TRUE(strstr(res.body, "\"fg_ready\":true") != NULL, "status has fg_ready");
    ASSERT_TRUE(strstr(res.body, "\"trampoline_active\":true") != NULL, "status has trampoline_active");
    ASSERT_TRUE(strstr(res.body, "\"flip_pacer_active\":true") != NULL, "status has flip_pacer_active");
    ASSERT_TRUE(strstr(res.body, "\"fg_buffers_registered\":true") != NULL, "status has fg_buffers_registered true");
    ASSERT_TRUE(strstr(res.body, "\"fg_scanout_width\":2560") != NULL, "status has fg_scanout_width");
    ASSERT_TRUE(strstr(res.body, "\"fg_scanout_height\":1440") != NULL, "status has fg_scanout_height");
    ASSERT_TRUE(strstr(res.body, "\"fg_pacer_detail\":\"presenting 2x HDMI (1440p)\"") != NULL,
                "status has fg_pacer_detail");
    ASSERT_TRUE(strstr(res.body, "\"fg_capture_source\":\"swapchain\"") != NULL,
                "status has fg_capture_source swapchain");
    ASSERT_TRUE(strstr(res.body, "\"fg_format_matched\":true") != NULL,
                "status has fg_format_matched true");
    ASSERT_TRUE(strstr(res.body, "\"custom_ml_loaded\":true") != NULL,
                "status has custom_ml_loaded true");
    ASSERT_TRUE(strstr(res.body, "\"custom_ml_fp16_active\":true") != NULL,
                "status has custom_ml_fp16_active true");
    ASSERT_TRUE(strstr(res.body, "\"custom_ml_steps\":42") != NULL,
                "status has custom_ml_steps");
    ASSERT_TRUE(strstr(res.body, "\"custom_ml_vram_mib\":96") != NULL,
                "status has custom_ml_vram_mib");
    ASSERT_TRUE(strstr(res.body, "\"custom_ml_detail\":\"cnn_e ready\"") != NULL,
                "status has custom_ml_detail");
    ASSERT_TRUE(strstr(res.body, "\"real_dispatches\":420") != NULL, "status has real_dispatches");
    ASSERT_TRUE(strstr(res.body, "\"pm4_blocks_inserted\":1116") != NULL, "status has pm4_blocks_inserted");
    ASSERT_TRUE(strstr(res.body, "\"fg_flips_presented\":349") != NULL, "status has fg_flips_presented");
    ASSERT_TRUE(strstr(res.body, "\"pm4_words_last_block\":512") != NULL, "status has pm4_words_last_block");
    ASSERT_TRUE(strstr(res.body, "\"free_known\":true") != NULL, "status dmem.free_known true");
    ASSERT_TRUE(strstr(res.body, "\"inject_error\":0") != NULL, "status has inject_error 0");
    ASSERT_TRUE(strstr(res.body, "\"inject_detail\":\"injected at 0x200000000\"") != NULL,
                "status has inject_detail");
    ASSERT_TRUE(strstr(res.body, "\"active_upscaler_name\":\"FSR 3.1\"") != NULL, "status has active_upscaler_name");
    ASSERT_TRUE(strstr(res.body, "\"active_fg_name\":\"FSR 3.1 FG\"") != NULL, "status has active_fg_name");
    opti_http_response_free(&res);

    /* 2b. Unknown free Direct Memory + failed module injection diagnostics in /api/status & /api/report */
    {
        OptiRuntimeTelemetry tel_saved, tel_diag;
        ASSERT_EQ_INT(opti_ipc_read_telemetry(&shm, &tel_saved), 0, "read tel for diag test");
        tel_diag = tel_saved;
        tel_diag.dmem_free_known       = 0u;
        tel_diag.dmem_free_bytes       = 0u;
        tel_diag.module_injected       = 0u;
        tel_diag.fg_buffers_registered = 0u;
        tel_diag.fg_scanout_width      = 0u;
        tel_diag.fg_scanout_height     = 0u;
        tel_diag.fg_capture_source     = OPTI_FG_CAPTURE_PRE_TONEMAP;
        tel_diag.fg_format_matched     = 0u;
        snprintf(tel_diag.fg_pacer_detail, sizeof(tel_diag.fg_pacer_detail),
                 "fallback: \"RegisterBuffers2\" rc=0x80290009");
        tel_diag.custom_ml_loaded      = 0u;
        tel_diag.custom_ml_fp16_active = 0u;
        tel_diag.custom_ml_steps       = 0u;
        tel_diag.custom_ml_vram_mib    = 0u;
        snprintf(tel_diag.custom_ml_detail, sizeof(tel_diag.custom_ml_detail),
                 "missing \"dlss_k\" pack");
        tel_diag.inject_error          = -13;
        snprintf(tel_diag.inject_detail, sizeof(tel_diag.inject_detail),
                 "sandbox blocked \"/data\" (image_loaded=3)");
        opti_ipc_write_telemetry(&shm, &tel_diag);

        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/status");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/status with inject_error 200");
        ASSERT_TRUE(strstr(res.body, "\"free_known\":false") != NULL, "dmem.free_known false serialized");
        ASSERT_TRUE(strstr(res.body, "\"fg_buffers_registered\":false") != NULL,
                    "fg_buffers_registered false serialized");
        ASSERT_TRUE(strstr(res.body, "fallback: \\\"RegisterBuffers2\\\" rc=0x80290009") != NULL,
                    "fg_pacer_detail escaped cleanly in /api/status");
        ASSERT_TRUE(strstr(res.body, "\"fg_capture_source\":\"pre_tonemap\"") != NULL,
                    "fg_capture_source pre_tonemap serialized");
        ASSERT_TRUE(strstr(res.body, "\"fg_format_matched\":false") != NULL,
                    "fg_format_matched false serialized");
        ASSERT_TRUE(strstr(res.body, "\"custom_ml_loaded\":false") != NULL,
                    "custom_ml_loaded false serialized");
        ASSERT_TRUE(strstr(res.body, "missing \\\"dlss_k\\\" pack") != NULL,
                    "custom_ml_detail escaped cleanly in /api/status");
        ASSERT_TRUE(strstr(res.body, "\"inject_error\":-13") != NULL, "negative inject_error serialized");
        ASSERT_TRUE(strstr(res.body, "sandbox blocked \\\"/data\\\" (image_loaded=3)") != NULL,
                    "inject_detail escaped cleanly in /api/status");
        opti_http_response_free(&res);

        snprintf(req.path, sizeof(req.path), "/api/report");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/report with inject_error 200");
        ASSERT_TRUE(strstr(res.body, "\"free_known\":false") != NULL, "report includes dmem.free_known");
        ASSERT_TRUE(strstr(res.body, "\"flip_pacer_active\":true") != NULL, "report includes flip_pacer_active");
        ASSERT_TRUE(strstr(res.body, "\"fg_buffers_registered\":false") != NULL, "report includes fg_buffers_registered");
        ASSERT_TRUE(strstr(res.body, "fallback: \\\"RegisterBuffers2\\\" rc=0x80290009") != NULL,
                    "report includes escaped fg_pacer_detail");
        ASSERT_TRUE(strstr(res.body, "\"fg_capture_source\":\"pre_tonemap\"") != NULL,
                    "report includes fg_capture_source");
        ASSERT_TRUE(strstr(res.body, "\"custom_ml_loaded\":false") != NULL,
                    "report includes custom_ml_loaded");
        ASSERT_TRUE(strstr(res.body, "missing \\\"dlss_k\\\" pack") != NULL,
                    "report includes escaped custom_ml_detail");
        ASSERT_TRUE(strstr(res.body, "\"pm4_blocks_inserted\":1116") != NULL, "report includes pm4_blocks_inserted");
        ASSERT_TRUE(strstr(res.body, "\"fg_flips_presented\":349") != NULL, "report includes fg_flips_presented");
        ASSERT_TRUE(strstr(res.body, "\"inject_error\":-13") != NULL, "report includes inject_error");
        ASSERT_TRUE(strstr(res.body, "sandbox blocked \\\"/data\\\" (image_loaded=3)") != NULL,
                    "report includes escaped inject_detail");
        opti_http_response_free(&res);

        opti_ipc_write_telemetry(&shm, &tel_saved);
    }

    /* 2c. Idle telemetry state reports lifecycle_state="idle" with empty title_id/game_name */
    {
        OptiRuntimeTelemetry tel_saved, tel_idle;
        ASSERT_EQ_INT(opti_ipc_read_telemetry(&shm, &tel_saved), 0, "read tel for idle test");
        memset(&tel_idle, 0, sizeof(tel_idle));
        tel_idle.console_model   = OPTI_CONSOLE_BASE;
        tel_idle.fw_version      = 0x09600000u;
        snprintf(tel_idle.fw_version_str, sizeof(tel_idle.fw_version_str), "09.60");
        tel_idle.lifecycle_state = OPTI_STATE_IDLE;
        tel_idle.rest_mode_state = OPTI_POWER_RUNNING;
        opti_ipc_write_telemetry(&shm, &tel_idle);

        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/status");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/status idle 200");
        ASSERT_TRUE(strstr(res.body, "\"lifecycle_state\":\"idle\"") != NULL,
                    "idle status reports lifecycle_state idle");
        ASSERT_TRUE(strstr(res.body, "\"title_id\":\"\"") != NULL,
                    "idle status reports empty title_id");
        ASSERT_TRUE(strstr(res.body, "\"game_name\":\"\"") != NULL,
                    "idle status reports empty game_name");
        ASSERT_TRUE(strstr(res.body, "\"target_pid\":0") != NULL,
                    "idle status reports target_pid 0");
        opti_http_response_free(&res);

        opti_ipc_write_telemetry(&shm, &tel_saved);
    }

    /* 3. POST /api/config updates IPC lock-free & triggers callback */
    {
        const char *upd = "{\"upscaler\":\"fsr4_full\",\"rcas_sharpness\":0.60,\"fg_mode\":\"motion\",\"drs_override_enabled\":true,\"render_scale_pct\":67}";
        OptiConfig  readback;
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/config");
        req.body     = upd;
        req.body_len = strlen(upd);
        shm.config_seq++;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 503, "config busy refuses partial update");
        ASSERT_EQ_INT(cb.config_saved_calls, 0, "busy read never persists defaults");
        opti_http_response_free(&res);
        shm.config_seq--;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "POST /api/config 200");
        ASSERT_EQ_INT(cb.config_saved_calls, 1, "on_config_saved called");
        ASSERT_EQ_INT(opti_ipc_read_config(&shm, &readback), 0, "IPC config readable");
        ASSERT_EQ_INT((int)readback.upscaler, (int)OPTI_UPSCALER_FSR4_FULL, "IPC upscaler updated");
        ASSERT_EQ_INT((int)readback.fg_mode, (int)OPTI_FG_FSR3, "non-profile FSR2 adapter normalizes motion -> fsr3_fg");
        ASSERT_EQ_INT((int)readback.drs_override_enabled, 1, "DRS override enabled");
        ASSERT_NEAR(readback.render_scale_pct, 67.0, 0.01, "live DRS render_scale_pct");
        ASSERT_TRUE((opti_ipc_take_cmds(&shm) & OPTI_CMD_RELOAD_CONFIG) != 0u, "RELOAD_CONFIG cmd posted");
        opti_http_response_free(&res);

        /* 3b. POST /api/safe-reset drops immediately to OFF / pass-through */
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/safe-reset");
        req.body     = "";
        req.body_len = 0u;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "POST /api/safe-reset 200");
        ASSERT_EQ_INT(cb.config_saved_calls, 2, "safe-reset saves config");
        ASSERT_EQ_INT(opti_ipc_read_config(&shm, &readback), 0, "IPC config readable after safe-reset");
        ASSERT_EQ_INT((int)readback.upscaler, (int)OPTI_UPSCALER_OFF, "safe-reset sets upscaler OFF");
        ASSERT_EQ_INT((int)readback.fg_mode, (int)OPTI_FG_OFF, "safe-reset sets fg_mode OFF");
        ASSERT_EQ_INT((int)readback.drs_override_enabled, 0, "safe-reset disables DRS override");
        ASSERT_NEAR(readback.render_scale_pct, 0.0, 0.001, "safe-reset clears render_scale_pct");
        {
            uint32_t cmds = opti_ipc_take_cmds(&shm);
            ASSERT_TRUE((cmds & OPTI_CMD_RELOAD_CONFIG) != 0u &&
                            (cmds & OPTI_CMD_RESET_HISTORY) != 0u,
                        "safe-reset posts RELOAD_CONFIG + RESET_HISTORY");
        }
        opti_http_response_free(&res);

        /* 3c. POST /api/config accepts BYO Custom ML pack IDs (dlss_e / dlss_k) cleanly */
        {
            const char *ml_upd = "{\"upscaler\":\"custom_ml\",\"custom_backend_id\":\"dlss_e\"}";
            snprintf(req.method, sizeof(req.method), "POST");
            snprintf(req.path, sizeof(req.path), "/api/config");
            req.body     = ml_upd;
            req.body_len = strlen(ml_upd);
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST /api/config custom_ml dlss_e 200");
            ASSERT_EQ_INT(cb.config_saved_calls, 3, "custom_ml config save callback fired");
            ASSERT_EQ_INT(opti_ipc_read_config(&shm, &readback), 0, "IPC config readable after custom_ml");
            ASSERT_EQ_INT((int)readback.upscaler, (int)OPTI_UPSCALER_CUSTOM_ML, "upscaler CUSTOM_ML");
            ASSERT_TRUE(strcmp(readback.custom_backend_id, "dlss_e") == 0, "custom_backend_id dlss_e");
            opti_http_response_free(&res);
        }

        /* 3d. Non-profile adapter normalizes stale/posted MOTION -> FSR3 before clamping so 3x never clamps */
        {
            OptiRuntimeTelemetry tel_saved, tel_case;
            OptiConfig           stale_cfg;

            ASSERT_EQ_INT(opti_ipc_read_telemetry(&shm, &tel_saved), 0, "read tel for motion clamp test");

            /* Case 1: Native profile adapter (OPTI_ADAPTER_PROFILE) keeps MOTION x2 and clamps MOTION x3 -> x2 */
            tel_case                = tel_saved;
            tel_case.active_adapter = OPTI_ADAPTER_PROFILE;
            snprintf(tel_case.active_adapter_name, sizeof(tel_case.active_adapter_name), "profile");
            opti_ipc_write_telemetry(&shm, &tel_case);

            {
                const char *mot_x2 = "{\"fg_mode\":\"motion\",\"fg_multiplier\":2}";
                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/config");
                req.body     = mot_x2;
                req.body_len = strlen(mot_x2);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "PROFILE POST motion x2 200");
                ASSERT_TRUE(strstr(res.body, "\"fg_mode\":\"motion\"") != NULL, "PROFILE keeps fg_mode=motion");
                ASSERT_TRUE(strstr(res.body, "\"fg_multiplier\":2") != NULL, "PROFILE keeps fg_multiplier=2");
                ASSERT_TRUE(strstr(res.body, "\"clamped\":false") != NULL, "PROFILE motion x2 not clamped");
                opti_http_response_free(&res);
            }
            {
                const char *mot_x3 = "{\"fg_mode\":\"motion\",\"fg_multiplier\":3}";
                req.body     = mot_x3;
                req.body_len = strlen(mot_x3);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "PROFILE POST motion x3 200");
                ASSERT_TRUE(strstr(res.body, "\"fg_mode\":\"motion\"") != NULL, "PROFILE keeps motion on x3 clamp");
                ASSERT_TRUE(strstr(res.body, "\"fg_multiplier\":2") != NULL, "PROFILE clamps motion x3 -> x2");
                ASSERT_TRUE(strstr(res.body, "\"clamped\":true") != NULL, "PROFILE motion x3 flags clamped");
                opti_http_response_free(&res);
            }

            /* Case 2: Non-profile dcb_probe with stale stored fg_mode=OPTI_FG_MOTION: POST {"fg_multiplier":3} succeeds unclamped */
            tel_case                = tel_saved;
            tel_case.active_adapter = OPTI_ADAPTER_PROBE;
            snprintf(tel_case.active_adapter_name, sizeof(tel_case.active_adapter_name), "dcb_probe");
            opti_ipc_write_telemetry(&shm, &tel_case);

            ASSERT_EQ_INT(opti_ipc_read_config(&shm, &stale_cfg), 0, "read cfg for stale motion test");
            stale_cfg.fg_mode       = OPTI_FG_MOTION;
            stale_cfg.fg_multiplier = OPTI_FG_MULT_X2;
            opti_ipc_write_config(&shm, &stale_cfg);

            {
                const char *only_x3 = "{\"fg_multiplier\":3}";
                req.body     = only_x3;
                req.body_len = strlen(only_x3);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "PROBE POST fg_multiplier=3 over stale motion 200");
                ASSERT_TRUE(strstr(res.body, "\"clamped\":false") != NULL, "PROBE fg_multiplier=3 not clamped");
                ASSERT_TRUE(strstr(res.body, "\"fg_mode\":\"fsr3_fg\"") != NULL, "PROBE normalizes stale motion -> fsr3_fg");
                ASSERT_TRUE(strstr(res.body, "\"fg_multiplier\":3") != NULL, "PROBE preserves fg_multiplier=3");
                ASSERT_EQ_INT(opti_ipc_read_config(&shm, &readback), 0, "IPC readback after PROBE x3");
                ASSERT_EQ_INT((int)readback.fg_mode, (int)OPTI_FG_FSR3, "IPC fg_mode normalized to FSR3");
                ASSERT_EQ_INT((int)readback.fg_multiplier, (int)OPTI_FG_MULT_X3, "IPC fg_multiplier is 3");
                opti_http_response_free(&res);
            }

            /* Case 3: Non-profile dcb_probe explicitly posting {"fg_mode":"motion","fg_multiplier":3} also normalizes unclamped */
            {
                const char *both_x3 = "{\"fg_mode\":\"motion\",\"fg_multiplier\":3}";
                req.body     = both_x3;
                req.body_len = strlen(both_x3);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "PROBE POST motion+x3 200");
                ASSERT_TRUE(strstr(res.body, "\"clamped\":false") != NULL, "PROBE motion+x3 not clamped");
                ASSERT_TRUE(strstr(res.body, "\"fg_mode\":\"fsr3_fg\"") != NULL, "PROBE motion+x3 normalized to fsr3_fg");
                ASSERT_TRUE(strstr(res.body, "\"fg_multiplier\":3") != NULL, "PROBE motion+x3 keeps 3x");
                opti_http_response_free(&res);
            }

            /* Case 4: Idle (OPTI_ADAPTER_NONE) still permits saving fg_mode=motion x2 */
            tel_case                = tel_saved;
            tel_case.active_adapter = OPTI_ADAPTER_NONE;
            snprintf(tel_case.active_adapter_name, sizeof(tel_case.active_adapter_name), "none");
            opti_ipc_write_telemetry(&shm, &tel_case);

            {
                const char *idle_mot = "{\"fg_mode\":\"motion\",\"fg_multiplier\":2}";
                req.body     = idle_mot;
                req.body_len = strlen(idle_mot);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "IDLE POST motion x2 200");
                ASSERT_TRUE(strstr(res.body, "\"fg_mode\":\"motion\"") != NULL, "IDLE permits saving motion");
                ASSERT_TRUE(strstr(res.body, "\"clamped\":false") != NULL, "IDLE motion x2 not clamped");
                opti_http_response_free(&res);
            }

            opti_ipc_write_telemetry(&shm, &tel_saved);
        }
    }

    /* 4. Profile upload traversal attack blocked + valid upload succeeds + delete works */
    {
        const char *evil = "{\"title_id\":\"../../etc/passwd\",\"content\":\"[profile]\\nid=x\\n\"}";
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/profiles");
        req.body     = evil;
        req.body_len = strlen(evil);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 400, "JSON path traversal rejected 400");
        opti_http_response_free(&res);

        snprintf(req.path, sizeof(req.path), "/api/profiles/..%%2F..%%2Fevil");
        req.body     = "[profile]\nid=evil\n";
        req.body_len = strlen(req.body);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 400, "URL-encoded path traversal rejected 400");
        opti_http_response_free(&res);

        /* Valid profile upload */
        {
            const char *good = "{\"title_id\":\"PPSA99999\",\"content\":\"[profile]\\nid = test\\ngame_name = Test\\n\"}";
            snprintf(req.method, sizeof(req.method), "POST");
            snprintf(req.path, sizeof(req.path), "/api/profiles");
            req.body     = good;
            req.body_len = strlen(good);
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "valid custom profile saved 200");
            ASSERT_EQ_INT(cb.profiles_changed_calls, 1, "profiles_changed callback fired");
            ASSERT_TRUE(strcmp(cb.last_profile_id, "PPSA99999") == 0, "saved profile ID");
            ASSERT_TRUE((opti_ipc_take_cmds(&shm) & OPTI_CMD_RELOAD_PROFILES) != 0u,
                        "RELOAD_PROFILES cmd posted");
            opti_http_response_free(&res);
        }

        /* GET /api/profiles lists the 2 built-in embedded profiles (PPSA38500 + default) + custom upload */
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/profiles");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/profiles 200");
        ASSERT_TRUE(strstr(res.body, "PPSA99999") != NULL, "custom profile listed");
        ASSERT_TRUE(strstr(res.body, "PPSA38500") != NULL, "embedded GTA VI listed");
        ASSERT_TRUE(strstr(res.body, "\"id\":\"default\"") != NULL, "embedded default wildcard listed");
        ASSERT_TRUE(strstr(res.body, "\"id\":\"PPSA07783\"") == NULL, "removed PPSA07783 template not listed");
        ASSERT_TRUE(strstr(res.body, "PPSA03974") == NULL, "removed PPSA03974 template not listed");
        ASSERT_TRUE(strstr(res.body, "\"preferred_adapter\":") != NULL, "profiles include preferred_adapter");
        opti_http_response_free(&res);

        snprintf(req.query, sizeof(req.query), "id=PPSA07783");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 404, "GET /api/profiles?id=PPSA07783 404 after template removal");
        opti_http_response_free(&res);

        snprintf(req.query, sizeof(req.query), "id=PPSA38500");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/profiles?id=PPSA38500 200");
        ASSERT_TRUE(strstr(res.body, "Grand Theft Auto VI") != NULL, "embedded GTA VI INI returned");
        opti_http_response_free(&res);

        snprintf(req.query, sizeof(req.query), "id=default");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/profiles?id=default 200");
        ASSERT_TRUE(strstr(res.body, "Generic PS5 Title") != NULL, "embedded default INI returned");
        opti_http_response_free(&res);

        snprintf(req.query, sizeof(req.query), "id=PPSA99999");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/profiles?id=PPSA99999 200");
        ASSERT_TRUE(strstr(res.body, "game_name = Test") != NULL, "custom profile content returned");
        opti_http_response_free(&res);

        /* Rest-Mode suspension MUST suppress profile writes/deletes with 503 */
        {
            OptiRuntimeTelemetry tel_rest;
            const char *good = "{\"title_id\":\"PPSA99998\",\"content\":\"[profile]\\nid = rest\\n\"}";
            ASSERT_EQ_INT(opti_ipc_read_telemetry(&shm, &tel_rest), 0, "read tel for rest test");
            tel_rest.rest_mode_state = OPTI_POWER_SUSPENDING;
            opti_ipc_write_telemetry(&shm, &tel_rest);

            snprintf(req.method, sizeof(req.method), "POST");
            snprintf(req.path, sizeof(req.path), "/api/profiles");
            req.query[0] = '\0';
            req.body     = good;
            req.body_len = strlen(good);
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 503, "POST /api/profiles returns 503 while SUSPENDING");
            opti_http_response_free(&res);

            tel_rest.rest_mode_state = OPTI_POWER_SUSPENDED;
            opti_ipc_write_telemetry(&shm, &tel_rest);
            snprintf(req.method, sizeof(req.method), "DELETE");
            snprintf(req.path, sizeof(req.path), "/api/profiles/PPSA99999");
            req.body     = "";
            req.body_len = 0u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 503, "DELETE /api/profiles returns 503 while SUSPENDED");
            opti_http_response_free(&res);

            tel_rest.rest_mode_state = OPTI_POWER_RUNNING;
            opti_ipc_write_telemetry(&shm, &tel_rest);
        }

        /* DELETE /api/profiles/PPSA99999 removes it once RUNNING */
        snprintf(req.method, sizeof(req.method), "DELETE");
        snprintf(req.path, sizeof(req.path), "/api/profiles/PPSA99999");
        req.query[0] = '\0';
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "DELETE custom profile 200");
        opti_http_response_free(&res);
    }

    /* 5. Probe result + trigger */
    {
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/probe/result");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/probe/result 200");
        ASSERT_TRUE(strstr(res.body, "\"role\":\"color\"") != NULL, "probe candidate role");
        ASSERT_TRUE(strstr(res.body, "preferred_adapter = fsr2_sigscan") != NULL, "generated_ini synthesized");
        ASSERT_TRUE(strstr(res.body, "\"detected_engine\":") != NULL, "probe JSON includes detected_engine");
        ASSERT_TRUE(strstr(res.body, "\"swizzle_mode\":") != NULL, "probe JSON includes swizzle_mode");
        ASSERT_TRUE(strstr(res.body, "[tsharp_slots]") != NULL, "generated_ini includes [tsharp_slots]");
        opti_http_response_free(&res);

        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/probe");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 202, "POST /api/probe returns 202");
        ASSERT_TRUE((opti_ipc_take_cmds(&shm) & OPTI_CMD_TRIGGER_PROBE) != 0u, "TRIGGER_PROBE cmd posted");
        opti_http_response_free(&res);
    }

    /* 6. Logs & diagnostic report */
    {
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/logs");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/logs 200");
        ASSERT_TRUE(strstr(res.body, "-1 GiB diet active") != NULL, "logs contain ring lines");
        opti_http_response_free(&res);

        snprintf(req.path, sizeof(req.path), "/api/report");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/report 200");
        ASSERT_TRUE(strstr(res.extra_headers, "prism5-report.json") != NULL, "report uses prism5 filename");
        ASSERT_TRUE(strstr(res.body, "\"report_schema\":1") != NULL, "report JSON schema present");
        opti_http_response_free(&res);
    }

    /* 7. POST /api/shutdown is strictly loopback-only */
    {
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/shutdown");
        req.peer_loopback = 0;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 403, "remote /api/shutdown forbidden 403");
        ASSERT_EQ_INT(cb.shutdown_calls, 0, "remote shutdown does not fire callback");
        opti_http_response_free(&res);

        req.peer_loopback = 1;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "loopback /api/shutdown accepted 200");
        ASSERT_EQ_INT(cb.shutdown_calls, 1, "loopback shutdown fires callback");
        ASSERT_EQ_INT(opti_webui_server_shutdown_requested(srv), 1, "shutdown_requested flag set");
        ASSERT_TRUE((opti_ipc_take_cmds(&shm) & OPTI_CMD_SHUTDOWN_DAEMON) != 0u,
                    "SHUTDOWN_DAEMON cmd posted");
        opti_http_response_free(&res);
    }

    opti_webui_destroy_headless(srv);
    (void)rmdir(profdir);
    (void)rmdir(tmpdir);
}

static int http_loopback_roundtrip(uint16_t port, const char *raw_req, char *resp_buf, size_t resp_cap) {
    int                fd;
    struct sockaddr_in sa;
    struct timeval     tv = {3, 0};
    size_t             rlen = strlen(raw_req);
    size_t             sent = 0u;
    size_t             got  = 0u;

    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(0x7F000001u); /* 127.0.0.1 */
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    while (sent < rlen) {
        ssize_t w = send(fd, raw_req + sent, rlen - sent, 0);
        if (w <= 0) { close(fd); return -1; }
        sent += (size_t)w;
    }
    while (got + 1u < resp_cap) {
        ssize_t r = recv(fd, resp_buf + got, resp_cap - 1u - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
    }
    resp_buf[got] = '\0';
    close(fd);
    return (int)got;
}

static OPTI_TEST_NOINLINE void test_live_tcp_fallback_and_handoff(void) {
    static OptiSharedState shm;
    OptiWebUiOptions       opts;
    OptiWebUiServer       *srv1;
    OptiWebUiServer       *srv2;
    OptiWebUiServer       *srv3;
    uint16_t               base_port = (uint16_t)(19000u + ((unsigned int)getpid() % 5000u));
    char                   tmpdir[128];
    char                   profdir[192];
    static char            resp[65536];
    int                    n;

    memset(resp, 0, sizeof(resp));

    opti_ipc_init(&shm);
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_webui_live_%d", (int)getpid());
    snprintf(profdir, sizeof(profdir), "%s/profiles", tmpdir);

    memset(&opts, 0, sizeof(opts));
    opts.shm             = &shm;
    opts.bind_addr       = "127.0.0.1";
    opts.port            = base_port;
    opts.fallback_ports  = 8u;
    opts.data_dir        = tmpdir;
    opts.profiles_dir    = profdir;
    opts.attempt_handoff = 0u;

    srv1 = opti_webui_server_start(&opts);
    ASSERT_TRUE(srv1 != NULL, "live server 1 started");
    base_port = opti_webui_server_get_port(srv1);

    /* Real HTTP GET / and GET /api/status over TCP */
    n = http_loopback_roundtrip(base_port,
                                "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                resp, sizeof(resp));
    ASSERT_TRUE(n > 0 && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
                    strstr(resp, "\"ok\":true") != NULL,
                "live GET /api/status 200");

    /* Real chunked POST /api/config over TCP (22 = 0x16 bytes, 21 = 0x15 bytes) */
    n = http_loopback_roundtrip(base_port,
                                "POST /api/config HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                                "16\r\n{\"upscaler\":\"fsr31\",  \r\n"
                                "15\r\n\"rcas_sharpness\":0.5}\r\n0\r\n\r\n",
                                resp, sizeof(resp));
    ASSERT_TRUE(n > 0 && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
                    strstr(resp, "\"upscaler\":\"fsr31\"") != NULL,
                "live chunked POST /api/config 200");

    /* Real keep-alive pipelined/sequential requests on one TCP socket */
    n = http_loopback_roundtrip(base_port,
                                "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
                                "HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                resp, sizeof(resp));
    ASSERT_TRUE(n > 0 && strstr(resp, "{\"ok\":true}") != NULL &&
                    strstr(resp, "text/html; charset=utf-8") != NULL,
                "live keep-alive + HEAD / over one connection");

    /* Port fallback test: second server with attempt_handoff=0 automatically binds base_port + 1 */
    opts.port            = base_port;
    opts.attempt_handoff = 0u;
    srv2 = opti_webui_server_start(&opts);
    ASSERT_TRUE(srv2 != NULL, "fallback server 2 started");
    ASSERT_TRUE(opti_webui_server_get_port(srv2) != base_port, "fallback server chose alternate port");
    opti_webui_server_stop(srv2);

    /* Clean reload handoff test: srv3 sends loopback POST /api/shutdown to srv1 and takes over base_port! */
    opts.port            = base_port;
    opts.attempt_handoff = 1u;
    srv3 = opti_webui_server_start(&opts);
    ASSERT_TRUE(srv3 != NULL, "handoff server 3 started");
    ASSERT_EQ_INT((int)opti_webui_server_get_port(srv3), (int)base_port,
                  "handoff server reclaimed exact primary port");
    ASSERT_EQ_INT(opti_webui_server_shutdown_requested(srv1), 1,
                  "previous instance received /api/shutdown handoff");

    opti_webui_server_stop(srv1);
    opti_webui_server_stop(srv3);
    (void)rmdir(profdir);
    (void)rmdir(tmpdir);
}

static size_t test_list_builtin_profiles(void                  *user,
                                         OptiWebUiProfileEntry *out,
                                         size_t                 max_out) {
    static const char k_jedi_ini[] =
        "[profile]\n"
        "id = jedi-survivor\n"
        "game_name = Star Wars Jedi: Survivor\n"
        "title_ids = PPSA07783, PPSA07784\n"
        "engine = UE4.27\n"
        "preferred_adapter = pssr_got\n"
        "fallback_adapter = fsr2_sigscan\n";
    (void)user;
    if (!out || max_out == 0u) {
        return 0u;
    }
    out[0].id          = "PPSA07783.ini";
    out[0].game_name   = "PPSA07783";
    out[0].title_ids   = "PPSA07783";
    out[0].engine      = "Auto";
    out[0].ini_text    = k_jedi_ini;
    out[0].ini_len     = sizeof(k_jedi_ini) - 1u;
    out[0].is_embedded = 1u;
    return 1u;
}

static OPTI_TEST_NOINLINE void test_builtin_callback_stem_enrichment(void) {
    static OptiSharedState shm;
    OptiWebUiOptions opts;
    OptiWebUiServer *srv;
    OptiHttpRequest  req;
    OptiHttpResponse res;

    opti_ipc_init(&shm);
    memset(&opts, 0, sizeof(opts));
    opts.shm                             = &shm;
    opts.port                            = 8787u;
    opts.profiles_dir                    = "/tmp/opti_nonexistent_prof_dir";
    opts.callbacks.list_builtin_profiles = test_list_builtin_profiles;

    srv = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "callback server created");

    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/profiles");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/profiles with callback 200");
    ASSERT_TRUE(strstr(res.body, "\"id\":\"PPSA07783\"") != NULL, ".ini stripped from builtin id");
    ASSERT_TRUE(strstr(res.body, "\"game_name\":\"Star Wars Jedi: Survivor\"") != NULL,
                "game_name enriched from INI");
    ASSERT_TRUE(strstr(res.body, "\"engine\":\"UE4.27\"") != NULL, "engine enriched from INI");
    ASSERT_TRUE(strstr(res.body, "\"preferred_adapter\":\"pssr_got\"") != NULL,
                "preferred_adapter enriched from INI");
    ASSERT_TRUE(strstr(res.body, "\"fallback_adapter\":\"fsr2_sigscan\"") != NULL,
                "fallback_adapter enriched from INI");
    opti_http_response_free(&res);

    snprintf(req.query, sizeof(req.query), "id=PPSA07783");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/profiles?id=PPSA07783 matches PPSA07783.ini");
    ASSERT_TRUE(strstr(res.body, "jedi-survivor") != NULL, "builtin INI content returned");
    opti_http_response_free(&res);

    opti_webui_destroy_headless(srv);
}

static OPTI_TEST_NOINLINE void test_backend_pack_validators(void) {
    size_t max_b = 0u;
    char   id48[49];
    char   id49[50];
    char   spv64[65];

    memset(id48, 'a', 48u);
    id48[48] = '\0';
    memset(id49, 'a', 49u);
    id49[49] = '\0';
    memset(spv64, 'k', 60u);
    memcpy(spv64 + 60u, ".spv", 5u); /* 64 chars total -> exceeds OPTI_ML_TOKEN_LEN-1 */

    ASSERT_EQ_INT(opti_webui_validate_backend_id("dlss_e"), 1, "valid backend id dlss_e");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("DLSS-K_v2"), 1, "valid backend id DLSS-K_v2");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("A"), 1, "valid 1-char backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id(id48), 1, "valid 48-char backend id");

    ASSERT_EQ_INT(opti_webui_validate_backend_id(NULL), 0, "reject NULL backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id(""), 0, "reject empty backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id(id49), 0, "reject 49-char backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id(".."), 0, "reject .. backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("../etc"), 0, "reject ../etc backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("a/b"), 0, "reject slash in backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("a\\b"), 0, "reject backslash in backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id(".hidden"), 0, "reject leading dot backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("-dash"), 0, "reject leading dash backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("_under"), 0, "reject leading underscore backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("pack.v1"), 0, "reject dot in backend id");
    ASSERT_EQ_INT(opti_webui_validate_backend_id("pack name"), 0, "reject space in backend id");

    ASSERT_EQ_INT(opti_webui_validate_backend_filename("manifest.ini", &max_b), 1, "allow manifest.ini");
    ASSERT_EQ_INT((int)max_b, (int)OPTI_BACKEND_MAX_MANIFEST_BYTES, "manifest.ini cap 256 KiB");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("weights.bin", &max_b), 1, "allow weights.bin");
    ASSERT_EQ_INT((int)max_b, (int)OPTI_BACKEND_MAX_WEIGHTS_BYTES, "weights.bin cap 32 MiB");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("offsets.bin", &max_b), 1, "allow d4r offsets.bin");
    ASSERT_EQ_INT((int)max_b, (int)OPTI_BACKEND_MAX_OFFSETS_BYTES, "offsets.bin cap 64 KiB");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("lut.bin", &max_b), 1, "allow d4r lut.bin");
    ASSERT_EQ_INT((int)max_b, (int)OPTI_BACKEND_MAX_LUT_BYTES, "lut.bin cap 1 MiB");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("conv3x3_v1.2-fp16.spv", &max_b), 1, "allow valid .spv");
    ASSERT_EQ_INT((int)max_b, (int)OPTI_BACKEND_MAX_SPV_BYTES, ".spv cap 2 MiB");

    ASSERT_EQ_INT(opti_webui_validate_backend_filename("nvngx_dlss.dll", NULL), 0, "reject .dll");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("Lossless.dll", NULL), 0, "reject Lossless.dll");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("payload.exe", NULL), 0, "reject .exe");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("libevil.so", NULL), 0, "reject .so");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("mod.prx", NULL), 0, "reject .prx");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("../manifest.ini", NULL), 0, "reject traversal filename");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("sub/pass0.spv", NULL), 0, "reject slash in .spv");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("a..b.spv", NULL), 0, "reject double-dot in .spv");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename(".hidden.spv", NULL), 0, "reject leading dot .spv");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename(".spv", NULL), 0, "reject bare .spv");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("other.ini", NULL), 0, "reject arbitrary .ini");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename("other.bin", NULL), 0, "reject arbitrary .bin");
    ASSERT_EQ_INT(opti_webui_validate_backend_filename(spv64, NULL), 0, "reject 64-char .spv");
}

static OPTI_TEST_NOINLINE void test_backend_pack_manager_headless_and_security(void) {
    static OptiSharedState shm;
    OptiWebUiOptions opts;
    OptiWebUiServer *srv;
    OptiHttpRequest  req;
    OptiHttpResponse res;
    char             tmpdir[128];
    char             bdir[192];
    char             pdir[192];
    char             outside_dir[192];
    char             outside_file[224];
    char             sym_pack[256];
    char             sym_file[256];
    char             wpath[256];
    struct stat      st;
    uint32_t         valid_spv[8];
    uint8_t          weights_bin[64];
    static const char k_v2_manifest[] =
        "manifest_version = 2\n"
        "arch_tag = cnn_e\n"
        "require_fp16 = 1\n"
        "scratch_bytes = 4194304\n"
        "weight0 = weights.bin\n"
        "kernel0 = builtin:ml_conv3x3\n"
        "kernel1 = custom_pass.spv\n"
        "step0 = 0, render, 1, 1, 8, 8, 1, 0, 16, 0, 0, none, 4, 16, 1\n"
        "step1 = 1, output, 1, 1, 8, 8, 1, 32, none, 0, 0, none, 16, 4, 128\n";

    opti_ipc_init(&shm);
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_webui_byo_%d", (int)getpid());
    snprintf(bdir, sizeof(bdir), "%s/backends", tmpdir);
    snprintf(pdir, sizeof(pdir), "%s/profiles", tmpdir);
    snprintf(outside_dir, sizeof(outside_dir), "%s/outside", tmpdir);
    snprintf(outside_file, sizeof(outside_file), "%s/sentinel.txt", outside_dir);

    (void)mkdir(tmpdir, 0755);
    (void)mkdir(outside_dir, 0755);
    {
        FILE *sf = fopen(outside_file, "wb");
        ASSERT_TRUE(sf != NULL, "created outside sentinel file");
        if (sf) {
            ASSERT_EQ_INT((int)fwrite("KEEP_ME", 1u, 7u, sf), 7, "wrote outside sentinel bytes");
            fclose(sf);
        }
    }

    memset(&opts, 0, sizeof(opts));
    opts.shm          = &shm;
    opts.port         = 8787u;
    opts.data_dir     = tmpdir;
    opts.profiles_dir = pdir;
    opts.backends_dir = bdir;

    srv = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "BYO headless server created");

    /* 1. Initial GET /api/backends returns empty list */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/backends");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/backends empty 200");
    ASSERT_TRUE(strstr(res.body, "\"backends\":[]") != NULL, "initial backends list empty");
    opti_http_response_free(&res);

    /* 2. Upload weights.bin (raw binary with NUL bytes) + valid .spv + manifest.ini v2 */
    memset(weights_bin, 0, sizeof(weights_bin));
    weights_bin[0]  = 0x00u;
    weights_bin[1]  = 0x3Cu; /* FP16 1.0 */
    weights_bin[63] = 0xABu;

    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "POST");
    snprintf(req.path, sizeof(req.path), "/api/backends/upload");
    snprintf(req.query, sizeof(req.query), "id=dlss_e&file=weights.bin");
    req.body     = (const char *)weights_bin;
    req.body_len = sizeof(weights_bin);
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "upload weights.bin 200");
    ASSERT_TRUE(strstr(res.body, "\"bytes\":64") != NULL, "weights.bin reports 64 bytes");
    opti_http_response_free(&res);

    snprintf(wpath, sizeof(wpath), "%s/dlss_e/weights.bin", bdir);
    ASSERT_EQ_INT(lstat(wpath, &st), 0, "weights.bin exists on disk");
    ASSERT_TRUE(S_ISREG(st.st_mode), "weights.bin is regular file");
    ASSERT_EQ_INT((int)(st.st_mode & 0666), 0666, "weights.bin chmod 0666 for non-root game UID");

    /* Valid SPIR-V binary (little-endian magic 0x07230203) */
    memset(valid_spv, 0, sizeof(valid_spv));
    valid_spv[0] = 0x07230203u;
    valid_spv[1] = 0x00010500u;
    valid_spv[3] = 1u;
    snprintf(req.query, sizeof(req.query), "id=dlss_e&file=custom_pass.spv");
    req.body     = (const char *)valid_spv;
    req.body_len = sizeof(valid_spv);
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "upload valid .spv 200");
    opti_http_response_free(&res);

    /* Upload v2 manifest.ini */
    snprintf(req.query, sizeof(req.query), "id=dlss_e&file=manifest.ini");
    req.body     = k_v2_manifest;
    req.body_len = sizeof(k_v2_manifest) - 1u;
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "upload v2 manifest.ini 200");
    ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "uploaded pack manifest valid");
    ASSERT_TRUE(strstr(res.body, "\"manifest_version\":2") != NULL, "uploaded pack version 2");
    ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"cnn_e\"") != NULL, "uploaded pack arch_tag cnn_e");
    ASSERT_TRUE(strstr(res.body, "\"kernel_count\":2") != NULL, "uploaded pack 2 kernels");
    ASSERT_TRUE(strstr(res.body, "\"step_count\":2") != NULL, "uploaded pack 2 steps");
    ASSERT_TRUE(strstr(res.body, "\"weight_bytes\":64") != NULL, "uploaded pack weight_bytes 64");
    ASSERT_TRUE(strstr(res.body, "\"scratch_bytes\":4194304") != NULL, "uploaded pack scratch_bytes 4 MiB");
    ASSERT_TRUE(strstr(res.body, "\"require_fp16\":true") != NULL, "uploaded pack require_fp16 true");
    opti_http_response_free(&res);

    /* 3. GET /api/backends lists dlss_e with all metadata and files */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/backends");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/backends populated 200");
    ASSERT_TRUE(strstr(res.body, "\"id\":\"dlss_e\"") != NULL, "GET /api/backends lists dlss_e");
    ASSERT_TRUE(strstr(res.body, "\"name\":\"manifest.ini\"") != NULL, "files list has manifest.ini");
    ASSERT_TRUE(strstr(res.body, "\"name\":\"weights.bin\"") != NULL, "files list has weights.bin");
    ASSERT_TRUE(strstr(res.body, "\"name\":\"custom_pass.spv\"") != NULL, "files list has custom_pass.spv");
    opti_http_response_free(&res);

    /* 4. Security rejections: traversal, forbidden extensions, bad SPIR-V magic, NUL manifest, oversize */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "POST");
    snprintf(req.path, sizeof(req.path), "/api/backends/upload");
    req.body     = "hello";
    req.body_len = 5u;

    snprintf(req.query, sizeof(req.query), "id=..%%2Foutside&file=manifest.ini");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "reject traversal in pack id");
    opti_http_response_free(&res);

    snprintf(req.query, sizeof(req.query), "id=dlss_e&file=..%%2Fescape.ini");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "reject traversal in filename");
    opti_http_response_free(&res);

    {
        static const char *const k_bad_files[] = {
            "nvngx_dlss.dll", "Lossless.dll", "evil.exe", "inject.so", "mod.prx"
        };
        size_t bi;
        for (bi = 0u; bi < sizeof(k_bad_files) / sizeof(k_bad_files[0]); ++bi) {
            snprintf(req.query, sizeof(req.query), "id=dlss_e&file=%s", k_bad_files[bi]);
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 400, "reject forbidden binary extension");
            opti_http_response_free(&res);
        }
    }

    /* Fake PE/DLL bytes disguised as .spv -> rejected by SPIR-V magic check */
    {
        static const char k_fake_spv[25] = "MZ\x90\x00NOT_A_SPIRV_BINARY!!";
        snprintf(req.query, sizeof(req.query), "id=dlss_e&file=fake.spv");
        req.body     = k_fake_spv;
        req.body_len = sizeof(k_fake_spv) - 1u;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 400, "reject non-SPIR-V bytes disguised as .spv");
        opti_http_response_free(&res);
    }

    /* NUL byte inside manifest.ini -> rejected */
    {
        static const char k_nul_manifest[15] = "arch_tag = a\0b";
        snprintf(req.query, sizeof(req.query), "id=dlss_e&file=manifest.ini");
        req.body     = k_nul_manifest;
        req.body_len = sizeof(k_nul_manifest) - 1u;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 400, "reject NUL byte inside manifest.ini");
        opti_http_response_free(&res);
    }

    /* Oversized manifest.ini (> 256 KiB) -> HTTP 413 */
    {
        size_t big_len = OPTI_BACKEND_MAX_MANIFEST_BYTES + 16u;
        char  *big     = (char *)malloc(big_len);
        ASSERT_TRUE(big != NULL, "allocated big manifest buffer");
        if (big) {
            memset(big, 'a', big_len);
            snprintf(req.query, sizeof(req.query), "id=dlss_e&file=manifest.ini");
            req.body     = big;
            req.body_len = big_len;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 413, "oversized manifest.ini rejected with 413");
            opti_http_response_free(&res);
            free(big);
        }
    }

    /* 5. Symlink rejection: symlinked pack dir AND symlinked target file */
    snprintf(sym_pack, sizeof(sym_pack), "%s/sym_pack", bdir);
    snprintf(sym_file, sizeof(sym_file), "%s/dlss_e/sym_link.spv", bdir);
    ASSERT_EQ_INT(symlink(outside_dir, sym_pack), 0, "created symlinked pack dir");
    ASSERT_EQ_INT(symlink(outside_file, sym_file), 0, "created symlinked target file");

    snprintf(req.query, sizeof(req.query), "id=sym_pack&file=manifest.ini");
    req.body     = k_v2_manifest;
    req.body_len = sizeof(k_v2_manifest) - 1u;
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "reject upload into symlinked pack directory");
    opti_http_response_free(&res);

    snprintf(req.query, sizeof(req.query), "id=dlss_e&file=sym_link.spv");
    req.body     = (const char *)valid_spv;
    req.body_len = sizeof(valid_spv);
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "reject upload over symlinked file");
    opti_http_response_free(&res);

    /* DELETE on symlinked pack dir MUST refuse with 400 and leave outside_file intact */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "DELETE");
    snprintf(req.path, sizeof(req.path), "/api/backends/sym_pack");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "DELETE refuses symlinked pack directory");
    opti_http_response_free(&res);
    ASSERT_EQ_INT(lstat(outside_file, &st), 0, "outside sentinel untouched after symlink delete attempt");

    /* GET /api/backends skips symlinked pack dir */
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/backends");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/backends succeeds with symlink present");
    ASSERT_TRUE(strstr(res.body, "\"sym_pack\"") == NULL, "GET /api/backends skips symlinked pack dir");
    opti_http_response_free(&res);

    (void)unlink(sym_pack);
    (void)unlink(sym_file);

    /* 6. Rest-Mode disk-IO guard blocks upload & delete with HTTP 503 */
    {
        OptiRuntimeTelemetry tel_rest;
        memset(&tel_rest, 0, sizeof(tel_rest));
        tel_rest.rest_mode_state = OPTI_POWER_SUSPENDING;
        opti_ipc_write_telemetry(&shm, &tel_rest);

        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/backends/upload");
        snprintf(req.query, sizeof(req.query), "id=dlss_e&file=weights.bin");
        req.body     = (const char *)weights_bin;
        req.body_len = sizeof(weights_bin);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 503, "POST /api/backends/upload blocked 503 in Rest Mode");
        opti_http_response_free(&res);

        snprintf(req.method, sizeof(req.method), "DELETE");
        snprintf(req.path, sizeof(req.path), "/api/backends/dlss_e");
        req.query[0] = '\0';
        req.body     = "";
        req.body_len = 0u;
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 503, "DELETE /api/backends blocked 503 in Rest Mode");
        opti_http_response_free(&res);

        tel_rest.rest_mode_state = OPTI_POWER_RUNNING;
        opti_ipc_write_telemetry(&shm, &tel_rest);
    }

    /* 7. DELETE traversal -> 400, missing -> 404, valid -> 200 + verified gone */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "DELETE");
    snprintf(req.path, sizeof(req.path), "/api/backends/..%%2Foutside");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 400, "DELETE traversal rejected 400");
    opti_http_response_free(&res);

    snprintf(req.path, sizeof(req.path), "/api/backends/no_such_pack");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 404, "DELETE missing pack 404");
    opti_http_response_free(&res);

    snprintf(req.path, sizeof(req.path), "/api/backends/dlss_e");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "DELETE valid pack dlss_e 200");
    ASSERT_TRUE(strstr(res.body, "\"deleted\":\"dlss_e\"") != NULL, "DELETE response names deleted pack");
    opti_http_response_free(&res);

    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/backends");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/backends after delete 200");
    ASSERT_TRUE(strstr(res.body, "\"backends\":[]") != NULL, "pack gone after DELETE");
    opti_http_response_free(&res);

    /* 8. Stage 6 probe engine/dims/swizzle/reactive + one-click Save Probe Profile round-trip */
    {
        OptiRuntimeTelemetry tel_p;
        OptiProbeResult      prb;
        memset(&tel_p, 0, sizeof(tel_p));
        tel_p.rest_mode_state = OPTI_POWER_RUNNING;
        snprintf(tel_p.active_title_id, sizeof(tel_p.active_title_id), "PPSA01234");
        snprintf(tel_p.active_game_name, sizeof(tel_p.active_game_name), "Grand Test Auto VI");
        opti_ipc_write_telemetry(&shm, &tel_p);

        memset(&prb, 0, sizeof(prb));
        prb.status            = OPTI_PROBE_DONE;
        prb.total_submits     = 2u;
        prb.total_dispatches  = 18u;
        prb.total_tables      = 5u;
        prb.candidate_count   = 2u;
        prb.detected_render_w = 1920u;
        prb.detected_render_h = 1080u;
        prb.detected_output_w = 3840u;
        prb.detected_output_h = 2160u;
        snprintf(prb.detected_engine, sizeof(prb.detected_engine), "RAGE9");
        snprintf(prb.suggested_adapter, sizeof(prb.suggested_adapter), "dcb_probe");
        prb.candidates[0].width         = 1920u;
        prb.candidates[0].height        = 1080u;
        prb.candidates[0].data_format   = 0x38u;
        prb.candidates[0].inferred_role = OPTI_ROLE_COLOR;
        prb.candidates[0].swizzle_mode  = 27u;
        prb.candidates[0].confidence    = 0.92f;
        prb.candidates[1].width         = 1920u;
        prb.candidates[1].height        = 1080u;
        prb.candidates[1].data_format   = 0x05u;
        prb.candidates[1].inferred_role = OPTI_ROLE_REACTIVE;
        prb.candidates[1].swizzle_mode  = 25u;
        prb.candidates[1].confidence    = 0.85f;
        opti_ipc_write_probe(&shm, &prb);

        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/probe/result");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "Stage 6 probe result 200");
        ASSERT_TRUE(strstr(res.body, "\"detected_engine\":\"RAGE9\"") != NULL, "probe JSON detected_engine");
        ASSERT_TRUE(strstr(res.body, "\"detected_render_w\":1920") != NULL, "probe JSON detected_render_w");
        ASSERT_TRUE(strstr(res.body, "\"detected_output_w\":3840") != NULL, "probe JSON detected_output_w");
        ASSERT_TRUE(strstr(res.body, "\"swizzle_mode\":27") != NULL, "probe JSON swizzle_mode 27");
        ASSERT_TRUE(strstr(res.body, "\"role\":\"reactive\"") != NULL, "probe JSON OPTI_ROLE_REACTIVE");
        ASSERT_TRUE(strstr(res.body, "engine = RAGE9") != NULL, "probe generated_ini has engine = RAGE9");
        ASSERT_TRUE(strstr(res.body, "reactive_format = 0x005") != NULL, "probe generated_ini has reactive slot");
        opti_http_response_free(&res);

        /* Verify Stage 6 embedded Web UI assets include canvas charts + BYO pack manager + save probe button */
        snprintf(req.path, sizeof(req.path), "/");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET / Stage 6 HTML 200");
        ASSERT_TRUE(strstr(res.body, "canvas-fps") != NULL, "HTML includes FPS canvas");
        ASSERT_TRUE(strstr(res.body, "canvas-ms") != NULL, "HTML includes Frame-Time canvas");
        ASSERT_TRUE(strstr(res.body, "ml-upload-files") != NULL, "HTML includes BYO pack uploader");
        ASSERT_TRUE(strstr(res.body, "btn-probe-save-direct") != NULL, "HTML includes Save Probe Profile button");
        ASSERT_TRUE(strstr(res.body, "cfg-split-compare") != NULL, "HTML includes split-screen compare slider");
        ASSERT_TRUE(strstr(res.body, "btn-split-50") != NULL, "HTML includes 50% split button");
        ASSERT_TRUE(strstr(res.body, "FSR 3.1.6") != NULL, "HTML reflects upgraded 4-pass MIT FSR 3.1.6 label");
        ASSERT_TRUE(strstr(res.body, "FSR 3.1.6 Sharp") != NULL, "HTML uses honest FSR 3.1.6 Sharp title");
        ASSERT_TRUE(strstr(res.body, "id=\"lbl-up-fsr4_full\">FSR 4<") != NULL, "HTML labels fsr4_full tile as FSR 4");
        ASSERT_TRUE(strstr(res.body, "data-upscaler=\"custom_ml\"") == NULL, "HTML removes standalone Custom ML tile");
        ASSERT_TRUE(strstr(res.body, "offsets.bin") != NULL, "HTML notes d4r offsets.bin drop-in");
        ASSERT_TRUE(strstr(res.body, "lut.bin") != NULL, "HTML notes d4r lut.bin drop-in");
        ASSERT_TRUE(strstr(res.body, "data-upscaler=\"dlss\"") != NULL, "HTML includes dedicated DLSS (BYO) tile");
        ASSERT_TRUE(strstr(res.body, "data-dlss-preset=\"dlss_e\"") != NULL, "HTML includes DLSS Preset E button");
        ASSERT_TRUE(strstr(res.body, "data-dlss-preset=\"dlss_k\"") != NULL, "HTML includes DLSS Preset K button");
        ASSERT_TRUE(strstr(res.body, "id=\"tag-up-dlss\"") != NULL, "HTML includes DLSS live status badge");
        ASSERT_TRUE(strstr(res.body, "id=\"btn-dlss-upload-jump\"") != NULL, "HTML includes 1-click BYO Pack Manager jump button");
        ASSERT_TRUE(strstr(res.body, "id=\"byo-packs\"") != NULL, "HTML includes #byo-packs anchor");
        ASSERT_TRUE(strstr(res.body, "pack_dlss_byo.py --preset e --safetensors") != NULL,
                    "HTML includes accurate pack_dlss_byo.py --safetensors hint");
        ASSERT_TRUE(strstr(res.body, "id=\"fsr4-byo-wrap\"") != NULL, "HTML includes optional FSR 4 INT8 BYO panel");
        ASSERT_TRUE(strstr(res.body, "pack_fsr4_byo.py --fsr4-dir") != NULL, "HTML includes pack_fsr4_byo.py hint");
        ASSERT_TRUE(strstr(res.body, "fsr4_model_v07_i8") != NULL, "HTML references fsr4_model_v07_i8");
        ASSERT_TRUE(strstr(res.body, "data-ml-id=\"fsr4_full\"") != NULL, "HTML includes fsr4_full BYO chip");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc\"") != NULL, "HTML uses collapsible accordion categories");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc-sub sub-acc\"") != NULL, "HTML uses nested sub-accordions");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc\" id=\"acc-upscaler\" open>") != NULL,
                    "HTML opens Upscaler card by default");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc\" id=\"acc-fg\" open>") != NULL,
                    "HTML opens Frame Generation card by default");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc hidden\" id=\"acc-drs\">") != NULL,
                    "HTML auto-hides and collapses DRS card by default");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc\" id=\"acc-diag\">") != NULL,
                    "HTML collapses Diagnostics & Logs by default");
        ASSERT_TRUE(strstr(res.body, "<details class=\"acc-sub sub-acc\" id=\"acc-advanced\">") != NULL,
                    "HTML includes collapsed Advanced / Dev sub-accordion inside Diagnostics");
        {
            const char *dp = res.body;
            int         open_count = 0;
            while ((dp = strstr(dp, "<details")) != NULL) {
                const char *gt = strchr(dp, '>');
                if (!gt) break;
                for (const char *q = dp; q + 5 <= gt; ++q) {
                    if (strncmp(q, " open", 5) == 0 &&
                        (q + 5 == gt || q[5] == ' ' || q[5] == '=')) {
                        ++open_count;
                        break;
                    }
                }
                dp = gt + 1;
            }
            ASSERT_EQ_INT(open_count, 2, "HTML opens only Upscaler and Frame Generation by default (all others collapsed)");
        }
        {
            const char *p_up   = strstr(res.body, "id=\"acc-upscaler\"");
            const char *p_fg   = strstr(res.body, "id=\"acc-fg\"");
            const char *p_adv  = strstr(res.body, "id=\"acc-advanced\"");
            const char *p_q    = strstr(res.body, "id=\"quality-wrap\"");
            const char *p_cg   = strstr(res.body, "id=\"cfg-color-grade\"");
            const char *p_skip = strstr(res.body, "id=\"cfg-skip-orig\"");
            ASSERT_TRUE(p_up != NULL && p_fg != NULL && p_q != NULL && p_q > p_up && p_q < p_fg,
                        "Quality preset strip lives inside Upscaler card");
            ASSERT_TRUE(p_up != NULL && p_fg != NULL && p_cg != NULL && p_cg > p_up && p_cg < p_fg,
                        "Color Grading toggle lives inside Upscaler card");
            ASSERT_TRUE(p_adv != NULL && p_skip != NULL && p_skip > p_adv,
                        "Skip Native Upscaler moved into collapsed Advanced / Dev drawer");
            ASSERT_TRUE(strstr(res.body, "Skip Native Upscaler (Extra FPS)") != NULL,
                        "HTML labels Skip Native Upscaler (Extra FPS)");
        }
        ASSERT_TRUE(strstr(res.body, "class=\"sticky-bar\"") != NULL, "HTML includes sticky action bar");
        ASSERT_TRUE(strstr(res.body, "content=\"#151514\"") != NULL, "HTML sets matte charcoal theme-color");
        ASSERT_TRUE(strstr(res.body, "id=\"btn-header-report\"") != NULL, "HTML exposes 1-tap Report (.json) in header");
        ASSERT_TRUE(strstr(res.body, "pipe-strip") == NULL, "HTML removed noisy 9-pill pipe-strip");
        ASSERT_TRUE(strstr(res.body, "brand-mark") == NULL, "HTML removed P5 gradient square badge");
        ASSERT_TRUE(strstr(res.body, "id=\"acc-quality\"") == NULL, "HTML removed top-level Quality & Resolution accordion");
        ASSERT_TRUE(strstr(res.body, "id=\"acc-calibration\"") == NULL, "HTML removed top-level Calibration accordion");
        ASSERT_TRUE(strstr(res.body, "id=\"acc-system\"") == NULL, "HTML removed top-level System & Memory accordion");
        ASSERT_TRUE(strstr(res.body, "cfg-fg-hud") == NULL, "HTML removed automatic FG HUD Protect checkbox");
        ASSERT_TRUE(strstr(res.body, "cfg-fg-antilag") == NULL, "HTML removed automatic FG Anti-Lag checkbox");
        ASSERT_TRUE(strstr(res.body, "cfg-fg-auto-oom") == NULL, "HTML removed automatic FG Low-VRAM checkbox");
        ASSERT_TRUE(strstr(res.body, "diet-choices") == NULL, "HTML removed Memory Diet manual selector");
        ASSERT_TRUE(strstr(res.body, "cfg-rest-pause") == NULL, "HTML removed Rest-Mode manual checkbox");
        ASSERT_TRUE(strstr(res.body, "cfg-lan-enabled") == NULL, "HTML pruned hazardous LAN lockout toggle");
        ASSERT_TRUE(strstr(res.body, "cfg-http-port") == NULL, "HTML pruned hazardous HTTP port input");
        ASSERT_TRUE(strstr(res.body, "cfg-oom-fallback") == NULL, "HTML pruned hazardous OOM disable toggle");
        ASSERT_TRUE(strstr(res.body, "cfg-auto-launch") == NULL, "HTML pruned redundant auto-launch toggle");
        ASSERT_TRUE(strstr(res.body, "cfg-game-patches") == NULL, "HTML pruned hazardous game-patches toggle");
        ASSERT_TRUE(strstr(res.body, "cfg-gpu-ts") == NULL, "HTML pruned internal GPU timestamp toggle");
        ASSERT_TRUE(strstr(res.body, "cfg-preserve-alpha") == NULL, "HTML pruned internal preserve-alpha toggle");
        ASSERT_TRUE(strstr(res.body, "prism5_lang") == NULL, "HTML has zero EN/PL switcher bloat");
        ASSERT_TRUE(strstr(res.body, "quick-presets") == NULL, "HTML has zero Quick-Presets bloat");
        opti_http_response_free(&res);

        snprintf(req.path, sizeof(req.path), "/style.css");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /style.css 200");
        ASSERT_TRUE(strstr(res.body, "--bg:#151514") != NULL || strstr(res.body, "--bg: #151514") != NULL,
                    "CSS uses matte warm charcoal --bg");
        ASSERT_TRUE(strstr(res.body, "--acc:#d97332") != NULL || strstr(res.body, "--acc: #d97332") != NULL,
                    "CSS uses restrained terracotta --acc");
        ASSERT_TRUE(strstr(res.body, "#3b82f6") == NULL, "CSS has zero electric blue #3b82f6");
        ASSERT_TRUE(strstr(res.body, "#38bdf8") == NULL, "CSS has zero neon cyan #38bdf8");
        ASSERT_TRUE(strstr(res.body, "#0a0e17") == NULL, "CSS has zero navy #0a0e17");
        ASSERT_TRUE(strstr(res.body, "linear-gradient") == NULL, "CSS has zero linear-gradient");
        opti_http_response_free(&res);

        snprintf(req.path, sizeof(req.path), "/app.js");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /app.js Stage 6 JS 200");
        ASSERT_TRUE(strstr(res.body, "/api/backends/upload") != NULL, "app.js calls /api/backends/upload");
        ASSERT_TRUE(strstr(res.body, "split_compare_pct") != NULL, "app.js wires split_compare_pct");
        ASSERT_TRUE(strstr(res.body, "updateDlssUi") != NULL, "app.js wires live DLSS BYO badge and Preset E/K selector");
        ASSERT_TRUE(strstr(res.body, "updateFsr4Ui") != NULL, "app.js wires FSR 4 INT8 BYO panel");
        ASSERT_TRUE(strstr(res.body, "FSR 4 INT8 (BYO)") != NULL, "app.js maps FSR 4 INT8 (BYO) badge");
        ASSERT_TRUE(strstr(res.body, "FSR4-i8") != NULL, "app.js detects FSR4-i8 runtime detail");
        ASSERT_TRUE(strstr(res.body, "jumpToByoPackManager") != NULL, "app.js wires 1-click jump to BYO Pack Manager");
        ASSERT_TRUE(strstr(res.body, "--d4r-model") != NULL, "app.js includes pack_dlss_byo.py --d4r-model Preset K hint");
        ASSERT_TRUE(strstr(res.body, "FSR 3.1.6 Sharp") != NULL, "app.js maps honest FSR 3.1.6 Sharp badge");
        ASSERT_TRUE(strstr(res.body, "return (isI8 && s.upscaler_id === \"fsr4_full\") ? \"FSR 4 INT8 (BYO)\" : \"FSR 4\"") != NULL,
                    "app.js maps fsr4_full badge to FSR 4");
        ASSERT_TRUE(strstr(res.body, "detected_engine") != NULL, "app.js renders detected_engine from status");
        ASSERT_TRUE(strstr(res.body, "detected_upscaler") != NULL, "app.js renders detected_upscaler from status");
        ASSERT_TRUE(strstr(res.body, "of_fg_active") != NULL, "app.js renders of_fg_active from status");
        ASSERT_TRUE(strstr(res.body, "isMotionAllowed") != NULL &&
                        strstr(res.body, "updateFgMotionVisibility") != NULL &&
                        strstr(res.body, "s.adapter === \"profile\"") != NULL &&
                        strstr(res.body, "Number(s.adapter_id) === 1") != NULL &&
                        strstr(res.body, "return !!(s.adapter === \"profile\" || Number(s.adapter_id) === 1);") != NULL &&
                        strstr(res.body, "trampoline_active") == NULL &&
                        strstr(res.body, "Requires active 3D Motion Vectors") == NULL,
                    "app.js strictly gates MOTION FG tile to verified native-profile adapter");
        ASSERT_TRUE(strstr(res.body, "gpu.frames_processed > pm.previous") != NULL &&
                    strstr(res.body, "fg_low_latency") != NULL &&
                    strstr(res.body, "cfg-low-latency") != NULL, "monitor freshness and FSR latency control");
        ASSERT_TRUE(strstr(res.body, "updateQualityVisibility") != NULL &&
                        strstr(res.body, "updateDrsVisibility") != NULL &&
                        strstr(res.body, "hasZeroLiveCvars") != NULL &&
                        strstr(res.body, "live_cvars=0") != NULL &&
                        strstr(res.body, "buttons[i].disabled = !available") != NULL &&
                        strstr(res.body, "quality-live") != NULL && strstr(res.body, "quality-help") != NULL,
                    "app.js shows quality status and disables unavailable presets");
        ASSERT_TRUE(strstr(res.body, "No game running") != NULL &&
                        strstr(res.body, "paused_rest") != NULL &&
                        strstr(res.body, "Waiting for game") != NULL,
                    "app.js renders clean Idle and Paused HUD states");
        ASSERT_TRUE(strstr(res.body, "\\(known\\)") != NULL, "app.js strips trailing (known) from fw_version display");
        ASSERT_TRUE(strstr(res.body, "fg_hud_protect") != NULL &&
                        strstr(res.body, "fg_antilag") != NULL &&
                        strstr(res.body, "fg_auto_disable_oom") != NULL &&
                        strstr(res.body, "mem_diet_mode") != NULL &&
                        strstr(res.body, "rest_mode_auto_pause") != NULL &&
                        strstr(res.body, "color_grade_enabled") != NULL &&
                        strstr(res.body, "http_lan_enabled") != NULL &&
                        strstr(res.body, "oom_fallback_passthrough") != NULL &&
                        strstr(res.body, "enable_game_patches") != NULL &&
                        strstr(res.body, "preserve_output_alpha") != NULL,
                    "app.js preserves automatic and pruned config keys safely on Apply");
        ASSERT_TRUE(strstr(res.body, "#38bdf8") == NULL && strstr(res.body, "#a855f7") == NULL &&
                        strstr(res.body, "#f43f5e") == NULL,
                    "app.js chart palette has zero neon cyan/purple/rose");
        ASSERT_TRUE(strstr(res.body, "timeoutMs") != NULL &&
                        strstr(res.body, "Invalid JSON response") != NULL &&
                        strstr(res.body, "statusReqSeq") != NULL &&
                        strstr(res.body, "statusAppliedSeq") != NULL &&
                        strstr(res.body, "Offline (last ok ") != NULL,
                    "app.js enforces fetch timeout, strict HTTP 200 JSON, status ordering, and last-ok age");
        ASSERT_TRUE(strstr(res.body, "configLoaded") != NULL &&
                        strstr(res.body, "updateConfigActionLocks") != NULL &&
                        strstr(res.body, "expected_title_id") != NULL &&
                        strstr(res.body, "expected_generation") != NULL &&
                        strstr(res.body, "configContextKey") != NULL &&
                        strstr(res.body, "configSyncPending") != NULL &&
                        strstr(res.body, "Safe Reset failed: ") != NULL,
                    "app.js guards Apply before load, drops Safe Reset fallback POST, and syncs game switches");
        opti_http_response_free(&res);
    }

    /* 9. Stage 7 split_compare_pct GET/POST/clamping, safe-reset, and dynamic profile count */
    {
        /* GET /api/config includes default split_compare_pct:0 */
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/config");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/config split default 200");
        ASSERT_TRUE(strstr(res.body, "\"split_compare_pct\":0") != NULL, "default split_compare_pct is 0");
        opti_http_response_free(&res);

        /* POST valid split_compare_pct = 50 */
        {
            static const char k_split50[] = "{\"split_compare_pct\":50}";
            snprintf(req.method, sizeof(req.method), "POST");
            snprintf(req.path, sizeof(req.path), "/api/config");
            req.body     = k_split50;
            req.body_len = sizeof(k_split50) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST split_compare_pct=50 200");
            ASSERT_TRUE(strstr(res.body, "\"split_compare_pct\":50") != NULL, "split_compare_pct set to 50");
            ASSERT_TRUE(strstr(res.body, "\"clamped\":false") != NULL, "split_compare_pct=50 not clamped");
            opti_http_response_free(&res);
        }

        /* POST out-of-range split_compare_pct = 150 -> clamped to 99 */
        {
            static const char k_split150[] = "{\"split_compare_pct\":150}";
            req.body     = k_split150;
            req.body_len = sizeof(k_split150) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST split_compare_pct=150 200");
            ASSERT_TRUE(strstr(res.body, "\"split_compare_pct\":99") != NULL, "split_compare_pct clamped high to 99");
            ASSERT_TRUE(strstr(res.body, "\"clamped\":true") != NULL, "split_compare_pct=150 flagged clamped");
            opti_http_response_free(&res);
        }

        /* POST negative split_compare_pct = -10 -> clamped to 0 */
        {
            static const char k_split_neg[] = "{\"split_compare_pct\":-10}";
            req.body     = k_split_neg;
            req.body_len = sizeof(k_split_neg) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST split_compare_pct=-10 200");
            ASSERT_TRUE(strstr(res.body, "\"split_compare_pct\":0") != NULL, "split_compare_pct clamped low to 0");
            ASSERT_TRUE(strstr(res.body, "\"clamped\":true") != NULL, "split_compare_pct=-10 flagged clamped");
            opti_http_response_free(&res);
        }

        /* POST non-numeric split_compare_pct -> 400 */
        {
            static const char k_split_bad[] = "{\"split_compare_pct\":\"half\"}";
            req.body     = k_split_bad;
            req.body_len = sizeof(k_split_bad) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 400, "POST non-numeric split_compare_pct rejected 400");
            opti_http_response_free(&res);
        }

        /* Safe Reset clears split_compare_pct back to 0 */
        {
            static const char k_split65[] = "{\"split_compare_pct\":65}";
            req.body     = k_split65;
            req.body_len = sizeof(k_split65) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST split_compare_pct=65 200");
            opti_http_response_free(&res);

            snprintf(req.path, sizeof(req.path), "/api/safe-reset");
            req.body     = "";
            req.body_len = 0u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST /api/safe-reset 200");
            ASSERT_TRUE(strstr(res.body, "\"split_compare_pct\":0") != NULL, "Safe Reset clears split_compare_pct to 0");
            opti_http_response_free(&res);
        }

        /* Dynamic built-in profile listing works cleanly as embedded profile library grows (9 -> 15+) */
        snprintf(req.method, sizeof(req.method), "GET");
        snprintf(req.path, sizeof(req.path), "/api/profiles");
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "GET /api/profiles dynamic embedded profiles 200");
        ASSERT_TRUE(strstr(res.body, "\"source\":\"builtin\"") != NULL, "embedded profiles present dynamically");
        opti_http_response_free(&res);

        /* 10. Dedicated DLSS (BYO) Preset E / Preset K config mapping (zero ABI breakage) */
        {
            static const char k_dlss_e_canon[] = "{\"upscaler\":\"custom_ml\",\"custom_backend_id\":\"dlss_e\"}";
            static const char k_dlss_k_canon[] = "{\"upscaler\":\"custom_ml\",\"custom_backend_id\":\"dlss_k\"}";
            static const char k_dlss_k_short[] = "{\"upscaler\":\"dlss_k\"}";
            static const char k_dlss_e_short[] = "{\"upscaler\":\"dlss\"}";
            static const char k_dlss_order[]   = "{\"upscaler\":\"dlss_e\",\"custom_backend_id\":\"dlss_k\"}";
            static const char k_dlss_bad[]     = "{\"upscaler\":\"dlss_fake\"}";

            snprintf(req.method, sizeof(req.method), "POST");
            snprintf(req.path, sizeof(req.path), "/api/config");

            req.body     = k_dlss_e_canon;
            req.body_len = sizeof(k_dlss_e_canon) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST canonical DLSS Preset E 200");
            ASSERT_TRUE(strstr(res.body, "\"upscaler\":\"custom_ml\"") != NULL, "DLSS Preset E maps to custom_ml");
            ASSERT_TRUE(strstr(res.body, "\"custom_backend_id\":\"dlss_e\"") != NULL, "DLSS Preset E id=dlss_e");
            opti_http_response_free(&res);

            req.body     = k_dlss_k_canon;
            req.body_len = sizeof(k_dlss_k_canon) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST canonical DLSS Preset K 200");
            ASSERT_TRUE(strstr(res.body, "\"upscaler\":\"custom_ml\"") != NULL, "DLSS Preset K maps to custom_ml");
            ASSERT_TRUE(strstr(res.body, "\"custom_backend_id\":\"dlss_k\"") != NULL, "DLSS Preset K id=dlss_k");
            opti_http_response_free(&res);

            req.body     = k_dlss_k_short;
            req.body_len = sizeof(k_dlss_k_short) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST shorthand upscaler=dlss_k 200");
            ASSERT_TRUE(strstr(res.body, "\"upscaler\":\"custom_ml\"") != NULL, "dlss_k shorthand maps to custom_ml");
            ASSERT_TRUE(strstr(res.body, "\"custom_backend_id\":\"dlss_k\"") != NULL, "dlss_k shorthand sets dlss_k");
            opti_http_response_free(&res);

            req.body     = k_dlss_e_short;
            req.body_len = sizeof(k_dlss_e_short) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST shorthand upscaler=dlss preserves valid preset");
            ASSERT_TRUE(strstr(res.body, "\"custom_backend_id\":\"dlss_k\"") != NULL, "upscaler=dlss keeps dlss_k if already selected");
            opti_http_response_free(&res);

            req.body     = k_dlss_order;
            req.body_len = sizeof(k_dlss_order) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 200, "POST explicit custom_backend_id overrides shorthand");
            ASSERT_TRUE(strstr(res.body, "\"custom_backend_id\":\"dlss_k\"") != NULL, "explicit custom_backend_id wins");
            opti_http_response_free(&res);

            req.body     = k_dlss_bad;
            req.body_len = sizeof(k_dlss_bad) - 1u;
            opti_webui_handle_request(srv, &req, &res);
            ASSERT_EQ_INT(res.status, 400, "POST unknown dlss_fake rejected 400");
            opti_http_response_free(&res);
        }

        /* 11. d4r Preset K (D4RK0002) raw drop-in & packed manifest upload/inspection/validation */
        {
            const size_t pak_size = 5120u + 32768u; /* 32B D4RKP501 + 4768B D4RK0002 -> 4864 + 64B w -> 5120 + 32KiB lut */
            uint8_t *off_buf = (uint8_t *)calloc(1u, 4768u);
            uint8_t *lut_buf = (uint8_t *)calloc(1u, 32768u);
            uint8_t *pak_buf = (uint8_t *)calloc(1u, pak_size);
            static const char k_d4r_manifest[] =
                "manifest_version = 2\n"
                "arch_tag = d4r_k\n"
                "require_fp16 = 0\n"
                "weight0 = weights.bin\n";

            ASSERT_TRUE(off_buf != NULL && lut_buf != NULL && pak_buf != NULL, "allocated d4r test buffers");
            if (off_buf && lut_buf && pak_buf) {
                /* Reject bad offsets.bin size and bad magic */
                memset(&req, 0, sizeof(req));
                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/backends/upload");
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=offsets.bin");
                req.body     = "short";
                req.body_len = 5u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 400, "reject wrong-size offsets.bin");
                opti_http_response_free(&res);

                memcpy(off_buf, "BADMAGIC", 8u);
                req.body     = (const char *)off_buf;
                req.body_len = 4768u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 400, "reject bad-magic offsets.bin");
                opti_http_response_free(&res);

                /* Reject bad lut.bin size */
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=lut.bin");
                req.body     = (const char *)pak_buf;
                req.body_len = 8192u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 400, "reject non-32K/512K lut.bin");
                opti_http_response_free(&res);

                /* Upload valid raw d4r k-model (weights.bin + 32 KiB lut.bin + D4RK0002 offsets.bin) */
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=weights.bin");
                req.body     = (const char *)weights_bin;
                req.body_len = sizeof(weights_bin);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload d4r weights.bin 200");
                opti_http_response_free(&res);

                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=lut.bin");
                req.body     = (const char *)lut_buf;
                req.body_len = 32768u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload valid 32 KiB d4r lut.bin 200");
                opti_http_response_free(&res);

                memset(off_buf, 0, 4768u);
                memcpy(off_buf, "D4RK0002", 8u);
                off_buf[8]  = 11u; /* count = 11 layers */
                off_buf[12] = 64u; /* weightSize = sizeof(weights_bin) = 64 */
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=offsets.bin");
                req.body     = (const char *)off_buf;
                req.body_len = 4768u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload valid D4RK0002 offsets.bin 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "raw d4r k-model inspected valid");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"d4r_k\"") != NULL, "raw d4r k-model arch_tag d4r_k");
                ASSERT_TRUE(strstr(res.body, "\"kernel_count\":7") != NULL, "raw d4r k-model 7 kernels");
                ASSERT_TRUE(strstr(res.body, "\"step_count\":50") != NULL, "raw d4r k-model 50 steps");
                opti_http_response_free(&res);

                /* GET /api/backends lists dlss_k as valid d4r_k */
                snprintf(req.method, sizeof(req.method), "GET");
                snprintf(req.path, sizeof(req.path), "/api/backends");
                req.query[0] = '\0';
                req.body     = "";
                req.body_len = 0u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "GET /api/backends with raw d4r_k 200");
                ASSERT_TRUE(strstr(res.body, "\"id\":\"dlss_k\"") != NULL, "GET /api/backends lists dlss_k");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "dlss_k marked valid in listing");
                opti_http_response_free(&res);

                /* Delete raw dlss_k cleanly, then test packed manifest.ini (arch_tag = d4r_k) + single weights.bin */
                snprintf(req.method, sizeof(req.method), "DELETE");
                snprintf(req.path, sizeof(req.path), "/api/backends/dlss_k");
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "DELETE raw dlss_k 200");
                opti_http_response_free(&res);

                /* Reject corrupt/non-D4RKP501 weights.bin when manifest.ini declares arch_tag = d4r_k */
                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/backends/upload");
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=weights.bin");
                req.body     = (const char *)pak_buf;
                req.body_len = 8192u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload non-D4RKP501 weights.bin 200");
                opti_http_response_free(&res);

                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=manifest.ini");
                req.body     = k_d4r_manifest;
                req.body_len = sizeof(k_d4r_manifest) - 1u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload d4r_k manifest.ini 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL,
                            "non-D4RKP501 weights.bin rejected fail-closed");
                opti_http_response_free(&res);

                /* Build a real D4RKP501 packed weights.bin (32B hdr + 4768B D4RK0002 + 64B w + 32KiB lut) */
                memset(pak_buf, 0, pak_size);
                memcpy(pak_buf, "D4RKP501", 8u);
                pak_buf[8]  = (uint8_t)(4768u & 0xFFu);
                pak_buf[9]  = (uint8_t)((4768u >> 8) & 0xFFu);
                pak_buf[12] = 64u; /* wb = 64 */
                pak_buf[16] = (uint8_t)(32768u & 0xFFu);
                pak_buf[17] = (uint8_t)((32768u >> 8) & 0xFFu);
                memcpy(pak_buf + 32u, off_buf, 4768u);

                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=weights.bin");
                req.body     = (const char *)pak_buf;
                req.body_len = pak_size;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload valid D4RKP501 packed weights.bin 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "packed D4RKP501 d4r_k valid");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"d4r_k\"") != NULL, "packed D4RKP501 arch_tag d4r_k");
                ASSERT_TRUE(strstr(res.body, "\"kernel_count\":7") != NULL, "packed D4RKP501 7 kernels");
                ASSERT_TRUE(strstr(res.body, "\"step_count\":50") != NULL, "packed D4RKP501 50 steps");
                opti_http_response_free(&res);

                /* Also accept standalone D4RKP501 weights.bin without manifest.ini */
                snprintf(req.method, sizeof(req.method), "DELETE");
                snprintf(req.path, sizeof(req.path), "/api/backends/dlss_k");
                req.query[0] = '\0';
                req.body     = "";
                req.body_len = 0u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "DELETE packed dlss_k 200");
                opti_http_response_free(&res);

                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/backends/upload");
                snprintf(req.query, sizeof(req.query), "id=dlss_k&file=weights.bin");
                req.body     = (const char *)pak_buf;
                req.body_len = pak_size;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload standalone D4RKP501 weights.bin 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "standalone D4RKP501 valid");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"d4r_k\"") != NULL, "standalone D4RKP501 arch_tag d4r_k");
                opti_http_response_free(&res);

                snprintf(req.method, sizeof(req.method), "DELETE");
                snprintf(req.path, sizeof(req.path), "/api/backends/dlss_k");
                req.query[0] = '\0';
                req.body     = "";
                req.body_len = 0u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "DELETE standalone D4RKP501 dlss_k 200");
                opti_http_response_free(&res);
            }
            free(off_buf);
            free(lut_buf);
            free(pak_buf);
        }

        /* 13. Clean-room FSR 4 INT8 (FSR4P501 131936 B) validation, auto-manifest, and fail-closed checks */
        {
            const size_t fsr4_sz = 131936u;
            uint8_t     *f4      = (uint8_t *)calloc(1u, fsr4_sz);
            static const char k_fsr4_manifest_short[] =
                "version = 2\n"
                "arch = fsr4_i8\n"
                "name = FSR4 INT8 (BYO)\n"
                "require_fp16 = 0\n"
                "weights_file = weights.bin\n"
                "steps = 14\n";
            uint32_t pi;
            uint32_t j;
            uint32_t fnv;
            size_t   bi;

            ASSERT_TRUE(f4 != NULL, "allocated FSR4P501 test buffer");
            if (f4) {
                /* Helper macro to write LE32 into f4 */
                #define PUT_LE32(buf_, off_, val_) do { \
                    uint32_t _v = (uint32_t)(val_); \
                    (buf_)[(off_) + 0u] = (uint8_t)(_v & 0xFFu); \
                    (buf_)[(off_) + 1u] = (uint8_t)((_v >> 8) & 0xFFu); \
                    (buf_)[(off_) + 2u] = (uint8_t)((_v >> 16) & 0xFFu); \
                    (buf_)[(off_) + 3u] = (uint8_t)((_v >> 24) & 0xFFu); \
                } while (0)
                #define RECOMPUTE_FSR4_FNV(buf_) do { \
                    fnv = 0x811c9dc5u; \
                    for (bi = 64u; bi < fsr4_sz; ++bi) { \
                        fnv ^= (uint32_t)(buf_)[bi]; \
                        fnv *= 0x01000193u; \
                    } \
                    PUT_LE32((buf_), 60u, fnv); \
                } while (0)

                memcpy(f4, "FSR4P501", 8u);
                PUT_LE32(f4, 8u, 1u);       /* version = 1 */
                PUT_LE32(f4, 12u, 14u);     /* pass_count = 14 */
                PUT_LE32(f4, 16u, 0u);      /* preset_id = 0 (quality) */
                PUT_LE32(f4, 20u, 1u);      /* flags = bit0 synth */
                PUT_LE32(f4, 24u, 131936u); /* total_bytes */
                PUT_LE32(f4, 28u, 64u);     /* pass_table_off */
                PUT_LE32(f4, 32u, 1792u);   /* pass_table_bytes */
                PUT_LE32(f4, 36u, 1856u);   /* p0_fp16_off */
                PUT_LE32(f4, 40u, 1024u);   /* p0_fp16_bytes */
                PUT_LE32(f4, 44u, 2880u);   /* i8_weights_off */
                PUT_LE32(f4, 48u, 122880u); /* i8_weights_bytes */
                PUT_LE32(f4, 52u, 125760u); /* biases_f32_off */
                PUT_LE32(f4, 56u, 6176u);   /* biases_f32_bytes */
                for (pi = 0u; pi < 14u; ++pi) {
                    uint8_t *ent = f4 + 64u + (size_t)pi * 128u;
                    PUT_LE32(ent, 0u, pi); /* pass_idx = pi */
                    for (j = 0u; j < 11u; ++j) {
                        PUT_LE32(ent, 72u + (size_t)j * 4u, 0x3F800000u); /* 1.0f */
                    }
                }
                RECOMPUTE_FSR4_FNV(f4);

                /* 1-click weights.bin-only upload to fsr4_full auto-generates manifest.ini */
                memset(&req, 0, sizeof(req));
                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/backends/upload");
                snprintf(req.query, sizeof(req.query), "id=fsr4_full&file=weights.bin");
                req.body     = (const char *)f4;
                req.body_len = fsr4_sz;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "1-click FSR4P501 weights.bin upload 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "1-click FSR4P501 valid");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"fsr4_i8\"") != NULL, "1-click FSR4P501 arch_tag fsr4_i8");
                ASSERT_TRUE(strstr(res.body, "\"kernel_count\":6") != NULL, "1-click FSR4P501 6 kernels");
                ASSERT_TRUE(strstr(res.body, "\"step_count\":14") != NULL, "1-click FSR4P501 14 passes");
                ASSERT_TRUE(strstr(res.body, "\"weight_bytes\":131936") != NULL, "1-click FSR4P501 exact 131936 B");
                ASSERT_TRUE(strstr(res.body, "\"name\":\"manifest.ini\"") != NULL,
                            "1-click FSR4P501 auto-generated manifest.ini");
                opti_http_response_free(&res);

                /* GET /api/backends lists fsr4_full as valid fsr4_i8 */
                snprintf(req.method, sizeof(req.method), "GET");
                snprintf(req.path, sizeof(req.path), "/api/backends");
                req.query[0] = '\0';
                req.body     = "";
                req.body_len = 0u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "GET /api/backends with fsr4_full 200");
                ASSERT_TRUE(strstr(res.body, "\"id\":\"fsr4_full\"") != NULL, "listing includes fsr4_full");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"fsr4_i8\"") != NULL, "listing shows fsr4_i8");
                opti_http_response_free(&res);

                /* Upload short-key manifest.ini (version/arch/weights_file/steps) + FSR4P501 to fsr31_sharp */
                snprintf(req.method, sizeof(req.method), "POST");
                snprintf(req.path, sizeof(req.path), "/api/backends/upload");
                snprintf(req.query, sizeof(req.query), "id=fsr31_sharp&file=manifest.ini");
                req.body     = k_fsr4_manifest_short;
                req.body_len = sizeof(k_fsr4_manifest_short) - 1u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload fsr4_i8 short manifest.ini before weights 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL,
                            "fsr4_i8 manifest without weights.bin fails closed");
                opti_http_response_free(&res);

                snprintf(req.query, sizeof(req.query), "id=fsr31_sharp&file=weights.bin");
                req.body     = (const char *)f4;
                req.body_len = fsr4_sz;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload FSR4P501 weights.bin to fsr31_sharp 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":true") != NULL, "fsr31_sharp short-manifest + FSR4P501 valid");
                ASSERT_TRUE(strstr(res.body, "\"arch_tag\":\"fsr4_i8\"") != NULL, "fsr31_sharp arch_tag fsr4_i8");
                opti_http_response_free(&res);

                /* Fail-closed: corrupt checksum (1-bit payload flip) */
                f4[3000] ^= 0x01u;
                snprintf(req.query, sizeof(req.query), "id=fsr31_sharp&file=weights.bin");
                req.body     = (const char *)f4;
                req.body_len = fsr4_sz;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "upload bad-checksum FSR4P501 200");
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "bad FNV-1a checksum fails closed");
                ASSERT_TRUE(strstr(res.body, "checksum mismatch") != NULL, "reports checksum mismatch");
                opti_http_response_free(&res);
                f4[3000] ^= 0x01u;

                /* Fail-closed: bad pass_idx even with valid FNV-1a */
                PUT_LE32(f4 + 64u + 128u, 0u, 99u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "bad pass_idx fails closed");
                ASSERT_TRUE(strstr(res.body, "pass table index") != NULL, "reports bad pass table index");
                opti_http_response_free(&res);
                PUT_LE32(f4 + 64u + 128u, 0u, 1u);

                /* Fail-closed: NaN in w_scale[0] even with valid FNV-1a */
                PUT_LE32(f4 + 64u, 72u, 0x7FC00000u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "NaN scale fails closed");
                ASSERT_TRUE(strstr(res.body, "non-finite scale") != NULL, "reports non-finite scale");
                opti_http_response_free(&res);
                PUT_LE32(f4 + 64u, 72u, 0x3F800000u);

                /* Fail-closed: +Inf in FP32 bias even with valid FNV-1a */
                PUT_LE32(f4, 125760u, 0x7F800000u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "+Inf bias fails closed");
                ASSERT_TRUE(strstr(res.body, "non-finite bias") != NULL, "reports non-finite bias");
                opti_http_response_free(&res);
                PUT_LE32(f4, 125760u, 0x00000000u);

                /* Fail-closed: OOB weight tensor offset in P0 (sec_sz=1024) */
                PUT_LE32(f4 + 64u, 16u, 1024u);
                PUT_LE32(f4 + 64u, 32u, 64u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "OOB weight offset fails closed");
                ASSERT_TRUE(strstr(res.body, "weight offset out of range") != NULL, "reports weight offset OOB");
                opti_http_response_free(&res);
                PUT_LE32(f4 + 64u, 16u, 0u);
                PUT_LE32(f4 + 64u, 32u, 0u);

                /* Fail-closed: zero activation scale */
                PUT_LE32(f4 + 64u, 88u, 0u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "zero act_scale[0] fails closed");
                ASSERT_TRUE(strstr(res.body, "non-positive activation scale") != NULL, "reports non-positive act scale");
                opti_http_response_free(&res);
                PUT_LE32(f4 + 64u, 88u, 0x3F800000u);

                /* Fail-closed: invalid preset_id (99) */
                PUT_LE32(f4, 16u, 99u);
                RECOMPUTE_FSR4_FNV(f4);
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "invalid preset_id fails closed");
                opti_http_response_free(&res);
                PUT_LE32(f4, 16u, 0u);

                /* Fail-closed: wrong FSR4P501 size (1024 B) */
                req.body     = (const char *)f4;
                req.body_len = 1024u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_TRUE(strstr(res.body, "\"manifest_valid\":false") != NULL, "truncated FSR4P501 fails closed");
                ASSERT_TRUE(strstr(res.body, "131936") != NULL, "reports expected 131936 B");
                opti_http_response_free(&res);

                #undef PUT_LE32
                #undef RECOMPUTE_FSR4_FNV

                /* Clean up fsr4_full and fsr31_sharp test dirs */
                snprintf(req.method, sizeof(req.method), "DELETE");
                snprintf(req.path, sizeof(req.path), "/api/backends/fsr4_full");
                req.query[0] = '\0';
                req.body     = "";
                req.body_len = 0u;
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "DELETE fsr4_full 200");
                opti_http_response_free(&res);

                snprintf(req.path, sizeof(req.path), "/api/backends/fsr31_sharp");
                opti_webui_handle_request(srv, &req, &res);
                ASSERT_EQ_INT(res.status, 200, "DELETE fsr31_sharp 200");
                opti_http_response_free(&res);
            }
            free(f4);
        }
    }

    opti_webui_destroy_headless(srv);
    (void)unlink(outside_file);
    (void)rmdir(outside_dir);
    (void)rmdir(bdir);
    (void)rmdir(pdir);
    (void)rmdir(tmpdir);
}

static int http_loopback_send_bin(uint16_t    port,
                                  const char *hdr,
                                  const void *body,
                                  size_t      body_len,
                                  char       *resp_buf,
                                  size_t      resp_cap) {
    int                fd;
    struct sockaddr_in sa;
    struct timeval     tv   = {3, 0};
    size_t             hlen = strlen(hdr);
    size_t             sent = 0u;
    size_t             got  = 0u;

    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(0x7F000001u);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    while (sent < hlen) {
        ssize_t w = send(fd, hdr + sent, hlen - sent, 0);
        if (w <= 0) { close(fd); return -1; }
        sent += (size_t)w;
    }
    sent = 0u;
    while (sent < body_len) {
        size_t  chunk = body_len - sent;
        ssize_t w;
        if (chunk > 8192u) chunk = 8192u;
        w = send(fd, (const char *)body + sent, chunk, 0);
        if (w <= 0) break;
        sent += (size_t)w;
    }
    while (got + 1u < resp_cap) {
        ssize_t r = recv(fd, resp_buf + got, resp_cap - 1u - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
    }
    resp_buf[got] = '\0';
    close(fd);
    return (int)got;
}

static OPTI_TEST_NOINLINE void test_live_tcp_backend_streaming_upload(void) {
    static OptiSharedState shm;
    OptiWebUiOptions opts;
    OptiWebUiServer *srv;
    uint16_t         port;
    char             tmpdir[128];
    char             bdir[192];
    char             wpath[256];
    char             hdr[512];
    char             resp[8192];
    size_t           big_sz = 131072u; /* 128 KiB: strictly > OPTI_HTTP_MAX_BODY_BYTES (64 KiB) */
    uint8_t         *payload;
    uint8_t         *verify;
    size_t           i;
    int              n;

    opti_ipc_init(&shm);
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/opti_webui_stream_%d", (int)getpid());
    snprintf(bdir, sizeof(bdir), "%s/backends", tmpdir);

    memset(&opts, 0, sizeof(opts));
    opts.shm             = &shm;
    opts.bind_addr       = "127.0.0.1";
    opts.port            = (uint16_t)(24500u + ((unsigned int)getpid() % 4000u));
    opts.fallback_ports  = 8u;
    opts.data_dir        = tmpdir;
    opts.backends_dir    = bdir;
    opts.attempt_handoff = 0u;

    srv = opti_webui_server_start(&opts);
    ASSERT_TRUE(srv != NULL, "streaming upload TCP server started");
    port = opti_webui_server_get_port(srv);

    payload = (uint8_t *)malloc(big_sz);
    verify  = (uint8_t *)malloc(big_sz);
    ASSERT_TRUE(payload != NULL && verify != NULL, "allocated 128 KiB streaming test buffers");
    if (payload && verify) {
        FILE *f;
        for (i = 0u; i < big_sz; ++i) {
            payload[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        }

        /* Stream 128 KiB weights.bin over real TCP (exceeds 64 KiB normal cap, succeeds via streaming) */
        snprintf(hdr, sizeof(hdr),
                 "POST /api/backends/upload?id=tcp_pack&file=weights.bin HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Type: application/octet-stream\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n",
                 big_sz);
        n = http_loopback_send_bin(port, hdr, payload, big_sz, resp, sizeof(resp));
        ASSERT_TRUE(n > 0 && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
                        strstr(resp, "\"bytes\":131072") != NULL,
                    "live TCP streaming 128 KiB weights.bin upload 200");

        /* Verify exact byte-for-byte integrity on disk */
        snprintf(wpath, sizeof(wpath), "%s/tcp_pack/weights.bin", bdir);
        f = fopen(wpath, "rb");
        ASSERT_TRUE(f != NULL, "streamed weights.bin opened on disk");
        if (f) {
            size_t got = fread(verify, 1u, big_sz, f);
            fclose(f);
            ASSERT_EQ_INT((int)got, (int)big_sz, "streamed weights.bin exact byte length");
            ASSERT_EQ_INT(memcmp(payload, verify, big_sz), 0, "streamed weights.bin exact byte match");
        }

        /* Verify oversized manifest.ini (300 KiB > 256 KiB cap) returns 413 immediately over TCP */
        snprintf(hdr, sizeof(hdr),
                 "POST /api/backends/upload?id=tcp_pack&file=manifest.ini HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Length: 300000\r\n"
                 "Connection: close\r\n\r\n");
        n = http_loopback_send_bin(port, hdr, "", 0u, resp, sizeof(resp));
        ASSERT_TRUE(n > 0 && strstr(resp, "413") != NULL,
                    "live TCP oversized manifest.ini returns 413");

        /* Verify normal POST /api/profiles STILL enforces 64 KiB cap (413 on 128 KiB) */
        snprintf(hdr, sizeof(hdr),
                 "POST /api/profiles/PPSA11111 HTTP/1.1\r\n"
                 "Host: 127.0.0.1\r\n"
                 "Content-Length: %zu\r\n"
                 "Connection: close\r\n\r\n",
                 big_sz);
        n = http_loopback_send_bin(port, hdr, "", 0u, resp, sizeof(resp));
        ASSERT_TRUE(n > 0 && strstr(resp, "413") != NULL,
                    "live TCP POST /api/profiles still enforces 64 KiB cap (413)");

        /* GET /api/backends and DELETE /api/backends/tcp_pack over live TCP */
        n = http_loopback_roundtrip(port,
                                    "GET /api/backends HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    resp, sizeof(resp));
        ASSERT_TRUE(n > 0 && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
                        strstr(resp, "\"id\":\"tcp_pack\"") != NULL,
                    "live TCP GET /api/backends lists tcp_pack");

        n = http_loopback_roundtrip(port,
                                    "DELETE /api/backends/tcp_pack HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                                    resp, sizeof(resp));
        ASSERT_TRUE(n > 0 && strstr(resp, "HTTP/1.1 200 OK") != NULL &&
                        strstr(resp, "\"deleted\":\"tcp_pack\"") != NULL,
                    "live TCP DELETE /api/backends/tcp_pack 200");
    }

    free(payload);
    free(verify);
    opti_webui_server_stop(srv);
    (void)rmdir(bdir);
    (void)rmdir(tmpdir);
}

static int json_basic_validate(const char *s, size_t len) {
    size_t i = 0u;
    int    depth = 0;
    int    in_str = 0;
    int    esc = 0;
    char   stack[64];

    if (!s || len < 2u || s[0] != '{') {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (in_str) {
            if (esc) {
                esc = 0;
            } else if (c == '\\') {
                esc = 1;
            } else if (c == '"') {
                in_str = 0;
            } else if (c < 0x20u) {
                return 0; /* Unescaped control byte inside JSON string */
            }
        } else {
            if (c == '"') {
                in_str = 1;
            } else if (c == '{' || c == '[') {
                if (depth >= (int)sizeof(stack)) return 0;
                stack[depth++] = (char)c;
            } else if (c == '}') {
                if (depth <= 0 || stack[--depth] != '{') return 0;
            } else if (c == ']') {
                if (depth <= 0 || stack[--depth] != '[') return 0;
            }
        }
    }
    return (!in_str && !esc && depth == 0) ? 1 : 0;
}

static OPTI_TEST_NOINLINE void test_auto_diag_report_and_status(void) {
    OptiSharedState     *shm;
    OptiWebUiOptions     opts;
    OptiWebUiServer     *srv;
    OptiRuntimeTelemetry tel;
    OptiAutoDiag        *ad;
    OptiHttpRequest      req;
    OptiHttpResponse     res;
    uint32_t             i;

    shm = (OptiSharedState *)calloc(1u, sizeof(*shm));
    ad  = (OptiAutoDiag *)calloc(1u, sizeof(*ad));
    ASSERT_TRUE(shm != NULL && ad != NULL, "allocated shm and auto_diag buffers");
    if (!shm || !ad) {
        free(shm);
        free(ad);
        return;
    }

    opti_ipc_init(shm);
    memset(&opts, 0, sizeof(opts));
    opts.shm  = shm;
    opts.port = 8787;
    srv = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "created headless server for auto_diag tests");

    memset(&tel, 0, sizeof(tel));
    tel.console_model   = OPTI_CONSOLE_BASE;
    tel.lifecycle_state = OPTI_STATE_ACTIVE;
    snprintf(tel.active_title_id, sizeof(tel.active_title_id), "PPSA99900");
    snprintf(tel.active_game_name, sizeof(tel.active_game_name), "Phantom Blade Zero");
    opti_ipc_write_telemetry(shm, &tel);

    /* Populate full worst-case OptiAutoDiag (14 hooks, 48 unmatched NIDs, 6 traces, 12 candidates, 128 logs) */
    snprintf(ad->param_json_name, sizeof(ad->param_json_name), "Phantom Blade \"Zero\" \\ Demo");
    snprintf(ad->param_json_version, sizeof(ad->param_json_version), "01.002.000");
    snprintf(ad->param_json_path, sizeof(ad->param_json_path), "/mnt/sandbox/PPSA99900_000/app0/sce_sys/param.json");
    snprintf(ad->detected_engine, sizeof(ad->detected_engine), "UE5.4");
    snprintf(ad->detected_upscaler, sizeof(ad->detected_upscaler), "UE5 TSR");
    snprintf(ad->engine_signals, sizeof(ad->engine_signals), "++UE5+Release-5.4,r.TSR.,r.Nanite.,r.Lumen.");
    snprintf(ad->loaded_gfx_prxs, sizeof(ad->loaded_gfx_prxs), "libSceAgcDriver.sprx,libSceVideoOut.sprx");

    ad->hook_count = OPTI_AUTO_DIAG_MAX_HOOKS;
    for (i = 0u; i < OPTI_AUTO_DIAG_MAX_HOOKS; ++i) {
        snprintf(ad->dynsec_hooks[i].name, sizeof(ad->dynsec_hooks[i].name), "hook_%u", (unsigned)i);
        snprintf(ad->dynsec_hooks[i].nid, sizeof(ad->dynsec_hooks[i].nid), "NID_%02u_ABC", (unsigned)i);
        ad->dynsec_hooks[i].status    = i % 4u; /* missing / found_bound / found_lazy / found_external */
        ad->dynsec_hooks[i].got_va    = UINT64_C(0x10a3eaa28) + (uint64_t)i * 8u;
        ad->dynsec_hooks[i].target_va = (i % 4u == 0u) ? 0u : (UINT64_C(0x8001234500) + (uint64_t)i * 16u);
    }
    snprintf(ad->dynsec_hooks[0].name, sizeof(ad->dynsec_hooks[0].name), "sceVideoOutRegisterBuffers2");
    snprintf(ad->dynsec_hooks[0].nid, sizeof(ad->dynsec_hooks[0].nid), "rKBUtgRrtbk");
    ad->dynsec_hooks[0].status = OPTI_HOOK_FOUND_LAZY;

    ad->unmatched_count = OPTI_AUTO_DIAG_MAX_UNMATCHED;
    for (i = 0u; i < OPTI_AUTO_DIAG_MAX_UNMATCHED; ++i) {
        snprintf(ad->unmatched_gfx_nids[i].lib, sizeof(ad->unmatched_gfx_nids[i].lib), "libSceAgcDriver");
        snprintf(ad->unmatched_gfx_nids[i].nid, sizeof(ad->unmatched_gfx_nids[i].nid), "UNM_%02u_XYZ", (unsigned)i);
        ad->unmatched_gfx_nids[i].got_va = UINT64_C(0x10b000000) + (uint64_t)i * 8u;
    }

    ad->adapter_trace_count = OPTI_AUTO_DIAG_MAX_ADAPTERS;
    snprintf(ad->adapter_trace[0].adapter, sizeof(ad->adapter_trace[0].adapter), "profile");
    snprintf(ad->adapter_trace[0].status, sizeof(ad->adapter_trace[0].status), "skipped");
    ad->adapter_trace[0].confidence_pct = 0u;
    snprintf(ad->adapter_trace[0].reason, sizeof(ad->adapter_trace[0].reason), "no profile for PPSA99900");

    snprintf(ad->adapter_trace[1].adapter, sizeof(ad->adapter_trace[1].adapter), "ue_cvar");
    snprintf(ad->adapter_trace[1].status, sizeof(ad->adapter_trace[1].status), "companion");
    ad->adapter_trace[1].confidence_pct = 95u;
    snprintf(ad->adapter_trace[1].reason, sizeof(ad->adapter_trace[1].reason), "found \"r.ScreenPercentage\" \\ TSR");

    for (i = 2u; i < OPTI_AUTO_DIAG_MAX_ADAPTERS; ++i) {
        snprintf(ad->adapter_trace[i].adapter, sizeof(ad->adapter_trace[i].adapter), "dcb_probe_%u", (unsigned)i);
        snprintf(ad->adapter_trace[i].status, sizeof(ad->adapter_trace[i].status), "analyzing");
        ad->adapter_trace[i].confidence_pct = 75u;
        snprintf(ad->adapter_trace[i].reason, sizeof(ad->adapter_trace[i].reason), "watching submits");
    }

    ad->dcb_submits_seen    = 42u;
    ad->dcb_dispatches_seen = 1280u;
    ad->dcb_clusters_found  = 2u;
    snprintf(ad->matched_roles_summary, sizeof(ad->matched_roles_summary),
             "Color(1920x1080 R11G11B10F),Depth(1920x1080 D32F),Output(3840x2160 R11G11B10F)");
    snprintf(ad->missing_roles_summary, sizeof(ad->missing_roles_summary), "mv");

    ad->missing_cand_count = OPTI_AUTO_DIAG_MAX_MISSING_CAND;
    for (i = 0u; i < OPTI_AUTO_DIAG_MAX_MISSING_CAND; ++i) {
        snprintf(ad->top_missing_candidates[i].role, sizeof(ad->top_missing_candidates[i].role), "mv");
        ad->top_missing_candidates[i].width       = 1920u;
        ad->top_missing_candidates[i].height      = 1080u;
        ad->top_missing_candidates[i].format      = 31u; /* OPTI_GFX10_FMT_16_16_UNORM */
        ad->top_missing_candidates[i].swizzle     = 12u;
        ad->top_missing_candidates[i].base_va     = UINT64_C(0x200010000) + (uint64_t)i * 0x1000u;
        ad->top_missing_candidates[i].uses        = 4u + i;
        ad->top_missing_candidates[i].dispatch_gx = 240u;
        ad->top_missing_candidates[i].dispatch_gy = 135u;
    }

    ad->dmem_total_mib         = 12288u;
    ad->dmem_free_mib          = 220u;
    ad->dmem_largest_block_mib = 180u;
    ad->diet_applied           = 0u;
    ad->compile_heap_mib       = 40u;
    ad->upscaler_mib           = 38u;
    ad->fg_mib                 = 64u;
    ad->scanout_bufs           = 2u;
    ad->of_fg_active           = 1u;
    snprintf(ad->degradation_reason, sizeof(ad->degradation_reason), "tight_dmem: capped to 2-buf x2 OF-FG");

    opti_ipc_write_auto_diag(shm, ad);

    /* Fill entire log ring to stress-test full report sizing (zero truncation) */
    for (i = 0u; i < OPTI_LOG_RING_LINES; ++i) {
        char log_line[OPTI_LOG_LINE_LEN];
        snprintf(log_line, sizeof(log_line),
                 "[INFO] [autodetect] line %03u UE5.4 Phantom Blade Zero diagnostic probe entry", (unsigned)i);
        opti_ipc_log_push(shm, log_line);
    }

    /* 1. GET /api/status exposes detected_engine, detected_upscaler, and of_fg_active */
    memset(&req, 0, sizeof(req));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/status");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/status with auto_diag 200");
    ASSERT_TRUE(json_basic_validate(res.body, res.body_len), "GET /api/status JSON syntax valid");
    ASSERT_TRUE(strstr(res.body, "\"detected_engine\":\"UE5.4\"") != NULL, "status exposes detected_engine");
    ASSERT_TRUE(strstr(res.body, "\"detected_upscaler\":\"UE5 TSR\"") != NULL, "status exposes detected_upscaler");
    ASSERT_TRUE(strstr(res.body, "\"of_fg_active\":true") != NULL, "status exposes of_fg_active");
    opti_http_response_free(&res);

    /* 2. GET /api/report serializes full worst-case auto_diag + logs cleanly with escaping */
    snprintf(req.path, sizeof(req.path), "/api/report");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/report full auto_diag 200");
    ASSERT_TRUE(res.body_len > 12000u, "GET /api/report contains full untruncated worst-case payload");
    ASSERT_TRUE(json_basic_validate(res.body, res.body_len), "GET /api/report JSON syntax valid");
    ASSERT_TRUE(strstr(res.body, "\"auto_diag\":{\"identity\":{") != NULL, "report has auto_diag.identity");
    ASSERT_TRUE(strstr(res.body, "\"title_id\":\"PPSA99900\"") != NULL, "identity has title_id");
    ASSERT_TRUE(strstr(res.body, "\"param_json_name\":\"Phantom Blade \\\"Zero\\\" \\\\ Demo\"") != NULL,
                "identity properly JSON-escapes quotes and backslashes");
    ASSERT_TRUE(strstr(res.body, "\"param_json_version\":\"01.002.000\"") != NULL, "identity has param_json_version");
    ASSERT_TRUE(strstr(res.body, "\"param_json_path\":\"/mnt/sandbox/PPSA99900_000/app0/sce_sys/param.json\"") != NULL,
                "identity has param_json_path");
    ASSERT_TRUE(strstr(res.body, "\"detected_engine\":\"UE5.4\"") != NULL, "identity has detected_engine");
    ASSERT_TRUE(strstr(res.body, "\"detected_upscaler\":\"UE5 TSR\"") != NULL, "identity has detected_upscaler");
    ASSERT_TRUE(strstr(res.body, "\"engine_signals\":\"++UE5+Release-5.4,r.TSR.,r.Nanite.,r.Lumen.\"") != NULL,
                "identity has engine_signals");
    ASSERT_TRUE(strstr(res.body, "\"loaded_gfx_prxs\":\"libSceAgcDriver.sprx,libSceVideoOut.sprx\"") != NULL,
                "identity has loaded_gfx_prxs");
    ASSERT_TRUE(strstr(res.body, "\"dynsec_hooks\":[") != NULL, "report has dynsec_hooks");
    ASSERT_TRUE(strstr(res.body, "\"name\":\"sceVideoOutRegisterBuffers2\",\"nid\":\"rKBUtgRrtbk\",\"status\":\"found_lazy\",\"got_va\":\"0x10a3eaa28\"") != NULL,
                "dynsec_hooks serializes hook 0 found_lazy + hex VA");
    ASSERT_TRUE(strstr(res.body, "\"status\":\"found_bound\"") != NULL &&
                    strstr(res.body, "\"status\":\"found_external\"") != NULL &&
                    strstr(res.body, "\"status\":\"missing\"") != NULL,
                "dynsec_hooks serializes all status names");
    ASSERT_TRUE(strstr(res.body, "\"name\":\"hook_13\"") != NULL, "dynsec_hooks includes 14th hook");
    ASSERT_TRUE(strstr(res.body, "\"unmatched_gfx_nids\":[") != NULL &&
                    strstr(res.body, "\"nid\":\"UNM_47_XYZ\"") != NULL,
                "unmatched_gfx_nids includes all 48 entries");
    ASSERT_TRUE(strstr(res.body, "\"adapter_trace\":[") != NULL &&
                    strstr(res.body, "\"adapter\":\"ue_cvar\",\"status\":\"companion\",\"confidence_pct\":95,\"reason\":\"found \\\"r.ScreenPercentage\\\" \\\\ TSR\"") != NULL,
                "adapter_trace serializes and escapes reason cleanly");
    ASSERT_TRUE(strstr(res.body, "\"dcb_probe\":{\"submits_seen\":42,\"dispatches_seen\":1280,\"clusters_found\":2") != NULL,
                "dcb_probe serializes counters");
    ASSERT_TRUE(strstr(res.body, "\"missing_roles\":\"mv\"") != NULL &&
                    strstr(res.body, "\"top_missing_candidates\":[") != NULL &&
                    strstr(res.body, "\"role\":\"mv\",\"width\":1920,\"height\":1080,\"format\":31,\"swizzle\":12,\"base_addr\":\"0x200010000\",\"uses\":4,\"gx\":240,\"gy\":135") != NULL &&
                    strstr(res.body, "\"base_addr\":\"0x20001b000\"") != NULL,
                "dcb_probe serializes all 12 missing-role candidates with exact schema");
    ASSERT_TRUE(strstr(res.body, "\"dmem_budget\":{\"total_mib\":12288,\"free_mib\":220,\"largest_block_mib\":180,\"diet_applied\":false,\"compile_heap_mib\":40,\"upscaler_mib\":38,\"fg_mib\":64,\"scanout_bufs\":2,\"of_fg_active\":true,\"degradation_reason\":\"tight_dmem: capped to 2-buf x2 OF-FG\"}") != NULL,
                "dmem_budget serializes all fields cleanly");
    ASSERT_TRUE(strstr(res.body, "line 127 UE5.4 Phantom Blade Zero") != NULL,
                "report preserves full 128-line log ring after auto_diag");
    opti_http_response_free(&res);

    /* 3. Out-of-bounds array counts in IPC struct are clamped safely without OOB reads */
    ad->hook_count          = 999u;
    ad->unmatched_count     = 999u;
    ad->adapter_trace_count = 999u;
    ad->missing_cand_count  = 999u;
    opti_ipc_write_auto_diag(shm, ad);

    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/report with out-of-range counts clamped cleanly 200");
    ASSERT_TRUE(json_basic_validate(res.body, res.body_len), "clamped report JSON syntax valid");
    opti_http_response_free(&res);

    opti_webui_destroy_headless(srv);
    free(ad);
    free(shm);
}

typedef struct MockListenerState {
    uint64_t now_ms;
    int      next_fd;
    int      open_calls;
    uint16_t last_open_port;
    int      open_fail_errno;
    int      close_calls;
    int      last_closed_fd;
    int      poll_rc;
    short    poll_listen_revents;
    int      poll_err;
    int      accept_fd;
    int      accept_err;
    int      nonblock_fail_fd;
    int      nonblock_fail_errno;
    int      so_error;
    int      log_calls;
    int      saw_reopen_log;
    int      saw_lost_log;
    int      saw_eaddrinuse_log;
} MockListenerState;

static int mock_open_listener(void *user, const char *bind_addr, uint16_t port, int *err_out) {
    MockListenerState *st = (MockListenerState *)user;
    (void)bind_addr;
    ++st->open_calls;
    st->last_open_port = port;
    if (st->open_fail_errno != 0) {
        if (err_out) *err_out = st->open_fail_errno;
        return -1;
    }
    if (err_out) *err_out = 0;
    return st->next_fd++;
}

static int mock_close_fd(void *user, int fd) {
    MockListenerState *st = (MockListenerState *)user;
    ++st->close_calls;
    st->last_closed_fd = fd;
    return 0;
}

static int mock_poll_fds(void   *user,
                         int    *fds,
                         short  *events,
                         short  *revents,
                         size_t  nfds,
                         int     timeout_ms,
                         int    *err_out) {
    MockListenerState *st = (MockListenerState *)user;
    size_t             i;
    (void)fds;
    (void)events;
    for (i = 0u; i < nfds; ++i) {
        revents[i] = 0;
    }
    if (st->poll_rc < 0) {
        if (err_out) *err_out = st->poll_err;
        return -1;
    }
    if (err_out) *err_out = 0;
    if (st->poll_rc == 0) {
        st->now_ms += (uint64_t)(timeout_ms > 0 ? timeout_ms : 10);
        return 0;
    }
    if (nfds > 0u) {
        revents[0] = st->poll_listen_revents;
    }
    return st->poll_rc;
}

static int mock_accept_client(void   *user,
                              int     listen_fd,
                              int    *peer_loopback_out,
                              char   *peer_out,
                              size_t  peer_cap,
                              int    *err_out) {
    MockListenerState *st = (MockListenerState *)user;
    (void)listen_fd;
    if (st->accept_fd < 0) {
        if (err_out) *err_out = st->accept_err;
        return -1;
    }
    if (err_out) *err_out = 0;
    if (peer_loopback_out) *peer_loopback_out = 1;
    if (peer_out && peer_cap > 0u) {
        snprintf(peer_out, peer_cap, "127.0.0.1");
    }
    return st->accept_fd;
}

static int mock_set_nonblock(void *user, int fd, int *err_out) {
    MockListenerState *st = (MockListenerState *)user;
    if (st->nonblock_fail_fd >= 0 && fd == st->nonblock_fail_fd) {
        if (err_out) *err_out = st->nonblock_fail_errno ? st->nonblock_fail_errno : EACCES;
        return -1;
    }
    if (err_out) *err_out = 0;
    return 0;
}

static int mock_get_so_error(void *user, int fd, int *so_err_out) {
    MockListenerState *st = (MockListenerState *)user;
    (void)fd;
    if (so_err_out) *so_err_out = st->so_error;
    return 0;
}

static int mock_fd_valid(void *user, int fd) {
    (void)user;
    return fd >= 0 ? 1 : 0;
}

static uint64_t mock_now_ms(void *user) {
    MockListenerState *st = (MockListenerState *)user;
    return st->now_ms;
}

static void mock_sleep_ms(void *user, int ms) {
    MockListenerState *st = (MockListenerState *)user;
    if (ms > 0) {
        st->now_ms += (uint64_t)ms;
    }
}

static void mock_on_log_line(void *user, uint8_t level, const char *msg) {
    MockListenerState *st = (MockListenerState *)user;
    (void)level;
    ++st->log_calls;
    if (msg && strstr(msg, "Reopened HTTP listener") != NULL) {
        st->saw_reopen_log = 1;
    }
    if (msg && strstr(msg, "lost") != NULL) {
        st->saw_lost_log = 1;
    }
    if (msg && strstr(msg, "EADDRINUSE") != NULL) {
        st->saw_eaddrinuse_log = 1;
    }
}

static void test_listener_recovery_and_nonblock_guards(void) {
    OptiSharedState  *shm = (OptiSharedState *)calloc(1u, sizeof(OptiSharedState));
    OptiWebUiOptions  opts;
    OptiWebUiIoOps    io;
    MockListenerState st;
    OptiWebUiServer  *srv;
    int               tick;

    ASSERT_TRUE(shm != NULL, "alloc shm for listener recovery test");
    opti_ipc_init(shm);

    memset(&st, 0, sizeof(st));
    st.now_ms           = 1000u;
    st.next_fd          = 200;
    st.nonblock_fail_fd = -1;

    memset(&opts, 0, sizeof(opts));
    opts.shm                   = shm;
    opts.bind_addr             = "0.0.0.0";
    opts.port                  = 8787u;
    opts.callbacks.on_log_line = mock_on_log_line;
    opts.callbacks.user_data   = &st;

    memset(&io, 0, sizeof(io));
    io.open_listener = mock_open_listener;
    io.close_fd      = mock_close_fd;
    io.poll_fds      = mock_poll_fds;
    io.accept_client = mock_accept_client;
    io.set_nonblock  = mock_set_nonblock;
    io.get_so_error  = mock_get_so_error;
    io.fd_valid      = mock_fd_valid;
    io.now_ms        = mock_now_ms;
    io.sleep_ms      = mock_sleep_ms;
    io.user          = &st;

    srv = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "create headless server for listener test");
    opti_webui_server_set_io_ops(srv, &io);
    opti_webui_server_set_listen_fd_for_test(srv, 100);

    /* A. 5x POLLERR followed by ENETDOWN across 100 iterations keeps retrying same port while running==1 */
    st.poll_rc             = 1;
    st.poll_listen_revents = OPTI_POLL_ERR;
    st.so_error            = 0;
    st.open_fail_errno     = ENETDOWN;
    for (tick = 0; tick < 5; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "POLLERR tick stays running");
    }
    ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "5x POLLERR drops dead listener");
    ASSERT_EQ_INT(st.saw_lost_log, 1, "disk log callback records listener loss");

    for (tick = 0; tick < 100; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "ENETDOWN backoff tick stays running");
        ASSERT_EQ_INT(opti_webui_server_is_running(srv), 1, "server remains running during ENETDOWN retries");
    }
    ASSERT_TRUE(st.open_calls >= 5, "listener keeps retrying during 100 ENETDOWN iterations");
    ASSERT_EQ_INT((int)st.last_open_port, 8787, "reopen preserves exact same port 8787");
    ASSERT_EQ_INT(opti_webui_server_last_error(srv), ENETDOWN, "last_error tracks ENETDOWN");

    /* Network comes back -> recovers cleanly on exact same port */
    st.open_fail_errno = 0;
    for (tick = 0; tick < 30 && opti_webui_server_get_listen_fd_for_test(srv) < 0; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "recovery tick");
    }
    ASSERT_TRUE(opti_webui_server_get_listen_fd_for_test(srv) >= 200, "listener reopened after LAN returns");
    ASSERT_EQ_INT((int)opti_webui_server_get_port(srv), 8787, "recovered port still 8787");
    ASSERT_EQ_INT(opti_webui_server_last_error(srv), 0, "last_error cleared on reopen");
    ASSERT_EQ_INT(st.saw_reopen_log, 1, "disk log callback records successful reopen");

    /* B. LAN disconnect + Rest Mode pause/wake + game close to idle */
    {
        OptiRuntimeTelemetry tel;
        int                  opens_before_rest;
        memset(&tel, 0, sizeof(tel));
        tel.lifecycle_state = OPTI_STATE_ACTIVE;
        tel.rest_mode_state = OPTI_POWER_RUNNING;
        snprintf(tel.active_title_id, sizeof(tel.active_title_id), "PPSA38500");
        opti_ipc_write_telemetry(shm, &tel);

        st.poll_rc             = 1;
        st.poll_listen_revents = OPTI_POLL_NVAL;
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "POLLNVAL drops listener immediately");
        ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "listen_fd=-1 after POLLNVAL");

        tel.lifecycle_state = OPTI_STATE_PAUSED_REST;
        tel.rest_mode_state = OPTI_POWER_SUSPENDED;
        opti_ipc_write_telemetry(shm, &tel);
        opens_before_rest = st.open_calls;
        for (tick = 0; tick < 10; ++tick) {
            ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "rest paused tick stays alive");
        }
        ASSERT_EQ_INT(st.open_calls, opens_before_rest, "no listener bind while in Rest Mode");

        /* Wake + game closes to idle -> immediate reopen on same port */
        tel.lifecycle_state    = OPTI_STATE_IDLE;
        tel.rest_mode_state    = OPTI_POWER_RUNNING;
        tel.active_title_id[0] = '\0';
        opti_ipc_write_telemetry(shm, &tel);
        st.poll_rc = 0;
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "wake+idle tick reopens listener");
        ASSERT_TRUE(opti_webui_server_get_listen_fd_for_test(srv) >= 200, "reopened immediately after rest wake");
        ASSERT_EQ_INT((int)st.last_open_port, 8787, "wake reopen keeps exact port 8787");
    }

    /* C. accept() errors: counter NOT reset before accept succeeds; transient 5x and fatal immediate */
    st.poll_rc             = 1;
    st.poll_listen_revents = OPTI_POLL_IN;
    st.accept_fd           = -1;
    st.accept_err          = ECONNABORTED;
    for (tick = 0; tick < 5; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "transient accept error tick");
    }
    ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "5x accept ECONNABORTED drops listener");

    st.poll_rc = 0;
    ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "reopen after accept errors");
    ASSERT_TRUE(opti_webui_server_get_listen_fd_for_test(srv) >= 200, "reopened after accept errors");

    st.poll_rc             = 1;
    st.poll_listen_revents = OPTI_POLL_IN;
    st.accept_fd           = -1;
    st.accept_err          = ENETDOWN;
    ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "fatal accept ENETDOWN tick");
    ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "fatal accept ENETDOWN drops immediately");

    /* D. set_nonblock failure on listener closes fd and stays closed; on client drops client cleanly */
    st.nonblock_fail_fd    = st.next_fd;
    st.nonblock_fail_errno = EACCES;
    {
        int closes_before = st.close_calls;
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "listener set_nonblock failure tick");
        ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "listener rejected when nonblock fails");
        ASSERT_TRUE(st.close_calls > closes_before, "listener fd closed on nonblock failure");
        ASSERT_EQ_INT(opti_webui_server_last_error(srv), EACCES, "listener nonblock errno captured");
    }
    st.nonblock_fail_fd = -1;
    st.poll_rc          = 0;
    for (tick = 0; tick < 10 && opti_webui_server_get_listen_fd_for_test(srv) < 0; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "reopen after nonblock failure");
    }
    ASSERT_TRUE(opti_webui_server_get_listen_fd_for_test(srv) >= 200, "listener reopened once nonblock succeeds");

    st.poll_rc             = 1;
    st.poll_listen_revents = OPTI_POLL_IN;
    st.accept_fd           = 555;
    st.nonblock_fail_fd    = 555;
    st.nonblock_fail_errno = EIO;
    {
        int closes_before = st.close_calls;
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "client set_nonblock failure tick");
        ASSERT_TRUE(st.close_calls > closes_before && st.last_closed_fd == 555,
                    "client fd closed immediately when O_NONBLOCK fails");
        ASSERT_TRUE(opti_webui_server_get_listen_fd_for_test(srv) >= 200, "listener stays healthy");
    }
    st.nonblock_fail_fd = -1;

    /* E. Repeated non-EINTR poll() error drops and repairs listener */
    st.poll_rc  = -1;
    st.poll_err = EIO;
    for (tick = 0; tick < 5; ++tick) {
        ASSERT_EQ_INT(opti_webui_server_poll_once(srv), 1, "non-EINTR poll error tick");
    }
    ASSERT_EQ_INT(opti_webui_server_get_listen_fd_for_test(srv), -1, "5x poll EIO drops listener for reopen");

    /* F. EADDRINUSE during reopen stops cleanly after 5 retries without hijacking port */
    st.open_fail_errno = EADDRINUSE;
    {
        int opens_before = st.open_calls;
        int stopped      = 0;
        for (tick = 0; tick < 120; ++tick) {
            if (opti_webui_server_poll_once(srv) == 0) {
                stopped = 1;
                break;
            }
        }
        ASSERT_EQ_INT(stopped, 1, "EADDRINUSE stops server cleanly after bounded retries");
        ASSERT_EQ_INT(st.open_calls - opens_before, 5, "exactly 5 EADDRINUSE attempts before stopping");
        ASSERT_EQ_INT(opti_webui_server_last_error(srv), EADDRINUSE, "last_error is EADDRINUSE");
        ASSERT_EQ_INT(st.saw_eaddrinuse_log, 1, "disk log callback records EADDRINUSE stop");
    }

    opti_webui_destroy_headless(srv);
    free(shm);
}

static void test_status_probe_seqlock_and_config_conflict(void) {
    OptiSharedState     *shm = (OptiSharedState *)calloc(1u, sizeof(OptiSharedState));
    OptiWebUiOptions     opts;
    OptiWebUiServer     *srv;
    OptiHttpRequest      req;
    OptiHttpResponse     res;
    OptiRuntimeTelemetry tel;
    OptiConfig           cfg;
    char                 buf[2048];

    ASSERT_TRUE(shm != NULL, "alloc shm for seqlock/conflict test");
    opti_ipc_init(shm);

    memset(&tel, 0, sizeof(tel));
    tel.lifecycle_state = OPTI_STATE_ACTIVE;
    tel.target_pid      = 42;
    snprintf(tel.active_title_id, sizeof(tel.active_title_id), "PPSA11386");
    snprintf(tel.active_game_name, sizeof(tel.active_game_name), "007 First Light");
    opti_ipc_write_telemetry(shm, &tel);

    opti_config_init_defaults(&cfg);
    cfg.upscaler = OPTI_UPSCALER_FSR31;
    opti_ipc_write_config(shm, &cfg);
    ASSERT_EQ_INT(opti_ipc_read_config(shm, &cfg), 0, "read initial config generation");

    memset(&opts, 0, sizeof(opts));
    opts.shm  = shm;
    opts.port = 8787u;
    srv       = opti_webui_create_headless(&opts);
    ASSERT_TRUE(srv != NULL, "create headless server for seqlock/conflict test");

    /* 1. Odd telemetry_seq -> GET /api/status, GET /api/report, GET /api/probe/result fail closed 503 */
    shm->telemetry_seq += 1u;
    memset(&req, 0, sizeof(req));
    memset(&res, 0, sizeof(res));
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/status");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 503, "GET /api/status returns 503 on odd telemetry_seq");
    opti_http_response_free(&res);

    ASSERT_EQ_INT(opti_json_serialize_status(shm, 8787u, buf, sizeof(buf)), -1,
                  "opti_json_serialize_status returns -1 on odd telemetry_seq");

    snprintf(req.path, sizeof(req.path), "/api/report");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 503, "GET /api/report returns 503 on odd telemetry_seq");
    opti_http_response_free(&res);

    snprintf(req.path, sizeof(req.path), "/api/probe/result");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 503, "GET /api/probe/result returns 503 on odd telemetry_seq");
    opti_http_response_free(&res);
    shm->telemetry_seq += 1u;

    /* 2. Odd probe_seq -> POST /api/probe returns 503 immediately without hanging or resetting probe_seq */
    shm->probe_seq = 1u;
    snprintf(req.method, sizeof(req.method), "POST");
    snprintf(req.path, sizeof(req.path), "/api/probe");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 503, "POST /api/probe returns 503 on odd probe_seq (no hang)");
    ASSERT_EQ_INT((int)shm->probe_seq, 1, "POST /api/probe does NOT reset active odd probe_seq");
    opti_http_response_free(&res);

    shm->probe.summary[0] = 42;
    /* Dead-owner recovery advances odd 1 -> 2 (never resets to 0), unblocking subsequent POST /api/probe */
    ASSERT_EQ_INT(opti_seqlock_recover_dead_owner(&shm->probe_seq, &shm->probe, sizeof(shm->probe)), 1, "recover odd probe_seq");
    ASSERT_EQ_INT(shm->probe.summary[0], 0, "discard interrupted payload");
    ASSERT_EQ_INT((int)shm->probe_seq, 2, "dead-owner recovery advances probe_seq monotonically 1->2");
    ASSERT_EQ_INT(opti_seqlock_recover_dead_owner(&shm->probe_seq, &shm->probe, sizeof(shm->probe)), 0, "recovery is no-op on even seq");

    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 202, "POST /api/probe succeeds 202 once probe_seq is even");
    opti_http_response_free(&res);

    ASSERT_EQ_INT((int)shm->probe_seq, 2, "HTTP never publishes a probe result");
    {
        OptiConfig stale, newer;
        uint32_t version;
        ASSERT_EQ_INT(opti_ipc_read_config_snapshot(shm, &stale, &version), 0, "read settings");
        newer = stale;
        newer.http_port = 8888u;
        opti_ipc_write_config(shm, &newer);
        ASSERT_EQ_INT(opti_ipc_commit_config(shm, &stale, version), -1, "reject stale commit");
        ASSERT_EQ_INT(shm->config.http_port, 8888, "keep next game's settings");
        ASSERT_EQ_INT(opti_ipc_read_config(shm, &cfg), 0, "read current generation");
    }

    /* 3. GET /api/status exposes config_generation matching GET /api/config */
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/api/status");
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET /api/status 200 when seqs even");
    {
        char expected_gen[64];
        snprintf(expected_gen, sizeof(expected_gen), "\"config_generation\":%u", (unsigned int)cfg.generation);
        ASSERT_TRUE(strstr(res.body, expected_gen) != NULL, "status includes config_generation");
    }
    opti_http_response_free(&res);

    /* 4. POST /api/config optimistic title_id & generation conflict guards (409) */
    {
        char body_ok[160];
        char body_stale_gen[160];
        char body_wrong_title[160];

        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/api/config");

        /* Wrong title (Game A form posted while Game B active) -> 409 */
        snprintf(body_wrong_title, sizeof(body_wrong_title),
                 "{\"upscaler\":\"off\",\"expected_title_id\":\"PPSA26344\",\"expected_generation\":%u}",
                 (unsigned int)cfg.generation);
        req.body     = body_wrong_title;
        req.body_len = strlen(body_wrong_title);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 409, "POST /api/config returns 409 when active title changed");
        opti_http_response_free(&res);

        /* Stale generation -> 409 */
        snprintf(body_stale_gen, sizeof(body_stale_gen),
                 "{\"upscaler\":\"off\",\"expected_title_id\":\"PPSA11386\",\"expected_generation\":%u}",
                 (unsigned int)(cfg.generation + 99u));
        req.body     = body_stale_gen;
        req.body_len = strlen(body_stale_gen);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 409, "POST /api/config returns 409 when config generation is stale");
        opti_http_response_free(&res);

        /* Matching title & generation -> 200 and updates config */
        snprintf(body_ok, sizeof(body_ok),
                 "{\"upscaler\":\"fsr4_full\",\"expected_title_id\":\"PPSA11386\",\"expected_generation\":%u}",
                 (unsigned int)cfg.generation);
        req.body     = body_ok;
        req.body_len = strlen(body_ok);
        opti_webui_handle_request(srv, &req, &res);
        ASSERT_EQ_INT(res.status, 200, "POST /api/config succeeds 200 when title and generation match");
        opti_http_response_free(&res);
        ASSERT_EQ_INT(opti_ipc_read_config(shm, &cfg), 0, "read updated config");
        ASSERT_EQ_INT((int)cfg.upscaler, (int)OPTI_UPSCALER_FSR4_FULL, "matching apply wrote new upscaler");
    }

    /* Verify default embedded index.html selects INFO log level so unpopulated DOM cannot persist ERROR (0) */
    snprintf(req.method, sizeof(req.method), "GET");
    snprintf(req.path, sizeof(req.path), "/");
    req.body     = NULL;
    req.body_len = 0u;
    opti_webui_handle_request(srv, &req, &res);
    ASSERT_EQ_INT(res.status, 200, "GET / returns 200");
    ASSERT_TRUE(strstr(res.body, "<option value=\"info\" selected>INFO</option>") != NULL,
                "default embedded index.html marks INFO log level selected");
    opti_http_response_free(&res);

    opti_webui_destroy_headless(srv);
    free(shm);
}

int main(void) {
    test_http_parser();
    test_config_validation_and_clamping();
    test_profile_sanitization();
    test_headless_routes_and_security();
    test_builtin_callback_stem_enrichment();
    test_backend_pack_validators();
    test_backend_pack_manager_headless_and_security();
    test_auto_diag_report_and_status();
    test_listener_recovery_and_nonblock_guards();
    test_status_probe_seqlock_and_config_conflict();
    test_live_tcp_fallback_and_handoff();
    test_live_tcp_backend_streaming_upload();

    if (g_tests_failed != 0) {
        fprintf(stderr, "FAILED: %d / %d assertions failed.\n", g_tests_failed, g_tests_run);
        return 1;
    }
    printf("PASS: all %d Web UI assertions succeeded.\n", g_tests_run);
    return 0;
}
