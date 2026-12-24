/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-mvfg locks.inc start-time PID lock)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room GPL-3.0-or-later single-instance reload handoff via loopback HTTP
 * (/api/shutdown) and a start-time verified generation PID lock
 * (<data_dir>/prism5.pid). Zero external AGPL code copied.
 *
 * Storing "<pid> <start_time_us>" prevents stale PID files surviving a PS5
 * reboot from accidentally terminating an unrelated reused PID.
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "loader_internal.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#ifdef __PROSPERO__
#include <sys/sysctl.h>
#include <sys/user.h>
#endif

static void handoff_sleep_ms(unsigned int ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

int64_t opti_handoff_proc_start_us(int32_t pid) {
    if (pid <= 0) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        int     mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PID, (int)pid };
        uint8_t buf[8192];
        size_t  len = sizeof(buf);
        if (sysctl(mib, 4u, buf, &len, NULL, 0u) != 0 || len < sizeof(struct kinfo_proc)) {
            return -1;
        }
        {
            const struct kinfo_proc *kp = (const struct kinfo_proc *)buf;
            if (kp->ki_pid != (pid_t)pid) {
                return -1;
            }
            return (int64_t)kp->ki_start.tv_sec * INT64_C(1000000) +
                   (int64_t)kp->ki_start.tv_usec;
        }
    }
#else
    /* Portable host fallback: verify process liveness via kill(pid, 0) */
    if (kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
        return -1;
    }
    return 1;
#endif
}

int opti_handoff_request_prev_exit(uint16_t port, int timeout_ms) {
    int                fd;
    struct sockaddr_in sa;
    struct timeval     tv;
    static const char  k_req[] =
        "POST /api/shutdown HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    char               resp[256];
    ssize_t            n;

    if (port < 1024u) {
        return -1;
    }
    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    if (timeout_ms <= 0) {
        timeout_ms = 1500;
    }
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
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
    if (send(fd, k_req, sizeof(k_req) - 1u, 0) <= 0) {
        close(fd);
        return -1;
    }
    memset(resp, 0, sizeof(resp));
    n = recv(fd, resp, sizeof(resp) - 1u, 0);
    close(fd);
    return (n >= 13 && (!memcmp(resp, "HTTP/1.1 200 ", 13) || !memcmp(resp, "HTTP/1.0 200 ", 13))) ? 0 : -1;
}

static int read_lock_file(const char *path, int32_t *pid_out, int64_t *start_out) {
    FILE     *f = fopen(path, "r");
    long long p = 0;
    long long s = -1;
    int       n;
    if (!f) {
        return -1;
    }
    n = fscanf(f, "%lld %lld", &p, &s);
    fclose(f);
    if (n < 1 || p <= 0) {
        return -1;
    }
    *pid_out   = (int32_t)p;
    *start_out = (n >= 2) ? (int64_t)s : -1;
    return 0;
}

int opti_handoff_claim(OptiHandoffLock *lock, const char *data_dir, uint16_t http_port) {
    int32_t old_pid   = 0;
    int64_t old_start = -1;
    FILE   *f;

    if (!lock || !data_dir || !data_dir[0]) {
        return -1;
    }
    memset(lock, 0, sizeof(*lock));
    lock->self_pid      = (int32_t)getpid();
    lock->self_start_us = opti_handoff_proc_start_us(lock->self_pid);
    if (snprintf(lock->pid_path, sizeof(lock->pid_path), "%s/prism5.pid", data_dir) >=
        (int)sizeof(lock->pid_path)) {
        return -1;
    }

    (void)opti_core_mkdir_p(data_dir);

    /* Ask any previous instance on http_port (+ fallback ports 0..8) to hand off gracefully first */
    if (http_port >= 1024u) {
        uint16_t off;
        for (off = 0u; off <= 8u; ++off) {
            const uint32_t probe_port = (uint32_t)http_port + (uint32_t)off;
            if (probe_port > 65535u) {
                break;
            }
            if (opti_handoff_request_prev_exit((uint16_t)probe_port, (off == 0u) ? 1200 : 300) == 0) {
                handoff_sleep_ms(300u);
                break;
            }
        }
    }

    /* Check prior PID lock: only signal if start_time_us verifies same incarnation.
     * Wait up to 3000 ms (longer than lc_on_drain_and_teardown's 2200 ms worst-case drain)
     * before escalating to SIGTERM so the prior daemon tears down cleanly. */
    if (read_lock_file(lock->pid_path, &old_pid, &old_start) == 0 &&
        old_pid > 0 && old_pid != lock->self_pid) {
        const int64_t live_start = opti_handoff_proc_start_us(old_pid);
        if (live_start > 0 && old_start > 0 && live_start == old_start) {
            int i;
            for (i = 0; i < 30; ++i) {
                if (opti_handoff_proc_start_us(old_pid) != live_start) {
                    break;
                }
                handoff_sleep_ms(100u);
            }
            if (opti_handoff_proc_start_us(old_pid) == live_start) {
                (void)kill((pid_t)old_pid, SIGTERM);
                for (i = 0; i < 10; ++i) {
                    if (opti_handoff_proc_start_us(old_pid) != live_start) {
                        break;
                    }
                    handoff_sleep_ms(100u);
                }
            }
        }
    }

    f = fopen(lock->pid_path, "w");
    if (!f) {
        return -1;
    }
    int written = fprintf(f, "%d %lld\n", (int)lock->self_pid, (long long)lock->self_start_us);
    if (fclose(f) != 0 || written < 0) return -1;
    return 0;
}

int opti_handoff_was_superseded(const OptiHandoffLock *lock) {
    int32_t cur_pid   = 0;
    int64_t cur_start = -1;
    if (!lock || !lock->pid_path[0]) {
        return 0;
    }
    if (read_lock_file(lock->pid_path, &cur_pid, &cur_start) != 0) {
        return 0;
    }
    return (cur_pid != lock->self_pid) ? 1 : 0;
}

void opti_handoff_release(const OptiHandoffLock *lock) {
    if (!lock || !lock->pid_path[0]) {
        return;
    }
    if (!opti_handoff_was_superseded(lock)) {
        (void)remove(lock->pid_path);
    }
}
