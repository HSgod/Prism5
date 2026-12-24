/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Small self-contained SHA-256 for local pack-file verification. No external
 * crypto library is linked into the in-process PS5 module.
 */
#ifndef OPTI_CORE_SHA256_H
#define OPTI_CORE_SHA256_H

#include <stddef.h>
#include <stdint.h>

#define OPTI_SHA256_BYTES 32u

typedef struct OptiSha256Ctx {
    uint32_t state[8];
    uint64_t bits;
    uint8_t  buf[64];
    size_t   used;
} OptiSha256Ctx;

void opti_sha256_init(OptiSha256Ctx *ctx);
void opti_sha256_update(OptiSha256Ctx *ctx, const void *data, size_t len);
void opti_sha256_final(OptiSha256Ctx *ctx, uint8_t out[OPTI_SHA256_BYTES]);
void opti_sha256(const void *data, size_t len, uint8_t out[OPTI_SHA256_BYTES]);

#endif /* OPTI_CORE_SHA256_H */
