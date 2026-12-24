/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room x86-64 instruction-length decoder and RIP-relative relocating
 * detour trampoline builder/installer.
 *
 * Safety invariants:
 * - Strictly fail-closed: unknown, truncated, or un-relocatable instructions
 *   return an error without modifying target memory.
 * - Preserves W^X on allocated trampoline stubs (RW during emit -> RX before use).
 * - Preserves original page protections on target code pages (masked to CPU bits).
 * - Guarantees byte-verified patching and exact original-byte restoration on
 *   uninstall so OFF / OOM / Rest-Mode passthrough always calls the real function.
 */

#if !defined(_POSIX_C_SOURCE) && !defined(__PROSPERO__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "adapter_internal.h"

#ifndef MAP_ANONYMOUS
#if defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#elif defined(__linux__)
#define MAP_ANONYMOUS 0x20
#else
#define MAP_ANONYMOUS 0x1000
#endif
#endif

#ifdef __PROSPERO__
extern int sceKernelQueryMemoryProtection(void     *addr,
                                          void    **start,
                                          void    **end,
                                          uint32_t *prot) __attribute__((weak));
#define OPTI_TRAMP_PAGE_SIZE 0x4000ull
#else
#define OPTI_TRAMP_PAGE_SIZE 0x1000ull
#endif

#define OPTI_X86_MAX_INSN_LEN 15u
#define OPTI_TRAMP_STUB_LEAD  16u

/* =========================================================================
 * Overflow-Safe Signed 32-bit Relative Displacement Helper
 * ========================================================================= */
static int opti_rel32_delta(uint64_t from_next_ip, uint64_t to_addr, int32_t *out) {
    if (!out) {
        return -1;
    }
    if (to_addr >= from_next_ip) {
        uint64_t d = to_addr - from_next_ip;
        if (d > (uint64_t)INT32_MAX) {
            return -1;
        }
        *out = (int32_t)d;
        return 0;
    } else {
        uint64_t d = from_next_ip - to_addr;
        if (d > (uint64_t)INT32_MAX + 1ull) {
            return -1;
        }
        *out = (d == (uint64_t)INT32_MAX + 1ull) ? INT32_MIN : -(int32_t)d;
        return 0;
    }
}

static uint64_t opti_add_signed_disp(uint64_t base_ip, int64_t disp) {
    if (disp >= 0) {
        return base_ip + (uint64_t)disp;
    }
    return base_ip - (uint64_t)(-(disp + 1)) - 1ull;
}

/* =========================================================================
 * x86-64 ModRM / SIB Decoder
 * ========================================================================= */
static int opti_x86_decode_modrm(const uint8_t *code,
                                 size_t         max_len,
                                 size_t         pos,
                                 int            has_67,
                                 size_t        *next_pos_out,
                                 uint8_t       *modrm_out,
                                 int           *is_rip_rel_out,
                                 int           *disp_off_out) {
    uint8_t modrm;
    uint8_t mod;
    uint8_t rm;
    size_t  disp_len = 0u;

    if (pos >= max_len) {
        return -1;
    }
    modrm = code[pos++];
    mod   = (uint8_t)((modrm >> 6) & 3u);
    rm    = (uint8_t)(modrm & 7u);

    if (mod != 3u) {
        if (rm == 4u) {
            /* SIB byte present */
            uint8_t sib;
            uint8_t base;
            if (pos >= max_len) {
                return -1;
            }
            sib  = code[pos++];
            base = (uint8_t)(sib & 7u);
            if (mod == 0u && base == 5u) {
                disp_len = 4u;
            } else if (mod == 1u) {
                disp_len = 1u;
            } else if (mod == 2u) {
                disp_len = 4u;
            }
        } else if (mod == 0u && rm == 5u) {
            /* RIP-relative 32-bit displacement in 64-bit mode */
            if (has_67) {
                /* 32-bit EIP-relative addressing override: fail-closed */
                return -1;
            }
            disp_len = 4u;
            if (is_rip_rel_out) {
                *is_rip_rel_out = 1;
            }
            if (disp_off_out) {
                *disp_off_out = (int)pos;
            }
        } else if (mod == 1u) {
            disp_len = 1u;
        } else if (mod == 2u) {
            disp_len = 4u;
        }
    }

    if (pos + disp_len > max_len || pos + disp_len > OPTI_X86_MAX_INSN_LEN) {
        return -1;
    }
    pos += disp_len;
    if (modrm_out) {
        *modrm_out = modrm;
    }
    *next_pos_out = pos;
    return 0;
}

/* =========================================================================
 * x86-64 Instruction-Length Decoder (64-bit Mode, Legacy + REX + VEX)
 *
 * Returns instruction length in [1..15], or -1 on invalid/truncated/unknown.
 * *is_rip_rel_out values:
 *   0 = position-independent
 *   1 = ModRM [rip + disp32]
 *   2 = CALL/JMP rel32 (E8 / E9)
 *   3 = Jcc rel32 (0F 80..8F)
 *   4 = short rel8 branch (70..7F, EB, E0..E3)
 * ========================================================================= */
int opti_x86_decode_insn_len(const uint8_t *code,
                             size_t         max_len,
                             int           *is_rip_rel_out,
                             int           *disp_off_out) {
    size_t  pos       = 0u;
    int     has_66    = 0;
    int     has_67    = 0;
    int     has_f2f3  = 0;
    int     has_rex   = 0;
    int     rex_w     = 0;
    int     has_modrm = 0;
    size_t  imm_len   = 0u;
    size_t  immz;
    uint8_t op;

    if (is_rip_rel_out) {
        *is_rip_rel_out = 0;
    }
    if (disp_off_out) {
        *disp_off_out = -1;
    }
    if (!code || max_len == 0u) {
        return -1;
    }
    if (max_len > OPTI_X86_MAX_INSN_LEN) {
        max_len = OPTI_X86_MAX_INSN_LEN;
    }

    /* 1. Legacy prefixes */
    while (pos < max_len) {
        uint8_t b = code[pos];
        if (b == 0xF0u || b == 0x2Eu || b == 0x36u || b == 0x3Eu ||
            b == 0x26u || b == 0x64u || b == 0x65u) {
            ++pos;
        } else if (b == 0xF2u || b == 0xF3u) {
            has_f2f3 = 1;
            ++pos;
        } else if (b == 0x66u) {
            has_66 = 1;
            ++pos;
        } else if (b == 0x67u) {
            has_67 = 1;
            ++pos;
        } else {
            break;
        }
    }
    if (pos >= max_len) {
        return -1;
    }

    /* 2. Optional REX prefix (0x40..0x4F) */
    if ((code[pos] & 0xF0u) == 0x40u) {
        has_rex = 1;
        rex_w   = (code[pos] & 0x08u) != 0u;
        ++pos;
        if (pos >= max_len) {
            return -1;
        }
    }

    immz = (has_66 && !rex_w) ? 2u : 4u;
    op   = code[pos++];

    /* 3. VEX 2-byte (C5) / VEX 3-byte (C4) prefixes (AVX/AVX2 on PS5 Zen 2) */
    if (op == 0xC5u || op == 0xC4u) {
        uint8_t map = 1u;
        uint8_t vop;
        if (has_rex || has_66 || has_f2f3) {
            return -1; /* Illegal prefix combination with VEX in 64-bit mode */
        }
        if (op == 0xC5u) {
            if (pos + 2u > max_len) {
                return -1;
            }
            ++pos; /* VEX byte 1 */
            vop = code[pos++];
        } else {
            uint8_t b1;
            if (pos + 3u > max_len) {
                return -1;
            }
            b1  = code[pos++];
            map = (uint8_t)(b1 & 0x1Fu);
            ++pos; /* VEX byte 2 */
            vop = code[pos++];
        }

        if (map == 1u) {
            /* VEX.0F */
            if (vop == 0x77u) {
                /* vzeroupper / vzeroall: no ModRM, no imm */
                has_modrm = 0;
                imm_len   = 0u;
            } else {
                has_modrm = 1;
                if ((vop >= 0x70u && vop <= 0x73u) || vop == 0xC2u ||
                    (vop >= 0xC4u && vop <= 0xC6u)) {
                    imm_len = 1u;
                }
            }
        } else if (map == 2u) {
            /* VEX.0F38 */
            has_modrm = 1;
            imm_len   = 0u;
        } else if (map == 3u) {
            /* VEX.0F3A */
            has_modrm = 1;
            imm_len   = 1u;
        } else {
            return -1;
        }

        if (has_modrm) {
            if (opti_x86_decode_modrm(code, max_len, pos, has_67, &pos, NULL,
                                      is_rip_rel_out, disp_off_out) != 0) {
                return -1;
            }
        }
        if (pos + imm_len > max_len || pos + imm_len > OPTI_X86_MAX_INSN_LEN) {
            return -1;
        }
        return (int)(pos + imm_len);
    }

    /* 4. Two-byte escape (0x0F ...) */
    if (op == 0x0Fu) {
        uint8_t op2;
        if (pos >= max_len) {
            return -1;
        }
        op2 = code[pos++];

        if (op2 == 0x38u) {
            if (pos >= max_len) {
                return -1;
            }
            ++pos; /* op3 */
            has_modrm = 1;
            imm_len   = 0u;
        } else if (op2 == 0x3Au) {
            if (pos >= max_len) {
                return -1;
            }
            ++pos; /* op3 */
            has_modrm = 1;
            imm_len   = 1u;
        } else if (op2 >= 0x80u && op2 <= 0x8Fu) {
            /* Jcc rel32 (reject 0x66 prefix: non-portable in 64-bit mode) */
            if (has_66) {
                return -1;
            }
            if (is_rip_rel_out) {
                *is_rip_rel_out = 3;
            }
            if (disp_off_out) {
                *disp_off_out = (int)pos;
            }
            imm_len = 4u;
        } else if (op2 == 0x05u || op2 == 0x07u || op2 == 0x08u || op2 == 0x09u ||
                   op2 == 0x0Bu || (op2 >= 0x30u && op2 <= 0x33u) || op2 == 0x77u ||
                   (op2 >= 0xA0u && op2 <= 0xA2u) || (op2 >= 0xA8u && op2 <= 0xAAu) ||
                   (op2 >= 0xC8u && op2 <= 0xCFu)) {
            has_modrm = 0;
            imm_len   = 0u;
        } else if ((op2 >= 0x70u && op2 <= 0x73u) || op2 == 0xA4u || op2 == 0xACu ||
                   op2 == 0xBAu || op2 == 0xC2u || (op2 >= 0xC4u && op2 <= 0xC6u)) {
            has_modrm = 1;
            imm_len   = 1u;
        } else if ((op2 <= 0x03u) || (op2 >= 0x10u && op2 <= 0x23u) ||
                   (op2 >= 0x28u && op2 <= 0x2Fu) || (op2 >= 0x40u && op2 <= 0x6Fu) ||
                   (op2 >= 0x74u && op2 <= 0x76u) || op2 == 0x7Eu || op2 == 0x7Fu ||
                   (op2 >= 0x90u && op2 <= 0x9Fu) || op2 == 0xA3u || op2 == 0xA5u ||
                   op2 == 0xABu || op2 == 0xADu || op2 == 0xAEu || op2 == 0xAFu ||
                   (op2 >= 0xB0u && op2 <= 0xB7u) || (op2 >= 0xBBu && op2 <= 0xBFu) ||
                   op2 == 0xC0u || op2 == 0xC1u || op2 == 0xC3u || op2 == 0xC7u ||
                   (op2 >= 0xD0u && op2 <= 0xFEu)) {
            has_modrm = 1;
            imm_len   = 0u;
        } else {
            return -1;
        }

        if (has_modrm) {
            if (opti_x86_decode_modrm(code, max_len, pos, has_67, &pos, NULL,
                                      is_rip_rel_out, disp_off_out) != 0) {
                return -1;
            }
        }
        if (pos + imm_len > max_len || pos + imm_len > OPTI_X86_MAX_INSN_LEN) {
            return -1;
        }
        return (int)(pos + imm_len);
    }

    /* 5. One-byte opcodes (64-bit mode) */
    switch (op) {
        /* Invalid in 64-bit mode */
        case 0x06u: case 0x07u: case 0x0Eu: case 0x16u: case 0x17u: case 0x1Eu: case 0x1Fu:
        case 0x27u: case 0x2Fu: case 0x37u: case 0x3Fu: case 0x60u: case 0x61u: case 0x62u:
        case 0x82u: case 0x9Au: case 0xCEu: case 0xD4u: case 0xD5u: case 0xD6u: case 0xEAu:
            return -1;

        /* Zero-operand / register-encoded 1-byte ops */
        case 0x50u: case 0x51u: case 0x52u: case 0x53u: case 0x54u: case 0x55u: case 0x56u: case 0x57u:
        case 0x58u: case 0x59u: case 0x5Au: case 0x5Bu: case 0x5Cu: case 0x5Du: case 0x5Eu: case 0x5Fu:
        case 0x6Cu: case 0x6Du: case 0x6Eu: case 0x6Fu:
        case 0x90u: case 0x91u: case 0x92u: case 0x93u: case 0x94u: case 0x95u: case 0x96u: case 0x97u:
        case 0x98u: case 0x99u: case 0x9Bu: case 0x9Cu: case 0x9Du: case 0x9Eu: case 0x9Fu:
        case 0xA4u: case 0xA5u: case 0xA6u: case 0xA7u:
        case 0xAAu: case 0xABu: case 0xACu: case 0xADu: case 0xAEu: case 0xAFu:
        case 0xC3u: case 0xC9u: case 0xCBu: case 0xCCu: case 0xCFu: case 0xD7u:
        case 0xECu: case 0xEDu: case 0xEEu: case 0xEFu:
        case 0xF1u: case 0xF4u: case 0xF5u:
        case 0xF8u: case 0xF9u: case 0xFAu: case 0xFBu: case 0xFCu: case 0xFDu:
            break;

        /* ModRM, no immediate */
        case 0x00u: case 0x01u: case 0x02u: case 0x03u:
        case 0x08u: case 0x09u: case 0x0Au: case 0x0Bu:
        case 0x10u: case 0x11u: case 0x12u: case 0x13u:
        case 0x18u: case 0x19u: case 0x1Au: case 0x1Bu:
        case 0x20u: case 0x21u: case 0x22u: case 0x23u:
        case 0x28u: case 0x29u: case 0x2Au: case 0x2Bu:
        case 0x30u: case 0x31u: case 0x32u: case 0x33u:
        case 0x38u: case 0x39u: case 0x3Au: case 0x3Bu:
        case 0x63u:
        case 0x84u: case 0x85u: case 0x86u: case 0x87u:
        case 0x88u: case 0x89u: case 0x8Au: case 0x8Bu:
        case 0x8Cu: case 0x8Du: case 0x8Eu: case 0x8Fu:
        case 0xD0u: case 0xD1u: case 0xD2u: case 0xD3u:
        case 0xD8u: case 0xD9u: case 0xDAu: case 0xDBu:
        case 0xDCu: case 0xDDu: case 0xDEu: case 0xDFu:
        case 0xFEu: case 0xFFu:
            has_modrm = 1;
            break;

        /* Immediate 8-bit, no ModRM */
        case 0x04u: case 0x0Cu: case 0x14u: case 0x1Cu:
        case 0x24u: case 0x2Cu: case 0x34u: case 0x3Cu:
        case 0x6Au: case 0xA8u: case 0xCDu:
        case 0xB0u: case 0xB1u: case 0xB2u: case 0xB3u:
        case 0xB4u: case 0xB5u: case 0xB6u: case 0xB7u:
        case 0xE4u: case 0xE5u: case 0xE6u: case 0xE7u:
            imm_len = 1u;
            break;

        /* Immediate 16-bit / 32-bit (immz), no ModRM */
        case 0x05u: case 0x0Du: case 0x15u: case 0x1Du:
        case 0x25u: case 0x2Du: case 0x35u: case 0x3Du:
        case 0x68u: case 0xA9u:
            imm_len = immz;
            break;

        /* mov r16/32/64, imm16/32/64 */
        case 0xB8u: case 0xB9u: case 0xBAu: case 0xBBu:
        case 0xBCu: case 0xBDu: case 0xBEu: case 0xBFu:
            imm_len = rex_w ? 8u : (has_66 ? 2u : 4u);
            break;

        /* moffs (64-bit or 32-bit with 0x67) */
        case 0xA0u: case 0xA1u: case 0xA2u: case 0xA3u:
            imm_len = has_67 ? 4u : 8u;
            break;

        /* ModRM + imm8 */
        case 0x6Bu: case 0x80u: case 0x83u: case 0xC0u: case 0xC1u: case 0xC6u:
            has_modrm = 1;
            imm_len   = 1u;
            break;

        /* ModRM + immz */
        case 0x69u: case 0x81u: case 0xC7u:
            has_modrm = 1;
            imm_len   = immz;
            break;

        /* ret/retf imm16 & enter imm16, imm8 */
        case 0xC2u: case 0xCAu:
            imm_len = 2u;
            break;
        case 0xC8u:
            imm_len = 3u;
            break;

        /* Short relative branches (rel8) */
        case 0x70u: case 0x71u: case 0x72u: case 0x73u:
        case 0x74u: case 0x75u: case 0x76u: case 0x77u:
        case 0x78u: case 0x79u: case 0x7Au: case 0x7Bu:
        case 0x7Cu: case 0x7Du: case 0x7Eu: case 0x7Fu:
        case 0xE0u: case 0xE1u: case 0xE2u: case 0xE3u:
        case 0xEBu:
            if (is_rip_rel_out) {
                *is_rip_rel_out = 4;
            }
            if (disp_off_out) {
                *disp_off_out = (int)pos;
            }
            imm_len = 1u;
            break;

        /* CALL rel32 / JMP rel32 */
        case 0xE8u: case 0xE9u:
            if (has_66) {
                return -1;
            }
            if (is_rip_rel_out) {
                *is_rip_rel_out = 2;
            }
            if (disp_off_out) {
                *disp_off_out = (int)pos;
            }
            imm_len = 4u;
            break;

        /* Group 3: TEST (reg=0/1) has an immediate; NOT/NEG/MUL/IMUL/DIV/IDIV do not */
        case 0xF6u:
        case 0xF7u: {
            uint8_t modrm = 0u;
            if (opti_x86_decode_modrm(code, max_len, pos, has_67, &pos, &modrm,
                                      is_rip_rel_out, disp_off_out) != 0) {
                return -1;
            }
            if (((modrm >> 3) & 7u) <= 1u) {
                imm_len = (op == 0xF6u) ? 1u : immz;
            }
            if (pos + imm_len > max_len || pos + imm_len > OPTI_X86_MAX_INSN_LEN) {
                return -1;
            }
            return (int)(pos + imm_len);
        }

        default:
            return -1;
    }

    if (has_modrm) {
        if (opti_x86_decode_modrm(code, max_len, pos, has_67, &pos, NULL,
                                  is_rip_rel_out, disp_off_out) != 0) {
            return -1;
        }
    }
    if (pos + imm_len > max_len || pos + imm_len > OPTI_X86_MAX_INSN_LEN) {
        return -1;
    }
    return (int)(pos + imm_len);
}

/* =========================================================================
 * Stub Emission Helpers (Zero Register Clobber)
 * ========================================================================= */
static int opti_emit_abs64_jmp(uint8_t *buf, size_t cap, size_t *pos, uint64_t dst) {
    /* FF 25 00 00 00 00 <u64 dst> (jmp qword ptr [rip + 0]) */
    static const uint8_t k_jmp_rip0[6] = {0xFFu, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u};
    if (*pos + 14u > cap) {
        return -1;
    }
    memcpy(buf + *pos, k_jmp_rip0, 6u);
    memcpy(buf + *pos + 6u, &dst, 8u);
    *pos += 14u;
    return 0;
}

static int opti_emit_abs64_call(uint8_t *buf, size_t cap, size_t *pos, uint64_t dst) {
    /* FF 15 02 00 00 00 EB 08 <u64 dst> (call [rip+2]; jmp short +8; dq dst) */
    static const uint8_t k_call_hdr[8] = {
        0xFFu, 0x15u, 0x02u, 0x00u, 0x00u, 0x00u, 0xEBu, 0x08u
    };
    if (*pos + 16u > cap) {
        return -1;
    }
    memcpy(buf + *pos, k_call_hdr, 8u);
    memcpy(buf + *pos + 8u, &dst, 8u);
    *pos += 16u;
    return 0;
}

static int opti_emit_rel_or_abs_jmp(uint8_t *buf, size_t cap, size_t *pos,
                                    uint64_t stub_base, uint64_t dst) {
    int32_t rel = 0;
    if (opti_rel32_delta(stub_base + (uint64_t)(*pos) + 5ull, dst, &rel) == 0) {
        if (*pos + 5u > cap) {
            return -1;
        }
        buf[*pos] = 0xE9u;
        memcpy(buf + *pos + 1u, &rel, 4u);
        *pos += 5u;
        return 0;
    }
    return opti_emit_abs64_jmp(buf, cap, pos, dst);
}

static int opti_is_early_term_insn(const uint8_t *insn, size_t ilen) {
    size_t  p = 0u;
    uint8_t op;
    if (!insn || ilen == 0u) {
        return 0;
    }
    /* Skip legacy prefixes (LOCK, REP, segment overrides, 66, 67) */
    while (p < ilen) {
        uint8_t b = insn[p];
        if (b == 0xF0u || b == 0xF2u || b == 0xF3u ||
            b == 0x2Eu || b == 0x36u || b == 0x3Eu || b == 0x26u ||
            b == 0x64u || b == 0x65u || b == 0x66u || b == 0x67u) {
            ++p;
        } else {
            break;
        }
    }
    /* Skip optional REX prefix (0x40..0x4F) */
    if (p < ilen && (insn[p] & 0xF0u) == 0x40u) {
        ++p;
    }
    if (p >= ilen) {
        return 0;
    }
    op = insn[p];
    /* Return, INT3 padding, or unconditional rel-JMP thunk: never steal past into next function */
    if (op == 0xC3u || op == 0xC2u || op == 0xCBu || op == 0xCAu ||
        op == 0xCCu || op == 0xEBu || op == 0xE9u) {
        return 1;
    }
    /* UD2 (0F 0B) */
    if (op == 0x0Fu && (p + 1u) < ilen && insn[p + 1u] == 0x0Bu) {
        return 1;
    }
    /* Indirect unconditional JMP: FF /4 (jmp r/m64, e.g. PLT/GOT FF 25 disp32) or FF /5 (far jmp) */
    if (op == 0xFFu && (p + 1u) < ilen) {
        uint8_t reg = (uint8_t)((insn[p + 1u] >> 3) & 7u);
        if (reg == 4u || reg == 5u) {
            return 1;
        }
    }
    return 0;
}

/* =========================================================================
 * Relocated Trampoline Builder (Pure / Host-Testable on Any CPU Architecture)
 * ========================================================================= */
int opti_trampoline_build(uint64_t            target_addr,
                          const uint8_t      *target_bytes,
                          size_t              max_bytes,
                          uint64_t            detour_addr,
                          uint64_t            stub_addr,
                          uint8_t            *stub_out,
                          size_t              stub_cap,
                          OptiTrampolineInfo *info_out) {
    int32_t  detour_rel32 = 0;
    uint32_t min_patch_len;
    uint32_t flags = 0u;
    size_t   off   = 0u;
    size_t   spos  = 0u;
    uint32_t reloc_count = 0u;
    uint64_t branch_targets[OPTI_TRAMPOLINE_MAX_STOLEN];
    size_t   branch_count = 0u;
    size_t   bi;

    if (!target_bytes || !stub_out || !info_out || target_addr == 0u ||
        detour_addr == 0u || stub_addr == 0u || max_bytes < 5u || stub_cap < 32u) {
        return -1;
    }
    opti_trampoline_init(info_out);

    if (opti_rel32_delta(target_addr + 5ull, detour_addr, &detour_rel32) == 0) {
        min_patch_len = 5u;
        flags |= (uint32_t)OPTI_TRAMP_FLAG_REL32_JMP;
    } else {
        min_patch_len = 14u;
        flags |= (uint32_t)OPTI_TRAMP_FLAG_ABS64_JMP;
    }

    if (max_bytes < min_patch_len) {
        return -1;
    }

    /* Decode whole instructions until we cover >= min_patch_len bytes */
    while (off < min_patch_len) {
        const uint8_t *insn     = target_bytes + off;
        int            is_rip   = 0;
        int            disp_off = -1;
        int            ilen_i   = opti_x86_decode_insn_len(insn, max_bytes - off, &is_rip, &disp_off);
        size_t         ilen;
        uint64_t       orig_ip;
        uint64_t       stub_ip;

        if (ilen_i <= 0) {
            return -1;
        }
        ilen = (size_t)ilen_i;
        if (off + ilen > OPTI_TRAMPOLINE_MAX_STOLEN) {
            return -1;
        }

        /* Never steal past an early return, INT3/UD2 padding, or unconditional JMP thunk */
        if (opti_is_early_term_insn(insn, ilen) && (off + ilen) < min_patch_len) {
            return -1;
        }

        orig_ip = target_addr + (uint64_t)off;
        stub_ip = stub_addr + (uint64_t)spos;

        if (is_rip == 0) {
            if (spos + ilen > stub_cap) {
                return -1;
            }
            memcpy(stub_out + spos, insn, ilen);
            spos += ilen;
        } else if (is_rip == 1) {
            /* ModRM [rip + disp32] */
            int32_t  old_disp = 0;
            int32_t  new_disp = 0;
            uint64_t abs_dst;
            if (disp_off < 0 || (size_t)disp_off + 4u > ilen || spos + ilen > stub_cap) {
                return -1;
            }
            memcpy(&old_disp, insn + disp_off, 4u);
            abs_dst = opti_add_signed_disp(orig_ip + (uint64_t)ilen, (int64_t)old_disp);
            if (opti_rel32_delta(stub_ip + (uint64_t)ilen, abs_dst, &new_disp) != 0) {
                /* Stub is > +-2 GiB from referenced data: fail-closed safely */
                return -1;
            }
            memcpy(stub_out + spos, insn, ilen);
            memcpy(stub_out + spos + (size_t)disp_off, &new_disp, 4u);
            spos += ilen;
            ++reloc_count;
            flags |= (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC;
        } else if (is_rip == 2) {
            /* E8 CALL rel32 or E9 JMP rel32 */
            int32_t  old_disp = 0;
            int32_t  new_disp = 0;
            uint64_t abs_dst;
            uint8_t  op;
            if (disp_off < 1 || (size_t)disp_off + 4u != ilen) {
                return -1;
            }
            op = insn[disp_off - 1];
            memcpy(&old_disp, insn + disp_off, 4u);
            abs_dst = opti_add_signed_disp(orig_ip + (uint64_t)ilen, (int64_t)old_disp);
            if (branch_count < OPTI_TRAMPOLINE_MAX_STOLEN) {
                branch_targets[branch_count++] = abs_dst;
            }
            if (opti_rel32_delta(stub_ip + (uint64_t)ilen, abs_dst, &new_disp) == 0) {
                if (spos + ilen > stub_cap) {
                    return -1;
                }
                memcpy(stub_out + spos, insn, ilen);
                memcpy(stub_out + spos + (size_t)disp_off, &new_disp, 4u);
                spos += ilen;
            } else if (op == 0xE9u) {
                if (opti_emit_abs64_jmp(stub_out, stub_cap, &spos, abs_dst) != 0) {
                    return -1;
                }
            } else if (op == 0xE8u) {
                if (opti_emit_abs64_call(stub_out, stub_cap, &spos, abs_dst) != 0) {
                    return -1;
                }
            } else {
                return -1;
            }
            ++reloc_count;
            flags |= (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC;
        } else if (is_rip == 3) {
            /* 0F 80..8F Jcc rel32 */
            int32_t  old_disp = 0;
            int32_t  new_disp = 0;
            uint64_t abs_dst;
            uint8_t  cc;
            if (disp_off < 2 || (size_t)disp_off + 4u != ilen) {
                return -1;
            }
            cc = (uint8_t)(insn[disp_off - 1] & 0x0Fu);
            memcpy(&old_disp, insn + disp_off, 4u);
            abs_dst = opti_add_signed_disp(orig_ip + (uint64_t)ilen, (int64_t)old_disp);
            if (branch_count < OPTI_TRAMPOLINE_MAX_STOLEN) {
                branch_targets[branch_count++] = abs_dst;
            }
            if (opti_rel32_delta(stub_ip + (uint64_t)ilen, abs_dst, &new_disp) == 0) {
                if (spos + ilen > stub_cap) {
                    return -1;
                }
                memcpy(stub_out + spos, insn, ilen);
                memcpy(stub_out + spos + (size_t)disp_off, &new_disp, 4u);
                spos += ilen;
            } else {
                /* Inverted short Jcc over 14-byte abs64 jmp */
                if (spos + 16u > stub_cap) {
                    return -1;
                }
                stub_out[spos++] = (uint8_t)(0x70u | (cc ^ 1u));
                stub_out[spos++] = 14u;
                if (opti_emit_abs64_jmp(stub_out, stub_cap, &spos, abs_dst) != 0) {
                    return -1;
                }
            }
            ++reloc_count;
            flags |= (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC;
        } else if (is_rip == 4) {
            /* Short rel8 branch: EB (JMP) or 70..7F (Jcc) */
            int8_t   old_rel8;
            uint64_t abs_dst;
            uint8_t  op;
            if (disp_off < 1 || (size_t)disp_off + 1u != ilen) {
                return -1;
            }
            op       = insn[disp_off - 1];
            old_rel8 = (int8_t)insn[disp_off];
            abs_dst  = opti_add_signed_disp(orig_ip + (uint64_t)ilen, (int64_t)old_rel8);
            if (branch_count < OPTI_TRAMPOLINE_MAX_STOLEN) {
                branch_targets[branch_count++] = abs_dst;
            }
            if (op == 0xEBu) {
                if (opti_emit_rel_or_abs_jmp(stub_out, stub_cap, &spos, stub_addr, abs_dst) != 0) {
                    return -1;
                }
            } else if (op >= 0x70u && op <= 0x7Fu) {
                uint8_t cc       = (uint8_t)(op & 0x0Fu);
                int32_t new_disp = 0;
                if (opti_rel32_delta(stub_ip + 6ull, abs_dst, &new_disp) == 0) {
                    if (spos + 6u > stub_cap) {
                        return -1;
                    }
                    stub_out[spos++] = 0x0Fu;
                    stub_out[spos++] = (uint8_t)(0x80u | cc);
                    memcpy(stub_out + spos, &new_disp, 4u);
                    spos += 4u;
                } else {
                    if (spos + 16u > stub_cap) {
                        return -1;
                    }
                    stub_out[spos++] = (uint8_t)(0x70u | (cc ^ 1u));
                    stub_out[spos++] = 14u;
                    if (opti_emit_abs64_jmp(stub_out, stub_cap, &spos, abs_dst) != 0) {
                        return -1;
                    }
                }
            } else {
                /* LOOP/JRCXZ rel8: fail-closed */
                return -1;
            }
            ++reloc_count;
            flags |= (uint32_t)OPTI_TRAMP_FLAG_RIP_RELOC;
        } else {
            return -1;
        }

        off += ilen;
    }

    /* Fail-closed if any stolen branch targets an address inside [target_addr, target_addr + stolen_len) */
    for (bi = 0u; bi < branch_count; ++bi) {
        if (branch_targets[bi] >= target_addr && branch_targets[bi] < target_addr + (uint64_t)off) {
            return -1;
        }
    }

    /* Emit return jump back to target_addr + stolen_len */
    if (opti_emit_rel_or_abs_jmp(stub_out, stub_cap, &spos,
                                 stub_addr, target_addr + (uint64_t)off) != 0) {
        return -1;
    }

    /* Build detour patch bytes (padded to stolen_len with 0x90 NOPs) */
    memcpy(info_out->orig_bytes, target_bytes, off);
    memset(info_out->patch_bytes, 0x90, off);
    if ((flags & (uint32_t)OPTI_TRAMP_FLAG_REL32_JMP) != 0u) {
        info_out->patch_bytes[0] = 0xE9u;
        memcpy(info_out->patch_bytes + 1u, &detour_rel32, 4u);
    } else {
        size_t ppos = 0u;
        if (opti_emit_abs64_jmp(info_out->patch_bytes, off, &ppos, detour_addr) != 0) {
            return -1;
        }
    }

    info_out->target_addr     = target_addr;
    info_out->detour_addr     = detour_addr;
    info_out->stub_addr       = stub_addr;
    info_out->resume_addr     = target_addr + (uint64_t)off;
    info_out->stolen_len      = (uint32_t)off;
    info_out->stub_len        = (uint32_t)spos;
    info_out->flags           = flags;
    info_out->relocated_insns = reloc_count;
    return 0;
}

/* =========================================================================
 * Live Executable Code Patching & RX Stub Allocation
 * ========================================================================= */
static void *opti_alloc_trampoline_page(uint64_t near_addr, size_t alloc_size) {
    void    *p         = MAP_FAILED;
    uint64_t align_sz  = (alloc_size > 0u) ? (uint64_t)alloc_size : OPTI_TRAMP_PAGE_SIZE;

    /* Try near target_addr first (within +-1 GiB) so RIP-relative relocations stay in rel32 range */
    if (near_addr > 0x00200000ull) {
        static const int64_t k_offsets[] = {
            0x00100000ll, -0x00100000ll,
            0x01000000ll, -0x01000000ll,
            0x08000000ll, -0x08000000ll
        };
        size_t i;
        for (i = 0u; i < sizeof(k_offsets) / sizeof(k_offsets[0]); ++i) {
            uint64_t raw_hint;
            uint64_t hint;
            void    *cand;
            if (k_offsets[i] < 0 && near_addr <= (uint64_t)(-k_offsets[i]) + 0x00100000ull) {
                continue;
            }
            raw_hint = opti_add_signed_disp(near_addr, k_offsets[i]);
            hint     = raw_hint - (raw_hint % align_sz);
            if (hint <= 0x00100000ull) {
                continue;
            }
            cand = mmap((void *)(uintptr_t)hint, alloc_size,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (cand != MAP_FAILED) {
                int32_t tmp_rel = 0;
                if (opti_rel32_delta(near_addr, (uint64_t)(uintptr_t)cand, &tmp_rel) == 0) {
                    return cand;
                }
                if (p == MAP_FAILED) {
                    p = cand;
                } else {
                    (void)munmap(cand, alloc_size);
                }
            }
        }
    }

    if (p == MAP_FAILED) {
        p = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    return (p == MAP_FAILED) ? NULL : p;
}

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
static int opti_linux_query_prot(uint64_t addr, int *prot_out) {
    FILE *f = fopen("/proc/self/maps", "r");
    char  line[256];
    if (!f) {
        return -1;
    }
    while (fgets(line, (int)sizeof(line), f)) {
        unsigned long long lo = 0ull, hi = 0ull;
        char               perms[8] = {0};
        if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) == 3 &&
            addr >= (uint64_t)lo && addr < (uint64_t)hi) {
            int p = 0;
            if (perms[0] == 'r') { p |= PROT_READ; }
            if (perms[1] == 'w') { p |= PROT_WRITE; }
            if (perms[2] == 'x') { p |= PROT_EXEC; }
            fclose(f);
            *prot_out = p;
            return 0;
        }
    }
    fclose(f);
    return -1;
}
#endif

static int opti_patch_code_bytes(uint64_t       addr,
                                 const uint8_t *expected,
                                 const uint8_t *patch,
                                 size_t         len) {
    uint8_t cur[OPTI_TRAMPOLINE_MAX_STOLEN];
    uint8_t rb[OPTI_TRAMPOLINE_MAX_STOLEN];

    if (!expected || !patch || len == 0u || len > OPTI_TRAMPOLINE_MAX_STOLEN) {
        return -1;
    }
    if (opti_mem_read_safe(addr, cur, len) != 0) {
        return -1;
    }
    if (memcmp(cur, expected, len) != 0) {
        return -2; /* Strict byte verification failed */
    }

#ifdef __PROSPERO__
    {
        uint64_t page_mask = OPTI_TRAMP_PAGE_SIZE - 1ull;
        uint64_t page      = addr & ~page_mask;
        size_t   span      = (size_t)(((addr + (uint64_t)len + page_mask) & ~page_mask) - page);
        void    *ms        = NULL;
        void    *me        = NULL;
        uint32_t orig_prot = 0u;
        int      cpu_prot  = 0;
        if (!sceKernelQueryMemoryProtection ||
            sceKernelQueryMemoryProtection((void *)(uintptr_t)addr, &ms, &me, &orig_prot) != 0 ||
            (uint64_t)(uintptr_t)ms > addr ||
            addr + (uint64_t)len > (uint64_t)(uintptr_t)me) {
            return -1;
        }
        cpu_prot = (int)(orig_prot & 7u);
        if (mprotect((void *)(uintptr_t)page, span, cpu_prot | PROT_READ | PROT_WRITE) != 0) {
            return -1;
        }
        memcpy((void *)(uintptr_t)addr, patch, len);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        __builtin___clear_cache((char *)(uintptr_t)addr, (char *)(uintptr_t)(addr + len));
        (void)mprotect((void *)(uintptr_t)page, span, cpu_prot);
    }
#elif defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    {
        long     psz_l     = sysconf(_SC_PAGESIZE);
        uint64_t page_size = (psz_l > 0) ? (uint64_t)psz_l : OPTI_TRAMP_PAGE_SIZE;
        uint64_t page_mask = page_size - 1ull;
        uint64_t page      = addr & ~page_mask;
        size_t   span      = (size_t)(((addr + (uint64_t)len + page_mask) & ~page_mask) - page);
        int      orig_prot = PROT_READ | PROT_WRITE;
        int      need_lift = 0;
        if (opti_linux_query_prot(addr, &orig_prot) == 0 &&
            (orig_prot & PROT_WRITE) == 0) {
            need_lift = 1;
            if (mprotect((void *)(uintptr_t)page, span, orig_prot | PROT_READ | PROT_WRITE) != 0) {
                return -1;
            }
        }
        memcpy((void *)(uintptr_t)addr, patch, len);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if ((orig_prot & PROT_EXEC) != 0) {
            __builtin___clear_cache((char *)(uintptr_t)addr, (char *)(uintptr_t)(addr + len));
        }
        if (need_lift) {
            (void)mprotect((void *)(uintptr_t)page, span, orig_prot);
        }
    }
#else
    /* Non-Linux or non-x86-64 host: dry-run verification on RW synthetic buffers */
    memcpy((void *)(uintptr_t)addr, patch, len);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif

    if (opti_mem_read_safe(addr, rb, len) != 0 || memcmp(rb, patch, len) != 0) {
        return -1;
    }
    return 0;
}

int opti_trampoline_install(uint64_t            target_addr,
                            uint64_t            detour_addr,
                            OptiTrampolineInfo *info_out) {
    uint8_t            target_copy[OPTI_TRAMPOLINE_MAX_STOLEN];
    size_t             avail_bytes;
    size_t             alloc_size = (size_t)OPTI_TRAMP_PAGE_SIZE;
    void              *stub_mem   = NULL;
    uint8_t           *stub_entry = NULL;
    OptiTrampolineInfo built;

    if (!info_out || target_addr == 0u || detour_addr == 0u) {
        return -1;
    }
    opti_trampoline_init(info_out);

    /* XOM-safe check: refuse cleanly if target prologue cannot be read */
    avail_bytes = opti_mem_readable_span(target_addr, sizeof(target_copy));
    if (avail_bytes < 5u || opti_mem_read_safe(target_addr, target_copy, avail_bytes) != 0) {
        return -1;
    }

#ifndef __PROSPERO__
    {
        long psz_l = sysconf(_SC_PAGESIZE);
        if (psz_l > 0 && (size_t)psz_l > alloc_size) {
            alloc_size = (size_t)psz_l;
        }
    }
#endif

    stub_mem = opti_alloc_trampoline_page(target_addr, alloc_size);
    if (!stub_mem) {
        return -1;
    }
    memset(stub_mem, 0xCC, alloc_size); /* INT3 padding in lead-in & unused stub tail */

    /*
     * Place executable stub 16 bytes inside the RX page (16-byte aligned) so
     * [stub_addr - 8] is guaranteed readable inside the same page (required by
     * Clang -fsanitize=function indirect-call prologue magic checks on x86-64).
     */
    stub_entry = (uint8_t *)stub_mem + OPTI_TRAMP_STUB_LEAD;

    if (opti_trampoline_build(target_addr, target_copy, avail_bytes,
                              detour_addr, (uint64_t)(uintptr_t)stub_entry,
                              stub_entry, OPTI_TRAMPOLINE_STUB_SIZE,
                              &built) != 0) {
        (void)munmap(stub_mem, alloc_size);
        return -1;
    }

    built.stub_alloc_size = (uint32_t)alloc_size;

#if defined(__PROSPERO__) || defined(__x86_64__) || defined(_M_X64)
    /* Enforce W^X: transition stub from RW -> RX before publishing jump */
    if (mprotect(stub_mem, alloc_size, PROT_READ | PROT_EXEC) != 0) {
        (void)munmap(stub_mem, alloc_size);
        return -1;
    }
    __builtin___clear_cache((char *)stub_entry, (char *)stub_entry + built.stub_len);
#else
    built.flags |= (uint32_t)OPTI_TRAMP_FLAG_HOST_DRYRUN;
#endif

    /*
     * Publish metadata & stub_addr with release semantics BEFORE patching
     * target_addr so any concurrent render thread hitting the detour sees a
     * valid RX stub_addr immediately (never a NULL orig pointer).
     */
    *info_out = built;
    __atomic_store_n(&info_out->stub_addr, built.stub_addr, __ATOMIC_RELEASE);

    if (opti_patch_code_bytes(target_addr, built.orig_bytes, built.patch_bytes, built.stolen_len) != 0) {
        opti_trampoline_init(info_out);
        (void)munmap(stub_mem, alloc_size);
        return -1;
    }

    __atomic_store_n(&info_out->flags,
                     built.flags | (uint32_t)OPTI_TRAMP_FLAG_INSTALLED,
                     __ATOMIC_RELEASE);
    return 0;
}

int opti_trampoline_restore_target(OptiTrampolineInfo *info) {
    int      rc = 0;
    uint32_t cur_flags;
    if (!info) {
        return 0;
    }
    cur_flags = __atomic_load_n(&info->flags, __ATOMIC_ACQUIRE);
    if ((cur_flags & (uint32_t)OPTI_TRAMP_FLAG_INSTALLED) == 0u) {
        return 0;
    }
    if (info->target_addr != 0u && info->stolen_len > 0u &&
        info->stolen_len <= OPTI_TRAMPOLINE_MAX_STOLEN) {
        rc = opti_patch_code_bytes(info->target_addr,
                                   info->patch_bytes,
                                   info->orig_bytes,
                                   info->stolen_len);
    }
    if (rc != 0) {
        /* Target still jumps to detour/stub: keep stub mapped so threads never fault */
        return rc;
    }
    __atomic_store_n(&info->flags,
                     cur_flags & ~(uint32_t)OPTI_TRAMP_FLAG_INSTALLED,
                     __ATOMIC_RELEASE);
    return 0;
}

void opti_trampoline_release_stub(OptiTrampolineInfo *info) {
    uint64_t stub_addr;
    uint32_t alloc_sz;
    if (!info) {
        return;
    }
    stub_addr = __atomic_load_n(&info->stub_addr, __ATOMIC_ACQUIRE);
    alloc_sz  = info->stub_alloc_size;
    if (stub_addr != 0u && alloc_sz > 0u) {
        uint64_t page_base = stub_addr - (stub_addr % (uint64_t)alloc_sz);
        __atomic_store_n(&info->stub_addr, 0u, __ATOMIC_RELEASE);
        info->stub_alloc_size = 0u;
        (void)munmap((void *)(uintptr_t)page_base, (size_t)alloc_sz);
    }
}

int opti_trampoline_uninstall(OptiTrampolineInfo *info) {
    int rc = opti_trampoline_restore_target(info);
    if (rc != 0) {
        return rc;
    }
    opti_trampoline_release_stub(info);
    return 0;
}
