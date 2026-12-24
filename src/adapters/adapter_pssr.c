/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Universal Sony PSSR (libScePssr.sprx / libScePsml_mfsr2.sprx) GOT Hook Adapter.
 * Zero per-game offsets required for any PSSR-linked PS5 Pro title.
 *
 * Sony ELF PT_DYNAMIC / DT_SCE_* import table decoding and libScePsml_mfsr2
 * NID hook layout (ZLL31lzzxr4 size query, lrJwpLjKXRc command write) informed
 * by open-source ps5-vicefx / ps5-mvfg (GPL-3.0).
 */

#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "adapter_internal.h"

extern void     opti_adapter_init_clock(void);
extern uint64_t opti_adapter_now_ns(void);

/* =========================================================================
 * ELF64 & Sony PS5 SCE Dynamic Section Constants
 * ========================================================================= */
#define OPTI_ELFMAG0 0x7Fu
#define OPTI_ELFMAG1 'E'
#define OPTI_ELFMAG2 'L'
#define OPTI_ELFMAG3 'F'

#define OPTI_PT_LOAD    1u
#define OPTI_PT_DYNAMIC 2u

#define OPTI_DT_NULL            0ull
#define OPTI_DT_PLTRELSZ        2ull
#define OPTI_DT_STRTAB          5ull
#define OPTI_DT_SYMTAB          6ull
#define OPTI_DT_RELA            7ull
#define OPTI_DT_RELASZ          8ull
#define OPTI_DT_STRSZ           10ull
#define OPTI_DT_JMPREL          23ull
#define OPTI_DT_SCE_JMPREL      0x61000029ull
#define OPTI_DT_SCE_PLTRELSZ    0x6100002dull
#define OPTI_DT_SCE_RELA        0x6100002full
#define OPTI_DT_SCE_RELASZ      0x61000031ull
#define OPTI_DT_SCE_STRTAB      0x61000035ull
#define OPTI_DT_SCE_STRSZ       0x61000037ull
#define OPTI_DT_SCE_SYMTAB      0x61000039ull
#define OPTI_DT_SCE_IMPORT_LIB0 0x61000047ull
#define OPTI_DT_SCE_IMPORT_LIB1 0x61000049ull
#define OPTI_DT_SCE_IMPORT_LIB2 0x6100004bull

/* Known Sony PSSR / libScePsml_mfsr2 NIDs (verified in ps5-vicefx/mvfg.inc) */
#define OPTI_PSSR_NID_SIZE_QUERY "ZLL31lzzxr4"
#define OPTI_PSSR_NID_CMD_WRITE  "lrJwpLjKXRc"

typedef struct OptiElf64Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
} OptiElf64Phdr;

typedef struct OptiElf64Dyn {
    uint64_t d_tag;
    uint64_t d_val;
} OptiElf64Dyn;

typedef struct OptiElf64Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
} OptiElf64Sym;

typedef struct OptiElf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
} OptiElf64Rela;

typedef struct OptiSceLibEntry {
    uint16_t id;
    char     name[64];
} OptiSceLibEntry;

static uint16_t opti_rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t opti_rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static int opti_sce_b64_decode(const char *s, size_t len, uint32_t *out) {
    static const char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
    uint32_t val = 0u;
    size_t   i;
    if (!s || len == 0u || len > 5u || !out) {
        return -1;
    }
    for (i = 0u; i < len; ++i) {
        const char *pos = strchr(k_b64, s[i]);
        if (!pos) {
            return -1;
        }
        val = (val * 64u) + (uint32_t)(pos - k_b64);
    }
    *out = val;
    return 0;
}

static int opti_is_pssr_lib_name(const char *name) {
    if (!name) {
        return 0;
    }
    return strstr(name, "libScePssr") != NULL ||
           strstr(name, "libScePsml_mfsr") != NULL ||
           strstr(name, "ScePssr") != NULL;
}

static int opti_elf_va_to_off(const OptiElf64Phdr *phs,
                              uint16_t             phnum,
                              uint64_t             va,
                              size_t               elf_len,
                              size_t              *off_out) {
    uint16_t i;
    for (i = 0u; i < phnum; ++i) {
        if (phs[i].p_type == OPTI_PT_LOAD &&
            va >= phs[i].p_vaddr &&
            (va - phs[i].p_vaddr) < phs[i].p_filesz &&
            phs[i].p_offset <= (uint64_t)elf_len) {
            uint64_t delta = va - phs[i].p_vaddr;
            if (delta < (uint64_t)elf_len - phs[i].p_offset) {
                *off_out = (size_t)(phs[i].p_offset + delta);
                return 0;
            }
        }
    }
    if (va < (uint64_t)elf_len) {
        *off_out = (size_t)va;
        return 0;
    }
    return -1;
}

static const char *opti_safe_cstr(const uint8_t *base, size_t max_len, size_t off) {
    size_t i;
    if (!base || off >= max_len) {
        return NULL;
    }
    for (i = off; i < max_len; ++i) {
        if (base[i] == 0u) {
            return (const char *)(base + off);
        }
    }
    return NULL;
}

static void opti_pssr_scan_rela_table(const uint8_t         *elf_image,
                                      size_t                 elf_len,
                                      size_t                 rela_off,
                                      uint64_t               rela_sz,
                                      size_t                 sym_off,
                                      size_t                 str_off,
                                      size_t                 str_limit,
                                      const OptiSceLibEntry *libs,
                                      size_t                 lib_count,
                                      OptiPssrGotSlots      *out_slots) {
    uint64_t count;
    uint64_t i;
    if (rela_sz < sizeof(OptiElf64Rela) || rela_off >= elf_len) {
        return;
    }
    if (rela_sz > (uint64_t)(elf_len - rela_off)) {
        rela_sz = (uint64_t)(elf_len - rela_off);
    }
    count = rela_sz / sizeof(OptiElf64Rela);
    if (count > 65536u) {
        count = 65536u;
    }

    for (i = 0u; i < count; ++i) {
        OptiElf64Rela rela;
        uint32_t      sym_idx;
        OptiElf64Sym  sym;
        size_t        s_pos;
        const char   *sym_name;
        const char   *hash1;
        const char   *hash2;
        int           is_pssr = 0;

        memcpy(&rela, elf_image + rela_off + (size_t)i * sizeof(rela), sizeof(rela));
        sym_idx = (uint32_t)(rela.r_info >> 32);
        if (sym_idx == 0u || sym_off >= elf_len ||
            (uint64_t)sym_idx >= (uint64_t)(elf_len - sym_off) / sizeof(OptiElf64Sym)) {
            continue;
        }
        s_pos = sym_off + (size_t)sym_idx * sizeof(OptiElf64Sym);
        memcpy(&sym, elf_image + s_pos, sizeof(sym));
        if (sym.st_shndx != 0u) {
            continue;
        }
        sym_name = opti_safe_cstr(elf_image + str_off, str_limit, sym.st_name);
        if (!sym_name || sym_name[0] == '\0') {
            continue;
        }

        /* Case A: Sony PS5 NID#libId#modId import format */
        hash1 = strchr(sym_name, '#');
        if (hash1) {
            uint32_t lib_id = 0u;
            size_t   lib_tok_len;
            size_t   k;
            hash2       = strchr(hash1 + 1, '#');
            lib_tok_len = hash2 ? (size_t)(hash2 - (hash1 + 1)) : strlen(hash1 + 1);
            if (opti_sce_b64_decode(hash1 + 1, lib_tok_len, &lib_id) == 0) {
                for (k = 0u; k < lib_count; ++k) {
                    if ((uint32_t)libs[k].id == lib_id && opti_is_pssr_lib_name(libs[k].name)) {
                        is_pssr = 1;
                        if (out_slots->lib_name[0] == '\0') {
                            size_t n = strlen(libs[k].name);
                            if (n >= sizeof(out_slots->lib_name)) {
                                n = sizeof(out_slots->lib_name) - 1u;
                            }
                            memcpy(out_slots->lib_name, libs[k].name, n);
                            out_slots->lib_name[n] = '\0';
                        }
                        break;
                    }
                }
            }
            if (!is_pssr &&
                (strncmp(sym_name, OPTI_PSSR_NID_SIZE_QUERY, 11) == 0 ||
                 strncmp(sym_name, OPTI_PSSR_NID_CMD_WRITE, 11) == 0)) {
                is_pssr = 1;
                if (out_slots->lib_name[0] == '\0') {
                    memcpy(out_slots->lib_name, "libScePsml_mfsr2", 17u);
                }
            }
        } else if (strncmp(sym_name, "scePssr", 7) == 0) {
            /* Case B: Unhashed symbol names (SDK / synthetic tests) */
            is_pssr = 1;
            if (out_slots->lib_name[0] == '\0') {
                memcpy(out_slots->lib_name, "libScePssr", 11u);
            }
        }

        if (!is_pssr) {
            continue;
        }
        out_slots->matched_imports++;

        if (strncmp(sym_name, OPTI_PSSR_NID_SIZE_QUERY, 11) == 0 ||
            strstr(sym_name, "GetCommandBufferSize") != NULL ||
            strstr(sym_name, "QuerySize") != NULL) {
            out_slots->size_query_slot_rva = rela.r_offset;
        } else if (strncmp(sym_name, OPTI_PSSR_NID_CMD_WRITE, 11) == 0 ||
                   strstr(sym_name, "Dispatch") != NULL ||
                   strstr(sym_name, "Execute") != NULL ||
                   strstr(sym_name, "Record") != NULL) {
            out_slots->cmd_write_slot_rva = rela.r_offset;
        } else if (strstr(sym_name, "IsSupported") != NULL ||
                   strstr(sym_name, "IsAvailable") != NULL) {
            out_slots->avail_check_slot_rva = rela.r_offset;
        } else if (out_slots->cmd_write_slot_rva == 0u) {
            out_slots->cmd_write_slot_rva = rela.r_offset;
        }
    }
}

int opti_pssr_scan_elf_got(const uint8_t    *elf_image,
                           size_t            elf_len,
                           OptiPssrGotSlots *out_slots) {
    uint64_t        phoff;
    uint16_t        phentsize;
    uint16_t        phnum;
    OptiElf64Phdr   phs[64];
    const OptiElf64Phdr *dyn_ph = NULL;
    uint16_t        i;
    size_t          d_idx;
    size_t          dyn_off;
    size_t          dyn_count;
    uint64_t        strtab = 0u, symtab = 0u, strsz = 0u;
    uint64_t        jmprel = 0u, pltrelsz = 0u, rela = 0u, relasz = 0u;
    size_t          str_off = 0u, sym_off = 0u, str_limit = 0u;
    OptiSceLibEntry libs[64];
    size_t          lib_count = 0u;

    if (!elf_image || !out_slots || elf_len < 64u) {
        return -1;
    }
    memset(out_slots, 0, sizeof(*out_slots));

    if (elf_image[0] != OPTI_ELFMAG0 || elf_image[1] != OPTI_ELFMAG1 ||
        elf_image[2] != OPTI_ELFMAG2 || elf_image[3] != OPTI_ELFMAG3 ||
        elf_image[4] != 2u) {
        return -1;
    }

    phoff     = opti_rd_u64(elf_image + 0x20u);
    phentsize = opti_rd_u16(elf_image + 0x36u);
    phnum     = opti_rd_u16(elf_image + 0x38u);
    if (phentsize < sizeof(OptiElf64Phdr) || phnum == 0u || phnum > 64u) {
        return -1;
    }
    if (phoff >= (uint64_t)elf_len || (uint64_t)phnum * (uint64_t)phentsize > (uint64_t)elf_len - phoff) {
        return -1;
    }

    for (i = 0u; i < phnum; ++i) {
        memcpy(&phs[i], elf_image + (size_t)phoff + (size_t)i * phentsize, sizeof(OptiElf64Phdr));
        if (phs[i].p_type == OPTI_PT_DYNAMIC) {
            dyn_ph = &phs[i];
        }
    }
    if (!dyn_ph || dyn_ph->p_filesz < sizeof(OptiElf64Dyn)) {
        return -1;
    }
    if (dyn_ph->p_offset < (uint64_t)elf_len) {
        dyn_off = (size_t)dyn_ph->p_offset;
    } else if (opti_elf_va_to_off(phs, phnum, dyn_ph->p_vaddr, elf_len, &dyn_off) != 0) {
        return -1;
    }
    if (dyn_off >= elf_len) {
        return -1;
    }

    dyn_count = (size_t)dyn_ph->p_filesz / sizeof(OptiElf64Dyn);
    if (dyn_count > (elf_len - dyn_off) / sizeof(OptiElf64Dyn)) {
        dyn_count = (elf_len - dyn_off) / sizeof(OptiElf64Dyn);
    }

    for (d_idx = 0u; d_idx < dyn_count && d_idx < 1024u; ++d_idx) {
        OptiElf64Dyn d;
        memcpy(&d, elf_image + dyn_off + d_idx * sizeof(d), sizeof(d));
        if (d.d_tag == OPTI_DT_NULL) {
            break;
        }
        switch (d.d_tag) {
            case OPTI_DT_STRTAB:
            case OPTI_DT_SCE_STRTAB:
                if (strtab == 0u) {
                    strtab = d.d_val;
                }
                break;
            case OPTI_DT_STRSZ:
            case OPTI_DT_SCE_STRSZ:
                if (strsz == 0u) {
                    strsz = d.d_val;
                }
                break;
            case OPTI_DT_SYMTAB:
            case OPTI_DT_SCE_SYMTAB:
                if (symtab == 0u) {
                    symtab = d.d_val;
                }
                break;
            case OPTI_DT_JMPREL:
            case OPTI_DT_SCE_JMPREL:
                if (jmprel == 0u) {
                    jmprel = d.d_val;
                }
                break;
            case OPTI_DT_PLTRELSZ:
            case OPTI_DT_SCE_PLTRELSZ:
                if (pltrelsz == 0u) {
                    pltrelsz = d.d_val;
                }
                break;
            case OPTI_DT_RELA:
            case OPTI_DT_SCE_RELA:
                if (rela == 0u) {
                    rela = d.d_val;
                }
                break;
            case OPTI_DT_RELASZ:
            case OPTI_DT_SCE_RELASZ:
                if (relasz == 0u) {
                    relasz = d.d_val;
                }
                break;
            default:
                break;
        }
    }

    if (strtab == 0u || symtab == 0u) {
        return -1;
    }
    if (opti_elf_va_to_off(phs, phnum, strtab, elf_len, &str_off) != 0 ||
        opti_elf_va_to_off(phs, phnum, symtab, elf_len, &sym_off) != 0) {
        return -1;
    }
    str_limit = elf_len - str_off;
    if (strsz > 0u && strsz < (uint64_t)str_limit) {
        str_limit = (size_t)strsz;
    }

    /* Second pass: collect SCE imported library ID -> name map */
    for (d_idx = 0u; d_idx < dyn_count && d_idx < 1024u; ++d_idx) {
        OptiElf64Dyn d;
        memcpy(&d, elf_image + dyn_off + d_idx * sizeof(d), sizeof(d));
        if (d.d_tag == OPTI_DT_NULL) {
            break;
        }
        if ((d.d_tag == OPTI_DT_SCE_IMPORT_LIB0 ||
             d.d_tag == OPTI_DT_SCE_IMPORT_LIB1 ||
             d.d_tag == OPTI_DT_SCE_IMPORT_LIB2) &&
            lib_count < 64u) {
            uint32_t    name_off = (uint32_t)(d.d_val & 0xFFFFFFFFull);
            uint16_t    lib_id   = (uint16_t)(d.d_val >> 48);
            const char *lname    = opti_safe_cstr(elf_image + str_off, str_limit, name_off);
            if (lname && lname[0] != '\0') {
                size_t n = strlen(lname);
                if (n >= sizeof(libs[lib_count].name)) {
                    n = sizeof(libs[lib_count].name) - 1u;
                }
                libs[lib_count].id = lib_id;
                memcpy(libs[lib_count].name, lname, n);
                libs[lib_count].name[n] = '\0';
                ++lib_count;
            }
        }
    }

    if (jmprel != 0u && pltrelsz > 0u) {
        size_t j_off = 0u;
        if (opti_elf_va_to_off(phs, phnum, jmprel, elf_len, &j_off) == 0) {
            opti_pssr_scan_rela_table(elf_image, elf_len, j_off, pltrelsz,
                                      sym_off, str_off, str_limit, libs, lib_count, out_slots);
        }
    }
    if (rela != 0u && relasz > 0u) {
        size_t r_off = 0u;
        if (opti_elf_va_to_off(phs, phnum, rela, elf_len, &r_off) == 0) {
            opti_pssr_scan_rela_table(elf_image, elf_len, r_off, relasz,
                                      sym_off, str_off, str_limit, libs, lib_count, out_slots);
        }
    }

    return (out_slots->matched_imports > 0u) ? 0 : -1;
}

/* =========================================================================
 * PSSR Input Extraction & Render-Thread Dispatch Routing
 * ========================================================================= */
static void opti_copy_tsharp(const uint32_t src[8], OptiGfx10Desc *dst) {
    memcpy(dst->words, src, sizeof(dst->words));
    dst->desc_addr = (uint64_t)(uintptr_t)src;
    dst->valid     = (opti_tsharp_base_addr(dst->words) != 0u) ? 1u : 0u;
}

int opti_pssr_extract_inputs(const OptiPssrDispatchParams *params,
                             const OptiConfig             *cfg,
                             uint64_t                      frame_index,
                             OptiFrameInputs              *out_inputs) {
    if (!params || !out_inputs) {
        return -1;
    }
    opti_frame_inputs_init(out_inputs);
    out_inputs->frame_index  = frame_index;
    out_inputs->adapter_kind = (uint8_t)OPTI_ADAPTER_PSSR;

    opti_copy_tsharp(params->color_desc, &out_inputs->color);
    opti_copy_tsharp(params->depth_desc, &out_inputs->depth);
    opti_copy_tsharp(params->mv_desc, &out_inputs->motion_vectors);
    opti_copy_tsharp(params->output_desc, &out_inputs->output);
    if (params->has_reactive) {
        opti_copy_tsharp(params->reactive_desc, &out_inputs->reactive_mask);
    }
    if (params->has_exposure) {
        opti_copy_tsharp(params->exposure_desc, &out_inputs->exposure);
    }

    out_inputs->render_width = params->render_width ? params->render_width
                                                    : (out_inputs->color.valid ? opti_tsharp_width(out_inputs->color.words) : 0u);
    out_inputs->render_height = params->render_height ? params->render_height
                                                      : (out_inputs->color.valid ? opti_tsharp_height(out_inputs->color.words) : 0u);
    out_inputs->output_width = params->output_width ? params->output_width
                                                    : (out_inputs->output.valid ? opti_tsharp_width(out_inputs->output.words) : 0u);
    out_inputs->output_height = params->output_height ? params->output_height
                                                      : (out_inputs->output.valid ? opti_tsharp_height(out_inputs->output.words) : 0u);

    out_inputs->jitter_x            = params->jitter_x;
    out_inputs->jitter_y            = params->jitter_y;
    out_inputs->mv_scale_x          = (params->mv_scale_x != 0.0f) ? params->mv_scale_x : 1.0f;
    out_inputs->mv_scale_y          = (params->mv_scale_y != 0.0f) ? params->mv_scale_y : 1.0f;
    out_inputs->pre_exposure        = (params->pre_exposure > 0.0f) ? params->pre_exposure : 1.0f;
    out_inputs->frame_time_delta_ms = (params->frame_time_delta_ms > 0.0f) ? params->frame_time_delta_ms : 33.333f;
    out_inputs->camera_near         = (params->camera_near > 0.0f) ? params->camera_near : 0.1f;
    out_inputs->camera_far          = (params->camera_far > 0.0f) ? params->camera_far : 10000.0f;
    out_inputs->camera_fov_y_rad    = (params->camera_fov_y_rad > 0.0f) ? params->camera_fov_y_rad : 1.04719755f;
    out_inputs->reset               = params->reset ? 1u : 0u;
    out_inputs->depth_inverted      = params->depth_inverted ? 1u : 0u;
    out_inputs->mv_jittered         = params->mv_jittered ? 1u : 0u;
    out_inputs->hdr_enabled         = params->hdr_enabled ? 1u : 0u;

    /*
     * Keep raw game jitter_x/y and mv_scale_x/y untouched here; per-user
     * calibration overrides (cfg->jitter_sign, cfg->mv_scale_{x,y}) are applied
     * once inside src/gpu/backends_upscale.c (opti_gpu_fill_upscale_ubo).
     */
    if (cfg) {
        out_inputs->depth_inverted = cfg->depth_inverted;
        out_inputs->mv_jittered    = cfg->mv_jittered;
    }

    return (out_inputs->color.valid && out_inputs->output.valid) ? 0 : -1;
}

typedef uint64_t (*OptiPssrFn6)(uint64_t a, uint64_t b, uint64_t c,
                                uint64_t d, uint64_t e, uint64_t f);

typedef struct OptiPssrSpan {
    uint32_t *ptr;
    uint32_t  words;
} OptiPssrSpan;

typedef struct OptiPssrAdapterState {
    int                installed;
    uint32_t           inflight;
    OptiAdapterContext ctx;
    OptiPssrGotSlots   slots;
    uint64_t           size_slot_addr;
    uint64_t           write_slot_addr;
    uint64_t           orig_size_fn;
    uint64_t           orig_write_fn;
    uint64_t           frame_counter;
    uint64_t           last_ts_ns;
    uint32_t           last_rw;
    uint32_t           last_rh;
} OptiPssrAdapterState;

static OptiPssrAdapterState g_pssr_state;
static char                 g_pssr_last_diag[128];

const char *opti_pssr_adapter_last_diag(void) {
    return g_pssr_last_diag;
}

int opti_pssr_dispatch_frame(OptiAdapterContext           *ctx,
                             const OptiPssrDispatchParams *params,
                             uint32_t                     *dcb_before,
                             uint32_t                     *dcb_after,
                             uint32_t                     *dcb_end) {
    OptiFrameInputs in;
    int             inserted = 0;

    if (!ctx || !params) {
        return -1;
    }
    g_pssr_state.frame_counter++;
    if (opti_pssr_extract_inputs(params, ctx->config, g_pssr_state.frame_counter, &in) != 0) {
        return -1;
    }
    in.timestamp_ns = opti_adapter_now_ns();
    if (g_pssr_state.last_ts_ns != 0u && in.timestamp_ns > g_pssr_state.last_ts_ns) {
        float dt_ms = (float)((double)(in.timestamp_ns - g_pssr_state.last_ts_ns) * 1e-6);
        if (dt_ms > 0.5f && dt_ms < 500.0f) {
            in.frame_time_delta_ms = dt_ms;
        }
    }
    g_pssr_state.last_ts_ns = in.timestamp_ns;
    if (g_pssr_state.last_rw != 0u &&
        (in.render_width != g_pssr_state.last_rw || in.render_height != g_pssr_state.last_rh)) {
        in.reset = 1u;
    }
    g_pssr_state.last_rw = in.render_width;
    g_pssr_state.last_rh = in.render_height;

    in.dcb_ptr_before = dcb_before;
    in.dcb_ptr_after  = dcb_after;
    in.dcb_end        = dcb_end;
    if (dcb_after && dcb_end && dcb_end > dcb_after) {
        in.dcb_room_words = (uint32_t)(dcb_end - dcb_after);
    }

    if (ctx->on_frame_before) {
        ctx->on_frame_before(ctx->user_data, &in);
    }

    opti_probe_feed_frame(&in);

    /* When user selects PSSR passthrough or OFF, keep PSSR native; else invoke replacement backend */
    if (ctx->on_frame_after) {
        inserted = ctx->on_frame_after(ctx->user_data, &in);
    }
    return inserted;
}

/*
 * STRICT RENDER-THREAD HOOKS (lock-free, zero-alloc, zero-syscall):
 * Mirrors libScePsml_mfsr2 size-query + command-write pair so we can reserve
 * room for our inline PM4 block directly inside the game's command buffer span.
 */
static uint64_t opti_pssr_size_hook(uint64_t a, uint64_t b, uint64_t c,
                                    uint64_t d, uint64_t e, uint64_t f) {
    uint64_t orig_fn;
    uint64_t rc;
    __atomic_fetch_add(&g_pssr_state.inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_pssr_state.orig_size_fn, __ATOMIC_ACQUIRE);
    rc      = orig_fn ? ((OptiPssrFn6)(uintptr_t)orig_fn)(a, b, c, d, e, f) : 0u;
#ifndef __PROSPERO__
    if (__atomic_load_n(&g_pssr_state.installed, __ATOMIC_ACQUIRE) &&
        (uint32_t)rc == 0u && opti_mem_is_plausible_addr(b) && ((b & 3ull) == 0ull) &&
        g_pssr_state.ctx.config &&
        g_pssr_state.ctx.config->upscaler != (uint32_t)OPTI_UPSCALER_OFF &&
        g_pssr_state.ctx.config->upscaler != (uint32_t)OPTI_UPSCALER_PSSR) {
        /* Reserve headroom for inline PM4 upscaler block when swapping PSSR -> FSR */
        uint32_t *out_words = (uint32_t *)(uintptr_t)b;
        if (*out_words <= (16u << 20)) {
            *out_words += 4096u;
        }
    }
#endif
    __atomic_fetch_sub(&g_pssr_state.inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

static uint64_t opti_pssr_write_hook(uint64_t a, uint64_t b, uint64_t c,
                                     uint64_t d, uint64_t e, uint64_t f) {
    OptiPssrSpan   *span;
    uint32_t       *before;
    uint32_t        orig_words;
    uint64_t        orig_fn;
    OptiFrameInputs in;
    uint64_t        rc;

    __atomic_fetch_add(&g_pssr_state.inflight, 1u, __ATOMIC_ACQ_REL);
    orig_fn = __atomic_load_n(&g_pssr_state.orig_write_fn, __ATOMIC_ACQUIRE);
    if (!__atomic_load_n(&g_pssr_state.installed, __ATOMIC_ACQUIRE)) {
        rc = orig_fn ? ((OptiPssrFn6)(uintptr_t)orig_fn)(a, b, c, d, e, f) : 0u;
        __atomic_fetch_sub(&g_pssr_state.inflight, 1u, __ATOMIC_RELEASE);
        return rc;
    }

    span       = (opti_mem_is_plausible_addr(b) && ((b & 7ull) == 0ull))
                     ? (OptiPssrSpan *)(uintptr_t)b
                     : NULL;
    before     = (span && opti_mem_is_plausible_addr((uint64_t)(uintptr_t)span->ptr) &&
                  (((uintptr_t)span->ptr & 3u) == 0u))
                     ? span->ptr
                     : NULL;
    orig_words = (span && before && span->words <= (16u << 20)) ? span->words : 0u;

    opti_frame_inputs_init(&in);
    in.frame_index    = ++g_pssr_state.frame_counter;
    in.timestamp_ns   = opti_adapter_now_ns();
    if (g_pssr_state.last_ts_ns != 0u && in.timestamp_ns > g_pssr_state.last_ts_ns) {
        float dt_ms = (float)((double)(in.timestamp_ns - g_pssr_state.last_ts_ns) * 1e-6);
        if (dt_ms > 0.5f && dt_ms < 500.0f) {
            in.frame_time_delta_ms = dt_ms;
        }
    }
    g_pssr_state.last_ts_ns = in.timestamp_ns;
    in.adapter_kind   = (uint8_t)OPTI_ADAPTER_PSSR;
    in.dcb_ptr_before = before;
    in.dcb_ptr_after  = before;
    in.dcb_end        = (before && orig_words > 0u) ? (before + orig_words) : NULL;
    in.dcb_room_words = orig_words;

    if (span && before && g_pssr_state.ctx.on_frame_before) {
        g_pssr_state.ctx.on_frame_before(g_pssr_state.ctx.user_data, &in);
    }

    rc = orig_fn ? ((OptiPssrFn6)(uintptr_t)orig_fn)(a, b, c, d, e, f) : 0u;

    if (__atomic_load_n(&g_pssr_state.installed, __ATOMIC_ACQUIRE) &&
        (uint32_t)rc == 0u && span &&
        opti_mem_is_plausible_addr((uint64_t)(uintptr_t)span->ptr) &&
        (((uintptr_t)span->ptr & 3u) == 0u) &&
        span->words <= (16u << 20)) {
        uint32_t *after_orig = span->ptr;
        uint32_t *span_end   = span->ptr + span->words;
        in.dcb_ptr_after     = after_orig;
        in.dcb_end           = span_end;
        in.dcb_room_words    = span->words;
        opti_probe_feed_frame(&in);
        if (g_pssr_state.ctx.on_frame_after &&
            g_pssr_state.ctx.on_frame_after(g_pssr_state.ctx.user_data, &in) > 0 &&
            in.dcb_ptr_after > after_orig && in.dcb_ptr_after <= span_end) {
            span->ptr   = in.dcb_ptr_after;
            span->words = (uint32_t)(span_end - in.dcb_ptr_after);
        }
    }
    __atomic_fetch_sub(&g_pssr_state.inflight, 1u, __ATOMIC_RELEASE);
    return rc;
}

/* =========================================================================
 * OptiAdapter Vtable Implementation
 * ========================================================================= */
static int opti_pssr_detect(const OptiAdapterContext *ctx, int *confidence_out) {
    OptiPssrGotSlots slots;
    size_t           scan_len;
    if (!ctx) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "null_ctx");
        return -1;
    }

    /* PSSR ML hardware upscaler executes ONLY on PS5 Pro; universal PS5 eboots
     * frequently link libScePssr/libScePsml_mfsr2 even when running on Base PS5,
     * where PSSR is never called. Skip cleanly so Base PS5 cascades to FSR2/Probe. */
    if (ctx->console_model == (uint32_t)OPTI_CONSOLE_BASE) {
        if (confidence_out) {
            *confidence_out = 0;
        }
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "skipped_ps5_base_pssr_pro_only");
        return -1;
    }

    /* Fast path: direct loader dynsec GOT VA handoff (zero XOM .text reads!) */
    if (ctx->pssr_write_got_va != 0u) {
        uint64_t cur_wr   = 0u;
        int      has_size = 0;
        if ((ctx->pssr_write_got_va & 7ull) != 0ull ||
            opti_mem_read_safe(ctx->pssr_write_got_va, &cur_wr, sizeof(cur_wr)) != 0 ||
            cur_wr == 0u) {
            snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                     "dynsec_write_got_unreadable (0x%llx)",
                     (unsigned long long)ctx->pssr_write_got_va);
            return -1;
        }
        if (ctx->pssr_size_got_va != 0u && (ctx->pssr_size_got_va & 7ull) == 0ull) {
            uint64_t cur_sz = 0u;
            if (opti_mem_read_safe(ctx->pssr_size_got_va, &cur_sz, sizeof(cur_sz)) == 0 &&
                cur_sz != 0u) {
                has_size = 1;
            }
        }
        if (confidence_out) {
            *confidence_out = has_size ? 98 : 90;
        }
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "dynsec_got_ready write=0x%llx size=0x%llx",
                 (unsigned long long)ctx->pssr_write_got_va,
                 (unsigned long long)(has_size ? ctx->pssr_size_got_va : 0ull));
        return 0;
    }

    /* Fallback: readable ELF header PT_DYNAMIC scan (host tests / non-XOM images) */
    if (ctx->eboot_base == 0u || ctx->eboot_size < 64u) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "no_pssr_dynsec_got_and_no_eboot");
        return -1;
    }
    scan_len = opti_mem_readable_span(ctx->eboot_base, (size_t)ctx->eboot_size);
    if (scan_len < 64u) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "no_pssr_dynsec_got (eboot_base_xom_unreadable)");
        return -1;
    }
    if (opti_pssr_scan_elf_got((const uint8_t *)(uintptr_t)ctx->eboot_base,
                               scan_len,
                               &slots) == 0 &&
        slots.cmd_write_slot_rva != 0u) {
        if (confidence_out) {
            *confidence_out = (slots.size_query_slot_rva != 0u) ? 95 : 85;
        }
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "elf_got_ready lib=%s imports=%u",
                 slots.lib_name[0] ? slots.lib_name : "libScePssr",
                 (unsigned)slots.matched_imports);
        return 0;
    }
    snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "no_pssr_imports");
    return -1;
}

static void opti_pssr_uninstall(OptiAdapterContext *ctx);

static int opti_pssr_install(OptiAdapterContext *ctx) {
    OptiPssrGotSlots slots;
    uint64_t         write_slot_addr = 0u;
    uint64_t         size_slot_addr  = 0u;
    uint64_t         orig_write      = 0u;
    int              via_dynsec      = 0;
    const uint64_t   hook_wr         = (uint64_t)(uintptr_t)&opti_pssr_write_hook;
    const uint64_t   hook_sz         = (uint64_t)(uintptr_t)&opti_pssr_size_hook;

    if (!ctx) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "null_ctx");
        return -1;
    }
    if (ctx->console_model == (uint32_t)OPTI_CONSOLE_BASE) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "skipped_ps5_base_pssr_pro_only");
        return -1;
    }
    /* Idempotent re-attach: cleanly restore previous GOT slots before re-installing */
    if (__atomic_load_n(&g_pssr_state.installed, __ATOMIC_ACQUIRE)) {
        opti_pssr_uninstall(ctx);
    }

    memset(&slots, 0, sizeof(slots));

    if (ctx->pssr_write_got_va != 0u) {
        /* Direct loader dynsec GOT VA path (zero XOM .text read!) */
        via_dynsec             = 1;
        write_slot_addr        = ctx->pssr_write_got_va;
        size_slot_addr         = ctx->pssr_size_got_va;
        slots.matched_imports  = (size_slot_addr != 0u) ? 2u : 1u;
        memcpy(slots.lib_name, "libScePsml_mfsr2", 17u);
    } else {
        size_t scan_len;
        if (ctx->eboot_base == 0u || ctx->eboot_size < 64u) {
            snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "no_pssr_dynsec_got_and_no_eboot");
            return -1;
        }
        scan_len = opti_mem_readable_span(ctx->eboot_base, (size_t)ctx->eboot_size);
        if (scan_len < 64u) {
            snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                     "no_pssr_dynsec_got (eboot_base_xom_unreadable)");
            return -1;
        }
        if (opti_pssr_scan_elf_got((const uint8_t *)(uintptr_t)ctx->eboot_base,
                                   scan_len,
                                   &slots) != 0 ||
            slots.cmd_write_slot_rva == 0u) {
            snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "no_pssr_imports");
            return -1;
        }
        if (slots.cmd_write_slot_rva >= ctx->eboot_size ||
            ctx->eboot_size - slots.cmd_write_slot_rva < 8u ||
            ctx->eboot_base + slots.cmd_write_slot_rva < ctx->eboot_base) {
            snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag), "write_slot_rva_oob");
            return -1;
        }
        write_slot_addr = ctx->eboot_base + slots.cmd_write_slot_rva;
        if (slots.size_query_slot_rva != 0u &&
            slots.size_query_slot_rva < ctx->eboot_size &&
            ctx->eboot_size - slots.size_query_slot_rva >= 8u &&
            ctx->eboot_base + slots.size_query_slot_rva >= ctx->eboot_base) {
            size_slot_addr = ctx->eboot_base + slots.size_query_slot_rva;
        }
    }

    if ((write_slot_addr & 7ull) != 0ull ||
        opti_mem_read_safe(write_slot_addr, &orig_write, sizeof(orig_write)) != 0 ||
        orig_write == 0u || orig_write == hook_wr) {
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "write_slot_invalid (0x%llx)", (unsigned long long)write_slot_addr);
        return -1;
    }

    memset(&g_pssr_state, 0, sizeof(g_pssr_state));
    opti_adapter_init_clock();
    g_pssr_state.ctx             = *ctx;
    g_pssr_state.slots           = slots;
    g_pssr_state.write_slot_addr = write_slot_addr;
    g_pssr_state.orig_write_fn   = orig_write;

    /* Publish installed before GOT swap so first racing frame sees initialized state */
    __atomic_store_n(&g_pssr_state.installed, 1, __ATOMIC_RELEASE);

    /* Install write hook FIRST before size hook (so size is never raised without write hook!) */
    if (opti_mem_write_relro_ptr(write_slot_addr, orig_write, hook_wr) != 0) {
        __atomic_store_n(&g_pssr_state.installed, 0, __ATOMIC_RELEASE);
        snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
                 "write_slot_relro_fail (0x%llx)", (unsigned long long)write_slot_addr);
        return -1;
    }

    if (size_slot_addr != 0u && (size_slot_addr & 7ull) == 0ull) {
        uint64_t orig_size = 0u;
        if (opti_mem_read_safe(size_slot_addr, &orig_size, sizeof(orig_size)) == 0 &&
            orig_size != 0u && orig_size != hook_sz) {
            /* Publish orig_size_fn BEFORE swapping size GOT so first caller never reads 0 */
            __atomic_store_n(&g_pssr_state.orig_size_fn, orig_size, __ATOMIC_RELEASE);
            if (opti_mem_write_relro_ptr(size_slot_addr, orig_size, hook_sz) == 0) {
                g_pssr_state.size_slot_addr = size_slot_addr;
            } else {
                __atomic_store_n(&g_pssr_state.orig_size_fn, 0u, __ATOMIC_RELEASE);
            }
        }
    }

    snprintf(g_pssr_last_diag, sizeof(g_pssr_last_diag),
             "%s write=0x%llx size=0x%llx",
             via_dynsec ? "attached_dynsec_got" : "attached_elf_got",
             (unsigned long long)g_pssr_state.write_slot_addr,
             (unsigned long long)g_pssr_state.size_slot_addr);
    return 0;
}

static void opti_pssr_uninstall(OptiAdapterContext *ctx) {
    uint32_t spins;
    (void)ctx;
    if (!__atomic_load_n(&g_pssr_state.installed, __ATOMIC_ACQUIRE)) {
        return;
    }
    __atomic_store_n(&g_pssr_state.installed, 0, __ATOMIC_RELEASE);
    /* Restore size hook first, then write hook */
    if (g_pssr_state.size_slot_addr != 0u && g_pssr_state.orig_size_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_pssr_state.size_slot_addr,
                                       (uint64_t)(uintptr_t)&opti_pssr_size_hook,
                                       g_pssr_state.orig_size_fn);
    }
    if (g_pssr_state.write_slot_addr != 0u && g_pssr_state.orig_write_fn != 0u) {
        (void)opti_mem_write_relro_ptr(g_pssr_state.write_slot_addr,
                                       (uint64_t)(uintptr_t)&opti_pssr_write_hook,
                                       g_pssr_state.orig_write_fn);
    }
    for (spins = 0u; spins < 50000u; ++spins) {
        if (__atomic_load_n(&g_pssr_state.inflight, __ATOMIC_ACQUIRE) == 0u) {
            break;
        }
        sched_yield();
    }
    if (__atomic_load_n(&g_pssr_state.inflight, __ATOMIC_ACQUIRE) == 0u) {
        memset(&g_pssr_state.ctx, 0, sizeof(g_pssr_state.ctx));
        g_pssr_state.size_slot_addr  = 0u;
        g_pssr_state.write_slot_addr = 0u;
        g_pssr_state.orig_size_fn    = 0u;
        g_pssr_state.orig_write_fn   = 0u;
        g_pssr_state.last_ts_ns      = 0u;
        g_pssr_state.last_rw         = 0u;
        g_pssr_state.last_rh         = 0u;
    }
}

static const OptiAdapter k_opti_adapter_pssr = {
    OPTI_ADAPTER_PSSR,
    "pssr_got",
    80,
    opti_pssr_detect,
    opti_pssr_install,
    opti_pssr_uninstall,
    NULL,
    NULL,
    NULL,
    NULL
};

const OptiAdapter *opti_adapter_pssr_get(void) {
    return &k_opti_adapter_pssr;
}
