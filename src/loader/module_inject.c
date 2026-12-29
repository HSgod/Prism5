/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 windystrife (ps5-vicefx m3b3c.c ELF64 SCE loader & in-process read pattern)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Universal, game-agnostic ELF64 PIE/SCE module relocator & XOM-safe self-injector.
 *
 * ZERO hardcoded game RVAs or per-game offsets:
 *  - Discovers the target PS5 game's sceVideoOutSubmitFlip GOT slot dynamically
 *    by resolving libSceVideoOut.sprx inside the target PID and scanning the
 *    eboot's own writable GOT pages via XOM-safe cross-process reads.
 *  - Places a collision-safe one-shot flip hook + loader thread stub inside the
 *    dynamically discovered .eh_frame/.text code cave (32-byte safety margin).
 *  - Relocates the embedded Prism5 GPU module locally in daemon memory, writes
 *    the verified image to <data_dir>/prism5_module.img, lets the in-game thread
 *    read & FNV-1a verify it into its own RW mapping, retries kernel_mprotect
 *    to RWX with readback confirmation (NEVER calling module_start unless EXEC
 *    is confirmed), then immediately restores the game's original flip GOT!
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "loader_internal.h"
#include "gpu/gy06_capture.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __PROSPERO__
#include <dirent.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/syscall.h>
#include <sys/sysctl.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <ps5/kernel.h>
#ifndef SYS_unmount
#define SYS_unmount 22
#endif
#ifndef SYS_nmount
#define SYS_nmount 378
#endif
#ifndef MNT_FORCE
#define MNT_FORCE 0x80000
#endif
#endif

#ifdef OPTI_HAVE_EMBEDDED_MODULE
extern const unsigned char g_prism5_module_blob_start[];
extern const unsigned char g_prism5_module_blob_end[];
#endif

/* =========================================================================
 * ELF64 & Sony SCE Dynamic Tag Constants (self-contained, portable C11)
 * ========================================================================= */
#define OPTI_ET_DYN            3u
#define OPTI_ET_SCE_DYNAMIC    0xFE00u
#define OPTI_ET_SCE_DYNEXEC    0xFE18u
#define OPTI_EM_X86_64         62u

#define OPTI_PT_LOAD           1u
#define OPTI_PT_DYNAMIC        2u
#define OPTI_PT_SCE_DYNLIBDATA 0x61000000u

#define OPTI_DT_NULL           0u
#define OPTI_DT_NEEDED         1u
#define OPTI_DT_PLTRELSZ       2u
#define OPTI_DT_STRTAB         5u
#define OPTI_DT_SYMTAB         6u
#define OPTI_DT_RELA           7u
#define OPTI_DT_RELASZ         8u
#define OPTI_DT_STRSZ          10u
#define OPTI_DT_JMPREL         23u
#define OPTI_DT_INIT_ARRAY     25u
#define OPTI_DT_INIT_ARRAYSZ   27u

#define OPTI_DT_SCE_NEEDED_MOD  0x6100000Fu
#define OPTI_DT_SCE_NEEDED_MOD2 0x61000045u
#define OPTI_DT_SCE_JMPREL      0x61000029u
#define OPTI_DT_SCE_PLTRELSZ   0x6100002Du
#define OPTI_DT_SCE_RELA       0x6100002Fu
#define OPTI_DT_SCE_RELASZ     0x61000031u
#define OPTI_DT_SCE_STRTAB     0x61000035u
#define OPTI_DT_SCE_STRSZ      0x61000037u
#define OPTI_DT_SCE_SYMTAB     0x61000039u
#define OPTI_DT_SCE_SYMTABSZ   0x6100003Fu

#define OPTI_R_X86_64_64        1u
#define OPTI_R_X86_64_GLOB_DAT  6u
#define OPTI_R_X86_64_JUMP_SLOT 7u
#define OPTI_R_X86_64_RELATIVE  8u
#define OPTI_STB_WEAK           2u

#define OPTI_MOD_MAX_SPAN      (UINT64_C(64) << 20)

typedef struct OptiElf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
} OptiElf64Ehdr;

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

typedef struct OptiElf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
} OptiElf64Rela;

typedef struct OptiElf64Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
} OptiElf64Sym;

#ifdef __PROSPERO__
static void inject_sleep_ms(unsigned int ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

static void inject_sleep_us(unsigned int us) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(us / 1000000u);
    ts.tv_nsec = (long)((us % 1000000u) * 1000u);
    (void)nanosleep(&ts, NULL);
}
#endif

/* =========================================================================
 * 1. FNV-1a 64-bit Checksum & SCE Module-ID Decoder
 * ========================================================================= */
uint64_t opti_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t       h = UINT64_C(1469598103934665603);
    size_t         i;
    if (!p) {
        return h;
    }
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

int opti_elf_decode_sce_id(const char *s) {
    static const char k_b64[65] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
    int val = 0;
    if (!s || !s[0]) {
        return -1;
    }
    while (*s) {
        const char *hit = strchr(k_b64, *s);
        if (!hit) {
            return -1;
        }
        val = (val << 6) | (int)(hit - k_b64);
        if (val > 65535) {
            return -1;
        }
        s++;
    }
    return val;
}

/* =========================================================================
 * 2. Pure-C11 ELF64 PIE/SCE Planner & Local Relocator (Host-Testable)
 * ========================================================================= */
static int va_to_file_off(const uint8_t       *elf,
                          size_t               elf_len,
                          const OptiElf64Ehdr *eh,
                          uint64_t             va,
                          uint64_t            *off_out) {
    uint16_t k;
    for (k = 0u; k < eh->e_phnum; ++k) {
        OptiElf64Phdr ph;
        const size_t  poff = (size_t)eh->e_phoff + (size_t)k * eh->e_phentsize;
        if (poff + sizeof(ph) > elf_len) {
            break;
        }
        memcpy(&ph, elf + poff, sizeof(ph));
        if (ph.p_type == OPTI_PT_LOAD && va >= ph.p_vaddr &&
            va - ph.p_vaddr < ph.p_filesz &&
            ph.p_offset + (va - ph.p_vaddr) <= elf_len) {
            *off_out = ph.p_offset + (va - ph.p_vaddr);
            return 0;
        }
    }
    return -1;
}

int opti_elf_plan_module(const uint8_t     *elf,
                         size_t             elf_len,
                         OptiElfModulePlan *out) {
    OptiElf64Ehdr eh;
    uint64_t      lo_va      = UINT64_MAX;
    uint64_t      hi_va      = 0u;
    uint64_t      dyn_off    = 0u;
    uint64_t      dyn_sz     = 0u;
    uint64_t      sysv_str   = 0u;
    uint64_t      sysv_sym   = 0u;
    uint64_t      sysv_rela  = 0u;
    uint64_t      sysv_jmpr  = 0u;
    uint64_t      init_va    = 0u;
    uint16_t      k;

    if (!elf || !out || elf_len < sizeof(eh)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    memcpy(&eh, elf, sizeof(eh));

    if (eh.e_ident[0] != 0x7Fu || eh.e_ident[1] != 'E' ||
        eh.e_ident[2] != 'L'   || eh.e_ident[3] != 'F' ||
        eh.e_ident[4] != 2u    || eh.e_ident[5] != 1u  ||
        eh.e_machine != OPTI_EM_X86_64) {
        return -2;
    }
    if (eh.e_type != OPTI_ET_DYN &&
        eh.e_type != OPTI_ET_SCE_DYNAMIC &&
        eh.e_type != OPTI_ET_SCE_DYNEXEC) {
        return -3;
    }
    if (eh.e_phentsize < sizeof(OptiElf64Phdr) || eh.e_phnum == 0u ||
        eh.e_phoff > elf_len ||
        (uint64_t)eh.e_phnum * (uint64_t)eh.e_phentsize > elf_len - eh.e_phoff) {
        return -4;
    }

    for (k = 0u; k < eh.e_phnum; ++k) {
        OptiElf64Phdr ph;
        const size_t  poff = (size_t)eh.e_phoff + (size_t)k * eh.e_phentsize;
        memcpy(&ph, elf + poff, sizeof(ph));

        if (ph.p_type == OPTI_PT_LOAD) {
            if (ph.p_filesz > ph.p_memsz || ph.p_offset > elf_len ||
                ph.p_filesz > elf_len - ph.p_offset) {
                return -5;
            }
            if (ph.p_vaddr < lo_va) {
                lo_va = ph.p_vaddr;
            }
            if (ph.p_vaddr + ph.p_memsz > hi_va) {
                hi_va = ph.p_vaddr + ph.p_memsz;
            }
            out->pt_load_count++;
        } else if (ph.p_type == OPTI_PT_DYNAMIC) {
            if (ph.p_offset <= elf_len && ph.p_filesz <= elf_len - ph.p_offset) {
                dyn_off = ph.p_offset;
                dyn_sz  = ph.p_filesz;
            }
        } else if (ph.p_type == OPTI_PT_SCE_DYNLIBDATA) {
            if (ph.p_offset <= elf_len && ph.p_filesz <= elf_len - ph.p_offset) {
                out->dynlibdata_off = ph.p_offset;
                out->dynlibdata_sz  = ph.p_filesz;
                out->is_sce_module  = 1u;
            }
        }
    }

    if (out->pt_load_count == 0u || hi_va <= lo_va) {
        return -6;
    }
    out->lo_va      = lo_va;
    out->hi_va      = hi_va;
    out->total_size = ((hi_va - lo_va) + 0x3FFFu) & ~UINT64_C(0x3FFF);
    if (out->total_size == 0u || out->total_size > OPTI_MOD_MAX_SPAN) {
        return -7;
    }
    if (eh.e_entry < lo_va || eh.e_entry >= hi_va) {
        return -8;
    }
    out->entry_rva = eh.e_entry - lo_va;

    /* Parse PT_DYNAMIC entries (both SCE DT_SCE_* and standard SysV DT_*).
     * Track DT_NEEDED and DT_SCE_NEEDED_MOD separately so files containing both
     * (like ps5-native-tool output) never double-insert or shift 1-based IDs. */
    if (dyn_sz >= sizeof(OptiElf64Dyn)) {
        const size_t n_dyn = (size_t)(dyn_sz / sizeof(OptiElf64Dyn));
        uint32_t     sysv_need_off[OPTI_ELF_MAX_NEEDED];
        uint16_t     sysv_need_id[OPTI_ELF_MAX_NEEDED];
        uint32_t     sysv_need_n = 0u;
        uint32_t     sce_need_off[OPTI_ELF_MAX_NEEDED];
        uint16_t     sce_need_id[OPTI_ELF_MAX_NEEDED];
        uint32_t     sce_need_n = 0u;
        size_t       i;
        for (i = 0u; i < n_dyn; ++i) {
            OptiElf64Dyn d;
            memcpy(&d, elf + dyn_off + i * sizeof(d), sizeof(d));
            if (d.d_tag == OPTI_DT_NULL) {
                break;
            }
            switch (d.d_tag) {
                case OPTI_DT_NEEDED:
                    if (sysv_need_n < OPTI_ELF_MAX_NEEDED) {
                        sysv_need_off[sysv_need_n] = (uint32_t)d.d_val;
                        sysv_need_id[sysv_need_n]  = (uint16_t)(sysv_need_n + 1u);
                        sysv_need_n++;
                    }
                    break;
                case OPTI_DT_SCE_NEEDED_MOD:
                case OPTI_DT_SCE_NEEDED_MOD2:
                    if (sce_need_n < OPTI_ELF_MAX_NEEDED) {
                        sce_need_off[sce_need_n] = (uint32_t)(d.d_val & 0xFFFFFFFFu);
                        sce_need_id[sce_need_n]  = (uint16_t)((d.d_val >> 48) & 0xFFFFu);
                        sce_need_n++;
                    }
                    break;
                case OPTI_DT_SCE_STRTAB:
                    out->strtab_off = out->dynlibdata_off + d.d_val;
                    break;
                case OPTI_DT_SCE_STRSZ:
                    out->strsz = d.d_val;
                    break;
                case OPTI_DT_SCE_SYMTAB:
                    out->symtab_off = out->dynlibdata_off + d.d_val;
                    break;
                case OPTI_DT_SCE_SYMTABSZ:
                    out->symsz = d.d_val;
                    break;
                case OPTI_DT_SCE_RELA:
                    out->rela_off = out->dynlibdata_off + d.d_val;
                    break;
                case OPTI_DT_SCE_RELASZ:
                    out->relasz = d.d_val;
                    break;
                case OPTI_DT_SCE_JMPREL:
                    out->jmprel_off = out->dynlibdata_off + d.d_val;
                    break;
                case OPTI_DT_SCE_PLTRELSZ:
                    out->pltrelsz = d.d_val;
                    break;
                case OPTI_DT_STRTAB:       sysv_str  = d.d_val; break;
                case OPTI_DT_STRSZ:        if (!out->strsz) { out->strsz = d.d_val; } break;
                case OPTI_DT_SYMTAB:       sysv_sym  = d.d_val; break;
                case OPTI_DT_RELA:         sysv_rela = d.d_val; break;
                case OPTI_DT_RELASZ:       if (!out->relasz) { out->relasz = d.d_val; } break;
                case OPTI_DT_JMPREL:       sysv_jmpr = d.d_val; break;
                case OPTI_DT_PLTRELSZ:     if (!out->pltrelsz) { out->pltrelsz = d.d_val; } break;
                case OPTI_DT_INIT_ARRAY:   init_va = d.d_val; break;
                case OPTI_DT_INIT_ARRAYSZ: out->init_array_sz = d.d_val; break;
                default: break;
            }
        }
        if (sysv_need_n > 0u) {
            out->needed_count = sysv_need_n;
            memcpy(out->needed_str_off, sysv_need_off, sysv_need_n * sizeof(uint32_t));
            memcpy(out->needed_mod_id, sysv_need_id, sysv_need_n * sizeof(uint16_t));
        } else if (sce_need_n > 0u) {
            out->needed_count = sce_need_n;
            memcpy(out->needed_str_off, sce_need_off, sce_need_n * sizeof(uint32_t));
            memcpy(out->needed_mod_id, sce_need_id, sce_need_n * sizeof(uint16_t));
        }
    }

    /* Resolve SysV VAs -> file offsets when DT_SCE_* tags weren't used */
    if (out->strtab_off == 0u && sysv_str != 0u) {
        (void)va_to_file_off(elf, elf_len, &eh, sysv_str, &out->strtab_off);
    }
    if (out->symtab_off == 0u && sysv_sym != 0u) {
        (void)va_to_file_off(elf, elf_len, &eh, sysv_sym, &out->symtab_off);
    }
    if (out->rela_off == 0u && sysv_rela != 0u) {
        (void)va_to_file_off(elf, elf_len, &eh, sysv_rela, &out->rela_off);
    }
    if (out->jmprel_off == 0u && sysv_jmpr != 0u) {
        (void)va_to_file_off(elf, elf_len, &eh, sysv_jmpr, &out->jmprel_off);
    }
    if (init_va >= lo_va && init_va < hi_va) {
        out->init_array_rva = init_va - lo_va;
    }

    return 0;
}

static void find_needed_soname(const uint8_t           *elf,
                               size_t                   elf_len,
                               const OptiElfModulePlan *plan,
                               int                      mod_id,
                               char                     out[64]) {
    uint32_t i;
    out[0] = '\0';
    for (i = 0u; i < plan->needed_count; ++i) {
        if ((int)plan->needed_mod_id[i] == mod_id) {
            const uint64_t soff = plan->needed_str_off[i];
            if (soff < plan->strsz && plan->strtab_off + soff < elf_len) {
                const char *src = (const char *)(elf + plan->strtab_off + soff);
                size_t      k   = 0u;
                const size_t lim = (size_t)(elf_len - (plan->strtab_off + soff));
                while (k < 63u && k < lim && src[k] != '\0') {
                    out[k] = src[k];
                    k++;
                }
                out[k] = '\0';
                /* Convert ".prx" -> ".sprx" safely when buffer permits */
                if (k >= 4u && k + 1u < 64u && strcmp(out + k - 4u, ".prx") == 0) {
                    memcpy(out + k - 4u, ".sprx", 6u);
                }
            }
            return;
        }
    }
}

static int apply_rela_table(const uint8_t           *elf,
                            size_t                   elf_len,
                            const OptiElfModulePlan *plan,
                            uint64_t                 table_off,
                            uint64_t                 table_sz,
                            uint64_t                 load_base,
                            OptiElfResolveImportFn   resolve_fn,
                            void                    *resolve_ctx,
                            uint8_t                 *img_out,
                            OptiElfRelocReport      *rep) {
    size_t n;
    size_t i;

    if (table_off == 0u || table_sz == 0u) {
        return 0;
    }
    if (table_off > elf_len || table_sz > elf_len - table_off) {
        return -1;
    }
    n = (size_t)(table_sz / sizeof(OptiElf64Rela));

    for (i = 0u; i < n; ++i) {
        OptiElf64Rela r;
        uint32_t      rtype;
        uint32_t      symidx;
        uint64_t      dst_off;

        memcpy(&r, elf + table_off + i * sizeof(r), sizeof(r));
        rtype  = (uint32_t)(r.r_info & 0xFFFFFFFFu);
        symidx = (uint32_t)(r.r_info >> 32);

        if (r.r_offset < plan->lo_va) {
            return -2;
        }
        dst_off = r.r_offset - plan->lo_va;
        if (dst_off + 8u > plan->total_size) {
            return -2;
        }

        if (rtype == OPTI_R_X86_64_RELATIVE) {
            const uint64_t val = load_base + (uint64_t)((int64_t)r.r_addend - (int64_t)plan->lo_va);
            memcpy(img_out + dst_off, &val, 8u);
            rep->relatives_applied++;
            continue;
        }

        if (rtype == OPTI_R_X86_64_GLOB_DAT ||
            rtype == OPTI_R_X86_64_JUMP_SLOT ||
            rtype == OPTI_R_X86_64_64) {
            OptiElf64Sym   sym;
            const uint64_t soff = plan->symtab_off + (uint64_t)symidx * sizeof(OptiElf64Sym);
            if (plan->symtab_off == 0u || soff + sizeof(sym) > elf_len) {
                rep->imports_failed++;
                continue;
            }
            memcpy(&sym, elf + soff, sizeof(sym));

            if (sym.st_shndx != 0u) {
                const uint64_t val =
                    (uint64_t)((int64_t)(load_base + (sym.st_value - plan->lo_va)) + r.r_addend);
                memcpy(img_out + dst_off, &val, 8u);
                rep->locals_applied++;
                continue;
            }

            {
                const int   is_weak = ((sym.st_info >> 4) == OPTI_STB_WEAK);
                char        raw_name[96];
                char        nid[32];
                char        soname[64];
                uint64_t    resolved = 0u;
                int         ok       = -1;

                raw_name[0] = '\0';
                nid[0]      = '\0';
                soname[0]   = '\0';

                if (plan->strtab_off != 0u && sym.st_name < plan->strsz &&
                    plan->strtab_off + sym.st_name < elf_len) {
                    const char  *s   = (const char *)(elf + plan->strtab_off + sym.st_name);
                    const size_t lim = (size_t)(elf_len - (plan->strtab_off + sym.st_name));
                    size_t       k   = 0u;
                    while (k + 1u < sizeof(raw_name) && k < lim && s[k] != '\0') {
                        raw_name[k] = s[k];
                        k++;
                    }
                    raw_name[k] = '\0';
                }

                /* Decode Sony SCE mangled symbol "NID#libID#modID" if present */
                {
                    const char *h1 = strchr(raw_name, '#');
                    const char *h2 = h1 ? strchr(h1 + 1, '#') : NULL;
                    if (h1 && h2) {
                        size_t nlen = (size_t)(h1 - raw_name);
                        int    mid;
                        if (nlen >= sizeof(nid)) {
                            nlen = sizeof(nid) - 1u;
                        }
                        memcpy(nid, raw_name, nlen);
                        nid[nlen] = '\0';
                        mid = opti_elf_decode_sce_id(h2 + 1);
                        if (mid >= 1) {
                            find_needed_soname(elf, elf_len, plan, mid, soname);
                        }
                    } else {
                        strncpy(nid, raw_name, sizeof(nid) - 1u);
                        nid[sizeof(nid) - 1u] = '\0';
                    }
                }

                if (resolve_fn &&
                    resolve_fn(resolve_ctx, soname, nid, raw_name, &resolved) == 0 &&
                    resolved != 0u) {
                    ok = 0;
                }

                if (ok == 0) {
                    const uint64_t val = (uint64_t)((int64_t)resolved + r.r_addend);
                    memcpy(img_out + dst_off, &val, 8u);
                    rep->imports_resolved++;
                } else if (is_weak) {
                    const uint64_t zero = 0u;
                    memcpy(img_out + dst_off, &zero, 8u);
                    rep->weak_zeroed++;
                } else {
                    rep->imports_failed++;
                }
            }
        }
    }

    return 0;
}

int opti_elf_assemble_and_relocate(const uint8_t           *elf,
                                   size_t                   elf_len,
                                   const OptiElfModulePlan *plan,
                                   uint64_t                 load_base,
                                   OptiElfResolveImportFn   resolve_fn,
                                   void                    *resolve_ctx,
                                   uint8_t                 *img_out,
                                   size_t                   img_cap,
                                   OptiElfRelocReport      *rep_out) {
    OptiElf64Ehdr      eh;
    OptiElfRelocReport rep;
    uint16_t           k;

    if (!elf || !plan || !img_out || img_cap < plan->total_size || elf_len < sizeof(eh)) {
        return -1;
    }
    memset(&rep, 0, sizeof(rep));
    memset(img_out, 0, (size_t)plan->total_size);
    memcpy(&eh, elf, sizeof(eh));

    for (k = 0u; k < eh.e_phnum; ++k) {
        OptiElf64Phdr ph;
        const size_t  poff = (size_t)eh.e_phoff + (size_t)k * eh.e_phentsize;
        memcpy(&ph, elf + poff, sizeof(ph));
        if (ph.p_type == OPTI_PT_LOAD && ph.p_filesz > 0u) {
            const uint64_t dst = ph.p_vaddr - plan->lo_va;
            if (dst + ph.p_filesz > plan->total_size) {
                return -2;
            }
            memcpy(img_out + dst, elf + ph.p_offset, (size_t)ph.p_filesz);
        }
    }

    if (apply_rela_table(elf, elf_len, plan, plan->rela_off, plan->relasz,
                         load_base, resolve_fn, resolve_ctx, img_out, &rep) != 0 ||
        apply_rela_table(elf, elf_len, plan, plan->jmprel_off, plan->pltrelsz,
                         load_base, resolve_fn, resolve_ctx, img_out, &rep) != 0) {
        if (rep_out) {
            *rep_out = rep;
        }
        return -3;
    }

    rep.fnv1a_checksum = opti_fnv1a64(img_out, (size_t)plan->total_size);
    if (rep_out) {
        *rep_out = rep;
    }
    return rep.imports_failed == 0u ? 0 : -4;
}

/* =========================================================================
 * 3. Clean-Room RFC 1951 Raw Deflate Inflater & Embedded Module Blob Lookup
 * ========================================================================= */
#define OPTI_INF_FAST_BITS 9u
#define OPTI_INF_FAST_SIZE (1u << OPTI_INF_FAST_BITS)
#define OPTI_INF_FAST_MASK (OPTI_INF_FAST_SIZE - 1u)

typedef struct OptiInfBits {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint64_t       buf;
    uint32_t       cnt;
} OptiInfBits;

typedef struct OptiInfHuff {
    uint16_t count[16];
    uint16_t sym[288];
    uint32_t fast[OPTI_INF_FAST_SIZE];
} OptiInfHuff;

static uint32_t inf_rev_bits(uint32_t v, uint32_t bits) {
    uint32_t r = 0u;
    uint32_t i;
    for (i = 0u; i < bits; ++i) {
        r = (r << 1u) | (v & 1u);
        v >>= 1u;
    }
    return r;
}

static void inf_refill(OptiInfBits *bs, uint32_t need) {
    while (bs->cnt < need && bs->pos < bs->len) {
        bs->buf |= (uint64_t)bs->src[bs->pos++] << bs->cnt;
        bs->cnt += 8u;
    }
}

static int inf_read_bits(OptiInfBits *bs, uint32_t n, uint32_t *out) {
    if (n == 0u) {
        *out = 0u;
        return 0;
    }
    inf_refill(bs, n);
    if (bs->cnt < n) {
        return -1;
    }
    *out = (uint32_t)(bs->buf & ((UINT64_C(1) << n) - 1u));
    bs->buf >>= n;
    bs->cnt  -= n;
    return 0;
}

static int inf_build_huff(OptiInfHuff *h, const uint8_t *lengths, uint32_t n_syms, int allow_incomplete) {
    uint16_t offs[16];
    uint32_t next_code[16];
    uint32_t code = 0u;
    int32_t  left = 1;
    uint32_t l;
    uint32_t s;

    if (!h || !lengths || n_syms == 0u || n_syms > 288u) {
        return -1;
    }
    memset(h, 0, sizeof(*h));
    for (s = 0u; s < n_syms; ++s) {
        if (lengths[s] > 15u) {
            return -1;
        }
        if (lengths[s] > 0u) {
            h->count[lengths[s]]++;
        }
    }
    for (l = 1u; l <= 15u; ++l) {
        left <<= 1;
        left -= (int32_t)h->count[l];
        if (left < 0) {
            return -1; /* Over-subscribed Huffman tree */
        }
    }
    if (left > 0 && !allow_incomplete) {
        /* RFC 1951 permits incomplete trees with <= 1 code (length 1) */
        if (n_syms > 1u && !(h->count[1] <= 1u && left == (1 << 15) - (int32_t)h->count[1] * (1 << 14))) {
            return -1;
        }
    }

    offs[0]      = 0u;
    offs[1]      = 0u;
    next_code[0] = 0u;
    for (l = 1u; l <= 15u; ++l) {
        next_code[l] = code;
        code = (code + (uint32_t)h->count[l]) << 1u;
        if (l < 15u) {
            offs[l + 1u] = (uint16_t)(offs[l] + h->count[l]);
        }
    }

    for (s = 0u; s < n_syms; ++s) {
        const uint32_t bl = lengths[s];
        if (bl == 0u) {
            continue;
        }
        h->sym[offs[bl]++] = (uint16_t)s;
        if (bl <= OPTI_INF_FAST_BITS) {
            const uint32_t c    = next_code[bl]++;
            const uint32_t rc   = inf_rev_bits(c, bl);
            const uint32_t step = 1u << bl;
            const uint32_t ent  = s | (bl << 16u);
            uint32_t       idx;
            for (idx = rc; idx < OPTI_INF_FAST_SIZE; idx += step) {
                h->fast[idx] = ent;
            }
        }
    }
    return 0;
}

static int inf_decode_sym(OptiInfBits *bs, const OptiInfHuff *h, uint32_t *sym_out) {
    uint32_t entry;
    uint32_t flen;
    uint32_t code = 0u;
    uint32_t first = 0u;
    uint32_t idx = 0u;
    uint32_t l;

    inf_refill(bs, 15u);
    entry = h->fast[bs->buf & OPTI_INF_FAST_MASK];
    flen  = entry >> 16u;
    if (flen > 0u && flen <= bs->cnt) {
        bs->buf >>= flen;
        bs->cnt  -= flen;
        *sym_out  = entry & 0xFFFFu;
        return 0;
    }

    for (l = 1u; l <= 15u; ++l) {
        if (bs->cnt == 0u) {
            if (bs->pos >= bs->len) {
                return -1;
            }
            bs->buf = (uint64_t)bs->src[bs->pos++];
            bs->cnt = 8u;
        }
        code |= (uint32_t)(bs->buf & 1u);
        bs->buf >>= 1u;
        bs->cnt  -= 1u;
        if (code < first + (uint32_t)h->count[l]) {
            *sym_out = (uint32_t)h->sym[idx + (code - first)];
            return 0;
        }
        idx   += (uint32_t)h->count[l];
        first  = (first + (uint32_t)h->count[l]) << 1u;
        code <<= 1u;
    }
    return -1;
}

int opti_inflate_raw(const uint8_t *src,
                     size_t         src_len,
                     uint8_t       *dst,
                     size_t         dst_cap,
                     size_t        *out_len) {
    static const uint16_t k_len_base[29] = {
        3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 13u, 15u, 17u, 19u, 23u, 27u, 31u,
        35u, 43u, 51u, 59u, 67u, 83u, 99u, 115u, 131u, 163u, 195u, 227u, 258u
    };
    static const uint8_t k_len_extra[29] = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 2u, 2u, 2u, 2u,
        3u, 3u, 3u, 3u, 4u, 4u, 4u, 4u, 5u, 5u, 5u, 5u, 0u
    };
    static const uint16_t k_dist_base[30] = {
        1u, 2u, 3u, 4u, 5u, 7u, 9u, 13u, 17u, 25u, 33u, 49u, 65u, 97u, 129u, 193u,
        257u, 385u, 513u, 769u, 1025u, 1537u, 2049u, 3073u, 4097u, 6145u,
        8193u, 12289u, 16385u, 24577u
    };
    static const uint8_t k_dist_extra[30] = {
        0u, 0u, 0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 5u, 6u, 6u,
        7u, 7u, 8u, 8u, 9u, 9u, 10u, 10u, 11u, 11u, 12u, 12u, 13u, 13u
    };
    static const uint8_t k_cl_order[19] = {
        16u, 17u, 18u, 0u, 8u, 7u, 9u, 6u, 10u, 5u, 11u, 4u, 12u, 3u, 13u, 2u, 14u, 1u, 15u
    };
    OptiInfBits  bs;
    OptiInfHuff *huffs;
    OptiInfHuff *hlit_t;
    OptiInfHuff *hdist_t;
    OptiInfHuff *hcl_t;
    size_t       out_pos = 0u;
    uint32_t     bfinal  = 0u;
    int          rc      = 0;

    if (!src || src_len == 0u || (!dst && dst_cap > 0u) || !out_len) {
        return -1;
    }
    *out_len = 0u;

    huffs = (OptiInfHuff *)malloc(3u * sizeof(OptiInfHuff));
    if (!huffs) {
        return -2;
    }
    hlit_t  = &huffs[0];
    hdist_t = &huffs[1];
    hcl_t   = &huffs[2];

    memset(&bs, 0, sizeof(bs));
    bs.src = src;
    bs.len = src_len;

    while (!bfinal) {
        uint32_t btype = 0u;
        if (inf_read_bits(&bs, 1u, &bfinal) != 0 ||
            inf_read_bits(&bs, 2u, &btype) != 0) {
            rc = -3;
            break;
        }

        if (btype == 0u) {
            /* Stored (uncompressed) block */
            uint32_t drop = bs.cnt & 7u;
            uint32_t blen = 0u;
            uint32_t nlen = 0u;
            bs.buf >>= drop;
            bs.cnt  -= drop;
            if (inf_read_bits(&bs, 16u, &blen) != 0 ||
                inf_read_bits(&bs, 16u, &nlen) != 0 ||
                ((blen ^ 0xFFFFu) & 0xFFFFu) != nlen) {
                rc = -4;
                break;
            }
            if (out_pos + (size_t)blen > dst_cap) {
                rc = -5;
                break;
            }
            while (blen > 0u && bs.cnt >= 8u) {
                dst[out_pos++] = (uint8_t)(bs.buf & 0xFFu);
                bs.buf >>= 8u;
                bs.cnt  -= 8u;
                blen--;
            }
            if (blen > 0u) {
                if (bs.pos + (size_t)blen > bs.len) {
                    rc = -6;
                    break;
                }
                memcpy(dst + out_pos, bs.src + bs.pos, (size_t)blen);
                bs.pos  += (size_t)blen;
                out_pos += (size_t)blen;
            }
            continue;
        }

        if (btype == 1u) {
            /* Fixed Huffman block */
            uint8_t lens[288];
            uint32_t i;
            for (i = 0u;   i < 144u; ++i) { lens[i] = 8u; }
            for (i = 144u; i < 256u; ++i) { lens[i] = 9u; }
            for (i = 256u; i < 280u; ++i) { lens[i] = 7u; }
            for (i = 280u; i < 288u; ++i) { lens[i] = 8u; }
            if (inf_build_huff(hlit_t, lens, 288u, 0) != 0) {
                rc = -7;
                break;
            }
            for (i = 0u; i < 32u; ++i) { lens[i] = 5u; }
            if (inf_build_huff(hdist_t, lens, 32u, 0) != 0) {
                rc = -7;
                break;
            }
        } else if (btype == 2u) {
            /* Dynamic Huffman block */
            uint32_t hlit_r = 0u, hdist_r = 0u, hclen_r = 0u;
            uint32_t hlit, hdist, hclen, total, i;
            uint8_t  cl_lens[19];
            uint8_t  all_lens[320];

            if (inf_read_bits(&bs, 5u, &hlit_r) != 0 ||
                inf_read_bits(&bs, 5u, &hdist_r) != 0 ||
                inf_read_bits(&bs, 4u, &hclen_r) != 0) {
                rc = -8;
                break;
            }
            hlit  = hlit_r + 257u;
            hdist = hdist_r + 1u;
            hclen = hclen_r + 4u;
            if (hlit > 286u || hdist > 30u || hclen > 19u) {
                rc = -8;
                break;
            }
            memset(cl_lens, 0, sizeof(cl_lens));
            for (i = 0u; i < hclen; ++i) {
                uint32_t v = 0u;
                if (inf_read_bits(&bs, 3u, &v) != 0) {
                    rc = -8;
                    break;
                }
                cl_lens[k_cl_order[i]] = (uint8_t)v;
            }
            if (rc != 0 || inf_build_huff(hcl_t, cl_lens, 19u, 1) != 0) {
                rc = -9;
                break;
            }

            total = hlit + hdist;
            memset(all_lens, 0, sizeof(all_lens));
            i = 0u;
            while (i < total) {
                uint32_t sym = 0u;
                uint32_t extra = 0u;
                uint32_t rep;
                uint8_t  val;
                if (inf_decode_sym(&bs, hcl_t, &sym) != 0) {
                    rc = -10;
                    break;
                }
                if (sym < 16u) {
                    all_lens[i++] = (uint8_t)sym;
                } else if (sym == 16u) {
                    if (i == 0u || inf_read_bits(&bs, 2u, &extra) != 0) {
                        rc = -10;
                        break;
                    }
                    rep = 3u + extra;
                    val = all_lens[i - 1u];
                    if (i + rep > total) {
                        rc = -10;
                        break;
                    }
                    while (rep-- > 0u) {
                        all_lens[i++] = val;
                    }
                } else if (sym == 17u) {
                    if (inf_read_bits(&bs, 3u, &extra) != 0) {
                        rc = -10;
                        break;
                    }
                    rep = 3u + extra;
                    if (i + rep > total) {
                        rc = -10;
                        break;
                    }
                    while (rep-- > 0u) {
                        all_lens[i++] = 0u;
                    }
                } else if (sym == 18u) {
                    if (inf_read_bits(&bs, 7u, &extra) != 0) {
                        rc = -10;
                        break;
                    }
                    rep = 11u + extra;
                    if (i + rep > total) {
                        rc = -10;
                        break;
                    }
                    while (rep-- > 0u) {
                        all_lens[i++] = 0u;
                    }
                } else {
                    rc = -10;
                    break;
                }
            }
            if (rc != 0 || all_lens[256] == 0u ||
                inf_build_huff(hlit_t, all_lens, hlit, 0) != 0 ||
                inf_build_huff(hdist_t, all_lens + hlit, hdist, 1) != 0) {
                rc = -11;
                break;
            }
        } else {
            rc = -12; /* Reserved block type 3 */
            break;
        }

        /* Huffman + LZ77 decode loop */
        for (;;) {
            uint32_t sym = 0u;
            if (inf_decode_sym(&bs, hlit_t, &sym) != 0) {
                rc = -13;
                break;
            }
            if (sym < 256u) {
                if (out_pos >= dst_cap) {
                    rc = -14;
                    break;
                }
                dst[out_pos++] = (uint8_t)sym;
            } else if (sym == 256u) {
                break;
            } else if (sym <= 285u) {
                const uint32_t lidx = sym - 257u;
                uint32_t       lex  = 0u;
                uint32_t       dsym = 0u;
                uint32_t       dex  = 0u;
                uint32_t       mlen;
                uint32_t       dist;
                size_t         src_off;

                if (inf_read_bits(&bs, k_len_extra[lidx], &lex) != 0 ||
                    inf_decode_sym(&bs, hdist_t, &dsym) != 0 ||
                    dsym >= 30u ||
                    inf_read_bits(&bs, k_dist_extra[dsym], &dex) != 0) {
                    rc = -15;
                    break;
                }
                mlen = (uint32_t)k_len_base[lidx] + lex;
                dist = (uint32_t)k_dist_base[dsym] + dex;
                if (dist == 0u || (size_t)dist > out_pos || out_pos + (size_t)mlen > dst_cap) {
                    rc = -16;
                    break;
                }
                src_off = out_pos - (size_t)dist;
                while (mlen-- > 0u) {
                    dst[out_pos++] = dst[src_off++];
                }
            } else {
                rc = -17;
                break;
            }
        }
        if (rc != 0) {
            break;
        }
    }

    free(huffs);
    if (rc == 0) {
        *out_len = out_pos;
    }
    return rc;
}

int opti_injector_decode_module_blob(const uint8_t  *blob,
                                     size_t          blob_len,
                                     const uint8_t **data_out,
                                     size_t         *size_out,
                                     int            *must_free_out) {
    static const uint8_t k_p5mz_magic[8] = { 'P', '5', 'M', 'Z', 1u, 0u, 0u, 0u };
    static const uint8_t k_elf_magic[4]  = { 0x7Fu, 'E', 'L', 'F' };

    if (!blob || blob_len <= OPTI_MOD_P5MZ_HDR_BYTES || !data_out || !size_out || !must_free_out) {
        return -1;
    }
    *data_out      = NULL;
    *size_out      = 0u;
    *must_free_out = 0;

    /* Compressed P5MZ container: [8B magic+ver | 4B raw_size | 4B comp_size | 8B raw_fnv1a64 | raw deflate] */
    if (memcmp(blob, k_p5mz_magic, 8u) == 0) {
        uint32_t raw_size  = 0u;
        uint32_t comp_size = 0u;
        uint64_t raw_hash  = 0u;
        uint8_t *raw_buf   = NULL;
        size_t   dec_len   = 0u;

        memcpy(&raw_size,  blob + 8u,  4u);
        memcpy(&comp_size, blob + 12u, 4u);
        memcpy(&raw_hash,  blob + 16u, 8u);

        if (raw_size <= 64u || (uint64_t)raw_size > OPTI_MOD_MAX_SPAN ||
            comp_size == 0u || (size_t)comp_size > blob_len - OPTI_MOD_P5MZ_HDR_BYTES) {
            return -2;
        }
        raw_buf = (uint8_t *)malloc((size_t)raw_size);
        if (!raw_buf) {
            return -3;
        }
        if (opti_inflate_raw(blob + OPTI_MOD_P5MZ_HDR_BYTES,
                             (size_t)comp_size,
                             raw_buf,
                             (size_t)raw_size,
                             &dec_len) != 0 ||
            dec_len != (size_t)raw_size ||
            opti_fnv1a64(raw_buf, dec_len) != raw_hash ||
            memcmp(raw_buf, k_elf_magic, 4u) != 0) {
            free(raw_buf);
            return -4;
        }
        *data_out      = raw_buf;
        *size_out      = dec_len;
        *must_free_out = 1;
        return 0;
    }

    /* Raw uncompressed ELF64 passthrough */
    if (blob_len >= 64u && memcmp(blob, k_elf_magic, 4u) == 0) {
        *data_out      = blob;
        *size_out      = blob_len;
        *must_free_out = 0;
        return 0;
    }

    return -5;
}

int opti_injector_get_embedded_module(const char     *data_dir,
                                      const uint8_t **data_out,
                                      size_t         *size_out,
                                      int            *must_free_out) {
    if (!data_out || !size_out || !must_free_out) {
        return -1;
    }
    *data_out      = NULL;
    *size_out      = 0u;
    *must_free_out = 0;

    /* 1. Optional disk override (<data_dir>/prism5_module.elf) for rapid dev testing */
    if (data_dir && data_dir[0]) {
        char  path[576];
        FILE *f;
        if (snprintf(path, sizeof(path), "%.512s/prism5_module.elf", data_dir) < (int)sizeof(path)) {
            f = fopen(path, "rb");
            if (f) {
                long sz = 0;
                if (fseek(f, 0, SEEK_END) == 0) {
                    sz = ftell(f);
                }
                if (sz > 64 && (uint64_t)sz <= OPTI_MOD_MAX_SPAN && fseek(f, 0, SEEK_SET) == 0) {
                    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
                    if (buf && fread(buf, 1u, (size_t)sz, f) == (size_t)sz) {
                        const uint8_t *dec_ptr  = NULL;
                        size_t         dec_len  = 0u;
                        int            dec_free = 0;
                        fclose(f);
                        if (opti_injector_decode_module_blob(buf, (size_t)sz,
                                                             &dec_ptr, &dec_len, &dec_free) == 0) {
                            if (dec_free) {
                                free(buf);
                            }
                            *data_out      = dec_ptr;
                            *size_out      = dec_len;
                            *must_free_out = 1;
                            return 0;
                        }
                        free(buf);
                        return -1;
                    }
                    free(buf);
                }
                fclose(f);
            }
        }
    }

#ifdef OPTI_HAVE_EMBEDDED_MODULE
    {
        const uintptr_t s = (uintptr_t)g_prism5_module_blob_start;
        const uintptr_t e = (uintptr_t)g_prism5_module_blob_end;
        if (e > s) {
            return opti_injector_decode_module_blob(g_prism5_module_blob_start,
                                                    (size_t)(e - s),
                                                    data_out,
                                                    size_out,
                                                    must_free_out);
        }
    }
#endif

    return -1;
}

/* =========================================================================
 * 4. Position-Independent x86-64 Handoff Struct & Stub Emitters
 * ========================================================================= */
_Static_assert(sizeof(OptiInjectHandoff) == 768u, "OptiInjectHandoff must stay 768 bytes");
_Static_assert(offsetof(OptiInjectHandoff, fallback_errno) == 4u, "fallback_errno must be at +0x04");
_Static_assert(offsetof(OptiInjectHandoff, fn_get_dmem_size) <= 0x7Fu, "hot handoff fields must fit disp8");
_Static_assert(offsetof(OptiInjectHandoff, fn_release_direct) == 0xE0u, "fn_release_direct must be at +0xE0");
_Static_assert(offsetof(OptiInjectHandoff, orig_flip_va) == 0xE8u, "orig_flip_va must be at +0xE8");
_Static_assert(offsetof(OptiInjectHandoff, boot_va) == 0x2F8u, "boot_va must be at +0x2F8");
_Static_assert(sizeof(OptiModuleBootstrap) <= 0x4000u,
               "OptiModuleBootstrap must fit inside 16 KiB sandbox handoff slot");
_Static_assert(sizeof(OptiSharedState) <= 0x1C000u,
               "OptiSharedState must fit inside 112 KiB sandbox shadow SHM slot");

#define OPTI_SANDBOX_BOOT_SLOT_BYTES UINT64_C(0x4000)
#define OPTI_SANDBOX_TAIL_BYTES      UINT64_C(0x20000)

typedef struct OptiAsmBuf {
    uint8_t *p;
    size_t   len;
    size_t   cap;
    int      overflow;
} OptiAsmBuf;

static void ab_u8(OptiAsmBuf *b, uint8_t v) {
    if (b->len + 1u > b->cap) { b->overflow = 1; return; }
    b->p[b->len++] = v;
}
static void ab_u32(OptiAsmBuf *b, uint32_t v) {
    if (b->len + 4u > b->cap) { b->overflow = 1; return; }
    memcpy(b->p + b->len, &v, 4u);
    b->len += 4u;
}
static void ab_u64(OptiAsmBuf *b, uint64_t v) {
    if (b->len + 8u > b->cap) { b->overflow = 1; return; }
    memcpy(b->p + b->len, &v, 8u);
    b->len += 8u;
}
static void ab_patch_rel32(OptiAsmBuf *b, size_t disp_pos, size_t target_pos) {
    int32_t rel;
    if (b->overflow || disp_pos + 4u > b->len) {
        b->overflow = 1;
        return;
    }
    rel = (int32_t)((intptr_t)target_pos - (intptr_t)(disp_pos + 4u));
    memcpy(b->p + disp_pos, &rel, 4u);
}
static void ab_patch_rel8(OptiAsmBuf *b, size_t disp_pos, size_t target_pos) {
    intptr_t diff;
    if (b->overflow || disp_pos + 1u > b->len) {
        b->overflow = 1;
        return;
    }
    diff = (intptr_t)target_pos - (intptr_t)(disp_pos + 1u);
    if (diff < -128 || diff > 127) {
        b->overflow = 1;
        return;
    }
    b->p[disp_pos] = (uint8_t)(int8_t)diff;
}

/* mov r64, qword ptr [rbx + disp] (uses compact disp8 when disp <= 0x7F) */
static void ab_load_rbx(OptiAsmBuf *b, uint8_t reg, uint32_t disp) {
    ab_u8(b, (reg >= 8u) ? 0x4Cu : 0x48u);
    ab_u8(b, 0x8Bu);
    if (disp <= 0x7Fu) {
        ab_u8(b, (uint8_t)(0x43u | ((reg & 7u) << 3)));
        ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, (uint8_t)(0x83u | ((reg & 7u) << 3)));
        ab_u32(b, disp);
    }
}
/* mov qword ptr [rbx + disp], r64 */
static void ab_store_rbx(OptiAsmBuf *b, uint32_t disp, uint8_t reg) {
    ab_u8(b, (reg >= 8u) ? 0x4Cu : 0x48u);
    ab_u8(b, 0x89u);
    if (disp <= 0x7Fu) {
        ab_u8(b, (uint8_t)(0x43u | ((reg & 7u) << 3)));
        ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, (uint8_t)(0x83u | ((reg & 7u) << 3)));
        ab_u32(b, disp);
    }
}
/* mov qword ptr [rbx + disp], sign_ext(imm32) */
static void ab_store_rbx_imm(OptiAsmBuf *b, uint32_t disp, uint32_t imm) {
    ab_u8(b, 0x48u); ab_u8(b, 0xC7u);
    if (disp <= 0x7Fu) {
        ab_u8(b, 0x43u); ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, 0x83u); ab_u32(b, disp);
    }
    ab_u32(b, imm);
}
/* mov dword ptr [rbx + disp], r32 */
static void ab_store_rbx_u32(OptiAsmBuf *b, uint32_t disp, uint8_t reg) {
    if (reg >= 8u) {
        ab_u8(b, 0x44u);
    }
    ab_u8(b, 0x89u);
    if (disp <= 0x7Fu) {
        ab_u8(b, (uint8_t)(0x43u | ((reg & 7u) << 3)));
        ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, (uint8_t)(0x83u | ((reg & 7u) << 3)));
        ab_u32(b, disp);
    }
}
/* mov dword ptr [rbx + disp], imm32 */
static void ab_store_rbx_u32_imm(OptiAsmBuf *b, uint32_t disp, uint32_t imm) {
    ab_u8(b, 0xC7u);
    if (disp <= 0x7Fu) {
        ab_u8(b, 0x43u); ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, 0x83u); ab_u32(b, disp);
    }
    ab_u32(b, imm);
}
/* lea r64, [rbx + disp] */
static void ab_lea_rbx(OptiAsmBuf *b, uint8_t reg, uint32_t disp) {
    ab_u8(b, (reg >= 8u) ? 0x4Cu : 0x48u);
    ab_u8(b, 0x8Du);
    if (disp <= 0x7Fu) {
        ab_u8(b, (uint8_t)(0x43u | ((reg & 7u) << 3)));
        ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, (uint8_t)(0x83u | ((reg & 7u) << 3)));
        ab_u32(b, disp);
    }
}
/* call qword ptr [rbx + disp] */
static void ab_call_rbx(OptiAsmBuf *b, uint32_t disp) {
    ab_u8(b, 0xFFu);
    if (disp <= 0x7Fu) {
        ab_u8(b, 0x53u); ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, 0x93u); ab_u32(b, disp);
    }
}
/* cmp qword ptr [rbx + disp], 0 */
static void ab_cmp_rbx_zero(OptiAsmBuf *b, uint32_t disp) {
    ab_u8(b, 0x48u); ab_u8(b, 0x83u);
    if (disp <= 0x7Fu) {
        ab_u8(b, 0x7Bu); ab_u8(b, (uint8_t)disp);
    } else {
        ab_u8(b, 0xBBu); ab_u32(b, disp);
    }
    ab_u8(b, 0x00u);
}

size_t opti_inject_emit_flip_hook(uint8_t *buf,
                                  size_t   cap,
                                  uint64_t handoff_va,
                                  uint64_t thread_stub_va) {
    OptiAsmBuf b;
    size_t     jnz_skip;
    size_t     jz_skip;
    size_t     lbl_skip;

    if (!buf || cap < 128u || handoff_va == 0u || thread_stub_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Preserve SysV arg registers + align stack to 16 bytes */
    ab_u8(&b, 0x57u);                         /* push rdi */
    ab_u8(&b, 0x56u);                         /* push rsi */
    ab_u8(&b, 0x52u);                         /* push rdx */
    ab_u8(&b, 0x51u);                         /* push rcx */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x50u);       /* push r8  */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x51u);       /* push r9  */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xECu); ab_u8(&b, 0x08u); /* sub rsp, 8 */

    /* r10 = handoff_va; atomic cmpxchg h->spawned (0 -> 1) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, handoff_va);             /* movabs r10, imm64 */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax */
    ab_u8(&b, 0xB9u); ab_u32(&b, 1u);                                       /* mov ecx, 1 */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0x0Fu); ab_u8(&b, 0xB1u);
    ab_u8(&b, 0x8Au); ab_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, spawned));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); jnz_skip = b.len; ab_u32(&b, 0u);   /* jnz .skip */

    /* r9 = h->fn_pthread_create; test r9, r9; jz .skip */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x8Au);
    ab_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_pthread_create));
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x85u); ab_u8(&b, 0xC9u);
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); jz_skip = b.len; ab_u32(&b, 0u);

    /* scePthreadCreate(&h->tid, NULL, thread_stub_va, handoff_va, h->thread_name) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x8Du); ab_u8(&b, 0xBAu);
    ab_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, tid));                 /* lea rdi, [r10+tid] */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xF6u);                                     /* xor esi, esi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xBAu); ab_u64(&b, thread_stub_va);         /* movabs rdx, stub */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD1u);                   /* mov rcx, r10 */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x8Du); ab_u8(&b, 0x82u);
    ab_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, thread_name));         /* lea r8, [r10+name] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xD1u);                   /* call r9 */

    lbl_skip = b.len;
    ab_patch_rel32(&b, jnz_skip, lbl_skip);
    ab_patch_rel32(&b, jz_skip, lbl_skip);

    /* Restore registers and tail-jump indirectly via h->orig_flip_va so slots[0] stays immutable */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x08u); /* add rsp, 8 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x59u);       /* pop r9  */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x58u);       /* pop r8  */
    ab_u8(&b, 0x59u);                         /* pop rcx */
    ab_u8(&b, 0x5Au);                         /* pop rdx */
    ab_u8(&b, 0x5Eu);                         /* pop rsi */
    ab_u8(&b, 0x5Fu);                         /* pop rdi */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xBBu); ab_u64(&b, handoff_va);             /* movabs r11, handoff_va */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xA3u);
    ab_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, orig_flip_va));        /* jmp qword [r11+0xE8] */

    return b.overflow ? 0u : b.len;
}

size_t opti_inject_emit_loader_thread(uint8_t *buf, size_t cap) {
    OptiAsmBuf b;
    size_t     j_no_get_dm, j_bad_get_dm, lbl_after_get_dm;
    size_t     j_no_flex, j_flex_fail, j_flex_null, j_flex_neg, j_flex_ok;
    size_t     lbl_try_dm, j_no_alloc_dm, j_no_map_dm;
    size_t     lbl_dm_loop, j_dm_exhausted, j_arc0_ok, j_arc_fail, lbl_dm_alloc_ok;
    size_t     j_mrc_fail, j_dm_null, j_dm_neg, j_dm_ok;
    size_t     lbl_dm_map_fail, j_no_rel_dm;
    size_t     lbl_dm_retry, j_no_retry_usleep;
    size_t     lbl_try_mmap, j_no_mmap, j_mmap_zero, j_mmap_neg;
    size_t     lbl_alloc_ok;
    size_t     lbl_wait_img, j_img_ready, j_abort1;
    size_t     j_open_fail;
    size_t     lbl_read_loop, j_read_done, j_read_err;
    size_t     j_short_read;
    size_t     lbl_fnv_loop, j_fnv_done;
    size_t     lbl_wait_exec, j_exec_ready, j_abort2;
    size_t     j_no_init, lbl_init_loop, j_init_done, j_init_skip;
    size_t     j_have_boot_va;
    size_t     lbl_done;

    if (!buf || cap < 768u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Prologue: 6 callee-saved pushes + sub rsp, 24 -> 16-byte aligned RSP.
     * Local slots: [rsp+0] = int64_t phys, [rsp+8] = void *mapped_va. */
    ab_u8(&b, 0x55u);                         /* push rbp */
    ab_u8(&b, 0x53u);                         /* push rbx */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x54u);       /* push r12 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x55u);       /* push r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x56u);       /* push r14 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x57u);       /* push r15 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xECu); ab_u8(&b, 0x18u); /* sub rsp, 24 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xFBu);                   /* mov rbx, rdi */

    /* 1.0 Query true Direct Memory ceiling inside the target game process via direct unhooked
     * libkernel sceKernelGetDirectMemorySize(), so FW 7.61 (12888 MiB), PS5 Pro (13.3+ GiB),
     * and early-diet reserved top slices are always reachable if Direct Memory fallback runs. */
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_get_dmem_size));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_get_dm = b.len; ab_u32(&b, 0u);
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_get_dmem_size));
    ab_u8(&b, 0x48u); ab_u8(&b, 0x3Du); ab_u32(&b, 0x40000000u);            /* cmp rax, 1 GiB */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Cu); j_bad_get_dm = b.len; ab_u32(&b, 0u); /* jl .after_get_dm */
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, dms_end), 0u);   /* [rbx+dms_end] = rax */
    lbl_after_get_dm = b.len;
    ab_patch_rel32(&b, j_no_get_dm, lbl_after_get_dm);
    ab_patch_rel32(&b, j_bad_get_dm, lbl_after_get_dm);

    /* 1a. Try native PS5 Flexible Memory FIRST (separate CPU pool from Direct Memory; module
     * image is pure CPU code+data, so keeping it out of Direct Memory protects scarce Base PS5
     * DMEM on tight titles like Horizon Forbidden West, Avatar, and Baldur's Gate 3):
     *   mapped_va = 0;
     *   rc = sceKernelMapFlexibleMemory(&mapped_va, h->image_size, 0x03 (CPU_RW), 0); */
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_map_flex));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_flex = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x48u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); ab_u32(&b, 0u);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Du); ab_u8(&b, 0x7Cu); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); /* lea rdi, [rsp+8] */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rsi, [rbx+image_size] */
    ab_u8(&b, 0xBAu); ab_u32(&b, 3u);                                       /* mov edx, 3 (CPU RW) */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx (flags=0) */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_map_flex));
    ab_store_rbx_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, fallback_errno), 0u);
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_flex_fail = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x64u); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); /* mov r12, [rsp+8] */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x85u); ab_u8(&b, 0xE4u);                   /* test r12, r12 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_flex_null = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0xFCu); ab_u8(&b, 0xFFu); /* cmp r12, -1 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_flex_neg = b.len; ab_u32(&b, 0u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_method), 3u);
    ab_u8(&b, 0xE9u); j_flex_ok = b.len; ab_u32(&b, 0u);

    /* 1b. Direct Memory fallback (8 retries x 50 ms) when Flexible Memory is unavailable/full */
    lbl_try_dm = b.len;
    ab_patch_rel32(&b, j_no_flex, lbl_try_dm);
    ab_patch_rel32(&b, j_flex_fail, lbl_try_dm);
    ab_patch_rel32(&b, j_flex_null, lbl_try_dm);
    ab_patch_rel32(&b, j_flex_neg, lbl_try_dm);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_alloc_direct));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_alloc_dm = b.len; ab_u32(&b, 0u);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_map_direct));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_map_dm = b.len; ab_u32(&b, 0u);

    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xEDu);                   /* xor r13d, r13d */
    lbl_dm_loop = b.len;
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0xFDu); ab_u8(&b, 0x08u); /* cmp r13d, 8 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x83u); j_dm_exhausted = b.len; ab_u32(&b, 0u);

    /* phys = 0; try WB_ONION (type=0) first to avoid FW 13.xx display-pool (type=12) EAGAIN */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x04u); ab_u8(&b, 0x24u); ab_u32(&b, 0u);
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                     /* xor edi, edi */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, dms_end));    /* mov rsi, [rbx+dms_end] */
    ab_load_rbx(&b, 2u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rdx, [rbx+image_size] */
    ab_u8(&b, 0xB9u); ab_u32(&b, 0x20000u);                                 /* mov ecx, 0x20000 */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                   /* xor r8d, r8d (type=0) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE1u);                   /* mov r9, rsp */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_alloc_direct));

    ab_u8(&b, 0x48u); ab_u8(&b, 0x63u); ab_u8(&b, 0xC0u);                   /* movsxd rax, eax */
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_arc0_ok = b.len; ab_u32(&b, 0u);  /* jz lbl_dm_alloc_ok */

    /* Inline fallback: type=12 (display pool) when WB_ONION is unavailable */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x04u); ab_u8(&b, 0x24u); ab_u32(&b, 0u);
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                     /* xor edi, edi */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, dms_end));    /* mov rsi, [rbx+dms_end] */
    ab_load_rbx(&b, 2u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rdx, [rbx+image_size] */
    ab_u8(&b, 0xB9u); ab_u32(&b, 0x20000u);                                 /* mov ecx, 0x20000 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xB8u); ab_u32(&b, 12u);                    /* mov r8d, 12 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE1u);                   /* mov r9, rsp */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_alloc_direct));

    ab_u8(&b, 0x48u); ab_u8(&b, 0x63u); ab_u8(&b, 0xC0u);                   /* movsxd rax, eax */
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_arc_fail = b.len; ab_u32(&b, 0u); /* jnz lbl_dm_retry */

    lbl_dm_alloc_ok = b.len;
    ab_patch_rel32(&b, j_arc0_ok, lbl_dm_alloc_ok);

    /* mapped_va = 0; sceKernelMapDirectMemory(&mapped_va, image_size, 0x33, 0, phys, 0x20000) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); ab_u32(&b, 0u);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Du); ab_u8(&b, 0x7Cu); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); /* lea rdi, [rsp+8] */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rsi, [rbx+image_size] */
    ab_u8(&b, 0xBAu); ab_u32(&b, 0x33u);                                    /* mov edx, 0x33 */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x04u); ab_u8(&b, 0x24u); /* mov r8, [rsp] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xB9u); ab_u32(&b, 0x20000u);               /* mov r9d, 0x20000 */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_map_direct));

    ab_u8(&b, 0x48u); ab_u8(&b, 0x63u); ab_u8(&b, 0xC0u);                   /* movsxd rax, eax */
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_mrc_fail = b.len; ab_u32(&b, 0u);

    /* Validate mapped_va != 0 && mapped_va != -1 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x64u); ab_u8(&b, 0x24u); ab_u8(&b, 0x08u); /* mov r12, [rsp+8] */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x85u); ab_u8(&b, 0xE4u);                   /* test r12, r12 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_dm_null = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0xFCu); ab_u8(&b, 0xFFu); /* cmp r12, -1 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_dm_neg = b.len; ab_u32(&b, 0u);
    ab_store_rbx_u32_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, fallback_errno), 0u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_method), 1u);
    ab_u8(&b, 0xE9u); j_dm_ok = b.len; ab_u32(&b, 0u);

    /* Release Direct Memory phys block before retrying if MapDirectMemory failed or returned bad VA */
    lbl_dm_map_fail = b.len;
    ab_patch_rel32(&b, j_mrc_fail, lbl_dm_map_fail);
    ab_patch_rel32(&b, j_dm_null,  lbl_dm_map_fail);
    ab_patch_rel32(&b, j_dm_neg,   lbl_dm_map_fail);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_release_direct));
    ab_u8(&b, 0x74u); j_no_rel_dm = b.len; ab_u8(&b, 0u);                   /* jz rel8 lbl_dm_retry */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x3Cu); ab_u8(&b, 0x24u); /* mov rdi, [rsp] (phys) */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rsi, [rbx+image_size] */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_release_direct));

    lbl_dm_retry = b.len;
    ab_patch_rel32(&b, j_arc_fail, lbl_dm_retry);
    ab_patch_rel8(&b, j_no_rel_dm, lbl_dm_retry);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_usleep));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_retry_usleep = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0xBFu); ab_u32(&b, 50000u);                                   /* mov edi, 50000 */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_usleep));
    ab_patch_rel32(&b, j_no_retry_usleep, b.len);
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xC5u);                   /* inc r13d */
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_dm_loop); }

    /* 1c. Final fallback: mmap(NULL, h->image_size, PROT_RW (3), MAP_PRIVATE|MAP_ANON (0x1002), -1, 0) */
    lbl_try_mmap = b.len;
    ab_patch_rel32(&b, j_no_alloc_dm, lbl_try_mmap);
    ab_patch_rel32(&b, j_no_map_dm, lbl_try_mmap);
    ab_patch_rel32(&b, j_dm_exhausted, lbl_try_mmap);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_mmap));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_mmap = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                     /* xor edi, edi */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, image_size)); /* mov rsi, [rbx+sz] */
    ab_u8(&b, 0xBAu); ab_u32(&b, 3u);                                       /* mov edx, 3 */
    ab_u8(&b, 0xB9u); ab_u32(&b, 0x1002u);                                  /* mov ecx, 0x1002 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xC7u); ab_u8(&b, 0xC0u); ab_u32(&b, 0xFFFFFFFFu); /* mov r8, -1 */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                   /* xor r9d, r9d */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_mmap));

    /* Reject NULL or MAP_FAILED (-1) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_mmap_zero = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xF8u); ab_u8(&b, 0xFFu); /* cmp rax, -1 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_mmap_neg = b.len; ab_u32(&b, 0u);

    /* r12 = load_base; h->alloc_errno = 0; h->fallback_errno = 0; h->alloc_method = 2 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC4u);                   /* mov r12, rax */
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
    ab_store_rbx_u32_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, fallback_errno), 0u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_method), 2u);

    lbl_alloc_ok = b.len;
    ab_patch_rel32(&b, j_dm_ok, lbl_alloc_ok);
    ab_patch_rel32(&b, j_flex_ok, lbl_alloc_ok);
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, load_base), 12u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 1u);

    /* 2. Wait for daemon to relocate & write image file */
    lbl_wait_img = b.len;
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, abort_flag));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_abort1 = b.len; ab_u32(&b, 0u);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, image_ready));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_img_ready = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0xBFu); ab_u32(&b, 10000u);                                   /* mov edi, 10000 */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_usleep));
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_wait_img); }

    /* 3. open(h->img_path, O_RDONLY=0, 0) */
    ab_patch_rel32(&b, j_img_ready, b.len);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 2u); /* stage=2: calling open */
    ab_lea_rbx(&b, 7u, (uint32_t)offsetof(OptiInjectHandoff, img_path));    /* lea rdi, [rbx+path] */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xF6u);                                     /* xor esi, esi */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax (variadic ABI) */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_open));
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x88u); j_open_fail = b.len; ab_u32(&b, 0u); /* js open_fail */

    /* r13d = fd, r14 = woff (0), r15 = image_size */
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 3u); /* stage=3: reading image */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC5u);                   /* mov r13d, eax */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xF6u);                   /* xor r14d, r14d */
    ab_load_rbx(&b, 15u, (uint32_t)offsetof(OptiInjectHandoff, image_size));

    /* 4. Loop read(fd, load_base + woff, image_size - woff) */
    lbl_read_loop = b.len;
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x39u); ab_u8(&b, 0xFEu);                   /* cmp r14, r15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x83u); j_read_done = b.len; ab_u32(&b, 0u); /* jae read_done */
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xEFu);                   /* mov edi, r13d */
    ab_u8(&b, 0x4Bu); ab_u8(&b, 0x8Du); ab_u8(&b, 0x34u); ab_u8(&b, 0x34u); /* lea rsi, [r12+r14] */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xFAu);                   /* mov rdx, r15 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x29u); ab_u8(&b, 0xF2u);                   /* sub rdx, r14 */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_read));
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Eu); j_read_err = b.len; ab_u32(&b, 0u); /* jle read_err */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x01u); ab_u8(&b, 0xC6u);                   /* add r14, rax */
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_read_loop); }

    /* close(fd) */
    ab_patch_rel32(&b, j_read_done, b.len);
    ab_patch_rel32(&b, j_read_err, b.len);
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xEFu);                   /* mov edi, r13d */
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_close));

    /* Check woff == image_size */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x39u); ab_u8(&b, 0xFEu);                   /* cmp r14, r15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_short_read = b.len; ab_u32(&b, 0u);

    /* 5. Compute FNV-1a 64-bit checksum over [r12 .. r12 + r15) */
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 4u); /* stage=4: hashing FNV-1a */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xB8u); ab_u64(&b, UINT64_C(1469598103934665603)); /* movabs rax, offset */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xBAu); ab_u64(&b, UINT64_C(1099511628211));       /* movabs rdx, prime */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                            /* xor ecx, ecx */
    lbl_fnv_loop = b.len;
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x39u); ab_u8(&b, 0xF9u);                          /* cmp rcx, r15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x83u); j_fnv_done = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x41u); ab_u8(&b, 0x0Fu); ab_u8(&b, 0xB6u); ab_u8(&b, 0x34u); ab_u8(&b, 0x0Cu); /* movzx esi, byte [r12+rcx] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x31u); ab_u8(&b, 0xF0u);                          /* xor rax, rsi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x0Fu); ab_u8(&b, 0xAFu); ab_u8(&b, 0xC2u);        /* imul rax, rdx */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xC1u);                          /* inc rcx */
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_fnv_loop); }

    ab_patch_rel32(&b, j_fnv_done, b.len);
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, image_checksum), 0u);   /* h->checksum = rax */
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 5u);        /* stage=5: wait exec */
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, image_loaded), 1u); /* h->loaded = 1 */

    /* 6. Wait for daemon to confirm kernel_mprotect(RWX) readback */
    lbl_wait_exec = b.len;
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, abort_flag));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_abort2 = b.len; ab_u32(&b, 0u);
    ab_cmp_rbx_zero(&b, (uint32_t)offsetof(OptiInjectHandoff, exec_ready));
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_exec_ready = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0xBFu); ab_u32(&b, 10000u);
    ab_call_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, fn_usleep));
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_wait_exec); }

    /* 7a. Run DT_INIT_ARRAY constructors before module_start (for libpsbc/Mesa C++ globals) */
    ab_patch_rel32(&b, j_exec_ready, b.len);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 6u);        /* stage=6: running init/start */
    ab_load_rbx(&b, 14u, (uint32_t)offsetof(OptiInjectHandoff, init_array_rva));
    ab_load_rbx(&b, 15u, (uint32_t)offsetof(OptiInjectHandoff, init_array_cnt));
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x85u); ab_u8(&b, 0xFFu);                          /* test r15, r15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_init = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x01u); ab_u8(&b, 0xE6u);                          /* add r14, r12 */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xEDu);                          /* xor r13d, r13d */
    lbl_init_loop = b.len;
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x39u); ab_u8(&b, 0xFDu);                          /* cmp r13, r15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x83u); j_init_done = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0x4Bu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x04u); ab_u8(&b, 0xEEu);        /* mov rax, [r14+r13*8] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                          /* test rax, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_init_skip = b.len; ab_u32(&b, 0u);
    ab_u8(&b, 0xFFu); ab_u8(&b, 0xD0u);                                            /* call rax */
    ab_patch_rel32(&b, j_init_skip, b.len);
    ab_u8(&b, 0x49u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xC5u);                          /* inc r13 */
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p, lbl_init_loop); }

    /* 7b. Call module_start:
     *   If h->boot_va != 0 (sandbox copyin fallback): module_start(0, (const void *)h->boot_va)
     *   Else (normal file path):                      module_start(0x50524D35 ("PRM5"), h->boot_path) */
    ab_patch_rel32(&b, j_no_init, b.len);
    ab_patch_rel32(&b, j_init_done, b.len);
    ab_load_rbx(&b, 13u, (uint32_t)offsetof(OptiInjectHandoff, entry_rva));        /* mov r13, [rbx+entry] */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x01u); ab_u8(&b, 0xE5u);                          /* add r13, r12 */
    ab_load_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, boot_va));           /* mov rsi, [rbx+boot_va] */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                            /* xor edi, edi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xF6u);                          /* test rsi, rsi */
    ab_u8(&b, 0x75u); j_have_boot_va = b.len; ab_u8(&b, 0u);                       /* jnz .call_start */
    ab_u8(&b, 0xBFu); ab_u32(&b, 0x50524D35u);                                     /* mov edi, "PRM5" */
    ab_lea_rbx(&b, 6u, (uint32_t)offsetof(OptiInjectHandoff, boot_path));          /* lea rsi, [rbx+boot_path] */
    ab_patch_rel8(&b, j_have_boot_va, b.len);
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0xD5u);                          /* call r13 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x63u); ab_u8(&b, 0xC0u);                          /* movsxd rax, eax */
    ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, call_result), 0u);
    ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, called), 1u);
    ab_u8(&b, 0xE9u); { size_t p = b.len; ab_u32(&b, 0u);
        /* Error handlers live right before .done:
         * Record distinct mmap sentinel (-3=missing, -2=NULL, -1=MAP_FAILED) into fallback_errno
         * when sceKernelMapFlexibleMemory did not already record an SCE error code. */
        size_t p_nm, p_mz, lbl_mmap_err, p_keep_fb, lbl_e1;
        ab_patch_rel32(&b, j_no_mmap, b.len);
        ab_u8(&b, 0xB8u); ab_u32(&b, 0xFFFFFFFDu);                           /* mov eax, -3 */
        ab_u8(&b, 0xEBu); p_nm = b.len; ab_u8(&b, 0u);                       /* jmp .mmap_err */
        ab_patch_rel32(&b, j_mmap_zero, b.len);
        ab_u8(&b, 0xB8u); ab_u32(&b, 0xFFFFFFFEu);                           /* mov eax, -2 */
        ab_u8(&b, 0xEBu); p_mz = b.len; ab_u8(&b, 0u);                       /* jmp .mmap_err */
        ab_patch_rel32(&b, j_mmap_neg, b.len);
        ab_u8(&b, 0xB8u); ab_u32(&b, 0xFFFFFFFFu);                           /* mov eax, -1 */
        lbl_mmap_err = b.len;
        ab_patch_rel8(&b, p_nm, lbl_mmap_err);
        ab_patch_rel8(&b, p_mz, lbl_mmap_err);
        ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu);
        ab_u8(&b, (uint8_t)offsetof(OptiInjectHandoff, fallback_errno));
        ab_u8(&b, 0x00u);                                                    /* cmp dword [rbx+4], 0 */
        ab_u8(&b, 0x75u); p_keep_fb = b.len; ab_u8(&b, 0u);                  /* jnz .e1 */
        ab_store_rbx_u32(&b, (uint32_t)offsetof(OptiInjectHandoff, fallback_errno), 0u);
        lbl_e1 = b.len;
        ab_patch_rel8(&b, p_keep_fb, lbl_e1);
        ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 0xE1u);
        { size_t p2 = b.len + 1u; ab_u8(&b, 0xE9u); ab_u32(&b, 0u);
            /* Sandbox open() blocked: record errno, request direct daemon kernel copyin (loaded=4),
             * and wait cleanly at lbl_wait_exec instead of aborting with rc=-16! */
            ab_patch_rel32(&b, j_open_fail, b.len);
            ab_u8(&b, 0x48u); ab_u8(&b, 0x63u); ab_u8(&b, 0xC0u); /* movsxd rax, eax */
            ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 0u);
            ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, stage), 5u);
            ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, image_loaded), 4u);
            ab_u8(&b, 0xE9u); { size_t p_fb = b.len; ab_u32(&b, 0u); ab_patch_rel32(&b, p_fb, lbl_wait_exec); }

            ab_patch_rel32(&b, j_short_read, b.len);
            ab_store_rbx(&b, (uint32_t)offsetof(OptiInjectHandoff, alloc_errno), 14u);
            ab_store_rbx_imm(&b, (uint32_t)offsetof(OptiInjectHandoff, image_loaded), 2u);

            lbl_done = b.len;
            ab_patch_rel32(&b, p, lbl_done);
            ab_patch_rel32(&b, p2, lbl_done);
        }
    }

    ab_patch_rel32(&b, j_abort1, lbl_done);
    ab_patch_rel32(&b, j_abort2, lbl_done);

    /* Epilogue */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x18u); /* add rsp, 24 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Fu);       /* pop r15 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Eu);       /* pop r14 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Du);       /* pop r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Cu);       /* pop r12 */
    ab_u8(&b, 0x5Bu);                         /* pop rbx */
    ab_u8(&b, 0x5Du);                         /* pop rbp */
    ab_u8(&b, 0xC3u);                         /* ret */

    return b.overflow ? 0u : b.len;
}

/*
 * Universal x86-64 sceVideoOutOpen GOT wrapper for HDMI 120 Hz negotiation:
 *   handle = data->fn_open(userId, busType, index, param);
 *   data->open_calls++; data->last_bus_type = busType; data->last_handle = handle;
 *   if (handle >= 0 && busType == 0) {
 *       if (data->fn_is_supported && data->fn_configure &&
 *           (data->last_sup_rc = data->fn_is_supported(handle, 15, 0, 0, 0)) > 0 &&
 *           (data->last_cfg_rc = data->fn_configure(handle, 15, 0, 0, 0)) >= 0) {
 *           data->status = 1; // 120 Hz active
 *       } else if (data->status == 0) {
 *           data->status = 2; // safe 60 Hz fallback
 *       }
 *   }
 *   return handle;
 */
size_t opti_inject_emit_force120_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_neg_ret;
    size_t     j_nonmain;
    size_t     j_no_supp;
    size_t     j_no_cfg;
    size_t     j_not_supp;
    size_t     j_cfg_fail;
    size_t     j_ok_ret;
    size_t     j_keep_ret;
    size_t     lbl_fallback;
    size_t     lbl_ret;

    if (!buf || cap < 160u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Prologue: 3 callee-saved pushes (rbx, r12, r13) -> exact 16-byte aligned RSP */
    ab_u8(&b, 0x53u);                                                       /* push rbx */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x54u);                                     /* push r12 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x55u);                                     /* push r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0xF5u);                   /* mov r13d, esi (busType) */

    /* r12 = data_va; handle = fn_open(rdi, rsi, rdx, rcx) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xBCu); ab_u64(&b, data_va);                /* movabs r12, data_va */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x14u); ab_u8(&b, 0x24u); /* call qword [r12+0x00] */
    ab_u8(&b, 0x89u); ab_u8(&b, 0xC3u);                                     /* mov ebx, eax */

    /* Record diagnostics: open_calls++, last_bus_type = r13d, last_handle = ebx */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, open_calls));             /* lock inc [r12+0x24] */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x89u); ab_u8(&b, 0x6Cu); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, last_bus_type));          /* mov [r12+0x34], r13d */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x5Cu); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, last_handle));            /* mov [r12+0x28], ebx */

    /* Only negotiate 120 Hz on valid MAIN bus handles (handle >= 0 && busType == 0) */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xDBu);                                     /* test ebx, ebx */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x88u); j_neg_ret = b.len; ab_u32(&b, 0u);  /* js .ret */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x85u); ab_u8(&b, 0xEDu);                   /* test r13d, r13d */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_nonmain = b.len; ab_u32(&b, 0u);  /* jnz .ret */

    /* Guard against NULL function pointers */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Cu); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_is_supported)); ab_u8(&b, 0x00u);
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_supp = b.len; ab_u32(&b, 0u);  /* jz .fallback */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Cu); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure)); ab_u8(&b, 0x00u);
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_cfg = b.len; ab_u32(&b, 0u);   /* jz .fallback */

    /* last_sup_rc = fn_is_supported(handle, 15, 0, 0, 0); require > 0 */
    ab_u8(&b, 0x89u); ab_u8(&b, 0xDFu);                                     /* mov edi, ebx */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 (120 Hz) */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                   /* xor r8d, r8d */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x54u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_is_supported));        /* call qword [r12+0x08] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, last_sup_rc));            /* mov [r12+0x2C], eax */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Eu); j_not_supp = b.len; ab_u32(&b, 0u); /* jle .fallback */

    /* last_cfg_rc = fn_configure(handle, 15, 0, 0, 0); require >= 0 */
    ab_u8(&b, 0x89u); ab_u8(&b, 0xDFu);                                     /* mov edi, ebx */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 (120 Hz) */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                   /* xor r8d, r8d */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x54u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure));           /* call qword [r12+0x10] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, last_cfg_rc));            /* mov [r12+0x30], eax */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x88u); j_cfg_fail = b.len; ab_u32(&b, 0u); /* js .fallback */

    /* data->status = 1 (120 Hz active) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, status)); ab_u32(&b, 1u);
    ab_u8(&b, 0xE9u); j_ok_ret = b.len; ab_u32(&b, 0u);                     /* jmp .ret */

    lbl_fallback = b.len;
    ab_patch_rel32(&b, j_no_supp, lbl_fallback);
    ab_patch_rel32(&b, j_no_cfg, lbl_fallback);
    ab_patch_rel32(&b, j_not_supp, lbl_fallback);
    ab_patch_rel32(&b, j_cfg_fail, lbl_fallback);
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Cu); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, status)); ab_u8(&b, 0x00u); /* cmp dword [r12+0x18], 0 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_keep_ret = b.len; ab_u32(&b, 0u);   /* jne .ret */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, status)); ab_u32(&b, 2u);   /* status = 2 (60 Hz) */

    lbl_ret = b.len;
    ab_patch_rel32(&b, j_neg_ret, lbl_ret);
    ab_patch_rel32(&b, j_nonmain, lbl_ret);
    ab_patch_rel32(&b, j_ok_ret, lbl_ret);
    ab_patch_rel32(&b, j_keep_ret, lbl_ret);

    /* Epilogue: return original handle */
    ab_u8(&b, 0x89u); ab_u8(&b, 0xD8u);                                     /* mov eax, ebx */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Du);                                     /* pop r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Cu);                                     /* pop r12 */
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    return b.overflow ? 0u : b.len;
}

_Static_assert(sizeof(OptiForce120Data) == 56u, "OptiForce120Data must be 56 bytes (<= 64 B slot)");
_Static_assert(offsetof(OptiForce120Data, fn_open) == 0x00u, "fn_open offset");
_Static_assert(offsetof(OptiForce120Data, fn_is_supported) == 0x08u, "fn_is_supported offset");
_Static_assert(offsetof(OptiForce120Data, fn_configure) == 0x10u, "fn_configure offset");
_Static_assert(offsetof(OptiForce120Data, status) == 0x18u, "status offset");
_Static_assert(offsetof(OptiForce120Data, last_game_mode) == 0x1Cu, "last_game_mode offset");
_Static_assert(offsetof(OptiForce120Data, cfg_calls) == 0x20u, "cfg_calls offset");
_Static_assert(offsetof(OptiForce120Data, open_calls) == 0x24u, "open_calls offset");
_Static_assert(offsetof(OptiForce120Data, last_handle) == 0x28u, "last_handle offset");
_Static_assert(offsetof(OptiForce120Data, last_sup_rc) == 0x2Cu, "last_sup_rc offset");
_Static_assert(offsetof(OptiForce120Data, last_cfg_rc) == 0x30u, "last_cfg_rc offset");
_Static_assert(offsetof(OptiForce120Data, last_bus_type) == 0x34u, "last_bus_type offset");

/*
 * Boot-time x86-64 sceVideoOutConfigureOutput(handle, mode, a, b, c) 120 Hz promotion wrapper:
 *   data->last_game_mode = mode; data->cfg_calls++;
 *   if (mode != 15 && handle >= 0 && fn_is_supported && fn_configure) {
 *       if (fn_is_supported(handle, 15, a, b, c) > 0 &&
 *           (rc = fn_configure(handle, 15, a, b, c)) >= 0) { data->status = 1; return rc; }
 *       if ((a || b || c) && fn_is_supported(handle, 15, 0, 0, 0) > 0 &&
 *           (rc = fn_configure(handle, 15, 0, 0, 0)) >= 0) { data->status = 1; return rc; }
 *   }
 *   return fn_configure ? fn_configure(handle, mode, a, b, c) : -1;
 */
size_t opti_inject_emit_force120_cfg_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_no_cfg;
    size_t     j_is15;
    size_t     j_neg_h;
    size_t     j_no_supp;
    size_t     j_opt_notsupp;
    size_t     j_opt_ok;
    size_t     j_no_opts;
    size_t     j_null_notsupp;
    size_t     j_null_fail;
    size_t     j_ok_ret;
    size_t     j_fwd_ret;
    size_t     lbl_try_null;
    size_t     lbl_ok120;
    size_t     lbl_forward;
    size_t     lbl_err_ret;
    size_t     lbl_ret;

    if (!buf || cap < 160u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Prologue: 6 callee-saved pushes + sub rsp, 8 -> exact 16-byte aligned RSP */
    ab_u8(&b, 0x53u);                         /* push rbx */
    ab_u8(&b, 0x55u);                         /* push rbp */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x54u);       /* push r12 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x55u);       /* push r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x56u);       /* push r14 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x57u);       /* push r15 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xECu); ab_u8(&b, 0x08u); /* sub rsp, 8 */

    /* Save data_va + all 5 SysV args into callee-saved regs */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xBBu); ab_u64(&b, data_va);                /* movabs rbx, data_va */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0xFCu);                   /* mov r12d, edi (handle) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0xF5u);                   /* mov r13d, esi (mode) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xD6u);                   /* mov r14, rdx (a) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xCFu);                   /* mov r15, rcx (b) */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xC5u);                   /* mov rbp, r8  (c) */

    /* data->last_game_mode = mode; lock inc data->cfg_calls; */
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0x6Bu);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, last_game_mode));         /* mov [rbx+0x1C], r13d */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, cfg_calls));              /* lock inc dword [rbx+0x20] */

    /* Guard fn_configure != NULL once up front, then gate mode != 15 && handle >= 0 && fn_is_supported */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure)); ab_u8(&b, 0x00u);
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_cfg = b.len; ab_u32(&b, 0u);   /* jz .err_ret */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0xFDu); ab_u8(&b, 15u);   /* cmp r13d, 15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_is15 = b.len; ab_u32(&b, 0u);     /* je .forward */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x85u); ab_u8(&b, 0xE4u);                   /* test r12d, r12d */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x88u); j_neg_h = b.len; ab_u32(&b, 0u);    /* js .forward */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_is_supported)); ab_u8(&b, 0x00u);
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_supp = b.len; ab_u32(&b, 0u);  /* jz .forward */

    /* Attempt 1: preserve game's (a, b, c) HDR/VRR option pointers with mode=15 */
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov edi, r12d */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF2u);                   /* mov rdx, r14 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF9u);                   /* mov rcx, r15 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE8u);                   /* mov r8, rbp */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_is_supported));        /* call [rbx+0x08] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x7Eu); j_opt_notsupp = b.len; ab_u8(&b, 0u);                 /* jle short .try_null */

    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov edi, r12d */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF2u);                   /* mov rdx, r14 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF9u);                   /* mov rcx, r15 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE8u);                   /* mov r8, rbp */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure));           /* call [rbx+0x10] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x79u); j_opt_ok = b.len; ab_u8(&b, 0u);                      /* jns short .ok120 */

    /* Attempt 2: if any option pointer (a|b|c) was non-NULL, retry (handle, 15, NULL, NULL, NULL) */
    lbl_try_null = b.len;
    ab_patch_rel8(&b, j_opt_notsupp, lbl_try_null);
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF0u);                   /* mov rax, r14 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x09u); ab_u8(&b, 0xF8u);                   /* or rax, r15 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x09u); ab_u8(&b, 0xE8u);                   /* or rax, rbp */
    ab_u8(&b, 0x74u); j_no_opts = b.len; ab_u8(&b, 0u);                     /* jz short .forward */

    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov edi, r12d */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                   /* xor r8d, r8d */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_is_supported));        /* call [rbx+0x08] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x7Eu); j_null_notsupp = b.len; ab_u8(&b, 0u);                /* jle short .forward */

    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov edi, r12d */
    ab_u8(&b, 0xBEu); ab_u32(&b, 15u);                                      /* mov esi, 15 */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC9u);                                     /* xor ecx, ecx */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                   /* xor r8d, r8d */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure));           /* call [rbx+0x10] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x78u); j_null_fail = b.len; ab_u8(&b, 0u);                   /* js short .forward */

    lbl_ok120 = b.len;
    ab_patch_rel8(&b, j_opt_ok, lbl_ok120);
    ab_u8(&b, 0xC7u); ab_u8(&b, 0x43u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, status)); ab_u32(&b, 1u); /* mov dword [rbx+0x18], 1 */
    ab_u8(&b, 0xEBu); j_ok_ret = b.len; ab_u8(&b, 0u);                      /* jmp short .ret */

    /* Fail-closed transparent forward: fn_configure(handle, mode, a, b, c) */
    lbl_forward = b.len;
    ab_patch_rel32(&b, j_is15, lbl_forward);
    ab_patch_rel32(&b, j_neg_h, lbl_forward);
    ab_patch_rel32(&b, j_no_supp, lbl_forward);
    ab_patch_rel8(&b, j_no_opts, lbl_forward);
    ab_patch_rel8(&b, j_null_notsupp, lbl_forward);
    ab_patch_rel8(&b, j_null_fail, lbl_forward);
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov edi, r12d */
    ab_u8(&b, 0x44u); ab_u8(&b, 0x89u); ab_u8(&b, 0xEEu);                   /* mov esi, r13d */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF2u);                   /* mov rdx, r14 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xF9u);                   /* mov rcx, r15 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE8u);                   /* mov r8, rbp */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u);
    ab_u8(&b, (uint8_t)offsetof(OptiForce120Data, fn_configure));           /* call [rbx+0x10] */
    ab_u8(&b, 0xEBu); j_fwd_ret = b.len; ab_u8(&b, 0u);                     /* jmp short .ret */

    lbl_err_ret = b.len;
    ab_patch_rel32(&b, j_no_cfg, lbl_err_ret);
    ab_u8(&b, 0xB8u); ab_u32(&b, 0xFFFFFFFFu);                              /* mov eax, -1 */

    lbl_ret = b.len;
    ab_patch_rel8(&b, j_ok_ret, lbl_ret);
    ab_patch_rel8(&b, j_fwd_ret, lbl_ret);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x08u); /* add rsp, 8 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Fu);                                     /* pop r15 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Eu);                                     /* pop r14 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Du);                                     /* pop r13 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Cu);                                     /* pop r12 */
    ab_u8(&b, 0x5Du);                                                       /* pop rbp */
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    return b.overflow ? 0u : b.len;
}

/*
 * Compile-time layout invariants for the early pre-boot RegisterBuffers2 stub.
 * Ensures every hardcoded struct offset in opti_inject_emit_early_reg_hook()
 * matches OptiEarlySwapData bit-for-bit on x86-64 / PS5.
 */
_Static_assert(sizeof(OptiEarlySwapData) == 208u, "OptiEarlySwapData must be 208 bytes");
_Static_assert(offsetof(OptiEarlySwapData, orig_fn) == 0x00u, "orig_fn offset");
_Static_assert(offsetof(OptiEarlySwapData, magic) == 0x08u, "magic offset");
_Static_assert(offsetof(OptiEarlySwapData, calls_seen) == 0x0Cu, "calls_seen offset");
_Static_assert(offsetof(OptiEarlySwapData, handle) == 0x10u, "handle offset");
_Static_assert(offsetof(OptiEarlySwapData, set_index) == 0x14u, "set_index offset");
_Static_assert(offsetof(OptiEarlySwapData, start_index) == 0x18u, "start_index offset");
_Static_assert(offsetof(OptiEarlySwapData, buf_count) == 0x1Cu, "buf_count offset");
_Static_assert(offsetof(OptiEarlySwapData, category) == 0x20u, "category offset");
_Static_assert(offsetof(OptiEarlySwapData, buf_va) == 0x28u, "buf_va offset");
_Static_assert(offsetof(OptiEarlySwapData, buf0_metadata) == 0x68u, "buf0_metadata offset");
_Static_assert(offsetof(OptiEarlySwapData, buf0_rsv0) == 0x70u, "buf0_rsv0 offset");
_Static_assert(offsetof(OptiEarlySwapData, buf0_rsv1) == 0x78u, "buf0_rsv1 offset");
_Static_assert(offsetof(OptiEarlySwapData, attr80) == 0x80u, "attr80 offset");

/*
 * XOM-safe pre-boot sceVideoOutRegisterBuffers2 GOT capture stub:
 *   Signature: (rdi=handle, rsi=set_index, rdx=start_index, rcx=buffers,
 *               r8=count, r9=attr80, [rsp+8]=category, [rsp+16]=option)
 * Captures the game's set-0 post-tonemap swapchain buffer VAs (stride 32 B),
 * buffer-0 metadata/reserved qwords, and exact 80-byte SceVideoOutBufferAttribute2
 * into OptiEarlySwapData at data_va, then tail-jumps to data->orig_fn with ALL
 * 8 arguments and original stack frame 100% untouched (zero allocations, zero calls).
 */
size_t opti_inject_emit_early_reg_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_set0_ok;
    size_t     j_neg_set;
    size_t     j_hi_set;
    size_t     j_has_cap;
    size_t     lbl_set_ok;
    size_t     j_low_cnt;
    size_t     j_null_bufs;
    size_t     j_null_attr;
    size_t     j_cnt_ok;
    size_t     lbl_cnt_ok;
    size_t     lbl_buf_loop;
    size_t     j_buf_loop;
    size_t     lbl_attr_loop;
    size_t     j_attr_loop;
    size_t     lbl_tail;

    if (!buf || cap < 224u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Save callee-saved r12 (now [rsp+0]=r12, [rsp+8]=ret_addr, [rsp+16]=category) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x54u);                                     /* push r12 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xBBu); ab_u64(&b, data_va);                /* movabs r11, data_va */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x0Cu); /* inc dword [r11+0x0C] */

    /* Prefer set_index == 0 always, OR capture non-zero set_index [1..15] when no swapchain
     * has been captured yet (magic != OPTI_EARLY_SWAP_MAGIC). */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xF6u);                                     /* test esi, esi */
    ab_u8(&b, 0x74u); j_set0_ok = b.len; ab_u8(&b, 0u);                     /* jz .set_ok */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x88u); j_neg_set = b.len; ab_u32(&b, 0u);  /* js .tail */
    ab_u8(&b, 0x83u); ab_u8(&b, 0xFEu); ab_u8(&b, 0x0Fu);                   /* cmp esi, 15 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Fu); j_hi_set = b.len; ab_u32(&b, 0u);   /* jg .tail */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x81u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x08u);
    ab_u32(&b, OPTI_EARLY_SWAP_MAGIC);                                      /* cmp dword [r11+0x08], magic */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_has_cap = b.len; ab_u32(&b, 0u);  /* je .tail */
    lbl_set_ok = b.len;
    ab_patch_rel8(&b, j_set0_ok, lbl_set_ok);
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0xF8u); ab_u8(&b, 0x02u); /* cmp r8d, 2 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Cu); j_low_cnt = b.len; ab_u32(&b, 0u);  /* jl .tail */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC9u);                   /* test rcx, rcx */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_null_bufs = b.len; ab_u32(&b, 0u);/* jz .tail */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x85u); ab_u8(&b, 0xC9u);                   /* test r9, r9 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_null_attr = b.len; ab_u32(&b, 0u);/* jz .tail */

    /* Clamp count into r10d (2..8) */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC2u);                   /* mov r10d, r8d */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0xFAu); ab_u8(&b, 0x08u); /* cmp r10d, 8 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Eu); j_cnt_ok = b.len; ab_u32(&b, 0u);   /* jle .cnt_ok */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xBAu); ab_u32(&b, 8u);                     /* mov r10d, 8 */
    lbl_cnt_ok = b.len;
    ab_patch_rel32(&b, j_cnt_ok, lbl_cnt_ok);

    /* Store handle, set_index, start_index, buf_count, and 7th arg category ([rsp+0x10]) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x10u); /* mov [r11+0x10], edi */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x73u); ab_u8(&b, 0x14u); /* mov [r11+0x14], esi */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x53u); ab_u8(&b, 0x18u); /* mov [r11+0x18], edx */
    ab_u8(&b, 0x45u); ab_u8(&b, 0x89u); ab_u8(&b, 0x53u); ab_u8(&b, 0x1Cu); /* mov [r11+0x1C], r10d */
    ab_u8(&b, 0x8Bu); ab_u8(&b, 0x44u); ab_u8(&b, 0x24u); ab_u8(&b, 0x10u); /* mov eax, [rsp+0x10] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x20u); /* mov [r11+0x20], eax */

    /* Copy buffers[0].metadata (+0x08), reserved0 (+0x10), reserved1 (+0x18) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x41u); ab_u8(&b, 0x08u); /* mov rax, [rcx+0x08] */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x68u); /* mov [r11+0x68], rax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x41u); ab_u8(&b, 0x10u); /* mov rax, [rcx+0x10] */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x70u); /* mov [r11+0x70], rax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x41u); ab_u8(&b, 0x18u); /* mov rax, [rcx+0x18] */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x78u); /* mov [r11+0x78], rax */

    /* Copy buf_va[0..r10d-1] from buffers[i].data (stride 32 bytes = i << 5) */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax */
    lbl_buf_loop = b.len;
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC4u);                   /* mov r12, rax */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xC1u); ab_u8(&b, 0xE4u); ab_u8(&b, 0x05u); /* shl r12, 5 */
    ab_u8(&b, 0x4Eu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x24u); ab_u8(&b, 0x21u); /* mov r12, [rcx+r12] */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x89u); ab_u8(&b, 0x64u); ab_u8(&b, 0xC3u);
    ab_u8(&b, 0x28u);                                                       /* mov [r11+rax*8+0x28], r12 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0xC0u);                                     /* inc eax */
    ab_u8(&b, 0x44u); ab_u8(&b, 0x39u); ab_u8(&b, 0xD0u);                   /* cmp eax, r10d */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Cu); j_buf_loop = b.len; ab_u32(&b, 0u); /* jl .buf_loop */
    ab_patch_rel32(&b, j_buf_loop, lbl_buf_loop);

    /* Copy 80-byte SceVideoOutBufferAttribute2 (10 qwords) from [r9+i*8] -> [r11+i*8+0x80] */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax */
    lbl_attr_loop = b.len;
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x24u); ab_u8(&b, 0xC1u); /* mov r12, [r9+rax*8] */
    ab_u8(&b, 0x4Du); ab_u8(&b, 0x89u); ab_u8(&b, 0xA4u); ab_u8(&b, 0xC3u);
    ab_u32(&b, 0x80u);                                                      /* mov [r11+rax*8+0x80], r12 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0xC0u);                                     /* inc eax */
    ab_u8(&b, 0x83u); ab_u8(&b, 0xF8u); ab_u8(&b, 0x0Au);                   /* cmp eax, 10 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Cu); j_attr_loop = b.len; ab_u32(&b, 0u);/* jl .attr_loop */
    ab_patch_rel32(&b, j_attr_loop, lbl_attr_loop);

    /* Release-publish magic = OPTI_EARLY_SWAP_MAGIC ('P5SW') */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0xAEu); ab_u8(&b, 0xF8u);                   /* sfence */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x43u); ab_u8(&b, 0x08u);
    ab_u32(&b, OPTI_EARLY_SWAP_MAGIC);                                      /* mov dword [r11+0x08], magic */

    lbl_tail = b.len;
    ab_patch_rel32(&b, j_neg_set, lbl_tail);
    ab_patch_rel32(&b, j_hi_set, lbl_tail);
    ab_patch_rel32(&b, j_has_cap, lbl_tail);
    ab_patch_rel32(&b, j_low_cnt, lbl_tail);
    ab_patch_rel32(&b, j_null_bufs, lbl_tail);
    ab_patch_rel32(&b, j_null_attr, lbl_tail);

    /* Restore r12 & original RSP, then tail-jump to real sceVideoOutRegisterBuffers2 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Cu);                                     /* pop r12 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x23u);                   /* jmp qword [r11+0x00] */

    return b.overflow ? 0u : b.len;
}

/* GY06 append-only native registration journal (Douglas Fernandes da Silva).
 * Preserve the original System V eight-argument call; r12 is callee saved,
 * native EAX returned. Never spin/serialize the game. An overlapping or
 * overflowing call is forwarded and the journal is rejected by the module. */
size_t opti_inject_emit_gy06_reg_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b = {0};
    size_t j_over, j_no_overlap, j_not_candidate[5], j_loop, loop, native, overflow;
    if (!buf || cap < OPTI_GY06_STUB_CAP || !data_va) return 0;
    b.p = buf; b.cap = cap;
    ab_u8(&b, 0x41); ab_u8(&b, 0x54); /* push r12; stack aligned */
    ab_u8(&b, 0x49); ab_u8(&b, 0xbb); ab_u64(&b, data_va); /* r11=journal */
    ab_u8(&b, 0xb8); ab_u32(&b, 1); /* eax=1 */
    /* lock xadd [r11+20],eax: prior number of inflight calls */
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0x0f); ab_u8(&b, 0xc1); ab_u8(&b, 0x43); ab_u8(&b, 0x14);
    ab_u8(&b, 0x85); ab_u8(&b, 0xc0);
    ab_u8(&b, 0x74); j_no_overlap = b.len; ab_u8(&b, 0);
    /* lock or flags, concurrent */
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0x83); ab_u8(&b, 0x4b); ab_u8(&b, 0x10); ab_u8(&b, 1);
    ab_patch_rel8(&b, j_no_overlap, b.len);
    ab_u8(&b, 0xb8); ab_u32(&b, 1);
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0x0f); ab_u8(&b, 0xc1); ab_u8(&b, 0x43); ab_u8(&b, 0x0c);
    ab_u8(&b, 0x83); ab_u8(&b, 0xf8); ab_u8(&b, OPTI_GY06_JOURNAL_MAX);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x83); j_over = b.len; ab_u32(&b, 0); /* jae overflow */
    /* r12=&entries[eax] */
    ab_u8(&b, 0x48); ab_u8(&b, 0x69); ab_u8(&b, 0xc0); ab_u32(&b, sizeof(OptiGy06Entry));
    ab_u8(&b, 0x4d); ab_u8(&b, 0x8d); ab_u8(&b, 0x64); ab_u8(&b, 0x03); ab_u8(&b, 0x20);
    /* handle, set, start, count, category; leave all argument registers intact */
    {
        const uint8_t fields[] = {0x41,0x89,0x7c,0x24,0x08, 0x41,0x89,0x74,0x24,0x0c,
            0x41,0x89,0x54,0x24,0x10, 0x45,0x89,0x44,0x24,0x14,
            0x8b,0x44,0x24,0x10, 0x41,0x89,0x44,0x24,0x18};
        size_t fi;
        for (fi = 0; fi < sizeof(fields); fi++) ab_u8(&b, fields[fi]);
    }
    /* Full pair snapshot ONLY for [2,4), 0..15, nonnull descriptors. */
    ab_u8(&b, 0x83); ab_u8(&b, 0xfa); ab_u8(&b, 2);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x85); j_not_candidate[0] = b.len; ab_u32(&b, 0);
    ab_u8(&b, 0x41); ab_u8(&b, 0x83); ab_u8(&b, 0xf8); ab_u8(&b, 2);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x85); j_not_candidate[1] = b.len; ab_u32(&b, 0);
    ab_u8(&b, 0x83); ab_u8(&b, 0xfe); ab_u8(&b, 15);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x87); j_not_candidate[2] = b.len; ab_u32(&b, 0);
    ab_u8(&b, 0x48); ab_u8(&b, 0x85); ab_u8(&b, 0xc9);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x84); j_not_candidate[3] = b.len; ab_u32(&b, 0);
    ab_u8(&b, 0x4d); ab_u8(&b, 0x85); ab_u8(&b, 0xc9);
    ab_u8(&b, 0x0f); ab_u8(&b, 0x84); j_not_candidate[4] = b.len; ab_u32(&b, 0);
    /* buf0.data, buf1.data, buf0.metadata/reserved */
    {
        const uint8_t src_offs[] = {0,32,8,16,24};
        const uint8_t dst_offs[] = {32,40,48,56,64};
        size_t fi;
        for (fi = 0; fi < 5; fi++) {
            ab_u8(&b, 0x48); ab_u8(&b, 0x8b); ab_u8(&b, 0x41); ab_u8(&b, src_offs[fi]);
            ab_u8(&b, 0x49); ab_u8(&b, 0x89); ab_u8(&b, 0x44); ab_u8(&b, 0x24); ab_u8(&b, dst_offs[fi]);
        }
    }
    ab_u8(&b, 0x31); ab_u8(&b, 0xc0); /* xor eax,eax */
    loop = b.len;
    ab_u8(&b, 0x4d); ab_u8(&b, 0x8b); ab_u8(&b, 0x14); ab_u8(&b, 0xc1); /* r10=[r9+rax*8] */
    ab_u8(&b, 0x4d); ab_u8(&b, 0x89); ab_u8(&b, 0x54); ab_u8(&b, 0xc4); ab_u8(&b, 0x48);
    ab_u8(&b, 0xff); ab_u8(&b, 0xc0);
    ab_u8(&b, 0x83); ab_u8(&b, 0xf8); ab_u8(&b, 10);
    ab_u8(&b, 0x7c); j_loop = b.len; ab_u8(&b, 0); ab_patch_rel8(&b, j_loop, loop);
    ab_u8(&b, 0x41); ab_u8(&b, 0xc7); ab_u8(&b, 0x44); ab_u8(&b, 0x24); ab_u8(&b, 0x1c); ab_u32(&b, 1);
    native = b.len;
    {
        size_t fi;
        for (fi = 0; fi < 5; fi++) ab_patch_rel32(&b, j_not_candidate[fi], native);
    }
    /* copy stack args, call original, preserve actual return code in eax. */
    ab_u8(&b, 0xff); ab_u8(&b, 0x74); ab_u8(&b, 0x24); ab_u8(&b, 0x18);
    ab_u8(&b, 0xff); ab_u8(&b, 0x74); ab_u8(&b, 0x24); ab_u8(&b, 0x18);
    ab_u8(&b, 0x41); ab_u8(&b, 0xff); ab_u8(&b, 0x13); /* call [r11] */
    ab_u8(&b, 0x48); ab_u8(&b, 0x83); ab_u8(&b, 0xc4); ab_u8(&b, 0x10);
    ab_u8(&b, 0x41); ab_u8(&b, 0x89); ab_u8(&b, 0x44); ab_u8(&b, 0x24); ab_u8(&b, 4);
    ab_u8(&b, 0x0f); ab_u8(&b, 0xae); ab_u8(&b, 0xf8); /* sfence publish */
    ab_u8(&b, 0x41); ab_u8(&b, 0xc7); ab_u8(&b, 0x04); ab_u8(&b, 0x24); ab_u32(&b, 1);
    ab_u8(&b, 0x49); ab_u8(&b, 0xbb); ab_u64(&b, data_va);
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0xff); ab_u8(&b, 0x4b); ab_u8(&b, 0x14);
    ab_u8(&b, 0x41); ab_u8(&b, 0x5c); ab_u8(&b, 0xc3);
    overflow = b.len; ab_patch_rel32(&b, j_over, overflow);
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0x83); ab_u8(&b, 0x4b); ab_u8(&b, 0x10); ab_u8(&b, 2);
    ab_u8(&b, 0xf0); ab_u8(&b, 0x41); ab_u8(&b, 0xff); ab_u8(&b, 0x4b); ab_u8(&b, 0x14);
    ab_u8(&b, 0x41); ab_u8(&b, 0x5c); ab_u8(&b, 0x41); ab_u8(&b, 0xff); ab_u8(&b, 0x23); /* tail jump */
    return b.overflow || b.len > OPTI_GY06_STUB_CAP ? 0u : b.len;
}

_Static_assert(sizeof(OptiDmemDietData) == 112u, "OptiDmemDietData must fit 112 B slot");
_Static_assert(offsetof(OptiDmemDietData, fn_get_size) == 0x00u, "fn_get_size offset");
_Static_assert(offsetof(OptiDmemDietData, fn_avail) == 0x08u, "fn_avail offset");
_Static_assert(offsetof(OptiDmemDietData, fn_alloc) == 0x10u, "fn_alloc offset");
_Static_assert(offsetof(OptiDmemDietData, real_total) == 0x18u, "real_total offset");
_Static_assert(offsetof(OptiDmemDietData, capped_total) == 0x20u, "capped_total offset");
_Static_assert(offsetof(OptiDmemDietData, cut_bytes) == 0x28u, "cut_bytes offset");
_Static_assert(offsetof(OptiDmemDietData, get_calls) == 0x30u, "get_calls offset");
_Static_assert(offsetof(OptiDmemDietData, clamp_calls) == 0x34u, "clamp_calls offset");
_Static_assert(offsetof(OptiDmemDietData, fn_alloc_main) == 0x38u, "fn_alloc_main offset");
_Static_assert(offsetof(OptiDmemDietData, rescue_ceiling) == 0x40u, "rescue_ceiling offset");
_Static_assert(offsetof(OptiDmemDietData, floor_bytes) == 0x48u, "floor_bytes offset");
_Static_assert(offsetof(OptiDmemDietData, alloc_calls) == 0x50u, "alloc_calls offset");
_Static_assert(offsetof(OptiDmemDietData, main_calls) == 0x54u, "main_calls offset");
_Static_assert(offsetof(OptiDmemDietData, rescue_calls) == 0x58u, "rescue_calls offset");
_Static_assert(offsetof(OptiDmemDietData, rescue_fail_calls) == 0x5Cu, "rescue_fail_calls offset");
_Static_assert(offsetof(OptiDmemDietData, fn_lazy_init) == 0x60u, "fn_lazy_init offset");
_Static_assert(offsetof(OptiDmemDietData, fn_va_guard) == 0x68u, "fn_va_guard offset");
_Static_assert(sizeof(OptiDmemDietData) == 112u, "OptiDmemDietData size");

_Static_assert(offsetof(OptiVaWinGuardData, orig_fn) == 0x00u, "va_guard orig_fn offset");
_Static_assert(offsetof(OptiVaWinGuardData, fn_reserve_vr) == 0x20u, "va_guard fn_reserve_vr offset");
_Static_assert(offsetof(OptiVaWinGuardData, fn_munmap) == 0x28u, "va_guard fn_munmap offset");
_Static_assert(offsetof(OptiVaWinGuardData, reserved_va) == 0x30u, "va_guard reserved_va offset");
_Static_assert(offsetof(OptiVaWinGuardData, reserved_len) == 0x38u, "va_guard reserved_len offset");
_Static_assert(offsetof(OptiVaWinGuardData, state) == 0x40u, "va_guard state offset");
_Static_assert(offsetof(OptiVaWinGuardData, last_rc) == 0x44u, "va_guard last_rc offset");
_Static_assert(offsetof(OptiVaWinGuardData, target_va) == 0x48u, "va_guard target_va offset");
_Static_assert(offsetof(OptiVaWinGuardData, target_len) == 0x50u, "va_guard target_len offset");
_Static_assert(sizeof(OptiVaWinGuardData) == 96u, "OptiVaWinGuardData size");

/*
 * Universal Base PS5 early Direct Memory diet stub #1 (sceKernelGetDirectMemorySize):
 * Offset +0x00: increments get_calls, then falls through to the callable lazy-init core at
 * offset +0x0E (OPTI_DMEM_GET_LAZY_INIT_OFF) so alloc/alloc_main stubs can self-initialize
 * even if the game queried sceKernelGetDirectMemorySize() before our GOT hook attached!
 * Stores real_total & rescue_ceiling BEFORE capped_total (x86-64 TSO release ordering),
 * and writes capped_total = -1 if (real_total - cut_bytes) < 8 GiB to disable permanently.
 */
size_t opti_inject_emit_dmem_get_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_too_small;
    size_t     j_done;
    size_t     lbl_too_small;
    size_t     lbl_done;

    if (!buf || cap < 120u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Offset +0x00: GOT entrypoint (14 bytes -> exact OPTI_DMEM_GET_LAZY_INIT_OFF) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xB8u); ab_u64(&b, data_va);                /* movabs rax, data_va (10 B) */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x40u); ab_u8(&b, 0x30u); /* lock inc dword [rax+0x30] (4 B) */
    if (b.len != (size_t)OPTI_DMEM_GET_LAZY_INIT_OFF) {
        return 0u;
    }

    /* Offset +0x0E: callable lazy-init core (returns capped or real size in rax) */
    ab_u8(&b, 0x53u);                                                       /* push rbx (aligns RSP) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xBBu); ab_u64(&b, data_va);                /* movabs rbx, data_va */
    /* Optional 1-shot 32-bit VA window guard hook (preserves rbx & SysV args, RSP 16B aligned) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x68u); ab_u8(&b, 0x00u); /* cmp qword [rbx+0x68], 0 */
    ab_u8(&b, 0x74u); ab_u8(&b, 0x03u);                                                       /* jz +3 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x68u);                                     /* call qword [rbx+0x68] */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x13u);                                     /* call qword [rbx+0x00] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x4Bu); ab_u8(&b, 0x28u); /* mov rcx, [rbx+0x28] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC2u);                   /* mov rdx, rax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x29u); ab_u8(&b, 0xCAu);                   /* sub rdx, rcx */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xB8u); ab_u64(&b, UINT64_C(8) << 30);      /* movabs r8, 8 GiB */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x39u); ab_u8(&b, 0xC2u);                   /* cmp rdx, r8 */
    ab_u8(&b, 0x7Cu); j_too_small = b.len; ab_u8(&b, 0u);                   /* jl .too_small */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x81u); ab_u8(&b, 0xE2u);                   /* and rdx, ~0x1FFFFF */
    ab_u32(&b, 0xFFE00000u);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x18u); /* mov [rbx+0x18], rax */
    /* rescue_ceiling = max(capped_total, (real_total - floor_bytes) & ~0x1FFFFF) BEFORE capped_total (TSO!) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC1u);                   /* mov r9, rax */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x2Bu); ab_u8(&b, 0x4Bu); ab_u8(&b, 0x48u); /* sub r9, [rbx+0x48] */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x81u); ab_u8(&b, 0xE1u);                   /* and r9, ~0x1FFFFF */
    ab_u32(&b, 0xFFE00000u);
    ab_u8(&b, 0x49u); ab_u8(&b, 0x39u); ab_u8(&b, 0xD1u);                   /* cmp r9, rdx */
    ab_u8(&b, 0x7Du); ab_u8(&b, 0x03u);                                     /* jge +3 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xD1u);                   /* mov r9, rdx */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0x4Bu); ab_u8(&b, 0x40u); /* mov [rbx+0x40], r9 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x53u); ab_u8(&b, 0x20u); /* mov [rbx+0x20], rdx */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xD0u);                   /* mov rax, rdx */
    ab_u8(&b, 0xEBu); j_done = b.len; ab_u8(&b, 0u);                        /* jmp .done */
    lbl_too_small = b.len;
    ab_u8(&b, 0x48u); ab_u8(&b, 0xC7u); ab_u8(&b, 0x43u); ab_u8(&b, 0x20u);
    ab_u32(&b, 0xFFFFFFFFu);                                                /* mov qword [rbx+0x20], -1 */
    lbl_done = b.len;
    ab_patch_rel8(&b, j_too_small, lbl_too_small);
    ab_patch_rel8(&b, j_done, lbl_done);
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    return b.overflow ? 0u : b.len;
}

/*
 * 1-shot early-boot 32-bit VA window reservation core (zero physical RAM):
 * Calls sceKernelReserveVirtualRange(&addr, 32 MiB, flags=0x90 -> fallback 0, align=2 MiB)
 * at 0x2_FE00_0000 so engines like Remedy Northlight (Alan Wake 2, Control Resonant) that
 * sequentially pack [0x2_0002_0000 .. 0x3_0000_0000) leave a 32 MiB aperture for libps5vk.
 * Strictly preserves rbx and ALL 6 SysV arg registers (rdi..r9); enters with RSP % 16 == 8.
 */
size_t opti_inject_emit_va_guard_core(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_no_rsv;
    size_t     j_ok_rsv1;
    size_t     j_bad_rc;
    size_t     j_low_va;
    size_t     j_wrap_va;
    size_t     j_hi_va;
    size_t     j_done;
    size_t     lbl_check_va;
    size_t     lbl_unmap_oob;
    size_t     lbl_fail;
    size_t     lbl_epilogue;

    if (!buf || cap < 248u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    /* Fast bail (~1 ns) & lock-free 1-shot claim (state: 0 -> 1) using r10/r11/eax only (no arg clobber!) */
    ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, data_va);                /* movabs r10, data_va */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Au); ab_u8(&b, 0x40u); ab_u8(&b, 0x00u); /* cmp dword [r10+0x40], 0 */
    ab_u8(&b, 0x74u); ab_u8(&b, 0x01u);                                     /* je +1 */
    ab_u8(&b, 0xC3u);                                                       /* ret */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xC0u);                                     /* xor eax, eax */
    ab_u8(&b, 0x41u); ab_u8(&b, 0xBBu); ab_u32(&b, 1u);                     /* mov r11d, 1 */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0x45u); ab_u8(&b, 0x0Fu); ab_u8(&b, 0xB1u);
    ab_u8(&b, 0x5Au); ab_u8(&b, 0x40u);                                     /* lock cmpxchg dword [r10+0x40], r11d */
    ab_u8(&b, 0x74u); ab_u8(&b, 0x01u);                                     /* je +1 */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    /* Save rbx + rdi..r9 (7 pushes = 56 B -> RSP % 16 == 0), allocate 16 B stack slot for void *addr */
    ab_u8(&b, 0x53u);                                                       /* push rbx */
    ab_u8(&b, 0x57u);                                                       /* push rdi */
    ab_u8(&b, 0x56u);                                                       /* push rsi */
    ab_u8(&b, 0x52u);                                                       /* push rdx */
    ab_u8(&b, 0x51u);                                                       /* push rcx */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x50u);                                     /* push r8 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x51u);                                     /* push r9 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xECu); ab_u8(&b, 0x10u); /* sub rsp, 16 */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD3u);                   /* mov rbx, r10 */

    /* Require fn_reserve_vr != 0 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x20u); ab_u8(&b, 0x00u); /* cmp qword [rbx+0x20], 0 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_rsv = b.len; ab_u32(&b, 0u);   /* je .fail */

    /* Attempt 1: sceKernelReserveVirtualRange(&addr, target_len, 0x90 (MAP_FIXED|NO_OVERWRITE), 2 MiB) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x43u); ab_u8(&b, 0x48u); /* mov rax, [rbx+0x48] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x04u); ab_u8(&b, 0x24u); /* mov [rsp], rax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov rdi, rsp */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x73u); ab_u8(&b, 0x50u); /* mov rsi, [rbx+0x50] */
    ab_u8(&b, 0xBAu); ab_u32(&b, 0x90u);                                    /* mov edx, 0x90 */
    ab_u8(&b, 0xB9u); ab_u32(&b, 0x200000u);                                /* mov ecx, 0x200000 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x20u);                   /* call qword [rbx+0x20] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x74u); j_ok_rsv1 = b.len; ab_u8(&b, 0u);                     /* jz .check_va */

    /* Attempt 2: advisory hint (flags=0, NEVER bare MAP_FIXED!) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x43u); ab_u8(&b, 0x48u); /* mov rax, [rbx+0x48] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x04u); ab_u8(&b, 0x24u); /* mov [rsp], rax */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xE7u);                   /* mov rdi, rsp */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x73u); ab_u8(&b, 0x50u); /* mov rsi, [rbx+0x50] */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xD2u);                                     /* xor edx, edx */
    ab_u8(&b, 0xB9u); ab_u32(&b, 0x200000u);                                /* mov ecx, 0x200000 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x20u);                   /* call qword [rbx+0x20] */

    lbl_check_va = b.len;
    ab_patch_rel8(&b, j_ok_rsv1, lbl_check_va);
    ab_u8(&b, 0x89u); ab_u8(&b, 0x43u); ab_u8(&b, 0x44u);                   /* mov [rbx+0x44], eax */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x85u); j_bad_rc = b.len; ab_u32(&b, 0u);   /* jnz .fail */

    /* Validate [addr, addr + len) strictly inside [0x2_0002_0000 .. 0x3_0000_0000) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x3Cu); ab_u8(&b, 0x24u); /* mov rdi, [rsp] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x73u); ab_u8(&b, 0x50u); /* mov rsi, [rbx+0x50] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xB8u); ab_u64(&b, UINT64_C(0x200020000));  /* movabs rax, 0x200020000 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC7u);                   /* cmp rdi, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x82u); j_low_va = b.len; ab_u32(&b, 0u);   /* jb .unmap_oob */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x8Du); ab_u8(&b, 0x14u); ab_u8(&b, 0x37u); /* lea rdx, [rdi+rsi] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xFAu);                   /* cmp rdx, rdi */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x82u); j_wrap_va = b.len; ab_u32(&b, 0u);  /* jb .unmap_oob */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xB8u); ab_u64(&b, UINT64_C(0x300000000));  /* movabs rax, 0x300000000 */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC2u);                   /* cmp rdx, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x87u); j_hi_va = b.len; ab_u32(&b, 0u);    /* ja .unmap_oob */

    /* Success: publish reserved_va/reserved_len BEFORE release-storing state = 2 (x86-64 TSO) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x30u); /* mov [rbx+0x30], rdi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0x73u); ab_u8(&b, 0x38u); /* mov [rbx+0x38], rsi */
    ab_u8(&b, 0xC7u); ab_u8(&b, 0x43u); ab_u8(&b, 0x40u); ab_u32(&b, 2u);   /* mov dword [rbx+0x40], 2 */
    ab_u8(&b, 0xEBu); j_done = b.len; ab_u8(&b, 0u);                        /* jmp .epilogue */

    /* Out-of-window fallback mapped outside hi==2: immediately unmap (zero leak!) */
    lbl_unmap_oob = b.len;
    ab_patch_rel32(&b, j_low_va, lbl_unmap_oob);
    ab_patch_rel32(&b, j_wrap_va, lbl_unmap_oob);
    ab_patch_rel32(&b, j_hi_va, lbl_unmap_oob);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Bu); ab_u8(&b, 0x28u); ab_u8(&b, 0x00u); /* cmp qword [rbx+0x28], 0 */
    ab_u8(&b, 0x74u); ab_u8(&b, 0x03u);                                                       /* jz +3 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x28u);                                     /* call qword [rbx+0x28] */

    lbl_fail = b.len;
    ab_patch_rel32(&b, j_no_rsv, lbl_fail);
    ab_patch_rel32(&b, j_bad_rc, lbl_fail);
    ab_u8(&b, 0xC7u); ab_u8(&b, 0x43u); ab_u8(&b, 0x40u); ab_u32(&b, 3u);   /* mov dword [rbx+0x40], 3 */

    lbl_epilogue = b.len;
    ab_patch_rel8(&b, j_done, lbl_epilogue);
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x10u); /* add rsp, 16 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x59u);                                     /* pop r9 */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x58u);                                     /* pop r8 */
    ab_u8(&b, 0x59u);                                                       /* pop rcx */
    ab_u8(&b, 0x5Au);                                                       /* pop rdx */
    ab_u8(&b, 0x5Eu);                                                       /* pop rsi */
    ab_u8(&b, 0x5Fu);                                                       /* pop rdi */
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    return b.overflow ? 0u : b.len;
}

/*
 * Fast-path GOT wrapper (<= 37 B, fits 40 B slot) invoking va_guard_core once when state==0,
 * then tail-jumping to data->orig_fn[slot_idx] with RSP % 16 == 8 and all 6 SysV args intact.
 */
size_t opti_inject_emit_va_guard_wrap(uint8_t  *buf,
                                      size_t    cap,
                                      uint64_t  data_va,
                                      uint64_t  core_va,
                                      uint32_t  slot_idx) {
    OptiAsmBuf b;

    if (!buf || cap < 40u || data_va == 0u || core_va == 0u || slot_idx >= OPTI_VA_GUARD_MAX_SLOTS) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, data_va);                /* movabs r10, data_va (10 B) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Au); ab_u8(&b, 0x40u); ab_u8(&b, 0x00u); /* cmp dword [r10+0x40], 0 (5 B) */
    ab_u8(&b, 0x75u); ab_u8(&b, 0x10u);                                     /* jnz +16 (2 B) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x52u);                                     /* push r10 (2 B; aligns RSP to 16 B) */
    ab_u8(&b, 0x48u); ab_u8(&b, 0xB8u); ab_u64(&b, core_va);                /* movabs rax, core_va (10 B) */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0xD0u);                                     /* call rax (2 B) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x5Au);                                     /* pop r10 (2 B) */
    if (slot_idx == 0u) {
        ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x22u);               /* jmp qword [r10] (3 B) */
    } else {
        ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x62u);
        ab_u8(&b, (uint8_t)(slot_idx * 8u));                                /* jmp qword [r10 + slot*8] (4 B) */
    }
    return b.overflow ? 0u : b.len;
}

/*
 * Universal Base PS5 early Direct Memory diet stub #2 (sceKernelAvailableDirectMemorySize &
 * sceKernelAllocateDirectMemory):
 * Preserves all 6 SysV args (rdi..r9).
 * Hardware crash-safety invariants:
 *   1. NEVER clamps high-partition allocations (search_start >= capped_total -> passthrough).
 *   2. NEVER creates an empty [search_start, search_start] EINVAL range or clamps when
 *      len > (capped_total - search_start)!
 *   3. Stays 100% inactive (passthrough) until get_hook actually intercepted the game's
 *      sceKernelGetDirectMemorySize() and recorded capped_total > 0 from the real game ceiling.
 *   4. For sceKernelAllocateDirectMemory (is_alloc=1):
 *      - Bounded rescue ceiling: Attempt 2 NEVER expands past data->rescue_ceiling
 *        (real_total - floor_bytes), keeping >= 256 MiB physically free for Prism5 while
 *        still giving fixed-budget engines +512-768 MiB of overshoot headroom above capped_total!
 *      - Tracks alloc_calls, clamp_calls, rescue_calls, and rescue_fail_calls in OptiDmemDietData.
 */
size_t opti_inject_emit_dmem_clamp_hook(uint8_t *buf, size_t cap, uint64_t data_va, int is_alloc) {
    OptiAsmBuf    b;
    const uint8_t fn_off  = is_alloc ? (uint8_t)offsetof(OptiDmemDietData, fn_alloc)
                                     : (uint8_t)offsetof(OptiDmemDietData, fn_avail);
    const size_t  min_cap = is_alloc ? 232u : 56u;

    if (!buf || cap < min_cap || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    if (!is_alloc) {
        size_t j0, j1, j2, lbl_tail;
        ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, data_va);                /* movabs r10, data_va */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xFFu);                   /* test rdi, rdi */
        ab_u8(&b, 0x75u); j0 = b.len; ab_u8(&b, 0u);                            /* jnz .tail */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x42u); ab_u8(&b, 0x20u); /* mov rax, [r10+0x20] */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
        ab_u8(&b, 0x7Eu); j1 = b.len; ab_u8(&b, 0u);                            /* jle .tail */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC6u);                   /* cmp rsi, rax */
        ab_u8(&b, 0x7Eu); j2 = b.len; ab_u8(&b, 0u);                            /* jle .tail */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC6u);                   /* mov rsi, rax */
        ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x42u);
        ab_u8(&b, 0x34u);                                                       /* lock inc dword [r10+0x34] */
        lbl_tail = b.len;
        ab_patch_rel8(&b, j0, lbl_tail);
        ab_patch_rel8(&b, j1, lbl_tail);
        ab_patch_rel8(&b, j2, lbl_tail);
        ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x62u); ab_u8(&b, fn_off);/* jmp qword [r10+fn_off] */
        return b.overflow ? 0u : b.len;
    }

    {
        size_t j_inactive, j_lazy, j_gt_cap, j_rsi_le0, j_too_low, j_no_ceil, j_to_call;
        size_t j_hi_start, j_oversize, j_clamp_retry, j_ok, j_r2_ok, j_to_pop_ret;
        size_t j_no_lazy, j_lazy_off, j_lazy_ok;
        size_t lbl_have_cap, lbl_check_clamp, lbl_tail, lbl_call_retry, lbl_ok, lbl_pop_ret, lbl_lazy;

        ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, data_va);                /* movabs r10, data_va */
        ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x42u);
        ab_u8(&b, 0x50u);                                                       /* lock inc dword [r10+0x50] */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x42u); ab_u8(&b, 0x20u); /* mov rax, [r10+0x20] */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
        ab_u8(&b, 0x78u); j_inactive = b.len; ab_u8(&b, 0u);                    /* js .tail (< 0 disabled) */
        ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_lazy = b.len; ab_u32(&b, 0u);     /* jz .lazy_init (== 0) */
        lbl_have_cap = b.len;
        ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC6u);                   /* cmp rsi, rax */
        ab_u8(&b, 0x7Fu); j_gt_cap = b.len; ab_u8(&b, 0u);                      /* jg .check_clamp */

        /* Bounded rescue-expand path (0 < search_end <= capped_total && capped_total - search_end <= 1 GiB):
         * Keep caller's exact search_end on attempt 1; retry ONCE with rescue_ceiling ([r10+0x40]). */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xF6u);                   /* test rsi, rsi */
        ab_u8(&b, 0x7Eu); j_rsi_le0 = b.len; ab_u8(&b, 0u);                     /* jle .tail */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC3u);                   /* mov r11, rax */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x29u); ab_u8(&b, 0xF3u);                   /* sub r11, rsi */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x81u); ab_u8(&b, 0xFBu);
        ab_u32(&b, 0x40000000u);                                                /* cmp r11, 1 GiB */
        ab_u8(&b, 0x77u); j_too_low = b.len; ab_u8(&b, 0u);                     /* ja .tail */
        ab_u8(&b, 0x4Du); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x5Au); ab_u8(&b, 0x40u); /* mov r11, [r10+0x40] */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC3u);                   /* cmp r11, rax */
        ab_u8(&b, 0x7Eu); j_no_ceil = b.len; ab_u8(&b, 0u);                     /* jle .tail */
        ab_u8(&b, 0xEBu); j_to_call = b.len; ab_u8(&b, 0u);                     /* jmp .call_retry */

        /* Bounded clamp path (search_end > capped_total && 0 <= search_start < capped_total &&
         * len <= capped_total - search_start): try capped_total first; retry ONCE up to
         * min(caller_search_end, rescue_ceiling) on non-zero return. */
        lbl_check_clamp = b.len;
        ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC7u);                   /* cmp rdi, rax */
        ab_u8(&b, 0x73u); j_hi_start = b.len; ab_u8(&b, 0u);                    /* jae .tail */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC3u);                   /* mov r11, rax */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x29u); ab_u8(&b, 0xFBu);                   /* sub r11, rdi */
        ab_u8(&b, 0x4Cu); ab_u8(&b, 0x39u); ab_u8(&b, 0xDAu);                   /* cmp rdx, r11 */
        ab_u8(&b, 0x77u); j_oversize = b.len; ab_u8(&b, 0u);                    /* ja .tail */
        ab_u8(&b, 0x4Du); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x5Au); ab_u8(&b, 0x40u); /* mov r11, [r10+0x40] */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x39u); ab_u8(&b, 0xF3u);                   /* cmp r11, rsi */
        ab_u8(&b, 0x7Eu); ab_u8(&b, 0x03u);                                     /* jle +3 */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xF3u);                   /* mov r11, rsi */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC6u);                   /* mov rsi, rax */
        ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x42u);
        ab_u8(&b, 0x34u);                                                       /* lock inc dword [r10+0x34] */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC3u);                   /* cmp r11, rax */
        ab_u8(&b, 0x7Fu); j_clamp_retry = b.len; ab_u8(&b, 0u);                 /* jg .call_retry */

        /* Placed before .call_retry so every early jump to .tail fits comfortably in rel8. */
        lbl_tail = b.len;
        ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x62u); ab_u8(&b, fn_off);/* jmp qword [r10+fn_off] */

        /* Shared call-with-bounded-retry: push rbx + 6 args (7 qwords = 56 B -> 16-byte aligned RSP).
         * After popping 6 args for Attempt 2, only rbx (8 B) remains -> still 16-byte aligned! */
        lbl_call_retry = b.len;
        ab_u8(&b, 0x53u);                                                       /* push rbx */
        ab_u8(&b, 0x57u);                                                       /* push rdi */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x53u);                                     /* push r11 (bounded retry rsi) */
        ab_u8(&b, 0x52u);                                                       /* push rdx */
        ab_u8(&b, 0x51u);                                                       /* push rcx */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x50u);                                     /* push r8 */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x51u);                                     /* push r9 */
        ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD3u);                   /* mov rbx, r10 */
        ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, fn_off);                  /* call qword [rbx+fn_off] */
        ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
        ab_u8(&b, 0x74u); j_ok = b.len; ab_u8(&b, 0u);                          /* jz .ok */
        ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x58u); /* lock inc dword [rbx+0x58] */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x59u);                                     /* pop r9 */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x58u);                                     /* pop r8 */
        ab_u8(&b, 0x59u);                                                       /* pop rcx */
        ab_u8(&b, 0x5Au);                                                       /* pop rdx */
        ab_u8(&b, 0x5Eu);                                                       /* pop rsi (rescue_ceiling) */
        ab_u8(&b, 0x5Fu);                                                       /* pop rdi */
        ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, fn_off);                  /* call qword [rbx+fn_off] */
        ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
        ab_u8(&b, 0x74u); j_r2_ok = b.len; ab_u8(&b, 0u);                       /* jz .pop_ret */
        ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x5Cu); /* lock inc dword [rbx+0x5C] */
        ab_u8(&b, 0xEBu); j_to_pop_ret = b.len; ab_u8(&b, 0u);                  /* jmp .pop_ret */

        lbl_ok = b.len;
        ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x30u); /* add rsp, 48 */
        lbl_pop_ret = b.len;
        ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
        ab_u8(&b, 0xC3u);                                                       /* ret */

        /* Cold one-shot lazy self-init when get_hook never fired (e.g. early UE5 GetDirectMemorySize) */
        lbl_lazy = b.len;
        ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Au); ab_u8(&b, 0x60u);
        ab_u8(&b, 0x00u);                                                       /* cmp qword [r10+0x60], 0 */
        ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_lazy = b.len; ab_u32(&b, 0u);  /* jz .tail */
        ab_u8(&b, 0x53u);                                                       /* push rbx */
        ab_u8(&b, 0x57u);                                                       /* push rdi */
        ab_u8(&b, 0x56u);                                                       /* push rsi */
        ab_u8(&b, 0x52u);                                                       /* push rdx */
        ab_u8(&b, 0x51u);                                                       /* push rcx */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x50u);                                     /* push r8 */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x51u);                                     /* push r9 */
        ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD3u);                   /* mov rbx, r10 */
        ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x60u);                   /* call qword [rbx+0x60] */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x59u);                                     /* pop r9 */
        ab_u8(&b, 0x41u); ab_u8(&b, 0x58u);                                     /* pop r8 */
        ab_u8(&b, 0x59u);                                                       /* pop rcx */
        ab_u8(&b, 0x5Au);                                                       /* pop rdx */
        ab_u8(&b, 0x5Eu);                                                       /* pop rsi */
        ab_u8(&b, 0x5Fu);                                                       /* pop rdi */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xDAu);                   /* mov r10, rbx */
        ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
        ab_u8(&b, 0x49u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x42u); ab_u8(&b, 0x20u); /* mov rax, [r10+0x20] */
        ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
        ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Eu); j_lazy_off = b.len; ab_u32(&b, 0u); /* jle .tail */
        ab_u8(&b, 0xE9u); j_lazy_ok = b.len; ab_u32(&b, 0u);                    /* jmp .have_cap */

        ab_patch_rel8(&b, j_inactive,    lbl_tail);
        ab_patch_rel32(&b, j_lazy,       lbl_lazy);
        ab_patch_rel8(&b, j_gt_cap,      lbl_check_clamp);
        ab_patch_rel8(&b, j_rsi_le0,     lbl_tail);
        ab_patch_rel8(&b, j_too_low,     lbl_tail);
        ab_patch_rel8(&b, j_no_ceil,     lbl_tail);
        ab_patch_rel8(&b, j_to_call,     lbl_call_retry);
        ab_patch_rel8(&b, j_hi_start,    lbl_tail);
        ab_patch_rel8(&b, j_oversize,    lbl_tail);
        ab_patch_rel8(&b, j_clamp_retry, lbl_call_retry);
        ab_patch_rel8(&b, j_ok,          lbl_ok);
        ab_patch_rel8(&b, j_r2_ok,       lbl_pop_ret);
        ab_patch_rel8(&b, j_to_pop_ret,  lbl_pop_ret);
        ab_patch_rel32(&b, j_no_lazy,    lbl_tail);
        ab_patch_rel32(&b, j_lazy_off,   lbl_tail);
        ab_patch_rel32(&b, j_lazy_ok,    lbl_have_cap);

        return b.overflow ? 0u : b.len;
    }
}

/*
 * Emits x86-64 trampoline for sceKernelAllocateMainDirectMemory(len, align, memType, physAddrOut):
 *   Incoming SysV ABI: rdi=len, rsi=align, rdx=memType, rcx=physAddrOut.
 *   When capped_total == 0 && fn_lazy_init != 0, self-initializes real_total/rescue_ceiling/capped_total
 *   via the target process's own sceKernelGetDirectMemorySize() (fixes UE5 get_calls == 0!).
 *   When capped_total > 0 && fn_alloc != 0 && len <= capped_total:
 *     - Redirects Attempt 1 to sceKernelAllocateDirectMemory(0, capped_total, len, align, memType, physOut)
 *       so UE5 / Snowdrop / main-DMEM pools stay physically inside [0, capped_total).
 *     - On ANY non-zero error (e.g. ENOMEM/EAGAIN), rescues ONCE via bounded
 *       sceKernelAllocateDirectMemory(0, rescue_ceiling, len, align, memType, physOut) — NEVER
 *       falling back to unconstrained sceKernelAllocateMainDirectMemory that would drain the floor!
 */
size_t opti_inject_emit_dmem_alloc_main_hook(uint8_t *buf, size_t cap, uint64_t data_va) {
    OptiAsmBuf b;
    size_t     j_inactive, j_lazy, j_no_alloc, j_oversize, j_ok, j_fail_no_retry, j_r2_ok, j_to_pop_ret;
    size_t     j_no_lazy, j_lazy_off, j_lazy_ok;
    size_t     lbl_have_cap, lbl_fail_no_retry, lbl_ok, lbl_pop_ret, lbl_tail, lbl_lazy;

    if (!buf || cap < 184u || data_va == 0u) {
        return 0u;
    }
    b.p = buf; b.len = 0u; b.cap = cap; b.overflow = 0;

    ab_u8(&b, 0x49u); ab_u8(&b, 0xBAu); ab_u64(&b, data_va);                /* movabs r10, data_va */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x42u);
    ab_u8(&b, 0x54u);                                                       /* lock inc dword [r10+0x54] */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x42u); ab_u8(&b, 0x20u); /* mov rax, [r10+0x20] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
    ab_u8(&b, 0x78u); j_inactive = b.len; ab_u8(&b, 0u);                    /* js .tail (< 0 disabled) */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_lazy = b.len; ab_u32(&b, 0u);     /* jz .lazy_init (== 0) */
    lbl_have_cap = b.len;
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Au); ab_u8(&b, 0x10u);
    ab_u8(&b, 0x00u);                                                       /* cmp qword [r10+0x10], 0 */
    ab_u8(&b, 0x74u); j_no_alloc = b.len; ab_u8(&b, 0u);                    /* jz .tail */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x39u); ab_u8(&b, 0xC7u);                   /* cmp rdi, rax */
    ab_u8(&b, 0x77u); j_oversize = b.len; ab_u8(&b, 0u);                    /* ja .tail */

    /* Save rbx + 4 incoming SysV args (5 qwords = 40 B -> 16-byte aligned RSP before call) */
    ab_u8(&b, 0x53u);                                                       /* push rbx */
    ab_u8(&b, 0x57u);                                                       /* push rdi */
    ab_u8(&b, 0x56u);                                                       /* push rsi */
    ab_u8(&b, 0x52u);                                                       /* push rdx */
    ab_u8(&b, 0x51u);                                                       /* push rcx */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD3u);                   /* mov rbx, r10 */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC9u);                   /* mov r9, rcx */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xD0u);                   /* mov r8, rdx */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xF1u);                   /* mov rcx, rsi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xFAu);                   /* mov rdx, rdi */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x89u); ab_u8(&b, 0xC6u);                   /* mov rsi, rax */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                     /* xor edi, edi */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x34u); /* lock inc [rbx+0x34] */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x10u);                   /* call qword [rbx+0x10] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x74u); j_ok = b.len; ab_u8(&b, 0u);                          /* jz .ok */

    /* Bounded rescue retry: fn_alloc(0, rescue_ceiling, len, align, memType, physOut). */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x5Bu); ab_u8(&b, 0x40u); /* mov r11, [rbx+0x40] */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x3Bu); ab_u8(&b, 0x5Bu); ab_u8(&b, 0x20u); /* cmp r11, [rbx+0x20] */
    ab_u8(&b, 0x7Eu); j_fail_no_retry = b.len; ab_u8(&b, 0u);               /* jle .fail_no_retry */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x58u); /* lock inc [rbx+0x58] */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x59u);                                     /* pop r9 (physOut) */
    ab_u8(&b, 0x41u); ab_u8(&b, 0x58u);                                     /* pop r8 (memType) */
    ab_u8(&b, 0x59u);                                                       /* pop rcx (align) */
    ab_u8(&b, 0x5Au);                                                       /* pop rdx (len) */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xDEu);                   /* mov rsi, r11 */
    ab_u8(&b, 0x31u); ab_u8(&b, 0xFFu);                                     /* xor edi, edi */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x10u);                   /* call qword [rbx+0x10] */
    ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                                     /* test eax, eax */
    ab_u8(&b, 0x74u); j_r2_ok = b.len; ab_u8(&b, 0u);                       /* jz .pop_ret */
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x5Cu); /* lock inc [rbx+0x5C] */
    ab_u8(&b, 0xEBu); j_to_pop_ret = b.len; ab_u8(&b, 0u);                  /* jmp .pop_ret */

    lbl_fail_no_retry = b.len;
    ab_u8(&b, 0xF0u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x43u); ab_u8(&b, 0x5Cu); /* lock inc [rbx+0x5C] */
    lbl_ok = b.len;
    ab_u8(&b, 0x48u); ab_u8(&b, 0x83u); ab_u8(&b, 0xC4u); ab_u8(&b, 0x20u); /* add rsp, 32 */
    lbl_pop_ret = b.len;
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0xC3u);                                                       /* ret */

    lbl_tail = b.len;
    ab_u8(&b, 0x41u); ab_u8(&b, 0xFFu); ab_u8(&b, 0x62u); ab_u8(&b, 0x38u); /* jmp qword [r10+0x38] */

    /* Cold one-shot lazy self-init when get_hook never fired (e.g. UE5 early GetDirectMemorySize) */
    lbl_lazy = b.len;
    ab_u8(&b, 0x49u); ab_u8(&b, 0x83u); ab_u8(&b, 0x7Au); ab_u8(&b, 0x60u);
    ab_u8(&b, 0x00u);                                                       /* cmp qword [r10+0x60], 0 */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x84u); j_no_lazy = b.len; ab_u32(&b, 0u);  /* jz .tail */
    ab_u8(&b, 0x53u);                                                       /* push rbx */
    ab_u8(&b, 0x57u);                                                       /* push rdi */
    ab_u8(&b, 0x56u);                                                       /* push rsi */
    ab_u8(&b, 0x52u);                                                       /* push rdx */
    ab_u8(&b, 0x51u);                                                       /* push rcx */
    ab_u8(&b, 0x4Cu); ab_u8(&b, 0x89u); ab_u8(&b, 0xD3u);                   /* mov rbx, r10 */
    ab_u8(&b, 0xFFu); ab_u8(&b, 0x53u); ab_u8(&b, 0x60u);                   /* call qword [rbx+0x60] */
    ab_u8(&b, 0x59u);                                                       /* pop rcx */
    ab_u8(&b, 0x5Au);                                                       /* pop rdx */
    ab_u8(&b, 0x5Eu);                                                       /* pop rsi */
    ab_u8(&b, 0x5Fu);                                                       /* pop rdi */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x89u); ab_u8(&b, 0xDAu);                   /* mov r10, rbx */
    ab_u8(&b, 0x5Bu);                                                       /* pop rbx */
    ab_u8(&b, 0x49u); ab_u8(&b, 0x8Bu); ab_u8(&b, 0x42u); ab_u8(&b, 0x20u); /* mov rax, [r10+0x20] */
    ab_u8(&b, 0x48u); ab_u8(&b, 0x85u); ab_u8(&b, 0xC0u);                   /* test rax, rax */
    ab_u8(&b, 0x0Fu); ab_u8(&b, 0x8Eu); j_lazy_off = b.len; ab_u32(&b, 0u); /* jle .tail */
    ab_u8(&b, 0xE9u); j_lazy_ok = b.len; ab_u32(&b, 0u);                    /* jmp .have_cap */

    ab_patch_rel8(&b, j_inactive,      lbl_tail);
    ab_patch_rel32(&b, j_lazy,         lbl_lazy);
    ab_patch_rel8(&b, j_no_alloc,      lbl_tail);
    ab_patch_rel8(&b, j_oversize,      lbl_tail);
    ab_patch_rel8(&b, j_ok,            lbl_ok);
    ab_patch_rel8(&b, j_fail_no_retry, lbl_fail_no_retry);
    ab_patch_rel8(&b, j_r2_ok,         lbl_pop_ret);
    ab_patch_rel8(&b, j_to_pop_ret,    lbl_pop_ret);
    ab_patch_rel32(&b, j_no_lazy,      lbl_tail);
    ab_patch_rel32(&b, j_lazy_off,     lbl_tail);
    ab_patch_rel32(&b, j_lazy_ok,      lbl_have_cap);
    return b.overflow ? 0u : b.len;
}

/* =========================================================================
 * 5. PS5 Cross-Process Import Resolver, SIGSTOP GOT Write & Flip-GOT Discovery
 * ========================================================================= */
#ifdef __PROSPERO__
static const char *const k_ps5_kl[] = {
    "libkernel.sprx", "libkernel_sys.sprx", "libkernel_web.sprx"
};
static const char *const k_ps5_lc[] = {
    "libc.sprx", "libSceLibcInternal.sprx",
    "libkernel.sprx", "libkernel_sys.sprx", "libkernel_web.sprx"
};
static const char *const k_ps5_vo[] = {
    "libSceVideoOut.sprx", "libSceVideoOut_base.sprx"
};
static const char *const k_ps5_agc[] = {
    "libSceAgc.sprx", "libSceAgc_base.sprx"
};
static const char *const k_ps5_agcd[] = {
    "libSceAgcDriver.sprx", "libSceAgcDriver_base.sprx"
};
static const char *const k_ps5_gnm[] = {
    "libSceGnmDriver.sprx", "libSceGnmDriver_base.sprx"
};
static const char *const k_ps5_pssr[] = {
    "libScePssr.sprx", "libScePsml_mfsr2.sprx"
};

typedef struct OptiPs5ResolveCtx {
    int32_t  pid;
    uint32_t fail_log_count;
} OptiPs5ResolveCtx;

/* Resolve by C symbol name via kernel_dynlib_dlsym across PS5 library fallbacks */
static uint64_t resolve_ps5_sym_libs(int32_t            pid,
                                     const char *const *libs,
                                     size_t             nlibs,
                                     const char        *sym) {
    size_t i;
    if (pid <= 0 || !libs || !sym || !sym[0]) {
        return 0u;
    }
    for (i = 0u; i < nlibs; ++i) {
        uint32_t h = 0u;
        if (kernel_dynlib_handle((pid_t)pid, libs[i], &h) == 0 && h != 0u) {
            const intptr_t a = kernel_dynlib_dlsym((pid_t)pid, h, sym);
            if (a != 0) {
                return (uint64_t)a;
            }
        }
    }
    return 0u;
}

/* Resolve by 11-char Sony NID via kernel_dynlib_resolve across PS5 library fallbacks */
static uint64_t resolve_ps5_nid_libs(int32_t            pid,
                                     const char *const *libs,
                                     size_t             nlibs,
                                     const char        *nid) {
    size_t i;
    if (pid <= 0 || !libs || !nid || !nid[0]) {
        return 0u;
    }
    for (i = 0u; i < nlibs; ++i) {
        uint32_t h = 0u;
        if (kernel_dynlib_handle((pid_t)pid, libs[i], &h) == 0 && h != 0u) {
            const intptr_t a = kernel_dynlib_resolve((pid_t)pid, h, nid);
            if (a != 0) {
                return (uint64_t)a;
            }
        }
    }
    return 0u;
}

static int ps5_resolve_import_cb(void       *ctx,
                                 const char *soname,
                                 const char *nid,
                                 const char *raw_sym,
                                 uint64_t   *addr_out) {
    OptiPs5ResolveCtx *rc = (OptiPs5ResolveCtx *)ctx;
    uint32_t           h  = 0u;
    uint64_t           a  = 0u;
    (void)raw_sym;

    if (!rc || !soname || !soname[0] || !nid || !nid[0] || !addr_out) {
        return -1;
    }
    if (kernel_dynlib_handle((pid_t)rc->pid, soname, &h) == 0 && h != 0u) {
        const intptr_t direct = kernel_dynlib_resolve((pid_t)rc->pid, h, nid);
        if (direct != 0) {
            *addr_out = (uint64_t)direct;
            return 0;
        }
    }

    if (strncmp(soname, "libkernel", 9u) == 0) {
        a = resolve_ps5_nid_libs(rc->pid, k_ps5_kl, sizeof(k_ps5_kl) / sizeof(k_ps5_kl[0]), nid);
    } else if (strncmp(soname, "libSceLibcInternal", 18u) == 0 ||
               strncmp(soname, "libc.", 5u) == 0) {
        a = resolve_ps5_nid_libs(rc->pid, k_ps5_lc, sizeof(k_ps5_lc) / sizeof(k_ps5_lc[0]), nid);
    } else if (strncmp(soname, "libSceVideoOut", 14u) == 0) {
        a = resolve_ps5_nid_libs(rc->pid, k_ps5_vo, sizeof(k_ps5_vo) / sizeof(k_ps5_vo[0]), nid);
    } else if (strncmp(soname, "libSceAgcDriver", 15u) == 0) {
        a = resolve_ps5_nid_libs(rc->pid, k_ps5_agcd, sizeof(k_ps5_agcd) / sizeof(k_ps5_agcd[0]), nid);
    } else if (strncmp(soname, "libSceAgc", 9u) == 0) {
        a = resolve_ps5_nid_libs(rc->pid, k_ps5_agc, sizeof(k_ps5_agc) / sizeof(k_ps5_agc[0]), nid);
    }

    if (a != 0u) {
        *addr_out = a;
        return 0;
    }
    if (rc->fail_log_count < 8u) {
        opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject",
                       "unresolved import nid=%s soname=%s", nid, soname);
        rc->fail_log_count++;
    }
    return -1;
}

/* Atomically swap an aligned 8-byte GOT entry via Tier 1/2 paged kernel/mdbg copyin
 * WITHOUT sending SIGSTOP/SIGCONT (preventing EINTR/IPC desync in libScePad/libSceUserService
 * during early game initialization!). */
static int set_got_ps5(int32_t pid, uint64_t got_va, uint64_t val) {
    return opti_proc_mem_write(pid, got_va, &val, 8u);
}

static int is_external_got_va(uint64_t val, const OptiPs5EbootInfo *eboot) {
    if (val == 0u || val == eboot->cave_va) {
        return 0;
    }
    if (val >= eboot->eboot_base && val < eboot->eboot_base + eboot->eboot_size) {
        return 0; /* Unresolved lazy PLT stub pointing back inside eboot */
    }
    return 1;
}

/* Returns 1 if `cur` is an external address that matches NONE of Sony's resolved PRX
 * entrypoints (e.g. ViceTuner fg=1 PRX hook cave), guarding against dual-FG GOT collisions. */
static int is_external_fg_hook_va(uint64_t                cur,
                                  const OptiPs5EbootInfo *eboot,
                                  const uint64_t         *real_fns,
                                  size_t                  n_real) {
    size_t i;
    int    have_real = 0;
    if (!eboot || !real_fns || n_real == 0u || !is_external_got_va(cur, eboot)) {
        return 0;
    }
    for (i = 0u; i < n_real; ++i) {
        if (real_fns[i] != 0u) {
            have_real = 1;
            if (cur == real_fns[i]) {
                return 0;
            }
        }
    }
    return have_real ? 1 : 0;
}

/* Verify an optional profile FF 25 [rip+disp32] PLT stub -> expected GOT slot */
static int verify_plt_got_hint_ps5(int32_t                 pid,
                                   const OptiPs5EbootInfo *eboot,
                                   uint64_t                stub_rva,
                                   uint64_t                got_rva,
                                   uint64_t               *got_va_out,
                                   uint64_t               *orig_va_out) {
    uint64_t stub_va;
    uint64_t exp_got;
    uint8_t  stub[6];
    int32_t  disp = 0;
    uint64_t got;
    uint64_t cur = 0u;

    if (!eboot || stub_rva == 0u || got_rva == 0u || !got_va_out || !orig_va_out) {
        return -1;
    }
    stub_va = eboot->eboot_base + stub_rva;
    exp_got = eboot->eboot_base + got_rva;
    if (opti_proc_mem_read(pid, stub_va, stub, sizeof(stub)) != 0 ||
        stub[0] != 0xFFu || stub[1] != 0x25u) {
        return -1;
    }
    memcpy(&disp, stub + 2, 4u);
    got = (uint64_t)((int64_t)(stub_va + 6u) + (int64_t)disp);
    if (got != exp_got) {
        return -1;
    }
    if (opti_proc_mem_read(pid, got, &cur, sizeof(cur)) != 0 ||
        !is_external_got_va(cur, eboot)) {
        return -1;
    }
    *got_va_out  = got;
    *orig_va_out = cur;
    return 0;
}

static int scan_got_range_ps5(int32_t         pid,
                              uint64_t        range_start,
                              uint64_t        range_end,
                              const uint64_t *targets,
                              size_t          n_targets,
                              uint64_t       *got_va_out,
                              uint64_t       *orig_va_out,
                              int            *matched_idx_out) {
    uint64_t       page;
    static uint8_t buf[0x4000];

    range_start &= ~UINT64_C(0x3FFF);
    if (range_end <= range_start || !targets || n_targets == 0u) {
        return -1;
    }
    for (page = range_start; page + 0x4000u <= range_end; page += 0x4000u) {
        const int prot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)page, 0x4000u);
        size_t    off;
        /* Scan non-executable readable pages (covers both RW .got.plt and RELRO RO .got) */
        if (prot < 0 || (prot & PROT_READ) == 0 || (prot & PROT_EXEC) != 0) {
            continue;
        }
        if (opti_proc_mem_read(pid, page, buf, sizeof(buf)) != 0) {
            continue;
        }
        for (off = 0u; off + 8u <= sizeof(buf); off += 8u) {
            uint64_t val = 0u;
            size_t   ti;
            memcpy(&val, buf + off, 8u);
            for (ti = 0u; ti < n_targets; ++ti) {
                if (targets[ti] != 0u && val == targets[ti]) {
                    *got_va_out  = page + (uint64_t)off;
                    *orig_va_out = val;
                    if (matched_idx_out) {
                        *matched_idx_out = (int)ti;
                    }
                    return 0;
                }
            }
        }
    }
    return -1;
}

#define OPTI_GOT_PLTGOT_SCAN_MAX UINT64_C(0x40000)  /* 256 KiB min .got.plt window */
#define OPTI_GOT_PLTGOT_SCAN_CAP UINT64_C(0x100000) /* 1 MiB hard cap on .got.plt span */
#define OPTI_GOT_DATA_SCAN_MAX   UINT64_C(0x200000) /* 2 MiB bounded .data head (avoids 68+ MiB .bss stall) */
#define OPTI_GOT_RELRO_PREFIX    UINT64_C(0x80000)  /* 512 KiB RELRO .got window immediately before .data */

static uint64_t eboot_pltgot_scan_end(const OptiPs5EbootInfo *eboot) {
    const uint64_t eboot_end = eboot->eboot_base + eboot->eboot_size;
    uint64_t       span      = (eboot->pltgot_size > OPTI_GOT_PLTGOT_SCAN_MAX)
                                   ? eboot->pltgot_size
                                   : OPTI_GOT_PLTGOT_SCAN_MAX;
    uint64_t       plt_end;
    if (span > OPTI_GOT_PLTGOT_SCAN_CAP) {
        span = OPTI_GOT_PLTGOT_SCAN_CAP;
    }
    plt_end = (eboot->pltgot + span + UINT64_C(0x3FFF)) & ~UINT64_C(0x3FFF);
    if (plt_end < eboot->pltgot || plt_end > eboot_end) {
        plt_end = eboot_end;
    }
    return plt_end;
}

static int scan_eboot_got_targets_ps5(int32_t                 pid,
                                      const OptiPs5EbootInfo *eboot,
                                      const uint64_t         *targets,
                                      size_t                  n_targets,
                                      uint64_t               *got_va_out,
                                      uint64_t               *orig_va_out,
                                      int                    *matched_idx_out) {
    const uint64_t eboot_end = eboot->eboot_base + eboot->eboot_size;

    /* Fast path 1: scan .got.plt window (256 KiB..1 MiB from dynlib_obj/dynsec pltgot) */
    if (eboot->pltgot != 0u && eboot->pltgot >= eboot->eboot_base && eboot->pltgot < eboot_end) {
        const uint64_t plt_end = eboot_pltgot_scan_end(eboot);
        if (scan_got_range_ps5(pid, eboot->pltgot, plt_end,
                               targets, n_targets, got_va_out, orig_va_out, matched_idx_out) == 0) {
            return 0;
        }
    }
    /* Fast path 1b: exact RELRO boundary [relro_end - 512 KiB .. relro_end + 256 KiB) (< 0.3 ms),
     * catches full-RELRO .got AND partial-RELRO/lazy .got.plt both pre- and post-RELRO when pltgot == 0! */
    if (eboot->relro_end > eboot->eboot_base && eboot->relro_end <= eboot_end) {
        const uint64_t relro_lo =
            (eboot->relro_end - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                ? (eboot->relro_end - OPTI_GOT_RELRO_PREFIX)
                : eboot->eboot_base;
        const uint64_t relro_hi =
            (eboot_end - eboot->relro_end > OPTI_GOT_PLTGOT_SCAN_MAX)
                ? (eboot->relro_end + OPTI_GOT_PLTGOT_SCAN_MAX)
                : eboot_end;
        if (scan_got_range_ps5(pid, relro_lo, relro_hi,
                               targets, n_targets, got_va_out, orig_va_out, matched_idx_out) == 0) {
            return 0;
        }
    }
    /* Fast path 2: scan bounded .data head (<= 2 MiB) + RELRO prefix (<= 512 KiB before .data).
     * NEVER walk 68..230 MiB of .bss/.rodata during boot (which stalled attach for 15+ seconds!). */
    if (eboot->data_base != 0u && eboot->data_size >= 0x4000u) {
        uint64_t data_scan_end = eboot->data_base +
                                 (eboot->data_size < OPTI_GOT_DATA_SCAN_MAX
                                      ? eboot->data_size
                                      : OPTI_GOT_DATA_SCAN_MAX);
        if (data_scan_end > eboot_end) {
            data_scan_end = eboot_end;
        }
        if (scan_got_range_ps5(pid, eboot->data_base, data_scan_end,
                               targets, n_targets, got_va_out, orig_va_out, matched_idx_out) == 0) {
            return 0;
        }
        if (eboot->data_base > eboot->eboot_base) {
            uint64_t relro_start = (eboot->data_base - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                                       ? (eboot->data_base - OPTI_GOT_RELRO_PREFIX)
                                       : eboot->eboot_base;
            if (scan_got_range_ps5(pid, relro_start, eboot->data_base,
                                   targets, n_targets, got_va_out, orig_va_out, matched_idx_out) == 0) {
                return 0;
            }
        }
        return -1;
    }
    /* Bounded fallback ONLY when dynlib_obj lacked both pltgot and data_base metadata */
    if (eboot->pltgot == 0u) {
        uint64_t scan_lo = eboot->eboot_base;
        uint64_t scan_hi;
        if (eboot->text_size > 0u && eboot->text_size < eboot->eboot_size) {
            scan_lo = eboot->eboot_base + eboot->text_size;
        }
        scan_hi = scan_lo + OPTI_GOT_DATA_SCAN_MAX;
        if (scan_hi > eboot_end) {
            scan_hi = eboot_end;
        }
        return scan_got_range_ps5(pid, scan_lo, scan_hi,
                                  targets, n_targets, got_va_out, orig_va_out, matched_idx_out);
    }
    return -1;
}

/* Single-target Tier 2 dlsym/NID -> eboot GOT slot scanner (fast fallback when dynsec == 0) */
static uint64_t find_aux_got_tier2_ps5(int32_t                 pid,
                                       const OptiPs5EbootInfo *eboot,
                                       const char *const      *libs1,
                                       size_t                  nlibs1,
                                       const char *const      *libs2,
                                       size_t                  nlibs2,
                                       const char             *sym,
                                       const char             *nid) {
    uint64_t target = 0u;
    uint64_t got_va = 0u;
    uint64_t orig   = 0u;

    if (pid <= 0 || !eboot) {
        return 0u;
    }
    if (libs1 && nlibs1 > 0u) {
        if (sym && sym[0]) {
            target = resolve_ps5_sym_libs(pid, libs1, nlibs1, sym);
        }
        if (target == 0u && nid && nid[0]) {
            target = resolve_ps5_nid_libs(pid, libs1, nlibs1, nid);
        }
    }
    if (target == 0u && libs2 && nlibs2 > 0u) {
        if (sym && sym[0]) {
            target = resolve_ps5_sym_libs(pid, libs2, nlibs2, sym);
        }
        if (target == 0u && nid && nid[0]) {
            target = resolve_ps5_nid_libs(pid, libs2, nlibs2, nid);
        }
    }
    if (target == 0u) {
        return 0u;
    }
    if (scan_eboot_got_targets_ps5(pid, eboot, &target, 1u, &got_va, &orig, NULL) == 0) {
        return got_va;
    }
    return 0u;
}

/*
 * 3-Tier universal flip GOT discovery with boot-timing poll:
 *  Tier 1: Byte-verified optional profile FF 25 PLT stub + GOT RVA hint
 *  Tier 2: Universal kernel_dynlib_dlsym (+ verified NID fallback) scan for
 *          sceAgcDcbSetFlip (AGC 6-arg) or sceVideoOutSubmitFlip/2 (VideoOut 4-arg)
 *  Retry:  Polls up to 15s (60 x 250 ms) while game finishes lazy PLT binding
 */
static int find_flip_got_ps5(int32_t                 pid,
                             const OptiPs5EbootInfo *eboot,
                             const OptiProfile      *profile,
                             uint64_t               *got_va_out,
                             uint64_t               *orig_va_out,
                             uint8_t                *flip_is_agc_out,
                             int                    *external_fg_out) {
    int attempt;

    if (pid <= 0 || !eboot || eboot->eboot_base == 0u || eboot->eboot_size < 0x4000u ||
        !got_va_out || !orig_va_out) {
        return -1;
    }
    if (flip_is_agc_out) {
        *flip_is_agc_out = 0u;
    }
    if (external_fg_out) {
        *external_fg_out = 0;
    }

    for (attempt = 0; attempt < 60; ++attempt) {
        uint64_t         targets[3];
        OptiProcRunState pst = opti_proc_query_state(pid);
        if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
            return -20;
        }

        /* Strictly exclude sceAgcAcbSetFlip (ACB must remain strictly read-only!) */
        targets[0] = resolve_ps5_sym_libs(pid, k_ps5_agc, 2u, "sceAgcDcbSetFlip");
        if (targets[0] == 0u) {
            targets[0] = resolve_ps5_nid_libs(pid, k_ps5_agc, 2u, "YUeqkyT7mEQ");
        }
        targets[1] = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutSubmitFlip");
        if (targets[1] == 0u) {
            targets[1] = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "U46NwOiJpys");
        }
        targets[2] = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutSubmitFlip2");
        if (targets[2] == 0u) {
            targets[2] = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "OyhLgYOdHDE");
        }

        /* Tier 1: Byte-verified optional profile PLT stub -> GOT hint.
         * If an external FG tool (e.g. ViceTuner fg=1) already owns this GOT slot, flag
         * external_fg_out = 1 so Prism5 Flip Pacer stays in standby while still letting
         * our 1-shot bootstrap trampoline chain & immediately restore `orig_va_out`! */
        if (profile &&
            verify_plt_got_hint_ps5(pid, eboot,
                                    profile->vtable_hook.flip_stub_rva,
                                    profile->vtable_hook.flip_got_rva,
                                    got_va_out, orig_va_out) == 0) {
            const uint8_t is_agc = profile->vtable_hook.flip_is_agc_dcb ? 1u : 0u;
            if (flip_is_agc_out) {
                *flip_is_agc_out = is_agc;
            }
            if (is_external_fg_hook_va(*orig_va_out, eboot, targets, 3u)) {
                if (external_fg_out) {
                    *external_fg_out = 1;
                }
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "external FG hook detected on flip GOT %#llx -> %#llx (Prism5 Flip Pacer will stay in standby)",
                               (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
            } else {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "verified profile flip GOT at %#llx -> %#llx (is_agc=%u)",
                               (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out,
                               (unsigned)is_agc);
            }
            return 0;
        }

        /* Tier 1.5: Universal zero-INI dynsec NID -> GOT table (priority: AgcDcb > VoFlip > VoFlip2).
         * NEVER bind prism5_agc_set_flip_hook onto AgcAcbSetFlip (ACB is strictly read-only!). */
        if (eboot->has_dynsec_got_map) {
            static const struct {
                uint32_t dyn_idx;
                uint8_t  is_agc;
                uint32_t target_idx;
            } k_flip_prio[3] = {
                { OPTI_DYNHOOK_AGC_DCB_FLIP,    1u, 0u },
                { OPTI_DYNHOOK_VO_SUBMIT_FLIP,  0u, 1u },
                { OPTI_DYNHOOK_VO_SUBMIT_FLIP2, 0u, 2u }
            };
            size_t fp;
            for (fp = 0u; fp < 3u; ++fp) {
                const uint64_t gva = eboot->dynsec_got[k_flip_prio[fp].dyn_idx];
                uint64_t       cur = 0u;
                if (gva == 0u || opti_proc_mem_read(pid, gva, &cur, sizeof(cur)) != 0 || cur == 0u) {
                    continue;
                }
                if (is_external_got_va(cur, eboot)) {
                    *got_va_out  = gva;
                    *orig_va_out = cur;
                    if (flip_is_agc_out) {
                        *flip_is_agc_out = k_flip_prio[fp].is_agc;
                    }
                    if (is_external_fg_hook_va(cur, eboot, &targets[k_flip_prio[fp].target_idx], 1u)) {
                        if (external_fg_out) {
                            *external_fg_out = 1;
                        }
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                       "external FG hook detected on dynsec flip GOT %#llx -> %#llx (%s, standby)",
                                       (unsigned long long)gva, (unsigned long long)cur,
                                       g_opti_dynsec_nid_specs[k_flip_prio[fp].dyn_idx].name);
                    } else {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                       "discovered dynsec flip GOT at %#llx -> %#llx (%s, is_agc=%u)",
                                       (unsigned long long)gva, (unsigned long long)cur,
                                       g_opti_dynsec_nid_specs[k_flip_prio[fp].dyn_idx].name,
                                       (unsigned)k_flip_prio[fp].is_agc);
                    }
                    return 0;
                }
                /* If lazy-bound after initial settle attempts, allow resolving directly to Sony fn */
                if (attempt >= 8 && targets[k_flip_prio[fp].target_idx] != 0u) {
                    *got_va_out  = gva;
                    *orig_va_out = targets[k_flip_prio[fp].target_idx];
                    if (flip_is_agc_out) {
                        *flip_is_agc_out = k_flip_prio[fp].is_agc;
                    }
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                   "discovered lazy dynsec flip GOT at %#llx -> %#llx (%s, is_agc=%u)",
                                   (unsigned long long)gva, (unsigned long long)*orig_va_out,
                                   g_opti_dynsec_nid_specs[k_flip_prio[fp].dyn_idx].name,
                                   (unsigned)k_flip_prio[fp].is_agc);
                    return 0;
                }
            }
        }

        /* Tier 2: Universal kernel_dynlib_dlsym + verified NID fallback GOT scan (DCB/VO only!) */
        {
            int matched_idx = -1;
            if ((targets[0] != 0u || targets[1] != 0u || targets[2] != 0u) &&
                scan_eboot_got_targets_ps5(pid, eboot, targets, 3u,
                                           got_va_out, orig_va_out, &matched_idx) == 0) {
                const uint8_t is_agc = (matched_idx == 0) ? 1u : 0u;
                if (flip_is_agc_out) {
                    *flip_is_agc_out = is_agc;
                }
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "discovered universal flip GOT at %#llx -> %#llx (is_agc=%u)",
                               (unsigned long long)*got_va_out,
                               (unsigned long long)*orig_va_out,
                               (unsigned)is_agc);
                return 0;
            }
        }

        inject_sleep_ms(250u);
    }
    return -3;
}

/*
 * 2-Tier non-blocking discovery of sceVideoOutRegisterBuffers2 GOT slot:
 *  Tier 1: Byte-verified optional profile FF 25 PLT stub + GOT RVA hint
 *  Tier 2: Universal kernel_dynlib_dlsym (+ verified NID rKBUtgRrtbk fallback)
 *          GOT scan (.got.plt -> .data -> full eboot non-exec readable pages)
 * Non-fatal: returns -1 when unavailable or when an external FG tool owns the GOT.
 */
static int find_reg_bufs_got_ps5(int32_t                 pid,
                                 const OptiPs5EbootInfo *eboot,
                                 const OptiProfile      *profile,
                                 uint64_t               *got_va_out,
                                 uint64_t               *orig_va_out,
                                 int                    *external_fg_out) {
    uint64_t real_reg_fn = 0u;

    if (pid <= 0 || !eboot || eboot->eboot_base == 0u || eboot->eboot_size < 0x4000u ||
        !got_va_out || !orig_va_out) {
        return -1;
    }
    *got_va_out  = 0u;
    *orig_va_out = 0u;

    real_reg_fn = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutRegisterBuffers2");
    if (real_reg_fn == 0u) {
        real_reg_fn = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "rKBUtgRrtbk");
    }

    /* Tier 1: Byte-verified optional profile PLT stub -> GOT hint */
    if (profile &&
        verify_plt_got_hint_ps5(pid, eboot,
                                profile->vtable_hook.reg_bufs_stub_rva,
                                profile->vtable_hook.reg_bufs_got_rva,
                                got_va_out, orig_va_out) == 0) {
        if (is_external_fg_hook_va(*orig_va_out, eboot, &real_reg_fn, 1u)) {
            if (external_fg_out) {
                *external_fg_out = 1;
            }
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "external FG hook detected on RegisterBuffers2 GOT %#llx -> %#llx (expected %#llx) — refusing to overwrite",
                           (unsigned long long)*got_va_out,
                           (unsigned long long)*orig_va_out,
                           (unsigned long long)real_reg_fn);
            *got_va_out  = 0u;
            *orig_va_out = 0u;
            return -1;
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "verified profile RegisterBuffers2 GOT at %#llx -> %#llx",
                       (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
        return 0;
    }

    /* Tier 1.5: Universal zero-INI dynsec RegisterBuffers2 GOT (rKBUtgRrtbk) */
    if (eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2] != 0u) {
        const uint64_t gva = eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2];
        uint64_t       cur = 0u;
        if (opti_proc_mem_read(pid, gva, &cur, sizeof(cur)) == 0 && cur != 0u) {
            if (is_external_got_va(cur, eboot)) {
                if (is_external_fg_hook_va(cur, eboot, &real_reg_fn, 1u)) {
                    if (external_fg_out) {
                        *external_fg_out = 1;
                    }
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                   "external FG hook detected on dynsec RegisterBuffers2 GOT %#llx -> %#llx — refusing to overwrite",
                                   (unsigned long long)gva, (unsigned long long)cur);
                    return -1;
                }
                *got_va_out  = gva;
                *orig_va_out = cur;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "discovered dynsec RegisterBuffers2 GOT at %#llx -> %#llx",
                               (unsigned long long)gva, (unsigned long long)cur);
                return 0;
            }
        }
    }

    /* Tier 2: Universal kernel_dynlib_dlsym + verified NID rKBUtgRrtbk scan */
    {
        uint64_t targets[3];
        int      matched_idx = -1;
        targets[0] = real_reg_fn;
        targets[1] = 0u;
        targets[2] = 0u;
        if (targets[0] != 0u &&
            scan_eboot_got_targets_ps5(pid, eboot, targets, 1u,
                                       got_va_out, orig_va_out, &matched_idx) == 0) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "discovered universal RegisterBuffers2 GOT at %#llx -> %#llx",
                           (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
            return 0;
        }
    }

    opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                   "RegisterBuffers2 GOT not found (Tier A standalone scanout remains active)");
    return -1;
}

/*
 * Universal non-blocking discovery of sceVideoOutSetFlipRate GOT slot
 * (for 120 Hz rate >= 3 crash guard & FG flip-rate lock protection).
 */
static int find_set_flip_rate_got_ps5(int32_t                 pid,
                                      const OptiPs5EbootInfo *eboot,
                                      uint64_t               *got_va_out,
                                      uint64_t               *orig_va_out) {
    uint64_t targets[3];
    int      matched_idx = -1;

    if (pid <= 0 || !eboot || eboot->eboot_base == 0u || eboot->eboot_size < 0x4000u ||
        !got_va_out || !orig_va_out) {
        return -1;
    }
    *got_va_out  = 0u;
    *orig_va_out = 0u;

    targets[0] = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutSetFlipRate");
    if (targets[0] == 0u) {
        targets[0] = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "CBiu4mCE1DA");
    }
    targets[1] = 0u;
    targets[2] = 0u;

    if (targets[0] != 0u &&
        scan_eboot_got_targets_ps5(pid, eboot, targets, 1u,
                                   got_va_out, orig_va_out, &matched_idx) == 0) {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "discovered universal SetFlipRate GOT at %#llx -> %#llx",
                       (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
        return 0;
    }

    /* Tier 2: Universal dynsec NID (CBiu4mCE1DA) fallback — finds SetFlipRate GOT even when
     * already hooked by a co-existing tool (e.g. ViceTuner) and safely chains to it. */
    if (eboot->set_flip_rate_got_va != 0u) {
        uint64_t cur = 0u;
        if (opti_proc_mem_read(pid, eboot->set_flip_rate_got_va, &cur, sizeof(cur)) == 0 &&
            cur != 0u) {
            if (is_external_fg_hook_va(cur, eboot, targets, 1u)) {
                *got_va_out  = eboot->set_flip_rate_got_va;
                *orig_va_out = cur;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "SetFlipRate GOT already hooked by co-existing tool at %#llx -> %#llx (chaining)",
                               (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
                return 0;
            }
            if (targets[0] != 0u && cur == targets[0]) {
                *got_va_out  = eboot->set_flip_rate_got_va;
                *orig_va_out = cur;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "discovered dynsec SetFlipRate GOT at %#llx -> %#llx",
                               (unsigned long long)*got_va_out, (unsigned long long)*orig_va_out);
                return 0;
            }
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "SetFlipRate GOT at %#llx not yet bound (cur=%#llx) — skipping guard",
                           (unsigned long long)eboot->set_flip_rate_got_va,
                           (unsigned long long)cur);
        }
    }
    return -1;
}

/* Scan a bounded GOT range (16 KiB pages, skipping non-readable/exec pages) for ALL matches */
static uint32_t scan_got_all_ps5(int32_t  pid,
                                 uint64_t range_start,
                                 uint64_t range_end,
                                 uint64_t target_va,
                                 uint64_t out_slots[],
                                 uint32_t max_slots) {
    static uint64_t buf[2048]; /* 16 KiB = 1 PS5 VM page */
    uint64_t page;
    uint32_t found = 0u;

    if (pid <= 0 || target_va == 0u || !out_slots || max_slots == 0u ||
        range_start == 0u || range_end <= range_start) {
        return 0u;
    }
    range_start &= ~UINT64_C(0x3FFF);
    for (page = range_start; page + 0x4000u <= range_end && found < max_slots; page += 0x4000u) {
        const int prot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)page, 0x4000u);
        size_t    i;
        if (prot < 0 || (prot & PROT_READ) == 0 || (prot & PROT_EXEC) != 0) {
            continue;
        }
        if (opti_proc_mem_read(pid, page, buf, sizeof(buf)) != 0) {
            continue;
        }
        for (i = 0u; i < 2048u && found < max_slots; ++i) {
            if (buf[i] == target_va) {
                const uint64_t slot = page + (uint64_t)(i * 8u);
                uint32_t       k;
                int            dup = 0;
                for (k = 0u; k < found; ++k) {
                    if (out_slots[k] == slot) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) {
                    out_slots[found++] = slot;
                }
            }
        }
    }
    return found;
}

static int write_u64_verified_ps5(int32_t pid, uint64_t va, uint64_t val) {
    int tries;
    for (tries = 0; tries < 10; ++tries) {
        uint64_t rb = ~val;
        if (opti_proc_mem_write(pid, va, &val, sizeof(val)) == 0 &&
            opti_proc_mem_read(pid, va, &rb, sizeof(rb)) == 0 &&
            rb == val) {
            return 0;
        }
        inject_sleep_ms(20u);
    }
    return -1;
}
#endif /* __PROSPERO__ */

/* =========================================================================
 * 6. Full Self-Injector Lifecycle (attach / detach)
 * ========================================================================= */
static void set_inject_status(OptiInjectSession *sess, int32_t rc, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
static void set_inject_status(OptiInjectSession *sess, int32_t rc, const char *fmt, ...) {
    va_list ap;
    if (!sess) {
        return;
    }
    sess->last_error = rc;
    if (!fmt) {
        sess->last_detail[0] = '\0';
        return;
    }
    va_start(ap, fmt);
    vsnprintf(sess->last_detail, sizeof(sess->last_detail), fmt, ap);
    va_end(ap);
}

static int write_file_atomic(const char *path, const void *data, size_t len) {
    char        tmp_path[640];
    FILE       *f;
    int         fd;
    int         saved_errno = 0;
    const char *step        = "args";

    if (!path || !data || len == 0u) {
        return -1;
    }
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid()) < (int)sizeof(tmp_path)) {
        step = "tmp_open";
        f    = fopen(tmp_path, "wb");
        if (f) {
            int ok = 1;
            if (fwrite(data, 1u, len, f) != len) {
                saved_errno = errno;
                step        = "tmp_write";
                ok          = 0;
            } else if (fflush(f) != 0) {
                saved_errno = errno;
                step        = "tmp_flush";
                ok          = 0;
            } else {
                fd = fileno(f);
                if (fd >= 0) {
                    (void)fsync(fd);
                }
            }
            if (fclose(f) != 0 && ok) {
                saved_errno = errno;
                step        = "tmp_close";
                ok          = 0;
            }
            if (ok) {
                (void)chmod(tmp_path, 0666);
                if (rename(tmp_path, path) == 0) {
                    (void)chmod(path, 0666);
                    return 0;
                }
                saved_errno = errno;
                step        = "rename";
            }
            (void)remove(tmp_path);
        } else {
            saved_errno = errno;
        }
    }

    /* Preserve the previous file on any temporary write or rename failure. */
    opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                   "write_file_atomic(%s) failed at %s (errno=%d: %s)",
                   path, step, saved_errno, strerror(saved_errno));
    errno = saved_errno;
    return -1;
}

#ifdef __PROSPERO__
static int ps5_nmount_nullfs(const char *src_dir,
                             const char *mnt_point,
                             const char *src_key) {
    struct iovec iov[6];
    char         k_fstype[] = "fstype";
    char         v_fstype[] = "nullfs";
    char         k_fspath[] = "fspath";
    char         k_src[16];
    char         v_fspath[256];
    char         v_src[256];

    if (!src_dir || !mnt_point || !src_key ||
        snprintf(k_src, sizeof(k_src), "%s", src_key) >= (int)sizeof(k_src) ||
        snprintf(v_fspath, sizeof(v_fspath), "%s", mnt_point) >= (int)sizeof(v_fspath) ||
        snprintf(v_src, sizeof(v_src), "%s", src_dir) >= (int)sizeof(v_src)) {
        return -1;
    }

    iov[0].iov_base = k_fstype; iov[0].iov_len = sizeof(k_fstype);
    iov[1].iov_base = v_fstype; iov[1].iov_len = sizeof(v_fstype);
    iov[2].iov_base = k_fspath; iov[2].iov_len = sizeof(k_fspath);
    iov[3].iov_base = v_fspath; iov[3].iov_len = strlen(v_fspath) + 1u;
    iov[4].iov_base = k_src;    iov[4].iov_len = strlen(k_src) + 1u;
    iov[5].iov_base = v_src;    iov[5].iov_len = strlen(v_src) + 1u;
    return (int)syscall(SYS_nmount, iov, 6u, 0);
}

/* Reject host-escaping symlinks inside a chroot sandbox (e.g. <sb>/data -> /user/data),
 * which fool unjailed stat() into seeing host ipc.shm while chrooted open() gets ENOENT. */
static int sandbox_path_has_symlink(const char *sb_dir, const char *cand) {
    char        probe[256];
    struct stat lst;
    const char *slash2;

    if (!sb_dir || !cand || cand[0] != '/') {
        return 0;
    }
    slash2 = strchr(cand + 1, '/');
    if (slash2) {
        const size_t comp_len = (size_t)(slash2 - cand);
        if (comp_len > 1u && comp_len <= 95u &&
            snprintf(probe, sizeof(probe), "%.155s%.*s",
                     sb_dir, (int)comp_len, cand) < (int)sizeof(probe) &&
            lstat(probe, &lst) == 0 && S_ISLNK(lst.st_mode)) {
            return 1;
        }
    }
    if (snprintf(probe, sizeof(probe), "%.155s%.95s", sb_dir, cand) < (int)sizeof(probe) &&
        lstat(probe, &lst) == 0 && S_ISLNK(lst.st_mode)) {
        return 1;
    }
    return 0;
}

/*
 * Expose <data_dir> (resolved via realpath, e.g. /user/data/prism5) inside every active
 * chroot sandbox (/mnt/sandbox/<TitleID>_* -> {data/prism5,temp0/prism5,download0/prism5,prism5})
 * via 6-iovec FreeBSD nullfs so sandboxed & multi-sandbox titles (e.g. CoD HQ _000/_001)
 * work without ShadowMount+.
 */
static void ensure_sandbox_data_mount_ps5(OptiInjectSession *sess,
                                          const char        *title_id,
                                          const char        *data_dir) {
    char        sb_dirs[OPTI_MAX_SANDBOX_MOUNTS][160];
    size_t      sb_count      = 0u;
    char        real_src[256];
    char        host_shm[320];
    char        mnt_dir[256];
    char        cand_shm[320];
    const char *cands[4];
    const char *chosen_gdir   = NULL;
    struct stat st_host;
    struct stat st_sb;
    int         have_host_shm = 0;
    int         open_err      = 0;
    int         last_rc1      = 0;
    int         last_rc2      = 0;
    int         last_e1       = 0;
    int         last_e2       = 0;
    size_t      already_ok    = 0u;
    size_t      mounted_cnt   = 0u;
    size_t      si;
    size_t      ci;

    if (!sess || !title_id || !title_id[0] || !data_dir || data_dir[0] != '/') {
        return;
    }
    if (sess->game_data_dir[0] == '\0') {
        (void)snprintf(sess->game_data_dir, sizeof(sess->game_data_dir), "%.127s", data_dir);
    }
    if (sess->sandbox_mount_count > 0u) {
        return;
    }

    /* 1. Resolve real host path (/data/prism5 -> /user/data/prism5) & ensure world permissions */
    {
        char *rp = realpath(data_dir, NULL);
        if (rp && rp[0] == '/' &&
            snprintf(real_src, sizeof(real_src), "%s", rp) < (int)sizeof(real_src)) {
            free(rp);
        } else {
            if (rp) {
                free(rp);
            }
            if (strncmp(data_dir, "/data/", 6u) == 0 &&
                snprintf(real_src, sizeof(real_src), "/user%s", data_dir) < (int)sizeof(real_src) &&
                stat(real_src, &st_host) == 0 && S_ISDIR(st_host.st_mode)) {
                /* Resolved /data -> /user/data symlink */
            } else {
                (void)snprintf(real_src, sizeof(real_src), "%.255s", data_dir);
            }
        }
    }
    (void)chmod(real_src, 0777);
    if (snprintf(host_shm, sizeof(host_shm), "%.240s/ipc.shm", real_src) < (int)sizeof(host_shm) &&
        stat(host_shm, &st_host) == 0) {
        have_host_shm = 1;
        (void)chmod(host_shm, 0666);
    }

    /* 2. Locate ALL active /mnt/sandbox/<TitleID>_* directories (multi-sandbox safe) */
    {
        DIR *dir;
        errno = 0;
        dir   = opendir("/mnt/sandbox");
        if (dir) {
            char           pfx[20];
            size_t         plen;
            struct dirent *de;
            snprintf(pfx, sizeof(pfx), "%.15s_", title_id);
            plen = strlen(pfx);
            while (sb_count < OPTI_MAX_SANDBOX_MOUNTS && (de = readdir(dir)) != NULL) {
                if (strncmp(de->d_name, pfx, plen) == 0 &&
                    snprintf(sb_dirs[sb_count], sizeof(sb_dirs[0]), "/mnt/sandbox/%.64s",
                             de->d_name) < (int)sizeof(sb_dirs[0]) &&
                    stat(sb_dirs[sb_count], &st_sb) == 0 && S_ISDIR(st_sb.st_mode)) {
                    sb_count++;
                }
            }
            closedir(dir);
        } else {
            open_err = errno;
        }
        if (sb_count == 0u &&
            snprintf(sb_dirs[0], sizeof(sb_dirs[0]), "/mnt/sandbox/%.15s_000", title_id) <
                (int)sizeof(sb_dirs[0]) &&
            stat(sb_dirs[0], &st_sb) == 0 && S_ISDIR(st_sb.st_mode)) {
            sb_count = 1u;
        }
    }
    if (sb_count == 0u) {
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                       "sandbox: no /mnt/sandbox/%.15s_* directory found (opendir errno=%d)",
                       title_id, open_err);
        return;
    }

    cands[0] = data_dir;
    cands[1] = "/temp0/prism5";
    cands[2] = "/download0/prism5";
    cands[3] = "/prism5";

    for (si = 0u; si < sb_count; ++si) {
        int sb_ready = 0;

        /* 3. Skip mounting into sb_dirs[si] if ipc.shm already shares inode+size without symlink escape */
        if (have_host_shm) {
            for (ci = 0u; ci < 4u; ++ci) {
                if (sandbox_path_has_symlink(sb_dirs[si], cands[ci])) {
                    continue;
                }
                if (snprintf(mnt_dir, sizeof(mnt_dir), "%.155s%.95s", sb_dirs[si], cands[ci]) <
                        (int)sizeof(mnt_dir) &&
                    snprintf(cand_shm, sizeof(cand_shm), "%.255s/ipc.shm", mnt_dir) <
                        (int)sizeof(cand_shm) &&
                    stat(cand_shm, &st_sb) == 0 &&
                    st_host.st_ino == st_sb.st_ino && st_host.st_size == st_sb.st_size) {
                    already_ok++;
                    if (!chosen_gdir) {
                        chosen_gdir = cands[ci];
                    }
                    sb_ready = 1;
                    break;
                }
            }
        }
        if (sb_ready) {
            continue;
        }

        /* 4. Try clean 6-iovec nullfs mount across preferred -> data -> temp0 -> download0 -> root */
        for (ci = 0u; ci < 5u; ++ci) {
            const char *try_cand = (ci == 0u) ? chosen_gdir : cands[ci - 1u];
            int         rc1;
            int         rc2 = 0;
            int         e1;
            int         e2  = 0;
            if (!try_cand || (ci > 0u && chosen_gdir && strcmp(try_cand, chosen_gdir) == 0)) {
                continue;
            }
            if (sandbox_path_has_symlink(sb_dirs[si], try_cand)) {
                continue;
            }
            if (snprintf(mnt_dir, sizeof(mnt_dir), "%.155s%.95s", sb_dirs[si], try_cand) >=
                (int)sizeof(mnt_dir)) {
                continue;
            }
            (void)opti_core_mkdir_p(mnt_dir);
            (void)chmod(mnt_dir, 0777);
            errno = 0;
            rc1   = ps5_nmount_nullfs(real_src, mnt_dir, "target");
            e1    = errno;
            if (rc1 != 0) {
                errno = 0;
                rc2   = ps5_nmount_nullfs(real_src, mnt_dir, "from");
                e2    = errno;
            }
            last_rc1 = rc1;
            last_rc2 = rc2;
            last_e1  = e1;
            last_e2  = e2;
            if (rc1 == 0 || rc2 == 0) {
                (void)chmod(mnt_dir, 0777);
                if (sess->sandbox_mount_count < OPTI_MAX_SANDBOX_MOUNTS) {
                    (void)snprintf(sess->sandbox_mount_paths[sess->sandbox_mount_count],
                                   sizeof(sess->sandbox_mount_paths[0]), "%s", mnt_dir);
                    sess->sandbox_mount_count++;
                }
                if (!chosen_gdir) {
                    chosen_gdir = try_cand;
                }
                mounted_cnt++;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "sandbox nullfs mounted %s -> %s (in-game %s)",
                               real_src, mnt_dir, try_cand);
                break;
            }
        }
    }

    if (chosen_gdir) {
        (void)snprintf(sess->game_data_dir, sizeof(sess->game_data_dir), "%.127s", chosen_gdir);
    }
    if (mounted_cnt == 0u && already_ok > 0u) {
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "sandbox data already visible (%s across %zu/%zu sandboxes)",
                       sess->game_data_dir, already_ok, sb_count);
    } else if (mounted_cnt == 0u) {
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                       "sandbox nullfs unavailable for %s in %s (sb=%zu last rc=%d/%d errno=%d/%d)",
                       real_src, sb_dirs[0], sb_count, last_rc1, last_rc2, last_e1, last_e2);
    }
}
#endif /* __PROSPERO__ */

static int title_diet_build_path(const char *data_dir,
                                 const char *title_id,
                                 const char *ext,
                                 char       *out,
                                 size_t      out_cap) {
    size_t i;
    if (!data_dir || !data_dir[0] || !title_id || !title_id[0] || !ext || !ext[0] ||
        !out || out_cap == 0u) {
        return -1;
    }
    for (i = 0u; title_id[i] != '\0'; ++i) {
        const char c = title_id[i];
        if (c == '/' || c == '\\' || c == '.') {
            return -1;
        }
    }
    if (snprintf(out, out_cap, "%.511s/tight_dmem/%.15s.%s", data_dir, title_id, ext) >= (int)out_cap) {
        return -1;
    }
    return 0;
}

int opti_title_has_early_diet_nodiet(const char *data_dir, const char *title_id) {
    char     path[576];
    char     line[96];
    FILE    *f;
    uint32_t policy_ver = 0u;

    if (title_diet_build_path(data_dir, title_id, "nodiet", path, sizeof(path)) != 0) {
        return 0;
    }
    f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        unsigned v = 0u;
        if (sscanf(line, "policy_ver=%u", &v) == 1) {
            policy_ver = (uint32_t)v;
        }
    }
    (void)fclose(f);
    /* Legacy unversioned .nodiet files from older builds (e.g. pre-floor-fix)
     * expire automatically; existing v2+ markers always remain authoritative. */
    return (policy_ver >= OPTI_EARLY_DIET_POLICY_VER) ? 1 : 0;
}

int opti_title_should_arm_auto_early_diet(const char *data_dir, const char *title_id) {
    char        path[576];
    struct stat st;
    if (opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", path, sizeof(path)) != 0) {
        return 0;
    }
    return (stat(path, &st) == 0) ? 1 : 0;
}

uint64_t opti_title_early_diet_max_cut_bytes(const char *data_dir, const char *title_id) {
    char     path[576];
    char     line[64];
    FILE    *f;
    uint32_t max_mib = 0u;

    if (opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0u;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", path, sizeof(path)) != 0) {
        return 0u;
    }
    f = fopen(path, "r");
    if (!f) {
        return 0u;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        unsigned v = 0u;
        if (sscanf(line, "max_cut_mib=%u", &v) == 1 && v >= 512u && v <= 1024u) {
            max_mib = (uint32_t)v;
        }
    }
    (void)fclose(f);
    return (max_mib > 0u) ? ((uint64_t)max_mib << 20) : 0u;
}

uint64_t opti_title_early_diet_cut_bytes(const char *data_dir, const char *title_id) {
    char     path[576];
    char     line[64];
    FILE    *f;
    uint32_t cut_mib = 768u;
    uint32_t max_mib = 0u;

    if (opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0u;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", path, sizeof(path)) != 0) {
        return 0u;
    }
    f = fopen(path, "r");
    if (!f) {
        return 0u;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        unsigned v = 0u;
        if (sscanf(line, "cut_mib=%u", &v) == 1 && v >= 512u && v <= 1024u) {
            cut_mib = (uint32_t)v;
        } else if (sscanf(line, "max_cut_mib=%u", &v) == 1 && v >= 512u && v <= 1024u) {
            max_mib = (uint32_t)v;
        }
    }
    (void)fclose(f);
    if (max_mib > 0u && cut_mib > max_mib) {
        cut_mib = max_mib;
    }
    return (uint64_t)cut_mib << 20;
}

int opti_title_mark_tight_dmem(const char *data_dir,
                               const char *title_id,
                               uint32_t    free_mib,
                               int         allow_disk) {
    char        dir[544];
    char        path[576];
    char        nodiet_path[576];
    struct stat st;
    FILE       *f;

    if (!allow_disk || opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", path, sizeof(path)) != 0 ||
        title_diet_build_path(data_dir, title_id, "nodiet", nodiet_path, sizeof(nodiet_path)) != 0 ||
        snprintf(dir, sizeof(dir), "%.511s/tight_dmem", data_dir) >= (int)sizeof(dir)) {
        return -1;
    }
    /* Remove any expired legacy .nodiet tombstone now that current policy allows diet */
    (void)remove(nodiet_path);
    if (stat(path, &st) == 0) {
        return 0;
    }
    (void)opti_core_mkdir_p(dir);
    f = fopen(path, "w");
    if (!f) {
        return -1;
    }
    (void)fprintf(f, "free_mib=%u\ncut_mib=768\n", (unsigned)free_mib);
    (void)fclose(f);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                   "tight DMEM detected on %s (free=%u MiB < 640 MiB); armed automatic early DMEM diet for next launch",
                   title_id, (unsigned)free_mib);
    return 1;
}

int opti_title_escalate_tight_dmem(const char *data_dir,
                                   const char *title_id,
                                   uint32_t    free_mib,
                                   int         allow_disk) {
    char     dir[544];
    char     path[576];
    uint64_t cur_cut;
    uint64_t max_cut;
    FILE    *f;

    if (!allow_disk || opti_title_has_early_diet_nodiet(data_dir, title_id)) {
        return 0;
    }
    max_cut = opti_title_early_diet_max_cut_bytes(data_dir, title_id);
    if (max_cut > 0u && max_cut < (UINT64_C(1024) << 20)) {
        return 0; /* Title already stepped down below 1024 MiB after a high-floor boot crash */
    }
    cur_cut = opti_title_early_diet_cut_bytes(data_dir, title_id);
    if (cur_cut >= (UINT64_C(1024) << 20)) {
        return 0;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", path, sizeof(path)) != 0 ||
        snprintf(dir, sizeof(dir), "%.511s/tight_dmem", data_dir) >= (int)sizeof(dir)) {
        return -1;
    }
    (void)opti_core_mkdir_p(dir);
    f = fopen(path, "w");
    if (!f) {
        return -1;
    }
    (void)fprintf(f, "free_mib=%u\ncut_mib=1024\n", (unsigned)free_mib);
    (void)fclose(f);
    opti_core_logf((uint8_t)OPTI_LOG_INFO, "loader",
                   "tight DMEM persisted on %s (free=%u MiB) with early diet active; escalated auto diet to 1024 MiB for next launch",
                   title_id, (unsigned)free_mib);
    return 1;
}

int opti_title_mark_early_diet_crash(const char *data_dir,
                                     const char *title_id,
                                     int         allow_disk) {
    char  dir[544];
    char  flag_path[576];
    char  nodiet_path[576];
    FILE *f;

    if (!allow_disk) {
        return -1;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", flag_path, sizeof(flag_path)) != 0 ||
        title_diet_build_path(data_dir, title_id, "nodiet", nodiet_path, sizeof(nodiet_path)) != 0 ||
        snprintf(dir, sizeof(dir), "%.511s/tight_dmem", data_dir) >= (int)sizeof(dir)) {
        return -1;
    }
    (void)remove(flag_path);
    (void)opti_core_mkdir_p(dir);
    f = fopen(nodiet_path, "w");
    if (!f) {
        return -1;
    }
    (void)fprintf(f, "policy_ver=%u\nreason=boot_crash_before_flip\n",
                  (unsigned)OPTI_EARLY_DIET_POLICY_VER);
    (void)fclose(f);
    opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                   "early DMEM diet boot crash detected on %s; disabled early diet for this title (policy v%u)",
                   title_id, (unsigned)OPTI_EARLY_DIET_POLICY_VER);
    return 0;
}

int opti_title_handle_early_diet_crash(const char *data_dir,
                                       const char *title_id,
                                       uint64_t    failed_cut_bytes,
                                       int         allow_disk) {
    char  dir[544];
    char  flag_path[576];
    char  nodiet_path[576];
    FILE *f;

    if (!allow_disk) {
        return -1;
    }
    if (title_diet_build_path(data_dir, title_id, "flag", flag_path, sizeof(flag_path)) != 0 ||
        title_diet_build_path(data_dir, title_id, "nodiet", nodiet_path, sizeof(nodiet_path)) != 0 ||
        snprintf(dir, sizeof(dir), "%.511s/tight_dmem", data_dir) >= (int)sizeof(dir)) {
        return -1;
    }
    /* Single-step fallback: if a >=1024 MiB cut (384 MiB floor) failed at boot, step down
     * once to capped 768 MiB (256 MiB floor) instead of immediately dropping to 0 MiB standby.
     * If the 768 MiB tier also fails at boot, write terminal current-policy .nodiet. */
    if (failed_cut_bytes > (UINT64_C(768) << 20)) {
        (void)remove(nodiet_path);
        (void)opti_core_mkdir_p(dir);
        f = fopen(flag_path, "w");
        if (!f) {
            return opti_title_mark_early_diet_crash(data_dir, title_id, allow_disk);
        }
        (void)fprintf(f, "free_mib=0\ncut_mib=768\nmax_cut_mib=768\n");
        (void)fclose(f);
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "loader",
                       "early DMEM diet (%u MiB) boot crash on %s; stepping down to capped 768 MiB (256 MiB floor) for next launch",
                       (unsigned)(failed_cut_bytes >> 20), title_id);
        return 1;
    }
    return opti_title_mark_early_diet_crash(data_dir, title_id, allow_disk);
}

static int early_diet_teardown_is_boot_crash_impl(int                         injected,
                                                  uint32_t                    loader_spawned,
                                                  int                         saw_frames,
                                                  uint64_t                    attach_done_ms,
                                                  uint64_t                    now_ms,
                                                  uint64_t                    game_heartbeat_ms,
                                                  uint32_t                    cfg_upscaler,
                                                  uint32_t                    cfg_fg_mode,
                                                  const OptiRuntimeTelemetry *last_tel,
                                                  int                         early_diet_cut_active) {
    int zero_frames = !saw_frames;
    int early_exit;

    if (!injected && loader_spawned == 0u) {
        return 1; /* Died before reaching first flip/submit trigger; delayed teardown still protects */
    }
    if (saw_frames) {
        return 0;
    }
    if (injected) {
        if (last_tel) {
            if (last_tel->gpu.frames_processed > 0u ||
                last_tel->fg_flips_presented > 0u ||
                last_tel->real_dispatches > 0u) {
                return 0;
            }
            /* Low-DMEM safe standby intentionally skips flip pacer & adapters; user restart is not a crash */
            if ((last_tel->dmem_free_known && last_tel->dmem_free_bytes <= (UINT64_C(96) << 20)) ||
                strstr(last_tel->fg_pacer_detail, "low DMEM") != NULL) {
                return 0;
            }
        }
        /* Pure passthrough (upscaler=OFF && fg=OFF) legitimately has zero active dispatches.
         * An active early-diet cut (HFW03) overrides this for quick failures; clean close,
         * safe standby and processed frames are already exempted above/below. */
        if (!early_diet_cut_active &&
            cfg_upscaler == (uint32_t)OPTI_UPSCALER_OFF &&
            cfg_fg_mode == (uint32_t)OPTI_FG_OFF) {
            return 0;
        }
        /* Live module heartbeat ticking up to exit indicates a clean user close, not a CE-108255-1 hang */
        if (attach_done_ms > 0u &&
            game_heartbeat_ms > attach_done_ms + 3000u &&
            now_ms >= game_heartbeat_ms &&
            (now_ms - game_heartbeat_ms) < 2500u) {
            return 0;
        }
    }

    early_exit = (attach_done_ms == 0u ||
                  (now_ms >= attach_done_ms &&
                   (now_ms - attach_done_ms) <= OPTI_EARLY_DIET_BOOT_WATCH_MS))
                     ? 1
                     : 0;
    if (injected && !early_exit && attach_done_ms > 0u &&
        (game_heartbeat_ms == 0u || game_heartbeat_ms < attach_done_ms ||
         (game_heartbeat_ms - attach_done_ms) <= OPTI_EARLY_DIET_BOOT_WATCH_MS)) {
        early_exit = 1; /* Game froze on CE-108255-1 within 20 s */
    }
    return (zero_frames && early_exit) ? 1 : 0;
}

int opti_early_diet_teardown_is_boot_crash(int                         injected,
                                           uint32_t                    loader_spawned,
                                           int                         saw_frames,
                                           uint64_t                    attach_done_ms,
                                           uint64_t                    now_ms,
                                           uint64_t                    game_heartbeat_ms,
                                           uint32_t                    cfg_upscaler,
                                           uint32_t                    cfg_fg_mode,
                                           const OptiRuntimeTelemetry *last_tel) {
    return early_diet_teardown_is_boot_crash_impl(injected, loader_spawned, saw_frames,
                                                  attach_done_ms, now_ms, game_heartbeat_ms,
                                                  cfg_upscaler, cfg_fg_mode, last_tel, 0);
}

int opti_early_diet_teardown_is_boot_crash_ex(int                         injected,
                                              uint32_t                    loader_spawned,
                                              int                         saw_frames,
                                              uint64_t                    attach_done_ms,
                                              uint64_t                    now_ms,
                                              uint64_t                    game_heartbeat_ms,
                                              uint32_t                    cfg_upscaler,
                                              uint32_t                    cfg_fg_mode,
                                              const OptiRuntimeTelemetry *last_tel,
                                              int                         early_diet_cut_active) {
    return early_diet_teardown_is_boot_crash_impl(injected, loader_spawned, saw_frames,
                                                  attach_done_ms, now_ms, game_heartbeat_ms,
                                                  cfg_upscaler, cfg_fg_mode, last_tel,
                                                  early_diet_cut_active);
}

OptiDmemDietLookupPlan opti_dmem_diet_lookup_plan(int      dmem_tables_complete,
                                                  uint32_t candidate_count) {
    if (candidate_count > 0u) {
        return OPTI_DMEM_DIET_LOOKUP_DIRECT;
    }
    return dmem_tables_complete ? OPTI_DMEM_DIET_LOOKUP_SKIP
                                : OPTI_DMEM_DIET_LOOKUP_SCAN;
}

OptiDmemDietResolveResult opti_dmem_diet_resolve_result(OptiDmemDietLookupPlan plan,
                                                        uint32_t usable_count) {
    if (usable_count > 0u) {
        return OPTI_DMEM_DIET_RESOLVE_HOOK;
    }
    return (plan == OPTI_DMEM_DIET_LOOKUP_SCAN)
               ? OPTI_DMEM_DIET_RESOLVE_RETRY
               : OPTI_DMEM_DIET_RESOLVE_SKIP;
}

int opti_dmem_diet_early_should_retry(uint32_t completed_attempts) {
    return completed_attempts < OPTI_DMEM_DIET_EARLY_RETRY_LIMIT;
}

uint64_t opti_dmem_diet_floor_bytes(uint64_t cut_bytes) {
    const uint64_t half_cut = (cut_bytes / 2u) & ~UINT64_C(0x1FFFFF);
    const uint64_t cap      = (cut_bytes >= (UINT64_C(1024) << 20))
                                  ? (UINT64_C(384) << 20)
                                  : (UINT64_C(256) << 20);
    return (half_cut > cap) ? cap : half_cut;
}

uint64_t opti_dmem_diet_on_cut_bytes(uint64_t title_max_cut_bytes, uint32_t cfg_upscaler) {
    /* When Upscaler is OFF (FG-only or passthrough), Prism5 needs no upscaler VRAM pool:
     * cap early diet to 768 MiB (256 MiB rescue floor instead of 384 MiB) so tight Base PS5
     * titles keep +128 MiB of Direct Memory while still reserving 256 MiB for FG. */
    const uint64_t base_cap = (cfg_upscaler == (uint32_t)OPTI_UPSCALER_OFF)
                                  ? (UINT64_C(768) << 20)
                                  : (UINT64_C(1024) << 20);
    return (title_max_cut_bytes > 0u && title_max_cut_bytes < base_cap)
               ? title_max_cut_bytes
               : base_cap;
}

int opti_dmem_diet_rtld_ready(int      have_get,
                              int      get_external,
                              int      have_avail,
                              int      avail_external,
                              int      have_alloc,
                              int      alloc_external,
                              int      relro_locked,
                              uint32_t sibling_bound_steps) {
    int all_bound;
    int any_bound;
    if (!have_get && !have_avail && !have_alloc) {
        return 0;
    }
    all_bound = (!have_get || get_external) &&
                (!have_avail || avail_external) &&
                (!have_alloc || alloc_external);
    if (all_bound) {
        return 1;
    }
    /* PS5 maps PT_SCE_RELRO read-only at execve BEFORE rtld runs mprotect(RW)->relocate->mprotect(RO).
     * Never treat an unrelocated read-only page (zero bound GOT slots) as post-rtld completion! */
    any_bound = (have_get && get_external) ||
                (have_avail && avail_external) ||
                (have_alloc && alloc_external) ||
                (sibling_bound_steps >= 1u);
    if (relro_locked && any_bound) {
        return 1;
    }
    if (sibling_bound_steps >= 4u) {
        return 1;
    }
    return 0;
}

int opti_early_reg_rtld_ready(int      have_reg_got,
                              int      reg_external,
                              int      real_fn_ready,
                              int      relro_locked,
                              uint32_t sibling_bound_steps) {
    if (!have_reg_got) {
        return 0;
    }
    /* Already externally bound by rtld (prefer real_fn_ready for external-FG check, or proceed
     * after 2 sibling steps if dlsym lags). */
    if (reg_external && (real_fn_ready || sibling_bound_steps >= 2u)) {
        return 1;
    }
    /* Genuine lazy PLT only AFTER rtld completed relocation (never patch pre-rtld RO RELRO!). */
    if (real_fn_ready && relro_locked && sibling_bound_steps >= 1u) {
        return 1;
    }
    if (real_fn_ready && sibling_bound_steps >= 4u) {
        return 1;
    }
    return 0;
}

int opti_injector_install_early_dmem_diet(OptiInjectSession      *sess,
                                          int32_t                 pid,
                                          const OptiPs5EbootInfo *eboot,
                                          uint64_t                daemon_dmem_total,
                                          uint64_t                cut_bytes,
                                          int                    *early_frozen_inout) {
    if (!sess || pid <= 0 || !eboot || cut_bytes < (UINT64_C(128) << 20)) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        OptiDmemDietData data;
        uint8_t          get_stub[128];
        uint8_t          avail_stub[64];
        uint8_t          alloc_stub[240];
        uint8_t          alloc_main_stub[192];
        size_t           get_len;
        size_t           avail_len;
        size_t           alloc_len;
        size_t           alloc_main_len;
        uint64_t         base_va;
        uint64_t         get_va;
        uint64_t         avail_va;
        uint64_t         alloc_va;
        uint64_t         alloc_main_va;
        uint64_t         data_va;
        uint64_t         cand_get   = 0u;
        uint64_t         cand_av    = 0u;
        uint64_t         cand_al    = 0u;
        uint64_t         cand_am    = 0u;
        uint64_t         got_get    = 0u;
        uint64_t         got_avail  = 0u;
        uint64_t         got_alloc  = 0u;
        uint64_t         got_amain  = 0u;
        uint64_t         orig_get   = 0u;
        uint64_t         orig_av    = 0u;
        uint64_t         orig_al    = 0u;
        uint64_t         orig_am    = 0u;
        uint32_t         hooked     = 0u;
        uint32_t         lazy_get   = 0u;
        uint32_t         lazy_alloc = 0u;
        int              relro_seen = 0;
        uint32_t         rtld_steps = 0u;
        (void)daemon_dmem_total;

        if (early_frozen_inout && *early_frozen_inout) {
            (void)kill((pid_t)pid, SIGCONT);
            *early_frozen_inout = 0;
        }

        if (eboot->cave_va == 0u || eboot->cave_len < 0x1000u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "dmem_diet: skipped (cave unavailable: %zu B)", eboot->cave_len);
            return -1;
        }
        /* Reserve [cave_end - 2048 .. cave_end - 1280) (768 B), strictly clear of
         * early_reg [cave_end - 1280 .. cave_end - 768), force120 [cave_end - 768 .. cave_end),
         * and slots[0..2]. */
        base_va       = (eboot->cave_va + (uint64_t)eboot->cave_len - 2048u) & ~UINT64_C(63);
        get_va        = base_va;
        avail_va      = base_va + 128u;
        alloc_va      = base_va + 192u;
        alloc_main_va = base_va + 432u;
        data_va       = base_va + 624u;

        memset(&data, 0, sizeof(data));
        data.fn_get_size = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelGetDirectMemorySize");
        if (!data.fn_get_size) {
            data.fn_get_size = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "pO96TwzOm5E");
        }
        data.fn_avail = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelAvailableDirectMemorySize");
        if (!data.fn_avail) {
            data.fn_avail = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "C0f7TJcbfac");
        }
        data.fn_alloc = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelAllocateDirectMemory");
        if (!data.fn_alloc) {
            data.fn_alloc = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "rTXw65xmLIA");
        }
        data.fn_alloc_main = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelAllocateMainDirectMemory");
        if (!data.fn_alloc_main) {
            data.fn_alloc_main = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "B+vc2AO2Zrc");
        }
        if (!data.fn_get_size && !data.fn_avail && !data.fn_alloc && !data.fn_alloc_main) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "dmem_diet: skipped (libkernel DMEM symbols unavailable)");
            return -2;
        }

        cut_bytes        = (cut_bytes + UINT64_C(0x1FFFFF)) & ~UINT64_C(0x1FFFFF);
        data.cut_bytes   = cut_bytes;
        /* Hard reserve floor enforced even during bounded rescue retries: 256 MiB on 768 MiB AUTO
         * (+512 MiB overshoot headroom for fixed-budget titles), rising to 384 MiB on >=1024 MiB
         * escalated/forced diet (+640 MiB overshoot) so 4K upscaler + 4K FG + 80 MiB safety floor
         * fit cleanly on tight-DMEM Base PS5 titles. */
        data.floor_bytes  = opti_dmem_diet_floor_bytes(cut_bytes);
        /* Arm lazy self-init so alloc/alloc_main stubs still clamp even when UE5 queried
         * sceKernelGetDirectMemorySize() before our GOT hook attached (get_calls == 0). */
        data.fn_lazy_init = (data.fn_get_size != 0u) ? (get_va + (uint64_t)OPTI_DMEM_GET_LAZY_INIT_OFF) : 0u;

        cand_get = (data.fn_get_size   != 0u) ? eboot->dmem_get_size_got_va   : 0u;
        cand_av  = (data.fn_avail      != 0u) ? eboot->dmem_avail_got_va      : 0u;
        cand_al  = (data.fn_alloc      != 0u) ? eboot->dmem_alloc_got_va      : 0u;
        cand_am  = (data.fn_alloc_main != 0u) ? eboot->dmem_alloc_main_got_va : 0u;

        const uint32_t candidate_count =
            (cand_get != 0u ? 1u : 0u) + (cand_av != 0u ? 1u : 0u) +
            (cand_al  != 0u ? 1u : 0u) + (cand_am != 0u ? 1u : 0u);
        const OptiDmemDietLookupPlan lookup_plan =
            opti_dmem_diet_lookup_plan(eboot->dmem_got_map_complete != 0u, candidate_count);
        if (lookup_plan == OPTI_DMEM_DIET_LOOKUP_SKIP) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "dmem_diet: no libkernel DMEM GOT slots found in eboot");
            return -3;
        }

        /* Pre-stage all 4 stubs + cave RWX BEFORE waiting on rtld so we patch got_get within
         * microseconds of rtld completion instead of racing the game's _start/main()! */
        get_len        = opti_inject_emit_dmem_get_hook(get_stub, sizeof(get_stub), data_va);
        avail_len      = opti_inject_emit_dmem_clamp_hook(avail_stub, sizeof(avail_stub), data_va, 0);
        alloc_len      = opti_inject_emit_dmem_clamp_hook(alloc_stub, sizeof(alloc_stub), data_va, 1);
        alloc_main_len = opti_inject_emit_dmem_alloc_main_hook(alloc_main_stub, sizeof(alloc_main_stub), data_va);
        if (get_len == 0u || avail_len == 0u || alloc_len == 0u || alloc_main_len == 0u) {
            return -4;
        }
        if (opti_cave_make_exec_ps5(pid, eboot->cave_va, eboot->cave_len) != 0) {
            return -5;
        }
        if (opti_proc_mem_write(pid, data_va,       &data,           sizeof(data))  != 0 ||
            opti_proc_mem_write(pid, get_va,        get_stub,        get_len)       != 0 ||
            opti_proc_mem_write(pid, avail_va,      avail_stub,      avail_len)     != 0 ||
            opti_proc_mem_write(pid, alloc_va,      alloc_stub,      alloc_len)     != 0 ||
            opti_proc_mem_write(pid, alloc_main_va, alloc_main_stub, alloc_main_len)!= 0) {
            return -6;
        }

        /*
         * Wait for PS5 rtld eager .got.plt relocation BEFORE writing DMEM GOT slots using a
         * tight non-stopping 100 us poll (ZERO SIGSTOP/SIGCONT signals so libScePad /
         * libSceUserService / SceHid kernel IPC is never interrupted with EINTR!).
         */
        if (cand_get != 0u || cand_av != 0u || cand_al != 0u || cand_am != 0u) {
            static const uint32_t k_sib_hooks[4] = {
                (uint32_t)OPTI_DYNHOOK_REG_BUFS2,
                (uint32_t)OPTI_DYNHOOK_AGC_DCB_FLIP,
                (uint32_t)OPTI_DYNHOOK_VO_OPEN,
                (uint32_t)OPTI_DYNHOOK_AGC_SUBMIT_DCB
            };
            const uint32_t max_steps       = 2000u; /* ~200 ms bounded non-stopping poll */
            uint32_t       sib_bound_steps = 0u;

            for (rtld_steps = 0u; rtld_steps <= max_steps; ++rtld_steps) {
                uint64_t cur_g  = 0u;
                uint64_t cur_a  = 0u;
                uint64_t cur_l  = 0u;
                uint64_t cur_am = 0u;
                int      g_ext  = 0;
                int      a_ext  = 0;
                int      l_ext  = 0;
                int      am_ext = 0;
                int      relro_locked = 0;
                int      any_sib_ext  = 0;
                int      have_any_al;
                int      all_al_ext;
                uint64_t check_slot;
                size_t   si;

                if (cand_get != 0u &&
                    opti_proc_mem_read(pid, cand_get, &cur_g, sizeof(cur_g)) == 0 &&
                    is_external_got_va(cur_g, eboot)) {
                    g_ext = 1;
                }
                if (cand_av != 0u &&
                    opti_proc_mem_read(pid, cand_av, &cur_a, sizeof(cur_a)) == 0 &&
                    is_external_got_va(cur_a, eboot)) {
                    a_ext = 1;
                }
                if (cand_al != 0u &&
                    opti_proc_mem_read(pid, cand_al, &cur_l, sizeof(cur_l)) == 0 &&
                    is_external_got_va(cur_l, eboot)) {
                    l_ext = 1;
                }
                if (cand_am != 0u &&
                    opti_proc_mem_read(pid, cand_am, &cur_am, sizeof(cur_am)) == 0 &&
                    is_external_got_va(cur_am, eboot)) {
                    am_ext = 1;
                }

                check_slot = cand_get ? cand_get : (cand_al ? cand_al : (cand_am ? cand_am : cand_av));
                if (check_slot != 0u) {
                    const int prot = kernel_get_vmem_protection(
                        (pid_t)pid,
                        (intptr_t)(check_slot & ~UINT64_C(0x3FFF)),
                        0x4000u);
                    if (prot >= 0 && (prot & PROT_READ) != 0 && (prot & PROT_WRITE) == 0) {
                        relro_locked = 1;
                        relro_seen   = 1;
                    }
                }

                for (si = 0u; si < 4u; ++si) {
                    const uint64_t sva = eboot->dynsec_got[k_sib_hooks[si]];
                    uint64_t       scur = 0u;
                    if (sva != 0u &&
                        opti_proc_mem_read(pid, sva, &scur, sizeof(scur)) == 0 &&
                        is_external_got_va(scur, eboot)) {
                        any_sib_ext = 1;
                        break;
                    }
                }
                if (any_sib_ext || g_ext || a_ext || l_ext || am_ext) {
                    sib_bound_steps++;
                } else {
                    sib_bound_steps = 0u;
                }

                have_any_al = (cand_al != 0u || cand_am != 0u) ? 1 : 0;
                all_al_ext  = (have_any_al &&
                               (cand_al == 0u || l_ext) &&
                               (cand_am == 0u || am_ext))
                                  ? 1
                                  : 0;
                if (opti_dmem_diet_rtld_ready(cand_get != 0u, g_ext,
                                              cand_av  != 0u, a_ext,
                                              have_any_al,    all_al_ext,
                                              relro_locked,   sib_bound_steps)) {
                    break;
                }
                if (rtld_steps >= max_steps) {
                    break;
                }
                {
                    OptiProcRunState pst = opti_proc_query_state(pid);
                    if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
                        return -1;
                    }
                }
                inject_sleep_us(100u);
            }
        }

        /* Resolve eboot GOT slots (dynsec first; NEVER run multi-MiB GOT scans for absent slots
         * when dynsec already mapped every relocation — eliminates the post-rtld race on HFW!) */
        {
            uint64_t cur = 0u;
            uint64_t targets[3];
            int      midx = -1;
            if (data.fn_get_size != 0u) {
                if (cand_get != 0u &&
                    opti_proc_mem_read(pid, cand_get, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != get_va &&
                    !is_external_fg_hook_va(cur, eboot, &data.fn_get_size, 1u)) {
                    got_get  = cand_get;
                    lazy_get = is_external_got_va(cur, eboot) ? 0u : 1u;
                    orig_get = is_external_got_va(cur, eboot) ? cur : data.fn_get_size;
                } else if (lookup_plan == OPTI_DMEM_DIET_LOOKUP_SCAN) {
                    targets[0] = data.fn_get_size; targets[1] = 0u; targets[2] = 0u;
                    if (scan_eboot_got_targets_ps5(pid, eboot, targets, 1u, &got_get, &orig_get, &midx) != 0) {
                        got_get = 0u; orig_get = 0u;
                    }
                }
            }
            if (data.fn_avail != 0u) {
                cur = 0u;
                if (cand_av != 0u &&
                    opti_proc_mem_read(pid, cand_av, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != avail_va &&
                    !is_external_fg_hook_va(cur, eboot, &data.fn_avail, 1u)) {
                    got_avail = cand_av;
                    orig_av   = is_external_got_va(cur, eboot) ? cur : data.fn_avail;
                } else if (lookup_plan == OPTI_DMEM_DIET_LOOKUP_SCAN) {
                    targets[0] = data.fn_avail; targets[1] = 0u; targets[2] = 0u;
                    if (scan_eboot_got_targets_ps5(pid, eboot, targets, 1u, &got_avail, &orig_av, &midx) != 0) {
                        got_avail = 0u; orig_av = 0u;
                    }
                }
            }
            if (data.fn_alloc != 0u) {
                cur = 0u;
                if (cand_al != 0u &&
                    opti_proc_mem_read(pid, cand_al, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != alloc_va &&
                    !is_external_fg_hook_va(cur, eboot, &data.fn_alloc, 1u)) {
                    got_alloc  = cand_al;
                    lazy_alloc = is_external_got_va(cur, eboot) ? 0u : 1u;
                    orig_al    = is_external_got_va(cur, eboot) ? cur : data.fn_alloc;
                } else if (lookup_plan == OPTI_DMEM_DIET_LOOKUP_SCAN) {
                    targets[0] = data.fn_alloc; targets[1] = 0u; targets[2] = 0u;
                    if (scan_eboot_got_targets_ps5(pid, eboot, targets, 1u, &got_alloc, &orig_al, &midx) != 0) {
                        got_alloc = 0u; orig_al = 0u;
                    }
                }
            }
            if (data.fn_alloc_main != 0u) {
                cur = 0u;
                if (cand_am != 0u &&
                    opti_proc_mem_read(pid, cand_am, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != alloc_main_va &&
                    !is_external_fg_hook_va(cur, eboot, &data.fn_alloc_main, 1u)) {
                    got_amain = cand_am;
                    if (!is_external_got_va(cur, eboot)) {
                        lazy_alloc = 1u;
                    }
                    orig_am = is_external_got_va(cur, eboot) ? cur : data.fn_alloc_main;
                } else if (lookup_plan == OPTI_DMEM_DIET_LOOKUP_SCAN) {
                    targets[0] = data.fn_alloc_main; targets[1] = 0u; targets[2] = 0u;
                    if (scan_eboot_got_targets_ps5(pid, eboot, targets, 1u, &got_amain, &orig_am, &midx) != 0) {
                        got_amain = 0u; orig_am = 0u;
                    }
                }
            }
        }
        {
            const uint32_t usable_count =
                (got_get != 0u ? 1u : 0u) + (got_avail != 0u ? 1u : 0u) +
                (got_alloc != 0u ? 1u : 0u) + (got_amain != 0u ? 1u : 0u);
            const OptiDmemDietResolveResult res =
                opti_dmem_diet_resolve_result(lookup_plan, usable_count);
            if (res == OPTI_DMEM_DIET_RESOLVE_RETRY) {
                return -2; /* incomplete data: caller bounds early retries */
            }
            if (res == OPTI_DMEM_DIET_RESOLVE_SKIP) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "dmem_diet: no libkernel DMEM GOT slots found in eboot");
                return -3;
            }
        }

        /* Only patch individual pre-staged fn_* slots if rtld bound a distinct target VA */
        if (orig_get != 0u && orig_get != data.fn_get_size) {
            data.fn_get_size = orig_get;
            (void)opti_proc_mem_write(pid, data_va + offsetof(OptiDmemDietData, fn_get_size),
                                      &orig_get, sizeof(orig_get));
        }
        if (orig_av != 0u && orig_av != data.fn_avail) {
            data.fn_avail = orig_av;
            (void)opti_proc_mem_write(pid, data_va + offsetof(OptiDmemDietData, fn_avail),
                                      &orig_av, sizeof(orig_av));
        }
        if (orig_al != 0u && orig_al != data.fn_alloc) {
            data.fn_alloc = orig_al;
            (void)opti_proc_mem_write(pid, data_va + offsetof(OptiDmemDietData, fn_alloc),
                                      &orig_al, sizeof(orig_al));
        }
        if (orig_am != 0u && orig_am != data.fn_alloc_main) {
            data.fn_alloc_main = orig_am;
            (void)opti_proc_mem_write(pid, data_va + offsetof(OptiDmemDietData, fn_alloc_main),
                                      &orig_am, sizeof(orig_am));
        }

        sess->target_pid        = pid;
        sess->dmem_diet_data_va = data_va;
        if (got_get != 0u && set_got_ps5(pid, got_get, get_va) == 0) {
            sess->dmem_get_got_va  = got_get;
            sess->dmem_get_orig_va = orig_get;
            sess->dmem_get_stub_va = get_va;
            hooked++;
        }
        if (got_alloc != 0u && set_got_ps5(pid, got_alloc, alloc_va) == 0) {
            sess->dmem_alloc_got_va  = got_alloc;
            sess->dmem_alloc_orig_va = orig_al;
            sess->dmem_alloc_stub_va = alloc_va;
            hooked++;
        }
        if (got_amain != 0u && set_got_ps5(pid, got_amain, alloc_main_va) == 0) {
            sess->dmem_alloc_main_got_va  = got_amain;
            sess->dmem_alloc_main_orig_va = orig_am;
            sess->dmem_alloc_main_stub_va = alloc_main_va;
            hooked++;
        }
        if (got_avail != 0u && set_got_ps5(pid, got_avail, avail_va) == 0) {
            sess->dmem_avail_got_va  = got_avail;
            sess->dmem_avail_orig_va = orig_av;
            sess->dmem_avail_stub_va = avail_va;
            hooked++;
        }
        if (hooked == 0u) {
            return -7;
        }
        sess->dmem_diet_hooked    = 1u;
        sess->dmem_diet_cut_bytes = cut_bytes;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "dmem_diet: hooked %u/4 libkernel DMEM GOT slots (cut=%u MiB, floor=%u MiB, lazy=%u/%u, relro=%d, rtld_steps=%u, get=%#llx avail=%#llx alloc=%#llx main=%#llx)",
                       (unsigned)hooked,
                       (unsigned)(cut_bytes >> 20),
                       (unsigned)(data.floor_bytes >> 20),
                       (unsigned)lazy_get,
                       (unsigned)lazy_alloc,
                       relro_seen,
                       (unsigned)rtld_steps,
                       (unsigned long long)sess->dmem_get_got_va,
                       (unsigned long long)sess->dmem_avail_got_va,
                       (unsigned long long)sess->dmem_alloc_got_va,
                       (unsigned long long)sess->dmem_alloc_main_got_va);
        return 0;
    }
#else
    (void)sess;
    (void)pid;
    (void)eboot;
    (void)daemon_dmem_total;
    (void)cut_bytes;
    (void)early_frozen_inout;
    return -1;
#endif
}

int opti_injector_recheck_dmem_diet(OptiInjectSession      *sess,
                                    int32_t                 pid,
                                    const OptiPs5EbootInfo *eboot) {
    if (!sess || !sess->dmem_diet_hooked || pid <= 0 || sess->target_pid != pid || !eboot) {
        return 0;
    }
#ifdef __PROSPERO__
    {
        uint32_t rearmed = 0u;
        uint64_t cur     = 0u;

        if (sess->dmem_get_got_va != 0u && sess->dmem_get_stub_va != 0u &&
            opti_proc_mem_read(pid, sess->dmem_get_got_va, &cur, sizeof(cur)) == 0 &&
            cur != sess->dmem_get_stub_va && is_external_got_va(cur, eboot) &&
            !is_external_fg_hook_va(cur, eboot, &sess->dmem_get_orig_va, 1u)) {
            if (sess->dmem_diet_data_va != 0u && cur != sess->dmem_get_orig_va) {
                (void)opti_proc_mem_write(pid,
                                          sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_get_size),
                                          &cur, sizeof(cur));
            }
            sess->dmem_get_orig_va = cur;
            if (set_got_ps5(pid, sess->dmem_get_got_va, sess->dmem_get_stub_va) == 0) {
                rearmed++;
            }
        }
        cur = 0u;
        if (sess->dmem_avail_got_va != 0u && sess->dmem_avail_stub_va != 0u &&
            opti_proc_mem_read(pid, sess->dmem_avail_got_va, &cur, sizeof(cur)) == 0 &&
            cur != sess->dmem_avail_stub_va && is_external_got_va(cur, eboot) &&
            !is_external_fg_hook_va(cur, eboot, &sess->dmem_avail_orig_va, 1u)) {
            if (sess->dmem_diet_data_va != 0u && cur != sess->dmem_avail_orig_va) {
                (void)opti_proc_mem_write(pid,
                                          sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_avail),
                                          &cur, sizeof(cur));
            }
            sess->dmem_avail_orig_va = cur;
            if (set_got_ps5(pid, sess->dmem_avail_got_va, sess->dmem_avail_stub_va) == 0) {
                rearmed++;
            }
        }
        cur = 0u;
        if (sess->dmem_alloc_got_va != 0u && sess->dmem_alloc_stub_va != 0u &&
            opti_proc_mem_read(pid, sess->dmem_alloc_got_va, &cur, sizeof(cur)) == 0 &&
            cur != sess->dmem_alloc_stub_va && is_external_got_va(cur, eboot) &&
            !is_external_fg_hook_va(cur, eboot, &sess->dmem_alloc_orig_va, 1u)) {
            if (sess->dmem_diet_data_va != 0u && cur != sess->dmem_alloc_orig_va) {
                (void)opti_proc_mem_write(pid,
                                          sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_alloc),
                                          &cur, sizeof(cur));
            }
            sess->dmem_alloc_orig_va = cur;
            if (set_got_ps5(pid, sess->dmem_alloc_got_va, sess->dmem_alloc_stub_va) == 0) {
                rearmed++;
            }
        }
        cur = 0u;
        if (sess->dmem_alloc_main_got_va != 0u && sess->dmem_alloc_main_stub_va != 0u &&
            opti_proc_mem_read(pid, sess->dmem_alloc_main_got_va, &cur, sizeof(cur)) == 0 &&
            cur != sess->dmem_alloc_main_stub_va && is_external_got_va(cur, eboot) &&
            !is_external_fg_hook_va(cur, eboot, &sess->dmem_alloc_main_orig_va, 1u)) {
            if (sess->dmem_diet_data_va != 0u && cur != sess->dmem_alloc_main_orig_va) {
                (void)opti_proc_mem_write(pid,
                                          sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_alloc_main),
                                          &cur, sizeof(cur));
            }
            sess->dmem_alloc_main_orig_va = cur;
            if (set_got_ps5(pid, sess->dmem_alloc_main_got_va, sess->dmem_alloc_main_stub_va) == 0) {
                rearmed++;
            }
        }
        if (rearmed > 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "dmem_diet: re-armed %u/4 libkernel DMEM GOT slot(s) after rtld relocation",
                           (unsigned)rearmed);
        }
        return (int)rearmed;
    }
#else
    return 0;
#endif
}

int opti_injector_install_early_va_guard(OptiInjectSession      *sess,
                                         int32_t                 pid,
                                         const OptiPs5EbootInfo *eboot,
                                         int                     wait_rtld) {
    if (!sess || pid <= 0 || !eboot) {
        return -1;
    }
    if (sess->va_guard_hooked) {
        return 0;
    }
#ifdef __PROSPERO__
    {
        OptiVaWinGuardData data;
        uint8_t            core_code[256];
        uint8_t            wrap_code[OPTI_VA_GUARD_MAX_SLOTS][40];
        size_t             core_len;
        size_t             wrap_len[OPTI_VA_GUARD_MAX_SLOTS];
        uint64_t           base_va;
        uint64_t           core_va;
        uint64_t           wrap_va[OPTI_VA_GUARD_MAX_SLOTS];
        uint64_t           data_va;
        uint64_t           cand_got[OPTI_VA_GUARD_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        uint64_t           cand_fn[OPTI_VA_GUARD_MAX_SLOTS]  = { 0u, 0u, 0u, 0u };
        uint32_t           cand_n  = 0u;
        uint32_t           hooked  = 0u;
        uint32_t           i;
        int                chained_diet = 0;

        /* Dedicated 512 B cave slice [cave_end - 2560 .. cave_end - 2048); require >= 5120 B cave
         * so usable_cave_len stays >= 2560 B > 0x800 B for flip/loader/handoff slots[0..2]. */
        if (eboot->cave_va == 0u || eboot->cave_len < 0x1400u) {
            return -1;
        }
        base_va = (eboot->cave_va + (uint64_t)eboot->cave_len - 2560u) & ~UINT64_C(63);
        core_va = base_va;
        for (i = 0u; i < OPTI_VA_GUARD_MAX_SLOTS; ++i) {
            wrap_va[i]  = base_va + 256u + (uint64_t)i * 40u;
            wrap_len[i] = 0u;
        }
        data_va = base_va + 416u;

        memset(&data, 0, sizeof(data));
        data.target_va  = OPTI_VA_GUARD_TARGET_VA;
        data.target_len = OPTI_VA_GUARD_TARGET_LEN;
        data.fn_reserve_vr = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelReserveVirtualRange");
        if (!data.fn_reserve_vr) {
            data.fn_reserve_vr = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "7oxv3PPCumo");
        }
        if (!data.fn_reserve_vr) {
            return -2; /* libkernel not loaded yet; caller may retry */
        }
        data.fn_munmap = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelMunmap");
        if (!data.fn_munmap) {
            data.fn_munmap = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "cQ6BqAHR-4g");
        }
        if (!data.fn_munmap) {
            data.fn_munmap = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "munmap");
        }
        if (!data.fn_munmap) {
            data.fn_munmap = resolve_ps5_sym_libs(pid, k_ps5_lc, 5u, "munmap");
        }

        if (sess->dmem_diet_hooked) {
            /* Diet already hooked {get, avail, alloc, alloc_main}; also watch MapDirectMemory directly */
            if (eboot->dmem_map_got_va != 0u) {
                uint64_t fn_map = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelMapDirectMemory");
                if (!fn_map) {
                    fn_map = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "L-Q3LEjIbgA");
                }
                cand_got[cand_n] = eboot->dmem_map_got_va;
                cand_fn[cand_n]  = fn_map;
                cand_n++;
            }
        } else {
            const uint64_t raw_gots[4] = {
                eboot->dmem_map_got_va,
                eboot->dmem_alloc_main_got_va,
                eboot->dmem_alloc_got_va,
                eboot->dmem_get_size_got_va
            };
            static const char *const k_syms[4] = {
                "sceKernelMapDirectMemory",
                "sceKernelAllocateMainDirectMemory",
                "sceKernelAllocateDirectMemory",
                "sceKernelGetDirectMemorySize"
            };
            static const char *const k_nids[4] = {
                "L-Q3LEjIbgA",
                "B+vc2AO2Zrc",
                "rTXw65xmLIA",
                "pO96TwzOm5E"
            };
            for (i = 0u; i < 4u && cand_n < OPTI_VA_GUARD_MAX_SLOTS; ++i) {
                if (raw_gots[i] != 0u) {
                    uint64_t fn = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, k_syms[i]);
                    if (!fn) {
                        fn = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, k_nids[i]);
                    }
                    cand_got[cand_n] = raw_gots[i];
                    cand_fn[cand_n]  = fn;
                    cand_n++;
                }
            }
        }

        if (cand_n == 0u && !(sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u)) {
            return -3;
        }

        core_len = opti_inject_emit_va_guard_core(core_code, sizeof(core_code), data_va);
        if (core_len == 0u) {
            return -4;
        }
        if (opti_cave_make_exec_ps5(pid, eboot->cave_va, eboot->cave_len) != 0) {
            return -5;
        }

        /* Non-stopping 100 us rtld poll when dmem_diet did not already wait for relocation */
        if (wait_rtld && cand_n > 0u) {
            static const uint32_t k_sib_hooks[4] = {
                (uint32_t)OPTI_DYNHOOK_REG_BUFS2,
                (uint32_t)OPTI_DYNHOOK_AGC_DCB_FLIP,
                (uint32_t)OPTI_DYNHOOK_VO_OPEN,
                (uint32_t)OPTI_DYNHOOK_AGC_SUBMIT_DCB
            };
            uint32_t rtld_steps      = 0u;
            uint32_t sib_bound_steps = 0u;
            for (rtld_steps = 0u; rtld_steps <= 2000u; ++rtld_steps) {
                uint32_t ext_cnt      = 0u;
                int      relro_locked = 0;
                int      any_sib_ext  = 0;
                int      prot;
                size_t   si;

                for (i = 0u; i < cand_n; ++i) {
                    uint64_t cur = 0u;
                    if (opti_proc_mem_read(pid, cand_got[i], &cur, sizeof(cur)) == 0 &&
                        is_external_got_va(cur, eboot)) {
                        ext_cnt++;
                    }
                }
                prot = kernel_get_vmem_protection(
                    (pid_t)pid, (intptr_t)(cand_got[0] & ~UINT64_C(0x3FFF)), 0x4000u);
                if (prot >= 0 && (prot & PROT_READ) != 0 && (prot & PROT_WRITE) == 0) {
                    relro_locked = 1;
                }
                for (si = 0u; si < 4u; ++si) {
                    const uint64_t sva  = eboot->dynsec_got[k_sib_hooks[si]];
                    uint64_t       scur = 0u;
                    if (sva != 0u &&
                        opti_proc_mem_read(pid, sva, &scur, sizeof(scur)) == 0 &&
                        is_external_got_va(scur, eboot)) {
                        any_sib_ext = 1;
                        break;
                    }
                }
                if (any_sib_ext || ext_cnt > 0u) {
                    sib_bound_steps++;
                } else {
                    sib_bound_steps = 0u;
                }
                if (opti_dmem_diet_rtld_ready(1, (ext_cnt == cand_n) ? 1 : 0,
                                              0, 0, 0, 0,
                                              relro_locked, sib_bound_steps)) {
                    break;
                }
                if (rtld_steps >= 2000u) {
                    break;
                }
                {
                    OptiProcRunState pst = opti_proc_query_state(pid);
                    if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
                        return -1;
                    }
                }
                inject_sleep_us(100u);
            }
        }

        /* Populate orig_fn[] and emit wrappers for each ready candidate GOT slot */
        {
            uint64_t ready_got[OPTI_VA_GUARD_MAX_SLOTS]  = { 0u, 0u, 0u, 0u };
            uint64_t ready_orig[OPTI_VA_GUARD_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
            uint32_t ready_n = 0u;

            for (i = 0u; i < cand_n; ++i) {
                uint64_t cur  = 0u;
                uint64_t orig = 0u;
                if (opti_proc_mem_read(pid, cand_got[i], &cur, sizeof(cur)) != 0 ||
                    cur == 0u || cur == wrap_va[i]) {
                    continue;
                }
                if (is_external_got_va(cur, eboot)) {
                    orig = cur;
                } else if (cand_fn[i] != 0u) {
                    orig = cand_fn[i];
                }
                if (orig != 0u) {
                    data.orig_fn[ready_n] = orig;
                    ready_got[ready_n]    = cand_got[i];
                    ready_orig[ready_n]   = orig;
                    wrap_len[ready_n]     = opti_inject_emit_va_guard_wrap(
                        wrap_code[ready_n], sizeof(wrap_code[ready_n]), data_va, core_va, ready_n);
                    if (wrap_len[ready_n] > 0u) {
                        ready_n++;
                    }
                }
            }

            if (opti_proc_mem_write(pid, data_va, &data, sizeof(data)) != 0 ||
                opti_proc_mem_write(pid, core_va, core_code, core_len) != 0) {
                return -6;
            }
            for (i = 0u; i < ready_n; ++i) {
                if (opti_proc_mem_write(pid, wrap_va[i], wrap_code[i], wrap_len[i]) != 0) {
                    continue;
                }
                if (set_got_ps5(pid, ready_got[i], wrap_va[i]) == 0) {
                    sess->va_guard_got_va[hooked]  = ready_got[i];
                    sess->va_guard_orig_va[hooked] = ready_orig[i];
                    sess->va_guard_stub_va[hooked] = wrap_va[i];
                    hooked++;
                }
            }
        }

        if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u) {
            if (opti_proc_mem_write(pid,
                                    sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_va_guard),
                                    &core_va, sizeof(core_va)) == 0) {
                chained_diet = 1;
            }
        }

        if (hooked == 0u && !chained_diet) {
            return -7;
        }
        sess->target_pid       = pid;
        sess->va_guard_hooked  = 1u;
        sess->va_guard_count   = hooked;
        sess->va_guard_data_va = data_va;
        sess->va_guard_once_va = core_va;
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "va_win_guard: armed 32 MiB @ %#llx (slots=%u diet_chain=%d)",
                       (unsigned long long)data.target_va,
                       (unsigned)hooked,
                       chained_diet);
        return 0;
    }
#else
    (void)sess;
    (void)pid;
    (void)eboot;
    (void)wait_rtld;
    return -1;
#endif
}

void opti_injector_unhook_va_guard_gots(OptiInjectSession *sess, int32_t pid) {
    if (!sess || pid <= 0) {
        return;
    }
#ifdef __PROSPERO__
    {
        uint32_t i;
        for (i = 0u; i < sess->va_guard_count && i < OPTI_VA_GUARD_MAX_SLOTS; ++i) {
            if (sess->va_guard_got_va[i] != 0u && sess->va_guard_orig_va[i] != 0u) {
                uint64_t cur = 0u;
                if (opti_proc_mem_read(pid, sess->va_guard_got_va[i], &cur, sizeof(cur)) == 0 &&
                    cur == sess->va_guard_stub_va[i]) {
                    (void)set_got_ps5(pid, sess->va_guard_got_va[i], sess->va_guard_orig_va[i]);
                }
            }
            sess->va_guard_got_va[i]  = 0u;
            sess->va_guard_orig_va[i] = 0u;
            sess->va_guard_stub_va[i] = 0u;
        }
        sess->va_guard_count = 0u;
        if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u) {
            const uint64_t zero_fn = 0u;
            (void)opti_proc_mem_write(pid,
                                      sess->dmem_diet_data_va + offsetof(OptiDmemDietData, fn_va_guard),
                                      &zero_fn, sizeof(zero_fn));
        }
    }
#else
    (void)pid;
#endif
}

void opti_injector_finish_va_guard(OptiInjectSession *sess,
                                   int32_t            pid,
                                   uint64_t          *rsv_va_out,
                                   uint64_t          *rsv_bytes_out) {
    if (rsv_va_out) { *rsv_va_out = 0u; }
    if (rsv_bytes_out) { *rsv_bytes_out = 0u; }
    if (!sess || !sess->va_guard_hooked || pid <= 0) {
        return;
    }
#ifdef __PROSPERO__
    {
        OptiVaWinGuardData vd;
        opti_injector_unhook_va_guard_gots(sess, pid);
        memset(&vd, 0, sizeof(vd));
        if (sess->va_guard_data_va != 0u &&
            opti_proc_mem_read(pid, sess->va_guard_data_va, &vd, sizeof(vd)) == 0) {
            if (vd.state == 2u &&
                vd.reserved_len >= (UINT64_C(2) << 20) &&
                vd.reserved_len <= (UINT64_C(64) << 20) &&
                (vd.reserved_va & UINT64_C(0x1FFFF)) == 0u &&
                (vd.reserved_len & UINT64_C(0x1FFFF)) == 0u &&
                vd.reserved_va >= UINT64_C(0x200020000) &&
                vd.reserved_va < UINT64_C(0x300000000) &&
                vd.reserved_len <= UINT64_C(0x300000000) - vd.reserved_va) {
                if (rsv_va_out) { *rsv_va_out = vd.reserved_va; }
                if (rsv_bytes_out) { *rsv_bytes_out = vd.reserved_len; }
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "va_win_guard: reserved %llu MiB at %#llx (rc=%d)",
                               (unsigned long long)(vd.reserved_len >> 20),
                               (unsigned long long)vd.reserved_va,
                               (int)vd.last_rc);
            } else if (vd.state != 0u) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "va_win_guard: state=%u rc=0x%x va=%#llx len=%lluM",
                               (unsigned)vd.state,
                               (unsigned)(uint32_t)vd.last_rc,
                               (unsigned long long)vd.reserved_va,
                               (unsigned long long)(vd.reserved_len >> 20));
            }
        }
    }
#endif
}

int opti_injector_install_force120(OptiInjectSession      *sess,
                                   int32_t                 pid,
                                   const OptiPs5EbootInfo *eboot) {
    if (!sess || pid <= 0 || !eboot) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        OptiForce120Data data;
        uint8_t          stub[256];
        uint8_t          cfg_stub[256];
        size_t           stub_len;
        size_t           cfg_stub_len;
        uint64_t         stub_va;
        uint64_t         cfg_stub_va;
        uint64_t         data_va;
        uint64_t         slots[OPTI_FORCE120_MAX_SLOTS];
        uint32_t         n_slots     = 0u;
        uint64_t         cfg_got_va  = 0u;
        uint32_t         i;
        uint32_t         patched     = 0u;
        int              cfg_patched = 0;
        int              tries;

        if (eboot->cave_va == 0u || eboot->cave_len < 0x1000u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "force120hz: skipped (cave unavailable: %zu B)", eboot->cave_len);
            return -1;
        }
        /* Reserve tail 768 B of cave [cave_end - 768 .. cave_end):
         *   +0x000 (256 B): sceVideoOutOpen 120 Hz wrapper stub
         *   +0x100 (256 B): sceVideoOutConfigureOutput 120 Hz promotion wrapper stub
         *   +0x200 ( 64 B): OptiForce120Data (40 B)
         * Stays completely clear of early_reg at [cave_end - 1280 .. cave_end - 768) and slots[0..2]. */
        stub_va     = (eboot->cave_va + (uint64_t)eboot->cave_len - 768u) & ~UINT64_C(63);
        cfg_stub_va = stub_va + 256u;
        data_va     = stub_va + 512u;

        memset(&data, 0, sizeof(data));
        for (tries = 0; tries < 15; ++tries) {
            data.fn_open         = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutOpen");
            if (!data.fn_open) {
                data.fn_open = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "Up36PTk687E");
            }
            data.fn_is_supported = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutIsOutputSupported");
            if (!data.fn_is_supported) {
                data.fn_is_supported = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "Nv8c-Kb+DUM");
            }
            data.fn_configure    = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutConfigureOutput");
            if (!data.fn_configure) {
                data.fn_configure = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "w0hLuNarQxY");
            }
            if (data.fn_open && data.fn_is_supported && data.fn_configure) {
                break;
            }
            {
                OptiProcRunState pst = opti_proc_query_state(pid);
                if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
                    return -2;
                }
            }
            inject_sleep_ms(20u);
        }
        if (!data.fn_open || !data.fn_is_supported || !data.fn_configure) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "force120hz: libSceVideoOut symbols unavailable");
            return -2;
        }

        stub_len     = opti_inject_emit_force120_hook(stub, sizeof(stub), data_va);
        cfg_stub_len = opti_inject_emit_force120_cfg_hook(cfg_stub, sizeof(cfg_stub), data_va);
        if (stub_len == 0u || cfg_stub_len == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "force120hz: failed emitting x86-64 hook stub");
            return -3;
        }
        if (opti_cave_make_exec_ps5(pid, eboot->cave_va, eboot->cave_len) != 0) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "force120hz: cave mprotect RWX failed");
            return -3;
        }
        {
            const char *fslot = NULL;
            uint64_t    fva   = 0u;
            size_t      flen  = 0u;
            if (opti_proc_mem_write(pid, data_va, &data, sizeof(data)) != 0) {
                fslot = "data";
                fva   = data_va;
                flen  = sizeof(data);
            } else if (opti_proc_mem_write(pid, stub_va, stub, stub_len) != 0) {
                fslot = "stub";
                fva   = stub_va;
                flen  = stub_len;
            } else if (opti_proc_mem_write(pid, cfg_stub_va, cfg_stub, cfg_stub_len) != 0) {
                fslot = "cfg_stub";
                fva   = cfg_stub_va;
                flen  = cfg_stub_len;
            }
            if (fslot) {
                const uint64_t fpg   = fva & ~UINT64_C(0x3FFF);
                const int      fprot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)fpg, 0x4000u);
                const int      alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                               "force120hz: failed writing %s to cave (va=%#llx len=%zu prot=%d alive=%d)",
                               fslot, (unsigned long long)fva, flen, fprot, alive);
                return -4;
            }
        }

        /* Scan bounded .got.plt (256 KiB..1 MiB) + PT_GNU_RELRO tail (512 KiB) + bounded .data head (<= 2 MiB).
         * NEVER scan 68+ MiB of .bss during game boot! */
        {
            const uint64_t eboot_end = eboot->eboot_base + eboot->eboot_size;
            if (eboot->pltgot != 0u && eboot->pltgot >= eboot->eboot_base && eboot->pltgot < eboot_end) {
                const uint64_t plt_end = eboot_pltgot_scan_end(eboot);
                n_slots = scan_got_all_ps5(pid, eboot->pltgot, plt_end,
                                           data.fn_open, slots, OPTI_FORCE120_MAX_SLOTS);
            }
            if (n_slots == 0u && eboot->relro_end > eboot->eboot_base && eboot->relro_end <= eboot_end) {
                const uint64_t relro_lo =
                    (eboot->relro_end - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                        ? (eboot->relro_end - OPTI_GOT_RELRO_PREFIX)
                        : eboot->eboot_base;
                const uint64_t relro_hi =
                    (eboot_end - eboot->relro_end > OPTI_GOT_PLTGOT_SCAN_MAX)
                        ? (eboot->relro_end + OPTI_GOT_PLTGOT_SCAN_MAX)
                        : eboot_end;
                n_slots = scan_got_all_ps5(pid, relro_lo, relro_hi,
                                           data.fn_open, slots, OPTI_FORCE120_MAX_SLOTS);
            }
            if (n_slots == 0u && eboot->data_base != 0u && eboot->data_size >= 0x4000u) {
                uint64_t data_end = eboot->data_base +
                                    (eboot->data_size < OPTI_GOT_DATA_SCAN_MAX
                                         ? eboot->data_size
                                         : OPTI_GOT_DATA_SCAN_MAX);
                if (data_end > eboot_end) {
                    data_end = eboot_end;
                }
                n_slots = scan_got_all_ps5(pid, eboot->data_base, data_end,
                                           data.fn_open, slots, OPTI_FORCE120_MAX_SLOTS);
                if (n_slots == 0u && eboot->data_base > eboot->eboot_base) {
                    uint64_t relro_lo = (eboot->data_base - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                                            ? (eboot->data_base - OPTI_GOT_RELRO_PREFIX)
                                            : eboot->eboot_base;
                    n_slots = scan_got_all_ps5(pid, relro_lo, eboot->data_base,
                                               data.fn_open, slots, OPTI_FORCE120_MAX_SLOTS);
                }
            }
        }
        if (n_slots == 0u && eboot->dynsec_got[OPTI_DYNHOOK_VO_OPEN] != 0u) {
            uint64_t cur = 0u;
            const uint64_t gva = eboot->dynsec_got[OPTI_DYNHOOK_VO_OPEN];
            if (opti_proc_mem_read(pid, gva, &cur, sizeof(cur)) == 0 && cur != 0u &&
                !is_external_fg_hook_va(cur, eboot, &data.fn_open, 1u)) {
                slots[0] = gva;
                n_slots  = 1u;
            }
        }

        /* Resolve sceVideoOutConfigureOutput GOT slot (direct dynsec lookup first so >48 unmatched
         * NIDs never truncate it, then unmatched_gfx_nids[], then bounded GOT scan skipping external hooks). */
        {
            const uint32_t ucnt = (eboot->unmatched_count <= OPTI_AUTO_DIAG_MAX_UNMATCHED)
                                      ? eboot->unmatched_count
                                      : OPTI_AUTO_DIAG_MAX_UNMATCHED;
            if (eboot->vo_configure_output_got_va != 0u) {
                uint64_t cur = 0u;
                const uint64_t gva = eboot->vo_configure_output_got_va;
                if (opti_proc_mem_read(pid, gva, &cur, sizeof(cur)) == 0 && cur != 0u &&
                    !is_external_fg_hook_va(cur, eboot, &data.fn_configure, 1u)) {
                    cfg_got_va = gva;
                }
            }
            for (i = 0u; cfg_got_va == 0u && i < ucnt; ++i) {
                if (eboot->unmatched_gfx_nids[i].got_va != 0u &&
                    strcmp(eboot->unmatched_gfx_nids[i].nid, "w0hLuNarQxY") == 0) {
                    uint64_t cur = 0u;
                    const uint64_t gva = eboot->unmatched_gfx_nids[i].got_va;
                    if (opti_proc_mem_read(pid, gva, &cur, sizeof(cur)) == 0 && cur != 0u &&
                        !is_external_fg_hook_va(cur, eboot, &data.fn_configure, 1u)) {
                        cfg_got_va = gva;
                    }
                    break;
                }
            }
            if (cfg_got_va == 0u) {
                uint64_t cfg_slots[1] = { 0u };
                uint32_t cfg_n        = 0u;
                const uint64_t eboot_end = eboot->eboot_base + eboot->eboot_size;
                if (eboot->pltgot != 0u && eboot->pltgot >= eboot->eboot_base && eboot->pltgot < eboot_end) {
                    cfg_n = scan_got_all_ps5(pid, eboot->pltgot, eboot_pltgot_scan_end(eboot),
                                             data.fn_configure, cfg_slots, 1u);
                }
                if (cfg_n == 0u && eboot->relro_end > eboot->eboot_base && eboot->relro_end <= eboot_end) {
                    const uint64_t relro_lo =
                        (eboot->relro_end - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                            ? (eboot->relro_end - OPTI_GOT_RELRO_PREFIX)
                            : eboot->eboot_base;
                    const uint64_t relro_hi =
                        (eboot_end - eboot->relro_end > OPTI_GOT_PLTGOT_SCAN_MAX)
                            ? (eboot->relro_end + OPTI_GOT_PLTGOT_SCAN_MAX)
                            : eboot_end;
                    cfg_n = scan_got_all_ps5(pid, relro_lo, relro_hi, data.fn_configure, cfg_slots, 1u);
                }
                if (cfg_n == 0u && eboot->data_base != 0u && eboot->data_size >= 0x4000u) {
                    uint64_t data_end = eboot->data_base +
                                        (eboot->data_size < OPTI_GOT_DATA_SCAN_MAX
                                             ? eboot->data_size
                                             : OPTI_GOT_DATA_SCAN_MAX);
                    if (data_end > eboot_end) {
                        data_end = eboot_end;
                    }
                    cfg_n = scan_got_all_ps5(pid, eboot->data_base, data_end, data.fn_configure, cfg_slots, 1u);
                    if (cfg_n == 0u && eboot->data_base > eboot->eboot_base) {
                        uint64_t relro_lo = (eboot->data_base - eboot->eboot_base > OPTI_GOT_RELRO_PREFIX)
                                                ? (eboot->data_base - OPTI_GOT_RELRO_PREFIX)
                                                : eboot->eboot_base;
                        cfg_n = scan_got_all_ps5(pid, relro_lo, eboot->data_base, data.fn_configure, cfg_slots, 1u);
                    }
                }
                if (cfg_n > 0u) {
                    cfg_got_va = cfg_slots[0];
                }
            }
        }

        if (n_slots == 0u && cfg_got_va == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "force120hz: sceVideoOutOpen/ConfigureOutput GOT not found (live runtime fallback armed)");
            return -5;
        }

        sess->target_pid           = pid;
        sess->orig_vo_open_va      = data.fn_open;
        sess->orig_vo_configure_va = data.fn_configure;
        sess->force120_data_va     = data_va;
        sess->force120_got_count   = 0u;
        for (i = 0u; i < n_slots && i < OPTI_FORCE120_MAX_SLOTS; ++i) {
            if (set_got_ps5(pid, slots[i], stub_va) == 0) {
                sess->force120_got_vas[sess->force120_got_count++] = slots[i];
                patched++;
            }
        }
        if (cfg_got_va != 0u && set_got_ps5(pid, cfg_got_va, cfg_stub_va) == 0) {
            sess->force120_cfg_got_va  = cfg_got_va;
            sess->force120_cfg_stub_va = cfg_stub_va;
            cfg_patched                = 1;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "force120hz: hooked sceVideoOutConfigureOutput GOT %#llx -> %#llx",
                           (unsigned long long)cfg_got_va, (unsigned long long)cfg_stub_va);
        }
        if (patched == 0u && !cfg_patched) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "force120hz: set_got failed on %u slot(s)", (unsigned)n_slots);
            return -6;
        }
        sess->force120_hooked = 1u;
        sess->force120_status = 3u; /* armed/pending */
        if (patched > 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "force120hz: hooked %u sceVideoOutOpen GOT slot(s) -> %#llx",
                           (unsigned)patched, (unsigned long long)stub_va);
        }
        return 0;
    }
#else
    (void)sess;
    (void)pid;
    (void)eboot;
    return -1;
#endif
}

uint8_t opti_injector_poll_force120(OptiInjectSession *sess) {
    if (!sess || !sess->force120_hooked || sess->force120_data_va == 0u || sess->target_pid <= 0) {
        return sess ? sess->force120_status : 0u;
    }
#ifdef __PROSPERO__
    {
        OptiForce120Data fd;
        memset(&fd, 0, sizeof(fd));
        if (opti_proc_mem_read(sess->target_pid, sess->force120_data_va, &fd, sizeof(fd)) == 0) {
            if ((fd.status == 1u || fd.status == 2u) && sess->force120_status != (uint8_t)fd.status) {
                sess->force120_status = (uint8_t)fd.status;
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "force120hz: open hook status=%u (calls=%u bus=%d h=%d sup=%d cfg=%#x)",
                               (unsigned)fd.status,
                               (unsigned)fd.open_calls,
                               (int)fd.last_bus_type,
                               (int)fd.last_handle,
                               (int)fd.last_sup_rc,
                               (unsigned)(uint32_t)fd.last_cfg_rc);
            }
        }
    }
#endif
    return sess->force120_status;
}

static int install_early_reg_mode(OptiInjectSession      *sess,
                                  int32_t                 pid,
                                  const OptiPs5EbootInfo *eboot,
                                  const OptiProfile      *profile,
                                  int                     mode) {
    if (!sess || pid <= 0 || !eboot) {
        return -1;
    }
    if (sess->early_reg_hooked && sess->early_reg_got_va != 0u && sess->early_reg_orig_va != 0u) {
        return 0;
    }
#ifdef __PROSPERO__
    {
        union { OptiEarlySwapData old; OptiGy06Journal journal; } data;
        uint8_t           stub[OPTI_GY06_STUB_CAP];
        const size_t      data_len = mode == 3 ? sizeof(data.journal) : sizeof(data.old);
        const size_t      stub_cap = mode == 3 ? OPTI_GY06_STUB_CAP : 256u;
        size_t            stub_len;
        uint64_t          stub_va;
        uint64_t          data_va;
        uint64_t          cand_got    = 0u;
        uint64_t          real_reg_fn = 0u;
        uint64_t          reg_got_va  = 0u;
        uint64_t          orig_reg_va = 0u;
        uint8_t           was_lazy    = 0u;
        int               rtld_ready  = 0;
        uint32_t          elapsed_ms  = 0u;
        uint32_t          sib_steps   = 0u;

        if (eboot->cave_va == 0u || eboot->cave_len < 0x1000u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "early RegisterBuffers2 capture skipped (cave unavailable: %zu B)",
                           eboot->cave_len);
            return -1;
        }
        /* Reserve [cave_end - 1280 .. cave_end - 768) for early RegisterBuffers2 stub + data
         * (stays completely clear of force120 at [cave_end - 768 .. cave_end) and slots[0..2]). */
        stub_va = (eboot->cave_va + (uint64_t)eboot->cave_len - 1280u) & ~UINT64_C(63);
        data_va = stub_va + 256u;
        if (mode == 3) {
            if (eboot->cave_len < 0x1400u || sess->dmem_diet_hooked || sess->dmem_diet_data_va) {
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "GY06 journal skipped: cave/diet conflict");
                return -1;
            }
            stub_va = (eboot->cave_va + (uint64_t)eboot->cave_len - OPTI_GY06_CAVE_TAIL) & ~UINT64_C(63);
            data_va = stub_va + OPTI_GY06_STUB_CAP;
        }

        /* Pre-select candidate GOT slot (profile byte-verified PLT -> dynsec) so the rtld wait
         * completes in 0 ms when already bound and never patches pre-rtld read-only PT_SCE_RELRO. */
        if (profile &&
            profile->vtable_hook.reg_bufs_stub_rva != 0u &&
            profile->vtable_hook.reg_bufs_got_rva != 0u) {
            const uint64_t plt_va  = eboot->eboot_base + profile->vtable_hook.reg_bufs_stub_rva;
            const uint64_t exp_got = eboot->eboot_base + profile->vtable_hook.reg_bufs_got_rva;
            uint8_t        plt[6];
            if (opti_proc_mem_read(pid, plt_va, plt, sizeof(plt)) == 0 &&
                plt[0] == 0xFFu && plt[1] == 0x25u) {
                int32_t  disp = 0;
                uint64_t got;
                memcpy(&disp, plt + 2, 4u);
                got = (uint64_t)((int64_t)(plt_va + 6u) + (int64_t)disp);
                if (got == exp_got) {
                    cand_got = got;
                }
            }
        }
        if (cand_got == 0u && eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2] != 0u) {
            cand_got = eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2];
        }

        /* Bounded non-stopping rtld-aware poll (up to 2500 ms; 0 ms when already relocated):
         * waits for libSceVideoOut.sprx + PT_SCE_RELRO relocation on cold UE5 boots without
         * patching pre-rtld RO RELRO slots that rtld would overwrite back to stock. */
        while (elapsed_ms <= 2500u) {
            uint32_t step_ms;
            if (real_reg_fn == 0u) {
                real_reg_fn = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutRegisterBuffers2");
                if (real_reg_fn == 0u) {
                    real_reg_fn = resolve_ps5_nid_libs(pid, k_ps5_vo, 2u, "rKBUtgRrtbk");
                }
            }
            if (cand_got != 0u) {
                static const uint32_t k_sib_hooks[3] = {
                    (uint32_t)OPTI_DYNHOOK_AGC_DCB_FLIP,
                    (uint32_t)OPTI_DYNHOOK_VO_OPEN,
                    (uint32_t)OPTI_DYNHOOK_AGC_SUBMIT_DCB
                };
                uint64_t cur          = 0u;
                int      reg_external = 0;
                int      relro_locked = 0;
                int      any_sib_ext  = 0;
                int      prot;
                size_t   si;

                if (opti_proc_mem_read(pid, cand_got, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != stub_va && is_external_got_va(cur, eboot)) {
                    reg_external = 1;
                }
                prot = kernel_get_vmem_protection(
                    (pid_t)pid, (intptr_t)(cand_got & ~UINT64_C(0x3FFF)), 0x4000u);
                if (prot >= 0 && (prot & PROT_READ) != 0 && (prot & PROT_WRITE) == 0) {
                    relro_locked = 1;
                }
                for (si = 0u; si < 3u; ++si) {
                    const uint64_t sva  = eboot->dynsec_got[k_sib_hooks[si]];
                    uint64_t       scur = 0u;
                    if (sva != 0u &&
                        opti_proc_mem_read(pid, sva, &scur, sizeof(scur)) == 0 &&
                        is_external_got_va(scur, eboot)) {
                        any_sib_ext = 1;
                        break;
                    }
                }
                if (!any_sib_ext && eboot->dmem_get_size_got_va != 0u) {
                    uint64_t scur = 0u;
                    if (opti_proc_mem_read(pid, eboot->dmem_get_size_got_va, &scur, sizeof(scur)) == 0 &&
                        is_external_got_va(scur, eboot)) {
                        any_sib_ext = 1;
                    }
                }
                if (any_sib_ext || reg_external) {
                    sib_steps++;
                } else {
                    sib_steps = 0u;
                }
                if (opti_early_reg_rtld_ready(1, reg_external, real_reg_fn != 0u,
                                              relro_locked, sib_steps)) {
                    rtld_ready = 1;
                    break;
                }
            } else if (real_reg_fn != 0u) {
                rtld_ready = 1;
                break;
            }
            {
                OptiProcRunState pst = opti_proc_query_state(pid);
                if (pst == OPTI_PROC_GONE || pst == OPTI_PROC_EXITING) {
                    return -2;
                }
            }
            step_ms = (real_reg_fn != 0u) ? 1u : 5u;
            inject_sleep_ms(step_ms);
            elapsed_ms += step_ms;
        }

        /* Tier 1: Byte-verified profile FF 25 [rip+disp32] PLT stub -> GOT slot
         * (accepts already-resolved external slots and post-rtld lazy PLT entries). */
        if (profile &&
            profile->vtable_hook.reg_bufs_stub_rva != 0u &&
            profile->vtable_hook.reg_bufs_got_rva != 0u) {
            const uint64_t plt_va  = eboot->eboot_base + profile->vtable_hook.reg_bufs_stub_rva;
            const uint64_t exp_got = eboot->eboot_base + profile->vtable_hook.reg_bufs_got_rva;
            uint8_t        plt[6];
            if (opti_proc_mem_read(pid, plt_va, plt, sizeof(plt)) == 0 &&
                plt[0] == 0xFFu && plt[1] == 0x25u) {
                int32_t  disp = 0;
                uint64_t got;
                uint64_t cur = 0u;
                memcpy(&disp, plt + 2, 4u);
                got = (uint64_t)((int64_t)(plt_va + 6u) + (int64_t)disp);
                if (got == exp_got &&
                    opti_proc_mem_read(pid, got, &cur, sizeof(cur)) == 0 &&
                    cur != 0u && cur != stub_va) {
                    if (is_external_got_va(cur, eboot)) {
                        if (is_external_fg_hook_va(cur, eboot, &real_reg_fn, 1u)) {
                            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                           "external FG hook detected on RegisterBuffers2 GOT %#llx -> %#llx (expected %#llx) — skipping early capture",
                                           (unsigned long long)got,
                                           (unsigned long long)cur,
                                           (unsigned long long)real_reg_fn);
                            return -3;
                        }
                        reg_got_va  = got;
                        orig_reg_va = cur;
                        was_lazy    = 0u;
                    } else if (real_reg_fn != 0u && rtld_ready) {
                        reg_got_va  = got;
                        orig_reg_va = real_reg_fn;
                        was_lazy    = 1u;
                    }
                }
            }
        }

        /* Tier 1.5: Universal zero-INI dynsec NID rKBUtgRrtbk (sceVideoOutRegisterBuffers2) —
         * captures BOTH already-bound AND post-rtld lazy-bound RegisterBuffers2 on 100% of PS5 games! */
        if (reg_got_va == 0u && eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2] != 0u) {
            const uint64_t got = eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2];
            uint64_t       cur = 0u;
            if (opti_proc_mem_read(pid, got, &cur, sizeof(cur)) == 0 &&
                cur != 0u && cur != stub_va) {
                if (is_external_got_va(cur, eboot)) {
                    if (is_external_fg_hook_va(cur, eboot, &real_reg_fn, 1u)) {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                       "external FG hook detected on dynsec RegisterBuffers2 GOT %#llx -> %#llx — skipping early capture",
                                       (unsigned long long)got, (unsigned long long)cur);
                        return -3;
                    }
                    reg_got_va  = got;
                    orig_reg_va = cur;
                    was_lazy    = 0u;
                } else if (real_reg_fn != 0u && rtld_ready) {
                    reg_got_va  = got;
                    orig_reg_va = real_reg_fn;
                    was_lazy    = 1u;
                }
            }
        }

        /* Tier 2: Fast bounded universal GOT scan (.got.plt <= 256 KiB + .data head <= 2 MiB) */
        if (reg_got_va == 0u && real_reg_fn != 0u) {
            uint64_t targets[3]  = { real_reg_fn, 0u, 0u };
            int      matched_idx = -1;
            if (scan_eboot_got_targets_ps5(pid, eboot, targets, 1u,
                                           &reg_got_va, &orig_reg_va, &matched_idx) == 0) {
                was_lazy = 0u;
            }
        }

        if (reg_got_va == 0u || orig_reg_va == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "early RegisterBuffers2 capture skipped (real=%#llx, GOT not yet bound; runtime hook active)",
                           (unsigned long long)real_reg_fn);
            return -3;
        }

        memset(&data, 0, sizeof(data));
        if (mode == 3) {
            data.journal.orig_fn = orig_reg_va;
            data.journal.magic   = OPTI_GY06_JOURNAL_MAGIC;
            stub_len = opti_inject_emit_gy06_reg_hook(stub, stub_cap, data_va);
        } else {
            data.old.orig_fn = orig_reg_va;
            stub_len = opti_inject_emit_early_reg_hook(stub, stub_cap, data_va);
        }
        if (stub_len == 0u) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "early RegisterBuffers2 capture failed (stub emit failed)");
            return -4;
        }
        if (opti_cave_make_exec_ps5(pid, eboot->cave_va, eboot->cave_len) != 0) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "early RegisterBuffers2 capture failed (cave mprotect RWX failed)");
            return -4;
        }
        {
            const char *eslot = NULL;
            uint64_t    eva   = 0u;
            size_t      elen  = 0u;
            if (opti_proc_mem_write(pid, data_va, &data, data_len) != 0) {
                eslot = "data";
                eva   = data_va;
                elen  = data_len;
            } else if (opti_proc_mem_write(pid, stub_va, stub, stub_len) != 0) {
                eslot = "stub";
                eva   = stub_va;
                elen  = stub_len;
            }
            if (eslot) {
                const uint64_t epg   = eva & ~UINT64_C(0x3FFF);
                const int      eprot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)epg, 0x4000u);
                const int      alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                               "early RegisterBuffers2 capture failed (%s cave write va=%#llx len=%zu prot=%d alive=%d)",
                               eslot, (unsigned long long)eva, elen, eprot, alive);
                return -5;
            }
        }
        if (set_got_ps5(pid, reg_got_va, stub_va) != 0) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                           "early RegisterBuffers2 capture failed (set_got %#llx failed)",
                           (unsigned long long)reg_got_va);
            return -6;
        }

        sess->target_pid        = pid;
        sess->early_reg_hooked  = 1u;
        sess->early_reg_gy06    = (mode == 3) ? 1u : 0u;
        sess->early_reg_got_va  = reg_got_va;
        sess->early_reg_orig_va = orig_reg_va;
        sess->early_reg_stub_va = stub_va;
        sess->early_reg_data_va = data_va;
        if (mode == 3) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "GY06 Reg2 journal armed capacity=%u stub=%zu data=%zu",
                           (unsigned)OPTI_GY06_JOURNAL_MAX, stub_len, data_len);
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "early RegisterBuffers2 capture armed at %#llx -> %#llx (orig=%#llx, lazy=%u)",
                       (unsigned long long)reg_got_va,
                       (unsigned long long)stub_va,
                       (unsigned long long)orig_reg_va,
                       (unsigned)was_lazy);
        return 0;
    }
#else
    (void)sess;
    (void)pid;
    (void)eboot;
    (void)profile;
    (void)mode;
    return -1;
#endif
}

int opti_injector_install_early_reg(OptiInjectSession      *sess,
                                    int32_t                 pid,
                                    const OptiPs5EbootInfo *eboot,
                                    const OptiProfile      *profile) {
    return install_early_reg_mode(sess, pid, eboot, profile, 0);
}

int opti_injector_install_gy06_reg(OptiInjectSession      *sess,
                                   int32_t                 pid,
                                   const OptiPs5EbootInfo *eboot,
                                   const OptiProfile      *profile) {
    return install_early_reg_mode(sess, pid, eboot, profile, 3);
}

int opti_injector_attach(OptiInjectSession         *sess,
                         int32_t                    pid,
                         const OptiPs5EbootInfo    *eboot,
                         const char                *data_dir,
                         const OptiModuleBootstrap *boot,
                         OptiSharedState           *daemon_shm) {
    const uint8_t      *mod_elf   = NULL;
    size_t              mod_len   = 0u;
    int                 must_free = 0;
    OptiElfModulePlan          plan;
    static OptiModuleBootstrap boot_mut;

    if (!sess || !eboot || !boot || !opti_bootstrap_is_valid(boot) || !data_dir || !data_dir[0]) {
        if (sess) {
            set_inject_status(sess, -1, "invalid attach arguments or bootstrap header");
        }
        return -1;
    }
    {
        /* Preserve any early boot-time dmem_diet, force120hz & early_reg GOT hooks installed prior to attach */
        const uint8_t  prev_f120_hooked   = sess->force120_hooked;
        const uint8_t  prev_f120_status   = sess->force120_status;
        const uint32_t prev_f120_cnt      = sess->force120_got_count;
        const uint64_t prev_f120_orig     = sess->orig_vo_open_va;
        const uint64_t prev_f120_cfg_got  = sess->force120_cfg_got_va;
        const uint64_t prev_f120_cfg_orig = sess->orig_vo_configure_va;
        const uint64_t prev_f120_cfg_stub = sess->force120_cfg_stub_va;
        const uint64_t prev_f120_data     = sess->force120_data_va;
        const uint8_t  prev_ereg_hooked   = sess->early_reg_hooked;
        const uint8_t  prev_ereg_gy06     = sess->early_reg_gy06;
        const uint64_t prev_ereg_got      = sess->early_reg_got_va;
        const uint64_t prev_ereg_orig     = sess->early_reg_orig_va;
        const uint64_t prev_ereg_stub     = sess->early_reg_stub_va;
        const uint64_t prev_ereg_data     = sess->early_reg_data_va;
        const uint8_t  prev_diet_hooked   = sess->dmem_diet_hooked;
        const uint64_t prev_diet_get_got  = sess->dmem_get_got_va;
        const uint64_t prev_diet_get_orig = sess->dmem_get_orig_va;
        const uint64_t prev_diet_get_stub = sess->dmem_get_stub_va;
        const uint64_t prev_diet_av_got   = sess->dmem_avail_got_va;
        const uint64_t prev_diet_av_orig  = sess->dmem_avail_orig_va;
        const uint64_t prev_diet_av_stub  = sess->dmem_avail_stub_va;
        const uint64_t prev_diet_al_got   = sess->dmem_alloc_got_va;
        const uint64_t prev_diet_al_orig  = sess->dmem_alloc_orig_va;
        const uint64_t prev_diet_al_stub  = sess->dmem_alloc_stub_va;
        const uint64_t prev_diet_am_got   = sess->dmem_alloc_main_got_va;
        const uint64_t prev_diet_am_orig  = sess->dmem_alloc_main_orig_va;
        const uint64_t prev_diet_am_stub  = sess->dmem_alloc_main_stub_va;
        const uint64_t prev_diet_data     = sess->dmem_diet_data_va;
        const uint8_t  prev_vag_hooked    = sess->va_guard_hooked;
        const uint32_t prev_vag_cnt       = sess->va_guard_count;
        const uint64_t prev_vag_data      = sess->va_guard_data_va;
        const uint64_t prev_vag_once      = sess->va_guard_once_va;
        uint64_t       prev_vag_got[OPTI_VA_GUARD_MAX_SLOTS];
        uint64_t       prev_vag_orig[OPTI_VA_GUARD_MAX_SLOTS];
        uint64_t       prev_vag_stub[OPTI_VA_GUARD_MAX_SLOTS];
        const uint32_t prev_sb_cnt        = sess->sandbox_mount_count;
        static char    prev_sb_mounts[OPTI_MAX_SANDBOX_MOUNTS][256];
        char           prev_game_dir[sizeof(sess->game_data_dir)];
        uint64_t       prev_f120_vas[OPTI_FORCE120_MAX_SLOTS];
        memcpy(prev_f120_vas, sess->force120_got_vas, sizeof(prev_f120_vas));
        memcpy(prev_vag_got,  sess->va_guard_got_va,  sizeof(prev_vag_got));
        memcpy(prev_vag_orig, sess->va_guard_orig_va, sizeof(prev_vag_orig));
        memcpy(prev_vag_stub, sess->va_guard_stub_va, sizeof(prev_vag_stub));
        memcpy(prev_sb_mounts, sess->sandbox_mount_paths, sizeof(prev_sb_mounts));
        memcpy(prev_game_dir, sess->game_data_dir, sizeof(prev_game_dir));

        memset(sess, 0, sizeof(*sess));
        sess->target_pid          = pid;
        sess->sandbox_mount_count = (prev_sb_cnt <= OPTI_MAX_SANDBOX_MOUNTS)
                                        ? prev_sb_cnt
                                        : OPTI_MAX_SANDBOX_MOUNTS;
        memcpy(sess->sandbox_mount_paths, prev_sb_mounts, sizeof(prev_sb_mounts));
        memcpy(sess->game_data_dir, prev_game_dir, sizeof(prev_game_dir));
        if (prev_f120_hooked || prev_f120_cfg_got != 0u) {
            sess->force120_hooked      = prev_f120_hooked;
            sess->force120_status      = prev_f120_status;
            sess->force120_got_count   = prev_f120_cnt;
            sess->orig_vo_open_va      = prev_f120_orig;
            sess->force120_cfg_got_va  = prev_f120_cfg_got;
            sess->orig_vo_configure_va = prev_f120_cfg_orig;
            sess->force120_cfg_stub_va = prev_f120_cfg_stub;
            sess->force120_data_va     = prev_f120_data;
            memcpy(sess->force120_got_vas, prev_f120_vas, sizeof(prev_f120_vas));
        }
        if (prev_ereg_hooked) {
            sess->early_reg_hooked  = prev_ereg_hooked;
            sess->early_reg_gy06    = prev_ereg_gy06;
            sess->early_reg_got_va  = prev_ereg_got;
            sess->early_reg_orig_va = prev_ereg_orig;
            sess->early_reg_stub_va = prev_ereg_stub;
            sess->early_reg_data_va = prev_ereg_data;
        }
        if (prev_diet_hooked) {
            sess->dmem_diet_hooked   = prev_diet_hooked;
            sess->dmem_get_got_va    = prev_diet_get_got;
            sess->dmem_get_orig_va   = prev_diet_get_orig;
            sess->dmem_get_stub_va   = prev_diet_get_stub;
            sess->dmem_avail_got_va  = prev_diet_av_got;
            sess->dmem_avail_orig_va = prev_diet_av_orig;
            sess->dmem_avail_stub_va = prev_diet_av_stub;
            sess->dmem_alloc_got_va       = prev_diet_al_got;
            sess->dmem_alloc_orig_va      = prev_diet_al_orig;
            sess->dmem_alloc_stub_va      = prev_diet_al_stub;
            sess->dmem_alloc_main_got_va  = prev_diet_am_got;
            sess->dmem_alloc_main_orig_va = prev_diet_am_orig;
            sess->dmem_alloc_main_stub_va = prev_diet_am_stub;
            sess->dmem_diet_data_va       = prev_diet_data;
        }
        if (prev_vag_hooked) {
            sess->va_guard_hooked  = prev_vag_hooked;
            sess->va_guard_count   = (prev_vag_cnt <= OPTI_VA_GUARD_MAX_SLOTS)
                                         ? prev_vag_cnt
                                         : OPTI_VA_GUARD_MAX_SLOTS;
            sess->va_guard_data_va = prev_vag_data;
            sess->va_guard_once_va = prev_vag_once;
            memcpy(sess->va_guard_got_va,  prev_vag_got,  sizeof(prev_vag_got));
            memcpy(sess->va_guard_orig_va, prev_vag_orig, sizeof(prev_vag_orig));
            memcpy(sess->va_guard_stub_va, prev_vag_stub, sizeof(prev_vag_stub));
        }
    }
    boot_mut         = *boot;

    if (snprintf(sess->img_path, sizeof(sess->img_path), "%.512s/prism5_module.img", data_dir) >=
            (int)sizeof(sess->img_path) ||
        snprintf(sess->boot_path, sizeof(sess->boot_path), "%.512s/prism5_boot.bin", data_dir) >=
            (int)sizeof(sess->boot_path)) {
        set_inject_status(sess, -2, "data_dir path too long");
        return -2;
    }

    /* Always write bootstrap descriptor (world-readable for non-root game UID) */
    (void)write_file_atomic(sess->boot_path, &boot_mut, sizeof(boot_mut));

    if (opti_injector_get_embedded_module(data_dir, &mod_elf, &mod_len, &must_free) != 0) {
        set_inject_status(sess, -3, "no embedded prism5_module.elf; daemon-only");
        opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "%s", sess->last_detail);
        return -3;
    }

    if (opti_elf_plan_module(mod_elf, mod_len, &plan) != 0) {
        set_inject_status(sess, -4, "invalid embedded module ELF64 (%zu bytes)", mod_len);
        opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
        if (must_free) { free((void *)(uintptr_t)mod_elf); }
        return -4;
    }
    sess->module_total_size = plan.total_size;

#ifdef __PROSPERO__
    {
        const uint64_t     cave_va     = eboot->cave_va;
        const size_t       cave_len    = eboot->cave_len;
        uint64_t           got_va          = 0u;
        uint64_t           orig_flip       = 0u;
        uint64_t           reg_got_va      = 0u;
        uint64_t           orig_reg_va     = 0u;
        uint64_t           sfr_got_va      = 0u;
        uint64_t           orig_sfr_va     = 0u;
        uint8_t            flip_is_agc_dcb = 0u;
        OptiCaveSlot       slots[3];
        uint8_t            flip_code[256];
        uint8_t            thread_code[1024];
        size_t             flip_len;
        size_t             thread_len;
        OptiInjectHandoff  h;
        uint8_t           *reloc_img   = NULL;
        OptiElfRelocReport rep;
        OptiPs5ResolveCtx  rctx;
        int                tries;
        int                read_errs   = 0;
        int                ok_exec     = 0;
        int                external_fg = 0;
        OptiDmemDietData   last_dd_stat;
        int                has_last_dd_stat = 0;
        int                boot_file_ok     = 0;

        memset(&last_dd_stat, 0, sizeof(last_dd_stat));

        if (pid <= 0 || cave_va == 0u || cave_len < 0x900u) {
            set_inject_status(sess, -5, "code cave unavailable or too small (%zu B)", cave_len);
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "%s", sess->last_detail);
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            return -5;
        }

        if (find_flip_got_ps5(pid, eboot, &boot_mut.active_profile,
                              &got_va, &orig_flip, &flip_is_agc_dcb, &external_fg) != 0) {
            if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u &&
                opti_proc_query_state(pid) != OPTI_PROC_GONE) {
                OptiDmemDietData dd_stat;
                memset(&dd_stat, 0, sizeof(dd_stat));
                if (opti_proc_mem_read(pid, sess->dmem_diet_data_va, &dd_stat, sizeof(dd_stat)) == 0) {
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                   "dmem_diet: flip-miss stats get_calls=%u clamp_calls=%u alloc=%u main=%u rescue=%u fail=%u real=%lluM cap=%lluM ceil=%lluM",
                                   (unsigned)dd_stat.get_calls,
                                   (unsigned)dd_stat.clamp_calls,
                                   (unsigned)dd_stat.alloc_calls,
                                   (unsigned)dd_stat.main_calls,
                                   (unsigned)dd_stat.rescue_calls,
                                   (unsigned)dd_stat.rescue_fail_calls,
                                   (unsigned long long)(dd_stat.real_total >> 20),
                                   ((int64_t)dd_stat.capped_total > 0)
                                       ? (unsigned long long)(dd_stat.capped_total >> 20)
                                       : 0ull,
                                   (unsigned long long)(dd_stat.rescue_ceiling >> 20));
                }
            }
            set_inject_status(sess, -6, "flip GOT not found in target eboot");
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "%s", sess->last_detail);
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            return -6;
        }
        boot_mut.flip_got_va     = got_va;
        boot_mut.orig_flip_va    = orig_flip;
        boot_mut.flip_is_agc_dcb = flip_is_agc_dcb;

        /* Tier B ride-along GOT discovery for sceVideoOutRegisterBuffers2:
         * reuse our pre-boot early_reg capture stub handoff if armed (unless overwritten by
         * an external FG tool after boot), else discover live. */
        if (sess->early_reg_hooked && sess->early_reg_got_va != 0u && sess->early_reg_orig_va != 0u) {
            uint64_t live_reg = 0u;
            if (opti_proc_mem_read(pid, sess->early_reg_got_va, &live_reg, sizeof(live_reg)) == 0 &&
                live_reg != sess->early_reg_stub_va) {
                if (is_external_fg_hook_va(live_reg, eboot, &sess->early_reg_orig_va, 1u)) {
                    external_fg = 1;
                } else if (!external_fg) {
                    uint64_t exp_va = live_reg;
                    if (is_external_got_va(live_reg, eboot)) {
                        if (live_reg != sess->early_reg_orig_va && sess->early_reg_data_va != 0u) {
                            (void)opti_proc_mem_write(pid, sess->early_reg_data_va, &live_reg, sizeof(live_reg));
                            sess->early_reg_orig_va = live_reg;
                        }
                        if (set_got_ps5(pid, sess->early_reg_got_va, sess->early_reg_stub_va) == 0) {
                            exp_va = sess->early_reg_stub_va;
                        }
                    }
                    boot_mut.reg_bufs_got_va      = sess->early_reg_got_va;
                    boot_mut.orig_reg_bufs_va     = sess->early_reg_orig_va;
                    boot_mut.reg_bufs_expected_va = exp_va;
                    boot_mut.early_swap_data_va   = sess->early_reg_data_va;
                    sess->reg_bufs_got_va         = sess->early_reg_got_va;
                    sess->orig_reg_bufs_va        = sess->early_reg_orig_va;
                }
            } else if (!external_fg) {
                boot_mut.reg_bufs_got_va      = sess->early_reg_got_va;
                boot_mut.orig_reg_bufs_va     = sess->early_reg_orig_va;
                boot_mut.reg_bufs_expected_va = sess->early_reg_stub_va;
                boot_mut.early_swap_data_va   = sess->early_reg_data_va;
                sess->reg_bufs_got_va         = sess->early_reg_got_va;
                sess->orig_reg_bufs_va        = sess->early_reg_orig_va;
            }
        } else if (!external_fg &&
                   find_reg_bufs_got_ps5(pid, eboot, &boot_mut.active_profile,
                                         &reg_got_va, &orig_reg_va, &external_fg) == 0) {
            if (!external_fg &&
                opti_injector_install_early_reg(sess, pid, eboot, &boot_mut.active_profile) == 0 &&
                sess->early_reg_hooked && sess->early_reg_got_va != 0u && sess->early_reg_orig_va != 0u) {
                boot_mut.reg_bufs_got_va      = sess->early_reg_got_va;
                boot_mut.orig_reg_bufs_va     = sess->early_reg_orig_va;
                boot_mut.reg_bufs_expected_va = sess->early_reg_stub_va;
                boot_mut.early_swap_data_va   = sess->early_reg_data_va;
                sess->reg_bufs_got_va         = sess->early_reg_got_va;
                sess->orig_reg_bufs_va        = sess->early_reg_orig_va;
            } else {
                boot_mut.reg_bufs_got_va  = reg_got_va;
                boot_mut.orig_reg_bufs_va = orig_reg_va;
                sess->reg_bufs_got_va     = reg_got_va;
                sess->orig_reg_bufs_va    = orig_reg_va;
            }
        }

        /* Optional universal sceVideoOutSetFlipRate GOT discovery (120 Hz >=3 crash guard + FG lock) */
        if (!external_fg &&
            find_set_flip_rate_got_ps5(pid, eboot, &sfr_got_va, &orig_sfr_va) == 0) {
            boot_mut.set_flip_rate_got_va  = sfr_got_va;
            boot_mut.orig_set_flip_rate_va = orig_sfr_va;
            sess->set_flip_rate_got_va     = sfr_got_va;
            sess->orig_set_flip_rate_va    = orig_sfr_va;
        }

        /* Catch #3: External FG tool (e.g. ViceTuner fg=1) owns the flip/RegisterBuffers2 GOT.
         * Do NOT abort module injection — still run our 1-shot bootstrap trampoline (chaining &
         * immediately restoring `orig_flip`) so Prism5 Upscaler + RCAS loads cleanly, while zeroing
         * all runtime flip/reg/rate GOT VAs so OptiFlipPacer stays strictly in safe standby! */
        if (external_fg) {
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "external FG hook detected — keeping Prism5 Flip Pacer in standby; Prism5 upscaler remains active");
            boot_mut.flip_got_va           = 0u;
            boot_mut.orig_flip_va          = 0u;
            boot_mut.flip_is_agc_dcb       = 0u;
            boot_mut.reg_bufs_got_va       = 0u;
            boot_mut.orig_reg_bufs_va      = 0u;
            boot_mut.reg_bufs_expected_va  = 0u;
            boot_mut.early_swap_data_va    = 0u;
            boot_mut.set_flip_rate_got_va  = 0u;
            boot_mut.orig_set_flip_rate_va = 0u;
            sess->reg_bufs_got_va          = 0u;
            sess->orig_reg_bufs_va         = 0u;
            sess->set_flip_rate_got_va     = 0u;
            sess->orig_set_flip_rate_va    = 0u;
        }

        /* Pre-resolve VideoOut 120 Hz + AGC DCB submit entrypoints & populate dynsec + Tier 2 GOT map */
        boot_mut.fn_vo_is_output_supp   = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutIsOutputSupported");
        boot_mut.fn_vo_configure_output = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutConfigureOutput");
        /* sceAgcDriverSubmitDcb lives in libSceAgcDriver.sprx (k_ps5_agcd) first, k_ps5_agc fallback! */
        boot_mut.fn_agc_submit_dcb      = resolve_ps5_sym_libs(pid, k_ps5_agcd, 2u, "sceAgcDriverSubmitDcb");
        if (boot_mut.fn_agc_submit_dcb == 0u) {
            boot_mut.fn_agc_submit_dcb  = resolve_ps5_nid_libs(pid, k_ps5_agcd, 2u, "UglJIZjGssM");
        }
        if (boot_mut.fn_agc_submit_dcb == 0u) {
            boot_mut.fn_agc_submit_dcb  = resolve_ps5_sym_libs(pid, k_ps5_agc, 2u, "sceAgcDriverSubmitDcb");
        }
        if (boot_mut.fn_agc_submit_dcb == 0u) {
            boot_mut.fn_agc_submit_dcb  = resolve_ps5_nid_libs(pid, k_ps5_agc, 2u, "UglJIZjGssM");
        }
        boot_mut.fn_agc_suspend_point   = resolve_ps5_sym_libs(pid, k_ps5_agc, 2u, "sceAgcSuspendPoint");
        if (boot_mut.fn_agc_suspend_point == 0u) {
            boot_mut.fn_agc_suspend_point = resolve_ps5_nid_libs(pid, k_ps5_agc, 2u, "h9z6+0hEydk");
        }
        if (boot_mut.fn_agc_suspend_point == 0u) {
            boot_mut.fn_agc_suspend_point = resolve_ps5_sym_libs(pid, k_ps5_agcd, 2u, "sceAgcSuspendPoint");
        }
        boot_mut.hdmi_120hz_boot_state    = opti_injector_poll_force120(sess);
        boot_mut.has_dynsec_got_map       = eboot->has_dynsec_got_map;
        boot_mut.dyn_reg_bufs_got_va      = eboot->dynsec_got[OPTI_DYNHOOK_REG_BUFS2];
        boot_mut.agc_dcb_flip_got_va      = eboot->dynsec_got[OPTI_DYNHOOK_AGC_DCB_FLIP];
        boot_mut.agc_acb_flip_got_va      = eboot->dynsec_got[OPTI_DYNHOOK_AGC_ACB_FLIP];
        boot_mut.vo_submit_flip_got_va    = eboot->dynsec_got[OPTI_DYNHOOK_VO_SUBMIT_FLIP];
        boot_mut.vo_submit_flip2_got_va   = eboot->dynsec_got[OPTI_DYNHOOK_VO_SUBMIT_FLIP2];
        boot_mut.agc_submit_flip_got_va   = eboot->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_FLIP];
        boot_mut.gnm_submit_flip_got_va   = eboot->dynsec_got[OPTI_DYNHOOK_GNM_SUBMIT_FLIP];
        boot_mut.agc_submit_dcb_got_va       = eboot->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_DCB];
        boot_mut.agc_submit_multi_dcb_got_va = eboot->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB];
        boot_mut.agc_submit_acb_got_va       = eboot->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_ACB];
        boot_mut.agc_submit_multi_acb_got_va = eboot->dynsec_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB];
        boot_mut.gnm_submit_cb_got_va        = eboot->dynsec_got[OPTI_DYNHOOK_GNM_SUBMIT_CB];
        boot_mut.vo_open_got_va              = eboot->dynsec_got[OPTI_DYNHOOK_VO_OPEN];
        boot_mut.dyn_set_flip_rate_got_va    = eboot->dynsec_got[OPTI_DYNHOOK_SET_FLIP_RATE];
        boot_mut.pssr_size_got_va            = eboot->dynsec_got[OPTI_DYNHOOK_PSSR_SIZE];
        boot_mut.pssr_write_got_va           = eboot->dynsec_got[OPTI_DYNHOOK_PSSR_WRITE];

        /* Tier 2 dlsym/NID + eboot GOT scan fallback for DCB/ACB submit & PSSR hooks (unblocks
         * live dcb_probe & PSSR GOT attach zero-INI even when kernel dynsec returned 0!) */
        if (boot_mut.agc_submit_dcb_got_va == 0u) {
            boot_mut.agc_submit_dcb_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_agcd, 2u, k_ps5_agc, 2u, "sceAgcDriverSubmitDcb", "UglJIZjGssM");
        }
        if (boot_mut.agc_submit_multi_dcb_got_va == 0u) {
            boot_mut.agc_submit_multi_dcb_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_agcd, 2u, k_ps5_agc, 2u, "sceAgcDriverSubmitMultiDcbs", "6UzEidRZwkg");
        }
        if (boot_mut.agc_submit_acb_got_va == 0u) {
            boot_mut.agc_submit_acb_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_agcd, 2u, k_ps5_agc, 2u, "sceAgcDriverSubmitAcb", "gSRnr79F8tQ");
        }
        if (boot_mut.agc_submit_multi_acb_got_va == 0u) {
            boot_mut.agc_submit_multi_acb_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_agcd, 2u, k_ps5_agc, 2u, "sceAgcDriverSubmitMultiAcbs", "HF3YllT3mXU");
        }
        if (boot_mut.gnm_submit_cb_got_va == 0u) {
            boot_mut.gnm_submit_cb_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_gnm, 2u, NULL, 0u, "sceGnmSubmitCommandBuffers", "zwY0YV91TTI");
        }
        if (boot_mut.pssr_size_got_va == 0u) {
            boot_mut.pssr_size_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_pssr, 2u, NULL, 0u, "scePsmlMfsr2GetRequiredSize", "ZLL31lzzxr4");
        }
        if (boot_mut.pssr_write_got_va == 0u) {
            boot_mut.pssr_write_got_va = find_aux_got_tier2_ps5(
                pid, eboot, k_ps5_pssr, 2u, NULL, 0u, "scePsmlMfsr2WriteCommands", "lrJwpLjKXRc");
        }

        /* Backfill primary Tier 2-discovered GOTs into both boot_mut and sess->tier2_got[] */
        memset(sess->tier2_got, 0, sizeof(sess->tier2_got));
        if (boot_mut.dyn_reg_bufs_got_va == 0u) {
            boot_mut.dyn_reg_bufs_got_va =
                (boot_mut.reg_bufs_got_va != 0u) ? boot_mut.reg_bufs_got_va : sess->early_reg_got_va;
        }
        if (boot_mut.vo_open_got_va == 0u && sess->force120_got_count > 0u) {
            boot_mut.vo_open_got_va = sess->force120_got_vas[0];
        }
        if (boot_mut.dyn_set_flip_rate_got_va == 0u) {
            boot_mut.dyn_set_flip_rate_got_va = boot_mut.set_flip_rate_got_va;
        }
        if (got_va != 0u) {
            if (flip_is_agc_dcb && boot_mut.agc_dcb_flip_got_va == 0u) {
                boot_mut.agc_dcb_flip_got_va = got_va;
            } else if (!flip_is_agc_dcb && boot_mut.vo_submit_flip_got_va == 0u) {
                boot_mut.vo_submit_flip_got_va = got_va;
            }
        }
        sess->tier2_got[OPTI_DYNHOOK_REG_BUFS2]       = boot_mut.dyn_reg_bufs_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_DCB_FLIP]    = boot_mut.agc_dcb_flip_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_ACB_FLIP]    = boot_mut.agc_acb_flip_got_va;
        sess->tier2_got[OPTI_DYNHOOK_VO_SUBMIT_FLIP]  = boot_mut.vo_submit_flip_got_va;
        sess->tier2_got[OPTI_DYNHOOK_VO_SUBMIT_FLIP2] = boot_mut.vo_submit_flip2_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_FLIP] = boot_mut.agc_submit_flip_got_va;
        sess->tier2_got[OPTI_DYNHOOK_GNM_SUBMIT_FLIP] = boot_mut.gnm_submit_flip_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_DCB]  = boot_mut.agc_submit_dcb_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_ACB]  = boot_mut.agc_submit_acb_got_va;
        sess->tier2_got[OPTI_DYNHOOK_GNM_SUBMIT_CB]   = boot_mut.gnm_submit_cb_got_va;
        sess->tier2_got[OPTI_DYNHOOK_VO_OPEN]         = boot_mut.vo_open_got_va;
        sess->tier2_got[OPTI_DYNHOOK_SET_FLIP_RATE]   = boot_mut.dyn_set_flip_rate_got_va;
        sess->tier2_got[OPTI_DYNHOOK_PSSR_SIZE]            = boot_mut.pssr_size_got_va;
        sess->tier2_got[OPTI_DYNHOOK_PSSR_WRITE]           = boot_mut.pssr_write_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB] = boot_mut.agc_submit_multi_dcb_got_va;
        sess->tier2_got[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB] = boot_mut.agc_submit_multi_acb_got_va;
        if (boot_mut.agc_submit_dcb_got_va != 0u || boot_mut.agc_submit_multi_dcb_got_va != 0u ||
            boot_mut.agc_submit_acb_got_va != 0u || boot_mut.agc_submit_multi_acb_got_va != 0u ||
            boot_mut.gnm_submit_cb_got_va != 0u ||
            boot_mut.pssr_size_got_va != 0u || boot_mut.pssr_write_got_va != 0u || got_va != 0u) {
            boot_mut.has_dynsec_got_map = 1u;
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "autodetect",
                       "tier2_got: dcb=%#llx/%#llx acb=%#llx/%#llx gnm=%#llx pssr=%#llx/%#llx fn_dcb=%#llx",
                       (unsigned long long)boot_mut.agc_submit_dcb_got_va,
                       (unsigned long long)boot_mut.agc_submit_multi_dcb_got_va,
                       (unsigned long long)boot_mut.agc_submit_acb_got_va,
                       (unsigned long long)boot_mut.agc_submit_multi_acb_got_va,
                       (unsigned long long)boot_mut.gnm_submit_cb_got_va,
                       (unsigned long long)boot_mut.pssr_size_got_va,
                       (unsigned long long)boot_mut.pssr_write_got_va,
                       (unsigned long long)boot_mut.fn_agc_submit_dcb);

        /* Reserve the full cave tail used by any installed early hook; GY06's
         * journal layout needs 2048 B rather than the generic 1280 B slice. */
        {
            const size_t tail_reserve = opti_cave_tail_reserve_bytes(
                sess->va_guard_hooked, sess->dmem_diet_hooked,
                sess->early_reg_hooked, sess->early_reg_gy06,
                sess->force120_hooked, sess->force120_cfg_got_va != 0u);
            size_t usable_cave_len = cave_len;
            if (tail_reserve > 0u) {
                if (cave_len <= tail_reserve) {
                    usable_cave_len = 0u;
                } else {
                    const uint64_t reserved_lo =
                        (cave_va + (uint64_t)cave_len - (uint64_t)tail_reserve) & ~UINT64_C(63);
                    usable_cave_len = (reserved_lo > cave_va) ? (size_t)(reserved_lo - cave_va) : 0u;
                }
                if (usable_cave_len < 0x800u) {
                    set_inject_status(sess, -8,
                                      "code cave too small after %zu B tail reserve (%zu B usable)",
                                      tail_reserve, usable_cave_len);
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "%s", sess->last_detail);
                    if (must_free) { free((void *)(uintptr_t)mod_elf); }
                    return -8;
                }
            }

        /* Place flip hook (256B), loader thread (1024B), and compact handoff (~768B).
         * Use direct 64B-aligned slots inside the reserved .eh_frame tail (DWARF bytes),
         * and run pad-byte collision scanning on .text padding caves. */
        memset(slots, 0, sizeof(slots));
        slots[0].name = "prism5_flip_hook";
        slots[0].len  = 256u;
        slots[1].name = "prism5_loader_thread";
        slots[1].len  = 1024u;
        slots[2].name = "prism5_handoff";
        slots[2].len  = (uint32_t)((sizeof(OptiInjectHandoff) + 63u) & ~63u);

        {
            int placed = 0;
            if (!eboot->cave_is_eh_frame) {
                uint8_t *cave_copy = (uint8_t *)malloc(usable_cave_len);
                if (cave_copy && opti_proc_mem_read(pid, cave_va, cave_copy, usable_cave_len) == 0 &&
                    opti_cave_place_slots(cave_va, cave_copy, usable_cave_len, NULL, 0u, slots, 3u) == -1) {
                    placed = 1;
                }
                free(cave_copy);
            }
            if (!placed) {
                const uint64_t a0 = (cave_va + 63u) & ~UINT64_C(63);
                const uint64_t a1 = (a0 + slots[0].len + 63u) & ~UINT64_C(63);
                const uint64_t a2 = (a1 + slots[1].len + 63u) & ~UINT64_C(63);
                if (a2 + slots[2].len > cave_va + (uint64_t)usable_cave_len) {
                    set_inject_status(sess, -8, "code cave too small for aligned slots");
                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject", "%s", sess->last_detail);
                    if (must_free) { free((void *)(uintptr_t)mod_elf); }
                    return -8;
                }
                slots[0].assigned_va = a0;
                slots[1].assigned_va = a1;
                slots[2].assigned_va = a2;
            }
        }
        }

        /* Populate OptiInjectHandoff via kernel_dynlib_dlsym across PS5 library arrays.
         * Reserve an extra 128 KiB tail (16 KiB OptiModuleBootstrap + 112 KiB OptiSharedState)
         * after plan.total_size so sandboxed games that block open() can receive both structs
         * directly in RW game memory via kernel copyin with zero filesystem access! */
        const uint64_t total_alloc    = plan.total_size + OPTI_SANDBOX_TAIL_BYTES;
        uint64_t       expected_cksum = 0u;
        memset(&h, 0, sizeof(h));
        h.image_size        = total_alloc;
        h.entry_rva         = plan.entry_rva;
        h.init_array_rva    = plan.init_array_rva;
        h.init_array_cnt    = plan.init_array_sz / 8u;
        h.dms_end           = boot_mut.dmem_total_bytes ? boot_mut.dmem_total_bytes : UINT64_C(0x380000000);
        h.fn_pthread_create = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "scePthreadCreate");
        h.fn_usleep         = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelUsleep");
        h.fn_open           = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "open");
        if (!h.fn_open)  { h.fn_open  = resolve_ps5_sym_libs(pid, k_ps5_lc, 5u, "open"); }
        h.fn_read           = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "read");
        if (!h.fn_read)  { h.fn_read  = resolve_ps5_sym_libs(pid, k_ps5_lc, 5u, "read"); }
        h.fn_close          = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "close");
        if (!h.fn_close) { h.fn_close = resolve_ps5_sym_libs(pid, k_ps5_lc, 5u, "close"); }
        h.fn_mmap           = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "mmap");
        if (!h.fn_mmap) {
            h.fn_mmap = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "BPE9s9vQQXo");
        }
        if (!h.fn_mmap) {
            h.fn_mmap = resolve_ps5_sym_libs(pid, k_ps5_lc, 5u, "mmap");
        }
        h.fn_alloc_direct   = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelAllocateDirectMemory");
        if (!h.fn_alloc_direct) {
            h.fn_alloc_direct = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "rTXw65xmLIA");
        }
        h.fn_map_direct     = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelMapDirectMemory");
        if (!h.fn_map_direct) {
            h.fn_map_direct = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "L-Q3LEjIbgA");
        }
        h.fn_map_flex       = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelMapFlexibleMemory");
        if (!h.fn_map_flex) {
            h.fn_map_flex = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "IWIBBdTHit4");
        }
        h.fn_get_dmem_size  = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelGetDirectMemorySize");
        if (!h.fn_get_dmem_size) {
            h.fn_get_dmem_size = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "pO96TwzOm5E");
        }

        /* Pre-resolve Direct Memory probe/alloc/map/release for the in-process module */
        boot_mut.fn_avail_direct = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelAvailableDirectMemorySize");
        if (!boot_mut.fn_avail_direct) {
            boot_mut.fn_avail_direct = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "C0f7TJcbfac");
        }
        boot_mut.fn_alloc_direct   = h.fn_alloc_direct;
        boot_mut.fn_map_direct     = h.fn_map_direct;
        boot_mut.fn_release_direct = resolve_ps5_sym_libs(pid, k_ps5_kl, 3u, "sceKernelReleaseDirectMemory");
        if (!boot_mut.fn_release_direct) {
            boot_mut.fn_release_direct = resolve_ps5_nid_libs(pid, k_ps5_kl, 3u, "MBuItvba6z8");
        }
        h.fn_release_direct = boot_mut.fn_release_direct;
        h.orig_flip_va      = orig_flip;
        /* Expose <data_dir> inside the game's sandbox via nullfs BEFORE writing boot/handoff paths
         * so fallback mountpoints (/temp0/prism5, /download0/prism5) propagate into boot_mut & h! */
        ensure_sandbox_data_mount_ps5(sess, boot_mut.title_id, data_dir);
        {
            const char *gdir = (sess->game_data_dir[0] != '\0') ? sess->game_data_dir : data_dir;
            (void)snprintf(boot_mut.shared_state_path, sizeof(boot_mut.shared_state_path),
                           "%.112s/ipc.shm", gdir);
            (void)snprintf(boot_mut.data_dir, sizeof(boot_mut.data_dir), "%.127s", gdir);
            boot_file_ok = (write_file_atomic(sess->boot_path, &boot_mut, sizeof(boot_mut)) == 0);

            if (!h.fn_pthread_create || !h.fn_open || !h.fn_read || !h.fn_close || !h.fn_usleep ||
                (!h.fn_mmap && !h.fn_map_flex && !(h.fn_alloc_direct && h.fn_map_direct))) {
                set_inject_status(sess, -9, "failed resolving libkernel/libc primitives in target");
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject",
                               "%s (create=%#llx flex=%#llx mmap=%#llx dm=%#llx/%#llx open=%#llx)",
                               sess->last_detail,
                               (unsigned long long)h.fn_pthread_create,
                               (unsigned long long)h.fn_map_flex,
                               (unsigned long long)h.fn_mmap,
                               (unsigned long long)h.fn_alloc_direct,
                               (unsigned long long)h.fn_map_direct,
                               (unsigned long long)h.fn_open);
                if (must_free) { free((void *)(uintptr_t)mod_elf); }
                return -9;
            }
            strncpy(h.thread_name, "Prism5Loader", sizeof(h.thread_name) - 1u);
            (void)snprintf(h.img_path, sizeof(h.img_path), "%.224s/prism5_module.img", gdir);
            (void)snprintf(h.boot_path, sizeof(h.boot_path), "%.220s/prism5_boot.bin", gdir);
        }

        flip_len   = opti_inject_emit_flip_hook(flip_code, sizeof(flip_code),
                                                slots[2].assigned_va,
                                                slots[1].assigned_va);
        thread_len = opti_inject_emit_loader_thread(thread_code, sizeof(thread_code));
        if (flip_len == 0u || thread_len == 0u) {
            set_inject_status(sess, -10, "failed emitting x86-64 loader stubs");
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            return -10;
        }

        /* Make full 16 KiB-aligned cave span RWX with per-page readback check */
        if (opti_cave_make_exec_ps5(pid, cave_va, cave_len) != 0) {
            const uint64_t cpg   = cave_va & ~UINT64_C(0x3FFF);
            const int      cprot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)cpg, 0x4000u);
            const int      alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
            set_inject_status(sess, -11,
                              "cave mprotect RWX failed (va=%#llx len=%zu prot=%d alive=%d)",
                              (unsigned long long)cave_va, cave_len, cprot, alive);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            return -11;
        }
        {
            const char *fail_slot = NULL;
            uint64_t    fail_va   = 0u;
            size_t      fail_len  = 0u;
            if (opti_proc_mem_write(pid, slots[2].assigned_va, &h, sizeof(h)) != 0) {
                fail_slot = "handoff";
                fail_va   = slots[2].assigned_va;
                fail_len  = sizeof(h);
            } else if (opti_proc_mem_write(pid, slots[1].assigned_va, thread_code, thread_len) != 0) {
                fail_slot = "thread";
                fail_va   = slots[1].assigned_va;
                fail_len  = thread_len;
            } else if (opti_proc_mem_write(pid, slots[0].assigned_va, flip_code, flip_len) != 0) {
                fail_slot = "flip";
                fail_va   = slots[0].assigned_va;
                fail_len  = flip_len;
            }
            if (fail_slot) {
                const uint64_t fpg   = fail_va & ~UINT64_C(0x3FFF);
                const int      fprot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)fpg, 0x4000u);
                const int      alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
                set_inject_status(sess, -12,
                                  "cave write failed (%s va=%#llx len=%zu prot=%d alive=%d)",
                                  fail_slot, (unsigned long long)fail_va, fail_len, fprot, alive);
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject",
                               "%s (cave=%#llx cave_len=%zu)",
                               sess->last_detail, (unsigned long long)cave_va, cave_len);
                if (must_free) { free((void *)(uintptr_t)mod_elf); }
                return -12;
            }
        }

        sess->flip_got_va  = got_va;
        sess->orig_flip_va = orig_flip;
        sess->handoff_va   = slots[2].assigned_va;

        /* One-shot GOT swap wrapped in SIGSTOP/SIGCONT -> triggers on next game flip */
        if (set_got_ps5(pid, got_va, slots[0].assigned_va) != 0) {
            set_inject_status(sess, -13, "failed installing one-shot flip GOT");
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            return -13;
        }
        sess->got_hooked = 1u;

        /* Wait up to 25 seconds for loader thread to allocate the RW module region.
         * Cold-boot UE5 titles (e.g. PB0 after reboot) can take >10s before their first flip,
         * and some titles bind AgcSubmitDcb once at init while rendering via AgcSubmitMultiDcbs
         * + AgcDcbSetFlip. Cycle cleanly across all available trigger GOTs every 3.0 s while
         * spawned==0 && stage==0 so we never get stranded on a dormant GOT slot! */
        {
            typedef struct TriggerCand {
                uint64_t    got;
                uint64_t    orig;
                const char *tag;
            } TriggerCand;
            TriggerCand trigs[4];
            uint32_t    n_trig      = 0u;
            uint32_t    trig_idx    = 0u;
            uint64_t    active_got  = got_va;
            uint64_t    active_orig = orig_flip;

            trigs[n_trig].got  = got_va;
            trigs[n_trig].orig = orig_flip;
            trigs[n_trig].tag  = "flip";
            n_trig++;

            /* Candidate 2: sceAgcDriverSubmitMultiDcbs (bound or lazy via pre-resolved PRX) */
            if (boot_mut.agc_submit_multi_dcb_got_va != 0u &&
                boot_mut.agc_submit_multi_dcb_got_va != got_va &&
                n_trig < 4u) {
                uint64_t cur = 0u;
                uint64_t fn  = 0u;
                if (opti_proc_mem_read(pid, boot_mut.agc_submit_multi_dcb_got_va, &cur, sizeof(cur)) == 0 &&
                    is_external_got_va(cur, eboot)) {
                    fn = cur;
                } else {
                    fn = resolve_ps5_sym_libs(pid, k_ps5_agcd, 2u, "sceAgcDriverSubmitMultiDcbs");
                    if (fn == 0u) {
                        fn = resolve_ps5_nid_libs(pid, k_ps5_agcd, 2u, "6UzEidRZwkg");
                    }
                    if (fn == 0u) {
                        fn = resolve_ps5_sym_libs(pid, k_ps5_agc, 2u, "sceAgcDriverSubmitMultiDcbs");
                    }
                }
                if (fn != 0u) {
                    trigs[n_trig].got  = boot_mut.agc_submit_multi_dcb_got_va;
                    trigs[n_trig].orig = fn;
                    trigs[n_trig].tag  = "multi_dcb";
                    n_trig++;
                }
            }

            /* Candidate 3: sceAgcDriverSubmitDcb (bound or lazy via boot_mut.fn_agc_submit_dcb) */
            if (boot_mut.agc_submit_dcb_got_va != 0u &&
                boot_mut.agc_submit_dcb_got_va != got_va &&
                boot_mut.agc_submit_dcb_got_va != boot_mut.agc_submit_multi_dcb_got_va &&
                n_trig < 4u) {
                uint64_t cur = 0u;
                uint64_t fn  = 0u;
                if (opti_proc_mem_read(pid, boot_mut.agc_submit_dcb_got_va, &cur, sizeof(cur)) == 0 &&
                    is_external_got_va(cur, eboot)) {
                    fn = cur;
                } else {
                    fn = boot_mut.fn_agc_submit_dcb;
                }
                if (fn != 0u) {
                    trigs[n_trig].got  = boot_mut.agc_submit_dcb_got_va;
                    trigs[n_trig].orig = fn;
                    trigs[n_trig].tag  = "submit_dcb";
                    n_trig++;
                }
            }

            /* Candidate 4: Alternate flip GOT (VoSubmitFlip <-> AgcDcbSetFlip) */
            if (n_trig < 4u) {
                uint64_t    alt_got = 0u;
                uint64_t    alt_fn  = 0u;
                const char *alt_tag = "alt_flip";
                if (boot_mut.vo_submit_flip_got_va != 0u && boot_mut.vo_submit_flip_got_va != got_va) {
                    uint64_t cur = 0u;
                    alt_got = boot_mut.vo_submit_flip_got_va;
                    alt_tag = "vo_flip";
                    if (opti_proc_mem_read(pid, alt_got, &cur, sizeof(cur)) == 0 &&
                        is_external_got_va(cur, eboot)) {
                        alt_fn = cur;
                    } else {
                        alt_fn = resolve_ps5_sym_libs(pid, k_ps5_vo, 2u, "sceVideoOutSubmitFlip");
                    }
                } else if (boot_mut.agc_dcb_flip_got_va != 0u && boot_mut.agc_dcb_flip_got_va != got_va) {
                    uint64_t cur = 0u;
                    alt_got = boot_mut.agc_dcb_flip_got_va;
                    alt_tag = "agc_flip";
                    if (opti_proc_mem_read(pid, alt_got, &cur, sizeof(cur)) == 0 &&
                        is_external_got_va(cur, eboot)) {
                        alt_fn = cur;
                    } else {
                        alt_fn = resolve_ps5_sym_libs(pid, k_ps5_agc, 2u, "sceAgcDcbSetFlip");
                    }
                }
                if (alt_got != 0u && alt_fn != 0u) {
                    trigs[n_trig].got  = alt_got;
                    trigs[n_trig].orig = alt_fn;
                    trigs[n_trig].tag  = alt_tag;
                    n_trig++;
                }
            }

            if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u &&
                opti_proc_mem_read(pid, sess->dmem_diet_data_va, &last_dd_stat, sizeof(last_dd_stat)) == 0) {
                has_last_dd_stat = 1;
            }
            read_errs = 0;
            for (tries = 0; tries < 500; ++tries) {
                inject_sleep_ms(50u);
                if (opti_proc_mem_read(pid, slots[2].assigned_va, &h, sizeof(h)) != 0) {
                    read_errs++;
                    if (read_errs >= 15 || opti_proc_query_state(pid) == OPTI_PROC_GONE) {
                        break;
                    }
                    continue;
                }
                read_errs = 0;
                if ((tries % 5) == 4 && sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u &&
                    opti_proc_mem_read(pid, sess->dmem_diet_data_va, &last_dd_stat, sizeof(last_dd_stat)) == 0) {
                    has_last_dd_stat = 1;
                }
                if (h.stage != 0u) {
                    break;
                }
                if ((tries % 10) == 9 && opti_proc_query_state(pid) == OPTI_PROC_GONE) {
                    break;
                }
                if (n_trig > 1u && tries > 0 && (tries % 60) == 0 && h.spawned == 0u) {
                    const uint32_t next_idx = (trig_idx + 1u) % n_trig;
                    const uint64_t fb_got   = trigs[next_idx].got;
                    const uint64_t fb_orig  = trigs[next_idx].orig;
                    const uint64_t orig_va_slot =
                        slots[2].assigned_va + (uint64_t)offsetof(OptiInjectHandoff, orig_flip_va);
                    int h_ok;
                    (void)set_got_ps5(pid, active_got, active_orig);
                    sess->got_hooked = 0u;
                    /* Drain any in-flight thread inside slots[0] before updating h.orig_flip_va */
                    inject_sleep_ms(30u);
                    /* Re-check spawned after restoring current GOT so we never double-spawn */
                    h_ok = (opti_proc_mem_read(pid, slots[2].assigned_va, &h, sizeof(h)) == 0);
                    if (h_ok && h.spawned == 0u && h.stage == 0u &&
                        opti_proc_mem_write(pid, orig_va_slot, &fb_orig, sizeof(fb_orig)) == 0 &&
                        set_got_ps5(pid, fb_got, slots[0].assigned_va) == 0) {
                        trig_idx           = next_idx;
                        active_got         = fb_got;
                        active_orig        = fb_orig;
                        sess->flip_got_va  = active_got;
                        sess->orig_flip_va = active_orig;
                        sess->got_hooked   = 1u;
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                       "trigger idle 3.0s; rotated one-shot trigger to %s GOT %#llx -> %#llx",
                                       trigs[next_idx].tag,
                                       (unsigned long long)fb_got,
                                       (unsigned long long)fb_orig);
                    } else if (h_ok && h.stage != 0u) {
                        break;
                    } else if (h_ok && h.spawned == 0u) {
                        if (opti_proc_mem_write(pid, orig_va_slot, &active_orig, sizeof(active_orig)) == 0 &&
                            set_got_ps5(pid, active_got, slots[0].assigned_va) == 0) {
                            sess->got_hooked = 1u;
                        }
                    }
                }
            }

            /* Immediately restore the active one-shot trigger GOT via SIGSTOP/SIGCONT */
            if (sess->got_hooked) {
                (void)set_got_ps5(pid, active_got, active_orig);
                sess->got_hooked = 0u;
            }
            /* Restore sess->flip_got_va to the true flip GOT for telemetry/cleanup */
            sess->flip_got_va  = got_va;
            sess->orig_flip_va = orig_flip;
        }

        if (h.spawned != 0u || h.stage != 0u) {
            sess->loader_spawned = 1u;
        }

        if (h.stage != 1u || h.load_base == 0u) {
            const uint64_t one   = 1u;
            const int      alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
            (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
            if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u) {
                OptiDmemDietData dd_stat;
                int              have_stat  = 0;
                int              from_cache = 0;
                memset(&dd_stat, 0, sizeof(dd_stat));
                if (alive &&
                    opti_proc_mem_read(pid, sess->dmem_diet_data_va, &dd_stat, sizeof(dd_stat)) == 0) {
                    have_stat = 1;
                } else if (has_last_dd_stat) {
                    dd_stat    = last_dd_stat;
                    have_stat  = 1;
                    from_cache = 1;
                }
                if (have_stat) {
                    opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                                   "dmem_diet: abort stats get_calls=%u clamp_calls=%u alloc=%u main=%u rescue=%u fail=%u real=%lluM cap=%lluM ceil=%lluM%s",
                                   (unsigned)dd_stat.get_calls,
                                   (unsigned)dd_stat.clamp_calls,
                                   (unsigned)dd_stat.alloc_calls,
                                   (unsigned)dd_stat.main_calls,
                                   (unsigned)dd_stat.rescue_calls,
                                   (unsigned)dd_stat.rescue_fail_calls,
                                   (unsigned long long)(dd_stat.real_total >> 20),
                                   ((int64_t)dd_stat.capped_total > 0)
                                       ? (unsigned long long)(dd_stat.capped_total >> 20)
                                       : 0ull,
                                   (unsigned long long)(dd_stat.rescue_ceiling >> 20),
                                   from_cache ? " (last_live=1)" : "");
                }
            }
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            set_inject_status(sess, -14, "loader alloc failed (stage=%#llx spawned=%llu errno=%lld fb=%d alive=%d)",
                              (unsigned long long)h.stage,
                              (unsigned long long)h.spawned,
                              (long long)h.alloc_errno,
                              (int)h.fallback_errno,
                              alive);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -14;
        }
        sess->module_load_base = h.load_base;

        /* Finalize early-boot 32-bit VA window reservation guard, restore its GOT slots, and
         * refresh prism5_boot.bin so both disk-loaded & copyin modules receive vk_win_rsv_*! */
        if (sess->va_guard_hooked) {
            opti_injector_finish_va_guard(sess, pid,
                                          &boot_mut.vk_win_rsv_va,
                                          &boot_mut.vk_win_rsv_bytes);
            if (boot_mut.vk_win_rsv_va != 0u && boot_mut.vk_win_rsv_bytes != 0u) {
                boot_file_ok = (write_file_atomic(sess->boot_path, &boot_mut, sizeof(boot_mut)) == 0);
            }
        }

        /* Assemble & relocate module locally to exact target load_base (with zeroed 128 KiB tail) */
        reloc_img = (uint8_t *)calloc(1u, (size_t)total_alloc);
        memset(&rctx, 0, sizeof(rctx));
        memset(&rep, 0, sizeof(rep));
        rctx.pid = pid;
        if (!reloc_img) {
            const uint64_t one = 1u;
            (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
            if (must_free) { free((void *)(uintptr_t)mod_elf); }
            set_inject_status(sess, -15, "module image alloc failed (%llu B)",
                              (unsigned long long)total_alloc);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -15;
        }
        {
            const int reloc_rc = opti_elf_assemble_and_relocate(mod_elf, mod_len, &plan, h.load_base,
                                                                ps5_resolve_import_cb, &rctx,
                                                                reloc_img, (size_t)plan.total_size, &rep);
            if (reloc_rc != 0) {
                const uint64_t one = 1u;
                free(reloc_img);
                (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
                if (must_free) { free((void *)(uintptr_t)mod_elf); }
                if (rep.imports_failed > 0u) {
                    set_inject_status(sess, -15, "reloc failed: %u unresolved imports", rep.imports_failed);
                } else {
                    set_inject_status(sess, -15, "elf relocate failed (rc=%d)", reloc_rc);
                }
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
                return -15;
            }
        }
        {
            const int img_file_ok =
                (write_file_atomic(sess->img_path, reloc_img, (size_t)total_alloc) == 0);
            if (!img_file_ok || !boot_file_ok) {
                /* Disk write failed (e.g. full /data or permission error): blank h.img_path in
                 * remote handoff so the in-game loader hits image_loaded=4 immediately and falls
                 * back cleanly to direct in-memory kernel copyin without failing with rc=-15! */
                const uint8_t nul = 0u;
                opti_core_logf((uint8_t)OPTI_LOG_WARN, "inject",
                               "disk staging failed (%s, img_ok=%d boot_ok=%d); using in-memory kernel copyin fallback",
                               sess->img_path, img_file_ok, boot_file_ok);
                (void)opti_proc_mem_write(pid,
                                          slots[2].assigned_va + offsetof(OptiInjectHandoff, img_path),
                                          &nul, 1u);
            }
        }
        expected_cksum = opti_fnv1a64(reloc_img, (size_t)total_alloc);
        if (must_free) { free((void *)(uintptr_t)mod_elf); mod_elf = NULL; }

        /* Signal in-game thread to read image and verify FNV-1a checksum (keep reloc_img for
         * direct kernel copyin fallback if sandbox still blocks open() with image_loaded==4). */
        if (write_u64_verified_ps5(pid,
                                   slots[2].assigned_va + offsetof(OptiInjectHandoff, image_ready),
                                   1u) != 0) {
            const uint64_t one = 1u;
            free(reloc_img);
            (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
            set_inject_status(sess, -16, "failed writing image_ready to handoff (stage=%llu)",
                              (unsigned long long)h.stage);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -16;
        }
        read_errs = 0;
        for (tries = 0; tries < 300; ++tries) {
            inject_sleep_ms(100u);
            if (opti_proc_mem_read(pid, slots[2].assigned_va, &h, sizeof(h)) != 0) {
                read_errs++;
                if (read_errs >= 15 || opti_proc_query_state(pid) == OPTI_PROC_GONE) {
                    break;
                }
                continue;
            }
            read_errs = 0;
            if (h.image_loaded != 0u) {
                break;
            }
        }
        if (h.image_loaded == 4u) {
            /* Direct kernel_proc_copyin fallback when sandbox blocks open(img_path):
             * copy the relocated ELF image AND stage in-memory OptiModuleBootstrap +
             * shadow OptiSharedState in the 128 KiB RW tail so module_start(0, boot_va)
             * runs with zero filesystem access inside the sandbox! */
            const uint64_t remote_boot_va = h.load_base + plan.total_size;
            const uint64_t remote_shm_va  = remote_boot_va + OPTI_SANDBOX_BOOT_SLOT_BYTES;
            uint64_t       off            = 0u;
            int            copy_ok        = 1;
            const char    *fail_step      = "image";
            uint8_t        chk_head[64];
            uint8_t        chk_tail[64];
            uint32_t       init_cfg_gen   = 0u;
            uint32_t       init_tel_seq   = 0u;
            uint32_t       init_ad_seq    = 0u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "sandbox blocked %s (err=%lld); copying %llu B directly via kernel copyin -> %#llx",
                           h.img_path, (long long)h.alloc_errno,
                           (unsigned long long)plan.total_size, (unsigned long long)h.load_base);
            while (off < plan.total_size) {
                const uint64_t rem   = plan.total_size - off;
                const size_t   chunk = (rem > (UINT64_C(1) << 20)) ? (size_t)(UINT64_C(1) << 20) : (size_t)rem;
                if (opti_proc_mem_write(pid, h.load_base + off, reloc_img + off, chunk) != 0) {
                    copy_ok = 0;
                    break;
                }
                off += (uint64_t)chunk;
            }
            if (copy_ok && plan.total_size >= 64u) {
                if (opti_proc_mem_read(pid, h.load_base, chk_head, sizeof(chk_head)) != 0 ||
                    memcmp(chk_head, reloc_img, sizeof(chk_head)) != 0 ||
                    opti_proc_mem_read(pid, h.load_base + plan.total_size - 64u, chk_tail, sizeof(chk_tail)) != 0 ||
                    memcmp(chk_tail, reloc_img + plan.total_size - 64u, sizeof(chk_tail)) != 0) {
                    copy_ok   = 0;
                    fail_step = "verify";
                }
            }
            free(reloc_img);
            reloc_img = NULL;
            if (copy_ok) {
                OptiSharedState *init_shm = (OptiSharedState *)calloc(1u, sizeof(*init_shm));
                if (!init_shm) {
                    copy_ok   = 0;
                    fail_step = "shm_oom";
                } else {
                    opti_ipc_init(init_shm);
                    if (daemon_shm) {
                        if (opti_ipc_read_config(daemon_shm, &init_shm->config) == 0) {
                            init_shm->config_seq = 2u;
                            init_cfg_gen         = init_shm->config.generation;
                        }
                        if (opti_ipc_read_telemetry(daemon_shm, &init_shm->telemetry) == 0) {
                            init_shm->telemetry_seq = 2u;
                            init_tel_seq            = 2u;
                        }
                        if (opti_ipc_read_auto_diag(daemon_shm, &init_shm->auto_diag) == 0) {
                            init_shm->auto_diag_seq = 2u;
                            init_ad_seq             = 2u;
                        }
                    }
                    if (opti_proc_mem_write(pid, remote_shm_va, init_shm, sizeof(*init_shm)) != 0) {
                        copy_ok   = 0;
                        fail_step = "shm_copyin";
                    }
                    free(init_shm);
                }
            }
            if (copy_ok) {
                boot_mut.shared_state_va      = remote_shm_va;
                boot_mut.shared_state_path[0] = '\0';
                boot_mut.data_dir[0]          = '\0';
                if (opti_proc_mem_write(pid, remote_boot_va, &boot_mut, sizeof(boot_mut)) != 0) {
                    copy_ok   = 0;
                    fail_step = "boot_copyin";
                } else if (write_u64_verified_ps5(pid,
                                                  slots[2].assigned_va + offsetof(OptiInjectHandoff, boot_va),
                                                  remote_boot_va) != 0) {
                    copy_ok   = 0;
                    fail_step = "boot_va";
                }
            }
            if (!copy_ok) {
                const uint64_t one = 1u;
                sess->remote_boot_va = 0u;
                sess->remote_shm_va  = 0u;
                (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
                set_inject_status(sess, -16, "kernel copyin fallback failed (%s off=%#llx open err=%lld)",
                                  fail_step, (unsigned long long)off, (long long)h.alloc_errno);
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
                return -16;
            }
            sess->remote_boot_va      = remote_boot_va;
            sess->remote_shm_va       = remote_shm_va;
            sess->remote_log_cursor   = 0u;
            sess->remote_cfg_gen      = init_cfg_gen;
            sess->remote_last_tel_seq = init_tel_seq;
            sess->remote_last_ad_seq  = init_ad_seq;
            sess->remote_last_prb_seq = 0u;
            opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                           "sandbox copyin handoff ready (boot=%#llx shm=%#llx)",
                           (unsigned long long)remote_boot_va,
                           (unsigned long long)remote_shm_va);
        } else {
            free(reloc_img);
            reloc_img = NULL;
            if (h.image_loaded != 1u || h.image_checksum != expected_cksum) {
                const uint64_t one = 1u;
                (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
                if (h.image_loaded == 3u) {
                    set_inject_status(sess, -16,
                                      "sandbox blocked /data (loaded=3 err=%lld); check ShadowMount+",
                                      (long long)h.alloc_errno);
                } else {
                    set_inject_status(sess, -16,
                                      "image load failed (st=%llu ld=%llu rdy=%llu err=%lld re=%d)",
                                      (unsigned long long)h.stage,
                                      (unsigned long long)h.image_loaded,
                                      (unsigned long long)h.image_ready,
                                      (long long)h.alloc_errno,
                                      read_errs);
                }
                opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
                return -16;
            }
        }

        /* Retry kernel_mprotect RWX + readback verification */
        for (tries = 0; tries < 50 && !ok_exec; ++tries) {
            const int want = PROT_READ | PROT_WRITE | PROT_EXEC;
            const int mp   = kernel_mprotect((pid_t)pid, (intptr_t)h.load_base,
                                             (size_t)plan.total_size, want);
            const int now  = kernel_get_vmem_protection((pid_t)pid, (intptr_t)h.load_base,
                                                        (size_t)plan.total_size);
            if (mp == 0 && now >= 0 && (now & want) == want) {
                ok_exec = 1;
                break;
            }
            inject_sleep_ms(20u);
        }
        if (!ok_exec) {
            const uint64_t one = 1u;
            sess->remote_boot_va = 0u;
            sess->remote_shm_va  = 0u;
            (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
            set_inject_status(sess, -17, "kernel_mprotect RWX readback failed; aborted before start");
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -17;
        }

        /* Release in-game thread to run DT_INIT_ARRAY + module_start */
        if (write_u64_verified_ps5(pid,
                                   slots[2].assigned_va + offsetof(OptiInjectHandoff, exec_ready),
                                   1u) != 0) {
            const uint64_t one = 1u;
            sess->remote_boot_va = 0u;
            sess->remote_shm_va  = 0u;
            (void)opti_proc_mem_write(pid, slots[2].assigned_va + offsetof(OptiInjectHandoff, abort_flag), &one, 8u);
            set_inject_status(sess, -18, "failed writing exec_ready to handoff");
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -18;
        }
        read_errs = 0;
        for (tries = 0; tries < 600; ++tries) {
            inject_sleep_ms(100u);
            if (opti_proc_mem_read(pid, slots[2].assigned_va, &h, sizeof(h)) != 0) {
                read_errs++;
                if (read_errs >= 15 || opti_proc_query_state(pid) == OPTI_PROC_GONE) {
                    break;
                }
                continue;
            }
            read_errs = 0;
            if (h.called != 0u) {
                break;
            }
        }
        if (h.called != 1u || h.call_result != 0) {
            const int alive = (opti_proc_query_state(pid) != OPTI_PROC_GONE) ? 1 : 0;
            if (alive && sess->remote_shm_va != 0u && daemon_shm != NULL) {
                OptiSharedState *err_shm = (OptiSharedState *)calloc(1u, sizeof(*err_shm));
                if (err_shm) {
                    if (opti_proc_mem_read(pid, sess->remote_shm_va, err_shm, sizeof(*err_shm)) == 0 &&
                        opti_ipc_is_valid(err_shm)) {
                        opti_injector_merge_remote_shm(sess, daemon_shm, err_shm, 0, 0, 0);
                    }
                    free(err_shm);
                }
            }
            sess->remote_boot_va = 0u;
            sess->remote_shm_va  = 0u;
            set_inject_status(sess, -18,
                              "module_start failed (called=%llu rc=%lld alive=%d stage=%llu)",
                              (unsigned long long)h.called,
                              (long long)h.call_result,
                              alive,
                              (unsigned long long)h.stage);
            opti_core_logf((uint8_t)OPTI_LOG_ERROR, "inject", "%s", sess->last_detail);
            return -18;
        }

        sess->injected     = 1u;
        sess->alloc_method = (uint8_t)h.alloc_method;
        if (sess->dmem_diet_hooked && sess->dmem_diet_data_va != 0u) {
            OptiDmemDietData dd_stat;
            uint64_t         cur_get = 0u;
            uint32_t         slot_ok = 0u;
            memset(&dd_stat, 0, sizeof(dd_stat));
            if (sess->dmem_get_got_va != 0u &&
                opti_proc_mem_read(pid, sess->dmem_get_got_va, &cur_get, sizeof(cur_get)) == 0 &&
                cur_get == sess->dmem_get_stub_va) {
                slot_ok = 1u;
            }
            if (opti_proc_mem_read(pid, sess->dmem_diet_data_va, &dd_stat, sizeof(dd_stat)) == 0) {
                opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                               "dmem_diet: stats get_calls=%u clamp_calls=%u alloc=%u main=%u rescue=%u fail=%u real=%lluM cap=%lluM ceil=%lluM slot_ok=%u",
                               (unsigned)dd_stat.get_calls,
                               (unsigned)dd_stat.clamp_calls,
                               (unsigned)dd_stat.alloc_calls,
                               (unsigned)dd_stat.main_calls,
                               (unsigned)dd_stat.rescue_calls,
                               (unsigned)dd_stat.rescue_fail_calls,
                               (unsigned long long)(dd_stat.real_total >> 20),
                               ((int64_t)dd_stat.capped_total > 0)
                                   ? (unsigned long long)(dd_stat.capped_total >> 20)
                                   : 0ull,
                               (unsigned long long)(dd_stat.rescue_ceiling >> 20),
                               (unsigned)slot_ok);
            }
        }
        set_inject_status(sess, 0, "injected at %#llx (%u rel, %u imp)",
                          (unsigned long long)h.load_base,
                          rep.relatives_applied, rep.imports_resolved);
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "inject",
                       "injected Prism5 GPU module into pid %d: %s (alloc=%llu)",
                       (int)pid, sess->last_detail, (unsigned long long)h.alloc_method);
        return 0;
    }
#else
    (void)daemon_shm;
    if (must_free) {
        free((void *)(uintptr_t)mod_elf);
    }
    set_inject_status(sess, -3, "host simulation mode (external daemon)");
    return -3; /* Host daemon uses in-process simulation directly */
#endif
}

void opti_injector_merge_remote_shm(OptiInjectSession     *sess,
                                    OptiSharedState       *local_shm,
                                    const OptiSharedState *remote_snap,
                                    int                    tel_ok,
                                    int                    ad_ok,
                                    int                    prb_ok) {
    if (!sess || !local_shm || !remote_snap || !opti_ipc_is_valid(remote_snap)) {
        return;
    }

    /* 1. Bridge any newly pushed in-game module log lines into daemon ring */
    {
        const uint32_t r_widx = remote_snap->logs.write_idx;
        if (r_widx != sess->remote_log_cursor) {
            const uint32_t delta = r_widx - sess->remote_log_cursor;
            uint32_t       cur_i;
            if (delta > OPTI_LOG_RING_LINES) {
                sess->remote_log_cursor = r_widx - OPTI_LOG_RING_LINES;
            }
            for (cur_i = sess->remote_log_cursor; cur_i != r_widx; ++cur_i) {
                char line[OPTI_LOG_LINE_LEN];
                memcpy(line,
                       remote_snap->logs.lines[cur_i % OPTI_LOG_RING_LINES],
                       sizeof(line));
                line[sizeof(line) - 1u] = '\0';
                if (line[0] != '\0') {
                    opti_ipc_log_push(local_shm, line);
                }
            }
            sess->remote_log_cursor = r_widx;
        }
    }

    /* 2. Mirror live in-game heartbeat */
    if (remote_snap->game_heartbeat_ms != 0u) {
        __atomic_store_n(&local_shm->game_heartbeat_ms,
                         remote_snap->game_heartbeat_ms,
                         __ATOMIC_RELEASE);
    }

    /* 3. Merge module-owned runtime telemetry while preserving daemon-owned metadata */
    if (tel_ok && remote_snap->telemetry_seq != sess->remote_last_tel_seq) {
        OptiRuntimeTelemetry cur_local;
        OptiRuntimeTelemetry merged;
        memset(&cur_local, 0, sizeof(cur_local));
        (void)opti_ipc_read_telemetry(local_shm, &cur_local);
        merged                       = remote_snap->telemetry;
        merged.console_model         = cur_local.console_model;
        merged.fw_version            = cur_local.fw_version;
        memcpy(merged.fw_version_str, cur_local.fw_version_str, sizeof(merged.fw_version_str));
        merged.lifecycle_state       = cur_local.lifecycle_state;
        merged.rest_mode_state       = cur_local.rest_mode_state;
        merged.target_pid            = cur_local.target_pid;
        memcpy(merged.active_title_id, cur_local.active_title_id, sizeof(merged.active_title_id));
        memcpy(merged.active_game_name, cur_local.active_game_name, sizeof(merged.active_game_name));
        memcpy(merged.active_profile_id, cur_local.active_profile_id, sizeof(merged.active_profile_id));
        merged.patches_applied_count = cur_local.patches_applied_count;
        merged.patches_skipped_count = cur_local.patches_skipped_count;
        merged.uptime_sec            = cur_local.uptime_sec;
        if (opti_ipc_try_write_telemetry(local_shm, &merged, 256u) == 0)
            sess->remote_last_tel_seq = remote_snap->telemetry_seq;
    }

    /* 4. Merge ONLY module-owned auto_diag fields (never clobbering loader identity/dynsec/PRXs) */
    uint32_t odd_seq;
    if (ad_ok && remote_snap->auto_diag_seq != sess->remote_last_ad_seq &&
        opti_seqlock_try_write_begin(&local_shm->auto_diag_seq, 256u, &odd_seq) == 0) {
        const OptiAutoDiag *src     = &remote_snap->auto_diag;
        if (src->detected_engine[0] != '\0') {
            memcpy(local_shm->auto_diag.detected_engine, src->detected_engine,
                   sizeof(local_shm->auto_diag.detected_engine));
        }
        if (src->detected_upscaler[0] != '\0') {
            memcpy(local_shm->auto_diag.detected_upscaler, src->detected_upscaler,
                   sizeof(local_shm->auto_diag.detected_upscaler));
        }
        if (src->engine_signals[0] != '\0') {
            memcpy(local_shm->auto_diag.engine_signals, src->engine_signals,
                   sizeof(local_shm->auto_diag.engine_signals));
        }
        local_shm->auto_diag.adapter_trace_count = src->adapter_trace_count;
        memcpy(local_shm->auto_diag.adapter_trace, src->adapter_trace,
               sizeof(local_shm->auto_diag.adapter_trace));
        local_shm->auto_diag.missing_cand_count  = src->missing_cand_count;
        local_shm->auto_diag.dcb_submits_seen    = src->dcb_submits_seen;
        local_shm->auto_diag.dcb_dispatches_seen = src->dcb_dispatches_seen;
        local_shm->auto_diag.dcb_clusters_found  = src->dcb_clusters_found;
        memcpy(local_shm->auto_diag.matched_roles_summary, src->matched_roles_summary,
               sizeof(local_shm->auto_diag.matched_roles_summary));
        memcpy(local_shm->auto_diag.missing_roles_summary, src->missing_roles_summary,
               sizeof(local_shm->auto_diag.missing_roles_summary));
        memcpy(local_shm->auto_diag.top_missing_candidates, src->top_missing_candidates,
               sizeof(local_shm->auto_diag.top_missing_candidates));
        local_shm->auto_diag.dmem_total_mib         = src->dmem_total_mib;
        local_shm->auto_diag.dmem_free_mib          = src->dmem_free_mib;
        local_shm->auto_diag.dmem_largest_block_mib = src->dmem_largest_block_mib;
        local_shm->auto_diag.compile_heap_mib       = src->compile_heap_mib;
        local_shm->auto_diag.upscaler_mib           = src->upscaler_mib;
        local_shm->auto_diag.fg_mib                 = src->fg_mib;
        local_shm->auto_diag.diet_applied           = src->diet_applied;
        local_shm->auto_diag.scanout_bufs           = src->scanout_bufs;
        local_shm->auto_diag.of_fg_active           = src->of_fg_active;
        memcpy(local_shm->auto_diag.degradation_reason, src->degradation_reason,
               sizeof(local_shm->auto_diag.degradation_reason));
        opti_seqlock_write_end(&local_shm->auto_diag_seq, odd_seq);
        sess->remote_last_ad_seq = remote_snap->auto_diag_seq;
    }

    /* 5. Mirror DCB Auto-Probe results */
    if (prb_ok && remote_snap->probe_seq != sess->remote_last_prb_seq) {
        if (opti_ipc_try_write_probe(local_shm, &remote_snap->probe, 256u) == 0)
            sess->remote_last_prb_seq = remote_snap->probe_seq;
    }
}

int opti_injector_sync_remote_shm(OptiInjectSession *sess,
                                  OptiSharedState   *local_shm,
                                  OptiSharedState   *remote_scratch,
                                  uint32_t           lifecycle_state,
                                  uint32_t           rest_mode_state,
                                  uint64_t           now_ms) {
#ifdef __PROSPERO__
    int32_t  pid;
    uint64_t rshm;
    uint32_t tseq2  = 1u;
    uint32_t aseq2  = 1u;
    uint32_t pseq2  = 1u;
    int      tel_ok = 0;
    int      ad_ok  = 0;
    int      prb_ok = 0;

    if (!sess || !local_shm || !remote_scratch ||
        sess->target_pid <= 0 || sess->remote_shm_va == 0u) {
        return -1;
    }
    pid  = sess->target_pid;
    rshm = sess->remote_shm_va;

    if (opti_proc_mem_read(pid, rshm, remote_scratch, sizeof(*remote_scratch)) != 0 ||
        !opti_ipc_is_valid(remote_scratch)) {
        return -1;
    }

    /* Cross-process seqlock stability verification via 4-byte re-reads */
    if ((remote_scratch->telemetry_seq & 1u) == 0u &&
        opti_proc_mem_read(pid, rshm + offsetof(OptiSharedState, telemetry_seq),
                           &tseq2, sizeof(tseq2)) == 0 &&
        tseq2 == remote_scratch->telemetry_seq) {
        tel_ok = 1;
    }
    if ((remote_scratch->auto_diag_seq & 1u) == 0u &&
        opti_proc_mem_read(pid, rshm + offsetof(OptiSharedState, auto_diag_seq),
                           &aseq2, sizeof(aseq2)) == 0 &&
        aseq2 == remote_scratch->auto_diag_seq) {
        ad_ok = 1;
    }
    if ((remote_scratch->probe_seq & 1u) == 0u &&
        opti_proc_mem_read(pid, rshm + offsetof(OptiSharedState, probe_seq),
                           &pseq2, sizeof(pseq2)) == 0 &&
        pseq2 == remote_scratch->probe_seq) {
        prb_ok = 1;
    }

    opti_injector_merge_remote_shm(sess, local_shm, remote_scratch, tel_ok, ad_ok, prb_ok);

    /* Push updated OptiConfig to in-game module under seqlock protocol */
    {
        OptiConfig lcfg;
        memset(&lcfg, 0, sizeof(lcfg));
        if (opti_ipc_read_config(local_shm, &lcfg) == 0 &&
            (lcfg.generation != sess->remote_cfg_gen ||
             memcmp(&lcfg, &remote_scratch->config, sizeof(lcfg)) != 0)) {
            const uint32_t base_seq = (remote_scratch->config_seq + 1u) & ~1u;
            const uint32_t odd_seq  = base_seq + 1u;
            const uint32_t even_seq = base_seq + 2u;
            if (opti_proc_mem_write(pid, rshm + offsetof(OptiSharedState, config_seq),
                                    &odd_seq, sizeof(odd_seq)) == 0 &&
                opti_proc_mem_write(pid, rshm + offsetof(OptiSharedState, config),
                                    &lcfg, sizeof(lcfg)) == 0 &&
                opti_proc_mem_write(pid, rshm + offsetof(OptiSharedState, config_seq),
                                    &even_seq, sizeof(even_seq)) == 0) {
                sess->remote_cfg_gen = lcfg.generation;
            }
        }
    }

    /* Propagate PS5 Rest-Mode pause/resume state */
    if (remote_scratch->telemetry.rest_mode_state != rest_mode_state) {
        (void)opti_proc_mem_write(pid,
                                  rshm + offsetof(OptiSharedState, telemetry) +
                                      offsetof(OptiRuntimeTelemetry, rest_mode_state),
                                  &rest_mode_state,
                                  sizeof(rest_mode_state));
    }

    /* Signal clean detach via in-memory OptiModuleBootstrap.module_status */
    if (lifecycle_state == (uint32_t)OPTI_STATE_DETACHING && sess->remote_boot_va != 0u) {
        const uint32_t det = (uint32_t)OPTI_MOD_STATUS_DETACHING;
        (void)opti_proc_mem_write(pid,
                                  sess->remote_boot_va + offsetof(OptiModuleBootstrap, module_status),
                                  &det,
                                  sizeof(det));
    }

    /* Forward in-process commands (RESET_HISTORY / TRIGGER_PROBE) from Web UI */
    {
        const uint32_t mod_mask = (uint32_t)(OPTI_CMD_RESET_HISTORY | OPTI_CMD_TRIGGER_PROBE);
        const uint32_t fcmds    =
            __atomic_fetch_and(&local_shm->pending_cmds, ~mod_mask, __ATOMIC_ACQ_REL) & mod_mask;
        if (fcmds != 0u) {
            uint32_t cur_rcmds = 0u;
            (void)opti_proc_mem_read(pid, rshm + offsetof(OptiSharedState, pending_cmds),
                                     &cur_rcmds, sizeof(cur_rcmds));
            cur_rcmds |= fcmds;
            (void)opti_proc_mem_write(pid, rshm + offsetof(OptiSharedState, pending_cmds),
                                      &cur_rcmds, sizeof(cur_rcmds));
        }
    }

    (void)opti_proc_mem_write(pid,
                              rshm + offsetof(OptiSharedState, loader_heartbeat_ms),
                              &now_ms,
                              sizeof(now_ms));
    return 0;
#else
    (void)sess;
    (void)local_shm;
    (void)remote_scratch;
    (void)lifecycle_state;
    (void)rest_mode_state;
    (void)now_ms;
    return 0;
#endif
}

void opti_injector_detach(OptiInjectSession *sess,
                          int                target_already_exiting,
                          int                allow_disk_io) {
    if (!sess) {
        return;
    }
#ifdef __PROSPERO__
    if (!target_already_exiting && sess->target_pid > 0) {
        if (sess->va_guard_hooked) {
            opti_injector_unhook_va_guard_gots(sess, sess->target_pid);
            sess->va_guard_hooked = 0u;
        }
        if (sess->early_reg_hooked && sess->early_reg_got_va != 0u && sess->early_reg_orig_va != 0u) {
            uint64_t cur_reg = 0u;
            if (opti_proc_mem_read(sess->target_pid, sess->early_reg_got_va, &cur_reg, sizeof(cur_reg)) == 0 &&
                cur_reg == sess->early_reg_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->early_reg_got_va, sess->early_reg_orig_va);
            }
            sess->early_reg_hooked = 0u;
            sess->early_reg_gy06   = 0u;
        }
        if (sess->dmem_diet_hooked) {
            uint64_t cur_dm = 0u;
            if (sess->dmem_get_got_va != 0u && sess->dmem_get_orig_va != 0u &&
                opti_proc_mem_read(sess->target_pid, sess->dmem_get_got_va, &cur_dm, sizeof(cur_dm)) == 0 &&
                cur_dm == sess->dmem_get_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->dmem_get_got_va, sess->dmem_get_orig_va);
            }
            cur_dm = 0u;
            if (sess->dmem_avail_got_va != 0u && sess->dmem_avail_orig_va != 0u &&
                opti_proc_mem_read(sess->target_pid, sess->dmem_avail_got_va, &cur_dm, sizeof(cur_dm)) == 0 &&
                cur_dm == sess->dmem_avail_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->dmem_avail_got_va, sess->dmem_avail_orig_va);
            }
            cur_dm = 0u;
            if (sess->dmem_alloc_got_va != 0u && sess->dmem_alloc_orig_va != 0u &&
                opti_proc_mem_read(sess->target_pid, sess->dmem_alloc_got_va, &cur_dm, sizeof(cur_dm)) == 0 &&
                cur_dm == sess->dmem_alloc_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->dmem_alloc_got_va, sess->dmem_alloc_orig_va);
            }
            cur_dm = 0u;
            if (sess->dmem_alloc_main_got_va != 0u && sess->dmem_alloc_main_orig_va != 0u &&
                opti_proc_mem_read(sess->target_pid, sess->dmem_alloc_main_got_va, &cur_dm, sizeof(cur_dm)) == 0 &&
                cur_dm == sess->dmem_alloc_main_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->dmem_alloc_main_got_va, sess->dmem_alloc_main_orig_va);
            }
            sess->dmem_diet_hooked = 0u;
        }
        if (sess->force120_cfg_got_va != 0u && sess->orig_vo_configure_va != 0u) {
            uint64_t cur_cfg = 0u;
            if (opti_proc_mem_read(sess->target_pid, sess->force120_cfg_got_va, &cur_cfg, sizeof(cur_cfg)) == 0 &&
                cur_cfg == sess->force120_cfg_stub_va) {
                (void)set_got_ps5(sess->target_pid, sess->force120_cfg_got_va, sess->orig_vo_configure_va);
            }
            sess->force120_cfg_got_va = 0u;
        }
        if (sess->force120_hooked && sess->orig_vo_open_va != 0u) {
            uint32_t k;
            for (k = 0u; k < sess->force120_got_count && k < OPTI_FORCE120_MAX_SLOTS; ++k) {
                if (sess->force120_got_vas[k] != 0u) {
                    (void)set_got_ps5(sess->target_pid, sess->force120_got_vas[k], sess->orig_vo_open_va);
                }
            }
            sess->force120_hooked    = 0u;
            sess->force120_got_count = 0u;
        }
        if (sess->got_hooked && sess->flip_got_va != 0u && sess->orig_flip_va != 0u) {
            (void)set_got_ps5(sess->target_pid, sess->flip_got_va, sess->orig_flip_va);
            sess->got_hooked = 0u;
        }
        if (sess->injected && sess->remote_boot_va != 0u) {
            const uint32_t det = (uint32_t)OPTI_MOD_STATUS_DETACHING;
            (void)opti_proc_mem_write(sess->target_pid,
                                      sess->remote_boot_va + offsetof(OptiModuleBootstrap, module_status),
                                      &det, sizeof(det));
        }
        if (sess->injected && sess->handoff_va != 0u) {
            const uint64_t one = 1u;
            (void)opti_proc_mem_write(sess->target_pid,
                                      sess->handoff_va + offsetof(OptiInjectHandoff, abort_flag),
                                      &one, sizeof(one));
            /* In-process module observes OPTI_STATE_DETACHING via shared IPC & tears down cleanly */
            inject_sleep_ms(200u);
        }
    }
    {
        uint32_t mi;
        for (mi = 0u; mi < sess->sandbox_mount_count && mi < OPTI_MAX_SANDBOX_MOUNTS; ++mi) {
            if (sess->sandbox_mount_paths[mi][0] != '\0') {
                (void)syscall(SYS_unmount, sess->sandbox_mount_paths[mi], MNT_FORCE);
                sess->sandbox_mount_paths[mi][0] = '\0';
            }
        }
        sess->sandbox_mount_count = 0u;
    }
#else
    (void)target_already_exiting;
#endif
    if (allow_disk_io && sess->img_path[0] != '\0') {
        (void)remove(sess->img_path);
    }
    /* OptiInjectSession is 100% per-attach POD: clear every field (incl. tier2_got[],
     * target_pid, got_hooked, flip_got_va, img_path, boot_path) so nothing leaks across games. */
    memset(sess, 0, sizeof(*sess));
}

void opti_injector_populate_auto_diag(const OptiInjectSession *sess,
                                      int32_t                  pid,
                                      const OptiPs5EbootInfo  *eboot,
                                      OptiAutoDiag            *diag) {
    uint32_t i;
    uint32_t found_cnt = 0u;
    int      have_primary_flip = 0;
    int      have_submit_dcb   = 0;

    if (!diag) {
        return;
    }
    diag->hook_count = OPTI_AUTO_DIAG_MAX_HOOKS;
    for (i = 0u; i < OPTI_AUTO_DIAG_MAX_HOOKS; ++i) {
        OptiDynsecHookEntry *e   = &diag->dynsec_hooks[i];
        uint64_t             gva = 0u;
        memset(e, 0, sizeof(*e));
        snprintf(e->name, sizeof(e->name), "%.27s", g_opti_dynsec_nid_specs[i].name);
        snprintf(e->nid, sizeof(e->nid), "%.15s", g_opti_dynsec_nid_specs[i].nid);
        e->status = (uint32_t)OPTI_HOOK_MISSING;
        if (eboot && eboot->dynsec_got[i] != 0u) {
            gva = eboot->dynsec_got[i];
        } else if (sess && pid > 0 && sess->target_pid == pid && sess->tier2_got[i] != 0u) {
            gva = sess->tier2_got[i];
        }
        if (gva != 0u) {
            e->got_va = gva;
            e->status = (uint32_t)OPTI_HOOK_FOUND_LAZY;
            found_cnt++;
#ifdef __PROSPERO__
            if (pid > 0) {
                uint64_t cur = 0u;
                if (opti_proc_mem_read(pid, e->got_va, &cur, sizeof(cur)) == 0 && cur != 0u) {
                    e->target_va = cur;
                    if (eboot && is_external_got_va(cur, eboot)) {
                        e->status = (uint32_t)OPTI_HOOK_FOUND_BOUND;
                    } else if (!eboot) {
                        e->status = (uint32_t)OPTI_HOOK_FOUND_BOUND;
                    } else {
                        e->status = (uint32_t)OPTI_HOOK_FOUND_LAZY;
                    }
                }
            }
#else
            (void)sess;
            (void)pid;
#endif
        }
    }

    if (eboot && eboot->loaded_gfx_prxs[0] != '\0') {
        snprintf(diag->loaded_gfx_prxs, sizeof(diag->loaded_gfx_prxs),
                 "%.255s", eboot->loaded_gfx_prxs);
    }
#ifdef __PROSPERO__
    /* Live kernel_dynlib_handle probe catches graphics PRXs that loaded after initial eboot_discover */
    if (pid > 0 && diag->loaded_gfx_prxs[0] == '\0') {
        static const char *const k_probe_prxs[] = {
            "libSceAgc.sprx",       "libSceAgcDriver.sprx",  "libSceVideoOut.sprx",
            "libSceGnmDriver.sprx", "libScePssr.sprx",       "libScePsml_mfsr2.sprx",
            "libSceAgcCore.sprx",   "libSceVideoOut_base.sprx"
        };
        size_t pi;
        size_t pos = 0u;
        for (pi = 0u; pi < sizeof(k_probe_prxs) / sizeof(k_probe_prxs[0]); ++pi) {
            uint32_t h = 0u;
            if (kernel_dynlib_handle((pid_t)pid, k_probe_prxs[pi], &h) == 0 && h != 0u) {
                const size_t nlen = strlen(k_probe_prxs[pi]);
                const size_t need = (pos > 0u ? 1u : 0u) + nlen;
                if (pos + need < sizeof(diag->loaded_gfx_prxs)) {
                    if (pos > 0u) {
                        diag->loaded_gfx_prxs[pos++] = ',';
                    }
                    memcpy(diag->loaded_gfx_prxs + pos, k_probe_prxs[pi], nlen);
                    pos += nlen;
                    diag->loaded_gfx_prxs[pos] = '\0';
                }
            }
        }
    }
#endif

    if (eboot || sess) {
        have_primary_flip = (diag->dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_AGC_ACB_FLIP].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP2].got_va != 0u);
        have_submit_dcb   = (diag->dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_DCB].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_ACB].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB].got_va != 0u ||
                             diag->dynsec_hooks[OPTI_DYNHOOK_GNM_SUBMIT_CB].got_va != 0u);
        /* Always surface unmatched graphics NIDs when flip or DCB-submit is missing (or up to 48) */
        if (eboot) {
            diag->unmatched_count = (eboot->unmatched_count <= OPTI_AUTO_DIAG_MAX_UNMATCHED)
                                        ? eboot->unmatched_count
                                        : OPTI_AUTO_DIAG_MAX_UNMATCHED;
            if (diag->unmatched_count > 0u) {
                memcpy(diag->unmatched_gfx_nids, eboot->unmatched_gfx_nids,
                       (size_t)diag->unmatched_count * sizeof(OptiUnmatchedNidEntry));
            }
        }
        opti_core_logf((uint8_t)OPTI_LOG_INFO, "autodetect",
                       "dynsec: %u/%u hooks found (reg=%#llx flip_dcb=%#llx flip_vo=%#llx submit_dcb=%#llx pssr=%#llx/%#llx, unmatched_gfx=%u)",
                       (unsigned)found_cnt, (unsigned)OPTI_AUTO_DIAG_MAX_HOOKS,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_REG_BUFS2].got_va,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_AGC_DCB_FLIP].got_va,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_VO_SUBMIT_FLIP].got_va,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_AGC_SUBMIT_DCB].got_va,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_PSSR_SIZE].got_va,
                       (unsigned long long)diag->dynsec_hooks[OPTI_DYNHOOK_PSSR_WRITE].got_va,
                       (unsigned)diag->unmatched_count);
        if (!have_primary_flip || !have_submit_dcb) {
            opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                           "missing primary hooks (flip=%d submit_dcb=%d, gfx_prxs=[%s], unmatched_gfx=%u — inspect prism5-report.json auto_diag)",
                           have_primary_flip, have_submit_dcb,
                           diag->loaded_gfx_prxs[0] ? diag->loaded_gfx_prxs : "none",
                           (unsigned)diag->unmatched_count);
        }
    }
}
