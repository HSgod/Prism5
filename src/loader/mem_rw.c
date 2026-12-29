/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Swordpdf (ps5-mvfg proc_write.h)
 * Copyright (C) 2026 windystrife (ps5-vicefx cave_layout.h)
 * Copyright (C) 2026 Lilpez (LPZ-Framegen ehcave.h)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Clean-room GPL-3.0-or-later XOM-safe cross-process memory R/W and
 * collision-safe code-cave allocator (zero external AGPL code copied):
 *  - Splits every cross-process copyin AND copyout on 4 KiB page boundaries
 *    (prevents PS5 SDK kernel_proc_copyin/copyout cross-page overrun bugs!)
 *  - 3-tier PS5 FW 13.60 write strategy: tries 4 KiB-paged kernel_proc_copyin
 *    first (zero unlocked vm_map walks on RWX caves and RW GOT/data), falls
 *    back to 4 KiB-paged mdbg_copyin (XOM/RO COW), and only touches
 *    kernel_mprotect when a page is genuinely non-writable (retrying restore
 *    up to 3x) with dual-source readback verification across up to 8 retries.
 *  - Verifies/elevates code caves per 16 KiB page individually.
 *  - Zero hardcoded game offsets: discovers main module .eh_frame / .text tail
 *    dynamically via kernel dynlib_obj_t and scans padding bytes with a 32-byte
 *    safety margin around any foreign mod code.
 */

#ifdef __PROSPERO__
#undef _POSIX_C_SOURCE
#endif

#include "loader_internal.h"
#include "loader/hfw12_data.h"
#include "loader/gy04_policy.h"

#include <stdlib.h>
#include <string.h>

/* Exact HFW Base/01.030.000 scope flag consumed by the data-start correction. */
int g_opti_hfw12_want = 0;

#ifdef __PROSPERO__
#include <sys/mman.h>
#include <time.h>
#include <ps5/kernel.h>
#include <ps5/mdbg.h>
#endif

#define OPTI_PS5_PAGE_SIZE    UINT64_C(0x4000) /* 16 KiB PS5 VM page */
#define OPTI_COPYIN_PAGE_MASK UINT64_C(0x0FFF) /* 4 KiB copyin/copyout split boundary */
#define OPTI_EH_TAIL_KEEP     UINT64_C(0x40)
#define OPTI_EH_MIN_SIZE      UINT64_C(0x4000) /* Accept stripped eboots with >= 16 KiB .eh_frame */
#define OPTI_EH_CAVE_SPAN     UINT64_C(0x2000) /* 8 KiB reserved cave */

#define OPTI_VM_PROT_READ     1
#define OPTI_VM_PROT_WRITE    2
#define OPTI_VM_PROT_EXEC     4

#ifdef __PROSPERO__
_Static_assert(PROT_READ == OPTI_VM_PROT_READ &&
               PROT_WRITE == OPTI_VM_PROT_WRITE &&
               PROT_EXEC == OPTI_VM_PROT_EXEC,
               "PS5 PROT_* bits must match portable OPTI_VM_PROT_* masks");
#endif

/*
 * Splits [addr, addr + len) so no single copyin crosses a 4 KiB boundary.
 * Works identically on PS5 kernel_proc_copyin / mdbg_copyin and host tests.
 */
int opti_mem_copyin_paged(OptiRawCopyinFn fn,
                          void           *ctx,
                          uint64_t        addr,
                          const void     *src,
                          size_t          len) {
    const uint8_t *p = (const uint8_t *)src;
    if (!fn || (!src && len > 0u)) {
        return -1;
    }
    while (len > 0u) {
        size_t chunk = (size_t)(0x1000u - (addr & OPTI_COPYIN_PAGE_MASK));
        if (chunk > len) {
            chunk = len;
        }
        if (fn(ctx, addr, p, chunk) != 0) {
            return -1;
        }
        p    += chunk;
        addr += (uint64_t)chunk;
        len  -= chunk;
    }
    return 0;
}

/*
 * Splits [addr, addr + len) so no single copyout crosses a 4 KiB boundary.
 * Prevents PS5 SDK kernel_proc_copyout cross-page buffer overflow bug
 * (crt/kernel_procio.c plen > len clamp) on unaligned multi-page reads.
 */
int opti_mem_copyout_paged(OptiRawCopyoutFn fn,
                           void            *ctx,
                           uint64_t         addr,
                           void            *dst,
                           size_t           len) {
    uint8_t *p = (uint8_t *)dst;
    if (!fn || (!dst && len > 0u)) {
        return -1;
    }
    while (len > 0u) {
        size_t chunk = (size_t)(0x1000u - (addr & OPTI_COPYIN_PAGE_MASK));
        if (chunk > len) {
            chunk = len;
        }
        if (fn(ctx, addr, p, chunk) != 0) {
            return -1;
        }
        p    += chunk;
        addr += (uint64_t)chunk;
        len  -= chunk;
    }
    return 0;
}

/* Dual-source 4 KiB-paged readback verification: accepts an exact match from
 * EITHER kernel_copyout OR mdbg_copyout so one stale/XOM-quirky reader cannot
 * falsely reject a landed write. */
static int mem_verify_eq_tiered(const OptiMemWriteOps *ops,
                                void                  *ctx,
                                uint64_t               addr,
                                const void            *src,
                                uint8_t               *verify,
                                size_t                 len) {
    if (ops->kernel_copyout &&
        opti_mem_copyout_paged(ops->kernel_copyout, ctx, addr, verify, len) == 0 &&
        memcmp(verify, src, len) == 0) {
        return 0;
    }
    if (ops->mdbg_copyout &&
        opti_mem_copyout_paged(ops->mdbg_copyout, ctx, addr, verify, len) == 0 &&
        memcmp(verify, src, len) == 0) {
        return 0;
    }
    return -1;
}

/*
 * 3-tier PS5 FW 13.60-hardened cross-process write state machine (pure C11, host-testable):
 *   Tier 1: Direct 4 KiB-paged kernel_copyin + dual-source verify (ZERO lockless vm_map walks
 *           on already-RWX .eh_frame caves and RW GOT/data pages!)
 *   Tier 2: 4 KiB-paged mdbg_copyin + dual-source verify (XOM/RO copy-on-write)
 *   Tier 3: Query page protection; NEVER call mprotect if already writable; only when RO
 *           (prot > 0 && !(prot & PROT_WRITE)), elevate RW, write paged, retry restore up to 3x,
 *           and verify readback.
 */
int opti_mem_write_tiered(const OptiMemWriteOps *ops,
                          void                  *ctx,
                          uint64_t               addr,
                          const void            *src,
                          size_t                 len,
                          uint32_t               max_attempts) {
    uint8_t  verify_stack[256];
    uint8_t *verify;
    uint32_t attempt;
    int      ok = -1;

    if (!ops || !src || len == 0u || addr == 0u) {
        return -1;
    }
    if (max_attempts == 0u) {
        max_attempts = 1u;
    }
    verify = (len <= sizeof(verify_stack)) ? verify_stack : (uint8_t *)malloc(len);
    if (!verify) {
        return -1;
    }

    for (attempt = 0u; attempt < max_attempts && ok != 0; ++attempt) {
        if (attempt > 0u) {
            if (ops->is_alive && !ops->is_alive(ctx)) {
                break;
            }
            if (ops->sleep_retry) {
                ops->sleep_retry(ctx);
            }
        }

        /* Tier 1: Direct 4 KiB-paged kernel copyin (zero vm_map walks on RWX/RW pages) */
        if (ops->kernel_copyin &&
            opti_mem_copyin_paged(ops->kernel_copyin, ctx, addr, src, len) == 0 &&
            mem_verify_eq_tiered(ops, ctx, addr, src, verify, len) == 0) {
            ok = 0;
            break;
        }

        /* Tier 2: 4 KiB-paged XOM/RO debugger copyin */
        if (ops->mdbg_copyin &&
            opti_mem_copyin_paged(ops->mdbg_copyin, ctx, addr, src, len) == 0 &&
            mem_verify_eq_tiered(ops, ctx, addr, src, verify, len) == 0) {
            ok = 0;
            break;
        }

        /* Tier 3: Elevate-only-if-RO fallback */
        if (ops->kernel_copyin && ops->get_prot && ops->set_prot &&
            (uint64_t)len <= UINT64_MAX - (OPTI_PS5_PAGE_SIZE - 1u) &&
            addr <= UINT64_MAX - (uint64_t)len - (OPTI_PS5_PAGE_SIZE - 1u)) {
            const uint64_t page = addr & ~(OPTI_PS5_PAGE_SIZE - 1u);
            const uint64_t end  = (addr + (uint64_t)len + OPTI_PS5_PAGE_SIZE - 1u) &
                                  ~(OPTI_PS5_PAGE_SIZE - 1u);
            const size_t   span = (size_t)(end - page);
            const int      prot = ops->get_prot(ctx, page, span);

            if (prot >= 0 && (prot & OPTI_VM_PROT_WRITE) != 0) {
                /* Already writable: skip mprotect completely and retry direct paged copyin */
                if (opti_mem_copyin_paged(ops->kernel_copyin, ctx, addr, src, len) == 0 &&
                    mem_verify_eq_tiered(ops, ctx, addr, src, verify, len) == 0) {
                    ok = 0;
                    break;
                }
            } else if (prot > 0 && (prot & OPTI_VM_PROT_WRITE) == 0) {
                if (ops->set_prot(ctx, page, span,
                                  prot | OPTI_VM_PROT_READ | OPTI_VM_PROT_WRITE) == 0) {
                    const int wrc = opti_mem_copyin_paged(ops->kernel_copyin, ctx, addr, src, len);
                    int       rrc = -1;
                    uint32_t  rt;
                    for (rt = 0u; rt < 3u; ++rt) {
                        rrc = ops->set_prot(ctx, page, span, prot);
                        if (rrc == 0) {
                            break;
                        }
                        if (ops->sleep_retry) {
                            ops->sleep_retry(ctx);
                        }
                    }
                    if (wrc == 0 && rrc == 0 &&
                        mem_verify_eq_tiered(ops, ctx, addr, src, verify, len) == 0) {
                        ok = 0;
                        break;
                    }
                }
            }
        }
    }

    if (verify != verify_stack) {
        free(verify);
    }
    return ok;
}

#ifdef __PROSPERO__
static void ps5_sleep_10ms(void) {
    struct timespec ts;
    ts.tv_sec  = 0;
    ts.tv_nsec = 10000000L;
    (void)nanosleep(&ts, NULL);
}

static void ps5_sleep_15ms(void *ctx) {
    struct timespec ts;
    (void)ctx;
    ts.tv_sec  = 0;
    ts.tv_nsec = 15000000L;
    (void)nanosleep(&ts, NULL);
}

static int ps5_kernel_copyin_cb(void *ctx, uint64_t addr, const void *buf, size_t len) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return kernel_proc_copyin(pid, buf, (intptr_t)addr, len) == 0 ? 0 : -1;
}

static int ps5_mdbg_copyin_cb(void *ctx, uint64_t addr, const void *buf, size_t len) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return mdbg_copyin(pid, buf, (intptr_t)addr, len) == 0 ? 0 : -1;
}

static int ps5_kernel_copyout_cb(void *ctx, uint64_t addr, void *dst, size_t len) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return kernel_proc_copyout(pid, (intptr_t)addr, dst, len) == 0 ? 0 : -1;
}

static int ps5_mdbg_copyout_cb(void *ctx, uint64_t addr, void *dst, size_t len) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return mdbg_copyout(pid, (intptr_t)addr, dst, len) == 0 ? 0 : -1;
}

static int ps5_get_prot_cb(void *ctx, uint64_t page, size_t span) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return kernel_get_vmem_protection(pid, (intptr_t)page, span);
}

static int ps5_set_prot_cb(void *ctx, uint64_t page, size_t span, int prot) {
    const pid_t pid = (pid_t)(*(const int32_t *)ctx);
    return kernel_mprotect(pid, (intptr_t)page, span, prot) == 0 ? 0 : -1;
}

static int ps5_proc_alive_cb(void *ctx) {
    const int32_t pid = *(const int32_t *)ctx;
    return opti_proc_query_state(pid) != OPTI_PROC_GONE ? 1 : 0;
}
#endif

int opti_proc_mem_read(int32_t pid, uint64_t addr, void *dst, size_t len) {
    if (!dst || len == 0u || addr == 0u) {
        return -1;
    }
#ifdef __PROSPERO__
    if (pid <= 0) {
        return -1;
    }
    {
        int attempt;
        for (attempt = 0; attempt < 2; ++attempt) {
            if (attempt > 0) {
                ps5_sleep_10ms();
            }
            if (opti_mem_copyout_paged(ps5_mdbg_copyout_cb, &pid, addr, dst, len) == 0) {
                return 0;
            }
            if (opti_mem_copyout_paged(ps5_kernel_copyout_cb, &pid, addr, dst, len) == 0) {
                return 0;
            }
        }
        return -1;
    }
#else
    (void)pid;
    memcpy(dst, (const void *)(uintptr_t)addr, len);
    return 0;
#endif
}

static int opti_proc_mem_write_attempts(int32_t pid, uint64_t addr,
                                        const void *src, size_t len,
                                        uint32_t attempts) {
    if (!src || len == 0u || addr == 0u) {
        return -1;
    }
#ifdef __PROSPERO__
    if (pid <= 0) {
        return -1;
    }
    {
        static const OptiMemWriteOps k_ps5_ops = {
            ps5_kernel_copyin_cb,
            ps5_mdbg_copyin_cb,
            ps5_kernel_copyout_cb,
            ps5_mdbg_copyout_cb,
            ps5_get_prot_cb,
            ps5_set_prot_cb,
            ps5_proc_alive_cb,
            ps5_sleep_15ms
        };
        return opti_mem_write_tiered(&k_ps5_ops, &pid, addr, src, len, attempts);
    }
#else
    (void)pid;
    (void)attempts;
    memcpy((void *)(uintptr_t)addr, src, len);
    return 0;
#endif
}

int opti_proc_mem_write(int32_t pid, uint64_t addr, const void *src, size_t len) {
    return opti_proc_mem_write_attempts(pid, addr, src, len, 8u);
}

/* GY04's boot-sensitive reads do not sleep/retry internally. */
int opti_loader_mem_read_once_cb(void *ctx, uint64_t addr, void *dst, size_t len) {
    const OptiProcMemCtx *m = (const OptiProcMemCtx *)ctx;
    if (!m || !dst || !addr || !len) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        int32_t pid = m->pid;
        if (pid <= 0) {
            return -1;
        }
        if (opti_mem_copyout_paged(ps5_mdbg_copyout_cb, &pid, addr, dst, len) == 0 ||
            opti_mem_copyout_paged(ps5_kernel_copyout_cb, &pid, addr, dst, len) == 0) {
            return 0;
        }
        return -1;
    }
#else
    return opti_proc_mem_read(m->pid, addr, dst, len);
#endif
}

/* GY02: do not turn a failed early write into a delayed code mutation. */
int opti_loader_mem_write_once_cb(void *ctx, uint64_t addr, const void *src, size_t len) {
    const OptiProcMemCtx *m = (const OptiProcMemCtx *)ctx;
    if (!m) {
        return -1;
    }
    return opti_proc_mem_write_attempts(m->pid, addr, src, len, 1u);
}

int opti_loader_mem_read_cb(void *ctx, uint64_t addr, void *dst, size_t len) {
    const OptiProcMemCtx *m = (const OptiProcMemCtx *)ctx;
    if (!m) {
        return -1;
    }
    return opti_proc_mem_read(m->pid, addr, dst, len);
}

int opti_loader_mem_write_cb(void *ctx, uint64_t addr, const void *src, size_t len) {
    const OptiProcMemCtx *m = (const OptiProcMemCtx *)ctx;
    if (!m) {
        return -1;
    }
    return opti_proc_mem_write(m->pid, addr, src, len);
}

int opti_proc_patch_verified(int32_t        pid,
                             uint64_t       addr,
                             const uint8_t *expected,
                             const uint8_t *replacement,
                             size_t         len) {
    uint8_t cur[OPTI_PROFILE_MAX_PATCH_BYTES];
    if (!expected || !replacement || len == 0u || len > sizeof(cur)) {
        return -1;
    }
    if (opti_proc_mem_read(pid, addr, cur, len) != 0) {
        return -1;
    }
    if (memcmp(cur, replacement, len) == 0) {
        return 1; /* Already patched (idempotent) */
    }
    if (memcmp(cur, expected, len) != 0) {
        return -2; /* Byte mismatch -> refuse cleanly */
    }
    return opti_proc_mem_write(pid, addr, replacement, len) == 0 ? 0 : -1;
}

/* =========================================================================
 * Collision-Safe Code-Cave Allocator (pure C11, zero hardcoded game offsets)
 * ========================================================================= */
uint8_t opti_cave_detect_pad_byte(const uint8_t *area, size_t area_len) {
    uint32_t hist[256];
    uint32_t best = 0u;
    size_t   i;

    if (!area || area_len == 0u) {
        return 0u;
    }
    memset(hist, 0, sizeof(hist));
    for (i = 0u; i < area_len; ++i) {
        hist[area[i]]++;
    }
    for (i = 1u; i < 256u; ++i) {
        if (hist[i] > hist[best]) {
            best = (uint32_t)i;
        }
    }
    return (uint8_t)best;
}

static void mark_taken(uint8_t *taken, size_t area_len, uint64_t area_va, uint64_t va, uint64_t len) {
    uint64_t lo;
    uint64_t hi;
    uint64_t x;
    if (len == 0u) {
        return;
    }
    lo = (va > area_va + OPTI_CAVE_MARGIN_BYTES) ? (va - OPTI_CAVE_MARGIN_BYTES) : area_va;
    hi = va + len + OPTI_CAVE_MARGIN_BYTES;
    if (hi > area_va + (uint64_t)area_len) {
        hi = area_va + (uint64_t)area_len;
    }
    if (lo < area_va) {
        lo = area_va;
    }
    for (x = lo; x < hi; ++x) {
        taken[x - area_va] = 1u;
    }
}

int opti_cave_place_slots(uint64_t             area_va,
                          const uint8_t       *area_bytes,
                          size_t               area_len,
                          const OptiCaveRange *reserved,
                          size_t               reserved_count,
                          OptiCaveSlot        *slots,
                          size_t               slot_count) {
    uint8_t *taken;
    uint8_t  pad;
    size_t   i;
    size_t   k;

    if (!area_bytes || area_len == 0u || (!slots && slot_count > 0u)) {
        return -1;
    }
    taken = (uint8_t *)calloc(area_len, 1u);
    if (!taken) {
        return -1;
    }

    pad = opti_cave_detect_pad_byte(area_bytes, area_len);

    /* Mark every non-pad run (merging small gaps < 16 bytes) with 32-byte margin */
    for (i = 0u; i < area_len;) {
        if (area_bytes[i] == pad) {
            i++;
            continue;
        }
        {
            size_t j     = i + 1u;
            size_t zeros = 0u;
            size_t m;
            for (m = i; m < area_len && zeros < 16u; ++m) {
                if (area_bytes[m] != pad) {
                    zeros = 0u;
                    j     = m + 1u;
                } else {
                    zeros++;
                }
            }
            mark_taken(taken, area_len, area_va, area_va + (uint64_t)i, (uint64_t)(j - i));
            i = j;
        }
    }

    /* Mark caller-supplied reserved ranges (e.g., other mods or active patches) */
    for (i = 0u; i < reserved_count; ++i) {
        if (reserved[i].len > 0u &&
            reserved[i].va < area_va + (uint64_t)area_len &&
            reserved[i].va + (uint64_t)reserved[i].len > area_va) {
            mark_taken(taken, area_len, area_va, reserved[i].va, (uint64_t)reserved[i].len);
        }
    }

    /* Place each requested slot: preferred VA first, else first free 64B-aligned stretch */
    for (k = 0u; k < slot_count; ++k) {
        int pass;
        slots[k].assigned_va = 0u;
        if (slots[k].len == 0u || slots[k].len > area_len) {
            free(taken);
            return (int)k;
        }
        for (pass = 0; pass < 2 && slots[k].assigned_va == 0u; ++pass) {
            uint64_t first;
            uint64_t last;
            uint64_t step;
            uint64_t va;

            if (pass == 0) {
                if (slots[k].preferred_va == 0u) {
                    continue;
                }
                first = slots[k].preferred_va;
                last  = slots[k].preferred_va + 1u;
                step  = 1u;
            } else {
                first = (area_va + OPTI_CAVE_ALIGN_BYTES - 1u) & ~(uint64_t)(OPTI_CAVE_ALIGN_BYTES - 1u);
                last  = area_va + (uint64_t)area_len;
                step  = OPTI_CAVE_ALIGN_BYTES;
            }

            for (va = first;
                 slots[k].assigned_va == 0u && va < last && va + (uint64_t)slots[k].len <= area_va + (uint64_t)area_len;
                 va += step) {
                int      ok = (va >= area_va) ? 1 : 0;
                uint64_t x;
                size_t   q;

                for (x = va; ok && x < va + (uint64_t)slots[k].len; ++x) {
                    if (taken[x - area_va] != 0u) {
                        ok = 0;
                    }
                }
                for (q = 0u; ok && q < k; ++q) {
                    if (!(va + (uint64_t)slots[k].len <= slots[q].assigned_va ||
                          slots[q].assigned_va + (uint64_t)slots[q].len <= va)) {
                        ok = 0;
                    }
                }
                if (ok) {
                    slots[k].assigned_va = va;
                }
            }
        }
        if (slots[k].assigned_va == 0u) {
            free(taken);
            return (int)k;
        }
    }

    free(taken);
    return -1; /* Success: every slot placed cleanly without collision */
}

/* Pure-C11, host-testable PS5 kernel address & ELF dynamic/pltrela helpers */
#define OPTI_PS5_KERNEL_MIN_VA   UINT64_C(0xFFFF800000000000)
#define OPTI_PS5_DT_PLTGOT       INT64_C(3)
#define OPTI_PS5_DT_SCE_PLTGOT   INT64_C(0x61000027)
#define OPTI_PS5_DYNSEC_DYN_MAX  UINT64_C(0x10000) /* 64 KiB cap on dynsec.dynamic */
#define OPTI_PS5_DYNSEC_RELA_MAX UINT64_C(0x40000) /* 256 KiB cap on dynsec.pltrela */

int opti_ps5_is_kernel_addr(uint64_t addr) {
    return (addr >= OPTI_PS5_KERNEL_MIN_VA) ? 1 : 0;
}

uint64_t opti_ps5_normalize_eboot_addr(uint64_t val, uint64_t mapbase, uint64_t span) {
    if (val == 0u || mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return 0u;
    }
    if (val >= mapbase && val < mapbase + span) {
        return val;
    }
    if (val < span) {
        return mapbase + val;
    }
    return 0u;
}

uint64_t opti_ps5_relocate_elf_vaddr(uint64_t val,
                                     uint64_t mapbase,
                                     uint64_t vaddrbase,
                                     uint64_t span) {
    if (val == 0u || mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return 0u;
    }
    /* Standard FreeBSD/Orbis ELF relocation: runtime_va = mapbase + (elf_vaddr - vaddrbase) */
    if (val >= vaddrbase && (val - vaddrbase) < span) {
        return mapbase + (val - vaddrbase);
    }
    /* Fallback if value was already relocated to runtime VA */
    if (val >= mapbase && (val - mapbase) < span) {
        return val;
    }
    return 0u;
}

#define OPTI_PS5_PT_SCE_RELRO UINT32_C(0x61000010)
#define OPTI_PS5_PT_GNU_RELRO UINT32_C(0x6474e552)

uint64_t opti_ps5_find_pt_load1_vaddr(const uint8_t *hdr_bytes,
                                      size_t         hdr_len,
                                      uint64_t       mapbase,
                                      uint64_t       vaddrbase,
                                      uint64_t       span) {
    uint64_t e_phoff     = 0u;
    uint16_t e_phentsize = 0u;
    uint16_t e_phnum     = 0u;
    uint64_t load0_vaddr = 0u;
    int      have_load0  = 0;
    uint64_t best_va     = 0u;
    uint16_t i;

    if (!hdr_bytes || hdr_len < 64u || mapbase == 0u || span == 0u ||
        hdr_bytes[0] != 0x7Fu || hdr_bytes[1] != 'E' ||
        hdr_bytes[2] != 'L' || hdr_bytes[3] != 'F' ||
        hdr_bytes[4] != 2u || hdr_bytes[5] != 1u) {
        return 0u;
    }
    memcpy(&e_phoff, hdr_bytes + 32u, sizeof(e_phoff));
    memcpy(&e_phentsize, hdr_bytes + 54u, sizeof(e_phentsize));
    memcpy(&e_phnum, hdr_bytes + 56u, sizeof(e_phnum));
    if (e_phentsize != 56u || e_phnum == 0u || e_phoff > (uint64_t)hdr_len) {
        return 0u;
    }
    if (e_phnum > 64u) {
        e_phnum = 64u;
    }
    for (i = 0u; i < e_phnum; ++i) {
        const uint64_t off = e_phoff + (uint64_t)i * 56u;
        uint32_t       p_type = 0u;
        if (off + 56u > (uint64_t)hdr_len) {
            break;
        }
        memcpy(&p_type, hdr_bytes + off + 0u, sizeof(p_type));
        if (p_type == 1u) {
            memcpy(&load0_vaddr, hdr_bytes + off + 16u, sizeof(load0_vaddr));
            have_load0 = 1;
            break;
        }
    }
    for (i = 0u; i < e_phnum; ++i) {
        const uint64_t off = e_phoff + (uint64_t)i * 56u;
        uint32_t       p_type  = 0u;
        uint32_t       p_flags = 0u;
        uint64_t       p_vaddr = 0u;
        if (off + 56u > (uint64_t)hdr_len) {
            break;
        }
        memcpy(&p_type, hdr_bytes + off + 0u, sizeof(p_type));
        memcpy(&p_flags, hdr_bytes + off + 4u, sizeof(p_flags));
        memcpy(&p_vaddr, hdr_bytes + off + 16u, sizeof(p_vaddr));
        /* Minimum valid relocated VA across PT_SCE_RELRO (separate segment on retail PS5
         * Orbis/Prospero eboots!), PT_GNU_RELRO, and writable PT_LOAD (PF_W == 2) gives the
         * exact RELRO-invariant PT_LOAD[1] base on Sony, GNU, and non-RELRO ELFs alike! */
        if (p_type == OPTI_PS5_PT_SCE_RELRO ||
            p_type == OPTI_PS5_PT_GNU_RELRO ||
            (p_type == 1u && (p_flags & 2u) != 0u)) {
            const uint64_t eff_vb = have_load0 ? load0_vaddr : vaddrbase;
            const uint64_t va     = opti_ps5_relocate_elf_vaddr(p_vaddr, mapbase, eff_vb, span);
            if (va > mapbase && (best_va == 0u || va < best_va)) {
                best_va = va;
            }
        }
    }
    return best_va;
}

uint64_t opti_ps5_find_relro_end_vaddr(const uint8_t *hdr_bytes,
                                       size_t         hdr_len,
                                       uint64_t       mapbase,
                                       uint64_t       vaddrbase,
                                       uint64_t       span) {
    uint64_t e_phoff     = 0u;
    uint16_t e_phentsize = 0u;
    uint16_t e_phnum     = 0u;
    uint64_t load0_vaddr = 0u;
    int      have_load0  = 0;
    uint16_t i;

    if (!hdr_bytes || hdr_len < 64u || mapbase == 0u || span == 0u ||
        mapbase > UINT64_MAX - span ||
        hdr_bytes[0] != 0x7Fu || hdr_bytes[1] != 'E' ||
        hdr_bytes[2] != 'L' || hdr_bytes[3] != 'F' ||
        hdr_bytes[4] != 2u || hdr_bytes[5] != 1u) {
        return 0u;
    }
    memcpy(&e_phoff, hdr_bytes + 32u, sizeof(e_phoff));
    memcpy(&e_phentsize, hdr_bytes + 54u, sizeof(e_phentsize));
    memcpy(&e_phnum, hdr_bytes + 56u, sizeof(e_phnum));
    if (e_phentsize != 56u || e_phnum == 0u || e_phoff > (uint64_t)hdr_len) {
        return 0u;
    }
    if (e_phnum > 64u) {
        e_phnum = 64u;
    }
    for (i = 0u; i < e_phnum; ++i) {
        const uint64_t off = e_phoff + (uint64_t)i * 56u;
        uint32_t       p_type = 0u;
        if (off + 56u > (uint64_t)hdr_len) {
            break;
        }
        memcpy(&p_type, hdr_bytes + off + 0u, sizeof(p_type));
        if (p_type == 1u) {
            memcpy(&load0_vaddr, hdr_bytes + off + 16u, sizeof(load0_vaddr));
            have_load0 = 1;
            break;
        }
    }
    for (i = 0u; i < e_phnum; ++i) {
        const uint64_t off = e_phoff + (uint64_t)i * 56u;
        uint32_t       p_type  = 0u;
        uint64_t       p_vaddr = 0u;
        if (off + 56u > (uint64_t)hdr_len) {
            break;
        }
        memcpy(&p_type, hdr_bytes + off + 0u, sizeof(p_type));
        memcpy(&p_vaddr, hdr_bytes + off + 16u, sizeof(p_vaddr));
        /* Match BOTH Sony PS5 PT_SCE_RELRO (0x61000010) and standard PT_GNU_RELRO (0x6474e552):
         * aligned end marks the exact .got/.got.plt boundary BOTH pre- and post-RELRO! */
        if (p_type == OPTI_PS5_PT_SCE_RELRO || p_type == OPTI_PS5_PT_GNU_RELRO) {
            uint64_t p_memsz = 0u;
            memcpy(&p_memsz, hdr_bytes + off + 40u, sizeof(p_memsz));
            if (p_memsz > 0u && p_memsz <= span) {
                const uint64_t eff_vb   = have_load0 ? load0_vaddr : vaddrbase;
                const uint64_t relro_va = opti_ps5_relocate_elf_vaddr(
                    p_vaddr, mapbase, eff_vb, span);
                const uint64_t img_end = mapbase + span;
                if (relro_va > mapbase && relro_va < img_end &&
                    p_memsz <= img_end - relro_va) {
                    const uint64_t raw_end = relro_va + p_memsz;
                    uint64_t       aligned =
                        (raw_end <= UINT64_MAX - (OPTI_PS5_PAGE_SIZE - 1u))
                            ? ((raw_end + OPTI_PS5_PAGE_SIZE - 1u) & ~(OPTI_PS5_PAGE_SIZE - 1u))
                            : raw_end;
                    if (aligned > img_end) {
                        aligned = img_end;
                    }
                    if (aligned > relro_va) {
                        return aligned;
                    }
                }
            }
        }
    }
    return 0u;
}

uint64_t opti_ps5_relocate_pltgot_vaddr(uint64_t val,
                                        uint64_t mapbase,
                                        uint64_t vaddrbase,
                                        uint64_t text_size,
                                        uint64_t data_base,
                                        uint64_t data_size,
                                        uint64_t span) {
    uint64_t img_end;
    uint64_t non_exec_lo = 0u;
    uint64_t std_va;

    if (val == 0u || mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return 0u;
    }
    img_end = mapbase + span;

    /* Lower bound of non-executable PT_LOAD[1] data:
     * When PT_LOAD[1] (data_base) is known, ALWAYS use data_base rather than
     * min(mapbase + text_size, data_base) so a small/unreliable dynlib_obj.textsize
     * on FW 13.60 can never let a PT_LOAD[1]-relative offset (e.g. 0x51e018) pass
     * Step 1 as an executable .text address and get rejected by VM-prot validation! */
    if (data_base > mapbase && data_base < img_end) {
        non_exec_lo = data_base;
    } else if (text_size > 0u && text_size < span) {
        non_exec_lo = mapbase + text_size;
    }

    /* 1. Try standard ELF relocation FIRST (handles PIE ASLR, ET_EXEC, & RELRO without double-shift!) */
    std_va = opti_ps5_relocate_elf_vaddr(val, mapbase, vaddrbase, span);
    if (std_va != 0u && (non_exec_lo == 0u || std_va >= non_exec_lo)) {
        return std_va;
    }

    /* 2a. RELRO prefix strictly below post-RELRO data_base (up to 4 MiB below data_base, e.g.
     *     Ghost of Yōtei pid 159 where data_size=0x5114000 > val=0x1E79640 and RELRO GOT lives at
     *     mapbase+val = 0x2279640 < data_base=0x246C000, or UE5 PPSA34579 at 0xBD80B30 < 0xBD8C000).
     *     Promoted AHEAD OF Step 2b (data_base + val) ONLY when std_va lands inside the 4 MiB RELRO
     *     prefix above mapbase + text_size AND val > (data_base - mapbase) / 2 so small
     *     PT_LOAD[1]-relative offsets (e.g. 0x1000, 0x12000, 0x51E018) still take Step 2b! */
    if (std_va != 0u && data_base > mapbase && data_base < img_end && std_va < data_base) {
        const uint64_t relro_lo =
            (data_base - mapbase > UINT64_C(0x400000)) ? (data_base - UINT64_C(0x400000)) : mapbase;
        if (std_va >= relro_lo && std_va > mapbase && std_va < img_end &&
            (text_size == 0u || text_size >= span || std_va >= mapbase + text_size) &&
            val > (data_base - mapbase) / 2u) {
            return std_va;
        }
    }

    /* 2b. PS5 ET_SCE_DYNEXEC (e.g. FW 13.60): dynsec.pltrela / DT_PLTGOT offsets relative to PT_LOAD[1] */
    if (data_base > mapbase && data_base < img_end && data_size > 0u &&
        val < data_size && data_base <= UINT64_MAX - val) {
        const uint64_t data_va = data_base + val;
        if (data_va < img_end) {
            return data_va;
        }
    }

    /* 3. RELRO GOT slot strictly below post-RELRO data_base (within 4 MiB RELRO prefix below
     *    rw_base when Step 2b did not match). Still rejects deep-.text VAs (< data_base - 4 MiB),
     *    and PS5 callers enforce hardware ps5_is_valid_pltgot_page() (PROT_READ && !PROT_EXEC). */
    if (std_va != 0u && data_base > mapbase && data_base < img_end && std_va < data_base) {
        const uint64_t relro_lo =
            (data_base - mapbase > UINT64_C(0x400000)) ? (data_base - UINT64_C(0x400000)) : mapbase;
        if (std_va >= relro_lo && std_va > mapbase && std_va < img_end) {
            return std_va;
        }
    }

    /* 4. Direct PIE / ET_SCE_DYNEXEC offset fallback (direct_va = mapbase + val) when a
     *    non-zero vaddrbase (e.g. FW 13.60 shifted dynlib_obj.vaddrbase=0xa4dc000 on PPSA34579)
     *    shifted a 0-based r_offset (0xb9803f8 -> 0xbd803f8) down into .text!
     *    Checked AFTER Steps 1-3 so valid ET_EXEC / already-relocated VAs are NEVER double-shifted. */
    if (vaddrbase != 0u && val < span && mapbase <= UINT64_MAX - val) {
        const uint64_t direct_va = mapbase + val;
        if (direct_va > mapbase && direct_va < img_end) {
            if (non_exec_lo == 0u || direct_va >= non_exec_lo) {
                return direct_va;
            }
            if (data_base > mapbase && data_base < img_end && direct_va < data_base) {
                const uint64_t relro_lo =
                    (data_base - mapbase > UINT64_C(0x400000))
                        ? (data_base - UINT64_C(0x400000))
                        : mapbase;
                if (direct_va >= relro_lo) {
                    return direct_va;
                }
            }
        }
    }

    return 0u;
}

/* Direct image-base-relative fallback candidate (mapbase + r_offset) for
 * dynsec tables whose r_offset is 0-based while dynlib_obj.vaddrbase carries
 * the executable load address. Only consulted after the primary relocation
 * fails hardware page validation; executable/non-data ranges stay rejected. */
static uint64_t ps5_pltgot_direct_fallback(uint64_t val,
                                           uint64_t mapbase,
                                           uint64_t text_size,
                                           uint64_t data_base,
                                           uint64_t span) {
    uint64_t img_end;
    uint64_t non_exec_lo = 0u;
    uint64_t direct_va;

    if (val == 0u || mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span ||
        val >= span || mapbase > UINT64_MAX - val) {
        return 0u;
    }
    img_end = mapbase + span;
    direct_va = mapbase + val;
    if (direct_va <= mapbase || direct_va >= img_end) {
        return 0u;
    }
    if (data_base > mapbase && data_base < img_end) {
        non_exec_lo = data_base;
    } else if (text_size > 0u && text_size < span) {
        non_exec_lo = mapbase + text_size;
    }
    if (non_exec_lo != 0u && direct_va < non_exec_lo) {
        /* Same bounded RELRO prefix as Step 4 of the primary relocator. */
        if (!(data_base > mapbase && data_base < img_end)) {
            return 0u;
        }
        {
            const uint64_t relro_lo =
                (data_base - mapbase > UINT64_C(0x400000))
                    ? (data_base - UINT64_C(0x400000))
                    : mapbase;
            if (direct_va < relro_lo) {
                return 0u;
            }
        }
    }
    return direct_va;
}

static uint64_t ps5_relocate_pltgot_validated(uint64_t val,
                                              uint64_t mapbase,
                                              uint64_t vaddrbase,
                                              uint64_t text_size,
                                              uint64_t data_base,
                                              uint64_t data_size,
                                              uint64_t span,
                                              int    (*is_valid)(void *ctx, uint64_t got_va),
                                              void    *valid_ctx,
                                              int      allow_direct_got_fallback,
                                              int     *valid_out) {
    const uint64_t primary = opti_ps5_relocate_pltgot_vaddr(
        val, mapbase, vaddrbase, text_size, data_base, data_size, span);
    int            pv = 1;
    uint64_t       alt;

    if (valid_out) {
        *valid_out = 1;
    }
    if (!is_valid) {
        return primary;
    }
    if (primary != 0u) {
        pv = is_valid(valid_ctx, primary);
        if (pv > 0) {
            return primary;
        }
        if (pv < 0) {
            /* Transient protection-query failure is not evidence for a
             * different relocation convention. Never fall back on it. */
            if (valid_out) {
                *valid_out = 0;
            }
            return primary;
        }
    }
    /* Only a confirmed-invalid primary and an explicitly scoped title/layout
     * may retry the image-base-relative candidate. */
    if (allow_direct_got_fallback) {
        alt = ps5_pltgot_direct_fallback(val, mapbase, text_size, data_base, span);
        if (alt != 0u && alt != primary && is_valid(valid_ctx, alt) > 0) {
            return alt;
        }
    }
    if (valid_out) {
        *valid_out = 0;
    }
    return primary;
}

uint64_t opti_ps5_parse_dynamic_pltgot_ex(const uint8_t *dyn_bytes,
                                          size_t         dyn_len,
                                          uint64_t       mapbase,
                                          uint64_t       vaddrbase,
                                          uint64_t       text_size,
                                          uint64_t       data_base,
                                          uint64_t       data_size,
                                          uint64_t       span) {
    size_t off;
    if (!dyn_bytes || dyn_len < 16u || mapbase == 0u || span == 0u) {
        return 0u;
    }
    for (off = 0u; off + 16u <= dyn_len; off += 16u) {
        int64_t  d_tag = 0;
        uint64_t d_val = 0u;
        memcpy(&d_tag, dyn_bytes + off, sizeof(d_tag));
        memcpy(&d_val, dyn_bytes + off + 8u, sizeof(d_val));
        if (d_tag == 0) {
            break;
        }
        if (d_tag == OPTI_PS5_DT_PLTGOT || d_tag == OPTI_PS5_DT_SCE_PLTGOT) {
            const uint64_t va = opti_ps5_relocate_pltgot_vaddr(
                d_val, mapbase, vaddrbase, text_size, data_base, data_size, span);
            if (va != 0u) {
                return va;
            }
        }
    }
    return 0u;
}

uint64_t opti_ps5_parse_dynamic_pltgot(const uint8_t *dyn_bytes,
                                       size_t         dyn_len,
                                       uint64_t       mapbase,
                                       uint64_t       vaddrbase,
                                       uint64_t       span) {
    return opti_ps5_parse_dynamic_pltgot_ex(dyn_bytes, dyn_len, mapbase, vaddrbase, 0u, 0u, 0u, span);
}

void opti_ps5_scan_pltrela_bounds_ex(const uint8_t *rela_bytes,
                                     size_t         rela_len,
                                     uint64_t       mapbase,
                                     uint64_t       vaddrbase,
                                     uint64_t       text_size,
                                     uint64_t       data_base,
                                     uint64_t       data_size,
                                     uint64_t       span,
                                     uint64_t      *min_va_inout,
                                     uint64_t      *max_end_inout) {
    size_t   off;
    uint64_t img_end;
    if (!rela_bytes || rela_len < 24u || !min_va_inout || !max_end_inout ||
        mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return;
    }
    img_end = mapbase + span;
    for (off = 0u; off + 24u <= rela_len; off += 24u) {
        uint64_t r_offset = 0u;
        uint64_t va;
        memcpy(&r_offset, rela_bytes + off, sizeof(r_offset));
        va = opti_ps5_relocate_pltgot_vaddr(
            r_offset, mapbase, vaddrbase, text_size, data_base, data_size, span);
        if (va == 0u || (va & 7u) != 0u || va + 8u > img_end) {
            continue;
        }
        if (*min_va_inout == 0u || va < *min_va_inout) {
            *min_va_inout = va;
        }
        if (va + 8u > *max_end_inout) {
            *max_end_inout = va + 8u;
        }
    }
}

void opti_ps5_scan_pltrela_bounds(const uint8_t *rela_bytes,
                                  size_t         rela_len,
                                  uint64_t       mapbase,
                                  uint64_t       vaddrbase,
                                  uint64_t       span,
                                  uint64_t      *min_va_inout,
                                  uint64_t      *max_end_inout) {
    opti_ps5_scan_pltrela_bounds_ex(rela_bytes, rela_len, mapbase, vaddrbase,
                                    0u, 0u, 0u, span, min_va_inout, max_end_inout);
}

/* Canonical 16 Sony PS5 SDK NIDs (cryptographically SHA-1 verified) for universal zero-INI hooking */
const OptiDynsecNidSpec g_opti_dynsec_nid_specs[OPTI_AUTO_DIAG_MAX_HOOKS] = {
    { "RegisterBuffers2",   "rKBUtgRrtbk" }, /* OPTI_DYNHOOK_REG_BUFS2            */
    { "AgcDcbSetFlip",      "YUeqkyT7mEQ" }, /* OPTI_DYNHOOK_AGC_DCB_FLIP         */
    { "AgcAcbSetFlip",      "ebixW91gpPw" }, /* OPTI_DYNHOOK_AGC_ACB_FLIP         */
    { "VoSubmitFlip",       "U46NwOiJpys" }, /* OPTI_DYNHOOK_VO_SUBMIT_FLIP       */
    { "VoSubmitFlip2",      "OyhLgYOdHDE" }, /* OPTI_DYNHOOK_VO_SUBMIT_FLIP2      */
    { "AgcSubmitFlip",      "+JL9Z68DSLc" }, /* OPTI_DYNHOOK_AGC_SUBMIT_FLIP      */
    { "GnmSubmitFlip",      "xbxNatawohc" }, /* OPTI_DYNHOOK_GNM_SUBMIT_FLIP      */
    { "AgcSubmitDcb",       "UglJIZjGssM" }, /* OPTI_DYNHOOK_AGC_SUBMIT_DCB       */
    { "AgcSubmitAcb",       "gSRnr79F8tQ" }, /* OPTI_DYNHOOK_AGC_SUBMIT_ACB       */
    { "GnmSubmitCb",        "zwY0YV91TTI" }, /* OPTI_DYNHOOK_GNM_SUBMIT_CB        */
    { "VideoOutOpen",       "Up36PTk687E" }, /* OPTI_DYNHOOK_VO_OPEN              */
    { "SetFlipRate",        "CBiu4mCE1DA" }, /* OPTI_DYNHOOK_SET_FLIP_RATE        */
    { "PssrSize",           "ZLL31lzzxr4" }, /* OPTI_DYNHOOK_PSSR_SIZE            */
    { "PssrWrite",          "lrJwpLjKXRc" }, /* OPTI_DYNHOOK_PSSR_WRITE           */
    { "AgcSubmitMultiDcbs", "6UzEidRZwkg" }, /* OPTI_DYNHOOK_AGC_SUBMIT_MULTI_DCB */
    { "AgcSubmitMultiAcbs", "HF3YllT3mXU" }  /* OPTI_DYNHOOK_AGC_SUBMIT_MULTI_ACB */
};

static int dynsec_decode_sce_b64_id(const char *s, size_t len) {
    static const char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
    int    val = 0;
    size_t i;
    if (!s || len == 0u || len > 4u) {
        return -1;
    }
    for (i = 0u; i < len; ++i) {
        const char *hit = strchr(k_b64, s[i]);
        if (!hit) {
            return -1;
        }
        val = (val << 6) | (int)(hit - k_b64);
        if (val > 65535) {
            return -1;
        }
    }
    return val;
}

static int dynsec_is_gfx_lib_name(const char *name) {
    if (!name || !name[0]) {
        return 0;
    }
    return (strncmp(name, "libSceAgc", 9u) == 0 ||
            strncmp(name, "libSceVideoOut", 14u) == 0 ||
            strncmp(name, "libSceGnm", 9u) == 0 ||
            strncmp(name, "libScePssr", 10u) == 0 ||
            strncmp(name, "libScePsml", 10u) == 0)
               ? 1
               : 0;
}

typedef struct DynsecGfxIdMap {
    uint16_t id;
    char     lib[24];
} DynsecGfxIdMap;

static void dynsec_collect_gfx_ids(const uint8_t  *dyn_bytes,
                                   size_t          dyn_len,
                                   const char     *str_bytes,
                                   size_t          str_len,
                                   DynsecGfxIdMap *lib_map,
                                   uint32_t       *lib_cnt,
                                   DynsecGfxIdMap *mod_map,
                                   uint32_t       *mod_cnt,
                                   uint32_t        cap) {
    size_t off;
    *lib_cnt = 0u;
    *mod_cnt = 0u;
    if (!dyn_bytes || dyn_len < 16u || !str_bytes || str_len == 0u) {
        return;
    }
    for (off = 0u; off + 16u <= dyn_len; off += 16u) {
        uint64_t tag = 0u;
        uint64_t val = 0u;
        memcpy(&tag, dyn_bytes + off, sizeof(tag));
        memcpy(&val, dyn_bytes + off + 8u, sizeof(val));
        if (tag == 0u) {
            break;
        }
        if (tag == UINT64_C(0x61000019) || tag == UINT64_C(0x61000049) || /* DT_SCE_IMPORT_LIB(2) */
            tag == UINT64_C(0x6100000F) || tag == UINT64_C(0x61000045)) { /* DT_SCE_NEEDED_MOD(2) */
            const uint32_t soff = (uint32_t)(val & 0xFFFFFFFFu);
            const uint16_t id   = (uint16_t)((val >> 48) & 0xFFFFu);
            if ((size_t)soff < str_len) {
                char        nbuf[32];
                size_t      k   = 0u;
                const char *src = str_bytes + soff;
                const size_t lim = str_len - (size_t)soff;
                while (k + 1u < sizeof(nbuf) && k < lim && src[k] != '\0') {
                    nbuf[k] = src[k];
                    k++;
                }
                nbuf[k] = '\0';
                if (dynsec_is_gfx_lib_name(nbuf)) {
                    const int is_lib = (tag == UINT64_C(0x61000019) || tag == UINT64_C(0x61000049));
                    DynsecGfxIdMap *dst = is_lib ? lib_map : mod_map;
                    uint32_t       *cnt = is_lib ? lib_cnt : mod_cnt;
                    if (*cnt < cap) {
                        dst[*cnt].id = id;
                        memset(dst[*cnt].lib, 0, sizeof(dst[*cnt].lib));
                        strncpy(dst[*cnt].lib, nbuf, sizeof(dst[*cnt].lib) - 1u);
                        (*cnt)++;
                    }
                }
            }
        }
    }
}

static const char *dynsec_lookup_gfx_id(const DynsecGfxIdMap *map, uint32_t cnt, int id) {
    uint32_t i;
    if (id < 0) {
        return NULL;
    }
    for (i = 0u; i < cnt; ++i) {
        if ((int)map[i].id == id) {
            return map[i].lib;
        }
    }
    return NULL;
}

static void dynsec_scan_one_rela_table(const uint8_t         *rela_bytes,
                                       size_t                 rela_len,
                                       const uint8_t         *sym_bytes,
                                       size_t                 sym_len,
                                       const char            *str_bytes,
                                       size_t                 str_len,
                                       const DynsecGfxIdMap  *lib_map,
                                       uint32_t               lib_cnt,
                                       const DynsecGfxIdMap  *mod_map,
                                       uint32_t               mod_cnt,
                                       uint64_t               mapbase,
                                       uint64_t               vaddrbase,
                                       uint64_t               text_size,
                                       uint64_t               data_base,
                                       uint64_t               data_size,
                                       uint64_t               span,
                                       int    (*is_valid)(void *ctx, uint64_t got_va),
                                       void                  *valid_ctx,
                                       int                    allow_direct_got_fallback,
                                       uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                       OptiUnmatchedNidEntry *unmatched_out,
                                       uint32_t               unmatched_cap,
                                       uint32_t              *unmatched_count_inout) {
    size_t         off;
    const uint64_t img_end = mapbase + span;

    if (!rela_bytes || rela_len < 24u) {
        return;
    }
    for (off = 0u; off + 24u <= rela_len; off += 24u) {
        uint64_t    r_offset = 0u;
        uint64_t    r_info   = 0u;
        uint32_t    r_type;
        uint32_t    sym_idx;
        size_t      sym_off;
        uint32_t    st_name = 0u;
        const char *sym_str;
        size_t      max_slen;
        size_t      nid_len = 0u;
        uint64_t    va;
        uint32_t    hi;
        int         matched = 0;
        int         want_unm = 0;
        const char *lib_nm = NULL;
        char        lit_lib[24];

        memcpy(&r_offset, rela_bytes + off, sizeof(r_offset));
        memcpy(&r_info, rela_bytes + off + 8u, sizeof(r_info));
        r_type = (uint32_t)(r_info & 0xFFFFFFFFu);
        /* Accept JMP_SLOT (7), GLOB_DAT (6), and 64-bit direct data reloc (1) */
        if (r_type != 7u && r_type != 6u && r_type != 1u) {
            continue;
        }
        sym_idx = (uint32_t)(r_info >> 32);
        if (sym_idx == 0u || (size_t)sym_idx > sym_len / 24u) {
            continue;
        }
        sym_off = (size_t)sym_idx * 24u;
        if (sym_off + 24u > sym_len) {
            continue;
        }
        memcpy(&st_name, sym_bytes + sym_off, sizeof(st_name));
        if ((size_t)st_name >= str_len) {
            continue;
        }
        sym_str  = str_bytes + st_name;
        max_slen = str_len - (size_t)st_name;
        while (nid_len < max_slen && nid_len < 15u &&
               sym_str[nid_len] != '\0' && sym_str[nid_len] != '#') {
            nid_len++;
        }
        if (nid_len == 0u) {
            continue;
        }

        for (hi = 0u; hi < OPTI_AUTO_DIAG_MAX_HOOKS; ++hi) {
            const char *want = g_opti_dynsec_nid_specs[hi].nid;
            if (nid_len == 11u && memcmp(sym_str, want, 11u) == 0) {
                matched = 1;
                break;
            }
        }
        memset(lit_lib, 0, sizeof(lit_lib));
        if (!matched && unmatched_out && unmatched_count_inout &&
            *unmatched_count_inout < unmatched_cap && nid_len == 11u &&
            nid_len < max_slen && sym_str[nid_len] == '#') {
            const char *p1     = sym_str + nid_len + 1u;
            size_t      rem1   = max_slen - nid_len - 1u;
            size_t      len1   = 0u;
            while (len1 < rem1 && p1[len1] != '\0' && p1[len1] != '#') {
                len1++;
            }
            /* Support BOTH Sony base64 <NID>#<libid>#<modid> AND literal <NID>#libSceAgc#... */
            if (len1 >= 9u) {
                const size_t cpy = (len1 < sizeof(lit_lib) - 1u) ? len1 : (sizeof(lit_lib) - 1u);
                memcpy(lit_lib, p1, cpy);
                lit_lib[cpy] = '\0';
                if (dynsec_is_gfx_lib_name(lit_lib)) {
                    lib_nm = lit_lib;
                }
            }
            if (!lib_nm && len1 > 0u && len1 <= 4u) {
                const int lid = dynsec_decode_sce_b64_id(p1, len1);
                lib_nm        = dynsec_lookup_gfx_id(lib_map, lib_cnt, lid);
                if (!lib_nm && len1 < rem1 && p1[len1] == '#') {
                    const char *p2   = p1 + len1 + 1u;
                    size_t      rem2 = rem1 - len1 - 1u;
                    size_t      len2 = 0u;
                    while (len2 < rem2 && p2[len2] != '\0' && p2[len2] != '#') {
                        len2++;
                    }
                    if (len2 > 0u && len2 <= 4u) {
                        const int mid = dynsec_decode_sce_b64_id(p2, len2);
                        lib_nm        = dynsec_lookup_gfx_id(mod_map, mod_cnt, mid);
                    }
                }
            }
            if (lib_nm) {
                want_unm = 1;
            }
        }
        if (!matched && !want_unm) {
            continue;
        }

        va = ps5_relocate_pltgot_validated(r_offset, mapbase, vaddrbase,
                                           text_size, data_base, data_size, span,
                                           is_valid, valid_ctx,
                                           allow_direct_got_fallback, NULL);
        if (va == 0u || (va & 7u) != 0u || va + 8u > img_end) {
            continue;
        }
        if (matched) {
            if (got_out[hi] == 0u) {
                got_out[hi] = va;
            }
            continue;
        }
        if (want_unm && lib_nm) {
            uint32_t dup = 0u;
            uint32_t ui;
            for (ui = 0u; ui < *unmatched_count_inout; ++ui) {
                if (memcmp(unmatched_out[ui].nid, sym_str, 11u) == 0 &&
                    unmatched_out[ui].got_va == va) {
                    dup = 1u;
                    break;
                }
            }
            if (!dup) {
                OptiUnmatchedNidEntry *e = &unmatched_out[*unmatched_count_inout];
                memset(e, 0, sizeof(*e));
                strncpy(e->lib, lib_nm, sizeof(e->lib) - 1u);
                memcpy(e->nid, sym_str, 11u);
                e->nid[11] = '\0';
                e->got_va  = va;
                (*unmatched_count_inout)++;
            }
        }
    }
}

static uint32_t ps5_scan_dynsec_nids_internal(const uint8_t         *pltrela_bytes,
                                              size_t                 pltrela_len,
                                              const uint8_t         *rela_bytes,
                                              size_t                 rela_len,
                                              const uint8_t         *sym_bytes,
                                              size_t                 sym_len,
                                              const char            *str_bytes,
                                              size_t                 str_len,
                                              const uint8_t         *dyn_bytes,
                                              size_t                 dyn_len,
                                              uint64_t               mapbase,
                                              uint64_t               vaddrbase,
                                              uint64_t               text_size,
                                              uint64_t               data_base,
                                              uint64_t               data_size,
                                              uint64_t               span,
                                              int    (*is_valid)(void *ctx, uint64_t got_va),
                                              void                  *valid_ctx,
                                              int                    allow_direct_got_fallback,
                                              uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                              OptiUnmatchedNidEntry *unmatched_out,
                                              uint32_t               unmatched_cap,
                                              uint32_t              *unmatched_count_out) {
    DynsecGfxIdMap lib_map[32];
    DynsecGfxIdMap mod_map[32];
    uint32_t       lib_cnt = 0u;
    uint32_t       mod_cnt = 0u;
    uint32_t       unm_cnt = 0u;
    uint32_t       found   = 0u;
    uint32_t       i;

    if (got_out) {
        memset(got_out, 0, sizeof(uint64_t) * OPTI_AUTO_DIAG_MAX_HOOKS);
    }
    if (unmatched_count_out) {
        *unmatched_count_out = 0u;
    }
    if (!got_out || !sym_bytes || sym_len < 24u || !str_bytes || str_len == 0u ||
        mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return 0u;
    }

    dynsec_collect_gfx_ids(dyn_bytes, dyn_len, str_bytes, str_len,
                           lib_map, &lib_cnt, mod_map, &mod_cnt, 32u);

    dynsec_scan_one_rela_table(pltrela_bytes, pltrela_len,
                               sym_bytes, sym_len, str_bytes, str_len,
                               lib_map, lib_cnt, mod_map, mod_cnt,
                               mapbase, vaddrbase, text_size, data_base, data_size, span,
                               is_valid, valid_ctx, allow_direct_got_fallback,
                               got_out, unmatched_out, unmatched_cap, &unm_cnt);
    dynsec_scan_one_rela_table(rela_bytes, rela_len,
                               sym_bytes, sym_len, str_bytes, str_len,
                               lib_map, lib_cnt, mod_map, mod_cnt,
                               mapbase, vaddrbase, text_size, data_base, data_size, span,
                               is_valid, valid_ctx, allow_direct_got_fallback,
                               got_out, unmatched_out, unmatched_cap, &unm_cnt);

    for (i = 0u; i < OPTI_AUTO_DIAG_MAX_HOOKS; ++i) {
        if (got_out[i] != 0u) {
            found++;
        }
    }
    if (unmatched_count_out) {
        *unmatched_count_out = unm_cnt;
    }
    return found;
}

uint32_t opti_ps5_scan_dynsec_nids(const uint8_t         *pltrela_bytes,
                                   size_t                 pltrela_len,
                                   const uint8_t         *rela_bytes,
                                   size_t                 rela_len,
                                   const uint8_t         *sym_bytes,
                                   size_t                 sym_len,
                                   const char            *str_bytes,
                                   size_t                 str_len,
                                   const uint8_t         *dyn_bytes,
                                   size_t                 dyn_len,
                                   uint64_t               mapbase,
                                   uint64_t               vaddrbase,
                                   uint64_t               text_size,
                                   uint64_t               data_base,
                                   uint64_t               data_size,
                                   uint64_t               span,
                                   uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                   OptiUnmatchedNidEntry *unmatched_out,
                                   uint32_t               unmatched_cap,
                                   uint32_t              *unmatched_count_out) {
    return ps5_scan_dynsec_nids_internal(
        pltrela_bytes, pltrela_len, rela_bytes, rela_len,
        sym_bytes, sym_len, str_bytes, str_len, dyn_bytes, dyn_len,
        mapbase, vaddrbase, text_size, data_base, data_size, span,
        NULL, NULL, 0, got_out, unmatched_out, unmatched_cap, unmatched_count_out);
}

uint32_t opti_ps5_scan_dynsec_nids_checked(const uint8_t         *pltrela_bytes,
                                           size_t                 pltrela_len,
                                           const uint8_t         *rela_bytes,
                                           size_t                 rela_len,
                                           const uint8_t         *sym_bytes,
                                           size_t                 sym_len,
                                           const char            *str_bytes,
                                           size_t                 str_len,
                                           const uint8_t         *dyn_bytes,
                                           size_t                 dyn_len,
                                           uint64_t               mapbase,
                                           uint64_t               vaddrbase,
                                           uint64_t               text_size,
                                           uint64_t               data_base,
                                           uint64_t               data_size,
                                           uint64_t               span,
                                           int    (*is_valid)(void *ctx, uint64_t got_va),
                                           void                  *valid_ctx,
                                           int                    allow_direct_got_fallback,
                                           uint64_t               got_out[OPTI_AUTO_DIAG_MAX_HOOKS],
                                           OptiUnmatchedNidEntry *unmatched_out,
                                           uint32_t               unmatched_cap,
                                           uint32_t              *unmatched_count_out) {
    return ps5_scan_dynsec_nids_internal(
        pltrela_bytes, pltrela_len, rela_bytes, rela_len,
        sym_bytes, sym_len, str_bytes, str_len, dyn_bytes, dyn_len,
        mapbase, vaddrbase, text_size, data_base, data_size, span,
        is_valid, valid_ctx, allow_direct_got_fallback,
        got_out, unmatched_out, unmatched_cap, unmatched_count_out);
}

/* Pure-C11, host-testable PS5 dynsec NID -> GOT VA resolver (zero hardcoded game RVAs):
 * Matches `<11-char-NID>#...` in strtab via pltrela -> symtab -> strtab and relocates
 * r_offset using opti_ps5_relocate_pltgot_vaddr (handles both PIE & FW 13.xx ET_SCE_DYNEXEC). */
static uint64_t ps5_find_got_by_nid_internal(const uint8_t *rela_bytes,
                                             size_t         rela_len,
                                             const uint8_t *sym_bytes,
                                             size_t         sym_len,
                                             const char    *str_bytes,
                                             size_t         str_len,
                                             const char    *nid_prefix,
                                             uint64_t       mapbase,
                                             uint64_t       vaddrbase,
                                             uint64_t       text_size,
                                             uint64_t       data_base,
                                             uint64_t       data_size,
                                             uint64_t       span,
                                             int    (*is_valid)(void *ctx, uint64_t got_va),
                                             void          *valid_ctx,
                                             int            allow_direct_got_fallback) {
    size_t   nid_len;
    size_t   off;
    uint64_t img_end;

    if (!rela_bytes || rela_len < 24u || !sym_bytes || sym_len < 24u ||
        !str_bytes || str_len == 0u || !nid_prefix || nid_prefix[0] == '\0' ||
        mapbase == 0u || span == 0u || mapbase > UINT64_MAX - span) {
        return 0u;
    }
    nid_len = strlen(nid_prefix);
    if (nid_len == 0u || nid_len >= str_len) {
        return 0u;
    }
    img_end = mapbase + span;

    for (off = 0u; off + 24u <= rela_len; off += 24u) {
        uint64_t r_offset = 0u;
        uint64_t r_info   = 0u;
        uint32_t r_type;
        uint32_t sym_idx;
        size_t   sym_off;
        uint32_t st_name  = 0u;
        uint64_t va;
        int      va_ok = 1;

        memcpy(&r_offset, rela_bytes + off, sizeof(r_offset));
        memcpy(&r_info, rela_bytes + off + 8u, sizeof(r_info));
        r_type = (uint32_t)(r_info & 0xFFFFFFFFu);
        if (r_type != 7u && r_type != 6u && r_type != 1u) {
            continue;
        }
        sym_idx = (uint32_t)(r_info >> 32);
        if (sym_idx == 0u || (size_t)sym_idx > sym_len / 24u) {
            continue;
        }
        sym_off = (size_t)sym_idx * 24u;
        if (sym_off + 24u > sym_len) {
            continue;
        }
        memcpy(&st_name, sym_bytes + sym_off, sizeof(st_name));
        if ((size_t)st_name >= str_len || str_len - (size_t)st_name <= nid_len) {
            continue;
        }
        if (memcmp(str_bytes + st_name, nid_prefix, nid_len) != 0) {
            continue;
        }
        {
            const char tail = str_bytes[(size_t)st_name + nid_len];
            if (tail != '#' && tail != '\0') {
                continue;
            }
        }
        va = ps5_relocate_pltgot_validated(r_offset, mapbase, vaddrbase,
                                           text_size, data_base, data_size, span,
                                           is_valid, valid_ctx,
                                           allow_direct_got_fallback, &va_ok);
        if (va != 0u && (va & 7u) == 0u && va + 8u <= img_end &&
            (!is_valid || va_ok)) {
            return va;
        }
    }
    return 0u;
}

uint64_t opti_ps5_find_got_by_nid(const uint8_t *rela_bytes,
                                  size_t         rela_len,
                                  const uint8_t *sym_bytes,
                                  size_t         sym_len,
                                  const char    *str_bytes,
                                  size_t         str_len,
                                  const char    *nid_prefix,
                                  uint64_t       mapbase,
                                  uint64_t       vaddrbase,
                                  uint64_t       text_size,
                                  uint64_t       data_base,
                                  uint64_t       data_size,
                                  uint64_t       span) {
    return ps5_find_got_by_nid_internal(rela_bytes, rela_len, sym_bytes, sym_len,
                                        str_bytes, str_len, nid_prefix,
                                        mapbase, vaddrbase, text_size,
                                        data_base, data_size, span, NULL, NULL, 0);
}

uint64_t opti_ps5_find_got_by_nid_checked(const uint8_t *pltrela_bytes,
                                          size_t         pltrela_len,
                                          const uint8_t *rela_bytes,
                                          size_t         rela_len,
                                          const uint8_t *sym_bytes,
                                          size_t         sym_len,
                                          const char    *str_bytes,
                                          size_t         str_len,
                                          const char    *nid_prefix,
                                          uint64_t       mapbase,
                                          uint64_t       vaddrbase,
                                          uint64_t       text_size,
                                          uint64_t       data_base,
                                          uint64_t       data_size,
                                          uint64_t       span,
                                          int          (*is_valid)(void *ctx, uint64_t got_va),
                                          void          *ctx,
                                          int            allow_direct_got_fallback) {
    uint64_t gva;

    if (pltrela_bytes && pltrela_len >= 24u) {
        gva = ps5_find_got_by_nid_internal(pltrela_bytes, pltrela_len,
                                           sym_bytes, sym_len, str_bytes, str_len,
                                           nid_prefix, mapbase, vaddrbase, text_size,
                                           data_base, data_size, span, is_valid, ctx,
                                           allow_direct_got_fallback);
        if (gva != 0u) {
            return gva;
        }
    }
    if (rela_bytes && rela_len >= 24u) {
        gva = ps5_find_got_by_nid_internal(rela_bytes, rela_len,
                                           sym_bytes, sym_len, str_bytes, str_len,
                                           nid_prefix, mapbase, vaddrbase, text_size,
                                           data_base, data_size, span, is_valid, ctx,
                                           allow_direct_got_fallback);
        if (gva != 0u) {
            return gva;
        }
    }
    return 0u;
}

int opti_dmem_diet_tables_complete(int sym_str_ok,
                                   int pltrela_present,
                                   int pltrela_read_ok,
                                   int rela_present,
                                   int rela_read_ok) {
    if (!sym_str_ok) {
        return 0;
    }
    if (pltrela_present && !pltrela_read_ok) {
        return 0;
    }
    if (rela_present && !rela_read_ok) {
        return 0;
    }
    return 1;
}

static uint32_t ps5_scan_dmem_nids_internal(const uint8_t *rela_bytes,
                                            size_t         rela_len,
                                            const uint8_t *sym_bytes,
                                            size_t         sym_len,
                                            const char    *str_bytes,
                                            size_t         str_len,
                                            uint64_t       mapbase,
                                            uint64_t       vaddrbase,
                                            uint64_t       text_size,
                                            uint64_t       data_base,
                                            uint64_t       data_size,
                                            uint64_t       span,
                                            int    (*is_valid)(void *ctx, uint64_t got_va),
                                            void          *valid_ctx,
                                            int            allow_direct_got_fallback,
                                            uint64_t       dmem_out[4],
                                            uint64_t       sib_out[4]) {
    static const char *const k_dmem_nids[4] = {
        "pO96TwzOm5E", /* sceKernelGetDirectMemorySize */
        "C0f7TJcbfac", /* sceKernelAvailableDirectMemorySize */
        "rTXw65xmLIA", /* sceKernelAllocateDirectMemory */
        "B+vc2AO2Zrc"  /* sceKernelAllocateMainDirectMemory */
    };
    static const char *const k_sib_nids[4] = {
        "rKBUtgRrtbk", /* sceVideoOutRegisterBuffers2 */
        "YUeqkyT7mEQ", /* sceAgcDcbSetFlip */
        "Up36PTk687E", /* sceVideoOutOpen */
        "UglJIZjGssM"  /* sceAgcDriverSubmitDcb */
    };
    size_t   off;
    uint64_t img_end;
    uint32_t dmem_found = 0u;
    uint32_t sib_found  = 0u;

    if (!rela_bytes || rela_len < 24u || !sym_bytes || sym_len < 24u ||
        !str_bytes || str_len == 0u || mapbase == 0u || span == 0u ||
        mapbase > UINT64_MAX - span || (!dmem_out && !sib_out)) {
        return 0u;
    }
    img_end = mapbase + span;

    for (off = 0u; off + 24u <= rela_len; off += 24u) {
        uint64_t    r_offset = 0u;
        uint64_t    r_info   = 0u;
        uint32_t    r_type;
        uint32_t    sym_idx;
        size_t      sym_off;
        uint32_t    st_name = 0u;
        const char *sym_str;
        size_t      max_slen;
        uint32_t    i;
        int         hit_dmem = -1;
        int         hit_sib  = -1;

        memcpy(&r_offset, rela_bytes + off, sizeof(r_offset));
        memcpy(&r_info, rela_bytes + off + 8u, sizeof(r_info));
        r_type = (uint32_t)(r_info & 0xFFFFFFFFu);
        if (r_type != 7u && r_type != 6u && r_type != 1u) {
            continue;
        }
        sym_idx = (uint32_t)(r_info >> 32);
        if (sym_idx == 0u || (size_t)sym_idx > sym_len / 24u) {
            continue;
        }
        sym_off = (size_t)sym_idx * 24u;
        if (sym_off + 24u > sym_len) {
            continue;
        }
        memcpy(&st_name, sym_bytes + sym_off, sizeof(st_name));
        if ((size_t)st_name >= str_len) {
            continue;
        }
        sym_str  = str_bytes + st_name;
        max_slen = str_len - (size_t)st_name;
        if (max_slen < 11u || (max_slen > 11u && sym_str[11] != '#' && sym_str[11] != '\0')) {
            continue;
        }
        if (dmem_out) {
            for (i = 0u; i < 4u; ++i) {
                if (dmem_out[i] == 0u && memcmp(sym_str, k_dmem_nids[i], 11u) == 0) {
                    hit_dmem = (int)i;
                    break;
                }
            }
        }
        if (hit_dmem < 0 && sib_out) {
            for (i = 0u; i < 4u; ++i) {
                if (sib_out[i] == 0u && memcmp(sym_str, k_sib_nids[i], 11u) == 0) {
                    hit_sib = (int)i;
                    break;
                }
            }
        }
        if (hit_dmem >= 0 || hit_sib >= 0) {
            int            va_ok = 1;
            const uint64_t va = ps5_relocate_pltgot_validated(
                r_offset, mapbase, vaddrbase, text_size, data_base, data_size, span,
                is_valid, valid_ctx, allow_direct_got_fallback, &va_ok);
            if (va != 0u && (va & 7u) == 0u && va + 8u <= img_end &&
                (!is_valid || va_ok)) {
                if (hit_dmem >= 0) {
                    dmem_out[hit_dmem] = va;
                    dmem_found++;
                } else {
                    sib_out[hit_sib] = va;
                    sib_found++;
                }
                if (dmem_found == 4u && (!sib_out || sib_found == 4u)) {
                    break;
                }
            }
        }
    }
    return dmem_found;
}

uint32_t opti_ps5_scan_dmem_nids(const uint8_t *rela_bytes,
                                 size_t         rela_len,
                                 const uint8_t *sym_bytes,
                                 size_t         sym_len,
                                 const char    *str_bytes,
                                 size_t         str_len,
                                 uint64_t       mapbase,
                                 uint64_t       vaddrbase,
                                 uint64_t       text_size,
                                 uint64_t       data_base,
                                 uint64_t       data_size,
                                 uint64_t       span,
                                 uint64_t       dmem_out[4],
                                 uint64_t       sib_out[4]) {
    return ps5_scan_dmem_nids_internal(rela_bytes, rela_len, sym_bytes, sym_len,
                                       str_bytes, str_len, mapbase, vaddrbase,
                                       text_size, data_base, data_size, span,
                                       NULL, NULL, 0, dmem_out, sib_out);
}

uint32_t opti_ps5_scan_dmem_nids_checked(const uint8_t *rela_bytes,
                                         size_t         rela_len,
                                         const uint8_t *sym_bytes,
                                         size_t         sym_len,
                                         const char    *str_bytes,
                                         size_t         str_len,
                                         uint64_t       mapbase,
                                         uint64_t       vaddrbase,
                                         uint64_t       text_size,
                                         uint64_t       data_base,
                                         uint64_t       data_size,
                                         uint64_t       span,
                                         int    (*is_valid)(void *ctx, uint64_t got_va),
                                         void          *valid_ctx,
                                         int            allow_direct_got_fallback,
                                         uint64_t       dmem_out[4],
                                         uint64_t       sib_out[4]) {
    return ps5_scan_dmem_nids_internal(rela_bytes, rela_len, sym_bytes, sym_len,
                                       str_bytes, str_len, mapbase, vaddrbase,
                                       text_size, data_base, data_size, span,
                                       is_valid, valid_ctx, allow_direct_got_fallback,
                                       dmem_out, sib_out);
}

/* PS5 dynlib_obj_t & dynlib_dynsec_t layouts (from ps5-payload-dev/sdk crt/kernel.h & LPZ ehcave.h) */
#ifdef __PROSPERO__
typedef struct OptiPs5DynlibObj {
    unsigned long next;
    unsigned long path;
    unsigned long unknown0[2];
    unsigned int  refcount;
    unsigned long handle;
    unsigned long mapbase;
    unsigned long mapsize;
    unsigned long textsize;
    unsigned long database;
    unsigned long datasize;
    unsigned long unknown1;
    unsigned long unknown1size;
    unsigned long entry;
    unsigned long unknown2;
    unsigned long vaddrbase;
    unsigned int  tlsindex;
    unsigned long tlsinit;
    unsigned long tlsinitsize;
    unsigned long tlssize;
    unsigned long tlsoffset;
    unsigned long tlsalign;
    unsigned long pltgot;
    unsigned long unknown3[6];
    unsigned long init;
    unsigned long fini;
    unsigned long eh_frame_hdr;
    unsigned long eh_frame_hdr_size;
    unsigned long eh_frame;
    unsigned long eh_frame_size;
    int           status;
    int           flags;
    unsigned long unknown4[5];
    unsigned long dynsec;
    unsigned long unknown5[6];
} OptiPs5DynlibObj;

typedef struct OptiPs5DynlibDynsec {
    unsigned long le_next;
    unsigned long le_prev;
    unsigned long sysvec;
    unsigned int  refcount;
    unsigned long size;
    unsigned long symtab;
    unsigned long symtabsize;
    unsigned long strtab;
    unsigned long strtabsize;
    unsigned long pltrela;
    unsigned long pltrelasize;
    unsigned long rela;
    unsigned long relasize;
    unsigned long hash;
    unsigned long hashsize;
    unsigned long dynamic;
    unsigned long dynamicsize;
} OptiPs5DynlibDynsec;

static void ps5_discover_pltgot_from_dynsec(uint64_t  dynsec_kva,
                                            uint64_t  mapbase,
                                            uint64_t  vaddrbase,
                                            uint64_t  text_size,
                                            uint64_t  data_base,
                                            uint64_t  data_size,
                                            uint64_t  span,
                                            uint8_t  *scratch,
                                            size_t    scratch_cap,
                                            uint64_t *pltgot_inout,
                                            uint64_t *pltgot_size_inout) {
    OptiPs5DynlibDynsec ds;
    uint64_t            pg    = *pltgot_inout;
    uint64_t            pg_sz = *pltgot_size_inout;

    if (!opti_ps5_is_kernel_addr(dynsec_kva) || mapbase == 0u || span == 0u ||
        !scratch || scratch_cap < 24u) {
        return;
    }
    memset(&ds, 0, sizeof(ds));
    if (kernel_copyout((intptr_t)dynsec_kva, &ds, sizeof(ds)) < 0) {
        return;
    }

    /* Parse DT_PLTGOT (3) / DT_SCE_PLTGOT (0x61000027) from kernel dynsec.dynamic */
    if (pg == 0u &&
        opti_ps5_is_kernel_addr((uint64_t)ds.dynamic) &&
        ds.dynamicsize >= 16UL && ds.dynamicsize <= OPTI_PS5_DYNSEC_DYN_MAX) {
        const size_t   dyn_cap = scratch_cap & ~(size_t)15u; /* Multiple of 16B Elf64_Dyn */
        uint64_t       off     = 0u;
        const uint64_t total   = (uint64_t)ds.dynamicsize;
        while (dyn_cap >= 16u && off + 16u <= total && pg == 0u) {
            size_t   len = (size_t)((total - off > (uint64_t)dyn_cap) ? (uint64_t)dyn_cap : (total - off));
            uint64_t hit;
            len &= ~(size_t)15u;
            if (len < 16u || kernel_copyout((intptr_t)((uint64_t)ds.dynamic + off), scratch, len) < 0) {
                break;
            }
            hit = opti_ps5_parse_dynamic_pltgot_ex(scratch, len, mapbase, vaddrbase,
                                                   text_size, data_base, data_size, span);
            if (hit != 0u) {
                pg = hit;
                break;
            }
            /* Stop early if DT_NULL appeared in this chunk */
            {
                size_t i;
                int    saw_null = 0;
                for (i = 0u; i + 16u <= len; i += 16u) {
                    int64_t d_tag = 0;
                    memcpy(&d_tag, scratch + i, sizeof(d_tag));
                    if (d_tag == 0) {
                        saw_null = 1;
                        break;
                    }
                }
                if (saw_null) {
                    break;
                }
            }
            off += (uint64_t)len;
        }
    }

    /* Scan kernel dynsec.pltrela (bounded <= 256 KiB) for exact [min_va, max_end) of .got.plt */
    if (opti_ps5_is_kernel_addr((uint64_t)ds.pltrela) && ds.pltrelasize >= 24UL) {
        const size_t   rela_cap = scratch_cap - (scratch_cap % 24u); /* Exact 24B Elf64_Rela boundary */
        const uint64_t total    = ((uint64_t)ds.pltrelasize > OPTI_PS5_DYNSEC_RELA_MAX)
                                      ? OPTI_PS5_DYNSEC_RELA_MAX
                                      : (uint64_t)ds.pltrelasize;
        uint64_t       off      = 0u;
        uint64_t       min_va   = 0u;
        uint64_t       max_end  = 0u;
        while (rela_cap >= 24u && off + 24u <= total) {
            size_t len = (size_t)((total - off > (uint64_t)rela_cap) ? (uint64_t)rela_cap : (total - off));
            len -= (len % 24u);
            if (len < 24u || kernel_copyout((intptr_t)((uint64_t)ds.pltrela + off), scratch, len) < 0) {
                break;
            }
            opti_ps5_scan_pltrela_bounds_ex(scratch, len, mapbase, vaddrbase,
                                            text_size, data_base, data_size, span,
                                            &min_va, &max_end);
            off += (uint64_t)len;
        }
        if (min_va != 0u && max_end > min_va) {
            if (pg == 0u) {
                pg    = min_va;
                pg_sz = max_end - min_va;
            } else {
                const uint64_t lo = (min_va < pg) ? min_va : pg;
                const uint64_t hi = (max_end > pg + pg_sz) ? max_end : (pg + pg_sz);
                if (hi > lo && (hi - lo) <= UINT64_C(0x100000)) {
                    pg    = lo;
                    pg_sz = hi - lo;
                } else if ((max_end - min_va) <= UINT64_C(0x100000)) {
                    /* Prefer exact pltrela .got.plt bounds over a mismatched DT_PLTGOT tag */
                    pg    = min_va;
                    pg_sz = max_end - min_va;
                }
            }
        }
    }

    *pltgot_inout      = pg;
    *pltgot_size_inout = pg_sz;
}

static int ps5_is_rw_data_prot(int prot) {
    return (prot >= 0 &&
            (prot & (PROT_READ | PROT_WRITE)) == (PROT_READ | PROT_WRITE) &&
            (prot & PROT_EXEC) == 0)
               ? 1
               : 0;
}

/* Fast (< 0.5 ms) 1 MiB coarse + 16 KiB binary search for first writable non-exec eboot segment */
static void ps5_discover_rw_data_bounds(int32_t   pid,
                                        uint64_t  mapbase,
                                        uint64_t  span,
                                        uint64_t  text_size,
                                        uint64_t *data_base_out,
                                        uint64_t *data_size_out) {
    const uint64_t img_end = mapbase + span;
    uint64_t       lo      = mapbase + ((text_size > 0u && text_size < span) ? text_size : 0u);
    uint64_t       probe;
    uint64_t       hit = 0u;

    lo = (lo + OPTI_PS5_PAGE_SIZE - 1u) & ~(OPTI_PS5_PAGE_SIZE - 1u);
    if (pid <= 0 || lo >= img_end) {
        return;
    }
    for (probe = lo; probe < img_end; probe += UINT64_C(0x100000)) {
        const int prot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)probe, (size_t)OPTI_PS5_PAGE_SIZE);
        if (ps5_is_rw_data_prot(prot)) {
            hit = probe;
            break;
        }
    }
    if (hit == 0u) {
        return;
    }
    /* Refine backward inside the 1 MiB window to the exact first RW 16 KiB page */
    {
        uint64_t left  = (hit > lo + UINT64_C(0x100000)) ? (hit - UINT64_C(0x100000)) : lo;
        uint64_t right = hit;
        left &= ~(OPTI_PS5_PAGE_SIZE - 1u);
        while (left + OPTI_PS5_PAGE_SIZE < right) {
            uint64_t mid = left + (((right - left) / 2u) & ~(OPTI_PS5_PAGE_SIZE - 1u));
            if (mid <= left) {
                mid = left + OPTI_PS5_PAGE_SIZE;
            }
            if (ps5_is_rw_data_prot(
                    kernel_get_vmem_protection((pid_t)pid, (intptr_t)mid, (size_t)OPTI_PS5_PAGE_SIZE))) {
                right = mid;
            } else {
                left = mid;
            }
        }
        if (ps5_is_rw_data_prot(
                kernel_get_vmem_protection((pid_t)pid, (intptr_t)left, (size_t)OPTI_PS5_PAGE_SIZE))) {
            right = left;
        }
        if (right >= mapbase && right < img_end) {
            *data_base_out = right;
            *data_size_out = img_end - right;
        }
    }
}

/* XOM fallback: walk backward from RW .data start across contiguous non-exec readable
 * (PROT_READ && !PROT_EXEC) 16 KiB pages to recover true PT_LOAD[1] start post-RELRO. */
static uint64_t ps5_walk_back_relro_base(int32_t pid, uint64_t rw_base, uint64_t min_lo) {
    uint64_t cur   = rw_base & ~(OPTI_PS5_PAGE_SIZE - 1u);
    uint64_t bound = (min_lo + OPTI_PS5_PAGE_SIZE - 1u) & ~(OPTI_PS5_PAGE_SIZE - 1u);
    uint32_t steps;

    if (pid <= 0 || cur == 0u) {
        return rw_base;
    }
    if (cur > UINT64_C(0x1000000) && cur - UINT64_C(0x1000000) > bound) {
        bound = cur - UINT64_C(0x1000000); /* 16 MiB max RELRO prefix cap */
    }
    for (steps = 0u; steps < 1024u && cur > bound; ++steps) {
        const uint64_t prev = cur - OPTI_PS5_PAGE_SIZE;
        const int      prot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)prev,
                                                         (size_t)OPTI_PS5_PAGE_SIZE);
        if (prot < 0 || (prot & PROT_READ) == 0 || (prot & PROT_EXEC) != 0) {
            break;
        }
        cur = prev;
    }
    return cur;
}

/* Chunked 64 KiB kernel_copyout avoids single-call failures on multi-MiB UE5 dynsec tables */
static int ps5_kernel_copyout_chunked(intptr_t kaddr, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    size_t   off = 0u;
    if (!dst || len == 0u) {
        return 0;
    }
    while (off < len) {
        const size_t chunk = (len - off > 65536u) ? 65536u : (len - off);
        if (kernel_copyout(kaddr + (intptr_t)off, out + off, chunk) < 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

/* Hardware cross-check (3x retry against transient vm_map walk):
 * returns >0 readable+non-exec, 0 confirmed-invalid page, -1 protection read
 * error/unknown. Only a confirmed-invalid page is eligible for scoped fallback. */
static int ps5_pltgot_page_state(int32_t pid, uint64_t pg) {
    const uint64_t pg_page = pg & ~(OPTI_PS5_PAGE_SIZE - 1u);
    int            ptry;
    if (pid <= 0 || pg == 0u) {
        return -1;
    }
    for (ptry = 0; ptry < 3; ++ptry) {
        const int pprot = kernel_get_vmem_protection(
            (pid_t)pid, (intptr_t)pg_page, (size_t)OPTI_PS5_PAGE_SIZE);
        if (pprot >= 0) {
            return ((pprot & PROT_READ) != 0 && (pprot & PROT_EXEC) == 0) ? 1 : 0;
        }
        ps5_sleep_10ms();
    }
    return -1;
}

static int ps5_is_valid_pltgot_page(int32_t pid, uint64_t pg) {
    return ps5_pltgot_page_state(pid, pg) > 0;
}

static int ps5_pltgot_page_state_fast(int32_t pid, uint64_t pg) {
    const uint64_t pg_page = pg & ~(OPTI_PS5_PAGE_SIZE - 1u);
    int            pprot;
    if (pid <= 0 || pg == 0u) {
        return -1;
    }
    pprot = kernel_get_vmem_protection((pid_t)pid, (intptr_t)pg_page, (size_t)OPTI_PS5_PAGE_SIZE);
    if (pprot < 0) {
        return -1;
    }
    return ((pprot & PROT_READ) != 0 && (pprot & PROT_EXEC) == 0) ? 1 : 0;
}

static int ps5_is_valid_pltgot_page_fast(int32_t pid, uint64_t pg) {
    return ps5_pltgot_page_state_fast(pid, pg) > 0;
}

static int ps5_got_valid_page_cb(void *ctx, uint64_t gva) {
    return ps5_pltgot_page_state(*((const int32_t *)ctx), gva);
}

static int ps5_got_valid_page_fast_cb(void *ctx, uint64_t gva) {
    return ps5_pltgot_page_state_fast(*((const int32_t *)ctx), gva);
}
#endif

/* GY04: exact title/version/Base main-module bounds without heavy discovery.
 * If dynlib text extent is unavailable, verify target VM pages independently.
 * No writes, no guessed mapsize, no wait/suspend/new kernel mechanism. */
int opti_gy04_discover_bounds_ps5(int32_t pid, OptiGy04Bounds *out) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->stage = "mapping_no_main";
#ifdef __PROSPERO__
    {
        intptr_t kp = kernel_get_proc((pid_t)pid);
        unsigned long k = 0;
        OptiPs5DynlibObj o;
        int n;
        if (!kp || kernel_copyout(kp + 0x3e8, &k, sizeof(k)) < 0 || !k ||
            kernel_copyout((intptr_t)k, &k, sizeof(k)) < 0 || !k) {
            return -1;
        }
        for (n = 0; k && n < 64; ++n) {
            memset(&o, 0, sizeof(o));
            if (kernel_copyout((intptr_t)k, &o, sizeof(o)) < 0) {
                return -1;
            }
            if ((uint64_t)o.mapbase == OPTI_GY04_EXPECT_BASE) {
                const int rc = opti_gy04_bounds_from_dynlib(
                    o.mapbase, o.mapsize, o.textsize, o.database, o.datasize, out);
                if (rc > 0) {
                    return 0;
                }
                if (rc < 0) {
                    return -1;
                }
                {
                    const uint64_t page_mask = ~(OPTI_PS5_PAGE_SIZE - 1u);
                    const int p0 = ps5_get_prot_cb(&pid, (out->base + OPTI_GY04_BUDGET_RVA) & page_mask,
                                                   OPTI_PS5_PAGE_SIZE);
                    const int p1 = ps5_get_prot_cb(&pid, (out->base + OPTI_GY04_CALLER_RVA) & page_mask,
                                                   OPTI_PS5_PAGE_SIZE);
                    const int p2 = ps5_get_prot_cb(&pid, (out->base + OPTI_GY04_FLAG_SET_RVA) & page_mask,
                                                   OPTI_PS5_PAGE_SIZE);
                    const int p3 = ps5_get_prot_cb(&pid, (out->base + OPTI_GY04_STARTED_RVA) & page_mask,
                                                   OPTI_PS5_PAGE_SIZE);
                    return opti_gy04_bounds_confirm_vmas(out, p0, p1, p2, p3) ? 0 : -1;
                }
            }
            k = o.next;
        }
    }
#else
    (void)pid;
#endif
    return -1;
}

/*
 * Ultra-fast eboot-only discovery for boot-time early DMEM diet:
 * breaks immediately on main eboot (zero 512-PRX walk, zero o.path copyout),
 * skips multi-MiB ds.rela unless ds.pltrela finds 0 DMEM slots, and validates
 * only the <= 8 found DMEM + sibling GOT slots without sleeping retries.
 */
int opti_eboot_discover_dmem_fast_ps5(int32_t pid, OptiPs5EbootInfo *out,
                                      int allow_direct_got_fallback) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
#ifdef __PROSPERO__
    {
        intptr_t         kproc = kernel_get_proc((pid_t)pid);
        unsigned long    k     = 0;
        OptiPs5DynlibObj o;
        int              n;
        int              found_eboot = 0;

        if (!kproc ||
            kernel_copyout(kproc + 0x3e8, &k, sizeof(k)) < 0 || k == 0 ||
            kernel_copyout((intptr_t)k, &k, sizeof(k)) < 0 || k == 0) {
            return -1;
        }
        for (n = 0; k != 0 && n < 64; ++n) {
            memset(&o, 0, sizeof(o));
            if (kernel_copyout((intptr_t)k, &o, sizeof(o)) < 0) {
                break;
            }
            if (o.mapbase >= 0x400000UL && o.mapbase < 0x0000800000000000UL &&
                o.mapsize >= 0x10000UL && o.mapsize <= 0x80000000UL &&
                (o.handle == 0UL || o.mapbase == 0x400000UL ||
                 (n == 0 && o.mapsize >= 0x100000UL))) {
                uint64_t       span          = (uint64_t)o.mapsize;
                uint64_t       db            = 0u;
                uint64_t       dsz           = 0u;
                uint64_t       pg            = 0u;
                uint64_t       img_end;
                uint64_t       vb;
                uint64_t       rw_base;
                uint64_t       rw_size;
                uint64_t       pt_load1_base = 0u;
                uint64_t       pt_load1_size;
                uint64_t       relro_end     = 0u;
                uint64_t       eff_text_size;

                if (o.database != 0UL && o.datasize > 0UL && o.datasize <= 0x80000000UL) {
                    uint64_t cand_db = 0u;
                    if (o.database >= o.mapbase && o.database < 0x0000800000000000UL) {
                        cand_db = (uint64_t)o.database;
                    } else if ((uint64_t)o.database < span) {
                        cand_db = (uint64_t)o.mapbase + (uint64_t)o.database;
                    }
                    if (cand_db >= (uint64_t)o.mapbase) {
                        const uint64_t data_end = cand_db + (uint64_t)o.datasize;
                        db  = cand_db;
                        dsz = (uint64_t)o.datasize;
                        if (data_end > (uint64_t)o.mapbase &&
                            (data_end - (uint64_t)o.mapbase) > span &&
                            (data_end - (uint64_t)o.mapbase) <= UINT64_C(0x80000000)) {
                            span = data_end - (uint64_t)o.mapbase;
                        }
                    }
                }
                out->eboot_base = (uint64_t)o.mapbase;
                out->eboot_size = span;
                out->text_size  = (o.textsize > 0UL && (uint64_t)o.textsize <= span)
                                      ? (uint64_t)o.textsize
                                      : 0u;

                img_end       = (uint64_t)o.mapbase + span;
                vb            = (o.vaddrbase == 0UL || o.vaddrbase == o.mapbase || o.vaddrbase == 0x400000UL)
                                    ? (uint64_t)o.vaddrbase
                                    : 0u;
                rw_base       = db;
                rw_size       = dsz;
                pt_load1_size = dsz;
                eff_text_size = out->text_size;

                if (o.eh_frame && o.eh_frame_size > 0UL && (uint64_t)o.eh_frame_size <= span &&
                    o.eh_frame >= o.mapbase &&
                    (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size <= img_end) {
                    const uint64_t eh_end = (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size;
                    if (eh_end - (uint64_t)o.mapbase > eff_text_size) {
                        eff_text_size = eh_end - (uint64_t)o.mapbase;
                    }
                }
                if (rw_base == 0u) {
                    ps5_discover_rw_data_bounds(pid, (uint64_t)o.mapbase, span,
                                                eff_text_size, &rw_base, &rw_size);
                }
                {
                    const uint64_t fixed = opti_hfw12_data_base(
                        g_opti_hfw12_want, (uint64_t)o.mapbase, rw_base);
                    if (fixed != rw_base && fixed < (uint64_t)o.mapbase + span) {
                        opti_core_logf((uint8_t)OPTI_LOG_INFO, "hfw12",
                                       "data start corrected %llx -> %llx",
                                       (unsigned long long)rw_base,
                                       (unsigned long long)fixed);
                        rw_base = fixed;
                        rw_size = (uint64_t)o.mapbase + span - fixed;
                    }
                }
                {
                    uint8_t ehdr_buf[4096];
                    if (opti_proc_mem_read(pid, (uint64_t)o.mapbase, ehdr_buf, sizeof(ehdr_buf)) == 0) {
                        if (ehdr_buf[0] == 0x7Fu && ehdr_buf[1] == 'E' &&
                            ehdr_buf[2] == 'L' && ehdr_buf[3] == 'F' &&
                            ehdr_buf[4] == 2u && ehdr_buf[5] == 1u) {
                            uint64_t e_phoff     = 0u;
                            uint16_t e_phentsize = 0u;
                            uint16_t e_phnum     = 0u;
                            memcpy(&e_phoff, ehdr_buf + 32u, sizeof(e_phoff));
                            memcpy(&e_phentsize, ehdr_buf + 54u, sizeof(e_phentsize));
                            memcpy(&e_phnum, ehdr_buf + 56u, sizeof(e_phnum));
                            if (e_phentsize == 56u && e_phnum > 0u && e_phoff < sizeof(ehdr_buf)) {
                                uint16_t pi;
                                if (e_phnum > 64u) {
                                    e_phnum = 64u;
                                }
                                for (pi = 0u; pi < e_phnum; ++pi) {
                                    const uint64_t poff  = e_phoff + (uint64_t)pi * 56u;
                                    uint32_t       ptype = 0u;
                                    if (poff + 56u > sizeof(ehdr_buf)) {
                                        break;
                                    }
                                    memcpy(&ptype, ehdr_buf + poff, sizeof(ptype));
                                    if (ptype == 1u) {
                                        uint64_t pv = 0u;
                                        memcpy(&pv, ehdr_buf + poff + 16u, sizeof(pv));
                                        vb = pv;
                                        break;
                                    }
                                }
                            }
                        }
                        {
                            const uint64_t elf_load1 = opti_ps5_find_pt_load1_vaddr(
                                ehdr_buf, sizeof(ehdr_buf), (uint64_t)o.mapbase, vb, span);
                            if (elf_load1 > (uint64_t)o.mapbase &&
                                (rw_base == 0u || elf_load1 <= rw_base)) {
                                pt_load1_base = elf_load1;
                            }
                        }
                        relro_end = opti_ps5_find_relro_end_vaddr(
                            ehdr_buf, sizeof(ehdr_buf), (uint64_t)o.mapbase, vb, span);
                    }
                }
                if ((pt_load1_base == 0u || pt_load1_base == rw_base) &&
                    rw_base > (uint64_t)o.mapbase) {
                    uint64_t min_lo = (uint64_t)o.mapbase;
                    if (eff_text_size > 0u && (uint64_t)o.mapbase + eff_text_size > min_lo) {
                        min_lo = (uint64_t)o.mapbase + eff_text_size;
                    }
                    if (min_lo >= rw_base) {
                        min_lo = (rw_base - (uint64_t)o.mapbase > UINT64_C(0x200000))
                                     ? (rw_base - UINT64_C(0x200000))
                                     : (uint64_t)o.mapbase;
                    }
                    pt_load1_base = ps5_walk_back_relro_base(pid, rw_base, min_lo);
                }
                if (pt_load1_base == 0u) {
                    pt_load1_base = rw_base;
                }
                if (relro_end == 0u && rw_base > pt_load1_base && rw_base <= img_end) {
                    relro_end = rw_base;
                }
                if (pt_load1_base >= (uint64_t)o.mapbase && pt_load1_base < img_end) {
                    pt_load1_size = img_end - pt_load1_base;
                }

                pg = ps5_relocate_pltgot_validated((uint64_t)o.pltgot, (uint64_t)o.mapbase,
                                                   vb, eff_text_size,
                                                   pt_load1_base, pt_load1_size, span,
                                                   ps5_got_valid_page_fast_cb, &pid,
                                                   allow_direct_got_fallback, NULL);
                if (pg != 0u && !ps5_is_valid_pltgot_page_fast(pid, pg)) {
                    pg = 0u;
                }

                if (opti_ps5_is_kernel_addr((uint64_t)o.dynsec)) {
                    OptiPs5DynlibDynsec ds;
                    memset(&ds, 0, sizeof(ds));
                    if (kernel_copyout((intptr_t)o.dynsec, &ds, sizeof(ds)) >= 0 &&
                        opti_ps5_is_kernel_addr((uint64_t)ds.symtab) &&
                        opti_ps5_is_kernel_addr((uint64_t)ds.strtab) &&
                        ds.symtabsize >= 24UL && ds.symtabsize <= UINT64_C(0x800000) &&
                        ds.strtabsize >= 16UL && ds.strtabsize <= UINT64_C(0x800000)) {
                        const size_t plt_sz =
                            (opti_ps5_is_kernel_addr((uint64_t)ds.pltrela) &&
                             ds.pltrelasize >= 24UL && ds.pltrelasize <= UINT64_C(0x200000))
                                ? (size_t)ds.pltrelasize
                                : 0u;
                        const size_t rel_sz =
                            (opti_ps5_is_kernel_addr((uint64_t)ds.rela) &&
                             ds.relasize >= 24UL && ds.relasize <= UINT64_C(0x800000))
                                ? (size_t)ds.relasize
                                : 0u;
                        const int plt_present = (ds.pltrelasize > 0UL) ? 1 : 0;
                        const int rel_present = (ds.relasize > 0UL) ? 1 : 0;
                        if (plt_sz > 0u || rel_sz > 0u) {
                            uint8_t *sym_b = (uint8_t *)malloc((size_t)ds.symtabsize);
                            char    *str_b = (char *)malloc((size_t)ds.strtabsize);
                            uint8_t *plt_b = plt_sz ? (uint8_t *)malloc(plt_sz) : NULL;
                            int      ok_rd = (sym_b && str_b &&
                                              ps5_kernel_copyout_chunked((intptr_t)ds.symtab, sym_b,
                                                                         (size_t)ds.symtabsize) == 0 &&
                                              ps5_kernel_copyout_chunked((intptr_t)ds.strtab, str_b,
                                                                         (size_t)ds.strtabsize) == 0);
                            static const uint32_t k_sib_idx[4] = {
                                (uint32_t)OPTI_DYNHOOK_REG_BUFS2,
                                (uint32_t)OPTI_DYNHOOK_AGC_DCB_FLIP,
                                (uint32_t)OPTI_DYNHOOK_VO_OPEN,
                                (uint32_t)OPTI_DYNHOOK_AGC_SUBMIT_DCB
                            };
                            size_t   got_plt    = 0u;
                            size_t   got_rel    = 0u;
                            uint64_t dmem_gots[4] = { 0u, 0u, 0u, 0u };
                            uint64_t sib_gots[4]  = { 0u, 0u, 0u, 0u };
                            uint64_t map_got    = 0u;
                            uint32_t dmem_valid = 0u;
                            int      plt_read_ok = !plt_present;
                            int      rel_read_ok = !rel_present;
                            uint32_t i;

                            if (ok_rd && plt_b &&
                                ps5_kernel_copyout_chunked((intptr_t)ds.pltrela, plt_b, plt_sz) == 0) {
                                got_plt = plt_sz;
                                plt_read_ok = 1;
                                (void)opti_ps5_scan_dmem_nids_checked(
                                    plt_b, got_plt, sym_b, (size_t)ds.symtabsize,
                                    str_b, (size_t)ds.strtabsize,
                                    (uint64_t)o.mapbase, vb, eff_text_size,
                                    pt_load1_base, pt_load1_size, span,
                                    ps5_got_valid_page_fast_cb, &pid,
                                    allow_direct_got_fallback,
                                    dmem_gots, sib_gots);
                                map_got = opti_ps5_find_got_by_nid_checked(
                                    plt_b, got_plt, NULL, 0u,
                                    sym_b, (size_t)ds.symtabsize,
                                    str_b, (size_t)ds.strtabsize,
                                    "L-Q3LEjIbgA",
                                    (uint64_t)o.mapbase, vb, eff_text_size,
                                    pt_load1_base, pt_load1_size, span,
                                    ps5_got_valid_page_fast_cb, &pid,
                                    allow_direct_got_fallback);
                                for (i = 0u; i < 4u; ++i) {
                                    if (dmem_gots[i] != 0u &&
                                        !ps5_is_valid_pltgot_page_fast(pid, dmem_gots[i])) {
                                        dmem_gots[i] = 0u;
                                    }
                                    if (sib_gots[i] != 0u &&
                                        !ps5_is_valid_pltgot_page_fast(pid, sib_gots[i])) {
                                        sib_gots[i] = 0u;
                                    }
                                    if (dmem_gots[i] != 0u) {
                                        dmem_valid++;
                                    }
                                }
                            }
                            /* Only pay for ds.rela copyout when .pltrela did not supply all
                             * four valid DMEM slots (an invalid .pltrela candidate must not
                             * mask a valid .rela slot). */
                            if (ok_rd && rel_sz > 0u && dmem_valid < 4u) {
                                uint8_t *rel_b = (uint8_t *)malloc(rel_sz);
                                if (rel_b &&
                                    ps5_kernel_copyout_chunked((intptr_t)ds.rela, rel_b, rel_sz) == 0) {
                                    const uint64_t dmem_prev[4] = {
                                        dmem_gots[0], dmem_gots[1], dmem_gots[2], dmem_gots[3]
                                    };
                                    const uint64_t sib_prev[4] = {
                                        sib_gots[0], sib_gots[1], sib_gots[2], sib_gots[3]
                                    };
                                    got_rel = rel_sz;
                                    rel_read_ok = 1;
                                    (void)opti_ps5_scan_dmem_nids_checked(
                                        rel_b, got_rel, sym_b, (size_t)ds.symtabsize,
                                        str_b, (size_t)ds.strtabsize,
                                        (uint64_t)o.mapbase, vb, eff_text_size,
                                        pt_load1_base, pt_load1_size, span,
                                        ps5_got_valid_page_fast_cb, &pid,
                                        allow_direct_got_fallback,
                                        dmem_gots, sib_gots);
                                    if (map_got == 0u) {
                                        map_got = opti_ps5_find_got_by_nid_checked(
                                            plt_b, got_plt, rel_b, got_rel,
                                            sym_b, (size_t)ds.symtabsize,
                                            str_b, (size_t)ds.strtabsize,
                                            "L-Q3LEjIbgA",
                                            (uint64_t)o.mapbase, vb, eff_text_size,
                                            pt_load1_base, pt_load1_size, span,
                                            ps5_got_valid_page_fast_cb, &pid,
                                            allow_direct_got_fallback);
                                    }
                                    dmem_valid = 0u;
                                    for (i = 0u; i < 4u; ++i) {
                                        if (dmem_gots[i] != 0u && dmem_gots[i] != dmem_prev[i] &&
                                            !ps5_is_valid_pltgot_page_fast(pid, dmem_gots[i])) {
                                            dmem_gots[i] = 0u;
                                        }
                                        if (sib_gots[i] != 0u && sib_gots[i] != sib_prev[i] &&
                                            !ps5_is_valid_pltgot_page_fast(pid, sib_gots[i])) {
                                            sib_gots[i] = 0u;
                                        }
                                        if (dmem_gots[i] != 0u) {
                                            dmem_valid++;
                                        }
                                    }
                                }
                                free(rel_b);
                            }
                            if (ok_rd) {
                                out->dmem_got_map_complete = (uint8_t)opti_dmem_diet_tables_complete(
                                    1, plt_present, plt_read_ok, rel_present, rel_read_ok);
                            }
                            if (ok_rd && (got_plt > 0u || got_rel > 0u)) {
                                uint32_t any_valid = 0u;
                                for (i = 0u; i < 4u; ++i) {
                                    if (dmem_gots[i] != 0u) {
                                        any_valid = 1u;
                                    }
                                    if (sib_gots[i] != 0u) {
                                        out->dynsec_got[k_sib_idx[i]] = sib_gots[i];
                                        any_valid = 1u;
                                    }
                                }
                                if (map_got != 0u) {
                                    any_valid = 1u;
                                }
                                out->dmem_get_size_got_va   = dmem_gots[0];
                                out->dmem_avail_got_va      = dmem_gots[1];
                                out->dmem_alloc_got_va      = dmem_gots[2];
                                out->dmem_alloc_main_got_va = dmem_gots[3];
                                out->dmem_map_got_va        = map_got;
                                if (any_valid) {
                                    out->has_dynsec_got_map = 1u;
                                }
                            }
                            free(plt_b);
                            free(str_b);
                            free(sym_b);
                        }
                    }
                }

                db             = (rw_base != 0u) ? rw_base : pt_load1_base;
                dsz            = (db >= (uint64_t)o.mapbase && db < img_end) ? (img_end - db) : rw_size;
                out->relro_end = relro_end;
                out->data_base = db;
                out->data_size = dsz;
                out->pltgot    = pg;

                if (o.eh_frame && o.eh_frame_size >= OPTI_EH_MIN_SIZE &&
                    (uint64_t)o.eh_frame_size <= span &&
                    o.eh_frame >= o.mapbase &&
                    (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size <= img_end) {
                    const uint64_t ehe  = (uint64_t)(o.eh_frame + o.eh_frame_size);
                    const uint64_t base = (ehe - OPTI_EH_TAIL_KEEP - OPTI_EH_CAVE_SPAN) & ~UINT64_C(0x3F);
                    if (base >= (uint64_t)o.eh_frame) {
                        out->cave_va          = base;
                        out->cave_len         = (size_t)OPTI_EH_CAVE_SPAN;
                        out->cave_is_eh_frame = 1u;
                    }
                }
                if (out->cave_va == 0u && out->text_size > 0u) {
                    const uint64_t txt_end = out->eboot_base + out->text_size;
                    const uint64_t pg_end  = (txt_end + OPTI_PS5_PAGE_SIZE - 1u) & ~(OPTI_PS5_PAGE_SIZE - 1u);
                    if (pg_end > txt_end + 0x200u) {
                        const uint64_t cva = (txt_end + 63u) & ~UINT64_C(63);
                        out->cave_va          = cva;
                        out->cave_len         = (size_t)(pg_end - cva);
                        out->cave_is_eh_frame = 0u;
                    }
                }
                found_eboot = 1;
                break;
            }
            k = o.next;
        }
        return found_eboot ? 0 : -1;
    }
#else
    (void)allow_direct_got_fallback;
    return opti_eboot_discover_ps5(pid, out, 0);
#endif
}

int opti_eboot_discover_ps5(int32_t pid, OptiPs5EbootInfo *out,
                            int allow_direct_got_fallback) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
#ifdef __PROSPERO__
    {
        intptr_t         kproc = kernel_get_proc((pid_t)pid);
        unsigned long    k     = 0;
        OptiPs5DynlibObj o;
        int              n;
        int              found_eboot = 0;

        /* kproc + 0x3e8 holds `struct dynlib *p_dynlib`; dereference +0x0 to get `dynlib_obj_t *objs` */
        if (!kproc ||
            kernel_copyout(kproc + 0x3e8, &k, sizeof(k)) < 0 || k == 0 ||
            kernel_copyout((intptr_t)k, &k, sizeof(k)) < 0 || k == 0) {
            return -1;
        }
        for (n = 0; k != 0 && n < 512; ++n) {
            memset(&o, 0, sizeof(o));
            if (kernel_copyout((intptr_t)k, &o, sizeof(o)) < 0) {
                break;
            }
            /* Record loaded graphics PRXs (libSceAgc/VideoOut/Gnm/Pssr/Psml) for #431 auto_diag */
            if (opti_ps5_is_kernel_addr((uint64_t)o.path)) {
                char pbuf[160];
                memset(pbuf, 0, sizeof(pbuf));
                if (kernel_copyout((intptr_t)o.path, pbuf, sizeof(pbuf) - 1u) >= 0) {
                    const char *slash = strrchr(pbuf, '/');
                    const char *base  = slash ? (slash + 1) : pbuf;
                    if (dynsec_is_gfx_lib_name(base) &&
                        strstr(out->loaded_gfx_prxs, base) == NULL) {
                        const size_t cur_len = strlen(out->loaded_gfx_prxs);
                        const size_t add_len = strlen(base);
                        if (cur_len + add_len + 2u < sizeof(out->loaded_gfx_prxs)) {
                            if (cur_len > 0u) {
                                out->loaded_gfx_prxs[cur_len] = ',';
                                memcpy(out->loaded_gfx_prxs + cur_len + 1u, base, add_len + 1u);
                            } else {
                                memcpy(out->loaded_gfx_prxs, base, add_len + 1u);
                            }
                        }
                    }
                }
            }
            /* Validate canonical user-space bounds before accepting main game eboot (handle == 0) */
            if (!found_eboot &&
                o.mapbase >= 0x400000UL && o.mapbase < 0x0000800000000000UL &&
                o.mapsize >= 0x10000UL && o.mapsize <= 0x80000000UL &&
                (o.handle == 0UL || o.mapbase == 0x400000UL ||
                 (n == 0 && o.mapsize >= 0x100000UL))) {
                uint64_t span  = (uint64_t)o.mapsize;
                uint64_t db    = 0u;
                uint64_t dsz   = 0u;
                uint64_t pg    = 0u;
                uint64_t pg_sz = 0u;
                if (o.database != 0UL && o.datasize > 0UL && o.datasize <= 0x80000000UL) {
                    uint64_t cand_db = 0u;
                    if (o.database >= o.mapbase && o.database < 0x0000800000000000UL) {
                        cand_db = (uint64_t)o.database;
                    } else if ((uint64_t)o.database < span) {
                        cand_db = (uint64_t)o.mapbase + (uint64_t)o.database;
                    }
                    if (cand_db >= (uint64_t)o.mapbase) {
                        const uint64_t data_end = cand_db + (uint64_t)o.datasize;
                        db  = cand_db;
                        dsz = (uint64_t)o.datasize;
                        if (data_end > (uint64_t)o.mapbase &&
                            (data_end - (uint64_t)o.mapbase) > span &&
                            (data_end - (uint64_t)o.mapbase) <= UINT64_C(0x80000000)) {
                            span = data_end - (uint64_t)o.mapbase;
                        }
                    }
                }
                out->eboot_base = (uint64_t)o.mapbase;
                out->eboot_size = span;
                out->text_size  = (o.textsize > 0UL && (uint64_t)o.textsize <= span)
                                      ? (uint64_t)o.textsize
                                      : 0u;
                /* Discover RW .data bounds + RELRO-invariant PT_LOAD[1] base BEFORE dynsec parsing
                 * so PT_LOAD[1]-relative r_offset/DT_PLTGOT values on FW 13.xx relocate cleanly
                 * even after ld-elf applies PT_GNU_RELRO (mprotect PROT_READ)! */
                {
                    const uint64_t img_end = (uint64_t)o.mapbase + span;
                    /* PT_LOAD[0].p_vaddr on PS5 PIE/ET_SCE_DYNEXEC is 0x0 (or 0x400000 for ET_EXEC).
                     * Reject shifted FW 13.60 dynlib_obj.vaddrbase values (e.g. 0xa4dc000 inside
                     * .rodata on PPSA34579) that would otherwise shift every dynsec r_offset into .text! */
                    uint64_t vb =
                        (o.vaddrbase == 0UL || o.vaddrbase == o.mapbase || o.vaddrbase == 0x400000UL)
                            ? (uint64_t)o.vaddrbase
                            : 0u;
                    uint64_t rw_base       = db;
                    uint64_t rw_size       = dsz;
                    uint64_t pt_load1_base = 0u;
                    uint64_t pt_load1_size = dsz;
                    uint64_t relro_end     = 0u;
                    uint64_t eh_end        = 0u;
                    uint64_t eff_text_size = out->text_size;
                    uint8_t  scratch[4096];

                    if (o.eh_frame && o.eh_frame_size > 0UL && (uint64_t)o.eh_frame_size <= span &&
                        o.eh_frame >= o.mapbase &&
                        (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size <= img_end) {
                        eh_end = (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size;
                        if (eh_end - (uint64_t)o.mapbase > eff_text_size) {
                            eff_text_size = eh_end - (uint64_t)o.mapbase;
                        }
                    }
                    if (rw_base == 0u) {
                        ps5_discover_rw_data_bounds(pid, (uint64_t)o.mapbase, span,
                                                    eff_text_size, &rw_base, &rw_size);
                    }
                    {
                        const uint64_t fixed = opti_hfw12_data_base(
                            g_opti_hfw12_want, (uint64_t)o.mapbase, rw_base);
                        if (fixed != rw_base && fixed < (uint64_t)o.mapbase + span) {
                            opti_core_logf((uint8_t)OPTI_LOG_INFO, "hfw12",
                                           "data start corrected %llx -> %llx",
                                           (unsigned long long)rw_base,
                                           (unsigned long long)fixed);
                            rw_base = fixed;
                            rw_size = (uint64_t)o.mapbase + span - fixed;
                        }
                    }
                    /* Always check ELF PT_LOAD[0]/PT_LOAD[1] + PT_GNU_RELRO first (even if o.database was post-RELRO!) */
                    if (opti_proc_mem_read(pid, (uint64_t)o.mapbase, scratch, sizeof(scratch)) == 0) {
                        /* Prefer authoritative PT_LOAD[0].p_vaddr when ELF header is readable */
                        if (scratch[0] == 0x7Fu && scratch[1] == 'E' &&
                            scratch[2] == 'L' && scratch[3] == 'F' &&
                            scratch[4] == 2u && scratch[5] == 1u) {
                            uint64_t e_phoff     = 0u;
                            uint16_t e_phentsize = 0u;
                            uint16_t e_phnum     = 0u;
                            memcpy(&e_phoff, scratch + 32u, sizeof(e_phoff));
                            memcpy(&e_phentsize, scratch + 54u, sizeof(e_phentsize));
                            memcpy(&e_phnum, scratch + 56u, sizeof(e_phnum));
                            if (e_phentsize == 56u && e_phnum > 0u && e_phoff < sizeof(scratch)) {
                                uint16_t pi;
                                if (e_phnum > 64u) {
                                    e_phnum = 64u;
                                }
                                for (pi = 0u; pi < e_phnum; ++pi) {
                                    const uint64_t poff  = e_phoff + (uint64_t)pi * 56u;
                                    uint32_t       ptype = 0u;
                                    if (poff + 56u > sizeof(scratch)) {
                                        break;
                                    }
                                    memcpy(&ptype, scratch + poff, sizeof(ptype));
                                    if (ptype == 1u) {
                                        uint64_t pv = 0u;
                                        memcpy(&pv, scratch + poff + 16u, sizeof(pv));
                                        vb = pv;
                                        break;
                                    }
                                }
                            }
                        }
                        {
                            const uint64_t elf_load1 = opti_ps5_find_pt_load1_vaddr(
                                scratch, sizeof(scratch), (uint64_t)o.mapbase, vb, span);
                            if (elf_load1 > (uint64_t)o.mapbase &&
                                (rw_base == 0u || elf_load1 <= rw_base)) {
                                pt_load1_base = elf_load1;
                            }
                        }
                        relro_end = opti_ps5_find_relro_end_vaddr(
                            scratch, sizeof(scratch), (uint64_t)o.mapbase, vb, span);
                    }
                    if ((pt_load1_base == 0u || pt_load1_base == rw_base) &&
                        rw_base > (uint64_t)o.mapbase) {
                        uint64_t min_lo = (uint64_t)o.mapbase;
                        if (eff_text_size > 0u && (uint64_t)o.mapbase + eff_text_size > min_lo) {
                            min_lo = (uint64_t)o.mapbase + eff_text_size;
                        }
                        if (min_lo >= rw_base) {
                            min_lo = (rw_base - (uint64_t)o.mapbase > UINT64_C(0x200000))
                                         ? (rw_base - UINT64_C(0x200000))
                                         : (uint64_t)o.mapbase;
                        }
                        pt_load1_base = ps5_walk_back_relro_base(pid, rw_base, min_lo);
                    }
                    if (pt_load1_base == 0u) {
                        pt_load1_base = rw_base;
                    }
                    if (relro_end == 0u && rw_base > pt_load1_base && rw_base <= img_end) {
                        relro_end = rw_base;
                    }
                    if (pt_load1_base >= (uint64_t)o.mapbase && pt_load1_base < img_end) {
                        pt_load1_size = img_end - pt_load1_base;
                    }

                    /* Validate o.pltgot BEFORE deciding whether to fall back to dynsec! */
                    pg = ps5_relocate_pltgot_validated((uint64_t)o.pltgot, (uint64_t)o.mapbase,
                                                       vb, eff_text_size,
                                                       pt_load1_base, pt_load1_size, span,
                                                       ps5_got_valid_page_cb, &pid,
                                                       allow_direct_got_fallback, NULL);
                    if (pg != 0u && !ps5_is_valid_pltgot_page(pid, pg)) {
                        pg = 0u;
                    }
                    if (pg == 0u && opti_ps5_is_kernel_addr((uint64_t)o.dynsec)) {
                        ps5_discover_pltgot_from_dynsec((uint64_t)o.dynsec, (uint64_t)o.mapbase, vb,
                                                        eff_text_size, pt_load1_base, pt_load1_size,
                                                        span, scratch, sizeof(scratch), &pg, &pg_sz);
                        if (pg != 0u && !ps5_is_valid_pltgot_page(pid, pg)) {
                            pg    = 0u;
                            pg_sz = 0u;
                        }
                    }
                    /* Single-pass universal 14-NID dynsec scanner over BOTH ds.pltrela AND ds.rela
                     * (8 MiB symtab/strtab & 2 MiB reloc caps for huge UE5 eboots; chunked 64 KiB
                     * kernel_copyout + explicit bail logging for diagnostics!). */
                    if (opti_ps5_is_kernel_addr((uint64_t)o.dynsec)) {
                        OptiPs5DynlibDynsec ds;
                        memset(&ds, 0, sizeof(ds));
                        if (kernel_copyout((intptr_t)o.dynsec, &ds, sizeof(ds)) >= 0) {
                            if (opti_ps5_is_kernel_addr((uint64_t)ds.symtab) &&
                                opti_ps5_is_kernel_addr((uint64_t)ds.strtab) &&
                                ds.symtabsize >= 24UL && ds.symtabsize <= UINT64_C(0x800000) &&
                                ds.strtabsize >= 16UL && ds.strtabsize <= UINT64_C(0x800000)) {
                                const size_t plt_sz =
                                    (opti_ps5_is_kernel_addr((uint64_t)ds.pltrela) &&
                                     ds.pltrelasize >= 24UL && ds.pltrelasize <= UINT64_C(0x200000))
                                        ? (size_t)ds.pltrelasize
                                        : 0u;
                                const size_t rel_sz =
                                    (opti_ps5_is_kernel_addr((uint64_t)ds.rela) &&
                                     ds.relasize >= 24UL && ds.relasize <= UINT64_C(0x800000))
                                        ? (size_t)ds.relasize
                                        : 0u;
                                const int plt_present = (ds.pltrelasize > 0UL) ? 1 : 0;
                                const int rel_present = (ds.relasize > 0UL) ? 1 : 0;
                                const size_t dyn_sz =
                                    (opti_ps5_is_kernel_addr((uint64_t)ds.dynamic) &&
                                     ds.dynamicsize >= 16UL && ds.dynamicsize <= OPTI_PS5_DYNSEC_DYN_MAX)
                                        ? (size_t)ds.dynamicsize
                                        : 0u;
                                if (plt_sz > 0u || rel_sz > 0u) {
                                    uint8_t *plt_b = plt_sz ? (uint8_t *)malloc(plt_sz) : NULL;
                                    uint8_t *rel_b = rel_sz ? (uint8_t *)malloc(rel_sz) : NULL;
                                    uint8_t *dyn_b = dyn_sz ? (uint8_t *)malloc(dyn_sz) : NULL;
                                    uint8_t *sym_b = (uint8_t *)malloc((size_t)ds.symtabsize);
                                    char    *str_b = (char *)malloc((size_t)ds.strtabsize);
                                    int      ok_sym = (sym_b &&
                                                       ps5_kernel_copyout_chunked((intptr_t)ds.symtab, sym_b,
                                                                                  (size_t)ds.symtabsize) == 0);
                                    int      ok_str = (ok_sym && str_b &&
                                                       ps5_kernel_copyout_chunked((intptr_t)ds.strtab, str_b,
                                                                                  (size_t)ds.strtabsize) == 0);
                                    int      ok_rd  = (ok_sym && ok_str);
                                    size_t   got_plt = 0u;
                                    size_t   got_rel = 0u;
                                    size_t   got_dyn = 0u;
                                    if (ok_rd && plt_b &&
                                        ps5_kernel_copyout_chunked((intptr_t)ds.pltrela, plt_b, plt_sz) == 0) {
                                        got_plt = plt_sz;
                                    }
                                    if (ok_rd && rel_b &&
                                        ps5_kernel_copyout_chunked((intptr_t)ds.rela, rel_b, rel_sz) == 0) {
                                        got_rel = rel_sz;
                                    }
                                    if (ok_rd && dyn_b &&
                                        ps5_kernel_copyout_chunked((intptr_t)ds.dynamic, dyn_b, dyn_sz) == 0) {
                                        got_dyn = dyn_sz;
                                    }
                                    if (ok_rd && (got_plt > 0u || got_rel > 0u)) {
                                        const int plt_read_ok =
                                            !plt_present || (plt_sz > 0u && got_plt == plt_sz);
                                        const int rel_read_ok =
                                            !rel_present || (rel_sz > 0u && got_rel == rel_sz);
                                        uint32_t hi;
                                        uint32_t raw_found  = 0u;
                                        uint32_t prot_rej   = 0u;
                                        uint32_t kept_found = 0u;
                                        out->dmem_got_map_complete =
                                            (uint8_t)opti_dmem_diet_tables_complete(
                                                1, plt_present, plt_read_ok,
                                                rel_present, rel_read_ok);
                                        (void)opti_ps5_scan_dynsec_nids_checked(
                                            got_plt ? plt_b : NULL, got_plt,
                                            got_rel ? rel_b : NULL, got_rel,
                                            sym_b, (size_t)ds.symtabsize,
                                            str_b, (size_t)ds.strtabsize,
                                            got_dyn ? dyn_b : NULL, got_dyn,
                                            (uint64_t)o.mapbase, vb, eff_text_size,
                                            pt_load1_base, pt_load1_size, span,
                                            ps5_got_valid_page_cb, &pid,
                                            allow_direct_got_fallback,
                                            out->dynsec_got,
                                            out->unmatched_gfx_nids,
                                            OPTI_AUTO_DIAG_MAX_UNMATCHED,
                                            &out->unmatched_count);
                                        for (hi = 0u; hi < OPTI_AUTO_DIAG_MAX_HOOKS; ++hi) {
                                            if (out->dynsec_got[hi] != 0u) {
                                                raw_found++;
                                                if (!ps5_is_valid_pltgot_page(pid, out->dynsec_got[hi])) {
                                                    out->dynsec_got[hi] = 0u;
                                                    prot_rej++;
                                                } else {
                                                    kept_found++;
                                                }
                                            }
                                        }
                                        if (kept_found == 0u) {
                                            const uint8_t *eb    = (got_plt >= 24u) ? plt_b : ((got_rel >= 24u) ? rel_b : NULL);
                                            uint64_t       e0off = 0u;
                                            uint64_t       e0inf = 0u;
                                            uint32_t       e0ty  = 0u;
                                            uint32_t       e0sym = 0u;
                                            char           e0s[25];
                                            memset(e0s, 0, sizeof(e0s));
                                            if (eb) {
                                                memcpy(&e0off, eb, sizeof(e0off));
                                                memcpy(&e0inf, eb + 8u, sizeof(e0inf));
                                                e0ty  = (uint32_t)(e0inf & 0xFFFFFFFFu);
                                                e0sym = (uint32_t)(e0inf >> 32);
                                                if ((size_t)e0sym * 24u + 24u <= (size_t)ds.symtabsize) {
                                                    uint32_t stn = 0u;
                                                    memcpy(&stn, sym_b + (size_t)e0sym * 24u, sizeof(stn));
                                                    if ((size_t)stn < (size_t)ds.strtabsize) {
                                                        const char  *sp  = str_b + stn;
                                                        const size_t rem = (size_t)ds.strtabsize - (size_t)stn;
                                                        size_t       k   = 0u;
                                                        while (k < 24u && k < rem && sp[k] != '\0') {
                                                            e0s[k] = sp[k];
                                                            k++;
                                                        }
                                                    }
                                                }
                                            }
                                            opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                                           "dynsec bail: raw=%u kept=0 prot_rej=%u plt=%zu rel=%zu vb=%#llx tx=%#llx rw=%#llx load1=%#llx e0=(off=%#llx ty=%u sym=%u '%.24s')",
                                                           (unsigned)raw_found, (unsigned)prot_rej,
                                                           got_plt, got_rel,
                                                           (unsigned long long)vb,
                                                           (unsigned long long)eff_text_size,
                                                           (unsigned long long)rw_base,
                                                           (unsigned long long)pt_load1_base,
                                                           (unsigned long long)e0off,
                                                           (unsigned)e0ty, (unsigned)e0sym, e0s);
                                        }
                                        out->has_dynsec_got_map   = (kept_found > 0u) ? 1u : 0u;
                                        out->set_flip_rate_got_va = out->dynsec_got[OPTI_DYNHOOK_SET_FLIP_RATE];

                                        /* Also locate libkernel Direct Memory GOT slots and VideoOut ConfigureOutput
                                         * directly (lazy or eager) without truncation by unmatched_gfx_nids[48]. */
                                        {
                                            static const char *const k_extra_nids[6] = {
                                                "pO96TwzOm5E", /* sceKernelGetDirectMemorySize */
                                                "C0f7TJcbfac", /* sceKernelAvailableDirectMemorySize */
                                                "rTXw65xmLIA", /* sceKernelAllocateDirectMemory */
                                                "B+vc2AO2Zrc", /* sceKernelAllocateMainDirectMemory */
                                                "L-Q3LEjIbgA", /* sceKernelMapDirectMemory */
                                                "w0hLuNarQxY"  /* sceVideoOutConfigureOutput */
                                            };
                                            uint64_t *const k_extra_dst[6] = {
                                                &out->dmem_get_size_got_va,
                                                &out->dmem_avail_got_va,
                                                &out->dmem_alloc_got_va,
                                                &out->dmem_alloc_main_got_va,
                                                &out->dmem_map_got_va,
                                                &out->vo_configure_output_got_va
                                            };
                                            uint32_t di;
                                            for (di = 0u; di < 6u; ++di) {
                                                const uint64_t gva = opti_ps5_find_got_by_nid_checked(
                                                    got_plt ? plt_b : NULL, got_plt,
                                                    got_rel ? rel_b : NULL, got_rel,
                                                    sym_b, (size_t)ds.symtabsize,
                                                    str_b, (size_t)ds.strtabsize,
                                                    k_extra_nids[di],
                                                    (uint64_t)o.mapbase, vb, eff_text_size,
                                                    pt_load1_base, pt_load1_size, span,
                                                    ps5_got_valid_page_cb, &pid,
                                                    allow_direct_got_fallback);
                                                if (gva != 0u) {
                                                    *(k_extra_dst[di]) = gva;
                                                }
                                            }
                                        }
                                    } else {
                                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                                       "dynsec bail: copyout failed (ok_sym=%d ok_str=%d plt=%zu/%zu rel=%zu/%zu sym=%lu str=%lu)",
                                                       ok_sym, ok_str, got_plt, plt_sz, got_rel, rel_sz,
                                                       (unsigned long)ds.symtabsize,
                                                       (unsigned long)ds.strtabsize);
                                    }
                                    free(str_b);
                                    free(sym_b);
                                    free(dyn_b);
                                    free(rel_b);
                                    free(plt_b);
                                } else {
                                    opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                                   "dynsec bail: pltrela=%lu (k=%d) rela=%lu (k=%d) cap=2MiB",
                                                   (unsigned long)ds.pltrelasize,
                                                   opti_ps5_is_kernel_addr((uint64_t)ds.pltrela),
                                                   (unsigned long)ds.relasize,
                                                   opti_ps5_is_kernel_addr((uint64_t)ds.rela));
                                }
                            } else {
                                opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                               "dynsec bail: sym=%lu (k=%d) str=%lu (k=%d) plt=%lu rel=%lu cap=8MiB",
                                               (unsigned long)ds.symtabsize,
                                               opti_ps5_is_kernel_addr((uint64_t)ds.symtab),
                                               (unsigned long)ds.strtabsize,
                                               opti_ps5_is_kernel_addr((uint64_t)ds.strtab),
                                               (unsigned long)ds.pltrelasize,
                                               (unsigned long)ds.relasize);
                            }
                        } else {
                            opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                           "dynsec bail: copyout(o.dynsec=%#llx) failed",
                                           (unsigned long long)o.dynsec);
                        }
                    } else {
                        opti_core_logf((uint8_t)OPTI_LOG_WARN, "autodetect",
                                       "dynsec bail: o.dynsec=%#llx non-kernel/null",
                                       (unsigned long long)o.dynsec);
                    }
                    /* Keep out->data_base at RW boundary (rw_base) so RELRO-prefix fallback
                     * [data_base - 512 KiB .. data_base) in module_inject.c stays 100% intact! */
                    db             = (rw_base != 0u) ? rw_base : pt_load1_base;
                    dsz            = (db >= (uint64_t)o.mapbase && db < img_end) ? (img_end - db) : rw_size;
                    out->relro_end = relro_end;
                }
                out->data_base   = db;
                out->data_size   = dsz;
                out->pltgot      = pg;
                out->pltgot_size = pg_sz;

                /* Prefer tail of .eh_frame (avoids .text padding conflicts with other mods) */
                if (o.eh_frame && o.eh_frame_size >= OPTI_EH_MIN_SIZE &&
                    (uint64_t)o.eh_frame_size <= span &&
                    o.eh_frame >= o.mapbase &&
                    (uint64_t)o.eh_frame + (uint64_t)o.eh_frame_size <= (uint64_t)o.mapbase + span) {
                    const uint64_t ehe  = (uint64_t)(o.eh_frame + o.eh_frame_size);
                    const uint64_t base = (ehe - OPTI_EH_TAIL_KEEP - OPTI_EH_CAVE_SPAN) & ~UINT64_C(0x3F);
                    if (base >= (uint64_t)o.eh_frame) {
                        out->cave_va          = base;
                        out->cave_len         = (size_t)OPTI_EH_CAVE_SPAN;
                        out->cave_is_eh_frame = 1u;
                    }
                }
                /* Fallback: trailing padding at end of .text up to 16 KiB page boundary */
                if (out->cave_va == 0u && out->text_size > 0u) {
                    const uint64_t txt_end = out->eboot_base + out->text_size;
                    const uint64_t pg_end  = (txt_end + OPTI_PS5_PAGE_SIZE - 1u) & ~(OPTI_PS5_PAGE_SIZE - 1u);
                    if (pg_end > txt_end + 0x200u) {
                        const uint64_t cva = (txt_end + 63u) & ~UINT64_C(63);
                        out->cave_va          = cva;
                        out->cave_len         = (size_t)(pg_end - cva);
                        out->cave_is_eh_frame = 0u;
                    }
                }
                found_eboot = 1;
            }
            k = o.next;
        }
        return found_eboot ? 0 : -1;
    }
#else
    (void)pid;
    (void)allow_direct_got_fallback;
    out->eboot_base = 0x400000u;
    out->eboot_size = 0x8000000u;
    return 0;
#endif
}

int opti_cave_discover_ps5(int32_t   pid,
                           uint64_t *eboot_base_out,
                           uint64_t *eboot_size_out,
                           uint64_t *cave_va_out,
                           size_t   *cave_len_out) {
    OptiPs5EbootInfo info;
    if (opti_eboot_discover_ps5(pid, &info, 0) != 0) {
        return -1;
    }
    if (eboot_base_out) *eboot_base_out = info.eboot_base;
    if (eboot_size_out) *eboot_size_out = info.eboot_size;
    if (cave_va_out)    *cave_va_out    = info.cave_va;
    if (cave_len_out)   *cave_len_out   = info.cave_len;
    return 0;
}

int opti_cave_make_exec_ps5(int32_t pid, uint64_t cave_va, size_t cave_len) {
    if (cave_va == 0u || cave_len == 0u) {
        return -1;
    }
#ifdef __PROSPERO__
    {
        uint64_t pg;
        uint64_t end;
        uint64_t cur_pg;

        if (pid <= 0 ||
            (uint64_t)cave_len > UINT64_MAX - (OPTI_PS5_PAGE_SIZE - 1u) ||
            cave_va > UINT64_MAX - (uint64_t)cave_len - (OPTI_PS5_PAGE_SIZE - 1u)) {
            return -1;
        }
        pg  = cave_va & ~(OPTI_PS5_PAGE_SIZE - 1u);
        end = (cave_va + (uint64_t)cave_len + OPTI_PS5_PAGE_SIZE - 1u) &
              ~(OPTI_PS5_PAGE_SIZE - 1u);
        if (end <= pg) {
            return -1;
        }

        /* Verify/elevate EVERY 16 KiB page covering [pg, end) individually so a split VMA
         * can never leave the second page RO while the first page passes a single-call fast-path. */
        for (cur_pg = pg; cur_pg < end; cur_pg += OPTI_PS5_PAGE_SIZE) {
            const int cur = kernel_get_vmem_protection((pid_t)pid, (intptr_t)cur_pg,
                                                       (size_t)OPTI_PS5_PAGE_SIZE);
            int       tries;
            int       page_ok = (cur >= 0 && (cur & 7) == 7);

            for (tries = 0; !page_ok && tries < 15; ++tries) {
                const int rc = kernel_mprotect((pid_t)pid, (intptr_t)cur_pg,
                                               (size_t)OPTI_PS5_PAGE_SIZE,
                                               PROT_READ | PROT_WRITE | PROT_EXEC);
                const int pr = kernel_get_vmem_protection((pid_t)pid, (intptr_t)cur_pg,
                                                          (size_t)OPTI_PS5_PAGE_SIZE);
                if (rc == 0 && pr >= 0 && (pr & 7) == 7) {
                    page_ok = 1;
                    break;
                }
                if (opti_proc_query_state(pid) == OPTI_PROC_GONE) {
                    return -1;
                }
                ps5_sleep_10ms();
            }
            if (!page_ok) {
                return -1;
            }
        }
        return 0;
    }
#else
    (void)pid;
    return 0;
#endif
}
