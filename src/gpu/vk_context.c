/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Mihawk-99 (libps5vk / PS5 Mesa Vulkan driver)
 * Copyright (C) 2026 Swordpdf (ps5-mvfg inline DCB & raw-view extensions)
 * Copyright (C) 2026 windystrife (ps5-vicefx FSR4 compute pipeline patterns)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Pure C11 libps5vk Vulkan 1.1 compute device & resource manager.
 */

#include "vk_context.h"
#include "ps5vk/ps5vk_opti.h"

#include <stdlib.h>
#include <string.h>

#ifdef OPTI_HAVE_PS5VK

#ifdef OPTI_IN_MODULE
extern void opti_module_heap_compile_scope(int delta);
#else
static inline void opti_module_heap_compile_scope(int delta) { (void)delta; }
#endif

/* Defined directly inside libps5vk.ps5.a */
extern PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#if defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
/*
 * Link-time --wrap=sceAgcInit hook (scripts/build_module.sh):
 * libps5vk.ps5.a (ps5vk_device.o) hardcodes sceAgcInit(8) and aborts vkCreateDevice()
 * with VK_ERROR_INITIALIZATION_FAILED (-3) on any non-zero return. On PS5 FW <= 7.61
 * (SDK 7 < 8) or games that already initialized AGC, try descending SDK versions
 * (ver-1 .. 1) and fall back cleanly to 0 while recording the raw rc for diagnostics!
 */
extern int32_t __real_sceAgcInit(uint32_t ver);
static volatile int32_t g_last_agc_init_rc     = 0;
static volatile int     g_host_agc_initialized = 0;
static volatile int     g_agc_init_called      = 0;

__attribute__((used))
int32_t __wrap_sceAgcInit(uint32_t ver);

__attribute__((used))
int32_t __wrap_sceAgcInit(uint32_t ver) {
    int32_t  first_rc;
    uint32_t v;

    /* Never re-initialize or downgrade a PS5 game's already-initialized libSceAgc.sprx
     * (e.g. newer-SDK titles whose AGC state is already live before first flip), and
     * never invoke __real_sceAgcInit() more than once per process. */
    if (__atomic_load_n(&g_host_agc_initialized, __ATOMIC_ACQUIRE) != 0 ||
        __atomic_load_n(&g_agc_init_called, __ATOMIC_ACQUIRE) != 0) {
        __atomic_store_n(&g_last_agc_init_rc, 0, __ATOMIC_RELEASE);
        return 0;
    }
    __atomic_store_n(&g_agc_init_called, 1, __ATOMIC_RELEASE);

    first_rc = __real_sceAgcInit(ver);
    if (first_rc == 0) {
        __atomic_store_n(&g_last_agc_init_rc, 0, __ATOMIC_RELEASE);
        return 0;
    }
    for (v = (ver > 1u) ? (ver - 1u) : 0u; v >= 1u; --v) {
        if (__real_sceAgcInit(v) == 0) {
            __atomic_store_n(&g_last_agc_init_rc, 0, __ATOMIC_RELEASE);
            return 0;
        }
    }
    __atomic_store_n(&g_last_agc_init_rc, first_rc, __ATOMIC_RELEASE);
    return 0;
}
#endif

#ifdef __PROSPERO__
extern int64_t sceKernelGetDirectMemorySize(void) __attribute__((weak));
extern int32_t sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t *) __attribute__((weak));
extern int32_t sceKernelMapDirectMemory(void **, size_t, int, int, int64_t, size_t) __attribute__((weak));
extern int32_t sceKernelMunmap(void *, size_t) __attribute__((weak));
extern int32_t sceKernelReleaseDirectMemory(int64_t, size_t) __attribute__((weak));
extern int32_t sceKernelQueryMemoryProtection(const void *, void **, void **, uint32_t *) __attribute__((weak));
#endif

static int vk_ctx_init_fail(OptiVkContext *ctx, int rc, int32_t vr) {
    const int32_t saved_pool_err = ctx ? ctx->win_pool_err : 0;
    opti_vk_ctx_shutdown(ctx);
    ctx->last_vk_result = vr;
    ctx->win_pool_err   = saved_pool_err;
    return rc;
}

static void vk_win_rsv_release(OptiVkContext *ctx) {
    if (!ctx || ctx->win_rsv_va == 0u || ctx->win_rsv_bytes == 0u) {
        return;
    }
#ifdef __PROSPERO__
    if (sceKernelMunmap) {
        (void)sceKernelMunmap((void *)(uintptr_t)ctx->win_rsv_va,
                              (size_t)ctx->win_rsv_bytes);
    }
#endif
    ctx->win_rsv_va    = 0u;
    ctx->win_rsv_bytes = 0u;
}

static void vk_win_pool_release(OptiVkContext *ctx) {
    if (!ctx || ctx->win_pool_va == NULL) {
        return;
    }
    opti_ps5vk_set_pool(NULL, 0u);
#ifdef __PROSPERO__
    if (sceKernelMunmap && ctx->win_pool_bytes > 0u) {
        (void)sceKernelMunmap(ctx->win_pool_va, (size_t)ctx->win_pool_bytes);
    }
    if (ctx->win_pool_phys >= 0 && sceKernelReleaseDirectMemory && ctx->win_pool_bytes > 0u) {
        (void)sceKernelReleaseDirectMemory(ctx->win_pool_phys, (size_t)ctx->win_pool_bytes);
    }
#endif
    ctx->win_pool_va    = NULL;
    ctx->win_pool_phys  = -1;
    ctx->win_pool_bytes = 0u;
}

#ifdef __PROSPERO__
static uint64_t vk_find_window_hole_step(uint64_t start_va, uint64_t size, uint64_t step) {
    const uint64_t win_lo = UINT64_C(0x200020000); /* Skip page 0 so lo32 != 0 */
    const uint64_t win_hi = UINT64_C(0x300000000);
    uint64_t       cand;
    uint64_t       max_probes;
    uint64_t       probes = 0u;

    if (size == 0u || step == 0u || (step & (step - 1u)) != 0u ||
        size > win_hi - win_lo || start_va > win_hi - size) {
        return 0u;
    }
    cand       = (start_va >= win_lo) ? start_va : win_lo;
    cand       = (cand + (step - 1u)) & ~(step - 1u);
    max_probes = ((win_hi - win_lo) / step) + 2u;

    while (cand <= win_hi - size) {
        uint64_t probe;
        int      blocked = 0;
        for (probe = cand; probe < cand + size; probe += step) {
            void    *ms   = NULL;
            void    *me   = NULL;
            uint32_t prot = 0u;
            if (probes >= max_probes) {
                return 0u;
            }
            probes++;
            if (sceKernelQueryMemoryProtection((const void *)(uintptr_t)probe,
                                               &ms, &me, &prot) == 0) {
                const uint64_t end_u = (uint64_t)(uintptr_t)me;
                if (end_u >= win_hi) {
                    return 0u;
                }
                if (end_u > probe) {
                    cand = (end_u + (step - 1u)) & ~(step - 1u);
                } else {
                    cand = probe + step;
                }
                blocked = 1;
                break;
            }
        }
        if (!blocked) {
            return cand;
        }
    }
    return 0u;
}

static uint64_t vk_find_window_hole(uint64_t start_va, uint64_t size) {
    uint64_t h = vk_find_window_hole_step(start_va, size, UINT64_C(0x000200000));
    if (h != 0u) {
        return h;
    }
    return vk_find_window_hole_step(start_va, size, UINT64_C(0x000020000));
}

/* Encode the blocking VMA's protection & MiB span at 0x2_0020_0000 into perr=0x1PPSSSS */
static int32_t vk_encode_window_full_err(void) {
    void    *ms   = NULL;
    void    *me   = NULL;
    uint32_t prot = 0u;
    if (sceKernelQueryMemoryProtection &&
        sceKernelQueryMemoryProtection((const void *)(uintptr_t)UINT64_C(0x200200000),
                                       &ms, &me, &prot) == 0) {
        const uint64_t ms_u     = (uint64_t)(uintptr_t)ms;
        const uint64_t me_u     = (uint64_t)(uintptr_t)me;
        const uint64_t span_mib = (me_u > ms_u) ? ((me_u - ms_u) >> 20) : 0u;
        const uint32_t span16   = (span_mib > 0xFFFFu) ? 0xFFFFu : (uint32_t)span_mib;
        return (int32_t)(0x10000000u | ((prot & 0xFFu) << 16) | span16);
    }
    return 1;
}

/*
 * Fallback ONLY when standard vkCreateDevice() fails with VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)
 * because the game's unhinted DMEM cursor already moved past 0x2_FFFF_FFFF (e.g. 0x3_xxxx_xxxx).
 * Maps a compact 32->24->16->8->4->2 MiB pool strictly inside [0x2_0002_0000 .. 0x3_0000_0000) and
 * registers it via opti_ps5vk_set_pool(). Prefers WB_ONION (type=0) before display pool (type=12)
 * and falls back from 2 MiB to 128 KiB alignment. Uses ONLY SCE_KERNEL_MAP_FIXED | NO_OVERWRITE
 * (0x90) or advisory hint (0) so an existing game VMA can NEVER be overwritten!
 */
static int vk_win_pool_try_alloc(OptiVkContext *ctx) {
    static const uint64_t k_sizes[6] = {
        UINT64_C(32) << 20,
        UINT64_C(24) << 20,
        UINT64_C(16) << 20,
        UINT64_C(8)  << 20,
        UINT64_C(4)  << 20,
        UINT64_C(2)  << 20
    };
    static const int    k_types[2]     = { 0, 12 };
    static const size_t k_aligns[2]    = { 0x200000u, 0x20000u };
    /* 0x90 = SCE_KERNEL_MAP_FIXED | SCE_KERNEL_MAP_NO_OVERWRITE; 0 = advisory hint (never bare MAP_FIXED) */
    static const int    k_map_flags[2] = { 0x90, 0 };
    int64_t             total;
    uint32_t            si;
    int32_t             last_err = 1;

    if (!ctx || ctx->win_pool_va != NULL) {
        return -1;
    }
    if (!sceKernelGetDirectMemorySize || !sceKernelAllocateDirectMemory ||
        !sceKernelMapDirectMemory || !sceKernelMunmap ||
        !sceKernelReleaseDirectMemory || !sceKernelQueryMemoryProtection) {
        ctx->win_pool_err = -1;
        return -1;
    }
    total = sceKernelGetDirectMemorySize();
    if (total <= 0) {
        ctx->win_pool_err = -2;
        return -1;
    }

    for (si = 0u; si < 6u; ++si) {
        const uint64_t size = k_sizes[si];
        uint64_t       hint;
        int64_t        phys       = -1;
        size_t         used_align = k_aligns[0];
        uint32_t       ai;
        uint32_t       ti;
        uint32_t       attempt;

        if (ctx->vram_budget_bytes > 0u && size > ctx->vram_budget_bytes) {
            continue;
        }
        hint = vk_find_window_hole(UINT64_C(0x200020000), size);
        if (hint == 0u) {
            continue;
        }

        for (ai = 0u; ai < 2u && phys < 0; ++ai) {
            for (ti = 0u; ti < 2u; ++ti) {
                if (sceKernelAllocateDirectMemory(0, total, (size_t)size, k_aligns[ai],
                                                  k_types[ti], &phys) == 0 && phys >= 0) {
                    used_align = k_aligns[ai];
                    break;
                }
                phys = -1;
            }
        }
        if (phys < 0) {
            last_err = 2; /* physical DMEM alloc failed */
            continue;
        }

        for (attempt = 0u; attempt < 8u && hint != 0u; ++attempt) {
            uint32_t fi;
            for (fi = 0u; fi < 2u; ++fi) {
                void   *va  = (void *)(uintptr_t)hint;
                int32_t mrc;
                mrc = sceKernelMapDirectMemory(&va, (size_t)size, 0x33, k_map_flags[fi],
                                               phys, used_align);
                if (mrc == 0 && va != NULL) {
                    const uint64_t va_u = (uint64_t)(uintptr_t)va;
                    if ((va_u >> 32) == UINT64_C(2) &&
                        ((va_u + size - 1u) >> 32) == UINT64_C(2) &&
                        (va_u & UINT64_C(0xFFFFFFFF)) != 0u) {
                        ctx->win_pool_va    = va;
                        ctx->win_pool_phys  = phys;
                        ctx->win_pool_bytes = size;
                        ctx->win_pool_err   = 0;
                        opti_ps5vk_set_pool(va, size);
                        return 0;
                    }
                    (void)sceKernelMunmap(va, (size_t)size);
                    last_err = 3; /* mapped outside address32_hi == 2 */
                } else {
                    last_err = mrc;
                }
            }
            hint = vk_find_window_hole(hint + size, size);
        }

        (void)sceKernelReleaseDirectMemory(phys, (size_t)size);
    }
    if (last_err == 1) {
        last_err = vk_encode_window_full_err();
    }
    ctx->win_pool_err = last_err;
    return -1;
}

/*
 * Commits physical Direct Memory into a pre-reserved PROT_NONE 32-bit VA window
 * ([0x2_0002_0000 .. 0x3_0000_0000)) held from early boot before engines like Remedy
 * Northlight sequentially fill all 4 GiB of address32_hi == 2.
 * Verifies prot == 0 spanning the full reservation BEFORE any SCE_KERNEL_MAP_FIXED so an
 * existing game VMA can NEVER be overwritten.
 */
static int vk_win_pool_try_alloc_reserved(OptiVkContext *ctx) {
    static const uint64_t k_sizes[6] = {
        UINT64_C(32) << 20,
        UINT64_C(24) << 20,
        UINT64_C(16) << 20,
        UINT64_C(8)  << 20,
        UINT64_C(4)  << 20,
        UINT64_C(2)  << 20
    };
    static const int    k_types[2]     = { 0, 12 };
    static const size_t k_aligns[2]    = { 0x200000u, 0x20000u };
    static const int    k_map_flags[2] = { 0x90, 0 };
    uint64_t            rsv_va;
    uint64_t            rsv_bytes;
    void               *ms   = NULL;
    void               *me   = NULL;
    uint32_t            prot = 0u;
    int64_t             total;
    uint32_t            si;
    int32_t             last_err = 1;

    if (!ctx || ctx->win_pool_va != NULL ||
        !opti_vk_win_rsv_is_valid(ctx->win_rsv_va, ctx->win_rsv_bytes)) {
        return -1;
    }
    if (!sceKernelGetDirectMemorySize || !sceKernelAllocateDirectMemory ||
        !sceKernelMapDirectMemory || !sceKernelMunmap ||
        !sceKernelReleaseDirectMemory || !sceKernelQueryMemoryProtection) {
        ctx->win_pool_err = -1;
        return -1;
    }
    rsv_va    = ctx->win_rsv_va;
    rsv_bytes = ctx->win_rsv_bytes;

    /* Mandatory safety gate: confirm our PROT_NONE reservation is still intact */
    if (sceKernelQueryMemoryProtection((const void *)(uintptr_t)rsv_va, &ms, &me, &prot) != 0 ||
        prot != 0u ||
        (uint64_t)(uintptr_t)ms > rsv_va ||
        (uint64_t)(uintptr_t)me < rsv_va + rsv_bytes) {
        ctx->win_rsv_va    = 0u;
        ctx->win_rsv_bytes = 0u;
        return -1;
    }

    total = sceKernelGetDirectMemorySize();
    if (total <= 0) {
        ctx->win_pool_err = -2;
        return -1;
    }

    for (si = 0u; si < 6u; ++si) {
        const uint64_t size = k_sizes[si];
        int64_t        phys = -1;
        size_t         used_align = k_aligns[0];
        uint32_t       ai;
        uint32_t       ti;
        void          *va;
        int32_t        mrc;
        int            rsv_unmapped = 0;

        if (size > rsv_bytes) {
            continue;
        }
        if (ctx->vram_budget_bytes > 0u && size > ctx->vram_budget_bytes) {
            continue;
        }

        for (ai = 0u; ai < 2u && phys < 0; ++ai) {
            for (ti = 0u; ti < 2u; ++ti) {
                if (sceKernelAllocateDirectMemory(0, total, (size_t)size, k_aligns[ai],
                                                  k_types[ti], &phys) == 0 && phys >= 0) {
                    used_align = k_aligns[ai];
                    break;
                }
                phys = -1;
            }
        }
        if (phys < 0) {
            last_err = 2;
            continue;
        }

        /* Attempt 1: Zero-TOCTOU atomic commit into verified PROT_NONE reservation (MAP_FIXED=0x10) */
        va  = (void *)(uintptr_t)rsv_va;
        mrc = sceKernelMapDirectMemory(&va, (size_t)size, 0x33, 0x10, phys, used_align);
        if (mrc == 0 && va != NULL) {
            const uint64_t va_u = (uint64_t)(uintptr_t)va;
            if ((va_u >> 32) == UINT64_C(2) &&
                ((va_u + size - 1u) >> 32) == UINT64_C(2) &&
                (va_u & UINT64_C(0xFFFFFFFF)) != 0u) {
                if (rsv_bytes > size) {
                    (void)sceKernelMunmap((void *)(uintptr_t)(rsv_va + size),
                                          (size_t)(rsv_bytes - size));
                }
                ctx->win_rsv_va     = 0u;
                ctx->win_rsv_bytes  = 0u;
                ctx->win_pool_va    = va;
                ctx->win_pool_phys  = phys;
                ctx->win_pool_bytes = size;
                ctx->win_pool_err   = 0;
                opti_ps5vk_set_pool(va, size);
                return 0;
            }
            (void)sceKernelMunmap(va, (size_t)size);
            last_err = 3;
        } else {
            last_err = mrc;
        }

        /* Attempt 2: Firmware fallback — unmap reservation and immediately map with 0x90 / 0 */
        (void)sceKernelMunmap((void *)(uintptr_t)rsv_va, (size_t)rsv_bytes);
        ctx->win_rsv_va    = 0u;
        ctx->win_rsv_bytes = 0u;
        rsv_unmapped       = 1;
        {
            uint32_t fi;
            for (fi = 0u; fi < 2u; ++fi) {
                va  = (void *)(uintptr_t)rsv_va;
                mrc = sceKernelMapDirectMemory(&va, (size_t)size, 0x33, k_map_flags[fi],
                                               phys, used_align);
                if (mrc == 0 && va != NULL) {
                    const uint64_t va_u = (uint64_t)(uintptr_t)va;
                    if ((va_u >> 32) == UINT64_C(2) &&
                        ((va_u + size - 1u) >> 32) == UINT64_C(2) &&
                        (va_u & UINT64_C(0xFFFFFFFF)) != 0u) {
                        ctx->win_pool_va    = va;
                        ctx->win_pool_phys  = phys;
                        ctx->win_pool_bytes = size;
                        ctx->win_pool_err   = 0;
                        opti_ps5vk_set_pool(va, size);
                        return 0;
                    }
                    (void)sceKernelMunmap(va, (size_t)size);
                    last_err = 3;
                } else {
                    last_err = mrc;
                }
            }
        }

        (void)sceKernelReleaseDirectMemory(phys, (size_t)size);
        if (rsv_unmapped) {
            break;
        }
    }
    ctx->win_pool_err = last_err;
    return -1;
}
#endif

static VkResult vk_try_create_device(OptiVkContext                 *ctx,
                                     const VkDeviceQueueCreateInfo *qci,
                                     void                          *fp16_next,
                                     const char *const             *fp16_exts,
                                     uint32_t                       fp16_ext_count,
                                     uint8_t                        want_fp16_storage,
                                     uint8_t                        want_fp16_arith,
                                     uint8_t                       *got_fp16_storage,
                                     uint8_t                       *got_fp16_arith) {
    VkDeviceCreateInfo dci;
    VkResult           vr;

    memset(&dci, 0, sizeof(dci));
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = fp16_next;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = qci;
    dci.enabledExtensionCount   = fp16_ext_count;
    dci.ppEnabledExtensionNames = fp16_ext_count > 0u ? fp16_exts : NULL;

    ctx->device = VK_NULL_HANDLE;
    vr          = ctx->vkCreateDevice(ctx->phys_dev, &dci, NULL, &ctx->device);
    if (vr == VK_SUCCESS && ctx->device != VK_NULL_HANDLE) {
        *got_fp16_storage = want_fp16_storage;
        *got_fp16_arith   = want_fp16_arith;
        return VK_SUCCESS;
    }

    /* Fail-safe fallback: retry baseline Vulkan 1.1 device without optional FP16 exts
     * (never retry on VK_ERROR_OUT_OF_DEVICE_MEMORY — extensions cannot free VRAM/VA space). */
    *got_fp16_storage = 0u;
    *got_fp16_arith   = 0u;
    if (vr != VK_ERROR_OUT_OF_DEVICE_MEMORY && (fp16_ext_count > 0u || fp16_next != NULL)) {
        memset(&dci, 0, sizeof(dci));
        dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos    = qci;
        ctx->device              = VK_NULL_HANDLE;
        vr                       = ctx->vkCreateDevice(ctx->phys_dev, &dci, NULL, &ctx->device);
        if (vr == VK_SUCCESS && ctx->device != VK_NULL_HANDLE) {
            return VK_SUCCESS;
        }
    }
    ctx->device = VK_NULL_HANDLE;
    return (vr != VK_SUCCESS) ? vr : VK_ERROR_INITIALIZATION_FAILED;
}

static VkDescriptorType to_vk_desc_type(uint32_t kind) {
    switch (kind) {
        case OPTI_VK_BIND_STORAGE_IMAGE:          return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case OPTI_VK_BIND_UNIFORM_BUFFER:         return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case OPTI_VK_BIND_STORAGE_BUFFER:         return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case OPTI_VK_BIND_SAMPLER:                return VK_DESCRIPTOR_TYPE_SAMPLER;
        case OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        default:                                  return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    }
}

static VkFormat to_vk_format(uint32_t fmt) {
    switch (fmt) {
        case OPTI_VK_FMT_RG16F: return VK_FORMAT_R16G16_SFLOAT;
        case OPTI_VK_FMT_R32F:  return VK_FORMAT_R32_SFLOAT;
        case OPTI_VK_FMT_RGBA8: return VK_FORMAT_R8G8B8A8_UNORM;
        case OPTI_VK_FMT_R8UI:  return VK_FORMAT_R8_UINT;
        default:                return VK_FORMAT_R16G16B16A16_SFLOAT;
    }
}

static PFN_vkVoidFunction load_dev_fn(OptiVkContext *ctx, const char *name) {
    PFN_vkVoidFunction fn = NULL;
    if (ctx->vkGetDeviceProcAddr && ctx->device != VK_NULL_HANDLE) {
        fn = ctx->vkGetDeviceProcAddr(ctx->device, name);
    }
    if (!fn && ctx->instance != VK_NULL_HANDLE) {
        fn = vk_icdGetInstanceProcAddr(ctx->instance, name);
    }
    return fn;
}

static uint32_t pick_memory_type(const OptiVkContext *ctx,
                                 uint32_t             type_bits,
                                 int                  need_host_visible) {
    uint32_t i;
    if (need_host_visible) {
        const VkMemoryPropertyFlags best = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (i = 0u; i < ctx->mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0u &&
                (ctx->mem_props.memoryTypes[i].propertyFlags & best) == best) {
                return i;
            }
        }
        for (i = 0u; i < ctx->mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0u &&
                (ctx->mem_props.memoryTypes[i].propertyFlags & pref) == pref) {
                return i;
            }
        }
    } else {
        /* Pure GPU-only buffer/image: prefer DEVICE_LOCAL without HOST_VISIBLE (WC_GARLIC) */
        for (i = 0u; i < ctx->mem_props.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags pf = ctx->mem_props.memoryTypes[i].propertyFlags;
            if ((type_bits & (1u << i)) != 0u &&
                (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u &&
                (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u) {
                return i;
            }
        }
        for (i = 0u; i < ctx->mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0u &&
                (ctx->mem_props.memoryTypes[i].propertyFlags &
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
                return i;
            }
        }
    }
    for (i = 0u; i < ctx->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u) {
            return i;
        }
    }
    return UINT32_MAX;
}

int opti_vk_ctx_init_ex(OptiVkContext *ctx,
                        uint64_t       vram_budget_bytes,
                        uint64_t       rsv_va,
                        uint64_t       rsv_bytes) {
    VkApplicationInfo        ai;
    VkInstanceCreateInfo     ici;
    VkPhysicalDevice         pds[4];
    uint32_t                 pd_count = 4u;
    VkQueueFamilyProperties  qfps[8];
    uint32_t                 qf_count = 8u;
    uint32_t                 qf       = UINT32_MAX;
    uint32_t                 i;
    float                    prio = 1.0f;
    VkDeviceQueueCreateInfo  qci;
    VkCommandPoolCreateInfo  cpci;
    VkSamplerCreateInfo      sci;
    VkResult                 vr = VK_SUCCESS;

    if (!ctx) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->vram_budget_bytes = vram_budget_bytes;
    ctx->queue_family      = UINT32_MAX;
    ctx->win_pool_phys     = -1;
    if (opti_vk_win_rsv_is_valid(rsv_va, rsv_bytes)) {
        ctx->win_rsv_va    = rsv_va;
        ctx->win_rsv_bytes = rsv_bytes;
    }

    ctx->vkCreateInstance = (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(
        VK_NULL_HANDLE, "vkCreateInstance");
    if (!ctx->vkCreateInstance) {
        vk_win_rsv_release(ctx);
        ctx->last_vk_result = (int32_t)VK_ERROR_INITIALIZATION_FAILED;
        return -1;
    }

    memset(&ai, 0, sizeof(ai));
    ai.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "Prism5";
    ai.apiVersion       = VK_API_VERSION_1_1;

    memset(&ici, 0, sizeof(ici));
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;

    vr = ctx->vkCreateInstance(&ici, NULL, &ctx->instance);
    ctx->last_vk_result = (int32_t)vr;
    if (vr != VK_SUCCESS || ctx->instance == VK_NULL_HANDLE) {
        vk_win_rsv_release(ctx);
        return -2;
    }

    ctx->vkDestroyInstance = (PFN_vkDestroyInstance)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkDestroyInstance");
    ctx->vkEnumeratePhysicalDevices = (PFN_vkEnumeratePhysicalDevices)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkEnumeratePhysicalDevices");
    ctx->vkEnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkEnumerateDeviceExtensionProperties");
    ctx->vkGetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceFeatures2");
    if (!ctx->vkGetPhysicalDeviceFeatures2) {
        ctx->vkGetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)
            vk_icdGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceFeatures2KHR");
    }
    ctx->vkGetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    ctx->vkGetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceMemoryProperties");
    ctx->vkCreateDevice = (PFN_vkCreateDevice)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkCreateDevice");
    ctx->vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)
        vk_icdGetInstanceProcAddr(ctx->instance, "vkGetDeviceProcAddr");

    if (!ctx->vkEnumeratePhysicalDevices || !ctx->vkGetPhysicalDeviceQueueFamilyProperties ||
        !ctx->vkGetPhysicalDeviceMemoryProperties || !ctx->vkCreateDevice) {
        return vk_ctx_init_fail(ctx, -3, (int32_t)VK_ERROR_INITIALIZATION_FAILED);
    }

    {
        VkResult r = ctx->vkEnumeratePhysicalDevices(ctx->instance, &pd_count, pds);
        if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || pd_count == 0u) {
            return vk_ctx_init_fail(ctx, -4, (int32_t)r);
        }
    }
    ctx->phys_dev = pds[0];
    ctx->vkGetPhysicalDeviceMemoryProperties(ctx->phys_dev, &ctx->mem_props);
    ctx->vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys_dev, &qf_count, qfps);

    for (i = 0u; i < qf_count; ++i) {
        if ((qfps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0u) {
            qf = i;
            break;
        }
    }
    if (qf == UINT32_MAX) {
        return vk_ctx_init_fail(ctx, -5, (int32_t)VK_ERROR_INITIALIZATION_FAILED);
    }
    ctx->queue_family = qf;

    memset(&qci, 0, sizeof(qci));
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &prio;

    {
        const char                              *enabled_exts[2];
        uint32_t                                 enabled_ext_count = 0u;
        int                                      has_16bit_ext     = 0;
        int                                      has_fp16_ext      = 0;
        uint8_t                                  want_fp16_storage = 0u;
        uint8_t                                  want_fp16_arith   = 0u;
#ifdef VK_KHR_16BIT_STORAGE_EXTENSION_NAME
        VkPhysicalDevice16BitStorageFeatures     q_16store;
        VkPhysicalDevice16BitStorageFeatures     en_16store;
#endif
#ifdef VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME
        VkPhysicalDeviceShaderFloat16Int8FeaturesKHR q_fp16;
        VkPhysicalDeviceShaderFloat16Int8FeaturesKHR en_fp16;
#endif
        VkPhysicalDeviceFeatures2                q_feats2;
        void                                    *dci_next = NULL;

        if (ctx->vkEnumerateDeviceExtensionProperties) {
            uint32_t ext_n = 0u;
            if (ctx->vkEnumerateDeviceExtensionProperties(ctx->phys_dev, NULL, &ext_n, NULL) == VK_SUCCESS &&
                ext_n > 0u) {
                if (ext_n > 512u) {
                    ext_n = 512u;
                }
                {
                    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_n, sizeof(*exts));
                    if (exts) {
                        VkResult er = ctx->vkEnumerateDeviceExtensionProperties(
                            ctx->phys_dev, NULL, &ext_n, exts);
                        if (er == VK_SUCCESS || er == VK_INCOMPLETE) {
                            uint32_t ei;
                            for (ei = 0u; ei < ext_n; ++ei) {
#ifdef VK_KHR_16BIT_STORAGE_EXTENSION_NAME
                                if (strcmp(exts[ei].extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) {
                                    has_16bit_ext = 1;
                                }
#endif
#ifdef VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME
                                if (strcmp(exts[ei].extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
                                    has_fp16_ext = 1;
                                }
#endif
                            }
                        }
                        free(exts);
                    }
                }
            }
        }

        if (ctx->vkGetPhysicalDeviceFeatures2) {
            void *q_next = NULL;
            memset(&q_feats2, 0, sizeof(q_feats2));
            q_feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
#ifdef VK_KHR_16BIT_STORAGE_EXTENSION_NAME
            memset(&q_16store, 0, sizeof(q_16store));
            q_16store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
            q_16store.pNext = q_next;
            q_next          = &q_16store;
#endif
#ifdef VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME
            memset(&q_fp16, 0, sizeof(q_fp16));
            q_fp16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;
            if (has_fp16_ext) {
                q_fp16.pNext = q_next;
                q_next       = &q_fp16;
            }
#endif
            q_feats2.pNext = q_next;
            ctx->vkGetPhysicalDeviceFeatures2(ctx->phys_dev, &q_feats2);

#ifdef VK_KHR_16BIT_STORAGE_EXTENSION_NAME
            memset(&en_16store, 0, sizeof(en_16store));
            en_16store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
            if (q_16store.storageBuffer16BitAccess == VK_TRUE) {
                en_16store.storageBuffer16BitAccess = VK_TRUE;
                en_16store.pNext                    = dci_next;
                dci_next                            = &en_16store;
                if (has_16bit_ext) {
                    enabled_exts[enabled_ext_count++] = VK_KHR_16BIT_STORAGE_EXTENSION_NAME;
                }
                want_fp16_storage = 1u;
            }
#endif
#ifdef VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME
            memset(&en_fp16, 0, sizeof(en_fp16));
            en_fp16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;
            if (has_fp16_ext && (q_fp16.shaderFloat16 == VK_TRUE || q_fp16.shaderInt8 == VK_TRUE)) {
                en_fp16.shaderFloat16             = q_fp16.shaderFloat16;
                en_fp16.shaderInt8                = q_fp16.shaderInt8;
                en_fp16.pNext                     = dci_next;
                dci_next                          = &en_fp16;
                enabled_exts[enabled_ext_count++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
                want_fp16_arith                   = (q_fp16.shaderFloat16 == VK_TRUE) ? 1u : 0u;
            }
#endif
        }

        {
            uint8_t got_fp16_storage = 0u;
            uint8_t got_fp16_arith   = 0u;

#ifdef __PROSPERO__
            /* Pre-flight libps5vk's 32-bit address32_hi == 2 VA window BEFORE calling
             * vkCreateDevice(). When a title (e.g. Remedy Northlight) has already filled
             * [0x2_0002_0000 .. 0x3_0000_0000) with zero >= 2 MiB unmapped holes, commit our
             * early-boot PROT_NONE 32-bit reservation if present; otherwise fail cleanly. */
            if (sceKernelQueryMemoryProtection &&
                vk_find_window_hole(UINT64_C(0x200020000), UINT64_C(2) << 20) == 0u) {
                if (ctx->win_rsv_va == 0u || vk_win_pool_try_alloc_reserved(ctx) != 0) {
                    if (ctx->win_pool_err == 0) {
                        ctx->win_pool_err = vk_encode_window_full_err();
                    }
                    ctx->last_vk_result = (int32_t)VK_ERROR_OUT_OF_DEVICE_MEMORY;
                    return vk_ctx_init_fail(ctx, -6, (int32_t)VK_ERROR_OUT_OF_DEVICE_MEMORY);
                }
            }
#endif
            vr = vk_try_create_device(ctx, &qci, dci_next, enabled_exts, enabled_ext_count,
                                      want_fp16_storage, want_fp16_arith,
                                      &got_fp16_storage, &got_fp16_arith);
#ifdef __PROSPERO__
            if (vr == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
                ((ctx->win_rsv_va != 0u && vk_win_pool_try_alloc_reserved(ctx) == 0) ||
                 vk_win_pool_try_alloc(ctx) == 0)) {
                vr = vk_try_create_device(ctx, &qci, dci_next, enabled_exts, enabled_ext_count,
                                          want_fp16_storage, want_fp16_arith,
                                          &got_fp16_storage, &got_fp16_arith);
            }
#endif
            ctx->last_vk_result = (int32_t)vr;
            if (vr != VK_SUCCESS || ctx->device == VK_NULL_HANDLE) {
                return vk_ctx_init_fail(ctx, -6, (int32_t)vr);
            }
            /* Release unused early-boot 32-bit reservation on normal games immediately */
            vk_win_rsv_release(ctx);
            ctx->fp16_storage_ready = got_fp16_storage;
            ctx->fp16_arith_ready   = got_fp16_arith;
        }
    }

#define LOAD_DEV(fn) ctx->fn = (PFN_##fn)load_dev_fn(ctx, #fn)
    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkDeviceWaitIdle);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkFreeCommandBuffers);
    LOAD_DEV(vkResetCommandBuffer);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateImage);
    LOAD_DEV(vkDestroyImage);
    LOAD_DEV(vkGetImageMemoryRequirements);
    LOAD_DEV(vkBindImageMemory);
    LOAD_DEV(vkCreateImageView);
    LOAD_DEV(vkDestroyImageView);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkCreateSampler);
    LOAD_DEV(vkDestroySampler);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdPushConstants);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdPipelineBarrier);
#undef LOAD_DEV

    if (!ctx->vkCreateCommandPool || !ctx->vkAllocateCommandBuffers ||
        !ctx->vkBeginCommandBuffer || !ctx->vkEndCommandBuffer ||
        !ctx->vkCreateDescriptorPool || !ctx->vkCreateDescriptorSetLayout ||
        !ctx->vkAllocateDescriptorSets || !ctx->vkUpdateDescriptorSets ||
        !ctx->vkCreatePipelineLayout || !ctx->vkCreateShaderModule ||
        !ctx->vkCreateComputePipelines || !ctx->vkCreateImage ||
        !ctx->vkGetImageMemoryRequirements || !ctx->vkBindImageMemory ||
        !ctx->vkCreateImageView || !ctx->vkCreateBuffer ||
        !ctx->vkGetBufferMemoryRequirements || !ctx->vkBindBufferMemory ||
        !ctx->vkAllocateMemory || !ctx->vkMapMemory ||
        !ctx->vkCmdBindPipeline || !ctx->vkCmdBindDescriptorSets ||
        !ctx->vkCmdDispatch || !ctx->vkCmdPipelineBarrier) {
        return vk_ctx_init_fail(ctx, -7, (int32_t)VK_ERROR_INITIALIZATION_FAILED);
    }

    if (ctx->vkGetDeviceQueue) {
        ctx->vkGetDeviceQueue(ctx->device, qf, 0u, &ctx->queue);
    }

    memset(&cpci, 0, sizeof(cpci));
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qf;
    vr = ctx->vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool);
    ctx->last_vk_result = (int32_t)vr;
    if (vr != VK_SUCCESS) {
        return vk_ctx_init_fail(ctx, -8, (int32_t)vr);
    }

    if (ctx->vkCreateSampler) {
        memset(&sci, 0, sizeof(sci));
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        (void)ctx->vkCreateSampler(ctx->device, &sci, NULL, &ctx->linear_sampler);
    }

    ctx->ps5vk_linked = (uint8_t)(opti_ps5vk_available() ? 1u : 0u);
    ctx->ready        = 1u;
    return 0;
}

int opti_vk_ctx_init(OptiVkContext *ctx, uint64_t vram_budget_bytes) {
    return opti_vk_ctx_init_ex(ctx, vram_budget_bytes, 0u, 0u);
}

void opti_vk_ctx_shutdown(OptiVkContext *ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->device != VK_NULL_HANDLE) {
        if (ctx->vkDeviceWaitIdle) {
            (void)ctx->vkDeviceWaitIdle(ctx->device);
        }
        if (ctx->linear_sampler != VK_NULL_HANDLE && ctx->vkDestroySampler) {
            ctx->vkDestroySampler(ctx->device, ctx->linear_sampler, NULL);
        }
        if (ctx->cmd_pool != VK_NULL_HANDLE && ctx->vkDestroyCommandPool) {
            ctx->vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        }
        if (ctx->vkDestroyDevice) {
            ctx->vkDestroyDevice(ctx->device, NULL);
        }
    }
    if (ctx->instance != VK_NULL_HANDLE && ctx->vkDestroyInstance) {
        ctx->vkDestroyInstance(ctx->instance, NULL);
    }
    vk_win_pool_release(ctx);
    vk_win_rsv_release(ctx);
    memset(ctx, 0, sizeof(*ctx));
    ctx->win_pool_phys = -1;
}

int opti_vk_ctx_is_ready(const OptiVkContext *ctx) {
    return (ctx && ctx->ready && ctx->device != VK_NULL_HANDLE) ? 1 : 0;
}

int opti_vk_ctx_fp16_storage_ready(const OptiVkContext *ctx) {
    return (opti_vk_ctx_is_ready(ctx) && ctx->fp16_storage_ready) ? 1 : 0;
}

int opti_vk_ctx_fp16_arith_ready(const OptiVkContext *ctx) {
    return (opti_vk_ctx_is_ready(ctx) && ctx->fp16_arith_ready) ? 1 : 0;
}

int opti_vk_wait_idle(OptiVkContext *ctx) {
    if (!ctx || !ctx->ready) return 1;
    if (ctx->device == VK_NULL_HANDLE || !ctx->vkDeviceWaitIdle) return 0;
    return ctx->vkDeviceWaitIdle(ctx->device) == VK_SUCCESS;
}

void opti_vk_ctx_set_budget(OptiVkContext *ctx, uint64_t vram_budget_bytes) {
    if (ctx) {
        ctx->vram_budget_bytes = vram_budget_bytes;
    }
}

uint64_t opti_vk_ctx_allocated_bytes(const OptiVkContext *ctx) {
    return ctx ? ctx->allocated_bytes : 0u;
}

int32_t opti_vk_ctx_last_vk_result(const OptiVkContext *ctx) {
    return ctx ? ctx->last_vk_result : 0;
}

int32_t opti_vk_ctx_win_pool_err(const OptiVkContext *ctx) {
    return ctx ? ctx->win_pool_err : 0;
}

uint64_t opti_vk_ctx_win_pool_bytes(const OptiVkContext *ctx) {
    return ctx ? ctx->win_pool_bytes : 0u;
}

int opti_vk_create_image_2d(OptiVkContext *ctx,
                            uint32_t       w,
                            uint32_t       h,
                            uint32_t       fmt,
                            int            storage,
                            int            sampled,
                            OptiVkImage   *out) {
    VkImageCreateInfo      ici;
    VkMemoryRequirements   req;
    VkMemoryAllocateInfo   mai;
    VkImageViewCreateInfo  vci;
    uint32_t               mem_idx;
    VkFormat               vk_fmt;

    if (!opti_vk_ctx_is_ready(ctx) || !out || w == 0u || h == 0u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    vk_fmt = to_vk_format(fmt);

    memset(&ici, 0, sizeof(ici));
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = vk_fmt;
    ici.extent.width  = w;
    ici.extent.height = h;
    ici.extent.depth  = 1u;
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        (storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0u) |
                        (sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (ctx->vkCreateImage(ctx->device, &ici, NULL, &out->image) != VK_SUCCESS) {
        return -2;
    }

    memset(&req, 0, sizeof(req));
    ctx->vkGetImageMemoryRequirements(ctx->device, out->image, &req);
    if (ctx->vram_budget_bytes > 0u &&
        ((uint64_t)req.size > ctx->vram_budget_bytes ||
         ctx->allocated_bytes > ctx->vram_budget_bytes - (uint64_t)req.size)) {
        opti_vk_destroy_image(ctx, out);
        return -3; /* Respect Direct Memory VRAM budget */
    }

    mem_idx = pick_memory_type(ctx, req.memoryTypeBits, 0);
    if (mem_idx == UINT32_MAX) {
        opti_vk_destroy_image(ctx, out);
        return -4;
    }

    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (ctx->vkAllocateMemory(ctx->device, &mai, NULL, &out->memory) != VK_SUCCESS ||
        ctx->vkBindImageMemory(ctx->device, out->image, out->memory, 0u) != VK_SUCCESS) {
        opti_vk_destroy_image(ctx, out);
        return -5;
    }

    memset(&vci, 0, sizeof(vci));
    vci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image                           = out->image;
    vci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    vci.format                          = vk_fmt;
    vci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.baseMipLevel   = 0u;
    vci.subresourceRange.levelCount     = 1u;
    vci.subresourceRange.baseArrayLayer = 0u;
    vci.subresourceRange.layerCount     = 1u;

    if (ctx->vkCreateImageView(ctx->device, &vci, NULL, &out->view) != VK_SUCCESS) {
        opti_vk_destroy_image(ctx, out);
        return -6;
    }

    out->width            = w;
    out->height           = h;
    out->format           = fmt;
    out->alloc_bytes      = (uint64_t)req.size;
    ctx->allocated_bytes += (uint64_t)req.size;
    return 0;
}

void opti_vk_destroy_image(OptiVkContext *ctx, OptiVkImage *img) {
    if (!ctx || !img) {
        return;
    }
    if (ctx->device != VK_NULL_HANDLE) {
        if (img->view != VK_NULL_HANDLE && ctx->vkDestroyImageView) {
            ctx->vkDestroyImageView(ctx->device, img->view, NULL);
        }
        if (img->image != VK_NULL_HANDLE && ctx->vkDestroyImage) {
            ctx->vkDestroyImage(ctx->device, img->image, NULL);
        }
        if (img->memory != VK_NULL_HANDLE && ctx->vkFreeMemory) {
            ctx->vkFreeMemory(ctx->device, img->memory, NULL);
        }
    }
    if (ctx->allocated_bytes >= img->alloc_bytes) {
        ctx->allocated_bytes -= img->alloc_bytes;
    } else {
        ctx->allocated_bytes = 0u;
    }
    memset(img, 0, sizeof(*img));
}

int opti_vk_create_buffer_ex(OptiVkContext *ctx,
                             uint64_t       size_bytes,
                             int            as_ubo,
                             int            as_ssbo,
                             int            need_host_visible,
                             OptiVkBuffer  *out) {
    VkBufferCreateInfo   bci;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    uint32_t             mem_idx;

    if (!opti_vk_ctx_is_ready(ctx) || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (size_bytes < 16u) {
        size_bytes = 16u;
    }

    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size  = size_bytes;
    bci.usage = (as_ubo ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT : 0u) |
                (as_ssbo ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0u);
    if (bci.usage == 0u) {
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }

    if (ctx->vkCreateBuffer(ctx->device, &bci, NULL, &out->buffer) != VK_SUCCESS) {
        return -2;
    }

    memset(&req, 0, sizeof(req));
    ctx->vkGetBufferMemoryRequirements(ctx->device, out->buffer, &req);
    if (ctx->vram_budget_bytes > 0u &&
        ((uint64_t)req.size > ctx->vram_budget_bytes ||
         ctx->allocated_bytes > ctx->vram_budget_bytes - (uint64_t)req.size)) {
        opti_vk_destroy_buffer(ctx, out);
        return -3;
    }

    mem_idx = pick_memory_type(ctx, req.memoryTypeBits, need_host_visible);
    if (mem_idx == UINT32_MAX) {
        opti_vk_destroy_buffer(ctx, out);
        return -4;
    }

    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (ctx->vkAllocateMemory(ctx->device, &mai, NULL, &out->memory) != VK_SUCCESS ||
        ctx->vkBindBufferMemory(ctx->device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
        opti_vk_destroy_buffer(ctx, out);
        return -5;
    }

    if (need_host_visible) {
        if (ctx->vkMapMemory(ctx->device, out->memory, 0u, size_bytes, 0u, &out->mapped) != VK_SUCCESS ||
            !out->mapped) {
            opti_vk_destroy_buffer(ctx, out);
            return -5;
        }
        memset(out->mapped, 0, (size_t)size_bytes);
        opti_ps5vk_flush_cache(out->mapped, (size_t)size_bytes);
    }
    out->size_bytes       = size_bytes;
    out->alloc_bytes      = (uint64_t)req.size;
    ctx->allocated_bytes += (uint64_t)req.size;
    return 0;
}

int opti_vk_create_buffer(OptiVkContext *ctx,
                          uint64_t       size_bytes,
                          int            as_ubo,
                          int            as_ssbo,
                          OptiVkBuffer  *out) {
    return opti_vk_create_buffer_ex(ctx, size_bytes, as_ubo, as_ssbo, 1, out);
}

void opti_vk_destroy_buffer(OptiVkContext *ctx, OptiVkBuffer *buf) {
    if (!ctx || !buf) {
        return;
    }
    if (ctx->device != VK_NULL_HANDLE) {
        if (buf->mapped && buf->memory != VK_NULL_HANDLE && ctx->vkUnmapMemory) {
            ctx->vkUnmapMemory(ctx->device, buf->memory);
        }
        if (buf->buffer != VK_NULL_HANDLE && ctx->vkDestroyBuffer) {
            ctx->vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        }
        if (buf->memory != VK_NULL_HANDLE && ctx->vkFreeMemory) {
            ctx->vkFreeMemory(ctx->device, buf->memory, NULL);
        }
    }
    if (ctx->allocated_bytes >= buf->alloc_bytes) {
        ctx->allocated_bytes -= buf->alloc_bytes;
    } else {
        ctx->allocated_bytes = 0u;
    }
    memset(buf, 0, sizeof(*buf));
}

int opti_vk_create_compute_pipe(OptiVkContext           *ctx,
                                const uint32_t          *spv_words,
                                size_t                   word_count,
                                const OptiVkBindingDesc *bindings,
                                uint32_t                 binding_count,
                                uint32_t                 push_const_bytes,
                                OptiVkComputePipe       *out) {
    VkDescriptorSetLayoutBinding   lbs[16];
    VkDescriptorSetLayoutCreateInfo dslci;
    VkPushConstantRange            pcr;
    VkPipelineLayoutCreateInfo     plci;
    VkShaderModuleCreateInfo       smci;
    VkComputePipelineCreateInfo    cpci;
    uint32_t                       i;

    if (!opti_vk_ctx_is_ready(ctx) || !spv_words || word_count == 0u || !out ||
        binding_count > 16u || push_const_bytes > 128u || (push_const_bytes & 3u) != 0u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    memset(lbs, 0, sizeof(lbs));

    for (i = 0u; i < binding_count; ++i) {
        lbs[i].binding         = bindings[i].binding;
        lbs[i].descriptorType  = to_vk_desc_type(bindings[i].kind);
        lbs[i].descriptorCount = 1u;
        lbs[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    memset(&dslci, 0, sizeof(dslci));
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = binding_count;
    dslci.pBindings    = binding_count > 0u ? lbs : NULL;

    if (ctx->vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &out->dsl) != VK_SUCCESS) {
        opti_vk_destroy_compute_pipe(ctx, out);
        return -2;
    }

    memset(&plci, 0, sizeof(plci));
    plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts    = &out->dsl;
    if (push_const_bytes > 0u) {
        memset(&pcr, 0, sizeof(pcr));
        pcr.stageFlags             = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset                 = 0u;
        pcr.size                   = push_const_bytes;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges    = &pcr;
    }

    if (ctx->vkCreatePipelineLayout(ctx->device, &plci, NULL, &out->layout) != VK_SUCCESS) {
        opti_vk_destroy_compute_pipe(ctx, out);
        return -3;
    }

    memset(&smci, 0, sizeof(smci));
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode    = spv_words;

    if (ctx->vkCreateShaderModule(ctx->device, &smci, NULL, &out->shader) != VK_SUCCESS) {
        opti_vk_destroy_compute_pipe(ctx, out);
        return -4;
    }

    memset(&cpci, 0, sizeof(cpci));
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = out->shader;
    cpci.stage.pName  = "main";
    cpci.layout       = out->layout;

    {
        VkResult pipe_res;
        opti_module_heap_compile_scope(1);
        pipe_res = ctx->vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1u, &cpci, NULL, &out->pipeline);
        opti_module_heap_compile_scope(-1);
        if (pipe_res != VK_SUCCESS) {
            opti_vk_destroy_compute_pipe(ctx, out);
            return -5;
        }
    }

    out->push_const_bytes = push_const_bytes;
    out->valid            = 1u;
    return 0;
}

void opti_vk_destroy_compute_pipe(OptiVkContext *ctx, OptiVkComputePipe *pipe) {
    if (!ctx || !pipe) {
        return;
    }
    if (ctx->device != VK_NULL_HANDLE) {
        if (pipe->pipeline != VK_NULL_HANDLE && ctx->vkDestroyPipeline) {
            ctx->vkDestroyPipeline(ctx->device, pipe->pipeline, NULL);
        }
        if (pipe->shader != VK_NULL_HANDLE && ctx->vkDestroyShaderModule) {
            ctx->vkDestroyShaderModule(ctx->device, pipe->shader, NULL);
        }
        if (pipe->layout != VK_NULL_HANDLE && ctx->vkDestroyPipelineLayout) {
            ctx->vkDestroyPipelineLayout(ctx->device, pipe->layout, NULL);
        }
        if (pipe->dsl != VK_NULL_HANDLE && ctx->vkDestroyDescriptorSetLayout) {
            ctx->vkDestroyDescriptorSetLayout(ctx->device, pipe->dsl, NULL);
        }
    }
    memset(pipe, 0, sizeof(*pipe));
}

int opti_vk_create_desc_pool(OptiVkContext *ctx, uint32_t max_sets, uint64_t *pool_out) {
    VkDescriptorPoolSize       sizes[6];
    VkDescriptorPoolCreateInfo dpci;
    VkDescriptorPool           pool = VK_NULL_HANDLE;

    if (!opti_vk_ctx_is_ready(ctx) || !pool_out || max_sets == 0u) {
        return -1;
    }
    sizes[0].type            = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    sizes[0].descriptorCount = max_sets * 8u;
    sizes[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[1].descriptorCount = max_sets * 4u;
    sizes[2].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sizes[2].descriptorCount = max_sets * 2u;
    sizes[3].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[3].descriptorCount = max_sets * 6u;
    sizes[4].type            = VK_DESCRIPTOR_TYPE_SAMPLER;
    sizes[4].descriptorCount = max_sets * 2u;
    sizes[5].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[5].descriptorCount = max_sets * 2u;

    memset(&dpci, 0, sizeof(dpci));
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = max_sets;
    dpci.poolSizeCount = 6u;
    dpci.pPoolSizes    = sizes;

    if (ctx->vkCreateDescriptorPool(ctx->device, &dpci, NULL, &pool) != VK_SUCCESS) {
        return -2;
    }
    *pool_out = (uint64_t)(uintptr_t)pool;
    return 0;
}

void opti_vk_destroy_desc_pool(OptiVkContext *ctx, uint64_t pool) {
    if (ctx && ctx->device != VK_NULL_HANDLE && pool != 0u && ctx->vkDestroyDescriptorPool) {
        ctx->vkDestroyDescriptorPool(ctx->device, (VkDescriptorPool)(uintptr_t)pool, NULL);
    }
}

int opti_vk_alloc_and_update_set(OptiVkContext           *ctx,
                                 uint64_t                 pool,
                                 const OptiVkComputePipe *pipe,
                                 const OptiVkDescWrite   *writes,
                                 uint32_t                 write_count,
                                 uint64_t                *set_out) {
    VkDescriptorSetAllocateInfo dsai;
    VkDescriptorSet             set = VK_NULL_HANDLE;
    VkWriteDescriptorSet        wds[16];
    VkDescriptorImageInfo       ii[16];
    VkDescriptorBufferInfo      bi[16];
    uint32_t                    i;

    if (!opti_vk_ctx_is_ready(ctx) || pool == 0u || !pipe || !pipe->valid ||
        !set_out || write_count > 16u) {
        return -1;
    }

    memset(&dsai, 0, sizeof(dsai));
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = (VkDescriptorPool)(uintptr_t)pool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts        = &pipe->dsl;

    if (ctx->vkAllocateDescriptorSets(ctx->device, &dsai, &set) != VK_SUCCESS ||
        set == VK_NULL_HANDLE) {
        return -2;
    }

    memset(wds, 0, sizeof(wds));
    memset(ii, 0, sizeof(ii));
    memset(bi, 0, sizeof(bi));

    for (i = 0u; i < write_count; ++i) {
        wds[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet          = set;
        wds[i].dstBinding      = writes[i].binding;
        wds[i].descriptorCount = 1u;
        wds[i].descriptorType  = to_vk_desc_type(writes[i].kind);

        if (writes[i].kind == (uint32_t)OPTI_VK_BIND_UNIFORM_BUFFER ||
            writes[i].kind == (uint32_t)OPTI_VK_BIND_STORAGE_BUFFER) {
            if (!writes[i].buf || writes[i].buf->buffer == VK_NULL_HANDLE) {
                return -3;
            }
            bi[i].buffer      = writes[i].buf->buffer;
            bi[i].offset      = writes[i].buf_offset;
            bi[i].range       = writes[i].buf_range > 0u ? writes[i].buf_range : writes[i].buf->size_bytes;
            wds[i].pBufferInfo = &bi[i];
        } else if (writes[i].kind == (uint32_t)OPTI_VK_BIND_SAMPLER) {
            ii[i].sampler     = ctx->linear_sampler;
            ii[i].imageView   = VK_NULL_HANDLE;
            ii[i].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            wds[i].pImageInfo = &ii[i];
        } else if (writes[i].kind == (uint32_t)OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER) {
            if (!writes[i].img || writes[i].img->view == VK_NULL_HANDLE ||
                ctx->linear_sampler == VK_NULL_HANDLE) {
                return -4;
            }
            ii[i].sampler     = ctx->linear_sampler;
            ii[i].imageView   = writes[i].img->view;
            ii[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            wds[i].pImageInfo = &ii[i];
        } else {
            if (!writes[i].img || writes[i].img->view == VK_NULL_HANDLE) {
                return -4;
            }
            ii[i].sampler     = VK_NULL_HANDLE;
            ii[i].imageView   = writes[i].img->view;
            ii[i].imageLayout = (writes[i].kind == (uint32_t)OPTI_VK_BIND_STORAGE_IMAGE)
                                    ? VK_IMAGE_LAYOUT_GENERAL
                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            wds[i].pImageInfo = &ii[i];
        }
    }

    if (write_count > 0u) {
        ctx->vkUpdateDescriptorSets(ctx->device, write_count, wds, 0u, NULL);
    }
    *set_out = (uint64_t)(uintptr_t)set;
    return 0;
}

int opti_vk_alloc_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds_out) {
    VkCommandBufferAllocateInfo cbai;
    VkCommandBuffer             tmp[16];
    uint32_t                    i;

    if (!opti_vk_ctx_is_ready(ctx) || !cmds_out || count == 0u || count > 16u) {
        return -1;
    }
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = ctx->cmd_pool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = count;

    if (ctx->vkAllocateCommandBuffers(ctx->device, &cbai, tmp) != VK_SUCCESS) {
        return -2;
    }
    for (i = 0u; i < count; ++i) {
        cmds_out[i] = (void *)tmp[i];
    }
    return 0;
}

void opti_vk_free_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds) {
    VkCommandBuffer tmp[16];
    uint32_t        i;
    if (!ctx || ctx->device == VK_NULL_HANDLE || ctx->cmd_pool == VK_NULL_HANDLE ||
        !cmds || count == 0u || count > 16u || !ctx->vkFreeCommandBuffers) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        tmp[i] = (VkCommandBuffer)cmds[i];
        cmds[i] = NULL;
    }
    ctx->vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, count, tmp);
}

int opti_vk_cmd_begin(OptiVkContext *ctx, void *cmd) {
    VkCommandBuffer          cb = (VkCommandBuffer)cmd;
    VkCommandBufferBeginInfo bi;
    if (!opti_vk_ctx_is_ready(ctx) || cb == VK_NULL_HANDLE) {
        return -1;
    }
    if (ctx->vkResetCommandBuffer) {
        (void)ctx->vkResetCommandBuffer(cb, 0u);
    }
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return ctx->vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS ? 0 : -2;
}

void opti_vk_cmd_dispatch(OptiVkContext           *ctx,
                          void                    *cmd,
                          const OptiVkComputePipe *pipe,
                          uint64_t                 desc_set,
                          const void              *push_data,
                          uint32_t                 push_bytes,
                          uint32_t                 gx,
                          uint32_t                 gy,
                          uint32_t                 gz) {
    VkCommandBuffer cb  = (VkCommandBuffer)cmd;
    VkDescriptorSet set = (VkDescriptorSet)(uintptr_t)desc_set;
    if (!opti_vk_ctx_is_ready(ctx) || cb == VK_NULL_HANDLE || !pipe || !pipe->valid) {
        return;
    }
    ctx->vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    if (set != VK_NULL_HANDLE) {
        ctx->vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout,
                                     0u, 1u, &set, 0u, NULL);
    }
    if (push_data && push_bytes > 0u && push_bytes <= 128u && (push_bytes & 3u) == 0u &&
        pipe->push_const_bytes >= push_bytes && ctx->vkCmdPushConstants) {
        ctx->vkCmdPushConstants(cb, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                0u, push_bytes, push_data);
    }
    ctx->vkCmdDispatch(cb, gx > 0u ? gx : 1u, gy > 0u ? gy : 1u, gz > 0u ? gz : 1u);
}

void opti_vk_cmd_compute_barrier(OptiVkContext *ctx, void *cmd) {
    VkCommandBuffer cb = (VkCommandBuffer)cmd;
    VkMemoryBarrier mb;
    if (!opti_vk_ctx_is_ready(ctx) || cb == VK_NULL_HANDLE || !ctx->vkCmdPipelineBarrier) {
        return;
    }
    memset(&mb, 0, sizeof(mb));
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx->vkCmdPipelineBarrier(cb,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0u,
                              1u, &mb,
                              0u, NULL,
                              0u, NULL);
}

int opti_vk_cmd_end(OptiVkContext *ctx, void *cmd) {
    VkCommandBuffer cb = (VkCommandBuffer)cmd;
    if (!opti_vk_ctx_is_ready(ctx) || cb == VK_NULL_HANDLE) {
        return -1;
    }
    return ctx->vkEndCommandBuffer(cb) == VK_SUCCESS ? 0 : -2;
}

#else /* !OPTI_HAVE_PS5VK: host unit tests & loader-only builds */

int opti_vk_ctx_init_ex(OptiVkContext *ctx,
                        uint64_t       vram_budget_bytes,
                        uint64_t       rsv_va,
                        uint64_t       rsv_bytes) {
    if (!ctx) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->vram_budget_bytes = vram_budget_bytes;
    ctx->win_pool_phys     = -1;
    if (opti_vk_win_rsv_is_valid(rsv_va, rsv_bytes)) {
        ctx->win_rsv_va    = rsv_va;
        ctx->win_rsv_bytes = rsv_bytes;
    }
    ctx->last_vk_result    = -3; /* VK_ERROR_INITIALIZATION_FAILED (stub) */
    return -1; /* Real libps5vk not linked in this binary */
}

int opti_vk_ctx_init(OptiVkContext *ctx, uint64_t vram_budget_bytes) {
    return opti_vk_ctx_init_ex(ctx, vram_budget_bytes, 0u, 0u);
}

void opti_vk_ctx_shutdown(OptiVkContext *ctx) {
    if (ctx) {
        memset(ctx, 0, sizeof(*ctx));
        ctx->win_pool_phys = -1;
    }
}

int opti_vk_ctx_is_ready(const OptiVkContext *ctx) {
    (void)ctx;
    return 0;
}

int opti_vk_ctx_fp16_storage_ready(const OptiVkContext *ctx) {
    return (ctx && ctx->fp16_storage_ready) ? 1 : 0;
}

int opti_vk_ctx_fp16_arith_ready(const OptiVkContext *ctx) {
    return (ctx && ctx->fp16_arith_ready) ? 1 : 0;
}

void opti_vk_ctx_set_budget(OptiVkContext *ctx, uint64_t vram_budget_bytes) {
    if (ctx) {
        ctx->vram_budget_bytes = vram_budget_bytes;
    }
}

uint64_t opti_vk_ctx_allocated_bytes(const OptiVkContext *ctx) {
    return ctx ? ctx->allocated_bytes : 0u;
}

int32_t opti_vk_ctx_last_vk_result(const OptiVkContext *ctx) {
    return ctx ? ctx->last_vk_result : 0;
}

int32_t opti_vk_ctx_win_pool_err(const OptiVkContext *ctx) {
    return ctx ? ctx->win_pool_err : 0;
}

uint64_t opti_vk_ctx_win_pool_bytes(const OptiVkContext *ctx) {
    return ctx ? ctx->win_pool_bytes : 0u;
}

int opti_vk_create_image_2d(OptiVkContext *ctx, uint32_t w, uint32_t h,
                            uint32_t fmt, int storage, int sampled, OptiVkImage *out) {
    (void)ctx; (void)w; (void)h; (void)fmt; (void)storage; (void)sampled;
    if (out) { memset(out, 0, sizeof(*out)); }
    return -1;
}

void opti_vk_destroy_image(OptiVkContext *ctx, OptiVkImage *img) {
    (void)ctx;
    if (img) { memset(img, 0, sizeof(*img)); }
}

int opti_vk_create_buffer_ex(OptiVkContext *ctx, uint64_t size_bytes,
                             int as_ubo, int as_ssbo, int need_host_visible, OptiVkBuffer *out) {
    (void)ctx; (void)size_bytes; (void)as_ubo; (void)as_ssbo; (void)need_host_visible;
    if (out) { memset(out, 0, sizeof(*out)); }
    return -1;
}

int opti_vk_create_buffer(OptiVkContext *ctx, uint64_t size_bytes,
                          int as_ubo, int as_ssbo, OptiVkBuffer *out) {
    return opti_vk_create_buffer_ex(ctx, size_bytes, as_ubo, as_ssbo, 1, out);
}

void opti_vk_destroy_buffer(OptiVkContext *ctx, OptiVkBuffer *buf) {
    (void)ctx;
    if (buf) { memset(buf, 0, sizeof(*buf)); }
}

int opti_vk_create_compute_pipe(OptiVkContext *ctx, const uint32_t *spv_words, size_t word_count,
                                const OptiVkBindingDesc *bindings, uint32_t binding_count,
                                uint32_t push_const_bytes, OptiVkComputePipe *out) {
    (void)ctx; (void)spv_words; (void)word_count; (void)bindings;
    (void)binding_count; (void)push_const_bytes;
    if (out) { memset(out, 0, sizeof(*out)); }
    return -1;
}

void opti_vk_destroy_compute_pipe(OptiVkContext *ctx, OptiVkComputePipe *pipe) {
    (void)ctx;
    if (pipe) { memset(pipe, 0, sizeof(*pipe)); }
}

int opti_vk_create_desc_pool(OptiVkContext *ctx, uint32_t max_sets, uint64_t *pool_out) {
    (void)ctx; (void)max_sets;
    if (pool_out) { *pool_out = 0u; }
    return -1;
}

void opti_vk_destroy_desc_pool(OptiVkContext *ctx, uint64_t pool) {
    (void)ctx; (void)pool;
}

int opti_vk_alloc_and_update_set(OptiVkContext *ctx, uint64_t pool,
                                 const OptiVkComputePipe *pipe, const OptiVkDescWrite *writes,
                                 uint32_t write_count, uint64_t *set_out) {
    (void)ctx; (void)pool; (void)pipe; (void)writes; (void)write_count;
    if (set_out) { *set_out = 0u; }
    return -1;
}

int opti_vk_alloc_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds_out) {
    (void)ctx; (void)count; (void)cmds_out;
    return -1;
}

void opti_vk_free_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds) {
    (void)ctx; (void)count; (void)cmds;
}

int opti_vk_cmd_begin(OptiVkContext *ctx, void *cmd) {
    (void)ctx; (void)cmd;
    return -1;
}

void opti_vk_cmd_dispatch(OptiVkContext *ctx, void *cmd, const OptiVkComputePipe *pipe,
                          uint64_t desc_set, const void *push_data, uint32_t push_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz) {
    (void)ctx; (void)cmd; (void)pipe; (void)desc_set;
    (void)push_data; (void)push_bytes; (void)gx; (void)gy; (void)gz;
}

void opti_vk_cmd_compute_barrier(OptiVkContext *ctx, void *cmd) {
    (void)ctx; (void)cmd;
}

int opti_vk_cmd_end(OptiVkContext *ctx, void *cmd) {
    (void)ctx; (void)cmd;
    return -1;
}

int opti_vk_wait_idle(OptiVkContext *ctx) {
    return !ctx || !ctx->ready || ctx->host_wait_idle_result == 0;
}

#endif /* OPTI_HAVE_PS5VK */

int opti_vk_win_rsv_is_valid(uint64_t va, uint64_t bytes) {
    if (bytes < (UINT64_C(2) << 20) || bytes > (UINT64_C(64) << 20)) {
        return 0;
    }
    if ((va & UINT64_C(0x1FFFF)) != 0u || (bytes & UINT64_C(0x1FFFF)) != 0u) {
        return 0;
    }
    if (va < UINT64_C(0x200020000) || va >= UINT64_C(0x300000000)) {
        return 0;
    }
    if (bytes > UINT64_C(0x300000000) - va) {
        return 0;
    }
    return 1;
}

int32_t opti_vk_last_agc_init_rc(void) {
#if defined(OPTI_HAVE_PS5VK) && defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    return __atomic_load_n(&g_last_agc_init_rc, __ATOMIC_ACQUIRE);
#else
    return 0;
#endif
}

void opti_vk_set_host_agc_initialized(int already_init) {
#if defined(OPTI_HAVE_PS5VK) && defined(__PROSPERO__) && defined(OPTI_IN_MODULE)
    __atomic_store_n(&g_host_agc_initialized, already_init ? 1 : 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_agc_init_called, 0, __ATOMIC_RELEASE);
#else
    (void)already_init;
#endif
}
