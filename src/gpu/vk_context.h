/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Mihawk-99 (libps5vk / PS5 Mesa Vulkan driver)
 * Copyright (C) 2026 Swordpdf (ps5-mvfg inline DCB & raw-view extensions)
 * Copyright (C) 2026 windystrife (ps5-vicefx FSR4 compute pipeline patterns)
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Pure C11 libps5vk Vulkan 1.1 compute device & resource manager.
 *
 * When OPTI_HAVE_PS5VK=1 (PS5 in-process GPU module build), loads all Vulkan 1.1
 * entry points directly through libps5vk's vk_icdGetInstanceProcAddr, enforces
 * the strict Direct Memory VRAM budget guard before every vkAllocateMemory, and
 * provides lightweight image/buffer/pipeline/descriptor/command-buffer helpers.
 *
 * When OPTI_HAVE_PS5VK is not defined (host unit tests / standalone loader ELF),
 * compiles cleanly to zero-dependency stubs with zero Vulkan header requirements.
 */

#ifndef OPTI_VK_CONTEXT_H
#define OPTI_VK_CONTEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef OPTI_HAVE_PS5VK
#include <vulkan/vulkan.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Descriptor binding kinds matching compute shader layouts */
typedef enum OptiVkBindKind {
    OPTI_VK_BIND_SAMPLED_IMAGE          = 0,
    OPTI_VK_BIND_STORAGE_IMAGE          = 1,
    OPTI_VK_BIND_UNIFORM_BUFFER         = 2,
    OPTI_VK_BIND_STORAGE_BUFFER         = 3,
    OPTI_VK_BIND_SAMPLER                = 4,
    OPTI_VK_BIND_COMBINED_IMAGE_SAMPLER = 5
} OptiVkBindKind;

/* Portable pixel formats supported by PS5 libps5vk compute passes */
typedef enum OptiVkImgFmt {
    OPTI_VK_FMT_RGBA16F = 0,
    OPTI_VK_FMT_RG16F   = 1,
    OPTI_VK_FMT_R32F    = 2,
    OPTI_VK_FMT_RGBA8   = 3,
    OPTI_VK_FMT_R8UI    = 4
} OptiVkImgFmt;

typedef struct OptiVkBindingDesc {
    uint32_t binding;
    uint32_t kind; /* OptiVkBindKind */
} OptiVkBindingDesc;

typedef struct OptiVkImage {
#ifdef OPTI_HAVE_PS5VK
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
#else
    uint64_t       image;
    uint64_t       memory;
    uint64_t       view;
#endif
    uint32_t       width;
    uint32_t       height;
    uint32_t       format;
    uint64_t       alloc_bytes;
} OptiVkImage;

typedef struct OptiVkBuffer {
#ifdef OPTI_HAVE_PS5VK
    VkBuffer       buffer;
    VkDeviceMemory memory;
#else
    uint64_t       buffer;
    uint64_t       memory;
#endif
    void          *mapped;
    uint64_t       size_bytes;
    uint64_t       alloc_bytes;
} OptiVkBuffer;

typedef struct OptiVkComputePipe {
#ifdef OPTI_HAVE_PS5VK
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      layout;
    VkShaderModule        shader;
    VkPipeline            pipeline;
#else
    uint64_t              dsl;
    uint64_t              layout;
    uint64_t              shader;
    uint64_t              pipeline;
#endif
    uint32_t              push_const_bytes;
    uint8_t               valid;
    uint8_t               _pad[3];
} OptiVkComputePipe;

typedef struct OptiVkDescWrite {
    uint32_t            binding;
    uint32_t            kind; /* OptiVkBindKind */
    const OptiVkImage  *img;
    const OptiVkBuffer *buf;
    uint64_t            buf_offset;
    uint64_t            buf_range;
} OptiVkDescWrite;

typedef struct OptiVkContext {
    uint8_t  ready;
    uint8_t  ps5vk_linked;
    uint8_t  fp16_storage_ready; /* 1 = VK_KHR_16bit_storage (storageBuffer16BitAccess) active */
    uint8_t  fp16_arith_ready;   /* 1 = VK_KHR_shader_float16_int8 (shaderFloat16) active */
    uint32_t queue_family;
    uint64_t vram_budget_bytes;
    uint64_t allocated_bytes;
    int32_t  last_vk_result;
    int32_t  win_pool_err;       /* 0 = ok/unused, 1 = no hole, 2 = dmem alloc fail, <0 = map rc */
    void    *win_pool_va;
    int64_t  win_pool_phys;
    uint64_t win_pool_bytes;
    uint64_t win_rsv_va;         /* Pre-reserved PROT_NONE 32-bit VA window from early boot (0 if none) */
    uint64_t win_rsv_bytes;      /* Pre-reserved span in bytes (unmapped once consumed or unused) */

#ifdef OPTI_HAVE_PS5VK
    VkInstance                       instance;
    VkPhysicalDevice                 phys_dev;
    VkDevice                         device;
    VkQueue                          queue;
    VkCommandPool                    cmd_pool;
    VkSampler                        linear_sampler;
    VkPhysicalDeviceMemoryProperties mem_props;

    /* Loaded ICD function pointers (pure C11, zero external loader needed) */
    PFN_vkCreateInstance                           vkCreateInstance;
    PFN_vkDestroyInstance                          vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices                 vkEnumeratePhysicalDevices;
    PFN_vkEnumerateDeviceExtensionProperties       vkEnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceFeatures2               vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties   vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties        vkGetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice                             vkCreateDevice;
    PFN_vkGetDeviceProcAddr                        vkGetDeviceProcAddr;
    PFN_vkDestroyDevice                            vkDestroyDevice;
    PFN_vkGetDeviceQueue                           vkGetDeviceQueue;
    PFN_vkDeviceWaitIdle                           vkDeviceWaitIdle;
    PFN_vkCreateCommandPool                        vkCreateCommandPool;
    PFN_vkDestroyCommandPool                       vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers                   vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers                       vkFreeCommandBuffers;
    PFN_vkResetCommandBuffer                       vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer                       vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer                         vkEndCommandBuffer;
    PFN_vkCreateDescriptorPool                     vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                    vkDestroyDescriptorPool;
    PFN_vkCreateDescriptorSetLayout                vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout               vkDestroyDescriptorSetLayout;
    PFN_vkAllocateDescriptorSets                   vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                     vkUpdateDescriptorSets;
    PFN_vkCreatePipelineLayout                     vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                    vkDestroyPipelineLayout;
    PFN_vkCreateShaderModule                       vkCreateShaderModule;
    PFN_vkDestroyShaderModule                      vkDestroyShaderModule;
    PFN_vkCreateComputePipelines                   vkCreateComputePipelines;
    PFN_vkDestroyPipeline                          vkDestroyPipeline;
    PFN_vkCreateImage                              vkCreateImage;
    PFN_vkDestroyImage                             vkDestroyImage;
    PFN_vkGetImageMemoryRequirements               vkGetImageMemoryRequirements;
    PFN_vkBindImageMemory                          vkBindImageMemory;
    PFN_vkCreateImageView                          vkCreateImageView;
    PFN_vkDestroyImageView                         vkDestroyImageView;
    PFN_vkCreateBuffer                             vkCreateBuffer;
    PFN_vkDestroyBuffer                            vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements              vkGetBufferMemoryRequirements;
    PFN_vkBindBufferMemory                         vkBindBufferMemory;
    PFN_vkAllocateMemory                           vkAllocateMemory;
    PFN_vkFreeMemory                               vkFreeMemory;
    PFN_vkMapMemory                                vkMapMemory;
    PFN_vkUnmapMemory                              vkUnmapMemory;
    PFN_vkCreateSampler                            vkCreateSampler;
    PFN_vkDestroySampler                           vkDestroySampler;
    PFN_vkCmdBindPipeline                          vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                    vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants                         vkCmdPushConstants;
    PFN_vkCmdDispatch                              vkCmdDispatch;
    PFN_vkCmdPipelineBarrier                       vkCmdPipelineBarrier;
#else
    int32_t host_wait_idle_result; /* Host simulation of device wait failures. */
#endif
} OptiVkContext;

int      opti_vk_win_rsv_is_valid(uint64_t va, uint64_t bytes);
int      opti_vk_ctx_init(OptiVkContext *ctx, uint64_t vram_budget_bytes);
int      opti_vk_ctx_init_ex(OptiVkContext *ctx,
                             uint64_t       vram_budget_bytes,
                             uint64_t       rsv_va,
                             uint64_t       rsv_bytes);
void     opti_vk_ctx_shutdown(OptiVkContext *ctx);
int      opti_vk_ctx_is_ready(const OptiVkContext *ctx);
int      opti_vk_ctx_fp16_storage_ready(const OptiVkContext *ctx);
int      opti_vk_ctx_fp16_arith_ready(const OptiVkContext *ctx);
void     opti_vk_ctx_set_budget(OptiVkContext *ctx, uint64_t vram_budget_bytes);
uint64_t opti_vk_ctx_allocated_bytes(const OptiVkContext *ctx);
int32_t  opti_vk_ctx_last_vk_result(const OptiVkContext *ctx);
int32_t  opti_vk_ctx_win_pool_err(const OptiVkContext *ctx);
uint64_t opti_vk_ctx_win_pool_bytes(const OptiVkContext *ctx);
int32_t  opti_vk_last_agc_init_rc(void);
void     opti_vk_set_host_agc_initialized(int already_init);

int      opti_vk_create_image_2d(OptiVkContext *ctx,
                                 uint32_t       w,
                                 uint32_t       h,
                                 uint32_t       fmt,
                                 int            storage,
                                 int            sampled,
                                 OptiVkImage   *out);
void     opti_vk_destroy_image(OptiVkContext *ctx, OptiVkImage *img);

int      opti_vk_create_buffer_ex(OptiVkContext *ctx,
                                  uint64_t       size_bytes,
                                  int            as_ubo,
                                  int            as_ssbo,
                                  int            need_host_visible,
                                  OptiVkBuffer  *out);
int      opti_vk_create_buffer(OptiVkContext *ctx,
                               uint64_t       size_bytes,
                               int            as_ubo,
                               int            as_ssbo,
                               OptiVkBuffer  *out);
void     opti_vk_destroy_buffer(OptiVkContext *ctx, OptiVkBuffer *buf);

int      opti_vk_create_compute_pipe(OptiVkContext           *ctx,
                                     const uint32_t          *spv_words,
                                     size_t                   word_count,
                                     const OptiVkBindingDesc *bindings,
                                     uint32_t                 binding_count,
                                     uint32_t                 push_const_bytes,
                                     OptiVkComputePipe       *out);
void     opti_vk_destroy_compute_pipe(OptiVkContext *ctx, OptiVkComputePipe *pipe);

int      opti_vk_create_desc_pool(OptiVkContext *ctx, uint32_t max_sets, uint64_t *pool_out);
void     opti_vk_destroy_desc_pool(OptiVkContext *ctx, uint64_t pool);
int      opti_vk_alloc_and_update_set(OptiVkContext           *ctx,
                                      uint64_t                 pool,
                                      const OptiVkComputePipe *pipe,
                                      const OptiVkDescWrite   *writes,
                                      uint32_t                 write_count,
                                      uint64_t                *set_out);

int      opti_vk_alloc_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds_out);
void     opti_vk_free_cmd_bufs(OptiVkContext *ctx, uint32_t count, void **cmds);
int      opti_vk_cmd_begin(OptiVkContext *ctx, void *cmd);
void     opti_vk_cmd_dispatch(OptiVkContext           *ctx,
                              void                    *cmd,
                              const OptiVkComputePipe *pipe,
                              uint64_t                 desc_set,
                              const void              *push_data,
                              uint32_t                 push_bytes,
                              uint32_t                 gx,
                              uint32_t                 gy,
                              uint32_t                 gz);
void     opti_vk_cmd_compute_barrier(OptiVkContext *ctx, void *cmd);
int      opti_vk_cmd_end(OptiVkContext *ctx, void *cmd);
int      opti_vk_wait_idle(OptiVkContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* OPTI_VK_CONTEXT_H */
