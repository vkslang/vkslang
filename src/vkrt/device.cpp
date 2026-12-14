#include <vkrt/device.hpp>
#include "profiler.hpp"
#include "vulkan_state.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vkrt {
namespace {

// Maps Vulkan physical device type to DeviceKind.
[[nodiscard]] constexpr DeviceKind to_device_kind(vk::PhysicalDeviceType type) noexcept {
    switch (type) {
        case vk::PhysicalDeviceType::eDiscreteGpu:   return DeviceKind::Discrete;
        case vk::PhysicalDeviceType::eIntegratedGpu:
        case vk::PhysicalDeviceType::eVirtualGpu:    return DeviceKind::Integrated;
        case vk::PhysicalDeviceType::eCpu:           return DeviceKind::Cpu;
        default:                                     return DeviceKind::Other;
    }
}

struct GlobalInstance {
    vk::raii::Context context{};
    vk::raii::Instance instance{nullptr};
    bool ok = false;

    // Creates a single headless Vulkan 1.3 instance shared by all vkrt ComputeDevice instances.
    GlobalInstance() noexcept {
        try {
            const vk::ApplicationInfo app_info{
                .pApplicationName = "vkrt",
                .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
                .pEngineName = "vkrt-compute",
                .engineVersion = VK_MAKE_VERSION(1, 0, 0),
                .apiVersion = VK_API_VERSION_1_3,
            };
            instance = vk::raii::Instance{context, vk::InstanceCreateInfo{.pApplicationInfo = &app_info}};
            ok = true;
        } catch (...) {
            ok = false;
        }
    }
};

// Returns the process-wide Vulkan 1.3 instance Meyer's singleton.
[[nodiscard]] vk::raii::Instance* shared_instance() noexcept {
    static GlobalInstance global{};
    return global.ok ? &global.instance : nullptr;
}

// Blocks the calling thread until a Vulkan timeline semaphore reaches target_val.
void wait_semaphore_value(DeviceImpl& dev, vk::Semaphore sem, std::uint64_t target_val) noexcept {
    if (target_val == 0) return;
    try {
        const vk::SemaphoreWaitInfo wait_info{
            .semaphoreCount = 1,
            .pSemaphores = &sem,
            .pValues = &target_val,
        };
        (void)dev.device.waitSemaphores(wait_info, UINT64_MAX);
    } catch (...) {
    }
}

// Records a compute/transfer memory barrier inside an active command buffer.
void record_transfer_compute_barrier(vk::raii::CommandBuffer& cmd) noexcept {
    const vk::MemoryBarrier2 mem_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
                         vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &mem_barrier});
}

// Records a compute memory barrier (optionally synchronizing subsequent vkCmdDispatchIndirect reads).
void record_compute_barrier(vk::raii::CommandBuffer& cmd, bool include_indirect = false) noexcept {
    vk::PipelineStageFlags2 dst_stage = vk::PipelineStageFlagBits2::eComputeShader;
    vk::AccessFlags2 dst_access = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    if (include_indirect) {
        dst_stage |= vk::PipelineStageFlagBits2::eDrawIndirect;
        dst_access |= vk::AccessFlagBits2::eIndirectCommandRead;
    }
    const vk::MemoryBarrier2 mem_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &mem_barrier});
}

// Ensures the compute command buffer is recording, returning true when this call started a one-shot scope.
[[nodiscard]] bool ensure_recording(DeviceImpl& dev) noexcept {
    if (dev.recording_batch) return false;
    wait_semaphore_value(dev, *dev.compute_timeline, dev.compute_cmd_step[dev.compute_cmd_idx]);
    vk::raii::CommandBuffer& cmd = dev.compute_cmds[dev.compute_cmd_idx];
    cmd.reset();
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    if (dev.profiler) dev.profiler->on_begin_cmd(cmd);
    if (dev.compute_in_flight) {
        const vk::MemoryBarrier2 mem_barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer |
                            vk::PipelineStageFlagBits2::eDrawIndirect,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
                             vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite |
                             vk::AccessFlagBits2::eIndirectCommandRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &mem_barrier});
    }
    dev.recording_batch = true;
    return true;
}

// Submits and waits for one-shot scopes, or records the requested barrier inside an active batch.
void finish_recording(DeviceImpl& dev, bool single_shot, DispatchOpts opts) noexcept {
    if (!single_shot) {
        if (opts.barrier_after || dev.profiler) {
            record_compute_barrier(dev.compute_cmds[dev.compute_cmd_idx], opts.include_indirect);
        }
        return;
    }
    (void)submit_compute_and_wait(dev);
}

// Resolves the on-disk Vulkan pipeline cache path for a physical device (empty if no cache dir exists).
[[nodiscard]] std::string resolve_cache_path(const vk::PhysicalDeviceProperties& props) noexcept {
    try {
        std::filesystem::path dir{};
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
            dir = xdg;
        } else if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
            dir = local;
        } else if (const char* home = std::getenv("HOME"); home && *home) {
            dir = std::filesystem::path{home} / ".cache";
        } else {
            return {};
        }
        dir /= "vkrt";
        const std::string fname = "pcache_" + std::to_string(props.vendorID) + "_" +
                                  std::to_string(props.deviceID) + ".bin";
        return (dir / fname).string();
    } catch (...) {
        return {};
    }
}

// Loads a Vulkan pipeline cache from disk, falling back to an empty in-memory cache on any error.
[[nodiscard]] vk::raii::PipelineCache load_pipeline_cache(const vk::raii::Device& dev,
                                                          const std::string& path) noexcept {
    try {
        std::vector<std::uint8_t> blob{};
        if (!path.empty()) {
            if (std::FILE* fp = std::fopen(path.c_str(), "rb")) {
                if (std::fseek(fp, 0, SEEK_END) == 0) {
                    const long len = std::ftell(fp);
                    if (len > 0 && static_cast<std::size_t>(len) <= (64ULL << 20) &&
                        std::fseek(fp, 0, SEEK_SET) == 0) {
                        blob.resize(static_cast<std::size_t>(len));
                        if (std::fread(blob.data(), 1, blob.size(), fp) != blob.size()) blob.clear();
                    }
                }
                std::fclose(fp);
            }
        }
        if (!blob.empty()) {
            try {
                return vk::raii::PipelineCache{dev, vk::PipelineCacheCreateInfo{
                    .initialDataSize = blob.size(),
                    .pInitialData = blob.data(),
                }};
            } catch (...) {
            }
        }
        return vk::raii::PipelineCache{dev, vk::PipelineCacheCreateInfo{}};
    } catch (...) {
        return vk::raii::PipelineCache{nullptr};
    }
}

// Atomically persists the Vulkan pipeline cache to disk when new pipelines were compiled in this session.
void save_pipeline_cache(DeviceImpl& dev) noexcept {
    if (!dev.pipelines_dirty || dev.cache_path.empty() || *dev.pipeline_cache == vk::PipelineCache{}) return;
    try {
        const std::vector<std::uint8_t> data = dev.pipeline_cache.getData();
        if (data.empty()) return;
        std::error_code ec{};
        const std::filesystem::path target{dev.cache_path};
        std::filesystem::create_directories(target.parent_path(), ec);
        std::filesystem::path tmp = target;
        tmp += "." + std::to_string(reinterpret_cast<std::uintptr_t>(&dev)) + ".tmp";
        if (std::FILE* fp = std::fopen(tmp.string().c_str(), "wb")) {
            const bool ok = std::fwrite(data.data(), 1, data.size(), fp) == data.size();
            std::fclose(fp);
            if (ok) {
                std::filesystem::rename(tmp, target, ec);
                if (!ec) return;
            }
        }
        std::filesystem::remove(tmp, ec);
    } catch (...) {
    }
}

// Compiles a registered PipelineSlot lazily on first dispatch.
[[nodiscard]] const PipelineSlot* ensure_pipeline(DeviceImpl& dev, std::uint32_t slot_idx) noexcept {
    if (slot_idx >= dev.pipelines.size()) return nullptr;
    PipelineSlot& slot = dev.pipelines[slot_idx];
    if (*slot.pipeline != vk::Pipeline{}) return &slot;
    if (slot.compile_failed) return nullptr;

    try {
        slot.shader = vk::raii::ShaderModule{
            dev.device,
            {.codeSize = slot.spirv.size_bytes(), .pCode = slot.spirv.data()},
        };
        const std::uint32_t aligned_bytes = (slot.push_bytes + 3u) & ~3u;
        const vk::PushConstantRange pc_range{
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .offset = 0,
            .size = aligned_bytes,
        };
        slot.layout = vk::raii::PipelineLayout{
            dev.device,
            {.pushConstantRangeCount = aligned_bytes > 0u ? 1u : 0u,
             .pPushConstantRanges = aligned_bytes > 0u ? &pc_range : nullptr},
        };
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{.requiredSubgroupSize = dev.subgroup_size};
        const vk::ComputePipelineCreateInfo pipe_info{
            .stage = {
                .pNext = slot.pin_subgroup ? &req_sg : nullptr,
                .stage = vk::ShaderStageFlagBits::eCompute,
                .module = *slot.shader,
                .pName = "main",
            },
            .layout = *slot.layout,
        };
        const vk::raii::PipelineCache* cache_ptr =
            (*dev.pipeline_cache != vk::PipelineCache{}) ? &dev.pipeline_cache : nullptr;
        slot.pipeline = vk::raii::Pipeline{dev.device, cache_ptr, pipe_info};
        dev.pipelines_dirty = true;
        return &slot;
    } catch (...) {
        slot.compile_failed = true;
        return nullptr;
    }
}

// Ends and submits the active compute command buffer asynchronously, signaling compute_timeline.
[[nodiscard]] std::uint64_t submit_compute_async_impl(DeviceImpl& dev) noexcept {
    if (!dev.recording_batch) return dev.compute_step.load();
    try {
        dev.recording_batch = false;
        vk::raii::CommandBuffer& cmd = dev.compute_cmds[dev.compute_cmd_idx];
        cmd.end();
        const std::uint64_t next_step = dev.compute_step.load() + 1ULL;
        const vk::CommandBufferSubmitInfo cmd_sub{.commandBuffer = *cmd};
        const vk::SemaphoreSubmitInfo wait_sub{
            .semaphore = *dev.transfer_timeline,
            .value = dev.compute_wait_step,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
        };
        const vk::SemaphoreSubmitInfo sig_sub{
            .semaphore = *dev.compute_timeline,
            .value = next_step,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
        };
        const vk::SubmitInfo2 submit{
            .waitSemaphoreInfoCount = dev.compute_wait_step > 0 ? 1u : 0u,
            .pWaitSemaphoreInfos = &wait_sub,
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &cmd_sub,
            .signalSemaphoreInfoCount = 1,
            .pSignalSemaphoreInfos = &sig_sub,
        };
        if (dev.profiler) dev.profiler->on_submit();
        dev.compute_queue.submit2(submit);
        dev.compute_wait_step = 0;
        dev.compute_cmd_step[dev.compute_cmd_idx] = next_step;
        dev.compute_cmd_idx = (dev.compute_cmd_idx + 1u) % DeviceImpl::kComputeCmdCount;
        dev.compute_step.store(next_step);
        dev.compute_in_flight = true;
        return next_step;
    } catch (...) {
        return 0;
    }
}

// Signals transfer_timeline from the host so waiters never hang on empty or failed async transfers.
void signal_transfer_from_host(DeviceImpl& dev, std::uint64_t timeline_step) noexcept {
    try {
        dev.device.signalSemaphore({.semaphore = *dev.transfer_timeline, .value = timeline_step});
    } catch (...) {
    }
    dev.highest_transfer_step.store(timeline_step);
}

// Records and submits one transfer-queue command buffer containing all non-empty copies.
void submit_transfer_batch(DeviceImpl& dev, std::span<const TransferCopy> copies,
                           std::uint64_t next_chunk, std::uint64_t wait_compute_step,
                           std::uint64_t timeline_step) {
    const std::size_t cmd_slot = static_cast<std::size_t>(next_chunk % DeviceImpl::kTransferCmdCount);
    vk::raii::CommandBuffer& xfer_cmd = dev.transfer_cmds[cmd_slot];
    xfer_cmd.reset();
    xfer_cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    for (const TransferCopy& copy : copies) {
        if (copy.src.empty() || copy.dst.empty()) continue;
        const std::size_t len = std::min(copy.src.bytes, copy.dst.bytes);
        const vk::BufferCopy region{.srcOffset = copy.src.offset, .dstOffset = copy.dst.offset, .size = len};
        xfer_cmd.copyBuffer(*copy.src.impl->buffer, *copy.dst.impl->buffer, region);
    }
    xfer_cmd.end();

    const vk::CommandBufferSubmitInfo cmd_sub{.commandBuffer = *xfer_cmd};
    const vk::SemaphoreSubmitInfo wait_comp{
        .semaphore = *dev.compute_timeline,
        .value = wait_compute_step,
        .stageMask = vk::PipelineStageFlagBits2::eAllTransfer,
    };
    const std::array<vk::SemaphoreSubmitInfo, 2> sigs{{
        {.semaphore = *dev.chunk_timeline, .value = next_chunk, .stageMask = vk::PipelineStageFlagBits2::eAllTransfer},
        {.semaphore = *dev.transfer_timeline, .value = timeline_step, .stageMask = vk::PipelineStageFlagBits2::eAllTransfer},
    }};
    const vk::SubmitInfo2 submit{
        .waitSemaphoreInfoCount = (wait_compute_step > 0) ? 1u : 0u,
        .pWaitSemaphoreInfos = &wait_comp,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmd_sub,
        .signalSemaphoreInfoCount = 2u,
        .pSignalSemaphoreInfos = sigs.data(),
    };
    dev.transfer_queue.submit2(submit);
    dev.chunk_step = next_chunk;
}

// Initializes a Vulkan 1.3 physical device with BDA, 8/16-bit storage, scalar layout, and timeline semaphores.
[[nodiscard]] std::unique_ptr<DeviceImpl> init_physical_device(const vk::raii::PhysicalDevice& phys) noexcept {
    try {
        const vk::PhysicalDeviceProperties props = phys.getProperties();
        if (props.apiVersion < VK_API_VERSION_1_3) return nullptr;

        const auto feats = phys.getFeatures2<
            vk::PhysicalDeviceFeatures2,
            vk::PhysicalDeviceVulkan11Features,
            vk::PhysicalDeviceVulkan12Features,
            vk::PhysicalDeviceVulkan13Features>();
        const auto& f10 = feats.get<vk::PhysicalDeviceFeatures2>().features;
        const auto& f11 = feats.get<vk::PhysicalDeviceVulkan11Features>();
        const auto& f12 = feats.get<vk::PhysicalDeviceVulkan12Features>();
        const auto& f13 = feats.get<vk::PhysicalDeviceVulkan13Features>();

        if (!f10.shaderInt64 || !f10.shaderInt16 || !f11.storageBuffer16BitAccess ||
            !f12.storageBuffer8BitAccess || !f12.shaderInt8 || !f12.shaderFloat16 ||
            !f12.bufferDeviceAddress || !f12.timelineSemaphore ||
            !f12.scalarBlockLayout || !f13.synchronization2 || !f13.subgroupSizeControl) {
            return nullptr;
        }

        const auto props13 = phys.getProperties2<
            vk::PhysicalDeviceProperties2, vk::PhysicalDeviceVulkan13Properties>()
            .get<vk::PhysicalDeviceVulkan13Properties>();
        auto supports_sg = [&](std::uint32_t lanes) noexcept {
            return props13.minSubgroupSize <= lanes && props13.maxSubgroupSize >= lanes;
        };
        if (!(props13.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute) ||
            !(supports_sg(32u) || supports_sg(64u))) {
            return nullptr;
        }

        const std::vector<vk::QueueFamilyProperties> qfamilies = phys.getQueueFamilyProperties();
        std::uint32_t compute_fam = UINT32_MAX;
        std::uint32_t transfer_fam = UINT32_MAX;
        // Pin async DMA to a pure TRANSFER queue (never VIDEO_* or OPTICAL_FLOW_NV).
        constexpr vk::QueueFlags kNonPureTransfer =
            vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute |
            vk::QueueFlagBits::eVideoDecodeKHR | vk::QueueFlagBits::eVideoEncodeKHR |
            vk::QueueFlagBits::eOpticalFlowNV;
        for (std::uint32_t idx = 0; idx < qfamilies.size(); ++idx) {
            const vk::QueueFlags flags = qfamilies[idx].queueFlags;
            if ((flags & vk::QueueFlagBits::eCompute) &&
                (compute_fam == UINT32_MAX ||
                 (!(flags & vk::QueueFlagBits::eGraphics) &&
                  (qfamilies[compute_fam].queueFlags & vk::QueueFlagBits::eGraphics)))) {
                compute_fam = idx;
            }
            if ((flags & vk::QueueFlagBits::eTransfer) && !(flags & kNonPureTransfer) && transfer_fam == UINT32_MAX) {
                transfer_fam = idx;
            }
        }
        if (compute_fam == UINT32_MAX) return nullptr;
        if (transfer_fam == UINT32_MAX) transfer_fam = compute_fam;

        auto impl = std::make_unique<DeviceImpl>();
        impl->phys_device = phys;
        impl->device_name = props.deviceName.data();
        impl->kind = to_device_kind(props.deviceType);
        impl->subgroup_size = supports_sg(32u) ? 32u : 64u;
        impl->max_shared_mem = props.limits.maxComputeSharedMemorySize;
        impl->mem_props = phys.getMemoryProperties();
        impl->compute_family = compute_fam;
        impl->transfer_family = transfer_fam;

        bool has_mem_budget = false;
        bool has_coopmat_ext = false;
        for (const vk::ExtensionProperties& ext : phys.enumerateDeviceExtensionProperties()) {
            const std::string_view ext_name{ext.extensionName.data()};
            if (ext_name == VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) has_mem_budget = true;
            else if (ext_name == VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) has_coopmat_ext = true;
        }
        impl->has_mem_budget = has_mem_budget;

        if (has_coopmat_ext && impl->subgroup_size == 32u &&
            f12.shaderFloat16 && f12.vulkanMemoryModel && f12.vulkanMemoryModelDeviceScope) {
            const auto cm_feat = phys.getFeatures2<
                vk::PhysicalDeviceFeatures2,
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>()
                .get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>();
            if (cm_feat.cooperativeMatrix) {
                for (const vk::CooperativeMatrixPropertiesKHR& cm : phys.getCooperativeMatrixPropertiesKHR()) {
                    if (cm.scope != vk::ScopeKHR::eSubgroup ||
                        cm.MSize != 16u || cm.NSize != 16u || cm.KSize != 16u ||
                        cm.AType != vk::ComponentTypeKHR::eFloat16 ||
                        cm.BType != vk::ComponentTypeKHR::eFloat16) {
                        continue;
                    }
                    if (cm.CType == vk::ComponentTypeKHR::eFloat16 && cm.ResultType == vk::ComponentTypeKHR::eFloat16) {
                        impl->has_coopmat = true;
                    }
                    if (cm.CType == vk::ComponentTypeKHR::eFloat32 && cm.ResultType == vk::ComponentTypeKHR::eFloat32) {
                        impl->has_coopmat_fp32 = true;
                    }
                }
            }
        }

        std::uint32_t best_local_heap = UINT32_MAX;
        std::size_t largest_local_heap = 0;
        std::uint32_t best_host_heap = UINT32_MAX;
        std::size_t largest_host_heap = 0;
        for (std::uint32_t h = 0; h < impl->mem_props.memoryHeapCount; ++h) {
            const bool is_local = static_cast<bool>(impl->mem_props.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal);
            const std::size_t h_sz = impl->mem_props.memoryHeaps[h].size;
            if (is_local && h_sz > largest_local_heap) {
                largest_local_heap = h_sz;
                best_local_heap = h;
            } else if (!is_local && h_sz > largest_host_heap) {
                largest_host_heap = h_sz;
                best_host_heap = h;
            }
        }
        impl->usable_vram_bytes = largest_local_heap;
        impl->free_host_bytes = largest_host_heap;
        if (has_mem_budget && best_local_heap != UINT32_MAX) {
            const auto [mp2, budget_ext] = phys.getMemoryProperties2<
                vk::PhysicalDeviceMemoryProperties2,
                vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
            (void)mp2;
            if (budget_ext.heapBudget[best_local_heap] > budget_ext.heapUsage[best_local_heap]) {
                impl->usable_vram_bytes = budget_ext.heapBudget[best_local_heap] - budget_ext.heapUsage[best_local_heap];
            }
            if (best_host_heap != UINT32_MAX &&
                budget_ext.heapBudget[best_host_heap] > budget_ext.heapUsage[best_host_heap]) {
                impl->free_host_bytes = budget_ext.heapBudget[best_host_heap] - budget_ext.heapUsage[best_host_heap];
            }
        }

        const std::array<float, 2> priorities{1.0f, 0.8f};
        std::vector<vk::DeviceQueueCreateInfo> queue_infos;
        const bool two_on_compute = (compute_fam == transfer_fam && qfamilies[compute_fam].queueCount >= 2);
        if (two_on_compute) {
            queue_infos.push_back({.queueFamilyIndex = compute_fam, .queueCount = 2, .pQueuePriorities = priorities.data()});
        } else {
            queue_infos.push_back({.queueFamilyIndex = compute_fam, .queueCount = 1, .pQueuePriorities = priorities.data()});
            if (transfer_fam != compute_fam) {
                queue_infos.push_back({.queueFamilyIndex = transfer_fam, .queueCount = 1, .pQueuePriorities = priorities.data()});
            }
        }

        const bool any_coopmat = impl->has_coopmat || impl->has_coopmat_fp32;
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR req_cm{.cooperativeMatrix = VK_TRUE};
        vk::PhysicalDeviceVulkan13Features req_f13{
            .pNext = any_coopmat ? &req_cm : nullptr,
            .subgroupSizeControl = VK_TRUE,
            .synchronization2 = VK_TRUE,
        };
        vk::PhysicalDeviceVulkan12Features req_f12{
            .pNext = &req_f13,
            .storageBuffer8BitAccess = VK_TRUE,
            .shaderFloat16 = VK_TRUE,
            .shaderInt8 = VK_TRUE,
            .scalarBlockLayout = VK_TRUE,
            .timelineSemaphore = VK_TRUE,
            .bufferDeviceAddress = VK_TRUE,
            .vulkanMemoryModel = any_coopmat ? VK_TRUE : VK_FALSE,
            .vulkanMemoryModelDeviceScope = any_coopmat ? VK_TRUE : VK_FALSE,
        };
        vk::PhysicalDeviceVulkan11Features req_f11{.pNext = &req_f12, .storageBuffer16BitAccess = VK_TRUE};
        vk::PhysicalDeviceFeatures2 req_f2{
            .pNext = &req_f11,
            .features = {.shaderInt64 = VK_TRUE, .shaderInt16 = VK_TRUE},
        };
        std::vector<const char*> enabled_exts;
        if (has_mem_budget) enabled_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (any_coopmat) enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        const vk::DeviceCreateInfo dev_info{
            .pNext = &req_f2,
            .queueCreateInfoCount = static_cast<std::uint32_t>(queue_infos.size()),
            .pQueueCreateInfos = queue_infos.data(),
            .enabledExtensionCount = static_cast<std::uint32_t>(enabled_exts.size()),
            .ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data(),
        };
        impl->device = vk::raii::Device{phys, dev_info};
        impl->compute_queue = vk::raii::Queue{impl->device, compute_fam, 0};
        if (transfer_fam != compute_fam) {
            impl->transfer_queue = vk::raii::Queue{impl->device, transfer_fam, 0};
        } else if (two_on_compute) {
            impl->transfer_queue = vk::raii::Queue{impl->device, compute_fam, 1};
        } else {
            impl->transfer_queue = vk::raii::Queue{impl->device, compute_fam, 0};
            impl->transfer_queue_shared = true;
        }

        impl->compute_pool = vk::raii::CommandPool{
            impl->device,
            {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = compute_fam},
        };
        auto cbufs = vk::raii::CommandBuffers{
            impl->device,
            {.commandPool = *impl->compute_pool, .level = vk::CommandBufferLevel::ePrimary,
             .commandBufferCount = static_cast<std::uint32_t>(DeviceImpl::kComputeCmdCount)},
        };
        for (std::size_t i = 0; i < DeviceImpl::kComputeCmdCount; ++i) impl->compute_cmds[i] = std::move(cbufs[i]);

        impl->transfer_pool = vk::raii::CommandPool{
            impl->device,
            {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = transfer_fam},
        };
        auto tbufs = vk::raii::CommandBuffers{
            impl->device,
            {.commandPool = *impl->transfer_pool, .level = vk::CommandBufferLevel::ePrimary,
             .commandBufferCount = static_cast<std::uint32_t>(DeviceImpl::kTransferCmdCount)},
        };
        for (std::size_t i = 0; i < DeviceImpl::kTransferCmdCount; ++i) impl->transfer_cmds[i] = std::move(tbufs[i]);

        const vk::SemaphoreTypeCreateInfo tl_info{.semaphoreType = vk::SemaphoreType::eTimeline, .initialValue = 0};
        const vk::SemaphoreCreateInfo sem_info{.pNext = &tl_info};
        impl->compute_timeline = vk::raii::Semaphore{impl->device, sem_info};
        impl->transfer_timeline = vk::raii::Semaphore{impl->device, sem_info};
        impl->chunk_timeline = vk::raii::Semaphore{impl->device, sem_info};
        impl->cache_path = resolve_cache_path(props);
        impl->pipeline_cache = load_pipeline_cache(impl->device, impl->cache_path);
        impl->profiler = Profiler::create(*impl);
        return impl;
    } catch (...) {
        return nullptr;
    }
}

} // namespace

// Ends the active compute command buffer, submits it behind any pending transfer, and waits until idle.
bool submit_compute_and_wait(DeviceImpl& dev) noexcept {
    try {
        if (dev.recording_batch && submit_compute_async_impl(dev) == 0) return false;
        if (dev.compute_in_flight) {
            dev.compute_queue.waitIdle();
            dev.compute_in_flight = false;
            if (dev.profiler) dev.profiler->on_wait_idle(dev.device);
        }
        return true;
    } catch (...) {
        return false;
    }
}

// Untyped low-level dispatch hook called by ComputeDevice::launch and launch_indirect.
void dispatch_raw(ComputeDevice& dev, std::uint32_t slot, const ScalarPush& push,
                  Grid grid, BufferSlice indirect_slice, DispatchOpts opts) noexcept {
    DeviceImpl* impl = dev.impl();
    if (!impl || grid.x == 0u || grid.y == 0u || grid.z == 0u) return;
    const PipelineSlot* pipe = ensure_pipeline(*impl, slot);
    if (pipe == nullptr) return;

    const bool single_shot = ensure_recording(*impl);
    vk::raii::CommandBuffer& cmd = impl->compute_cmds[impl->compute_cmd_idx];
    if (impl->profiler) {
        impl->profiler->on_dispatch_begin(cmd, pipe->name, opts.prof.bytes, opts.prof.rows, opts.prof.cols);
    }
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe->pipeline);
    if (push.size > 0u) {
        cmd.pushConstants<std::byte>(*pipe->layout, vk::ShaderStageFlagBits::eCompute, 0,
                                     vk::ArrayProxy<const std::byte>{push.size, push.data.data()});
    }
    if (!indirect_slice.empty()) cmd.dispatchIndirect(*indirect_slice.impl->buffer, indirect_slice.offset);
    else cmd.dispatch(grid.x, grid.y, grid.z);
    if (impl->profiler) impl->profiler->on_dispatch_end(cmd);
    finish_recording(*impl, single_shot, opts);
}

// Destroys the isolated Vulkan device, queues, and compiled shader pipelines.
void ComputeDevice::DeviceDeleter::operator()(DeviceImpl* ptr) const noexcept {
    if (ptr == nullptr) return;
    try { ptr->device.waitIdle(); } catch (...) {}
    save_pipeline_cache(*ptr);
    ptr->default_arena = {};
    ptr->profiler.reset();
    delete ptr;
}

// Takes ownership of an initialized DeviceImpl backend.
ComputeDevice::ComputeDevice(std::unique_ptr<DeviceImpl> impl) noexcept
    : _impl(impl.release()) {}

// Returns the number of physical Vulkan devices visible on this system.
std::uint32_t ComputeDevice::device_count() noexcept {
    vk::raii::Instance* inst = shared_instance();
    if (inst == nullptr) return 0u;
    try {
        vk::raii::PhysicalDevices phys_list{*inst};
        return static_cast<std::uint32_t>(phys_list.size());
    } catch (...) {
        return 0u;
    }
}

// Returns the hardware kind of physical device device_index without creating a logical device.
DeviceKind ComputeDevice::device_kind(std::uint32_t device_index) noexcept {
    vk::raii::Instance* inst = shared_instance();
    if (inst == nullptr) return DeviceKind::Other;
    try {
        vk::raii::PhysicalDevices phys_list{*inst};
        if (device_index >= phys_list.size()) return DeviceKind::Other;
        return to_device_kind(phys_list[device_index].getProperties().deviceType);
    } catch (...) {
        return DeviceKind::Other;
    }
}

// Creates a compute device on the preferred Vulkan 1.3 GPU (discrete preferred, index override optional).
ComputeDevice ComputeDevice::create(std::uint32_t device_index) noexcept {
    vk::raii::Instance* inst = shared_instance();
    if (inst == nullptr) return {};
    try {
        vk::raii::PhysicalDevices phys_list{*inst};
        if (phys_list.empty()) return {};
        if (device_index != UINT32_MAX) {
            if (device_index >= phys_list.size()) return {};
            auto impl = init_physical_device(phys_list[device_index]);
            return impl ? ComputeDevice{std::move(impl)} : ComputeDevice{};
        }
        // Prefer discrete GPUs first, then fall back to any Vulkan 1.3 compute-capable GPU.
        for (int pass = 0; pass < 2; ++pass) {
            for (const vk::raii::PhysicalDevice& phys : phys_list) {
                const bool is_discrete = (phys.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu);
                if ((pass == 0) != is_discrete) continue;
                if (auto impl = init_physical_device(phys)) return ComputeDevice{std::move(impl)};
            }
        }
        return {};
    } catch (...) {
        return {};
    }
}

// Returns the human-readable Vulkan physical device name.
std::string_view ComputeDevice::name() const noexcept {
    return _impl ? std::string_view{_impl->device_name} : std::string_view{};
}

// Returns the hardware classification of this device.
DeviceKind ComputeDevice::kind() const noexcept {
    return _impl ? _impl->kind : DeviceKind::Other;
}

// Returns the pinned compute subgroup size (32 or 64).
std::uint32_t ComputeDevice::subgroup_size() const noexcept {
    return _impl ? _impl->subgroup_size : 0u;
}

// Returns the maximum compute shared memory size in bytes.
std::uint32_t ComputeDevice::max_shared_mem() const noexcept {
    return _impl ? _impl->max_shared_mem : 0u;
}

// Returns true when 16x16x16 FP16->FP16 cooperative matrix ops are supported.
bool ComputeDevice::has_coopmat() const noexcept {
    return _impl && _impl->has_coopmat;
}

// Returns true when 16x16x16 FP16->FP32 cooperative matrix ops are supported.
bool ComputeDevice::has_coopmat_fp32() const noexcept {
    return _impl && _impl->has_coopmat_fp32;
}

// Returns true when VK_EXT_memory_budget provided live heap budgets at device init.
bool ComputeDevice::has_memory_budget() const noexcept {
    return _impl && _impl->has_mem_budget;
}

// Returns true when async transfers run on a separate queue from compute.
bool ComputeDevice::has_dedicated_transfer() const noexcept {
    return _impl && !_impl->transfer_queue_shared;
}

// Returns available device-local VRAM in bytes (from VK_EXT_memory_budget or heap size).
std::size_t ComputeDevice::free_vram() const noexcept {
    return _impl ? _impl->usable_vram_bytes : 0u;
}

// Returns available host-visible heap bytes (from VK_EXT_memory_budget or heap size).
std::size_t ComputeDevice::free_host_ram() const noexcept {
    return _impl ? _impl->free_host_bytes : 0u;
}

// Allocates raw device-local GPU memory with a 64-bit BDA (supports indirect dispatch).
RawBuffer ComputeDevice::alloc_raw(std::size_t byte_len) noexcept {
    if (!_impl || byte_len == 0) return {};
    auto raw = std::make_unique<BufferImpl>();
    std::uint64_t bda = 0;
    const vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer |
                                       vk::BufferUsageFlagBits::eTransferDst |
                                       vk::BufferUsageFlagBits::eTransferSrc |
                                       vk::BufferUsageFlagBits::eIndirectBuffer;
    const vk::MemoryPropertyFlags pref = (!_impl->is_discrete())
        ? (vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent)
        : vk::MemoryPropertyFlags{};
    if (!allocate_raw_buffer(*_impl, byte_len, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, pref, true, *raw, &bda)) {
        return {};
    }
    return RawBuffer{std::move(raw), bda, byte_len};
}

// Allocates raw host-visible pinned RAM with a 64-bit BDA (avoiding VRAM on discrete GPUs).
RawBuffer ComputeDevice::alloc_raw_host(std::size_t byte_len) noexcept {
    if (!_impl || byte_len == 0) return {};
    auto raw = std::make_unique<BufferImpl>();
    std::uint64_t bda = 0;
    const vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer |
                                       vk::BufferUsageFlagBits::eTransferDst |
                                       vk::BufferUsageFlagBits::eTransferSrc;
    const vk::MemoryPropertyFlags req =
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    const vk::MemoryPropertyFlags avoid =
        _impl->is_discrete() ? vk::MemoryPropertyFlagBits::eDeviceLocal : vk::MemoryPropertyFlags{};
    if (!allocate_raw_buffer(*_impl, byte_len, usage, req, vk::MemoryPropertyFlagBits::eHostCached, true, *raw, &bda, avoid)) {
        return {};
    }
    return RawBuffer{std::move(raw), bda, byte_len};
}

// Resolves a SPIR-V kernel in O(1) via the device LUT, registering it on first sight.
std::uint32_t ComputeDevice::resolve_kernel(std::span<const std::uint32_t> spirv,
                                            std::uint32_t push_bytes,
                                            const char* name,
                                            bool pin_subgroup) noexcept {
    if (!_impl || spirv.empty()) return UINT32_MAX;
    const std::uint32_t* key = spirv.data();
    constexpr std::size_t kMask = DeviceImpl::kKernelLutSize - 1u;
    const std::size_t start =
        (static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(key) >> 2u) * 2654435761u) & kMask;

    for (std::size_t probe = 0; probe < DeviceImpl::kKernelLutSize; ++probe) {
        const std::size_t idx = (start + probe) & kMask;
        const std::uint32_t* slot_key = _impl->lut_keys[idx];
        if (slot_key == key) return _impl->lut_slots[idx];
        if (slot_key == nullptr) {
            const auto slot = static_cast<std::uint32_t>(_impl->pipelines.size());
            PipelineSlot entry{};
            entry.spirv = spirv;
            entry.name = name;
            entry.push_bytes = push_bytes;
            entry.pin_subgroup = pin_subgroup;
            _impl->pipelines.push_back(std::move(entry));
            _impl->lut_keys[idx] = key;
            _impl->lut_slots[idx] = slot;
            return slot;
        }
    }

    for (std::size_t i = 0; i < _impl->pipelines.size(); ++i) {
        if (_impl->pipelines[i].spirv.data() == key) return static_cast<std::uint32_t>(i);
    }
    const auto slot = static_cast<std::uint32_t>(_impl->pipelines.size());
    PipelineSlot entry{};
    entry.spirv = spirv;
    entry.name = name;
    entry.push_bytes = push_bytes;
    entry.pin_subgroup = pin_subgroup;
    _impl->pipelines.push_back(std::move(entry));
    return slot;
}

// Ensures pipeline slot is compiled and returns true if pipeline creation succeeded.
bool ComputeDevice::probe_pipeline(std::uint32_t slot) noexcept {
    return _impl && ensure_pipeline(*_impl, slot) != nullptr;
}

// Begins recording subsequent compute dispatches into one command buffer batch.
void ComputeDevice::begin_batch() noexcept {
    if (!_impl || _impl->recording_batch) return;
    (void)ensure_recording(*_impl);
}

// Returns true while a compute command buffer batch is actively recording.
bool ComputeDevice::is_batching() const noexcept {
    return _impl && _impl->recording_batch;
}

// Submits the active compute batch asynchronously without waiting and returns its timeline step.
std::uint64_t ComputeDevice::submit_batch_async() noexcept {
    return _impl ? submit_compute_async_impl(*_impl) : 0ULL;
}

// Submits all recorded compute dispatches to the GPU queue and waits for completion.
void ComputeDevice::flush_batch() noexcept {
    if (!_impl || (!_impl->recording_batch && !_impl->compute_in_flight)) return;
    (void)submit_compute_and_wait(*_impl);
}

// Submits any open batch (synchronously when wait=true) and immediately reopens a fresh batch.
std::uint64_t ComputeDevice::split_batch(bool wait) noexcept {
    if (!_impl) return 0ULL;
    if (!_impl->recording_batch) {
        if (wait && _impl->compute_in_flight) flush_batch();
        return compute_step();
    }
    if (wait) {
        flush_batch();
        begin_batch();
        return compute_step();
    }
    const std::uint64_t step = submit_batch_async();
    begin_batch();
    return step;
}

// Returns the device's lazy default ScratchArena (allocates/grows to at least min_bytes when idle).
ScratchArena& ComputeDevice::default_arena(std::size_t min_bytes) noexcept {
    static ScratchArena kEmptyArena{};
    if (!_impl) return kEmptyArena;
    const std::size_t req = std::max(min_bytes, kDefaultArenaBytes);
    if (_impl->default_arena.capacity() < req && _impl->default_arena.used() == 0u) {
        if (!_impl->default_arena.empty() && (_impl->recording_batch || _impl->compute_in_flight)) {
            flush_batch();
        }
        ScratchArena fresh = alloc_arena(req);
        if (!fresh.empty()) _impl->default_arena = std::move(fresh);
    }
    return _impl->default_arena;
}

// Returns the highest compute timeline step submitted so far on this device.
std::uint64_t ComputeDevice::compute_step() const noexcept {
    return _impl ? _impl->compute_step.load() : 0ULL;
}

// Returns the highest transfer timeline step submitted so far on this device.
std::uint64_t ComputeDevice::transfer_step() const noexcept {
    return _impl ? _impl->highest_transfer_step.load() : 0ULL;
}

// Blocks the calling thread until compute_timeline reaches timeline_step.
void ComputeDevice::wait_compute(std::uint64_t timeline_step) noexcept {
    if (_impl) wait_semaphore_value(*_impl, *_impl->compute_timeline, timeline_step);
}

// Fills a 4-byte-aligned GPU buffer slice with a 32-bit pattern inside the active batch.
void ComputeDevice::fill(BufferSlice dst, std::uint32_t pattern, bool barrier_after) noexcept {
    if (!_impl || dst.empty()) return;
    assert((dst.offset % 4u) == 0u && (dst.bytes % 4u) == 0u && "vkCmdFillBuffer requires 4-byte alignment");
    const bool single_shot = ensure_recording(*_impl);
    vk::raii::CommandBuffer& cmd = _impl->compute_cmds[_impl->compute_cmd_idx];
    cmd.fillBuffer(*dst.impl->buffer, dst.offset, dst.bytes, pattern);
    if (!single_shot) {
        if (barrier_after) record_transfer_compute_barrier(cmd);
        return;
    }
    (void)submit_compute_and_wait(*_impl);
}

// Copies bytes between two GPU buffer slices inside the active batch (or as a one-shot transfer).
void ComputeDevice::copy(BufferSlice src, BufferSlice dst, bool barrier_after, bool barrier_before) noexcept {
    const TransferCopy single{src, dst};
    copy(std::span<const TransferCopy>{&single, 1u}, barrier_after, barrier_before);
}

// Copies multiple GPU buffer slice pairs inside the active batch (or as a one-shot transfer).
void ComputeDevice::copy(std::span<const TransferCopy> copies, bool barrier_after, bool barrier_before) noexcept {
    if (!_impl) return;
    bool any_valid = false;
    for (const TransferCopy& c : copies) {
        if (!c.src.empty() && !c.dst.empty()) {
            any_valid = true;
            break;
        }
    }
    if (!any_valid) return;

    const bool single_shot = ensure_recording(*_impl);
    vk::raii::CommandBuffer& cmd = _impl->compute_cmds[_impl->compute_cmd_idx];
    if (!single_shot && barrier_before) record_transfer_compute_barrier(cmd);

    std::array<vk::BufferCopy, 64> batch_regions{};
    std::uint32_t batch_cnt = 0u;
    vk::Buffer cur_src{};
    vk::Buffer cur_dst{};
    auto flush_regions = [&]() noexcept {
        if (batch_cnt == 0u) return;
        cmd.copyBuffer(cur_src, cur_dst, vk::ArrayProxy<const vk::BufferCopy>{batch_cnt, batch_regions.data()});
        batch_cnt = 0u;
    };

    for (const TransferCopy& c : copies) {
        if (c.src.empty() || c.dst.empty()) continue;
        const vk::Buffer s_buf = *c.src.impl->buffer;
        const vk::Buffer d_buf = *c.dst.impl->buffer;
        if (batch_cnt == batch_regions.size() || (batch_cnt > 0u && (s_buf != cur_src || d_buf != cur_dst))) {
            flush_regions();
        }
        cur_src = s_buf;
        cur_dst = d_buf;
        batch_regions[batch_cnt++] = vk::BufferCopy{
            .srcOffset = c.src.offset,
            .dstOffset = c.dst.offset,
            .size = std::min(c.src.bytes, c.dst.bytes),
        };
    }
    flush_regions();

    if (!single_shot) {
        if (barrier_after) record_transfer_compute_barrier(cmd);
        return;
    }
    (void)submit_compute_and_wait(*_impl);
}

// Submits a batch of async transfer-queue copies signaling timeline_step (waiting on optional compute step).
bool ComputeDevice::transfer_async(std::span<const TransferCopy> copies,
                                   std::uint64_t timeline_step,
                                   std::uint64_t wait_compute_step) noexcept {
    if (!_impl) return false;
    assert(timeline_step > _impl->highest_transfer_step.load() && "Timeline steps must strictly increase");

    bool any_non_empty = false;
    for (const TransferCopy& c : copies) {
        if (c.src.empty() || c.dst.empty()) continue;
        any_non_empty = true;
    }
    if (!any_non_empty) {
        signal_transfer_from_host(*_impl, timeline_step);
        return true;
    }

    try {
        const std::uint64_t next_chunk = _impl->chunk_step + 1ULL;
        if (next_chunk > DeviceImpl::kTransferCmdCount) {
            wait_semaphore_value(*_impl, *_impl->chunk_timeline, next_chunk - DeviceImpl::kTransferCmdCount);
        }
        submit_transfer_batch(*_impl, copies, next_chunk, wait_compute_step, timeline_step);
        _impl->highest_transfer_step.store(timeline_step);
        return true;
    } catch (...) {
        signal_transfer_from_host(*_impl, timeline_step);
        return false;
    }
}

// Blocks the calling thread until transfer_timeline reaches timeline_step.
void ComputeDevice::wait_transfer(std::uint64_t timeline_step) noexcept {
    if (_impl) wait_semaphore_value(*_impl, *_impl->transfer_timeline, timeline_step);
}

// Makes the next compute submission wait on the GPU until timeline_step has completed on the transfer queue.
void ComputeDevice::wait_transfer_on_gpu(std::uint64_t timeline_step) noexcept {
    if (_impl) _impl->compute_wait_step = std::max(_impl->compute_wait_step, timeline_step);
}

} // namespace vkrt
