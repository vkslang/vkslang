#pragma once

#define VULKAN_HPP_NO_CONSTRUCTORS 1
#include <vulkan/vulkan_raii.hpp>

#include <vkrt/device.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace vkrt {

class Profiler;
struct DeviceImpl;

struct BufferImpl {
    DeviceImpl* dev = nullptr;
    vk::raii::Buffer buffer{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    void* mapped_ptr = nullptr;
    bool is_coherent = false;
    bool is_cached = false;
};

struct PipelineSlot {
    std::span<const std::uint32_t> spirv{};
    const char* name = nullptr;
    std::uint32_t push_bytes = 0u;
    bool pin_subgroup = true;
    std::atomic<bool> ready{false};
    std::atomic<bool> compile_failed{false};
    vk::raii::ShaderModule shader{nullptr};
    vk::raii::PipelineLayout layout{nullptr};
    vk::raii::Pipeline pipeline{nullptr};
};

struct LaneWait {
    vk::Semaphore semaphore{};
    std::uint64_t value = 0;
};

// Per-stream compute recording state (owned by DeviceImpl::default_lane or pooled async lanes).
struct LaneImpl {
    static constexpr std::size_t kCmdCount = 4;
    static constexpr std::size_t kMaxPendingWaits = 8;

    std::uint32_t lane_id = 0u;
    vk::raii::CommandPool pool{nullptr};
    std::array<vk::raii::CommandBuffer, kCmdCount> cmds{nullptr, nullptr, nullptr, nullptr};
    std::array<std::uint64_t, kCmdCount> cmd_step{};
    std::array<ScratchArena, kCmdCount> ring_arenas{};
    std::size_t cmd_idx = 0;
    bool recording_batch = false;
    bool in_flight = false;
    vk::raii::Semaphore timeline{nullptr};
    std::atomic<std::uint64_t> step{0};
    std::array<LaneWait, kMaxPendingWaits> pending_waits{};
    std::uint32_t pending_wait_count = 0u;
    ScratchArena default_arena{};
};

struct DeviceImpl {
    static constexpr std::size_t kComputeCmdCount = LaneImpl::kCmdCount;
    static constexpr std::size_t kTransferCmdCount = 16;
    static constexpr std::size_t kKernelLutSize = 512;
    static constexpr std::size_t kMaxAsyncLanes = 64;

    std::string device_name;
    DeviceKind kind = DeviceKind::Other;
    bool has_mem_budget = false;
    [[nodiscard]] bool is_discrete() const noexcept { return kind == DeviceKind::Discrete; }
    bool has_coopmat = false;
    bool has_coopmat_fp32 = false;
    std::uint32_t subgroup_size = 32u;
    std::uint32_t max_shared_mem = 0u;
    std::uint32_t max_push_bytes = 128u;
    std::size_t usable_vram_bytes = 0;
    std::size_t free_host_bytes = 0;

    vk::raii::PhysicalDevice phys_device{nullptr};
    vk::PhysicalDeviceMemoryProperties mem_props{};
    std::uint32_t compute_family = 0;
    std::uint32_t transfer_family = 0;

    vk::raii::Device device{nullptr};
    vk::raii::Queue compute_queue{nullptr};
    vk::raii::Queue transfer_queue{nullptr};
    bool transfer_queue_shared = false;

    std::mutex compute_queue_mutex{};
    std::mutex transfer_mutex{};
    std::mutex pipeline_mutex{};
    std::mutex staging_mutex{};
    std::mutex lane_create_mutex{};

    LaneImpl default_lane{};
    std::array<std::unique_ptr<LaneImpl>, kMaxAsyncLanes> async_lanes{};
    std::atomic<std::uint64_t> lane_in_use_mask{0};
    std::atomic<std::uint64_t> lane_created_mask{0};

    vk::raii::CommandPool transfer_pool{nullptr};
    std::array<vk::raii::CommandBuffer, kTransferCmdCount> transfer_cmds{
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    vk::raii::Semaphore transfer_timeline{nullptr};
    vk::raii::Semaphore chunk_timeline{nullptr};
    std::uint64_t chunk_step = 0;
    std::atomic<std::uint64_t> highest_transfer_step{0};

    BufferImpl sync_staging{};
    std::size_t sync_staging_bytes = 0;

    std::array<PipelineSlot, kKernelLutSize> pipelines{};
    std::atomic<std::uint32_t> pipeline_count{0u};
    vk::raii::PipelineCache pipeline_cache{nullptr};
    std::string cache_path{};
    bool pipelines_dirty = false;
    std::array<std::atomic<const std::uint32_t*>, kKernelLutSize> lut_keys{};
    std::array<std::uint32_t, kKernelLutSize> lut_slots{};
    std::unique_ptr<Profiler> profiler{};
};

// Allocates a raw Vulkan buffer + memory with optional host mapping and 64-bit BDA.
[[nodiscard]] bool allocate_raw_buffer(DeviceImpl& dev, std::size_t byte_len,
                                       vk::BufferUsageFlags usage,
                                       vk::MemoryPropertyFlags required_props,
                                       vk::MemoryPropertyFlags preferred_props,
                                       bool need_device_addr,
                                       BufferImpl& out_buf,
                                       std::uint64_t* out_addr = nullptr,
                                       vk::MemoryPropertyFlags avoid_props = {}) noexcept;

// Ends the active compute command buffer on lane, submits it, and waits on lane's timeline.
[[nodiscard]] bool submit_compute_and_wait(DeviceImpl& dev, LaneImpl& lane) noexcept;

} // namespace vkrt
