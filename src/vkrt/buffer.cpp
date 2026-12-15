#include <vkrt/buffer.hpp>
#include "vulkan_state.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>

namespace vkrt {
namespace {

inline constexpr std::size_t kStagingChunkBytes = 32ULL << 20;
inline constexpr std::size_t kMinStagingBytes = 4ULL << 20;

// Selects a Vulkan memory type matching required/preferred flags while avoiding avoid_flags when possible.
[[nodiscard]] std::uint32_t find_memory_type(const vk::PhysicalDeviceMemoryProperties& props,
                                             std::uint32_t type_bits,
                                             vk::MemoryPropertyFlags required_flags,
                                             vk::MemoryPropertyFlags preferred_flags,
                                             vk::MemoryPropertyFlags avoid_flags,
                                             bool& out_found) noexcept {
    auto search = [&](vk::MemoryPropertyFlags must_have, vk::MemoryPropertyFlags must_not) noexcept -> std::uint32_t {
        for (std::uint32_t idx = 0; idx < props.memoryTypeCount; ++idx) {
            if ((type_bits & (1u << idx)) == 0u) continue;
            const vk::MemoryPropertyFlags mem_flags = props.memoryTypes[idx].propertyFlags;
            if ((mem_flags & must_have) == must_have && !(mem_flags & must_not)) {
                out_found = true;
                return idx;
            }
        }
        return 0u;
    };

    out_found = false;
    std::uint32_t chosen = search(required_flags | preferred_flags, avoid_flags);
    if (out_found) return chosen;
    chosen = search(required_flags, avoid_flags);
    if (out_found) return chosen;
    return search(required_flags, {});
}

// Flushes or invalidates a non-coherent host mapping.
[[nodiscard]] bool sync_host_cache(const DeviceImpl& dev, const BufferImpl& buf, bool invalidate) noexcept {
    if (buf.is_coherent) return true;
    const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, *buf.memory, 0, VK_WHOLE_SIZE};
    const auto* disp = dev.device.getDispatcher();
    const VkResult res = invalidate ? disp->vkInvalidateMappedMemoryRanges(*dev.device, 1, &range)
                                    : disp->vkFlushMappedMemoryRanges(*dev.device, 1, &range);
    return res == VK_SUCCESS;
}

// Ensures the synchronous staging buffer has at least min_bytes of HOST_CACHED-preferred capacity.
[[nodiscard]] bool ensure_sync_staging(DeviceImpl& dev, std::size_t min_bytes) noexcept {
    if (dev.sync_staging_bytes >= min_bytes && dev.sync_staging.mapped_ptr != nullptr) return true;
    const std::size_t alloc_len = std::max(min_bytes, kMinStagingBytes);
    const vk::MemoryPropertyFlags avoid =
        dev.is_discrete() ? vk::MemoryPropertyFlagBits::eDeviceLocal : vk::MemoryPropertyFlags{};
    BufferImpl fresh{};
    if (!allocate_raw_buffer(
            dev, alloc_len,
            vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible,
            vk::MemoryPropertyFlagBits::eHostCached,
            false, fresh, nullptr, avoid)) {
        return false;
    }
    dev.sync_staging = std::move(fresh);
    dev.sync_staging_bytes = alloc_len;
    return true;
}

// Submits a single synchronous vkCmdCopyBuffer on the compute queue and waits for completion.
[[nodiscard]] bool execute_sync_copy(DeviceImpl& dev, vk::Buffer src_buf, vk::Buffer dst_buf,
                                     std::size_t src_off, std::size_t dst_off,
                                     std::size_t copy_len) noexcept {
    try {
        LaneImpl& lane = dev.default_lane;
        if ((lane.recording_batch || lane.in_flight) && !submit_compute_and_wait(dev, lane)) return false;
        vk::raii::CommandBuffer& cmd = lane.cmds[lane.cmd_idx];
        cmd.reset();
        cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const vk::BufferCopy region{.srcOffset = src_off, .dstOffset = dst_off, .size = copy_len};
        cmd.copyBuffer(src_buf, dst_buf, region);
        lane.recording_batch = true;
        return submit_compute_and_wait(dev, lane);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkrt: sync copy failed: %s\n", e.what());
        return false;
    }
}

// Streams bytes between host memory and a device-local buffer in 32 MiB staging chunks.
template <typename StepFn>
[[nodiscard]] bool chunked_transfer(DeviceImpl& dev, std::size_t total_bytes, StepFn&& step) noexcept {
    if (!ensure_sync_staging(dev, std::min(total_bytes, kStagingChunkBytes))) return false;
    for (std::size_t copied = 0; copied < total_bytes;) {
        const std::size_t step_len = std::min(kStagingChunkBytes, total_bytes - copied);
        if (!step(copied, step_len)) return false;
        copied += step_len;
    }
    return true;
}

} // namespace

// Allocates a raw Vulkan buffer + memory with optional host mapping and 64-bit BDA.
bool allocate_raw_buffer(DeviceImpl& dev, std::size_t byte_len,
                         vk::BufferUsageFlags usage,
                         vk::MemoryPropertyFlags required_props,
                         vk::MemoryPropertyFlags preferred_props,
                         bool need_device_addr,
                         BufferImpl& out_buf,
                         std::uint64_t* out_addr,
                         vk::MemoryPropertyFlags avoid_props) noexcept {
    if (byte_len == 0) return false;
    try {
        if (need_device_addr) usage |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
        const vk::BufferCreateInfo buf_info{
            .size = byte_len,
            .usage = usage,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        vk::raii::Buffer buffer{dev.device, buf_info};
        const vk::MemoryRequirements mem_req = buffer.getMemoryRequirements();

        bool found = false;
        const std::uint32_t mem_idx = find_memory_type(
            dev.mem_props, mem_req.memoryTypeBits, required_props, preferred_props, avoid_props, found);
        if (!found) return false;

        const vk::MemoryAllocateFlagsInfo flags_info{
            .flags = need_device_addr ? vk::MemoryAllocateFlagBits::eDeviceAddress
                                      : vk::MemoryAllocateFlags{},
        };
        const vk::MemoryAllocateInfo alloc_info{
            .pNext = need_device_addr ? &flags_info : nullptr,
            .allocationSize = mem_req.size,
            .memoryTypeIndex = mem_idx,
        };
        vk::raii::DeviceMemory memory{dev.device, alloc_info};
        buffer.bindMemory(*memory, 0);

        const vk::MemoryPropertyFlags chosen_flags = dev.mem_props.memoryTypes[mem_idx].propertyFlags;
        void* mapped = nullptr;
        if (chosen_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
            mapped = memory.mapMemory(0, byte_len);
        }

        if (out_addr != nullptr) {
            *out_addr = need_device_addr ? dev.device.getBufferAddress({.buffer = *buffer}) : 0ULL;
        }

        out_buf.dev = &dev;
        out_buf.buffer = std::move(buffer);
        out_buf.memory = std::move(memory);
        out_buf.mapped_ptr = mapped;
        out_buf.is_coherent = static_cast<bool>(chosen_flags & vk::MemoryPropertyFlagBits::eHostCoherent);
        out_buf.is_cached = static_cast<bool>(chosen_flags & vk::MemoryPropertyFlagBits::eHostCached);
        return true;
    } catch (const vk::OutOfDeviceMemoryError&) {
        return false;
    } catch (const vk::OutOfHostMemoryError&) {
        return false;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkrt: buffer allocation (%zu B) failed: %s\n", byte_len, e.what());
        return false;
    }
}

// Returns the persistent CPU mapping for host-visible slices (nullptr for VRAM-only buffers).
std::byte* BufferSlice::mapped_bytes() const noexcept {
    if (empty() || impl->mapped_ptr == nullptr) return nullptr;
    return static_cast<std::byte*>(impl->mapped_ptr) + offset;
}

// Returns true when this slice is backed by HOST_COHERENT memory.
bool BufferSlice::is_coherent() const noexcept {
    return impl != nullptr && impl->is_coherent;
}

// Returns true when this slice is backed by HOST_CACHED memory.
bool BufferSlice::is_cached() const noexcept {
    return impl != nullptr && impl->is_cached;
}

// Copies host bytes into this slice synchronously.
bool BufferSlice::upload(std::span<const std::byte> src, std::size_t dst_offset) const noexcept {
    if (src.empty()) return true;
    if (empty() || impl->dev == nullptr || dst_offset > bytes || src.size() > bytes - dst_offset) return false;
    DeviceImpl& dev = *impl->dev;
    std::scoped_lock lock{dev.staging_mutex};
    const std::size_t buf_offset = offset + dst_offset;

    if (impl->mapped_ptr != nullptr) {
        LaneImpl& lane = dev.default_lane;
        if ((lane.recording_batch || lane.in_flight) && !submit_compute_and_wait(dev, lane)) return false;
        std::memcpy(static_cast<std::byte*>(impl->mapped_ptr) + buf_offset, src.data(), src.size());
        return sync_host_cache(dev, *impl, false);
    }

    return chunked_transfer(dev, src.size(), [&](std::size_t copied, std::size_t step_len) noexcept {
        std::memcpy(dev.sync_staging.mapped_ptr, src.data() + copied, step_len);
        return sync_host_cache(dev, dev.sync_staging, false) &&
               execute_sync_copy(dev, *dev.sync_staging.buffer, *impl->buffer,
                                 0, buf_offset + copied, step_len);
    });
}

// Copies bytes from this slice back into a host span synchronously.
bool BufferSlice::download(std::span<std::byte> dst, std::size_t src_offset) const noexcept {
    if (dst.empty()) return true;
    if (empty() || impl->dev == nullptr || src_offset > bytes || dst.size() > bytes - src_offset) return false;
    DeviceImpl& dev = *impl->dev;
    std::scoped_lock lock{dev.staging_mutex};
    const std::size_t buf_offset = offset + src_offset;

    LaneImpl& lane = dev.default_lane;
    if ((lane.recording_batch || lane.in_flight) && !submit_compute_and_wait(dev, lane)) return false;

    // Avoid direct CPU reads from write-combining (non-cached) VRAM mappings; stage through HOST_CACHED instead.
    if (impl->mapped_ptr != nullptr && impl->is_cached) {
        if (!sync_host_cache(dev, *impl, true)) return false;
        std::memcpy(dst.data(), static_cast<const std::byte*>(impl->mapped_ptr) + buf_offset, dst.size());
        return true;
    }

    return chunked_transfer(dev, dst.size(), [&](std::size_t copied, std::size_t step_len) noexcept {
        if (!execute_sync_copy(dev, *impl->buffer, *dev.sync_staging.buffer,
                               buf_offset + copied, 0, step_len)) {
            return false;
        }
        if (!sync_host_cache(dev, dev.sync_staging, true)) return false;
        std::memcpy(dst.data() + copied, dev.sync_staging.mapped_ptr, step_len);
        return true;
    });
}

// Releases the underlying Vulkan buffer and device memory allocation.
void RawBuffer::ImplDeleter::operator()(BufferImpl* ptr) const noexcept {
    delete ptr;
}

// Wraps an allocated Vulkan buffer handle together with its 64-bit BDA.
RawBuffer::RawBuffer(std::unique_ptr<BufferImpl> impl, std::uint64_t device_addr, std::size_t byte_len) noexcept
    : _impl(impl.release()),
      _addr(device_addr),
      _bytes(byte_len) {}

} // namespace vkrt
