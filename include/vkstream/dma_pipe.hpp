#pragma once

#include <vkrt/buffer.hpp>
#include <vkrt/device.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>

namespace vkstream {

inline constexpr std::size_t kDefaultPipeChunkBytes = 16ULL << 20;
inline constexpr std::size_t kMaxSlabBytes = 1ULL << 30;
inline constexpr std::size_t kDefaultAlignBytes = 64u;

namespace detail {

// Rounds value up to the next power-of-two alignment boundary.
[[nodiscard]] constexpr std::size_t align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1u) & ~(align - 1u);
}

// Returns ceil(numer / denom) for positive denominators.
[[nodiscard]] constexpr std::size_t div_ceil(std::size_t numer, std::size_t denom) noexcept {
    return (numer + denom - 1u) / denom;
}

} // namespace detail

// Pipelined 2-slot Ping/Pong host-to-VRAM DMA streamer with UMA/ReBAR zero-staging fast path.
class DmaPipe {
public:
    DmaPipe() noexcept = default;
    explicit DmaPipe(vkrt::ComputeDevice& dev, std::size_t chunk_bytes = kDefaultPipeChunkBytes) noexcept;
    ~DmaPipe() noexcept;

    DmaPipe(const DmaPipe&) = delete;
    DmaPipe& operator=(const DmaPipe&) = delete;
    DmaPipe(DmaPipe&&) noexcept = default;
    DmaPipe& operator=(DmaPipe&&) noexcept = default;

    // Binds the pipe to a compute device and resets staging state.
    void init(vkrt::ComputeDevice& dev, std::size_t chunk_bytes = kDefaultPipeChunkBytes) noexcept;

    [[nodiscard]] std::size_t chunk_bytes() const noexcept { return _chunk_bytes; }

    // Streams arbitrary host bytes into dst via Ping/Pong pinned staging or direct UMA memcpy.
    [[nodiscard]] vkrt::Ticket stream_async(std::span<const std::byte> host_src,
                                            vkrt::BufferSlice dst,
                                            vkrt::Ticket wait_after = {}) noexcept;

    // Streams any contiguous range of trivially copyable elements into dst.
    template <std::ranges::contiguous_range R>
        requires std::is_trivially_copyable_v<std::ranges::range_value_t<R>> &&
                 (!std::is_convertible_v<const R&, std::span<const std::byte>>)
    [[nodiscard]] vkrt::Ticket stream_async(const R& host_src,
                                            vkrt::BufferSlice dst,
                                            vkrt::Ticket wait_after = {}) noexcept {
        return stream_async(std::as_bytes(std::span{host_src}), dst, wait_after);
    }

    // Submits a single zero-copy DMA from a pre-staged pinned host slice into dst.
    [[nodiscard]] vkrt::Ticket copy_async(vkrt::BufferSlice pinned_src,
                                          vkrt::BufferSlice dst,
                                          vkrt::Ticket wait_after = {}) noexcept;

    // Submits a batch of pre-staged DMA copies under one timeline semaphore signal.
    [[nodiscard]] vkrt::Ticket copy_batch_async(std::span<const vkrt::TransferCopy> copies,
                                                vkrt::Ticket wait_after = {}) noexcept;

    // Waits for any in-flight staging transfers to finish before releasing or reusing staging slabs.
    void wait_idle() noexcept;

    // Copies large host blobs across threads to saturate multi-channel memory and PCIe 4/5 bandwidth.
    static void parallel_copy(void* dst, std::span<const std::byte> src) noexcept;

private:
    vkrt::ComputeDevice* _dev = nullptr;
    std::size_t _chunk_bytes = kDefaultPipeChunkBytes;
    std::array<vkrt::RawBuffer, 2> _stage{};
    std::array<vkrt::Ticket, 2> _stage_ticket{};
    std::size_t _next_stage = 0u;
};

} // namespace vkstream
