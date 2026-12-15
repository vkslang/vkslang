#include <vkstream/dma_pipe.hpp>

#include <algorithm>
#include <cassert>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace vkstream {

// Constructs a pipelined DMA streamer bound to dev.
DmaPipe::DmaPipe(vkrt::ComputeDevice& dev, std::size_t chunk_bytes) noexcept {
    init(dev, chunk_bytes);
}

// Waits for any in-flight staging transfers before releasing Ping/Pong buffers.
DmaPipe::~DmaPipe() noexcept {
    wait_idle();
}

// Binds the pipe to a compute device and resets staging state.
void DmaPipe::init(vkrt::ComputeDevice& dev, std::size_t chunk_bytes) noexcept {
    wait_idle();
    _dev = &dev;
    _chunk_bytes = std::max<std::size_t>(kDefaultAlignBytes, chunk_bytes);
    _stage = {};
    _stage_ticket = {};
    _next_stage = 0u;
}

// Streams arbitrary host bytes into dst via Ping/Pong pinned staging or direct UMA memcpy.
vkrt::Ticket DmaPipe::stream_async(std::span<const std::byte> host_src,
                                   vkrt::BufferSlice dst,
                                   vkrt::Ticket wait_after) noexcept {
    assert(_dev != nullptr && "DmaPipe used before init()");
    if (host_src.empty()) return _dev->transfer_async({}, wait_after);
    assert(dst.bytes >= host_src.size() && "DmaPipe destination slice smaller than host source");

    // On UMA/ReBAR coherent slots, wait for prior compute and copy directly via parallel memcpy.
    if (dst.mapped_bytes() != nullptr && dst.is_coherent()) {
        if (wait_after) _dev->wait_host(wait_after);
        parallel_copy(dst.mapped_bytes(), host_src);
        return _dev->transfer_async({});
    }

    const std::size_t stage_cap = std::min(host_src.size(), _chunk_bytes);
    for (std::size_t s = 0; s < 2u; ++s) {
        if (_stage[s].bytes() >= stage_cap) continue;
        if (_stage_ticket[s]) {
            _dev->wait_host(_stage_ticket[s]);
            _stage_ticket[s] = {};
        }
        _stage[s] = _dev->alloc_raw_host(stage_cap);
        if (_stage[s].empty() || _stage[s].mapped_bytes() == nullptr) {
            return {};
        }
    }

    vkrt::Ticket last_ticket{};
    for (std::size_t off = 0; off < host_src.size(); off += _chunk_bytes) {
        const std::size_t chunk_len = std::min(_chunk_bytes, host_src.size() - off);
        const std::size_t buf_slot = _next_stage & 1u;
        ++_next_stage;
        if (_stage_ticket[buf_slot]) _dev->wait_host(_stage_ticket[buf_slot]);

        parallel_copy(_stage[buf_slot].mapped_bytes(), host_src.subspan(off, chunk_len));
        const vkrt::TransferCopy cp{_stage[buf_slot].slice(0u, chunk_len), dst.slice(off, chunk_len)};
        last_ticket = _dev->transfer_async(std::span<const vkrt::TransferCopy>{&cp, 1u},
                                           (off == 0u) ? wait_after : vkrt::Ticket{});
        if (!last_ticket) return {};
        _stage_ticket[buf_slot] = last_ticket;
    }
    return last_ticket;
}

// Submits a single zero-copy DMA from a pre-staged pinned host slice into dst.
vkrt::Ticket DmaPipe::copy_async(vkrt::BufferSlice pinned_src,
                                 vkrt::BufferSlice dst,
                                 vkrt::Ticket wait_after) noexcept {
    const std::array<vkrt::TransferCopy, 1> copies{{{pinned_src, dst}}};
    return copy_batch_async(copies, wait_after);
}

// Submits a batch of pre-staged DMA copies under one timeline semaphore signal.
vkrt::Ticket DmaPipe::copy_batch_async(std::span<const vkrt::TransferCopy> copies,
                                       vkrt::Ticket wait_after) noexcept {
    assert(_dev != nullptr && "DmaPipe used before init()");
    return _dev->transfer_async(copies, wait_after);
}

// Waits for any in-flight staging transfers to finish before releasing or reusing staging slabs.
void DmaPipe::wait_idle() noexcept {
    if (_dev == nullptr) return;
    for (std::size_t s = 0; s < 2u; ++s) {
        if (_stage_ticket[s]) {
            _dev->wait_host(_stage_ticket[s]);
            _stage_ticket[s] = {};
        }
    }
}

// Copies large host blobs across threads to saturate multi-channel memory and PCIe 4/5 bandwidth.
void DmaPipe::parallel_copy(void* dst, std::span<const std::byte> src) noexcept {
    if (src.empty()) return;
#ifdef _OPENMP
    constexpr std::size_t kParallelChunk = 2ULL << 20;
    const std::size_t chunks = detail::div_ceil(src.size(), kParallelChunk);
    #pragma omp parallel for schedule(static) if (chunks > 1)
    for (std::size_t idx = 0; idx < chunks; ++idx) {
        const std::size_t off = idx * kParallelChunk;
        std::memcpy(static_cast<std::byte*>(dst) + off, src.data() + off,
                    std::min(kParallelChunk, src.size() - off));
    }
#else
    std::memcpy(dst, src.data(), src.size());
#endif
}

} // namespace vkstream
