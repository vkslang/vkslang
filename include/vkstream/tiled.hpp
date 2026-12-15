#pragma once

#include <vkrt/buffer.hpp>
#include <vkrt/device.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ranges>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace vkstream {

namespace detail {

template <typename Fn, typename... Args>
[[nodiscard]] bool invoke_chunk(Fn&& fn, Args&&... args) noexcept {
    if constexpr (std::is_same_v<std::invoke_result_t<Fn, Args...>, bool>) {
        return fn(std::forward<Args>(args)...);
    } else {
        fn(std::forward<Args>(args)...);
        return true;
    }
}

} // namespace detail

// Iterates [0, total) in chunk-sized intervals invoking fn(beg, len); stops early on false.
template <typename Fn>
[[nodiscard]] bool for_chunks(std::uint32_t total, std::uint32_t chunk, Fn&& fn) noexcept {
    if (total == 0u) return true;
    assert(chunk > 0u && "for_chunks requires positive chunk size");
    for (std::uint32_t beg = 0u; beg < total; beg += chunk) {
        if (!detail::invoke_chunk(fn, beg, std::min(chunk, total - beg))) return false;
    }
    return true;
}

// Returns an aligned outer-slice chunk size bounded by vram_budget (at least min(total, align)).
[[nodiscard]] constexpr std::uint32_t chunk_size(std::uint32_t total,
                                                 std::size_t bytes_per_slice,
                                                 std::size_t vram_budget,
                                                 std::uint32_t align = 1u) noexcept {
    if (total == 0u) return 0u;
    const std::uint32_t step = (align > 0u) ? align : 1u;
    const std::size_t block_bytes = std::max<std::size_t>(1u, bytes_per_slice) * step;
    const std::size_t blocks = std::max<std::size_t>(1u, vram_budget / block_bytes);
    return std::min<std::uint32_t>(total, static_cast<std::uint32_t>(blocks * step));
}

// Convenience overload deriving total and bytes_per_slice directly from an N-D HostView.
template <typename T, std::size_t Rank>
[[nodiscard]] constexpr std::uint32_t chunk_size(vkrt::HostView<T, Rank> view,
                                                 std::size_t vram_budget,
                                                 std::uint32_t align = 1u) noexcept {
    return chunk_size(view.outer(), view.slice_bytes(), vram_budget, align);
}

// Streams Dim-0 slices of host_in in chunks of `chunk` slices through in_gpu -> compute(beg, len).
template <typename TIn, std::size_t Rank, typename ComputeFn>
[[nodiscard]] bool stream_in(vkrt::HostView<TIn, Rank> host_in,
                             std::uint32_t chunk,
                             vkrt::BufferSlice in_gpu,
                             ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    return for_chunks(host_in.outer(), chunk, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return in_gpu.upload(host_in.slice(beg, len).as_span()) && detail::invoke_chunk(compute, beg, len);
    });
}

// Streams Dim-0 chunks produced by compute(beg, len) -> out_gpu -> host_out (e.g. GPU generators).
template <typename TOut, std::size_t Rank, typename ComputeFn>
    requires (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_out(vkrt::HostView<TOut, Rank> host_out,
                              std::uint32_t chunk,
                              vkrt::BufferSlice out_gpu,
                              ComputeFn&& compute) noexcept {
    if (host_out.empty()) return true;
    return for_chunks(host_out.outer(), chunk, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute, beg, len) && out_gpu.download(host_out.slice(beg, len).as_span());
    });
}

// Streams Dim-0 slices of host_in in chunks through in_gpu -> compute(beg, len) -> out_gpu -> host_out.
template <typename TIn, std::size_t RankIn, typename TOut, std::size_t RankOut, typename ComputeFn>
    requires (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_inout(vkrt::HostView<TIn, RankIn> host_in,
                                vkrt::HostView<TOut, RankOut> host_out,
                                std::uint32_t chunk,
                                vkrt::BufferSlice in_gpu,
                                vkrt::BufferSlice out_gpu,
                                ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    assert(host_in.outer() == host_out.outer() && "stream_inout outer dimension mismatch");
    return stream_in(host_in, chunk, in_gpu, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute, beg, len) && out_gpu.download(host_out.slice(beg, len).as_span());
    });
}

// Typed GPU chunk passed to budget-managed stream_in / stream_out / stream_inout callbacks.
template <typename T, std::size_t Rank>
    requires (Rank >= 1u)
struct ChunkSlice {
    vkrt::BufferSlice buf{};
    std::array<std::uint32_t, Rank> shape{};
    std::uint32_t beg = 0u;

    [[nodiscard]] constexpr std::uint32_t extent(std::size_t axis) const noexcept { return shape[axis]; }
    [[nodiscard]] constexpr std::uint32_t outer() const noexcept { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t rows() const noexcept requires (Rank == 2u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t cols() const noexcept requires (Rank == 2u) { return shape[1]; }

    [[nodiscard]] constexpr std::size_t slice_elems() const noexcept {
        std::size_t n = 1u;
        for (std::size_t axis = 1u; axis < Rank; ++axis) n *= shape[axis];
        return n;
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return static_cast<std::size_t>(shape[0]) * slice_elems(); }
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return buf.bytes; }
    [[nodiscard]] constexpr bool empty() const noexcept { return buf.empty(); }

    [[nodiscard]] constexpr vkrt::DevicePtr<T> ptr() const noexcept { return buf.ptr<T>(); }
    [[nodiscard]] constexpr vkrt::DeviceView<T, Rank> view() const noexcept { return {buf.addr, shape}; }

    constexpr operator vkrt::BufferSlice() const noexcept { return buf; }
    constexpr operator vkrt::DevicePtr<T>() const noexcept { return ptr(); }
    constexpr operator vkrt::DevicePtr<const T>() const noexcept requires (!std::is_const_v<T>) { return ptr(); }
    constexpr operator vkrt::DeviceView<T, Rank>() const noexcept { return view(); }
    constexpr operator vkrt::DeviceView<const T, Rank>() const noexcept requires (!std::is_const_v<T>) { return view(); }
};

namespace detail {

template <typename T, std::size_t Rank>
[[nodiscard]] constexpr ChunkSlice<T, Rank> make_chunk(vkrt::BufferSlice gpu,
                                                       vkrt::HostView<T, Rank> host,
                                                       std::uint32_t beg,
                                                       std::uint32_t len) noexcept {
    auto s = host.shape;
    s[0] = len;
    return {gpu.slice(0u, std::size_t{len} * host.slice_bytes()), s, beg};
}

} // namespace detail

// Budget-managed stream_in: allocates a chunk buffer within vram_budget and passes ChunkSlice<TIn, Rank>.
template <typename TIn, std::size_t Rank, typename ComputeFn>
[[nodiscard]] bool stream_in(vkrt::ComputeDevice& dev,
                             vkrt::HostView<TIn, Rank> host_in,
                             std::size_t vram_budget,
                             ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    const std::uint32_t chunk = chunk_size(host_in, vram_budget);
    vkrt::RawBuffer gpu_in = dev.alloc_raw(std::size_t{chunk} * host_in.slice_bytes());
    if (gpu_in.empty()) return false;
    return stream_in(host_in, chunk, gpu_in, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute, detail::make_chunk(gpu_in, host_in, beg, len));
    });
}

// Budget-managed stream_out: allocates a chunk buffer within vram_budget and passes ChunkSlice<TOut, Rank>.
template <typename TOut, std::size_t Rank, typename ComputeFn>
    requires (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_out(vkrt::ComputeDevice& dev,
                              vkrt::HostView<TOut, Rank> host_out,
                              std::size_t vram_budget,
                              ComputeFn&& compute) noexcept {
    if (host_out.empty()) return true;
    const std::uint32_t chunk = chunk_size(host_out, vram_budget);
    vkrt::RawBuffer gpu_out = dev.alloc_raw(std::size_t{chunk} * host_out.slice_bytes());
    if (gpu_out.empty()) return false;
    return stream_out(host_out, chunk, gpu_out, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute, detail::make_chunk(gpu_out, host_out, beg, len));
    });
}

// Budget-managed stream_inout: allocates in/out chunk buffers within vram_budget and passes (in_chunk, out_chunk).
template <typename TIn, std::size_t RankIn, typename TOut, std::size_t RankOut, typename ComputeFn>
    requires (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_inout(vkrt::ComputeDevice& dev,
                                vkrt::HostView<TIn, RankIn> host_in,
                                vkrt::HostView<TOut, RankOut> host_out,
                                std::size_t vram_budget,
                                ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    assert(host_in.outer() == host_out.outer() && "stream_inout outer dimension mismatch");
    const std::uint32_t chunk = chunk_size(host_in.outer(), host_in.slice_bytes() + host_out.slice_bytes(), vram_budget);
    vkrt::RawBuffer gpu_in = dev.alloc_raw(std::size_t{chunk} * host_in.slice_bytes());
    vkrt::RawBuffer gpu_out = dev.alloc_raw(std::size_t{chunk} * host_out.slice_bytes());
    if (gpu_in.empty() || gpu_out.empty()) return false;
    return stream_inout(host_in, host_out, chunk, gpu_in, gpu_out, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute,
                                    detail::make_chunk(gpu_in, host_in, beg, len),
                                    detail::make_chunk(gpu_out, host_out, beg, len));
    });
}

// Rectangular 2D submatrix coordinates for upload_tile / download_tile.
struct Tile2D {
    std::uint32_t row_beg = 0u;
    std::uint32_t rows = 0u;
    std::uint32_t col_beg = 0u;
    std::uint32_t cols = 0u;

    [[nodiscard]] constexpr std::size_t elems() const noexcept {
        return static_cast<std::size_t>(rows) * cols;
    }
};

// Uploads a 2D submatrix tile from host[tile] to gpu (zero-copy when full width, otherwise packs via scratch).
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] bool upload_tile(vkrt::HostView<T, 2u> host,
                               Tile2D tile,
                               vkrt::BufferSlice gpu,
                               std::vector<std::remove_const_t<T>>& scratch) noexcept {
    assert(tile.row_beg <= host.rows() && tile.rows <= host.rows() - tile.row_beg &&
           tile.col_beg <= host.cols() && tile.cols <= host.cols() - tile.col_beg && "upload_tile out of bounds");
    if (tile.rows == 0u || tile.cols == 0u) return true;
    if (tile.col_beg == 0u && tile.cols == host.cols()) {
        return gpu.upload(host.slice(tile.row_beg, tile.rows).as_span());
    }
    using Elem = std::remove_const_t<T>;
    const std::size_t elems = tile.elems();
    if (scratch.size() < elems) scratch.resize(elems);
    for (std::uint32_t r = 0u; r < tile.rows; ++r) {
        std::memcpy(scratch.data() + static_cast<std::size_t>(r) * tile.cols,
                    host.data + static_cast<std::size_t>(tile.row_beg + r) * host.cols() + tile.col_beg,
                    static_cast<std::size_t>(tile.cols) * sizeof(Elem));
    }
    return gpu.upload(std::span<const Elem>{scratch.data(), elems});
}

// Convenience overload allocating a temporary scratch buffer only when the tile is strided.
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] bool upload_tile(vkrt::HostView<T, 2u> host,
                               Tile2D tile,
                               vkrt::BufferSlice gpu) noexcept {
    std::vector<std::remove_const_t<T>> scratch;
    return upload_tile(host, tile, gpu, scratch);
}

// Downloads a packed 2D tile from gpu into host[tile] (zero-copy when full width, otherwise scatters rows).
template <typename T>
    requires (!std::is_const_v<T> && std::is_trivially_copyable_v<T>)
[[nodiscard]] bool download_tile(vkrt::BufferSlice gpu,
                                 vkrt::HostView<T, 2u> host,
                                 Tile2D tile,
                                 std::vector<T>& scratch) noexcept {
    assert(tile.row_beg <= host.rows() && tile.rows <= host.rows() - tile.row_beg &&
           tile.col_beg <= host.cols() && tile.cols <= host.cols() - tile.col_beg && "download_tile out of bounds");
    if (tile.rows == 0u || tile.cols == 0u) return true;
    if (tile.col_beg == 0u && tile.cols == host.cols()) {
        return gpu.download(host.slice(tile.row_beg, tile.rows).as_span());
    }
    const std::size_t elems = tile.elems();
    if (scratch.size() < elems) scratch.resize(elems);
    const std::span<T> dst_span{scratch.data(), elems};
    if (!gpu.download(dst_span)) return false;
    for (std::uint32_t r = 0u; r < tile.rows; ++r) {
        std::memcpy(host.data + static_cast<std::size_t>(tile.row_beg + r) * host.cols() + tile.col_beg,
                    scratch.data() + static_cast<std::size_t>(r) * tile.cols,
                    static_cast<std::size_t>(tile.cols) * sizeof(T));
    }
    return true;
}

// Convenience overload allocating a temporary scratch buffer only when the tile is strided.
template <typename T>
    requires (!std::is_const_v<T> && std::is_trivially_copyable_v<T>)
[[nodiscard]] bool download_tile(vkrt::BufferSlice gpu,
                                 vkrt::HostView<T, 2u> host,
                                 Tile2D tile) noexcept {
    std::vector<T> scratch;
    return download_tile(gpu, host, tile, scratch);
}

// Splits [0, total) across `slots` in chunks of `chunk` items using worker threads, calling fn(slot, beg, len).
template <std::ranges::random_access_range Slots, typename ChunkFn>
    requires std::ranges::sized_range<Slots>
[[nodiscard]] bool parallel_chunks(Slots&& slots,
                                   std::uint32_t total,
                                   std::uint32_t chunk,
                                   ChunkFn&& fn) noexcept {
    const std::size_t n_slots = std::ranges::size(slots);
    if (n_slots == 0u || total == 0u) return true;
    assert(chunk > 0u && "parallel_chunks requires positive chunk size");
    std::atomic<std::uint32_t> next{0u};
    std::atomic<bool> ok{true};

    auto worker = [&](std::size_t idx) noexcept {
        auto&& slot = slots[idx];
        while (ok.load(std::memory_order_relaxed)) {
            const std::uint32_t beg = next.fetch_add(chunk, std::memory_order_relaxed);
            if (beg >= total) break;
            if (!detail::invoke_chunk(fn, slot, beg, std::min(chunk, total - beg))) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
        }
    };

    std::vector<std::jthread> threads;
    if (n_slots > 1u) {
        threads.reserve(n_slots - 1u);
        for (std::size_t i = 1u; i < n_slots; ++i) threads.emplace_back(worker, i);
    }
    worker(0u);
    return ok.load(std::memory_order_relaxed);
}
// Multi-GPU budget-managed stream_in: allocates a chunk buffer per device and passes (dev, in_chunk).
template <typename Devs, typename TIn, std::size_t Rank, typename ComputeFn>
    requires std::ranges::random_access_range<Devs> && std::ranges::sized_range<Devs> &&
             std::same_as<std::ranges::range_value_t<Devs>, vkrt::ComputeDevice>
[[nodiscard]] bool stream_in(Devs&& devs,
                             vkrt::HostView<TIn, Rank> host_in,
                             std::size_t vram_budget,
                             ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    if (std::ranges::empty(devs)) return false;
    const std::uint32_t chunk = chunk_size(host_in, vram_budget);
    const std::size_t buf_bytes = std::size_t{chunk} * host_in.slice_bytes();
    struct GpuBuf {
        vkrt::ComputeDevice* dev;
        vkrt::RawBuffer in;
    };
    std::vector<GpuBuf> gpus;
    gpus.reserve(std::ranges::size(devs));
    for (vkrt::ComputeDevice& d : devs) {
        vkrt::RawBuffer buf = d.alloc_raw(buf_bytes);
        if (buf.empty()) return false;
        gpus.push_back({&d, std::move(buf)});
    }
    return parallel_chunks(gpus, host_in.outer(), chunk, [&](GpuBuf& g, std::uint32_t beg, std::uint32_t len) noexcept {
        return g.in.upload(host_in.slice(beg, len).as_span()) &&
               detail::invoke_chunk(compute, *g.dev, detail::make_chunk(g.in, host_in, beg, len));
    });
}

// Multi-GPU budget-managed stream_out: allocates a chunk buffer per device and passes (dev, out_chunk).
template <typename Devs, typename TOut, std::size_t Rank, typename ComputeFn>
    requires std::ranges::random_access_range<Devs> && std::ranges::sized_range<Devs> &&
             std::same_as<std::ranges::range_value_t<Devs>, vkrt::ComputeDevice> &&
             (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_out(Devs&& devs,
                              vkrt::HostView<TOut, Rank> host_out,
                              std::size_t vram_budget,
                              ComputeFn&& compute) noexcept {
    if (host_out.empty()) return true;
    if (std::ranges::empty(devs)) return false;
    const std::uint32_t chunk = chunk_size(host_out, vram_budget);
    const std::size_t buf_bytes = std::size_t{chunk} * host_out.slice_bytes();
    struct GpuBuf {
        vkrt::ComputeDevice* dev;
        vkrt::RawBuffer out;
    };
    std::vector<GpuBuf> gpus;
    gpus.reserve(std::ranges::size(devs));
    for (vkrt::ComputeDevice& d : devs) {
        vkrt::RawBuffer buf = d.alloc_raw(buf_bytes);
        if (buf.empty()) return false;
        gpus.push_back({&d, std::move(buf)});
    }
    return parallel_chunks(gpus, host_out.outer(), chunk, [&](GpuBuf& g, std::uint32_t beg, std::uint32_t len) noexcept {
        return detail::invoke_chunk(compute, *g.dev, detail::make_chunk(g.out, host_out, beg, len)) &&
               g.out.download(host_out.slice(beg, len).as_span());
    });
}

// Multi-GPU budget-managed stream_inout: allocates in/out buffers per device and passes (dev, in_chunk, out_chunk).
template <typename Devs, typename TIn, std::size_t RankIn, typename TOut, std::size_t RankOut, typename ComputeFn>
    requires std::ranges::random_access_range<Devs> && std::ranges::sized_range<Devs> &&
             std::same_as<std::ranges::range_value_t<Devs>, vkrt::ComputeDevice> &&
             (!std::is_const_v<TOut>)
[[nodiscard]] bool stream_inout(Devs&& devs,
                                vkrt::HostView<TIn, RankIn> host_in,
                                vkrt::HostView<TOut, RankOut> host_out,
                                std::size_t vram_budget,
                                ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    if (std::ranges::empty(devs)) return false;
    assert(host_in.outer() == host_out.outer() && "stream_inout outer dimension mismatch");
    const std::uint32_t chunk = chunk_size(host_in.outer(), host_in.slice_bytes() + host_out.slice_bytes(), vram_budget);
    const std::size_t in_bytes = std::size_t{chunk} * host_in.slice_bytes();
    const std::size_t out_bytes = std::size_t{chunk} * host_out.slice_bytes();
    struct GpuBuf {
        vkrt::ComputeDevice* dev;
        vkrt::RawBuffer in;
        vkrt::RawBuffer out;
    };
    std::vector<GpuBuf> gpus;
    gpus.reserve(std::ranges::size(devs));
    for (vkrt::ComputeDevice& d : devs) {
        vkrt::RawBuffer in_buf = d.alloc_raw(in_bytes);
        vkrt::RawBuffer out_buf = d.alloc_raw(out_bytes);
        if (in_buf.empty() || out_buf.empty()) return false;
        gpus.push_back({&d, std::move(in_buf), std::move(out_buf)});
    }
    return parallel_chunks(gpus, host_in.outer(), chunk, [&](GpuBuf& g, std::uint32_t beg, std::uint32_t len) noexcept {
        return g.in.upload(host_in.slice(beg, len).as_span()) &&
               detail::invoke_chunk(compute, *g.dev,
                                    detail::make_chunk(g.in, host_in, beg, len),
                                    detail::make_chunk(g.out, host_out, beg, len)) &&
               g.out.download(host_out.slice(beg, len).as_span());
    });
}


} // namespace vkstream
