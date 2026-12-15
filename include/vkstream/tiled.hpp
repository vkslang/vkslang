#pragma once

#include <vkrt/buffer.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ranges>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

namespace vkstream {

namespace detail {

template <typename Fn>
[[nodiscard]] bool invoke_chunk(Fn&& fn, std::uint32_t beg, std::uint32_t len) noexcept {
    if constexpr (std::is_same_v<std::invoke_result_t<Fn, std::uint32_t, std::uint32_t>, bool>) {
        return fn(beg, len);
    } else {
        fn(beg, len);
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

// Rectangular 2D submatrix coordinates for upload_tile / download_tile.
struct Tile2D {
    std::uint32_t row_beg = 0u;
    std::uint32_t rows = 0u;
    std::uint32_t col_beg = 0u;
    std::uint32_t cols = 0u;
};

// Uploads a 2D submatrix tile to gpu (zero-copy when full width, otherwise packs via scratch).
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] bool upload_tile(vkrt::BufferSlice gpu,
                               vkrt::HostView<T, 2u> host,
                               Tile2D tile,
                               std::vector<std::remove_const_t<T>>& scratch) noexcept {
    assert(tile.row_beg <= host.rows() && tile.rows <= host.rows() - tile.row_beg &&
           tile.col_beg <= host.cols() && tile.cols <= host.cols() - tile.col_beg && "upload_tile out of bounds");
    if (tile.rows == 0u || tile.cols == 0u) return true;
    if (tile.col_beg == 0u && tile.cols == host.cols()) {
        return gpu.upload(host.slice(tile.row_beg, tile.rows).as_span());
    }
    using Elem = std::remove_const_t<T>;
    const std::size_t elems = static_cast<std::size_t>(tile.rows) * tile.cols;
    if (scratch.size() < elems) scratch.resize(elems);
    for (std::uint32_t r = 0u; r < tile.rows; ++r) {
        std::memcpy(scratch.data() + static_cast<std::size_t>(r) * tile.cols,
                    host.data + static_cast<std::size_t>(tile.row_beg + r) * host.cols() + tile.col_beg,
                    static_cast<std::size_t>(tile.cols) * sizeof(Elem));
    }
    return gpu.upload(std::span<const Elem>{scratch.data(), elems});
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
    const std::size_t elems = static_cast<std::size_t>(tile.rows) * tile.cols;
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

// Splits [0, total) across `slots` in chunks of `chunk` items, calling fn(slot, beg, len) on each worker.
template <std::ranges::random_access_range Slots, typename ChunkFn>
    requires std::ranges::sized_range<Slots>
[[nodiscard]] bool for_chunks(Slots&& slots,
                              std::uint32_t total,
                              std::uint32_t chunk,
                              ChunkFn&& fn) noexcept {
    const std::size_t n_slots = std::ranges::size(slots);
    if (n_slots == 0u || total == 0u) return true;
    assert(chunk > 0u && "for_chunks requires positive chunk size");
    std::atomic<std::uint32_t> next{0u};
    std::atomic<bool> ok{true};

    auto worker = [&](std::size_t idx) noexcept {
        auto&& slot = slots[idx];
        while (ok.load(std::memory_order_relaxed)) {
            const std::uint32_t beg = next.fetch_add(chunk, std::memory_order_relaxed);
            if (beg >= total) break;
            if (!detail::invoke_chunk([&](std::uint32_t b, std::uint32_t l) noexcept { return fn(slot, b, l); },
                                      beg, std::min(chunk, total - beg))) {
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

} // namespace vkstream
