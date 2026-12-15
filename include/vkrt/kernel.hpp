#pragma once

#include <vkrt/buffer.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vkrt {

class ComputeDevice;
class ScopedBatchAsync;
struct LaneImpl;

// Maximum push-constant payload supported by the runtime (validated against GPU maxPushConstantsSize at runtime).
inline constexpr std::uint32_t kMaxPushBytes = 256u;

// Constrains kernel uniform arguments to 32-bit+ trivially copyable scalar-layout types.
template <typename T>
concept PushArg = std::is_trivially_copyable_v<T> && (sizeof(T) >= 4u);

// Constrains top-level kernel push-constant blocks to structured In/Out parameter structs.
template <typename T>
concept PushStruct = PushArg<T> && std::is_class_v<T>;

// 3D compute workgroup dispatch grid.
struct Grid {
    std::uint32_t x = 1u;
    std::uint32_t y = 1u;
    std::uint32_t z = 1u;

    // Computes workgroup counts covering count elements (wraps X onto Y above Vulkan's 65535 X limit).
    [[nodiscard]] static constexpr Grid workgroups(std::uint32_t count, std::uint32_t block_size) noexcept {
        constexpr std::uint32_t kMaxGridX = 65535u;
        const std::uint32_t total_wg = (count + block_size - 1u) / block_size;
        return {std::min(total_wg, kMaxGridX), (total_wg + kMaxGridX - 1u) / kMaxGridX, 1u};
    }
};

// GPU-side 3D dispatch grid: a VRAM slice holding 3 uint32_t workgroup counts [x, y, z].
struct GpuGrid {
    BufferSlice slice{};

    constexpr GpuGrid() noexcept = default;
    constexpr explicit GpuGrid(BufferSlice s) noexcept : slice(s) {
        assert((slice.empty() || (slice.bytes >= 3u * sizeof(std::uint32_t) && (slice.offset % 4u) == 0u)) &&
               "GpuGrid requires 4-byte aligned slice of at least 3 uint32_t elements");
    }
    constexpr explicit GpuGrid(const Buffer<std::uint32_t>& buf, std::size_t elem_offset = 0) noexcept
        : GpuGrid(buf.slice(elem_offset)) {}
    template <typename T>
        requires (!std::same_as<std::remove_cv_t<T>, std::uint32_t>)
    explicit GpuGrid(const Buffer<T>&) = delete;

    [[nodiscard]] constexpr bool empty() const noexcept { return slice.empty(); }
    [[nodiscard]] constexpr DevicePtr<std::uint32_t> ptr() const noexcept { return slice.ptr<std::uint32_t>(); }
    constexpr operator DevicePtr<std::uint32_t>() const noexcept { return ptr(); }
};

static_assert(std::is_convertible_v<GpuGrid, DevicePtr<std::uint32_t>>);
static_assert(!std::is_constructible_v<GpuGrid, const Buffer<float>&>);

// Optional profiler metadata attached to a kernel dispatch.
struct ProfTag {
    std::uint64_t bytes = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
};

// Optional barrier and profiler metadata attached to a single kernel dispatch.
struct DispatchOpts {
    bool barrier_after = true;
    ProfTag prof{};
};

namespace detail {

template <typename T>
concept HasScalarLayout = requires {
    { T::kScalarBytes } -> std::convertible_to<std::uint32_t>;
    { T::kScalarAlign } -> std::convertible_to<std::uint32_t>;
};

} // namespace detail

// Returns the unpadded Vulkan scalar-block byte size of PushArg T.
template <PushArg T>
[[nodiscard]] consteval std::uint32_t scalar_bytes() noexcept {
    if constexpr (detail::HasScalarLayout<T>) {
        static_assert(T::kScalarBytes <= sizeof(T), "kScalarBytes cannot exceed C++ sizeof(T)");
        return static_cast<std::uint32_t>(T::kScalarBytes);
    } else {
        return static_cast<std::uint32_t>(sizeof(T));
    }
}

// Returns the Vulkan scalar-block byte alignment of PushArg T.
template <PushArg T>
[[nodiscard]] consteval std::uint32_t scalar_align() noexcept {
    if constexpr (detail::HasScalarLayout<T>) {
        static_assert(T::kScalarAlign <= alignof(T), "kScalarAlign cannot exceed C++ alignof(T)");
        return static_cast<std::uint32_t>(T::kScalarAlign);
    } else {
        return static_cast<std::uint32_t>(alignof(T));
    }
}

// Computes per-argument byte offsets in Vulkan scalar block layout at compile time.
template <PushArg... Args>
[[nodiscard]] consteval std::array<std::uint32_t, sizeof...(Args)> push_offsets() noexcept {
    std::array<std::uint32_t, sizeof...(Args)> offsets{};
    if constexpr (sizeof...(Args) > 0u) {
        std::uint32_t cursor = 0u;
        std::size_t idx = 0;
        auto place = [&]<typename T>() noexcept {
            constexpr std::uint32_t align = scalar_align<T>();
            cursor = (cursor + align - 1u) & ~(align - 1u);
            offsets[idx++] = cursor;
            cursor += scalar_bytes<T>();
        };
        (place.template operator()<Args>(), ...);
    }
    return offsets;
}

// Computes the total Vulkan scalar block push-constant size for Args... at compile time.
template <PushArg... Args>
[[nodiscard]] consteval std::uint32_t push_layout_bytes() noexcept {
    std::uint32_t cursor = 0u;
    if constexpr (sizeof...(Args) > 0u) {
        auto advance = [&]<typename T>() noexcept {
            constexpr std::uint32_t align = scalar_align<T>();
            cursor = (cursor + align - 1u) & ~(align - 1u);
            cursor += scalar_bytes<T>();
        };
        (advance.template operator()<Args>(), ...);
    }
    return cursor;
}

// Compile-time-sized scalar-layout push-constant buffer (zero runtime alignment math).
struct ScalarPush {
    alignas(8) std::array<std::byte, kMaxPushBytes> data{};
    std::uint32_t size = 0u;

    // Packs typed arguments directly into their compile-time scalar-block offsets.
    template <PushArg... Args>
    [[nodiscard]] static ScalarPush pack(const Args&... args) noexcept {
        constexpr std::uint32_t kTotal = push_layout_bytes<Args...>();
        static_assert(kTotal <= kMaxPushBytes, "Push constants exceed kMaxPushBytes (256 B)");
        ScalarPush out{};
        out.size = kTotal;
        if constexpr (sizeof...(Args) > 0u) {
            constexpr auto kOffsets = push_offsets<Args...>();
            auto write_all = [&]<std::size_t... Is>(std::index_sequence<Is...>) noexcept {
                ((std::memcpy(out.data.data() + kOffsets[Is], &args, scalar_bytes<Args>())), ...);
            };
            write_all(std::index_sequence_for<Args...>{});
        }
        return out;
    }
};

// Compile-time kernel descriptor supporting 0..N structured push-constant blocks (<= 256 B total).
template <PushStruct... Blocks>
struct KernelSpec {
    static constexpr std::size_t kArity = sizeof...(Blocks);
    static constexpr std::uint32_t kPushBytes = push_layout_bytes<Blocks...>();
    static constexpr std::array<std::uint32_t, sizeof...(Blocks)> kOffsets = push_offsets<Blocks...>();
    static_assert(kPushBytes <= kMaxPushBytes, "KernelSpec push constants exceed kMaxPushBytes (256 B)");

    using ArgsTuple = std::tuple<Blocks...>;
    template <std::size_t I>
        requires (I < sizeof...(Blocks))
    using Arg = std::tuple_element_t<I, ArgsTuple>;

    std::span<const std::uint32_t> spirv{};
    const char* name = "kernel";
    bool pin_subgroup = true;
    Grid workgroup{1u, 1u, 1u};

    // Returns a copy of this spec with subgroup-size pinning disabled (preserves derived kernel type).
    template <typename Self>
    [[nodiscard]] constexpr Self unpinned(this Self self) noexcept {
        self.pin_subgroup = false;
        return self;
    }

    // Computes workgroup counts covering count threads using this kernel's [numthreads(X, 1, 1)].
    [[nodiscard]] constexpr Grid workgroups(std::uint32_t count) const noexcept { return Grid::workgroups(count, workgroup.x); }

    // Dispatches this compute kernel directly on grid (or using a GPU-side GpuGrid).
    void launch(ComputeDevice& dev, Grid grid, const Blocks&... blocks) const noexcept;
    void launch(ComputeDevice& dev, Grid grid, DispatchOpts opts, const Blocks&... blocks) const noexcept;
    void launch(ComputeDevice& dev, GpuGrid grid, const Blocks&... blocks) const noexcept;
    void launch(ComputeDevice& dev, GpuGrid grid, DispatchOpts opts, const Blocks&... blocks) const noexcept;

    // Records this compute kernel into an async thread-local batch (lock-free recording).
    void launch(ScopedBatchAsync& batch, Grid grid, const Blocks&... blocks) const noexcept;
    void launch(ScopedBatchAsync& batch, Grid grid, DispatchOpts opts, const Blocks&... blocks) const noexcept;
    void launch(ScopedBatchAsync& batch, GpuGrid grid, const Blocks&... blocks) const noexcept;
    void launch(ScopedBatchAsync& batch, GpuGrid grid, DispatchOpts opts, const Blocks&... blocks) const noexcept;
};

// KernelSpec paired with a generated named-parameter aggregate ArgsT (exposing .tie()).
template <typename ArgsT, PushStruct... Blocks>
struct Kernel : KernelSpec<Blocks...> {
    using Args = ArgsT;
    using KernelSpec<Blocks...>::launch;

    void launch(ComputeDevice& dev, Grid grid, const Args& args) const noexcept;
    void launch(ComputeDevice& dev, Grid grid, DispatchOpts opts, const Args& args) const noexcept;
    void launch(ComputeDevice& dev, GpuGrid grid, const Args& args) const noexcept;
    void launch(ComputeDevice& dev, GpuGrid grid, DispatchOpts opts, const Args& args) const noexcept;

    void launch(ScopedBatchAsync& batch, Grid grid, const Args& args) const noexcept;
    void launch(ScopedBatchAsync& batch, Grid grid, DispatchOpts opts, const Args& args) const noexcept;
    void launch(ScopedBatchAsync& batch, GpuGrid grid, const Args& args) const noexcept;
    void launch(ScopedBatchAsync& batch, GpuGrid grid, DispatchOpts opts, const Args& args) const noexcept;
};

// Untyped low-level dispatch hooks implemented inside device.cpp behind the Vulkan firewall.
void dispatch_raw(ComputeDevice& dev, std::uint32_t slot, const ScalarPush& push,
                  Grid grid, BufferSlice indirect_slice, DispatchOpts opts) noexcept;
void dispatch_raw_lane(ComputeDevice& dev, LaneImpl* lane, std::uint32_t slot, const ScalarPush& push,
                       Grid grid, BufferSlice indirect_slice, DispatchOpts opts) noexcept;

} // namespace vkrt
