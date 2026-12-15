#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>

namespace vkrt {

struct BufferImpl;

// Typed 64-bit GPU Buffer Device Address (0 overhead, compile-time element & const safety).
template <typename T>
struct DevicePtr {
    std::uint64_t raw = 0;

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return raw != 0ULL; }

    // Allows implicit widening from DevicePtr<T> to DevicePtr<const T>.
    constexpr operator DevicePtr<const T>() const noexcept
        requires (!std::is_const_v<T>)
    {
        return DevicePtr<const T>{raw};
    }

    // Advances the device pointer by count elements of T.
    [[nodiscard]] constexpr DevicePtr operator+(std::size_t count) const noexcept {
        return DevicePtr{raw + count * sizeof(T)};
    }
};

static_assert(sizeof(DevicePtr<float>) == 8 && alignof(DevicePtr<float>) == 8);
static_assert(std::is_trivially_copyable_v<DevicePtr<float>>);

// Non-owning sub-range of a GPU buffer carrying the opaque BufferImpl* for copy/fill/indirect/transfer ops.
struct BufferSlice {
    const BufferImpl* impl = nullptr;
    std::size_t offset = 0;
    std::size_t bytes = 0;
    std::uint64_t addr = 0;

    [[nodiscard]] constexpr bool empty() const noexcept { return bytes == 0 || impl == nullptr; }

    // Returns a typed device pointer at the start of this slice.
    template <typename T>
    [[nodiscard]] constexpr DevicePtr<T> ptr() const noexcept {
        return DevicePtr<T>{addr};
    }

    // Carves a sub-range from this slice (length == 0 selects the remainder).
    [[nodiscard]] constexpr BufferSlice slice(std::size_t byte_offset, std::size_t byte_len = 0) const noexcept {
        assert(byte_offset <= bytes && "BufferSlice::slice offset out of bounds");
        const std::size_t avail = bytes - byte_offset;
        const std::size_t len = (byte_len == 0) ? avail : byte_len;
        assert(len <= avail && "BufferSlice::slice length out of bounds");
        return BufferSlice{impl, offset + byte_offset, len, addr + byte_offset};
    }

    // Returns the persistent CPU mapping for host-visible slices (nullptr for VRAM-only buffers).
    [[nodiscard]] std::byte* mapped_bytes() const noexcept;
    [[nodiscard]] bool is_coherent() const noexcept;
    [[nodiscard]] bool is_cached() const noexcept;

    // Copies host bytes into this slice synchronously.
    [[nodiscard]] bool upload(std::span<const std::byte> src, std::size_t dst_offset = 0) const noexcept;

    // Copies any contiguous range of trivially-copyable elements into this slice synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool upload(const R& src, std::size_t dst_offset = 0) const noexcept {
        return upload(std::as_bytes(std::span{src}), dst_offset);
    }

    // Copies bytes from this slice back into a host span synchronously.
    [[nodiscard]] bool download(std::span<std::byte> dst, std::size_t src_offset = 0) const noexcept;

    // Copies elements from this slice back into any mutable contiguous range synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  !std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool download(R&& dst, std::size_t src_offset = 0) const noexcept {
        return download(std::as_writable_bytes(std::span{dst}), src_offset);
    }
};

// N-dimensional row-major CPU view (mirrors DeviceView<T, Rank>).
template <typename T, std::size_t Rank = 1u>
    requires (Rank >= 1u)
struct HostView {
    T* data = nullptr;
    std::array<std::uint32_t, Rank> shape{};

    constexpr HostView() noexcept = default;

    template <std::convertible_to<std::uint32_t>... Dims>
        requires (sizeof...(Dims) == Rank)
    constexpr HostView(T* ptr, Dims... dims) noexcept
        : data(ptr), shape{static_cast<std::uint32_t>(dims)...} {}

    template <typename R, std::convertible_to<std::uint32_t>... Dims>
        requires (sizeof...(Dims) == Rank &&
                  std::ranges::contiguous_range<R> &&
                  std::ranges::sized_range<R> &&
                  std::ranges::borrowed_range<R> &&
                  std::is_convertible_v<std::remove_pointer_t<decltype(std::ranges::data(std::declval<R&>()))>(*)[], T(*)[]>)
    constexpr HostView(R&& range, Dims... dims) noexcept
        : data(std::ranges::data(range)), shape{static_cast<std::uint32_t>(dims)...} {
        assert(std::ranges::size(range) >= size() && "HostView range smaller than shape");
    }

    constexpr operator HostView<const T, Rank>() const noexcept
        requires (!std::is_const_v<T>)
    {
        HostView<const T, Rank> out{};
        out.data = data;
        out.shape = shape;
        return out;
    }

    [[nodiscard]] constexpr std::uint32_t extent(std::size_t axis) const noexcept { return shape[axis]; }
    [[nodiscard]] constexpr std::uint32_t outer() const noexcept { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t len() const noexcept requires (Rank == 1u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t rows() const noexcept requires (Rank == 2u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t cols() const noexcept requires (Rank == 2u) { return shape[1]; }

    [[nodiscard]] constexpr std::size_t slice_elems() const noexcept {
        std::size_t n = 1u;
        for (std::size_t axis = 1u; axis < Rank; ++axis) n *= shape[axis];
        return n;
    }

    [[nodiscard]] constexpr std::size_t slice_bytes() const noexcept { return slice_elems() * sizeof(T); }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return static_cast<std::size_t>(shape[0]) * slice_elems(); }
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return size() * sizeof(T); }
    [[nodiscard]] constexpr bool empty() const noexcept { return data == nullptr || size() == 0u; }
    [[nodiscard]] constexpr std::span<T> as_span() const noexcept { return {data, size()}; }

    [[nodiscard]] constexpr HostView slice(std::uint32_t first, std::uint32_t count) const noexcept {
        assert(first <= shape[0] && count <= shape[0] - first && "HostView::slice out of bounds");
        HostView out = *this;
        out.data = data + static_cast<std::size_t>(first) * slice_elems();
        out.shape[0] = count;
        return out;
    }
};

template <typename T, std::convertible_to<std::uint32_t>... Dims>
HostView(T*, Dims...) -> HostView<T, sizeof...(Dims)>;

template <typename R, std::convertible_to<std::uint32_t>... Dims>
    requires (std::ranges::contiguous_range<R> && std::ranges::sized_range<R> && std::ranges::borrowed_range<R>)
HostView(R&&, Dims...)
    -> HostView<std::remove_pointer_t<decltype(std::ranges::data(std::declval<R&>()))>, sizeof...(Dims)>;

// N-dimensional row-major GPU view matching Slang DeviceView<T, Rank> (8 + 4*Rank B scalar layout).
template <typename T = float, std::size_t Rank = 1u>
    requires (Rank >= 1u)
struct DeviceView {
    static constexpr std::uint32_t kScalarBytes = 8u + static_cast<std::uint32_t>(Rank) * 4u;
    static constexpr std::uint32_t kScalarAlign = 8u;
    std::uint64_t data = 0;
    std::array<std::uint32_t, Rank> shape{};

    constexpr operator DeviceView<const T, Rank>() const noexcept
        requires (!std::is_const_v<T>)
    {
        return {data, shape};
    }

    [[nodiscard]] constexpr std::uint32_t extent(std::size_t axis) const noexcept { return shape[axis]; }
    [[nodiscard]] constexpr std::uint32_t outer() const noexcept { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t len() const noexcept requires (Rank == 1u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t rows() const noexcept requires (Rank == 2u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t cols() const noexcept requires (Rank == 2u) { return shape[1]; }

    [[nodiscard]] constexpr std::size_t slice_elems() const noexcept {
        std::size_t n = 1u;
        for (std::size_t axis = 1u; axis < Rank; ++axis) n *= shape[axis];
        return n;
    }

    template <typename U = T>
    [[nodiscard]] constexpr std::size_t slice_bytes() const noexcept { return slice_elems() * sizeof(U); }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return static_cast<std::size_t>(shape[0]) * slice_elems(); }

    template <typename U = T>
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return size() * sizeof(U); }

    [[nodiscard]] constexpr bool empty() const noexcept { return data == 0 || size() == 0u; }

    template <typename U = T>
    [[nodiscard]] constexpr DeviceView slice(std::uint32_t first, std::uint32_t count) const noexcept {
        assert(first <= shape[0] && count <= shape[0] - first && "DeviceView::slice out of bounds");
        DeviceView out = *this;
        out.data = data + static_cast<std::uint64_t>(first) * slice_bytes<U>();
        out.shape[0] = count;
        return out;
    }

    template <typename U = T, std::convertible_to<std::uint32_t>... Dims>
        requires (sizeof...(Dims) == Rank)
    [[nodiscard]] static constexpr DeviceView from(BufferSlice slice, Dims... dims) noexcept {
        const DeviceView v{slice.addr, {static_cast<std::uint32_t>(dims)...}};
        assert(v.template bytes<U>() <= slice.bytes && "DeviceView::from out of slice bounds");
        return v;
    }
};

static_assert(offsetof(DeviceView<float>, data) == 0u && offsetof(DeviceView<float>, shape) == 8u);
static_assert(sizeof(DeviceView<float, 1u>) == 16u && sizeof(DeviceView<float, 2u>) == 16u);
static_assert(std::is_aggregate_v<DeviceView<float>> && std::is_trivially_copyable_v<DeviceView<float>>);
static_assert(std::is_convertible_v<DeviceView<float, 2u>, DeviceView<const float, 2u>>);

namespace slang {
using DeviceAddr = std::uint64_t;
using vkrt::DeviceView;
} // namespace slang

// Move-only RAII owner of a raw Vulkan buffer + memory allocation behind the Vulkan firewall.
class RawBuffer {
public:
    RawBuffer() noexcept = default;
    RawBuffer(std::unique_ptr<BufferImpl> impl, std::uint64_t device_addr, std::size_t byte_len) noexcept;

    [[nodiscard]] std::uint64_t addr() const noexcept { return _addr; }
    [[nodiscard]] std::size_t bytes() const noexcept { return _bytes; }
    [[nodiscard]] bool empty() const noexcept { return _bytes == 0 || !_impl; }
    // Exposes the opaque backend handle for internal copy/fill/indirect ops without friend declarations.
    [[nodiscard]] const BufferImpl* impl() const noexcept { return _impl.get(); }

    // Returns a non-owning sub-slice of this buffer (length == 0 selects the remainder).
    [[nodiscard]] BufferSlice slice(std::size_t byte_offset = 0, std::size_t byte_len = 0) const noexcept {
        assert(byte_offset <= _bytes && "BufferSlice offset out of bounds");
        const std::size_t avail = _bytes - byte_offset;
        const std::size_t len = (byte_len == 0) ? avail : byte_len;
        assert(len <= avail && "BufferSlice length out of bounds");
        return BufferSlice{_impl.get(), byte_offset, len, _addr + byte_offset};
    }

    [[nodiscard]] std::byte* mapped_bytes() noexcept { return slice().mapped_bytes(); }
    [[nodiscard]] const std::byte* mapped_bytes() const noexcept { return slice().mapped_bytes(); }
    [[nodiscard]] bool is_coherent() const noexcept { return slice().is_coherent(); }
    [[nodiscard]] bool is_cached() const noexcept { return slice().is_cached(); }

    // Implicitly views an lvalue RawBuffer as a full-range BufferSlice (rvalues deleted to prevent dangling).
    operator BufferSlice() const & noexcept { return slice(); }
    operator BufferSlice() const && = delete;

    // Copies any contiguous range of trivially-copyable elements into this buffer synchronously.
    template <std::ranges::contiguous_range R>
        requires std::is_trivially_copyable_v<std::ranges::range_value_t<R>>
    [[nodiscard]] bool upload(const R& src, std::size_t dst_offset = 0) noexcept {
        return slice().upload(std::as_bytes(std::span{src}), dst_offset);
    }

    // Copies elements from this buffer back into any mutable contiguous range synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool download(R&& dst, std::size_t src_offset = 0) const noexcept {
        return slice().download(std::as_writable_bytes(std::span{dst}), src_offset);
    }

private:
    struct ImplDeleter {
        // Releases the underlying Vulkan buffer and device memory allocation.
        void operator()(BufferImpl* ptr) const noexcept;
    };

    std::unique_ptr<BufferImpl, ImplDeleter> _impl{};
    std::uint64_t _addr = 0;
    std::size_t _bytes = 0;
};

// Move-only typed RAII GPU buffer with zero-overhead DevicePtr<T> access and typed host transfers.
template <typename T>
    requires std::is_trivially_copyable_v<T>
class Buffer {
public:
    Buffer() noexcept = default;
    explicit Buffer(RawBuffer raw) noexcept : _raw(std::move(raw)) {}

    [[nodiscard]] std::uint64_t addr() const noexcept { return _raw.addr(); }
    [[nodiscard]] std::size_t size() const noexcept { return _raw.bytes() / sizeof(T); }
    [[nodiscard]] std::size_t bytes() const noexcept { return _raw.bytes(); }
    [[nodiscard]] bool empty() const noexcept { return _raw.empty(); }
    [[nodiscard]] const BufferImpl* impl() const noexcept { return _raw.impl(); }
    [[nodiscard]] const RawBuffer& raw() const noexcept { return _raw; }
    [[nodiscard]] RawBuffer& raw() noexcept { return _raw; }

    [[nodiscard]] DevicePtr<T> ptr(std::size_t elem_offset = 0) noexcept {
        assert(elem_offset <= size() && "DevicePtr offset out of bounds");
        return DevicePtr<T>{_raw.addr() + elem_offset * sizeof(T)};
    }

    [[nodiscard]] DevicePtr<const T> cptr(std::size_t elem_offset = 0) const noexcept {
        assert(elem_offset <= size() && "DevicePtr offset out of bounds");
        return DevicePtr<const T>{_raw.addr() + elem_offset * sizeof(T)};
    }

    // Returns a host-mapped typed span (empty when not host-visible).
    [[nodiscard]] std::span<T> mapped() noexcept {
        std::byte* base = _raw.mapped_bytes();
        return base ? std::span<T>{reinterpret_cast<T*>(base), size()} : std::span<T>{};
    }

    [[nodiscard]] std::span<const T> mapped() const noexcept {
        const std::byte* base = _raw.mapped_bytes();
        return base ? std::span<const T>{reinterpret_cast<const T*>(base), size()} : std::span<const T>{};
    }

    // Returns a BufferSlice covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] BufferSlice slice(std::size_t elem_offset = 0, std::size_t elem_count = 0) const noexcept {
        return _raw.slice(elem_offset * sizeof(T), elem_count * sizeof(T));
    }

    // Returns a 1D DeviceView<T> covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] DeviceView<std::remove_cv_t<T>, 1u> view(std::size_t elem_offset = 0,
                                                           std::size_t elem_count = 0) const noexcept {
        const std::size_t total = size();
        assert(elem_offset <= total && "Buffer::view offset out of bounds");
        const std::size_t avail = total - elem_offset;
        const std::size_t len = (elem_count == 0) ? avail : elem_count;
        assert(len <= avail && len <= UINT32_MAX && "Buffer::view length out of bounds");
        return {_raw.addr() + elem_offset * sizeof(T), {static_cast<std::uint32_t>(len)}};
    }

    // Implicitly views an lvalue Buffer<T> as a BufferSlice, DevicePtr<T>, or 1D DeviceView<T> (rvalues deleted).
    operator BufferSlice() const & noexcept { return slice(); }
    operator BufferSlice() const && = delete;
    operator DevicePtr<std::remove_cv_t<T>>() const & noexcept { return DevicePtr<std::remove_cv_t<T>>{_raw.addr()}; }
    operator DevicePtr<std::remove_cv_t<T>>() const && = delete;
    operator DeviceView<std::remove_cv_t<T>, 1u>() const & noexcept { return view(); }
    operator DeviceView<std::remove_cv_t<T>, 1u>() const && = delete;

    // Uploads elements from host memory synchronously.
    [[nodiscard]] bool upload(std::span<const T> src, std::size_t elem_offset = 0) noexcept {
        return _raw.upload(std::as_bytes(src), elem_offset * sizeof(T));
    }

    // Downloads elements back into host memory synchronously.
    [[nodiscard]] bool download(std::span<T> dst, std::size_t elem_offset = 0) const noexcept {
        return _raw.download(std::as_writable_bytes(dst), elem_offset * sizeof(T));
    }

private:
    RawBuffer _raw{};
};

static_assert(std::is_convertible_v<const RawBuffer&, BufferSlice>);
static_assert(!std::is_convertible_v<RawBuffer&&, BufferSlice>);
static_assert(std::is_convertible_v<const Buffer<float>&, BufferSlice>);
static_assert(!std::is_convertible_v<Buffer<float>&&, BufferSlice>);
static_assert(std::is_convertible_v<const Buffer<float>&, DevicePtr<float>>);
static_assert(!std::is_convertible_v<Buffer<float>&&, DevicePtr<float>>);
static_assert(!std::is_convertible_v<std::uint64_t, DevicePtr<float>>);
static_assert(std::is_convertible_v<const Buffer<float>&, DeviceView<float>>);
static_assert(!std::is_convertible_v<Buffer<float>&&, DeviceView<float>>);

} // namespace vkrt
