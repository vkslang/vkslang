#pragma once

#include <vkrt/arena.hpp>
#include <vkrt/buffer.hpp>
#include <vkrt/kernel.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>

namespace vkrt {

struct DeviceImpl;
struct LaneImpl;
class ComputeDevice;

// Default lazy scratch arena capacity (16 MiB) for vkrt::eval(dev, fn) and dev.scoped_batch().
inline constexpr std::size_t kDefaultArenaBytes = 16ULL << 20;

// Default per-slot scratch capacity (4 MiB x 4 ring slots = 16 MiB) for ScopedBatchAsync.
inline constexpr std::size_t kDefaultAsyncArenaBytes = kDefaultArenaBytes / 4u;

// Lightweight GPU timeline token returned by ScopedBatchAsync::submit() for host or GPU waits.
struct Ticket {
    std::uint32_t lane_id = 0u;
    std::uint64_t step = 0u;

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return step != 0u; }
};

// Non-movable RAII compute batch scope (symmetrical begin/flush or explicit async submit).
class Batch final {
public:
    explicit Batch(ComputeDevice& dev) noexcept;
    ~Batch() noexcept;

    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    Batch(Batch&&) = delete;
    Batch& operator=(Batch&&) = delete;

    // Submits recorded work asynchronously without waiting and returns its timeline step.
    [[nodiscard]] std::uint64_t submit_async() noexcept;

    // Submits recorded work and waits for GPU completion.
    void flush() noexcept;

private:
    ComputeDevice& _dev;
    bool _owns_batch = false;
    bool _submitted = false;
};

// Non-movable synchronous RAII compute batch + ScratchArena guard (flushes GPU work before rewinding arena).
class ScopedBatch final {
public:
    ScopedBatch(ComputeDevice& dev, ScratchArena& arena) noexcept;
    ~ScopedBatch() noexcept;

    ScopedBatch(const ScopedBatch&) = delete;
    ScopedBatch& operator=(const ScopedBatch&) = delete;
    ScopedBatch(ScopedBatch&&) = delete;
    ScopedBatch& operator=(ScopedBatch&&) = delete;

    // Allocates count uninitialized elements of T from the arena with 256-byte alignment (0 ns bump).
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] ArenaView<T> alloc(std::size_t count) noexcept {
        return _scope.alloc<T>(count);
    }

    // Allocates count 4-byte elements of T from the arena and fills them with init inside this batch.
    template <typename T>
        requires (std::is_trivially_copyable_v<T> && sizeof(T) == 4u)
    [[nodiscard]] ArenaView<T> alloc(std::size_t count, std::type_identity_t<T> init,
                                     bool barrier_after = true) noexcept;

    // Submits recorded work and waits for GPU completion while keeping the arena scope active.
    void flush() noexcept;

private:
    ComputeDevice& _dev;
    ArenaScope _scope;
    bool _owns_batch = false;
};

// Hardware classification of a physical Vulkan device.
enum class DeviceKind : std::uint8_t {
    Discrete = 0,
    Integrated = 1,
    Cpu = 2,
    Other = 3,
};

// Descriptor for one zero-copy DMA copy inside a batched async transfer submission.
struct TransferCopy {
    BufferSlice src{};
    BufferSlice dst{};
};

// Non-movable RAII async compute batch backed by a pooled thread-local command lane + 4-slot ring arena.
// Recording (alloc/launch/fill/copy) is completely lock-free across threads; submit() / ~ScopedBatchAsync()
// submits without blocking the CPU and returns a Ticket for optional host or GPU-side waits.
class ScopedBatchAsync final {
public:
    explicit ScopedBatchAsync(ComputeDevice& dev, std::size_t min_arena_bytes = kDefaultAsyncArenaBytes) noexcept;
    ~ScopedBatchAsync() noexcept;

    ScopedBatchAsync(const ScopedBatchAsync&) = delete;
    ScopedBatchAsync& operator=(const ScopedBatchAsync&) = delete;
    ScopedBatchAsync(ScopedBatchAsync&&) = delete;
    ScopedBatchAsync& operator=(ScopedBatchAsync&&) = delete;

    // Allocates count uninitialized elements of T from this batch's ring-arena slot (0 ns bump).
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] ArenaView<T> alloc(std::size_t count) noexcept {
        if (count == 0u) return {};
        const BufferSlice slice = alloc_arena_bytes(count * sizeof(T));
        return slice.empty() ? ArenaView<T>{} : ArenaView<T>{slice, count};
    }

    // Allocates count 4-byte elements of T from this batch's ring-arena slot and fills them with init.
    template <typename T>
        requires (std::is_trivially_copyable_v<T> && sizeof(T) == 4u)
    [[nodiscard]] ArenaView<T> alloc(std::size_t count, std::type_identity_t<T> init,
                                     bool barrier_after = true) noexcept {
        ArenaView<T> view = alloc<T>(count);
        if (!view.empty()) fill(view.slice(), std::bit_cast<std::uint32_t>(init), barrier_after);
        return view;
    }

    // Records a structured (0..N block) compute kernel into this async batch (lock-free).
    template <PushStruct... Blocks>
    void launch(const KernelSpec<Blocks...>& spec, Grid grid, DispatchOpts opts,
                const std::type_identity_t<Blocks>&... blocks) noexcept;

    template <PushStruct... Blocks>
    void launch(const KernelSpec<Blocks...>& spec, Grid grid,
                const std::type_identity_t<Blocks>&... blocks) noexcept {
        launch(spec, grid, DispatchOpts{}, blocks...);
    }

    template <PushStruct... Blocks>
    void launch_indirect(const KernelSpec<Blocks...>& spec, BufferSlice indirect_slice, DispatchOpts opts,
                         const std::type_identity_t<Blocks>&... blocks) noexcept;

    template <PushStruct... Blocks>
    void launch_indirect(const KernelSpec<Blocks...>& spec, BufferSlice indirect_slice,
                         const std::type_identity_t<Blocks>&... blocks) noexcept {
        launch_indirect(spec, indirect_slice, DispatchOpts{}, blocks...);
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch(const Kernel<ArgsT, Blocks...>& spec, Grid grid, DispatchOpts opts,
                const std::type_identity_t<ArgsT>& args) noexcept {
        std::apply([&](const Blocks&... blocks) noexcept { launch(spec, grid, opts, blocks...); }, args.tie());
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch(const Kernel<ArgsT, Blocks...>& spec, Grid grid,
                const std::type_identity_t<ArgsT>& args) noexcept {
        launch(spec, grid, DispatchOpts{}, args);
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch_indirect(const Kernel<ArgsT, Blocks...>& spec, BufferSlice indirect_slice, DispatchOpts opts,
                         const std::type_identity_t<ArgsT>& args) noexcept {
        std::apply([&](const Blocks&... blocks) noexcept { launch_indirect(spec, indirect_slice, opts, blocks...); }, args.tie());
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch_indirect(const Kernel<ArgsT, Blocks...>& spec, BufferSlice indirect_slice,
                         const std::type_identity_t<ArgsT>& args) noexcept {
        launch_indirect(spec, indirect_slice, DispatchOpts{}, args);
    }

    // Fills a 4-byte-aligned GPU buffer slice with a 32-bit pattern inside this async batch.
    void fill(BufferSlice dst, std::uint32_t pattern = 0u, bool barrier_after = true) noexcept;

    // Copies bytes between two GPU buffer slices inside this async batch.
    void copy(BufferSlice src, BufferSlice dst, bool barrier_after = true, bool barrier_before = false) noexcept;

    // Copies multiple GPU buffer slice pairs inside this async batch.
    void copy(std::span<const TransferCopy> copies, bool barrier_after = true, bool barrier_before = false) noexcept;

    // Orders this batch's GPU submission behind a previously submitted Ticket without blocking the CPU.
    void wait_on_gpu(Ticket ticket) noexcept;

    // Orders this batch's GPU submission behind an async transfer timeline step without blocking the CPU.
    void wait_transfer_on_gpu(std::uint64_t transfer_step) noexcept;

    // Submits recorded commands asynchronously, returns the lane to the pool, and returns its Ticket (idempotent).
    [[nodiscard]] Ticket submit() noexcept;

private:
    [[nodiscard]] BufferSlice alloc_arena_bytes(std::size_t byte_len) noexcept;

    ComputeDevice& _dev;
    LaneImpl* _lane = nullptr;
    std::uint32_t _lane_id = 0u;
    Ticket _ticket{};
    bool _submitted = false;
};

// Standalone Vulkan 1.3 compute runtime behind a strict Vulkan header firewall.
class ComputeDevice {
public:
    ComputeDevice() noexcept = default;

    // Returns the number of physical Vulkan devices visible on this system.
    [[nodiscard]] static std::uint32_t device_count() noexcept;

    // Returns the hardware kind of physical device device_index without creating a logical device.
    [[nodiscard]] static DeviceKind device_kind(std::uint32_t device_index) noexcept;

    // Creates a compute device on the preferred Vulkan 1.3 GPU (discrete preferred, index override optional).
    [[nodiscard]] static ComputeDevice create(std::uint32_t device_index = UINT32_MAX) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return _impl != nullptr; }
    [[nodiscard]] std::string_view name() const noexcept;
    [[nodiscard]] DeviceKind kind() const noexcept;
    [[nodiscard]] bool is_discrete() const noexcept { return kind() == DeviceKind::Discrete; }
    [[nodiscard]] std::uint32_t subgroup_size() const noexcept;
    [[nodiscard]] std::uint32_t max_shared_mem() const noexcept;
    [[nodiscard]] std::uint32_t max_push_bytes() const noexcept;
    [[nodiscard]] bool has_coopmat() const noexcept;
    [[nodiscard]] bool has_coopmat_fp32() const noexcept;
    [[nodiscard]] bool has_memory_budget() const noexcept;
    [[nodiscard]] bool has_dedicated_transfer() const noexcept;
    [[nodiscard]] std::size_t free_vram() const noexcept;
    [[nodiscard]] std::size_t free_host_ram() const noexcept;

    // Allocates raw device-local GPU memory with a 64-bit BDA (supports indirect dispatch).
    [[nodiscard]] RawBuffer alloc_raw(std::size_t byte_len) noexcept;

    // Allocates raw host-visible pinned RAM with a 64-bit BDA (avoiding VRAM on discrete GPUs).
    [[nodiscard]] RawBuffer alloc_raw_host(std::size_t byte_len) noexcept;

    // Allocates a typed device-local GPU buffer of count elements.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] Buffer<T> alloc(std::size_t count) noexcept {
        return Buffer<T>{alloc_raw(count * sizeof(T))};
    }

    // Allocates a typed device-local GPU buffer of count 4-byte elements and fills them with init.
    template <typename T>
        requires (std::is_trivially_copyable_v<T> && sizeof(T) == 4u)
    [[nodiscard]] Buffer<T> alloc(std::size_t count, std::type_identity_t<T> init,
                                  bool barrier_after = true) noexcept {
        Buffer<T> buf = alloc<T>(count);
        if (!buf.empty()) fill(buf.slice(), std::bit_cast<std::uint32_t>(init), barrier_after);
        return buf;
    }

    // Allocates a typed host-visible pinned GPU buffer of count elements.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] Buffer<T> alloc_host(std::size_t count) noexcept {
        return Buffer<T>{alloc_raw_host(count * sizeof(T))};
    }

    // Allocates a linear ScratchArena of byte_len bytes in device-local VRAM.
    [[nodiscard]] ScratchArena alloc_arena(std::size_t byte_len) noexcept {
        return ScratchArena{alloc_raw(byte_len)};
    }

    // Returns the device's lazy default ScratchArena (allocates/grows to at least min_bytes when idle).
    [[nodiscard]] ScratchArena& default_arena(std::size_t min_bytes = kDefaultArenaBytes) noexcept;

    // Returns true if spec compiles into a valid compute pipeline on this device (cached per spec).
    template <PushStruct... Blocks>
    [[nodiscard]] bool can_compile(const KernelSpec<Blocks...>& spec) noexcept {
        const std::uint32_t slot = resolve_kernel(spec.spirv, KernelSpec<Blocks...>::kPushBytes,
                                                  spec.name, spec.pin_subgroup);
        return slot != UINT32_MAX && probe_pipeline(slot);
    }

    // Dispatches a structured (0..N block) compute kernel directly on grid in O(1).
    template <PushStruct... Blocks>
    void launch(const KernelSpec<Blocks...>& spec, Grid grid, DispatchOpts opts,
                const std::type_identity_t<Blocks>&... blocks) noexcept {
        const std::uint32_t slot = resolve_kernel(spec.spirv, KernelSpec<Blocks...>::kPushBytes,
                                                  spec.name, spec.pin_subgroup);
        if (slot == UINT32_MAX) return;
        dispatch_raw(*this, slot, ScalarPush::pack<Blocks...>(blocks...), grid, BufferSlice{}, opts);
    }

    // Dispatches a structured (0..N block) compute kernel directly on grid with default barrier options.
    template <PushStruct... Blocks>
    void launch(const KernelSpec<Blocks...>& spec, Grid grid,
                const std::type_identity_t<Blocks>&... blocks) noexcept {
        launch(spec, grid, DispatchOpts{}, blocks...);
    }

    // Dispatches a structured (0..N block) compute kernel indirectly using indirect_slice in O(1).
    template <PushStruct... Blocks>
    void launch_indirect(const KernelSpec<Blocks...>& spec, BufferSlice indirect_slice, DispatchOpts opts,
                         const std::type_identity_t<Blocks>&... blocks) noexcept {
        if (indirect_slice.empty()) return;
        const std::uint32_t slot = resolve_kernel(spec.spirv, KernelSpec<Blocks...>::kPushBytes,
                                                  spec.name, spec.pin_subgroup);
        if (slot == UINT32_MAX) return;
        dispatch_raw(*this, slot, ScalarPush::pack<Blocks...>(blocks...), Grid{1u, 1u, 1u}, indirect_slice, opts);
    }

    // Dispatches a structured (0..N block) compute kernel indirectly with default barrier options.
    template <PushStruct... Blocks>
    void launch_indirect(const KernelSpec<Blocks...>& spec, BufferSlice indirect_slice,
                         const std::type_identity_t<Blocks>&... blocks) noexcept {
        launch_indirect(spec, indirect_slice, DispatchOpts{}, blocks...);
    }

    // Dispatches a compute kernel using its generated named-parameter Args aggregate.
    template <typename ArgsT, PushStruct... Blocks>
    void launch(const Kernel<ArgsT, Blocks...>& spec, Grid grid, DispatchOpts opts,
                const std::type_identity_t<ArgsT>& args) noexcept {
        std::apply([&](const Blocks&... blocks) noexcept { launch(spec, grid, opts, blocks...); }, args.tie());
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch(const Kernel<ArgsT, Blocks...>& spec, Grid grid,
                const std::type_identity_t<ArgsT>& args) noexcept {
        launch(spec, grid, DispatchOpts{}, args);
    }

    // Dispatches a compute kernel indirectly using its generated named-parameter Args aggregate.
    template <typename ArgsT, PushStruct... Blocks>
    void launch_indirect(const Kernel<ArgsT, Blocks...>& spec, BufferSlice indirect_slice, DispatchOpts opts,
                         const std::type_identity_t<ArgsT>& args) noexcept {
        std::apply([&](const Blocks&... blocks) noexcept { launch_indirect(spec, indirect_slice, opts, blocks...); }, args.tie());
    }

    template <typename ArgsT, PushStruct... Blocks>
    void launch_indirect(const Kernel<ArgsT, Blocks...>& spec, BufferSlice indirect_slice,
                         const std::type_identity_t<ArgsT>& args) noexcept {
        launch_indirect(spec, indirect_slice, DispatchOpts{}, args);
    }

    // Opens a scoped compute batch that automatically flushes on destruction.
    [[nodiscard]] Batch batch() noexcept { return Batch{*this}; }

    // Opens a scoped synchronous compute batch + ScratchArena guard (flushes before rewinding arena).
    [[nodiscard]] ScopedBatch scoped_batch(ScratchArena& arena) noexcept { return ScopedBatch{*this, arena}; }

    // Opens a scoped synchronous compute batch backed by the device's lazy default ScratchArena.
    [[nodiscard]] ScopedBatch scoped_batch(std::size_t min_arena_bytes = kDefaultArenaBytes) noexcept {
        return ScopedBatch{*this, default_arena(min_arena_bytes)};
    }

    // Opens a thread-safe, lock-free async compute batch backed by a pooled lane + 4-slot ring arena.
    [[nodiscard]] ScopedBatchAsync scoped_batch_async(std::size_t min_arena_bytes = kDefaultAsyncArenaBytes) noexcept {
        return ScopedBatchAsync{*this, min_arena_bytes};
    }

    // Blocks the calling thread until the GPU finishes the submission identified by ticket.
    void wait(Ticket ticket) noexcept;

    // Blocks the calling thread until the default lane and all pooled async lanes have completed on the GPU.
    void wait_all() noexcept;

    // Manual batch lifecycle controls (prefer RAII Batch where possible).
    void begin_batch() noexcept;
    [[nodiscard]] bool is_batching() const noexcept;
    [[nodiscard]] std::uint64_t submit_batch_async() noexcept;
    void flush_batch() noexcept;
    // Submits any open batch (synchronously when wait=true) and immediately reopens a fresh batch.
    std::uint64_t split_batch(bool wait = false) noexcept;
    [[nodiscard]] std::uint64_t compute_step() const noexcept;
    [[nodiscard]] std::uint64_t transfer_step() const noexcept;

    // Blocks the calling thread until compute_timeline reaches timeline_step.
    void wait_compute(std::uint64_t timeline_step) noexcept;

    // Fills a 4-byte-aligned GPU buffer slice with a 32-bit pattern inside the active batch.
    void fill(BufferSlice dst, std::uint32_t pattern = 0u, bool barrier_after = true) noexcept;

    // Copies bytes between two GPU buffer slices inside the active batch (or as a one-shot transfer).
    void copy(BufferSlice src, BufferSlice dst, bool barrier_after = true, bool barrier_before = false) noexcept;

    // Copies multiple GPU buffer slice pairs inside the active batch (or as a one-shot transfer).
    void copy(std::span<const TransferCopy> copies, bool barrier_after = true, bool barrier_before = false) noexcept;

    // Submits a batch of async transfer-queue copies signaling timeline_step (waiting on optional compute step).
    [[nodiscard]] bool transfer_async(std::span<const TransferCopy> copies,
                                      std::uint64_t timeline_step,
                                      std::uint64_t wait_compute_step = 0) noexcept;

    // Blocks the calling thread until transfer_timeline reaches timeline_step.
    void wait_transfer(std::uint64_t timeline_step) noexcept;

    // Makes the next compute submission wait on the GPU until timeline_step has completed on the transfer queue.
    void wait_transfer_on_gpu(std::uint64_t timeline_step) noexcept;

    // Internal opaque backend accessor (incomplete type outside src/vkrt/).
    [[nodiscard]] DeviceImpl* impl() noexcept { return _impl.get(); }

private:
    friend class ScopedBatchAsync;

    struct DeviceDeleter {
        // Destroys the isolated Vulkan device, queues, and compiled shader pipelines.
        void operator()(DeviceImpl* ptr) const noexcept;
    };

    explicit ComputeDevice(std::unique_ptr<DeviceImpl> impl) noexcept;

    // Resolves a SPIR-V kernel in O(1) via the device LUT, registering it on first sight.
    [[nodiscard]] std::uint32_t resolve_kernel(std::span<const std::uint32_t> spirv,
                                               std::uint32_t push_bytes,
                                               const char* name,
                                               bool pin_subgroup) noexcept;

    // Ensures pipeline slot is compiled and returns true if pipeline creation succeeded.
    [[nodiscard]] bool probe_pipeline(std::uint32_t slot) noexcept;

    std::unique_ptr<DeviceImpl, DeviceDeleter> _impl{};
};

inline Batch::Batch(ComputeDevice& dev) noexcept
    : _dev(dev), _owns_batch(!dev.is_batching()) {
    if (_owns_batch) _dev.begin_batch();
}

inline Batch::~Batch() noexcept {
    if (_owns_batch && !_submitted) _dev.flush_batch();
}

inline std::uint64_t Batch::submit_async() noexcept {
    if (!_owns_batch || _submitted) return _dev.compute_step();
    _submitted = true;
    return _dev.submit_batch_async();
}

inline void Batch::flush() noexcept {
    if (!_owns_batch || _submitted) return;
    _submitted = true;
    _dev.flush_batch();
}

inline ScopedBatch::ScopedBatch(ComputeDevice& dev, ScratchArena& arena) noexcept
    : _dev(dev), _scope(arena), _owns_batch(!dev.is_batching()) {
    if (_owns_batch) _dev.begin_batch();
}

inline ScopedBatch::~ScopedBatch() noexcept {
    flush();
}

template <typename T>
    requires (std::is_trivially_copyable_v<T> && sizeof(T) == 4u)
inline ArenaView<T> ScopedBatch::alloc(std::size_t count, std::type_identity_t<T> init,
                                       bool barrier_after) noexcept {
    ArenaView<T> view = _scope.alloc<T>(count);
    if (!view.empty()) _dev.fill(view.slice(), std::bit_cast<std::uint32_t>(init), barrier_after);
    return view;
}

inline void ScopedBatch::flush() noexcept {
    if (_owns_batch) {
        _dev.flush_batch();
    } else {
        (void)_dev.split_batch(true);
    }
}

template <PushStruct... Blocks>
inline void ScopedBatchAsync::launch(const KernelSpec<Blocks...>& spec, Grid grid, DispatchOpts opts,
                                     const std::type_identity_t<Blocks>&... blocks) noexcept {
    if (_lane == nullptr) return;
    const std::uint32_t slot = _dev.resolve_kernel(spec.spirv, KernelSpec<Blocks...>::kPushBytes,
                                                   spec.name, spec.pin_subgroup);
    if (slot == UINT32_MAX) return;
    dispatch_raw_lane(_dev, _lane, slot, ScalarPush::pack<Blocks...>(blocks...), grid, BufferSlice{}, opts);
}

template <PushStruct... Blocks>
inline void ScopedBatchAsync::launch_indirect(const KernelSpec<Blocks...>& spec, BufferSlice indirect_slice,
                                              DispatchOpts opts,
                                              const std::type_identity_t<Blocks>&... blocks) noexcept {
    if (_lane == nullptr || indirect_slice.empty()) return;
    const std::uint32_t slot = _dev.resolve_kernel(spec.spirv, KernelSpec<Blocks...>::kPushBytes,
                                                   spec.name, spec.pin_subgroup);
    if (slot == UINT32_MAX) return;
    dispatch_raw_lane(_dev, _lane, slot, ScalarPush::pack<Blocks...>(blocks...), Grid{1u, 1u, 1u}, indirect_slice, opts);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch(ComputeDevice& dev, Grid grid, const Blocks&... blocks) const noexcept {
    dev.launch(*this, grid, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch(ComputeDevice& dev, Grid grid, DispatchOpts opts,
                                          const Blocks&... blocks) const noexcept {
    dev.launch(*this, grid, opts, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice,
                                                   const Blocks&... blocks) const noexcept {
    dev.launch_indirect(*this, indirect_slice, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice, DispatchOpts opts,
                                                   const Blocks&... blocks) const noexcept {
    dev.launch_indirect(*this, indirect_slice, opts, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch(ScopedBatchAsync& batch, Grid grid, const Blocks&... blocks) const noexcept {
    batch.launch(*this, grid, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch(ScopedBatchAsync& batch, Grid grid, DispatchOpts opts,
                                          const Blocks&... blocks) const noexcept {
    batch.launch(*this, grid, opts, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch_indirect(ScopedBatchAsync& batch, BufferSlice indirect_slice,
                                                   const Blocks&... blocks) const noexcept {
    batch.launch_indirect(*this, indirect_slice, blocks...);
}

template <PushStruct... Blocks>
inline void KernelSpec<Blocks...>::launch_indirect(ScopedBatchAsync& batch, BufferSlice indirect_slice,
                                                   DispatchOpts opts, const Blocks&... blocks) const noexcept {
    batch.launch_indirect(*this, indirect_slice, opts, blocks...);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch(ComputeDevice& dev, Grid grid, const Args& args) const noexcept {
    dev.launch(*this, grid, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch(ComputeDevice& dev, Grid grid, DispatchOpts opts,
                                             const Args& args) const noexcept {
    dev.launch(*this, grid, opts, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice,
                                                      const Args& args) const noexcept {
    dev.launch_indirect(*this, indirect_slice, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice, DispatchOpts opts,
                                                      const Args& args) const noexcept {
    dev.launch_indirect(*this, indirect_slice, opts, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch(ScopedBatchAsync& batch, Grid grid, const Args& args) const noexcept {
    batch.launch(*this, grid, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch(ScopedBatchAsync& batch, Grid grid, DispatchOpts opts,
                                             const Args& args) const noexcept {
    batch.launch(*this, grid, opts, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch_indirect(ScopedBatchAsync& batch, BufferSlice indirect_slice,
                                                      const Args& args) const noexcept {
    batch.launch_indirect(*this, indirect_slice, args);
}

template <typename ArgsT, PushStruct... Blocks>
inline void Kernel<ArgsT, Blocks...>::launch_indirect(ScopedBatchAsync& batch, BufferSlice indirect_slice,
                                                      DispatchOpts opts, const Args& args) const noexcept {
    batch.launch_indirect(*this, indirect_slice, opts, args);
}

} // namespace vkrt
