#pragma once

#include <vkrt/buffer.hpp>
#include <vkrt/device.hpp>
#include <vkstream/dma_pipe.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace vkstream {

using UnitId = std::uint32_t;
inline constexpr UnitId kInvalidUnit = UINT32_MAX;
inline constexpr std::size_t kMaxPrefetchBatch = 16u;
inline constexpr std::uint32_t kDefaultLfuDecayInterval = 65536u;

enum class EvictionPolicy : std::uint8_t {
    Lru = 0,
    PingPong = 1,
    Lfu = 2,
};

enum class SlotClass : std::uint8_t {
    General = 0,
    Dedicated = 1,
};

using AdviseFn = void (*)(UnitId id, std::span<const std::byte> bytes, void* ctx) noexcept;

struct StreamCacheConfig {
    EvictionPolicy policy = EvictionPolicy::Lru;
    std::size_t max_slab_bytes = kMaxSlabBytes;
    std::uint32_t lazy_submit_min_slots = 16u;
    std::uint32_t lfu_decay_interval = kDefaultLfuDecayInterval;
    AdviseFn on_will_need = nullptr;
    void* advise_ctx = nullptr;
};

struct CacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t bytes_streamed = 0;
    std::size_t vram_bytes = 0;
    std::uint32_t slot_count = 0;
    std::uint32_t general_slot_count = 0;
};

// Pre-stages read-only host blobs into <=1 GiB HOST_CACHED Vulkan slabs for zero-copy DMA.
class HostStagingPool {
public:
    HostStagingPool() noexcept = default;

    // Clears all staged slabs and resets unit lookups.
    void clear() noexcept;

    // Packs units listed in order (64-B aligned) into <=max_slab_bytes pinned slabs within host_budget_bytes.
    template <typename OnStagedFn>
    [[nodiscard]] std::size_t stage(vkrt::ComputeDevice& dev,
                                    std::span<const std::span<const std::byte>> units,
                                    std::span<const UnitId> order,
                                    std::size_t host_budget_bytes,
                                    std::size_t max_slab_bytes,
                                    OnStagedFn&& on_staged) noexcept {
        clear();
        if (!dev || host_budget_bytes == 0u || order.empty()) return 0u;
        _unit_slices.resize(units.size());

        std::size_t rem_budget = host_budget_bytes;
        std::size_t idx = 0u;
        while (idx < order.size()) {
            const std::size_t first_bytes = detail::align_up(units[order[idx]].size(), kDefaultAlignBytes);
            if (first_bytes > rem_budget) break;

            std::size_t slab_bytes = 0u;
            std::size_t end_idx = idx;
            while (end_idx < order.size()) {
                const std::size_t add = detail::align_up(units[order[end_idx]].size(), kDefaultAlignBytes);
                if (slab_bytes + add > rem_budget) break;
                if (slab_bytes > 0u && slab_bytes + add > max_slab_bytes) break;
                slab_bytes += add;
                ++end_idx;
            }
            if (end_idx == idx) break;
            if (slab_bytes == 0u) {
                idx = end_idx;
                continue;
            }

            vkrt::RawBuffer slab = dev.alloc_raw_host(slab_bytes);
            if (slab.empty()) break;

            std::size_t off = 0u;
            bool slab_ok = true;
            for (std::size_t k = idx; k < end_idx; ++k) {
                const UnitId id = order[k];
                const std::span<const std::byte> blob = units[id];
                if (!blob.empty()) {
                    if (!slab.upload(blob, off)) {
                        slab_ok = false;
                        break;
                    }
                    _unit_slices[id] = slab.slice(off, blob.size());
                    on_staged(id, blob);
                }
                off += detail::align_up(blob.size(), kDefaultAlignBytes);
            }
            if (!slab_ok) break;
            _slabs.push_back(std::move(slab));
            _staged_bytes += slab_bytes;
            rem_budget -= slab_bytes;
            idx = end_idx;
        }
        return _staged_bytes;
    }

    // Convenience overload without an on_staged callback.
    [[nodiscard]] std::size_t stage(vkrt::ComputeDevice& dev,
                                    std::span<const std::span<const std::byte>> units,
                                    std::span<const UnitId> order,
                                    std::size_t host_budget_bytes,
                                    std::size_t max_slab_bytes = kMaxSlabBytes) noexcept {
        return stage(dev, units, order, host_budget_bytes, max_slab_bytes,
                     [](UnitId, std::span<const std::byte>) noexcept {});
    }

    // Returns the staged pinned BufferSlice for unit id, or an empty slice if not staged.
    [[nodiscard]] vkrt::BufferSlice find(UnitId id) const noexcept {
        return (id < _unit_slices.size()) ? _unit_slices[id] : vkrt::BufferSlice{};
    }

    [[nodiscard]] std::size_t staged_bytes() const noexcept { return _staged_bytes; }

private:
    std::vector<vkrt::RawBuffer> _slabs{};
    std::vector<vkrt::BufferSlice> _unit_slices{};
    std::size_t _staged_bytes = 0u;
};

class SlotGuard;
class ScopedExpansion;

// Slabbed VRAM cache with O(1) UnitId lookup, LRU/Ping-Pong eviction, and pipelined async DMA prefetch.
class StreamCache final {
public:
    StreamCache() noexcept = default;
    StreamCache(vkrt::ComputeDevice& dev,
                std::vector<std::span<const std::byte>> units,
                const StreamCacheConfig& cfg = {},
                const HostStagingPool* pinned = nullptr) noexcept;
    ~StreamCache() noexcept;

    StreamCache(const StreamCache&) = delete;
    StreamCache& operator=(const StreamCache&) = delete;
    StreamCache(StreamCache&&) = delete;
    StreamCache& operator=(StreamCache&&) = delete;

    // Initializes the cache for unit byte spans and optional pre-staged pinned host pool.
    void init(vkrt::ComputeDevice& dev,
              std::vector<std::span<const std::byte>> units,
              const StreamCacheConfig& cfg = {},
              const HostStagingPool* pinned = nullptr) noexcept;

    // Allocates up to count slots of slot_bytes packed into <=max_slab_bytes VRAM slabs; returns slots added.
    [[nodiscard]] std::uint32_t add_slab_slots(std::uint32_t count,
                                               std::size_t slot_bytes,
                                               SlotClass cls = SlotClass::General,
                                               std::uint32_t min_total_general = 0u) noexcept;

    // Allocates one standalone VRAM slot of slot_bytes; returns false on OOM.
    [[nodiscard]] bool add_slot(std::size_t slot_bytes, SlotClass cls = SlotClass::General) noexcept;

    // Synchronously uploads hot_ids into empty General slots (hottest first, automatically seeding LFU priority).
    [[nodiscard]] std::uint32_t prewarm(std::span<const UnitId> hot_ids) noexcept;

    // Sets a deterministic cyclic prefetch schedule (used in PingPong / Dedicated-slot step mode).
    void set_schedule(std::vector<UnitId> sched) noexcept;

    // Unlocks all slots at step start and prefetches empty scheduled Dedicated (or PingPong) slots.
    void begin_step() noexcept;

    // Locks id in-place and bumps its LRU timestamp if currently cached, returning true on hit.
    [[nodiscard]] bool try_lock_resident(UnitId id) noexcept;

    // Releases locks on resident ids, optionally submitting the active compute batch first.
    void unlock_resident(std::span<const UnitId> ids, bool submit_now) noexcept;

    // Starts async DMA prefetch for up to kMaxPrefetchBatch uncached ids without blocking compute.
    void prefetch(std::span<const UnitId> ids,
                  SlotClass cls = SlotClass::General,
                  bool lock_launched = true) noexcept;

    // Ensures unit id is resident in VRAM (GPU-waiting on DMA if needed) and returns its 64-bit BDA.
    [[nodiscard]] std::uint64_t acquire(UnitId id,
                                        SlotClass cls = SlotClass::General,
                                        bool hold_lock = false) noexcept;

    // Releases unit id behind compute timeline and optionally prefetches explicit_next or next scheduled unit.
    void release(UnitId id,
                 UnitId explicit_next = kInvalidUnit,
                 bool prefetch_next = true,
                 bool allow_lazy_submit = true) noexcept;

    // Acquires id and returns a non-movable RAII guard that releases it on scope exit.
    [[nodiscard]] SlotGuard acquire_guard(UnitId id,
                                          SlotClass cls = SlotClass::General,
                                          UnitId next = kInvalidUnit,
                                          bool hold_lock = false,
                                          bool prefetch_next = true) noexcept;

    // Returns true when an LRU General pool is large enough to hold active_misses simultaneously.
    [[nodiscard]] bool can_batch_general(std::size_t active_misses) const noexcept;

    // Returns true if unit id currently occupies a cache slot.
    [[nodiscard]] bool is_resident(UnitId id) const noexcept { return find_slot(id) != UINT32_MAX; }

    // Returns the BufferSlice currently holding unit id, or an empty slice if not resident.
    [[nodiscard]] vkrt::BufferSlice slot_slice(UnitId id) const noexcept;

    [[nodiscard]] CacheStats stats() const noexcept;

private:
    friend class ScopedExpansion;

    struct Slot {
        std::uint32_t slab_idx = 0u;
        std::size_t offset = 0u;
        std::size_t capacity = 0u;
        UnitId unit = kInvalidUnit;
        vkrt::Ticket ready_ticket{};
        vkrt::Ticket busy_ticket{};
        std::uint64_t last_used = 0u;
        SlotClass slot_class = SlotClass::General;
        bool dma_pending = false;
        bool locked = false;
        bool needs_submit = false;
    };

    [[nodiscard]] bool is_cache_policy() const noexcept {
        return _cfg.policy == EvictionPolicy::Lru || _cfg.policy == EvictionPolicy::Lfu;
    }
    [[nodiscard]] std::uint64_t slot_addr(std::uint32_t slot_idx) const noexcept;
    [[nodiscard]] std::uint32_t find_slot(UnitId id) const noexcept;
    void set_lookup(UnitId id, std::uint32_t slot_idx) noexcept;
    void bump_freq(UnitId id) noexcept;
    [[nodiscard]] std::uint32_t pick_slot(std::size_t need_bytes, SlotClass cls) noexcept;
    [[nodiscard]] UnitId pop_next_sched(std::size_t max_bytes) noexcept;
    void launch_batch(std::span<const std::pair<std::uint32_t, UnitId>> reqs, bool lock_launched) noexcept;
    void join_prefetch() noexcept;

    vkrt::ComputeDevice* _dev = nullptr;
    StreamCacheConfig _cfg{};
    const HostStagingPool* _pinned = nullptr;
    std::vector<std::span<const std::byte>> _units{};
    std::vector<std::uint32_t> _unit_to_slot{};
    std::vector<std::uint16_t> _unit_freq{};

    DmaPipe _pipe{};
    std::vector<vkrt::RawBuffer> _vram_slabs{};
    std::vector<Slot> _slots{};
    std::uint32_t _general_slot_count = 0u;
    std::size_t _vram_bytes = 0u;

    std::vector<UnitId> _sched{};
    std::size_t _sched_cursor = 0u;
    std::uint64_t _last_waited_step = 0u;
    std::uint64_t _lru_clock = 0u;
    std::uint64_t _access_counter = 0u;
    std::uint32_t _next_rr = 0u;

    std::uint64_t _hits = 0u;
    std::uint64_t _misses = 0u;
    std::uint64_t _bytes_streamed = 0u;

    struct PrefetchWorker;
    struct WorkerDeleter {
        void operator()(PrefetchWorker* ptr) const noexcept;
    };
    std::unique_ptr<PrefetchWorker, WorkerDeleter> _worker{};
    bool _job_active = false;
    bool _job_async = false;
    std::size_t _job_count = 0u;
    std::array<UnitId, kMaxPrefetchBatch> _job_units{};
    std::array<std::uint32_t, kMaxPrefetchBatch> _job_slots{};
    std::array<vkrt::Ticket, kMaxPrefetchBatch> _job_tickets{};
};

// Non-movable RAII guard acquiring a StreamCache unit on construction and releasing it on destruction.
class SlotGuard final {
public:
    SlotGuard(StreamCache& cache, UnitId id,
              SlotClass cls = SlotClass::General,
              UnitId next = kInvalidUnit,
              bool hold_lock = false,
              bool prefetch_next = true) noexcept
        : _cache(cache)
        , _id(id)
        , _next(next)
        , _prefetch_next(prefetch_next)
        , _addr(cache.acquire(id, cls, hold_lock)) {}

    ~SlotGuard() noexcept {
        _cache.release(_id, _next, _prefetch_next, true);
    }

    SlotGuard(const SlotGuard&) = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;
    SlotGuard(SlotGuard&&) = delete;
    SlotGuard& operator=(SlotGuard&&) = delete;

    [[nodiscard]] std::uint64_t addr() const noexcept { return _addr; }

    template <typename T>
    [[nodiscard]] vkrt::DevicePtr<T> ptr() const noexcept { return vkrt::DevicePtr<T>{_addr}; }

    [[nodiscard]] vkrt::BufferSlice slice() const noexcept { return _cache.slot_slice(_id); }

private:
    StreamCache& _cache;
    UnitId _id = kInvalidUnit;
    UnitId _next = kInvalidUnit;
    bool _prefetch_next = true;
    std::uint64_t _addr = 0u;
};

// Non-movable RAII scope temporarily expanding a StreamCache's General LRU pool within extra_vram_budget.
class ScopedExpansion final {
public:
    ScopedExpansion(StreamCache& cache,
                    std::size_t extra_vram_budget,
                    std::size_t slot_stride,
                    std::uint32_t max_add_slots = UINT32_MAX) noexcept;
    ~ScopedExpansion() noexcept;

    ScopedExpansion(const ScopedExpansion&) = delete;
    ScopedExpansion& operator=(const ScopedExpansion&) = delete;
    ScopedExpansion(ScopedExpansion&&) = delete;
    ScopedExpansion& operator=(ScopedExpansion&&) = delete;

    [[nodiscard]] std::uint32_t added_slots() const noexcept { return _added_slots; }
    [[nodiscard]] std::size_t added_bytes() const noexcept { return _added_bytes; }

private:
    StreamCache& _cache;
    std::size_t _base_slabs = 0u;
    std::size_t _base_slots = 0u;
    std::uint32_t _added_slots = 0u;
    std::size_t _added_bytes = 0u;
};

} // namespace vkstream
