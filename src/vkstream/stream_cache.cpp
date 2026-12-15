#include <vkstream/stream_cache.hpp>

#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>

namespace vkstream {

struct StreamCache::PrefetchWorker {
    struct Task {
        std::span<const std::byte> blob{};
        vkrt::BufferSlice dst{};
        vkrt::Ticket wait_after{};
    };

    DmaPipe& pipe;
    std::mutex mtx{};
    std::condition_variable cv{};
    std::array<Task, kMaxPrefetchBatch> tasks{};
    std::array<vkrt::Ticket, kMaxPrefetchBatch> results{};
    std::size_t count = 0u;
    bool busy = false;
    bool stop = false;
    std::jthread thread{};

    explicit PrefetchWorker(DmaPipe& p) : pipe(p), thread([this] { run_loop(); }) {}

    ~PrefetchWorker() noexcept {
        {
            std::lock_guard lk{mtx};
            stop = true;
        }
        cv.notify_all();
    }

    void submit(std::span<const Task> batch) noexcept {
        {
            std::lock_guard lk{mtx};
            count = batch.size();
            std::copy_n(batch.data(), count, tasks.data());
            results.fill({});
            busy = true;
        }
        cv.notify_one();
    }

    void wait(std::span<vkrt::Ticket> out_tickets) noexcept {
        std::unique_lock lk{mtx};
        cv.wait(lk, [this] { return !busy; });
        const std::size_t n = std::min(count, out_tickets.size());
        std::copy_n(results.data(), n, out_tickets.data());
    }

    void run_loop() noexcept {
        std::unique_lock lk{mtx};
        for (;;) {
            cv.wait(lk, [this] { return busy || stop; });
            if (stop && !busy) return;
            const std::size_t n = count;
            lk.unlock();

            std::array<vkrt::Ticket, kMaxPrefetchBatch> local_results{};
            for (std::size_t i = 0u; i < n; ++i) {
                local_results[i] = pipe.stream_async(tasks[i].blob, tasks[i].dst, tasks[i].wait_after);
            }

            lk.lock();
            results = local_results;
            busy = false;
            cv.notify_all();
        }
    }
};

void StreamCache::WorkerDeleter::operator()(PrefetchWorker* ptr) const noexcept {
    delete ptr;
}

// Clears all staged slabs and resets unit lookups.
void HostStagingPool::clear() noexcept {
    _unit_slices.clear();
    _slabs.clear();
    _staged_bytes = 0u;
}

// Constructs and initializes the cache for unit byte spans and optional pre-staged pinned host pool.
StreamCache::StreamCache(vkrt::ComputeDevice& dev,
                         std::vector<std::span<const std::byte>> units,
                         const StreamCacheConfig& cfg,
                         const HostStagingPool* pinned) noexcept {
    init(dev, std::move(units), cfg, pinned);
}

// Joins any in-flight prefetch worker before releasing VRAM slabs and DMA staging buffers.
StreamCache::~StreamCache() noexcept {
    join_prefetch();
    _worker.reset();
}

// Initializes the cache for unit byte spans and optional pre-staged pinned host pool.
void StreamCache::init(vkrt::ComputeDevice& dev,
                       std::vector<std::span<const std::byte>> units,
                       const StreamCacheConfig& cfg,
                       const HostStagingPool* pinned) noexcept {
    join_prefetch();
    _dev = &dev;
    _cfg = cfg;
    _pinned = pinned;
    _units = std::move(units);
    _unit_to_slot.assign(_units.size(), UINT32_MAX);
    _unit_freq.assign(_units.size(), 0u);
    _pipe.init(dev);
    _vram_slabs.clear();
    _slots.clear();
    _general_slot_count = 0u;
    _vram_bytes = 0u;
    _sched.clear();
    _sched_cursor = 0u;
    _last_waited_step = 0u;
    _lru_clock = 0u;
    _access_counter = 0u;
    _next_rr = 0u;
    _hits = 0u;
    _misses = 0u;
    _bytes_streamed = 0u;
    _job_units.fill(kInvalidUnit);
    _job_slots.fill(UINT32_MAX);
}

// Returns the 64-bit GPU BDA for slot_idx.
std::uint64_t StreamCache::slot_addr(std::uint32_t slot_idx) const noexcept {
    const Slot& sl = _slots[slot_idx];
    return _vram_slabs[sl.slab_idx].addr() + sl.offset;
}

// Looks up the slot currently holding id in O(1), or UINT32_MAX if absent.
std::uint32_t StreamCache::find_slot(UnitId id) const noexcept {
    return (id < _unit_to_slot.size()) ? _unit_to_slot[id] : UINT32_MAX;
}

// Updates the O(1) lookup entry for id.
void StreamCache::set_lookup(UnitId id, std::uint32_t slot_idx) noexcept {
    if (id < _unit_to_slot.size()) _unit_to_slot[id] = slot_idx;
}

// Allocates up to count slots of slot_bytes packed into <=max_slab_bytes VRAM slabs; returns slots added.
std::uint32_t StreamCache::add_slab_slots(std::uint32_t count, std::size_t slot_bytes,
                                          SlotClass cls, std::uint32_t min_total_general) noexcept {
    if (_dev == nullptr || count == 0u || slot_bytes == 0u) return 0u;
    const std::size_t max_slab = std::max(slot_bytes, _cfg.max_slab_bytes);
    const std::size_t per_slab = std::max<std::size_t>(1u, max_slab / slot_bytes);
    std::uint32_t added = 0u;
    std::uint32_t remaining = count;

    while (remaining > 0u) {
        const auto take = static_cast<std::uint32_t>(std::min<std::size_t>(remaining, per_slab));
        vkrt::RawBuffer slab = _dev->alloc_raw(static_cast<std::size_t>(take) * slot_bytes);
        if (slab.empty()) {
            if (cls != SlotClass::General || _general_slot_count >= min_total_general) break;
            return added;
        }
        const auto slab_id = static_cast<std::uint32_t>(_vram_slabs.size());
        _vram_bytes += slab.bytes();
        _vram_slabs.push_back(std::move(slab));
        for (std::uint32_t i = 0u; i < take; ++i) {
            Slot sl{};
            sl.slab_idx = slab_id;
            sl.offset = static_cast<std::size_t>(i) * slot_bytes;
            sl.capacity = slot_bytes;
            sl.slot_class = cls;
            _slots.push_back(sl);
        }
        if (cls == SlotClass::General) _general_slot_count += take;
        added += take;
        remaining -= take;
    }
    return added;
}

// Allocates one standalone VRAM slot of slot_bytes; returns false on OOM.
bool StreamCache::add_slot(std::size_t slot_bytes, SlotClass cls) noexcept {
    return add_slab_slots(1u, slot_bytes, cls) == 1u;
}

// Synchronously uploads hot_ids into empty General slots (hottest first so LRU keeps them newest).
std::uint32_t StreamCache::prewarm(std::span<const UnitId> hot_ids) noexcept {
    if (_dev == nullptr || hot_ids.empty()) return 0u;
    std::vector<std::uint32_t> free_slots;
    free_slots.reserve(_general_slot_count);
    for (std::uint32_t s = 0u; s < _slots.size(); ++s) {
        if (_slots[s].slot_class == SlotClass::General && _slots[s].unit == kInvalidUnit) {
            free_slots.push_back(s);
        }
    }
    const std::size_t warm_cnt = std::min(hot_ids.size(), free_slots.size());
    constexpr std::size_t kMaxPrewarmFreq = 8u;
    std::uint32_t uploaded = 0u;
    for (std::size_t rank = 0u; rank < warm_cnt; ++rank) {
        const UnitId id = hot_ids[rank];
        if (id >= _units.size() || is_resident(id)) continue;
        const std::uint32_t s = free_slots[uploaded];
        Slot& sl = _slots[s];
        const std::span<const std::byte> blob = _units[id];
        if (blob.size() > sl.capacity) continue;
        if (!blob.empty() && !_vram_slabs[sl.slab_idx].upload(blob, sl.offset)) break;
        sl.unit = id;
        sl.last_used = static_cast<std::uint64_t>(warm_cnt - rank);
        if (_cfg.policy == EvictionPolicy::Lfu && id < _unit_freq.size()) {
            const std::size_t rem = warm_cnt - 1u - rank;
            _unit_freq[id] = static_cast<std::uint16_t>(
                1u + ((kMaxPrewarmFreq - 1u) * rem) / std::max<std::size_t>(1u, warm_cnt - 1u));
        }
        set_lookup(id, s);
        ++uploaded;
    }
    _lru_clock = std::max(_lru_clock, static_cast<std::uint64_t>(warm_cnt));
    return uploaded;
}

// Increments id's access frequency and halves all counters periodically so stale hotspots age out.
void StreamCache::bump_freq(UnitId id) noexcept {
    if (_cfg.policy != EvictionPolicy::Lfu || id >= _unit_freq.size()) return;
    if (_unit_freq[id] < UINT16_MAX) ++_unit_freq[id];
    ++_access_counter;
    if (_cfg.lfu_decay_interval > 0u && (_access_counter % _cfg.lfu_decay_interval) == 0u) {
        for (std::uint16_t& freq : _unit_freq) freq >>= 1u;
    }
}

// Sets a deterministic cyclic prefetch schedule (used in PingPong / Dedicated-slot step mode).
void StreamCache::set_schedule(std::vector<UnitId> sched) noexcept {
    _sched = std::move(sched);
    _sched_cursor = 0u;
}

// Picks an unlocked victim slot fitting need_bytes (oldest LRU, lowest-freq LFU, or smallest-fit PingPong).
std::uint32_t StreamCache::pick_slot(std::size_t need_bytes, SlotClass cls) noexcept {
    const std::size_t n_slots = _slots.size();
    if (n_slots == 0u) return UINT32_MAX;

    if (is_cache_policy()) {
        std::uint16_t best_freq = UINT16_MAX;
        std::uint64_t best_ts = UINT64_MAX;
        std::uint32_t best_s = UINT32_MAX;
        const bool use_lfu = (_cfg.policy == EvictionPolicy::Lfu);
        for (std::size_t s = 0u; s < n_slots; ++s) {
            const Slot& sl = _slots[s];
            if (sl.locked || sl.slot_class != cls || sl.capacity < need_bytes) continue;
            if (sl.unit == kInvalidUnit) return static_cast<std::uint32_t>(s);
            const std::uint16_t freq = (use_lfu && sl.unit < _unit_freq.size()) ? _unit_freq[sl.unit] : 0u;
            if (freq < best_freq || (freq == best_freq && sl.last_used < best_ts)) {
                best_freq = freq;
                best_ts = sl.last_used;
                best_s = static_cast<std::uint32_t>(s);
            }
        }
        return best_s;
    }

    std::size_t best_cap = SIZE_MAX;
    std::uint32_t best_s = UINT32_MAX;
    for (std::size_t step = 0u; step < n_slots; ++step) {
        const auto s = static_cast<std::uint32_t>((_next_rr + step) % n_slots);
        const Slot& sl = _slots[s];
        if (sl.locked || sl.capacity < need_bytes) continue;
        if (sl.capacity < best_cap) {
            best_cap = sl.capacity;
            best_s = s;
        }
    }
    if (best_s != UINT32_MAX) _next_rr = static_cast<std::uint32_t>((best_s + 1u) % n_slots);
    return best_s;
}

// Pulls the next uncached unit fitting max_bytes from the wrap-around prefetch schedule.
UnitId StreamCache::pop_next_sched(std::size_t max_bytes) noexcept {
    if (_sched.empty()) return kInvalidUnit;
    for (std::size_t n = 0u; n < _sched.size() && is_resident(_sched[_sched_cursor]); ++n) {
        _sched_cursor = (_sched_cursor + 1u) % _sched.size();
    }
    for (std::size_t tries = 0u; tries < _sched.size(); ++tries) {
        const std::size_t idx = (_sched_cursor + tries) % _sched.size();
        const UnitId cand = _sched[idx];
        if (cand >= _units.size() || is_resident(cand)) continue;
        if (_units[cand].size() > max_bytes) continue;
        if (tries == 0u) _sched_cursor = (idx + 1u) % _sched.size();
        return cand;
    }
    return kInvalidUnit;
}

// Joins any in-flight prefetch worker, attaches result Tickets, and falls back to sync upload on error.
void StreamCache::join_prefetch() noexcept {
    if (!_job_active) return;
    if (_job_async) _worker->wait(std::span{_job_tickets}.first(_job_count));
    const std::size_t n = _job_count;
    _job_active = false;
    _job_async = false;
    _job_count = 0u;
    const std::array<UnitId, kMaxPrefetchBatch> units = _job_units;
    const std::array<std::uint32_t, kMaxPrefetchBatch> used_slots = _job_slots;
    const std::array<vkrt::Ticket, kMaxPrefetchBatch> tickets = _job_tickets;
    _job_units.fill(kInvalidUnit);
    _job_slots.fill(UINT32_MAX);
    _job_tickets.fill({});
    if (_dev == nullptr) return;

    bool warned = false;
    for (std::size_t idx = 0u; idx < n; ++idx) {
        const UnitId id = units[idx];
        const std::uint32_t s = used_slots[idx];
        if (id >= _units.size() || s >= _slots.size()) continue;
        Slot& sl = _slots[s];
        if (tickets[idx]) {
            sl.ready_ticket = tickets[idx];
            continue;
        }
        if (!warned) {
            std::fprintf(stderr, "[vkstream] Warning: async prefetch failed, falling back to synchronous upload.\n");
            warned = true;
        }
        if (!_vram_slabs[sl.slab_idx].upload(_units[id], sl.offset)) {
            std::fprintf(stderr, "[vkstream] Error: synchronous fallback upload failed for unit %u.\n", id);
        }
        sl.ready_ticket = {};
        sl.dma_pending = false;
    }
}

// Starts async DMA prefetch of reqs (zero-copy pinned-RAM DMA or chunked host streaming via DmaPipe).
void StreamCache::launch_batch(std::span<const std::pair<std::uint32_t, UnitId>> reqs,
                               bool lock_launched) noexcept {
    if (reqs.empty() || _dev == nullptr) return;
    assert(reqs.size() <= kMaxPrefetchBatch && "Prefetch batch exceeds kMaxPrefetchBatch");
    if (_job_active) join_prefetch();

    // Flush any open compute batch that previously read one of the evicted victim slots without submitting.
    bool flushed_open = false;
    vkrt::Ticket open_ticket{};
    for (const auto& [s, id] : reqs) {
        (void)id;
        Slot& sl = _slots[s];
        if (!sl.needs_submit) continue;
        if (!flushed_open) {
            open_ticket = _dev->split_batch(false);
            flushed_open = true;
        }
        if (open_ticket.step > sl.busy_ticket.step) sl.busy_ticket = open_ticket;
        sl.needs_submit = false;
    }

    auto assign_slot = [&](std::uint32_t s, UnitId id, vkrt::Ticket ready_ticket) noexcept {
        Slot& sl = _slots[s];
        if (sl.unit != kInvalidUnit) set_lookup(sl.unit, UINT32_MAX);
        sl.unit = id;
        set_lookup(id, s);
        sl.ready_ticket = ready_ticket;
        sl.dma_pending = true;
        sl.last_used = ++_lru_clock;
        if (lock_launched) sl.locked = true;
        _bytes_streamed += _units[id].size();
    };

    std::array<std::pair<std::uint32_t, UnitId>, kMaxPrefetchBatch> pinned_reqs{};
    std::array<vkrt::BufferSlice, kMaxPrefetchBatch> pinned_slices{};
    std::array<std::pair<std::uint32_t, UnitId>, kMaxPrefetchBatch> host_reqs{};
    std::size_t pinned_cnt = 0u;
    std::size_t host_cnt = 0u;
    for (const auto& req : reqs) {
        const vkrt::BufferSlice slice = (_pinned != nullptr) ? _pinned->find(req.second) : vkrt::BufferSlice{};
        if (!slice.empty()) {
            pinned_reqs[pinned_cnt] = req;
            pinned_slices[pinned_cnt++] = slice;
        } else {
            host_reqs[host_cnt++] = req;
        }
    }

    // Zero-copy fast path for all pinned-host items in one transfer batch & one semaphore signal.
    if (pinned_cnt > 0u) {
        vkrt::Ticket max_wait_comp{};
        std::array<vkrt::TransferCopy, kMaxPrefetchBatch> copies{};
        for (std::size_t idx = 0u; idx < pinned_cnt; ++idx) {
            const std::uint32_t s = pinned_reqs[idx].first;
            const UnitId id = pinned_reqs[idx].second;
            if (_slots[s].busy_ticket.step > max_wait_comp.step) max_wait_comp = _slots[s].busy_ticket;
            assign_slot(s, id, {});
            const Slot& sl = _slots[s];
            copies[idx] = {
                pinned_slices[idx],
                _vram_slabs[sl.slab_idx].slice(sl.offset, pinned_slices[idx].bytes),
            };
        }
        const vkrt::Ticket ready = _pipe.copy_batch_async(std::span<const vkrt::TransferCopy>{copies.data(), pinned_cnt},
                                                          max_wait_comp);
        if (ready) {
            for (std::size_t idx = 0u; idx < pinned_cnt; ++idx) {
                _slots[pinned_reqs[idx].first].ready_ticket = ready;
            }
        } else {
            for (std::size_t idx = 0u; idx < pinned_cnt; ++idx) {
                const auto [s, id] = pinned_reqs[idx];
                const Slot& sl = _slots[s];
                (void)_vram_slabs[sl.slab_idx].upload(_units[id], sl.offset);
                _slots[s].dma_pending = false;
            }
        }
    }
    if (host_cnt == 0u) return;

    std::array<PrefetchWorker::Task, kMaxPrefetchBatch> tasks{};
    bool thread_safe = true;
    _job_units.fill(kInvalidUnit);
    _job_slots.fill(UINT32_MAX);
    _job_tickets.fill({});

    for (std::size_t idx = 0u; idx < host_cnt; ++idx) {
        const std::uint32_t s = host_reqs[idx].first;
        const UnitId id = host_reqs[idx].second;
        const std::span<const std::byte> blob = _units[id];
        const vkrt::RawBuffer& slab = _vram_slabs[_slots[s].slab_idx];
        const vkrt::BufferSlice dst_slice = slab.slice(_slots[s].offset, blob.size());
        const bool direct_coherent = (dst_slice.mapped_bytes() != nullptr && dst_slice.is_coherent());

        if (_cfg.on_will_need != nullptr && !blob.empty()) {
            _cfg.on_will_need(id, blob, _cfg.advise_ctx);
        }
        tasks[idx] = PrefetchWorker::Task{blob, dst_slice, _slots[s].busy_ticket};
        assign_slot(s, id, {});
        _job_units[idx] = id;
        _job_slots[idx] = s;
        thread_safe = thread_safe && (_dev->has_dedicated_transfer() || direct_coherent);
    }

    if (thread_safe) {
        if (!_worker) {
            try {
                _worker.reset(new PrefetchWorker{_pipe});
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[vkstream] Warning: prefetch worker init failed (%s), running synchronously.\n",
                             ex.what());
            } catch (...) {
                std::fprintf(stderr, "[vkstream] Warning: prefetch worker init failed, running synchronously.\n");
            }
        }
        if (_worker) {
            _worker->submit(std::span{tasks}.first(host_cnt));
            _job_count = host_cnt;
            _job_active = true;
            _job_async = true;
            return;
        }
    }

    for (std::size_t idx = 0u; idx < host_cnt; ++idx) {
        _job_tickets[idx] = _pipe.stream_async(tasks[idx].blob, tasks[idx].dst, tasks[idx].wait_after);
    }
    _job_count = host_cnt;
    _job_active = true;
    _job_async = false;
}

// Unlocks all slots at step start and prefetches empty scheduled Dedicated (or PingPong) slots.
void StreamCache::begin_step() noexcept {
    for (Slot& sl : _slots) sl.locked = false;
    if (_sched.empty()) return;

    std::array<std::pair<std::uint32_t, UnitId>, kMaxPrefetchBatch> reqs{};
    std::size_t count = 0u;
    for (std::size_t s = 0u; s < _slots.size() && count < kMaxPrefetchBatch; ++s) {
        const Slot& sl = _slots[s];
        if (is_cache_policy() && sl.slot_class != SlotClass::Dedicated) continue;
        if (sl.unit != kInvalidUnit) continue;
        const UnitId id = pop_next_sched(sl.capacity);
        if (id == kInvalidUnit) break;
        reqs[count++] = {static_cast<std::uint32_t>(s), id};
    }
    if (count > 0u) launch_batch(std::span{reqs}.first(count), false);
}

// Locks id in-place and bumps its LRU timestamp if currently cached, returning true on hit.
bool StreamCache::try_lock_resident(UnitId id) noexcept {
    if (!is_cache_policy()) return false;
    const std::uint32_t s = find_slot(id);
    if (s == UINT32_MAX) return false;
    Slot& sl = _slots[s];
    sl.locked = true;
    sl.last_used = ++_lru_clock;
    return true;
}

// Releases locks on resident ids, optionally submitting the active compute batch first.
void StreamCache::unlock_resident(std::span<const UnitId> ids, bool submit_now) noexcept {
    if (_dev == nullptr || !is_cache_policy()) return;
    bool any_resident = false;
    for (const UnitId id : ids) {
        if (find_slot(id) != UINT32_MAX) {
            any_resident = true;
            break;
        }
    }
    if (!any_resident) return;

    vkrt::Ticket ticket{};
    if (submit_now) ticket = _dev->split_batch(false);
    for (const UnitId id : ids) {
        const std::uint32_t s = find_slot(id);
        if (s == UINT32_MAX) continue;
        Slot& sl = _slots[s];
        if (submit_now) {
            sl.busy_ticket = ticket;
            sl.needs_submit = false;
        } else {
            sl.needs_submit = true;
        }
        sl.locked = false;
    }
}

// Starts async DMA prefetch for up to kMaxPrefetchBatch uncached ids without blocking compute.
void StreamCache::prefetch(std::span<const UnitId> ids, SlotClass cls, bool lock_launched) noexcept {
    if (ids.empty() || _dev == nullptr) return;
    const std::size_t max_pf = (is_cache_policy() &&
                                _general_slot_count >= _cfg.lazy_submit_min_slots)
        ? std::min<std::size_t>(kMaxPrefetchBatch, _general_slot_count / 2u)
        : 2u;

    std::array<std::pair<std::uint32_t, UnitId>, kMaxPrefetchBatch> reqs{};
    std::size_t count = 0u;
    for (const UnitId id : ids) {
        if (count >= max_pf) break;
        if (id >= _units.size() || is_resident(id)) continue;
        const std::uint32_t s = pick_slot(_units[id].size(), cls);
        if (s >= _slots.size()) break;
        if (lock_launched) _slots[s].locked = true;
        reqs[count++] = {s, id};
    }
    if (count > 0u) launch_batch(std::span{reqs}.first(count), lock_launched);
}

// Ensures unit id is resident in VRAM (GPU-waiting on DMA if needed) and returns its 64-bit BDA.
std::uint64_t StreamCache::acquire(UnitId id, SlotClass cls, bool hold_lock) noexcept {
    assert(_dev != nullptr && id < _units.size() && "StreamCache::acquire invalid unit");
    std::uint32_t s = find_slot(id);
    if (s != UINT32_MAX &&
        (!_slots[s].dma_pending ||
         (_slots[s].ready_ticket && _slots[s].ready_ticket.step <= _last_waited_step))) {
        ++_hits;
        bump_freq(id);
        Slot& sl = _slots[s];
        sl.dma_pending = false;
        sl.last_used = ++_lru_clock;
        if (hold_lock) sl.locked = true;
        if (sl.ready_ticket && sl.ready_ticket.step > _last_waited_step) {
            _dev->wait_device(sl.ready_ticket);
            _last_waited_step = sl.ready_ticket.step;
        }
        return slot_addr(s);
    }

    ++_misses;
    bump_freq(id);
    // Submit any recorded resident work first so GPU executes it while DMA or fallback copy completes.
    (void)_dev->submit_batch_async();

    if (s == UINT32_MAX) {
        s = pick_slot(_units[id].size(), cls);
        assert(s < _slots.size() && "No stream slot large enough for unit");
        const std::array<std::pair<std::uint32_t, UnitId>, 1> req{{{s, id}}};
        launch_batch(req, true);
    }
    for (std::size_t idx = 0u; idx < _job_count; ++idx) {
        if (_job_units[idx] == id) {
            join_prefetch();
            break;
        }
    }
    Slot& sl = _slots[s];
    sl.dma_pending = false;
    sl.locked = true;
    sl.last_used = ++_lru_clock;

    if (sl.ready_ticket) {
        _dev->wait_device(sl.ready_ticket);
        _last_waited_step = std::max(_last_waited_step, sl.ready_ticket.step);
    }
    _dev->begin_batch();
    return slot_addr(s);
}

// Releases unit id behind compute timeline and optionally prefetches explicit_next or next scheduled unit.
void StreamCache::release(UnitId id, UnitId explicit_next, bool prefetch_next, bool allow_lazy_submit) noexcept {
    if (_dev == nullptr) return;
    const std::uint32_t s = find_slot(id);
    if (s == UINT32_MAX) return;

    Slot& sl = _slots[s];
    const bool fast_lru = is_cache_policy() &&
                          (sl.slot_class == SlotClass::General) && allow_lazy_submit;
    // On a large LRU/LFU pool, avoid splitting the compute command buffer per unit (launch_batch flushes lazily).
    if (fast_lru && _general_slot_count >= _cfg.lazy_submit_min_slots &&
        (explicit_next == kInvalidUnit || is_resident(explicit_next))) {
        sl.needs_submit = true;
        sl.locked = false;
        return;
    }

    sl.busy_ticket = _dev->split_batch(false);
    sl.needs_submit = false;
    sl.locked = false;
    if (!prefetch_next) return;

    UnitId next = kInvalidUnit;
    if (explicit_next != kInvalidUnit) {
        if (explicit_next < _units.size() && !is_resident(explicit_next)) next = explicit_next;
    } else if (!fast_lru) {
        next = pop_next_sched(sl.capacity);
    }
    if (next == kInvalidUnit) return;

    const std::size_t need = _units[next].size();
    const std::uint32_t dst_s = fast_lru ? pick_slot(need, SlotClass::General) : ((need <= sl.capacity) ? s : UINT32_MAX);
    if (dst_s < _slots.size()) {
        const std::array<std::pair<std::uint32_t, UnitId>, 1> req{{{dst_s, next}}};
        launch_batch(req, fast_lru);
    }
}

// Acquires id and returns a non-movable RAII guard that releases it on scope exit.
SlotGuard StreamCache::acquire_guard(UnitId id, SlotClass cls, UnitId next,
                                     bool hold_lock, bool prefetch_next) noexcept {
    return SlotGuard{*this, id, cls, next, hold_lock, prefetch_next};
}

// Returns true when an LRU/LFU General pool is large enough to hold active_misses simultaneously.
bool StreamCache::can_batch_general(std::size_t active_misses) const noexcept {
    return is_cache_policy() &&
           _general_slot_count >= std::max<std::size_t>(_cfg.lazy_submit_min_slots, active_misses * 2u);
}

// Returns the BufferSlice currently holding unit id, or an empty slice if not resident.
vkrt::BufferSlice StreamCache::slot_slice(UnitId id) const noexcept {
    const std::uint32_t s = find_slot(id);
    if (s == UINT32_MAX) return {};
    const Slot& sl = _slots[s];
    return _vram_slabs[sl.slab_idx].slice(sl.offset, _units[id].size());
}

// Returns cumulative cache hit/miss, streamed bytes, and VRAM footprint statistics.
CacheStats StreamCache::stats() const noexcept {
    return {
        .hits = _hits,
        .misses = _misses,
        .bytes_streamed = _bytes_streamed,
        .vram_bytes = _vram_bytes,
        .slot_count = static_cast<std::uint32_t>(_slots.size()),
        .general_slot_count = _general_slot_count,
    };
}

// Temporarily expands a StreamCache's General LRU/LFU pool within extra_vram_budget.
ScopedExpansion::ScopedExpansion(StreamCache& cache,
                                 std::size_t extra_vram_budget,
                                 std::size_t slot_stride,
                                 std::uint32_t max_add_slots) noexcept
    : _cache(cache) {
    if (_cache._dev == nullptr || !_cache.is_cache_policy() ||
        extra_vram_budget == 0u || slot_stride == 0u || max_add_slots == 0u) {
        return;
    }
    const auto fit = static_cast<std::uint32_t>(extra_vram_budget / slot_stride);
    const std::uint32_t want = std::min(fit, max_add_slots);
    if (want == 0u) return;

    _cache.join_prefetch();
    _base_slabs = _cache._vram_slabs.size();
    _base_slots = _cache._slots.size();
    _added_slots = _cache.add_slab_slots(want, slot_stride, SlotClass::General, _cache._general_slot_count);
    _added_bytes = static_cast<std::size_t>(_added_slots) * slot_stride;
}

// Atomically flushes GPU work, clears extra lookup entries, drops temporary slabs, and restores accounting.
ScopedExpansion::~ScopedExpansion() noexcept {
    if (_added_slots == 0u || _cache._dev == nullptr) return;
    _cache._dev->flush_batch();
    _cache.join_prefetch();
    for (std::size_t s = _base_slots; s < _cache._slots.size(); ++s) {
        if (_cache._slots[s].unit != kInvalidUnit) {
            _cache.set_lookup(_cache._slots[s].unit, UINT32_MAX);
        }
    }
    _cache._slots.resize(_base_slots);
    _cache._vram_slabs.resize(_base_slabs);
    _cache._general_slot_count -= _added_slots;
    _cache._vram_bytes -= _added_bytes;
}

} // namespace vkstream
