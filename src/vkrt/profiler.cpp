#include "profiler.hpp"
#include "vulkan_state.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace vkrt {

// Creates a profiler instance when enabled via environment and supported by physical device limits.
std::unique_ptr<Profiler> Profiler::create(DeviceImpl& dev) noexcept {
    if (std::getenv("VKRT_PROFILE") == nullptr) return nullptr;
    try {
        const vk::PhysicalDeviceProperties props = dev.phys_device.getProperties();
        if (!props.limits.timestampComputeAndGraphics || props.limits.timestampPeriod <= 0.0f) return nullptr;

        auto prof = std::unique_ptr<Profiler>{new Profiler{}};
        prof->_tick_ns = props.limits.timestampPeriod;
        prof->_pool = vk::raii::QueryPool{
            dev.device,
            {.queryType = vk::QueryType::eTimestamp, .queryCount = 2u * kMaxDispatches},
        };

        // Measure a 128 MiB device-local copy roofline once before model weights claim VRAM.
        constexpr std::size_t kProbeBytes = 128ULL << 20;
        constexpr std::uint32_t kProbeReps = 4u;
        const vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst;
        BufferImpl src{};
        BufferImpl dst{};
        if (allocate_raw_buffer(dev, kProbeBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, {}, false, src) &&
            allocate_raw_buffer(dev, kProbeBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, {}, false, dst)) {
            vk::raii::CommandBuffer& cmd = dev.default_lane.cmds[dev.default_lane.cmd_idx];
            const vk::BufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = kProbeBytes};
            cmd.reset();
            cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
            cmd.resetQueryPool(*prof->_pool, 0u, 2u);
            cmd.copyBuffer(*src.buffer, *dst.buffer, region);
            cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *prof->_pool, 0u);
            for (std::uint32_t rep = 0u; rep < kProbeReps; ++rep) cmd.copyBuffer(*src.buffer, *dst.buffer, region);
            cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *prof->_pool, 1u);
            cmd.end();
            const vk::CommandBufferSubmitInfo cmd_sub{.commandBuffer = *cmd};
            dev.compute_queue.submit2(vk::SubmitInfo2{.commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_sub});
            dev.compute_queue.waitIdle();

            std::array<std::uint64_t, 2> ts{};
            const auto res = dev.device.getDispatcher()->vkGetQueryPoolResults(
                *dev.device, *prof->_pool, 0u, 2u, sizeof(ts), ts.data(), sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            const double probe_ns = static_cast<double>(ts[1] - ts[0]) * prof->_tick_ns;
            if (res == VK_SUCCESS && probe_ns > 0.0) {
                prof->_copy_gbs = 2.0 * static_cast<double>(kProbeBytes) * kProbeReps / probe_ns;
            }
        }
        return prof;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkrt: profiler init failed: %s\n", e.what());
        return nullptr;
    }
}

// Prints aggregated per-kernel timing and critical-path share to stderr on shutdown.
Profiler::~Profiler() noexcept {
    if (_submits <= kWarmupSubmits) return;
    const double subs = static_cast<double>(_submits - kWarmupSubmits);
    const double host_ms = (_host_samples > 0u) ? (_host_ns * 1e-6 / static_cast<double>(_host_samples)) : 0.0;
    const double lead_ms = _lead_ns * 1e-6 / subs;
    const double window_ms = _window_ns * 1e-6 / subs;
    const double span_ms = _span_ns * 1e-6 / subs;
    const double wall_ms = host_ms + lead_ms + window_ms;

    std::fprintf(stderr, "\n[VKRT_PROFILE] %.0f steady submits | VRAM copy roofline %.1f GB/s\n",
                 subs, _copy_gbs);
    std::fprintf(stderr, "  per step [ms]: wall %.3f = host between steps %.3f + CPU-only record lead %.3f + GPU window %.3f\n",
                 wall_ms, host_ms, lead_ms, window_ms);
    std::fprintf(stderr, "                 GPU window %.3f = GPU span %.3f + launch/wake/CPU-starved %.3f\n",
                 window_ms, span_ms, window_ms - span_ms);
    std::fprintf(stderr, "  crit = critical-path share (own work + launch + preceding barrier drain), sums to GPU span\n");

    std::array<Agg, 128> rows = _agg;
    const auto rows_end = rows.begin() + _agg_count;
    std::sort(rows.begin(), rows_end, [](const Agg& lhs, const Agg& rhs) noexcept { return lhs.crit_ns > rhs.crit_ns; });
    std::fprintf(stderr, "  %-12s %-13s %6s %8s %8s %8s %8s %7s %6s\n",
                 "kernel", "shape MxK", "calls", "crit ms", "us/call", "exec ms", "MB", "GB/s", "%roof");
    double sum_crit_ms = 0.0;
    double sum_mb = 0.0;
    for (auto it = rows.begin(); it != rows_end; ++it) {
        const double calls = static_cast<double>(it->calls) / subs;
        const double crit_ms = it->crit_ns * 1e-6 / subs;
        const double mb = static_cast<double>(it->bytes) * 1e-6 / subs;
        const double gbps = (it->crit_ns > 0.0) ? (static_cast<double>(it->bytes) / it->crit_ns) : 0.0;
        char shape[24] = "-";
        if (it->rows > 0u) std::snprintf(shape, sizeof(shape), "%ux%u", it->rows, it->cols);
        sum_crit_ms += crit_ms;
        sum_mb += mb;
        std::fprintf(stderr, "  %-12s %-13s %6.1f %8.3f %8.2f %8.3f %8.1f %7.1f %6.1f\n",
                     it->name, shape, calls, crit_ms, (calls > 0.0) ? (crit_ms * 1e3 / calls) : 0.0,
                     it->ns * 1e-6 / subs, mb, gbps, (_copy_gbs > 0.0 && gbps > 0.0) ? (100.0 * gbps / _copy_gbs) : 0.0);
    }
    const double ideal_ms = (_copy_gbs > 0.0) ? (sum_mb / _copy_gbs) : 0.0;
    std::fprintf(stderr, "  %-12s %-13s %6s %8.3f %8s %8s %8.1f | weight-ideal %.3f ms = %.1f%% of wall\n",
                 "TOTAL", "", "", sum_crit_ms, "", "", sum_mb, ideal_ms,
                 (wall_ms > 0.0) ? (100.0 * ideal_ms / wall_ms) : 0.0);
}

// Resets the timestamp query pool at the start of a profiled step.
void Profiler::on_begin_cmd(vk::raii::CommandBuffer& cmd) noexcept {
    if (_count != 0u) return;
    // Mid-step async submits keep appending queries, so reset only at the start of a profiled step.
    cmd.resetQueryPool(*_pool, 0u, 2u * kMaxDispatches);
    _t_begin = std::chrono::steady_clock::now();
}

// Records a TopOfPipe timestamp before a kernel dispatch.
void Profiler::on_dispatch_begin(vk::raii::CommandBuffer& cmd, const char* name,
                                 std::uint64_t bytes, std::uint32_t rows, std::uint32_t cols) noexcept {
    if (_count >= kMaxDispatches) {
        _last_qidx = kMaxDispatches;
        return;
    }
    _last_qidx = _count++;
    _recs[_last_qidx] = {name ? name : "other", bytes, rows, cols};
    cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *_pool, _last_qidx * 2u);
}

// Records a BottomOfPipe timestamp immediately after a kernel dispatch.
void Profiler::on_dispatch_end(vk::raii::CommandBuffer& cmd) noexcept {
    if (_last_qidx >= kMaxDispatches) return;
    cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, *_pool, _last_qidx * 2u + 1u);
}

// Captures the timestamp of the first GPU submit within a profiled step.
void Profiler::on_submit() noexcept {
    if (_t_first_submit < _t_begin) _t_first_submit = std::chrono::steady_clock::now();
}

// Collects query results after compute queue idle and folds them into per-shape aggregates.
void Profiler::on_wait_idle(vk::raii::Device& device) noexcept {
    if (_count == 0u) return;
    using Ns = std::chrono::duration<double, std::nano>;
    const std::chrono::steady_clock::time_point prev_done = _t_done;
    _t_done = std::chrono::steady_clock::now();
    ++_submits;

    if (_submits > kWarmupSubmits) {
        std::array<std::uint64_t, 2u * kMaxDispatches> ts{};
        const auto res = device.getDispatcher()->vkGetQueryPoolResults(
            *device, *_pool, 0u, _count * 2u,
            _count * 2u * sizeof(std::uint64_t), ts.data(), sizeof(std::uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (res == VK_SUCCESS) {
            double prev_end = 0.0;
            for (std::uint32_t i = 0u; i < _count; ++i) {
                const double start = static_cast<double>(ts[i * 2u] - ts[0]) * _tick_ns;
                const double end = static_cast<double>(ts[i * 2u + 1u] - ts[0]) * _tick_ns;
                const double crit = std::max(0.0, end - prev_end);
                prev_end = std::max(prev_end, end);

                const Rec& rec = _recs[i];
                std::uint32_t slot = _agg_count;
                for (std::uint32_t j = 0u; j < _agg_count; ++j) {
                    const Agg& agg = _agg[j];
                    if (agg.name == rec.name && agg.rows == rec.rows && agg.cols == rec.cols) {
                        slot = j;
                        break;
                    }
                }
                if (slot == _agg_count) {
                    if (_agg_count == _agg.size()) continue;
                    _agg[_agg_count++] = {rec.name, rec.rows, rec.cols, 0.0, 0.0, 0u, 0u};
                }
                Agg& agg = _agg[slot];
                agg.ns += end - start;
                agg.crit_ns += crit;
                agg.bytes += rec.bytes;
                agg.calls += 1u;
            }
            _span_ns += prev_end;
            _lead_ns += Ns(_t_first_submit - _t_begin).count();
            _window_ns += Ns(_t_done - _t_first_submit).count();
            if (_submits > kWarmupSubmits + 1u && prev_done.time_since_epoch().count() != 0) {
                _host_ns += Ns(_t_begin - prev_done).count();
                _host_samples += 1u;
            }
        }
    }
    _count = 0u;
}

} // namespace vkrt
