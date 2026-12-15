// =============================================================================
// async_demo: Lock-free multi-threaded GPU recording with ScopedBatchAsync
//
// Purpose:
//   Demonstrates:
//   1. Multiple CPU threads recording GPU batches concurrently via
//      `dev.scoped_batch_async()` with ring-buffered scratch allocations
//      (`batch.alloc<T>`) and zero locks during command recording.
//   2. Cross-batch GPU-side ordering (`batch.wait_device(ticket)`) without
//      blocking the CPU between producer and consumer dispatches.
// =============================================================================

#include <vkrt/vkrt.hpp>
#include "demo_axpby.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

float max_diff(std::span<const float> gpu, std::span<const float> cpu) noexcept {
    float worst = 0.0f;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        worst = std::fmax(worst, std::fabs(gpu[i] - cpu[i]));
    }
    return worst;
}

} // namespace

int main() {
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[async_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    constexpr std::uint32_t kCount = 4096u;
    constexpr std::uint32_t kWorkers = 6u;
    constexpr int kStepsPerWorker = 120; // Exercises 30x wraparound of the 4-slot ring arena

    std::vector<float> host_a(kCount);
    std::vector<float> host_b(kCount);
    for (std::uint32_t i = 0; i < kCount; ++i) {
        host_a[i] = static_cast<float>(i) * 0.25f;
        host_b[i] = 10.0f + static_cast<float>(i % 17u);
    }

    vkrt::Buffer<float> gpu_a = dev.alloc<float>(kCount);
    vkrt::Buffer<float> gpu_b = dev.alloc<float>(kCount);
    if (!gpu_a.upload(host_a) || !gpu_b.upload(host_b)) {
        std::fprintf(stderr, "[async_demo] Initial upload failed.\n");
        return 1;
    }

    const vkrt::Grid grid = kDemoAxpby.workgroups(kCount);

    // -------------------------------------------------------------------------
    // Part 1: Concurrent multi-threaded lock-free recording + ring scratch
    // -------------------------------------------------------------------------
    std::vector<vkrt::Buffer<float>> worker_outs;
    worker_outs.reserve(kWorkers);
    for (std::uint32_t w = 0; w < kWorkers; ++w) {
        worker_outs.push_back(dev.alloc<float>(kCount));
    }

    std::atomic<bool> workers_ok{true};
    {
        std::vector<std::jthread> threads;
        threads.reserve(kWorkers);
        for (std::uint32_t w = 0; w < kWorkers; ++w) {
            threads.emplace_back([&, w]() {
                vkrt::Ticket last{};
                for (int step = 0; step < kStepsPerWorker; ++step) {
                    const float alpha = 1.0f + 0.5f * static_cast<float>(w);
                    const float beta  = -0.25f * static_cast<float>(step + 1);

                    vkrt::ScopedBatchAsync batch = dev.scoped_batch_async();
                    if (last) batch.wait_device(last); // Preserve per-worker write order to worker_outs[w]
                    vkrt::ArenaView<float> tmp = batch.alloc<float>(kCount, 0.0f);
                    kDemoAxpby.launch(batch, grid,
                                      {.a = gpu_a, .b = gpu_b, .alpha_beta = {alpha, beta}},
                                      {.dst = tmp});
                    batch.copy(tmp, worker_outs[w]);
                    last = batch.submit();
                    if (!last) {
                        workers_ok.store(false);
                        return;
                    }
                }
                dev.wait_host(last);
            });
        }
    }

    if (!workers_ok.load()) {
        std::fprintf(stderr, "[async_demo] Worker submission failed.\n");
        return 1;
    }

    float worst_mt = 0.0f;
    std::vector<float> got(kCount);
    std::vector<float> expected(kCount);
    for (std::uint32_t w = 0; w < kWorkers; ++w) {
        if (!worker_outs[w].download(got)) {
            std::fprintf(stderr, "[async_demo] Worker %u download failed.\n", w);
            return 1;
        }
        const float alpha = 1.0f + 0.5f * static_cast<float>(w);
        const float beta  = -0.25f * static_cast<float>(kStepsPerWorker);
        for (std::uint32_t i = 0; i < kCount; ++i) {
            expected[i] = alpha * host_a[i] + beta * host_b[i];
        }
        worst_mt = std::fmax(worst_mt, max_diff(got, expected));
    }
    std::printf("[async_demo] 1. %u threads x %d async batches: max_err=%.2e\n",
                kWorkers, kStepsPerWorker, static_cast<double>(worst_mt));

    // -------------------------------------------------------------------------
    // Part 2: Cross-batch GPU-side dependency via Ticket (no CPU wait between)
    // -------------------------------------------------------------------------
    vkrt::Buffer<float> stage1 = dev.alloc<float>(kCount);
    vkrt::Buffer<float> stage2 = dev.alloc<float>(kCount);

    vkrt::Ticket t1{};
    {
        vkrt::ScopedBatchAsync b1 = dev.scoped_batch_async();
        kDemoAxpby.launch(b1, grid, {.a = gpu_a, .b = gpu_b, .alpha_beta = {2.0f, 3.0f}}, {.dst = stage1});
        t1 = b1.submit();
    }
    vkrt::Ticket t2{};
    {
        vkrt::ScopedBatchAsync b2 = dev.scoped_batch_async();
        b2.wait_device(t1); // GPU waits for stage1 before reading it; CPU keeps going
        kDemoAxpby.launch(b2, grid, {.a = stage1, .b = gpu_b, .alpha_beta = {0.5f, -1.0f}}, {.dst = stage2});
        t2 = b2.submit();
    }
    dev.wait_all();

    if (!stage2.download(got)) {
        std::fprintf(stderr, "[async_demo] Stage 2 download failed.\n");
        return 1;
    }
    for (std::uint32_t i = 0; i < kCount; ++i) {
        const float s1 = 2.0f * host_a[i] + 3.0f * host_b[i];
        expected[i] = 0.5f * s1 - 1.0f * host_b[i];
    }
    const float err_chain = max_diff(got, expected);
    std::printf("[async_demo] 2. Cross-batch GPU wait_device(ticket): max_err=%.2e\n",
                static_cast<double>(err_chain));

    if (worst_mt > 1e-4f || err_chain > 1e-4f) {
        std::fprintf(stderr, "[async_demo] ERROR: verification mismatch!\n");
        return 1;
    }
    std::printf("[async_demo] OK\n");
    return 0;
}
