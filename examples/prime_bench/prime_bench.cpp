// =============================================================================
// prime_bench: 64-bit Deterministic Miller-Rabin Prime Search Benchmark
//
// Purpose:
//   Compares CPU (1 thread & all cores) vs. Vulkan 1.3 GPU (vkrt + Slang) on a
//   compute-bound cryptographic/number-theory workload: testing millions of
//   64-bit odd integers near 2^60 using 64-bit Montgomery modular
//   exponentiation (the core primitive of RSA) and deterministic 7-base
//   Miller-Rabin primality testing.
// =============================================================================

#include <vkrt/vkrt.hpp>
#include "prime_search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

struct BenchResult {
    std::uint64_t count = 0;
    std::uint64_t xor_hash = 0;
    double elapsed_ms = 0.0;
};

// Fast CPU 64-bit modular multiplication via 128-bit integer arithmetic.
inline std::uint64_t cpu_mul_mod(std::uint64_t a, std::uint64_t b, std::uint64_t mod) noexcept {
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
}

inline std::uint64_t cpu_pow_mod(std::uint64_t base, std::uint64_t exp, std::uint64_t mod) noexcept {
    std::uint64_t res = 1ULL;
    std::uint64_t cur = base % mod;
    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) res = cpu_mul_mod(res, cur, mod);
        exp >>= 1ULL;
        if (exp != 0ULL) cur = cpu_mul_mod(cur, cur, mod);
    }
    return res;
}

inline bool cpu_mr_witness(std::uint64_t a, std::uint64_t d, int s, std::uint64_t n) noexcept {
    const std::uint64_t am = a % n;
    if (am == 0ULL) return true;
    std::uint64_t x = cpu_pow_mod(am, d, n);
    if (x == 1ULL || x == n - 1ULL) return true;
    for (int r = 1; r < s; ++r) {
        x = cpu_mul_mod(x, x, n);
        if (x == n - 1ULL) return true;
    }
    return false;
}

inline bool cpu_is_prime_u64(std::uint64_t n) noexcept {
    if (n < 2ULL) return false;
    if (n == 2ULL || n == 3ULL || n == 5ULL || n == 7ULL ||
        n == 11ULL || n == 17ULL || n == 31ULL) return true;
    if ((n & 1ULL) == 0ULL) return false;

    const std::uint64_t s32 = (n & 0xFFFFFFFFULL) + (n >> 32);
    const std::uint32_t r32 = static_cast<std::uint32_t>(s32 & 0xFFFFFFFFULL) +
                              static_cast<std::uint32_t>(s32 >> 32);
    if ((r32 % 3u) == 0u || (r32 % 5u) == 0u || (r32 % 17u) == 0u) return false;

    const std::uint32_t c30 = static_cast<std::uint32_t>(n & 0x3FFFFFFFULL) +
                              static_cast<std::uint32_t>((n >> 30) & 0x3FFFFFFFULL) +
                              static_cast<std::uint32_t>(n >> 60);
    if ((c30 % 7u) == 0u || (c30 % 11u) == 0u || (c30 % 31u) == 0u) return false;

    const std::uint64_t nm1 = n - 1ULL;
    const int s = std::countr_zero(nm1);
    const std::uint64_t d = nm1 >> s;

    static constexpr std::array<std::uint64_t, 7> kBases{
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (std::uint64_t a : kBases) {
        if (!cpu_mr_witness(a, d, s, n)) return false;
    }
    return true;
}

BenchResult run_cpu_range(std::uint64_t base, std::uint32_t count, std::uint32_t threads) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    std::vector<std::uint64_t> counts(threads, 0ULL);
    std::vector<std::uint64_t> xors(threads, 0ULL);

    if (threads <= 1u) {
        std::uint64_t c = 0ULL;
        std::uint64_t x = 0ULL;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const std::uint64_t n = base + static_cast<std::uint64_t>(i) * 2ULL;
            if (cpu_is_prime_u64(n)) {
                ++c;
                x ^= n;
            }
        }
        counts[0] = c;
        xors[0] = x;
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(threads);
        for (std::uint32_t tid = 0u; tid < threads; ++tid) {
            pool.emplace_back([&, tid]() {
                const std::uint32_t begin = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(count) * tid) / threads);
                const std::uint32_t end = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(count) * (tid + 1u)) / threads);
                std::uint64_t c = 0ULL;
                std::uint64_t x = 0ULL;
                for (std::uint32_t i = begin; i < end; ++i) {
                    const std::uint64_t n = base + static_cast<std::uint64_t>(i) * 2ULL;
                    if (cpu_is_prime_u64(n)) {
                        ++c;
                        x ^= n;
                    }
                }
                counts[tid] = c;
                xors[tid] = x;
            });
        }
    }

    const auto t1 = clock::now();
    BenchResult out{};
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    for (std::uint32_t tid = 0u; tid < threads; ++tid) {
        out.count += counts[tid];
        out.xor_hash ^= xors[tid];
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    constexpr std::uint32_t kMaxCount = 1'000'000'000u;
    std::uint32_t count = 4'194'304u; // 4M odd candidates (span of 8.38M integers)
    if (argc >= 2) {
        char* end_ptr = nullptr;
        const unsigned long long parsed = std::strtoull(argv[1], &end_ptr, 10);
        if (end_ptr == argv[1] || *end_ptr != '\0' || parsed == 0ull || parsed > kMaxCount) {
            std::fprintf(stderr, "Usage: %s [count in 1..%u]\n", argv[0], kMaxCount);
            return 1;
        }
        count = static_cast<std::uint32_t>(parsed);
    }
    constexpr std::uint64_t kBase = (1ULL << 60) + 1ULL; // ~1.15e18

    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }

    const vkrt::Grid grid = kPrimeSearch.workgroups(count);
    const std::size_t num_wg = static_cast<std::size_t>(grid.x) * grid.y;
    vkrt::Buffer<std::uint64_t> gpu_summary = dev.alloc<std::uint64_t>(num_wg * 2u);
    std::vector<std::uint64_t> host_summary(num_wg * 2u, 0ULL);

    PrimeSearchArgs args{};
    args.input  = {.base = kBase, .count = count};
    args.output = {.wg_summary = gpu_summary};

    using clock = std::chrono::steady_clock;

    // Warmup (compiles SPIR-V -> GPU pipeline on first launch).
    const auto w0 = clock::now();
    {
        vkrt::Batch batch = dev.batch();
        kPrimeSearch.launch(dev, grid, args);
    }
    const auto w1 = clock::now();
    const double warmup_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    // Steady-state GPU benchmark (best of 5 runs to filter OS/driver jitter).
    constexpr int kGpuRuns = 5;
    double best_gpu_ms = 1e30;
    for (int run = 0; run < kGpuRuns; ++run) {
        const auto t0 = clock::now();
        {
            vkrt::Batch batch = dev.batch();
            kPrimeSearch.launch(dev, grid, args);
        }
        const auto t1 = clock::now();
        best_gpu_ms = std::min(best_gpu_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    if (!gpu_summary.download(host_summary)) {
        std::fprintf(stderr, "GPU download failed.\n");
        return 1;
    }

    BenchResult gpu_res{};
    gpu_res.elapsed_ms = best_gpu_ms;
    for (std::size_t wg = 0; wg < num_wg; ++wg) {
        gpu_res.count += host_summary[wg * 2u + 0u];
        gpu_res.xor_hash ^= host_summary[wg * 2u + 1u];
    }

    const std::uint32_t hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const BenchResult cpu_mt = run_cpu_range(kBase, count, hw_threads);
    const bool run_1t = (count <= 16'777'216u);
    const BenchResult cpu_1t = run_1t ? run_cpu_range(kBase, count, 1u) : BenchResult{};

    const auto m_per_sec = [count](double ms) noexcept {
        return (static_cast<double>(count) / 1e6) / (ms / 1000.0);
    };

    std::printf("===========================================================================\n");
    std::printf("vkslang prime_bench: 64-bit Deterministic Miller-Rabin (Montgomery ModExp)\n");
    std::printf("GPU       : %s (VRAM free: %.0f MiB)\n",
                dev.name().data(), static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));
    std::printf("Range     : [%llu, %llu) (%u odd candidates)\n",
                static_cast<unsigned long long>(kBase),
                static_cast<unsigned long long>(kBase + static_cast<std::uint64_t>(count) * 2ULL),
                count);
    std::printf("---------------------------------------------------------------------------\n");
    if (run_1t) {
        std::printf("CPU (1 thread)   : %8.2f ms | %6.2f M cand/s | primes: %llu\n",
                    cpu_1t.elapsed_ms, m_per_sec(cpu_1t.elapsed_ms),
                    static_cast<unsigned long long>(cpu_1t.count));
        std::printf("CPU (%2u threads) : %8.2f ms | %6.2f M cand/s | primes: %llu (%.1fx vs 1T)\n",
                    hw_threads, cpu_mt.elapsed_ms, m_per_sec(cpu_mt.elapsed_ms),
                    static_cast<unsigned long long>(cpu_mt.count),
                    cpu_1t.elapsed_ms / cpu_mt.elapsed_ms);
        std::printf("GPU (vkrt+Slang) : %8.2f ms | %6.2f M cand/s | primes: %llu (%.1fx vs 1T, %.1fx vs %uT)\n",
                    gpu_res.elapsed_ms, m_per_sec(gpu_res.elapsed_ms),
                    static_cast<unsigned long long>(gpu_res.count),
                    cpu_1t.elapsed_ms / gpu_res.elapsed_ms,
                    cpu_mt.elapsed_ms / gpu_res.elapsed_ms,
                    hw_threads);
    } else {
        std::printf("CPU (1 thread)   :  skipped (count > 16M)\n");
        std::printf("CPU (%2u threads) : %8.2f ms | %6.2f M cand/s | primes: %llu\n",
                    hw_threads, cpu_mt.elapsed_ms, m_per_sec(cpu_mt.elapsed_ms),
                    static_cast<unsigned long long>(cpu_mt.count));
        std::printf("GPU (vkrt+Slang) : %8.2f ms | %6.2f M cand/s | primes: %llu (%.1fx vs %uT)\n",
                    gpu_res.elapsed_ms, m_per_sec(gpu_res.elapsed_ms),
                    static_cast<unsigned long long>(gpu_res.count),
                    cpu_mt.elapsed_ms / gpu_res.elapsed_ms,
                    hw_threads);
    }
    std::printf("GPU 1st dispatch : %8.2f ms (includes pipeline compile)\n", warmup_ms);
    std::printf("---------------------------------------------------------------------------\n");

    const bool match = (gpu_res.count == cpu_mt.count) &&
                       (gpu_res.xor_hash == cpu_mt.xor_hash) &&
                       (!run_1t || (gpu_res.count == cpu_1t.count && gpu_res.xor_hash == cpu_1t.xor_hash));
    std::printf("Verification     : %s (xor=0x%016llx)\n",
                match ? "OK (bit-exact match)" : "MISMATCH!",
                static_cast<unsigned long long>(gpu_res.xor_hash));
    std::printf("===========================================================================\n");

    return match ? 0 : 1;
}
