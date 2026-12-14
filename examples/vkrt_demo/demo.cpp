// =============================================================================
// vkrt_demo: "Hello World" for GPU compute with vkrt + Slang
//
// Purpose:
//   Runs `out[i] = 2.5 * a[i] + (-0.75) * b[i]` on a Vulkan 1.3 GPU from plain
//   C++23, with zero Vulkan headers or manual descriptor setup.
//
// Two execution paths & two parameter styles shown:
//   - Way 1 (Easy): CPU vectors in -> GPU runs -> CPU vector out (`vkrt::eval`),
//                   passing uniform structs inline (`{...}, {...}`).
//   - Way 2 (Fast): Persistent GPU buffers + `ScratchArena` + `Batch`,
//                   populating `DemoAxpbyArgs` fields dynamically.
// =============================================================================

#include <vkrt/vkrt.hpp>    // Runtime API (no Vulkan headers needed)
#include "demo_axpby.hpp" // Auto-generated at build time from demo.slang

// Generated header location:
//   <build_dir>/generated_shaders/vkrt_demo_shaders/demo_axpby.hpp
//   (pattern: <build_dir>/generated_shaders/<slang_lib>/<kernel>.hpp)
//
// Generated C++ types from `demo.slang`:
//   using DemoAxpbyIn_t  = vkrt::slang::DemoAxpbyIn;  // { FloatPtr a; FloatPtr b; Float2 alpha_beta; }
//   using DemoAxpbyOut_t = vkrt::slang::DemoAxpbyOut; // { DeviceView<float, 1> dst; }
//   struct DemoAxpbyArgs { DemoAxpbyIn input; DemoAxpbyOut output; };
//   inline constexpr vkrt::Kernel<DemoAxpbyArgs, DemoAxpbyIn_t, DemoAxpbyOut_t> kDemoAxpby = ...;

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Compares GPU output against CPU reference to verify correctness.
static float max_diff(std::span<const float> gpu, std::span<const float> cpu) noexcept {
    float worst = 0.0f;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        worst = std::fmax(worst, std::fabs(gpu[i] - cpu[i]));
    }
    return worst;
}

int main() {
    // Step 1: Open the best Vulkan 1.3 compute GPU on this machine.
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vkrt_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // Step 2: Prepare input arrays and a CPU reference in host RAM.
    constexpr std::uint32_t kCount = 4096u;
    constexpr float kAlpha = 2.5f;
    constexpr float kBeta  = -0.75f;

    std::vector<float> a(kCount);
    std::vector<float> b(kCount);
    std::vector<float> expected(kCount);
    for (std::uint32_t i = 0; i < kCount; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 10.0f;
        expected[i] = kAlpha * a[i] + kBeta * b[i];
    }

    // Compute how many 256-thread workgroups are needed to cover `kCount` items.
    const vkrt::Grid grid = kDemoAxpby.workgroups(kCount);

    // -------------------------------------------------------------------------
    // Way 1 (Easy): Auto-stage CPU data with `vkrt::eval`
    // -------------------------------------------------------------------------
    // Use this for simple tools or one-off calls: `vkrt::eval(dev, ...)` lazily
    // allocates a default scratch arena, `io.in()` uploads inputs,
    // `io.out()` downloads results, and the arena resets when done.
    std::vector<float> out_easy(kCount, 0.0f);
    const bool ok_easy = vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
        // Parameter style 1 (inline): pass each uniform struct directly as `{ ... }`,
        // or named as `{.input = {...}, .output = {...}}` (see Way 2 for dynamic `Args`).
        kDemoAxpby.launch(dev, grid,
                          {.a = io.in(a), .b = io.in(b), .alpha_beta = {kAlpha, kBeta}},
                          {.dst = io.out(out_easy)});
    });
    if (!ok_easy) {
        std::fprintf(stderr, "Way 1 (vkrt::eval) failed.\n");
        return 1;
    }
    std::printf("[vkrt_demo] Way 1 (easy): out[0]=%.2f, out[10]=%.2f | max_err=%.2e\n",
                out_easy[0], out_easy[10], static_cast<double>(max_diff(out_easy, expected)));

    // -------------------------------------------------------------------------
    // Way 2 (Fast): Persistent GPU buffers + ScratchArena + Batch
    // -------------------------------------------------------------------------
    // Keep data in VRAM across many dispatches to avoid repeated PCIe copies.
    vkrt::Buffer<float> gpu_a   = dev.alloc<float>(kCount);
    vkrt::Buffer<float> gpu_b   = dev.alloc<float>(kCount);
    vkrt::Buffer<float> gpu_out = dev.alloc<float>(kCount);

    if (!gpu_a.upload(a) || !gpu_b.upload(b)) {
        std::fprintf(stderr, "Upload to GPU failed.\n");
        return 1;
    }

    constexpr std::uint32_t kQuarter  = kCount / 4u;
    constexpr std::uint32_t kQ3Offset = 2u * kQuarter;

    {
        // Combined RAII guard: opens a compute batch + ArenaScope on the device's lazy
        // default arena (or pass your own via `dev.scoped_batch(arena)`). Flushes GPU
        // work first, then rewinds `gpu_tmp` in 0 ns.
        vkrt::ScopedBatch guard = dev.scoped_batch();
        vkrt::ArenaView<float> gpu_tmp = guard.alloc<float>(kCount, 0.0f);

        // Parameter style 2 (dynamic `Args`): populate or update named shader parameters
        // (`args.input`, `args.output`, or `DemoAxpbyIn_t` / `DemoAxpbyOut_t`) at runtime.
        DemoAxpbyArgs args{};
        args.input.a          = gpu_a;
        args.input.b          = gpu_b;
        args.input.alpha_beta = {kAlpha, kBeta};
        args.output.dst       = gpu_tmp;
        kDemoAxpby.launch(dev, grid, args);

        // Partial copy example: zero all of `gpu_out`, then copy only Q3 [2048, 3072).
        // Layout: [ Q1 | Q2 | Q3 | Q4 ] -> [ 0 | 0 | Q3 | 0 ].
        auto q3in_slice  = gpu_tmp.slice(kQ3Offset, kQuarter);
        auto q3out_slice = gpu_out.slice(kQ3Offset, kQuarter);

        dev.fill(gpu_out, 0u); // Zero out everything
        dev.copy(q3in_slice, q3out_slice);
    }

    // Download the final result once from GPU to CPU.
    std::vector<float> out_fast(kCount, 0.0f);
    if (!gpu_out.download(out_fast)) {
        std::fprintf(stderr, "Download from GPU failed.\n");
        return 1;
    }

    std::vector<float> expected_q3_only(kCount, 0.0f);
    std::copy_n(expected.begin() + kQ3Offset, kQuarter, expected_q3_only.begin() + kQ3Offset);
    const float err_easy = max_diff(out_easy, expected);
    const float err_fast = max_diff(out_fast, expected_q3_only);

    std::printf("[vkrt_demo] Way 2 (fast, Q3 only): out[0]=%.2f, out[%u]=%.2f | max_err=%.2e\n",
                out_fast[0], kQ3Offset, out_fast[kQ3Offset], static_cast<double>(err_fast));

    if (err_easy > 1e-5f || err_fast > 1e-5f) {
        std::fprintf(stderr, "[vkrt_demo] ERROR: results do not match reference!\n");
        return 1;
    }
    std::printf("[vkrt_demo] OK\n");
    return 0;
}
