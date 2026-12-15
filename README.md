# `vkslang`

**CUDA-style type safety on Vulkan 1.3 and Slang in C++23, with zero descriptor sets or manual host/shader struct mirroring.**

`vkslang` lets you write GPU compute shaders in [Slang](https://shader-slang.org/) and launch them from plain C++23 on NVIDIA, AMD, and Intel GPUs. You do not write descriptor sets, manual push constant offsets, or `<vulkan/...>` headers in app code: `spv_header_gen` reflects Slang `uniform` structs from SPIR-V into C++23 structs with compile-time `offsetof` and `static_assert` layout checks, so ABI mismatches fail the C++ build instead of failing silently on the GPU.

**Documentation:**
* [`vkrt`](docs/vkrt.md): Scope, public type legend, and advanced compute/DMA snippets ([full demo](examples/vkrt_demo/demo.cpp))
* [`vkstream`](docs/vkstream.md): Scope, public type legend, and streaming/tiling snippets ([full demo](examples/vkstream_demo/demo.cpp))

## What `vkslang` Does

* **Portable GPU compute:** Run fast compute shaders on NVIDIA, AMD, and Intel Vulkan 1.3 GPUs (ML inference, linear algebra, simulations, signal processing) without CUDA/HIP lock-in.
* **Compile-time ABI contract:** Write `0..N` `uniform` structs in Slang (up to 256 bytes, checked against the GPU's `maxPushConstantsSize` at runtime). At build time, `spv_header_gen` reads the compiled SPIR-V and generates matching C++23 structs (`<Struct>_t`), a `<Kernel>Args` struct, `offsetof`/`kPushBytes` assertions, and a ready-to-use `Kernel` object (`kKernel.launch(dev, grid, args)`).
* **Zero descriptor boilerplate:** Uses 64-bit GPU pointers (Buffer Device Address) and push constants directly, `ScratchArena` for instant temporary GPU memory, and `Batch` to submit many dispatches at once.
* **Data larger than VRAM:** `vkstream` adds background CPU-to-GPU streaming, automatic VRAM caching (LRU / PingPong / LFU), tensor tiling, and multi-GPU work sharing.

## Quick Examples

**1. Shader (`demo.slang`) + Easy Mode (`vkrt::eval`):** best for quick tests; automatically uploads CPU vectors and downloads the result:
```slang
public struct DemoAxpbyIn  { public float* a; public float* b; public float2 alpha_beta; };
public struct DemoAxpbyOut { public DeviceView<float> dst; };

[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID, uint local_id : SV_GroupIndex,
                uniform DemoAxpbyIn input, uniform DemoAxpbyOut output) {
    let i = (group_id.y * 65535u + group_id.x) * 256u + local_id;
    if (i >= output.dst.shape[0]) return;
    output.dst.data[i] = input.alpha_beta.x * input.a[i] + input.alpha_beta.y * input.b[i];
}
```

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby.hpp" // Generated from demo.slang (DemoAxpbyArgs, kDemoAxpby, ...)

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
const vkrt::Grid grid = kDemoAxpby.workgroups(count); // Enough thread groups for `count` items

vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    // io.in() uploads CPU data; io.out() reserves GPU output and downloads it when done.
    kDemoAxpby.launch(dev, grid,
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = io.out(out)});
});
```

**2. Fast Mode (`vkrt::Buffer<T>` + `vkrt::ScopedBatch`):** keep data on the GPU across many runs and reuse instant scratch memory ([full demo](examples/vkrt_demo/demo.cpp)):

```cpp
vkrt::Buffer<float> gpu_a = dev.alloc<float>(count);
vkrt::Buffer<float> gpu_b = dev.alloc<float>(count);
vkrt::Buffer<float> gpu_out = dev.alloc<float>(count);
(void)gpu_a.upload(a);
(void)gpu_b.upload(b);

{
    vkrt::ScopedBatch guard = dev.scoped_batch();
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // Instant temporary GPU array

    DemoAxpbyArgs args{};
    args.input  = {.a = gpu_a, .b = gpu_b, .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = tmp};
    kDemoAxpby.launch(dev, grid, args);
    dev.copy(tmp, gpu_out);
} // Runs the batch, waits for the GPU, and frees `tmp` in 0 ns
```

**3. Data Larger Than VRAM (`vkstream::StreamCache` + `SlotGuard`):** keep 8 blocks in CPU RAM and automatically swap them through 4 VRAM cache slots ([full demo](examples/vkstream_demo/demo.cpp)):

```cpp
#include <vkstream/vkstream.hpp>

vkstream::StreamCache cache;
cache.init(dev, block_views, {.policy = vkstream::EvictionPolicy::Lru}); // Keep recently used blocks
(void)cache.add_slab_slots(4u, block_bytes, vkstream::SlotClass::General);

cache.begin_step();
for (vkstream::UnitId id : access_order) {
    // Loads block `id` into VRAM if missing, and locks its slot until `}`
    vkstream::SlotGuard slot{cache, id};
    use_device_ptr(slot.ptr<float>()); // Typed 64-bit GPU pointer for your shader
}
```

## Components

| Target | Headers / Files | Purpose | Docs |
| :--- | :--- | :--- | :--- |
| `vkslang::vkrt` | `<vkrt/*.hpp>` | Vulkan 1.3 compute runtime (`ComputeDevice`, `Buffer<T>`, `ScratchArena`, `Batch`, `eval`) behind a strict Vulkan header firewall | [docs/vkrt.md](docs/vkrt.md) |
| `vkslang::vkstream` | `<vkstream/*.hpp>` | Pipelined DMA (`DmaPipe`), slabbed VRAM cache (`StreamCache`, `HostStagingPool`, `SlotGuard`), and tensor tiling (`tiled.hpp`) | [docs/vkstream.md](docs/vkstream.md) |
| `vkslang::spv_header_gen` + CMake | `cmake/vkslang.cmake` | Public CMake entry point for declarative Slang builds (`add_slang_library`, `add_specialization_set`, `add_kernel`), SPIR-V reflection, and a shared C++/Slang job limit | [examples/vkrt_demo](examples/vkrt_demo) |

## CMake Shader Builds

Use `find_package(vkslang REQUIRED)` for installed packages. For source-tree builds, `add_subdirectory` loads the same public CMake API through `cmake/vkslang.cmake`. Internal CMake files are implementation details.

`add_slang_library` registers Slang source files and creates an interface target. Link that target to an app to add the generated-header directory and build dependencies.

```cmake
add_slang_library(my_shaders
    ROOT "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/shaders/demo.slang"
)
add_kernel(my_shaders demo_axpby)

target_link_libraries(my_app PRIVATE vkslang::vkrt my_shaders)
```

This creates `<build>/generated_shaders/my_shaders/demo_axpby.spv` and `demo_axpby.hpp`. The app can include `demo_axpby.hpp` and use its generated C++ types and kernel object.

The full `add_kernel` form is:

```cmake
add_kernel(<target> <entry>
    [NAME <output_name>]
    [SPECIALIZE <axis_or_items...>]
    [COLLECTION_HEADER <filename.hpp>]
)
```

* `NAME` sets the full output base name. It defaults to the Slang entry-point name.
* `SPECIALIZE` sets generic parameter axes. Slang accepts type and compile-time value arguments. Each argument token is one axis; use a specialization set or `value|value` for alternatives within one axis.
* A template kernel must provide one `SPECIALIZE` axis for each generic parameter. CMake reports a configuration error when `SPECIALIZE` is missing or incomplete.
* A plain value becomes the output-name suffix. Use `value=>suffix` when the Slang value and file suffix should differ. For example, `SPECIALIZE "2=>2x2" "float=>f32"` generates `foo_2x2_f32.hpp` for `NAME foo`.
* `add_specialization_set` defines a reusable, named list for one specialization axis. Reference it from `SPECIALIZE` with `@name`.
* `COLLECTION_HEADER` creates the named header and collects the generated variants. It is optional. Multiple `add_kernel` calls can add variants to the same collection header.

```cmake
add_specialization_set(my_shaders
    NAME scalar_types
    VALUES
        "float=>flt"
        "double=>dbl"
)
add_kernel(my_shaders axpby
    NAME axpby_scalar
    SPECIALIZE @scalar_types
    COLLECTION_HEADER axpby_variants.hpp
)
```

The example generates `axpby_scalar_flt.hpp`, `axpby_scalar_dbl.hpp`, and `axpby_variants.hpp`. The collection header contains `kAxpbyVariants`. Runtime options, such as subgroup pinning, stay in C++ and are not part of the build API.

For multiple generic parameters, pass one axis per `SPECIALIZE` item. The axis order must match the Slang generic parameter order. For example, given `void gemm<T, let Tile>()`:

```cmake
add_specialization_set(my_shaders
    NAME matrix_types
    VALUES
        "float=>f32"
        "double=>f64"
)
add_specialization_set(my_shaders
    NAME tile_sizes
    VALUES
        "8=>t8"
        "16=>t16"
)
add_kernel(my_shaders gemm
    NAME gemm
    SPECIALIZE @matrix_types @tile_sizes
    COLLECTION_HEADER gemm_variants.hpp
)
```

This creates the Cartesian product:

```text
gemm_f32_t8.hpp
gemm_f32_t16.hpp
gemm_f64_t8.hpp
gemm_f64_t16.hpp
```

For a one-off axis, `SPECIALIZE "float=>f32|double=>f64" "8=>t8|16=>t16"` has the same meaning. `|` separates alternatives inside one generic parameter; separate arguments represent different generic parameters.

Slang shader compilations run in a dedicated `vkslang_compile` CMake job pool (active with Ninja). Set `VKSLANG_MAX_BUILD_JOBS` before loading vkslang to cap concurrent `slangc` invocations:

```cmake
set(VKSLANG_MAX_BUILD_JOBS 8 CACHE STRING "Maximum concurrent Slang compile jobs")
```

## Requirements

* C++23 compiler (GCC 14+ or Clang 18+) and CMake 3.26 or newer
* Vulkan 1.3 SDK (`Vulkan::Vulkan`)
* `slangc` (Shader Slang) plus optional `spirv-opt` and `spirv-val`
* Optional: OpenMP (speeds up `vkstream::DmaPipe` host copies)

## Build and Run Demos

```bash
cmake -B build -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build -j8
./build/examples/vkrt_demo
./build/examples/vkstream_demo
```

See [examples/vkrt_demo/demo.cpp](examples/vkrt_demo/demo.cpp) and [examples/vkstream_demo/demo.cpp](examples/vkstream_demo/demo.cpp) for full walkthroughs.

## Integration

### Git Submodule (`add_subdirectory`)

```cmake
set(VKSLANG_MAX_BUILD_JOBS 8 CACHE STRING "Maximum concurrent build jobs")
add_subdirectory(third_party/vkslang)

add_slang_library(my_shaders ROOT "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
add_kernel(my_shaders my_entry)

target_link_libraries(my_app PRIVATE vkslang::vkrt vkslang::vkstream my_shaders)
```

### Installed Package (`find_package`)

```bash
cmake --install build --prefix /usr/local
```

```cmake
find_package(vkslang REQUIRED)

add_slang_library(my_shaders ROOT "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
add_kernel(my_shaders my_entry)

target_link_libraries(my_app PRIVATE vkslang::vkrt vkslang::vkstream my_shaders)
```

## License

MIT. See [LICENSE](LICENSE).
