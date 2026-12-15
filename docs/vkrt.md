# `vkrt`: C++23 Vulkan 1.3 Compute Runtime

See [README](../README.md) for quick examples, [vkstream](vkstream.md) for streaming data larger than VRAM, and [examples/vkrt_demo/demo.cpp](../examples/vkrt_demo/demo.cpp) for the full runnable walkthrough.

## Scope

`vkrt` is a minimal GPU compute runtime: it compiles/launches Slang shaders, manages GPU memory, and records command batches on Vulkan 1.3 with zero `<vulkan/...>` headers in your code.
It is **not** a graphics engine — there are no swapchains, render passes, descriptor sets, or manual push-constant byte math.

## Public Types Legend

**Rule of thumb:** start with `vkrt::eval` + `HostIO` for simple calls; switch to `Buffer<T>` + `ScopedBatch` once data stays on the GPU across many launches. All `Host*` types describe CPU RAM; `Device*` types describe GPU VRAM.

### Device (GPU)

| Type / Function | Header | What it is & why you use it |
| :--- | :--- | :--- |
| `ComputeDevice`, `DeviceKind` | [device.hpp](../include/vkrt/device.hpp) | Your GPU handle (`create()`, `kind()` = `Discrete` / `Integrated` / `Cpu`). Allocates memory, launches shaders, and runs copies. |
| `Buffer<T>`, `RawBuffer` | [buffer.hpp](../include/vkrt/buffer.hpp) | Owns GPU VRAM (`alloc<T>`) or fast-transfer CPU RAM (`alloc_host<T>`). `.slice()` uses elements on `Buffer<T>` and bytes on `RawBuffer`. |
| `BufferSlice` | [buffer.hpp](../include/vkrt/buffer.hpp) | Lightweight byte-level view of part of a buffer (`.slice(byte_off, byte_len)`). Passed to `copy()`, `fill()`, and `GpuGrid`. |
| `DevicePtr<T>` | [buffer.hpp](../include/vkrt/buffer.hpp) | Type-safe 64-bit GPU pointer for shader structs (catches wrong element types or raw integers at compile time). |
| `DeviceView<T, Rank>` | [buffer.hpp](../include/vkrt/buffer.hpp) | GPU pointer + N-D `shape[Rank]` (default `Rank = 1`) matching Slang's `DeviceView<T, Rank>` struct byte-for-byte. |
| `ScratchArena`, `ArenaScope`, `ArenaView<T>` | [arena.hpp](../include/vkrt/arena.hpp) | One pre-allocated GPU slab that hands out temporary arrays instantly by moving a pointer — no slow per-step Vulkan allocations. |
| `ArenaLayout`, `SlabLayout` | [arena.hpp](../include/vkrt/arena.hpp), [slang_abi.hpp](../include/vkrt/slang_abi.hpp) | Pre-computes aligned offsets inside a `ScratchArena` (256 B) or raw workspace slab (64 B) so multiple arrays pack cleanly. |
| `Batch`, `ScopedBatch` | [device.hpp](../include/vkrt/device.hpp) | Bundles multiple launches, copies, and fills into one GPU submission. `ScopedBatch` also resets temporary arena memory at `}`. |
| `ScopedBatchAsync`, `Ticket` | [device.hpp](../include/vkrt/device.hpp) | Thread-safe, lock-free async batch (`scoped_batch_async()`). Any async compute or copy returns a `Ticket` for `dev.wait_host(t)` (CPU) or `wait_device(t)` (GPU). |
| `TransferCopy` | [device.hpp](../include/vkrt/device.hpp) | `{src, dst}` pair of `BufferSlice`s passed to `copy()` or `transfer_async()`. |
| `Grid`, `GpuGrid`, `DispatchOpts` | [kernel.hpp](../include/vkrt/kernel.hpp) | Launch thread-group counts `(x, y, z)` on the CPU (`Grid`) or from VRAM (`GpuGrid`), plus optional barrier/profiler flags. |
| `Kernel`, `KernelSpec` | [kernel.hpp](../include/vkrt/kernel.hpp) | Auto-generated object (`kMyKernel`) holding the compiled shader, thread-group size, and typed `launch()` (also emits `<Kernel>Args`). |
| `vkrt::slang` PODs & pointer aliases | [slang_abi.hpp](../include/vkrt/slang_abi.hpp) | `Float2`–`Float4`, `Uint2`–`Uint4`, `Int2`–`Int4`, and `FloatPtr`–`Uvec4Ptr` matching Slang scalar layout. |

### Host (CPU)

| Type / Function | Header | What it is & why you use it |
| :--- | :--- | :--- |
| `HostView<T, Rank>` | [buffer.hpp](../include/vkrt/buffer.hpp) | Lightweight N-D view over a flat CPU array (mirrors `DeviceView<T, Rank>`). Used by `vkstream` tiling/streaming helpers. |
| `HostIO`, `vkrt::eval` | [eval.hpp](../include/vkrt/eval.hpp) | Easiest entry point: `io.in(vec)` uploads CPU data, `io.out(vec)` reserves GPU output and downloads it when `eval` finishes. |

## Usage Snippets

Short snippets covering every item in the legend above (for complete programs, see [examples/vkrt_demo/demo.cpp](../examples/vkrt_demo/demo.cpp)).

### 1. Device & Generated Kernel (`ComputeDevice`, `DeviceKind`, `Kernel`, `KernelSpec`, `Grid`, `DispatchOpts`, `vkrt::eval`, `HostIO`)

At build time, `spv_header_gen` creates `<build>/generated_shaders/<lib>/<kernel>.hpp` containing your C++ parameter structs and `k<Kernel>` (a `Kernel` / `KernelSpec`). For simple one-off calls, `vkrt::eval` + `HostIO` handles all uploads and downloads for you:

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby.hpp" // Gives you DemoAxpbyIn_t, DemoAxpbyOut_t, DemoAxpbyArgs, kDemoAxpby

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
if (dev.kind() == vkrt::DeviceKind::Discrete) { /* dedicated GPU */ }
const vkrt::Grid grid = kDemoAxpby.workgroups(count);
(void)vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    kDemoAxpby.launch(dev, grid, vkrt::DispatchOpts{.barrier_after = true},
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}}, {.dst = io.out(out)});
});
```

### 2. Buffers, Views & Slang Types (`Buffer<T>`, `RawBuffer`, `BufferSlice`, `DevicePtr<T>`, `DeviceView<T, Rank>`, `HostView<T, Rank>`, `vkrt::slang`)

`Buffer<T>` and `RawBuffer` own memory; `BufferSlice` selects sub-ranges (bytes on `RawBuffer`/`BufferSlice`, elements on `Buffer<T>`/`ArenaView<T>`). `DevicePtr<T>`, `DeviceView<T, Rank>`, and `vkrt::slang` PODs go into shader structs, while `HostView<T, Rank>` wraps CPU arrays:

```cpp
vkrt::Buffer<float> buf = dev.alloc<float>(rows * cols);     // Or dev.alloc<float>(n, 0.0f) to zero-fill
vkrt::RawBuffer raw = dev.alloc_raw(1024);                   // Untyped byte buffer

vkrt::BufferSlice part   = buf.slice(offset, count).slice(0, count * sizeof(float));
vkrt::DevicePtr<float> p = buf;                              // Typed 64-bit GPU pointer
vkrt::slang::Float2 ab   = {2.5f, -0.75f};                   // Matches Slang float2
auto dev_1d  = buf.view();                                   // DeviceView<float, 1>
auto dev_2d  = vkrt::DeviceView<float, 2>::from(buf, rows, cols);
vkrt::HostView<const float, 2> host_2d{cpu_vec.data(), rows, cols};
```

### 3. Scratch Memory, Layouts & Batches (`ScratchArena`, `ArenaScope`, `ArenaView<T>`, `ArenaLayout`, `SlabLayout`, `ScopedBatch`, `Batch`)

Allocating new GPU buffers in a loop is slow. Instead, `vkrt` lets you carve instant temporary arrays (`ArenaView<T>`) out of one pre-allocated `ScratchArena` and group commands into a `Batch`. Pick one of these patterns:

**3a. Automatic sync batch (`ScopedBatch`) — best default for loops:**
Use this when you want temporary GPU memory for one step and it is fine to wait for the GPU at `}`. It submits all commands, waits, and resets the scratch memory safely in the right order.

```cpp
{
    vkrt::ScopedBatch guard = dev.scoped_batch();
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // Instant temp array (zero-filled)
    dev.fill(buf, 0u);
    dev.copy(tmp.slice(0, count), buf.slice(0, count));
} // Submits GPU work, waits until done, then frees `tmp`
```

**3b. Custom arena across batches (`ScratchArena` + `ArenaScope` + `Batch`) — when temps outlive one submit:**
Use this when temporary data must survive across multiple `Batch` submissions, or when you want a custom-sized arena instead of the 16 MiB default. Keeping `ArenaScope` outside `Batch` lets you submit work without wiping `tmp` yet.

```cpp
vkrt::ScratchArena arena = dev.alloc_arena(32ULL << 20); // Your own 32 MiB scratch slab
{
    vkrt::ArenaScope scope = arena.scope();               // Memory stays valid until this `}`
    vkrt::ArenaView<float> tmp = scope.alloc<float>(count);
    {
        vkrt::Batch batch = dev.batch();
        kDemoAxpby.launch(dev, grid, args); // Writes into `tmp`
    } // Submits and waits here, but `tmp` is STILL valid
    {
        vkrt::Batch batch = dev.batch();
        dev.copy(tmp, buf);                 // Second batch reads the same `tmp`
    }
} // ArenaScope ends -> rewinds `tmp`
```

**3c. Non-blocking submit (`Batch::submit_async`) — when the CPU should not wait:**
Use this when the CPU should keep working (preparing the next step or streaming data) while the GPU computes. It returns a `Ticket`. Keep `ArenaScope` alive until `dev.wait_host(ticket)` finishes — otherwise the arena would reset while the GPU is still reading `tmp`.

```cpp
vkrt::ScratchArena& arena = dev.default_arena(); // Or your own dev.alloc_arena(...)
{
    vkrt::ArenaScope scope = arena.scope();
    vkrt::ArenaView<float> tmp = scope.alloc<float>(count);
    vkrt::Ticket ticket{};
    {
        vkrt::Batch batch = dev.batch();
        kDemoAxpby.launch(dev, grid, args);
        ticket = batch.submit_async(); // Starts GPU work and returns to CPU right away
    }
    // ... CPU can do other work here ...
    dev.wait_host(ticket); // Wait before `}` rewinds `tmp`
}
```

**3d. Packing multiple arrays (`ArenaLayout`, `SlabLayout`) — when you size one buffer up front:**
Use `ArenaLayout` to bind several `BufferSlice`s out of a `ScratchArena`, or `SlabLayout` to pack multiple `DeviceView`s into one raw GPU allocation:

```cpp
vkrt::BufferSlice s0, s1;
vkrt::ArenaLayout al;
al.add(s0, bytes0); al.add(s1, bytes1);
(void)al.bind(arena); // Carves s0, s1 at 256-byte alignment

vkrt::SlabLayout sl{.base_addr = raw.addr()};
auto mat_a = sl.tensor<float>(rows, cols); // DeviceView<float, 2> inside `raw`
```

**3e. Lock-free multi-threaded async batches (`ScopedBatchAsync` + `Ticket`) — when multiple CPU threads record concurrently:**
Each `dev.scoped_batch_async()` acquires a pooled lane + 4-slot ring arena in ~0 ns, records `alloc`/`launch`/`copy`/`fill` lock-free, and submits asynchronously at `}` (or `.submit()`). Use `batch.wait_device(ticket)` to chain dependent batches on the GPU, and `dev.wait_host(ticket)` or `dev.wait_all()` before reading results on the CPU ([full demo](../examples/async_demo/demo.cpp)):

```cpp
vkrt::Ticket t1{};
{
    vkrt::ScopedBatchAsync batch = dev.scoped_batch_async();
    auto tmp = batch.alloc<float>(count, 0.0f); // Lives in ring slot until GPU finishes
    kDemoAxpby.launch(batch, grid, {.a = a, .b = b, .alpha_beta = {2.0f, 3.0f}}, {.dst = tmp});
    batch.copy(tmp, stage1);
    t1 = batch.submit(); // Fire-and-forget; no CPU wait
}
{
    vkrt::ScopedBatchAsync batch = dev.scoped_batch_async();
    batch.wait_device(t1); // GPU waits for t1; CPU keeps going
    kDemoAxpby.launch(batch, grid, {.a = stage1, .b = b, .alpha_beta = {0.5f, -1.0f}}, {.dst = stage2});
}
dev.wait_all();
```

### 4. GPU-Chosen Grid Size (`GpuGrid`, `alloc_grid`)

Normally, the CPU passes a fixed `Grid` to `launch()`. When only the GPU knows how much work there is (for example, after a filter kernel counts matching items), allocate a `GpuGrid` inside the batch so the first kernel writes `[x, y, z]` workgroup counts and the second kernel launches directly with it:

* **`guard.alloc_grid()` (`GpuGrid`)**: Reserves 3 `uint32_t` numbers `[x, y, z]` in scratch VRAM. It passes straight into shader `uint32_t*` fields and into `launch()`. (For a persistent buffer, wrap `dev.alloc<std::uint32_t>(3)` in `vkrt::GpuGrid{buf}`.)
* **`launch(dev, gpu_grid, ...)`**: Automatically waits on the GPU for prior writes to `gpu_grid`, then runs the kernel using the `[x, y, z]` grid stored in VRAM instead of a CPU `Grid`.

```cpp
{
    vkrt::ScopedBatch guard = dev.scoped_batch();
    vkrt::GpuGrid gpu_grid = guard.alloc_grid();
    // 1. Producer kernel writes [x, y, z] workgroup counts into `gpu_grid`.
    kCountWork.launch(dev, count_grid, {.src = buf}, {.grid_out = gpu_grid});
    // 2. Consumer kernel reads [x, y, z] straight from VRAM (no CPU wait or readback).
    kMyKernel.launch(dev, gpu_grid, {.src = buf}, {.dst = buf});
}
```

### 5. Background Copies Between CPU and GPU (`alloc_host`, `TransferCopy`, `transfer_async`, `Ticket`)

`upload()` and `download()` block the CPU until the copy finishes. To keep the CPU working while data moves over PCIe, start a background copy with `transfer_async`:

* **`alloc_host<T>(count)`**: Allocates CPU RAM that the GPU can copy directly over PCIe ("pinned" memory). Write or read it on the CPU via `.mapped()`.
* **`TransferCopy{src, dst}`**: One `{source, destination}` pair of buffer slices to copy (CPU → GPU or GPU → CPU).
* **`dev.transfer_async(copies)`**: Starts copying all `TransferCopy` pairs in the background and returns a `Ticket` right away.
* **`dev.wait_device(ticket)`**: Makes the GPU's next compute launch wait until the copy finishes (the CPU keeps running). Use `dev.wait_host(ticket)` when the CPU needs to wait (for example, before reading downloaded data).

```cpp
vkrt::Buffer<float> pinned = dev.alloc_host<float>(count);
std::ranges::fill(pinned.mapped(), 1.0f); // Fill pinned CPU RAM

const std::array<vkrt::TransferCopy, 1> copies{{{pinned, buf}}}; // {src, dst}
const vkrt::Ticket copied = dev.transfer_async(copies); // Starts background PCIe copy
// ... CPU can prepare the next step here ...

dev.wait_device(copied); // GPU waits for copy before running the kernel
kMyKernel.launch(dev, grid, {.src = buf}, {.dst = out});
```
