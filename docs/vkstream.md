# `vkstream`: VRAM Streaming, Caching, and Tiling

See [README](../README.md) for quick examples, [vkrt](vkrt.md) for the underlying GPU runtime, and [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp) for the full runnable walkthrough.

## Scope

`vkstream` is built for datasets and model weights that are larger than GPU VRAM: it streams chunks over PCIe, caches hot blocks in fixed VRAM slots, and splits large tensors into small chunks or 2D tiles.
It is **not** a shader library or file/network loader — it expects byte spans or arrays already in host RAM (or `mmap`) and calls your own `vkrt` kernels on each piece.

## Public Types & Helpers Legend

Tiling helpers below take `vkrt::HostView<T, Rank>` from [vkrt](vkrt.md).

| Type / Helper | Header | What it is & why you use it |
| :--- | :--- | :--- |
| `DmaPipe` | [dma_pipe.hpp](../include/vkstream/dma_pipe.hpp) | Fast 2-buffer uploader. Splits big RAM blocks into 16 MiB chunks so CPU copies and PCIe transfers overlap (skips staging on shared-memory GPUs). |
| `HostStagingPool` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Copies read-only RAM blocks into GPU-friendly pinned memory once, so `StreamCache` can pull them straight into VRAM without extra CPU copies. |
| `StreamCache`, `UnitId` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Fixed-size VRAM cache indexed by `UnitId` (`uint32_t`). Loads missing blocks on demand and replaces old ones when full. |
| `StreamCacheConfig`, `EvictionPolicy`, `SlotClass` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Cache settings: choose how full slots are replaced (`Lru` = oldest, `PingPong` = alternating, `Lfu` = least used) and `General` vs `Dedicated` slots. |
| `SlotGuard` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Safety lock for one block: loads it if missing, gives `.ptr<T>()`, `.slice()`, or `.addr()`, and unlocks at `}`. |
| `ScopedExpansion` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Temporarily borrows extra free VRAM for more cache slots during a heavy step, then gives that VRAM back at `}`. |
| `CacheStats` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Simple counters from `cache.stats()` (`hits`, `misses`, `bytes_streamed`, `vram_bytes`, slot counts) to check cache efficiency. |
| `chunk_size`, `for_chunks`, `stream_in`, `stream_out`, `stream_inout` | [tiled.hpp](../include/vkstream/tiled.hpp) | Picks how many outer slices fit your VRAM budget (`chunk_size`), loops chunks (`for_chunks`, also multi-GPU), or streams `in` / `out` / `inout`. |
| `Tile2D`, `upload_tile`, `download_tile` | [tiled.hpp](../include/vkstream/tiled.hpp) | Coordinates and helpers to move rectangular 2D sub-blocks when a matrix is too wide or tall to fit in VRAM. |

## Usage Snippets

Short snippets covering every item in the legend above (for complete programs, see [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp)).

### 1. Fast Bulk Upload (`DmaPipe`)

A single giant copy leaves the GPU waiting. `DmaPipe` splits big uploads (tens of MiB+) into chunks so the CPU prepares chunk `N+1` while chunk `N` travels over PCIe (timeline steps must strictly increase):

```cpp
vkstream::DmaPipe pipe{dev};
const std::uint64_t steps = pipe.required_steps(host_blob.size(), vram_dst);
const std::uint64_t first = dev.transfer_step() + 1ULL;
const std::uint64_t last  = first + steps - 1ULL;
if (pipe.stream_async(host_blob, vram_dst, first, last)) {
    dev.wait_transfer_on_gpu(last); // Next compute launch waits on GPU; CPU keeps going
}
```

### 2. Cache Tuning & Extras (`HostStagingPool`, `StreamCacheConfig`, `EvictionPolicy`, `SlotClass`, `ScopedExpansion`, `CacheStats`)

Building on the basic `StreamCache` + `SlotGuard` loop in [README](../README.md): use `HostStagingPool` to skip CPU copies on misses, `prewarm` / `prefetch` to hide transfer latency, `ScopedExpansion` to borrow extra VRAM temporarily, and `CacheStats` to tune slot counts:

```cpp
vkstream::HostStagingPool pinned;
(void)pinned.stage(dev, units, hot_order, host_budget); // Pin hot RAM once for zero-copy DMA
vkstream::StreamCacheConfig cfg{.policy = vkstream::EvictionPolicy::Lfu};
cache.init(dev, units, cfg, &pinned);
cache.prewarm(hot_order);

{
    vkstream::ScopedExpansion extra{cache, free_vram_budget, max_unit_bytes}; // Extra slots, freed at }
    cache.begin_step();
    cache.prefetch(upcoming_ids, vkstream::SlotClass::General);
}
vkstream::CacheStats st = cache.stats(); // Check st.hits, st.misses, st.bytes_streamed
```

### 3. Tensor Chunking (`chunk_size`, `stream_in`, `stream_out`, `stream_inout`)

When a tensor is bigger than VRAM, process one chunk of outer slices at a time (`gpu_in` / `gpu_out` only need room for `chunk` slices). Pick `stream_in` (upload only), `stream_out` (download only), or `stream_inout` (both):

```cpp
vkrt::HostView<const float, 3> in_3d{host_in.data(), total_slices, rows, cols};
vkrt::HostView<float, 3>       out_3d{host_out.data(), total_slices, rows, cols};
const std::uint32_t chunk = vkstream::chunk_size(in_3d, vram_budget); // Slices per chunk
vkrt::Buffer<float> gpu_in  = dev.alloc<float>(std::size_t{chunk} * in_3d.slice_elems());
vkrt::Buffer<float> gpu_out = dev.alloc<float>(std::size_t{chunk} * out_3d.slice_elems());

(void)vkstream::stream_in(in_3d, chunk, gpu_in,
                          [&](std::uint32_t /*beg*/, std::uint32_t num_slices) noexcept { /* accumulate */ });
(void)vkstream::stream_out(out_3d, chunk, gpu_out,
                           [&](std::uint32_t /*beg*/, std::uint32_t num_slices) noexcept { /* generate */ });
(void)vkstream::stream_inout(in_3d, out_3d, chunk, gpu_in, gpu_out,
                             [&](std::uint32_t /*beg*/, std::uint32_t num_slices) noexcept { /* in -> out */ });
```

### 4. 2D Matrix Tiles (`Tile2D`, `upload_tile`, `download_tile`)

When a 2D matrix is too wide or tall for VRAM, cut out one rectangle (`Tile2D`) at a time — `upload_tile` / `download_tile` pack and unpack non-contiguous rows for you:

```cpp
vkrt::HostView<float, 2> host_mat{mat.data(), rows, cols};
vkstream::Tile2D tile{.row_beg = 0, .rows = tile_r, .col_beg = 0, .cols = tile_c};
std::vector<float> scratch; // Reused internally when tile width < matrix width
(void)vkstream::upload_tile<float>(host_mat, tile, gpu_tile, scratch);
// ... run kernel on gpu_tile ...
(void)vkstream::download_tile<float>(gpu_tile, host_mat, tile, scratch);
```

### 5. Multi-GPU Work Sharing (`for_chunks`)

If the machine has multiple GPUs, open one `ComputeDevice` + scratch buffers per GPU, then pass that list to `for_chunks`. Each GPU worker automatically grabs the next unfinished chunk `[beg, beg + len)` until all `total_slices` are done:

```cpp
struct GpuSlot {
    vkrt::ComputeDevice dev;
    vkrt::Buffer<float> in, out; // Per-GPU buffers sized for `chunk` slices
};
std::vector<GpuSlot> gpus;
for (std::uint32_t i = 0; i < vkrt::ComputeDevice::device_count(); ++i) {
    if (auto dev = vkrt::ComputeDevice::create(i)) {
        gpus.push_back({std::move(dev), /* alloc in/out for `chunk` slices */});
    }
}

(void)vkstream::for_chunks(gpus, total_slices, chunk,
                           [&](GpuSlot& gpu, std::uint32_t beg, std::uint32_t len) noexcept {
    (void)gpu.in.upload(in_3d.slice(beg, len).as_span());
    const vkrt::Grid grid = kMyKernel.workgroups(len * in_3d.slice_elems());
    kMyKernel.launch(gpu.dev, grid, {.src = gpu.in}, {.dst = gpu.out});
    return gpu.out.download(out_3d.slice(beg, len).as_span());
});
```
