# `vkstream`: VRAM Streaming, Caching, and Tiling

See [README](../README.md) for quick examples, [vkrt](vkrt.md) for the underlying GPU runtime, and [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp) for the full runnable walkthrough.

## Scope

`vkstream` is built for datasets and model weights that are larger than GPU VRAM: it streams chunks over PCIe, caches hot blocks in fixed VRAM slots, and splits large tensors into small chunks or 2D tiles.
It is **not** a shader library or file/network loader; it expects byte spans or arrays already in host RAM (or `mmap`) and calls your own `vkrt` kernels on each piece.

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
| `ChunkSlice`, `chunk_size`, `for_chunks`, `parallel_chunks`, `stream_in`, `stream_out`, `stream_inout` | [tiled.hpp](../include/vkstream/tiled.hpp) | Picks how many outer slices fit your VRAM budget (`chunk_size`), loops chunks serially (`for_chunks`) or in parallel across slots (`parallel_chunks`), or streams `in` / `out` / `inout` passing typed `ChunkSlice` views. |
| `Tile2D`, `upload_tile`, `download_tile` | [tiled.hpp](../include/vkstream/tiled.hpp) | Coordinates (`tile.elems()`) and helpers to move rectangular 2D sub-blocks when a matrix is too wide or tall to fit in VRAM. |

## Usage Snippets

Short snippets covering every item in the legend above (for complete programs, see [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp)).

### 1. Fast Bulk Upload (`DmaPipe`)

A single giant copy leaves the GPU waiting. `DmaPipe` splits big uploads (tens of MiB+) into chunks so the CPU prepares chunk `N+1` while chunk `N` travels over PCIe, and returns a `vkrt::Ticket` when started:

```cpp
vkstream::DmaPipe pipe{dev};
if (const vkrt::Ticket uploaded = pipe.stream_async(host_blob, vram_dst)) {
    dev.wait_device(uploaded); // Next compute launch waits on GPU; CPU keeps going
}
```

### 2. Cache Tuning & Extras (`HostStagingPool`, `StreamCacheConfig`, `EvictionPolicy`, `SlotClass`, `ScopedExpansion`, `CacheStats`)

Building on the basic `StreamCache` + `SlotGuard` loop in [README](../README.md): use `HostStagingPool` to skip CPU copies on misses, `prewarm` / `prefetch` to hide transfer latency, `ScopedExpansion` to borrow extra VRAM temporarily, and `CacheStats` to tune slot counts:

```cpp
vkstream::HostStagingPool pinned;
(void)pinned.stage(dev, units, hot_order, host_budget); // Pin hot RAM once for zero-copy DMA
vkstream::StreamCache cache{dev, units, {.policy = vkstream::EvictionPolicy::Lfu}, &pinned};
(void)cache.prewarm(hot_order);

{
    vkstream::ScopedExpansion extra{cache, free_vram_budget, max_unit_bytes}; // Extra slots, freed at }
    cache.begin_step();
    cache.prefetch(upcoming_ids, vkstream::SlotClass::General);
}
vkstream::CacheStats st = cache.stats(); // Check st.hits, st.misses, st.bytes_streamed
```

### 3. Tensor Chunking (`ChunkSlice`, `chunk_size`, `stream_in`, `stream_out`, `stream_inout`)

When a tensor is bigger than VRAM, `stream_in` / `stream_out` / `stream_inout` split the outer axis to fit `vram_budget` and pass typed `ChunkSlice<T, Rank>` views (`.size()`, `.outer()`, `.beg`, implicit `BufferSlice` / `DevicePtr` / `DeviceView`) to your callback:

```cpp
vkrt::HostView in_3d{host_in, total_slices, rows, cols};
vkrt::HostView out_3d{host_out, total_slices, rows, cols};

(void)vkstream::stream_in(dev, in_3d, vram_budget, [&](auto in) noexcept { /* accumulate */ });
(void)vkstream::stream_out(dev, out_3d, vram_budget, [&](auto out) noexcept { /* generate */ });
(void)vkstream::stream_inout(dev, in_3d, out_3d, vram_budget, [&](auto in, auto out) noexcept { /* in -> out */ });
```

### 4. 2D Matrix Tiles (`Tile2D`, `upload_tile`, `download_tile`)

When a 2D matrix is too wide or tall for VRAM, cut out one rectangle (`Tile2D`) at a time. `upload_tile` and `download_tile` pack and unpack non-contiguous rows for you (optionally pass a reusable `scratch` vector in hot loops):

```cpp
vkrt::HostView host_mat{mat, rows, cols};
vkstream::Tile2D tile{.row_beg = 0, .rows = tile_r, .col_beg = 0, .cols = tile_c};
vkrt::Buffer<float> gpu_tile = dev.alloc<float>(tile);
(void)vkstream::upload_tile(host_mat, tile, gpu_tile);
// ... run kernel on gpu_tile ...
(void)vkstream::download_tile(gpu_tile, host_mat, tile);
```

### 5. Multi-GPU Work Sharing (`stream_inout` / `parallel_chunks`)

If the machine has multiple GPUs, open one `ComputeDevice` per GPU and pass the list directly to `stream_inout` (or `stream_in` / `stream_out`). Each GPU worker automatically allocates its own chunk buffers within `vram_budget`, grabs the next `[beg, beg + len)` slice, and transfers in/out around your callback (use `parallel_chunks` directly if you need custom per-slot state):

```cpp
std::vector<vkrt::ComputeDevice> gpus;
for (std::uint32_t i = 0; i < vkrt::ComputeDevice::device_count(); ++i) {
    if (auto dev = vkrt::ComputeDevice::create(i)) gpus.push_back(std::move(dev));
}

(void)vkstream::stream_inout(gpus, in_3d, out_3d, vram_budget,
                             [&](vkrt::ComputeDevice& dev, auto in, auto out) noexcept {
    kMyKernel.launch(dev, kMyKernel.workgroups(in.size()), {.src = in}, {.dst = out});
});
```
