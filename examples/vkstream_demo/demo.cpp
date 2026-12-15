// =============================================================================
// vkstream_demo: Simple examples for GPU streaming, VRAM caching, and tiling
//
// Purpose:
//   Shows how to work with data larger than GPU memory (VRAM) without writing
//   manual staging buffers, cache eviction, or chunk loops.
//
// 4 short examples:
//   1. DmaPipe:     Upload 32 MiB in chunks so CPU copies and PCIe overlap.
//   2. StreamCache: Keep 8 blocks in RAM using only 4 VRAM slots (LRU cache).
//   3. Tiling:      Slice a 3D tensor into chunks that fit a small VRAM budget.
//   4. 2D Tiles:    Upload/download a strided 2D sub-rectangle and split chunks.
// =============================================================================

#include <vkstream/vkstream.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    // Open the best Vulkan 1.3 GPU on this machine.
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vkstream_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // =========================================================================
    // Example 1: DmaPipe (fast pipelined upload from RAM to VRAM)
    // =========================================================================
    // Single large copies stall PCIe. DmaPipe splits them into 16 MiB chunks and
    // uses two staging buffers so the CPU prepares chunk N+1 while chunk N copies.
    {
        constexpr std::size_t kBlobBytes = 32ULL << 20; // 32 MiB

        std::vector<std::byte> host_data(kBlobBytes, std::byte{42});
        vkrt::RawBuffer gpu_dst = dev.alloc_raw(kBlobBytes);
        vkstream::DmaPipe pipe{dev};

        // Start async upload on the transfer queue and get a Ticket.
        const vkrt::Ticket uploaded = pipe.stream_async(host_data, gpu_dst);
        if (!uploaded) {
            std::fprintf(stderr, "Example 1 (DmaPipe) failed.\n");
            return 1;
        }

        // Order GPU compute to wait for the upload without blocking the CPU.
        dev.wait_device(uploaded);

        // Verify the data arrived intact on the GPU.
        std::vector<std::byte> check(kBlobBytes);
        if (!gpu_dst.download(check) || check.front() != std::byte{42} || check.back() != std::byte{42}) {
            std::fprintf(stderr, "Example 1: data verification failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 1. DmaPipe (32 MiB RAM -> GPU): OK\n");
    }

    // =========================================================================
    // Example 2: StreamCache (LRU cache when data does not fit in VRAM)
    // =========================================================================
    // 8 blocks (16 MiB) live in RAM, while we only reserve 4 slots (8 MiB) in VRAM.
    // Hot blocks stay in VRAM (hit); cold blocks evict the oldest slot (miss).
    {
        constexpr std::uint32_t kNumBlocks = 8u;
        constexpr std::size_t kBlockBytes  = 2ULL << 20; // 2 MiB per block

        std::vector<std::vector<std::byte>> ram_blocks(kNumBlocks);
        std::vector<std::span<const std::byte>> block_views(kNumBlocks);
        for (std::uint32_t id = 0; id < kNumBlocks; ++id) {
            ram_blocks[id].assign(kBlockBytes, static_cast<std::byte>(id));
            block_views[id] = ram_blocks[id];
        }

        // Register all RAM blocks and allocate 4 fixed VRAM cache slots.
        vkstream::StreamCache cache;
        cache.init(dev, block_views, {.policy = vkstream::EvictionPolicy::Lru});
        (void)cache.add_slab_slots(4u, kBlockBytes, vkstream::SlotClass::General);

        // Blocks 0..3 are reused often (hits); 4 and 5 force evictions (misses).
        const std::vector<vkstream::UnitId> access_order = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1};

        cache.begin_step();
        for (vkstream::UnitId id : access_order) {
            // RAII guard: loads block `id` on a miss and pins its VRAM slot until `}`
            // so nothing can evict it while your shader uses `slot.ptr<T>()` / `slot.addr()`.
            vkstream::SlotGuard slot{cache, id};
            if (!slot.ptr<std::byte>()) {
                std::fprintf(stderr, "Example 2: failed to load block %u.\n", id);
                return 1;
            }
        }

        const vkstream::CacheStats st = cache.stats();
        std::printf("[vkstream_demo] 2. StreamCache (8 blocks, 4 VRAM slots): hits=%llu, misses=%llu -> OK\n",
                    static_cast<unsigned long long>(st.hits),
                    static_cast<unsigned long long>(st.misses));
    }

    // =========================================================================
    // Example 3: Tiling (stream a 3D tensor through a small VRAM budget)
    // =========================================================================
    // When a tensor is larger than free VRAM, `vkstream::stream_inout` splits the
    // outer axis into chunks and runs upload -> GPU work -> download for each chunk.
    {
        constexpr std::uint32_t kSlices = 16u;
        constexpr std::uint32_t kRows   = 64u;
        constexpr std::uint32_t kCols   = 256u;
        constexpr std::size_t kTotal    = std::size_t{kSlices} * kRows * kCols;

        std::vector<float> host_in(kTotal);
        std::vector<float> host_out(kTotal, 0.0f);
        for (std::size_t i = 0; i < kTotal; ++i) host_in[i] = static_cast<float>(i % 1000u);

        // Wrap the flat vectors with a 3D shape (16 x 64 x 256) with zero copy.
        vkrt::HostView<const float, 3u> in_3d{host_in.data(), kSlices, kRows, kCols};
        vkrt::HostView<float, 3u>       out_3d{host_out.data(), kSlices, kRows, kCols};

        // Pick how many outer slices per chunk fit our 256 KiB budget (here: 4 slices).
        constexpr std::size_t kTinyVramBudget = 256ULL << 10;
        const std::uint32_t chunk = vkstream::chunk_size(in_3d, kTinyVramBudget);

        // Allocate small GPU buffers for one chunk and reuse them for all 16 slices.
        vkrt::Buffer<float> gpu_in  = dev.alloc<float>(std::size_t{chunk} * in_3d.slice_elems());
        vkrt::Buffer<float> gpu_out = dev.alloc<float>(std::size_t{chunk} * out_3d.slice_elems());

        const bool ok = vkstream::stream_inout(
            in_3d, out_3d, chunk, gpu_in, gpu_out,
            [&](std::uint32_t /*start_slice*/, std::uint32_t num_slices) noexcept {
                // Runs once per chunk on GPU (we copy in -> out instead of a custom shader).
                const std::size_t elems = std::size_t{num_slices} * in_3d.slice_elems();
                vkrt::Batch batch = dev.batch(); // RAII: submits & waits at `}`
                dev.copy(gpu_in.slice(0u, elems), gpu_out.slice(0u, elems));
            });

        if (!ok || std::memcmp(host_in.data(), host_out.data(), in_3d.bytes()) != 0) {
            std::fprintf(stderr, "Example 3 (Tiling) failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 3. Tiling (16 slices in %u-slice chunks): OK\n", chunk);
    }

    // =========================================================================
    // Example 4: 2D Matrix Tiles & Multi-Slot Chunking
    // =========================================================================
    // `upload_tile` / `download_tile` pack/unpack strided 2D rectangles without
    // manual row copies, and `for_chunks(slots, ...)` distributes chunks across workers.
    {
        constexpr std::uint32_t kRows = 8u;
        constexpr std::uint32_t kCols = 16u;
        std::vector<float> src(std::size_t{kRows} * kCols);
        std::vector<float> dst(std::size_t{kRows} * kCols, -1.0f);
        for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);

        const vkrt::HostView<const float, 2u> src_view{src.data(), kRows, kCols};
        const vkrt::HostView<float, 2u>       dst_view{dst.data(), kRows, kCols};
        const vkstream::Tile2D tile{.row_beg = 2u, .rows = 4u, .col_beg = 3u, .cols = 7u};

        vkrt::Buffer<float> gpu_tile = dev.alloc<float>(std::size_t{tile.rows} * tile.cols);
        std::vector<float> scratch;
        if (!vkstream::upload_tile(gpu_tile, src_view, tile, scratch) ||
            !vkstream::download_tile(gpu_tile, dst_view, tile, scratch)) {
            std::fprintf(stderr, "Example 4 (2D Tiles) transfer failed.\n");
            return 1;
        }
        for (std::uint32_t r = 0u; r < tile.rows; ++r) {
            for (std::uint32_t c = 0u; c < tile.cols; ++c) {
                const std::size_t idx = std::size_t{tile.row_beg + r} * kCols + (tile.col_beg + c);
                if (dst[idx] != src[idx]) {
                    std::fprintf(stderr, "Example 4 (2D Tiles) mismatch at (%u, %u).\n", r, c);
                    return 1;
                }
            }
        }

        std::array<std::uint32_t, 2> slot_counts{0u, 0u};
        const bool chunks_ok = vkstream::for_chunks(
            slot_counts, kRows, 2u,
            [&](std::uint32_t& count, std::uint32_t /*beg*/, std::uint32_t len) noexcept {
                count += len;
                return true;
            });
        if (!chunks_ok || (slot_counts[0] + slot_counts[1]) != kRows) {
            std::fprintf(stderr, "Example 4 (for_chunks) failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 4. 2D Tiles (%ux%u submatrix + for_chunks): OK\n",
                    tile.rows, tile.cols);
    }

    std::printf("[vkstream_demo] OK\n");
    return 0;
}
