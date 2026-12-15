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

#include <array>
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
        constexpr std::size_t kElems = 8ULL << 20; // 32 MiB of float

        std::vector<float> host_data(kElems, 42.0f);
        vkrt::Buffer<float> gpu_dst = dev.alloc<float>(kElems);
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
        std::vector<float> check(kElems);
        if (!gpu_dst.download(check) || check.front() != 42.0f || check.back() != 42.0f) {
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

        // Register all RAM blocks and allocate 4 fixed VRAM cache slots in one step.
        vkstream::StreamCache cache{dev, block_views, {
            .policy = vkstream::EvictionPolicy::Lru,
            .slots = 4u,
            .slot_bytes = kBlockBytes,
        }};

        // Blocks 0..3 are reused often (hits); 4 and 5 force evictions (misses).
        const std::vector<vkstream::UnitId> access_order = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1};

        cache.begin_step();
        for (vkstream::UnitId id : access_order) {
            // RAII guard: loads block `id` on a miss and pins its VRAM slot until `}`
            // so nothing can evict it while your shader uses `slot.ptr<T>()` / `slot.addr()`.
            vkstream::SlotGuard slot{cache, id};
            if (!slot) {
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
    // outer axis into chunks that fit `vram_budget` and handles upload -> GPU -> download.
    {
        constexpr std::uint32_t kSlices = 16u;
        constexpr std::uint32_t kRows   = 64u;
        constexpr std::uint32_t kCols   = 256u;
        constexpr std::size_t kTotal    = std::size_t{kSlices} * kRows * kCols;

        std::vector<float> host_in(kTotal);
        std::vector<float> host_out(kTotal, 0.0f);
        for (std::size_t i = 0; i < kTotal; ++i) host_in[i] = static_cast<float>(i % 1000u);

        // Wrap the flat vectors with a 3D shape (16 x 64 x 256) with zero copy.
        const vkrt::HostView in_3d{host_in, kSlices, kRows, kCols};
        const vkrt::HostView out_3d{host_out, kSlices, kRows, kCols};

        constexpr std::size_t kTinyVramBudget = 256ULL << 10;
        std::uint32_t chunk_slices = 0u;
        const bool ok = vkstream::stream_inout(
            dev, in_3d, out_3d, kTinyVramBudget,
            [&](auto in, auto out) noexcept {
                if (chunk_slices == 0u) chunk_slices = in.outer();
                // Runs once per chunk on GPU (we copy in -> out instead of a custom shader).
                vkrt::Batch batch = dev.batch(); // RAII: submits & waits at `}`
                dev.copy(in, out);
            });

        if (!ok || std::memcmp(host_in.data(), host_out.data(), in_3d.bytes()) != 0) {
            std::fprintf(stderr, "Example 3 (Tiling) failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 3. Tiling (16 slices in %u-slice chunks): OK\n", chunk_slices);
    }

    // =========================================================================
    // Example 4: 2D Matrix Tiles & Parallel Multi-Slot Chunking
    // =========================================================================
    // `upload_tile` / `download_tile` pack/unpack strided 2D rectangles without
    // manual row copies, and `parallel_chunks` distributes chunks across workers.
    {
        constexpr std::uint32_t kRows = 8u;
        constexpr std::uint32_t kCols = 16u;
        std::vector<float> src(std::size_t{kRows} * kCols);
        std::vector<float> dst(std::size_t{kRows} * kCols, -1.0f);
        for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);

        const vkrt::HostView src_view{src, kRows, kCols};
        const vkrt::HostView dst_view{dst, kRows, kCols};
        const vkstream::Tile2D tile{.row_beg = 2u, .rows = 4u, .col_beg = 3u, .cols = 7u};

        vkrt::Buffer<float> gpu_tile = dev.alloc<float>(tile);
        if (!vkstream::upload_tile(src_view, tile, gpu_tile) ||
            !vkstream::download_tile(gpu_tile, dst_view, tile)) {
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
        const bool chunks_ok = vkstream::parallel_chunks(
            slot_counts, kRows, 2u,
            [&](std::uint32_t& count, std::uint32_t /*beg*/, std::uint32_t len) noexcept {
                count += len;
                return true;
            });
        if (!chunks_ok || (slot_counts[0] + slot_counts[1]) != kRows) {
            std::fprintf(stderr, "Example 4 (parallel_chunks) failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 4. 2D Tiles (%ux%u submatrix + parallel_chunks): OK\n",
                    tile.rows, tile.cols);
    }

    std::printf("[vkstream_demo] OK\n");
    return 0;
}
