// =============================================================================
// Purpose:
//   Minimal GPU compute shader in Slang:
//       dst[i] = alpha * a[i] + beta * b[i]
//
// Why this setup:
//   At build time, CMake compiles this file to SPIR-V and runs `spv_header_gen`
//   to generate "demo_axpby.hpp" with matching C++ structs (`DemoAxpbyIn`,
//   `DemoAxpbyOut`) and `kDemoAxpby`. This removes manual Vulkan bindings.
// =============================================================================

// 256 threads per workgroup is a good default to keep GPU cores busy.
static const uint kThreadsPerGroup = 256u;

// GPU pointer + N-D shape, so the shader knows where the buffer ends.
public struct DeviceView<T, let Rank : int = 1> {
    public T*   data;
    public uint shape[Rank];
};

// Read-only inputs sent from C++ via push constants (fast, no descriptor sets).
// Struct rules (checked at build time by `spv_header_gen` and C++ `PushArg`):
//   1. Fields must be >= 32 bits (`float`, `uint`, `int`, `T*`, `float2`, `DeviceView<T, Rank>`).
//      Do not use `bool` or 16-bit types (use `uint` flags instead).
//   2. Combined size of all `uniform` structs must be <= 256 bytes (`vkrt::kMaxPushBytes`, checked against GPU limit at runtime).
//   3. `In` = read-only vs. `Out` = writable is a convention checked on CPU by `stager`.
public struct DemoAxpbyIn {
    public float* a;
    public float* b;
    public float2 alpha_beta; // .x = alpha, .y = beta
};

// Writable output buffer where the shader stores results.
public struct DemoAxpbyOut {
    public DeviceView<float> dst;
};

// Compute entry point (256 threads run this in parallel per workgroup).
// Entry-point contract (checked at build time):
//   - Pass 0..N `uniform` structs (<= 256 B total); loose scalar uniforms fail the build.
//   - `spv_header_gen` emits `<Struct>_t` aliases and `<Name>Args` for named-parameter launches.
//   - Register this function in CMake with `add_kernel(<lib> demo_axpby)`.
[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID,     // Workgroup index (x, y, z)
                uint local_id  : SV_GroupIndex,  // Thread index in group (0..255)
                uniform DemoAxpbyIn input,
                uniform DemoAxpbyOut output) {
    // Map this thread to one array index. Using group_id.y handles > 16M elements
    // because Vulkan limits group_id.x to 65535.
    let i = (group_id.y * 65535u + group_id.x) * kThreadsPerGroup + local_id;

    // Exit extra threads so we never read or write past the end of the buffer.
    if (i >= output.dst.shape[0]) return;

    // Run the math in parallel for element `i`.
    output.dst.data[i] = input.alpha_beta.x * input.a[i]
                       + input.alpha_beta.y * input.b[i];
}
