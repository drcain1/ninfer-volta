#include "targets/v100/residual/engram/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::v100::residual::engram {
namespace {

__device__ __forceinline__ float scale_of(unsigned exponent) {
    // Match ue8m0_to_float: 0 -> 2^-127, 255 -> +Inf.
    return __uint_as_float(exponent == 0U ? 0x00400000U : (exponent << 23));
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_qnan(float v) {
    std::uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffU) > 0x7f800000U) { return 0x7fc0U; }
    const std::uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ std::uint32_t decode_pair(unsigned bits, float scale) {
    const float x0 = decode_e4m3_f32(static_cast<std::uint8_t>(bits & 0xffU));
    const float x1 = decode_e4m3_f32(static_cast<std::uint8_t>((bits >> 8) & 0xffU));
    return common::pack_bf16x2(x0 * scale, x1 * scale);
}

// Fast path: row_dim == 256 (row_bytes == 264, 8B-aligned) and 16B-aligned BF16 output.
// One warp per row; four adjacent lanes share one UE8M0 group scale.
__global__ __launch_bounds__(256) void engram_dequant_fast_kernel(
    const std::uint8_t* __restrict__ packed, uint4* __restrict__ out, int rows) {
    const int index = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
    const int row = index >> 5;
    if (row >= rows) { return; }
    const int lane    = index & 31;
    const auto* src   = packed + static_cast<std::size_t>(row) * kEngramMxfp8RowBytes;
    const uint2 codes = common::load_vec<uint2>(src + lane * 8);
    const float scale = scale_of(src[kEngramRowDim + (lane >> 2)]);
    out[index]        = make_uint4(decode_pair(codes.x, scale), decode_pair(codes.x >> 16, scale),
                                   decode_pair(codes.y, scale), decode_pair(codes.y >> 16, scale));
}

// General path: arbitrary row_dim % 32 == 0 and arbitrary pointer alignment.
__global__ __launch_bounds__(128) void engram_dequant_rows_kernel(
    const std::uint8_t* __restrict__ packed, std::uint16_t* __restrict__ out, int dim, int stride) {
    const auto* src = packed + static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(stride);
    out += static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(dim);
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
        const float scale = scale_of(src[dim + (d / kEngramMxfp8GroupSize)]);
        const float y     = decode_e4m3_f32(src[d]) * scale;
        out[d]            = f32_to_bf16_qnan(y);
    }
}

} // namespace

void launch_dequant(const Tensor& packed, Tensor& out, common::ValidatedEngramDequant shape,
                    cudaStream_t stream) {
    if (shape.tokens == 0) { return; }
    const int rows = shape.tokens * shape.num_hash_cols;
    const auto* src = static_cast<const std::uint8_t*>(packed.data);
    if (shape.row_dim == kEngramRowDim &&
        (reinterpret_cast<std::uintptr_t>(src) & 7U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(out.data) & 15U) == 0U) {
        constexpr int kWarps = 8;
        engram_dequant_fast_kernel<<<(rows + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
            src, static_cast<uint4*>(out.data), rows);
    } else {
        engram_dequant_rows_kernel<<<rows, 128, 0, stream>>>(
            src, static_cast<std::uint16_t*>(out.data), shape.row_dim, shape.row_bytes);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100::residual::engram
