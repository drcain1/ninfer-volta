#pragma once

#include "common/linear_attention/operands.h"
#include "targets/v100/linear_attention/kda/launch.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn::kda_chunk {

inline constexpr int kChunkSize = kV100KdaChunkSize;       // 16
inline constexpr int kHeadDim   = common::kLinearHeadDim;  // 128

// Per-row power-of-2 scaled FP16 packet for Volta HMMA.884 KDA chunk-16 execution.
// Exact 256B multiple (15,104 B = 59 * 256 B).
struct alignas(256) KdaChunk16 {
    half kd_h[kChunkSize * kHeadDim];   // [16, 128] swizzled via swiz_d128
    half qd_h[kChunkSize * kHeadDim];   // [16, 128] swizzled via swiz_d128
    half kr_t_h[kHeadDim * kChunkSize]; // [128, 16] pre-transposed, swizzled via swiz_k16
    float gamma[kHeadDim];              // exp2(G_last[d])
    float solve[kChunkSize * kChunkSize]; // (I + L)^{-1} diag(beta), row-major [16, 16]
    float mqk[kChunkSize * kChunkSize];   // lower-tri Q_d K_i^T, row-major [16, 16]
    float kd_row_inv[kChunkSize];         // unscale per row of kd_h
    float qd_row_inv[kChunkSize];         // unscale per row of qd_h
    float kr_col_inv[kChunkSize];         // unscale per col t of kr_t_h
    std::uint32_t ok_flags;               // bit0=kd_ok, bit1=qd_ok, bit2=kr_ok
    std::uint32_t pad_[15];
};
static_assert(sizeof(KdaChunk16) == kV100KdaChunk16Bytes);

#if defined(__CUDACC__)

__device__ __forceinline__ int swiz_d128(int row, int col) noexcept {
    return col ^ ((row & 7) << 3);
}

// Bank-conflict-free swizzle for [128, 16] half matrix read in uint4 (8-half) chunks
// across 8 consecutive rows (h=0 reads rows 0..3, h=1 reads rows 4..7).
__device__ __forceinline__ int swiz_k16(int row, int col8) noexcept {
    return col8 ^ (((row >> 2) & 1) << 3);
}

// Bank-conflict-free swizzle for [R, 32] half matrix stored as uint2[R][8] (4 halfs/col4).
__device__ __forceinline__ int swiz_v32(int row, int col4) noexcept {
    return col4 ^ ((row >> 1) & 1);
}

__device__ __forceinline__ void hmma_rr(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
          "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void pow2_norm(float max_abs, float& scale, float& inv_scale,
                                          bool& ok) {
    if (!isfinite(max_abs)) {
        scale     = 1.0F;
        inv_scale = 1.0F;
        ok        = false;
        return;
    }
    if (max_abs == 0.0F) {
        scale     = 1.0F;
        inv_scale = 1.0F;
        ok        = true;
        return;
    }
    const int exp = static_cast<int>((__float_as_uint(max_abs) >> 23) & 0xffU) - 127;
    if (exp < -120 || exp > 120) {
        scale     = 1.0F;
        inv_scale = 1.0F;
        ok        = false;
        return;
    }
    const int shift = max(-120, min(120, 8 - exp));
    scale           = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
    inv_scale       = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    ok              = true;
}

#endif

void launch_kda_chunk_prepare_internal(const KdaKernelArgs& args, KdaChunk16* kda_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries, int dev,
                                       cudaStream_t stream);

} // namespace ninfer::ops::v100::linear_attn::kda_chunk
