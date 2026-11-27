#pragma once

namespace ninfer::ops::detail {

// Native Volta quadpairs: each warp computes eight tokens against 32 rows.
// The fragment coordinates follow PTX mma.m8n8k4.row.col. Four warps split K;
// their FP32 partials are reduced before any output rounding or fused epilogue.
__device__ __forceinline__ void volta_qpn_mma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                              unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

} // namespace ninfer::ops::detail
