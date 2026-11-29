#include "ops/loop_message/rtx5090/kernel.cuh"
#include "core/pdl.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/numeric/convert.cuh"

#include <cuda_fp16.h>

#include <stdexcept>

namespace ninfer::ops::detail::loop_message {
namespace {

constexpr int kNormalizeThreads = 256;
constexpr unsigned kFp16OverflowBf16 = 0x4780u; // 65536.0 in BF16 (overflows FP16)
constexpr unsigned kFp16NormalMinBf16 = 0x3880u; // 2^-14 in BF16 (exact FP16 normal min)

__device__ __forceinline__ unsigned bf16_abs_bits(Bf16 v) {
    return unsigned(__bfloat16_as_ushort(v)) & 0x7fffu;
}

__device__ __forceinline__ half bf16_to_half_exact(Bf16 v) {
    return __float2half_rn(__bfloat162float(v));
}

__device__ __forceinline__ half2 bf16x2_bits_to_half2(unsigned bits) {
    const float2 f = common::bf16x2_bits_to_float2(bits);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ unsigned warp_max_u_width4(unsigned v) {
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 2));
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 1));
    return v;
}

__device__ __forceinline__ unsigned warp_max_u_width16(unsigned v) {
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 8));
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 4));
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 2));
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 1));
    return v;
}

__device__ __forceinline__ unsigned warp_max_u_width32(unsigned v) {
    v = max(v, __shfl_xor_sync(common::kFullWarpMask, v, 16));
    return warp_max_u_width16(v);
}

__device__ __forceinline__ float dot_down_split_fp32(const float* src, float inv, const Bf16* w_row,
                                                     int len) {
    float sum           = 0.0f;
    const auto* src4    = reinterpret_cast<const float4*>(src);
    const auto* w2      = reinterpret_cast<const __nv_bfloat162*>(w_row);
    const int packs     = len / 4;
    for (int i = 0; i < packs; ++i) {
        const float4 x  = src4[i];
        const float2 x0 = __bfloat1622float2(__floats2bfloat162_rn(x.x * inv, x.y * inv));
        const float2 x1 = __bfloat1622float2(__floats2bfloat162_rn(x.z * inv, x.w * inv));
        const float2 w0 = __bfloat1622float2(w2[2 * i]);
        const float2 w1 = __bfloat1622float2(w2[2 * i + 1]);
        sum             = fmaf(x0.x, w0.x, sum);
        sum             = fmaf(x0.y, w0.y, sum);
        sum             = fmaf(x1.x, w1.x, sum);
        sum             = fmaf(x1.y, w1.y, sum);
    }
    return sum;
}

__device__ __forceinline__ float dot_up_row_fp32(const Bf16* h_row, const Bf16* w_row) {
    float sum       = 0.0f;
    const auto* h4  = reinterpret_cast<const uint4*>(h_row);
    const auto* w4  = reinterpret_cast<const uint4*>(w_row);
#pragma unroll
    for (int i = 0; i < kRank / 8; ++i) {
        const uint4 hv = h4[i];
        const uint4 wv = w4[i];
        const unsigned a[4]{hv.x, hv.y, hv.z, hv.w};
        const unsigned b[4]{wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = common::bf16x2_bits_to_float2(a[j]);
            const float2 bf = common::bf16x2_bits_to_float2(b[j]);
            sum             = fmaf(af.x, bf.x, sum);
            sum             = fmaf(af.y, bf.y, sum);
        }
    }
    return sum;
}

// Compute pair inverse RMS (dest, message) once per row in the chunk.
__global__ __launch_bounds__(256, 4) void v100_inv_rms_kernel(Chunk a) {
    constexpr int kWarps = 256 / 32;
    __shared__ RmsStats stats[2][kWarps];
    __shared__ float retry[2][kWarps];

    const int row = int(blockIdx.x);
    const Token token(a, row);
    const float2 inv = input_scales<256>(token, kHidden, a.args.pair_eps, stats, retry);
    if (threadIdx.x == 0) a.inv[row] = inv;
}

// Decode (tokens <= 32): Down projection [2*kHidden -> kRank] with Volta HMMA.884.
// Grid: (2 rank blocks of 32, ceil(tokens/8) token tiles, streams * 36 splits of 128 K).
// No K-loop; weights loaded with __ldcs before SMEM sync to overlap HBM fetch with X staging.
__global__ __launch_bounds__(128, 4) void v100_down_hmma_decode_kernel(Chunk a) {
    constexpr int kSplitK  = 128;
    constexpr int kXStride = kSplitK + 8; // 136 halves = 272 bytes (16B aligned)

    __shared__ __align__(16) half x_s[8 * kXStride];
    __shared__ float partial[4][8 * 32];
    __shared__ unsigned row_w_max[32];

    const int tid         = int(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane >> 4) << 2);

    const int rank0       = int(blockIdx.x) * 32;
    const int token0      = int(blockIdx.y) * 8;
    const int tokens_tile = min(8, a.tokens - token0);
    const int s_local     = int(blockIdx.z) / kV100DecodeSplits;
    const int split       = int(blockIdx.z) % kV100DecodeSplits;
    const bool is_msg     = split >= 18;
    const int k_src0      = (is_msg ? (split - 18) : split) * kSplitK;
    const int w_k0        = (is_msg ? kHidden : 0) + k_src0;
    const std::int64_t gs = std::int64_t(a.first_stream + s_local);

    const int local_row = qp * 8 + r;
    const Bf16* w_base =
        a.args.down + (gs * kRank + rank0 + local_row) * (2 * kHidden) + w_k0 + warp * 32;

    // Issue HBM weight reads first to overlap latency with X staging.
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(w_base));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(w_base + 8));
    const uint4 w2 = __ldcs(reinterpret_cast<const uint4*>(w_base + 16));
    const uint4 w3 = __ldcs(reinterpret_cast<const uint4*>(w_base + 24));

    if (tid < 32) row_w_max[tid] = 0u;

    // Cooperatively stage 8 x 128 normalized & BF16-rounded X into FP16 SMEM.
    // 16 consecutive lanes per token (tid >> 4 = tok, (tid & 15) * 8 = kk).
    const int st_tok = tid >> 4;
    const int st_kk  = (tid & 15) * 8;
    unsigned bad_flag = 0u;
    unsigned tok_max  = 0u;
    __align__(16) half2 xh[4];
    if (st_tok < tokens_tile) {
        const int row = s_local * a.tokens + token0 + st_tok;
        const Token token(a, row);
        const float inv   = is_msg ? a.inv[row].y : a.inv[row].x;
        const float* src  = (is_msg ? token.message : token.dest) + k_src0 + st_kk;
        const float4 v0   = __ldg(reinterpret_cast<const float4*>(src));
        const float4 v1   = __ldg(reinterpret_cast<const float4*>(src + 4));
        const __nv_bfloat162 b[4]{__floats2bfloat162_rn(v0.x * inv, v0.y * inv),
                                  __floats2bfloat162_rn(v0.z * inv, v0.w * inv),
                                  __floats2bfloat162_rn(v1.x * inv, v1.y * inv),
                                  __floats2bfloat162_rn(v1.z * inv, v1.w * inv)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned bits = *reinterpret_cast<const unsigned*>(&b[j]);
            const unsigned lo   = bits & 0x7fffu;
            const unsigned hi   = (bits >> 16) & 0x7fffu;
            const unsigned mx   = max(lo, hi);
            tok_max             = max(tok_max, mx);
            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
            xh[j] = bf16x2_bits_to_half2(bits);
        }
    } else {
        const half2 z = __float2half2_rn(0.0f);
        xh[0] = z;
        xh[1] = z;
        xh[2] = z;
        xh[3] = z;
    }
    *reinterpret_cast<uint4*>(x_s + st_tok * kXStride + st_kk) =
        *reinterpret_cast<const uint4*>(xh);
    tok_max = warp_max_u_width16(tok_max);
    if (st_tok < tokens_tile && tok_max != 0u && tok_max < kFp16NormalMinBf16) bad_flag = 1u;

    __syncthreads();

    float c[8]{};
    unsigned w_max = 0u;
    const auto run_k16 = [&](uint4 wa, uint4 wb, int x_off) {
        const unsigned ww[8]{wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        half2 b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned lo = ww[j] & 0x7fffu;
            const unsigned hi = (ww[j] >> 16) & 0x7fffu;
            const unsigned mx = max(lo, hi);
            w_max             = max(w_max, mx);
            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
            b[j] = bf16x2_bits_to_half2(ww[j]);
        }
        const auto* bv   = reinterpret_cast<const unsigned*>(b);
        const half* xsrc = x_s + r * kXStride + x_off;
        const uint4 a0   = *reinterpret_cast<const uint4*>(xsrc);
        const uint4 a1   = *reinterpret_cast<const uint4*>(xsrc + 8);
        detail::volta_qpn_mma(c, a0.x, a0.y, bv[0], bv[1]);
        detail::volta_qpn_mma(c, a0.z, a0.w, bv[2], bv[3]);
        detail::volta_qpn_mma(c, a1.x, a1.y, bv[4], bv[5]);
        detail::volta_qpn_mma(c, a1.z, a1.w, bv[6], bv[7]);
    };

    run_k16(w0, w1, warp * 32);
    run_k16(w2, w3, warp * 32 + 16);

    if (w_max != 0u) atomicMax(&row_w_max[local_row], w_max);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
    }

    const bool any_bad = __syncthreads_or(bad_flag != 0u) != 0;

    for (int e = tid; e < tokens_tile * 32; e += 128) {
        const int local   = e & 31;
        const int tok     = e >> 5;
        const int row     = s_local * a.tokens + token0 + tok;
        const int rank    = rank0 + local;
        const unsigned wm = row_w_max[local];
        const bool use_fb = any_bad || (wm != 0u && wm < kFp16NormalMinBf16);
        float val;
        if (__builtin_expect(use_fb, false)) {
            const Token token(a, row);
            const float inv  = is_msg ? a.inv[row].y : a.inv[row].x;
            const float* src = (is_msg ? token.message : token.dest) + k_src0;
            const Bf16* wr   = a.args.down + (gs * kRank + rank) * (2 * kHidden) + w_k0;
            val              = dot_down_split_fp32(src, inv, wr, kSplitK);
        } else {
            val = partial[0][e] + partial[1][e] + partial[2][e] + partial[3][e];
        }
        a.projection[(std::int64_t(row) * kV100DecodeSplits + split) * kRank + rank] = val;
    }
}

// Deterministically reduce Splits down-projection partials into slot 0 of each row's region
// (already rounded to BF16 grid) once per row so up_blend CTAs never repeat the reduction.
template <int Splits>
__global__ __launch_bounds__(256, 4) void v100_reduce_latent_kernel(Chunk a) {
    const int rows = a.tokens * a.streams;
    const int tid  = int(threadIdx.x);
    const int row  = int(blockIdx.x) * 4 + (tid >> 6);
    const int rk   = tid & 63;
    if (row >= rows) return;
    float* base = a.projection + std::int64_t(row) * Splits * kRank + rk;
    float sum   = 0.0f;
#pragma unroll 6
    for (int sp = 0; sp < Splits; ++sp) sum += base[sp * kRank];
    base[0] = __bfloat162float(__float2bfloat16_rn(sum));
}

// Decode (tokens <= 32): Up projection [kRank -> 2*32 features] + Blend + Tile RMS.
// Grid: (72 feature tiles of 32, ceil(tokens/8) token tiles, streams).
// 4 warps = 2 halves (gain/forget) x 2 K-splits (0..31, 32..63); zero K-loop.
__global__ __launch_bounds__(128, 4) void v100_up_blend_decode_kernel(Chunk a) {
    constexpr int kHStride = kRank + 8; // 72 halves = 144 bytes (16B aligned)

    __shared__ __align__(16) half h_s[8 * kHStride];
    __shared__ __align__(16) Bf16 h_bf16[8][kRank];
    __shared__ float partial[2][2][8 * 32];
    __shared__ unsigned row_w_max[64];
    __shared__ unsigned h_half_max[8][2];

    const int tid         = int(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m      = warp & 1; // 0 = gain, 1 = forget
    const int warp_k      = warp >> 1; // 0 = K[0..31], 1 = K[32..63]

    const int tile        = int(blockIdx.x);
    const int feat0       = tile * kDecodeFeatures;
    const int token0      = int(blockIdx.y) * 8;
    const int tokens_tile = min(8, a.tokens - token0);
    const int s_local     = int(blockIdx.z);
    const std::int64_t gs = std::int64_t(a.first_stream + s_local);
    const Bf16* up_s      = a.args.up + gs * (2 * kHidden) * kRank;

    const int local_row = qp * 8 + r;
    const Bf16* w_base  = up_s + std::int64_t(feat0 + local_row + warp_m * kHidden) * kRank +
                         warp_k * 32;

    // Prefetch all 32 BF16 weights for this warp before reducing latent from scratch.
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(w_base));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(w_base + 8));
    const uint4 w2 = __ldcs(reinterpret_cast<const uint4*>(w_base + 16));
    const uint4 w3 = __ldcs(reinterpret_cast<const uint4*>(w_base + 24));

    if (tid < 64) row_w_max[tid] = 0u;

    // Load pre-reduced BF16-grid latent from slot 0 of each row's projection slice.
    unsigned bad_flag  = 0u;
    const int rk       = tid & 63;
    const int half_rk  = (tid >> 5) & 1;
    const int pair_tok = tid >> 6;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int tok = it * 2 + pair_tok;
        unsigned h_mx = 0u;
        if (tok < tokens_tile) {
            const int row = s_local * a.tokens + token0 + tok;
            const float v = __ldg(a.projection + std::int64_t(row) * kV100DecodeSplits * kRank + rk);
            const Bf16 hb = __float2bfloat16_rn(v);
            h_mx          = bf16_abs_bits(hb);
            if (h_mx >= kFp16OverflowBf16) bad_flag = 1u;
            h_bf16[tok][rk]          = hb;
            h_s[tok * kHStride + rk] = bf16_to_half_exact(hb);
        } else {
            h_s[tok * kHStride + rk] = __float2half_rn(0.0f);
        }
        h_mx = warp_max_u_width32(h_mx);
        if (lane == 0) h_half_max[tok][half_rk] = h_mx;
    }

    __syncthreads();

    float c[8]{};
    unsigned w_max = 0u;
    const auto run_k16 = [&](uint4 wa, uint4 wb, int h_off) {
        const unsigned ww[8]{wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        half2 b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned lo = ww[j] & 0x7fffu;
            const unsigned hi = (ww[j] >> 16) & 0x7fffu;
            const unsigned mx = max(lo, hi);
            w_max             = max(w_max, mx);
            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
            b[j] = bf16x2_bits_to_half2(ww[j]);
        }
        const auto* bv   = reinterpret_cast<const unsigned*>(b);
        const half* hsrc = h_s + r * kHStride + h_off;
        const uint4 a0   = *reinterpret_cast<const uint4*>(hsrc);
        const uint4 a1   = *reinterpret_cast<const uint4*>(hsrc + 8);
        detail::volta_qpn_mma(c, a0.x, a0.y, bv[0], bv[1]);
        detail::volta_qpn_mma(c, a0.z, a0.w, bv[2], bv[3]);
        detail::volta_qpn_mma(c, a1.x, a1.y, bv[4], bv[5]);
        detail::volta_qpn_mma(c, a1.z, a1.w, bv[6], bv[7]);
    };

    run_k16(w0, w1, warp_k * 32);
    run_k16(w2, w3, warp_k * 32 + 16);

    if (w_max != 0u) atomicMax(&row_w_max[warp_m * 32 + local_row], w_max);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        partial[warp_k][warp_m][tok_idx * 32 + qp * 8 + col_idx] = c[i];
    }

    const bool any_bad = __syncthreads_or(bad_flag != 0u) != 0;

    // Each warp blends all 32 features of one token and reduces tile RMS stats via warp shuffle.
    const unsigned wg_max = row_w_max[lane];
    const unsigned wf_max = row_w_max[32 + lane];
    const bool wg_tiny    = wg_max != 0u && wg_max < kFp16NormalMinBf16;
    const bool wf_tiny    = wf_max != 0u && wf_max < kFp16NormalMinBf16;
    const int feat        = feat0 + lane;

    for (int tok = warp; tok < tokens_tile; tok += 4) {
        const int row = s_local * a.tokens + token0 + tok;
        const Token token(a, row);
        const unsigned h_mx = max(h_half_max[tok][0], h_half_max[tok][1]);
        const bool h_tiny   = h_mx != 0u && h_mx < kFp16NormalMinBf16;
        const int idx       = tok * 32 + lane;
        const float gain    = __builtin_expect(any_bad || h_tiny || wg_tiny, false)
                                  ? dot_up_row_fp32(h_bf16[tok], up_s + std::int64_t(feat) * kRank)
                                  : (partial[0][0][idx] + partial[1][0][idx]);
        const float forget  = __builtin_expect(any_bad || h_tiny || wf_tiny, false)
                                  ? dot_up_row_fp32(h_bf16[tok],
                                                    up_s + std::int64_t(feat + kHidden) * kRank)
                                  : (partial[0][1][idx] + partial[1][1][idx]);
        const float v       = blend(token.dest[feat], token.message[feat], gain, forget);
        a.blended[std::int64_t(row) * kHidden + feat] = v;
        RmsStats stats{};
        stats.add(v);
        stats = warp_rms_stats(stats);
        if (lane == 0) a.sums[std::int64_t(row) * kDecodeTiles + tile] = stats.pack();
    }
}

// Prefill (tokens > 32): 2D SMEM-staged Volta HMMA.884 Down projection.
// BM=64 (all ranks), BN=32 tokens, BK=32, 18 splits of 256 K-elements (8 BK iterations).
// 128 threads (2x2 warps); register-prefetched W (__ldcs) and X (__ldg) overlapped with HMMA.
__global__ __launch_bounds__(128, 4) void v100_down_hmma_prefill_kernel(Chunk a) {
    constexpr int BM       = kRank; // 64
    constexpr int BN       = 32;
    constexpr int BK       = 32;
    constexpr int kSplitK  = 256; // 9 * 256 = 2304
    constexpr int kStride  = BK + 8; // 40 halves = 80 bytes (16B aligned)
    constexpr int kSmemB   = BN * BM * int(sizeof(float)); // 8192 bytes >= (64+32)*40*2 = 7680
    static_assert(kSmemB >= (BM + BN) * kStride * int(sizeof(half)));

    __shared__ __align__(16) unsigned char shared_raw[kSmemB];
    half* w_s = reinterpret_cast<half*>(shared_raw);
    half* x_s = w_s + BM * kStride;

    const int tid         = int(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m      = warp & 1; // 0: ranks 0..31, 1: ranks 32..63
    const int warp_n      = warp >> 1; // 0: tokens 0..15, 1: tokens 16..31

    const int token0      = int(blockIdx.x) * BN;
    const int tokens_tile = min(BN, a.tokens - token0);
    const int split       = int(blockIdx.y); // 0..8 = dest, 9..17 = message
    const int s_local     = int(blockIdx.z);
    const bool is_msg     = split >= 9;
    const int k_src0      = (is_msg ? (split - 9) : split) * kSplitK;
    const int w_k0        = (is_msg ? kHidden : 0) + k_src0;
    const std::int64_t gs = std::int64_t(a.first_stream + s_local);

    // Per-thread loader coords: 4 consecutive lanes share each row / token.
    const int w_row0 = tid >> 2;        // 0..31
    const int w_row1 = w_row0 + 32;     // 32..63
    const int w_k    = (tid & 3) * 8;   // 0, 8, 16, 24
    const int x_tok  = tid >> 2;        // 0..31
    const int x_k    = (tid & 3) * 8;   // 0, 8, 16, 24

    const Bf16* w_ptr0 = a.args.down + (gs * kRank + w_row0) * (2 * kHidden) + w_k0 + w_k;
    const Bf16* w_ptr1 = a.args.down + (gs * kRank + w_row1) * (2 * kHidden) + w_k0 + w_k;

    const bool x_ok   = x_tok < tokens_tile;
    const float* x_ptr = nullptr;
    float x_inv        = 0.0f;
    if (x_ok) {
        const int row = s_local * a.tokens + token0 + x_tok;
        const Token token(a, row);
        x_ptr = (is_msg ? token.message : token.dest) + k_src0 + x_k;
        x_inv = is_msg ? a.inv[row].y : a.inv[row].x;
    }

    unsigned bad_flag = 0u;
    unsigned max_w0_u = 0u, max_w1_u = 0u, max_x_u = 0u;

    const auto conv_store_w = [&](half* dst, uint4 raw, unsigned& max_u) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu;
            const unsigned hi = (words[j] >> 16) & 0x7fffu;
            const unsigned mx = max(lo, hi);
            max_u             = max(max_u, mx);
            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
            h[j] = bf16x2_bits_to_half2(words[j]);
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };

    const auto conv_store_x = [&](half* dst, float4 v0, float4 v1) {
        __align__(16) half2 h[4];
        if (x_ok) {
            const __nv_bfloat162 b[4]{__floats2bfloat162_rn(v0.x * x_inv, v0.y * x_inv),
                                      __floats2bfloat162_rn(v0.z * x_inv, v0.w * x_inv),
                                      __floats2bfloat162_rn(v1.x * x_inv, v1.y * x_inv),
                                      __floats2bfloat162_rn(v1.z * x_inv, v1.w * x_inv)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned bits = *reinterpret_cast<const unsigned*>(&b[j]);
                const unsigned lo   = bits & 0x7fffu;
                const unsigned hi   = (bits >> 16) & 0x7fffu;
                const unsigned mx   = max(lo, hi);
                max_x_u             = max(max_x_u, mx);
                if (mx >= kFp16OverflowBf16) bad_flag = 1u;
                h[j] = bf16x2_bits_to_half2(bits);
            }
        } else {
            const half2 z = __float2half2_rn(0.0f);
            h[0] = z;
            h[1] = z;
            h[2] = z;
            h[3] = z;
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };

    // Prefetch first BK=32 slice.
    uint4 rw0  = __ldcs(reinterpret_cast<const uint4*>(w_ptr0));
    uint4 rw1  = __ldcs(reinterpret_cast<const uint4*>(w_ptr1));
    float4 rx0 = x_ok ? __ldg(reinterpret_cast<const float4*>(x_ptr)) : float4{0, 0, 0, 0};
    float4 rx1 = x_ok ? __ldg(reinterpret_cast<const float4*>(x_ptr + 4)) : float4{0, 0, 0, 0};

    float c[2][8]{};

#pragma unroll 1
    for (int kt = 0; kt < kSplitK / BK; ++kt) {
        conv_store_w(w_s + w_row0 * kStride + w_k, rw0, max_w0_u);
        conv_store_w(w_s + w_row1 * kStride + w_k, rw1, max_w1_u);
        conv_store_x(x_s + x_tok * kStride + x_k, rx0, rx1);
        __syncthreads();

        if (kt + 1 < kSplitK / BK) {
            const int nk = (kt + 1) * BK;
            rw0          = __ldcs(reinterpret_cast<const uint4*>(w_ptr0 + nk));
            rw1          = __ldcs(reinterpret_cast<const uint4*>(w_ptr1 + nk));
            if (x_ok) {
                rx0 = __ldg(reinterpret_cast<const float4*>(x_ptr + nk));
                rx1 = __ldg(reinterpret_cast<const float4*>(x_ptr + nk + 4));
            }
        }

        const int wr = warp_m * 32 + qp * 8 + r;
#pragma unroll
        for (int k8 = 0; k8 < BK; k8 += 8) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(w_s + wr * kStride + k8);
            const uint4 av0 = *reinterpret_cast<const uint4*>(x_s + (warp_n * 16 + r) * kStride + k8);
            const uint4 av1 =
                *reinterpret_cast<const uint4*>(x_s + (warp_n * 16 + 8 + r) * kStride + k8);
            detail::volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
            detail::volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
            detail::volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
            detail::volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    // Exact per-row / per-token underflow check across the 4 lanes sharing each row.
    max_w0_u = warp_max_u_width4(max_w0_u);
    max_w1_u = warp_max_u_width4(max_w1_u);
    max_x_u  = warp_max_u_width4(max_x_u);
    if ((max_w0_u != 0u && max_w0_u < kFp16NormalMinBf16) ||
        (max_w1_u != 0u && max_w1_u < kFp16NormalMinBf16) ||
        (x_ok && max_x_u != 0u && max_x_u < kFp16NormalMinBf16)) {
        bad_flag = 1u;
    }

    const bool use_fp32 = __syncthreads_or(bad_flag != 0u) != 0;

    if (__builtin_expect(use_fp32, false)) {
        for (int e = tid; e < tokens_tile * kRank; e += 128) {
            const int tok  = e >> 6;
            const int rank = e & 63;
            const int row  = s_local * a.tokens + token0 + tok;
            const Token token(a, row);
            const float inv  = is_msg ? a.inv[row].y : a.inv[row].x;
            const float* src = (is_msg ? token.message : token.dest) + k_src0;
            const Bf16* wr   = a.args.down + (gs * kRank + rank) * (2 * kHidden) + w_k0;
            a.projection[(std::int64_t(row) * kMediumSplits + split) * kRank + rank] =
                dot_down_split_fp32(src, inv, wr, kSplitK);
        }
        return;
    }

    // Repurpose shared_raw as out_s[32][64] for coalesced float4 global stores.
    auto* out_s = reinterpret_cast<float*>(shared_raw);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = warp_n * 16 + ni * 8 +
                                ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int col_idx = warp_m * 32 + qp * 8 +
                                ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            out_s[tok_idx * kRank + col_idx] = c[ni][i];
        }
    }
    __syncthreads();

    // 128 threads write tokens_tile * 16 float4s (100% coalesced).
    for (int e = tid; e < tokens_tile * (kRank / 4); e += 128) {
        const int tok = e >> 4;
        const int rk4 = e & 15;
        const int row = s_local * a.tokens + token0 + tok;
        auto* dst     = reinterpret_cast<float4*>(
            a.projection + (std::int64_t(row) * kMediumSplits + split) * kRank);
        dst[rk4] = reinterpret_cast<const float4*>(out_s + tok * kRank)[rk4];
    }
}

// Prefill (tokens > 32): Latent reduction + 2D SMEM Volta HMMA.884 Up projection + Blend + Tile RMS.
// BM=128 (64 gain + 64 forget), BN=32 tokens, K=64 (2 BK=32 steps), 256 threads (4x2 warps).
__global__ __launch_bounds__(256, 2) void v100_up_blend_prefill_kernel(Chunk a) {
    constexpr int BM       = 2 * kUpFeatures; // 128 (64 gain + 64 forget)
    constexpr int BN       = 32;
    constexpr int BK       = 32;
    constexpr int kWStride = BK + 8;          // 40 halves = 80 bytes
    constexpr int kHStride = kRank + 8;       // 72 halves = 144 bytes
    constexpr int kGemmB   = (BM * kWStride + BN * kHStride) * int(sizeof(half)); // 14848 B
    constexpr int kOutB    = BN * BM * int(sizeof(float));                        // 16384 B
    constexpr int kUnionB  = kGemmB > kOutB ? kGemmB : kOutB;                     // 16384 B

    __shared__ __align__(16) unsigned char shared_raw[kUnionB];
    __shared__ __align__(16) Bf16 h_bf16[BN][kRank];
    __shared__ unsigned h_half_max[BN][2];

    half* w_s = reinterpret_cast<half*>(shared_raw);
    half* h_s = w_s + BM * kWStride;

    const int tid         = int(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m      = warp & 3;  // 0,1 = gain[0..63], 2,3 = forget[0..63]
    const int warp_n      = warp >> 2; // 0 = tok[0..15], 1 = tok[16..31]

    const int tile        = int(blockIdx.x); // 0..35
    const int feat0       = tile * kUpFeatures;
    const int token0      = int(blockIdx.y) * BN;
    const int tokens_tile = min(BN, a.tokens - token0);
    const int s_local     = int(blockIdx.z);
    const std::int64_t gs = std::int64_t(a.first_stream + s_local);
    const Bf16* up_s      = a.args.up + gs * (2 * kHidden) * kRank;

    // 256 threads load 128 x 32 BF16 = 512 uint4s (2 uint4s/thread: gain in row0, forget in row1).
    const int w_row0 = tid >> 2; // 0..63 (gain)
    const int w_row1 = w_row0 + kUpFeatures; // 64..127 (forget)
    const int w_k    = (tid & 3) * 8;
    const Bf16* w_ptr0 = up_s + std::int64_t(feat0 + w_row0) * kRank + w_k;
    const Bf16* w_ptr1 = up_s + std::int64_t(feat0 + w_row0 + kHidden) * kRank + w_k;

    // Prefetch K=0..31 weights while reducing a.projection into h_s / h_bf16.
    uint4 rw0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr0));
    uint4 rw1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr1));

    unsigned bad_flag = 0u;
    unsigned max_w0_u = 0u, max_w1_u = 0u;

    const int rk       = tid & 63;
    const int half_rk  = (tid >> 5) & 1;
    const int group_tk = tid >> 6; // 0..3 (4 tokens per pass x 8 passes = 32 tokens)
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int tok = it * 4 + group_tk;
        unsigned h_mx = 0u;
        if (tok < tokens_tile) {
            const int row = s_local * a.tokens + token0 + tok;
            const float v = __ldg(a.projection + std::int64_t(row) * kMediumSplits * kRank + rk);
            const Bf16 hb = __float2bfloat16_rn(v);
            h_mx          = bf16_abs_bits(hb);
            if (h_mx >= kFp16OverflowBf16) bad_flag = 1u;
            h_bf16[tok][rk]          = hb;
            h_s[tok * kHStride + rk] = bf16_to_half_exact(hb);
        } else {
            h_s[tok * kHStride + rk] = __float2half_rn(0.0f);
        }
        h_mx = warp_max_u_width32(h_mx);
        if (lane == 0) h_half_max[tok][half_rk] = h_mx;
    }

    const auto conv_store_w = [&](half* dst, uint4 raw, unsigned& max_u) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu;
            const unsigned hi = (words[j] >> 16) & 0x7fffu;
            const unsigned mx = max(lo, hi);
            max_u             = max(max_u, mx);
            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
            h[j] = bf16x2_bits_to_half2(words[j]);
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };

    conv_store_w(w_s + w_row0 * kWStride + w_k, rw0, max_w0_u);
    conv_store_w(w_s + w_row1 * kWStride + w_k, rw1, max_w1_u);
    __syncthreads();

    // Prefetch K=32..63 weights while Tensor Cores execute K=0..31.
    rw0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr0 + BK));
    rw1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr1 + BK));

    float c[2][8]{};
    const int wr = warp_m * 32 + qp * 8 + r;
    const int xr0 = warp_n * 16 + r;
    const int xr1 = warp_n * 16 + 8 + r;

#pragma unroll
    for (int k8 = 0; k8 < BK; k8 += 8) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(w_s + wr * kWStride + k8);
        const uint4 av0 = *reinterpret_cast<const uint4*>(h_s + xr0 * kHStride + k8);
        const uint4 av1 = *reinterpret_cast<const uint4*>(h_s + xr1 * kHStride + k8);
        detail::volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
        detail::volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
        detail::volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
        detail::volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
    }
    __syncthreads();

    conv_store_w(w_s + w_row0 * kWStride + w_k, rw0, max_w0_u);
    conv_store_w(w_s + w_row1 * kWStride + w_k, rw1, max_w1_u);
    __syncthreads();

#pragma unroll
    for (int k8 = 0; k8 < BK; k8 += 8) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(w_s + wr * kWStride + k8);
        const uint4 av0 = *reinterpret_cast<const uint4*>(h_s + xr0 * kHStride + BK + k8);
        const uint4 av1 = *reinterpret_cast<const uint4*>(h_s + xr1 * kHStride + BK + k8);
        detail::volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
        detail::volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
        detail::volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
        detail::volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
    }

    // Exact per-row weight underflow check and per-token latent underflow check.
    max_w0_u = warp_max_u_width4(max_w0_u);
    max_w1_u = warp_max_u_width4(max_w1_u);
    if ((max_w0_u != 0u && max_w0_u < kFp16NormalMinBf16) ||
        (max_w1_u != 0u && max_w1_u < kFp16NormalMinBf16)) {
        bad_flag = 1u;
    }
    if (tid < tokens_tile) {
        const unsigned h_mx = max(h_half_max[tid][0], h_half_max[tid][1]);
        if (h_mx != 0u && h_mx < kFp16NormalMinBf16) bad_flag = 1u;
    }

    // Barrier also ensures all threads finished reading w_s / h_s before writing out_s.
    const bool use_fp32 = __syncthreads_or(bad_flag != 0u) != 0;
    auto* out_s         = reinterpret_cast<float*>(shared_raw);

    if (__builtin_expect(!use_fp32, true)) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = warp_n * 16 + ni * 8 +
                                    ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int col_idx = warp_m * 32 + qp * 8 +
                                    ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                out_s[tok_idx * BM + col_idx] = c[ni][i];
            }
        }
        __syncthreads();
    }

    // Each warp handles 1 token at a time; each lane blends 2 features (lane and lane + 32).
    const int f0 = feat0 + lane;
    const int f1 = feat0 + lane + 32;
    for (int tok = warp; tok < tokens_tile; tok += 8) {
        const int row = s_local * a.tokens + token0 + tok;
        const Token token(a, row);
        float g0, g1, fg0, fg1;
        if (__builtin_expect(use_fp32, false)) {
            g0  = dot_up_row_fp32(h_bf16[tok], up_s + std::int64_t(f0) * kRank);
            g1  = dot_up_row_fp32(h_bf16[tok], up_s + std::int64_t(f1) * kRank);
            fg0 = dot_up_row_fp32(h_bf16[tok], up_s + std::int64_t(f0 + kHidden) * kRank);
            fg1 = dot_up_row_fp32(h_bf16[tok], up_s + std::int64_t(f1 + kHidden) * kRank);
        } else {
            const float* row_out = out_s + tok * BM;
            g0                   = row_out[lane];
            g1                   = row_out[lane + 32];
            fg0                  = row_out[64 + lane];
            fg1                  = row_out[64 + lane + 32];
        }
        const float v0 = blend(token.dest[f0], token.message[f0], g0, fg0);
        const float v1 = blend(token.dest[f1], token.message[f1], g1, fg1);
        float* dst_row = a.blended + std::int64_t(row) * kHidden;
        dst_row[f0]    = v0;
        dst_row[f1]    = v1;
        RmsStats stats{};
        stats.add(v0);
        stats.add(v1);
        stats = warp_rms_stats(stats);
        if (lane == 0) a.sums[std::int64_t(row) * kUpTiles + tile] = stats.pack();
    }
}

__global__ void normalize_chunk(Chunk a) {
    const int row   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int Tiles = a.sum_tiles;
    const Token token(a, row);
    pdl::wait_for_dependencies();
    __shared__ float scale;
    if (tid < 32) {
        const float inverse = tile_inverse_rms(a.sums + row * Tiles, Tiles,
                                               a.blended + row * kHidden, kHidden, a.args.norm_eps);
        if (tid == 0) scale = inverse;
    }
    __syncthreads();
    const auto* blended = reinterpret_cast<const float4*>(a.blended + row * kHidden);
    for (int i = tid; i < kHidden / 4; i += kNormalizeThreads) {
        const auto v      = blended[i];
        const auto* gamma = reinterpret_cast<const __nv_bfloat162*>(token.gamma) + i * 2;
        const auto g0 = __bfloat1622float2(gamma[0]), g1 = __bfloat1622float2(gamma[1]);
        auto* out = reinterpret_cast<__nv_bfloat162*>(token.out) + i * 2;
        out[0]    = __floats2bfloat162_rn(v.x * scale * g0.x, v.y * scale * g0.y);
        out[1]    = __floats2bfloat162_rn(v.z * scale * g1.x, v.w * scale * g1.y);
    }
}

} // namespace

void launch_normalize(Chunk a, cudaStream_t stream) {
    const auto rows = unsigned(a.tokens * a.streams);
    CUDA_CHECK(pdl::launch_dependent({rows, kNormalizeThreads, 0, stream}, normalize_chunk, a));
}

void launch_decode(Chunk a, cudaStream_t stream) {
    const unsigned rows     = unsigned(a.tokens * a.streams);
    const unsigned tok_blks = unsigned((a.tokens + 7) / 8);
    v100_inv_rms_kernel<<<rows, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_down_hmma_decode_kernel<<<dim3(2u, tok_blks, unsigned(a.streams * kV100DecodeSplits)),
                                   128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_reduce_latent_kernel<kV100DecodeSplits><<<(rows + 3u) / 4u, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_up_blend_decode_kernel<<<dim3(unsigned(kDecodeTiles), tok_blks, unsigned(a.streams)), 128,
                                  0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    launch_normalize(a, stream);
}

void launch_prefill(Chunk a, Route, cudaStream_t stream) {
    const unsigned rows     = unsigned(a.tokens * a.streams);
    const unsigned tok_blks = unsigned((a.tokens + 31) / 32);
    v100_inv_rms_kernel<<<rows, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_down_hmma_prefill_kernel<<<dim3(tok_blks, unsigned(kMediumSplits), unsigned(a.streams)),
                                    128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_reduce_latent_kernel<kMediumSplits><<<(rows + 3u) / 4u, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    v100_up_blend_prefill_kernel<<<dim3(unsigned(kUpTiles), tok_blks, unsigned(a.streams)), 256, 0,
                                   stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    launch_normalize(a, stream);
}

void launch_cluster_prefill(Arguments, Route, cudaStream_t) {
    throw std::logic_error("loop_message_blend_rmsnorm: cluster route unsupported on V100");
}

} // namespace ninfer::ops::detail::loop_message
