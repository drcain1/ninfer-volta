#include "targets/v100/moe/exl3/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>

namespace ninfer::ops::v100::moe {
namespace {

inline constexpr std::uint32_t kMul1Multiplier = 0x83DCD12DU;
inline constexpr std::uint32_t kMul1Fp16Base   = 0x6400U;
inline constexpr float kMul1InvScale           = 1774.0F / 262144.0F;
inline constexpr float kMul1Bias               = -1329.0F / 128.0F;
inline constexpr float kInvSqrt128             = 0.08838834764831845F;
inline constexpr float kSqrt128                = 11.313708498984761F;

__device__ __forceinline__ std::uint32_t dp4a_u8_sum(std::uint32_t x, std::uint32_t acc) noexcept {
    std::uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(0x01010101U), "r"(acc));
    return out;
}

__device__ __forceinline__ std::uint32_t bfe16(std::uint32_t v, std::uint32_t pos) noexcept {
    std::uint32_t out;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(out) : "r"(v), "r"(pos));
    return out;
}

__device__ __forceinline__ std::uint32_t decode_mul1_raw_f16x2(std::uint32_t c0,
                                                               std::uint32_t c1) noexcept {
    const std::uint32_t h0 = dp4a_u8_sum(c0 * kMul1Multiplier, kMul1Fp16Base);
    const std::uint32_t h1 = dp4a_u8_sum(c1 * kMul1Multiplier, kMul1Fp16Base);
    return __byte_perm(h0, h1, 0x5410U);
}

struct B3LanePlan {
    int idx0;
    int idx1;
    int shift;

    __device__ __forceinline__ static B3LanePlan make(int lane) noexcept {
        const int p   = lane >> 2;
        const int rem = lane & 3;
        int i0        = 3 * p + 23 + (rem == 0 ? 0 : (rem == 1 ? 1 : 2));
        if (i0 >= 24) { i0 -= 24; }
        const int i1 = (i0 + 1 == 24) ? 0 : (i0 + 1);
        const int sh = (rem == 3) ? 0 : ((rem + 1) << 3);
        return {i0, i1, sh};
    }
};

template <int Bits>
__device__ __forceinline__ void extract_tile_codes(std::uint32_t raw_word, int lane,
                                                   const B3LanePlan& b3,
                                                   std::uint32_t (&c)[8]) noexcept {
    if constexpr (Bits == 2) {
        const int half          = lane >> 1;
        const std::uint32_t cur = __shfl_sync(0xFFFFFFFFU, raw_word, half);
        const std::uint32_t prv = __shfl_sync(0xFFFFFFFFU, raw_word, (half - 1) & 15);
        const std::uint32_t w   = (lane & 1) ? cur : __funnelshift_r(cur, prv, 16);
        c[0]                    = bfe16(w, 14);
        c[1]                    = bfe16(w, 12);
        c[2]                    = bfe16(w, 10);
        c[3]                    = bfe16(w, 8);
        c[4]                    = bfe16(w, 6);
        c[5]                    = bfe16(w, 4);
        c[6]                    = bfe16(w, 2);
        c[7]                    = w & 0xFFFFU;
    } else if constexpr (Bits == 3) {
        const std::uint32_t a    = __shfl_sync(0xFFFFFFFFU, raw_word, b3.idx0);
        const std::uint32_t b    = __shfl_sync(0xFFFFFFFFU, raw_word, b3.idx1);
        const std::uint32_t lo   = __funnelshift_r(b, a, b3.shift);
        const std::uint32_t hi   = a >> b3.shift;
        const std::uint32_t hi18 = __funnelshift_r(lo, hi, 18);
        c[0]                     = bfe16(hi18, 3);
        c[1]                     = hi18 & 0xFFFFU;
        c[2]                     = bfe16(lo, 15);
        c[3]                     = bfe16(lo, 12);
        c[4]                     = bfe16(lo, 9);
        c[5]                     = bfe16(lo, 6);
        c[6]                     = bfe16(lo, 3);
        c[7]                     = lo & 0xFFFFU;
    } else {
        static_assert(Bits == 4);
        const std::uint32_t cur  = raw_word;
        const std::uint32_t prv  = __shfl_sync(0xFFFFFFFFU, cur, (lane - 1) & 31);
        const std::uint32_t hi20 = __funnelshift_r(cur, prv, 20);
        c[0]                     = bfe16(hi20, 8);
        c[1]                     = bfe16(hi20, 4);
        c[2]                     = hi20 & 0xFFFFU;
        c[3]                     = cur >> 16;
        c[4]                     = bfe16(cur, 12);
        c[5]                     = bfe16(cur, 8);
        c[6]                     = bfe16(cur, 4);
        c[7]                     = cur & 0xFFFFU;
    }
}

template <int Bits, bool NMajor>
__device__ __forceinline__ const std::uint32_t* exl3_tile_ptr(const std::byte* base, int nt, int kt,
                                                              int n_tiles, int k_tiles) noexcept {
    const std::size_t idx = NMajor
                                ? (static_cast<std::size_t>(nt) * k_tiles + kt)
                                : (static_cast<std::size_t>(kt) * n_tiles + nt);
    return reinterpret_cast<const std::uint32_t*>(base + idx * static_cast<std::size_t>(32 * Bits));
}

template <int Bits>
__device__ __forceinline__ std::uint32_t load_tile_word(const std::uint32_t* tile_ptr,
                                                        int lane) noexcept {
    constexpr int kWords = Bits * 8;
    return (lane < kWords) ? __ldg(tile_ptr + lane) : 0U;
}

__device__ __forceinline__ void fwht_128_contig_unnorm(float (&v)[4], int lane) noexcept {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0]           = a0 + a2;
    v[1]           = a1 + a3;
    v[2]           = a0 - a2;
    v[3]           = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0F : 1.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFU, v[i], mask);
            v[i]                = fmaf(sign, v[i], partner);
        }
    }
}

// Decode one 16x16 EXL3 tile (owned by warp) into sW[warp*16..warp*16+15][k_off..k_off+15]
// as exact raw FP16 values (1024 + byte_sum) with deferred affine correction.
template <int Bits, bool NMajor, int Stride>
__device__ __forceinline__ void stage_exl3_tile_16x16(const std::byte* base, int nt, int kt,
                                                      int n_tiles, int k_tiles, int warp, int lane,
                                                      const B3LanePlan& b3, half (&sW)[128][Stride],
                                                      int k_off) noexcept {
    const auto* ptr      = exl3_tile_ptr<Bits, NMajor>(base, nt, kt, n_tiles, k_tiles);
    const std::uint32_t w = load_tile_word<Bits>(ptr, lane);
    std::uint32_t c[8];
    extract_tile_codes<Bits>(w, lane, b3, c);
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int r0  = warp * 16 + gid;
    const int r1  = r0 + 8;
    *reinterpret_cast<unsigned*>(&sW[r0][k_off + lid * 2])     = decode_mul1_raw_f16x2(c[0], c[1]);
    *reinterpret_cast<unsigned*>(&sW[r1][k_off + lid * 2])     = decode_mul1_raw_f16x2(c[4], c[5]);
    *reinterpret_cast<unsigned*>(&sW[r0][k_off + lid * 2 + 8]) = decode_mul1_raw_f16x2(c[2], c[3]);
    *reinterpret_cast<unsigned*>(&sW[r1][k_off + lid * 2 + 8]) = decode_mul1_raw_f16x2(c[6], c[7]);
}

// ============================================================================
// EXL3 Grouped Volta HMMA.884 GateUp + Activation + Forward FWHT -> mid_had [I, A] FP16
// 8 warps = 256 threads, BM = 128 (1 full Hadamard output block), BN = 16, BK = 32.
// ============================================================================
template <int Bits, bool NMajor, class Act>
__global__ __launch_bounds__(256, 3) void exl3_grouped_gate_up_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp,
    Act act, __half* __restrict__ mid_had, std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 16;
    constexpr int kWStride = 40;
    constexpr int kXStride = 136;

    union alignas(16) {
        struct {
            half w[kBM][kWStride];
            half x[kBN][kXStride];
        } st;
        float out[kBN][kBM];
    } __shared__ smem;
    __shared__ float s_gate[kBN][kBM];
    __shared__ float s_xsum[kBN];
    __shared__ std::int32_t s_tok[kBN];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 3;  // 0..3 -> 4 bands x 32 rows = 128 rows
    const int warp_n    = warp >> 2; // 0..1 -> 2 bands x 8 cols  = 16 cols
    const int w_r       = warp_m * 32 + qp * 8 + r;
    const int x_r       = warp_n * 8 + r;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const int n_blocks  = intermediate >> 7;
    const int n_tiles   = intermediate >> 4;
    const int k_blocks  = hidden >> 7;
    const int k_tiles   = hidden >> 4;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * n_blocks;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / n_blocks;
        const int blk_n  = work - job * n_blocks;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];

        const auto w1 = resolve_expert_matrix(gate_bank, expert);
        const auto w3 = resolve_expert_matrix(up_bank, expert);
        const auto w2 = resolve_expert_matrix(down_bank, expert);

        if (tid < kBN) { s_tok[tid] = (tid < count) ? grp.sorted_tokens[p0 + tid] : -1; }
        __syncthreads();

        if (!w1.valid || !w3.valid || !w2.valid) {
            const uint2 z = make_uint2(0U, 0U);
            for (int tl = warp; tl < count; tl += 8) {
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + tl) * intermediate + blk_n * 128 +
                        lane * 4,
                    z);
            }
            __syncthreads();
            continue;
        }

        const int nt_warp = blk_n * 8 + warp;

        // Run proj = 0 (w1 = gate -> s_gate) then proj = 1 (w3 = up -> activate & FWHT -> mid_had).
        for (int proj = 0; proj < 2; ++proj) {
            const auto& mat = (proj == 0) ? w1 : w3;
            const auto* suh = reinterpret_cast<const __half*>(mat.high);

            if (tid < kBN) { s_xsum[tid] = 0.0F; }
            __syncthreads();

            float c[8]{};
            for (int kb = 0; kb < k_blocks; ++kb) {
                const int k_base = kb * 128;
                const uint2 sb   = common::load_vec<uint2>(suh + k_base + lane * 4);
                const float2 s01 = __half22float2(common::half2_from_bits(sb.x));
                const float2 s23 = __half22float2(common::half2_from_bits(sb.y));
                const float suh_s[4] = {s01.x * kInvSqrt128, s01.y * kInvSqrt128,
                                        s23.x * kInvSqrt128, s23.y * kInvSqrt128};

                for (int tl = warp; tl < kBN; tl += 8) {
                    if (tl < count) {
                        const uint2 xb = common::load_vec<uint2>(
                            x + static_cast<std::int64_t>(s_tok[tl]) * hidden + k_base + lane * 4);
                        const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                        const float2 x23 = common::bf16x2_bits_to_float2(xb.y);
                        float v[4]       = {x01.x * suh_s[0], x01.y * suh_s[1], x23.x * suh_s[2],
                                            x23.y * suh_s[3]};
                        fwht_128_contig_unnorm(v, lane);
                        const __half2 h01 = __floats2half2_rn(v[0], v[1]);
                        const __half2 h23 = __floats2half2_rn(v[2], v[3]);
                        uint2 packed;
                        packed.x = *reinterpret_cast<const unsigned*>(&h01);
                        packed.y = *reinterpret_cast<const unsigned*>(&h23);
                        common::store_vec(&smem.st.x[tl][lane * 4], packed);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        const float bsum = common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
                        if (lane == 0) { s_xsum[tl] += bsum; }
                    } else {
                        common::store_vec(&smem.st.x[tl][lane * 4], make_uint2(0U, 0U));
                    }
                }
                __syncthreads();

                for (int kc = 0; kc < 4; ++kc) {
                    const int kt0 = kb * 8 + kc * 2;
                    stage_exl3_tile_16x16<Bits, NMajor>(mat.codes, nt_warp, kt0, n_tiles, k_tiles,
                                                        warp, lane, b3, smem.st.w, 0);
                    stage_exl3_tile_16x16<Bits, NMajor>(mat.codes, nt_warp, kt0 + 1, n_tiles,
                                                        k_tiles, warp, lane, b3, smem.st.w, 16);
                    __syncthreads();

#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint4 av =
                            *reinterpret_cast<const uint4*>(&smem.st.x[x_r][kc * 32 + s * 8]);
                        const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                        volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                        volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
                    }
                    __syncthreads();
                }
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int row_local =
                    warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                smem.out[tok_local][row_local] = c[i];
            }
            __syncthreads();

            const std::int32_t i0 = blk_n * 128;
            const uint2 svb       = common::load_vec<uint2>(
                reinterpret_cast<const __half*>(mat.scales) + i0 + lane * 4);
            const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
            const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
            const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};
            const float s_k   = kMul1InvScale * kInvSqrt128;

            if (proj == 0) {
                for (int tl = warp; tl < count; tl += 8) {
                    const float4 z4 = common::load_vec<float4>(&smem.out[tl][lane * 4]);
                    float v[4]      = {z4.x, z4.y, z4.z, z4.w};
                    fwht_128_contig_unnorm(v, lane);
                    const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * s_xsum[tl]) : 0.0F;
                    const float4 gv   = make_float4(fmaf(v[0], s_k, bias0) * sv[0],
                                                    (v[1] * s_k) * sv[1], (v[2] * s_k) * sv[2],
                                                    (v[3] * s_k) * sv[3]);
                    common::store_vec(&s_gate[tl][lane * 4], gv);
                }
            } else {
                const uint2 u2b = common::load_vec<uint2>(
                    reinterpret_cast<const __half*>(w2.high) + i0 + lane * 4);
                const float2 u2a  = __half22float2(common::half2_from_bits(u2b.x));
                const float2 u2c  = __half22float2(common::half2_from_bits(u2b.y));
                const float u2[4] = {u2a.x * kInvSqrt128, u2a.y * kInvSqrt128, u2c.x * kInvSqrt128,
                                     u2c.y * kInvSqrt128};

                for (int tl = warp; tl < count; tl += 8) {
                    const float4 z4 = common::load_vec<float4>(&smem.out[tl][lane * 4]);
                    float v[4]      = {z4.x, z4.y, z4.z, z4.w};
                    fwht_128_contig_unnorm(v, lane);
                    const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * s_xsum[tl]) : 0.0F;
                    const float u[4]  = {fmaf(v[0], s_k, bias0) * sv[0], (v[1] * s_k) * sv[1],
                                         (v[2] * s_k) * sv[2], (v[3] * s_k) * sv[3]};
                    const float4 g4   = common::load_vec<float4>(&s_gate[tl][lane * 4]);
                    float m[4]        = {act(g4.x, u[0]) * u2[0], act(g4.y, u[1]) * u2[1],
                                         act(g4.z, u[2]) * u2[2], act(g4.w, u[3]) * u2[3]};
                    fwht_128_contig_unnorm(m, lane);
                    const __half2 h01 = __floats2half2_rn(m[0], m[1]);
                    const __half2 h23 = __floats2half2_rn(m[2], m[3]);
                    uint2 packed;
                    packed.x = *reinterpret_cast<const unsigned*>(&h01);
                    packed.y = *reinterpret_cast<const unsigned*>(&h23);
                    common::store_vec(
                        mid_had + static_cast<std::int64_t>(p0 + tl) * intermediate + i0 + lane * 4,
                        packed);
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// EXL3 Grouped Volta HMMA.884 Down -> atomicAdd into routed_sum [H, T]
// 8 warps = 256 threads, BM = 128, BN = 16, BK = 32.
// ============================================================================
template <int Bits, bool NMajor>
__global__ __launch_bounds__(256, 3) void exl3_grouped_down_hmma_kernel(
    const __half* __restrict__ mid_had, ExpertMatrixDeviceView down_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 16;
    constexpr int kWStride = 40;
    constexpr int kXStride = 136;

    union alignas(16) {
        struct {
            half w[kBM][kWStride];
            half x[kBN][kXStride];
        } st;
        float out[kBN][kBM];
    } __shared__ smem;
    __shared__ float s_xsum[kBN];
    __shared__ std::int32_t s_tok[kBN];
    __shared__ float s_wt[kBN];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 3;
    const int warp_n    = warp >> 2;
    const int w_r       = warp_m * 32 + qp * 8 + r;
    const int x_r       = warp_n * 8 + r;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const int h_blocks  = hidden >> 7;
    const int n_tiles   = hidden >> 4;
    const int k_blocks  = intermediate >> 7;
    const int k_tiles   = intermediate >> 4;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * h_blocks;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / h_blocks;
        const int blk_n  = work - job * h_blocks;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];

        const auto w2 = resolve_expert_matrix(down_bank, expert);
        if (!w2.valid) { continue; }

        if (tid < kBN) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
            s_xsum[tid] = 0.0F;
        }
        __syncthreads();

        const int nt_warp = blk_n * 8 + warp;
        float c[8]{};

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k_base = kb * 128;
            for (int tl = warp; tl < kBN; tl += 8) {
                if (tl < count) {
                    const uint2 packed = common::load_vec<uint2>(
                        mid_had + static_cast<std::int64_t>(p0 + tl) * intermediate + k_base +
                        lane * 4);
                    common::store_vec(&smem.st.x[tl][lane * 4], packed);
                    const float2 f01 = __half22float2(common::half2_from_bits(packed.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(packed.y));
                    const float bsum = common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
                    if (lane == 0) { s_xsum[tl] += bsum; }
                } else {
                    common::store_vec(&smem.st.x[tl][lane * 4], make_uint2(0U, 0U));
                }
            }
            __syncthreads();

            for (int kc = 0; kc < 4; ++kc) {
                const int kt0 = kb * 8 + kc * 2;
                stage_exl3_tile_16x16<Bits, NMajor>(w2.codes, nt_warp, kt0, n_tiles, k_tiles, warp,
                                                    lane, b3, smem.st.w, 0);
                stage_exl3_tile_16x16<Bits, NMajor>(w2.codes, nt_warp, kt0 + 1, n_tiles, k_tiles,
                                                    warp, lane, b3, smem.st.w, 16);
                __syncthreads();

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint4 av =
                        *reinterpret_cast<const uint4*>(&smem.st.x[x_r][kc * 32 + s * 8]);
                    const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                    volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                    volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        const std::int32_t h0 = blk_n * 128;
        const uint2 svb       = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w2.scales) + h0 + lane * 4);
        const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
        const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
        const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};
        const float s_k   = kMul1InvScale * kInvSqrt128;

        for (int tl = warp; tl < count; tl += 8) {
            const float4 z4 = common::load_vec<float4>(&smem.out[tl][lane * 4]);
            float v[4]      = {z4.x, z4.y, z4.z, z4.w};
            fwht_128_contig_unnorm(v, lane);
            const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * s_xsum[tl]) : 0.0F;
            const float rw    = s_wt[tl];
            float* dst        = routed_sum + static_cast<std::int64_t>(s_tok[tl]) * hidden + h0 +
                         lane * 4;
            atomicAdd(dst + 0, fmaf(v[0], s_k, bias0) * sv[0] * rw);
            atomicAdd(dst + 1, (v[1] * s_k) * sv[1] * rw);
            atomicAdd(dst + 2, (v[2] * s_k) * sv[2] * rw);
            atomicAdd(dst + 3, (v[3] * s_k) * sv[3] * rw);
        }
        __syncthreads();
    }
}

template <class Fn>
void dispatch_exl3_cfg(QType qt, QuantLayout layout, Fn&& fn) {
    const bool nmajor = (layout == QuantLayout::Exl3TileNMajor);
    if (qt == QType::EXL3_MUL1_B2) {
        if (nmajor) { fn.template operator()<2, true>(); }
        else { fn.template operator()<2, false>(); }
    } else if (qt == QType::EXL3_MUL1_B3) {
        if (nmajor) { fn.template operator()<3, true>(); }
        else { fn.template operator()<3, false>(); }
    } else {
        if (nmajor) { fn.template operator()<4, true>(); }
        else { fn.template operator()<4, false>(); }
    }
}

} // namespace

void launch_exl3_routed_moe(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                            const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const Exl3MoeScratch& sc, cudaEvent_t shared_ready,
                            cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    constexpr int kTileN = 16;

    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, kTileN, subset,
                        validity, hit_counter, sc.grp, stream);
    launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

    const std::int64_t max_jobs =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / kTileN + spec.experts + 16;
    const unsigned gu_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * (I >> 7), 2048));
    const unsigned dn_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * (H >> 7), 2048));

    dispatch_exl3_cfg(spec.ffn.gate_up_qtype, spec.ffn.gate_up_layout,
                      [&]<int Bits, bool NMajor>() {
                          dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                              exl3_grouped_gate_up_hmma_kernel<Bits, NMajor>
                                  <<<std::max(gu_blocks, 1U), 256, 0, stream>>>(
                                      x, bank.gate_up, bank.up, bank.down, sc.grp, act, sc.mid_had,
                                      H, I);
                          });
                      });
    CUDA_CHECK(cudaGetLastError());

    dispatch_exl3_cfg(spec.ffn.down_qtype, spec.ffn.down_layout, [&]<int Bits, bool NMajor>() {
        exl3_grouped_down_hmma_kernel<Bits, NMajor><<<std::max(dn_blocks, 1U), 256, 0, stream>>>(
            sc.mid_had, bank.down, sc.grp, sc.routed_sum, H, I);
    });
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, H, tokens, stream);
}

} // namespace ninfer::ops::v100::moe
