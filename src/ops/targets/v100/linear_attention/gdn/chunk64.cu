#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/core/ragged_index.cuh"
#include "targets/v100/linear_attention/core/state_io.cuh"
#include "targets/v100/linear_attention/gdn/launch.h"

#include <algorithm>
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace ninfer::ops::v100::linear_attn {
namespace {

inline constexpr int kStateDim      = common::kLinearHeadDim; // 128
inline constexpr int kChunkSize64   = kV100GdnChunkSize;      // 64
inline constexpr int kLowerBlocks64 = 10;                     // 4x4 lower-tri 16x16 sub-blocks
inline constexpr float kNormEps     = common::kLinearQkL2NormEps;

// Pre-scaled, swizzled FP16 Q/K chunk shared across all value heads in a Q/K group.
struct alignas(256) QkChunk64 {
    half q_h[kChunkSize64 * kStateDim];
    half k_h[kChunkSize64 * kStateDim];
};

// Packed contiguous fast-path FP16 control packet per (value_head, chunk64).
struct alignas(256) ControlChunk64 {
    half solve_h[kLowerBlocks64][256];
    half mqk_h[kLowerBlocks64][256];
    float prefix[kChunkSize64];
    float suffix[kChunkSize64];
    float key_prefix[kChunkSize64];
    float query_prefix[kChunkSize64];
    float solve_blk_inv[kLowerBlocks64];
    float mqk_blk_inv[kLowerBlocks64];
    float q_inv;
    float k_inv;
    std::uint32_t solve_fp32_mask;
    std::uint32_t mqk_fp32_mask;
    std::uint32_t qk_ok;
    float mqk_max;
    double g_total;
    std::uint32_t pad_[36];
};

// Separate cold exact-FP32 fallback storage, never touched on the fast path.
struct alignas(256) ControlFallback64 {
    float solve_f[kLowerBlocks64][256];
    float mqk_f[kLowerBlocks64][256];
};

static_assert(sizeof(QkChunk64) == kV100GdnQkChunk64Bytes);
static_assert(sizeof(ControlChunk64) == kV100GdnControlChunk64Bytes);
static_assert(sizeof(ControlFallback64) == kV100GdnFallbackChunk64Bytes);

__device__ __forceinline__ int lower_block_id(int rb, int cb) { return (rb * (rb + 1)) / 2 + cb; }

__device__ __forceinline__ int block_row(int blk) {
    return (blk >= 6) ? 3 : (blk >= 3) ? 2 : (blk >= 1) ? 1 : 0;
}

__device__ __forceinline__ int block_col(int blk) {
    const int rb = block_row(blk);
    return blk - ((rb * (rb + 1)) >> 1);
}

__device__ __forceinline__ int swiz_d128(int row, int col) { return col ^ ((row & 7) << 3); }

__device__ __forceinline__ int swiz_t64(int row, int col) {
    return col ^ (((row & 7) ^ ((row >> 3) & 7)) << 3);
}

__device__ __forceinline__ int swiz_v32(int row, int col4) { return col4 ^ ((row >> 1) & 1); }

__device__ __forceinline__ void hmma_rc(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
          "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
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
    (void)c; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

constexpr float kMinSafeScaledFp16 = 7.62939453125e-6F; // 2^-17
constexpr float kMinInitVal        = 3.402823466e+38F;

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

__device__ __forceinline__ void pow2_norm_spread(float max_abs, float min_nz, float& scale,
                                                 float& inv_scale, bool& ok) {
    pow2_norm(max_abs, scale, inv_scale, ok);
    if (ok && max_abs > 0.0F && min_nz < kMinInitVal && (min_nz * scale) < kMinSafeScaledFp16) {
        ok = false;
    }
}

template <bool Aligned>
__device__ __forceinline__ uint4 load_bf16x8(const __nv_bfloat16* p) {
    if constexpr (Aligned) {
        return common::load_vec<uint4>(p);
    } else {
        const auto* u = reinterpret_cast<const std::uint16_t*>(p);
        return make_uint4(unsigned(u[0]) | (unsigned(u[1]) << 16),
                          unsigned(u[2]) | (unsigned(u[3]) << 16),
                          unsigned(u[4]) | (unsigned(u[5]) << 16),
                          unsigned(u[6]) | (unsigned(u[7]) << 16));
    }
}

template <bool Aligned>
__device__ __forceinline__ uint2 load_bf16x4(const __nv_bfloat16* p) {
    if constexpr (Aligned) {
        return __ldg(reinterpret_cast<const uint2*>(p));
    } else {
        const auto* u = reinterpret_cast<const std::uint16_t*>(p);
        return make_uint2(unsigned(u[0]) | (unsigned(u[1]) << 16),
                          unsigned(u[2]) | (unsigned(u[3]) << 16));
    }
}

template <bool Aligned>
__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, uint2 v) {
    if constexpr (Aligned) {
        common::store_vec(p, v);
    } else {
        auto* u = reinterpret_cast<std::uint16_t*>(p);
        u[0]    = static_cast<std::uint16_t>(v.x & 0xffffU);
        u[1]    = static_cast<std::uint16_t>(v.x >> 16);
        u[2]    = static_cast<std::uint16_t>(v.y & 0xffffU);
        u[3]    = static_cast<std::uint16_t>(v.y >> 16);
    }
}

__device__ __forceinline__ double norm_inv_f64_row(const __nv_bfloat16* row) {
    double s = 0.0;
    for (int d = 0; d < kStateDim; ++d) {
        const double v = static_cast<double>(__bfloat162float(row[d]));
        s              = fma(v, v, s);
    }
    return 1.0 / sqrt(s + static_cast<double>(kNormEps));
}

__device__ __forceinline__ float pow2_part(float inv) {
    return __uint_as_float(__float_as_uint(inv) & 0x7f800000U);
}

__device__ __forceinline__ float mantissa_part(float inv) {
    return __uint_as_float((__float_as_uint(inv) & 0x007fffffU) | 0x3f800000U);
}

struct Pow2Combined {
    float scale;
    bool fast;
};

__device__ __forceinline__ Pow2Combined combine_pow2_pair(float inv_a, float inv_b) {
    const unsigned ua = __float_as_uint(inv_a);
    const unsigned ub = __float_as_uint(inv_b);
    if (__builtin_expect((ua == 0U) || (ub == 0U), false)) { return {0.0F, true}; }
    const int exp_sum = static_cast<int>(ua >> 23) + static_cast<int>(ub >> 23) - 127;
    if (__builtin_expect(exp_sum >= 1 && exp_sum <= 220, true)) {
        return {__uint_as_float(static_cast<unsigned>(exp_sum) << 23), true};
    }
    return {0.0F, false};
}

__device__ __noinline__ double exp_cold_f64(double x) { return exp(x); }

template <bool Normalize>
__device__ __noinline__ unsigned gram10_block_cold_f64(
    float* dst, const __nv_bfloat16* a_base, const __nv_bfloat16* k_base, int qk_heads,
    int packed) {
    const int lane        = packed & 31;
    const int cb          = (packed >> 5) & 3;
    const int rb          = (packed >> 7) & 3;
    const int length      = packed >> 9;
    const auto tok_stride = static_cast<std::int64_t>(qk_heads) * kStateDim;
    unsigned gram_bad     = 0U;
    for (int idx = lane; idx < 256; idx += 32) {
        const int ar = rb * 16 + (idx >> 4);
        const int br = cb * 16 + (idx & 15);
        double sum   = 0.0;
        if (ar < length && br < length) {
            const auto* ap  = a_base + static_cast<std::int64_t>(ar) * tok_stride;
            const auto* bp  = k_base + static_cast<std::int64_t>(br) * tok_stride;
            const double na = Normalize ? norm_inv_f64_row(ap) : 1.0;
            const double nb = Normalize ? norm_inv_f64_row(bp) : 1.0;
            for (int d = 0; d < kStateDim; ++d) {
                sum = fma(static_cast<double>(__bfloat162float(ap[d])) * na,
                          static_cast<double>(__bfloat162float(bp[d])) * nb, sum);
            }
        }
        const float val = static_cast<float>(sum);
        if (!isfinite(val) || (val == 0.0F && sum != 0.0)) { gram_bad = 1U; }
        dst[idx] = val;
    }
    return gram_bad;
}

struct HeadInvScratch {
    double g_prefix[kChunkSize64];
    float beta[kChunkSize64];
    float L[kLowerBlocks64][256];
    float T[kLowerBlocks64][256];
    float tmp[2][256];
    std::uint32_t fp32_mask;
    std::uint32_t strict_sub;
    std::uint32_t seq_flags;
    std::uint32_t mqk_max_bits;
};

struct Prepare64Gram {
    __align__(16) half k_h[kChunkSize64 * kStateDim];
    __align__(16) half q_h[kChunkSize64 * kStateDim];
};

struct Prepare64Inv {
    HeadInvScratch head;
    float kk[kLowerBlocks64][256];
};

struct Prepare64Shared {
    float qk[kLowerBlocks64][256];
    float q_mant[kChunkSize64];
    float k_mant[kChunkSize64];
    float chunk_q_inv, chunk_k_inv;
    std::uint32_t chunk_qk_ok;
    float w_stat[8];
    float w_min[8];
    unsigned w_flag[8];
    union {
        Prepare64Gram gram;
        Prepare64Inv inv;
    } u;
};

static_assert(offsetof(Prepare64Inv, kk) >= sizeof(Prepare64Gram::k_h),
              "inv.kk must not alias gram.k_h while KK^T is computed");
static_assert(sizeof(Prepare64Shared) <= 48 * 1024,
              "Prepare64Shared must fit <= 48 KiB for 2 CTAs/SM on V100");

__device__ __forceinline__ void mm16_64t(float* C, const float* A, const float* B, int lt64,
                                         bool neg, bool accum) {
    const int r0 = lt64 >> 4;
    const int c  = lt64 & 15;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = r0 + ri * 4;
        float s     = 0.0F;
#pragma unroll
        for (int k = 0; k < 16; ++k) { s = fmaf(A[r * 16 + k], B[k * 16 + c], s); }
        if (neg) { s = -s; }
        C[r * 16 + c] = accum ? (C[r * 16 + c] + s) : s;
    }
}

__device__ __forceinline__ void mm16_128t(float* C, const float* A, const float* B, int lt128,
                                          bool neg, bool accum) {
    const int r0 = lt128 >> 4;
    const int c  = lt128 & 15;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int r = r0 + ri * 8;
        float s     = 0.0F;
#pragma unroll
        for (int k = 0; k < 16; ++k) { s = fmaf(A[r * 16 + k], B[k * 16 + c], s); }
        if (neg) { s = -s; }
        C[r * 16 + c] = accum ? (C[r * 16 + c] + s) : s;
    }
}

__device__ __forceinline__ void warp_invert_diag16(float* T, const float* L, int lane) {
    const int c = lane & 15;
    if (lane < 16) {
        float t_col[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = (r == c) ? 1.0F : 0.0F;
#pragma unroll
            for (int j = 0; j < r; ++j) { v = fmaf(-L[r * 16 + j], t_col[j], v); }
            t_col[r]      = v;
            T[r * 16 + c] = v;
        }
    }
}

// ============================================================================
// Kernel 1: Deduplicated Q/K-head BT=64 Prepare (Direct & Pure-Device Ragged)
// ============================================================================
template <bool Normalize, bool Aligned, bool Ragged>
__global__ __launch_bounds__(256, 2) void prepare64_kernel(
    const __grid_constant__ GdnKernelArgs args, QkChunk64* __restrict__ qk_workspace,
    ControlChunk64* __restrict__ ctrl_ws, ControlFallback64* __restrict__ fb_ws, int chunk_offset,
    int chunks_in_window, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* ragged_header,
    const common::RaggedChunkEntry* ragged_entries) {
    const int qh = static_cast<int>(blockIdx.x) % args.qk_heads;
    const int wc = static_cast<int>(blockIdx.x) / args.qk_heads;
    if (wc >= chunks_in_window) { return; }

    int start  = 0;
    int length = 0;
    if constexpr (Ragged) {
        const int total_chunks = ragged_header->total_chunks;
        const int global_chunk = chunk_offset + wc;
        if (global_chunk >= total_chunks) { return; }
        const auto entry =
            find_ragged_chunk_entry(ragged_entries, ragged_header->num_chunked, global_chunk);
        const int local_start = (global_chunk - entry.first_chunk) * kChunkSize64;
        const int seg_len     = cu_seqlens[entry.segment + 1] - entry.token_begin;
        start                 = entry.token_begin + local_start;
        length                = min(kChunkSize64, seg_len - local_start);
    } else {
        (void)cu_seqlens;
        (void)ragged_header;
        (void)ragged_entries;
        const int chunk = chunk_offset + wc;
        start           = chunk * kChunkSize64;
        if (start >= args.width) { return; }
        length = min(kChunkSize64, args.width - start);
    }

    __shared__ Prepare64Shared sm;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = args.value_heads / args.qk_heads;

    const auto* q_ptr = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_ptr = static_cast<const __nv_bfloat16*>(args.k);

    auto& packet = qk_workspace[static_cast<std::int64_t>(qh) * chunks_in_window + wc];

    const int lr  = tid >> 4;
    const int col = (tid & 15) << 3;

    float sc_q = 256.0F, inv_q = 1.0F / 256.0F, sc_k = 256.0F, inv_k = 1.0F / 256.0F;
    bool ok_q = true, ok_k = true;
    if constexpr (!Normalize) {
        float mq = 0.0F, mk = 0.0F;
        float mnq = kMinInitVal, mnk = kMinInitVal;
        unsigned bq = 0U, bk = 0U;
#pragma unroll 1
        for (int rb = 0; rb < 4; ++rb) {
            const int row = rb * 16 + lr;
            if (row < length) {
                const auto qo =
                    (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim + col;
                const uint4 qp = load_bf16x8<Aligned>(q_ptr + qo);
                const uint4 kp = load_bf16x8<Aligned>(k_ptr + qo);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
                const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kp);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fq = __bfloat1622float2(qb[j]);
                    const float2 fk = __bfloat1622float2(kb[j]);
                    const float aq0 = fabsf(fq.x), aq1 = fabsf(fq.y);
                    const float ak0 = fabsf(fk.x), ak1 = fabsf(fk.y);
                    mq = fmaxf(mq, fmaxf(aq0, aq1));
                    mk = fmaxf(mk, fmaxf(ak0, ak1));
                    if (aq0 > 0.0F) { mnq = fminf(mnq, aq0); }
                    if (aq1 > 0.0F) { mnq = fminf(mnq, aq1); }
                    if (ak0 > 0.0F) { mnk = fminf(mnk, ak0); }
                    if (ak1 > 0.0F) { mnk = fminf(mnk, ak1); }
                    if (!isfinite(fq.x) || !isfinite(fq.y)) { bq = 1U; }
                    if (!isfinite(fk.x) || !isfinite(fk.y)) { bk = 1U; }
                }
            }
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            mq  = fmaxf(mq, __shfl_xor_sync(0xffffffffU, mq, step));
            mk  = fmaxf(mk, __shfl_xor_sync(0xffffffffU, mk, step));
            mnq = fminf(mnq, __shfl_xor_sync(0xffffffffU, mnq, step));
            mnk = fminf(mnk, __shfl_xor_sync(0xffffffffU, mnk, step));
            bq |= __shfl_xor_sync(0xffffffffU, bq, step);
            bk |= __shfl_xor_sync(0xffffffffU, bk, step);
        }
        if (lane == 0) {
            sm.w_stat[warp] = mq;
            sm.w_min[warp]  = mnq;
            sm.w_flag[warp] = bq;
        }
        __syncthreads();
        float max_q    = 0.0F;
        float min_q    = kMinInitVal;
        unsigned bad_q = 0U;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_q = fmaxf(max_q, sm.w_stat[w]);
            min_q = fminf(min_q, sm.w_min[w]);
            bad_q |= sm.w_flag[w];
        }
        __syncthreads();
        if (lane == 0) {
            sm.w_stat[warp] = mk;
            sm.w_min[warp]  = mnk;
            sm.w_flag[warp] = bk;
        }
        __syncthreads();
        float max_k    = 0.0F;
        float min_k    = kMinInitVal;
        unsigned bad_k = 0U;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_k = fmaxf(max_k, sm.w_stat[w]);
            min_k = fminf(min_k, sm.w_min[w]);
            bad_k |= sm.w_flag[w];
        }
        pow2_norm_spread(max_q, min_q, sc_q, inv_q, ok_q);
        pow2_norm_spread(max_k, min_k, sc_k, inv_k, ok_k);
        ok_q = ok_q && (bad_q == 0U);
        ok_k = ok_k && (bad_k == 0U);
    }

    unsigned bq_n = 0U, bk_n = 0U;

#pragma unroll 1
    for (int rb = 0; rb < 4; ++rb) {
        const int row = rb * 16 + lr;
        float qf[8]{}, kf[8]{};
        if (row < length) {
            const auto qo =
                (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim + col;
            const uint4 qp = load_bf16x8<Aligned>(q_ptr + qo);
            const uint4 kp = load_bf16x8<Aligned>(k_ptr + qo);
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = __bfloat162float(qb[i]);
                kf[i] = __bfloat162float(kb[i]);
            }
        }
        if constexpr (Normalize) {
            float qs = 0.0F, ks = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(qf[i], qf[i], qs);
                ks = fmaf(kf[i], kf[i], ks);
            }
            qs = common::warp_sum<16>(qs);
            ks = common::warp_sum<16>(ks);
            if (!isfinite(qs) || qs > 1.0e30F) { bq_n = 1U; }
            if (!isfinite(ks) || ks > 1.0e30F) { bk_n = 1U; }
            const float qi = rsqrtf(qs + kNormEps);
            const float ki = rsqrtf(ks + kNormEps);
            const float pq = pow2_part(qi);
            const float pk = pow2_part(ki);
            if (col == 0) {
                sm.q_mant[row] = mantissa_part(qi);
                sm.k_mant[row] = mantissa_part(ki);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] *= pq;
                kf[i] *= pk;
                const float aq = fabsf(qf[i]), ak = fabsf(kf[i]);
                if (!isfinite(qf[i]) || aq > 128.0F) { bq_n = 1U; }
                if (!isfinite(kf[i]) || ak > 128.0F) { bk_n = 1U; }
            }
        } else if (col == 0) {
            sm.q_mant[row] = 1.0F;
            sm.k_mant[row] = 1.0F;
        }
        __align__(16) half2 qh2[4], kh2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qh2[j] = __floats2half2_rn(qf[j * 2] * sc_q, qf[j * 2 + 1] * sc_q);
            kh2[j] = __floats2half2_rn(kf[j * 2] * sc_k, kf[j * 2 + 1] * sc_k);
        }
        const int off  = row * kStateDim + swiz_d128(row, col);
        const uint4 qv = *reinterpret_cast<const uint4*>(qh2);
        const uint4 kv = *reinterpret_cast<const uint4*>(kh2);
        common::store_vec(sm.u.gram.k_h + off, kv);
        common::store_vec(sm.u.gram.q_h + off, qv);
        common::store_vec(packet.q_h + off, qv);
        common::store_vec(packet.k_h + off, kv);
    }

    if constexpr (Normalize) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            bq_n |= __shfl_xor_sync(0xffffffffU, bq_n, step);
            bk_n |= __shfl_xor_sync(0xffffffffU, bk_n, step);
        }
        if (lane == 0) { sm.w_flag[warp] = bq_n | (bk_n << 1); }
        __syncthreads();
        unsigned bad_qkn = 0U;
#pragma unroll
        for (int w = 0; w < 8; ++w) { bad_qkn |= sm.w_flag[w]; }
        ok_q = (bad_qkn & 1U) == 0U;
        ok_k = (bad_qkn & 2U) == 0U;
        if (!ok_q && tid < kChunkSize64) { sm.q_mant[tid] = 1.0F; }
        if (!ok_k && tid < kChunkSize64) { sm.k_mant[tid] = 1.0F; }
    }

    if (tid == 0) {
        sm.chunk_q_inv = inv_q;
        sm.chunk_k_inv = inv_k;
        sm.chunk_qk_ok = (ok_q ? 1U : 0U) | (ok_k ? 2U : 0U);
    }
    __syncthreads();

    const int qp = (lane >> 2) & 3;
    const int h  = lane >> 4;
    const int t  = lane & 3;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool is_qk         = (pass == 0);
        float (*dst_blocks)[256] = is_qk ? sm.qk : sm.u.inv.kk;
        const bool use_hmma      = (is_qk ? ok_q : ok_k) && ok_k;
        const float* ma          = is_qk ? sm.q_mant : sm.k_mant;
        const float inv_a        = is_qk ? inv_q : inv_k;
        const Pow2Combined cmb   = combine_pow2_pair(inv_a, inv_k);
        unsigned gram_bad        = 0U;
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int rb = block_row(blk);
            const int cb = block_col(blk);
            float* dst   = dst_blocks[blk];
            if (__builtin_expect(use_hmma, true)) {
                const int a_row = rb * 16 + (qp >> 1) * 8 + t + 4 * h;
                const int b_row = cb * 16 + (qp & 1) * 8 + t + 4 * h;
                const half* ap  = (is_qk ? sm.u.gram.q_h : sm.u.gram.k_h) + a_row * kStateDim;
                const half* bp  = sm.u.gram.k_h + b_row * kStateDim;
                float acc[8]{};
#pragma unroll 4
                for (int d = 0; d < kStateDim; d += 8) {
                    const uint4 a8 = *reinterpret_cast<const uint4*>(ap + swiz_d128(a_row, d));
                    const uint4 b8 = *reinterpret_cast<const uint4*>(bp + swiz_d128(b_row, d));
                    hmma_rc(acc, a8.x, a8.y, b8.x, b8.y);
                    hmma_rc(acc, a8.z, a8.w, b8.z, b8.w);
                }
                const int r0    = (qp >> 1) * 8 + (lane & 1) + 4 * h;
                const int r1    = r0 + 2;
                const int c0    = (qp & 1) * 8 + (lane & 2);
                const float ma0 = ma[rb * 16 + r0];
                const float ma1 = ma[rb * 16 + r1];
                const float km0 = sm.k_mant[cb * 16 + c0 + 0];
                const float km1 = sm.k_mant[cb * 16 + c0 + 1];
                const float km4 = sm.k_mant[cb * 16 + c0 + 4];
                const float km5 = sm.k_mant[cb * 16 + c0 + 5];
                const auto emit = [&](int r, int c, float raw, float mprod) {
                    float val;
                    if (__builtin_expect(cmb.fast, true)) {
                        val = (raw * cmb.scale) * mprod;
                    } else {
                        val = static_cast<float>(static_cast<double>(raw) *
                                                 static_cast<double>(inv_a) *
                                                 static_cast<double>(inv_k) *
                                                 static_cast<double>(mprod));
                    }
                    if (!isfinite(val) || (val == 0.0F && raw != 0.0F && mprod != 0.0F)) {
                        gram_bad = 1U;
                    }
                    dst[r * 16 + c] = val;
                };
                emit(r0, c0 + 0, acc[0], ma0 * km0);
                emit(r0, c0 + 1, acc[1], ma0 * km1);
                emit(r1, c0 + 0, acc[2], ma1 * km0);
                emit(r1, c0 + 1, acc[3], ma1 * km1);
                emit(r0, c0 + 4, acc[4], ma0 * km4);
                emit(r0, c0 + 5, acc[5], ma0 * km5);
                emit(r1, c0 + 4, acc[6], ma1 * km4);
                emit(r1, c0 + 5, acc[7], ma1 * km5);
            } else {
                const auto base_off = (static_cast<std::int64_t>(start) * args.qk_heads + qh) *
                                      kStateDim;
                const int packed = (length << 9) | (rb << 7) | (cb << 5) | lane;
                gram_bad |= gram10_block_cold_f64<Normalize>(
                    dst, (is_qk ? q_ptr : k_ptr) + base_off, k_ptr + base_off, args.qk_heads,
                    packed);
            }
        }
        if (__any_sync(0xffffffffU, gram_bad != 0U) && lane == 0) { atomicOr(&sm.chunk_qk_ok, 4U); }
        __syncthreads();
    }

    auto& hs        = sm.u.inv.head;
    const int wg4   = warp >> 1;
    const int lt64  = tid & 63;
    const int wg2   = warp >> 2;
    const int lt128 = tid & 127;

    for (int head = qh * group; head < (qh + 1) * group; ++head) {
        const auto h_idx = static_cast<std::int64_t>(head) * chunks_in_window + wc;
        auto* control    = ctrl_ws + h_idx;
        auto* fb         = fb_ws + h_idx;

        if (warp == 0) {
            const auto off0 = static_cast<std::int64_t>(start + (lane < length ? lane : 0)) *
                                  args.value_heads +
                              head;
            const auto off1 =
                static_cast<std::int64_t>(start + (lane + 32 < length ? lane + 32 : 0)) *
                    args.value_heads +
                head;
            const float g0_f   = lane < length ? args.g[off0] : 0.0F;
            const float g1_f   = (lane + 32) < length ? args.g[off1] : 0.0F;
            const float b0_f   = lane < length ? args.beta[off0] : 0.0F;
            const float b1_f   = (lane + 32) < length ? args.beta[off1] : 0.0F;
            hs.beta[lane]      = b0_f;
            hs.beta[lane + 32] = b1_f;
            const unsigned g_ext =
                __any_sync(0xffffffffU, fabsf(g0_f) > 1e6F || fabsf(g1_f) > 1e6F ||
                                            !isfinite(g0_f) || !isfinite(g1_f))
                    ? 1U
                    : 0U;
            const unsigned beta_ext =
                __any_sync(0xffffffffU, fabsf(b0_f) > 64.0F || fabsf(b1_f) > 64.0F ||
                                            (b0_f != 0.0F && fabsf(b0_f) < 1.0e-10F) ||
                                            (b1_f != 0.0F && fabsf(b1_f) < 1.0e-10F) ||
                                            !isfinite(b0_f) || !isfinite(b1_f))
                    ? 1U
                    : 0U;
            double g0 = static_cast<double>(g0_f);
            double g1 = static_cast<double>(g1_f);
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const double p0 = __shfl_up_sync(0xffffffffU, g0, off);
                const double p1 = __shfl_up_sync(0xffffffffU, g1, off);
                if (lane >= off) {
                    g0 += p0;
                    g1 += p1;
                }
            }
            const double mid = __shfl_sync(0xffffffffU, g0, 31);
            g1 += mid;
            const double last      = __shfl_sync(0xffffffffU, g1, 31);
            hs.g_prefix[lane]      = g0 * static_cast<double>(common::kLog2E);
            hs.g_prefix[lane + 32] = g1 * static_cast<double>(common::kLog2E);
            double g_min           = fmin(0.0, fmin(g0, g1));
            double g_max           = fmax(0.0, fmax(g0, g1));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g_min = fmin(g_min, __shfl_xor_sync(0xffffffffU, g_min, off));
                g_max = fmax(g_max, __shfl_xor_sync(0xffffffffU, g_max, off));
            }
            const double g_span = g_max - g_min;
            unsigned sfl        = 0U;
            if (g_ext != 0U || !isfinite(g_span) || g_max > 80.0 ||
                (!Normalize && (sm.chunk_qk_ok & 3U) != 3U) ||
                (g_span > 80.0 &&
                 (!Normalize || beta_ext != 0U || (sm.chunk_qk_ok & 3U) != 3U))) {
                sfl = 4U;
            } else if (g_span > 80.0) {
                sfl = 8U;
            }
            if (lane == 0) {
                hs.fp32_mask    = 0U;
                hs.strict_sub   = (!Normalize || beta_ext != 0U || g_max > 0.0) ? 1U : 0U;
                hs.mqk_max_bits = 0U;
                hs.seq_flags    = sfl;
                control->q_inv  = sm.chunk_q_inv;
                control->k_inv  = sm.chunk_k_inv;
                control->qk_ok  = sm.chunk_qk_ok | sfl;
            }
            if (__builtin_expect((sfl & 4U) == 0U, true)) {
                const float pf0 =
                    common::exp2_approx(static_cast<float>(g0 * static_cast<double>(common::kLog2E)));
                const float pf1 =
                    common::exp2_approx(static_cast<float>(g1 * static_cast<double>(common::kLog2E)));
                const float sf0 = common::exp2_approx(
                    static_cast<float>((last - g0) * static_cast<double>(common::kLog2E)));
                const float sf1 = common::exp2_approx(
                    static_cast<float>((last - g1) * static_cast<double>(common::kLog2E)));
                if (lane == 31) { control->g_total = g1; }
                control->prefix[lane]            = pf0;
                control->prefix[lane + 32]       = pf1;
                control->key_prefix[lane]        = pf0 * sm.k_mant[lane];
                control->key_prefix[lane + 32]   = pf1 * sm.k_mant[lane + 32];
                control->query_prefix[lane]      = pf0 * sm.q_mant[lane];
                control->query_prefix[lane + 32] = pf1 * sm.q_mant[lane + 32];
                control->suffix[lane]            = sf0 * sm.k_mant[lane];
                control->suffix[lane + 32]       = sf1 * sm.k_mant[lane + 32];
            }
        }
        __syncthreads();
        if (__builtin_expect((hs.seq_flags & 4U) != 0U, false)) {
            __syncthreads();
            continue;
        }

        const bool strict_sub = (hs.strict_sub != 0U);
        const auto decay_rc   = [&](int r_abs, int c_abs) -> float {
            if (r_abs < c_abs) { return 0.0F; }
            if (r_abs == c_abs) { return 1.0F; }
            return common::exp2_approx(
                static_cast<float>(hs.g_prefix[r_abs] - hs.g_prefix[c_abs]));
        };
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int rb = block_row(blk);
            const int cb = block_col(blk);
            float mv0[4], mv1[4];
            float bmax       = 0.0F;
            float bmin       = kMinInitVal;
            unsigned bad_inf = 0U;
            unsigned bad_sub = 0U;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx2   = i * 32 + lane;
                const int r      = idx2 >> 3;
                const int c0     = (idx2 & 7) << 1;
                const int e0     = r * 16 + c0;
                const int e1     = e0 + 1;
                const int r_abs  = rb * 16 + r;
                const int c_ab0  = cb * 16 + c0;
                const int c_ab1  = c_ab0 + 1;
                const float br   = hs.beta[r_abs];
                const float d0   = decay_rc(r_abs, c_ab0);
                const float d1   = decay_rc(r_abs, c_ab1);
                const float k0_v = sm.u.inv.kk[blk][e0];
                const float k1_v = sm.u.inv.kk[blk][e1];
                const float l0   = (r_abs > c_ab0) ? (br * k0_v * d0) : 0.0F;
                const float l1   = (r_abs > c_ab1) ? (br * k1_v * d1) : 0.0F;
                hs.L[blk][e0]    = l0;
                hs.L[blk][e1]    = l1;
                const float qk0  = sm.qk[blk][e0];
                const float qk1  = sm.qk[blk][e1];
                const float m0   = (r_abs >= c_ab0) ? (qk0 * d0) : 0.0F;
                const float m1   = (r_abs >= c_ab1) ? (qk1 * d1) : 0.0F;
                mv0[i]           = m0;
                mv1[i]           = m1;
                const float a0   = fabsf(m0);
                const float a1   = fabsf(m1);
                bmax             = fmaxf(bmax, fmaxf(a0, a1));
                if constexpr (!Normalize) {
                    if (a0 > 0.0F) { bmin = fminf(bmin, a0); }
                    if (a1 > 0.0F) { bmin = fminf(bmin, a1); }
                }
                if (!isfinite(m0) || !isfinite(m1) || !isfinite(l0) || !isfinite(l1)) {
                    bad_inf = 1U;
                }
                if ((r_abs > c_ab0 && br != 0.0F && k0_v != 0.0F && d0 != 0.0F &&
                     (__float_as_uint(l0) & 0x7f800000U) == 0U) ||
                    (r_abs > c_ab1 && br != 0.0F && k1_v != 0.0F && d1 != 0.0F &&
                     (__float_as_uint(l1) & 0x7f800000U) == 0U)) {
                    bad_sub = 1U;
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffU, bmax, step));
                if constexpr (!Normalize) {
                    bmin = fminf(bmin, __shfl_xor_sync(0xffffffffU, bmin, step));
                }
                bad_inf |= __shfl_xor_sync(0xffffffffU, bad_inf, step);
                bad_sub |= __shfl_xor_sync(0xffffffffU, bad_sub, step);
            }
            const unsigned bad = bad_inf | (strict_sub ? bad_sub : 0U);
            float sc, inv;
            bool ok = false;
            if constexpr (Normalize) {
                pow2_norm(bmax, sc, inv, ok);
            } else {
                pow2_norm_spread(bmax, bmin, sc, inv, ok);
            }
            ok = ok && (bad == 0U);
            if (lane == 0) {
                control->mqk_blk_inv[blk] = (bmax == 0.0F && bad == 0U) ? 0.0F : inv;
                if (isfinite(bmax)) { atomicMax(&hs.mqk_max_bits, __float_as_uint(bmax)); }
                if (!ok) { atomicOr(&hs.fp32_mask, 1U << blk); }
                if (bad != 0U) {
                    atomicOr(&hs.seq_flags, 4U);
                } else if (bad_sub != 0U) {
                    atomicOr(&hs.seq_flags, 8U);
                }
            }
            if (bmax == 0.0F && bad == 0U) {
                // Zero block skipped via mqk_blk_inv == 0.0F.
            } else if (__builtin_expect(ok, true)) {
                auto* dst2 = reinterpret_cast<half2*>(control->mqk_h[blk]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst2[i * 32 + lane] = __floats2half2_rn(mv0[i] * sc, mv1[i] * sc);
                }
            } else {
                auto* dstf = fb->mqk_f[blk];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx2     = i * 32 + lane;
                    dstf[idx2 * 2 + 0] = mv0[i];
                    dstf[idx2 * 2 + 1] = mv1[i];
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            control->mqk_fp32_mask = hs.fp32_mask;
            hs.fp32_mask           = 0U;
        }

        if (warp < 4) {
            const int diag_blk = (warp * (warp + 3)) >> 1;
            warp_invert_diag16(hs.T[diag_blk], hs.L[diag_blk], lane);
        }
        __syncthreads();

        if (wg4 == 0) { mm16_64t(hs.T[1], hs.L[1], hs.T[0], lt64, false, false); }
        else if (wg4 == 1) { mm16_64t(hs.T[4], hs.L[4], hs.T[2], lt64, false, false); }
        else if (wg4 == 2) { mm16_64t(hs.T[8], hs.L[8], hs.T[5], lt64, false, false); }
        else { mm16_64t(hs.tmp[0], hs.L[3], hs.T[0], lt64, false, false); }
        __syncthreads();

        {
            float out[4];
            float* target     = (wg4 == 0) ? hs.T[1] : (wg4 == 1) ? hs.T[4] : hs.T[8];
            const float* diag = (wg4 == 0) ? hs.T[2] : (wg4 == 1) ? hs.T[5] : hs.T[9];
            const int r0      = lt64 >> 4;
            const int c       = lt64 & 15;
            if (wg4 < 3) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = r0 + ri * 4;
                    float s     = 0.0F;
#pragma unroll
                    for (int k = 0; k < 16; ++k) { s = fmaf(diag[r * 16 + k], target[k * 16 + c], s); }
                    out[ri] = -s;
                }
            } else {
                mm16_64t(hs.tmp[1], hs.L[7], hs.T[2], lt64, false, false);
            }
            __syncthreads();
            if (wg4 < 3) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) { target[(r0 + ri * 4) * 16 + c] = out[ri]; }
            }
        }
        __syncthreads();

        if (wg4 == 0) { mm16_64t(hs.tmp[0], hs.L[4], hs.T[1], lt64, false, true); }
        else if (wg4 == 1) { mm16_64t(hs.tmp[1], hs.L[8], hs.T[4], lt64, false, true); }
        else if (wg4 == 2) { mm16_64t(hs.T[6], hs.L[6], hs.T[0], lt64, false, false); }
        else { mm16_64t(hs.T[3], hs.L[7], hs.T[1], lt64, false, false); }
        __syncthreads();

        hs.T[6][tid] += hs.T[3][tid];
        __syncthreads();
        if (wg2 == 0) { mm16_128t(hs.T[3], hs.T[5], hs.tmp[0], lt128, true, false); }
        else { mm16_128t(hs.T[7], hs.T[9], hs.tmp[1], lt128, true, false); }
        __syncthreads();

        {
            const int r = tid >> 4;
            const int c = tid & 15;
            float s     = 0.0F;
#pragma unroll
            for (int k = 0; k < 16; ++k) { s = fmaf(hs.L[8][r * 16 + k], hs.T[3][k * 16 + c], s); }
            hs.T[6][tid] += s;
            __syncthreads();
            float v = 0.0F;
#pragma unroll
            for (int k = 0; k < 16; ++k) { v = fmaf(hs.T[9][r * 16 + k], hs.T[6][k * 16 + c], v); }
            __syncthreads();
            hs.T[6][tid] = -v;
        }
        __syncthreads();

        const unsigned qmask = 0xffU << (lane & 24);
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int cb   = block_col(blk);
            const int c0   = (lane & 7) << 1;
            const float b0 = hs.beta[cb * 16 + c0];
            const float b1 = hs.beta[cb * 16 + c0 + 1];
            float sv0[4], sv1[4];
            float bmax       = 0.0F;
            float bmin       = kMinInitVal;
            float max_rl1    = 0.0F;
            unsigned bad_inf = 0U;
            unsigned bad_sub = 0U;
            if constexpr (Normalize) {
                const float ab0 = fabsf(b0), ab1 = fabsf(b1);
                if (ab0 > 0.0F) { bmin = fminf(bmin, ab0); }
                if (ab1 > 0.0F) { bmin = fminf(bmin, ab1); }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx2 = i * 32 + lane;
                const float t0 = hs.T[blk][idx2 * 2 + 0];
                const float t1 = hs.T[blk][idx2 * 2 + 1];
                const float s0 = t0 * b0;
                const float s1 = t1 * b1;
                sv0[i]         = s0;
                sv1[i]         = s1;
                const float a0 = fabsf(s0);
                const float a1 = fabsf(s1);
                bmax           = fmaxf(bmax, fmaxf(a0, a1));
                if constexpr (!Normalize) {
                    if (a0 > 0.0F) { bmin = fminf(bmin, a0); }
                    if (a1 > 0.0F) { bmin = fminf(bmin, a1); }
                }
                if (!isfinite(s0) || !isfinite(s1)) { bad_inf = 1U; }
                if ((t0 != 0.0F && b0 != 0.0F && (__float_as_uint(s0) & 0x7f800000U) == 0U) ||
                    (t1 != 0.0F && b1 != 0.0F && (__float_as_uint(s1) & 0x7f800000U) == 0U)) {
                    bad_sub = 1U;
                }
                float rl1 = a0 + a1;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) { rl1 += __shfl_xor_sync(qmask, rl1, off); }
                max_rl1 = fmaxf(max_rl1, rl1);
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                bmax    = fmaxf(bmax, __shfl_xor_sync(0xffffffffU, bmax, step));
                bmin    = fminf(bmin, __shfl_xor_sync(0xffffffffU, bmin, step));
                max_rl1 = fmaxf(max_rl1, __shfl_xor_sync(0xffffffffU, max_rl1, step));
                bad_inf |= __shfl_xor_sync(0xffffffffU, bad_inf, step);
                bad_sub |= __shfl_xor_sync(0xffffffffU, bad_sub, step);
            }
            const unsigned bad = bad_inf | (strict_sub ? bad_sub : 0U);
            float sc, inv;
            bool ok = false;
            pow2_norm_spread(bmax, bmin, sc, inv, ok);
            ok = ok && (bad == 0U) && (max_rl1 <= 16.0F);
            if (lane == 0) {
                control->solve_blk_inv[blk] = (bmax == 0.0F && bad == 0U) ? 0.0F : inv;
                if (!ok) { atomicOr(&hs.fp32_mask, 1U << blk); }
                if (bad != 0U) {
                    atomicOr(&hs.seq_flags, 4U);
                } else if (bad_sub != 0U) {
                    atomicOr(&hs.seq_flags, 8U);
                }
            }
            if (bmax == 0.0F && bad == 0U) {
                // Zero block skipped via solve_blk_inv == 0.0F.
            } else if (__builtin_expect(ok, true)) {
                auto* dst2 = reinterpret_cast<half2*>(control->solve_h[blk]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst2[i * 32 + lane] = __floats2half2_rn(sv0[i] * sc, sv1[i] * sc);
                }
            } else {
                auto* dstf = fb->solve_f[blk];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx2     = i * 32 + lane;
                    dstf[idx2 * 2 + 0] = sv0[i];
                    dstf[idx2 * 2 + 1] = sv1[i];
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            control->solve_fp32_mask = hs.fp32_mask;
            control->mqk_max         = __uint_as_float(hs.mqk_max_bits);
            control->qk_ok |= hs.seq_flags;
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: 8-Warp (4+4 Role-Split) BT=64 Recurrence (Direct & Pure-Device Ragged)
// ============================================================================
struct Recurrence64Shared {
    union {
        __align__(16) half k_h[kChunkSize64 * kStateDim];
        struct {
            __align__(16) float d_f[kChunkSize64][33];
            __align__(16) uint2 x_h[kChunkSize64][8];
        } p24;
    } s0;
    union {
        __align__(16) half q_h[kChunkSize64 * kStateDim];
        __align__(16) half kt_h[kStateDim * kChunkSize64];
    } s1;
    union {
        __align__(16) uint2 s_h[kStateDim][8];
        __align__(16) float r_f[kChunkSize64][33];
        __align__(16) uint2 ds_h[kChunkSize64][8];
    } s2;
    __align__(16) __nv_bfloat16 v_b[kChunkSize64][36];
    float prefix[kChunkSize64];
    float suffix[kChunkSize64];
    float key_prefix[kChunkSize64];
    float query_prefix[kChunkSize64];
    float wmax[8];
    float wmax2[8];
    float wmin[8];
    float wmin2[8];
    unsigned wflag[8];
    unsigned wflag2[8];
    float blk_sc[4];
    float blk_inv[4];
    unsigned blk_ok[4];
};

static_assert(sizeof(Recurrence64Shared) <= 48 * 1024, "Must fit <= 48 KiB for 2 CTAs/SM on V100");

struct Recurrence64SeqF64 {
    double state[kStateDim][32];
    double q[kStateDim];
    double k[kStateDim];
    double v[32];
    const __nv_bfloat16* q_ptr;
    const __nv_bfloat16* k_ptr;
    const __nv_bfloat16* v_ptr;
    const float* g_ptr;
    const float* beta_ptr;
    __nv_bfloat16* out_ptr;
    float scale;
    int tok_start;
    int tok_len;
    int qk_heads;
    int value_heads;
    int head;
    int qh;
    int v0;
};

union Recurrence64Union {
    Recurrence64Shared sm;
    Recurrence64SeqF64 seq;
};

static_assert(sizeof(Recurrence64Union) == sizeof(Recurrence64Shared),
              "Seq FP64 fallback must overlay inside Recurrence64Shared");
static_assert(sizeof(Recurrence64SeqF64) <= offsetof(Recurrence64Shared, v_b),
              "Seq FP64 fallback must not alias sm.v_b or warp reduction scratch");

template <bool Normalize>
__device__ __noinline__ void chunk64_seq_exact_f64(Recurrence64SeqF64* seq, int tid) {
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int v_col   = warp * 4 + (lane >> 3);
    const int k_base  = (lane & 7) * 16;
    const int start   = seq->tok_start;
    const int length  = seq->tok_len;
    const double dsc  = static_cast<double>(seq->scale);
    const unsigned gm = 0xffU << (lane & 24);
    const int qk_h    = seq->qk_heads;
    const int val_h   = seq->value_heads;
    const int head    = seq->head;
    const int qh      = seq->qh;
    const int v0      = seq->v0;

    for (int t = 0; t < length; ++t) {
        const int tok = start + t;
        if (tid < kStateDim) {
            const auto qk_off = (static_cast<std::int64_t>(tok) * qk_h + qh) * kStateDim + tid;
            seq->q[tid]       = static_cast<double>(__bfloat162float(seq->q_ptr[qk_off]));
            seq->k[tid]       = static_cast<double>(__bfloat162float(seq->k_ptr[qk_off]));
        } else if (tid < kStateDim + 32) {
            const int vc = tid - kStateDim;
            seq->v[vc]   = static_cast<double>(__bfloat162float(
                seq->v_ptr[(static_cast<std::int64_t>(tok) * val_h + head) * kStateDim + v0 + vc]));
        }
        __syncthreads();

        if constexpr (Normalize) {
            if (warp < 2) {
                double* vec = (warp == 0) ? seq->q : seq->k;
                double ss   = 0.0;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const double x = vec[lane + u * 32];
                    ss             = fma(x, x, ss);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) { ss += __shfl_xor_sync(0xffffffffU, ss, off); }
                const double inv = 1.0 / sqrt(ss + static_cast<double>(kNormEps));
#pragma unroll
                for (int u = 0; u < 4; ++u) { vec[lane + u * 32] *= inv; }
            }
            __syncthreads();
        }

        const auto gb_off = static_cast<std::int64_t>(tok) * val_h + head;
        const double dec  = exp(static_cast<double>(seq->g_ptr[gb_off]));
        const double bt   = static_cast<double>(seq->beta_ptr[gb_off]);

        double kv = 0.0;
        for (int i = 0; i < 16; ++i) {
            const int d          = k_base + i;
            const double sval    = seq->state[d][v_col] * dec;
            seq->state[d][v_col] = sval;
            kv                   = fma(seq->k[d], sval, kv);
        }
        kv += __shfl_xor_sync(gm, kv, 4, 8);
        kv += __shfl_xor_sync(gm, kv, 2, 8);
        kv += __shfl_xor_sync(gm, kv, 1, 8);

        const double delta = (seq->v[v_col] - kv) * bt;
        double oy          = 0.0;
        for (int i = 0; i < 16; ++i) {
            const int d          = k_base + i;
            const double sval    = fma(seq->k[d], delta, seq->state[d][v_col]);
            seq->state[d][v_col] = sval;
            oy                   = fma(seq->q[d], sval, oy);
        }
        oy += __shfl_xor_sync(gm, oy, 4, 8);
        oy += __shfl_xor_sync(gm, oy, 2, 8);
        oy += __shfl_xor_sync(gm, oy, 1, 8);

        if ((lane & 7) == 0) {
            seq->out_ptr[(static_cast<std::int64_t>(tok) * val_h + head) * kStateDim + v0 + v_col] =
                __float2bfloat16_rn(static_cast<float>(oy * dsc));
        }
        __syncthreads();
    }
}

template <bool FlagUnderflow = false>
__device__ __noinline__ float4 accumulate_subblock_row_cold_f64(
    const half* mat_h, const float* mat_f, float mat_inv, bool mat_is_fp32,
    const float (*x_f)[33], int cb, int r_off, int c_col, float4 cur) {
    double s0 = static_cast<double>(cur.x);
    double s1 = static_cast<double>(cur.y);
    double s4 = static_cast<double>(cur.z);
    double s5 = static_cast<double>(cur.w);
    for (int k = 0; k < 16; ++k) {
        const double mv =
            mat_is_fp32 ? static_cast<double>(__ldg(mat_f + r_off + k))
                        : static_cast<double>(__half2float(__ldg(mat_h + r_off + k))) *
                              static_cast<double>(mat_inv);
        const int br = cb * 16 + k;
        s0           = fma(mv, static_cast<double>(x_f[br][c_col + 0]), s0);
        s1           = fma(mv, static_cast<double>(x_f[br][c_col + 1]), s1);
        s4           = fma(mv, static_cast<double>(x_f[br][c_col + 4]), s4);
        s5           = fma(mv, static_cast<double>(x_f[br][c_col + 5]), s5);
    }
    const auto emit = [](double s) -> float {
        const float f = static_cast<float>(s);
        if constexpr (FlagUnderflow) {
            if (s != 0.0 && (__float_as_uint(f) & 0x7f800000U) == 0U) {
                return __int_as_float(0x7f800000);
            }
        }
        return f;
    };
    return make_float4(emit(s0), emit(s1), emit(s4), emit(s5));
}

template <bool Normalize>
__device__ __noinline__ double phase1_pref_cold_f64(
    const float* g_base, const __nv_bfloat16* qk_row, int value_heads, int count) {
    double g_pref = 0.0;
    for (int k = 0; k < count; ++k) {
        g_pref += static_cast<double>(g_base[static_cast<std::int64_t>(k) * value_heads]);
    }
    double mant = 1.0;
    if constexpr (Normalize) {
        if (qk_row != nullptr) {
            float ss = 0.0F;
            for (int d = 0; d < kStateDim; ++d) {
                const float v = __bfloat162float(qk_row[d]);
                ss            = fmaf(v, v, ss);
            }
            mant = static_cast<double>(mantissa_part(rsqrtf(ss + kNormEps)));
        }
    } else {
        (void)qk_row;
    }
    return exp(g_pref) * mant;
}

template <bool Normalize>
__device__ __noinline__ float4 phase1_row_cold_f64(
    const float* state_col, const __nv_bfloat16* qk_row, const float* g_base, int value_heads,
    int count) {
    double d0 = 0.0, d1 = 0.0, d4 = 0.0, d5 = 0.0;
    if (qk_row != nullptr) {
        const double rn = Normalize ? norm_inv_f64_row(qk_row) : 1.0;
        for (int k = 0; k < kStateDim; ++k) {
            const double av = static_cast<double>(__bfloat162float(qk_row[k])) * rn;
            d0              = fma(av, static_cast<double>(state_col[k * 32 + 0]), d0);
            d1              = fma(av, static_cast<double>(state_col[k * 32 + 1]), d1);
            d4              = fma(av, static_cast<double>(state_col[k * 32 + 4]), d4);
            d5              = fma(av, static_cast<double>(state_col[k * 32 + 5]), d5);
        }
    }
    double g_pref = 0.0;
    for (int k = 0; k < count; ++k) {
        g_pref += static_cast<double>(g_base[static_cast<std::int64_t>(k) * value_heads]);
    }
    const double pref = exp(g_pref);
    return make_float4(static_cast<float>(d0 * pref), static_cast<float>(d1 * pref),
                       static_cast<float>(d4 * pref), static_cast<float>(d5 * pref));
}

template <bool Normalize>
__device__ __noinline__ float4 phase4_row_cold_f64(
    const __nv_bfloat16* k_base, const float* d_col, const float* g_base, int qk_heads,
    int value_heads, int len_row, float4 st_old) {
    double u0             = 0.0, u1 = 0.0, u4 = 0.0, u5 = 0.0;
    const int row         = len_row & 255;
    const int len         = len_row >> 8;
    const auto tok_stride = static_cast<std::int64_t>(qk_heads) * kStateDim;
    double g_suf          = 0.0;
    for (int k = len - 1; k >= 0; --k) {
        const double sf = exp(g_suf);
        const auto* kp  = k_base + static_cast<std::int64_t>(k) * tok_stride;
        const double kn = Normalize ? norm_inv_f64_row(kp) : 1.0;
        const double kr = static_cast<double>(__bfloat162float(kp[row])) * kn;
        const float* dp = d_col + k * 33;
        u0              = fma(kr, static_cast<double>(dp[0]) * sf, u0);
        u1              = fma(kr, static_cast<double>(dp[1]) * sf, u1);
        u4              = fma(kr, static_cast<double>(dp[4]) * sf, u4);
        u5              = fma(kr, static_cast<double>(dp[5]) * sf, u5);
        g_suf += static_cast<double>(g_base[static_cast<std::int64_t>(k) * value_heads]);
    }
    const double dd = exp(g_suf);
    return make_float4(static_cast<float>(fma(static_cast<double>(st_old.x), dd, u0)),
                       static_cast<float>(fma(static_cast<double>(st_old.y), dd, u1)),
                       static_cast<float>(fma(static_cast<double>(st_old.z), dd, u4)),
                       static_cast<float>(fma(static_cast<double>(st_old.w), dd, u5)));
}

template <bool FlagUnderflow = false>
__device__ __forceinline__ void accumulate_subblock_8x32(
    float (&acc)[8], const half* mat_h, const float* mat_f, float mat_inv, bool mat_is_fp32,
    bool use_hmma, const uint2 (&x_h)[kChunkSize64][8], const float (&x_f)[kChunkSize64][33],
    int cb, int m_sub, float x_inv, int a_row, int c_row0, int c_row1, int c_col, int t,
    int b_col4) {
    if (__builtin_expect(use_hmma, true)) {
        const half* ap = mat_h + (m_sub * 8 + a_row) * 16;
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ap + 0));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ap + 8));
        const int br0  = cb * 16 + t;
        const uint2 b0 = x_h[br0 + 0][swiz_v32(br0 + 0, b_col4)];
        const uint2 b1 = x_h[br0 + 4][swiz_v32(br0 + 4, b_col4)];
        const uint2 b2 = x_h[br0 + 8][swiz_v32(br0 + 8, b_col4)];
        const uint2 b3 = x_h[br0 + 12][swiz_v32(br0 + 12, b_col4)];
        float sub[8]{};
        hmma_rr(sub, a0.x, a0.y, b0.x, b0.y);
        hmma_rr(sub, a0.z, a0.w, b1.x, b1.y);
        hmma_rr(sub, a1.x, a1.y, b2.x, b2.y);
        hmma_rr(sub, a1.z, a1.w, b3.x, b3.y);
        const Pow2Combined comb = combine_pow2_pair(mat_inv, x_inv);
        if (__builtin_expect(comb.fast, true)) {
            const float sc = comb.scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (FlagUnderflow) {
                    const float term = sub[i] * sc;
                    if (__builtin_expect(sub[i] != 0.0F && mat_inv != 0.0F && x_inv != 0.0F &&
                                             (__float_as_uint(term) & 0x7f800000U) == 0U,
                                         false)) {
                        acc[i] = __int_as_float(0x7f800000);
                    } else {
                        acc[i] += term;
                    }
                } else {
                    acc[i] = fmaf(sub[i], sc, acc[i]);
                }
            }
        } else {
            const double inv_prod = static_cast<double>(mat_inv) * static_cast<double>(x_inv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float term = static_cast<float>(static_cast<double>(sub[i]) * inv_prod);
                if constexpr (FlagUnderflow) {
                    if (sub[i] != 0.0F && mat_inv != 0.0F && x_inv != 0.0F &&
                        (__float_as_uint(term) & 0x7f800000U) == 0U) {
                        acc[i] = __int_as_float(0x7f800000);
                    } else {
                        acc[i] += term;
                    }
                } else {
                    acc[i] += term;
                }
            }
        }
    } else {
        const float4 r0 = accumulate_subblock_row_cold_f64<FlagUnderflow>(
            mat_h, mat_f, mat_inv, mat_is_fp32, x_f, cb, (m_sub * 8 + c_row0) * 16, c_col,
            make_float4(acc[0], acc[1], acc[4], acc[5]));
        const float4 r1 = accumulate_subblock_row_cold_f64<FlagUnderflow>(
            mat_h, mat_f, mat_inv, mat_is_fp32, x_f, cb, (m_sub * 8 + c_row1) * 16, c_col,
            make_float4(acc[2], acc[3], acc[6], acc[7]));
        acc[0] = r0.x;
        acc[1] = r0.y;
        acc[4] = r0.z;
        acc[5] = r0.w;
        acc[2] = r1.x;
        acc[3] = r1.y;
        acc[6] = r1.z;
        acc[7] = r1.w;
    }
}

template <class StateT, bool Normalize, bool Aligned, bool Ragged>
__global__ __launch_bounds__(256, 2) void recurrence64_kernel(
    const __grid_constant__ GdnKernelArgs args, const QkChunk64* __restrict__ qk_workspace,
    const ControlChunk64* __restrict__ ctrl_ws, const ControlFallback64* __restrict__ fb_ws,
    float* __restrict__ carry_base, int win_chunk_begin, int win_chunk_count, int win_idx,
    const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* ragged_header,
    const common::RaggedChunkEntry* ragged_entries) {
    constexpr int kDV     = 32;
    constexpr int stripes = kStateDim / kDV;

    int seg_idx   = 0;
    int seg_count = 1;
    if constexpr (Ragged) {
        if (win_chunk_begin >= ragged_header->total_chunks) { return; }
        const int n = ragged_header->num_chunked;
        const int first =
            (win_chunk_begin == 0) ? 0
                                   : find_ragged_chunk_index(ragged_entries, n, win_chunk_begin);
        seg_idx   = first + static_cast<int>(blockIdx.y);
        seg_count = min(n, first + win_chunk_count);
        if (seg_idx >= seg_count) { return; }
    } else {
        (void)cu_seqlens;
        (void)ragged_header;
        (void)ragged_entries;
    }

    __shared__ Recurrence64Union smu;
    auto& sm = smu.sm;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int h      = lane >> 4;
    const int t      = lane & 3;
    const int a_row  = t + 4 * h;
    const int c_row0 = (lane & 1) + 4 * h;
    const int c_row1 = c_row0 + 2;
    const int c_col  = qp * 8 + (lane & 2);
    const int b_col4 = 2 * qp + h;

    const int head        = static_cast<int>(blockIdx.x) / stripes;
    const int v0          = (static_cast<int>(blockIdx.x) % stripes) * kDV;
    const int qh          = head / (args.value_heads / args.qk_heads);
    const int w_k0        = warp * 32;
    const int w_out       = warp & 3;
    const int p_rb0       = w_out >> 1;
    const int p_rb1       = 3 - p_rb0;
    const int p_ms        = w_out & 1;

    const auto* q_ptr  = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_ptr  = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_ptr  = static_cast<const __nv_bfloat16*>(args.v);
    auto* out_ptr      = static_cast<__nv_bfloat16*>(args.out);
    const auto head_elems = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const auto slot_elems = static_cast<std::int64_t>(args.value_heads) * kStateDim * kStateDim;
    const int win_chunk_end = win_chunk_begin + win_chunk_count;

    for (int item = seg_idx; item < seg_count;
         item += (Ragged ? static_cast<int>(gridDim.y) : 1)) {
        int seg_id          = 0;
        int seg_token_begin = 0;
        int seg_len         = args.width;
        int seg_first_chunk = 0;
        int seg_end_chunk   = (args.width + kChunkSize64 - 1) / kChunkSize64;

        if constexpr (Ragged) {
            const auto entry = ragged_entries[item];
            seg_id           = entry.segment;
            seg_token_begin  = entry.token_begin;
            seg_len          = cu_seqlens[seg_id + 1] - seg_token_begin;
            seg_first_chunk  = entry.first_chunk;
            seg_end_chunk    = seg_first_chunk + entry.num_chunks;
        }

        const int c_begin = max(seg_first_chunk, win_chunk_begin);
        const int c_end   = min(seg_end_chunk, win_chunk_end);
        if (c_begin >= c_end) { continue; }
        const int num_chunks   = c_end - c_begin;
        const bool starts_here = (c_begin == seg_first_chunk);
        const bool ends_here   = (c_end == seg_end_chunk);
        const bool carry_in    = (!starts_here) && (carry_base != nullptr);
        const bool carry_out   = (!ends_here) && (carry_base != nullptr);

        // Role split: Warps 0..3 hold FP32 state[4][8]; Warps 4..7 hold balanced Q@S^T & emit output.
        float state[4][8];
        if (warp < 4) {
            const float* carry_in_ptr = nullptr;
            const StateT* ext_in_ptr  = nullptr;
            bool valid_src            = false;
            if (carry_in) {
                const int cslot = Ragged ? (win_idx & 1) : 0;
                carry_in_ptr    = carry_base + cslot * slot_elems + head_elems;
            } else if (starts_here) {
                if constexpr (Ragged) {
                    const std::int64_t soff = args.src_offsets[seg_id];
                    valid_src               = is_valid_state_offset(soff);
                    if (valid_src) {
                        ext_in_ptr = reinterpret_cast<const StateT*>(
                                         static_cast<const std::byte*>(args.state_in) + soff) +
                                     head_elems;
                    }
                } else {
                    valid_src = (args.state_in != nullptr);
                    if (valid_src) {
                        ext_in_ptr = static_cast<const StateT*>(args.state_in) + head_elems;
                    }
                }
            } else {
                valid_src = true;
                if constexpr (Ragged) {
                    ext_in_ptr = reinterpret_cast<const StateT*>(
                                     static_cast<const std::byte*>(args.state_out) +
                                     args.dst_offsets[seg_id]) +
                                 head_elems;
                } else {
                    ext_in_ptr = static_cast<const StateT*>(args.state_out) + head_elems;
                }
            }

            float ms     = 0.0F;
            float mns    = kMinInitVal;
            unsigned sbd = 0U;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0  = w_k0 + mi * 8 + c_row0;
                const int r1  = w_k0 + mi * 8 + c_row1;
                const auto ld = [&](int v_off, int k_row) -> float {
                    if (carry_in) {
                        return carry_in_ptr[static_cast<std::int64_t>(v0 + v_off) * kStateDim +
                                            k_row];
                    }
                    if (!valid_src) { return 0.0F; }
                    return common::load_state_scalar(
                        ext_in_ptr + static_cast<std::int64_t>(v0 + v_off) * kStateDim + k_row);
                };
                state[mi][0] = ld(c_col + 0, r0);
                state[mi][1] = ld(c_col + 1, r0);
                state[mi][2] = ld(c_col + 0, r1);
                state[mi][3] = ld(c_col + 1, r1);
                state[mi][4] = ld(c_col + 4, r0);
                state[mi][5] = ld(c_col + 5, r0);
                state[mi][6] = ld(c_col + 4, r1);
                state[mi][7] = ld(c_col + 5, r1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float av = fabsf(state[mi][i]);
                    ms             = fmaxf(ms, av);
                    if constexpr (!Normalize) {
                        if (av > 0.0F) { mns = fminf(mns, av); }
                    }
                    if (!isfinite(state[mi][i])) { sbd = 1U; }
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                ms = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                if constexpr (!Normalize) {
                    mns = fminf(mns, __shfl_xor_sync(0xffffffffU, mns, step));
                }
                sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
            }
            if (lane == 0) {
                sm.wmax[warp]  = ms;
                sm.wmin[warp]  = mns;
                sm.wflag[warp] = sbd;
            }
        }
        __syncthreads();

        for (int lc = 0; lc < num_chunks; ++lc) {
            const int wc       = (c_begin - win_chunk_begin) + lc;
            const int seg_tok0 = (c_begin - seg_first_chunk + lc) * kChunkSize64;
            const int c_tok0   = seg_token_begin + seg_tok0;
            const int c_len    = min(kChunkSize64, seg_len - seg_tok0);

            const auto h_idx = static_cast<std::int64_t>(head) * win_chunk_count + wc;
            const auto& qk   = qk_workspace[static_cast<std::int64_t>(qh) * win_chunk_count + wc];
            const auto& ct   = ctrl_ws[h_idx];
            const auto& fb   = fb_ws[h_idx];

            const std::uint32_t qk_ok_flags = ct.qk_ok;
            const float max_s_cur =
                fmaxf(fmaxf(sm.wmax[0], sm.wmax[1]), fmaxf(sm.wmax[2], sm.wmax[3]));
            const float q_inv_c = ct.q_inv;
            const float k_inv_c = ct.k_inv;
            bool need_seq       = ((qk_ok_flags & 4U) != 0U) ||
                            (max_s_cur > 0.0F &&
                             (((qk_ok_flags & 3U) != 3U && max_s_cur > 1.0F) ||
                              !isfinite(max_s_cur * q_inv_c) || max_s_cur * q_inv_c > 1.0e31F ||
                              !isfinite(max_s_cur * k_inv_c) || max_s_cur * k_inv_c > 1.0e31F));
            if (__builtin_expect(!need_seq, true)) {
                do {
                    if (tid < kChunkSize64) {
                        sm.prefix[tid]       = __ldg(ct.prefix + tid);
                        sm.suffix[tid]       = __ldg(ct.suffix + tid);
                        sm.key_prefix[tid]   = __ldg(ct.key_prefix + tid);
                        sm.query_prefix[tid] = __ldg(ct.query_prefix + tid);
                    }
                    const float inv_q = ct.q_inv;
                    const float inv_k = ct.k_inv;
                    const bool ok_q   = (qk_ok_flags & 1U) != 0U;
                    const bool ok_k   = (qk_ok_flags & 2U) != 0U;

                    float sc_s, inv_s;
                    bool ok_s = false;
                    {
                        const float max_s =
                            fmaxf(fmaxf(sm.wmax[0], sm.wmax[1]), fmaxf(sm.wmax[2], sm.wmax[3]));
                        const float min_s =
                            fminf(fminf(sm.wmin[0], sm.wmin[1]), fminf(sm.wmin[2], sm.wmin[3]));
                        const unsigned bad_s =
                            sm.wflag[0] | sm.wflag[1] | sm.wflag[2] | sm.wflag[3];
                        if constexpr (Normalize) {
                            pow2_norm(max_s, sc_s, inv_s, ok_s);
                        } else {
                            pow2_norm_spread(max_s, min_s, sc_s, inv_s, ok_s);
                        }
                        ok_s = ok_s && (bad_s == 0U);
                    }

                    const auto* q_src = reinterpret_cast<const uint4*>(qk.q_h);
                    const auto* k_src = reinterpret_cast<const uint4*>(qk.k_h);
                    auto* q_dst       = reinterpret_cast<uint4*>(sm.s1.q_h);
                    auto* k_dst       = reinterpret_cast<uint4*>(sm.s0.k_h);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int idx = tid + u * 256;
                        q_dst[idx]    = __ldg(q_src + idx);
                        k_dst[idx]    = __ldg(k_src + idx);
                    }

                    unsigned v_abs_max_u = 0U;
                    if constexpr (Aligned) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int idx = tid + u * 256;
                            const int r   = idx >> 3;
                            const int col = (idx & 7) << 2;
                            const uint2 vr =
                                (r < c_len)
                                    ? load_bf16x4<true>(
                                          v_ptr +
                                          (static_cast<std::int64_t>(c_tok0 + r) *
                                               args.value_heads +
                                           head) *
                                              kStateDim +
                                          v0 + col)
                                    : make_uint2(0U, 0U);
                            *reinterpret_cast<uint2*>(&sm.v_b[r][col]) = vr;
                            v_abs_max_u =
                                max(v_abs_max_u, max(vr.x & 0x7fffU, (vr.x >> 16) & 0x7fffU));
                            v_abs_max_u =
                                max(v_abs_max_u, max(vr.y & 0x7fffU, (vr.y >> 16) & 0x7fffU));
                        }
                    } else {
#pragma unroll 1
                        for (int u = 0; u < 2; ++u) {
                            const int idx = tid + u * 256;
                            const int r   = idx >> 3;
                            const int col = (idx & 7) << 2;
                            const uint2 vr =
                                (r < c_len)
                                    ? load_bf16x4<false>(
                                          v_ptr +
                                          (static_cast<std::int64_t>(c_tok0 + r) *
                                               args.value_heads +
                                           head) *
                                              kStateDim +
                                          v0 + col)
                                    : make_uint2(0U, 0U);
                            *reinterpret_cast<uint2*>(&sm.v_b[r][col]) = vr;
                            v_abs_max_u =
                                max(v_abs_max_u, max(vr.x & 0x7fffU, (vr.x >> 16) & 0x7fffU));
                            v_abs_max_u =
                                max(v_abs_max_u, max(vr.y & 0x7fffU, (vr.y >> 16) & 0x7fffU));
                        }
                    }

                    if (warp < 4) {
                        const int sub = (lane & 2) >> 1;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int r0 = w_k0 + mi * 8 + c_row0;
                            const int r1 = w_k0 + mi * 8 + c_row1;
                            reinterpret_cast<half2*>(&sm.s2.s_h[r0][swiz_v32(r0, qp * 2 + 0)])[sub] =
                                __floats2half2_rn(state[mi][0] * sc_s, state[mi][1] * sc_s);
                            reinterpret_cast<half2*>(&sm.s2.s_h[r1][swiz_v32(r1, qp * 2 + 0)])[sub] =
                                __floats2half2_rn(state[mi][2] * sc_s, state[mi][3] * sc_s);
                            reinterpret_cast<half2*>(&sm.s2.s_h[r0][swiz_v32(r0, qp * 2 + 1)])[sub] =
                                __floats2half2_rn(state[mi][4] * sc_s, state[mi][5] * sc_s);
                            reinterpret_cast<half2*>(&sm.s2.s_h[r1][swiz_v32(r1, qp * 2 + 1)])[sub] =
                                __floats2half2_rn(state[mi][6] * sc_s, state[mi][7] * sc_s);
                        }
                    }
                    if (__builtin_expect(
                            __syncthreads_or(((qk_ok_flags & 8U) != 0U) &&
                                             (max_s_cur > 4096.0F || !isfinite(max_s_cur) ||
                                              v_abs_max_u > 0x4580U)) != 0,
                            false)) {
                        need_seq = true;
                        break;
                    }

                    float acc_qh[2][8]{};
                    if (__builtin_expect(ok_q && ok_k && ok_s, true)) {
                        const bool is_q    = warp >= 4;
                        const half* a_base = is_q ? sm.s1.q_h : sm.s0.k_h;
                        const int r_a0     = (is_q ? (p_rb0 * 16 + p_ms * 8) : (warp * 16)) + a_row;
                        const int r_a1 = (is_q ? (p_rb1 * 16 + p_ms * 8) : (warp * 16 + 8)) + a_row;
                        const half* ap0 = a_base + r_a0 * kStateDim;
                        const half* ap1 = a_base + r_a1 * kStateDim;
#pragma unroll 2
                        for (int k = 0; k < kStateDim; k += 8) {
                            const uint4 a0 =
                                *reinterpret_cast<const uint4*>(ap0 + swiz_d128(r_a0, k));
                            const uint4 a1 =
                                *reinterpret_cast<const uint4*>(ap1 + swiz_d128(r_a1, k));
                            const int br0  = k + t;
                            const int br1  = k + 4 + t;
                            const uint2 b0 = sm.s2.s_h[br0][swiz_v32(br0, b_col4)];
                            const uint2 b1 = sm.s2.s_h[br1][swiz_v32(br1, b_col4)];
                            hmma_rr(acc_qh[0], a0.x, a0.y, b0.x, b0.y);
                            hmma_rr(acc_qh[1], a1.x, a1.y, b0.x, b0.y);
                            hmma_rr(acc_qh[0], a0.z, a0.w, b1.x, b1.y);
                            hmma_rr(acc_qh[1], a1.z, a1.w, b1.x, b1.y);
                        }
                        const float inv_a       = is_q ? inv_q : inv_k;
                        const Pow2Combined comb = combine_pow2_pair(inv_a, inv_s);
                        const float* pref_sm    = is_q ? sm.query_prefix : sm.key_prefix;
                        const bool pf_zero_ok   = Normalize && (max_s_cur <= 4096.0F);
                        const int rb0_p1        = is_q ? (p_rb0 * 16 + p_ms * 8) : (warp * 16);
                        const int rb1_p1        = is_q ? (p_rb1 * 16 + p_ms * 8) : (warp * 16 + 8);
                        const float pf00        = pref_sm[rb0_p1 + c_row0];
                        const float pf01        = pref_sm[rb0_p1 + c_row1];
                        const float pf10        = pref_sm[rb1_p1 + c_row0];
                        const float pf11        = pref_sm[rb1_p1 + c_row1];
                        const bool p1_fast = comb.fast && (pf00 <= 2.0F) && (pf01 <= 2.0F) &&
                                             (pf10 <= 2.0F) && (pf11 <= 2.0F) &&
                                             (pf00 > 0.0F || pf_zero_ok) &&
                                             (pf01 > 0.0F || pf_zero_ok) &&
                                             (pf10 > 0.0F || pf_zero_ok) &&
                                             (pf11 > 0.0F || pf_zero_ok);
                        if (__builtin_expect(p1_fast, true)) {
                            const float sc = comb.scale;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc_qh[0][i] = (acc_qh[0][i] * sc) * ((i & 2) ? pf01 : pf00);
                                acc_qh[1][i] = (acc_qh[1][i] * sc) * ((i & 2) ? pf11 : pf10);
                            }
                        } else {
                            const double inv_as =
                                static_cast<double>(inv_a) * static_cast<double>(inv_s);
                            const __nv_bfloat16* raw = is_q ? q_ptr : k_ptr;
                            const float* g_base =
                                args.g + static_cast<std::int64_t>(c_tok0) * args.value_heads + head;
#pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                const int r_base = (m == 0) ? rb0_p1 : rb1_p1;
                                const int r0     = r_base + c_row0;
                                const int r1     = r_base + c_row1;
                                const __nv_bfloat16* p0 =
                                    (r0 < c_len)
                                        ? raw + (static_cast<std::int64_t>(c_tok0 + r0) *
                                                     args.qk_heads +
                                                 qh) *
                                                    kStateDim
                                        : nullptr;
                                const __nv_bfloat16* p1 =
                                    (r1 < c_len)
                                        ? raw + (static_cast<std::int64_t>(c_tok0 + r1) *
                                                     args.qk_heads +
                                                 qh) *
                                                    kStateDim
                                        : nullptr;
                                const double s0 =
                                    inv_as * phase1_pref_cold_f64<Normalize>(
                                                 g_base, p0, args.value_heads, min(r0 + 1, c_len));
                                const double s1 =
                                    inv_as * phase1_pref_cold_f64<Normalize>(
                                                 g_base, p1, args.value_heads, min(r1 + 1, c_len));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float r0v = acc_qh[m][i];
                                    acc_qh[m][i]    = (r0v == 0.0F)
                                                          ? 0.0F
                                                          : static_cast<float>(
                                                                static_cast<double>(r0v) *
                                                                ((i & 2) ? s1 : s0));
                                }
                            }
                        }
                    } else {
                        auto* state_f = reinterpret_cast<float*>(sm.s1.q_h);
                        if (warp < 4) {
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int r0                 = w_k0 + mi * 8 + c_row0;
                                const int r1                 = w_k0 + mi * 8 + c_row1;
                                state_f[r0 * 32 + c_col + 0] = state[mi][0];
                                state_f[r0 * 32 + c_col + 1] = state[mi][1];
                                state_f[r1 * 32 + c_col + 0] = state[mi][2];
                                state_f[r1 * 32 + c_col + 1] = state[mi][3];
                                state_f[r0 * 32 + c_col + 4] = state[mi][4];
                                state_f[r0 * 32 + c_col + 5] = state[mi][5];
                                state_f[r1 * 32 + c_col + 4] = state[mi][6];
                                state_f[r1 * 32 + c_col + 5] = state[mi][7];
                            }
                        }
                        __syncthreads();
                        const bool is_q          = warp >= 4;
                        const __nv_bfloat16* raw = is_q ? q_ptr : k_ptr;
                        const float* g_base =
                            args.g + static_cast<std::int64_t>(c_tok0) * args.value_heads + head;
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            const int r_base = is_q ? ((m == 0 ? p_rb0 : p_rb1) * 16 + p_ms * 8)
                                                    : (warp * 16 + m * 8);
                            const int r0     = r_base + c_row0;
                            const int r1     = r_base + c_row1;
                            const __nv_bfloat16* p0 =
                                (r0 < c_len)
                                    ? raw +
                                          (static_cast<std::int64_t>(c_tok0 + r0) * args.qk_heads +
                                           qh) *
                                              kStateDim
                                    : nullptr;
                            const __nv_bfloat16* p1 =
                                (r1 < c_len)
                                    ? raw +
                                          (static_cast<std::int64_t>(c_tok0 + r1) * args.qk_heads +
                                           qh) *
                                              kStateDim
                                    : nullptr;
                            const float4 fv0 = phase1_row_cold_f64<Normalize>(
                                state_f + c_col, p0, g_base, args.value_heads, min(r0 + 1, c_len));
                            const float4 fv1 = phase1_row_cold_f64<Normalize>(
                                state_f + c_col, p1, g_base, args.value_heads, min(r1 + 1, c_len));
                            acc_qh[m][0] = fv0.x;
                            acc_qh[m][1] = fv0.y;
                            acc_qh[m][4] = fv0.z;
                            acc_qh[m][5] = fv0.w;
                            acc_qh[m][2] = fv1.x;
                            acc_qh[m][3] = fv1.y;
                            acc_qh[m][6] = fv1.z;
                            acc_qh[m][7] = fv1.w;
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int mt     = tid + u * 256;
                        const int tr     = (mt >> 5) << 2;
                        const int td     = (mt & 31) << 2;
                        const int k_base = td & ~7;
                        const int k_sub  = td & 4;
                        const uint2 r0   = *reinterpret_cast<const uint2*>(
                            sm.s0.k_h + (tr + 0) * kStateDim + (swiz_d128(tr + 0, k_base) | k_sub));
                        const uint2 r1 = *reinterpret_cast<const uint2*>(
                            sm.s0.k_h + (tr + 1) * kStateDim + (swiz_d128(tr + 1, k_base) | k_sub));
                        const uint2 r2 = *reinterpret_cast<const uint2*>(
                            sm.s0.k_h + (tr + 2) * kStateDim + (swiz_d128(tr + 2, k_base) | k_sub));
                        const uint2 r3 = *reinterpret_cast<const uint2*>(
                            sm.s0.k_h + (tr + 3) * kStateDim + (swiz_d128(tr + 3, k_base) | k_sub));
                        const unsigned c0_01 = __byte_perm(r0.x, r1.x, 0x5410);
                        const unsigned c0_23 = __byte_perm(r2.x, r3.x, 0x5410);
                        const unsigned c1_01 = __byte_perm(r0.x, r1.x, 0x7632);
                        const unsigned c1_23 = __byte_perm(r2.x, r3.x, 0x7632);
                        const unsigned c2_01 = __byte_perm(r0.y, r1.y, 0x5410);
                        const unsigned c2_23 = __byte_perm(r2.y, r3.y, 0x5410);
                        const unsigned c3_01 = __byte_perm(r0.y, r1.y, 0x7632);
                        const unsigned c3_23 = __byte_perm(r2.y, r3.y, 0x7632);
                        *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 0) * kChunkSize64 +
                                                  swiz_t64(td + 0, tr)) = make_uint2(c0_01, c0_23);
                        *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 1) * kChunkSize64 +
                                                  swiz_t64(td + 1, tr)) = make_uint2(c1_01, c1_23);
                        *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 2) * kChunkSize64 +
                                                  swiz_t64(td + 2, tr)) = make_uint2(c2_01, c2_23);
                        *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 3) * kChunkSize64 +
                                                  swiz_t64(td + 3, tr)) = make_uint2(c3_01, c3_23);
                    }

                    if (warp < 4) {
                        const int rb  = warp;
                        float rmax    = 0.0F;
                        float rmin    = kMinInitVal;
                        unsigned rbad = 0U;
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            const int r0 = rb * 16 + m * 8 + c_row0;
                            const int r1 = rb * 16 + m * 8 + c_row1;
                            const float2 v00 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r0][c_col]));
                            const float2 v04 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r0][c_col + 4]));
                            const float2 v10 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r1][c_col]));
                            const float2 v14 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r1][c_col + 4]));
                            const float rv[8]{v00.x - acc_qh[m][0], v00.y - acc_qh[m][1],
                                              v10.x - acc_qh[m][2], v10.y - acc_qh[m][3],
                                              v04.x - acc_qh[m][4], v04.y - acc_qh[m][5],
                                              v14.x - acc_qh[m][6], v14.y - acc_qh[m][7]};
                            sm.s2.r_f[r0][c_col + 0] = rv[0];
                            sm.s2.r_f[r0][c_col + 1] = rv[1];
                            sm.s2.r_f[r1][c_col + 0] = rv[2];
                            sm.s2.r_f[r1][c_col + 1] = rv[3];
                            sm.s2.r_f[r0][c_col + 4] = rv[4];
                            sm.s2.r_f[r0][c_col + 5] = rv[5];
                            sm.s2.r_f[r1][c_col + 4] = rv[6];
                            sm.s2.r_f[r1][c_col + 5] = rv[7];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float av = fabsf(rv[i]);
                                rmax           = fmaxf(rmax, av);
                                if constexpr (!Normalize) {
                                    if (av > 0.0F) { rmin = fminf(rmin, av); }
                                }
                                if (!isfinite(rv[i])) { rbad = 1U; }
                            }
                            if constexpr (Normalize) {
                                float rm = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])),
                                                 fmaxf(fabsf(rv[4]), fabsf(rv[5])));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 2));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 4));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 8));
                                if (rm > 0.0F) { rmin = fminf(rmin, rm); }
                                rm = fmaxf(fmaxf(fabsf(rv[2]), fabsf(rv[3])),
                                           fmaxf(fabsf(rv[6]), fabsf(rv[7])));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 2));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 4));
                                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 8));
                                if (rm > 0.0F) { rmin = fminf(rmin, rm); }
                            }
                        }
#pragma unroll
                        for (int step = 16; step > 0; step >>= 1) {
                            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffU, rmax, step));
                            rmin = fminf(rmin, __shfl_xor_sync(0xffffffffU, rmin, step));
                            rbad |= __shfl_xor_sync(0xffffffffU, rbad, step);
                        }
                        if (lane == 0) {
                            float sc, inv;
                            bool ok = false;
                            pow2_norm_spread(rmax, rmin, sc, inv, ok);
                            sm.blk_sc[rb]  = sc;
                            sm.blk_inv[rb] = inv;
                            sm.blk_ok[rb]  = (ok && rbad == 0U) ? 1U : 0U;
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int idx  = tid + u * 256;
                        const int r    = idx >> 3;
                        const int col4 = idx & 7;
                        const float sc = sm.blk_sc[r >> 4];
                        const half2 h0 = __floats2half2_rn(sm.s2.r_f[r][col4 * 4 + 0] * sc,
                                                           sm.s2.r_f[r][col4 * 4 + 1] * sc);
                        const half2 h1 = __floats2half2_rn(sm.s2.r_f[r][col4 * 4 + 2] * sc,
                                                           sm.s2.r_f[r][col4 * 4 + 3] * sc);
                        sm.s0.p24.x_h[r][swiz_v32(r, col4)] =
                            make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                                       *reinterpret_cast<const unsigned*>(&h1));
                    }
                    __syncthreads();

                    {
                        const int rb               = warp >> 1;
                        const int m_sub            = warp & 1;
                        float d_acc[8]{};
                        const std::uint32_t s_mask = ct.solve_fp32_mask;
                        for (int cb = 0; cb <= rb; ++cb) {
                            const int blk       = lower_block_id(rb, cb);
                            const float m_inv   = ct.solve_blk_inv[blk];
                            const bool fp32_blk = ((s_mask >> blk) & 1U) != 0U;
                            if (m_inv == 0.0F && !fp32_blk) { continue; }
                            const bool use_hmma = (!fp32_blk) && (sm.blk_ok[cb] != 0U);
                            accumulate_subblock_8x32<!Normalize>(
                                d_acc, ct.solve_h[blk], fb.solve_f[blk], m_inv, fp32_blk, use_hmma,
                                sm.s0.p24.x_h, sm.s2.r_f, cb, m_sub, sm.blk_inv[cb], a_row, c_row0,
                                c_row1, c_col, t, b_col4);
                        }
                        const int r0                 = warp * 8 + c_row0;
                        const int r1                 = warp * 8 + c_row1;
                        sm.s0.p24.d_f[r0][c_col + 0] = d_acc[0];
                        sm.s0.p24.d_f[r0][c_col + 1] = d_acc[1];
                        sm.s0.p24.d_f[r1][c_col + 0] = d_acc[2];
                        sm.s0.p24.d_f[r1][c_col + 1] = d_acc[3];
                        sm.s0.p24.d_f[r0][c_col + 4] = d_acc[4];
                        sm.s0.p24.d_f[r0][c_col + 5] = d_acc[5];
                        sm.s0.p24.d_f[r1][c_col + 4] = d_acc[6];
                        sm.s0.p24.d_f[r1][c_col + 5] = d_acc[7];

                        const float sf0 = sm.suffix[r0];
                        const float sf1 = sm.suffix[r1];
                        float mds = 0.0F, mnds = kMinInitVal, md = 0.0F, dmin = kMinInitVal;
                        unsigned dbad = 0U, dsbad = 0U;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float sf   = (i & 2) ? sf1 : sf0;
                            const float dv   = d_acc[i];
                            const float dsv  = dv * sf;
                            const float adv  = fabsf(dv);
                            const float adsv = fabsf(dsv);
                            md               = fmaxf(md, adv);
                            mds              = fmaxf(mds, adsv);
                            if constexpr (!Normalize) {
                                if (adv > 0.0F) { dmin = fminf(dmin, adv); }
                                if (adsv > 0.0F) { mnds = fminf(mnds, adsv); }
                            }
                            if (!isfinite(dv)) { dbad = 1U; }
                            if (!isfinite(dsv) ||
                                (!Normalize && dv != 0.0F && sf != 0.0F &&
                                 (__float_as_uint(dsv) & 0x7f800000U) == 0U)) {
                                dsbad = 1U;
                            }
                        }
                        if constexpr (Normalize) {
                            float dm = fmaxf(fmaxf(fabsf(d_acc[0]), fabsf(d_acc[1])),
                                             fmaxf(fabsf(d_acc[4]), fabsf(d_acc[5])));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 2));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 4));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 8));
                            if (dm > 0.0F) { dmin = fminf(dmin, dm); }
                            dm = fmaxf(fmaxf(fabsf(d_acc[2]), fabsf(d_acc[3])),
                                       fmaxf(fabsf(d_acc[6]), fabsf(d_acc[7])));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 2));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 4));
                            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffU, dm, 8));
                            if (dm > 0.0F) { dmin = fminf(dmin, dm); }
                        }
#pragma unroll
                        for (int step = 16; step > 0; step >>= 1) {
                            md   = fmaxf(md, __shfl_xor_sync(0xffffffffU, md, step));
                            dmin = fminf(dmin, __shfl_xor_sync(0xffffffffU, dmin, step));
                            mds  = fmaxf(mds, __shfl_xor_sync(0xffffffffU, mds, step));
                            if constexpr (!Normalize) {
                                mnds = fminf(mnds, __shfl_xor_sync(0xffffffffU, mnds, step));
                            }
                            dbad |= __shfl_xor_sync(0xffffffffU, dbad, step);
                            dsbad |= __shfl_xor_sync(0xffffffffU, dsbad, step);
                        }
                        if (lane == 0) {
                            sm.wmax[warp]   = mds;
                            sm.wmin[warp]   = mnds;
                            sm.wmax2[warp]  = md;
                            sm.wmin2[warp]  = dmin;
                            sm.wflag[warp]  = dbad;
                            sm.wflag2[warp] = dsbad;
                        }
                    }
                    __syncthreads();

                    float max_ds     = 0.0F;
                    float min_ds     = kMinInitVal;
                    float max_d_all  = 0.0F;
                    float min_d_all  = kMinInitVal;
                    unsigned bad_ds  = 0U;
                    unsigned bad_all = 0U;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        max_ds    = fmaxf(max_ds, sm.wmax[w]);
                        min_ds    = fminf(min_ds, sm.wmin[w]);
                        max_d_all = fmaxf(max_d_all, sm.wmax2[w]);
                        min_d_all = fminf(min_d_all, sm.wmin2[w]);
                        bad_all |= sm.wflag[w];
                        bad_ds |= sm.wflag2[w];
                    }
                    {
                        const float mqk_max = ct.mqk_max;
                        if (__builtin_expect(
                                bad_all != 0U || (max_d_all > 0.0F && mqk_max > 0.0F &&
                                                  (!isfinite(max_d_all * mqk_max) ||
                                                   max_d_all * mqk_max > 1.0e33F)),
                                false)) {
                            need_seq = true;
                            break;
                        }
                    }
                    float sc_ds, inv_ds;
                    bool ok_ds = false;
                    float sc_da, inv_da;
                    bool ok_da = false;
                    if constexpr (Normalize) {
                        pow2_norm(max_ds, sc_ds, inv_ds, ok_ds);
                        pow2_norm(max_d_all, sc_da, inv_da, ok_da);
                    } else {
                        pow2_norm_spread(max_ds, min_ds, sc_ds, inv_ds, ok_ds);
                        pow2_norm_spread(max_d_all, min_d_all, sc_da, inv_da, ok_da);
                    }
                    ok_ds = ok_ds && ok_da && (bad_ds == 0U);

                    if (tid < 4) {
                        float sc, inv;
                        bool ok = false;
                        pow2_norm_spread(fmaxf(sm.wmax2[2 * tid], sm.wmax2[2 * tid + 1]),
                                         fminf(sm.wmin2[2 * tid], sm.wmin2[2 * tid + 1]), sc, inv,
                                         ok);
                        sm.blk_sc[tid]  = sc;
                        sm.blk_inv[tid] = inv;
                        sm.blk_ok[tid] =
                            (ok && ((sm.wflag[2 * tid] | sm.wflag[2 * tid + 1]) == 0U)) ? 1U : 0U;
                    }
                    float dsc_u[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int b = (tid >> 7) + u * 2;
                        float sc, inv;
                        bool ok = false;
                        pow2_norm(fmaxf(sm.wmax2[2 * b], sm.wmax2[2 * b + 1]), sc, inv, ok);
                        dsc_u[u] = sc;
                    }

#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int idx        = tid + u * 256;
                        const int r          = idx >> 3;
                        const int col4       = idx & 7;
                        const int c4         = col4 * 4;
                        const float sf       = sm.suffix[r];
                        const float d0       = sm.s0.p24.d_f[r][c4 + 0];
                        const float d1       = sm.s0.p24.d_f[r][c4 + 1];
                        const float d2       = sm.s0.p24.d_f[r][c4 + 2];
                        const float d3       = sm.s0.p24.d_f[r][c4 + 3];
                        const half2 ds0      = __floats2half2_rn((d0 * sf) * sc_ds, (d1 * sf) * sc_ds);
                        const half2 ds1      = __floats2half2_rn((d2 * sf) * sc_ds, (d3 * sf) * sc_ds);
                        const int sw         = swiz_v32(r, col4);
                        sm.s2.ds_h[r][sw]    = make_uint2(*reinterpret_cast<const unsigned*>(&ds0),
                                                          *reinterpret_cast<const unsigned*>(&ds1));
                        const float dsc      = dsc_u[u];
                        const half2 dh0      = __floats2half2_rn(d0 * dsc, d1 * dsc);
                        const half2 dh1      = __floats2half2_rn(d2 * dsc, d3 * dsc);
                        sm.s0.p24.x_h[r][sw] = make_uint2(*reinterpret_cast<const unsigned*>(&dh0),
                                                          *reinterpret_cast<const unsigned*>(&dh1));
                    }
                    __syncthreads();

                    if (warp < 4) {
                        const float decay = sm.prefix[kChunkSize64 - 1];
                        float ms          = 0.0F;
                        float mns         = kMinInitVal;
                        unsigned sbd      = 0U;
                        if (__builtin_expect(ok_k && ok_ds, true)) {
                            float upd[4][8]{};
#pragma unroll 2
                            for (int k = 0; k < kChunkSize64; k += 8) {
                                const int br0  = k + t;
                                const int br1  = k + 4 + t;
                                const uint2 b0 = sm.s2.ds_h[br0][swiz_v32(br0, b_col4)];
                                const uint2 b1 = sm.s2.ds_h[br1][swiz_v32(br1, b_col4)];
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    const int kr   = w_k0 + mi * 8 + a_row;
                                    const uint4 a8 = *reinterpret_cast<const uint4*>(
                                        sm.s1.kt_h + kr * kChunkSize64 + swiz_t64(kr, k));
                                    hmma_rr(upd[mi], a8.x, a8.y, b0.x, b0.y);
                                    hmma_rr(upd[mi], a8.z, a8.w, b1.x, b1.y);
                                }
                            }
                            const Pow2Combined comb = combine_pow2_pair(inv_k, inv_ds);
                            const bool fast_decay =
                                (decay > 0.0F) || (ct.g_total <= -700.0) ||
                                (Normalize && max_s_cur <= 4096.0F);
                            if (__builtin_expect(fast_decay && comb.fast, true)) {
                                const float sc = comb.scale;
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sv = fmaf(state[mi][i], decay, upd[mi][i] * sc);
                                        state[mi][i]   = sv;
                                        const float av = fabsf(sv);
                                        ms             = fmaxf(ms, av);
                                        if constexpr (!Normalize) {
                                            if (av > 0.0F) { mns = fminf(mns, av); }
                                        }
                                        if (!isfinite(sv)) { sbd = 1U; }
                                    }
                                }
                            } else {
                                const double dec_d = (decay > 0.0F) ? static_cast<double>(decay)
                                                                    : exp_cold_f64(ct.g_total);
                                const double u_sc =
                                    static_cast<double>(inv_k) * static_cast<double>(inv_ds);
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sv = static_cast<float>(
                                            fma(static_cast<double>(state[mi][i]), dec_d,
                                                static_cast<double>(upd[mi][i]) * u_sc));
                                        state[mi][i]   = sv;
                                        const float av = fabsf(sv);
                                        ms             = fmaxf(ms, av);
                                        if constexpr (!Normalize) {
                                            if (av > 0.0F) { mns = fminf(mns, av); }
                                        }
                                        if (!isfinite(sv)) { sbd = 1U; }
                                    }
                                }
                            }
                        } else {
                            const auto track = [&](float& st, float sv) {
                                st             = sv;
                                const float av = fabsf(sv);
                                ms             = fmaxf(ms, av);
                                if constexpr (!Normalize) {
                                    if (av > 0.0F) { mns = fminf(mns, av); }
                                }
                                if (!isfinite(sv)) { sbd = 1U; }
                            };
                            const __nv_bfloat16* k_base =
                                k_ptr + (static_cast<std::int64_t>(c_tok0) * args.qk_heads + qh) *
                                            kStateDim;
                            const float* d_col  = &sm.s0.p24.d_f[0][c_col];
                            const float* g_base = args.g +
                                                  static_cast<std::int64_t>(c_tok0) *
                                                      args.value_heads +
                                                  head;
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int r0    = w_k0 + mi * 8 + c_row0;
                                const int r1    = w_k0 + mi * 8 + c_row1;
                                const float4 s0 = phase4_row_cold_f64<Normalize>(
                                    k_base, d_col, g_base, args.qk_heads, args.value_heads,
                                    (c_len << 8) | r0,
                                    make_float4(state[mi][0], state[mi][1], state[mi][4],
                                                state[mi][5]));
                                const float4 s1 = phase4_row_cold_f64<Normalize>(
                                    k_base, d_col, g_base, args.qk_heads, args.value_heads,
                                    (c_len << 8) | r1,
                                    make_float4(state[mi][2], state[mi][3], state[mi][6],
                                                state[mi][7]));
                                track(state[mi][0], s0.x);
                                track(state[mi][1], s0.y);
                                track(state[mi][4], s0.z);
                                track(state[mi][5], s0.w);
                                track(state[mi][2], s1.x);
                                track(state[mi][3], s1.y);
                                track(state[mi][6], s1.z);
                                track(state[mi][7], s1.w);
                            }
                        }
#pragma unroll
                        for (int step = 16; step > 0; step >>= 1) {
                            ms = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                            if constexpr (!Normalize) {
                                mns = fminf(mns, __shfl_xor_sync(0xffffffffU, mns, step));
                            }
                            sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
                        }
                        if (lane == 0) {
                            sm.wmax[warp]  = ms;
                            sm.wmin[warp]  = mns;
                            sm.wflag[warp] = sbd;
                        }
                    } else {
                        const std::uint32_t m_mask = ct.mqk_fp32_mask;
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            const int rb = (m == 0) ? p_rb0 : p_rb1;
                            float o_acc[8]{};
                            for (int cb = 0; cb <= rb; ++cb) {
                                const int blk       = lower_block_id(rb, cb);
                                const float m_inv   = ct.mqk_blk_inv[blk];
                                const bool fp32_blk = ((m_mask >> blk) & 1U) != 0U;
                                if (m_inv == 0.0F && !fp32_blk) { continue; }
                                const bool use_hmma = (!fp32_blk) && (sm.blk_ok[cb] != 0U);
                                accumulate_subblock_8x32(o_acc, ct.mqk_h[blk], fb.mqk_f[blk], m_inv,
                                                         fp32_blk, use_hmma, sm.s0.p24.x_h,
                                                         sm.s0.p24.d_f, cb, p_ms, sm.blk_inv[cb],
                                                         a_row, c_row0, c_row1, c_col, t, b_col4);
                            }
                            const int r0 = rb * 16 + p_ms * 8 + c_row0;
                            const int r1 = rb * 16 + p_ms * 8 + c_row1;
                            *reinterpret_cast<std::uint32_t*>(&sm.v_b[r0][c_col + 0]) =
                                common::pack_bf16x2((acc_qh[m][0] + o_acc[0]) * args.scale,
                                                    (acc_qh[m][1] + o_acc[1]) * args.scale);
                            *reinterpret_cast<std::uint32_t*>(&sm.v_b[r0][c_col + 4]) =
                                common::pack_bf16x2((acc_qh[m][4] + o_acc[4]) * args.scale,
                                                    (acc_qh[m][5] + o_acc[5]) * args.scale);
                            *reinterpret_cast<std::uint32_t*>(&sm.v_b[r1][c_col + 0]) =
                                common::pack_bf16x2((acc_qh[m][2] + o_acc[2]) * args.scale,
                                                    (acc_qh[m][3] + o_acc[3]) * args.scale);
                            *reinterpret_cast<std::uint32_t*>(&sm.v_b[r1][c_col + 4]) =
                                common::pack_bf16x2((acc_qh[m][6] + o_acc[6]) * args.scale,
                                                    (acc_qh[m][7] + o_acc[7]) * args.scale);
                        }
                    }
                    __syncthreads();

                    if constexpr (Aligned) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int idx = tid + u * 256;
                            const int r   = idx >> 3;
                            const int col = (idx & 7) << 2;
                            if (r < c_len) {
                                store_bf16x4<true>(
                                    out_ptr +
                                        (static_cast<std::int64_t>(c_tok0 + r) * args.value_heads +
                                         head) *
                                            kStateDim +
                                        v0 + col,
                                    *reinterpret_cast<const uint2*>(&sm.v_b[r][col]));
                            }
                        }
                    } else {
#pragma unroll 1
                        for (int u = 0; u < 2; ++u) {
                            const int idx = tid + u * 256;
                            const int r   = idx >> 3;
                            const int col = (idx & 7) << 2;
                            if (r < c_len) {
                                store_bf16x4<false>(
                                    out_ptr +
                                        (static_cast<std::int64_t>(c_tok0 + r) * args.value_heads +
                                         head) *
                                            kStateDim +
                                        v0 + col,
                                    *reinterpret_cast<const uint2*>(&sm.v_b[r][col]));
                            }
                        }
                    }
                } while (false);
            }
            if (__builtin_expect(need_seq, false)) {
                if (warp < 4) {
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0                 = w_k0 + mi * 8 + c_row0;
                        const int r1                 = w_k0 + mi * 8 + c_row1;
                        smu.seq.state[r0][c_col + 0] = static_cast<double>(state[mi][0]);
                        smu.seq.state[r0][c_col + 1] = static_cast<double>(state[mi][1]);
                        smu.seq.state[r1][c_col + 0] = static_cast<double>(state[mi][2]);
                        smu.seq.state[r1][c_col + 1] = static_cast<double>(state[mi][3]);
                        smu.seq.state[r0][c_col + 4] = static_cast<double>(state[mi][4]);
                        smu.seq.state[r0][c_col + 5] = static_cast<double>(state[mi][5]);
                        smu.seq.state[r1][c_col + 4] = static_cast<double>(state[mi][6]);
                        smu.seq.state[r1][c_col + 5] = static_cast<double>(state[mi][7]);
                    }
                }
                if (tid == 0) {
                    smu.seq.q_ptr       = q_ptr;
                    smu.seq.k_ptr       = k_ptr;
                    smu.seq.v_ptr       = v_ptr;
                    smu.seq.g_ptr       = args.g;
                    smu.seq.beta_ptr    = args.beta;
                    smu.seq.out_ptr     = out_ptr;
                    smu.seq.scale       = args.scale;
                    smu.seq.tok_start   = c_tok0;
                    smu.seq.tok_len     = c_len;
                    smu.seq.qk_heads    = args.qk_heads;
                    smu.seq.value_heads = args.value_heads;
                    smu.seq.head        = head;
                    smu.seq.qh          = qh;
                    smu.seq.v0          = v0;
                }
                __syncthreads();
                chunk64_seq_exact_f64<Normalize>(&smu.seq, tid);
                if (warp < 4) {
                    float ms = 0.0F, mns = kMinInitVal;
                    unsigned sbd = 0U;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0 = w_k0 + mi * 8 + c_row0;
                        const int r1 = w_k0 + mi * 8 + c_row1;
                        state[mi][0] = static_cast<float>(smu.seq.state[r0][c_col + 0]);
                        state[mi][1] = static_cast<float>(smu.seq.state[r0][c_col + 1]);
                        state[mi][2] = static_cast<float>(smu.seq.state[r1][c_col + 0]);
                        state[mi][3] = static_cast<float>(smu.seq.state[r1][c_col + 1]);
                        state[mi][4] = static_cast<float>(smu.seq.state[r0][c_col + 4]);
                        state[mi][5] = static_cast<float>(smu.seq.state[r0][c_col + 5]);
                        state[mi][6] = static_cast<float>(smu.seq.state[r1][c_col + 4]);
                        state[mi][7] = static_cast<float>(smu.seq.state[r1][c_col + 5]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float av = fabsf(state[mi][i]);
                            ms             = fmaxf(ms, av);
                            if (av > 0.0F) { mns = fminf(mns, av); }
                            if (!isfinite(state[mi][i])) { sbd = 1U; }
                        }
                    }
#pragma unroll
                    for (int step = 16; step > 0; step >>= 1) {
                        ms  = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                        mns = fminf(mns, __shfl_xor_sync(0xffffffffU, mns, step));
                        sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
                    }
                    if (lane == 0) {
                        sm.wmax[warp]  = ms;
                        sm.wmin[warp]  = mns;
                        sm.wflag[warp] = sbd;
                    }
                }
                __syncthreads();
            }
        }

        if (warp < 4) {
            float* carry_out_ptr = nullptr;
            StateT* ext_out_ptr  = nullptr;
            if (carry_out) {
                const int cslot = Ragged ? ((win_idx + 1) & 1) : 0;
                carry_out_ptr   = carry_base + cslot * slot_elems + head_elems;
            } else if constexpr (Ragged) {
                ext_out_ptr = reinterpret_cast<StateT*>(
                                  static_cast<std::byte*>(args.state_out) +
                                  args.dst_offsets[seg_id]) +
                              head_elems;
            } else {
                ext_out_ptr = static_cast<StateT*>(args.state_out) + head_elems;
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0  = w_k0 + mi * 8 + c_row0;
                const int r1  = w_k0 + mi * 8 + c_row1;
                const auto st = [&](int v_off, int k_row, float val) {
                    if (carry_out) {
                        carry_out_ptr[static_cast<std::int64_t>(v0 + v_off) * kStateDim + k_row] =
                            val;
                    } else {
                        common::store_state_scalar(
                            ext_out_ptr + static_cast<std::int64_t>(v0 + v_off) * kStateDim +
                                k_row,
                            val);
                    }
                };
                st(c_col + 0, r0, state[mi][0]);
                st(c_col + 1, r0, state[mi][1]);
                st(c_col + 0, r1, state[mi][2]);
                st(c_col + 1, r1, state[mi][3]);
                st(c_col + 4, r0, state[mi][4]);
                st(c_col + 5, r0, state[mi][5]);
                st(c_col + 4, r1, state[mi][6]);
                st(c_col + 5, r1, state[mi][7]);
            }
        }
        if constexpr (Ragged) { __syncthreads(); }
    }
}

template <auto Kernel>
void ensure_carveout_for_context(int dev) {
    static std::atomic<std::uint64_t> configured_mask{0};
    const auto bit = static_cast<unsigned>(dev) < 64U ? (std::uint64_t{1} << dev) : 0U;
    if (bit != 0U && (configured_mask.load(std::memory_order_acquire) & bit) != 0U) { return; }
    static std::mutex mu;
    const std::lock_guard lock(mu);
    if (bit != 0U && (configured_mask.load(std::memory_order_relaxed) & bit) != 0U) { return; }
    (void)cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (bit != 0U) { configured_mask.fetch_or(bit, std::memory_order_release); }
}

template <bool Ragged>
void launch_chunk64_impl(const GdnKernelArgs& args, const V100GdnWorkspacePlan& ws_plan,
                         MemorySpan scratch, const std::int32_t* cu_seqlens,
                         const common::RaggedChunkHeader* header,
                         const common::RaggedChunkEntry* entries, cudaStream_t stream) {
    auto* qk_ws   = reinterpret_cast<QkChunk64*>(ws_plan.qk_packets.bind(scratch).data);
    auto* ctrl_ws = reinterpret_cast<ControlChunk64*>(ws_plan.control_packets.bind(scratch).data);
    auto* fb_ws =
        reinterpret_cast<ControlFallback64*>(ws_plan.fallback_packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;

    const int total_chunks = ws_plan.max_chunks;
    const int rec_blocks   = args.value_heads * (kStateDim / 32);
    const unsigned seg_grid =
        Ragged ? static_cast<unsigned>(std::min({args.batch, ws_plan.window_chunks, 65535})) : 1U;
    const dim3 rec_grid(static_cast<unsigned>(rec_blocks), seg_grid);
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(args.q) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(args.k) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(args.v) & 7U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(args.out) & 7U) == 0U);

    const auto run_windows = [&]<bool Norm, bool Aln>() {
        ensure_carveout_for_context<prepare64_kernel<Norm, Aln, Ragged>>(scratch.device_id);
        if (args.state_dtype == DType::BF16) {
            ensure_carveout_for_context<recurrence64_kernel<__nv_bfloat16, Norm, Aln, Ragged>>(
                scratch.device_id);
        } else {
            ensure_carveout_for_context<recurrence64_kernel<float, Norm, Aln, Ragged>>(
                scratch.device_id);
        }
        int win_idx = 0;
        for (int chunk_off = 0; chunk_off < total_chunks;
             chunk_off += ws_plan.window_chunks, ++win_idx) {
            const int win_chunks = std::min(ws_plan.window_chunks, total_chunks - chunk_off);
            const int prep_grid  = args.qk_heads * win_chunks;
            prepare64_kernel<Norm, Aln, Ragged><<<prep_grid, 256, 0, stream>>>(
                args, qk_ws, ctrl_ws, fb_ws, chunk_off, win_chunks, cu_seqlens, header, entries);
            CUDA_CHECK(cudaGetLastError());

            if (args.state_dtype == DType::BF16) {
                recurrence64_kernel<__nv_bfloat16, Norm, Aln, Ragged>
                    <<<rec_grid, 256, 0, stream>>>(args, qk_ws, ctrl_ws, fb_ws, carry, chunk_off,
                                                   win_chunks, win_idx, cu_seqlens, header,
                                                   entries);
            } else {
                recurrence64_kernel<float, Norm, Aln, Ragged><<<rec_grid, 256, 0, stream>>>(
                    args, qk_ws, ctrl_ws, fb_ws, carry, chunk_off, win_chunks, win_idx, cu_seqlens,
                    header, entries);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (args.normalize_qk) {
        if (aligned) run_windows.template operator()<true, true>();
        else run_windows.template operator()<true, false>();
    } else {
        if (aligned) run_windows.template operator()<false, true>();
        else run_windows.template operator()<false, false>();
    }
}

} // namespace

void launch_gdn_chunk64_single(const GdnKernelArgs& args, const V100GdnWorkspacePlan& ws_plan,
                               MemorySpan scratch, cudaStream_t stream) {
    launch_chunk64_impl<false>(args, ws_plan, scratch, nullptr, nullptr, nullptr, stream);
}

void launch_gdn_chunk64_ragged(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                               const V100GdnWorkspacePlan& ws_plan, MemorySpan scratch,
                               cudaStream_t stream) {
    auto* header =
        reinterpret_cast<common::RaggedChunkHeader*>(ws_plan.ragged_header.bind(scratch).data);
    auto* short_segs =
        reinterpret_cast<std::int32_t*>(ws_plan.short_segments.bind(scratch).data);
    auto* entries =
        reinterpret_cast<common::RaggedChunkEntry*>(ws_plan.chunked_entries.bind(scratch).data);

    launch_build_ragged_chunk_index(cu_seqlens, args.batch, kV100GdnMinChunkTokens,
                                    kV100GdnChunkSize, header, short_segs, entries, stream);

    launch_gdn_recurrent_ragged_short(args, cu_seqlens, header, short_segs, args.batch, stream);

    launch_chunk64_impl<true>(args, ws_plan, scratch, cu_seqlens, header, entries, stream);
}

} // namespace ninfer::ops::v100::linear_attn
