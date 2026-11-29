#pragma once

#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/softmax_attention/kernels/context_query/group3.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace v100_group3 {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
__device__ __forceinline__ void mma_row_row(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                            unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ float row_max3(float v) {
    v = fmaxf(v, __shfl_xor_sync(kGroup3Mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kGroup3Mask, v, 4));
    return fmaxf(v, __shfl_xor_sync(kGroup3Mask, v, 8));
}

__device__ __forceinline__ float row_sum3(float v) {
    v += __shfl_xor_sync(kGroup3Mask, v, 2);
    v += __shfl_xor_sync(kGroup3Mask, v, 4);
    return v + __shfl_xor_sync(kGroup3Mask, v, 8);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(kGroup3Mask, v, d));
    return v;
}

struct Pow2Scale {
    float scale;
    float inv;
};

__device__ __forceinline__ Pow2Scale make_pow2_scale(float max_abs) {
    if (max_abs == 0.0f) return {1.0f, 0.0f};
    if (!isfinite(max_abs)) return {1.0f, 1.0f};
    const unsigned u = __float_as_uint(max_abs);
    if (u < 0x00800000u) return {0x1p120f, 0x1p-120f};
    const int exp   = int(u >> 23) - 127;
    const int shift = min(120, max(-120, 14 - exp));
    return {__uint_as_float(unsigned(shift + 127) << 23),
            __uint_as_float(unsigned(127 - shift) << 23)};
}

constexpr int kKeyBlock = 32;
constexpr int kQStride  = kGroup3D + 8;  // 136 halves
constexpr int kKStride  = kGroup3D + 8;  // 136 halves
constexpr int kVStride  = kGroup3D + 16; // 144 halves
constexpr int kPStride  = kKeyBlock + 8; // 40 halves

template <int QWarps>
struct alignas(16) Storage {
    half q_s[QWarps * 8 * kQStride];
    half k_s[kKeyBlock * kKStride];
    half v_s[kKeyBlock * kVStride];
    half p_s[QWarps * 8 * kPStride];
    float q_inv[QWarps * 8];
    float k_inv[kKeyBlock];
};

template <bool Aligned>
__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
    if constexpr (Aligned) {
        const uint2 raw = common::load_vec<uint2>(ptr);
        const float2 lo = common::bf16x2_bits_to_float2(raw.x);
        const float2 hi = common::bf16x2_bits_to_float2(raw.y);
        return {lo.x, lo.y, hi.x, hi.y};
    } else {
        return {__bfloat162float(ptr[0]), __bfloat162float(ptr[1]), __bfloat162float(ptr[2]),
                __bfloat162float(ptr[3])};
    }
}

} // namespace v100_group3

template <bool Paged, int QWarps, bool Aligned, bool Direct>
__launch_bounds__(QWarps * 32, QWarps <= 3 ? 2 : 1) __global__
void group3_volta_partial(const __grid_constant__ Group3Arguments a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    using namespace v100_group3;
    constexpr int D        = kGroup3D;
    constexpr int kThreads = QWarps * 32;
    const int kv_head      = int(blockIdx.x);
    const int split        = int(blockIdx.y);
    const int batch        = int(blockIdx.z);
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    const int width      = a.tokens;
    const int rows       = width * 3;
    const int batch_rows = width * kGroup3Heads;
    const int valid      = a.valid[batch];
    const int length     = valid > 0 ? group3_length(a, batch) : 0;

    if (valid <= 0 || valid > width || length < 0 || length > a.max_context) {
        if constexpr (Direct) {
            auto* out = a.output + std::int64_t(batch_rows) * D * batch;
            for (int unit = tid; unit < rows * (D / 8); unit += kThreads) {
                const int r = unit / (D / 8);
                const int d = (unit % (D / 8)) * 8;
                auto* dst   = out + ((r / 3) * kGroup3Heads + kv_head * 3 + r % 3) * D + d;
                if constexpr (Aligned) {
                    common::store_vec(dst, make_uint4(0u, 0u, 0u, 0u));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __float2bfloat16(0.0f);
                }
            }
        }
        return;
    }

    const int history       = Paged ? length : min(length, a.window_mask + 1);
    const int context_start = length - history;
    const int total_tiles   = group3_work_tiles<Paged, kKeyBlock>(a, length);
    const int active        = min(total_tiles, a.splits);
    if (split >= active) return;
    const int begin     = total_tiles * split / active;
    const int end       = total_tiles * (split + 1) / active;
    const int live_rows = valid * 3;

    const auto* q  = a.q + std::int64_t(batch_rows) * D * batch;
    const auto* qk = a.query_k + std::int64_t(width * kGroup3KVHeads) * D * batch;
    const auto* qv = a.query_v + std::int64_t(width * kGroup3KVHeads) * D * batch;
    const auto* ck = a.context_k;
    const auto* cv = a.context_v;
    const std::int64_t* table = nullptr;
    if (begin < total_tiles - 1) {
        if constexpr (Paged) {
            table = a.key_offsets + std::int64_t(a.record_extent) * a.table_rows[batch];
        } else {
            ck += a.key_offsets[batch] / 2 + std::int64_t(kv_head) * D * a.record_extent;
            cv += a.value_offsets[batch] / 2 + std::int64_t(kv_head) * D * a.record_extent;
        }
    }

    __shared__ Storage<QWarps> smem;

    // Stage Q (8 rows per warp, 4 elements per lane -> 128 dims) with power-of-two scaling.
    const int row0 = warp * 8;
    for (int rr = 0; rr < 8; ++rr) {
        const int row = row0 + rr;
        half* q_dst   = smem.q_s + row * kQStride;
        if (row < live_rows) {
            const auto* src = q + ((row / 3) * kGroup3Heads + kv_head * 3 + row % 3) * D + lane * 4;
            const float4 v  = load_bf16x4<Aligned>(src);
            const float lmax =
                fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            const auto qs = make_pow2_scale(warp_max_f32(lmax));
            if (lane == 0) smem.q_inv[row] = qs.inv;
            *reinterpret_cast<half2*>(q_dst + lane * 4) =
                __floats2half2_rn(v.x * qs.scale, v.y * qs.scale);
            *reinterpret_cast<half2*>(q_dst + lane * 4 + 2) =
                __floats2half2_rn(v.z * qs.scale, v.w * qs.scale);
        } else {
            if (lane == 0) smem.q_inv[row] = 0.0f;
            *reinterpret_cast<uint2*>(q_dst + lane * 4) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int b_sel    = qp * 4 + (lane & 3) + ((lane & 16) ? 16 : 0);
    const int c_sel    = qp * 4 + (((lane >> 1) & 1) << 1);
    const int c_row_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row_lo   = row0 + c_row_lo;
    const int row_hi   = row_lo + 2;
    const bool live_lo = row_lo < live_rows;
    const bool live_hi = row_hi < live_rows;
    const float q_inv_lo = smem.q_inv[row_lo];
    const float q_inv_hi = smem.q_inv[row_hi];

    const half* qrow = smem.q_s + (row0 + r) * kQStride;
    const half* krow = smem.k_s + b_sel * kKStride;
    const half* prow = smem.p_s + (row0 + r) * kPStride;
    const half* vcol = smem.v_s + (lane & 3) * kVStride + qp * 8 + ((lane & 16) ? 32 : 0);

    float o[4][8]{};
    float m_lo = -CUDART_INF_F, m_hi = -CUDART_INF_F;
    float l_lo = 0.0f, l_hi = 0.0f;
    const float log_scale = a.scale * kGroup3Log2E;

    for (int tile = begin; tile < end; ++tile) {
        const bool is_query = (tile == total_tiles - 1);
        const int start     = context_start + tile * kKeyBlock;
        const int key_count = is_query ? valid : min(kKeyBlock, length - start);

        std::int64_t page_base = 0;
        if constexpr (Paged) {
            if (!is_query) {
                page_base = (lane == 0 ? table[start >> 6] : 0);
                page_base =
                    __shfl_sync(kGroup3Mask, page_base, 0) / 2 + (kv_head * 64 + (start & 63)) * D;
            }
        }

        // Stage K (BF16 -> FP16 with per-key power-of-two scale) and V (FP16 / BF16 -> FP16).
        for (int j = warp; j < kKeyBlock; j += QWarps) {
            half* k_dst = smem.k_s + j * kKStride;
            half* v_dst = smem.v_s + j * kVStride;
            if (j < key_count) {
                float4 kv;
                if (is_query) {
                    const auto idx = (std::int64_t(j) * kGroup3KVHeads + kv_head) * D + lane * 4;
                    kv             = load_bf16x4<Aligned>(qk + idx);
                    const float4 vv = load_bf16x4<Aligned>(qv + idx);
                    *reinterpret_cast<half2*>(v_dst + lane * 4)     = __floats2half2_rn(vv.x, vv.y);
                    *reinterpret_cast<half2*>(v_dst + lane * 4 + 2) = __floats2half2_rn(vv.z, vv.w);
                } else {
                    const std::int64_t src =
                        Paged ? (page_base + std::int64_t(j) * D + lane * 4)
                              : (std::int64_t((start + j) & a.window_mask) * D + lane * 4);
                    kv = load_bf16x4<true>(ck + src);
                    *reinterpret_cast<uint2*>(v_dst + lane * 4) =
                        common::load_vec<uint2>(cv + src);
                }
                const float lmax =
                    fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
                const auto ks = make_pow2_scale(warp_max_f32(lmax));
                if (lane == 0) smem.k_inv[j] = ks.inv;
                *reinterpret_cast<half2*>(k_dst + lane * 4) =
                    __floats2half2_rn(kv.x * ks.scale, kv.y * ks.scale);
                *reinterpret_cast<half2*>(k_dst + lane * 4 + 2) =
                    __floats2half2_rn(kv.z * ks.scale, kv.w * ks.scale);
            } else {
                if (lane == 0) smem.k_inv[j] = 0.0f;
                *reinterpret_cast<uint2*>(k_dst + lane * 4) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(v_dst + lane * 4) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Q * K^T via Volta HMMA.884.
        float s[8]{};
        float s2[8]{};
#pragma unroll
        for (int kk = 0; kk < D / 8; ++kk) {
            const uint4 qa = *reinterpret_cast<const uint4*>(qrow + kk * 8);
            const uint4 kb = *reinterpret_cast<const uint4*>(krow + kk * 8);
            volta_qpn_mma(s, qa.x, qa.y, kb.x, kb.y);
            volta_qpn_mma(s2, qa.z, qa.w, kb.z, kb.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += s2[i];

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key_idx = c_sel + (i & 1) + ((i >> 2) << 4);
            const bool is_hi  = (i & 2) != 0;
            const bool live   = is_hi ? live_hi : live_lo;
            if (live && key_idx < key_count) {
                s[i] = s[i] * ((is_hi ? q_inv_hi : q_inv_lo) * smem.k_inv[key_idx]) * log_scale;
            } else {
                s[i] = -CUDART_INF_F;
            }
        }

        const float mx_lo    = row_max3(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
        const float mx_hi    = row_max3(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
        const float new_lo   = fmaxf(m_lo, mx_lo);
        const float new_hi   = fmaxf(m_hi, mx_hi);
        const float alpha_lo = group3_weight(m_lo, new_lo);
        const float alpha_hi = group3_weight(m_hi, new_hi);
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
        if (__any_sync(kGroup3Mask, alpha_lo != 1.0f || alpha_hi != 1.0f)) {
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
            }
        }
        m_lo = new_lo;
        m_hi = new_hi;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool is_hi = (i & 2) != 0;
            const float prob = group3_weight(s[i], is_hi ? m_hi : m_lo);
            s[i]             = prob;
            if (is_hi)
                l_hi += prob;
            else
                l_lo += prob;
        }

#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = row0 + ((i & 2) | c_row_lo);
            const int col = c_sel + ((i >> 2) << 4);
            *reinterpret_cast<half2*>(smem.p_s + row * kPStride + col) =
                __floats2half2_rn(s[i], s[i + 1]);
        }
        __syncwarp();

        uint4 pa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
#pragma unroll
        for (int ks = 0; ks < kKeyBlock / 4; ++ks) {
            const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
            const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
            const half* vrow  = vcol + ks * 4 * kVStride;
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const uint4 b = *reinterpret_cast<const uint4*>(vrow + cp * 64);
                mma_row_row(o[2 * cp], a0, a1, b.x, b.y);
                mma_row_row(o[2 * cp + 1], a0, a1, b.z, b.w);
            }
        }
        __syncthreads();
    }

    l_lo = row_sum3(l_lo);
    l_hi = row_sum3(l_hi);

    const auto output_row = [&](int row) {
        return std::int64_t(batch) * batch_rows + (row / 3) * kGroup3Heads + kv_head * 3 + row % 3;
    };

    if constexpr (!Direct) {
        if ((lane & 14) == 0) {
            if (live_lo) {
                const auto slot    = output_row(row_lo) * a.splits + split;
                a.maxima[slot]      = m_lo;
                a.normalizers[slot] = l_lo;
            }
            if (live_hi) {
                const auto slot    = output_row(row_hi) * a.splits + split;
                a.maxima[slot]      = m_hi;
                a.normalizers[slot] = l_hi;
            }
        }
    }

    constexpr float PartialScale = Direct ? 1.0f : 0.5f;
    const float inv_lo           = l_lo > 0.0f ? PartialScale / l_lo : 0.0f;
    const float inv_hi           = l_hi > 0.0f ? PartialScale / l_hi : 0.0f;

#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const bool is_hi = (i & 2) != 0;
        const int row    = is_hi ? row_hi : row_lo;
        const bool live  = is_hi ? live_hi : live_lo;
        const float inv  = is_hi ? inv_hi : inv_lo;
        if constexpr (Direct) {
            if (row >= rows) continue;
        } else {
            if (!live) continue;
        }
        const auto out_r = output_row(row);
        const auto slot  = Direct ? out_r : (out_r * a.splits + split);
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                            (((lane >> 1) & 1) << 1);
            const float x = live ? o[cb][i] * inv : 0.0f;
            const float y = live ? o[cb][i + 1] * inv : 0.0f;
            if constexpr (Direct) {
                auto* out = a.output + slot * D + col;
                if constexpr (Aligned) {
                    common::store_vec(out, common::pack_bf16x2(x, y));
                } else {
                    out[0] = __float2bfloat16(x);
                    out[1] = __float2bfloat16(y);
                }
            } else {
                common::store_vec(a.partial + slot * D + col, common::pack_f16x2(x, y));
            }
        }
    }
#endif
}

template <bool Paged, bool Aligned, bool Direct>
void launch_group3_volta_hmma(const Group3Arguments& args, int batch, int reduce_warps,
                              cudaStream_t stream) {
    const auto dispatch = [&]<int QWarps>() {
        const dim3 grid(kGroup3KVHeads, args.splits, batch);
        group3_volta_partial<Paged, QWarps, Aligned, Direct>
            <<<grid, QWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    };
    const int m = args.tokens * 3;
    if (m <= 8)
        dispatch.template operator()<1>();
    else if (m <= 16)
        dispatch.template operator()<2>();
    else if (m <= 24)
        dispatch.template operator()<3>();
    else if (m <= 32)
        dispatch.template operator()<4>();
    else if (m <= 40)
        dispatch.template operator()<5>();
    else
        dispatch.template operator()<6>();

    if constexpr (Direct) {
        group3_idle<<<1, 1, 0, stream>>>();
        CUDA_CHECK(cudaGetLastError());
    } else {
        const auto launch_red = [&]<int Warps>() {
            const dim3 grid((args.tokens * kGroup3Heads + Warps - 1) / Warps, 1, batch);
            group3_reduce<Paged, 32, Warps, Aligned><<<grid, Warps * 32, 0, stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        };
        if (reduce_warps == 1)
            launch_red.template operator()<1>();
        else if (reduce_warps == 2)
            launch_red.template operator()<2>();
        else
            launch_red.template operator()<4>();
    }
}

} // namespace ninfer::ops::detail
