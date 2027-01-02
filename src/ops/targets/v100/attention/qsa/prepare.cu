#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/kv_codec.cuh"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/qsa/launch.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::ops::v100_attn {
namespace {

__device__ __forceinline__ int locate_ragged_seq_prep(const std::int32_t* cu_seqlens, int num_seqs,
                                                      int q) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= q) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ std::uint8_t*
resolve_index_page_mut(const QsaIndexTrackWriteDesc& desc, std::int32_t table_row,
                       std::uint32_t logical_page) {
    if (logical_page >= desc.max_pages) { return nullptr; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * static_cast<std::int64_t>(desc.max_pages) +
        logical_page;
    std::uint64_t off = context::kInvalidByteOffset;
    if (desc.host_direct) {
        off = static_cast<std::uint64_t>(
            __ldg(static_cast<const std::int64_t*>(desc.page_table) + idx));
    } else {
        const std::uint32_t raw = __ldg(static_cast<const std::uint32_t*>(desc.page_table) + idx);
        if (raw != context::PageOffset256::kInvalidRaw) {
            off = static_cast<std::uint64_t>(raw) << 8;
        }
    }
    if (off == context::kInvalidByteOffset) { return nullptr; }
    return desc.arena_base + off;
}

__device__ __forceinline__ std::int32_t
load_rope_coord(const QsaPrepareLaunchArgs& a, int b, int t, int q_flat, int axis) {
    const int ax = (a.rope_axes == 3) ? axis : 0;
    if (a.is_ragged) {
        return __ldg(a.rope_positions + static_cast<std::int64_t>(ax) * a.tokens + q_flat);
    }
    return __ldg(a.rope_positions +
                 (static_cast<std::int64_t>(b) * a.rope_axes + ax) * a.tokens + t);
}

struct QsaPrepareInvFreq {
    double inv[32];
};

__device__ __constant__ std::uint32_t kInvTwoPiWords[36] = {
    0x00000000U, 0x28be60dbU, 0x9391054aU, 0x7f09d5f4U,
    0x7d4d3770U, 0x36d8a566U, 0x4f10e410U, 0x7f9458eaU,
    0xf7aef158U, 0x6dc91b8eU, 0x909374b8U, 0x01924bbaU,
    0x82746487U, 0x3f877ac7U, 0x2c4a69cfU, 0xba208d7dU,
    0x4baed121U, 0x3a671c09U, 0xad17df90U, 0x4e64758eU,
    0x60d4ce7dU, 0x272117e2U, 0xef7e4a0eU, 0xc7fe25ffU,
    0xf7816603U, 0xfbcbc462U, 0xd6829b47U, 0xdb4d9fb3U,
    0xc9f2c26dU, 0xd3d18fd9U, 0xa797fa8bU, 0x5d49eeb1U,
    0xfaf97c5eU, 0xcf41ce7dU, 0xe294a4baU, 0x9afed7ecU,
};

__device__ __forceinline__ float2 mrope_sincos_from_freq(double freq, std::int32_t pos) {
    const double phase        = static_cast<double>(pos) * freq;
    constexpr double kInv2Pi  = 0.15915494309189533577;
    constexpr double kTwoPiHi = 6.283185307179586232;
    constexpr double kTwoPiLo = 2.449293598294706414e-16;
    double rem;
    if (__builtin_expect(fabs(phase) < 1.0e8, true)) {
        const double k = nearbyint(phase * kInv2Pi);
        rem            = fma(-k, kTwoPiLo, fma(-k, kTwoPiHi, phase));
    } else {
        if (!isfinite(phase)) {
            const float qnan = __uint_as_float(0x7fc00000U);
            return make_float2(qnan, qnan);
        }
        const std::uint64_t bits   = static_cast<std::uint64_t>(__double_as_longlong(fabs(phase)));
        const int exp2             = static_cast<int>((bits >> 52) & 0x7ffULL) - 1023;
        const std::uint64_t mant   = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
        const int bit_pos          = (exp2 - 52) + 32;
        const int w                = bit_pos >> 5;
        const int s                = bit_pos & 31;
        const std::uint64_t a0     = (static_cast<std::uint64_t>(kInvTwoPiWords[w]) << 32) |
                                     kInvTwoPiWords[w + 1];
        const std::uint64_t a1     = (static_cast<std::uint64_t>(kInvTwoPiWords[w + 2]) << 32) |
                                     kInvTwoPiWords[w + 3];
        const std::uint64_t a2     = static_cast<std::uint64_t>(kInvTwoPiWords[w + 4]) << 32;
        const std::uint64_t f_hi   = (s == 0) ? a0 : ((a0 << s) | (a1 >> (64 - s)));
        const std::uint64_t f_lo   = (s == 0) ? a1 : ((a1 << s) | (a2 >> (64 - s)));
        const std::uint64_t frac64 = mant * f_hi + __umul64hi(mant, f_lo);
        const double turns         = static_cast<double>(static_cast<std::int64_t>(frac64)) * 0x1p-64;
        rem                        = (phase < 0.0 ? -turns : turns) * kTwoPiHi;
    }
    float sn, cs;
    __sincosf(static_cast<float>(rem), &sn, &cs);
    return make_float2(sn, cs);
}

template <int D>
__device__ __forceinline__ float warp_rms_inv(float (&x)[D / 32], float eps) {
    constexpr int kN = D / 32;
    float sum        = 0.0F;
#pragma unroll
    for (int j = 0; j < kN; ++j) { sum = fmaf(x[j], x[j], sum); }
    sum = common::warp_sum(sum);
    if (!isfinite(sum)) {
        float sc = 0.0F;
#pragma unroll
        for (int j = 0; j < kN; ++j) { sc = fmaxf(sc, fabsf(x[j])); }
        sc = common::warp_max(sc);
        if (isfinite(sc) && sc > 0.0F) {
            const int exp        = static_cast<int>((__float_as_uint(sc) >> 23) & 0xffU);
            const int inv_exp    = max(1, 254 - exp);
            const float inv_pow2 = __uint_as_float(static_cast<std::uint32_t>(inv_exp) << 23);
            sum                  = 0.0F;
#pragma unroll
            for (int j = 0; j < kN; ++j) {
                x[j] *= inv_pow2;
                sum = fmaf(x[j], x[j], sum);
            }
            sum = common::warp_sum(sum);
            eps = (eps * inv_pow2) * inv_pow2;
        }
    }
    const float var   = sum * (1.0F / static_cast<float>(D));
    const float denom = var + eps;
    if (!isfinite(denom)) {
        return rsqrtf(var * 0.5F + eps * 0.5F) * 0.7071067811865475244F;
    }
    return rsqrtf(denom);
}

template <int D, bool Vec16>
__device__ __forceinline__ void
vector_norm_rotate(const __nv_bfloat16* input, const __nv_bfloat16* weight, float eps,
                   const float2* coeffs, int lane, float (&x)[D / 32]) {
    static_assert(D == 128 || D == 256);
    constexpr int kN = D / 32;
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            const uint4 a   = __ldg(reinterpret_cast<const uint4*>(input) + lane);
            const float2 f0 = common::bf16x2_bits_to_float2(a.x);
            const float2 f1 = common::bf16x2_bits_to_float2(a.y);
            const float2 f2 = common::bf16x2_bits_to_float2(a.z);
            const float2 f3 = common::bf16x2_bits_to_float2(a.w);
            x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
            x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
        } else {
            const uint2 a   = __ldg(reinterpret_cast<const uint2*>(input) + lane);
            const float2 f0 = common::bf16x2_bits_to_float2(a.x);
            const float2 f1 = common::bf16x2_bits_to_float2(a.y);
            x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { x[j] = __bfloat162float(__ldg(input + lane * kN + j)); }
    }

    float w[kN];
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(weight) + lane);
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            w[0] = w0.x; w[1] = w0.y; w[2] = w1.x; w[3] = w1.y;
            w[4] = w2.x; w[5] = w2.y; w[6] = w3.x; w[7] = w3.y;
        } else {
            const uint2 wv  = __ldg(reinterpret_cast<const uint2*>(weight) + lane);
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            w[0] = w0.x; w[1] = w0.y; w[2] = w1.x; w[3] = w1.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { w[j] = __bfloat162float(__ldg(weight + lane * kN + j)); }
    }

    const float inv = warp_rms_inv<D>(x, eps);
#pragma unroll
    for (int j = 0; j < kN; ++j) { x[j] = (x[j] * inv) * (1.0F + w[j]); }

#pragma unroll
    for (int j = 0; j < kN; ++j) {
        const float mate = __shfl_xor_sync(common::kFullWarpMask, x[j], 32 / kN);
        if (lane * kN < 64) {
            const float2 sc = coeffs[(lane * kN + j) & 31];
            x[j]            = x[j] * sc.y + (lane * kN < 32 ? -mate * sc.x : mate * sc.x);
        }
    }
}

template <int D, bool Vec16>
__device__ __forceinline__ void store_vector_head(const float (&x)[D / 32], __nv_bfloat16* output,
                                                  int lane) {
    constexpr int kN = D / 32;
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            common::store_vec(output + lane * 8,
                              make_uint4(common::pack_bf16x2(x[0], x[1]),
                                         common::pack_bf16x2(x[2], x[3]),
                                         common::pack_bf16x2(x[4], x[5]),
                                         common::pack_bf16x2(x[6], x[7])));
        } else {
            common::store_vec(output + lane * 4,
                              make_uint2(common::pack_bf16x2(x[0], x[1]),
                                         common::pack_bf16x2(x[2], x[3])));
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { output[lane * kN + j] = __float2bfloat16_rn(x[j]); }
    }
}

template <bool IsRagged, bool Vec16>
__device__ __forceinline__ void
prepare_pool_warp(const QsaPrepareLaunchArgs& a, const QsaPrepareInvFreq& freq_tbl, int seg,
                  int seq_start, int pos, int lane) {
    if ((pos & 3) != 3 || a.num_seqs <= 0) { return; }
    const int F0 = a.positions[seq_start];
    if (F0 < 0) { return; }

    const int g                = pos >> 2;
    const int p0               = pos - 3;
    const std::int64_t src_off = a.before.src_offsets[seg];
    const bool has_before = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));
    const __nv_bfloat16* before_raw =
        has_before ? reinterpret_cast<const __nv_bfloat16*>(a.before.arena_base + src_off +
                                                            a.before.raw_keys_off)
                   : nullptr;
    const std::int32_t* before_rope =
        has_before ? reinterpret_cast<const std::int32_t*>(a.before.arena_base + src_off +
                                                           a.before.first_rope_off)
                   : nullptr;
    const auto* proj_ik     = static_cast<const __nv_bfloat16*>(a.proj_index_key);
    const auto* ik_w        = static_cast<const __nv_bfloat16*>(a.index_key_norm);
    const int before_base   = F0 - (F0 & 3);
    const std::int32_t trow = a.table_rows[seg];

    const int ax = lane % 3;
    const std::int32_t rho_ax =
        (p0 < F0) ? (has_before ? __ldg(before_rope + ax) : 0)
                  : load_rope_coord(a, seg, p0 - F0, seq_start + (p0 - F0), ax);
    const float2 my_sc = mrope_sincos_from_freq(freq_tbl.inv[lane], rho_ax);

    const bool before_aligned8 = (reinterpret_cast<std::uintptr_t>(before_raw) & 7U) == 0U;
    float acc[4]{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p              = p0 + k;
        const __nv_bfloat16* src = nullptr;
        if (p < F0) {
            if (has_before) { src = before_raw + (p - before_base) * 128; }
        } else {
            src = proj_ik + (static_cast<std::int64_t>(seq_start) + (p - F0)) * 128;
        }
        if (src != nullptr) {
            if constexpr (Vec16) {
                if (p >= F0 || before_aligned8) {
                    const uint2 v   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                    const float2 f0 = common::bf16x2_bits_to_float2(v.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(v.y);
                    acc[0] += f0.x;
                    acc[1] += f0.y;
                    acc[2] += f1.x;
                    acc[3] += f1.y;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[j] += __bfloat162float(__ldg(src + lane * 4 + j));
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[j] += __bfloat162float(__ldg(src + lane * 4 + j)); }
            }
        }
    }

    const float2 r0 =
        common::bf16x2_bits_to_float2(common::pack_bf16x2(acc[0] * 0.25F, acc[1] * 0.25F));
    const float2 r1 =
        common::bf16x2_bits_to_float2(common::pack_bf16x2(acc[2] * 0.25F, acc[3] * 0.25F));
    float x[4] = {r0.x, r0.y, r1.x, r1.y};

    const float inv = warp_rms_inv<128>(x, a.rms_epsilon);
    if constexpr (Vec16) {
        const uint2 wv  = __ldg(reinterpret_cast<const uint2*>(ik_w) + lane);
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        x[0]            = (x[0] * inv) * (1.0F + w0.x);
        x[1]            = (x[1] * inv) * (1.0F + w0.y);
        x[2]            = (x[2] * inv) * (1.0F + w1.x);
        x[3]            = (x[3] * inv) * (1.0F + w1.y);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = (x[j] * inv) * (1.0F + __bfloat162float(__ldg(ik_w + lane * 4 + j)));
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float mate = __shfl_xor_sync(common::kFullWarpMask, x[j], 8);
        const int idx    = (lane * 4 + j) & 31;
        const float sc_x = __shfl_sync(common::kFullWarpMask, my_sc.x, idx);
        const float sc_y = __shfl_sync(common::kFullWarpMask, my_sc.y, idx);
        if (lane * 4 < 64) {
            x[j] = x[j] * sc_y + (lane * 4 < 32 ? -mate * sc_x : mate * sc_x);
        }
    }

    const std::uint32_t page_idx = static_cast<std::uint32_t>(g) >> 4;
    const std::uint32_t slot     = static_cast<std::uint32_t>(g) & 15U;
    std::uint8_t* pg             = resolve_index_page_mut(a.index_desc, trow, page_idx);
    if (pg != nullptr) {
        auto* dst = reinterpret_cast<__nv_bfloat16*>(pg + a.index_desc.key_data_off) +
                    static_cast<std::size_t>(slot) * 128;
        common::store_vec(dst + lane * 4, make_uint2(common::pack_bf16x2(x[0], x[1]),
                                                     common::pack_bf16x2(x[2], x[3])));
    }
}

template <int Warps, bool HasQueries, bool HasRecords, bool IsRagged, bool Fp8Only, bool Vec16>
__global__ __launch_bounds__(Warps * 32, 8) void qsa_prepare_role_kernel(
    const __grid_constant__ QsaPrepareLaunchArgs a,
    const __grid_constant__ QsaPrepareInvFreq freq_tbl, int q_base) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = static_cast<int>(blockIdx.x);
    const int q     = q_base + static_cast<int>(blockIdx.y);
    const int task  = group * Warps + warp;

    const int key_task = HasQueries ? (a.query_heads + kQsaIndexHeads) : 0;
    const int val_task = key_task + a.kv_heads;
    const int raw_task = val_task + a.kv_heads;
    if (group * Warps > raw_task) { return; }

    int seg       = 0;
    int t         = 0;
    int seq_start = 0;
    if constexpr (!IsRagged) {
        if (a.batch == 1) {
            seg       = 0;
            seq_start = 0;
            t         = q;
        } else {
            seg       = q / a.tokens;
            seq_start = seg * a.tokens;
            t         = q - seq_start;
        }
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) {
            if constexpr (HasQueries) {
                if (task < a.query_heads) {
                    const auto h = static_cast<std::int64_t>(q) * a.query_heads + task;
                    const float zeros[8]{};
                    store_vector_head<256, Vec16>(
                        zeros, static_cast<__nv_bfloat16*>(a.out_query) + h * 256, lane);
                } else if (task < key_task) {
                    const auto h =
                        static_cast<std::int64_t>(q) * kQsaIndexHeads + task - a.query_heads;
                    const float zeros[4]{};
                    store_vector_head<128, Vec16>(
                        zeros, static_cast<__nv_bfloat16*>(a.out_index_query) + h * 128, lane);
                }
            }
            return;
        }
    } else {
        seg       = locate_ragged_seq_prep(a.cu_seqlens, a.num_seqs, q);
        seq_start = a.cu_seqlens[seg];
        t         = q - seq_start;
    }

    const int pos = a.positions[q];
    if (pos < 0) { return; }

    __shared__ float2 coeff_s[32];
    if (group * Warps < val_task) {
        if (tid < 32) {
            const std::int32_t rho = load_rope_coord(a, seg, t, q, lane % 3);
            coeff_s[lane]          = mrope_sincos_from_freq(freq_tbl.inv[lane], rho);
        }
        __syncthreads();
    }

    const bool is_q = HasQueries && (task < a.query_heads);
    const bool is_k = (task >= key_task && task < val_task);
    const bool is_v = (task >= val_task && task < raw_task);

    if (is_q || is_k || is_v) {
        float x[8];
        if (is_q || is_k) {
            const int h            = is_q ? task : (task - key_task);
            const int n_heads      = is_q ? a.query_heads : a.kv_heads;
            const std::int64_t off = (static_cast<std::int64_t>(q) * n_heads + h) * 256;
            const auto* in_ptr     = static_cast<const __nv_bfloat16*>(
                                         is_q ? a.proj_query : a.proj_key) +
                                     off;
            const auto* wt_ptr =
                static_cast<const __nv_bfloat16*>(is_q ? a.query_norm : a.key_norm);
            vector_norm_rotate<256, Vec16>(in_ptr, wt_ptr, a.rms_epsilon, coeff_s, lane, x);
            if constexpr (HasQueries) {
                if (is_q) {
                    store_vector_head<256, Vec16>(
                        x, static_cast<__nv_bfloat16*>(a.out_query) + off, lane);
                    return;
                }
            }
            const uint4 packed = make_uint4(
                common::pack_bf16x2(x[0], x[1]), common::pack_bf16x2(x[2], x[3]),
                common::pack_bf16x2(x[4], x[5]), common::pack_bf16x2(x[6], x[7]));
            const float2 r0 = common::bf16x2_bits_to_float2(packed.x);
            const float2 r1 = common::bf16x2_bits_to_float2(packed.y);
            const float2 r2 = common::bf16x2_bits_to_float2(packed.z);
            const float2 r3 = common::bf16x2_bits_to_float2(packed.w);
            x[0] = r0.x; x[1] = r0.y; x[2] = r1.x; x[3] = r1.y;
            x[4] = r2.x; x[5] = r2.y; x[6] = r3.x; x[7] = r3.y;
        } else {
            const int h            = task - val_task;
            const std::int64_t off = (static_cast<std::int64_t>(q) * a.kv_heads + h) * 256;
            const auto* v_in       = static_cast<const __nv_bfloat16*>(a.proj_value) + off;
            if constexpr (Vec16) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(v_in) + lane);
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
                x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { x[j] = __bfloat162float(__ldg(v_in + lane * 8 + j)); }
            }
        }
        const int h                  = is_v ? (task - val_task) : (task - key_task);
        const std::int32_t table_row = a.table_rows[seg];
        const std::uint32_t page_idx = static_cast<std::uint32_t>(pos) >> a.main_desc.page_shift;
        const std::uint32_t tok_in_p = static_cast<std::uint32_t>(pos) & a.main_desc.page_mask;
        const std::uint64_t pg_off =
            resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
        if (pg_off != context::kInvalidByteOffset) {
            kv_write_plane_d256_regs_warp<Fp8Only>(
                x, a.main_desc.arena_base + pg_off,
                is_v ? a.main_desc.v_data_off : a.main_desc.k_data_off,
                is_v ? a.main_desc.v_scale_off : a.main_desc.k_scale_off,
                is_v ? a.v_quant : a.k_quant, is_v && a.v_is_f16,
                is_v ? a.hadamard_v : a.hadamard_k, h, tok_in_p, a.main_desc.block_tokens, lane);
        }
        return;
    }

    if constexpr (HasQueries) {
        if (task < key_task) {
            const int ih           = task - a.query_heads;
            const std::int64_t off = (static_cast<std::int64_t>(q) * kQsaIndexHeads + ih) * 128;
            const auto* iq_in      = static_cast<const __nv_bfloat16*>(a.proj_index_query) + off;
            auto* iq_out           = static_cast<__nv_bfloat16*>(a.out_index_query) + off;
            const auto* iq_w       = static_cast<const __nv_bfloat16*>(a.index_query_norm);
            float x[4];
            vector_norm_rotate<128, Vec16>(iq_in, iq_w, a.rms_epsilon, coeff_s, lane, x);
            store_vector_head<128, Vec16>(x, iq_out, lane);
            return;
        }
    }

    if (task == raw_task) {
        prepare_pool_warp<IsRagged, Vec16>(a, freq_tbl, seg, seq_start, pos, lane);
        if constexpr (HasRecords) {
            std::int64_t dst_col = q;
            if constexpr (!IsRagged) {
                const int off = (a.rec_offsets != nullptr) ? a.rec_offsets[seg] : 0;
                const int col = off + t;
                if (col < 0 || col >= a.record_cols) { return; }
                dst_col = static_cast<std::int64_t>(seg) * a.record_cols + col;
            }
            const auto* ik_src = static_cast<const __nv_bfloat16*>(a.proj_index_key) +
                                 static_cast<std::int64_t>(q) * 128;
            auto* rec_k = static_cast<__nv_bfloat16*>(a.rec_raw_keys) + dst_col * 128;
            if constexpr (Vec16) {
                common::store_vec(rec_k + lane * 4, common::load_vec<uint2>(ik_src + lane * 4));
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { rec_k[lane * 4 + j] = ik_src[lane * 4 + j]; }
            }
            if (lane < 3) {
                a.rec_rope_positions[dst_col * 3 + lane] = load_rope_coord(a, seg, t, q, lane);
            }
        }
    }
}

const QsaPrepareInvFreq& get_cached_inv_freq(float rope_theta) {
    thread_local float cached_theta = -1.0F;
    thread_local QsaPrepareInvFreq cached{};
    if (cached_theta != rope_theta) {
        const double theta = static_cast<double>(rope_theta);
        for (int i = 0; i < 32; ++i) {
            cached.inv[i] = std::pow(theta, -2.0 * static_cast<double>(i) / 64.0);
        }
        cached_theta = rope_theta;
    }
    return cached;
}

bool ptr_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

} // namespace

void launch_qsa_prepare(const QsaPrepareLaunchArgs& args, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }

    const QsaPrepareInvFreq& freq_tbl = get_cached_inv_freq(args.rope_theta);
    const bool fp8_only = (args.k_quant == context::KvQuantFormat::Fp8Group128Ue8m0 &&
                           args.v_quant == context::KvQuantFormat::Fp8Group128Ue8m0);
    const bool vec16 =
        ptr_aligned16(args.proj_key) && ptr_aligned16(args.proj_value) &&
        ptr_aligned16(args.key_norm) && ptr_aligned16(args.proj_index_key) &&
        ptr_aligned16(args.index_key_norm) &&
        (!args.has_records || ptr_aligned16(args.rec_raw_keys)) &&
        (!args.has_queries || (ptr_aligned16(args.proj_query) && ptr_aligned16(args.out_query) &&
                               ptr_aligned16(args.query_norm) &&
                               ptr_aligned16(args.proj_index_query) &&
                               ptr_aligned16(args.out_index_query) &&
                               ptr_aligned16(args.index_query_norm)));

    constexpr int kWarps  = 4;
    const int total_tasks = (args.has_queries ? (args.query_heads + kQsaIndexHeads) : 0) +
                            2 * args.kv_heads + 1;
    const int groups = (total_tasks + kWarps - 1) / kWarps;

    const auto dispatch_final = [&]<bool HasQ, bool HasRec, bool Rag, bool Fp8, bool V16>() {
        for (int q_base = 0; q_base < Q; q_base += 65535) {
            const int q_chunk = std::min(65535, Q - q_base);
            const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(q_chunk), 1U);
            qsa_prepare_role_kernel<kWarps, HasQ, HasRec, Rag, Fp8, V16>
                <<<grid, kWarps * 32, 0, stream>>>(args, freq_tbl, q_base);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto dispatch_v = [&]<bool HasQ, bool HasRec, bool Rag>() {
        if (fp8_only && vec16) {
            dispatch_final.template operator()<HasQ, HasRec, Rag, true, true>();
        } else if (vec16) {
            dispatch_final.template operator()<HasQ, HasRec, Rag, false, true>();
        } else {
            dispatch_final.template operator()<HasQ, HasRec, Rag, false, false>();
        }
    };
    if (args.has_queries) {
        if (args.has_records) {
            if (args.is_ragged) { dispatch_v.template operator()<true, true, true>(); }
            else { dispatch_v.template operator()<true, true, false>(); }
        } else {
            if (args.is_ragged) { dispatch_v.template operator()<true, false, true>(); }
            else { dispatch_v.template operator()<true, false, false>(); }
        }
    } else {
        if (args.has_records) {
            if (args.is_ragged) { dispatch_v.template operator()<false, true, true>(); }
            else { dispatch_v.template operator()<false, true, false>(); }
        } else {
            if (args.is_ragged) { dispatch_v.template operator()<false, false, true>(); }
            else { dispatch_v.template operator()<false, false, false>(); }
        }
    }
}

} // namespace ninfer::ops::v100_attn
