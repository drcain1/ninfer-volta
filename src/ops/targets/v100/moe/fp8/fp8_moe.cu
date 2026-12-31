#include "targets/v100/moe/fp8/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::v100::moe {
namespace {

enum class Fp8Mode : int {
    Block128Bf16 = 0,
    Block128Fp32 = 1,
    Block64Bf16  = 2,
    RowBf16      = 3,
    Mxfp8        = 4,
};

[[nodiscard]] Fp8Mode classify_fp8_mode(QType qt) {
    switch (qt) {
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        return Fp8Mode::Block128Bf16;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        return Fp8Mode::Block128Fp32;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return Fp8Mode::Block64Bf16;
    case QType::FP8_E4M3FN_ROW_BF16:
        return Fp8Mode::RowBf16;
    case QType::MXFP8:
        return Fp8Mode::Mxfp8;
    default:
        throw std::invalid_argument("v100 fp8 moe: unsupported FP8 QType");
    }
}

template <class Fn>
void dispatch_fp8_mode(Fp8Mode mode, Fn&& fn) {
    switch (mode) {
    case Fp8Mode::Block128Bf16:
        fn.template operator()<Fp8Mode::Block128Bf16>();
        return;
    case Fp8Mode::Block128Fp32:
        fn.template operator()<Fp8Mode::Block128Fp32>();
        return;
    case Fp8Mode::Block64Bf16:
        fn.template operator()<Fp8Mode::Block64Bf16>();
        return;
    case Fp8Mode::RowBf16:
        fn.template operator()<Fp8Mode::RowBf16>();
        return;
    case Fp8Mode::Mxfp8:
        fn.template operator()<Fp8Mode::Mxfp8>();
        return;
    }
}

// Returns the FP8 weight scale for (row, k0) multiplied by 256.0F to undo decode_fp8_quad_scaled's 2^-8.
template <Fp8Mode Mode>
__device__ __forceinline__ float load_fp8_weight_scale_x256(const std::byte* scales, int row,
                                                            int k0, int k_dim) noexcept {
    if constexpr (Mode == Fp8Mode::Block128Bf16) {
        const int kb = (k_dim + 127) >> 7;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                   scales)[static_cast<std::int64_t>(row >> 7) * kb + (k0 >> 7)]) *
               256.0F;
    } else if constexpr (Mode == Fp8Mode::Block128Fp32) {
        const int kb = (k_dim + 127) >> 7;
        return reinterpret_cast<const float*>(
                   scales)[static_cast<std::int64_t>(row >> 7) * kb + (k0 >> 7)] *
               256.0F;
    } else if constexpr (Mode == Fp8Mode::Block64Bf16) {
        const int kb = (k_dim + 63) >> 6;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                   scales)[static_cast<std::int64_t>(row >> 6) * kb + (k0 >> 6)]) *
               256.0F;
    } else if constexpr (Mode == Fp8Mode::RowBf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[row]) * 256.0F;
    } else {
        const int grps = k_dim >> 5;
        const auto sb  = static_cast<std::uint8_t>(
            scales[static_cast<std::int64_t>(row) * grps + (k0 >> 5)]);
        return common::ue8m0_to_float(sb) * 256.0F;
    }
}

__device__ __forceinline__ float dot8_fp8_scaled(uint2 raw_codes, float scale_x256,
                                                 const float (&xv)[8], float acc) noexcept {
    half2 h0, h1, h2, h3;
    decode_fp8_quad_scaled(raw_codes.x, h0, h1);
    decode_fp8_quad_scaled(raw_codes.y, h2, h3);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    float s         = fmaf(f0.x, xv[0], 0.0F);
    s               = fmaf(f0.y, xv[1], s);
    s               = fmaf(f1.x, xv[2], s);
    s               = fmaf(f1.y, xv[3], s);
    s               = fmaf(f2.x, xv[4], s);
    s               = fmaf(f2.y, xv[5], s);
    s               = fmaf(f3.x, xv[6], s);
    s               = fmaf(f3.y, xv[7], s);
    return fmaf(scale_x256, s, acc);
}

// ============================================================================
// Small-T Direct-Route FP8 A16 Decode
// ============================================================================
template <Fp8Mode Mode, class Act>
__global__ __launch_bounds__(128, 8) void fp8_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || !validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = 0.0F; }
        return;
    }

    const std::int32_t urow = row + intermediate;
    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;
    const std::byte* gc_row = mat.codes + static_cast<std::int64_t>(row) * hidden;
    const std::byte* uc_row = mat.codes + static_cast<std::int64_t>(urow) * hidden;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (int k = lane * 8; k < hidden; k += 256) {
        const uint4 raw_x = common::load_vec<uint4>(xt + k);
        const float2 x0   = common::bf16x2_bits_to_float2(raw_x.x);
        const float2 x1   = common::bf16x2_bits_to_float2(raw_x.y);
        const float2 x2   = common::bf16x2_bits_to_float2(raw_x.z);
        const float2 x3   = common::bf16x2_bits_to_float2(raw_x.w);
        const float xv[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
        const uint2 gc    = streaming_load_u2(gc_row + k);
        const uint2 uc    = streaming_load_u2(uc_row + k);
        const float gs    = load_fp8_weight_scale_x256<Mode>(mat.scales, row, k, hidden);
        const float us    = load_fp8_weight_scale_x256<Mode>(mat.scales, urow, k, hidden);
        g_acc             = dot8_fp8_scaled(gc, gs, xv, g_acc);
        u_acc             = dot8_fp8_scaled(uc, us, xv, u_acc);
    }

    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(g_acc, u_acc); }
}

template <Fp8Mode Mode, int kWarps, int Rows>
__global__ __launch_bounds__(kWarps * 32, 3) void fp8_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (static_cast<int>(threadIdx.x) < Rows) {
            const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
            if (hr < hidden) {
                store_inactive(static_cast<std::int64_t>(t) * hidden + hr, residual, out, out_dtype,
                               epilogue);
            }
        }
        return;
    }

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int valid_rows = min(Rows, hidden - row0);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = 0.0F; }
    }

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt         = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff       = route_weights[a];
        const std::byte* c_row0 = mat.codes + static_cast<std::int64_t>(row0) * intermediate;

        float acc[Rows]{};
        for (int k = lane * 8; k < intermediate; k += 256) {
            const float4 m0   = common::load_vec<float4>(mt + k);
            const float4 m1   = common::load_vec<float4>(mt + k + 4);
            const float xv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < valid_rows) {
                    const uint2 wc =
                        streaming_load_u2(c_row0 + static_cast<std::int64_t>(r) * intermediate + k);
                    const float ws =
                        load_fp8_weight_scale_x256<Mode>(mat.scales, row0 + r, k, intermediate);
                    acc[r] = dot8_fp8_scaled(wc, ws, xv, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float dot = common::warp_reduce_sum(acc[r]);
            if (lane == 0) { s_partial[warp][r] += dot * coeff; }
        }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < Rows) {
        const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
        if (hr < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            store_epilogue_elem(static_cast<std::int64_t>(t) * hidden + hr, sum, shared_out,
                                shared_coeff, t, residual, out, out_dtype, epilogue);
        }
    }
}

// ============================================================================
// MXFP8 Input Quantizer (matches prepare_activation_packet & route_and_pack_tokens bit-identically)
// ============================================================================
__global__ void mxfp8_quantize_input_kernel(const __nv_bfloat16* __restrict__ x,
                                            std::int32_t tokens, std::int32_t hidden,
                                            DeviceValidity validity,
                                            std::uint8_t* __restrict__ out_codes,
                                            std::uint8_t* __restrict__ out_scales) {
    const int gpr            = hidden >> 5;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * gpr;
    const std::int64_t str   = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += str) {
        const auto t   = static_cast<std::int32_t>(idx / gpr);
        const auto g   = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * gpr);
        auto* code_dst = reinterpret_cast<uint4*>(out_codes + static_cast<std::int64_t>(t) * hidden +
                                                  (g << 5));
        if (validity.is_valid(t, tokens)) {
            const auto q    = common::quantize_mxfp8_k32(x + static_cast<std::int64_t>(t) * hidden +
                                                         (g << 5));
            code_dst[0]     = q.codes_lo;
            code_dst[1]     = q.codes_hi;
            out_scales[idx] = q.scale;
        } else {
            code_dst[0]     = make_uint4(0u, 0u, 0u, 0u);
            code_dst[1]     = make_uint4(0u, 0u, 0u, 0u);
            out_scales[idx] = 127u;
        }
    }
}

// ============================================================================
// Grouped Volta HMMA.884 K=32 Staging Helpers (uniform single scale per row & per token!)
// ============================================================================
template <Fp8Mode Mode, int Stride>
__device__ __forceinline__ void stage_fp8_w_64x32(
    const ResolvedExpertMatrix& mat, int row0_lo, int row0_hi, int lim_lo, int lim_hi, int k0,
    int k_dim, half (&sW)[64][Stride], float (&s_w_sc)[64], int tid) noexcept {
    // 256 threads = 64 rows x 4 threads/row (each thread loads 8 FP8 bytes -> 8 FP16 halfs)
    const int lr    = tid >> 2;
    const int sub   = tid & 3;
    const int c0    = sub * 8;
    const int gr    = (lr < 32) ? (row0_lo + lr) : (row0_hi + (lr - 32));
    const int limit = (lr < 32) ? lim_lo : lim_hi;
    if (gr < limit && k0 + c0 < k_dim) {
        const uint2 raw = common::load_vec<uint2>(
            mat.codes + static_cast<std::int64_t>(gr) * k_dim + k0 + c0);
        __align__(16) half2 h[4];
        decode_fp8_quad_scaled(raw.x, h[0], h[1]);
        decode_fp8_quad_scaled(raw.y, h[2], h[3]);
        *reinterpret_cast<uint4*>(&sW[lr][c0]) = *reinterpret_cast<const uint4*>(h);
        if (sub == 0) { s_w_sc[lr] = load_fp8_weight_scale_x256<Mode>(mat.scales, gr, k0, k_dim); }
    } else {
        *reinterpret_cast<uint4*>(&sW[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
        if (sub == 0) { s_w_sc[lr] = 0.0F; }
    }
}

template <int Stride>
__device__ __forceinline__ void stage_bf16_32x32_scaled(
    const __nv_bfloat16* __restrict__ src_row_ptr, bool live, int k0, int k_dim,
    half (&sX)[32][Stride], float (&s_x_inv)[32], int tid) noexcept {
    const int tok = tid >> 3; // 0..31
    const int sub = tid & 7;  // 0..7 -> 4 elements each = 32 elements
    const int c0  = sub * 4;

    float v[4]{};
    float mx = 0.0F;
    if (live && k0 + c0 < k_dim) {
        const uint2 raw = common::load_vec<uint2>(src_row_ptr + k0 + c0);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
    }
    if (!live || mx == 0.0F || !isfinite(mx)) {
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
        *reinterpret_cast<uint2*>(&sX[tok][c0]) = make_uint2(0u, 0u);
        return;
    }
    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
    const int shift       = max(-120, min(120, 8 - exp_max));
    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    if (sub == 0) { s_x_inv[tok] = inv_scale; }
    __align__(8) half2 h[2];
    h[0]                                    = __floats2half2_rn(v[0] * scale, v[1] * scale);
    h[1]                                    = __floats2half2_rn(v[2] * scale, v[3] * scale);
    *reinterpret_cast<uint2*>(&sX[tok][c0]) = *reinterpret_cast<const uint2*>(h);
}

template <int Stride>
__device__ __forceinline__ void stage_fp32_32x32_scaled(
    const float* __restrict__ src_row_ptr, bool live, int k0, int k_dim, half (&sX)[32][Stride],
    float (&s_x_inv)[32], int tid) noexcept {
    const int tok = tid >> 3;
    const int sub = tid & 7;
    const int c0  = sub * 4;

    float v[4]{};
    float mx = 0.0F;
    if (live && k0 + c0 < k_dim) {
        const float4 raw = common::load_vec<float4>(src_row_ptr + k0 + c0);
        v[0] = raw.x; v[1] = raw.y; v[2] = raw.z; v[3] = raw.w;
        mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
    }
    if (!live || mx == 0.0F || !isfinite(mx)) {
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
        *reinterpret_cast<uint2*>(&sX[tok][c0]) = make_uint2(0u, 0u);
        return;
    }
    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
    const int shift       = max(-120, min(120, 8 - exp_max));
    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    if (sub == 0) { s_x_inv[tok] = inv_scale; }
    __align__(8) half2 h[2];
    h[0]                                    = __floats2half2_rn(v[0] * scale, v[1] * scale);
    h[1]                                    = __floats2half2_rn(v[2] * scale, v[3] * scale);
    *reinterpret_cast<uint2*>(&sX[tok][c0]) = *reinterpret_cast<const uint2*>(h);
}

template <int Stride>
__device__ __forceinline__ void stage_fp8_a8_32x32(
    const std::uint8_t* __restrict__ in_codes, const void* __restrict__ in_scales,
    std::int32_t fp8_group_k, int src_tok, bool live, int k0, int k_dim, half (&sX)[32][Stride],
    float (&s_x_inv)[32], int tid) noexcept {
    const int tok = tid >> 3;
    const int sub = tid & 7;
    const int c0  = sub * 4;
    if (live && k0 + c0 < k_dim) {
        const unsigned raw = *reinterpret_cast<const unsigned*>(
            in_codes + static_cast<std::int64_t>(src_tok) * k_dim + k0 + c0);
        __align__(8) half2 h[2];
        decode_fp8_quad_scaled(raw, h[0], h[1]);
        *reinterpret_cast<uint2*>(&sX[tok][c0]) = *reinterpret_cast<const uint2*>(h);
        if (sub == 0) {
            float sc = 1.0F;
            if (fp8_group_k == 32) {
                const int gpr = k_dim >> 5;
                const auto sb = static_cast<const std::uint8_t*>(
                    in_scales)[static_cast<std::int64_t>(src_tok) * gpr + (k0 >> 5)];
                sc = common::ue8m0_to_float(sb);
            } else if (fp8_group_k < 0) {
                // Fp8BlockA8 ActivationPacket: block-major [K/128, T]
                const int stride_t = -fp8_group_k;
                sc = static_cast<const float*>(
                    in_scales)[static_cast<std::int64_t>(k0 >> 7) * stride_t + src_tok];
            } else if (fp8_group_k == 128) {
                // Fp8BlockA8 MoeTokenPacket: token-major [T, K/128]
                const int bpr = k_dim >> 7;
                sc = static_cast<const float*>(
                    in_scales)[static_cast<std::int64_t>(src_tok) * bpr + (k0 >> 7)];
            } else {
                // Fp8RowA8: per-token [T]
                sc = static_cast<const float*>(in_scales)[src_tok];
            }
            s_x_inv[tok] = sc * 256.0F;
        }
    } else {
        *reinterpret_cast<uint2*>(&sX[tok][c0]) = make_uint2(0u, 0u);
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
    }
}

// ============================================================================
// Grouped Volta HMMA.884 FP8/MXFP8 GateUp & Down (BK = 32)
// ============================================================================
template <Fp8Mode Mode, bool MidFp32, bool UseA8Input, class Act>
__global__ __launch_bounds__(256, 4) void fp8_grouped_gate_up_hmma_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint8_t* __restrict__ in_codes,
    const void* __restrict__ in_scales, std::int32_t fp8_group_k, ExpertMatrixDeviceView gu_bank,
    GroupedRoutingBuffers grp, Act act, void* __restrict__ mid_out, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM     = 64; // 32 gate + 32 up
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[32][kStride];
        } st;
        float out[32][kBM];
    } __shared__ smem;
    __shared__ float s_w_sc[kBM];
    __shared__ float s_x_inv[32];
    __shared__ std::int32_t s_tok[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (intermediate + 31) / 32;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r   = warp_n * 8 + r;
    const int x_tok = tid >> 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * 32;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gu_bank, expert);

        if (tid < 32) { s_tok[tid] = (tid < count) ? grp.sorted_tokens[p0 + tid] : -1; }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 32; idx += 256) {
                const int tl  = idx >> 5;
                const int rl  = idx & 31;
                const int row = row0 + rl;
                if (row < intermediate) {
                    const std::int64_t off = static_cast<std::int64_t>(p0 + tl) * intermediate + row;
                    if constexpr (MidFp32) {
                        static_cast<float*>(mid_out)[off] = 0.0F;
                    } else {
                        static_cast<__nv_bfloat16*>(mid_out)[off] = __float2bfloat16_rn(0.0F);
                    }
                }
            }
            __syncthreads();
            continue;
        }

        const int my_tok = s_tok[x_tok];
        const __nv_bfloat16* x_row_ptr =
            (!UseA8Input && my_tok >= 0) ? (x_bf16 + static_cast<std::int64_t>(my_tok) * hidden)
                                         : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < hidden; k0 += kBK) {
            stage_fp8_w_64x32<Mode>(mat, row0, row0 + intermediate, intermediate, 2 * intermediate,
                                    k0, hidden, smem.st.w, s_w_sc, tid);
            if constexpr (UseA8Input) {
                stage_fp8_a8_32x32(in_codes, in_scales, fp8_group_k, my_tok, my_tok >= 0, k0,
                                   hidden, smem.st.x, s_x_inv, tid);
            } else {
                stage_bf16_32x32_scaled(x_row_ptr, my_tok >= 0, k0, hidden, smem.st.x, s_x_inv,
                                        tid);
            }
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_sc[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local            = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local            = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        for (int idx = tid; idx < count * 32; idx += 256) {
            const int tl  = idx >> 5;
            const int rl  = idx & 31;
            const int row = row0 + rl;
            if (row < intermediate) {
                const float val        = act(smem.out[tl][rl], smem.out[tl][rl + 32]);
                const std::int64_t off = static_cast<std::int64_t>(p0 + tl) * intermediate + row;
                if constexpr (MidFp32) {
                    static_cast<float*>(mid_out)[off] = val;
                } else {
                    static_cast<__nv_bfloat16*>(mid_out)[off] = __float2bfloat16_rn(val);
                }
            }
        }
        __syncthreads();
    }
}

template <Fp8Mode Mode, bool MidFp32>
__global__ __launch_bounds__(256, 4) void fp8_grouped_down_hmma_kernel(
    const void* __restrict__ mid_in, ExpertMatrixDeviceView dn_bank, GroupedRoutingBuffers grp,
    float* __restrict__ routed_sum, std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[32][kStride];
    __shared__ float s_w_sc[kBM];
    __shared__ float s_x_inv[32];
    __shared__ std::int32_t s_tok[32];
    __shared__ float s_wt[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (hidden + kBM - 1) / kBM;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r   = warp_n * 8 + r;
    const int x_tok = tid >> 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * kBM;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);
        if (!mat.valid) { continue; }

        if (tid < 32) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
        }
        __syncthreads();

        const std::int64_t m_off = static_cast<std::int64_t>(p0 + x_tok) * intermediate;
        float c[8]{};
        for (int k0 = 0; k0 < intermediate; k0 += kBK) {
            stage_fp8_w_64x32<Mode>(mat, row0, row0 + 32, hidden, hidden, k0, intermediate, sW,
                                    s_w_sc, tid);
            if constexpr (MidFp32) {
                const float* mp = (x_tok < count) ? (static_cast<const float*>(mid_in) + m_off)
                                                  : nullptr;
                stage_fp32_32x32_scaled(mp, x_tok < count, k0, intermediate, sX, s_x_inv, tid);
            } else {
                const auto* mp =
                    (x_tok < count) ? (static_cast<const __nv_bfloat16*>(mid_in) + m_off) : nullptr;
                stage_bf16_32x32_scaled(mp, x_tok < count, k0, intermediate, sX, s_x_inv, tid);
            }
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_sc[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int row       = row0 + row_local;
            if (tok_local < count && row < hidden) {
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_tok[tok_local]) * hidden + row,
                          c[i] * s_wt[tok_local]);
            }
        }
        __syncthreads();
    }
}

} // namespace

void launch_fp8_routed_moe(const __nv_bfloat16* x_bf16, const PreQuantizedInput& preq,
                           std::int32_t tokens, const RoutedMoeSpec& spec,
                           const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                           const float* route_weights, DeviceSubset subset, DeviceValidity validity,
                           MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                           const float* shared_coeff, const void* residual, void* out,
                           DType out_dtype, MoeEpilogue epilogue, bool force_a16,
                           const Fp8MoeScratch& sc, cudaEvent_t shared_ready, cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const Fp8Mode gu_m   = classify_fp8_mode(spec.ffn.gate_up_qtype);
    const Fp8Mode dn_m   = classify_fp8_mode(spec.ffn.down_qtype);
    const bool is_mx     = (gu_m == Fp8Mode::Mxfp8);
    const bool has_preq_a8 =
        (preq.codes != nullptr && preq.scales != nullptr) &&
        (is_mx ? (preq.kind == common::kPktTagMxfp8A8)
               : (preq.kind == common::kPktTagFp8BlockA8 || preq.kind == common::kPktTagFp8RowA8));

    const bool use_direct = (x_bf16 != nullptr) && !has_preq_a8 &&
                            (tokens <= 2 || (force_a16 && tokens <= 8));
    if (use_direct) {
        const dim3 gu_grid(static_cast<unsigned>((I + 3) / 4), static_cast<unsigned>(spec.top_k),
                           static_cast<unsigned>(tokens));
        dispatch_fp8_mode(gu_m, [&]<Fp8Mode M>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                fp8_direct_gate_up_kernel<M><<<gu_grid, 128, 0, stream>>>(
                    x_bf16, bank.gate_up, route_ids, subset, validity, hit_counter, act,
                    sc.mid_fp32, H, I, tokens, spec.top_k);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        const dim3 dn_grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(tokens));
        dispatch_fp8_mode(dn_m, [&]<Fp8Mode M>() {
            fp8_direct_down_fused_kernel<M, 8, 4><<<dn_grid, 256, 0, stream>>>(
                sc.mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, spec.top_k);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kTileN = 32;
    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, kTileN, subset,
                        validity, hit_counter, sc.grp, stream);
    launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

    const std::uint8_t* a8_codes = nullptr;
    const void* a8_scales        = nullptr;
    std::int32_t a8_group_k      = 0;
    bool use_a8_input            = false;
    if (!force_a16 && has_preq_a8) {
        a8_codes     = preq.codes;
        a8_scales    = preq.scales;
        a8_group_k   = preq.fp8_group_k;
        use_a8_input = true;
    } else if (!force_a16 && is_mx && x_bf16 != nullptr) {
        // Quantize BF16 -> MXFP8 identically to ActivationPacket / MoeTokenPacket so all 3 match bit-tightly.
        const std::int64_t total_g = static_cast<std::int64_t>(tokens) * (H >> 5);
        const unsigned qblocks     = static_cast<unsigned>(
            std::min<std::int64_t>((total_g + 255) / 256, 4096));
        mxfp8_quantize_input_kernel<<<std::max(qblocks, 1U), 256, 0, stream>>>(
            x_bf16, tokens, H, validity, sc.in_codes, sc.in_scales);
        CUDA_CHECK(cudaGetLastError());
        a8_codes     = sc.in_codes;
        a8_scales    = sc.in_scales;
        a8_group_k   = 32;
        use_a8_input = true;
    }

    const std::int64_t max_jobs =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / kTileN + spec.experts + 16;
    const unsigned gu_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((I + 31) / 32), 2048));
    const unsigned dn_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((H + 63) / 64), 2048));

    void* mid_ptr = force_a16 ? static_cast<void*>(sc.mid_fp32) : static_cast<void*>(sc.mid_bf16);

    dispatch_fp8_mode(gu_m, [&]<Fp8Mode M>() {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            if (force_a16) {
                fp8_grouped_gate_up_hmma_kernel<M, true, false><<<gu_blocks, 256, 0, stream>>>(
                    x_bf16, nullptr, nullptr, 0, bank.gate_up, sc.grp, act, mid_ptr, H, I);
            } else if (use_a8_input) {
                fp8_grouped_gate_up_hmma_kernel<M, false, true><<<gu_blocks, 256, 0, stream>>>(
                    nullptr, a8_codes, a8_scales, a8_group_k, bank.gate_up, sc.grp, act, mid_ptr, H,
                    I);
            } else {
                fp8_grouped_gate_up_hmma_kernel<M, false, false><<<gu_blocks, 256, 0, stream>>>(
                    x_bf16, nullptr, nullptr, 0, bank.gate_up, sc.grp, act, mid_ptr, H, I);
            }
        });
    });
    CUDA_CHECK(cudaGetLastError());

    dispatch_fp8_mode(dn_m, [&]<Fp8Mode M>() {
        if (force_a16) {
            fp8_grouped_down_hmma_kernel<M, true><<<dn_blocks, 256, 0, stream>>>(
                mid_ptr, bank.down, sc.grp, sc.routed_sum, H, I);
        } else {
            fp8_grouped_down_hmma_kernel<M, false><<<dn_blocks, 256, 0, stream>>>(
                mid_ptr, bank.down, sc.grp, sc.routed_sum, H, I);
        }
    });
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, H, tokens, stream);
}

} // namespace ninfer::ops::v100::moe
