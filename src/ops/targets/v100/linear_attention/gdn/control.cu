#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/gdn/launch.h"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn {
namespace {

bool is_aligned16(const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

__global__ void gdn_control_kernel(const __nv_bfloat16* __restrict__ a,
                                   const __nv_bfloat16* __restrict__ b,
                                   const float* __restrict__ a_log,
                                   const float* __restrict__ dt_bias, float* __restrict__ g_out,
                                   float* __restrict__ beta_out, std::int32_t heads,
                                   std::int64_t total) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) { return; }
    const std::int32_t h = static_cast<std::int32_t>(idx % heads);
    const float av       = __bfloat162float(a[idx]);
    const float bv       = __bfloat162float(b[idx]);
    g_out[idx]           = -expf(a_log[h]) * common::softplus(av + dt_bias[h]);
    beta_out[idx]        = common::sigmoid(bv);
}

// ============================================================================
// 1A. Single-Launch Fused SIMT Norm + Control Projection (M <= 32, ANY H, K)
// ============================================================================
template <bool UnitOffset, int Tile, int Threads>
__global__ __launch_bounds__(Threads) void gdn_norm_control_simt_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ aw, const __nv_bfloat16* __restrict__ bw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ h_out, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, float eps,
    const __nv_bfloat16* res, __nv_bfloat16* __restrict__ res_out, bool vec8) {
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int head       = static_cast<int>(blockIdx.x);
    const int first      = static_cast<int>(blockIdx.y) * Tile;
    if (head >= heads || first >= tokens) { return; }

    const std::int64_t D64 = static_cast<std::int64_t>(hidden_dim);
    const auto* a_row      = aw + static_cast<std::int64_t>(head) * D64;
    const auto* b_row      = bw + static_cast<std::int64_t>(head) * D64;

    float aa[Tile]{}, bb[Tile]{}, ss[Tile]{};
    if (vec8) {
        for (int base = tid * 8; base < hidden_dim; base += Threads * 8) {
            const uint4 av     = common::load_vec<uint4>(a_row + base);
            const uint4 bv     = common::load_vec<uint4>(b_row + base);
            const uint4 nv     = common::load_vec<uint4>(nw + base);
            const unsigned* ap = reinterpret_cast<const unsigned*>(&av);
            const unsigned* bp = reinterpret_cast<const unsigned*>(&bv);
            const unsigned* np = reinterpret_cast<const unsigned*>(&nv);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t >= tokens) { continue; }
                const std::int64_t off = static_cast<std::int64_t>(first + t) * D64 + base;
                uint4 xv               = common::load_vec<uint4>(x + off);
                if (res != nullptr) {
                    const uint4 rv     = common::load_vec<uint4>(res + off);
                    unsigned* xw       = reinterpret_cast<unsigned*>(&xv);
                    const unsigned* rp = reinterpret_cast<const unsigned*>(&rv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 xf = common::bf16x2_bits_to_float2(xw[p]);
                        const float2 rf = common::bf16x2_bits_to_float2(rp[p]);
                        xw[p]           = common::pack_bf16x2(xf.x + rf.x, xf.y + rf.y);
                    }
                }
                const unsigned* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 a = common::bf16x2_bits_to_float2(ap[p]);
                    const float2 b = common::bf16x2_bits_to_float2(bp[p]);
                    const float2 n = common::bf16x2_bits_to_float2(np[p]);
                    const float2 v = common::bf16x2_bits_to_float2(xp[p]);
                    const float z0 = v.x * (UnitOffset ? (1.0F + n.x) : n.x);
                    const float z1 = v.y * (UnitOffset ? (1.0F + n.y) : n.y);
                    aa[t]          = fmaf(a.x, z0, aa[t]);
                    aa[t]          = fmaf(a.y, z1, aa[t]);
                    bb[t]          = fmaf(b.x, z0, bb[t]);
                    bb[t]          = fmaf(b.y, z1, bb[t]);
                    ss[t]          = fmaf(v.x, v.x, ss[t]);
                    ss[t]          = fmaf(v.y, v.y, ss[t]);
                }
            }
        }
    } else {
        for (int k = tid; k < hidden_dim; k += Threads) {
            const float a = __bfloat162float(a_row[k]);
            const float b = __bfloat162float(b_row[k]);
            const float n = __bfloat162float(nw[k]);
            const float s = UnitOffset ? (1.0F + n) : n;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t >= tokens) { continue; }
                const std::int64_t idx = static_cast<std::int64_t>(first + t) * D64 + k;
                float v                = __bfloat162float(x[idx]);
                if (res != nullptr) {
                    v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(res[idx])));
                }
                const float z = v * s;
                aa[t]         = fmaf(a, z, aa[t]);
                bb[t]         = fmaf(b, z, bb[t]);
                ss[t]         = fmaf(v, v, ss[t]);
            }
        }
    }

    __shared__ float partial[3][Tile][kWarps];
    __shared__ float inverse[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        aa[t] = common::warp_sum<32>(aa[t]);
        bb[t] = common::warp_sum<32>(bb[t]);
        ss[t] = common::warp_sum<32>(ss[t]);
        if (lane == 0) {
            partial[0][t][warp] = aa[t];
            partial[1][t][warp] = bb[t];
            partial[2][t][warp] = ss[t];
        }
    }
    __syncthreads();

    if (tid < Tile) {
        float a = 0.0F, b = 0.0F, s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            a += partial[0][tid][w];
            b += partial[1][tid][w];
            s += partial[2][tid][w];
        }
        const float inv = rsqrtf(s / static_cast<float>(hidden_dim) + eps);
        inverse[tid]    = inv;
        if (first + tid < tokens) {
            const std::int64_t i = static_cast<std::int64_t>(first + tid) * heads + head;
            g_out[i]             = -expf(a_log[head]) * common::softplus(a * inv + dt_bias[head]);
            beta_out[i]          = common::sigmoid(b * inv);
        }
    }
    __syncthreads();

    if ((hidden_dim & 1) == 0 && vec8) {
        const int total_pairs    = hidden_dim >> 1;
        const int pairs_per_head = (total_pairs + heads - 1) / heads;
        const int p_begin        = head * pairs_per_head;
        const int p_end          = min(total_pairs, p_begin + pairs_per_head);
        const auto* x2           = reinterpret_cast<const std::uint32_t*>(x);
        const auto* r2           = reinterpret_cast<const std::uint32_t*>(res);
        auto* ro2                = reinterpret_cast<std::uint32_t*>(res_out);
        const auto* nw2          = reinterpret_cast<const std::uint32_t*>(nw);
        auto* h2                 = reinterpret_cast<std::uint32_t*>(h_out);
        for (int pair = p_begin + tid; pair < p_end; pair += Threads) {
            const float2 n = common::bf16x2_bits_to_float2(nw2[pair]);
            const float s0 = UnitOffset ? (1.0F + n.x) : n.x;
            const float s1 = UnitOffset ? (1.0F + n.y) : n.y;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t < tokens) {
                    const std::int64_t i =
                        static_cast<std::int64_t>(first + t) * total_pairs + pair;
                    float2 v = common::bf16x2_bits_to_float2(x2[i]);
                    if (r2 != nullptr) {
                        const float2 rf      = common::bf16x2_bits_to_float2(r2[i]);
                        const std::uint32_t sb = common::pack_bf16x2(v.x + rf.x, v.y + rf.y);
                        if (ro2 != nullptr) { ro2[i] = sb; }
                        v = common::bf16x2_bits_to_float2(sb);
                    }
                    const float iv = inverse[t];
                    h2[i]          = common::pack_bf16x2(v.x * iv * s0, v.y * iv * s1);
                }
            }
        }
    } else {
        const int per_head = (hidden_dim + heads - 1) / heads;
        const int k_begin  = head * per_head;
        const int k_end    = min(hidden_dim, k_begin + per_head);
        for (int k = k_begin + tid; k < k_end; k += Threads) {
            const float n = __bfloat162float(nw[k]);
            const float s = UnitOffset ? (1.0F + n) : n;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t < tokens) {
                    const std::int64_t i = static_cast<std::int64_t>(first + t) * D64 + k;
                    float xv             = __bfloat162float(x[i]);
                    if (res != nullptr) {
                        const __nv_bfloat16 sum =
                            __float2bfloat16_rn(xv + __bfloat162float(res[i]));
                        if (res_out != nullptr) { res_out[i] = sum; }
                        xv = __bfloat162float(sum);
                    }
                    h_out[i] = __float2bfloat16_rn(xv * inverse[t] * s);
                }
            }
        }
    }
}

// ============================================================================
// 1B. Single-Launch Split-AB Tiled GEMV (M <= 32, zero workspace)
// ============================================================================
template <int ColTile, int Threads>
__global__ __launch_bounds__(Threads) void gdn_control_proj_gemv_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, bool vec8) {
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int cta_id     = static_cast<int>(blockIdx.x);
    if (cta_id >= 2 * heads) { return; }
    const bool is_b = (cta_id >= heads);
    const int head  = is_b ? (cta_id - heads) : cta_id;
    const int t0    = static_cast<int>(blockIdx.y) * ColTile;
    const int ncols = min(ColTile, tokens - t0);
    if (ncols <= 0) { return; }

    const auto* wrow = (is_b ? b_weight : a_weight) + static_cast<std::int64_t>(head) * hidden_dim;
    float acc[ColTile]{};

    if (vec8) {
        const int num_vecs = hidden_dim >> 3;
        for (int v = tid; v < num_vecs; v += Threads) {
            const int k        = v << 3;
            const uint4 wv     = common::load_vec<uint4>(wrow + k);
            const unsigned* wp = reinterpret_cast<const unsigned*>(&wv);
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    const uint4 xv = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(t0 + c) * hidden_dim + k);
                    const unsigned* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 wf = common::bf16x2_bits_to_float2(wp[p]);
                        const float2 xf = common::bf16x2_bits_to_float2(xp[p]);
                        acc[c]          = fmaf(wf.x, xf.x, acc[c]);
                        acc[c]          = fmaf(wf.y, xf.y, acc[c]);
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < hidden_dim; k += Threads) {
            const float wv = __bfloat162float(wrow[k]);
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    const float xv =
                        __bfloat162float(x[static_cast<std::int64_t>(t0 + c) * hidden_dim + k]);
                    acc[c] = fmaf(wv, xv, acc[c]);
                }
            }
        }
    }

    __shared__ float sm_acc[ColTile][kWarps];
#pragma unroll
    for (int c = 0; c < ColTile; ++c) {
        acc[c] = common::warp_sum<32>(acc[c]);
        if (lane == 0) { sm_acc[c][warp] = acc[c]; }
    }
    __syncthreads();

    if (tid < ncols) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { sum += sm_acc[tid][w]; }
        const std::int64_t idx = static_cast<std::int64_t>(t0 + tid) * heads + head;
        if (is_b) {
            beta_out[idx] = common::sigmoid(sum);
        } else {
            g_out[idx] = -expf(a_log[head]) * common::softplus(sum + dt_bias[head]);
        }
    }
}

// ============================================================================
// 2. Single-Pass Register-Cached RMSNorm (K <= 8192) + optional residual & zero-ctrl
// ============================================================================
template <bool UnitOffset, bool ZeroCtrl>
__global__ __launch_bounds__(256, 4) void gdn_rmsnorm_large_m_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ h_out, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, float eps,
    const __nv_bfloat16* residual, __nv_bfloat16* residual_out, bool fast_cached) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int tok          = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }

    if constexpr (ZeroCtrl) {
        const std::int64_t row_off = static_cast<std::int64_t>(tok) * heads;
        for (int h = tid; h < heads; h += kThreads) {
            g_out[row_off + h]    = 0.0F;
            beta_out[row_off + h] = 0.0F;
        }
    } else {
        (void)g_out;
        (void)beta_out;
        (void)heads;
    }

    const std::int64_t D64 = static_cast<std::int64_t>(hidden_dim);
    const auto* x_row      = x + static_cast<std::int64_t>(tok) * D64;
    const auto* res_row    = residual ? (residual + static_cast<std::int64_t>(tok) * D64) : nullptr;
    auto* res_out_row =
        residual_out ? (residual_out + static_cast<std::int64_t>(tok) * D64) : nullptr;
    auto* h_row = h_out + static_cast<std::int64_t>(tok) * D64;

    __shared__ float sm_red[kWarps];
    __shared__ float sm_inv;

    if (fast_cached) {
        uint4 xc[4];
        float sum_sq = 0.0F;
        int n_chunks = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = (c * kThreads + tid) * 8;
            if (base < hidden_dim) {
                uint4 v = common::streaming_load(reinterpret_cast<const uint4*>(x_row + base));
                if (res_row != nullptr) {
                    const uint4 rv     = common::load_vec<uint4>(res_row + base);
                    unsigned* vp       = reinterpret_cast<unsigned*>(&v);
                    const unsigned* rp = reinterpret_cast<const unsigned*>(&rv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 xf = common::bf16x2_bits_to_float2(vp[k]);
                        const float2 rf = common::bf16x2_bits_to_float2(rp[k]);
                        vp[k]           = common::pack_bf16x2(xf.x + rf.x, xf.y + rf.y);
                    }
                    if (res_out_row != nullptr) { common::store_vec(res_out_row + base, v); }
                }
                xc[c]             = v;
                const unsigned* p = reinterpret_cast<const unsigned*>(&xc[c]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = common::bf16x2_bits_to_float2(p[k]);
                    sum_sq         = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
                }
                n_chunks = c + 1;
            }
        }
        sum_sq = common::warp_reduce_sum(sum_sq);
        if (lane == 0) { sm_red[warp] = sum_sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sm_red[lane] : 0.0F;
            v       = common::warp_reduce_sum(v);
            if (lane == 0) { sm_inv = rsqrtf(v / static_cast<float>(hidden_dim) + eps); }
        }
        __syncthreads();
        const float inv = sm_inv;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                const int base    = (c * kThreads + tid) * 8;
                const uint4 nv    = common::load_vec<uint4>(nw + base);
                const unsigned* p = reinterpret_cast<const unsigned*>(&xc[c]);
                const unsigned* g = reinterpret_cast<const unsigned*>(&nv);
                uint4 out_v;
                unsigned* op = reinterpret_cast<unsigned*>(&out_v);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = common::bf16x2_bits_to_float2(p[k]);
                    const float2 w = common::bf16x2_bits_to_float2(g[k]);
                    const float w0 = UnitOffset ? (1.0F + w.x) : w.x;
                    const float w1 = UnitOffset ? (1.0F + w.y) : w.y;
                    op[k]          = common::pack_bf16x2(f.x * inv * w0, f.y * inv * w1);
                }
                common::store_vec(h_row + base, out_v);
            }
        }
    } else {
        float sum_sq = 0.0F;
        for (int i = tid; i < hidden_dim; i += kThreads) {
            float v = __bfloat162float(x_row[i]);
            if (res_row != nullptr) {
                const __nv_bfloat16 sb = __float2bfloat16_rn(v + __bfloat162float(res_row[i]));
                if (res_out_row != nullptr) { res_out_row[i] = sb; }
                v = __bfloat162float(sb);
            }
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = common::warp_reduce_sum(sum_sq);
        if (lane == 0) { sm_red[warp] = sum_sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sm_red[lane] : 0.0F;
            v       = common::warp_reduce_sum(v);
            if (lane == 0) { sm_inv = rsqrtf(v / static_cast<float>(hidden_dim) + eps); }
        }
        __syncthreads();
        const float inv = sm_inv;
        for (int i = tid; i < hidden_dim; i += kThreads) {
            float xv = __bfloat162float(x_row[i]);
            if (res_row != nullptr) {
                xv = (res_out_row != nullptr)
                         ? __bfloat162float(res_out_row[i])
                         : __bfloat162float(__float2bfloat16_rn(xv + __bfloat162float(res_row[i])));
            }
            const float wv = __bfloat162float(nw[i]);
            const float g  = UnitOffset ? (1.0F + wv) : wv;
            h_row[i]       = __float2bfloat16_rn(xv * inv * g);
        }
    }
}

__global__ __launch_bounds__(256) void gdn_zero_ctrl_kernel(float* __restrict__ g_out,
                                                            float* __restrict__ beta_out,
                                                            std::int64_t total) {
    const std::int64_t v_idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t base = v_idx * 4;
    if (base + 3 < total) {
        const float4 z = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        common::store_vec(g_out + base, z);
        common::store_vec(beta_out + base, z);
    } else {
        for (std::int64_t i = base; i < total && i < base + 4; ++i) {
            g_out[i]    = 0.0F;
            beta_out[i] = 0.0F;
        }
    }
}

template <bool Vec4>
__global__ __launch_bounds__(256) void gdn_control_inplace_epilogue_kernel(
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ g_out,
    float* __restrict__ beta_out, std::int32_t heads, common::FastDivisorU31 h_div,
    std::int64_t total_units) {
    const std::int64_t u =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (u >= total_units) { return; }
    if constexpr (Vec4) {
        const std::uint32_t h4  = static_cast<std::uint32_t>(heads >> 2);
        const std::uint32_t q   = h_div.divide(static_cast<std::uint32_t>(u));
        const std::int32_t h0   = static_cast<std::int32_t>((static_cast<std::uint32_t>(u) - q * h4) << 2);
        const std::int64_t base = u << 2;
        const float4 al         = common::load_vec<float4>(a_log + h0);
        const float4 db         = common::load_vec<float4>(dt_bias + h0);
        const float4 gv         = common::load_vec<float4>(g_out + base);
        const float4 bv         = common::load_vec<float4>(beta_out + base);
        common::store_vec(
            g_out + base,
            make_float4(-expf(al.x) * common::softplus(gv.x + db.x),
                        -expf(al.y) * common::softplus(gv.y + db.y),
                        -expf(al.z) * common::softplus(gv.z + db.z),
                        -expf(al.w) * common::softplus(gv.w + db.w)));
        common::store_vec(
            beta_out + base,
            make_float4(common::sigmoid(bv.x), common::sigmoid(bv.y), common::sigmoid(bv.z),
                        common::sigmoid(bv.w)));
    } else {
        const std::uint32_t q = h_div.divide(static_cast<std::uint32_t>(u));
        const std::int32_t h  = static_cast<std::int32_t>(static_cast<std::uint32_t>(u) -
                                                         q * static_cast<std::uint32_t>(heads));
        g_out[u]              = -expf(a_log[h]) * common::softplus(g_out[u] + dt_bias[h]);
        beta_out[u]           = common::sigmoid(beta_out[u]);
    }
}

// ============================================================================
// 3. Native Volta m8n8k4 HMMA.884 GDN Control Projection
//    - FixedQ4=true: specialized Qwen4 (H=32, K=2048), zero bounds checks
//    - FixedQ4=false: general arbitrary (H, K, M), with optional zero-workspace Split-K
//    - 128 threads, 4 CTAs/SM, 7.5 KiB SMEM, 1-tile-ahead register prefetch,
//      exact FP32 range fallback if any element overflows/underflows FP16!
// ============================================================================
__device__ __noinline__ float dot_bf16_slice_fp32(const __nv_bfloat16* x_row,
                                                  const __nv_bfloat16* w_row, int k_begin,
                                                  int k_end) {
    float sum = 0.0F;
    for (int k = k_begin; k < k_end; ++k) {
        sum = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), sum);
    }
    return sum;
}

__device__ __forceinline__ uint4 load_bf16x8_safe(const __nv_bfloat16* row, int k_off,
                                                  int hidden_dim, bool vec8) {
    if (vec8) {
        return (k_off + 8 <= hidden_dim) ? common::load_vec<uint4>(row + k_off)
                                         : uint4{0U, 0U, 0U, 0U};
    }
    std::uint16_t raw[8]{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (k_off + i < hidden_dim) {
            raw[i] = __bfloat16_as_ushort(row[k_off + i]);
        }
    }
    return make_uint4(static_cast<unsigned>(raw[0]) | (static_cast<unsigned>(raw[1]) << 16),
                      static_cast<unsigned>(raw[2]) | (static_cast<unsigned>(raw[3]) << 16),
                      static_cast<unsigned>(raw[4]) | (static_cast<unsigned>(raw[5]) << 16),
                      static_cast<unsigned>(raw[6]) | (static_cast<unsigned>(raw[7]) << 16));
}

template <bool FixedQ4, bool IsSplitK>
__global__ __launch_bounds__(128, 4) void gdn_control_proj_v100_hmma_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    int heads_arg, int hidden_arg, int tokens, int split_k, bool vec8) {
    constexpr int kBH     = 32;
    constexpr int kBN     = 32;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8; // 40 halves = 80 B (16B aligned, bank-conflict free)
    (void)a_log;
    (void)dt_bias;
    (void)vec8;

    const int heads      = FixedQ4 ? 32 : heads_arg;
    const int hidden_dim = FixedQ4 ? 2048 : hidden_arg;
    const int total_kt   = FixedQ4 ? (2048 / kBK) : ((hidden_dim + kBK - 1) / kBK);
    const int sp         = IsSplitK ? static_cast<int>(blockIdx.z) : 0;
    const int kt_begin   = IsSplitK ? ((sp * total_kt) / split_k) : 0;
    const int kt_end     = IsSplitK ? (((sp + 1) * total_kt) / split_k) : total_kt;
    const int kt_count   = kt_end - kt_begin;
    if (kt_count <= 0) { return; }

    __shared__ __align__(16) half w_s[2 * kBH * kStride];
    __shared__ __align__(16) half x_s[kBN * kStride];
    __shared__ unsigned s_w_ovf[2 * kBH];
    __shared__ unsigned s_w_max_u[2 * kBH];
    __shared__ float s_dw_l1[2 * kBH];
    __shared__ unsigned s_x_ovf[kBN];
    __shared__ unsigned s_x_max_u[kBN];
    __shared__ float s_dx_l1[kBN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0 = a_weight (g), 1 = b_weight (beta)
    const int warp_n = warp >> 1;

    const int token0 = static_cast<int>(blockIdx.x) * kBN;
    const int h0     = FixedQ4 ? 0 : (static_cast<int>(blockIdx.y) * kBH);
    const int count  = min(kBN, tokens - token0);
    const int hcount = FixedQ4 ? kBH : min(kBH, heads - h0);

    const int row_l = tid >> 2;      // 0..31
    const int k_l   = (tid & 3) * 8; // 0, 8, 16, 24

    const bool w_ok    = FixedQ4 || (row_l < hcount);
    const bool x_ok    = (row_l < count);
    const auto* wa_ptr = w_ok ? (a_weight + static_cast<std::int64_t>(h0 + row_l) * hidden_dim)
                              : nullptr;
    const auto* wb_ptr = w_ok ? (b_weight + static_cast<std::int64_t>(h0 + row_l) * hidden_dim)
                              : nullptr;
    const auto* x_ptr  = x_ok ? (x + static_cast<std::int64_t>(token0 + row_l) * hidden_dim)
                              : nullptr;

    unsigned wa_ovf = 0U, wb_ovf = 0U, x_ovf = 0U;
    unsigned wa_max = 0U, wb_max = 0U, x_max = 0U;
    float dwa_l1 = 0.0F, dwb_l1 = 0.0F, dx_l1 = 0.0F;

    const auto conv_store_w = [&](half* dst, uint4 raw, unsigned& ovf, unsigned& max_u,
                                  float& err_l1) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
        unsigned bad = 0U;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffU;
            const unsigned hi = (words[j] >> 16) & 0x7fffU;
            const float2 f    = common::bf16x2_bits_to_float2(words[j]);
            h[j]              = __floats2half2_rn(f.x * 64.0F, f.y * 64.0F);
            max_u             = max(max_u, max(lo, hi));
            bad |= static_cast<unsigned>((lo != 0U && (lo - 0x3400U) >= 0x1080U) ||
                                         (hi != 0U && (hi - 0x3400U) >= 0x1080U));
        }
        if (__builtin_expect(bad != 0U, false)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffU;
                const unsigned hi = (words[j] >> 16) & 0x7fffU;
                if (lo >= 0x4480U || hi >= 0x4480U) {
                    ovf = 1U;
                } else if ((lo != 0U && lo < 0x3400U) || (hi != 0U && hi < 0x3400U)) {
                    const float2 f  = common::bf16x2_bits_to_float2(words[j]);
                    const float2 hf = __half22float2(h[j]);
                    err_l1 +=
                        fabsf(f.x - hf.x * (1.0F / 64.0F)) + fabsf(f.y - hf.y * (1.0F / 64.0F));
                }
            }
        }
        common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
    };

    const auto conv_store_x = [&](half* dst, uint4 raw) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
        unsigned bad = 0U;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffU;
            const unsigned hi = (words[j] >> 16) & 0x7fffU;
            const float2 f    = common::bf16x2_bits_to_float2(words[j]);
            h[j]              = __floats2half2_rn(f.x * 16.0F, f.y * 16.0F);
            x_max             = max(x_max, max(lo, hi));
            bad |= static_cast<unsigned>((lo != 0U && (lo - 0x3500U) >= 0x1080U) ||
                                         (hi != 0U && (hi - 0x3500U) >= 0x1080U));
        }
        if (__builtin_expect(bad != 0U, false)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffU;
                const unsigned hi = (words[j] >> 16) & 0x7fffU;
                if (lo >= 0x4580U || hi >= 0x4580U) {
                    x_ovf = 1U;
                } else if ((lo != 0U && lo < 0x3500U) || (hi != 0U && hi < 0x3500U)) {
                    const float2 f  = common::bf16x2_bits_to_float2(words[j]);
                    const float2 hf = __half22float2(h[j]);
                    dx_l1 +=
                        fabsf(f.x - hf.x * (1.0F / 16.0F)) + fabsf(f.y - hf.y * (1.0F / 16.0F));
                }
            }
        }
        common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
    };

    auto fetch_tile = [&](int kt_abs, uint4& out_wa, uint4& out_wb, uint4& out_x) {
        const int ko = kt_abs * kBK + k_l;
        if constexpr (FixedQ4) {
            out_wa = common::load_ldg<uint4>(wa_ptr + ko);
            out_wb = common::load_ldg<uint4>(wb_ptr + ko);
            out_x  = x_ptr ? common::load_vec<uint4>(x_ptr + ko) : uint4{0U, 0U, 0U, 0U};
        } else {
            out_wa = wa_ptr ? load_bf16x8_safe(wa_ptr, ko, hidden_dim, vec8)
                            : uint4{0U, 0U, 0U, 0U};
            out_wb = wb_ptr ? load_bf16x8_safe(wb_ptr, ko, hidden_dim, vec8)
                            : uint4{0U, 0U, 0U, 0U};
            out_x = x_ptr ? load_bf16x8_safe(x_ptr, ko, hidden_dim, vec8) : uint4{0U, 0U, 0U, 0U};
        }
    };

    uint4 rwa, rwb, rx;
    fetch_tile(kt_begin, rwa, rwb, rx);

    float c[2][8]{};

#pragma unroll 1
    for (int it = 0; it < kt_count; ++it) {
        conv_store_w(w_s + row_l * kStride + k_l, rwa, wa_ovf, wa_max, dwa_l1);
        conv_store_w(w_s + (kBH + row_l) * kStride + k_l, rwb, wb_ovf, wb_max, dwb_l1);
        conv_store_x(x_s + row_l * kStride + k_l, rx);
        __syncthreads();

        if (it + 1 < kt_count) { fetch_tile(kt_begin + it + 1, rwa, rwb, rx); }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            const int wr   = warp_m * kBH + qp * 8 + r;
            const uint4 bv = common::load_vec<uint4>(w_s + wr * kStride + k8);
            const uint4 a0 = common::load_vec<uint4>(x_s + (warp_n * 16 + r) * kStride + k8);
            const uint4 a1 = common::load_vec<uint4>(x_s + (warp_n * 16 + 8 + r) * kStride + k8);
            volta_qpn_mma(c[0], a0.x, a0.y, bv.x, bv.y);
            volta_qpn_mma(c[1], a1.x, a1.y, bv.x, bv.y);
            volta_qpn_mma(c[0], a0.z, a0.w, bv.z, bv.w);
            volta_qpn_mma(c[1], a1.z, a1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    const auto reduce4_or = [](unsigned v) {
        v |= __shfl_xor_sync(0xffffffffU, v, 1);
        v |= __shfl_xor_sync(0xffffffffU, v, 2);
        return v;
    };
    const auto reduce4_max = [](unsigned v) {
        v = max(v, __shfl_xor_sync(0xffffffffU, v, 1));
        v = max(v, __shfl_xor_sync(0xffffffffU, v, 2));
        return v;
    };
    const auto reduce4_sum = [](float v) {
        v += __shfl_xor_sync(0xffffffffU, v, 1);
        v += __shfl_xor_sync(0xffffffffU, v, 2);
        return v;
    };
    wa_ovf = reduce4_or(w_ok ? wa_ovf : 0U);
    wb_ovf = reduce4_or(w_ok ? wb_ovf : 0U);
    x_ovf  = reduce4_or(x_ok ? x_ovf : 0U);
    wa_max = reduce4_max(w_ok ? wa_max : 0U);
    wb_max = reduce4_max(w_ok ? wb_max : 0U);
    x_max  = reduce4_max(x_ok ? x_max : 0U);
    dwa_l1 = reduce4_sum(w_ok ? dwa_l1 : 0.0F);
    dwb_l1 = reduce4_sum(w_ok ? dwb_l1 : 0.0F);
    dx_l1  = reduce4_sum(x_ok ? dx_l1 : 0.0F);
    if ((lane & 3) == 0) {
        s_w_ovf[row_l]          = wa_ovf;
        s_w_max_u[row_l]        = wa_max;
        s_dw_l1[row_l]          = dwa_l1;
        s_w_ovf[kBH + row_l]    = wb_ovf;
        s_w_max_u[kBH + row_l]  = wb_max;
        s_dw_l1[kBH + row_l]    = dwb_l1;
        s_x_ovf[row_l]          = x_ovf;
        s_x_max_u[row_l]        = x_max;
        s_dx_l1[row_l]          = dx_l1;
    }
    const bool any_issue =
        __syncthreads_or(wa_ovf != 0U || wb_ovf != 0U || x_ovf != 0U || dwa_l1 > 0.0F ||
                         dwb_l1 > 0.0F || dx_l1 > 0.0F) != 0;

    const int k_slice_begin = kt_begin * kBK;
    const int k_slice_end   = min(hidden_dim, kt_end * kBK);

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int local_t = warp_n * 16 + ni * 8 + tok_idx;
            const int local_h = qp * 8 + col_idx;
            if (local_t < count && (FixedQ4 || local_h < hcount)) {
                const int head             = h0 + local_h;
                const int w_slot           = warp_m * kBH + local_h;
                const int tok              = token0 + local_t;
                const std::int64_t out_idx = static_cast<std::int64_t>(tok) * heads + head;
                float val                  = c[ni][i] * (1.0F / 1024.0F);
                if (__builtin_expect(any_issue, false)) {
                    bool need_fb = (s_w_ovf[w_slot] != 0U || s_x_ovf[local_t] != 0U);
                    if (!need_fb && (s_dx_l1[local_t] > 0.0F || s_dw_l1[w_slot] > 0.0F)) {
                        if constexpr (IsSplitK) {
                            need_fb = true;
                        } else {
                            const float xm    = __uint_as_float(s_x_max_u[local_t] << 16);
                            const float wm    = __uint_as_float(s_w_max_u[w_slot] << 16);
                            const float bound = 2.0F * (s_dx_l1[local_t] * wm + xm * s_dw_l1[w_slot]);
                            float tol;
                            if (warp_m == 0) {
                                const float shifted = val + dt_bias[head];
                                tol = isfinite(shifted) ? (1e-6F * fmaxf(1.0F, shifted)) : -1.0F;
                            } else {
                                tol = 1e-6F;
                            }
                            if (!isfinite(bound) || bound > tol) { need_fb = true; }
                        }
                    }
                    if (need_fb) {
                        val = dot_bf16_slice_fp32(
                            x + static_cast<std::int64_t>(tok) * hidden_dim,
                            (warp_m ? b_weight : a_weight) +
                                static_cast<std::int64_t>(head) * hidden_dim,
                            k_slice_begin, k_slice_end);
                    }
                }
                if constexpr (IsSplitK) {
                    if (warp_m == 0) {
                        atomicAdd(&g_out[out_idx], val);
                    } else {
                        atomicAdd(&beta_out[out_idx], val);
                    }
                } else {
                    if (warp_m == 0) {
                        g_out[out_idx] =
                            -expf(a_log[head]) * common::softplus(val + dt_bias[head]);
                    } else {
                        beta_out[out_idx] = common::sigmoid(val);
                    }
                }
            }
        }
    }
}

} // namespace

void launch_gdn_control(const void* a, const void* b, const float* a_log, const float* dt_bias,
                        float* g_out, float* beta_out, std::int32_t heads, std::int32_t tokens,
                        cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(heads) * tokens;
    if (total <= 0) { return; }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>(common::div_up<std::int64_t>(total, 256)));
    gdn_control_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), a_log, dt_bias,
        g_out, beta_out, heads, total);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_control_proj(const void* x, const void* norm_weight, const void* a_weight,
                             const void* b_weight, const float* a_log, const float* dt_bias,
                             void* normalized_out, float* g_out, float* beta_out,
                             const common::ValidatedGdnControlProj& v_in, cudaStream_t stream,
                             const void* residual, void* residual_out) {
    auto v             = v_in;
    const auto* x_p    = static_cast<const __nv_bfloat16*>(x);
    const auto* nw_p   = static_cast<const __nv_bfloat16*>(norm_weight);
    const auto* aw_p   = static_cast<const __nv_bfloat16*>(a_weight);
    const auto* bw_p   = static_cast<const __nv_bfloat16*>(b_weight);
    auto* no_p         = static_cast<__nv_bfloat16*>(normalized_out);
    const auto* res_p  = static_cast<const __nv_bfloat16*>(residual);
    auto* res_out_p    = static_cast<__nv_bfloat16*>(residual_out);

    auto launch_norm = [&]<bool ZeroCtrl>() {
        const dim3 ngrid(static_cast<unsigned>(v.tokens));
        const bool fast_cached =
            ((v.hidden_dim & 7) == 0) && (v.hidden_dim <= 256 * 8 * 4) && is_aligned16(x_p) &&
            is_aligned16(nw_p) && is_aligned16(no_p) && is_aligned16(res_p) &&
            is_aligned16(res_out_p);
        if (v.unit_offset) {
            gdn_rmsnorm_large_m_kernel<true, ZeroCtrl><<<ngrid, 256, 0, stream>>>(
                x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens, v.epsilon,
                res_p, res_out_p, fast_cached);
        } else {
            gdn_rmsnorm_large_m_kernel<false, ZeroCtrl><<<ngrid, 256, 0, stream>>>(
                x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens, v.epsilon,
                res_p, res_out_p, fast_cached);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    const bool simt_res_ok =
        (res_p == nullptr) || (res_out_p == nullptr) || (res_out_p != x_p && res_out_p != res_p);

    // 1A. Single-Launch Fused SIMT Norm + Control for M <= 32
    if (v.with_norm && v.tokens <= 32 && simt_res_ok) {
        const bool vec8 = ((v.hidden_dim & 7) == 0) && is_aligned16(x_p) && is_aligned16(nw_p) &&
                          is_aligned16(aw_p) && is_aligned16(bw_p) && is_aligned16(no_p) &&
                          is_aligned16(res_p) && is_aligned16(res_out_p);
        const auto run_simt = [&]<bool UnitOffset>() {
            const auto go = [&]<int Tile, int Threads>() {
                const dim3 grid(static_cast<unsigned>(v.value_heads),
                                static_cast<unsigned>(common::div_up(v.tokens, Tile)));
                gdn_norm_control_simt_kernel<UnitOffset, Tile, Threads>
                    <<<grid, Threads, 0, stream>>>(x_p, nw_p, aw_p, bw_p, a_log, dt_bias, no_p,
                                                   g_out, beta_out, v.value_heads, v.hidden_dim,
                                                   v.tokens, v.epsilon, res_p, res_out_p, vec8);
                CUDA_CHECK(cudaGetLastError());
            };
            const bool wide_k = (v.hidden_dim >= 4096);
            if (v.tokens <= 2) {
                if (wide_k) go.template operator()<1, 512>();
                else go.template operator()<1, 256>();
            } else if (v.tokens <= 14) {
                if (wide_k) go.template operator()<2, 512>();
                else go.template operator()<2, 256>();
            } else if (v.tokens <= 28) {
                go.template operator()<2, 256>();
            } else {
                go.template operator()<4, 256>();
            }
        };
        if (v.unit_offset) run_simt.template operator()<true>();
        else run_simt.template operator()<false>();
        return;
    }

    // Handle in-place residual_out for small M by running norm first.
    if (v.with_norm && !simt_res_ok && v.tokens <= 32) {
        launch_norm.template operator()<false>();
        x_p         = no_p;
        v.with_norm = false;
        res_p       = nullptr;
        res_out_p   = nullptr;
    }

    // 1B. Single-Launch Split-AB Tiled GEMV for !with_norm && M <= 32
    if (!v.with_norm && v.tokens <= 32) {
        const bool vec8 = ((v.hidden_dim & 7) == 0) && is_aligned16(x_p) && is_aligned16(aw_p) &&
                          is_aligned16(bw_p);
        if (v.tokens == 1) {
            const dim3 grid(static_cast<unsigned>(2 * v.value_heads), 1U);
            gdn_control_proj_gemv_kernel<1, 256><<<grid, 256, 0, stream>>>(
                x_p, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, vec8);
        } else {
            const dim3 grid(static_cast<unsigned>(2 * v.value_heads),
                            static_cast<unsigned>(common::div_up(v.tokens, 4)));
            gdn_control_proj_gemv_kernel<4, 256><<<grid, 256, 0, stream>>>(
                x_p, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, vec8);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // 2. Native Volta FP16 HMMA.884 Paired-AB Projection (M > 32, zero workspace!)
    const int h_tiles            = common::div_up(v.value_heads, 32);
    const int t_tiles            = common::div_up(v.tokens, 32);
    const int base_ctas          = std::max(1, h_tiles * t_tiles);
    const int max_split          = ((v.hidden_dim & 31) == 0 && v.hidden_dim >= 512)
                                       ? std::min(8, v.hidden_dim / 256)
                                       : 1;
    const int split_k            = (base_ctas < 40 && max_split >= 2)
                                       ? std::clamp(common::div_up(80, base_ctas), 1, max_split)
                                       : 1;
    const bool is_split          = (split_k > 1);
    const std::int64_t total_out = static_cast<std::int64_t>(v.tokens) * v.value_heads;

    const __nv_bfloat16* proj_in = x_p;
    if (v.with_norm) {
        if (is_split) launch_norm.template operator()<true>();
        else launch_norm.template operator()<false>();
        proj_in = no_p;
    } else if (is_split) {
        const unsigned zgrid =
            static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256LL * 4LL));
        gdn_zero_ctrl_kernel<<<zgrid, 256, 0, stream>>>(g_out, beta_out, total_out);
        CUDA_CHECK(cudaGetLastError());
    }

    const bool vec8 = ((v.hidden_dim & 7) == 0) && is_aligned16(proj_in) && is_aligned16(aw_p) &&
                      is_aligned16(bw_p);
    const bool fixed_q4 = (v.value_heads == 32 && v.hidden_dim == 2048 && vec8);
    const dim3 grid(static_cast<unsigned>(t_tiles), static_cast<unsigned>(h_tiles),
                    static_cast<unsigned>(split_k));

    if (fixed_q4) {
        if (is_split) {
            gdn_control_proj_v100_hmma_kernel<true, true><<<grid, 128, 0, stream>>>(
                proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, split_k, true);
        } else {
            gdn_control_proj_v100_hmma_kernel<true, false><<<grid, 128, 0, stream>>>(
                proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, 1, true);
        }
    } else {
        if (is_split) {
            gdn_control_proj_v100_hmma_kernel<false, true><<<grid, 128, 0, stream>>>(
                proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, split_k, vec8);
        } else {
            gdn_control_proj_v100_hmma_kernel<false, false><<<grid, 128, 0, stream>>>(
                proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                v.tokens, 1, vec8);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (is_split) {
        const bool ep_vec4 = ((v.value_heads & 3) == 0) && is_aligned16(a_log) &&
                             is_aligned16(dt_bias) && is_aligned16(g_out) &&
                             is_aligned16(beta_out) && ((total_out >> 2) <= 0x7fffffffLL);
        if (ep_vec4) {
            const std::int64_t total4 = total_out >> 2;
            const unsigned egrid =
                static_cast<unsigned>(common::div_up<std::int64_t>(total4, 256));
            const auto h4_div =
                common::FastDivisorU31::make(static_cast<std::uint32_t>(v.value_heads >> 2));
            gdn_control_inplace_epilogue_kernel<true><<<egrid, 256, 0, stream>>>(
                a_log, dt_bias, g_out, beta_out, v.value_heads, h4_div, total4);
        } else {
            const unsigned egrid =
                static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256));
            const auto heads_div =
                common::FastDivisorU31::make(static_cast<std::uint32_t>(v.value_heads));
            gdn_control_inplace_epilogue_kernel<false><<<egrid, 256, 0, stream>>>(
                a_log, dt_bias, g_out, beta_out, v.value_heads, heads_div, total_out);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::v100::linear_attn
