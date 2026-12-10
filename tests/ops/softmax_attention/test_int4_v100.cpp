#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr int kD = 256;

// Matches src/ops/kv_cache/v100/rht_int4.cuh (balanced seed-0 256-bit sign mask).
inline bool rht_sign_is_neg(int idx) {
    static constexpr std::uint32_t kWords[8] = {
        0x118f27dcu, 0x5a659875u, 0xae402ecfu, 0xc530a031u,
        0xbbda055du, 0x4522933fu, 0x8b31b697u, 0xe338e9b7u,
    };
    return ((kWords[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

void cpu_rht_forward(const float* in, double* out) {
    for (int d = 0; d < kD; ++d) {
        out[d] = rht_sign_is_neg(d) ? -static_cast<double>(in[d]) : static_cast<double>(in[d]);
    }
    for (int stride = 1; stride < kD; stride <<= 1) {
        for (int i = 0; i < kD; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const double a = out[i + j];
                const double b = out[i + j + stride];
                out[i + j]          = a + b;
                out[i + j + stride] = a - b;
            }
        }
    }
    for (int d = 0; d < kD; ++d) out[d] *= 0.0625;
}

void cpu_rht_inverse(const double* in, double* out) {
    for (int d = 0; d < kD; ++d) out[d] = in[d];
    for (int stride = 1; stride < kD; stride <<= 1) {
        for (int i = 0; i < kD; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const double a = out[i + j];
                const double b = out[i + j + stride];
                out[i + j]          = a + b;
                out[i + j + stride] = a - b;
            }
        }
    }
    for (int d = 0; d < kD; ++d) {
        double v = out[d] * 0.0625;
        if (rht_sign_is_neg(d)) v = -v;
        out[d] = v;
    }
}

void cpu_quantize_i4_g32(const float* in_bf16_f32, std::uint8_t* codes_128, __half* scales_8,
                         double* dequant_rot_256) {
    double rot[kD];
    cpu_rht_forward(in_bf16_f32, rot);
    std::memset(codes_128, 0, 128);
    for (int g = 0; g < 8; ++g) {
        float absmax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            absmax = std::max(absmax, std::fabs(static_cast<float>(rot[g * 32 + i])));
        }
        const float raw = absmax > 0.0f ? std::min(absmax / 7.0f, 65504.0f) : 0.0f;
        const __half sh = __float2half_rn(raw);
        const float sf  = __half2float(sh);
        scales_8[g]     = sh;
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int w = 0; w < 4; ++w) {
            for (int j = 0; j < 4; ++j) {
                const int d_lo = g * 32 + w * 8 + j;
                const int d_hi = d_lo + 4;
                auto q_u = [&](float x) -> int {
                    if (inv == 0.0f) return 8;
                    int q = static_cast<int>(std::nearbyint(x * inv));
                    q     = std::max(-7, std::min(7, q));
                    return q + 8;
                };
                const int u_lo = q_u(static_cast<float>(rot[d_lo]));
                const int u_hi = q_u(static_cast<float>(rot[d_hi]));
                codes_128[g * 16 + w * 4 + j] = static_cast<std::uint8_t>(u_lo | (u_hi << 4));
                dequant_rot_256[d_lo]         = static_cast<double>(u_lo - 8) * static_cast<double>(sf);
                dequant_rot_256[d_hi]         = static_cast<double>(u_hi - 8) * static_cast<double>(sf);
            }
        }
    }
}

struct OwnedArena {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    MemoryArena arena;

    OwnedArena(Device dev, std::size_t nbytes)
        : ptr(alloc_raw(nbytes)), bytes(nbytes), arena(MemorySpan{ptr, nbytes, dev}) {}
    ~OwnedArena() {
        if (ptr) cudaFree(ptr);
    }
    OwnedArena(const OwnedArena&)            = delete;
    OwnedArena& operator=(const OwnedArena&) = delete;

    static void* alloc_raw(std::size_t nbytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, nbytes));
        return p;
    }
};

struct Int4PagedCacheHarness {
    Device device;
    int kv_heads;
    int max_pages;
    int max_rows;
    KVPageLayout page_layout;
    OwnedArena owned;
    MemorySpan storage_buf;
    Tensor page_table_dev;
    std::vector<std::int64_t> page_table_host;

    static KVPageLayout make_layout(int kvh) {
        const auto storage = paged_kv_storage_layout(KvCacheStorage::Int4Group32, kD);
        KVPageGeometry geom;
        geom.page_tokens = kPagedKVPageSize;
        geom.planes.push_back({storage.key.data_dtype, storage.key.data_leading_extent, kvh});
        geom.planes.push_back({storage.value.data_dtype, storage.value.data_leading_extent, kvh});
        geom.planes.push_back({storage.key.scale_dtype, storage.key.scale_leading_extent, kvh});
        geom.planes.push_back({storage.value.scale_dtype, storage.value.scale_leading_extent, kvh});
        return plan_kv_page_layout(geom);
    }

    Int4PagedCacheHarness(Device dev, int kvh, int pages, int rows)
        : device(dev), kv_heads(kvh), max_pages(pages), max_rows(rows),
          page_layout(make_layout(kvh)),
          owned(dev, static_cast<std::size_t>(pages) * rows * page_layout.page_bytes +
                         16 * 1024 * 1024) {
        const std::size_t total_pages = static_cast<std::size_t>(pages) * rows;
        storage_buf =
            owned.arena.alloc_bytes(total_pages * page_layout.page_bytes, page_layout.alignment);
        CUDA_CHECK(cudaMemset(storage_buf.data, 0, total_pages * page_layout.page_bytes));
        page_table_dev = owned.arena.alloc(DType::I64, {pages, rows});
        page_table_host.resize(total_pages);
        // Scramble physical page order so non-contiguous page tables are always exercised.
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                const int phys = r * pages + ((p * 7 + 3) % pages);
                page_table_host[r * pages + p] =
                    static_cast<std::int64_t>(phys) * page_layout.page_bytes;
            }
        }
        CUDA_CHECK(cudaMemcpy(page_table_dev.data, page_table_host.data(),
                              page_table_host.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
    }

    PagedKVBatchLayerView batch_view() const {
        PagedRecordView records{storage_buf, page_table_dev,
                                static_cast<std::uint32_t>(kPagedKVPageSize)};
        return PagedKVBatchLayerView{
            .k_pages       = {records, page_layout.planes[0]},
            .v_pages       = {records, page_layout.planes[1]},
            .k_scale_pages = {records, page_layout.planes[2]},
            .v_scale_pages = {records, page_layout.planes[3]},
            .head_dim      = kD,
            .num_kv_heads  = kv_heads,
            .storage       = KvCacheStorage::Int4Group32,
        };
    }

    ConstPagedKVLayerView single_row_view(int row) const {
        auto b = batch_view();
        b.k_pages.records.page_offsets       = page_table_dev.slice(1, row, 1).reshape({max_pages});
        b.v_pages.records.page_offsets       = b.k_pages.records.page_offsets;
        b.k_scale_pages.records.page_offsets = b.k_pages.records.page_offsets;
        b.v_scale_pages.records.page_offsets = b.k_pages.records.page_offsets;
        return ConstPagedKVLayerView{PagedKVLayerView{
            .k_pages       = b.k_pages,
            .v_pages       = b.v_pages,
            .k_scale_pages = b.k_scale_pages,
            .v_scale_pages = b.v_scale_pages,
            .head_dim      = b.head_dim,
            .num_kv_heads  = b.num_kv_heads,
            .storage       = b.storage,
        }};
    }
};

struct CpuOracleRow {
    int kv_heads;
    std::vector<std::vector<double>> k_rot; // [pos][kvh * 256]
    std::vector<std::vector<double>> v_rot; // [pos][kvh * 256]

    explicit CpuOracleRow(int kvh, int cap) : kv_heads(kvh), k_rot(cap), v_rot(cap) {}

    void write_token(int pos, const std::vector<__nv_bfloat16>& k_bf,
                     const std::vector<__nv_bfloat16>& v_bf, int tok_idx,
                     std::vector<std::uint8_t>* out_k_codes = nullptr,
                     std::vector<__half>* out_k_scales      = nullptr) {
        k_rot[pos].resize(kv_heads * kD);
        v_rot[pos].resize(kv_heads * kD);
        for (int h = 0; h < kv_heads; ++h) {
            float kf[kD], vf[kD];
            for (int d = 0; d < kD; ++d) {
                kf[d] = __bfloat162float(k_bf[(tok_idx * kv_heads + h) * kD + d]);
                vf[d] = __bfloat162float(v_bf[(tok_idx * kv_heads + h) * kD + d]);
            }
            std::uint8_t kc[128], vc[128];
            __half ks[8], vs[8];
            cpu_quantize_i4_g32(kf, kc, ks, &k_rot[pos][h * kD]);
            cpu_quantize_i4_g32(vf, vc, vs, &v_rot[pos][h * kD]);
            if (out_k_codes && h == 0) out_k_codes->assign(kc, kc + 128);
            if (out_k_scales && h == 0) out_k_scales->assign(ks, ks + 8);
        }
    }

    void attention(const std::vector<__nv_bfloat16>& q_bf, int tok_idx, int pos, int q_heads,
                   float scale, std::vector<float>& out_f32) const {
        const int group = q_heads / kv_heads;
        out_f32.resize(q_heads * kD);
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / group;
            float qf[kD];
            for (int d = 0; d < kD; ++d)
                qf[d] = __bfloat162float(q_bf[(tok_idx * q_heads + qh) * kD + d]);
            double q_rot[kD];
            cpu_rht_forward(qf, q_rot);

            std::vector<double> scores(pos + 1);
            double mx = -INFINITY;
            for (int k = 0; k <= pos; ++k) {
                double dot = 0.0;
                const double* kr = &k_rot[k][kvh * kD];
                for (int d = 0; d < kD; ++d) dot += q_rot[d] * kr[d];
                scores[k] = dot * static_cast<double>(scale);
                mx        = std::max(mx, scores[k]);
            }
            double sum = 0.0;
            double acc[kD] = {};
            for (int k = 0; k <= pos; ++k) {
                const double w = std::exp(scores[k] - mx);
                sum += w;
                const double* vr = &v_rot[k][kvh * kD];
                for (int d = 0; d < kD; ++d) acc[d] += w * vr[d];
            }
            for (int d = 0; d < kD; ++d) acc[d] /= sum;
            double final_out[kD];
            cpu_rht_inverse(acc, final_out);
            for (int d = 0; d < kD; ++d) out_f32[qh * kD + d] = static_cast<float>(final_out[d]);
        }
    }
};

void check_close(const char* label, const std::vector<__nv_bfloat16>& got_bf,
                 const std::vector<float>& ref, double max_abs_tol, double rel_l2_tol) {
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = __bfloat162float(got_bf[i]);
        const double r = ref[i];
        const double e = std::fabs(g - r);
        max_abs        = std::max(max_abs, e);
        num += e * e;
        den += r * r;
    }
    const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  [%s] max_abs=%.5f rel_l2=%.5f\n", label, max_abs, rel_l2);
    if (max_abs > max_abs_tol || rel_l2 > rel_l2_tol) {
        throw std::runtime_error(std::string(label) + ": tolerance exceeded");
    }
}

std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, std::size_t n, float stddev = 0.8f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<__nv_bfloat16> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
    return out;
}

void run_single_seq_suite(const DeviceContext& ctx, int q_heads, int kv_heads) {
    const Device dev       = ctx.device();
    const int sms          = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec        = ctx.execution_view();
    const float scale      = 1.0f / std::sqrt(static_cast<float>(kD));
    const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
    const ContextBucket bucket = ContextBucket::K2;
    const int max_pages        = 32; // 2048 tokens
    Int4PagedCacheHarness cache(dev, kv_heads, max_pages, 1);
    CpuOracleRow oracle(kv_heads, 2048);
    std::mt19937 rng(q_heads == 24 ? 1337u : 4242u);

    const std::size_t ws_bytes = causal_softmax_attention_workspace_capacity_bytes(
        geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 1, 1, 1024, sms);
    OwnedArena owned_ws(dev, ws_bytes + 64 * 1024 * 1024);
    MemoryArena& workspace = owned_ws.arena;

    auto run_step = [&](const char* name, int pos0, int width, bool verify_codes = false) {
        auto q_h = rand_bf16(rng, static_cast<std::size_t>(width) * q_heads * kD);
        auto k_h = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        auto v_h = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        std::vector<std::int32_t> pos_h(width);
        for (int w = 0; w < width; ++w) pos_h[w] = pos0 + w;

        std::vector<std::uint8_t> exp_k_codes;
        std::vector<__half> exp_k_scales;
        for (int w = 0; w < width; ++w) {
            oracle.write_token(pos_h[w], k_h, v_h, w,
                               (verify_codes && w == 0) ? &exp_k_codes : nullptr,
                               (verify_codes && w == 0) ? &exp_k_scales : nullptr);
        }

        auto scope = workspace.scope();
        Tensor q_d = workspace.alloc(DType::BF16, {kD, q_heads, width, 1});
        Tensor k_d = workspace.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor v_d = workspace.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor p_d = workspace.alloc(DType::I32, {width, 1});
        Tensor r_d = workspace.alloc(DType::I32, {1});
        Tensor o_d = workspace.alloc(DType::BF16, {kD, q_heads, width, 1});
        const std::int32_t row0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));

        causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale, cache.batch_view(),
                                 bucket, workspace, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (verify_codes) {
            const int pg     = pos0 >> 6;
            const int pg_off = pos0 & 63;
            const std::int64_t rec = cache.page_table_host[pg];
            std::vector<std::uint8_t> got_codes(128);
            std::vector<__half> got_scales(8);
            const auto* k_base = static_cast<const std::uint8_t*>(cache.batch_view().k_pages.data());
            const auto* ks_base = static_cast<const __half*>(cache.batch_view().k_scale_pages.data());
            CUDA_CHECK(cudaMemcpy(got_codes.data(), k_base + rec + pg_off * 128, 128,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_scales.data(), ks_base + rec / 2 + pg_off * 8, 16,
                                  cudaMemcpyDeviceToHost));
            int cdiff = 0, sdiff = 0;
            for (int i = 0; i < 128; ++i)
                if (got_codes[i] != exp_k_codes[i]) ++cdiff;
            for (int i = 0; i < 8; ++i)
                if (__half_as_ushort(got_scales[i]) != __half_as_ushort(exp_k_scales[i])) ++sdiff;
            std::printf("  [%s write bit-exact] code_diff=%d scale_diff=%d\n", name, cdiff, sdiff);
            if (cdiff != 0 || sdiff != 0)
                throw std::runtime_error("GPU write_i4 did not match CPU oracle bit-for-bit!");
        }

        // Check first, middle, and last token of every chunk against FP64 CPU oracle.
        std::vector<int> check_toks = {0};
        if (width > 2) check_toks.push_back(width / 2);
        if (width > 1) check_toks.push_back(width - 1);
        std::vector<__nv_bfloat16> got_sub;
        std::vector<float> ref_sub;
        for (int t : check_toks) {
            std::vector<float> ref_t;
            oracle.attention(q_h, t, pos_h[t], q_heads, scale, ref_t);
            ref_sub.insert(ref_sub.end(), ref_t.begin(), ref_t.end());
            const std::size_t off = static_cast<std::size_t>(t) * q_heads * kD;
            got_sub.insert(got_sub.end(), o_h.begin() + off, o_h.begin() + off + q_heads * kD);
        }
        check_close(name, got_sub, ref_sub, 0.015, 0.005);
    };

    const std::string pfx = q_heads == 24 ? "H24Kv4" : "H16Kv2";
    run_step((pfx + " prefill_1024").c_str(), 0, 1024, /*verify_codes=*/true);
    run_step((pfx + " prefill_133").c_str(), 1024, 133, /*verify_codes=*/true);
    for (int p = 1157; p <= 1162; ++p)
        run_step((pfx + " decode_w1_" + std::to_string(p)).c_str(), p, 1);
    run_step((pfx + " verify_w2").c_str(), 1163, 2);
    run_step((pfx + " verify_w3").c_str(), 1165, 3);
    run_step((pfx + " verify_w5").c_str(), 1168, 5);
    run_step((pfx + " verify_w7").c_str(), 1173, 7);
    run_step((pfx + " verify_w8").c_str(), 1180, 8);
    // Speculative rollback: overwrite [1182..1186] after [1180..1187]!
    run_step((pfx + " rollback_w5").c_str(), 1182, 5);
    run_step((pfx + " post_rollback_w1").c_str(), 1187, 1);

    // Cached attention (W=1 and W=32) reading already-written positions.
    {
        for (int cw : {1, 32}) {
            auto q_h = rand_bf16(rng, static_cast<std::size_t>(cw) * q_heads * kD);
            std::vector<std::int32_t> pos_h(cw);
            for (int w = 0; w < cw; ++w) pos_h[w] = 900 + w * 3;
            auto scope = workspace.scope();
            Tensor q_d = workspace.alloc(DType::BF16, {kD, q_heads, cw, 1});
            Tensor p_d = workspace.alloc(DType::I32, {cw});
            Tensor o_d = workspace.alloc(DType::BF16, {kD, q_heads, cw, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention_cached(q_d, p_d, geom, scale, cache.single_row_view(0), bucket,
                                            workspace, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_h.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref_0;
            oracle.attention(q_h, cw - 1, pos_h[cw - 1], q_heads, scale, ref_0);
            const std::size_t off = static_cast<std::size_t>(cw - 1) * q_heads * kD;
            std::vector<__nv_bfloat16> got_0(o_h.begin() + off, o_h.begin() + off + q_heads * kD);
            check_close((pfx + " cached_w" + std::to_string(cw)).c_str(), got_0, ref_0, 0.015, 0.005);
        }
    }
}

void run_multibatch_and_ragged_suite(const DeviceContext& ctx) {
    const Device dev          = ctx.device();
    const int sms             = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec           = ctx.execution_view();
    constexpr int q_heads = 24, kv_heads = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
    const ContextBucket bucket = ContextBucket::K2;
    Int4PagedCacheHarness cache(dev, kv_heads, 32, 2);
    CpuOracleRow oracle0(kv_heads, 2048), oracle1(kv_heads, 2048);
    std::mt19937 rng(9001u);

    const std::size_t ws_bytes = std::max(
        causal_softmax_attention_workspace_capacity_bytes(
            geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 2, 1, 8, sms),
        causal_softmax_attention_ragged_workspace_capacity_bytes(
            geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 1, 1024, 1, 2, sms));
    OwnedArena owned_ws(dev, ws_bytes + 64 * 1024 * 1024);
    MemoryArena& workspace = owned_ws.arena;

    // Populate row 0 (520 tokens) and row 1 (95 tokens) via ragged causal_softmax_attention!
    {
        const int len0 = 520, len1 = 95, total = len0 + len1;
        auto q_h = rand_bf16(rng, static_cast<std::size_t>(total) * q_heads * kD);
        auto k_h = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        auto v_h = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        std::vector<std::int32_t> pos_h(total), tok2seq_h(total);
        for (int i = 0; i < len0; ++i) {
            pos_h[i]     = i;
            tok2seq_h[i] = 0;
            oracle0.write_token(i, k_h, v_h, i);
        }
        for (int i = 0; i < len1; ++i) {
            pos_h[len0 + i]     = i;
            tok2seq_h[len0 + i] = 1;
            oracle1.write_token(i, k_h, v_h, len0 + i);
        }
        const std::vector<std::int32_t> cu_h  = {0, len0, total};
        const std::vector<std::int32_t> sl_h  = {len0, len1};
        const std::vector<std::int32_t> row_h = {0, 1};

        auto scope = workspace.scope();
        Tensor q_d   = workspace.alloc(DType::BF16, {kD, q_heads, total});
        Tensor k_d   = workspace.alloc(DType::BF16, {kD, kv_heads, total});
        Tensor v_d   = workspace.alloc(DType::BF16, {kD, kv_heads, total});
        Tensor p_d   = workspace.alloc(DType::I32, {total});
        Tensor cu_d  = workspace.alloc(DType::I32, {3});
        Tensor sl_d  = workspace.alloc(DType::I32, {2});
        Tensor t2s_d = workspace.alloc(DType::I32, {total});
        Tensor r_d   = workspace.alloc(DType::I32, {2});
        Tensor o_d   = workspace.alloc(DType::BF16, {kD, q_heads, total});
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(cu_d.data, cu_h.data(), cu_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sl_d.data, sl_h.data(), sl_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(t2s_d.data, tok2seq_h.data(), tok2seq_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, row_h.data(), row_h.size() * 4, cudaMemcpyHostToDevice, stream));

        RaggedSequenceView ragged{cu_d, sl_d, t2s_d, std::span<const std::int32_t>(cu_h)};
        causal_softmax_attention(q_d, k_d, v_d, ragged, p_d, r_d, geom, scale, cache.batch_view(),
                                 bucket, workspace, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> ref0, ref1;
        oracle0.attention(q_h, len0 - 1, len0 - 1, q_heads, scale, ref0);
        oracle1.attention(q_h, total - 1, len1 - 1, q_heads, scale, ref1);
        check_close("Ragged seg0(520)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (len0 - 1) * q_heads * kD,
                                               o_h.begin() + len0 * q_heads * kD),
                    ref0, 0.015, 0.005);
        check_close("Ragged seg1(95)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (total - 1) * q_heads * kD,
                                               o_h.begin() + total * q_heads * kD),
                    ref1, 0.015, 0.005);
    }

    // Batched B=2 decode W=1 & verify W=8 (both live, AND with row 1 inert valid=0!).
    for (int width : {1, 8}) {
        for (bool inert_row1 : {false, true}) {
            auto q_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * q_heads * kD);
            auto k_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            auto v_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            const int base0 = inert_row1 ? (width == 1 ? 521 : 530) : (width == 1 ? 520 : 522);
            const int base1 = (width == 1 ? 95 : 96);
            std::vector<std::int32_t> pos_h(2 * width, -1);
            for (int w = 0; w < width; ++w) {
                pos_h[w] = base0 + w;
                oracle0.write_token(base0 + w, k_h, v_h, w);
                if (!inert_row1) {
                    pos_h[width + w] = base1 + w;
                    oracle1.write_token(base1 + w, k_h, v_h, width + w);
                }
            }
            const std::vector<std::int32_t> valid_h = {width, inert_row1 ? 0 : width};
            const std::vector<std::int32_t> rows_h  = {0, 1};

            auto scope = workspace.scope();
            Tensor q_d  = workspace.alloc(DType::BF16, {kD, q_heads, width, 2});
            Tensor k_d  = workspace.alloc(DType::BF16, {kD, kv_heads, width, 2});
            Tensor v_d  = workspace.alloc(DType::BF16, {kD, kv_heads, width, 2});
            Tensor p_d  = workspace.alloc(DType::I32, {width, 2});
            Tensor vc_d = workspace.alloc(DType::I32, {2});
            Tensor r_d  = workspace.alloc(DType::I32, {2});
            Tensor o_d  = workspace.alloc(DType::BF16, {kD, q_heads, width, 2});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(vc_d.data, valid_h.data(), 8, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, rows_h.data(), 8, cudaMemcpyHostToDevice, stream));

            causal_softmax_attention(q_d, k_d, v_d, p_d, vc_d, r_d, geom, scale, cache.batch_view(),
                                     bucket, workspace, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_h.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> ref0;
            oracle0.attention(q_h, width - 1, base0 + width - 1, q_heads, scale, ref0);
            const std::size_t off0 = static_cast<std::size_t>(width - 1) * q_heads * kD;
            std::string tag = "B2 W=" + std::to_string(width) + (inert_row1 ? " inert1" : " live");
            check_close((tag + " row0").c_str(),
                        std::vector<__nv_bfloat16>(o_h.begin() + off0, o_h.begin() + off0 + q_heads * kD),
                        ref0, 0.015, 0.005);
            if (!inert_row1) {
                std::vector<float> ref1;
                oracle1.attention(q_h, 2 * width - 1, base1 + width - 1, q_heads, scale, ref1);
                const std::size_t off1 = static_cast<std::size_t>(2 * width - 1) * q_heads * kD;
                check_close((tag + " row1").c_str(),
                            std::vector<__nv_bfloat16>(o_h.begin() + off1,
                                                       o_h.begin() + off1 + q_heads * kD),
                            ref1, 0.015, 0.005);
            } else {
                // Verify inert row outputs are exactly zero!
                const std::size_t off1 = static_cast<std::size_t>(width) * q_heads * kD;
                for (std::size_t i = off1; i < o_h.size(); ++i) {
                    if (__bfloat162float(o_h[i]) != 0.0f)
                        throw std::runtime_error(tag + ": inert row output not zero");
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        DeviceContext ctx(0);
        const auto& prop = ctx.properties();
        std::printf("Running ninfer_int4_v100_test on %s (SM %d.%d, %d SMs)\n", prop.name,
                    prop.major, prop.minor, prop.multiProcessorCount);
        run_single_seq_suite(ctx, 24, 4);
        run_single_seq_suite(ctx, 16, 2);
        run_multibatch_and_ragged_suite(ctx);

        std::printf("ALL ninfer_int4_v100_test PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
