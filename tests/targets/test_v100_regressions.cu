#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "common/testing/attention/reference.h"
#include "common/testing/linear/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "common/testing/prng.h"
#include "common/testing/residual/reference.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/rope.h"
#include "ninfer/eplb/types.h"
#include "ninfer/ops/weight_preparer.h"
#include "../ops/common/poison_arena.cuh"
#include "../ops/common/test_support.h"
#include "../ops/moe/moe_test_helpers.cuh"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

DeviceContext& v100_dev() {
    static DeviceContext ctx(0);
    return ctx;
}

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

std::uint8_t encode_fp8_e4m3(float v) { return detail::float_to_fp8_e4m3fn_rn(v); }

std::vector<std::int32_t> iota_rows(std::int32_t n) {
    std::vector<std::int32_t> r(static_cast<std::size_t>(n));
    std::iota(r.begin(), r.end(), 0);
    return r;
}

} // namespace

// Regression #1: Prepared VoltaQpn Q4_G64_FP16 shared expert (T=1 and T=9).
TEST_CASE("v100 regression: prepared Q4_G64_FP16 shared expert matches FP64 reference") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 2048;
    constexpr std::int32_t I = 512;

    auto gu = make_test_weight(dev, QType::Q4_G64_FP16, 2 * I, H, 0x1101ULL, 0.25F);
    auto dn = make_test_weight(dev, QType::Q4_G64_FP16, H, I, 0x1102ULL, 0.25F);
    prepare_test_weight(gu, exec, WeightUsage::LinearMatrix, 0U);
    prepare_test_weight(dn, exec, WeightUsage::LinearMatrix, 0U);
    dev.synchronize();
    REQUIRE(gu.weight.prepared.storage_tag != 0U);
    REQUIRE(dn.weight.prepared.storage_tag != 0U);

    RoutedMoeSpec mspec{};
    mspec.ffn.hidden         = H;
    mspec.ffn.intermediate   = I;
    mspec.ffn.gate_up_qtype  = QType::BF16;
    mspec.ffn.down_qtype     = QType::BF16;
    mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
    mspec.ffn.down_layout    = QuantLayout::Contiguous;
    mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
    mspec.experts            = 1;
    mspec.top_k              = 1;

    SharedExpertSpec sspec{};
    sspec.kind               = SharedExpertKind::Unscaled;
    sspec.ffn.hidden         = H;
    sspec.ffn.intermediate   = I;
    sspec.ffn.gate_up_qtype  = QType::Q4_G64_FP16;
    sspec.ffn.down_qtype     = QType::Q4_G64_FP16;
    sspec.ffn.gate_up_layout = QuantLayout::RowSplit;
    sspec.ffn.down_layout    = QuantLayout::RowSplit;
    sspec.ffn.activation     = mspec.ffn.activation;

    SharedExpertTerm sterm{};
    sterm.kind            = SharedExpertKind::Unscaled;
    sterm.weights.gate_up = gu.weight;
    sterm.weights.down    = dn.weight;

    MoeExpertsView empty_experts{};
    ExpertRoutes empty_routes{};
    ExpertSubset empty_subset{};
    empty_subset.kind = ExpertSubsetKind::None;

    const auto gu_rows = iota_rows(I);
    const auto dn_rows = iota_rows(H);

    for (const std::int32_t T : {1, 9}) {
        CAPTURE(T);
        auto h_x = make_host_bf16(static_cast<std::size_t>(H) * T, 0x1110ULL + T);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * T * 2U);
        h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

        Tensor t_x(d_x.span(), DType::BF16, {H, T});
        Tensor t_out(d_out.span(), DType::BF16, {H, T});

        const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
            mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
        WorkspaceArena ws(d_ws.span());

        routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                   MoeEpilogue::Write, t_out, ws, exec);
        dev.synchronize();

        std::vector<std::uint16_t> h_out(static_cast<std::size_t>(H) * T);
        CUDA_CHECK(
            cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U, cudaMemcpyDeviceToHost));

        std::vector<double> ref_mid;
        reference_linear_swiglu_f64(gu.host_view, h_x.data(), T, nullptr, 0.0F, gu_rows, ref_mid);
        std::vector<std::uint16_t> mid_bf16(ref_mid.size());
        for (std::size_t i = 0; i < ref_mid.size(); ++i) {
            mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(ref_mid[i]));
        }
        std::vector<double> ref_out;
        reference_linear_f64(dn.host_view, mid_bf16.data(), T, nullptr, nullptr, dn_rows, ref_out);

        const auto m = compare_bf16_vs_f64(h_out, ref_out);
        CHECK(m.rel_l2 < 0.03);
    }
}

// Regressions #2 & #3: Prepared FP8/Q8 SwiGLU with N=2080 (N%32==0, N%64!=0) across HMMA & cuBLAS.
TEST_CASE("v100 regression: prepared FP8 and Q8 SwiGLU with N%32==0 N%64!=0") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t N = 2080;
    constexpr std::int32_t K = 2048;
    const auto rows          = iota_rows(N / 2);

    for (const QType qt : {QType::FP8_E4M3FN_ROW_BF16, QType::Q8_G32_FP16}) {
        CAPTURE(static_cast<int>(qt));
        auto wb = make_test_weight(dev, qt, N, K, 0x2200ULL + static_cast<int>(qt), 0.25F);
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        for (const std::int32_t T : {2, 16, 17, 32, 33}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0x2220ULL + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(N / 2) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {N / 2, T});

            const std::size_t ws_bytes = linear_swiglu_workspace_capacity_bytes(
                qt, wb.weight.layout, N, K, ActivationPolicy::A16Only, T, T, false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            linear_swiglu(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, nullptr,
                          0.0F);
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(N / 2) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));

            std::vector<double> ref;
            reference_linear_swiglu_f64(wb.host_view, h_x.data(), T, nullptr, 0.0F, rows, ref);
            const auto m = compare_bf16_vs_f64(h_out, ref);
            CHECK(m.rel_l2 < 0.02);
        }
    }
}

// Regression #4: GroupLimitedTopK with num_groups > 32 (E=128, num_groups=64, top_k_groups=1, top_k=2).
TEST_CASE("v100 regression: GroupLimitedTopK enforces group eligibility for num_groups > 32") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 64;
    constexpr std::int32_t E = 128;
    constexpr std::int32_t K = 2;
    constexpr std::int32_t T = 2;

    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T, 0U);
    for (int t = 0; t < T; ++t) {
        h_x[static_cast<std::size_t>(t) * H] = float_to_bf16_bits_rn(1.0F);
    }

    std::vector<std::uint16_t> h_ctrl(static_cast<std::size_t>(E) * H, 0U);
    std::vector<float> h_bias(E, 0.0F);
    // Group 0 (e=0,1): sigmoid(0)+bias = [0.90, 0.80] -> sum 1.70 (wins group selection)
    // Group 1 (e=2,3): sigmoid(0)+bias = [0.95, 0.10] -> sum 1.05 (higher single expert 0.95)
    h_bias[0] = 0.40F;
    h_bias[1] = 0.30F;
    h_bias[2] = 0.45F;
    h_bias[3] = -0.40F;
    for (int e = 4; e < E; ++e) { h_bias[e] = -0.25F; }

    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
    DeviceBuffer d_ctrl(dev.device_id(), h_ctrl.size() * 2U);
    DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 4U);
    DeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(K) * T * 4U);
    DeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(K) * T * 4U);
    h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);
    h2d_sync(d_ctrl.data(), h_ctrl.data(), h_ctrl.size() * 2U);
    h2d_sync(d_bias.data(), h_bias.data(), h_bias.size() * 4U);

    MoeRoutingSpec spec{};
    spec.kind         = MoeRoutingKind::GroupLimitedTopK;
    spec.hidden       = H;
    spec.experts      = E;
    spec.top_k        = K;
    spec.num_groups   = 64;
    spec.top_k_groups = 1;
    spec.renormalize  = true;

    Weight ctrl_w{};
    ctrl_w.qtype         = QType::BF16;
    ctrl_w.layout        = QuantLayout::Contiguous;
    ctrl_w.n             = E;
    ctrl_w.k             = H;
    ctrl_w.memory_kind   = MemoryKind::Device;
    ctrl_w.device_id     = dev.device_id();
    ctrl_w.qdata         = d_ctrl.data();
    ctrl_w.payload       = d_ctrl.data();
    ctrl_w.payload_bytes = d_ctrl.size();

    MoeRoutingInputs inputs{};
    inputs.control         = ctrl_w;
    inputs.correction_bias = Tensor(d_bias.span(), DType::FP32, {E});

    ExpertRoutes routes{};
    routes.ids          = Tensor(d_ids.span(), DType::I32, {K, T});
    routes.coefficients = Tensor(d_wts.span(), DType::FP32, {K, T});

    const std::size_t ws_bytes = route_tokens_workspace_capacity_bytes(spec, 1, T);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
    WorkspaceArena ws(d_ws.span());

    Tensor t_x(d_x.span(), DType::BF16, {H, T});
    route_tokens(t_x, spec, inputs, routes, nullptr, ws, exec);
    dev.synchronize();

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(K) * T);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids.data(), h_ids.size() * 4U, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        CHECK(h_ids[t * K + 0] == 0);
        CHECK(h_ids[t * K + 1] == 1);
    }
}

// Regression #5: Q8_G32_FP16 HMMA handles large FP16 scales (scale=1024, code=64 -> 65536 > FP16 max).
TEST_CASE("v100 regression: Q8_G32_FP16 HMMA avoids FP16 scale*code overflow") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t N = 2048;
    // Exercise ordinary HMMA (K=2048), thin-M HMMA (T=17,32), AND Split-K HMMA (K=4096, T=2)
    // with varying per-row large scales (512.0 and 1024.0) to verify shuffle lane mapping.
    for (const std::int32_t K : {2048, 4096}) {
        CAPTURE(K);
        auto wb = make_test_weight(dev, QType::Q8_G32_FP16, N, K, 0x5501ULL + K, 0.25F);
        const std::uint64_t shape[]{static_cast<std::uint64_t>(N), static_cast<std::uint64_t>(K)};
        const auto geom = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, shape);
        std::fill(wb.host_bytes.begin(), wb.host_bytes.end(), std::uint8_t{0});
        const std::size_t groups   = geom.padded_columns / 32U;
        auto* codes                = reinterpret_cast<std::int8_t*>(wb.host_bytes.data());
        auto* scales               = reinterpret_cast<std::uint16_t*>(wb.host_bytes.data() + geom.scale_offset);
        const std::uint16_t sc1024 = detail::float_to_fp16_bits_rn(1024.0F);
        const std::uint16_t sc512  = detail::float_to_fp16_bits_rn(512.0F);
        for (int r = 0; r < N; ++r) {
            codes[static_cast<std::size_t>(r) * geom.padded_columns + 0] = 64;
            scales[static_cast<std::size_t>(r) * groups + 0]             = (r & 1) ? sc512 : sc1024;
        }
        h2d_sync(wb.dev_buf.data(), wb.host_bytes.data(), wb.host_bytes.size());
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        for (const std::int32_t T : {2, 17, 32}) {
            CAPTURE(T);
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(K) * T, 0U);
            for (int t = 0; t < T; ++t) {
                h_x[static_cast<std::size_t>(t) * K + 0] = float_to_bf16_bits_rn(1.0F);
            }
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(N) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {N, T});
            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb.weight.layout, N, K, ActivationPolicy::A16Only, T, T, false,
                false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 4U << 20));
            WorkspaceArena ws(d_ws.span());

            linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, {});
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(N) * T);
            CUDA_CHECK(
                cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    const float v   = bf16_bits_to_float(h_out[static_cast<std::size_t>(t) * N + r]);
                    const float exp = (r & 1) ? 32768.0F : 65536.0F;
                    REQUIRE(std::isfinite(v));
                    REQUIRE(std::fabs(v - exp) <= 512.0F);
                }
            }
        }
    }
}

// Regression #6: Indexer produces valid distinct block IDs when scores are NaN (C=33, top_k=32).
TEST_CASE("v100 regression: sparse_block_indexer handles NaN scores without uninitialized slots") {
    auto& dev       = v100_dev();
    const auto exec = dev.compute_view();

    SparseBlockIndexerGeometry geom{};
    geom.head_dim      = 128;
    geom.index_heads   = 4;
    geom.block_tokens  = 4;
    geom.top_k         = 32;
    geom.weighted      = true;
    geom.hadamard_keys = false;

    constexpr std::uint32_t max_pages = 4;
    constexpr std::uint32_t bpp       = 16;
    const std::size_t page_bytes      = align256(static_cast<std::size_t>(bpp) * 128U * 2U);
    DeviceBuffer arena(dev.device_id(), max_pages * page_bytes);
    std::vector<std::uint16_t> h_keys(max_pages * page_bytes / 2U, 0x7F80U);
    h2d_sync(arena.data(), h_keys.data(), arena.size());

    std::vector<std::int32_t> h_pt(max_pages);
    for (std::uint32_t p = 0; p < max_pages; ++p) {
        h_pt[p] = static_cast<std::int32_t>((static_cast<std::uint64_t>(p) * page_bytes) >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * 4U);
    h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.size());

    PagedKvTrackView track{};
    track.arena_base        = arena.span();
    track.page_table        = Tensor(pt_buf.span(), DType::I32, {static_cast<int>(max_pages), 1});
    track.block_tokens      = 64;
    track.max_pages_per_seq = max_pages;
    track.residency         = context::TrackResidency::DeviceResident;
    track.num_planes        = 1;
    track.planes[0]         = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128,
                                             1, 1, 1};

    std::vector<std::uint16_t> h_q(128U * 4U, float_to_bf16_bits_rn(1.0F));
    std::vector<float> h_w(4U, 0.0F);
    std::int32_t h_pos = 33 * 4 - 1;
    std::int32_t h_row = 0;

    DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
    DeviceBuffer d_w(dev.device_id(), h_w.size() * 4U);
    DeviceBuffer d_pos(dev.device_id(), 4U);
    DeviceBuffer d_row(dev.device_id(), 4U);
    DeviceBuffer d_ids(dev.device_id(), 32U * 4U);
    DeviceBuffer d_cnt(dev.device_id(), 4U);
    h2d_sync(d_q.data(), h_q.data(), d_q.size());
    h2d_sync(d_w.data(), h_w.data(), d_w.size());
    h2d_sync(d_pos.data(), &h_pos, 4U);
    h2d_sync(d_row.data(), &h_row, 4U);

    Tensor t_q(d_q.span(), DType::BF16, {128, 4, 1, 1});
    Tensor t_w(d_w.span(), DType::FP32, {4, 1, 1});
    Tensor t_pos(d_pos.span(), DType::I32, {1, 1});
    Tensor t_row(d_row.span(), DType::I32, {1});

    SparseBlockSelection sel{};
    sel.block_ids    = Tensor(d_ids.span(), DType::I32, {32, 1, 1});
    sel.block_counts = Tensor(d_cnt.span(), DType::I32, {1, 1});

    const std::size_t ws_bytes = sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, 1);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
    WorkspaceArena ws(d_ws.span());

    sparse_block_indexer(t_q, t_w, track, 0U, t_pos, Tensor{}, t_row, geom, ws, sel, exec);
    dev.synchronize();

    std::int32_t cnt = 0;
    std::vector<std::int32_t> ids(32);
    CUDA_CHECK(cudaMemcpy(&cnt, d_cnt.data(), 4U, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ids.data(), d_ids.data(), ids.size() * 4U, cudaMemcpyDeviceToHost));
    CHECK(cnt == 32);
    std::set<std::int32_t> uniq;
    for (int i = 0; i < cnt; ++i) {
        CHECK(ids[i] >= 0);
        CHECK(ids[i] < 33);
        uniq.insert(ids[i]);
    }
    CHECK(uniq.size() == 32U);
}

// Regression #8: Unsupported shared-expert QType throws std::invalid_argument instead of returning 0.
TEST_CASE("v100 regression: unsupported shared-expert QType throws invalid_argument") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 256;
    constexpr std::int32_t I = 128;

    auto gu = make_test_weight(dev, QType::INT4_ROW_FP32, 2 * I, H, 0x8801ULL, 0.25F);
    auto dn = make_test_weight(dev, QType::INT4_ROW_FP32, H, I, 0x8802ULL, 0.25F);

    RoutedMoeSpec mspec{};
    mspec.ffn.hidden         = H;
    mspec.ffn.intermediate   = I;
    mspec.ffn.gate_up_qtype  = QType::BF16;
    mspec.ffn.down_qtype     = QType::BF16;
    mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
    mspec.ffn.down_layout    = QuantLayout::Contiguous;
    mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
    mspec.experts            = 1;
    mspec.top_k              = 1;

    SharedExpertTerm sterm{};
    sterm.kind            = SharedExpertKind::Unscaled;
    sterm.weights.gate_up = gu.weight;
    sterm.weights.down    = dn.weight;

    MoeExpertsView empty_experts{};
    ExpertRoutes empty_routes{};
    ExpertSubset empty_subset{};
    empty_subset.kind = ExpertSubsetKind::None;

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(H) * 2U);
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * 2U);
    DeviceBuffer d_ws(dev.device_id(), 1U << 20);
    Tensor t_x(d_x.span(), DType::BF16, {H, 1});
    Tensor t_out(d_out.span(), DType::BF16, {H, 1});
    WorkspaceArena ws(d_ws.span());

    CHECK_THROWS_AS(routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                               MoeEpilogue::Write, t_out, ws, exec),
                    std::invalid_argument);
}

// Regression #9: QSA Fp8G128 K with UE8M0 exponent gap > 32 preserves second group's logit contribution.
TEST_CASE("v100 regression: QSA Fp8G128 K preserves second group across >32 UE8M0 scale gap") {
    auto& dev       = v100_dev();
    const auto exec = dev.compute_view();

    AttentionHeadGeometry geom{};
    geom.query_heads = 4;
    geom.kv_heads    = 1;
    geom.head_dim    = 256;

    AttentionKvFormat fmt{};
    fmt.k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_unquantized_dtype = DType::FP16;
    fmt.block_tokens        = 64;

    const std::size_t rows_p = 64U;
    const std::size_t k_b    = align256(rows_p * 256U);
    const std::size_t v_b    = align256(rows_p * 256U);
    const std::size_t ks_b   = align256(rows_p * 2U);
    const std::size_t vs_b   = align256(rows_p * 2U);
    const std::size_t pbytes = k_b + v_b + ks_b + vs_b;

    auto run_with_sc0 = [&](std::uint8_t sc0_val, std::int32_t T) -> std::vector<float> {
        std::vector<std::uint8_t> h_page(pbytes, 0U);
        // Token 0 K: code[0..127]=0 with scale sc0_val, code[128]=256.0 with sc1=119 -> K[128]=1.0
        h_page[0 * 256U + 128U] = encode_fp8_e4m3(256.0F);
        h_page[k_b + v_b + 0]   = sc0_val;
        h_page[k_b + v_b + 1]   = 119U;
        // Token 1 K: all 0
        h_page[k_b + v_b + 2] = 127U;
        h_page[k_b + v_b + 3] = 127U;
        // Token 0 V = +1.0, Token 1 V = -1.0
        const std::uint8_t fp8_p1 = encode_fp8_e4m3(1.0F);
        const std::uint8_t fp8_m1 = encode_fp8_e4m3(-1.0F);
        for (int d = 0; d < 256; ++d) {
            h_page[k_b + 0 * 256U + d] = fp8_p1;
            h_page[k_b + 1 * 256U + d] = fp8_m1;
        }
        h_page[k_b + v_b + ks_b + 0] = 127U;
        h_page[k_b + v_b + ks_b + 1] = 127U;
        h_page[k_b + v_b + ks_b + 2] = 127U;
        h_page[k_b + v_b + ks_b + 3] = 127U;

        DeviceBuffer arena(dev.device_id(), pbytes);
        h2d_sync(arena.data(), h_page.data(), pbytes);
        std::int32_t pt0 = 0;
        DeviceBuffer pt_buf(dev.device_id(), 4U);
        h2d_sync(pt_buf.data(), &pt0, 4U);

        PagedKvTrackView main_track{};
        main_track.arena_base        = arena.span();
        main_track.page_table        = Tensor(pt_buf.span(), DType::I32, {1, 1});
        main_track.block_tokens      = 64;
        main_track.max_pages_per_seq = 1;
        main_track.residency         = context::TrackResidency::DeviceResident;
        main_track.num_planes        = 4;
        main_track.planes[0] = PagedPlaneView{0, 0, DType::FP8_E4M3FN, fmt.k_quant, 256, 1, 1, 1};
        main_track.planes[1] = PagedPlaneView{k_b, 0, DType::FP8_E4M3FN, fmt.v_quant, 256, 1, 1, 1};
        main_track.planes[2] =
            PagedPlaneView{k_b + v_b, 0, DType::U8, fmt.k_quant, 2, 1, 1, 1};
        main_track.planes[3] =
            PagedPlaneView{k_b + v_b + ks_b, 0, DType::U8, fmt.v_quant, 2, 1, 1, 1};

        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(T) * 4U * 256U, 0U);
        for (int q = 0; q < T; ++q) {
            for (int h = 0; h < 4; ++h) {
                h_q[(static_cast<std::size_t>(q) * 4U + h) * 256U + 128U] =
                    float_to_bf16_bits_rn(256.0F);
            }
        }
        std::vector<std::uint16_t> h_gate(h_q.size(), 0U);
        std::vector<std::int32_t> h_pos(T, 1);
        std::vector<std::int32_t> h_bcounts(T, 0);
        std::vector<std::int32_t> h_bids(static_cast<std::size_t>(T) * 512U, 0);
        std::int32_t h_row = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_gate(dev.device_id(), h_gate.size() * 2U);
        DeviceBuffer d_out(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_row(dev.device_id(), 4U);
        DeviceBuffer d_bc(dev.device_id(), h_bcounts.size() * 4U);
        DeviceBuffer d_bi(dev.device_id(), h_bids.size() * 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_gate.data(), h_gate.data(), d_gate.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_row.data(), &h_row, 4U);
        h2d_sync(d_bc.data(), h_bcounts.data(), d_bc.size());
        h2d_sync(d_bi.data(), h_bids.data(), d_bi.size());

        Tensor t_q(d_q.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_gate(d_gate.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_out(d_out.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_pos(d_pos.span(), DType::I32, {T, 1});
        Tensor t_row(d_row.span(), DType::I32, {1});

        SparseBlockSelection sel{};
        sel.block_ids    = Tensor(d_bi.span(), DType::I32, {512, T, 1});
        sel.block_counts = Tensor(d_bc.span(), DType::I32, {T, 1});

        const std::size_t ws_bytes = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, T, T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
        WorkspaceArena ws(d_ws.span());

        qsa_sparse_gqa(t_q, t_gate, main_track, 0U, t_pos, Tensor{}, t_row, sel, geom, ws, t_out,
                       exec);
        dev.synchronize();

        std::vector<std::uint16_t> h_out(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        std::vector<float> res(h_out.size());
        for (std::size_t i = 0; i < h_out.size(); ++i) { res[i] = bf16_bits_to_float(h_out[i]); }
        return res;
    };

    // Test decode (T=1,16) AND union prefill (T=128 -> 16 tiles * 1 kv_head >= 16):
    // gap=33 (sc0=152, sc1=119) MUST match gap=0 (sc0=119, sc1=119)!
    for (const std::int32_t T : {1, 16, 128}) {
        CAPTURE(T);
        const auto ref_gap0  = run_with_sc0(119U, T);
        const auto got_gap33 = run_with_sc0(152U, T);
        CHECK(std::fabs(ref_gap0[0]) > 0.15F);
        REQUIRE(ref_gap0.size() == got_gap33.size());
        for (std::size_t i = 0; i < ref_gap0.size(); ++i) {
            CHECK(std::isfinite(got_gap33[i]));
            CHECK(std::fabs(got_gap33[i] - ref_gap0[i]) < 0.02F);
        }
    }
}

TEST_CASE("v100 regression: NVFP4 direct small-T (T=1..4) H=2048 I=512 K=8 accuracy and edge cases") {
    using namespace ninfer::test::moe_util;
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H   = 2048;
    constexpr int I   = 512;
    constexpr int E   = 16;
    constexpr int K   = 8;
    constexpr auto layout    = QuantLayout::BatchedBlockScaleK16M128x4;
    constexpr auto sh_layout = QuantLayout::BlockScaleK16M128x4;

    for (const QType qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        CAPTURE(static_cast<int>(qt));
        constexpr int phys_e = E - 2;
        auto gu = DeviceSyntheticBank::create(dev, qt, layout, phys_e, 2 * I, H, 0xA101ULL + static_cast<int>(qt), 0.22F);
        auto dn = DeviceSyntheticBank::create(dev, qt, layout, phys_e, H, I, 0xA201ULL + static_cast<int>(qt), 0.22F);
        auto sh_gu = DeviceSyntheticBank::create(dev, qt, sh_layout, 1, 2 * I, H, 0xA301ULL + static_cast<int>(qt), 0.20F);
        auto sh_dn = DeviceSyntheticBank::create(dev, qt, sh_layout, 1, H, I, 0xA401ULL + static_cast<int>(qt), 0.20F);

        std::vector<std::uint32_t> h_perm(E);
        for (int e = 0; e < E; ++e) {
            h_perm[e] = (e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX;
        }
        DeviceBuffer d_perm(dev.device_id(), h_perm.size() * sizeof(std::uint32_t));
        h2d_sync(d_perm.data(), h_perm.data(), d_perm.size());
        gu.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());
        dn.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());

        RoutedMoeSpec spec{};
        spec.experts            = E;
        spec.top_k              = K;
        spec.ffn.hidden         = H;
        spec.ffn.intermediate   = I;
        spec.ffn.gate_up_qtype  = qt;
        spec.ffn.down_qtype     = qt;
        spec.ffn.gate_up_layout = layout;
        spec.ffn.down_layout    = layout;
        spec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
        spec.ffn.down_policy    = ActivationPolicy::AllowA4;
        spec.ffn.activation     = {MoeActivationKind::SwiGlu};

        MoeExpertsView experts{};
        experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, static_cast<std::uint32_t>(E),
                        MemoryKind::Device, dev.device_id()};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, h_perm.data(),
                                   static_cast<std::uint32_t>(E)};

        struct CaseCfg {
            int T;
            ExpertSubsetKind subset;
            SharedExpertKind shared;
            MoeEpilogue epilogue;
            bool out_of_place_res;
            DType out_dtype;
        };
        const std::array<CaseCfg, 6> cases{{
            {1, ExpertSubsetKind::All, SharedExpertKind::Scaled, MoeEpilogue::Write, false, DType::BF16},
            {2, ExpertSubsetKind::MaskOnes, SharedExpertKind::Unscaled, MoeEpilogue::AddResidual, false, DType::BF16},
            {3, ExpertSubsetKind::MaskZeros, SharedExpertKind::Scaled, MoeEpilogue::AddResidual, true, DType::FP32},
            {4, ExpertSubsetKind::ReplicaGated, SharedExpertKind::Scaled, MoeEpilogue::AddResidual, true, DType::BF16},
            {4, ExpertSubsetKind::All, SharedExpertKind::None, MoeEpilogue::Write, false, DType::FP32},
            {3, ExpertSubsetKind::All, SharedExpertKind::Scaled, MoeEpilogue::Write, false, DType::BF16},
        }};

        for (const auto& cfg : cases) {
            const int T = cfg.T;
            CAPTURE(T);
            CAPTURE(static_cast<int>(cfg.subset));
            CAPTURE(static_cast<int>(cfg.shared));
            CAPTURE(static_cast<int>(cfg.epilogue));
            CAPTURE(cfg.out_of_place_res);
            CAPTURE(static_cast<int>(cfg.out_dtype));

            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(uniform_f32(seq++, 0xB100ULL + T * 13, -0.75F, 0.75F));
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                float wsum = 0.0F;
                for (int j = 0; j < K; ++j) {
                    h_ids[t * K + j] = (t * 5 + j * 3) % E;
                    h_wts[t * K + j] = 0.1F + 0.08F * static_cast<float>((t * 3 + j) % 7);
                    wsum += h_wts[t * K + j];
                }
                for (int j = 0; j < K; ++j) { h_wts[t * K + j] /= wsum; }
            }
            std::vector<float> h_sh_coeff(T);
            for (int t = 0; t < T; ++t) {
                constexpr float kCoeffs[4]{0.25F, 0.875F, -0.625F, 1.375F};
                h_sh_coeff[t] = kCoeffs[t];
            }
            std::vector<std::uint32_t> h_mask(E, 0U);
            if (cfg.subset == ExpertSubsetKind::ReplicaGated) {
                for (int e = 0; e < E; ++e) {
                    h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0);
                }
            } else {
                for (int e = 0; e < E; ++e) { h_mask[e] = (e % 3 == 0) ? 1U : 0U; }
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            DeviceBuffer d_mask(dev.device_id(), h_mask.size() * 4U);
            DeviceBuffer d_shc(dev.device_id(), h_sh_coeff.size() * 4U);
            DeviceBuffer d_hits(dev.device_id(), 2U * E * 4U);
            DeviceBuffer d_bank(dev.device_id(), 4U);
            DeviceBuffer d_vtok(dev.device_id(), 2U * 4U);
            constexpr std::uint32_t kCoactCap = 6U;
            DeviceBuffer d_coact(dev.device_id(), static_cast<std::size_t>(kCoactCap) * K * 4U);
            const std::size_t out_bytes =
                static_cast<std::size_t>(T) * H * dtype_size(cfg.out_dtype);
            test_util::CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            DeviceBuffer d_res(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());
            h2d_sync(d_mask.data(), h_mask.data(), d_mask.size());
            h2d_sync(d_shc.data(), h_sh_coeff.data(), d_shc.size());
            const std::uint32_t sel_bank = 1U;
            h2d_sync(d_bank.data(), &sel_bank, 4U);
            CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
            CUDA_CHECK(cudaMemset(d_vtok.data(), 0, d_vtok.size()));
            CUDA_CHECK(cudaMemset(d_coact.data(), 0x55, d_coact.size()));

            std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
            if (cfg.epilogue == MoeEpilogue::AddResidual) {
                if (cfg.out_dtype == DType::BF16) {
                    std::vector<std::uint16_t> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i]     = float_to_bf16_bits_rn(uniform_f32(seq++, 0xC100ULL + T, -0.5F, 0.5F));
                        h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
                    }
                    h2d_sync(cfg.out_of_place_res ? d_res.data() : d_out.span().data, h_res.data(),
                             d_res.size());
                } else {
                    std::vector<float> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i]     = uniform_f32(seq++, 0xC100ULL + T, -0.5F, 0.5F);
                        h_res_f64[i] = static_cast<double>(h_res[i]);
                    }
                    h2d_sync(cfg.out_of_place_res ? d_res.data() : d_out.span().data, h_res.data(),
                             d_res.size());
                }
            }

            SharedExpertSpec sh_spec{};
            SharedExpertTerm sh_term{};
            if (cfg.shared != SharedExpertKind::None) {
                sh_spec.kind               = cfg.shared;
                sh_spec.ffn                = spec.ffn;
                sh_spec.ffn.gate_up_layout = sh_layout;
                sh_spec.ffn.down_layout    = sh_layout;
                sh_term.kind               = cfg.shared;
                sh_term.weights            = {sh_gu.dev_single_weight, sh_dn.dev_single_weight};
                if (cfg.shared == SharedExpertKind::Scaled) {
                    sh_term.coefficients = make_dev_tensor(d_shc, DType::FP32, {T});
                }
                sh_term.gate_up_policy = sh_spec.ffn.gate_up_policy;
                sh_term.down_policy    = sh_spec.ffn.down_policy;
            }

            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, sh_spec, cfg.subset, cfg.out_dtype, cfg.epilogue, 1, T);
            test_util::CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            poison_u8_ff(d_ws.span(), stream);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), cfg.out_dtype, {H, T});
            Tensor t_res = make_dev_tensor(d_res, cfg.out_dtype, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};
            ExpertSubset subset{cfg.subset,
                                cfg.subset != ExpertSubsetKind::All
                                    ? make_dev_tensor(d_mask, DType::U32, {E})
                                    : Tensor{}};
            MoeExecOptions opts{};
            opts.global_token_offset = 17U;
            if (cfg.epilogue == MoeEpilogue::AddResidual && cfg.out_of_place_res) {
                opts.aux_residual = &t_res;
            }
            opts.hit_counter = {
                reinterpret_cast<std::uint32_t*>(d_hits.data()),
                reinterpret_cast<const std::uint32_t*>(d_bank.data()),
                static_cast<std::uint32_t>(E),
                reinterpret_cast<std::uint32_t*>(d_vtok.data()),
                reinterpret_cast<std::int32_t*>(d_coact.data()),
                kCoactCap,
            };

            routed_moe(t_x, spec, experts, routes, subset, sh_term, cfg.epilogue, t_out, ws, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            HostSharedExpertRef hsh{cfg.shared,
                                    cfg.shared != SharedExpertKind::None ? &sh_gu.host.parent : nullptr,
                                    cfg.shared != SharedExpertKind::None ? &sh_dn.host.parent : nullptr,
                                    cfg.shared == SharedExpertKind::Scaled ? h_sh_coeff.data() : nullptr,
                                    spec.ffn.activation};
            std::vector<double> ref_out;
            std::vector<std::uint32_t> ref_hits;
            reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                     cfg.subset, h_mask.data(), hsh, cfg.epilogue,
                                     cfg.epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                                     nullptr, 1, static_cast<std::uint32_t>(T),
                                     opts.global_token_offset, ref_out, &ref_hits);

            if (cfg.out_dtype == DType::BF16) {
                std::vector<std::uint16_t> got(ref_out.size());
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                const auto m = compare_f64_vs_bf16(ref_out, got);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9995);
                CHECK(m.rel_l2 < 0.015);
            } else {
                std::vector<float> got(ref_out.size());
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                const auto m = compare_f64_vs_fp32(ref_out, got);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9999);
                CHECK(m.rel_l2 < 0.01);
            }

            std::vector<std::uint32_t> got_hits(2 * E);
            CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e) {
                CHECK(got_hits[e] == 0U);
                CHECK(got_hits[E + e] == ref_hits[e]);
            }
            std::uint32_t got_vtok[2]{};
            CUDA_CHECK(cudaMemcpy(got_vtok, d_vtok.data(), sizeof(got_vtok), cudaMemcpyDeviceToHost));
            CHECK(got_vtok[0] == 0U);
            CHECK(got_vtok[1] == static_cast<std::uint32_t>(T));
            std::vector<std::int32_t> got_coact(static_cast<std::size_t>(kCoactCap) * K);
            CUDA_CHECK(cudaMemcpy(got_coact.data(), d_coact.data(), d_coact.size(), cudaMemcpyDeviceToHost));
            for (int t = 0; t < static_cast<int>(kCoactCap); ++t) {
                for (int j = 0; j < K; ++j) {
                    const std::int32_t exp = (t < T) ? h_ids[t * K + j] : -1;
                    CHECK(got_coact[t * K + j] == exp);
                }
            }
        }

        {
            constexpr int T = 4;
            const float qnan = std::bit_cast<float>(kF32QuietNaN);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, kBf16QuietNaN);
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K, 0x7fffffff);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K, qnan);
            std::vector<float> h_shc(T, qnan);
            const std::vector<std::int32_t> h_vcols{0, 1, 0, 1};
            for (int t : {1, 3}) {
                h_shc[t] = (t == 1) ? 0.5F : -1.25F;
                for (int h = 0; h < H; ++h) {
                    h_x[static_cast<std::size_t>(t) * H + h] =
                        float_to_bf16_bits_rn(uniform_f32(seq++, 0xD100ULL + t, -0.75F, 0.75F));
                }
                for (int j = 0; j < K; ++j) {
                    h_ids[t * K + j] = (j == 6) ? -1 : ((j == 7) ? E : ((t * 3 + j) % phys_e));
                    h_wts[t * K + j] = (j >= 6) ? qnan : (0.125F + 0.02F * static_cast<float>(j));
                }
            }

            std::vector<std::int32_t> h_ids_ref = h_ids;
            std::replace(h_ids_ref.begin(), h_ids_ref.end(), E, -1);

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            DeviceBuffer d_shc(dev.device_id(), h_shc.size() * 4U);
            DeviceBuffer d_vcols(dev.device_id(), h_vcols.size() * 4U);
            DeviceBuffer d_limit(dev.device_id(), 4U);
            DeviceBuffer d_hits(dev.device_id(), 2U * E * 4U);
            DeviceBuffer d_bank(dev.device_id(), 4U);
            DeviceBuffer d_vtok(dev.device_id(), 2U * 4U);
            DeviceBuffer d_coact(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 2U;
            test_util::CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            DeviceBuffer d_aux(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());
            h2d_sync(d_shc.data(), h_shc.data(), d_shc.size());
            h2d_sync(d_vcols.data(), h_vcols.data(), d_vcols.size());
            const std::uint32_t sel_bank = 1U;
            h2d_sync(d_bank.data(), &sel_bank, 4U);

            SharedExpertSpec sh_spec{SharedExpertKind::Scaled, spec.ffn};
            sh_spec.ffn.gate_up_layout = sh_layout;
            sh_spec.ffn.down_layout    = sh_layout;
            SharedExpertTerm sh_term{SharedExpertKind::Scaled,
                                     {sh_gu.dev_single_weight, sh_dn.dev_single_weight},
                                     make_dev_tensor(d_shc, DType::FP32, {T}),
                                     sh_spec.ffn.gate_up_policy,
                                     sh_spec.ffn.down_policy};
            const HostSharedExpertRef hsh{SharedExpertKind::Scaled, &sh_gu.host.parent,
                                          &sh_dn.host.parent, h_shc.data(), spec.ffn.activation};

            constexpr std::uint32_t kOffset = 5U;
            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, sh_spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::AddResidual, 1, T);
            test_util::CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::BF16, {H, T});
            Tensor t_aux = make_dev_tensor(d_aux, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            MoeExecOptions opts{};
            opts.validity = {make_dev_tensor(d_vcols, DType::I32, {T}), 1,
                             make_dev_tensor(d_limit, DType::I32, {1}), kOffset};
            opts.aux_residual = &t_aux;
            opts.hit_counter  = {
                reinterpret_cast<std::uint32_t*>(d_hits.data()),
                reinterpret_cast<const std::uint32_t*>(d_bank.data()),
                static_cast<std::uint32_t>(E),
                reinterpret_cast<std::uint32_t*>(d_vtok.data()),
                reinterpret_cast<std::int32_t*>(d_coact.data()),
                static_cast<std::uint32_t>(T),
            };

            cudaGraph_t graph{};
            cudaGraphExec_t gexec{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            routed_moe(t_x, spec, experts, routes, {}, sh_term, MoeEpilogue::AddResidual, t_out, ws,
                       exec, opts);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            std::vector<std::uint16_t> h_aux(static_cast<std::size_t>(T) * H, 0x3F3FU);
            h_aux[0 * H + 0] = 0xFFFFU;
            h_aux[2 * H + 7] = 0x7FCDU;
            std::vector<double> h_aux_f64(h_aux.size());
            for (std::size_t i = 0; i < h_aux.size(); ++i) {
                h_aux_f64[i] = static_cast<double>(bf16_bits_to_float(h_aux[i]));
            }
            h2d_sync(d_aux.data(), h_aux.data(), d_aux.size());

            for (const int live : {4, 2, 0}) {
                CAPTURE(live);
                const std::int32_t lim_val = static_cast<std::int32_t>(kOffset) + live;
                CUDA_CHECK(cudaMemcpyAsync(d_limit.data(), &lim_val, 4U, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(d_hits.data(), 0, d_hits.size(), stream));
                CUDA_CHECK(cudaMemsetAsync(d_vtok.data(), 0, d_vtok.size(), stream));
                CUDA_CHECK(cudaMemsetAsync(d_coact.data(), 0x55, d_coact.size(), stream));
                poison_u8_ff(d_ws.span(), stream);
                poison_bf16_qnan(d_out.span(), stream);
                CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<double> ref_out;
                std::vector<std::uint32_t> ref_hits;
                reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids_ref.data(), h_wts.data(),
                                         ExpertSubsetKind::All, nullptr, hsh, MoeEpilogue::AddResidual,
                                         h_aux_f64.data(), h_vcols.data(), 1,
                                         static_cast<std::uint32_t>(live), 0U, ref_out, &ref_hits);

                std::vector<std::uint16_t> got(static_cast<std::size_t>(T) * H);
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                int inactive_mismatch = 0;
                std::vector<double> active_ref;
                std::vector<std::uint16_t> active_got;
                std::uint32_t expected_valid_toks = 0U;
                std::vector<int> valid_tok_list;
                for (int t = 0; t < T; ++t) {
                    const bool is_live = (t < live) && (h_vcols[t] > 0);
                    if (is_live) {
                        ++expected_valid_toks;
                        valid_tok_list.push_back(t);
                        for (int h = 0; h < H; ++h) {
                            active_ref.push_back(ref_out[static_cast<std::size_t>(t) * H + h]);
                            active_got.push_back(got[static_cast<std::size_t>(t) * H + h]);
                        }
                    } else {
                        for (int h = 0; h < H; ++h) {
                            if (got[static_cast<std::size_t>(t) * H + h] !=
                                h_aux[static_cast<std::size_t>(t) * H + h]) {
                                ++inactive_mismatch;
                            }
                        }
                    }
                }
                CHECK(inactive_mismatch == 0);
                if (!active_ref.empty()) {
                    const auto m = compare_f64_vs_bf16(active_ref, active_got);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine > 0.9995);
                    CHECK(m.rel_l2 < 0.015);
                }

                std::vector<std::uint32_t> got_hits(2 * E);
                CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
                for (int e = 0; e < E; ++e) {
                    CHECK(got_hits[e] == 0U);
                    CHECK(got_hits[E + e] == ref_hits[e]);
                }
                std::uint32_t got_vtok[2]{};
                CUDA_CHECK(cudaMemcpy(got_vtok, d_vtok.data(), sizeof(got_vtok), cudaMemcpyDeviceToHost));
                CHECK(got_vtok[0] == 0U);
                CHECK(got_vtok[1] == expected_valid_toks);

                std::vector<std::int32_t> got_coact(static_cast<std::size_t>(T) * K);
                CUDA_CHECK(cudaMemcpy(got_coact.data(), d_coact.data(), d_coact.size(), cudaMemcpyDeviceToHost));
                for (int s = 0; s < T; ++s) {
                    for (int j = 0; j < K; ++j) {
                        const std::int32_t exp =
                            (s < static_cast<int>(valid_tok_list.size()))
                                ? h_ids[valid_tok_list[s] * K + j]
                                : -1;
                        CHECK(got_coact[s * K + j] == exp);
                    }
                }
            }

            CUDA_CHECK(cudaGraphExecDestroy(gexec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
}

TEST_CASE("v100 regression: prepared VoltaQpn FP8 linear and split at T=16,17,24,32") {
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    struct Shape {
        std::int32_t n;
        std::int32_t k;
        std::array<std::int32_t, 3> split_rows;
    };
    const std::array<Shape, 3> shapes{{
        {2048, 4096, {512, 768, 768}},
        {4096, 2048, {1024, 1536, 1536}},
        {6144, 2048, {2048, 2048, 2048}},
    }};

    for (const auto& s : shapes) {
        CAPTURE(s.n);
        CAPTURE(s.k);
        auto wb = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, s.n, s.k,
                                   0xF800ULL + static_cast<std::uint64_t>(s.n) * 31ULL, 0.25F);
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        const auto h_bias = make_host_bf16(static_cast<std::size_t>(s.n), 0xF810ULL + s.n);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {s.n});

        const auto all_rows = iota_rows(s.n);

        for (const std::int32_t T : {16, 17, 24, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(s.k) * T, 0xF820ULL + s.n + T);
            auto h_res = make_host_bf16(static_cast<std::size_t>(s.n) * T, 0xF830ULL + s.n + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_res(dev.device_id(), h_res.size() * 2U);
            test_util::CanaryDeviceBuffer d_out(dev.device_id(),
                                                static_cast<std::size_t>(s.n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_res.data(), h_res.data(), d_res.size());

            Tensor t_x(d_x.span(), DType::BF16, {s.k, T});
            Tensor t_res(d_res.span(), DType::BF16, {s.n, T});
            Tensor t_out(d_out.span(), DType::BF16, {s.n, T});

            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::FP8_E4M3FN_ROW_BF16, wb.weight.layout, s.n, s.k,
                ActivationPolicy::A16Only, T, T, true, true);
            test_util::CanaryDeviceBuffer d_ws(dev.device_id(),
                                               std::max<std::size_t>(ws_bytes, 256U));
            poison_u8_ff(d_ws.span(), stream);
            WorkspaceArena ws(d_ws.span());

            linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, {&t_bias, &t_res});
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(s.n) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            std::vector<double> ref_lin;
            reference_linear_f64(wb.host_view, h_x.data(), T, h_bias.data(), h_res.data(),
                                 all_rows, ref_lin);
            const auto m_lin = compare_bf16_vs_f64(h_out, ref_lin);
            CHECK(m_lin.rel_l2 < 0.015);

            const std::int32_t s0 = s.split_rows[0];
            const std::int32_t s1 = s.split_rows[1];
            const std::int32_t s2 = s.split_rows[2];
            test_util::CanaryDeviceBuffer d_seg0(dev.device_id(),
                                                 static_cast<std::size_t>(s0) * T * 2U);
            test_util::CanaryDeviceBuffer d_seg12(dev.device_id(),
                                                  static_cast<std::size_t>(s1 + s2) * T * 2U);
            Tensor t_seg0(d_seg0.span(), DType::BF16, {s0, T});
            Tensor t_seg12(d_seg12.span(), DType::BF16, {s1 + s2, T});
            const std::array<SplitOutputSlice, 3> slices{{
                {t_seg0, 0, s0},
                {t_seg12, 0, s1},
                {t_seg12, s1, s2},
            }};
            poison_u8_ff(d_ws.span(), stream);
            linear_split(t_x, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &t_bias);
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_seg0.verify_guards());
            CHECK(d_seg12.verify_guards());

            std::vector<std::uint16_t> h_seg0(static_cast<std::size_t>(s0) * T);
            std::vector<std::uint16_t> h_seg12(static_cast<std::size_t>(s1 + s2) * T);
            CUDA_CHECK(cudaMemcpy(h_seg0.data(), d_seg0.span().data, h_seg0.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_seg12.data(), d_seg12.span().data, h_seg12.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> h_split(static_cast<std::size_t>(s.n) * T);
            for (int t = 0; t < T; ++t) {
                std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n,
                            h_seg0.data() + static_cast<std::size_t>(t) * s0,
                            static_cast<std::size_t>(s0) * 2U);
                std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n + s0,
                            h_seg12.data() + static_cast<std::size_t>(t) * (s1 + s2),
                            static_cast<std::size_t>(s1 + s2) * 2U);
            }
            std::vector<double> ref_sp;
            reference_linear_f64(wb.host_view, h_x.data(), T, h_bias.data(), nullptr, all_rows,
                                 ref_sp);
            const auto m_sp = compare_bf16_vs_f64(h_split, ref_sp);
            CHECK(m_sp.rel_l2 < 0.015);

            if (s.n == 2048 && (T == 17 || T == 32)) {
                test_util::CanaryDeviceBuffer d_tiny(dev.device_id(), 256U);
                WorkspaceArena tiny_ws(d_tiny.span());
                linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, tiny_ws, exec,
                       {&t_bias, &t_res});
                dev.synchronize();
                CHECK(d_tiny.verify_guards());
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                const auto m_tiny = compare_bf16_vs_f64(h_out, ref_lin);
                CHECK(m_tiny.rel_l2 < 0.015);
            }
        }

        for (const std::int32_t T : {16, 17, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(s.k) * T, 0xF840ULL + s.n + T);
            for (int c = 0; c < s.k; ++c) { h_x[static_cast<std::size_t>(1) * s.k + c] = 0U; }
            h_x[static_cast<std::size_t>(1) * s.k + 0] = float_to_bf16_bits_rn(65536.0F);
            for (int c = 0; c < s.k; ++c) {
                h_x[static_cast<std::size_t>(T - 1) * s.k + c] =
                    float_to_bf16_bits_rn((c & 1) ? 1.0e-4F : -5.0e-5F);
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(s.n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {s.k, T});
            Tensor t_out(d_out.span(), DType::BF16, {s.n, T});

            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::FP8_E4M3FN_ROW_BF16, wb.weight.layout, s.n, s.k,
                ActivationPolicy::A16Only, T, T, true, false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, {&t_bias, nullptr});
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(s.n) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            std::vector<double> ref_fb;
            reference_linear_f64(wb.host_view, h_x.data(), T, h_bias.data(), nullptr, all_rows,
                                 ref_fb);
            const auto m_fb_lin = compare_bf16_vs_f64(h_out, ref_fb);
            CHECK(m_fb_lin.rel_l2 < 0.015);
            std::vector<std::uint16_t> h_sub(static_cast<std::size_t>(s.n));
            std::vector<double> ref_sub(static_cast<std::size_t>(s.n));
            for (int r = 0; r < s.n; ++r) {
                const std::size_t idx = static_cast<std::size_t>(T - 1) * s.n + r;
                h_sub[r]              = h_out[idx];
                ref_sub[r]            = ref_fb[idx];
            }
            const auto m_sub = compare_bf16_vs_f64(h_sub, ref_sub);
            CHECK(m_sub.rel_l2 < 0.015);

            const std::int32_t s0 = s.split_rows[0];
            const std::int32_t s1 = s.split_rows[1];
            const std::int32_t s2 = s.split_rows[2];
            DeviceBuffer d_seg0(dev.device_id(), static_cast<std::size_t>(s0) * T * 2U);
            DeviceBuffer d_seg1(dev.device_id(), static_cast<std::size_t>(s1) * T * 2U);
            DeviceBuffer d_seg2(dev.device_id(), static_cast<std::size_t>(s2) * T * 2U);
            Tensor t_seg0(d_seg0.span(), DType::BF16, {s0, T});
            Tensor t_seg1(d_seg1.span(), DType::BF16, {s1, T});
            Tensor t_seg2(d_seg2.span(), DType::BF16, {s2, T});
            const std::array<SplitOutputSlice, 3> slices{{
                {t_seg0, 0, s0},
                {t_seg1, 0, s1},
                {t_seg2, 0, s2},
            }};
            linear_split(t_x, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &t_bias);
            dev.synchronize();

            std::vector<std::uint16_t> h_seg0(static_cast<std::size_t>(s0) * T);
            std::vector<std::uint16_t> h_seg1(static_cast<std::size_t>(s1) * T);
            std::vector<std::uint16_t> h_seg2(static_cast<std::size_t>(s2) * T);
            CUDA_CHECK(cudaMemcpy(h_seg0.data(), d_seg0.data(), h_seg0.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_seg1.data(), d_seg1.data(), h_seg1.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_seg2.data(), d_seg2.data(), h_seg2.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> h_sp(static_cast<std::size_t>(s.n) * T);
            for (int t = 0; t < T; ++t) {
                std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n,
                            h_seg0.data() + static_cast<std::size_t>(t) * s0,
                            static_cast<std::size_t>(s0) * 2U);
                std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n + s0,
                            h_seg1.data() + static_cast<std::size_t>(t) * s1,
                            static_cast<std::size_t>(s1) * 2U);
                std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n + s0 + s1,
                            h_seg2.data() + static_cast<std::size_t>(t) * s2,
                            static_cast<std::size_t>(s2) * 2U);
            }
            const auto m_fb_sp = compare_bf16_vs_f64(h_sp, ref_fb);
            CHECK(m_fb_sp.rel_l2 < 0.015);
        }
    }

    for (const auto& nk : std::array<std::pair<std::int32_t, std::int32_t>, 2>{{{2048, 4096}, {4096, 2048}}}) {
        const std::int32_t N = nk.first;
        const std::int32_t K = nk.second;
        CAPTURE(N);
        CAPTURE(K);
        auto wb = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, N, K, 0xF890ULL + N, 0.25F);
        const std::int32_t nan_row_a = 3;
        const std::int32_t nan_row_b = N - 5;
        wb.host_bytes[static_cast<std::size_t>(nan_row_a) * K + 17]       = 0x7FU;
        wb.host_bytes[static_cast<std::size_t>(nan_row_b) * K + (K - 13)] = 0xFFU;
        h2d_sync(wb.dev_buf.data(), wb.host_bytes.data(), wb.host_bytes.size());
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        for (const std::int32_t T : {16, 17, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0xF8A0ULL + N + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(N) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {N, T});

            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::FP8_E4M3FN_ROW_BF16, wb.weight.layout, N, K,
                ActivationPolicy::A16Only, T, T, false, false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, {});
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(N) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            int nan_missing = 0;
            int nan_bleed   = 0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    const float v     = bf16_bits_to_float(h_out[static_cast<std::size_t>(t) * N + r]);
                    const bool is_nan = (r == nan_row_a || r == nan_row_b);
                    if (is_nan && !std::isnan(v)) { ++nan_missing; }
                    if (!is_nan && !std::isfinite(v)) { ++nan_bleed; }
                }
            }
            CHECK(nan_missing == 0);
            CHECK(nan_bleed == 0);

            const std::int32_t half_n = N / 2;
            DeviceBuffer d_s0(dev.device_id(), static_cast<std::size_t>(half_n) * T * 2U);
            DeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(half_n) * T * 2U);
            Tensor t_s0(d_s0.span(), DType::BF16, {half_n, T});
            Tensor t_s1(d_s1.span(), DType::BF16, {half_n, T});
            const std::array<SplitOutputSlice, 2> slices{{{t_s0, 0, half_n}, {t_s1, 0, half_n}}};
            linear_split(t_x, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, nullptr);
            dev.synchronize();

            std::vector<std::uint16_t> h_s0(static_cast<std::size_t>(half_n) * T);
            std::vector<std::uint16_t> h_s1(static_cast<std::size_t>(half_n) * T);
            CUDA_CHECK(cudaMemcpy(h_s0.data(), d_s0.data(), h_s0.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_s1.data(), d_s1.data(), h_s1.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            int sp_nan_missing = 0;
            int sp_nan_bleed   = 0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    const std::uint16_t bits =
                        (r < half_n) ? h_s0[static_cast<std::size_t>(t) * half_n + r]
                                     : h_s1[static_cast<std::size_t>(t) * half_n + (r - half_n)];
                    const float v     = bf16_bits_to_float(bits);
                    const bool is_nan = (r == nan_row_a || r == nan_row_b);
                    if (is_nan && !std::isnan(v)) { ++sp_nan_missing; }
                    if (!is_nan && !std::isfinite(v)) { ++sp_nan_bleed; }
                }
            }
            CHECK(sp_nan_missing == 0);
            CHECK(sp_nan_bleed == 0);
        }
    }
}

TEST_CASE("v100 regression: FP8 H=2048 R=256 hc_combine_mix M=3..32 fused HMMA + fallbacks + exact workspace") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr std::int32_t H = 2048;
    constexpr std::int32_t R = 256;
    constexpr std::int32_t D = H * kHcStreams;
    constexpr float kEps     = 1e-6F;

    auto rel_l2_f32_vs_f64 = [](const std::vector<float>& got, const std::vector<double>& ref) {
        REQUIRE(got.size() == ref.size());
        double num = 0.0;
        double den = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double d = static_cast<double>(got[i]) - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    const float dn_scale = 2.0F / std::sqrt(static_cast<float>(D));
    const float up_scale = 1.0F / std::sqrt(static_cast<float>(R));
    auto wd = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, R, D, 0x9A01ULL, dn_scale);
    auto wu = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, D, R, 0x9A02ULL, up_scale);
    auto wi_fp8 =
        make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, kHcStreams, D, 0x9A03ULL, dn_scale);
    auto wi_bf16 = make_test_weight(dev, QType::BF16, kHcStreams, D, 0x9A04ULL, dn_scale);
    const auto hnw = make_host_bf16(D, 0x9A05ULL, 0.25F);
    DeviceBuffer d_nw(dev.device_id(), static_cast<std::size_t>(D) * 2U);
    h2d_sync(d_nw.data(), hnw.data(), static_cast<std::size_t>(D) * 2U);
    Tensor t_nw(d_nw.span(), DType::BF16, {H, kHcStreams});

    const HcMixOptions opts{ActivationPolicy::AllowA8, false};

    for (const bool inj_fp8 : {true, false}) {
        const HcMixWeights w{wd.weight, wu.weight, inj_fp8 ? wi_fp8.weight : wi_bf16.weight};
        const HostWeightView& wi_host = inj_fp8 ? wi_fp8.host_view : wi_bf16.host_view;
        for (const std::int32_t M : {3, 4, 8, 12, 16, 17, 24, 32, 33}) {
            CAPTURE(inj_fp8);
            CAPTURE(M);
            const auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 0x9B00ULL + M, 0.8F);
            const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 0x9C00ULL + M, 0.5F);
            const auto hinj =
                make_host_f32(static_cast<std::size_t>(kHcStreams) * M, 0x9D00ULL + M, 1.0F);

            for (const bool unit : {false, true}) {
                CAPTURE(unit);
                const bool in_place = !unit;
                std::vector<std::uint16_t> ref_upd;
                std::vector<double> ref_x, ref_next;
                reference_hc_combine_mix_f64(
                    hres, hblk, unit ? std::span<const float>{} : std::span<const float>{hinj},
                    hnw, kEps, wd.host_view, wu.host_view, wi_host, H, M, ref_upd, ref_x,
                    ref_next);

                DeviceBuffer d_res(dev.device_id(), static_cast<std::size_t>(D) * M * 2U);
                DeviceBuffer d_upd(dev.device_id(), static_cast<std::size_t>(D) * M * 2U);
                DeviceBuffer d_blk(dev.device_id(), static_cast<std::size_t>(H) * M * 2U);
                DeviceBuffer d_inj(dev.device_id(),
                                   static_cast<std::size_t>(kHcStreams) * M * sizeof(float));
                DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(H) * M * 2U);
                DeviceBuffer d_next(dev.device_id(),
                                    static_cast<std::size_t>(kHcStreams) * M * sizeof(float));
                h2d_sync(d_res.data(), hres.data(), hres.size() * 2U);
                h2d_sync(d_blk.data(), hblk.data(), hblk.size() * 2U);
                h2d_sync(d_inj.data(), hinj.data(), hinj.size() * sizeof(float));

                Tensor t_res(d_res.span(), DType::BF16, {H, kHcStreams, M});
                Tensor t_upd(d_upd.span(), DType::BF16, {H, kHcStreams, M});
                Tensor t_blk(d_blk.span(), DType::BF16, {H, M});
                Tensor t_inj(d_inj.span(), DType::FP32, {kHcStreams, M});
                Tensor t_x(d_x.span(), DType::BF16, {H, M});
                Tensor t_next(d_next.span(), DType::FP32, {kHcStreams, M});
                Tensor empty_inj{};

                const std::size_t cap =
                    hc_combine_mix_workspace_capacity_bytes(w, H, M, M, opts);
                CanaryDeviceBuffer scratch(dev.device_id(), cap);
                test_poison::poison_u8_ff(scratch.span(), stream);
                test_poison::poison_bf16_qnan(d_x, stream);
                test_poison::poison_f32_qnan(d_next, stream);
                if (!in_place) { test_poison::poison_bf16_qnan(d_upd, stream); }
                WorkspaceArena ws(scratch.span());

                Tensor& dst = in_place ? t_res : t_upd;
                const Tensor& prev = unit ? empty_inj : t_inj;
                const bool use_graph = (M == 3 || M == 4 || M == 8 || M == 12 || M == 16 ||
                                        M == 17 || M == 24 || M == 32) &&
                                       inj_fp8 && !unit;
                if (use_graph) {
                    cudaGraph_t graph{};
                    cudaGraphExec_t gexec{};
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    hc_combine_mix(t_res, t_blk, prev, t_nw, kEps, w, ws, dst, t_x, t_next, exec,
                                   opts);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                    dev.synchronize();
                    CUDA_CHECK(cudaGraphExecDestroy(gexec));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                } else {
                    hc_combine_mix(t_res, t_blk, prev, t_nw, kEps, w, ws, dst, t_x, t_next, exec,
                                   opts);
                    dev.synchronize();
                }

                CHECK(scratch.verify_guards());
                std::vector<std::uint16_t> got_upd(ref_upd.size());
                std::vector<std::uint16_t> got_x(ref_x.size());
                std::vector<float> got_next(ref_next.size());
                CUDA_CHECK(
                    cudaMemcpy(got_upd.data(), dst.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(
                    cudaMemcpy(got_x.data(), d_x.data(), got_x.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_next.data(), d_next.data(), got_next.size() * 4U,
                                      cudaMemcpyDeviceToHost));
                CHECK(got_upd == ref_upd);
                CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
                CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
            }
        }
    }

    {
        const HcFinalMixWeights fw{wd.weight, wu.weight};
        const std::size_t range_cap =
            hc_combine_mix_workspace_capacity_bytes(fw, H, 1, 33, opts);
        CanaryDeviceBuffer scratch(dev.device_id(), range_cap);
        WorkspaceArena ws(scratch.span());
        for (const std::int32_t M : {3, 4, 8, 12, 16, 17, 24, 32, 33}) {
            CAPTURE(M);
            const auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 0x9E00ULL + M, 0.8F);
            const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 0x9F00ULL + M, 0.5F);
            std::vector<std::uint16_t> ref_upd;
            std::vector<double> ref_x;
            reference_hc_combine_mix_f64(hres, hblk, {}, hnw, kEps, wd.host_view, wu.host_view, H,
                                         M, ref_upd, ref_x);
            DeviceBuffer d_res(dev.device_id(), hres.size() * 2U);
            DeviceBuffer d_blk(dev.device_id(), hblk.size() * 2U);
            DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(H) * M * 2U);
            h2d_sync(d_res.data(), hres.data(), hres.size() * 2U);
            h2d_sync(d_blk.data(), hblk.data(), hblk.size() * 2U);
            Tensor t_res(d_res.span(), DType::BF16, {H, kHcStreams, M});
            Tensor t_blk(d_blk.span(), DType::BF16, {H, M});
            Tensor t_x(d_x.span(), DType::BF16, {H, M});
            Tensor empty_inj{};
            test_poison::poison_u8_ff(scratch.span(), stream);
            test_poison::poison_bf16_qnan(d_x, stream);
            hc_combine_mix(t_res, t_blk, empty_inj, t_nw, kEps, fw, ws, t_res, t_x, exec, opts);
            dev.synchronize();
            CHECK(scratch.verify_guards());
            std::vector<std::uint16_t> got_upd(ref_upd.size());
            std::vector<std::uint16_t> got_x(ref_x.size());
            CUDA_CHECK(cudaMemcpy(got_upd.data(), d_res.data(), got_upd.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.data(), got_x.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            CHECK(got_upd == ref_upd);
            CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
        }
    }

    {
        auto wd_fb = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, R, D, 0xA101ULL, dn_scale);
        const std::size_t scale_off = align256(static_cast<std::size_t>(R) * D);
        auto* fb_scales             = reinterpret_cast<std::uint16_t*>(wd_fb.host_bytes.data() + scale_off);
        const std::uint8_t fp8_pos = encode_fp8_e4m3(16.0F);
        const std::uint8_t fp8_neg = encode_fp8_e4m3(-16.0F);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < D / 2; ++k) {
                wd_fb.host_bytes[static_cast<std::size_t>(r) * D + k] = fp8_pos;
            }
            for (int k = D / 2; k < D; ++k) {
                wd_fb.host_bytes[static_cast<std::size_t>(r) * D + k] = fp8_neg;
            }
            wd_fb.host_bytes[static_cast<std::size_t>(r) * D + 0] = encode_fp8_e4m3(15.0F);
            fb_scales[static_cast<std::size_t>(r)]                = float_to_bf16_bits_rn(1.0F);
        }
        auto wd_el1 = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, R, D, 0xA111ULL, dn_scale);
        auto* el1_scales = reinterpret_cast<std::uint16_t*>(wd_el1.host_bytes.data() + scale_off);
        el1_scales[5]    = float_to_bf16_bits_rn(std::ldexp(1.0F, 20));
        el1_scales[6]    = float_to_bf16_bits_rn(std::ldexp(1.0F, -20));
        h2d_sync(wd_el1.dev_buf.data(), wd_el1.host_bytes.data(), wd_el1.host_bytes.size());
        fb_scales[5] = float_to_bf16_bits_rn(std::ldexp(1.0F, 108));
        fb_scales[6] = float_to_bf16_bits_rn(std::ldexp(1.0F, -34));
        h2d_sync(wd_fb.dev_buf.data(), wd_fb.host_bytes.data(), wd_fb.host_bytes.size());

        const HcMixWeights w_fb{wd_fb.weight, wu.weight, wi_fp8.weight};
        const HcMixWeights w_el1{wd_el1.weight, wu.weight, wi_fp8.weight};
        const auto hnw_ext = [&] {
            auto v = make_host_bf16(D, 0xA105ULL, 0.25F);
            v[0]   = float_to_bf16_bits_rn(0.0F);
            return v;
        }();
        DeviceBuffer d_nw_ext(dev.device_id(), static_cast<std::size_t>(D) * 2U);
        h2d_sync(d_nw_ext.data(), hnw_ext.data(), static_cast<std::size_t>(D) * 2U);
        Tensor t_nw_ext(d_nw_ext.span(), DType::BF16, {H, kHcStreams});

        auto hnw_ovf = hnw;
        hnw_ovf[3]   = float_to_bf16_bits_rn(2048.0F);
        DeviceBuffer d_nw_ovf(dev.device_id(), static_cast<std::size_t>(D) * 2U);
        h2d_sync(d_nw_ovf.data(), hnw_ovf.data(), static_cast<std::size_t>(D) * 2U);
        Tensor t_nw_ovf(d_nw_ovf.span(), DType::BF16, {H, kHcStreams});

        for (const std::int32_t M : {3, 4, 8, 12, 16, 17, 24, 32}) {
            CAPTURE(M);
            auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 0xA200ULL + M, 0.8F);
            auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 0xA300ULL + M, 0.1F);
            const auto hinj =
                make_host_f32(static_cast<std::size_t>(kHcStreams) * M, 0xA400ULL + M, 1.0F);

            std::vector<int> cancel_toks{0, M - 1};
            if (M > 16) { cancel_toks.push_back(16); }
            for (int tok : cancel_toks) {
                for (int k = 0; k < D; ++k) {
                    hres[static_cast<std::size_t>(tok) * D + k] = float_to_bf16_bits_rn(1.0F);
                }
                for (int k = 0; k < H; ++k) {
                    hblk[static_cast<std::size_t>(tok) * H + k] = float_to_bf16_bits_rn(0.0F);
                }
            }
            hres[static_cast<std::size_t>(1) * D + 0] = float_to_bf16_bits_rn(std::ldexp(1.0F, -25));
            hblk[static_cast<std::size_t>(1) * H + 0] = float_to_bf16_bits_rn(0.0F);

            const std::size_t cap =
                hc_combine_mix_workspace_capacity_bytes(w_fb, H, M, M, opts);
            CanaryDeviceBuffer scratch(dev.device_id(), cap);
            WorkspaceArena ws(scratch.span());

            DeviceBuffer d_res(dev.device_id(), hres.size() * 2U);
            DeviceBuffer d_blk(dev.device_id(), hblk.size() * 2U);
            DeviceBuffer d_inj(dev.device_id(), hinj.size() * sizeof(float));
            DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(H) * M * 2U);
            DeviceBuffer d_next(dev.device_id(),
                                static_cast<std::size_t>(kHcStreams) * M * sizeof(float));
            h2d_sync(d_blk.data(), hblk.data(), hblk.size() * 2U);
            h2d_sync(d_inj.data(), hinj.data(), hinj.size() * sizeof(float));
            Tensor t_res(d_res.span(), DType::BF16, {H, kHcStreams, M});
            Tensor t_blk(d_blk.span(), DType::BF16, {H, M});
            Tensor t_inj(d_inj.span(), DType::FP32, {kHcStreams, M});
            Tensor t_x(d_x.span(), DType::BF16, {H, M});
            Tensor t_next(d_next.span(), DType::FP32, {kHcStreams, M});

            std::vector<std::uint16_t> got_x(static_cast<std::size_t>(H) * M);
            std::vector<int> check_toks{0, 1, M - 1};
            if (M > 16) { check_toks.push_back(16); }
            for (const bool use_el1 : {false, true}) {
                CAPTURE(use_el1);
                const HcMixWeights& w_cur      = use_el1 ? w_el1 : w_fb;
                const HostWeightView& wd_host  = use_el1 ? wd_el1.host_view : wd_fb.host_view;
                std::vector<std::uint16_t> ref_upd;
                std::vector<double> ref_x, ref_next;
                reference_hc_combine_mix_f64(hres, hblk, hinj, hnw_ext, kEps, wd_host,
                                             wu.host_view, wi_fp8.host_view, H, M, ref_upd, ref_x,
                                             ref_next);

                h2d_sync(d_res.data(), hres.data(), hres.size() * 2U);
                test_poison::poison_u8_ff(scratch.span(), stream);
                test_poison::poison_bf16_qnan(d_x, stream);
                test_poison::poison_f32_qnan(d_next, stream);
                hc_combine_mix(t_res, t_blk, t_inj, t_nw_ext, kEps, w_cur, ws, t_res, t_x, t_next,
                               exec, opts);
                dev.synchronize();
                CHECK(scratch.verify_guards());

                std::vector<std::uint16_t> got_upd(ref_upd.size());
                std::vector<float> got_next(ref_next.size());
                CUDA_CHECK(cudaMemcpy(got_upd.data(), d_res.data(), got_upd.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.data(), got_x.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_next.data(), d_next.data(), got_next.size() * 4U,
                                      cudaMemcpyDeviceToHost));
                CHECK(got_upd == ref_upd);
                CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
                for (int tok : check_toks) {
                    CAPTURE(tok);
                    std::vector<std::uint16_t> tok_got(static_cast<std::size_t>(H));
                    std::vector<double> tok_ref(static_cast<std::size_t>(H));
                    for (int h = 0; h < H; ++h) {
                        const std::size_t idx = static_cast<std::size_t>(tok) * H + h;
                        tok_got[h]            = got_x[idx];
                        tok_ref[h]            = ref_x[idx];
                    }
                    CHECK(compare_bf16_vs_f64(tok_got, tok_ref).rel_l2 < 8.0e-3);
                }
            }

            {
                const HcMixWeights w_norm{wd.weight, wu.weight, wi_fp8.weight};
                std::vector<std::uint16_t> ref_upd;
                std::vector<double> ref_x, ref_next;
                reference_hc_combine_mix_f64(hres, hblk, hinj, hnw_ovf, kEps, wd.host_view,
                                             wu.host_view, wi_fp8.host_view, H, M, ref_upd, ref_x,
                                             ref_next);
                h2d_sync(d_res.data(), hres.data(), hres.size() * 2U);
                test_poison::poison_u8_ff(scratch.span(), stream);
                test_poison::poison_bf16_qnan(d_x, stream);
                test_poison::poison_f32_qnan(d_next, stream);
                hc_combine_mix(t_res, t_blk, t_inj, t_nw_ovf, kEps, w_norm, ws, t_res, t_x, t_next,
                               exec, opts);
                dev.synchronize();
                CHECK(scratch.verify_guards());
                CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.data(), got_x.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
            }

            const int nan_tok = (M > 16) ? 16 : (M - 1);
            auto hres_nan = make_host_bf16(static_cast<std::size_t>(D) * M, 0xA500ULL + M, 0.8F);
            auto hblk_nan = make_host_bf16(static_cast<std::size_t>(H) * M, 0xA600ULL + M, 0.5F);
            hres_nan[static_cast<std::size_t>(nan_tok) * D + 7] = 0x7FC0U;
            h2d_sync(d_res.data(), hres_nan.data(), hres_nan.size() * 2U);
            h2d_sync(d_blk.data(), hblk_nan.data(), hblk_nan.size() * 2U);
            test_poison::poison_u8_ff(scratch.span(), stream);
            test_poison::poison_bf16_qnan(d_x, stream);
            const HcMixWeights w_norm{wd.weight, wu.weight, wi_fp8.weight};
            hc_combine_mix(t_res, t_blk, t_inj, t_nw, kEps, w_norm, ws, t_res, t_x, t_next, exec,
                           opts);
            dev.synchronize();
            CHECK(scratch.verify_guards());
            CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.data(), got_x.size() * 2U,
                                  cudaMemcpyDeviceToHost));
            int nan_bleed   = 0;
            int nan_tok_cnt = 0;
            for (int tok = 0; tok < M; ++tok) {
                for (int h = 0; h < H; ++h) {
                    const float v = bf16_bits_to_float(got_x[static_cast<std::size_t>(tok) * H + h]);
                    if (tok == nan_tok) {
                        if (std::isnan(v)) { ++nan_tok_cnt; }
                    } else if (!std::isfinite(v)) {
                        ++nan_bleed;
                    }
                }
            }
            CHECK(nan_tok_cnt == H);
            CHECK(nan_bleed == 0);
        }
    }
}

TEST_CASE("v100 regression: Q8_G32_FP16 linear, split, and swiglu at T=8,16,17,24,32") {
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    struct Shape {
        std::int32_t n;
        std::int32_t k;
        std::array<std::int32_t, 3> split_rows;
    };
    const std::array<Shape, 5> shapes{{
        {2048, 4096, {512, 768, 768}},
        {2048, 6144, {512, 768, 768}},
        {4096, 2048, {1024, 1536, 1536}},
        {6144, 2048, {2048, 2048, 2048}},
        {8192, 2048, {2048, 3072, 3072}},
    }};

    for (const auto& s : shapes) {
        CAPTURE(s.n);
        CAPTURE(s.k);
        const std::uint64_t w_seed =
            0x8800ULL + static_cast<std::uint64_t>(s.n) * 37ULL + static_cast<std::uint64_t>(s.k);
        auto wb_raw  = make_test_weight(dev, QType::Q8_G32_FP16, s.n, s.k, w_seed, 0.25F);
        auto wb_prep = make_test_weight(dev, QType::Q8_G32_FP16, s.n, s.k, w_seed, 0.25F);
        prepare_test_weight(wb_prep, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb_raw.weight.prepared.storage_tag == 0U);
        REQUIRE(wb_prep.weight.prepared.storage_tag != 0U);

        const auto h_bias = make_host_bf16(static_cast<std::size_t>(s.n), 0x8810ULL + s.n);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {s.n});

        const auto all_rows = iota_rows(s.n);

        for (const std::int32_t T : {8, 16, 17, 24, 32}) {
            CAPTURE(T);
            auto h_x   = make_host_bf16(static_cast<std::size_t>(s.k) * T, 0x8820ULL + s.n + T);
            auto h_res = make_host_bf16(static_cast<std::size_t>(s.n) * T, 0x8830ULL + s.n + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_res(dev.device_id(), h_res.size() * 2U);
            test_util::CanaryDeviceBuffer d_out(dev.device_id(),
                                                static_cast<std::size_t>(s.n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_res.data(), h_res.data(), d_res.size());

            Tensor t_x(d_x.span(), DType::BF16, {s.k, T});
            Tensor t_res(d_res.span(), DType::BF16, {s.n, T});
            Tensor t_out(d_out.span(), DType::BF16, {s.n, T});

            std::vector<double> ref_lin;
            std::vector<double> ref_sp;
            reference_linear_f64(wb_prep.host_view, h_x.data(), T, h_bias.data(), h_res.data(),
                                 all_rows, ref_lin);
            reference_linear_f64(wb_prep.host_view, h_x.data(), T, h_bias.data(), nullptr, all_rows,
                                 ref_sp);

            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb_prep.weight.layout, s.n, s.k, ActivationPolicy::A16Only, T, T,
                true, true);
            test_util::CanaryDeviceBuffer d_ws(dev.device_id(),
                                               std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            const std::int32_t s0 = s.split_rows[0];
            const std::int32_t s1 = s.split_rows[1];
            const std::int32_t s2 = s.split_rows[2];
            test_util::CanaryDeviceBuffer d_seg0(dev.device_id(),
                                                 static_cast<std::size_t>(s0) * T * 2U);
            test_util::CanaryDeviceBuffer d_seg12(dev.device_id(),
                                                  static_cast<std::size_t>(s1 + s2) * T * 2U);
            Tensor t_seg0(d_seg0.span(), DType::BF16, {s0, T});
            Tensor t_seg12(d_seg12.span(), DType::BF16, {s1 + s2, T});
            const std::array<SplitOutputSlice, 3> slices{{
                {t_seg0, 0, s0},
                {t_seg12, 0, s1},
                {t_seg12, s1, s2},
            }};

            for (const bool prepacked : {true, false}) {
                CAPTURE(prepacked);
                const Weight& w = prepacked ? wb_prep.weight : wb_raw.weight;

                poison_u8_ff(d_ws.span(), stream);
                poison_bf16_qnan(d_out.span(), stream);
                const bool use_graph =
                    prepacked && (T == 17 || T == 32) && (s.n == 2048 || s.n == 8192);
                if (use_graph) {
                    cudaGraph_t graph{};
                    cudaGraphExec_t gexec{};
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    linear(t_x, w, t_out, ActivationPolicy::A16Only, ws, exec, {&t_bias, &t_res});
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                    dev.synchronize();
                    CUDA_CHECK(cudaGraphExecDestroy(gexec));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                } else {
                    linear(t_x, w, t_out, ActivationPolicy::A16Only, ws, exec, {&t_bias, &t_res});
                    dev.synchronize();
                }
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::uint16_t> h_out(static_cast<std::size_t>(s.n) * T);
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CHECK(compare_bf16_vs_f64(h_out, ref_lin).rel_l2 < 0.015);

                poison_u8_ff(d_ws.span(), stream);
                poison_bf16_qnan(d_seg0.span(), stream);
                poison_bf16_qnan(d_seg12.span(), stream);
                linear_split(t_x, w, slices, ActivationPolicy::A16Only, ws, exec, &t_bias);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_seg0.verify_guards());
                CHECK(d_seg12.verify_guards());

                std::vector<std::uint16_t> h_seg0(static_cast<std::size_t>(s0) * T);
                std::vector<std::uint16_t> h_seg12(static_cast<std::size_t>(s1 + s2) * T);
                CUDA_CHECK(cudaMemcpy(h_seg0.data(), d_seg0.span().data, h_seg0.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_seg12.data(), d_seg12.span().data, h_seg12.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                std::vector<std::uint16_t> h_split(static_cast<std::size_t>(s.n) * T);
                for (int t = 0; t < T; ++t) {
                    std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n,
                                h_seg0.data() + static_cast<std::size_t>(t) * s0,
                                static_cast<std::size_t>(s0) * 2U);
                    std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n + s0,
                                h_seg12.data() + static_cast<std::size_t>(t) * (s1 + s2),
                                static_cast<std::size_t>(s1 + s2) * 2U);
                }
                CHECK(compare_bf16_vs_f64(h_split, ref_sp).rel_l2 < 0.015);

                if ((s.n == 2048 && s.k == 4096) || s.n == 6144) {
                    if (T == 16 || T == 17 || T == 32) {
                        test_util::CanaryDeviceBuffer d_tiny(dev.device_id(), 256U);
                        WorkspaceArena tiny_ws(d_tiny.span());
                        poison_bf16_qnan(d_out.span(), stream);
                        linear(t_x, w, t_out, ActivationPolicy::A16Only, tiny_ws, exec,
                               {&t_bias, &t_res});
                        dev.synchronize();
                        CHECK(d_tiny.verify_guards());
                        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                              cudaMemcpyDeviceToHost));
                        CHECK(compare_bf16_vs_f64(h_out, ref_lin).rel_l2 < 0.015);

                        poison_bf16_qnan(d_seg0.span(), stream);
                        poison_bf16_qnan(d_seg12.span(), stream);
                        linear_split(t_x, w, slices, ActivationPolicy::A16Only, tiny_ws, exec,
                                     &t_bias);
                        dev.synchronize();
                        CHECK(d_tiny.verify_guards());
                        CUDA_CHECK(cudaMemcpy(h_seg0.data(), d_seg0.span().data, h_seg0.size() * 2U,
                                              cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(h_seg12.data(), d_seg12.span().data,
                                              h_seg12.size() * 2U, cudaMemcpyDeviceToHost));
                        for (int t = 0; t < T; ++t) {
                            std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n,
                                        h_seg0.data() + static_cast<std::size_t>(t) * s0,
                                        static_cast<std::size_t>(s0) * 2U);
                            std::memcpy(h_split.data() + static_cast<std::size_t>(t) * s.n + s0,
                                        h_seg12.data() + static_cast<std::size_t>(t) * (s1 + s2),
                                        static_cast<std::size_t>(s1 + s2) * 2U);
                        }
                        CHECK(compare_bf16_vs_f64(h_split, ref_sp).rel_l2 < 0.015);
                    }
                }
            }
        }

        for (const std::int32_t T : {8, 16, 17, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(s.k) * T, 0x8840ULL + s.n + T);
            for (int c = 0; c < s.k; ++c) { h_x[static_cast<std::size_t>(1) * s.k + c] = 0U; }
            h_x[static_cast<std::size_t>(1) * s.k + 0] = float_to_bf16_bits_rn(65536.0F);
            for (int c = 0; c < s.k; ++c) {
                h_x[static_cast<std::size_t>(T - 1) * s.k + c] =
                    float_to_bf16_bits_rn((c & 1) ? 1.0e-4F : -5.0e-5F);
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(s.n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {s.k, T});
            Tensor t_out(d_out.span(), DType::BF16, {s.n, T});

            std::vector<double> ref_fb;
            reference_linear_f64(wb_prep.host_view, h_x.data(), T, h_bias.data(), nullptr, all_rows,
                                 ref_fb);

            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb_prep.weight.layout, s.n, s.k, ActivationPolicy::A16Only, T, T,
                true, false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            const std::int32_t s0 = s.split_rows[0];
            const std::int32_t s1 = s.split_rows[1];
            const std::int32_t s2 = s.split_rows[2];
            DeviceBuffer d_seg0(dev.device_id(), static_cast<std::size_t>(s0) * T * 2U);
            DeviceBuffer d_seg1(dev.device_id(), static_cast<std::size_t>(s1) * T * 2U);
            DeviceBuffer d_seg2(dev.device_id(), static_cast<std::size_t>(s2) * T * 2U);
            Tensor t_seg0(d_seg0.span(), DType::BF16, {s0, T});
            Tensor t_seg1(d_seg1.span(), DType::BF16, {s1, T});
            Tensor t_seg2(d_seg2.span(), DType::BF16, {s2, T});
            const std::array<SplitOutputSlice, 3> slices{{
                {t_seg0, 0, s0},
                {t_seg1, 0, s1},
                {t_seg2, 0, s2},
            }};

            for (const bool prepacked : {true, false}) {
                CAPTURE(prepacked);
                const Weight& w = prepacked ? wb_prep.weight : wb_raw.weight;
                linear(t_x, w, t_out, ActivationPolicy::A16Only, ws, exec, {&t_bias, nullptr});
                dev.synchronize();

                std::vector<std::uint16_t> h_out(static_cast<std::size_t>(s.n) * T);
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CHECK(compare_bf16_vs_f64(h_out, ref_fb).rel_l2 < 0.015);

                for (const int tok : {0, 1, T - 1}) {
                    CAPTURE(tok);
                    std::vector<std::uint16_t> h_tok(static_cast<std::size_t>(s.n));
                    std::vector<double> ref_tok(static_cast<std::size_t>(s.n));
                    for (int r = 0; r < s.n; ++r) {
                        const std::size_t idx = static_cast<std::size_t>(tok) * s.n + r;
                        h_tok[r]              = h_out[idx];
                        ref_tok[r]            = ref_fb[idx];
                    }
                    CHECK(compare_bf16_vs_f64(h_tok, ref_tok).rel_l2 < 0.015);
                }

                linear_split(t_x, w, slices, ActivationPolicy::A16Only, ws, exec, &t_bias);
                dev.synchronize();
                std::vector<std::uint16_t> h_seg0(static_cast<std::size_t>(s0) * T);
                std::vector<std::uint16_t> h_seg1(static_cast<std::size_t>(s1) * T);
                std::vector<std::uint16_t> h_seg2(static_cast<std::size_t>(s2) * T);
                CUDA_CHECK(cudaMemcpy(h_seg0.data(), d_seg0.data(), h_seg0.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_seg1.data(), d_seg1.data(), h_seg1.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_seg2.data(), d_seg2.data(), h_seg2.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                std::vector<std::uint16_t> h_sp(static_cast<std::size_t>(s.n) * T);
                for (int t = 0; t < T; ++t) {
                    std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n,
                                h_seg0.data() + static_cast<std::size_t>(t) * s0,
                                static_cast<std::size_t>(s0) * 2U);
                    std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n + s0,
                                h_seg1.data() + static_cast<std::size_t>(t) * s1,
                                static_cast<std::size_t>(s1) * 2U);
                    std::memcpy(h_sp.data() + static_cast<std::size_t>(t) * s.n + s0 + s1,
                                h_seg2.data() + static_cast<std::size_t>(t) * s2,
                                static_cast<std::size_t>(s2) * 2U);
                }
                CHECK(compare_bf16_vs_f64(h_sp, ref_fb).rel_l2 < 0.015);
            }
        }
    }

    for (const std::int32_t N : {4096, 12288}) {
        constexpr std::int32_t K = 2048;
        const std::int32_t half_n = N / 2;
        CAPTURE(N);
        const std::uint64_t w_seed = 0x8900ULL + static_cast<std::uint64_t>(N);
        auto wb_raw  = make_test_weight(dev, QType::Q8_G32_FP16, N, K, w_seed, 0.20F);
        auto wb_prep = make_test_weight(dev, QType::Q8_G32_FP16, N, K, w_seed, 0.20F);
        prepare_test_weight(wb_prep, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb_raw.weight.prepared.storage_tag == 0U);
        REQUIRE(wb_prep.weight.prepared.storage_tag != 0U);

        const auto h_bias = make_host_bf16(static_cast<std::size_t>(N), 0x8910ULL + N);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {N});
        const auto half_rows = iota_rows(half_n);
        constexpr float kClamp = 7.0F;

        for (const std::int32_t T : {8, 16, 17, 24, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0x8920ULL + N + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            test_util::CanaryDeviceBuffer d_out(dev.device_id(),
                                                static_cast<std::size_t>(half_n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {half_n, T});

            std::vector<double> ref_sw;
            reference_linear_swiglu_f64(wb_prep.host_view, h_x.data(), T, h_bias.data(), kClamp,
                                        half_rows, ref_sw);

            const std::size_t ws_bytes = linear_swiglu_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb_prep.weight.layout, N, K, ActivationPolicy::A16Only, T, T,
                true);
            test_util::CanaryDeviceBuffer d_ws(dev.device_id(),
                                               std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            for (const bool prepacked : {true, false}) {
                CAPTURE(prepacked);
                const Weight& w = prepacked ? wb_prep.weight : wb_raw.weight;
                poison_u8_ff(d_ws.span(), stream);
                poison_bf16_qnan(d_out.span(), stream);
                linear_swiglu(t_x, w, t_out, ActivationPolicy::A16Only, ws, exec, &t_bias, kClamp);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::uint16_t> h_out(static_cast<std::size_t>(half_n) * T);
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CHECK(compare_bf16_vs_f64(h_out, ref_sw).rel_l2 < 0.015);

                if (T == 17 || T == 32) {
                    test_util::CanaryDeviceBuffer d_tiny(dev.device_id(), 256U);
                    WorkspaceArena tiny_ws(d_tiny.span());
                    poison_bf16_qnan(d_out.span(), stream);
                    linear_swiglu(t_x, w, t_out, ActivationPolicy::A16Only, tiny_ws, exec, &t_bias,
                                  kClamp);
                    dev.synchronize();
                    CHECK(d_tiny.verify_guards());
                    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                          cudaMemcpyDeviceToHost));
                    CHECK(compare_bf16_vs_f64(h_out, ref_sw).rel_l2 < 0.015);
                }
            }
        }

        for (const std::int32_t T : {8, 16, 17, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0x8940ULL + N + T);
            for (int c = 0; c < K; ++c) { h_x[static_cast<std::size_t>(1) * K + c] = 0U; }
            h_x[static_cast<std::size_t>(1) * K + 0] = float_to_bf16_bits_rn(65536.0F);
            for (int c = 0; c < K; ++c) {
                h_x[static_cast<std::size_t>(T - 1) * K + c] =
                    float_to_bf16_bits_rn((c & 1) ? 1.0e-4F : -5.0e-5F);
            }
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_n) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {half_n, T});

            std::vector<double> ref_fb;
            reference_linear_swiglu_f64(wb_prep.host_view, h_x.data(), T, h_bias.data(), 0.0F,
                                        half_rows, ref_fb);

            const std::size_t ws_bytes = linear_swiglu_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb_prep.weight.layout, N, K, ActivationPolicy::A16Only, T, T,
                true);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            for (const bool prepacked : {true, false}) {
                CAPTURE(prepacked);
                const Weight& w = prepacked ? wb_prep.weight : wb_raw.weight;
                linear_swiglu(t_x, w, t_out, ActivationPolicy::A16Only, ws, exec, &t_bias, 0.0F);
                dev.synchronize();
                std::vector<std::uint16_t> h_out(static_cast<std::size_t>(half_n) * T);
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                      cudaMemcpyDeviceToHost));
                CHECK(compare_bf16_vs_f64(h_out, ref_fb).rel_l2 < 0.015);
                for (const int tok : {0, 1, T - 1}) {
                    CAPTURE(tok);
                    std::vector<std::uint16_t> h_tok(static_cast<std::size_t>(half_n));
                    std::vector<double> ref_tok(static_cast<std::size_t>(half_n));
                    for (int r = 0; r < half_n; ++r) {
                        const std::size_t idx = static_cast<std::size_t>(tok) * half_n + r;
                        h_tok[r]              = h_out[idx];
                        ref_tok[r]            = ref_fb[idx];
                    }
                    CHECK(compare_bf16_vs_f64(h_tok, ref_tok).rel_l2 < 0.015);
                }
            }
        }
    }
}

TEST_CASE("v100 regression: NVFP4 routed MoE decode kernels T=1..32") {
    using namespace ninfer::test::moe_util;
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr std::int32_t H = 2048;
    constexpr std::int32_t I = 512;
    constexpr std::int32_t E = 24;
    constexpr std::int32_t K = 8;

    for (const QType qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        CAPTURE(static_cast<int>(qt));
        const std::uint64_t seed_base = (qt == QType::NVFP4) ? 0xD600ULL : 0xD700ULL;
        auto gu_bank = DeviceSyntheticBank::create(
            dev, qt, QuantLayout::BatchedBlockScaleK16M128x4, E, 2 * I, H, seed_base + 1, 0.26F);
        auto dn_bank = DeviceSyntheticBank::create(
            dev, qt, QuantLayout::BatchedBlockScaleK16M128x4, E, H, I, seed_base + 2, 0.26F);

        ExpertBankDeviceView bank{};
        bank.gate_up     = gu_bank.dev_matrix_view;
        bank.down        = dn_bank.dev_matrix_view;
        bank.count       = static_cast<std::uint32_t>(E);
        bank.memory_kind = MemoryKind::Device;
        bank.device_id   = dev.device_id();
        MoeExpertsView experts{};
        experts.bank = bank;

        HostMoeBankRef hbank{};
        hbank.gate_up_parent = &gu_bank.host.parent;
        hbank.down_parent    = &dn_bank.host.parent;
        hbank.experts        = static_cast<std::uint32_t>(E);

        const std::array<MoeActivationSpec, 3> acts{{
            {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F},
            {MoeActivationKind::ClampedSwiGlu, 7.0F, 0.0F, 0.0F},
            {MoeActivationKind::Relu2, 0.0F, 0.0F, 0.0F},
        }};

        for (const std::int32_t T : {1, 2, 3, 4, 8, 16, 32}) {
            CAPTURE(T);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed_base + T + 10, -0.75F, 0.75F));
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (std::int32_t t = 0; t < T; ++t) {
                float sum = 0.0F;
                for (std::int32_t j = 0; j < K; ++j) {
                    h_ids[static_cast<std::size_t>(t) * K + j] = (t * 5 + j * 3) % E;
                    h_wts[static_cast<std::size_t>(t) * K + j] = 0.12F + 0.07F * static_cast<float>((t + j) % 5);
                    sum += h_wts[static_cast<std::size_t>(t) * K + j];
                }
                for (std::int32_t j = 0; j < K; ++j) {
                    h_wts[static_cast<std::size_t>(t) * K + j] /= sum;
                }
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * sizeof(std::int32_t));
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * sizeof(float));
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

            Tensor t_x = make_dev_tensor(d_x, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            const std::size_t act_count = (qt == QType::NVFP4) ? acts.size() : 1U;
            for (std::size_t ai = 0; ai < act_count; ++ai) {
                const MoeActivationSpec act = acts[ai];
                CAPTURE(static_cast<int>(act.kind));
                const bool use_add = (ai == 0);
                const DType odtype = (ai == 2) ? DType::FP32 : DType::BF16;
                const MoeEpilogue ep = use_add ? MoeEpilogue::AddResidual : MoeEpilogue::Write;

                RoutedMoeSpec spec{};
                spec.experts            = E;
                spec.top_k              = K;
                spec.ffn.hidden         = H;
                spec.ffn.intermediate   = I;
                spec.ffn.gate_up_qtype  = qt;
                spec.ffn.down_qtype     = qt;
                spec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
                spec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
                spec.ffn.gate_up_policy = ActivationPolicy::A16Only;
                spec.ffn.down_policy    = ActivationPolicy::A16Only;
                spec.ffn.activation     = act;

                SharedExpertSpec sh_spec{};
                SharedExpertTerm sh_term{};
                HostSharedExpertRef hsh{};

                std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
                std::vector<std::uint16_t> h_res_bf16;
                if (use_add) {
                    h_res_bf16.resize(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res_bf16.size(); ++i) {
                        h_res_bf16[i] = float_to_bf16_bits_rn(
                            test_util::uniform_f32(seq++, seed_base + 55, -0.5F, 0.5F));
                        h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res_bf16[i]));
                    }
                }

                std::vector<double> ref_out;
                reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                         ExpertSubsetKind::All, nullptr, hsh, ep,
                                         use_add ? h_res_f64.data() : nullptr, nullptr, 1,
                                         static_cast<std::uint32_t>(T), 0U, ref_out, nullptr);

                const std::size_t out_bytes =
                    static_cast<std::size_t>(T) * H * dtype_size(odtype);
                CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
                Tensor t_out(d_out.span(), odtype, {H, T});

                const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                    spec, sh_spec, ExpertSubsetKind::All, odtype, ep, 1, T);
                CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
                WorkspaceArena ws(d_ws.span());

                auto init_buffers = [&]() {
                    poison_u8_ff(d_ws.span(), stream);
                    if (use_add) {
                        CUDA_CHECK(cudaMemcpyAsync(d_out.span().data, h_res_bf16.data(), out_bytes,
                                                   cudaMemcpyHostToDevice, stream));
                    } else if (odtype == DType::BF16) {
                        poison_bf16_qnan(d_out.span(), stream);
                    } else {
                        poison_f32_qnan(d_out.span(), stream);
                    }
                };

                const bool do_graph = (ai == 0) && (T == 1 || T == 4 || T == 8 || T == 16 || T == 32);
                init_buffers();
                if (do_graph) {
                    cudaGraph_t graph{};
                    cudaGraphExec_t gexec{};
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    routed_moe(t_x, spec, experts, routes, {}, sh_term, ep, t_out, ws, exec);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                    dev.synchronize();
                    CUDA_CHECK(cudaGraphExecDestroy(gexec));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                } else {
                    routed_moe(t_x, spec, experts, routes, {}, sh_term, ep, t_out, ws, exec);
                    dev.synchronize();
                }
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                if (odtype == DType::BF16) {
                    std::vector<std::uint16_t> got1(ref_out.size());
                    CUDA_CHECK(cudaMemcpy(got1.data(), d_out.span().data, out_bytes,
                                          cudaMemcpyDeviceToHost));
                    const auto m = compare_f64_vs_bf16(ref_out, got1);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine > 0.9995);
                    CHECK(m.rel_l2 < 0.015);

                    if (ai == 0 && (T == 1 || T == 4 || T == 8 || T == 16)) {
                        init_buffers();
                        routed_moe(t_x, spec, experts, routes, {}, sh_term, ep, t_out, ws, exec);
                        dev.synchronize();
                        std::vector<std::uint16_t> got2(ref_out.size());
                        CUDA_CHECK(cudaMemcpy(got2.data(), d_out.span().data, out_bytes,
                                              cudaMemcpyDeviceToHost));
                        CHECK(got1 == got2);
                    }
                } else {
                    std::vector<float> got(ref_out.size());
                    CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes,
                                          cudaMemcpyDeviceToHost));
                    const auto m = compare_f64_vs_fp32(ref_out, got);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine > 0.9995);
                    CHECK(m.rel_l2 < 0.015);
                }
            }
        }
    }

    for (const QType qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        constexpr std::int32_t I_tail = 320;
        constexpr std::int32_t E_tail = 16;
        CAPTURE(static_cast<int>(qt));
        const std::uint64_t seed_t = (qt == QType::NVFP4) ? 0xD800ULL : 0xD850ULL;
        auto gu_bank = DeviceSyntheticBank::create(
            dev, qt, QuantLayout::BatchedBlockScaleK16M128x4, E_tail, 2 * I_tail, H, seed_t + 1, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(
            dev, qt, QuantLayout::BatchedBlockScaleK16M128x4, E_tail, H, I_tail, seed_t + 2, 0.25F);

        ExpertBankDeviceView bank{gu_bank.dev_matrix_view, dn_bank.dev_matrix_view,
                                  static_cast<std::uint32_t>(E_tail), MemoryKind::Device,
                                  dev.device_id()};
        MoeExpertsView experts{};
        experts.bank = bank;
        HostMoeBankRef hbank{&gu_bank.host.parent, &dn_bank.host.parent, nullptr,
                             static_cast<std::uint32_t>(E_tail)};

        RoutedMoeSpec spec{};
        spec.experts            = E_tail;
        spec.top_k              = K;
        spec.ffn.hidden         = H;
        spec.ffn.intermediate   = I_tail;
        spec.ffn.gate_up_qtype  = qt;
        spec.ffn.down_qtype     = qt;
        spec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.gate_up_policy = ActivationPolicy::A16Only;
        spec.ffn.down_policy    = ActivationPolicy::A16Only;
        spec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};

        for (const std::int32_t T : {8, 16, 32}) {
            CAPTURE(T);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed_t + T, -0.75F, 0.75F));
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (std::int32_t t = 0; t < T; ++t) {
                float sum = 0.0F;
                for (std::int32_t j = 0; j < K; ++j) {
                    h_ids[static_cast<std::size_t>(t) * K + j] = (t * 3 + j * 3) % E_tail;
                    h_wts[static_cast<std::size_t>(t) * K + j] = 0.1F + 0.05F * static_cast<float>(j);
                    sum += h_wts[static_cast<std::size_t>(t) * K + j];
                }
                for (std::int32_t j = 0; j < K; ++j) {
                    h_wts[static_cast<std::size_t>(t) * K + j] /= sum;
                }
            }
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * sizeof(std::int32_t));
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * sizeof(float));
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 2U;
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, SharedExpertSpec{}, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1,
                T);
            CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            poison_u8_ff(d_ws.span(), stream);
            poison_bf16_qnan(d_out.span(), stream);

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            routed_moe(t_x, spec, experts, routes, {}, SharedExpertTerm{}, MoeEpilogue::Write,
                       t_out, ws, exec);
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<double> ref_out;
            reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                     ExpertSubsetKind::All, nullptr, HostSharedExpertRef{},
                                     MoeEpilogue::Write, nullptr, nullptr, 1,
                                     static_cast<std::uint32_t>(T), 0U, ref_out, nullptr);
            std::vector<std::uint16_t> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
            const auto m = compare_f64_vs_bf16(ref_out, got);
            CHECK(m.nonfinite == 0);
            CHECK(m.cosine > 0.9995);
            CHECK(m.rel_l2 < 0.015);
        }
    }

    {
        constexpr std::int32_t phys_e = E - 4;
        auto gu_bank = DeviceSyntheticBank::create(
            dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, phys_e, 2 * I, H, 0xD901ULL, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(
            dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, phys_e, H, I, 0xD902ULL, 0.25F);

        std::vector<std::uint32_t> h_perm(E);
        for (std::int32_t e = 0; e < E; ++e) {
            h_perm[e] = (e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX;
        }
        DeviceBuffer d_perm(dev.device_id(), h_perm.size() * sizeof(std::uint32_t));
        h2d_sync(d_perm.data(), h_perm.data(), d_perm.size());
        gu_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());
        dn_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());

        ExpertBankDeviceView bank{gu_bank.dev_matrix_view, dn_bank.dev_matrix_view,
                                  static_cast<std::uint32_t>(E), MemoryKind::Device,
                                  dev.device_id()};
        MoeExpertsView experts{};
        experts.bank = bank;
        HostMoeBankRef hbank{&gu_bank.host.parent, &dn_bank.host.parent, h_perm.data(),
                             static_cast<std::uint32_t>(E)};

        RoutedMoeSpec spec{};
        spec.experts            = E;
        spec.top_k              = K;
        spec.ffn.hidden         = H;
        spec.ffn.intermediate   = I;
        spec.ffn.gate_up_qtype  = QType::NVFP4;
        spec.ffn.down_qtype     = QType::NVFP4;
        spec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.gate_up_policy = ActivationPolicy::A16Only;
        spec.ffn.down_policy    = ActivationPolicy::A16Only;
        spec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};

        for (const ExpertSubsetKind sk :
             {ExpertSubsetKind::MaskOnes, ExpertSubsetKind::ReplicaGated}) {
            CAPTURE(static_cast<int>(sk));
            std::vector<std::uint32_t> h_mask(E, 0U);
            for (std::int32_t e = 0; e < E; ++e) {
                h_mask[e] = (sk == ExpertSubsetKind::ReplicaGated)
                                ? eplb::pack_replica_meta(e % 2, 2, 0)
                                : ((e % 3 != 0) ? 1U : 0U);
            }
            DeviceBuffer d_mask(dev.device_id(), h_mask.size() * sizeof(std::uint32_t));
            h2d_sync(d_mask.data(), h_mask.data(), d_mask.size());
            ExpertSubset subset{sk, make_dev_tensor(d_mask, DType::U32, {E})};

            for (const std::int32_t T : {1, 4, 8, 16, 32}) {
                CAPTURE(T);
                const std::int32_t live = (T == 1) ? 1 : (T - 1);
                std::uint64_t seq       = 0;
                std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
                for (auto& v : h_x) {
                    v = float_to_bf16_bits_rn(
                        test_util::uniform_f32(seq++, 0xD910ULL + T, -0.7F, 0.7F));
                }
                std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
                std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
                for (std::int32_t t = 0; t < T; ++t) {
                    for (std::int32_t j = 0; j < K; ++j) {
                        h_ids[static_cast<std::size_t>(t) * K + j] =
                            (j < 2) ? (phys_e + ((t + j) % 4)) : ((t * 5 + j * 3) % E);
                        h_wts[static_cast<std::size_t>(t) * K + j] = 1.0F / static_cast<float>(K);
                    }
                }
                std::vector<std::uint16_t> h_res(static_cast<std::size_t>(T) * H);
                std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H);
                for (std::size_t i = 0; i < h_res.size(); ++i) {
                    h_res[i]     = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 0xD920ULL + T, -0.4F, 0.4F));
                    h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
                }

                DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
                DeviceBuffer d_ids(dev.device_id(), h_ids.size() * sizeof(std::int32_t));
                DeviceBuffer d_wts(dev.device_id(), h_wts.size() * sizeof(float));
                DeviceBuffer d_hits(dev.device_id(), static_cast<std::size_t>(E) * sizeof(std::uint32_t));
                DeviceBuffer d_lim(dev.device_id(), sizeof(std::int32_t));
                h2d_sync(d_x.data(), h_x.data(), d_x.size());
                h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
                h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());
                h2d_sync(d_lim.data(), &live, sizeof(std::int32_t));
                CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));

                const std::size_t out_bytes = h_res.size() * 2U;
                CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
                h2d_sync(d_out.span().data, h_res.data(), out_bytes);

                const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                    spec, SharedExpertSpec{}, sk, DType::BF16, MoeEpilogue::AddResidual, 1, T);
                CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
                WorkspaceArena ws(d_ws.span());
                poison_u8_ff(d_ws.span(), stream);

                Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
                Tensor t_out(d_out.span(), DType::BF16, {H, T});
                ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                    make_dev_tensor(d_wts, DType::FP32, {K, T})};
                MoeExecOptions opts{};
                opts.hit_counter =
                    MoeHitCounter{reinterpret_cast<std::uint32_t*>(d_hits.data()), nullptr, 0U};
                opts.validity.active_limit = make_dev_tensor(d_lim, DType::I32, {1});

                routed_moe(t_x, spec, experts, routes, subset, SharedExpertTerm{},
                           MoeEpilogue::AddResidual, t_out, ws, exec, opts);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<double> ref_out;
                std::vector<std::uint32_t> ref_hits;
                reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), sk,
                                         h_mask.data(), HostSharedExpertRef{},
                                         MoeEpilogue::AddResidual, h_res_f64.data(), nullptr, 1,
                                         static_cast<std::uint32_t>(live), 0U, ref_out, &ref_hits);

                std::vector<std::uint16_t> got(ref_out.size());
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes,
                                      cudaMemcpyDeviceToHost));
                std::vector<std::uint16_t> got_live(got.begin(),
                                                    got.begin() + static_cast<std::size_t>(live) * H);
                std::vector<double> ref_live(ref_out.begin(),
                                             ref_out.begin() + static_cast<std::size_t>(live) * H);
                const auto m = compare_f64_vs_bf16(ref_live, got_live);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9995);
                CHECK(m.rel_l2 < 0.015);
                for (std::size_t i = static_cast<std::size_t>(live) * H; i < got.size(); ++i) {
                    CHECK(got[i] == h_res[i]);
                }
                std::vector<std::uint32_t> got_hits(E);
                CUDA_CHECK(
                    cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
                CHECK(got_hits == ref_hits);
            }
        }
    }

    {
        auto gu_bank = DeviceSyntheticBank::create(
            dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, E, 2 * I, H, 0xDA01ULL, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(
            dev, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, E, H, I, 0xDA02ULL, 0.25F);

        ExpertBankDeviceView bank{gu_bank.dev_matrix_view, dn_bank.dev_matrix_view,
                                  static_cast<std::uint32_t>(E), MemoryKind::Device,
                                  dev.device_id()};
        MoeExpertsView experts{};
        experts.bank = bank;
        HostMoeBankRef hbank{&gu_bank.host.parent, &dn_bank.host.parent, nullptr,
                             static_cast<std::uint32_t>(E)};

        RoutedMoeSpec spec{};
        spec.experts            = E;
        spec.top_k              = K;
        spec.ffn.hidden         = H;
        spec.ffn.intermediate   = I;
        spec.ffn.gate_up_qtype  = QType::NVFP4;
        spec.ffn.down_qtype     = QType::NVFP4;
        spec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
        spec.ffn.gate_up_policy = ActivationPolicy::A16Only;
        spec.ffn.down_policy    = ActivationPolicy::A16Only;
        spec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};

        for (const std::int32_t T : {1, 4, 8, 16, 32}) {
            CAPTURE(T);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 0xDA10ULL + T, -0.5F, 0.5F));
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (std::int32_t t = 0; t < T; ++t) {
                for (std::int32_t j = 0; j < K; ++j) {
                    h_ids[static_cast<std::size_t>(t) * K + j] = (t * 3 + j) % E;
                    h_wts[static_cast<std::size_t>(t) * K + j] = 1.0F / static_cast<float>(K);
                }
            }
            for (int h = 0; h < H; ++h) {
                h_x[h] = float_to_bf16_bits_rn((h & 1) ? 1.0e-35F : -5.0e-36F);
            }
            if (T >= 4) {
                for (int h = 0; h < H; ++h) {
                    h_x[static_cast<std::size_t>(1) * H + h] =
                        float_to_bf16_bits_rn((h == 0) ? 4096.0F : 0.0F);
                }
                h_wts[static_cast<std::size_t>(2) * K + 0] = std::ldexp(1.0F, -120);
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * sizeof(std::int32_t));
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * sizeof(float));
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * sizeof(float);
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, SharedExpertSpec{}, ExpertSubsetKind::All, DType::FP32, MoeEpilogue::Write, 1,
                T);
            CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            poison_u8_ff(d_ws.span(), stream);
            poison_f32_qnan(d_out.span(), stream);

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::FP32, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            routed_moe(t_x, spec, experts, routes, {}, SharedExpertTerm{}, MoeEpilogue::Write,
                       t_out, ws, exec);
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<double> ref_out;
            reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                     ExpertSubsetKind::All, nullptr, HostSharedExpertRef{},
                                     MoeEpilogue::Write, nullptr, nullptr, 1,
                                     static_cast<std::uint32_t>(T), 0U, ref_out, nullptr);
            std::vector<float> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
            for (std::int32_t t = 0; t < T; ++t) {
                CAPTURE(t);
                std::vector<float> gt(got.begin() + static_cast<std::size_t>(t) * H,
                                      got.begin() + static_cast<std::size_t>(t + 1) * H);
                std::vector<double> rt(ref_out.begin() + static_cast<std::size_t>(t) * H,
                                       ref_out.begin() + static_cast<std::size_t>(t + 1) * H);
                const auto m = compare_f64_vs_fp32(rt, gt);
                CHECK(m.nonfinite == 0);
                CHECK(m.rel_l2 < 0.015);
            }

            if (T >= 4) {
                auto h_x_nan = h_x;
                h_x_nan[static_cast<std::size_t>(T - 1) * H + 7] = 0x7FC0U;
                h2d_sync(d_x.data(), h_x_nan.data(), d_x.size());
                poison_u8_ff(d_ws.span(), stream);
                poison_f32_qnan(d_out.span(), stream);
                routed_moe(t_x, spec, experts, routes, {}, SharedExpertTerm{}, MoeEpilogue::Write,
                           t_out, ws, exec);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes,
                                      cudaMemcpyDeviceToHost));
                int bleed = 0;
                for (std::int32_t t = 0; t < T - 1; ++t) {
                    for (int h = 0; h < H; ++h) {
                        if (!std::isfinite(got[static_cast<std::size_t>(t) * H + h])) { ++bleed; }
                    }
                }
                CHECK(bleed == 0);
            }
        }
    }
}

TEST_CASE("v100 regression: Q4_G64_FP16 linear_candidates at T=4,8,16,17,24,32 (VoltaQpn/raw, x_fb, ties, partial rows, bias, CUDA graph)") {
    using namespace test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto check_keys = [](const std::vector<std::int64_t>& got,
                         const std::vector<std::int64_t>& ref, int tokens, int eff_k,
                         bool exact_bits) {
        REQUIRE(got.size() == ref.size());
        REQUIRE(got.size() == static_cast<std::size_t>(tokens) * static_cast<std::size_t>(eff_k));
        for (int t = 0; t < tokens; ++t) {
            CAPTURE(t);
            for (int r = 0; r < eff_k; ++r) {
                const auto g = static_cast<std::uint64_t>(got[static_cast<std::size_t>(t) * eff_k + r]);
                const auto e = static_cast<std::uint64_t>(ref[static_cast<std::size_t>(t) * eff_k + r]);
                if (r > 0) {
                    const auto prev = static_cast<std::uint64_t>(
                        got[static_cast<std::size_t>(t) * eff_k + r - 1]);
                    if (prev != 0ULL || g != 0ULL) { CHECK(prev >= g); }
                    if (g != 0ULL) { CHECK(prev > g); }
                }
                if (exact_bits || e == 0ULL) {
                    CHECK(g == e);
                } else {
                    const float gs = unpack_candidate_score(g);
                    const float es = unpack_candidate_score(e);
                    CHECK(std::abs(gs - es) <= 1.5e-2F * std::max(1.0F, std::abs(es)));
                    if (r == 0) { CHECK(unpack_candidate_id(g) == unpack_candidate_id(e)); }
                }
            }
        }
    };

    struct ShapeCfg {
        int rows;
        int k;
        bool prepack;
        bool with_bias;
        bool use_id_map;
    };
    const std::array<ShapeCfg, 5> shapes{{
        {4608, 512, true, true, false},
        {4608, 512, false, false, true},
        {544, 512, true, true, false},
        {300, 128, false, true, true},
        {96, 128, false, false, false},
    }};

    for (std::size_t si = 0; si < shapes.size(); ++si) {
        const auto& sc = shapes[si];
        CAPTURE(si);
        CAPTURE(sc.rows);
        CAPTURE(sc.k);
        CAPTURE(sc.prepack);
        CAPTURE(sc.with_bias);

        auto wb = make_test_weight(dev, QType::Q4_G64_FP16, sc.rows, sc.k, 0xE100ULL + si * 31, 0.25F);
        if (sc.prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        } else {
            REQUIRE(wb.weight.prepared.storage_tag == 0U);
        }

        auto h_bias = make_host_bf16(static_cast<std::size_t>(sc.rows), 0xE200ULL + si * 19, 0.5F);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {sc.rows});
        const Tensor* bias_ptr  = sc.with_bias ? &t_bias : nullptr;
        const std::uint16_t* hb = sc.with_bias ? h_bias.data() : nullptr;

        std::vector<std::int32_t> h_map(sc.rows);
        for (int r = 0; r < sc.rows; ++r) {
            h_map[r] = (r % 29 == 7) ? INT_MAX : (20000 + (sc.rows - 1 - r) * 3);
        }
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        h2d_sync(d_map.data(), h_map.data(), d_map.size());
        Tensor t_map(d_map.span(), DType::I32, {sc.rows});

        for (const int T : {4, 8, 16, 17, 24, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * T,
                                      0xE300ULL + si * 100 + T, 0.8F);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {sc.k, T});

            const std::array<CandidateSpec, 3> specs{{
                CandidateSpec{.kind = CandidateKind::Top1,
                              .k = 1,
                              .token_begin = sc.use_id_map ? 0 : 12,
                              .token_domain = sc.use_id_map ? 0 : (12 + sc.rows - 3),
                              .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
                CandidateSpec{.kind = CandidateKind::TopK,
                              .k = (si == 4) ? 5 : 16,
                              .token_begin = sc.use_id_map ? 0 : 7,
                              .token_domain = sc.use_id_map ? 0 : (7 + sc.rows - 2),
                              .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
                CandidateSpec{.kind = CandidateKind::TopK,
                              .k = 32,
                              .token_begin = 0,
                              .token_domain = sc.rows,
                              .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
            }};

            for (const auto& spec : specs) {
                const int eff_k = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
                if (si >= 2 && eff_k == 32 && T != 17 && T != 32) { continue; }
                CAPTURE(static_cast<int>(spec.kind));
                CAPTURE(eff_k);

                const std::size_t ws_bytes = std::max<std::size_t>(
                    256U, linear_candidates_workspace_capacity_bytes(
                              QType::Q4_G64_FP16, wb.weight.layout, sc.rows, sc.k, spec,
                              ActivationPolicy::A16Only, 1, T, sc.with_bias));
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
                WorkspaceArena ws(d_ws.span());
                poison_u8_ff(d_ws.span(), stream);

                CanaryDeviceBuffer d_out(
                    dev.device_id(),
                    static_cast<std::size_t>(eff_k) * static_cast<std::size_t>(T) * sizeof(std::int64_t));
                poison_u8_ff(d_out.span(), stream);
                Tensor t_out(d_out.span(), DType::I64, {eff_k, T});

                linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                                  bias_ptr);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k) * T);
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view, h_x.data(), T, hb, spec,
                                                sc.use_id_map ? h_map.data() : nullptr, h_ref);
                check_keys(h_got, h_ref, T, eff_k, false);
            }
        }
    }

    for (const bool prepack : {true, false}) {
        CAPTURE(prepack);
        constexpr int N = 512;
        constexpr int K = 512;
        auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K,
                                           prepack ? 0xE401ULL : 0xE402ULL, 0.25F);
        if (prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        }

        for (const int T : {4, 8, 16, 17, 24, 32}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0xE410ULL + T, 0.5F);
            for (int c = 0; c < K; ++c) {
                h_x[c] = float_to_bf16_bits_rn((c == 3) ? 65536.0F : ((c == 11) ? -32768.0F : 0.0F));
            }
            for (int c = 0; c < K; ++c) {
                h_x[static_cast<std::size_t>(1) * K + c] =
                    float_to_bf16_bits_rn((c & 1) ? 1.0e-35F : -5.0e-36F);
            }
            for (int c = 0; c < K; ++c) { h_x[static_cast<std::size_t>(2) * K + c] = 0U; }
            h_x[static_cast<std::size_t>(T - 1) * K + 5] = 0x7FC0U;

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {K, T});

            for (const CandidateSpec spec : {
                     CandidateSpec{.kind = CandidateKind::Top1, .k = 1},
                     CandidateSpec{.kind = CandidateKind::TopK, .k = 16},
                 }) {
                const int eff_k          = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
                const std::size_t ws_b   = std::max<std::size_t>(
                    256U, linear_candidates_workspace_capacity_bytes(
                              QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                              ActivationPolicy::A16Only, 1, T, false));
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
                WorkspaceArena ws(d_ws.span());
                poison_u8_ff(d_ws.span(), stream);
                CanaryDeviceBuffer d_out(dev.device_id(),
                                         static_cast<std::size_t>(eff_k) * T * sizeof(std::int64_t));
                poison_u8_ff(d_out.span(), stream);
                Tensor t_out(d_out.span(), DType::I64, {eff_k, T});

                linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k) * T);
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view, h_x.data(), T, nullptr, spec, nullptr,
                                                h_ref);

                for (int r = 0; r < eff_k; ++r) {
                    CHECK(h_got[static_cast<std::size_t>(2) * eff_k + r] ==
                          h_ref[static_cast<std::size_t>(2) * eff_k + r]);
                    CHECK(h_got[static_cast<std::size_t>(T - 1) * eff_k + r] == 0LL);
                }
                check_keys(h_got, h_ref, T, eff_k, false);
            }
        }
    }

    for (const bool prepack : {true, false}) {
        CAPTURE(prepack);
        constexpr int N = 4608;
        constexpr int K = 512;
        auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K,
                                           prepack ? 0xE501ULL : 0xE502ULL, 0.25F);
        if (prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        }

        std::vector<std::uint16_t> h_bias(N);
        for (int r = 0; r < N; ++r) {
            const int bucket = r % 5;
            const float bv   = (bucket == 0) ? 4.0F : ((bucket == 1) ? 2.0F : -1.0F);
            h_bias[r]        = float_to_bf16_bits_rn(bv);
        }
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {N});

        std::vector<std::int32_t> h_map(N);
        for (int r = 0; r < N; ++r) { h_map[r] = 100000 + (N - 1 - r); }
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        h2d_sync(d_map.data(), h_map.data(), d_map.size());
        Tensor t_map(d_map.span(), DType::I32, {N});

        for (const int T : {8, 17, 32}) {
            CAPTURE(T);
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(K) * T, 0U);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            Tensor t_x(d_x.span(), DType::BF16, {K, T});

            for (const bool mapped : {false, true}) {
                CandidateSpec spec{.kind = CandidateKind::TopK,
                                   .k = 16,
                                   .token_begin = mapped ? 0 : 100,
                                   .token_domain = mapped ? 0 : (100 + N),
                                   .row_to_global_ids = mapped ? &t_map : nullptr};
                const std::size_t ws_b = std::max<std::size_t>(
                    256U, linear_candidates_workspace_capacity_bytes(
                              QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                              ActivationPolicy::A16Only, 1, T, true));
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
                WorkspaceArena ws(d_ws.span());
                poison_u8_ff(d_ws.span(), stream);
                CanaryDeviceBuffer d_out(dev.device_id(),
                                         static_cast<std::size_t>(16) * T * sizeof(std::int64_t));
                Tensor t_out(d_out.span(), DType::I64, {16, T});

                linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                                  &t_bias);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(16) * T);
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view, h_x.data(), T, h_bias.data(), spec,
                                                mapped ? h_map.data() : nullptr, h_ref);
                check_keys(h_got, h_ref, T, 16, true);
            }
        }
    }

    {
        constexpr int N = 4608;
        constexpr int K = 512;
        auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K, 0xE601ULL, 0.22F);
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);
        auto h_bias = make_host_bf16(N, 0xE602ULL, 0.4F);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {N});

        for (const int T : {8, 16, 24, 32}) {
            CAPTURE(T);
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = 16};
            const std::size_t ws_b = std::max<std::size_t>(
                256U, linear_candidates_workspace_capacity_bytes(
                          QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                          ActivationPolicy::A16Only, 1, T, true));
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
            WorkspaceArena ws(d_ws.span());
            CanaryDeviceBuffer d_out(dev.device_id(),
                                     static_cast<std::size_t>(16) * T * sizeof(std::int64_t));
            Tensor t_out(d_out.span(), DType::I64, {16, T});

            auto h_x0 = make_host_bf16(static_cast<std::size_t>(K) * T, 0xE610ULL + T, 0.7F);
            auto h_x1 = make_host_bf16(static_cast<std::size_t>(K) * T, 0xE620ULL + T, 0.7F);
            for (int c = 0; c < K; ++c) {
                h_x1[static_cast<std::size_t>(1) * K + c] =
                    float_to_bf16_bits_rn((c == 7) ? 65536.0F : 0.0F);
            }

            DeviceBuffer d_x(dev.device_id(), h_x0.size() * 2U);
            Tensor t_x(d_x.span(), DType::BF16, {K, T});

            cudaGraph_t graph     = nullptr;
            cudaGraphExec_t gexec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                              &t_bias);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            for (int rep = 0; rep < 2; ++rep) {
                const auto& hx = (rep == 0) ? h_x0 : h_x1;
                h2d_sync(d_x.data(), hx.data(), d_x.size());
                poison_u8_ff(d_ws.span(), stream);
                poison_u8_ff(d_out.span(), stream);
                CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(16) * T);
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view, hx.data(), T, h_bias.data(), spec,
                                                nullptr, h_ref);
                check_keys(h_got, h_ref, T, 16, false);
            }

            CUDA_CHECK(cudaGraphExecDestroy(gexec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
}

TEST_CASE("v100 regression: Q4_G64_FP16 linear_candidates at T=1 (Top1/TopK16/TopK32, VoltaQpn/raw, K>2048, prescale, x_fb, ties, CUDA graph)") {
    using namespace test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto check_t1_keys = [](const std::vector<std::int64_t>& got,
                            const std::vector<std::int64_t>& ref, int eff_k, bool exact_bits) {
        REQUIRE(got.size() == ref.size());
        REQUIRE(got.size() == static_cast<std::size_t>(eff_k));
        for (int r = 0; r < eff_k; ++r) {
            const auto g = static_cast<std::uint64_t>(got[static_cast<std::size_t>(r)]);
            const auto e = static_cast<std::uint64_t>(ref[static_cast<std::size_t>(r)]);
            if (r > 0) {
                const auto prev = static_cast<std::uint64_t>(got[static_cast<std::size_t>(r - 1)]);
                if (prev != 0ULL || g != 0ULL) { CHECK(prev >= g); }
                if (g != 0ULL) { CHECK(prev > g); }
            }
            if (exact_bits || e == 0ULL) {
                CHECK(g == e);
            } else {
                const float gs = unpack_candidate_score(g);
                const float es = unpack_candidate_score(e);
                CHECK(std::abs(gs - es) <= 1.5e-2F * std::max(1.0F, std::abs(es)));
                if (r == 0) { CHECK(unpack_candidate_id(g) == unpack_candidate_id(e)); }
            }
        }
    };

    struct ShapeCfg {
        int rows;
        int k;
        bool prepack;
        bool with_bias;
        bool use_id_map;
    };
    const std::array<ShapeCfg, 7> shapes{{
        {4608, 2048, true, true, false},
        {4608, 2048, false, false, true},
        {512, 4096, true, true, true},
        {512, 4096, false, true, false},
        {544, 512, true, true, false},
        {300, 64, false, true, true},
        {96, 128, false, false, false},
    }};

    for (std::size_t si = 0; si < shapes.size(); ++si) {
        const auto& sc = shapes[si];
        CAPTURE(si);
        CAPTURE(sc.rows);
        CAPTURE(sc.k);
        CAPTURE(sc.prepack);
        CAPTURE(sc.with_bias);

        auto wb = make_test_weight(dev, QType::Q4_G64_FP16, sc.rows, sc.k, 0xD100ULL + si * 37,
                                   0.22F);
        if (sc.prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        } else {
            REQUIRE(wb.weight.prepared.storage_tag == 0U);
        }

        auto h_bias = make_host_bf16(static_cast<std::size_t>(sc.rows), 0xD200ULL + si * 23, 0.5F);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {sc.rows});
        const Tensor* bias_ptr  = sc.with_bias ? &t_bias : nullptr;
        const std::uint16_t* hb = sc.with_bias ? h_bias.data() : nullptr;

        std::vector<std::int32_t> h_map(static_cast<std::size_t>(sc.rows));
        for (int r = 0; r < sc.rows; ++r) {
            h_map[static_cast<std::size_t>(r)] =
                (r % 29 == 7) ? INT_MAX : (30000 + (sc.rows - 1 - r) * 3);
        }
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        h2d_sync(d_map.data(), h_map.data(), d_map.size());
        Tensor t_map(d_map.span(), DType::I32, {sc.rows});

        auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k), 0xD300ULL + si * 101, 0.8F);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        h2d_sync(d_x.data(), h_x.data(), d_x.size());
        Tensor t_x(d_x.span(), DType::BF16, {sc.k, 1});

        const std::array<CandidateSpec, 3> specs{{
            CandidateSpec{.kind = CandidateKind::Top1,
                          .k = 1,
                          .token_begin = sc.use_id_map ? 0 : 12,
                          .token_domain = sc.use_id_map ? 0 : (12 + sc.rows - 3),
                          .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
            CandidateSpec{.kind = CandidateKind::TopK,
                          .k = 16,
                          .token_begin = sc.use_id_map ? 0 : 7,
                          .token_domain = sc.use_id_map ? 0 : (7 + sc.rows - 2),
                          .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
            CandidateSpec{.kind = CandidateKind::TopK,
                          .k = 32,
                          .token_begin = 0,
                          .token_domain = sc.rows,
                          .row_to_global_ids = sc.use_id_map ? &t_map : nullptr},
        }};

        for (const auto& spec : specs) {
            const int eff_k = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
            CAPTURE(static_cast<int>(spec.kind));
            CAPTURE(eff_k);

            const std::size_t ws_bytes = std::max<std::size_t>(
                256U, linear_candidates_workspace_capacity_bytes(
                          QType::Q4_G64_FP16, wb.weight.layout, sc.rows, sc.k, spec,
                          ActivationPolicy::A16Only, 1, 1, sc.with_bias));
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            WorkspaceArena ws(d_ws.span());
            poison_u8_ff(d_ws.span(), stream);

            CanaryDeviceBuffer d_out(dev.device_id(),
                                     static_cast<std::size_t>(eff_k) * sizeof(std::int64_t));
            poison_u8_ff(d_out.span(), stream);
            Tensor t_out(d_out.span(), DType::I64, {eff_k, 1});

            linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                              bias_ptr);
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                  h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
            std::vector<std::int64_t> h_ref;
            reference_linear_candidates_f64(wb.host_view, h_x.data(), 1, hb, spec,
                                            sc.use_id_map ? h_map.data() : nullptr, h_ref);
            check_t1_keys(h_got, h_ref, eff_k, false);
        }
    }

    for (const bool prepack : {true, false}) {
        for (const int K : {512, 4096}) {
            CAPTURE(prepack);
            CAPTURE(K);
            constexpr int N = 512;
            auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K,
                                               0xD400ULL + static_cast<std::uint64_t>(K) + prepack,
                                               0.25F);
            if (prepack) {
                prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
                dev.synchronize();
                REQUIRE(wb.weight.prepared.storage_tag != 0U);
            }

            enum class FallbackInputPattern : int {
                LargeFinite,
                OverflowFp16,
                Subnormal,
                AllZero,
                NonFiniteNan,
                MultiSlabOverflow,
            };
            constexpr FallbackInputPattern kPatterns[] = {
                FallbackInputPattern::LargeFinite,
                FallbackInputPattern::OverflowFp16,
                FallbackInputPattern::Subnormal,
                FallbackInputPattern::AllZero,
                FallbackInputPattern::NonFiniteNan,
                FallbackInputPattern::MultiSlabOverflow,
            };
            for (const FallbackInputPattern pat : kPatterns) {
                if (pat == FallbackInputPattern::MultiSlabOverflow && K <= 2048) { continue; }
                CAPTURE(static_cast<int>(pat));
                std::vector<std::uint16_t> h_x(static_cast<std::size_t>(K), 0U);
                switch (pat) {
                case FallbackInputPattern::LargeFinite:
                    h_x[3]     = float_to_bf16_bits_rn(2048.0F);
                    h_x[K - 5] = float_to_bf16_bits_rn(-512.0F);
                    break;
                case FallbackInputPattern::OverflowFp16:
                    h_x[3]     = float_to_bf16_bits_rn(65536.0F);
                    h_x[11]    = float_to_bf16_bits_rn(-32768.0F);
                    break;
                case FallbackInputPattern::Subnormal:
                    for (int c = 0; c < K; ++c) {
                        h_x[static_cast<std::size_t>(c)] =
                            float_to_bf16_bits_rn((c & 1) ? 1.0e-35F : -5.0e-36F);
                    }
                    break;
                case FallbackInputPattern::AllZero:
                    break;
                case FallbackInputPattern::NonFiniteNan:
                    h_x[0]     = float_to_bf16_bits_rn(1.0F);
                    h_x[K - 3] = 0x7FC0U;
                    break;
                case FallbackInputPattern::MultiSlabOverflow:
                    h_x[7]     = float_to_bf16_bits_rn(2.0F);
                    h_x[K - 7] = float_to_bf16_bits_rn(65536.0F);
                    break;
                }

                DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
                h2d_sync(d_x.data(), h_x.data(), d_x.size());
                Tensor t_x(d_x.span(), DType::BF16, {K, 1});

                for (const CandidateSpec spec : {
                         CandidateSpec{.kind = CandidateKind::Top1, .k = 1},
                         CandidateSpec{.kind = CandidateKind::TopK, .k = 16},
                         CandidateSpec{.kind = CandidateKind::TopK, .k = 32},
                     }) {
                    const int eff_k = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
                    const std::size_t ws_b = std::max<std::size_t>(
                        256U, linear_candidates_workspace_capacity_bytes(
                                  QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                                  ActivationPolicy::A16Only, 1, 1, false));
                    CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
                    WorkspaceArena ws(d_ws.span());
                    poison_u8_ff(d_ws.span(), stream);
                    CanaryDeviceBuffer d_out(dev.device_id(),
                                             static_cast<std::size_t>(eff_k) * sizeof(std::int64_t));
                    poison_u8_ff(d_out.span(), stream);
                    Tensor t_out(d_out.span(), DType::I64, {eff_k, 1});

                    linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws,
                                      exec);
                    dev.synchronize();
                    CHECK(d_ws.verify_guards());
                    CHECK(d_out.verify_guards());

                    std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k));
                    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                          h_got.size() * sizeof(std::int64_t),
                                          cudaMemcpyDeviceToHost));
                    std::vector<std::int64_t> h_ref;
                    reference_linear_candidates_f64(wb.host_view, h_x.data(), 1, nullptr, spec,
                                                    nullptr, h_ref);
                    const bool exact = (pat == FallbackInputPattern::AllZero ||
                                        pat == FallbackInputPattern::NonFiniteNan);
                    check_t1_keys(h_got, h_ref, eff_k, exact);
                }
            }
        }
    }

    for (const bool prepack : {true, false}) {
        CAPTURE(prepack);
        constexpr int N = 9216;
        constexpr int K = 512;
        auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K,
                                           prepack ? 0xD501ULL : 0xD502ULL, 0.25F);
        if (prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        }

        std::vector<std::uint16_t> h_bias(N);
        for (int r = 0; r < N; ++r) {
            const int bucket = r % 5;
            const float bv   = (bucket == 0) ? 4.0F : ((bucket == 1) ? 2.0F : -1.0F);
            h_bias[static_cast<std::size_t>(r)] = float_to_bf16_bits_rn(bv);
        }
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {N});

        std::vector<std::int32_t> h_map(N);
        for (int r = 0; r < N; ++r) {
            h_map[static_cast<std::size_t>(r)] = 200000 + (N - 1 - r);
        }
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        h2d_sync(d_map.data(), h_map.data(), d_map.size());
        Tensor t_map(d_map.span(), DType::I32, {N});

        std::vector<std::uint16_t> h_x(K, 0U);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        h2d_sync(d_x.data(), h_x.data(), d_x.size());
        Tensor t_x(d_x.span(), DType::BF16, {K, 1});

        for (const bool mapped : {false, true}) {
            for (const int eff_k : {1, 16, 32}) {
                CandidateSpec spec{.kind = (eff_k == 1) ? CandidateKind::Top1 : CandidateKind::TopK,
                                   .k = eff_k,
                                   .token_begin = mapped ? 0 : 100,
                                   .token_domain = mapped ? 0 : (100 + N),
                                   .row_to_global_ids = mapped ? &t_map : nullptr};
                const std::size_t ws_b = std::max<std::size_t>(
                    256U, linear_candidates_workspace_capacity_bytes(
                              QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                              ActivationPolicy::A16Only, 1, 1, true));
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
                WorkspaceArena ws(d_ws.span());
                poison_u8_ff(d_ws.span(), stream);
                CanaryDeviceBuffer d_out(dev.device_id(),
                                         static_cast<std::size_t>(eff_k) * sizeof(std::int64_t));
                Tensor t_out(d_out.span(), DType::I64, {eff_k, 1});

                linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                                  &t_bias);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k));
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view, h_x.data(), 1, h_bias.data(), spec,
                                                mapped ? h_map.data() : nullptr, h_ref);
                check_t1_keys(h_got, h_ref, eff_k, true);
            }
        }
    }

    {
        constexpr int N = 4608;
        constexpr int K = 2048;
        auto wb         = make_test_weight(dev, QType::Q4_G64_FP16, N, K, 0xD601ULL, 0.22F);
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);
        auto h_bias = make_host_bf16(N, 0xD602ULL, 0.4F);
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 2U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());
        Tensor t_bias(d_bias.span(), DType::BF16, {N});

        for (const CandidateSpec spec : {
                 CandidateSpec{.kind = CandidateKind::Top1, .k = 1},
                 CandidateSpec{.kind = CandidateKind::TopK, .k = 16},
                 CandidateSpec{.kind = CandidateKind::TopK, .k = 32},
             }) {
            const int eff_k        = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
            const std::size_t ws_b = std::max<std::size_t>(
                256U, linear_candidates_workspace_capacity_bytes(
                          QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                          ActivationPolicy::A16Only, 1, 1, true));
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
            WorkspaceArena ws(d_ws.span());
            CanaryDeviceBuffer d_out(dev.device_id(),
                                     static_cast<std::size_t>(eff_k) * sizeof(std::int64_t));
            Tensor t_out(d_out.span(), DType::I64, {eff_k, 1});
            DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(K) * 2U);
            Tensor t_x(d_x.span(), DType::BF16, {K, 1});

            cudaGraph_t graph     = nullptr;
            cudaGraphExec_t gexec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec,
                              &t_bias);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            std::array<std::vector<std::uint16_t>, 4> inputs;
            inputs[0] = make_host_bf16(K, 0xD610ULL + eff_k, 0.7F);
            inputs[1].assign(K, 0U);
            inputs[1][9] = float_to_bf16_bits_rn(2048.0F);
            inputs[2].assign(K, 0U);
            inputs[2][7] = float_to_bf16_bits_rn(65536.0F);
            inputs[3].assign(K, 0U);
            inputs[3][5] = 0x7FC0U;

            for (int rep = 0; rep < 4; ++rep) {
                h2d_sync(d_x.data(), inputs[static_cast<std::size_t>(rep)].data(), d_x.size());
                poison_u8_ff(d_ws.span(), stream);
                poison_u8_ff(d_out.span(), stream);
                CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k));
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                      h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
                std::vector<std::int64_t> h_ref;
                reference_linear_candidates_f64(wb.host_view,
                                                inputs[static_cast<std::size_t>(rep)].data(), 1,
                                                h_bias.data(), spec, nullptr, h_ref);
                check_t1_keys(h_got, h_ref, eff_k, rep == 3);
            }

            CUDA_CHECK(cudaGraphExecDestroy(gexec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }

    for (const bool prepack : {true, false}) {
        CAPTURE(prepack);
        constexpr int N          = 512;
        constexpr int K          = 512;
        constexpr int kRowA      = 37;
        constexpr int kRowB      = 5;
        auto wb                  = make_test_weight(dev, QType::Q4_G64_FP16, N, K, 0xD701ULL + prepack, 0.25F);
        const std::uint64_t sh[]{static_cast<std::uint64_t>(N), static_cast<std::uint64_t>(K)};
        const auto geom          = weight_geometry(QType::Q4_G64_FP16, wb.weight.layout, sh);
        std::fill(wb.host_bytes.begin(), wb.host_bytes.end(), std::uint8_t{0});
        const std::size_t groups = geom.padded_columns / 64U;
        const std::size_t row_b  = geom.padded_columns / 2U;
        auto* codes              = wb.host_bytes.data();
        auto* scales =
            reinterpret_cast<std::uint16_t*>(wb.host_bytes.data() + geom.scale_offset);
        const std::uint16_t sc1 = test_util::detail::float_to_fp16_bits_rn(1.0F);
        for (int r = 0; r < N; ++r) {
            for (std::size_t g = 0; g < groups; ++g) {
                scales[static_cast<std::size_t>(r) * groups + g] = sc1;
            }
        }
        codes[static_cast<std::size_t>(kRowA) * row_b + 0] = 0x07U;
        codes[static_cast<std::size_t>(kRowA) * row_b + 1] = 0x03U;
        codes[static_cast<std::size_t>(kRowA) * row_b + 4] = 0x07U;
        codes[static_cast<std::size_t>(kRowB) * row_b + 1] = 0x01U;
        h2d_sync(wb.dev_buf.data(), wb.host_bytes.data(), wb.host_bytes.size());
        if (prepack) {
            prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
            dev.synchronize();
            REQUIRE(wb.weight.prepared.storage_tag != 0U);
        }

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(K), 0U);
        h_x[0] = float_to_bf16_bits_rn(64.0F);
        h_x[2] = float_to_bf16_bits_rn(1.0F / 32.0F);
        h_x[8] = float_to_bf16_bits_rn(-64.0F);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        h2d_sync(d_x.data(), h_x.data(), d_x.size());
        Tensor t_x(d_x.span(), DType::BF16, {K, 1});

        for (const CandidateSpec spec : {
                 CandidateSpec{.kind = CandidateKind::Top1, .k = 1},
                 CandidateSpec{.kind = CandidateKind::TopK, .k = 16},
                 CandidateSpec{.kind = CandidateKind::TopK, .k = 32},
             }) {
            const int eff_k        = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
            const std::size_t ws_b = std::max<std::size_t>(
                256U, linear_candidates_workspace_capacity_bytes(
                          QType::Q4_G64_FP16, wb.weight.layout, N, K, spec,
                          ActivationPolicy::A16Only, 1, 1, false));
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_b);
            WorkspaceArena ws(d_ws.span());
            poison_u8_ff(d_ws.span(), stream);
            CanaryDeviceBuffer d_out(dev.device_id(),
                                     static_cast<std::size_t>(eff_k) * sizeof(std::int64_t));
            poison_u8_ff(d_out.span(), stream);
            Tensor t_out(d_out.span(), DType::I64, {eff_k, 1});

            linear_candidates(t_x, wb.weight, t_out, spec, ActivationPolicy::A16Only, ws, exec);
            dev.synchronize();
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(static_cast<std::size_t>(eff_k));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data,
                                  h_got.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
            std::vector<std::int64_t> h_ref;
            reference_linear_candidates_f64(wb.host_view, h_x.data(), 1, nullptr, spec, nullptr,
                                            h_ref);
            check_t1_keys(h_got, h_ref, eff_k, true);
            REQUIRE(unpack_candidate_id(static_cast<std::uint64_t>(h_got[0])) == kRowA);
            REQUIRE(unpack_candidate_score(static_cast<std::uint64_t>(h_got[0])) == 0.09375F);
            if (eff_k > 1) {
                REQUIRE(unpack_candidate_id(static_cast<std::uint64_t>(h_got[1])) == kRowB);
                REQUIRE(unpack_candidate_score(static_cast<std::uint64_t>(h_got[1])) == 0.03125F);
            }
        }
    }
}

TEST_CASE("v100 regression: MoE router E=256 H=2048 K=8 accuracy, ties, edge values, validity, and Graph") {
    using namespace ninfer::test::moe_util;
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr int H = 2048;
    constexpr int E = 256;
    constexpr int K = 8;

    for (const bool has_sh : {true, false}) {
        const int ctrl_rows = E + (has_sh ? 1 : 0);
        auto d_ctrl         = DeviceSyntheticBank::create(dev, QType::BF16, QuantLayout::Contiguous,
                                                          1, ctrl_rows, H, 0xF101ULL + has_sh, 0.35F);
        for (const bool renorm : {true, false}) {
            for (const int T : {1, 2, 4, 8, 16, 32, 64}) {
                if (!renorm && T != 1 && T != 8 && T != 32) { continue; }
                for (const bool large_ws : {false, true}) {
                    if (large_ws && T != 16 && T != 32 && T != 64) { continue; }
                    CAPTURE(has_sh);
                    CAPTURE(renorm);
                    CAPTURE(T);
                    CAPTURE(large_ws);

                    MoeRoutingSpec spec{H, E, K, MoeRoutingKind::TopKSoftmax, has_sh, renorm,
                                        1.0F, 1e-20F, 1, 1};
                    std::uint64_t seq = 0;
                    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
                    for (auto& v : h_x) {
                        v = float_to_bf16_bits_rn(
                            uniform_f32(seq++, 0xF200ULL + T * 7 + has_sh, -0.75F, 0.75F));
                    }

                    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
                    h2d_sync(d_x.data(), h_x.data(), d_x.size());
                    CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
                    CanaryDeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
                    CanaryDeviceBuffer d_sh(dev.device_id(), static_cast<std::size_t>(T) * 4U);

                    const std::size_t tight_ws = route_tokens_workspace_capacity_bytes(spec, 1, T);
                    const std::size_t ws_bytes =
                        large_ws ? std::max<std::size_t>(tight_ws, 1U << 20) : tight_ws;
                    CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
                    poison_u8_ff(d_ws.span(), stream);
                    poison_f32_qnan(d_ids.span(), stream);
                    poison_f32_qnan(d_wts.span(), stream);
                    poison_f32_qnan(d_sh.span(), stream);

                    WorkspaceArena ws(d_ws.span());
                    Tensor t_x(d_x.span(), DType::BF16, {H, T});
                    ExpertRoutes routes{Tensor(d_ids.span(), DType::I32, {K, T}),
                                        Tensor(d_wts.span(), DType::FP32, {K, T})};
                    Tensor t_sh(d_sh.span(), DType::FP32, {T});
                    MoeRoutingInputs inputs{d_ctrl.dev_single_weight, {}};

                    route_tokens(t_x, spec, inputs, routes, has_sh ? &t_sh : nullptr, ws, exec);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CHECK(d_ws.verify_guards());
                    CHECK(d_ids.verify_guards());
                    CHECK(d_wts.verify_guards());
                    CHECK(d_sh.verify_guards());

                    std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * K);
                    std::vector<float> got_wts(static_cast<std::size_t>(T) * K);
                    std::vector<float> got_sh(static_cast<std::size_t>(T), 0.0F);
                    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.span().data, got_wts.size() * 4U,
                                          cudaMemcpyDeviceToHost));
                    if (has_sh) {
                        CUDA_CHECK(cudaMemcpy(got_sh.data(), d_sh.span().data, got_sh.size() * 4U,
                                              cudaMemcpyDeviceToHost));
                    }

                    std::vector<std::int32_t> ref_ids;
                    std::vector<float> ref_wts, ref_sh;
                    reference_route_tokens_f64(
                        h_x.data(), T, spec,
                        reinterpret_cast<const std::uint16_t*>(d_ctrl.host.storage.data()), nullptr,
                        nullptr, 1, static_cast<std::uint32_t>(T), ref_ids, ref_wts,
                        has_sh ? &ref_sh : nullptr);

                    for (std::size_t i = 0; i < ref_ids.size(); ++i) {
                        REQUIRE(got_ids[i] == ref_ids[i]);
                        REQUIRE(std::isfinite(got_wts[i]));
                        REQUIRE(std::fabs(static_cast<double>(got_wts[i]) - ref_wts[i]) < 1e-4);
                    }
                    if (has_sh) {
                        for (int t = 0; t < T; ++t) {
                            REQUIRE(std::isfinite(got_sh[t]));
                            REQUIRE(std::fabs(static_cast<double>(got_sh[t]) - ref_sh[t]) < 1e-4);
                        }
                    }
                }
            }
        }
    }

    for (const int T : {1, 4, 8, 16, 32}) {
        CAPTURE(T);
        constexpr int ctrl_rows = E + 1;
        MoeRoutingSpec spec{H, E, K, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1};
        auto d_ctrl = DeviceSyntheticBank::create(dev, QType::BF16, QuantLayout::Contiguous, 1,
                                                  ctrl_rows, H, 0xF301ULL + T, 0.25F);

        DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(T) * H * 2U);
        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
        CanaryDeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
        CanaryDeviceBuffer d_sh(dev.device_id(), static_cast<std::size_t>(T) * 4U);
        const std::size_t ws_bytes =
            std::max<std::size_t>(route_tokens_workspace_capacity_bytes(spec, 1, T), 1U << 20);
        CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);

        const int stride = (T == 1) ? 1 : 4;
        const int rows   = T / stride;
        DeviceBuffer d_cols(dev.device_id(), static_cast<std::size_t>(rows) * 4U);
        DeviceBuffer d_lim(dev.device_id(), 4U);

        std::vector<std::int32_t> h_cols(static_cast<std::size_t>(rows), stride);
        if (T >= 4) { h_cols[0] = 3; }
        const std::uint32_t active_off = 5U;
        const std::int32_t active_lim =
            static_cast<std::int32_t>(active_off) + (T == 1 ? 1 : T - 1);
        h2d_sync(d_cols.data(), h_cols.data(), d_cols.size());
        h2d_sync(d_lim.data(), &active_lim, 4U);

        Tensor t_x(d_x.span(), DType::BF16, {H, T});
        ExpertRoutes routes{Tensor(d_ids.span(), DType::I32, {K, T}),
                            Tensor(d_wts.span(), DType::FP32, {K, T})};
        Tensor t_sh(d_sh.span(), DType::FP32, {T});
        MoeRoutingInputs inputs{d_ctrl.dev_single_weight, {}};
        MoeExecOptions opts{};
        opts.validity = {Tensor(d_cols.span(), DType::I32, {rows}), stride,
                         Tensor(d_lim.span(), DType::I32, {1}), active_off};

        WorkspaceArena ws(d_ws.span());
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        route_tokens(t_x, spec, inputs, routes, &t_sh, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 3; ++rep) {
            CAPTURE(rep);
            std::vector<std::uint16_t> h_ctrl(static_cast<std::size_t>(ctrl_rows) * H, 0U);
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, kBf16QuietNaN);

            auto is_active = [&](int t) {
                const int live = (T == 1) ? 1 : (T - 1);
                return t < live && (t % stride) < h_cols[static_cast<std::size_t>(t / stride)];
            };

            if (rep == 0) {
                for (int t = 0; t < T; ++t) {
                    if (is_active(t)) {
                        std::fill_n(h_x.data() + static_cast<std::size_t>(t) * H, H,
                                    float_to_bf16_bits_rn(1.0F));
                    }
                }
            } else if (rep == 1) {
                for (int e : {5, 19, 130, 200, 201, 202, 203, 204, 205, 206}) {
                    h_ctrl[static_cast<std::size_t>(e) * H + 0] = float_to_bf16_bits_rn(2.0F);
                }
                h_ctrl[static_cast<std::size_t>(77) * H + 1024] = float_to_bf16_bits_rn(4.0F);
                h_ctrl[static_cast<std::size_t>(12) * H + 2047] = float_to_bf16_bits_rn(1e-6F);
                for (int t = 0; t < T; ++t) {
                    if (!is_active(t)) { continue; }
                    std::fill_n(h_x.data() + static_cast<std::size_t>(t) * H, H, 0U);
                    if (t == 0) {
                        h_x[static_cast<std::size_t>(t) * H + 0]    = float_to_bf16_bits_rn(20000.0F);
                        h_x[static_cast<std::size_t>(t) * H + 1024] = float_to_bf16_bits_rn(20000.0F);
                    } else if (t == 1) {
                        h_x[static_cast<std::size_t>(t) * H + 2047] = float_to_bf16_bits_rn(1e-6F);
                    } else if (t == 2) {
                        std::fill_n(h_x.data() + static_cast<std::size_t>(t) * H, H, kBf16QuietNaN);
                    } else {
                        h_x[static_cast<std::size_t>(t) * H + 0]    = float_to_bf16_bits_rn(1.0F);
                        h_x[static_cast<std::size_t>(t) * H + 1024] = float_to_bf16_bits_rn(1.0F);
                    }
                }
            } else {
                for (int e = 0; e < E; ++e) {
                    if (e != 10 && e != 42 && e != 250) {
                        h_ctrl[static_cast<std::size_t>(e) * H + (e & 1023)] = kBf16QuietNaN;
                    }
                }
                h_ctrl[static_cast<std::size_t>(42) * H + 0]  = float_to_bf16_bits_rn(3.0F);
                h_ctrl[static_cast<std::size_t>(250) * H + 0] = float_to_bf16_bits_rn(2.0F);
                h_ctrl[static_cast<std::size_t>(10) * H + 0]  = float_to_bf16_bits_rn(1.0F);
                h_ctrl[static_cast<std::size_t>(E) * H + 0]   = kBf16QuietNaN;
                for (int t = 0; t < T; ++t) {
                    if (!is_active(t)) { continue; }
                    std::fill_n(h_x.data() + static_cast<std::size_t>(t) * H, H, 0U);
                    h_x[static_cast<std::size_t>(t) * H + 0] = float_to_bf16_bits_rn(1.0F);
                }
            }

            h2d_sync(d_ctrl.dev_buf.data(), h_ctrl.data(), h_ctrl.size() * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);
            poison_u8_ff(d_ws.span(), stream);
            poison_f32_qnan(d_ids.span(), stream);
            poison_f32_qnan(d_wts.span(), stream);
            poison_f32_qnan(d_sh.span(), stream);

            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_ids.verify_guards());
            CHECK(d_wts.verify_guards());
            CHECK(d_sh.verify_guards());

            std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> got_wts(static_cast<std::size_t>(T) * K);
            std::vector<float> got_sh(static_cast<std::size_t>(T));
            CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.span().data, got_wts.size() * 4U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_sh.data(), d_sh.span().data, got_sh.size() * 4U,
                                  cudaMemcpyDeviceToHost));

            for (int t = 0; t < T; ++t) {
                const bool active = is_active(t);
                if (!active || (rep == 1 && t == 2)) {
                    REQUIRE(std::bit_cast<std::uint32_t>(got_sh[t]) == 0U);
                    for (int j = 0; j < K; ++j) {
                        REQUIRE(got_ids[static_cast<std::size_t>(t) * K + j] == -1);
                        REQUIRE(std::bit_cast<std::uint32_t>(
                                    got_wts[static_cast<std::size_t>(t) * K + j]) == 0U);
                    }
                    continue;
                }
                if (rep == 2) {
                    REQUIRE(std::bit_cast<std::uint32_t>(got_sh[t]) == 0U);
                    REQUIRE(got_ids[static_cast<std::size_t>(t) * K + 0] == 42);
                    REQUIRE(got_ids[static_cast<std::size_t>(t) * K + 1] == 250);
                    REQUIRE(got_ids[static_cast<std::size_t>(t) * K + 2] == 10);
                    for (int j = 3; j < K; ++j) {
                        REQUIRE(got_ids[static_cast<std::size_t>(t) * K + j] == -1);
                        REQUIRE(std::bit_cast<std::uint32_t>(
                                    got_wts[static_cast<std::size_t>(t) * K + j]) == 0U);
                    }
                    continue;
                }
                REQUIRE(got_sh[t] == 0.5F);
                if (rep == 0) {
                    for (int j = 0; j < K; ++j) {
                        REQUIRE(got_ids[static_cast<std::size_t>(t) * K + j] == j);
                        REQUIRE(got_wts[static_cast<std::size_t>(t) * K + j] ==
                                doctest::Approx(0.125F));
                    }
                } else if (t == 1) {
                    REQUIRE(got_ids[static_cast<std::size_t>(t) * K + 0] == 12);
                    for (int j = 1; j < K; ++j) {
                        REQUIRE(got_ids[static_cast<std::size_t>(t) * K + j] == j - 1);
                    }
                } else {
                    const int expected_ids[K]{77, 5, 19, 130, 200, 201, 202, 203};
                    for (int j = 0; j < K; ++j) {
                        REQUIRE(got_ids[static_cast<std::size_t>(t) * K + j] == expected_ids[j]);
                    }
                }
            }
        }

        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    {
        auto d_ctrl = DeviceSyntheticBank::create(dev, QType::BF16, QuantLayout::Contiguous, 1, E,
                                                  H, 0xF401ULL, 0.30F);
        std::uint64_t seq = 0;
        std::vector<float> h_bias(E);
        for (auto& b : h_bias) { b = uniform_f32(seq++, 0xF402ULL, -0.25F, 0.25F); }
        DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 4U);
        h2d_sync(d_bias.data(), h_bias.data(), d_bias.size());

        for (const int T : {1, 4, 8, 16, 32}) {
            CAPTURE(T);
            MoeRoutingSpec spec{H, E, K, MoeRoutingKind::TopKSigmoid, false, true, 2.5F, 1e-20F,
                                1, 1};
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(uniform_f32(seq++, 0xF410ULL + T, -0.7F, 0.7F));
            }
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
            CanaryDeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
            CanaryDeviceBuffer d_ws(dev.device_id(),
                                    route_tokens_workspace_capacity_bytes(spec, 1, T));
            poison_u8_ff(d_ws.span(), stream);

            WorkspaceArena ws(d_ws.span());
            Tensor t_x(d_x.span(), DType::BF16, {H, T});
            ExpertRoutes routes{Tensor(d_ids.span(), DType::I32, {K, T}),
                                Tensor(d_wts.span(), DType::FP32, {K, T})};
            MoeRoutingInputs inputs{d_ctrl.dev_single_weight,
                                    Tensor(d_bias.span(), DType::FP32, {E})};

            route_tokens(t_x, spec, inputs, routes, nullptr, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_ids.verify_guards());
            CHECK(d_wts.verify_guards());

            std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> got_wts(static_cast<std::size_t>(T) * K);
            CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.span().data, got_wts.size() * 4U,
                                  cudaMemcpyDeviceToHost));

            std::vector<std::int32_t> ref_ids;
            std::vector<float> ref_wts;
            reference_route_tokens_f64(
                h_x.data(), T, spec,
                reinterpret_cast<const std::uint16_t*>(d_ctrl.host.storage.data()), h_bias.data(),
                nullptr, 1, static_cast<std::uint32_t>(T), ref_ids, ref_wts, nullptr);
            for (std::size_t i = 0; i < ref_ids.size(); ++i) {
                REQUIRE(got_ids[i] == ref_ids[i]);
                REQUIRE(std::fabs(static_cast<double>(got_wts[i]) - ref_wts[i]) < 1e-4);
            }
        }
    }

    {
        constexpr int ctrl_rows = E + 1;
        constexpr int kWinW     = 17;
        constexpr int kWinX     = 99;
        std::vector<std::uint16_t> h_ctrl(static_cast<std::size_t>(ctrl_rows) * H, 0U);
        const std::uint16_t bf16_one  = float_to_bf16_bits_rn(1.0F);
        const std::uint16_t bf16_tiny = float_to_bf16_bits_rn(std::ldexp(1.0F, -26));
        const std::uint16_t bf16_64   = float_to_bf16_bits_rn(64.0F);
        const std::uint16_t bf16_1024 = float_to_bf16_bits_rn(1024.0F);
        const std::uint16_t bf16_8192 = float_to_bf16_bits_rn(8192.0F);
        h_ctrl[static_cast<std::size_t>(kWinW) * H + 0] = bf16_one;
        for (int c = 1; c < 256; ++c) {
            h_ctrl[static_cast<std::size_t>(kWinW) * H + c] = bf16_tiny;
        }
        for (int c = 256; c < 511; ++c) {
            h_ctrl[static_cast<std::size_t>(kWinX) * H + c] = bf16_64;
        }
        DeviceBuffer d_ctrl_buf(dev.device_id(), h_ctrl.size() * 2U);
        h2d_sync(d_ctrl_buf.data(), h_ctrl.data(), d_ctrl_buf.size());
        Weight ctrl_w{};
        ctrl_w.qtype         = QType::BF16;
        ctrl_w.layout        = QuantLayout::Contiguous;
        ctrl_w.n             = ctrl_rows;
        ctrl_w.k             = H;
        ctrl_w.memory_kind   = MemoryKind::Device;
        ctrl_w.device_id     = dev.device_id();
        ctrl_w.qdata         = d_ctrl_buf.data();
        ctrl_w.payload       = d_ctrl_buf.data();
        ctrl_w.payload_bytes = d_ctrl_buf.size();

        MoeRoutingSpec spec{H, E, K, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1};
        for (const int T : {1, 4, 8, 16, 32, 64, 128}) {
            for (const bool large_ws : {false, true}) {
                if (large_ws && T != 16 && T != 32 && T != 64) { continue; }
                CAPTURE(T);
                CAPTURE(large_ws);
                std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, 0U);
                for (int t = 0; t < T; ++t) {
                    auto* xr = h_x.data() + static_cast<std::size_t>(t) * H;
                    if (t == 1) {
                        for (int c = 1; c < 256; ++c) { xr[c] = bf16_1024; }
                    } else if (t == 2) {
                        xr[512] = bf16_one;
                        for (int c = 256; c < 511; ++c) { xr[c] = bf16_tiny; }
                    } else {
                        for (int c = 1; c < 256; ++c) { xr[c] = bf16_8192; }
                    }
                }
                DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
                h2d_sync(d_x.data(), h_x.data(), d_x.size());
                CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
                CanaryDeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
                CanaryDeviceBuffer d_sh(dev.device_id(), static_cast<std::size_t>(T) * 4U);
                const std::size_t tight_ws = route_tokens_workspace_capacity_bytes(spec, 1, T);
                const std::size_t ws_bytes =
                    large_ws ? std::max<std::size_t>(tight_ws, 1U << 20) : tight_ws;
                CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
                poison_u8_ff(d_ws.span(), stream);
                poison_f32_qnan(d_ids.span(), stream);
                poison_f32_qnan(d_wts.span(), stream);
                poison_f32_qnan(d_sh.span(), stream);

                WorkspaceArena ws(d_ws.span());
                Tensor t_x(d_x.span(), DType::BF16, {H, T});
                ExpertRoutes routes{Tensor(d_ids.span(), DType::I32, {K, T}),
                                    Tensor(d_wts.span(), DType::FP32, {K, T})};
                Tensor t_sh(d_sh.span(), DType::FP32, {T});
                MoeRoutingInputs inputs{ctrl_w, {}};

                route_tokens(t_x, spec, inputs, routes, &t_sh, ws, exec);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(d_ws.verify_guards());
                CHECK(d_ids.verify_guards());
                CHECK(d_wts.verify_guards());
                CHECK(d_sh.verify_guards());

                std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * K);
                std::vector<float> got_wts(static_cast<std::size_t>(T) * K);
                std::vector<float> got_sh(static_cast<std::size_t>(T));
                CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.span().data, got_wts.size() * 4U,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_sh.data(), d_sh.span().data, got_sh.size() * 4U,
                                      cudaMemcpyDeviceToHost));

                std::vector<std::int32_t> ref_ids;
                std::vector<float> ref_wts, ref_sh;
                reference_route_tokens_f64(h_x.data(), T, spec, h_ctrl.data(), nullptr, nullptr, 1,
                                           static_cast<std::uint32_t>(T), ref_ids, ref_wts,
                                           &ref_sh);
                for (int t = 0; t < T; ++t) {
                    const int expected_top = (t == 2) ? kWinX : kWinW;
                    REQUIRE(got_ids[static_cast<std::size_t>(t) * K + 0] == expected_top);
                    REQUIRE(std::fabs(static_cast<double>(got_sh[t]) - ref_sh[t]) < 1e-4);
                }
                for (std::size_t i = 0; i < ref_ids.size(); ++i) {
                    REQUIRE(got_ids[i] == ref_ids[i]);
                    REQUIRE(std::fabs(static_cast<double>(got_wts[i]) - ref_wts[i]) < 1e-4);
                }
            }
        }
    }
}

TEST_CASE("v100 regression: qsa_prepare handles non-8-byte-aligned before tail offsets") {
    auto& dev               = v100_dev();
    const auto exec         = dev.compute_view();
    const auto stream       = cuda_stream_of(exec);
    constexpr int B         = 4;
    constexpr int T         = 1;
    constexpr int Hq        = 4;
    constexpr int Hkv       = 1;
    constexpr int kMaxPages = 2;

    AttentionKvFormat fmt{};
    fmt.k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_unquantized_dtype = DType::FP16;
    fmt.block_tokens        = 64;
    const std::size_t k_b  = align256(static_cast<std::size_t>(Hkv) * 64U * 256U);
    const std::size_t v_b  = k_b;
    const std::size_t ks_b = align256(static_cast<std::size_t>(Hkv) * 64U * 2U);
    const std::size_t vs_b = ks_b;
    const std::size_t main_pb  = k_b + v_b + ks_b + vs_b;
    const std::size_t index_pb = align256(16U * 128U * 2U);
    const int total_pages      = B * kMaxPages;

    DeviceBuffer main_arena(dev.device_id(), static_cast<std::size_t>(total_pages) * main_pb);
    DeviceBuffer main_pt(dev.device_id(), static_cast<std::size_t>(total_pages) * 4U);
    DeviceBuffer index_arena(dev.device_id(), static_cast<std::size_t>(total_pages) * index_pb);
    DeviceBuffer index_pt(dev.device_id(), static_cast<std::size_t>(total_pages) * 4U);

    std::vector<std::int32_t> h_main_pt(total_pages);
    std::vector<std::int32_t> h_index_pt(total_pages);
    for (int i = 0; i < total_pages; ++i) {
        h_main_pt[i]  = static_cast<std::int32_t>((static_cast<std::size_t>(i) * main_pb) >> 8);
        h_index_pt[i] = static_cast<std::int32_t>((static_cast<std::size_t>(i) * index_pb) >> 8);
    }
    h2d_sync(main_pt.data(), h_main_pt.data(), main_pt.size());
    h2d_sync(index_pt.data(), h_index_pt.data(), index_pt.size());

    PagedKvTrackView main_track{};
    main_track.arena_base        = main_arena.span();
    main_track.page_table        = Tensor(main_pt.span(), DType::I32, {kMaxPages, B});
    main_track.block_tokens      = 64;
    main_track.max_pages_per_seq = kMaxPages;
    main_track.residency         = context::TrackResidency::DeviceResident;
    main_track.num_planes        = 4;
    main_track.planes[0] = PagedPlaneView{0, 0, DType::FP8_E4M3FN, fmt.k_quant, 256, Hkv, 1, 1};
    main_track.planes[1] = PagedPlaneView{k_b, 0, DType::FP8_E4M3FN, fmt.v_quant, 256, Hkv, 1, 1};
    main_track.planes[2] = PagedPlaneView{k_b + v_b, 0, DType::U8, fmt.k_quant, 2, Hkv, 1, 1};
    main_track.planes[3] =
        PagedPlaneView{k_b + v_b + ks_b, 0, DType::U8, fmt.v_quant, 2, Hkv, 1, 1};

    PagedKvTrackView index_track{};
    index_track.arena_base        = index_arena.span();
    index_track.page_table        = Tensor(index_pt.span(), DType::I32, {kMaxPages, B});
    index_track.block_tokens      = 64;
    index_track.max_pages_per_seq = kMaxPages;
    index_track.residency         = context::TrackResidency::DeviceResident;
    index_track.num_planes        = 1;
    index_track.planes[0] =
        PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128, 1, 1, 1};

    const auto h_pq  = make_host_bf16(static_cast<std::size_t>(B) * T * Hq * 256U, 0x9101ULL);
    const auto h_pk  = make_host_bf16(static_cast<std::size_t>(B) * T * Hkv * 256U, 0x9102ULL);
    const auto h_pv  = make_host_bf16(static_cast<std::size_t>(B) * T * Hkv * 256U, 0x9103ULL);
    const auto h_piq = make_host_bf16(static_cast<std::size_t>(B) * T * 4U * 128U, 0x9104ULL);
    const auto h_pik = make_host_bf16(static_cast<std::size_t>(B) * T * 128U, 0x9105ULL);
    const auto h_qn  = make_host_bf16(256U, 0x9106ULL);
    const auto h_kn  = make_host_bf16(256U, 0x9107ULL);
    const auto h_iqn = make_host_bf16(128U, 0x9108ULL);
    const auto h_ikn = make_host_bf16(128U, 0x9109ULL);
    const auto h_before_raw = make_host_bf16(static_cast<std::size_t>(B) * 3U * 128U, 0x910AULL);

    std::vector<std::array<std::int32_t, 3>> h_before_rope(B);
    std::vector<std::int32_t> h_pos(B * T, 67);
    std::vector<std::int32_t> h_valid(B, 1);
    std::vector<std::int32_t> h_trow{0, 1, 2, 3};
    std::vector<std::int32_t> h_rope(B * 3 * T);
    for (int b = 0; b < B; ++b) {
        h_before_rope[b] = {64 + b, 164 + b, 264 + b};
        for (int ax = 0; ax < 3; ++ax) { h_rope[(b * 3 + ax) * T] = 67 + b + ax * 100; }
    }

    DeviceBuffer d_pq(dev.device_id(), h_pq.size() * 2U);
    DeviceBuffer d_pk(dev.device_id(), h_pk.size() * 2U);
    DeviceBuffer d_pv(dev.device_id(), h_pv.size() * 2U);
    DeviceBuffer d_piq(dev.device_id(), h_piq.size() * 2U);
    DeviceBuffer d_pik(dev.device_id(), h_pik.size() * 2U);
    DeviceBuffer d_oq(dev.device_id(), h_pq.size() * 2U);
    DeviceBuffer d_oiq(dev.device_id(), h_piq.size() * 2U);
    DeviceBuffer d_qn(dev.device_id(), 512U);
    DeviceBuffer d_kn(dev.device_id(), 512U);
    DeviceBuffer d_iqn(dev.device_id(), 256U);
    DeviceBuffer d_ikn(dev.device_id(), 256U);
    DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
    DeviceBuffer d_val(dev.device_id(), h_valid.size() * 4U);
    DeviceBuffer d_trow(dev.device_id(), h_trow.size() * 4U);
    DeviceBuffer d_rope(dev.device_id(), h_rope.size() * 4U);
    DeviceBuffer d_rec_k(dev.device_id(), static_cast<std::size_t>(B) * T * 128U * 2U);
    DeviceBuffer d_rec_r(dev.device_id(), static_cast<std::size_t>(B) * T * 3U * 4U);
    DeviceBuffer d_rec_o(dev.device_id(), static_cast<std::size_t>(B) * 4U);
    const std::vector<std::int32_t> h_rec_o(B, 0);

    h2d_sync(d_pq.data(), h_pq.data(), d_pq.size());
    h2d_sync(d_pk.data(), h_pk.data(), d_pk.size());
    h2d_sync(d_pv.data(), h_pv.data(), d_pv.size());
    h2d_sync(d_piq.data(), h_piq.data(), d_piq.size());
    h2d_sync(d_pik.data(), h_pik.data(), d_pik.size());
    h2d_sync(d_qn.data(), h_qn.data(), d_qn.size());
    h2d_sync(d_kn.data(), h_kn.data(), d_kn.size());
    h2d_sync(d_iqn.data(), h_iqn.data(), d_iqn.size());
    h2d_sync(d_ikn.data(), h_ikn.data(), d_ikn.size());
    h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
    h2d_sync(d_val.data(), h_valid.data(), d_val.size());
    h2d_sync(d_trow.data(), h_trow.data(), d_trow.size());
    h2d_sync(d_rope.data(), h_rope.data(), d_rope.size());
    h2d_sync(d_rec_o.data(), h_rec_o.data(), d_rec_o.size());

    QsaProjectionView proj{Tensor(d_pq.span(), DType::BF16, {256, Hq, T, B}),
                           Tensor(d_pk.span(), DType::BF16, {256, Hkv, T, B}),
                           Tensor(d_pv.span(), DType::BF16, {256, Hkv, T, B}),
                           Tensor(d_piq.span(), DType::BF16, {128, 4, T, B}),
                           Tensor(d_pik.span(), DType::BF16, {128, T, B})};
    QsaPrepareParameters params{};
    params.kv.key_norm       = Tensor(d_kn.span(), DType::BF16, {256});
    params.kv.index_key_norm = Tensor(d_ikn.span(), DType::BF16, {128});
    params.query_norm        = Tensor(d_qn.span(), DType::BF16, {256});
    params.index_query_norm  = Tensor(d_iqn.span(), DType::BF16, {128});
    QsaRawRecordWriteView rec{Tensor(d_rec_k.span(), DType::BF16, {128, T, B}),
                              Tensor(d_rec_r.span(), DType::I32, {3, T, B}),
                              Tensor(d_rec_o.span(), DType::I32, {B})};
    Tensor t_oq(d_oq.span(), DType::BF16, {256, Hq, T, B});
    Tensor t_oiq(d_oiq.span(), DType::BF16, {128, 4, T, B});

    auto run_tail_layout = [&](std::size_t stride, std::size_t raw_off,
                               std::size_t rope_off) -> std::vector<std::uint16_t> {
        std::vector<std::uint8_t> h_tail(static_cast<std::size_t>(B) * stride, 0U);
        std::vector<std::int64_t> h_offs(B);
        for (int b = 0; b < B; ++b) {
            const std::size_t base = static_cast<std::size_t>(b) * stride;
            h_offs[b]              = static_cast<std::int64_t>(base);
            std::memcpy(h_tail.data() + base + raw_off,
                        h_before_raw.data() + static_cast<std::size_t>(b) * 3U * 128U, 768U);
            std::memcpy(h_tail.data() + base + rope_off, h_before_rope[b].data(), 12U);
        }
        DeviceBuffer d_tail(dev.device_id(), h_tail.size());
        DeviceBuffer d_offs(dev.device_id(), static_cast<std::size_t>(B) * 8U);
        h2d_sync(d_tail.data(), h_tail.data(), d_tail.size());
        h2d_sync(d_offs.data(), h_offs.data(), d_offs.size());

        QsaTailStateView before{};
        before.state.arena_base  = d_tail.span();
        before.state.src_offsets = Tensor(d_offs.span(), DType::I64, {B});
        before.state.dst_offsets = Tensor(d_offs.span(), DType::I64, {B});
        before.state.image_bytes = stride;
        before.state.num_seqs    = B;
        before.raw_keys_field    = StateFieldSlice{raw_off, 768U, 768U, DType::BF16, 1U};
        before.first_rope_field  = StateFieldSlice{rope_off, 12U, 12U, DType::I32, 1U};
        before.layer_idx         = 0U;

        test_poison::poison_bf16_qnan(index_arena, stream);
        qsa_prepare(proj, params, Tensor(d_pos.span(), DType::I32, {T, B}),
                    Tensor(d_val.span(), DType::I32, {B}), Tensor(d_trow.span(), DType::I32, {B}),
                    Tensor(d_rope.span(), DType::I32, {T, 3, B}), before, main_track, index_track,
                    0U, rec, t_oq, t_oiq, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint8_t> h_idx(index_arena.size());
        CUDA_CHECK(cudaMemcpy(h_idx.data(), index_arena.data(), h_idx.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> out(static_cast<std::size_t>(B) * 128U);
        for (int b = 0; b < B; ++b) {
            const std::size_t page_off = static_cast<std::size_t>(b * kMaxPages + 1) * index_pb;
            std::memcpy(out.data() + static_cast<std::size_t>(b) * 128U,
                        h_idx.data() + page_off, 128U * 2U);
        }
        return out;
    };

    const auto ref_aligned   = run_tail_layout(1024U, 0U, 768U);
    const auto got_stride780 = run_tail_layout(780U, 0U, 768U);
    const auto got_off2      = run_tail_layout(784U, 2U, 772U);

    REQUIRE(got_stride780 == ref_aligned);
    REQUIRE(got_off2 == ref_aligned);
    bool any_nonzero = false;
    for (const std::uint16_t bits : ref_aligned) {
        const float v = bf16_bits_to_float(bits);
        REQUIRE(std::isfinite(v));
        if (v != 0.0F) { any_nonzero = true; }
    }
    REQUIRE(any_nonzero);

    const std::size_t rec_k_bytes = static_cast<std::size_t>(B) * T * 128U * 2U;
    std::vector<std::uint8_t> h_tail_aligned(static_cast<std::size_t>(B) * 1024U, 0U);
    std::vector<std::int64_t> h_offs_aligned(B);
    for (int b = 0; b < B; ++b) {
        const std::size_t base = static_cast<std::size_t>(b) * 1024U;
        h_offs_aligned[b]      = static_cast<std::int64_t>(base);
        std::memcpy(h_tail_aligned.data() + base,
                    h_before_raw.data() + static_cast<std::size_t>(b) * 3U * 128U, 768U);
        std::memcpy(h_tail_aligned.data() + base + 768U, h_before_rope[b].data(), 12U);
    }
    DeviceBuffer d_tail_al(dev.device_id(), h_tail_aligned.size());
    DeviceBuffer d_offs_al(dev.device_id(), static_cast<std::size_t>(B) * 8U);
    h2d_sync(d_tail_al.data(), h_tail_aligned.data(), d_tail_al.size());
    h2d_sync(d_offs_al.data(), h_offs_aligned.data(), d_offs_al.size());

    QsaTailStateView before_al{};
    before_al.state.arena_base  = d_tail_al.span();
    before_al.state.src_offsets = Tensor(d_offs_al.span(), DType::I64, {B});
    before_al.state.dst_offsets = Tensor(d_offs_al.span(), DType::I64, {B});
    before_al.state.image_bytes = 1024U;
    before_al.state.num_seqs    = B;
    before_al.raw_keys_field    = StateFieldSlice{0U, 768U, 768U, DType::BF16, 1U};
    before_al.first_rope_field  = StateFieldSlice{768U, 12U, 12U, DType::I32, 1U};
    before_al.layer_idx         = 0U;

    auto run_rec_dst_offset = [&](std::size_t dst_byte_off) -> std::vector<std::uint16_t> {
        constexpr std::size_t kPadBytes = 16U;
        constexpr std::uint8_t kPadFill = 0xA5U;
        CanaryDeviceBuffer d_rk_buf(dev.device_id(), rec_k_bytes + kPadBytes);
        CanaryDeviceBuffer d_rr_buf(dev.device_id(), static_cast<std::size_t>(B) * T * 3U * 4U);
        CUDA_CHECK(cudaMemsetAsync(d_rk_buf.span().data, kPadFill, d_rk_buf.span().bytes, stream));
        test_poison::poison_bf16_qnan(index_arena, stream);

        MemorySpan rk_slice = d_rk_buf.span().subspan(dst_byte_off, rec_k_bytes);
        QsaRawRecordWriteView rec_unaligned{Tensor(rk_slice, DType::BF16, {128, T, B}),
                                            Tensor(d_rr_buf.span(), DType::I32, {3, T, B}),
                                            Tensor(d_rec_o.span(), DType::I32, {B})};
        qsa_prepare(proj, params, Tensor(d_pos.span(), DType::I32, {T, B}),
                    Tensor(d_val.span(), DType::I32, {B}), Tensor(d_trow.span(), DType::I32, {B}),
                    Tensor(d_rope.span(), DType::I32, {T, 3, B}), before_al, main_track,
                    index_track, 0U, rec_unaligned, t_oq, t_oiq, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_rk_buf.verify_guards());
        CHECK(d_rr_buf.verify_guards());

        std::vector<std::uint8_t> h_raw(rec_k_bytes + kPadBytes);
        CUDA_CHECK(
            cudaMemcpy(h_raw.data(), d_rk_buf.span().data, h_raw.size(), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < dst_byte_off; ++i) { REQUIRE(h_raw[i] == kPadFill); }
        for (std::size_t i = dst_byte_off + rec_k_bytes; i < h_raw.size(); ++i) {
            REQUIRE(h_raw[i] == kPadFill);
        }
        std::vector<std::uint16_t> out(rec_k_bytes / 2U);
        std::memcpy(out.data(), h_raw.data() + dst_byte_off, rec_k_bytes);
        return out;
    };

    const auto ref_rec_k = run_rec_dst_offset(0U);
    REQUIRE(ref_rec_k == h_pik);
    for (const std::size_t off : {std::size_t{2U}, std::size_t{6U}, std::size_t{8U}}) {
        CAPTURE(off);
        const auto got_rec_k = run_rec_dst_offset(off);
        REQUIRE(got_rec_k == ref_rec_k);
    }
}

TEST_CASE("v100 regression: NVFP4 grouped k256 hybrid (T=5..8, 17, 32) H=2048 I=512 K=8") {
    using namespace ninfer::test::moe_util;
    using namespace ninfer::test_poison;
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    const auto stream        = cuda_stream_of(exec);
    constexpr int H          = 2048;
    constexpr int I          = 512;
    constexpr int E          = 64;
    constexpr int K          = 8;
    constexpr auto layout    = QuantLayout::BatchedBlockScaleK16M128x4;
    constexpr auto sh_layout = QuantLayout::BlockScaleK16M128x4;

    for (const QType qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        CAPTURE(static_cast<int>(qt));
        constexpr int phys_e = E - 3;
        auto gu = DeviceSyntheticBank::create(dev, qt, layout, phys_e, 2 * I, H,
                                              0xE101ULL + static_cast<int>(qt), 0.22F);
        auto dn = DeviceSyntheticBank::create(dev, qt, layout, phys_e, H, I,
                                              0xE201ULL + static_cast<int>(qt), 0.22F);
        auto sh_gu = DeviceSyntheticBank::create(dev, qt, sh_layout, 1, 2 * I, H,
                                                 0xE301ULL + static_cast<int>(qt), 0.20F);
        auto sh_dn = DeviceSyntheticBank::create(dev, qt, sh_layout, 1, H, I,
                                                 0xE401ULL + static_cast<int>(qt), 0.20F);

        std::vector<std::uint32_t> h_perm(E);
        for (int e = 0; e < E; ++e) {
            h_perm[e] = (e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX;
        }
        DeviceBuffer d_perm(dev.device_id(), h_perm.size() * sizeof(std::uint32_t));
        h2d_sync(d_perm.data(), h_perm.data(), d_perm.size());
        gu.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());
        dn.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());

        RoutedMoeSpec base_spec{};
        base_spec.experts            = E;
        base_spec.top_k              = K;
        base_spec.ffn.hidden         = H;
        base_spec.ffn.intermediate   = I;
        base_spec.ffn.gate_up_qtype  = qt;
        base_spec.ffn.down_qtype     = qt;
        base_spec.ffn.gate_up_layout = layout;
        base_spec.ffn.down_layout    = layout;
        base_spec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
        base_spec.ffn.down_policy    = ActivationPolicy::AllowA4;
        base_spec.ffn.activation     = {MoeActivationKind::SwiGlu};

        MoeExpertsView experts{};
        experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, static_cast<std::uint32_t>(E),
                        MemoryKind::Device, dev.device_id()};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, h_perm.data(),
                                   static_cast<std::uint32_t>(E)};

        struct CaseCfg {
            int T;
            ExpertSubsetKind subset;
            SharedExpertKind shared;
            MoeEpilogue epilogue;
            bool out_of_place_res;
            DType out_dtype;
            MoeActivationSpec act;
        };
        const std::array<CaseCfg, 6> cases{{
            {5, ExpertSubsetKind::All, SharedExpertKind::Scaled, MoeEpilogue::AddResidual, true,
             DType::BF16, {MoeActivationKind::SwiGlu}},
            {6, ExpertSubsetKind::MaskOnes, SharedExpertKind::Unscaled, MoeEpilogue::AddResidual,
             false, DType::BF16, {MoeActivationKind::SwiGlu}},
            {7, ExpertSubsetKind::MaskZeros, SharedExpertKind::Scaled, MoeEpilogue::AddResidual,
             true, DType::FP32, {MoeActivationKind::SwiGlu}},
            {8, ExpertSubsetKind::ReplicaGated, SharedExpertKind::None, MoeEpilogue::Write, false,
             DType::BF16, {MoeActivationKind::SwiGlu}},
            {8, ExpertSubsetKind::All, SharedExpertKind::Scaled, MoeEpilogue::Write, false,
             DType::FP32, {MoeActivationKind::ClampedSwiGlu, 3.0F, 0.0F, 0.0F}},
            {32, ExpertSubsetKind::All, SharedExpertKind::Unscaled, MoeEpilogue::AddResidual, true,
             DType::BF16, {MoeActivationKind::SwiGlu}},
        }};

        for (const auto& cfg : cases) {
            const int T = cfg.T;
            CAPTURE(T);
            CAPTURE(static_cast<int>(cfg.subset));
            CAPTURE(static_cast<int>(cfg.shared));
            CAPTURE(static_cast<int>(cfg.out_dtype));

            RoutedMoeSpec spec  = base_spec;
            spec.ffn.activation = cfg.act;

            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (auto& v : h_x) {
                v = float_to_bf16_bits_rn(uniform_f32(seq++, 0xE500ULL + T * 19, -0.75F, 0.75F));
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                std::set<int> used;
                auto push = [&](int j, int e) {
                    while (used.count(e)) { e = (e + 1) % E; }
                    used.insert(e);
                    h_ids[t * K + j] = e;
                };
                push(0, 0);
                push(1, 1 + (t % 2));
                push(2, 3 + (t % 3));
                push(3, (t < 2) ? (E - 1) : (6 + (t % 4)));
                push(4, (t == 0) ? (E - 2) : (10 + (t % 5)));
                push(5, 16 + (t % 24));
                push(6, 40 + ((t * 3 + 1) % 20));
                push(7, (t == 1) ? (E - 3) : (20 + (t % 40)));
                float wsum = 0.0F;
                for (int j = 0; j < K; ++j) {
                    h_wts[t * K + j] = 0.09F + 0.07F * static_cast<float>((t * 3 + j) % 7);
                    wsum += h_wts[t * K + j];
                }
                for (int j = 0; j < K; ++j) { h_wts[t * K + j] /= wsum; }
            }
            std::vector<float> h_sh_coeff(T);
            for (int t = 0; t < T; ++t) {
                h_sh_coeff[t] = -0.625F + 0.25F * static_cast<float>(t % 7);
            }
            std::vector<std::uint32_t> h_mask(E, 0U);
            if (cfg.subset == ExpertSubsetKind::ReplicaGated) {
                for (int e = 0; e < E; ++e) {
                    h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0);
                }
            } else {
                for (int e = 0; e < E; ++e) { h_mask[e] = (e % 3 != 1) ? 1U : 0U; }
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            DeviceBuffer d_mask(dev.device_id(), h_mask.size() * 4U);
            DeviceBuffer d_shc(dev.device_id(), h_sh_coeff.size() * 4U);
            DeviceBuffer d_hits(dev.device_id(), 2U * E * 4U);
            DeviceBuffer d_bank(dev.device_id(), 4U);
            DeviceBuffer d_vtok(dev.device_id(), 2U * 4U);
            const std::uint32_t coact_cap = static_cast<std::uint32_t>(T + 2);
            DeviceBuffer d_coact(dev.device_id(), static_cast<std::size_t>(coact_cap) * K * 4U);
            const std::size_t out_bytes =
                static_cast<std::size_t>(T) * H * dtype_size(cfg.out_dtype);
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            DeviceBuffer d_res(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());
            h2d_sync(d_mask.data(), h_mask.data(), d_mask.size());
            h2d_sync(d_shc.data(), h_sh_coeff.data(), d_shc.size());
            const std::uint32_t sel_bank = 1U;
            h2d_sync(d_bank.data(), &sel_bank, 4U);
            CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
            CUDA_CHECK(cudaMemset(d_vtok.data(), 0, d_vtok.size()));
            CUDA_CHECK(cudaMemset(d_coact.data(), 0x55, d_coact.size()));

            std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
            if (cfg.epilogue == MoeEpilogue::AddResidual) {
                if (cfg.out_dtype == DType::BF16) {
                    std::vector<std::uint16_t> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i] = float_to_bf16_bits_rn(
                            uniform_f32(seq++, 0xE600ULL + T, -0.5F, 0.5F));
                        h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
                    }
                    h2d_sync(cfg.out_of_place_res ? d_res.data() : d_out.span().data, h_res.data(),
                             d_res.size());
                } else {
                    std::vector<float> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i]     = uniform_f32(seq++, 0xE600ULL + T, -0.5F, 0.5F);
                        h_res_f64[i] = static_cast<double>(h_res[i]);
                    }
                    h2d_sync(cfg.out_of_place_res ? d_res.data() : d_out.span().data, h_res.data(),
                             d_res.size());
                }
            }

            SharedExpertSpec sh_spec{};
            SharedExpertTerm sh_term{};
            if (cfg.shared != SharedExpertKind::None) {
                sh_spec.kind               = cfg.shared;
                sh_spec.ffn                = spec.ffn;
                sh_spec.ffn.gate_up_layout = sh_layout;
                sh_spec.ffn.down_layout    = sh_layout;
                sh_term.kind               = cfg.shared;
                sh_term.weights            = {sh_gu.dev_single_weight, sh_dn.dev_single_weight};
                if (cfg.shared == SharedExpertKind::Scaled) {
                    sh_term.coefficients = make_dev_tensor(d_shc, DType::FP32, {T});
                }
                sh_term.gate_up_policy = sh_spec.ffn.gate_up_policy;
                sh_term.down_policy    = sh_spec.ffn.down_policy;
            }

            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, sh_spec, cfg.subset, cfg.out_dtype, cfg.epilogue, 1, T);
            CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            poison_u8_ff(d_ws.span(), stream);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), cfg.out_dtype, {H, T});
            Tensor t_res = make_dev_tensor(d_res, cfg.out_dtype, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};
            ExpertSubset subset{cfg.subset,
                                cfg.subset != ExpertSubsetKind::All
                                    ? make_dev_tensor(d_mask, DType::U32, {E})
                                    : Tensor{}};
            MoeExecOptions opts{};
            opts.global_token_offset = 13U;
            if (cfg.epilogue == MoeEpilogue::AddResidual && cfg.out_of_place_res) {
                opts.aux_residual = &t_res;
            }
            opts.hit_counter = {
                reinterpret_cast<std::uint32_t*>(d_hits.data()),
                reinterpret_cast<const std::uint32_t*>(d_bank.data()),
                static_cast<std::uint32_t>(E),
                reinterpret_cast<std::uint32_t*>(d_vtok.data()),
                reinterpret_cast<std::int32_t*>(d_coact.data()),
                coact_cap,
            };

            routed_moe(t_x, spec, experts, routes, subset, sh_term, cfg.epilogue, t_out, ws, exec,
                       opts);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            HostSharedExpertRef hsh{cfg.shared,
                                    cfg.shared != SharedExpertKind::None ? &sh_gu.host.parent : nullptr,
                                    cfg.shared != SharedExpertKind::None ? &sh_dn.host.parent : nullptr,
                                    cfg.shared == SharedExpertKind::Scaled ? h_sh_coeff.data() : nullptr,
                                    spec.ffn.activation};
            std::vector<double> ref_out;
            std::vector<std::uint32_t> ref_hits;
            reference_routed_moe_f64(
                h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), cfg.subset, h_mask.data(),
                hsh, cfg.epilogue, cfg.epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                nullptr, 1, static_cast<std::uint32_t>(T), opts.global_token_offset, ref_out,
                &ref_hits);

            if (cfg.out_dtype == DType::BF16) {
                std::vector<std::uint16_t> got(ref_out.size());
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                const auto m = compare_f64_vs_bf16(ref_out, got);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9995);
                CHECK(m.rel_l2 < 0.015);
            } else {
                std::vector<float> got(ref_out.size());
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                const auto m = compare_f64_vs_fp32(ref_out, got);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9999);
                CHECK(m.rel_l2 < 0.01);
            }

            std::vector<std::uint32_t> got_hits(2 * E);
            CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e) {
                CHECK(got_hits[e] == 0U);
                CHECK(got_hits[E + e] == ref_hits[e]);
            }
            std::uint32_t got_vtok[2]{};
            CUDA_CHECK(cudaMemcpy(got_vtok, d_vtok.data(), sizeof(got_vtok), cudaMemcpyDeviceToHost));
            CHECK(got_vtok[0] == 0U);
            CHECK(got_vtok[1] == static_cast<std::uint32_t>(T));
            std::vector<std::int32_t> got_coact(static_cast<std::size_t>(coact_cap) * K);
            CUDA_CHECK(cudaMemcpy(got_coact.data(), d_coact.data(), d_coact.size(), cudaMemcpyDeviceToHost));
            for (int t = 0; t < static_cast<int>(coact_cap); ++t) {
                for (int j = 0; j < K; ++j) {
                    const std::int32_t exp = (t < T) ? h_ids[t * K + j] : -1;
                    CHECK(got_coact[t * K + j] == exp);
                }
            }
        }

        {
            constexpr int T   = 8;
            const float qnan  = std::bit_cast<float>(kF32QuietNaN);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, kBf16QuietNaN);
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K, 0x7fffffff);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K, qnan);
            std::vector<float> h_shc(T, qnan);
            const std::vector<std::int32_t> h_vcols{0, 1, 1, 0, 1, 0, 1, 1};
            for (int t : {1, 2, 4, 6, 7}) {
                h_shc[t] = (t % 2 == 0) ? 0.5F : -1.125F;
                for (int h = 0; h < H; ++h) {
                    h_x[static_cast<std::size_t>(t) * H + h] =
                        float_to_bf16_bits_rn(uniform_f32(seq++, 0xE700ULL + t, -0.75F, 0.75F));
                }
                for (int j = 0; j < K; ++j) {
                    if (j == 6) {
                        h_ids[t * K + j] = -1;
                        h_wts[t * K + j] = qnan;
                    } else if (j == 7) {
                        h_ids[t * K + j] = E;
                        h_wts[t * K + j] = qnan;
                    } else if (j < 2) {
                        h_ids[t * K + j] = j;
                        h_wts[t * K + j] = 0.14F + 0.02F * static_cast<float>(j);
                    } else {
                        h_ids[t * K + j] = (4 + t * 5 + j) % phys_e;
                        h_wts[t * K + j] = 0.11F + 0.02F * static_cast<float>(j);
                    }
                }
            }

            std::vector<std::int32_t> h_ids_ref = h_ids;
            std::replace(h_ids_ref.begin(), h_ids_ref.end(), E, -1);

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            DeviceBuffer d_shc(dev.device_id(), h_shc.size() * 4U);
            DeviceBuffer d_vcols(dev.device_id(), h_vcols.size() * 4U);
            DeviceBuffer d_limit(dev.device_id(), 4U);
            DeviceBuffer d_hits(dev.device_id(), 2U * E * 4U);
            DeviceBuffer d_bank(dev.device_id(), 4U);
            DeviceBuffer d_vtok(dev.device_id(), 2U * 4U);
            DeviceBuffer d_coact(dev.device_id(), static_cast<std::size_t>(T) * K * 4U);
            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 2U;
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            DeviceBuffer d_aux(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());
            h2d_sync(d_shc.data(), h_shc.data(), d_shc.size());
            h2d_sync(d_vcols.data(), h_vcols.data(), d_vcols.size());
            const std::uint32_t sel_bank = 1U;
            h2d_sync(d_bank.data(), &sel_bank, 4U);

            SharedExpertSpec sh_spec{SharedExpertKind::Scaled, base_spec.ffn};
            sh_spec.ffn.gate_up_layout = sh_layout;
            sh_spec.ffn.down_layout    = sh_layout;
            SharedExpertTerm sh_term{SharedExpertKind::Scaled,
                                     {sh_gu.dev_single_weight, sh_dn.dev_single_weight},
                                     make_dev_tensor(d_shc, DType::FP32, {T}),
                                     sh_spec.ffn.gate_up_policy,
                                     sh_spec.ffn.down_policy};
            const HostSharedExpertRef hsh{SharedExpertKind::Scaled, &sh_gu.host.parent,
                                          &sh_dn.host.parent, h_shc.data(),
                                          base_spec.ffn.activation};

            constexpr std::uint32_t kOffset = 7U;
            const std::size_t ws_bytes      = routed_moe_workspace_capacity_bytes(
                base_spec, sh_spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::AddResidual, 1,
                T);
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::BF16, {H, T});
            Tensor t_aux = make_dev_tensor(d_aux, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            MoeExecOptions opts{};
            opts.validity = {make_dev_tensor(d_vcols, DType::I32, {T}), 1,
                             make_dev_tensor(d_limit, DType::I32, {1}), kOffset};
            opts.aux_residual = &t_aux;
            opts.hit_counter  = {
                reinterpret_cast<std::uint32_t*>(d_hits.data()),
                reinterpret_cast<const std::uint32_t*>(d_bank.data()),
                static_cast<std::uint32_t>(E),
                reinterpret_cast<std::uint32_t*>(d_vtok.data()),
                reinterpret_cast<std::int32_t*>(d_coact.data()),
                static_cast<std::uint32_t>(T),
            };

            cudaGraph_t graph{};
            cudaGraphExec_t gexec{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            routed_moe(t_x, base_spec, experts, routes, {}, sh_term, MoeEpilogue::AddResidual, t_out,
                       ws, exec, opts);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            std::vector<std::uint16_t> h_aux(static_cast<std::size_t>(T) * H, 0x3F3FU);
            h_aux[0 * H + 0] = 0xFFFFU;
            h_aux[3 * H + 9] = 0x7FCDU;
            std::vector<double> h_aux_f64(h_aux.size());
            for (std::size_t i = 0; i < h_aux.size(); ++i) {
                h_aux_f64[i] = static_cast<double>(bf16_bits_to_float(h_aux[i]));
            }
            h2d_sync(d_aux.data(), h_aux.data(), d_aux.size());

            for (const int live : {8, 6, 5, 3, 0}) {
                CAPTURE(live);
                const std::int32_t lim_val = static_cast<std::int32_t>(kOffset) + live;
                CUDA_CHECK(cudaMemcpyAsync(d_limit.data(), &lim_val, 4U, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(d_hits.data(), 0, d_hits.size(), stream));
                CUDA_CHECK(cudaMemsetAsync(d_vtok.data(), 0, d_vtok.size(), stream));
                CUDA_CHECK(cudaMemsetAsync(d_coact.data(), 0x55, d_coact.size(), stream));
                poison_u8_ff(d_ws.span(), stream);
                poison_bf16_qnan(d_out.span(), stream);
                CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<double> ref_out;
                std::vector<std::uint32_t> ref_hits;
                reference_routed_moe_f64(h_x.data(), T, base_spec, hbank, h_ids_ref.data(),
                                         h_wts.data(), ExpertSubsetKind::All, nullptr, hsh,
                                         MoeEpilogue::AddResidual, h_aux_f64.data(), h_vcols.data(),
                                         1, static_cast<std::uint32_t>(live), 0U, ref_out,
                                         &ref_hits);

                std::vector<std::uint16_t> got(static_cast<std::size_t>(T) * H);
                CUDA_CHECK(
                    cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
                int inactive_mismatch = 0;
                std::vector<double> active_ref;
                std::vector<std::uint16_t> active_got;
                std::uint32_t expected_valid_toks = 0U;
                std::vector<int> valid_tok_list;
                for (int t = 0; t < T; ++t) {
                    const bool is_live = (t < live) && (h_vcols[t] > 0);
                    if (is_live) {
                        ++expected_valid_toks;
                        valid_tok_list.push_back(t);
                        for (int h = 0; h < H; ++h) {
                            active_ref.push_back(ref_out[static_cast<std::size_t>(t) * H + h]);
                            active_got.push_back(got[static_cast<std::size_t>(t) * H + h]);
                        }
                    } else {
                        for (int h = 0; h < H; ++h) {
                            if (got[static_cast<std::size_t>(t) * H + h] !=
                                h_aux[static_cast<std::size_t>(t) * H + h]) {
                                ++inactive_mismatch;
                            }
                        }
                    }
                }
                CHECK(inactive_mismatch == 0);
                if (!active_ref.empty()) {
                    const auto m = compare_f64_vs_bf16(active_ref, active_got);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine > 0.9995);
                    CHECK(m.rel_l2 < 0.015);
                }

                std::vector<std::uint32_t> got_hits(2 * E);
                CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
                for (int e = 0; e < E; ++e) {
                    CHECK(got_hits[e] == 0U);
                    CHECK(got_hits[E + e] == ref_hits[e]);
                }
                std::uint32_t got_vtok[2]{};
                CUDA_CHECK(cudaMemcpy(got_vtok, d_vtok.data(), sizeof(got_vtok), cudaMemcpyDeviceToHost));
                CHECK(got_vtok[0] == 0U);
                CHECK(got_vtok[1] == expected_valid_toks);

                std::vector<std::int32_t> got_coact(static_cast<std::size_t>(T) * K);
                CUDA_CHECK(cudaMemcpy(got_coact.data(), d_coact.data(), d_coact.size(), cudaMemcpyDeviceToHost));
                for (int s = 0; s < T; ++s) {
                    for (int j = 0; j < K; ++j) {
                        const std::int32_t exp =
                            (s < static_cast<int>(valid_tok_list.size()))
                                ? h_ids[valid_tok_list[s] * K + j]
                                : -1;
                        CHECK(got_coact[s * K + j] == exp);
                    }
                }
            }

            CUDA_CHECK(cudaGraphExecDestroy(gexec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        for (const int T : {8, 17}) {
            CAPTURE(T);
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (int t = 0; t < T; ++t) {
                float scale = 0.75F;
                if (t == 0) { scale = 1.0e-18F; }
                else if (t == 1) { scale = 250.0F; }
                else if (t == 2) { scale = 0.5F; }
                for (int h = 0; h < H; ++h) {
                    h_x[static_cast<std::size_t>(t) * H + h] =
                        float_to_bf16_bits_rn(uniform_f32(seq++, 0xE800ULL + t * 31, -scale, scale));
                }
            }
            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < K; ++j) {
                    h_ids[t * K + j] = (j < 2) ? j : (2 + ((t * 6 + j - 2) % (phys_e - 5)));
                    h_wts[t * K + j] = 0.125F;
                }
                if (t == 0) {
                    h_ids[t * K + 2] = phys_e - 1;
                    for (int j = 0; j < K; ++j) { h_wts[t * K + j] = 1.0e32F; }
                } else if (t == 1) {
                    h_ids[t * K + 2] = phys_e - 2;
                    for (int j = 0; j < K; ++j) { h_wts[t * K + j] = 1.0e-5F; }
                } else if (t == 2) {
                    h_ids[t * K + 2] = phys_e - 3;
                    for (int j = 0; j < K; ++j) { h_wts[t * K + j] = 5.0e-38F; }
                } else if (t == 3) {
                    h_ids[t * K + 2] = phys_e - 4;
                    h_wts[t * K + 0] = 1.0e35F;
                    h_wts[t * K + 2] = 1.0e35F;
                }
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 4U;
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

            SharedExpertSpec sh_spec{};
            SharedExpertTerm sh_term{};
            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                base_spec, sh_spec, ExpertSubsetKind::All, DType::FP32, MoeEpilogue::Write, 1, T);
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            poison_u8_ff(d_ws.span(), stream);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::FP32, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            routed_moe(t_x, base_spec, experts, routes, {}, sh_term, MoeEpilogue::Write, t_out, ws,
                       exec, {});
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            HostSharedExpertRef hsh{};
            std::vector<double> ref_out;
            reference_routed_moe_f64(h_x.data(), T, base_spec, hbank, h_ids.data(), h_wts.data(),
                                     ExpertSubsetKind::All, nullptr, hsh, MoeEpilogue::Write,
                                     nullptr, nullptr, 1, static_cast<std::uint32_t>(T), 0U,
                                     ref_out, nullptr);

            std::vector<float> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                CAPTURE(t);
                std::vector<double> rt(ref_out.begin() + static_cast<std::ptrdiff_t>(t) * H,
                                       ref_out.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                std::vector<float> gt(got.begin() + static_cast<std::ptrdiff_t>(t) * H,
                                      got.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                const auto m = compare_f64_vs_fp32(rt, gt);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > 0.9995);
                CHECK(m.rel_l2 < 0.015);
            }
        }
    }
}

TEST_CASE("v100 regression: NVFP4 singleton and small-T gate/down cancellation") {
    using namespace ninfer::test::moe_util;
    using namespace ninfer::test_poison;
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H   = 2048;
    constexpr int I   = 512;
    constexpr int E   = 16;
    constexpr int K   = 8;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;

    auto upload_exact_bank = [&](DeviceSyntheticBank& bank) {
        const auto& g = bank.host.parent.geometry;
        std::memcpy(bank.host.storage.data() + g.matrix_scale_offset, bank.host.matrix_scales.data(),
                    bank.host.matrix_scales.size() * sizeof(float));
        auto preparer = ops::make_weight_preparer();
        const artifact::WeightPrepRequest req{g, WeightUsage::ExpertBank, 0U};
        artifact::WeightPrepPlan prep{};
        if (preparer) { prep = preparer->plan_device_weight(req); }
        CUDA_CHECK(cudaMemcpyAsync(bank.dev_buf.data(), bank.host.storage.data(),
                                   bank.host.storage.size(), cudaMemcpyHostToDevice, stream));
        bank.dev_parent             = bank.host.parent;
        bank.dev_parent.memory_kind = MemoryKind::Device;
        bank.dev_parent.device_id   = dev.device_id();
        bank.dev_parent.data        = bank.dev_buf.data();
        if (preparer) {
            DeviceBuffer scratch;
            if (prep.scratch_bytes > 0U) {
                scratch = DeviceBuffer(dev.device_id(), static_cast<std::size_t>(prep.scratch_bytes));
            }
            preparer->prepare_device_weight(
                bank.dev_parent, req, bank.dev_buf.span(),
                prep.scratch_bytes > 0U ? scratch.span() : MemorySpan{}, exec);
            bank.dev_parent.prepared = prep.meta;
        }
        CUDA_CHECK(cudaMemcpyAsync(bank.dev_matrix_scales.data(), bank.host.matrix_scales.data(),
                                   bank.host.matrix_scales.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bank.dev_bank_view   = bind_weight_bank(bank.dev_parent, bank.host.bank_layout);
        bank.dev_matrix_view = device_weight_bank(bank.dev_bank_view);
        bank.dev_matrix_view.matrix_scales =
            reinterpret_cast<const float*>(bank.dev_matrix_scales.data());
    };

    auto set_unit_scales_and_zero = [&](DeviceSyntheticBank& bank, int rows, int cols) {
        const auto& g               = bank.host.parent.geometry;
        const std::uint64_t s_mat_b = static_cast<std::uint64_t>(rows) * g.scale_row_bytes;
        std::fill(bank.host.storage.begin(), bank.host.storage.end(), std::byte{0});
        std::fill(bank.host.matrix_scales.begin(), bank.host.matrix_scales.end(), 1.0F);
        const std::uint8_t one_fp8 = float_to_fp8_e4m3fn_host(1.0F);
        for (int m = 0; m < E; ++m) {
            auto* s_dst = reinterpret_cast<std::uint8_t*>(
                bank.host.storage.data() + g.scale_offset + static_cast<std::uint64_t>(m) * s_mat_b);
            for (int r = 0; r < rows; ++r) {
                for (int grp = 0; grp < cols / 16; ++grp) {
                    s_dst[nvfp4_scale_byte_offset(r, grp, cols)] = one_fp8;
                }
            }
        }
    };

    auto set_fp4_one = [&](DeviceSyntheticBank& bank, int m, int row, int col, int rows, int cols) {
        const auto& g               = bank.host.parent.geometry;
        const std::uint64_t c_mat_b = static_cast<std::uint64_t>(rows) * g.code_bytes_per_row;
        auto* c_dst = reinterpret_cast<std::uint8_t*>(bank.host.storage.data() +
                                                      static_cast<std::uint64_t>(m) * c_mat_b);
        const std::size_t idx = static_cast<std::size_t>(row) * (cols / 2) + (col / 2);
        const std::uint8_t n  = float_to_fp4_e2m1_host(1.0F);
        if ((col & 1) == 0) {
            c_dst[idx] = static_cast<std::uint8_t>((c_dst[idx] & 0xF0U) | n);
        } else {
            c_dst[idx] = static_cast<std::uint8_t>((c_dst[idx] & 0x0FU) | (n << 4U));
        }
    };

    auto gu = DeviceSyntheticBank::create(dev, QType::NVFP4_MUL, layout, E, 2 * I, H, 0xF101ULL, 0.0F);
    auto dn = DeviceSyntheticBank::create(dev, QType::NVFP4_MUL, layout, E, H, I, 0xF201ULL, 0.0F);

    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = QType::NVFP4_MUL;
    spec.ffn.down_qtype     = QType::NVFP4_MUL;
    spec.ffn.gate_up_layout = layout;
    spec.ffn.down_layout    = layout;
    spec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
    spec.ffn.down_policy    = ActivationPolicy::AllowA4;
    spec.ffn.activation     = {MoeActivationKind::SwiGlu};

    auto run_case = [&](int T, bool gate_cancel, bool nine_split, bool inplace_res) {
        CAPTURE(T);
        CAPTURE(gate_cancel);
        CAPTURE(nine_split);
        CAPTURE(inplace_res);

        set_unit_scales_and_zero(gu, 2 * I, H);
        set_unit_scales_and_zero(dn, H, I);
        if (gate_cancel) {
            set_fp4_one(gu, 0, 0, 0, 2 * I, H);
            set_fp4_one(gu, 0, 0, 1, 2 * I, H);
            set_fp4_one(gu, 0, 0, 2, 2 * I, H);
            set_fp4_one(gu, 0, I + 0, 0, 2 * I, H);
            set_fp4_one(dn, 0, 0, 0, H, I);
        } else {
            set_fp4_one(gu, 0, 0, 0, 2 * I, H);
            set_fp4_one(gu, 0, 1, 0, 2 * I, H);
            set_fp4_one(gu, 0, 2, 0, 2 * I, H);
            set_fp4_one(gu, 0, I + 0, 1, 2 * I, H);
            set_fp4_one(gu, 0, I + 1, 2, 2 * I, H);
            set_fp4_one(gu, 0, I + 2, 3, 2 * I, H);
            set_fp4_one(dn, 0, 0, 0, H, I);
            set_fp4_one(dn, 0, 0, 1, H, I);
            set_fp4_one(dn, 0, 0, 2, H, I);
        }
        upload_exact_bank(gu);
        upload_exact_bank(dn);

        MoeExpertsView experts{};
        experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, static_cast<std::uint32_t>(E),
                        MemoryKind::Device, dev.device_id()};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr,
                                   static_cast<std::uint32_t>(E)};

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, 0U);
        for (int t = 0; t < T; ++t) {
            if (gate_cancel) {
                h_x[static_cast<std::size_t>(t) * H + 0] = float_to_bf16_bits_rn(64.0F);
                h_x[static_cast<std::size_t>(t) * H + 1] = float_to_bf16_bits_rn(1.0F / 64.0F);
                h_x[static_cast<std::size_t>(t) * H + 2] = float_to_bf16_bits_rn(-64.0F);
            } else {
                h_x[static_cast<std::size_t>(t) * H + 0] = float_to_bf16_bits_rn(32.0F);
                h_x[static_cast<std::size_t>(t) * H + 1] = float_to_bf16_bits_rn(2.0F);
                h_x[static_cast<std::size_t>(t) * H + 2] = float_to_bf16_bits_rn(1.0F / 2048.0F);
                h_x[static_cast<std::size_t>(t) * H + 3] = float_to_bf16_bits_rn(-2.0F);
            }
        }
        std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
        std::vector<float> h_wts(static_cast<std::size_t>(T) * K, 0.0F);
        for (int t = 0; t < T; ++t) {
            if (nine_split) {
                h_ids[t * K + 0] = 0;
                h_wts[t * K + 0] = 1.0F;
                for (int j = 1; j < K; ++j) { h_ids[t * K + j] = 1 + j; }
            } else {
                if (t == 0) {
                    h_ids[t * K + 0] = 0;
                    h_wts[t * K + 0] = 1.0F;
                    for (int j = 1; j < K; ++j) { h_ids[t * K + j] = 1 + j; }
                } else {
                    for (int j = 0; j < K; ++j) { h_ids[t * K + j] = 1 + ((t + j) % (E - 1)); }
                }
            }
        }

        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
        DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
        const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 4U;
        CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
        h2d_sync(d_x.data(), h_x.data(), d_x.size());
        h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
        h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

        std::vector<float> h_init(static_cast<std::size_t>(T) * H, inplace_res ? 1.25F : 0.0F);
        std::vector<double> h_res_f64(h_init.begin(), h_init.end());
        CUDA_CHECK(cudaMemcpy(d_out.span().data, h_init.data(), out_bytes, cudaMemcpyHostToDevice));

        const MoeEpilogue ep = inplace_res ? MoeEpilogue::AddResidual : MoeEpilogue::Write;
        SharedExpertSpec sh_spec{};
        SharedExpertTerm sh_term{};
        const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
            spec, sh_spec, ExpertSubsetKind::All, DType::FP32, ep, 1, T);
        CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
        poison_u8_ff(d_ws.span(), stream);
        WorkspaceArena ws(d_ws.span());

        Tensor t_x = make_dev_tensor(d_x, DType::BF16, {H, T});
        Tensor t_out(d_out.span(), DType::FP32, {H, T});
        ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                            make_dev_tensor(d_wts, DType::FP32, {K, T})};

        routed_moe(t_x, spec, experts, routes, {}, sh_term, ep, t_out, ws, exec, {});
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_out.verify_guards());

        HostSharedExpertRef hsh{};
        std::vector<double> ref_out;
        reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                 ExpertSubsetKind::All, nullptr, hsh, ep,
                                 inplace_res ? h_res_f64.data() : nullptr, nullptr, 1,
                                 static_cast<std::uint32_t>(T), 0U, ref_out, nullptr);

        std::vector<float> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));

        const int check_tokens = nine_split ? T : 1;
        const double expected  = (gate_cancel ? 0.50390617 : 0.015625) + (inplace_res ? 1.25 : 0.0);
        for (int t = 0; t < check_tokens; ++t) {
            CAPTURE(t);
            const double ref_v = ref_out[static_cast<std::size_t>(t) * H + 0];
            const float got_v  = got[static_cast<std::size_t>(t) * H + 0];
            CHECK(ref_v == doctest::Approx(expected).epsilon(1e-4));
            CHECK(static_cast<double>(got_v) == doctest::Approx(ref_v).epsilon(1e-3));
            for (int h = 1; h < H; ++h) {
                const double r = ref_out[static_cast<std::size_t>(t) * H + h];
                const float g  = got[static_cast<std::size_t>(t) * H + h];
                CHECK(static_cast<double>(g) == doctest::Approx(r).epsilon(1e-4));
            }
        }
    };

    run_case(1, true, false, false);
    run_case(4, true, false, false);
    run_case(5, true, false, false);
    run_case(9, true, true, false);
    run_case(1, false, false, false);
    run_case(4, false, false, false);
    run_case(5, false, false, true);
    run_case(9, false, true, true);

    for (const int T : {1, 4}) {
        for (const bool extreme_fb : {false, true}) {
            CAPTURE(T);
            CAPTURE(extreme_fb);
            set_unit_scales_and_zero(gu, 2 * I, H);
            set_unit_scales_and_zero(dn, H, I);
            gu.host.matrix_scales[0] = std::ldexp(1.0F, -23);
            dn.host.matrix_scales[0] = 1.0F;
            set_fp4_one(gu, 0, 0, 0, 2 * I, H);
            set_fp4_one(gu, 0, I + 0, 1, 2 * I, H);
            set_fp4_one(dn, 0, 0, 0, H, I);
            upload_exact_bank(gu);
            upload_exact_bank(dn);

            MoeExpertsView experts{};
            experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, static_cast<std::uint32_t>(E),
                            MemoryKind::Device, dev.device_id()};
            const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr,
                                       static_cast<std::uint32_t>(E)};

            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H, 0U);
            h_x[0] = float_to_bf16_bits_rn(std::ldexp(1.0F, 23));
            h_x[1] = float_to_bf16_bits_rn(std::ldexp(1.0F, extreme_fb ? -110 : -105));

            std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
            std::vector<float> h_wts(static_cast<std::size_t>(T) * K, 0.0F);
            for (int t = 0; t < T; ++t) {
                if (t == 0) {
                    h_ids[t * K + 0] = 0;
                    h_wts[t * K + 0] = 1.0F;
                    for (int j = 1; j < K; ++j) { h_ids[t * K + j] = 1 + j; }
                } else {
                    for (int j = 0; j < K; ++j) { h_ids[t * K + j] = 1 + ((t + j) % (E - 1)); }
                }
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_ids(dev.device_id(), h_ids.size() * 4U);
            DeviceBuffer d_wts(dev.device_id(), h_wts.size() * 4U);
            const std::size_t out_bytes = static_cast<std::size_t>(T) * H * 4U;
            CanaryDeviceBuffer d_out(dev.device_id(), out_bytes);
            h2d_sync(d_x.data(), h_x.data(), d_x.size());
            h2d_sync(d_ids.data(), h_ids.data(), d_ids.size());
            h2d_sync(d_wts.data(), h_wts.data(), d_wts.size());

            SharedExpertSpec sh_spec{};
            SharedExpertTerm sh_term{};
            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                spec, sh_spec, ExpertSubsetKind::All, DType::FP32, MoeEpilogue::Write, 1, T);
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            poison_u8_ff(d_ws.span(), stream);
            WorkspaceArena ws(d_ws.span());

            Tensor t_x = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::FP32, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            routed_moe(t_x, spec, experts, routes, {}, sh_term, MoeEpilogue::Write, t_out, ws, exec,
                       {});
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            HostSharedExpertRef hsh{};
            std::vector<double> ref_out;
            reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                                     ExpertSubsetKind::All, nullptr, hsh, MoeEpilogue::Write,
                                     nullptr, nullptr, 1, static_cast<std::uint32_t>(T), 0U,
                                     ref_out, nullptr);

            std::vector<float> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, out_bytes, cudaMemcpyDeviceToHost));
            CHECK(std::isfinite(got[0]));
            CHECK(got[0] > 0.0F);
            CHECK(ref_out[0] > 0.0);
            CHECK(std::fabs(static_cast<double>(got[0]) - ref_out[0]) <= 1e-2 * std::fabs(ref_out[0]));
        }
    }
}

TEST_CASE("v100 regression: target device properties publish sm_70 adaptive spec defaults") {
    const auto& defaults = v100_dev().properties().adaptive_spec_defaults;
    CHECK(defaults.min_accept_to_expand == doctest::Approx(0.50));
    CHECK(defaults.max_accept_to_shrink == doctest::Approx(0.22));
    CHECK(defaults.max_adaptive_verify_tokens == 16U);
    CHECK(defaults.min_adaptive_draft_tokens == 2U);
    CHECK(defaults.promote_batch_draft_budget);
}

TEST_CASE("v100 regression: context_swa MPerWarp=1 handles all warp configs, causal G=3, and speculative V scale re-staging") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto run_extreme_v = [&](bool cyclic, float q_mag, float k_mag,
                             const std::array<float, 4>& tile_v_mags, float temp_v_mag,
                             int T, int G, int B) {
        const AttentionHeadGeometry g{128, G * 2, 2};
        const int L = 128;
        const int D = g.head_dim;
        const std::size_t q_per_b  = static_cast<std::size_t>(D) * g.query_heads * T;
        const std::size_t kv_per_b = static_cast<std::size_t>(D) * g.kv_heads * T;
        const std::size_t q_el     = q_per_b * static_cast<std::size_t>(B);
        const std::size_t kv_el    = kv_per_b * static_cast<std::size_t>(B);
        std::vector<std::uint16_t> hq(q_el), hqk(kv_el), hqv(kv_el);
        for (std::size_t i = 0; i < q_el; ++i) {
            hq[i] = float_to_bf16_bits_rn(q_mag * ((i & 1U) ? 0.5F : 1.0F));
        }
        for (std::size_t i = 0; i < kv_el; ++i) {
            hqk[i] = float_to_bf16_bits_rn(k_mag * ((i & 3U) ? 0.5F : 1.0F));
            hqv[i] = float_to_bf16_bits_rn(temp_v_mag * ((i & 1U) ? -0.5F : 1.0F));
        }

        const std::uint32_t bt   = 64;
        const std::uint32_t mp   = 2;
        const std::size_t pel    = static_cast<std::size_t>(g.kv_heads) * bt * D;
        const std::size_t pbytes = align256(pel * 2U);
        const std::size_t fbytes = align256(static_cast<std::size_t>(g.kv_heads) * L * D * 2U);
        std::vector<std::uint16_t> log_k(static_cast<std::size_t>(L) * g.kv_heads * D);
        std::vector<std::uint16_t> log_v(static_cast<std::size_t>(L) * g.kv_heads * D);
        std::vector<std::uint16_t> rk(static_cast<std::size_t>(g.kv_heads) * L * D);
        std::vector<std::uint16_t> rv(static_cast<std::size_t>(g.kv_heads) * L * D);
        std::vector<std::uint8_t> arena(cyclic ? (fbytes * 2U) : (mp * pbytes * 2U), 0U);

        for (int pos = 0; pos < L; ++pos) {
            const float vm = tile_v_mags[pos / 32];
            for (int h = 0; h < g.kv_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    const std::uint16_t kb =
                        float_to_bf16_bits_rn(k_mag * (((pos + d) & 3) == 0 ? 1.0F : 0.25F));
                    const std::uint16_t vb =
                        float_to_bf16_bits_rn(vm * (((pos + d) & 1) ? -0.5F : 1.0F));
                    log_k[(static_cast<std::size_t>(pos) * g.kv_heads + h) * D + d] = kb;
                    log_v[(static_cast<std::size_t>(pos) * g.kv_heads + h) * D + d] = vb;
                    rk[(static_cast<std::size_t>(h) * L + pos) * D + d]             = kb;
                    rv[(static_cast<std::size_t>(h) * L + pos) * D + d]             = vb;
                    if (!cyclic) {
                        const std::size_t lp  = static_cast<std::size_t>(pos) / bt;
                        const std::size_t tip = static_cast<std::size_t>(pos) % bt;
                        auto* kp = reinterpret_cast<std::uint16_t*>(arena.data() + lp * pbytes * 2U);
                        auto* vp =
                            reinterpret_cast<std::uint16_t*>(arena.data() + lp * pbytes * 2U + pbytes);
                        kp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = kb;
                        vp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = vb;
                    }
                }
            }
        }
        if (cyclic) {
            std::memcpy(arena.data(), rk.data(), rk.size() * 2U);
            std::memcpy(arena.data() + fbytes, rv.data(), rv.size() * 2U);
        }

        DeviceBuffer d_arena(dev.device_id(), arena.size());
        h2d_sync(d_arena.data(), arena.data(), arena.size());
        DeviceBuffer dq(dev.device_id(), q_el * 2U), dqk(dev.device_id(), kv_el * 2U),
            dqv(dev.device_id(), kv_el * 2U);
        h2d_sync(dq.data(), hq.data(), dq.size());
        h2d_sync(dqk.data(), hqk.data(), dqk.size());
        h2d_sync(dqv.data(), hqv.data(), dqv.size());
        CanaryDeviceBuffer d_out(dev.device_id(), q_el * 2U);
        test_poison::poison_bf16_qnan(d_out.span(), stream);

        std::vector<std::int32_t> h_len(B, L), h_val(B, T), h_tbl(B, 0);
        std::vector<std::int64_t> h_off(B, 0);
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(T) * B);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) { h_pos[static_cast<std::size_t>(b) * T + t] = L + t; }
        }
        DeviceBuffer d_len(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_val(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_tbl(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_off(dev.device_id(), static_cast<std::size_t>(B) * 8U),
            d_pos(dev.device_id(), h_pos.size() * 4U);
        h2d_sync(d_len.data(), h_len.data(), d_len.size());
        h2d_sync(d_val.data(), h_val.data(), d_val.size());
        h2d_sync(d_tbl.data(), h_tbl.data(), d_tbl.size());
        h2d_sync(d_off.data(), h_off.data(), d_off.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());

        Tensor tq(dq.span(), DType::BF16, {D, g.query_heads, T, B});
        Tensor tqk(dqk.span(), DType::BF16, {D, g.kv_heads, T, B});
        Tensor tqv(dqv.span(), DType::BF16, {D, g.kv_heads, T, B});
        Tensor tout(d_out.span(), DType::BF16, {D, g.query_heads, T, B});
        Tensor tlen(d_len.span(), DType::I32, {B});
        Tensor tval(d_val.span(), DType::I32, {B});
        Tensor ttbl(d_tbl.span(), DType::I32, {B});
        Tensor toff(d_off.span(), DType::I64, {B});
        Tensor tpos(d_pos.span(), DType::I32, {T, B});

        std::vector<double> ref_out;
        if (cyclic) {
            CyclicKvRingView ring{
                .state           = StateImageBatchView{d_arena.span(), toff, toff, fbytes * 2U, B},
                .k_field         = StateFieldSlice{0, fbytes, rk.size() * 2U, DType::BF16, 1},
                .v_field         = StateFieldSlice{fbytes, fbytes, rv.size() * 2U, DType::BF16, 1},
                .layer_idx       = 0,
                .capacity        = static_cast<std::uint32_t>(L),
                .padded_capacity = static_cast<std::uint32_t>(L),
            };
            const std::size_t ws_b = cyclic_sliding_window_attention_workspace_capacity_bytes(
                g, static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, B, T, T,
                dev.multiprocessor_count());
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            WorkspaceArena ws(d_ws.span());
            cyclic_sliding_window_attention(
                tq, tqk, tqv, CyclicWindowAnchor::from_positions(tpos), tval, g,
                static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, ring, ws, tout, exec);
            reference_cyclic_swa_sequence_f64(
                std::span<const std::uint16_t>(hq.data(), q_per_b),
                std::span<const std::uint16_t>(hqk.data(), kv_per_b),
                std::span<const std::uint16_t>(hqv.data(), kv_per_b), T, T,
                std::span<const std::int32_t>(h_pos.data(), static_cast<std::size_t>(T)), L,
                static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, rk, rv, false,
                static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L), g, {}, ref_out,
                nullptr);
        } else {
            std::vector<std::int32_t> h_pt = {0, static_cast<std::int32_t>((pbytes * 2U) >> 8)};
            DeviceBuffer d_pt(dev.device_id(), h_pt.size() * 4U);
            h2d_sync(d_pt.data(), h_pt.data(), d_pt.size());
            PagedKvTrackView track{};
            track.arena_base        = d_arena.span();
            track.page_table        = Tensor(d_pt.span(), DType::I32, {static_cast<int>(mp), 1});
            track.residency         = context::TrackResidency::DeviceResident;
            track.block_tokens      = bt;
            track.max_pages_per_seq = mp;
            track.record_bytes      = pbytes * 2U;
            track.num_planes        = 2;
            track.planes[0] = {0, pbytes, DType::BF16, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(g.kv_heads),
                               1, 1};
            track.planes[1] = {pbytes, pbytes, DType::BF16, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(g.kv_heads),
                               1, 1};
            const std::size_t ws_b = context_query_attention_workspace_capacity_bytes(
                g, B, T, T, dev.multiprocessor_count());
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            WorkspaceArena ws(d_ws.span());
            context_query_attention(tq, tqk, tqv, tlen, tval, ttbl, g, track, 0, ws, tout, exec, {},
                                    false);
            reference_context_query_sequence_f64(
                std::span<const std::uint16_t>(hq.data(), q_per_b),
                std::span<const std::uint16_t>(hqk.data(), kv_per_b),
                std::span<const std::uint16_t>(hqv.data(), kv_per_b), T, T, log_k, log_v, false, L,
                g, false, {}, ref_out);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(q_per_b);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, q_per_b * 2U, cudaMemcpyDeviceToHost));
        const auto err = compare_bf16_vs_f64(got, ref_out);
        CHECK(err.rel_l2 < 2e-2);
    };

    for (const bool cyclic : {false, true}) {
        CAPTURE(cyclic);
        run_extreme_v(cyclic, 1.0e-20F, 1.0e20F, {0.0F, 1.0e-20F, 1.0e-20F, 1.0e-20F}, 1.0e-20F, 4, 8, 1);
        run_extreme_v(cyclic, 1.0e-20F, 1.0e20F, {0.0F, 1.0e-20F, 1.0e-20F, 1.0e-20F}, 1.0e-20F, 4, 8, 40);
        run_extreme_v(cyclic, 1.0e20F, 1.0e-20F, {1.0e20F, 1.0e20F, 1.0e20F, 1.0e20F}, 1.0e20F, 6, 8, 1);
        run_extreme_v(cyclic, 0.5F, 0.5F, {0.0F, 1.0e-20F, 1.0F, 1.0e20F}, 1.0e20F, 2, 8, 40);
    }

    struct ShapeCase {
        int G, T;
        bool causal, v_f16;
    };
    const std::array<ShapeCase, 6> cases{{
        {8, 2, false, false},
        {8, 4, false, true},
        {8, 6, false, false},
        {8, 8, true, true},
        {3, 6, true, false},
        {3, 6, true, true},
    }};
    for (const auto& sc : cases) {
        CAPTURE(sc.G);
        CAPTURE(sc.T);
        CAPTURE(sc.causal);
        CAPTURE(sc.v_f16);
        const AttentionHeadGeometry g{128, sc.G * 2, 2};
        const int L = 77;
        const int D = g.head_dim;
        const std::uint32_t bt   = 64;
        const std::uint32_t mp   = 2;
        const std::size_t q_el   = static_cast<std::size_t>(D) * g.query_heads * sc.T;
        const std::size_t kv_el  = static_cast<std::size_t>(D) * g.kv_heads * sc.T;
        const std::size_t pel    = static_cast<std::size_t>(g.kv_heads) * bt * D;
        const std::size_t pbytes = align256(pel * 2U);

        std::vector<std::uint16_t> hq(q_el), hqk(kv_el), hqv(kv_el);
        for (std::size_t i = 0; i < q_el; ++i)
            hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 9101ULL + sc.T, -0.7F, 0.7F));
        for (std::size_t i = 0; i < kv_el; ++i) {
            hqk[i] = float_to_bf16_bits_rn(uniform_f32(i, 9201ULL + sc.T, -0.7F, 0.7F));
            hqv[i] = float_to_bf16_bits_rn(uniform_f32(i, 9301ULL + sc.T, -0.7F, 0.7F));
        }

        std::vector<std::uint8_t> arena(mp * pbytes * 2U, test_poison::kU8AllOnes);
        std::vector<std::uint16_t> log_k(static_cast<std::size_t>(L) * g.kv_heads * D);
        std::vector<std::uint16_t> log_v(static_cast<std::size_t>(L) * g.kv_heads * D);
        for (int pos = 0; pos < L; ++pos) {
            const std::size_t lp  = static_cast<std::size_t>(pos) / bt;
            const std::size_t tip = static_cast<std::size_t>(pos) % bt;
            auto* kp = reinterpret_cast<std::uint16_t*>(arena.data() + lp * pbytes * 2U);
            auto* vp = reinterpret_cast<std::uint16_t*>(arena.data() + lp * pbytes * 2U + pbytes);
            for (int h = 0; h < g.kv_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    const std::uint64_t id =
                        (static_cast<std::uint64_t>(pos) * g.kv_heads + h) * D + d;
                    const std::uint16_t kb =
                        float_to_bf16_bits_rn(uniform_f32(id, 9401ULL + sc.G, -0.6F, 0.6F));
                    const float vf = uniform_f32(id, 9501ULL + sc.G, -0.6F, 0.6F);
                    const std::uint16_t vb =
                        sc.v_f16 ? float_to_fp16_bits_rn(vf) : float_to_bf16_bits_rn(vf);
                    log_k[id] = kb;
                    log_v[id] = vb;
                    kp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = kb;
                    vp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = vb;
                }
            }
        }

        DeviceBuffer d_arena(dev.device_id(), arena.size());
        h2d_sync(d_arena.data(), arena.data(), arena.size());
        std::vector<std::int32_t> h_pt = {0, static_cast<std::int32_t>((pbytes * 2U) >> 8)};
        DeviceBuffer d_pt(dev.device_id(), h_pt.size() * 4U);
        h2d_sync(d_pt.data(), h_pt.data(), d_pt.size());
        DeviceBuffer dq(dev.device_id(), q_el * 2U), dqk(dev.device_id(), kv_el * 2U),
            dqv(dev.device_id(), kv_el * 2U);
        h2d_sync(dq.data(), hq.data(), dq.size());
        h2d_sync(dqk.data(), hqk.data(), dqk.size());
        h2d_sync(dqv.data(), hqv.data(), dqv.size());
        CanaryDeviceBuffer d_out(dev.device_id(), q_el * 2U);
        test_poison::poison_bf16_qnan(d_out.span(), stream);

        std::int32_t h_len = L, h_val = sc.T - 1, h_tbl = 0;
        DeviceBuffer d_len(dev.device_id(), 4U), d_val(dev.device_id(), 4U),
            d_tbl(dev.device_id(), 4U);
        h2d_sync(d_len.data(), &h_len, 4U);
        h2d_sync(d_val.data(), &h_val, 4U);
        h2d_sync(d_tbl.data(), &h_tbl, 4U);

        PagedKvTrackView track{};
        track.arena_base        = d_arena.span();
        track.page_table        = Tensor(d_pt.span(), DType::I32, {static_cast<int>(mp), 1});
        track.residency         = context::TrackResidency::DeviceResident;
        track.block_tokens      = bt;
        track.max_pages_per_seq = mp;
        track.record_bytes      = pbytes * 2U;
        track.num_planes        = 2;
        track.planes[0] = {0, pbytes, DType::BF16, context::KvQuantFormat::None,
                           static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(g.kv_heads), 1,
                           1};
        track.planes[1] = {pbytes, pbytes, sc.v_f16 ? DType::FP16 : DType::BF16,
                           context::KvQuantFormat::None, static_cast<std::uint32_t>(D),
                           static_cast<std::uint32_t>(g.kv_heads), 1, 1};

        const std::size_t ws_b = context_query_attention_workspace_capacity_bytes(
            g, 1, sc.T, sc.T, dev.multiprocessor_count());
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        WorkspaceArena ws(d_ws.span());

        Tensor tq(dq.span(), DType::BF16, {D, g.query_heads, sc.T, 1});
        Tensor tqk(dqk.span(), DType::BF16, {D, g.kv_heads, sc.T, 1});
        Tensor tqv(dqv.span(), DType::BF16, {D, g.kv_heads, sc.T, 1});
        Tensor tout(d_out.span(), DType::BF16, {D, g.query_heads, sc.T, 1});
        Tensor tlen(d_len.span(), DType::I32, {1});
        Tensor tval(d_val.span(), DType::I32, {1});
        Tensor ttbl(d_tbl.span(), DType::I32, {1});

        context_query_attention(tq, tqk, tqv, tlen, tval, ttbl, g, track, 0, ws, tout, exec, {},
                                sc.causal);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(q_el);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, q_el * 2U, cudaMemcpyDeviceToHost));
        std::vector<double> ref_out;
        reference_context_query_sequence_f64(hq, hqk, hqv, sc.T, h_val, log_k, log_v, sc.v_f16, L,
                                             g, sc.causal, {}, ref_out);
        const auto err = compare_bf16_vs_f64(got, ref_out);
        CHECK(err.max_abs < 8e-3);
        CHECK(err.rel_l2 < 4e-3);
    }
}

TEST_CASE("v100 regression: coalesced row-major FP8 shared expert T=2..64 parity, tails, fallback, and validity") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto run_shape_parity = [&](std::int32_t H, std::int32_t I, std::initializer_list<std::int32_t> ts,
                                MoeActivationKind act_kind, std::uint64_t seed_base) {
        auto gu = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, 2 * I, H, seed_base + 1U, 0.25F);
        auto dn = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, H, I, seed_base + 2U, 0.25F);
        REQUIRE(gu.weight.prepared.storage_tag == 0U);
        REQUIRE(dn.weight.prepared.storage_tag == 0U);

        RoutedMoeSpec mspec{};
        mspec.ffn.hidden         = H;
        mspec.ffn.intermediate   = I;
        mspec.ffn.gate_up_qtype  = QType::BF16;
        mspec.ffn.down_qtype     = QType::BF16;
        mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
        mspec.ffn.down_layout    = QuantLayout::Contiguous;
        mspec.ffn.activation     = {act_kind, 0.0F, 0.0F, 0.0F};
        mspec.experts            = 1;
        mspec.top_k              = 1;

        SharedExpertSpec sspec{};
        sspec.kind               = SharedExpertKind::Unscaled;
        sspec.ffn.hidden         = H;
        sspec.ffn.intermediate   = I;
        sspec.ffn.gate_up_qtype  = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.down_qtype     = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.gate_up_layout = QuantLayout::RowScale;
        sspec.ffn.down_layout    = QuantLayout::RowScale;
        sspec.ffn.activation     = mspec.ffn.activation;

        SharedExpertTerm sterm{};
        sterm.kind            = SharedExpertKind::Unscaled;
        sterm.weights.gate_up = gu.weight;
        sterm.weights.down    = dn.weight;

        MoeExpertsView empty_experts{};
        ExpertRoutes empty_routes{};
        ExpertSubset empty_subset{};
        empty_subset.kind = ExpertSubsetKind::None;

        const auto gu_rows = iota_rows(I);
        const auto dn_rows = iota_rows(H);

        for (const std::int32_t T : ts) {
            CAPTURE(H);
            CAPTURE(I);
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(H) * T, seed_base + 100U + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);
            test_poison::poison_bf16_qnan(d_out.span(), stream);

            Tensor t_x(d_x.span(), DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::BF16, {H, T});

            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                       MoeEpilogue::Write, t_out, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(H) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));

            std::vector<double> ref_mid;
            if (act_kind == MoeActivationKind::SwiGlu) {
                reference_linear_swiglu_f64(gu.host_view, h_x.data(), T, nullptr, 0.0F, gu_rows,
                                            ref_mid);
            } else {
                const auto all_gu = iota_rows(2 * I);
                std::vector<double> raw_gu;
                reference_linear_f64(gu.host_view, h_x.data(), T, nullptr, nullptr, all_gu, raw_gu);
                ref_mid.resize(static_cast<std::size_t>(I) * T);
                for (std::int32_t t = 0; t < T; ++t) {
                    for (std::int32_t r = 0; r < I; ++r) {
                        const double g = raw_gu[static_cast<std::size_t>(t) * (2 * I) + r];
                        const double u = raw_gu[static_cast<std::size_t>(t) * (2 * I) + I + r];
                        const double p = g > 0.0 ? g : 0.0;
                        ref_mid[static_cast<std::size_t>(t) * I + r] = (p * p) * u;
                    }
                }
            }
            std::vector<std::uint16_t> mid_bf16(ref_mid.size());
            for (std::size_t i = 0; i < ref_mid.size(); ++i) {
                mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(ref_mid[i]));
            }
            std::vector<double> ref_out;
            reference_linear_f64(dn.host_view, mid_bf16.data(), T, nullptr, nullptr, dn_rows,
                                 ref_out);

            const auto m = compare_bf16_vs_f64(h_out, ref_out);
            CHECK(m.rel_l2 < 0.015);
        }
    };

    run_shape_parity(2048, 512, {2, 4, 8, 16, 32, 64}, MoeActivationKind::SwiGlu, 0xE100ULL);
    run_shape_parity(2048, 512, {4, 12}, MoeActivationKind::Relu2, 0xE200ULL);

    run_shape_parity(320, 192, {4, 12}, MoeActivationKind::SwiGlu, 0xE300ULL);
    run_shape_parity(576, 1024, {4, 10}, MoeActivationKind::SwiGlu, 0xE400ULL);

    {
        constexpr std::int32_t H = 2048;
        constexpr std::int32_t I = 512;
        auto gu = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, 2 * I, H, 0xE501ULL, 0.25F);
        auto dn = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, H, I, 0xE502ULL, 0.25F);

        const std::uint64_t gu_shape[]{static_cast<std::uint64_t>(2 * I), static_cast<std::uint64_t>(H)};
        const std::uint64_t dn_shape[]{static_cast<std::uint64_t>(H), static_cast<std::uint64_t>(I)};
        const auto gu_geom = weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, gu_shape);
        const auto dn_geom = weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, dn_shape);

        std::fill(gu.host_bytes.begin(), gu.host_bytes.end(), std::uint8_t{0});
        std::fill(dn.host_bytes.begin(), dn.host_bytes.end(), std::uint8_t{0});

        const std::uint8_t fp8_one = encode_fp8_e4m3(1.0F);
        auto* gu_sc = reinterpret_cast<std::uint16_t*>(gu.host_bytes.data() + gu_geom.scale_offset);
        auto* dn_sc = reinterpret_cast<std::uint16_t*>(dn.host_bytes.data() + dn_geom.scale_offset);
        gu.host_bytes[0U * H + 0U] = fp8_one;
        gu.host_bytes[static_cast<std::size_t>(I) * H + 0U] = fp8_one;
        for (int r = 0; r < 2 * I; ++r) { gu_sc[r] = float_to_bf16_bits_rn(1.0F); }
        for (int r = 0; r < H; ++r) {
            dn.host_bytes[static_cast<std::size_t>(r) * I + 0U] = fp8_one;
            dn_sc[r] = float_to_bf16_bits_rn((r & 1) ? 1.0F : 0x1p-16F);
        }
        h2d_sync(gu.dev_buf.data(), gu.host_bytes.data(), gu.host_bytes.size());
        h2d_sync(dn.dev_buf.data(), dn.host_bytes.data(), dn.host_bytes.size());

        RoutedMoeSpec mspec{};
        mspec.ffn.hidden         = H;
        mspec.ffn.intermediate   = I;
        mspec.ffn.gate_up_qtype  = QType::BF16;
        mspec.ffn.down_qtype     = QType::BF16;
        mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
        mspec.ffn.down_layout    = QuantLayout::Contiguous;
        mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
        mspec.experts            = 1;
        mspec.top_k              = 1;

        SharedExpertSpec sspec{};
        sspec.kind               = SharedExpertKind::Unscaled;
        sspec.ffn.hidden         = H;
        sspec.ffn.intermediate   = I;
        sspec.ffn.gate_up_qtype  = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.down_qtype     = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.gate_up_layout = QuantLayout::RowScale;
        sspec.ffn.down_layout    = QuantLayout::RowScale;
        sspec.ffn.activation     = mspec.ffn.activation;

        SharedExpertTerm sterm{};
        sterm.kind            = SharedExpertKind::Unscaled;
        sterm.weights.gate_up = gu.weight;
        sterm.weights.down    = dn.weight;

        MoeExpertsView empty_experts{};
        ExpertRoutes empty_routes{};
        ExpertSubset empty_subset{};
        empty_subset.kind = ExpertSubsetKind::None;

        for (const std::int32_t T : {4, 12}) {
            CAPTURE(T);
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T, 0U);
            h_x[0U * H + 0U] = float_to_bf16_bits_rn(2.0F);
            h_x[1U * H + 0U] = float_to_bf16_bits_rn(20480.0F);
            h_x[2U * H + 0U] = float_to_bf16_bits_rn(0x1p-16F);
            h_x[3U * H + 0U] = 0x7FC0U;
            for (std::int32_t t = 4; t < T; ++t) {
                h_x[static_cast<std::size_t>(t) * H + 0U] = float_to_bf16_bits_rn(1.5F);
            }

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);
            test_poison::poison_bf16_qnan(d_out.span(), stream);

            Tensor t_x(d_x.span(), DType::BF16, {H, T});
            Tensor t_out(d_out.span(), DType::BF16, {H, T});

            const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                       MoeEpilogue::Write, t_out, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(H) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));

            auto silu_sq = [](double v) { return (v / (1.0 + std::exp(-v))) * v; };
            const double exp0_odd  = silu_sq(2.0);
            const double exp1_even = silu_sq(20480.0) * static_cast<double>(0x1p-16F);
            const double exp2_odd  = silu_sq(static_cast<double>(0x1p-16F));

            const float got0 = bf16_bits_to_float(h_out[0U * H + 1U]);
            const float got1 = bf16_bits_to_float(h_out[1U * H + 0U]);
            const float got2 = bf16_bits_to_float(h_out[2U * H + 1U]);
            const float got3 = bf16_bits_to_float(h_out[3U * H + 0U]);
            CHECK(std::isfinite(got0));
            CHECK(std::fabs(got0 - exp0_odd) < 0.05);
            CHECK(std::isfinite(got1));
            CHECK(std::fabs(got1 - exp1_even) / exp1_even < 0.02);
            CHECK(std::isfinite(got2));
            CHECK(got2 > 0.0F);
            CHECK(std::fabs(got2 - exp2_odd) / exp2_odd < 0.02);
            CHECK(std::isnan(got3));
        }
    }

    {
        constexpr std::int32_t H = 2048;
        constexpr std::int32_t I = 512;
        constexpr std::int32_t T = 16;

        auto gu = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, 2 * I, H, 0xE601ULL, 0.25F);
        auto dn = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, H, I, 0xE602ULL, 0.25F);

        auto h_x = make_host_bf16(static_cast<std::size_t>(H) * T, 0xE610ULL);
        const std::vector<std::int32_t> h_vcols{2, 3, 0, 0};
        const std::int32_t h_alimit = 8;
        auto is_tok_valid           = [&](int t) { return t < h_alimit && (t % 4) < h_vcols[t / 4]; };
        for (int t = 0; t < T; ++t) {
            if (!is_tok_valid(t)) {
                std::fill(h_x.begin() + static_cast<std::size_t>(t) * H,
                          h_x.begin() + static_cast<std::size_t>(t + 1) * H,
                          std::uint16_t{0x7FC0U});
            }
        }

        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        DeviceBuffer d_vcols(dev.device_id(), h_vcols.size() * 4U);
        DeviceBuffer d_alimit(dev.device_id(), 4U);
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * T * 2U);
        h2d_sync(d_x.data(), h_x.data(), d_x.size());
        h2d_sync(d_vcols.data(), h_vcols.data(), d_vcols.size());
        h2d_sync(d_alimit.data(), &h_alimit, 4U);
        test_poison::poison_bf16_qnan(d_out.span(), stream);

        RoutedMoeSpec mspec{};
        mspec.ffn.hidden         = H;
        mspec.ffn.intermediate   = I;
        mspec.ffn.gate_up_qtype  = QType::BF16;
        mspec.ffn.down_qtype     = QType::BF16;
        mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
        mspec.ffn.down_layout    = QuantLayout::Contiguous;
        mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
        mspec.experts            = 1;
        mspec.top_k              = 1;

        SharedExpertSpec sspec{};
        sspec.kind               = SharedExpertKind::Unscaled;
        sspec.ffn.hidden         = H;
        sspec.ffn.intermediate   = I;
        sspec.ffn.gate_up_qtype  = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.down_qtype     = QType::FP8_E4M3FN_ROW_BF16;
        sspec.ffn.gate_up_layout = QuantLayout::RowScale;
        sspec.ffn.down_layout    = QuantLayout::RowScale;
        sspec.ffn.activation     = mspec.ffn.activation;

        SharedExpertTerm sterm{};
        sterm.kind            = SharedExpertKind::Unscaled;
        sterm.weights.gate_up = gu.weight;
        sterm.weights.down    = dn.weight;

        MoeExpertsView empty_experts{};
        ExpertRoutes empty_routes{};
        ExpertSubset empty_subset{};
        empty_subset.kind = ExpertSubsetKind::None;

        MoeExecOptions opts{};
        opts.validity.valid_columns  = Tensor(d_vcols.span(), DType::I32, {4});
        opts.validity.stride_per_row = 4;
        opts.validity.active_limit   = Tensor(d_alimit.span(), DType::I32, {1});

        Tensor t_x(d_x.span(), DType::BF16, {H, T});
        Tensor t_out(d_out.span(), DType::BF16, {H, T});
        const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
            mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
        WorkspaceArena ws(d_ws.span());

        routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm, MoeEpilogue::Write,
                   t_out, ws, exec, opts);
        dev.synchronize();
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> h_out(static_cast<std::size_t>(H) * T);
        CUDA_CHECK(
            cudaMemcpy(h_out.data(), d_out.span().data, h_out.size() * 2U, cudaMemcpyDeviceToHost));

        std::vector<std::uint16_t> h_x_clean = h_x;
        for (int t = 0; t < T; ++t) {
            if (!is_tok_valid(t)) {
                std::fill(h_x_clean.begin() + static_cast<std::size_t>(t) * H,
                          h_x_clean.begin() + static_cast<std::size_t>(t + 1) * H,
                          std::uint16_t{0U});
            }
        }
        std::vector<double> ref_mid;
        reference_linear_swiglu_f64(gu.host_view, h_x_clean.data(), T, nullptr, 0.0F, iota_rows(I),
                                    ref_mid);
        std::vector<std::uint16_t> mid_bf16(ref_mid.size());
        for (std::size_t i = 0; i < ref_mid.size(); ++i) {
            mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(ref_mid[i]));
        }
        std::vector<double> ref_out;
        reference_linear_f64(dn.host_view, mid_bf16.data(), T, nullptr, nullptr, iota_rows(H),
                             ref_out);

        for (int t = 0; t < T; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * H;
            if (!is_tok_valid(t)) {
                for (int r = 0; r < H; ++r) {
                    REQUIRE(h_out[off + r] == 0U);
                }
            } else {
                std::vector<std::uint16_t> got_t(h_out.begin() + off, h_out.begin() + off + H);
                std::vector<double> ref_t(ref_out.begin() + off, ref_out.begin() + off + H);
                const auto m = compare_bf16_vs_f64(got_t, ref_t);
                CHECK(m.rel_l2 < 0.015);
            }
        }
    }
}

TEST_CASE("v100 regression: QSA split-K/V prepare (FP8/K8V4/BF16, RMS overflow, theta<1, valid_cols, HasQ=0)") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr int Hq  = 16;
    constexpr int Hkv = 2;
    constexpr int B   = 2;
    constexpr int T   = 4;
    constexpr int Q   = B * T;

    auto make_paged_main = [&](const AttentionKvFormat& fmt, std::uint32_t max_pages,
                               std::size_t& k_off, std::size_t& v_off, std::size_t& ks_off,
                               std::size_t& vs_off, std::size_t& pb, DeviceBuffer& arena,
                               DeviceBuffer& pt_buf) {
        const std::size_t rows_p = static_cast<std::size_t>(Hkv) * 64U;
        auto data_rb             = [&](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::None) { return 256U * 2U; }
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) { return 128U; }
            return 256U;
        };
        auto sc_rb = [&](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) { return 2U; }
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) { return 16U; }
            return 0U;
        };
        const bool has_sc = fmt.k_quant != context::KvQuantFormat::None ||
                            fmt.v_quant != context::KvQuantFormat::None;
        const std::size_t k_b  = align256(rows_p * data_rb(fmt.k_quant));
        const std::size_t v_b  = align256(rows_p * data_rb(fmt.v_quant));
        const std::size_t ks_b = has_sc ? align256(rows_p * sc_rb(fmt.k_quant)) : 0U;
        const std::size_t vs_b = has_sc ? align256(rows_p * sc_rb(fmt.v_quant)) : 0U;
        k_off                  = 0U;
        v_off                  = k_b;
        ks_off                 = k_b + v_b;
        vs_off                 = k_b + v_b + ks_b;
        pb                     = k_b + v_b + ks_b + vs_b;

        const std::uint32_t tot = static_cast<std::uint32_t>(B) * max_pages;
        arena                   = DeviceBuffer(dev.device_id(), static_cast<std::size_t>(tot) * pb);
        test_poison::poison_u8_ff(arena.span(), stream);
        std::vector<std::int32_t> h_pt(tot);
        for (std::uint32_t i = 0; i < tot; ++i) {
            h_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * pb) >> 8);
        }
        pt_buf = DeviceBuffer(dev.device_id(), tot * 4U);
        h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.size());

        auto data_dt = [](context::KvQuantFormat q, DType unq) {
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) { return DType::FP8_E4M3FN; }
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) { return DType::U8; }
            return unq;
        };
        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_buf.span(), DType::I32,
                                      {static_cast<std::int32_t>(max_pages), B});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = max_pages;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = has_sc ? 4 : 2;
        tr.planes[0] = PagedPlaneView{k_off, 0, data_dt(fmt.k_quant, DType::BF16), fmt.k_quant, 256,
                                      static_cast<std::uint32_t>(Hkv), 1, 1};
        tr.planes[1] = PagedPlaneView{v_off, 0, data_dt(fmt.v_quant, fmt.v_unquantized_dtype),
                                      fmt.v_quant, 256, static_cast<std::uint32_t>(Hkv), 1, 1};
        if (has_sc) {
            tr.planes[2] = PagedPlaneView{ks_off, 0, DType::U8, fmt.k_quant,
                                          static_cast<std::uint32_t>(sc_rb(fmt.k_quant)),
                                          static_cast<std::uint32_t>(Hkv), 1, 1};
            tr.planes[3] = PagedPlaneView{vs_off, 0, DType::U8, fmt.v_quant,
                                          static_cast<std::uint32_t>(sc_rb(fmt.v_quant)),
                                          static_cast<std::uint32_t>(Hkv), 1, 1};
        }
        return tr;
    };

    struct PrepCfg {
        AttentionKvFormat fmt;
        float rope_theta;
        bool has_queries;
        bool overflow_x;
    };
    AttentionKvFormat fp8_fmt{};
    fp8_fmt.k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fp8_fmt.v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fp8_fmt.v_unquantized_dtype = DType::FP16;
    fp8_fmt.block_tokens        = 64;

    AttentionKvFormat k8v4_fmt = fp8_fmt;
    k8v4_fmt.v_quant           = context::KvQuantFormat::Nvfp4Group16Ue4m3;

    AttentionKvFormat bf16_fmt{};
    bf16_fmt.k_quant             = context::KvQuantFormat::None;
    bf16_fmt.v_quant             = context::KvQuantFormat::None;
    bf16_fmt.v_unquantized_dtype = DType::FP16;
    bf16_fmt.block_tokens        = 64;

    const std::array<PrepCfg, 4> cfgs{{
        {fp8_fmt, 1e7F, true, false},
        {k8v4_fmt, 1e7F, true, false},
        {fp8_fmt, 1e7F, false, false},
        {bf16_fmt, 0.5F, true, true},
    }};

    for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& cfg = cfgs[ci];
        CAPTURE(ci);
        std::size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0, pb = 0;
        DeviceBuffer main_arena, main_pt;
        const auto main_tr =
            make_paged_main(cfg.fmt, 4U, k_off, v_off, ks_off, vs_off, pb, main_arena, main_pt);

        const std::size_t idx_pb = align256(16U * 128U * 2U);
        DeviceBuffer idx_arena(dev.device_id(), static_cast<std::size_t>(B) * 4U * idx_pb);
        test_poison::poison_bf16_qnan(idx_arena.span(), stream);
        std::vector<std::int32_t> h_idx_pt(B * 4);
        for (int i = 0; i < B * 4; ++i) {
            h_idx_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * idx_pb) >> 8);
        }
        DeviceBuffer idx_pt(dev.device_id(), h_idx_pt.size() * 4U);
        h2d_sync(idx_pt.data(), h_idx_pt.data(), idx_pt.size());
        PagedKvTrackView idx_tr{};
        idx_tr.arena_base        = idx_arena.span();
        idx_tr.page_table        = Tensor(idx_pt.span(), DType::I32, {4, B});
        idx_tr.block_tokens      = 64;
        idx_tr.max_pages_per_seq = 4;
        idx_tr.residency         = context::TrackResidency::DeviceResident;
        idx_tr.num_planes        = 1;
        idx_tr.planes[0] =
            PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128, 1, 1, 1};

        const std::size_t raw_b  = align256(128U * 3U * 2U);
        const std::size_t rope_b = align256(3U * 4U);
        const std::size_t img_b  = raw_b + rope_b;
        DeviceBuffer tail_arena(dev.device_id(), static_cast<std::size_t>(B) * img_b);
        std::vector<std::int64_t> h_toff(B, static_cast<std::int64_t>(context::kInvalidByteOffset));
        DeviceBuffer tail_src(dev.device_id(), B * 8U), tail_dst(dev.device_id(), B * 8U);
        h2d_sync(tail_src.data(), h_toff.data(), tail_src.size());
        h2d_sync(tail_dst.data(), h_toff.data(), tail_dst.size());
        QsaTailStateView tail_v{};
        tail_v.state.arena_base  = tail_arena.span();
        tail_v.state.src_offsets = Tensor(tail_src.span(), DType::I64, {B});
        tail_v.state.dst_offsets = Tensor(tail_dst.span(), DType::I64, {B});
        tail_v.state.image_bytes = img_b;
        tail_v.state.num_seqs    = B;
        tail_v.raw_keys_field    = StateFieldSlice{0, raw_b, 128U * 3U * 2U, DType::BF16, 1};
        tail_v.first_rope_field  = StateFieldSlice{raw_b, rope_b, 3U * 4U, DType::I32, 1};
        tail_v.layer_idx         = 0;

        std::uint64_t seq = 0x7700ULL + ci * 97ULL;
        auto gen_bf16     = [&](std::size_t n, bool heavy) {
            std::vector<std::uint16_t> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                float f = uniform_f32(seq++, 0x8100ULL + ci, -0.75F, 0.75F);
                if (heavy && (i % 17U == 0U)) { f = 20.0F * ((i & 1U) ? -1.0F : 1.0F); }
                if (heavy && (i % 19U == 0U)) { f = 0.0005F; }
                if (heavy && (i % 23U == 0U)) { f = 0.0F; }
                if (cfg.overflow_x) { f = (f == 0.0F ? 0.5F : f) * 1e24F; }
                v[i] = float_to_bf16_bits_rn(f);
            }
            return v;
        };

        auto h_pq  = gen_bf16(static_cast<std::size_t>(Q) * Hq * 256U, false);
        auto h_pk  = gen_bf16(static_cast<std::size_t>(Q) * Hkv * 256U, true);
        auto h_pv  = gen_bf16(static_cast<std::size_t>(Q) * Hkv * 256U, true);
        auto h_piq = gen_bf16(static_cast<std::size_t>(Q) * 4U * 128U, false);
        auto h_pik = gen_bf16(static_cast<std::size_t>(Q) * 128U, false);
        std::vector<std::uint16_t> h_qn(256), h_kn(256), h_iqn(128), h_ikn(128);
        for (auto* wv : {&h_qn, &h_kn, &h_iqn, &h_ikn}) {
            for (auto& x : *wv) {
                x = float_to_bf16_bits_rn(uniform_f32(seq++, 0x9100ULL + ci, -0.4F, 0.4F));
            }
        }

        const std::vector<std::int32_t> h_valid = {T, 0};
        const std::vector<std::int32_t> h_trow  = {0, 1};
        std::vector<std::int32_t> h_pos(Q), h_rope(B * 3 * T);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                h_pos[b * T + t] = 8 + t;
                for (int ax = 0; ax < 3; ++ax) {
                    h_rope[(b * 3 + ax) * T + t] =
                        (cfg.rope_theta < 1.0F ? 100000 : 8) + t + ax * 13;
                }
            }
        }

        DeviceBuffer d_pq(dev.device_id(), h_pq.size() * 2U),
            d_pk(dev.device_id(), h_pk.size() * 2U), d_pv(dev.device_id(), h_pv.size() * 2U),
            d_piq(dev.device_id(), h_piq.size() * 2U), d_pik(dev.device_id(), h_pik.size() * 2U),
            d_oq(dev.device_id(), h_pq.size() * 2U), d_oiq(dev.device_id(), h_piq.size() * 2U),
            d_qn(dev.device_id(), 512U), d_kn(dev.device_id(), 512U),
            d_iqn(dev.device_id(), 256U), d_ikn(dev.device_id(), 256U),
            d_pos(dev.device_id(), Q * 4U), d_val(dev.device_id(), B * 4U),
            d_tr(dev.device_id(), B * 4U), d_rope(dev.device_id(), h_rope.size() * 4U),
            d_rk(dev.device_id(), static_cast<std::size_t>(Q) * 128U * 2U),
            d_rr(dev.device_id(), static_cast<std::size_t>(Q) * 3U * 4U);
        h2d_sync(d_pq.data(), h_pq.data(), d_pq.size());
        h2d_sync(d_pk.data(), h_pk.data(), d_pk.size());
        h2d_sync(d_pv.data(), h_pv.data(), d_pv.size());
        h2d_sync(d_piq.data(), h_piq.data(), d_piq.size());
        h2d_sync(d_pik.data(), h_pik.data(), d_pik.size());
        h2d_sync(d_qn.data(), h_qn.data(), 512U);
        h2d_sync(d_kn.data(), h_kn.data(), 512U);
        h2d_sync(d_iqn.data(), h_iqn.data(), 256U);
        h2d_sync(d_ikn.data(), h_ikn.data(), 256U);
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_val.data(), h_valid.data(), d_val.size());
        h2d_sync(d_tr.data(), h_trow.data(), d_tr.size());
        h2d_sync(d_rope.data(), h_rope.data(), d_rope.size());
        test_poison::poison_bf16_qnan(d_oq.span(), stream);
        test_poison::poison_bf16_qnan(d_oiq.span(), stream);
        test_poison::poison_bf16_qnan(d_rk.span(), stream);
        test_poison::poison_u8_ff(d_rr.span(), stream);

        QsaKvProjectionView kvp{Tensor(d_pk.span(), DType::BF16, {256, Hkv, T, B}),
                                Tensor(d_pv.span(), DType::BF16, {256, Hkv, T, B}),
                                Tensor(d_pik.span(), DType::BF16, {128, T, B})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(d_kn.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(d_ikn.span(), DType::BF16, {128});
        kv_params.rope_theta     = cfg.rope_theta;
        const std::vector<std::int32_t> h_roffs(B, 0);
        DeviceBuffer d_roff(dev.device_id(), B * 4U);
        h2d_sync(d_roff.data(), h_roffs.data(), d_roff.size());
        QsaRawRecordWriteView rec_w{Tensor(d_rk.span(), DType::BF16, {128, T, B}),
                                    Tensor(d_rr.span(), DType::I32, {3, T, B}),
                                    Tensor(d_roff.span(), DType::I32, {B})};

        if (cfg.has_queries) {
            QsaProjectionView proj{Tensor(d_pq.span(), DType::BF16, {256, Hq, T, B}), kvp.key,
                                   kvp.value, Tensor(d_piq.span(), DType::BF16, {128, 4, T, B}),
                                   kvp.index_key};
            QsaPrepareParameters params{kv_params, Tensor(d_qn.span(), DType::BF16, {256}),
                                        Tensor(d_iqn.span(), DType::BF16, {128})};
            Tensor t_oq(d_oq.span(), DType::BF16, {256, Hq, T, B});
            Tensor t_oiq(d_oiq.span(), DType::BF16, {128, 4, T, B});
            qsa_prepare(proj, params, Tensor(d_pos.span(), DType::I32, {T, B}),
                        Tensor(d_val.span(), DType::I32, {B}), Tensor(d_tr.span(), DType::I32, {B}),
                        Tensor(d_rope.span(), DType::I32, {T, 3, B}), tail_v, main_tr, idx_tr, 0,
                        rec_w, t_oq, t_oiq, exec);
        } else {
            qsa_prepare_kv(kvp, kv_params, Tensor(d_pos.span(), DType::I32, {T, B}),
                           Tensor(d_val.span(), DType::I32, {B}),
                           Tensor(d_tr.span(), DType::I32, {B}),
                           Tensor(d_rope.span(), DType::I32, {T, 3, B}), tail_v, main_tr, idx_tr, 0,
                           rec_w, exec);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> rope_3d(T * 3);
        for (int t = 0; t < T; ++t) {
            for (int ax = 0; ax < 3; ++ax) { rope_3d[t * 3 + ax] = h_rope[ax * T + t]; }
        }
        std::vector<std::uint16_t> empty_raw(3U * 128U, 0U);
        std::array<std::int32_t, 3> empty_rp{0, 0, 0};
        std::vector<double> ref_q, ref_k, ref_iq, ref_cik;
        reference_qsa_prepare_sequence_f64(
            std::span<const std::uint16_t>(h_pq.data(), T * Hq * 256),
            std::span<const std::uint16_t>(h_pk.data(), T * Hkv * 256),
            std::span<const std::uint16_t>(h_pv.data(), T * Hkv * 256),
            std::span<const std::uint16_t>(h_piq.data(), T * 4 * 128),
            std::span<const std::uint16_t>(h_pik.data(), T * 128), h_qn, h_kn, h_iqn, h_ikn,
            rope_3d, empty_raw, empty_rp, 8, T, Hq, Hkv, 1e-6F, cfg.rope_theta, ref_q, ref_k,
            ref_iq, ref_cik);

        if (cfg.has_queries) {
            std::vector<std::uint16_t> got_q(h_pq.size()), got_iq(h_piq.size());
            CUDA_CHECK(cudaMemcpy(got_q.data(), d_oq.data(), d_oq.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(
                cudaMemcpy(got_iq.data(), d_oiq.data(), d_oiq.size(), cudaMemcpyDeviceToHost));
            const std::size_t q_b0 = static_cast<std::size_t>(T) * Hq * 256U;
            CHECK(std::all_of(got_q.begin() + q_b0, got_q.end(), [](auto x) { return x == 0U; }));
            const std::size_t iq_b0 = static_cast<std::size_t>(T) * 4U * 128U;
            CHECK(
                std::all_of(got_iq.begin() + iq_b0, got_iq.end(), [](auto x) { return x == 0U; }));

            std::vector<std::uint16_t> gq0(got_q.begin(), got_q.begin() + q_b0);
            std::vector<std::uint16_t> giq0(got_iq.begin(), got_iq.begin() + iq_b0);
            CHECK(compare_bf16_vs_f64(gq0, ref_q).rel_l2 < 0.02);
            CHECK(compare_bf16_vs_f64(giq0, ref_iq).rel_l2 < 0.02);
        }

        std::vector<std::uint8_t> h_arena(main_arena.size());
        CUDA_CHECK(
            cudaMemcpy(h_arena.data(), main_arena.data(), h_arena.size(), cudaMemcpyDeviceToHost));
        const std::size_t b1_off = 4U * pb;
        CHECK(std::all_of(h_arena.begin() + b1_off, h_arena.end(),
                          [](std::uint8_t x) { return x == 0xFFU; }));

        if (cfg.fmt.k_quant == context::KvQuantFormat::None) {
            std::vector<std::uint16_t> got_k(static_cast<std::size_t>(T) * Hkv * 256U);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < Hkv; ++h) {
                    const std::size_t slot = static_cast<std::size_t>(h) * 64U + (8U + t);
                    const auto* src =
                        reinterpret_cast<const std::uint16_t*>(h_arena.data() + k_off) + slot * 256;
                    std::copy_n(src, 256,
                                got_k.data() + (static_cast<std::size_t>(t) * Hkv + h) * 256);
                }
            }
            CHECK(compare_bf16_vs_f64(got_k, ref_k).rel_l2 < 0.02);
        }

        std::vector<std::uint8_t> h_idx(idx_arena.size());
        CUDA_CHECK(cudaMemcpy(h_idx.data(), idx_arena.data(), h_idx.size(), cudaMemcpyDeviceToHost));
        const auto* got_cik_ptr = reinterpret_cast<const std::uint16_t*>(h_idx.data()) + 2U * 128U;
        std::vector<std::uint16_t> got_cik(got_cik_ptr, got_cik_ptr + 128);
        CHECK(compare_bf16_vs_f64(got_cik, ref_cik).rel_l2 < 0.02);
    }
}

TEST_CASE("v100 regression: QSA decode merge hybrid-4x2 (Q=1,4,8) and D4w (Q=16,32) across FP8 and K8V4") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int sms     = dev.multiprocessor_count();

    const AttentionHeadGeometry geom{256, 16, 2};
    constexpr int L = 2048;

    AttentionKvFormat fp8_fmt{};
    fp8_fmt.k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fp8_fmt.v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fp8_fmt.v_unquantized_dtype = DType::FP16;
    fp8_fmt.block_tokens        = 64;

    AttentionKvFormat k8v4_fmt = fp8_fmt;
    k8v4_fmt.v_quant           = context::KvQuantFormat::Nvfp4Group16Ue4m3;

    for (const auto& fmt : {fp8_fmt, k8v4_fmt}) {
        const bool had_v = (fmt.v_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3);
        CAPTURE(had_v);

        const std::size_t rows_p = static_cast<std::size_t>(geom.kv_heads) * 64U;
        const std::size_t k_b    = align256(rows_p * 256U);
        const std::size_t v_b    = align256(rows_p * (had_v ? 128U : 256U));
        const std::size_t ks_b   = align256(rows_p * 2U);
        const std::size_t vs_b   = align256(rows_p * (had_v ? 16U : 2U));
        const std::size_t pb     = k_b + v_b + ks_b + vs_b;
        const std::uint32_t npg  = L / 64U;

        DeviceBuffer arena(dev.device_id(), npg * pb);
        std::vector<std::int32_t> h_pt(npg);
        for (std::uint32_t p = 0; p < npg; ++p) {
            h_pt[p] = static_cast<std::int32_t>((static_cast<std::uint64_t>(p) * pb) >> 8);
        }
        DeviceBuffer pt_buf(dev.device_id(), npg * 4U);
        h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.size());

        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_buf.span(), DType::I32, {static_cast<int>(npg), 1});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = npg;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = 4;
        tr.planes[0] = PagedPlaneView{0, 0, DType::FP8_E4M3FN, fmt.k_quant, 256, 2, 1, 1};
        tr.planes[1] = PagedPlaneView{k_b, 0, had_v ? DType::U8 : DType::FP8_E4M3FN, fmt.v_quant,
                                      256, 2, 1, 1};
        tr.planes[2] = PagedPlaneView{k_b + v_b, 0, DType::U8, fmt.k_quant, 2, 2, 1, 1};
        tr.planes[3] =
            PagedPlaneView{k_b + v_b + ks_b, 0, DType::U8, fmt.v_quant, had_v ? 16U : 2U, 2, 1, 1};

        const std::size_t idx_pb = align256(16U * 128U * 2U);
        DeviceBuffer idx_arena(dev.device_id(), npg * idx_pb);
        std::vector<std::int32_t> h_idx_pt(npg);
        for (std::uint32_t p = 0; p < npg; ++p) {
            h_idx_pt[p] = static_cast<std::int32_t>((static_cast<std::uint64_t>(p) * idx_pb) >> 8);
        }
        DeviceBuffer idx_pt(dev.device_id(), npg * 4U);
        h2d_sync(idx_pt.data(), h_idx_pt.data(), idx_pt.size());
        PagedKvTrackView itr{};
        itr.arena_base        = idx_arena.span();
        itr.page_table        = Tensor(idx_pt.span(), DType::I32, {static_cast<int>(npg), 1});
        itr.block_tokens      = 64;
        itr.max_pages_per_seq = npg;
        itr.residency         = context::TrackResidency::DeviceResident;
        itr.num_planes        = 1;
        itr.planes[0] =
            PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128, 1, 1, 1};

        const std::size_t raw_b  = align256(128U * 3U * 2U);
        const std::size_t rope_b = align256(3U * 4U);
        DeviceBuffer tail_a(dev.device_id(), raw_b + rope_b);
        std::int64_t inv64 = static_cast<std::int64_t>(context::kInvalidByteOffset);
        DeviceBuffer t_src(dev.device_id(), 8U), t_dst(dev.device_id(), 8U);
        h2d_sync(t_src.data(), &inv64, 8U);
        h2d_sync(t_dst.data(), &inv64, 8U);
        QsaTailStateView tv{};
        tv.state.arena_base  = tail_a.span();
        tv.state.src_offsets = Tensor(t_src.span(), DType::I64, {1});
        tv.state.dst_offsets = Tensor(t_dst.span(), DType::I64, {1});
        tv.state.image_bytes = raw_b + rope_b;
        tv.state.num_seqs    = 1;
        tv.raw_keys_field    = StateFieldSlice{0, raw_b, 128U * 3U * 2U, DType::BF16, 1};
        tv.first_rope_field  = StateFieldSlice{raw_b, rope_b, 3U * 4U, DType::I32, 1};

        std::uint64_t seq = had_v ? 0xA200ULL : 0xA100ULL;
        auto mk_bf16      = [&](std::size_t n) {
            std::vector<std::uint16_t> v(n);
            for (auto& x : v) { x = float_to_bf16_bits_rn(uniform_f32(seq++, 0xA300ULL, -0.7F, 0.7F)); }
            return v;
        };
        auto h_pk = mk_bf16(L * 2U * 256U), h_pv = mk_bf16(L * 2U * 256U),
             h_pik = mk_bf16(L * 128U), h_kn = mk_bf16(256U), h_ikn = mk_bf16(128U);
        std::vector<std::int32_t> h_lpos(L);
        std::iota(h_lpos.begin(), h_lpos.end(), 0);
        std::int32_t h_row0 = 0;

        DeviceBuffer d_pk(dev.device_id(), h_pk.size() * 2U),
            d_pv(dev.device_id(), h_pv.size() * 2U), d_pik(dev.device_id(), h_pik.size() * 2U),
            d_kn(dev.device_id(), 512U), d_ikn(dev.device_id(), 256U),
            d_lpos(dev.device_id(), L * 4U), d_row0(dev.device_id(), 4U);
        h2d_sync(d_pk.data(), h_pk.data(), d_pk.size());
        h2d_sync(d_pv.data(), h_pv.data(), d_pv.size());
        h2d_sync(d_pik.data(), h_pik.data(), d_pik.size());
        h2d_sync(d_kn.data(), h_kn.data(), 512U);
        h2d_sync(d_ikn.data(), h_ikn.data(), 256U);
        h2d_sync(d_lpos.data(), h_lpos.data(), d_lpos.size());
        h2d_sync(d_row0.data(), &h_row0, 4U);

        QsaKvProjectionView kvp{Tensor(d_pk.span(), DType::BF16, {256, 2, L, 1}),
                                Tensor(d_pv.span(), DType::BF16, {256, 2, L, 1}),
                                Tensor(d_pik.span(), DType::BF16, {128, L, 1})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(d_kn.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(d_ikn.span(), DType::BF16, {128});
        qsa_prepare_kv(kvp, kv_params, Tensor(d_lpos.span(), DType::I32, {L, 1}), Tensor{},
                       Tensor(d_row0.span(), DType::I32, {1}),
                       Tensor(d_lpos.span(), DType::I32, {L, 1, 1}), tv, tr, itr, 0,
                       QsaRawRecordWriteView{}, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint8_t> h_arena(arena.size());
        CUDA_CHECK(cudaMemcpy(h_arena.data(), arena.data(), h_arena.size(), cudaMemcpyDeviceToHost));
        std::vector<double> hist_k(L * 2U * 256U), hist_v(L * 2U * 256U);
        for (int t = 0; t < L; ++t) {
            const std::uint8_t* p = h_arena.data() + static_cast<std::size_t>(t / 64) * pb;
            for (int h = 0; h < 2; ++h) {
                const std::size_t sl = static_cast<std::size_t>(h) * 64U + (t % 64);
                double* dk           = hist_k.data() + (static_cast<std::size_t>(t) * 2U + h) * 256U;
                double* dv           = hist_v.data() + (static_cast<std::size_t>(t) * 2U + h) * 256U;
                auto decode_fp8 = [](std::uint8_t x) -> float {
                    __nv_fp8_e4m3 e;
                    e.__x = x;
                    return static_cast<float>(e);
                };
                auto decode_fp4 = [](std::uint8_t x) -> float {
                    __nv_fp4_e2m1 e;
                    e.__x = x;
                    return static_cast<float>(e);
                };
                const std::uint8_t* kc = p + sl * 256U;
                const std::uint8_t* ks = p + k_b + v_b + sl * 2U;
                for (int d = 0; d < 256; ++d) {
                    const std::uint32_t sb = static_cast<std::uint32_t>(ks[d >> 7]) << 23;
                    float sf               = 0.0F;
                    std::memcpy(&sf, &sb, 4);
                    dk[d] = static_cast<double>(decode_fp8(kc[d]) * sf);
                }
                if (had_v) {
                    const std::uint8_t* vc = p + k_b + sl * 128U;
                    const std::uint8_t* vs = p + k_b + v_b + ks_b + sl * 16U;
                    for (int d = 0; d < 256; ++d) {
                        const std::uint8_t b = vc[d >> 1];
                        const std::uint8_t n = (d & 1) ? (b >> 4) : (b & 0x0FU);
                        dv[d] = static_cast<double>(decode_fp4(n) * decode_fp8(vs[d >> 4]));
                    }
                } else {
                    const std::uint8_t* vc = p + k_b + sl * 256U;
                    const std::uint8_t* vs = p + k_b + v_b + ks_b + sl * 2U;
                    for (int d = 0; d < 256; ++d) {
                        const std::uint32_t sb = static_cast<std::uint32_t>(vs[d >> 7]) << 23;
                        float sf               = 0.0F;
                        std::memcpy(&sf, &sb, 4);
                        dv[d] = static_cast<double>(decode_fp8(vc[d]) * sf);
                    }
                }
            }
        }

        struct ShapeCfg {
            int B;
            int T;
        };
        for (const auto [B, T] : {ShapeCfg{1, 1}, ShapeCfg{1, 4}, ShapeCfg{2, 4}, ShapeCfg{4, 4},
                                  ShapeCfg{8, 4}}) {
            const int Q = B * T;
            CAPTURE(B);
            CAPTURE(T);
            CAPTURE(Q);
            auto h_q    = mk_bf16(static_cast<std::size_t>(Q) * 16U * 256U);
            auto h_gate = mk_bf16(static_cast<std::size_t>(Q) * 16U * 256U);
            std::vector<std::int32_t> h_qp(Q), h_cnt(Q), h_bids(static_cast<std::size_t>(Q) * 512U),
                h_vc(B, T), h_tr(B, 0);
            for (int q = 0; q < Q; ++q) {
                h_qp[q]  = L - 1;
                h_cnt[q] = (Q > 1 && q == Q - 1) ? 0 : 128;
                if (Q > 1 && q == Q - 1) { h_qp[q] = 3; }
                for (int i = 0; i < 128; ++i) { h_bids[static_cast<std::size_t>(q) * 512U + i] = (i * 3 + q) % 512; }
            }

            DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U),
                d_g(dev.device_id(), h_gate.size() * 2U), d_o(dev.device_id(), h_q.size() * 2U),
                d_qp(dev.device_id(), Q * 4U), d_vc(dev.device_id(), B * 4U),
                d_tr(dev.device_id(), B * 4U), d_bi(dev.device_id(), h_bids.size() * 4U),
                d_bc(dev.device_id(), Q * 4U);
            h2d_sync(d_q.data(), h_q.data(), d_q.size());
            h2d_sync(d_g.data(), h_gate.data(), d_g.size());
            h2d_sync(d_qp.data(), h_qp.data(), d_qp.size());
            h2d_sync(d_vc.data(), h_vc.data(), d_vc.size());
            h2d_sync(d_tr.data(), h_tr.data(), d_tr.size());
            h2d_sync(d_bi.data(), h_bids.data(), d_bi.size());
            h2d_sync(d_bc.data(), h_cnt.data(), d_bc.size());

            const std::size_t ws_b = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, B, 1, T, sms);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            test_poison::poison_u8_ff(d_ws.span(), stream);
            test_poison::poison_bf16_qnan(d_o.span(), stream);
            WorkspaceArena ws(d_ws.span());

            SparseBlockSelection sel{Tensor(d_bi.span(), DType::I32, {512, T, B}),
                                     Tensor(d_bc.span(), DType::I32, {T, B})};
            Tensor t_out(d_o.span(), DType::BF16, {256, 16, T, B});

            cudaGraph_t g{};
            cudaGraphExec_t ge{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            qsa_sparse_gqa(Tensor(d_q.span(), DType::BF16, {256, 16, T, B}),
                           Tensor(d_g.span(), DType::BF16, {256, 16, T, B}), tr, 0,
                           Tensor(d_qp.span(), DType::I32, {T, B}),
                           Tensor(d_vc.span(), DType::I32, {B}),
                           Tensor(d_tr.span(), DType::I32, {B}), sel, geom, ws, t_out, exec);
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(g));

            std::vector<std::uint16_t> got(h_q.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_o.data(), d_o.size(), cudaMemcpyDeviceToHost));
            for (int q : {0, Q / 2, Q - 1}) {
                const std::size_t stride = 16U * 256U;
                std::vector<std::uint16_t> gq(got.begin() + q * stride,
                                              got.begin() + (q + 1) * stride);
                if (h_cnt[q] == 0 && ((h_qp[q] + 1) & 3) == 0) {
                    CHECK(std::all_of(gq.begin(), gq.end(), [](auto x) { return x == 0U; }));
                } else {
                    std::vector<double> ref_o;
                    reference_qsa_sparse_gqa_query_f64(
                        std::span<const std::uint16_t>(h_q.data() + q * stride, stride),
                        std::span<const std::uint16_t>(h_gate.data() + q * stride, stride), hist_k,
                        hist_v, h_qp[q],
                        std::span<const std::int32_t>(h_bids.data() + static_cast<std::size_t>(q) * 512U,
                                                      static_cast<std::size_t>(h_cnt[q])),
                        geom, true, had_v, ref_o);
                    double mx = 0.0;
                    for (std::size_t i = 0; i < stride; ++i) {
                        const double d = std::abs(bf16_bits_to_float(gq[i]) - ref_o[i]);
                        REQUIRE(std::isfinite(d));
                        mx = std::max(mx, d);
                    }
                    CHECK(mx < 0.02);
                }
            }
        }
    }
}

TEST_CASE("v100 regression: context_kv_materialize_supports_weights validates QType, layout, and VoltaQpn tag") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 2048;

    auto qkv = make_test_weight(dev, QType::Q8_G32_FP16, 2560, H, 0xD101ULL, 0.2F, false);
    prepare_test_weight(qkv, exec, WeightUsage::LinearMatrix, 32U);
    dev.synchronize();
    REQUIRE(qkv.weight.prepared.storage_tag == 0x56313030U);

    const std::uint64_t qkv_shape[]{2560ULL, static_cast<std::uint64_t>(H)};
    const auto qkv_geom = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, qkv_shape);
    auto qkv_prep       = qkv.weight.prepared;
    qkv_prep.scale_offset = qkv_geom.scale_offset;
    WeightParent parent{qkv_geom, MemoryKind::Device, dev.device_id(), qkv.dev_buf.span().data,
                        {},       qkv_prep};
    WeightView kv_k{{256ULL, static_cast<std::uint64_t>(H)},
                    {WeightRegion{&parent, 2048ULL * H, 2304ULL * H}}};
    WeightView kv_v{{256ULL, static_cast<std::uint64_t>(H)},
                    {WeightRegion{&parent, 2304ULL * H, 2560ULL * H}}};
    const Weight qpn_k = native_weight(kv_k);
    const Weight qpn_v = native_weight(kv_v);
    REQUIRE(qpn_k.prepared.storage_tag == 0x56313030U);
    REQUIRE(qpn_v.prepared.storage_tag == 0x56313030U);

    CHECK(context_kv_materialize_supports_weights(qpn_k, qpn_v));

    auto raw_q8   = make_test_weight(dev, QType::Q8_G32_FP16, 256, 256, 0xD102ULL, 0.2F, false);
    auto raw_bf16 = make_test_weight(dev, QType::BF16, 256, 256, 0xD103ULL, 0.2F, false);
    auto raw_fp8  = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, 256, 256, 0xD104ULL, 0.2F, false);
    auto raw_q4   = make_test_weight(dev, QType::Q4_G64_FP16, 256, 256, 0xD105ULL, 0.2F, false);
    CHECK(context_kv_materialize_supports_weights(raw_q8.weight, raw_q8.weight));
    CHECK(context_kv_materialize_supports_weights(raw_bf16.weight, raw_bf16.weight));
    CHECK(context_kv_materialize_supports_weights(raw_fp8.weight, raw_fp8.weight));
    CHECK_FALSE(context_kv_materialize_supports_weights(raw_q4.weight, raw_q4.weight));
    CHECK_FALSE(context_kv_materialize_supports_weights(raw_q8.weight, raw_bf16.weight));

    Weight bad_k                = qpn_k;
    bad_k.prepared.storage_tag  = 0x12345678U;
    CHECK_FALSE(context_kv_materialize_supports_weights(bad_k, qpn_v));
    CHECK_FALSE(context_kv_materialize_supports_weights(qpn_k, bad_k));

    Weight fp8_qpn               = raw_fp8.weight;
    fp8_qpn.prepared.storage_tag = 0x56313030U;
    CHECK_FALSE(context_kv_materialize_supports_weights(fp8_qpn, fp8_qpn));

    Weight bf16_qpn               = raw_bf16.weight;
    bf16_qpn.prepared.storage_tag = 0x56313030U;
    CHECK_FALSE(context_kv_materialize_supports_weights(bf16_qpn, bf16_qpn));

    Weight odd_qpn        = qpn_k;
    odd_qpn.k             = 48;
    odd_qpn.padded_shape[1] = 48;
    CHECK_FALSE(context_kv_materialize_supports_weights(odd_qpn, odd_qpn));
}

TEST_CASE("v100 regression: VoltaQpn Q8_G32_FP16 row-sliced context_kv_materialize matches unfused reference") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int dev0    = dev.device_id();

    constexpr int kLayers  = 5;
    constexpr int kH       = 2048;
    constexpr int kHkv     = 2;
    constexpr int kD       = 128;
    constexpr int kKvRows  = kHkv * kD;
    constexpr int kQkvRows = 2560;
    constexpr int kCap     = 256;
    constexpr int kPcap    = 256;
    constexpr float kEps   = 1e-6F;
    constexpr float kTheta = 1000000.0F;

    struct SliceLayer {
        TestWeightBundle qkv;
        WeightParent parent{};
        Weight wk{};
        Weight wv{};
        DeviceBuffer d_knorm;
        Tensor t_knorm;
    };

    const std::uint64_t qkv_shape[]{static_cast<std::uint64_t>(kQkvRows),
                                    static_cast<std::uint64_t>(kH)};
    const auto qkv_geom = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, qkv_shape);

    std::vector<SliceLayer> sl(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        sl[l].qkv = make_test_weight(dev, QType::Q8_G32_FP16, kQkvRows, kH, 0xE100ULL + l, 0.2F,
                                     false);
        prepare_test_weight(sl[l].qkv, exec, WeightUsage::LinearMatrix, 32U);
        dev.synchronize();
        REQUIRE(sl[l].qkv.weight.prepared.storage_tag == 0x56313030U);

        auto qkv_prep         = sl[l].qkv.weight.prepared;
        qkv_prep.scale_offset = qkv_geom.scale_offset;
        sl[l].parent = WeightParent{qkv_geom, MemoryKind::Device, dev0,
                                    sl[l].qkv.dev_buf.span().data, {}, qkv_prep};
        WeightView kv_k{{static_cast<std::uint64_t>(kKvRows), static_cast<std::uint64_t>(kH)},
                        {WeightRegion{&sl[l].parent, 2048ULL * kH, (2048ULL + kKvRows) * kH}}};
        WeightView kv_v{{static_cast<std::uint64_t>(kKvRows), static_cast<std::uint64_t>(kH)},
                        {WeightRegion{&sl[l].parent, (2048ULL + kKvRows) * kH,
                                      (2048ULL + 2ULL * kKvRows) * kH}}};
        sl[l].wk = native_weight(kv_k);
        sl[l].wv = native_weight(kv_v);
        REQUIRE(context_kv_materialize_supports_weights(sl[l].wk, sl[l].wv));

        auto h_nw     = make_host_bf16(kD, 0xE200ULL + l, 0.5F);
        sl[l].d_knorm = DeviceBuffer(dev0, static_cast<std::size_t>(kD) * 2U);
        h2d_sync(sl[l].d_knorm.data(), h_nw.data(), sl[l].d_knorm.size());
        sl[l].t_knorm = Tensor(sl[l].d_knorm.span(), DType::BF16, {kD});
    }

    const std::size_t plane_bytes = static_cast<std::size_t>(kD) * kPcap * kHkv * 2ULL;
    const std::size_t layer_str   = align256(plane_bytes);
    const std::size_t k_base_off  = 0;
    const std::size_t v_base_off  = layer_str * kLayers;
    const std::size_t img_bytes   = v_base_off + layer_str * kLayers;

    const RopeSpec rspec{.layout = RopeLayout::SplitHalf, .rotary_dim = kD, .theta = kTheta};
    const KvMaterializeSpec mat_spec{
        .hidden_size    = kH,
        .head_dim       = kD,
        .kv_heads       = kHkv,
        .epsilon        = kEps,
        .rope           = rspec,
        .unit_offset    = false,
        .store_v_as_f16 = true,
    };

    const auto compare_arenas = [&](const std::vector<std::uint8_t>& ref_a,
                                    const std::vector<std::uint8_t>& got_a, int num_seqs,
                                    const std::vector<std::pair<int, int>>& active_seq_pos) {
        std::vector<std::vector<bool>> written(num_seqs, std::vector<bool>(kCap, false));
        for (const auto& [s, pos] : active_seq_pos) {
            if (pos >= 0) { written[s][pos % kCap] = true; }
        }
        for (int l = 0; l < kLayers; ++l) {
            double ek = 0.0, rk = 0.0, ev = 0.0, rv = 0.0;
            for (int s = 0; s < num_seqs; ++s) {
                const auto* kr = reinterpret_cast<const std::uint16_t*>(
                    ref_a.data() + static_cast<std::size_t>(s) * img_bytes + k_base_off +
                    static_cast<std::size_t>(l) * layer_str);
                const auto* kg = reinterpret_cast<const std::uint16_t*>(
                    got_a.data() + static_cast<std::size_t>(s) * img_bytes + k_base_off +
                    static_cast<std::size_t>(l) * layer_str);
                const auto* vr = reinterpret_cast<const std::uint16_t*>(
                    ref_a.data() + static_cast<std::size_t>(s) * img_bytes + v_base_off +
                    static_cast<std::size_t>(l) * layer_str);
                const auto* vg = reinterpret_cast<const std::uint16_t*>(
                    got_a.data() + static_cast<std::size_t>(s) * img_bytes + v_base_off +
                    static_cast<std::size_t>(l) * layer_str);
                for (int hd = 0; hd < kHkv; ++hd) {
                    for (int slot = 0; slot < kCap; ++slot) {
                        const std::size_t base =
                            (static_cast<std::size_t>(hd) * kPcap + slot) * kD;
                        if (!written[s][slot]) {
                            for (int d = 0; d < kD; ++d) {
                                REQUIRE(kg[base + d] == 0xA5A5U);
                                REQUIRE(vg[base + d] == 0xA5A5U);
                            }
                            continue;
                        }
                        for (int d = 0; d < kD; ++d) {
                            const float rkf = bf16_bits_to_float(kr[base + d]);
                            const float gkf = bf16_bits_to_float(kg[base + d]);
                            const float rvf = fp16_bits_to_float(vr[base + d]);
                            const float gvf = fp16_bits_to_float(vg[base + d]);
                            REQUIRE(std::isfinite(gkf));
                            REQUIRE(std::isfinite(gvf));
                            ek += static_cast<double>(gkf - rkf) * (gkf - rkf);
                            rk += static_cast<double>(rkf) * rkf;
                            ev += static_cast<double>(gvf - rvf) * (gvf - rvf);
                            rv += static_cast<double>(rvf) * rvf;
                        }
                    }
                }
            }
            CHECK(std::sqrt(ek / std::max(rk, 1e-12)) < 0.015);
            CHECK(std::sqrt(ev / std::max(rv, 1e-12)) < 0.015);
        }
    };

    const auto inject_extremes = [&](std::vector<std::uint16_t>& h_ctx, int total_toks) {
        if (total_toks >= 2) {
            h_ctx[7] = float_to_bf16_bits_rn(40960.0F);
        }
        if (total_toks >= 3) {
            for (int k = 0; k < kH; ++k) {
                h_ctx[static_cast<std::size_t>(2) * kH + k] =
                    float_to_bf16_bits_rn((k & 1) ? 1.0e-4F : -1.0e-4F);
            }
        }
    };

    DeviceBuffer d_lin_ws(dev0, 32ULL << 20);
    DeviceBuffer d_k_tmp(dev0, static_cast<std::size_t>(kKvRows) * 256U * 2U);
    DeviceBuffer d_v_tmp(dev0, static_cast<std::size_t>(kKvRows) * 256U * 2U);

    for (const int T : {1, 2, 3, 4, 5, 8, 16, 32, 136}) {
        CAPTURE(T);
        const int num_seqs = (T >= 4 && (T % 2 == 0)) ? 2 : 1;
        const int width    = T / num_seqs;

        std::vector<std::int64_t> h_offs(num_seqs);
        for (int s = 0; s < num_seqs; ++s) {
            h_offs[s] = static_cast<std::int64_t>(s) * static_cast<std::int64_t>(img_bytes);
        }
        DeviceBuffer d_offs(dev0, static_cast<std::size_t>(num_seqs) * 8U);
        h2d_sync(d_offs.data(), h_offs.data(), d_offs.size());

        CanaryDeviceBuffer arena_ref(dev0, img_bytes * num_seqs);
        CanaryDeviceBuffer arena_got(dev0, img_bytes * num_seqs);
        StateImageBatchView state_ref{arena_ref.span(), Tensor(d_offs.span(), DType::I64, {num_seqs}),
                                      Tensor(d_offs.span(), DType::I64, {num_seqs}), img_bytes,
                                      num_seqs};
        StateImageBatchView state_got{arena_got.span(), Tensor(d_offs.span(), DType::I64, {num_seqs}),
                                      Tensor(d_offs.span(), DType::I64, {num_seqs}), img_bytes,
                                      num_seqs};
        StateFieldSlice kf{k_base_off, layer_str, plane_bytes, DType::BF16, kLayers};
        StateFieldSlice vf{v_base_off, layer_str, plane_bytes, DType::FP16, kLayers};

        std::vector<KvMaterializeLayer> mat_layers(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            mat_layers[l] = {sl[l].wk, sl[l].wv, sl[l].t_knorm, state_got, kf, vf,
                             static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(kCap),
                             static_cast<std::uint32_t>(kPcap)};
        }

        auto h_ctx = make_host_bf16(static_cast<std::size_t>(kH) * T, 0xE300ULL + T, 0.7F);
        inject_extremes(h_ctx, T);
        DeviceBuffer d_ctx(dev0, h_ctx.size() * 2U);
        h2d_sync(d_ctx.data(), h_ctx.data(), d_ctx.size());

        const std::size_t ws_bytes =
            context_kv_materialize_workspace_capacity_bytes(mat_spec, T, kLayers);
        CanaryDeviceBuffer d_ws(dev0, std::max<std::size_t>(ws_bytes, 256U));

        {
            std::vector<std::int32_t> h_cnt(num_seqs, width);
            if (num_seqs == 2 && width > 1) { h_cnt[1] = width - 1; }
            std::vector<std::int32_t> h_pos(T);
            std::vector<std::pair<int, int>> active_sp;
            for (int b = 0; b < num_seqs; ++b) {
                for (int i = 0; i < width; ++i) {
                    const int tok = b * width + i;
                    const int pos = (num_seqs == 2 && b == 0 && i == 1 && width > 2)
                                        ? -1
                                        : (i + b * 19 + 5);
                    h_pos[tok] = pos;
                    if (i < h_cnt[b]) { active_sp.push_back({b, pos}); }
                }
            }

            DeviceBuffer d_pos(dev0, h_pos.size() * 4U);
            DeviceBuffer d_cnt(dev0, h_cnt.size() * 4U);
            h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
            h2d_sync(d_cnt.data(), h_cnt.data(), d_cnt.size());

            memset_sync(arena_ref.span().data, 0xA5, arena_ref.payload_bytes);
            memset_sync(arena_got.span().data, 0xA5, arena_got.payload_bytes);

            Tensor t_ctx2(d_ctx.span(), DType::BF16, {kH, T});
            Tensor t_pos2(d_pos.span(), DType::I32, {width, num_seqs});
            Tensor t_cnt1(d_cnt.span(), DType::I32, {num_seqs});
            Tensor tk(d_k_tmp.span().subspan(0, static_cast<std::size_t>(kKvRows) * T * 2U),
                      DType::BF16, {kKvRows, T});
            Tensor tv(d_v_tmp.span().subspan(0, static_cast<std::size_t>(kKvRows) * T * 2U),
                      DType::BF16, {kKvRows, T});
            WorkspaceArena lin_ws(d_lin_ws.span());
            for (int l = 0; l < kLayers; ++l) {
                auto sc = lin_ws.scope();
                ops::linear(t_ctx2, sl[l].wk, tk, ActivationPolicy::A16Only, lin_ws, exec);
                ops::linear(t_ctx2, sl[l].wv, tv, ActivationPolicy::A16Only, lin_ws, exec);
                Tensor k4 = tk.view({kD, kHkv, width, num_seqs});
                Tensor v4 = tv.view({kD, kHkv, width, num_seqs});
                ops::rmsnorm_rope(t_pos2, sl[l].t_knorm, kEps, rspec, k4, exec, false);
                ops::kv_cache_append_cyclic_prefix(
                    k4, v4, t_pos2, t_cnt1, KvPrefixEnvelope{0U, static_cast<std::uint32_t>(width)},
                    state_ref, kf, vf, static_cast<std::uint32_t>(l), kCap, kPcap, exec, true);
            }

            Tensor t_ctx3(d_ctx.span(), DType::BF16, {kH, width, num_seqs});
            WorkspaceArena mat_ws(d_ws.span());
            capture_and_replay_graph(stream, [&]() {
                context_kv_materialize(t_ctx3, t_pos2, t_cnt1,
                                       KvPrefixEnvelope{0U, static_cast<std::uint32_t>(width)},
                                       mat_layers, mat_spec, mat_ws, exec);
            });
            CHECK(arena_got.verify_guards());
            CHECK(d_ws.verify_guards());

            std::vector<std::uint8_t> h_ref(arena_ref.payload_bytes),
                h_got(arena_got.payload_bytes);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), arena_ref.span().data, h_ref.size(),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got.data(), arena_got.span().data, h_got.size(),
                                  cudaMemcpyDeviceToHost));
            compare_arenas(h_ref, h_got, num_seqs, active_sp);
        }

        {
            std::vector<std::int32_t> h_cu =
                (num_seqs == 2) ? std::vector<std::int32_t>{0, width - 1, T}
                                : std::vector<std::int32_t>{0, T};
            std::vector<std::int32_t> h_pos(T);
            std::vector<std::pair<int, int>> active_sp;
            for (int s = 0; s < num_seqs; ++s) {
                for (int tok = h_cu[s]; tok < h_cu[s + 1]; ++tok) {
                    const int pos = (tok - h_cu[s]) + s * 23 + 7;
                    h_pos[tok]    = pos;
                    active_sp.push_back({s, pos});
                }
            }
            DeviceBuffer d_cu(dev0, h_cu.size() * 4U);
            DeviceBuffer d_pos(dev0, h_pos.size() * 4U);
            h2d_sync(d_cu.data(), h_cu.data(), d_cu.size());
            h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());

            memset_sync(arena_ref.span().data, 0xA5, arena_ref.payload_bytes);
            memset_sync(arena_got.span().data, 0xA5, arena_got.payload_bytes);

            Tensor t_ctx2(d_ctx.span(), DType::BF16, {kH, T});
            RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {num_seqs + 1}), {},
                               Tensor(d_pos.span(), DType::I32, {T}), num_seqs, T,
                               (num_seqs == 2) ? std::max(width - 1, T - (width - 1)) : T};
            Tensor tk(d_k_tmp.span().subspan(0, static_cast<std::size_t>(kKvRows) * T * 2U),
                      DType::BF16, {kKvRows, T});
            Tensor tv(d_v_tmp.span().subspan(0, static_cast<std::size_t>(kKvRows) * T * 2U),
                      DType::BF16, {kKvRows, T});
            WorkspaceArena lin_ws(d_lin_ws.span());
            for (int l = 0; l < kLayers; ++l) {
                auto sc = lin_ws.scope();
                ops::linear(t_ctx2, sl[l].wk, tk, ActivationPolicy::A16Only, lin_ws, exec);
                ops::linear(t_ctx2, sl[l].wv, tv, ActivationPolicy::A16Only, lin_ws, exec);
                Tensor k3 = tk.view({kD, kHkv, T});
                Tensor v3 = tv.view({kD, kHkv, T});
                ops::rmsnorm_rope(rb.positions, sl[l].t_knorm, kEps, rspec, k3, exec, false);
                ops::kv_cache_append_cyclic(k3, v3, rb, state_ref, kf, vf,
                                            static_cast<std::uint32_t>(l), kCap, kPcap, exec, true);
            }

            WorkspaceArena mat_ws(d_ws.span());
            context_kv_materialize(t_ctx2, rb, mat_layers, mat_spec, mat_ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(arena_got.verify_guards());
            CHECK(d_ws.verify_guards());

            std::vector<std::uint8_t> h_ref(arena_ref.payload_bytes),
                h_got(arena_got.payload_bytes);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), arena_ref.span().data, h_ref.size(),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got.data(), arena_got.span().data, h_got.size(),
                                  cudaMemcpyDeviceToHost));
            compare_arenas(h_ref, h_got, num_seqs, active_sp);

            if (T == 3) {
                memset_sync(arena_got.span().data, 0xA5, arena_got.payload_bytes);
                WorkspaceArena empty_ws{};
                context_kv_materialize(t_ctx2, rb, mat_layers, mat_spec, empty_ws, exec);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h_got.data(), arena_got.span().data, h_got.size(),
                                      cudaMemcpyDeviceToHost));
                compare_arenas(h_ref, h_got, num_seqs, active_sp);

                auto bad_layers                        = mat_layers;
                bad_layers[0].key_weight.prepared.storage_tag = 0x12345678U;
                CHECK_THROWS_AS(
                    context_kv_materialize(t_ctx2, rb, bad_layers, mat_spec, mat_ws, exec),
                    std::invalid_argument);
            }
        }
    }
}

TEST_CASE("v100 regression: prefill32 QSA indexer N=128 unified scan, splits, ragged, weighted, and fallback") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int sms     = dev.multiprocessor_count();

    constexpr int kD          = 128;
    constexpr int kHI         = 4;
    constexpr int kBlockToks  = 4;
    constexpr int kTopK       = 512;
    constexpr int kBpp        = 16;
    constexpr int kPageTokens = 64;

    struct OwnedTrack {
        DeviceBuffer arena;
        DeviceBuffer pt_buf;
        PagedKvTrackView track{};
        std::size_t page_bytes = 0;
        std::vector<std::uint64_t> phys_offs;
    };

    auto make_track = [&](int num_rows, int max_pages) {
        const std::size_t page_bytes = align256(static_cast<std::size_t>(kBpp) * kD * 2U);
        const int total_pages        = num_rows * max_pages;
        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(total_pages) * page_bytes);
        test_poison::poison_bf16_qnan(arena, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> perm(total_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = 0; i < total_pages; ++i) {
            const int j = (i * 37 + 13) % total_pages;
            std::swap(perm[i], perm[j]);
        }
        std::vector<std::int32_t> h_pt(total_pages);
        std::vector<std::uint64_t> phys_offs(total_pages);
        for (int i = 0; i < total_pages; ++i) {
            const std::uint64_t off = static_cast<std::uint64_t>(perm[i]) * page_bytes;
            phys_offs[i]            = off;
            h_pt[i]                 = static_cast<std::int32_t>(off >> 8);
        }
        DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * sizeof(std::int32_t));
        h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.size());

        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_buf.span(), DType::I32, {max_pages, num_rows});
        tr.block_tokens      = kPageTokens;
        tr.max_pages_per_seq = static_cast<std::uint32_t>(max_pages);
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = 1;
        tr.planes[0] = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, kD, 1, 1, 1};
        return OwnedTrack{std::move(arena), std::move(pt_buf), tr, page_bytes, std::move(phys_offs)};
    };

    auto upload_keys = [&](OwnedTrack& tr, int row, const std::vector<std::uint16_t>& keys_bf16) {
        const std::size_t n_blocks = keys_bf16.size() / kD;
        const std::size_t n_pages  = (n_blocks + kBpp - 1U) / kBpp;
        std::vector<std::uint16_t> page_buf(static_cast<std::size_t>(kBpp) * kD, 0U);
        for (std::size_t p = 0; p < n_pages; ++p) {
            std::fill(page_buf.begin(), page_buf.end(), 0U);
            const std::size_t cnt = std::min<std::size_t>(kBpp, n_blocks - p * kBpp);
            std::copy_n(keys_bf16.data() + p * kBpp * kD, cnt * kD, page_buf.data());
            const std::uint64_t off =
                tr.phys_offs[static_cast<std::size_t>(row) * tr.track.max_pages_per_seq + p];
            h2d_sync(reinterpret_cast<std::uint8_t*>(tr.arena.data()) + off, page_buf.data(),
                     page_buf.size() * 2U);
        }
    };

    auto to_f64 = [](const std::vector<std::uint16_t>& bf16) {
        std::vector<double> out(bf16.size());
        for (std::size_t i = 0; i < bf16.size(); ++i) { out[i] = bf16_bits_to_float(bf16[i]); }
        return out;
    };

    auto verify_query = [&](const char* tag, int q_idx, const std::vector<std::int32_t>& got_ids,
                            int got_cnt, std::span<const std::uint16_t> q_bf16,
                            std::span<const double> w_f64, std::span<const double> k_f64,
                            int pos, SparseBlockIndexerGeometry geom, bool exact_set = false) {
        CAPTURE(tag);
        CAPTURE(q_idx);
        CAPTURE(pos);
        std::vector<std::int32_t> ref_ids;
        std::int32_t ref_cnt = 0;
        reference_sparse_block_indexer_f64(q_bf16, w_f64, k_f64, pos, geom, ref_ids, ref_cnt);
        REQUIRE(got_cnt == ref_cnt);
        const int vis = (pos >= 0) ? ((pos + 1) / geom.block_tokens) : 0;
        if (vis <= geom.top_k) {
            for (int i = 0; i < ref_cnt; ++i) { CHECK(got_ids[i] == i); }
            return;
        }
        std::set<std::int32_t> sg(got_ids.begin(), got_ids.begin() + got_cnt);
        std::set<std::int32_t> sr(ref_ids.begin(), ref_ids.begin() + ref_cnt);
        REQUIRE(static_cast<int>(sg.size()) == got_cnt);
        for (auto id : sg) { CHECK((id >= 0 && id < vis)); }
        int overlap = 0;
        for (auto id : sg) {
            if (sr.count(id)) { ++overlap; }
        }
        CHECK(overlap >= ref_cnt - (exact_set ? 0 : 2));
    };

    const SparseBlockIndexerGeometry geom_u{
        .head_dim = kD, .index_heads = kHI, .block_tokens = kBlockToks, .top_k = kTopK, .weighted = false};

    {
        constexpr int B = 2, T = 37, C = 840;
        auto tr       = make_track(B, (C + kBpp - 1) / kBpp);
        auto h_k0     = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD101ULL, 0.5F);
        auto h_k1     = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD102ULL, 0.5F);
        auto k0_f64   = to_f64(h_k0);
        auto k1_f64   = to_f64(h_k1);
        upload_keys(tr, 0, h_k0);
        upload_keys(tr, 1, h_k1);

        auto h_q = make_host_bf16(static_cast<std::size_t>(B) * T * kHI * kD, 0xD103ULL, 0.5F);
        std::vector<std::int32_t> h_pos(B * T);
        for (int t = 0; t < T; ++t) {
            h_pos[0 * T + t] = (496 + t * 8) * kBlockToks - 1;
            h_pos[1 * T + t] = (600 + t * 6) * kBlockToks - 1;
        }
        const std::vector<std::int32_t> h_vcols{35, 33};
        const std::vector<std::int32_t> h_trow{0, 1};

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_vc(dev.device_id(), h_vcols.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), h_trow.size() * 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_vc.data(), h_vcols.data(), d_vc.size());
        h2d_sync(d_tr.data(), h_trow.data(), d_tr.size());

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(B) * T * kTopK * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(B) * T * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom_u, B, 1, T, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, T, B}),
                                 Tensor(d_cnt.span(), DType::I32, {T, B})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, T, B}), Tensor{}, tr.track, 0,
                             Tensor(d_pos.span(), DType::I32, {T, B}),
                             Tensor(d_vc.span(), DType::I32, {B}),
                             Tensor(d_tr.span(), DType::I32, {B}), geom_u, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_ids.verify_guards());
        CHECK(d_cnt.verify_guards());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(B) * T * kTopK);
        std::vector<std::int32_t> got_cnt(B * T);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            const auto& kf = (b == 0) ? k0_f64 : k1_f64;
            for (int t = 0; t < T; ++t) {
                const int q   = b * T + t;
                const int pos = (t < h_vcols[b]) ? h_pos[q] : -1;
                std::vector<std::int32_t> row(got_ids.begin() + static_cast<std::size_t>(q) * kTopK,
                                              got_ids.begin() + static_cast<std::size_t>(q + 1) * kTopK);
                verify_query("sub1_short", q, row, got_cnt[q],
                             std::span<const std::uint16_t>(h_q).subspan(
                                 static_cast<std::size_t>(q) * kHI * kD, kHI * kD),
                             {}, kf, pos, geom_u);
            }
        }
    }

    {
        constexpr int T = 73, C = 3200;
        auto tr     = make_track(1, C / kBpp);
        auto h_k    = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD201ULL, 0.5F);
        auto k_f64  = to_f64(h_k);
        upload_keys(tr, 0, h_k);

        auto h_q = make_host_bf16(static_cast<std::size_t>(T) * kHI * kD, 0xD202ULL, 0.5F);
        std::vector<std::int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) {
            const int vis = (t < 10) ? (100 + t * 10) : (2600 + t * 8);
            h_pos[t]      = vis * kBlockToks - 1;
        }
        const std::int32_t h_trow = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), &h_trow, 4U);

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * kTopK * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(T) * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom_u, 1, 1, T, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, T, 1}),
                                 Tensor(d_cnt.span(), DType::I32, {T, 1})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, T, 1}), Tensor{}, tr.track, 0,
                             Tensor(d_pos.span(), DType::I32, {T, 1}), Tensor{},
                             Tensor(d_tr.span(), DType::I32, {1}), geom_u, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_ids.verify_guards());
        CHECK(d_cnt.verify_guards());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * kTopK);
        std::vector<std::int32_t> got_cnt(T);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            std::vector<std::int32_t> row(got_ids.begin() + static_cast<std::size_t>(t) * kTopK,
                                          got_ids.begin() + static_cast<std::size_t>(t + 1) * kTopK);
            verify_query("sub2_long_splits", t, row, got_cnt[t],
                         std::span<const std::uint16_t>(h_q).subspan(
                             static_cast<std::size_t>(t) * kHI * kD, kHI * kD),
                         {}, k_f64, h_pos[t], geom_u);
        }
    }

    {
        constexpr int T = 5157, C = 2688;
        auto tr    = make_track(1, C / kBpp);
        auto h_k   = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD301ULL, 0.5F);
        auto k_f64 = to_f64(h_k);
        upload_keys(tr, 0, h_k);

        auto h_q = make_host_bf16(static_cast<std::size_t>(T) * kHI * kD, 0xD302ULL, 0.5F);
        std::vector<std::int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) { h_pos[t] = (1280 + (t / 4)) * kBlockToks - 1; }
        const std::int32_t h_trow = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), &h_trow, 4U);

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * kTopK * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(T) * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom_u, 1, 1, T, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, T, 1}),
                                 Tensor(d_cnt.span(), DType::I32, {T, 1})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, T, 1}), Tensor{}, tr.track, 0,
                             Tensor(d_pos.span(), DType::I32, {T, 1}), Tensor{},
                             Tensor(d_tr.span(), DType::I32, {1}), geom_u, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_ids.verify_guards());
        CHECK(d_cnt.verify_guards());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * kTopK);
        std::vector<std::int32_t> got_cnt(T);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int s = 0; s < 16; ++s) {
            const int t = (s * (T - 1)) / 15;
            std::vector<std::int32_t> row(got_ids.begin() + static_cast<std::size_t>(t) * kTopK,
                                          got_ids.begin() + static_cast<std::size_t>(t + 1) * kTopK);
            verify_query("sub3_long_s1", t, row, got_cnt[t],
                         std::span<const std::uint16_t>(h_q).subspan(
                             static_cast<std::size_t>(t) * kHI * kD, kHI * kD),
                         {}, k_f64, h_pos[t], geom_u);
        }
    }

    {
        constexpr int S = 3, Q = 109, C = 1600;
        const std::vector<std::int32_t> h_cu{0, 35, 72, Q};
        const std::vector<std::int32_t> h_trow{0, 1, 2};
        auto tr = make_track(S, C / kBpp);
        std::vector<std::vector<double>> ks_f64(S);
        for (int s = 0; s < S; ++s) {
            auto hk   = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD400ULL + s, 0.5F);
            ks_f64[s] = to_f64(hk);
            upload_keys(tr, s, hk);
        }
        auto h_q = make_host_bf16(static_cast<std::size_t>(Q) * kHI * kD, 0xD410ULL, 0.5F);
        std::vector<std::int32_t> h_pos(Q);
        for (int s = 0; s < S; ++s) {
            for (int q = h_cu[s]; q < h_cu[s + 1]; ++q) {
                const int off = q - h_cu[s];
                const int vis = (s == 0) ? (640 + off * 4)
                                         : (s == 1 ? (1400 + off * 4) : (480 + off * 20));
                h_pos[q]      = vis * kBlockToks - 1;
            }
        }

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_cu(dev.device_id(), h_cu.size() * 4U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), h_trow.size() * 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_cu.data(), h_cu.data(), d_cu.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), h_trow.data(), d_tr.size());

        RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {S + 1}),
                           Tensor(d_tr.span(), DType::I32, {S}),
                           Tensor(d_pos.span(), DType::I32, {Q}), S, Q, 37};
        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(Q) * kTopK * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(Q) * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom_u, S, 1, 37, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, Q}),
                                 Tensor(d_cnt.span(), DType::I32, {Q})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, Q}), Tensor{}, tr.track, 0,
                             rb, geom_u, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(Q) * kTopK);
        std::vector<std::int32_t> got_cnt(Q);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int s = 0; s < S; ++s) {
            for (int q = h_cu[s]; q < h_cu[s + 1]; q += 5) {
                std::vector<std::int32_t> row(got_ids.begin() + static_cast<std::size_t>(q) * kTopK,
                                              got_ids.begin() + static_cast<std::size_t>(q + 1) * kTopK);
                verify_query("sub4_ragged", q, row, got_cnt[q],
                             std::span<const std::uint16_t>(h_q).subspan(
                                 static_cast<std::size_t>(q) * kHI * kD, kHI * kD),
                             {}, ks_f64[s], h_pos[q], geom_u);
            }
        }
    }

    for (const bool weighted : {false, true}) {
        for (const bool fp32_w : {false, true}) {
            if (!weighted && fp32_w) { continue; }
            CAPTURE(weighted);
            CAPTURE(fp32_w);
            SparseBlockIndexerGeometry geom = geom_u;
            geom.weighted                   = weighted;

            constexpr int T = 37, C = 1600;
            auto tr  = make_track(1, C / kBpp);
            auto h_k = make_host_bf16(static_cast<std::size_t>(C) * kD, 0xD501ULL, 0.5F);
            h_k[static_cast<std::size_t>(600) * kD + 3] = float_to_bf16_bits_rn(65536.0F);
            for (int d = 0; d < kD; ++d) {
                h_k[static_cast<std::size_t>(750) * kD + d] =
                    float_to_bf16_bits_rn((d & 1) ? 1.0e-5F : -1.0e-5F);
            }
            auto k_f64 = to_f64(h_k);
            upload_keys(tr, 0, h_k);

            auto h_q = make_host_bf16(static_cast<std::size_t>(T) * kHI * kD, 0xD502ULL, 0.5F);
            h_q[static_cast<std::size_t>(1) * kHI * kD + 5] = float_to_bf16_bits_rn(131072.0F);
            for (int i = 0; i < kHI * kD; ++i) {
                h_q[static_cast<std::size_t>(33) * kHI * kD + i] =
                    float_to_bf16_bits_rn((i & 1) ? 2.0e-5F : 1.0e-5F);
            }

            std::vector<float> h_wf32(static_cast<std::size_t>(T) * kHI);
            std::vector<std::uint16_t> h_wbf16(static_cast<std::size_t>(T) * kHI);
            std::vector<double> h_wf64(static_cast<std::size_t>(T) * kHI);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < kHI; ++h) {
                    const float w = ((t + h) % 3 == 0) ? -0.75F : (0.5F + 0.25F * h);
                    h_wf32[static_cast<std::size_t>(t) * kHI + h]  = w;
                    h_wbf16[static_cast<std::size_t>(t) * kHI + h] = float_to_bf16_bits_rn(w);
                    h_wf64[static_cast<std::size_t>(t) * kHI + h] =
                        fp32_w ? static_cast<double>(w)
                               : static_cast<double>(bf16_bits_to_float(
                                     h_wbf16[static_cast<std::size_t>(t) * kHI + h]));
                }
            }

            std::vector<std::int32_t> h_pos(T, C * kBlockToks - 1);
            const std::int32_t h_trow = 0;

            DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
            DeviceBuffer d_w(dev.device_id(), fp32_w ? h_wf32.size() * 4U : h_wbf16.size() * 2U);
            DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
            DeviceBuffer d_tr(dev.device_id(), 4U);
            h2d_sync(d_q.data(), h_q.data(), d_q.size());
            if (fp32_w) { h2d_sync(d_w.data(), h_wf32.data(), d_w.size()); }
            else { h2d_sync(d_w.data(), h_wbf16.data(), d_w.size()); }
            h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
            h2d_sync(d_tr.data(), &h_trow, 4U);

            Tensor w_t = weighted ? Tensor(d_w.span(), fp32_w ? DType::FP32 : DType::BF16,
                                           {kHI, T, 1})
                                  : Tensor{};
            CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * kTopK * 4U);
            CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(T) * 4U);
            const std::size_t ws_b =
                sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, T, sms);
            CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            test_poison::poison_u8_ff(d_ws.span(), stream);

            SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, T, 1}),
                                     Tensor(d_cnt.span(), DType::I32, {T, 1})};
            WorkspaceArena ws(d_ws.span());
            sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, T, 1}), w_t, tr.track, 0,
                                 Tensor(d_pos.span(), DType::I32, {T, 1}), Tensor{},
                                 Tensor(d_tr.span(), DType::I32, {1}), geom, ws, sel, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(d_ws.verify_guards());

            std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * kTopK);
            std::vector<std::int32_t> got_cnt(T);
            CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                                  cudaMemcpyDeviceToHost));
            for (const int t : {0, 1, 15, 31, 32, 33, 36}) {
                std::vector<std::int32_t> row(got_ids.begin() + static_cast<std::size_t>(t) * kTopK,
                                              got_ids.begin() + static_cast<std::size_t>(t + 1) * kTopK);
                const auto w_span =
                    weighted ? std::span<const double>(h_wf64).subspan(
                                   static_cast<std::size_t>(t) * kHI, kHI)
                             : std::span<const double>{};
                verify_query("sub5_wgt_fb", t, row, got_cnt[t],
                             std::span<const std::uint16_t>(h_q).subspan(
                                 static_cast<std::size_t>(t) * kHI * kD, kHI * kD),
                             w_span, k_f64, h_pos[t], geom, (t == 1 || t == 33));
            }
        }
    }

    {
        constexpr int T = 37, C = 1200;
        auto tr = make_track(1, (C + kBpp - 1) / kBpp);
        std::vector<std::uint16_t> h_k(static_cast<std::size_t>(C) * kD,
                                       float_to_bf16_bits_rn(0.25F));
        upload_keys(tr, 0, h_k);
        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(T) * kHI * kD,
                                       float_to_bf16_bits_rn(0.5F));
        std::vector<std::int32_t> h_pos(T, C * kBlockToks - 1);
        const std::int32_t h_trow = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), &h_trow, 4U);

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(T) * kTopK * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(T) * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom_u, 1, 1, T, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {kTopK, T, 1}),
                                 Tensor(d_cnt.span(), DType::I32, {T, 1})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, T, 1}), Tensor{}, tr.track, 0,
                             Tensor(d_pos.span(), DType::I32, {T, 1}), Tensor{},
                             Tensor(d_tr.span(), DType::I32, {1}), geom_u, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T) * kTopK);
        std::vector<std::int32_t> got_cnt(T);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (const int t : {0, 17, 36}) {
            REQUIRE(got_cnt[t] == kTopK);
            std::set<std::int32_t> sg(got_ids.begin() + static_cast<std::size_t>(t) * kTopK,
                                      got_ids.begin() + static_cast<std::size_t>(t + 1) * kTopK);
            REQUIRE(static_cast<int>(sg.size()) == kTopK);
            CHECK(*sg.begin() == 0);
            CHECK(*sg.rbegin() == kTopK - 1);
        }
    }
}

TEST_CASE("v100 regression: context_swa handles 2-byte misaligned BF16 subspans without faulting") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto run_misaligned = [&](bool cyclic, bool misalign_io, bool misalign_arena,
                              std::int64_t src_off, bool v_is_f16, int G, int T, int B,
                              int valid_override) {
        CAPTURE(cyclic);
        CAPTURE(misalign_io);
        CAPTURE(misalign_arena);
        CAPTURE(src_off);
        CAPTURE(v_is_f16);
        CAPTURE(G);
        CAPTURE(T);
        CAPTURE(B);
        CAPTURE(valid_override);

        const AttentionHeadGeometry g{128, G * 2, 2};
        const int L                = 96;
        const int D                = g.head_dim;
        const std::size_t q_per_b  = static_cast<std::size_t>(D) * g.query_heads * T;
        const std::size_t kv_per_b = static_cast<std::size_t>(D) * g.kv_heads * T;
        const std::size_t q_el     = q_per_b * static_cast<std::size_t>(B);
        const std::size_t kv_el    = kv_per_b * static_cast<std::size_t>(B);
        const std::uint32_t bt     = 64;
        const std::uint32_t mp     = 2;
        const std::size_t pel      = static_cast<std::size_t>(g.kv_heads) * bt * D;
        const std::size_t pbytes   = align256(pel * 2U);
        const std::size_t fbytes   = align256(static_cast<std::size_t>(g.kv_heads) * L * D * 2U);
        const std::size_t io_off   = misalign_io ? 2U : 0U;
        const std::size_t kv_off   = misalign_arena ? 2U : 0U;
        const std::size_t rec_pad  = static_cast<std::size_t>(src_off);

        std::vector<std::uint16_t> hq(q_el), hqk(kv_el), hqv(kv_el);
        for (std::size_t i = 0; i < q_el; ++i) {
            hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 0xF101ULL + G, -0.7F, 0.7F));
        }
        for (std::size_t i = 0; i < kv_el; ++i) {
            hqk[i] = float_to_bf16_bits_rn(uniform_f32(i, 0xF102ULL + G, -0.7F, 0.7F));
            hqv[i] = float_to_bf16_bits_rn(uniform_f32(i, 0xF103ULL + G, -0.7F, 0.7F));
        }

        std::vector<std::uint16_t> log_k(static_cast<std::size_t>(L) * g.kv_heads * D);
        std::vector<std::uint16_t> log_v(static_cast<std::size_t>(L) * g.kv_heads * D);
        std::vector<std::uint16_t> rk(static_cast<std::size_t>(g.kv_heads) * L * D);
        std::vector<std::uint16_t> rv(static_cast<std::size_t>(g.kv_heads) * L * D);
        const std::size_t arena_payload = (cyclic ? (fbytes * 2U) : (mp * pbytes * 2U)) + rec_pad;
        std::vector<std::uint8_t> arena(arena_payload + kv_off + 16U, 0U);
        std::uint8_t* a_dst = arena.data() + kv_off + rec_pad;

        for (int pos = 0; pos < L; ++pos) {
            for (int h = 0; h < g.kv_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    const std::uint64_t id =
                        (static_cast<std::uint64_t>(pos) * g.kv_heads + h) * D + d;
                    const std::uint16_t kb =
                        float_to_bf16_bits_rn(uniform_f32(id, 0xF104ULL + G, -0.6F, 0.6F));
                    const float vf         = uniform_f32(id, 0xF105ULL + G, -0.6F, 0.6F);
                    const std::uint16_t vb =
                        v_is_f16 ? detail::float_to_fp16_bits_rn(vf) : float_to_bf16_bits_rn(vf);
                    log_k[id]                                           = kb;
                    log_v[id]                                           = vb;
                    rk[(static_cast<std::size_t>(h) * L + pos) * D + d] = kb;
                    rv[(static_cast<std::size_t>(h) * L + pos) * D + d] = vb;
                    if (!cyclic) {
                        const std::size_t lp  = static_cast<std::size_t>(pos) / bt;
                        const std::size_t tip = static_cast<std::size_t>(pos) % bt;
                        auto* kp = reinterpret_cast<std::uint16_t*>(a_dst + lp * pbytes * 2U);
                        auto* vp =
                            reinterpret_cast<std::uint16_t*>(a_dst + lp * pbytes * 2U + pbytes);
                        kp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = kb;
                        vp[(static_cast<std::size_t>(h) * bt + tip) * D + d] = vb;
                    }
                }
            }
        }
        if (cyclic) {
            std::memcpy(a_dst, rk.data(), rk.size() * 2U);
            std::memcpy(a_dst + fbytes, rv.data(), rv.size() * 2U);
        }

        DeviceBuffer d_arena_raw(dev.device_id(), arena.size());
        h2d_sync(d_arena_raw.data(), arena.data(), arena.size());
        auto d_arena = d_arena_raw.span().subspan(kv_off, arena_payload);

        DeviceBuffer dq_raw(dev.device_id(), q_el * 2U + 16U);
        DeviceBuffer dqk_raw(dev.device_id(), kv_el * 2U + 16U);
        DeviceBuffer dqv_raw(dev.device_id(), kv_el * 2U + 16U);
        DeviceBuffer dout_raw(dev.device_id(), q_el * 2U + 16U);
        auto dq_span   = dq_raw.span().subspan(io_off, q_el * 2U);
        auto dqk_span  = dqk_raw.span().subspan(io_off, kv_el * 2U);
        auto dqv_span  = dqv_raw.span().subspan(io_off, kv_el * 2U);
        auto dout_span = dout_raw.span().subspan(io_off, q_el * 2U);
        h2d_sync(dq_span.data, hq.data(), q_el * 2U);
        h2d_sync(dqk_span.data, hqk.data(), kv_el * 2U);
        h2d_sync(dqv_span.data, hqv.data(), kv_el * 2U);
        test_poison::poison_bf16_qnan(dout_span, stream);

        const int valid_v = (valid_override >= 0) ? valid_override : T;
        std::vector<std::int32_t> h_len(B, L), h_val(B, valid_v), h_tbl(B, 0);
        std::vector<std::int64_t> h_off(B, src_off);
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(T) * B);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) { h_pos[static_cast<std::size_t>(b) * T + t] = L + t; }
        }
        DeviceBuffer d_len(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_val(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_tbl(dev.device_id(), static_cast<std::size_t>(B) * 4U),
            d_off(dev.device_id(), static_cast<std::size_t>(B) * 8U),
            d_pos(dev.device_id(), h_pos.size() * 4U);
        h2d_sync(d_len.data(), h_len.data(), d_len.size());
        h2d_sync(d_val.data(), h_val.data(), d_val.size());
        h2d_sync(d_tbl.data(), h_tbl.data(), d_tbl.size());
        h2d_sync(d_off.data(), h_off.data(), d_off.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());

        Tensor tq(dq_span, DType::BF16, {D, g.query_heads, T, B});
        Tensor tqk(dqk_span, DType::BF16, {D, g.kv_heads, T, B});
        Tensor tqv(dqv_span, DType::BF16, {D, g.kv_heads, T, B});
        Tensor tout(dout_span, DType::BF16, {D, g.query_heads, T, B});
        Tensor tlen(d_len.span(), DType::I32, {B});
        Tensor tval(d_val.span(), DType::I32, {B});
        Tensor ttbl(d_tbl.span(), DType::I32, {B});
        Tensor toff(d_off.span(), DType::I64, {B});
        Tensor tpos(d_pos.span(), DType::I32, {T, B});

        std::vector<double> ref_out;
        if (cyclic) {
            const DType v_dt = v_is_f16 ? DType::FP16 : DType::BF16;
            CyclicKvRingView ring{
                .state           = StateImageBatchView{d_arena, toff, toff, fbytes * 2U, B},
                .k_field         = StateFieldSlice{0, fbytes, rk.size() * 2U, DType::BF16, 1},
                .v_field         = StateFieldSlice{fbytes, fbytes, rv.size() * 2U, v_dt, 1},
                .layer_idx       = 0,
                .capacity        = static_cast<std::uint32_t>(L),
                .padded_capacity = static_cast<std::uint32_t>(L),
            };
            const std::size_t ws_b = cyclic_sliding_window_attention_workspace_capacity_bytes(
                g, static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, B, T, T,
                dev.multiprocessor_count());
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            WorkspaceArena ws(d_ws.span());
            cyclic_sliding_window_attention(
                tq, tqk, tqv, CyclicWindowAnchor::from_positions(tpos), tval, g,
                static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, ring, ws, tout, exec);
            reference_cyclic_swa_sequence_f64(
                std::span<const std::uint16_t>(hq.data(), q_per_b),
                std::span<const std::uint16_t>(hqk.data(), kv_per_b),
                std::span<const std::uint16_t>(hqv.data(), kv_per_b), T, valid_v,
                std::span<const std::int32_t>(h_pos.data(), static_cast<std::size_t>(T)), L,
                static_cast<std::uint32_t>(L), CyclicWindowMode::Symmetric, rk, rv, v_is_f16,
                static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L), g, {}, ref_out,
                nullptr);
        } else {
            const DType v_dt = v_is_f16 ? DType::FP16 : DType::BF16;
            std::vector<std::int32_t> h_pt = {0, static_cast<std::int32_t>((pbytes * 2U) >> 8)};
            DeviceBuffer d_pt(dev.device_id(), h_pt.size() * 4U);
            h2d_sync(d_pt.data(), h_pt.data(), d_pt.size());
            PagedKvTrackView track{};
            track.arena_base        = d_arena;
            track.page_table        = Tensor(d_pt.span(), DType::I32, {static_cast<int>(mp), 1});
            track.residency         = context::TrackResidency::DeviceResident;
            track.block_tokens      = bt;
            track.max_pages_per_seq = mp;
            track.record_bytes      = pbytes * 2U;
            track.num_planes        = 2;
            track.planes[0] = {0, pbytes, DType::BF16, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(g.kv_heads),
                               1, 1};
            track.planes[1] = {pbytes, pbytes, v_dt, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(g.kv_heads),
                               1, 1};
            const std::size_t ws_b = context_query_attention_workspace_capacity_bytes(
                g, B, T, T, dev.multiprocessor_count());
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
            WorkspaceArena ws(d_ws.span());
            context_query_attention(tq, tqk, tqv, tlen, tval, ttbl, g, track, 0, ws, tout, exec, {},
                                    true);
            reference_context_query_sequence_f64(
                std::span<const std::uint16_t>(hq.data(), q_per_b),
                std::span<const std::uint16_t>(hqk.data(), kv_per_b),
                std::span<const std::uint16_t>(hqv.data(), kv_per_b), T, valid_v, log_k, log_v,
                v_is_f16, L, g, true, {}, ref_out);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint16_t> got(q_per_b);
        CUDA_CHECK(cudaMemcpy(got.data(), dout_span.data, q_per_b * 2U, cudaMemcpyDeviceToHost));
        if (valid_v == 0) {
            CHECK(std::all_of(got.begin(), got.end(), [](std::uint16_t x) { return x == 0U; }));
        } else {
            const auto err = compare_bf16_vs_f64(got, ref_out);
            CHECK(err.max_abs < 8e-3);
            CHECK(err.rel_l2 < 4e-3);
        }
    };

    run_misaligned(false, true, false, 0, false, 4, 4, 1, -1);
    run_misaligned(false, true, true, 0, false, 8, 4, 40, -1);
    run_misaligned(false, true, false, 0, false, 4, 4, 1, 0);
    run_misaligned(true, true, false, 0, false, 4, 4, 1, -1);
    run_misaligned(true, true, true, 0, false, 4, 16, 40, -1);
    run_misaligned(true, true, false, 0, false, 4, 4, 1, 0);

    run_misaligned(false, false, true, 0, false, 4, 4, 1, -1);
    run_misaligned(false, false, true, 0, true, 8, 4, 40, -1);
    run_misaligned(true, false, true, 0, false, 4, 4, 1, -1);
    run_misaligned(true, false, true, 0, true, 4, 16, 40, -1);

    run_misaligned(true, false, false, 2, false, 4, 4, 1, -1);
    run_misaligned(true, false, false, 2, true, 4, 4, 1, -1);
    run_misaligned(true, false, false, 2, false, 4, 16, 40, -1);
    run_misaligned(true, false, false, 2, true, 4, 16, 40, -1);
}

TEST_CASE("v100 regression: prefill32 QSA indexer preserves mixed-scale BF16 ordering") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int sms     = dev.multiprocessor_count();

    constexpr int kD         = 128;
    constexpr int kHI        = 4;
    constexpr int kBlockToks = 4;
    constexpr int kBpp       = 16;
    constexpr int kT         = 32;
    const SparseBlockIndexerGeometry geom{
        .head_dim = kD, .index_heads = kHI, .block_tokens = kBlockToks, .top_k = 1, .weighted = false};

    auto run_case = [&](const char* tag, float q_head, float q_tail, float k0_head, float k0_tail,
                        float k1_head, float k1_tail, int expected_id) {
        CAPTURE(tag);
        const std::size_t page_bytes = align256(static_cast<std::size_t>(kBpp) * kD * 2U);
        DeviceBuffer arena(dev.device_id(), page_bytes);
        std::vector<std::uint16_t> h_page(static_cast<std::size_t>(kBpp) * kD, 0U);
        for (int d = 0; d < 127; ++d) {
            h_page[0 * kD + d] = float_to_bf16_bits_rn(k0_head);
            h_page[1 * kD + d] = float_to_bf16_bits_rn(k1_head);
        }
        h_page[0 * kD + 127] = float_to_bf16_bits_rn(k0_tail);
        h_page[1 * kD + 127] = float_to_bf16_bits_rn(k1_tail);
        h2d_sync(arena.data(), h_page.data(), h_page.size() * 2U);

        std::int32_t h_pt = 0;
        DeviceBuffer d_pt(dev.device_id(), 4U);
        h2d_sync(d_pt.data(), &h_pt, 4U);
        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(d_pt.span(), DType::I32, {1, 1});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = 1;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = 1;
        tr.planes[0] = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, kD, 1, 1, 1};

        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(kT) * kHI * kD, 0U);
        for (int t = 0; t < kT; ++t) {
            const std::size_t base = static_cast<std::size_t>(t) * kHI * kD;
            for (int d = 0; d < 127; ++d) { h_q[base + d] = float_to_bf16_bits_rn(q_head); }
            h_q[base + 127] = float_to_bf16_bits_rn(q_tail);
        }
        std::vector<std::int32_t> h_pos(kT, 2 * kBlockToks - 1);
        std::int32_t h_trow = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), &h_trow, 4U);

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(kT) * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(kT) * 4U);
        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, kT, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {1, kT, 1}),
                                 Tensor(d_cnt.span(), DType::I32, {kT, 1})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, kT, 1}), Tensor{}, tr, 0,
                             Tensor(d_pos.span(), DType::I32, {kT, 1}), Tensor{},
                             Tensor(d_tr.span(), DType::I32, {1}), geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_ids.verify_guards());
        CHECK(d_cnt.verify_guards());

        std::vector<std::int32_t> got_ids(kT), got_cnt(kT);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int t = 0; t < kT; ++t) {
            REQUIRE(got_cnt[t] == 1);
            CHECK(got_ids[t] == expected_id);
        }
    };

    const float p26 = std::ldexp(1.0F, -26);
    const float p23 = std::ldexp(1.0F, -23);
    const float p40 = std::ldexp(1.0F, -40);
    const float p60 = std::ldexp(1.0F, 60);
    run_case("q128_k256_normal", 128.0F, 0.5F, 256.0F, 0.25F, 256.0F, 1.0F, 1);
    run_case("q32768_k2m26", 32768.0F, 0.0F, 0.0F, 1.0F, p26, 1.0F, 1);
    run_case("q2048_k2m26", 2048.0F, 0.0F, 0.0F, 1.0F, p26, 1.0F, 1);
    run_case("q2048_k2m23_tie_break", 2048.0F, 0.0F, p23, 1.0F, 1.25F * p23, 1.0F, 1);
    run_case("q1_k2m26", 1.0F, 0.0F, 0.0F, 1.0F, p26, 1.0F, 1);
    run_case("q1_k2m40_ftz", 1.0F, 0.0F, 0.0F, 1.0F, p40, 1.0F, 1);
    run_case("q2m26_k32768", p26, 1.0F, 0.0F, 1.0F, 32768.0F, 1.0F, 1);
    run_case("q2m40_k1_ftz", p40, 1.0F, -1.0F, 0.0F, 1.0F, 0.0F, 1);
    run_case("q2m23_k2048_sym", 1.25F * p23, 1.0F, -2048.0F, 1.0F, 2048.0F, 0.9296875F, 1);
    run_case("q2p60_k2p60_high_exp", p60, 0.0F, p60, 0.0F, 1.5F * p60, 0.0F, 1);
    run_case("q2m40_k2m40_low_exp", p40, 0.0F, p40, 0.0F, 1.5F * p40, 0.0F, 1);
    run_case("subnormal_boundary_rounding", 1.0F, 0.0F, std::ldexp(255.0F, -39), 1.0F,
             std::ldexp(1.0F, -31), 1.0F, 1);

    auto run_weighted_case = [&](const char* tag, float w0, float k0_val, float k1_val,
                                 int expected_id) {
        CAPTURE(tag);
        const SparseBlockIndexerGeometry geom_w{.head_dim     = kD,
                                                .index_heads  = kHI,
                                                .block_tokens = kBlockToks,
                                                .top_k        = 1,
                                                .weighted     = true};
        const std::size_t page_bytes = align256(static_cast<std::size_t>(kBpp) * kD * 2U);
        DeviceBuffer arena(dev.device_id(), page_bytes);
        std::vector<std::uint16_t> h_page(static_cast<std::size_t>(kBpp) * kD, 0U);
        h_page[0 * kD + 0] = float_to_bf16_bits_rn(k0_val);
        h_page[1 * kD + 0] = float_to_bf16_bits_rn(k1_val);
        h2d_sync(arena.data(), h_page.data(), h_page.size() * 2U);

        std::int32_t h_pt = 0;
        DeviceBuffer d_pt(dev.device_id(), 4U);
        h2d_sync(d_pt.data(), &h_pt, 4U);
        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(d_pt.span(), DType::I32, {1, 1});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = 1;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = 1;
        tr.planes[0] = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, kD, 1, 1, 1};

        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(kT) * kHI * kD, 0U);
        std::vector<float> h_w(static_cast<std::size_t>(kT) * kHI, 0.0F);
        for (int t = 0; t < kT; ++t) {
            h_q[static_cast<std::size_t>(t) * kHI * kD + 0] = float_to_bf16_bits_rn(1.0F);
            h_w[static_cast<std::size_t>(t) * kHI + 0]      = w0;
        }
        std::vector<std::int32_t> h_pos(kT, 2 * kBlockToks - 1);
        std::int32_t h_trow = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_w(dev.device_id(), h_w.size() * 4U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_tr(dev.device_id(), 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_w.data(), h_w.data(), d_w.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_tr.data(), &h_trow, 4U);

        CanaryDeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(kT) * 4U);
        CanaryDeviceBuffer d_cnt(dev.device_id(), static_cast<std::size_t>(kT) * 4U);
        const std::size_t ws_b =
            sparse_block_indexer_workspace_capacity_bytes(geom_w, 1, 1, kT, sms);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_b, 256U));
        test_poison::poison_u8_ff(d_ws.span(), stream);

        SparseBlockSelection sel{Tensor(d_ids.span(), DType::I32, {1, kT, 1}),
                                 Tensor(d_cnt.span(), DType::I32, {kT, 1})};
        WorkspaceArena ws(d_ws.span());
        sparse_block_indexer(Tensor(d_q.span(), DType::BF16, {kD, kHI, kT, 1}),
                             Tensor(d_w.span(), DType::FP32, {kHI, kT, 1}), tr, 0,
                             Tensor(d_pos.span(), DType::I32, {kT, 1}), Tensor{},
                             Tensor(d_tr.span(), DType::I32, {1}), geom_w, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(d_ws.verify_guards());
        CHECK(d_ids.verify_guards());
        CHECK(d_cnt.verify_guards());

        std::vector<std::int32_t> got_ids(kT), got_cnt(kT);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.span().data, got_ids.size() * 4U,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), d_cnt.span().data, got_cnt.size() * 4U,
                              cudaMemcpyDeviceToHost));
        for (int t = 0; t < kT; ++t) {
            REQUIRE(got_cnt[t] == 1);
            CHECK(got_ids[t] == expected_id);
        }
    };

    run_weighted_case("w_2p112", std::ldexp(1.0F, 112), 1.0F, 2.0F, 1);
    run_weighted_case("w_neg_2p112", -std::ldexp(1.0F, 112), 2.0F, 1.0F, 1);
    run_weighted_case("w_2m120", std::ldexp(1.0F, -120), 1.0F, 2.0F, 1);
    run_weighted_case("w_2m140_subnormal", std::ldexp(1.0F, -140), 1.0F, 2.0F, 1);
}

TEST_CASE("v100 regression: context_kv_materialize matches unfused RoPE at pos=1000000 with theta=1e7") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int dev0    = dev.device_id();

    constexpr int kH       = 256;
    constexpr int kHkv     = 2;
    constexpr int kD       = 128;
    constexpr int kKvRows  = kHkv * kD;
    constexpr int kT       = 8;
    constexpr int kCap     = 64;
    constexpr int kPcap    = 64;
    constexpr float kEps   = 1e-6F;
    constexpr float kTheta = 10000000.0F;

    auto wk   = make_test_weight(dev, QType::BF16, kKvRows, kH, 0xF201ULL, 0.25F, false);
    auto wv   = make_test_weight(dev, QType::BF16, kKvRows, kH, 0xF202ULL, 0.25F, false);
    auto h_nw = make_host_bf16(kD, 0xF203ULL, 0.5F);
    DeviceBuffer d_knorm(dev0, static_cast<std::size_t>(kD) * 2U);
    h2d_sync(d_knorm.data(), h_nw.data(), d_knorm.size());
    Tensor t_knorm(d_knorm.span(), DType::BF16, {kD});

    auto h_ctx = make_host_bf16(static_cast<std::size_t>(kH) * kT, 0xF204ULL, 0.6F);
    DeviceBuffer d_ctx(dev0, h_ctx.size() * 2U);
    h2d_sync(d_ctx.data(), h_ctx.data(), d_ctx.size());

    std::vector<std::int32_t> h_cu{0, kT};
    std::vector<std::int32_t> h_pos(kT);
    for (int t = 0; t < kT; ++t) { h_pos[t] = 1000000 + t; }
    DeviceBuffer d_cu(dev0, h_cu.size() * 4U);
    DeviceBuffer d_pos(dev0, h_pos.size() * 4U);
    h2d_sync(d_cu.data(), h_cu.data(), d_cu.size());
    h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());

    const std::size_t plane_bytes = static_cast<std::size_t>(kD) * kPcap * kHkv * 2ULL;
    const std::size_t layer_str   = align256(plane_bytes);
    const std::size_t img_bytes   = layer_str * 2U;
    std::int64_t h_off            = 0;
    DeviceBuffer d_off(dev0, 8U);
    h2d_sync(d_off.data(), &h_off, 8U);

    CanaryDeviceBuffer arena_ref(dev0, img_bytes);
    CanaryDeviceBuffer arena_got(dev0, img_bytes);
    StateImageBatchView state_ref{arena_ref.span(), Tensor(d_off.span(), DType::I64, {1}),
                                  Tensor(d_off.span(), DType::I64, {1}), img_bytes, 1};
    StateImageBatchView state_got{arena_got.span(), Tensor(d_off.span(), DType::I64, {1}),
                                  Tensor(d_off.span(), DType::I64, {1}), img_bytes, 1};
    StateFieldSlice kf{0, layer_str, plane_bytes, DType::BF16, 1};
    StateFieldSlice vf{layer_str, layer_str, plane_bytes, DType::BF16, 1};

    const RopeSpec rspec{.layout = RopeLayout::SplitHalf, .rotary_dim = kD, .theta = kTheta};
    const KvMaterializeSpec mat_spec{
        .hidden_size    = kH,
        .head_dim       = kD,
        .kv_heads       = kHkv,
        .epsilon        = kEps,
        .rope           = rspec,
        .unit_offset    = false,
        .store_v_as_f16 = false,
    };

    memset_sync(arena_ref.span().data, 0xA5, arena_ref.payload_bytes);
    Tensor t_ctx(d_ctx.span(), DType::BF16, {kH, kT});
    RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}), {},
                       Tensor(d_pos.span(), DType::I32, {kT}), 1, kT, kT};
    DeviceBuffer d_lin_ws(dev0, 4ULL << 20);
    DeviceBuffer d_k_tmp(dev0, static_cast<std::size_t>(kKvRows) * kT * 2U);
    DeviceBuffer d_v_tmp(dev0, static_cast<std::size_t>(kKvRows) * kT * 2U);
    Tensor tk(d_k_tmp.span(), DType::BF16, {kKvRows, kT});
    Tensor tv(d_v_tmp.span(), DType::BF16, {kKvRows, kT});
    WorkspaceArena lin_ws(d_lin_ws.span());
    ops::linear(t_ctx, wk.weight, tk, ActivationPolicy::A16Only, lin_ws, exec);
    ops::linear(t_ctx, wv.weight, tv, ActivationPolicy::A16Only, lin_ws, exec);
    Tensor k3 = tk.view({kD, kHkv, kT});
    Tensor v3 = tv.view({kD, kHkv, kT});
    ops::rmsnorm_rope(rb.positions, t_knorm, kEps, rspec, k3, exec, false);
    ops::kv_cache_append_cyclic(k3, v3, rb, state_ref, kf, vf, 0, kCap, kPcap, exec, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_ref(arena_ref.payload_bytes), h_got(arena_got.payload_bytes);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), arena_ref.span().data, h_ref.size(), cudaMemcpyDeviceToHost));

    const KvMaterializeLayer ly{wk.weight, wv.weight, t_knorm, state_got, kf, vf, 0, kCap, kPcap};
    const std::size_t ws_b = context_kv_materialize_workspace_capacity_bytes(mat_spec, kT, 1);
    CanaryDeviceBuffer d_ws(dev0, std::max<std::size_t>(ws_b, 256U));

    for (const bool use_ws : {true, false}) {
        CAPTURE(use_ws);
        memset_sync(arena_got.span().data, 0xA5, arena_got.payload_bytes);
        WorkspaceArena ws = use_ws ? WorkspaceArena(d_ws.span()) : WorkspaceArena{};
        context_kv_materialize(t_ctx, rb, std::span<const KvMaterializeLayer>(&ly, 1), mat_spec, ws,
                               exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(arena_got.verify_guards());
        if (use_ws) { CHECK(d_ws.verify_guards()); }

        CUDA_CHECK(
            cudaMemcpy(h_got.data(), arena_got.span().data, h_got.size(), cudaMemcpyDeviceToHost));
        const auto* kr = reinterpret_cast<const std::uint16_t*>(h_ref.data());
        const auto* kg = reinterpret_cast<const std::uint16_t*>(h_got.data());
        double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
        for (int t = 0; t < kT; ++t) {
            const int slot = h_pos[t] % kCap;
            for (int h = 0; h < kHkv; ++h) {
                const std::size_t base = (static_cast<std::size_t>(h) * kPcap + slot) * kD;
                for (int d = 0; d < kD; ++d) {
                    const double rv = bf16_bits_to_float(kr[base + d]);
                    const double gv = bf16_bits_to_float(kg[base + d]);
                    REQUIRE(std::isfinite(gv));
                    const double diff = std::abs(gv - rv);
                    max_abs           = std::max(max_abs, diff);
                    err_sq += diff * diff;
                    ref_sq += rv * rv;
                }
            }
        }
        CHECK(std::sqrt(err_sq / std::max(ref_sq, 1e-12)) < 0.01);
        CHECK(max_abs < 0.03);
    }
}

TEST_CASE("v100 regression: qsa_prepare M-RoPE preserves accuracy for extreme phases") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr int Hq  = 16;
    constexpr int Hkv = 2;
    constexpr int T   = 4;

    struct PhaseCase {
        const char* name;
        float theta;
        std::array<std::int32_t, 3> rope_base;
    };
    const std::array<PhaseCase, 3> cases{{
        {"theta_2m96_pos1", std::ldexp(1.0F, -96), {1, 1, 1}},
        {"theta_2m96_neg_pos", std::ldexp(1.0F, -96), {-1, 1, -1}},
        {"theta_1e7_pos10m", 1.0e7F, {10000000, 10000013, 10000029}},
    }};

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(tc.name);

        const std::size_t rows_p = static_cast<std::size_t>(Hkv) * 64U;
        const std::size_t k_b    = align256(rows_p * 256U * 2U);
        const std::size_t v_b    = align256(rows_p * 256U * 2U);
        const std::size_t pb     = k_b + v_b;
        DeviceBuffer main_arena(dev.device_id(), pb);
        test_poison::poison_u8_ff(main_arena.span(), stream);
        std::int32_t h_pt0 = 0;
        DeviceBuffer main_pt(dev.device_id(), 4U);
        h2d_sync(main_pt.data(), &h_pt0, 4U);
        PagedKvTrackView main_tr{};
        main_tr.arena_base        = main_arena.span();
        main_tr.page_table        = Tensor(main_pt.span(), DType::I32, {1, 1});
        main_tr.block_tokens      = 64;
        main_tr.max_pages_per_seq = 1;
        main_tr.residency         = context::TrackResidency::DeviceResident;
        main_tr.num_planes        = 2;
        main_tr.planes[0] = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 256,
                                           static_cast<std::uint32_t>(Hkv), 1, 1};
        main_tr.planes[1] = PagedPlaneView{k_b, 0, DType::FP16, context::KvQuantFormat::None, 256,
                                           static_cast<std::uint32_t>(Hkv), 1, 1};

        const std::size_t idx_pb = align256(16U * 128U * 2U);
        DeviceBuffer idx_arena(dev.device_id(), idx_pb);
        test_poison::poison_bf16_qnan(idx_arena.span(), stream);
        DeviceBuffer idx_pt(dev.device_id(), 4U);
        h2d_sync(idx_pt.data(), &h_pt0, 4U);
        PagedKvTrackView idx_tr{};
        idx_tr.arena_base        = idx_arena.span();
        idx_tr.page_table        = Tensor(idx_pt.span(), DType::I32, {1, 1});
        idx_tr.block_tokens      = 64;
        idx_tr.max_pages_per_seq = 1;
        idx_tr.residency         = context::TrackResidency::DeviceResident;
        idx_tr.num_planes        = 1;
        idx_tr.planes[0] =
            PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128, 1, 1, 1};

        const std::size_t raw_b  = align256(128U * 3U * 2U);
        const std::size_t rope_b = align256(3U * 4U);
        const std::size_t img_b  = raw_b + rope_b;
        DeviceBuffer tail_arena(dev.device_id(), img_b);
        std::int64_t inv64 = static_cast<std::int64_t>(context::kInvalidByteOffset);
        DeviceBuffer tail_src(dev.device_id(), 8U), tail_dst(dev.device_id(), 8U);
        h2d_sync(tail_src.data(), &inv64, 8U);
        h2d_sync(tail_dst.data(), &inv64, 8U);
        QsaTailStateView tail_v{};
        tail_v.state.arena_base  = tail_arena.span();
        tail_v.state.src_offsets = Tensor(tail_src.span(), DType::I64, {1});
        tail_v.state.dst_offsets = Tensor(tail_dst.span(), DType::I64, {1});
        tail_v.state.image_bytes = img_b;
        tail_v.state.num_seqs    = 1;
        tail_v.raw_keys_field    = StateFieldSlice{0, raw_b, 128U * 3U * 2U, DType::BF16, 1};
        tail_v.first_rope_field  = StateFieldSlice{raw_b, rope_b, 3U * 4U, DType::I32, 1};
        tail_v.layer_idx         = 0;

        std::uint64_t seq = 0xF300ULL + ci * 73ULL;
        auto mk_bf16      = [&](std::size_t n) {
            std::vector<std::uint16_t> v(n);
            for (auto& x : v) {
                x = float_to_bf16_bits_rn(uniform_f32(seq++, 0xF400ULL + ci, -0.75F, 0.75F));
            }
            return v;
        };
        auto h_pq  = mk_bf16(static_cast<std::size_t>(T) * Hq * 256U);
        auto h_pk  = mk_bf16(static_cast<std::size_t>(T) * Hkv * 256U);
        auto h_pv  = mk_bf16(static_cast<std::size_t>(T) * Hkv * 256U);
        auto h_piq = mk_bf16(static_cast<std::size_t>(T) * 4U * 128U);
        auto h_pik = mk_bf16(static_cast<std::size_t>(T) * 128U);
        auto h_qn  = mk_bf16(256U);
        auto h_kn  = mk_bf16(256U);
        auto h_iqn = mk_bf16(128U);
        auto h_ikn = mk_bf16(128U);

        std::vector<std::int32_t> h_pos(T), h_rope(3 * T);
        for (int t = 0; t < T; ++t) {
            h_pos[t] = 4 + t;
            for (int ax = 0; ax < 3; ++ax) { h_rope[ax * T + t] = tc.rope_base[ax] + t; }
        }
        std::int32_t h_val = T, h_tr = 0, h_roff = 0;

        DeviceBuffer d_pq(dev.device_id(), h_pq.size() * 2U),
            d_pk(dev.device_id(), h_pk.size() * 2U), d_pv(dev.device_id(), h_pv.size() * 2U),
            d_piq(dev.device_id(), h_piq.size() * 2U), d_pik(dev.device_id(), h_pik.size() * 2U),
            d_oq(dev.device_id(), h_pq.size() * 2U), d_oiq(dev.device_id(), h_piq.size() * 2U),
            d_qn(dev.device_id(), 512U), d_kn(dev.device_id(), 512U),
            d_iqn(dev.device_id(), 256U), d_ikn(dev.device_id(), 256U),
            d_pos(dev.device_id(), T * 4U), d_val(dev.device_id(), 4U), d_tr(dev.device_id(), 4U),
            d_rope(dev.device_id(), h_rope.size() * 4U),
            d_rk(dev.device_id(), static_cast<std::size_t>(T) * 128U * 2U),
            d_rr(dev.device_id(), static_cast<std::size_t>(T) * 3U * 4U),
            d_roff(dev.device_id(), 4U);
        h2d_sync(d_pq.data(), h_pq.data(), d_pq.size());
        h2d_sync(d_pk.data(), h_pk.data(), d_pk.size());
        h2d_sync(d_pv.data(), h_pv.data(), d_pv.size());
        h2d_sync(d_piq.data(), h_piq.data(), d_piq.size());
        h2d_sync(d_pik.data(), h_pik.data(), d_pik.size());
        h2d_sync(d_qn.data(), h_qn.data(), 512U);
        h2d_sync(d_kn.data(), h_kn.data(), 512U);
        h2d_sync(d_iqn.data(), h_iqn.data(), 256U);
        h2d_sync(d_ikn.data(), h_ikn.data(), 256U);
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_val.data(), &h_val, 4U);
        h2d_sync(d_tr.data(), &h_tr, 4U);
        h2d_sync(d_rope.data(), h_rope.data(), d_rope.size());
        h2d_sync(d_roff.data(), &h_roff, 4U);

        QsaKvProjectionView kvp{Tensor(d_pk.span(), DType::BF16, {256, Hkv, T, 1}),
                                Tensor(d_pv.span(), DType::BF16, {256, Hkv, T, 1}),
                                Tensor(d_pik.span(), DType::BF16, {128, T, 1})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(d_kn.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(d_ikn.span(), DType::BF16, {128});
        kv_params.rope_theta     = tc.theta;
        QsaProjectionView proj{Tensor(d_pq.span(), DType::BF16, {256, Hq, T, 1}), kvp.key,
                               kvp.value, Tensor(d_piq.span(), DType::BF16, {128, 4, T, 1}),
                               kvp.index_key};
        QsaPrepareParameters params{kv_params, Tensor(d_qn.span(), DType::BF16, {256}),
                                    Tensor(d_iqn.span(), DType::BF16, {128})};
        QsaRawRecordWriteView rec_w{Tensor(d_rk.span(), DType::BF16, {128, T, 1}),
                                    Tensor(d_rr.span(), DType::I32, {3, T, 1}),
                                    Tensor(d_roff.span(), DType::I32, {1})};
        Tensor t_oq(d_oq.span(), DType::BF16, {256, Hq, T, 1});
        Tensor t_oiq(d_oiq.span(), DType::BF16, {128, 4, T, 1});
        qsa_prepare(proj, params, Tensor(d_pos.span(), DType::I32, {T, 1}),
                    Tensor(d_val.span(), DType::I32, {1}), Tensor(d_tr.span(), DType::I32, {1}),
                    Tensor(d_rope.span(), DType::I32, {T, 3, 1}), tail_v, main_tr, idx_tr, 0, rec_w,
                    t_oq, t_oiq, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> rope_3d(T * 3);
        for (int t = 0; t < T; ++t) {
            for (int ax = 0; ax < 3; ++ax) { rope_3d[t * 3 + ax] = h_rope[ax * T + t]; }
        }
        std::vector<std::uint16_t> empty_raw(3U * 128U, 0U);
        std::array<std::int32_t, 3> empty_rp{0, 0, 0};
        std::vector<double> ref_q, ref_k, ref_iq, ref_cik;
        reference_qsa_prepare_sequence_f64(h_pq, h_pk, h_pv, h_piq, h_pik, h_qn, h_kn, h_iqn, h_ikn,
                                           rope_3d, empty_raw, empty_rp, 4, T, Hq, Hkv, 1e-6F,
                                           tc.theta, ref_q, ref_k, ref_iq, ref_cik);

        std::vector<std::uint16_t> got_q(h_pq.size()), got_iq(h_piq.size());
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_oq.data(), d_oq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_iq.data(), d_oiq.data(), d_oiq.size(), cudaMemcpyDeviceToHost));
        const auto q_err  = compare_bf16_vs_f64(got_q, ref_q);
        const auto iq_err = compare_bf16_vs_f64(got_iq, ref_iq);
        CHECK(q_err.rel_l2 < 0.01);
        CHECK(q_err.max_abs < 0.05);
        CHECK(iq_err.rel_l2 < 0.01);
        CHECK(iq_err.max_abs < 0.05);

        std::vector<std::uint8_t> h_main(main_arena.size());
        CUDA_CHECK(cudaMemcpy(h_main.data(), main_arena.data(), h_main.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> got_k(static_cast<std::size_t>(T) * Hkv * 256U);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hkv; ++h) {
                const std::size_t slot = static_cast<std::size_t>(h) * 64U + (4U + t);
                const auto* src        = reinterpret_cast<const std::uint16_t*>(h_main.data()) +
                                         slot * 256U;
                std::copy_n(src, 256U, got_k.data() + (static_cast<std::size_t>(t) * Hkv + h) * 256U);
            }
        }
        const auto k_err = compare_bf16_vs_f64(got_k, ref_k);
        CHECK(k_err.rel_l2 < 0.01);
        CHECK(k_err.max_abs < 0.05);

        std::vector<std::uint8_t> h_idx(idx_arena.size());
        CUDA_CHECK(cudaMemcpy(h_idx.data(), idx_arena.data(), h_idx.size(), cudaMemcpyDeviceToHost));
        const auto* got_cik_ptr = reinterpret_cast<const std::uint16_t*>(h_idx.data()) + 1U * 128U;
        std::vector<std::uint16_t> got_cik(got_cik_ptr, got_cik_ptr + 128U);
        const auto cik_err = compare_bf16_vs_f64(got_cik, ref_cik);
        CHECK(cik_err.rel_l2 < 0.01);
        CHECK(cik_err.max_abs < 0.05);
    }
}

TEST_CASE("v100 regression: context_kv_materialize handles extreme inv_freq=2^93 phase reduction") {
    auto& dev         = v100_dev();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int dev0    = dev.device_id();

    constexpr int kH      = 256;
    constexpr int kHkv    = 2;
    constexpr int kD      = 128;
    constexpr int kKvRows = kHkv * kD;
    constexpr int kT      = 4;
    constexpr int kCap    = 64;
    constexpr int kPcap   = 64;
    constexpr float kEps  = 1e-6F;

    auto wk   = make_test_weight(dev, QType::BF16, kKvRows, kH, 0xF501ULL, 0.25F, true);
    auto wv   = make_test_weight(dev, QType::BF16, kKvRows, kH, 0xF502ULL, 0.25F, false);
    auto h_nw = make_host_bf16(kD, 0xF503ULL, 0.5F);
    DeviceBuffer d_knorm(dev0, static_cast<std::size_t>(kD) * 2U);
    h2d_sync(d_knorm.data(), h_nw.data(), d_knorm.size());
    Tensor t_knorm(d_knorm.span(), DType::BF16, {kD});

    auto h_ctx = make_host_bf16(static_cast<std::size_t>(kH) * kT, 0xF504ULL, 0.6F);
    DeviceBuffer d_ctx(dev0, h_ctx.size() * 2U);
    h2d_sync(d_ctx.data(), h_ctx.data(), d_ctx.size());

    std::vector<float> h_inv_freq(kD / 2);
    for (int p = 0; p < kD / 2; ++p) {
        h_inv_freq[p] = static_cast<float>(std::pow(10000.0, -2.0 * p / kD));
    }
    h_inv_freq[0]  = std::ldexp(1.0F, 93);
    h_inv_freq[1]  = -std::ldexp(1.0F, 93);
    h_inv_freq[2]  = std::ldexp(1.0F, 120);
    h_inv_freq[31] = std::ldexp(1.0F, 93);
    DeviceBuffer d_inv_freq(dev0, h_inv_freq.size() * 4U);
    h2d_sync(d_inv_freq.data(), h_inv_freq.data(), d_inv_freq.size());
    Tensor t_inv_freq(d_inv_freq.span(), DType::FP32, {kD / 2});

    std::vector<std::int32_t> h_cu{0, kT};
    std::vector<std::int32_t> h_pos{1, 2, 7, 13};
    DeviceBuffer d_cu(dev0, h_cu.size() * 4U);
    DeviceBuffer d_pos(dev0, h_pos.size() * 4U);
    h2d_sync(d_cu.data(), h_cu.data(), d_cu.size());
    h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());

    const auto k_rows = iota_rows(kKvRows);
    std::vector<double> k_lin_ref;
    reference_linear_f64(wk.host_view, h_ctx.data(), kT, nullptr, nullptr, k_rows, k_lin_ref);

    std::vector<double> k_ref(static_cast<std::size_t>(kT) * kHkv * kD, 0.0);
    for (int t = 0; t < kT; ++t) {
        for (int h = 0; h < kHkv; ++h) {
            const std::size_t base = (static_cast<std::size_t>(t) * kHkv + h) * kD;
            double sum_sq          = 0.0;
            for (int d = 0; d < kD; ++d) {
                const double x = k_lin_ref[base + d];
                sum_sq += x * x;
            }
            const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(kD) + kEps);
            std::array<double, kD> norm{};
            for (int d = 0; d < kD; ++d) {
                norm[d] = k_lin_ref[base + d] * inv * static_cast<double>(bf16_bits_to_float(h_nw[d]));
            }
            for (int p = 0; p < kD / 2; ++p) {
                const double phase =
                    static_cast<double>(h_pos[t]) * static_cast<double>(h_inv_freq[p]);
                const double sn        = std::sin(phase);
                const double cs        = std::cos(phase);
                k_ref[base + p]        = norm[p] * cs - norm[p + kD / 2] * sn;
                k_ref[base + p + kD / 2] = norm[p + kD / 2] * cs + norm[p] * sn;
            }
        }
    }

    const std::size_t plane_bytes = static_cast<std::size_t>(kD) * kPcap * kHkv * 2ULL;
    const std::size_t layer_str   = align256(plane_bytes);
    const std::size_t img_bytes   = layer_str * 2U;
    std::int64_t h_off            = 0;
    DeviceBuffer d_off(dev0, 8U);
    h2d_sync(d_off.data(), &h_off, 8U);

    CanaryDeviceBuffer arena_got(dev0, img_bytes);
    StateImageBatchView state_got{arena_got.span(), Tensor(d_off.span(), DType::I64, {1}),
                                  Tensor(d_off.span(), DType::I64, {1}), img_bytes, 1};
    StateFieldSlice kf{0, layer_str, plane_bytes, DType::BF16, 1};
    StateFieldSlice vf{layer_str, layer_str, plane_bytes, DType::BF16, 1};

    RopeSpec rspec{};
    rspec.layout     = RopeLayout::SplitHalf;
    rspec.rotary_dim = kD;
    rspec.inv_freq   = &t_inv_freq;

    const KvMaterializeSpec mat_spec{
        .hidden_size    = kH,
        .head_dim       = kD,
        .kv_heads       = kHkv,
        .epsilon        = kEps,
        .rope           = rspec,
        .unit_offset    = false,
        .store_v_as_f16 = false,
    };

    Tensor t_ctx(d_ctx.span(), DType::BF16, {kH, kT});
    RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}), {},
                       Tensor(d_pos.span(), DType::I32, {kT}), 1, kT, kT};
    const KvMaterializeLayer ly{wk.weight, wv.weight, t_knorm, state_got, kf, vf, 0, kCap, kPcap};
    const std::size_t ws_b = context_kv_materialize_workspace_capacity_bytes(mat_spec, kT, 1);
    CanaryDeviceBuffer d_ws(dev0, std::max<std::size_t>(ws_b, 256U));

    std::vector<std::uint8_t> h_got(arena_got.payload_bytes);
    for (const bool use_ws : {true, false}) {
        CAPTURE(use_ws);
        memset_sync(arena_got.span().data, 0xA5, arena_got.payload_bytes);
        WorkspaceArena ws = use_ws ? WorkspaceArena(d_ws.span()) : WorkspaceArena{};
        context_kv_materialize(t_ctx, rb, std::span<const KvMaterializeLayer>(&ly, 1), mat_spec, ws,
                               exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(arena_got.verify_guards());
        if (use_ws) { CHECK(d_ws.verify_guards()); }

        CUDA_CHECK(
            cudaMemcpy(h_got.data(), arena_got.span().data, h_got.size(), cudaMemcpyDeviceToHost));
        const auto* kg = reinterpret_cast<const std::uint16_t*>(h_got.data());
        double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
        for (int t = 0; t < kT; ++t) {
            const int slot = h_pos[t] % kCap;
            for (int h = 0; h < kHkv; ++h) {
                const std::size_t dst_base = (static_cast<std::size_t>(h) * kPcap + slot) * kD;
                const std::size_t ref_base = (static_cast<std::size_t>(t) * kHkv + h) * kD;
                for (int d = 0; d < kD; ++d) {
                    const double rv = k_ref[ref_base + d];
                    const double gv = bf16_bits_to_float(kg[dst_base + d]);
                    REQUIRE(std::isfinite(gv));
                    const double diff = std::abs(gv - rv);
                    max_abs           = std::max(max_abs, diff);
                    err_sq += diff * diff;
                    ref_sq += rv * rv;
                }
            }
        }
        CHECK(std::sqrt(err_sq / std::max(ref_sq, 1e-12)) < 0.01);
        CHECK(max_abs < 0.03);
    }
}
