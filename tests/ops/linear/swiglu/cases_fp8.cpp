#include "core/platform.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/linear/swiglu/runner.h"
#include "ops/linear_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
ninfer::test::quantized_weight::PackedWeight make_negative_gate_weight() {
    using namespace ninfer;
    namespace qw       = test::quantized_weight;
    constexpr int rows = 34816, k = 5120, half = rows / 2;
    auto packed = qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, rows, k, 1817U);
    std::fill(packed.payload.begin(), packed.payload.end(), 0);
    for (int row = 0; row < rows; ++row) {
        // E4M3 -20 and +32, with independently represented BF16 row multipliers.
        packed.payload[static_cast<std::size_t>(row) * k] = row < half ? 0xda : 0x60;
        const auto scale = test::f32_to_bf16(row < half ? 1.0078125F : 1048576.0F);
        std::memcpy(packed.payload.data() + packed.scale_plane_offset + 2 * row, &scale, 2);
    }
    return packed;
}
} // namespace

void ninfer::test::linear_swiglu::add_fp8_cases(Suite& suite) {
#if NINFER_TARGET_V100
    for (auto fmt : {QType::FP8_E4M3FN_ROW_BF16, QType::NVFP4})
        add_profile(suite,
                    {fmt, 34816, 5120, 17408, 9181U,
                     fmt == QType::NVFP4 ? ops::LinearPolicy::AllowA4 : ops::LinearPolicy::A16Only,
                     0.f, true},
                    std::array{1, 5, 17, 31, 32, 33, 64, 65, 105, 127, 129, 2048},
                    std::array{5, 32, 65, 127});
    add_profile(suite,
                {QType::NVFP4, 34816, 5120, 17408, 9183U, ops::LinearPolicy::A16Only, 0.f, true},
                std::array{1, 5, 16, 32, 65, 127}, std::array{5, 65});
    // Turn 4 P1 #3 (negative-gate SiLU underflow * large up) + Turn 5 P1 #4 (FP32 gate projection
    // underflow: x[0]=2^-20, w_g=-2^-6, sc_g=2^-126, w_u=1, sc_u=2^120 -> -2^-53) + Turn 5 P2 #8
    // (reach T={96, 97} predecoded GEMM thresholds in both eager cuBLAS and captured CUTLASS modes).
    suite.add(
        linear_suite::Case{"fp8/34816x5120/volta-swiglu-adversarial", "fp8", 34816, 5120, 97,
                           linear_suite::policy_bit(ops::LinearPolicy::A16Only),
                           linear_suite::Execution::Eager},
        [] {
            using namespace ninfer;
            namespace qw       = test::quantized_weight;
            constexpr int rows = 34816, k = 5120, half = rows / 2;
            struct SubCase {
                const char* name;
                std::uint8_t gate_code;
                float gate_scale;
                float up_scale;
                float x0;
                float x1;
                int up_col;
                double expected;
            };
            const auto silu64 = [](double g) {
                const double e = std::exp(g);
                return (g * e) / (1.0 + e);
            };
            const SubCase subcases[] = {
                {"g=-104,u=2^127", 0xb8u, 104.0F, std::ldexp(1.0F, 125), 1.0F, 4.0F, 1,
                 silu64(-104.0) * std::ldexp(1.0, 127)},
                {"g=-90,u=2^128", 0xb8u, 90.0F, std::ldexp(1.0F, 126), 1.0F, 4.0F, 1,
                 silu64(-90.0) * std::ldexp(1.0, 128)},
                {"g=-89,u=1", 0xb8u, 89.0F, 1.0F, 1.0F, 1.0F, 1, silu64(-89.0) * 1.0},
                {"g=-2^-152,u=2^100", 0x88u, std::ldexp(1.0F, -126), std::ldexp(1.0F, 120),
                 std::ldexp(1.0F, -20), 0.0F, 0, silu64(-std::ldexp(1.0, -152)) * std::ldexp(1.0, 100)},
            };
            auto& env       = test::cuda_environment();
            const auto exec = env.context.execution_view();
            int failures    = 0;
            for (const auto& sc : subcases) {
                auto packed = qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, rows, k, 9611U);
                std::fill(packed.payload.begin(), packed.payload.end(), std::uint8_t(0));
                for (int r = 0; r < half; ++r) {
                    packed.payload[std::size_t(r) * k + 0]                = sc.gate_code;
                    packed.payload[std::size_t(r + half) * k + sc.up_col] = 0x38u; // +1.0 E4M3
                    qw::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * r,
                                             test::f32_to_bf16(sc.gate_scale));
                    qw::detail::store_u16_le(packed.payload,
                                             packed.scale_plane_offset + 2 * (r + half),
                                             test::f32_to_bf16(sc.up_scale));
                }
                for (bool prepack : {true, false}) {
                    DeviceBuffer dw(env.context.device(), packed.payload.size());
                    dw.copy_from_host(packed.payload.data(), packed.payload.size());
                    Weight w = packed.device_weight(dw.span());
                    if (prepack) {
                        ops::volta_prepack_fp8_qpn(w, exec);
                        test::cuda_synchronize(exec.stream());
                    }
                    for (int T : {5, 17, 64, 96, 97}) {
                        std::vector<std::uint16_t> hx(std::size_t(T) * k, test::f32_to_bf16(0.0F));
                        for (int t = 0; t < T; ++t) {
                            hx[std::size_t(t) * k + 0] = test::f32_to_bf16(sc.x0);
                            if (sc.up_col != 0)
                                hx[std::size_t(t) * k + sc.up_col] = test::f32_to_bf16(sc.x1);
                        }
                        const std::size_t ws = ops::linear_swiglu_workspace_capacity_bytes(
                            QType::FP8_E4M3FN_ROW_BF16, rows, k, ops::LinearPolicy::A16Only, T, T);
                        DeviceBuffer dx(env.context.device(), hx.size() * 2);
                        DeviceBuffer dout(env.context.device(), std::size_t(half) * T * 2);
                        DeviceBuffer dws(env.context.device(), std::max<std::size_t>(256, ws));
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {k, T});
                        Tensor tout(dout.span(), DType::BF16, {half, T});
                        const float exp_f =
                            test::bf16_to_f32(test::f32_to_bf16(static_cast<float>(sc.expected)));
                        const float tol = std::fabs(exp_f) * (1.0F / 64.0F);
                        const int modes = (T >= 96) ? 2 : 1;
                        for (int mode = 0; mode < modes; ++mode) {
                            const bool captured = (mode == 1);
                            CUDA_CHECK(cudaMemsetAsync(dout.data(), 0, dout.size(), exec.stream()));
                            MemoryArena arena(dws.span());
                            if (!captured) {
                                ops::linear_swiglu(tx, w, tout, ops::LinearPolicy::A16Only, arena,
                                                   exec);
                            } else {
                                cudaGraph_t graph        = nullptr;
                                cudaGraphExec_t graph_ex = nullptr;
                                CUDA_CHECK(cudaStreamBeginCapture(
                                    exec.stream(), cudaStreamCaptureModeThreadLocal));
                                ops::linear_swiglu(tx, w, tout, ops::LinearPolicy::A16Only, arena,
                                                   exec);
                                CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                                CUDA_CHECK(
                                    cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                                CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                                test::cuda_synchronize(exec.stream());
                                CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                                CUDA_CHECK(cudaGraphDestroy(graph));
                            }
                            test::cuda_synchronize(exec.stream());

                            std::vector<std::uint16_t> got(std::size_t(half) * T);
                            CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                                  cudaMemcpyDeviceToHost));
                            for (int idx = 0; idx < half * T; ++idx) {
                                const float gv = test::bf16_to_f32(got[idx]);
                                if (!std::isfinite(gv) || std::fabs(gv - exp_f) > tol) {
                                    std::cerr << "volta swiglu " << sc.name
                                              << " prepack=" << prepack << " T=" << T
                                              << " captured=" << captured << " idx=" << idx
                                              << " got=" << gv << " expected=" << exp_f << '\n';
                                    ++failures;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Turn 8 P1 #7 + Turn 9 P2 #3: SwiGLU BF16 overflow midpoint preservation
            // (g=64, u=2^122-2^113-2^60 -> SiLU(64)*u < 2^128-2^119 -> exact finite 0x7f7f).
            // Exercises both unpacked generic prepared QPN (prepack=false) and prepacked direct QPN
            // (single-tile T=5, two-tile T=17; SwiGLU is Paired=true so thin-HMMA is !Paired-only)
            // plus predecoded GEMM (T=97) in both eager and captured graph modes.
            for (bool prepack : {false, true}) {
                auto packed = qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, rows, k, 9199U);
                std::fill(packed.payload.begin(), packed.payload.end(), 0);
                const auto g_sc = test::f32_to_bf16(std::ldexp(1.0F, -10));
                const auto u_sc = test::f32_to_bf16(1.0F);
                for (int r = 0; r < half; ++r) {
                    packed.payload[std::size_t(r) * k + 0] = 0x38u; // gate w[0] = 1
                    std::memcpy(packed.payload.data() + packed.scale_plane_offset + 2 * r, &g_sc, 2);
                    for (int c = 1; c <= 4; ++c)
                        packed.payload[std::size_t(r + half) * k + c] = 0x38u; // up w[1..4] = 1
                    std::memcpy(packed.payload.data() + packed.scale_plane_offset + 2 * (r + half),
                                &u_sc, 2);
                }
                auto& env       = test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer dw(env.context.device(), packed.payload.size());
                dw.copy_from_host(packed.payload.data(), packed.payload.size());
                Weight w = packed.device_weight(dw.span());
                if (prepack) {
                    ops::volta_prepack_fp8_qpn(w, exec);
                    test::cuda_synchronize(exec.stream());
                }
                for (int T : {5, 17, 97}) {
                    std::vector<std::uint16_t> x(std::size_t(k) * T, 0);
                    for (int t = 0; t < T; ++t) {
                        x[std::size_t(t) * k + 0] = test::f32_to_bf16(std::ldexp(1.0F, 16));
                        x[std::size_t(t) * k + 1] = test::f32_to_bf16(std::ldexp(1.0F, 121));
                        x[std::size_t(t) * k + 2] = test::f32_to_bf16(std::ldexp(1.0F, 121));
                        x[std::size_t(t) * k + 3] = test::f32_to_bf16(-std::ldexp(1.0F, 113));
                        x[std::size_t(t) * k + 4] = test::f32_to_bf16(-std::ldexp(1.0F, 60));
                    }
                    DeviceBuffer dx(env.context.device(), x.size() * 2);
                    dx.copy_from_host(x.data(), x.size() * 2);
                    DeviceBuffer dout(env.context.device(), std::size_t(half) * T * 2);
                    Tensor tx(dx.span(), DType::BF16, {k, T});
                    Tensor tout(dout.span(), DType::BF16, {half, T});
                    const std::size_t ws = ops::linear_swiglu_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, rows, k, ops::LinearPolicy::A16Only, T, T);
                    DeviceBuffer dws(env.context.device(), std::max<std::size_t>(256, ws));
                    const std::vector<std::uint16_t> poison(std::size_t(half) * T, 0xdeadu);
                    for (int mode = 0; mode < 2; ++mode) {
                        const bool captured = (mode == 1);
                        dout.copy_from_host(poison.data(), dout.size());
                        MemoryArena arena(dws.span());
                        if (!captured) {
                            ops::linear_swiglu(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                        } else {
                            cudaGraph_t graph        = nullptr;
                            cudaGraphExec_t graph_ex = nullptr;
                            CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                              cudaStreamCaptureModeThreadLocal));
                            ops::linear_swiglu(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                            CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                            CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                            CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                            test::cuda_synchronize(exec.stream());
                            CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                            CUDA_CHECK(cudaGraphDestroy(graph));
                        }
                        test::cuda_synchronize(exec.stream());
                        std::vector<std::uint16_t> got(std::size_t(half) * T);
                        CUDA_CHECK(
                            cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                        for (int idx = 0; idx < half * T; ++idx) {
                            if (got[idx] != 0x7f7fu) {
                                std::cerr << "volta swiglu turn8-P1#7 midpoint prepack=" << prepack
                                          << " T=" << T << " captured=" << captured
                                          << " idx=" << idx << " got=0x" << std::hex << got[idx]
                                          << " expected=0x7f7f" << std::dec << '\n';
                                ++failures;
                                break;
                            }
                        }
                    }
                }
            }
            return failures;
        });
#endif

    constexpr std::array kA16Cases{1,  2,  4,  5,  8,  9,  16,  17,  24,  25,
                                   32, 33, 64, 65, 96, 97, 128, 129, 1024};
    constexpr std::array kA8Cases{1,   2,   3,   4,   5,   6,   8,   15,  16,   17,   31,
                                  32,  33,  48,  63,  64,  65,  96,  127, 128,  129,  191,
                                  192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025};
    add_negative_gate(
        suite, {QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, 17408, 1817U, ops::LinearPolicy::AllowA8},
        std::array{1, 64, 65, 257, 513}, std::array{0}, make_negative_gate_weight);
    add_profile(suite,
                {QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, 17408, 1811U, ops::LinearPolicy::A16Only},
                kA16Cases, std::array<std::int32_t, 1>{16});
    add_profile(suite,
                {QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, 17408, 1813U, ops::LinearPolicy::AllowA8},
                kA8Cases, std::array{4, 5, 65, 193, 257, 512, 513, 1025});
}
