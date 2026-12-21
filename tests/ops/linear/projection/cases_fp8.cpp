#include "core/platform.h"
#include "core/weight.h"
#include "core/platform.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ops/linear/projection/runner.h"
#if NINFER_TARGET_V100
#    include "core/decode_graph.h"
#    include "ninfer/ops/volta_fused.h"
#    include "ops/quantized_weight.h"
#endif
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test::linear;
namespace linear_suite = ninfer::test::linear_suite;

std::vector<Invocation> a16_capacity_calls() {
    std::vector<Invocation> calls;
    for (int t = 1; t <= 33; ++t) calls.push_back({t});
    for (int t : {63, 64, 65, 95, 96, 97, 127, 128, 129, 512, 1024}) calls.push_back({t});
    for (int t : {3, 7, 11, 15, 19, 23, 25, 33})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    calls.push_back({1, CallForm::A16Convenience});
    for (int t : {64, 97, 129})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    return calls;
}

// Exercise values both above FP16's range and below its subnormal floor.
// The projection oracle decodes BF16 directly and contracts in FP64.
template <int Range>
std::vector<std::uint16_t> make_wide_activation(int k, int tokens, std::uint32_t) {
    std::vector<std::uint16_t> values(static_cast<std::size_t>(k) * tokens);
    for (int token = 0; token < tokens; ++token)
        for (int col = 0; col < k; ++col) {
            const float magnitude = (Range == 1 || (Range == 2 && token % 2)) ? 1.e-30f : 1.e15f;
            values[static_cast<std::size_t>(token) * k + col] =
                ninfer::test::f32_to_bf16(float((col * 7 + token) % 19 - 9) * magnitude);
        }
    return values;
}

void run_fp8_wide_activation(Suite& suite) {
    const std::array calls{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only, true, "bf16-full-range"},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only, true, "bf16-full-range"},
    };
    ShapeCase shape{14336, 5120, 887U, Comparison::Sampled, true, calls};
    shape.activation_generator = make_wide_activation<0>;
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
              shape);
    shape.seed                 = 889U;
    shape.activation_generator = make_wide_activation<1>;
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
              shape);
    shape.seed                 = 891U;
    shape.activation_generator = make_wide_activation<2>;
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
              shape);
}

void run_fp8_a16(Suite& suite) {
    const auto attn_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {14336, 5120, 811U, Comparison::Sampled, true, attn_invocations});
    const auto gdn_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {16384, 5120, 817U, Comparison::Sampled, true, gdn_invocations});
    const auto mlp_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {34816, 5120, 821U, Comparison::Sampled, true, mlp_invocations});
    std::vector<Invocation> vocabulary_invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{42, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{97, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{160, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{161, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA4},
    };
    for (int t = 1; t <= 41; ++t)
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    for (int t : {7, 25, 41, 65, 128})
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {248320, 5120, 823U, Comparison::Sampled, true, vocabulary_invocations});
#if !NINFER_TARGET_V100
    suite.add(linear_suite::make_case("fp8", 248320, 5120, 0, ops::LinearPolicy::A16Only,
                                      linear_suite::Execution::Eager, "vocabulary-workspace"),
              [] {
                  int failures = 0;
                  const std::array vocabulary_policies{
                      ops::LinearPolicy::A16Only,
                      ops::LinearPolicy::AllowA8,
                      ops::LinearPolicy::AllowA4,
                  };
                  for (const ops::LinearPolicy policy : vocabulary_policies) {
                      try {
                          const std::size_t capacity = ops::linear_workspace_capacity_bytes(
                              QType::FP8_E4M3FN_ROW_BF16, 248320, 5120, policy, 1, 2048);
                          if (capacity != 0) {
                              std::cerr << "FP8 vocabulary A16 route reported nonzero workspace\n";
                              ++failures;
                          }
                      } catch (const std::exception& error) {
                          std::cerr << "FP8 vocabulary policy was rejected: " << error.what()
                                    << '\n';
                          ++failures;
                      }
                  }
                  return failures;
              });
#endif
    const auto residual6144_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 6144, 827U, Comparison::Sampled, true, residual6144_invocations});
    const auto residual17408_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 17408, 829U, Comparison::Sampled, true, residual17408_invocations});

    suite.add(linear_suite::make_case("fp8", 14336, 5120, 1, ops::LinearPolicy::A16Only,
                                      linear_suite::Execution::Eager, "metadata-s831"),
              [] {
                  int failures = 0;
                  auto packed  = make_fp8_weight(14336, 5120, 831U);
                  DeviceBuffer device_weight(ninfer::test::cuda_environment().context.device(),
                                             packed.payload.size());
                  device_weight.copy_from_host(packed.payload.data(), device_weight.size());
                  const Weight weight = packed.device_weight(device_weight.span());
                  const std::vector<std::uint16_t> input_bits(5120, 0);
                  auto device_input = test::to_device(input_bits);
                  test::GuardedDeviceBuffer device_output(14336 * sizeof(std::uint16_t));
                  device_output.fill(0xff);
                  Tensor input(device_input.span(), DType::BF16, {5120, 1});
                  Tensor output(device_output.span(), DType::BF16, {14336, 1});
                  ninfer::DeviceBuffer workspace_storage(
                      ninfer::test::cuda_environment().context.device(),
                      ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, 14336, 5120,
                                                           ops::LinearPolicy::A16Only, 1, 1));
                  MemoryArena workspace(workspace_storage.span());
                  const auto invoke = [&](const Weight& candidate) {
                      ops::linear(input, candidate, output, ops::LinearPolicy::A16Only, workspace,
                                  ninfer::test::cuda_environment().default_execution);
                  };
                  try {
                      invoke(weight);
                      test::cuda_synchronize();
                  } catch (const std::exception& error) {
                      std::cerr << "valid FP8 metadata was rejected: " << error.what() << '\n';
                      ++failures;
                  }
                  const auto expect_invalid = [&](const char* label, Weight invalid) {
                      try {
                          invoke(invalid);
                          test::cuda_synchronize();
                          std::cerr << "invalid FP8 " << label << " was accepted\n";
                          ++failures;
                      } catch (const std::invalid_argument&) {}
                  };
                  Weight invalid = weight;
                  invalid.layout = QuantLayout::Contiguous;
                  expect_invalid("layout", invalid);
                  invalid             = weight;
                  invalid.scale_nb[1] = invalid.scale_nb[1] - 2;
                  expect_invalid("scale stride", invalid);
                  invalid               = weight;
                  invalid.payload_bytes = invalid.payload_bytes - 1;
                  expect_invalid("payload bound", invalid);
                  invalid        = weight;
                  invalid.scales = weight.qdata;
                  expect_invalid("overlapping planes", invalid);
                  invalid       = weight;
                  invalid.qdata = static_cast<const std::byte*>(weight.qdata) + 256;
                  expect_invalid("code range overlapping scales", invalid);
                  failures += device_output.verify_guards("FP8 metadata output");
                  failures += test::linear_common::verify_preserved(
                      device_input.data(), std::as_bytes(std::span(input_bits)),
                      "FP8 metadata input");
                  failures += test::linear_common::verify_preserved(
                      device_weight.data(), std::as_bytes(std::span(packed.payload)),
                      "FP8 metadata weight");
                  return failures;
              });
    for (auto [n, k] : {std::pair{14336, 5120}, std::pair{16384, 5120}, std::pair{34816, 5120},
                        std::pair{248320, 5120}, std::pair{5120, 6144}, std::pair{5120, 17408}}) {
        add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, n, k);
    }
}

} // namespace

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test::linear;
namespace linear_suite = ninfer::test::linear_suite;

void run_fp8_a8(Suite& suite) {
    const std::array attn_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {14336, 5120, 827U, Comparison::Sampled, true, attn_decode_invocations});
    const std::array attn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1023, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14336, 5120, 829U, Comparison::Sampled, true, attn_invocations});
    const std::array attn_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14336, 5120, 833U, Comparison::Sampled, true, attn_bulk_invocations});
    const std::array gdn_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {16384, 5120, 837U, Comparison::Sampled, true, gdn_decode_invocations});
    const std::array gdn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {16384, 5120, 839U, Comparison::Sampled, true, gdn_invocations});
    const std::array gdn_bulk_invocations{
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {16384, 5120, 841U, Comparison::Sampled, true, gdn_bulk_invocations});
    const std::array mlp_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {34816, 5120, 851U, Comparison::Sampled, true, mlp_decode_invocations});
    const std::array mlp_invocations{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {34816, 5120, 853U, Comparison::Sampled, true, mlp_invocations});

    const std::array mlp_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{511, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{2048, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {34816, 5120, 863U, Comparison::Sampled, true, mlp_bulk_invocations});

    const std::array residual6144_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 6144, 855U, Comparison::Sampled, true, residual6144_decode_invocations});
    const std::array residual6144_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 6144, 857U, Comparison::Sampled, true, residual6144_invocations});
    const std::array residual17408_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 17408, 867U, Comparison::Sampled, true, residual17408_decode_invocations});
    const std::array residual17408_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 17408, 859U, Comparison::Sampled, true, residual17408_invocations});
}

} // namespace

void ninfer::test::linear::add_fp8_cases(Suite& suite) {
#if NINFER_TARGET_V100
    const std::array packed_calls{
        Invocation{1},
        Invocation{5, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{17},
        Invocation{31},
        Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{33},
        Invocation{63},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{65},
        Invocation{105},
        Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only, true},
        Invocation{129},
        Invocation{2048},
    };
    for (auto fmt : {QType::FP8_E4M3FN_ROW_BF16, QType::NVFP4})
        for (auto nk : {std::pair{16384, 5120}, std::pair{5120, 17408}}) {
            ShapeCase c{nk.first, nk.second, 9101U, Comparison::Sampled, true, packed_calls};
            c.volta_packed = true;
            add_shape(suite, fmt, ActivationRecipe::Hashed,
                      fmt == QType::NVFP4 ? make_nvfp4_weight : make_fp8_weight, c);
        }
    {
        const std::array vocab_packed_calls{
            Invocation{17},
            Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only, true},
            Invocation{64},
            Invocation{105},
            Invocation{127},
        };
        ShapeCase vc{248320, 2048, 9103U, Comparison::Sampled, false, vocab_packed_calls};
        vc.volta_packed = true;
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight, vc);
    }
    {
        const std::array wide_packed_calls{
            Invocation{17, CallForm::Policy, ops::LinearPolicy::A16Only, false, "bf16-full-range"},
            Invocation{32, CallForm::Policy, ops::LinearPolicy::A16Only, true, "bf16-full-range"},
            Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only, false, "bf16-full-range"},
            Invocation{127, CallForm::Policy, ops::LinearPolicy::A16Only, false, "bf16-full-range"},
        };
        ShapeCase wc{16384, 5120, 9105U, Comparison::Sampled, true, wide_packed_calls};
        wc.volta_packed         = true;
        wc.activation_generator = make_wide_activation<0>;
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
                  wc);
        wc.seed                 = 9107U;
        wc.activation_generator = make_wide_activation<1>;
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
                  wc);
        wc.seed                 = 9109U;
        wc.activation_generator = make_wide_activation<2>;
        add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
                  wc);
    }
    suite.add(
        linear_suite::make_case("fp8", 16384, 5120, 17, ops::LinearPolicy::A16Only,
                                linear_suite::Execution::Eager, "volta-adversarial"),
        [] {
            int failures = 0;
            // Finding 7 / Turn 2 #5: compact 2048x2048 at T={48,64,80,96} (MTP C=4 history +
            // decode) must stay zero-weight-scratch (< 512 KiB vs ~8.9 MiB cuBLAS decode).
            for (int t_compact : {48, 64, 80, 96}) {
                const std::size_t cap_2048 = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, 2048, 2048, ops::LinearPolicy::A16Only, t_compact,
                    t_compact);
                if (cap_2048 >= 512u * 1024u) {
                    std::cerr << "volta compact 2048x2048 T=" << t_compact
                              << " workspace regressed to " << cap_2048 << " bytes\n";
                    ++failures;
                }
            }

            // Turn 2 #4/#5: compact 2048x2048 (direct_qpn T=5/T=48) & 2048x4096 (split-K T=5)
            // must guard intermediate overflow, subnormal/FP16 flush-to-zero, extreme exponent
            // span (2^60/-2^60/1), and repeated 16-element intra-chunk cancellation.
            for (int CK : {2048, 4096}) {
                constexpr int CN = 2048;
                auto cpacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, CN, CK, CK == 2048 ? 9403U : 9405U);
                std::fill(cpacked.payload.begin(),
                          cpacked.payload.begin() + std::size_t(CN) * CK, std::uint8_t(0));
                for (int r = 0; r < CN; ++r) {
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        cpacked.payload, cpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                // Row 0: w[0]=4.0 (0x48), scale=0.25 -> 2^126 * 4 * 0.25 = 2^126
                cpacked.payload[0] = 0x48u;
                ninfer::test::quantized_weight::detail::store_u16_le(
                    cpacked.payload, cpacked.scale_plane_offset + 0,
                    ninfer::test::f32_to_bf16(0.25F));
                // Row 1: w[1]=1.0 (0x38), scale=2^26 -> (1, 2^-26) dot (0, 1) * 2^26 = 1.0
                cpacked.payload[std::size_t(1) * CK + 1] = 0x38u;
                ninfer::test::quantized_weight::detail::store_u16_le(
                    cpacked.payload, cpacked.scale_plane_offset + 2,
                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, 26)));
                // Row 2: w[{0,1,32}]=1.0, scale=1.0 -> (2^60, -2^60, 1) = 1.0
                for (int k : {0, 1, 32}) cpacked.payload[std::size_t(2) * CK + k] = 0x38u;
                // Row 3: repeated 16-element intra-chunk cancellation across CK
                for (int k = 0; k < CK; k += 16) {
                    cpacked.payload[std::size_t(3) * CK + k + 0]  = 0x7eu; // 448.0
                    cpacked.payload[std::size_t(3) * CK + k + 4]  = 0x47u; // 3.75
                    cpacked.payload[std::size_t(3) * CK + k + 8]  = 0x47u; // 3.75
                    cpacked.payload[std::size_t(3) * CK + k + 12] = 0x7eu; // 448.0
                }
                // Row 4: w[1]=1.0 (0x38), scale=2^35 -> true FP16 flush-to-zero (1, 2^-35)*2^35 = 1
                cpacked.payload[std::size_t(4) * CK + 1] = 0x38u;
                ninfer::test::quantized_weight::detail::store_u16_le(
                    cpacked.payload, cpacked.scale_plane_offset + 8,
                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, 35)));

                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer cdw(env.context.device(), cpacked.payload.size());
                cdw.copy_from_host(cpacked.payload.data(), cpacked.payload.size());
                Weight cw = cpacked.device_weight(cdw.span());
                ops::volta_prepack_fp8_qpn(cw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                const std::vector<int> cts = (CK == 2048) ? std::vector<int>{5, 48}
                                                          : std::vector<int>{5};
                for (int CT : cts) {
                    std::vector<std::uint16_t> chx(std::size_t(CT) * CK,
                                                   ninfer::test::f32_to_bf16(0.0F));
                    // Token 0: x[0]=2^126 -> row 0 = 2^126
                    chx[0] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 126));
                    // Token 1: x[0]=1, x[1]=2^-26 -> row 1 = 1.0
                    chx[1 * CK + 0] = ninfer::test::f32_to_bf16(1.0F);
                    chx[1 * CK + 1] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, -26));
                    // Token 2: x[0]=2^60, x[1]=-2^60, x[32]=1.0 -> row 2 = 1.0
                    chx[2 * CK + 0]  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 60));
                    chx[2 * CK + 1]  = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 60));
                    chx[2 * CK + 32] = ninfer::test::f32_to_bf16(1.0F);
                    // Token 3: repeated 16-element intra-chunk cancellation -> row 3
                    const float tiny18 = std::ldexp(1.0F, -18);
                    for (int k = 0; k < CK; k += 16) {
                        chx[3 * CK + k + 0]  = ninfer::test::f32_to_bf16(1.0F);
                        chx[3 * CK + k + 4]  = ninfer::test::f32_to_bf16(tiny18);
                        chx[3 * CK + k + 8]  = ninfer::test::f32_to_bf16(tiny18);
                        chx[3 * CK + k + 12] = ninfer::test::f32_to_bf16(-1.0F);
                    }
                    // Token 4: true FP16 flush-to-zero x[0]=1, x[1]=2^-35 -> row 4 = 1.0
                    chx[4 * CK + 0] = ninfer::test::f32_to_bf16(1.0F);
                    chx[4 * CK + 1] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, -35));

                    const std::size_t cws = ops::linear_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, CN, CK, ops::LinearPolicy::A16Only, CT, CT);
                    DeviceBuffer cdx(env.context.device(), chx.size() * 2);
                    DeviceBuffer cdout(env.context.device(), std::size_t(CN) * CT * 2);
                    DeviceBuffer cdws(env.context.device(), std::max<std::size_t>(256, cws));
                    cdx.copy_from_host(chx.data(), cdx.size());
                    Tensor ctx(cdx.span(), DType::BF16, {CK, CT});
                    Tensor ctout(cdout.span(), DType::BF16, {CN, CT});
                    MemoryArena carena(cdws.span());
                    ops::linear(ctx, cw, ctout, ops::LinearPolicy::A16Only, carena, exec);
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> cgot(std::size_t(CN) * CT);
                    CUDA_CHECK(cudaMemcpy(cgot.data(), cdout.data(), cdout.size(),
                                          cudaMemcpyDeviceToHost));
                    const float exp126 = std::ldexp(1.0F, 126);
                    const float exp_r3 = float(CK / 16) * 2.0F * tiny18 * 3.75F;
                    const float r0_t0  = ninfer::test::bf16_to_f32(cgot[0 * CN + 0]);
                    const float r1_t1  = ninfer::test::bf16_to_f32(cgot[1 * CN + 1]);
                    const float r2_t2  = ninfer::test::bf16_to_f32(cgot[2 * CN + 2]);
                    const float r3_t3  = ninfer::test::bf16_to_f32(cgot[3 * CN + 3]);
                    const float r4_t4  = ninfer::test::bf16_to_f32(cgot[4 * CN + 4]);
                    if (!std::isfinite(r0_t0) || std::fabs(r0_t0 - exp126) > exp126 * 0.01F ||
                        !std::isfinite(r1_t1) || std::fabs(r1_t1 - 1.0F) > 1e-2F ||
                        !std::isfinite(r2_t2) || std::fabs(r2_t2 - 1.0F) > 1e-2F ||
                        !std::isfinite(r3_t3) || std::fabs(r3_t3 - exp_r3) > exp_r3 * 0.02F ||
                        !std::isfinite(r4_t4) || std::fabs(r4_t4 - 1.0F) > 1e-2F) {
                        std::cerr << "volta compact 2048x" << CK << " T=" << CT
                                  << " r0_t0=" << r0_t0 << " r1_t1=" << r1_t1
                                  << " r2_t2=" << r2_t2 << " r3_t3=" << r3_t3
                                  << " r4_t4=" << r4_t4 << '\n';
                        ++failures;
                    }
                }
            }

            // Turn 3 P1 #1 Counterexample A (compact direct & split-K, repeated across ALL rows):
            // x[0]=2^-20, x[1]=2^-32, w[0]=1, w[1]=448, row_scale=2^14 -> 0.017333984375 (vs 0.015625).
            for (int CK : {2048, 4096}) {
                constexpr int CN = 2048;
                constexpr int CT = 5;
                auto apacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, CN, CK, CK == 2048 ? 9411U : 9413U);
                std::fill(apacked.payload.begin(),
                          apacked.payload.begin() + std::size_t(CN) * CK, std::uint8_t(0));
                for (int r = 0; r < CN; ++r) {
                    apacked.payload[std::size_t(r) * CK + 0] = 0x38u; // 1.0
                    apacked.payload[std::size_t(r) * CK + 1] = 0x7eu; // 448.0
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        apacked.payload, apacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, 14)));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer adw(env.context.device(), apacked.payload.size());
                adw.copy_from_host(apacked.payload.data(), apacked.payload.size());
                Weight aw = apacked.device_weight(adw.span());
                ops::volta_prepack_fp8_qpn(aw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> ahx(std::size_t(CT) * CK,
                                               ninfer::test::f32_to_bf16(0.0F));
                for (int t = 0; t < CT; ++t) {
                    ahx[std::size_t(t) * CK + 0] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, -20));
                    ahx[std::size_t(t) * CK + 1] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, -32));
                }
                const std::size_t aws = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, CN, CK, ops::LinearPolicy::A16Only, CT, CT);
                DeviceBuffer adx(env.context.device(), ahx.size() * 2);
                DeviceBuffer adout(env.context.device(), std::size_t(CN) * CT * 2);
                DeviceBuffer adws(env.context.device(), std::max<std::size_t>(256, aws));
                adx.copy_from_host(ahx.data(), adx.size());
                Tensor atx(adx.span(), DType::BF16, {CK, CT});
                Tensor atout(adout.span(), DType::BF16, {CN, CT});
                MemoryArena aarena(adws.span());
                ops::linear(atx, aw, atout, ops::LinearPolicy::A16Only, aarena, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> agot(std::size_t(CN) * CT);
                CUDA_CHECK(cudaMemcpy(agot.data(), adout.data(), adout.size(),
                                      cudaMemcpyDeviceToHost));
                const float exp_a = 0.017333984375F;
                for (int idx = 0; idx < CN * CT; ++idx) {
                    const float gv = ninfer::test::bf16_to_f32(agot[idx]);
                    if (!std::isfinite(gv) || std::fabs(gv - exp_a) > exp_a * (1.0F / 256.0F)) {
                        std::cerr << "volta compact small-nonzero 2048x" << CK
                                  << " idx=" << idx << " got=" << gv << " expected=" << exp_a
                                  << '\n';
                        ++failures;
                        break;
                    }
                }
            }

            // Turn 3 P1 #4 Counterexample (unpacked RowScale generic volta_prepared_qpn):
            // 2048x2048 T=80 A16: x[0]=2^26, x[16]=1, x[32]=-2^26, w=1 -> 1.0 (not 0.0).
            {
                constexpr int UN = 2048;
                constexpr int UK = 2048;
                constexpr int UT = 80;
                auto upacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, UN, UK, 9415U);
                std::fill(upacked.payload.begin(),
                          upacked.payload.begin() + std::size_t(UN) * UK, std::uint8_t(0));
                for (int r = 0; r < UN; ++r) {
                    for (int k : {0, 16, 32}) upacked.payload[std::size_t(r) * UK + k] = 0x38u;
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        upacked.payload, upacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer udw(env.context.device(), upacked.payload.size());
                udw.copy_from_host(upacked.payload.data(), upacked.payload.size());
                Weight uw = upacked.device_weight(udw.span()); // intentionally unpacked RowScale

                std::vector<std::uint16_t> uhx(std::size_t(UT) * UK,
                                               ninfer::test::f32_to_bf16(0.0F));
                for (int t = 0; t < UT; ++t) {
                    uhx[std::size_t(t) * UK + 0]  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 26));
                    uhx[std::size_t(t) * UK + 16] = ninfer::test::f32_to_bf16(1.0F);
                    uhx[std::size_t(t) * UK + 32] = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 26));
                }
                const std::size_t uws = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, UN, UK, ops::LinearPolicy::A16Only, UT, UT);
                DeviceBuffer udx(env.context.device(), uhx.size() * 2);
                DeviceBuffer udout(env.context.device(), std::size_t(UN) * UT * 2);
                DeviceBuffer udws(env.context.device(), std::max<std::size_t>(256, uws));
                udx.copy_from_host(uhx.data(), udx.size());
                Tensor utx(udx.span(), DType::BF16, {UK, UT});
                Tensor utout(udout.span(), DType::BF16, {UN, UT});
                MemoryArena uarena(udws.span());
                ops::linear(utx, uw, utout, ops::LinearPolicy::A16Only, uarena, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> ugot(std::size_t(UN) * UT);
                CUDA_CHECK(cudaMemcpy(ugot.data(), udout.data(), udout.size(),
                                      cudaMemcpyDeviceToHost));
                for (int idx = 0; idx < UN * UT; ++idx) {
                    const float gv = ninfer::test::bf16_to_f32(ugot[idx]);
                    if (!std::isfinite(gv) || std::fabs(gv - 1.0F) > 1e-2F) {
                        std::cerr << "volta unpacked prepared_qpn 2048x2048 T=80 idx=" << idx
                                  << " got=" << gv << " expected=1.0\n";
                        ++failures;
                        break;
                    }
                }
            }

            // Turn 3 P1 #1 Counterexample B (thin HMMA cancellation with surviving nonzero delta,
            // repeated across ALL 16384 rows): x[0]=2^-5*448, x[4]=2^-23*3.75, x[12]=-2^-5*448,
            // x[16]=2^-23*3.75 -> 2*delta = 7.5*2^-23 (vs delta, 50% error).
            {
                constexpr int BN = 16384;
                constexpr int BK = 5120;
                auto bpacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, BN, BK, 9417U);
                std::fill(bpacked.payload.begin(),
                          bpacked.payload.begin() + std::size_t(BN) * BK, std::uint8_t(0));
                for (int r = 0; r < BN; ++r) {
                    bpacked.payload[std::size_t(r) * BK + 0]  = 0x7eu; // 448.0
                    bpacked.payload[std::size_t(r) * BK + 4]  = 0x47u; // 3.75
                    bpacked.payload[std::size_t(r) * BK + 12] = 0x7eu; // 448.0
                    bpacked.payload[std::size_t(r) * BK + 16] = 0x47u; // 3.75
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        bpacked.payload, bpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer bdw(env.context.device(), bpacked.payload.size());
                bdw.copy_from_host(bpacked.payload.data(), bpacked.payload.size());
                Weight bw = bpacked.device_weight(bdw.span());
                ops::volta_prepack_fp8_qpn(bw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                for (int BT : {5, 17, 33, 96, 97}) {
                    std::vector<std::uint16_t> bhx(std::size_t(BT) * BK,
                                                   ninfer::test::f32_to_bf16(0.0F));
                    for (int t = 0; t < BT; ++t) {
                        bhx[std::size_t(t) * BK + 0] =
                            ninfer::test::f32_to_bf16(std::ldexp(1.0F, -5));
                        bhx[std::size_t(t) * BK + 4] =
                            ninfer::test::f32_to_bf16(std::ldexp(1.0F, -23));
                        bhx[std::size_t(t) * BK + 12] =
                            ninfer::test::f32_to_bf16(-std::ldexp(1.0F, -5));
                        bhx[std::size_t(t) * BK + 16] =
                            ninfer::test::f32_to_bf16(std::ldexp(1.0F, -23));
                    }
                    const std::size_t bws = ops::linear_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, BN, BK, ops::LinearPolicy::A16Only, BT, BT);
                    DeviceBuffer bdx(env.context.device(), bhx.size() * 2);
                    DeviceBuffer bdout(env.context.device(), std::size_t(BN) * BT * 2);
                    DeviceBuffer bdws(env.context.device(), std::max<std::size_t>(256, bws));
                    bdx.copy_from_host(bhx.data(), bdx.size());
                    Tensor btx(bdx.span(), DType::BF16, {BK, BT});
                    Tensor btout(bdout.span(), DType::BF16, {BN, BT});
                    const float exp_b = std::ldexp(7.5F, -23);
                    const int bmodes  = (BT >= 96) ? 2 : 1;
                    for (int bm = 0; bm < bmodes; ++bm) {
                        const bool captured = (bm == 1);
                        CUDA_CHECK(cudaMemsetAsync(bdout.data(), 0, bdout.size(), exec.stream()));
                        MemoryArena barena(bdws.span());
                        if (!captured) {
                            ops::linear(btx, bw, btout, ops::LinearPolicy::A16Only, barena, exec);
                        } else {
                            cudaGraph_t graph        = nullptr;
                            cudaGraphExec_t graph_ex = nullptr;
                            CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                              cudaStreamCaptureModeThreadLocal));
                            ops::linear(btx, bw, btout, ops::LinearPolicy::A16Only, barena, exec);
                            CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                            CUDA_CHECK(
                                cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                            CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                            ninfer::test::cuda_synchronize(exec.stream());
                            CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                            CUDA_CHECK(cudaGraphDestroy(graph));
                        }
                        ninfer::test::cuda_synchronize(exec.stream());

                        std::vector<std::uint16_t> bgot(std::size_t(BN) * BT);
                        CUDA_CHECK(cudaMemcpy(bgot.data(), bdout.data(), bdout.size(),
                                              cudaMemcpyDeviceToHost));
                        for (int idx = 0; idx < BN * BT; ++idx) {
                            const float gv = ninfer::test::bf16_to_f32(bgot[idx]);
                            if (!std::isfinite(gv) ||
                                std::fabs(gv - exp_b) > exp_b * (1.0F / 128.0F)) {
                                std::cerr << "volta thin_qpn surviving-delta T=" << BT
                                          << " captured=" << captured << " idx=" << idx
                                          << " got=" << gv << " expected=" << exp_b << '\n';
                                ++failures;
                                break;
                            }
                        }
                    }
                }
            }

            // Turn 6 P1 #6 + Turn 7 P1 #1 & P2 #6: BF16 overflow midpoint rounding across
            // direct, compact, thin HMMA (5120x6144, T=17), and predecoded cuBLAS/CUTLASS GEMM.
            // Tests x[3] in {-2^100, -2^70, -2^-100} (straddling FP64 ULP and 228-bit gap below
            // 2^128 - 2^119) with poisoned output buffers on both eager and captured launches.
            {
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                for (const auto [MN, MK] :
                     std::initializer_list<std::pair<int, int>>{{2048, 2048}, {5120, 6144}}) {
                    auto mpacked = ninfer::test::quantized_weight::make_patterned_weight(
                        QType::FP8_E4M3FN_ROW_BF16, MN, MK, MN == 2048 ? 9620U : 9625U);
                    std::fill(mpacked.payload.begin(),
                              mpacked.payload.begin() + std::size_t(MN) * MK, std::uint8_t(0));
                    for (int r = 0; r < MN; ++r) {
                        for (int k = 0; k < 4; ++k) mpacked.payload[std::size_t(r) * MK + k] = 0x38u;
                        ninfer::test::quantized_weight::detail::store_u16_le(
                            mpacked.payload, mpacked.scale_plane_offset + 2 * r,
                            ninfer::test::f32_to_bf16(1.0F));
                    }
                    DeviceBuffer mdw(env.context.device(), mpacked.payload.size());
                    mdw.copy_from_host(mpacked.payload.data(), mpacked.payload.size());
                    Weight mw = mpacked.device_weight(mdw.span());
                    ops::volta_prepack_fp8_qpn(mw, exec);
                    ninfer::test::cuda_synchronize(exec.stream());
                    const std::vector<int> mt_list =
                        (MN == 2048) ? std::vector<int>{5, 17, 33, 128, 129}
                                     : std::vector<int>{5, 17, 128};
                    for (int tail_exp : {100, 70, -100}) {
                        for (int MT : mt_list) {
                            std::vector<std::uint16_t> mx(std::size_t(MK) * MT, 0);
                            for (int t = 0; t < MT; ++t) {
                                mx[std::size_t(t) * MK + 0] =
                                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, 127));
                                mx[std::size_t(t) * MK + 1] =
                                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, 127));
                                mx[std::size_t(t) * MK + 2] =
                                    ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 119));
                                mx[std::size_t(t) * MK + 3] =
                                    ninfer::test::f32_to_bf16(-std::ldexp(1.0F, tail_exp));
                            }
                            DeviceBuffer mdx(env.context.device(), mx.size() * 2);
                            mdx.copy_from_host(mx.data(), mx.size() * 2);
                            DeviceBuffer mdout(env.context.device(), std::size_t(MN) * MT * 2);
                            Tensor mtx(mdx.span(), DType::BF16, {MK, MT});
                            Tensor mtout(mdout.span(), DType::BF16, {MN, MT});
                            const std::size_t mws = ops::linear_workspace_capacity_bytes(
                                QType::FP8_E4M3FN_ROW_BF16, MN, MK, ops::LinearPolicy::A16Only, MT,
                                MT);
                            DeviceBuffer mdws(env.context.device(),
                                              std::max<std::size_t>(256, mws));
                            const std::vector<std::uint16_t> poison(std::size_t(MN) * MT, 0xdeadu);
                            for (int mode = 0; mode < 2; ++mode) {
                                const bool captured = (mode == 1);
                                mdout.copy_from_host(poison.data(), mdout.size());
                                MemoryArena marena(mdws.span());
                                if (!captured) {
                                    ops::linear(mtx, mw, mtout, ops::LinearPolicy::A16Only, marena,
                                                exec);
                                } else {
                                    cudaGraph_t graph        = nullptr;
                                    cudaGraphExec_t graph_ex = nullptr;
                                    CUDA_CHECK(cudaStreamBeginCapture(
                                        exec.stream(), cudaStreamCaptureModeThreadLocal));
                                    ops::linear(mtx, mw, mtout, ops::LinearPolicy::A16Only, marena,
                                                exec);
                                    CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                                    CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr,
                                                                    nullptr, 0));
                                    CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                                    ninfer::test::cuda_synchronize(exec.stream());
                                    CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                                    CUDA_CHECK(cudaGraphDestroy(graph));
                                }
                                ninfer::test::cuda_synchronize(exec.stream());
                                std::vector<std::uint16_t> mgot(std::size_t(MN) * MT);
                                CUDA_CHECK(cudaMemcpy(mgot.data(), mdout.data(), mdout.size(),
                                                      cudaMemcpyDeviceToHost));
                                for (int idx = 0; idx < MN * MT; ++idx) {
                                    if (mgot[idx] != 0x7f7fu) {
                                        std::cerr << "volta turn7-P1#1/P2#6 bf16-overflow-midpoint"
                                                  << " N=" << MN << " tail=2^" << tail_exp
                                                  << " T=" << MT << " captured=" << captured
                                                  << " idx=" << idx << " got=0x" << std::hex
                                                  << mgot[idx] << " expected=0x7f7f" << std::dec
                                                  << '\n';
                                        ++failures;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Turn 4 P2 #8: packed large-row generic volta_prepared_qpn cancellation
            // (248320x2048, T=5 -> exceeds 131072 direct-QPN cap, dispatches packed prepared_qpn).
            {
                constexpr int LN = 248320;
                constexpr int LK = 2048;
                constexpr int LT = 5;
                auto lpacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, LN, LK, 9621U);
                std::fill(lpacked.payload.begin(),
                          lpacked.payload.begin() + std::size_t(LN) * LK, std::uint8_t(0));
                const int check_rows[] = {0, 17, 31, 32768, 131072, 248319};
                for (int r : check_rows) {
                    for (int k : {0, 16, 32}) lpacked.payload[std::size_t(r) * LK + k] = 0x38u;
                }
                for (int r = 0; r < LN; ++r) {
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        lpacked.payload, lpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer ldw(env.context.device(), lpacked.payload.size());
                ldw.copy_from_host(lpacked.payload.data(), lpacked.payload.size());
                Weight lw = lpacked.device_weight(ldw.span());
                ops::volta_prepack_fp8_qpn(lw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> lhx(std::size_t(LT) * LK,
                                               ninfer::test::f32_to_bf16(0.0F));
                for (int t = 0; t < LT; ++t) {
                    lhx[std::size_t(t) * LK + 0]  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 26));
                    lhx[std::size_t(t) * LK + 16] = ninfer::test::f32_to_bf16(1.0F);
                    lhx[std::size_t(t) * LK + 32] = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 26));
                }
                const std::size_t lws = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, LN, LK, ops::LinearPolicy::A16Only, LT, LT);
                DeviceBuffer ldx(env.context.device(), lhx.size() * 2);
                DeviceBuffer ldout(env.context.device(), std::size_t(LN) * LT * 2);
                DeviceBuffer ldws(env.context.device(), std::max<std::size_t>(256, lws));
                ldx.copy_from_host(lhx.data(), ldx.size());
                Tensor ltx(ldx.span(), DType::BF16, {LK, LT});
                Tensor ltout(ldout.span(), DType::BF16, {LN, LT});
                MemoryArena larena(ldws.span());
                ops::linear(ltx, lw, ltout, ops::LinearPolicy::A16Only, larena, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> lgot(std::size_t(LN) * LT);
                CUDA_CHECK(cudaMemcpy(lgot.data(), ldout.data(), ldout.size(),
                                      cudaMemcpyDeviceToHost));
                for (int t = 0; t < LT; ++t) {
                    for (int r : check_rows) {
                        const float gv =
                            ninfer::test::bf16_to_f32(lgot[std::size_t(t) * LN + r]);
                        if (!std::isfinite(gv) || std::fabs(gv - 1.0F) > 1e-2F) {
                            std::cerr << "volta packed prepared_qpn 248320x2048 T=5 t=" << t
                                      << " r=" << r << " got=" << gv << " expected=1.0\n";
                            ++failures;
                            break;
                        }
                    }
                }

                // Turn 16 P1 #1: switchable DecodeGraphSection capture, disable/enable, and replay
                // on predecoded 248320x2048 FP8 LM head at T=48 (must emit zero cudaMemsetAsync).
                {
                    constexpr int LT_G = 48;
                    std::vector<std::uint16_t> ghx(std::size_t(LT_G) * LK,
                                                   ninfer::test::f32_to_bf16(0.0F));
                    for (int t = 0; t < LT_G; ++t) {
                        ghx[std::size_t(t) * LK + 0] =
                            ninfer::test::f32_to_bf16(std::ldexp(1.0F, 26));
                        ghx[std::size_t(t) * LK + 16] = ninfer::test::f32_to_bf16(1.0F);
                        ghx[std::size_t(t) * LK + 32] =
                            ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 26));
                    }
                    const std::size_t gws = ops::linear_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, LN, LK, ops::LinearPolicy::A16Only, LT_G, LT_G);
                    DeviceBuffer gdx(env.context.device(), ghx.size() * 2);
                    DeviceBuffer gdout(env.context.device(), std::size_t(LN) * LT_G * 2);
                    DeviceBuffer gdws(env.context.device(), std::max<std::size_t>(256, gws));
                    gdx.copy_from_host(ghx.data(), gdx.size());
                    Tensor gtx(gdx.span(), DType::BF16, {LK, LT_G});
                    Tensor gtout(gdout.span(), DType::BF16, {LN, LT_G});
                    MemoryArena garena(gdws.span());

                    DecodeGraphDefinition def;
                    DecodeGraphSection section;
                    def.capture(exec.stream(), [&] {
                        section.capture(exec.stream(), [&] {
                            garena.reset();
                            ops::linear(gtx, lw, gtout, ops::LinearPolicy::A16Only, garena, exec);
                        });
                    });
                    DecodeGraphExecutable graph;
                    graph.instantiate(def);

                    const std::vector<std::uint16_t> poison(std::size_t(LN) * LT_G, 0xdeadu);
                    gdout.copy_from_host(poison.data(), gdout.size());
                    section.set_enabled(graph, false);
                    graph.launch(exec.stream());
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> ggot(std::size_t(LN) * LT_G);
                    CUDA_CHECK(cudaMemcpy(ggot.data(), gdout.data(), gdout.size(),
                                          cudaMemcpyDeviceToHost));
                    for (int t : {0, 23, 47}) {
                        for (int r : check_rows) {
                            if (ggot[std::size_t(t) * LN + r] != 0xdeadu) {
                                std::cerr << "volta turn16-P1#1 disabled LM-head T=48 wrote row="
                                          << r << " t=" << t << '\n';
                                ++failures;
                                break;
                            }
                        }
                    }

                    section.set_enabled(graph, true);
                    graph.launch(exec.stream());
                    ninfer::test::cuda_synchronize(exec.stream());
                    CUDA_CHECK(cudaMemcpy(ggot.data(), gdout.data(), gdout.size(),
                                          cudaMemcpyDeviceToHost));
                    for (int t : {0, 23, 47}) {
                        for (int r : check_rows) {
                            const float gv =
                                ninfer::test::bf16_to_f32(ggot[std::size_t(t) * LN + r]);
                            if (!std::isfinite(gv) || std::fabs(gv - 1.0F) > 1e-2F) {
                                std::cerr << "volta turn16-P1#1 re-enabled LM-head T=48 t=" << t
                                          << " r=" << r << " got=" << gv << " expected=1.0\n";
                                ++failures;
                                break;
                            }
                        }
                    }
                }
            }

            // Turn 16 P1 #2: normalized error overflow (ill-conditioned row 0 >> well row 1 max_y)
            // on packed FP8 2048x2048 T=5 must not silently accept 20% relative error (2^50 vs
            // exact 1.25 * 2^50).
            {
                constexpr int ON = 2048;
                constexpr int OK = 2048;
                constexpr int OT = 5;
                auto opacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, ON, OK, 9622U);
                std::fill(opacked.payload.begin(),
                          opacked.payload.begin() + std::size_t(ON) * OK, std::uint8_t(0));
                for (int r = 0; r < ON; ++r) {
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        opacked.payload, opacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                opacked.payload[std::size_t(0) * OK + 0] = 0x38u; // 1.0
                opacked.payload[std::size_t(0) * OK + 1] = 0x38u; // 1.0
                ninfer::test::quantized_weight::detail::store_u16_le(
                    opacked.payload, opacked.scale_plane_offset + 0,
                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, 80)));
                opacked.payload[std::size_t(1) * OK + 2] = 0x78u; // 256.0
                ninfer::test::quantized_weight::detail::store_u16_le(
                    opacked.payload, opacked.scale_plane_offset + 2,
                    ninfer::test::f32_to_bf16(std::ldexp(1.0F, -65)));

                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer odw(env.context.device(), opacked.payload.size());
                odw.copy_from_host(opacked.payload.data(), opacked.payload.size());
                Weight ow = opacked.device_weight(odw.span());
                ops::volta_prepack_fp8_qpn(ow, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> ohx(std::size_t(OT) * OK, 0);
                for (int t = 0; t < OT; ++t) {
                    ohx[std::size_t(t) * OK + 0] =
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, -30));
                    ohx[std::size_t(t) * OK + 1] =
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, -32));
                    ohx[std::size_t(t) * OK + 2] =
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, -22));
                }
                const std::size_t ows = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, ON, OK, ops::LinearPolicy::A16Only, OT, OT);
                DeviceBuffer odx(env.context.device(), ohx.size() * 2);
                DeviceBuffer odout(env.context.device(), std::size_t(ON) * OT * 2);
                DeviceBuffer odws(env.context.device(), std::max<std::size_t>(256, ows));
                odx.copy_from_host(ohx.data(), odx.size());
                Tensor otx(odx.span(), DType::BF16, {OK, OT});
                Tensor otout(odout.span(), DType::BF16, {ON, OT});
                MemoryArena oarena(odws.span());
                ops::linear(otx, ow, otout, ops::LinearPolicy::A16Only, oarena, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                std::vector<std::uint16_t> ogot(std::size_t(ON) * OT);
                CUDA_CHECK(cudaMemcpy(ogot.data(), odout.data(), odout.size(),
                                      cudaMemcpyDeviceToHost));
                const float exp_r0 = std::ldexp(1.25F, 50);
                const float exp_r1 = std::ldexp(1.0F, -79);
                for (int t = 0; t < OT; ++t) {
                    const float g0 = ninfer::test::bf16_to_f32(ogot[std::size_t(t) * ON + 0]);
                    const float g1 = ninfer::test::bf16_to_f32(ogot[std::size_t(t) * ON + 1]);
                    if (!std::isfinite(g0) || std::fabs(g0 - exp_r0) > std::ldexp(1.0F, 43)) {
                        std::cerr << "volta turn16-P1#2 norm-overflow t=" << t << " r=0 got=" << g0
                                  << " expected=" << exp_r0 << '\n';
                        ++failures;
                        break;
                    }
                    if (!std::isfinite(g1) || std::fabs(g1 - exp_r1) > std::ldexp(1.0F, -85)) {
                        std::cerr << "volta turn16-P1#2 norm-overflow t=" << t << " r=1 got=" << g1
                                  << " expected=" << exp_r1 << '\n';
                        ++failures;
                        break;
                    }
                }
            }

            // Turn 16 P1 #3: two-level predecoded GEMM BF16 overflow midpoint crossing
            // (B = 2^128 - 2^119) across independent 64-element accumulation intervals at
            // T={48, 96, 97, 128} for both positive and negative signs (< B, == B, > B).
            {
                constexpr int BN = 2048;
                constexpr int BK = 4096;
                auto bpacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, BN, BK, 9623U);
                std::fill(bpacked.payload.begin(),
                          bpacked.payload.begin() + std::size_t(BN) * BK, std::uint8_t(0));
                for (int r = 0; r < BN; ++r) {
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        bpacked.payload, bpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(1.0F));
                }
                const int k_pos_all[8] = {0, 64, 128, 192, 256, 320, 384, 448};
                const int row_taps[6]  = {8, 8, 7, 7, 6, 6}; // >B (+,-), ==B (+,-), <B (+,-)
                const std::uint16_t exp_bits[6] = {0x7f80u, 0xff80u, 0x7f80u,
                                                   0xff80u, 0x7f7fu, 0xff7fu};
                for (int r = 0; r < 6; ++r) {
                    for (int j = 0; j < row_taps[r]; ++j)
                        bpacked.payload[std::size_t(r) * BK + k_pos_all[j]] = 0x38u; // 1.0
                    const float sc = (r % 2 == 0) ? std::ldexp(1.0F, 126) : -std::ldexp(1.0F, 126);
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        bpacked.payload, bpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(sc));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer bdw(env.context.device(), bpacked.payload.size());
                bdw.copy_from_host(bpacked.payload.data(), bpacked.payload.size());
                Weight bw = bpacked.device_weight(bdw.span());
                ops::volta_prepack_fp8_qpn(bw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                for (int BT : {48, 96, 97, 128}) {
                    std::vector<std::uint16_t> bhx(std::size_t(BT) * BK, 0);
                    for (int t = 0; t < BT; ++t) {
                        const std::size_t base = std::size_t(t) * BK;
                        bhx[base + 0]          = ninfer::test::f32_to_bf16(4.0F);
                        bhx[base + 64]         = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, -7));
                        bhx[base + 128]        = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, -22));
                        for (int j = 3; j < 8; ++j) {
                            bhx[base + k_pos_all[j]] =
                                ninfer::test::f32_to_bf16(std::ldexp(1.0F, -24));
                        }
                    }
                    const std::size_t bws = ops::linear_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, BN, BK, ops::LinearPolicy::A16Only, BT, BT);
                    DeviceBuffer bdx(env.context.device(), bhx.size() * 2);
                    DeviceBuffer bdout(env.context.device(), std::size_t(BN) * BT * 2);
                    DeviceBuffer bdws(env.context.device(), std::max<std::size_t>(256, bws));
                    bdx.copy_from_host(bhx.data(), bdx.size());
                    Tensor btx(bdx.span(), DType::BF16, {BK, BT});
                    Tensor btout(bdout.span(), DType::BF16, {BN, BT});
                    MemoryArena barena(bdws.span());
                    ops::linear(btx, bw, btout, ops::LinearPolicy::A16Only, barena, exec);
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> bgot(std::size_t(BN) * BT);
                    CUDA_CHECK(cudaMemcpy(bgot.data(), bdout.data(), bdout.size(),
                                          cudaMemcpyDeviceToHost));
                    for (int t = 0; t < BT; ++t) {
                        for (int r = 0; r < 6; ++r) {
                            const std::uint16_t got = bgot[std::size_t(t) * BN + r];
                            if (got != exp_bits[r]) {
                                std::cerr << "volta turn16-P1#3 ovf-midpoint T=" << BT
                                          << " t=" << t << " r=" << r << " got=0x" << std::hex
                                          << got << " expected=0x" << exp_bits[r] << std::dec
                                          << '\n';
                                ++failures;
                                t = BT;
                                break;
                            }
                        }
                    }
                }
            }

            // Turn 18 P1 #1 Counterexample B: HMMA.884 128-element inner alignment truncation
            // crossing BF16 overflow midpoint (2048x4096, T={48,128} eager & captured,
            // x[0]=2 w[0]=1, x[1..127]=255*2^-21 w[1..127]=2^-9, x[128]=-1/16 w[128]=1/16,
            // x[129]=-1/256 w[129]=1/256, row_scale=2^127 -> exact 0x7f80, NOT 0x7f7f).
            {
                constexpr int BN = 2048;
                constexpr int BK = 4096;
                auto bpacked     = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, BN, BK, 9629U);
                std::fill(bpacked.payload.begin(),
                          bpacked.payload.begin() + std::size_t(BN) * BK, std::uint8_t(0));
                for (int r = 0; r < BN; ++r) {
                    bpacked.payload[std::size_t(r) * BK + 0] = 0x38u; // 1.0
                    for (int j = 1; j <= 127; ++j)
                        bpacked.payload[std::size_t(r) * BK + j] = 0x01u; // 2^-9
                    bpacked.payload[std::size_t(r) * BK + 128] = 0x18u;   // 1/16
                    bpacked.payload[std::size_t(r) * BK + 129] = 0x02u;   // 1/256
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        bpacked.payload, bpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, 127)));
                }
                auto& env       = ninfer::test::cuda_environment();
                const auto exec = env.context.execution_view();
                DeviceBuffer bdw(env.context.device(), bpacked.payload.size());
                bdw.copy_from_host(bpacked.payload.data(), bpacked.payload.size());
                Weight bw = bpacked.device_weight(bdw.span());
                ops::volta_prepack_fp8_qpn(bw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                const float small_x = 255.0F * std::ldexp(1.0F, -21);
                for (int BT : {48, 128}) {
                    std::vector<std::uint16_t> bhx(std::size_t(BT) * BK, 0);
                    for (int t = 0; t < BT; ++t) {
                        const std::size_t base = std::size_t(t) * BK;
                        bhx[base + 0]          = ninfer::test::f32_to_bf16(2.0F);
                        for (int j = 1; j <= 127; ++j)
                            bhx[base + j] = ninfer::test::f32_to_bf16(small_x);
                        bhx[base + 128] = ninfer::test::f32_to_bf16(-1.0F / 16.0F);
                        bhx[base + 129] = ninfer::test::f32_to_bf16(-1.0F / 256.0F);
                    }
                    const std::size_t bws = ops::linear_workspace_capacity_bytes(
                        QType::FP8_E4M3FN_ROW_BF16, BN, BK, ops::LinearPolicy::A16Only, BT, BT);
                    DeviceBuffer bdx(env.context.device(), bhx.size() * 2);
                    DeviceBuffer bdout(env.context.device(), std::size_t(BN) * BT * 2);
                    DeviceBuffer bdws(env.context.device(), std::max<std::size_t>(256, bws));
                    bdx.copy_from_host(bhx.data(), bdx.size());
                    Tensor btx(bdx.span(), DType::BF16, {BK, BT});
                    Tensor btout(bdout.span(), DType::BF16, {BN, BT});
                    for (int mode = 0; mode < 2; ++mode) {
                        const bool captured = (mode == 1);
                        // Poison output buffer before each mode so captured cannot inherit eager.
                        CUDA_CHECK(cudaMemsetAsync(bdout.data(), 0, bdout.size(), exec.stream()));
                        ninfer::test::cuda_synchronize(exec.stream());
                        MemoryArena barena(bdws.span());
                        if (!captured) {
                            ops::linear(btx, bw, btout, ops::LinearPolicy::A16Only, barena, exec);
                        } else {
                            cudaGraph_t graph        = nullptr;
                            cudaGraphExec_t graph_ex = nullptr;
                            CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                              cudaStreamCaptureModeThreadLocal));
                            ops::linear(btx, bw, btout, ops::LinearPolicy::A16Only, barena, exec);
                            CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                            CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                            CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                            ninfer::test::cuda_synchronize(exec.stream());
                            CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                            CUDA_CHECK(cudaGraphDestroy(graph));
                        }
                        ninfer::test::cuda_synchronize(exec.stream());
                        std::vector<std::uint16_t> bgot(std::size_t(BN) * BT);
                        CUDA_CHECK(cudaMemcpy(bgot.data(), bdout.data(), bdout.size(),
                                              cudaMemcpyDeviceToHost));
                        for (int idx = 0; idx < BN * BT; ++idx) {
                            if (bgot[idx] != 0x7f80u) {
                                std::cerr << "volta turn18-P1#1 ovf-midpoint-alignment T=" << BT
                                          << " captured=" << captured << " idx=" << idx
                                          << " got=0x" << std::hex << bgot[idx]
                                          << " expected=0x7f80" << std::dec << '\n';
                                ++failures;
                                break;
                            }
                        }
                    }
                }
            }

            constexpr int N = 16384;
            constexpr int K = 5120;
            auto packed = ninfer::test::quantized_weight::make_patterned_weight(
                QType::FP8_E4M3FN_ROW_BF16, N, K, 9401U);
            std::fill(packed.payload.begin(), packed.payload.begin() + std::size_t(N) * K,
                      std::uint8_t(0));
            for (int r = 0; r < N; ++r) {
                ninfer::test::quantized_weight::detail::store_u16_le(
                    packed.payload, packed.scale_plane_offset + 2 * r,
                    ninfer::test::f32_to_bf16(1.0F));
            }
            // Row 0: unit weights (+1.0 = 0x38) at k={0, 1, 2, 17, 32}, scale = 1.0 (Finding 2)
            for (int k : {0, 1, 2, 17, 32}) packed.payload[std::size_t(0) * K + k] = 0x38u;
            // Row 1 & 2: FP8 NaN codes 0x7f / 0xff at k=0, scale = 1.0 (Finding 4)
            packed.payload[std::size_t(1) * K + 0] = 0x7fu;
            packed.payload[std::size_t(2) * K + 0] = 0xffu;
            // Row 3: FP8 4.0 (0x48) at k=0, row_scale = 0.25 (Finding 5: 2^126 * 4 * 0.25 = 2^126)
            packed.payload[std::size_t(3) * K + 0] = 0x48u;
            ninfer::test::quantized_weight::detail::store_u16_le(
                packed.payload, packed.scale_plane_offset + 2 * 3,
                ninfer::test::f32_to_bf16(0.25F));
            // Row 4: Turn 2 #1 repeated 16-element intra-chunk cancellation across K=5120
            // (320 chunks * 2 * 2^-18 * 3.75 = 75/8192 ~= 0.00915527).
            for (int k = 0; k < K; k += 16) {
                packed.payload[std::size_t(4) * K + k + 0]  = 0x7eu; // 448.0
                packed.payload[std::size_t(4) * K + k + 4]  = 0x47u; // 3.75
                packed.payload[std::size_t(4) * K + k + 8]  = 0x47u; // 3.75
                packed.payload[std::size_t(4) * K + k + 12] = 0x7eu; // 448.0
            }

            auto& env       = ninfer::test::cuda_environment();
            const auto exec = env.context.execution_view();
            DeviceBuffer dw(env.context.device(), packed.payload.size());
            dw.copy_from_host(packed.payload.data(), packed.payload.size());
            Weight w = packed.device_weight(dw.span());
            ops::volta_prepack_fp8_qpn(w, exec);
            ninfer::test::cuda_synchronize(exec.stream());

            for (int T : {17, 33, 96, 97}) {
                std::vector<std::uint16_t> hx(std::size_t(T) * K,
                                              ninfer::test::f32_to_bf16(0.0F));
                // Token 0: inter-chunk cancellation x[0]=2^30, x[17]=1, x[32]=-2^30 -> row 0 = 1
                hx[0 * K + 0]  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 30));
                hx[0 * K + 17] = ninfer::test::f32_to_bf16(1.0F);
                hx[0 * K + 32] = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 30));
                // Token 1: intermediate overflow x[0]=2^126 -> row 3 = 2^126, rows 1,2 = NaN
                hx[1 * K + 0] = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 126));
                // Token 2: Turn 2 #1 repeated 16-element intra-chunk cancellation -> row 4 = 75/8192
                const float tiny18 = std::ldexp(1.0F, -18);
                for (int k = 0; k < K; k += 16) {
                    hx[2 * K + k + 0]  = ninfer::test::f32_to_bf16(1.0F);
                    hx[2 * K + k + 4]  = ninfer::test::f32_to_bf16(tiny18);
                    hx[2 * K + k + 8]  = ninfer::test::f32_to_bf16(tiny18);
                    hx[2 * K + k + 12] = ninfer::test::f32_to_bf16(-1.0F);
                }
                // Token 3: Turn 2 #2 extreme exponent span x[0]=2^60, x[1]=-2^60, x[32]=1 -> row 0 = 1
                hx[3 * K + 0]  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 60));
                hx[3 * K + 1]  = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 60));
                hx[3 * K + 32] = ninfer::test::f32_to_bf16(1.0F);
                // Token T-1: intra-chunk cancellation x[0]=2^30, x[1]=1, x[2]=-2^30 -> row 0 = 1
                const std::size_t tl = std::size_t(T - 1) * K;
                hx[tl + 0]           = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 30));
                hx[tl + 1]           = ninfer::test::f32_to_bf16(1.0F);
                hx[tl + 2]           = ninfer::test::f32_to_bf16(-std::ldexp(1.0F, 30));

                const std::size_t ws_bytes = ops::linear_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, ops::LinearPolicy::A16Only, T, T);
                DeviceBuffer dx(env.context.device(), hx.size() * 2);
                DeviceBuffer dout(env.context.device(), std::size_t(N) * T * 2);
                DeviceBuffer dws(env.context.device(), std::max<std::size_t>(256, ws_bytes));
                dx.copy_from_host(hx.data(), dx.size());
                Tensor tx(dx.span(), DType::BF16, {K, T});
                Tensor tout(dout.span(), DType::BF16, {N, T});
                const int modes = (T >= 96) ? 2 : 1;
                for (int mode = 0; mode < modes; ++mode) {
                    const bool captured = (mode == 1);
                    CUDA_CHECK(cudaMemsetAsync(dout.data(), 0, dout.size(), exec.stream()));
                    MemoryArena arena(dws.span());
                    if (!captured) {
                        ops::linear(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                    } else {
                        cudaGraph_t graph        = nullptr;
                        cudaGraphExec_t graph_ex = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                          cudaStreamCaptureModeThreadLocal));
                        ops::linear(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                        CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                        CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                        ninfer::test::cuda_synchronize(exec.stream());
                        CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                        CUDA_CHECK(cudaGraphDestroy(graph));
                    }
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> got(std::size_t(N) * T);
                    CUDA_CHECK(
                        cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                    const float g0_t0  = ninfer::test::bf16_to_f32(got[0 * N + 0]);
                    const float g1_t0  = ninfer::test::bf16_to_f32(got[0 * N + 1]);
                    const float g2_t0  = ninfer::test::bf16_to_f32(got[0 * N + 2]);
                    const float g3_t1  = ninfer::test::bf16_to_f32(got[1 * N + 3]);
                    const float g4_t2  = ninfer::test::bf16_to_f32(got[2 * N + 4]);
                    const float g0_t3  = ninfer::test::bf16_to_f32(got[3 * N + 0]);
                    const float g0_tl  = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N + 0]);
                    const float exp126 = std::ldexp(1.0F, 126);
                    const float exp_r4 = 75.0F / 8192.0F;
                    if (!std::isfinite(g0_t0) || std::fabs(g0_t0 - 1.0F) > 1e-2F ||
                        !std::isnan(g1_t0) || !std::isnan(g2_t0) || !std::isfinite(g3_t1) ||
                        std::fabs(g3_t1 - exp126) > exp126 * 0.01F || !std::isfinite(g4_t2) ||
                        std::fabs(g4_t2 - exp_r4) > exp_r4 * 0.02F || !std::isfinite(g0_t3) ||
                        std::fabs(g0_t3 - 1.0F) > 1e-2F || !std::isfinite(g0_tl) ||
                        std::fabs(g0_tl - 1.0F) > 1e-2F) {
                        std::cerr << "volta fp8 adversarial T=" << T << " captured=" << captured
                                  << " g0_t0=" << g0_t0 << " g1_t0=" << g1_t0 << " g2_t0=" << g2_t0
                                  << " g3_t1=" << g3_t1 << " g4_t2=" << g4_t2 << " g0_t3=" << g0_t3
                                  << " g0_tl=" << g0_tl << '\n';
                        ++failures;
                    }
                }
            }
            return failures;
        });
#endif

    run_fp8_a16(suite);
    run_fp8_wide_activation(suite);
    run_fp8_a8(suite);
    constexpr auto fp8    = QType::FP8_E4M3FN_ROW_BF16;
    using Policy          = ops::LinearPolicy;
    const auto add_narrow = [&](int k, std::initializer_list<int> a16,
                                std::initializer_list<int> a8, int max_tokens, int a4_tokens,
                                int graph_tokens) {
        std::vector<Invocation> calls{{1, CallForm::A16Convenience},
                                      {a4_tokens, CallForm::Policy, Policy::AllowA4, true}};
        for (int t : a16) calls.push_back({t});
        for (int t : a8) calls.push_back({t, CallForm::Policy, Policy::AllowA8, t == graph_tokens});
        add_shape(suite, fp8, ActivationRecipe::Hashed, make_fp8_weight,
                  {2048, k, 883U, Comparison::Sampled, true, calls, ActivationPattern::Dense,
                   nullptr, nullptr, nullptr, 0, 256});
        add_workspace_cases(suite, fp8, 2048, k, max_tokens);
    };
    add_narrow(2048, {7, 16, 32, 64, 80, 104, 193, 320, 448, 640, 896, 4096, 8192, 16384},
               {32, 33, 48, 49, 64, 96, 128, 320, 448, 640, 1408, 2560, 6144, 8192, 16384}, 16384,
               65, 96);
    add_narrow(4096, {7, 16, 32, 40, 48, 64, 80, 104, 112, 128, 192, 193, 320, 448, 640, 896, 4096},
               {32, 33, 40, 41, 64, 96, 128, 192, 320, 640, 1792, 2560, 4096}, 4096, 41, 41);

    std::vector<Invocation> vocabulary{
        {1, CallForm::A16Convenience},
        {4},
        {8},
        {9},
        {17, CallForm::Policy, Policy::AllowA8, true},
        {48, CallForm::Policy, Policy::AllowA8},
        {128, CallForm::Policy, Policy::AllowA8},
        {161, CallForm::Policy, Policy::AllowA8, true},
        {288, CallForm::Policy, Policy::AllowA4},
        {8192, CallForm::Policy, Policy::AllowA8},
    };
    for (int t :
         {16, 32, 33, 64, 65, 96, 97, 128, 129, 160, 192, 193, 224, 225, 256, 257, 289, 4096})
        vocabulary.push_back({t, CallForm::Policy, Policy::A16Only, t == 224 || t == 289});
    add_shape(suite, fp8, ActivationRecipe::Hashed, make_fp8_weight,
              {248320, 2048, 887U, Comparison::Sampled, false, vocabulary});
    add_workspace_cases(suite, fp8, 248320, 2048, 8192);

#if NINFER_TARGET_RTX5090
    const std::vector<Invocation> a16{
        {1, CallForm::A16Convenience}, {2}, {16}, {24}, {32}, {64}, {128}, {2048}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
              {14976, 5120, 861U, Comparison::Sampled, true, a16});
    const std::vector<Invocation> a8{{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {17, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {32, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {64, CallForm::Policy, ops::LinearPolicy::AllowA4},
                                     {128, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {1536, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {512, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {2048, CallForm::Policy, ops::LinearPolicy::AllowA8}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14976, 5120, 863U, Comparison::Sampled, true, a8});
    const std::vector<Invocation> tail{{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14976, 5120, 865U, Comparison::Sampled, true, tail, ActivationPattern::KTail});
    add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, 14976, 5120);
    const std::vector<Invocation> stem_a16{
        {1, CallForm::A16Convenience}, {2}, {16}, {24}, {32}, {64}, {128}, {2048}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks, make_fp8_weight,
              {5120, 5120, 875U, Comparison::Sampled, true, stem_a16});
    const std::vector<Invocation> stem_a8{
        {16, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {17, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {32, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA4},
        {128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {2048, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {4096, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 5120, 877U, Comparison::Sampled, true, stem_a8});
    const std::vector<Invocation> stem_tail{
        {2052, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    add_shape(suite, QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 5120, 879U, Comparison::Sampled, true, stem_tail, ActivationPattern::KTail});
    add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, 5120, 5120);
#endif
}
