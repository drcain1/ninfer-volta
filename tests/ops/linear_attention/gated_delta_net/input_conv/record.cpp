#include "support.h"
#include "../control/support.h"
#include "ninfer/ops/gdn_input_conv.h"

#include "cuda_fixture.h"
#include "ops/state_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::input_projection;

namespace {

int verify_projection(const gdn_input_conv::Weights& weights, const gdn_input_conv::RecordCase& c,
                      const std::vector<float>& x, const std::vector<std::uint16_t>& conv_weight,
                      const std::vector<std::uint16_t>& history, const std::vector<int>& slots,
                      const std::vector<int>& valid, const GuardedBf16Tensor& record,
                      const GuardedBf16Tensor& query, const GuardedBf16Tensor& key,
                      const GuardedBf16Tensor& value, const GuardedBf16Tensor& z) {
    const auto p         = weights.profile;
    const int value_rows = p.value_rows(), channels = 2 * p.qk_rows + value_rows;
    // Keep the original 7- and 32-point samples within a denser A4 grid
    // so normwise quantization error is measured across more channels.
    const int sample_count  = c.policy == ops::LinearPolicy::AllowA4 ? 187 : c.width <= 4 ? 32 : 7;
    const std::string label = std::string(p.name) + " T=" + std::to_string(c.width) +
                              " B=" + std::to_string(c.batch) + " " +
                              gdn_input_conv::policy_name(c.policy);
    const auto& criterion = gdn_input_conv::projection_conv_criterion(p, c.policy);
    const auto projected  = record.bits();
    const auto z_bits     = z.bits();
    std::vector<double> record_actual, record_expected, z_actual, z_expected;
    int failures     = 0;
    int channel_base = 0;
    for (const auto* part : {&query, &key, &value}) {
        const int rows    = part == &value ? value_rows : p.qk_rows;
        const auto actual = part->bits();
        std::vector<double> expected_values, actual_values;
        for (int b = 0; b < c.batch; ++b) {
            const auto column = std::size_t(b) * c.width;
            for (const int row : sampled_rows(rows, sample_count)) {
                const int channel = channel_base + row;
                const auto start  = std::size_t(slots[b]) * 3 * channels + channel;
                double h0         = bf16_to_f32(history[start]);
                double h1         = bf16_to_f32(history[start + channels]);
                double h2         = bf16_to_f32(history[start + 2 * channels]);
                for (int t = 0; t < valid[b]; ++t) {
                    const auto physical = column + t;
                    const double latest = weights.project(channel, x.data() + physical * p.hidden);
                    const double convolution =
                        bf16_to_f32(conv_weight[channel]) * h0 +
                        bf16_to_f32(conv_weight[channel + channels]) * h1 +
                        bf16_to_f32(conv_weight[channel + 2 * channels]) * h2 +
                        bf16_to_f32(conv_weight[channel + 3 * channels]) * latest;
                    expected_values.push_back(convolution / (1.0 + std::exp(-convolution)));
                    actual_values.push_back(bf16_to_f32(actual[physical * rows + row]));
                    record_expected.push_back(latest);
                    record_actual.push_back(bf16_to_f32(projected[physical * channels + channel]));
                    h0 = h1;
                    h1 = h2;
                    h2 = latest;
                }
            }
            for (int t = valid[b]; t < c.width; ++t) {
                const auto first = actual.begin() + (column + t) * rows;
                if (!std::all_of(first, first + rows, [](auto word) { return word == 0; })) {
                    std::cerr << p.name << " invalid Q/K/V tail differs from BF16 +0\n";
                    return failures + 1;
                }
            }
        }
        if (!expected_values.empty())
            failures += verify_reduction(label + (part == &query ? " query"
                                                  : part == &key ? " key"
                                                                 : " value"),
                                         actual_values, expected_values, criterion);
        channel_base += rows;
    }
    for (int b = 0; b < c.batch; ++b) {
        for (int t = 0; t < c.width; ++t) {
            const auto column = std::size_t(b) * c.width + t;
            for (const auto row : sampled_rows(value_rows, sample_count)) {
                z_expected.push_back(weights.project(channels + row, x.data() + column * p.hidden));
                z_actual.push_back(bf16_to_f32(z_bits[column * value_rows + row]));
            }
            if (t < valid[b]) {
                const auto first = projected.begin() + column * channels;
                if (!std::all_of(first, first + channels, [](std::uint16_t word) {
                        return std::isfinite(bf16_to_f32(word));
                    })) {
                    std::cerr << p.name << " non-finite valid convolution record\n";
                    return failures + 1;
                }
            }
        }
    }
    if (!record_expected.empty())
        failures += verify_reduction(label + " projected history", record_actual, record_expected,
                                     criterion);
    failures += verify_reduction(label + " z", z_actual, z_expected, criterion);
    return failures;
}

} // namespace

namespace ninfer::test::gdn_input_conv {

int run_record(Weights& weights, const RecordCase& c) {
    const auto p          = weights.profile;
    const auto projection = weights.projection(c.policy);
    const int width = c.width, batch = c.batch, columns = width * batch;
    const int value_rows = p.value_rows(), channels = 2 * p.qk_rows + value_rows;
    const bool dense           = c.valid.empty();
    auto valid_columns         = dense ? std::vector<int>(batch, width) : c.valid;
    constexpr int source_slots = 8;
    auto activation            = make_bf16_activation(p.hidden, columns, c.seed);
    auto conv_values           = std::vector<float>(4 * channels);
    fill_uniform(conv_values, c.seed + 1, -.02F, .02F);
    auto state_values = std::vector<float>(std::size_t(channels) * 3 * source_slots);
    fill_uniform(state_values, c.seed + 2, -.05F, .05F);
    const auto conv_weight_bits = bf16_bits(conv_values);
    const auto state_before     = bf16_bits(state_values);
    auto device_x               = to_device_bf16(activation);
    auto device_conv_weight     = to_device(conv_weight_bits);
    auto state                  = to_device(state_before);
    auto device_valid           = dense ? DeviceBuffer{} : to_device(valid_columns);
    const Tensor x(device_x.span(), DType::BF16, {p.hidden, width, batch});
    const Tensor conv_weight(device_conv_weight.span(), DType::BF16, {channels, 4});
    const Tensor history_tensor(state.span(), DType::BF16, {channels, 3, source_slots});
    RecordStateFixture history(history_tensor, 2);
    const Tensor valid = dense ? Tensor{} : Tensor(device_valid.span(), DType::I32, {batch});
    std::vector<int> slots(batch);
    for (int b = 0; b < batch; ++b) slots[b] = (3 * b + 7) % source_slots;
    const auto selectors = [&] {
        auto offsets = history.record_offsets(slots);
        for (int b = 0; b < batch; ++b)
            if (!valid_columns[b]) offsets[b] = -1;
        return offsets;
    };
    auto initial_offsets = selectors();
    auto device_initial  = to_device(initial_offsets);
    const Tensor initial(device_initial.span(), DType::I64, {batch});

    GuardedBf16Tensor query(p.qk_rows, columns), key(p.qk_rows, columns);
    GuardedBf16Tensor value(value_rows, columns), z(value_rows, columns), record(channels, columns);
    auto conv_record = record.tensor().view({channels, width, batch});
    const ops::GdnConvOutputs outputs{query.tensor().view({p.qk_rows, width, batch}),
                                      key.tensor().view({p.qk_rows, width, batch}),
                                      value.tensor().view({value_rows, width, batch}),
                                      z.tensor().view({value_rows, width, batch})};
    std::optional<gdn_control::Fixture> ctrl;
    if (c.combined) ctrl.emplace(gdn_control::Profile{32, 2048}, gdn_control::Case{columns}, false);
    const auto capacity =
        ctrl ? ops::gdn_input_proj_conv_control_workspace_capacity_bytes(
                   ops::projection_profile(projection),
                   ops::projection_profile(ctrl->weights.prepared), batch, width, width)
             : ops::gdn_input_proj_conv_record_workspace_capacity_bytes(projection, batch, width,
                                                                        width);
    auto& context = cuda_environment().context;
    DeviceBuffer scratch(context.device(), std::max<std::size_t>(256, capacity));
    MemoryArena workspace(scratch.span());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto execution = context.execution_view(stream);
    cuda_synchronize();
    const auto launch = [&] {
        if (ctrl)
            return ops::gdn_input_proj_conv_control(
                x, projection, conv_weight, history.view(initial), conv_record, valid, outputs,
                {ctrl->weights.prepared, ctrl->a_log_tensor, ctrl->dt_bias_tensor, ctrl->outputs},
                workspace, execution);
        ops::gdn_input_proj_conv_record(x, projection, conv_weight, history.view(initial), valid,
                                        outputs, conv_record, workspace, execution);
    };
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto activation_bits = bf16_bits(activation);
    if (width == 2 || (width == 4 && batch == 8) || width == 9 || width == 10 || width == 16) {
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        activation      = make_bf16_activation(p.hidden, columns, c.seed + 19);
        activation_bits = bf16_bits(activation);
        CUDA_CHECK(cudaMemcpyAsync(device_x.data(), activation_bits.data(), x.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        if (!dense) {
            if (valid_columns[0]) valid_columns[0] = 1;
            CUDA_CHECK(cudaMemcpyAsync(device_valid.data(), valid_columns.data(), valid.bytes(),
                                       cudaMemcpyHostToDevice, stream));
        }
        for (auto& slot : slots) slot = (slot + 1) % source_slots;
        initial_offsets = selectors();
        CUDA_CHECK(cudaMemcpyAsync(device_initial.data(), initial_offsets.data(), initial.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        for (auto* tensor : {&query, &key, &value, &z, &record}) tensor->repaint(stream);
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));

    int failures = verify_projection(weights, c, activation, conv_weight_bits, state_before, slots,
                                     valid_columns, record, query, key, value, z);
    if (ctrl) {
        ctrl->x = activation;
        failures += gdn_control::verify_projection("record controls", *ctrl,
                                                   gdn_control::projection_reference(*ctrl));
    }
    history.copy_back();
    failures += history.verify_guards("record history");
    failures += verify_preserved("record source history", state, state_before);
    failures += verify_preserved("record x", device_x, activation_bits);
    failures += verify_preserved("record conv weight", device_conv_weight, conv_weight_bits);
    failures += verify_preserved("record initial offsets", device_initial, initial_offsets);
    if (!dense) failures += verify_preserved("record valid columns", device_valid, valid_columns);
    for (const auto* tensor : {&query, &key, &value, &z, &record})
        failures += tensor->verify_guards("projection record");
    if (workspace.used() != 0 || workspace.peak_used() > capacity) {
        std::cerr << p.name << " record workspace query/execution mismatch\n";
        ++failures;
    }
    return failures;
}

#if NINFER_TARGET_V100
int run_v100_qpn_adversarial() {
    constexpr int kHidden    = 2048;
    constexpr int kQkRows    = 2048;
    constexpr int kValueRows = 4096;
    constexpr int kChannels  = 2 * kQkRows + kValueRows; // 8192
    constexpr int kTotalRows = kChannels + kValueRows;   // 12288

    auto packed = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kTotalRows,
                                                          kHidden, 9311U);
    std::fill(packed.payload.begin(), packed.payload.begin() + std::size_t(kTotalRows) * kHidden,
              std::uint8_t(0));
    for (int r = 0; r < kTotalRows; ++r) {
        quantized_weight::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * r,
                                               f32_to_bf16(1.0F));
    }
    // Query row 0: Turn 2 #3 conv-amplified FP16 flush-to-zero (x=[1, 0, 2^-35], w[2]=1,
    // row_scale=1, conv w3=2^35 -> conv_out=1.0 -> SiLU(1.0) ~= 0.731059).
    packed.payload[std::size_t(0) * kHidden + 2] = 0x38u;
    // Z row 0 (row 8192): weight[k=1] = +1.0 (0x38), scale = 2^26 (Finding 3: mixed 1.0 + 2^-26)
    const int z0 = kChannels + 0;
    packed.payload[std::size_t(z0) * kHidden + 1] = 0x38u;
    quantized_weight::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * z0,
                                           f32_to_bf16(std::ldexp(1.0F, 26)));
    // Z row 1 (row 8193): FP8 NaN weight 0x7f at k=0, scale = 1.0 (Finding 4: must produce NaN)
    const int z1 = kChannels + 1;
    packed.payload[std::size_t(z1) * kHidden + 0] = 0x7fu;
    // Z row 2 (row 8194): exact-conversion cancellation +1 at k={0,1,2}, scale = 2^23
    const int z2 = kChannels + 2;
    packed.payload[std::size_t(z2) * kHidden + 0] = 0x38u;
    packed.payload[std::size_t(z2) * kHidden + 1] = 0x38u;
    packed.payload[std::size_t(z2) * kHidden + 2] = 0x38u;
    quantized_weight::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * z2,
                                           f32_to_bf16(std::ldexp(1.0F, 23)));
    // Z row 3 (row 8195): true FP16 subnormal flush-to-zero (x[2]=2^-35, scale=2^35 -> 1.0)
    const int z3 = kChannels + 3;
    packed.payload[std::size_t(z3) * kHidden + 2] = 0x38u;
    quantized_weight::detail::store_u16_le(packed.payload, packed.scale_plane_offset + 2 * z3,
                                           f32_to_bf16(std::ldexp(1.0F, 35)));
    // Z row 4 (row 8196): Turn 2 #1 repeated 16-element intra-chunk cancellation across K=2048
    // (128 chunks * 2 * 2^-18 * 3.75 = 15/4096 ~= 0.00366211).
    const int z4 = kChannels + 4;
    for (int k = 0; k < kHidden; k += 16) {
        packed.payload[std::size_t(z4) * kHidden + k + 0]  = 0x7eu; // 448.0
        packed.payload[std::size_t(z4) * kHidden + k + 4]  = 0x47u; // 3.75
        packed.payload[std::size_t(z4) * kHidden + k + 8]  = 0x47u; // 3.75
        packed.payload[std::size_t(z4) * kHidden + k + 12] = 0x7eu; // 448.0
    }
    // Z row 5 (row 8197): Turn 2 #2 extreme exponent span (x[0]=2^60, x[1]=-2^60, x[32]=1 -> 1.0)
    const int z5 = kChannels + 5;
    packed.payload[std::size_t(z5) * kHidden + 0]  = 0x38u;
    packed.payload[std::size_t(z5) * kHidden + 1]  = 0x38u;
    packed.payload[std::size_t(z5) * kHidden + 32] = 0x38u;
    // Q row 1: Turn 3 P1 #3 conv cancellation against history (x[0]=1*448, x[4*j]=2^-18*3.75 for
    // j=1..32, h2=448, w2=-2048, w3=2048 -> conv = 0.9375, SiLU(0.9375) ~= 0.67368, not 0.0).
    packed.payload[std::size_t(1) * kHidden + 0] = 0x7eu; // 448.0
    for (int j = 1; j <= 32; ++j)
        packed.payload[std::size_t(1) * kHidden + 4 * j] = 0x47u; // 3.75

    DevicePackedWeight w(std::move(packed), /*volta_packed=*/true);
    const ops::ProjectionWeights projection = ops::SingleProjectionWeight{w.view(),
                                                                          ops::LinearPolicy::AllowA8};
    int failures = 0;

    // Finding 9: fused VoltaQpn conv+control must reserve 0 workspace for batch=5, tokens=1..8.
    {
        gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{40}, false);
        const auto cap_b5_t8 = ops::gdn_input_proj_conv_control_workspace_capacity_bytes(
            ops::projection_profile(projection), ops::projection_profile(ctrl.weights.prepared), 5,
            1, 8);
        if (cap_b5_t8 != 0) {
            std::cerr << "v100 qpn conv+control batch=5 tokens=1..8 expected 0 workspace, got "
                      << cap_b5_t8 << '\n';
            ++failures;
        }
    }

    auto& context = cuda_environment().context;
    const auto execution = context.execution_view();
    for (int batch : {1, 2, 4}) {
        constexpr int width   = 4;
        const int columns     = batch * width;
        const float tiny18    = std::ldexp(1.0F, -18);
        std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
        for (int b = 0; b < batch; ++b) {
            // Token 0: x[0]=1.0, x[1]=2^-26, x[2]=2^-35, x[4*j]=2^-18 (j=1..32)
            // -> Q[0]=SiLU(1.0), Q[1]=SiLU(0.9375), Z[0]=1, Z[1]=NaN, Z[3]=1
            const std::size_t t0 = std::size_t(b * width + 0) * kHidden;
            x_host[t0 + 0]       = 1.0F;
            x_host[t0 + 1]       = std::ldexp(1.0F, -26);
            x_host[t0 + 2]       = std::ldexp(1.0F, -35);
            for (int j = 1; j <= 32; ++j) x_host[t0 + 4 * j] = tiny18;
            // Token 1: x[0]=512, x[1]=2^-23, x[2]=-512 -> Z[2] must be 1.0
            const std::size_t t1 = std::size_t(b * width + 1) * kHidden;
            x_host[t1 + 0]       = 512.0F;
            x_host[t1 + 1]       = std::ldexp(1.0F, -23);
            x_host[t1 + 2]       = -512.0F;
            // Token 2: repeated 16-element intra-chunk cancellation -> Z[4] = 15/4096
            const std::size_t t2 = std::size_t(b * width + 2) * kHidden;
            for (int k = 0; k < kHidden; k += 16) {
                x_host[t2 + k + 0]  = 1.0F;
                x_host[t2 + k + 4]  = tiny18;
                x_host[t2 + k + 8]  = tiny18;
                x_host[t2 + k + 12] = -1.0F;
            }
            // Token 3: extreme exponent span x[0]=2^60, x[1]=-2^60, x[32]=1 -> Z[5] = 1.0
            const std::size_t t3 = std::size_t(b * width + 3) * kHidden;
            x_host[t3 + 0]       = std::ldexp(1.0F, 60);
            x_host[t3 + 1]       = -std::ldexp(1.0F, 60);
            x_host[t3 + 32]      = 1.0F;
        }
        std::vector<int> valid_host(batch, width);
        if (batch == 2) valid_host = {width, 0};
        std::vector<std::uint16_t> conv_bits(4 * kChannels, 0u);
        conv_bits[3 * kChannels + 0] = f32_to_bf16(std::ldexp(1.0F, 35)); // w3=2^35 on Q ch 0
        conv_bits[2 * kChannels + 1] = f32_to_bf16(-2048.0F);             // w2=-2048 on Q ch 1
        conv_bits[3 * kChannels + 1] = f32_to_bf16(2048.0F);              // w3=+2048 on Q ch 1
        std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
        for (int s = 0; s < 4; ++s) {
            // h2 = 448.0 on Q ch 1 for every batch slot
            state_bits[(std::size_t(s) * 3 + 2) * kChannels + 1] = f32_to_bf16(448.0F);
        }
        auto dx     = to_device_bf16(x_host);
        auto dconv  = to_device(conv_bits);
        auto dstate = to_device(state_bits);
        auto dvalid = to_device(valid_host);
        const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
        const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
        const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
        RecordStateFixture history(hist_t, 2);
        std::vector<int> slots(batch, 0);
        for (int b = 0; b < batch; ++b) slots[b] = b;
        auto offsets = history.record_offsets(slots);
        if (batch == 2) offsets[1] = -1;
        auto doff = to_device(offsets);
        const Tensor init_t(doff.span(), DType::I64, {batch});
        const Tensor valid_t(dvalid.span(), DType::I32, {batch});

        GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
        GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
        GuardedBf16Tensor record(kChannels, columns);
        auto conv_record = record.tensor().view({kChannels, width, batch});
        const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                       key.tensor().view({kQkRows, width, batch}),
                                       value.tensor().view({kValueRows, width, batch}),
                                       z.tensor().view({kValueRows, width, batch})};
        gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                  false);
        DeviceBuffer empty_buf(context.device(), 256);
        MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
        ops::gdn_input_proj_conv_control(
            x_t, projection, conv_t, history.view(init_t), conv_record, valid_t, outs,
            {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
            zero_workspace, execution);
        cuda_synchronize();

        const auto qb       = query.bits();
        const auto zb       = z.bits();
        const float exp_q0  = 1.0F / (1.0F + std::exp(-1.0F));
        const float exp_q1  = 0.9375F / (1.0F + std::exp(-0.9375F));
        const float exp_z4  = 15.0F / 4096.0F;
        // Turn 3 P2 #8: assert every batch row b = 0..batch-1 (including valid=0 zeroing).
        for (int b = 0; b < batch; ++b) {
            const std::size_t col0 = std::size_t(b * width);
            const float got_q0     = bf16_to_f32(qb[(col0 + 0) * kQkRows + 0]);
            const float got_q1     = bf16_to_f32(qb[(col0 + 0) * kQkRows + 1]);
            const float got_z0     = bf16_to_f32(zb[(col0 + 0) * kValueRows + 0]);
            const float got_z1     = bf16_to_f32(zb[(col0 + 0) * kValueRows + 1]);
            const float got_z2     = bf16_to_f32(zb[(col0 + 1) * kValueRows + 2]);
            const float got_z3     = bf16_to_f32(zb[(col0 + 0) * kValueRows + 3]);
            const float got_z4     = bf16_to_f32(zb[(col0 + 2) * kValueRows + 4]);
            const float got_z5     = bf16_to_f32(zb[(col0 + 3) * kValueRows + 5]);
            const bool q_ok =
                valid_host[b] == 0
                    ? (got_q0 == 0.0F && got_q1 == 0.0F)
                    : (std::isfinite(got_q0) && std::fabs(got_q0 - exp_q0) <= 1e-2F &&
                       std::isfinite(got_q1) && std::fabs(got_q1 - exp_q1) <= 1e-2F);
            if (!q_ok || !std::isfinite(got_z0) || std::fabs(got_z0 - 1.0F) > 1e-2F ||
                !std::isnan(got_z1) || !std::isfinite(got_z2) || std::fabs(got_z2 - 1.0F) > 1e-2F ||
                !std::isfinite(got_z3) || std::fabs(got_z3 - 1.0F) > 1e-2F ||
                !std::isfinite(got_z4) || std::fabs(got_z4 - exp_z4) > exp_z4 * 0.02F ||
                !std::isfinite(got_z5) || std::fabs(got_z5 - 1.0F) > 1e-2F) {
                std::cerr << "v100 qpn adversarial batch=" << batch << " b=" << b
                          << " valid=" << valid_host[b] << " got_q0=" << got_q0
                          << " got_q1=" << got_q1 << " got_z0=" << got_z0 << " got_z1=" << got_z1
                          << " got_z2=" << got_z2 << " got_z3=" << got_z3 << " got_z4=" << got_z4
                          << " got_z5=" << got_z5 << '\n';
                ++failures;
            }
        }
    }

    // Turn 4 P1 #1: early-token cancellation in RecordColumnPublish with zero conv taps
    // (Tokens=4, valid=4; token 0 has x[0]=16, x[4]=2^-23, x[12]=-16, row_scale=2^23 -> record=1).
    {
        auto p1 = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16,
                                                          kTotalRows, kHidden, 9601U);
        std::fill(p1.payload.begin(), p1.payload.begin() + std::size_t(kTotalRows) * kHidden,
                  std::uint8_t(0));
        for (int r = 0; r < kTotalRows; ++r) {
            for (int k : {0, 4, 12}) p1.payload[std::size_t(r) * kHidden + k] = 0x38u; // 1.0
            quantized_weight::detail::store_u16_le(p1.payload, p1.scale_plane_offset + 2 * r,
                                                   f32_to_bf16(std::ldexp(1.0F, 23)));
        }
        DevicePackedWeight w1(std::move(p1), /*volta_packed=*/true);
        const ops::ProjectionWeights proj1 = ops::SingleProjectionWeight{
            w1.view(), ops::LinearPolicy::A16Only};
        for (int batch : {1, 4}) {
            constexpr int width = 4;
            const int columns   = batch * width;
            std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
            for (int b = 0; b < batch; ++b) {
                const std::size_t t0 = std::size_t(b * width + 0) * kHidden;
                x_host[t0 + 0]       = 16.0F;
                x_host[t0 + 4]       = std::ldexp(1.0F, -23);
                x_host[t0 + 12]      = -16.0F;
            }
            std::vector<int> valid_host(batch, width);
            std::vector<std::uint16_t> conv_bits(4 * kChannels, 0u); // ALL zero conv taps
            std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
            auto dx     = to_device_bf16(x_host);
            auto dconv  = to_device(conv_bits);
            auto dstate = to_device(state_bits);
            auto dvalid = to_device(valid_host);
            const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
            const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
            const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
            RecordStateFixture history(hist_t, 2);
            std::vector<int> slots(batch, 0);
            for (int b = 0; b < batch; ++b) slots[b] = b;
            auto offsets = history.record_offsets(slots);
            auto doff    = to_device(offsets);
            const Tensor init_t(doff.span(), DType::I64, {batch});
            const Tensor valid_t(dvalid.span(), DType::I32, {batch});
            GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
            GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
            GuardedBf16Tensor record(kChannels, columns);
            auto conv_record = record.tensor().view({kChannels, width, batch});
            const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                           key.tensor().view({kQkRows, width, batch}),
                                           value.tensor().view({kValueRows, width, batch}),
                                           z.tensor().view({kValueRows, width, batch})};
            gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                      false);
            DeviceBuffer empty_buf(context.device(), 256);
            MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
            ops::gdn_input_proj_conv_control(
                x_t, proj1, conv_t, history.view(init_t), conv_record, valid_t, outs,
                {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
                zero_workspace, execution);
            cuda_synchronize();

            const auto rec = record.bits();
            for (int b = 0; b < batch; ++b) {
                const std::size_t col0 = std::size_t(b * width);
                for (int r : {0, 1, 31, 4095, 8191}) {
                    const float got = bf16_to_f32(rec[col0 * kChannels + r]);
                    if (!std::isfinite(got) || std::fabs(got - 1.0F) > 1e-2F) {
                        std::cerr << "v100 qpn early-record batch=" << batch << " b=" << b
                                  << " r=" << r << " got=" << got << " expected=1.0\n";
                        ++failures;
                        break;
                    }
                }
            }
        }
    }

    // Turn 4 P1 #2 (2^52 + 4*0.25 conv cancellation against h2=2^52) +
    // Turn 4 P1 #6 (rc > 32 genuinely inexact FP16 conversion residuals for racecheck coverage).
    {
        auto p2 = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16,
                                                          kTotalRows, kHidden, 9603U);
        std::fill(p2.payload.begin(), p2.payload.begin() + std::size_t(kTotalRows) * kHidden,
                  std::uint8_t(0));
        for (int r = 0; r < kTotalRows; ++r) {
            quantized_weight::detail::store_u16_le(p2.payload, p2.scale_plane_offset + 2 * r,
                                                   f32_to_bf16(1.0F));
        }
        // Q row 0: unit weights at K={0, 16, 32, 64, 256}, unit scale -> exact proj = 2^52 + 1
        for (int k : {0, 16, 32, 64, 256}) p2.payload[std::size_t(0) * kHidden + k] = 0x38u;
        // Z row 0 (row 8192): 40 unit weights at K=0..39, scale = 2^31 -> exact proj = 40.0 on tok 1
        const int z0 = kChannels + 0;
        for (int k = 0; k < 40; ++k) p2.payload[std::size_t(z0) * kHidden + k] = 0x38u;
        quantized_weight::detail::store_u16_le(p2.payload, p2.scale_plane_offset + 2 * z0,
                                               f32_to_bf16(std::ldexp(1.0F, 31)));

        DevicePackedWeight w2(std::move(p2), /*volta_packed=*/true);
        const ops::ProjectionWeights proj2 = ops::SingleProjectionWeight{
            w2.view(), ops::LinearPolicy::A16Only};
        const float exp_silu1 = 1.0F / (1.0F + std::exp(-1.0F));
        for (int batch : {1, 4}) {
            constexpr int width = 4;
            const int columns   = batch * width;
            std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
            const float huge52 = std::ldexp(1.0F, 52);
            const float tiny31 = std::ldexp(1.0F, -31); // 2^-31 * 64 = 2^-25 < FP16 min subnormal
            for (int b = 0; b < batch; ++b) {
                const std::size_t t0 = std::size_t(b * width + 0) * kHidden;
                for (int k : {0, 16, 32, 64}) x_host[t0 + k] = 0.25F;
                x_host[t0 + 256] = huge52;
                // Token 1: 40 genuinely inexact scaled64 FP16 conversion residuals (rc = 40 > 32).
                const std::size_t t1 = std::size_t(b * width + 1) * kHidden;
                for (int k = 0; k < 40; ++k) x_host[t1 + k] = tiny31;
            }
            std::vector<int> valid_host(batch, width);
            std::vector<std::uint16_t> conv_bits(4 * kChannels, 0u);
            conv_bits[2 * kChannels + 0] = f32_to_bf16(-1.0F); // w2 = -1 on Q ch 0
            conv_bits[3 * kChannels + 0] = f32_to_bf16(1.0F);  // w3 = +1 on Q ch 0
            std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
            for (int s = 0; s < 4; ++s)
                state_bits[(std::size_t(s) * 3 + 2) * kChannels + 0] = f32_to_bf16(huge52);
            auto dx     = to_device_bf16(x_host);
            auto dconv  = to_device(conv_bits);
            auto dstate = to_device(state_bits);
            auto dvalid = to_device(valid_host);
            const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
            const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
            const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
            RecordStateFixture history(hist_t, 2);
            std::vector<int> slots(batch, 0);
            for (int b = 0; b < batch; ++b) slots[b] = b;
            auto offsets = history.record_offsets(slots);
            auto doff    = to_device(offsets);
            const Tensor init_t(doff.span(), DType::I64, {batch});
            const Tensor valid_t(dvalid.span(), DType::I32, {batch});
            GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
            GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
            GuardedBf16Tensor record(kChannels, columns);
            auto conv_record = record.tensor().view({kChannels, width, batch});
            const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                           key.tensor().view({kQkRows, width, batch}),
                                           value.tensor().view({kValueRows, width, batch}),
                                           z.tensor().view({kValueRows, width, batch})};
            gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                      false);
            DeviceBuffer empty_buf(context.device(), 256);
            MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
            ops::gdn_input_proj_conv_control(
                x_t, proj2, conv_t, history.view(init_t), conv_record, valid_t, outs,
                {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
                zero_workspace, execution);
            cuda_synchronize();

            const auto qb = query.bits();
            const auto zb = z.bits();
            for (int b = 0; b < batch; ++b) {
                const std::size_t col0 = std::size_t(b * width);
                const float got_q0     = bf16_to_f32(qb[(col0 + 0) * kQkRows + 0]);
                const float got_z0     = bf16_to_f32(zb[(col0 + 1) * kValueRows + 0]);
                if (!std::isfinite(got_q0) || std::fabs(got_q0 - exp_silu1) > 1e-2F ||
                    !std::isfinite(got_z0) || std::fabs(got_z0 - 40.0F) > 0.5F) {
                    std::cerr << "v100 qpn dd-conv/rc>32 batch=" << batch << " b=" << b
                              << " got_q0=" << got_q0 << " (exp " << exp_silu1
                              << ") got_z0=" << got_z0 << " (exp 40.0)\n";
                    ++failures;
                }
            }
        }
    }

    // Turn 5 P1 #3 (2^120 + 2^60 + 1 conv cancellation against h0=2^120, h1=2^60 -> silu(1)) +
    // Turn 5 P1 #4 (FP32 projection underflow: x[64]=2^-20, w=-2^-6, sc=2^-126, w3=2^120 -> -2^-33) +
    // Turn 5 P1 #7 (GDN control BF16 cancellation: x[0..2]=[2^26, 1, -2^26] -> beta=sigmoid(1), g=-softplus(1)).
    {
        auto p3 = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16,
                                                          kTotalRows, kHidden, 9605U);
        std::fill(p3.payload.begin(), p3.payload.begin() + std::size_t(kTotalRows) * kHidden,
                  std::uint8_t(0));
        for (int r = 0; r < kTotalRows; ++r) {
            quantized_weight::detail::store_u16_le(p3.payload, p3.scale_plane_offset + 2 * r,
                                                   f32_to_bf16(1.0F));
        }
        // Q row 0 (P1 #3): unit FP8 weights at K={0, 16, 32}, unit scale.
        for (int k : {0, 16, 32}) p3.payload[std::size_t(0) * kHidden + k] = 0x38u;
        // Q row 1 (P1 #4): FP8 -2^-6 (0x88) at K=64, row_scale=2^-126.
        p3.payload[std::size_t(1) * kHidden + 64] = 0x88u;
        quantized_weight::detail::store_u16_le(p3.payload, p3.scale_plane_offset + 2 * 1,
                                               f32_to_bf16(std::ldexp(1.0F, -126)));

        DevicePackedWeight w3(std::move(p3), /*volta_packed=*/true);
        const ops::ProjectionWeights proj3 = ops::SingleProjectionWeight{
            w3.view(), ops::LinearPolicy::A16Only};
        const float exp_silu1   = 1.0F / (1.0F + std::exp(-1.0F));
        const float exp_neg33   = -std::ldexp(1.0F, -33);
        const float exp_beta1   = 1.0F / (1.0F + std::exp(-1.0F));
        const float exp_g1      = -std::log1p(std::exp(1.0F));
        for (int batch : {1, 2}) {
            constexpr int width = 4;
            const int columns   = batch * width;
            std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
            const float huge120 = std::ldexp(1.0F, 120);
            const float huge60  = std::ldexp(1.0F, 60);
            const float huge26  = std::ldexp(1.0F, 26);
            for (int b = 0; b < batch; ++b) {
                const std::size_t t0 = std::size_t(b * width + 0) * kHidden;
                x_host[t0 + 0]       = huge120;
                x_host[t0 + 16]      = huge60;
                x_host[t0 + 32]      = 1.0F;
                x_host[t0 + 64]      = std::ldexp(1.0F, -20);
                // Token 1 (P1 #7): [2^26, 1, -2^26] in lane 0's first vector.
                const std::size_t t1 = std::size_t(b * width + 1) * kHidden;
                x_host[t1 + 0]       = huge26;
                x_host[t1 + 1]       = 1.0F;
                x_host[t1 + 2]       = -huge26;
            }
            std::vector<int> valid_host(batch, width);
            std::vector<std::uint16_t> conv_bits(4 * kChannels, 0u);
            conv_bits[0 * kChannels + 0] = f32_to_bf16(-1.0F);
            conv_bits[1 * kChannels + 0] = f32_to_bf16(-1.0F);
            conv_bits[3 * kChannels + 0] = f32_to_bf16(1.0F);
            conv_bits[3 * kChannels + 1] = f32_to_bf16(huge120);
            std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
            for (int s = 0; s < 4; ++s) {
                state_bits[(std::size_t(s) * 3 + 0) * kChannels + 0] = f32_to_bf16(huge120);
                state_bits[(std::size_t(s) * 3 + 1) * kChannels + 0] = f32_to_bf16(huge60);
            }
            auto dx     = to_device_bf16(x_host);
            auto dconv  = to_device(conv_bits);
            auto dstate = to_device(state_bits);
            auto dvalid = to_device(valid_host);
            const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
            const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
            const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
            RecordStateFixture history(hist_t, 2);
            std::vector<int> slots(batch, 0);
            for (int b = 0; b < batch; ++b) slots[b] = b;
            auto offsets = history.record_offsets(slots);
            auto doff    = to_device(offsets);
            const Tensor init_t(doff.span(), DType::I64, {batch});
            const Tensor valid_t(dvalid.span(), DType::I32, {batch});
            GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
            GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
            GuardedBf16Tensor record(kChannels, columns);
            auto conv_record = record.tensor().view({kChannels, width, batch});
            const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                           key.tensor().view({kQkRows, width, batch}),
                                           value.tensor().view({kValueRows, width, batch}),
                                           z.tensor().view({kValueRows, width, batch})};
            gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                      false);
            std::fill(ctrl.weights.a.begin(), ctrl.weights.a.end(), 0.0F);
            std::fill(ctrl.weights.b.begin(), ctrl.weights.b.end(), 0.0F);
            for (int k : {0, 1, 2}) {
                ctrl.weights.a[k] = 1.0F;
                ctrl.weights.b[k] = 1.0F;
            }
            // Turn 6 P1 #5: head 1 (A=0, dt_bias=-800, a_log=800 -> -1),
            // head 2 (A=0, dt_bias=-720, a_log=720 -> -1),
            // head 3 (A[0]=1, x[0]=1 at token 2, dt_bias=-2^40, a_log=+2^40 -> -e).
            ctrl.weights.a[3 * kHidden + 1] = 1.0F; // token 1 has x[1] = 1.0F
            ctrl.weights.upload();
            std::fill(ctrl.a_log.begin(), ctrl.a_log.end(), 0.0F);
            std::fill(ctrl.dt_bias.begin(), ctrl.dt_bias.end(), 0.0F);
            ctrl.a_log[1]   = 800.0F;
            ctrl.dt_bias[1] = -800.0F;
            ctrl.a_log[2]   = 720.0F;
            ctrl.dt_bias[2] = -720.0F;
            ctrl.a_log[3]   = std::ldexp(1.0F, 40);
            ctrl.dt_bias[3] = -std::ldexp(1.0F, 40);
            ctrl.upload();

            DeviceBuffer empty_buf(context.device(), 256);
            MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
            ops::gdn_input_proj_conv_control(
                x_t, proj3, conv_t, history.view(init_t), conv_record, valid_t, outs,
                {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
                zero_workspace, execution);
            cuda_synchronize();

            const auto qb    = query.bits();
            const auto betas = from_device<float>(ctrl.beta.data(), std::size_t(columns) * 32);
            const auto gs    = from_device<float>(ctrl.g.data(), std::size_t(columns) * 32);
            const float exp_neg_e = -std::exp(1.0F);
            for (int b = 0; b < batch; ++b) {
                const std::size_t col0 = std::size_t(b * width);
                const float got_q0     = bf16_to_f32(qb[(col0 + 0) * kQkRows + 0]);
                const float got_q1     = bf16_to_f32(qb[(col0 + 0) * kQkRows + 1]);
                const float got_beta   = betas[(col0 + 1) * 32 + 0];
                const float got_g      = gs[(col0 + 1) * 32 + 0];
                const float got_g1     = gs[(col0 + 1) * 32 + 1];
                const float got_g2     = gs[(col0 + 1) * 32 + 2];
                const float got_g3     = gs[(col0 + 1) * 32 + 3];
                if (!std::isfinite(got_q0) || std::fabs(got_q0 - exp_silu1) > 1e-2F ||
                    !std::isfinite(got_q1) ||
                    std::fabs(got_q1 - exp_neg33) > std::fabs(exp_neg33) * (1.0F / 64.0F) ||
                    !std::isfinite(got_beta) || std::fabs(got_beta - exp_beta1) > 1e-5F ||
                    !std::isfinite(got_g) || std::fabs(got_g - exp_g1) > 1e-5F ||
                    !std::isfinite(got_g1) || std::fabs(got_g1 - (-1.0F)) > 1e-5F ||
                    !std::isfinite(got_g2) || std::fabs(got_g2 - (-1.0F)) > 1e-5F ||
                    !std::isfinite(got_g3) || std::fabs(got_g3 - exp_neg_e) > 1e-4F) {
                    std::cerr << "v100 qpn turn5/6 batch=" << batch << " b=" << b
                              << " got_q0=" << got_q0 << " (exp " << exp_silu1
                              << ") got_q1=" << got_q1 << " (exp " << exp_neg33
                              << ") beta=" << got_beta << " (exp " << exp_beta1
                              << ") g0=" << got_g << " g1=" << got_g1 << " g2=" << got_g2
                              << " g3=" << got_g3 << " (exp " << exp_neg_e << ")\n";
                    ++failures;
                }
            }
        }
    }

    // Turn 6 P2 #8: Isolated GDN FP32 projection underflow invocation (ALL activations strictly
    // inside scaled64 range so mx < 0x4480 — tests volta_guard_proj_underflow directly without
    // extreme-activation masking) on both single-row (batch=1) and batched (batch=2) dispatch.
    {
        auto packed_u = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16,
                                                                kTotalRows, kHidden, 9403U);
        std::fill(packed_u.payload.begin(),
                  packed_u.payload.begin() + std::size_t(kTotalRows) * kHidden, std::uint8_t(0));
        for (int r = 0; r < kTotalRows; ++r) {
            quantized_weight::detail::store_u16_le(packed_u.payload,
                                                   packed_u.scale_plane_offset + 2 * r,
                                                   f32_to_bf16(1.0F));
        }
        // Q channel 0: x[0]=2^-20, w[0]=-2^-6 (0x88), scale=2^-126 -> proj = -2^-152 (FP32 underflow)
        // * conv w3 = 2^120 -> conv = -2^-32 -> silu(-2^-32) ~= -2^-33.
        packed_u.payload[0] = 0x88u;
        quantized_weight::detail::store_u16_le(packed_u.payload, packed_u.scale_plane_offset + 0,
                                               f32_to_bf16(std::ldexp(1.0F, -126)));
        DevicePackedWeight w_u(std::move(packed_u), /*volta_packed=*/true);
        const ops::ProjectionWeights proj_u = ops::SingleProjectionWeight{
            w_u.view(), ops::LinearPolicy::A16Only};
        const float exp_neg33 = -std::ldexp(1.0F, -33);
        for (int batch : {1, 2}) {
            constexpr int width = 4;
            const int columns   = width * batch;
            std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
            for (int b = 0; b < batch; ++b) {
                x_host[std::size_t(b * width + 0) * kHidden + 0] = std::ldexp(1.0F, -20);
            }
            std::vector<std::uint16_t> conv_bits(std::size_t(kChannels) * 4, f32_to_bf16(0.0F));
            conv_bits[3 * kChannels + 0] = f32_to_bf16(std::ldexp(1.0F, 120));
            std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
            std::vector<std::int32_t> valid_host(batch, width);

            auto dx     = to_device_bf16(x_host);
            auto dconv  = to_device(conv_bits);
            auto dstate = to_device(state_bits);
            auto dvalid = to_device(valid_host);
            const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
            const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
            const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
            RecordStateFixture history(hist_t, 2);
            std::vector<int> slots(batch, 0);
            for (int b = 0; b < batch; ++b) slots[b] = b;
            auto offsets = history.record_offsets(slots);
            auto doff    = to_device(offsets);
            const Tensor init_t(doff.span(), DType::I64, {batch});
            const Tensor valid_t(dvalid.span(), DType::I32, {batch});
            GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
            GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
            GuardedBf16Tensor record(kChannels, columns);
            auto conv_record = record.tensor().view({kChannels, width, batch});
            const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                           key.tensor().view({kQkRows, width, batch}),
                                           value.tensor().view({kValueRows, width, batch}),
                                           z.tensor().view({kValueRows, width, batch})};
            gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                      false);
            std::fill(ctrl.weights.a.begin(), ctrl.weights.a.end(), 0.0F);
            std::fill(ctrl.weights.b.begin(), ctrl.weights.b.end(), 0.0F);
            ctrl.weights.upload();
            std::fill(ctrl.a_log.begin(), ctrl.a_log.end(), 0.0F);
            std::fill(ctrl.dt_bias.begin(), ctrl.dt_bias.end(), 0.0F);
            ctrl.upload();

            DeviceBuffer empty_buf(context.device(), 256);
            MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
            ops::gdn_input_proj_conv_control(
                x_t, proj_u, conv_t, history.view(init_t), conv_record, valid_t, outs,
                {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
                zero_workspace, execution);
            cuda_synchronize();

            const auto qb = query.bits();
            for (int b = 0; b < batch; ++b) {
                const float got_q0 = bf16_to_f32(qb[std::size_t(b * width) * kQkRows + 0]);
                if (!std::isfinite(got_q0) ||
                    std::fabs(got_q0 - exp_neg33) > std::fabs(exp_neg33) * (1.0F / 64.0F)) {
                    std::cerr << "v100 qpn turn6-P2#8 isolated underflow batch=" << batch
                              << " b=" << b << " got_q0=" << got_q0 << " (exp " << exp_neg33
                              << ")\n";
                    ++failures;
                }
            }
        }
    }

    // Turn 8 P1 #6: GDN convolution fallback BF16 overflow midpoint preservation on both output
    // and published conv_record (x=[2^127, 2^127, -2^119, -2^70], unit Q0 weights & tap 3 -> 0x7f7f).
    {
        auto packed_m =
            quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, 12288, kHidden, 9127U);
        std::fill(packed_m.payload.begin(), packed_m.payload.end(), 0);
        for (int r = 0; r < 12288; ++r) {
            quantized_weight::detail::store_u16_le(
                packed_m.payload, packed_m.scale_plane_offset + 2 * r, f32_to_bf16(1.0F));
        }
        for (int k = 0; k < 4; ++k) packed_m.payload[k] = 0x38u; // +1
        DevicePackedWeight w_m(std::move(packed_m), /*volta_packed=*/true);
        const ops::ProjectionWeights proj_m = ops::SingleProjectionWeight{
            w_m.view(), ops::LinearPolicy::A16Only};
        for (int batch : {1, 2}) {
            constexpr int width = 4;
            const int columns   = width * batch;
            std::vector<float> x_host(std::size_t(columns) * kHidden, 0.0F);
            for (int b = 0; b < batch; ++b) {
                const std::size_t base = std::size_t(b * width + 0) * kHidden;
                x_host[base + 0]       = std::ldexp(1.0F, 127);
                x_host[base + 1]       = std::ldexp(1.0F, 127);
                x_host[base + 2]       = -std::ldexp(1.0F, 119);
                x_host[base + 3]       = -std::ldexp(1.0F, 70);
            }
            std::vector<std::uint16_t> conv_bits(std::size_t(kChannels) * 4, f32_to_bf16(0.0F));
            conv_bits[3 * kChannels + 0] = f32_to_bf16(1.0F);
            std::vector<std::uint16_t> state_bits(std::size_t(kChannels) * 3 * 4, 0u);
            std::vector<std::int32_t> valid_host(batch, width);

            auto dx     = to_device_bf16(x_host);
            auto dconv  = to_device(conv_bits);
            auto dstate = to_device(state_bits);
            auto dvalid = to_device(valid_host);
            const Tensor x_t(dx.span(), DType::BF16, {kHidden, width, batch});
            const Tensor conv_t(dconv.span(), DType::BF16, {kChannels, 4});
            const Tensor hist_t(dstate.span(), DType::BF16, {kChannels, 3, 4});
            RecordStateFixture history(hist_t, 2);
            std::vector<int> slots(batch, 0);
            for (int b = 0; b < batch; ++b) slots[b] = b;
            auto offsets = history.record_offsets(slots);
            auto doff    = to_device(offsets);
            const Tensor init_t(doff.span(), DType::I64, {batch});
            const Tensor valid_t(dvalid.span(), DType::I32, {batch});
            GuardedBf16Tensor query(kQkRows, columns), key(kQkRows, columns);
            GuardedBf16Tensor value(kValueRows, columns), z(kValueRows, columns);
            GuardedBf16Tensor record(kChannels, columns);
            auto conv_record = record.tensor().view({kChannels, width, batch});
            const ops::GdnConvOutputs outs{query.tensor().view({kQkRows, width, batch}),
                                           key.tensor().view({kQkRows, width, batch}),
                                           value.tensor().view({kValueRows, width, batch}),
                                           z.tensor().view({kValueRows, width, batch})};
            gdn_control::Fixture ctrl(gdn_control::Profile{32, kHidden}, gdn_control::Case{columns},
                                      false);
            std::fill(ctrl.weights.a.begin(), ctrl.weights.a.end(), 0.0F);
            std::fill(ctrl.weights.b.begin(), ctrl.weights.b.end(), 0.0F);
            ctrl.weights.upload();
            std::fill(ctrl.a_log.begin(), ctrl.a_log.end(), 0.0F);
            std::fill(ctrl.dt_bias.begin(), ctrl.dt_bias.end(), 0.0F);
            ctrl.upload();

            DeviceBuffer empty_buf(context.device(), 256);
            MemoryArena zero_workspace(empty_buf.span().subspan(0, 0));
            ops::gdn_input_proj_conv_control(
                x_t, proj_m, conv_t, history.view(init_t), conv_record, valid_t, outs,
                {ctrl.weights.prepared, ctrl.a_log_tensor, ctrl.dt_bias_tensor, ctrl.outputs},
                zero_workspace, execution);
            cuda_synchronize();

            const auto qb = query.bits();
            const auto rb = record.bits();
            for (int b = 0; b < batch; ++b) {
                const std::uint16_t got_q = qb[std::size_t(b * width) * kQkRows + 0];
                const std::uint16_t got_r = rb[std::size_t(b * width) * kChannels + 0];
                if (got_q != 0x7f7fu || got_r != 0x7f7fu) {
                    std::cerr << "v100 qpn turn8-P1#6 conv-midpoint batch=" << batch << " b=" << b
                              << " got_q=0x" << std::hex << got_q << " got_r=0x" << got_r
                              << " expected=0x7f7f" << std::dec << "\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}
#endif

} // namespace ninfer::test::gdn_input_conv
