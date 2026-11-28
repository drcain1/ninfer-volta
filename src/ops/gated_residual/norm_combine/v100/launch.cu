#include "ops/gated_residual/norm_combine/launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
constexpr int kExpandVectorStart        = 2048;
constexpr int kGroupedStreamingStart    = 2816;
constexpr int kDisjointStreamingStart   = 1536;
constexpr int kDisjointMaterializeStart = 1841;
constexpr int kDisjointMaterializeEnd   = 3072;
constexpr int kInPlaceMaterializeStart  = 1824;
constexpr int kInPlaceMaterializeEnd    = 3680;

template <Form Kind>
Launch select_combine_norm_h2560(Operands o) {
    const bool in_place = o.input == o.residual;
    if (!in_place && o.columns >= kDisjointStreamingStart && o.columns < kDisjointMaterializeStart)
        return launch_norm_rows<2560, Kind, 320, 8, true>;
    const bool materialize =
        in_place ? o.columns >= kInPlaceMaterializeStart && o.columns <= kInPlaceMaterializeEnd
                 : o.columns >= kDisjointMaterializeStart && o.columns <= kDisjointMaterializeEnd;
    return materialize ? launch_materialized_norm<2560, Kind> : launch_norm_rows<2560, Kind>;
}

Launch select_h2560(Form form, Operands o) {
    switch (form) {
    case Form::ExpandNorm:
        return o.columns >= kExpandVectorStart ? launch_norm_rows<2560, Form::ExpandNorm, 320, 8>
                                               : launch_norm_rows<2560, Form::ExpandNorm>;
    case Form::GroupedNorm:
        return o.columns >= kGroupedStreamingStart
                   ? launch_norm_rows<2560, Form::GroupedNorm, 320, 8, true>
                   : launch_norm_rows<2560, Form::GroupedNorm>;
    case Form::Combine:
        return launch_combine<2560, Form::Combine>;
    case Form::CombineNorm:
        return select_combine_norm_h2560<Form::CombineNorm>(o);
    case Form::AddNorm:
        return select_combine_norm_h2560<Form::AddNorm>(o);
    }
    throw std::logic_error("gated residual: invalid form");
}

template <Form Kind>
Launch select_combine_norm_h5120(Operands o) {
    if (o.input == o.residual) {
        if (o.columns >= 832) return launch_materialized_norm<5120, Kind, 320, 8, true>;
        return o.columns <= 256 ? launch_norm_rows<5120, Kind, 512> : launch_norm_rows<5120, Kind>;
    }
    return o.columns <= 640 ? launch_norm_rows<5120, Kind, 512> : launch_norm_rows<5120, Kind>;
}

Launch select_h5120(Form form, Operands o) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm_rows<5120, Form::ExpandNorm, 512>;
    case Form::GroupedNorm:
        return launch_norm_rows<5120, Form::GroupedNorm, 512>;
    case Form::Combine:
        return launch_combine<5120, Form::Combine>;
    case Form::CombineNorm:
        return select_combine_norm_h5120<Form::CombineNorm>(o);
    case Form::AddNorm:
        return select_combine_norm_h5120<Form::AddNorm>(o);
    }
    throw std::logic_error("gated residual: invalid form");
}
} // namespace

void validate_norm_combine_width(int width) {
    if (width != 2560 && width != 5120)
        throw std::invalid_argument("gated residual: unsupported residual width");
}

void launch_norm_combine(Form form, Operands operands, CudaExecutionView execution) {
    validate_norm_combine_width(operands.width);
    const auto launch = operands.width == 2560 ? select_h2560(form, operands)
                                               : select_h5120(form, operands);
    launch(operands, execution);
}
} // namespace ninfer::ops::detail::hc
