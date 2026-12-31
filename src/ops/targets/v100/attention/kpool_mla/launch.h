#pragma once

#include "common/attention/kpool_mla_operands.h"

namespace ninfer::ops::v100_attn::kpool {

void sparse(common::kpool::Batch, const Tensor&, const KpoolMlaFactors&, const PagedKvTrackView&,
            unsigned, const SparseBlockSelection&, const Tensor&, KpoolMlaGeometry, WorkspaceArena&,
            Tensor&, const ExecutionView&, KpoolSparseMlaOptions, int sms);

} // namespace ninfer::ops::v100_attn::kpool
