#pragma once

#include "ninfer/types.h"

namespace ninfer::models::qwen4 {

struct ExecutionShape {
    std::uint32_t max_context, max_concurrency, prefill_chunk, draft_tokens;
    KvCacheStorage kv_storage;
    EnginePurpose purpose;
    bool context_cache = false;
    bool cuda_graph    = false;
    bool gpu_timing    = false;
    SpeculativeLengthPolicy length_policy = SpeculativeLengthPolicy::Adaptive;
    LinearStateDType linear_state_dtype   = LinearStateDType::Float32;

    SpeculativeBackend speculative     = SpeculativeBackend::None;
    bool narrow_dflash_targets         = false;
    std::uint32_t lookup_ngram         = 0;
    std::uint32_t lookup_draft_tokens  = 0;

    bool operator==(const ExecutionShape&) const = default;
};

} // namespace ninfer::models::qwen4
