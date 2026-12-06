#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    }
    return "unknown";
}

[[nodiscard]] inline SpeculativeLengthPolicy
parse_speculative_length_policy(std::string_view value) {
    if (value == "adaptive") return SpeculativeLengthPolicy::Adaptive;
    if (value == "fixed") return SpeculativeLengthPolicy::Fixed;
    throw std::invalid_argument("invalid speculative length policy: " + std::string(value));
}

[[nodiscard]] inline const char*
speculative_length_policy_name(SpeculativeLengthPolicy policy) noexcept {
    switch (policy) {
    case SpeculativeLengthPolicy::Adaptive:
        return "adaptive";
    case SpeculativeLengthPolicy::Fixed:
        return "fixed";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    if (options.lookup_ngram == 1) {
        throw std::invalid_argument("--lookup-ngram must be 0 or >= 2");
    }
    if (options.lookup_draft_tokens != 0 && options.lookup_ngram == 0) {
        throw std::invalid_argument("--lookup-draft-tokens requires --lookup-ngram >= 2");
    }
    if (options.lookup_draft_tokens > 15) {
        throw std::invalid_argument("--lookup-draft-tokens must be in [1,15]");
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("nonzero drafts or an optimized proposal head require an "
                                        "enabled speculative backend");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens == 0 || options.draft_tokens > 5) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5]");
        }
        break;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        break;
    case SpeculativeBackend::DFlash2:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15]");
        }
        break;
    case SpeculativeBackend::DSpark:
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec dspark requires --draft-tokens in [1,7]");
        }
        break;
    default:
        throw std::invalid_argument("invalid speculative backend");
    }
    if (options.lookup_ngram >= 2 && options.lookup_draft_tokens > options.draft_tokens) {
        throw std::invalid_argument("--lookup-draft-tokens cannot exceed --draft-tokens");
    }
}

} // namespace ninfer::product
