#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::speculative {

// Lossless prompt/history n-gram matcher for zero-cost speculative drafting.
// Maintains a per-sequence continuation cursor so consecutive matched rounds advance in O(K),
// falling back to a reverse scan for the newest exact trailing n-gram occurrence on divergence.
class ContextLookupState {
public:
    void reset() noexcept {
        cursor_.reset();
        last_len_ = 0;
    }

    // Propose up to `max_drafts` continuation tokens from `input || output` using trailing `ngram`.
    // Returns the number of drafted tokens appended into `out` (cleared first).
    std::uint32_t propose(std::span<const TokenId> input, std::span<const TokenId> output,
                          std::uint32_t ngram, std::uint32_t max_drafts,
                          std::vector<TokenId>& out) {
        out.clear();
        const std::size_t in_len = input.size();
        const std::size_t total  = in_len + output.size();
        if (ngram < 2 || max_drafts == 0 || total <= ngram) {
            reset();
            return 0;
        }
        const auto at = [&](std::size_t idx) noexcept -> TokenId {
            return idx < in_len ? input[idx] : output[idx - in_len];
        };

        // 1. O(K) cursor continuation fast path when all newly committed tokens matched.
        if (cursor_.has_value() && total >= last_len_) {
            const std::size_t delta = total - last_len_;
            const std::size_t next  = *cursor_ + delta;
            if (next < total) {
                bool ok = true;
                for (std::size_t j = 0; j < delta; ++j) {
                    if (at(*cursor_ + j) != at(last_len_ + j)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    const std::size_t count = std::min<std::size_t>(max_drafts, total - next);
                    out.reserve(count);
                    for (std::size_t j = 0; j < count; ++j) out.push_back(at(next + j));
                    cursor_   = next;
                    last_len_ = total;
                    return static_cast<std::uint32_t>(count);
                }
            }
            cursor_.reset();
        }

        // 2. Reverse scan for the newest exact match of the trailing n-gram ending before total-1.
        const std::size_t n          = ngram;
        const std::size_t needle_pos = total - n;
        const TokenId tail_tok       = at(total - 1);
        const TokenId head_tok       = at(needle_pos);
        // Bound worst-case reverse scan to 256K tokens (full context window on V100).
        constexpr std::size_t kMaxScanWindow = 262144;
        const std::size_t earliest           = needle_pos > kMaxScanWindow ? needle_pos - kMaxScanWindow : 0;

        for (std::size_t end = total - 1; end >= earliest + n; --end) {
            const std::size_t start = end - n;
            if (at(end - 1) != tail_tok || at(start) != head_tok) continue;
            bool match = true;
            for (std::size_t j = 1; j + 1 < n; ++j) {
                if (at(start + j) != at(needle_pos + j)) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const std::size_t count = std::min<std::size_t>(max_drafts, total - end);
                out.reserve(count);
                for (std::size_t j = 0; j < count; ++j) out.push_back(at(end + j));
                cursor_   = end;
                last_len_ = total;
                return static_cast<std::uint32_t>(count);
            }
        }

        last_len_ = total;
        return 0;
    }

    std::uint32_t propose(std::span<const TokenId> tokens, std::uint32_t ngram,
                          std::uint32_t max_drafts, std::vector<TokenId>& out) {
        return propose(tokens, {}, ngram, max_drafts, out);
    }

private:
    std::optional<std::size_t> cursor_;
    std::size_t last_len_ = 0;
};

} // namespace ninfer::models::speculative
