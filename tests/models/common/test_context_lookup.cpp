#include "models/common/speculative/context_lookup.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using ninfer::TokenId;
using ninfer::models::speculative::ContextLookupState;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_basic_and_edges() {
    ContextLookupState state;
    std::vector<TokenId> out;
    const std::vector<TokenId> seq{1, 2, 3, 4, 5};
    require(state.propose(seq, 0, 7, out) == 0 && out.empty(), "ngram=0 should not propose");
    require(state.propose(seq, 1, 7, out) == 0 && out.empty(), "ngram=1 should not propose");
    require(state.propose(seq, 5, 7, out) == 0 && out.empty(), "len == ngram cannot match earlier");
    require(state.propose(seq, 2, 0, out) == 0 && out.empty(), "max_drafts=0 should not propose");
}

void test_newest_match_and_cursor() {
    ContextLookupState state;
    std::vector<TokenId> out;
    // Pattern [10, 20, 30] appears twice: once followed by [99, 98, 97], later by [40, 50, 60, 70].
    std::vector<TokenId> input{10, 20, 30, 99, 98, 97, 1, 10, 20, 30, 40, 50, 60, 70, 80, 90};
    std::vector<TokenId> output{2, 10, 20, 30};

    // Newest match must pick [40, 50, 60] (capped at max_drafts=3).
    const auto n1 = state.propose(input, output, 3, 3, out);
    require(n1 == 3 && out == std::vector<TokenId>({40, 50, 60}),
            "newest match should prefer later occurrence");

    // Simulate accepting all 3 drafts + bonus token 70 -> cursor advances in O(K) and proposes [80, 90, 2].
    output.insert(output.end(), {40, 50, 60, 70});
    const auto n2 = state.propose(input, output, 3, 3, out);
    require(n2 == 3 && out == std::vector<TokenId>({80, 90, 2}),
            "cursor continuation failed across input/output boundary");

    // Simulate divergence (bonus token 777 != 80) -> cursor invalidates, reverse scan misses.
    output.push_back(777);
    const auto n3 = state.propose(input, output, 3, 3, out);
    require(n3 == 0 && out.empty(), "diverged tail should miss cleanly");

    // Re-enter match across input/output boundary: [99, 98, 97] -> proposes [1, 10, 20].
    output.insert(output.end(), {10, 20, 30, 99});
    const auto n4 = state.propose(input, output, 4, 3, out);
    require(n4 == 3 && out == std::vector<TokenId>({98, 97, 1}),
            "reverse scan after divergence did not recover");
}

void test_periodic_pattern() {
    ContextLookupState state;
    std::vector<TokenId> out;
    std::vector<TokenId> input{7, 8, 9, 7, 8};
    std::vector<TokenId> output;

    const auto n1 = state.propose(input, output, 2, 5, out);
    // Match at index 0..1 -> continuation from index 2: [9, 7, 8] (3 available).
    require(n1 == 3 && out == std::vector<TokenId>({9, 7, 8}),
            "periodic initial continuation differs");

    // Accept [9, 7, 8] -> total sequence is [7, 8, 9, 7, 8, 9, 7, 8]; cursor advances to index 5!
    output.insert(output.end(), {9, 7, 8});
    const auto n2 = state.propose(input, output, 2, 5, out);
    require(n2 == 3 && out == std::vector<TokenId>({9, 7, 8}),
            "periodic cursor continuation failed");
}

} // namespace

int main() {
    try {
        test_basic_and_edges();
        test_newest_match_and_cursor();
        test_periodic_pattern();
        std::cout << "PASS context lookup n-gram matcher\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
