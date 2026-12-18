// CPU implementations of the alignment score used to check the device code. Host code.
// They share only the two gap constants with sw_kernel.h: they read the substitution matrix
// directly, use plain int cells, and treat missing predecessors as minus infinity.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include "blosum62.h"
#include "sw_kernel.h"

constexpr int kMinusInfinity = -(1 << 28);

// Gotoh's recurrences, with the query in the outer and the target in the inner loop (the
// device code has them the other way round). `up` is the state of a gap that ends at the
// current query residue, `left` of one that ends at the current target residue.
inline int reference_score(const unsigned char* query, std::size_t m, const unsigned char* target, std::size_t n) {
    std::vector<int> h_above(n + 1, 0), up(n + 1, kMinusInfinity);
    int best = 0;
    for (std::size_t i = 1; i <= m; ++i) {
        const signed char* const row = kBlosum62[query[i - 1]];
        int diagonal = 0;               // H(i-1, j-1)
        int h_left = 0;                 // H(i, j-1)
        int left = kMinusInfinity;
        for (std::size_t j = 1; j <= n; ++j) {
            up[j] = std::max(up[j], h_above[j] - kGapOpen) - kGapExtend;
            left = std::max(left, h_left - kGapOpen) - kGapExtend;
            const int h = std::max(std::max(0, diagonal + row[target[j - 1]]), std::max(up[j], left));
            diagonal = h_above[j];
            h_above[j] = h;
            h_left = h;
            best = std::max(best, h);
        }
    }
    return best;
}

// The score by its definition, without gap states: every cell looks back over all gap lengths
// k with the cost kGapOpen + k * kGapExtend (Smith and Waterman's formulation with a general
// gap function). Time m * n * (m + n); for short sequences, to check reference_score.
inline int definition_score(const unsigned char* query, std::size_t m, const unsigned char* target, std::size_t n) {
    std::vector<int> h((m + 1) * (n + 1), 0);
    const auto at = [&](std::size_t i, std::size_t j) -> int& { return h[i * (n + 1) + j]; };
    int best = 0;
    for (std::size_t i = 1; i <= m; ++i) {
        for (std::size_t j = 1; j <= n; ++j) {
            int value = std::max(0, at(i - 1, j - 1) + kBlosum62[query[i - 1]][target[j - 1]]);
            for (std::size_t k = 1; k <= i; ++k)
                value = std::max(value, at(i - k, j) - kGapOpen - static_cast<int>(k) * kGapExtend);
            for (std::size_t k = 1; k <= j; ++k)
                value = std::max(value, at(i, j - k) - kGapOpen - static_cast<int>(k) * kGapExtend);
            at(i, j) = value;
            best = std::max(best, value);
        }
    }
    return best;
}
