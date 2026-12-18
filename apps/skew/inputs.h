#pragma once
#include "workload.h"
#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// n tasks over `branches` branches. Branch 0 gets round(n * share0) tasks, the rest is split
// evenly over branches 1..branches-1. "grouped" keeps the tasks sorted by branch, "shuffled"
// permutes the same records with a fixed seed.
inline std::vector<Word> make_input(unsigned n, unsigned branches, double share0, const std::string& layout) {
    if (branches < 2 || branches > kMaxBranches) throw std::invalid_argument("branches must be 2..32");
    if (share0 <= 0.0 || share0 >= 1.0) throw std::invalid_argument("share of branch 0 must be in (0,1)");
    std::vector<Word> data(n);
    const unsigned first = std::min<unsigned>(n, static_cast<unsigned>(n * share0 + 0.5));
    const unsigned rest = n - first, others = branches - 1;
    unsigned i = 0;
    for (; i < first; ++i) data[i] = (i * 0x6c8e9cf5u + 12345u) & kValueMask;
    for (unsigned b = 1; b <= others; ++b) {
        const unsigned end = first + static_cast<unsigned>(static_cast<unsigned long long>(rest) * b / others);
        for (; i < end; ++i) data[i] = ((i * 0x6c8e9cf5u + 12345u) & kValueMask) | (b << (32 - kBranchBits));
    }
    if (layout == "shuffled") {
        std::mt19937 rng(12345);
        std::shuffle(data.begin(), data.end(), rng);
    } else if (layout != "grouped") {
        throw std::invalid_argument("layout must be grouped or shuffled");
    }
    return data;
}
