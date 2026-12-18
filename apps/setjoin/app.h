// Pairs of similar texts: a task is one set of tokens, which is intersected with every
// candidate that a prefix filter has left. The sets have from no to thousands of candidates.
// The kind of a task is the size class of its list of candidates.
#pragma once
#include "upstream/scenario_a.h"

#define APP_NAME "setjoin"
#define APP_BRANCHES 32
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 5, kBranches = APP_BRANCHES;

struct Inputs {
    DeviceCollection sets;
    DeviceCandidates candidates;
    double threshold;            // smallest Jaccard similarity of a similar pair
};
struct Result { unsigned pairs; };

// Two classes per doubling of the number of candidates.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const unsigned n = in.candidates.sizes[i];
    if (n == 0) return 0;
    unsigned log2 = 0;
    for (unsigned m = n; m > 1; m >>= 1) ++log2;
    const unsigned key = 1 + 2 * log2 + (log2 ? (n >> (log2 - 1)) & 1u : 0u);
    return key < kBranches ? key : kBranches - 1;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    return Result{scenarioA(in.sets, in.sets, in.candidates, in.threshold, i)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
