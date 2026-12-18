// Workload with up to 32 branches. An input word holds the branch number in its top 5 bits and
// the initial value in the other 27. Branch 0 loops rounds_first times, every other branch
// loops rounds_other times. All branches do the same amount of work per round but are
// separate code with their own constants.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define WORK_INLINE __host__ __device__ __forceinline__
#else
#define WORK_INLINE inline
#endif

using Word = std::uint32_t;
constexpr unsigned kBranchBits = 5;
constexpr unsigned kMaxBranches = 1u << kBranchBits;
constexpr Word kValueMask = (1u << (32 - kBranchBits)) - 1u;

struct Params {
    const Word* input;
    Word* output;
    const unsigned* order;    // sorted CUDA path only: task handled by each thread
    unsigned rounds_first;    // loop length of branch 0
    unsigned rounds_other;    // loop length of branches 1..31
    unsigned key_bits;        // number of low bits of the branch number used as the grouping key
    unsigned long long handle;   // branch-as-a-ray path only: acceleration structure with the strips
};

WORK_INLINE unsigned branch_of(Word input) { return input >> (32 - kBranchBits); }

template<unsigned K> WORK_INLINE Word run_branch(Word x, unsigned rounds) {
    const Word mul = 0x7feb352du + 0x00020002u * K;
    const Word add = 0x9e3779b9u * (K + 1u);
    const unsigned s1 = 13u + K % 5u, s2 = 9u + K % 7u;
    for (unsigned r = 0; r < rounds; ++r) {
        x ^= x >> s1;
        x *= mul;
        x += add;
        x ^= x << s2;
    }
    return x;
}

// The work of branch b on the value x.
WORK_INLINE Word branch_work_of(Word x, unsigned b, unsigned rounds_first, unsigned rounds_other) {
    const unsigned rounds = b == 0 ? rounds_first : rounds_other;
#define SKEW_CASE(k) case k: return run_branch<k>(x, rounds);
    switch (b) {
        SKEW_CASE(0)  SKEW_CASE(1)  SKEW_CASE(2)  SKEW_CASE(3)  SKEW_CASE(4)  SKEW_CASE(5)
        SKEW_CASE(6)  SKEW_CASE(7)  SKEW_CASE(8)  SKEW_CASE(9)  SKEW_CASE(10) SKEW_CASE(11)
        SKEW_CASE(12) SKEW_CASE(13) SKEW_CASE(14) SKEW_CASE(15) SKEW_CASE(16) SKEW_CASE(17)
        SKEW_CASE(18) SKEW_CASE(19) SKEW_CASE(20) SKEW_CASE(21) SKEW_CASE(22) SKEW_CASE(23)
        SKEW_CASE(24) SKEW_CASE(25) SKEW_CASE(26) SKEW_CASE(27) SKEW_CASE(28) SKEW_CASE(29)
        SKEW_CASE(30) SKEW_CASE(31)
    }
#undef SKEW_CASE
    return x;
}

WORK_INLINE Word branch_work(Word input, unsigned rounds_first, unsigned rounds_other) {
    return branch_work_of(input & kValueMask, branch_of(input), rounds_first, rounds_other);
}
#undef WORK_INLINE
