#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define WORK_INLINE __host__ __device__ __forceinline__
#else
#define WORK_INLINE inline
#endif

using Word = std::uint32_t;
struct Params {
    const Word* input;
    Word* output;
    unsigned rounds;
};

WORK_INLINE bool take_a(Word input) { return (input >> 31) != 0; }

WORK_INLINE Word branch_work(Word input, bool use_a, unsigned rounds) {
    Word x = input & 0x7fffffffu;
    if (use_a) {
        for (unsigned r = 0; r < rounds; ++r) {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
        }
    } else {
        for (unsigned r = 0; r < rounds; ++r) {
            x += 0x9e3779b9u;
            x ^= x << 13;
            x *= 0x846ca68bu;
        }
    }
    return x;
}
#undef WORK_INLINE
