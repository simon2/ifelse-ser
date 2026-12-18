// Smith-Waterman local alignment score with affine gaps (Gotoh's recurrences) of one database
// sequence against a fixed query, shared by the CUDA kernels, the OptiX programs and the host.
// The algorithm is public (Smith and Waterman, J. Mol. Biol. 147, 1981; Gotoh, J. Mol. Biol.
// 162, 1982). The code below is written for this benchmark and contains no code of an
// alignment tool.
//
// Scoring: substitution scores through a query profile (profile[c * qlen + q] is the score of
// residue code c against query residue q), and a gap of k residues in either sequence costs
// kGapOpen + k * kGapExtend, so the first residue of a gap costs kGapOpen + kGapExtend.
//
// With t numbering the target (database) residues and q the query residues, and with
// H(-1, q) = H(t, -1) = 0 and E(-1, q) = F(t, -1) = minus infinity:
//   E(t, q) = max(E(t-1, q), H(t-1, q) - kGapOpen) - kGapExtend     a gap ends at target residue t
//   F(t, q) = max(F(t, q-1), H(t, q-1) - kGapOpen) - kGapExtend     a gap ends at query residue q
//   H(t, q) = max(0, H(t-1, q-1) + profile[target[t]][q], E(t, q), F(t, q))
// The score is the largest H(t, q). Integer arithmetic only.
//
// A task keeps one row of cells, H(t-1, q) and E(t-1, q) for every q, in global memory and
// rewrites it once per target residue, so its work is qlen * (target length) cell updates.
#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define SW_FN __host__ __device__ __forceinline__
#else
#define SW_FN inline
#endif

constexpr int kGapOpen = 10;
constexpr int kGapExtend = 2;

// A cell holds H in its low and E in its high 16 bits. 0 <= H <= 11 * qlen and
// -(kGapOpen + kGapExtend) <= E < H, so both fit for queries up to kMaxQueryLength residues.
typedef std::uint32_t Cell;
constexpr unsigned kMaxQueryLength = 32767 / 11;

// Length classes (see length_class) have kExponentBits bits for floor(log2(length)), which
// covers lengths below 2^16, followed by Params::fraction_bits bits.
constexpr unsigned kExponentBits = 4;
constexpr unsigned kMaxLength = 65535;

// The branch-as-a-ray path has one strip per length class with this many fraction bits.
constexpr unsigned kStripFractionBits = 2;
constexpr unsigned kLengthStrips = 1u << (kExponentBits + kStripFractionBits);

struct Params {
    const unsigned char* residues;   // residue codes of the database sequences, concatenated
    const unsigned* first;           // position of the first residue of each sequence
    const unsigned* lengths;         // residues per sequence
    const signed char* profile;      // 24 rows of qlen scores
    Cell* rows;                      // cell q of slot s is rows[s * slot_stride + q * q_stride]
    int* scores;                     // result per sequence
    unsigned qlen;
    unsigned slot_stride;
    unsigned q_stride;
    unsigned fraction_bits;          // resolution of the length classes used as reorder hints
    unsigned long long handle;       // rt_hm_ser only: acceleration structure with the strips
};

SW_FN int larger(int a, int b) { return a > b ? a : b; }

SW_FN Cell pack(int h, int e) { return (static_cast<Cell>(e) << 16) | (static_cast<Cell>(h) & 0xffffu); }

// Sets the row of `slot` to the state before the first target residue. The stored E of
// -kGapOpen stands for minus infinity: both give E(0, q) = -(kGapOpen + kGapExtend).
SW_FN void clear_row(const Params& p, unsigned slot) {
    Cell* cell = p.rows + static_cast<std::size_t>(slot) * p.slot_stride;
    const std::size_t step = p.q_stride;
    const unsigned qlen = p.qlen;
    const Cell empty = pack(0, -kGapOpen);
    for (unsigned q = 0; q < qlen; ++q, cell += step) *cell = empty;
}

// Advances the task in `slot` over the target residues [from, to) of `sequence`. `best` is the
// largest H of the residues before `from`; the return value includes the new ones.
SW_FN int align_part(const Params& p, unsigned sequence, unsigned slot, unsigned from, unsigned to, int best) {
    Cell* const row = p.rows + static_cast<std::size_t>(slot) * p.slot_stride;
    const std::size_t step = p.q_stride;
    const unsigned qlen = p.qlen;
    const signed char* const profile = p.profile;
    const unsigned char* const target = p.residues + p.first[sequence];
    for (unsigned t = from; t < to; ++t) {
        const signed char* const scores = profile + static_cast<std::size_t>(target[t]) * qlen;
        Cell* cell = row;
        int diagonal = 0;     // H(t-1, q-1)
        int left = 0;         // H(t, q-1)
        int f = -kGapOpen;    // stands for F(t, -1): it gives F(t, 0) = -(kGapOpen + kGapExtend)
        for (unsigned q = 0; q < qlen; ++q, cell += step) {
            const Cell up = *cell;
            const int up_h = static_cast<int>(up & 0xffffu);
            const int up_e = static_cast<std::int16_t>(up >> 16);
            const int e = larger(up_e, up_h - kGapOpen) - kGapExtend;
            f = larger(f, left - kGapOpen) - kGapExtend;
            const int h = larger(larger(diagonal + scores[q], 0), larger(e, f));
            *cell = pack(h, e);
            diagonal = up_h;
            left = h;
            best = larger(best, h);
        }
    }
    return best;
}

// The whole task: the score of `sequence` against the query, computed in the row of `slot`.
SW_FN int align(const Params& p, unsigned sequence, unsigned slot) {
    clear_row(p, slot);
    return align_part(p, sequence, slot, 0, p.lengths[sequence], 0);
}

// Logarithmic length class: floor(log2(length)) followed by the next fraction_bits bits of
// length, that is 2^fraction_bits classes per octave. Lengths within one class differ by less
// than a factor 1 + 2^-fraction_bits. 1 <= length <= kMaxLength.
SW_FN unsigned length_class(unsigned length, unsigned fraction_bits) {
#ifdef __CUDA_ARCH__
    const unsigned exponent = 31u - static_cast<unsigned>(__clz(static_cast<int>(length)));
#else
    const unsigned exponent = 31u - static_cast<unsigned>(__builtin_clz(length));
#endif
    const unsigned fraction = exponent >= fraction_bits ? length >> (exponent - fraction_bits)
                                                        : length << (fraction_bits - exponent);
    return (exponent << fraction_bits) | (fraction & ((1u << fraction_bits) - 1u));
}
