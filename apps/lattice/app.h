// Flow through a rock, one time step of the lattice Boltzmann method: a task is one cell of the
// grid. Cells inside the solid do nothing, the others stream and collide. The distribution
// functions are updated in place.
#pragma once
constexpr float kViscosity = 1.0f / 6.0f;   // in units of the lattice
#include "upstream/stream_collide.h"

#define APP_NAME "lattice"
#define APP_BRANCHES 2
#define APP_INNER_REGROUP 0
#define APP_STATE 1
constexpr unsigned kKeyBits = 1, kBranches = APP_BRANCHES;

constexpr unsigned kSide = 400;             // cells along each edge of the scan
using Rock = Lattice<kSide, kSide, kSide>;

struct Inputs {
    const unsigned* cell;                   // the cell each task handles, nullptr for task i = cell i
    fpxx* fi;
    const unsigned char* flags;
    unsigned long long t;                   // time step; its parity decides where the values lie
    float force;
};
struct Result {};

HD unsigned cell_of(const Inputs& in, unsigned i) { return in.cell ? in.cell[i] : i; }

HD unsigned task_key(const Inputs& in, unsigned i) { return (in.flags[cell_of(in, i)] & TYPE_BO) == TYPE_S ? 0u : 1u; }

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    Rock::stream_collide(cell_of(in, i), in.fi, nullptr, nullptr, in.flags, in.t, in.force, 0.0f, 0.0f);
    return {};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) {
    if constexpr (K == 0) return {};
    return run_task(in, i, NoRegroup{});
}
