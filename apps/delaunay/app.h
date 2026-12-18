// The check of a tetrahedral mesh for the Delaunay property: for two tetrahedra that share a
// face, the corner of one must not lie inside the sphere around the other. For most pairs plain
// arithmetic gives the answer; the others need exact arithmetic, which takes far longer.
#pragma once
#include "insphere.h"

#define APP_NAME "delaunay"
#define APP_BRANCHES 2
#define APP_INNER_REGROUP 1
constexpr unsigned kKeyBits = 1, kBranches = APP_BRANCHES;

struct Corners { int v[5]; };    // a tetrahedron and the opposite corner of its neighbour
struct Inputs {
    const Corners* pairs;
    const RealType (*points)[3];
    const RealType* constants;
    RealType* storage;           // room for the exact arithmetic
    const int* slot;             // which part of it a task uses; only tasks that need it have one
};
struct Result { int side; };     // 1 inside, -1 outside, 0 exactly on the sphere

template<class Regroup> HD RealType determinant(const Inputs& in, unsigned i, Regroup regroup) {
    const Corners c = in.pairs[i];
    RealType* room = in.storage ? in.storage + static_cast<size_t>(in.slot[i]) * PredicateTotalSize : nullptr;
    return insphereFastAdaptExact(in.constants, room, in.points[c.v[0]], in.points[c.v[1]], in.points[c.v[2]], in.points[c.v[3]], in.points[c.v[4]], regroup);
}

HD unsigned task_key(const Inputs& in, unsigned i) { return in.slot[i] >= 0 ? 1u : 0u; }

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    const RealType det = determinant(in, i, regroup);
    return Result{det > 0 ? 1 : det < 0 ? -1 : 0};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
