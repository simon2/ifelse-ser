// The brightness of a star at one moment while its planet passes in front of it. The geometry
// decides the formula: no overlap, the star covered, the planet across the edge of the star,
// or the planet in front of the disc. The last two need elliptic integrals.
#pragma once
#include "upstream/quadratic_ld.h"

#define APP_NAME "transit"
#define APP_BRANCHES 5
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 3, kBranches = APP_BRANCHES;

struct Inputs {
    const double* distance;      // between the centres, in radii of the star
    const double* planet;        // radius of the planet, in the same unit
    double c1, c2;               // darkening of the star towards its edge
};
struct Result { double flux; };

// 0 no overlap, 1 star covered, 2 across the edge, 3 in front of the disc, 4 the planet's edge
// at the centre of the star.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const double d = fabs(in.distance[i]), p = in.planet[i];
    if (d >= 1.0 + p) return 0;
    if (p >= 1.0 && d <= p - 1.0) return 1;
    if (fabs(p - d) < 1.0e-14) return 4;
    return d > fabs(1.0 - p) ? 2 : 3;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    return Result{quadratic_ld(in.distance[i], in.planet[i], in.c1, in.c2)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
