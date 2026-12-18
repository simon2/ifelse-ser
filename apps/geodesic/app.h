// The distance and the two directions of the shortest path between two places on the WGS84
// ellipsoid, computed with GeographicLib's solver: a series of special cases, and Newton's
// method with a number of steps that depends on the two places.
#pragma once
#include "geodesic_inverse.h"

#define APP_NAME "geodesic"
#define APP_BRANCHES 4
#define APP_INNER_REGROUP 1
constexpr unsigned kKeyBits = 2, kBranches = APP_BRANCHES;

struct PlacePair { double lat1, lon1, lat2, lon2; };
struct Inputs {
    const PlacePair* pairs;
    const geod_geodesic* ellipsoid;
};
struct Result { double s12, azi1, azi2; };

// The kind of a pair, from the coordinates alone: 0 the path runs along a meridian or the
// equator, 1 the places are less than about a tenth of a degree apart, 2 neither, 3 the places
// are almost opposite each other on the globe, where Newton's method needs the most steps.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const PlacePair p = in.pairs[i];
    double dlon = fabs(p.lon2 - p.lon1);
    if (dlon > 180.0) dlon = 360.0 - dlon;
    if (dlon == 0.0 || dlon == 180.0 || (p.lat1 == 0.0 && p.lat2 == 0.0 && dlon < 179.0) || fabs(p.lat1) == 90.0 || fabs(p.lat2) == 90.0) return 0;
    if (dlon < 0.1 && fabs(p.lat2 - p.lat1) < 0.1) return 1;
    if (dlon > 178.0 && fabs(p.lat1 + p.lat2) < 2.0) return 3;
    return 2;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    const PlacePair p = in.pairs[i];
    double s12, salp1, calp1, salp2, calp2;
    geod_geninverse_int(in.ellipsoid, regroup, p.lat1, p.lon1, p.lat2, p.lon2, &s12, &salp1, &calp1, &salp2, &calp2,
                        nullptr, nullptr, nullptr, nullptr);
    return Result{s12, atan2dx(salp1, calp1), atan2dx(salp2, calp2)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
