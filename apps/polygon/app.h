// Is a point inside a polygon, for pairs of one point and one polygon. The test is the one of
// cuSpatial (https://github.com/rapidsai/cuspatial, branch-25.04,
// cpp/include/cuspatial/detail/algorithm/is_point_in_polygon.cuh and
// cpp/include/cuspatial/detail/utility/floating_point.cuh), Copyright (c) 2022-2024 NVIDIA
// CORPORATION, Apache License 2.0. Changes: the iterators over rings and vertices are replaced
// by index ranges into flat arrays, the swap is written out, and the functions are usable on
// host and device. The arithmetic and the order of the tests are unchanged.
#pragma once
#include <cmath>
#include <cstdint>

#define APP_NAME "polygon"
#define APP_BRANCHES 32
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 5, kBranches = APP_BRANCHES;

struct Point2 { double x, y; };

struct Inputs {
    const unsigned* pair_point;      // the two members of every pair
    const unsigned* pair_polygon;
    const Point2* points;
    const unsigned* ring_begin;      // rings of polygon g: ring_begin[g] .. ring_begin[g+1]-1
    const unsigned* vertex_begin;    // vertices of ring r: vertex_begin[r] .. vertex_begin[r+1]-1
    const Point2* vertices;
};

struct Result { std::uint32_t inside; };

HD std::uint64_t biased_bits(double v) {
    union { double f; std::uint64_t b; } u;
    u.f = v;
    const std::uint64_t sign = std::uint64_t{1} << 63;
    return u.b & sign ? ~u.b + 1 : u.b | sign;
}

// Equal up to 4 units in the last place.
HD bool float_equal(double a, double b) {
    if (a != a || b != b) return false;
    const std::uint64_t x = biased_bits(a), y = biased_bits(b);
    return x >= y ? (x - y) <= 4 : (y - x) <= 4;
}

HD bool is_point_in_polygon(const Point2& test_point, const Inputs& in, unsigned polygon) {
    bool point_is_within = false;
    bool point_on_edge = false;
    const unsigned ring_end = in.ring_begin[polygon + 1];
    for (unsigned ring = in.ring_begin[polygon]; ring < ring_end; ++ring) {
        const unsigned first = in.vertex_begin[ring], last = in.vertex_begin[ring + 1];
        Point2 b = in.vertices[last - 1];
        bool y0_flag = b.y > test_point.y;
        bool y1_flag;
        for (unsigned v = first; v < last; ++v) {
            const Point2 a = in.vertices[v];
            double run = b.x - a.x;
            double rise = b.y - a.y;
            if (float_equal(run, 0.0) && float_equal(rise, 0.0)) continue;
            double rise_to_point = test_point.y - a.y;
            double run_to_point = test_point.x - a.x;
            bool is_collinear = float_equal(run * rise_to_point, run_to_point * rise);
            if (is_collinear) {
                double minx = a.x;
                double maxx = b.x;
                if (minx > maxx) { const double t = minx; minx = maxx; maxx = t; }
                if (minx <= test_point.x && test_point.x <= maxx) {
                    point_on_edge = true;
                    break;
                }
            }
            y1_flag = a.y > test_point.y;
            if (y1_flag != y0_flag) {
                double lhs = (test_point.x - a.x) * rise;
                double rhs = run * rise_to_point;
                if ((lhs < rhs) != y1_flag) { point_is_within = !point_is_within; }
            }
            b = a;
            y0_flag = y1_flag;
        }
        if (point_on_edge) {
            point_is_within = false;
            break;
        }
    }
    return point_is_within;
}

// The kind of a pair is the size class of its polygon: two classes per doubling of the number
// of vertices.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const unsigned g = in.pair_polygon[i];
    unsigned n = in.vertex_begin[in.ring_begin[g + 1]] - in.vertex_begin[in.ring_begin[g]];
    unsigned log2 = 0;
    for (unsigned m = n; m > 1; m >>= 1) ++log2;
    const unsigned key = 2 * log2 + (log2 ? (n >> (log2 - 1)) & 1u : 0u);
    return key < kBranches ? key : kBranches - 1;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    return Result{is_point_in_polygon(in.points[in.pair_point[i]], in, in.pair_polygon[i]) ? 1u : 0u};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
