// Exact nearest neighbour in a k-d tree: tree layout and the search of one query, shared by
// the CUDA kernels, the OptiX programs and the host.
// The tree is the bucket k-d tree of Friedman, Bentley and Finkel, "An algorithm for finding
// best matches in logarithmic expected time", ACM Trans. Math. Softw. 3 (1977): every node
// splits its points at the median of the coordinate with the largest spread, leaves hold a
// few points. The search goes down to the leaf on the query's side first and keeps the other
// child of every node it passes on an explicit stack, together with a lower bound on the
// squared distance from the query to that child's region; a stacked child is searched only if
// its bound does not exceed the best squared distance found so far. The bound of a far child
// is the larger of its parent's bound and the squared distance to the splitting plane.
// Written from the published description; no code is taken from an existing library.
// The result of a query is the point with the smallest (squared distance, point number), the
// query point itself left out, and does not depend on which thread runs the search.
#pragma once
#include <cmath>
#include <cstdint>

#ifndef TW_FN
#ifdef __CUDACC__
#define TW_FN __host__ __device__ __forceinline__
#else
#define TW_FN inline
#endif
#endif

constexpr std::uint32_t kKdLeaf = 0x80000000u;
constexpr std::uint32_t kKdDone = 0xffffffffu;
constexpr unsigned kKdStack = 24;       // one stacked child per level

// Nodes are stored in depth-first order: the left child of node k is node k + 1.
struct KdNode {
    float split;            // inner node: coordinates on the left are <= split, on the right >= split
    std::uint32_t link;     // inner node: its right child; leaf: its first point in tree order
    std::uint32_t info;     // inner node: the splitting coordinate; leaf: kKdLeaf | number of points
};

struct KdTree {
    const KdNode* nodes;          // node 0 is the root
    const float* points;          // the points in tree order, `dim` values each
    const std::uint32_t* ids;     // tree order: the number of the point in the input
    std::uint32_t dim;
};

struct Neighbour {
    std::uint32_t id;       // number of the nearest other point in the input
    float dist2;            // squared distance to it
    std::uint32_t visits;   // number of nodes the search looked at
};

struct NnParams {
    KdTree tree;
    const float* queries;     // the points in input order; launch index i searches for point i
    Neighbour* out;
    std::uint32_t interval;   // node visits between two reorder calls
    unsigned long long handle;   // rt_hm_ser only: acceleration structure holding the strip
    std::uint32_t* stacks;       // rt_hm_ser only: 2 * kKdStack words per launch index
};

// What a search carries besides its stack.
struct NnCursor {
    std::uint32_t cur;        // node to look at next, kKdDone when the search is over
    float bound;              // lower bound on the squared distance to the region of `cur`
    float best;               // smallest squared distance so far
    std::uint32_t best_id;
    std::uint32_t visits;
    std::uint32_t top;
};

// A search with its stack of far children, and one whose stack is somewhere else.
struct NnWalk : NnCursor {
    std::uint32_t far_node[kKdStack];
    float far_bound[kKdStack];
};
struct NnWalkOutside : NnCursor {
    std::uint32_t* far_node;
    float* far_bound;
};

TW_FN void nn_begin(NnCursor& w) {
    w.cur = 0;
    w.bound = 0.0f;
    w.best = INFINITY;
    w.best_id = 0xffffffffu;
    w.visits = 0;
    w.top = 0;
}

// One node visit. At an inner node: stack the far child if it can still hold the answer and
// go to the near child. At a leaf: compare its points, then take the next stacked child
// whose bound has not been overtaken by the best distance.
template<class Walk>
TW_FN void nn_step(const KdTree& t, const float* q, std::uint32_t self, Walk& w) {
    const KdNode node = t.nodes[w.cur];
    ++w.visits;
    if (!(node.info & kKdLeaf)) {
        const float diff = q[node.info] - node.split;
        const float plane = diff * diff;
        const float bound = plane > w.bound ? plane : w.bound;
        const bool left = diff < 0.0f;
        if (bound <= w.best) {
            w.far_node[w.top] = left ? node.link : w.cur + 1;
            w.far_bound[w.top] = bound;
            ++w.top;
        }
        w.cur = left ? w.cur + 1 : node.link;
        return;
    }
    const std::uint32_t end = node.link + (node.info & ~kKdLeaf);
    for (std::uint32_t j = node.link; j < end; ++j) {
        const std::uint32_t id = t.ids[j];
        if (id == self) continue;
        const float* p = t.points + static_cast<std::uint64_t>(j) * t.dim;
        float d2 = 0.0f;
        for (std::uint32_t d = 0; d < t.dim; ++d) {
            const float e = q[d] - p[d];
            d2 += e * e;
        }
        if (d2 < w.best || (d2 == w.best && id < w.best_id)) {
            w.best = d2;
            w.best_id = id;
        }
    }
    w.cur = kKdDone;
    while (w.top != 0) {
        --w.top;
        if (w.far_bound[w.top] <= w.best) {
            w.cur = w.far_node[w.top];
            w.bound = w.far_bound[w.top];
            break;
        }
    }
}

TW_FN Neighbour nn_result(const NnCursor& w) { return Neighbour{w.best_id, w.best, w.visits}; }

// The leaf whose region holds the query. Leaves are numbered along the tree order.
TW_FN std::uint32_t kd_leaf_of(const KdTree& t, const float* q) {
    std::uint32_t n = 0;
    for (;;) {
        const KdNode node = t.nodes[n];
        if (node.info & kKdLeaf) return n;
        n = q[node.info] < node.split ? n + 1 : node.link;
    }
}
