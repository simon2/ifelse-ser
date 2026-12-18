// Host side of the nearest-neighbour experiment: reading a point set, building the k-d tree,
// and the exhaustive search used as the reference. Nothing here is timed.
#pragma once
#include "nn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct PointSet {
    std::vector<float> values;   // n x dim, point after point
    size_t n = 0;
    unsigned dim = 0;
    std::uint64_t file_points = 0;
};

// Reads the first `take` points (0: all) of a file made of a 16-byte header (uint64 number of
// points, uint64 dimension) followed by the float32 coordinates, point after point.
inline PointSet load_points(const std::string& path, size_t take) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::uint64_t header[2];
    file.read(reinterpret_cast<char*>(header), sizeof header);
    if (!file || header[1] == 0 || header[1] > 4096) throw std::runtime_error("bad header in " + path);
    if (take == 0) take = header[0];
    if (take > header[0]) throw std::runtime_error(path + " holds only " + std::to_string(header[0]) + " points");
    PointSet set;
    set.n = take;
    set.dim = static_cast<unsigned>(header[1]);
    set.file_points = header[0];
    set.values.resize(set.n * set.dim);
    file.read(reinterpret_cast<char*>(set.values.data()), static_cast<std::streamsize>(set.values.size() * sizeof(float)));
    if (!file) throw std::runtime_error("short read from " + path);
    for (float v : set.values)
        if (!std::isfinite(v)) throw std::runtime_error(path + " holds a value that is not finite");
    return set;
}

struct HostKdTree {
    std::vector<KdNode> nodes;
    std::vector<float> points;        // tree order
    std::vector<std::uint32_t> ids;   // tree order -> input number
    KdTree view{};                    // pointers refer to the vectors above
    unsigned depth = 0;               // inner nodes above the deepest leaf
    size_t leaves = 0;
};

// Nodes of the subtree over m points: a range is halved until it fits a leaf.
inline size_t kd_subtree_nodes(size_t m, unsigned leaf_capacity) {
    if (m <= leaf_capacity) return 1;
    return 1 + kd_subtree_nodes(m / 2, leaf_capacity) + kd_subtree_nodes(m - m / 2, leaf_capacity);
}

// Bucket k-d tree: a range of more than `leaf_capacity` points is split at its median along
// the coordinate with the largest spread (largest minus smallest value). The top levels are
// built by separate threads; the node numbers are fixed beforehand, so the tree does not
// depend on the number of threads.
inline HostKdTree build_kd_tree(const PointSet& set, unsigned leaf_capacity) {
    HostKdTree tree;
    const size_t n = set.n;
    const unsigned dim = set.dim;
    const float* v = set.values.data();
    tree.ids.resize(n);
    std::iota(tree.ids.begin(), tree.ids.end(), 0u);
    tree.nodes.resize(kd_subtree_nodes(n, leaf_capacity));
    std::uint32_t* ids = tree.ids.data();
    KdNode* nodes = tree.nodes.data();

    struct Builder {
        const float* v; unsigned dim; unsigned leaf_capacity; std::uint32_t* ids; KdNode* nodes;
        void build(size_t node, size_t begin, size_t end, unsigned level) const {
            const size_t count = end - begin;
            if (count <= leaf_capacity) {
                nodes[node] = KdNode{0.0f, static_cast<std::uint32_t>(begin), kKdLeaf | static_cast<std::uint32_t>(count)};
                return;
            }
            unsigned axis = 0;
            float widest = -1.0f;
            for (unsigned d = 0; d < dim; ++d) {
                float lo = v[size_t(ids[begin]) * dim + d], hi = lo;
                for (size_t j = begin + 1; j < end; ++j) {
                    const float x = v[size_t(ids[j]) * dim + d];
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
                if (hi - lo > widest) { widest = hi - lo; axis = d; }
            }
            const size_t mid = begin + count / 2;
            const float* column = v + axis;
            const unsigned stride = dim;
            std::nth_element(ids + begin, ids + mid, ids + end, [column, stride](std::uint32_t a, std::uint32_t b) {
                const float xa = column[size_t(a) * stride], xb = column[size_t(b) * stride];
                return xa < xb || (xa == xb && a < b);
            });
            const size_t left = node + 1, right = left + kd_subtree_nodes(mid - begin, leaf_capacity);
            nodes[node] = KdNode{column[size_t(ids[mid]) * stride], static_cast<std::uint32_t>(right), axis};
            if (level < 4) {
                std::thread other([&] { build(left, begin, mid, level + 1); });
                build(right, mid, end, level + 1);
                other.join();
            } else {
                build(left, begin, mid, level + 1);
                build(right, mid, end, level + 1);
            }
        }
    };
    Builder{v, dim, leaf_capacity, ids, nodes}.build(0, 0, n, 0);

    // depth and leaf count from the finished tree; a node's level is one more than its parent's
    std::vector<unsigned> level(tree.nodes.size(), 0);
    for (size_t k = 0; k < tree.nodes.size(); ++k) {
        const KdNode& node = tree.nodes[k];
        if (node.info & kKdLeaf) {
            ++tree.leaves;
            tree.depth = std::max(tree.depth, level[k]);
        } else {
            level[k + 1] = level[node.link] = level[k] + 1;
        }
    }
    if (tree.depth > kKdStack) throw std::runtime_error("k-d tree deeper than the search stack");

    tree.points.resize(n * dim);
    for (size_t j = 0; j < n; ++j)
        std::copy_n(v + size_t(tree.ids[j]) * dim, dim, tree.points.data() + j * dim);
    tree.view = KdTree{tree.nodes.data(), tree.points.data(), tree.ids.data(), dim};
    return tree;
}

// The search of one query on the host, the same code as on the device.
inline Neighbour host_search(const KdTree& tree, const float* q, std::uint32_t self) {
    NnWalk w;
    nn_begin(w);
    while (w.cur != kKdDone) nn_step(tree, q, self, w);
    return nn_result(w);
}

// Nearest other point of every sampled point by comparing it with all points, with the same
// distance arithmetic and the same tie rule as the tree search. `visits` is left 0.
inline std::vector<Neighbour> exhaustive_search(const PointSet& set, const std::vector<std::uint32_t>& sample) {
    std::vector<Neighbour> result(sample.size());
    const unsigned workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < workers; ++t)
        pool.emplace_back([&, t] {
            const unsigned dim = set.dim;
            for (size_t s = t; s < sample.size(); s += workers) {
                const float* q = set.values.data() + size_t(sample[s]) * dim;
                float best = INFINITY;
                std::uint32_t best_id = 0xffffffffu;
                for (size_t j = 0; j < set.n; ++j) {
                    if (j == sample[s]) continue;
                    const float* p = set.values.data() + j * dim;
                    float d2 = 0.0f;
                    for (unsigned d = 0; d < dim; ++d) {
                        const float e = q[d] - p[d];
                        d2 += e * e;
                    }
                    if (d2 < best || (d2 == best && j < best_id)) {
                        best = d2;
                        best_id = static_cast<std::uint32_t>(j);
                    }
                }
                result[s] = Neighbour{best_id, best, 0};
            }
        });
    for (auto& t : pool) t.join();
    return result;
}
