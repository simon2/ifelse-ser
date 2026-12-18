// The Delaunay mesh of cells of a CT image; the pairs come in the order of the tetrahedra. The
// coordinates of the cells are whole numbers, so that many points lie exactly on a common sphere.
#pragma once
struct AppData {
    unsigned n = 0, exact = 0;
    std::vector<double> points;
    std::vector<Corners> pairs;
    std::vector<unsigned> order_of, sample;
    std::vector<int> side, slot;
    std::vector<RealType> constants = std::vector<RealType>(DPredicateBoundNum);

    template<class T> static void read(std::ifstream& f, std::vector<T>& v, size_t count) {
        v.resize(count);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
        if (!f) throw std::runtime_error("the file with the mesh is missing or incomplete, run fetch.sh");
    }
    struct TooSmall {};
    struct Stop { void operator()(unsigned) const { throw TooSmall{}; } };

    AppData(unsigned size, const std::string& order) {
        std::ifstream f("delaunay/data/rock.bin", std::ios::binary);
        std::vector<unsigned> head;
        std::vector<Corners> all;
        read(f, head, 3);
        read(f, points, 3 * size_t(head[0]));
        read(f, all, head[1]);
        read(f, sample, head[2]);
        read(f, side, head[2]);
        n = size == 0 ? head[1] : std::min(size, head[1]);
        order_of = task_order(n, order);
        for (unsigned k : order_of) pairs.push_back(all[k]);
        initPredicate(constants.data());
        // The tasks whose plain evaluation is too inexact get a place in the storage.
        slot.assign(n, -1);
        const Inputs in{pairs.data(), reinterpret_cast<const RealType(*)[3]>(points.data()), constants.data(), nullptr, nullptr};
        host_parallel(n, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) try { determinant(in, static_cast<unsigned>(i), Stop{}); } catch (const TooSmall&) { slot[i] = 0; }
        });
        for (int& s : slot) if (s == 0) s = static_cast<int>(exact++);
        std::cerr << head[0] << " points, " << n << " pairs, exact arithmetic for " << exact << " (" << 100.0 * exact / n << " %)\n";
    }
    Inputs host_inputs() const { return {pairs.data(), reinterpret_cast<const RealType(*)[3]>(points.data()), constants.data(), nullptr, slot.data()}; }
    Inputs device_inputs() const {
        RealType* storage = nullptr;
        BENCH_CHECK(cudaMalloc(&storage, (size_t(exact) + 1) * PredicateTotalSize * sizeof(RealType)));
        return {to_device(pairs), reinterpret_cast<const RealType(*)[3]>(to_device(points)), to_device(constants), storage, to_device(slot)};
    }

    // Reference: the answers prepare.py computed with fractions, for a sample that holds the
    // pairs closest to a common sphere.
    void verify(const std::vector<Result>& r) const {
        std::vector<unsigned> where(*std::max_element(sample.begin(), sample.end()) + 1, ~0u);
        for (unsigned i = 0; i < n; ++i) if (order_of[i] < where.size()) where[order_of[i]] = i;
        size_t checked = 0, hard = 0, wrong = 0, inside = 0, on = 0;
        for (size_t k = 0; k < sample.size(); ++k) {
            const unsigned i = where[sample[k]];
            if (i == ~0u) continue;
            ++checked;
            hard += slot[i] >= 0;
            wrong += r[i].side != side[k];
        }
        for (const Result& x : r) { inside += x.side > 0; on += x.side == 0; }
        std::cerr << checked << " pairs, " << hard << " of them with exact arithmetic, against fractions: different " << wrong
                  << "; of all pairs " << inside << " inside, " << on << " on the sphere\n";
        if (wrong != 0) throw std::runtime_error("the test gives wrong answers");
    }
};
