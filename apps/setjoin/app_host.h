// The publications of DBLP as sets of three-character tokens. The candidates of a set are the smaller
// sets that the filters of the AllPairs algorithm leave: the sizes are close enough, and the
// rarest tokens of both have one in common.
#pragma once
struct AppData {
    static constexpr unsigned tenths = 9;              // the example of gpussjoin: similarity 0.9
    static constexpr double threshold = tenths / 10.0;
    unsigned n = 0, sets = 0;
    std::vector<unsigned> tokens, starts, sizes;
    std::vector<unsigned> candidates, probes, candidate_starts, candidate_sizes;

    // Length of the prefix that two similar sets of this size cannot have disjoint.
    static unsigned prefix(unsigned size) { return size - static_cast<unsigned>(std::ceil(threshold * size - 1e-9)) + 1; }

    AppData(unsigned limit, const std::string& order) {
        std::ifstream f("setjoin/data/sets.bin", std::ios::binary);
        unsigned head[3] = {};
        f.read(reinterpret_cast<char*>(head), sizeof head);
        if (f) { sizes.resize(head[0]); tokens.resize(head[1]); }
        f.read(reinterpret_cast<char*>(sizes.data()), static_cast<std::streamsize>(4 * sizes.size()));
        f.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(4 * tokens.size()));
        if (!f) throw std::runtime_error("setjoin/data/sets.bin is missing or incomplete, run fetch.sh");
        sets = head[0];
        starts.resize(sets);
        std::exclusive_scan(sizes.begin(), sizes.end(), starts.begin(), 0u);

        std::vector<std::vector<unsigned>> holders(head[2]), found(sets);
        for (unsigned s = 0; s < sets; ++s)
            for (unsigned k = 0; k < prefix(sizes[s]); ++k) holders[tokens[starts[s] + k]].push_back(s);
        std::vector<std::thread> workers;
        const unsigned count = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned w = 0; w < count; ++w) workers.emplace_back([&, w] {
            std::vector<unsigned> last(sets, ~0u);
            for (unsigned s = w; s < sets; s += count) {
                for (unsigned k = 0; k < prefix(sizes[s]); ++k) {
                    const auto& list = holders[tokens[starts[s] + k]];
                    // The sets are sorted by size.
                    const unsigned smallest = static_cast<unsigned>(std::ceil(threshold * sizes[s] - 1e-9));
                    for (auto it = std::partition_point(list.begin(), list.end(), [&](unsigned o) { return sizes[o] < smallest; }); it != list.end() && *it < s; ++it)
                        if (last[*it] != s) { last[*it] = s; found[s].push_back(*it); }
                }
            }
        });
        for (auto& t : workers) t.join();

        n = limit == 0 ? sets : std::min(limit, sets);
        probes = task_order(sets, order);
        probes.resize(n);
        size_t total = 0, work = 0;
        for (unsigned s : probes) {
            if (total + found[s].size() > 0xffffffffu) throw std::runtime_error("too many candidates for 32-bit positions");
            candidate_starts.push_back(static_cast<unsigned>(total));
            candidate_sizes.push_back(static_cast<unsigned>(found[s].size()));
            candidates.insert(candidates.end(), found[s].begin(), found[s].end());
            total += found[s].size();
            for (unsigned o : found[s]) work += sizes[s] + sizes[o];
        }
        std::cerr << sets << " sets, mean size " << double(tokens.size()) / sets << ", " << total << " candidate pairs, at most "
                  << *std::max_element(candidate_sizes.begin(), candidate_sizes.end()) << " per set, " << double(work) / n << " tokens per task\n";
    }
    template<class Place> Inputs inputs(Place at) const {
        return {{at(tokens), at(starts), at(sizes)}, {at(candidates), at(probes), at(candidate_starts), at(candidate_sizes)}, threshold};
    }
    Inputs host_inputs() const { return inputs([](const auto& v) { return v.data(); }); }
    Inputs device_inputs() const { return inputs([](const auto& v) { return to_device(v); }); }

    // Reference: a sample of the sets against all smaller sets, without any filter but the size.
    void verify(const std::vector<Result>& r) const {
        const unsigned every = n / 4000 + 1;
        std::vector<size_t> wrong(n), pairs(n);
        host_parallel(n, [&](size_t a, size_t b) {
            std::vector<unsigned char> in_set;
            for (size_t i = a; i < b; ++i) {
                if (i % every) continue;
                const unsigned s = probes[i];
                in_set.assign(*std::max_element(tokens.begin() + starts[s], tokens.begin() + starts[s] + sizes[s]) + 1, 0);
                for (unsigned k = 0; k < sizes[s]; ++k) in_set[tokens[starts[s] + k]] = 1;
                for (unsigned o = s; o-- > 0 && sizes[o] * 10ull >= sizes[s] * 1ull * tenths;) {
                    unsigned common = 0;
                    for (unsigned k = 0; k < sizes[o]; ++k) { const unsigned t = tokens[starts[o] + k]; common += t < in_set.size() && in_set[t]; }
                    pairs[i] += common * 10ull >= (sizes[s] + sizes[o] - common) * 1ull * tenths;
                }
                wrong[i] = pairs[i] != r[i].pairs;
            }
        });
        size_t all = 0;
        for (const Result& x : r) all += x.pairs;
        std::cerr << (n + every - 1) / every << " sets against all others: pairs " << std::accumulate(pairs.begin(), pairs.end(), size_t{0})
                  << ", sets with a different count " << std::accumulate(wrong.begin(), wrong.end(), size_t{0}) << "; similar pairs in total " << all << '\n';
        if (std::accumulate(wrong.begin(), wrong.end(), size_t{0}) != 0) throw std::runtime_error("the counts differ from the reference");
    }
};
