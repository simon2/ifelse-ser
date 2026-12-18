// Alignment scores of the first N sequences of a protein database (optionally only those up to
// a length limit) against one query, through CUDA kernels and OptiX ray generation programs;
// checks that all paths agree with each other and with a CPU reference, then times them.
#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "database.h"
#include "reference.h"

#include <atomic>
#include <chrono>
#include <iomanip>
#include <memory>
#include <numeric>
#include <thread>

#include <sched.h>

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Number of CPUs this process may run on.
unsigned usable_cpus() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0) return static_cast<unsigned>(CPU_COUNT(&set));
    return std::max(1u, std::thread::hardware_concurrency());
}

// Checks reference_score against definition_score on a fragment of the query: against short
// database sequences, and against copies of the fragment with a block removed or a block of
// another sequence inserted, which forces alignments with gaps of known length.
void check_reference(const Database& db, const unsigned char* query, std::size_t qlen) {
    const std::size_t m = std::min<std::size_t>(qlen, 120);
    const std::vector<unsigned char> fragment(query, query + m);
    std::vector<std::vector<unsigned char>> targets;
    std::size_t position = 0;
    for (std::size_t i = 0; i < db.lengths.size() && targets.size() < 24; position += db.lengths[i++])
        if (db.lengths[i] >= 8 && db.lengths[i] <= 250)
            targets.emplace_back(db.residues.begin() + position, db.residues.begin() + position + db.lengths[i]);
    const std::size_t plain_targets = targets.size();
    const std::size_t cut = m / 3;
    std::vector<int> floor_score(plain_targets, 0);
    for (const std::size_t k : {1, 2, 5, 9}) {
        if (cut + k + 8 > m) continue;
        std::vector<unsigned char> shorter(fragment.begin(), fragment.begin() + cut);
        shorter.insert(shorter.end(), fragment.begin() + cut + k, fragment.end());
        // Aligning both flanks across the removed block is one of the possible alignments.
        int flanks = -(kGapOpen + static_cast<int>(k) * kGapExtend);
        for (const unsigned char c : shorter) flanks += kBlosum62[c][c];
        floor_score.push_back(flanks);
        targets.push_back(shorter);
        std::vector<unsigned char> longer(fragment.begin(), fragment.begin() + cut);
        longer.insert(longer.end(), db.residues.begin(), db.residues.begin() + k);
        longer.insert(longer.end(), fragment.begin() + cut, fragment.end());
        int around = -(kGapOpen + static_cast<int>(k) * kGapExtend);
        for (const unsigned char c : fragment) around += kBlosum62[c][c];
        floor_score.push_back(around);
        targets.push_back(longer);
    }
    std::size_t at_floor = 0;
    for (std::size_t k = 0; k < targets.size(); ++k) {
        const int a = reference_score(fragment.data(), m, targets[k].data(), targets[k].size());
        const int b = definition_score(fragment.data(), m, targets[k].data(), targets[k].size());
        if (a != b)
            throw std::runtime_error("reference_score " + std::to_string(a) + " differs from definition_score "
                                     + std::to_string(b) + " on check pair " + std::to_string(k));
        if (k >= plain_targets) {
            if (a < floor_score[k]) throw std::runtime_error("score below a known alignment on check pair " + std::to_string(k));
            at_floor += a == floor_score[k];
        }
    }
    std::cerr << "reference check: " << targets.size() << " pairs agree with the score by definition ("
              << plain_targets << " database sequences, " << targets.size() - plain_targets
              << " with a gap of known length, " << at_floor << " of those score exactly flanks minus gap)\n";
}

}  // namespace

int main(int argc, char** argv) try {
    // The module with the branch-as-a-ray path may follow the other arguments.
    std::string hitmiss = argv[argc - 1];
    if (argc > 9 && hitmiss.size() > 4 && hitmiss.compare(hitmiss.size() - 4, 4, ".ptx") == 0) --argc;
    else hitmiss.clear();
    if (argc != 9 && argc != 10) {
        std::cerr << "Usage: ./sw_bench raygen.ptx DATABASE N LIMIT QUERY LAYOUT FRACTION_BITS TRIALS [CHECK] [hitmiss.ptx]\n"
                     "  DATABASE       file written by fasta2bin\n"
                     "  N              number of sequences to align, taken from the start of the database; 0 for all\n"
                     "  LIMIT          sequences longer than LIMIT residues are left out; 0 for no limit\n"
                     "  QUERY          accession of the query, looked up in the whole database\n"
                     "  LAYOUT         interleaved: cell q of row slot s is rows[q * N + s]\n"
                     "                 contiguous:  cell q of row slot s is rows[s * qlen + q]\n"
                     "  FRACTION_BITS  the reorder hint is a length class with 2^FRACTION_BITS classes per octave (0..4)\n"
                     "  TRIALS         odd number of timing trials; 0 stops after the verification\n"
                     "  CHECK          number of sequences compared with the CPU reference (default: all)\n"
                     "  hitmiss.ptx    adds the path that turns the length class into a ray\n";
        return 2;
    }
    const auto t_load = std::chrono::steady_clock::now();
    const Database db = read_database(argv[2]);
    const unsigned wanted = bench::parse_unsigned(argv[3], 0, db.lengths.size());
    const unsigned limit = bench::parse_unsigned(argv[4], 0, kMaxLength);
    const std::string query_name = argv[5];
    const std::string layout = argv[6];
    if (layout != "interleaved" && layout != "contiguous") throw std::invalid_argument("LAYOUT must be interleaved or contiguous");
    const unsigned fraction_bits = bench::parse_unsigned(argv[7], 0, 4);
    const unsigned trials = bench::parse_unsigned(argv[8], 0, 999);
    if (trials != 0 && (trials < 3 || trials % 2 == 0)) throw std::invalid_argument("TRIALS must be 0 or an odd number from 3");

    // The query, and the positions and length statistics of the sequences that are aligned.
    std::size_t query_index = db.lengths.size(), query_first = 0;
    for (std::size_t i = 0, position = 0; i < db.lengths.size(); position += db.lengths[i++])
        if (db.accession(i) == query_name) { query_index = i; query_first = position; break; }
    if (query_index == db.lengths.size()) throw std::invalid_argument("no sequence with accession " + query_name);
    const unsigned qlen = db.lengths[query_index];
    const unsigned char* const query = db.residues.data() + query_first;
    if (qlen > kMaxQueryLength) throw std::invalid_argument("the query is longer than " + std::to_string(kMaxQueryLength));

    // Task i is database sequence source[i]: the sequences within the limit, in database order.
    if (db.residues.size() > 0xffffffffull) throw std::invalid_argument("too many residues for 32-bit positions");
    std::vector<unsigned> source, first, lengths;
    std::size_t residues = 0, uploaded_residues = 0, skipped = 0;
    for (std::size_t i = 0, position = 0; i < db.lengths.size(); position += db.lengths[i++]) {
        if (wanted != 0 && source.size() == wanted) break;
        if (limit != 0 && db.lengths[i] > limit) { ++skipped; continue; }
        source.push_back(static_cast<unsigned>(i));
        first.push_back(static_cast<unsigned>(position));
        lengths.push_back(db.lengths[i]);
        residues += db.lengths[i];
        uploaded_residues = position + db.lengths[i];
    }
    const unsigned n = static_cast<unsigned>(source.size());
    if (n == 0 || (wanted != 0 && n != wanted)) throw std::invalid_argument("the database has fewer sequences within the limit");
    const unsigned check_count = argc == 10 ? bench::parse_unsigned(argv[9], 1, n) : n;
    std::vector<unsigned> offline_order(n);
    std::iota(offline_order.begin(), offline_order.end(), 0u);
    std::stable_sort(offline_order.begin(), offline_order.end(), [&](unsigned a, unsigned b) { return lengths[a] < lengths[b]; });
    const unsigned longest = offline_order[n - 1];
    const unsigned max_length = lengths[longest];
    const double median_length = (lengths[offline_order[(n - 1) / 2]] + lengths[offline_order[n / 2]]) / 2.0;
    const double mean_length = static_cast<double>(residues) / n;
    if (max_length > kMaxLength) throw std::invalid_argument("a sequence is longer than " + std::to_string(kMaxLength));
    if (static_cast<std::size_t>(n) * qlen > 0xffffffffull) throw std::invalid_argument("too many cells for 32-bit positions");
    int key_bits = 0;
    while ((max_length >> key_bits) != 0) ++key_bits;
    const double cells = static_cast<double>(residues) * qlen;
    std::cerr << "database " << argv[2] << ": " << db.lengths.size() << " sequences, " << db.residues.size()
              << " residues, read in " << seconds_since(t_load) << " s\n"
              << "aligned: the first " << n << " sequences" << (limit ? " of at most " + std::to_string(limit) + " residues" : "")
              << " (" << skipped << " longer ones left out), " << residues << " residues, length min "
              << lengths[offline_order[0]] << " mean " << mean_length << " median " << median_length << " max "
              << max_length << " (" << db.accession(source[longest]) << ")\n"
              << "query " << query_name << ": " << qlen << " residues, database position " << query_index
              << "; " << cells << " cell updates per launch\n";

    std::vector<signed char> profile(static_cast<std::size_t>(kAlphabet) * qlen);
    for (int c = 0; c < kAlphabet; ++c)
        for (unsigned q = 0; q < qlen; ++q) profile[static_cast<std::size_t>(c) * qlen + q] = kBlosum62[c][query[q]];

    // CPU reference scores of an evenly spaced sample that always contains the longest sequence.
    check_reference(db, query, qlen);
    std::vector<unsigned> sample(check_count);
    for (unsigned k = 0; k < check_count; ++k) sample[k] = static_cast<unsigned>(static_cast<std::uint64_t>(k) * n / check_count);
    if (std::find(sample.begin(), sample.end(), longest) == sample.end()) sample.push_back(longest);
    std::vector<int> expected(n, -1);
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        std::atomic<std::uint64_t> checked_residues{0};
        const auto worker = [&] {
            for (std::size_t k; (k = next.fetch_add(1)) < sample.size();) {
                const unsigned i = sample[k];
                expected[i] = reference_score(query, qlen, db.residues.data() + first[i], lengths[i]);
                checked_residues += lengths[i];
            }
        };
        std::vector<std::thread> pool(usable_cpus());
        for (auto& t : pool) t = std::thread(worker);
        for (auto& t : pool) t.join();
        const double s = seconds_since(t0);
        std::cerr << "CPU reference: " << sample.size() << " sequences on " << pool.size() << " threads in " << s
                  << " s (" << static_cast<double>(checked_residues) * qlen / s * 1e-9 << " GCUPS)\n";
    }

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));
    // A second pipeline with one strip per length class.
    std::unique_ptr<bench::StripPipeline> strips;
    if (!hitmiss.empty()) {
        std::vector<std::string> hits;
        for (unsigned k = 0; k < kLengthStrips; ++k) hits.push_back("__closesthit__class" + std::to_string(k));
        strips = std::make_unique<bench::StripPipeline>(hitmiss, std::vector<std::string>{"__raygen__hm_ser"},
                                                        std::vector<std::string>{"__miss__none"}, hits, 1, sizeof(Params), optix.context());
    }

    bench::DeviceBuffer<unsigned char> d_residues(uploaded_residues);
    bench::DeviceBuffer<unsigned> d_first(n), d_lengths(n);
    bench::DeviceBuffer<signed char> d_profile(profile.size());
    bench::DeviceBuffer<Cell> d_rows(static_cast<std::size_t>(n) * qlen);
    bench::DeviceBuffer<int> d_scores(n);
    d_residues.upload(db.residues.data());
    d_first.upload(first.data());
    d_lengths.upload(lengths.data());
    d_profile.upload(profile.data());

    Params p{};
    p.residues = d_residues.data;
    p.first = d_first.data;
    p.lengths = d_lengths.data;
    p.profile = d_profile.data;
    p.rows = d_rows.data;
    p.scores = d_scores.data;
    p.qlen = qlen;
    p.slot_stride = layout == "interleaved" ? 1u : qlen;
    p.q_stride = layout == "interleaved" ? n : 1u;
    p.fraction_bits = fraction_bits;
    p.handle = strips ? strips->handle() : 0ull;
    bench::DeviceBuffer<Params> parameters(1);
    parameters.upload(&p);
    SortScratch* scratch = sort_scratch_create(n, key_bits);

    std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_database_order(p, n, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { launch_sorted(p, n, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), n, stream); }},
    };
    if (strips) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), n, stream); }});

    // Every path once, on a score buffer of -1 and rows of arbitrary content.
    std::vector<int> reference(n), actual(n);
    for (std::size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemsetAsync(d_scores.data, 0xff, d_scores.bytes(), stream));
        BENCH_CHECK(cudaMemsetAsync(d_rows.data, 0x5a, d_rows.bytes(), stream));
        BENCH_CHECK(cudaStreamSynchronize(stream));
        const auto t0 = std::chrono::steady_clock::now();
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        const double first_launch_ms = seconds_since(t0) * 1e3;
        auto& values = k == 0 ? reference : actual;
        d_scores.download(values.data());
        std::size_t differing = 0;
        for (unsigned i = 0; i < n; ++i) differing += values[i] != reference[i];
        std::cerr << paths[k].name << ": first launch " << first_launch_ms << " ms, scores differing from cuda " << differing;
        if (k == 0) {
            std::size_t wrong = 0;
            for (const unsigned i : sample) wrong += values[i] != expected[i];
            const auto top = std::max_element(values.begin(), values.end());
            std::cerr << ", differing from the CPU reference " << wrong << " of " << sample.size()
                      << "; score sum " << std::accumulate(values.begin(), values.end(), 0ll) << ", largest " << *top
                      << " (" << db.accession(source[top - values.begin()]) << ")";
            if (wrong != 0) { std::cerr << '\n'; throw std::runtime_error("cuda disagrees with the CPU reference"); }
        }
        if (paths[k].name == "cuda_sort") {
            std::vector<unsigned> device_order(n);
            BENCH_CHECK(cudaMemcpy(device_order.data(), sorted_order(scratch), n * sizeof(unsigned), cudaMemcpyDeviceToHost));
            const bool same = device_order == offline_order;
            std::cerr << ", device order " << (same ? "equals" : "DIFFERS FROM") << " the stable host sort by length";
            if (!same) { std::cerr << '\n'; throw std::runtime_error("the device sort is wrong"); }
        }
        std::cerr << '\n';
        if (differing != 0) throw std::runtime_error(paths[k].name + " disagrees with the cuda path");
    }
    if (trials == 0) {
        std::cerr << "verification only, no timing\n";
        sort_scratch_destroy(scratch);
        BENCH_CHECK(cudaStreamDestroy(stream));
        return 0;
    }

    // A launch takes tens of milliseconds or more, so a timing sample brackets one launch.
    const auto ms = bench::time_paths(paths, stream, trials, 1, 1);
    std::cout << std::setprecision(8)
              << "query,query_len,sequences,length_limit,left_out,residues,mean_len,median_len,max_len,layout,hint_bits,trials";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",plain_over_ser,cuda_over_ser,sort_over_ser\n"
              << query_name << ',' << qlen << ',' << n << ',' << limit << ',' << skipped << ',' << residues << ','
              << mean_length << ',' << median_length << ',' << max_length << ',' << layout << ','
              << kExponentBits + fraction_bits << ',' << trials;
    for (double v : ms) std::cout << ',' << v;
    std::cout << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3] << '\n';
    sort_scratch_destroy(scratch);
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
