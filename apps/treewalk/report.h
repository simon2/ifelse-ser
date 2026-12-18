// Host helpers of the tree-walk program: the pipeline of the path that turns the loop test into
// a ray, and the statistics of the node visits. Include after harness.h and strips.h.
#pragma once
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace tw {

// Takes the module with the ray path off the end of the command line, if there is one.
inline std::string take_hitmiss_module(int& argc, char** argv) {
    const std::string last = argv[argc - 1];
    if (argc < 3 || last.size() < 4 || last.compare(last.size() - 4, 4, ".ptx") != 0) return {};
    --argc;
    return last;
}

// One strip, one miss program, `payload` words.
inline std::unique_ptr<bench::StripPipeline> ray_pipeline(const std::string& module, unsigned payload, size_t params_bytes,
                                                          OptixDeviceContext context) {
    return std::make_unique<bench::StripPipeline>(module, std::vector<std::string>{"__raygen__hm_ser"},
                                                  std::vector<std::string>{"__miss__finish"},
                                                  std::vector<std::string>{"__closesthit__visits"}, payload, params_bytes, context);
}

struct Visits {
    double mean;
    unsigned median, max;
};

inline Visits visit_stats(std::vector<unsigned> counts) {
    std::sort(counts.begin(), counts.end());
    double sum = 0.0;
    for (unsigned c : counts) sum += c;
    return Visits{sum / counts.size(), counts[counts.size() / 2], counts.back()};
}

}  // namespace tw
