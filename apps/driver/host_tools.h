// Host helpers of the applications: copies of input arrays on the device, and the order in
// which the tasks are handed to the threads.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// A device copy that lives until the program ends.
template<class T> const T* to_device(const std::vector<T>& host) {
    void* p = nullptr;
    const size_t bytes = std::max<size_t>(host.size(), 1) * sizeof(T);
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("copying an input array to the device failed");
    return static_cast<const T*>(p);
}

// The numbers 0 .. n-1 in the order of the input ("file") or shuffled with a fixed seed.
inline std::vector<unsigned> task_order(unsigned n, const std::string& order) {
    std::vector<unsigned> v(n);
    std::iota(v.begin(), v.end(), 0u);
    if (order == "shuffled") {
        std::mt19937 rng(12345);
        std::shuffle(v.begin(), v.end(), rng);
    } else if (order != "file") {
        throw std::invalid_argument("order must be file or shuffled");
    }
    return v;
}

// f(begin, end) on all host cores.
template<class F> void host_parallel(size_t n, F f) {
    const size_t workers = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    for (size_t w = 0; w < workers; ++w)
        threads.emplace_back([=] { f(n * w / workers, n * (w + 1) / workers); });
    for (auto& t : threads) t.join();
}
