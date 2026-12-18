// A grey image in the binary PGM format.
#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Photo {
    unsigned width = 0, height = 0;
    std::vector<unsigned char> pixels;

    explicit Photo(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        std::string magic;
        unsigned top = 0;
        f >> magic >> width >> height >> top;
        f.get();
        if (!f || magic != "P5" || top != 255) throw std::runtime_error(path + " is missing or not a PGM image, run fetch.sh");
        pixels.resize(size_t(width) * height);
        f.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
        if (!f) throw std::runtime_error(path + " is incomplete");
    }
};
