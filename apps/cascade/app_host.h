// The windows of a detection on one photo: the photo is reduced by 1.2 again and again, and a
// 24 x 24 window moves over every reduced image, by 2 pixels up to scale 2 and by 1 above, as
// in OpenCV's detector. The reduced images and their integral images are made on the host.
#pragma once
#include "photo.h"

struct AppData {
    struct Level { unsigned width, height, row; double scale; std::vector<unsigned char> pixels; };
    unsigned n = 0, pitch = 0;
    int size_x = 0, size_y = 0;
    std::vector<Stage> stages;
    std::vector<ClNode> nodes;
    std::vector<float> leaves;
    std::vector<int> subsets, integral;
    std::vector<Feature> features;
    std::vector<unsigned> windows;
    std::vector<Level> levels;
    int subset = 0;

    template<class T> static std::vector<T> read(std::ifstream& f, size_t count) {
        std::vector<T> v(count);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
        if (!f) throw std::runtime_error("cascade/data/cascade.bin is incomplete, run fetch.sh");
        return v;
    }

    AppData(unsigned size, const std::string& order) {
        std::ifstream f("cascade/data/cascade.bin", std::ios::binary);
        if (!f) throw std::runtime_error("cascade/data/cascade.bin is missing, run fetch.sh");
        const auto head = read<int>(f, 6);
        size_x = head[0]; size_y = head[1]; subset = head[4];
        const auto stage = read<int>(f, 2 * size_t(head[2]));
        const auto threshold = read<float>(f, head[2]);
        for (int s = 0; s < head[2]; ++s) stages.push_back({stage[2 * s], stage[2 * s + 1], threshold[s]});
        nodes = read<ClNode>(f, head[3]);
        subsets = read<int>(f, size_t(head[3]) * subset);
        leaves = read<float>(f, 2 * size_t(head[3]));
        for (const auto& r = read<int>(f, 4 * size_t(head[5])); features.size() < size_t(head[5]);) {
            const size_t k = 4 * features.size();
            features.push_back({static_cast<unsigned char>(r[k]), static_cast<unsigned char>(r[k + 1]),
                                static_cast<unsigned char>(r[k + 2]), static_cast<unsigned char>(r[k + 3])});
        }

        const Photo photo("cascade/data/photo.pgm");
        unsigned rows = 0;
        for (double scale = 1.0;; scale *= 1.2) {
            const unsigned w = static_cast<unsigned>(std::lround(photo.width / scale)), h = static_cast<unsigned>(std::lround(photo.height / scale));
            if (w <= unsigned(size_x) || h <= unsigned(size_y)) break;
            levels.push_back({w, h, rows, scale, std::vector<unsigned char>(size_t(w) * h)});
            Level& l = levels.back();
            host_parallel(h, [&](size_t a, size_t b) {
                for (size_t y = a; y < b; ++y)
                    for (unsigned x = 0; x < w; ++x) l.pixels[y * w + x] = bilinear(photo, (x + 0.5) * photo.width / w - 0.5, (y + 0.5) * photo.height / h - 0.5);
            });
            rows += h + 1;
        }
        pitch = levels[0].width + 1;
        integral.assign(size_t(pitch) * rows, 0);
        std::vector<unsigned> all;
        for (const Level& l : levels) {
            for (unsigned y = 0; y < l.height; ++y) {
                int row_sum = 0;
                for (unsigned x = 0; x < l.width; ++x) {
                    row_sum += l.pixels[size_t(y) * l.width + x];
                    integral[size_t(l.row + y + 1) * pitch + x + 1] = integral[size_t(l.row + y) * pitch + x + 1] + row_sum;
                }
            }
            const unsigned step = l.scale <= 2.0 ? 2 : 1;
            for (unsigned y = 0; y + size_y <= l.height; y += step)
                for (unsigned x = 0; x + size_x <= l.width; x += step) all.push_back((l.row + y) * pitch + x);
        }
        n = size == 0 ? static_cast<unsigned>(all.size()) : std::min<unsigned>(size, static_cast<unsigned>(all.size()));
        const auto o = task_order(n, order);
        windows.resize(n);
        for (unsigned i = 0; i < n; ++i) windows[i] = all[o[i]];
        std::cerr << "photo " << photo.width << " x " << photo.height << ", " << levels.size() << " scales, " << n << " windows, "
                  << stages.size() << " stages, " << nodes.size() << " weak classifiers\n";
    }

    static unsigned char bilinear(const Photo& p, double x, double y) {
        x = std::min(std::max(x, 0.0), p.width - 1.0);
        y = std::min(std::max(y, 0.0), p.height - 1.0);
        const unsigned x0 = static_cast<unsigned>(x), y0 = static_cast<unsigned>(y);
        const unsigned x1 = std::min(x0 + 1, p.width - 1), y1 = std::min(y0 + 1, p.height - 1);
        const double u = x - x0, v = y - y0;
        const auto at = [&](unsigned a, unsigned b) { return double(p.pixels[size_t(b) * p.width + a]); };
        return static_cast<unsigned char>(std::lround((1 - v) * ((1 - u) * at(x0, y0) + u * at(x1, y0)) + v * ((1 - u) * at(x0, y1) + u * at(x1, y1))));
    }

    Inputs host_inputs() const {
        return {{stages.data(), nodes.data(), leaves.data(), subsets.data(), features.data(), static_cast<int>(stages.size()), subset},
                integral.data(), static_cast<int>(pitch), windows.data()};
    }
    Inputs device_inputs() const {
        return {{to_device(stages), to_device(nodes), to_device(leaves), to_device(subsets), to_device(features), static_cast<int>(stages.size()), subset},
                to_device(integral), static_cast<int>(pitch), to_device(windows)};
    }

    // The stage at which a window is dropped, from the definition of the features: the pixels
    // of 3 x 3 cells are added up, and the eight outer sums, clockwise from the upper left,
    // give one bit each, set if the sum is at least that of the middle.
    unsigned reference(const Level& l, unsigned x, unsigned y) const {
        for (size_t s = 0; s < stages.size(); ++s) {
            float sum = 0;
            for (int t = stages[s].first; t < stages[s].first + stages[s].ntrees; ++t) {
                const Feature r = features[nodes[t].featureIdx];
                int cell[3][3] = {};
                for (int cy = 0; cy < 3 * r.w; ++cy)
                    for (int cx = 0; cx < 3 * r.z; ++cx)
                        cell[cy / r.w][cx / r.z] += l.pixels[size_t(y + r.y + cy) * l.width + x + r.x + cx];
                const int ring[8] = {cell[0][0], cell[0][1], cell[0][2], cell[1][2], cell[2][2], cell[2][1], cell[2][0], cell[1][0]};
                unsigned code = 0;
                for (int v : ring) code = 2 * code + (v >= cell[1][1] ? 1u : 0u);
                const bool in_subset = (static_cast<unsigned>(subsets[t * subset + code / 32]) >> (code % 32)) & 1u;
                sum += leaves[2 * t + (in_subset ? 0 : 1)];
            }
            if (sum < stages[s].threshold) return static_cast<unsigned>(s);
        }
        return static_cast<unsigned>(stages.size());
    }

    void verify(const std::vector<Result>& r) const {
        struct Rect { double x, y, size; unsigned group; };
        std::vector<unsigned> at(n, ~0u);
        host_parallel(n, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) {
                if (i % 16 != 0 && !r[i].accepted) continue;
                size_t k = levels.size() - 1;
                while (windows[i] / pitch < levels[k].row) --k;
                at[i] = reference(levels[k], windows[i] % pitch, windows[i] / pitch - levels[k].row);
            }
        });
        size_t checked = 0, wrong = 0, sampled = 0;
        std::vector<size_t> dropped(stages.size() + 1);
        std::vector<Rect> found;
        for (unsigned i = 0; i < n; ++i) {
            if (r[i].accepted) {
                size_t k = levels.size() - 1;
                while (windows[i] / pitch < levels[k].row) --k;
                const double scale = levels[k].scale;
                found.push_back({windows[i] % pitch * scale, (windows[i] / pitch - levels[k].row) * scale, size_x * scale, static_cast<unsigned>(found.size())});
            }
            if (at[i] == ~0u) continue;
            ++checked;
            wrong += (at[i] == stages.size()) != (r[i].accepted != 0);
            if (i % 16 == 0) { ++sampled; ++dropped[at[i]]; }
        }
        // Windows that nearly coincide belong to one object; a lone window is not counted.
        for (bool changed = true; changed;) {
            changed = false;
            for (auto& p : found) for (const auto& q : found) {
                const double d = 0.2 * std::min(p.size, q.size);
                if (q.group < p.group && std::abs(p.x - q.x) <= d && std::abs(p.y - q.y) <= d && std::abs(p.x + p.size - q.x - q.size) <= d) { p.group = q.group; changed = true; }
            }
        }
        std::vector<unsigned> members(found.size());
        for (const auto& p : found) ++members[p.group];
        std::cerr << checked << " windows against the definition of the features, differing " << wrong << "; accepted " << found.size()
                  << ", in groups of at least 4: " << std::count_if(members.begin(), members.end(), [](unsigned m) { return m >= 4; }) << '\n';
        std::cerr << "share of the windows left after each stage (%):";
        size_t left = sampled;
        for (size_t s = 0; s < stages.size(); ++s) { left -= dropped[s]; std::cerr << ' ' << 100.0 * left / sampled; }
        std::cerr << "\nweak classifiers per stage:";
        for (const auto& s : stages) std::cerr << ' ' << s.ntrees;
        std::cerr << '\n';
        if (wrong != 0) throw std::runtime_error("windows differ from the reference");
    }
};
