// The refinement step of a spatial join on real data: the places of GeoNames and the country
// polygons of Natural Earth, written by prepare.py. A task is a place and a polygon whose
// bounding box contains the place.
#pragma once
struct AppData {
    unsigned n = 0;
    std::vector<Point2> points, vertices;
    std::vector<unsigned> ring_begin, vertex_begin, pair_point, pair_polygon;
    std::vector<char> point_code, polygon_code;   // two letters each

    template<class T> static void read(std::ifstream& f, std::vector<T>& v, size_t count) {
        v.resize(count);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
        if (!f) throw std::runtime_error("polygon/data is incomplete, run fetch.sh");
    }

    AppData(unsigned size, const std::string& order) {
        std::ifstream f("polygon/data/polygons.bin", std::ios::binary), c("polygon/data/places.bin", std::ios::binary);
        if (!f || !c) throw std::runtime_error("polygon/data is missing, run fetch.sh");
        std::vector<unsigned> head;
        read(f, head, 3);
        const unsigned polygons = head[0];
        read(f, polygon_code, 2 * size_t(polygons));
        read(f, ring_begin, size_t(polygons) + 1);
        read(f, vertex_begin, size_t(head[1]) + 1);
        read(f, vertices, head[2]);
        read(c, head, 1);
        const unsigned places = head[0];
        read(c, points, places);
        read(c, point_code, 2 * size_t(places));

        struct Box { double x0, y0, x1, y1; };
        std::vector<Box> box(polygons, Box{1e9, 1e9, -1e9, -1e9});
        for (unsigned g = 0; g < polygons; ++g)
            for (unsigned v = vertex_begin[ring_begin[g]]; v < vertex_begin[ring_begin[g + 1]]; ++v) {
                box[g].x0 = std::min(box[g].x0, vertices[v].x); box[g].x1 = std::max(box[g].x1, vertices[v].x);
                box[g].y0 = std::min(box[g].y0, vertices[v].y); box[g].y1 = std::max(box[g].y1, vertices[v].y);
            }
        std::vector<std::vector<unsigned>> found(places);
        host_parallel(places, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i)
                for (unsigned g = 0; g < polygons; ++g)
                    if (points[i].x >= box[g].x0 && points[i].x <= box[g].x1 && points[i].y >= box[g].y0 && points[i].y <= box[g].y1)
                        found[i].push_back(g);
        });
        std::vector<unsigned> p, q;
        for (unsigned i = 0; i < places; ++i) for (unsigned g : found[i]) { p.push_back(i); q.push_back(g); }
        n = size == 0 ? static_cast<unsigned>(p.size()) : std::min<unsigned>(size, static_cast<unsigned>(p.size()));
        const auto o = task_order(n, order);
        pair_point.resize(n); pair_polygon.resize(n);
        double total = 0;
        for (unsigned i = 0; i < n; ++i) {
            pair_point[i] = p[o[i]];
            pair_polygon[i] = q[o[i]];
            const unsigned g = pair_polygon[i];
            total += vertex_begin[ring_begin[g + 1]] - vertex_begin[ring_begin[g]];
        }
        std::cerr << places << " places, " << polygons << " polygons, " << vertices.size() << " vertices, " << n
                  << " pairs, vertices per pair " << total / n << '\n';
    }

    Inputs host_inputs() const {
        return {pair_point.data(), pair_polygon.data(), points.data(), ring_begin.data(), vertex_begin.data(), vertices.data()};
    }
    Inputs device_inputs() const {
        return {to_device(pair_point), to_device(pair_polygon), to_device(points), to_device(ring_begin),
                to_device(vertex_begin), to_device(vertices)};
    }

    // Reference: the winding number of the polygon around the place. Also prints how many
    // places lie in a polygon of the country that GeoNames gives for them.
    void verify(const std::vector<Result>& r) const {
        std::vector<unsigned char> wrong(n);
        host_parallel(n, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) {
                const Point2 t = points[pair_point[i]];
                const unsigned g = pair_polygon[i];
                bool inside = false;
                for (unsigned ring = ring_begin[g]; ring < ring_begin[g + 1]; ++ring) {
                    int winding = 0;
                    const unsigned first = vertex_begin[ring], last = vertex_begin[ring + 1];
                    for (unsigned v = first; v < last; ++v) {
                        const Point2 s = vertices[v], e = vertices[v + 1 < last ? v + 1 : first];
                        const double side = (e.x - s.x) * (t.y - s.y) - (t.x - s.x) * (e.y - s.y);
                        if (s.y <= t.y) { if (e.y > t.y && side > 0) ++winding; }
                        else if (e.y <= t.y && side < 0) --winding;
                    }
                    if (winding != 0) inside = !inside;
                }
                wrong[i] = inside != (r[i].inside != 0);
            }
        });
        const size_t bad = std::accumulate(wrong.begin(), wrong.end(), size_t{0});
        std::vector<unsigned char> in_any(points.size()), in_own(points.size());
        size_t inside = 0;
        for (unsigned i = 0; i < n; ++i) if (r[i].inside) {
            ++inside;
            const unsigned a = pair_point[i], g = pair_polygon[i];
            in_any[a] = 1;
            if (point_code[2 * a] == polygon_code[2 * g] && point_code[2 * a + 1] == polygon_code[2 * g + 1]) in_own[a] = 1;
        }
        const size_t any = std::accumulate(in_any.begin(), in_any.end(), size_t{0});
        const size_t own = std::accumulate(in_own.begin(), in_own.end(), size_t{0});
        std::cerr << "pairs inside " << inside << ", differing from the winding number " << bad << "; places in a polygon " << any
                  << ", in one of their own country " << own << '\n';
        if (bad > n / 100000) throw std::runtime_error("too many pairs differ from the winding number");
    }
};
