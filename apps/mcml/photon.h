// Monte Carlo photon transport in one homogeneous turbid medium bounded by an axis-aligned box,
// after the hop / drop / spin scheme of MCML (Wang, Jacques and Zheng, Computer Methods and
// Programs in Biomedicine 47, 1995). Shared by the CUDA kernels and the OptiX programs.
// A photon packet is launched at `source` along +z, loses weight by absorption at every
// interaction, is scattered with the Henyey-Greenstein phase function, and ends when it leaves
// the box, loses the roulette, or exceeds the path length limit. All random numbers of a
// packet come from a generator seeded by the packet number, so the outcome of a packet does
// not depend on which thread runs it or in which order.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define MC_FN __host__ __device__ __forceinline__
#else
#define MC_FN inline
#endif

struct Medium {
    float mua, mus;        // absorption and scattering coefficients, 1 / length
    float g;               // mean cosine of the scattering angle
    float n;               // refractive index of the medium; outside the box it is 1
    float lo[3], hi[3];    // the box; an unbounded side is -inf / +inf
    float source[3];       // launch position, on the face z = lo[2]
    float weight_floor;    // roulette is played below this weight; 0 switches it off
    float max_path;        // a packet is dropped beyond this path length; +inf switches it off
};

enum Status : std::uint32_t {
    kAlive = 0,
    kReflected = 1,     // left through the face it entered by
    kTransmitted = 2,   // left through any other face
    kLost = 3,          // lost the roulette or exceeded the path length limit
};

struct Photon {
    float pos[3];
    float dir[3];
    float weight;
    float path;            // path length travelled so far
    float sleft;           // unfinished part of the current step, in mean free paths
    std::uint32_t rng;
    std::uint32_t steps;
    std::uint32_t status;
};

// What is recorded for a finished packet.
struct Outcome {
    float weight;          // weight carried out of the box, 0 for a lost packet
    std::uint32_t steps_status;   // (number of steps << 2) | Status
};

MC_FN float next_uniform(std::uint32_t& s) {   // uniform in (0, 1]
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return (static_cast<float>(s >> 8) + 1.0f) * (1.0f / 16777216.0f);
}

MC_FN Photon launch_photon(std::uint32_t index, const Medium& m) {
    Photon p;
    p.pos[0] = m.source[0]; p.pos[1] = m.source[1]; p.pos[2] = m.source[2];
    p.dir[0] = 0.0f; p.dir[1] = 0.0f; p.dir[2] = 1.0f;
    const float r = (m.n - 1.0f) / (m.n + 1.0f);
    p.weight = 1.0f - r * r;           // the specularly reflected part never enters
    p.path = 0.0f;
    p.sleft = 0.0f;
    std::uint32_t h = (index + 1u) * 0x9e3779b1u;
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    p.rng = h ? h : 1u;
    p.steps = 0;
    p.status = kAlive;
    return p;
}

// Reflectance of unpolarised light going from index n1 to n2 at incidence cosine cos_i.
MC_FN float fresnel(float n1, float n2, float cos_i) {
    if (n1 == n2) return 0.0f;
    const float sin_i = sqrtf(fmaxf(0.0f, 1.0f - cos_i * cos_i));
    const float sin_t = n1 / n2 * sin_i;
    if (sin_t >= 1.0f) return 1.0f;
    const float cos_t = sqrtf(1.0f - sin_t * sin_t);
    const float rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    const float rp = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i);
    return 0.5f * (rs * rs + rp * rp);
}

// One hop: either to the next interaction site (drop and spin there) or to the box surface
// (leave or reflect back in), followed by the roulette and the path length check.
MC_FN void photon_step(Photon& p, const Medium& m) {
    const float mut = m.mua + m.mus;
    ++p.steps;
    float s = p.sleft;
    if (s == 0.0f) s = -logf(next_uniform(p.rng));
    p.sleft = 0.0f;
    const float step = s / mut;

    float db = INFINITY;
    int axis = 2;
    for (int a = 0; a < 3; ++a) {
        const float u = p.dir[a];
        float d = INFINITY;
        if (u > 0.0f) d = (m.hi[a] - p.pos[a]) / u;
        else if (u < 0.0f) d = (m.lo[a] - p.pos[a]) / u;
        if (d < db) { db = d; axis = a; }
    }

    if (db <= step) {
        for (int a = 0; a < 3; ++a) p.pos[a] += db * p.dir[a];
        p.path += db;
        p.sleft = (step - db) * mut;
        const bool towards_lo = p.dir[axis] < 0.0f;
        p.pos[axis] = towards_lo ? m.lo[axis] : m.hi[axis];
        const float reflectance = fresnel(m.n, 1.0f, fabsf(p.dir[axis]));
        if (reflectance > 0.0f && next_uniform(p.rng) <= reflectance) {
            p.dir[axis] = -p.dir[axis];
        } else {
            p.status = (axis == 2 && towards_lo) ? kReflected : kTransmitted;
            return;
        }
    } else {
        for (int a = 0; a < 3; ++a) p.pos[a] += step * p.dir[a];
        p.path += step;
        p.weight -= p.weight * (m.mua / mut);

        float cos_t;
        const float xi = next_uniform(p.rng);
        if (m.g == 0.0f) {
            cos_t = 2.0f * xi - 1.0f;
        } else {
            const float t = (1.0f - m.g * m.g) / (1.0f - m.g + 2.0f * m.g * xi);
            cos_t = (1.0f + m.g * m.g - t * t) / (2.0f * m.g);
            cos_t = fminf(1.0f, fmaxf(-1.0f, cos_t));
        }
        const float sin_t = sqrtf(1.0f - cos_t * cos_t);
        const float psi = 6.28318530717958648f * next_uniform(p.rng);
        const float cos_p = cosf(psi), sin_p = sinf(psi);
        const float ux = p.dir[0], uy = p.dir[1], uz = p.dir[2];
        if (fabsf(uz) > 0.99999f) {
            p.dir[0] = sin_t * cos_p;
            p.dir[1] = sin_t * sin_p;
            p.dir[2] = uz >= 0.0f ? cos_t : -cos_t;
        } else {
            const float temp = sqrtf(1.0f - uz * uz);
            p.dir[0] = sin_t * (ux * uz * cos_p - uy * sin_p) / temp + ux * cos_t;
            p.dir[1] = sin_t * (uy * uz * cos_p + ux * sin_p) / temp + uy * cos_t;
            p.dir[2] = -sin_t * cos_p * temp + uz * cos_t;
        }
    }

    if (m.weight_floor > 0.0f && p.weight < m.weight_floor) {
        if (next_uniform(p.rng) <= 0.1f) p.weight *= 10.0f;
        else p.status = kLost;
    }
    if (p.path > m.max_path) p.status = kLost;
}

MC_FN Outcome outcome_of(const Photon& p) {
    Outcome o;
    o.weight = p.status == kLost ? 0.0f : p.weight;
    o.steps_status = (p.steps << 2) | p.status;
    return o;
}
#undef MC_FN
