// NumPy's sampler for Poisson counts and its Philox bit generator
// (https://github.com/numpy/numpy, v2.3.0, numpy/random/src/distributions/distributions.c:
// random_poisson, random_poisson_mult, random_poisson_ptrs, random_loggam; and
// numpy/random/src/philox/philox.h), BSD 3-Clause, see LICENSE.NumPy and LICENSE.NumPy-random.
// Changes: usable on host and device, the generator is passed as a struct instead of through
// function pointers, and the ten rounds of Philox are a loop.
#pragma once
#include <cmath>
#include <cstdint>
#include "hd.h"

struct Philox {
    std::uint64_t ctr[4], key[2], buffer[4];
    int buffer_pos;

    HD Philox(std::uint64_t key0, std::uint64_t key1) : ctr{0, 0, 0, 0}, key{key0, key1}, buffer{0, 0, 0, 0}, buffer_pos(4) {}

    HD static std::uint64_t mulhilo64(std::uint64_t a, std::uint64_t b, std::uint64_t* hip) {
#ifdef __CUDA_ARCH__
        *hip = __umul64hi(a, b);
        return a * b;
#else
        const unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
        *hip = static_cast<std::uint64_t>(product >> 64);
        return static_cast<std::uint64_t>(product);
#endif
    }
    HD static void block(std::uint64_t (&c)[4], std::uint64_t k0, std::uint64_t k1) {
        for (int round = 0; round < 10; ++round) {
            if (round > 0) { k0 += 0x9E3779B97F4A7C15ULL; k1 += 0xBB67AE8584CAA73BULL; }
            std::uint64_t hi0, hi1;
            const std::uint64_t lo0 = mulhilo64(0xD2E7470EE14C6C93ULL, c[0], &hi0);
            const std::uint64_t lo1 = mulhilo64(0xCA5A826395121157ULL, c[2], &hi1);
            c[0] = hi1 ^ c[1] ^ k0;
            c[1] = lo1;
            c[2] = hi0 ^ c[3] ^ k1;
            c[3] = lo0;
        }
    }
    HD std::uint64_t next_uint64() {
        if (buffer_pos < 4) return buffer[buffer_pos++];
        if (++ctr[0] == 0 && ++ctr[1] == 0 && ++ctr[2] == 0) ++ctr[3];
        for (int i = 0; i < 4; ++i) buffer[i] = ctr[i];
        block(buffer, key[0], key[1]);
        buffer_pos = 1;
        return buffer[0];
    }
    HD double next_double() { return (next_uint64() >> 11) * (1.0 / 9007199254740992.0); }
};

HD double random_loggam(double x) {
  double x0, x2, lg2pi, gl, gl0;
  std::int64_t k, n;

  static constexpr double a[10] = {8.333333333333333e-02, -2.777777777777778e-03,
                                   7.936507936507937e-04, -5.952380952380952e-04,
                                   8.417508417508418e-04, -1.917526917526918e-03,
                                   6.410256410256410e-03, -2.955065359477124e-02,
                                   1.796443723688307e-01, -1.39243221690590e+00};

  if ((x == 1.0) || (x == 2.0)) {
    return 0.0;
  } else if (x < 7.0) {
    n = (std::int64_t)(7 - x);
  } else {
    n = 0;
  }
  x0 = x + n;
  x2 = (1.0 / x0) * (1.0 / x0);
  /* log(2 * M_PI) */
  lg2pi = 1.8378770664093453e+00;
  gl0 = a[9];
  for (k = 8; k >= 0; k--) {
    gl0 *= x2;
    gl0 += a[k];
  }
  gl = gl0 / x0 + 0.5 * lg2pi + (x0 - 0.5) * log(x0) - x0;
  if (x < 7.0) {
    for (k = 1; k <= n; k++) {
      gl -= log(x0 - 1.0);
      x0 -= 1.0;
    }
  }
  return gl;
}

HD std::int64_t random_poisson_mult(Philox& bitgen_state, double lam) {
  std::int64_t X;
  double prod, U, enlam;

  enlam = exp(-lam);
  X = 0;
  prod = 1.0;
  while (1) {
    U = bitgen_state.next_double();
    prod *= U;
    if (prod > enlam) {
      X += 1;
    } else {
      return X;
    }
  }
}

/*
 * The transformed rejection method for generating Poisson random variables
 * W. Hoermann
 * Insurance: Mathematics and Economics 12, 39-45 (1993)
 */
HD std::int64_t random_poisson_ptrs(Philox& bitgen_state, double lam) {
  std::int64_t k;
  double U, V, slam, loglam, a, b, invalpha, vr, us;

  slam = sqrt(lam);
  loglam = log(lam);
  b = 0.931 + 2.53 * slam;
  a = -0.059 + 0.02483 * b;
  invalpha = 1.1239 + 1.1328 / (b - 3.4);
  vr = 0.9277 - 3.6224 / (b - 2);

  while (1) {
    U = bitgen_state.next_double() - 0.5;
    V = bitgen_state.next_double();
    us = 0.5 - fabs(U);
    k = (std::int64_t)floor((2 * a / us + b) * U + lam + 0.43);
    if ((us >= 0.07) && (V <= vr)) {
      return k;
    }
    if ((k < 0) || ((us < 0.013) && (V > us))) {
      continue;
    }
    /* log(V) == log(0.0) ok here */
    /* if U==0.0 so that us==0.0, log is ok since always returns */
    if ((log(V) + log(invalpha) - log(a / (us * us) + b)) <=
        (-lam + k * loglam - random_loggam(k + 1))) {
      return k;
    }
  }
}

HD std::int64_t random_poisson(Philox& bitgen_state, double lam) {
  if (lam >= 10) {
    return random_poisson_ptrs(bitgen_state, lam);
  } else if (lam == 0) {
    return 0;
  } else {
    return random_poisson_mult(bitgen_state, lam);
  }
}
