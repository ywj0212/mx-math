#pragma once

#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"
#include "../../vector/functions.hpp"
#include "../../diff/gradient.hpp"
#include "../../util/hash/pcg.hpp"

#include <cmath>
#include <utility>

namespace mx::noise::base {

namespace simplex_support {
static constexpr float F2 = 0.3660254037844386f;
static constexpr float G2 = 0.21132486540518713f;
static constexpr float F3 = 1.0f / 3.0f;
static constexpr float G3 = 1.0f / 6.0f;

inline vec<float,2> grad2(int hash) noexcept {
  switch (hash & 7) {
    case 0: return { 1, 1};
    case 1: return {-1, 1};
    case 2: return { 1,-1};
    case 3: return {-1,-1};
    case 4: return { 1, 0};
    case 5: return {-1, 0};
    case 6: return { 0, 1};
    default:return { 0,-1};
  }
}

inline vec<float,3> grad3(int hash) noexcept {
  static const vec<float,3> grads[12] = {
    { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
    { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
    { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1}
  };
  return grads[hash % 12];
}

inline std::uint32_t perm(std::uint32_t seed, int x, int y, int z = 0) noexcept {
  return hash::hash3(seed ^ static_cast<std::uint32_t>(x),
                     static_cast<std::uint32_t>(y) * 0x27d4eb2d,
                     static_cast<std::uint32_t>(z) * 0x165667b1);
}

inline float contribution(const vec<float,2>& g, float x, float y, float t) noexcept {
  if (t < 0.0f) return 0.0f;
  t *= t;
  return t * t * mx::dot(g, vec<float,2>{x, y});
}

inline float contribution(const vec<float,3>& g, float x, float y, float z, float t) noexcept {
  if (t < 0.0f) return 0.0f;
  t *= t;
  return t * t * mx::dot(g, vec<float,3>{x, y, z});
}

inline vec<float,2> gradContribution(const vec<float,2>& g, float x, float y, float t) noexcept {
  if (t < 0.0f) return vec<float,2>{};
  float tt = t * t;
  float t4 = tt * tt;
  float dp = mx::dot(g, vec<float,2>{x, y});
  vec<float,2> xy{x, y};
  return -4.0f * t * tt * dp * xy + t4 * g;
}

inline vec<float,3> gradContribution(const vec<float,3>& g, float x, float y, float z, float t) noexcept {
  if (t < 0.0f) return vec<float,3>{};
  float tt = t * t;
  float t4 = tt * tt;
  float dp = mx::dot(g, vec<float,3>{x, y, z});
  vec<float,3> xyz{x, y, z};
  return -4.0f * t * tt * dp * xyz + t4 * g;
}

} // namespace simplex_support

inline float simplex(const vec<float,2>& p, std::uint32_t seed = 0x932fc6ebu) noexcept {
  float s = (p.x + p.y) * simplex_support::F2;
  int i = static_cast<int>(std::floor(p.x + s));
  int j = static_cast<int>(std::floor(p.y + s));
  float t = (i + j) * simplex_support::G2;
  float X0 = i - t;
  float Y0 = j - t;
  float x0 = p.x - X0;
  float y0 = p.y - Y0;

  int i1 = (x0 > y0) ? 1 : 0;
  int j1 = (x0 > y0) ? 0 : 1;

  float x1 = x0 - i1 + simplex_support::G2;
  float y1 = y0 - j1 + simplex_support::G2;
  float x2 = x0 - 1.0f + 2.0f * simplex_support::G2;
  float y2 = y0 - 1.0f + 2.0f * simplex_support::G2;

  std::uint32_t gi0 = simplex_support::perm(seed, i, j) & 255u;
  std::uint32_t gi1 = simplex_support::perm(seed, i + i1, j + j1) & 255u;
  std::uint32_t gi2 = simplex_support::perm(seed, i + 1, j + 1) & 255u;

  float t0 = 0.5f - x0*x0 - y0*y0;
  float t1 = 0.5f - x1*x1 - y1*y1;
  float t2 = 0.5f - x2*x2 - y2*y2;

  float n0 = simplex_support::contribution(simplex_support::grad2(gi0), x0, y0, t0);
  float n1 = simplex_support::contribution(simplex_support::grad2(gi1), x1, y1, t1);
  float n2 = simplex_support::contribution(simplex_support::grad2(gi2), x2, y2, t2);

  return 70.0f * (n0 + n1 + n2);
}

inline diff::Sample<2> simplexD(const vec<float,2>& p, std::uint32_t seed = 0x932fc6ebu) noexcept {
  float s = (p.x + p.y) * simplex_support::F2;
  int i = static_cast<int>(std::floor(p.x + s));
  int j = static_cast<int>(std::floor(p.y + s));
  float t = (i + j) * simplex_support::G2;
  float X0 = i - t;
  float Y0 = j - t;
  float x0 = p.x - X0;
  float y0 = p.y - Y0;

  int i1 = (x0 > y0) ? 1 : 0;
  int j1 = (x0 > y0) ? 0 : 1;

  float x1 = x0 - i1 + simplex_support::G2;
  float y1 = y0 - j1 + simplex_support::G2;
  float x2 = x0 - 1.0f + 2.0f * simplex_support::G2;
  float y2 = y0 - 1.0f + 2.0f * simplex_support::G2;

  std::uint32_t gi0 = simplex_support::perm(seed, i, j) & 255u;
  std::uint32_t gi1 = simplex_support::perm(seed, i + i1, j + j1) & 255u;
  std::uint32_t gi2 = simplex_support::perm(seed, i + 1, j + 1) & 255u;

  float t0 = 0.5f - x0*x0 - y0*y0;
  float t1 = 0.5f - x1*x1 - y1*y1;
  float t2 = 0.5f - x2*x2 - y2*y2;

  auto g0 = simplex_support::grad2(gi0);
  auto g1 = simplex_support::grad2(gi1);
  auto g2 = simplex_support::grad2(gi2);

  diff::Sample<2> sample{};
  sample.value = 70.0f * (simplex_support::contribution(g0, x0, y0, t0) +
                          simplex_support::contribution(g1, x1, y1, t1) +
                          simplex_support::contribution(g2, x2, y2, t2));
  sample.gradient = 70.0f * (
    simplex_support::gradContribution(g0, x0, y0, t0) +
    simplex_support::gradContribution(g1, x1, y1, t1) +
    simplex_support::gradContribution(g2, x2, y2, t2));
  return sample;
}

inline float simplex(const vec<float,3>& p, std::uint32_t seed = 0x932fc6ebu) noexcept {
  float s = (p.x + p.y + p.z) * simplex_support::F3;
  int i = static_cast<int>(std::floor(p.x + s));
  int j = static_cast<int>(std::floor(p.y + s));
  int k = static_cast<int>(std::floor(p.z + s));
  float t = (i + j + k) * simplex_support::G3;
  float X0 = i - t;
  float Y0 = j - t;
  float Z0 = k - t;
  float x0 = p.x - X0;
  float y0 = p.y - Y0;
  float z0 = p.z - Z0;

  int i1, j1, k1;
  int i2, j2, k2;
  if (x0 >= y0) {
    if (y0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=1; k2=0; }
    else if (x0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=0; k2=1; }
    else { i1=0; j1=0; k1=1; i2=1; j2=0; k2=1; }
  } else {
    if (y0 < z0) { i1=0; j1=0; k1=1; i2=0; j2=1; k2=1; }
    else if (x0 < z0) { i1=0; j1=1; k1=0; i2=0; j2=1; k2=1; }
    else { i1=0; j1=1; k1=0; i2=1; j2=1; k2=0; }
  }

  float x1 = x0 - i1 + simplex_support::G3;
  float y1 = y0 - j1 + simplex_support::G3;
  float z1 = z0 - k1 + simplex_support::G3;
  float x2 = x0 - i2 + 2.0f * simplex_support::G3;
  float y2 = y0 - j2 + 2.0f * simplex_support::G3;
  float z2 = z0 - k2 + 2.0f * simplex_support::G3;
  float x3 = x0 - 1.0f + 3.0f * simplex_support::G3;
  float y3 = y0 - 1.0f + 3.0f * simplex_support::G3;
  float z3 = z0 - 1.0f + 3.0f * simplex_support::G3;

  std::uint32_t gi0 = simplex_support::perm(seed, i, j, k) & 255u;
  std::uint32_t gi1 = simplex_support::perm(seed, i + i1, j + j1, k + k1) & 255u;
  std::uint32_t gi2 = simplex_support::perm(seed, i + i2, j + j2, k + k2) & 255u;
  std::uint32_t gi3 = simplex_support::perm(seed, i + 1, j + 1, k + 1) & 255u;

  float t0 = 0.6f - x0*x0 - y0*y0 - z0*z0;
  float t1 = 0.6f - x1*x1 - y1*y1 - z1*z1;
  float t2 = 0.6f - x2*x2 - y2*y2 - z2*z2;
  float t3 = 0.6f - x3*x3 - y3*y3 - z3*z3;

  float n0 = simplex_support::contribution(simplex_support::grad3(gi0), x0, y0, z0, t0);
  float n1 = simplex_support::contribution(simplex_support::grad3(gi1), x1, y1, z1, t1);
  float n2 = simplex_support::contribution(simplex_support::grad3(gi2), x2, y2, z2, t2);
  float n3 = simplex_support::contribution(simplex_support::grad3(gi3), x3, y3, z3, t3);

  return 32.0f * (n0 + n1 + n2 + n3);
}

inline diff::Sample<3> simplexD(const vec<float,3>& p, std::uint32_t seed = 0x932fc6ebu) noexcept {
  float s = (p.x + p.y + p.z) * simplex_support::F3;
  int i = static_cast<int>(std::floor(p.x + s));
  int j = static_cast<int>(std::floor(p.y + s));
  int k = static_cast<int>(std::floor(p.z + s));
  float t = (i + j + k) * simplex_support::G3;
  float X0 = i - t;
  float Y0 = j - t;
  float Z0 = k - t;
  float x0 = p.x - X0;
  float y0 = p.y - Y0;
  float z0 = p.z - Z0;

  int i1, j1, k1;
  int i2, j2, k2;
  if (x0 >= y0) {
    if (y0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=1; k2=0; }
    else if (x0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=0; k2=1; }
    else { i1=0; j1=0; k1=1; i2=1; j2=0; k2=1; }
  } else {
    if (y0 < z0) { i1=0; j1=0; k1=1; i2=0; j2=1; k2=1; }
    else if (x0 < z0) { i1=0; j1=1; k1=0; i2=0; j2=1; k2=1; }
    else { i1=0; j1=1; k1=0; i2=1; j2=1; k2=0; }
  }

  float x1 = x0 - i1 + simplex_support::G3;
  float y1 = y0 - j1 + simplex_support::G3;
  float z1 = z0 - k1 + simplex_support::G3;
  float x2 = x0 - i2 + 2.0f * simplex_support::G3;
  float y2 = y0 - j2 + 2.0f * simplex_support::G3;
  float z2 = z0 - k2 + 2.0f * simplex_support::G3;
  float x3 = x0 - 1.0f + 3.0f * simplex_support::G3;
  float y3 = y0 - 1.0f + 3.0f * simplex_support::G3;
  float z3 = z0 - 1.0f + 3.0f * simplex_support::G3;

  std::uint32_t gi0 = simplex_support::perm(seed, i, j, k) & 255u;
  std::uint32_t gi1 = simplex_support::perm(seed, i + i1, j + j1, k + k1) & 255u;
  std::uint32_t gi2 = simplex_support::perm(seed, i + i2, j + j2, k + k2) & 255u;
  std::uint32_t gi3 = simplex_support::perm(seed, i + 1, j + 1, k + 1) & 255u;

  float t0 = 0.6f - x0*x0 - y0*y0 - z0*z0;
  float t1 = 0.6f - x1*x1 - y1*y1 - z1*z1;
  float t2 = 0.6f - x2*x2 - y2*y2 - z2*z2;
  float t3 = 0.6f - x3*x3 - y3*y3 - z3*z3;

  vec<float,3> g0 = simplex_support::grad3(gi0);
  vec<float,3> g1 = simplex_support::grad3(gi1);
  vec<float,3> g2 = simplex_support::grad3(gi2);
  vec<float,3> g3 = simplex_support::grad3(gi3);

  diff::Sample<3> sample{};
  sample.value = simplex(p, seed);
  sample.gradient = 32.0f * (
    simplex_support::gradContribution(g0, x0, y0, z0, t0) +
    simplex_support::gradContribution(g1, x1, y1, z1, t1) +
    simplex_support::gradContribution(g2, x2, y2, z2, t2) +
    simplex_support::gradContribution(g3, x3, y3, z3, t3));
  return sample;
}

} // namespace mx::noise::base
