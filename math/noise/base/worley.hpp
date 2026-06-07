#pragma once

#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"
#include "../../util/hash/pcg.hpp"
#include "../../diff/gradient.hpp"

#include <cmath>

#include <array>
#include <limits>

namespace mx::noise::base {

template <int N>
struct WorleySample {
  float f1{};
  float f2{};
  vec<float, N> feature1{};
  vec<float, N> feature2{};
};

namespace worley_support {

inline vec<float,3> jitterPoint(std::uint32_t seed, int xi, int yi, int zi) noexcept {
  hash::PCG rng(hash::hash3(seed, xi, yi ^ (zi * 0x9e3779b9u)));
  vec<float,3> p{
    hash::toUnitFloat(rng.step()),
    hash::toUnitFloat(rng.step()),
    hash::toUnitFloat(rng.step())
  };
  return p;
}

inline vec<float,2> jitterPoint(std::uint32_t seed, int xi, int yi) noexcept {
  hash::PCG rng(hash::hash3(seed, xi, yi));
  vec<float,2> p{
    hash::toUnitFloat(rng.step()),
    hash::toUnitFloat(rng.step())
  };
  return p;
}

} // namespace worley_support

template <int N>
inline WorleySample<N> worley(const vec<float, N>& p,
                              std::uint32_t seed = 0x51633e2du) noexcept {
  WorleySample<N> result{};
  result.f1 = std::numeric_limits<float>::max();
  result.f2 = std::numeric_limits<float>::max();

  vec<float, N> cell = mx::floor(p);
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = (N == 3 ? -1 : 0); dz <= (N == 3 ? 1 : 0); ++dz) {
        vec<float, N> feature{};
        if constexpr (N == 2) {
          auto jp = worley_support::jitterPoint(seed, static_cast<int>(cell.x) + dx,
                                               static_cast<int>(cell.y) + dy);
          feature = vec<float,2>{static_cast<float>(dx) + jp.x,
                                 static_cast<float>(dy) + jp.y};
        } else {
          auto jp = worley_support::jitterPoint(seed, static_cast<int>(cell.x) + dx,
                                               static_cast<int>(cell.y) + dy,
                                               static_cast<int>(cell.z) + dz);
          feature = vec<float,3>{static_cast<float>(dx) + jp.x,
                                 static_cast<float>(dy) + jp.y,
                                 static_cast<float>(dz) + jp.z};
        }

        vec<float, N> vecToFeature = feature + cell - p;
        float dist2 = mx::dot(vecToFeature, vecToFeature);
        if (dist2 < result.f1) {
          result.f2 = result.f1;
          result.feature2 = result.feature1;
          result.f1 = dist2;
          result.feature1 = feature + cell;
        } else if (dist2 < result.f2) {
          result.f2 = dist2;
          result.feature2 = feature + cell;
        }
      }
    }
  }

  result.f1 = std::sqrt(result.f1);
  result.f2 = std::sqrt(result.f2);
  return result;
}

template <int N>
inline diff::Sample<N> worleyF1_D(const vec<float, N>& p,
                                  std::uint32_t seed = 0x51633e2du) noexcept {
  WorleySample<N> w = worley<N>(p, seed);
  diff::Sample<N> sample{};
  sample.value = w.f1;
  vec<float, N> diff = p - w.feature1;
  float len = mx::length(diff);
  if (len > 1e-6f) {
    sample.gradient = diff / len;
  }
  return sample;
}

} // namespace mx::noise::base
