#pragma once

#include "fbm.hpp"

#include <utility>

namespace mx::noise::fractal {

template <int N, class WarpFn>
vec<float, N> warp(vec<float, N> p,
                   WarpFn&& warpFn,
                   float amplitude,
                   float frequency) noexcept {
  if (amplitude == 0.0f) return p;
  vec<float, N> offset{};
  for (int axis = 0; axis < N; ++axis) {
    vec<float, N> axisVec{};
    axisVec[axis] = 1.0f;
    offset[axis] = warpFn(p * frequency) * amplitude;
    p += axisVec * offset[axis];
  }
  return p;
}

template <int N, class BaseFn>
float warped_fbm(const vec<float, N>& p,
                 BaseFn&& base,
                 const FBmParams<N>& prm,
                 float warpAmp,
                 float warpFreq) noexcept {
  vec<float, N> q = warp<N>(p, std::forward<BaseFn>(base), warpAmp, warpFreq);
  return fbm<N>(q, std::forward<BaseFn>(base), prm);
}

} // namespace mx::noise::fractal
