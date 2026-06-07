#pragma once

#include "../core/meta.hpp"
#include "../vector/vec.hpp"
#include "../vector/vec_ops.hpp"

#include <type_traits>

namespace mx::diff {

template <int N>
struct Sample {
  float value{};
  vec<float, N> gradient{};
};

template <int N>
using NoiseWithGrad = Sample<N>;

template <int N, class ValueFn>
Sample<N> numericGradient(const vec<float, N>& p,
                          ValueFn&& f,
                          float epsilon) noexcept {
  Sample<N> out{};
  if (!f) {
    return out;
  }
  out.value = f(p);
  if (!f || epsilon <= 0.0f) {
    return out;
  }
  vec<float, N> grad{};
  for (int i = 0; i < N; ++i) {
    vec<float, N> offset{};
    offset[i] = epsilon;
    float hi = f(p + offset);
    float lo = f(p - offset);
    grad[i] = (hi - lo) / (2.0f * epsilon);
  }
  out.gradient = grad;
  return out;
}

template <int N, class ValueFn, class DerivFn>
Sample<N> sampleWithGrad(const vec<float, N>& p,
                         ValueFn&& valueFn,
                         DerivFn&& derivFn,
                         float epsilon) noexcept {
  if constexpr (std::is_same_v<std::nullptr_t, std::decay_t<DerivFn>>) {
    return numericGradient<N>(p, valueFn, epsilon);
  } else {
    if constexpr (std::is_convertible_v<DerivFn, bool>) {
      if (derivFn) {
        return derivFn(p);
      }
    } else {
      return derivFn(p);
    }
  }
  return numericGradient<N>(p, valueFn, epsilon);
}

} // namespace mx::diff
