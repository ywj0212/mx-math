#pragma once

#include "fbm.hpp"
#include "../../diff/gradient.hpp"
#include <cmath>
#include <utility>

namespace mx::noise::fractal {

template <int N>
struct GradFBmParams : FBmParams<N> {
  float alpha  = 1.5f;
  float epsMul = 1e-2f;
};

template <int N, class ValueFn, class DerivFn>
float fbm_grad_weighted(const vec<float, N>& p,
                        ValueFn&& valueFn,
                        DerivFn&& derivFn,
                        const GradFBmParams<N>& prm) noexcept {
  float freq = prm.frequency0;
  float amp  = prm.amplitude0;
  float sum  = 0.0f;
  float weight = 1.0f;
  diff::Sample<N> prevSample{};

  for (int octave = 0; octave < prm.octaves; ++octave) {
    vec<float, N> samplePos = p * freq;
    float epsilon = prm.epsMul / std::max(freq, 1.0f);
    auto sample = diff::sampleWithGrad<N>(samplePos,
                                          std::forward<ValueFn>(valueFn),
                                          std::forward<DerivFn>(derivFn),
                                          epsilon);

    if (octave > 0) {
      float slope = mx::length(prevSample.gradient);
      float w = std::exp(-prm.alpha * slope);
      weight *= w;
    }

    sum += amp * weight * sample.value;

    prevSample = sample;
    freq *= prm.lacunarity;
    amp  *= prm.gain;
  }
  return sum;
}

template <int N, class ValueFn>
float fbm_grad_weighted(const vec<float, N>& p,
                        ValueFn&& valueFn,
                        const GradFBmParams<N>& prm) noexcept {
  return fbm_grad_weighted<N>(p,
                              std::forward<ValueFn>(valueFn),
                              nullptr,
                              prm);
}

} // namespace mx::noise::fractal
