#pragma once

#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"
#include "../../diff/gradient.hpp"

#include <cmath>

namespace mx::noise::fractal {

template <int N>
struct FBmParams {
  int   octaves   = 6;
  float lacunarity = 2.0f;
  float gain       = 0.5f;
  float amplitude0 = 1.0f;
  float frequency0 = 1.0f;
};

template <int N, class BaseFn>
float fbm(const vec<float, N>& p,
          BaseFn base,
          const FBmParams<N>& prm) noexcept {
  float freq = prm.frequency0;
  float amp  = prm.amplitude0;
  float sum  = 0.0f;
  vec<float, N> pos = p;
  for (int i = 0; i < prm.octaves; ++i) {
    vec<float, N> samplePos = pos * freq;
    sum += amp * base(samplePos);
    freq *= prm.lacunarity;
    amp  *= prm.gain;
  }
  return sum;
}

template <int N, class BaseFn>
float turbulence(const vec<float, N>& p,
                 BaseFn base,
                 const FBmParams<N>& prm) noexcept {
  float freq = prm.frequency0;
  float amp  = prm.amplitude0;
  float sum  = 0.0f;
  for (int i = 0; i < prm.octaves; ++i) {
    vec<float, N> samplePos = p * freq;
    float v = base(samplePos);
    sum += amp * std::fabs(v);
    freq *= prm.lacunarity;
    amp  *= prm.gain;
  }
  return sum;
}

template <int N, class BaseFn>
float ridged(const vec<float, N>& p,
             BaseFn base,
             const FBmParams<N>& prm,
             float offset = 1.0f) noexcept {
  float freq = prm.frequency0;
  float amp  = prm.amplitude0;
  float sum  = 0.0f;
  float prev = 1.0f;
  for (int i = 0; i < prm.octaves; ++i) {
    vec<float, N> samplePos = p * freq;
    float v = base(samplePos);
    v = offset - std::fabs(v);
    v *= v;
    sum += v * amp * prev;
    prev = v;
    freq *= prm.lacunarity;
    amp  *= prm.gain;
  }
  return sum;
}

template <int N, class BaseFn>
float hetero(const vec<float, N>& p,
             BaseFn base,
             const FBmParams<N>& prm,
             float offset = 1.0f) noexcept {
  float freq = prm.frequency0;
  float amp  = prm.amplitude0;
  float sum  = 0.0f;
  float value = offset;
  for (int i = 0; i < prm.octaves; ++i) {
    vec<float, N> samplePos = p * freq;
    float v = base(samplePos) + offset;
    sum += v * amp * value;
    value *= v;
    freq *= prm.lacunarity;
    amp  *= prm.gain;
  }
  return sum;
}

} // namespace mx::noise::fractal
