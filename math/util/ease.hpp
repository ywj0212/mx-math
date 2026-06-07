#pragma once

#include "../core/meta.hpp"

namespace mx::ease {

template <MXScalar T>
inline T inQuad(T t) noexcept { return t * t; }

template <MXScalar T>
inline T outQuad(T t) noexcept { return t * (T{2} - t); }

template <MXScalar T>
inline T inOutQuad(T t) noexcept {
  t *= T{2};
  if (t < T{1}) return T{0.5} * t * t;
  t -= T{1};
  return -T{0.5} * (t * (t - T{2}) - T{1});
}

template <MXScalar T>
inline T inCubic(T t) noexcept { return t * t * t; }

template <MXScalar T>
inline T outCubic(T t) noexcept {
  T p = t - T{1};
  return p * p * p + T{1};
}

template <MXScalar T>
inline T inOutCubic(T t) noexcept {
  t *= T{2};
  if (t < T{1}) return T{0.5} * t * t * t;
  t -= T{2};
  return T{0.5} * (t * t * t + T{2});
}

template <MXScalar T>
inline T inSine(T t) noexcept {
  using std::cos;
  return T{1} - cos(t * T{3.14159265358979323846} / T{2});
}

template <MXScalar T>
inline T outSine(T t) noexcept {
  using std::sin;
  return sin(t * T{3.14159265358979323846} / T{2});
}

template <MXScalar T>
inline T inOutSine(T t) noexcept {
  using std::cos;
  return -T{0.5} * (cos(T{3.14159265358979323846} * t) - T{1});
}

template <MXScalar T>
inline T smooth(T t) noexcept {
  return mx::smoothstep(T{0}, T{1}, t);
}

} // namespace mx::ease
