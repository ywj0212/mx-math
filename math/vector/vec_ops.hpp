#pragma once

#include "vec.hpp"

#include <algorithm>
#include <cmath>

namespace mx {

// Component-wise arithmetic
template <class T, int N>
constexpr vec<T, N> operator+(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] + b[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator-(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] - b[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator*(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] * b[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator/(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] / b[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator+(const vec<T, N>& a, T s) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] + s;
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator-(const vec<T, N>& a, T s) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] - s;
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator*(const vec<T, N>& a, T s) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] * s;
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator/(const vec<T, N>& a, T s) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = a[i] / s;
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator+(T s, const vec<T, N>& a) noexcept { return a + s; }

template <class T, int N>
constexpr vec<T, N> operator-(T s, const vec<T, N>& a) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = s - a[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator*(T s, const vec<T, N>& a) noexcept { return a * s; }

template <class T, int N>
constexpr vec<T, N> operator/(T s, const vec<T, N>& a) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = s / a[i];
  return r;
}

template <class T, int N>
constexpr vec<T, N> operator-(const vec<T, N>& a) noexcept {
  vec<T, N> r{};
  for (int i = 0; i < N; ++i) r[i] = -a[i];
  return r;
}

// Compound assignment
template <class T, int N>
constexpr vec<T, N>& operator+=(vec<T, N>& a, const vec<T, N>& b) noexcept {
  for (int i = 0; i < N; ++i) a[i] += b[i];
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator-=(vec<T, N>& a, const vec<T, N>& b) noexcept {
  for (int i = 0; i < N; ++i) a[i] -= b[i];
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator*=(vec<T, N>& a, const vec<T, N>& b) noexcept {
  for (int i = 0; i < N; ++i) a[i] *= b[i];
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator/=(vec<T, N>& a, const vec<T, N>& b) noexcept {
  for (int i = 0; i < N; ++i) a[i] /= b[i];
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator+=(vec<T, N>& a, T s) noexcept {
  for (int i = 0; i < N; ++i) a[i] += s;
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator-=(vec<T, N>& a, T s) noexcept {
  for (int i = 0; i < N; ++i) a[i] -= s;
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator*=(vec<T, N>& a, T s) noexcept {
  for (int i = 0; i < N; ++i) a[i] *= s;
  return a;
}

template <class T, int N>
constexpr vec<T, N>& operator/=(vec<T, N>& a, T s) noexcept {
  for (int i = 0; i < N; ++i) a[i] /= s;
  return a;
}

// Comparisons
template <class T, int N>
constexpr bool operator==(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  for (int i = 0; i < N; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

template <class T, int N>
constexpr bool operator!=(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  return !(a == b);
}

// Utility functions
template <class T, int N>
constexpr T dot(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  T s{};
  for (int i = 0; i < N; ++i) s += a[i] * b[i];
  return s;
}

template <class T>
constexpr vec<T, 3> cross(const vec<T, 3>& a, const vec<T, 3>& b) noexcept {
  return vec<T, 3>{
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  };
}

template <class T, int N>
constexpr T norm2(const vec<T, N>& v) noexcept {
  return dot(v, v);
}

template <class T, int N>
inline T length(const vec<T, N>& v) noexcept {
  using std::sqrt;
  return sqrt(norm2(v));
}

template <class T, int N>
inline T distance(const vec<T, N>& a, const vec<T, N>& b) noexcept {
  return length(a - b);
}

template <class T>
inline T angle(const vec<T, 3>& a, const vec<T, 3>& b) noexcept {
  const T denom = std::sqrt(norm2(a) * norm2(b));
  if (denom == T{}) return T{};
  T c = std::clamp(dot(a, b) / denom, T{-1}, T{1});
  return std::acos(c);
}

template <class T, int N>
inline vec<T, N> normalize(const vec<T, N>& a) noexcept {
  const T len = length(a);
  if (len == T{}) return a;
  return a / len;
}

} // namespace mx
