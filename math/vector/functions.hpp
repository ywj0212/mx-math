#pragma once

#include "../core/meta.hpp"
#include "vec.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mx {

namespace detail_vector {

template <MXVecLike V, class F>
constexpr V map(const V& v, F&& f) {
  V r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = f(v[static_cast<std::size_t>(i)]);
  return r;
}

template <MXVecLike V, class F>
constexpr V zip(const V& a, const V& b, F&& f) {
  V r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] =
      f(a[static_cast<std::size_t>(i)], b[static_cast<std::size_t>(i)]);
  return r;
}

template <MXVecLike V, class F>
constexpr V zip(const V& a, const V& b, const V& c, F&& f) {
  V r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] =
      f(a[static_cast<std::size_t>(i)],
        b[static_cast<std::size_t>(i)],
        c[static_cast<std::size_t>(i)]);
  return r;
}

template <MXVecLike V, class T, class F>
constexpr V zip_scalar(const V& a, T scalar, F&& f) {
  V r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] =
      f(a[static_cast<std::size_t>(i)], scalar);
  return r;
}

template <MXVecLike V, class Pred>
constexpr bool any_of(const V& v, Pred&& pred) {
  for (int i = 0; i < V::count; ++i)
    if (pred(v[static_cast<std::size_t>(i)])) return true;
  return false;
}

template <MXVecLike V, class Pred>
constexpr bool all_of(const V& v, Pred&& pred) {
  for (int i = 0; i < V::count; ++i)
    if (!pred(v[static_cast<std::size_t>(i)])) return false;
  return true;
}

} // namespace detail_vector

// ──────────────────────────────────────────────────────────
// Component-wise basic numeric functions
// ──────────────────────────────────────────────────────────

template <MXScalar T>
constexpr T abs(T v) noexcept {
  using std::abs;
  return abs(v);
}

template <MXVecLike V>
constexpr V abs(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::abs(x); });
}

template <MXSignedScalar T>
constexpr T sign(T v) noexcept {
  return (v > T{0}) - (v < T{0});
}

template <class T>
  requires (!MXSignedScalar<T> && MXScalar<T>)
constexpr T sign(T v) noexcept {
  return (v > T{0}) ? T{1} : T{0};
}

template <MXVecLike V>
constexpr V sign(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::sign(x); });
}

template <MXFloatingScalar T>
constexpr T floor(T v) noexcept {
  using std::floor;
  return floor(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr V floor(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::floor(x); });
}

template <MXFloatingScalar T>
constexpr T ceil(T v) noexcept {
  using std::ceil;
  return ceil(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr V ceil(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::ceil(x); });
}

template <MXFloatingScalar T>
constexpr T trunc(T v) noexcept {
  using std::trunc;
  return trunc(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr V trunc(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::trunc(x); });
}

template <MXFloatingScalar T>
constexpr T round(T v) noexcept {
  using std::round;
  return round(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr V round(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::round(x); });
}

template <MXFloatingScalar T>
constexpr T fract(T v) noexcept {
  return v - mx::floor(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr V fract(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::fract(x); });
}

template <class T>
  requires (MXFloatingScalar<T> || std::is_integral_v<remove_cvref_t<T>>)
constexpr T mod(T x, T y) noexcept {
  if constexpr (MXFloatingScalar<T>) {
    using std::fmod;
    return fmod(x, y);
  } else {
    return x % y;
  }
}

template <MXVecLike V>
constexpr V mod(const V& x, const V& y) noexcept {
  return detail_vector::zip(x, y, [](auto a, auto b) { return mx::mod(a, b); });
}

template <MXVecLike V, class T>
  requires (MXScalar<typename V::scalar> && MXScalar<T>)
constexpr V mod(const V& x, T y) noexcept {
  return detail_vector::zip_scalar(x, y, [](auto a, auto b) { return mx::mod(a, b); });
}

template <MXFloatingScalar T>
inline T modf(T x, T* iptr) noexcept {
  using std::modf;
  return modf(x, iptr);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V modf(const V& x, V* iptr) noexcept {
  V frac{};
  for (int i = 0; i < V::count; ++i) {
    typename V::scalar integer{};
    frac[static_cast<std::size_t>(i)] =
      mx::modf(x[static_cast<std::size_t>(i)], &integer);
    (*iptr)[static_cast<std::size_t>(i)] = integer;
  }
  return frac;
}

template <MXScalar T>
constexpr T min(T a, T b) noexcept {
  return (b < a) ? b : a;
}

template <MXVecLike V>
constexpr V min(const V& a, const V& b) noexcept {
  return detail_vector::zip(a, b, [](auto x, auto y) { return mx::min(x, y); });
}

template <MXScalar T>
constexpr T max(T a, T b) noexcept {
  return (a < b) ? b : a;
}

template <MXVecLike V>
constexpr V max(const V& a, const V& b) noexcept {
  return detail_vector::zip(a, b, [](auto x, auto y) { return mx::max(x, y); });
}

template <MXScalar T>
constexpr T clamp(T v, T lo, T hi) noexcept {
  using std::clamp;
  return clamp(v, lo, hi);
}

template <MXVecLike V>
constexpr V clamp(const V& v, const V& lo, const V& hi) noexcept {
  V r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] =
      mx::clamp(v[static_cast<std::size_t>(i)],
                lo[static_cast<std::size_t>(i)],
                hi[static_cast<std::size_t>(i)]);
  return r;
}

template <MXVecLike V, class T>
  requires (MXScalar<typename V::scalar> && MXScalar<T>)
constexpr V clamp(const V& v, T lo, T hi) noexcept {
  return detail_vector::map(v, [=](auto value) {
    return mx::clamp(value, static_cast<typename V::scalar>(lo),
                     static_cast<typename V::scalar>(hi));
  });
}

template <MXScalar T>
constexpr T mix(T a, T b, T t) noexcept {
  return a * (T{1} - t) + b * t;
}

template <MXVecLike V>
constexpr V mix(const V& a, const V& b, const V& t) noexcept {
  return detail_vector::zip(a, b, t, [](auto x, auto y, auto u) {
    return mx::mix(x, y, u);
  });
}

template <MXVecLike V, class T>
  requires (MXScalar<typename V::scalar> && MXScalar<T>)
constexpr V mix(const V& a, const V& b, T t) noexcept {
  return detail_vector::zip(a, b, [t](auto x, auto y) { return mx::mix(x, y, t); });
}

template <MXScalar T>
constexpr T step(T edge, T x) noexcept {
  return x < edge ? T{0} : T{1};
}

template <MXVecLike V>
constexpr V step(const V& edge, const V& x) noexcept {
  return detail_vector::zip(edge, x, [](auto e, auto v) { return mx::step(e, v); });
}

template <MXVecLike V, class T>
  requires (MXScalar<typename V::scalar> && MXScalar<T>)
constexpr V step(T edge, const V& x) noexcept {
  return detail_vector::map(x, [edge](auto v) { return mx::step(edge, v); });
}

template <MXScalar T>
constexpr T smoothstep(T edge0, T edge1, T x) noexcept {
  if (edge0 == edge1) return T{0};
  T t = mx::clamp((x - edge0) / (edge1 - edge0), T{0}, T{1});
  return t * t * (T{3} - T{2} * t);
}

template <MXVecLike V>
  requires MXScalar<typename V::scalar>
constexpr V smoothstep(const V& edge0, const V& edge1, const V& x) noexcept {
  return detail_vector::zip(edge0, edge1, x, [](auto e0, auto e1, auto value) {
    return mx::smoothstep(e0, e1, value);
  });
}

template <MXVecLike V, class T>
  requires (MXScalar<typename V::scalar> && MXScalar<T>)
constexpr V smoothstep(T edge0, T edge1, const V& x) noexcept {
  return detail_vector::map(x, [=](auto value) {
    return mx::smoothstep(edge0, edge1, value);
  });
}

template <MXFloatingScalar T>
inline T fma(T a, T b, T c) noexcept {
#if defined(__cpp_lib_math_special_functions) || !defined(__clang__)
  using std::fma;
  return fma(a, b, c);
#else
  return a * b + c;
#endif
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V fma(const V& a, const V& b, const V& c) noexcept {
  return detail_vector::zip(a, b, c, [](auto x, auto y, auto z) {
    return mx::fma(x, y, z);
  });
}

template <MXVecLike V, class T>
  requires (MXFloatingScalar<typename V::scalar> && MXFloatingScalar<T>)
inline V fma(const V& a, const V& b, T c) noexcept {
  return detail_vector::zip(a, b, [c](auto x, auto y) {
    return mx::fma(x, y, c);
  });
}

template <MXScalar T>
constexpr T saturate(T v) noexcept {
  return mx::clamp(v, T{0}, T{1});
}

template <MXVecLike V>
constexpr V saturate(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::saturate(x); });
}

template <MXFloatingScalar T>
constexpr bool isnan(T v) noexcept {
  using std::isnan;
  return isnan(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr vec<bool, V::count> isnan(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::isnan(x); });
}

template <MXFloatingScalar T>
constexpr bool isinf(T v) noexcept {
  using std::isinf;
  return isinf(v);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
constexpr vec<bool, V::count> isinf(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::isinf(x); });
}

template <MXFloatingScalar T>
inline T inverseSqrt(T x) noexcept {
  using std::sqrt;
  return T{1} / sqrt(x);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V inverseSqrt(const V& v) noexcept {
  return detail_vector::map(v, [](auto x) { return mx::inverseSqrt(x); });
}

template <MXFloatingScalar T>
inline T degrees(T rad) noexcept {
  constexpr auto factor = static_cast<T>(180.0L / 3.141592653589793238462643383279502884L);
  return rad * factor;
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V degrees(const V& rad) noexcept {
  return detail_vector::map(rad, [](auto x) { return mx::degrees(x); });
}

template <MXFloatingScalar T>
inline T radians(T deg) noexcept {
  constexpr auto factor = static_cast<T>(3.141592653589793238462643383279502884L / 180.0L);
  return deg * factor;
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V radians(const V& deg) noexcept {
  return detail_vector::map(deg, [](auto x) { return mx::radians(x); });
}

// ──────────────────────────────────────────────────────────
// Relational helpers
// ──────────────────────────────────────────────────────────

template <MXScalar T>
constexpr bool equal(T a, T b) noexcept { return a == b; }

template <MXVecLike V>
constexpr vec<bool, V::count> equal(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = mx::equal(a[static_cast<std::size_t>(i)],
                                               b[static_cast<std::size_t>(i)]);
  return r;
}

template <MXScalar T>
constexpr bool notEqual(T a, T b) noexcept { return a != b; }

template <MXVecLike V>
constexpr vec<bool, V::count> notEqual(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = mx::notEqual(a[static_cast<std::size_t>(i)],
                                                  b[static_cast<std::size_t>(i)]);
  return r;
}

template <MXVecLike V>
constexpr vec<bool, V::count> lessThan(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] < b[static_cast<std::size_t>(i)];
  return r;
}

template <MXVecLike V>
constexpr vec<bool, V::count> lessThanEqual(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] <= b[static_cast<std::size_t>(i)];
  return r;
}

template <MXVecLike V>
constexpr vec<bool, V::count> greaterThan(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] > b[static_cast<std::size_t>(i)];
  return r;
}

template <MXVecLike V>
constexpr vec<bool, V::count> greaterThanEqual(const V& a, const V& b) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] >= b[static_cast<std::size_t>(i)];
  return r;
}

template <MXVecLike V>
constexpr bool any(const V& v) noexcept {
  return detail_vector::any_of(v, [](auto x) { return static_cast<bool>(x); });
}

template <MXVecLike V>
constexpr bool all(const V& v) noexcept {
  return detail_vector::all_of(v, [](auto x) { return static_cast<bool>(x); });
}

template <MXVecLike V>
constexpr vec<bool, V::count> logicalNot(const V& v) noexcept {
  vec<bool, V::count> r{};
  for (int i = 0; i < V::count; ++i)
    r[static_cast<std::size_t>(i)] = !static_cast<bool>(v[static_cast<std::size_t>(i)]);
  return r;
}

// ──────────────────────────────────────────────────────────
// Exponential / trigonometric helpers
// ──────────────────────────────────────────────────────────

#define MX_DEFINE_UNARY_FUNC(NAME)                                             \
  template <MXFloatingScalar T>                                                \
  inline T NAME(T v) noexcept {                                                \
    using std::NAME;                                                           \
    return NAME(v);                                                            \
  }                                                                            \
                                                                               \
  template <MXVecLike V>                                                       \
    requires MXFloatingScalar<typename V::scalar>                              \
  inline V NAME(const V& v) noexcept {                                         \
    return detail_vector::map(v, [](auto x) { return mx::NAME(x); });          \
  }

MX_DEFINE_UNARY_FUNC(exp)
MX_DEFINE_UNARY_FUNC(exp2)
MX_DEFINE_UNARY_FUNC(log)
MX_DEFINE_UNARY_FUNC(log2)
MX_DEFINE_UNARY_FUNC(sin)
MX_DEFINE_UNARY_FUNC(cos)
MX_DEFINE_UNARY_FUNC(tan)
MX_DEFINE_UNARY_FUNC(asin)
MX_DEFINE_UNARY_FUNC(acos)
MX_DEFINE_UNARY_FUNC(atan)
MX_DEFINE_UNARY_FUNC(sinh)
MX_DEFINE_UNARY_FUNC(cosh)
MX_DEFINE_UNARY_FUNC(tanh)
MX_DEFINE_UNARY_FUNC(asinh)
MX_DEFINE_UNARY_FUNC(acosh)
MX_DEFINE_UNARY_FUNC(atanh)
MX_DEFINE_UNARY_FUNC(sqrt)

#undef MX_DEFINE_UNARY_FUNC

template <MXFloatingScalar T>
inline T pow(T a, T b) noexcept {
  using std::pow;
  return pow(a, b);
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline V pow(const V& a, const V& b) noexcept {
  return detail_vector::zip(a, b, [](auto x, auto y) { return mx::pow(x, y); });
}

template <MXVecLike V, MXFloatingScalar T>
  requires MXFloatingScalar<typename V::scalar>
inline V pow(const V& a, T b) noexcept {
  return detail_vector::map(a, [=](auto x) { return mx::pow(x, b); });
}

template <MXFloatingScalar T>
inline std::pair<T, T> sincos(T a) noexcept {
  using std::sin;
  using std::cos;
  return {sin(a), cos(a)};
}

template <MXVecLike V>
  requires MXFloatingScalar<typename V::scalar>
inline std::pair<V, V> sincos(const V& a) noexcept {
  V s{}, c{};
  for (int i = 0; i < V::count; ++i) {
    auto [sv, cv] = mx::sincos(a[static_cast<std::size_t>(i)]);
    s[static_cast<std::size_t>(i)] = sv;
    c[static_cast<std::size_t>(i)] = cv;
  }
  return {s, c};
}

} // namespace mx
