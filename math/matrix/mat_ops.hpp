#pragma once

#include "mat.hpp"
#include "../vector/vec_ops.hpp"

#include <algorithm>
#include <optional>

namespace mx {

template <class T, int M, int N>
constexpr mat<T, M, N> operator+(mat<T, M, N> a, const mat<T, M, N>& b) noexcept {
  return (a += b);
}

template <class T, int M, int N>
constexpr mat<T, M, N> operator-(mat<T, M, N> a, const mat<T, M, N>& b) noexcept {
  return (a -= b);
}

template <class T, int M, int N>
constexpr mat<T, M, N> operator*(mat<T, M, N> a, T s) noexcept { return (a *= s); }

template <class T, int M, int N>
constexpr mat<T, M, N> operator*(T s, mat<T, M, N> a) noexcept { return (a *= s); }

template <class T, int M, int N>
constexpr mat<T, M, N> operator/(mat<T, M, N> a, T s) noexcept { return (a /= s); }

template <class T, int M, int N>
constexpr bool operator==(const mat<T, M, N>& a, const mat<T, M, N>& b) noexcept {
  for (int i = 0; i < M * N; ++i) if (a.data[i] != b.data[i]) return false;
  return true;
}

template <class T, int M, int N>
constexpr bool operator!=(const mat<T, M, N>& a, const mat<T, M, N>& b) noexcept {
  return !(a == b);
}

template<class L, class R>
concept __MX_MATMUL_COMP__ =
  mx::MXMatLike<L> && mx::MXMatLike<R> &&
  std::same_as<typename L::scalar, typename R::scalar> &&
  (L::cols == R::rows);

// matrix × matrix
template <class T, int M, int N, class RHS>
  requires __MX_MATMUL_COMP__<mat<T, M, N>, RHS>
constexpr auto operator*(const mat<T, M, N>& a, const RHS& b) noexcept {
  constexpr int P = RHS::cols;
  using Out = mat<T, M, P>;
  Out out{};
  for (int r = 0; r < M; ++r)
    for (int p = 0; p < P; ++p) {
      T acc{};
      for (int k = 0; k < N; ++k) acc += a(r, k) * b(k, p);
      out(r, p) = acc;
    }
  return out;
}

// matrix × vector
template <class T, int M, int N, class V>
  requires (mx::MXVecLike<V> &&
            std::same_as<typename V::scalar, T> &&
            (V::count == N))
constexpr auto operator*(const mat<T, M, N>& a, const V& v) noexcept {
  vec<T, M> out{};
  for (int r = 0; r < M; ++r) {
    T acc{};
    for (int k = 0; k < N; ++k) acc += a(r, k) * v[static_cast<std::size_t>(k)];
    out[static_cast<std::size_t>(r)] = acc;
  }
  return out;
}

// vector × matrix
template <class V, class T, int M, int N>
  requires (mx::MXVecLike<V> &&
            std::same_as<typename V::scalar, T> &&
            (V::count == M))
constexpr auto operator*(const V& v, const mat<T, M, N>& a) noexcept {
  vec<T, N> out{};
  for (int c = 0; c < N; ++c) {
    T acc{};
    for (int k = 0; k < M; ++k) acc += v[static_cast<std::size_t>(k)] * a(k, c);
    out[static_cast<std::size_t>(c)] = acc;
  }
  return out;
}

template <class T, int M, int N>
constexpr mat<T, N, M> transpose(const mat<T, M, N>& m) noexcept {
  mat<T, N, M> result{};
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      result(c, r) = m(r, c);
  return result;
}

template <class T, int M, int N>
constexpr mat<T, M, N> outer_product(const vec<T, M>& a, const vec<T, N>& b) noexcept {
  mat<T, M, N> result{};
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      result(r, c) = a[static_cast<std::size_t>(r)] * b[static_cast<std::size_t>(c)];
  return result;
}

template <class T, int M, int N>
constexpr mat<T, M, N> matCompMult(const mat<T, M, N>& a,
                                   const mat<T, M, N>& b) noexcept {
  mat<T, M, N> result{};
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      result(r, c) = a(r, c) * b(r, c);
  return result;
}

template <class T, int N>
constexpr T trace(const mat<T, N, N>& m) noexcept {
  T sum{};
  for (int i = 0; i < N; ++i) sum += m(i, i);
  return sum;
}

template <class T, int N>
inline std::optional<mat<T, N, N>> inverse(const mat<T, N, N>& m) noexcept {
  return std::optional<mat<T, N, N>>{ m.inverse() };
}

} // namespace mx
