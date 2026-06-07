#pragma once

#include "../core/config.hpp"
#include "../core/meta.hpp"
#include "../vector/vec.hpp"

#include <array>
#include <cstddef>
#include <cmath>
#include <initializer_list>
#include <optional>
#include <utility>
#include <type_traits>

namespace mx {

template <class T, int M, int N>
struct mat {
  static_assert(M > 0 && N > 0, "matrix dimensions must be positive");

  using scalar = T;
  static constexpr int rows = M;
  static constexpr int cols = N;

  T data[M * N];

  constexpr mat() noexcept : data{} {}

  // 대각행렬
  explicit constexpr mat(T diag) noexcept : data{} {
    constexpr int K = (M < N ? M : N);
    for (int i = 0; i < K; ++i) (*this)(i, i) = diag;
  }

  // 초기화 리스트 (row-major; 부족분 0, 초과분 무시)
  constexpr mat(std::initializer_list<T> init) noexcept : data{} {
    int i = 0;
    for (T v : init) {
      if (i >= M * N) break;
      data[i++] = v;
    }
  }

  // MatLike 변환 생성자 (동일 scalar/치수)
  template<class RHS>
    requires (requires {
                typename RHS::scalar;
                { RHS::rows } -> std::convertible_to<int>;
                { RHS::cols } -> std::convertible_to<int>;
              } &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::rows == M) && (RHS::cols == N))
  explicit constexpr mat(const RHS& rhs) noexcept : data{} {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c)
        (*this)(r, c) = rhs(r, c);
  }

  template<class RHS>
    requires (!(requires {
                  typename RHS::scalar;
                  { RHS::rows } -> std::convertible_to<int>;
                  { RHS::cols } -> std::convertible_to<int>;
                } &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::rows == M) && (RHS::cols == N)))
  explicit constexpr mat(const RHS&) noexcept : data{} {
    static_assert(std::same_as<typename RHS::scalar, T> &&
                  (RHS::rows == M) && (RHS::cols == N),
      "mx::mat: dimension/type mismatch in converting constructor");
  }

  constexpr       T& operator()(int r, int c)       noexcept { return data[r * N + c]; }
  constexpr const T& operator()(int r, int c) const noexcept { return data[r * N + c]; }

  constexpr       T* raw()       noexcept { return data; }
  constexpr const T* raw() const noexcept { return data; }

  static constexpr int row_count() noexcept { return M; }
  static constexpr int col_count() noexcept { return N; }

  // 행/열 뷰
  constexpr vec<T, N> row(int r) const noexcept {
    vec<T, N> v{};
    for (int c = 0; c < N; ++c) v[static_cast<std::size_t>(c)] = (*this)(r, c);
    return v;
  }
  constexpr vec<T, M> col(int c) const noexcept {
    vec<T, M> v{};
    for (int r = 0; r < M; ++r) v[static_cast<std::size_t>(r)] = (*this)(r, c);
    return v;
  }

  template<class RHS>
    requires (requires {
                typename RHS::scalar;
                { RHS::rows } -> std::convertible_to<int>;
                { RHS::cols } -> std::convertible_to<int>;
              } &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::rows == M) && (RHS::cols == N))
  constexpr mat& operator=(const RHS& rhs) noexcept {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c)
        (*this)(r, c) = rhs(r, c);
    return *this;
  }

  template<class RHS>
    requires (!(requires {
                  typename RHS::scalar;
                  { RHS::rows } -> std::convertible_to<int>;
                  { RHS::cols } -> std::convertible_to<int>;
                } &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::rows == M) && (RHS::cols == N)))
  constexpr mat& operator=(const RHS&) noexcept {
    static_assert(std::same_as<typename RHS::scalar, T> &&
                  (RHS::rows == M) && (RHS::cols == N),
      "mx::mat: dimension/type mismatch in assignment");
    return *this;
  }

  constexpr mat& operator+=(const mat& b) noexcept {
    for (int i = 0; i < M * N; ++i) data[i] += b.data[i];
    return *this;
  }
  constexpr mat& operator-=(const mat& b) noexcept {
    for (int i = 0; i < M * N; ++i) data[i] -= b.data[i];
    return *this;
  }
  constexpr mat& operator*=(T s) noexcept {
    for (int i = 0; i < M * N; ++i) data[i] *= s;
    return *this;
  }
  constexpr mat& operator/=(T s) noexcept {
    for (int i = 0; i < M * N; ++i) data[i] /= s;
    return *this;
  }

  // 단위행렬
  static constexpr mat identity()
    requires (M == N)
  {
    mat I{};
    for (int i = 0; i < M; ++i) I(i, i) = T{1};
    return I;
  }

  // 행렬식 (간단한 LU 유사 소거, 부분 피벗)
  constexpr T det() const
    requires (M == N)
  {
    mat a = *this;
    T det = T{1};
    for (int i = 0; i < N; ++i) {
      // pivot
      int piv = i;
      T maxv = std::abs(a(i, i));
      for (int r = i + 1; r < N; ++r) {
        T v = std::abs(a(r, i));
        if (v > maxv) { maxv = v; piv = r; }
      }
      if (maxv == T{}) return T{}; // singular
      if (piv != i) {
        for (int c = 0; c < N; ++c) std::swap(a(i, c), a(piv, c));
        det = -det;
      }
      det *= a(i, i);
      T inv_p = T{1} / a(i, i);
      for (int r = i + 1; r < N; ++r) {
        T f = a(r, i) * inv_p;
        if (f == T{}) continue;
        for (int c = i; c < N; ++c) a(r, c) -= f * a(i, c);
      }
    }
    return det;
  }

  // 역행렬 (가우스-조던, 부분 피벗)
  constexpr mat inverse() const
    requires (M == N)
  {
    mat a = *this;
    mat inv = mat::identity();
    for (int i = 0; i < N; ++i) {
      // pivot select
      int piv = i;
      T maxv = std::abs(a(i, i));
      for (int r = i + 1; r < N; ++r) {
        T v = std::abs(a(r, i));
        if (v > maxv) { maxv = v; piv = r; }
      }
      // singular 처리: 그대로 반환(사용자가 det==0 체크 권장)
      if (maxv == T{}) return mat{};

      if (piv != i) {
        for (int c = 0; c < N; ++c) {
          std::swap(a(i, c),   a(piv, c));
          std::swap(inv(i, c), inv(piv, c));
        }
      }
      // normalize row i
      T div = a(i, i);
      T inv_div = T{1} / div;
      for (int c = 0; c < N; ++c) {
        a(i, c)   *= inv_div;
        inv(i, c) *= inv_div;
      }
      // eliminate other rows
      for (int r = 0; r < N; ++r) {
        if (r == i) continue;
        T factor = a(r, i);
        if (factor == T{}) continue;
        for (int c = 0; c < N; ++c) {
          a(r, c)   -= factor * a(i, c);
          inv(r, c) -= factor * inv(i, c);
        }
      }
    }
    return inv;
  }

  // 비정방 컴파일 오류
  constexpr void __mx_square_only__() const
    requires (M != N)
  {
    static_assert(M == N, "mx::mat: this operation requires a square matrix");
  }
};

} // namespace mx
