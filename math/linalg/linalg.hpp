#pragma once

#include "../matrix/mat.hpp"
#include "../matrix/mat_ops.hpp"
#include "../vector/vec.hpp"
#include "../vector/vec_ops.hpp"
#include "../geometry/quat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace mx {

template <class T, int N>
struct LU {
  mat<T, N, N> L{};
  mat<T, N, N> U{};
  std::array<int, N> P{};
  int sign = 1;
};

template <class T, int N>
LU<T, N> lu(const mat<T, N, N>& A) noexcept {
  LU<T, N> result;
  mat<T, N, N> U = A;
  mat<T, N, N> L = mat<T, N, N>::identity();
  std::array<int, N> P{};
  for (int i = 0; i < N; ++i) P[i] = i;
  int sign = 1;

  for (int k = 0; k < N; ++k) {
    int pivot = k;
    T max_val = std::abs(U(k, k));
    for (int r = k + 1; r < N; ++r) {
      T val = std::abs(U(r, k));
      if (val > max_val) {
        max_val = val;
        pivot = r;
      }
    }
    if (max_val == T{}) {
      continue;
    }
    if (pivot != k) {
      for (int c = 0; c < N; ++c) {
        std::swap(U(k, c), U(pivot, c));
      }
      for (int c = 0; c < k; ++c) {
        std::swap(L(k, c), L(pivot, c));
      }
      std::swap(P[k], P[pivot]);
      sign = -sign;
    }
    for (int r = k + 1; r < N; ++r) {
      T factor = U(r, k) / U(k, k);
      L(r, k) = factor;
      for (int c = k; c < N; ++c) {
        U(r, c) -= factor * U(k, c);
      }
    }
  }

  result.L = L;
  result.U = U;
  result.P = P;
  result.sign = sign;
  return result;
}

template <class T, int N>
vec<T, N> solve_lu(const LU<T, N>& lu_decomp, const vec<T, N>& b) noexcept {
  vec<T, N> y;
  vec<T, N> x;
  vec<T, N> pb;
  for (int i = 0; i < N; ++i) {
    pb[i] = b[lu_decomp.P[i]];
  }
  for (int i = 0; i < N; ++i) {
    T sum = pb[i];
    for (int j = 0; j < i; ++j) {
      sum -= lu_decomp.L(i, j) * y[j];
    }
    y[i] = sum;
  }
  for (int i = N - 1; i >= 0; --i) {
    T sum = y[i];
    for (int j = i + 1; j < N; ++j) {
      sum -= lu_decomp.U(i, j) * x[j];
    }
    x[i] = sum / lu_decomp.U(i, i);
  }
  return x;
}

template <class T, int N>
struct Chol {
  mat<T, N, N> L{};
};

template <class T, int N>
std::optional<Chol<T, N>> chol(const mat<T, N, N>& A) noexcept {
  Chol<T, N> result;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j <= i; ++j) {
      T sum = A(i, j);
      for (int k = 0; k < j; ++k) {
        sum -= result.L(i, k) * result.L(j, k);
      }
      if (i == j) {
        if (sum <= T{}) {
          return std::nullopt;
        }
        result.L(i, j) = std::sqrt(sum);
      } else {
        result.L(i, j) = sum / result.L(j, j);
      }
    }
  }
  return result;
}

template <class T, int N>
vec<T, N> solve_chol(const Chol<T, N>& ch, const vec<T, N>& b) noexcept {
  vec<T, N> y;
  for (int i = 0; i < N; ++i) {
    T sum = b[i];
    for (int k = 0; k < i; ++k) {
      sum -= ch.L(i, k) * y[k];
    }
    y[i] = sum / ch.L(i, i);
  }
  vec<T, N> x;
  for (int i = N - 1; i >= 0; --i) {
    T sum = y[i];
    for (int k = i + 1; k < N; ++k) {
      sum -= ch.L(k, i) * x[k];
    }
    x[i] = sum / ch.L(i, i);
  }
  return x;
}

template <class T, int M, int N>
struct QR {
  mat<T, M, M> Q{};
  mat<T, M, N> R{};
};

template <class T, int M, int N>
QR<T, M, N> qr_householder(const mat<T, M, N>& A) noexcept {
  mat<T, M, N> R = A;
  mat<T, M, M> Q = mat<T, M, M>::identity();

  for (int k = 0; k < std::min(M, N); ++k) {
    vec<T, M> v;
    T sigma = T{};
    for (int i = k; i < M; ++i) {
      v[i] = R(i, k);
      sigma += R(i, k) * R(i, k);
    }
    T norm_x = std::sqrt(sigma);
    if (norm_x == T{}) {
      continue;
    }
    T sign = (R(k, k) >= T{}) ? T{1} : T{-1};
    v[k] += sign * norm_x;
    v = normalize(v);
    mat<T, M, M> H = mat<T, M, M>::identity();
    for (int i = k; i < M; ++i) {
      for (int j = k; j < M; ++j) {
        H(i, j) -= T{2} * v[i] * v[j];
      }
    }
    R = H * R;
    Q = Q * H;
  }

  QR<T, M, N> result;
  result.Q = Q;
  result.R = R;
  return result;
}

template <class T, int M, int N>
vec<T, N> solve_qr(const QR<T, M, N>& qr, const vec<T, M>& b) noexcept {
  mat<T, M, M> Qt = transpose(qr.Q);
  vec<T, M> y = Qt * b;
  vec<T, N> x;
  for (int i = N - 1; i >= 0; --i) {
    T sum = y[i];
    for (int j = i + 1; j < N; ++j) {
      sum -= qr.R(i, j) * x[j];
    }
    x[i] = sum / qr.R(i, i);
  }
  return x;
}

template <class T, int N>
struct SymEig {
  vec<T, N> values{};
  mat<T, N, N> vectors = mat<T, N, N>::identity();
};

template <class T, int N>
SymEig<T, N> eig_symmetric(const mat<T, N, N>& A, int max_iters = 64, T tolerance = T{1e-6}) noexcept {
  mat<T, N, N> V = mat<T, N, N>::identity();
  mat<T, N, N> B = A;
  if constexpr (N == 1) {
    SymEig<T, N> result;
    result.values[0] = B(0, 0);
    result.vectors(0, 0) = T{1};
    return result;
  }
  for (int iter = 0; iter < max_iters; ++iter) {
    int p = 0, q = 1;
    T max_val = std::abs(B(0, 1));
    for (int i = 0; i < N; ++i) {
      for (int j = i + 1; j < N; ++j) {
        T val = std::abs(B(i, j));
        if (val > max_val) {
          max_val = val;
          p = i;
          q = j;
        }
      }
    }
    if (max_val < tolerance) {
      break;
    }
    T theta = T{0.5} * std::atan2(T{2} * B(p, q), B(p, p) - B(q, q));
    T c = std::cos(theta);
    T s = std::sin(theta);

    for (int k = 0; k < N; ++k) {
      T Bpk = B(p, k);
      T Bqk = B(q, k);
      B(p, k) = c * Bpk - s * Bqk;
      B(q, k) = s * Bpk + c * Bqk;
    }
    for (int k = 0; k < N; ++k) {
      T Bkp = B(k, p);
      T Bkq = B(k, q);
      B(k, p) = c * Bkp - s * Bkq;
      B(k, q) = s * Bkp + c * Bkq;
    }
    for (int k = 0; k < N; ++k) {
      T Vkp = V(k, p);
      T Vkq = V(k, q);
      V(k, p) = c * Vkp - s * Vkq;
      V(k, q) = s * Vkp + c * Vkq;
    }
  }

  SymEig<T, N> result;
  for (int i = 0; i < N; ++i) {
    result.values[i] = B(i, i);
    for (int j = 0; j < N; ++j) {
      result.vectors(j, i) = V(j, i);
    }
  }
  return result;
}

template <class T, int N>
vec<T, N> solve(const mat<T, N, N>& A, const vec<T, N>& b) noexcept {
  // Try Cholesky first (fastest for SPD)
  if (auto ch = chol(A)) {
    return solve_chol(*ch, b);
  }

  // Fallback: Gaussian elimination with partial pivoting (in-place on local copies)
  mat<T, N, N> M = A;
  vec<T, N> x = b;

  const T eps = std::numeric_limits<T>::epsilon() * T(100); // conservative
  // Forward elimination
  for (int k = 0; k < N; ++k) {
    // pivot: find row with max abs in column k (>= k)
    int piv = k;
    T maxabs = std::abs(M(k, k));
    for (int i = k + 1; i < N; ++i) {
      T val = std::abs(M(i, k));
      if (val > maxabs) { maxabs = val; piv = i; }
    }
    if (maxabs < eps) {
      // near-singular; inject tiny pivot to avoid NaN
      M(k, k) = (M(k, k) >= T{}) ? eps : -eps;
    }
    if (piv != k) {
      // swap rows k <-> piv in M and x
      for (int j = k; j < N; ++j) std::swap(M(k, j), M(piv, j));
      std::swap(x[k], x[piv]);
    }
    // eliminate below
    for (int i = k + 1; i < N; ++i) {
      T f = (std::abs(M(k, k)) > eps) ? (M(i, k) / M(k, k)) : T{};
      M(i, k) = T{};
      for (int j = k + 1; j < N; ++j) {
        M(i, j) -= f * M(k, j);
      }
      x[i] -= f * x[k];
    }
  }

  // Back substitution
  vec<T, N> sol{};
  for (int i = N - 1; i >= 0; --i) {
    T sum = x[i];
    for (int j = i + 1; j < N; ++j) sum -= M(i, j) * sol[j];
    T denom = std::abs(M(i, i)) > eps ? M(i, i) : (M(i, i) >= T{} ? eps : -eps);
    sol[i] = sum / denom;
  }
  return sol;
}

template <class T, int N, int RHS>
mat<T, N, RHS> solve(const mat<T, N, N>& A, const mat<T, N, RHS>& B) noexcept {
  mat<T, N, RHS> X;
  for (int c = 0; c < RHS; ++c) {
    vec<T, N> bc;
    for (int r = 0; r < N; ++r) bc[r] = B(r, c);
    auto xc = solve(A, bc);
    for (int r = 0; r < N; ++r) X(r, c) = xc[r];
  }
  return X;
}

template <class T>
mat<T, 3, 3> from_axis_angle(const vec<T, 3>& axis_in, T angle) noexcept {
  vec<T,3> a = axis_in;
  // normalize
  T n = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
  if (n > T{}) { a[0] /= n; a[1] /= n; a[2] /= n; }
  T c = std::cos(angle);
  T s = std::sin(angle);
  T t = T(1) - c;
  const T x = a[0], y = a[1], z = a[2];

  mat<T,3,3> R;
  R(0,0) = t*x*x + c;     R(0,1) = t*x*y - s*z; R(0,2) = t*x*z + s*y;
  R(1,0) = t*x*y + s*z;   R(1,1) = t*y*y + c;   R(1,2) = t*y*z - s*x;
  R(2,0) = t*x*z - s*y;   R(2,1) = t*y*z + s*x; R(2,2) = t*z*z + c;
  return R;
}

template <class T>
inline quat<T> from_axis_angle_quat(const vec<T,3>& axis_in, T angle) noexcept {
  const vec<T,3> u = normalize(axis_in);
  // 정규화 실패(축 길이 ~0): 항등 사원수 반환
  if (u[0] == T(0) && u[1] == T(0) && u[2] == T(0)) {
    return quat<T>{ T(1), T(0), T(0), T(0) };
  }

  const T half = angle * T(0.5);
  const T s = std::sin(half);
  const T c = std::cos(half);

  return quat<T>{ c, u[0]*s, u[1]*s, u[2]*s };
}

} // namespace mx
