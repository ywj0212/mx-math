#pragma once

#include "../core/config.hpp"
#include "../core/meta.hpp"
#include "../vector/vec.hpp"
#include "../matrix/mat.hpp"

#include <cstddef>
#include <initializer_list>
#include <type_traits>
#include <concepts>
#include <cmath>
#include <utility>

namespace mx {

template<class T> struct quat;

template<class T>
struct quat : ::mx::vector::vec_storage<quat<T>, T, 4> {
  using scalar = T;
  static constexpr int count = 4;
  static constexpr int W = 0, X = 1, Y = 2, Z = 3;

  constexpr quat() noexcept {
    for (int i = 0; i < 4; ++i) this->data[i] = T{};
  }

  constexpr quat(T w, T x, T y, T z) noexcept {
    this->data[W] = w; this->data[X] = x;
    this->data[Y] = y; this->data[Z] = z;
  }

  explicit constexpr quat(T v) noexcept : quat(v, v, v, v) {}

  constexpr quat(std::initializer_list<T> init) noexcept : quat() {
    int i = 0;
    for (T v : init) {
      if (i >= 4) break;
      this->data[i++] = v;
    }
  }

  template<class RHS>
    requires (mx::MXVecLike<RHS> &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::count == 4))
  explicit constexpr quat(const RHS& rhs) noexcept : quat() {
    for (int i = 0; i < 4; ++i)
      this->data[i] = rhs[static_cast<std::size_t>(i)];
  }

  template<class RHS>
    requires (!(mx::MXVecLike<RHS> &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::count == 4)))
  explicit constexpr quat(const RHS&) noexcept : quat() {
    static_assert(mx::MXVecLike<RHS> &&
                  std::same_as<typename RHS::scalar, T> &&
                  (RHS::count == 4),
      "mx::quat: type/count mismatch in converting constructor");
  }

  static constexpr quat identity() noexcept {
    return quat(T{1}, T{0}, T{0}, T{0});
  }

  template<class V3>
    requires (mx::MXVecLike<V3> &&
              std::same_as<typename V3::scalar, T> &&
              (V3::count == 3))
  static inline quat from_axis_angle(const V3& axis, T radians) noexcept {
    T half = radians * T(0.5);
    T s = std::sin(half);
    T c = std::cos(half);
    T ax = axis[0], ay = axis[1], az = axis[2];
    // axis는 단위벡터 가정(아닐 경우 외부에서 정규화)
    return quat(c, ax * s, ay * s, az * s);
  }

  template<class V3>
    requires (!(mx::MXVecLike<V3> &&
                std::same_as<typename V3::scalar, T> &&
                (V3::count == 3)))
  static inline quat from_axis_angle(const V3&, T) noexcept {
    static_assert(mx::MXVecLike<V3> &&
                  std::same_as<typename V3::scalar, T> &&
                  (V3::count == 3),
      "mx::quat: from_axis_angle requires 3D axis vec of same scalar type");
    return quat{};
  }

  constexpr       T& operator[](std::size_t i)       noexcept { return this->data[i]; }
  constexpr const T& operator[](std::size_t i) const noexcept { return this->data[i]; }

  template<class RHS>
    requires (mx::MXVecLike<RHS> &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::count == 4))
  constexpr quat& operator=(const RHS& rhs) noexcept {
    for (int i = 0; i < 4; ++i)
      this->data[i] = rhs[static_cast<std::size_t>(i)];
    return *this;
  }

  template<class RHS>
    requires (!(mx::MXVecLike<RHS> &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::count == 4)))
  constexpr quat& operator=(const RHS&) noexcept {
    static_assert(mx::MXVecLike<RHS> &&
                  std::same_as<typename RHS::scalar, T> &&
                  (RHS::count == 4),
      "mx::quat: type/count mismatch in assignment");
    return *this;
  }

  // Hamilton product (동일 scalar, count==4)
  template<class Q>
    requires (mx::MXVecLike<Q> &&
              std::same_as<typename Q::scalar, T> &&
              (Q::count == 4))
  constexpr quat operator*(const Q& r) const noexcept {
    const T aw = this->data[W], ax = this->data[X], ay = this->data[Y], az = this->data[Z];
    const T bw = r[0],          bx = r[1],          by = r[2],          bz = r[3];
    return quat{
      aw*bw - ax*bx - ay*by - az*bz, // w
      aw*bx + ax*bw + ay*bz - az*by, // x
      aw*by - ax*bz + ay*bw + az*bx, // y
      aw*bz + ax*by - ay*bx + az*bw  // z
    };
  }

  template<class Q>
    requires (!(mx::MXVecLike<Q> &&
                std::same_as<typename Q::scalar, T> &&
                (Q::count == 4)))
  constexpr auto operator*(const Q&) const noexcept {
    static_assert(mx::MXVecLike<Q> &&
                  std::same_as<typename Q::scalar, T> &&
                  (Q::count == 4),
      "mx::quat: multiply requires same scalar type (count==4)");
    struct __mx_quat_mul_error_type{};
    return __mx_quat_mul_error_type{};
  }

  constexpr quat& operator*=(T s) noexcept {
    for (int i = 0; i < 4; ++i) this->data[i] *= s;
    return *this;
  }
  constexpr quat& operator/=(T s) noexcept {
    for (int i = 0; i < 4; ++i) this->data[i] /= s;
    return *this;
  }

  constexpr quat& operator+=(const quat& q) noexcept {
    for (int i = 0; i < 4; ++i) this->data[i] += q.data[i];
    return *this;
  }
  constexpr quat& operator-=(const quat& q) noexcept {
    for (int i = 0; i < 4; ++i) this->data[i] -= q.data[i];
    return *this;
  }

  // 켤레, norm, 정규화, inv
  constexpr quat conjugate() const noexcept {
    return quat(this->data[W], -this->data[X], -this->data[Y], -this->data[Z]);
  }
  constexpr T dot(const quat& q) const noexcept {
    T s{};
    for (int i = 0; i < 4; ++i) s += this->data[i] * q.data[i];
    return s;
  }
  constexpr T norm2() const noexcept { return dot(*this); }
  inline T length() const noexcept { return std::sqrt(norm2()); }

  inline quat normalized() const noexcept {
    T len = length();
    if (len == T{}) return quat{};
    T inv = T{1} / len;
    return quat(this->data[W]*inv, this->data[X]*inv, this->data[Y]*inv, this->data[Z]*inv);
  }
  inline quat inverse() const noexcept {
    T n2 = norm2();
    if (n2 == T{}) return quat{};
    T inv = T{1} / n2;
    quat c = conjugate();
    return quat(c.data[W]*inv, c.data[X]*inv, c.data[Y]*inv, c.data[Z]*inv);
  }

  // 벡터 회전: q * (v,0) * q^{-1}
  template<class V3>
    requires (mx::MXVecLike<V3> &&
              std::same_as<typename V3::scalar, T> &&
              (V3::count == 3))
  inline mx::vec<T,3> rotate(const V3& v) const noexcept {
    const T vx = v[0], vy = v[1], vz = v[2];
    // 최적화된 공식: t = 2 * cross(q.xyz, v), v' = v + w*t + cross(q.xyz, t)
    const T qw = this->data[W], qx = this->data[X], qy = this->data[Y], qz = this->data[Z];
    const T tx = T(2) * (qy*vz - qz*vy);
    const T ty = T(2) * (qz*vx - qx*vz);
    const T tz = T(2) * (qx*vy - qy*vx);
    return mx::vec<T,3>{
      vx + qw*tx + (qy*tz - qz*ty),
      vy + qw*ty + (qz*tx - qx*tz),
      vz + qw*tz + (qx*ty - qy*tx)
    };
  }

  template<class V3>
    requires (!(mx::MXVecLike<V3> &&
                std::same_as<typename V3::scalar, T> &&
                (V3::count == 3)))
  inline mx::vec<T,3> rotate(const V3&) const noexcept {
    static_assert(mx::MXVecLike<V3> &&
                  std::same_as<typename V3::scalar, T> &&
                  (V3::count == 3),
      "mx::quat: rotate requires vec<count=3> with same scalar type");
    return mx::vec<T,3>{};
  }

  // 행렬 변환
  inline mx::mat<T,3,3> to_mat3() const noexcept {
    const T w = this->data[W], x = this->data[X], y = this->data[Y], z = this->data[Z];
    const T xx = x*x, yy = y*y, zz = z*z;
    const T xy = x*y, xz = x*z, yz = y*z;
    const T wx = w*x, wy = w*y, wz = w*z;
    return mx::mat<T,3,3>{
      T(1) - T(2)*(yy + zz), T(2)*(xy - wz),       T(2)*(xz + wy),
      T(2)*(xy + wz),       T(1) - T(2)*(xx + zz), T(2)*(yz - wx),
      T(2)*(xz - wy),       T(2)*(yz + wx),       T(1) - T(2)*(xx + yy)
    };
  }

  inline mx::mat<T,4,4> to_mat4() const noexcept {
    auto m3 = to_mat3();
    // 상단-좌측 3x3 배치, 마지막 행/열은 (0,0,0,1)
    return mx::mat<T,4,4>{
      m3(0,0), m3(0,1), m3(0,2), T(0),
      m3(1,0), m3(1,1), m3(1,2), T(0),
      m3(2,0), m3(2,1), m3(2,2), T(0),
      T(0),    T(0),    T(0),    T(1)
    };
  }

  // 3x3 회전행렬 → quat (동일 scalar)
  template<class M>
    requires (requires {
                typename M::scalar;
                { M::rows } -> std::convertible_to<int>;
                { M::cols } -> std::convertible_to<int>;
              } &&
              std::same_as<typename M::scalar, T> &&
              (M::rows == 3) && (M::cols == 3))
  static inline quat from_mat3(const M& m) noexcept {
    // 수치안정 버전 (트레이스 기반)
    const T t = m(0,0) + m(1,1) + m(2,2);
    if (t > T(0)) {
      T s = std::sqrt(t + T(1)) * T(2);
      T w = s * T(0.25);
      T x = (m(2,1) - m(1,2)) / s;
      T y = (m(0,2) - m(2,0)) / s;
      T z = (m(1,0) - m(0,1)) / s;
      return quat(w, x, y, z);
    } else {
      if (m(0,0) > m(1,1) && m(0,0) > m(2,2)) {
        T s = std::sqrt(T(1) + m(0,0) - m(1,1) - m(2,2)) * T(2);
        T x = s * T(0.25);
        T y = (m(0,1) + m(1,0)) / s;
        T z = (m(0,2) + m(2,0)) / s;
        T w = (m(2,1) - m(1,2)) / s;
        return quat(w, x, y, z);
      } else if (m(1,1) > m(2,2)) {
        T s = std::sqrt(T(1) - m(0,0) + m(1,1) - m(2,2)) * T(2);
        T x = (m(0,1) + m(1,0)) / s;
        T y = s * T(0.25);
        T z = (m(1,2) + m(2,1)) / s;
        T w = (m(0,2) - m(2,0)) / s;
        return quat(w, x, y, z);
      } else {
        T s = std::sqrt(T(1) - m(0,0) - m(1,1) + m(2,2)) * T(2);
        T x = (m(0,2) + m(2,0)) / s;
        T y = (m(1,2) + m(2,1)) / s;
        T z = s * T(0.25);
        T w = (m(1,0) - m(0,1)) / s;
        return quat(w, x, y, z);
      }
    }
  }

  template<class M>
    requires (!(requires {
                  typename M::scalar;
                  { M::rows } -> std::convertible_to<int>;
                  { M::cols } -> std::convertible_to<int>;
                } &&
                std::same_as<typename M::scalar, T> &&
                (M::rows == 3) && (M::cols == 3)))
  static inline quat from_mat3(const M&) noexcept {
    static_assert(std::same_as<typename M::scalar, T> &&
                  (M::rows == 3) && (M::cols == 3),
      "mx::quat: from_mat3 requires 3x3 matrix of same scalar type");
    return quat{};
  }

  // SLERP/NLERP (동일 scalar)
  template<class Q>
    requires (mx::MXVecLike<Q> &&
              std::same_as<typename Q::scalar, T> &&
              (Q::count == 4))
  static inline quat slerp(const quat& a, const Q& b, T t) noexcept {
    quat qb{b[0], b[1], b[2], b[3]};
    T cosTheta = a.dot(qb);
    quat end = qb;
    if (cosTheta < T(0)) {
      cosTheta = -cosTheta;
      end = quat(-qb.data[W], -qb.data[X], -qb.data[Y], -qb.data[Z]);
    }

    // 작은 각: NLERP 근사
    if (cosTheta > T(0.9995)) {
      quat r{
        a.data[W] + t*(end.data[W] - a.data[W]),
        a.data[X] + t*(end.data[X] - a.data[X]),
        a.data[Y] + t*(end.data[Y] - a.data[Y]),
        a.data[Z] + t*(end.data[Z] - a.data[Z])
      };
      return r.normalized();
    }

    T theta = std::acos(cosTheta);
    T s = std::sin(theta);
    T w0 = std::sin((T(1)-t)*theta) / s;
    T w1 = std::sin(t*theta) / s;

    return quat{
      a.data[W]*w0 + end.data[W]*w1,
      a.data[X]*w0 + end.data[X]*w1,
      a.data[Y]*w0 + end.data[Y]*w1,
      a.data[Z]*w0 + end.data[Z]*w1
    };
  }

  template<class Q>
    requires (!(mx::MXVecLike<Q> &&
                std::same_as<typename Q::scalar, T> &&
                (Q::count == 4)))
  static inline quat slerp(const quat&, const Q&, T) noexcept {
    static_assert(mx::MXVecLike<Q> &&
                  std::same_as<typename Q::scalar, T> &&
                  (Q::count == 4),
      "mx::quat: slerp requires same scalar type (count==4)");
    return quat{};
  }

  static inline quat nlerp(const quat& a, const quat& b, T t) noexcept {
    quat r{
      a.data[W] + t*(b.data[W] - a.data[W]),
      a.data[X] + t*(b.data[X] - a.data[X]),
      a.data[Y] + t*(b.data[Y] - a.data[Y]),
      a.data[Z] + t*(b.data[Z] - a.data[Z])
    };
    return r.normalized();
  }
};

template<class T>
constexpr quat<T> operator+(quat<T> a, const quat<T>& b) noexcept { return (a += b); }

template<class T>
constexpr quat<T> operator-(quat<T> a, const quat<T>& b) noexcept { return (a -= b); }

template<class T>
constexpr quat<T> operator*(quat<T> a, T s) noexcept { return (a *= s); }

template<class T>
constexpr quat<T> operator*(T s, quat<T> a) noexcept { return (a *= s); }

template<class T>
constexpr quat<T> operator/(quat<T> a, T s) noexcept { return (a /= s); }

template<class T>
constexpr bool operator==(const quat<T>& a, const quat<T>& b) noexcept {
  for (int i = 0; i < 4; ++i) if (a[i] != b[i]) return false;
  return true;
}
template<class T>
constexpr bool operator!=(const quat<T>& a, const quat<T>& b) noexcept { return !(a == b); }

// quat × vec3 회전 연산자 (편의)
template<class T, class V3>
  requires (mx::MXVecLike<V3> &&
            std::same_as<typename V3::scalar, T> &&
            (V3::count == 3))
inline mx::vec<T,3> operator*(const quat<T>& q, const V3& v) noexcept {
  return q.rotate(v);
}

template<class T, class V3>
  requires (!(mx::MXVecLike<V3> &&
              std::same_as<typename V3::scalar, T> &&
              (V3::count == 3)))
inline mx::vec<T,3> operator*(const quat<T>&, const V3&) noexcept {
  static_assert(mx::MXVecLike<V3> &&
                std::same_as<typename V3::scalar, T> &&
                (V3::count == 3),
    "mx::quat: operator*(quat, vec3) requires vec<count=3> with same scalar type");
  return mx::vec<T,3>{};
}

static_assert(std::is_standard_layout_v<quat<float>>, "quat must be standard-layout");

} // namespace mx
