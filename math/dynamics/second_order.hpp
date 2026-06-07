#pragma once

#include "../core/meta.hpp"
#include "../vector/vec.hpp"
#include "../vector/vec_ops.hpp"
#include "../geometry/quat.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <type_traits>

namespace mx::dynamics {

namespace helpers {
  constexpr float pi() noexcept { return 3.14159265358979323846f; }

  template <class U, bool HasMember = (mx::MXVecLike<U> || mx::MXQuatLike<U>)>
  struct scalar_selector {
    using type = U;
  };

  template <class U>
  struct scalar_selector<U, true> {
    using type = typename U::scalar;
  };

  template <class T>
  inline T zero_value() {
    return T{};
  }

  template <class T>
  inline T sanitize_input(const T& x, const T&) {
    return x;
  }

  template <class S>
  inline quat<S> sanitize_input(const quat<S>& x, const quat<S>& reference) {
    quat<S> q = x;
    q = q.normalized();
    if (reference.dot(q) < S(0)) {
      q *= S(-1);
    }
    return q;
  }

  template <class T>
  inline void normalize_if_quaternion(T&) {}

  template <class S>
  inline void normalize_if_quaternion(quat<S>& q) {
    q = q.normalized();
  }
} // namespace helpers

template <class T>
class SecondOrderDynamics {
  static constexpr bool kHasScalarMember = mx::MXVecLike<T> || mx::MXQuatLike<T>;

public:
  using scalar_type = typename helpers::scalar_selector<T>::type;
  static constexpr bool kIsScalar = mx::MXFloatingScalar<T>;
  static constexpr bool kIsVector = mx::MXVecLike<T> && std::is_floating_point_v<scalar_type>;
  static constexpr bool kIsQuaternion = mx::MXQuatLike<T> && std::is_floating_point_v<scalar_type>;

  static_assert(kIsScalar || kIsVector || kIsQuaternion,
                "SecondOrderDynamics requires float/double, mx::vec, or mx::quat with floating components");

  SecondOrderDynamics(float f_hz, float damping, float response, const T& x0)
    : f_(f_hz), zeta_(damping), r_(response) {
    recompute_constants();
    reset(x0);
  }

  void reset(const T& x0) {
    reset(x0, helpers::zero_value<T>());
  }

  void reset(const T& x0, const T& velocity0) {
    xp_ = helpers::sanitize_input(x0, x0);
    y_ = xp_;
    yd_ = velocity0;
    helpers::normalize_if_quaternion(y_);
  }

  T update(float dt, const T& x) {
    return step<false>(dt, x, nullptr);
  }

  T update(float dt, const T& x, const T& xdot) {
    return step<true>(dt, x, &xdot);
  }

  void set_frequency(float f_hz) {
    f_ = f_hz;
    recompute_constants();
  }

  void set_damping(float damping) {
    zeta_ = damping;
    recompute_constants();
  }

  void set_response(float response) {
    r_ = response;
    recompute_constants();
  }

  void set_design(float f_hz, float damping, float response) {
    f_ = f_hz;
    zeta_ = damping;
    r_ = response;
    recompute_constants();
  }

  float frequency() const noexcept { return f_; }
  float damping_ratio() const noexcept { return zeta_; }
  float response_gain() const noexcept { return r_; }
  float k1() const noexcept { return k1_; }
  float k2() const noexcept { return k2_; }
  float k3() const noexcept { return k3_; }
  float angular_frequency() const noexcept { return w_; }
  float natural_frequency() const noexcept { return w_ / (2.0f * helpers::pi()); }

  const T& output() const noexcept { return y_; }
  const T& velocity() const noexcept { return yd_; }
  const T& previous_input() const noexcept { return xp_; }

private:
  template <bool HasVelocity>
  T step(float dt, const T& xRaw, const T* xdotPtr) {
    float dt_safe = std::max(dt, 1e-6f);

    T x = helpers::sanitize_input(xRaw, xp_);
    T xd{};
    if constexpr (HasVelocity) {
      xd = *xdotPtr;
    } else {
      xd = (x - xp_) / dt_safe;
    }

    xp_ = x;

    float wT = w_ * dt_safe;
    float k1s = k1_;
    float k2s = k2_;

    if (wT < zeta_) {
      float term1 = dt_safe * dt_safe * 0.5f + dt_safe * k1_ * 0.5f;
      float term2 = dt_safe * k1_;
      k2s = std::max({k2_, term1, term2});
    } else {
      float t1 = std::exp(-zeta_ * w_ * dt_safe);
      float alpha = (zeta_ <= 1.0f)
                    ? 2.0f * t1 * std::cos(dt_safe * d_)
                    : 2.0f * t1 * std::cosh(dt_safe * d_);
      float beta = t1 * t1;
      float denom = 1.0f + beta - alpha;
      float t2 = (denom != 0.0f) ? (dt_safe / denom) : dt_safe;
      k1s = (1.0f - beta) * t2;
      k2s = dt_safe * t2;
    }

    T y_prev = y_;
    T yd_prev = yd_;

    y_ = y_prev + yd_prev * dt_safe;

    T numerator = x + k3_ * xd - y_ - k1s * yd_prev;
    yd_ = yd_prev + (numerator / k2s) * dt_safe;

    helpers::normalize_if_quaternion(y_);
    return y_;
  }

  void recompute_constants() {
    f_ = std::max(f_, 1e-4f);
    zeta_ = std::max(zeta_, 0.0f);
    const float pi = helpers::pi();
    w_ = 2.0f * pi * f_;
    k1_ = zeta_ / (pi * f_);
    k2_ = 1.0f / (w_ * w_);
    k3_ = (r_ * zeta_) / w_;
    d_ = w_ * std::sqrt(std::fabs(zeta_ * zeta_ - 1.0f));
  }

  float f_{};
  float zeta_{};
  float r_{};

  float k1_{};
  float k2_{};
  float k3_{};

  float w_{};
  float d_{};

  T xp_{};
  T y_{};
  T yd_{};
};

} // namespace mx::dynamics
