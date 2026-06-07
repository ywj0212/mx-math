#pragma once

#include "bignum.hpp"
#include "rational.hpp"


namespace mx {

struct Interval {
  BigFloatDefault lower{};
  BigFloatDefault upper{};

  Interval() = default;
  Interval(BigFloatDefault lo, BigFloatDefault hi)
    : lower(std::move(lo)), upper(std::move(hi)) {}
};

class Irrational {
public:
  Irrational()
    : approx_(0), error_(Interval{-epsilon(), epsilon()}) {}

  explicit Irrational(BigFloatDefault approximate,
                      Interval error = Interval{}) noexcept
    : approx_(std::move(approximate)),
      error_(std::move(error)) {
    if (error_.lower == 0 && error_.upper == 0) {
      auto eps = epsilon();
      error_.lower = -eps;
      error_.upper = eps;
    }
  }

  static Irrational constant_pi() {
    BigFloatDefault approx("3.1415926535897932384626433832795028841971");
    auto eps = epsilon();
    return Irrational(approx, Interval{-eps, eps});
  }

  static Irrational constant_e() {
    BigFloatDefault approx("2.7182818284590452353602874713526624977573");
    auto eps = epsilon();
    return Irrational(approx, Interval{-eps, eps});
  }

  static Irrational sqrt(const Rational& value) {
    BigFloatDefault approx = boost::multiprecision::sqrt(to_bigfloat<>(value));
    auto eps = epsilon();
    return Irrational(approx, Interval{-eps, eps});
  }

  const BigFloatDefault& approximate() const noexcept { return approx_; }
  const Interval& error() const noexcept { return error_; }

  Irrational& operator+=(const Irrational& rhs) {
    approx_ += rhs.approx_;
    error_.lower += rhs.error_.lower;
    error_.upper += rhs.error_.upper;
    return *this;
  }

  Irrational& operator-=(const Irrational& rhs) {
    approx_ -= rhs.approx_;
    error_.lower -= rhs.error_.upper;
    error_.upper -= rhs.error_.lower;
    return *this;
  }

  Irrational& operator*=(const Irrational& rhs) {
    BigFloatDefault newApprox = approx_ * rhs.approx_;
    BigFloatDefault lo = error_.lower * rhs.approx_ + approx_ * rhs.error_.lower;
    BigFloatDefault hi = error_.upper * rhs.approx_ + approx_ * rhs.error_.upper;
    approx_ = std::move(newApprox);
    error_.lower = std::move(lo);
    error_.upper = std::move(hi);
    return *this;
  }

  Irrational& operator/=(const Irrational& rhs) {
    BigFloatDefault newApprox = approx_ / rhs.approx_;
    BigFloatDefault base = rhs.approx_ * rhs.approx_;
    BigFloatDefault lo = (error_.lower * rhs.approx_ - approx_ * rhs.error_.upper) / base;
    BigFloatDefault hi = (error_.upper * rhs.approx_ - approx_ * rhs.error_.lower) / base;
    approx_ = std::move(newApprox);
    error_.lower = std::move(lo);
    error_.upper = std::move(hi);
    return *this;
  }

  friend Irrational operator+(Irrational lhs, const Irrational& rhs) { lhs += rhs; return lhs; }
  friend Irrational operator-(Irrational lhs, const Irrational& rhs) { lhs -= rhs; return lhs; }
  friend Irrational operator*(Irrational lhs, const Irrational& rhs) { lhs *= rhs; return lhs; }
  friend Irrational operator/(Irrational lhs, const Irrational& rhs) { lhs /= rhs; return lhs; }

private:
  static BigFloatDefault epsilon() {
    return BigFloatDefault("1e-30");
  }

  BigFloatDefault approx_;
  Interval error_;
};

} // namespace mx
