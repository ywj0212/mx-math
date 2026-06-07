#pragma once

#include "context.hpp"
#include "symbolic.hpp"

#include <memory>
#include <stdexcept>

namespace mx::exact {

namespace detail {
  class CR;
}

class ExactReal {
public:
  ExactReal() = default;
  explicit ExactReal(Rational r) : rational_(std::move(r)) {}
  ExactReal(Rational r, SymSignature s) : rational_(std::move(r)), signature_(std::move(s)) {}

  const Rational& rational() const noexcept { return rational_; }
  const SymSignature& signature() const noexcept { return signature_; }
  const std::shared_ptr<detail::CR>& numeric() const noexcept { return cr_; }

  SymSignature& mutable_signature() noexcept { return signature_; }
  Rational& mutable_rational() noexcept { return rational_; }

  bool has_symbolic() const noexcept { return !signature_.factors.empty(); }
  bool has_numeric()  const noexcept { return static_cast<bool>(cr_); }

  void set_symbolic(SymSignature sig) { signature_ = std::move(sig); }
  void set_rational(Rational rat) { rational_ = std::move(rat); }
  void set_numeric(std::shared_ptr<detail::CR> repr) { cr_ = std::move(repr); }

private:
  Rational rational_{0};
  SymSignature signature_{};
  std::shared_ptr<detail::CR> cr_{};
};

// Factory helpers (definitions supplied in later stages)
ExactReal from(const BigInt& value);
ExactReal from(const Rational& value);
ExactReal pi();
ExactReal e();
ExactReal sqrt_int(unsigned long k);
ExactReal ln_int(unsigned long k);

ExactReal operator+(const ExactReal& lhs, const ExactReal& rhs);
ExactReal operator-(const ExactReal& lhs, const ExactReal& rhs);
ExactReal operator*(const ExactReal& lhs, const ExactReal& rhs);
ExactReal operator/(const ExactReal& lhs, const ExactReal& rhs);


} // namespace mx::exact

#include "real.inl"
