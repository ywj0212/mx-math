#pragma once

#include <numeric>
#include <utility>
#include <vector>

namespace mx::exact {

namespace detail {

inline bool to_uint64(const BigInt& value, unsigned long long& out) {
  if (value < 0) return false;
  try {
    out = value.convert_to<unsigned long long>();
    return true;
  } catch (...) {
    return false;
  }
}

inline unsigned long long pow_uint64(unsigned long long base, unsigned long long exp) {
  unsigned long long result = 1;
  while (exp > 0) {
    if (exp & 1) result *= base;
    if (exp > 1) base *= base;
    exp >>= 1;
  }
  return result;
}

inline std::vector<std::pair<unsigned long long, unsigned>> prime_factor_uint64(unsigned long long n) {
  std::vector<std::pair<unsigned long long, unsigned>> factors;
  if (n < 2) return factors;
  for (unsigned long long p = 2; p * p <= n; ++p) {
    if (n % p == 0) {
      unsigned count = 0;
      while (n % p == 0) {
        n /= p;
        ++count;
      }
      factors.emplace_back(p, count);
    }
  }
  if (n > 1) {
    factors.emplace_back(n, 1);
  }
  return factors;
}

inline std::pair<BigInt, BigInt> square_free_decompose(const BigInt& value) {
  unsigned long long n = 0;
  if (!to_uint64(value, n) || n == 0) {
    return {BigInt{1}, value};
  }
  auto factors = prime_factor_uint64(n);
  if (factors.empty()) {
    return {BigInt{1}, value};
  }
  unsigned long long coeff = 1;
  unsigned long long square_free = 1;
  for (const auto& [prime, exp] : factors) {
    coeff *= pow_uint64(prime, exp / 2);
    if (exp % 2 != 0) {
      square_free *= prime;
    }
  }
  return {BigInt(coeff), BigInt(square_free)};
}

inline std::pair<BigInt, unsigned long long> extract_perfect_power(const BigInt& value) {
  unsigned long long n = 0;
  if (!to_uint64(value, n) || n < 2) {
    return {value, 1};
  }
  auto factors = prime_factor_uint64(n);
  if (factors.empty()) {
    return {value, 1};
  }
  unsigned long long gcd_exponent = 0;
  for (const auto& [prime, exp] : factors) {
    gcd_exponent = gcd_exponent == 0 ? exp : std::gcd(gcd_exponent, static_cast<unsigned long long>(exp));
  }
  if (gcd_exponent <= 1) {
    return {value, 1};
  }
  unsigned long long base_value = 1;
  for (const auto& [prime, exp] : factors) {
    base_value *= pow_uint64(prime, exp / gcd_exponent);
  }
  return {BigInt(base_value), gcd_exponent};
}

inline BigInt pow_bigint(BigInt base, unsigned long long exp) {
  BigInt result{1};
  while (exp > 0) {
    if (exp & 1) result *= base;
    if (exp > 1) base *= base;
    exp >>= 1;
  }
  return result;
}

} // namespace detail

inline void canonicalize(ExactReal& value) {
  auto& rat = value.mutable_rational();
  if (rat == Rational{0}) {
    value.set_symbolic(SymSignature{});
    return;
  }

  SymSignature sig = value.signature();
  normalize_signature(sig);

  std::vector<SymFactor> adjusted;
  adjusted.reserve(sig.factors.size());

  for (auto& factor : sig.factors) {
    if (factor.atom.kind == SymKind::Sqrt) {
      auto num = numerator(factor.exponent);
      auto den = denominator(factor.exponent);
      if (den == BigInt{1}) {
        long long exponent_value = 0;
        try {
          exponent_value = num.convert_to<long long>();
        } catch (...) {
          adjusted.push_back(factor);
          continue;
        }
        if (exponent_value < 0) {
          throw std::logic_error("negative exponents for sqrt atoms not supported yet");
        }
        BigInt base_pow = detail::pow_bigint(factor.atom.k, static_cast<unsigned long long>(exponent_value / 2));
        if (base_pow != BigInt{1}) {
          rat *= Rational(base_pow);
        }
        long long remainder = exponent_value % 2;
        if (remainder != 0) {
          SymFactor reduced = factor;
          reduced.exponent = Rational(remainder);
          adjusted.push_back(std::move(reduced));
        }
        continue;
      }
    }
    adjusted.push_back(std::move(factor));
  }

  SymSignature normalized;
  normalized.factors = std::move(adjusted);
  normalize_signature(normalized);
  value.set_symbolic(std::move(normalized));
}

inline ExactReal from(const BigInt& value) {
  return ExactReal(Rational(value));
}

inline ExactReal from(const Rational& value) {
  return ExactReal(value);
}

inline ExactReal pi() {
  SymSignature sig;
  SymAtom atom;
  atom.kind = SymKind::Pi;
  atom.k = BigInt{1};
  sig.factors.emplace_back(atom, Rational{1});
  normalize_signature(sig);
  ExactReal result(Rational{1}, std::move(sig));
  canonicalize(result);
  return result;
}

inline ExactReal e() {
  SymSignature sig;
  SymAtom atom;
  atom.kind = SymKind::E;
  atom.k = BigInt{1};
  sig.factors.emplace_back(atom, Rational{1});
  normalize_signature(sig);
  ExactReal result(Rational{1}, std::move(sig));
  canonicalize(result);
  return result;
}

inline ExactReal sqrt_int(unsigned long k) {
  if (k == 0UL) {
    return ExactReal(Rational{0});
  }
  auto [coeff, square_free] = detail::square_free_decompose(BigInt{k});
  SymSignature sig;
  if (square_free != BigInt{1}) {
    sig.factors.emplace_back(make_sqrt_atom(square_free), Rational{1});
  }
  normalize_signature(sig);
  ExactReal result(Rational(coeff), std::move(sig));
  canonicalize(result);
  return result;
}

inline ExactReal ln_int(unsigned long k) {
  SymSignature sig;
  BigInt base = BigInt{k};
  Rational coefficient{1};
  auto [reduced_base, power] = detail::extract_perfect_power(base);
  if (power > 1) {
    base = reduced_base;
    coefficient = Rational(BigInt(power));
  }
  SymAtom atom = make_ln_atom(base);
  sig.factors.emplace_back(atom, Rational{1});
  normalize_signature(sig);
  ExactReal result(coefficient, std::move(sig));
  canonicalize(result);
  return result;
}

inline void ensure_no_numeric(const ExactReal& value) {
  if (value.has_numeric()) {
    throw std::logic_error("numeric backend fallback not implemented");
  }
}

inline ExactReal operator+(const ExactReal& lhs, const ExactReal& rhs) {
  ensure_no_numeric(lhs);
  ensure_no_numeric(rhs);
  if (lhs.signature() != rhs.signature()) {
    throw std::logic_error("symbolic addition fallback not yet implemented");
  }
  ExactReal result(lhs);
  result.mutable_rational() = lhs.rational() + rhs.rational();
  canonicalize(result);
  return result;
}

inline ExactReal operator-(const ExactReal& lhs, const ExactReal& rhs) {
  ensure_no_numeric(lhs);
  ensure_no_numeric(rhs);
  if (lhs.signature() != rhs.signature()) {
    throw std::logic_error("symbolic subtraction fallback not yet implemented");
  }
  ExactReal result(lhs);
  result.mutable_rational() = lhs.rational() - rhs.rational();
  canonicalize(result);
  return result;
}

inline ExactReal operator*(const ExactReal& lhs, const ExactReal& rhs) {
  ensure_no_numeric(lhs);
  ensure_no_numeric(rhs);
  ExactReal result;
  result.mutable_rational() = lhs.rational() * rhs.rational();
  SymSignature sig = lhs.signature();
  sig.factors.insert(sig.factors.end(), rhs.signature().factors.begin(), rhs.signature().factors.end());
  normalize_signature(sig);
  result.set_symbolic(std::move(sig));
  canonicalize(result);
  return result;
}

inline ExactReal operator/(const ExactReal& lhs, const ExactReal& rhs) {
  ensure_no_numeric(lhs);
  ensure_no_numeric(rhs);
  if (rhs.signature().factors.empty() && rhs.rational() == Rational{0}) {
    throw std::domain_error("division by zero");
  }
  ExactReal result;
  result.mutable_rational() = lhs.rational() / rhs.rational();
  SymSignature sig = lhs.signature();
  for (const auto& factor : rhs.signature().factors) {
    sig.factors.emplace_back(factor.atom, -factor.exponent);
  }
  normalize_signature(sig);
  result.set_symbolic(std::move(sig));
  canonicalize(result);
  return result;
}

} // namespace mx::exact

