#pragma once

#include <boost/multiprecision/fwd.hpp>
#include <boost/multiprecision/number.hpp>

#include "bignum.hpp"

#include <string_view>

namespace mx {

using Rational = boost::multiprecision::cpp_rational;

inline Rational make_rational(const BigInt& numerator, const BigInt& denominator) {
  return Rational(numerator, denominator);
}

inline BigInt numerator(const Rational& r) {
  return boost::multiprecision::numerator(r);
}

inline BigInt denominator(const Rational& r) {
  return boost::multiprecision::denominator(r);
}

template <unsigned Digits10 = 100>
inline BigFloat<Digits10> to_bigfloat(const Rational& r) {
  return static_cast<BigFloat<Digits10>>(r);
}

inline Rational rational_from_string(std::string_view text) {
  return Rational(text.data());
}

inline std::string to_string(const Rational& r) {
  return r.str();
}

} // namespace mx
