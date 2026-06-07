#pragma once

#include <boost/multiprecision/cpp_dec_float.hpp>
#include <boost/multiprecision/cpp_int.hpp>

#include <complex>
#include <string>

namespace mx {

using BigInt = boost::multiprecision::cpp_int;

template <unsigned Digits10 = 100>
using BigFloat = boost::multiprecision::number<boost::multiprecision::cpp_dec_float<Digits10>>;

using BigFloatDefault = BigFloat<100>;

template <unsigned Digits10 = 100>
using BigComplex = std::complex<BigFloat<Digits10>>;

inline BigInt abs(const BigInt& v) {
  return boost::multiprecision::abs(v);
}

template <unsigned Digits10>
inline BigFloat<Digits10> abs(const BigFloat<Digits10>& v) {
  return boost::multiprecision::abs(v);
}

template <unsigned Digits10>
inline BigFloat<Digits10> floor(const BigFloat<Digits10>& v) {
  return boost::multiprecision::floor(v);
}

template <unsigned Digits10>
inline BigFloat<Digits10> ceil(const BigFloat<Digits10>& v) {
  return boost::multiprecision::ceil(v);
}

template <unsigned Digits10>
inline BigFloat<Digits10> fmod(const BigFloat<Digits10>& a, const BigFloat<Digits10>& b) {
  return boost::multiprecision::fmod(a, b);
}

inline BigInt mod(const BigInt& a, const BigInt& b) {
  return a % b;
}

template <unsigned Digits10>
inline int signum(const BigFloat<Digits10>& v) {
  if (v == 0) return 0;
  return v > 0 ? 1 : -1;
}

inline int signum(const BigInt& v) {
  if (v == 0) return 0;
  return v > 0 ? 1 : -1;
}

inline std::string to_string(const BigInt& value) {
  return value.str();
}

template <unsigned Digits10>
inline std::string to_string(const BigFloat<Digits10>& value, int digits) {
  return value.str(digits, std::ios_base::fmtflags(0));
}

template <unsigned Digits10>
inline BigFloat<Digits10> pow(const BigFloat<Digits10>& base, const BigFloat<Digits10>& exp) {
  return boost::multiprecision::pow(base, exp);
}

template <unsigned Digits10>
inline BigFloat<Digits10> pow(const BigFloat<Digits10>& base, int exp) {
  return boost::multiprecision::pow(base, exp);
}

} // namespace mx
