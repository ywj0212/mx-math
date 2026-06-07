#pragma once

#include "../geometry/quat.hpp"
#include "../matrix/mat.hpp"
#include "../vector/vec.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace mx {

enum class rounding_policy {
  toward_zero,
  down,
  up,
  nearest_even
};

enum class overflow_policy {
  saturate,
  wrap,
  raise
};

namespace vector {

template <class T>
constexpr T clamp_to_range(long double value) noexcept {
  if (value > static_cast<long double>(std::numeric_limits<T>::max())) {
    return std::numeric_limits<T>::max();
  }
  if (value < static_cast<long double>(std::numeric_limits<T>::lowest())) {
    return std::numeric_limits<T>::lowest();
  }
  return static_cast<T>(value);
}

inline long double apply_rounding(long double value, rounding_policy rp) noexcept {
  switch (rp) {
    case rounding_policy::toward_zero:
      return std::trunc(value);
    case rounding_policy::down:
      return std::floor(value);
    case rounding_policy::up:
      return std::ceil(value);
    case rounding_policy::nearest_even:
    default:
      return std::nearbyintl(value);
  }
}

template <class T>
constexpr T wrap_value(long double value) noexcept {
  long double range = static_cast<long double>(std::numeric_limits<T>::max()) -
                      static_cast<long double>(std::numeric_limits<T>::lowest()) + 1.0L;
  long double low = static_cast<long double>(std::numeric_limits<T>::lowest());
  long double offset = std::fmod(value - low, range);
  if (offset < 0) offset += range;
  return static_cast<T>(low + offset);
}

} // namespace vector

template <class To, class From>
constexpr To cast(From value,
                  rounding_policy rp = rounding_policy::nearest_even,
                  overflow_policy op = overflow_policy::saturate)
#if MX_NO_EXCEPTIONS
    noexcept
#endif
{
  if constexpr (std::is_same_v<To, From>) {
    return value;
  } else if constexpr (std::is_floating_point_v<From> && std::is_integral_v<To>) {
    long double rounded = vector::apply_rounding(static_cast<long double>(value), rp);
    long double minv = static_cast<long double>(std::numeric_limits<To>::lowest());
    long double maxv = static_cast<long double>(std::numeric_limits<To>::max());
    if (rounded < minv || rounded > maxv) {
      switch (op) {
        case overflow_policy::saturate:
          return vector::clamp_to_range<To>(rounded);
        case overflow_policy::wrap:
          return vector::wrap_value<To>(rounded);
        case overflow_policy::raise:
#if MX_NO_EXCEPTIONS
          return rounded < minv ? std::numeric_limits<To>::lowest()
                                : std::numeric_limits<To>::max();
#else
          throw std::overflow_error("mx::cast overflow");
#endif
      }
    }
    return static_cast<To>(rounded);
  } else if constexpr (std::is_integral_v<From> && std::is_floating_point_v<To>) {
    return static_cast<To>(value);
  } else if constexpr (std::is_integral_v<From> && std::is_integral_v<To>) {
    long double v = static_cast<long double>(value);
    long double minv = static_cast<long double>(std::numeric_limits<To>::lowest());
    long double maxv = static_cast<long double>(std::numeric_limits<To>::max());
    if (v < minv || v > maxv) {
      switch (op) {
        case overflow_policy::saturate:
          return vector::clamp_to_range<To>(v);
        case overflow_policy::wrap:
          return vector::wrap_value<To>(v);
        case overflow_policy::raise:
#if MX_NO_EXCEPTIONS
          return v < minv ? std::numeric_limits<To>::lowest()
                          : std::numeric_limits<To>::max();
#else
          throw std::overflow_error("mx::cast overflow");
#endif
      }
    }
    return static_cast<To>(value);
  } else {
    return static_cast<To>(value);
  }
}

template <class U, class T, int N>
constexpr vec<U, N> cast(const vec<T, N>& v,
                         rounding_policy rp = rounding_policy::nearest_even,
                         overflow_policy op = overflow_policy::saturate) {
  vec<U, N> result;
  for (int i = 0; i < N; ++i) {
    result[i] = cast<U>(v[i], rp, op);
  }
  return result;
}

template <class U, class T, int M, int N>
constexpr mat<U, M, N> cast(const mat<T, M, N>& m,
                            rounding_policy rp = rounding_policy::nearest_even,
                            overflow_policy op = overflow_policy::saturate) {
  mat<U, M, N> result;
  for (int c = 0; c < N; ++c) {
    for (int r = 0; r < M; ++r) {
      result(r, c) = cast<U>(m(r, c), rp, op);
    }
  }
  return result;
}

template <class U, class T>
constexpr quat<U> cast(const quat<T>& q,
                       rounding_policy rp = rounding_policy::nearest_even,
                       overflow_policy op = overflow_policy::saturate) {
  return quat<U>{cast<U>(q.w, rp, op), cast<U>(q.x, rp, op), cast<U>(q.y, rp, op), cast<U>(q.z, rp, op)};
}

} // namespace mx
