#pragma once

#include <concepts>
#include <limits>
#include <type_traits>

#include "bignum.hpp"
#include "rational.hpp"

namespace mx {

template <class T>
struct remove_cvref {
  using type = std::remove_cv_t<std::remove_reference_t<T>>;
};

template <class T>
using remove_cvref_t = typename remove_cvref<T>::type;

template <class T>
inline constexpr bool is_scalar_v =
  std::is_arithmetic_v<remove_cvref_t<T>> ||
  std::is_same_v<remove_cvref_t<T>, BigInt> ||
  std::is_same_v<remove_cvref_t<T>, BigFloatDefault> ||
  std::is_same_v<remove_cvref_t<T>, Rational>;

template <class T>
inline constexpr bool is_floating_scalar_v =
  std::is_floating_point_v<remove_cvref_t<T>> ||
  std::is_same_v<remove_cvref_t<T>, BigFloatDefault>;

template <class T>
inline constexpr bool is_signed_scalar_v =
  std::is_signed_v<remove_cvref_t<T>> ||
  std::is_same_v<remove_cvref_t<T>, BigInt> ||
  std::is_same_v<remove_cvref_t<T>, BigFloatDefault> ||
  std::is_same_v<remove_cvref_t<T>, Rational>;

template <class T>
concept MXScalar = is_scalar_v<T>;

template <class T>
concept MXFloatingScalar = is_floating_scalar_v<T>;

template <class T>
concept MXSignedScalar = is_signed_scalar_v<T>;

template <class V>
concept MXVecLike =
  requires {
    typename V::scalar;
    { V::count } -> std::convertible_to<int>;
  };

template <class M>
concept MXMatLike =
  requires {
    typename M::scalar;
    { M::rows } -> std::convertible_to<int>;
    { M::cols } -> std::convertible_to<int>;
  };

template <class Q>
concept MXQuatLike =
  requires {
    typename Q::scalar;
    { Q::count } -> std::convertible_to<int>;
  } && (Q::count == 4);

template <class To, class From>
concept VecAssignable =
  MXVecLike<To> && MXVecLike<From> &&
  std::same_as<typename To::scalar, typename From::scalar> &&
  (To::count == From::count);

template <class To, class From>
concept MatAssignable =
  MXMatLike<To> && MXMatLike<From> &&
  std::same_as<typename To::scalar, typename From::scalar> &&
  (To::rows == From::rows) && (To::cols == From::cols);

template <class To, class From>
concept QuatAssignable =
  MXQuatLike<To> && MXQuatLike<From> &&
  std::same_as<typename To::scalar, typename From::scalar>;

template <class To, class From>
concept SwizzleAssignable =
  MXVecLike<To> && MXVecLike<From> &&
  std::same_as<typename To::scalar, typename From::scalar> &&
  (To::count == From::count);

template <class L, class R>
concept MatMulCompatible =
  MXMatLike<L> && MXMatLike<R> &&
  std::same_as<typename L::scalar, typename R::scalar> &&
  (L::cols == R::rows);

template <class M, class V>
concept MatVecMulCompatible =
  MXMatLike<M> && MXVecLike<V> &&
  std::same_as<typename M::scalar, typename V::scalar> &&
  (M::cols == V::count);

template <class V, class M>
concept VecMatMulCompatible =
  MXVecLike<V> && MXMatLike<M> &&
  std::same_as<typename V::scalar, typename M::scalar> &&
  (V::count == M::rows);

template <class Q1, class Q2>
concept QuatMulCompatible =
  MXQuatLike<Q1> && MXQuatLike<Q2> &&
  std::same_as<typename Q1::scalar, typename Q2::scalar>;

} // namespace mx
