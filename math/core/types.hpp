#pragma once

#include "bignum.hpp"
#include "complex.hpp"
#include "rational.hpp"

#include "../vector/vec.hpp"
#include "../vector/bvec.hpp"
#include "../matrix/mat.hpp"
#include "../geometry/quat.hpp"

#include <cstdint>

namespace mx {

template <int N> using bvec = vec<bool, N>;

template <int N> using ivec = vec<std::int32_t, N>;
template <int N> using i64vec = vec<std::int64_t, N>;
#if MX_HAS_INT128
using int128 = __int128_t;
using uint128 = __uint128_t;
template <int N> using i128vec = vec<int128, N>;
template <int N> using u128vec = vec<uint128, N>;
#endif

template <int N> using uvec = vec<std::uint32_t, N>;
template <int N> using u64vec = vec<std::uint64_t, N>;
template <int N> using fvec = vec<float, N>;
template <int N> using dvec = vec<double, N>;

template <int N> using pbvec_t = pbvec<N>;

template <class T> using vec2_t = vec<T, 2>;
template <class T> using vec3_t = vec<T, 3>;
template <class T> using vec4_t = vec<T, 4>;

template <class T> using mat2x2 = mat<T, 2, 2>;
template <class T> using mat3x3 = mat<T, 3, 3>;
template <class T> using mat4x4 = mat<T, 4, 4>;

using vec2 = vec<float, 2>;
using vec3 = vec<float, 3>;
using vec4 = vec<float, 4>;
using dvec2 = vec<double, 2>;
using dvec3 = vec<double, 3>;
using dvec4 = vec<double, 4>;
using ivec2 = vec<std::int32_t, 2>;
using ivec3 = vec<std::int32_t, 3>;
using ivec4 = vec<std::int32_t, 4>;
using uvec2 = vec<std::uint32_t, 2>;
using uvec3 = vec<std::uint32_t, 3>;
using uvec4 = vec<std::uint32_t, 4>;
using mat2 = mat<float, 2, 2>;
using mat3 = mat<float, 3, 3>;
using mat4 = mat<float, 4, 4>;
using dmat2 = mat<double, 2, 2>;
using dmat3 = mat<double, 3, 3>;
using dmat4 = mat<double, 4, 4>;
using quatf = quat<float>;
using quatd = quat<double>;

using Rational = mx::Rational;
using BigInt = mx::BigInt;

template <class T> using cvec2 = vec<complex<T>, 2>;
template <class T> using cvec3 = vec<complex<T>, 3>;
template <class T> using cvec4 = vec<complex<T>, 4>;

template <class T> using cmat2 = mat<complex<T>, 2, 2>;
template <class T> using cmat3 = mat<complex<T>, 3, 3>;
template <class T> using cmat4 = mat<complex<T>, 4, 4>;

using cvec2f = cvec2<float>;
using cvec3f = cvec3<float>;
using cvec4f = cvec4<float>;
using cmat2f = cmat2<float>;
using cmat3f = cmat3<float>;
using cmat4f = cmat4<float>;

using cvec2d = cvec2<double>;
using cvec3d = cvec3<double>;
using cvec4d = cvec4<double>;
using cmat2d = cmat2<double>;
using cmat3d = cmat3<double>;
using cmat4d = cmat4<double>;

using BigComplexDefault = complex<BigFloatDefault>;

} // namespace mx
