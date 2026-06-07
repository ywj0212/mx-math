#pragma once

#include "../matrix/mat.hpp"
#include "../vector/vec.hpp"
#include "../vector/vec_ops.hpp"
#include "../vector/functions.hpp"

#include <algorithm>
#include <cmath>

namespace mx {

template <class T, int N>
  requires MXScalar<T>
inline vec<T, N> faceforward(const vec<T, N>& normal,
                             const vec<T, N>& incident,
                             const vec<T, N>& reference) noexcept {
  return (dot(reference, incident) < T{0}) ? normal : -normal;
}

template <class T, int N>
  requires MXScalar<T>
inline vec<T, N> reflect(const vec<T, N>& incident,
                         const vec<T, N>& normal) noexcept {
  return incident - T{2} * dot(normal, incident) * normal;
}

template <class T, int N>
  requires MXFloatingScalar<T>
inline vec<T, N> refract(const vec<T, N>& incident,
                         const vec<T, N>& normal,
                         T eta) noexcept {
  T cosI = std::clamp(-dot(normal, incident), T{-1}, T{1});
  T sinT2 = eta * eta * (T{1} - cosI * cosI);
  if (sinT2 > T{1}) {
    return vec<T, N>{};
  }
  T cosT = std::sqrt(T{1} - sinT2);
  return eta * incident + (eta * cosI - cosT) * normal;
}

template <class T, int N>
  requires MXScalar<T>
inline vec<T, N> project(const vec<T, N>& v, const vec<T, N>& onto) noexcept {
  T denom = dot(onto, onto);
  if (denom == T{}) return vec<T, N>{};
  return dot(v, onto) / denom * onto;
}

template <class T, int N>
  requires MXScalar<T>
inline vec<T, N> unproject(const vec<T, N>& v, const vec<T, N>& onto) noexcept {
  return v - project(v, onto);
}

template <class T>
  requires MXScalar<T>
inline mat<T,3,3> orthoNormalize(const vec<T,3>& u_in,
                                 const vec<T,3>& v_in) noexcept {
  vec<T,3> u = normalize(u_in);
  vec<T,3> v = normalize(v_in - dot(v_in, u) * u);
  vec<T,3> w = normalize(cross(u, v));

  mat<T,3,3> M{};
  M(0,0)=u.x; M(1,0)=u.y; M(2,0)=u.z;
  M(0,1)=v.x; M(1,1)=v.y; M(2,1)=v.z;
  M(0,2)=w.x; M(1,2)=w.y; M(2,2)=w.z;
  return M;
}

template <class T>
  requires MXScalar<T>
inline mat<T,3,3> orthoNormalize(const vec<T,3>& u_in,
                                 const vec<T,3>& v_in,
                                 const vec<T,3>& w_in) noexcept {
  vec<T,3> u = normalize(u_in);
  vec<T,3> v = normalize(v_in - dot(v_in, u) * u);
  vec<T,3> w = normalize(w_in - dot(w_in, u) * u - dot(w_in, v) * v);

  mat<T,3,3> M{};
  M(0,0)=u.x; M(1,0)=u.y; M(2,0)=u.z;
  M(0,1)=v.x; M(1,1)=v.y; M(2,1)=v.z;
  M(0,2)=w.x; M(1,2)=w.y; M(2,2)=w.z;
  return M;
}

} // namespace mx
