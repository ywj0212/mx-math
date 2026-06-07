#pragma once

#include "../core/config.hpp"
#include "../matrix/mat.hpp"
#include "../vector/vec_ops.hpp"
#include "quat.hpp"
#include "../vector/vec.hpp"

#include <cmath>

namespace mx {

template <class T>
mat<T, 4, 4> translate(const vec<T, 3>& v) noexcept {
  mat<T, 4, 4> result = mat<T, 4, 4>::identity();
  result(0, 3) = v.x;
  result(1, 3) = v.y;
  result(2, 3) = v.z;
  return result;
}

template <class T>
mat<T, 4, 4> scale(const vec<T, 3>& s) noexcept {
  mat<T, 4, 4> result = mat<T, 4, 4>::identity();
  result(0, 0) = s.x;
  result(1, 1) = s.y;
  result(2, 2) = s.z;
  return result;
}

template <class T>
mat<T, 4, 4> rotate(const quat<T>& q) noexcept {
  mat<T, 4, 4> result = mat<T, 4, 4>::identity();
  auto rot = q.to_mat3();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      result(r, c) = rot(r, c);
    }
  }
  return result;
}

template <class T>
mat<T, 4, 4> perspective(T fovy, T aspect, T zNear, T zFar) noexcept {
  T f = T{1} / std::tan(fovy / T{2});
  mat<T, 4, 4> result{};
  result(0, 0) = f / aspect;
  result(1, 1) = f;
  if (std::isinf(zFar)) {
    result(2, 2) = -T{1};
    result(2, 3) = -T{2} * zNear;
  } else {
#if MX_CLIP_D3D
    result(2, 2) = zFar / (zFar - zNear);
    result(2, 3) = -zNear * zFar / (zFar - zNear);
#else
    result(2, 2) = (zFar + zNear) / (zNear - zFar);
    result(2, 3) = (T{2} * zFar * zNear) / (zNear - zFar);
#endif
  }
  result(3, 2) = -T{1};
  return result;
}

template <class T>
mat<T, 4, 4> ortho(T left, T right, T bottom, T top, T zNear, T zFar) noexcept {
  mat<T, 4, 4> result = mat<T, 4, 4>::identity();
  result(0, 0) = T{2} / (right - left);
  result(1, 1) = T{2} / (top - bottom);
#if MX_CLIP_D3D
  result(2, 2) = T{1} / (zFar - zNear);
  result(2, 3) = -zNear / (zFar - zNear);
#else
  result(2, 2) = T{-2} / (zFar - zNear);
  result(2, 3) = -(zFar + zNear) / (zFar - zNear);
#endif
  result(0, 3) = -(right + left) / (right - left);
  result(1, 3) = -(top + bottom) / (top - bottom);
  return result;
}

template <class T>
mat<T, 4, 4> lookAt(const vec<T, 3>& eye, const vec<T, 3>& center, const vec<T, 3>& up) noexcept {
  vec<T, 3> f = normalize(center - eye);
  vec<T, 3> s = normalize(cross(f, up));
  vec<T, 3> u = cross(s, f);

  mat<T, 4, 4> result = mat<T, 4, 4>::identity();
  result(0, 0) = s.x;
  result(1, 0) = s.y;
  result(2, 0) = s.z;
  result(0, 1) = u.x;
  result(1, 1) = u.y;
  result(2, 1) = u.z;
  result(0, 2) = -f.x;
  result(1, 2) = -f.y;
  result(2, 2) = -f.z;
  result(0, 3) = -dot(s, eye);
  result(1, 3) = -dot(u, eye);
  result(2, 3) = dot(f, eye);
  return result;
}

template <class T>
vec<T, 3> project(const vec<T, 3>& world, const mat<T, 4, 4>& view, const mat<T, 4, 4>& proj,
                  const vec<T, 4>& viewport) noexcept {
  vec<T, 4> clip = proj * (view * vec<T, 4>{world.x, world.y, world.z, T{1}});
  vec<T, 3> ndc{clip.x / clip.w, clip.y / clip.w, clip.z / clip.w};
  return vec<T, 3>{
      (ndc.x * T{0.5} + T{0.5}) * viewport.z + viewport.x,
      (ndc.y * T{0.5} + T{0.5}) * viewport.w + viewport.y,
      ndc.z};
}

template <class T>
vec<T, 3> unproject(const vec<T, 3>& screen, const mat<T, 4, 4>& view, const mat<T, 4, 4>& proj,
                    const vec<T, 4>& viewport) noexcept {
  mat<T, 4, 4> inv = inverse(proj * view).value_or(mat<T, 4, 4>::identity());
  vec<T, 4> ndc{(screen.x - viewport.x) / viewport.z * T{2} - T{1},
                (screen.y - viewport.y) / viewport.w * T{2} - T{1},
                screen.z,
                T{1}};
  vec<T, 4> world = inv * ndc;
  return vec<T, 3>{world.x / world.w, world.y / world.w, world.z / world.w};
}

template <class T>
mat<T, 3, 3> normal_matrix(const mat<T, 4, 4>& model) noexcept {
  mat<T, 3, 3> upper{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      upper(r, c) = model(r, c);
    }
  }
  auto inv = inverse(upper);
  if (!inv) {
    return mat<T, 3, 3>{};
  }
  return transpose(inv.value());
}

} // namespace mx
