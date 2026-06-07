#pragma once

#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"
#include "../../util/hash/pcg.hpp"

#include <cmath>

namespace mx::noise::base {

namespace opensimplex2_support {
static constexpr float N2 = 0.05481866495625118f;
static constexpr float N3 = 0.2781926117527186f;

inline std::uint32_t perm(std::uint32_t seed, int x, int y, int z = 0) noexcept {
  return hash::hash3(seed ^ static_cast<std::uint32_t>(x),
                     static_cast<std::uint32_t>(y) * 0x27d4eb2d,
                     static_cast<std::uint32_t>(z) * 0x165667b1);
}

inline float gradDot(std::uint32_t h, float x, float y) noexcept {
  static const vec<float,2> gradTable[8] = {
    { 0.130526f, 0.991445f}, { 0.382684f, 0.923880f}, { 0.608761f, 0.793353f},
    { 0.793353f, 0.608761f}, { 0.923880f, 0.382684f}, { 0.991445f, 0.130526f},
    { 0.923880f,-0.382684f}, { 0.793353f,-0.608761f}
  };
  const vec<float,2>& g = gradTable[h & 7u];
  return x * g.x + y * g.y;
}

inline float gradDot(std::uint32_t h, float x, float y, float z) noexcept {
  static const vec<float,3> gradTable[16] = {
    { 0.4099f, 0.4099f, 0.8165f}, { 0.4099f, 0.4099f,-0.8165f},
    { 0.4099f,-0.4099f, 0.8165f}, { 0.4099f,-0.4099f,-0.8165f},
    {-0.4099f, 0.4099f, 0.8165f}, {-0.4099f, 0.4099f,-0.8165f},
    {-0.4099f,-0.4099f, 0.8165f}, {-0.4099f,-0.4099f,-0.8165f},
    { 0.8165f, 0.4099f, 0.4099f}, { 0.8165f, 0.4099f,-0.4099f},
    { 0.8165f,-0.4099f, 0.4099f}, { 0.8165f,-0.4099f,-0.4099f},
    {-0.8165f, 0.4099f, 0.4099f}, {-0.8165f, 0.4099f,-0.4099f},
    {-0.8165f,-0.4099f, 0.4099f}, {-0.8165f,-0.4099f,-0.4099f}
  };
  const vec<float,3>& g = gradTable[h & 15u];
  return x * g.x + y * g.y + z * g.z;
}

} // namespace opensimplex2_support

inline float openSimplex2(const vec<float,2>& p, std::uint32_t seed = 0x8f8e4d2cu) noexcept {
  const float SQRT3 = 1.7320508075688772f;
  float stretch = (p.x + p.y) * (SQRT3 - 1.0f) * 0.5f;
  float xs = p.x + stretch;
  float ys = p.y + stretch;

  int xsb = static_cast<int>(std::floor(xs));
  int ysb = static_cast<int>(std::floor(ys));
  float xsi = xs - static_cast<float>(xsb);
  float ysi = ys - static_cast<float>(ysb);

  float a0 = 0.5f - xsi * xsi - ysi * ysi;
  float value = 0.0f;

  auto contribute = [&](int dxr, int dyr, float xins, float yins) {
    float t = a0 + -2.0f * (xins * dxr + yins * dyr) + (dxr*dxr + dyr*dyr);
    if (t <= 0.0f) return 0.0f;
    std::uint32_t hash = opensimplex2_support::perm(seed, xsb + dxr, ysb + dyr);
    float grad = opensimplex2_support::gradDot(hash, xins - dxr, yins - dyr);
    t *= t;
    return t * t * grad;
  };

  value += contribute(0, 0, xsi, ysi);
  value += contribute(1, 0, xsi - 1.0f, ysi);
  value += contribute(0, 1, xsi, ysi - 1.0f);
  value += contribute(1, 1, xsi - 1.0f, ysi - 1.0f);

  return value * opensimplex2_support::N2;
}

inline float openSimplex2(const vec<float,3>& p, std::uint32_t seed = 0x8f8e4d2cu) noexcept {
  const float R = 1.0f / 6.0f;
  float stretch = (p.x + p.y + p.z) * R;
  float xs = p.x + stretch;
  float ys = p.y + stretch;
  float zs = p.z + stretch;

  int xsb = static_cast<int>(std::floor(xs));
  int ysb = static_cast<int>(std::floor(ys));
  int zsb = static_cast<int>(std::floor(zs));
  float xsi = xs - static_cast<float>(xsb);
  float ysi = ys - static_cast<float>(ysb);
  float zsi = zs - static_cast<float>(zsb);

  float value = 0.0f;
  auto contribute = [&](int dxr, int dyr, int dzr, float dx, float dy, float dz) {
    float attn = 0.6f - dx*dx - dy*dy - dz*dz;
    if (attn <= 0.0f) return 0.0f;
    std::uint32_t hash = opensimplex2_support::perm(seed, xsb + dxr, ysb + dyr, zsb + dzr);
    float grad = opensimplex2_support::gradDot(hash, dx, dy, dz);
    attn *= attn;
    return attn * attn * grad;
  };

  value += contribute(0,0,0, xsi, ysi, zsi);
  value += contribute(1,0,0, xsi-1, ysi, zsi);
  value += contribute(0,1,0, xsi, ysi-1, zsi);
  value += contribute(0,0,1, xsi, ysi, zsi-1);
  value += contribute(1,1,0, xsi-1, ysi-1, zsi);
  value += contribute(1,0,1, xsi-1, ysi, zsi-1);
  value += contribute(0,1,1, xsi, ysi-1, zsi-1);
  value += contribute(1,1,1, xsi-1, ysi-1, zsi-1);

  return value * opensimplex2_support::N3;
}

} // namespace mx::noise::base
