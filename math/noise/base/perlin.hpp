#pragma once

#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"
#include "../../vector/functions.hpp"
#include "../../util/hash/pcg.hpp"
#include "../../diff/gradient.hpp"

#include <cmath>

#include <array>

namespace mx::noise::base {

namespace perlin_support {
static constexpr std::array<vec<float,3>, 12> grad3 = {
  vec<float,3>{1,1,0}, vec<float,3>{-1,1,0}, vec<float,3>{1,-1,0}, vec<float,3>{-1,-1,0},
  vec<float,3>{1,0,1}, vec<float,3>{-1,0,1}, vec<float,3>{1,0,-1}, vec<float,3>{-1,0,-1},
  vec<float,3>{0,1,1}, vec<float,3>{0,-1,1}, vec<float,3>{0,1,-1}, vec<float,3>{0,-1,-1}
};

inline float fade(float t) noexcept {
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float grad(std::uint32_t hash, float x, float y, float z = 0.0f) noexcept {
  std::uint32_t h = hash & 15u;
  float u = h < 8 ? x : y;
  float v = h < 4 ? y : (h == 12u || h == 14u ? x : z);
  return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}

inline std::uint32_t perm(std::uint32_t hashSeed, int x, int y, int z) noexcept {
  return hash::hash3(static_cast<std::uint32_t>(x) ^ hashSeed,
                     static_cast<std::uint32_t>(y) * 0x27d4eb2d,
                     static_cast<std::uint32_t>(z) * 0x165667b1);
}

} // namespace perlin_support

inline float perlin(const vec<float,2>& p, std::uint32_t seed = 0x243f6a88u) noexcept {
  int xi = static_cast<int>(std::floor(p.x)) & 255;
  int yi = static_cast<int>(std::floor(p.y)) & 255;
  float xf = p.x - std::floor(p.x);
  float yf = p.y - std::floor(p.y);

  float u = perlin_support::fade(xf);
  float v = perlin_support::fade(yf);

  auto perm = [&](int x, int y) {
    return perlin_support::perm(seed, x & 255, y & 255, 0);
  };

  float n00 = perlin_support::grad(perm(xi, yi),        xf,     yf    );
  float n10 = perlin_support::grad(perm(xi + 1, yi),    xf - 1, yf    );
  float n01 = perlin_support::grad(perm(xi, yi + 1),    xf,     yf - 1);
  float n11 = perlin_support::grad(perm(xi + 1, yi + 1),xf - 1, yf - 1);

  float nx0 = mx::mix(n00, n10, u);
  float nx1 = mx::mix(n01, n11, u);
  return mx::mix(nx0, nx1, v);
}

inline float perlin(const vec<float,3>& p, std::uint32_t seed = 0x243f6a88u) noexcept {
  int xi = static_cast<int>(std::floor(p.x)) & 255;
  int yi = static_cast<int>(std::floor(p.y)) & 255;
  int zi = static_cast<int>(std::floor(p.z)) & 255;
  float xf = p.x - std::floor(p.x);
  float yf = p.y - std::floor(p.y);
  float zf = p.z - std::floor(p.z);

  float u = perlin_support::fade(xf);
  float v = perlin_support::fade(yf);
  float w = perlin_support::fade(zf);

  auto perm = [&](int x, int y, int z) {
    return perlin_support::perm(seed, x & 255, y & 255, z & 255);
  };

  float n000 = perlin_support::grad(perm(xi,     yi,     zi    ), xf,     yf,     zf    );
  float n100 = perlin_support::grad(perm(xi + 1, yi,     zi    ), xf - 1, yf,     zf    );
  float n010 = perlin_support::grad(perm(xi,     yi + 1, zi    ), xf,     yf - 1, zf    );
  float n110 = perlin_support::grad(perm(xi + 1, yi + 1, zi    ), xf - 1, yf - 1, zf    );
  float n001 = perlin_support::grad(perm(xi,     yi,     zi + 1), xf,     yf,     zf - 1);
  float n101 = perlin_support::grad(perm(xi + 1, yi,     zi + 1), xf - 1, yf,     zf - 1);
  float n011 = perlin_support::grad(perm(xi,     yi + 1, zi + 1), xf,     yf - 1, zf - 1);
  float n111 = perlin_support::grad(perm(xi + 1, yi + 1, zi + 1), xf - 1, yf - 1, zf - 1);

  float nx00 = mx::mix(n000, n100, u);
  float nx10 = mx::mix(n010, n110, u);
  float nx01 = mx::mix(n001, n101, u);
  float nx11 = mx::mix(n011, n111, u);
  float nxy0 = mx::mix(nx00, nx10, v);
  float nxy1 = mx::mix(nx01, nx11, v);
  return mx::mix(nxy0, nxy1, w);
}

inline diff::Sample<2> perlinD(const vec<float,2>& p, std::uint32_t seed = 0x243f6a88u) noexcept {
  int xi = static_cast<int>(std::floor(p.x)) & 255;
  int yi = static_cast<int>(std::floor(p.y)) & 255;
  float xf = p.x - std::floor(p.x);
  float yf = p.y - std::floor(p.y);

  float u = perlin_support::fade(xf);
  float v = perlin_support::fade(yf);
  float du = 30.0f * xf * xf * (xf * (xf - 2.0f) + 1.0f);
  float dv = 30.0f * yf * yf * (yf * (yf - 2.0f) + 1.0f);

  auto perm = [&](int x, int y) {
    return perlin_support::perm(seed, x & 255, y & 255, 0);
  };

  float g00 = perlin_support::grad(perm(xi, yi),        xf,     yf    );
  float g10 = perlin_support::grad(perm(xi + 1, yi),    xf - 1, yf    );
  float g01 = perlin_support::grad(perm(xi, yi + 1),    xf,     yf - 1);
  float g11 = perlin_support::grad(perm(xi + 1, yi + 1),xf - 1, yf - 1);

  float nx0 = mx::mix(g00, g10, u);
  float nx1 = mx::mix(g01, g11, u);
  float value = mx::mix(nx0, nx1, v);

  float dnx0 = g10 - g00;
  float dnx1 = g11 - g01;

  float dv_dx = dnx0 * u + nx0 * du;
  float dv_dy = mx::mix(g01 - g00, g11 - g10, u) + (nx1 - nx0) * dv;

  diff::Sample<2> sample{};
  sample.value = value;
  sample.gradient = vec<float,2>{dv_dx, dv_dy};
  return sample;
}

inline diff::Sample<3> perlinD(const vec<float,3>& p, std::uint32_t seed = 0x243f6a88u) noexcept {
  int xi = static_cast<int>(std::floor(p.x)) & 255;
  int yi = static_cast<int>(std::floor(p.y)) & 255;
  int zi = static_cast<int>(std::floor(p.z)) & 255;
  float xf = p.x - std::floor(p.x);
  float yf = p.y - std::floor(p.y);
  float zf = p.z - std::floor(p.z);

  float u = perlin_support::fade(xf);
  float v = perlin_support::fade(yf);
  float w = perlin_support::fade(zf);
  float du = 30.0f * xf * xf * (xf * (xf - 2.0f) + 1.0f);
  float dv = 30.0f * yf * yf * (yf * (yf - 2.0f) + 1.0f);
  float dw = 30.0f * zf * zf * (zf * (zf - 2.0f) + 1.0f);

  auto perm = [&](int x, int y, int z) {
    return perlin_support::perm(seed, x & 255, y & 255, z & 255);
  };

  float g000 = perlin_support::grad(perm(xi, yi, zi), xf, yf, zf);
  float g100 = perlin_support::grad(perm(xi+1, yi, zi), xf-1, yf, zf);
  float g010 = perlin_support::grad(perm(xi, yi+1, zi), xf, yf-1, zf);
  float g110 = perlin_support::grad(perm(xi+1, yi+1, zi), xf-1, yf-1, zf);
  float g001 = perlin_support::grad(perm(xi, yi, zi+1), xf, yf, zf-1);
  float g101 = perlin_support::grad(perm(xi+1, yi, zi+1), xf-1, yf, zf-1);
  float g011 = perlin_support::grad(perm(xi, yi+1, zi+1), xf, yf-1, zf-1);
  float g111 = perlin_support::grad(perm(xi+1, yi+1, zi+1), xf-1, yf-1, zf-1);

  float nx00 = mx::mix(g000, g100, u);
  float nx10 = mx::mix(g010, g110, u);
  float nx01 = mx::mix(g001, g101, u);
  float nx11 = mx::mix(g011, g111, u);
  float nxy0 = mx::mix(nx00, nx10, v);
  float nxy1 = mx::mix(nx01, nx11, v);
  float value = mx::mix(nxy0, nxy1, w);

  vec<float,3> grad{};
  grad.x = mx::mix(mx::mix(g100 - g000, g110 - g010, v),
                   mx::mix(g101 - g001, g111 - g011, v), w) +
           du * mx::mix(mx::mix(g100, g110, v),
                        mx::mix(g101, g111, v), w);

  grad.y = mx::mix(mx::mix(g010 - g000, g110 - g100, u),
                   mx::mix(g011 - g001, g111 - g101, u), w) +
           dv * mx::mix(mx::mix(g010, g110, u),
                        mx::mix(g011, g111, u), w);

  grad.z = mx::mix(mx::mix(g001 - g000, g101 - g100, u),
                   mx::mix(g011 - g010, g111 - g110, u), v) +
           dw * mx::mix(mx::mix(g001, g101, u),
                        mx::mix(g011, g111, u), v);

  diff::Sample<3> sample{};
  sample.value = value;
  sample.gradient = grad;
  return sample;
}

} // namespace mx::noise::base
