#pragma once

#include "../../util/hash/pcg.hpp"
#include "../../vector/vec.hpp"
#include "../../vector/vec_ops.hpp"

namespace mx::noise::base {

namespace value_support {
inline float lattice(std::uint32_t seed, int x, int y, int z = 0) noexcept {
  return hash::toUnitFloat(hash::hash3(seed ^ static_cast<std::uint32_t>(x),
                                       static_cast<std::uint32_t>(y),
                                       static_cast<std::uint32_t>(z)));
}

inline float fade(float t) noexcept {
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
} // namespace value_support

inline float value(const vec<float,2>& p, std::uint32_t seed = 0x12345678u) noexcept {
  int xi = static_cast<int>(std::floor(p.x));
  int yi = static_cast<int>(std::floor(p.y));
  float xf = p.x - static_cast<float>(xi);
  float yf = p.y - static_cast<float>(yi);

  float u = value_support::fade(xf);
  float v = value_support::fade(yf);

  float n00 = value_support::lattice(seed, xi,   yi  );
  float n10 = value_support::lattice(seed, xi+1, yi  );
  float n01 = value_support::lattice(seed, xi,   yi+1);
  float n11 = value_support::lattice(seed, xi+1, yi+1);

  float nx0 = mx::mix(n00, n10, u);
  float nx1 = mx::mix(n01, n11, u);
  return mx::mix(nx0, nx1, v);
}

inline float value(const vec<float,3>& p, std::uint32_t seed = 0x12345678u) noexcept {
  int xi = static_cast<int>(std::floor(p.x));
  int yi = static_cast<int>(std::floor(p.y));
  int zi = static_cast<int>(std::floor(p.z));
  float xf = p.x - static_cast<float>(xi);
  float yf = p.y - static_cast<float>(yi);
  float zf = p.z - static_cast<float>(zi);

  float u = value_support::fade(xf);
  float v = value_support::fade(yf);
  float w = value_support::fade(zf);

  float n000 = value_support::lattice(seed, xi,   yi,   zi  );
  float n100 = value_support::lattice(seed, xi+1, yi,   zi  );
  float n010 = value_support::lattice(seed, xi,   yi+1, zi  );
  float n110 = value_support::lattice(seed, xi+1, yi+1, zi  );
  float n001 = value_support::lattice(seed, xi,   yi,   zi+1);
  float n101 = value_support::lattice(seed, xi+1, yi,   zi+1);
  float n011 = value_support::lattice(seed, xi,   yi+1, zi+1);
  float n111 = value_support::lattice(seed, xi+1, yi+1, zi+1);

  float nx00 = mx::mix(n000, n100, u);
  float nx10 = mx::mix(n010, n110, u);
  float nx01 = mx::mix(n001, n101, u);
  float nx11 = mx::mix(n011, n111, u);

  float nxy0 = mx::mix(nx00, nx10, v);
  float nxy1 = mx::mix(nx01, nx11, v);
  return mx::mix(nxy0, nxy1, w);
}

} // namespace mx::noise::base
