#pragma once

#include "../base/simplex.hpp"
#include "../../vector/vec.hpp"

#include <cmath>

namespace mx::noise::periodic {

inline float wrap_component(float value, int period) noexcept {
  if (period <= 0) return value;
  float periodF = static_cast<float>(period);
  float wrapped = std::fmod(value, periodF);
  return (wrapped < 0.0f) ? wrapped + periodF : wrapped;
}

inline float simplex_periodic(const vec<float,2>& p, const vec<int,2>& period,
                              std::uint32_t seed = 0x932fc6ebu) noexcept {
  vec<float,2> wrapped{
    wrap_component(p.x, period.x),
    wrap_component(p.y, period.y)
  };
  return base::simplex(wrapped, seed);
}

inline float simplex_periodic(const vec<float,3>& p, const vec<int,3>& period,
                              std::uint32_t seed = 0x932fc6ebu) noexcept {
  vec<float,3> wrapped{
    wrap_component(p.x, period.x),
    wrap_component(p.y, period.y),
    wrap_component(p.z, period.z)
  };
  return base::simplex(wrapped, seed);
}

} // namespace mx::noise::periodic

