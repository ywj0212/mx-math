#pragma once

#include <cstdint>

namespace mx::hash {

struct PCG {
  std::uint64_t state = 0x853c49e6748fea9bull;
  std::uint64_t inc   = 0xda3e39cb94b95bdbull;

  PCG() = default;
  explicit PCG(std::uint64_t seed, std::uint64_t seq = 1) {
    state = 0;
    inc = (seq << 1) | 1;
    step();
    state += seed;
    step();
  }

  std::uint32_t step() noexcept {
    std::uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ull + inc;
    std::uint32_t xorshifted = static_cast<std::uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
    std::uint32_t rot = static_cast<std::uint32_t>(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
  }
};

inline std::uint32_t hash(std::uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

inline std::uint32_t hash3(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
  std::uint32_t h = hash(x);
  h = hash(h ^ hash(y));
  h = hash(h ^ hash(z));
  return h;
}

inline float toUnitFloat(std::uint32_t h) noexcept {
  return static_cast<float>(h) / static_cast<float>(0xffffffffu);
}

} // namespace mx::hash
