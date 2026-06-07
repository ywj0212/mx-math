#pragma once

#include <cstdint>

namespace mx {

inline std::uint32_t bitfieldExtract(std::uint32_t value, int offset, int bits) noexcept {
  if (bits <= 0 || offset >= 32) return 0;
  std::uint32_t mask = (bits >= 32) ? 0xffffffffu : ((1u << bits) - 1u);
  return (value >> offset) & mask;
}

inline std::int32_t bitfieldExtract(std::int32_t value, int offset, int bits) noexcept {
  if (bits <= 0 || offset >= 32) return 0;
  std::uint32_t mask = (bits >= 32) ? 0xffffffffu : ((1u << bits) - 1u);
  std::uint32_t shifted = (static_cast<std::uint32_t>(value) >> offset) & mask;
  if (bits < 32 && (shifted & (1u << (bits - 1u)))) {
    shifted |= (~mask);
  }
  return static_cast<std::int32_t>(shifted);
}

inline std::uint32_t bitfieldInsert(std::uint32_t base, std::uint32_t insert, int offset, int bits) noexcept {
  if (bits <= 0) return base;
  std::uint32_t mask = (bits >= 32) ? 0xffffffffu : ((1u << bits) - 1u);
  mask <<= offset;
  return (base & ~mask) | ((insert << offset) & mask);
}

inline std::int32_t bitfieldInsert(std::int32_t base, std::int32_t insert, int offset, int bits) noexcept {
  return static_cast<std::int32_t>(
    bitfieldInsert(static_cast<std::uint32_t>(base),
                   static_cast<std::uint32_t>(insert),
                   offset,
                   bits));
}

inline std::uint32_t bitfieldReverse(std::uint32_t value) noexcept {
  value = ((value & 0x55555555u) << 1) | ((value & 0xaaaaaaaau) >> 1);
  value = ((value & 0x33333333u) << 2) | ((value & 0xccccccccu) >> 2);
  value = ((value & 0x0f0f0f0fu) << 4) | ((value & 0xf0f0f0f0u) >> 4);
  value = ((value & 0x00ff00ffu) << 8) | ((value & 0xff00ff00u) >> 8);
  return (value << 16) | (value >> 16);
}

inline std::int32_t bitfieldReverse(std::int32_t value) noexcept {
  return static_cast<std::int32_t>(bitfieldReverse(static_cast<std::uint32_t>(value)));
}

inline int bitCount(std::uint32_t value) noexcept {
  return __builtin_popcount(value);
}

inline int bitCount(std::int32_t value) noexcept {
  return bitCount(static_cast<std::uint32_t>(value));
}

inline int findLSB(std::uint32_t value) noexcept {
  if (value == 0) return -1;
  return __builtin_ctz(value);
}

inline int findLSB(std::int32_t value) noexcept {
  return findLSB(static_cast<std::uint32_t>(value));
}

inline int findMSB(std::uint32_t value) noexcept {
  if (value == 0) return -1;
  return 31 - __builtin_clz(value);
}

inline int findMSB(std::int32_t value) noexcept {
  return findMSB(static_cast<std::uint32_t>(value));
}

inline std::uint32_t uaddCarry(std::uint32_t x, std::uint32_t y, std::uint32_t& carry) noexcept {
  std::uint64_t sum = static_cast<std::uint64_t>(x) + static_cast<std::uint64_t>(y);
  carry = static_cast<std::uint32_t>(sum >> 32);
  return static_cast<std::uint32_t>(sum);
}

inline std::uint32_t uaddCarry(std::uint32_t x, std::uint32_t y, std::uint32_t c_in,
                               std::uint32_t& carry) noexcept {
  std::uint64_t sum = static_cast<std::uint64_t>(x)
                    + static_cast<std::uint64_t>(y)
                    + static_cast<std::uint64_t>(c_in);
  carry = static_cast<std::uint32_t>(sum >> 32);
  return static_cast<std::uint32_t>(sum);
}

inline std::uint32_t usubBorrow(std::uint32_t x, std::uint32_t y, std::uint32_t& borrow) noexcept {
  borrow = (x < y) ? 1u : 0u;
  return x - y;
}

inline void umulExtended(std::uint32_t x, std::uint32_t y,
                         std::uint32_t& hi, std::uint32_t& lo) noexcept {
  std::uint64_t prod = static_cast<std::uint64_t>(x) * static_cast<std::uint64_t>(y);
  lo = static_cast<std::uint32_t>(prod);
  hi = static_cast<std::uint32_t>(prod >> 32);
}

inline void imulExtended(std::int32_t x, std::int32_t y,
                         std::int32_t& hi, std::int32_t& lo) noexcept {
  std::int64_t prod = static_cast<std::int64_t>(x) * static_cast<std::int64_t>(y);
  lo = static_cast<std::int32_t>(prod);
  hi = static_cast<std::int32_t>(prod >> 32);
}

} // namespace mx
