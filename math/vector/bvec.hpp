#pragma once

#include "vec.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <bit>

namespace mx {

template <int N>
struct pbvec {
  static constexpr int size = N;
  static constexpr int word_bits = 64;
  static constexpr int word_count = (N + word_bits - 1) / word_bits;

  using word_type = std::uint64_t;

  struct bitref {
    word_type* word;
    word_type mask;

    constexpr bitref(word_type* w, word_type m) noexcept : word(w), mask(m) {}

    constexpr bitref& operator=(bool value) noexcept {
      if (value) {
        *word |= mask;
      } else {
        *word &= ~mask;
      }
      return *this;
    }

    constexpr operator bool() const noexcept { return (*word & mask) != 0; }

    constexpr bitref& operator|=(bool value) noexcept {
      if (value) {
        *word |= mask;
      }
      return *this;
    }

    constexpr bitref& operator&=(bool value) noexcept {
      if (!value) {
        *word &= ~mask;
      }
      return *this;
    }

    constexpr bitref& operator^=(bool value) noexcept {
      if (value) {
        *word ^= mask;
      }
      return *this;
    }
  };

  word_type words[word_count]{};

  constexpr pbvec() noexcept = default;

  constexpr explicit pbvec(bool value) noexcept {
    for (int i = 0; i < word_count; ++i) {
      words[i] = value ? ~word_type{} : word_type{};
    }
    clear_unused_bits();
  }

  constexpr pbvec(const vec<bool, N>& values) noexcept : pbvec() {
    for (int i = 0; i < N; ++i) {
      (*this)[i] = values[i];
    }
  }

  constexpr bool operator[](std::size_t index) const noexcept {
    word_type mask = word_type{1} << (index % word_bits);
    return (words[index / word_bits] & mask) != 0;
  }

  constexpr bitref operator[](std::size_t index) noexcept {
    word_type mask = word_type{1} << (index % word_bits);
    return bitref(&words[index / word_bits], mask);
  }

  constexpr pbvec& operator&=(const pbvec& other) noexcept {
    for (int i = 0; i < word_count; ++i) {
      words[i] &= other.words[i];
    }
    return *this;
  }

  constexpr pbvec& operator|=(const pbvec& other) noexcept {
    for (int i = 0; i < word_count; ++i) {
      words[i] |= other.words[i];
    }
    return *this;
  }

  constexpr pbvec& operator^=(const pbvec& other) noexcept {
    for (int i = 0; i < word_count; ++i) {
      words[i] ^= other.words[i];
    }
    clear_unused_bits();
    return *this;
  }

  constexpr pbvec operator~() const noexcept {
    pbvec result;
    for (int i = 0; i < word_count; ++i) {
      result.words[i] = ~words[i];
    }
    result.clear_unused_bits();
    return result;
  }

  constexpr bool all() const noexcept {
    for (int i = 0; i < N; ++i) {
      if (!(*this)[i]) {
        return false;
      }
    }
    return true;
  }

  constexpr bool any() const noexcept {
    for (int i = 0; i < N; ++i) {
      if ((*this)[i]) {
        return true;
      }
    }
    return false;
  }

  constexpr bool none() const noexcept { return !any(); }

  constexpr int count() const noexcept {
    int total = 0;
    for (int i = 0; i < word_count; ++i) {
      total += static_cast<int>(std::popcount(words[i]));
    }
    return total;
  }

  constexpr vec<bool, N> to_bvec() const noexcept {
    vec<bool, N> result;
    for (int i = 0; i < N; ++i) {
      result[i] = (*this)[i];
    }
    return result;
  }

  static constexpr pbvec from_mask_words(const std::array<word_type, word_count>& blocks) noexcept {
    pbvec result;
    for (int i = 0; i < word_count; ++i) {
      result.words[i] = blocks[i];
    }
    result.clear_unused_bits();
    return result;
  }

  constexpr std::array<word_type, word_count> to_mask_words() const noexcept {
    std::array<word_type, word_count> result{};
    for (int i = 0; i < word_count; ++i) {
      result[i] = words[i];
    }
    return result;
  }

private:
  constexpr void clear_unused_bits() noexcept {
    int used = N % word_bits;
    if constexpr (word_count > 0) {
      if (used != 0) {
        word_type mask = (word_type{1} << used) - 1;
        words[word_count - 1] &= mask;
      }
    }
  }
};

template <int N>
constexpr pbvec<N> operator&(pbvec<N> lhs, const pbvec<N>& rhs) noexcept {
  lhs &= rhs;
  return lhs;
}

template <int N>
constexpr pbvec<N> operator|(pbvec<N> lhs, const pbvec<N>& rhs) noexcept {
  lhs |= rhs;
  return lhs;
}

template <int N>
constexpr pbvec<N> operator^(pbvec<N> lhs, const pbvec<N>& rhs) noexcept {
  lhs ^= rhs;
  return lhs;
}

template <class T, int N>
constexpr vec<T, N> select(const pbvec<N>& mask, const vec<T, N>& a, const vec<T, N>& b) noexcept {
  vec<T, N> result;
  for (int i = 0; i < N; ++i) {
    result[i] = mask[i] ? a[i] : b[i];
  }
  return result;
}

} // namespace mx
