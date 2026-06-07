#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <type_traits>

#include "../core/config.hpp"
#include "../core/meta.hpp"
#include "swizzle/swizzle_tag.inl"
#include "swizzle/swizzle_decl.inl"
#include "swizzle/swizzle_proxy.hpp"

namespace mx {
template <class T> struct quat;
}

#define MX_VECTOR_SWIZZLE(name, ...) [[no_unique_address]] ::mx::vector::swizzle_proxy<T, OwnerSelf, __VA_ARGS__> name

namespace mx {

namespace vector {

template <class Vec, class T, int N, bool Strict = (MX_STRICT_UNION != 0)>
struct vec_storage {
  T data[N]{0};
};

template <class Vec, class T>
struct vec_storage<Vec, T, 2, false> {
  using OwnerSelf = ::mx::vector::vec_storage<Vec, T, 2, false>;
  union {
    struct { T x, y; };
    struct { T r, g; };
    struct { T s, t; };
    T data[2]{};
  };
  MX_VECTOR_SWIZZLE_DIM2;
};

template <class Vec, class T>
struct vec_storage<Vec, T, 3, false> {
  using OwnerSelf = ::mx::vector::vec_storage<Vec, T, 3, false>;
  union {
    struct { T x, y, z; };
    struct { T r, g, b; };
    struct { T s, t, p; };
    T data[3]{};
  };
  MX_VECTOR_SWIZZLE_DIM3;
};

template <class Vec, class T>
struct vec_storage<Vec, T, 4, false> {
  using OwnerSelf = ::mx::vector::vec_storage<Vec, T, 4, false>;
  union {
    struct { T x, y, z, w; };
    struct { T r, g, b, a; };
    struct { T s, t, p, q; };
    T data[4]{};
  };
  MX_VECTOR_SWIZZLE_DIM4;
};

template <class T>
struct vec_storage<mx::quat<T>, T, 4, false> {
  using OwnerSelf = ::mx::vector::vec_storage<mx::quat<T>, T, 4, false>;
  union {
    struct { T w, x, y, z; };
    struct { T r, g, b, a; };
    struct { T s, t, p, q; };
    T data[4]{};
  };
  MX_VECTOR_SWIZZLE_DIM4;
};

} // namespace vector

#undef MX_VECTOR_SWIZZLE

template <class T, int N>
struct vec : vector::vec_storage<vec<T, N>, T, N> {
  static_assert(N > 0, "vector dimension must be positive");
  using value_type = T;
  using iterator = T*;
  using const_iterator = const T*;
  using scalar = T;
  static constexpr int count = N;

  constexpr vec() noexcept {
    for (int i = 0; i < N; ++i) this->data[i] = T{};
  }

  template <class... Args, class = std::enable_if_t<(sizeof...(Args) == N)>>
  constexpr vec(Args... args) noexcept {
    T tmp[N] = { static_cast<T>(args)... };
    for (int i = 0; i < N; ++i) this->data[i] = tmp[i];
  }

  explicit constexpr vec(T v) noexcept : vec() {
    for (int i = 0; i < N; ++i) this->data[i] = v;
  }

  constexpr vec(std::initializer_list<T> init) noexcept : vec() {
    int i = 0;
    for (T v : init) {
      if (i >= N) break;
      this->data[i++] = v;
    }
  }

  // Converting constructor from MXVecLike with same scalar and count
  template<class RHS>
    requires (mx::MXVecLike<RHS> &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::count == N))
  explicit constexpr vec(const RHS& rhs) noexcept : vec() {
    for (int i = 0; i < N; ++i)
      this->data[i] = rhs[static_cast<std::size_t>(i)];
  }

  // Disabled converting constructor path with clear message
  template<class RHS>
    requires (!(mx::MXVecLike<RHS> &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::count == N)))
  explicit constexpr vec(const RHS&) noexcept : vec() {
    static_assert(mx::MXVecLike<RHS> &&
                  std::same_as<typename RHS::scalar, T> &&
                  (RHS::count == N),
      "mx::vec: dimension/type mismatch in converting constructor");
  }

  constexpr       T& operator[](std::size_t idx)       noexcept { return this->data[idx]; }
  constexpr const T& operator[](std::size_t idx) const noexcept { return this->data[idx]; }

  constexpr iterator       begin()       noexcept { return this->data; }
  constexpr const_iterator begin() const noexcept { return this->data; }
  constexpr const_iterator cbegin() const noexcept { return this->data; }

  constexpr iterator       end()       noexcept { return this->data + N; }
  constexpr const_iterator end() const noexcept { return this->data + N; }
  constexpr const_iterator cend() const noexcept { return this->data + N; }

  constexpr       T* raw()       noexcept { return this->data; }
  constexpr const T* raw() const noexcept { return this->data; }

  // Assignment from MXVecLike with same scalar and count
  template<class RHS>
    requires (mx::MXVecLike<RHS> &&
              std::same_as<typename RHS::scalar, T> &&
              (RHS::count == N))
  constexpr vec& operator=(const RHS& rhs) noexcept {
    for (int i = 0; i < N; ++i)
      this->data[i] = rhs[static_cast<std::size_t>(i)];
    return *this;
  }

  // Disabled assignment path with clear message
  template<class RHS>
    requires (!(mx::MXVecLike<RHS> &&
                std::same_as<typename RHS::scalar, T> &&
                (RHS::count == N)))
  constexpr vec& operator=(const RHS&) noexcept {
    static_assert(mx::MXVecLike<RHS> &&
                  std::same_as<typename RHS::scalar, T> &&
                  (RHS::count == N),
      "mx::vec: dimension/type mismatch in assignment");
    return *this;
  }
};
static_assert(std::is_standard_layout_v<vec<float,2>>, "vec must be standard-layout");
static_assert(std::is_standard_layout_v<vec<float,3>>, "vec must be standard-layout");
static_assert(std::is_standard_layout_v<vec<float,4>>, "vec must be standard-layout");

namespace vector {

template <class Owner, class Tag>
struct owner_offset;

#define MX_VECTOR_SWIZZLE(name, Tag, ...)                                             \
  template <class Vec, class T, int N>                                                \
  struct owner_offset< ::mx::vector::vec_storage<Vec, T, N, false>, Tag > {           \
    using owner_t = ::mx::vector::vec_storage<Vec, T, N, false>;                      \
    static constexpr std::size_t value = offsetof(owner_t, name);                     \
  };
MX_VECTOR_SWIZZLE_DIM4;
#undef MX_VECTOR_SWIZZLE

} // namespace vector

static_assert(
  mx::vector::owner_offset<
    mx::vector::vec_storage<mx::vec<float,3>, float, 3, false>,
    __MX_VEC_SWIZZLE_TAG_zy
  >::value < sizeof(mx::vector::vec_storage<mx::vec<float,3>, float, 3, false>)
);

// 산술/비교/유틸리티 연산들

} // namespace mx
