#pragma once

#include <cstddef>
#include <type_traits>
#include <utility>

#ifdef MX_DEBUG_LOG
#include <cstdio>
#endif

namespace mx {
template <class T, int N> struct vec;
}

namespace mx::vector {

template <class Owner, class Tag> struct owner_offset;

template <class Owner, class Tag>
struct swizzle_base {
protected:
  static constexpr std::size_t off() noexcept {
    return owner_offset<Owner, Tag>::value;
  }

  constexpr Owner* owner() noexcept {
    auto* p = reinterpret_cast<char*>(this);
#ifdef MX_DEBUG_LOG
    std::printf("swizzle_base::owner(): this=%p, off=%zu, owner=%p, sizeof=%lu\n", 
                static_cast<void*>(p), off(), static_cast<void*>(p - off()), sizeof(Owner));
#endif
    return reinterpret_cast<Owner*>(p - off());
  }
  constexpr const Owner* owner() const noexcept {
    auto* p = reinterpret_cast<const char*>(this);
#ifdef MX_DEBUG_LOG
    std::printf("swizzle_base::owner(): this=%p, off=%zu, owner=%p, sizeof=%lu\n", 
            static_cast<const void*>(p), off(), static_cast<const void*>(p - off()), sizeof(Owner));
#endif
    return reinterpret_cast<const Owner*>(p - off());
  }
};

template <class T, class Owner, class Tag, int I0, int I1, int... Is>
class swizzle_proxy : public swizzle_base<Owner, Tag> {
  static constexpr std::size_t count = 2 + sizeof...(Is);
  using vector_type = vec<T, static_cast<int>(count)>;

public:
  // 읽기(gather)
  constexpr operator vector_type() const noexcept {
    return gather(std::make_index_sequence<count>{});
  }


  template<class Rhs>
    requires SwizzleAssignable<vector_type, Rhs>
  constexpr swizzle_proxy& operator=(const Rhs& rhs) noexcept {
    // vec<T,count>로 수렴 (Rhs가 swizzle_proxy면 변환 연산자 이용)
    vector_type tmp(static_cast<vector_type>(rhs));
    scatter(tmp, std::make_index_sequence<count>{});
    return *this;
  }

  template<class Rhs>
    requires (!SwizzleAssignable<vector_type, Rhs>)
  constexpr swizzle_proxy& operator=(const Rhs&) noexcept {
    static_assert(SwizzleAssignable<vector_type, Rhs>,
      "mx::swizzle: dimension/type mismatch in assignment");
    return *this;
  }

private:
  constexpr       T* base()       noexcept { return this->owner()->data; }
  constexpr const T* base() const noexcept { return this->owner()->data; }

  template <std::size_t... K>
  constexpr vector_type gather(std::index_sequence<K...>) const noexcept {
    const T* p = base();
    constexpr int idx[] = { I0, I1, Is... };
    return vector_type{ p[idx[K]]... };
  }

  template <class V, std::size_t... K>
  constexpr void scatter(const V& rhs, std::index_sequence<K...>) noexcept {
    T* p = base();
    constexpr int idx[] = { I0, I1, Is... };
    (void)std::initializer_list<int>{
      ( (p[idx[K]] = rhs[static_cast<int>(K)]), 0 )...
    };
  }
};

} // namespace mx::vector
