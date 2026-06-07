// main.cpp (테스트 하네스)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <type_traits>
#include "../math.hpp"

#define ABORTF(...) do { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); std::abort(); } while(0)

/* ============================== 공통 유틸 ============================== */

template <class T>
static inline const char* type_name() {
#if defined(__clang__) || defined(__GNUC__)
  return __PRETTY_FUNCTION__;
#else
  return typeid(T).name();
#endif
}

template <int N, class T>
static inline void check_after_scatter(const mx::vec<T,N>& before,
                                       const mx::vec<T,N>& after,
                                       const int* idxs, int K,
                                       const mx::vec<T,4>& rhs_pad,
                                       const char* swz_name, const char* tname) {
  bool touched[4] = {false,false,false,false};
  int  last_k[4]  = {-1,-1,-1,-1};
  for (int k=0;k<K;++k) { int pos = idxs[k]; touched[pos] = true; last_k[pos] = k; }

  for (int pos=0; pos<N; ++pos) {
    if (touched[pos]) {
      int lk = last_k[pos];
      T expv = rhs_pad[lk];
      if (!(after[pos] == expv)) {
        ABORTF("[scatter-mismatch][%s][%s] comp[%d] expected %g got %g (last_k=%d)",
               tname, swz_name, pos, (double)expv, (double)after[pos], lk);
      }
    } else {
      if (!(after[pos] == before[pos])) {
        ABORTF("[scatter-clobber][%s][%s] comp[%d] modified (before=%g, after=%g)",
               tname, swz_name, pos, (double)before[pos], (double)after[pos]);
      }
    }
  }
}

template <int K, class T>
static inline void check_gather(const T* base, const int* idxs,
                                const mx::vec<T,K>& got, const char* swz_name, const char* tname) {
  for (int k=0;k<K;++k) {
    T expv = base[idxs[k]];
    if (!(got[k] == expv)) {
      ABORTF("[gather-mismatch][%s][%s] out[%d] expected %g got %g",
             tname, swz_name, k, (double)expv, (double)got[k]);
    }
  }
}

/* ============================== 스위즐 전조합 검사 ============================== */

template <class T, int N>
static void run_swizzle_dimN() {
  static_assert(N>=2 && N<=4, "dim must be 2..4");
  const char* tname = type_name<T>();

  // 식별 가능한 초기값
  mx::vec<T,N> v{};
  for (int i=0;i<N;++i) v[i] = (T)((i+1)*10); // 10,20,30,40

  auto make_rhs_pad = []() {
    mx::vec<T,4> r{};
    r[0]=(T)1000; r[1]=(T)1001; r[2]=(T)1002; r[3]=(T)1003;
    return r;
  };

  // 이 블록에서 사용할 변수/차원 바인딩
  #define MX_SWZ_VAR v
  #define MX_SWZ_TEST(name, ...)                                                      \
    do {                                                                              \
      const int idxs[] = { __VA_ARGS__ };                                            \
      constexpr int K = static_cast<int>(sizeof(idxs)/sizeof(idxs[0]));              \
      const char* swz_name = #name;                                                  \
      /* gather */                                                                    \
      auto gathered = static_cast< mx::vec<T, K> >( MX_SWZ_VAR.name );               \
      check_gather<K>(MX_SWZ_VAR.raw(), idxs, gathered, swz_name, tname);            \
      /* scatter */                                                                   \
      auto before = MX_SWZ_VAR;                                                      \
      mx::vec<T,4> rhs_pad = make_rhs_pad();                                         \
      mx::vec<T,K> rhs{}; for (int k=0;k<K;++k) rhs[k] = rhs_pad[k];                 \
      MX_SWZ_VAR.name = rhs;                                                         \
      check_after_scatter(before, MX_SWZ_VAR, idxs, K, rhs_pad, swz_name, tname);    \
      /* restore */                                                                   \
      MX_SWZ_VAR = before;                                                           \
    } while(0)

  // swizzle_decl 전개
  #define MX_VECTOR_SWIZZLE(name, tag, ...) MX_SWZ_TEST(name, __VA_ARGS__)

  if constexpr (N==2) { MX_VECTOR_SWIZZLE_DIM2; }
  if constexpr (N==3) { MX_VECTOR_SWIZZLE_DIM3; }
  if constexpr (N==4) { MX_VECTOR_SWIZZLE_DIM4; }

  #undef MX_VECTOR_SWIZZLE
  #undef MX_SWZ_TEST
  #undef MX_SWZ_VAR
}

template <class T>
static void run_swizzle_all_dims_for_type() {
  run_swizzle_dimN<T,2>();
  run_swizzle_dimN<T,3>();
  run_swizzle_dimN<T,4>();
}

/* ============================== pbvec<N> 검증 ============================== */

template <int N>
static void run_pbvec_tests_dimN() {
  using PB = mx::pbvec<N>;
  using WT = typename mx::pbvec<N>::word_type;

  // 1) 기본 생성/채움/인덱스
  PB a; // 0
  for (int i=0;i<N;++i) if (a[i]) ABORTF("[pbvec] default not zero at %d", i);

  PB b(true); // all-ones
  for (int i=0;i<N;++i) if (!b[i]) ABORTF("[pbvec] fill(true) not one at %d", i);

  // 2) 개별 비트 write/read + count
  PB c; int exp_cnt=0;
  for (int i=0;i<N;i+=2) { c[i]=true; ++exp_cnt; }
  if (c.count()!=exp_cnt) ABORTF("[pbvec] count mismatch exp=%d got=%d", exp_cnt, c.count());
  for (int i=0;i<N;++i) {
    bool exp = (i%2==0);
    if (bool(c[i])!=exp) ABORTF("[pbvec] index mismatch at %d", i);
  }

  // 3) AND/OR/XOR/NOT
  PB d; for (int i=1;i<N;i+=2) d[i]=true;
  PB e = c & d; // should be zero (disjoint)
  if (e.any()) ABORTF("[pbvec] AND should be zero");
  PB f = c | d; // should be all
  if (!f.all()) ABORTF("[pbvec] OR should be all");
  PB g = ~c;    // complement
  for (int i=0;i<N;++i) if (bool(g[i])==(i%2==0)) ABORTF("[pbvec] NOT failed at %d", i);
  PB h = c ^ d; // xor → all
  if (!h.all()) ABORTF("[pbvec] XOR should be all");

  // 4) mask blocks roundtrip
  auto blocks = c.to_mask_words();
  static_assert(std::is_same_v<decltype(blocks), std::array<WT, PB::word_count>>,
                "pbvec::to_mask_words() block type mismatch");
  PB c2 = PB::from_mask_words(blocks);
  for (int i=0;i<N;++i) if (bool(c2[i])!=bool(c[i])) ABORTF("[pbvec] mask roundtrip mismatch at %d", i);

  // 5) select(mask, a, b)
  mx::vec<int,N> va{}, vb{};
  for (int i=0;i<N;++i) { va[i]=i; vb[i]=100+i; }
  mx::vec<int,N> sel = mx::select(c, va, vb);
  for (int i=0;i<N;++i) {
    int exp = (i%2==0)? va[i] : vb[i];
    if (sel[i]!=exp) ABORTF("[pbvec] select mismatch at %d", i);
  }

  // 6) any/all/none
  if (!c.any() || c.all() || c.none()) ABORTF("[pbvec] any/all/none mismatch on pattern c");
  if (!b.all()) ABORTF("[pbvec] all() failed on full");
  if (!PB{}.none()) ABORTF("[pbvec] none() failed on zero");
}

/* ============================== 엔트리: 전 타입 실행 ============================== */

int main() {
  // 스위즐 검증: 모든 vec<T,N> 타입
  // float/double
  run_swizzle_all_dims_for_type<float>();
  run_swizzle_all_dims_for_type<double>();
  // 부호 정수
  run_swizzle_all_dims_for_type<std::int32_t>();
  run_swizzle_all_dims_for_type<std::int64_t>();
  // 무부호 정수
  run_swizzle_all_dims_for_type<std::uint32_t>();
  run_swizzle_all_dims_for_type<std::uint64_t>();
  // bool 벡터(스위즐 존재)
  run_swizzle_all_dims_for_type<bool>();
#if defined(MX_HAS_INT128) && MX_HAS_INT128
  using i128 = __int128_t; using u128 = __uint128_t;
  run_swizzle_all_dims_for_type<i128>();
  run_swizzle_all_dims_for_type<u128>();
#endif

  // pbvec 검증: dim2/3/4 전부
  run_pbvec_tests_dimN<2>();
  run_pbvec_tests_dimN<3>();
  run_pbvec_tests_dimN<4>();

  std::puts("[OK] All swizzle read/write (xyzw/rgba/stpq, dim2/3/4, all T) and pbvec tests passed.");
  return 0;
}
