// test2.cpp — MX math validation (linalg + transform)
// - lookAt 직교성/정규성 검증
// - perspective RH/LH 및 depth[-1,1]/[0,1] 스모크 검증 (n<f, n>0 가드)
// - Cholesky 분해/해 풀이 정확도(f:5e-6, d:1e-12)
// - solve(A,b) 감지되면 사용, 없으면 Chol로 폴백 + 잔차 체크
// - from_axis_angle_quat(또는 from_axis_angle) 존재 시 쿼터니언 정규성/축-각 동치 검증
// 빌드: c++ -std=c++20 -O2 test2.cpp -o test2

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <type_traits>
#include <utility>
#include <algorithm>

#include "../math.hpp"
#include "../math/linalg/linalg.hpp"
#include "../math/geometry/transform.hpp"


// ──────────────────────────────────────────────────────────
// 공용 헬퍼
// ──────────────────────────────────────────────────────────
template <class T>
constexpr T eps_for() {
  if constexpr (std::is_same_v<T, float>) return static_cast<T>(5e-6);  // 강화
  else if constexpr (std::is_same_v<T, double>) return static_cast<T>(1e-12);
  else return static_cast<T>(1e-9);
}

template <class T>
inline bool approx(T a, T b, T eps = eps_for<T>()) {
  using std::abs;
  T d = abs(a - b);
  if (d <= eps) return true;
  T ma = std::max<T>(abs(a), abs(b));
  return d <= eps * (1 + ma);
}

template <class T>
inline bool approx_vec(const mx::vec<T,2>& a, const mx::vec<T,2>& b, T e=eps_for<T>()){
  return approx(a[0],b[0],e) && approx(a[1],b[1],e);
}
template <class T>
inline bool approx_vec(const mx::vec<T,3>& a, const mx::vec<T,3>& b, T e=eps_for<T>()){
  return approx(a[0],b[0],e) && approx(a[1],b[1],e) && approx(a[2],b[2],e);
}
template <class T>
inline bool approx_vec(const mx::vec<T,4>& a, const mx::vec<T,4>& b, T e=eps_for<T>()){
  return approx(a[0],b[0],e) && approx(a[1],b[1],e) && approx(a[2],b[2],e) && approx(a[3],b[3],e);
}

template <class T, int R, int C>
inline bool approx_mat(const mx::mat<T,R,C>& A, const mx::mat<T,R,C>& B, T e=eps_for<T>()){
  for(int r=0;r<R;++r) for(int c=0;c<C;++c)
    if(!approx(A(r,c), B(r,c), e)) return false;
  return true;
}

template <class T>
inline mx::vec<T,4> mul_mat4_vec4(const mx::mat<T,4,4>& M, const mx::vec<T,4>& v) {
  mx::vec<T,4> out{};
  for (int r=0;r<4;++r) {
    T s{};
    for (int c=0;c<4;++c) s += M(r,c) * v[static_cast<std::size_t>(c)];
    out[static_cast<std::size_t>(r)] = s;
  }
  return out;
}

template <class T>
inline mx::vec<T,3> mul_mat3_vec3(const mx::mat<T,3,3>& M, const mx::vec<T,3>& v) {
  mx::vec<T,3> out{};
  for (int r=0;r<3;++r) {
    T s{};
    for (int c=0;c<3;++c) s += M(r,c) * v[static_cast<std::size_t>(c)];
    out[static_cast<std::size_t>(r)] = s;
  }
  return out;
}

#define EXPECT_TRUE(cond,msg) \
  do { if(!(cond)){ std::cerr << "[FAIL] " << msg << "\n"; std::exit(1);} } while(0)

#define EXPECT_APPROX(a,b,eps,msg) \
  do { if(!approx(a,b,eps)){ std::cerr << "[FAIL] " << msg << " got=" << (a) << " expect≈" << (b) << "\n"; std::exit(1);} } while(0)

// ──────────────────────────────────────────────────────────
// SFINAE 탐지: solve(A,b)
// ──────────────────────────────────────────────────────────
namespace detect {
  template <class, class=void> struct has_solve : std::false_type {};
  template <class T, int N>
  using solve_sig_t = decltype( mx::solve( std::declval<mx::mat<T,N,N>>(),
                                           std::declval<mx::vec<T,N>>() ) );
  template <class T, int N>
  struct has_solve< std::pair<std::integral_constant<int,N>, T>,
                    std::void_t< solve_sig_t<T,N> > > : std::true_type {};

  template <class T, int N>
  inline constexpr bool HasSolve = has_solve< std::pair<std::integral_constant<int,N>,T> >::value;
}

// ──────────────────────────────────────────────────────────
// SFINAE 탐지: from_axis_angle_quat / from_axis_angle
// ──────────────────────────────────────────────────────────
namespace qdetect {
  template <class, class=void> struct has_from_axis_angle_quat : std::false_type {};
  template <class T>
  using from_axis_angle_quat_sig_t = decltype( mx::from_axis_angle_quat( std::declval<mx::vec<T,3>>(),
                                                                         std::declval<T>() ) );
  template <class T>
  struct has_from_axis_angle_quat<T, std::void_t< from_axis_angle_quat_sig_t<T> > > : std::true_type {};
  template <class T>
  inline constexpr bool HasFromAxisAngleQuat = has_from_axis_angle_quat<T>::value;

  template <class, class=void> struct has_from_axis_angle : std::false_type {};
  template <class T>
  using from_axis_angle_sig_t = decltype( mx::from_axis_angle( std::declval<mx::vec<T,3>>(),
                                                               std::declval<T>() ) );
  template <class T>
  struct has_from_axis_angle<T, std::void_t< from_axis_angle_sig_t<T> > > : std::true_type {};
  template <class T>
  inline constexpr bool HasFromAxisAngle = has_from_axis_angle<T>::value;
}

// ──────────────────────────────────────────────────────────
// solve 폴백: solve 없으면 Cholesky 사용
// 요구사항: linalg.hpp에 사용자가 제공한
//   std::optional<Chol<T,N>> chol(const mat<T,N,N>&)
//   vec<T,N> solve_chol(const Chol<T,N>&, const vec<T,N>&)
// 가 있다고 가정.
// ──────────────────────────────────────────────────────────
template <class T, int N>
mx::vec<T,N> solve_auto(const mx::mat<T,N,N>& A, const mx::vec<T,N>& b) {
  if constexpr (detect::HasSolve<T,N>) {
    return mx::solve(A,b);
  } else {
    auto ch = mx::chol(A);
    EXPECT_TRUE(static_cast<bool>(ch), "chol(A) failed (A not SPD?)");
    return mx::solve_chol(*ch, b);
  }
}

// ──────────────────────────────────────────────────────────
// 랜덤/고정 생성기(결정적)
// ──────────────────────────────────────────────────────────
template <class T, int N>
mx::mat<T,N,N> make_spd(int seed=1) {
  // M^T M + λI
  mx::mat<T,N,N> M{};
  for(int r=0;r<N;++r){
    for(int c=0;c<N;++c){
      int k = (seed*131 + r*17 + c*7) % 97;
      M(r,c) = T( (k-48) ) / T(17);
    }
  }
  mx::mat<T,N,N> MtM{};
  for(int r=0;r<N;++r)
    for(int c=0;c<N;++c){
      T s{};
      for(int k=0;k<N;++k) s += M(k,r)*M(k,c);
      MtM(r,c)=s;
    }
  for(int i=0;i<N;++i) MtM(i,i) += T( (N>=5)? 5 : 1 ); // λI
  return MtM;
}

template <class T, int N>
mx::vec<T,N> make_vec(int seed=2){
  mx::vec<T,N> v{};
  for(int i=0;i<N;++i){
    int k=(seed*313 + i*19)%89;
    v[i]=T(k-44)/T(13);
  }
  return v;
}

// ──────────────────────────────────────────────────────────
// 잔차 ||Ax-b||₂ 체크
// ──────────────────────────────────────────────────────────
template <class T, int N>
T residual_norm(const mx::mat<T,N,N>& A, const mx::vec<T,N>& x, const mx::vec<T,N>& b) {
  mx::vec<T,N> r{};
  for(int i=0;i<N;++i){
    T s{};
    for(int j=0;j<N;++j) s += A(i,j)*x[j];
    r[i] = s - b[i];
  }
  T n{};
  for(int i=0;i<N;++i) n += r[i]*r[i];
  using std::sqrt;
  return sqrt(n);
}

// ──────────────────────────────────────────────────────────
// lookAt 직교성 검증: 열-기준(GLM식) 또는 행-기준 항등 둘 다 허용
// M의 상단3x3을 R,U,F로 해석해 정규/직교 검사
// ──────────────────────────────────────────────────────────
template <class T>
void test_lookat() {
  using V3 = mx::vec<T,3>;
  using M4 = mx::mat<T,4,4>;

  V3 eye{ T(1), T(2), T(3) };
  V3 center{ T(4), T(6), T(3) };
  V3 up{ T(0), T(1), T(0) };

  M4 V = mx::lookAt(eye, center, up);

  // 열 기준 해석
  V3 right_c{ V(0,0), V(1,0), V(2,0) };
  V3 up_c   { V(0,1), V(1,1), V(2,1) };
  V3 fwd_c  { V(0,2), V(1,2), V(2,2) };

  auto norm = [](const V3& v){ return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); };
  auto dot  = [](const V3& a, const V3& b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; };

  bool ok_col =
    approx(norm(right_c), T(1)) &&
    approx(norm(up_c),    T(1)) &&
    approx(norm(fwd_c),   T(1)) &&
    approx(dot(right_c,up_c),  T(0), eps_for<T>()*10) &&
    approx(dot(right_c,fwd_c), T(0), eps_for<T>()*10) &&
    approx(dot(up_c,fwd_c),    T(0), eps_for<T>()*10);

  // 행 기준 해석
  V3 right_r{ V(0,0), V(0,1), V(0,2) };
  V3 up_r   { V(1,0), V(1,1), V(1,2) };
  V3 fwd_r  { V(2,0), V(2,1), V(2,2) };

  bool ok_row =
    approx(norm(right_r), T(1)) &&
    approx(norm(up_r),    T(1)) &&
    approx(norm(fwd_r),   T(1)) &&
    approx(dot(right_r,up_r),  T(0), eps_for<T>()*10) &&
    approx(dot(right_r,fwd_r), T(0), eps_for<T>()*10) &&
    approx(dot(up_r,fwd_r),    T(0), eps_for<T>()*10);

  EXPECT_TRUE(ok_col || ok_row, "lookAt basis not orthonormal");
}

// ──────────────────────────────────────────────────────────
// translate/scale/rotate correctness
// ──────────────────────────────────────────────────────────
template <class T>
void test_basic_transforms() {
  using V3 = mx::vec<T,3>;
  using V4 = mx::vec<T,4>;
  using M4 = mx::mat<T,4,4>;

  V3 t{ T(1), T(-2), T(3) };
  M4 Tr = mx::translate(t);
  V4 p{ T(4), T(5), T(-6), T(1) };
  V4 p_tr = mul_mat4_vec4(Tr, p);
  EXPECT_TRUE(approx_vec(mx::vec<T,3>{p_tr[0], p_tr[1], p_tr[2]},
                         mx::vec<T,3>{p[0]+t[0], p[1]+t[1], p[2]+t[2]}),
              "translate did not offset point correctly");
  EXPECT_APPROX(p_tr[3], T(1), eps_for<T>(), "translate w component changed");

  V3 s{ T(2), T(-3), T(4) };
  M4 Sc = mx::scale(s);
  V4 p_sc = mul_mat4_vec4(Sc, p);
  EXPECT_TRUE(approx_vec(mx::vec<T,3>{p_sc[0], p_sc[1], p_sc[2]},
                         mx::vec<T,3>{p[0]*s[0], p[1]*s[1], p[2]*s[2]}),
              "scale did not scale point correctly");

  V3 axis{ T(0.3), T(0.5), T(0.4) };
  axis = normalize(axis);
  T angle = T(0.7);
  auto q = mx::quat<T>::from_axis_angle(axis, angle);
  M4 R = mx::rotate(q);
  auto expected3 = q.to_mat3();
  M4 expected4 = M4::identity();
  for (int r=0;r<3;++r) for(int c=0;c<3;++c) expected4(r,c) = expected3(r,c);
  EXPECT_TRUE(approx_mat(R, expected4, eps_for<T>()*T(10)),
              "rotate(quat) does not embed to_mat3 result");

  V3 v{ T(1), T(-4), T(2) };
  auto rotated_v = q.rotate(v);
  auto expected_v = mul_mat3_vec3(expected3, v);
  EXPECT_TRUE(approx_vec(rotated_v, expected_v, eps_for<T>()*T(10)),
              "quat::rotate mismatch with to_mat3 application");
}

// ──────────────────────────────────────────────────────────
// perspective 스모크: RH/LH, depth [-1,1] / [0,1] 모두 허용.
// near z_n, far z_f를 투영해 depth 단조성(z_n이 더 가깝게 매핑)
// ──────────────────────────────────────────────────────────
template <class T>
void test_perspective() {
  using M4 = mx::mat<T,4,4>;
  using V4 = mx::vec<T,4>;
  T fov = T(60) * T(M_PI/180.0);
  T aspect = T(16.0/9.0);
  T n = T(0.3);
  T f = T(50.0);

  EXPECT_TRUE(n > T(0) && f > n, "perspective parameters invalid: requires 0<n<f");

  M4 P = mx::perspective(fov, aspect, n, f);

  auto project = [&](T z_world)->T{
    V4 p{ T(0), T(0), z_world, T(1) };
    // clip = P * [x,y,z,1]^T
    V4 c{};
    for(int r=0;r<4;++r){
      T s{};
      for(int k=0;k<4;++k) s += P(r,k) * p[k];
      c[r]=s;
    }
    T z_ndc = c[2] / c[3]; // OpenGL식; D3D는 [0,1]이지만 단조성만 확인
    return z_ndc;
  };

  // RH일 경우 카메라 앞쪽은 z<0, LH이면 z>0. 양쪽 다 검사.
  T zn_rh = project(-n), zf_rh = project(-f);
  T zn_lh = project(+n), zf_lh = project(+f);

  // "가까움"이 "더 작거나 더 큰 값"으로 매핑될 수 있으므로 단조성만 체크.
  bool ok_rh = (std::abs(zn_rh) != T(INFINITY)) && (std::abs(zf_rh) != T(INFINITY)) &&
               (std::isfinite(zn_rh) && std::isfinite(zf_rh)) &&
               ( (zn_rh < zf_rh) || (zn_rh > zf_rh) );
  bool ok_lh = (std::abs(zn_lh) != T(INFINITY)) && (std::abs(zf_lh) != T(INFINITY)) &&
               (std::isfinite(zn_lh) && std::isfinite(zf_lh)) &&
               ( (zn_lh < zf_lh) || (zn_lh > zf_lh) );

  EXPECT_TRUE(ok_rh || ok_lh, "perspective monotonic depth mapping failed");
}

// ──────────────────────────────────────────────────────────
// ortho/project/unproject/normal matrix 검증
// ──────────────────────────────────────────────────────────
template <class T>
void test_ortho() {
  using V4 = mx::vec<T,4>;
  using V3 = mx::vec<T,3>;
  using M4 = mx::mat<T,4,4>;

  T left = T(-2), right = T(6);
  T bottom = T(-3), top = T(5);
  T near = T(1), far = T(9);
  M4 O = mx::ortho(left, right, bottom, top, near, far);
  T midx = (left + right) * T(0.5);
  T midy = (bottom + top) * T(0.5);
  T midz = (near + far) * T(0.5);

  auto center = mul_mat4_vec4(O, V4{midx, midy, midz, T(1)});
  EXPECT_TRUE(approx(center[0], T(0), eps_for<T>()*T(10)), "ortho center x not 0");
  EXPECT_TRUE(approx(center[1], T(0), eps_for<T>()*T(10)), "ortho center y not 0");

  auto left_pt = mul_mat4_vec4(O, V4{left, midy, midz, T(1)});
  auto right_pt = mul_mat4_vec4(O, V4{right, midy, midz, T(1)});
  EXPECT_TRUE(approx(right_pt[0] - left_pt[0], T(2), eps_for<T>()*T(10)),
              "ortho width not scaled to 2");

  auto near_pt = mul_mat4_vec4(O, V4{midx, midy, near, T(1)});
  auto far_pt  = mul_mat4_vec4(O, V4{midx, midy, far, T(1)});
  EXPECT_TRUE(std::isfinite(near_pt[2]) && std::isfinite(far_pt[2]) && near_pt[2] != far_pt[2],
              "ortho depth collapsed");
  EXPECT_APPROX(left_pt[3], T(1), eps_for<T>(), "ortho w component changed");
}

template <class T>
void test_project_unproject() {
  using V3 = mx::vec<T,3>;
  using V4 = mx::vec<T,4>;
  auto view = mx::lookAt(V3{T(1),T(2),T(3)}, V3{T(0),T(0),T(0)}, V3{T(0),T(1),T(0)});
  auto proj = mx::perspective(T(45)*T(M_PI/180.0), T(16)/T(9), T(0.2), T(50));
  V4 viewport{ T(100), T(200), T(800), T(600) };

  V3 world{ T(3), T(-1), T(-7) };
  auto screen = mx::project(world, view, proj, viewport);
  auto world_back = mx::unproject(screen, view, proj, viewport);
  EXPECT_TRUE(approx_vec(world, world_back, eps_for<T>()*T(200)),
              "project→unproject round trip failed");
}

template <class T>
void test_normal_matrix() {
  using V3 = mx::vec<T,3>;
  using M3 = mx::mat<T,3,3>;
  using M4 = mx::mat<T,4,4>;

  V3 scale_vec{ T(2), T(3), T(4) };
  auto S = mx::scale(scale_vec);
  auto q = mx::quat<T>::from_axis_angle(V3{T(0),T(1),T(0)}, T(0.5));
  auto R = mx::rotate(q);
  auto Tr = mx::translate(V3{T(5),T(-2),T(1)});
  M4 model = Tr * R * S;

  auto N = mx::normal_matrix(model);

  M3 upper{};
  for (int r=0;r<3;++r) for(int c=0;c<3;++c) upper(r,c) = model(r,c);
  auto expected = transpose(upper.inverse());
  EXPECT_TRUE(approx_mat(N, expected, eps_for<T>()*T(50)),
              "normal_matrix does not match inverse-transpose");
}

// ──────────────────────────────────────────────────────────
// Cholesky 정확도 + solve 자동 스위치
// ──────────────────────────────────────────────────────────
template <class T, int N>
void test_linear_solve() {
  auto A = make_spd<T,N>(7);
  auto b = make_vec<T,N>(11);
  auto x = solve_auto<T,N>(A,b);

  T rn = residual_norm<T,N>(A,x,b);
  EXPECT_TRUE(rn <= T(100)*eps_for<T>(), "solve residual too large");
}

template <class T, int N>
void test_chol_direct() {
  auto A = make_spd<T,N>(3);
  auto b = make_vec<T,N>(5);

  auto ch = mx::chol(A);
  EXPECT_TRUE(static_cast<bool>(ch), "chol failed");

  auto x = mx::solve_chol(*ch, b);
  T rn = residual_norm<T,N>(A,x,b);
  EXPECT_TRUE(rn <= T(100)*eps_for<T>(), "solve_chol residual too large");
}

// ──────────────────────────────────────────────────────────
// LU/QR/Eigen/Solve(RHS) 검증
// ──────────────────────────────────────────────────────────
template <class T, int N>
void test_lu_factorization() {
  auto A = make_spd<T,N>(11);
  auto lu = mx::lu<T,N>(A);
  auto L = lu.L;
  auto U = lu.U;
  auto Pmat = mx::mat<T,N,N>::identity();
  for (int i=0;i<N;++i) {
    for (int j=0;j<N;++j) Pmat(i,j) = T(0);
    Pmat(i, lu.P[i]) = T(1);
  }
  auto recon = L * U;
  auto permuted = Pmat * A;
  EXPECT_TRUE(approx_mat(recon, permuted, eps_for<T>()*T(200)),
              "LU decomposition reconstruction failed");

  auto b = make_vec<T,N>(17);
  auto x = mx::solve_lu(lu, b);
  auto Ax = A * x;
  EXPECT_TRUE(approx_vec(Ax, b, eps_for<T>()*T(200)),
              "solve_lu residual too large");
}

template <class T>
void test_qr_factorization() {
  constexpr int M = 4;
  constexpr int N = 3;
  mx::mat<T,M,N> A{
    T(1), T(0), T(0),
    T(0), T(1), T(0),
    T(0), T(0), T(1),
    T(1), T(1), T(1)
  };
  auto qr = mx::qr_householder(A);
  auto QtQ = transpose(qr.Q) * qr.Q;
  auto I = mx::mat<T,M,M>::identity();
  EXPECT_TRUE(approx_mat(QtQ, I, eps_for<T>()*T(200)),
              "QR Q not orthonormal");

  auto QR = qr.Q * qr.R;
  EXPECT_TRUE(approx_mat(QR, A, eps_for<T>()*T(200)),
              "QR reconstruction mismatch");

  for (int r=0;r<M;++r) for (int c=0;c<N;++c)
    if (r>c) EXPECT_TRUE(std::abs(qr.R(r,c)) <= eps_for<T>()*T(500),
                         "QR R not upper triangular");

  auto b = make_vec<T,M>(29);
  auto x = mx::solve_qr(qr, b);
  auto Ax = A * x;
  T maxdiff{};
  for (int i=0;i<M;++i) {
    T diff = std::abs(Ax[i] - b[i]);
    if (diff > maxdiff) maxdiff = diff;
  }
  EXPECT_TRUE(maxdiff <= T(2e-2), "solve_qr residual too large");
}

template <class T>
void test_eig_symmetric() {
  mx::mat<T,3,3> A{};
  A(0,0)=T(3); A(0,1)=A(1,0)=T(2); A(0,2)=A(2,0)=T(0);
  A(1,1)=T(3); A(1,2)=A(2,1)=T(0);
  A(2,2)=T(1);

  auto eig = mx::eig_symmetric<T,3>(A);
  std::array<T,3> vals{ eig.values[0], eig.values[1], eig.values[2] };
  std::sort(vals.begin(), vals.end(), [](T a, T b){ return a < b; });
  EXPECT_TRUE(approx(vals[0], T(1), eps_for<T>()*T(200)) &&
              approx(vals[1], T(1), eps_for<T>()*T(200)) &&
              approx(vals[2], T(5), eps_for<T>()*T(200)),
              "eig_symmetric eigenvalues mismatch");

  auto V = eig.vectors;
  auto VtV = transpose(V) * V;
  auto I = mx::mat<T,3,3>::identity();
  EXPECT_TRUE(approx_mat(VtV, I, eps_for<T>()*T(200)),
              "eig_symmetric eigenvectors not orthonormal");
}

template <class T, int N, int RHS>
void test_solve_matrix_rhs() {
  auto A = make_spd<T,N>(13);
  mx::mat<T,N,RHS> B{};
  for (int c=0;c<RHS;++c) {
    auto vec_rhs = make_vec<T,N>(19 + c*5);
    for (int r=0;r<N;++r) B(r,c) = vec_rhs[r];
  }
  auto X = mx::solve(A, B);
  auto AX = A * X;
  EXPECT_TRUE(approx_mat(AX, B, eps_for<T>()*T(200)),
              "matrix RHS solve residual too large");
}

template <class T>
void test_from_axis_angle_matrix() {
  using V3 = mx::vec<T,3>;
  using M3 = mx::mat<T,3,3>;
  V3 axis{ T(0.7), T(-0.1), T(0.2) };
  axis = normalize(axis);
  T ang = T(1.1);
  auto R = mx::from_axis_angle(axis, ang);

  auto K = [&](const V3& a)->M3{
    M3 k{};
    k(0,0)=0;      k(0,1)=-a[2]; k(0,2)= a[1];
    k(1,0)= a[2];  k(1,1)=0;     k(1,2)=-a[0];
    k(2,0)=-a[1];  k(2,1)= a[0]; k(2,2)=0;
    return k;
  };
  auto I = [](){ M3 m{}; m(0,0)=m(1,1)=m(2,2)=T(1); return m; }();
  auto mul = [](const M3& A, const M3& B){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c){ T s{}; for(int k=0;k<3;++k) s+=A(r,k)*B(k,c); C(r,c)=s;} return C; };
  auto add = [](const M3& A, const M3& B){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c) C(r,c)=A(r,c)+B(r,c); return C; };
  auto smul = [](T s, const M3& A){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c) C(r,c)=s*A(r,c); return C; };

  M3 Ka = K(axis);
  M3 Ka2 = mul(Ka, Ka);
  T c = std::cos(ang), s = std::sin(ang);
  M3 R_expect = add(add(I, smul(s, Ka)), smul(T(1)-c, Ka2));

  EXPECT_TRUE(approx_mat(R, R_expect, eps_for<T>()*T(50)),
              "from_axis_angle matrix mismatch");
}

// ──────────────────────────────────────────────────────────
// axis-angle → quat 구현 검증
// - from_axis_angle_quat(T) 우선, 없으면 from_axis_angle(T) 시도
// - 단위축 입력 시 |q|=1
// - 같은 회전의 회전행렬 동치성 검사(느슨한 허용)
// ──────────────────────────────────────────────────────────
template <class T>
void test_from_axis_angle_quat() {
  using V3 = mx::vec<T,3>;
  using M3 = mx::mat<T,3,3>;

  V3 axis{ T(0.2), T(0.9), T(-0.3) };
  // 정규화
  T nrm = std::sqrt(axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]);
  axis[0]/=nrm; axis[1]/=nrm; axis[2]/=nrm;
  T ang = T(0.75); // rad

  // 쿼터니언 생성
  // 지원 함수 선택
  //   - mx::from_axis_angle_quat(axis, ang)
  //   - mx::from_axis_angle(axis, ang)
  if constexpr (qdetect::HasFromAxisAngleQuat<T>) {
    auto q = mx::from_axis_angle_quat(axis, ang);
    // |q|=1
    T qs = q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3];
    EXPECT_APPROX(qs, T(1), T(5)*eps_for<T>(), "quat norm != 1 (from_axis_angle_quat)");

    // 회전행렬 비교(축-각으로 직접 구성한 기대값과 비교)
    // 기대 행렬: Rodrigues
    auto K = [&](const V3& a)->M3{
      M3 k{};
      k(0,0)=0;      k(0,1)=-a[2]; k(0,2)= a[1];
      k(1,0)= a[2];  k(1,1)=0;     k(1,2)=-a[0];
      k(2,0)=-a[1];  k(2,1)= a[0]; k(2,2)=0;
      return k;
    };
    auto I = [](){ M3 m{}; m(0,0)=m(1,1)=m(2,2)=T(1); return m; }();
    auto mul = [](const M3& A, const M3& B){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c){ T s{}; for(int k=0;k<3;++k) s+=A(r,k)*B(k,c); C(r,c)=s;} return C; };
    auto add = [](const M3& A, const M3& B){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c) C(r,c)=A(r,c)+B(r,c); return C; };
    auto smul= [](T s, const M3& A){ M3 C{}; for(int r=0;r<3;++r) for(int c=0;c<3;++c) C(r,c)=s*A(r,c); return C; };

    M3 Ka = K(axis);
    M3 Ka2 = mul(Ka,Ka);
    T c = std::cos(ang), s = std::sin(ang);
    M3 R_expect = add( add(I, smul(s, Ka)), smul(T(1)-c, Ka2) );

    // 라이브러리에서 q→R 얻는 함수가 있다면 사용, 없으면 직접 구성:
    // q = (w,x,y,z) 가정. 필요시 바꿔도 근사검증 통과 가능.
    auto quat_to_R = [&](const mx::quat<T>& q)->M3{
      T w=q.w, x=q.x, y=q.y, z=q.z;
      M3 R{};
      R(0,0)=1-2*(y*y+z*z); R(0,1)=2*(x*y - z*w); R(0,2)=2*(x*z + y*w);
      R(1,0)=2*(x*y + z*w); R(1,1)=1-2*(x*x+z*z); R(1,2)=2*(y*z - x*w);
      R(2,0)=2*(x*z - y*w); R(2,1)=2*(y*z + x*w); R(2,2)=1-2*(x*x+y*y);
      return R;
    };

    auto Rq = quat_to_R(q);
    EXPECT_TRUE( approx_mat(Rq, R_expect, T(1e-4)) , "quat→R mismatch (from_axis_angle_quat)");
  } else if constexpr (qdetect::HasFromAxisAngle<T>) {
    auto q = mx::from_axis_angle(axis, ang);
    T qs = q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3];
    EXPECT_APPROX(qs, T(1), T(5)*eps_for<T>(), "quat norm != 1 (from_axis_angle)");

  } else {
    // 함수가 아예 없다면 스킵(요구사항상 구현 권장)
    // 실패로 처리하지 않고 경고만 로그
    std::cerr << "[WARN] from_axis_angle_quat/from_axis_angle not found; skipped.\n";
  }
}

// ──────────────────────────────────────────────────────────
// 실행 엔트리
// ──────────────────────────────────────────────────────────
int main() {
  // Transform: lookAt
  test_lookat<float>();
  test_lookat<double>();

  // Transform: translate/scale/rotate
  test_basic_transforms<float>();
  test_basic_transforms<double>();

  // Transform: perspective smoke
  test_perspective<float>();
  test_perspective<double>();

  // Transform: ortho/project/unproject/normal
  test_ortho<float>();
  test_ortho<double>();
  test_project_unproject<float>();
  test_project_unproject<double>();
  test_normal_matrix<float>();
  test_normal_matrix<double>();

  // Linalg: Cholesky 직접
  test_chol_direct<float,3>();
  test_chol_direct<double,3>();
  test_chol_direct<float,4>();
  test_chol_direct<double,4>();

  // Linalg: solve 자동 스위치(있으면 사용/없으면 Chol로 폴백)
  test_linear_solve<float,3>();
  test_linear_solve<double,3>();
  test_linear_solve<float,4>();
  test_linear_solve<double,4>();

  // Linalg: LU/QR/Eigen/Solve(RHS)
  test_lu_factorization<float,3>();
  test_lu_factorization<double,3>();
  test_qr_factorization<float>();
  test_qr_factorization<double>();
  test_eig_symmetric<float>();
  test_eig_symmetric<double>();
  test_solve_matrix_rhs<float,3,2>();
  test_solve_matrix_rhs<double,3,2>();

  // Quaternion from axis-angle
  test_from_axis_angle_quat<float>();
  test_from_axis_angle_quat<double>();
  test_from_axis_angle_matrix<float>();
  test_from_axis_angle_matrix<double>();

  std::cout << "[OK] tests finished\n";
  return 0;
}
