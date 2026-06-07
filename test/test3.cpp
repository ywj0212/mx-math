#include "../math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace mx;

static int g_failures = 0;
#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] %s\n", msg);                                \
      std::fflush(stderr);                                                     \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

namespace {

template <class T>
bool approx(T a, T b, T eps = static_cast<T>(1e-5)) {
  using std::abs;
  return abs(a - b) <= eps * (static_cast<T>(1) + std::max(abs(a), abs(b)));
}

void test_common_functions() {
  vec3 v{-1.5f, 2.0f, -3.0f};
  auto abs_v = mx::abs(v);
  CHECK(abs_v == vec3(1.5f, 2.0f, 3.0f), "abs(vec3)");

  auto sat = mx::saturate(vec3{-0.5f, 0.5f, 1.5f});
  CHECK(sat == vec3(0.0f, 0.5f, 1.0f), "saturate(vec3)");

  auto mixed = mx::mix(vec3(0.0f), vec3{10.0f, 20.0f, 30.0f}, 0.25f);
  CHECK(approx(mixed.x, 2.5f) && approx(mixed.y, 5.0f) && approx(mixed.z, 7.5f),
        "mix(vec3, scalar)");

  auto smooth = mx::smoothstep(0.0f, 1.0f, 0.5f);
  CHECK(approx(smooth, 0.5f), "smoothstep scalar");

  auto stepv = mx::step(vec3{0.0f, 0.5f, 1.0f}, vec3{-0.1f, 0.5f, 2.0f});
  CHECK((stepv == vec3(0.0f, 1.0f, 1.0f)), "step(vec3)");

  auto inv = mx::inverseSqrt(vec2{4.0f, 9.0f});
  CHECK(approx(inv.x, 0.5f) && approx(inv.y, 1.0f / 3.0f), "inverseSqrt(vec2)");

  auto deg = mx::degrees(static_cast<float>(M_PI));
  CHECK(approx(deg, 180.0f), "degrees");
}

void test_geometric_functions() {
  vec3 normal{0.0f, 1.0f, 0.0f};
  vec3 incident{0.0f, -1.0f, -1.0f};
  auto refl = mx::reflect(incident, normal);
  CHECK(approx(refl.y, 1.0f), "reflect");

  auto ff = mx::faceforward(normal, incident, normal);
  CHECK(ff.y > 0.0f, "faceforward");

  vec3 projection = mx::project(vec3(1.0f, 2.0f, 3.0f), vec3(0.0f, 1.0f, 0.0f));
  CHECK(projection == vec3(0.0f, 2.0f, 0.0f), "project");

  auto basis = mx::orthoNormalize(vec3{1.0f, 0.3f, 0.2f}, vec3{0.0f, 1.0f, 0.0f});
  vec3 u{basis(0,0), basis(1,0), basis(2,0)};
  vec3 v{basis(0,1), basis(1,1), basis(2,1)};
  vec3 w{basis(0,2), basis(1,2), basis(2,2)};
  CHECK(approx(mx::dot(u, v), 0.0f), "orthoNormalize uv");
  CHECK(approx(mx::dot(u, w), 0.0f) && approx(mx::dot(v, w), 0.0f), "orthoNormalize orthogonal");
  CHECK(approx(mx::length(u), 1.0f) && approx(mx::length(v), 1.0f) && approx(mx::length(w), 1.0f),
        "orthoNormalize length");

  mat3 A{
    1.0f, 2.0f, 3.0f,
    4.0f, 5.0f, 6.0f,
    7.0f, 8.0f, 9.0f
  };
  mat3 B{
    2.0f, 0.5f, 1.0f,
    1.5f, 1.0f, 0.5f,
    0.0f, 2.0f, 3.0f
  };
  auto C = mx::matCompMult(A, B);
    CHECK(approx(C(0,0), 2.0f) && approx(C(2,2), 27.0f), "matCompMult");

  auto outer = mx::outer_product(vec3{1.0f, 0.0f, 0.0f}, vec3{0.0f, 1.0f, 0.0f});
  CHECK(outer(0,1) == 1.0f && outer(1,1) == 0.0f, "outerProduct");
}

void test_exponential_functions() {
  vec2 p{2.0f, 4.0f};
  auto pw = mx::pow(p, vec2{2.0f, 0.5f});
  CHECK(approx(pw.x, 4.0f) && approx(pw.y, 2.0f), "pow(vec2)");

  auto sc = mx::sincos(0.5f);
  CHECK(approx(sc.first, std::sin(0.5f)) && approx(sc.second, std::cos(0.5f)), "sincos");
}

void test_relational_functions() {
  vec3 a{1.0f, 2.0f, 3.0f};
  vec3 b{2.0f, 1.0f, 4.0f};
  auto lt = mx::lessThan(a, b);
  CHECK((lt == vec<bool,3>{true, false, true}), "lessThan");
  CHECK(mx::any(lt), "any(vec<bool>)");
  CHECK(!mx::all(lt), "all(vec<bool>)");
  auto neq = mx::notEqual(a, b);
  auto double_neg = mx::logicalNot(mx::logicalNot(neq));
  CHECK(double_neg == neq, "double logical not");
}

void test_integer_functions() {
  std::uint32_t value = 0b11110000u;
  auto extracted = mx::bitfieldExtract(value, 4, 4);
  CHECK(extracted == 0b1111u, "bitfieldExtract");

  auto inserted = mx::bitfieldInsert(value, 0b0011u, 0, 4);
  CHECK(inserted == 0b11110011u, "bitfieldInsert");

  std::uint32_t hi{}, lo{};
  const std::uint64_t prod = static_cast<std::uint64_t>(0xffff0000u) * 0x10u;
  mx::umulExtended(0xffff0000u, 0x10u, hi, lo);
  CHECK(hi == static_cast<std::uint32_t>(prod >> 32) &&
        lo == static_cast<std::uint32_t>(prod),
        "umulExtended");

  std::uint32_t carry = 0;
  auto sum = mx::uaddCarry(std::uint32_t{0xffffffffu}, std::uint32_t{1u}, carry);
  CHECK(sum == 0u && carry == 1u, "uaddCarry scalar");
  auto lsb = mx::findLSB(0b00101000u);
  CHECK(lsb == 3, "findLSB");
}

void test_noise_functions() {
  float n = noise::base::perlin(vec3{0.5f, 0.25f, 0.75f});
  CHECK(n >= -1.5f && n <= 1.5f, "perlin range");
  auto baseFn = [](const vec<float,3>& q){ return noise::base::perlin(q); };
  noise::fractal::FBmParams<3> prm;
  float fbmValue = noise::fractal::fbm(vec3{0.25f, 0.5f, 0.75f}, baseFn, prm);
  CHECK(std::isfinite(fbmValue), "fbm finite");

  auto derivWrapper = [](const vec<float,3>& q) -> diff::Sample<3> {
    return noise::base::perlinD(q);
  };
  noise::fractal::GradFBmParams<3> gprm;
  float gfbm = noise::fractal::fbm_grad_weighted(vec3{0.25f, 0.5f, 0.75f}, baseFn, derivWrapper, gprm);
  CHECK(std::isfinite(gfbm), "grad fbm finite");
}

void test_ease_functions() {
  float in = ease::inQuad(0.5f);
  float out = ease::outQuad(0.5f);
  CHECK(in < out, "ease in/out quad ordering");

  float sm = ease::smooth(0.5f);
  CHECK(approx(sm, 0.5f), "ease smooth");
}

} // namespace

int main() {
  std::puts("[test3] common"); std::fflush(stdout);
  test_common_functions();
  std::puts("[test3] geometric"); std::fflush(stdout);
  test_geometric_functions();
  std::puts("[test3] exponential"); std::fflush(stdout);
  test_exponential_functions();
  std::puts("[test3] relational"); std::fflush(stdout);
  test_relational_functions();
  std::puts("[test3] integer"); std::fflush(stdout);
  test_integer_functions();
  std::puts("[test3] noise"); std::fflush(stdout);
  test_noise_functions();
  std::puts("[test3] noise done"); std::fflush(stdout);
  std::puts("[test3] ease"); std::fflush(stdout);
  test_ease_functions();
  if (g_failures == 0) {
    std::puts("[OK] GLSL-style math tests passed.");
    std::fflush(stdout);
  } else {
    std::fprintf(stderr, "[FAIL] %d issues detected\n", g_failures);
    std::fflush(stderr);
  }
  return g_failures == 0 ? 0 : 1;
}
