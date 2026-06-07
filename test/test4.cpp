#include "../math.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace mx;

static int g_failures = 0;

#define CHECK(cond, msg) \
  do { \
    if (!(cond)) { \
      std::fprintf(stderr, "[FAIL] %s\n", msg); \
      ++g_failures; \
    } \
  } while (0)

namespace {

template <class T>
bool approx(T a, T b, T eps = static_cast<T>(1e-4)) {
  using std::abs;
  return abs(a - b) <= eps * (static_cast<T>(1) + std::max(abs(a), abs(b)));
}

void test_value_noise() {
  vec2 p2{1.25f, 3.75f};
  float v2 = noise::base::value(p2);
  CHECK(v2 >= 0.0f && v2 <= 1.0f, "value noise 2D in [0,1]");

  vec3 p3{2.1f, -0.7f, 5.3f};
  float v3 = noise::base::value(p3);
  CHECK(v3 >= 0.0f && v3 <= 1.0f, "value noise 3D in [0,1]");
}

void test_perlin_noise() {
  vec3 p{0.34f, 1.23f, -0.77f};
  auto analytic = noise::base::perlinD(p);
  CHECK(analytic.value >= -1.5f && analytic.value <= 1.5f, "perlin value reasonable");

  const float delta = 5e-4f;
  auto baseFun = [](const vec3& q){ return noise::base::perlin(q); };
  vec3 gradNumeric{};
  for (int i = 0; i < 3; ++i) {
    vec3 pForward = p;
    vec3 pBackward = p;
    pForward[i] += delta;
    pBackward[i] -= delta;
    float hi = baseFun(pForward);
    float lo = baseFun(pBackward);
    gradNumeric[i] = (hi - lo) / (2.0f * delta);
  }
  float lenAnalytic = length(analytic.gradient);
  float lenNumeric  = length(gradNumeric);
  if (lenAnalytic > 1e-3f && lenNumeric > 1e-3f) {
    float cosTheta = dot(analytic.gradient, gradNumeric) / (lenAnalytic * lenNumeric);
    CHECK(cosTheta > 0.8f, "perlin gradient alignment");
  }
}

void test_simplex_noise() {
  vec3 p{1.0f, 2.0f, 3.0f};
  auto analytic = noise::base::simplexD(p);
  CHECK(std::isfinite(analytic.value), "simplex value finite");
  auto numeric = diff::numericGradient<3>(p, [](const vec3& q){ return noise::base::simplex(q); }, 1e-3f);
  CHECK(length(analytic.gradient - numeric.gradient) < 5e-3f, "simplex grad close numeric");
}

void test_open_simplex2() {
  vec3 p{0.5f, 0.25f, 0.75f};
  float v = noise::base::openSimplex2(p);
  CHECK(std::isfinite(v), "opensimplex2 finite");
}

void test_worley() {
  vec3 p{1.1f, -2.3f, 0.4f};
  auto w = noise::base::worley<3>(p);
  CHECK(w.f2 >= w.f1, "worley f2 >= f1");

  auto g = noise::base::worleyF1_D<3>(p);
  CHECK(std::isfinite(g.value), "worley grad value finite");
  if (g.value > 1e-4f) {
    CHECK(approx(length(g.gradient), 1.0f, 1e-2f), "worley gradient normalized");
  }
}

void test_fractals() {
  auto baseFn = [](const vec3& q){ return noise::base::perlin(q); };
  noise::fractal::FBmParams<3> prm;
  float fbmVal = noise::fractal::fbm<3>(vec3{0.25f, 0.5f, 0.75f}, baseFn, prm);
  CHECK(std::isfinite(fbmVal), "fbm finite");

  float turb = noise::fractal::turbulence<3>(vec3{0.5f, 0.8f, 0.3f}, baseFn, prm);
  CHECK(turb >= 0.0f, "turbulence non-negative");

  float ridged = noise::fractal::ridged<3>(vec3{0.9f, 0.2f, 1.1f}, baseFn, prm);
  CHECK(std::isfinite(ridged), "ridged finite");

  float hetero = noise::fractal::hetero<3>(vec3{0.1f, 0.3f, 0.7f}, baseFn, prm);
  CHECK(std::isfinite(hetero), "hetero finite");

  auto derivFn = [](const vec3& q) -> diff::Sample<3> { return noise::base::perlinD(q); };
  noise::fractal::GradFBmParams<3> gprm;
  float gfbm = noise::fractal::fbm_grad_weighted<3>(vec3{0.13f, 0.48f, 0.92f}, baseFn, derivFn, gprm);
  CHECK(std::isfinite(gfbm), "gradient-weighted fbm finite");

  float warped = noise::fractal::warped_fbm<3>(vec3{0.2f, 0.4f, 0.6f}, baseFn, prm, 0.25f, 1.3f);
  CHECK(std::isfinite(warped), "warped fbm finite");
  CHECK(!approx(warped, fbmVal, 1e-3f), "warp changes fbm");
}

void test_periodic() {
  vec3 p{0.33f, 1.77f, -0.9f};
  ivec3 period{4, 3, 5};
  float v0 = noise::periodic::simplex_periodic(p, period);
  vec3 shifted = p + vec3{static_cast<float>(period.x),
                          static_cast<float>(period.y),
                          static_cast<float>(period.z)};
  float v1 = noise::periodic::simplex_periodic(shifted, period);
  CHECK(std::isfinite(v0) && std::isfinite(v1), "periodic simplex finite");
  CHECK(approx(v0, v1, 1e-5f), "periodic simplex repeats");
}

} // namespace

int main() {
  std::puts("[test4] value"); test_value_noise();
  std::puts("[test4] perlin"); test_perlin_noise();
  std::puts("[test4] simplex"); test_simplex_noise();
  std::puts("[test4] opensimplex2"); test_open_simplex2();
  std::puts("[test4] worley"); test_worley();
  std::puts("[test4] fractals"); test_fractals();
  std::puts("[test4] periodic"); test_periodic();

  if (g_failures == 0) {
    std::puts("[OK] noise tests passed.");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] %d issues detected\n", g_failures);
  return 1;
}
