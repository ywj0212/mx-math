#include "../math.hpp"

#include <cmath>
#include <cstdio>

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
T abs_val(T v) {
  using std::abs;
  return abs(v);
}

void test_scalar_underdamped_step() {
  dynamics::SecondOrderDynamics<float> dyn(3.0f, 0.5f, 1.5f, 0.0f);
  const float target = 1.0f;
  const float dt = 1.0f / 180.0f;

  float maxVal = -1e6f;
  float finalVal = 0.0f;

  for (int i = 0; i < 600; ++i) {
    float out = dyn.update(dt, target);
    CHECK(std::isfinite(out), "underdamped output finite");
    maxVal = std::max(maxVal, out);
    finalVal = out;
  }

  CHECK(maxVal > target + 0.05f, "underdamped overshoot present");
  CHECK(abs_val(finalVal - target) < 1e-3f, "underdamped converges to target");
}

void test_scalar_critical_no_overshoot() {
  dynamics::SecondOrderDynamics<float> dyn(2.0f, 1.0f, 0.0f, 0.0f);
  const float target = 1.0f;
  const float dt = 1.0f / 180.0f;

  float prev = 0.0f;
  float maxVal = -1e6f;
  float finalVal = 0.0f;

  for (int i = 0; i < 600; ++i) {
    float out = dyn.update(dt, target);
    CHECK(std::isfinite(out), "critical output finite");
    CHECK(out >= prev - 1e-4f, "critical response monotonic");
    maxVal = std::max(maxVal, out);
    prev = out;
    finalVal = out;
  }

  CHECK(maxVal <= target * 1.001f, "critical response no overshoot");
  CHECK(abs_val(finalVal - target) < 1e-3f, "critical converges to target");
}

void test_vector_tracking() {
  dynamics::SecondOrderDynamics<vec3> dyn(2.5f, 0.7f, 0.5f, vec3{0.0f});
  const vec3 target{1.0f, -2.0f, 0.5f};
  const float dt = 1.0f / 120.0f;

  vec3 out{};
  for (int i = 0; i < 720; ++i) {
    out = dyn.update(dt, target);
    CHECK(std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z),
          "vector response finite");
  }

  CHECK(length(out - target) < 2e-3f, "vector response converges");
}

void test_dt_spike_stability() {
  dynamics::SecondOrderDynamics<float> dyn(6.0f, 0.6f, 0.5f, 0.0f);
  const float target = 1.0f;
  const float pattern[] = {
    1.0f / 240.0f, 0.08f, 1.0f / 120.0f, 0.2f,
    1.0f / 60.0f, 0.04f, 1.0f / 30.0f
  };
  constexpr int patternCount = static_cast<int>(sizeof(pattern) / sizeof(pattern[0]));

  for (int i = 0; i < 280; ++i) {
    float dt = pattern[i % patternCount];
    float out = dyn.update(dt, target);
    CHECK(std::isfinite(out), "dt spike output finite");
    CHECK(abs_val(out) < 5.0f, "dt spike response bounded");
  }
}

void test_quaternion_tracking() {
  const float pi = 3.14159265358979323846f;
  dynamics::SecondOrderDynamics<quatf> dyn(3.0f, 0.7f, 0.0f, quatf::identity());
  const vec3 axis{0.0f, 1.0f, 0.0f};
  const quatf goal = quatf::from_axis_angle(axis, 0.8f * pi);
  const float dt = 1.0f / 180.0f;
  quatf out = quatf::identity();

  for (int i = 0; i < 720; ++i) {
    out = dyn.update(dt, goal);
    CHECK(std::isfinite(out[0]) && std::isfinite(out[1]) &&
          std::isfinite(out[2]) && std::isfinite(out[3]),
          "quaternion components finite");
    CHECK(abs_val(out.length() - 1.0f) < 2e-3f, "quaternion stays normalized");
  }

  CHECK(out.dot(goal) > 0.99f, "quaternion reaches target orientation");

  quatf negGoal = goal;
  negGoal *= -1.0f;
  for (int i = 0; i < 360; ++i) {
    out = dyn.update(dt, negGoal);
    CHECK(out.dot(goal) > 0.0f, "antipodal input keeps short arc");
    CHECK(abs_val(out.length() - 1.0f) < 2e-3f, "quaternion normalized antipodal");
  }
  CHECK(out.dot(goal) > 0.99f, "antipodal converges to same orientation");
}

} // namespace

int main() {
  std::puts("[test5] scalar underdamped"); test_scalar_underdamped_step();
  std::puts("[test5] scalar critical"); test_scalar_critical_no_overshoot();
  std::puts("[test5] vector"); test_vector_tracking();
  std::puts("[test5] dt spikes"); test_dt_spike_stability();
  std::puts("[test5] quaternion"); test_quaternion_tracking();

  if (g_failures == 0) {
    std::puts("[OK] second order dynamics tests passed.");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] %d issues detected\n", g_failures);
  return 1;
}
