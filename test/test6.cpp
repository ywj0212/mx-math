#include "../math.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <string>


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

void test_bigint() {
  BigInt a("12345678901234567890");
  BigInt b("98765432109876543210");
  BigInt sum = a + b;
  CHECK(to_string(sum) == "111111111011111111100", "BigInt addition");

  BigInt product = a * b;
  CHECK(to_string(product) == "1219326311370217952237463801111263526900", "BigInt multiplication");

  BigInt fact = 1;
  for (int i = 2; i <= 25; ++i) {
    fact *= BigInt{i};
  }
  CHECK(to_string(fact) == "15511210043330985984000000", "BigInt factorial 25");
}

void test_bigfloat() {
  BigFloatDefault value1("3.1415926535897932384626433");
  BigFloatDefault value2("2.7182818284590452353602874");
  auto sum = value1 + value2;
  BigFloatDefault expected_sum("5.859874481");
  auto diff_sum = abs(sum - expected_sum);
  CHECK(diff_sum < BigFloatDefault("1e-6"), "BigFloat addition approx");

  auto pow_val = mx::pow(value1, 2);
  BigFloatDefault expected_pow("9.869604401");
  auto diff_pow = abs(pow_val - expected_pow);
  CHECK(diff_pow < BigFloatDefault("1e-6"), "BigFloat pow approx");
}

void test_rational() {
  Rational r1(BigInt{1}, BigInt{3});
  Rational r2(BigInt{1}, BigInt{6});
  Rational sum = r1 + r2;
  CHECK(to_string(numerator(sum)) == "1" && to_string(denominator(sum)) == "2", "Rational addition reduce");

  Rational product = r1 * r2;
  CHECK(product.str() == "1/18", "Rational multiply");

  BigFloatDefault converted = to_bigfloat<>(sum);
  CHECK(mx::abs(converted - BigFloatDefault("0.5")) < BigFloatDefault("1e-20"), "Rational to BigFloat");
}

void test_irrational() {
  auto pi = Irrational::constant_pi();
  auto e = Irrational::constant_e();
  auto result = pi * e;
  long double approx = result.approximate().convert_to<long double>();
  long double expected = 3.1415926535897932384626433L * 2.7182818284590452353602874L;
  CHECK(std::fabsl(approx - expected) < 1e-6L, "Irrational multiply approx");
}

void test_complex() {
  complex<double> z1{3.0, 4.0};
  complex<double> z2{1.0, -2.0};
  auto sum = z1 + z2;
  CHECK(sum.real() == 4.0 && sum.imag() == 2.0, "Complex add");

  auto product = z1 * z2;
  CHECK(std::abs(product.real() - 11.0) < 1e-9 && std::abs(product.imag() + 2.0) < 1e-9, "Complex multiply");

  auto magnitude = std::abs(z1);
  CHECK(std::abs(magnitude - 5.0) < 1e-9, "Complex magnitude");

  auto polar_form = std::polar(5.0, std::atan2(4.0, 3.0));
  CHECK(std::abs(polar_form.real() - z1.real()) < 1e-9, "Complex polar real");
}

} // namespace

int main() {
  std::puts("[test6] BigInt"); test_bigint();
  std::puts("[test6] BigFloat"); test_bigfloat();
  std::puts("[test6] Rational"); test_rational();
  std::puts("[test6] Irrational"); test_irrational();
  std::puts("[test6] Complex"); test_complex();

  if (g_failures == 0) {
    std::puts("[OK] exact numeric tests passed.");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] %d issues detected\n", g_failures);
  return 1;
}
