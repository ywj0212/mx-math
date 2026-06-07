#include "../math.hpp"
#include <cstdio>

int main() {
  // mx::vec3 a = mx::vec3(1.0f, 2.0f, 3.0f);
  // mx::vec3 b = mx::vec<float,3>(4.0f, 5.0f, 6.0f);
  mx::vec3 b(4.0f, 5.0f, 6.0f);
  printf("b: (%f, %f, %f)\n", b.x, b.y, b.z);
  return 0;
}