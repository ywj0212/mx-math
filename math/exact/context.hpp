#pragma once

#include "types.hpp"

namespace mx::exact {

struct Context {
  enum class Backend { CR_Pure, MPFR, Arb };

  Backend backend = Backend::CR_Pure;
  int start_prec_bits = 256;
  int max_prec_bits = 8192;
  int max_refine_iterations = 8;
};

} // namespace mx::exact

