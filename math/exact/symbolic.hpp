#pragma once

#include "types.hpp"

#include <cstdint>
#include <functional>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx::exact {

enum class SymKind : std::uint8_t {
  Pi,
  E,
  Sqrt,
  Ln
};

struct SymAtom {
  SymKind kind{SymKind::Pi};
  BigInt  k{0};

  SymAtom() = default;

  bool operator==(const SymAtom&) const = default;
};

struct SymAtomHash {
  std::size_t operator()(const SymAtom& atom) const noexcept {
    static const std::hash<std::string> hasher{};
    std::size_t seed = static_cast<std::size_t>(atom.kind);
    seed ^= hasher(to_string(atom.k)) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};

struct SymFactor {
  SymAtom atom{};
  Rational exponent{0};

  SymFactor() = default;
  SymFactor(SymAtom a, Rational e) : atom(std::move(a)), exponent(std::move(e)) {}

  bool operator==(const SymFactor&) const = default;
};

struct SymSignature {
  std::vector<SymFactor> factors{};

  bool operator==(const SymSignature&) const = default;
};

// Normalization helpers (definitions provided in later stages)
inline SymAtom make_sqrt_atom(const BigInt& value) {
  if (value <= 0) {
    throw std::invalid_argument("sqrt atom requires positive argument");
  }
  SymAtom atom;
  atom.kind = SymKind::Sqrt;
  atom.k = BigInt(value);
  return atom;
}

inline SymAtom make_ln_atom(const BigInt& value) {
  if (value <= 0) {
    throw std::invalid_argument("ln atom requires positive argument");
  }
  if (value == 1) {
    throw std::invalid_argument("ln(1) is zero and should be simplified before creating an atom");
  }
  SymAtom atom;
  atom.kind = SymKind::Ln;
  atom.k = BigInt(value);
  return atom;
}

inline void normalize_signature(SymSignature& sig) {
  auto& factors = sig.factors;
  auto comp = [](const SymFactor& lhs, const SymFactor& rhs) {
    if (lhs.atom.kind != rhs.atom.kind) {
      return lhs.atom.kind < rhs.atom.kind;
    }
    return lhs.atom.k < rhs.atom.k;
  };
  std::sort(factors.begin(), factors.end(), comp);

  std::vector<SymFactor> merged;
  for (const auto& factor : factors) {
    if (!merged.empty() &&
        merged.back().atom.kind == factor.atom.kind &&
        merged.back().atom.k == factor.atom.k) {
      merged.back().exponent += factor.exponent;
      if (merged.back().exponent == 0) {
        merged.pop_back();
      }
    } else {
      if (factor.exponent != 0) {
        merged.push_back(factor);
      }
    }
  }
  factors = std::move(merged);
}

} // namespace mx::exact
