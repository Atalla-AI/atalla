#pragma once
/* Semantics shared by the CUDA kernels and the host reference. */
#include <math.h>
#include <string.h>
#include "atalla/api.h"

#ifdef __CUDACC__
#define ATALLA_HD __host__ __device__
#else
#define ATALLA_HD
#endif

namespace atalla {

constexpr uint64_t kSeed = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kNullTag = 0xD1B54A32D192ED03ULL;
constexpr uint64_t kCanonicalNaN = 0x7FF8000000000000ULL;

ATALLA_HD inline uint64_t mix(uint64_t x) { /* splitmix64 finalizer */
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

ATALLA_HD inline bool is_valid(const atalla_column &c, int64_t row) {
  if (!c.validity) return true;
  const int64_t bit = c.offset + row;
  return (c.validity[bit >> 3] >> (bit & 7)) & 1;
}

ATALLA_HD inline double as_double(const atalla_column &c, int64_t row) {
  const int64_t i = c.offset + row;
  switch (c.type) {
    case ATALLA_INT32: return static_cast<const int32_t *>(c.data)[i];
    case ATALLA_INT64: return static_cast<double>(static_cast<const int64_t *>(c.data)[i]);
    case ATALLA_UINT32: return static_cast<const uint32_t *>(c.data)[i];
    case ATALLA_UINT64: return static_cast<double>(static_cast<const uint64_t *>(c.data)[i]);
    case ATALLA_FLOAT32: return static_cast<const float *>(c.data)[i];
    default: return static_cast<const double *>(c.data)[i];
  }
}

/* Canonical 64-bit word: signed integers sign-extend; floats widen to double,
 * -0.0 becomes +0.0 and every NaN becomes one pattern. */
ATALLA_HD inline uint64_t word(const atalla_column &c, int64_t row) {
  const int64_t i = c.offset + row;
  switch (c.type) {
    case ATALLA_INT32:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(c.data)[i]));
    case ATALLA_INT64: return static_cast<uint64_t>(static_cast<const int64_t *>(c.data)[i]);
    case ATALLA_UINT32: return static_cast<const uint32_t *>(c.data)[i];
    case ATALLA_UINT64: return static_cast<const uint64_t *>(c.data)[i];
    default: {
      const double v = as_double(c, row);
      if (v != v) return kCanonicalNaN;
      if (v == 0.0) return 0;
      uint64_t bits;
      memcpy(&bits, &v, sizeof bits);
      return bits;
    }
  }
}

ATALLA_HD inline uint64_t fingerprint(const atalla_column *columns, int32_t n, int64_t row) {
  uint64_t hash = kSeed;
  for (int32_t k = 0; k < n; ++k) {
    const bool valid = is_valid(columns[k], row);
    const uint64_t value = valid ? mix(word(columns[k], row) + kSeed) : kNullTag;
    hash = mix(hash * 0x100000001B3ULL + value + static_cast<uint64_t>(k));
  }
  return hash;
}

ATALLA_HD inline void classify(const atalla_column &c, int64_t row, double minimum,
                               double maximum, atalla_numeric_summary &s) {
  s.rows += 1;
  if (!is_valid(c, row)) {
    s.nulls += 1;
    return;
  }
  const double v = as_double(c, row);
  if (v != v) {
    s.nans += 1;
    return;
  }
  if (isinf(v)) (v > 0 ? s.positive_infinities : s.negative_infinities) += 1;
  if (v < minimum) s.below_minimum += 1;
  if (v > maximum) s.above_maximum += 1;
}

/* Shared argument validation; returns NULL when the column is acceptable. */
inline const char *check_column(const atalla_column &c) {
  if (c.type < ATALLA_INT32 || c.type > ATALLA_FLOAT64) return "unknown column type";
  if (c.offset < 0 || c.length < 0) return "negative offset or length";
  const int64_t limit = INT64_MAX / 16; /* keeps byte and bit arithmetic safe */
  if (c.offset > limit || c.length > limit) return "offset or length too large";
  if (c.length > 0 && !c.data) return "null data pointer";
  return nullptr;
}

}  // namespace atalla
