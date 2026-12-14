// Host implementation over the same core.h, for correctness comparison. No CUDA.
#include "atalla/core.h"

extern "C" int atalla_cpu_row_fingerprint(const atalla_column *columns, int32_t n_columns,
                                          uint64_t *out) {
  if (!columns || n_columns < 1 || n_columns > ATALLA_MAX_COLUMNS) return ATALLA_INVALID_ARGUMENT;
  for (int32_t k = 0; k < n_columns; ++k)
    if (atalla::check_column(columns[k]) || columns[k].length != columns[0].length)
      return ATALLA_INVALID_ARGUMENT;
  if (columns[0].length && !out) return ATALLA_INVALID_ARGUMENT;
  for (int64_t row = 0; row < columns[0].length; ++row)
    out[row] = atalla::fingerprint(columns, n_columns, row);
  return ATALLA_OK;
}

extern "C" int atalla_cpu_numeric_quality_scan(const atalla_column *column, double minimum,
                                               double maximum, atalla_numeric_summary *out) {
  if (!column || !out || atalla::check_column(*column)) return ATALLA_INVALID_ARGUMENT;
  if (minimum != minimum || maximum != maximum || minimum > maximum) return ATALLA_INVALID_ARGUMENT;
  *out = atalla_numeric_summary{};
  for (int64_t row = 0; row < column->length; ++row)
    atalla::classify(*column, row, minimum, maximum, *out);
  return ATALLA_OK;
}
