#pragma once
/*
 * Stable C ABI. All column, validity and output pointers are DEVICE pointers
 * owned by the caller; the library never frees or retains them.
 *
 * Streams: work is queued on `stream` (a cudaStream_t, or NULL for the default
 * stream). atalla_row_fingerprint returns before the kernel finishes, so keep
 * buffers alive and synchronize before reading `out` on the host.
 * atalla_numeric_quality_scan synchronizes the stream before returning.
 */
#include <stddef.h>
#include <stdint.h>
#include "atalla/status.h"
#include "atalla/version.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum atalla_type {
  ATALLA_INT32 = 0,
  ATALLA_INT64 = 1,
  ATALLA_UINT32 = 2,
  ATALLA_UINT64 = 3,
  ATALLA_FLOAT32 = 4,
  ATALLA_FLOAT64 = 5
} atalla_type;

typedef struct atalla_column {
  const void *data;        /* contiguous values */
  const uint8_t *validity; /* Arrow bitmap (LSB first, 1 = valid) or NULL */
  int64_t offset;          /* first logical row, applies to data and bitmap */
  int64_t length;          /* logical rows */
  int32_t type;            /* atalla_type */
} atalla_column;

typedef struct atalla_numeric_summary {
  int64_t rows;
  int64_t nulls;
  int64_t nans;
  int64_t positive_infinities;
  int64_t negative_infinities;
  int64_t below_minimum; /* finite and infinite values below `minimum` */
  int64_t above_maximum;
} atalla_numeric_summary;

#define ATALLA_MAX_COLUMNS 64

int atalla_abi_version(void);
const char *atalla_last_error(void);

/* 64-bit fingerprint per row. Equal rows give equal values; unequal rows can
 * collide, so a match is only a duplicate CANDIDATE. */
int atalla_row_fingerprint(const atalla_column *columns, int32_t n_columns,
                           uint64_t *out, void *stream);

/* Range bounds are compared after conversion to double; 64-bit integers above
 * 2^53 are therefore compared approximately. Use +-INFINITY for no bound. */
int atalla_numeric_quality_scan(const atalla_column *column, double minimum,
                                double maximum, atalla_numeric_summary *out,
                                void *stream);

#ifdef __cplusplus
}
#endif
