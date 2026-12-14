// Re-exports the host reference under the real atalla C ABI (host pointers; memory_space="host").
#include "atalla/api.h"
extern "C" int atalla_cpu_row_fingerprint(const atalla_column *, int32_t, uint64_t *);
extern "C" int atalla_cpu_numeric_quality_scan(const atalla_column *, double, double, atalla_numeric_summary *);
extern "C" {
int atalla_abi_version(void) { return ATALLA_CUDA_ABI_VERSION; }
const char *atalla_last_error(void) { return "host reference reported an invalid argument"; }
int atalla_row_fingerprint(const atalla_column *c, int32_t n, uint64_t *out, void *) { return atalla_cpu_row_fingerprint(c, n, out); }
int atalla_numeric_quality_scan(const atalla_column *c, double lo, double hi, atalla_numeric_summary *out, void *) {
  return atalla_cpu_numeric_quality_scan(c, lo, hi, out);
}
}
