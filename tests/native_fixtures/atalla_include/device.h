#pragma once
/* Device checks used by the CUDA translation units. */
#include <cuda_runtime.h>
#include "atalla/status.h"

namespace atalla {
atalla_status fail(atalla_status status, const char *message);
atalla_status fail_cuda(cudaError_t error, const char *where);
/* The binary carries sm_120 code only. */
atalla_status require_sm120();
}  // namespace atalla
