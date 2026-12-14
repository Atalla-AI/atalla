#pragma once
typedef enum atalla_status {
  ATALLA_OK = 0,
  ATALLA_INVALID_ARGUMENT = 1,
  ATALLA_UNSUPPORTED_DEVICE = 2,
  ATALLA_OUT_OF_MEMORY = 3,
  ATALLA_CUDA_ERROR = 4
} atalla_status;
