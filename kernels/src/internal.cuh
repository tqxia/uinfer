#pragma once

#include "uinfer_ops.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace uinfer {

constexpr int kAttnMaxSplits = 16;

inline int cublas_to_cuda_error(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS:
    return static_cast<int>(cudaSuccess);
  case CUBLAS_STATUS_INVALID_VALUE:
    return static_cast<int>(cudaErrorInvalidValue);
  case CUBLAS_STATUS_ALLOC_FAILED:
    return static_cast<int>(cudaErrorMemoryAllocation);
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return static_cast<int>(cudaErrorNotSupported);
  default:
    return static_cast<int>(cudaErrorUnknown);
  }
}

} // namespace uinfer
