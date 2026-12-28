#include "internal.cuh"

#include <cuda_fp8.h>
#include <type_traits>

namespace {

// One CTA per output channel. Use the default round-to-nearest-even mode for
// both formats. Zero rows have a unit scale and an all-zero payload.
template <typename W>
__global__ void quantize_rows(const __nv_bfloat16 *__restrict__ src, W *__restrict__ dst,
                              float *__restrict__ scales, int K) {
  constexpr bool fp8 = std::is_same_v<W, uint8_t>;
  constexpr float limit = fp8 ? 448.f : 127.f;
  const int row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(row) * K;
  const int t = threadIdx.x;
  float peak = 0.f;
  for (int k = t; k < K; k += blockDim.x)
    peak = fmaxf(peak, fabsf(__bfloat162float(src[base + k])));

  __shared__ float maxima[8];
#pragma unroll
  for (int d = 16; d; d >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  if ((t & 31) == 0)
    maxima[t / 32] = peak;
  __syncthreads();
  if (t == 0) {
#pragma unroll
    for (int i = 1; i < 8; ++i)
      peak = fmaxf(peak, maxima[i]);
    const float scale = peak == 0.f ? 1.f : peak / limit;
    scales[row] = scale;
    maxima[0] = scale;
  }
  __syncthreads();
  const float scale = maxima[0];
  for (int k = t; k < K; k += blockDim.x) {
    const float x = __bfloat162float(src[base + k]) / scale;
    if constexpr (fp8)
      dst[base + k] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    else
      dst[base + k] = static_cast<int8_t>(__float2int_rn(x));
  }
}

// Reconstruct the same BF16 values in the GEMV registers and GEMM tiles.
// All eight values share one channel scale. Never materialize a second model.
template <typename W>
__device__ __forceinline__ uint4 load_bf16x8(const W *ptr, float scale) {
  if constexpr (std::is_same_v<W, __nv_bfloat16>) {
    return *reinterpret_cast<const uint4 *>(ptr);
  } else {
    const uint2 packed = *reinterpret_cast<const uint2 *>(ptr);
    uint4 result;
    auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f;
      if constexpr (std::is_same_v<W, uint8_t>) {
        const auto bits = reinterpret_cast<const uint16_t *>(&packed)[i];
        f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3)));
      } else {
        const auto *bytes = reinterpret_cast<const int8_t *>(&packed);
        f = make_float2(bytes[2 * i], bytes[2 * i + 1]);
      }
      pairs[i] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    }
    return result;
  }
}

template <typename W>
__global__ void unpack_rows(const W *__restrict__ w, const float *__restrict__ scales,
                            uint4 *__restrict__ dst, int K) {
  const int row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(row) * K;
  const float scale = scales[row];
  for (int i = threadIdx.x; i < K / 8; i += blockDim.x)
    dst[base / 8 + i] = load_bf16x8(w + base + 8 * i, scale);
}

template <int kBatch, typename W>
__global__ void gemv_warp_row_kernel(const __nv_bfloat16 *__restrict__ x, const W *__restrict__ w,
                                     const float *__restrict__ scales, __nv_bfloat16 *__restrict__ out,
                                     int32_t N, int32_t K) {
  const int lane = threadIdx.x;
  const int row = static_cast<int>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= N)
    return;

  const int k_vec = K / 8;
  const W *w_row = w + static_cast<int64_t>(row) * K;
  float scale = 1.f;
  if constexpr (!std::is_same_v<W, __nv_bfloat16>)
    scale = scales[row];

  float acc[kBatch];
#pragma unroll
  for (int m = 0; m < kBatch; ++m)
    acc[m] = 0.0f;

  for (int idx = lane; idx < k_vec; idx += 32) {
    const uint4 wv = load_bf16x8(w_row + 8 * idx, scale);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(w2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }

#pragma unroll
    for (int m = 0; m < kBatch; ++m) {
      const uint4 xv = reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(m) * K)[idx];
      const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(x2[i]);
        acc[m] = fmaf(wf[2 * i], xf.x, acc[m]);
        acc[m] = fmaf(wf[2 * i + 1], xf.y, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kBatch; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, offset);
    if (lane == 0)
      out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(v);
  }
}

int launch_cublaslt_gemm_bf16(cublasLtHandle_t cublaslt, void *workspace, size_t workspace_bytes,
                              const __nv_bfloat16 *x, const __nv_bfloat16 *w, __nv_bfloat16 *out,
                              int32_t M, int32_t N, int32_t K, int32_t ldc, cudaStream_t stream) {
  if (!cublaslt)
    return static_cast<int>(cudaErrorInvalidValue);

  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  auto cleanup = [&]() {
    if (pref)
      cublasLtMatmulPreferenceDestroy(pref);
    if (c_desc)
      cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc)
      cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc)
      cublasLtMatrixLayoutDestroy(a_desc);
    if (op_desc)
      cublasLtMatmulDescDestroy(op_desc);
  };

  cublasOperation_t trans_a = CUBLAS_OP_T;
  cublasOperation_t trans_b = CUBLAS_OP_N;
  const size_t max_ws = workspace ? workspace_bytes : 0;
  cublasStatus_t st = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                                        sizeof(trans_a));
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                                        sizeof(trans_b));
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, ldc);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulPreferenceCreate(&pref);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &max_ws, sizeof(max_ws));
  if (st != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return uinfer::cublas_to_cuda_error(st);
  }

  cublasLtMatmulHeuristicResult_t heuristic{};
  int returned = 0;
  st = cublasLtMatmulAlgoGetHeuristic(cublaslt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1,
                                      &heuristic, &returned);
  if (st != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return uinfer::cublas_to_cuda_error(st);
  }
  if (returned == 0) {
    cleanup();
    return static_cast<int>(cudaErrorNotSupported);
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  st = cublasLtMatmul(cublaslt, op_desc, &alpha, w, a_desc, x, b_desc, &beta, out, c_desc, out,
                      c_desc, &heuristic.algo, workspace, max_ws, stream);
  cleanup();
  return uinfer::cublas_to_cuda_error(st);
}

template <typename W>
int linear(const __nv_bfloat16 *x, const W *w, const float *scales, __nv_bfloat16 *out,
           int M, int N, int K, cublasLtHandle_t handle, void *workspace, size_t workspace_bytes,
           cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0)
    return static_cast<int>(cudaSuccess);
  if (M <= 8 && K % 8 == 0) {
    constexpr int warps = 4;
    const dim3 block(32, warps);
    const dim3 grid((N + warps - 1) / warps);
    switch (M) {
    case 1: gemv_warp_row_kernel<1><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 2: gemv_warp_row_kernel<2><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 3: gemv_warp_row_kernel<3><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 4: gemv_warp_row_kernel<4><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 5: gemv_warp_row_kernel<5><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 6: gemv_warp_row_kernel<6><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 7: gemv_warp_row_kernel<7><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    case 8: gemv_warp_row_kernel<8><<<grid, block, 0, stream>>>(x, w, scales, out, N, K); break;
    }
    return static_cast<int>(cudaGetLastError());
  }
  if constexpr (std::is_same_v<W, __nv_bfloat16>) {
    return launch_cublaslt_gemm_bf16(handle, workspace, workspace_bytes, x, w, out, M, N, K, N,
                                     stream);
  } else {
    // Split the existing session workspace between the current BF16 weight
    // tile and cuBLASLt. Each tile writes its own columns with full output stride.
    constexpr size_t tile_bytes = 8 * 1024 * 1024;
    if (!workspace || workspace_bytes < tile_bytes || K % 8 != 0)
      return static_cast<int>(cudaErrorInvalidValue);
    const int tile_n = static_cast<int>(tile_bytes / (2 * K)) / 128 * 128;
    if (!tile_n)
      return static_cast<int>(cudaErrorInvalidValue);
    auto *tile = static_cast<__nv_bfloat16 *>(workspace);
    auto *scratch = static_cast<uint8_t *>(workspace) + tile_bytes;
    for (int start = 0; start < N; start += tile_n) {
      const int count = min(tile_n, N - start);
      unpack_rows<<<count, 256, 0, stream>>>(w + static_cast<int64_t>(start) * K, scales + start,
                                             reinterpret_cast<uint4 *>(tile), K);
      auto err = cudaGetLastError();
      if (err != cudaSuccess)
        return static_cast<int>(err);
      int status = launch_cublaslt_gemm_bf16(handle, scratch, workspace_bytes - tile_bytes, x,
                                             tile, out + start, M, count, K, N, stream);
      if (status)
        return status;
    }
    return static_cast<int>(cudaSuccess);
  }
}

} // namespace

extern "C" int uinfer_op_linear_bf16(const void *x, const void *w, void *out, int32_t M, int32_t N,
                                     int32_t K, void *cublaslt_handle, void *workspace,
                                     size_t workspace_bytes, void *stream) {
  return linear(static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
                nullptr, static_cast<__nv_bfloat16 *>(out), M, N, K,
                static_cast<cublasLtHandle_t>(cublaslt_handle), workspace, workspace_bytes,
                static_cast<cudaStream_t>(stream));
}

extern "C" int uinfer_op_quantize_w8(const void *src, void *dst, float *scales, int32_t N,
                                     int32_t K, bool fp8, void *stream) {
  const auto *w = static_cast<const __nv_bfloat16 *>(src);
  const auto s = static_cast<cudaStream_t>(stream);
  if (fp8)
    quantize_rows<<<N, 256, 0, s>>>(w, static_cast<uint8_t *>(dst), scales, K);
  else
    quantize_rows<<<N, 256, 0, s>>>(w, static_cast<int8_t *>(dst), scales, K);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int uinfer_op_linear_w8a16(const void *x, const void *w, const float *scales,
                                      void *out, int32_t M, int32_t N, int32_t K, bool fp8,
                                      void *cublaslt_handle, void *workspace, size_t workspace_bytes,
                                      void *stream) {
  auto dispatch = [&](auto *weights) {
    return linear(static_cast<const __nv_bfloat16 *>(x), weights, scales,
                  static_cast<__nv_bfloat16 *>(out), M, N, K,
                  static_cast<cublasLtHandle_t>(cublaslt_handle), workspace, workspace_bytes,
                  static_cast<cudaStream_t>(stream));
  };
  return fp8 ? dispatch(static_cast<const uint8_t *>(w)) : dispatch(static_cast<const int8_t *>(w));
}
