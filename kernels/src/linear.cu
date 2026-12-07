#include "internal.cuh"

namespace {

template <int kBatch, int kWarpsPerBlock>
__global__ void bf16_gemv_warp_row_kernel(const __nv_bfloat16 *__restrict__ x,
                                          const __nv_bfloat16 *__restrict__ w,
                                          __nv_bfloat16 *__restrict__ out, int32_t N, int32_t K) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
  if (row >= N)
    return;

  const int k_vec = K / 8;
  const uint4 *w_row = reinterpret_cast<const uint4 *>(w + static_cast<int64_t>(row) * K);

  float acc[kBatch];
#pragma unroll
  for (int m = 0; m < kBatch; ++m)
    acc[m] = 0.0f;

  for (int idx = lane; idx < k_vec; idx += 32) {
    const uint4 wv = w_row[idx];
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

template <int kBatch>
void dispatch_gemv_batch(const __nv_bfloat16 *x, const __nv_bfloat16 *w, __nv_bfloat16 *out,
                         int32_t N, int32_t K, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const dim3 block(32, kWarps);
  const dim3 grid(static_cast<unsigned int>((N + kWarps - 1) / kWarps));
  bf16_gemv_warp_row_kernel<kBatch, kWarps><<<grid, block, 0, stream>>>(x, w, out, N, K);
}

int launch_cublaslt_gemm_bf16(cublasLtHandle_t cublaslt, void *workspace, size_t workspace_bytes,
                              const __nv_bfloat16 *x, const __nv_bfloat16 *w, __nv_bfloat16 *out,
                              int32_t M, int32_t N, int32_t K, cudaStream_t stream) {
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
    st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);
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

} // namespace

extern "C" int uinfer_op_linear_bf16(const void *x, const void *w, void *out, int32_t M, int32_t N,
                                     int32_t K, void *cublaslt_handle, void *workspace,
                                     size_t workspace_bytes, void *stream) {
  if (M <= 0 || N <= 0 || K <= 0)
    return static_cast<int>(cudaSuccess);
  const auto *x_bf = static_cast<const __nv_bfloat16 *>(x);
  const auto *w_bf = static_cast<const __nv_bfloat16 *>(w);
  auto *out_bf = static_cast<__nv_bfloat16 *>(out);
  const auto cu_stream = static_cast<cudaStream_t>(stream);

  if (M <= 8 && (K % 8) == 0) {
    switch (M) {
    case 1: dispatch_gemv_batch<1>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 2: dispatch_gemv_batch<2>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 3: dispatch_gemv_batch<3>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 4: dispatch_gemv_batch<4>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 5: dispatch_gemv_batch<5>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 6: dispatch_gemv_batch<6>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 7: dispatch_gemv_batch<7>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    case 8: dispatch_gemv_batch<8>(x_bf, w_bf, out_bf, N, K, cu_stream); break;
    default: break;
    }
    return static_cast<int>(cudaGetLastError());
  }
  return launch_cublaslt_gemm_bf16(static_cast<cublasLtHandle_t>(cublaslt_handle), workspace,
                                   workspace_bytes, x_bf, w_bf, out_bf, M, N, K, cu_stream);
}
