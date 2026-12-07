#include "internal.cuh"

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float smem[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0)
    smem[warp] = v;
  __syncthreads();
  float total = (warp == 0 && lane < kWarps) ? smem[lane] : 0.0f;
  if (warp == 0) {
    total = warp_reduce_sum(total);
    if (lane == 0)
      smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__global__ void embedding_lookup_kernel(const __nv_bfloat16 *__restrict__ embed,
                                        const int64_t *__restrict__ input_ids,
                                        const int32_t *__restrict__ q_lens,
                                        __nv_bfloat16 *__restrict__ out, int32_t tokens,
                                        int32_t hidden) {
  const int row = static_cast<int>(blockIdx.x);
  const int b = row / tokens;
  const int t = row % tokens;
  const bool valid = t < q_lens[b];
  const int64_t token_id = valid ? input_ids[row] : 0;

  const int vec_len = hidden / 8;
  uint4 *dst = reinterpret_cast<uint4 *>(out + static_cast<int64_t>(row) * hidden);
  const uint4 *src =
      valid ? reinterpret_cast<const uint4 *>(embed + token_id * hidden) : nullptr;
  const uint4 zero_v{0, 0, 0, 0};

  for (int i = threadIdx.x; i < vec_len; i += blockDim.x)
    dst[i] = valid ? src[i] : zero_v;
}

template <bool kZeroCentered>
__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                    const __nv_bfloat16 *__restrict__ w,
                                    __nv_bfloat16 *__restrict__ out, int32_t dim, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const __nv_bfloat16 *xr = x + static_cast<int64_t>(row) * dim;
  __nv_bfloat16 *orow = out + static_cast<int64_t>(row) * dim;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(xr[d]);
    sq = fmaf(v, v, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum<8>(sq) / static_cast<float>(dim) + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(xr[d]);
    if constexpr (kZeroCentered) {
      orow[d] = __float2bfloat16(v * inv_rms * (1.0f + __bfloat162float(w[d])));
    } else {
      const float normed_bf16 = __bfloat162float(__float2bfloat16(v * inv_rms));
      orow[d] = __float2bfloat16(normed_bf16 * __bfloat162float(w[d]));
    }
  }
}

template <bool kZeroCentered>
__global__ void fused_add_rmsnorm_bf16_kernel(__nv_bfloat16 *__restrict__ residual,
                                              const __nv_bfloat16 *__restrict__ delta,
                                              const __nv_bfloat16 *__restrict__ w,
                                              __nv_bfloat16 *__restrict__ norm_out, int32_t dim,
                                              float eps) {
  const int row = static_cast<int>(blockIdx.x);
  __nv_bfloat16 *rr = residual + static_cast<int64_t>(row) * dim;
  const __nv_bfloat16 *dr = delta + static_cast<int64_t>(row) * dim;
  __nv_bfloat16 *nr = norm_out + static_cast<int64_t>(row) * dim;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const __nv_bfloat16 sum_bf16 =
        __float2bfloat16(__bfloat162float(rr[d]) + __bfloat162float(dr[d]));
    rr[d] = sum_bf16;
    const float v = __bfloat162float(sum_bf16);
    sq = fmaf(v, v, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum<8>(sq) / static_cast<float>(dim) + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(rr[d]);
    if constexpr (kZeroCentered) {
      nr[d] = __float2bfloat16(v * inv_rms * (1.0f + __bfloat162float(w[d])));
    } else {
      const float normed_bf16 = __bfloat162float(__float2bfloat16(v * inv_rms));
      nr[d] = __float2bfloat16(normed_bf16 * __bfloat162float(w[d]));
    }
  }
}

__global__ void fused_gated_rmsnorm_bf16_kernel(const __nv_bfloat16 *__restrict__ core,
                                                const __nv_bfloat16 *__restrict__ proj_buf,
                                                const float *__restrict__ norm_w_f32,
                                                __nv_bfloat16 *__restrict__ out,
                                                int32_t num_v_heads, int32_t head_v_dim,
                                                int32_t proj_stride, int32_t z_offset, float eps) {
  const int idx = static_cast<int>(blockIdx.x);
  const int tok = idx / num_v_heads;
  const int vh = idx % num_v_heads;
  const int d = threadIdx.x;

  const int64_t elem_off = static_cast<int64_t>(idx) * head_v_dim + d;
  const float x_f = __bfloat162float(core[elem_off]);
  const float inv_rms =
      rsqrtf(block_reduce_sum<4>(x_f * x_f) / static_cast<float>(head_v_dim) + eps);
  const float h_rounded = __bfloat162float(__float2bfloat16(x_f * inv_rms));
  const float h_scaled = norm_w_f32[d] * h_rounded;

  const float z_f = __bfloat162float(
      proj_buf[static_cast<int64_t>(tok) * proj_stride + z_offset + vh * head_v_dim + d]);
  const float silu_z = z_f / (1.0f + expf(-z_f));
  out[elem_off] = __float2bfloat16(h_scaled * silu_z);
}

__global__ void fused_silu_mul_bf16_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                                           __nv_bfloat16 *__restrict__ out, int32_t rows,
                                           int32_t inter_dim) {
  const int64_t total = static_cast<int64_t>(rows) * inter_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int64_t row = idx / inter_dim;
  const int64_t col = idx % inter_dim;
  const __nv_bfloat16 *row_ptr = gate_up + row * (2 * static_cast<int64_t>(inter_dim));
  const float g = __bfloat162float(row_ptr[col]);
  const float u = __bfloat162float(row_ptr[inter_dim + col]);
  const float silu_g = __bfloat162float(__float2bfloat16(g / (1.0f + expf(-g))));
  out[idx] = __float2bfloat16(silu_g * u);
}

__global__ void gather_last_hidden_bf16_kernel(const __nv_bfloat16 *__restrict__ norm_buf,
                                               const int32_t *__restrict__ q_lens,
                                               __nv_bfloat16 *__restrict__ last_out, int32_t tokens,
                                               int32_t hidden) {
  const int b = static_cast<int>(blockIdx.x);
  const int q_len = q_lens[b];
  const int last_t = q_len > 0 ? (q_len - 1) : 0;
  const __nv_bfloat16 *src = norm_buf + (static_cast<int64_t>(b) * tokens + last_t) * hidden;
  __nv_bfloat16 *dst = last_out + static_cast<int64_t>(b) * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x)
    dst[d] = q_len > 0 ? src[d] : __float2bfloat16(0.0f);
}

} // namespace

extern "C" {

int uinfer_op_embedding_lookup_bf16(const void *embed_table, const int64_t *input_ids,
                                    const int32_t *q_lens, void *out, int32_t batch,
                                    int32_t tokens, int32_t hidden, void *stream) {
  const int rows = batch * tokens;
  embedding_lookup_kernel<<<rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(embed_table), input_ids, q_lens,
      static_cast<__nv_bfloat16 *>(out), tokens, hidden);
  return static_cast<int>(cudaGetLastError());
}

int uinfer_op_rmsnorm_bf16(const void *x, const void *w, void *out, int32_t rows, int32_t dim,
                           float eps, bool zero_centered, void *stream) {
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (zero_centered) {
    rmsnorm_bf16_kernel<true><<<rows, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
        static_cast<__nv_bfloat16 *>(out), dim, eps);
  } else {
    rmsnorm_bf16_kernel<false><<<rows, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
        static_cast<__nv_bfloat16 *>(out), dim, eps);
  }
  return static_cast<int>(cudaGetLastError());
}

int uinfer_op_fused_add_rmsnorm_bf16(void *residual, const void *delta, const void *w,
                                     void *norm_out, int32_t rows, int32_t dim, float eps,
                                     bool zero_centered, void *stream) {
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (zero_centered) {
    fused_add_rmsnorm_bf16_kernel<true><<<rows, 256, 0, cu_stream>>>(
        static_cast<__nv_bfloat16 *>(residual), static_cast<const __nv_bfloat16 *>(delta),
        static_cast<const __nv_bfloat16 *>(w), static_cast<__nv_bfloat16 *>(norm_out), dim, eps);
  } else {
    fused_add_rmsnorm_bf16_kernel<false><<<rows, 256, 0, cu_stream>>>(
        static_cast<__nv_bfloat16 *>(residual), static_cast<const __nv_bfloat16 *>(delta),
        static_cast<const __nv_bfloat16 *>(w), static_cast<__nv_bfloat16 *>(norm_out), dim, eps);
  }
  return static_cast<int>(cudaGetLastError());
}

int uinfer_op_silu_mul_bf16(const void *gate_up, void *out, int32_t rows, int32_t inter_dim,
                            void *stream) {
  const int64_t total = static_cast<int64_t>(rows) * inter_dim;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  fused_silu_mul_bf16_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(gate_up), static_cast<__nv_bfloat16 *>(out), rows,
      inter_dim);
  return static_cast<int>(cudaGetLastError());
}

int uinfer_op_gated_rmsnorm_bf16(const void *core, const void *proj_buf, const void *norm_w_f32,
                                 void *out, int32_t rows, int32_t num_v_heads, int32_t head_v_dim,
                                 int32_t proj_stride, int32_t z_offset, float eps, void *stream) {
  const int blocks = rows * num_v_heads;
  fused_gated_rmsnorm_bf16_kernel<<<blocks, head_v_dim, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(core), static_cast<const __nv_bfloat16 *>(proj_buf),
      static_cast<const float *>(norm_w_f32), static_cast<__nv_bfloat16 *>(out), num_v_heads,
      head_v_dim, proj_stride, z_offset, eps);
  return static_cast<int>(cudaGetLastError());
}

int uinfer_op_gather_last_bf16(const void *norm_buf, const int32_t *q_lens, void *last_out,
                               int32_t batch, int32_t tokens, int32_t hidden, void *stream) {
  gather_last_hidden_bf16_kernel<<<batch, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(norm_buf), q_lens,
      static_cast<__nv_bfloat16 *>(last_out), tokens, hidden);
  return static_cast<int>(cudaGetLastError());
}

} // extern "C"
