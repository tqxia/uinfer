#include "internal.cuh"

#include <cmath>

namespace {

__global__ void argmax_bf16_kernel(const __nv_bfloat16 *__restrict__ logits,
                                   int64_t *__restrict__ out_tokens, int32_t vocab_size) {
  const int b = static_cast<int>(blockIdx.x);
  const __nv_bfloat16 *row = logits + static_cast<int64_t>(b) * vocab_size;

  float best_val = -INFINITY;
  int32_t best_idx = 0;

  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vocab_size;
       i += static_cast<int32_t>(blockDim.x)) {
    const float v = __bfloat162float(row[i]);
    if (v > best_val || (v == best_val && i < best_idx)) {
      best_val = v;
      best_idx = i;
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
    if (ov > best_val || (ov == best_val && oi < best_idx)) {
      best_val = ov;
      best_idx = oi;
    }
  }

  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t idx = (lane < 8) ? s_idx[lane] : vocab_size;
    for (int offset = 4; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      out_tokens[b] = static_cast<int64_t>(idx);
    }
  }
}

} // namespace

extern "C" int uinfer_op_argmax_bf16(const void *logits, int64_t *out_tokens, int32_t batch,
                                     int32_t vocab_size, void *stream) {
  if (batch <= 0 || vocab_size <= 0)
    return static_cast<int>(cudaSuccess);
  argmax_bf16_kernel<<<batch, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(logits), out_tokens, vocab_size);
  return static_cast<int>(cudaGetLastError());
}
