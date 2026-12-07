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

// Generic fused QKV split + optional Q/K RMSNorm + full/partial RoPE + KV cache write.
//   kHeadDim: 128 (Qwen3/Llama) or 256 (Qwen3.5/Qwen3.8)
//   kHasGate: true -> proj_buf packs [q_gate(2*Hq*D) | k(Hkv*D) | v(Hkv*D)]
//             false -> proj_buf packs [q(Hq*D) | k(Hkv*D) | v(Hkv*D)]
//   kZeroCentered: true -> (1.0 + w) (Qwen3.5); false -> standard w (Qwen3)
template <int kHeadDim, bool kHasGate, bool kZeroCentered>
__global__ void fused_qkv_norm_rope_kv_write_kernel(
    const __nv_bfloat16 *__restrict__ proj_buf, const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w, const float *__restrict__ rope_inv_freq,
    const int32_t *__restrict__ positions, const int32_t *__restrict__ q_lens,
    const int32_t *__restrict__ slot_ids, __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ k_cache, __nv_bfloat16 *__restrict__ v_cache, int32_t tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t rotary_dim, int32_t max_context,
    float eps) {
  constexpr int kWarps = kHeadDim / 32;
  const int head_block = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int d = threadIdx.x;
  const int b = tok / tokens;
  const int t = tok % tokens;
  const int q_len = q_lens[b];

  const int q_mult = kHasGate ? 2 : 1;
  const int64_t q_section = static_cast<int64_t>(q_mult * num_q_heads) * kHeadDim;
  const int64_t proj_stride = q_section + static_cast<int64_t>(2 * num_kv_heads) * kHeadDim;
  const __nv_bfloat16 *prow = proj_buf + static_cast<int64_t>(tok) * proj_stride;

  const bool is_q = head_block < num_q_heads;
  if (t >= q_len) {
    if (is_q) {
      q_out[(static_cast<int64_t>(tok) * num_q_heads + head_block) * kHeadDim + d] =
          __float2bfloat16(0.0f);
    }
    return;
  }

  const int pos = positions[tok];
  const int half = rotary_dim / 2;
  __shared__ __nv_bfloat16 s_normed[kHeadDim];

  const __nv_bfloat16 *src = nullptr;
  const __nv_bfloat16 *nw = nullptr;
  if (is_q) {
    src = prow + static_cast<int64_t>(head_block) * (q_mult * kHeadDim);
    nw = q_norm_w;
  } else {
    const int kvh = head_block - num_q_heads;
    src = prow + q_section + static_cast<int64_t>(kvh) * kHeadDim;
    nw = k_norm_w;
  }

  __nv_bfloat16 normed = src[d];
  if (nw != nullptr) {
    const float x_f = __bfloat162float(normed);
    const float inv_rms =
        rsqrtf(block_reduce_sum<kWarps>(x_f * x_f) / static_cast<float>(kHeadDim) + eps);
    if constexpr (kZeroCentered) {
      normed = __float2bfloat16(x_f * inv_rms * (1.0f + __bfloat162float(nw[d])));
    } else {
      const float n_bf16 = __bfloat162float(__float2bfloat16(x_f * inv_rms));
      normed = __float2bfloat16(n_bf16 * __bfloat162float(nw[d]));
    }
  }
  s_normed[d] = normed;
  __syncthreads();

  __nv_bfloat16 out_val = normed;
  if (d < rotary_dim) {
    const int j = (d < half) ? d : (d - half);
    const float freq = static_cast<float>(pos) * rope_inv_freq[j];
    const float c = __bfloat162float(__float2bfloat16(cosf(freq)));
    const float s = __bfloat162float(__float2bfloat16(sinf(freq)));
    const float x0 = __bfloat162float(s_normed[j]);
    const float x1 = __bfloat162float(s_normed[j + half]);
    const float rot = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    out_val = __float2bfloat16(rot);
  }

  if (is_q) {
    q_out[(static_cast<int64_t>(tok) * num_q_heads + head_block) * kHeadDim + d] = out_val;
  } else {
    const int kvh = head_block - num_q_heads;
    const int slot = slot_ids[b];
    const int64_t kv_idx =
        ((static_cast<int64_t>(slot) * num_kv_heads + kvh) * max_context + pos) * kHeadDim + d;
    k_cache[kv_idx] = out_val;
    const __nv_bfloat16 *v_src =
        prow + q_section + static_cast<int64_t>(num_kv_heads + kvh) * kHeadDim;
    v_cache[kv_idx] = v_src[d];
  }
}

template <int kHeadDim>
void dispatch_rope_kv(const void *proj_buf, const void *q_norm_w, const void *k_norm_w,
                      const void *rope_inv_freq, const int32_t *positions, const int32_t *q_lens,
                      const int32_t *slot_ids, void *q_out, void *k_cache, void *v_cache,
                      int32_t batch, int32_t tokens, int32_t num_q_heads, int32_t num_kv_heads,
                      int32_t rotary_dim, int32_t max_context, float eps, bool has_gate,
                      bool zero_centered, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                  static_cast<unsigned int>(batch * tokens));
  const auto *pb = static_cast<const __nv_bfloat16 *>(proj_buf);
  const auto *qn = static_cast<const __nv_bfloat16 *>(q_norm_w);
  const auto *kn = static_cast<const __nv_bfloat16 *>(k_norm_w);
  const auto *rf = static_cast<const float *>(rope_inv_freq);
  auto *qo = static_cast<__nv_bfloat16 *>(q_out);
  auto *kc = static_cast<__nv_bfloat16 *>(k_cache);
  auto *vc = static_cast<__nv_bfloat16 *>(v_cache);

  if (has_gate && zero_centered) {
    fused_qkv_norm_rope_kv_write_kernel<kHeadDim, true, true><<<grid, kHeadDim, 0, stream>>>(
        pb, qn, kn, rf, positions, q_lens, slot_ids, qo, kc, vc, tokens, num_q_heads, num_kv_heads,
        rotary_dim, max_context, eps);
  } else if (has_gate && !zero_centered) {
    fused_qkv_norm_rope_kv_write_kernel<kHeadDim, true, false><<<grid, kHeadDim, 0, stream>>>(
        pb, qn, kn, rf, positions, q_lens, slot_ids, qo, kc, vc, tokens, num_q_heads, num_kv_heads,
        rotary_dim, max_context, eps);
  } else if (!has_gate && zero_centered) {
    fused_qkv_norm_rope_kv_write_kernel<kHeadDim, false, true><<<grid, kHeadDim, 0, stream>>>(
        pb, qn, kn, rf, positions, q_lens, slot_ids, qo, kc, vc, tokens, num_q_heads, num_kv_heads,
        rotary_dim, max_context, eps);
  } else {
    fused_qkv_norm_rope_kv_write_kernel<kHeadDim, false, false><<<grid, kHeadDim, 0, stream>>>(
        pb, qn, kn, rf, positions, q_lens, slot_ids, qo, kc, vc, tokens, num_q_heads, num_kv_heads,
        rotary_dim, max_context, eps);
  }
}

} // namespace

extern "C" int uinfer_op_qkv_norm_rope_kv_write_bf16(
    const void *proj_buf, const void *q_norm_w, const void *k_norm_w,
    const void *rope_inv_freq_f32, const int32_t *positions, const int32_t *q_lens,
    const int32_t *slot_ids, void *q_out, void *k_cache, void *v_cache, int32_t batch,
    int32_t tokens, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
    int32_t max_context, float eps, bool has_output_gate, bool norm_zero_centered, void *stream) {
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (head_dim == 128) {
    dispatch_rope_kv<128>(proj_buf, q_norm_w, k_norm_w, rope_inv_freq_f32, positions, q_lens,
                          slot_ids, q_out, k_cache, v_cache, batch, tokens, num_q_heads,
                          num_kv_heads, rotary_dim, max_context, eps, has_output_gate,
                          norm_zero_centered, cu_stream);
  } else if (head_dim == 256) {
    dispatch_rope_kv<256>(proj_buf, q_norm_w, k_norm_w, rope_inv_freq_f32, positions, q_lens,
                          slot_ids, q_out, k_cache, v_cache, batch, tokens, num_q_heads,
                          num_kv_heads, rotary_dim, max_context, eps, has_output_gate,
                          norm_zero_centered, cu_stream);
  } else {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaGetLastError());
}
