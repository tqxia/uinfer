#include "internal.cuh"

#include <cmath>

namespace {

constexpr int kDecWarps = 4;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

template <int kElems>
__device__ __forceinline__ void load_bf16_vec(const __nv_bfloat16 *ptr, float out[kElems]);

template <>
__device__ __forceinline__ void load_bf16_vec<4>(const __nv_bfloat16 *ptr, float out[4]) {
  const uint2 v = *reinterpret_cast<const uint2 *>(ptr);
  const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

template <>
__device__ __forceinline__ void load_bf16_vec<8>(const __nv_bfloat16 *ptr, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4 *>(ptr);
  const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

template <int kElems>
__device__ __forceinline__ void store_bf16_vec(__nv_bfloat16 *ptr, const float in[kElems]);

template <>
__device__ __forceinline__ void store_bf16_vec<4>(__nv_bfloat16 *ptr, const float in[4]) {
  uint2 v;
  __nv_bfloat162 *b2 = reinterpret_cast<__nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 2; ++i)
    b2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  *reinterpret_cast<uint2 *>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_bf16_vec<8>(__nv_bfloat16 *ptr, const float in[8]) {
  uint4 v;
  __nv_bfloat162 *b2 = reinterpret_cast<__nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    b2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  *reinterpret_cast<uint4 *>(ptr) = v;
}

template <int kHeadDim>
__global__ void attention_decode_splitk_stage1_kernel(
    const __nv_bfloat16 *__restrict__ q_buf, const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache, const int32_t *__restrict__ kv_lens,
    const int32_t *__restrict__ q_lens, const int32_t *__restrict__ slot_ids,
    float *__restrict__ partial_o, float *__restrict__ partial_ml, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t max_context, float scale) {
  constexpr int kElems = kHeadDim / 32;
  const int h = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;

  const int q_len = q_lens[b];
  const int kv_len = kv_lens[b];
  const int64_t split_idx =
      (static_cast<int64_t>(b) * num_q_heads + h) * uinfer::kAttnMaxSplits + split;

  if (q_len <= 0 || kv_len <= 0) {
    if (warp == 0 && lane == 0) {
      partial_ml[2 * split_idx + 0] = -INFINITY;
      partial_ml[2 * split_idx + 1] = 0.0f;
    }
    return;
  }

  const int chunk = (kv_len + uinfer::kAttnMaxSplits - 1) / uinfer::kAttnMaxSplits;
  const int p_start = split * chunk;
  const int p_end = (p_start + chunk < kv_len) ? (p_start + chunk) : kv_len;

  if (p_start >= p_end) {
    if (warp == 0 && lane == 0) {
      partial_ml[2 * split_idx + 0] = -INFINITY;
      partial_ml[2 * split_idx + 1] = 0.0f;
    }
    return;
  }

  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const int slot = slot_ids[b];
  const int d_off = lane * kElems;

  float q_reg[kElems];
  load_bf16_vec<kElems>(q_buf + (static_cast<int64_t>(b) * num_q_heads + h) * kHeadDim + d_off,
                        q_reg);

  const int64_t kv_head_base =
      (static_cast<int64_t>(slot) * num_kv_heads + kvh) * max_context * kHeadDim;
  const __nv_bfloat16 *k_base = k_cache + kv_head_base;
  const __nv_bfloat16 *v_base = v_cache + kv_head_base;

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float acc[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    acc[i] = 0.0f;

  for (int p = p_start + warp; p < p_end; p += kDecWarps) {
    float k_reg[kElems];
    load_bf16_vec<kElems>(k_base + static_cast<int64_t>(p) * kHeadDim + d_off, k_reg);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      dot = fmaf(q_reg[i], k_reg[i], dot);
    const float score = warp_reduce_sum(dot) * scale;

    const float m_new = fmaxf(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
    const float p_w = expf(score - m_new);
    l_val = l_val * alpha + p_w;

    float v_reg[kElems];
    load_bf16_vec<kElems>(v_base + static_cast<int64_t>(p) * kHeadDim + d_off, v_reg);
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      acc[i] = acc[i] * alpha + p_w * v_reg[i];
    m_val = m_new;
  }

  __shared__ float smem_m[kDecWarps];
  __shared__ float smem_l[kDecWarps];
  __shared__ float smem_o[kDecWarps][kHeadDim];

  if (lane == 0) {
    smem_m[warp] = m_val;
    smem_l[warp] = l_val;
  }
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    smem_o[warp][d_off + i] = acc[i];
  __syncthreads();

  if (warp == 0) {
    float g_m = -INFINITY;
    for (int w = 0; w < kDecWarps; ++w)
      g_m = fmaxf(g_m, smem_m[w]);

    float g_l = 0.0f;
    float g_o[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      g_o[i] = 0.0f;
    if (g_m > -INFINITY) {
      for (int w = 0; w < kDecWarps; ++w) {
        if (smem_l[w] > 0.0f) {
          const float scale_w = expf(smem_m[w] - g_m);
          g_l += smem_l[w] * scale_w;
#pragma unroll
          for (int i = 0; i < kElems; ++i)
            g_o[i] += smem_o[w][d_off + i] * scale_w;
        }
      }
    }
    if (lane == 0) {
      partial_ml[2 * split_idx + 0] = g_m;
      partial_ml[2 * split_idx + 1] = g_l;
    }
    float *dst = partial_o + split_idx * kHeadDim + d_off;
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      dst[i] = g_o[i];
  }
}

template <int kHeadDim, bool kHasGate>
__global__ void attention_decode_splitk_stage2_kernel(
    const float *__restrict__ partial_o, const float *__restrict__ partial_ml,
    const __nv_bfloat16 *__restrict__ gate_proj_buf, const int32_t *__restrict__ q_lens,
    __nv_bfloat16 *__restrict__ out, int32_t num_q_heads, int32_t gate_proj_stride) {
  constexpr int kElems = kHeadDim / 32;
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int lane = threadIdx.x;
  const int d_off = lane * kElems;

  __nv_bfloat16 *dst = out + (static_cast<int64_t>(b) * num_q_heads + h) * kHeadDim + d_off;
  if (q_lens[b] <= 0) {
    float zeros[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      zeros[i] = 0.0f;
    store_bf16_vec<kElems>(dst, zeros);
    return;
  }

  const int64_t base_split = (static_cast<int64_t>(b) * num_q_heads + h) * uinfer::kAttnMaxSplits;
  float g_m = -INFINITY;
  for (int s = 0; s < uinfer::kAttnMaxSplits; ++s)
    g_m = fmaxf(g_m, partial_ml[2 * (base_split + s) + 0]);

  float g_l = 0.0f;
  float g_o[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    g_o[i] = 0.0f;
  if (g_m > -INFINITY) {
    for (int s = 0; s < uinfer::kAttnMaxSplits; ++s) {
      const float ls = partial_ml[2 * (base_split + s) + 1];
      if (ls > 0.0f) {
        const float w = expf(partial_ml[2 * (base_split + s) + 0] - g_m);
        g_l += ls * w;
        const float *po = partial_o + (base_split + s) * kHeadDim + d_off;
#pragma unroll
        for (int i = 0; i < kElems; ++i)
          g_o[i] += po[i] * w;
      }
    }
  }

  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  float res[kElems];
  if constexpr (kHasGate) {
    float gate[kElems];
    load_bf16_vec<kElems>(gate_proj_buf + static_cast<int64_t>(b) * gate_proj_stride +
                              static_cast<int64_t>(h) * (2 * kHeadDim) + kHeadDim + d_off,
                          gate);
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float attn_bf16 = __bfloat162float(__float2bfloat16(g_o[i] * inv_l));
      const float sig_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate[i]))));
      res[i] = attn_bf16 * sig_bf16;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      res[i] = g_o[i] * inv_l;
  }
  store_bf16_vec<kElems>(dst, res);
}

template <int kHeadDim, bool kHasGate>
__global__ void attention_prefill_kernel(
    const __nv_bfloat16 *__restrict__ q_buf, const __nv_bfloat16 *__restrict__ k_cache,
    const __nv_bfloat16 *__restrict__ v_cache, const __nv_bfloat16 *__restrict__ gate_proj_buf,
    const int32_t *__restrict__ kv_lens, const int32_t *__restrict__ q_lens,
    const int32_t *__restrict__ slot_ids, __nv_bfloat16 *__restrict__ out, int32_t tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t gate_proj_stride, int32_t max_context,
    float scale) {
  constexpr int kElems = kHeadDim / 32;
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int d_off = lane * kElems;

  const int q_len = q_lens[b];
  const int64_t tok = static_cast<int64_t>(b) * tokens + t;
  __nv_bfloat16 *dst = out + (tok * num_q_heads + h) * kHeadDim + d_off;

  if (t >= q_len) {
    if (warp == 0) {
      float zeros[kElems];
#pragma unroll
      for (int i = 0; i < kElems; ++i)
        zeros[i] = 0.0f;
      store_bf16_vec<kElems>(dst, zeros);
    }
    return;
  }

  const int kv_len = kv_lens[b];
  const int kv_end = (kv_len - q_len) + t + 1;
  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const int slot = slot_ids[b];

  float q_reg[kElems];
  load_bf16_vec<kElems>(q_buf + (tok * num_q_heads + h) * kHeadDim + d_off, q_reg);

  const int64_t kv_head_base =
      (static_cast<int64_t>(slot) * num_kv_heads + kvh) * max_context * kHeadDim;
  const __nv_bfloat16 *k_base = k_cache + kv_head_base;
  const __nv_bfloat16 *v_base = v_cache + kv_head_base;

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float acc[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    acc[i] = 0.0f;

  for (int p = warp; p < kv_end; p += kDecWarps) {
    float k_reg[kElems];
    load_bf16_vec<kElems>(k_base + static_cast<int64_t>(p) * kHeadDim + d_off, k_reg);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      dot = fmaf(q_reg[i], k_reg[i], dot);
    const float score = warp_reduce_sum(dot) * scale;

    const float m_new = fmaxf(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
    const float p_w = expf(score - m_new);
    l_val = l_val * alpha + p_w;

    float v_reg[kElems];
    load_bf16_vec<kElems>(v_base + static_cast<int64_t>(p) * kHeadDim + d_off, v_reg);
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      acc[i] = acc[i] * alpha + p_w * v_reg[i];
    m_val = m_new;
  }

  __shared__ float smem_m[kDecWarps];
  __shared__ float smem_l[kDecWarps];
  __shared__ float smem_o[kDecWarps][kHeadDim];

  if (lane == 0) {
    smem_m[warp] = m_val;
    smem_l[warp] = l_val;
  }
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    smem_o[warp][d_off + i] = acc[i];
  __syncthreads();

  if (warp == 0) {
    float g_m = -INFINITY;
    for (int w = 0; w < kDecWarps; ++w)
      g_m = fmaxf(g_m, smem_m[w]);

    float g_l = 0.0f;
    float g_o[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i)
      g_o[i] = 0.0f;
    if (g_m > -INFINITY) {
      for (int w = 0; w < kDecWarps; ++w) {
        if (smem_l[w] > 0.0f) {
          const float scale_w = expf(smem_m[w] - g_m);
          g_l += smem_l[w] * scale_w;
#pragma unroll
          for (int i = 0; i < kElems; ++i)
            g_o[i] += smem_o[w][d_off + i] * scale_w;
        }
      }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float res[kElems];
    if constexpr (kHasGate) {
      float gate[kElems];
      load_bf16_vec<kElems>(gate_proj_buf + tok * gate_proj_stride +
                                static_cast<int64_t>(h) * (2 * kHeadDim) + kHeadDim + d_off,
                            gate);
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float attn_bf16 = __bfloat162float(__float2bfloat16(g_o[i] * inv_l));
        const float sig_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate[i]))));
        res[i] = attn_bf16 * sig_bf16;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kElems; ++i)
        res[i] = g_o[i] * inv_l;
    }
    store_bf16_vec<kElems>(dst, res);
  }
}

template <int kHeadDim>
int dispatch_decode(const __nv_bfloat16 *q, const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                    const __nv_bfloat16 *gate_buf, const int32_t *kv_lens, const int32_t *q_lens,
                    const int32_t *slot_ids, float *po, float *pml, __nv_bfloat16 *out,
                    int32_t batch, int32_t hq, int32_t hkv, int32_t gate_stride, int32_t max_ctx,
                    float scale, cudaStream_t stream) {
  const dim3 grid1(static_cast<unsigned int>(hq), static_cast<unsigned int>(uinfer::kAttnMaxSplits),
                   static_cast<unsigned int>(batch));
  const dim3 block1(32, kDecWarps);
  attention_decode_splitk_stage1_kernel<kHeadDim><<<grid1, block1, 0, stream>>>(
      q, kc, vc, kv_lens, q_lens, slot_ids, po, pml, hq, hkv, max_ctx, scale);
  const cudaError_t err1 = cudaGetLastError();
  if (err1 != cudaSuccess)
    return static_cast<int>(err1);

  const dim3 grid2(static_cast<unsigned int>(hq), static_cast<unsigned int>(batch));
  if (gate_buf != nullptr) {
    attention_decode_splitk_stage2_kernel<kHeadDim, true><<<grid2, 32, 0, stream>>>(
        po, pml, gate_buf, q_lens, out, hq, gate_stride);
  } else {
    attention_decode_splitk_stage2_kernel<kHeadDim, false><<<grid2, 32, 0, stream>>>(
        po, pml, nullptr, q_lens, out, hq, 0);
  }
  return static_cast<int>(cudaGetLastError());
}

template <int kHeadDim>
int dispatch_prefill(const __nv_bfloat16 *q, const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                     const __nv_bfloat16 *gate_buf, const int32_t *kv_lens, const int32_t *q_lens,
                     const int32_t *slot_ids, __nv_bfloat16 *out, int32_t batch, int32_t tokens,
                     int32_t hq, int32_t hkv, int32_t gate_stride, int32_t max_ctx, float scale,
                     cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(hq), static_cast<unsigned int>(tokens),
                  static_cast<unsigned int>(batch));
  const dim3 block(32, kDecWarps);
  if (gate_buf != nullptr) {
    attention_prefill_kernel<kHeadDim, true><<<grid, block, 0, stream>>>(
        q, kc, vc, gate_buf, kv_lens, q_lens, slot_ids, out, tokens, hq, hkv, gate_stride, max_ctx,
        scale);
  } else {
    attention_prefill_kernel<kHeadDim, false><<<grid, block, 0, stream>>>(
        q, kc, vc, nullptr, kv_lens, q_lens, slot_ids, out, tokens, hq, hkv, 0, max_ctx, scale);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int uinfer_op_attention_decode_splitk_bf16(
    const void *q_buf, const void *k_cache, const void *v_cache, const void *gate_proj_buf,
    const int32_t *kv_lens, const int32_t *q_lens, const int32_t *slot_ids, void *partial_o_f32,
    void *partial_ml_f32, void *out, int32_t batch, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t gate_proj_stride, int32_t max_context, float scale, void *stream) {
  const auto *q = static_cast<const __nv_bfloat16 *>(q_buf);
  const auto *kc = static_cast<const __nv_bfloat16 *>(k_cache);
  const auto *vc = static_cast<const __nv_bfloat16 *>(v_cache);
  const auto *gb = static_cast<const __nv_bfloat16 *>(gate_proj_buf);
  auto *po = static_cast<float *>(partial_o_f32);
  auto *pml = static_cast<float *>(partial_ml_f32);
  auto *o = static_cast<__nv_bfloat16 *>(out);
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (head_dim == 128)
    return dispatch_decode<128>(q, kc, vc, gb, kv_lens, q_lens, slot_ids, po, pml, o, batch,
                                num_q_heads, num_kv_heads, gate_proj_stride, max_context, scale,
                                cu_stream);
  if (head_dim == 256)
    return dispatch_decode<256>(q, kc, vc, gb, kv_lens, q_lens, slot_ids, po, pml, o, batch,
                                num_q_heads, num_kv_heads, gate_proj_stride, max_context, scale,
                                cu_stream);
  return static_cast<int>(cudaErrorInvalidValue);
}

int uinfer_op_attention_prefill_bf16(const void *q_buf, const void *k_cache, const void *v_cache,
                                     const void *gate_proj_buf, const int32_t *kv_lens,
                                     const int32_t *q_lens, const int32_t *slot_ids, void *out,
                                     int32_t batch, int32_t tokens, int32_t num_q_heads,
                                     int32_t num_kv_heads, int32_t head_dim,
                                     int32_t gate_proj_stride, int32_t max_context, float scale,
                                     void *stream) {
  const auto *q = static_cast<const __nv_bfloat16 *>(q_buf);
  const auto *kc = static_cast<const __nv_bfloat16 *>(k_cache);
  const auto *vc = static_cast<const __nv_bfloat16 *>(v_cache);
  const auto *gb = static_cast<const __nv_bfloat16 *>(gate_proj_buf);
  auto *o = static_cast<__nv_bfloat16 *>(out);
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (head_dim == 128)
    return dispatch_prefill<128>(q, kc, vc, gb, kv_lens, q_lens, slot_ids, o, batch, tokens,
                                 num_q_heads, num_kv_heads, gate_proj_stride, max_context, scale,
                                 cu_stream);
  if (head_dim == 256)
    return dispatch_prefill<256>(q, kc, vc, gb, kv_lens, q_lens, slot_ids, o, batch, tokens,
                                 num_q_heads, num_kv_heads, gate_proj_stride, max_context, scale,
                                 cu_stream);
  return static_cast<int>(cudaErrorInvalidValue);
}

} // extern "C"
