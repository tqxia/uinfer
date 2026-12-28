#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ----------------------------------------------------------------------------
// Pure, Stateless CUDA Kernel Primitives
//
// - Zero internal state, zero allocations, zero stream syncs.
// - Every function launches asynchronously on caller-supplied `cudaStream_t`
//   (`void *stream`, NULL = default stream) and returns a `cudaError_t` (`int`,
//   0 == cudaSuccess).
// ----------------------------------------------------------------------------

// BF16 linear: out[M, N] = x[M, K] @ w[N, K]^T
//   - M <= 8 and (K % 8) == 0: warp-per-row BF16 GEMV (cublaslt_handle/workspace unused)
//   - otherwise: cuBLASLt BF16 GEMM (FP32 compute) using caller's handle & workspace
int uinfer_op_linear_bf16(const void *x, const void *w, void *out, int32_t M, int32_t N, int32_t K,
                          void *cublaslt_handle, void *workspace, size_t workspace_bytes,
                          void *stream);

// W8A16: BF16 [N,K] -> one E4M3 (fp8=true) or signed INT8 byte per weight,
// with one FP32 dequantization scale per output channel. K must be divisible by 8.
// The linear op consumes BF16 activations and writes BF16 results. For M>8
// reserve at least 8 MiB of workspace for BF16 tiles in addition to cuBLASLt.
int uinfer_op_quantize_w8(const void *src, void *dst, float *scales, int32_t N, int32_t K,
                          bool fp8, void *stream);
int uinfer_op_linear_w8a16(const void *x, const void *w, const float *scales, void *out,
                           int32_t M, int32_t N, int32_t K, bool fp8, void *cublaslt_handle,
                           void *workspace, size_t workspace_bytes, void *stream);

// Embedding lookup: out[b, t, :] = embed_table[input_ids[b, t], :] for t < q_lens[b], else 0
int uinfer_op_embedding_lookup_bf16(const void *embed_table, const int64_t *input_ids,
                                    const int32_t *q_lens, void *out, int32_t batch,
                                    int32_t tokens, int32_t hidden, void *stream);

// RMSNorm:
//   zero_centered=true  (Qwen3.5/Gemma): bf16(x_f * inv_rms * (1.0 + w_f))
//   zero_centered=false (Qwen3/Llama)  : bf16(float(bf16(x_f * inv_rms)) * w_f)
int uinfer_op_rmsnorm_bf16(const void *x, const void *w, void *out, int32_t rows, int32_t dim,
                           float eps, bool zero_centered, void *stream);

// Fused residual = bf16(residual + delta); norm_out = rmsnorm(residual, w)
int uinfer_op_fused_add_rmsnorm_bf16(void *residual, const void *delta, const void *w,
                                     void *norm_out, int32_t rows, int32_t dim, float eps,
                                     bool zero_centered, void *stream);

// Fused SwiGLU from packed gate_up[rows, 2 * inter_dim] -> out[rows, inter_dim]
int uinfer_op_silu_mul_bf16(const void *gate_up, void *out, int32_t rows, int32_t inter_dim,
                            void *stream);

// GDN gated RMSNorm (per-head F32 weight, exact HF BF16 rounding before scale)
int uinfer_op_gated_rmsnorm_bf16(const void *core, const void *proj_buf, const void *norm_w_f32,
                                 void *out, int32_t rows, int32_t num_v_heads, int32_t head_v_dim,
                                 int32_t proj_stride, int32_t z_offset, float eps, void *stream);

// Gather last valid token (t = q_lens[b] - 1) per batch row -> last_out[batch, hidden]
int uinfer_op_gather_last_bf16(const void *norm_buf, const int32_t *q_lens, void *last_out,
                               int32_t batch, int32_t tokens, int32_t hidden, void *stream);

// Fused QKV split + optional Q/K RMSNorm + full/partial RoPE + KV cache write.
//   - head_dim in {128, 256}
//   - has_output_gate=true  -> proj_buf packs [q_gate(2*Hq*D) | k(Hkv*D) | v(Hkv*D)]
//   - has_output_gate=false -> proj_buf packs [q(Hq*D) | k(Hkv*D) | v(Hkv*D)]
//   - q_norm_w / k_norm_w may be NULL to skip Q/K RMSNorm
int uinfer_op_qkv_norm_rope_kv_write_bf16(
    const void *proj_buf, const void *q_norm_w, const void *k_norm_w,
    const void *rope_inv_freq_f32, const int32_t *positions, const int32_t *q_lens,
    const int32_t *slot_ids, void *q_out, void *k_cache, void *v_cache, int32_t batch,
    int32_t tokens, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
    int32_t max_context, float eps, bool has_output_gate, bool norm_zero_centered, void *stream);

// Causal GQA prefill attention (head_dim in {128, 256}, gate_proj_buf nullable).
int uinfer_op_attention_prefill_bf16(const void *q_buf, const void *k_cache, const void *v_cache,
                                     const void *gate_proj_buf, const int32_t *kv_lens,
                                     const int32_t *q_lens, const int32_t *slot_ids, void *out,
                                     int32_t batch, int32_t tokens, int32_t num_q_heads,
                                     int32_t num_kv_heads, int32_t head_dim,
                                     int32_t gate_proj_stride, int32_t max_context, float scale,
                                     void *stream);

// Split-KV GQA decode attention (head_dim in {128, 256}, gate_proj_buf nullable, CUDA-Graph safe).
int uinfer_op_attention_decode_splitk_bf16(
    const void *q_buf, const void *k_cache, const void *v_cache, const void *gate_proj_buf,
    const int32_t *kv_lens, const int32_t *q_lens, const int32_t *slot_ids, void *partial_o_f32,
    void *partial_ml_f32, void *out, int32_t batch, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t gate_proj_stride, int32_t max_context, float scale, void *stream);

// GatedDeltaNet (fused short-seq/decode + BF16x3 Tensor Core chunked prefill + trailing conv shift)
int uinfer_op_deltanet_bf16(const void *qkv, const void *b, const void *a, void *conv,
                            void *state_f32, const void *conv_w, const void *a_log,
                            const void *dt_bias, void *output, const int32_t *cu_q,
                            const int32_t *slot_ids, int32_t batch, int32_t tokens,
                            int32_t key_heads, int32_t value_heads, int32_t qkv_stride,
                            int32_t ba_stride, bool a_log_fp32, bool dt_bias_fp32, bool has_short,
                            bool has_long, bool use_chunked, void *stream);

// Batched GPU greedy argmax over logits[batch, vocab_size] (BF16) -> out_tokens[batch] (int64)
int uinfer_op_argmax_bf16(const void *logits, int64_t *out_tokens, int32_t batch,
                          int32_t vocab_size, void *stream);

// Per-row sampling parameters, copied from the host into kernel launch arguments.
// temperature == 0 selects greedy decoding. top_k == 0 disables truncation.
// uniform is an independent draw in [0,1) from the request's RNG.
typedef struct {
  float temperature;
  float top_p;
  int32_t top_k;
  float uniform;
} uinfer_sample_row;

// Batched BF16 sampling, applying top-k before top-p. The workspace is device
// memory, reusable in stream order. Reserve 1 MiB per row for up to 16 rows.
// rows and active (NULL for all) are host arrays read only during this call.
// Inactive tokens are ignored by the caller.
// Larger batches are processed in groups of 16. Greedy-only calls need no scratch.
int uinfer_op_sample_bf16(const void *logits, int64_t *out_tokens, const uinfer_sample_row *rows,
                           const bool *active, int32_t batch, int32_t vocab_size,
                           void *workspace, size_t workspace_bytes, void *stream);

#ifdef __cplusplus
}
#endif
