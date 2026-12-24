//! Thin, model-independent Rust wrappers for the stateless GPU kernels in `kernels/`.

use std::ffi::c_void;

use crate::cuda::buffer::GpuBuffer;
use crate::cuda::ctx::CudaCtx;
use crate::cuda::ffi::{self, check_cudart, CudaMemcpyKind};
use crate::error::{Error, ErrorKind, Result};

pub const ATTN_MAX_SPLITS: usize = 16;

/// One draw from a row of logits. Temperature zero selects the smallest argmax.
/// Positive temperatures apply top-k (zero disables it), then top-p, using a
/// request-specific uniform variate in [0, 1). Draws walk scores in descending
/// order, with lower token IDs first for ties.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleRow {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub uniform: f32,
}

pub fn build_rope_inv_freq(rotary_dim: usize, rope_theta: f32) -> Result<GpuBuffer> {
    let half = rotary_dim / 2;
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (rotary_dim as f64);
        inv.push((1.0f64 / (rope_theta as f64).powf(exp)) as f32);
    }
    GpuBuffer::from_f32_slice(&inv)
}

pub fn linear_bf16(
    ctx: &CudaCtx,
    x: &GpuBuffer,
    w: &GpuBuffer,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let ws = ctx.cublas_workspace();
    check_cudart(
        unsafe {
            ffi::uinfer_op_linear_bf16(
                x.ptr(),
                w.ptr(),
                out.mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                ctx.cublaslt(),
                ws.mut_ptr(),
                ws.bytes(),
                ctx.stream(),
            )
        },
        "linear_bf16",
    )
}

pub fn embedding_lookup_bf16(
    ctx: &CudaCtx,
    embed_table: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    tokens: usize,
    hidden: usize,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_embedding_lookup_bf16(
                embed_table.ptr(),
                ctx.d_input_ids(),
                ctx.d_q_lens(),
                out.mut_ptr(),
                batch as i32,
                tokens as i32,
                hidden as i32,
                ctx.stream(),
            )
        },
        "embedding_lookup_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bf16(
    ctx: &CudaCtx,
    x: &GpuBuffer,
    w: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    zero_centered: bool,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_rmsnorm_bf16(
                x.ptr(),
                w.ptr(),
                out.mut_ptr(),
                rows as i32,
                dim as i32,
                eps,
                zero_centered,
                ctx.stream(),
            )
        },
        "rmsnorm_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fused_add_rmsnorm_bf16(
    ctx: &CudaCtx,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    w: &GpuBuffer,
    norm_out: &GpuBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    zero_centered: bool,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_fused_add_rmsnorm_bf16(
                residual.mut_ptr(),
                delta.ptr(),
                w.ptr(),
                norm_out.mut_ptr(),
                rows as i32,
                dim as i32,
                eps,
                zero_centered,
                ctx.stream(),
            )
        },
        "fused_add_rmsnorm_bf16",
    )
}

pub fn silu_mul_bf16(
    ctx: &CudaCtx,
    gate_up: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    inter_dim: usize,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_silu_mul_bf16(
                gate_up.ptr(),
                out.mut_ptr(),
                rows as i32,
                inter_dim as i32,
                ctx.stream(),
            )
        },
        "silu_mul_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gated_rmsnorm_bf16(
    ctx: &CudaCtx,
    core: &GpuBuffer,
    proj_buf: &GpuBuffer,
    norm_w_f32: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    num_v_heads: usize,
    head_v_dim: usize,
    proj_stride: usize,
    z_offset: usize,
    eps: f32,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_gated_rmsnorm_bf16(
                core.ptr(),
                proj_buf.ptr(),
                norm_w_f32.ptr(),
                out.mut_ptr(),
                rows as i32,
                num_v_heads as i32,
                head_v_dim as i32,
                proj_stride as i32,
                z_offset as i32,
                eps,
                ctx.stream(),
            )
        },
        "gated_rmsnorm_bf16",
    )
}

pub fn gather_last_bf16(
    ctx: &CudaCtx,
    norm_buf: &GpuBuffer,
    last_out: &GpuBuffer,
    batch: usize,
    tokens: usize,
    hidden: usize,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_gather_last_bf16(
                norm_buf.ptr(),
                ctx.d_q_lens(),
                last_out.mut_ptr(),
                batch as i32,
                tokens as i32,
                hidden as i32,
                ctx.stream(),
            )
        },
        "gather_last_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_norm_rope_kv_write_bf16(
    ctx: &CudaCtx,
    proj_buf: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    rope_inv_freq: &GpuBuffer,
    q_out: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    batch: usize,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    max_context: usize,
    eps: f32,
    has_output_gate: bool,
    norm_zero_centered: bool,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_qkv_norm_rope_kv_write_bf16(
                proj_buf.ptr(),
                q_norm_w.map_or(std::ptr::null(), GpuBuffer::ptr),
                k_norm_w.map_or(std::ptr::null(), GpuBuffer::ptr),
                rope_inv_freq.ptr(),
                ctx.d_positions(),
                ctx.d_q_lens(),
                ctx.d_slot_ids(),
                q_out.mut_ptr(),
                k_cache.mut_ptr(),
                v_cache.mut_ptr(),
                batch as i32,
                tokens as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                rotary_dim as i32,
                max_context as i32,
                eps,
                has_output_gate,
                norm_zero_centered,
                ctx.stream(),
            )
        },
        "qkv_norm_rope_kv_write_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_bf16(
    ctx: &CudaCtx,
    q_buf: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    gate_proj_buf: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gate_proj_stride: usize,
    max_context: usize,
    scale: f32,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_attention_prefill_bf16(
                q_buf.ptr(),
                k_cache.ptr(),
                v_cache.ptr(),
                gate_proj_buf.map_or(std::ptr::null(), GpuBuffer::ptr),
                ctx.d_kv_lens(),
                ctx.d_q_lens(),
                ctx.d_slot_ids(),
                out.mut_ptr(),
                batch as i32,
                tokens as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                gate_proj_stride as i32,
                max_context as i32,
                scale,
                ctx.stream(),
            )
        },
        "attention_prefill_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_decode_splitk_bf16(
    ctx: &CudaCtx,
    q_buf: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    gate_proj_buf: Option<&GpuBuffer>,
    partial_o_f32: &GpuBuffer,
    partial_ml_f32: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gate_proj_stride: usize,
    max_context: usize,
    scale: f32,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_attention_decode_splitk_bf16(
                q_buf.ptr(),
                k_cache.ptr(),
                v_cache.ptr(),
                gate_proj_buf.map_or(std::ptr::null(), GpuBuffer::ptr),
                ctx.d_kv_lens(),
                ctx.d_q_lens(),
                ctx.d_slot_ids(),
                partial_o_f32.mut_ptr(),
                partial_ml_f32.mut_ptr(),
                out.mut_ptr(),
                batch as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                gate_proj_stride as i32,
                max_context as i32,
                scale,
                ctx.stream(),
            )
        },
        "attention_decode_splitk_bf16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_bf16(
    ctx: &CudaCtx,
    qkv: *const c_void,
    b: *const c_void,
    a: *const c_void,
    conv: &GpuBuffer,
    state_f32: &GpuBuffer,
    conv_w: &GpuBuffer,
    a_log: &GpuBuffer,
    dt_bias: &GpuBuffer,
    output: &GpuBuffer,
    batch: usize,
    tokens: usize,
    key_heads: usize,
    value_heads: usize,
    qkv_stride: usize,
    ba_stride: usize,
    a_log_fp32: bool,
    dt_bias_fp32: bool,
    has_short: bool,
    has_long: bool,
    use_chunked: bool,
) -> Result<()> {
    check_cudart(
        unsafe {
            ffi::uinfer_op_deltanet_bf16(
                qkv,
                b,
                a,
                conv.mut_ptr(),
                state_f32.mut_ptr(),
                conv_w.ptr(),
                a_log.ptr(),
                dt_bias.ptr(),
                output.mut_ptr(),
                ctx.d_cu_q(),
                ctx.d_slot_ids(),
                batch as i32,
                tokens as i32,
                key_heads as i32,
                value_heads as i32,
                qkv_stride as i32,
                ba_stride as i32,
                a_log_fp32,
                dt_bias_fp32,
                has_short,
                has_long,
                use_chunked,
                ctx.stream(),
            )
        },
        "deltanet_bf16",
    )
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn sample_batch_bf16(
    ctx: &CudaCtx,
    logits: &GpuBuffer,
    batch: usize,
    vocab_size: usize,
    params: &[SampleRow],
    active: &[bool],
) -> Result<Vec<i64>> {
    let mut out = vec![0i64; batch];
    if !active.iter().any(|&on| on) {
        return Ok(out);
    }
    for (p, &on) in params.iter().zip(active) {
        if !on || p.temperature == 0.0 {
            continue;
        }
        if !p.temperature.is_finite()
            || p.temperature < 0.0
            || !(p.top_p > 0.0 && p.top_p <= 1.0)
            || p.top_k < 0
            || !(0.0..1.0).contains(&p.uniform)
        {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                "Invalid sampling temperature, top_p, top_k, or uniform draw",
            ));
        }
    }

    // Forward and sampling run on the same stream, so the cuBLAS workspace
    // is free for the sampler until the next projection.
    let ws = ctx.cublas_workspace();
    check_cudart(
        unsafe {
            ffi::uinfer_op_sample_bf16(
                logits.ptr(),
                ctx.d_sample_out(),
                params.as_ptr(),
                active.as_ptr(),
                batch as i32,
                vocab_size as i32,
                ws.mut_ptr(),
                ws.bytes(),
                ctx.stream(),
            )
        },
        "sample_bf16",
    )?;
    check_cudart(
        unsafe {
            ffi::cudaMemcpyAsync(
                out.as_mut_ptr().cast(),
                ctx.d_sample_out().cast(),
                std::mem::size_of_val(out.as_slice()),
                CudaMemcpyKind::DeviceToHost,
                ctx.stream(),
            )
        },
        "cudaMemcpyAsync(sampled tokens)",
    )?;
    ctx.sync()?;
    for (token, &on) in out.iter_mut().zip(active) {
        if !on {
            *token = 0;
        }
    }
    Ok(out)
}

pub(crate) fn copy_logits_bf16_to_f32(
    ctx: &CudaCtx,
    logits: &GpuBuffer,
    batch: usize,
    vocab_size: usize,
) -> Result<Vec<f32>> {
    let n = batch * vocab_size;
    let mut tmp = vec![0u16; n];
    check_cudart(
        unsafe {
            ffi::cudaMemcpyAsync(
                tmp.as_mut_ptr().cast(),
                logits.ptr(),
                n * std::mem::size_of::<u16>(),
                CudaMemcpyKind::DeviceToHost,
                ctx.stream(),
            )
        },
        "cudaMemcpyAsync(logits)",
    )?;
    ctx.sync()?;
    Ok(tmp.into_iter().map(bf16_bits_to_f32).collect())
}
