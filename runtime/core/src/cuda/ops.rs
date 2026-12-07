//! Thin, model-independent Rust wrappers for the stateless GPU kernels in `kernels/`.

use std::cmp::Ordering;
use std::ffi::c_void;

use crate::cuda::buffer::GpuBuffer;
use crate::cuda::ctx::CudaCtx;
use crate::cuda::ffi::{self, check_cudart, CudaMemcpyKind};
use crate::error::{Error, ErrorKind, Result};

pub const ATTN_MAX_SPLITS: usize = 16;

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

fn cmp_logit_desc(a: &(f32, i32), b: &(f32, i32)) -> Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

fn sample_row_host(bf16_row: &[u16], p: &SampleRow) -> i64 {
    let vocab_size = bf16_row.len();
    let inv_temp = 1.0f32 / p.temperature;
    let mut max_v = f32::NEG_INFINITY;
    let mut items: Vec<(f32, i32)> = Vec::with_capacity(vocab_size);
    for (i, &bits) in bf16_row.iter().enumerate() {
        let v = bf16_bits_to_f32(bits) * inv_temp;
        if v > max_v {
            max_v = v;
        }
        items.push((v, i as i32));
    }

    if p.top_k > 0 && (p.top_k as usize) < vocab_size {
        let keep = p.top_k as usize;
        items.select_nth_unstable_by(keep, cmp_logit_desc);
        items.truncate(keep);
    }

    if p.top_p > 0.0 && p.top_p < 1.0 {
        items.sort_unstable_by(cmp_logit_desc);
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<f64> = Vec::with_capacity(items.len());
    for &(v, _) in &items {
        let pr = ((v - max_v) as f64).exp();
        probs.push(pr);
        sum += pr;
    }

    let mut active_n = items.len();
    if p.top_p > 0.0 && p.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f64;
        active_n = 0;
        for (i, &pr) in probs.iter().enumerate() {
            cum += pr / sum;
            active_n = i + 1;
            if cum >= p.top_p as f64 {
                break;
            }
        }
        sum = probs[..active_n].iter().sum();
    }

    let target = (p.uniform as f64) * sum;
    let mut acc = 0.0f64;
    for i in 0..active_n {
        acc += probs[i];
        if acc >= target {
            return items[i].1 as i64;
        }
    }
    if active_n > 0 {
        items[active_n - 1].1 as i64
    } else {
        0
    }
}

pub fn sample_batch_bf16(
    ctx: &CudaCtx,
    logits_dev: *const c_void,
    batch: usize,
    vocab_size: usize,
    params: &[SampleRow],
    active: &[bool],
) -> Result<Vec<i64>> {
    if batch == 0 || batch > ctx.max_batch() {
        return Err(Error::with_kind(
            ErrorKind::InvalidInput,
            format!("Invalid batch={batch} for sampling"),
        ));
    }

    let mut out = vec![0i64; batch];
    let any_greedy = (0..batch).any(|b| active[b] && params[b].temperature <= 0.0);
    let any_stochastic = (0..batch).any(|b| active[b] && params[b].temperature > 0.0);

    if any_greedy {
        check_cudart(
            unsafe {
                ffi::uinfer_op_argmax_bf16(
                    logits_dev,
                    ctx.d_argmax_out(),
                    batch as i32,
                    vocab_size as i32,
                    ctx.stream(),
                )
            },
            "argmax_bf16",
        )?;
        let mut greedy = vec![0i64; batch];
        check_cudart(
            unsafe {
                ffi::cudaMemcpyAsync(
                    greedy.as_mut_ptr().cast(),
                    ctx.d_argmax_out().cast(),
                    batch * std::mem::size_of::<i64>(),
                    CudaMemcpyKind::DeviceToHost,
                    ctx.stream(),
                )
            },
            "cudaMemcpyAsync(argmax)",
        )?;
        ctx.sync()?;
        for b in 0..batch {
            if active[b] && params[b].temperature <= 0.0 {
                out[b] = greedy[b];
            }
        }
    }

    if any_stochastic {
        let mut host_row = vec![0u16; vocab_size];
        let row_bytes = vocab_size * std::mem::size_of::<u16>();
        for b in 0..batch {
            if !active[b] || params[b].temperature <= 0.0 {
                continue;
            }
            let row_ptr = unsafe { logits_dev.cast::<u16>().add(b * vocab_size).cast::<c_void>() };
            check_cudart(
                unsafe {
                    ffi::cudaMemcpyAsync(
                        host_row.as_mut_ptr().cast(),
                        row_ptr,
                        row_bytes,
                        CudaMemcpyKind::DeviceToHost,
                        ctx.stream(),
                    )
                },
                "cudaMemcpyAsync(sample_row)",
            )?;
            ctx.sync()?;
            out[b] = sample_row_host(&host_row, &params[b]);
        }
    }

    Ok(out)
}

pub fn copy_logits_bf16_to_f32(
    ctx: &CudaCtx,
    logits_dev: *const c_void,
    batch: usize,
    vocab_size: usize,
) -> Result<Vec<f32>> {
    let n = batch * vocab_size;
    let mut tmp = vec![0u16; n];
    check_cudart(
        unsafe {
            ffi::cudaMemcpyAsync(
                tmp.as_mut_ptr().cast(),
                logits_dev,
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
