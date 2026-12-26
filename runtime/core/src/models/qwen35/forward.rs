use std::sync::Arc;

use crate::cuda::{ops, CudaCtx, DecodeGraphCache, GpuBuffer};
use crate::error::Result;
use crate::model::{LogitsView, ModelExecutor, SessionConfig, StepInput, StepOutput};
use crate::models::qwen35::config::{LayerKind, Qwen35Config};
use crate::models::qwen35::weights::{Qwen35MixerWeights, Qwen35Weights};

enum LayerState {
    Linear {
        conv: GpuBuffer,
        recurrent: GpuBuffer,
        conv_slot_bytes: usize,
        rec_slot_bytes: usize,
    },
    FullAttn {
        k_cache: GpuBuffer,
        v_cache: GpuBuffer,
        kv_slot_bytes: usize,
    },
}

struct Qwen35Runtime {
    cfg: Qwen35Config,
    weights: Arc<Qwen35Weights>,
    scfg: SessionConfig,
    ctx: CudaCtx,
    rope_inv_freq: GpuBuffer,
    states: Vec<LayerState>,
    total_state_bytes: usize,
    hidden_a: GpuBuffer,
    hidden_b: GpuBuffer,
    norm_buf: GpuBuffer,
    proj_buf: GpuBuffer,
    mid_buf: GpuBuffer,
    q_buf: GpuBuffer,
    last_hidden: GpuBuffer,
    logits: GpuBuffer,
    splitk_partial_o: GpuBuffer,
    splitk_partial_ml: GpuBuffer,
}

impl Qwen35Runtime {
    fn launch_layers(&self, step: &StepInput<'_>, output: StepOutput) -> Result<()> {
        let batch = step.batch;
        let tokens = step.tokens;
        const CHUNK_THRESHOLD: i32 = 16;
        let has_short = step.q_lens.iter().any(|&l| l < CHUNK_THRESHOLD);
        let has_long = step.q_lens.iter().any(|&l| l >= CHUNK_THRESHOLD);
        let use_chunked = self.ctx.sm_major() >= 8 && tokens >= CHUNK_THRESHOLD as usize;
        let c = &self.cfg;
        let rows = batch * tokens;
        let gdn_qkv = c.gdn_qkv_dim();
        let gdn_val = c.gdn_val_dim();
        let gdn_packed = c.gdn_packed_dim();
        let attn_packed = c.attn_packed_dim();
        let attn_scale = 1.0f32 / (c.head_dim as f32).sqrt();

        ops::embedding_lookup_bf16(
            &self.ctx,
            &self.weights.embed_tokens,
            &self.hidden_a,
            batch,
            tokens,
            c.hidden_size,
        )?;
        ops::rmsnorm_bf16(
            &self.ctx,
            &self.hidden_a,
            &self.weights.layers[0].input_norm,
            &self.norm_buf,
            rows,
            c.hidden_size,
            c.rms_norm_eps,
            true,
        )?;

        for i in 0..c.num_layers {
            // Once the last layer updates its persistent state, its output
            // projection, MLP and LM head cannot affect a later prompt chunk.
            let cache_only = i + 1 == c.num_layers && output == StepOutput::CacheOnly;
            let lw = &self.weights.layers[i];
            match (&lw.mixer, &self.states[i]) {
                (
                    Qwen35MixerWeights::LinearAttention {
                        in_proj,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    },
                    LayerState::Linear {
                        conv, recurrent, ..
                    },
                ) => {
                    ops::linear_bf16(
                        &self.ctx,
                        &self.norm_buf,
                        in_proj,
                        &self.proj_buf,
                        rows,
                        gdn_packed,
                        c.hidden_size,
                    )?;
                    let qkv_ptr = self.proj_buf.ptr();
                    let b_ptr = self.proj_buf.offset_ptr((gdn_qkv + gdn_val) * 2);
                    let a_ptr = self
                        .proj_buf
                        .offset_ptr((gdn_qkv + gdn_val + c.linear_num_v_heads) * 2);
                    ops::deltanet_bf16(
                        &self.ctx,
                        qkv_ptr,
                        b_ptr,
                        a_ptr,
                        conv,
                        recurrent,
                        conv_w,
                        a_log,
                        dt_bias,
                        &self.mid_buf,
                        batch,
                        tokens,
                        c.linear_num_k_heads,
                        c.linear_num_v_heads,
                        gdn_packed,
                        gdn_packed,
                        true,
                        false,
                        has_short,
                        has_long,
                        use_chunked,
                    )?;
                    if cache_only {
                        return Ok(());
                    }
                    ops::gated_rmsnorm_bf16(
                        &self.ctx,
                        &self.mid_buf,
                        &self.proj_buf,
                        norm_w,
                        &self.mid_buf,
                        rows,
                        c.linear_num_v_heads,
                        c.linear_head_v_dim,
                        gdn_packed,
                        gdn_qkv,
                        c.rms_norm_eps,
                    )?;
                    ops::linear_bf16(
                        &self.ctx,
                        &self.mid_buf,
                        out_proj,
                        &self.hidden_b,
                        rows,
                        c.hidden_size,
                        gdn_val,
                    )?;
                }
                (
                    Qwen35MixerWeights::FullAttention {
                        qkv_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    },
                    LayerState::FullAttn {
                        k_cache, v_cache, ..
                    },
                ) => {
                    ops::linear_bf16(
                        &self.ctx,
                        &self.norm_buf,
                        qkv_proj,
                        &self.proj_buf,
                        rows,
                        attn_packed,
                        c.hidden_size,
                    )?;
                    ops::qkv_norm_rope_kv_write_bf16(
                        &self.ctx,
                        &self.proj_buf,
                        Some(q_norm),
                        Some(k_norm),
                        &self.rope_inv_freq,
                        &self.q_buf,
                        k_cache,
                        v_cache,
                        batch,
                        tokens,
                        c.num_attn_heads,
                        c.num_kv_heads,
                        c.head_dim,
                        c.rotary_dim,
                        self.scfg.max_context,
                        c.rms_norm_eps,
                        true,
                        true,
                    )?;
                    if cache_only {
                        return Ok(());
                    }
                    if tokens == 1 {
                        ops::attention_decode_splitk_bf16(
                            &self.ctx,
                            &self.q_buf,
                            k_cache,
                            v_cache,
                            Some(&self.proj_buf),
                            &self.splitk_partial_o,
                            &self.splitk_partial_ml,
                            &self.mid_buf,
                            batch,
                            c.num_attn_heads,
                            c.num_kv_heads,
                            c.head_dim,
                            attn_packed,
                            self.scfg.max_context,
                            attn_scale,
                        )?;
                    } else {
                        ops::attention_prefill_bf16(
                            &self.ctx,
                            &self.q_buf,
                            k_cache,
                            v_cache,
                            Some(&self.proj_buf),
                            &self.mid_buf,
                            batch,
                            tokens,
                            c.num_attn_heads,
                            c.num_kv_heads,
                            c.head_dim,
                            attn_packed,
                            self.scfg.max_context,
                            attn_scale,
                        )?;
                    }
                    ops::linear_bf16(
                        &self.ctx,
                        &self.mid_buf,
                        o_proj,
                        &self.hidden_b,
                        rows,
                        c.hidden_size,
                        c.num_attn_heads * c.head_dim,
                    )?;
                }
                _ => unreachable!("mismatched Qwen3.5 layer kind and state"),
            }

            ops::fused_add_rmsnorm_bf16(
                &self.ctx,
                &self.hidden_a,
                &self.hidden_b,
                &lw.post_attn_norm,
                &self.norm_buf,
                rows,
                c.hidden_size,
                c.rms_norm_eps,
                true,
            )?;

            ops::linear_bf16(
                &self.ctx,
                &self.norm_buf,
                &lw.mlp_gate_up,
                &self.proj_buf,
                rows,
                2 * c.intermediate_size,
                c.hidden_size,
            )?;
            ops::silu_mul_bf16(
                &self.ctx,
                &self.proj_buf,
                &self.mid_buf,
                rows,
                c.intermediate_size,
            )?;
            ops::linear_bf16(
                &self.ctx,
                &self.mid_buf,
                &lw.mlp_down,
                &self.hidden_b,
                rows,
                c.hidden_size,
                c.intermediate_size,
            )?;

            let next_norm = if i + 1 < c.num_layers {
                &self.weights.layers[i + 1].input_norm
            } else {
                &self.weights.final_norm
            };
            ops::fused_add_rmsnorm_bf16(
                &self.ctx,
                &self.hidden_a,
                &self.hidden_b,
                next_norm,
                &self.norm_buf,
                rows,
                c.hidden_size,
                c.rms_norm_eps,
                true,
            )?;
        }

        ops::gather_last_bf16(
            &self.ctx,
            &self.norm_buf,
            &self.last_hidden,
            batch,
            tokens,
            c.hidden_size,
        )?;
        ops::linear_bf16(
            &self.ctx,
            &self.last_hidden,
            self.weights.lm_head_buf(),
            &self.logits,
            batch,
            c.vocab_size,
            c.hidden_size,
        )
    }
}

pub struct Qwen35Executor {
    rt: Qwen35Runtime,
    graphs: DecodeGraphCache,
}

impl Qwen35Executor {
    pub fn new(
        cfg: Qwen35Config,
        weights: Arc<Qwen35Weights>,
        scfg: SessionConfig,
        device_id: i32,
    ) -> Result<Self> {
        let max_tokens = scfg.max_batch * scfg.max_prefill_chunk;
        let ctx = CudaCtx::new(device_id, scfg.max_batch, max_tokens)?;
        let rope_inv_freq = ops::build_rope_inv_freq(cfg.rotary_dim, cfg.rope_theta)?;

        let mut states = Vec::with_capacity(cfg.num_layers);
        let mut total_state_bytes = 0usize;
        for &kind in &cfg.layer_types {
            match kind {
                LayerKind::LinearAttention => {
                    let conv_slot_bytes = cfg.gdn_qkv_dim() * cfg.conv_kernel_dim * 2;
                    let rec_slot_bytes =
                        cfg.linear_num_v_heads * cfg.linear_head_k_dim * cfg.linear_head_v_dim * 4;
                    let conv = GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * conv_slot_bytes)?;
                    let recurrent =
                        GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * rec_slot_bytes)?;
                    total_state_bytes += conv.bytes() + recurrent.bytes();
                    states.push(LayerState::Linear {
                        conv,
                        recurrent,
                        conv_slot_bytes,
                        rec_slot_bytes,
                    });
                }
                LayerKind::FullAttention => {
                    let kv_slot_bytes = cfg.num_kv_heads * scfg.max_context * cfg.head_dim * 2;
                    let k_cache = GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * kv_slot_bytes)?;
                    let v_cache = GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * kv_slot_bytes)?;
                    total_state_bytes += k_cache.bytes() + v_cache.bytes();
                    states.push(LayerState::FullAttn {
                        k_cache,
                        v_cache,
                        kv_slot_bytes,
                    });
                }
            }
        }

        let max_proj = cfg
            .gdn_packed_dim()
            .max(cfg.attn_packed_dim())
            .max(2 * cfg.intermediate_size);
        let attn_out_dim = cfg.num_attn_heads * cfg.head_dim;
        let max_mid = cfg.gdn_val_dim().max(attn_out_dim).max(cfg.intermediate_size);

        let rt = Qwen35Runtime {
            hidden_a: GpuBuffer::alloc(max_tokens * cfg.hidden_size * 2)?,
            hidden_b: GpuBuffer::alloc(max_tokens * cfg.hidden_size * 2)?,
            norm_buf: GpuBuffer::alloc(max_tokens * cfg.hidden_size * 2)?,
            proj_buf: GpuBuffer::alloc(max_tokens * max_proj * 2)?,
            mid_buf: GpuBuffer::alloc(max_tokens * max_mid * 2)?,
            q_buf: GpuBuffer::alloc(max_tokens * attn_out_dim * 2)?,
            last_hidden: GpuBuffer::alloc(scfg.max_batch * cfg.hidden_size * 2)?,
            logits: GpuBuffer::alloc(scfg.max_batch * cfg.vocab_size * 2)?,
            splitk_partial_o: GpuBuffer::alloc(
                scfg.max_batch * cfg.num_attn_heads * ops::ATTN_MAX_SPLITS * cfg.head_dim * 4,
            )?,
            splitk_partial_ml: GpuBuffer::alloc(
                scfg.max_batch * cfg.num_attn_heads * ops::ATTN_MAX_SPLITS * 2 * 4,
            )?,
            cfg,
            weights,
            scfg: scfg.clone(),
            ctx,
            rope_inv_freq,
            states,
            total_state_bytes,
        };
        Ok(Self {
            rt,
            graphs: DecodeGraphCache::new(scfg.max_batch),
        })
    }

    fn execute(&mut self, step: &StepInput<'_>, output: StepOutput) -> Result<()> {
        self.rt.ctx.stage_step(
            step.batch,
            step.tokens,
            step.input_ids,
            step.positions,
            step.kv_lens,
            step.q_lens,
            step.cu_q,
            step.slot_ids,
        )?;

        let rt = &self.rt;
        // The per-batch decode graph always includes the LM head.
        if output == StepOutput::Logits && step.tokens == 1 && rt.scfg.enable_cuda_graph {
            self.graphs
                .run_or_capture(&rt.ctx, step.batch, || rt.launch_layers(step, output))
        } else {
            rt.launch_layers(step, output)
        }
    }
}

impl ModelExecutor for Qwen35Executor {
    fn cuda_ctx(&self) -> &CudaCtx {
        &self.rt.ctx
    }

    fn state_bytes(&self) -> usize {
        self.rt.total_state_bytes
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        for st in &self.rt.states {
            match st {
                LayerState::Linear {
                    conv,
                    recurrent,
                    conv_slot_bytes,
                    rec_slot_bytes,
                } => {
                    conv.zero_range_on(&self.rt.ctx, slot * conv_slot_bytes, *conv_slot_bytes)?;
                    recurrent.zero_range_on(&self.rt.ctx, slot * rec_slot_bytes, *rec_slot_bytes)?;
                }
                LayerState::FullAttn {
                    k_cache,
                    v_cache,
                    kv_slot_bytes,
                } => {
                    k_cache.zero_range_on(&self.rt.ctx, slot * kv_slot_bytes, *kv_slot_bytes)?;
                    v_cache.zero_range_on(&self.rt.ctx, slot * kv_slot_bytes, *kv_slot_bytes)?;
                }
            }
        }
        Ok(())
    }

    fn reset_all(&mut self) -> Result<()> {
        for st in &self.rt.states {
            match st {
                LayerState::Linear {
                    conv, recurrent, ..
                } => {
                    conv.zero_all_on(&self.rt.ctx)?;
                    recurrent.zero_all_on(&self.rt.ctx)?;
                }
                LayerState::FullAttn {
                    k_cache, v_cache, ..
                } => {
                    k_cache.zero_all_on(&self.rt.ctx)?;
                    v_cache.zero_all_on(&self.rt.ctx)?;
                }
            }
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, step: &StepInput<'_>) -> Result<()> {
        self.execute(step, StepOutput::CacheOnly)
    }

    fn forward_step(&mut self, step: &StepInput<'_>) -> Result<LogitsView<'_>> {
        self.execute(step, StepOutput::Logits)?;
        LogitsView::from_bf16(
            &self.rt.ctx,
            &mut self.rt.logits,
            step.batch,
            self.rt.cfg.vocab_size,
        )
    }
}
