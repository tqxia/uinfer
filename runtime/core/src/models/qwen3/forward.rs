use std::sync::Arc;

use crate::cuda::{ops, CudaCtx, DecodeGraphCache, GpuBuffer};
use crate::error::Result;
use crate::model::{LogitsView, ModelExecutor, SessionConfig, StepInput, StepOutput};
use crate::models::qwen3::config::Qwen3Config;
use crate::models::qwen3::weights::Qwen3Weights;

struct KvLayerState {
    k_cache: GpuBuffer,
    v_cache: GpuBuffer,
}

struct Qwen3Runtime {
    cfg: Qwen3Config,
    weights: Arc<Qwen3Weights>,
    scfg: SessionConfig,
    ctx: CudaCtx,
    rope_inv_freq: GpuBuffer,
    kv_states: Vec<KvLayerState>,
    kv_slot_bytes: usize,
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

impl Qwen3Runtime {
    fn launch_layers(&self, step: &StepInput<'_>, output: StepOutput) -> Result<()> {
        let batch = step.batch;
        let tokens = step.tokens;
        let c = &self.cfg;
        let rows = batch * tokens;
        let attn_packed = c.attn_packed_dim();
        let attn_scale = 1.0f32 / (c.head_dim as f32).sqrt();

        // 1. Embedding + layer 0 standard RMSNorm (zero_centered = false)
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
            false,
        )?;

        // 2. 28 Full-Attention layers (GQA + Q/K norm + full RoPE, no output gate)
        for i in 0..c.num_layers {
            // Once the last layer updates its persistent state, its output
            // projection, MLP and LM head cannot affect a later prompt chunk.
            let cache_only = i + 1 == c.num_layers && output == StepOutput::CacheOnly;
            let lw = &self.weights.layers[i];
            let kv = &self.kv_states[i];

            ops::linear_bf16(
                &self.ctx,
                &self.norm_buf,
                &lw.qkv_proj,
                &self.proj_buf,
                rows,
                attn_packed,
                c.hidden_size,
            )?;
            ops::qkv_norm_rope_kv_write_bf16(
                &self.ctx,
                &self.proj_buf,
                Some(&lw.q_norm),
                Some(&lw.k_norm),
                &self.rope_inv_freq,
                &self.q_buf,
                &kv.k_cache,
                &kv.v_cache,
                batch,
                tokens,
                c.num_attn_heads,
                c.num_kv_heads,
                c.head_dim,
                c.head_dim, // full RoPE
                self.scfg.max_context,
                c.rms_norm_eps,
                false, // no output gate
                false, // standard RMSNorm
            )?;
            if cache_only {
                return Ok(());
            }
            if tokens == 1 {
                ops::attention_decode_splitk_bf16(
                    &self.ctx,
                    &self.q_buf,
                    &kv.k_cache,
                    &kv.v_cache,
                    None,
                    &self.splitk_partial_o,
                    &self.splitk_partial_ml,
                    &self.mid_buf,
                    batch,
                    c.num_attn_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    0,
                    self.scfg.max_context,
                    attn_scale,
                )?;
            } else {
                ops::attention_prefill_bf16(
                    &self.ctx,
                    &self.q_buf,
                    &kv.k_cache,
                    &kv.v_cache,
                    None,
                    &self.mid_buf,
                    batch,
                    tokens,
                    c.num_attn_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    0,
                    self.scfg.max_context,
                    attn_scale,
                )?;
            }
            ops::linear_bf16(
                &self.ctx,
                &self.mid_buf,
                &lw.o_proj,
                &self.hidden_b,
                rows,
                c.hidden_size,
                c.num_attn_heads * c.head_dim,
            )?;

            ops::fused_add_rmsnorm_bf16(
                &self.ctx,
                &self.hidden_a,
                &self.hidden_b,
                &lw.post_attn_norm,
                &self.norm_buf,
                rows,
                c.hidden_size,
                c.rms_norm_eps,
                false,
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
                false,
            )?;
        }

        // 3. Gather last valid token + LM head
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

pub struct Qwen3Executor {
    rt: Qwen3Runtime,
    graphs: DecodeGraphCache,
}

impl Qwen3Executor {
    pub fn new(
        cfg: Qwen3Config,
        weights: Arc<Qwen3Weights>,
        scfg: SessionConfig,
        device_id: i32,
    ) -> Result<Self> {
        let max_tokens = scfg.max_batch * scfg.max_prefill_chunk;
        let ctx = CudaCtx::new(device_id, scfg.max_batch, max_tokens)?;
        let rope_inv_freq = ops::build_rope_inv_freq(cfg.head_dim, cfg.rope_theta)?;

        let kv_slot_bytes = cfg.num_kv_heads * scfg.max_context * cfg.head_dim * 2;
        let mut kv_states = Vec::with_capacity(cfg.num_layers);
        let mut total_state_bytes = 0usize;
        for _ in 0..cfg.num_layers {
            let k_cache = GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * kv_slot_bytes)?;
            let v_cache = GpuBuffer::alloc_zeroed_on(&ctx, scfg.max_batch * kv_slot_bytes)?;
            total_state_bytes += k_cache.bytes() + v_cache.bytes();
            kv_states.push(KvLayerState { k_cache, v_cache });
        }

        let max_proj = cfg.attn_packed_dim().max(2 * cfg.intermediate_size);
        let attn_out_dim = cfg.num_attn_heads * cfg.head_dim;
        let max_mid = attn_out_dim.max(cfg.intermediate_size);

        let rt = Qwen3Runtime {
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
            kv_states,
            kv_slot_bytes,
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

impl ModelExecutor for Qwen3Executor {
    fn cuda_ctx(&self) -> &CudaCtx {
        &self.rt.ctx
    }

    fn state_bytes(&self) -> usize {
        self.rt.total_state_bytes
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        let sb = self.rt.kv_slot_bytes;
        for kv in &self.rt.kv_states {
            kv.k_cache.zero_range_on(&self.rt.ctx, slot * sb, sb)?;
            kv.v_cache.zero_range_on(&self.rt.ctx, slot * sb, sb)?;
        }
        Ok(())
    }

    fn reset_all(&mut self) -> Result<()> {
        for kv in &self.rt.kv_states {
            kv.k_cache.zero_all_on(&self.rt.ctx)?;
            kv.v_cache.zero_all_on(&self.rt.ctx)?;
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
