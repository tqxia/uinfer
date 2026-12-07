use std::path::Path;

use safetensors::Dtype;

use crate::cuda::GpuBuffer;
use crate::error::Result;
use crate::loader::ShardSet;
use crate::models::qwen3::config::Qwen3Config;

pub struct Qwen3LayerWeights {
    pub input_norm: GpuBuffer,
    pub post_attn_norm: GpuBuffer,
    pub qkv_proj: GpuBuffer, // packed [q(Hq*D) | k(Hkv*D) | v(Hkv*D)]
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub o_proj: GpuBuffer,
    pub mlp_gate_up: GpuBuffer, // packed [gate | up]
    pub mlp_down: GpuBuffer,
}

pub struct Qwen3Weights {
    pub embed_tokens: GpuBuffer,
    pub lm_head: Option<GpuBuffer>,
    pub final_norm: GpuBuffer,
    pub layers: Vec<Qwen3LayerWeights>,
    pub total_weight_bytes: usize,
}

impl Qwen3Weights {
    pub fn lm_head_buf(&self) -> &GpuBuffer {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    pub fn load(dir: &Path, cfg: &Qwen3Config) -> Result<Self> {
        let shards = ShardSet::open(dir, &["model."])?;
        let mut total_bytes = 0usize;
        let mut track = |b: GpuBuffer| -> GpuBuffer {
            total_bytes += b.bytes();
            b
        };

        let embed_tokens = track(shards.upload_exact(
            "embed_tokens.weight",
            Dtype::BF16,
            &[cfg.vocab_size, cfg.hidden_size],
        )?);
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(track(shards.upload_exact(
                "lm_head.weight",
                Dtype::BF16,
                &[cfg.vocab_size, cfg.hidden_size],
            )?))
        };
        let final_norm = track(shards.upload_exact(
            "norm.weight",
            Dtype::BF16,
            &[cfg.hidden_size],
        )?);

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hq = cfg.num_attn_heads;
        let hkv = cfg.num_kv_heads;
        let d = cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = |sub: &str| format!("layers.{i}.{sub}");
            let input_norm =
                track(shards.upload_exact(&p("input_layernorm.weight"), Dtype::BF16, &[h])?);
            let post_attn_norm = track(shards.upload_exact(
                &p("post_attention_layernorm.weight"),
                Dtype::BF16,
                &[h],
            )?);

            let q_n = p("self_attn.q_proj.weight");
            let k_n = p("self_attn.k_proj.weight");
            let v_n = p("self_attn.v_proj.weight");
            let qkv_proj = track(shards.upload_packed_bf16(&[
                (&q_n, &[hq * d, h]),
                (&k_n, &[hkv * d, h]),
                (&v_n, &[hkv * d, h]),
            ])?);
            let q_norm =
                track(shards.upload_exact(&p("self_attn.q_norm.weight"), Dtype::BF16, &[d])?);
            let k_norm =
                track(shards.upload_exact(&p("self_attn.k_norm.weight"), Dtype::BF16, &[d])?);
            let o_proj = track(shards.upload_exact(
                &p("self_attn.o_proj.weight"),
                Dtype::BF16,
                &[h, hq * d],
            )?);

            let gate_n = p("mlp.gate_proj.weight");
            let up_n = p("mlp.up_proj.weight");
            let mlp_gate_up = track(shards.upload_packed_bf16(&[
                (&gate_n, &[inter, h]),
                (&up_n, &[inter, h]),
            ])?);
            let mlp_down =
                track(shards.upload_exact(&p("mlp.down_proj.weight"), Dtype::BF16, &[h, inter])?);

            layers.push(Qwen3LayerWeights {
                input_norm,
                post_attn_norm,
                qkv_proj,
                q_norm,
                k_norm,
                o_proj,
                mlp_gate_up,
                mlp_down,
            });
        }

        Ok(Self {
            embed_tokens,
            lm_head,
            final_norm,
            layers,
            total_weight_bytes: total_bytes,
        })
    }
}
