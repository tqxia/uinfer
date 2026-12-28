use std::path::Path;

use safetensors::Dtype;

use crate::cuda::{GpuBuffer, LinearWeight, WeightFormat};
use crate::error::Result;
use crate::loader::{ShardSet, WeightLoader};
use crate::models::qwen3::config::Qwen3Config;

pub struct Qwen3LayerWeights {
    pub input_norm: GpuBuffer,
    pub post_attn_norm: GpuBuffer,
    pub qkv_proj: LinearWeight, // packed [q(Hq*D) | k(Hkv*D) | v(Hkv*D)]
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub o_proj: LinearWeight,
    pub mlp_gate_up: LinearWeight, // packed [gate | up]
    pub mlp_down: LinearWeight,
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

    pub fn load(dir: &Path, cfg: &Qwen3Config, format: WeightFormat) -> Result<Self> {
        let shards = ShardSet::open(dir, &["model."])?;
        let mut load = WeightLoader::new(shards, format);

        let embed_tokens = load.exact(
            "embed_tokens.weight",
            Dtype::BF16,
            &[cfg.vocab_size, cfg.hidden_size],
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(load.exact(
                "lm_head.weight",
                Dtype::BF16,
                &[cfg.vocab_size, cfg.hidden_size],
            )?)
        };
        let final_norm = load.exact("norm.weight", Dtype::BF16, &[cfg.hidden_size])?;

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hq = cfg.num_attn_heads;
        let hkv = cfg.num_kv_heads;
        let d = cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = |sub: &str| format!("layers.{i}.{sub}");
            let input_norm = load.exact(&p("input_layernorm.weight"), Dtype::BF16, &[h])?;
            let post_attn_norm =
                load.exact(&p("post_attention_layernorm.weight"), Dtype::BF16, &[h])?;

            let q_n = p("self_attn.q_proj.weight");
            let k_n = p("self_attn.k_proj.weight");
            let v_n = p("self_attn.v_proj.weight");
            let qkv_proj = load.linear(&[
                (&q_n, &[hq * d, h]),
                (&k_n, &[hkv * d, h]),
                (&v_n, &[hkv * d, h]),
            ])?;
            let q_norm = load.exact(&p("self_attn.q_norm.weight"), Dtype::BF16, &[d])?;
            let k_norm = load.exact(&p("self_attn.k_norm.weight"), Dtype::BF16, &[d])?;
            let o_proj = load.linear(&[(&p("self_attn.o_proj.weight"), &[h, hq * d])])?;

            let gate_n = p("mlp.gate_proj.weight");
            let up_n = p("mlp.up_proj.weight");
            let mlp_gate_up = load.linear(&[(&gate_n, &[inter, h]), (&up_n, &[inter, h])])?;
            let mlp_down = load.linear(&[(&p("mlp.down_proj.weight"), &[h, inter])])?;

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
            total_weight_bytes: load.bytes,
        })
    }
}
