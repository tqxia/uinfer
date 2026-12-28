use std::path::Path;

use safetensors::Dtype;

use crate::cuda::{GpuBuffer, LinearWeight, WeightFormat};
use crate::error::Result;
use crate::loader::{ShardSet, WeightLoader};
use crate::models::qwen35::config::{LayerKind, Qwen35Config};

pub enum Qwen35MixerWeights {
    LinearAttention {
        in_proj: LinearWeight,  // packed [qkv | z | b | a]
        conv_w: GpuBuffer,      // BF16 [qkv_dim, 4]
        a_log: GpuBuffer,       // F32  [Hv]
        dt_bias: GpuBuffer,     // BF16 [Hv]
        norm_w: GpuBuffer,      // F32  [head_v_dim]
        out_proj: LinearWeight, // [hidden, val_dim]
    },
    FullAttention {
        qkv_proj: LinearWeight, // packed [q_gate | k | v]
        q_norm: GpuBuffer,      // BF16 [head_dim]
        k_norm: GpuBuffer,      // BF16 [head_dim]
        o_proj: LinearWeight,   // [hidden, Hq * D]
    },
}

pub struct Qwen35LayerWeights {
    pub input_norm: GpuBuffer,
    pub post_attn_norm: GpuBuffer,
    pub mlp_gate_up: LinearWeight,
    pub mlp_down: LinearWeight,
    pub mixer: Qwen35MixerWeights,
}

pub struct Qwen35Weights {
    pub embed_tokens: GpuBuffer,
    pub lm_head: Option<GpuBuffer>,
    pub final_norm: GpuBuffer,
    pub layers: Vec<Qwen35LayerWeights>,
    pub total_weight_bytes: usize,
}

impl Qwen35Weights {
    pub fn lm_head_buf(&self) -> &GpuBuffer {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    pub fn load(dir: &Path, cfg: &Qwen35Config, format: WeightFormat) -> Result<Self> {
        let shards = ShardSet::open(dir, &["model.language_model.", "model."])?;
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
        let gdn_qkv = cfg.gdn_qkv_dim();
        let gdn_val = cfg.gdn_val_dim();
        let hv = cfg.linear_num_v_heads;
        let hq = cfg.num_attn_heads;
        let hkv = cfg.num_kv_heads;
        let d = cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for (i, &kind) in cfg.layer_types.iter().enumerate() {
            let p = |sub: &str| format!("layers.{i}.{sub}");
            let input_norm = load.exact(&p("input_layernorm.weight"), Dtype::BF16, &[h])?;
            let post_attn_norm =
                load.exact(&p("post_attention_layernorm.weight"), Dtype::BF16, &[h])?;
            let gate_n = p("mlp.gate_proj.weight");
            let up_n = p("mlp.up_proj.weight");
            let mlp_gate_up = load.linear(&[(&gate_n, &[inter, h]), (&up_n, &[inter, h])])?;
            let mlp_down = load.linear(&[(&p("mlp.down_proj.weight"), &[h, inter])])?;

            let mixer = match kind {
                LayerKind::LinearAttention => {
                    let qkv_n = p("linear_attn.in_proj_qkv.weight");
                    let z_n = p("linear_attn.in_proj_z.weight");
                    let b_n = p("linear_attn.in_proj_b.weight");
                    let a_n = p("linear_attn.in_proj_a.weight");
                    let in_proj = load.linear(&[
                        (&qkv_n, &[gdn_qkv, h]),
                        (&z_n, &[gdn_val, h]),
                        (&b_n, &[hv, h]),
                        (&a_n, &[hv, h]),
                    ])?;
                    let conv_w = load.exact(
                        &p("linear_attn.conv1d.weight"),
                        Dtype::BF16,
                        &[gdn_qkv, 1, cfg.conv_kernel_dim],
                    )?;
                    let a_log = load.exact(&p("linear_attn.A_log"), Dtype::F32, &[hv])?;
                    let dt_bias = load.exact(&p("linear_attn.dt_bias"), Dtype::BF16, &[hv])?;
                    let norm_w = load.exact(
                        &p("linear_attn.norm.weight"),
                        Dtype::F32,
                        &[cfg.linear_head_v_dim],
                    )?;
                    let out_proj =
                        load.linear(&[(&p("linear_attn.out_proj.weight"), &[h, gdn_val])])?;
                    Qwen35MixerWeights::LinearAttention {
                        in_proj,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    }
                }
                LayerKind::FullAttention => {
                    let q_n = p("self_attn.q_proj.weight");
                    let k_n = p("self_attn.k_proj.weight");
                    let v_n = p("self_attn.v_proj.weight");
                    let qkv_proj = load.linear(&[
                        (&q_n, &[2 * hq * d, h]),
                        (&k_n, &[hkv * d, h]),
                        (&v_n, &[hkv * d, h]),
                    ])?;
                    let q_norm = load.exact(&p("self_attn.q_norm.weight"), Dtype::BF16, &[d])?;
                    let k_norm = load.exact(&p("self_attn.k_norm.weight"), Dtype::BF16, &[d])?;
                    let o_proj = load.linear(&[(&p("self_attn.o_proj.weight"), &[h, hq * d])])?;
                    Qwen35MixerWeights::FullAttention {
                        qkv_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    }
                }
            };

            layers.push(Qwen35LayerWeights {
                input_norm,
                post_attn_norm,
                mlp_gate_up,
                mlp_down,
                mixer,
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
