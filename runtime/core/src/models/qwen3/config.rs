use std::path::Path;

use serde::Deserialize;

use crate::error::{require, Result};
use crate::loader::{collect_eos_ids, EosField};

#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_attn_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<i64>,
}

impl Qwen3Config {
    pub fn attn_packed_dim(&self) -> usize {
        (self.num_attn_heads + 2 * self.num_kv_heads) * self.head_dim
    }

    pub fn from_json(dir: &Path, root: &serde_json::Value) -> Result<Self> {
        let raw: RawQwen3Config = serde_json::from_value(root.clone())?;
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        require(
            head_dim == 128 || head_dim == 256,
            format!("Unsupported Qwen3 head_dim={head_dim} (supported: 128, 256)"),
        )?;
        require(
            !raw.attention_bias.unwrap_or(false),
            "Qwen3 attention_bias=true is not supported yet",
        )?;
        require(
            raw.num_attention_heads % raw.num_key_value_heads == 0,
            "num_attention_heads must be divisible by num_key_value_heads",
        )?;

        let mut eos_token_ids = collect_eos_ids(dir, raw.eos_token_id.as_ref());
        if eos_token_ids.is_empty() {
            eos_token_ids.push(151645);
        }

        Ok(Self {
            num_layers: raw.num_hidden_layers,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            vocab_size: raw.vocab_size,
            num_attn_heads: raw.num_attention_heads,
            num_kv_heads: raw.num_key_value_heads,
            head_dim,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta.unwrap_or(1_000_000.0) as f32,
            tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(true),
            eos_token_ids,
        })
    }
}

#[derive(Debug, Deserialize)]
struct RawQwen3Config {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: Option<f64>,
    attention_bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    eos_token_id: Option<EosField>,
}
