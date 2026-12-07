use std::path::Path;

use serde::Deserialize;

use crate::error::{require, Error, Result};
use crate::loader::{collect_eos_ids, EosField};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_attn_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub linear_num_k_heads: usize,
    pub linear_num_v_heads: usize,
    pub linear_head_k_dim: usize,
    pub linear_head_v_dim: usize,
    pub conv_kernel_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<i64>,
    pub layer_types: Vec<LayerKind>,
}

impl Qwen35Config {
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.linear_num_k_heads * self.linear_head_k_dim
            + self.linear_num_v_heads * self.linear_head_v_dim
    }

    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_v_heads * self.linear_head_v_dim
    }

    pub fn gdn_packed_dim(&self) -> usize {
        self.gdn_qkv_dim() + self.gdn_val_dim() + 2 * self.linear_num_v_heads
    }

    pub fn attn_packed_dim(&self) -> usize {
        (2 * self.num_attn_heads + 2 * self.num_kv_heads) * self.head_dim
    }

    pub fn from_json(dir: &Path, root: &serde_json::Value) -> Result<Self> {
        let text_val = root.get("text_config").unwrap_or(root);
        let raw: RawTextConfig = serde_json::from_value(text_val.clone())?;

        let layer_types = raw
            .layer_types
            .iter()
            .map(|s| match s.as_str() {
                "linear_attention" => Ok(LayerKind::LinearAttention),
                "full_attention" => Ok(LayerKind::FullAttention),
                other => Err(Error::new(format!("Unsupported Qwen3.5 layer type: {other}"))),
            })
            .collect::<Result<Vec<_>>>()?;

        require(
            layer_types.len() == raw.num_hidden_layers,
            "layer_types length != num_hidden_layers",
        )?;
        require(
            raw.attn_output_gate.unwrap_or(true),
            "Expected attn_output_gate=true for Qwen3.5",
        )?;

        let partial_rotary = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .unwrap_or(1.0);
        let rope_theta = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(raw.rope_theta)
            .unwrap_or(10_000_000.0);
        let rotary_dim = ((raw.head_dim as f64) * partial_rotary).round() as usize;

        require(
            raw.head_dim == 256 && rotary_dim > 0 && rotary_dim <= raw.head_dim && rotary_dim % 2 == 0,
            format!("Unsupported head_dim={} rotary_dim={rotary_dim}", raw.head_dim),
        )?;
        require(
            raw.linear_key_head_dim == 128
                && raw.linear_value_head_dim == 128
                && raw.linear_conv_kernel_dim == 4,
            "GatedDeltaNet kernels require head_k_dim=head_v_dim=128 and conv_kernel_dim=4",
        )?;
        require(
            raw.linear_num_value_heads % raw.linear_num_key_heads == 0,
            "linear_num_value_heads must be divisible by linear_num_key_heads",
        )?;

        let mut eos_token_ids = collect_eos_ids(dir, raw.eos_token_id.as_ref());
        if eos_token_ids.is_empty() {
            eos_token_ids.push(248044);
        }

        let tie_word_embeddings = raw
            .tie_word_embeddings
            .or_else(|| root.get("tie_word_embeddings").and_then(|v| v.as_bool()))
            .unwrap_or(true);

        Ok(Self {
            num_layers: raw.num_hidden_layers,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            vocab_size: raw.vocab_size,
            num_attn_heads: raw.num_attention_heads,
            num_kv_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rotary_dim,
            linear_num_k_heads: raw.linear_num_key_heads,
            linear_num_v_heads: raw.linear_num_value_heads,
            linear_head_k_dim: raw.linear_key_head_dim,
            linear_head_v_dim: raw.linear_value_head_dim,
            conv_kernel_dim: raw.linear_conv_kernel_dim,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: rope_theta as f32,
            tie_word_embeddings,
            eos_token_ids,
            layer_types,
        })
    }
}

#[derive(Debug, Deserialize)]
struct RopeParams {
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: Option<f64>,
    rope_parameters: Option<RopeParams>,
    attn_output_gate: Option<bool>,
    tie_word_embeddings: Option<bool>,
    eos_token_id: Option<EosField>,
    layer_types: Vec<String>,
}
