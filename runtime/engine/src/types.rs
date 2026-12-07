use serde::{Deserialize, Serialize};
use uinfer_core::{require_kind, Error, ErrorKind, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn validate(&self) -> Result<()> {
        require_kind(
            self.temperature.is_finite() && self.temperature >= 0.0,
            ErrorKind::InvalidInput,
            "temperature must be finite and >= 0",
        )?;
        require_kind(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            ErrorKind::InvalidInput,
            "top_p must be in (0, 1]",
        )?;
        require_kind(
            self.top_k >= 0,
            ErrorKind::InvalidInput,
            "top_k must be >= 0",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

impl Usage {
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens + self.completion_tokens
    }
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt_tokens: Vec<i64>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub stop_token_ids: Vec<i64>,
    pub ignore_eos: bool,
}

#[derive(Debug)]
pub enum GenerateEvent {
    Delta {
        token_id: i64,
        text: String,
    },
    Finished {
        text: String,
        finish_reason: FinishReason,
        usage: Usage,
    },
    Error(Error),
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_id: String,
    pub device_name: String,
    pub max_context: usize,
    pub max_batch: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub cuda_graph: bool,
}
