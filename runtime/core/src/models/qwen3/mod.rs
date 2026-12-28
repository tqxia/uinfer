pub mod config;
pub mod forward;
pub mod weights;

use std::path::Path;
use std::sync::Arc;

use crate::error::Result;
use crate::WeightFormat;
use crate::model::{ModelBackend, ModelExecutor, ModelMeta, SessionConfig};
use crate::models::qwen3::config::Qwen3Config;
use crate::models::qwen3::forward::Qwen3Executor;
use crate::models::qwen3::weights::Qwen3Weights;

pub struct Qwen3Backend {
    cfg: Qwen3Config,
    weights: Arc<Qwen3Weights>,
    meta: ModelMeta,
}

impl Qwen3Backend {
    pub fn load(
        dir: &Path,
        root_config: &serde_json::Value,
        format: WeightFormat,
    ) -> Result<Box<dyn ModelBackend>> {
        let cfg = Qwen3Config::from_json(dir, root_config)?;
        let weights = Arc::new(Qwen3Weights::load(dir, &cfg, format)?);
        let meta = ModelMeta {
            architecture: "qwen3",
            num_layers: cfg.num_layers,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            eos_token_ids: cfg.eos_token_ids.clone(),
            extra_eos_tokens: &["<|im_end|>"],
            total_weight_bytes: weights.total_weight_bytes,
        };
        Ok(Box::new(Self { cfg, weights, meta }))
    }
}

impl ModelBackend for Qwen3Backend {
    fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    fn open_executor(
        &self,
        scfg: &SessionConfig,
        device_id: i32,
    ) -> Result<Box<dyn ModelExecutor>> {
        Ok(Box::new(Qwen3Executor::new(
            self.cfg.clone(),
            Arc::clone(&self.weights),
            scfg.clone(),
            device_id,
        )?))
    }
}
