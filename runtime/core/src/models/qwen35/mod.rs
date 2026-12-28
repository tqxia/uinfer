pub mod config;
pub mod forward;
pub mod weights;

use std::path::Path;
use std::sync::Arc;

use crate::error::Result;
use crate::WeightFormat;
use crate::model::{ModelBackend, ModelExecutor, ModelMeta, SessionConfig};
use crate::models::qwen35::config::Qwen35Config;
use crate::models::qwen35::forward::Qwen35Executor;
use crate::models::qwen35::weights::Qwen35Weights;

pub struct Qwen35Backend {
    cfg: Qwen35Config,
    weights: Arc<Qwen35Weights>,
    meta: ModelMeta,
}

impl Qwen35Backend {
    pub fn load(
        dir: &Path,
        root_config: &serde_json::Value,
        format: WeightFormat,
    ) -> Result<Box<dyn ModelBackend>> {
        let cfg = Qwen35Config::from_json(dir, root_config)?;
        let weights = Arc::new(Qwen35Weights::load(dir, &cfg, format)?);
        let meta = ModelMeta {
            architecture: "qwen3_5",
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

impl ModelBackend for Qwen35Backend {
    fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    fn open_executor(
        &self,
        scfg: &SessionConfig,
        device_id: i32,
    ) -> Result<Box<dyn ModelExecutor>> {
        Ok(Box::new(Qwen35Executor::new(
            self.cfg.clone(),
            Arc::clone(&self.weights),
            scfg.clone(),
            device_id,
        )?))
    }
}
