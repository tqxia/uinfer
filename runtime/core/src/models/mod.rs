pub mod qwen3;
pub mod qwen35;

use std::fs;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};
use crate::model::ModelBackend;
use crate::WeightFormat;

/// Inspect `config.json` and dispatch to the matching model family backend.
pub fn load_backend(dir: &Path, format: WeightFormat) -> Result<Box<dyn ModelBackend>> {
    let cfg_path = dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path).map_err(|e| {
        Error::with_kind(
            ErrorKind::Io,
            format!("Failed to read {}: {e}", cfg_path.display()),
        )
    })?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    let model_type = root
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            root.get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .ok_or_else(|| Error::new("Missing model_type in config.json"))?;

    match model_type {
        "qwen3_5" | "qwen3_5_text" => qwen35::Qwen35Backend::load(dir, &root, format),
        "qwen3" => qwen3::Qwen3Backend::load(dir, &root, format),
        other => Err(Error::new(format!(
            "Unsupported model_type {other:?} (supported: qwen3, qwen3_5, qwen3_5_text)"
        ))),
    }
}
