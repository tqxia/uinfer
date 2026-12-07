use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use minijinja::{Environment, Error as JinjaError, ErrorKind as JinjaErrorKind, Value as JinjaValue};
use serde_json::Value;
use tokenizers::Tokenizer;
use uinfer_core::{Error, ErrorKind, Result};

use crate::types::ChatMessage;

pub struct BundleTokenizer {
    tokenizer: Tokenizer,
    env: Option<Environment<'static>>,
    eos_token_ids: Vec<i64>,
    eos_token_str: Option<String>,
    bos_token_str: Option<String>,
}

fn extract_token_string(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) => Some(s.clone()),
        Value::Object(obj) => obj.get("content").and_then(Value::as_str).map(String::from),
        _ => None,
    }
}

fn compile_chat_template(template_source: String) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> std::result::Result<String, JinjaError> {
            Err(JinjaError::new(JinjaErrorKind::InvalidOperation, message))
        },
    );
    env.add_template_owned("chat".to_string(), template_source)
        .map_err(|e| Error::new(format!("Failed to compile chat template: {e}")))?;
    Ok(env)
}

impl BundleTokenizer {
    pub fn load(model_dir: &Path, config_eos_ids: &[i64], extra_eos_tokens: &[&str]) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            Error::with_kind(
                ErrorKind::Io,
                format!("Failed to load tokenizer {}: {e}", tok_path.display()),
            )
        })?;

        let cfg_path = model_dir.join("tokenizer_config.json");
        let cfg: Value = if cfg_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&cfg_path)?)?
        } else {
            Value::Null
        };

        let eos_token_str = extract_token_string(cfg.get("eos_token"));
        let bos_token_str = extract_token_string(cfg.get("bos_token"));

        let mut eos_token_ids = config_eos_ids.to_vec();
        if let Some(eos_s) = &eos_token_str {
            if let Some(id) = tokenizer.token_to_id(eos_s) {
                let id64 = i64::from(id);
                if !eos_token_ids.contains(&id64) {
                    eos_token_ids.push(id64);
                }
            }
        }
        for &tok_str in extra_eos_tokens {
            if let Some(id) = tokenizer.token_to_id(tok_str) {
                let id64 = i64::from(id);
                if !eos_token_ids.contains(&id64) {
                    eos_token_ids.push(id64);
                }
            }
        }

        let jinja_path = model_dir.join("chat_template.jinja");
        let template_source = if jinja_path.is_file() {
            Some(fs::read_to_string(&jinja_path)?)
        } else {
            cfg.get("chat_template").and_then(Value::as_str).map(String::from)
        };
        let env = match template_source {
            Some(src) => Some(compile_chat_template(src)?),
            None => None,
        };

        Ok(Self {
            tokenizer,
            env,
            eos_token_ids,
            eos_token_str,
            bos_token_str,
        })
    }

    pub fn eos_token_ids(&self) -> &[i64] {
        &self.eos_token_ids
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i64>> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| Error::with_kind(ErrorKind::InvalidInput, format!("Tokenize failed: {e}")))?;
        Ok(enc.get_ids().iter().map(|&id| i64::from(id)).collect())
    }

    pub fn decode(&self, ids: &[i64], skip_special_tokens: bool) -> Result<String> {
        let u32_ids: Vec<u32> = ids.iter().filter_map(|&id| u32::try_from(id).ok()).collect();
        self.tokenizer
            .decode(&u32_ids, skip_special_tokens)
            .map_err(|e| Error::new(format!("Decode failed: {e}")))
    }

    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<String> {
        let env = self.env.as_ref().ok_or_else(|| {
            Error::with_kind(ErrorKind::InvalidInput, "Model has no chat_template")
        })?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| Error::new(format!("Missing chat template: {e}")))?;

        let mut ctx = BTreeMap::<String, JinjaValue>::new();
        let msg_vals: Vec<JinjaValue> = messages
            .iter()
            .map(|m| {
                let mut map = BTreeMap::<String, JinjaValue>::new();
                map.insert("role".to_string(), JinjaValue::from(m.role.as_str()));
                map.insert("content".to_string(), JinjaValue::from(m.content.as_str()));
                JinjaValue::from(map)
            })
            .collect();
        ctx.insert("messages".to_string(), JinjaValue::from(msg_vals));
        ctx.insert(
            "add_generation_prompt".to_string(),
            JinjaValue::from(add_generation_prompt),
        );
        ctx.insert(
            "enable_thinking".to_string(),
            JinjaValue::from(enable_thinking.unwrap_or(false)),
        );
        if let Some(eos) = &self.eos_token_str {
            ctx.insert("eos_token".to_string(), JinjaValue::from(eos.as_str()));
        }
        if let Some(bos) = &self.bos_token_str {
            ctx.insert("bos_token".to_string(), JinjaValue::from(bos.as_str()));
        }
        tmpl.render(JinjaValue::from(ctx))
            .map_err(|e| Error::with_kind(ErrorKind::InvalidInput, format!("Chat template render failed: {e}")))
    }
}

pub enum StreamStep {
    Emit(String),
    Stop(String),
}

pub struct StreamDecoder {
    tokenizer: Option<Arc<BundleTokenizer>>,
    stop_strings: Vec<String>,
    max_stop_bytes: usize,
    tokens: Vec<i64>,
    emitted_bytes: usize,
}

impl StreamDecoder {
    pub fn new(tokenizer: Option<Arc<BundleTokenizer>>, stop_strings: Vec<String>) -> Self {
        let max_stop_bytes = stop_strings.iter().map(String::len).max().unwrap_or(0);
        Self {
            tokenizer,
            stop_strings,
            max_stop_bytes,
            tokens: Vec::new(),
            emitted_bytes: 0,
        }
    }

    pub fn push(&mut self, token_id: i64) -> Result<StreamStep> {
        self.tokens.push(token_id);
        let Some(tok) = &self.tokenizer else {
            return Ok(StreamStep::Emit(String::new()));
        };
        let full = tok.decode(&self.tokens, true)?;
        let pending = &full[self.emitted_bytes.min(full.len())..];

        // Check if any stop string matched in the newly decoded suffix
        for stop in &self.stop_strings {
            if !stop.is_empty() {
                if let Some(pos) = pending.find(stop.as_str()) {
                    let emit = pending[..pos].to_string();
                    self.emitted_bytes = full.len();
                    return Ok(StreamStep::Stop(emit));
                }
            }
        }

        // Hold back trailing bytes that could be an incomplete UTF-8 replacement or stop prefix
        let mut safe_len = pending.len();
        if pending.ends_with('\u{FFFD}') {
            safe_len = pending.trim_end_matches('\u{FFFD}').len();
        }
        if self.max_stop_bytes > 1 && safe_len > 0 {
            let hold = (self.max_stop_bytes - 1).min(safe_len);
            let mut cut = safe_len - hold;
            while cut > 0 && !pending.is_char_boundary(cut) {
                cut -= 1;
            }
            safe_len = cut;
        }
        let emit = pending[..safe_len].to_string();
        self.emitted_bytes += safe_len;
        Ok(StreamStep::Emit(emit))
    }

    pub fn finish(&mut self) -> Result<String> {
        let Some(tok) = &self.tokenizer else {
            return Ok(String::new());
        };
        let full = tok.decode(&self.tokens, true)?;
        let tail = full[self.emitted_bytes.min(full.len())..].to_string();
        self.emitted_bytes = full.len();
        Ok(tail)
    }
}
