use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda::{ops, set_device, CudaCtx};
pub use crate::cuda::SampleRow;
use crate::error::{require_kind, ErrorKind, Result};
use crate::models;

/// Model-independent metadata exposed to runtime/engine, runtime/server, and tools/.
#[derive(Debug, Clone)]
pub struct ModelMeta {
    pub architecture: &'static str,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<i64>,
    pub extra_eos_tokens: &'static [&'static str],
    pub total_weight_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub max_batch: usize,
    pub max_context: usize,
    pub max_prefill_chunk: usize,
    pub enable_cuda_graph: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            max_batch: 8,
            max_context: 4096,
            max_prefill_chunk: 512,
            enable_cuda_graph: true,
        }
    }
}

/// Non-owning view into the executor's device BF16 logits `[batch, vocab_size]`.
#[derive(Debug, Clone, Copy)]
pub struct LogitsView {
    pub ptr: *const c_void,
    pub batch: usize,
    pub vocab_size: usize,
}

/// Validated, packed step arguments passed from generic `Session` into a model's `ModelExecutor`.
pub struct StepInput<'a> {
    pub batch: usize,
    pub tokens: usize,
    pub input_ids: &'a [i64],
    pub positions: &'a [i32],
    pub kv_lens: &'a [i32],
    pub q_lens: &'a [i32],
    pub cu_q: &'a [i32],
    pub slot_ids: &'a [i32],
}

/// Model-specific weights & metadata backend (immutable, thread-safe across sessions).
pub trait ModelBackend: Send + Sync {
    fn meta(&self) -> &ModelMeta;
    fn open_executor(
        &self,
        scfg: &SessionConfig,
        device_id: i32,
    ) -> Result<Box<dyn ModelExecutor>>;
}

/// Model-specific per-session state, workspace, and forward execution.
pub trait ModelExecutor {
    fn cuda_ctx(&self) -> &CudaCtx;
    fn state_bytes(&self) -> usize;
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    fn reset_all(&mut self) -> Result<()>;
    fn forward_step(&mut self, step: &StepInput<'_>) -> Result<LogitsView>;
}

/// Loaded model handle (dispatched automatically by `config.json` `model_type`).
pub struct Model {
    backend: Box<dyn ModelBackend>,
    model_dir: PathBuf,
    device_id: i32,
}

impl Model {
    pub fn load(model_dir: impl AsRef<Path>, device_id: i32) -> Result<Arc<Self>> {
        let dir = model_dir.as_ref().to_path_buf();
        set_device(device_id)?;
        let backend = models::load_backend(&dir)?;
        Ok(Arc::new(Self {
            backend,
            model_dir: dir,
            device_id,
        }))
    }

    pub fn meta(&self) -> &ModelMeta {
        self.backend.meta()
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn open_session(self: &Arc<Self>, scfg: SessionConfig) -> Result<Session> {
        let meta = self.meta();
        require_kind(
            scfg.max_batch >= 1 && scfg.max_batch <= 16,
            ErrorKind::InvalidInput,
            format!("max_batch ({}) must be in 1..=16", scfg.max_batch),
        )?;
        require_kind(
            scfg.max_context >= 1 && scfg.max_context <= meta.max_position_embeddings,
            ErrorKind::InvalidInput,
            format!(
                "max_context ({}) must be in 1..={}",
                scfg.max_context, meta.max_position_embeddings
            ),
        )?;
        require_kind(
            scfg.max_prefill_chunk >= 1 && scfg.max_prefill_chunk <= scfg.max_context,
            ErrorKind::InvalidInput,
            "max_prefill_chunk must be in 1..=max_context",
        )?;

        let executor = self.backend.open_executor(&scfg, self.device_id)?;
        let max_batch = scfg.max_batch;
        Ok(Session {
            model: Arc::clone(self),
            scfg,
            executor,
            slot_positions: vec![0; max_batch],
        })
    }
}

/// Model-independent inference session owning slot tracking, validation, chunking, and sampling.
pub struct Session {
    model: Arc<Model>,
    scfg: SessionConfig,
    executor: Box<dyn ModelExecutor>,
    slot_positions: Vec<usize>,
}

impl Session {
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn meta(&self) -> &ModelMeta {
        self.model.meta()
    }

    pub fn session_config(&self) -> &SessionConfig {
        &self.scfg
    }

    pub fn total_state_bytes(&self) -> usize {
        self.executor.state_bytes()
    }

    pub fn slot_position(&self, slot: usize) -> usize {
        self.slot_positions[slot]
    }

    pub fn sync(&mut self) -> Result<()> {
        self.executor.cuda_ctx().sync()
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        require_kind(
            slot < self.scfg.max_batch,
            ErrorKind::InvalidInput,
            format!("slot {slot} >= max_batch {}", self.scfg.max_batch),
        )?;
        self.sync()?;
        self.executor.reset_slot(slot)?;
        self.slot_positions[slot] = 0;
        Ok(())
    }

    pub fn reset_all(&mut self) -> Result<()> {
        self.sync()?;
        self.executor.reset_all()?;
        self.slot_positions.fill(0);
        Ok(())
    }

    pub fn step_explicit(&mut self, slots: &[usize], rows: &[&[i64]]) -> Result<LogitsView> {
        let batch = slots.len();
        require_kind(
            batch >= 1 && batch <= self.scfg.max_batch && rows.len() == batch,
            ErrorKind::InvalidInput,
            format!("Invalid batch size {batch} (rows={})", rows.len()),
        )?;
        let width = rows.iter().map(|r| r.len()).max().unwrap_or(0).max(1);
        require_kind(
            width <= self.scfg.max_prefill_chunk,
            ErrorKind::InvalidInput,
            format!(
                "Step width {width} exceeds max_prefill_chunk {}",
                self.scfg.max_prefill_chunk
            ),
        )?;

        let vocab = self.meta().vocab_size as i64;
        let mut input_ids = vec![0i64; batch * width];
        let mut positions = vec![0i32; batch * width];
        let mut kv_lens = vec![0i32; batch];
        let mut q_lens = vec![0i32; batch];
        let mut cu_q = vec![0i32; batch + 1];
        let mut slot_ids = vec![0i32; batch];

        for (b, (&slot, &toks)) in slots.iter().zip(rows.iter()).enumerate() {
            require_kind(
                slot < self.scfg.max_batch,
                ErrorKind::InvalidInput,
                format!("slot {slot} out of range"),
            )?;
            let cur_pos = self.slot_positions[slot];
            let new_pos = cur_pos + toks.len();
            require_kind(
                new_pos <= self.scfg.max_context,
                ErrorKind::CapacityExceeded,
                format!(
                    "Slot {slot}: length {new_pos} exceeds max_context {}",
                    self.scfg.max_context
                ),
            )?;
            for (t, &id) in toks.iter().enumerate() {
                require_kind(
                    id >= 0 && id < vocab,
                    ErrorKind::InvalidInput,
                    format!("Token ID {id} out of vocab range 0..{vocab}"),
                )?;
                input_ids[b * width + t] = id;
                positions[b * width + t] = (cur_pos + t) as i32;
            }
            q_lens[b] = toks.len() as i32;
            cu_q[b + 1] = cu_q[b] + q_lens[b];
            kv_lens[b] = new_pos as i32;
            slot_ids[b] = slot as i32;
        }

        let step = StepInput {
            batch,
            tokens: width,
            input_ids: &input_ids,
            positions: &positions,
            kv_lens: &kv_lens,
            q_lens: &q_lens,
            cu_q: &cu_q,
            slot_ids: &slot_ids,
        };
        let logits = self.executor.forward_step(&step)?;

        for (&slot, &toks) in slots.iter().zip(rows.iter()) {
            self.slot_positions[slot] += toks.len();
        }
        Ok(logits)
    }

    pub fn step_slot(&mut self, slot: usize, tokens: &[i64]) -> Result<LogitsView> {
        require_kind(
            !tokens.is_empty(),
            ErrorKind::InvalidInput,
            "step_slot requires at least 1 token",
        )?;
        let chunk_sz = self.scfg.max_prefill_chunk;
        let mut last = None;
        for chunk in tokens.chunks(chunk_sz) {
            last = Some(self.step_explicit(&[slot], &[chunk])?);
        }
        Ok(last.unwrap())
    }

    pub fn step_decode_slots(&mut self, slots: &[usize], tokens: &[i64]) -> Result<LogitsView> {
        require_kind(
            slots.len() == tokens.len() && !slots.is_empty(),
            ErrorKind::InvalidInput,
            "step_decode_slots requires non-empty matching slots and tokens",
        )?;
        let slices: Vec<&[i64]> = tokens.iter().map(std::slice::from_ref).collect();
        self.step_explicit(slots, &slices)
    }

    pub fn sample_batch(
        &mut self,
        logits: &LogitsView,
        params: &[SampleRow],
        active: &[bool],
    ) -> Result<Vec<i64>> {
        require_kind(
            params.len() == logits.batch && active.len() == logits.batch,
            ErrorKind::InvalidInput,
            "sample_batch length mismatch",
        )?;
        ops::sample_batch_bf16(
            self.executor.cuda_ctx(),
            logits.ptr,
            logits.batch,
            logits.vocab_size,
            params,
            active,
        )
    }

    pub fn read_logits_f32(&mut self, logits: &LogitsView) -> Result<Vec<f32>> {
        ops::copy_logits_bf16_to_f32(
            self.executor.cuda_ctx(),
            logits.ptr,
            logits.batch,
            logits.vocab_size,
        )
    }

    pub fn generate_greedy(
        &mut self,
        slot: usize,
        prompt: &[i64],
        max_new_tokens: usize,
        eos_ids: &[i64],
    ) -> Result<Vec<i64>> {
        self.reset_slot(slot)?;
        let greedy = [SampleRow {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            uniform: 0.0,
        }];
        let active = [true];
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut logits = self.step_slot(slot, prompt)?;
        for _ in 0..max_new_tokens {
            let next = self.sample_batch(&logits, &greedy, &active)?[0];
            generated.push(next);
            if eos_ids.contains(&next) || generated.len() >= max_new_tokens {
                break;
            }
            if self.slot_position(slot) >= self.scfg.max_context {
                break;
            }
            logits = self.step_decode_slots(&[slot], &[next])?;
        }
        Ok(generated)
    }
}
