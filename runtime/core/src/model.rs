use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use crate::cuda::SampleRow;
use crate::cuda::{ops, set_device, CudaCtx, GpuBuffer, WeightFormat};
use crate::error::{require_kind, Error, ErrorKind, Result};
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

/// Borrows a step's BF16 logits on the GPU, shaped `[batch, vocab_size]`.
///
/// The session reuses its output buffer. Sample or read this view before the
/// next step. Use [`Self::read_f32`] to keep an owned snapshot across steps.
///
/// ```no_run
/// # use uinfer_core::{Result, SampleRow, Session};
/// # fn example(session: &mut Session, row: SampleRow) -> Result<()> {
/// let logits = session.step_slot(0, &[1, 2])?;
/// let token = logits.sample_batch(&[row], &[true])?[0];
/// let snapshot = logits.read_f32()?;
/// let next = session.step_decode_slots(&[0], &[token])?;
/// assert_eq!(snapshot.len(), next.vocab_size());
/// # Ok(())
/// # }
/// ```
///
/// A later step would overwrite the first view, even on a different slot.
///
/// ```compile_fail,E0499
/// # use uinfer_core::{Result, Session};
/// # fn stale(session: &mut Session) -> Result<()> {
/// let first = session.step_slot(0, &[1])?;
/// session.step_slot(1, &[2])?;
/// first.read_f32()?;
/// # Ok(())
/// # }
/// ```
///
/// Resetting a slot also requires exclusive access to the session.
///
/// ```compile_fail,E0499
/// # use uinfer_core::{Result, Session};
/// # fn reset(session: &mut Session) -> Result<()> {
/// let logits = session.step_slot(0, &[1])?;
/// session.reset_slot(0)?;
/// logits.read_f32()?;
/// # Ok(())
/// # }
/// ```
///
/// The view cannot outlive its session.
///
/// ```compile_fail,E0515
/// # use uinfer_core::{LogitsView, Result, Session};
/// fn dangling(mut session: Session) -> Result<LogitsView<'static>> {
///     session.step_slot(0, &[1])
/// }
/// ```
pub struct LogitsView<'a> {
    buffer: &'a GpuBuffer,
    ctx: &'a CudaCtx,
    batch: usize,
    vocab_size: usize,
}

impl std::fmt::Debug for LogitsView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogitsView")
            .field("batch", &self.batch)
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

impl<'a> LogitsView<'a> {
    /// Wrap contiguous BF16 rows produced on `ctx`'s stream. Checks the shape
    /// against the context's batch limit and the allocation's capacity.
    /// The exclusive borrow reserves the output buffer until the view's last use.
    pub fn from_bf16(
        ctx: &'a CudaCtx,
        buffer: &'a mut GpuBuffer,
        batch: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        require_kind(
            (1..=ctx.max_batch()).contains(&batch)
                && batch <= i32::MAX as usize
                && (1..=i32::MAX as usize).contains(&vocab_size)
                && batch
                    .checked_mul(vocab_size)
                    .is_some_and(|n| n <= buffer.bytes() / std::mem::size_of::<u16>()),
            ErrorKind::InvalidInput,
            "Invalid BF16 logits dimensions or insufficient buffer capacity",
        )?;
        Ok(Self {
            buffer,
            ctx,
            batch,
            vocab_size,
        })
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Sample one token per active row. Inactive rows return zero.
    pub fn sample_batch(&self, params: &[SampleRow], active: &[bool]) -> Result<Vec<i64>> {
        require_kind(
            params.len() == self.batch && active.len() == self.batch,
            ErrorKind::InvalidInput,
            "sample_batch length mismatch",
        )?;
        ops::sample_batch_bf16(
            self.ctx,
            self.buffer,
            self.batch,
            self.vocab_size,
            params,
            active,
        )
    }

    /// Copy all rows to an owned, row-major FP32 host buffer.
    pub fn read_f32(&self) -> Result<Vec<f32>> {
        ops::copy_logits_bf16_to_f32(self.ctx, self.buffer, self.batch, self.vocab_size)
    }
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepOutput {
    CacheOnly,
    Logits,
}

/// Model-specific per-session state, workspace, and forward execution.
pub trait ModelExecutor {
    fn cuda_ctx(&self) -> &CudaCtx;
    fn state_bytes(&self) -> usize;
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    fn reset_all(&mut self) -> Result<()>;
    /// Advance persistent model state without generating logits.
    fn prefill_chunk(&mut self, step: &StepInput<'_>) -> Result<()>;
    /// The output borrows the executor, independently of the temporary step inputs.
    fn forward_step(&mut self, step: &StepInput<'_>) -> Result<LogitsView<'_>>;
}

/// Loaded model handle (dispatched automatically by `config.json` `model_type`).
pub struct Model {
    backend: Box<dyn ModelBackend>,
    model_dir: PathBuf,
    device_id: i32,
}

impl Model {
    pub fn load(model_dir: impl AsRef<Path>, device_id: i32) -> Result<Arc<Self>> {
        Self::load_with_format(model_dir, device_id, WeightFormat::Bf16)
    }

    /// Load a BF16 checkpoint and optionally compress its block projections on the GPU.
    pub fn load_with_format(
        model_dir: impl AsRef<Path>,
        device_id: i32,
        format: WeightFormat,
    ) -> Result<Arc<Self>> {
        let dir = model_dir.as_ref().to_path_buf();
        set_device(device_id)?;
        let backend = models::load_backend(&dir, format)?;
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

    /// Consume an intermediate prompt chunk. The next step sees the updated
    /// cache, but no logits are computed or exposed for this chunk.
    pub fn prefill_chunk(&mut self, slots: &[usize], rows: &[&[i64]]) -> Result<()> {
        self.run_step(slots, rows, |executor, step| executor.prefill_chunk(step))
    }

    pub fn step_explicit(&mut self, slots: &[usize], rows: &[&[i64]]) -> Result<LogitsView<'_>> {
        self.run_step(slots, rows, |executor, step| executor.forward_step(step))
    }

    fn run_step<'a, T>(
        &'a mut self,
        slots: &[usize],
        rows: &[&[i64]],
        execute: impl FnOnce(&'a mut dyn ModelExecutor, &StepInput<'_>) -> Result<T>,
    ) -> Result<T> {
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
        let output = execute(self.executor.as_mut(), &step)?;

        for (&slot, &toks) in slots.iter().zip(rows.iter()) {
            self.slot_positions[slot] += toks.len();
        }
        Ok(output)
    }

    pub fn step_slot(&mut self, slot: usize, tokens: &[i64]) -> Result<LogitsView<'_>> {
        // Only the last chunk's view may keep the session borrowed on return.
        let mut chunks = tokens.chunks(self.scfg.max_prefill_chunk);
        let last = chunks.next_back().ok_or_else(|| {
            Error::with_kind(
                ErrorKind::InvalidInput,
                "step_slot requires at least 1 token",
            )
        })?;
        for chunk in chunks {
            self.prefill_chunk(&[slot], &[chunk])?;
        }
        self.step_explicit(&[slot], &[last])
    }

    pub fn step_decode_slots(&mut self, slots: &[usize], tokens: &[i64]) -> Result<LogitsView<'_>> {
        require_kind(
            slots.len() == tokens.len() && !slots.is_empty(),
            ErrorKind::InvalidInput,
            "step_decode_slots requires non-empty matching slots and tokens",
        )?;
        let slices: Vec<&[i64]> = tokens.iter().map(std::slice::from_ref).collect();
        self.step_explicit(slots, &slices)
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
            let next = logits.sample_batch(&greedy, &active)?[0];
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
