//! Continuous-batching scheduler with round-robin chunked prefill and hole-free active-slot decode.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::mpsc;
use uinfer_core::{require_kind, Error, ErrorKind, LogitsView, Result, SampleRow, Session};

use crate::metrics::EngineMetrics;
use crate::sampler::RequestRng;
use crate::tokenizer::{BundleTokenizer, StreamDecoder, StreamStep};
use crate::types::{FinishReason, GenerateEvent, GenerateRequest, Usage};

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub prefill_chunk_size: usize,
    pub decode_steps_per_prefill_chunk: usize,
    pub max_queued_requests: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            prefill_chunk_size: 512,
            decode_steps_per_prefill_chunk: 1,
            max_queued_requests: 64,
        }
    }
}

/// Abstract GPU execution backend so scheduler logic is exhaustively CPU-testable.
pub trait BatchBackend {
    /// A step may borrow the backend's reusable output buffer.
    type Logits<'a>
    where
        Self: 'a;

    fn max_context(&self) -> usize;
    fn max_prefill(&self) -> usize;
    fn max_batch(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    fn prefill_chunk(&mut self, slot: usize, tokens: &[i64]) -> Result<()>;
    fn step_slot(&mut self, slot: usize, tokens: &[i64]) -> Result<Self::Logits<'_>>;
    fn step_decode_slots(&mut self, slots: &[usize], tokens: &[i64]) -> Result<Self::Logits<'_>>;
    /// Consume the output without borrowing the backend a second time.
    fn sample_batch(
        logits: Self::Logits<'_>,
        params: &[SampleRow],
        active: &[bool],
    ) -> Result<Vec<i64>>;
}

pub struct SessionBackend {
    session: Session,
}

impl SessionBackend {
    pub fn new(session: Session) -> Self {
        Self { session }
    }
}

impl BatchBackend for SessionBackend {
    type Logits<'a> = LogitsView<'a>;

    fn max_context(&self) -> usize {
        self.session.session_config().max_context
    }

    fn max_prefill(&self) -> usize {
        self.session.session_config().max_prefill_chunk
    }

    fn max_batch(&self) -> usize {
        self.session.session_config().max_batch
    }

    fn vocab_size(&self) -> usize {
        self.session.meta().vocab_size
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.session.reset_slot(slot)
    }

    fn prefill_chunk(&mut self, slot: usize, tokens: &[i64]) -> Result<()> {
        self.session.prefill_chunk(&[slot], &[tokens])
    }

    fn step_slot(&mut self, slot: usize, tokens: &[i64]) -> Result<LogitsView<'_>> {
        self.session.step_slot(slot, tokens)
    }

    fn step_decode_slots(&mut self, slots: &[usize], tokens: &[i64]) -> Result<LogitsView<'_>> {
        self.session.step_decode_slots(slots, tokens)
    }

    fn sample_batch(
        logits: Self::Logits<'_>,
        params: &[SampleRow],
        active: &[bool],
    ) -> Result<Vec<i64>> {
        logits.sample_batch(params, active)
    }
}

pub struct PendingRequest {
    pub request: GenerateRequest,
    pub tx: mpsc::UnboundedSender<GenerateEvent>,
}

enum SlotPhase {
    Prefilling { offset: usize, needs_reset: bool },
    Decoding { next_token: i64 },
}

struct SlotEntry {
    request: GenerateRequest,
    eos_ids: Vec<i64>,
    rng: RequestRng,
    decoder: StreamDecoder,
    phase: SlotPhase,
    generated: usize,
    tx: mpsc::UnboundedSender<GenerateEvent>,
}

pub struct Scheduler<B: BatchBackend> {
    backend: B,
    tokenizer: Option<Arc<BundleTokenizer>>,
    default_eos: Vec<i64>,
    config: SchedulerConfig,
    metrics: Arc<EngineMetrics>,
    slots: Vec<Option<SlotEntry>>,
    ever_used: Vec<bool>,
    queue: VecDeque<PendingRequest>,
    next_prefill_slot: usize,
    decodes_since_prefill: usize,
}

impl<B: BatchBackend> Scheduler<B> {
    pub fn new(
        backend: B,
        tokenizer: Option<Arc<BundleTokenizer>>,
        default_eos: Vec<i64>,
        config: SchedulerConfig,
        metrics: Arc<EngineMetrics>,
    ) -> Self {
        let num_slots = backend.max_batch();
        Self {
            backend,
            tokenizer,
            default_eos,
            config,
            metrics,
            slots: (0..num_slots).map(|_| None).collect(),
            ever_used: vec![false; num_slots],
            queue: VecDeque::new(),
            next_prefill_slot: 0,
            decodes_since_prefill: 0,
        }
    }

    pub fn has_work(&self) -> bool {
        !self.queue.is_empty() || self.slots.iter().any(Option::is_some)
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    fn sync_gauges(&self) {
        self.metrics.set_gauges(self.active_slots(), self.queue.len());
    }

    pub fn submit(&mut self, pending: PendingRequest) -> Result<()> {
        let req = &pending.request;
        req.sampling.validate()?;
        require_kind(
            !req.prompt_tokens.is_empty(),
            ErrorKind::InvalidInput,
            "Prompt must contain at least 1 token",
        )?;
        require_kind(
            req.max_tokens >= 1,
            ErrorKind::InvalidInput,
            "max_tokens must be >= 1",
        )?;
        let vocab = self.backend.vocab_size() as i64;
        for &id in &req.prompt_tokens {
            require_kind(
                id >= 0 && id < vocab,
                ErrorKind::InvalidInput,
                format!("Token ID {id} out of range 0..{vocab}"),
            )?;
        }
        let cap = self.backend.max_context();
        let total = req.prompt_tokens.len().saturating_add(req.max_tokens);
        require_kind(
            total <= cap,
            ErrorKind::CapacityExceeded,
            format!(
                "Prompt ({}) + max_tokens ({}) exceeds max_context ({cap})",
                req.prompt_tokens.len(),
                req.max_tokens
            ),
        )?;
        require_kind(
            self.queue.len() < self.config.max_queued_requests,
            ErrorKind::QueueFull,
            "Request queue is full",
        )?;

        self.queue.push_back(pending);
        self.sync_gauges();
        Ok(())
    }

    pub fn abort_all(&mut self, msg: &str) {
        while let Some(p) = self.queue.pop_front() {
            let _ = p.tx.send(GenerateEvent::Error(Error::new(msg)));
        }
        for slot in &mut self.slots {
            if let Some(entry) = slot.take() {
                let _ = entry.tx.send(GenerateEvent::Error(Error::new(msg)));
            }
        }
        self.sync_gauges();
    }

    pub fn step(&mut self) -> Result<bool> {
        self.reap_cancelled();
        self.admit_waiting();

        // Start after the last served slot so a newly refilled slot cannot monopolize prefill.
        let prefill_slot = (self.next_prefill_slot..self.slots.len())
            .chain(0..self.next_prefill_slot)
            .find(|&i| {
                matches!(
                    self.slots[i],
                    Some(SlotEntry {
                        phase: SlotPhase::Prefilling { .. },
                        ..
                    })
                )
            });
        let has_decode = self.slots.iter().any(|s| {
            matches!(s, Some(SlotEntry { phase: SlotPhase::Decoding { .. }, .. }))
        });

        let run_prefill = match (prefill_slot, has_decode) {
            (Some(_), false) => true,
            (Some(_), true) => {
                self.decodes_since_prefill >= self.config.decode_steps_per_prefill_chunk
            }
            (None, true) => false,
            (None, false) => return Ok(false),
        };

        if run_prefill {
            self.decodes_since_prefill = 0;
            let slot = prefill_slot.unwrap();
            self.run_prefill_chunk(slot)?;
            self.next_prefill_slot = (slot + 1) % self.slots.len();
        } else {
            self.decodes_since_prefill += 1;
            self.run_decode_batch()?;
        }
        Ok(true)
    }

    fn reap_cancelled(&mut self) {
        let before = self.queue.len();
        self.queue.retain(|p| !p.tx.is_closed());
        let mut changed = self.queue.len() != before;
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|e| e.tx.is_closed()) {
                *slot = None;
                changed = true;
            }
        }
        if changed {
            self.sync_gauges();
        }
    }

    fn admit_waiting(&mut self) {
        let mut changed = false;
        while !self.queue.is_empty() {
            let Some(free) = self.slots.iter().position(Option::is_none) else {
                break;
            };
            let pending = self.queue.pop_front().unwrap();
            changed = true;
            if pending.tx.is_closed() {
                continue;
            }
            let needs_reset = self.ever_used[free];
            self.ever_used[free] = true;

            let mut eos_ids = if pending.request.ignore_eos {
                Vec::new()
            } else {
                self.default_eos.clone()
            };
            for &id in &pending.request.stop_token_ids {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }

            let rng = RequestRng::from_seed(pending.request.sampling.seed);
            let decoder =
                StreamDecoder::new(self.tokenizer.clone(), pending.request.stop_strings.clone());
            self.slots[free] = Some(SlotEntry {
                request: pending.request,
                eos_ids,
                rng,
                decoder,
                phase: SlotPhase::Prefilling {
                    offset: 0,
                    needs_reset,
                },
                generated: 0,
                tx: pending.tx,
            });
        }
        if changed {
            self.sync_gauges();
        }
    }

    fn run_prefill_chunk(&mut self, slot: usize) -> Result<()> {
        let t0 = Instant::now();
        let (chunk, needs_reset, is_final) = {
            let entry = self.slots[slot].as_ref().unwrap();
            let SlotPhase::Prefilling {
                offset,
                needs_reset,
            } = entry.phase
            else {
                unreachable!()
            };
            let chunk_sz = self.config.prefill_chunk_size.min(self.backend.max_prefill());
            let end = (offset + chunk_sz).min(entry.request.prompt_tokens.len());
            (
                entry.request.prompt_tokens[offset..end].to_vec(),
                needs_reset,
                end == entry.request.prompt_tokens.len(),
            )
        };

        if needs_reset {
            self.backend.reset_slot(slot)?;
        }
        let record_prefill = || {
            self.metrics
                .record_prefill(chunk.len() as u64, t0.elapsed().as_nanos() as u64);
        };
        if !is_final {
            self.backend.prefill_chunk(slot, &chunk)?;
            record_prefill();
            let entry = self.slots[slot].as_mut().unwrap();
            if let SlotPhase::Prefilling {
                offset,
                needs_reset,
            } = &mut entry.phase
            {
                *offset += chunk.len();
                *needs_reset = false;
            }
            return Ok(());
        }

        let logits = self.backend.step_slot(slot, &chunk)?;
        record_prefill();
        let sample_row = {
            let entry = self.slots[slot].as_mut().unwrap();
            entry.rng.make_row(entry.request.sampling)
        };
        let token = B::sample_batch(logits, &[sample_row], &[true])?[0];
        self.consume_sampled_token(slot, token)?;
        Ok(())
    }

    fn run_decode_batch(&mut self) -> Result<()> {
        let t0 = Instant::now();
        let mut active_slots = Vec::new();
        let mut tokens = Vec::new();
        let mut params = Vec::new();

        for (slot, entry_opt) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = entry_opt {
                if let SlotPhase::Decoding { next_token } = entry.phase {
                    active_slots.push(slot);
                    tokens.push(next_token);
                    params.push(entry.rng.make_row(entry.request.sampling));
                }
            }
        }
        if active_slots.is_empty() {
            return Ok(());
        }

        let logits = self.backend.step_decode_slots(&active_slots, &tokens)?;
        let active_mask = vec![true; active_slots.len()];
        let sampled = B::sample_batch(logits, &params, &active_mask)?;
        self.metrics
            .record_decode(active_slots.len() as u64, t0.elapsed().as_nanos() as u64);

        for (&slot, &tok) in active_slots.iter().zip(sampled.iter()) {
            self.consume_sampled_token(slot, tok)?;
        }
        Ok(())
    }

    fn consume_sampled_token(&mut self, slot: usize, token_id: i64) -> Result<()> {
        let mut finished: Option<(FinishReason, String)> = None;
        {
            let entry = self.slots[slot].as_mut().unwrap();
            if entry.eos_ids.contains(&token_id) {
                let tail = entry.decoder.finish()?;
                finished = Some((FinishReason::Stop, tail));
            } else {
                entry.generated += 1;
                match entry.decoder.push(token_id)? {
                    StreamStep::Stop(text) => {
                        finished = Some((FinishReason::Stop, text));
                    }
                    StreamStep::Emit(text) => {
                        if entry.generated >= entry.request.max_tokens {
                            let tail = entry.decoder.finish()?;
                            let full_tail = format!("{text}{tail}");
                            finished = Some((FinishReason::Length, full_tail));
                        } else {
                            let _ = entry.tx.send(GenerateEvent::Delta { token_id, text });
                            entry.phase = SlotPhase::Decoding {
                                next_token: token_id,
                            };
                        }
                    }
                }
            }
        }

        if let Some((reason, tail)) = finished {
            let entry = self.slots[slot].take().unwrap();
            let usage = Usage {
                prompt_tokens: entry.request.prompt_tokens.len(),
                completion_tokens: entry.generated,
            };
            let _ = entry.tx.send(GenerateEvent::Finished {
                text: tail,
                finish_reason: reason,
                usage,
            });
            self.metrics.record_completed();
            self.sync_gauges();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SamplingParams;

    struct MockBackend {
        max_batch: usize,
        max_context: usize,
        max_prefill: usize,
        prefill_calls: Vec<usize>,
        cache_only_calls: Vec<usize>,
        decode_calls: Vec<Vec<usize>>,
        resets: Vec<usize>,
    }

    impl MockBackend {
        fn new(max_batch: usize) -> Self {
            Self {
                max_batch,
                max_context: 128,
                max_prefill: 4,
                prefill_calls: Vec::new(),
                cache_only_calls: Vec::new(),
                decode_calls: Vec::new(),
                resets: Vec::new(),
            }
        }
    }

    impl BatchBackend for MockBackend {
        type Logits<'a> = usize;

        fn max_context(&self) -> usize {
            self.max_context
        }
        fn max_prefill(&self) -> usize {
            self.max_prefill
        }
        fn max_batch(&self) -> usize {
            self.max_batch
        }
        fn vocab_size(&self) -> usize {
            1000
        }
        fn reset_slot(&mut self, slot: usize) -> Result<()> {
            self.resets.push(slot);
            Ok(())
        }
        fn prefill_chunk(&mut self, slot: usize, _tokens: &[i64]) -> Result<()> {
            self.prefill_calls.push(slot);
            self.cache_only_calls.push(slot);
            Ok(())
        }
        fn step_slot(&mut self, slot: usize, _tokens: &[i64]) -> Result<usize> {
            self.prefill_calls.push(slot);
            Ok(1)
        }
        fn step_decode_slots(&mut self, slots: &[usize], _tokens: &[i64]) -> Result<usize> {
            self.decode_calls.push(slots.to_vec());
            Ok(slots.len())
        }
        fn sample_batch(
            logits: Self::Logits<'_>,
            _params: &[SampleRow],
            _active: &[bool],
        ) -> Result<Vec<i64>> {
            Ok(vec![42; logits])
        }
    }

    fn mock_scheduler(slots: usize) -> Scheduler<MockBackend> {
        Scheduler::new(
            MockBackend::new(slots),
            None,
            vec![999],
            SchedulerConfig::default(),
            Arc::new(EngineMetrics::default()),
        )
    }

    fn submit(
        sched: &mut Scheduler<MockBackend>,
        prompt_len: usize,
        max_tokens: usize,
    ) -> mpsc::UnboundedReceiver<GenerateEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        sched
            .submit(PendingRequest {
                request: GenerateRequest {
                    prompt_tokens: vec![1; prompt_len],
                    max_tokens,
                    sampling: SamplingParams::default(),
                    stop_strings: vec![],
                    stop_token_ids: vec![],
                    ignore_eos: false,
                },
                tx,
            })
            .unwrap();
        rx
    }

    #[test]
    fn continuous_arrivals_cannot_starve_an_admitted_request() {
        let mut sched = mock_scheduler(2);
        let mut waiting = submit(&mut sched, 1, 1);
        // Refill the slot that just finished before every scheduling decision.
        for _ in 0..50 {
            let next = submit(&mut sched, 1, 1);
            assert!(sched.step().unwrap());
            assert!(matches!(
                waiting.try_recv(),
                Ok(GenerateEvent::Finished { .. })
            ));
            waiting = next;
        }
        assert!(sched.step().unwrap());
        assert!(matches!(
            waiting.try_recv(),
            Ok(GenerateEvent::Finished { .. })
        ));
        assert!(!sched.has_work());
    }

    #[test]
    fn mixed_length_prompts_rotate_after_each_chunk() {
        let mut sched = mock_scheduler(3);
        // The mock backend allows four tokens per chunk.
        let _long = submit(&mut sched, 9, 1);
        let _short = submit(&mut sched, 1, 1);
        let _medium = submit(&mut sched, 5, 1);

        for _ in 0..6 {
            assert!(sched.step().unwrap());
        }
        assert_eq!(sched.backend.prefill_calls, [0, 1, 2, 0, 2, 0]);
        assert_eq!(sched.backend.cache_only_calls, [0, 2, 0]);
        assert!(!sched.has_work());
    }

    #[test]
    fn rotation_skips_cancelled_slots_and_includes_replacements() {
        let mut sched = mock_scheduler(3);
        let _first = submit(&mut sched, 12, 1);
        let cancelled = submit(&mut sched, 8, 1);
        let _third = submit(&mut sched, 12, 1);

        // Give each slot a chunk, then advance to slot 1 again.
        for _ in 0..4 {
            assert!(sched.step().unwrap());
        }
        drop(cancelled);
        assert!(sched.step().unwrap());
        assert_eq!(sched.backend.prefill_calls, [0, 1, 2, 0, 2]);

        let _replacement = submit(&mut sched, 1, 1);
        for _ in 0..3 {
            assert!(sched.step().unwrap());
        }
        assert_eq!(sched.backend.prefill_calls, [0, 1, 2, 0, 2, 0, 1, 2]);
        assert_eq!(sched.backend.resets, [1]);
        assert!(!sched.has_work());
    }

    #[test]
    fn decode_steps_preserve_the_next_prefill_turn() {
        let mut sched = mock_scheduler(3);
        let _decoding = submit(&mut sched, 1, 3);
        let _long = submit(&mut sched, 8, 1);
        let _short = submit(&mut sched, 1, 1);

        // The default policy runs one decode between prefill chunks.
        for _ in 0..4 {
            assert!(sched.step().unwrap());
        }
        assert_eq!(sched.backend.prefill_calls, [0, 1]);
        assert_eq!(sched.backend.decode_calls, [vec![0], vec![0]]);
        assert!(sched.step().unwrap());
        assert!(sched.step().unwrap());
        assert_eq!(sched.backend.prefill_calls, [0, 1, 2, 1]);
        assert!(!sched.has_work());
    }

    #[test]
    fn hole_free_active_slot_decode_and_slot_reuse() {
        let mut sched = mock_scheduler(4);
        let mut rx0 = submit(&mut sched, 2, 6);
        let mut rx1 = submit(&mut sched, 2, 1);
        let mut rx2 = submit(&mut sched, 2, 6);

        while sched.step().unwrap() {}
        // Slot 1 finishes after prefill (max_tokens=1), leaving slots [0, 2] active!
        // Hole-free decode should pass slots [0, 2], never [0, 1, 2]!
        assert!(sched.backend.decode_calls.iter().any(|c| c == &vec![0, 2]));
        assert!(rx0.try_recv().is_ok());
        assert!(rx1.try_recv().is_ok());
        assert!(rx2.try_recv().is_ok());
    }
}
