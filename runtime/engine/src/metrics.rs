use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[derive(Default)]
pub struct EngineMetrics {
    pub active_slots: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub requests_completed: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub prefill_steps_total: AtomicU64,
    pub decode_steps_total: AtomicU64,
    pub prefill_time_ns: AtomicU64,
    pub decode_time_ns: AtomicU64,
}

impl EngineMetrics {
    pub fn set_gauges(&self, active: usize, queued: usize) {
        self.active_slots.store(active, Ordering::Relaxed);
        self.queued_requests.store(queued, Ordering::Relaxed);
    }

    pub fn record_prefill(&self, tokens: u64, elapsed_ns: u64) {
        self.prefill_steps_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total.fetch_add(tokens, Ordering::Relaxed);
        self.prefill_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    pub fn record_decode(&self, tokens: u64, elapsed_ns: u64) {
        self.decode_steps_total.fetch_add(1, Ordering::Relaxed);
        self.generation_tokens_total.fetch_add(tokens, Ordering::Relaxed);
        self.decode_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    pub fn record_completed(&self) {
        self.requests_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        format!(
            concat!(
                "# TYPE uinfer_active_slots gauge\n",
                "uinfer_active_slots {}\n",
                "# TYPE uinfer_queued_requests gauge\n",
                "uinfer_queued_requests {}\n",
                "# TYPE uinfer_requests_completed_total counter\n",
                "uinfer_requests_completed_total {}\n",
                "# TYPE uinfer_prompt_tokens_total counter\n",
                "uinfer_prompt_tokens_total {}\n",
                "# TYPE uinfer_generation_tokens_total counter\n",
                "uinfer_generation_tokens_total {}\n",
                "# TYPE uinfer_prefill_steps_total counter\n",
                "uinfer_prefill_steps_total {}\n",
                "# TYPE uinfer_decode_steps_total counter\n",
                "uinfer_decode_steps_total {}\n",
                "# TYPE uinfer_prefill_seconds_total counter\n",
                "uinfer_prefill_seconds_total {:.6}\n",
                "# TYPE uinfer_decode_seconds_total counter\n",
                "uinfer_decode_seconds_total {:.6}\n",
            ),
            self.active_slots.load(Ordering::Relaxed),
            self.queued_requests.load(Ordering::Relaxed),
            self.requests_completed.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.generation_tokens_total.load(Ordering::Relaxed),
            self.prefill_steps_total.load(Ordering::Relaxed),
            self.decode_steps_total.load(Ordering::Relaxed),
            (self.prefill_time_ns.load(Ordering::Relaxed) as f64) * 1e-9,
            (self.decode_time_ns.load(Ordering::Relaxed) as f64) * 1e-9,
        )
    }
}
