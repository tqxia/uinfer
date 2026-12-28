use std::path::Path;
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use tokio::sync::mpsc;
use uinfer_core::{device_info, Error, Model, Result, SessionConfig, WeightFormat};

use crate::metrics::EngineMetrics;
use crate::scheduler::{PendingRequest, Scheduler, SchedulerConfig, SessionBackend};
use crate::tokenizer::BundleTokenizer;
use crate::types::{GenerateEvent, GenerateRequest, ModelInfo};

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub device_id: i32,
    pub weight_format: WeightFormat,
    pub max_batch: usize,
    pub max_context: usize,
    pub max_prefill_chunk: usize,
    pub enable_cuda_graph: bool,
    pub decode_steps_per_prefill_chunk: usize,
    pub max_queued_requests: usize,
    pub served_model_name: Option<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            weight_format: WeightFormat::default(),
            max_batch: 8,
            max_context: 4096,
            max_prefill_chunk: 512,
            enable_cuda_graph: true,
            decode_steps_per_prefill_chunk: 1,
            max_queued_requests: 64,
            served_model_name: None,
        }
    }
}

enum Command {
    Submit {
        pending: PendingRequest,
        ack: std::sync::mpsc::SyncSender<Result<()>>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct EngineHandle {
    cmd_tx: std::sync::mpsc::Sender<Command>,
    tokenizer: Arc<BundleTokenizer>,
    model_info: ModelInfo,
    metrics: Arc<EngineMetrics>,
}

impl EngineHandle {
    pub fn model_info(&self) -> &ModelInfo {
        &self.model_info
    }

    pub fn tokenizer(&self) -> &Arc<BundleTokenizer> {
        &self.tokenizer
    }

    pub fn metrics(&self) -> &Arc<EngineMetrics> {
        &self.metrics
    }

    pub fn submit(
        &self,
        request: GenerateRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        self.cmd_tx
            .send(Command::Submit {
                pending: PendingRequest { request, tx },
                ack: ack_tx,
            })
            .map_err(|_| Error::new("Inference engine worker has stopped"))?;
        ack_rx
            .recv()
            .map_err(|_| Error::new("Inference engine worker dropped acknowledgement"))??;
        Ok(rx)
    }
}

pub struct Engine {
    handle: EngineHandle,
    worker: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn start(model_dir: &Path, cfg: EngineConfig) -> Result<Self> {
        let (device_name, sm_major, sm_minor) = device_info(cfg.device_id)?;
        let model = Model::load_with_format(model_dir, cfg.device_id, cfg.weight_format)?;
        let tokenizer = Arc::new(BundleTokenizer::load(
            model_dir,
            &model.meta().eos_token_ids,
            model.meta().extra_eos_tokens,
        )?);
        let model_id = cfg.served_model_name.clone().unwrap_or_else(|| {
            model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(model.meta().architecture)
                .to_string()
        });
        let model_info = ModelInfo {
            model_id,
            device_name: format!("{device_name} (sm_{sm_major}{sm_minor})"),
            max_context: cfg.max_context,
            max_batch: cfg.max_batch,
            vocab_size: model.meta().vocab_size,
            num_layers: model.meta().num_layers,
            cuda_graph: cfg.enable_cuda_graph,
        };

        let metrics = Arc::new(EngineMetrics::default());
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<Command>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);

        let worker_tok = Arc::clone(&tokenizer);
        let worker_metrics = Arc::clone(&metrics);
        let worker = thread::Builder::new()
            .name("uinfer-gpu-worker".to_string())
            .spawn(move || {
                let session = match model.open_session(SessionConfig {
                    max_batch: cfg.max_batch,
                    max_context: cfg.max_context,
                    max_prefill_chunk: cfg.max_prefill_chunk,
                    enable_cuda_graph: cfg.enable_cuda_graph,
                }) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                let eos = worker_tok.eos_token_ids().to_vec();
                let mut sched = Scheduler::new(
                    SessionBackend::new(session),
                    Some(worker_tok),
                    eos,
                    SchedulerConfig {
                        prefill_chunk_size: cfg.max_prefill_chunk,
                        decode_steps_per_prefill_chunk: cfg.decode_steps_per_prefill_chunk,
                        max_queued_requests: cfg.max_queued_requests,
                    },
                    worker_metrics,
                );

                loop {
                    // Drain pending commands; block only when idle
                    let first = if sched.has_work() {
                        cmd_rx.try_recv().ok()
                    } else {
                        cmd_rx.recv().ok()
                    };
                    if let Some(cmd) = first {
                        if !handle_cmd(cmd, &mut sched) {
                            break;
                        }
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            if !handle_cmd(cmd, &mut sched) {
                                return;
                            }
                        }
                    } else if !sched.has_work() {
                        break;
                    }

                    if let Err(err) = sched.step() {
                        sched.abort_all(&format!("GPU execution failed: {err}"));
                    }
                }
            })
            .map_err(|e| Error::new(format!("Failed to spawn GPU worker thread: {e}")))?;

        ready_rx
            .recv()
            .map_err(|_| Error::new("GPU worker failed before signaling readiness"))??;

        Ok(Self {
            handle: EngineHandle {
                cmd_tx,
                tokenizer,
                model_info,
                metrics,
            },
            worker: Some(worker),
        })
    }

    pub fn handle(&self) -> EngineHandle {
        self.handle.clone()
    }

    pub fn shutdown(mut self) {
        let _ = self.handle.cmd_tx.send(Command::Shutdown);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

fn handle_cmd(cmd: Command, sched: &mut Scheduler<SessionBackend>) -> bool {
    match cmd {
        Command::Submit { pending, ack } => {
            let res = sched.submit(pending);
            let _ = ack.send(res);
            true
        }
        Command::Shutdown => {
            sched.abort_all("Server shutting down");
            false
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.handle.cmd_tx.send(Command::Shutdown);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
