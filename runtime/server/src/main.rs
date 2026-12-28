//! Native OpenAI-compatible HTTP/SSE serving CLI (`uinfer_serve`).

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use tokio::net::TcpListener;
use uinfer_core::{Error, ErrorKind, Result};
use uinfer_engine::{Engine, EngineConfig};
use uinfer_server::build_router;

const USAGE: &str = "\
Usage: uinfer_serve <model_dir> [options]

Options:
  --host HOST               Bind address (default: 127.0.0.1)
  --port PORT               Bind port (default: 8000)
  --max-batch-size N        Max concurrent slots 1..=16 (default: 8)
  --max-context N           Per-slot KV cache capacity (default: 4096)
  --max-queued-requests N   Max queued requests (default: 64)
  --served-model-name NAME  Model ID exposed in /v1/models
  --disable-cuda-graph      Disable CUDA Graph capture for decode
  --weight-format NAME        Transformer weights: bf16 (default), fp8, int8
  --device N                CUDA device index (default: 0)
";

struct CliOptions {
    model_dir: PathBuf,
    host: String,
    port: u16,
    engine: EngineConfig,
}

fn parse_options(args: &[String]) -> Result<CliOptions> {
    let mut opts = CliOptions {
        model_dir: PathBuf::from(&args[1]),
        host: "127.0.0.1".to_string(),
        port: 8000,
        engine: EngineConfig::default(),
    };
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| Error::with_kind(ErrorKind::InvalidInput, format!("Missing value for {flag}")))
        };
        match flag {
            "--host" => {
                opts.host = next(i)?.to_string();
                i += 2;
            }
            "--port" => {
                opts.port = next(i)?
                    .parse()
                    .map_err(|_| Error::with_kind(ErrorKind::InvalidInput, "Invalid --port"))?;
                i += 2;
            }
            "--max-batch-size" => {
                opts.engine.max_batch = next(i)?
                    .parse()
                    .map_err(|_| Error::with_kind(ErrorKind::InvalidInput, "Invalid --max-batch-size"))?;
                i += 2;
            }
            "--max-context" => {
                opts.engine.max_context = next(i)?
                    .parse()
                    .map_err(|_| Error::with_kind(ErrorKind::InvalidInput, "Invalid --max-context"))?;
                i += 2;
            }
            "--max-queued-requests" => {
                opts.engine.max_queued_requests = next(i)?
                    .parse()
                    .map_err(|_| Error::with_kind(ErrorKind::InvalidInput, "Invalid --max-queued-requests"))?;
                i += 2;
            }
            "--served-model-name" => {
                opts.engine.served_model_name = Some(next(i)?.to_string());
                i += 2;
            }
            "--weight-format" => {
                opts.engine.weight_format = next(i)?.parse()?;
                i += 2;
            }
            "--device" => {
                opts.engine.device_id = next(i)?
                    .parse()
                    .map_err(|_| Error::with_kind(ErrorKind::InvalidInput, "Invalid --device"))?;
                i += 2;
            }
            "--disable-cuda-graph" => {
                opts.engine.enable_cuda_graph = false;
                i += 1;
            }
            _ => {
                return Err(Error::with_kind(
                    ErrorKind::InvalidInput,
                    format!("Unknown option: {flag}"),
                ))
            }
        }
    }
    Ok(opts)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

async fn run_server(opts: CliOptions) -> Result<()> {
    let addr: SocketAddr = format!("{}:{}", opts.host, opts.port)
        .parse()
        .map_err(|e| Error::with_kind(ErrorKind::InvalidInput, format!("Invalid bind addr: {e}")))?;

    eprintln!("Loading {} ...", opts.model_dir.display());
    let engine = Engine::start(&opts.model_dir, opts.engine)?;
    let handle = engine.handle();
    let info = handle.model_info().clone();
    eprintln!(
        "Ready: model={} device={} layers={} max_context={} max_batch={} cuda_graph={}",
        info.model_id,
        info.device_name,
        info.num_layers,
        info.max_context,
        info.max_batch,
        info.cuda_graph,
    );

    let listener = TcpListener::bind(addr).await?;
    eprintln!("Listening on http://{addr}");
    axum::serve(listener, build_router(Arc::new(handle)))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    engine.shutdown();
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        eprint!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let opts = match parse_options(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    match rt.block_on(run_server(opts)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
