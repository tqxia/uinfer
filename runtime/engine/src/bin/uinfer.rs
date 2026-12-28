//! Minimal standalone native CLI (`uinfer`) with zero Python/LibTorch dependencies.

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use uinfer_core::{Model, SampleRow, SessionConfig, WeightFormat};
use uinfer_engine::{BundleTokenizer, ChatMessage, StreamDecoder, StreamStep};

const USAGE: &str = "\
Usage: uinfer <model_dir> --prompt <text> [options]

Options:
  --prompt TEXT           User prompt text
  --max-tokens N          Max generated tokens (default: 128)
  --max-context N         KV cache context capacity (default: 4096)
  --temperature F         Sampling temperature (default: 0.0 = greedy)
  --top-p F               Nucleus sampling top-p (default: 1.0)
  --top-k N               Top-k sampling (default: 0 = disabled)
  --seed N                RNG seed for stochastic sampling
  --no-chat-template      Send raw prompt without chat template
  --disable-cuda-graph    Disable CUDA Graph capture for decode
  --weight-format NAME    Transformer weights: bf16 (default), fp8, int8
  --device N              CUDA device index (default: 0)
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        eprint!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let model_dir = PathBuf::from(&args[1]);
    let mut prompt = String::new();
    let mut max_tokens = 128usize;
    let mut max_context = 4096usize;
    let mut temperature = 0.0f32;
    let mut top_p = 1.0f32;
    let mut top_k = 0i32;
    let mut seed: Option<u64> = None;
    let mut use_chat = true;
    let mut cuda_graph = true;
    let mut weight_format = WeightFormat::default();
    let mut device_id = 0i32;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned().unwrap_or_default();
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args[i].parse().expect("valid --max-tokens");
            }
            "--max-context" => {
                i += 1;
                max_context = args[i].parse().expect("valid --max-context");
            }
            "--temperature" => {
                i += 1;
                temperature = args[i].parse().expect("valid --temperature");
            }
            "--top-p" => {
                i += 1;
                top_p = args[i].parse().expect("valid --top-p");
            }
            "--top-k" => {
                i += 1;
                top_k = args[i].parse().expect("valid --top-k");
            }
            "--seed" => {
                i += 1;
                seed = Some(args[i].parse().expect("valid --seed"));
            }
            "--no-chat-template" => use_chat = false,
            "--disable-cuda-graph" => cuda_graph = false,
            "--weight-format" => {
                i += 1;
                match args.get(i).map(String::as_str).unwrap_or("").parse() {
                    Ok(format) => weight_format = format,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--device" => {
                i += 1;
                device_id = args[i].parse().expect("valid --device");
            }
            other => {
                eprintln!("Unknown option: {other}\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    if prompt.is_empty() {
        eprintln!("--prompt is required\n{USAGE}");
        return ExitCode::FAILURE;
    }

    let t_load = Instant::now();
    let model = Model::load_with_format(&model_dir, device_id, weight_format).expect("load model");
    let tok = std::sync::Arc::new(
        BundleTokenizer::load(&model_dir, &model.meta().eos_token_ids, model.meta().extra_eos_tokens).expect("load tokenizer"),
    );
    let mut session = model
        .open_session(SessionConfig {
            max_batch: 1,
            max_context,
            max_prefill_chunk: 512,
            enable_cuda_graph: cuda_graph,
        })
        .expect("open session");
    session.sync().expect("sync");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let rendered = if use_chat {
        tok.render_chat(
            &[ChatMessage {
                role: "user".to_string(),
                content: prompt,
            }],
            true,
            Some(false),
        )
        .expect("render chat")
    } else {
        prompt
    };
    let prompt_ids = tok.encode(&rendered, false).expect("encode");
    let eos = tok.eos_token_ids().to_vec();

    let mut rng = uinfer_engine::sampler::RequestRng::from_seed(seed);
    let sampling = uinfer_engine::SamplingParams {
        temperature,
        top_p,
        top_k,
        seed,
    };
    let mut decoder = StreamDecoder::new(Some(tok.clone()), vec![]);

    let t_prefill = Instant::now();
    let logits = session.step_slot(0, &prompt_ids).expect("prefill");
    let mut next_id = logits
        .sample_batch(&[rng.make_row(sampling)], &[true])
        .expect("sample")[0];
    session.sync().expect("sync");
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    let mut generated = 0usize;
    let t_decode = Instant::now();
    let mut stdout = io::stdout();

    while generated < max_tokens && !eos.contains(&next_id) {
        generated += 1;
        match decoder.push(next_id).expect("decode") {
            StreamStep::Emit(s) => {
                let _ = write!(stdout, "{s}");
                let _ = stdout.flush();
            }
            StreamStep::Stop(s) => {
                let _ = write!(stdout, "{s}");
                break;
            }
        }
        if generated >= max_tokens || session.slot_position(0) >= max_context {
            break;
        }
        let logits = session.step_decode_slots(&[0], &[next_id]).expect("decode");
        let row: SampleRow = rng.make_row(sampling);
        next_id = logits.sample_batch(&[row], &[true]).expect("sample")[0];
    }
    let tail = decoder.finish().expect("finish");
    let _ = writeln!(stdout, "{tail}");
    session.sync().expect("sync");
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
    let dec_steps = generated.saturating_sub(1);
    let tok_s = if dec_steps > 0 && decode_ms > 0.0 {
        (dec_steps as f64) / (decode_ms * 1e-3)
    } else {
        0.0
    };
    eprintln!(
        "\n[uinfer] load={load_ms:.1}ms | prefill={} tok in {prefill_ms:.1}ms ({:.1} tok/s) | decode={generated} tok in {decode_ms:.1}ms ({tok_s:.1} tok/s, {:.2} ms/tok) | cuda_graph={cuda_graph}",
        prompt_ids.len(),
        (prompt_ids.len() as f64) / (prefill_ms * 1e-3),
        if dec_steps > 0 { decode_ms / (dec_steps as f64) } else { 0.0 }
    );
    ExitCode::SUCCESS
}
