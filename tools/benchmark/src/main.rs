//! Pure-Rust native prefill/decode benchmark driver (`uinfer_bench`).
//! Single model load, zero Python/PyTorch, nsys/ncu profiler friendly.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde::Serialize;
use uinfer_core::{device_info, Model, SampleRow, Session, SessionConfig};

const USAGE: &str = "\
Usage: uinfer_bench <model_dir> [options]

Options:
  --prompts LIST        Comma-separated prompt lengths (default: 128,512)
  --batches LIST        Comma-separated batch sizes 1..=16 (default: 1,2,4,8)
  --decode-steps N      Decode steps per run (default: 64)
  --warmup N            Warmup iterations per point (default: 2)
  --runs N              Measured iterations per point (default: 5)
  --max-context N       KV cache capacity per slot (default: 2048)
  --prefill-chunk N     Prefill chunk width (default: 512)
  --device N            CUDA device index (default: 0)
  --no-graph            Run with CUDA Graphs disabled
  --compare-graph       Compare CUDA Graph OFF vs ON on the first (prompt, batch)
  --json PATH           Write structured JSON report to PATH
";

#[derive(Debug, Serialize)]
struct BenchPoint {
    batch_size: usize,
    prompt_len: usize,
    decode_steps: usize,
    cuda_graph: bool,
    prefill_ms_median: f64,
    prefill_tok_per_s: f64,
    decode_step_ms_median: f64,
    decode_agg_tok_per_s: f64,
    decode_req_tok_per_s: f64,
    effective_weight_bw_gbs: f64,
    prefill_ms_samples: Vec<f64>,
    decode_step_ms_samples: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    model_dir: String,
    device_name: String,
    sm_major: i32,
    sm_minor: i32,
    load_ms: f64,
    weight_bytes: usize,
    max_batch: usize,
    max_context: usize,
    results: Vec<BenchPoint>,
}

fn parse_usize_list(s: &str, flag: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: usize = p
            .parse()
            .map_err(|_| format!("Invalid integer {p:?} in {flag}"))?;
        if v == 0 {
            return Err(format!("Values in {flag} must be >= 1"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("{flag} must not be empty"));
    }
    Ok(out)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn run_point(
    session: &mut Session,
    batch_size: usize,
    prompt_len: usize,
    decode_steps: usize,
    warmup: usize,
    runs: usize,
    prefill_chunk: usize,
    weight_bytes: usize,
    cuda_graph: bool,
) -> BenchPoint {
    let prompt: Vec<i64> = (0..prompt_len).map(|i| 100 + (i % 500) as i64).collect();
    let slots: Vec<usize> = (0..batch_size).collect();
    let greedy = vec![
        SampleRow {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            uniform: 0.0,
        };
        batch_size
    ];
    let active = vec![true; batch_size];

    let mut prefill_ms_samples = Vec::with_capacity(runs);
    let mut decode_step_ms_samples = Vec::with_capacity(runs);

    for iter in 0..(warmup + runs) {
        session.reset_all().expect("reset_all");
        session.sync().expect("sync");

        let tp0 = Instant::now();
        let mut next_tokens = vec![0i64; batch_size];
        for chunk in prompt.chunks(prefill_chunk) {
            let rows: Vec<&[i64]> = vec![chunk; batch_size];
            let logits = session.step_explicit(&slots, &rows).expect("prefill");
            next_tokens = session
                .sample_batch(&logits, &greedy, &active)
                .expect("sample");
        }
        session.sync().expect("sync prefill");
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;

        let td0 = Instant::now();
        for _ in 0..decode_steps {
            let logits = session
                .step_decode_slots(&slots, &next_tokens)
                .expect("decode");
            next_tokens = session
                .sample_batch(&logits, &greedy, &active)
                .expect("sample");
        }
        session.sync().expect("sync decode");
        let decode_ms = td0.elapsed().as_secs_f64() * 1e3;

        if iter >= warmup {
            prefill_ms_samples.push(prefill_ms);
            decode_step_ms_samples.push(decode_ms / (decode_steps as f64));
        }
    }

    let p_med = median(&prefill_ms_samples);
    let d_med = median(&decode_step_ms_samples);
    let p_tps = ((batch_size * prompt_len) as f64) / (p_med * 1e-3);
    let d_req_tps = 1e3 / d_med;
    let d_agg_tps = d_req_tps * (batch_size as f64);
    let eff_bw_gbs = (weight_bytes as f64) / (d_med * 1e6);

    BenchPoint {
        batch_size,
        prompt_len,
        decode_steps,
        cuda_graph,
        prefill_ms_median: p_med,
        prefill_tok_per_s: p_tps,
        decode_step_ms_median: d_med,
        decode_agg_tok_per_s: d_agg_tps,
        decode_req_tok_per_s: d_req_tps,
        effective_weight_bw_gbs: eff_bw_gbs,
        prefill_ms_samples,
        decode_step_ms_samples,
    }
}

fn print_row(p: &BenchPoint) {
    println!(
        "  B={:<2} P={:<4} CG={:<3} | prefill={:7.2} ms ({:8.1} tok/s) | decode={:6.2} ms/step ({:7.1} tok/s agg, {:6.1} tok/s/req, {:5.1} GB/s)",
        p.batch_size,
        p.prompt_len,
        if p.cuda_graph { "on" } else { "off" },
        p.prefill_ms_median,
        p.prefill_tok_per_s,
        p.decode_step_ms_median,
        p.decode_agg_tok_per_s,
        p.decode_req_tok_per_s,
        p.effective_weight_bw_gbs,
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        eprint!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let model_dir = PathBuf::from(&args[1]);
    let mut prompts = vec![128usize, 512];
    let mut batches = vec![1usize, 2, 4, 8];
    let mut decode_steps = 64usize;
    let mut warmup = 2usize;
    let mut runs = 5usize;
    let mut max_context = 2048usize;
    let mut prefill_chunk = 512usize;
    let mut device_id = 0i32;
    let mut enable_graph = true;
    let mut compare_graph = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> String {
            args.get(idx + 1)
                .cloned()
                .unwrap_or_else(|| panic!("Missing value for {flag}"))
        };
        match flag {
            "--prompts" => {
                prompts = parse_usize_list(&next(i), flag).expect("parse --prompts");
                i += 2;
            }
            "--batches" => {
                batches = parse_usize_list(&next(i), flag).expect("parse --batches");
                i += 2;
            }
            "--decode-steps" => {
                decode_steps = next(i).parse().expect("valid --decode-steps");
                i += 2;
            }
            "--warmup" => {
                warmup = next(i).parse().expect("valid --warmup");
                i += 2;
            }
            "--runs" => {
                runs = next(i).parse().expect("valid --runs");
                i += 2;
            }
            "--max-context" => {
                max_context = next(i).parse().expect("valid --max-context");
                i += 2;
            }
            "--prefill-chunk" => {
                prefill_chunk = next(i).parse().expect("valid --prefill-chunk");
                i += 2;
            }
            "--device" => {
                device_id = next(i).parse().expect("valid --device");
                i += 2;
            }
            "--no-graph" => {
                enable_graph = false;
                i += 1;
            }
            "--compare-graph" => {
                compare_graph = true;
                i += 1;
            }
            "--json" => {
                json_out = Some(PathBuf::from(next(i)));
                i += 2;
            }
            other => {
                eprintln!("Unknown option: {other}\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
    }

    let max_batch = *batches.iter().max().unwrap();
    let max_prompt = *prompts.iter().max().unwrap();
    if max_prompt + decode_steps > max_context {
        eprintln!(
            "error: max_prompt ({max_prompt}) + decode_steps ({decode_steps}) > max_context ({max_context})"
        );
        return ExitCode::FAILURE;
    }

    let (device_name, sm_major, sm_minor) = device_info(device_id).expect("device_info");
    let t0 = Instant::now();
    let model = Model::load(&model_dir, device_id).expect("load model");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let weight_bytes = model.meta().total_weight_bytes;

    println!(
        "Model: {} | Device: {device_name} (sm_{sm_major}{sm_minor}) | load={load_ms:.1} ms | weights={:.1} MB | decode_steps={decode_steps} warmup={warmup} runs={runs}",
        model.meta().architecture, (weight_bytes as f64) / 1e6
    );

    let mut results = Vec::new();

    if compare_graph && enable_graph {
        let mut sess_off = model
            .open_session(SessionConfig {
                max_batch,
                max_context,
                max_prefill_chunk: prefill_chunk,
                enable_cuda_graph: false,
            })
            .expect("open session (graph off)");
        let pt = run_point(
            &mut sess_off,
            batches[0],
            prompts[0],
            decode_steps,
            warmup,
            runs,
            prefill_chunk,
            weight_bytes,
            false,
        );
        print_row(&pt);
        results.push(pt);
    }

    let mut session = model
        .open_session(SessionConfig {
            max_batch,
            max_context,
            max_prefill_chunk: prefill_chunk,
            enable_cuda_graph: enable_graph,
        })
        .expect("open session");

    for &p_len in &prompts {
        for &bs in &batches {
            let pt = run_point(
                &mut session,
                bs,
                p_len,
                decode_steps,
                warmup,
                runs,
                prefill_chunk,
                weight_bytes,
                enable_graph,
            );
            print_row(&pt);
            results.push(pt);
        }
    }

    if let Some(path) = json_out {
        let report = BenchReport {
            model_dir: model_dir.display().to_string(),
            device_name,
            sm_major,
            sm_minor,
            load_ms,
            weight_bytes,
            max_batch,
            max_context,
            results,
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");
        println!("Wrote JSON report to {}", path.display());
    }

    ExitCode::SUCCESS
}
