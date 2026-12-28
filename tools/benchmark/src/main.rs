//! Pure-Rust native prefill/decode benchmark driver (`uinfer_bench`).
//! Single model load, zero Python/PyTorch, nsys/ncu profiler friendly.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde::Serialize;
use uinfer_core::{device_info, Model, Session, SessionConfig, WeightFormat};
use uinfer_engine::{sampler::RequestRng, SamplingParams};

const USAGE: &str = "\
Usage: uinfer_bench <model_dir> [options]

Options:
  --prompts LIST        Comma-separated prompt lengths (default: 128,512)
  --batches LIST        Comma-separated batch sizes 1..=16 (default: 1,2,4,8)
  --decode-steps N      Decode steps per run (default: 64)
  --temperature F       Sampling temperature (default: 0 = greedy)
  --top-k N             Keep the top K tokens before top-p (default: 0 = all)
  --top-p F             Nucleus probability (default: 1.0)
  --seed N              First row's RNG seed (default: 42)
  --compare-sampling    Compare greedy, temperature, top-k, top-p, and both filters
                        (defaults: temperature 0.7, K 40, P 0.9)
  --sample-steps N      Isolated draws per run on fixed prefill logits (default: 16)
  --warmup N            Warmup iterations per point (default: 2)
  --runs N              Measured iterations per point (default: 5)
  --max-context N       KV cache capacity per slot (default: 2048)
  --prefill-chunk N     Prefill chunk width (default: 512)
  --weight-format NAME  Transformer weights: bf16 (default), fp8, int8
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
    sampling: &'static str,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    sample_batch_us_median: f64,
    sample_batch_us_samples: Vec<f64>,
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
    weight_format: WeightFormat,
    device_name: String,
    sm_major: i32,
    sm_minor: i32,
    load_ms: f64,
    weight_bytes: usize,
    max_batch: usize,
    max_context: usize,
    seed: u64,
    warmup: usize,
    runs: usize,
    sample_steps: usize,
    prefill_chunk: usize,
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

fn sampling_modes(
    compare: bool,
    temperature: Option<f32>,
    top_k: Option<i32>,
    top_p: Option<f32>,
) -> Result<Vec<SamplingParams>, String> {
    let chosen = SamplingParams {
        temperature: temperature.unwrap_or(if compare { 0.7 } else { 0.0 }),
        top_k: top_k.unwrap_or(if compare { 40 } else { 0 }),
        top_p: top_p.unwrap_or(if compare { 0.9 } else { 1.0 }),
        seed: None,
    };
    chosen.validate().map_err(|e| e.to_string())?;
    if !compare {
        return Ok(vec![chosen]);
    }
    if chosen.temperature == 0.0 || chosen.top_k == 0 || chosen.top_p == 1.0 {
        return Err(
            "--compare-sampling needs positive temperature and top-k, and top-p < 1".into(),
        );
    }
    let temp = SamplingParams {
        temperature: chosen.temperature,
        ..Default::default()
    };
    Ok(vec![
        SamplingParams::default(),
        temp,
        SamplingParams {
            top_k: chosen.top_k,
            ..temp
        },
        SamplingParams {
            top_p: chosen.top_p,
            ..temp
        },
        chosen,
    ])
}

fn mode_name(p: SamplingParams) -> &'static str {
    if p.temperature == 0.0 {
        return "greedy";
    }
    match (p.top_k > 0, p.top_p < 1.0) {
        (false, false) => "temperature",
        (true, false) => "top-k",
        (false, true) => "top-p",
        (true, true) => "top-k+p",
    }
}

#[derive(Clone, Copy)]
struct RunConfig {
    decode_steps: usize,
    sample_steps: usize,
    warmup: usize,
    runs: usize,
    seed: u64,
}

fn run_point(
    session: &mut Session,
    batch_size: usize,
    prompt_len: usize,
    sampling: SamplingParams,
    config: RunConfig,
) -> BenchPoint {
    let RunConfig {
        decode_steps,
        sample_steps,
        warmup,
        runs,
        seed,
    } = config;
    let prefill_chunk = session.session_config().max_prefill_chunk;
    let cuda_graph = session.session_config().enable_cuda_graph;
    let weight_bytes = session.meta().total_weight_bytes;
    let prompt: Vec<i64> = (0..prompt_len).map(|i| 100 + (i % 500) as i64).collect();
    let (prefix, last) = prompt.split_at((prompt_len - 1) / prefill_chunk * prefill_chunk);
    let slots: Vec<usize> = (0..batch_size).collect();
    let active = vec![true; batch_size];
    let mut prefill_ms_samples = Vec::with_capacity(runs);
    let mut decode_step_ms_samples = Vec::with_capacity(runs);
    let mut sample_batch_us_samples = Vec::with_capacity(runs);

    for iter in 0..(warmup + runs) {
        session.reset_all().expect("reset_all");
        session.sync().expect("sync");
        // Restart each request's RNG so repeated runs and graph comparisons
        // consume the same draws. The isolated measurement reuses the first draw.
        let mut rngs: Vec<_> = (0..batch_size)
            .map(|i| RequestRng::from_seed(Some(seed.wrapping_add(i as u64))))
            .collect();
        let mut params: Vec<_> = rngs.iter_mut().map(|rng| rng.make_row(sampling)).collect();

        let tp0 = Instant::now();
        for chunk in prefix.chunks(prefill_chunk) {
            session
                .prefill_chunk(&slots, &vec![chunk; batch_size])
                .expect("prefill chunk");
        }
        let logits = session
            .step_explicit(&slots, &vec![last; batch_size])
            .expect("prefill");
        let mut next_tokens = logits.sample_batch(&params, &active).expect("sample");
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;

        let ts0 = Instant::now();
        for _ in 0..sample_steps {
            std::hint::black_box(logits.sample_batch(&params, &active).expect("sample"));
        }
        let sample_us = ts0.elapsed().as_secs_f64() * 1e6 / sample_steps as f64;

        let td0 = Instant::now();
        for _ in 0..decode_steps {
            let logits = session
                .step_decode_slots(&slots, &next_tokens)
                .expect("decode");
            for (row, rng) in params.iter_mut().zip(&mut rngs) {
                *row = rng.make_row(sampling);
            }
            next_tokens = logits.sample_batch(&params, &active).expect("sample");
        }
        let decode_ms = td0.elapsed().as_secs_f64() * 1e3;

        if iter >= warmup {
            prefill_ms_samples.push(prefill_ms);
            sample_batch_us_samples.push(sample_us);
            decode_step_ms_samples.push(decode_ms / decode_steps as f64);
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
        sampling: mode_name(sampling),
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        sample_batch_us_median: median(&sample_batch_us_samples),
        sample_batch_us_samples,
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
        "  B={:<2} P={:<4} CG={:<3} {:<11} | sample={:8.1} us/batch | prefill={:7.2} ms ({:8.1} tok/s) | decode={:6.2} ms/step ({:7.1} tok/s agg, {:6.1} tok/s/req, {:5.1} GB/s)",
        p.batch_size,
        p.prompt_len,
        if p.cuda_graph { "on" } else { "off" },
        p.sampling,
        p.sample_batch_us_median,
        p.prefill_ms_median,
        p.prefill_tok_per_s,
        p.decode_step_ms_median,
        p.decode_agg_tok_per_s,
        p.decode_req_tok_per_s,
        p.effective_weight_bw_gbs,
    );
}

fn value<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    let arg = args
        .next()
        .ok_or_else(|| format!("Missing value for {flag}"))?;
    arg.parse()
        .map_err(|_| format!("Invalid value {arg:?} for {flag}"))
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let model_dir = match args.next() {
        Some(path) if path != "-h" && path != "--help" => PathBuf::from(path),
        _ => {
            eprint!("{USAGE}");
            return Ok(());
        }
    };
    let mut prompts = vec![128usize, 512];
    let mut batches = vec![1usize, 2, 4, 8];
    let mut decode_steps = 64usize;
    let mut compare_sampling = false;
    let mut temperature = None;
    let mut top_k = None;
    let mut top_p = None;
    let mut seed = 42u64;
    let mut sample_steps = 16usize;
    let mut warmup = 2usize;
    let mut runs = 5usize;
    let mut max_context = 2048usize;
    let mut prefill_chunk = 512usize;
    let mut weight_format = WeightFormat::default();
    let mut device_id = 0i32;
    let mut enable_graph = true;
    let mut compare_graph = false;
    let mut json_out: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        let flag = arg.as_str();
        match flag {
            "--prompts" => prompts = parse_usize_list(&value::<String>(&mut args, flag)?, flag)?,
            "--batches" => batches = parse_usize_list(&value::<String>(&mut args, flag)?, flag)?,
            "--decode-steps" => decode_steps = value(&mut args, flag)?,
            "--compare-sampling" => compare_sampling = true,
            "--temperature" => temperature = Some(value(&mut args, flag)?),
            "--top-k" => top_k = Some(value(&mut args, flag)?),
            "--top-p" => top_p = Some(value(&mut args, flag)?),
            "--seed" => seed = value(&mut args, flag)?,
            "--sample-steps" => sample_steps = value(&mut args, flag)?,
            "--warmup" => warmup = value(&mut args, flag)?,
            "--runs" => runs = value(&mut args, flag)?,
            "--max-context" => max_context = value(&mut args, flag)?,
            "--prefill-chunk" => prefill_chunk = value(&mut args, flag)?,
            "--weight-format" => weight_format = value(&mut args, flag)?,
            "--device" => device_id = value(&mut args, flag)?,
            "--no-graph" => enable_graph = false,
            "--compare-graph" => compare_graph = true,
            "--json" => json_out = Some(value(&mut args, flag)?),
            _ => return Err(format!("Unknown option {flag}\n{USAGE}")),
        }
    }

    let modes = sampling_modes(compare_sampling, temperature, top_k, top_p)?;
    if runs == 0 || decode_steps == 0 || sample_steps == 0 {
        return Err("--runs, --decode-steps, and --sample-steps must be positive".into());
    }
    if !(1..=max_context).contains(&prefill_chunk) || batches.iter().any(|&b| b > 16) {
        return Err("--prefill-chunk must be in 1..=max-context and batches in 1..=16".into());
    }
    let config = RunConfig {
        decode_steps,
        sample_steps,
        warmup,
        runs,
        seed,
    };
    let max_batch = *batches.iter().max().unwrap();
    let max_prompt = *prompts.iter().max().unwrap();
    if max_prompt
        .checked_add(decode_steps)
        .is_none_or(|len| len > max_context)
    {
        return Err(format!(
            "max_prompt ({max_prompt}) + decode_steps ({decode_steps}) > max_context ({max_context})"
        ));
    }

    let (device_name, sm_major, sm_minor) = device_info(device_id).expect("device_info");
    let t0 = Instant::now();
    let model = Model::load_with_format(&model_dir, device_id, weight_format).expect("load model");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let weight_bytes = model.meta().total_weight_bytes;

    println!(
        "Model: {} | format={weight_format:?} | Device: {device_name} (sm_{sm_major}{sm_minor}) | load={load_ms:.1} ms | weights={:.1} MB | decode_steps={decode_steps} warmup={warmup} runs={runs} sample_steps={sample_steps} seed={seed}",
        model.meta().architecture, (weight_bytes as f64) / 1e6
    );

    for &mode in &modes {
        println!(
            "  {:<11} temperature={} top-k={} top-p={}",
            mode_name(mode),
            mode.temperature,
            mode.top_k,
            mode.top_p
        );
    }

    let mut results = Vec::new();
    let mut measure = |session: &mut Session, bs, prompt| {
        for &mode in &modes {
            let pt = run_point(session, bs, prompt, mode, config);
            print_row(&pt);
            results.push(pt);
        }
    };
    let session_config = SessionConfig {
        max_batch,
        max_context,
        max_prefill_chunk: prefill_chunk,
        enable_cuda_graph: enable_graph,
    };
    if compare_graph && enable_graph {
        let mut sess_off = model
            .open_session(SessionConfig {
                enable_cuda_graph: false,
                ..session_config
            })
            .expect("open session (graph off)");
        measure(&mut sess_off, batches[0], prompts[0]);
    }
    let mut session = model.open_session(session_config).expect("open session");
    for &p_len in &prompts {
        for &bs in &batches {
            measure(&mut session, bs, p_len);
        }
    }

    if let Some(path) = json_out {
        let report = BenchReport {
            model_dir: model_dir.display().to_string(),
            weight_format,
            device_name,
            sm_major,
            sm_minor,
            load_ms,
            weight_bytes,
            max_batch,
            max_context,
            seed,
            warmup,
            runs,
            sample_steps,
            prefill_chunk,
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

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_sampling_covers_each_mode() {
        let modes = sampling_modes(true, None, None, None).unwrap();
        assert_eq!(
            modes.iter().copied().map(mode_name).collect::<Vec<_>>(),
            ["greedy", "temperature", "top-k", "top-p", "top-k+p"]
        );
        assert_eq!((modes[3].top_k, modes[3].top_p), (0, 0.9));
        assert_eq!(
            (modes[4].temperature, modes[4].top_k, modes[4].top_p),
            (0.7, 40, 0.9)
        );
    }

    #[test]
    fn single_mode_defaults_to_greedy_and_checks_sampling_params() {
        assert_eq!(
            mode_name(sampling_modes(false, None, None, None).unwrap()[0]),
            "greedy"
        );
        let custom = sampling_modes(false, Some(0.5), None, Some(0.95)).unwrap();
        assert_eq!(mode_name(custom[0]), "top-p");
        assert!(sampling_modes(false, Some(f32::NAN), None, None).is_err());
        assert!(sampling_modes(true, None, Some(0), None).is_err());
        assert!(sampling_modes(true, None, None, Some(1.)).is_err());
    }
}
