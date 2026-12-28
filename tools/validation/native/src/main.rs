//! Native validation trace driver (`uinfer_validate`).
//! Executes teacher-forced steps and greedy cases from a JSON manifest, writing
//! FP32 logit binaries and a JSON summary with zero Python/LibTorch dependency.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uinfer_core::{device_info, Model, SampleRow, SessionConfig, WeightFormat};

#[derive(Debug, Deserialize)]
struct Manifest {
    model_dir: String,
    #[serde(default)]
    weight_format: WeightFormat,
    #[serde(default)]
    device_id: i32,
    #[serde(default = "default_max_batch")]
    max_batch: usize,
    #[serde(default = "default_max_context")]
    max_context: usize,
    #[serde(default = "default_max_prefill_chunk")]
    max_prefill_chunk: usize,
    #[serde(default = "default_true")]
    enable_cuda_graph: bool,
    output_dir: String,
    #[serde(default)]
    teacher_cases: Vec<TeacherCase>,
    #[serde(default)]
    greedy_cases: Vec<GreedyCase>,
}

fn default_max_batch() -> usize {
    8
}
fn default_max_context() -> usize {
    2048
}
fn default_max_prefill_chunk() -> usize {
    512
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct TeacherStep {
    slots: Vec<usize>,
    rows: Vec<Vec<i64>>,
    #[serde(default)]
    save_logits: bool,
}

#[derive(Debug, Deserialize)]
struct TeacherCase {
    name: String,
    steps: Vec<TeacherStep>,
}

#[derive(Debug, Deserialize)]
struct GreedyCase {
    name: String,
    prompt: Vec<i64>,
    max_new_tokens: usize,
    #[serde(default)]
    eos_ids: Vec<i64>,
}

#[derive(Debug, Serialize)]
struct StepOutput {
    step_idx: usize,
    batch: usize,
    vocab_size: usize,
    top1_tokens: Vec<i64>,
    logits_file: Option<String>,
}

#[derive(Debug, Serialize)]
struct TeacherResult {
    name: String,
    steps: Vec<StepOutput>,
}

#[derive(Debug, Serialize)]
struct GreedyResult {
    name: String,
    generated: Vec<i64>,
}

#[derive(Debug, Serialize)]
struct Summary {
    weight_format: WeightFormat,
    device_name: String,
    sm_major: i32,
    sm_minor: i32,
    load_ms: f64,
    weight_bytes: usize,
    state_bytes: usize,
    vocab_size: usize,
    teacher_results: Vec<TeacherResult>,
    greedy_results: Vec<GreedyResult>,
}

fn write_f32_le(path: &PathBuf, data: &[f32]) -> std::io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    fs::write(path, bytes)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: uinfer_validate <manifest.json>");
        std::process::exit(2);
    }
    let manifest_txt = fs::read_to_string(&args[1]).expect("read manifest");
    let manifest: Manifest = serde_json::from_str(&manifest_txt).expect("parse manifest");
    let out_dir = PathBuf::from(&manifest.output_dir);
    fs::create_dir_all(&out_dir).expect("create output_dir");

    let (device_name, sm_major, sm_minor) =
        device_info(manifest.device_id).expect("cuda device_info");

    let t0 = Instant::now();
    let model = Model::load_with_format(
        &manifest.model_dir,
        manifest.device_id,
        manifest.weight_format,
    )
    .expect("load model");
    let mut session = model
        .open_session(SessionConfig {
            max_batch: manifest.max_batch,
            max_context: manifest.max_context,
            max_prefill_chunk: manifest.max_prefill_chunk,
            enable_cuda_graph: manifest.enable_cuda_graph,
        })
        .expect("open session");
    session.sync().expect("sync after load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut teacher_results = Vec::new();
    for tc in &manifest.teacher_cases {
        session.reset_all().expect("reset_all");
        let mut steps_out = Vec::new();
        for (si, st) in tc.steps.iter().enumerate() {
            let row_refs: Vec<&[i64]> = st.rows.iter().map(Vec::as_slice).collect();
            let logits = session
                .step_explicit(&st.slots, &row_refs)
                .expect("step_explicit");
            let greedy_params = vec![
                SampleRow {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    uniform: 0.0,
                };
                logits.batch()
            ];
            let active = vec![true; logits.batch()];
            let top1_tokens = logits
                .sample_batch(&greedy_params, &active)
                .expect("sample_batch");

            let logits_file = if st.save_logits {
                let f32s = logits.read_f32().expect("read logits");
                let fname = format!("{}_step{:03}.f32", tc.name, si);
                write_f32_le(&out_dir.join(&fname), &f32s).expect("write logits");
                Some(fname)
            } else {
                None
            };
            steps_out.push(StepOutput {
                step_idx: si,
                batch: logits.batch(),
                vocab_size: logits.vocab_size(),
                top1_tokens,
                logits_file,
            });
        }
        teacher_results.push(TeacherResult {
            name: tc.name.clone(),
            steps: steps_out,
        });
    }

    let mut greedy_results = Vec::new();
    for gc in &manifest.greedy_cases {
        let eos = if gc.eos_ids.is_empty() {
            model.meta().eos_token_ids.clone()
        } else {
            gc.eos_ids.clone()
        };
        let generated = session
            .generate_greedy(0, &gc.prompt, gc.max_new_tokens, &eos)
            .expect("generate_greedy");
        greedy_results.push(GreedyResult {
            name: gc.name.clone(),
            generated,
        });
    }

    let summary = Summary {
        weight_format: manifest.weight_format,
        device_name,
        sm_major,
        sm_minor,
        load_ms,
        weight_bytes: model.meta().total_weight_bytes,
        state_bytes: session.total_state_bytes(),
        vocab_size: model.meta().vocab_size,
        teacher_results,
        greedy_results,
    };
    let summary_json = serde_json::to_string_pretty(&summary).expect("serialize summary");
    fs::write(out_dir.join("summary.json"), &summary_json).expect("write summary.json");
    println!("{summary_json}");
}
