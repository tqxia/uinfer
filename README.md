# uinfer

Zero-PyTorch, zero-LibTorch, mini-megakernel LLM inference engine in **Rust + pure CUDA**.
Built for NVIDIA GB10 (`sm_121`, CUDA 13.0) with a strict separation between **model-independent infrastructure** and **per-family model definitions**.
PyTorch and Hugging Face `transformers` are kept strictly offline in `tools/validation/validate.py` as the numerical verification oracle.

## Architecture

Every layer outside `runtime/core/src/models/<family>/` is 100% model-independent:

- **`kernels/`** — Pure, stateless, standalone CUDA C++17 kernel library (`libuinfer_kernels.a`, compiled by `runtime/core/build.rs` via `nvcc`; zero model names, zero internal state, zero GPU/host allocations, zero stream syncs — reusable outside `uinfer`):
  - `include/uinfer_ops.h` — Pure stateless C ABI taking explicit device pointers and a caller-supplied `cudaStream_t`.
  - `src/linear.cu` — Warp-per-row, zero-shared-memory, weight-stationary GEMV for BF16, FP8 and INT8 weights (`M = 1..8`, BF16 activations, FP32 accumulation). Larger matrices use BF16 `cublasLtMatmul` with FP32 accumulation on the caller’s handle and workspace.
  - `src/norm_act.cu` — `embedding_lookup`, `rmsnorm` (standard `w` and zero-centered `1 + w`), `fused_add_rmsnorm`, `silu_mul`, `gated_rmsnorm`, and `gather_last`.
  - `src/rope_kv.cu` — Fused QKV split + optional Q/K RMSNorm + full/partial RoPE (`head_dim ∈ {128, 256}`, optional interleaved `[q, gate]`) + in-place KV cache write.
  - `src/attention.cu` — Templated Split-KV FlashDecoding (`head_dim ∈ {128, 256}`, optional fused `* sigmoid(gate)`, CUDA-Graph capturable) and causal online-softmax prefill attention. On SM80+, gated 256-dimensional heads use tiled BF16 Tensor Core attention for batches 1–8 and query widths of at least 64 tokens.
  - `src/deltanet.cu` — PyTorch-free fused decode/short-seq (`< 16`) + `BF16x3` Tensor Core chunked prefill (`>= 16`) GatedDeltaNet kernels with strided packed input and `slot_ids`.
  - `src/sampler.cu` — Batched BF16 greedy argmax with deterministic tie breaking.
  - `src/sampling.cu` — Batched temperature, top-k and top-p sampling. A histogram over BF16 scores and two levels of prefix sums find the cutoffs and the sampled token. The sampler reuses the cuBLASLt workspace on the session stream.
- **`runtime/`** — Production Rust runtime (zero tooling dependencies):
  - `runtime/core/` (`uinfer-core`, pure library crate):
    - **Model-independent infrastructure**: `src/cuda/` (RAII `GpuBuffer`, `CudaCtx`, `CudaGraph`, generic `DecodeGraphCache`, typed `ops::*` wrappers), `src/loader/` (`mmap` `ShardSet`, shape/dtype validation, packed BF16 upload, `collect_eos_ids`), and `src/model.rs` (`ModelMeta`, `ModelBackend` & `ModelExecutor` traits, `Model::load` auto-dispatch, generic `Session`).
    - **Model-specific implementations**: `src/models/mod.rs` (registry keyed by `config.json` `model_type`), `src/models/qwen3/` (Qwen3 dense — e.g. `Qwen3-0.6B`), and `src/models/qwen35/` (Qwen3.5 hybrid GDN + gated full-attention — e.g. `Qwen3.5-0.8B`).
  - `runtime/engine/` (`uinfer-engine` + `uinfer` CLI): 100% model-independent continuous-batching `Scheduler<B: BatchBackend>`, `tokenizers` + `minijinja` chat templates, and Prometheus metrics.
  - `runtime/server/` (`uinfer-server` + `uinfer_serve`): 100% model-independent Axum OpenAI-compatible HTTP/SSE server (`/health`, `/ready`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` with `stream_options.include_usage`).
- **`tools/`** — Separate tooling crates and dev-only validation oracle:
  - `tools/benchmark/` (`uinfer_bench`): Pure-Rust, single-load benchmark for prefill, decode and isolated sampling. Supports batch scaling, CUDA Graph comparisons, JSON export and profiling with `nsys` or `ncu`.
  - `tools/validation/native/` (`uinfer_validate`): Native trace driver for teacher-forced validation.
  - `tools/validation/validate.py`: Unified dev-only PyTorch/HF numerical oracle (`<= 5%` rel-L2 & peak-rel policy + CUDA Graph bitwise parity).

## Adding a New Model Family

1. **Add any missing CUDA op primitive** to `kernels/` (only if the architecture needs a new kernel, e.g. an MoE top-k router or grouped GEMM) and expose a thin typed wrapper in `runtime/core/src/cuda/ops.rs`.
2. **Create `runtime/core/src/models/<family>/`** with `config.rs`, `weights.rs`, `forward.rs`, and `mod.rs` implementing `ModelBackend` + `ModelExecutor`.
3. **Register its `model_type`** in `runtime/core/src/models/mod.rs` (3 lines). CLI (`uinfer`), HTTP server (`uinfer_serve`), benchmark (`uinfer_bench`), and validation driver (`uinfer_validate`) pick it up automatically.

## Build

Requires Rust (`cargo`) and CUDA Toolkit (`nvcc`, `libcudart`, `libcublasLt`). No Python, no LibTorch, no CMake:

```bash
cargo build --workspace --release
cargo test --workspace
```

Override target GPU architecture with `UINFER_CUDA_ARCH=sm_121` (auto-detected via `nvidia-smi` by default).

## Usage

### Borrowed logits in Rust

Each session step returns a `LogitsView<'_>` that borrows the executor's output buffer.
Sample or read it before advancing or resetting the session, even when switching slots.
An owned FP32 snapshot stays valid across steps.

```rust
let logits = session.step_slot(0, &prompt)?;
let token = logits.sample_batch(&[row], &[true])?[0];
let snapshot = logits.read_f32()?; // Optional GPU-to-host copy
let next = session.step_decode_slots(&[0], &[token])?;
```

Use `logits.batch()` and `logits.vocab_size()` to get the dimensions of the view.

A batch can mix greedy and stochastic rows. Temperature zero selects the lowest
token ID with the maximum score. For positive temperatures, the GPU applies
top-k first (zero keeps all tokens), then top-p (one keeps the full remaining
distribution). It draws in descending score order, breaking ties by token ID.
Each request supplies its own uniform draw in `[0, 1)` from Rust. Only the
batch of token IDs is copied back. Inactive rows return zero.

Custom `BatchBackend` implementations define `Logits<'a>` and consume the output in
the associated `sample_batch` function. Model executors can wrap a BF16 buffer with
`LogitsView::from_bf16`.

### Command-line tools

**Standalone CLI (auto-detects model family from `config.json`):**
```bash
target/release/uinfer /path/to/model \
  --prompt "What is the capital of France?" \
  --max-tokens 64
```

**OpenAI-compatible HTTP/SSE server:**
```bash
target/release/uinfer_serve /path/to/model \
  --host 127.0.0.1 --port 8000 \
  --max-batch-size 8 --max-context 4096
```

### Weight-only quantization

The CLI, server and benchmark take `--weight-format bf16|fp8|int8`. BF16 is the
default. Start with the same BF16 safetensors directory for all three formats.
The loader converts each projection once on the GPU, releases its temporary
BF16 buffer and leaves the files on disk unchanged. Pre-quantized checkpoints
with their own scale layouts are unsupported.

```bash
target/release/uinfer /path/to/Qwen3.5-4B --weight-format fp8 \
  --prompt "What is the capital of France?" --max-tokens 64
```

In Rust use `Model::load_with_format(dir, 0, WeightFormat::Fp8)?` or set
`EngineConfig::weight_format`. `Model::load(dir, 0)?` selects BF16.

- Qwen3 and Qwen3.5 compress the MLP and attention projections in every block,
  including the packed GatedDeltaNet projections. Embeddings and the vocabulary
  projection stay BF16 even when tied. Norms, convolution, KV cache and recurrent
  state keep their original precision.
- Each output row uses one FP32 scale equal to its absolute maximum divided by
  448 for FP8 E4M3 or 127 for symmetric INT8. A zero row uses scale 1.
  The reported weight footprint includes the scales and counts tied weights once.
- With up to eight input rows, the GEMV kernel unpacks eight weights per lane
  into registers and reuses them across the batch. With more rows, the session
  expands weights into BF16 tiles in 8 MiB of its existing cuBLASLt workspace.
  Both paths use BF16 activations and FP32 accumulation. This trades some
  prefill latency for lower weight bandwidth during decode.

### Benchmarking

`uinfer_bench` defaults to greedy decoding. Use `--compare-sampling` to run
greedy, temperature only, top-k, top-p, and top-k with top-p in one model load.
The comparison defaults to temperature 0.7, K = 40 and P = 0.9.

```bash
target/release/uinfer_bench /path/to/model --compare-graph
target/release/uinfer_bench /path/to/model --compare-sampling \
  --prompts 128 --batches 1,8 --seed 42 --json sampling.json
target/release/uinfer_bench /path/to/model --temperature 0.8 --top-p 0.95 \
  --top-k 20 --seed 42 --batches 4 --sample-steps 32
```

- **Prefill** includes the first sampled token after the final prompt chunk.
  Intermediate chunks use `Session::prefill_chunk` to update the model state
  without computing logits. Use `step_explicit` when the chunk's logits are needed.
  `step_slot` and the scheduler handle intermediate chunks automatically.
- **Decode** includes the model step, a fresh draw per stochastic request and the return of token IDs.
- **Sample** measures one batch in isolation on fixed prefill logits and fixed draws, including token readback. Each run averages `--sample-steps` calls (default 16). This timing is separate from prefill and decode.

Each run restarts row `i` with seed `seed + i`. JSON includes per-run samples
and medians, with sampling in microseconds per batch and decode in milliseconds
per step. Combine `--compare-graph` with `--compare-sampling` to compare graph
settings for every mode at the first prompt length and batch size.

### Validation

The standalone attention test checks padded rows, non-contiguous slots, cached
prefixes and partial tiles against an independent causal CPU reference.

```bash
cargo test --release -p uinfer-core --test prefill -- --ignored
```

The sampler tests compare against a sorted CPU reference and require only a CUDA device.
The ordering tests also exercise sampling between graph replays on a loaded model.

```bash
cargo test --release -p uinfer-core --test sampling -- --ignored --test-threads=1
UINFER_TEST_MODEL=/path/to/model cargo test --release -p uinfer-core \
  --test cuda_ordering -- --ignored --test-threads=1
```

**Validation against unmodified HF PyTorch (dev-only):**
```bash
python3 tools/validation/validate.py --model-dir /path/to/model
```

**Weight-only validation**

The CUDA test covers rounding, zero rows, all eight GEMV specializations,
and GEMM across a partial final weight tile.

```bash
cargo test --release -p uinfer-core --test linear -- --ignored
python3 tools/validation/validate.py --model-dir /path/to/Qwen3.5-4B \
  --weight-format fp8 --check-batches
```

`--check-batches` adds 150 checks across batches 1, 2, 4 and 8 at prompt
lengths 128 and 512. Each row includes the final prompt logits and four
teacher-forced decode steps. The 40 original checks still run.

For FP8 and INT8 the validator computes two references on the same input
tokens. It checks the native logits against HF after an independent PyTorch
round trip through the chosen weight format, using the original 5% relative
L2 and peak error limits and requiring byte-identical graph replay. It also
reports how often the native logits meet those limits against the **original
BF16** model. This second measurement captures quantization drift and does
not affect the exit status. The per-row `validation.json` includes both
comparisons. Greedy continuations always use the BF16 HF model as reference.

## Measured Results (NVIDIA GB10, `sm_121`, CUDA 13.0)

- **Release binaries** include `uinfer` (9.1 MiB), `uinfer_serve` (11.0 MiB), `uinfer_bench` (2.2 MiB) and `uinfer_validate` (2.2 MiB). The GPU dependencies are `libcudart.so.13` and `libcublasLt.so.13`.
- **Validation vs. unmodified HF PyTorch (`<= 5%` rel-L2 & peak-rel policy across short prefill, >600-token chunked prefill, ragged non-contiguous batching `slots=[0, 3, 6]`, and CUDA Graph parity):**
  - **Qwen3-0.6B (`qwen3`):** `0 / 40` failures | worst `rel_l2 = 4.48%` | worst `peak_rel = 2.31%` | `40 / 40` top-1 | CUDA Graph bitwise exact | both greedy continuations 100% exact.
  - **Qwen3.5-0.8B** (`qwen3_5`) passed all 40 checks with worst `rel_l2 = 2.47%` and worst `peak_rel = 2.32%`. All top-1 tokens matched and CUDA Graphs produced identical bytes. One of two greedy continuations matched HF exactly. Both were unchanged from `058e94b`.
  - **Qwen3.5-4B** (`qwen3_5`) passed all 40 checks with worst `rel_l2 = 2.24%` and worst `peak_rel = 1.52%`. All top-1 tokens and both greedy continuations matched. CUDA Graphs on and off produced identical bytes.
- **Greedy decoding** uses `uinfer_bench` with 64 decode steps. The table shows the median of five runs.

| Model | Batch | Prompt | CUDA Graph | Prefill | Decode | Effective Weight BW |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-0.6B** (1.19 GB) | 1 | 128 | OFF | 17.00 ms (7.5k tok/s) | 6.36 ms/step (157.2 tok/s) | 187.4 GB/s |
| **Qwen3-0.6B** (1.19 GB) | 1 | 128 | ON | 16.95 ms (7.6k tok/s) | **5.64 ms/step (177.4 tok/s)** | **211.5 GB/s** |
| **Qwen3-0.6B** (1.19 GB) | 8 | 128 | ON | 33.74 ms (30.3k tok/s) | **6.57 ms/step (1,217 tok/s agg)** | 181.3 GB/s |
| **Qwen3-0.6B** (1.19 GB) | 1 | 512 | ON | 34.29 ms (14.9k tok/s) | 5.88 ms/step (170.1 tok/s) | 202.8 GB/s |
| **Qwen3.5-0.8B** (1.50 GB) | 1 | 128 | OFF | 11.45 ms (11.2k tok/s) | 7.49 ms/step (133.5 tok/s) | 201.0 GB/s |
| **Qwen3.5-0.8B** (1.50 GB) | 1 | 128 | ON | 11.67 ms (11.0k tok/s) | **6.92 ms/step (144.4 tok/s)** | **217.3 GB/s** |
| **Qwen3.5-0.8B** (1.50 GB) | 8 | 128 | ON | 27.17 ms (37.7k tok/s) | **8.44 ms/step (948 tok/s agg)** | 178.4 GB/s |
| **Qwen3.5-0.8B** (1.50 GB) | 1 | 512 | ON | 20.99 ms (24.4k tok/s) | 6.90 ms/step (144.9 tok/s) | 218.1 GB/s |

### Batched sampling on Qwen3.5-0.8B

The following medians cover two sets of five runs with a 128-token prompt,
64 decode steps, CUDA Graphs enabled, seed 42 and the default
`--compare-sampling` settings. Each isolated measurement averages 16 draws.

| Sampling mode | Batch 1 decode (ms/step) | Batch 8 decode (ms/step) | Batch 8 sampling (µs/batch) | Batch 8 throughput (tokens/s) |
|---|---:|---:|---:|---:|
| Greedy | 7.05 | 8.67 | 58.6 | 922.9 |
| Temperature only | 7.09 | 8.89 | 527.5 | 899.7 |
| Top-k | 7.10 | 8.87 | 499.7 | 901.5 |
| Top-p | 7.17 | 8.87 | 501.0 | 901.7 |
| Top-k then top-p | 7.11 | 8.99 | 518.4 | 889.5 |

### Qwen3.5-4B BF16 prefill on GB10

Median prefill latency in milliseconds, from `058e94b` to tiled attention
and cache-only intermediate chunks. Each cell combines two passes of five
measured runs, with two warmups per configuration. The second pass reversed
the prompt and batch order. These are direct engine timings for equal-length
prompts, including the first sampled token. The server schedules prefill
one chunk at a time across requests.

| Batch | 32 tokens | 128 tokens | 512 tokens | 1,024 tokens |
|---:|---:|---:|---:|---:|
| 1 | 41.2 → 41.1 | 47.0 → 46.7 | 78.3 → 71.2 | 172.6 → 134.8 |
| 2 | 44.2 → 44.2 | 56.2 → 54.9 | 136.1 → 121.6 | 303.5 → 235.1 |
| 4 | 48.1 → 48.4 | 72.3 → 71.0 | 261.0 → 231.2 | 589.7 → 453.2 |
| 8 | 58.2 → 57.7 | 124.0 → 120.9 | 525.7 → 467.6 | 1188.1 → 926.0 |

The 32-token case uses the original attention kernel. A 1,024-token prompt
uses two 512-token chunks. The first chunk stops after updating the last layer's
cache. Only the final chunk runs the vocabulary projection and produces logits.

```bash
target/release/uinfer_bench /path/to/Qwen3.5-4B --prompts 32,128,512,1024 \
  --batches 1,2,3,4,5,6,7,8 --prefill-chunk 512 --max-context 2048 \
  --warmup 2 --runs 5 --decode-steps 2 --sample-steps 1 --seed 42 --json prefill.json
```

### Qwen3.5-4B weight-only inference on GB10

Resident weight storage fell from 8.41 GB to 4.85 GB with either 8-bit
format. These are direct engine measurements with greedy sampling and CUDA
Graphs enabled. Decode columns show **aggregate tokens/s** and prefill columns
show **milliseconds to the first token** for the whole batch. Each entry is
the median of five runs after two warmups, with 64 decode steps per run.

| Prompt | Batch | BF16 decode | FP8 decode | INT8 decode | BF16 prefill | FP8 prefill | INT8 prefill |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 26.1 | 45.4 | 45.3 | 46.9 | 74.6 | 72.1 |
| 128 | 2 | 51.0 | 88.1 | 87.8 | 55.5 | 76.1 | 73.8 |
| 128 | 4 | 99.2 | 165.7 | 166.5 | 70.7 | 105.6 | 103.5 |
| 128 | 8 | 187.7 | 299.7 | 299.8 | 120.6 | 158.6 | 158.5 |
| 512 | 1 | 24.5 | 45.1 | 42.0 | 71.5 | 106.3 | 105.5 |
| 512 | 2 | 50.6 | 87.2 | 87.1 | 121.2 | 160.3 | 159.0 |
| 512 | 4 | 98.5 | 164.6 | 164.1 | 229.5 | 279.8 | 279.9 |
| 512 | 8 | 185.5 | 294.8 | 294.2 | 472.0 | 516.5 | 516.9 |

The batch-1 timings at 512 tokens varied across runs. A separate one-slot
repeat measured 26.1 tokens/s in BF16, 41.9 in FP8 and 42.2 in INT8. At
128 tokens, FP8 and INT8 throughput differed by less than 0.5% for every
batch size.

All three formats passed 190/190 logit checks with matching HF weights and
produced byte-identical logits with graphs on and off. The two original greedy
continuations matched BF16 for all formats. The 8-bit formats showed different
levels of drift from the unmodified BF16 HF reference.

| Weights | Within both 5% limits, original 40 | Within both limits, extra 150 | Worst relative L2 vs BF16 | Top-1 vs BF16 |
|---|---:|---:|---:|---:|
| BF16 | 40 | 150 | 2.24% | 186/190 |
| FP8 | 16 | 0 | 10.97% | 185/190 |
| INT8 | 38 | 131 | 6.35% | 185/190 |

```bash
for fmt in bf16 fp8 int8; do
  target/release/uinfer_bench /path/to/Qwen3.5-4B --weight-format "$fmt" \
    --prompts 128,512 --batches 1,2,4,8 --decode-steps 64 --warmup 2 --runs 5 \
    --json "$fmt.json"
done
```
