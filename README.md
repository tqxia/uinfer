# uinfer

Zero-PyTorch, zero-LibTorch, mini-megakernel LLM inference engine in **Rust + pure CUDA**.
Built for NVIDIA GB10 (`sm_121`, CUDA 13.0) with a strict separation between **model-independent infrastructure** and **per-family model definitions**.
PyTorch and Hugging Face `transformers` are kept strictly offline in `tools/validation/validate.py` as the numerical verification oracle.

## Architecture

Every layer outside `runtime/core/src/models/<family>/` is 100% model-independent:

- **`kernels/`** — Pure, stateless, standalone CUDA C++17 kernel library (`libuinfer_kernels.a`, compiled by `runtime/core/build.rs` via `nvcc`; zero model names, zero internal state, zero GPU/host allocations, zero stream syncs — reusable outside `uinfer`):
  - `include/uinfer_ops.h` — Pure stateless C ABI taking explicit device pointers and a caller-supplied `cudaStream_t`.
  - `src/linear.cu` — Warp-per-row, zero-shared-memory, 128-bit (`uint4`) weight-stationary BF16 GEMV (`M = 1..8`, FP32 accumulation) + `cublasLtMatmul` (`CUBLAS_COMPUTE_32F`) for prefill (`M > 8`) on caller's handle/workspace.
  - `src/norm_act.cu` — `embedding_lookup`, `rmsnorm` (standard `w` and zero-centered `1 + w`), `fused_add_rmsnorm`, `silu_mul`, `gated_rmsnorm`, and `gather_last`.
  - `src/rope_kv.cu` — Fused QKV split + optional Q/K RMSNorm + full/partial RoPE (`head_dim ∈ {128, 256}`, optional interleaved `[q, gate]`) + in-place KV cache write.
  - `src/attention.cu` — Templated Split-KV FlashDecoding (`head_dim ∈ {128, 256}`, optional fused `* sigmoid(gate)`, CUDA-Graph capturable) and causal online-softmax prefill attention.
  - `src/deltanet.cu` — PyTorch-free fused decode/short-seq (`< 16`) + `BF16x3` Tensor Core chunked prefill (`>= 16`) GatedDeltaNet kernels with strided packed input and `slot_ids`.
  - `src/sampler.cu` — Pure-CUDA batched BF16 greedy argmax kernel (D2H transfer and top-k/top-p sampling live in `runtime/core/`).
- **`runtime/`** — Production Rust runtime (zero tooling dependencies):
  - `runtime/core/` (`uinfer-core`, pure library crate):
    - **Model-independent infrastructure**: `src/cuda/` (RAII `GpuBuffer`, `CudaCtx`, `CudaGraph`, generic `DecodeGraphCache`, typed `ops::*` wrappers), `src/loader/` (`mmap` `ShardSet`, shape/dtype validation, packed BF16 upload, `collect_eos_ids`), and `src/model.rs` (`ModelMeta`, `ModelBackend` & `ModelExecutor` traits, `Model::load` auto-dispatch, generic `Session`).
    - **Model-specific implementations**: `src/models/mod.rs` (registry keyed by `config.json` `model_type`), `src/models/qwen3/` (Qwen3 dense — e.g. `Qwen3-0.6B`), and `src/models/qwen35/` (Qwen3.5 hybrid GDN + gated full-attention — e.g. `Qwen3.5-0.8B`).
  - `runtime/engine/` (`uinfer-engine` + `uinfer` CLI): 100% model-independent continuous-batching `Scheduler<B: BatchBackend>`, `tokenizers` + `minijinja` chat templates, and Prometheus metrics.
  - `runtime/server/` (`uinfer-server` + `uinfer_serve`): 100% model-independent Axum OpenAI-compatible HTTP/SSE server (`/health`, `/ready`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` with `stream_options.include_usage`).
- **`tools/`** — Separate tooling crates and dev-only validation oracle:
  - `tools/benchmark/` (`uinfer_bench`): Pure-Rust, single-load prefill/decode benchmark (effective weight bandwidth, CUDA Graph comparison, batch scaling, JSON export, profiler-ready under `nsys`/`ncu`).
  - `tools/validation/native/` (`uinfer_validate`): Native trace driver for teacher-forced validation.
  - `tools/validation/validate.py`: Unified dev-only PyTorch/HF numerical oracle (`<= 5%` rel-L2 & peak-rel policy + CUDA Graph bitwise parity).

## Adding a New Model Family

1. **Add any missing CUDA op primitive** to `kernels/` (only if the architecture needs a new kernel, e.g. FP8 dequant GEMV/GEMM or MoE top-k router/grouped GEMM) and expose a thin typed wrapper in `runtime/core/src/cuda/ops.rs`.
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

**Pure-Rust Benchmark (zero Python, profiler-ready):**
```bash
target/release/uinfer_bench /path/to/model --compare-graph
```

**Validation against unmodified HF PyTorch (dev-only):**
```bash
python3 tools/validation/validate.py --model-dir /path/to/model
```

## Measured Results (NVIDIA GB10, `sm_121`, CUDA 13.0)

- **Binaries:** `uinfer` (8.8 MB), `uinfer_serve` (11 MB), `uinfer_bench` (1.7 MB), `uinfer_validate` (1.8 MB) — linking only `libcudart.so.13` and `libcublasLt.so.13` (zero `libtorch`, `libc10`, `libpython`).
- **Validation vs. unmodified HF PyTorch (`<= 5%` rel-L2 & peak-rel policy across short prefill, >600-token chunked prefill, ragged non-contiguous batching `slots=[0, 3, 6]`, and CUDA Graph parity):**
  - **Qwen3-0.6B (`qwen3`):** `0 / 40` failures | worst `rel_l2 = 4.48%` | worst `peak_rel = 2.31%` | `40 / 40` top-1 | CUDA Graph bitwise exact | both greedy continuations 100% exact.
  - **Qwen3.5-0.8B (`qwen3_5`):** `0 / 40` failures | worst `rel_l2 = 2.51%` | worst `peak_rel = 2.32%` | `40 / 40` top-1 | CUDA Graph bitwise exact.
- **Native GB10 Benchmarks (`uinfer_bench`, 64 decode steps, median of 5 runs):**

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
