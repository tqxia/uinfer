//! GB10 regression tests for consecutive steps and state reuse.
//! Set UINFER_TEST_MODEL to a local Qwen3.5-0.8B checkpoint and run
//! cargo test --release -p uinfer-core --test cuda_ordering -- --ignored --test-threads=1

use std::ffi::c_void;
use std::time::Duration;
use uinfer_core::cuda::{CudaCtx, GpuBuffer};
use uinfer_core::{ErrorKind, LogitsView, Model, Result, SampleRow, Session, SessionConfig};

extern "C" {
    fn cudaDeviceSynchronize() -> i32;
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        callback: extern "C" fn(*mut c_void),
        user_data: *mut c_void,
    ) -> i32;
}

fn session() -> Result<Session> {
    let dir = std::env::var("UINFER_TEST_MODEL").expect("set UINFER_TEST_MODEL");
    Model::load(dir, 0)?.open_session(SessionConfig {
        max_batch: 1,
        max_context: 2048,
        max_prefill_chunk: 512,
        enable_cuda_graph: true,
    })
}

fn wait_for_device() {
    // SAFETY: The calling thread has selected the model device.
    assert_eq!(unsafe { cudaDeviceSynchronize() }, 0);
}

fn assert_same_logits(expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    let mismatches = expected
        .iter()
        .zip(actual)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(mismatches, 0, "different logits for identical input");
}

#[test]
#[ignore = "requires a CUDA device and Qwen3.5-0.8B weights"]
fn automatic_prefill_matches_three_synchronized_chunks() -> Result<()> {
    let mut s = session()?;
    let ids: Vec<i64> = (0..1536).map(|i| 100 + (433 * i + 19) % 18000).collect();
    wait_for_device();
    let (prefix, last) = ids.split_at(1024);
    for chunk in prefix.chunks(512) {
        s.step_slot(0, chunk)?;
        s.sync()?;
    }
    let expected = s.step_slot(0, last)?.read_f32()?;
    s.reset_all()?;
    // Exclude reset timing from this test.
    wait_for_device();
    let logits = s.step_slot(0, &ids)?;
    assert_same_logits(&expected, &logits.read_f32()?);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn borrowed_logits_check_shape_and_support_repeated_reads() -> Result<()> {
    let ctx = CudaCtx::new(0, 2, 2)?;
    // Two rows of BF16 scores with distinct maxima.
    let scores = [1.0_f32, 3.0, 2.0, 1.0, 2.0, 3.0];
    let bytes = scores
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
        .collect::<Vec<_>>();
    let mut buffer = GpuBuffer::from_host_bytes(&bytes)?;
    wait_for_device();
    for (batch, vocab) in [(0, 3), (1, 0), (3, 2), (2, 4), (2, usize::MAX)] {
        let result = LogitsView::from_bf16(&ctx, &mut buffer, batch, vocab);
        assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    let logits = LogitsView::from_bf16(&ctx, &mut buffer, 2, 3)?;
    assert_eq!((logits.batch(), logits.vocab_size()), (2, 3));
    let greedy = SampleRow {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        uniform: 0.0,
    };
    let rows = [greedy; 2];
    let error = logits.sample_batch(&rows, &[true]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let error = logits.sample_batch(&[greedy], &[true; 2]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(logits.sample_batch(&rows, &[true, false])?, [1, 0]);
    assert_eq!(logits.sample_batch(&rows, &[true; 2])?, [1, 2]);
    let top_one = SampleRow {
        temperature: 1.0,
        top_k: 1,
        uniform: 0.5,
        ..greedy
    };
    assert_eq!(logits.sample_batch(&[greedy, top_one], &[true; 2])?, [1, 2]);
    let snapshot = logits.read_f32()?;
    assert_eq!(logits.read_f32()?, scores);
    buffer.zero_all()?;
    wait_for_device();
    assert_eq!(snapshot, scores);
    Ok(())
}

extern "C" fn delay_default_stream(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(250));
}

#[test]
#[ignore = "requires a CUDA device and Qwen3.5-0.8B weights"]
fn reused_slot_matches_fresh_slot_with_default_stream_busy() -> Result<()> {
    let mut s = session()?;
    wait_for_device();
    let logits = s.step_slot(0, &[1234])?;
    let expected = logits.read_f32()?;
    s.reset_slot(0)?;
    wait_for_device();
    s.step_slot(0, &[100; 64])?;
    s.sync()?;
    // SAFETY: CUDA's default stream is null. The callback has static lifetime,
    // ignores its null argument, and makes no CUDA calls.
    let status = unsafe {
        cudaLaunchHostFunc(
            std::ptr::null_mut(),
            delay_default_stream,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(status, 0);
    s.reset_slot(0)?;
    let logits = s.step_slot(0, &[1234])?;
    let actual = logits.read_f32()?;
    wait_for_device();
    assert_same_logits(&expected, &actual);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device and Qwen3.5-0.8B weights"]
fn sampling_between_graph_replays_preserves_logits() -> Result<()> {
    // Batch 16 routes linear projections through cuBLASLt, whose scratch
    // allocation is reused by the sampler between replays.
    let dir = std::env::var("UINFER_TEST_MODEL").expect("set UINFER_TEST_MODEL");
    let mut s = Model::load(dir, 0)?.open_session(SessionConfig {
        max_batch: 16,
        max_context: 64,
        max_prefill_chunk: 32,
        enable_cuda_graph: true,
    })?;
    let slots: Vec<_> = (0..16).collect();
    let rows: Vec<_> = (0..16)
        .map(|i| SampleRow {
            temperature: 0.7,
            top_k: if i % 2 == 0 { 0 } else { 40 },
            top_p: 0.9,
            uniform: i as f32 / 16.0,
        })
        .collect();
    // Teacher-force identical inputs with and without intervening draws.
    let mut run = |sample: bool| -> Result<Vec<f32>> {
        s.reset_all()?;
        for step in 0..3 {
            let inputs: Vec<_> = (0..16).map(|i| 100 + step * 16 + i).collect();
            let logits = s.step_decode_slots(&slots, &inputs)?;
            if sample {
                let tokens = logits.sample_batch(&rows, &[true; 16])?;
                assert_eq!(tokens, logits.sample_batch(&rows, &[true; 16])?);
            }
        }
        s.step_decode_slots(&slots, &[737; 16])?.read_f32()
    };
    assert_same_logits(&run(false)?, &run(true)?);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device and UINFER_TEST_MODEL"]
fn cache_only_prefill_matches_full_steps_across_graph_replays() -> Result<()> {
    let mut s = Model::load(std::env::var("UINFER_TEST_MODEL").unwrap(), 0)?.open_session(
        SessionConfig {
            max_batch: 4,
            max_context: 256,
            max_prefill_chunk: 128,
            enable_cuda_graph: true,
        },
    )?;
    let slots = [3, 1];
    let prompt: Vec<_> = (100..197).collect();
    let rows: [&[i64]; 2] = [&prompt, &prompt[..17]];
    let bridge: [&[i64]; 2] = [&[300], &[500]];
    s.step_explicit(&slots, &rows)?;
    s.step_explicit(&slots, &bridge)?;
    let expected = s.step_decode_slots(&slots, &[123, 456])?.read_f32()?;
    s.reset_all()?;
    s.prefill_chunk(&slots, &rows)?;
    // A one-token prefix must not overwrite or reuse the cached logits graph.
    s.prefill_chunk(&slots, &bridge)?;
    let actual = s.step_decode_slots(&slots, &[123, 456])?.read_f32()?;
    assert_same_logits(&expected, &actual);
    Ok(())
}
