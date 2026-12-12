//! GB10 regression tests for consecutive steps and state reuse.
//! Set UINFER_TEST_MODEL to a local Qwen3.5-0.8B checkpoint and run
//! cargo test --release -p uinfer-core --test cuda_ordering -- --ignored --test-threads=1

use std::ffi::c_void;
use std::time::Duration;
use uinfer_core::{Model, Result, Session, SessionConfig};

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
    let mut last = None;
    for chunk in ids.chunks(512) {
        last = Some(s.step_slot(0, chunk)?);
        s.sync()?;
    }
    let expected = s.read_logits_f32(&last.unwrap())?;
    s.reset_all()?;
    // Exclude reset timing from this test.
    wait_for_device();
    let logits = s.step_slot(0, &ids)?;
    assert_same_logits(&expected, &s.read_logits_f32(&logits)?);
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
    let expected = s.read_logits_f32(&logits)?;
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
    let actual = s.read_logits_f32(&logits)?;
    wait_for_device();
    assert_same_logits(&expected, &actual);
    Ok(())
}
