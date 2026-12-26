//! Standalone BF16 attention regression. No checkpoint required.
use uinfer_core::cuda::{ops, CudaCtx, GpuBuffer};
use uinfer_core::{LogitsView, Result};

fn upload(values: &[f32]) -> Result<GpuBuffer> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_ne_bytes())
        .collect();
    GpuBuffer::from_host_bytes(&bytes)
}

#[test]
#[ignore = "requires CUDA"]
fn gated_prefill_matches_causal_reference_with_ragged_slots() -> Result<()> {
    const D: usize = 256;
    const H: usize = 4;
    const KV: usize = 2;
    const WIDTH: usize = 97;
    const CAP: usize = 109;
    const STRIDE: usize = 2 * (H + KV) * D;
    let slots = [7, 1, 4, 2, 6];
    let lengths = [97, 0, 1, 33, 64];
    let ends = [109, 5, 27, 33, 83];
    let batch = slots.len();
    let ctx = CudaCtx::new(0, 8, batch * WIDTH)?;
    let mut rng = 34u32;
    // Dyadic inputs are exactly representable in BF16.
    let mut data = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 24) as f32 / 64.0 - 2.0
            })
            .collect()
    };
    let q = data(batch * WIDTH * H * D);
    let k = data(8 * KV * CAP * D);
    let v = data(k.len());
    let gate = data(batch * WIDTH * STRIDE);
    let (dq, dk, dv, dg) = (upload(&q)?, upload(&k)?, upload(&v)?, upload(&gate)?);
    let mut out = GpuBuffer::alloc(q.len() * 2)?;
    extern "C" {
        fn cudaDeviceSynchronize() -> i32;
    }
    // The host uploads use the default stream, while the session stream is nonblocking.
    assert_eq!(unsafe { cudaDeviceSynchronize() }, 0);
    ctx.stage_step(
        batch,
        WIDTH,
        &vec![0; batch * WIDTH],
        &vec![0; batch * WIDTH],
        &ends,
        &lengths,
        &[0, 97, 97, 98, 131, 195],
        &slots,
    )?;
    ops::attention_prefill_bf16(
        &ctx,
        &dq,
        &dk,
        &dv,
        Some(&dg),
        &out,
        batch,
        WIDTH,
        H,
        KV,
        D,
        STRIDE,
        CAP,
        0.0625,
    )?;
    let got = LogitsView::from_bf16(&ctx, &mut out, batch, WIDTH * H * D)?.read_f32()?;

    for b in 0..batch {
        for t in 0..WIDTH {
            let tok = b * WIDTH + t;
            for h in 0..H {
                let off = (tok * H + h) * D;
                if t >= lengths[b] as usize {
                    assert!(got[off..off + D].iter().all(|&x| x == 0.0));
                    continue;
                }
                let cache = (slots[b] as usize * KV + h / (H / KV)) * CAP * D;
                let visible = (ends[b] - lengths[b]) as usize + t + 1;
                let scores: Vec<_> = (0..visible)
                    .map(|pos| {
                        let key = cache + pos * D;
                        let dot: f32 = (0..D).map(|i| q[off + i] * k[key + i]).sum();
                        (dot * 0.0625).exp()
                    })
                    .collect();
                let sum: f32 = scores.iter().sum();
                let mut error = 0.0;
                let mut norm = 0.0;
                for d in 0..D {
                    let weighted: f32 = scores
                        .iter()
                        .enumerate()
                        .map(|(pos, p)| p * v[cache + pos * D + d])
                        .sum();
                    let g = gate[tok * STRIDE + (2 * h + 1) * D + d];
                    let expected = weighted / sum / (1.0 + (-g).exp());
                    error += (expected - got[off + d]).powi(2);
                    norm += expected.powi(2);
                }
                // Allow for the three BF16 roundings of attention, gate and product.
                assert!(
                    (error / norm).sqrt() < 0.01,
                    "batch {b}, token {t}, head {h}"
                );
            }
        }
    }
    Ok(())
}
