//! Standalone GPU sampler tests. No weights or tokenizer required.
//! cargo test --release -p uinfer-core --test sampling -- --ignored --test-threads=1

use uinfer_core::cuda::{CudaCtx, GpuBuffer};
use uinfer_core::{ErrorKind, LogitsView, Result, SampleRow};

fn draw(temperature: f32, top_k: i32, top_p: f32, uniform: f32) -> SampleRow {
    SampleRow {
        temperature,
        top_p,
        top_k,
        uniform,
    }
}

// Direct sorted reference, independent of the GPU histogram and prefix scans.
fn reference(row: &[f32], p: SampleRow) -> i64 {
    let mut ids: Vec<_> = (0..row.len())
        .filter(|&i| row[i] > f32::NEG_INFINITY)
        .collect();
    ids.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let Some(&best) = ids.first() else { return 0 };
    if p.temperature == 0.0 {
        return best as i64;
    }
    if p.top_k > 0 {
        ids.truncate(p.top_k as usize);
    }
    let mut cdf = Vec::new();
    let mut total = 0.0;
    for &i in &ids {
        let weight = if row[i] == row[best] {
            1.0
        } else {
            ((row[i] as f64 - row[best] as f64) / p.temperature as f64).exp()
        };
        total += weight;
        cdf.push(total);
    }
    let last = cdf.partition_point(|&m| m < total * p.top_p as f64);
    let chosen = cdf.partition_point(|&m| m < cdf[last] * p.uniform as f64);
    ids[chosen] as i64
}

fn upload(values: &mut [f32]) -> Result<GpuBuffer> {
    let mut bytes = Vec::with_capacity(2 * values.len());
    for v in values {
        let bits = (v.to_bits() >> 16) as u16;
        *v = f32::from_bits((bits as u32) << 16);
        bytes.extend_from_slice(&bits.to_ne_bytes());
    }
    let buf = GpuBuffer::from_host_bytes(&bytes)?;
    // This upload uses the default stream. The sampling stream is nonblocking.
    extern "C" {
        fn cudaDeviceSynchronize() -> i32;
    }
    assert_eq!(unsafe { cudaDeviceSynchronize() }, 0);
    Ok(buf)
}

#[test]
#[ignore = "requires CUDA"]
fn mixed_rows_match_sorted_reference() -> Result<()> {
    let batch = 16;
    let ctx = CudaCtx::new(0, batch, batch)?;
    let mut state = 7123u32;
    for (vocab, passes) in [(1, 8), (7, 8), (33, 8), (257, 8), (4099, 8), (248_320, 1)] {
        let mut data: Vec<_> = (0..batch * vocab)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 16) as f32 / 4096.0 - 9.0
            })
            .collect();
        let mut buf = upload(&mut data)?;
        let logits = LogitsView::from_bf16(&ctx, &mut buf, batch, vocab)?;
        for pass in 0..passes {
            let params: Vec<_> = (0..batch)
                .map(|i| {
                    let u = ((i * 23 + pass * 47) % 127) as f32 / 127.0;
                    match (i + pass) % 8 {
                        0 => draw(0., 0, 1., u),
                        1 => draw(1., 0, 1., u),
                        2 => draw(0.7, 40, 0.9, u),
                        3 => draw(1.5, 0, 0.97, u),
                        4 => draw(0.01, 3, 1., u),
                        5 => draw(0.8, 1, 0.75, u),
                        6 => draw(0.6, i32::MAX, 0.1, u),
                        _ => draw(0.9, 0, 0.9999, 0.99999994),
                    }
                })
                .collect();
            let active: Vec<_> = (0..batch).map(|i| i != (pass + 3) % batch).collect();
            let expected: Vec<_> = data
                .chunks(vocab)
                .enumerate()
                .map(|(i, row)| {
                    if active[i] {
                        reference(row, params[i])
                    } else {
                        0
                    }
                })
                .collect();
            let actual = logits.sample_batch(&params, &active)?;
            assert_eq!(actual, expected, "vocab={vocab}, pass={pass}");
            assert_eq!(logits.sample_batch(&params, &active)?, actual);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn equal_scores_cutoffs_masks_and_extremes() -> Result<()> {
    let ctx = CudaCtx::new(0, 2, 2)?;
    let mut v = vec![0.0; 2 * 4096];
    v[0] = -0.0;
    v[4096..].fill(f32::NEG_INFINITY);
    v[4096 + 11] = f32::INFINITY;
    v[4096 + 23] = f32::INFINITY;
    let mut buf = upload(&mut v)?;
    let logits = LogitsView::from_bf16(&ctx, &mut buf, 2, 4096)?;
    for (k, p, u, expected) in [
        (0, 1.0, 0.0, 0),
        (0, 1.0, 0.99999994, 4095),
        (0, 0.5, 0.5, 1023),
        (5, 0.5, 0.9, 2),
        (1026, 0.5, 0.9999, 512),
    ] {
        let rows = [draw(1., k, p, u), draw(0.7, 0, 1., 0.67)];
        assert_eq!(logits.sample_batch(&rows, &[true, true])?, [expected, 23]);
        assert_eq!(logits.sample_batch(&rows, &[true, false])?, [expected, 0]);
        assert_eq!(logits.sample_batch(&rows, &[false, false])?, [0, 0]);
    }
    for bad in [
        draw(f32::NAN, 0, 1., 0.),
        draw(1., -1, 1., 0.),
        draw(1., 0, 0., 0.),
        draw(1., 0, 1., 1.),
    ] {
        assert_eq!(
            logits
                .sample_batch(&[bad; 2], &[true; 2])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            logits.sample_batch(&[bad, draw(0., 0, 1., 0.)], &[false, true])?,
            [0, 11]
        );
    }
    Ok(())
}
