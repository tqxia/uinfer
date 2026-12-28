//! Check W8A16 dequantization independently of the model and Python oracle.
use uinfer_core::cuda::{CudaCtx, GpuBuffer, LinearWeight};
use uinfer_core::{LogitsView, Result, WeightFormat};

fn upload(data: impl Iterator<Item = f32>) -> Result<GpuBuffer> {
    let bytes: Vec<_> = data
        .flat_map(|x| {
            assert_eq!(x.to_bits() & 0xffff, 0, "test data must be exactly BF16");
            ((x.to_bits() >> 16) as u16).to_ne_bytes()
        })
        .collect();
    GpuBuffer::from_host_bytes(&bytes)
}

#[test]
fn weight_format_is_explicit() {
    assert_eq!(WeightFormat::default(), WeightFormat::Bf16);
    for fmt in [WeightFormat::Bf16, WeightFormat::Fp8, WeightFormat::Int8] {
        let name = serde_json::to_string(&fmt).unwrap();
        assert_eq!(name.trim_matches('"').parse::<WeightFormat>().unwrap(), fmt);
    }
    assert!("fp4".parse::<WeightFormat>().is_err());
}

#[test]
#[ignore = "requires CUDA"]
fn weight_only_gemv_and_gemm_match_known_codes() -> Result<()> {
    // These are unscaled input -> rounded code pairs. They include E4M3
    // subnormals, ties at both ends of the range and signed INT8 ties.
    let fp8 = [
        (448., 448.),
        (-448., -448.),
        (432., 448.),
        (400., 384.),
        (1.0625, 1.),
        (-1.1875, -1.25),
        (1. / 1024., 0.),
        (3. / 1024., 2. / 512.),
    ];
    let int8 = [
        (127., 127.),
        (-127., -127.),
        (126.5, 126.),
        (125.5, 126.),
        (0.5, 0.),
        (-1.5, -2.),
        (2.5, 2.),
        (-3.5, -4.),
    ];
    let ctx = CudaCtx::new(0, 16, 16)?;
    for (format, codes) in [(WeightFormat::Fp8, fp8), (WeightFormat::Int8, int8)] {
        // The second projection crosses the 8 MiB GEMM tile boundary.
        for (n, k) in [(19, 24), (2064, 2048)] {
            let scale = |r: usize| [0., 0.25, 1., 2., 0.5][r % 5];
            let src = upload((0..n * k).map(|i| {
                let r = i / k;
                codes[(r + i % k) % 8].0 * scale(r)
            }))?;
            let w = LinearWeight::from_bf16(src, n, k, format)?;
            assert_eq!(w.bytes(), n * (k + 4));
            // One-hot activations expose the reconstructed weights directly.
            let x = upload((0..16 * k).map(|i| if i % k == i / k { 1. } else { 0. }))?;
            let mut out = GpuBuffer::alloc(16 * n * 2)?;
            for m in (1..=9).chain([16]) {
                w.forward(&ctx, &x, &out, m)?;
                let got = LogitsView::from_bf16(&ctx, &mut out, m, n)?.read_f32()?;
                for (i, value) in got.iter().enumerate() {
                    let r = i % n;
                    let expected = codes[(r + i / n) % 8].1 * scale(r);
                    assert_eq!(*value, expected, "{format:?} M={m} N={n} element={i}");
                }
            }
            assert!(w.forward(&ctx, &x, &out, 17).is_err());
        }
        assert!(LinearWeight::from_bf16(GpuBuffer::alloc(14)?, 1, 7, format).is_err());
    }
    Ok(())
}
