//! Weight-only linear projections. The activation and result types stay BF16.

use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::ffi::{self, check_cudart};
use super::{ops, CudaCtx, GpuBuffer};
use crate::error::{require, Error, ErrorKind, Result};

/// Storage for transformer block projections, selected when loading a BF16 checkpoint.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightFormat {
    #[default]
    Bf16,
    /// E4M3 with one FP32 scale per output channel.
    Fp8,
    /// Symmetric INT8 with one FP32 scale per output channel.
    Int8,
}

impl FromStr for WeightFormat {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "int8" => Ok(Self::Int8),
            _ => Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!("Unknown weight format {value:?}, expected bf16, fp8 or int8"),
            )),
        }
    }
}

/// A packed projection owns its shape, storage and optional row scales together.
pub struct LinearWeight {
    values: GpuBuffer,
    scales: Option<GpuBuffer>,
    format: WeightFormat,
    n: usize,
    k: usize,
}

impl LinearWeight {
    pub fn from_bf16(src: GpuBuffer, n: usize, k: usize, format: WeightFormat) -> Result<Self> {
        require(
            (1..=i32::MAX as usize).contains(&n)
                && (1..=i32::MAX as usize).contains(&k)
                && n.checked_mul(k).and_then(|v| v.checked_mul(2)) == Some(src.bytes()),
            "Invalid BF16 projection dimensions",
        )?;
        let (values, scales) = if format == WeightFormat::Bf16 {
            (src, None)
        } else {
            require(
                k % 8 == 0,
                "W8A16 requires a multiple of eight input channels",
            )?;
            let values = GpuBuffer::alloc(n * k)?;
            let scales = GpuBuffer::alloc(n * size_of::<f32>())?;
            // Upload and quantize on the default stream. Finish before dropping
            // the source and publishing weights to nonblocking session streams.
            let stream = std::ptr::null_mut();
            check_cudart(
                unsafe {
                    ffi::uinfer_op_quantize_w8(
                        src.ptr(),
                        values.mut_ptr(),
                        scales.mut_ptr().cast(),
                        n as i32,
                        k as i32,
                        format == WeightFormat::Fp8,
                        stream,
                    )
                },
                "quantize_w8",
            )?;
            check_cudart(
                unsafe { ffi::cudaStreamSynchronize(stream) },
                "quantize_w8 sync",
            )?;
            (values, Some(scales))
        };
        Ok(Self {
            values,
            scales,
            format,
            n,
            k,
        })
    }

    pub fn bytes(&self) -> usize {
        self.values.bytes() + self.scales.as_ref().map_or(0, GpuBuffer::bytes)
    }

    pub fn forward(&self, ctx: &CudaCtx, x: &GpuBuffer, out: &GpuBuffer, m: usize) -> Result<()> {
        require(
            (1..=i32::MAX as usize).contains(&m)
                && m <= x.bytes() / 2 / self.k
                && m <= out.bytes() / 2 / self.n,
            "Invalid activation shape for linear projection",
        )?;
        let Some(scales) = &self.scales else {
            return ops::linear_bf16(ctx, x, &self.values, out, m, self.n, self.k);
        };
        let ws = ctx.cublas_workspace();
        check_cudart(
            unsafe {
                ffi::uinfer_op_linear_w8a16(
                    x.ptr(),
                    self.values.ptr(),
                    scales.ptr().cast(),
                    out.mut_ptr(),
                    m as i32,
                    self.n as i32,
                    self.k as i32,
                    self.format == WeightFormat::Fp8,
                    ctx.cublaslt(),
                    ws.mut_ptr(),
                    ws.bytes(),
                    ctx.stream(),
                )
            },
            "linear_w8a16",
        )
    }
}
