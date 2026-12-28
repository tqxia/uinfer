pub mod safetensors;

pub use safetensors::{collect_eos_ids, EosField, ShardSet};

use crate::cuda::{GpuBuffer, LinearWeight, WeightFormat};
use crate::error::{require, Result};
use ::safetensors::Dtype;

/// Count only resident storage, including row scales and excluding upload staging.
pub(crate) struct WeightLoader {
    shards: ShardSet,
    format: WeightFormat,
    pub bytes: usize,
}

impl WeightLoader {
    pub fn new(shards: ShardSet, format: WeightFormat) -> Self {
        Self {
            shards,
            format,
            bytes: 0,
        }
    }

    pub fn exact(&mut self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<GpuBuffer> {
        let buf = self.shards.upload_exact(name, dtype, shape)?;
        self.bytes += buf.bytes();
        Ok(buf)
    }

    pub fn linear(&mut self, parts: &[(&str, &[usize])]) -> Result<LinearWeight> {
        let k = parts
            .first()
            .and_then(|(_, dims)| dims.get(1))
            .copied()
            .unwrap_or(0);
        require(
            k > 0
                && parts
                    .iter()
                    .all(|(_, dims)| dims.len() == 2 && dims[1] == k),
            "Packed projections must have the same input width",
        )?;
        let src = self.shards.upload_packed_bf16(parts)?;
        let n = parts.iter().map(|(_, dims)| dims[0]).sum();
        let weight = LinearWeight::from_bf16(src, n, k, self.format)?;
        self.bytes += weight.bytes();
        Ok(weight)
    }
}
