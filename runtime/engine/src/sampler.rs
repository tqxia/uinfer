use std::sync::atomic::{AtomicU64, Ordering};

use uinfer_core::SampleRow;

use crate::types::SamplingParams;

static GLOBAL_SEED: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

pub struct RequestRng {
    state: u64,
}

impl RequestRng {
    pub fn from_seed(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            GLOBAL_SEED.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
        });
        Self { state: s }
    }

    pub fn next_uniform(&mut self) -> f32 {
        // SplitMix64 -> uniform f32 in [0, 1)
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    pub fn make_row(&mut self, params: SamplingParams) -> SampleRow {
        let uniform = if params.temperature <= 0.0 {
            0.0
        } else {
            self.next_uniform()
        };
        SampleRow {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            uniform,
        }
    }
}
