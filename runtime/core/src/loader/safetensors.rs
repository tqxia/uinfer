use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::cuda::GpuBuffer;
use crate::error::{require, Error, ErrorKind, Result};

struct MmapFile {
    ptr: *mut libc::c_void,
    len: usize,
}

impl MmapFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| {
            Error::with_kind(ErrorKind::Io, format!("Failed to open {}: {e}", path.display()))
        })?;
        let len = file.metadata()?.len() as usize;
        require(len > 0, format!("Empty safetensors file: {}", path.display()))?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::with_kind(
                ErrorKind::Io,
                format!("mmap failed on {}", path.display()),
            ));
        }
        Ok(Self { ptr, len })
    }

    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != libc::MAP_FAILED {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

/// Model-independent mmap Hugging Face safetensors loader with packed GPU uploads.
pub struct ShardSet {
    mmaps: Vec<MmapFile>,
    prefix: String,
    tensor_to_shard: HashMap<String, usize>,
}

impl ShardSet {
    pub fn open(dir: &Path, candidate_prefixes: &[&str]) -> Result<Self> {
        let paths = discover_safetensors(dir)?;
        let mut mmaps = Vec::with_capacity(paths.len());
        for p in &paths {
            mmaps.push(MmapFile::open(p)?);
        }

        let mut tensor_to_shard = HashMap::new();
        for (idx, mm) in mmaps.iter().enumerate() {
            let st = SafeTensors::deserialize(mm.as_bytes()).map_err(|e| {
                Error::new(format!(
                    "Failed to parse safetensors {}: {e}",
                    paths[idx].display()
                ))
            })?;
            for name in st.names() {
                tensor_to_shard.insert((*name).to_string(), idx);
            }
        }

        let prefix = candidate_prefixes
            .iter()
            .find(|p| tensor_to_shard.contains_key(&format!("{p}embed_tokens.weight")))
            .copied()
            .ok_or_else(|| {
                Error::new(format!(
                    "Could not find embed_tokens.weight under prefixes {candidate_prefixes:?} in {}",
                    dir.display()
                ))
            })?
            .to_string();

        Ok(Self {
            mmaps,
            prefix,
            tensor_to_shard,
        })
    }

    pub fn has_tensor(&self, suffix: &str) -> bool {
        let full = format!("{}{suffix}", self.prefix);
        self.tensor_to_shard.contains_key(&full) || self.tensor_to_shard.contains_key(suffix)
    }

    pub fn get_tensor<'a>(&'a self, suffix: &str) -> Result<(Dtype, Vec<usize>, &'a [u8])> {
        let full = format!("{}{suffix}", self.prefix);
        let (key, shard_idx) = if let Some(&idx) = self.tensor_to_shard.get(&full) {
            (full.as_str(), idx)
        } else if let Some(&idx) = self.tensor_to_shard.get(suffix) {
            (suffix, idx)
        } else {
            return Err(Error::new(format!("Missing tensor {full}")));
        };
        let st = SafeTensors::deserialize(self.mmaps[shard_idx].as_bytes())
            .map_err(|e| Error::new(format!("SafeTensors deserialize error: {e}")))?;
        let view = st
            .tensor(key)
            .map_err(|e| Error::new(format!("Missing tensor {key}: {e}")))?;
        Ok((view.dtype(), view.shape().to_vec(), view.data()))
    }

    pub fn upload_exact(
        &self,
        suffix: &str,
        expected_dtype: Dtype,
        expected_shape: &[usize],
    ) -> Result<GpuBuffer> {
        let (dtype, shape, data) = self.get_tensor(suffix)?;
        require(
            dtype == expected_dtype,
            format!("Tensor {suffix}: expected dtype {expected_dtype:?}, got {dtype:?}"),
        )?;
        require(
            shape == expected_shape,
            format!("Tensor {suffix}: expected shape {expected_shape:?}, got {shape:?}"),
        )?;
        GpuBuffer::from_host_bytes(data)
    }

    pub fn upload_packed_bf16(&self, parts: &[(&str, &[usize])]) -> Result<GpuBuffer> {
        let mut total_bytes = 0usize;
        let mut slices = Vec::with_capacity(parts.len());
        for &(suffix, expected_shape) in parts {
            let (dtype, shape, data) = self.get_tensor(suffix)?;
            require(
                dtype == Dtype::BF16,
                format!("Tensor {suffix}: expected BF16, got {dtype:?}"),
            )?;
            require(
                shape == expected_shape,
                format!("Tensor {suffix}: expected shape {expected_shape:?}, got {shape:?}"),
            )?;
            total_bytes += data.len();
            slices.push(data);
        }
        let buf = GpuBuffer::alloc(total_bytes)?;
        let mut offset = 0usize;
        for data in slices {
            buf.copy_from_host(offset, data)?;
            offset += data.len();
        }
        Ok(buf)
    }
}

fn discover_safetensors(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let txt = fs::read_to_string(&index)?;
        let val: serde_json::Value = serde_json::from_str(&txt)?;
        if let Some(map) = val.get("weight_map").and_then(|v| v.as_object()) {
            let mut files = BTreeSet::new();
            for v in map.values() {
                if let Some(f) = v.as_str() {
                    files.insert(dir.join(f));
                }
            }
            if !files.is_empty() {
                return Ok(files.into_iter().collect());
            }
        }
    }

    for candidate in ["text.safetensors", "model.safetensors"] {
        let p = dir.join(candidate);
        if p.is_file() {
            return Ok(vec![p]);
        }
    }

    let mut found = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            found.push(path);
        }
    }
    found.sort();
    require(
        !found.is_empty(),
        format!("No .safetensors files found in {}", dir.display()),
    )?;
    Ok(found)
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EosField {
    Single(i64),
    Multiple(Vec<i64>),
}

impl EosField {
    pub fn push_into(&self, dst: &mut Vec<i64>) {
        match self {
            Self::Single(id) => {
                if !dst.contains(id) {
                    dst.push(*id);
                }
            }
            Self::Multiple(ids) => {
                for id in ids {
                    if !dst.contains(id) {
                        dst.push(*id);
                    }
                }
            }
        }
    }
}

/// Collect EOS token IDs from `config.json` and optional `generation_config.json`.
pub fn collect_eos_ids(dir: &Path, config_eos: Option<&EosField>) -> Vec<i64> {
    let mut ids = Vec::new();
    if let Some(e) = config_eos {
        e.push_into(&mut ids);
    }
    let gen_cfg = dir.join("generation_config.json");
    if gen_cfg.is_file() {
        if let Ok(txt) = fs::read_to_string(&gen_cfg) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(ev) = val.get("eos_token_id") {
                    if let Ok(eos) = serde_json::from_value::<EosField>(ev.clone()) {
                        eos.push_into(&mut ids);
                    }
                }
            }
        }
    }
    ids
}
