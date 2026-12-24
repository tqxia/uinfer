use std::ffi::{c_char, c_int, c_void, CStr};

use crate::cuda::buffer::{GpuBuffer, PinnedBuffer};
use crate::cuda::ffi::{
    self, check_cublas, check_cudart, CudaDeviceAttr, CUDA_STREAM_NON_BLOCKING,
};
use crate::error::{Error, ErrorKind, Result};

const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

pub fn set_device(device_id: i32) -> Result<()> {
    check_cudart(unsafe { ffi::cudaSetDevice(device_id) }, "cudaSetDevice")
}

fn device_attr(device_id: i32, attr: CudaDeviceAttr) -> Result<i32> {
    let mut val = 0i32;
    check_cudart(
        unsafe { ffi::cudaDeviceGetAttribute(&mut val, attr, device_id) },
        "cudaDeviceGetAttribute",
    )?;
    Ok(val)
}

/// Query the GPU device name via `libcuda.so.1` (`cuDeviceGetName`, ABI-stable since CUDA 1.0)
/// so we never need a C wrapper around version-dependent `cudaDeviceProp`.
fn query_device_name(device_id: i32) -> String {
    type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
    type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

    unsafe {
        let handle = libc::dlopen(
            b"libcuda.so.1\0".as_ptr().cast(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        if handle.is_null() {
            return format!("CUDA Device {device_id}");
        }
        let init_sym = libc::dlsym(handle, b"cuInit\0".as_ptr().cast());
        let name_sym = libc::dlsym(handle, b"cuDeviceGetName\0".as_ptr().cast());
        let mut result = None;
        if !init_sym.is_null() && !name_sym.is_null() {
            let cu_init: CuInitFn = std::mem::transmute(init_sym);
            let cu_get_name: CuDeviceGetNameFn = std::mem::transmute(name_sym);
            let mut buf = [0 as c_char; 256];
            if cu_init(0) == 0 && cu_get_name(buf.as_mut_ptr(), buf.len() as c_int, device_id) == 0
            {
                let name = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
                if !name.is_empty() {
                    result = Some(name);
                }
            }
        }
        libc::dlclose(handle);
        result.unwrap_or_else(|| format!("CUDA Device {device_id}"))
    }
}

pub fn device_info(device_id: i32) -> Result<(String, i32, i32)> {
    let major = device_attr(device_id, CudaDeviceAttr::ComputeCapabilityMajor)?;
    let minor = device_attr(device_id, CudaDeviceAttr::ComputeCapabilityMinor)?;
    let name = query_device_name(device_id);
    Ok((name, major, minor))
}

struct CudaStream(*mut c_void);

impl CudaStream {
    fn new_non_blocking() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cudart(
            unsafe { ffi::cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) },
            "cudaStreamCreateWithFlags",
        )?;
        Ok(Self(raw))
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { ffi::cudaStreamDestroy(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

struct CublasLtHandle(*mut c_void);

impl CublasLtHandle {
    fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cublas(unsafe { ffi::cublasLtCreate(&mut raw) }, "cublasLtCreate")?;
        Ok(Self(raw))
    }
}

impl Drop for CublasLtHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { ffi::cublasLtDestroy(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// 100% Rust-owned CUDA execution context: stream, cuBLASLt handle + workspace,
/// and fixed-address device/pinned-host step staging buffers for CUDA Graph replay.
pub struct CudaCtx {
    // Drop order matters: Drop::drop syncs `stream` first, then Rust drops fields
    // top-to-bottom: cublaslt -> GPU/pinned buffers -> stream last.
    cublaslt: CublasLtHandle,
    cublas_workspace: GpuBuffer,

    d_input_ids: GpuBuffer,
    d_positions: GpuBuffer,
    d_kv_lens: GpuBuffer,
    d_q_lens: GpuBuffer,
    d_cu_q: GpuBuffer,
    d_slot_ids: GpuBuffer,
    d_sample_out: GpuBuffer,

    h_input_ids: PinnedBuffer<i64>,
    h_positions: PinnedBuffer<i32>,
    h_kv_lens: PinnedBuffer<i32>,
    h_q_lens: PinnedBuffer<i32>,
    h_cu_q: PinnedBuffer<i32>,
    h_slot_ids: PinnedBuffer<i32>,

    stream: CudaStream,
    sm_major: i32,
    max_batch: usize,
    max_tokens: usize,
}

impl CudaCtx {
    pub fn new(device_id: i32, max_batch: usize, max_tokens_per_step: usize) -> Result<Self> {
        if max_batch < 1 || max_tokens_per_step < 1 {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                "Invalid CudaCtx dimensions",
            ));
        }
        set_device(device_id)?;
        let sm_major = device_attr(device_id, CudaDeviceAttr::ComputeCapabilityMajor)?;
        let stream = CudaStream::new_non_blocking()?;
        let cublaslt = CublasLtHandle::new()?;
        let cublas_workspace = GpuBuffer::alloc(CUBLAS_WORKSPACE_BYTES)?;

        let d_input_ids = GpuBuffer::alloc(max_tokens_per_step * std::mem::size_of::<i64>())?;
        let d_positions = GpuBuffer::alloc(max_tokens_per_step * std::mem::size_of::<i32>())?;
        let d_kv_lens = GpuBuffer::alloc(max_batch * std::mem::size_of::<i32>())?;
        let d_q_lens = GpuBuffer::alloc(max_batch * std::mem::size_of::<i32>())?;
        let d_cu_q = GpuBuffer::alloc((max_batch + 1) * std::mem::size_of::<i32>())?;
        let d_slot_ids = GpuBuffer::alloc(max_batch * std::mem::size_of::<i32>())?;
        let d_sample_out = GpuBuffer::alloc(max_batch * std::mem::size_of::<i64>())?;

        let h_input_ids = PinnedBuffer::alloc(max_tokens_per_step)?;
        let h_positions = PinnedBuffer::alloc(max_tokens_per_step)?;
        let h_kv_lens = PinnedBuffer::alloc(max_batch)?;
        let h_q_lens = PinnedBuffer::alloc(max_batch)?;
        let h_cu_q = PinnedBuffer::alloc(max_batch + 1)?;
        let h_slot_ids = PinnedBuffer::alloc(max_batch)?;

        Ok(Self {
            cublaslt,
            cublas_workspace,
            d_input_ids,
            d_positions,
            d_kv_lens,
            d_q_lens,
            d_cu_q,
            d_slot_ids,
            d_sample_out,
            h_input_ids,
            h_positions,
            h_kv_lens,
            h_q_lens,
            h_cu_q,
            h_slot_ids,
            stream,
            sm_major,
            max_batch,
            max_tokens: max_tokens_per_step,
        })
    }

    pub fn stream(&self) -> *mut c_void {
        self.stream.0
    }

    pub fn cublaslt(&self) -> *mut c_void {
        self.cublaslt.0
    }

    pub fn cublas_workspace(&self) -> &GpuBuffer {
        &self.cublas_workspace
    }

    pub fn sm_major(&self) -> i32 {
        self.sm_major
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn d_input_ids(&self) -> *const i64 {
        self.d_input_ids.ptr().cast()
    }

    pub fn d_positions(&self) -> *const i32 {
        self.d_positions.ptr().cast()
    }

    pub fn d_kv_lens(&self) -> *const i32 {
        self.d_kv_lens.ptr().cast()
    }

    pub fn d_q_lens(&self) -> *const i32 {
        self.d_q_lens.ptr().cast()
    }

    pub fn d_cu_q(&self) -> *const i32 {
        self.d_cu_q.ptr().cast()
    }

    pub fn d_slot_ids(&self) -> *const i32 {
        self.d_slot_ids.ptr().cast()
    }

    pub(crate) fn d_sample_out(&self) -> *mut i64 {
        self.d_sample_out.mut_ptr().cast()
    }

    pub fn sync(&self) -> Result<()> {
        check_cudart(
            unsafe { ffi::cudaStreamSynchronize(self.stream.0) },
            "cudaStreamSynchronize",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_step(
        &self,
        batch: usize,
        tokens: usize,
        input_ids: &[i64],
        positions: &[i32],
        kv_lens: &[i32],
        q_lens: &[i32],
        cu_q: &[i32],
        slot_ids: &[i32],
    ) -> Result<()> {
        let total = batch * tokens;
        if batch < 1 || batch > self.max_batch || total > self.max_tokens {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!("Step dimensions ({batch} x {tokens}) exceed context staging capacity"),
            ));
        }

        // A previous step may still be copying from these pinned buffers.
        // Stream order covers device work, but the CPU writes below can run ahead.
        self.sync()?;
        self.h_input_ids.copy_from_slice(&input_ids[..total])?;
        self.h_positions.copy_from_slice(&positions[..total])?;
        self.h_kv_lens.copy_from_slice(&kv_lens[..batch])?;
        self.h_q_lens.copy_from_slice(&q_lens[..batch])?;
        self.h_cu_q.copy_from_slice(&cu_q[..=batch])?;
        self.h_slot_ids.copy_from_slice(&slot_ids[..batch])?;

        let s = self.stream.0;
        self.d_input_ids
            .copy_from_host_async(self.h_input_ids.ptr(), total * std::mem::size_of::<i64>(), s)?;
        self.d_positions
            .copy_from_host_async(self.h_positions.ptr(), total * std::mem::size_of::<i32>(), s)?;
        self.d_kv_lens
            .copy_from_host_async(self.h_kv_lens.ptr(), batch * std::mem::size_of::<i32>(), s)?;
        self.d_q_lens
            .copy_from_host_async(self.h_q_lens.ptr(), batch * std::mem::size_of::<i32>(), s)?;
        self.d_cu_q
            .copy_from_host_async(self.h_cu_q.ptr(), (batch + 1) * std::mem::size_of::<i32>(), s)?;
        self.d_slot_ids
            .copy_from_host_async(self.h_slot_ids.ptr(), batch * std::mem::size_of::<i32>(), s)?;
        Ok(())
    }
}

impl Drop for CudaCtx {
    fn drop(&mut self) {
        if !self.stream.0.is_null() {
            let _ = unsafe { ffi::cudaStreamSynchronize(self.stream.0) };
        }
    }
}
