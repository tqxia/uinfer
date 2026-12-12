use std::ffi::c_void;

use crate::cuda::ctx::CudaCtx;
use crate::cuda::ffi::{self, check_cudart, CudaMemcpyKind, CUDA_HOST_ALLOC_DEFAULT};
use crate::error::{Error, ErrorKind, Result};

/// Owning RAII wrapper for a raw CUDA device allocation.
pub struct GpuBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check_cudart(unsafe { ffi::cudaMalloc(&mut ptr, bytes) }, "cudaMalloc")?;
        Ok(Self { ptr, bytes })
    }

    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        buf.zero_all()?;
        Ok(buf)
    }

    pub(crate) fn alloc_zeroed_on(ctx: &CudaCtx, bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        buf.zero_all_on(ctx)?;
        Ok(buf)
    }

    pub fn from_host_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(0, data)?;
        Ok(buf)
    }

    pub fn from_f32_slice(data: &[f32]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        Self::from_host_bytes(bytes)
    }

    pub fn zero_all(&self) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        check_cudart(
            unsafe { ffi::cudaMemset(self.ptr, 0, self.bytes) },
            "cudaMemset",
        )
    }

    pub fn zero_range(&self, byte_offset: usize, bytes: usize) -> Result<()> {
        self.zero_range_impl(byte_offset, bytes, None)
    }

    pub(crate) fn zero_all_on(&self, ctx: &CudaCtx) -> Result<()> {
        self.zero_range_on(ctx, 0, self.bytes)
    }

    pub(crate) fn zero_range_on(&self, ctx: &CudaCtx, offset: usize, bytes: usize) -> Result<()> {
        self.zero_range_impl(offset, bytes, Some(ctx))
    }

    fn zero_range_impl(&self, byte_offset: usize, bytes: usize, ctx: Option<&CudaCtx>) -> Result<()> {
        if byte_offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!(
                    "zero_range [{byte_offset}..+{bytes}] out of bounds ({})",
                    self.bytes
                ),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst = unsafe { self.ptr.cast::<u8>().add(byte_offset).cast::<c_void>() };
        match ctx {
            // The session stream is nonblocking. Queue clears on that same stream
            // so the next forward pass observes a fully reset slot.
            Some(ctx) => check_cudart(
                unsafe { ffi::cudaMemsetAsync(dst, 0, bytes, ctx.stream()) },
                "cudaMemsetAsync",
            ),
            None => check_cudart(unsafe { ffi::cudaMemset(dst, 0, bytes) }, "cudaMemset"),
        }
    }

    pub fn copy_from_host(&self, byte_offset: usize, src: &[u8]) -> Result<()> {
        if byte_offset
            .checked_add(src.len())
            .is_none_or(|end| end > self.bytes)
        {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!(
                    "copy_from_host out of bounds ({} > {})",
                    byte_offset + src.len(),
                    self.bytes
                ),
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        let dst = unsafe { self.ptr.cast::<u8>().add(byte_offset).cast::<c_void>() };
        check_cudart(
            unsafe {
                ffi::cudaMemcpy(
                    dst,
                    src.as_ptr().cast(),
                    src.len(),
                    CudaMemcpyKind::HostToDevice,
                )
            },
            "cudaMemcpy(H2D)",
        )
    }

    pub fn copy_from_host_async(
        &self,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!("copy_from_host_async out of bounds ({bytes} > {})", self.bytes),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        check_cudart(
            unsafe {
                ffi::cudaMemcpyAsync(self.ptr, src, bytes, CudaMemcpyKind::HostToDevice, stream)
            },
            "cudaMemcpyAsync(H2D)",
        )
    }

    pub fn ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn offset_ptr(&self, byte_offset: usize) -> *const c_void {
        debug_assert!(byte_offset <= self.bytes);
        unsafe { self.ptr.cast::<u8>().add(byte_offset).cast::<c_void>() }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::cudaFree(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Owning RAII wrapper for page-locked host memory (`cudaHostAlloc` / `cudaFreeHost`).
pub struct PinnedBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> PinnedBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Error::with_kind(ErrorKind::InvalidInput, "PinnedBuffer size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cudart(
            unsafe { ffi::cudaHostAlloc(&mut raw, bytes, CUDA_HOST_ALLOC_DEFAULT) },
            "cudaHostAlloc",
        )?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    pub fn copy_from_slice(&self, src: &[T]) -> Result<()> {
        if src.len() > self.len {
            return Err(Error::with_kind(
                ErrorKind::InvalidInput,
                format!("PinnedBuffer copy out of bounds ({} > {})", src.len(), self.len),
            ));
        }
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len());
            }
        }
        Ok(())
    }

    pub fn ptr(&self) -> *const c_void {
        self.ptr.cast()
    }
}

impl<T: Copy> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::cudaFreeHost(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
