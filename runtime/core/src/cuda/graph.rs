use std::ffi::c_void;
use std::ptr::NonNull;

use crate::cuda::ctx::CudaCtx;
use crate::cuda::ffi::{self, check_cudart, CudaStreamCaptureMode};
use crate::error::{Error, Result};

/// Owning RAII wrapper around an instantiated `cudaGraphExec_t`.
pub struct CudaGraph {
    exec: NonNull<c_void>,
}

impl CudaGraph {
    pub fn capture<F>(ctx: &CudaCtx, record: F) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        let stream = ctx.stream();
        check_cudart(
            unsafe { ffi::cudaStreamBeginCapture(stream, CudaStreamCaptureMode::Relaxed) },
            "cudaStreamBeginCapture",
        )?;

        if let Err(e) = record() {
            // Abort capture cleanly before propagating the recording error.
            let mut graph: *mut c_void = std::ptr::null_mut();
            unsafe {
                let _ = ffi::cudaStreamEndCapture(stream, &mut graph);
                if !graph.is_null() {
                    let _ = ffi::cudaGraphDestroy(graph);
                }
            }
            return Err(e);
        }

        let mut graph: *mut c_void = std::ptr::null_mut();
        check_cudart(
            unsafe { ffi::cudaStreamEndCapture(stream, &mut graph) },
            "cudaStreamEndCapture",
        )?;

        let mut exec: *mut c_void = std::ptr::null_mut();
        let inst_code = unsafe { ffi::cudaGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe {
            let _ = ffi::cudaGraphDestroy(graph);
        }
        check_cudart(inst_code, "cudaGraphInstantiateWithFlags")?;

        let exec = NonNull::new(exec).ok_or_else(|| Error::new("Null cudaGraphExec_t"))?;
        Ok(Self { exec })
    }

    pub fn launch(&self, ctx: &CudaCtx) -> Result<()> {
        check_cudart(
            unsafe { ffi::cudaGraphLaunch(self.exec.as_ptr(), ctx.stream()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let _ = unsafe { ffi::cudaGraphExecDestroy(self.exec.as_ptr()) };
    }
}

/// Reusable per-batch-size CUDA Graph cache for any model's decode path (`B = 1..=max_batch`).
pub struct DecodeGraphCache {
    graphs: Vec<Option<CudaGraph>>,
}

impl DecodeGraphCache {
    pub fn new(max_batch: usize) -> Self {
        Self {
            graphs: (0..=max_batch).map(|_| None).collect(),
        }
    }

    pub fn run_or_capture<F>(&mut self, ctx: &CudaCtx, batch: usize, record: F) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        if self.graphs[batch].is_none() {
            let g = CudaGraph::capture(ctx, record)?;
            self.graphs[batch] = Some(g);
        }
        self.graphs[batch].as_ref().unwrap().launch(ctx)
    }

    pub fn clear(&mut self) {
        for g in &mut self.graphs {
            *g = None;
        }
    }
}
