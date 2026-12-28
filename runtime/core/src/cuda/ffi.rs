use std::ffi::{c_char, c_void, CStr};

use crate::error::{Error, ErrorKind, Result};

/// `cudaMemcpyKind` values from `<driver_types.h>`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CudaMemcpyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

/// Selected `cudaDeviceAttr` values from `<driver_types.h>`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaDeviceAttr {
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
}

/// `cudaStreamCaptureMode` values from `<driver_types.h>`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CudaStreamCaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

/// `cudaStreamNonBlocking` from `<driver_types.h>`.
pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;

/// `cudaHostAllocDefault` from `<driver_types.h>`.
pub const CUDA_HOST_ALLOC_DEFAULT: u32 = 0;

// Direct bindings to libcudart & libcublasLt (linked by build.rs).
extern "C" {
    pub fn cudaSetDevice(device: i32) -> i32;
    pub fn cudaDeviceGetAttribute(value: *mut i32, attr: CudaDeviceAttr, device: i32) -> i32;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaHostAlloc(host_ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    pub fn cudaFreeHost(host_ptr: *mut c_void) -> i32;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> i32;
    pub fn cudaMemsetAsync(
        dev_ptr: *mut c_void,
        value: i32,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn cudaMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: CudaMemcpyKind,
    ) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: CudaMemcpyKind,
        stream: *mut c_void,
    ) -> i32;
    pub fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
    pub fn cudaStreamDestroy(stream: *mut c_void) -> i32;
    pub fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    pub fn cudaStreamBeginCapture(stream: *mut c_void, mode: CudaStreamCaptureMode) -> i32;
    pub fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
    pub fn cudaGraphInstantiateWithFlags(
        graph_exec: *mut *mut c_void,
        graph: *mut c_void,
        flags: u64,
    ) -> i32;
    pub fn cudaGraphLaunch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    pub fn cudaGraphDestroy(graph: *mut c_void) -> i32;
    pub fn cudaGraphExecDestroy(graph_exec: *mut c_void) -> i32;
    pub fn cudaGetErrorString(error: i32) -> *const c_char;

    pub fn cublasLtCreate(light_handle: *mut *mut c_void) -> i32;
    pub fn cublasLtDestroy(light_handle: *mut c_void) -> i32;
}

#[inline]
pub fn check_cudart(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = cudaGetErrorString(code);
        if ptr.is_null() {
            format!("error code {code}")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Err(Error::with_kind(ErrorKind::Cuda, format!("{op}: {msg}")))
}

#[inline]
pub fn check_cublas(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    Err(Error::with_kind(
        ErrorKind::Cuda,
        format!("{op}: cublasStatus={code}"),
    ))
}

// Pure, stateless CUDA kernel launchers from libuinfer_kernels.a (return cudaError_t).
extern "C" {
    pub fn uinfer_op_linear_bf16(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        cublaslt_handle: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_quantize_w8(
        src: *const c_void,
        dst: *mut c_void,
        scales: *mut f32,
        n: i32,
        k: i32,
        fp8: bool,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_linear_w8a16(
        x: *const c_void,
        w: *const c_void,
        scales: *const f32,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        fp8: bool,
        cublaslt_handle: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_embedding_lookup_bf16(
        embed_table: *const c_void,
        input_ids: *const i64,
        q_lens: *const i32,
        out: *mut c_void,
        batch: i32,
        tokens: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_rmsnorm_bf16(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: i32,
        dim: i32,
        eps: f32,
        zero_centered: bool,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_fused_add_rmsnorm_bf16(
        residual: *mut c_void,
        delta: *const c_void,
        w: *const c_void,
        norm_out: *mut c_void,
        rows: i32,
        dim: i32,
        eps: f32,
        zero_centered: bool,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_silu_mul_bf16(
        gate_up: *const c_void,
        out: *mut c_void,
        rows: i32,
        inter_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_gated_rmsnorm_bf16(
        core: *const c_void,
        proj_buf: *const c_void,
        norm_w_f32: *const c_void,
        out: *mut c_void,
        rows: i32,
        num_v_heads: i32,
        head_v_dim: i32,
        proj_stride: i32,
        z_offset: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_gather_last_bf16(
        norm_buf: *const c_void,
        q_lens: *const i32,
        last_out: *mut c_void,
        batch: i32,
        tokens: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_qkv_norm_rope_kv_write_bf16(
        proj_buf: *const c_void,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        rope_inv_freq_f32: *const c_void,
        positions: *const i32,
        q_lens: *const i32,
        slot_ids: *const i32,
        q_out: *mut c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        batch: i32,
        tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        max_context: i32,
        eps: f32,
        has_output_gate: bool,
        norm_zero_centered: bool,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_attention_prefill_bf16(
        q_buf: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        gate_proj_buf: *const c_void,
        kv_lens: *const i32,
        q_lens: *const i32,
        slot_ids: *const i32,
        out: *mut c_void,
        batch: i32,
        tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        gate_proj_stride: i32,
        max_context: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_attention_decode_splitk_bf16(
        q_buf: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        gate_proj_buf: *const c_void,
        kv_lens: *const i32,
        q_lens: *const i32,
        slot_ids: *const i32,
        partial_o_f32: *mut c_void,
        partial_ml_f32: *mut c_void,
        out: *mut c_void,
        batch: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        gate_proj_stride: i32,
        max_context: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_deltanet_bf16(
        qkv: *const c_void,
        b: *const c_void,
        a: *const c_void,
        conv: *mut c_void,
        state_f32: *mut c_void,
        conv_w: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        output: *mut c_void,
        cu_q: *const i32,
        slot_ids: *const i32,
        batch: i32,
        tokens: i32,
        key_heads: i32,
        value_heads: i32,
        qkv_stride: i32,
        ba_stride: i32,
        a_log_fp32: bool,
        dt_bias_fp32: bool,
        has_short: bool,
        has_long: bool,
        use_chunked: bool,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_sample_bf16(
        logits: *const c_void,
        out_tokens: *mut i64,
        rows: *const super::ops::SampleRow,
        active: *const bool,
        batch: i32,
        vocab_size: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn uinfer_op_argmax_bf16(
        logits: *const c_void,
        out_tokens: *mut i64,
        batch: i32,
        vocab_size: i32,
        stream: *mut c_void,
    ) -> i32;
}
