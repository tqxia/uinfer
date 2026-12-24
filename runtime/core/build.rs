use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn detect_cuda_arch() -> String {
    if let Ok(arch) = env::var("UINFER_CUDA_ARCH") {
        if !arch.trim().is_empty() {
            return arch.trim().to_string();
        }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            if let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next() {
                let digits: String = first.chars().filter(|c| c.is_ascii_digit()).collect();
                if digits.len() >= 2 {
                    return format!("sm_{digits}");
                }
            }
        }
    }
    "sm_121".to_string()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let kernels_dir = repo_root.join("kernels");
    let include_dir = kernels_dir.join("include");
    let src_dir = kernels_dir.join("src");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let cuda_home = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let arch = detect_cuda_arch();

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=UINFER_CUDA_ARCH");
    println!("cargo:rerun-if-changed={}", include_dir.join("uinfer_ops.h").display());
    println!("cargo:rerun-if-changed={}", src_dir.join("internal.cuh").display());

    let header_mtime = [
        mtime(&include_dir.join("uinfer_ops.h")),
        mtime(&src_dir.join("internal.cuh")),
    ]
    .into_iter()
    .flatten()
    .max();

    let sources = [
        "linear",
        "norm_act",
        "rope_kv",
        "attention",
        "deltanet",
        "sampler",
        "sampling",
    ];
    for name in sources {
        println!("cargo:rerun-if-changed={}", src_dir.join(format!("{name}.cu")).display());
    }

    let mut objs = Vec::with_capacity(sources.len());
    let mut to_compile = Vec::new();
    for name in sources {
        let cu = src_dir.join(format!("{name}.cu"));
        let obj = out_dir.join(format!("{name}.o"));
        let needs_build = match (mtime(&obj), mtime(&cu), header_mtime) {
            (Some(om), Some(sm), Some(hm)) => om < sm || om < hm,
            (Some(om), Some(sm), None) => om < sm,
            _ => true,
        };
        if needs_build {
            to_compile.push((cu, obj.clone()));
        }
        objs.push(obj);
    }

    if !to_compile.is_empty() {
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (cu, obj) in &to_compile {
                let nvcc = &nvcc;
                let include_dir = &include_dir;
                let src_dir = &src_dir;
                let arch = &arch;
                handles.push(s.spawn(move || {
                    let status = Command::new(nvcc)
                        .args(["-O3", "-std=c++17"])
                        .arg(format!("-arch={arch}"))
                        .args(["--compiler-options", "-fPIC"])
                        .arg(format!("-I{}", include_dir.display()))
                        .arg(format!("-I{}", src_dir.display()))
                        .arg("-c")
                        .arg(cu)
                        .arg("-o")
                        .arg(obj)
                        .status()
                        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", nvcc.display()));
                    if !status.success() {
                        panic!("nvcc failed compiling {}", cu.display());
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    let archive = out_dir.join("libuinfer_kernels.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .args(&objs)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libuinfer_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=uinfer_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
}
