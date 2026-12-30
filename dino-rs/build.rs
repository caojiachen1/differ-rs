use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src/kernels.cu");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.ptx");
    let status = Command::new("nvcc")
        .args([
            "--ptx",
            "-arch=compute_80",
            "-O3",
            "--use_fast_math",
            "src/kernels.cu",
            "-o",
        ])
        .arg(out)
        .status()
        .expect("Install the CUDA Toolkit and put nvcc on PATH");
    assert!(status.success(), "failed to compile DINOv3 CUDA kernels");
}
