//! Inference backend implementations for DINOv3.
//!
//! Each backend provides a different inference engine:
//! - `ggml`: Hand-written ViT inference using GGML C library (supports quantization)
//! - `rust-cuda`: Rust ViT-S/16 with custom CUDA kernels

#[cfg(feature = "ggml")]
pub mod ggml;
#[cfg(feature = "rust-cuda")]
pub mod rust_cuda;
