//! Inference backend factory and model file resolution.

use std::path::{Path, PathBuf};
use crate::dinov3::InferenceBackend;

/// Resolve the model file by probing well-known locations.
///
/// Order: explicit path > env var > models/ next to the executable >
/// the workspace models/ directory (development).
pub fn resolve_model_path(backend: &str, explicit: Option<&str>) -> Result<PathBuf, String> {
    if backend != "rust-cuda" {
        return Err(format!("Unknown backend: {backend}"));
    }
    if let Some(p) = explicit {
        let path = PathBuf::from(p);
        return if path.exists() {
            Ok(path)
        } else {
            Err(format!("Model file not found: {}", p))
        };
    }

    const MODEL: &str = "dinov3_vits16.bin";
    const ENV_VAR: &str = "GGML_MODEL_PATH";
    if let Ok(p) = std::env::var(ENV_VAR) {
        let path = PathBuf::from(&p);
        if path.exists() {
            return Ok(path);
        }
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("models"));
        }
    }
    // The GPUI package and models/ now share the workspace root.
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    roots.push(workspace.join("models"));
    roots.push(workspace.join("../models"));

    for root in &roots {
        let candidate = root.join(MODEL);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    Err(format!(
        "No {backend} model found. Searched {roots:?} for {MODEL}. Set {ENV_VAR} or configure the path in Settings."
    ))
}

/// Model files are not downloaded on the Rust-only build.
pub fn download_model_for_backend(_: &str) -> Result<PathBuf, String> {
    Err("请在设置中选择本地 dinov3_vits16.bin 权重".into())
}

/// Create and load the inference backend.
pub fn create_backend(backend: &str, model_path: &Path) -> Result<Box<dyn InferenceBackend>, String> {
    let mut b: Box<dyn InferenceBackend> = match backend {
        "rust-cuda" => Box::new(crate::dinov3::backend::rust_cuda::RustCudaBackend::default()),
        other => return Err(format!("Unknown or disabled backend: {other}")),
    };
    b.load_model(model_path)
        .map_err(|e| format!("Failed to load {} model: {:#}", backend, e))?;
    Ok(b)
}