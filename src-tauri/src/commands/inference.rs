//! Inference-related Tauri commands.

use std::path::{Path, PathBuf};
#[cfg(feature = "webview")]
use std::sync::Arc;
#[cfg(feature = "webview")]
use tauri::{AppHandle, Emitter, State};
use crate::dinov3::InferenceBackend;
#[cfg(feature = "webview")]
use crate::state::{AppState, ProgressInfo, SimilarityResult};
#[cfg(feature = "webview")]
use crate::services::similarity_service;

/// Event name for extraction progress updates.
pub const PROGRESS_EVENT: &str = "extraction-progress";

/// Resolve the model file for a backend by probing well-known locations.
///
/// Order: explicit path > env var > models/ next to the executable >
/// the workspace models/ directory (development).
pub fn resolve_model_path(backend: &str, explicit: Option<&str>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        let path = PathBuf::from(p);
        return if path.exists() {
            Ok(path)
        } else {
            Err(format!("Model file not found: {}", p))
        };
    }

    let (env_var, file_names): (&str, &[&str]) = match backend {
        "ggml" | "rust-cuda" => ("GGML_MODEL_PATH", &["dinov3_vits16.bin"]),
        "candle" => ("CANDLE_MODEL_PATH", &["dinov3_vits16.safetensors"]),
        // Prefer the unquantized F32 model, fall back to Q4
        _ => ("ONNX_MODEL_PATH", &["model.onnx", "model_q4.onnx"]),
    };

    if let Ok(p) = std::env::var(env_var) {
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
    // Development fallback: differ-rust/models relative to this crate
    roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models"));

    for root in &roots {
        for name in file_names {
            let candidate = root.join(name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }

    Err(format!(
        "No {} model found. Searched {:?} for {:?}. Set {} or configure the path in Settings.",
        backend, roots, file_names, env_var
    ))
}

/// Directory into which auto-downloaded models are stored.
///
/// Prefers the workspace models/ directory (development), falls back to
/// models/ next to the executable (production).
#[cfg(any(feature="ggml",feature="onnx",feature="candle"))]
fn default_models_dir() -> PathBuf {
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models");
    if dev.exists() {
        return dev;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("models");
        }
    }
    PathBuf::from("models")
}

/// Download the model for a backend from ModelScope (blocking).
#[cfg(any(feature="ggml",feature="onnx",feature="candle"))]
pub fn download_model_for_backend(backend: &str) -> Result<PathBuf, String> {
    let dir = default_models_dir();
    log::info!("Auto-downloading {} model into {:?} ...", backend, dir);
    let result = match backend {
        #[cfg(feature = "ggml")]
        "ggml" | "rust-cuda" => crate::dinov3::backend::ggml::GgmlBackend::download_model(&dir),
        #[cfg(feature = "onnx")]
        "onnx" => crate::dinov3::backend::onnx::OnnxBackend::download_model(&dir),
        #[cfg(feature = "candle")]
        "candle" => crate::dinov3::backend::candle::CandleBackend::download_model(&dir),
        other => return Err(format!("Unknown backend: {}", other)),
    };
    result.map_err(|e| format!("Failed to download {} model: {:#}", backend, e))
}

#[cfg(not(any(feature="ggml",feature="onnx",feature="candle")))]
pub fn download_model_for_backend(_: &str) -> Result<PathBuf, String> {
    Err("请在设置中选择本地 dinov3_vits16.bin 权重".into())
}

/// Derive the cached-feature dimension from the model file name WITHOUT
/// loading any weights, so cache-only workflows (CLI compare/similar on
/// fully cached folders) can skip model load entirely.
///
/// Only the CLS-pooled mode is derivable (dimension == hidden size, identical
/// across input-resolution tiers); the legacy full-token mode and unknown
/// model variants return None and the caller must construct the backend.
pub fn resolve_expected_feature_len(model_path: &Path) -> Option<usize> {
    if !crate::services::similarity_service::feature_pooling_enabled() {
        return None;
    }
    let name = model_path.file_name()?.to_string_lossy().to_lowercase();
    let hidden_size = if name.contains("vits16") {
        384
    } else if name.contains("vitb16") {
        768
    } else if name.contains("vitl16") {
        1024
    } else if name.contains("vith16") {
        1280
    } else {
        return None;
    };
    Some(hidden_size)
}

/// Create and load an enabled inference backend.
pub fn create_backend(backend: &str, model_path: &Path) -> Result<Box<dyn InferenceBackend>, String> {
    let mut b: Box<dyn InferenceBackend> = match backend {
        #[cfg(feature = "rust-cuda")]
        "rust-cuda" => Box::new(crate::dinov3::backend::rust_cuda::RustCudaBackend::default()),
        #[cfg(feature = "ggml")]
        "ggml" => Box::new(
            crate::dinov3::backend::ggml::GgmlBackend::new()
                .with_feature_pool(crate::services::similarity_service::feature_pooling_enabled()),
        ),
        #[cfg(feature = "onnx")]
        "onnx" => Box::new(crate::dinov3::backend::onnx::OnnxBackend::new()),
        #[cfg(feature = "candle")]
        "candle" => Box::new(crate::dinov3::backend::candle::CandleBackend::new()),
        other => {
            return Err(format!(
                "Unknown backend: {} (expected \"ggml\", \"onnx\" or \"candle\")",
                other
            ))
        }
    };
    b.load_model(model_path)
        .map_err(|e| format!("Failed to load {} model: {:#}", backend, e))?;
    Ok(b)
}

/// Load the DINOv3 model with the requested backend ("ggml" by default).
///
/// If no model file is found locally (and no explicit path was given), the
/// model is downloaded automatically from ModelScope first.
#[cfg(feature = "webview")]
#[tauri::command]
pub async fn load_model(
    backend: Option<String>,
    model_path: Option<String>,
    state: State<'_, AppState>,
) -> Result<String, String> {
    let backend_kind = backend.unwrap_or_else(|| "ggml".to_string());

    let backend_arc = Arc::clone(&state.backend);
    let kind = backend_kind.clone();
    let explicit = model_path.clone();

    let resolved = tokio::task::spawn_blocking(move || {
        let resolved = match resolve_model_path(&kind, explicit.as_deref()) {
            Ok(p) => p,
            // No model on disk and no explicit path: fetch it automatically.
            Err(_) if explicit.is_none() => download_model_for_backend(&kind)?,
            Err(e) => return Err(e),
        };
        let loaded = create_backend(&kind, &resolved)?;
        let mut guard = backend_arc
            .lock()
            .map_err(|e| format!("Failed to lock backend: {}", e))?;
        *guard = Some(loaded);
        Ok::<PathBuf, String>(resolved)
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))??;

    *state.backend_name.lock().map_err(|e| e.to_string())? = backend_kind.clone();
    Ok(format!(
        "{} model loaded: {}",
        backend_kind,
        resolved.display()
    ))
}

/// Get information about the currently loaded backend.
#[cfg(feature = "webview")]
#[tauri::command]
pub async fn get_backend_info(state: State<'_, AppState>) -> Result<String, String> {
    let name = state.backend_name.lock().map_err(|e| e.to_string())?.clone();
    let guard = state.backend.lock().map_err(|e| e.to_string())?;
    match guard.as_ref() {
        Some(backend) => Ok(format!("{} - {}", name, backend.model_info().name)),
        None => Ok("No model loaded".to_string()),
    }
}

/// Extract features for all images in a folder.
///
/// Emits `extraction-progress` events while running; reuses the per-folder
/// cache and extracts misses with the parallel pipeline.
#[cfg(feature = "webview")]
#[tauri::command]
pub async fn extract_features(
    folder_path: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ProgressInfo, String> {
    let backend_arc = Arc::clone(&state.backend);
    let snapshots_arc = Arc::clone(&state.folder_snapshots);

    let result = tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        let guard = backend_arc
            .lock()
            .map_err(|e| format!("Failed to lock backend: {}", e))?;
        let backend = guard
            .as_ref()
            .ok_or_else(|| "Model not loaded. Please load a model first.".to_string())?;

        let (entries, cache_hits, cache_misses) =
            similarity_service::extract_features_for_folder_with_progress(
                backend.as_ref(),
                &folder_path,
                true, // recursive
                |progress| {
                    let _ = app.emit(PROGRESS_EVENT, &progress);
                },
            )?;
        let total = entries.len();

        // Keep the folder snapshot warm: everything is resolved now, so the
        // next search skips the scan + cache load entirely.
        {
            let expected_len = similarity_service::expected_feature_len_for_backend(backend.as_ref());
            let snapshot =
                similarity_service::build_folder_snapshot(&folder_path, expected_len, entries);
            let mut snapshots = snapshots_arc
                .lock()
                .map_err(|e| format!("Failed to lock snapshots: {}", e))?;
            crate::state::store_snapshot(&mut snapshots, folder_path.clone(), snapshot);
        }
        let elapsed = started.elapsed().as_secs_f64();
        Ok::<_, String>(ProgressInfo {
            total,
            processed: total,
            cache_hits,
            cache_misses,
            images_per_second: if elapsed > 0.0 {
                total as f64 / elapsed
            } else {
                0.0
            },
            elapsed_secs: elapsed,
            message: format!(
                "Extracted features from {} images (Cache: {} hits, {} misses) at {:.0} img/s.",
                total,
                cache_hits,
                cache_misses,
                if elapsed > 0.0 { total as f64 / elapsed } else { 0.0 }
            ),
        })
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))?;

    result
}

/// Search for similar images.
#[cfg(feature = "webview")]
#[tauri::command]
pub async fn search_similar(
    source_path: String,
    folder_path: String,
    threshold: f32,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Vec<SimilarityResult>, String> {
    let backend_arc = Arc::clone(&state.backend);
    let snapshots_arc = Arc::clone(&state.folder_snapshots);

    let result = tokio::task::spawn_blocking(move || {
        let guard = backend_arc
            .lock()
            .map_err(|e| format!("Failed to lock backend: {}", e))?;
        let backend = guard
            .as_ref()
            .ok_or_else(|| "Model not loaded. Please load a model first.".to_string())?;

        // Fast path: an in-memory snapshot of this folder is still valid ->
        // pure in-memory ranking, no scan and no database traffic. This is
        // what makes repeat searches return before the UI could even paint
        // a loading overlay.
        {
            let mut snapshots = snapshots_arc
                .lock()
                .map_err(|e| format!("Failed to lock snapshots: {}", e))?;
            if let Some(snapshot) = snapshots.get(&folder_path) {
                let expected_len =
                    similarity_service::expected_feature_len_for_backend(backend.as_ref());
                if snapshot.is_valid(&folder_path, expected_len) {
                    if let Some(results) =
                        similarity_service::search_snapshot(snapshot, &source_path, threshold)
                    {
                        return Ok(results);
                    }
                } else {
                    snapshots.remove(&folder_path);
                }
            }
        }

        // Full path: scan + cache load (+ extraction of misses), then keep
        // the refreshed snapshot warm for the next search.
        let (results, snapshot) = similarity_service::search_similar_in_folder_with_snapshot(
            backend.as_ref(),
            &source_path,
            &folder_path,
            threshold,
            |progress| {
                let _ = app.emit(PROGRESS_EVENT, &progress);
            },
        )?;

        if let Some(snapshot) = snapshot {
            let mut snapshots = snapshots_arc
                .lock()
                .map_err(|e| format!("Failed to lock snapshots: {}", e))?;
            crate::state::store_snapshot(&mut snapshots, folder_path.clone(), snapshot);
        }
        Ok(results)
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))?;

    result
}

/// Compare images between two folders.
#[cfg(feature = "webview")]
#[tauri::command]
pub async fn compare_folders(
    source_folder: String,
    target_folder: String,
    threshold: f32,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Vec<SimilarityResult>, String> {
    let backend_arc = Arc::clone(&state.backend);

    let result = tokio::task::spawn_blocking(move || {
        let guard = backend_arc
            .lock()
            .map_err(|e| format!("Failed to lock backend: {}", e))?;
        let backend = guard
            .as_ref()
            .ok_or_else(|| "Model not loaded. Please load a model first.".to_string())?;

        similarity_service::compare_folders(
            backend.as_ref(),
            &source_folder,
            &target_folder,
            threshold,
            |progress| {
                let _ = app.emit(PROGRESS_EVENT, &progress);
            },
        )
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))?;

    result
}
