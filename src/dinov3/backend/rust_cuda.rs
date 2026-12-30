//! ViT-S/16 pooled Rust backend on CUDA.
use crate::dinov3::{InferenceBackend, ModelConfig, ModelInfo};
use anyhow::{ensure, Context, Result};
use dino_rs::Dino;
use std::{path::Path, sync::Mutex};

#[derive(Default)]
pub struct RustCudaBackend {
    model: Option<Mutex<Dino>>,
    side: usize,
    batch: usize,
}

impl InferenceBackend for RustCudaBackend {
    fn load_model(&mut self, path: &Path) -> Result<()> {
        ensure!(
            crate::services::similarity_service::feature_pooling_enabled(),
            "Rust CUDA supports pooled CLS features only. Unset DIFFER_FEATURE_MODE=full."
        );
        let (side, batch) = match std::env::var("GGML_VIT_TIER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "high" => (518, 8),
            "ultra" => (224, 64),
            // Keep graph latency low for the first progress update and for short searches.
            _ => (256, 24),
        };
        self.model = Some(Mutex::new(Dino::load(path, side, batch)?));
        self.side = side;
        self.batch = batch;
        Ok(())
    }
    fn extract_features(&self, image: &[u8]) -> Result<Vec<f32>> {
        self.batch_extract(&[image])?
            .pop()
            .context("missing CLS feature")
    }
    fn batch_extract(&self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        self.model
            .as_ref()
            .context("model not loaded")?
            .lock()
            .map_err(|_| anyhow::anyhow!("Rust CUDA lock poisoned"))?
            .infer_images(images)
    }
    fn stream_batch_size(&self) -> Option<usize> {
        Some(self.batch.max(1))
    }
    fn search_index(&self, rows: &[&[f32]]) -> Result<Option<dino_rs::SearchIndex>> {
        self.model.as_ref().context("model not loaded")?
            .lock().map_err(|_| anyhow::anyhow!("Rust CUDA lock poisoned"))?
            .search_index(rows).map(Some)
    }
    fn stream_files(
        &self, paths: &[&str], emit: &mut dyn FnMut(usize, Result<Vec<f32>>),
    ) -> Option<Result<()>> {
        self.stream_files_cancellable(paths, &std::sync::atomic::AtomicBool::new(false), emit)
    }
    fn stream_files_cancellable(
        &self, paths: &[&str], cancel: &std::sync::atomic::AtomicBool,
        emit: &mut dyn FnMut(usize, Result<Vec<f32>>),
    ) -> Option<Result<()>> {
        Some((|| {
            self.model.as_ref().context("model not loaded")?
                .lock().map_err(|_| anyhow::anyhow!("Rust CUDA lock poisoned"))?
                .infer_files_cancellable(paths, cancel, emit)
        })())
    }

    fn model_info(&self) -> ModelInfo {
        let mut config = ModelConfig::vit_small_16();
        config.input_width = self.side;
        config.input_height = self.side;
        ModelInfo {
            name: format!("Rust CUDA ViT-S/16 @{}x{} CLS", self.side, self.side),
            backend: "rust-cuda".into(),
            config,
            quantization: None,
        }
    }
}
