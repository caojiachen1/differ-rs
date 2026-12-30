//! dinov3: DINOv3-based image feature extraction.
//!
//! Provides:
//! - Model configuration presets for ViT architectures
//! - Post-processing utilities (L2 normalization, cosine similarity)
//! - Backend abstraction for the Rust CUDA engine

pub mod backend;
pub mod config;
pub mod model;
pub mod postprocessing;

// Re-export key types for convenience
pub use config::ModelConfig;
pub use model::ModelInfo;
pub use postprocessing::{cosine_similarity, find_similar, l2_normalize};

/// Path to the test images directory (relative to the workspace root).
pub const TEST_IMAGES_DIR: &str = "../test";

/// Trait defining the interface for the inference backend.
///
/// The Rust CUDA backend implements this trait to provide
/// model loading and feature extraction capabilities.
pub trait InferenceBackend: Send + Sync {
    /// Load a model from the specified path.
    fn load_model(&mut self, model_path: &std::path::Path) -> anyhow::Result<()>;

    /// Extract feature vector from raw image bytes.
    fn extract_features(&self, image_data: &[u8]) -> anyhow::Result<Vec<f32>>;

    /// Optional resident matrix for repeated exact single-image searches.
    fn search_index(&self, _rows: &[&[f32]]) -> anyhow::Result<Option<dino_rs::SearchIndex>> {
        Ok(None)
    }

    /// Extract features from multiple images.
    ///
    /// Default implementation processes images sequentially.
    /// Backends may override this with optimized batch processing.
    fn batch_extract(&self, images: &[&[u8]]) -> anyhow::Result<Vec<Vec<f32>>> {
        images.iter().map(|img| self.extract_features(img)).collect()
    }

    /// Rows returned per complete streaming inference call, if supported.
    fn stream_batch_size(&self) -> Option<usize> { None }

    /// Optional streaming path. Emit exactly one result per input index on
    /// success. Returning None means this backend uses batch_extract instead.
    fn stream_files(
        &self, _paths: &[&str],
        _emit: &mut dyn FnMut(usize, anyhow::Result<Vec<f32>>),
    ) -> Option<anyhow::Result<()>> { None }

    fn stream_files_cancellable(
        &self, paths: &[&str], _cancel: &std::sync::atomic::AtomicBool,
        emit: &mut dyn FnMut(usize, anyhow::Result<Vec<f32>>),
    ) -> Option<anyhow::Result<()>> {
        self.stream_files(paths, emit)
    }

    /// Return information about the currently loaded model.
    fn model_info(&self) -> ModelInfo;
}
