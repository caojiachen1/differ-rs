//! GGML backend for DINOv3 inference.
//!
//! Wraps the `GgmlVitModel` from the standalone `dinov3-ggml` crate and runs
//! the app's shared preprocessing pipeline (see `dinov3::preprocessing`), so
//! decode policy and input pixels are identical across backends. Batch
//! extraction pipelines preprocessing (all cores) against batched GPU
//! forward passes.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

use crate::dinov3::config::ModelConfig;
use crate::dinov3::preprocessing::{preprocess_image_into, preprocess_image_with, PreprocessSpec};
use crate::dinov3::{InferenceBackend, ModelInfo};

/// Input resolution of the default max-throughput tier. 256x256 (261 tokens)
/// cuts compute ~5x vs 518x518; DINOv3's RoPE position encoding is
/// resolution-agnostic, so the same weights run at both sizes.
const FAST_TIER_INPUT: usize = 256;
/// Batched-graph size for the fast tier (measured optimum on RTX 5080).
const FAST_TIER_MAX_BATCH: usize = 32;
/// Producer preprocessing chunks per GPU batch: preprocess chunk size =
/// max_batch * PRODUCER_CHUNK_BATCHES. 2 (64 images at the fast tier)
/// measured best end-to-end on an RTX 5080 + 16-thread CPU (~0.7 MP mixed
/// JPEGs: 1030 img/s at 2 vs 892 at 1 and 932 at 4, direct NCHW write);
/// 1 starves cores near chunk tails, 4 interleaves the producer/consumer
/// pipeline too coarsely.
const PRODUCER_CHUNK_BATCHES: usize = 2;
/// Ultra tier: 224x224 (201 tokens). GPU-only ~2100 img/s on an RTX 5080 —
/// enable when GPU throughput is the wall and a further small accuracy
/// step-down is acceptable (GGML_VIT_TIER=ultra).
const ULTRA_TIER_INPUT: usize = 224;
const ULTRA_TIER_MAX_BATCH: usize = 32;
/// Batched-graph size for the high tier (518x518, measured optimum).
const HIGH_TIER_MAX_BATCH: usize = 4;

/// GGML-based ViT inference backend.
pub struct GgmlBackend {
    model: Option<dinov3_ggml::GgmlVitModel>,
    /// Preprocessing spec matching the effective (tiered) input size.
    spec: Option<PreprocessSpec>,
    config: ModelConfig,
    /// Return CLS-token features from batch extraction (the app-level
    /// pooling mode): same forward pass, ~1029x less GPU->host transfer.
    pooled_features: bool,
}

impl GgmlBackend {
    pub fn new() -> Self {
        Self {
            model: None,
            spec: None,
            config: ModelConfig::vit_small_16(),
            pooled_features: false,
        }
    }

    /// Batch extraction returns only the CLS-token feature per image
    /// (the app's default pooled mode). The caller persists/compares
    /// `hidden_size`-dim vectors instead of full all-token output.
    pub fn with_feature_pool(mut self, pooled: bool) -> Self {
        self.pooled_features = pooled;
        self
    }

    /// Create a backend with a specific model configuration.
    pub fn with_config(config: ModelConfig) -> Self {
        Self {
            model: None,
            spec: None,
            config,
            pooled_features: false,
        }
    }

    /// Download the converted DINOv3 GGML weights from ModelScope.
    ///
    /// Downloads `dinov3_vits16.bin` to the specified directory and returns
    /// the path to the model file.
    pub fn download_model(output_dir: &Path) -> Result<PathBuf> {
        const MODEL_URL: &str = "https://modelscope.cn/models/cjc1887415157/dinov3-ggml/resolve/master/dinov3_vits16.bin";

        std::fs::create_dir_all(output_dir)
            .context("Failed to create model output directory")?;

        let model_path = output_dir.join("dinov3_vits16.bin");

        if !model_path.exists() {
            log::info!("Downloading dinov3_vits16.bin ...");
            Self::download_file(MODEL_URL, &model_path)?;
            log::info!("Downloaded dinov3_vits16.bin to {:?}", model_path);
        } else {
            log::info!("dinov3_vits16.bin already exists at {:?}", model_path);
        }

        Ok(model_path)
    }

    /// Download a file from a URL using curl.
    fn download_file(url: &str, dest: &Path) -> Result<()> {
        let status = std::process::Command::new("curl")
            .args(["-L", "-o", &dest.to_string_lossy(), "--progress-bar", url])
            .status()
            .context("Failed to execute curl - is curl installed?")?;

        if !status.success() {
            bail!("curl failed with exit code: {:?}", status.code());
        }

        Ok(())
    }

    /// Effective tier from GGML_VIT_TIER: "high" = 518x518 accuracy tier,
    /// "ultra" = 224x224 max-throughput tier, default "fast" = 256x256.
    fn tier() -> &'static str {
        match std::env::var("GGML_VIT_TIER").as_deref() {
            Ok(v) if v.eq_ignore_ascii_case("high") => "high",
            Ok(v) if v.eq_ignore_ascii_case("ultra") => "ultra",
            _ => "fast",
        }
    }

    /// Default to the max-throughput tier (256x256 + batched graph): batch
    /// folder extraction is ~4x faster than 518x518 there. Set
    /// `GGML_VIT_TIER=high` for the accuracy-first 518x518 tier or `ultra`
    /// for the 224x224 throughput tier.
    fn fast_tier() -> bool {
        Self::tier() != "high"
    }

    /// Input resolution the backend actually runs at.
    fn effective_input(&self) -> (usize, usize) {
        match Self::tier() {
            "high" => (self.config.input_height, self.config.input_width),
            "ultra" => (ULTRA_TIER_INPUT, ULTRA_TIER_INPUT),
            _ => (FAST_TIER_INPUT, FAST_TIER_INPUT),
        }
    }

    /// Map the dinov3-core ModelConfig onto the dinov3-ggml VitConfig.
    fn vit_config(&self) -> dinov3_ggml::VitConfig {
        let (input_height, input_width) = self.effective_input();
        dinov3_ggml::VitConfig {
            hidden_size: self.config.hidden_size,
            num_layers: self.config.num_layers,
            num_heads: self.config.num_heads,
            intermediate_size: self.config.intermediate_size,
            patch_size: self.config.patch_size,
            num_register_tokens: self.config.num_register_tokens,
            input_height,
            input_width,
            rope_freq_base: 100.0, // DINOv3 rope_theta
            image_mean: self.config.image_mean,
            image_std: self.config.image_std,
            max_batch: match Self::tier() {
                "high" => HIGH_TIER_MAX_BATCH,
                "ultra" => ULTRA_TIER_MAX_BATCH,
                _ => FAST_TIER_MAX_BATCH,
            },
            // The fast tier's decode approximations live in the app's shared
            // PreprocessSpec now; the crate-side preprocessing is bypassed.
            scaled_decode: false,
            jpeg_scan_limit: 0,
        }
    }

    /// Preprocessing spec for the effective tier (shared app pipeline).
    fn preprocess_spec(&self) -> PreprocessSpec {
        let (input_height, input_width) = self.effective_input();
        PreprocessSpec {
            width: input_width as u32,
            height: input_height as u32,
            mean: self.config.image_mean,
            std: self.config.image_std,
            // Approximation stack of the fast tier only: the accuracy-first
            // high tier decodes at full resolution.
            scaled_decode: Self::fast_tier(),
        }
    }
}

impl Default for GgmlBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for GgmlBackend {
    fn load_model(&mut self, model_path: &Path) -> Result<()> {
        let vit = self.vit_config();
        let mut model = dinov3_ggml::GgmlVitModel::new(vit.clone())
            .context("Failed to create GGML ViT model")?;
        model.load_weights(model_path)?;

        // Warm the batched graph too: its first real compute instantiates
        // the CUDA graph (~0.2-0.5 s), which must not land on the first
        // extraction chunk.
        if vit.max_batch > 1 {
            let warm = vec![0.0f32; vit.max_batch * 3 * vit.input_height * vit.input_width];
            let _ = model.infer_batch_cls(&warm, vit.max_batch);
        }

        self.spec = Some(self.preprocess_spec());
        self.model = Some(model);
        log::info!("GGML backend: loaded model from {:?}", model_path);
        Ok(())
    }

    fn extract_features(&self, image_data: &[u8]) -> Result<Vec<f32>> {
        let model = self.model.as_ref()
            .context("Model not loaded. Call load_model() first.")?;
        let spec = self.spec.as_ref()
            .context("Model not loaded. Call load_model() first.")?;
        let input = preprocess_image_with(image_data, spec)?;
        model.infer(&input, spec.height as i32, spec.width as i32)
            .context("ViT inference failed")
    }

    /// Batch extraction with pipelined parallelism: preprocessing
    /// (decode + resize + normalize) runs on all cores via rayon one chunk
    /// ahead, writing NCHW tensors directly into the flat GPU input buffer;
    /// the GPU runs batched inference (max_batch images per forward pass)
    /// on the previous chunk.
    fn batch_extract(&self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        let model = self.model.as_ref()
            .context("Model not loaded. Call load_model() first.")?;
        let spec = self.spec.as_ref()
            .context("Model not loaded. Call load_model() first.")?;
        if images.is_empty() {
            return Ok(Vec::new());
        }

        let img_floats = 3 * spec.height as usize * spec.width as usize;
        // Preprocessing chunk: large enough to keep all cores busy regardless
        // of the GPU batch size (infer_batch splits into max_batch chunks).
        let chunk_size = model.max_batch().max(16) * PRODUCER_CHUNK_BATCHES;
        let cls_only = self.pooled_features;
        let total = images.len();

        let (tx, rx) = sync_channel::<(usize, Result<Vec<f32>>)>(2);

        std::thread::scope(|s| -> Result<Vec<Vec<f32>>> {
            // Producer: preprocess one chunk at a time (parallel within
            // chunk, direct NCHW write into the flat buffer), at most 2
            // chunks ahead of the GPU (sync_channel backpressure).
            s.spawn({
                let spec = *spec;
                move || {
                    for (ci, chunk) in images.chunks(chunk_size).enumerate() {
                        let mut flat = vec![0.0f32; chunk.len() * img_floats];
                        let errors: Vec<Option<String>> = flat
                            .par_chunks_mut(img_floats)
                            .zip(chunk.par_iter())
                            .map(|(out, img)| {
                                preprocess_image_into(img, &spec, out)
                                    .err()
                                    .map(|e| e.to_string())
                            })
                            .collect();

                        let result = match errors.iter().position(|e| e.is_some()) {
                            Some(i) => Err(anyhow::anyhow!(errors[i].clone().unwrap_or_default())
                                .context(format!("image {}/{}", ci * chunk_size + i + 1, total))),
                            None => Ok(flat),
                        };
                        let failed = result.is_err();
                        if tx.send((chunk.len(), result)).is_err() || failed {
                            return; // consumer gone or error forwarded
                        }
                    }
                }
            });

            // Consumer: batched GPU inference per chunk.
            let mut features = Vec::with_capacity(images.len());
            for (n, flat) in rx {
                let flat = flat?;
                let mut out = if cls_only {
                    model.infer_batch_cls(&flat, n)
                } else {
                    model.infer_batch(&flat, n)
                }
                .with_context(|| format!(
                    "Batched ViT inference failed (images {}..{})",
                    features.len() + 1, features.len() + n
                ))?;
                features.append(&mut out);
            }
            Ok(features)
        })
    }

    fn model_info(&self) -> ModelInfo {
        // Report the effective input size (fast tier overrides the config
        // dims): callers derive the expected feature dimension from this.
        let mut config = self.config.clone();
        let (input_height, input_width) = self.effective_input();
        config.input_height = input_height;
        config.input_width = input_width;
        ModelInfo {
            name: format!(
                "GGML ViT-S/{} @{}x{} ({} layers)",
                self.config.patch_size,
                input_width,
                input_height,
                self.config.num_layers
            ),
            backend: "ggml".to_string(),
            config,
            quantization: None,
        }
    }
}
