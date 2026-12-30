//! Image preprocessing pipeline for DINOv3 inference — shared by ALL backends
//! (GGML, ONNX, Candle) so every backend sees the same pixel input and
//! cross-backend feature comparisons stay meaningful.
//!
//! Pipeline: decode -> resize (Lanczos3, SIMD via `fast_image_resize`)
//! -> HWC -> NCHW -> [0,1] -> ImageNet standardization.
//!
//! JPEG decode policy (the CPU-side bottleneck: entropy decoding is O(full
//! resolution) regardless of DCT scaling, so the lever is choosing the
//! cheapest decoder per image class):
//! - libjpeg-turbo with the largest DCT scaling (1/8, 1/4, 1/2) that still
//!   covers the model input, plus the cheap chroma upsample. Cuts the
//!   scale-dependent decode work (IDCT / color / upsample) on large photos;
//!   entropy work stays.
//! - Large progressive JPEGs deliberately stay on this path too: although
//!   zune-jpeg's full decode is ~20% faster single-threaded there (12 MP:
//!   132 ms vs 162 ms), it produces a 24x larger pixel buffer whose resize
//!   saturates memory bandwidth across parallel workers and measures
//!   net-slower end-to-end (50 vs 52 img/s on 12 MP progressive, 16
//!   threads). DCT scaling keeps the decoded buffer tiny.
//! - Everything else (non-JPEG, lossless, decode errors): the `image`
//!   crate (zune-jpeg at full resolution).
//!
//! The scaled decode is a deliberate approximation of exact full decoding
//! (fast tier): features stay within cosine ~0.999 of the exact pipeline,
//! the same envelope the fast tier was accepted under.

use anyhow::{Context, Result};
use fast_image_resize::{
    images::Image as FirImage, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use image::DynamicImage;
#[cfg(feature = "turbojpeg")]
use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};

use crate::dinov3::config::ModelConfig;

/// Decode policy + target geometry for preprocessing.
#[derive(Debug, Clone, Copy)]
pub struct PreprocessSpec {
    /// Model input width (resize target).
    pub width: u32,
    /// Model input height (resize target).
    pub height: u32,
    /// ImageNet normalization mean for RGB channels.
    pub mean: [f32; 3],
    /// ImageNet normalization standard deviation for RGB channels.
    pub std: [f32; 3],
    /// Allow the libjpeg-turbo DCT-scaled fast path for JPEGs. The
    /// accuracy-first tiers (518px onnx/candle) keep this off to match the
    /// exact full-resolution decode; the fast ggml tiers enable it.
    pub scaled_decode: bool,
}

impl PreprocessSpec {
    /// Spec for a [`ModelConfig`] at its own (base) input resolution.
    pub fn from_config(config: &ModelConfig) -> Self {
        Self {
            width: config.input_width as u32,
            height: config.input_height as u32,
            mean: config.image_mean,
            std: config.image_std,
            // ONNX/Candle keep the exact full-resolution decode they always
            // used; only the ggml fast tiers opt into the scaled decode.
            scaled_decode: false,
        }
    }

    fn img_floats(&self) -> usize {
        3 * self.width as usize * self.height as usize
    }
}

/// Preprocess raw image bytes into a normalized NCHW float tensor of shape
/// [1, 3, height, width] (flattened).
pub fn preprocess_image(image_data: &[u8], config: &ModelConfig) -> Result<Vec<f32>> {
    preprocess_image_with(image_data, &PreprocessSpec::from_config(config))
}

/// Preprocess with an explicit spec (backends that run at a different input
/// resolution than the base config, e.g. the ggml 256px fast tier).
pub fn preprocess_image_with(image_data: &[u8], spec: &PreprocessSpec) -> Result<Vec<f32>> {
    let mut tensor = vec![0.0f32; spec.img_floats()];
    preprocess_image_into(image_data, spec, &mut tensor)
        .map_err(|e| e.context("Failed to preprocess image"))?;
    Ok(tensor)
}

/// Preprocess directly into a caller-provided NCHW buffer (`out.len()` must
/// be 3 * width * height). Avoids the per-image Vec allocation + copy on the
/// batch extraction hot path.
pub fn preprocess_image_into(
    image_data: &[u8],
    spec: &PreprocessSpec,
    out: &mut [f32],
) -> Result<()> {
    anyhow::ensure!(
        out.len() == spec.img_floats(),
        "Output buffer has {} floats, expected {} (3 x {} x {})",
        out.len(),
        spec.img_floats(),
        spec.width,
        spec.height
    );

    let (w, h, pixels) = decode_to_rgb8(image_data, spec)?;
    let src_image = FirImage::from_vec_u8(w, h, pixels, PixelType::U8x3)
        .context("Invalid source image buffer")?;
    let mut dst_image = FirImage::new(spec.width, spec.height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .context("Resize failed")?;

    normalize_nchw(dst_image.buffer(), spec.width as usize, spec.height as usize, spec, out);
    Ok(())
}

/// Decode raw bytes to packed RGB8, choosing the cheapest decoder for the
/// image class (see module docs). Returns (width, height, RGB8 pixels).
fn decode_to_rgb8(image_data: &[u8], spec: &PreprocessSpec) -> Result<(u32, u32, Vec<u8>)> {
    #[cfg(not(feature = "turbojpeg"))]
    let _ = spec;
    #[cfg(feature = "turbojpeg")]
    if spec.scaled_decode && image_data.len() >= 2 && image_data[0] == 0xFF && image_data[1] == 0xD8
    {
        if let Some(decoded) = decode_jpeg_fast(image_data, spec.width, spec.height) {
            return Ok(decoded);
        }
    }
    let img = image::load_from_memory(image_data).context("Failed to decode image from bytes")?;
    let rgb = img.to_rgb8();
    Ok((rgb.width(), rgb.height(), rgb.into_raw()))
}

/// Fast-path JPEG decode: DCT-scaled turbojpeg (see module docs for why
/// large progressive JPEGs stay on this path). Returns None when the fast
/// path does not apply (lossless, decode error) and the caller must fall
/// back to the `image` crate.
#[cfg(feature = "turbojpeg")]
fn decode_jpeg_fast(image_data: &[u8], target_w: u32, target_h: u32) -> Option<(u32, u32, Vec<u8>)> {
    let mut decompressor = Decompressor::new().ok()?;
    let header = decompressor.read_header(image_data).ok()?;
    if header.is_lossless {
        return None;
    }

    // Ascending scale: the first factor that covers the target wins (the
    // cheapest decode that doesn't throw away needed resolution).
    for factor in [
        ScalingFactor::ONE_EIGHTH,
        ScalingFactor::ONE_QUARTER,
        ScalingFactor::ONE_HALF,
    ] {
        let w = factor.scale(header.width);
        let h = factor.scale(header.height);
        if (w as u32) < target_w || (h as u32) < target_h {
            continue;
        }
        decompressor.set_scaling_factor(factor).ok()?;
        // Cheap chroma-upsample fast path (matters at 1/2 scale; no-op when
        // all planes are scaled as at 1/8)
        decompressor.set_fast_upsample(true).ok()?;
        let mut img = turbojpeg::Image {
            pixels: vec![0u8; h * w * 3],
            width: w,
            pitch: w * 3,
            height: h,
            format: PixelFormat::RGB,
        };
        decompressor
            .decompress(image_data, img.as_deref_mut())
            .ok()?;
        return Some((img.width as u32, img.height as u32, img.pixels));
    }
    None
}

/// Preprocess a decoded [`DynamicImage`] into a normalized NCHW float tensor.
pub fn preprocess_dynamic_image(img: &DynamicImage, config: &ModelConfig) -> Result<Vec<f32>> {
    let spec = PreprocessSpec::from_config(config);
    let rgb = img.to_rgb8();
    let src_image = FirImage::from_vec_u8(rgb.width(), rgb.height(), rgb.into_raw(), PixelType::U8x3)
        .context("Invalid source image buffer")?;
    let mut dst_image = FirImage::new(spec.width, spec.height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .context("Resize failed")?;

    let mut tensor = vec![0.0f32; spec.img_floats()];
    normalize_nchw(
        dst_image.buffer(),
        spec.width as usize,
        spec.height as usize,
        &spec,
        &mut tensor,
    );
    Ok(tensor)
}

/// HWC RGB8 -> NCHW f32 with [0,1] scaling + ImageNet standardization.
/// Written as one fused pass; the destination is the caller's tensor.
fn normalize_nchw(pixels: &[u8], width: usize, height: usize, spec: &PreprocessSpec, out: &mut [f32]) {
    let num_pixels = width * height;
    let (m0, m1, m2) = (spec.mean[0], spec.mean[1], spec.mean[2]);
    let (s0, s1, s2) = (spec.std[0], spec.std[1], spec.std[2]);
    for y in 0..height {
        for x in 0..width {
            let src_idx = (y * width + x) * 3;
            let r = pixels[src_idx] as f32 / 255.0;
            let g = pixels[src_idx + 1] as f32 / 255.0;
            let b = pixels[src_idx + 2] as f32 / 255.0;

            let dst_idx = y * width + x;
            out[dst_idx] = (r - m0) / s0;
            out[num_pixels + dst_idx] = (g - m1) / s1;
            out[2 * num_pixels + dst_idx] = (b - m2) / s2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preprocess_output_shape() {
        let config = ModelConfig::vit_small_16();
        let img = DynamicImage::new_rgb8(100, 100);
        let result = preprocess_dynamic_image(&img, &config).unwrap();
        assert_eq!(result.len(), 3 * 518 * 518);
    }

    #[test]
    fn test_preprocess_normalization() {
        let config = ModelConfig::vit_small_16();
        let mut img = DynamicImage::new_rgb8(10, 10);
        for pixel in img.as_mut_rgb8().unwrap().pixels_mut() {
            *pixel = image::Rgb([255, 255, 255]);
        }
        let png = {
            let mut buf = std::io::Cursor::new(Vec::new());
            img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
            buf.into_inner()
        };
        let spec = PreprocessSpec::from_config(&config);
        let result = preprocess_image_with(&png, &spec).unwrap();
        // White pixel R channel: (1.0 - 0.485) / 0.229
        let expected_r = (1.0 - 0.485) / 0.229;
        assert!((result[0] - expected_r).abs() < 0.01);
    }
}
