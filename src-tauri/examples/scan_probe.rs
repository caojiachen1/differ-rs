//! Progressive-JPEG truncated-scan decode experiment: the jpeglib shim
//! (jpeg_trunc.c) stops entropy decoding after the first N scans and takes
//! the low-frequency image -- the approximation the turbojpeg wrapper's
//! SCANLIMIT cannot express (it rejects instead of truncating).
//!
//! Measures decode speed per scan budget and the Gate-B impact on CLS
//! features (cosine vs full decode).
//!
//! Usage: cargo run --release -p differ-tauri --example scan_probe

use std::path::PathBuf;
use std::time::Instant;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;

fn load_jpegs(dir: &PathBuf, max: usize) -> Vec<Vec<u8>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for p in files {
        if out.len() >= max { break; }
        let data = std::fs::read(&p).unwrap();
        if data.len() >= 2 && data[0] == 0xFF && data[1] == 0xD8 {
            out.push(data);
        }
    }
    out
}

/// Decode a JPEG with turbojpeg at the largest scaled factor covering the
/// target (the pipeline's current fast path). Used both as the reference
/// decode and as the "is this file decodable at all" gate.
fn tj_decode_scaled(data: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};
    let mut dc = Decompressor::new().ok()?;
    let hdr = dc.read_header(data).ok()?;
    for factor in [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF] {
        let w = factor.scale(hdr.width);
        let h = factor.scale(hdr.height);
        if w < 256 || h < 256 { continue; }
        dc.set_scaling_factor(factor).ok()?;
        dc.set_fast_upsample(true).ok()?;
        let mut im = turbojpeg::Image {
            pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
            format: PixelFormat::RGB,
        };
        dc.decompress(data, im.as_deref_mut()).ok()?;
        return Some((w, h, im.pixels));
    }
    None
}

extern "C" {
    fn differ_jpeg_decode_truncated(
        data: *const u8, len: u64, max_scan: i32, tw: i32, th: i32,
        out: *mut *mut u8, out_w: *mut i32, out_h: *mut i32,
    ) -> i32;
    fn differ_jpeg_free(buf: *mut u8);
}

/// Truncated-scan progressive decode via the jpeglib shim. Returns
/// (width, height, RGB8) of the low-frequency approximation.
fn decode_truncated(data: &[u8], max_scan: usize) -> Option<(usize, usize, Vec<u8>)> {
    let mut out: *mut u8 = std::ptr::null_mut();
    let mut w: i32 = 0;
    let mut h: i32 = 0;
    let rc = unsafe {
        differ_jpeg_decode_truncated(
            data.as_ptr(), data.len() as u64, max_scan as i32, 256, 256,
            &mut out, &mut w, &mut h,
        )
    };
    if rc != 0 || out.is_null() {
        if !out.is_null() { unsafe { differ_jpeg_free(out) }; }
        if std::env::var("DIFFER_SHIM_DEBUG").is_ok() {
            eprintln!("[shim] rc={} w={} h={}", rc, w, h);
        }
        return None;
    }
    let size = w as usize * h as usize * 3;
    let buf = unsafe { std::slice::from_raw_parts(out, size).to_vec() };
    unsafe { differ_jpeg_free(out) };
    Some((w as usize, h as usize, buf))
}

fn resize_to_256(w: usize, h: usize, pixels: Vec<u8>) -> Vec<u8> {
    let src = FirImage::from_vec_u8(w as u32, h as u32, pixels, PixelType::U8x3).unwrap();
    let mut dst = FirImage::new(256, 256, PixelType::U8x3);
    Resizer::new().resize(&src, &mut dst,
        Some(&ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))).unwrap();
    dst.into_vec()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

/// HWC RGB8 (256x256) -> NCHW f32 with ImageNet normalization.
fn normalize_into(rgb256: &[u8], out: &mut [f32]) {
    let (width, height) = (256usize, 256usize);
    let num_pixels = width * height;
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..height {
        for x in 0..width {
            let si = (y * width + x) * 3;
            let di = y * width + x;
            out[di] = (rgb256[si] as f32 / 255.0 - mean[0]) / std[0];
            out[num_pixels + di] = (rgb256[si + 1] as f32 / 255.0 - mean[1]) / std[1];
            out[2 * num_pixels + di] = (rgb256[si + 2] as f32 / 255.0 - mean[2]) / std[2];
        }
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let gallery = root.join("bench_gallery");
    let model_path = root.join("models").join("dinov3_vits16.bin");

    let jpgs = load_jpegs(&gallery, 300);
    let prog: Vec<Vec<u8>> = jpgs.into_par_iter()
        .filter(|d| {
            use turbojpeg::Decompressor;
            Decompressor::new().ok()
                .and_then(|mut dc| dc.read_header(d).ok())
                .map(|h| h.is_progressive).unwrap_or(false)
        })
        .collect();
    println!("{} progressive jpegs in sample", prog.len());

    // sanity: shim decodes everything turbojpeg accepts
    let ok = prog.iter().filter(|d| decode_truncated(d, 1).is_some()).count();
    println!("shim decode ok: {}/{}", ok, prog.len());

    // ---- decode speed per scan budget (single-thread, decode+resize) ----
    let n = prog.len().min(40);
    let sub = &prog[..n];
    for max_scan in [1usize, 2, 4, 100] {
        let t = Instant::now();
        for _ in 0..2 {
            for d in sub {
                if let Some((w, h, px)) = decode_truncated(d, max_scan) {
                    let _ = resize_to_256(w, h, px);
                }
            }
        }
        let per = t.elapsed().as_secs_f64() * 1000.0 / 2.0 / n as f64;
        println!("truncated max_scan={:3}: {:7.2} ms/img (decode+resize, 1t)", max_scan, per);
    }
    {
        let t = Instant::now();
        for _ in 0..2 {
            for d in sub {
                if let Some((w, h, px)) = tj_decode_scaled(d) {
                    let _ = resize_to_256(w, h, px);
                }
            }
        }
        let per = t.elapsed().as_secs_f64() * 1000.0 / 2.0 / n as f64;
        println!("turbojpeg full (current): {:7.2} ms/img (decode+resize, 1t)", per);
    }

    // ---- multicore throughput per scan budget ----
    for max_scan in [1usize, 2] {
        let imgs = &prog;
        let _ = imgs.par_iter().map(|d|
            decode_truncated(d, max_scan).map(|(w, h, p)| resize_to_256(w, h, p))
        ).collect::<Vec<_>>();
        let passes = 2;
        let t = Instant::now();
        for _ in 0..passes {
            let _: Vec<Option<Vec<u8>>> = imgs.par_iter().map(|d|
                decode_truncated(d, max_scan).map(|(w, h, p)| resize_to_256(w, h, p))
            ).collect();
        }
        let per = t.elapsed().as_secs_f64() / (passes * imgs.len()) as f64;
        println!("truncated max_scan={} [mt]: {:7.1} img/s (decode+resize)", max_scan, 1.0 / per);
    }

    // ---- Gate B: CLS feature cosine vs current pipeline ----
    let mut model = dinov3_ggml::GgmlVitModel::new(dinov3_ggml::VitConfig {
        input_height: 256, input_width: 256, max_batch: 32,
        ..dinov3_ggml::VitConfig::vit_small_16()
    }).expect("model");
    model.load_weights(&model_path).expect("weights");

    let spec = differ_tauri_lib::dinov3::preprocessing::PreprocessSpec {
        width: 256, height: 256,
        mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225],
        scaled_decode: true,
    };
    let mut ref_feats: Vec<Vec<f32>> = Vec::new();
    for d in &prog {
        let mut input = vec![0.0f32; 3 * 256 * 256];
        differ_tauri_lib::dinov3::preprocessing::preprocess_image_into(d, &spec, &mut input).unwrap();
        let out = model.infer_batch_cls(&input, 1).unwrap();
        ref_feats.push(out.into_iter().next().unwrap());
    }

    for max_scan in [2usize, 4, 6, 8, 12] {
        let mut coss = Vec::new();
        for (i, d) in prog.iter().enumerate() {
            let Some(rgb) = decode_truncated(d, max_scan)
                .map(|(w, h, p)| resize_to_256(w, h, p)) else { continue };
            let mut input = vec![0.0f32; 3 * 256 * 256];
            normalize_into(&rgb, &mut input);
            let out = model.infer_batch_cls(&input, 1).unwrap();
            let f = out.into_iter().next().unwrap();
            coss.push(cosine(&f, &ref_feats[i]));
        }
        let mean = coss.iter().sum::<f32>() / coss.len() as f32;
        let min = coss.iter().cloned().fold(f32::INFINITY, f32::min);
        println!("Gate B max_scan={}: mean cosine {:.6}  min {:.6}  (n={})", max_scan, mean, min, coss.len());
    }
}
