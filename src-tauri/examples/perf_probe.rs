//! Stage-by-stage profiling of the DINOv3 extraction pipeline.
//!
//! Sections:
//!   [cpu]  per-stage single-thread cost: scaled JPEG decode, resize
//!          (Lanczos3 vs Bilinear), HWC->NCHW normalize, full preprocess
//!   [mt]   multicore (rayon) preprocess/decode throughput
//!   [gpu]  pure batched-graph time at several max_batch values
//!   [xfer] upload+download overhead around the batched graph
//!   [e2e]  batch_extract_cls end-to-end per image set
//!
//! Usage: cargo run --release -p differ-tauri --example perf_probe

use std::path::PathBuf;
use std::time::Instant;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType as FirPixel, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;
use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn load_dir(dir: &PathBuf, max: usize) -> Vec<Vec<u8>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()),
                Some(ref e) if e == "jpg" || e == "jpeg"
            )
        })
        .collect();
    files.sort();
    files.truncate(max);
    files
        .iter()
        .map(|p| std::fs::read(p).expect("read image"))
        .collect()
}

/// Replicates the crate's scaled decode at a fixed factor (its fn is private).
fn decode_scaled(data: &[u8], factor: ScalingFactor) -> Option<(usize, usize, Vec<u8>)> {
    let mut decompressor = Decompressor::new().ok()?;
    let header = decompressor.read_header(data).ok()?;
    if header.is_lossless {
        return None;
    }
    let w = factor.scale(header.width);
    let h = factor.scale(header.height);
    decompressor.set_scaling_factor(factor).ok()?;
    decompressor.set_fast_upsample(true).ok()?;
    let mut img = turbojpeg::Image {
        pixels: vec![0u8; h * w * 3],
        width: w,
        pitch: w * 3,
        height: h,
        format: PixelFormat::RGB,
    };
    decompressor.decompress(data, img.as_deref_mut()).ok()?;
    Some((img.width, img.height, img.pixels))
}

fn resize_lanczos(pixels: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    let src = FirImage::from_vec_u8(w as u32, h as u32, pixels, FirPixel::U8x3).unwrap();
    let mut dst = FirImage::new(256, 256, FirPixel::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer.resize(&src, &mut dst, Some(&options)).unwrap();
    dst.into_vec()
}

fn resize_bilinear(pixels: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    let src = FirImage::from_vec_u8(w as u32, h as u32, pixels, FirPixel::U8x3).unwrap();
    let mut dst = FirImage::new(256, 256, FirPixel::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Interpolation(FilterType::Bilinear));
    resizer.resize(&src, &mut dst, Some(&options)).unwrap();
    dst.into_vec()
}

/// HWC -> NCHW + ImageNet normalize (same math as preprocessing.rs).
fn normalize_nchw(pixels: &[u8]) -> Vec<f32> {
    let (width, height) = (256usize, 256usize);
    let num_pixels = width * height;
    let mut tensor = vec![0.0f32; 3 * num_pixels];
    for y in 0..height {
        for x in 0..width {
            let src_idx = (y * width + x) * 3;
            let r = pixels[src_idx] as f32 / 255.0;
            let g = pixels[src_idx + 1] as f32 / 255.0;
            let b = pixels[src_idx + 2] as f32 / 255.0;
            let dst_idx = y * width + x;
            tensor[dst_idx] = (r - 0.485) / 0.229;
            tensor[num_pixels + dst_idx] = (g - 0.456) / 0.224;
            tensor[2 * num_pixels + dst_idx] = (b - 0.406) / 0.225;
        }
    }
    tensor
}

fn time_avg<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f(); // warm
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn main() {
    let root = workspace_root();
    let model_path = root.join("models").join("dinov3_vits16.bin");
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];

    let sets: Vec<(String, Vec<Vec<u8>>)> = vec![
        ("test(5)".into(), load_dir(&root.join("test"), 16)),
        ("bench_img(60) ~0.7MP".into(), load_dir(&root.join("bench_img"), 60)),
        ("real12MP(40)".into(), load_dir(&root.join("bench_real_base"), 40)),
    ];

    // ---------------- [cpu] per-stage single-thread ----------------
    println!("=== [cpu] single-thread per-stage, ms/img ===");
    for (name, imgs) in &sets {
        println!("--- {} ---", name);
        let iters = imgs.len().min(20).max(5);
        let d8 = time_avg(|| { let _ = decode_scaled(&imgs[0], ScalingFactor::ONE_EIGHTH); }, iters);
        let d4 = time_avg(|| { let _ = decode_scaled(&imgs[0], ScalingFactor::ONE_QUARTER); }, iters);
        let d2 = time_avg(|| { let _ = decode_scaled(&imgs[0], ScalingFactor::ONE_HALF); }, iters);
        let (w, h, px) = decode_scaled(&imgs[0], ScalingFactor::ONE_HALF).unwrap();
        let rl = time_avg(|| { let _ = resize_lanczos(px.clone(), w, h); }, iters);
        let rb = time_avg(|| { let _ = resize_bilinear(px.clone(), w, h); }, iters);
        let resized = resize_lanczos(px.clone(), w, h);
        let nm = time_avg(|| { let _ = normalize_nchw(&resized); }, iters);
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            image_mean: mean,
            image_std: std,
            max_batch: 32,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        let full = time_avg(|| { let _ = dinov3_ggml::preprocess_image(&imgs[0], &cfg); }, iters);
        println!("  decode 1/8: {:6.2}  1/4: {:6.2}  1/2: {:6.2}", d8, d4, d2);
        println!("  resize {}x{}->256 lanczos: {:5.2}  bilinear: {:5.2}", w, h, rl, rb);
        println!("  normalize+nchw: {:5.2}   full preprocess_image: {:5.2}", nm, full);
    }

    // ---------------- [mt] multicore throughput ----------------
    println!("\n=== [mt] rayon ({} threads) multicore ===", rayon::current_num_threads());
    for (name, imgs) in &sets {
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            image_mean: mean,
            image_std: std,
            max_batch: 32,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        // full preprocess, all images once (warm), then timed passes
        let _: Vec<Vec<f32>> = imgs.par_iter().map(|d| dinov3_ggml::preprocess_image(d, &cfg).unwrap()).collect();
        let passes = (300 / imgs.len()).max(2);
        let t = Instant::now();
        for _ in 0..passes {
            let _: Vec<Vec<f32>> = imgs.par_iter().map(|d| dinov3_ggml::preprocess_image(d, &cfg).unwrap()).collect();
        }
        let per = t.elapsed().as_secs_f64() * 1000.0 / (passes * imgs.len()) as f64;
        println!("  {:24} preprocess: {:7.1} img/s ({:.2} ms/img eff.)", name, 1000.0 / per, per);
    }

    // ---------------- [gpu] batched graph scaling ----------------
    println!("\n=== [gpu] pure batched graph (bench_graph, 256x256) ===");
    for b in [16usize, 32, 64, 128] {
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            image_mean: mean,
            image_std: std,
            max_batch: b,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        let mut model = dinov3_ggml::GgmlVitModel::new(cfg).expect("create");
        model.load_weights(&model_path).expect("load");
        let secs = model.bench_graph(60).expect("bench");
        println!("  B={:3}: {:6.2} ms/forward -> {:7.1} img/s", b, secs * 1000.0, b as f64 / secs);
    }

    // ---------------- [xfer] transfer overhead at B=32 ----------------
    println!("\n=== [xfer] upload+download vs pure graph (B=32) ===");
    {
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            image_mean: mean,
            image_std: std,
            max_batch: 32,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        let mut model = dinov3_ggml::GgmlVitModel::new(cfg).expect("create");
        model.load_weights(&model_path).expect("load");
        let img_floats = 3 * 256 * 256;
        let flat = vec![0.5f32; 32 * img_floats];
        model.infer_batch_cls(&flat, 32).expect("warm");
        let t = Instant::now();
        for _ in 0..30 {
            model.infer_batch_cls(&flat, 32).expect("infer");
        }
        let with_xfer = t.elapsed().as_secs_f64() * 1000.0 / 30.0;
        let graph = model.bench_graph(30).expect("bench") * 1000.0;
        println!("  infer_batch_cls(32): {:6.2} ms   pure graph: {:6.2} ms   xfer+sync: {:6.2} ms",
            with_xfer, graph, with_xfer - graph);
    }

    // ---------------- [e2e] batch_extract_cls ----------------
    println!("\n=== [e2e] batch_extract_cls (app path, B=32) ===");
    {
        use dinov3_ggml::FeatureExtractor;
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            image_mean: mean,
            image_std: std,
            max_batch: 32,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        let extractor = FeatureExtractor::load(&model_path, cfg).expect("load");
        for (name, imgs) in &sets {
            let refs: Vec<&[u8]> = imgs.iter().map(|d| d.as_slice()).collect();
            let _ = extractor.extract_batch_cls(&refs).expect("warm");
            let t = Instant::now();
            let _ = extractor.extract_batch_cls(&refs).expect("run");
            let dt = t.elapsed().as_secs_f64();
            println!("  {:24} {} imgs in {:.2} s -> {:7.1} img/s", name, imgs.len(), dt, imgs.len() as f64 / dt);
        }
    }
}
