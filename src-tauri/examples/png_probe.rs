//! PNG-path probe: per-stage cost of the current (image-crate) pipeline on
//! the gallery PNG sample, plus decoder alternatives. Read-only on the
//! gallery; run over bench_gallery sample copies.
//!
//! Usage: cargo run --release -p differ-tauri --example png_probe

use std::path::PathBuf;
use std::time::Instant;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;

fn load_dir(dir: &PathBuf, exts: &[&str], max: usize) -> Vec<Vec<u8>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()),
                Some(ref e) if exts.contains(&e.as_str())
            )
        })
        .collect();
    files.sort();
    files.truncate(max);
    files.iter().map(|p| std::fs::read(p).expect("read")).collect()
}

fn time_avg<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let gallery = root.join("bench_gallery");

    let pngs = load_dir(&gallery, &["png"], 200);
    let jpgs = load_dir(&gallery, &["jpg", "jpeg"], 200);
    println!("=== gallery sample: {} pngs, {} jpgs ===", pngs.len(), jpgs.len());

    // --- single-thread per-stage on PNG ---
    if !pngs.is_empty() {
        let n = pngs.len().min(30);
        let sub = &pngs[..n];
        let iters = (90 / n).max(1);
        let dec = time_avg(|| {
            for d in sub { let _ = image::load_from_memory(d).unwrap(); }
        }, iters) / n as f64;
        let img = image::load_from_memory(&pngs[0]).unwrap();
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width(), rgb.height());
        let has_alpha = img.color().has_alpha();
        let rl = time_avg(|| {
            let src = FirImage::from_vec_u8(w, h, rgb.as_raw().clone(), PixelType::U8x3).unwrap();
            let mut dst = FirImage::new(256, 256, PixelType::U8x3);
            Resizer::new().resize(&src, &mut dst,
                Some(&ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))).unwrap();
        }, iters);
        // RGBA variant cost (PNGs often carry alpha; to_rgb8 blends)
        let dec_rgba = time_avg(|| {
            for d in sub { let _ = image::load_from_memory(d).unwrap().to_rgba8(); }
        }, iters) / n as f64;
        println!("PNG ({}x{}, alpha={}): image-crate decode {:6.2} ms  (to_rgba8 variant {:6.2})  resize {:6.2} ms",
            w, h, has_alpha, dec, dec_rgba, rl);

        // png crate direct: header check (is it interlaced? bit depth?)
        let decoder = png::Decoder::new(std::io::Cursor::new(&pngs[0]));
        let reader = decoder.read_info().unwrap();
        println!("PNG info: {}x{} bit_depth={:?} interlaced={}", reader.info().width, reader.info().height,
            reader.info().bit_depth, reader.info().interlaced);

        // --- decoder A/B: png 0.17 (current) vs png 0.18 vs zune-png ---
        // Only true-PNG signatures (the gallery contains renamed webp/jpeg).
        let real: Vec<&Vec<u8>> = sub.iter().filter(|d| d.starts_with(&[0x89u8, b'P', b'N', b'G'])).collect();
        let nreal = real.len();
        let p17 = time_avg(|| {
            for d in &real {
                let dec = png::Decoder::new(std::io::Cursor::new(*d));
                let mut r = dec.read_info().unwrap();
                let mut buf = vec![0u8; r.output_buffer_size()];
                let _ = r.next_frame(&mut buf).unwrap();
            }
        }, iters) / nreal as f64;
        let p18 = time_avg(|| {
            for d in &real {
                let dec = png18::Decoder::new(std::io::Cursor::new(*d));
                let mut r = dec.read_info().unwrap();
                let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
                let _ = r.next_frame(&mut buf).unwrap();
            }
        }, iters) / nreal as f64;
        let zp = time_avg(|| {
            for d in &real {
                let mut dec = zune_png::PngDecoder::new(std::io::Cursor::new(*d));
                let _ = dec.decode().unwrap();
            }
        }, iters) / nreal as f64;
        let spr = time_avg(|| {
            for d in &real {
                let mut dec = zune_png::PngDecoder::new(std::io::Cursor::new(*d));
                let _ = dec.decode_raw().unwrap();
            }
        }, iters) / nreal as f64;
        println!("PNG decode A/B ({} true pngs): png0.17 {:6.2}  png0.18 {:6.2}  zune(decode) {:6.2}  zune(decode_raw) {:6.2} ms",
            nreal, p17, p18, zp, spr);
    }

    // --- single-thread per-stage on JPEG (progressive, gallery class) ---
    if !jpgs.is_empty() {
        let n = jpgs.len().min(30);
        let sub = &jpgs[..n];
        let iters = (90 / n).max(1);
        use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};
        let dec = time_avg(|| {
            for d in sub {
                let mut dc = Decompressor::new().unwrap();
                let hdr = dc.read_header(d).unwrap();
                dc.set_scaling_factor(ScalingFactor::ONE_EIGHTH).unwrap();
                dc.set_fast_upsample(true).unwrap();
                let w = ScalingFactor::ONE_EIGHTH.scale(hdr.width);
                let h = ScalingFactor::ONE_EIGHTH.scale(hdr.height);
                let mut im = turbojpeg::Image {
                    pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                    format: PixelFormat::RGB,
                };
                dc.decompress(d, im.as_deref_mut()).unwrap();
            }
        }, iters) / n as f64;
        let img = image::load_from_memory(&jpgs[0]).unwrap();
        let (w, h) = (img.width(), img.height());
        println!("JPEG ({}x{}): turbojpeg-1/8 decode {:6.2} ms", w, h, dec);
    }

    // --- multicore preprocess throughput per class (current app pipeline) ---
    let spec = differ_tauri_lib::dinov3::preprocessing::PreprocessSpec {
        width: 256, height: 256,
        mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225],
        scaled_decode: true,
    };
    for (name, imgs) in [("PNG", &pngs), ("JPG", &jpgs)] {
        if imgs.is_empty() { continue; }
        let _: Vec<()> = imgs.par_iter().map(|d| {
            let mut out = vec![0.0f32; 3 * 256 * 256];
            let _ = differ_tauri_lib::dinov3::preprocessing::preprocess_image_into(d, &spec, &mut out);
        }).collect();
        let passes = (600 / imgs.len()).max(2);
        let t = Instant::now();
        for _ in 0..passes {
            let _: Vec<()> = imgs.par_iter().map(|d| {
                let mut out = vec![0.0f32; 3 * 256 * 256];
                let _ = differ_tauri_lib::dinov3::preprocessing::preprocess_image_into(d, &spec, &mut out);
            }).collect();
        }
        let per = t.elapsed().as_secs_f64() * 1000.0 / (passes * imgs.len()) as f64;
        println!("[mt] {} preprocess: {:7.1} img/s ({:.2} ms/img eff.)", name, 1000.0 / per, per);
    }
}
