//! Multicore scaling probe: pure decode vs decode+resize vs full preprocess,
//! per image class. Tells whether poor parallel efficiency comes from the
//! decoder itself (allocator, thread contention) or the pipeline assembly.
//!
//! Usage: cargo run --release -p differ-tauri --example scaling_probe

use std::path::PathBuf;
use std::time::Instant;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;
use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};

fn load_dir(dir: &PathBuf, pred: &dyn Fn(&[u8]) -> bool, max: usize) -> Vec<Vec<u8>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for p in files {
        if out.len() >= max { break; }
        let data = std::fs::read(&p).unwrap();
        if pred(&data) { out.push(data); }
    }
    out
}

fn rate<F: Fn() + Sync + Send>(f: F, n: usize, passes: usize) -> f64 {
    f(); // warm
    let t = Instant::now();
    for _ in 0..passes { f(); }
    (n * passes) as f64 / t.elapsed().as_secs_f64()
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let gallery = root.join("bench_gallery");

    let jpgs = load_dir(&gallery, &|d| d.len() >= 2 && d[0] == 0xFF && d[1] == 0xD8, 400);
    let pngs = load_dir(&gallery, &|d| d.starts_with(&[0x89u8, b'P', b'N', b'G']), 400);
    println!("threads={}  jpgs={} pngs={}", rayon::current_num_threads(), jpgs.len(), pngs.len());

    // ---- JPEG: pure scaled decode ----
    let jdec = rate(|| {
        let _: Vec<Vec<u8>> = jpgs.par_iter().map(|d| {
            let mut dc = Decompressor::new().unwrap();
            let hdr = dc.read_header(d).unwrap();
            for factor in [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF] {
                let w = factor.scale(hdr.width);
                let h = factor.scale(hdr.height);
                if w < 256 || h < 256 { continue; }
                dc.set_scaling_factor(factor).unwrap();
                dc.set_fast_upsample(true).unwrap();
                let mut im = turbojpeg::Image {
                    pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                    format: PixelFormat::RGB,
                };
                dc.decompress(d, im.as_deref_mut()).unwrap();
                return im.pixels;
            }
            let w = hdr.width; let h = hdr.height;
            dc.set_scaling_factor(ScalingFactor::ONE).unwrap();
            dc.set_fast_upsample(true).unwrap();
            let mut im = turbojpeg::Image {
                pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                format: PixelFormat::RGB,
            };
            dc.decompress(d, im.as_deref_mut()).unwrap();
            im.pixels
        }).collect();
    }, jpgs.len(), 3);
    println!("JPEG pure decode [mt]:        {:7.1} img/s", jdec);

    // ---- JPEG: decode + Lanczos3 resize ----
    let jdr = rate(|| {
        let _: Vec<Vec<u8>> = jpgs.par_iter().map(|d| {
            let mut dc = Decompressor::new().unwrap();
            let hdr = dc.read_header(d).unwrap();
            for factor in [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF] {
                let w = factor.scale(hdr.width);
                let h = factor.scale(hdr.height);
                if w < 256 || h < 256 { continue; }
                dc.set_scaling_factor(factor).unwrap();
                dc.set_fast_upsample(true).unwrap();
                let mut im = turbojpeg::Image {
                    pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                    format: PixelFormat::RGB,
                };
                dc.decompress(d, im.as_deref_mut()).unwrap();
                let src = FirImage::from_vec_u8(w as u32, h as u32, im.pixels, PixelType::U8x3).unwrap();
                let mut dst = FirImage::new(256, 256, PixelType::U8x3);
                Resizer::new().resize(&src, &mut dst,
                    Some(&ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))).unwrap();
                return dst.into_vec();
            }
            let w = hdr.width; let h = hdr.height;
            dc.set_scaling_factor(ScalingFactor::ONE).unwrap();
            dc.set_fast_upsample(true).unwrap();
            let mut im = turbojpeg::Image {
                pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                format: PixelFormat::RGB,
            };
            dc.decompress(d, im.as_deref_mut()).unwrap();
            let src = FirImage::from_vec_u8(w as u32, h as u32, im.pixels, PixelType::U8x3).unwrap();
            let mut dst = FirImage::new(256, 256, PixelType::U8x3);
            Resizer::new().resize(&src, &mut dst,
                Some(&ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))).unwrap();
            dst.into_vec()
        }).collect();
    }, jpgs.len(), 3);
    println!("JPEG decode+resize [mt]:      {:7.1} img/s", jdr);

    // ---- PNG: pure decode (png crate) ----
    let pdec = rate(|| {
        let _: Vec<Vec<u8>> = pngs.par_iter().map(|d| {
            let dec = png::Decoder::new(std::io::Cursor::new(d));
            let mut r = dec.read_info().unwrap();
            let mut buf = vec![0u8; r.output_buffer_size()];
            r.next_frame(&mut buf).unwrap();
            buf
        }).collect();
    }, pngs.len(), 3);
    println!("PNG pure decode [mt]:         {:7.1} img/s", pdec);

    // ---- PNG: decode + resize ----
    let pdr = rate(|| {
        let _: Vec<Vec<u8>> = pngs.par_iter().map(|d| {
            let dec = png::Decoder::new(std::io::Cursor::new(d));
            let mut r = dec.read_info().unwrap();
            let mut buf = vec![0u8; r.output_buffer_size()];
            r.next_frame(&mut buf).unwrap();
            let info = r.info();
            let (w, h) = (info.width, info.height);
            let src = FirImage::from_vec_u8(w, h, buf, PixelType::U8x3).unwrap();
            let mut dst = FirImage::new(256, 256, PixelType::U8x3);
            Resizer::new().resize(&src, &mut dst,
                Some(&ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))).unwrap();
            dst.into_vec()
        }).collect();
    }, pngs.len(), 3);
    println!("PNG decode+resize [mt]:       {:7.1} img/s", pdr);

    // ---- JPEG progressive: zune-jpeg single vs turbojpeg single (decode only) ----
    {
        let n = jpgs.len().min(50);
        let sub = &jpgs[..n];
        let iters = 2;
        let zt = {
            let mut total = 0.0;
            // warm
            for d in sub { let _ = image::load_from_memory(d); }
            let t = Instant::now();
            for _ in 0..iters {
                for d in sub { let _ = image::load_from_memory(d); }
            }
            total += t.elapsed().as_secs_f64();
            total / (iters * n) as f64 * 1000.0
        };
        let tt = {
            for d in sub {
                let mut dc = Decompressor::new().unwrap();
                let hdr = dc.read_header(d).unwrap();
                dc.set_scaling_factor(ScalingFactor::ONE_EIGHTH).unwrap();
                dc.set_fast_upsample(true).unwrap();
                let w = ScalingFactor::ONE_EIGHTH.scale(hdr.width);
                let h = ScalingFactor::ONE_EIGHTH.scale(hdr.height);
                let mut im = turbojpeg::Image { pixels: vec![0u8; h*w*3], width: w, pitch: w*3, height: h, format: PixelFormat::RGB };
                dc.decompress(d, im.as_deref_mut()).unwrap();
            }
            let t = Instant::now();
            for _ in 0..iters {
                for d in sub {
                    let mut dc = Decompressor::new().unwrap();
                    let hdr = dc.read_header(d).unwrap();
                    dc.set_scaling_factor(ScalingFactor::ONE_EIGHTH).unwrap();
                    dc.set_fast_upsample(true).unwrap();
                    let w = ScalingFactor::ONE_EIGHTH.scale(hdr.width);
                    let h = ScalingFactor::ONE_EIGHTH.scale(hdr.height);
                    let mut im = turbojpeg::Image { pixels: vec![0u8; h*w*3], width: w, pitch: w*3, height: h, format: PixelFormat::RGB };
                    dc.decompress(d, im.as_deref_mut()).unwrap();
                }
            }
            t.elapsed().as_secs_f64() / (iters * n) as f64 * 1000.0
        };
        println!("JPEG single-thread: zune(full-res) {:6.2} ms  turbojpeg(1/8) {:6.2} ms", zt, tt);
    }

    // ---- rayon pool sizing experiment for JPEG decode ----
    for threads in [8usize, 12, 16] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let r = pool.install(|| rate(|| {
            let _: Vec<Vec<u8>> = jpgs.par_iter().map(|d| {
                let mut dc = Decompressor::new().unwrap();
                let hdr = dc.read_header(d).unwrap();
                for factor in [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF] {
                    let w = factor.scale(hdr.width);
                    let h = factor.scale(hdr.height);
                    if w < 256 || h < 256 { continue; }
                    dc.set_scaling_factor(factor).unwrap();
                    dc.set_fast_upsample(true).unwrap();
                    let mut im = turbojpeg::Image {
                        pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                        format: PixelFormat::RGB,
                    };
                    dc.decompress(d, im.as_deref_mut()).unwrap();
                    return im.pixels;
                }
                let w = hdr.width; let h = hdr.height;
                dc.set_scaling_factor(ScalingFactor::ONE).unwrap();
                dc.set_fast_upsample(true).unwrap();
                let mut im = turbojpeg::Image {
                    pixels: vec![0u8; h * w * 3], width: w, pitch: w * 3, height: h,
                    format: PixelFormat::RGB,
                };
                dc.decompress(d, im.as_deref_mut()).unwrap();
                im.pixels
            }).collect();
        }, jpgs.len(), 3));
        println!("JPEG pure decode [mt threads={:2}]: {:7.1} img/s", threads, r);
    }
}
