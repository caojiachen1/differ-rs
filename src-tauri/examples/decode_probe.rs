//! Decoder comparison: turbojpeg (scaled) vs image-crate (zune-jpeg) vs
//! turbojpeg scan-limit for progressive JPEGs. Finds the fastest decode
//! path per image class (small/large, progressive/baseline).
//!
//! Usage: cargo run --release -p differ-tauri --example decode_probe

use std::path::PathBuf;
use std::time::Instant;

use turbojpeg::{Decompressor, PixelFormat, ScalingFactor};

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
    files.iter().map(|p| std::fs::read(p).expect("read")).collect()
}

fn tj_decode(data: &[u8], factor: ScalingFactor, scan_limit: u32) -> Option<(usize, usize)> {
    let mut d = Decompressor::new().ok()?;
    let header = d.read_header(data).ok()?;
    if header.is_lossless {
        return None;
    }
    let w = factor.scale(header.width);
    let h = factor.scale(header.height);
    d.set_scaling_factor(factor).ok()?;
    d.set_fast_upsample(true).ok()?;
    if scan_limit > 0 {
        d.set_scan_limit(scan_limit).ok()?;
    }
    let mut img = turbojpeg::Image {
        pixels: vec![0u8; h * w * 3],
        width: w,
        pitch: w * 3,
        height: h,
        format: PixelFormat::RGB,
    };
    d.decompress(data, img.as_deref_mut()).ok()?;
    Some((img.width, img.height))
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
    let sets: Vec<(String, Vec<Vec<u8>>)> = vec![
        ("test (prog, ~0.7MP)".into(), load_dir(&root.join("test"), 5)),
        ("bench_img (mixed ~0.7MP)".into(), load_dir(&root.join("bench_img"), 40)),
        ("real12MP baseline".into(), load_dir(&root.join("bench_real_base"), 20)),
        ("real12MP progressive".into(), load_dir(&root.join("bench_real_prog"), 20)),
    ];

    println!("=== decode speed, single-thread ms/img ({} imgs avg) ===", 20);
    for (name, imgs) in &sets {
        println!("--- {} ---", name);
        let n = imgs.len().min(20);
        let sub = &imgs[..n];
        let iters = (60 / n).max(1);

        let t8 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_EIGHTH, 0); }
        }, iters) / n as f64;
        let t4 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_QUARTER, 0); }
        }, iters) / n as f64;
        let t2 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_HALF, 0); }
        }, iters) / n as f64;
        let tfull = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE, 0); }
        }, iters) / n as f64;
        let t8s1 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_EIGHTH, 1); }
        }, iters) / n as f64;
        let t8s2 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_EIGHTH, 2); }
        }, iters) / n as f64;
        let t8s4 = time_avg(|| {
            for d in sub { let _ = tj_decode(d, ScalingFactor::ONE_EIGHTH, 4); }
        }, iters) / n as f64;
        let zune = time_avg(|| {
            for d in sub { let _ = image::load_from_memory(d); }
        }, iters) / n as f64;
        println!("  tj 1/8: {:6.2}  1/4: {:6.2}  1/2: {:6.2}  full: {:6.2}", t8, t4, t2, tfull);
        println!("  tj 1/8 +scan_limit 1/2/4: {:6.2} / {:6.2} / {:6.2}", t8s1, t8s2, t8s4);
        println!("  image crate (zune-jpeg, full): {:6.2}", zune);
    }
}
