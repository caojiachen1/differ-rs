//! Same RGB bytes, weights and batch size. Compare graph replay, host I/O and CLS accuracy.
use anyhow::{ensure, Result};
use dino_rs::Dino;
use dinov3_ggml::{GgmlVitModel, VitConfig};
use std::{path::Path, time::Instant};

fn cosine(x: &[f32], y: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>()
    };
    dot(x, y) / (dot(x, x) * dot(y, y)).sqrt()
}
fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let path = root.join("models/dinov3_vits16.bin");
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let side = args.first().copied().unwrap_or(256);
    let n = args.get(1).copied().unwrap_or(32);
    let cfg = VitConfig {
        input_width: side,
        input_height: side,
        max_batch: n,
        ..VitConfig::vit_small_16()
    };
    let mut gg = GgmlVitModel::new(cfg)?;
    gg.load_weights(&path)?;
    ensure!(gg.max_batch() == n, "unset GGML_VIT_MAX_BATCH");
    let mut rs = Dino::load(&path, side, n)?;
    let mut rgb: Vec<u8> = (0..3 * n * side * side)
        .map(|i| ((i * 31) ^ (i >> 10) ^ (i >> 17)) as u8)
        .collect();
    for i in 0..5.min(n) {
        let file = root.join(format!("test/{}.jpg", i + 1));
        if file.exists() {
            let img = image::open(file)?
                .resize_exact(
                    side as u32,
                    side as u32,
                    image::imageops::FilterType::Lanczos3,
                )
                .into_rgb8();
            rgb[i * side * side * 3..(i + 1) * side * side * 3].copy_from_slice(img.as_raw());
        }
    }
    let mut input = vec![0.; rgb.len()];
    for (x, y) in rgb
        .chunks_exact(3 * side * side)
        .zip(input.chunks_exact_mut(3 * side * side))
    {
        for c in 0..3 {
            for i in 0..side * side {
                y[c * side * side + i] = (x[3 * i + c] as f32 / 255. - [0.485, 0.456, 0.406][c])
                    / [0.229, 0.224, 0.225][c];
            }
        }
    }
    let baseline = gg.infer_batch_cls(&input, n)?;
    let new = rs.infer(&rgb)?;
    let mut min = 1.0f64;
    let mut max = 0.0f64;
    for (i, a) in new.chunks_exact(384).enumerate() {
        let cos = cosine(a, &baseline[i]);
        ensure!(cos.is_finite());
        min = min.min(cos);
        for (j, b) in new.chunks_exact(384).enumerate().take(i) {
            max = max.max((cosine(a, b) - cosine(&baseline[i], &baseline[j])).abs());
        }
    }
    println!("{side} B{n} min cosine {min:.8} max similarity drift {max:.8}");
    let tail = rs.infer(&rgb[..side * side * 3])?;
    ensure!(tail == new[..384] && rs.infer(&[]).is_err());
    let iters = 40;
    for _ in 0..3 {
        let g = n as f64 / gg.bench_graph(iters)?;
        let r = rs.graph_ips(iters)?;
        let t = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(gg.infer_batch_cls(&input, n)?);
        }
        let gx = (n * iters) as f64 / t.elapsed().as_secs_f64();
        let t = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(rs.infer(&rgb)?);
        }
        let rx = (n * iters) as f64 / t.elapsed().as_secs_f64();
        println!("graph GGML {g:.1} Rust {r:.1}  host input -> CLS GGML {gx:.1} Rust {rx:.1}");
    }
    ensure!(min >= 0.999 && max < 0.005);
    Ok(())
}
