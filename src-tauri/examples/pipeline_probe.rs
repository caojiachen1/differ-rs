//! Pipeline sweep: crate extract_batch_cls (chunk=32, depth 2, extend-copy)
//! vs a custom app-side pipeline at several inner chunk sizes and depths.
//! Measures end-to-end img/s (preprocess + GPU) on the same image sets.
//!
//! Usage: cargo run --release -p differ-tauri --example pipeline_probe

use anyhow::{Context, Result};

use std::path::PathBuf;
use std::time::Instant;

use dinov3_ggml::{GgmlVitModel, VitConfig};
use rayon::prelude::*;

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

fn cfg() -> VitConfig {
    VitConfig {
        input_height: 256,
        input_width: 256,
        max_batch: 32,
        scaled_decode: true,
        jpeg_scan_limit: 0,
        ..VitConfig::vit_small_16()
    }
}

/// Custom pipeline: preprocess in rayon-sized chunks, write results into a
/// flat buffer (extend), ship to consumer thread running batched inference.
fn custom_pipeline(
    model: &GgmlVitModel,
    cfg: &VitConfig,
    images: &[&[u8]],
    chunk_size: usize,
    depth: usize,
) -> usize {
    let img_floats = 3 * cfg.input_height * cfg.input_width;
    let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, anyhow::Result<Vec<f32>>)>(depth);
    std::thread::scope(|s| {
        s.spawn(move || {
            for chunk in images.chunks(chunk_size) {
                let pre: Vec<anyhow::Result<Vec<f32>>> = chunk
                    .par_iter()
                    .map(|img| dinov3_ggml::preprocess_image(img, cfg).context("preprocess"))
                    .collect();
                let mut flat = Vec::with_capacity(chunk.len() * img_floats);
                let mut result: anyhow::Result<Vec<f32>> = Ok(Vec::new());
                for p in pre {
                    match p {
                        Ok(v) => flat.extend_from_slice(&v),
                        Err(e) => { result = Err(e); break; }
                    }
                }
                if result.is_ok() {
                    result = Ok(flat);
                }
                let failed = result.is_err();
                if tx.send((chunk.len(), result)).is_err() || failed {
                    return;
                }
            }
        });
        let mut count = 0usize;
        for (n, flat) in rx {
            let flat = flat.expect("preprocess error");
            let out = model.infer_batch_cls(&flat, n).expect("infer");
            count += out.len();
        }
        count
    })
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let model_path = root.join("models").join("dinov3_vits16.bin");
    let cfg = cfg();

    let mut backend = dinov3_ggml::FeatureExtractor::load(&model_path, cfg.clone()).expect("load");
    let model = { let mut m = GgmlVitModel::new(cfg.clone()).expect("create"); m.load_weights(&model_path).expect("load"); m };

    let mut sets: Vec<(String, Vec<Vec<u8>>)> = vec![
        ("bench_img(200)".into(), load_dir(&root.join("bench_img"), 200)),
        ("real12MP(100)".into(), load_dir(&root.join("bench_real_base"), 100)),
    ];

    println!("=== pipeline sweep (B=32 graph, no scan_limit) ===");
    for (name, imgs) in &mut sets {
        // dedupe repeat reads so memory stays sane
        imgs.truncate(100);
        let refs: Vec<&[u8]> = imgs.iter().map(|d| d.as_slice()).collect();
        println!("--- {} ({} imgs) ---", name, refs.len());

        // warm
        let _ = backend.extract_batch_cls(&refs).expect("crate warm");

        for pass in 0..2 {
            let t = Instant::now();
            let n = backend.extract_batch_cls(&refs).expect("crate run").len();
            let dt = t.elapsed().as_secs_f64();
            if pass == 1 {
                println!("  crate (chunk=32, depth=2):   {:7.1} img/s", n as f64 / dt);
            }
        }

        for &(chunk, depth) in &[(64usize, 2), (128, 2), (128, 3), (256, 2), (32, 3)] {
            let _ = custom_pipeline(&model, &cfg, &refs, chunk, depth);
            let t = Instant::now();
            let n = custom_pipeline(&model, &cfg, &refs, chunk, depth);
            let dt = t.elapsed().as_secs_f64();
            println!("  custom chunk={:3} depth={}: {:7.1} img/s", chunk, depth, n as f64 / dt);
        }
    }
}

