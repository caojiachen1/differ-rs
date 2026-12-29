//! Feature parity check: new app-side pipeline (GgmlBackend) vs the crate's
//! original FeatureExtractor pipeline. Cosine of CLS features per image
//! class; ~1.0 expected where decode policy is unchanged, ~0.999+ for the
//! large-progressive class (zune-jpeg routing, the intended change).
//!
//! Usage: cargo run --release -p differ-tauri --example parity_check

use std::path::PathBuf;

use differ_tauri_lib::dinov3::backend::ggml::GgmlBackend;
use differ_tauri_lib::dinov3::InferenceBackend;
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

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let model_path = root.join("models").join("dinov3_vits16.bin");

    // Old pipeline: crate FeatureExtractor at app tier config (256px, B=32).
    let crate_extractor = {
        let cfg = dinov3_ggml::VitConfig {
            input_height: 256,
            input_width: 256,
            max_batch: 32,
            scaled_decode: true,
            jpeg_scan_limit: 0,
            ..dinov3_ggml::VitConfig::vit_small_16()
        };
        dinov3_ggml::FeatureExtractor::load(&model_path, cfg).expect("load crate extractor")
    };
    // New pipeline: app GgmlBackend with pooled CLS features.
    let mut backend = GgmlBackend::new().with_feature_pool(true);
    backend.load_model(&model_path).expect("load backend");

    let sets: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("test (prog ~0.7MP)", load_dir(&root.join("test"), 5)),
        ("bench_img (mixed ~0.7MP)", load_dir(&root.join("bench_img"), 100)),
        ("real12MP baseline", load_dir(&root.join("bench_real_base"), 40)),
        ("real12MP progressive", load_dir(&root.join("bench_real_prog"), 40)),
    ];

    for (name, imgs) in &sets {
        let refs: Vec<&[u8]> = imgs.iter().map(|d| d.as_slice()).collect();
        let old: Vec<Vec<f32>> = crate_extractor.extract_batch_cls(&refs).expect("crate");
        let new: Vec<Vec<f32>> = backend.batch_extract(&refs).expect("app");
        let cos: Vec<f32> = old.iter().zip(new.iter()).map(|(a, b)| cosine(a, b)).collect();
        let mean = cos.iter().sum::<f32>() / cos.len() as f32;
        let min = cos.iter().cloned().fold(f32::INFINITY, f32::min);
        println!("{:28} n={:2}  cosine vs old pipeline: mean {:.6}  min {:.6}", name, imgs.len(), mean, min);

        // A/B throughput on the pooled (GUI) path, alternating order,
        // best of 3 passes (least-noise estimate of sustained capability)
        let (mut best_old, mut best_new) = (0.0f64, 0.0f64);
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let n = crate_extractor.extract_batch_cls(&refs).expect("crate").len();
            best_old = best_old.max(n as f64 / t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            let n = backend.batch_extract(&refs).expect("app").len();
            best_new = best_new.max(n as f64 / t.elapsed().as_secs_f64());
        }
        println!("{:28} crate(pooled): {:7.1} img/s   app(pooled): {:7.1} img/s  ({:+.0}%)",
            name, best_old, best_new, (best_new / best_old - 1.0) * 100.0);
    }
}
