//! Gallery A/B: pure batch_extract throughput on the gallery sample bytes
//! (no file IO, no cache), split per class and mixed. Isolates the backend
//! pipeline from the app-layer read/cache stages.
//!
//! Usage: cargo run --release -p differ-tauri --example gallery_ab

use std::path::PathBuf;
use std::time::Instant;

use differ_tauri_lib::dinov3::backend::ggml::GgmlBackend;
use differ_tauri_lib::dinov3::InferenceBackend;

fn load_dir(dir: &PathBuf, pred: &dyn Fn(&str, &[u8]) -> bool, max: usize) -> Vec<Vec<u8>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for p in files {
        if out.len() >= max { break; }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let data = std::fs::read(&p).unwrap();
        if pred(&ext, &data) {
            out.push(data);
        }
    }
    out
}

fn bench(name: &str, backend: &GgmlBackend, imgs: &[Vec<u8>]) {
    if imgs.is_empty() { return; }
    let refs: Vec<&[u8]> = imgs.iter().map(|d| d.as_slice()).collect();
    let _ = backend.batch_extract(&refs).expect("warm");
    let t = Instant::now();
    let n = backend.batch_extract(&refs).expect("run").len();
    let dt = t.elapsed().as_secs_f64();
    println!("{:12} {:5} imgs in {:.2} s -> {:7.1} img/s", name, n, dt, n as f64 / dt);
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let gallery = root.join("bench_gallery");
    let model_path = root.join("models").join("dinov3_vits16.bin");

    let mut backend = GgmlBackend::new().with_feature_pool(true);
    backend.load_model(&model_path).expect("load");

    let is_real_png = |_ext: &str, d: &[u8]| {
        (d.starts_with(&[0x89u8, b'P', b'N', b'G']) || _ext == "png" && d.starts_with(b"RIFF") && false)
            && d.starts_with(&[0x89u8, b'P', b'N', b'G'])
    };
    let is_jpeg = |_ext: &str, d: &[u8]| d.len() >= 2 && d[0] == 0xFF && d[1] == 0xD8;

    let pngs = load_dir(&gallery, &is_real_png, 1000);
    let jpgs = load_dir(&gallery, &is_jpeg, 1000);
    println!("gallery sample: {} true pngs, {} jpegs (incl. renamed)", pngs.len(), jpgs.len());

    bench("PNG", &backend, &pngs);
    bench("JPEG", &backend, &jpgs);
    let mut mixed = pngs.clone();
    mixed.extend(jpgs.iter().cloned());
    bench("MIXED", &backend, &mixed);

    // App-layer stages on top of the same bytes, MIXED:
    // 1) + file reads (par_iter fs::read, like the app's read chunks)
    for pass in 0..3 {
        let paths: Vec<PathBuf> = std::fs::read_dir(&gallery).unwrap()
            .filter_map(|e| e.ok().map(|e| e.path())).collect();
        let refs: Vec<Vec<u8>> = {
            use rayon::prelude::*;
            let t = Instant::now();
            let r: Vec<Vec<u8>> = paths.par_iter().map(|p| std::fs::read(p).unwrap()).collect();
            if pass == 2 {
                println!("{:14} {} files in {:.2} s -> {:7.1} img/s (read-only)",
                    "file reads (par)", r.len(), t.elapsed().as_secs_f64(),
                    r.len() as f64 / t.elapsed().as_secs_f64());
            }
            r
        };
        if pass == 2 {
            // Renamed webp/jpeg files exist in the gallery; keep only
            // content signatures the pipeline can decode (like the app).
            let usable: Vec<Vec<u8>> = refs.into_iter()
                .filter(|d| d.starts_with(&[0x89u8, b'P', b'N', b'G']) || (d.len() >= 2 && d[0] == 0xFF && d[1] == 0xD8))
                .collect();
            bench("READ+EXTRACT", &backend, &usable);
        }
    }
}
