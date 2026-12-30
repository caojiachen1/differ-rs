use anyhow::Result;
use dino_rs::Dino;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
    let args: Vec<_> = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    let side = args.first().copied().unwrap_or(256);
    let batches = if args.len() > 1 {
        &args[1..]
    } else {
        &[32][..]
    };
    for &n in batches {
        let mut engine = Dino::load(&path, side, n)?;
        let rgb: Vec<u8> = (0..3 * n * side * side)
            .map(|i| ((i * 31) ^ (i >> 10)) as u8)
            .collect();
        let v = engine.infer(&rgb)?;
        assert!(v.iter().all(|f| f.is_finite()));
        let iters = 40;
        let gpu = engine.graph_ips(iters)?;
        let t = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(engine.infer(&rgb)?);
        }
        println!(
            "{side} B{n} graph {gpu:.1} img/s, RGB->CLS {:.1} img/s",
            n as f64 * iters as f64 / t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
