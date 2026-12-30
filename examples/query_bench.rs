//! Time the actual desktop worker on disposable synthetic JPEG libraries.
#![allow(dead_code)]
use differ::services::{Cancellation, image_service};
use std::{fs, sync::Arc, time::Instant};
#[derive(Clone)]
struct Photo {
    path: Arc<str>,
    name: gpui::SharedString,
    score: Option<f32>,
}
#[path = "../src/engine.rs"]
mod engine;
use engine::{Event, Job, Output, Request};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t = tempfile::tempdir_in("target")?;
    let base = t.path().canonicalize()?;

    let (tx, rx) = engine::start();
    let run = |job: Job, folder: &str, lib: &str| {
        let start = Instant::now();
        tx.send(Request {
            cancel: Cancellation::default(),
            folder: folder.into(),
            library: lib.into(),
            recursive: true,
            threshold: 0.90,
            job,
        })
        .unwrap();
        loop {
            if let Event::Finished(res, _, _) = rx.recv_blocking().unwrap() {
                let ms = start.elapsed().as_secs_f64() * 1000.;
                return (ms, res.unwrap());
            }
        }
    };
    println!("model_ms={:.3}", run(Job::Auto, "", "").0);
    let seed = base.join("seed");
    fs::create_dir(&seed)?;
    for i in 0..256u32 {
        let img = image::RgbImage::from_fn(640, 420, |x, y| {
            let dx = x as i32 - (i * 13 % 510 + 64) as i32;
            let dy = y as i32 - (i * 17 % 250 + 65) as i32;
            image::Rgb([
                ((i * 43 + x / 10) % 256) as u8,
                ((i * 71 + y / 4) % 256) as u8,
                if dx * dx + dy * dy < 3025 {
                    250
                } else if y > 250 + (x + i * 17) % 91 {
                    30
                } else {
                    140
                },
            ])
        });
        img.save(seed.join(format!("{i}.jpg")))?;
    }
    let n: usize = std::env::args().nth(1).unwrap_or("10000".into()).parse()?;
    assert!((512..=200000).contains(&n));
    {
        let dst = base.join(format!("target{n}"));
        let src = base.join(format!("external{n}"));
        fs::create_dir(&dst)?;
        fs::create_dir(&src)?;
        for i in 0..n {
            fs::hard_link(
                seed.join(format!("{}.jpg", i % 256)),
                dst.join(format!("image_{i:06}.jpg")),
            )?;
        }
        for i in 0..64 {
            fs::copy(seed.join(format!("{i}.jpg")), src.join(format!("q{i}.jpg")))?;
        }
        let folder = dst.to_str().unwrap();
        let lib = src.to_str().unwrap();
        let search = |i: usize, same: bool| {
            let path = if same {
                dst.join(format!("image_{i:06}.jpg"))
            } else {
                src.join(format!("q{i}.jpg"))
            };
            let (ms, r) = run(
                Job::Search(path.to_str().unwrap().into()),
                folder,
                if same { folder } else { lib },
            );
            let Output::Results(rows, hot) = r else {
                panic!()
            };
            assert_eq!(hot, same || i > 5);
            let rows = rows.iter().collect::<Vec<_>>();
            assert!(rows.windows(2).all(|w| w[0].score >= w[1].score));
            assert!(rows[0].score.unwrap() > 0.99);
            assert_eq!(
                rows.iter()
                    .any(|x| x.name.as_ref() == format!("image_{i:06}.jpg").as_str()),
                !same
            );
            ms
        };
        println!("N={n} first_no_index_ms={:.2}", search(0, false));
        let measure = |label: &str, mut times: Vec<f64>| {
            let first = times[0];
            times.sort_by(f64::total_cmp);
            println!(
                "N={n} {label} first={first:.3} median_ms={:.3} p95={:.3} min={:.3} max={:.3}",
                times[times.len() / 2],
                times[times.len() * 95 / 100],
                times[0],
                times.last().unwrap()
            );
        };
        let mut cold = vec![];
        for i in 1..=5 {
            tx.send(Request {
                cancel: Cancellation::default(),
                folder: folder.into(),
                library: lib.into(),
                recursive: true,
                threshold: 0.90,
                job: Job::Refresh,
            })
            .unwrap();
            cold.push(search(i, false));
        }
        measure("indexed_new_external", cold);
        measure(
            "resident_same",
            (0..61)
                .map(|i| search((i * 3739) % (n - 256).max(1), true))
                .collect(),
        );
        measure(
            "resident_new_external",
            (6..=26).map(|i| search(i, false)).collect(),
        );
        assert_eq!(
            differ::services::cache_service::get_cache_stats(folder)?.cached_count,
            n
        );
        measure(
            "resident_repeat",
            (0..21).map(|_| search(6, false)).collect(),
        );
        fs::write(src.join("q6.jpg"), b"invalid")?;
        tx.send(Request {
            cancel: Cancellation::default(),
            folder: folder.into(),
            library: lib.into(),
            recursive: true,
            threshold: 0.90,
            job: Job::Search(src.join("q6.jpg").to_str().unwrap().into()),
        })?;
        assert!(matches!(rx.recv_blocking()?, Event::Finished(Err(_), _, _)));
        fs::copy(seed.join("6.jpg"), src.join("q6.jpg"))?;
        search(6, false);
        let (ms, r) = run(Job::Extract, lib, lib);
        let Output::Indexed {
            fresh,
            hits,
            skipped,
        } = r
        else {
            panic!()
        };
        println!("src_extract ms={ms:.2} fresh={fresh} hits={hits} skipped={skipped}");
        measure(
            "resident_source_cached",
            (0..41).map(|i| search(27 + i % 37, false)).collect(),
        );
    }
    drop(tx);
    t.close()?;
    Ok(())
}
