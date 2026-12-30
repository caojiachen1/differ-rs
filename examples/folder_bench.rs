//! Read-only folder timing. Feature writes go to a fresh temporary database.
//! Usage: folder_bench <folder> [limit] [rounds]
use differ::{
    model::{create_backend, resolve_model_path},
    services::{cache_service, image_service, similarity_service},
};
use std::time::Instant;
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let folder = args.get(1).ok_or("missing benchmark folder")?;
    let limit = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096usize);
    let rounds = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1usize);
    let kind = "rust-cuda";
    let load = Instant::now();
    let model = create_backend(kind, &resolve_model_path(kind, None)?)?;
    println!("model_ms={:.1}", load.elapsed().as_secs_f64() * 1000.);
    for _ in 0..rounds {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let t = Instant::now();
        let mut entries = image_service::scan_folder(folder, true).map_err(|_| "scan failed")?;
        println!(
            "scan_count={} scan_ms={:.2}",
            entries.len(),
            t.elapsed().as_secs_f64() * 1000.
        );
        entries.truncate(limit);
        let n = entries.len();
        let start = Instant::now();
        let mut last = 0;
        let mut last_time = 0.;
        let (items, hits, misses) = similarity_service::extract_entries_with_progress(
            model.as_ref(),
            tmp.path().to_str().unwrap(),
            entries,
            |p| {
                if p.cache_misses > 0
                    && (last == 0 || p.cache_misses - last >= 340 || p.processed == p.total)
                {
                    let now = start.elapsed().as_secs_f64();
                    println!(
                        "done={} segment_ips={:.0} elapsed_ms={:.1} rolling_ips={:.0}",
                        p.processed,
                        (p.cache_misses - last) as f64 / (now - last_time),
                        now * 1000.,
                        p.images_per_second
                    );
                    last_time = now;
                    last = p.cache_misses;
                }
            },
        )
        .map_err(|_| "extraction failed")?;
        let secs = start.elapsed().as_secs_f64();
        let total_secs = t.elapsed().as_secs_f64();
        // The application can keep running after a cache-write error. Never
        // report a successful benchmark in that case, or count cache hits.
        let stored = cache_service::get_cache_stats(tmp.path().to_str().unwrap())
            .map_err(|_| "cache verification failed")?
            .cached_count;
        if hits != 0 || stored != misses || items.len() != misses {
            return Err(format!(
                "incomplete benchmark (hits={hits}, stored={stored}, fresh={misses})"
            ));
        }
        println!(
            "success={} skipped={} hits={} seconds={:.3} new_ips={:.1} total_ips={:.1} stored={stored}",
            items.len(),
            n - items.len(),
            hits,
            secs,
            misses as f64 / secs,
            misses as f64 / total_secs
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use differ::services::Cancellation;
    use differ::services::similarity_service::extract_features_for_folder_with_progress;

    #[test]
    #[ignore = "requires local ViT-S/16 weights and CUDA"]
    fn cancel_restart_and_reuse_written_batches() -> Result<(), String> {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().to_str().unwrap();
        let model = create_backend("rust-cuda", &resolve_model_path("rust-cuda", None)?)?;
        let group = model.stream_batch_size().unwrap();
        let n = 3 * group + 192;
        let first = tmp.path().join("0.jpg");
        image::RgbImage::from_pixel(128, 96, image::Rgb([20, 80, 160]))
            .save(&first)
            .unwrap();
        for i in 1..n {
            std::fs::copy(&first, tmp.path().join(format!("{i}.jpg"))).unwrap();
        }
        let stop = Cancellation::default();
        let entries = image_service::scan_folder(folder, false)?;
        let partial =
            similarity_service::extract_cancellable(model.as_ref(), folder, entries, &stop, |p| {
                if p.cache_misses > 0 {
                    stop.cancel();
                }
            });
        assert_eq!(partial.unwrap_err(), "已取消");
        let stats = cache_service::get_cache_stats(folder)?;
        assert_eq!(stats.precision, cache_service::Precision::Int8);
        assert_eq!(stats.cached_count, group);
        let (rows, hits, fresh) =
            extract_features_for_folder_with_progress(model.as_ref(), folder, false, |_| {})?;
        assert_eq!((rows.len(), hits, fresh), (n, group, n - group));
        assert_eq!(cache_service::get_cache_stats(folder)?.cached_count, n);
        let search = Cancellation::default();
        let result = similarity_service::search_cancellable(
            model.as_ref(),
            first.to_str().unwrap(),
            folder,
            false,
            0.5,
            &search,
            |_| search.cancel(),
        );
        assert_eq!(result.err().as_deref(), Some("已取消"));
        let compare = Cancellation::default();
        let result = similarity_service::compare_cancellable(
            model.as_ref(),
            folder,
            folder,
            false,
            0.5,
            &compare,
            |_| compare.cancel(),
        );
        assert_eq!(result.err().as_deref(), Some("已取消"));
        assert_eq!(cache_service::get_cache_stats(folder)?.cached_count, n);
        Ok(())
    }

    #[test]
    #[ignore = "requires local ViT-S/16 weights and CUDA"]
    fn mixed_cache_and_broken_input() -> Result<(), String> {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().to_str().unwrap();
        // The cache-hit comparison below requires a bit-exact round trip.
        cache_service::apply_precision(folder, Precision::Fp32)?;
        let model = create_backend("rust-cuda", &resolve_model_path("rust-cuda", None)?)?;
        let save = |n: u8| {
            let path = tmp.path().join(format!("{n:03}.png"));
            image::RgbImage::from_pixel(64, 32, image::Rgb([n, 0, 180]))
                .save(path)
                .unwrap()
        };
        for i in 0..49 {
            save(i);
        }
        let (first, hits, misses) =
            extract_features_for_folder_with_progress(model.as_ref(), folder, false, |_| {})?;
        assert_eq!((first.len(), hits, misses), (49, 0, 49));
        std::fs::write(tmp.path().join("broken.jpg"), b"invalid").unwrap();
        save(50);
        let mut last = None;
        let (second, hits, misses) =
            extract_features_for_folder_with_progress(model.as_ref(), folder, false, |p| {
                last = Some(p)
            })?;
        assert_eq!((second.len(), hits, misses), (50, 49, 1));
        let p = last.unwrap();
        assert_eq!(
            (p.total, p.processed, p.cache_misses, p.cache_hits),
            (51, 51, 1, 49)
        );
        assert!((p.images_per_second * p.elapsed_secs - 1.).abs() < 0.01);
        assert!(
            second
                .iter()
                .take(49)
                .zip(&first)
                .all(|(a, b)| a.0.path == b.0.path && a.1 == b.1)
        );
        assert_eq!(second.last().unwrap().0.file_name, "050.png");

        // Reopen the same generated library at each precision. A downgrade
        // reuses the stored descriptors. An upgrade must run inference again.
        use cache_service::Precision;
        for mode in [Precision::Fp16, Precision::Int8, Precision::Fp32] {
            cache_service::apply_precision(folder, mode)?;
            let expected_pending = if mode == Precision::Fp32 { 50 } else { 0 };
            assert_eq!(
                cache_service::get_cache_stats(folder)?.pending,
                expected_pending
            );
            let (items, hits, fresh) =
                extract_features_for_folder_with_progress(model.as_ref(), folder, false, |_| {})?;
            assert_eq!(
                (items.len(), hits, fresh),
                (50, 50 - expected_pending, expected_pending)
            );
            for ((a, av), (b, bv)) in items.iter().zip(&second) {
                assert_eq!(a.path, b.path);
                assert!(differ::dinov3::cosine_similarity(av, bv) > 0.999);
            }
            let stats = cache_service::get_cache_stats(folder)?;
            assert_eq!(
                (stats.precision, stats.cached_count, stats.pending),
                (mode, 50, 0)
            );
        }
        Ok(())
    }
}
