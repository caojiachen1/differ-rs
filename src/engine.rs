//! One owner for the CUDA context and feature snapshots. The GUI never waits on a model lock.
use super::Photo;
use differ::{
    dinov3::InferenceBackend,
    model::{create_backend, download_model_for_backend, resolve_model_path},
    services::{Cancellation, cache_service as cache, similarity_service as sim},
    state::{CacheStats, FolderSnapshot, ProgressInfo, SimilarityResult, store_snapshot},
};
use std::{
    collections::HashMap,
    sync::mpsc,
    time::{Duration, Instant},
};

pub enum Job {
    Auto,
    Load(&'static str, Option<String>),
    Refresh,
    Clear,
    ApplyCache(cache::Precision),
    CompactCache,
    Extract,
    Search(String),
    Compare(String),
}

pub struct Request {
    pub cancel: Cancellation,
    pub folder: String,
    pub library: String,
    pub recursive: bool,
    pub threshold: f32,
    pub job: Job,
}

pub enum Output {
    Model(&'static str),
    Done(String),
    Indexed {
        hits: usize,
        fresh: usize,
        skipped: usize,
    },
    Results(Vec<Photo>, bool),
}

impl Output {
    // Convert paths to shared storage on the worker even for very large result sets.
    fn results(results: Vec<SimilarityResult>, hot: bool) -> Self {
        let photos = results
            .into_iter()
            .map(|r| Photo {
                path: r.path.into(),
                name: r.file_name.into(),
                score: Some(r.similarity),
            })
            .collect();
        Self::Results(photos, hot)
    }
}

pub enum Event {
    Progress(ProgressInfo),
    Finished(Result<Output, String>, Duration, Option<CacheStats>),
}

#[derive(Default)]
struct Engine {
    model: Option<Box<dyn InferenceBackend>>,
    snapshots: HashMap<String, FolderSnapshot>,
}

impl Engine {
    fn load(
        &mut self,
        kind: &'static str,
        path: Option<&str>,
        fetch: bool,
    ) -> Result<Output, String> {
        let resolved = match resolve_model_path(kind, path) {
            Err(_) if fetch && path.is_none() => download_model_for_backend(kind)?,
            result => result?,
        };
        self.model = Some(create_backend(kind, &resolved)?);
        self.snapshots.clear();
        Ok(Output::Model(kind))
    }

    fn run(&mut self, req: &Request, progress: impl FnMut(ProgressInfo)) -> Result<Output, String> {
        let folder = &req.folder;
        let cancel = &req.cancel;
        cancel.check()?;
        match &req.job {
            Job::Auto => return self.load("rust-cuda", None, false),
            Job::Load(kind, path) => return self.load(kind, path.as_deref(), true),

            Job::ApplyCache(mode) => {
                self.snapshots.clear();
                let before = cache::get_cache_stats(folder)?.cache_size_bytes;
                cache::apply_precision(folder, *mode)?;
                let stats = cache::get_cache_stats(folder)?;
                let msg = if stats.pending > 0 {
                    format!(
                        "已切换到 {}，请重新提取 {} 张特征",
                        mode.label(),
                        stats.pending
                    )
                } else if before > stats.cache_size_bytes {
                    format!(
                        "已应用 {}，{:.2} → {:.2} MiB，节省 {:.1}%",
                        mode.label(),
                        before as f64 / 1048576.,
                        stats.cache_size_bytes as f64 / 1048576.,
                        (before - stats.cache_size_bytes) as f64 * 100. / before as f64
                    )
                } else {
                    format!(
                        "已应用 {}，缓存 {:.2} MiB",
                        mode.label(),
                        stats.cache_size_bytes as f64 / 1048576.
                    )
                };
                return Ok(Output::Done(msg));
            }
            Job::CompactCache => {
                self.snapshots.clear();
                let removed = cache::prune_missing(folder, None)?;
                return Ok(Output::Done(format!(
                    "已清理 {removed} 条失效记录并压实缓存"
                )));
            }
            Job::Clear => {
                cache::clear_cache(folder)?;
                self.snapshots.clear();
                return Ok(Output::Done("当前文件夹的特征缓存已清除".into()));
            }
            _ => {}
        }
        let backend = self.model.as_deref().ok_or("请在设置中加载模型")?;
        let dim = sim::expected_feature_len_for_backend(backend);
        let key = format!("{}|{}", req.recursive, folder);
        match &req.job {
            Job::Extract => {
                let entries =
                    crate::image_service::scan_cancellable(folder, req.recursive, cancel, |_| {})?;
                let total = entries.len();
                let (items, hits, fresh) =
                    sim::extract_cancellable(backend, folder, entries, cancel, progress)?;
                cancel.check()?;
                let skipped = total.saturating_sub(items.len());
                if req.recursive && skipped == 0 && total > 0 {
                    let seen = items.iter().map(|(entry, _)| entry.path.as_str()).collect();
                    if let Err(e) = cache::prune_cancellable(folder, Some(&seen), cancel) {
                        cancel.check()?;
                        log::warn!("Cache cleanup skipped: {e}");
                    }
                }
                cancel.check()?;
                let snapshot = sim::build_folder_snapshot(folder, dim, items);
                store_snapshot(&mut self.snapshots, key, snapshot);
                Ok(Output::Indexed {
                    hits,
                    fresh,
                    skipped,
                })
            }
            Job::Search(source) => {
                if let Some(snapshot) = self.snapshots.get(&key)
                    && snapshot.is_valid(folder, dim)
                {
                    if let Some(results) = sim::search_snapshot(snapshot, source, req.threshold) {
                        return Ok(Output::results(results, true));
                    }
                    // A query from a different library will never appear in
                    // this snapshot. Read its single validated feature instead
                    // of scanning and deserializing the whole target again.
                    if req.library != *folder
                        && !std::path::Path::new(source).starts_with(folder)
                        && cache::cache_db_identity(&req.library).is_some()
                        && let Ok(conn) = cache::open_cache(&req.library)
                        && let Ok(Some(query)) = cache::get_features(&conn, source, dim)
                    {
                        return Ok(Output::results(
                            sim::rank_snapshot(snapshot, &query, None, req.threshold),
                            true,
                        ));
                    }
                }
                self.snapshots.remove(&key);
                let (results, snapshot) = sim::search_cancellable(
                    backend,
                    source,
                    folder,
                    req.recursive,
                    req.threshold,
                    cancel,
                    progress,
                )?;
                cancel.check()?;
                if let Some(snapshot) = snapshot {
                    store_snapshot(&mut self.snapshots, key, snapshot);
                }
                Ok(Output::results(results, false))
            }
            Job::Compare(target) => sim::compare_cancellable(
                backend,
                folder,
                target,
                req.recursive,
                req.threshold,
                cancel,
                progress,
            )
            .map(|r| Output::results(r, false)),
            _ => unreachable!(),
        }
    }
}

pub fn start() -> (mpsc::Sender<Request>, async_channel::Receiver<Event>) {
    let (tx, rx) = mpsc::channel::<Request>();
    let (out, events) = async_channel::unbounded();
    std::thread::spawn(move || {
        let mut engine = Engine::default();
        for req in rx {
            if matches!(req.job, Job::Refresh) {
                engine.snapshots.clear();
                continue;
            }
            let start = Instant::now();
            let result = engine.run(&req, |progress| {
                let _ = out.try_send(Event::Progress(progress));
            });
            let elapsed = start.elapsed();
            let stats = if req.folder.is_empty() || matches!(result, Ok(Output::Results(_, true))) {
                None
            } else {
                cache::get_cache_stats(&req.folder).ok()
            };
            if out
                .try_send(Event::Finished(result, elapsed, stats))
                .is_err()
            {
                break;
            }
        }
    });
    (tx, events)
}
