use super::{InferenceBackend, Result, ensure, sim, verify};
use differ::{
    dinov3::postprocessing::cosine_similarity,
    services::{cache_service as cache, image_service},
    state::FolderSnapshot,
};
use std::{
    collections::HashMap,
    path::{Component, Path, PathBuf},
    time::Instant,
};

pub struct Library {
    pub kind: &'static str,
    root: PathBuf,
    base: Option<FolderSnapshot>,
    by_size: HashMap<u64, Vec<String>>,
    delta: HashMap<String, Vec<f32>>,
    pids: HashMap<String, String>,
    checked: Option<Instant>,
    pub incomplete: bool,
}

impl Library {
    pub fn new(kind: &'static str, root: PathBuf) -> Self {
        Self {
            kind,
            root,
            base: None,
            by_size: Default::default(),
            delta: Default::default(),
            pids: Default::default(),
            checked: None,
            incomplete: false,
        }
    }

    fn folder(&self) -> &str {
        self.root.to_str().expect("UTF-8 library path")
    }

    pub fn saved_path(&self, sub: &str, name: &str) -> Result<PathBuf> {
        ensure!(!name.is_empty() && !name.contains(['/', '\\', ':']) && !sub.contains(':'));
        let relative = Path::new(sub).join(name);
        ensure!(
            relative
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
        );
        let path = dunce::canonicalize(self.root.join(relative))?;
        ensure!(path.starts_with(&self.root) && path.is_file());
        ensure!(matches!(
            path.extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase()
                .as_str(),
            "jpg" | "jpeg" | "webp" | "gif" | "png" | "bmp"
        ));
        Ok(path)
    }

    pub fn refresh(&mut self, model: &dyn InferenceBackend, force: bool) -> Result<()> {
        if !force
            && self.checked.is_some_and(|t| t.elapsed().as_secs() < 120)
            && self.delta.len() < 256
        {
            return Ok(());
        }
        let entries =
            image_service::scan_folder(self.folder(), true).map_err(anyhow::Error::msg)?;
        let mut sizes = HashMap::<u64, Vec<String>>::new();
        for entry in &entries {
            sizes
                .entry(entry.file_size)
                .or_default()
                .push(entry.path.clone());
        }
        let n = entries.len();
        let (items, _, _) =
            sim::extract_entries_with_progress(model, self.folder(), entries, |_| {})
                .map_err(anyhow::Error::msg)?;
        let count = items.len();
        let mut snapshot = sim::build_folder_snapshot(
            self.folder(),
            sim::expected_feature_len_for_backend(model),
            items,
        );
        sim::prepare_search(&mut snapshot, model);
        let db = cache::open_cache(self.folder()).map_err(anyhow::Error::msg)?;
        let mut pids = HashMap::new();
        if db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name='ComfySources')",
            [],
            |r| r.get::<_, bool>(0),
        )? {
            let mut stmt = db.prepare("SELECT path,pid,size,mtime FROM ComfySources")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let path: String = row.get(0)?;
                if cache::file_identity(&path).ok() == Some((row.get(2)?, row.get(3)?)) {
                    pids.insert(path, row.get(1)?);
                }
            }
        }
        self.by_size = sizes;
        self.incomplete = count != n;
        self.base = Some(snapshot);
        self.delta.clear();
        self.pids = pids;
        self.checked = Some(Instant::now());
        Ok(())
    }

    // The immutable GPU matrix stays warm. Shadow overwritten rows until the
    // next refresh, and score the small tail directly on the CPU.
    pub fn insert(&mut self, path: PathBuf, vector: Vec<f32>, pid: Option<&str>) -> Result<()> {
        let path = path.to_str().unwrap();
        let (size, mtime) = cache::file_identity(path).map_err(anyhow::Error::msg)?;
        let db = cache::open_cache(self.folder()).map_err(anyhow::Error::msg)?;
        cache::store_features(&db, path, &vector).map_err(anyhow::Error::msg)?;
        let paths = self.by_size.entry(size as u64).or_default();
        if !paths.iter().any(|p| p == path) {
            paths.push(path.to_owned());
        }
        self.delta.insert(path.to_owned(), vector);
        self.pids.remove(path);
        if let Some(pid) = pid {
            db.execute_batch("CREATE TABLE IF NOT EXISTS ComfySources(path TEXT PRIMARY KEY,pid TEXT,size INTEGER,mtime INTEGER) WITHOUT ROWID")?;
            db.execute(
                "INSERT OR REPLACE INTO ComfySources VALUES(?1,?2,?3,?4)",
                (path, pid, size, mtime),
            )?;
            self.pids.insert(path.to_owned(), pid.to_owned());
        } else if db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name='ComfySources')",
            [],
            |r| r.get::<_, bool>(0),
        )? {
            db.execute("DELETE FROM ComfySources WHERE path=?1", [path])?;
        }
        Ok(())
    }

    pub fn exact(&self, bytes: &[u8]) -> bool {
        self.by_size
            .get(&(bytes.len() as u64))
            .into_iter()
            .flatten()
            .any(|path| verify::read(Path::new(path)).is_ok_and(|data| data == bytes))
    }

    pub fn match_image(&self, bytes: &[u8], v: &[f32], pid: Option<&str>) -> Result<(bool, f32)> {
        let ranked = sim::rank_indices(self.base.as_ref().unwrap(), v, None, 0.90);
        let mut candidates: Vec<_> = ranked
            .hits
            .iter()
            .map(|&(i, s)| (ranked.entries[i].path.as_str(), s))
            .filter(|(path, _)| !self.delta.contains_key(*path))
            .take(16)
            .collect();
        candidates.extend(
            self.delta
                .iter()
                .map(|(p, u)| (p.as_str(), cosine_similarity(u, v)))
                .filter(|(_, s)| *s >= 0.90),
        );
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut best = 0.0f32;
        let mut query = None;
        for (path, score) in candidates.into_iter().take(8) {
            let same_pid = pid.is_some_and(|p| self.pids.get(path).is_some_and(|id| id == p));
            if !Path::new(path).is_file() {
                continue;
            }
            best = best.max(score);
            if score < 0.975 && !same_pid {
                continue;
            }
            let Some(q) = query.get_or_insert_with(|| verify::Print::new(bytes)) else {
                break;
            };
            let Ok(data) = verify::read(Path::new(path)) else {
                continue;
            };
            if let Some(other) = verify::Print::new(&data)
                && q.matches(&other, same_pid)
            {
                return Ok((true, score));
            }
        }
        Ok((false, best))
    }
}
