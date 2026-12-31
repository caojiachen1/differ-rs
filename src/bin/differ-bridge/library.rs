use super::{InferenceBackend, Result, ensure, sim, verify};
use differ::{
    dinov3::postprocessing::cosine_similarity, services::image_service, state::FolderSnapshot,
};
use std::{
    collections::HashMap,
    path::{Component, Path, PathBuf},
    time::Instant,
};

pub struct Library {
    pub kind: &'static str,
    pub root: PathBuf,
    base: Option<FolderSnapshot>,
    pub quick: super::quick::Index,
    delta: HashMap<String, Vec<f32>>,
    checked: Option<Instant>,
    pub incomplete: bool,
}

impl Library {
    pub fn new(kind: &'static str, root: PathBuf) -> Self {
        Self {
            kind,
            root,
            base: None,
            quick: Default::default(),
            delta: Default::default(),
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

    pub fn refresh(&mut self, model: &dyn InferenceBackend) -> Result<()> {
        if self.checked.is_some_and(|t| t.elapsed().as_secs() < 120) && self.delta.len() < 256 {
            return Ok(());
        }
        let entries =
            image_service::scan_folder(self.folder(), true).map_err(anyhow::Error::msg)?;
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
        self.incomplete = count != n;
        self.base = Some(snapshot);
        self.delta.clear();

        self.checked = Some(Instant::now());
        Ok(())
    }

    pub fn scan(&mut self, force: bool) -> Result<()> {
        self.quick.scan(self.root.to_str().unwrap(), force)?;
        if force {
            self.checked = None;
        }
        Ok(())
    }

    pub fn update_model(&mut self, path: &str, vector: Option<&[f32]>) {
        if self.base.is_none() {
            return;
        }
        if let Some(v) = vector {
            self.delta.insert(path.to_owned(), v.to_vec());
        } else {
            self.checked = None;
        }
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
            let same_pid = self.quick.same_pid(path, pid);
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
