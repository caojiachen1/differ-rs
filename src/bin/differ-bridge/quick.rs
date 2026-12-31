//! File sizes come from directory enumeration. Only a few plausible matches
//! are opened. Persist compact signatures, never thumbnails or source bytes.
use super::{Result, verify};
use differ::services::{cache_service as cache, image_service};
use rusqlite::Connection;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Default)]
pub struct Index {
    checked: Option<Instant>,
    files: HashMap<String, File>,
    sizes: HashMap<u64, Vec<String>>,
    pending: Vec<String>,
    pub failed: usize,
}

struct File {
    size: i64,
    mtime: i64,
    pid: Option<String>,
    signature: Option<i64>,
    indexed: bool,
}

fn database(root: &str) -> Result<Connection> {
    let db = cache::open_cache(root).map_err(anyhow::Error::msg)?;
    db.busy_timeout(Duration::from_millis(150))?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS ComfyPrints(
        path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, signature INTEGER
    ) WITHOUT ROWID",
    )?;
    Ok(db)
}

fn write(db: &Connection, path: &str, f: &File) -> Result<()> {
    db.execute(
        "INSERT OR REPLACE INTO ComfyPrints VALUES(?1,?2,?3,?4)",
        (path, f.size, f.mtime, f.signature),
    )?;
    Ok(())
}

impl Index {
    pub fn scan(&mut self, root: &str, force: bool) -> Result<()> {
        if !force
            && self
                .checked
                .is_some_and(|t| t.elapsed() < Duration::from_secs(120))
        {
            return Ok(());
        }
        let entries = image_service::scan_folder(root, true).map_err(anyhow::Error::msg)?;
        let mut next = Self::default();
        for entry in entries {
            next.sizes
                .entry(entry.file_size)
                .or_default()
                .push(entry.path.clone());
            next.files.insert(
                entry.path,
                File {
                    size: entry.file_size as i64,
                    mtime: entry.modified_filetime.unwrap_or(-1),
                    pid: None,
                    signature: None,
                    indexed: entry.file_size > super::MAX_IMAGE as u64,
                },
            );
        }
        // A locked or missing cache must never prevent byte verification.
        if let Ok(db) = Connection::open_with_flags(
            Path::new(root).join(cache::CACHE_DB_NAME),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        ) {
            db.busy_timeout(Duration::from_millis(100))?;
            for (sql, source) in [
                ("SELECT path,size,mtime,pid FROM ComfySources", true),
                ("SELECT path,size,mtime,signature FROM ComfyPrints", false),
            ] {
                let Ok(mut stmt) = db.prepare(sql) else {
                    continue;
                };
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    let path = row.get_ref(0)?.as_str()?;
                    if let Some(f) = next.files.get_mut(path)
                        && (f.size, f.mtime) == (row.get(1)?, row.get(2)?)
                    {
                        if source {
                            f.pid = row.get(3)?;
                        } else {
                            f.signature = row.get(3)?;
                            f.indexed = true;
                        }
                    }
                }
            }
        }
        next.pending = next
            .files
            .iter()
            .filter(|(_, f)| !f.indexed)
            .map(|(p, _)| p.clone())
            .collect();
        next.checked = Some(Instant::now());
        *self = next;
        Ok(())
    }

    pub fn remaining(&self) -> usize {
        self.pending.len()
    }

    // Yield after a small slice so a manual refresh cannot monopolize the pipe.
    pub fn step(&mut self, root: &str, budget: Duration) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        let db = database(root)?;
        while let Some(path) = self.pending.last() {
            let f = self.files.get_mut(path).unwrap();
            if !f.indexed {
                if let Ok(data) = verify::read(Path::new(path)) {
                    f.signature = verify::Print::new(&data).map(|q| q.signature());
                    write(&db, path, f)?;
                    f.indexed = true;
                } else {
                    self.failed += 1;
                }
            }
            self.pending.pop();
            if start.elapsed() >= budget {
                break;
            }
        }
        Ok(())
    }

    pub fn insert(
        &mut self,
        root: &str,
        path: &str,
        identity: (i64, i64),
        pid: Option<&str>,
        signature: Option<i64>,
        vector: Option<&[f32]>,
    ) -> Result<()> {
        let (size, mtime) = identity;
        let f = File {
            size,
            mtime,
            pid: pid.map(str::to_owned),
            signature,
            indexed: true,
        };
        let mut db = database(root)?;
        let tx = db.transaction()?;
        write(&tx, path, &f)?;
        tx.execute_batch("CREATE TABLE IF NOT EXISTS ComfySources(path TEXT PRIMARY KEY,pid TEXT,size INTEGER,mtime INTEGER) WITHOUT ROWID")?;
        if let Some(id) = pid {
            tx.execute(
                "INSERT OR REPLACE INTO ComfySources VALUES(?1,?2,?3,?4)",
                (path, id, size, mtime),
            )?;
        } else {
            tx.execute("DELETE FROM ComfySources WHERE path=?1", [path])?;
        }
        if let Some(v) = vector {
            cache::store_features(&tx, path, v).map_err(anyhow::Error::msg)?;
        }
        tx.commit()?;
        if let Some(old) = self.files.insert(path.to_owned(), f)
            && let Some(paths) = self.sizes.get_mut(&(old.size as u64))
        {
            paths.retain(|p| p != path);
        }
        self.sizes
            .entry(size as u64)
            .or_default()
            .push(path.to_owned());
        Ok(())
    }

    pub fn exact(&self, size: u64, digest: &str) -> bool {
        self.sizes.get(&size).into_iter().flatten().any(|path| {
            verify::read(Path::new(path))
                .is_ok_and(|bytes| format!("{:x}", Sha256::digest(bytes)) == digest)
        })
    }

    pub fn same_pid(&self, path: &str, pid: Option<&str>) -> bool {
        pid.is_some() && self.files.get(path).and_then(|f| f.pid.as_deref()) == pid
    }

    pub fn has_candidates(&self, pid: Option<&str>) -> bool {
        self.files
            .values()
            .any(|f| f.signature.is_some() || (pid.is_some() && f.pid.as_deref() == pid))
    }

    pub fn visual(&self, q: &verify::Print, pid: Option<&str>) -> bool {
        let sig = q.signature();
        let mut candidates = Vec::new();
        for (path, f) in &self.files {
            let same = pid.is_some() && f.pid.as_deref() == pid;
            let distance = f.signature.map_or(65, |s| (s ^ sig).count_ones());
            if same || distance <= 5 {
                candidates.push((!same, distance, path));
            }
        }
        candidates.sort_unstable();
        candidates.into_iter().take(8).any(|(different, _, path)| {
            let Ok(bytes) = verify::read(Path::new(path)) else {
                return false;
            };
            verify::Print::new(&bytes).is_some_and(|p| q.quick_matches(&p, !different))
        })
    }
}
