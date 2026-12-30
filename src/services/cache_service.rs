//! Per-folder feature storage. Old ImageFeatures databases stay readable and
//! writable in their original format until the user applies a cache setting.
//! New databases store the common path prefix once and compress each vector
//! independently so point lookups never decode the rest of the library.

mod codec;
use crate::state::CacheStats;
use codec::Codec;
use rayon::prelude::*;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum Precision {
    #[default]
    Int8 = 8,
    Fp16 = 16,
    Fp32 = 32,
}

impl Precision {
    fn parse(bits: i64) -> Result<Self, String> {
        match bits {
            8 => Ok(Self::Int8),
            16 => Ok(Self::Fp16),
            32 => Ok(Self::Fp32),
            _ => Err("Unsupported cache precision".into()),
        }
    }
    fn bytes(self) -> usize {
        self as usize / 8
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Fp16 => "FP16",
            Self::Int8 => "INT8",
        }
    }
}

const INFO: &str = "CREATE TABLE CacheInfo (
    id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, bits INTEGER NOT NULL,
    prefix TEXT NOT NULL
);";
const VECTORS: &str = "CREATE TABLE Vectors (
    key TEXT PRIMARY KEY NOT NULL, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
    dim INTEGER NOT NULL, bits INTEGER NOT NULL, data BLOB NOT NULL
)";
const INSERT: &str = "INSERT INTO Vectors(key,size,mtime,dim,bits,data)
 VALUES (?1,?2,?3,?4,?5,?6)
 ON CONFLICT(key) DO UPDATE SET size=excluded.size,mtime=excluded.mtime,
 dim=excluded.dim,bits=excluded.bits,data=excluded.data";

fn sql_error(e: rusqlite::Error) -> String {
    format!("Cache database: {e}")
}

struct Layout {
    mode: Precision,
    // None means legacy. For compact rows, keep the leading separator
    // in the suffix to restore the exact spelling used by the scanner.
    prefix: Option<String>,
}
impl Layout {
    fn read(conn: &Connection) -> Result<Self, String> {
        let modern = table(conn, "CacheInfo")?;
        let legacy = table(conn, "ImageFeatures")?;
        if legacy && !modern {
            return Ok(Self {
                mode: Precision::Fp32,
                prefix: None,
            });
        }
        // Opening a compact database in an old client can add a second
        // ImageFeatures table. Leave it alone and use the versioned rows.
        if !modern || !table(conn, "Vectors")? {
            return Err("Unknown cache schema. No changes made.".into());
        }
        let (version, bits, prefix): (i64, i64, String) = conn
            .query_row(
                "SELECT version,bits,prefix FROM CacheInfo WHERE id=1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(sql_error)?;
        if version != 2 {
            return Err(format!("Unsupported cache version {version}"));
        }
        Ok(Self {
            mode: Precision::parse(bits)?,
            prefix: Some(prefix),
        })
    }
    fn key<'a>(&self, path: &'a str) -> std::borrow::Cow<'a, str> {
        if let Some(prefix) = &self.prefix {
            if let Some(suffix) = path
                .strip_prefix(prefix)
                .filter(|s| s.starts_with(['/', '\\']))
            {
                return suffix.into();
            }
            return format!("!{path}").into();
        }
        path.into()
    }
    fn path(&self, key: String) -> String {
        match &self.prefix {
            Some(prefix) => match key.strip_prefix('!') {
                Some(full) => full.to_owned(),
                None => format!("{prefix}{key}"),
            },
            None => key,
        }
    }
    fn decode(&self, dim: usize, bits: i64, data: &[u8]) -> Option<Vec<f32>> {
        if self.prefix.is_none() {
            return legacy_vector(dim, data);
        }
        let mode = Precision::parse(bits).ok()?;
        // A precision upgrade requires fresh inference. Keep the old row
        // until it is replaced so an interrupted reindex can be resumed.
        if mode != self.mode {
            return None;
        }
        codec::decode(mode, dim, data)
    }
}

fn table(conn: &Connection, name: &str) -> Result<bool, String> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?1 COLLATE NOCASE)",
        [name],
        |r| r.get(0),
    )
    .map_err(sql_error)
}
fn legacy_vector(dim: usize, data: &[u8]) -> Option<Vec<f32>> {
    if !(1..=codec::MAX_DIM).contains(&dim) || data.len() != dim * 4 {
        return None;
    }
    Some(
        data.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    )
}

fn init(conn: &Connection, folder: &str, mode: Precision, packed: bool) -> Result<Layout, String> {
    conn.execute_batch(INFO).map_err(sql_error)?;
    // New scans append in arbitrary completion order. During compaction,
    // SQLite can pack the data in key order and omit the second path index.
    if packed {
        conn.execute_batch(&format!("{VECTORS} WITHOUT ROWID"))
            .map_err(sql_error)?;
    } else {
        conn.execute_batch(VECTORS).map_err(sql_error)?;
    }
    let prefix = folder.trim_end_matches(['/', '\\']);
    conn.execute(
        "INSERT INTO CacheInfo VALUES(1,2,?1,?2)",
        params![mode as u8, prefix],
    )
    .map_err(sql_error)?;
    Ok(Layout {
        mode,
        prefix: Some(prefix.to_owned()),
    })
}

/// Cache database file name (same as the .NET version).
pub const CACHE_DB_NAME: &str = ".differ_cache.db";

/// (mtime, size) identity of a folder's cache db, for cheap staleness checks
/// of in-memory snapshots. None when no cache db exists yet.
pub fn cache_db_identity(folder_path: &str) -> Option<(std::time::SystemTime, u64)> {
    let meta = std::fs::metadata(get_cache_path(folder_path)).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// Offset between the Windows FILETIME epoch (1601-01-01) and Unix epoch,
/// in 100ns ticks.
const FILETIME_UNIX_DIFF: i64 = 116_444_736_000_000_000;

/// Get the cache database path for a folder.
fn get_cache_path(folder_path: &str) -> String {
    Path::new(folder_path)
        .join(CACHE_DB_NAME)
        .to_string_lossy()
        .to_string()
}

/// Convert a file's mtime to Windows FILETIME (100ns ticks since 1601-01-01),
/// matching .NET `FileInfo.LastWriteTimeUtc.ToFileTimeUtc()`.
pub(super) fn to_filetime(t: SystemTime) -> i64 {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => FILETIME_UNIX_DIFF + (d.as_nanos() / 100) as i64,
        Err(e) => FILETIME_UNIX_DIFF - (e.duration().as_nanos() / 100) as i64,
    }
}

/// File identity used as the cache validation key: (size, FILETIME mtime).
pub fn file_identity(path: &str) -> Result<(i64, i64), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Failed to stat {}: {}", path, e))?;
    let modified = meta
        .modified()
        .map_err(|e| format!("Failed to read mtime of {}: {}", path, e))?;
    Ok((meta.len() as i64, to_filetime(modified)))
}

/// Current unix epoch seconds (for CreatedAt/UpdatedAt defaults).
fn now_epoch() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn open_cache(folder_path: &str) -> Result<Connection, String> {
    let mut conn = Connection::open(get_cache_path(folder_path)).map_err(sql_error)?;
    // Do not delete an unreadable, locked or unrecognized database.
    let empty: bool = conn
        .query_row(
            "SELECT NOT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table')",
            [],
            |row| row.get(0),
        )
        .map_err(sql_error)?;
    if empty {
        conn.execute_batch("PRAGMA page_size=16384;")
            .map_err(sql_error)?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sql_error)?;
        if !table(&tx, "CacheInfo")? && !table(&tx, "ImageFeatures")? {
            init(&tx, folder_path, Precision::default(), false)?;
        }
        tx.commit().map_err(sql_error)?;
    }
    Layout::read(&conn)?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA wal_autocheckpoint=256;",
    )
    .map_err(sql_error)?;
    Ok(conn)
}

/// A cached row whose file identity still needs validation by the caller.
pub struct CachedFeature {
    pub file_size: i64,
    pub last_modified: i64,
    pub features: Vec<f32>,
}

pub fn get_features(
    conn: &Connection,
    path: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, String> {
    let (size, mtime) = file_identity(path)?;
    let layout = Layout::read(conn)?;
    let sql = if layout.prefix.is_none() {
        "SELECT 32,DinoFeatures FROM ImageFeatures WHERE FilePath=?1 AND FileSize=?2 AND LastModified=?3 AND DinoFeatureLength=?4"
    } else {
        "SELECT bits,data FROM Vectors WHERE key=?1 AND size=?2 AND mtime=?3 AND dim=?4"
    };
    let mut stmt = conn.prepare_cached(sql).map_err(sql_error)?;
    let row = stmt
        .query_row(
            params![layout.key(path).as_ref(), size, mtime, expected_len],
            |r| Ok(layout.decode(expected_len, r.get(0)?, r.get_ref(1)?.as_blob()?)),
        )
        .optional()
        .map_err(sql_error)?;
    Ok(row.flatten())
}

pub fn load_all_features(
    conn: &Connection,
    expected_len: usize,
) -> Result<HashMap<String, CachedFeature>, String> {
    load_all_cancellable(conn, expected_len, &super::Cancellation::default())
}

pub(super) fn load_all_cancellable(
    conn: &Connection,
    expected_len: usize,
    cancel: &super::Cancellation,
) -> Result<HashMap<String, CachedFeature>, String> {
    cancel.check()?;
    let layout = Layout::read(conn)?;
    let sql = if layout.prefix.is_none() {
        "SELECT FilePath,FileSize,LastModified,32,DinoFeatures FROM ImageFeatures WHERE DinoFeatureLength=?1"
    } else {
        "SELECT key,size,mtime,bits,data FROM Vectors WHERE dim=?1"
    };
    let mut stmt = conn.prepare(sql).map_err(sql_error)?;
    let mut rows = stmt.query([expected_len]).map_err(sql_error)?;
    let mut map = HashMap::new();
    // SQLite owns each blob only until the next step. Batch a bounded
    // number of rows so CPU workers can verify, unpack and normalize them.
    let mut batch = Vec::new();
    let mut exhausted = false;
    while !exhausted {
        let mut bytes = 0;
        while batch.len() < 4096 && bytes < 4 << 20 {
            cancel.check()?;
            let Some(row) = rows.next().map_err(sql_error)? else {
                exhausted = true;
                break;
            };
            let data: Vec<u8> = row.get(4).map_err(sql_error)?;
            bytes += data.len();
            batch.push((
                layout.path(row.get(0).map_err(sql_error)?),
                row.get(1).map_err(sql_error)?,
                row.get(2).map_err(sql_error)?,
                row.get(3).map_err(sql_error)?,
                data,
                None,
            ));
        }
        batch.par_iter_mut().with_min_len(32).for_each(|row| {
            row.5 = layout.decode(expected_len, row.3, &row.4);
        });
        cancel.check()?;
        map.reserve(batch.len());
        for (path, file_size, last_modified, _, _, result) in batch.drain(..) {
            if let Some(features) = result {
                map.insert(
                    path,
                    CachedFeature {
                        file_size,
                        last_modified,
                        features,
                    },
                );
            }
        }
    }
    Ok(map)
}

fn write_one(
    conn: &Connection,
    layout: &Layout,
    codec: &mut Codec,
    path: &str,
    v: &[f32],
) -> Result<(), String> {
    let (size, mtime) = file_identity(path)?;
    if layout.prefix.is_none() {
        let name = Path::new(path)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        conn.prepare_cached(
            "INSERT OR REPLACE INTO ImageFeatures(FilePath,FileName,FileSize,LastModified,
             DinoFeatures,DinoFeatureLength,CreatedAt,UpdatedAt) VALUES(?1,?2,?3,?4,?5,?6,?7,?7)",
        )
        .and_then(|mut s| {
            s.execute(params![
                path,
                name.as_ref(),
                size,
                mtime,
                bytes,
                v.len(),
                now_epoch()
            ])
        })
        .map_err(sql_error)?;
    } else {
        let data = codec.encode(layout.mode, v)?;
        conn.prepare_cached(INSERT)
            .and_then(|mut s| {
                s.execute(params![
                    layout.key(path).as_ref(),
                    size,
                    mtime,
                    v.len(),
                    layout.mode as u8,
                    data
                ])
            })
            .map_err(sql_error)?;
    }
    Ok(())
}

pub fn store_features(conn: &Connection, path: &str, features: &[f32]) -> Result<(), String> {
    if !conn.is_autocommit() {
        return write_one(
            conn,
            &Layout::read(conn)?,
            &mut Codec::default(),
            path,
            features,
        );
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)
        .map_err(sql_error)?;
    write_one(
        &tx,
        &Layout::read(&tx)?,
        &mut Codec::default(),
        path,
        features,
    )?;
    tx.commit().map_err(sql_error)
}

pub fn store_features_batch(
    conn: &mut Connection,
    items: &[(&str, &Vec<f32>)],
) -> Result<(), String> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(sql_error)?;
    let layout = Layout::read(&tx)?;
    let mut codec = Codec::default();
    for (path, v) in items {
        write_one(&tx, &layout, &mut codec, path, v)?;
    }
    tx.commit().map_err(sql_error)
}

pub fn get_cache_stats(folder_path: &str) -> Result<CacheStats, String> {
    let path = get_cache_path(folder_path);
    if !Path::new(&path).try_exists().map_err(|e| e.to_string())? {
        return Ok(CacheStats::default());
    }
    let conn = Connection::open_with_flags(&path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(sql_error)?;
    let layout = Layout::read(&conn)?;
    let legacy = layout.prefix.is_none();
    let (cached_count, pending) = if legacy {
        (
            conn.query_row("SELECT COUNT(*) FROM ImageFeatures", [], |r| r.get(0))
                .map_err(sql_error)?,
            0,
        )
    } else {
        conn.query_row(
            "SELECT COUNT(*) FILTER (WHERE bits=?1), COUNT(*) FILTER (WHERE bits<>?1) FROM Vectors",
            [layout.mode as u8],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(sql_error)?
    };
    let free: u64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .map_err(sql_error)?;
    let page: u64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .map_err(sql_error)?;
    drop(conn);
    let cache_size_bytes = std::fs::metadata(&path).map_err(|e| e.to_string())?.len()
        + std::fs::metadata(format!("{path}-wal")).map_or(0, |m| m.len());
    Ok(CacheStats {
        cached_count,
        pending,
        cache_size_bytes,
        free_bytes: page * free,
        is_valid: true,
        precision: layout.mode,
        legacy,
    })
}

/// Rebuild the representation inside one transaction. A failed decode,
/// conversion, or write leaves the old rows and the selected mode intact.
pub fn apply_precision(folder: &str, mode: Precision) -> Result<(), String> {
    let mut conn = open_cache(folder)?;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(sql_error)?;
    let old = Layout::read(&tx)?;
    if old.prefix.is_none() || old.mode != mode {
        let source = if old.prefix.is_none() {
            "SELECT FilePath,FileSize,LastModified,DinoFeatureLength,32,DinoFeatures FROM ImageFeatures"
        } else {
            tx.execute_batch(
                "ALTER TABLE Vectors RENAME TO PreviousVectors; DROP TABLE CacheInfo;",
            )
            .map_err(sql_error)?;
            "SELECT key,size,mtime,dim,bits,data FROM PreviousVectors"
        };
        let new = init(&tx, folder, mode, true)?;
        {
            let mut codec = Codec::default();
            let mut read = tx.prepare(source).map_err(sql_error)?;
            let mut insert = tx
                .prepare(
                    "INSERT INTO Vectors(key,size,mtime,dim,bits,data) VALUES(?1,?2,?3,?4,?5,?6)",
                )
                .map_err(sql_error)?;
            let mut rows = read.query([]).map_err(sql_error)?;
            while let Some(row) = rows.next().map_err(sql_error)? {
                let path = old.path(row.get(0).map_err(sql_error)?);
                let size: i64 = row.get(1).map_err(sql_error)?;
                let mtime: i64 = row.get(2).map_err(sql_error)?;
                let n: usize = row.get(3).map_err(sql_error)?;
                let bits = Precision::parse(row.get(4).map_err(sql_error)?)?;
                let blob = row
                    .get_ref(5)
                    .map_err(sql_error)?
                    .as_blob()
                    .map_err(|e| e.to_string())?;
                let values = if old.prefix.is_none() {
                    legacy_vector(n, blob)
                } else {
                    codec::decode(bits, n, blob)
                }
                .ok_or("缓存记录损坏，已取消转换")?;
                let encoded;
                let data = if old.prefix.is_some() && bits <= mode {
                    // Never quantize twice at the same precision. Retain lower
                    // precision rows as pending until actual re-extraction.
                    blob
                } else {
                    encoded = codec.encode(mode, &values)?;
                    let checked = codec::decode(mode, n, &encoded).ok_or("缓存编码校验失败")?;
                    if mode == Precision::Fp32
                        && !checked
                            .iter()
                            .zip(&values)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    {
                        return Err("无损转换校验失败".into());
                    }
                    &encoded
                };
                insert
                    .execute(params![
                        new.key(&path).as_ref(),
                        size,
                        mtime,
                        n,
                        bits.min(mode) as u8,
                        data
                    ])
                    .map_err(sql_error)?;
            }
        }
        tx.execute_batch(if old.prefix.is_none() {
            "DROP TABLE ImageFeatures;"
        } else {
            "DROP TABLE PreviousVectors;"
        })
        .map_err(sql_error)?;
    } else {
        pack_index(&tx)?;
    }
    tx.commit().map_err(sql_error)?;
    compact(&conn, false).map_err(|e| format!("设置已保存，压实未完成，请稍后重试。{e}"))
}

fn pack_index(tx: &rusqlite::Transaction<'_>) -> Result<(), String> {
    let packed: bool = tx
        .query_row(
            "SELECT wr FROM pragma_table_list WHERE schema='main' AND name='Vectors'",
            [],
            |r| r.get(0),
        )
        .map_err(sql_error)?;
    if !packed {
        tx.execute_batch(&format!(
            "ALTER TABLE Vectors RENAME TO PreviousVectors;
             {VECTORS} WITHOUT ROWID;
             INSERT INTO Vectors SELECT key,size,mtime,dim,bits,data FROM PreviousVectors ORDER BY key;
             DROP TABLE PreviousVectors;"
        )).map_err(sql_error)?;
    }
    Ok(())
}

fn compact(conn: &Connection, legacy: bool) -> Result<(), String> {
    // SQLite cannot change page size in WAL mode. Restore WAL even if
    // VACUUM runs out of space. No file replacement or sidecar deletion.
    let page: u64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .map_err(sql_error)?;
    if legacy {
        return conn.execute_batch("VACUUM").map_err(sql_error);
    }
    let rows: usize = conn
        .query_row("SELECT COUNT(*) FROM Vectors", [], |r| r.get(0))
        .map_err(sql_error)?;
    let target = match rows {
        0..=127 => 8192,
        128..=2047 => 16384,
        _ => 32768,
    };
    if page == target {
        return conn.execute_batch("VACUUM").map_err(sql_error);
    }
    let journal: String = conn
        .query_row("PRAGMA journal_mode=DELETE", [], |r| r.get(0))
        .map_err(sql_error)?;
    if journal != "delete" {
        return Err("数据库正被占用".into());
    }
    let result = conn.execute_batch(&format!("PRAGMA page_size={target}; VACUUM;"));
    let wal = conn.execute_batch("PRAGMA journal_mode=WAL;");
    result.and(wal).map_err(sql_error)
}

/// Only remove confirmed missing descendants. Never infer deletion from a
/// filtered scan, an unreadable directory or a query outside this library.
pub fn prune_missing(
    folder: &str,
    scanned: Option<&std::collections::HashSet<&str>>,
) -> Result<usize, String> {
    prune_cancellable(folder, scanned, &super::Cancellation::default())
}

pub fn prune_cancellable(
    folder: &str,
    scanned: Option<&std::collections::HashSet<&str>>,
    cancel: &super::Cancellation,
) -> Result<usize, String> {
    cancel.check()?;
    if !Path::new(&get_cache_path(folder))
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Ok(0);
    }
    let mut conn = open_cache(folder)?;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(sql_error)?;
    let layout = Layout::read(&tx)?;
    let legacy = layout.prefix.is_none();
    // Keep legacy caches unchanged unless the user explicitly requests cleanup.
    if scanned.is_some() && legacy {
        return Ok(0);
    }
    let mut stale = Vec::new();
    {
        let sql = if legacy {
            "SELECT FilePath FROM ImageFeatures"
        } else {
            "SELECT key FROM Vectors"
        };
        let mut read = tx.prepare(sql).map_err(sql_error)?;
        let keys = read
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(sql_error)?;
        let root = Path::new(folder);
        for key in keys {
            cancel.check()?;
            let key = key.map_err(sql_error)?;
            let path = layout.path(key.clone());
            if scanned.is_some_and(|paths| paths.contains(path.as_str())) {
                continue;
            }
            let p = Path::new(&path);
            let Ok(child) = p.strip_prefix(root) else {
                continue;
            };
            if child.components().any(|c| {
                !matches!(c, std::path::Component::Normal(_))
                    || c.as_os_str().to_string_lossy().starts_with('.')
            }) {
                continue;
            }
            if matches!(p.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
                && p.parent().is_some_and(|d| std::fs::read_dir(d).is_ok())
            {
                stale.push(key);
            }
        }
    }
    {
        let mut stmt = tx
            .prepare(if legacy {
                "DELETE FROM ImageFeatures WHERE FilePath=?1"
            } else {
                "DELETE FROM Vectors WHERE key=?1"
            })
            .map_err(sql_error)?;
        for key in &stale {
            cancel.check()?;
            stmt.execute([key]).map_err(sql_error)?;
        }
    }
    if scanned.is_none() && !legacy {
        pack_index(&tx)?;
    }
    cancel.check()?;
    tx.commit().map_err(sql_error)?;
    let free: u64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .map_err(sql_error)?;
    let total: u64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .map_err(sql_error)?;
    if scanned.is_none() || (free >= 32 && free * 5 >= total) {
        cancel.check()?;
        compact(&conn, legacy)?;
    }
    Ok(stale.len())
}
/// Clear the cache for a folder by deleting the database file.
pub fn clear_cache(folder_path: &str) -> Result<(), String> {
    let db_path = get_cache_path(folder_path);
    if Path::new(&db_path).exists() {
        std::fs::remove_file(&db_path)
            .map_err(|e| format!("Failed to delete cache database: {}", e))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_cache_roundtrip_and_invalidation() {
        let temp_dir = tempdir().unwrap();
        let folder_path = temp_dir.path().to_str().unwrap();

        // A real file is needed since the cache key derives from file metadata
        let img_path = temp_dir.path().join("test.jpg");
        std::fs::write(&img_path, b"fake image data").unwrap();
        let img_path_str = img_path.to_str().unwrap();

        apply_precision(folder_path, Precision::Fp32).unwrap();
        let mut conn = open_cache(folder_path).unwrap();

        let features = vec![1.0f32, 2.0, 3.0, 4.0];
        store_features(&conn, img_path_str, &features).unwrap();

        let retrieved = get_features(&conn, img_path_str, 4).unwrap().unwrap();
        assert_eq!(retrieved.len(), 4);
        assert!((retrieved[0] - 1.0).abs() < 1e-6);

        // A dimension mismatch (e.g. model/input resolution changed)
        // invalidates the entry
        assert!(get_features(&conn, img_path_str, 8).unwrap().is_none());

        // Modifying the file invalidates the entry (size changes)
        std::fs::write(&img_path, b"changed image data!!").unwrap();
        assert!(get_features(&conn, img_path_str, 4).unwrap().is_none());

        // Batch store
        let f2 = vec![5.0f32, 6.0];
        store_features_batch(&mut conn, &[(img_path_str, &f2)]).unwrap();
        assert_eq!(get_features(&conn, img_path_str, 2).unwrap().unwrap(), f2);

        let stats = get_cache_stats(folder_path).unwrap();
        assert_eq!(stats.cached_count, 1);

        drop(conn);
        clear_cache(folder_path).unwrap();
        assert_eq!(get_cache_stats(folder_path).unwrap().cached_count, 0);
    }

    #[test]
    fn test_load_all_features_skips_wrong_dim() {
        let temp_dir = tempdir().unwrap();
        let folder_path = temp_dir.path().to_str().unwrap();

        let img = temp_dir.path().join("a.jpg");
        std::fs::write(&img, b"x").unwrap();
        let img_str = img.to_str().unwrap();

        apply_precision(folder_path, Precision::Fp32).unwrap();
        let conn = open_cache(folder_path).unwrap();
        store_features(&conn, img_str, &[1.0f32, 2.0]).unwrap();

        let map = load_all_features(&conn, 2).unwrap();
        assert_eq!(map.len(), 1);
        assert_eq!(map[img_str].features, vec![1.0, 2.0]);

        // A stale-dimension row is excluded from the bulk map
        let map = load_all_features(&conn, 4).unwrap();
        assert!(map.is_empty());
    }
}

#[cfg(test)]
#[path = "cache_service/tests.rs"]
mod compression_tests;
