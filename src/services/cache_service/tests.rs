use super::*;
use crate::dinov3::l2_normalize;
use tempfile::tempdir;

fn vector(mut seed: u32) -> Vec<f32> {
    let mut v: Vec<_> = (0..384)
        .map(|_| {
            let mut s = 0f32;
            for _ in 0..6 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                s += seed as i32 as f32;
            }
            s
        })
        .collect();
    l2_normalize(&mut v);
    v
}
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
#[test]
fn codec_roundtrip_and_corruption() {
    let mut codec = Codec::default();
    for bits in [Precision::Fp32, Precision::Fp16, Precision::Int8] {
        for seed in 0..100 {
            let v = vector(seed);
            let mut data = codec.encode(bits, &v).unwrap();
            let got = codec::decode(bits, 384, &data).unwrap();
            assert!(codec::decode(bits, 383, &data).is_none());
            assert!(codec::decode(bits, 384, &data[..data.len() - 1]).is_none());
            data[3] ^= 1;
            assert!(codec::decode(bits, 384, &data).is_none());
            if bits == Precision::Fp32 || seed == 0 {
                assert!(same(&v, &got));
            } else {
                let dot = crate::dinov3::cosine_similarity(&v, &got);
                assert!(
                    dot > if bits == Precision::Fp16 {
                        0.99999
                    } else {
                        0.9998
                    },
                    "{dot}"
                );
            }
        }
    }
    let mut v = vector(107);
    v.extend([
        0.,
        -0.,
        f32::from_bits(1),
        f32::MIN,
        f32::MAX,
        f32::INFINITY,
        f32::from_bits(0xffc05321),
    ]);
    let blob = codec.encode(Precision::Fp32, &v).unwrap();
    assert!(blob.len() < v.len() * 4);
    assert!(same(
        &v,
        &codec::decode(Precision::Fp32, v.len(), &blob).unwrap()
    ));
    assert!(codec.encode(Precision::Fp16, &v).is_err());
    assert!(codec.encode(Precision::Int8, &v).is_err());
}

fn legacy(root: &str) -> Connection {
    let db = Connection::open(get_cache_path(root)).unwrap();
    db.execute_batch("CREATE TABLE ImageFeatures(
        FilePath TEXT PRIMARY KEY, FileName TEXT NOT NULL, FileSize INTEGER NOT NULL,
        LastModified INTEGER NOT NULL, DinoFeatures BLOB NOT NULL, DinoFeatureLength INTEGER NOT NULL,
        CreatedAt INTEGER NOT NULL, UpdatedAt INTEGER NOT NULL);
        CREATE TABLE DatabaseVersion(Version INTEGER PRIMARY KEY, AppliedAt INTEGER NOT NULL);
        INSERT INTO DatabaseVersion VALUES(1,1700000000);
        CREATE INDEX idx_imagefeatures_lastmodified ON ImageFeatures(LastModified);").unwrap();
    db
}
#[test]
fn legacy_conversion_and_precision_upgrade() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let file = dir.path().join("多语言.png");
    std::fs::write(&file, b"synthetic").unwrap();
    let path = file.to_str().unwrap();
    let v = vector(7);
    let conn = legacy(folder);
    store_features(&conn, path, &v)?;
    drop(conn);
    let stats = get_cache_stats(folder)?;
    assert!(stats.legacy);
    assert_eq!(stats.precision, Precision::Fp32);
    let read = || -> Result<Vec<f32>, String> {
        let db = open_cache(folder)?;
        let got = get_features(&db, path, 384)?.unwrap();
        let all = load_all_features(&db, 384)?;
        assert!(same(&got, &all[path].features));
        Ok(got)
    };
    assert!(same(&v, &read()?));
    apply_precision(folder, Precision::Fp32)?;
    assert!(!get_cache_stats(folder)?.legacy);
    assert!(same(&v, &read()?));
    for mode in [Precision::Fp16, Precision::Int8] {
        apply_precision(folder, mode)?;
        let before = read()?;
        assert!(crate::dinov3::cosine_similarity(&v, &before) > 0.999);
        assert_eq!(get_cache_stats(folder)?.precision, mode);
        apply_precision(folder, mode)?;
        assert!(same(&before, &read()?));
    }
    apply_precision(folder, Precision::Fp32)?;
    let stats = get_cache_stats(folder)?;
    assert_eq!((stats.cached_count, stats.pending), (0, 1));
    let db = open_cache(folder)?;
    assert!(get_features(&db, path, 384)?.is_none());
    assert!(load_all_features(&db, 384)?.is_empty());
    store_features(&db, path, &v)?;
    drop(db);
    assert_eq!(get_cache_stats(folder)?.pending, 0);
    assert!(same(&v, &read()?));
    Ok(())
}
#[test]
fn interrupted_conversion_rolls_back() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let db = legacy(folder);
    db.execute_batch("INSERT INTO ImageFeatures VALUES ('a','a',1,1,X'0000803F',1,0,0),('b','b',1,1,X'01',1,0,0);").unwrap();
    drop(db);
    assert!(apply_precision(folder, Precision::Fp16).is_err());
    let stats = get_cache_stats(folder)?;
    assert!(stats.legacy);
    assert_eq!(stats.cached_count, 2);
    let db = open_cache(folder)?;
    assert!(!table(&db, "Vectors")?);
    assert_eq!(load_all_features(&db, 1)?["a"].features, vec![1.]);
    Ok(())
}
#[test]
fn new_and_cleared_caches_default_to_int8() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let file = dir.path().join("sample.png");
    std::fs::write(&file, b"x").unwrap();
    let path = file.to_str().unwrap();
    let v = vector(42);
    assert_eq!(get_cache_stats(folder)?.precision, Precision::Int8);
    store_features(&open_cache(folder)?, path, &v)?;
    let stats = get_cache_stats(folder)?;
    assert_eq!((stats.precision, stats.cached_count), (Precision::Int8, 1));
    let restored = get_features(&open_cache(folder)?, path, v.len())?.unwrap();
    let encoded = Codec::default().encode(Precision::Int8, &v)?;
    assert!(same(
        &restored,
        &codec::decode(Precision::Int8, v.len(), &encoded).unwrap()
    ));

    apply_precision(folder, Precision::Fp16)?;
    assert_eq!(Layout::read(&open_cache(folder)?)?.mode, Precision::Fp16);
    clear_cache(folder)?;
    assert_eq!(Layout::read(&open_cache(folder)?)?.mode, Precision::Int8);
    Ok(())
}

#[test]
fn compact_new_scan_preserves_rows_and_precision() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let file = dir.path().join("sample.png");
    std::fs::write(&file, b"x").unwrap();
    let path = file.to_str().unwrap();
    let v = vector(19);
    apply_precision(folder, Precision::Fp32)?;
    store_features(&open_cache(folder)?, path, &v)?;
    for _ in 0..2 {
        apply_precision(folder, Precision::Fp32)?;
        let db = open_cache(folder)?;
        assert!(same(&get_features(&db, path, 384)?.unwrap(), &v));
        assert_eq!(get_cache_stats(folder)?.precision, Precision::Fp32);
    }
    Ok(())
}

#[test]
fn damaged_compact_row_is_a_miss_and_blocks_conversion() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let a = dir.path().join("a.png");
    let b = dir.path().join("b.png");
    apply_precision(folder, Precision::Fp32)?;
    let mut conn = open_cache(folder)?;
    let tx = conn.transaction().unwrap();
    for path in [&a, &b] {
        std::fs::write(path, b"x").unwrap();
        store_features(&tx, path.to_str().unwrap(), &vector(13))?;
    }
    tx.execute(
        "UPDATE Vectors SET data=zeroblob(length(data)) WHERE key LIKE '%b.png'",
        [],
    )
    .unwrap();
    tx.commit().unwrap();
    drop(conn);
    assert!(apply_precision(folder, Precision::Int8).is_err());
    let conn = open_cache(folder)?;
    assert_eq!(get_cache_stats(folder)?.precision, Precision::Fp32);
    assert!(get_features(&conn, b.to_str().unwrap(), 384)?.is_none());
    let loaded = load_all_features(&conn, 384)?;
    assert_eq!(loaded.len(), 1);
    assert!(same(&loaded[a.to_str().unwrap()].features, &vector(13)));
    Ok(())
}

#[test]
fn cleanup_protects_external_and_unavailable_paths() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let root = dir.path().join("folder");
    let nested = root.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    let folder = root.to_str().unwrap();
    let db = open_cache(folder)?;
    for path in [
        root.join("missing.png"),
        root.join(".hidden.png"),
        dir.path().join("query.png"),
        nested.join("away.png"),
    ] {
        std::fs::write(&path, b"x").unwrap();
        store_features(&db, path.to_str().unwrap(), &vector(3))?;
        std::fs::remove_file(&path).unwrap();
    }
    std::fs::remove_dir(&nested).unwrap();
    drop(db);
    let keep = root.join("missing.png");
    let seen = std::collections::HashSet::from([keep.to_str().unwrap()]);
    assert_eq!(prune_missing(folder, Some(&seen))?, 0);
    assert_eq!(prune_missing(folder, None)?, 1);
    assert_eq!(get_cache_stats(folder)?.cached_count, 3);
    let db = open_cache(folder)?;
    let map = load_all_features(&db, 384)?;
    assert!(map.contains_key(dir.path().join("query.png").to_str().unwrap()));
    Ok(())
}

#[test]
fn ten_thousand_rows() -> Result<(), String> {
    let dir = tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    let mut db = legacy(folder);
    let tx = db.transaction().unwrap();
    let path = |i| format!("{folder}/set/generated_sample_{i:07}_rgb.png");
    {
        let mut add = tx
            .prepare("INSERT INTO ImageFeatures VALUES(?1,?2,?3,?4,?5,384,1700000000,1700000000)")
            .unwrap();
        for i in 1..=10000 {
            let bytes: Vec<u8> = vector(i).into_iter().flat_map(f32::to_le_bytes).collect();
            add.execute(params![
                path(i),
                format!("generated_sample_{i:07}_rgb.png"),
                3000000 + i,
                133988460000000000i64 + i as i64,
                bytes
            ])
            .unwrap();
        }
    }
    tx.commit().unwrap();
    drop(db);
    let original = get_cache_stats(folder)?.cache_size_bytes;
    eprintln!("old bytes={original}");
    let mut prev = original;
    // Compare each mode against the very same unquantized source.
    let source = dir.path().join("source.sqlite");
    std::fs::copy(get_cache_path(folder), &source).unwrap();
    for mode in [Precision::Fp32, Precision::Fp16, Precision::Int8] {
        std::fs::copy(&source, get_cache_path(folder)).unwrap();
        apply_precision(folder, mode)?;
        let stats = get_cache_stats(folder)?;
        eprintln!(
            "{mode:?} bytes={} ratio={:.3}",
            stats.cache_size_bytes,
            stats.cache_size_bytes as f64 / original as f64
        );
        assert!(stats.cache_size_bytes < prev);
        prev = stats.cache_size_bytes;
        assert_eq!((stats.cached_count, stats.pending), (10000, 0));
        let conn = open_cache(folder)?;
        let rows = load_all_features(&conn, 384)?;
        assert_eq!(rows.len(), 10000);
        for i in 1..=10000 {
            let row = &rows[&path(i)];
            let v = vector(i);
            if mode == Precision::Fp32 {
                assert!(same(&row.features, &v));
            } else {
                assert!(crate::dinov3::cosine_similarity(&row.features, &v) > 0.999);
            }
        }
    }
    Ok(())
}
