use anyhow::Result;
use dino_rs::Dino;
use image::{ImageFormat, Rgb, RgbImage};
use std::{io::Cursor, path::Path};

#[test]
fn invalid_shapes_are_rejected_before_cuda() {
    for (side, batch) in [(256, 0), (256, 129), (255, 8), (0, 8)] {
        assert!(Dino::load(Path::new("missing"), side, batch)
            .is_err_and(|e| e.to_string().contains("unsupported")));
    }
}

#[test]
#[ignore = "requires ViT-S/16 weights and an SM80+ GPU"]
fn order_tail_decode_and_recovery() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
    let mut model = Dino::load(&path, 256, 4)?;
    assert!(model.infer_images(&[])?.is_empty());
    assert!(model.infer(&[0; 3]).is_err());
    assert!(model.infer(&vec![0; 5 * 256 * 256 * 3]).is_err());

    let mut encoded = Vec::new();
    let mut expected = Vec::new();
    for i in 0..11 {
        let image = RgbImage::from_fn(256, 256, |x, y| {
            Rgb([(x + i * 29) as u8, (y * i) as u8, (x ^ y ^ i) as u8])
        });
        let format = if i % 2 == 0 {
            ImageFormat::Png
        } else {
            ImageFormat::Jpeg
        };
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format)?;
        let decoded = image::load_from_memory(bytes.get_ref())?.into_rgb8();
        expected.push(model.infer(decoded.as_raw())?);
        encoded.push(bytes.into_inner());
    }
    let refs: Vec<_> = encoded.iter().map(Vec::as_slice).collect();
    let mut bad = refs.clone();
    bad[7] = b"invalid";
    assert!(model
        .infer_images(&bad)
        .unwrap_err()
        .to_string()
        .contains("image 8/11"));
    let actual = model.infer_images(&refs)?;
    assert_eq!(actual.len(), expected.len());
    for (result, reference) in actual.iter().zip(&expected) {
        assert_eq!(result.len(), 384);
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        let cos = dot(result, reference) / (dot(result, result) * dot(reference, reference)).sqrt();
        assert!(
            cos > 0.99999,
            "wrong order or changed RGB input, cosine {cos}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ViT-S/16 weights and an SM80+ GPU"]
fn single_query_and_exact_search() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
    let mut model = Dino::load(&path, 256, 24)?;
    assert!(model.infer_images(&[b"invalid"]).is_err());
    for format in [ImageFormat::Jpeg, ImageFormat::Png] {
        let pic = RgbImage::from_fn(640, 420, |x, y| Rgb([x as u8, y as u8, (x ^ y) as u8]));
        let mut encoded = Cursor::new(Vec::new());
        pic.write_to(&mut encoded, format)?;
        let data = encoded.get_ref().as_slice();
        let one = model.infer_images(&[data])?.pop().unwrap();
        let batch = model.infer_images(&[data; 24])?;
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        let cos = dot(&one, &batch[0]) / (dot(&one, &one) * dot(&batch[0], &batch[0])).sqrt();
        eprintln!("single vs batch {format:?} cosine={cos:.10}");
        assert!(cos > 0.99999);
    }

    // Cross both a staging boundary and a partial tile. The CPU reference
    // deliberately includes cancellation, repeated scores and tiny values.
    let mut seed = 12345u32;
    let mut rows: Vec<Vec<f32>> = (0..4129)
        .map(|_| {
            (0..384)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32) as f32 / 4.0e10
                })
                .collect()
        })
        .collect();
    rows[1] = rows[0].clone();
    rows[3].fill(f32::MIN_POSITIVE);
    let refs = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
    assert!(model.search_index(&[&[1.0]]).is_err());
    let mut index = model.search_index(&refs)?;
    assert!(index.score(&[1.0]).is_err());
    for q in [0, 3, 4128] {
        let scores = index.score(refs[q])?;
        assert_eq!(scores.len(), refs.len());
        for (i, row) in refs.iter().enumerate() {
            let expected = row.iter().zip(refs[q]).map(|(x, y)| x * y).sum::<f32>();
            assert_eq!(scores[i].to_bits(), expected.to_bits(), "query {q} row {i}");
        }
    }
    Ok(())
}
