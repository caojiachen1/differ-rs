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
