use super::{MAX_IMAGE, Result, ensure};
use std::{fs::File, io::Read, path::Path};

pub fn read(path: &Path) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(path)?
        .take((MAX_IMAGE + 1) as u64)
        .read_to_end(&mut data)?;
    ensure!(data.len() <= MAX_IMAGE);
    Ok(data)
}

// DINO similarity alone is not evidence of a duplicate. Compare shape,
// luminance gradients and a small RGBA proof, including localized differences.
pub struct Print {
    aspect: f32,
    hash: u64,
    rgba: Vec<u8>,
}
impl Print {
    pub fn new(bytes: &[u8]) -> Option<Self> {
        match image::guess_format(bytes).ok()? {
            image::ImageFormat::Jpeg => (),
            image::ImageFormat::Png if !bytes.windows(4).any(|s| s == b"acTL") => (),
            image::ImageFormat::WebP if !bytes.windows(4).any(|s| s == b"ANIM") => (),
            _ => return None, // never suppress animations based on a single frame
        }
        let img = image::load_from_memory(bytes).ok()?;
        let gray = img.thumbnail_exact(9, 8).into_luma8();
        let mut hash = 0;
        for row in gray.as_raw().chunks_exact(9) {
            for pair in row.windows(2) {
                hash = (hash << 1) | u64::from(pair[0] > pair[1]);
            }
        }
        Some(Self {
            aspect: img.width() as f32 / img.height() as f32,
            hash,
            rgba: img.thumbnail_exact(64, 64).into_rgba8().into_raw(),
        })
    }
    pub fn matches(&self, other: &Self, same_pid: bool) -> bool {
        if (self.aspect / other.aspect - 1.).abs() > 0.008
            || (self.hash ^ other.hash).count_ones() > if same_pid { 10 } else { 5 }
        {
            return false;
        }
        let mut sum = 0usize;
        for (&a, &b) in self.rgba.iter().zip(&other.rgba) {
            let diff = a.abs_diff(b);
            if diff > if same_pid { 64 } else { 32 } {
                return false;
            }
            sum += diff as usize;
        }
        sum <= self.rgba.len() * if same_pid { 4 } else { 2 }
    }
}
