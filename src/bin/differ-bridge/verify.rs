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
        use fast_image_resize::{
            FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
            images::{Image, ImageRef},
        };
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .ok()?;
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(128 << 20);
        limits.max_image_width = Some(16384);
        limits.max_image_height = Some(16384);
        reader.limits(limits);
        let img = reader.decode().ok()?;
        let aspect = img.width() as f32 / img.height() as f32;
        // Reduce once with SIMD. Derive the gradient hash from the small proof.
        let (w, h) = (img.width(), img.height());
        let img = img.into_rgba8();
        let src = ImageRef::new(w, h, img.as_raw(), PixelType::U8x4).ok()?;
        let mut dst = Image::new(64, 64, PixelType::U8x4);
        let opts = ResizeOptions::new()
            .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
            .use_alpha(false);
        Resizer::new().resize(&src, &mut dst, Some(&opts)).ok()?;
        let small =
            image::DynamicImage::ImageRgba8(image::RgbaImage::from_raw(64, 64, dst.into_vec())?);
        let gray = small.thumbnail_exact(9, 8).into_luma8();
        let mut hash = 0;
        for row in gray.as_raw().chunks_exact(9) {
            for pair in row.windows(2) {
                hash = (hash << 1) | u64::from(pair[0] > pair[1]);
            }
        }
        Some(Self {
            aspect,
            hash,
            rgba: small.into_rgba8().into_raw(),
        })
    }
    pub fn signature(&self) -> i64 {
        self.hash as i64
    }

    pub fn quick_matches(&self, other: &Self, same_pid: bool) -> bool {
        if !self.matches(other, same_pid) {
            return false;
        }
        if same_pid || self.rgba == other.rgba {
            return true;
        }
        // Without a semantic candidate score, reject low-detail thumbnails
        // and insist on a lower mean pixel error.
        let range = self
            .rgba
            .chunks_exact(4)
            .map(|p| p[0] as i32 + p[1] as i32 + p[2] as i32)
            .fold((765, 0), |(min, max), v| (min.min(v), max.max(v)));
        range.1 - range.0 >= 96
            && self
                .rgba
                .iter()
                .zip(&other.rgba)
                .map(|(a, b)| a.abs_diff(*b) as usize)
                .sum::<usize>()
                <= self.rgba.len()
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
