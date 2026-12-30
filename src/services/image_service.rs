//! Image service for folder scanning and thumbnail generation.

use std::fs;
use std::path::Path;
use std::time::SystemTime;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use image::codecs::jpeg::JpegEncoder;
use image::DynamicImage;
use walkdir::WalkDir;
use crate::state::ImageEntry;
/// Supported image file extensions.
const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "bmp", "gif", "webp"];

/// Check if a file is a supported image based on extension.
fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| IMAGE_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Progress update emitted during a folder scan.
pub struct ScanProgress {
    /// Image files found so far.
    pub files_found: usize,
    /// Seconds elapsed since the scan started.
    pub elapsed_secs: f64,
}

/// Scan a folder for images.
///
/// Metadata comes straight from the directory enumeration (walkdir's
/// DirEntry metadata on Windows is the FindFirstFile data — no extra stat
/// syscall per file), which is what makes 100k-file folders scan in about
/// a second. Thumbnails are NOT generated here: the UI requests them
/// lazily per visible window via [`get_thumbnails_batch`].
pub fn scan_folder(folder_path: &str, recursive: bool) -> Result<Vec<ImageEntry>, String> {
    scan_folder_with_progress(folder_path, recursive, |_| {})
}

/// Scan a folder, reporting progress roughly every 250 ms
/// (`files_found`, `files_per_second`).
pub fn scan_folder_with_progress(
    folder_path: &str,
    recursive: bool,
    on_progress: impl FnMut(ScanProgress),
) -> Result<Vec<ImageEntry>, String> {
    scan_cancellable(folder_path, recursive, &super::Cancellation::default(), on_progress)
}

pub fn scan_cancellable(
    folder_path: &str,
    recursive: bool,
    cancel: &super::Cancellation,
    mut on_progress: impl FnMut(ScanProgress),
) -> Result<Vec<ImageEntry>, String> {
    cancel.check()?;
    let start = std::time::Instant::now();
    let mut last_emit = std::time::Instant::now();

    let path = Path::new(folder_path);
    if !path.exists() {
        return Err(format!("Folder does not exist: {}", folder_path));
    }
    if !path.is_dir() {
        return Err(format!("Path is not a directory: {}", folder_path));
    }

    let mut entries = Vec::new();

    let walker = if recursive {
        WalkDir::new(path).into_iter()
    } else {
        WalkDir::new(path).max_depth(1).into_iter()
    };

    for entry in walker.filter_entry(|e| {
        // Skip hidden directories, but never filter out the scan root itself
        e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.')
    }) {
        cancel.check()?;
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                log::warn!("Error walking directory: {}", e);
                continue;
            }
        };

        if !entry.file_type().is_file() {
            continue;
        }

        if !is_image_file(entry.path()) {
            continue;
        }

        // Metadata from the enumeration itself — no per-file stat syscall
        let metadata = match entry.metadata() {
            Ok(m) => m,
            Err(e) => {
                log::warn!("Error reading metadata for {:?}: {}", entry.path(), e);
                continue;
            }
        };

        let file_path = entry.path();
        let timestamp = metadata.modified().ok();
        let modified = timestamp
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);

        entries.push(ImageEntry {
            path: file_path.to_string_lossy().to_string(),
            file_name: file_path.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            file_size: metadata.len(),
            modified,
            modified_filetime: timestamp.map(super::cache_service::to_filetime),
            thumbnail: None,
        });

        if last_emit.elapsed().as_millis() >= 250 {
            last_emit = std::time::Instant::now();
            on_progress(ScanProgress {
                files_found: entries.len(),
                elapsed_secs: start.elapsed().as_secs_f64(),
            });
        }
    }

    on_progress(ScanProgress {
        files_found: entries.len(),
        elapsed_secs: start.elapsed().as_secs_f64(),
    });

    cancel.check()?;
    // Sort by file name
    entries.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    cancel.check()?;

    Ok(entries)
}

/// In-memory thumbnail cache: paths -> base64 JPEG, bounded so a long
/// browsing session on a 100k-image folder cannot grow without limit.
const THUMB_CACHE_CAP: usize = 4096;

fn thumb_cache() -> &'static std::sync::Mutex<std::collections::HashMap<String, String>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Generate base64 thumbnails for a batch of images in parallel, served
/// from the bounded in-memory cache where possible (`force` bypasses the
/// cache read — used by the UI's "reload thumbnail" action; successful
/// results are written back either way). Returns one entry per input path
/// (None when the thumbnail could not be generated).
///
/// Two-phase: cache lookups and write-backs take the lock briefly around
/// the parallel decode, so concurrent thumbnail batches (e.g. scrolling
/// during a folder extraction) decode in parallel instead of serializing
/// behind one mutex held across every JPEG decode.
pub fn get_thumbnails_batch(paths: &[String], size: u32, force: bool) -> Vec<Option<String>> {
    use rayon::prelude::*;

    // Phase 1: resolve cache hits
    let cache = thumb_cache().lock().unwrap_or_else(|e| e.into_inner());
    let hits: Vec<Option<String>> = paths
        .iter()
        .map(|p| {
            if force {
                None
            } else {
                cache.get(p).cloned()
            }
        })
        .collect();
    drop(cache);

    // Phase 2: decode the misses in parallel, no lock held
    let decoded: Vec<Option<String>> = hits
        .par_iter()
        .zip(paths.par_iter())
        .map(|(hit, p)| match hit {
            Some(b64) => Some(b64.clone()),
            None => thumbnail_base64(p, size), // failed lookups are not cached; retryable
        })
        .collect();

    // Phase 3: write results back under a capacity bound
    let mut cache = thumb_cache().lock().unwrap_or_else(|e| e.into_inner());
    for (p, r) in paths.iter().zip(&decoded) {
        if let Some(b64) = r {
            if !cache.contains_key(p) {
                if cache.len() >= THUMB_CACHE_CAP {
                    // Drop ~256 pseudo-oldest entries: cheap, avoids a full
                    // LRU bookkeeping structure on the hot path
                    let victims: Vec<String> = cache
                        .keys()
                        .take(256)
                        .cloned()
                        .collect();
                    for v in victims {
                        cache.remove(&v);
                    }
                }
                cache.insert(p.clone(), b64.clone());
            }
        }
    }
    decoded
}

/// Thumbnail dimensions preserving aspect ratio (never 0).
fn thumbnail_dims(width: u32, height: u32, size: u32) -> (u32, u32) {
    let (width, height) = (width.max(1), height.max(1));
    if width > height {
        (size.max(1), ((height as f32 / width as f32 * size as f32) as u32).max(1))
    } else {
        (((width as f32 / height as f32 * size as f32) as u32).max(1), size.max(1))
    }
}

/// Decode just enough source pixels for display. Never re-encode on the
/// native UI path. Preserve alpha for formats that support it.
pub fn decode_for_display(image_path: &str, size: u32) -> Result<image::RgbaImage, String> {
    let (img, (tw, th)) = read_scaled(image_path, size)?;
    if img.width().max(img.height()) < size || (img.width(), img.height()) == (tw, th) {
        return Ok(img.into_rgba8());
    }
    if let DynamicImage::ImageRgb8(rgb) = img {
        use fast_image_resize::{images::Image, PixelType, ResizeOptions, ResizeAlg, FilterType, Resizer};
        let src = Image::from_vec_u8(rgb.width(), rgb.height(), rgb.into_raw(), PixelType::U8x3)
            .map_err(|e| e.to_string())?;
        let mut dst = Image::new(tw, th, PixelType::U8x3);
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        Resizer::new().resize(&src, &mut dst, &opts).map_err(|e| e.to_string())?;
        let rgb = image::RgbImage::from_raw(tw, th, dst.into_vec()).ok_or("Invalid thumbnail dimensions")?;
        Ok(DynamicImage::ImageRgb8(rgb).into_rgba8())
    } else {
        Ok(img.thumbnail_exact(tw, th).into_rgba8())
    }
}

fn read_scaled(image_path: &str, size: u32) -> Result<(DynamicImage, (u32, u32)), String> {
    // Detect the format from the file CONTENT, not the extension: web-saved
    // files often carry mismatched extensions (png/avif/webp bytes named
    // .jpg), and image::open trusts the extension and would fail to decode.
    // Feature extraction already sniffs contents (load_from_memory), so this
    // also fixes thumbnails missing for images that extract just fine.
    let bytes = fs::read(image_path).map_err(|e| format!("Failed to read image: {}", e))?;

    let img = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| format!("Failed to detect image format: {}", e))?
        .decode()
        .map_err(|e| format!("Failed to decode image: {}", e))?;
    let dims = thumbnail_dims(img.width(), img.height(), size);
    Ok((img, dims))
}

/// Generate a thumbnail for an image.
///
/// # Arguments
/// * `image_path` - Path to the image file
/// * `size` - Maximum dimension (width or height) of the thumbnail
///
/// # Returns
/// JPEG-encoded thumbnail data as bytes.
pub fn generate_thumbnail(image_path: &str, size: u32) -> Result<Vec<u8>, String> {
    let (img, (new_width, new_height)) = read_scaled(image_path, size)?;

    // Fast integer downsampling (much faster than Lanczos3, fine for thumbnails)
    let resized = img.thumbnail_exact(new_width, new_height);

    // JPEG cannot encode alpha: always convert to RGB8 first
    // (this used to fail for RGBA PNG/WebP images)
    let rgb = DynamicImage::ImageRgb8(resized.to_rgb8());

    let mut buffer = Vec::new();
    let encoder = JpegEncoder::new_with_quality(std::io::Cursor::new(&mut buffer), 80);
    rgb.write_with_encoder(encoder)
        .map_err(|e| format!("Failed to encode thumbnail: {}", e))?;

    Ok(buffer)
}

/// Generate a base64-encoded JPEG thumbnail; None on failure.
pub fn thumbnail_base64(image_path: &str, size: u32) -> Option<String> {
    match generate_thumbnail(image_path, size) {
        Ok(data) => Some(BASE64.encode(data)),
        Err(e) => {
            log::warn!("Error generating thumbnail for {}: {}", image_path, e);
            None
        }
    }
}

/// Load an image file and return its raw bytes.
pub fn load_image_bytes(image_path: &str) -> Result<Vec<u8>, String> {
    fs::read(image_path)
        .map_err(|e| format!("Failed to read image file: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_scan_does_not_publish_a_catalog() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().to_str().unwrap();
        std::fs::write(dir.path().join("synthetic.png"), b"x").unwrap();
        let cancel = crate::services::Cancellation::default();
        let result = scan_cancellable(folder, true, &cancel, |_| cancel.cancel());
        assert_eq!(result.unwrap_err(), "已取消");
        assert_eq!(scan_folder(folder, true).unwrap().len(), 1);
    }

    #[test]
    fn test_is_image_file() {
        assert!(is_image_file(Path::new("test.jpg")));
        assert!(is_image_file(Path::new("test.JPEG")));
        assert!(is_image_file(Path::new("test.png")));
        assert!(is_image_file(Path::new("test.bmp")));
        assert!(is_image_file(Path::new("test.gif")));
        assert!(is_image_file(Path::new("test.webp")));
        assert!(!is_image_file(Path::new("test.txt")));
        assert!(!is_image_file(Path::new("test.pdf")));
        assert!(!is_image_file(Path::new("test")));
    }

    #[test]
    fn test_thumbnail_sniffs_mismatched_extension() {
        let tmp = tempfile::tempdir().unwrap();

        // PNG/WebP/GIF content named .jpg (web-saved files): thumbnails must
        // sniff the format from the content, not trust the extension
        let cases = [
            ("png_as_jpg.jpg", image::ImageFormat::Png),
            ("webp_as_jpg.jpg", image::ImageFormat::WebP),
            ("gif_as_jpg.jpg", image::ImageFormat::Gif),
        ];
        for (name, format) in cases {
            let path = tmp.path().join(name);
            let img = image::RgbImage::from_pixel(64, 48, image::Rgb([10, 200, 30]));
            img.save_with_format(&path, format).unwrap();
            let thumb = generate_thumbnail(path.to_str().unwrap(), 150)
                .unwrap_or_else(|e| panic!("thumbnail failed for {name}: {e}"));
            assert!(!thumb.is_empty());
        }
    }

    #[test]
    fn test_thumbnail_rgba_and_extreme_aspect() {
        let tmp = tempfile::tempdir().unwrap();

        // RGBA PNG (used to fail: JPEG cannot encode alpha)
        let rgba_path = tmp.path().join("rgba.png");
        let rgba = image::RgbaImage::from_pixel(64, 48, image::Rgba([255, 0, 0, 128]));
        rgba.save(&rgba_path).unwrap();
        let thumb = generate_thumbnail(rgba_path.to_str().unwrap(), 150).unwrap();
        assert!(!thumb.is_empty());

        // Extreme aspect ratio (used to compute a 0-height thumbnail)
        let wide_path = tmp.path().join("wide.png");
        let wide = image::RgbImage::new(2000, 3);
        wide.save(&wide_path).unwrap();
        let thumb = generate_thumbnail(wide_path.to_str().unwrap(), 150).unwrap();
        assert!(!thumb.is_empty());
    }
}
