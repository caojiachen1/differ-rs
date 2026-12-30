//! Mixed CPU/CUDA decode and Lanczos3 resampling. Each worker queues one packed
//! RGB image as soon as it is ready. The GPU does not wait for slow peers.
use super::*;
use fast_image_resize::{images::Image, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use std::sync::mpsc::sync_channel;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use zune_jpeg::{
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace},
    JpegDecoder,
};

enum Pixels {
    Host(Vec<u8>),
    Device(CudaSlice<u8>),
}
#[derive(Default)]
struct Decoder {
    file: Vec<u8>,
    pixels: Vec<u8>,
    png_scratch: fast_png::Scratch,
    resizer: Resizer,
    gpu: Option<nvjpeg::Jpeg>,
    module: Option<Arc<CudaModule>>,
}

impl Decoder {
    // Borrow the encoded stream directly, and keep one full-size RGB allocation
    // per worker during a call. Unusual color spaces use the generic decoder.
    fn jpeg(&mut self, data: &[u8], side: usize) -> Option<Pixels> {
        if let (Some(gpu), Some(module)) = (&mut self.gpu, &self.module) {
            if let Ok(rgb) = gpu.resize(module, side, data) {
                return Some(Pixels::Device(rgb));
            }
        }
        let mut decoder = JpegDecoder::new(ZCursor::new(data));
        decoder.decode_headers().ok()?;
        let (w, h) = decoder.dimensions()?;
        let len = decoder.output_buffer_size()?;
        if decoder.output_colorspace() != Some(ColorSpace::RGB) || len > 64 * 1024 * 1024 {
            return None;
        }
        if self.pixels.len() < len {
            self.pixels.resize(len, 0);
        }
        decoder.decode_into(&mut self.pixels[..len]).ok()?;
        resize_rgb(
            &mut self.resizer,
            w as u32,
            h as u32,
            &self.pixels[..len],
            side as u32,
        )
        .ok()
    }

    // Reuse the full-size decode buffer. Filter RGBA channels independently
    // and strip alpha only after downsampling, matching into_rgb8 semantics.
    fn png(&mut self, data: &[u8], side: u32) -> Option<Pixels> {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        let mut reader = decoder.read_info().ok()?;
        let info = reader.info();
        if info.bit_depth != png::BitDepth::Eight
            || !matches!(info.color_type, png::ColorType::Rgb | png::ColorType::Rgba)
            || info.animation_control.is_some()
        {
            return None;
        }
        let len = reader.output_buffer_size()?;
        if len > 64 << 20 {
            return None;
        }
        let (w, h) = (info.width, info.height);
        let rgb = info.color_type == png::ColorType::Rgb;
        #[cfg(target_arch = "x86_64")]
        if side == 256 {
            if let Some(scaled) = self.png_scratch.scaled(data, info) {
                return match scaled {
                    fast_png::Scaled::Rgb(out) => Some(Pixels::Host(out)),
                    fast_png::Scaled::Rows(rows) => {
                        resize_png(&mut self.resizer, w, side, rows, side, rgb)
                    }
                };
            }
        }
        if self.pixels.len() < len {
            self.pixels.resize(len, 0);
        }
        let pixels = &mut self.pixels[..len];

        if self.png_scratch.decode(data, info, pixels).is_none() {
            reader.next_frame(pixels).ok()?;
        }
        resize_png(&mut self.resizer, w, h, pixels, side, rgb)
    }

    fn resize(&mut self, data: &[u8], side: u32) -> Result<Pixels> {
        if data.starts_with(&[0xff, 0xd8]) {
            let timer = profile::now();
            let decoded = self.jpeg(data, side as usize);
            profile::add(timer, |t| &mut t.jpeg);
            if let Some(rgb) = decoded {
                return Ok(rgb);
            }
        }
        if data.starts_with(b"\x89PNG\r\n\x1a\n") {
            if let Some(rgb) = self.png(data, side) {
                return Ok(rgb);
            }
        }
        let timer = profile::now();
        if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
            use image::ImageDecoder;
            let webp = image::codecs::webp::WebPDecoder::new(std::io::Cursor::new(data))?;
            if !webp.has_animation()
                && webp.color_type() == image::ColorType::Rgb8
                && webp.total_bytes() <= 32 << 20
            {
                let len = webp.total_bytes() as usize;
                let (w, h) = webp.dimensions();
                if self.pixels.len() < len {
                    self.pixels.resize(len, 0);
                }
                let pixels = &mut self.pixels[..len];
                webp.read_image(pixels)?;
                profile::add(timer, |t| &mut t.other);
                let timer = profile::now();
                let out = resize_rgb(&mut self.resizer, w, h, pixels, side);
                profile::add(timer, |t| &mut t.resize);
                return out;
            }
        }
        let other = image::load_from_memory(data)?.into_rgb8();
        profile::add(timer, |t| &mut t.other);
        let timer = profile::now();
        let result = resize_rgb(
            &mut self.resizer,
            other.width(),
            other.height(),
            other.as_raw(),
            side,
        );
        profile::add(timer, |t| &mut t.resize);
        result
    }
}

fn resize_png(
    resizer: &mut Resizer,
    w: u32,
    h: u32,
    pixels: &[u8],
    side: u32,
    rgb: bool,
) -> Option<Pixels> {
    let timer = profile::now();
    if rgb {
        let out = resize_rgb(resizer, w, h, pixels, side).ok();
        profile::add(timer, |t| &mut t.resize);
        return out;
    }
    let src = fast_image_resize::images::ImageRef::new(w, h, pixels, PixelType::U8x4).ok()?;
    let mut dst = Image::new(side, side, PixelType::U8x4);
    let opts = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
        .use_alpha(false);
    resizer.resize(&src, &mut dst, Some(&opts)).ok()?;
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for pixel in dst.buffer().chunks_exact(4) {
        rgb.extend_from_slice(&pixel[..3]);
    }
    profile::add(timer, |t| &mut t.resize);
    Some(Pixels::Host(rgb))
}

fn resize_rgb(resizer: &mut Resizer, w: u32, h: u32, pixels: &[u8], side: u32) -> Result<Pixels> {
    if (w, h) == (side, side) {
        return Ok(Pixels::Host(pixels[..(3 * side * side) as usize].to_vec()));
    }
    let src = fast_image_resize::images::ImageRef::new(w, h, pixels, PixelType::U8x3)?;
    let mut dst = Image::new(side, side, PixelType::U8x3);
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer.resize(&src, &mut dst, Some(&opts))?;
    Ok(Pixels::Host(dst.into_vec()))
}

impl Dino {
    /// Decode encoded images and preserve input order. No feature caching.
    pub fn infer_images(&mut self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        if let [image] = images {
            // No producer thread or channel for a single query. Return the decoder
            // before propagating failures, just like the streaming worker pool.
            let mut decoder = Decoder {
                gpu: self.decoders.first_mut().and_then(Option::take),
                module: Some(self.module.clone()),
                ..Default::default()
            };
            let decoded = decoder.resize(image, self.side as u32);
            if let Some(slot) = self.decoders.first_mut() {
                *slot = decoder.gpu;
            }
            let pixels = decoded.context("image 1/1")?;
            match pixels {
                Pixels::Host(rgb) => return Ok(vec![self.infer(&rgb)?]),
                Pixels::Device(rgb) => {
                    let copy = self
                        .stream
                        .memcpy_dtod(&rgb, &mut self.input.slice_mut(..rgb.len()));
                    let result = copy
                        .map_err(Into::into)
                        .and_then(|_| self.infer_loaded(1, true));
                    if result.is_err() {
                        self.stream.synchronize()?;
                    }
                    if let Some(Some(jpeg)) = self.decoders.first() {
                        jpeg.outputs.give_back(rgb);
                    }
                    return Ok(vec![result?]);
                }
            }
        }
        let mut rows = vec![Vec::new(); images.len()];
        self.stream_images(
            images.len(),
            &AtomicBool::new(false),
            |decoder, i, side| decoder.resize(images[i], side),
            |index, result| {
                rows[index] =
                    result.with_context(|| format!("image {}/{}", index + 1, images.len()))?;
                Ok(())
            },
        )?;
        Ok(rows)
    }

    /// Read and decode on the same worker. Only resized RGB buffers enter the
    /// queue. A failed file consumes no graph slot and does not replay its batch.
    pub fn infer_files(
        &mut self,
        paths: &[&str],
        emit: impl FnMut(usize, Result<Vec<f32>>),
    ) -> Result<()> {
        self.infer_files_cancellable(paths, &AtomicBool::new(false), emit)
    }

    /// Finish callbacks for the running batch, then join all the workers
    /// before returning the decoder pool to the caller.
    pub fn infer_files_cancellable(
        &mut self,
        paths: &[&str],
        cancel: &AtomicBool,
        mut emit: impl FnMut(usize, Result<Vec<f32>>),
    ) -> Result<()> {
        self.stream_images(
            paths.len(),
            cancel,
            |decoder, i, side| {
                use std::io::Read;
                let timer = profile::now();
                decoder.file.clear();
                std::fs::File::open(paths[i])?.read_to_end(&mut decoder.file)?;
                profile::add(timer, |t| &mut t.read);
                let bytes = std::mem::take(&mut decoder.file);
                let result = decoder.resize(&bytes, side);
                if bytes.capacity() <= 16 << 20 {
                    decoder.file = bytes;
                }
                result
            },
            |i, result| {
                emit(i, result);
                Ok(())
            },
        )
    }

    fn stream_images(
        &mut self,
        count: usize,
        cancel: &AtomicBool,
        read: impl Fn(&mut Decoder, usize, u32) -> Result<Pixels> + Sync,
        mut emit: impl FnMut(usize, Result<Vec<f32>>) -> Result<()>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (batch, side) = (self.batch, self.side);
        let (tx, rx) = sync_channel(batch);
        let next = AtomicUsize::new(0);
        let mut pool = std::mem::take(&mut self.decoders);
        let workers = pool.len().min(count);
        let outputs = pool
            .iter()
            .flatten()
            .next()
            .map(|j| j.outputs.clone())
            .unwrap_or_default();
        let profiling = std::env::var_os("DIFFER_PROFILE").is_some();
        let wall = Instant::now();
        let mut batch_time = std::time::Duration::ZERO;
        let result = std::thread::scope(|scope| {
            // The caller owns inference and invokes the progress callback. Closing
            // the receiver before joining the producers also handles early errors.
            let next = &next;
            let read = &read;
            let slots = &mut pool[..workers];
            let module = self.module.clone();
            // A few producers can be waiting for a CUDA stream while the
            // others decode. Don't monopolize Rayon's global pool during I/O.
            let mut jobs = Vec::with_capacity(workers);
            for slot in slots {
                let tx = tx.clone();
                let module = module.clone();
                jobs.push(scope.spawn(move || {
                    profile::start(profiling);
                    let mut decoder = Decoder {
                        gpu: slot.take(),
                        module: Some(module),
                        ..Default::default()
                    };
                    while !cancel.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let res = read(&mut decoder, i, side as u32);
                        let timer = profile::now();
                        let sent = tx.send((i, res));
                        profile::add(timer, |t| &mut t.send);
                        if sent.is_err() {
                            break;
                        }
                    }
                    *slot = decoder.gpu;
                    profile::finish()
                }));
            }
            drop(tx);
            let consumed = (|| -> Result<()> {
                let mut pending = Vec::with_capacity(batch);
                let mut packed = Vec::new();
                let mut submit = |pending: &mut Vec<(usize, Pixels)>,
                                  emit: &mut dyn FnMut(usize, Result<Vec<f32>>) -> Result<()>|
                 -> Result<()> {
                    let timer = profiling.then(Instant::now);
                    self.run_batch(pending, &mut packed, emit, &outputs)?;
                    if let Some(t) = timer {
                        batch_time += t.elapsed();
                    }
                    Ok(())
                };
                for (i, result) in rx {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    match result {
                        Ok(pixels) => pending.push((i, pixels)),
                        Err(e) => emit(i, Err(e))?,
                    }
                    if pending.len() == batch {
                        submit(&mut pending, &mut emit)?;
                    }
                }
                if !pending.is_empty() && !cancel.load(Ordering::Relaxed) {
                    submit(&mut pending, &mut emit)?;
                }

                Ok(())
            })();
            // The receiver has gone away even on an early callback failure.
            // Join every producer before returning its decoder to the model.
            let mut failed = false;
            let mut stats = profile::Stats::default();
            for job in jobs {
                match job.join() {
                    Ok(t) => stats.merge(t),
                    Err(_) => failed = true,
                }
            }
            if profiling {
                stats.report();
                eprintln!(
                    "profile scan_ms={} batches_ms={}",
                    wall.elapsed().as_millis(),
                    batch_time.as_millis()
                );
            }
            ensure!(!failed, "image worker panicked");
            ensure!(!cancel.load(Ordering::Relaxed), "inference cancelled");
            consumed
        });
        self.decoders = pool;
        result
    }

    fn run_batch(
        &mut self,
        pending: &mut Vec<(usize, Pixels)>,
        packed: &mut Vec<u8>,
        emit: &mut dyn FnMut(usize, Result<Vec<f32>>) -> Result<()>,
        outputs: &nvjpeg::OutputPool,
    ) -> Result<()> {
        let stride = self.side * self.side * 3;
        let upload = (|| -> Result<Vec<f32>> {
            // Keep CPU images contiguous for a single upload. The indexed
            // callbacks preserve the original mapping after this partition.
            pending.sort_unstable_by_key(|(_, pixels)| matches!(pixels, Pixels::Device(_)));
            packed.clear();
            for (slot, (_, pixels)) in pending.iter().enumerate() {
                match pixels {
                    Pixels::Host(src) => packed.extend_from_slice(src),
                    Pixels::Device(src) => self.stream.memcpy_dtod(
                        src,
                        &mut self.input.slice_mut(slot * stride..(slot + 1) * stride),
                    )?,
                }
            }
            if !packed.is_empty() {
                self.stream
                    .memcpy_htod(packed.as_slice(), &mut self.input)?;
            }
            // Keep the original batch graph for scan tails, even one-row tails.
            self.infer_loaded(pending.len(), false)
        })();
        // Even on a failed submission, retain source allocations until copies finish.
        if upload.is_err() {
            self.stream.synchronize()?;
        }
        let out = upload?;
        for ((id, pixels), v) in pending.drain(..).zip(out.chunks_exact(H)) {
            if let Pixels::Device(d) = pixels {
                outputs.give_back(d);
            }
            emit(id, Ok(v.to_vec()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    #[test]
    fn reusable_webp_buffer_matches_image_decoder() -> Result<()> {
        let mut decoder = Decoder::default();
        for (w, h) in [(727, 459), (56, 71), (256, 256)] {
            let pic = RgbImage::from_fn(w, h, |x, y| Rgb([x as u8, y as u8, (x ^ y) as u8]));
            let mut cursor = Cursor::new(Vec::new());
            pic.write_to(&mut cursor, ImageFormat::WebP)?;
            let bytes = cursor.get_ref();
            let Pixels::Host(got) = decoder.resize(bytes, 256)? else {
                unreachable!()
            };
            let reference = image::load_from_memory(bytes)?.into_rgb8();
            let Pixels::Host(expected) =
                resize_rgb(&mut Resizer::new(), w, h, reference.as_raw(), 256)?
            else {
                unreachable!()
            };
            assert!(got == expected);
            assert!(decoder.resize(&bytes[..16], 256).is_err());
        }
        Ok(())
    }

    #[test]
    fn reusable_png_scratch_matches_rgb_conversion() -> Result<()> {
        let mut decoder = Decoder::default();
        for (w, h) in [(773, 419), (36, 23), (256, 256), (511, 481)] {
            let rgba = image::RgbaImage::from_fn(w, h, |x, y| {
                image::Rgba([x as u8, y as u8, (x ^ y) as u8, (x + y) as u8])
            });
            let mut buf = Cursor::new(Vec::new());
            rgba.write_to(&mut buf, ImageFormat::Png)?;
            let Pixels::Host(actual) = decoder.png(buf.get_ref(), 256).unwrap() else {
                unreachable!()
            };
            let rgb = image::load_from_memory(buf.get_ref())?.into_rgb8();
            let Pixels::Host(expected) = resize_rgb(&mut Resizer::new(), w, h, rgb.as_raw(), 256)?
            else {
                unreachable!()
            };
            assert!(actual == expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13 nvJPEG, SM80+ and local weights"]
    fn wide_tall_and_shared_large_jpeg_match_cpu() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
        let mut model = Dino::load(&path, 224, 2)?;
        let jpeg = model
            .decoders
            .iter_mut()
            .flatten()
            .next()
            .context("nvJPEG")?;
        // Exercise >256 filter taps in both axes and route one decode
        // through the shared pool (>8 MiB RGB). No external image files.
        for (w, h) in [(12288, 91), (93, 12288), (4097, 3072), (123, 91)] {
            let image = image::GrayImage::from_fn(w, h, |x, y| {
                image::Luma([((x / 4 + y / 5) % 251) as u8])
            });
            let mut encoded = Vec::new();
            image::codecs::jpeg::JpegEncoder::new(&mut encoded).encode(
                image.as_raw(),
                w,
                h,
                image::ExtendedColorType::L8,
            )?;
            let rgb = image::load_from_memory(&encoded)?.into_rgb8();
            let Pixels::Host(reference) = resize_rgb(&mut Resizer::new(), w, h, rgb.as_raw(), 224)?
            else {
                unreachable!()
            };
            let device = jpeg.resize(&model.module, 224, &encoded)?;
            let actual = model.stream.clone_dtoh(&device)?;
            model.stream.synchronize()?;
            assert_eq!(actual.len(), reference.len());
            let mae = actual
                .iter()
                .zip(&reference)
                .map(|(x, y)| x.abs_diff(*y) as f64)
                .sum::<f64>()
                / actual.len() as f64;
            assert!(mae < 1.0, "mean RGB error {mae}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13 nvJPEG, SM80+ and local weights"]
    fn mixed_device_and_cpu_inputs() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
        let mut model = Dino::load(&path, 256, 4)?;
        let mut cpu = Decoder::default();
        let mut jpeg = nvjpeg::Jpeg::new(model.stream.context())?;
        let mut images = Vec::new();
        let mut reference = Vec::new();
        for (i, (w, h)) in [
            (1023, 641),
            (75, 101),
            (801, 705),
            (48, 60),
            (4096, 131),
            (810, 950),
            (32, 75),
        ]
        .into_iter()
        .enumerate()
        {
            let image = RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    (x / 3 + y / 9) as u8,
                    (y / 4 + i as u32 * 23) as u8,
                    ((x / 8) ^ (y / 7)) as u8,
                ])
            });
            let mut bytes = Cursor::new(Vec::new());
            image.write_to(
                &mut bytes,
                if w > 100 {
                    ImageFormat::Jpeg
                } else {
                    ImageFormat::Png
                },
            )?;
            let data = bytes.into_inner();
            let Pixels::Host(rgb) = cpu.resize(&data, 256)? else {
                unreachable!()
            };
            reference.push(model.infer(&rgb)?);
            if w > 100 {
                let device = jpeg.resize(&model.module, 256, &data)?;
                let actual = model.stream.clone_dtoh(&device)?;
                model.stream.synchronize()?;
                let mae = rgb
                    .iter()
                    .zip(actual)
                    .map(|(a, b)| a.abs_diff(b) as f64)
                    .sum::<f64>()
                    / rgb.len() as f64;
                eprintln!("mean RGB error {mae:.4}");
                assert!(mae < 1.);
            }
            images.push(data);
        }
        let encoded = images.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let loaded = model.decoders.iter().flatten().count();
        assert!(loaded > 0);
        let mut broken = encoded.clone();
        broken.insert(1, b"invalid");
        assert!(model.infer_images(&broken).is_err());
        let actual = model.infer_images(&encoded)?;
        assert_eq!(loaded, model.decoders.iter().flatten().count());
        assert_eq!(model.infer_images(&encoded)?.len(), actual.len());
        assert_eq!(actual.len(), reference.len());
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        for (a, b) in actual.iter().zip(&reference) {
            let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
            eprintln!("mixed CLS cosine {cos:.6}");
            assert!(cos > 0.995);
        }
        Ok(())
    }
}
