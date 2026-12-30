//! Mixed CPU/CUDA decode and Lanczos3 resampling. Each worker queues one packed
//! RGB image as soon as it is ready. The GPU does not wait for slow peers.
use super::*;
use fast_image_resize::{images::Image, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;
use std::sync::mpsc::sync_channel;

use std::sync::atomic::{AtomicUsize, Ordering};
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
    pixels: Vec<u8>,
    resizer: Resizer,

    gpu: Option<nvjpeg::Jpeg>,
    init: Option<Arc<CudaContext>>,
    module: Option<Arc<CudaModule>>,
}

impl Decoder {
    // Borrow the encoded stream directly, and keep one full-size RGB allocation
    // per worker during a call. Unusual color spaces use the generic decoder.
    fn jpeg(&mut self, data: &[u8], side: usize) -> Option<Pixels> {
        let mut decoder = JpegDecoder::new(ZCursor::new(data));
        decoder.decode_headers().ok()?;
        let (w, h) = decoder.dimensions()?;
        let len = decoder.output_buffer_size()?;
        if decoder.output_colorspace() != Some(ColorSpace::RGB) || len > 64 * 1024 * 1024 {
            return None;
        }
        // Small JPEGs are cheaper to decode inline than to submit to CUDA.
        if w * h >= 384 * 1024 && w <= 4096 && h <= 4096 {
            if let Some(ctx) = self.init.take() {
                self.gpu = nvjpeg::Jpeg::new(&ctx).ok();
            }
            if let (Some(gpu), Some(module)) = (&mut self.gpu, &self.module) {
                if let Ok(rgb) = gpu.resize(module, side, data) {
                    return Some(Pixels::Device(rgb));
                }
            }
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

    fn resize(&mut self, data: &[u8], side: u32) -> Result<Pixels> {
        if data.starts_with(&[0xff, 0xd8]) {
            if let Some(rgb) = self.jpeg(data, side as usize) {
                return Ok(rgb);
            }
        }
        let other = image::load_from_memory(data)?.into_rgb8();
        resize_rgb(
            &mut self.resizer,
            other.width(),
            other.height(),
            other.as_raw(),
            side,
        )
    }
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
        let mut rows = vec![Vec::new(); images.len()];
        self.stream_images(
            images.len(),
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
        mut emit: impl FnMut(usize, Result<Vec<f32>>),
    ) -> Result<()> {
        self.stream_images(
            paths.len(),
            |decoder, i, side| {
                let bytes = std::fs::read(paths[i])?;
                decoder.resize(&bytes, side)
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
        read: impl Fn(&mut Decoder, usize, u32) -> Result<Pixels> + Sync,
        mut emit: impl FnMut(usize, Result<Vec<f32>>) -> Result<()>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (batch, side) = (self.batch, self.side);
        let (tx, rx) = sync_channel(batch);
        let next = AtomicUsize::new(0);
        let workers = rayon::current_num_threads().min(count);
        let enable_jpeg = std::env::var_os("DIFFER_NO_NVJPEG").is_none();
        std::thread::scope(|scope| {
            // The caller owns inference and invokes the progress callback. Closing
            // the receiver before joining the producers also handles early errors.
            let next = &next;
            let read = &read;
            let ctx = self.stream.context().clone();
            let module = self.module.clone();
            let producer = scope.spawn(move || {
                (0..workers).into_par_iter().for_each(|_| {
                    let mut decoder = Decoder::default();
                    if enable_jpeg {
                        decoder.init = Some(ctx.clone());
                        decoder.module = Some(module.clone());
                    }
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        if tx.send((i, read(&mut decoder, i, side as u32))).is_err() {
                            break;
                        }
                    }
                });
            });
            let mut pending = Vec::with_capacity(batch);
            let mut packed = Vec::new();
            for (i, result) in rx {
                match result {
                    Ok(pixels) => pending.push((i, pixels)),
                    Err(e) => emit(i, Err(e))?,
                }
                if pending.len() == batch {
                    self.run_batch(&mut pending, &mut packed, &mut emit)?;
                }
            }
            if !pending.is_empty() {
                self.run_batch(&mut pending, &mut packed, &mut emit)?;
            }
            producer
                .join()
                .map_err(|_| anyhow::anyhow!("image worker panicked"))?;

            Ok(())
        })
    }

    fn run_batch(
        &mut self,
        pending: &mut Vec<(usize, Pixels)>,
        packed: &mut Vec<u8>,
        emit: &mut dyn FnMut(usize, Result<Vec<f32>>) -> Result<()>,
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
            self.infer_loaded(pending.len())
        })();
        // Even on a failed submission, retain source allocations until copies finish.
        if upload.is_err() {
            self.stream.synchronize()?;
        }
        let out = upload?;
        for ((id, _), v) in pending.drain(..).zip(out.chunks_exact(H)) {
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
        let actual = model.infer_images(&encoded)?;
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
