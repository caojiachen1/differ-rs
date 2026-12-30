//! Optional CUDA Toolkit JPEG decoder with one state and stream per worker.
mod decoupled;
use super::*;
use cudarc::driver::{CudaFunction, DevicePtrMut};
use decoupled::Decoupled;

use libloading::Library;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
use std::{ffi::c_void, ptr::null_mut};

#[derive(Default)]
struct LargePool {
    slots: [Mutex<Option<Jpeg>>; 4],
    next: AtomicUsize,
}

type Handle = *mut c_void;
#[repr(C)]
struct Image {
    channels: [*mut u8; 4],
    pitches: [usize; 4],
}

type Create = unsafe extern "C" fn(i32, Handle, Handle, u32, *mut Handle) -> i32;
type CreateState = unsafe extern "C" fn(Handle, *mut Handle) -> i32;
type Destroy = unsafe extern "C" fn(Handle) -> i32;
type Info =
    unsafe extern "C" fn(Handle, *const u8, usize, *mut i32, *mut i32, *mut i32, *mut i32) -> i32;
type Single =
    unsafe extern "C" fn(Handle, Handle, *const u8, usize, i32, *mut Image, sys::CUstream) -> i32;

/// Buffers cross streams only after the sender has synchronized. The model
/// owns all decoders and all uploads, so none can outlive their CUDA context.
#[derive(Default, Clone)]
pub(super) struct OutputPool(Arc<Mutex<Vec<CudaSlice<u8>>>>);

impl OutputPool {
    pub fn give_back(&self, rgb: CudaSlice<u8>) {
        if let Ok(mut slots) = self.0.lock() {
            slots.push(rgb);
        }
    }

    fn acquire(&self, stream: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<u8>> {
        let recycled = self.0.lock().ok().and_then(|mut v| v.pop());
        match recycled {
            Some(rgb) if rgb.len() == len => Ok(rgb),
            _ => Ok(stream.alloc_zeros(len)?),
        }
    }
}

pub struct Jpeg {
    decoupled: Option<Decoupled>,
    pub(super) outputs: OutputPool,
    large: Option<Arc<LargePool>>,
    handle: Handle,
    state: Handle,
    destroy: Destroy,
    free_state: Destroy,
    info: Info,
    single: Single,
    _lib: Library,
    stream: Arc<CudaStream>,
    decoded: CudaSlice<u8>,
    temp: CudaSlice<u8>,
    kernels: Option<(CudaFunction, CudaFunction)>,
}
// SAFETY: a decoder is owned by exactly one task at a time. Before handing
// it to another worker we drain its stream. Each worker binds the same primary
// CUDA context before calling nvJPEG, including on destruction.
unsafe impl Send for Jpeg {}

pub(super) fn warm_pool(
    ctx: &Arc<CudaContext>,
    module: &Arc<CudaModule>,
    side: usize,
) -> Vec<Option<Jpeg>> {
    use rayon::prelude::*;
    let cores = rayon::current_num_threads().min(16);
    // Leave CPU work runnable while other workers block on CUDA completions.
    let workers = cores + cores / 4;
    let disabled = || (0..cores).map(|_| None).collect();
    if std::env::var_os("DIFFER_NO_NVJPEG").is_some() {
        return disabled();
    }
    // Warm the CUDA kernels and decoder state using a generated neutral frame.
    // No user files or feature-cache entries participate in model loading.
    let mut frame = Vec::new();
    if image::codecs::jpeg::JpegEncoder::new(&mut frame)
        .encode(
            &vec![128; 1280 * 960 * 3],
            1280,
            960,
            image::ExtendedColorType::Rgb8,
        )
        .is_err()
    {
        return disabled();
    }
    // Hold at most four extra full-resolution allocations across the model.
    // These states do not point back at the pool, so dropping the model
    // releases all handles and their CUDA scratch buffers.
    let outputs = OutputPool::default();
    let large = Arc::new(LargePool::default());
    large.slots.par_iter().for_each(|slot| {
        if let Ok(mut jpeg) = Jpeg::new(ctx) {
            jpeg.outputs = outputs.clone();
            // SAFETY: Jpeg drops this state before unloading the library and
            // destroying its handle. Older toolkits retain the single path.
            jpeg.decoupled = unsafe { Decoupled::new(&jpeg._lib, jpeg.handle).ok() };
            if let Ok(rgb) = jpeg.resize(module, side, &frame) {
                outputs.give_back(rgb);
                *slot.lock().unwrap() = Some(jpeg);
            }
        }
    });
    (0..workers)
        .into_par_iter()
        .map(|_| {
            let mut jpeg = Jpeg::new(ctx).ok()?;
            jpeg.large = Some(large.clone());
            jpeg.outputs = outputs.clone();
            let rgb = jpeg.resize(module, side, &frame).ok()?;
            outputs.give_back(rgb);
            Some(jpeg)
        })
        .collect()
}

impl Drop for Jpeg {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        drop(self.decoupled.take());
        // SAFETY: this instance exclusively owns both handles and retains the library.
        unsafe {
            if !self.state.is_null() {
                (self.free_state)(self.state);
            }
            if !self.handle.is_null() {
                (self.destroy)(self.handle);
            }
        }
    }
}

impl Jpeg {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let stream = ctx.new_stream()?;
        stream.context().bind_to_thread()?;
        #[cfg(windows)]
        let path = std::path::PathBuf::from(std::env::var_os("CUDA_PATH").context("CUDA_PATH")?)
            .join("bin/x64/nvjpeg64_13.dll");
        #[cfg(not(windows))]
        let path = "libnvjpeg.so.13";
        // SAFETY: signatures and constants from CUDA 13 nvjpeg.h. No function
        // pointers escape the library lifetime. State is created on device 0.
        unsafe {
            let lib = Library::new(path)?;
            let create = *lib.get::<Create>(b"nvjpegCreateEx")?;
            let state = *lib.get::<CreateState>(b"nvjpegJpegStateCreate")?;
            let mut decoder = Self {
                decoupled: None,
                large: None,
                outputs: Default::default(),
                handle: null_mut(),
                state: null_mut(),
                destroy: *lib.get(b"nvjpegDestroy")?,
                free_state: *lib.get(b"nvjpegJpegStateDestroy")?,
                info: *lib.get(b"nvjpegGetImageInfo")?,
                single: *lib.get(b"nvjpegDecode")?,
                _lib: lib,
                decoded: stream.alloc_zeros(1)?,
                temp: stream.alloc_zeros(1)?,
                kernels: None,
                stream,
            };
            // HYBRID with interpolated chroma upsampling.
            const INTERPOLATE: u32 = 1 << 5;
            const ENABLE_MEMORY_POOLS: u32 = 1 << 1;
            let mut status = create(
                1,
                null_mut(),
                null_mut(),
                INTERPOLATE | ENABLE_MEMORY_POOLS,
                &mut decoder.handle,
            );
            if status != 0 && decoder.handle.is_null() {
                status = create(1, null_mut(), null_mut(), INTERPOLATE, &mut decoder.handle);
            }
            ensure!(status == 0, "nvJPEG creation failed ({status})");
            ensure!(state(decoder.handle, &mut decoder.state) == 0);
            Ok(decoder)
        }
    }

    pub fn resize(
        &mut self,
        module: &Arc<CudaModule>,
        side: usize,
        buf: &[u8],
    ) -> Result<CudaSlice<u8>> {
        self.stream.context().bind_to_thread()?;
        let (mut w, mut h, mut channels, mut sub) = ([0; 4], [0; 4], 0, 0);
        // SAFETY: nvjpegGetImageInfo writes at most four component sizes.
        let status = unsafe {
            (self.info)(
                self.handle,
                buf.as_ptr(),
                buf.len(),
                &mut channels,
                &mut sub,
                w.as_mut_ptr(),
                h.as_mut_ptr(),
            )
        };
        let (width, height) = (w[0], h[0]);
        ensure!(
            status == 0
                && matches!(channels, 1 | 3)
                && (1..=12288).contains(&width)
                && (1..=12288).contains(&height)
        );
        // resize_vertical/horizontal support up to 384 taps at side 224.
        // Limit the RGB output independently from the per-axis bound.
        let bytes = width as usize * height as usize * 3;
        ensure!(bytes <= 192 << 20);
        // Large RGB frames share four preheated streams and their pinned buffers.
        if bytes > (8 << 20) {
            if let Some(pool) = &self.large {
                let i = pool.next.fetch_add(1, Ordering::Relaxed) % pool.slots.len();
                // Prefer a free slot. Only block once all slots are busy.
                let timer = profile::now();
                let mut slot = (0..pool.slots.len())
                    .find_map(|offset| {
                        pool.slots[(i + offset) % pool.slots.len()]
                            .try_lock()
                            .ok()
                            .filter(|s| s.is_some())
                    })
                    .or_else(|| pool.slots[i].lock().ok())
                    .context("large JPEG worker failed")?;
                profile::add(timer, |t| &mut t.slot);
                let shared = slot.as_mut().context("large JPEG decoder unavailable")?;
                let result = shared.decode(module, side, buf, width, height);
                if result.is_err() && shared.decoupled.is_some() {
                    // Drain before releasing any attached buffers. A failed
                    // GPU decode may still be supported by the hybrid decoder.
                    shared.stream.synchronize()?;
                    drop(shared.decoupled.take());
                    return shared.decode(module, side, buf, width, height);
                }
                return result;
            }
        }
        self.decode(module, side, buf, width, height)
    }
    fn decode(
        &mut self,
        module: &Arc<CudaModule>,
        side: usize,
        buf: &[u8],
        width: i32,
        height: i32,
    ) -> Result<CudaSlice<u8>> {
        let bytes = width as usize * height as usize * 3;
        let scratch = width as usize * side * 3;
        let stream = &self.stream;
        if self.decoded.len() < bytes {
            self.decoded = stream.alloc_zeros(bytes.next_multiple_of(4 << 20))?;
        }
        if self.temp.len() < scratch {
            self.temp = stream.alloc_zeros(scratch.next_multiple_of(2 << 20))?;
        }
        let mut rgb = self.outputs.acquire(stream, side * side * 3)?;
        if self.kernels.is_none() {
            self.kernels = Some((
                module.load_function("resize_vertical")?,
                module.load_function("resize_horizontal")?,
            ));
        }
        let (vertical, horizontal) = self.kernels.as_ref().unwrap();
        let cfg = config(side, 1, 256);
        let s = side as i32;
        let launch = (|| -> Result<()> {
            {
                let (base, _guard) = self.decoded.device_ptr_mut(stream);
                let mut dest = Image {
                    channels: [base as *mut u8, null_mut(), null_mut(), null_mut()],
                    pitches: [width as usize * 3, 0, 0, 0],
                };
                // SAFETY: RGBI requires width*3 bytes per row, sized from the
                // same decoder and input. buf lives through stream completion.
                let decoded = match &mut self.decoupled {
                    Some(d) => unsafe { d.decode(buf, &mut dest, stream.cu_stream())? },
                    None => false,
                };
                if !decoded {
                    // SAFETY: same checked RGBI destination and stream lifetime.
                    let status = unsafe {
                        (self.single)(
                            self.handle,
                            self.state,
                            buf.as_ptr(),
                            buf.len(),
                            5,
                            &mut dest,
                            stream.cu_stream(),
                        )
                    };
                    ensure!(status == 0, "nvJPEG status {status}");
                }
            }
            // SAFETY: dimensions checked above. Scratch holds width*side pixels.
            unsafe {
                stream
                    .launch_builder(vertical)
                    .arg(&self.decoded)
                    .arg(&mut self.temp)
                    .arg(&width)
                    .arg(&height)
                    .arg(&s)
                    .launch(cfg)?;
                stream
                    .launch_builder(horizontal)
                    .arg(&self.temp)
                    .arg(&mut rgb)
                    .arg(&width)
                    .arg(&height)
                    .arg(&s)
                    .launch(cfg)?;
            }
            Ok(())
        })();
        // No cross-stream access until the producer has finished writing.
        let timer = profile::now();
        stream.synchronize()?;
        profile::add(timer, |t| &mut t.jpeg_sync);
        launch?;
        Ok(rgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA 13 nvJPEG, SM80+ and local weights"]
    fn decoupled_baseline_matches_single() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/dinov3_vits16.bin");
        let mut model = Dino::load(&path, 256, 2)?;

        let mut reference = Jpeg::new(model.stream.context())?;
        let mut hybrid = Jpeg::new(model.stream.context())?;
        // SAFETY: both resources are owned by hybrid until after the stream drains.
        hybrid.decoupled = Some(unsafe { Decoupled::new(&hybrid._lib, hybrid.handle)? });
        for (w, h) in [(500, 303), (2147, 1601), (224, 256), (2363, 1555)] {
            let pic = image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([
                    ((x / 3 + y / 19) & 255) as u8,
                    ((y / 3 + x / 17) & 255) as u8,
                    ((x / 3) ^ (y / 5)) as u8,
                ])
            });
            let mut data = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut data, 92).encode(
                pic.as_raw(),
                w,
                h,
                image::ExtendedColorType::Rgb8,
            )?;
            let a = reference.resize(&model.module, 256, &data)?;
            let b = hybrid.resize(&model.module, 256, &data)?;
            let expected = model.stream.clone_dtoh(&a)?;
            let actual = model.stream.clone_dtoh(&b)?;
            model.stream.synchronize()?;
            let mae = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| a.abs_diff(*b) as f64)
                .sum::<f64>()
                / expected.len() as f64;
            let max = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            let fa = model.infer(&expected)?;
            let fb = model.infer(&actual)?;
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (*x as f64) * (*y as f64))
                    .sum::<f64>()
            };
            let cos = dot(&fa, &fb) / (dot(&fa, &fa) * dot(&fb, &fb)).sqrt();
            eprintln!("synthetic {w}x{h} MAE={mae:.6} peak={max} cosine={cos:.8}");
            ensure!(
                cos > 0.999 && mae < 0.1 && max <= 5,
                "unexpected JPEG decode difference"
            );
        }
        Ok(())
    }
}
