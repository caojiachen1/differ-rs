//! Optional CUDA Toolkit JPEG decoder with one state and stream per worker.
use super::*;
use cudarc::driver::DevicePtrMut;
use libloading::Library;
use std::{ffi::c_void, ptr::null_mut};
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

pub struct Jpeg {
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
}
impl Drop for Jpeg {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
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
                handle: null_mut(),
                state: null_mut(),
                destroy: *lib.get(b"nvjpegDestroy")?,
                free_state: *lib.get(b"nvjpegJpegStateDestroy")?,
                info: *lib.get(b"nvjpegGetImageInfo")?,
                single: *lib.get(b"nvjpegDecode")?,
                _lib: lib,
                decoded: stream.alloc_zeros(1)?,
                temp: stream.alloc_zeros(1)?,
                stream,
            };
            // HYBRID with interpolated chroma upsampling.
            ensure!(create(1, null_mut(), null_mut(), 32, &mut decoder.handle) == 0);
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
                && channels == 3
                && (1..=4096).contains(&width)
                && (1..=4096).contains(&height)
        );
        let bytes = width as usize * height as usize * 3;
        let scratch = width as usize * side * 3;
        let stream = &self.stream;
        if self.decoded.len() < bytes {
            self.decoded = stream.alloc_zeros(bytes.next_multiple_of(4 << 20))?;
        }
        if self.temp.len() < scratch {
            self.temp = stream.alloc_zeros(scratch.next_multiple_of(2 << 20))?;
        }
        let mut rgb = stream.alloc_zeros(side * side * 3)?;
        let vertical = module.load_function("resize_vertical")?;
        let horizontal = module.load_function("resize_horizontal")?;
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
            // SAFETY: dimensions checked above. Scratch holds width*side pixels.
            unsafe {
                stream
                    .launch_builder(&vertical)
                    .arg(&self.decoded)
                    .arg(&mut self.temp)
                    .arg(&width)
                    .arg(&height)
                    .arg(&s)
                    .launch(cfg)?;
                stream
                    .launch_builder(&horizontal)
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
        stream.synchronize()?;
        launch?;
        Ok(rgb)
    }
}
