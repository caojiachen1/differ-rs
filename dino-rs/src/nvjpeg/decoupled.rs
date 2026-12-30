//! Decoupled nvJPEG decoder for large baseline frames. Only the shared large
//! slots own these buffers. Other encodings keep the existing hybrid backend.
use super::*;

type InitBackend = unsafe extern "C" fn(Handle, i32, *mut Handle) -> i32;
type NewBuffer = unsafe extern "C" fn(Handle, Handle, *mut Handle) -> i32;
type Attach = unsafe extern "C" fn(Handle, Handle) -> i32;
type SetFormat = unsafe extern "C" fn(Handle, i32) -> i32;
type Encoding = unsafe extern "C" fn(Handle, *mut i32) -> i32;
type Parse = unsafe extern "C" fn(Handle, *const u8, usize, i32, i32, Handle) -> i32;
type Host = unsafe extern "C" fn(Handle, Handle, Handle, Handle, Handle) -> i32;
type Transfer = unsafe extern "C" fn(Handle, Handle, Handle, Handle, sys::CUstream) -> i32;
type Device = unsafe extern "C" fn(Handle, Handle, Handle, *mut Image, sys::CUstream) -> i32;

pub(super) struct Decoupled {
    handle: Handle,
    decoder: Handle,
    state: Handle,
    params: Handle,
    header: Handle,
    pinned: Handle,
    device_buffer: Handle,
    release: [Destroy; 6],
    parse: Parse,
    encoding: Encoding,
    host: Host,
    transfer: Transfer,
    device: Device,
}

impl Drop for Decoupled {
    fn drop(&mut self) {
        // SAFETY: Jpeg drains the stream and drops us before freeing its
        // handle or library. Partially initialized resources are null.
        let handles = [
            self.state,
            self.params,
            self.header,
            self.pinned,
            self.device_buffer,
            self.decoder,
        ];
        for (free, handle) in self.release.iter().zip(handles) {
            if !handle.is_null() {
                unsafe {
                    free(handle);
                }
            }
        }
    }
}

impl Decoupled {
    /// # Safety
    /// The caller must keep lib and its nvJPEG handle live until after drop.
    pub(super) unsafe fn new(lib: &Library, handle: Handle) -> Result<Self> {
        const GPU_HYBRID: i32 = 2;
        const RGB_INTERLEAVED: i32 = 5;
        // Function signatures and enum values from CUDA 13 nvjpeg.h.
        unsafe {
            let mut out = Self {
                handle,
                decoder: null_mut(),
                state: null_mut(),
                params: null_mut(),
                header: null_mut(),
                pinned: null_mut(),
                device_buffer: null_mut(),
                release: [
                    *lib.get(b"nvjpegJpegStateDestroy")?,
                    *lib.get(b"nvjpegDecodeParamsDestroy")?,
                    *lib.get(b"nvjpegJpegStreamDestroy")?,
                    *lib.get(b"nvjpegBufferPinnedDestroy")?,
                    *lib.get(b"nvjpegBufferDeviceDestroy")?,
                    *lib.get(b"nvjpegDecoderDestroy")?,
                ],
                parse: *lib.get(b"nvjpegJpegStreamParse")?,
                encoding: *lib.get(b"nvjpegJpegStreamGetJpegEncoding")?,
                host: *lib.get(b"nvjpegDecodeJpegHost")?,
                transfer: *lib.get(b"nvjpegDecodeJpegTransferToDevice")?,
                device: *lib.get(b"nvjpegDecodeJpegDevice")?,
            };
            ensure!(
                (*lib.get::<InitBackend>(b"nvjpegDecoderCreate")?)(
                    handle,
                    GPU_HYBRID,
                    &mut out.decoder
                ) == 0
            );
            ensure!(
                (*lib.get::<NewBuffer>(b"nvjpegDecoderStateCreate")?)(
                    handle,
                    out.decoder,
                    &mut out.state
                ) == 0
            );
            ensure!(
                (*lib.get::<CreateState>(b"nvjpegJpegStreamCreate")?)(handle, &mut out.header) == 0
            );
            ensure!(
                (*lib.get::<CreateState>(b"nvjpegDecodeParamsCreate")?)(handle, &mut out.params)
                    == 0
            );
            ensure!(
                (*lib.get::<SetFormat>(b"nvjpegDecodeParamsSetOutputFormat")?)(
                    out.params,
                    RGB_INTERLEAVED
                ) == 0
            );
            ensure!(
                (*lib.get::<NewBuffer>(b"nvjpegBufferPinnedCreate")?)(
                    handle,
                    null_mut(),
                    &mut out.pinned
                ) == 0
            );
            ensure!(
                (*lib.get::<NewBuffer>(b"nvjpegBufferDeviceCreate")?)(
                    handle,
                    null_mut(),
                    &mut out.device_buffer
                ) == 0
            );
            ensure!(
                (*lib.get::<Attach>(b"nvjpegStateAttachPinnedBuffer")?)(out.state, out.pinned) == 0
            );
            ensure!(
                (*lib.get::<Attach>(b"nvjpegStateAttachDeviceBuffer")?)(
                    out.state,
                    out.device_buffer
                ) == 0
            );
            Ok(out)
        }
    }

    /// Returns false if the single-image path should handle this JPEG.
    /// # Safety
    /// dest must hold the full RGB frame. The caller keeps the input and
    /// destination alive and synchronizes this stream even on failure.
    pub(super) unsafe fn decode(
        &mut self,
        buf: &[u8],
        dest: &mut Image,
        stream: sys::CUstream,
    ) -> Result<bool> {
        const BASELINE: i32 = 0xc0;
        let mut encoding = 0;
        // Before the transfer there are no pending device writes. Once
        // submitted, failures go to the caller to drain before retrying.
        unsafe {
            if (self.parse)(self.handle, buf.as_ptr(), buf.len(), 0, 0, self.header) != 0
                || (self.encoding)(self.header, &mut encoding) != 0
                || encoding != BASELINE
                || (self.host)(
                    self.handle,
                    self.decoder,
                    self.state,
                    self.params,
                    self.header,
                ) != 0
            {
                return Ok(false);
            }
            ensure!(
                (self.transfer)(self.handle, self.decoder, self.state, self.header, stream) == 0,
                "nvJPEG transfer failed"
            );
            ensure!(
                (self.device)(self.handle, self.decoder, self.state, dest, stream) == 0,
                "nvJPEG device decode failed"
            );
        }
        Ok(true)
    }
}
