//! Fixed-shape ViT-S/16 CLS inference. RGB8 in, 384 floats per image out.
use anyhow::{ensure, Context, Result};
use cudarc::{
    cublaslt::{Activation, CudaBlasLT, Matmul, MatmulConfig},
    driver::{
        sys, CudaContext, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use half::f16;
use std::{path::Path, sync::Arc, time::Instant};

mod weights;
use weights::Weights;
const H: usize = 384;
type Buf = CudaSlice<f16>;

pub struct Dino {
    graph: Option<CudaGraph>,
    single: Option<CudaGraph>,
    decoders: Vec<Option<nvjpeg::Jpeg>>,
    module: Arc<CudaModule>,
    blas: CudaBlasLT,
    stream: Arc<CudaStream>,
    w: Weights,
    input: CudaSlice<u8>,
    output: CudaSlice<f32>,
    lut: Buf,
    rot: CudaSlice<f32>,
    x: Buf,
    tmp: Buf,
    packed: Buf,
    scratch: Buf,
    cls: Buf,
    batch: usize,
    side: usize,
}

fn rotary(grid: usize) -> Vec<f32> {
    let mut table = Vec::new();
    for t in 0..grid * grid + 5 {
        for i in 0..32 {
            let p = t.saturating_sub(5);
            let coord = if i < 16 { p / grid } else { p % grid };
            let pos = if t < 5 {
                0.
            } else {
                (2 * coord + 1) as f32 / grid as f32 - 1.
            };
            let a = std::f32::consts::TAU * pos * 100f32.powf(-((i % 16) as f32) / 16.);
            table.extend([a.cos(), a.sin()]);
        }
    }
    table
}

fn config(x: usize, y: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Dino {
    pub fn load(path: &Path, side: usize, batch: usize) -> Result<Self> {
        ensure!(
            matches!(side, 224 | 256 | 518) && (1..=128).contains(&batch),
            "unsupported input or batch"
        );
        let ctx = CudaContext::new(0)?;
        // Leave the CPU available for image decoders while streams complete.
        ctx.set_blocking_synchronize()?;
        ensure!(ctx.compute_capability()?.0 >= 8, "requires SM80 or later");
        let stream = ctx.new_stream()?;
        // SAFETY: the inference stream owns the graph. JPEG workers synchronize
        // before transferring ownership, and run_batch retains all sources until sync.
        unsafe {
            ctx.disable_event_tracking();
        }
        let module = ctx.load_module(Ptx::from_src(include_str!(concat!(
            env!("OUT_DIR"),
            "/kernels.ptx"
        ))))?;
        let blas = CudaBlasLT::new(stream.clone())?;
        let w = Weights::load(&stream, path)?;
        let lut: Vec<_> = (0..768)
            .map(|i| {
                let c = i / 256;
                f16::from_f32(
                    ((i % 256) as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c],
                )
            })
            .collect();
        let n = batch * ((side / 16).pow(2) + 5) * H;
        let mut engine = Self {
            graph: None,
            single: None,
            decoders: Vec::new(),
            module,
            blas,
            w,
            input: stream.alloc_zeros(batch * side * side * 3)?,
            output: stream.alloc_zeros(batch * H)?,
            lut: stream.clone_htod(&lut)?,
            rot: stream.clone_htod(&rotary(side / 16))?,
            x: stream.alloc_zeros(n)?,
            tmp: stream.alloc_zeros(n)?,
            packed: stream.alloc_zeros(3 * n)?,
            scratch: stream.alloc_zeros(4 * n)?,
            cls: stream.alloc_zeros(batch * H)?,
            stream: stream.clone(),
            batch,
            side,
        };
        engine.graph = Some(engine.capture(batch)?);
        engine.replay(1)?;
        // Single-image search shares the same weights and scratch buffers.
        // Both graphs run serially on the same stream.
        if batch > 1 {
            engine.single = Some(engine.capture(1)?);
        }
        engine.decoders = nvjpeg::warm_pool(&ctx, &engine.module, side);
        Ok(engine)
    }

    fn capture(&mut self, batch: usize) -> Result<CudaGraph> {
        self.forward(batch)?;
        self.stream.synchronize()?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = self.forward(batch);
        let capture = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        capture?.context("empty CUDA graph")
    }

    fn forward(&mut self, batch: usize) -> Result<()> {
        let stream = &self.stream;
        let w = &self.w;
        let side = self.side;
        let s = (side / 16).pow(2) + 5;
        let rows = s * batch;
        let patches = rows - 5 * batch;
        // SAFETY: fixed kernels and launch shapes match kernels.cu. All device
        // allocations live until after the graph is dropped. Every operation
        // is serialized on this stream, including reuse of scratch buffers.
        macro_rules! launch {
            ($kernel:literal,$cfg:expr,$($value:expr),*)=>{
                unsafe {
                    stream.launch_builder(&self.module.load_function($kernel)?)
                        $(.arg($value))*.launch($cfg)?;
                }
            }
        }
        let seq = s as i32;
        launch!(
            "patchify",
            config(patches, 1, 256),
            &self.input,
            &self.lut,
            &mut self.scratch,
            &(side as i32)
        );
        w.patch.run(
            &self.blas,
            &self.scratch,
            &mut self.tmp,
            patches,
            false,
            false,
        )?;
        launch!(
            "assemble",
            config(rows, 1, 48),
            &self.tmp,
            &w.prefix,
            &mut self.x,
            &seq
        );
        for (layer, [qkv, proj, fc1, fc2]) in w.blocks.iter().enumerate() {
            let last = layer == 11;
            launch!(
                "normalize_rows",
                config(rows.div_ceil(4), 1, 128),
                &self.x,
                &mut self.tmp,
                &(rows as i32)
            );
            qkv.run(&self.blas, &self.tmp, &mut self.scratch, rows, false, false)?;
            launch!(
                "rope",
                config(rows, 1, 192),
                &self.scratch,
                &self.rot,
                &mut self.packed,
                &seq
            );
            launch!(
                "attention",
                config(if last { 1 } else { s.div_ceil(64) }, batch * 6, 128),
                &self.packed,
                &mut self.tmp,
                &seq,
                &(last as i32)
            );
            // No subsequent attention reads the final patch rows.
            let (residual, n) = if last {
                launch!("gather", config(batch, 1, 48), &self.x, &mut self.cls, &seq);
                (&mut self.cls, batch)
            } else {
                (&mut self.x, rows)
            };
            proj.run(&self.blas, &self.tmp, residual, n, true, false)?;
            launch!(
                "normalize_rows",
                config(n.div_ceil(4), 1, 128),
                &*residual,
                &mut self.tmp,
                &(n as i32)
            );
            fc1.run(&self.blas, &self.tmp, &mut self.scratch, n, false, true)?;
            fc2.run(&self.blas, &self.scratch, residual, n, true, false)?;
        }
        launch!(
            "finish",
            config(batch, 1, 384),
            &self.cls,
            &w.scale,
            &w.shift,
            &mut self.output
        );
        Ok(())
    }

    fn replay(&mut self, iters: usize) -> Result<()> {
        let g = self.graph.as_ref().context("uncaptured graph")?;
        for _ in 0..iters {
            g.launch()?;
        }
        self.stream.synchronize()?;
        Ok(())
    }
    pub fn graph_ips(&mut self, iters: usize) -> Result<f64> {
        ensure!(iters > 0);
        let t = Instant::now();
        self.replay(iters)?;
        Ok(self.batch as f64 * iters as f64 / t.elapsed().as_secs_f64())
    }
    /// Tightly packed, row-major RGB. Tail slots are independent and discarded.
    pub fn infer(&mut self, rgb: &[u8]) -> Result<Vec<f32>> {
        let stride = 3 * self.side * self.side;
        ensure!(
            !rgb.is_empty() && rgb.len().is_multiple_of(stride) && rgb.len() <= self.input.len(),
            "invalid RGB batch"
        );
        let n = rgb.len() / stride;
        self.stream.memcpy_htod(rgb, &mut self.input)?;
        self.infer_loaded(n, n == 1)
    }

    fn infer_loaded(&mut self, n: usize, single_query: bool) -> Result<Vec<f32>> {
        debug_assert!(!single_query || n == 1);
        let graph = if single_query {
            self.single.as_ref()
        } else {
            None
        };
        graph.or(self.graph.as_ref()).unwrap().launch()?;
        let mut out = vec![0.; n * H];
        self.stream
            .memcpy_dtoh(&self.output.slice(..n * H), &mut out)?;
        self.stream.synchronize()?;
        Ok(out)
    }
}

mod fast_png;
mod images;
mod nvjpeg;
mod profile;
mod search;
pub use search::SearchIndex;

// SAFETY: cudarc graphs require serialized access. The graph is private,
// all launches require &mut self, and each call binds the CUDA context on
// the calling thread. No device pointer or pending work escapes a call.
unsafe impl Send for Dino {}
