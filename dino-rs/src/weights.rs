use super::*;
use half::slice::HalfFloatSliceExt;

pub(crate) struct Linear {
    w: Buf,
    b: Buf,
    k: usize,
    m: usize,
}

impl Linear {
    // Row-major PyTorch matrices, interpreted as column-major transposes.
    pub fn run(
        &self,
        blas: &CudaBlasLT,
        x: &Buf,
        y: &mut Buf,
        n: usize,
        residual: bool,
        gelu: bool,
    ) -> Result<()> {
        let (m, k) = (self.m, self.k);
        ensure!(x.len() >= n * k && y.len() >= n * m && self.b.len() == m && self.w.len() == k * m);
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: m as _,
            n: n as _,
            k: k as _,
            lda: k as _,
            ldb: k as _,
            ldc: m as _,
            alpha: 1.,
            beta: if residual { 1. } else { 0. },
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        // SAFETY: lengths checked above, distinct device allocations, one stream.
        unsafe {
            blas.matmul(
                cfg,
                &self.w,
                x,
                y,
                Some(&self.b),
                gelu.then_some(&Activation::Gelu),
            )?;
        }
        Ok(())
    }
}

pub(crate) struct Weights {
    pub patch: Linear,
    pub prefix: Buf,
    pub blocks: Vec<[Linear; 4]>,
    pub scale: CudaSlice<f32>,
    pub shift: CudaSlice<f32>,
}

fn upload(stream: &Arc<CudaStream>, data: &[f32]) -> Result<Buf> {
    let mut half = vec![f16::ZERO; data.len()];
    half.convert_from_f32_slice(data);
    Ok(stream.clone_htod(&half)?)
}

impl Weights {
    pub fn load(stream: &Arc<CudaStream>, path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() == 86_403_072,
            "expected ViT-S/16 raw F32 weights"
        );
        let mut values = bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
        let mut take = |n| values.by_ref().take(n).collect::<Vec<_>>();
        let linear = |w: Vec<f32>, b: Vec<f32>| -> Result<Linear> {
            Ok(Linear {
                w: upload(stream, &w)?,
                b: upload(stream, &b)?,
                k: w.len() / b.len(),
                m: b.len(),
            })
        };
        let patch = linear(take(H * 768), take(H))?;
        let prefix = upload(stream, &take(5 * H))?;
        let mut blocks = Vec::new();
        for _ in 0..12 {
            // Absorb affine LayerNorm into the input columns of QKV / FC1.
            let normalized =
                |take: &mut dyn FnMut(usize) -> Vec<f32>, m: usize| -> Result<Linear> {
                    let (scale, shift) = (take(H), take(H));
                    let (mut w, mut b) = (take(m * H), take(m));
                    for (row, bias) in w.chunks_exact_mut(H).zip(&mut b) {
                        let mut offset = 0.;
                        for i in 0..H {
                            offset += row[i] * shift[i];
                            row[i] *= scale[i];
                        }
                        *bias += offset;
                    }
                    linear(w, b)
                };
            let qkv = normalized(&mut take, 3 * H)?;
            let (pw, pb) = (take(H * H), take(H));
            let fc1 = normalized(&mut take, 4 * H)?;
            let (fw, fb) = (take(4 * H * H), take(H));
            // LayerScale is a row multiplier on the residual projections.
            let mut scaled = |mut w: Vec<f32>, mut b: Vec<f32>| -> Result<Linear> {
                let k = w.len() / H;
                for ((row, bias), g) in w.chunks_exact_mut(k).zip(&mut b).zip(take(H)) {
                    *bias *= g;
                    for x in row {
                        *x *= g;
                    }
                }
                linear(w, b)
            };
            blocks.push([qkv, scaled(pw, pb)?, fc1, scaled(fw, fb)?]);
        }
        let scale = stream.clone_htod(&take(H))?;
        let shift = stream.clone_htod(&take(H))?;
        ensure!(values.len() == 0 && shift.len() == H);
        Ok(Self {
            patch,
            prefix,
            blocks,
            scale,
            shift,
        })
    }
}
