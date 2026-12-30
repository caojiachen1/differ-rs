//! Resident, exhaustive CLS search. One thread accumulates a complete dot
//! product in feature order. Consecutive threads read consecutive candidates.
use super::*;

pub struct SearchIndex {
    stream: Arc<CudaStream>,
    kernel: cudarc::driver::CudaFunction,
    columns: CudaSlice<f32>,
    query: CudaSlice<f32>,
    scores: CudaSlice<f32>,
}

impl Dino {
    pub fn search_index(&self, rows: &[&[f32]]) -> Result<SearchIndex> {
        let n = rows.len();
        ensure!(
            n > 0 && n <= i32::MAX as usize / H && rows.iter().all(|r| r.len() == H),
            "invalid CLS search matrix"
        );
        let stream = self.stream.clone();
        let mut columns = stream.alloc_zeros::<f32>(n * H)?;
        let transpose = self.module.load_function("search_transpose")?;
        // Bound temporary memory during upload, even for very large folders.
        let chunk = n.min(4096);
        let mut host = Vec::with_capacity(chunk * H);
        let mut staging = stream.alloc_zeros::<f32>(chunk * H)?;
        for (i, block) in rows.chunks(chunk).enumerate() {
            host.clear();
            for row in block {
                host.extend_from_slice(row);
            }
            stream.memcpy_htod(host.as_slice(), &mut staging)?;
            // SAFETY: the kernel reads block.len() complete rows and writes
            // exactly that range in each of H columns. Reuse is stream ordered.
            unsafe {
                stream
                    .launch_builder(&transpose)
                    .arg(&staging)
                    .arg(&mut columns)
                    .arg(&(n as i32))
                    .arg(&((i * chunk) as i32))
                    .arg(&(block.len() as i32))
                    .launch(config(H / 32, block.len().div_ceil(32), 256))?;
            }
        }
        stream.synchronize()?;
        Ok(SearchIndex {
            kernel: self.module.load_function("search_score")?,
            columns,
            query: stream.alloc_zeros(H)?,
            scores: stream.alloc_zeros(n)?,
            stream,
        })
    }
}

impl SearchIndex {
    pub fn score(&mut self, query: &[f32]) -> Result<Vec<f32>> {
        ensure!(query.len() == H, "invalid CLS query");
        let n = self.scores.len();
        self.stream.memcpy_htod(query, &mut self.query)?;
        // SAFETY: each in-range thread reads one element per column, and
        // writes only its own score. All allocations belong to this stream.
        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(&self.columns)
                .arg(&self.query)
                .arg(&mut self.scores)
                .arg(&(n as i32))
                .launch(config(n.div_ceil(128), 1, 128))?;
        }
        let scores = self.stream.clone_dtoh(&self.scores)?;
        self.stream.synchronize()?;
        Ok(scores)
    }
}
