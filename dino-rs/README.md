# DINOv3 ViT-S/16 on CUDA

The standalone crate uses Rust for weight parsing, LayerNorm and LayerScale folding, scheduling and CPU image preprocessing. Eligible large JPEGs use the CUDA 13 nvJPEG hybrid API and two separable Lanczos3 kernels. Set DIFFER_NO_NVJPEG=1 for the CPU decoder path. Device code uses CUDA, inline PTX tensor operations and cuBLASLt through cudarc. No GGML, Candle, ONNX Runtime, PyTorch or libjpeg-turbo dependency is needed to run this crate. The desktop compatibility build includes the other backends.

Use an NVIDIA SM80+ device, CUDA Toolkit with nvcc on PATH, and the raw little-endian F32 ViT-S/16 file in `models/dinov3_vits16.bin`. Tested on RTX 5080, Ryzen 7 9800X3D, Windows and CUDA 13.2. In the desktop settings select **Rust (CUDA, CLS)** and load the model. In the CLI use `--backend rust-cuda`. The GPUI desktop starts with Rust CUDA by default.

`Dino::infer` accepts packed RGB8 for 1 to B already resized images, returning flat 384-dimensional CLS rows. `infer_images` accepts encoded images, streams ready images to the GPU and restores their original order. L2 normalization for search happens in the host application. Only CLS is supported. A short batch still runs the full graph. The last transformer block computes only the CLS query and its MLP, with all keys and values present. The supported token counts have 5 or 9 trailing keys after complete 64-key tiles. Any added resolution must also fit the 16-key tail kernel.

## Reproduce

Run from the workspace root with GGML_VIT_MAX_BATCH and DIFFER_FEATURE_MODE unset.

```powershell
cargo run --release -p dino-rs --example throughput -- 256 32 48 64
cargo test --release -p dino-rs -- --include-ignored
cargo run --release -p differ-tauri --no-default-features --features ggml-cuda,onnx,rust-cuda --example rust_ab -- 256 48
```

For folder timing use `cargo run --release -p differ --example folder_bench -- <folder> 4096 3` with a temporary feature database. The legacy `app_bench` clears the target folder's cache. Normal app/CLI extraction reuses the existing 384-dimensional cache across backends and tiers. Use separate test copies with empty caches when comparing implementations.

## Local results

Release builds, GGML dependency 9bed0e8, identical weights, matching batch and RGB input. Median of three rounds of 40 warmed forwards in images/s. Graph replay excludes transfers. Host timing includes uploads and CLS downloads. GGML starts with normalized F32 NCHW and Rust starts with packed RGB8 and performs normalization on device. Neither timing includes image decode, file reads or model load.

| Side | Batch | GGML graph | Rust graph | GGML host | Rust host | Min CLS cosine | Max pairwise drift |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 224 | 64 | 6261 | 9986 | 5210 | 8899 | 0.999970 | 0.000855 |
| 256 | 32 | 4847 | 7522 | 4073 | 6738 | 0.999991 | 0.000722 |
| 256 | 48 | 4959 | 7831 | 4161 | 7098 | 0.999992 | 0.000923 |
| 518 | 8 | 1040 | 1511 | 906 | 1427 | 0.999990 | 0.000401 |

Accuracy checks used five test images plus deterministic generated RGB buffers. At 256 px the dense projections, patch embedding and attention require approximately 11.7 GFLOP/image counting multiply-add as two operations. A 100x gain over the B48 reference would require approximately 5.8 PFLOP/s at the same workload. Measured effective throughput is about 92 TFLOP/s. These measurements do not establish a hardware maximum.

### Folder throughput

Median of three alternating runs per backend, default 256 px configurations, no feature-cache hits, OS file cache allowed. Includes scanning, reading, decoding, processing, L2 normalization and SQLite writes. The small JPEG sets contain repeated files. Each file was processed.

| Input | Images | GGML images/s | Rust images/s |
|---|---:|---:|---:|
| Baseline JPEG | 1500 | 1917 | 2266 |
| Mixed JPEG | 1000 | 1380 | 1251 |
| Progressive JPEG | 500 | 996 | 819 |
| 12 MP baseline JPEG | 128 | 281 | 152 |
| 12 MP progressive JPEG | 128 | 99 | 74 |

The Rust decoder processes full-resolution JPEGs. GGML fast mode uses scaled DCT decoding where possible. On the mixed and two 12 MP sets the minimum cross-backend cosine was 0.99761 and the largest pairwise similarity change was 0.01603. Matches close to a threshold can change. These figures include preprocessing differences and are specific to the samples above.
