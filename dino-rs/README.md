# DINOv3 ViT-S/16 on CUDA

The standalone crate uses Rust for weight parsing, LayerNorm and LayerScale folding, scheduling and CPU image preprocessing. Eligible JPEGs use CUDA 13 nvJPEG and two separable Lanczos3 kernels. Large baseline frames use the decoupled GPU hybrid decoder when available. The host application uses 24 images per 256 px batch. Historical B48 results below refer to a different batch size. Set DIFFER_NO_NVJPEG=1 for the CPU decoder path. Device code uses CUDA, inline PTX tensor operations and cuBLASLt through cudarc. No GGML, PyTorch or libjpeg-turbo dependency is needed to run this crate.

Use an NVIDIA SM80+ device, CUDA Toolkit with nvcc on PATH, and the raw little-endian F32 ViT-S/16 file in `models/dinov3_vits16.bin`. Tested on RTX 5080, Ryzen 7 9800X3D, Windows and CUDA 13.2. In the desktop settings select **Rust (CUDA, CLS)** and load the model. The GPUI desktop starts with Rust CUDA by default.

`Dino::infer` accepts packed RGB8 for 1 to B already resized images, returning flat 384-dimensional CLS rows. `infer_images` accepts encoded images, streams ready images to the GPU and restores their original order. L2 normalization for search happens in the host application. Only CLS is supported. A short batch still runs the full graph. The last transformer block computes only the CLS query and its MLP, with all keys and values present. The supported token counts have 5 or 9 trailing keys after complete 64-key tiles. Any added resolution must also fit the 16-key tail kernel.

## Reproduce

Run from the workspace root with GGML_VIT_MAX_BATCH and DIFFER_FEATURE_MODE unset.

```powershell
cargo run --release -p dino-rs --example throughput -- 256 32 48 64
cargo test --release -p dino-rs -- --include-ignored
```

For folder timing use `cargo run --release -p differ --example folder_bench -- <folder> 4096 3` with a temporary feature database. Normal app extraction reuses the existing 384-dimensional cache across resolutions. Use separate test copies with empty caches when comparing configurations.

## Local results

Release builds, identical weights, matching batch and RGB input. Median of three rounds of 40 warmed forwards in images/s. Graph replay excludes transfers. Host timing includes uploads and CLS downloads. The engine starts with packed RGB8 and performs normalization on device. Neither timing includes image decode, file reads or model load.

| Side | Batch | Rust graph | Rust host |
|---:|---:|---:|---:|
| 224 | 64 | 9986 | 8899 |
| 256 | 32 | 7522 | 6738 |
| 256 | 48 | 7831 | 7098 |
| 518 | 8 | 1511 | 1427 |

Accuracy checks used five test images plus deterministic generated RGB buffers. At 256 px the dense projections, patch embedding and attention require approximately 11.7 GFLOP/image counting multiply-add as two operations. A 100x gain over the B48 reference would require approximately 5.8 PFLOP/s at the same workload. Measured effective throughput is about 92 TFLOP/s. These measurements do not establish a hardware maximum.

### Folder throughput

Median of three runs, default 256 px configuration, no feature-cache hits, OS file cache allowed. Includes scanning, reading, decoding, processing, L2 normalization and SQLite writes. The small JPEG sets contain repeated files. Each file was processed.

| Input | Images | Rust images/s |
|---|---:|---:|
| Baseline JPEG | 1500 | 2266 |
| Mixed JPEG | 1000 | 1251 |
| Progressive JPEG | 500 | 819 |
| 12 MP baseline JPEG | 128 | 152 |
| 12 MP progressive JPEG | 128 | 74 |

The decoder processes full-resolution JPEGs. These figures include preprocessing and are specific to the samples above.
