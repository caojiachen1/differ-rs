# Differ Desktop

The default workspace application is a native Rust GPUI desktop. It calls the shared Rust services in `src-tauri` directly with the legacy `webview` feature disabled. The default engine is [dino-rs](dino-rs/README.md). Windows graphics, CUDA and SQLite use native system or low-level libraries. The existing React/Tauri application and CLI are retained for compatibility.

## Windows quick start

Use Rust MSVC, Windows SDK, CUDA Toolkit and an SM80+ NVIDIA GPU. Place `dinov3_vits16.bin` in `models` next to the executable or in the workspace, set `GGML_MODEL_PATH`, or select a local file in Settings. The default build uses ViT-S/16 CLS. The optional compatibility build adds GGML, Candle, ONNX Runtime, scaled JPEG decoding and model downloads. Both builds use the same SQLite feature format. As with the CLI, switching inference engines or resolutions with the same feature dimension can reuse old vectors. Start with a fresh directory for isolated comparisons.

```powershell
$kits = (Get-ItemProperty 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots').KitsRoot10
$env:GPUI_FXC_PATH = (Get-ChildItem "$kits\bin\*\x64\fxc.exe" | Select-Object -Last 1).FullName
cargo run --release --locked -p differ
# Optional positional argument opens a folder
target\release\differ.exe D:\photos
# Optional four-engine build (also requires CMake, Ninja and the backend toolchains)
cargo build --release --locked -p differ --features compat
Copy-Item target\release\differ.exe target\release\differ-compat.exe
cargo build --release --locked -p differ
```

Ctrl+O opens a folder, Ctrl+F focuses the filename filter and F5 rescans. Click a library image to select it, press Enter to search, or right-click for a direct search and Explorer actions. Double-click to preview, use left/right arrows to navigate and Escape to close. Choose a target folder to search it or compare both libraries. The recursion switch applies to the scan and inference operations. The preview fits within 4096 pixels on the longest side.

The library and matches use virtual rows with two rows of lookahead. A bounded queue feeds up to eight image workers. The cache holds at most 512 thumbnails of up to 224 pixels per side and releases GPUI atlas entries on eviction. Model operations and SQLite writes run off the UI thread. Reload the folder with F5 after external changes.

## Folder throughput and the status bar

The desktop starts maximized with a grayscale theme and a #202020 canvas. During indexing, the progress rate counts only successfully extracted new rows. It is a smoothed recent sample. The final average divides the new row count by the entire indexing time, including scanning, cache lookup and write completion. Fully cached runs show the hit count without a throughput estimate.

The Rust CUDA backend interleaves eight file-size bands within windows of 2,048 cache misses. Workers pull jobs dynamically. Completed RGB images enter a bounded queue and batches can cross window boundaries. The service restores scan order and skips unreadable files. The default model input remains 256 px with a batch size of 48.

For larger JPEGs the engine uses a separate CUDA stream per active decoder and the CUDA Toolkit 13 nvJPEG hybrid backend. The two-pass Lanczos3 resize stays on the GPU. Smaller JPEGs, unsupported inputs and other formats use Rust decoding and resampling. Windows loads nvjpeg64_13.dll from the CUDA_PATH bin/x64 directory when available. Set DIFFER_NO_NVJPEG=1 to force Rust decoding. The two decoders can differ in rounding and chroma upsampling. The model and feature-cache format are unchanged.

For a read-only benchmark of an existing folder, run the following from the workspace root. Only aggregate counts and timings are printed. Each pass writes to a fresh temporary database. Timings report directory enumeration separately and include the temporary SQLite writes in extraction throughput.

```powershell
cargo build --release --locked -p differ --example folder_bench
target\release\examples\folder_bench.exe D:\photos 4096 3
```

On an RTX 5080 and Ryzen 7 9800X3D, five alternating runs of the previous streaming build and the hybrid build processed 2,000 files each with zero hits and zero skips. Median extraction throughput rose from 890.5 to 1,160.4 images/s (+30.3%). The five hybrid runs ranged from 1,142.7 to 1,222.2 images/s. The first progress event took 162–189 ms including cache setup and decoder initialization. These are headless, model-loaded measurements with OS file caching allowed. The window benchmark below uses synthetic inputs.

## Desktop benchmark

```powershell
cargo build --release --locked -p differ --bin differ --example ui_bench
target\release\examples\ui_bench.exe
# Repeat with --features compat on the build line for the GGML baseline.
```

The driver generates 128 patterns, 2,048 JPEG files at 640×420 and a second folder with 32 copies in a temporary directory. Each run uses a new feature database and a real GPUI window. The timer starts inside main. The first thumbnail timestamp samples the decoded count on a frame callback. Scroll timings are callback intervals over 240 row advances, not presentation measurements. Search timings include worker-side ranking and result conversion and exclude the next paint. No private image collection is needed.

Historical baseline before continuous folder streaming and maximized startup. Three runs per configuration on an RTX 5080, Ryzen 7 9800X3D, 1360×860 logical window. Values are medians of the run metrics.

| Metric | Rust CUDA | GGML CUDA |
|---|---:|---:|
| First frame callback | 174.69 ms | 170.64 ms |
| First 35 decoded thumbnails observed | 192.29 ms | 186.67 ms |
| Scroll interval P95 | 7.10 ms | 7.08 ms |
| Cold feature indexing | 658.2 ms | 1,036.9 ms |
| Cold indexing throughput | 3,111 images/s | 1,975 images/s |
| Warm search median, 20 queries per run | 0.757 ms | 0.736 ms |

Both configurations found all 32 exact copies. The indexing speedup is specific to these generated images. Large or progressive JPEG files can favor the compatibility decoder. The benchmark compares two GPUI builds and does not measure the old WebView UI.

## CLI

`differ-cli` exposes the same engine (scan / extract / similar / compare / cache)
as a script- and AI-friendly command line tool. Progress goes to stderr,
`--json` writes a single machine-readable document to stdout, exit code 0 on
success / 1 on runtime errors / 2 on usage errors. Models auto-resolve and
auto-download.

```powershell
cargo build --release -p differ-tauri --bin differ_cli
target\release\differ_cli.exe --help

# List images in a folder (metadata only; machine-readable)
differ_cli.exe scan D:\photos --json

# Extract features into the per-folder cache (CLS-pooled, 384-dim)
differ_cli.exe extract D:\photos
differ_cli.exe extract D:\photos --dump features.json   # path -> vector

# Find images similar to a reference
differ_cli.exe similar D:\photos\ref.jpg D:\photos --threshold 0.9 --json

# Compare two folders (best match per target image)
differ_cli.exe compare D:\libA D:\libB --threshold 0.9 --json

# Feature cache
differ_cli.exe cache stats D:\photos
differ_cli.exe cache clear D:\photos
```

Global options: `--backend ggml|rust-cuda|onnx|candle`, `--model <path>`,
`--tier fast|ultra|high` (ggml and rust-cuda input resolution 256/224/518 px),
`--json`, `--quiet`. CLI shares the app's per-folder SQLite cache and the
`DIFFER_FEATURE_MODE=full` / `GGML_VIT_TIER` switches.

The optional [Rust CUDA backend](dino-rs/README.md) provides ViT-S/16 CLS extraction on SM80+ GPUs. Its standalone crate includes Rust image decoding, CUDA kernels and reproducible benchmarks.
