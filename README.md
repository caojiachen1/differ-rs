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

When the model loads, the Rust CUDA backend creates up to 16 worker nvJPEG states and four shared states for larger jobs, runs the decode and Lanczos3 kernels on a generated frame and retains the states and scratch allocations across scans. This adds model-load time and reserves GPU memory until the model is dropped. Scratch buffers grow on demand. CUDA synchronization blocks waiting threads to leave more CPU time for decoding. Set DIFFER_NO_NVJPEG=1 before starting the app to use CPU image decoding.

For a new database the writer creates the schema concurrently with extraction. Short jobs fill the first graph. The scheduler then distributes size bands across all remaining cache misses, alternating the direction of adjacent bands. This spreads expensive work across the scan even when directory enumeration groups the largest files together. The application restores file order before returning results. RGB and RGBA PNGs reuse Rust decoder scratch space. The default model input is still 256 px with a batch size of 48.

Eligible JPEGs use the CUDA Toolkit 13 nvJPEG hybrid backend with two-pass Lanczos3 resizing on the GPU. The GPU path accepts one or three components, dimensions up to 12,288 per axis and at most 192 MiB of decoded RGB. Outputs larger than 36 MiB use the four shared decoder streams to limit peak allocations. Other formats and unsupported JPEGs use Rust decoding and resampling. Windows loads nvjpeg64_13.dll from the CUDA_PATH bin/x64 directory when available. Set DIFFER_NO_NVJPEG=1 to force Rust decoding. The two decoders can differ in rounding and chroma upsampling. The model and feature-cache format are unchanged.

For a read-only benchmark of an existing folder, run the following from the workspace root. Only aggregate counts and timings are printed. Each pass writes to a fresh temporary database. The benchmark reports model loading separately. new_ips includes the temporary SQLite writes, total_ips also includes enumeration. The first progress event measures one complete model batch. Later segment rates use fresh row counts over each interval. The rolling_ips column reports the same smoothed sample as the desktop status bar.

```powershell
cargo build --release --locked -p differ --example folder_bench
target\release\examples\folder_bench.exe D:\photos 4096 3
```

Historical results before whole-folder scheduling and large JPEG support. On an RTX 5080 and Ryzen 7 9800X3D, five alternating headless runs per build processed 2,000 files per pass with zero hits and zero skips. The baseline used commit 506bb02 with the same timing instrumentation. OS caching was allowed. The first batch is scheduled from small files, so its rate does not represent the whole scan.

| Median | Previous | Prewarmed |
|---|---:|---:|
| Model load | 580.3 ms | 780.0 ms |
| First 48 after enumeration | 164.2 ms | 35.4 ms |
| Whole scan including enumeration and writes | 1,109.9/s | 1,325.1/s |

The prewarmed build ranged from 1,211.5 to 1,377.0/s during this comparison. Subsequent scans without reloading the model returned the first batch in 23.5–35.5 ms in two additional runs of six and five scans, excluding the first scan of each process. Sustained 1,500/s was not established. The desktop benchmark below uses synthetic inputs.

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
