# Differ Desktop

Native Rust GPUI desktop application for local image similarity search. The package builds the GPUI app (`src/main.rs`) and its service library (`src/lib.rs`) together, and DINOv3 inference runs on the in-tree Rust CUDA engine in [dino-rs](dino-rs/README.md). No web view, Node toolchain or GGML dependency is involved. Windows graphics, CUDA and SQLite use native system or low-level libraries.

## Windows quick start

Use Rust MSVC, Windows SDK, CUDA Toolkit and an SM80+ NVIDIA GPU. Place `dinov3_vits16.bin` in `models` next to the executable or in the workspace, set `GGML_MODEL_PATH`, or select a local file in Settings. The default model is ViT-S/16 with CLS pooling at 256 px. Model files are not downloaded automatically. Switching resolutions with the same feature dimension can reuse existing vectors, so start with a fresh directory for isolated comparisons.

```powershell
$kits = (Get-ItemProperty 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots').KitsRoot10
$env:GPUI_FXC_PATH = (Get-ChildItem "$kits\bin\*\x64\fxc.exe" | Select-Object -Last 1).FullName
cargo run --release --locked -p differ
# Optional positional argument opens a folder
target\release\differ.exe D:\photos
```

Ctrl+O opens a folder, Ctrl+F focuses the filename filter and F5 rescans. Click a library image to select it, press Enter to search, or right-click for a direct search and Explorer actions. Double-click to preview, use left/right arrows to navigate and Escape to close. Choose a target folder to search it or compare both libraries. The recursion switch applies to the scan and inference operations. The preview fits within 4096 pixels on the longest side.

The library and matches use virtual rows with two rows of lookahead. A bounded queue feeds up to eight image workers. The cache holds at most 512 thumbnails of up to 224 pixels per side and releases GPUI atlas entries on eviction. Model operations and SQLite writes run off the UI thread. Reload the folder with F5 after external changes.

During a folder scan, feature extraction, search or folder comparison, click **取消** in the toolbar or press **Esc**. Escape closes an open menu, preview or settings first. Cancellation lets the current inference batch and pending cache writes finish. Start **提取特征** again to reuse completed entries. Cancelling a folder scan keeps the previous library open. Model loading and cache maintenance have no cancel action.

## Feature cache

Open a library, go to **设置 → 当前图片库的特征缓存**, choose a format and click **应用并压缩**. Each folder stores its choice in `.differ_cache.db`. New databases default to INT8. Existing caches keep their precision. Applying the current precision also compacts the database. Clearing the cache deletes the database and resets the choice to INT8.

| Storage | How it works | Effect on search |
| --- | --- | --- |
| FP32 无损 | Stores every original bit, including the sign and mantissa | Exact feature round trip |
| FP16 均衡 | Rounds each component to a half-precision float | Close matches can change order |
| INT8 最小 | Uses signed bytes with a separate scale per vector | Scores can cross a threshold or change order |

This setting controls disk storage. Freshly computed features stay in full precision in memory. Reloaded FP16 and INT8 vectors are normalized before scoring. Increasing precision marks lower-precision rows for re-extraction. Use **提取特征** to regenerate them from the images. A conversion alone cannot recover discarded bits.

The app can read and update legacy `ImageFeatures` caches until you explicitly convert them. Older clients cannot use the compact rows. Close other clients and leave temporary free space for the SQLite transaction and subsequent compaction. Conversion needs no model. A failed conversion rolls back the rows and setting. If compaction fails after conversion, the new setting is already saved and you can retry compaction.

Each row uses the smallest of raw bytes, bit packing and DEFLATE, with a CRC for corruption detection. The database shares the library path prefix and removes the duplicate path index during compaction. **清理并压实** removes cached entries for missing files with accessible parent directories and reclaims space. It skips paths outside the library and dot-prefixed entries. A completed recursive indexing run with no skipped files also checks compact caches for stale entries and reclaims large blocks of free space. Cache maintenance never modifies source images.

## Single-image search

After indexing or the first search, the desktop keeps a validated snapshot of the target folder. F5 refreshes the folder and discards snapshots after external edits. A new local query from a different folder can use the resident target directly. The desktop keeps up to 256 recent query descriptors in memory and checks source size and modification time before reuse. It uses a single-image CUDA graph for new queries. Its floating-point results may differ slightly from batch extraction near a threshold.

Each eligible snapshot holds an additional FP32 matrix on the GPU, about 73.4 MiB for 50,000 images. The desktop keeps up to four snapshots. Folders below 512 rows or over a 256 MiB matrix and score budget per folder use CPU ranking, as do failed GPU allocations. Both paths score every candidate, preserve tied results in input order and apply the selected threshold. The UI resolves names and paths as cards become visible.

Run the desktop worker benchmark on disposable synthetic data from the repository root.

```powershell
cargo run --release --locked -p differ --example query_bench -- 50000
```

The benchmark uses 256 generated 640×420 JPEG patterns with hard links in a temporary library and copies in a separate query folder. It times requests through the worker queue to the results event, excluding UI rendering. It checks exact-copy retrieval, source exclusion, descending scores, query invalidation and target cache counts. The indexed measurements reset the in-process snapshots while allowing OS file caching. Query counts are 5 after reset, 61 within the same library, 21 new cross-library images, 21 repeats and 41 with both libraries indexed. Initial indexing and model load are reported separately.

## Folder throughput and the status bar

The desktop starts maximized with a grayscale theme and a #202020 canvas. During indexing, the progress rate counts only successfully extracted new rows. It is a smoothed recent sample. The final average divides the new row count by the entire indexing time, including scanning, cache lookup and write completion. Fully cached runs show the hit count without a throughput estimate.

The extraction counter and progress bar share a single display value. The worker publishes confirmed counts at batch boundaries roughly every 32 ms and updates the throughput estimate about every 100 ms. GPUI interpolates up to the last confirmed count over 16–50 ms, coalesces redraws on fast displays and stops animating when it catches up. The first batch and cache hits appear immediately. Completion uses the worker's final totals. The synthetic window benchmark reports the number of samples, distinct rendered counts and the 95th percentile interval between those counts.

When the model loads, the Rust CUDA backend creates up to 20 worker nvJPEG states and four shared states for larger jobs, runs the decode and Lanczos3 kernels on a generated frame and retains the states and scratch allocations across scans. This adds model-load time and reserves GPU memory until the model is dropped. Scratch buffers grow on demand. CUDA synchronization blocks waiting threads to leave more CPU time for decoding. Set DIFFER_NO_NVJPEG=1 before starting the app to use CPU image decoding.

For a new database the writer creates the schema concurrently with extraction. Short jobs fill the first graph. The scheduler then distributes size bands across all remaining cache misses, alternating the direction of adjacent bands. This spreads expensive work across the scan even when directory enumeration groups the largest files together. The application restores file order before returning results. Non-interlaced 8-bit RGB and RGBA PNGs use a bounded per-worker buffer, Rust inflation with checksum verification, and SIMD row reconstruction when supported. AVX-512 BW/VL CPUs can reconstruct four adjacent Paeth rows together. Unsupported inputs use the standard decoder. File and static WebP RGB buffers are also reused. The default model input is 256 px with a batch size of 24 to shorten the wait for the first result.

At 256 px, x86-64 CPUs with AVX-512 VNNI and BW can stream PNG rows into the vertical Lanczos3 pass. This path accepts static 8-bit RGB or RGBA inputs with both dimensions from 257 through 4096 and limits both the file and the decoded pixels to 32 MiB each. It retains the DEFLATE dictionary, recent rows and the reduced intermediate. VBMI and VL enable an additional horizontal RGB pass for widths up to 1280 when all required taps fit in the SIMD window. Other widths and RGBA use the standard horizontal pass. Unsupported CPUs and inputs keep the existing full-frame paths.

Eligible JPEGs use the CUDA Toolkit 13 nvJPEG hybrid backend with two-pass Lanczos3 resizing on the GPU. The GPU path accepts one or three components, dimensions up to 12,288 per axis and at most 192 MiB of decoded RGB. Outputs larger than 8 MiB use the four shared decoder streams to limit peak allocations. On those streams baseline JPEGs use the decoupled GPU hybrid decoder when available. Progressive JPEGs retain the hybrid decoder. The stream pool recycles resized device buffers only after all copies and inference have completed. Other formats and unsupported JPEGs use Rust decoding and resampling. Windows loads nvjpeg64_13.dll from the CUDA_PATH bin/x64 directory when available. Set DIFFER_NO_NVJPEG=1 to force Rust decoding. The decoders can differ in rounding and chroma upsampling.

For a read-only benchmark of an existing folder, run the following from the workspace root. Only aggregate counts and timings are printed. Each pass writes to a fresh temporary database. The benchmark reports model loading separately and checks that the number of stored SQLite rows equals the number of newly extracted features after each timed run. new_ips includes the temporary SQLite writes, total_ips also includes enumeration. The first progress event measures one complete model batch. Later segment rates use fresh row counts over each interval. The rolling_ips column reports the same smoothed sample as the desktop status bar.

```powershell
cargo build --release --locked -p differ --example folder_bench
target\release\examples\folder_bench.exe D:\photos 4096 3
```

Set `DIFFER_PROFILE=1` in the benchmark environment to print aggregate stage timings to stderr. Leave it unset when measuring throughput. Worker times sum elapsed milliseconds across threads and include time waiting for the OS or CUDA. `jpeg_sync` and `slot_wait` are included in `jpeg`. `inflate` includes PNG chunk collection and checksum verification. `scan_ms` in the profile line covers the backend stream, and `batches_ms` covers packing, copies, graph execution and callbacks within it. These operations overlap the workers. Use `total_ips` for end-to-end comparisons.

In a local comparison on the RTX 5080 and Ryzen 7 9800X3D, each build processed 14,095 files per pass with zero skips, zero feature-cache hits and 14,095 verified writes. Eight passes per build ran in alternating two-pass groups with OS caching allowed. The table gives medians at 256 px with batches of 24. Model loading is separate. The first batch starts after enumeration. Throughput depends on the input mix and CPU instruction support.

| Metric | Before streaming PNG | Streaming PNG |
|---|---:|---:|
| Whole scan including enumeration and writes | 1,820.8/s | 2,056.2/s |
| Throughput at the first sample at or above 1,000 rows | 1,754.6/s | 1,943.9/s |
| First batch on the first scan per process | 19.45 ms | 21.10 ms |
| First batch on the second scan per process | 12.55 ms | 12.00 ms |

Historical results before whole-folder scheduling and large JPEG support. On an RTX 5080 and Ryzen 7 9800X3D, five alternating headless runs per build processed 2,000 files per pass with zero hits and zero skips. OS caching was allowed. The first batch is scheduled from small files, so its rate does not represent the whole scan.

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
```

The driver generates 128 patterns, 2,048 JPEG files at 640×420 and a second folder with 32 copies in a temporary directory. Each run uses a new feature database and a real GPUI window. The timer starts inside main. The first thumbnail timestamp samples the decoded count on a frame callback. Scroll timings are callback intervals over 240 row advances, not presentation measurements. Search timings include worker-side ranking and result conversion and exclude the next paint. No private image collection is needed.

Historical baseline before continuous folder streaming and maximized startup. Three runs on an RTX 5080, Ryzen 7 9800X3D, 1360×860 logical window. Values are medians of the run metrics.

| Metric | Rust CUDA |
|---|---:|
| First frame callback | 174.69 ms |
| First 35 decoded thumbnails observed | 192.29 ms |
| Scroll interval P95 | 7.10 ms |
| Cold feature indexing | 658.2 ms |
| Cold indexing throughput | 3,111 images/s |
| Warm search median, 20 queries per run | 0.757 ms |

All 32 exact copies were found. The indexing speedup is specific to these generated images, and large or progressive JPEG files can behave differently. The benchmark drives a real GPUI window. See [dino-rs](dino-rs/README.md) for engine internals, CUDA kernels and reproducible throughput benchmarks.

## img2comfy 本地查重（Windows）

在仓库根目录执行以下命令。将示例路径换成本机目录，保留 `models/dinov3_vits16.bin`。

```powershell
cargo build --release --locked --bin differ-bridge
.\scripts\install-bridge.ps1 -ComfyRoot 'D:\ComfyUI' -ExtensionPath 'D:\Codebase\img2comfy'
```

- 脚本把独立的 Rust 主机、配置和 Native Messaging 清单放在 `%LOCALAPPDATA%\Differ\img2comfy`，仅向当前用户的 Chrome 和 Edge 注册指定扩展。解包扩展按路径计算 ID。如设置页显示的 ID 不一致，用 `-ExtensionId` 传入该 ID 重新安装。安装前请断开旧连接。
- 默认递归查询 ComfyUI 的 input 和 output。安装时可用 `-Libraries @('E:\Photos','F:\References')` 加入其他可写图库。只指定允许建立 Differ 特征缓存的本机目录。在扩展的「Differ 本地查重」中使用「添加目录」多选文件夹，勾选需要查重的目录并点击「应用目录」。路径保存在本机配置中。取消勾选 ComfyUI 目录会停用该目录的查重和增量索引，上传行为保持不变。
- 重载扩展，刷新网页。「检查连接」不读取图片。默认查重和增量索引仅用 CPU，无需模型。扩展连接空闲 20 秒后退出。
- 发送前先按文件大小筛选，再用 SHA-256 判断原文件。未命中时用梯度哈希和微博 PID 筛选，复核比例和缩略图像素差。文件目录信息按需每 120 秒更新，上传文件立即校验路径和 SHA-256，写入同一份 SQLite 缓存。不会保存缩略图。
- 旧图库和手动加入的图片在补齐指纹前可能只核对原文件，未确认时会提示并继续发送。空闲时每 250 毫秒最多补一张，每次查询后持续最多 15 秒。「刷新图库索引」会分批补齐，发送优先。动画和不支持的格式只查原文件。单张查询上限 32 MiB。
- 可选的发送前 DINOv3 深度查重在原文件未命中时使用 CUDA，首次可能需要提取整库特征。它与桌面端共享磁盘特征缓存，分开占用显存。查图只返回状态和统计数据，设置页单独读取本机目录列表。
- 运行 `.\scripts\install-bridge.ps1 -Uninstall` 可移除桥接程序及其注册，已有图库和特征缓存会保留。
- `cargo test --release --locked --test bridge` 通过独立临时目录和合成图验证协议、索引与重启行为。追加 `-- --include-ignored` 可验证深度模式，需要 CUDA 和本地模型。
