# Differ

Find similar images and compare folders locally on Windows.

Requires Rust (MSVC), the Windows SDK, the CUDA Toolkit, and an NVIDIA GPU (SM80+).

Place the DINOv3 weights in `models/dinov3_vits16.bin`.

```powershell
cargo run --release --locked -p differ
```

Open a folder with **Ctrl+O**, select an image, and press **Enter** to search.

[Desktop guide](docs/desktop.md)
