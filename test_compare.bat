@echo off
title DINOv3 Rust CUDA vs GGML Comparison
cd /d "%~dp0"

echo === DINOv3 Rust CUDA vs GGML Comparison (all CUDA) ===
echo.

echo [1/2] Building (release, CUDA)...
cargo build --release -p differ-tauri --no-default-features --features rust-cuda,ggml-cuda --example compare_demo --quiet
if %errorlevel% neq 0 (
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

echo [2/2] Running comparison over all images in test\ ...
echo.
cargo run --release -p differ-tauri --no-default-features --features rust-cuda,ggml-cuda --example compare_demo --quiet
echo.

if %errorlevel% equ 0 (
    echo === PASS ===
) else (
    echo === FAILED (exit code: %errorlevel%) ===
)
pause
