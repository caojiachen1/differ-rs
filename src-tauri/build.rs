#[cfg(feature = "turbojpeg")]
fn build_jpeg() {
    // Truncated-scan progressive JPEG decode shim: built from source and
    // linked against the jpeg-static library that turbojpeg-sys already
    // compiles and link-searches (links key injects the library directory
    // globally). Headers are a snapshot of turbojpeg-sys 1.2's generated
    // jconfig — regenerate from its out/include when bumping turbojpeg-sys.
    println!("cargo:rerun-if-changed=src/dinov3/jpeg_trunc.c");
    println!("cargo:rerun-if-changed=src/dinov3/jpeg_include/jconfig.h");
    cc::Build::new()
        .file("src/dinov3/jpeg_trunc.c")
        .include("src/dinov3/jpeg_include")
        .compile("differ_jpeg_trunc");
    println!("cargo:rustc-link-lib=static=jpeg-static");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=dylib=advapi32");
    }

}

fn main() {
    #[cfg(feature = "turbojpeg")]
    build_jpeg();
    #[cfg(feature = "webview")]
    tauri_build::build()
}
