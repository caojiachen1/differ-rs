fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=differ.rc");
        println!("cargo:rerun-if-changed=../src-tauri/icons/icon.ico");
        embed_resource::compile_for("differ.rc", ["differ"], embed_resource::NONE)
            .manifest_required()
            .expect("failed to embed the Differ window icon");
    }
}
