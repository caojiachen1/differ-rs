//! Tauri command handlers.

#[cfg(feature = "webview")]
pub mod filesystem;
pub mod inference;
#[cfg(feature = "webview")]
pub mod cache;

// Re-export commands for easy registration
#[cfg(feature = "webview")]
pub use filesystem::{scan_folder, get_thumbnail, get_thumbnails, read_image, show_in_folder};
#[cfg(feature = "webview")]
pub use inference::{load_model, get_backend_info, extract_features, search_similar, compare_folders};
#[cfg(feature = "webview")]
pub use cache::{get_cache_stats, clear_cache};
