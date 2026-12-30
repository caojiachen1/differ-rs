//! Model information shared by the inference backends.

use serde::{Deserialize, Serialize};
use crate::dinov3::config::ModelConfig;

/// Information about the currently loaded model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub backend: String,
    pub config: ModelConfig,
    pub quantization: Option<String>,
}
