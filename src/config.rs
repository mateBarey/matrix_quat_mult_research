use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;

#[derive(Debug, Deserialize, Clone)]
pub struct Config {
    pub model: ModelConfig,
    pub inputs: InputsConfig,
    pub output: OutputConfig,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ModelConfig {
    pub safetensors_path: String,
    pub tokenizer_dir: String,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub vocab_size: usize,  // ← ADD THIS

}

#[derive(Debug, Deserialize, Clone)]
pub struct InputsConfig {
    pub groups: Vec<InputGroup>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct InputGroup {
    pub label: String,
    pub file: String,
}

// Update OutputConfig to guarantee saves run by default
#[derive(Debug, Deserialize, Clone)]
pub struct OutputConfig {
    pub dir: String,
    #[serde(default = "default_true")]
    pub save_real: bool,
    #[serde(default = "default_true")]
    pub save_quat: bool,
    #[serde(default = "default_true")]
    pub save_text: bool,
    #[serde(default = "default_true")]
    pub run_standard_baseline: bool,
    #[serde(default = "default_true")]
    pub run_conjugates: bool,
}

fn default_true() -> bool { true }

pub fn load(path: &str) -> Result<Config> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read config: {}", path))?;
    serde_yaml::from_str(&content)
        .with_context(|| "Failed to parse YAML config")
}