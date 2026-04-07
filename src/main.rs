mod config;
mod quaternion;
mod model;
mod pipeline;
mod tokenizer;
use anyhow::Result;
use env_logger::Env;

// Add this function to inspect safetensors keys
fn inspect_safetensors_keys(path: &str) -> anyhow::Result<()> {
    use safetensors::SafeTensors;
    use std::fs;
    
    let bytes = fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    
    println!("🔍 Available keys in {}:", path);
    let mut keys: Vec<_> = st.names().into_iter().collect();
    keys.sort();
    for (i, key) in keys.iter().take(50).enumerate() {
        println!("  {:3}. {}", i+1, key);
    }
    if keys.len() > 50 {
        println!("  ... and {} more", keys.len() - 50);
    }
    Ok(())
}

// Update main() to run inspection first
fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(Env::default().default_filter_or("info")).init();
    
    // DEBUG: Inspect keys first
    let cfg = config::load("research_config.yaml")?;
    inspect_safetensors_keys(&cfg.model.safetensors_path)?;
    
    // Then proceed with pipeline
    log::info!("🚀 Qwen3.5 Quaternion Canonical Research Pipeline");
    let runner = pipeline::ResearchRunner::new(&cfg)?;
    runner.run()?;
    
    log::info!("✅ Pipeline complete.");
    Ok(())
}
