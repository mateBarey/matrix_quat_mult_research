// build.rs
use vulkano_shaders::shader_module;
use std::env;
use std::path::PathBuf;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    
    // Compile our compute shader
    shader_module!(
        source: "shaders/matmul.glsl",
        ty: "compute",
        path: out_dir.join("matmul.rs")
    );
}