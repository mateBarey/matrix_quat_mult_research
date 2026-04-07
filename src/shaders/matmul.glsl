#version 450

// Qwen3.5-0.8B: D=1024, D_M=3584, etc.
// This is a STUB - replace with real matmul logic
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer Input { float data[]; } input_buf;
layout(set = 0, binding = 1) buffer Output { float data[]; } output_buf;

layout(push_constant) uniform PushConstants {
    uint width;
    uint height;
    uint depth;
} push;

void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    
    if (x >= push.width || y >= push.height) return;
    
    // STUB: identity copy (replace with real matmul)
    uint idx = y * push.width + x;
    output_buf.data[idx] = input_buf.data[idx];
}