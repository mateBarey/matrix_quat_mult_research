#version 450

// Qwen3.5-0.8B quaternion tensor: [B, S, D/4, 4] flattened to [N, 4]
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;

// Input quaternion tensor (flattened f32 array, groups of 4 = one quat)
layout(set = 0, binding = 0) buffer InputQuats { float data[]; } input_quats;

// Fixed multiplier quaternion p = (pw, px, py, pz)
layout(push_constant) uniform Multiplier {
    float pw, px, py, pz;
    bool use_left_mul;  // true = L_p(q), false = R_p(q)
} mult;

// Output quaternion tensor
layout(set = 0, binding = 1) buffer OutputQuats { float data[]; } output_quats;

// Helper: load quaternion from flattened array
Quat load_quat(uint base_idx) {
    return Quat(
        input_quats.data[base_idx + 0],
        input_quats.data[base_idx + 1],
        input_quats.data[base_idx + 2],
        input_quats.data[base_idx + 3]
    );
}

// Helper: store quaternion to flattened array
void store_quat(uint base_idx, Quat q) {
    output_quats.data[base_idx + 0] = q.w;
    output_quats.data[base_idx + 1] = q.x;
    output_quats.data[base_idx + 2] = q.y;
    output_quats.data[base_idx + 3] = q.z;
}

// Quaternion struct for GLSL
struct Quat { float w, x, y, z; };

// ***a*** LEFT MULTIPLICATION: p ⊗ q
Quat left_mul(Quat p, Quat q) {
    return Quat(
        p.w*q.w - p.x*q.x - p.y*q.y - p.z*q.z,
        p.w*q.x + p.x*q.w + p.y*q.z - p.z*q.y,
        p.w*q.y - p.x*q.z + p.y*q.w + p.z*q.x,
        p.w*q.z + p.x*q.y - p.y*q.x + p.z*q.w
    );
}

// ***a*** RIGHT MULTIPLICATION: q ⊗ p
Quat right_mul(Quat p, Quat q) {
    return Quat(
        q.w*p.w - q.x*p.x - q.y*p.y - q.z*p.z,
        q.w*p.x + q.x*p.w + q.y*p.z - q.z*p.y,
        q.w*p.y - q.x*p.z + q.y*p.w + q.z*p.x,
        q.w*p.z + q.x*p.y - q.y*p.x + q.z*p.w
    );
}

void main() {
    uint quat_idx = gl_GlobalInvocationID.x;
    uint base_idx = quat_idx * 4;
    
    if (base_idx + 3 >= input_quats.data.length()) return;
    
    Quat q = load_quat(base_idx);
    Quat p = Quat(mult.pw, mult.px, mult.py, mult.pz);
    
    Quat result = mult.use_left_mul 
        ? left_mul(p, q)   // L_p(q)
        : right_mul(p, q); // R_p(q)
    
    store_quat(base_idx, result);
}