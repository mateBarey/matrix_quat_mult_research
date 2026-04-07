use anyhow::{Context, Result};
use candle_core::{Tensor, Device, DType};
use candle_nn::VarBuilder;
use rayon::prelude::*;
use crate::quaternion::{Quat, QuatMatrix2D, QuatVector, CanonicalForm, QuatResult};

// ───────────────────────────────────────────────────────────────
// 🔷 MLP HIJACK (gate/up/down projections)
// ───────────────────────────────────────────────────────────────
pub struct MlpHijack {
    pub w_gate_q: QuatMatrix2D,
    pub w_up_q: QuatMatrix2D,
    pub w_down_q: QuatMatrix2D,
    pub hidden: usize,
}

impl MlpHijack {
    pub fn load(vb: VarBuilder, hidden: usize, intermediate: usize) -> Result<Self> {
        // Qwen3.5 keys: "model.language_model.layers.{i}.mlp.*"
        let prefix = "model.language_model";
        
        let get_weight = |name: &str, out_dim: usize, in_dim: usize| -> Result<Vec<f32>> {
            vb.get((out_dim, in_dim), &format!("{}.{}", prefix, name))
                .with_context(|| format!("Failed to load '{}'", name))?
                .to_dtype(DType::F32)
                .map_err(anyhow::Error::from)?
                .flatten_all()
                .map_err(anyhow::Error::from)?
                .to_vec1::<f32>()
                .map_err(anyhow::Error::from)
        };

        Ok(Self {
            w_gate_q: QuatMatrix2D::pack_real(&get_weight("layers.0.mlp.gate_proj.weight", intermediate, hidden)?, intermediate, hidden),
            w_up_q:   QuatMatrix2D::pack_real(&get_weight("layers.0.mlp.up_proj.weight", intermediate, hidden)?, intermediate, hidden),
            w_down_q: QuatMatrix2D::pack_real(&get_weight("layers.0.mlp.down_proj.weight", hidden, intermediate)?, hidden, intermediate),
            hidden,
        })
    }

    // V1.0: REMOVED _elem_q parameter - was hardcoded garbage
    pub fn forward_canonical(
        &self, x: &Tensor, form: CanonicalForm, device: &Device, sum_rows: bool,
    ) -> Result<(Tensor, Option<QuatMatrix2D>)> {
        // Convert F16 to F32 for quaternion packing
        let x_f32 = if x.dtype() == candle_core::DType::F16 {
            x.to_dtype(candle_core::DType::F32)?
        } else {
            x.clone()
        };
        
        let shape = x_f32.shape().dims();
        let (b, s, h) = (shape[0], shape[1], shape[2]);
        
        // Process each token independently
        let mut all_outputs = Vec::with_capacity(b * s);
        
        for batch_idx in 0..b {
            for seq_idx in 0..s {
                // Extract one token's embedding: [h] real floats
                let token_real = x_f32
                    .get(batch_idx)?
                    .get(seq_idx)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                
                // Pack to quaternions: [h] → [h/4]
                let token_q = QuatVector::new(
                    token_real.par_chunks_exact(4)
                        .map(|c| Quat::new(c[0], c[1], c[2], c[3]))
                        .collect()
                );
                
                // V1.0: REMOVED _elem_q parameter from apply_canonical calls
                let gate_res = self.w_gate_q.apply_canonical(&token_q, form, sum_rows);
                let up_res = self.w_up_q.apply_canonical(&token_q, form, sum_rows);
                
                // Extract REAL values for SwiGLU (take w component from each quat)
                let gate_reals: Vec<f32> = match &gate_res {
                    QuatResult::Vector(g) => g.as_slice().iter().map(|q| q.w()).collect(),
                    QuatResult::Matrix(m) => m.data.iter().map(|q| q.w()).collect(),
                };
                let up_reals: Vec<f32> = match &up_res {
                    QuatResult::Vector(u) => u.as_slice().iter().map(|q| q.w()).collect(),
                    QuatResult::Matrix(m) => m.data.iter().map(|q| q.w()).collect(),
                };
                
                // SiLU on gate values
                let silu = |v: f32| v / (1.0 + (-v).exp());
                let gate_silu: Vec<f32> = gate_reals.iter().map(|&v| silu(v)).collect();
                
                // Element-wise multiply: gate_silu * up_reals
                let hidden_reals: Vec<f32> = gate_silu.iter().zip(up_reals.iter())
                    .map(|(&g, &u)| g * u)
                    .collect();
                
                // Repack to quaternions for down projection
                let hidden_q = QuatVector::new(
                    hidden_reals.par_chunks_exact(4)
                        .map(|c| Quat::new(c[0], c[1], c[2], c[3]))
                        .collect()
                );
                
                // V1.0: REMOVED _elem_q parameter from apply_canonical call
                let out = self.w_down_q.apply_canonical(&hidden_q, form, sum_rows);
                all_outputs.push(out);
            }
        }
        
        // Unpack and reshape outputs
        let mut flat_out = Vec::with_capacity(b * s * self.hidden);
        for out in all_outputs {
            if let QuatResult::Vector(v) = out {
                flat_out.extend(v.unpack_to_real());
            } else if let QuatResult::Matrix(m) = out {
                flat_out.extend(m.unpack_to_real());
            }
        }
        
        let out_shape = vec![b, s, self.hidden];
        let tensor = Tensor::from_vec(flat_out, out_shape.as_slice(), device)?;
        
        // Convert back to F16 if input was F16
        let final_tensor = if x.dtype() == candle_core::DType::F16 {
            tensor.to_dtype(candle_core::DType::F16)?
        } else {
            tensor
        };
        
        Ok((final_tensor, None))
    }
}