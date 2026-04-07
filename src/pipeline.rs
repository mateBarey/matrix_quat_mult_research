use anyhow::{Result};
use candle_core::{Tensor, Device};
use candle_nn::{rms_norm, linear_no_bias, Module, RmsNorm, VarBuilder};
use safetensors::SafeTensors;
use rayon::prelude::*;
use polars::prelude::*;
use std::cell::Cell;
use std::fs;
use std::sync::Arc;
use crate::config::Config;
use crate::model::MlpHijack;
use crate::quaternion::{Quat, QuatMatrix2D, QuatVector, CanonicalForm, QuatResult};
use crate::tokenizer::QwenTokenizer;

pub struct ResearchRunner {
    cfg: Arc<Config>,
    model: Arc<ModelWrapper>,
    tokenizer: Arc<QwenTokenizer>,
    hijacks: Vec<MlpHijack>,
    _device: Device,
}

struct ModelWrapper {
    embed: candle_nn::Embedding,
    norm_f: RmsNorm,
    lm_head: candle_nn::Linear,
}

impl ResearchRunner {
    pub fn new(cfg: &Config) -> Result<Self> {
        let device = Device::Cpu;
        let prefix = "model.language_model";
        
        let bytes = fs::read(&cfg.model.safetensors_path)?;
        let vb = candle_nn::VarBuilder::from_buffered_safetensors(bytes, candle_core::DType::F16, &device)?;

        const EMBED_KEY: &str = "model.language_model.embed_tokens.weight";
        const NORM_KEY: &str = "model.language_model.norm.weight";
        const MLP_GATE: &str = "model.language_model.layers.0.mlp.gate_proj.weight";
        const MLP_UP: &str = "model.language_model.layers.0.mlp.up_proj.weight";
        const MLP_DOWN: &str = "model.language_model.layers.0.mlp.down_proj.weight";

        let get_w = |key: &str, out: usize, in_: usize| -> Result<Vec<f32>> {
            let t = vb.get((out, in_), key)
                .map_err(|e| anyhow::anyhow!("Missing key {}: {}", key, e))?;
            let t = t.to_dtype(candle_core::DType::F32)
                .map_err(|e| anyhow::anyhow!("to_dtype failed for {}: {}", key, e))?;
            let t = t.flatten_all()
                .map_err(|e| anyhow::anyhow!("flatten_all failed for {}: {}", key, e))?;
            t.to_vec1::<f32>()
                .map_err(|e| anyhow::anyhow!("to_vec1 failed for {}: {}", key, e))
        };

        let embed_w = vb.get((cfg.model.vocab_size, cfg.model.hidden_dim), EMBED_KEY)
            .map_err(|e| anyhow::anyhow!("Missing {}: {}", EMBED_KEY, e))?;
        let embed = candle_nn::Embedding::new(embed_w.clone(), cfg.model.hidden_dim);
        
        let norm_w = vb.get((cfg.model.hidden_dim,), NORM_KEY)
            .map_err(|e| anyhow::anyhow!("Missing {}: {}", NORM_KEY, e))?;
        let norm_f = RmsNorm::new(norm_w, 1e-5);
        
        // LM Head tied to embedding (matches Qwen3.5 architecture)
        let lm_head = candle_nn::Linear::new(embed_w, None);
        
        let hijacks = vec![MlpHijack {
            w_gate_q: crate::quaternion::QuatMatrix2D::pack_real(&get_w(MLP_GATE, cfg.model.intermediate_dim, cfg.model.hidden_dim)?, cfg.model.intermediate_dim, cfg.model.hidden_dim),
            w_up_q:   crate::quaternion::QuatMatrix2D::pack_real(&get_w(MLP_UP, cfg.model.intermediate_dim, cfg.model.hidden_dim)?, cfg.model.intermediate_dim, cfg.model.hidden_dim),
            w_down_q: crate::quaternion::QuatMatrix2D::pack_real(&get_w(MLP_DOWN, cfg.model.hidden_dim, cfg.model.intermediate_dim)?, cfg.model.hidden_dim, cfg.model.intermediate_dim),
            hidden: cfg.model.hidden_dim,
        }];
        
        let tokenizer = QwenTokenizer::from_file(&cfg.model.tokenizer_dir)?;
        let model = ModelWrapper { embed, norm_f, lm_head };

        Ok(Self { 
            cfg: Arc::new(cfg.clone()), 
            model: Arc::new(model), 
            tokenizer: Arc::new(tokenizer), 
            hijacks, 
            _device: device 
        })
    }

    pub fn run(&self) -> Result<()> {
        // V1.0: REMOVED hardcoded elem_q
        let mut jobs = Vec::new();
        for group in &self.cfg.inputs.groups {
            let lines = fs::read_to_string(&group.file)?
                .lines().map(|l| (group.label.clone(), l.trim().to_string())).collect::<Vec<_>>();
            jobs.extend(lines);
        }

        // V1.0: REMOVED elem_q from process_input calls
        jobs.par_iter().for_each(|(label, text)| {
            let _ = self.process_input(label, text, false);
            if self.cfg.output.run_conjugates {
                let _ = self.process_input(label, text, true);
            }
        });
        Ok(())
    }

    // V1.0: REMOVED elem_q parameter
    fn process_input(&self, label: &str, text: &str, conj: bool) -> Result<()> {
        // 1. TOKENIZE WITH CHAT TEMPLATE
        let ids = match self.tokenizer.encode_chat(text) {
            Ok(ids) => ids,
            Err(e) => { log::error!("Failed to encode '{}': {}", text, e); return Ok(()); }
        };
        if ids.is_empty() { return Ok(()); }

        let suffix = if conj { "_bar" } else { "" };
        let input_tensor = Tensor::new(&ids[..], &self._device)?.unsqueeze(0)?;

        // 2. FORWARD PASS
        let embed_real = match self.model.embed.forward(&input_tensor) {
            Ok(t) => t,
            Err(e) => { log::error!("Embedding failed: {}", e); return Ok(()); }
        };

        // 3. CREATE OUTPUT DIR AND ID
        let id = format!("{:04}_{}", text.chars().count() % 9999, label);
        let base = format!("{}/{}{}", self.cfg.output.dir, id, suffix);
        let saved_any = Cell::new(false);

        // Helper to safely save parquet files
        let save = |tag: &str, data: &Tensor, form: Option<&str>| -> Result<()> {
            if !self.cfg.output.save_real { return Ok(()); }
            let flat = match data.flatten_all()?.to_vec1::<f32>() {
                Ok(f) => f,
                Err(_) => return Ok(()),
            };
            let mut df = DataFrame::new(vec![
                Series::new("sample_id", vec![id.as_str()]),
                Series::new("tag", vec![tag]),
                Series::new("form", vec![form.unwrap_or("none")]),
                Series::new("value", flat),
            ])?;
            fs::create_dir_all(&base)?;
            let path = format!("{}/{}_{}.parquet", base, tag, form.unwrap_or("none"));
            let file = std::fs::File::create(&path)?;
            ParquetWriter::new(file).with_compression(ParquetCompression::Snappy).finish(&mut df)?;
            saved_any.set(true);
            Ok(())
        };

        // Save pre-MLP real
        let _ = save("pre_mlp_real", &embed_real, None);

        // Run forms
        let forms = CanonicalForm::all();
        for form in forms {
            let form_str = form.as_str();
            
            // V1.0: REMOVED elem_q from forward_canonical call
            let (post_real, post_quat_opt) = match self.hijacks[0].forward_canonical(&embed_real, *form, &self._device, true) {
                Ok(res) => res,
                Err(e) => { log::warn!("Hijack failed for {}: {}", form_str, e); continue; }
            };
            
            let _ = save(&format!("post_mlp_real_{}", form_str), &post_real, Some(form_str));

            // Save quaternion embeddings if enabled
            if self.cfg.output.save_quat {
                if let Some(qm) = post_quat_opt {
                    let (rows, cols) = (qm.rows, qm.cols);
                    let mut records = Vec::with_capacity(rows * cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            if let Some(q) = qm.get(r, c) {
                                records.push((id.as_str(), form_str, r, c, q.w(), q.x(), q.y(), q.z()));
                            }
                        }
                    }
                    if !records.is_empty() {
                        let mut df = DataFrame::new(vec![
                            Series::new("sample_id", records.iter().map(|(s,_,_,_,_,_,_,_)| *s).collect::<Vec<_>>()),
                            Series::new("form", records.iter().map(|(_,f,_,_,_,_,_,_)| *f).collect::<Vec<&str>>()),
                            Series::new("row", records.iter().map(|(_,_,r,_,_,_,_,_)| *r as u32).collect::<Vec<u32>>()),
                            Series::new("col", records.iter().map(|(_,_,_,c,_,_,_,_)| *c as u32).collect::<Vec<u32>>()),
                            Series::new("w", records.iter().map(|(_,_,_,_,w,_,_,_)| *w).collect::<Vec<f32>>()),
                            Series::new("x", records.iter().map(|(_,_,_,_,_,x,_,_)| *x).collect::<Vec<f32>>()),
                            Series::new("y", records.iter().map(|(_,_,_,_,_,_,y,_)| *y).collect::<Vec<f32>>()),
                            Series::new("z", records.iter().map(|(_,_,_,_,_,_,_,z)| *z).collect::<Vec<f32>>()),
                        ])?;
                        fs::create_dir_all(&base)?;
                        let path = format!("{}/post_mlp_quat_{}_{}.parquet", base, form_str, id);
                        let file = std::fs::File::create(&path)?;
                        ParquetWriter::new(file).with_compression(ParquetCompression::Snappy).finish(&mut df)?;
                        saved_any.set(true);
                    }
                }
            }

            // Decode & save text with fallback
            let logits = match self.model.lm_head.forward(&self.model.norm_f.forward(&post_real)?) {
                Ok(l) => l,
                Err(_) => continue,
            };
            let tokens = greedy_decode(&logits);
            
            if self.cfg.output.save_text {
                fs::create_dir_all(&base)?;
                
                // Try proper decode first
                if let Ok(txt) = self.tokenizer.decode(&tokens) {
                    fs::write(format!("{}/output_{}.txt", base, form_str), &txt)?;
                    saved_any.set(true);
                } else {
                    // Fallback to token IDs
                    let txt = tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ");
                    fs::write(format!("{}/output_{}_token_ids.txt", base, form_str), &txt)?;
                    saved_any.set(true);
                    log::warn!("Tokenizer decode failed for {}, saved token IDs", form_str);
                }
            }
        }
        
        // Save input unembedded text
        if self.cfg.output.save_text {
            fs::create_dir_all(&base)?;
            fs::write(format!("{}/input_unembedded.txt", base), text)?;
            saved_any.set(true);
        }
        
        if saved_any.get() {
            log::info!("✅ Processed: {}{}", id, suffix);
        }
        Ok(())
    }
}

fn greedy_decode(logits: &Tensor) -> Vec<u32> {
    let s = logits.shape().dims();
    (0..s[1]).map(|t| {
        logits.get(0).ok().and_then(|r| r.get(t).ok())
            .and_then(|slice| slice.flatten_all().ok())
            .and_then(|flat| flat.argmax(0).ok())
            .and_then(|arg| arg.to_scalar::<u32>().ok())
            .unwrap_or(0)
    }).collect()
}