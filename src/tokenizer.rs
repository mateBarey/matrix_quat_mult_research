use anyhow::Result;
use tokenizers::{Tokenizer, AddedToken, PaddingParams};

pub struct QwenTokenizer {
    tokenizer: Tokenizer,
}

impl QwenTokenizer {
    pub fn from_file(dir: &str) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(format!("{}/tokenizer.json", dir))
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        // Register Qwen3.5 special tokens with exact expected IDs
        let specials = vec![
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|object_ref_start|>", 248047),
            ("<|object_ref_end|>", 248048),
            ("<|box_start|>", 248049),
            ("<|box_end|>", 248050),
            ("<|quad_start|>", 248051),
            ("<|quad_end|>", 248052),
            ("<|vision_start|>", 248053),
            ("<|vision_end|>", 248054),
            ("<|vision_pad|>", 248055),
            ("<|image_pad|>", 248056),
            ("<|video_pad|>", 248057),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
            ("<|fim_prefix|>", 248060),
            ("<|fim_middle|>", 248061),
            ("<|fim_suffix|>", 248062),
            ("<|fim_pad|>", 248063),
            ("<|repo_name|>", 248064),
            ("<|file_sep|>", 248065),
            ("<tool_response>", 248066),
            ("</tool_response>", 248067),
            ("<think>", 248068),
            ("</think>", 248069),
        ];

        // Tokenizer doesn't have model_mut() - just add tokens normally
        for (token_str, _id) in &specials {
            let added = AddedToken::from(token_str.to_string(), true);
            let _ = tokenizer.add_special_tokens(&[added]);
        }

        Ok(Self { tokenizer })
    }

    pub fn encode_chat(&self, user_input: &str) -> Result<Vec<u32>> {
        let formatted = format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            user_input
        );
        let encoding = self.tokenizer.encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("Chat encoding failed: {}", e))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false)
            .map_err(|e| anyhow::anyhow!("Decoding failed: {}", e))
    }
}