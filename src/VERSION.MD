# qwen_quat_research Versions

## V1.0 (2026-04-06)
- Initial quaternion MLP hijack pipeline
- Big Q packing: ℝ^{M×N} → ℍ^{M×ceil(N/4)}
- 6 canonical forms: Qx1, X1Q, X1BarQ, Qx1Bar, X1BarQx1, X1Qx1Bar
- Polars + Parquet output for embeddings
- Text decoding via QwenTokenizer

## V1.1 (2026-04-06) - CURRENT
- ✅ Fix: F16/F32 dtype conversion in forward pass
- ✅ Fix: Save BOTH quaternion embeddings AND decoded text per canonical form
- ✅ Fix: Guaranteed default saves via config serde defaults
- ✅ Fix: Proper chat template tokenization with special token registration