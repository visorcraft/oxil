//! Strongly-typed model configuration and mixed-precision quantization resolution.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use oxil_backend::LayerIdx;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ModelError;
use crate::fitq::OqhConfig;
use crate::vision_config::{VisionConfig, VisionSpecialTokens};

/// Attention mechanism used by a single layer in a hybrid model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// Gated `DeltaNet` / linear-attention recurrent layer (`O(1)` state).
    LinearAttention,
    /// Softmax full-attention layer (GQA / QSA with token-addressable KV cache).
    #[serde(alias = "qwen_sparse_attention")]
    FullAttention,
}

/// Affine or block quantization parameters for a tensor or model default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationSpec {
    /// Bit-width per weight (e.g., 4, 6, 8).
    pub bits: u8,
    /// Quantization group size (e.g., 32 or 64).
    pub group_size: u16,
    /// Quantization mode string (e.g., `"affine"`, `"mxfp4"`, `"mxfp8"`).
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

fn default_quant_mode() -> String {
    "affine".to_owned()
}

/// Global quantization defaults plus per-tensor mixed-precision overrides (such as oQ4e).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantizationMap {
    /// Model-wide fallback quantization.
    pub default: Option<QuantizationSpec>,
    /// Per-tensor overrides keyed by normalized parameter path.
    pub overrides: HashMap<String, QuantizationSpec>,
}

impl QuantizationMap {
    /// Resolves quantization settings for a tensor, checking both raw and
    /// `language_model.`-stripped keys for VLM checkpoints.
    #[must_use]
    pub fn resolve(&self, tensor_key: &str) -> Option<&QuantizationSpec> {
        if let Some(spec) = self.overrides.get(tensor_key) {
            return Some(spec);
        }
        if let Some(stripped) = tensor_key.strip_prefix("language_model.")
            && let Some(spec) = self.overrides.get(stripped)
        {
            return Some(spec);
        }
        let prefixed = format!("language_model.{tensor_key}");
        if let Some(spec) = self.overrides.get(&prefixed) {
            return Some(spec);
        }
        self.default.as_ref()
    }

    /// Returns the maximum quantization bit-width explicitly overridden on bulk memory tables
    /// (`ngram_embedding` PLE shards and MoE `switch_mlp` experts), without falling back to the
    /// default quantization spec.
    #[must_use]
    pub fn bulk_override_bits(&self) -> Option<u8> {
        let mut bulk_max: Option<u8> = None;
        for (key, spec) in &self.overrides {
            if key.contains("ngram_embedding") || key.contains("switch_mlp") {
                bulk_max = Some(bulk_max.map_or(spec.bits, |m| m.max(spec.bits)));
            }
        }
        bulk_max
    }

    /// Estimates the effective quantization bit-width of the model's bulk memory tables
    /// (`ngram_embedding` PLE shards and MoE `switch_mlp` experts), ignoring high-precision
    /// overrides on small attention/GDN projections (like `oQ4e-mtp`'s 8-bit attention weights).
    #[must_use]
    pub fn effective_bulk_bits(&self) -> Option<u8> {
        self.bulk_override_bits()
            .or_else(|| self.default.as_ref().map(|q| q.bits))
    }

    pub(crate) fn from_config_value(root: &Value) -> Self {
        Self::from_value(root)
    }

    fn from_value(root: &Value) -> Self {
        let Some(obj) = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .and_then(Value::as_object)
        else {
            return Self::default();
        };

        let default = serde_json::from_value::<QuantizationSpec>(Value::Object(obj.clone())).ok();
        let mut overrides = HashMap::new();
        for (key, val) in obj {
            if val.is_object()
                && let Ok(spec) = serde_json::from_value::<QuantizationSpec>(val.clone())
            {
                overrides.insert(key.clone(), spec);
            }
        }
        Self { default, overrides }
    }
}

/// Rotary position embedding parameters embedded in `text_config.rope_parameters`.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    /// Base frequency `rope_theta` (e.g., `10_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by `RoPE`.
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// Interleaved 3D `M-RoPE` half-dim allocations `[T, H, W]` (e.g., `[11, 11, 10]`).
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
}

fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            mrope_section: default_mrope_section(),
        }
    }
}

/// Text backbone configuration for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`).
#[derive(Debug, Clone, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Qwen4MoeTextConfig {
    /// Hidden representation width.
    pub hidden_size: usize,
    /// Total number of decoder layers.
    pub num_hidden_layers: usize,
    /// Per-layer kind (`linear_attention` vs `full_attention`).
    pub layer_types: Vec<LayerKind>,
    /// Number of query attention heads on full-attention layers.
    pub num_attention_heads: usize,
    /// Number of key/value heads on full-attention layers.
    pub num_key_value_heads: usize,
    /// Dimension of each full-attention head.
    pub head_dim: usize,
    /// Fraction of `head_dim` rotated by `RoPE` (e.g., 0.25 -> 64 dims).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// Detailed rotary embedding parameters.
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    /// `RMSNorm` epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Total number of routed `MoE` experts.
    pub num_experts: usize,
    /// Number of active experts selected per token.
    pub num_experts_per_tok: usize,
    /// Whether top-k router probabilities are renormalized to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Number of Hyper-Connection streams (`hc_count`).
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    /// Sparse attention indexer token budget (`indexer_budget`).
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    /// QSA indexer query head count (`indexer_n_heads`).
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    /// QSA indexer per-head dimension (`indexer_head_dim`).
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    /// QSA block compression ratio (`indexer_compress_ratio`, e.g., 4).
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,
    /// Maximum supported context window length.
    pub max_position_embeddings: usize,
    /// One-based layer IDs carrying a Per-Layer Embedding (PLE) n-gram table.
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// Dimension of the PLE n-gram embedding output.
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// PLE depthwise `conv1d` kernel size.
    #[serde(default = "default_conv_kernel")]
    pub ple_conv_kernel_size: usize,
    /// PLE n-gram order (`ngram_size`, e.g., 3 for bigrams + trigrams).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Number of n-gram hash heads per order (`heads_per_ngram`).
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    /// Number of shards splitting the PLE n-gram embedding table.
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    /// Base vocabulary size for deterministic PLE per-head prime sizing.
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    /// Deterministic seed used to derive PLE n-gram hash multipliers.
    #[serde(default = "default_ple_seed")]
    pub seed: u64,
    /// EOS token ID used for PLE segment resets.
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    /// Activation used in `GatedDeltaNet` output norm (`"sigmoid"` or `"silu"`).
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    /// Number of linear-attention key heads.
    pub linear_num_key_heads: usize,
    /// Number of linear-attention value heads.
    pub linear_num_value_heads: usize,
    /// Dimension per linear-attention key head.
    pub linear_key_head_dim: usize,
    /// Dimension per linear-attention value head.
    pub linear_value_head_dim: usize,
    /// Depthwise conv1d kernel size inside `GatedDeltaNet` layers.
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
}

fn default_partial_rotary() -> f32 {
    0.25
}
fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_hc_count() -> usize {
    4
}
fn default_conv_kernel() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_ngram_vocab_size_base() -> usize {
    20_000_000
}
fn default_ple_seed() -> u64 {
    1234
}
fn default_output_gate() -> String {
    "sigmoid".to_owned()
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_compress_ratio() -> usize {
    4
}

impl Qwen4MoeTextConfig {
    /// Returns the layer kind at `index`, if within bounds.
    #[must_use]
    pub fn layer_kind(&self, index: LayerIdx) -> Option<LayerKind> {
        self.layer_types.get(index.0).copied()
    }

    /// Number of `GatedDeltaNet` (`linear_attention`) layers.
    #[must_use]
    pub fn linear_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    /// Number of full softmax attention layers.
    #[must_use]
    pub fn full_attention_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::FullAttention)
            .count()
    }

    /// Number of dimensions rotated by `RoPE` on each full-attention head.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        (self.head_dim as f32 * factor).round() as usize
    }

    /// Primary EOS token ID used by PLE segment resets.
    #[must_use]
    pub fn primary_eos_token_id(&self) -> i64 {
        match &self.eos_token_id {
            Some(Value::Number(n)) => n.as_i64().unwrap_or(248_044),
            Some(Value::Array(arr)) => arr.first().and_then(Value::as_i64).unwrap_or(248_044),
            _ => 248_044,
        }
    }
}

pub use crate::inkling2::config::{Inkling2LoopConfig, Inkling2LoopCoreConfig};

/// Supported model architectures parsed from an MLX checkpoint directory.
#[derive(Debug, Clone)]
pub enum ModelArchitecture {
    /// Qwen4 hybrid `GatedDeltaNet` + QSA + `MoE` checkpoint (`qwen4_moe`).
    Qwen4Moe(Box<Qwen4MoeTextConfig>),
    /// Inkling 2 looped text checkpoint (`inkling2_loop`).
    Inkling2Loop(Box<Inkling2LoopConfig>),
    /// Unrecognized architecture preserved with its raw `model_type`.
    Unsupported {
        /// Value of `model_type` in `config.json`.
        model_type: String,
    },
}

/// Parsed model metadata and quantization map loaded from a model directory.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Normalized model identifier (typically directory name).
    pub model_id: String,
    /// Parsed architecture parameters.
    pub architecture: ModelArchitecture,
    /// Global and per-tensor mixed-precision quantization parameters.
    pub quantization: QuantizationMap,
    /// Optional `oQh` format v2 trellis tensor metadata (`config.json["omlx_oqh"]`).
    pub oqh: Option<OqhConfig>,
    /// Optional Vision Transformer encoder configuration (`vision_config`).
    pub vision: Option<VisionConfig>,
    /// Special multimodal boundary and pad token IDs.
    pub vision_tokens: VisionSpecialTokens,
}

impl ModelConfig {
    /// Reads and parses `config.json` (or GGUF metadata for `qwen4exp` `.gguf` checkpoints).
    pub fn from_dir(model_dir: &Path) -> Result<Self, ModelError> {
        if crate::qwen4::is_qwen4_gguf(model_dir) {
            let catalog = crate::gguf::GgufCatalog::open(model_dir)?;
            let (cfg, _) = crate::qwen4::gguf_config::parse_qwen4_gguf_config(&catalog, model_dir)?;
            return Ok(cfg);
        }
        let (dir, _) = crate::split_fitq_file_path(model_dir);
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
            path: cfg_path.clone(),
            source,
        })?;
        let model_id = dir
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned)
            .or_else(|| {
                fs::canonicalize(dir).ok().and_then(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(ToOwned::to_owned)
                })
            })
            .unwrap_or_else(|| "unknown".to_owned());
        Self::from_json_str(&model_id, &raw)
    }

    /// Parses a model configuration directly from a JSON string.
    pub fn from_json_str(model_id: &str, json_str: &str) -> Result<Self, ModelError> {
        let root: Value = serde_json::from_str(json_str)?;
        let model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let quantization = QuantizationMap::from_value(&root);
        let oqh = OqhConfig::parse_from_root(&root)?;

        let architecture = match model_type.as_str() {
            "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text" => {
                let text_node = root.get("text_config").unwrap_or(&root);
                let text_cfg: Qwen4MoeTextConfig = serde_json::from_value(text_node.clone())?;
                ModelArchitecture::Qwen4Moe(Box::new(text_cfg))
            }
            "inkling2_loop" | "inkling2_loop_text" | "inkling2" => {
                let text_node = root.get("text_config").unwrap_or(&root);
                let text_cfg: Inkling2LoopConfig = serde_json::from_value(text_node.clone())?;
                text_cfg.validate().map_err(ModelError::InvalidShape)?;
                ModelArchitecture::Inkling2Loop(Box::new(text_cfg))
            }
            _ => ModelArchitecture::Unsupported { model_type },
        };

        let vision = root
            .get("vision_config")
            .and_then(|v| serde_json::from_value::<VisionConfig>(v.clone()).ok());
        let vision_tokens = VisionSpecialTokens::from_root(&root);

        Ok(Self {
            model_id: model_id.to_owned(),
            architecture,
            quantization,
            oqh,
            vision,
            vision_tokens,
        })
    }

    /// Returns `true` when the architecture mixes `GatedDeltaNet` and full attention.
    #[must_use]
    pub fn is_hybrid_gdn(&self) -> bool {
        matches!(
            &self.architecture,
            ModelArchitecture::Qwen4Moe(cfg) if cfg.linear_layer_count() > 0
        )
    }

    /// Returns `true` when this is an Inkling 2 checkpoint.
    #[must_use]
    pub fn is_inkling2(&self) -> bool {
        matches!(&self.architecture, ModelArchitecture::Inkling2Loop(_))
    }

    /// Estimates the effective bit-width of the checkpoint's bulk memory tables (`PLE` + `MoE`).
    ///
    /// Returns `Some(16)` for unquantized BF16/F16 checkpoints (`quantization` absent and neither
    /// `oQh` nor `.fitq`), `None` for compact trellis/FITQ packs (`omlx_oqh` / `.fitq` even when
    /// attention/GDN projections default to 8-bit affine), and `Some(bits)` for MLX affine.
    #[must_use]
    pub fn effective_bulk_bits(&self, is_fitq: bool) -> Option<u8> {
        if let Some(bits) = self.quantization.bulk_override_bits() {
            return Some(bits);
        }
        if self.oqh.is_some() || is_fitq {
            return None;
        }
        self.quantization.effective_bulk_bits().or(Some(16))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_flash_next_qwen4_exp_config_parses_cleanly() -> Result<(), ModelError> {
        let raw = r#"{
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_embed_dim": 2560,
                "ple_layer_ids": [2],
                "ngram_vocab_size_base": 20000000,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "max_position_embeddings": 262144,
                "vocab_size": 248320
            }
        }"#;
        let cfg = ModelConfig::from_json_str("Qwen3.8-Flash-Next-oQ4e-mtp", raw)?;
        let ModelArchitecture::Qwen4Moe(tc) = cfg.architecture else {
            return Err(ModelError::UnsupportedArchitecture(
                "expected Qwen4Moe".into(),
            ));
        };
        assert_eq!(tc.hidden_size, 2560);
        assert_eq!(tc.num_attention_heads, 24);
        assert_eq!(tc.num_key_value_heads, 2);
        assert_eq!(tc.linear_num_key_heads, 16);
        assert_eq!(tc.linear_num_value_heads, 48);
        assert_eq!(tc.num_experts, 512);
        assert_eq!(tc.num_experts_per_tok, 10);
        assert_eq!(tc.ple_embed_dim, Some(2560));
        assert_eq!(tc.ple_layer_ids, vec![2]);
        assert_eq!(tc.ngram_vocab_size_base, 20_000_000);
        Ok(())
    }

    #[test]
    fn effective_bulk_bits_classifies_oqh_and_affine_tiers() -> Result<(), ModelError> {
        let tc = r#"{
            "hidden_size": 2048,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "max_position_embeddings": 32768,
            "vocab_size": 1000
        }"#;
        // oQh v2 checkpoint (e.g. Qwen4-OXIL-Lite) has 8-bit affine default for attention/GDN
        // while switch_mlp lives in `omlx_oqh`: must classify as compact (`None`), NOT 8-bit.
        let oqh_raw = format!(
            r#"{{"model_type":"qwen4_moe","quantization":{{"group_size":64,"bits":8,"mode":"affine"}},"omlx_oqh":{{"version":2,"tensors":{{"layers.0.mlp.switch_mlp.down_proj":{{"code":"t2p5"}}}}}},"text_config":{tc}}}"#
        );
        let oqh_cfg = ModelConfig::from_json_str("Qwen4-OXIL-Lite", &oqh_raw)?;
        assert_eq!(oqh_cfg.effective_bulk_bits(false), None);

        // Pure 6-bit MLX affine checkpoint classifies as Some(6).
        let affine6_raw = format!(
            r#"{{"model_type":"qwen4_moe","quantization":{{"group_size":64,"bits":6,"mode":"affine"}},"text_config":{tc}}}"#
        );
        let affine6_cfg = ModelConfig::from_json_str("Swift-Qwen4-6bit", &affine6_raw)?;
        assert_eq!(affine6_cfg.effective_bulk_bits(false), Some(6));

        // Unquantized BF16 classifies as Some(16), while .fitq classifies as None.
        let bf16_raw = format!(r#"{{"model_type":"qwen4_moe","text_config":{tc}}}"#);
        let bf16_cfg = ModelConfig::from_json_str("Qwen4-BF16", &bf16_raw)?;
        assert_eq!(bf16_cfg.effective_bulk_bits(false), Some(16));
        assert_eq!(bf16_cfg.effective_bulk_bits(true), None);
        Ok(())
    }
}
