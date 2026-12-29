//! GGUF v2/v3 metadata parser and embedded tokenizer loader for `Qwen 4` (`qwen4exp`) and
//! `Qwen3.8-Flash-Next` checkpoints (including Unsloth `UD-Q4_K_XL` / `IQ3_S` multi-shard sets).

use std::collections::HashMap;
use std::path::Path;

use crate::ModelError;
use crate::config::{
    LayerKind, ModelArchitecture, ModelConfig, QuantizationMap, Qwen4MoeTextConfig, RopeParameters,
};
use crate::gguf::{GgufCatalog, GgufFile, GgufValue, is_gguf_checkpoint, resolve_gguf_shards};
use crate::tokenizer::Qwen4Tokenizer;
use crate::tokenizer_hf::{PretokenizerKind, build_gpt2_unicode_to_byte, decode_gpt2_byte_level};
use crate::vision_config::VisionSpecialTokens;

/// Extra `qwen4exp` GGUF metadata needed during weight loading beyond [`Qwen4MoeTextConfig`].
#[derive(Debug, Clone)]
pub struct Qwen4GgufMeta {
    /// Number of MTP (`nextn`) layers bundled at indices `n_layer .. n_layer + n_layer_nextn`.
    pub n_layer_nextn: usize,
    /// Hyper-connection low-rank bottleneck dimension (`hyper_connection.low_rank`).
    pub hc_low_rank: usize,
    /// Per-head PLE embedding dimension (`embedding_length_per_layer_input`).
    pub ple_head_dim: usize,
    /// PLE n-gram hash multipliers (`ple.layer_multipliers`).
    pub ple_layer_multipliers: Vec<i64>,
    /// PLE per-head row offsets (`ple.head_offsets`).
    pub ple_head_offsets: Vec<i64>,
    /// PLE per-head prime vocab sizes (`ple.head_vocab_sizes`).
    pub ple_head_vocab_sizes: Vec<i64>,
}

/// Returns `true` when `path` is a `.gguf` file or folder whose `general.architecture` is `qwen4exp`.
#[must_use]
pub fn is_qwen4_gguf(path: &Path) -> bool {
    if !is_gguf_checkpoint(path) {
        return false;
    }
    let Ok(shards) = resolve_gguf_shards(path) else {
        return false;
    };
    let Some(first) = shards.first() else {
        return false;
    };
    let Ok(gf) = GgufFile::open(first) else {
        return false;
    };
    gf.metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .is_some_and(is_qwen4_gguf_arch)
}

/// Returns `true` for GGUF architecture strings belonging to the `Qwen 4` / `Qwen3.8-Flash-Next` family.
#[must_use]
pub fn is_qwen4_gguf_arch(arch: &str) -> bool {
    matches!(arch, "qwen4exp" | "qwen4" | "qwen4_moe")
}

fn meta_usize(gf: &GgufFile, key: &str) -> Option<usize> {
    gf.metadata
        .get(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn meta_f32(gf: &GgufFile, key: &str) -> Option<f32> {
    gf.metadata.get(key).and_then(GgufValue::as_f32)
}

fn meta_u64_vec(gf: &GgufFile, key: &str) -> Result<Option<Vec<u64>>, ModelError> {
    let Some(val) = gf.metadata.get(key) else {
        return Ok(None);
    };
    match val {
        GgufValue::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let v = item.as_u64().ok_or_else(|| {
                    ModelError::InvalidShape(format!("GGUF array '{key}' contains non-integer"))
                })?;
                out.push(v);
            }
            Ok(Some(out))
        }
        other => {
            let v = other.as_u64().ok_or_else(|| {
                ModelError::InvalidShape(format!("GGUF key '{key}' is not integer/array"))
            })?;
            Ok(Some(vec![v]))
        }
    }
}

fn meta_i64_vec(gf: &GgufFile, key: &str) -> Result<Option<Vec<i64>>, ModelError> {
    let Some(val) = gf.metadata.get(key) else {
        return Ok(None);
    };
    let GgufValue::Array(arr) = val else {
        return Err(ModelError::InvalidShape(format!(
            "GGUF key '{key}' must be an integer array"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = match item {
            GgufValue::I64(x) => *x,
            GgufValue::I32(x) => i64::from(*x),
            GgufValue::U64(x) => i64::try_from(*x).unwrap_or(i64::MAX),
            GgufValue::U32(x) => i64::from(*x),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF array '{key}' contains non-integer"
                )));
            }
        };
        out.push(v);
    }
    Ok(Some(out))
}

fn meta_bool_vec(gf: &GgufFile, key: &str) -> Option<Vec<bool>> {
    match gf.metadata.get(key)? {
        GgufValue::Array(arr) => arr
            .iter()
            .map(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                other => other.as_u64().map(|n| n != 0),
            })
            .collect(),
        GgufValue::Bool(b) => Some(vec![*b]),
        other => other.as_u64().map(|n| vec![n != 0]),
    }
}

/// Parses `ModelConfig` + [`Qwen4GgufMeta`] from a `qwen4exp` GGUF checkpoint.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn parse_qwen4_gguf_config(
    catalog: &GgufCatalog,
    path: &Path,
) -> Result<(ModelConfig, Qwen4GgufMeta), ModelError> {
    let gf = catalog.primary();
    let arch = catalog
        .architecture()
        .ok_or_else(|| ModelError::MissingWeight("general.architecture".to_owned()))?
        .to_owned();
    if !is_qwen4_gguf_arch(&arch) {
        return Err(ModelError::UnsupportedArchitecture(arch));
    }
    let k = |suffix: &str| format!("{arch}.{suffix}");

    let n_layer_all = meta_usize(gf, &k("block_count"))
        .ok_or_else(|| ModelError::MissingWeight(k("block_count")))?;
    let n_layer_nextn = meta_usize(gf, &k("nextn_predict_layers")).unwrap_or(0);
    if n_layer_nextn >= n_layer_all {
        return Err(ModelError::InvalidShape(format!(
            "GGUF block_count={n_layer_all} <= nextn_predict_layers={n_layer_nextn}"
        )));
    }
    let num_hidden_layers = n_layer_all - n_layer_nextn;
    let hidden_size = meta_usize(gf, &k("embedding_length"))
        .ok_or_else(|| ModelError::MissingWeight(k("embedding_length")))?;
    let num_attention_heads = meta_usize(gf, &k("attention.head_count"))
        .ok_or_else(|| ModelError::MissingWeight(k("attention.head_count")))?;
    let num_key_value_heads =
        meta_usize(gf, &k("attention.head_count_kv")).unwrap_or(num_attention_heads);
    let head_dim = meta_usize(gf, &k("attention.key_length"))
        .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
    let rms_norm_eps = meta_f32(gf, &k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let rope_theta = meta_f32(gf, &k("rope.freq_base")).unwrap_or(10_000_000.0);

    let rope_sections = meta_u64_vec(gf, &k("rope.dimension_sections"))?.unwrap_or_default();
    let mrope_section = if rope_sections.len() >= 3 {
        [
            usize::try_from(rope_sections[0]).unwrap_or(11),
            usize::try_from(rope_sections[1]).unwrap_or(11),
            usize::try_from(rope_sections[2]).unwrap_or(10),
        ]
    } else {
        [11, 11, 10]
    };
    let rope_dim_count = meta_usize(gf, &k("rope.dimension_count")).unwrap_or_else(|| {
        let sum: usize = mrope_section.iter().sum();
        if sum > 0 { sum * 2 } else { 64 }
    });
    let partial_rotary_factor = if head_dim > 0 {
        (rope_dim_count as f32) / (head_dim as f32)
    } else {
        0.25
    };

    let num_experts = meta_usize(gf, &k("expert_count")).unwrap_or(0);
    let num_experts_per_tok = meta_usize(gf, &k("expert_used_count")).unwrap_or(8);
    let hc_count = meta_usize(gf, &k("hyper_connection.count")).unwrap_or(4);
    let hc_low_rank = meta_usize(gf, &k("hyper_connection.low_rank")).unwrap_or(256);

    let linear_conv_kernel_dim = meta_usize(gf, &k("ssm.conv_kernel")).unwrap_or(4);
    let linear_head_dim = meta_usize(gf, &k("ssm.state_size")).unwrap_or(128);
    let linear_num_value_heads = meta_usize(gf, &k("ssm.time_step_rank")).unwrap_or(32);
    let linear_num_key_heads = meta_usize(gf, &k("ssm.group_count")).unwrap_or(16);

    let indexer_n_heads = meta_usize(gf, &k("attention.indexer.head_count")).unwrap_or(4);
    let indexer_head_dim = meta_usize(gf, &k("attention.indexer.key_length")).unwrap_or(128);
    let indexer_budget = meta_usize(gf, &k("attention.indexer.top_k")).unwrap_or(2048);
    let compress_ratios = meta_u64_vec(gf, &k("attention.compress_ratios"))?.unwrap_or_default();
    let indexer_compress_ratio = compress_ratios
        .iter()
        .copied()
        .find(|&r| r > 0)
        .and_then(|r| usize::try_from(r).ok())
        .unwrap_or(4);

    let layer_types = if let Some(recr) = meta_bool_vec(gf, &k("attention.recurrent_layers")) {
        (0..num_hidden_layers)
            .map(|i| {
                if recr.get(i).copied().unwrap_or(false) {
                    LayerKind::LinearAttention
                } else {
                    LayerKind::FullAttention
                }
            })
            .collect()
    } else {
        let interval = meta_usize(gf, &k("full_attention_interval"))
            .unwrap_or(4)
            .max(1);
        (0..num_hidden_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(interval) {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect()
    };

    // PLE: GGUF `qwen4exp.ple.layers` is 0-indexed, whereas OXIL `ple_layer_ids` is 1-indexed!
    let ple_layers_0 = meta_u64_vec(gf, &k("ple.layers"))?.unwrap_or_default();
    let ple_layer_ids: Vec<usize> = ple_layers_0
        .iter()
        .filter_map(|&idx0| usize::try_from(idx0).ok().map(|i| i + 1))
        .filter(|&id1| id1 <= num_hidden_layers)
        .collect();
    let ngram_size = meta_usize(gf, &k("ple.ngram_size")).unwrap_or(3);
    let heads_per_ngram = meta_usize(gf, &k("ple.heads_per_ngram")).unwrap_or(8);
    let ple_conv_kernel_size = meta_usize(gf, &k("ple.conv_kernel")).unwrap_or(4);
    let ple_head_dim = meta_usize(gf, &k("embedding_length_per_layer_input")).unwrap_or(128);
    let ple_n_heads = ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram);
    let ple_embed_dim = (!ple_layer_ids.is_empty()).then_some(ple_n_heads * ple_head_dim);
    let ple_layer_multipliers = meta_i64_vec(gf, &k("ple.layer_multipliers"))?.unwrap_or_default();
    let ple_head_offsets = meta_i64_vec(gf, &k("ple.head_offsets"))?.unwrap_or_default();
    let ple_head_vocab_sizes = meta_i64_vec(gf, &k("ple.head_vocab_sizes"))?.unwrap_or_default();

    let eos_id = meta_usize(gf, &k("ple.eos_token_id"))
        .or_else(|| meta_usize(gf, "tokenizer.ggml.eos_token_id"));
    let eos_token_id = eos_id.map(|id| serde_json::Value::from(id as u64));

    let vocab_size = catalog
        .get("token_embd.weight")
        .and_then(|loc| loc.info.row_major_shape().first().copied())
        .or_else(|| meta_usize(gf, &k("vocab_size")))
        .ok_or_else(|| ModelError::MissingWeight("token_embd.weight".to_owned()))?;
    let max_position_embeddings = meta_usize(gf, &k("context_length")).unwrap_or(262_144);

    let model_id = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("qwen4-gguf")
        .to_owned();

    let text_cfg = Qwen4MoeTextConfig {
        hidden_size,
        num_hidden_layers,
        layer_types,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        partial_rotary_factor,
        rope_parameters: RopeParameters {
            rope_theta,
            partial_rotary_factor,
            mrope_section,
        },
        rms_norm_eps,
        num_experts,
        num_experts_per_tok,
        norm_topk_prob: true,
        hc_count,
        indexer_budget,
        indexer_n_heads,
        indexer_head_dim,
        indexer_compress_ratio,
        max_position_embeddings,
        ple_layer_ids,
        ple_embed_dim,
        ple_conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        split_ngram_parts: 1,
        ngram_vocab_size_base: 0,
        seed: 42,
        eos_token_id,
        output_gate_type: "sigmoid".to_owned(),
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim: linear_head_dim,
        linear_value_head_dim: linear_head_dim,
        linear_conv_kernel_dim,
        vocab_size,
    };

    let model_cfg = ModelConfig {
        model_id,
        architecture: ModelArchitecture::Qwen4Moe(Box::new(text_cfg)),
        quantization: QuantizationMap::default(),
        oqh: None,
        vision: None,
        vision_tokens: VisionSpecialTokens::default(),
    };
    let meta = Qwen4GgufMeta {
        n_layer_nextn,
        hc_low_rank,
        ple_head_dim,
        ple_layer_multipliers,
        ple_head_offsets,
        ple_head_vocab_sizes,
    };
    Ok((model_cfg, meta))
}

/// Builds a [`Qwen4Tokenizer`] directly from embedded `tokenizer.ggml.*` GGUF metadata.
pub fn load_qwen4_gguf_tokenizer(path: &Path) -> Result<Qwen4Tokenizer, ModelError> {
    let catalog = GgufCatalog::open(path)?;
    let gf = catalog.primary();
    let tokens = gf
        .get_string_array("tokenizer.ggml.tokens")?
        .ok_or_else(|| ModelError::MissingWeight("tokenizer.ggml.tokens".to_owned()))?;
    let token_types = gf.get_i32_array("tokenizer.ggml.token_type")?;
    let u2b = build_gpt2_unicode_to_byte();

    let vocab_len = tokens.len();
    let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_len);
    let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(vocab_len);
    let mut specials: Vec<(String, u32)> = Vec::new();
    let mut num_base_tokens = 0usize;

    for (idx, sym) in tokens.into_iter().enumerate() {
        let id = u32::try_from(idx)
            .map_err(|_| ModelError::InvalidShape("GGUF token id overflows u32".into()))?;
        let ty = token_types
            .as_ref()
            .and_then(|v| v.get(idx).copied())
            .unwrap_or(1);
        let is_special = matches!(ty, 2..=5)
            || (sym.starts_with("<|") && sym.ends_with("|>"))
            || matches!(
                sym.as_str(),
                "<think>"
                    | "</think>"
                    | "<tool_call>"
                    | "</tool_call>"
                    | "<tool_response>"
                    | "</tool_response>"
            );
        if is_special {
            decoder.push(sym.as_bytes().to_vec());
            specials.push((sym, id));
            continue;
        }
        num_base_tokens = idx + 1;
        let bytes = decode_gpt2_byte_level(&sym, &u2b).unwrap_or_else(|_| sym.into_bytes());
        decoder.push(bytes.clone());
        encoder.entry(bytes).or_insert(id);
    }

    let mut eos_ids = Vec::new();
    if let Some(eos) = gf
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        eos_ids.push(eos);
    }
    for (sym, id) in &specials {
        if matches!(sym.as_str(), "<|im_end|>" | "<|endoftext|>") && !eos_ids.contains(id) {
            eos_ids.push(*id);
        }
    }

    Ok(Qwen4Tokenizer::from_raw_parts(
        encoder,
        decoder,
        num_base_tokens,
        specials,
        PretokenizerKind::Qwen4,
        &eos_ids,
    ))
}
