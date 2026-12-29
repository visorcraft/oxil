//! Checkpoint key normalization for Inkling 2 (original, MLX-LM, MLX-VLM, and runtime layouts).

use std::collections::HashMap;

use crate::ModelError;
use crate::config::Inkling2LoopConfig;

/// Detected checkpoint tensor layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingLayout {
    /// Original `model.llm.*` / `model.visual.*` layout.
    Original,
    /// `model.language_model.*` (MLX-LM) layout.
    MlxLm,
    /// `language_model.*` (MLX-VLM) layout.
    MlxVlm,
    /// OMLX sanitized `model.layers.*` runtime layout.
    Runtime,
}

/// Canonical runtime key -> checkpoint tensor key map.
#[derive(Debug, Clone)]
pub struct NormalizedKeys {
    /// Layout detected from the checkpoint keys.
    pub layout: InklingLayout,
    map: HashMap<String, String>,
}

impl NormalizedKeys {
    /// Builds the canonical key map from all checkpoint keys.
    pub fn build(keys: &[String], _config: &Inkling2LoopConfig) -> Result<Self, ModelError> {
        let layout = detect_layout(keys)?;
        let mut map = HashMap::new();
        for key in keys {
            if let Some(canonical) = canonical_key(key, layout) {
                map.insert(canonical, key.clone());
            }
        }
        if map.is_empty() {
            return Err(ModelError::MissingWeight(
                "no recognized Inkling 2 text tensors".into(),
            ));
        }
        Ok(Self { layout, map })
    }

    /// Returns the checkpoint key for a canonical runtime key.
    #[must_use]
    pub fn get(&self, canonical: &str) -> Option<&str> {
        self.map.get(canonical).map(String::as_str)
    }

    /// Returns `true` when the canonical key exists.
    #[must_use]
    pub fn contains(&self, canonical: &str) -> bool {
        self.map.contains_key(canonical)
    }
}

fn detect_layout(keys: &[String]) -> Result<InklingLayout, ModelError> {
    if keys.iter().any(|k| k.starts_with("model.llm.")) {
        return Ok(InklingLayout::Original);
    }
    if keys.iter().any(|k| k.starts_with("language_model.")) {
        return Ok(InklingLayout::MlxVlm);
    }
    if keys.iter().any(|k| k.starts_with("model.language_model.")) {
        return Ok(InklingLayout::MlxLm);
    }
    if keys
        .iter()
        .any(|k| k.starts_with("model.layers.") || k.starts_with("model.embed."))
    {
        return Ok(InklingLayout::Runtime);
    }
    Err(ModelError::UnsupportedFormat(
        "unrecognized Inkling 2 checkpoint layout".into(),
    ))
}

fn canonical_key(key: &str, layout: InklingLayout) -> Option<String> {
    match layout {
        InklingLayout::MlxLm => map_mlx_lm(key),
        InklingLayout::MlxVlm => map_mlx_vlm(key),
        InklingLayout::Original => map_original(key),
        InklingLayout::Runtime => map_runtime(key),
    }
}

fn map_mlx_lm(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("model.language_model.layers.") {
        let (idx, tail) = rest.split_once('.')?;
        let prefix = format!("model.layers.{idx}.");
        return map_layer_tail(&prefix, tail, false);
    }
    if key.starts_with("lm_head.") {
        return Some(key.to_owned());
    }
    if let Some(tail) = key.strip_prefix("model.language_model.") {
        return match tail {
            "embed_tokens.weight" | "embed_tokens.scales" | "embed_tokens.biases" => {
                Some(format!("model.embed.{}", tail.rsplit('.').next()?))
            }
            "embed_norm.weight" | "norm.weight" | "final_input.query" => {
                Some(format!("model.{tail}"))
            }
            "message_input.query" => Some("model.message_queries".to_owned()),
            _ => None,
        };
    }
    None
}

fn map_mlx_vlm(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("language_model.model.layers.") {
        let (idx, tail) = rest.split_once('.')?;
        let prefix = format!("model.layers.{idx}.");
        return map_layer_tail(&prefix, tail, true);
    }
    if let Some(tail) = key.strip_prefix("language_model.lm_head.") {
        return Some(format!("lm_head.{tail}"));
    }
    if let Some(tail) = key.strip_prefix("language_model.model.") {
        return match tail {
            "embed_tokens.weight" | "embed_tokens.scales" | "embed_tokens.biases" => {
                Some(format!("model.embed.{}", tail.rsplit('.').next()?))
            }
            "embed_norm.weight" | "norm.weight" | "final_input.query" => {
                Some(format!("model.{tail}"))
            }
            "message_queries" => Some("model.message_queries".to_owned()),
            _ => None,
        };
    }
    None
}

fn map_original(key: &str) -> Option<String> {
    if key.starts_with("model.visual.") {
        return None;
    }
    if let Some(rest) = key.strip_prefix("model.llm.layers.") {
        let (idx, tail) = rest.split_once('.')?;
        let prefix = format!("model.layers.{idx}.");
        return map_layer_tail(&prefix, tail, true);
    }
    if let Some(tail) = key.strip_prefix("model.llm.") {
        if let Some(rest) = tail.strip_prefix("attn_res.attn_queries.") {
            let layer = rest.parse::<usize>().ok()? + 1;
            return Some(format!("model.layers.{layer}.attn_input.query"));
        }
        if let Some(rest) = tail.strip_prefix("attn_res.mlp_queries.") {
            let layer = rest.parse::<usize>().ok()?;
            return Some(format!("model.layers.{layer}.mlp_input.query"));
        }
        return match tail {
            "attn_res.output_query" => Some("model.final_input.query".to_owned()),
            "unembed.weight" | "unembed.scales" | "unembed.biases" => {
                Some(format!("lm_head.{}", tail.rsplit('.').next()?))
            }
            "embed.weight" | "embed.scales" | "embed.biases" => {
                Some(format!("model.embed.{}", tail.rsplit('.').next()?))
            }
            "embed_norm.weight" | "norm.weight" => Some(format!("model.{tail}")),
            "middle_cycle_cross_pass_queries" => Some("model.message_q_raw".to_owned()),
            "middle_cycle_cross_pass_kv_queries" => Some("model.message_kv_raw".to_owned()),
            _ => None,
        };
    }
    None
}

fn map_runtime(key: &str) -> Option<String> {
    if key.starts_with("lm_head.") {
        return Some(key.to_owned());
    }
    if let Some(tail) = key.strip_prefix("model.") {
        if matches!(
            tail,
            "embed.weight"
                | "embed.scales"
                | "embed.biases"
                | "embed_norm.weight"
                | "norm.weight"
                | "final_input.query"
        ) {
            return Some(format!("model.{tail}"));
        }
        if let Some(rest) = tail.strip_prefix("layers.") {
            let (idx, layer_tail) = rest.split_once('.')?;
            let prefix = format!("model.layers.{idx}.");
            return map_runtime_layer_tail(&prefix, layer_tail);
        }
    }
    None
}

fn map_runtime_layer_tail(prefix: &str, tail: &str) -> Option<String> {
    let mapped = match tail {
        "attn_conv" => "attn_conv".to_owned(),
        "mlp_conv" => "mlp_conv".to_owned(),
        "mlp.router_weight" => "mlp.gate.weight".to_owned(),
        "mlp.router_bias" => "mlp.gate.e_score_correction_bias".to_owned(),
        "attn.q_scale" => "attn.q_scale".to_owned(),
        "attn.r_scale" => "attn.r_scale".to_owned(),
        "attn.rel_proj" => "attn.rel_proj".to_owned(),
        "attn.k_conv" => "attn.k_conv".to_owned(),
        "attn.v_conv" => "attn.v_conv".to_owned(),
        "attn.k_static" => "attn.k_static".to_owned(),
        "attn.v_static" => "attn.v_static".to_owned(),
        "attn_input.query" => "attn_input.query".to_owned(),
        "mlp_input.query" => "mlp_input.query".to_owned(),
        "loop_message.query" => "loop_message.query".to_owned(),
        _ => {
            if let Some(rest) = tail.strip_prefix("attn.") {
                map_runtime_attn(rest)?
            } else if let Some(rest) = tail.strip_prefix("mlp.experts.w13.") {
                format!("mlp.experts.gate_up_proj.{rest}")
            } else {
                let rest = tail.strip_prefix("mlp.experts.w2.")?;
                format!("mlp.experts.down_proj.{rest}")
            }
        }
    };
    Some(format!("{prefix}{mapped}"))
}

fn map_runtime_attn(rest: &str) -> Option<String> {
    if let Some(suffix) = rest.strip_prefix("in_proj.") {
        return Some(format!("attn.in_proj.{suffix}"));
    }
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        if let Some(suffix) = rest.strip_prefix(&format!("{name}.")) {
            return Some(format!("attn.{name}.{suffix}"));
        }
    }
    None
}

fn map_layer_tail(prefix: &str, tail: &str, allow_vlm_names: bool) -> Option<String> {
    let mapped = match tail {
        "input_layernorm.weight" | "attn_norm.weight" => "input_layernorm.weight".to_owned(),
        "q_input_layernorm.weight" | "q_input_norm.weight" => "q_input_layernorm.weight".to_owned(),
        "k_input_layernorm.weight" | "k_input_norm.weight" => "k_input_layernorm.weight".to_owned(),
        "v_input_layernorm.weight" | "v_input_norm.weight" => "v_input_layernorm.weight".to_owned(),
        "post_attention_layernorm.weight" | "mlp_norm.weight" => {
            "post_attention_layernorm.weight".to_owned()
        }
        "attention_input.query" => "attn_input.query".to_owned(),
        "mlp_input.query" => "mlp_input.query".to_owned(),
        "post_attention_convolution.conv1d.weight"
        | "post_attention_convolution.conv.weight"
        | "attn_sconv.conv1d.weight"
        | "attn_sconv.conv.weight"
        | "attn_sconv.weight" => "attn_conv".to_owned(),
        "post_mlp_convolution.conv1d.weight"
        | "post_mlp_convolution.conv.weight"
        | "mlp_sconv.conv1d.weight"
        | "mlp_sconv.conv.weight"
        | "mlp_sconv.weight" => "mlp_conv".to_owned(),
        "mlp.gate.weight" | "mlp.gate_weight" => "mlp.gate.weight".to_owned(),
        "mlp.gate.e_score_correction_bias" | "mlp.e_score_correction_bias" => {
            "mlp.gate.e_score_correction_bias".to_owned()
        }
        _ => map_layer_tail_rest(tail, allow_vlm_names)?,
    };
    Some(format!("{prefix}{mapped}"))
}

fn map_layer_tail_rest(tail: &str, allow_vlm_names: bool) -> Option<String> {
    if let Some(rest) = tail.strip_prefix("self_attn.") {
        return map_self_attn(rest, allow_vlm_names);
    }
    if let Some(rest) = tail.strip_prefix("attn.") {
        return map_self_attn(rest, allow_vlm_names);
    }
    if let Some(rest) = tail.strip_prefix("mlp.experts.") {
        return map_experts(rest);
    }
    if let Some(rest) = tail.strip_prefix("mlp.switch_mlp.") {
        return map_switch_mlp(rest);
    }
    for (from, to) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")] {
        let legacy = format!("controllers.{from}.");
        if let Some(rest) = tail.strip_prefix(&legacy) {
            return map_controller_rest(to, rest);
        }
    }
    for name in ["q", "k", "v", "mlp"] {
        let legacy = format!("{name}_message_gate.");
        if let Some(rest) = tail.strip_prefix(&legacy) {
            return map_controller_rest(name, rest);
        }
    }
    if let Some(rest) = tail.strip_prefix("controllers.") {
        // Original layout may use `attn`, `k`, `v`, `mlp` keys.
        let (which, rest) = rest.split_once('.')?;
        let target = match which {
            "attn" => "q",
            "k" => "k",
            "v" => "v",
            "mlp" => "mlp",
            _ => return None,
        };
        return map_controller_rest(target, rest);
    }
    None
}

fn map_self_attn(rest: &str, allow_vlm_names: bool) -> Option<String> {
    let mapped = match rest {
        "q_l2_clip.scale" | "q_scale" => "attn.q_scale".to_owned(),
        "rel_l2_clip.scale" | "rel_scale" => "attn.r_scale".to_owned(),
        "rel_logits_proj.proj" | "rel_proj" => "attn.rel_proj".to_owned(),
        "k_sconv.conv1d.weight" | "k_sconv.conv.weight" | "k_sconv.weight" => {
            "attn.k_conv".to_owned()
        }
        "v_sconv.conv1d.weight" | "v_sconv.conv.weight" | "v_sconv.weight" => {
            "attn.v_conv".to_owned()
        }
        "k_sconv.static_weight" | "k_sconv.static_w" => "attn.k_static".to_owned(),
        "v_sconv.static_weight" | "v_sconv.static_w" => "attn.v_static".to_owned(),
        _ => {
            let names = [
                ("q_proj", "q_proj"),
                ("k_proj", "k_proj"),
                ("v_proj", "v_proj"),
                ("r_proj", "r_proj"),
                ("gate_proj", "gate_proj"),
                ("sink_proj", "sink_proj"),
                ("o_proj", "o_proj"),
                ("wq_du", "q_proj"),
                ("wk_dv", "k_proj"),
                ("wv_dv", "v_proj"),
                ("wr_du", "r_proj"),
                ("wo_ud", "o_proj"),
                ("gate_attn", "gate_proj"),
                ("attn_sink_proj", "sink_proj"),
            ];
            let mut out = None;
            for (src, dst) in names {
                if let Some(suffix) = rest.strip_prefix(&format!("{src}.")) {
                    out = Some(format!("attn.{dst}.{suffix}"));
                    break;
                }
            }
            if out.is_none() && allow_vlm_names {
                for (src, dst) in [("k_sconv", "k_conv_proj"), ("v_sconv", "v_conv_proj")] {
                    if let Some(suffix) = rest.strip_prefix(&format!("{src}.weight_proj.")) {
                        out = Some(format!("attn.{dst}.{suffix}"));
                        break;
                    }
                    if rest == format!("{src}.weight_proj") {
                        out = Some(format!("attn.{dst}.weight"));
                        break;
                    }
                }
            }
            if let Some(suffix) = rest.strip_prefix("k_sconv.weight_proj.") {
                out = Some(format!("attn.k_conv_proj.{suffix}"));
            }
            if let Some(suffix) = rest.strip_prefix("v_sconv.weight_proj.") {
                out = Some(format!("attn.v_conv_proj.{suffix}"));
            }
            out?
        }
    };
    Some(mapped)
}

fn map_experts(rest: &str) -> Option<String> {
    for (src, dst) in [
        ("gate_up_proj.", "gate_up_proj."),
        ("down_proj.", "down_proj."),
        ("gate_proj.", "gate_proj."),
        ("up_proj.", "up_proj."),
    ] {
        if let Some(suffix) = rest.strip_prefix(src) {
            return Some(format!("mlp.experts.{dst}{suffix}"));
        }
    }
    if rest.starts_with("w13_") {
        return map_original_expert(rest, "w13", "gate_up_proj");
    }
    if rest.starts_with("w2_") {
        return map_original_expert(rest, "w2", "down_proj");
    }
    None
}

fn map_original_expert(rest: &str, which: &str, target: &str) -> Option<String> {
    let suffix = match rest.strip_prefix(&format!("{which}_"))? {
        "weight" => "weight",
        "weight_scale" => "scales",
        "weight_amax" => "amax",
        "weight_outer_scale_denominator" => "denom",
        _ => return None,
    };
    Some(format!("mlp.experts.{target}.{suffix}"))
}

fn map_switch_mlp(rest: &str) -> Option<String> {
    let (which, suffix) = rest.split_once('.')?;
    let dst = match which {
        "gate_proj" => "gate_proj",
        "up_proj" => "up_proj",
        "down_proj" => "down_proj",
        "gate_up_proj" => "gate_up_proj",
        _ => return None,
    };
    Some(format!("mlp.experts.{dst}.{suffix}"))
}

fn map_controller_rest(which: &str, rest: &str) -> Option<String> {
    let part = match rest {
        "down_weight" | "down_proj.weight" => "down_proj.weight",
        "gain_weight" | "message_gate_proj.weight" => "message_gate_proj.weight",
        "forget_weight" | "forget_gate_proj.weight" => "forget_gate_proj.weight",
        _ => return None,
    };
    Some(format!("{which}_message_gate.{part}"))
}
