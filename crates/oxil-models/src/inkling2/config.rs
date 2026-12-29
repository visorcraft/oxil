//! Inkling 2 (`inkling2` / `inkling2_loop`) configuration and schedule helpers.

use serde::Deserialize;

/// Loop-core schedule for Inkling 2 Mini (`inkling2_loop`).
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2LoopCoreConfig {
    /// First core layer index (must align with an attention-residual block).
    pub core_start: usize,
    /// Exclusive end core layer index.
    pub core_end: usize,
    /// Number of passes over the core layers.
    pub num_passes: usize,
    /// Rank of the per-sublayer message gate controllers.
    pub gate_rank: usize,
    /// Variable-loop scheduling is unsupported by this backend.
    #[serde(default)]
    pub is_varloop: bool,
}

/// Text backbone configuration for Inkling 2 (`inkling2_loop` Mini and `inkling2` Small).
#[derive(Debug, Clone, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Inkling2LoopConfig {
    /// Text `model_type` from `text_config` (e.g. `inkling2_loop_text` or `inkling2_text`).
    #[serde(default = "default_inkling_text_type")]
    pub model_type: String,
    /// Hidden representation width.
    pub hidden_size: usize,
    /// Number of distinct decoder layers.
    pub num_hidden_layers: usize,
    /// Padded vocabulary size (`lm_head` rows).
    pub vocab_size: usize,
    /// Unpadded vocabulary size after the final logit slice.
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    /// `RMSNorm` epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Maximum supported context length.
    #[serde(
        default = "default_inkling_max_pos",
        alias = "model_max_length",
        alias = "max_position_embeddings"
    )]
    pub max_position_embeddings: usize,
    /// Query head count on full-attention layers.
    pub num_attention_heads: usize,
    /// KV head count on full-attention layers.
    pub num_key_value_heads: usize,
    /// Head dimension on full-attention layers.
    pub head_dim: usize,
    /// Query head count on sliding-window layers.
    pub swa_num_attention_heads: usize,
    /// KV head count on sliding-window layers.
    pub swa_num_key_value_heads: usize,
    /// Head dimension on sliding-window layers.
    pub swa_head_dim: usize,
    /// Sliding attention window size.
    pub sliding_window_size: usize,
    /// Explicit sliding layer indices (`local_layer_ids`).
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    /// Optional per-layer attention kind list (`hybrid_sliding` / full).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Relative-position feature dimension.
    pub d_rel: usize,
    /// Relative-position bias extent (maximum backward distance).
    pub rel_extent: usize,
    /// Log-scaling position floor (`None` disables full-layer log scaling).
    #[serde(default)]
    pub log_scaling_n_floor: Option<usize>,
    /// Log-scaling coefficient.
    #[serde(default = "default_inkling_log_alpha")]
    pub log_scaling_alpha: f32,
    /// Depthwise short-convolution kernel size (four taps on Mini/Small).
    #[serde(default = "default_conv_kernel", alias = "conv_kernel_size")]
    pub sconv_kernel_size: usize,
    /// Routed expert intermediate width.
    #[serde(alias = "moe_intermediate_size")]
    pub intermediate_size: usize,
    /// Number of routed experts.
    pub n_routed_experts: usize,
    /// Routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Shared experts (unsupported; must be zero).
    #[serde(default)]
    pub n_shared_experts: usize,
    /// Router weight scale applied after top-k normalization.
    pub route_scale: f32,
    /// Query/key L2 clip threshold.
    pub qk_l2_clip_threshold: f32,
    /// Relative-state L2 clip threshold.
    pub rel_l2_clip_threshold: f32,
    /// Attention-residual block size.
    pub n_layers_per_attn_res_block: usize,
    /// Whether attention residuals mix normalized values.
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    /// Whether attention values use weightless RMS normalization.
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    /// Gate softcap in routed-expert SwiGLU.
    pub mlp_gate_softcap: f32,
    /// Up softcap in routed-expert SwiGLU.
    pub mlp_up_softcap: f32,
    /// Final logit softcap (`tanh(x / cap) * cap`).
    pub final_logit_softcapping: f32,
    /// Optional query/out projection biases (unsupported when true).
    #[serde(default)]
    pub q_bias: bool,
    /// Optional output projection bias (unsupported when true).
    #[serde(default)]
    pub o_bias: bool,
    /// Loop-core schedule (`Some` on Inkling 2 Mini; `None` on non-looped Inkling 2 Small).
    #[serde(default)]
    pub loop_config: Option<Inkling2LoopCoreConfig>,
    /// Optional flat loop-pass alias (`loop_num_passes`).
    #[serde(default, rename = "loop_num_passes")]
    pub loop_num_passes: Option<usize>,
}

fn default_inkling_text_type() -> String {
    "inkling2_loop_text".to_owned()
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_true() -> bool {
    true
}

fn default_conv_kernel() -> usize {
    4
}

fn default_inkling_max_pos() -> usize {
    1_048_576
}

fn default_inkling_log_alpha() -> f32 {
    0.1
}

impl Inkling2LoopConfig {
    /// Validates structural invariants of the parsed checkpoint configuration.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.swa_num_attention_heads == 0
            || self.swa_num_key_value_heads == 0
            || self.swa_head_dim == 0
            || self.sliding_window_size == 0
            || self.d_rel == 0
            || self.rel_extent == 0
            || self.sconv_kernel_size == 0
            || self.intermediate_size == 0
            || self.n_routed_experts == 0
            || self.n_layers_per_attn_res_block == 0
        {
            return Err("Inkling 2 dimensions must be positive".into());
        }
        if self.q_bias || self.o_bias {
            return Err("Inkling 2 query/output projection biases are unsupported".into());
        }
        if !self.attn_res_normalize_values || !self.use_value_norm_no_gamma {
            return Err(
                "Inkling 2 requires attn_res_normalize_values and use_value_norm_no_gamma".into(),
            );
        }
        if self.log_scaling_n_floor == Some(0) {
            return Err("Inkling 2 log_scaling_n_floor must be positive".into());
        }
        if self.n_shared_experts != 0 {
            return Err("Inkling 2 shared experts are unsupported".into());
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
            || !self
                .swa_num_attention_heads
                .is_multiple_of(self.swa_num_key_value_heads)
        {
            return Err("Inkling 2 query heads must be a multiple of KV heads".into());
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
            return Err("Inkling 2 num_experts_per_tok out of range".into());
        }
        if let Some(unpadded) = self.unpadded_vocab_size
            && unpadded > self.vocab_size
        {
            return Err("Inkling 2 unpadded_vocab_size exceeds vocab_size".into());
        }
        if let Some(local) = &self.local_layer_ids {
            let mut seen = vec![false; self.num_hidden_layers];
            for &idx in local {
                if idx >= self.num_hidden_layers || seen[idx] {
                    return Err("Inkling 2 local_layer_ids out of range or duplicated".into());
                }
                seen[idx] = true;
            }
        }
        if let Some(types) = &self.layer_types
            && types.len() != self.num_hidden_layers
        {
            return Err("Inkling 2 layer_types length must match num_hidden_layers".into());
        }
        if let Some(loop_cfg) = &self.loop_config {
            let block = self.n_layers_per_attn_res_block;
            if loop_cfg.core_start == 0
                || loop_cfg.core_start >= loop_cfg.core_end
                || loop_cfg.core_end > self.num_hidden_layers
                || !loop_cfg.core_start.is_multiple_of(block)
                || !loop_cfg.core_end.is_multiple_of(block)
                || loop_cfg.num_passes == 0
                || loop_cfg.gate_rank == 0
                || loop_cfg.is_varloop
            {
                return Err("unsupported Inkling 2 loop_config".into());
            }
            if let Some(flat) = self.loop_num_passes
                && flat != loop_cfg.num_passes
            {
                return Err(
                    "Inkling 2 loop_num_passes disagrees with loop_config.num_passes".into(),
                );
            }
        } else if self.loop_num_passes.is_some_and(|p| p != 1) {
            return Err("Inkling 2 loop_num_passes requires loop_config".into());
        }
        Ok(())
    }

    /// Returns `true` when `index` uses sliding-window attention.
    #[must_use]
    pub fn layer_is_sliding(&self, index: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types.get(index).is_some_and(|t| t == "hybrid_sliding");
        }
        if let Some(local) = &self.local_layer_ids {
            return local.contains(&index);
        }
        !(index + 1).is_multiple_of(6)
    }

    /// Execution schedule of layer visits (`(layer_index, loop_pass)`).
    #[must_use]
    pub fn layer_schedule(&self) -> Vec<(usize, usize)> {
        let Some(loop_cfg) = &self.loop_config else {
            return (0..self.num_hidden_layers).map(|i| (i, 0)).collect();
        };
        let mut out = Vec::new();
        for i in 0..loop_cfg.core_start {
            out.push((i, 0));
        }
        for pass in 0..loop_cfg.num_passes {
            for i in loop_cfg.core_start..loop_cfg.core_end {
                out.push((i, pass));
            }
        }
        for i in loop_cfg.core_end..self.num_hidden_layers {
            out.push((i, 0));
        }
        out
    }

    /// Number of layer visits including loop repeats.
    #[must_use]
    pub fn num_visits(&self) -> usize {
        self.layer_schedule().len()
    }

    /// Unpadded vocabulary size used for the final logit slice.
    #[must_use]
    pub fn output_vocab_size(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Architecture identifier reported on `/health` and `/v1/models`.
    #[must_use]
    pub const fn architecture_name(&self) -> &'static str {
        if self.loop_config.is_some() {
            "inkling2_loop"
        } else {
            "inkling2"
        }
    }

    /// Returns `true` when this configuration matches Inkling 2 Mini dimensions.
    #[must_use]
    pub fn is_mini(&self) -> bool {
        let Some(loop_cfg) = &self.loop_config else {
            return false;
        };
        self.hidden_size == 2304
            && self.num_hidden_layers == 24
            && self.vocab_size == 201_024
            && self.output_vocab_size() == 200_058
            && self.num_attention_heads == 24
            && self.num_key_value_heads == 8
            && self.head_dim == 128
            && self.swa_num_attention_heads == 24
            && self.swa_num_key_value_heads == 8
            && self.swa_head_dim == 128
            && self.sliding_window_size == 1024
            && self.d_rel == 16
            && self.rel_extent == 1024
            && self.log_scaling_n_floor == Some(8192)
            && self.sconv_kernel_size == 4
            && self.intermediate_size == 1152
            && self.n_routed_experts == 128
            && self.num_experts_per_tok == 8
            && self.n_layers_per_attn_res_block == 6
            && loop_cfg.core_start == 6
            && loop_cfg.core_end == 18
            && loop_cfg.num_passes == 3
            && loop_cfg.gate_rank == 64
    }

    /// Returns `true` when this configuration matches Inkling 2 Small (594B) dimensions.
    #[must_use]
    pub fn is_small(&self) -> bool {
        self.loop_config.is_none()
            && self.hidden_size == 4608
            && self.num_hidden_layers == 48
            && self.vocab_size == 201_024
            && self.output_vocab_size() == 200_058
            && self.num_attention_heads == 48
            && self.num_key_value_heads == 8
            && self.head_dim == 128
            && self.swa_num_attention_heads == 48
            && self.swa_num_key_value_heads == 8
            && self.swa_head_dim == 128
            && self.sliding_window_size == 1024
            && self.d_rel == 16
            && self.rel_extent == 1024
            && self.sconv_kernel_size == 4
            && self.intermediate_size == 2304
            && self.n_routed_experts == 384
            && self.num_experts_per_tok == 8
            && self.n_layers_per_attn_res_block == 6
    }
}
