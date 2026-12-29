//! Inkling 2 text model execution and loop-pass scheduling.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;

use oxil_backend::{CompiledFn, ComputeBackend, DecodeRunner, MlxBackend, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{Inkling2LoopConfig, ModelArchitecture, ModelConfig};

use super::attention::attention_forward;
use super::cache::{Inkling2Cache, Inkling2VisitCache};
use super::loader::load_weights;
use super::weights::{
    Inkling2LayerWeights, Inkling2Weights, attn_res_mix_unit, attn_res_mix_unit_norm, f32_ref,
    mix_message_normed, mix_message_normed_decode, moe_forward, moe_routes_decode, scalar_like,
    short_conv, unit_rms,
};

/// Loaded Inkling 2 text model with its single-stream cache state factory.
pub struct Inkling2Model {
    pub(super) backend: MlxBackend,
    pub(super) config: Inkling2LoopConfig,
    pub(super) weights: Inkling2Weights,
    pub(super) f32_ref: Tensor,
    pub(super) compiled_pre: RefCell<HashMap<(usize, bool, usize, bool), CompiledFn>>,
    pub(super) compiled_post: RefCell<HashMap<(usize, bool, usize, bool), CompiledFn>>,
    pub(super) decode_runner: RefCell<Option<DecodeRunner>>,
    pub(super) decode_message_visits: RefCell<Vec<usize>>,
    pub(super) decode_runner_direct: Cell<bool>,
    pub(super) decode_runner_failed: Cell<bool>,
}

pub(super) fn slice_query_part(
    backend: &MlxBackend,
    mixed: &Tensor,
    index: usize,
    length: usize,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let l_i = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let h_i = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let idx_i =
        i32::try_from(index).map_err(|_| ModelError::InvalidShape("Q index overflow".into()))?;
    let part = backend.slice(mixed, &[0, 0, idx_i, 0], &[1, l_i, idx_i + 1, h_i])?;
    Ok(backend.squeeze(&part, 2)?)
}

pub(super) fn slice_message_part(
    backend: &MlxBackend,
    messages: &Tensor,
    index: usize,
    length: usize,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    slice_query_part(backend, messages, index, length, hidden)
}

pub(super) fn slice_stacked_part(
    backend: &MlxBackend,
    stacked: &Tensor,
    index: usize,
    length: usize,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let i = i32::try_from(index).map_err(|_| ModelError::InvalidShape("part overflow".into()))?;
    let l = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let h = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let part = backend.slice(stacked, &[i, 0, 0, 0], &[i + 1, 1, l, h])?;
    Ok(backend.squeeze(&part, 0)?)
}

pub(super) fn apply_norm(
    backend: &MlxBackend,
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    dtype_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let normed = backend.rms_norm(x, weight, eps)?;
    Ok(backend.cast_like(&normed, dtype_ref)?)
}

impl Inkling2Model {
    /// Loads an Inkling 2 checkpoint directory (text-only).
    pub fn load(model_dir: &Path) -> Result<Self, ModelError> {
        let cfg = ModelConfig::from_dir(model_dir)?;
        let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
            return Err(ModelError::UnsupportedArchitecture(
                "expected inkling2_loop".into(),
            ));
        };
        let backend = MlxBackend::new()?;
        let weights = load_weights(&backend, model_dir, &text, &cfg.quantization)?;
        let f32_ref = f32_ref(&backend)?;
        Ok(Self {
            backend,
            config: *text,
            weights,
            f32_ref,
            compiled_pre: RefCell::new(HashMap::new()),
            compiled_post: RefCell::new(HashMap::new()),
            decode_runner: RefCell::new(None),
            decode_message_visits: RefCell::new(Vec::new()),
            decode_runner_direct: Cell::new(false),
            decode_runner_failed: Cell::new(false),
        })
    }

    /// Constructs a model from pre-built backend, config, and weights (synthetic tests).
    #[cfg(test)]
    pub(crate) fn from_parts(
        backend: MlxBackend,
        config: Inkling2LoopConfig,
        weights: Inkling2Weights,
    ) -> Result<Self, ModelError> {
        let f32_ref = f32_ref(&backend)?;
        Ok(Self {
            backend,
            config,
            weights,
            f32_ref,
            compiled_pre: RefCell::new(HashMap::new()),
            compiled_post: RefCell::new(HashMap::new()),
            decode_runner: RefCell::new(None),
            decode_message_visits: RefCell::new(Vec::new()),
            decode_runner_direct: Cell::new(false),
            decode_runner_failed: Cell::new(false),
        })
    }

    /// Forces the eager fallback path (disabling `DecodeRunner`) for parity tests.
    #[cfg(test)]
    pub(crate) fn set_decode_runner_disabled(&self, disabled: bool) {
        self.decode_runner_failed.set(disabled);
    }

    /// Parsed Inkling configuration.
    #[must_use]
    pub const fn config(&self) -> &Inkling2LoopConfig {
        &self.config
    }

    /// Access to the loaded weights (primarily for tests/introspection).
    #[must_use]
    pub const fn weights(&self) -> &Inkling2Weights {
        &self.weights
    }

    /// Access to the underlying backend.
    #[must_use]
    pub const fn backend(&self) -> &MlxBackend {
        &self.backend
    }

    /// Allocates a fresh single-stream cache.
    pub fn new_cache(&self) -> Result<Inkling2Cache, ModelError> {
        Inkling2Cache::new(&self.backend, &self.config)
    }

    /// Runs one layer visit and updates its cache state.
    #[allow(clippy::too_many_arguments)]
    fn layer_forward(
        &self,
        layer: &Inkling2LayerWeights,
        h: &Tensor,
        blocks: &mut Vec<Tensor>,
        cache: &mut Inkling2VisitCache,
        pos: usize,
        messages: Option<&Tensor>,
    ) -> Result<Tensor, ModelError> {
        let backend = &self.backend;
        let cfg = &self.config;
        let shape = h.shape();
        let (length, hidden) = match shape.as_slice() {
            [1, l, h] => (*l, *h),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "Inkling layer expects [1, L, H], got {shape:?}"
                )));
            }
        };
        let h_n = if layer.is_block_boundary {
            let h_f = backend.cast_f32(h)?;
            Some(unit_rms(backend, &h_f, 1e-6)?)
        } else {
            None
        };
        let pre_normed_q = if messages.is_none() && layer.is_sliding && layer.index != 0 {
            if let (Some(query), Some(norm)) =
                (layer.attn_input_query.as_ref(), layer.input_norm.as_ref())
            {
                Some(attn_res_mix_unit_norm(
                    backend, blocks, h, query, norm, 1e-6, h, hidden,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let mixed = if pre_normed_q.is_some() {
            None
        } else if let Some(query) = layer.attn_input_query.as_ref() {
            Some(attn_res_mix_unit(backend, blocks, h, query, 1e-6, hidden)?)
        } else {
            None
        };
        let (xq, xk, xv) =
            if let Some(messages) = messages {
                let controllers = layer
                    .controllers
                    .as_ref()
                    .ok_or_else(|| ModelError::MissingWeight("loop controllers".into()))?;
                let mixed = mixed.as_ref().ok_or_else(|| {
                    ModelError::InvalidShape("layer 0 cannot carry messages".into())
                })?;
                let q_count = mixed.shape().get(2).copied().unwrap_or(1);
                if length == 1
                    && let (Some(down3), Some(fg3), Some(norms3)) = (
                        layer.controller_down3.as_ref(),
                        layer.controller_fg3.as_ref(),
                        layer.controller_norms3.as_ref(),
                    )
                {
                    let q_i = i32::try_from(q_count)
                        .map_err(|_| ModelError::InvalidShape("Q overflow".into()))?;
                    let low =
                        backend.inkling_mix_down3(mixed, messages, down3, cfg.rms_norm_eps, q_i)?;
                    let gates = backend.inkling_mix_gates_n(&low, fg3)?;
                    let normed3 = backend.inkling_mix_out_n(
                        &gates,
                        mixed,
                        messages,
                        norms3,
                        cfg.rms_norm_eps,
                        h,
                        q_i,
                        0,
                    )?;
                    let q = slice_stacked_part(backend, &normed3, 0, length, hidden)?;
                    let k = slice_stacked_part(backend, &normed3, 1, length, hidden)?;
                    let v = slice_stacked_part(backend, &normed3, 2, length, hidden)?;
                    (q, Some(k), Some(v))
                } else {
                    let norms: [&Tensor; 3] =
                        if layer.is_sliding {
                            let norm = layer.input_norm.as_ref().ok_or_else(|| {
                                ModelError::MissingWeight("input_layernorm".into())
                            })?;
                            [norm, norm, norm]
                        } else {
                            let qn = layer.q_input_norm.as_ref().ok_or_else(|| {
                                ModelError::MissingWeight("q_input_layernorm".into())
                            })?;
                            let kn = layer.k_input_norm.as_ref().ok_or_else(|| {
                                ModelError::MissingWeight("k_input_layernorm".into())
                            })?;
                            let vn = layer.v_input_norm.as_ref().ok_or_else(|| {
                                ModelError::MissingWeight("v_input_layernorm".into())
                            })?;
                            [qn, kn, vn]
                        };
                    let mut parts = Vec::with_capacity(3);
                    for (i, controller) in controllers.iter().enumerate().take(3) {
                        let part = slice_query_part(
                            backend,
                            mixed,
                            i.min(q_count.saturating_sub(1)),
                            length,
                            hidden,
                        )?;
                        let msg = slice_message_part(backend, messages, i, length, hidden)?;
                        let normed = mix_message_normed(
                            backend,
                            &part,
                            &msg,
                            controller,
                            norms[i],
                            cfg.rms_norm_eps,
                            h,
                        )?;
                        parts.push(normed);
                    }
                    (
                        parts[0].clone(),
                        Some(parts[1].clone()),
                        Some(parts[2].clone()),
                    )
                }
            } else if layer.index == 0 {
                if layer.is_sliding {
                    let norm = layer
                        .input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("input_layernorm".into()))?;
                    let q = apply_norm(backend, h, norm, cfg.rms_norm_eps, h)?;
                    (q, None, None)
                } else {
                    let qn = layer
                        .q_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("q_input_layernorm".into()))?;
                    let kn = layer
                        .k_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("k_input_layernorm".into()))?;
                    let vn = layer
                        .v_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("v_input_layernorm".into()))?;
                    let q = apply_norm(backend, h, qn, cfg.rms_norm_eps, h)?;
                    let k = apply_norm(backend, h, kn, cfg.rms_norm_eps, h)?;
                    let v = apply_norm(backend, h, vn, cfg.rms_norm_eps, h)?;
                    (q, Some(k), Some(v))
                }
            } else {
                if let Some(q) = pre_normed_q {
                    (q, None, None)
                } else {
                    let mixed = mixed
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("attention_input.query".into()))?;
                    if layer.is_sliding {
                        let part = slice_query_part(backend, mixed, 0, length, hidden)?;
                        let norm = layer
                            .input_norm
                            .as_ref()
                            .ok_or_else(|| ModelError::MissingWeight("input_layernorm".into()))?;
                        let q = apply_norm(backend, &part, norm, cfg.rms_norm_eps, h)?;
                        (q, None, None)
                    } else {
                        let q_part = slice_query_part(backend, mixed, 0, length, hidden)?;
                        let k_part = slice_query_part(backend, mixed, 1, length, hidden)?;
                        let v_part = slice_query_part(backend, mixed, 2, length, hidden)?;
                        let qn = layer
                            .q_input_norm
                            .as_ref()
                            .ok_or_else(|| ModelError::MissingWeight("q_input_layernorm".into()))?;
                        let kn = layer
                            .k_input_norm
                            .as_ref()
                            .ok_or_else(|| ModelError::MissingWeight("k_input_layernorm".into()))?;
                        let vn = layer
                            .v_input_norm
                            .as_ref()
                            .ok_or_else(|| ModelError::MissingWeight("v_input_layernorm".into()))?;
                        let q = apply_norm(backend, &q_part, qn, cfg.rms_norm_eps, h)?;
                        let k = apply_norm(backend, &k_part, kn, cfg.rms_norm_eps, h)?;
                        let v = apply_norm(backend, &v_part, vn, cfg.rms_norm_eps, h)?;
                        (q, Some(k), Some(v))
                    }
                }
            };
        let attn_out = attention_forward(
            backend,
            cfg,
            &layer.attn,
            &xq,
            xk.as_ref(),
            xv.as_ref(),
            cache,
            pos,
            &self.f32_ref,
        )?;
        let sconv_scale = 1.0
            / (f32::from(u16::try_from(cfg.sconv_kernel_size).unwrap_or(u16::MAX)) + 1.0).sqrt();
        let residual_opt = if layer.is_block_boundary {
            None
        } else {
            Some(h)
        };
        let (residual, xp2) = short_conv(
            backend,
            &attn_out,
            &layer.attn_conv,
            &cache.conv[2],
            sconv_scale,
            residual_opt,
            &self.f32_ref,
        )?;
        cache.conv[2] = xp2;
        if layer.is_block_boundary {
            let hn =
                h_n.ok_or_else(|| ModelError::InvalidShape("missing block boundary norm".into()))?;
            blocks.push(hn);
        }
        let x_mlp = if let Some(messages) = messages {
            let mlp_mix = attn_res_mix_unit(
                backend,
                blocks,
                &residual,
                &layer.mlp_input_query,
                1e-6,
                hidden,
            )?;
            let y = slice_query_part(backend, &mlp_mix, 0, length, hidden)?;
            let controllers = layer
                .controllers
                .as_ref()
                .ok_or_else(|| ModelError::MissingWeight("loop controllers".into()))?;
            if length <= 8 {
                mix_message_normed_decode(
                    backend,
                    &y,
                    messages,
                    3,
                    &controllers[3],
                    &layer.post_attention_norm,
                    cfg.rms_norm_eps,
                    h,
                )?
            } else {
                let msg = slice_message_part(backend, messages, 3, length, hidden)?;
                mix_message_normed(
                    backend,
                    &y,
                    &msg,
                    &controllers[3],
                    &layer.post_attention_norm,
                    cfg.rms_norm_eps,
                    h,
                )?
            }
        } else {
            attn_res_mix_unit_norm(
                backend,
                blocks,
                &residual,
                &layer.mlp_input_query,
                &layer.post_attention_norm,
                1e-6,
                h,
                hidden,
            )?
        };
        let (h_out, xp3) = if length == 1 {
            let routes = moe_routes_decode(backend, &x_mlp, &layer.mlp, cfg.intermediate_size)?;
            let gs_ref = routes.down_global_scale.as_ref().unwrap_or(&routes.z);
            backend.inkling_moe_short_conv(
                &routes.z,
                &routes.weights,
                &routes.indices,
                gs_ref,
                &layer.mlp_conv,
                &cache.conv[3],
                &residual,
                sconv_scale,
                h,
            )?
        } else {
            let moe_out = moe_forward(backend, &x_mlp, &layer.mlp, cfg.intermediate_size)?;
            short_conv(
                backend,
                &moe_out,
                &layer.mlp_conv,
                &cache.conv[3],
                sconv_scale,
                Some(&residual),
                h,
            )?
        };
        cache.conv[3] = xp3;
        Ok(h_out)
    }

    /// Warms weight pages, prefill kernels, the compiled decode runner, and the lm_head/argmax
    /// path so the first real request does not pay one-time JIT and mmap-fault latency.
    pub fn warmup(&self) -> Result<(), ModelError> {
        let mut cache = self.new_cache()?;
        let max_tok =
            u32::try_from(self.config.output_vocab_size().saturating_sub(1)).unwrap_or(u32::MAX);
        let tok_a = 199_998_u32.min(max_tok);
        let tok_b = 200_000_u32.min(max_tok);
        let tokens: Vec<u32> = (0..512)
            .map(|i| if i % 2 == 0 { tok_a } else { tok_b })
            .collect();
        let hidden = self.forward_hidden_ids(&tokens, &mut cache)?;
        self.backend.eval(&hidden)?;
        let _ = self.last_token_logits(&[tok_a], &mut cache)?;
        Ok(())
    }

    /// Runs a text forward pass over `token_ids` (no batch dimension), updating `cache`.
    /// Returns FP32 logits `[1, L, unpadded_vocab_size]`.
    pub fn forward_ids(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<Tensor, ModelError> {
        let hidden = self.forward_hidden_ids(token_ids, cache)?;
        self.logits_from_hidden(&hidden)
    }

    /// Diagnostic forward returning per-visit hidden states alongside logits.
    pub fn forward_ids_trace(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<(Tensor, Vec<(usize, Tensor)>), ModelError> {
        let (hidden, trace) = self.forward_hidden_inner(token_ids, cache, true)?;
        let logits = self.logits_from_hidden(&hidden)?;
        Ok((logits, trace))
    }

    /// Runs the transformer and final norm, returning BF16 hidden states `[1, L, H]`
    /// without materializing the vocabulary projection.
    pub fn forward_hidden_ids(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<Tensor, ModelError> {
        Ok(self.forward_hidden_inner(token_ids, cache, false)?.0)
    }

    /// Projects BF16 hidden states `[1, L, H]` through the unembedding, softcap, and
    /// unpadded-vocab slice, returning FP32 logits `[1, L, unpadded_vocab_size]`.
    pub fn logits_from_hidden(&self, hidden: &Tensor) -> Result<Tensor, ModelError> {
        let shape = hidden.shape();
        let [_, length, _] = shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "hidden expects [1, L, H], got {shape:?}"
            )));
        };
        let logits = self.lm_head_raw(hidden, *length)?;
        self.postprocess_logits(&logits, *length)
    }

    fn lm_head_raw(&self, hidden: &Tensor, length: usize) -> Result<Tensor, ModelError> {
        let backend = &self.backend;
        if length == 1
            && hidden.shape() == [1, 1, self.config.hidden_size]
            && self.config.hidden_size.is_multiple_of(256)
            && self.weights.lm_head.out_rows().is_multiple_of(8)
            && let Some((weight, scales, biases, 4, 64)) =
                self.weights.lm_head.as_quantized_affine()
            && backend.inkling_lmhead_q4_supported()
        {
            let vocab = i32::try_from(self.config.output_vocab_size())
                .map_err(|_| ModelError::InvalidShape("vocab overflow".into()))?;
            return Ok(backend.inkling_lmhead_q4_direct(hidden, weight, scales, biases, vocab)?);
        }
        self.weights.lm_head.forward(backend, hidden)
    }

    fn postprocess_logits(&self, logits: &Tensor, length: usize) -> Result<Tensor, ModelError> {
        let backend = &self.backend;
        let cfg = &self.config;
        let l_i =
            i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
        let mut logits = backend.cast_f32(logits)?;
        if cfg.final_logit_softcapping > 0.0 {
            let cap = scalar_like(backend, cfg.final_logit_softcapping, &logits)?;
            let scaled = backend.div(&logits, &cap)?;
            let soft = backend.tanh(&scaled)?;
            logits = backend.mul(&soft, &cap)?;
        }
        let vocab = cfg.output_vocab_size();
        let vocab_i =
            i32::try_from(vocab).map_err(|_| ModelError::InvalidShape("vocab overflow".into()))?;
        Ok(backend.slice(&logits, &[0, 0, 0], &[1, l_i, vocab_i])?)
    }

    /// Projects only the final position of BF16 hidden states `[1, L, H]`.
    pub fn logits_from_last_hidden(&self, hidden: &Tensor) -> Result<Tensor, ModelError> {
        let shape = hidden.shape();
        let [_, length, _] = shape.as_slice() else {
            return Err(ModelError::InvalidShape("hidden expects [1, L, H]".into()));
        };
        let idx = *length - 1;
        let idx_i =
            i32::try_from(idx).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
        let l_i =
            i32::try_from(*length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
        let dim_i = i32::try_from(hidden.shape()[2])
            .map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
        let last = self
            .backend
            .slice(hidden, &[0, idx_i, 0], &[1, l_i, dim_i])?;
        self.logits_from_hidden(&last)
    }

    fn forward_hidden_inner(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
        trace: bool,
    ) -> Result<(Tensor, Vec<(usize, Tensor)>), ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidShape("empty token sequence".into()));
        }
        let backend = &self.backend;
        let cfg = &self.config;
        let length = token_ids.len();
        let ids: Vec<i32> = token_ids
            .iter()
            .map(|&t| {
                i32::try_from(t).map_err(|_| ModelError::InvalidShape("token overflow".into()))
            })
            .collect::<Result<_, _>>()?;
        let index_tensor = backend.tensor_from_i32(&ids, &TensorShape::new(vec![1, length]))?;
        let embedded = self.weights.embed.forward(backend, &index_tensor)?;
        let mut x = backend.rms_norm(&embedded, &self.weights.embed_norm, cfg.rms_norm_eps)?;
        let schedule = cfg.layer_schedule();
        if cache.visits.len() != schedule.len() {
            return Err(ModelError::InvalidShape(format!(
                "cache has {} visits, expected {}",
                cache.visits.len(),
                schedule.len()
            )));
        }
        let hidden = cfg.hidden_size;
        let tau_safe = cfg
            .log_scaling_n_floor
            .is_none_or(|floor| cache.pos.saturating_add(length) <= floor);
        let direct_attn_enabled = oxil_backend::oxil_metal::inkling::direct_enabled();
        if length == 1
            && !trace
            && (tau_safe || direct_attn_enabled)
            && !self.decode_runner_failed.get()
        {
            let cache_pos = cache.pos;
            match self.run_decode_runner(&x, cache, cache_pos) {
                Ok(Some(normalized)) => {
                    cache.pos += length;
                    return Ok((normalized, Vec::new()));
                }
                Ok(None) => {}
                Err(err) => {
                    eprintln!("inkling runner error: {err:?}");
                    *self.decode_runner.borrow_mut() = None;
                    self.decode_runner_direct.set(false);
                    self.decode_runner_failed.set(true);
                }
            }
        }
        let core_start = cfg
            .loop_config
            .as_ref()
            .map_or(usize::MAX, |l| l.core_start);
        let core_end = cfg.loop_config.as_ref().map_or(0, |l| l.core_end);
        let mut blocks: Vec<Tensor> = Vec::new();
        let mut prelude: Option<(Tensor, Vec<Tensor>)> = None;
        let mut bank: Option<(Vec<Tensor>, Tensor)> = None;
        let mut trace_out: Vec<(usize, Tensor)> = Vec::new();
        for (visit, (idx, _pass)) in schedule.iter().enumerate() {
            let layer = &self.weights.layers[*idx];
            if *idx == core_start {
                if prelude.is_none() {
                    prelude = Some((x.clone(), blocks.clone()));
                } else {
                    let prelude_blocks_len = prelude.as_ref().map_or(0, |(_, b)| b.len());
                    let sources = if blocks.len() > prelude_blocks_len + 1 {
                        blocks[prelude_blocks_len + 1..].to_vec()
                    } else {
                        Vec::new()
                    };
                    bank = Some((sources, x.clone()));
                    let (px, pb) = prelude
                        .as_ref()
                        .ok_or_else(|| ModelError::InvalidShape("missing loop prelude".into()))?;
                    x = px.clone();
                    blocks.clone_from(pb);
                }
            }
            let messages = if let Some((sources, partial_raw)) = bank.as_ref()
                && *idx < core_end
            {
                let query = layer.loop_message_query.as_ref().ok_or_else(|| {
                    ModelError::MissingWeight(format!("loop_message.query[{idx}]"))
                })?;
                Some(attn_res_mix_unit(
                    backend,
                    sources,
                    partial_raw,
                    query,
                    1e-6,
                    hidden,
                )?)
            } else {
                None
            };
            if length == 1 {
                cache.loop_messages[visit].clone_from(&messages);
            }
            let tau_safe = cfg
                .log_scaling_n_floor
                .is_none_or(|floor| cache.pos.saturating_add(1) <= floor);
            let use_compiled = length == 1 && !trace && tau_safe;
            let cache_pos = cache.pos;
            let cache_visit = &mut cache.visits[visit];
            x = if use_compiled {
                self.layer_forward_decode_compiled(
                    layer,
                    &x,
                    &mut blocks,
                    cache_visit,
                    messages.as_ref(),
                )?
            } else {
                self.layer_forward(
                    layer,
                    &x,
                    &mut blocks,
                    cache_visit,
                    cache_pos,
                    messages.as_ref(),
                )?
            };
            if trace {
                trace_out.push((*idx, x.clone()));
            }
        }
        cache.pos += length;
        let normalized = attn_res_mix_unit_norm(
            backend,
            &blocks,
            &x,
            &self.weights.final_input_query,
            &self.weights.norm,
            1e-6,
            &x,
            hidden,
        )?;
        Ok((normalized, trace_out))
    }

    /// Returns final-position logits as a `[1, 1, vocab]` FP32 tensor.
    pub fn last_token_logits_tensor(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<Tensor, ModelError> {
        let hidden = self.forward_hidden_ids(token_ids, cache)?;
        self.logits_from_last_hidden(&hidden)
    }

    /// Runs one greedy step through MLX's private affine-Q4 QMV kernel when available.
    pub fn last_token_argmax_mlx_qmv(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<u32, ModelError> {
        let hidden = self.forward_hidden_ids(token_ids, cache)?;
        let length = hidden.shape().get(1).copied().unwrap_or(1);
        let raw = self.lm_head_raw(&hidden, length)?;
        // Softcap (tanh) is strictly monotonic, so greedy argmax over raw BF16 logits
        // restricted to the unpadded vocab matches the post-processed FP32 logits.
        let vocab = self.config.output_vocab_size();
        let vocab_i =
            i32::try_from(vocab).map_err(|_| ModelError::InvalidShape("vocab overflow".into()))?;
        let idx = if raw.shape().get(2).copied() == Some(vocab) {
            self.backend.argmax_last_token(&raw)?
        } else {
            let sliced = self.backend.slice(&raw, &[0, 0, 0], &[1, 1, vocab_i])?;
            self.backend.argmax_last_token(&sliced)?
        };
        u32::try_from(idx).map_err(|_| ModelError::InvalidShape("argmax overflow".into()))
    }

    /// Convenience helper returning the final-position logits `[vocab]` FP32.
    pub fn last_token_logits(
        &self,
        token_ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let last = self.last_token_logits_tensor(token_ids, cache)?;
        self.backend.eval(&last)?;
        Ok(last.to_vec_f32()?)
    }
}
