#![allow(clippy::similar_names, clippy::cast_precision_loss)]
//! Inkling 2 weight containers and generic MLX arithmetic helpers.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape};

use crate::ModelError;
const FUSED_ATTN_RES_UNIT_ENABLED: bool = true;
const FUSED_ATTN_RES_NORM_ENABLED: bool = true;

use crate::weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights};

/// One attention residual query bank (`[Q, H]` FP32).
#[derive(Clone)]
pub struct Inkling2AttentionWeights {
    /// Whether this layer uses sliding-window attention.
    pub is_sliding: bool,
    /// Query heads.
    pub n_heads: usize,
    /// KV heads.
    pub n_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Sliding window (`0` for full attention).
    pub window: usize,
    /// Relative bias extent.
    pub rel_extent: usize,
    /// Relative feature width.
    pub d_rel: usize,
    /// Sliding fused `q|k|v|r|gate|sink` projection (`None` on full layers).
    pub in_proj: Option<LinearWeights>,
    /// Sliding `q` slice, or full fused `q|r|gate|sink` projection.
    pub q_proj: LinearWeights,
    /// Sliding `k` slice, or full fused `k|k_conv_proj` projection.
    pub k_proj: LinearWeights,
    /// Sliding `v` slice, or full fused `v|v_conv_proj` projection.
    pub v_proj: LinearWeights,
    /// Sliding fused `r|gate|sink` tail projection.
    pub tail_proj: Option<LinearWeights>,
    /// Output projection.
    pub o_proj: LinearWeights,
    /// Per-head query scale `[n_heads, head_dim]`.
    pub q_scale: Tensor,
    /// Per-head relative scale `[n_heads, d_rel]`.
    pub r_scale: Tensor,
    /// Relative bias projection `[d_rel, rel_extent]`.
    pub rel_proj: Tensor,
    /// Sliding depthwise key convolution `[dkv, K, 1]`.
    pub k_conv: Option<Tensor>,
    /// Sliding depthwise value convolution `[dkv, K, 1]`.
    pub v_conv: Option<Tensor>,
    /// Full-layer static key taps `[K, dkv]`.
    pub k_static: Option<Tensor>,
    /// Full-layer static value taps `[K, dkv]`.
    pub v_static: Option<Tensor>,
}

/// Routed-expert MoE weights.
#[derive(Clone)]
pub struct Inkling2MoeWeights {
    /// Router weight `[E, H]` FP32.
    pub router_weight: Tensor,
    /// Router correction bias `[E]` FP32.
    pub router_bias: Tensor,
    /// Interleaved gate/up stacked expert projections.
    pub gate_up: SwitchLinearWeights,
    /// Down stacked expert projection.
    pub down: SwitchLinearWeights,
    /// Optional NVFP4 per-expert outer scales for gate/up.
    pub gate_up_global_scale: Option<Tensor>,
    /// Optional NVFP4 per-expert outer scales for down.
    pub down_global_scale: Option<Tensor>,
    /// Top-k routed experts.
    pub top_k: usize,
    /// Router output scale.
    pub route_scale: f32,
    /// Gate softcap.
    pub gate_cap: f32,
    /// Up softcap.
    pub up_cap: f32,
}

/// Message gate controller weights for one sublayer input.
#[derive(Clone)]
pub struct Inkling2MessageGateWeights {
    /// Down projection `[rank, 2H]` (BF16/activation dtype).
    pub down: Tensor,
    /// Concatenated `[2H, rank]` FP32 gate projection (gain rows then forget rows).
    pub fg: Tensor,
    /// BF16 copy of `fg` for the fused decode kernels.
    pub fg_bf16: Tensor,
}

/// All weights of one Inkling 2 decoder layer.
#[derive(Clone)]
pub struct Inkling2LayerWeights {
    /// Layer index.
    pub index: usize,
    /// Whether this layer uses sliding-window attention.
    pub is_sliding: bool,
    /// Whether this layer starts an attention-residual block.
    pub is_block_boundary: bool,
    /// Optional attention-input query bank (`[Q, H]` F32).
    pub attn_input_query: Option<Tensor>,
    /// MLP-input query bank (`[1, H]` F32).
    pub mlp_input_query: Tensor,
    /// Optional loop message query bank (`[4, H]` F32).
    pub loop_message_query: Option<Tensor>,
    /// Attention weights.
    pub attn: Inkling2AttentionWeights,
    /// MoE weights.
    pub mlp: Inkling2MoeWeights,
    /// Sliding input norm (or `None` on full layers).
    pub input_norm: Option<Tensor>,
    /// Full-layer query input norm.
    pub q_input_norm: Option<Tensor>,
    /// Full-layer key input norm.
    pub k_input_norm: Option<Tensor>,
    /// Full-layer value input norm.
    pub v_input_norm: Option<Tensor>,
    /// Post-attention (pre-MLP) norm.
    pub post_attention_norm: Tensor,
    /// Post-attention short-convolution weight `[H, K, 1]`.
    pub attn_conv: Tensor,
    /// Post-MLP short-convolution weight `[H, K, 1]`.
    pub mlp_conv: Tensor,
    /// Loop message controllers `[attn, k, v, mlp]`.
    pub controllers: Option<[Inkling2MessageGateWeights; 4]>,
    /// Packed q/k/v controller down projections `[3, rank, 2H]`.
    pub controller_down3: Option<Tensor>,
    /// Packed q/k/v controller gate projections `[3, 2H, rank]` BF16.
    pub controller_fg3: Option<Tensor>,
    /// Packed q/k/v controller norm weights `[3, H]`.
    pub controller_norms3: Option<Tensor>,
}

/// Complete loaded Inkling 2 text model weights.
pub struct Inkling2Weights {
    /// Token embedding table.
    pub embed: EmbeddingWeights,
    /// Embedding RMSNorm weight.
    pub embed_norm: Tensor,
    /// Final RMSNorm weight.
    pub norm: Tensor,
    /// Final attention-residual query `[1, H]`.
    pub final_input_query: Tensor,
    /// Decoder layers indexed by distinct layer index.
    pub layers: Vec<Inkling2LayerWeights>,
    /// Unembedding projection.
    pub lm_head: LinearWeights,
}

/// Scalar F32 reference tensor used for `cast_like` to FP32.
pub fn f32_ref(backend: &MlxBackend) -> Result<Tensor, ModelError> {
    Ok(backend.tensor_from_f32(&[0.0], &TensorShape::new(vec![1]))?)
}

/// Creates a scalar tensor of the same dtype as `dtype_ref`.
pub fn scalar_like(
    backend: &MlxBackend,
    value: f32,
    dtype_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let f32 = backend.tensor_from_f32(&[value], &TensorShape::new(vec![1]))?;
    Ok(backend.cast_like(&f32, dtype_ref)?)
}

/// Weightless RMS normalization.
pub fn unit_rms(backend: &MlxBackend, x: &Tensor, eps: f32) -> Result<Tensor, ModelError> {
    Ok(backend.rms_norm_none(x, eps)?)
}

/// Weighted RMS normalization.
pub fn rms_norm_weight(
    backend: &MlxBackend,
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor, ModelError> {
    Ok(backend.rms_norm(x, weight, eps)?)
}

/// Inkling L2 clip with optional per-head scale and FP32 accumulation.
pub fn l2_clip(
    backend: &MlxBackend,
    x: &Tensor,
    scale: Option<&Tensor>,
    threshold: f32,
) -> Result<Tensor, ModelError> {
    let shape = x.shape();
    if shape.len() == 4
        && shape[3] <= 128
        && let Some(&heads) = shape.get(2)
    {
        let heads_i =
            i32::try_from(heads).map_err(|_| ModelError::InvalidShape("heads overflow".into()))?;
        return Ok(backend.inkling_l2_clip(x, scale, threshold, heads_i)?);
    }
    let xf = backend.cast_f32(x)?;
    let scaled = match scale {
        Some(s) => {
            let sf = backend.cast_f32(s)?;
            backend.mul(&xf, &sf)?
        }
        None => xf,
    };
    let sq = backend.mul(&scaled, &scaled)?;
    let sum = backend.sum_axis(&sq, -1, true)?;
    let norm = backend.sqrt(&sum)?;
    let eps = scalar_like(backend, 1e-6, &norm)?;
    let denom = backend.add(&norm, &eps)?;
    let th = scalar_like(backend, threshold, &denom)?;
    let ratio = backend.div(&th, &denom)?;
    let one = scalar_like(backend, 1.0, &ratio)?;
    let clip = backend.minimum(&ratio, &one)?;
    let out = backend.mul(&scaled, &clip)?;
    Ok(backend.cast_like(&out, x)?)
}

/// Softcapped SwiGLU activation in FP32, cast back to the gate dtype.
pub fn softcapped_swiglu(
    backend: &MlxBackend,
    gate: &Tensor,
    up: &Tensor,
    gate_cap: f32,
    up_cap: f32,
) -> Result<Tensor, ModelError> {
    if gate.shape().len() == 4 && gate.shape() == up.shape() {
        return Ok(backend.inkling_softcapped_swiglu(gate, up, gate_cap, up_cap)?);
    }
    let dtype = gate;
    let gate_f = backend.cast_f32(gate)?;
    let up_f = backend.cast_f32(up)?;
    let gcap = scalar_like(backend, gate_cap, &gate_f)?;
    let ucap = scalar_like(backend, up_cap, &gate_f)?;
    let gate_div = backend.div(&gate_f, &gcap)?;
    let gate_tanh = backend.tanh(&gate_div)?;
    let gate_capped = backend.mul(&gate_tanh, &gcap)?;
    let gate_sig = backend.sigmoid(&gate_f)?;
    let up_div = backend.div(&up_f, &ucap)?;
    let up_tanh = backend.tanh(&up_div)?;
    let up_capped = backend.mul(&up_tanh, &ucap)?;
    let a = backend.mul(&gate_capped, &gate_sig)?;
    let out = backend.mul(&a, &up_capped)?;
    Ok(backend.cast_like(&out, dtype)?)
}

/// Residual short convolution (four taps) returning `(output, padded_window)`.
///
/// Mirrors OMLX's `short_conv_reference`: conv accumulates in FP32, rounds to
/// the weight dtype before the skip add, then scales, rounds to the activation
/// dtype, and finally adds the optional FP32 residual.
#[allow(clippy::too_many_arguments)]
pub fn short_conv(
    backend: &MlxBackend,
    x: &Tensor,
    weight: &Tensor,
    state: &Tensor,
    scale: f32,
    residual: Option<&Tensor>,
    out_dtype_ref: &Tensor,
) -> Result<(Tensor, Tensor), ModelError> {
    Ok(backend.inkling_short_conv(x, weight, state, residual, scale, out_dtype_ref)?)
}

/// Dynamic short convolution for full-attention layers.
#[allow(clippy::too_many_arguments)]
pub fn dynamic_conv(
    backend: &MlxBackend,
    x: &Tensor,
    dynamic: &Tensor,
    static_w: &Tensor,
    state: &Tensor,
    heads: usize,
    scale: f32,
    out_dtype_ref: &Tensor,
) -> Result<(Tensor, Tensor), ModelError> {
    let heads_i =
        i32::try_from(heads).map_err(|_| ModelError::InvalidShape("heads overflow".into()))?;
    Ok(backend.inkling_dynamic_conv(x, dynamic, static_w, state, heads_i, scale, out_dtype_ref)?)
}

/// Attention-residual softmax mixing over completed unit-RMS blocks plus partial.
pub fn attn_res_mix(
    backend: &MlxBackend,
    blocks: &[Tensor],
    partial_n: &Tensor,
    query: &Tensor,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let pshape = partial_n.shape();
    let qshape = query.shape();
    if !blocks.is_empty()
        && pshape.len() == 3
        && pshape[0] == 1
        && pshape[2] == hidden
        && qshape.len() == 2
        && qshape[1] == hidden
        && qshape[0] <= 4
        && blocks.len() < 8
        && blocks.iter().all(|b| {
            let bs = b.shape();
            bs.len() == 3 && bs[0] == 1 && bs[1] == pshape[1] && bs[2] == hidden
        })
    {
        let blocks_t = if blocks.len() == 1 {
            blocks[0].clone()
        } else {
            backend.concat_many(blocks, 0)?
        };
        let partial = backend.squeeze(partial_n, 0)?;
        return Ok(backend.inkling_attn_res_mix(&blocks_t, &partial, query)?);
    }
    let shape = partial_n.shape();
    let (batch, length, _) = match shape.as_slice() {
        [b, l, h] => (*b, *l, *h),
        _ => {
            return Err(ModelError::InvalidShape(format!(
                "attn_res expects [B, L, H], got {shape:?}"
            )));
        }
    };
    let mut expanded = Vec::with_capacity(blocks.len() + 1);
    for block in blocks {
        expanded.push(backend.expand_dims(block, 2)?);
    }
    expanded.push(backend.expand_dims(partial_n, 2)?);
    let sources = backend.concat_many(&expanded, 2)?;
    let sources_f = backend.cast_f32(&sources)?;
    let query_f = backend.cast_f32(query)?;
    let logits = backend.linear_dense(&sources_f, &query_f)?;
    let scale = 1.0 / (hidden as f32).sqrt();
    let logits = backend.scale(&logits, scale)?;
    let weights = backend.softmax(&logits, -2, true)?;
    let weights_t = backend.transpose(&weights, &[0, 1, 3, 2])?;
    let out = backend.matmul(&weights_t, &sources_f)?;
    let _ = (batch, length);
    Ok(out)
}

/// Message controller blend `(1 - tanh(forget)) * x + tanh(gain) * message`.
pub fn attn_res_mix_unit(
    backend: &MlxBackend,
    blocks: &[Tensor],
    partial_raw: &Tensor,
    query: &Tensor,
    eps: f32,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let q_count = query.shape().first().copied().unwrap_or(0);
    let pshape = partial_raw.shape();
    let ok = !blocks.is_empty()
        && blocks.len() < 8
        && hidden <= 3072
        && (1..=4).contains(&q_count)
        && pshape.len() == 3
        && pshape[0] == 1
        && pshape[2] == hidden
        && query.shape().get(1) == Some(&hidden)
        && (pshape[1] == 1 || !FUSED_ATTN_RES_UNIT_ENABLED)
        && blocks.iter().all(|b| {
            let bs = b.shape();
            bs.len() == 3 && bs[0] == 1 && bs[1] == pshape[1] && bs[2] == hidden
        });
    if FUSED_ATTN_RES_UNIT_ENABLED && ok {
        return Ok(backend.inkling_attn_res(blocks, partial_raw, query, None, eps, None)?);
    }
    let p_f = backend.cast_f32(partial_raw)?;
    let p_n = backend.rms_norm_none(&p_f, eps)?;
    attn_res_mix(backend, blocks, &p_n, query, hidden)
}

/// Fused `attn_res_mix` + unit-RMS partial + output RMSNorm/cast for a single query.
#[allow(clippy::too_many_arguments)]
pub fn attn_res_mix_unit_norm(
    backend: &MlxBackend,
    blocks: &[Tensor],
    partial_raw: &Tensor,
    query: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    out_dtype_ref: &Tensor,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let q_count = query.shape().first().copied().unwrap_or(0);
    let pshape = partial_raw.shape();
    let ok = !blocks.is_empty()
        && blocks.len() < 8
        && hidden <= 3072
        && q_count == 1
        && pshape.len() == 3
        && pshape[0] == 1
        && pshape[2] == hidden
        && query.shape().get(1) == Some(&hidden)
        && blocks.iter().all(|b| {
            let bs = b.shape();
            bs.len() == 3 && bs[0] == 1 && bs[1] == pshape[1] && bs[2] == hidden
        });
    if FUSED_ATTN_RES_NORM_ENABLED && ok {
        return Ok(backend.inkling_attn_res(
            blocks,
            partial_raw,
            query,
            Some(norm_weight),
            eps,
            Some(out_dtype_ref),
        )?);
    }
    let mix = attn_res_mix_unit(backend, blocks, partial_raw, query, eps, hidden)?;
    let part = {
        let l =
            i32::try_from(pshape[1]).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
        let h = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
        let sl = backend.slice(&mix, &[0, 0, 0, 0], &[1, l, 1, h])?;
        backend.squeeze(&sl, 2)?
    };
    let normed = rms_norm_weight(backend, &part, norm_weight, eps)?;
    Ok(backend.cast_like(&normed, out_dtype_ref)?)
}

/// Fused loop-controller mix + RMSNorm for prefill (MLX matmul path).
pub fn mix_message_normed(
    backend: &MlxBackend,
    x: &Tensor,
    message: &Tensor,
    gate: &Inkling2MessageGateWeights,
    norm_weight: &Tensor,
    eps: f32,
    out_dtype_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let length = x.shape().get(1).copied().unwrap_or(0);
    if (1..=8).contains(&length) {
        let low = backend.inkling_loop_down(x, message, &gate.down, eps)?;
        return Ok(backend.inkling_loop_gates_blend(
            &low,
            x,
            message,
            &gate.fg_bf16,
            norm_weight,
            eps,
            out_dtype_ref,
        )?);
    }
    let pair = backend.inkling_mix_inputs(x, message, &gate.down, eps)?;
    let low = backend.linear_dense(&pair, &gate.down)?;
    let low_f = backend.cast_f32(&low)?;
    let gates = backend.linear_dense(&low_f, &gate.fg)?;
    Ok(backend.inkling_mix_blend(&gates, x, message, norm_weight, eps, out_dtype_ref)?)
}

/// Decode loop-controller mixing using full messages `[1, L, 4, H]` and coalesced gate kernels.
#[allow(clippy::too_many_arguments)]
pub fn mix_message_normed_decode(
    backend: &MlxBackend,
    x: &Tensor,
    messages: &Tensor,
    m0: usize,
    gate: &Inkling2MessageGateWeights,
    norm_weight: &Tensor,
    eps: f32,
    out_dtype_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let shape = x.shape();
    let [1, length, hidden] = shape.as_slice() else {
        return Err(ModelError::InvalidShape(format!(
            "decode mix expects [1, L, H], got {shape:?}"
        )));
    };
    let l_i = i32::try_from(*length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let h_i = i32::try_from(*hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let hidden2_i = i32::try_from(hidden.saturating_mul(2))
        .map_err(|_| ModelError::InvalidShape("2H overflow".into()))?;
    let r_i = i32::try_from(gate.down.shape().first().copied().unwrap_or(0))
        .map_err(|_| ModelError::InvalidShape("R overflow".into()))?;
    let m0_i = i32::try_from(m0).map_err(|_| ModelError::InvalidShape("m0 overflow".into()))?;
    let msg = backend.slice(messages, &[0, 0, m0_i, 0], &[1, l_i, m0_i + 1, h_i])?;
    let msg = backend.squeeze(&msg, 2)?;
    let low = backend.inkling_loop_down(x, &msg, &gate.down, eps)?;
    let low4 = backend.reshape(&low, &[1, 1, l_i, r_i])?;
    let fg4 = backend.reshape(&gate.fg_bf16, &[1, hidden2_i, r_i])?;
    let gates = backend.inkling_mix_gates_n(&low4, &fg4)?;
    let x4 = backend.reshape(x, &[1, l_i, 1, h_i])?;
    let norms = backend.reshape(norm_weight, &[1, h_i])?;
    let out4 =
        backend.inkling_mix_out_n(&gates, &x4, messages, &norms, eps, out_dtype_ref, 1, m0_i)?;
    Ok(backend.reshape(&out4, &[1, l_i, h_i])?)
}

/// Splits a `[..., 2*inter]` interleaved gate/up tensor into `(gate, up)`.
pub fn split_gate_up(
    backend: &MlxBackend,
    tensor: &Tensor,
    inter: usize,
) -> Result<(Tensor, Tensor), ModelError> {
    let shape = tensor.shape();
    let lead = shape
        .split_last()
        .map(|(_, lead)| lead.to_vec())
        .ok_or_else(|| ModelError::InvalidShape("split_gate_up empty shape".into()))?;
    let inter_i =
        i32::try_from(inter).map_err(|_| ModelError::InvalidShape("inter overflow".into()))?;
    let mut reshaped: Vec<i32> = lead
        .iter()
        .map(|&d| i32::try_from(d).map_err(|_| ModelError::InvalidShape("dim overflow".into())))
        .collect::<Result<_, _>>()?;
    reshaped.push(inter_i);
    reshaped.push(2);
    let r = backend.reshape(tensor, &reshaped)?;
    let ndim = reshaped.len();
    let start_gate = vec![0; ndim];
    let mut stop_gate = reshaped.clone();
    stop_gate[ndim - 1] = 1;
    let mut start_up = vec![0; ndim];
    start_up[ndim - 1] = 1;
    let stop_up = reshaped.clone();
    let gate = backend.slice(&r, &start_gate, &stop_gate)?;
    let up = backend.slice(&r, &start_up, &stop_up)?;
    let gate = backend.squeeze(&gate, -1)?;
    let up = backend.squeeze(&up, -1)?;
    Ok((gate, up))
}

/// Uncombined routed expert outputs for the decode fused post-MLP convolution.
pub struct Inkling2MoeRoutes {
    /// Routed expert outputs `[1, K, 1, H]` in BF16.
    pub z: Tensor,
    /// Normalized route weights `[1, K]` FP32 (before the down global scale).
    pub weights: Tensor,
    /// Selected expert indices `[1, K]` uint32.
    pub indices: Tensor,
    /// Optional NVFP4 per-expert down projection global scales.
    pub down_global_scale: Option<Tensor>,
}

fn quant_expert_carrier(sw: &SwitchLinearWeights) -> Option<(&Tensor, &Tensor, i32)> {
    match sw {
        SwitchLinearWeights::Quantized {
            weight,
            scales,
            biases: None,
            bits,
            mode,
            ..
        } if (mode == "nvfp4" || mode == "mxfp8") && matches!(*bits, 4 | 8) => {
            Some((weight, scales, *bits))
        }
        _ => None,
    }
}

/// Runs only the routed expert projections for a single decode token.
pub fn moe_routes_decode(
    backend: &MlxBackend,
    x: &Tensor,
    moe: &Inkling2MoeWeights,
    inter: usize,
) -> Result<Inkling2MoeRoutes, ModelError> {
    let shape = x.shape();
    let [1, 1, hidden] = shape.as_slice() else {
        return Err(ModelError::InvalidShape(format!(
            "decode MoE expects [1, 1, H], got {shape:?}"
        )));
    };
    let h_i = i32::try_from(*hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let k_i =
        i32::try_from(moe.top_k).map_err(|_| ModelError::InvalidShape("top_k overflow".into()))?;
    let inter_i =
        i32::try_from(inter).map_err(|_| ModelError::InvalidShape("inter overflow".into()))?;
    let flat = backend.reshape(x, &[1, h_i])?;
    let flat_f = backend.cast_f32(&flat)?;
    let logits = backend.linear_dense(&flat_f, &moe.router_weight)?;
    let (indices, weights) =
        backend.inkling_route_topk(&logits, &moe.router_bias, moe.route_scale, k_i)?;
    let custom = quant_expert_carrier(&moe.gate_up).zip(quant_expert_carrier(&moe.down));
    if let Some(((gw, gs, g_bits), (dw, ds, d_bits))) = custom {
        let rhs = backend.reshape(&indices, &[k_i])?;
        let act2d = backend.inkling_expert_gate_up_swiglu(
            &flat,
            gw,
            gs,
            &rhs,
            moe.gate_up_global_scale.as_ref(),
            k_i,
            g_bits,
            moe.gate_cap,
            moe.up_cap,
        )?;
        let _ = inter_i;
        let dn_flat = backend.inkling_expert_gather(&act2d, dw, ds, &rhs, 1, d_bits)?;
        let z = backend.reshape(&dn_flat, &[1, k_i, 1, h_i])?;
        return Ok(Inkling2MoeRoutes {
            z,
            weights,
            indices,
            down_global_scale: moe.down_global_scale.clone(),
        });
    }
    let x_exp = backend.expand_dims(&backend.expand_dims(&flat, -2)?, -2)?;
    let gate_up = moe.gate_up.forward(backend, &x_exp, &indices, false)?;
    let gs_ref = moe.gate_up_global_scale.as_ref().unwrap_or(&gate_up);
    let act = backend.inkling_moe_swiglu(
        &gate_up,
        &indices,
        gs_ref,
        moe.gate_cap,
        moe.up_cap,
        inter_i,
    )?;
    let z = moe.down.forward(backend, &act, &indices, false)?;
    Ok(Inkling2MoeRoutes {
        z,
        weights,
        indices,
        down_global_scale: moe.down_global_scale.clone(),
    })
}

/// Runs the Inkling routed MoE block (`SparseMoE`) on `[B, L, H]`.
pub fn moe_forward(
    backend: &MlxBackend,
    x: &Tensor,
    moe: &Inkling2MoeWeights,
    inter: usize,
) -> Result<Tensor, ModelError> {
    let shape = x.shape();
    let (batch, length, hidden) = match shape.as_slice() {
        [b, l, h] => (*b, *l, *h),
        _ => {
            return Err(ModelError::InvalidShape(format!(
                "MoE expects [B, L, H], got {shape:?}"
            )));
        }
    };
    let n = batch * length;
    let n_i = i32::try_from(n).map_err(|_| ModelError::InvalidShape("N overflow".into()))?;
    let h_i = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let k_i =
        i32::try_from(moe.top_k).map_err(|_| ModelError::InvalidShape("top_k overflow".into()))?;
    let inter_i =
        i32::try_from(inter).map_err(|_| ModelError::InvalidShape("inter overflow".into()))?;
    let flat = backend.reshape(x, &[n_i, h_i])?;
    let flat_f = backend.cast_f32(&flat)?;
    let logits = backend.linear_dense(&flat_f, &moe.router_weight)?;
    let (indices, mut route_w) =
        backend.inkling_route_topk(&logits, &moe.router_bias, moe.route_scale, k_i)?;

    let total_routes = n.saturating_mul(moe.top_k);
    let down = if total_routes >= 64 {
        let (sorted_x, sorted_idx, inv_order) =
            backend.moe_sort_tokens_with_inv(&flat, &indices)?;
        let r_i = i32::try_from(total_routes)
            .map_err(|_| ModelError::InvalidShape("routes overflow".into()))?;
        let mut gate_up = moe.gate_up.forward(backend, &sorted_x, &sorted_idx, true)?;
        if let Some(gs) = moe.gate_up_global_scale.as_ref() {
            let sel = backend.take_axis(gs, &sorted_idx, 0)?;
            let sel = backend.scale(&sel, 1.0 / (448.0 * 6.0))?;
            let sel = backend.cast_like(&sel, &gate_up)?;
            let sel = backend.expand_dims(&backend.expand_dims(&sel, -1)?, -1)?;
            gate_up = backend.mul(&gate_up, &sel)?;
        }
        let (gate, up) = split_gate_up(backend, &gate_up, inter)?;
        let gate4 = backend.reshape(&gate, &[r_i, 1, 1, inter_i])?;
        let up4 = backend.reshape(&up, &[r_i, 1, 1, inter_i])?;
        let act4 = softcapped_swiglu(backend, &gate4, &up4, moe.gate_cap, moe.up_cap)?;
        let act = backend.reshape(&act4, &[r_i, 1, inter_i])?;
        let down = moe.down.forward(backend, &act, &sorted_idx, true)?;
        let z = backend.squeeze(&down, -2)?; // [R, H]
        let z = backend.take_axis(&z, &inv_order, 0)?;
        backend.reshape(&z, &[n_i, k_i, h_i])?
    } else {
        let x_exp = backend.expand_dims(&backend.expand_dims(&flat, -2)?, -2)?;
        let gate_up = moe.gate_up.forward(backend, &x_exp, &indices, false)?;
        let gs_ref = moe.gate_up_global_scale.as_ref().unwrap_or(&gate_up);
        let act = backend.inkling_moe_swiglu(
            &gate_up,
            &indices,
            gs_ref,
            moe.gate_cap,
            moe.up_cap,
            inter_i,
        )?;
        let down = moe.down.forward(backend, &act, &indices, false)?;
        backend.squeeze(&down, -2)?
    };
    if let Some(gs) = moe.down_global_scale.as_ref() {
        let sel = backend.take_axis(gs, &indices, 0)?;
        let sel = backend.scale(&sel, 1.0 / (448.0 * 6.0))?;
        route_w = backend.mul(&route_w, &sel)?;
    }
    let z_f = backend.cast_f32(&down)?;
    let w_exp = backend.expand_dims(&route_w, -1)?;
    let weighted = backend.mul(&z_f, &w_exp)?;
    let combined = backend.sum_axis(&weighted, -2, false)?;
    let combined = backend.cast_like(&combined, &flat)?;
    let b_i = i32::try_from(batch).map_err(|_| ModelError::InvalidShape("B overflow".into()))?;
    let l_i = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    Ok(backend.reshape(&combined, &[b_i, l_i, h_i])?)
}
