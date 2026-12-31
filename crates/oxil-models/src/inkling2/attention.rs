#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_precision_loss
)]
//! Inkling 2 attention: short convolutions, clipping, relative mask, sinks, GQA SDPA.

use crate::ModelError;
use crate::config::Inkling2LoopConfig;
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape};

use super::cache::Inkling2VisitCache;
use super::weights::{Inkling2AttentionWeights, dynamic_conv, l2_clip, short_conv};

fn transpose_heads(backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
    Ok(backend.transpose(x, &[0, 2, 1, 3])?)
}

fn apply_log_tau(
    backend: &MlxBackend,
    q: &Tensor,
    r: &Tensor,
    pos: usize,
    length: usize,
    floor: usize,
    alpha: f32,
) -> Result<(Tensor, Tensor), ModelError> {
    if pos.saturating_add(length) <= floor {
        return Ok((q.clone(), r.clone()));
    }
    let mut positions = Vec::with_capacity(length);
    for i in 0..length {
        let p = pos + i + 1;
        #[allow(clippy::cast_precision_loss)]
        positions.push(p as f32);
    }
    let pos_t = backend.tensor_from_f32(&positions, &TensorShape::new(vec![1, length, 1, 1]))?;
    #[allow(clippy::cast_precision_loss)]
    let floor_t = backend.tensor_from_f32(&[floor as f32], &TensorShape::new(vec![1]))?;
    let ratio = backend.div(&pos_t, &floor_t)?;
    let one = backend.tensor_from_f32(&[1.0], &TensorShape::new(vec![1]))?;
    let clamped = backend.maximum(&ratio, &one)?;
    let logged = backend.log(&clamped)?;
    let scaled = backend.scale(&logged, alpha)?;
    let tau = backend.add(&one, &scaled)?;
    let q_f = backend.cast_f32(q)?;
    let q_out = backend.mul(&q_f, &tau)?;
    let q_out = backend.cast_like(&q_out, q)?;
    let r_f = backend.cast_f32(r)?;
    let r_out = backend.mul(&r_f, &tau)?;
    let r_out = backend.cast_like(&r_out, r)?;
    Ok((q_out, r_out))
}

/// Decode attention tensors produced by the compiled pre block.
pub struct DecodeAttentionPrepared {
    /// Head-major queries `[1, n_heads, 1, head_dim]`.
    pub q: Tensor,
    /// Head-major new keys `[1, n_kv, 1, head_dim]`.
    pub k_new: Tensor,
    /// Head-major new values `[1, n_kv, 1, head_dim]`.
    pub v_new: Tensor,
    /// Relative-bias features `[1, 1, n_heads, d_rel]`.
    pub r_ready: Tensor,
    /// Output gate `[1, 1, n_heads * head_dim]`.
    pub gate: Tensor,
    /// Per-head sinks `[n_heads]` in activation dtype.
    pub sinks: Tensor,
    /// Updated key convolution state.
    pub conv_k: Tensor,
    /// Updated value convolution state.
    pub conv_v: Tensor,
}

/// Raw pre-post-processing attention tensors consumed by the direct Metal slice.
pub struct DecodeAttentionRaw {
    /// Raw queries `[1, 1, n_heads, head_dim]`.
    pub q: Tensor,
    /// Post-convolution keys `[1, 1, n_kv, head_dim]`.
    pub k: Tensor,
    /// Post-convolution values `[1, 1, n_kv, head_dim]`.
    pub v: Tensor,
    /// Raw relative features `[1, 1, n_heads, d_rel]`.
    pub r: Tensor,
    /// Output gate `[1, 1, n_heads * head_dim]`.
    pub gate: Tensor,
    /// Per-head sinks `[n_heads]` in activation dtype.
    pub sinks: Tensor,
    /// Updated key convolution state.
    pub conv_k: Tensor,
    /// Updated value convolution state.
    pub conv_v: Tensor,
}

/// Decode-only attention projection + convolution block without QKV post-processing.
#[allow(clippy::too_many_arguments)]
pub fn attention_prepare_decode_raw(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    attn: &Inkling2AttentionWeights,
    xq: &Tensor,
    key_input: Option<&Tensor>,
    value_input: Option<&Tensor>,
    conv_k: &Tensor,
    conv_v: &Tensor,
    f32_ref: &Tensor,
) -> Result<DecodeAttentionRaw, ModelError> {
    let shape = xq.shape();
    let (batch, length, hidden) = match shape.as_slice() {
        [b, l, h] => (*b, *l, *h),
        _ => {
            return Err(ModelError::InvalidShape(format!(
                "attention expects [B, L, H], got {shape:?}"
            )));
        }
    };
    let b_i = i32::try_from(batch).map_err(|_| ModelError::InvalidShape("B overflow".into()))?;
    let l_i = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let key_input = key_input.unwrap_or(xq);
    let value_input = value_input.unwrap_or(xq);
    let dq = attn.n_heads * attn.head_dim;
    let dkv = attn.n_kv * attn.head_dim;
    let dr = attn.n_heads * attn.d_rel;
    let slice_last = |t: &Tensor, start: usize, end: usize| -> Result<Tensor, ModelError> {
        let s_i =
            i32::try_from(start).map_err(|_| ModelError::InvalidShape("split overflow".into()))?;
        let e_i =
            i32::try_from(end).map_err(|_| ModelError::InvalidShape("split overflow".into()))?;
        Ok(backend.slice(t, &[0, 0, s_i], &[1, l_i, e_i])?)
    };
    let (q_raw, k_raw_base, v_raw_base, r_raw, gate, sink_raw) = if attn.is_sliding {
        let has_distinct_kv = key_input.shape() != xq.shape()
            || value_input.shape() != xq.shape()
            || !std::ptr::eq(std::ptr::from_ref(key_input), std::ptr::from_ref(xq));
        if !has_distinct_kv && let Some(in_proj) = attn.in_proj.as_ref() {
            let all = in_proj.forward(backend, xq)?;
            let q = slice_last(&all, 0, dq)?;
            let k = slice_last(&all, dq, dq + dkv)?;
            let v = slice_last(&all, dq + dkv, dq + 2 * dkv)?;
            let r = slice_last(&all, dq + 2 * dkv, dq + 2 * dkv + dr)?;
            let g = slice_last(&all, dq + 2 * dkv + dr, dq + 2 * dkv + dr + dq)?;
            let sink = slice_last(
                &all,
                dq + 2 * dkv + dr + dq,
                dq + 2 * dkv + dr + dq + attn.n_heads,
            )?;
            (q, (k, None), (v, None), r, g, sink)
        } else {
            let q = attn.q_proj.forward(backend, xq)?;
            let k = attn.k_proj.forward(backend, key_input)?;
            let v = attn.v_proj.forward(backend, value_input)?;
            let tail = attn
                .tail_proj
                .as_ref()
                .ok_or_else(|| ModelError::MissingWeight("attn.tail_proj".into()))?
                .forward(backend, xq)?;
            let r = slice_last(&tail, 0, dr)?;
            let g = slice_last(&tail, dr, dr + dq)?;
            let sink = slice_last(&tail, dr + dq, dr + dq + attn.n_heads)?;
            (q, (k, None), (v, None), r, g, sink)
        }
    } else {
        let qf = attn.q_proj.forward(backend, xq)?;
        let q = slice_last(&qf, 0, dq)?;
        let r = slice_last(&qf, dq, dq + dr)?;
        let gate = slice_last(&qf, dq + dr, dq + dr + dq)?;
        let sink = slice_last(&qf, dq + dr + dq, dq + dr + dq + attn.n_heads)?;
        let kf = attn.k_proj.forward(backend, key_input)?;
        let k = slice_last(&kf, 0, dkv)?;
        let k_dyn = slice_last(&kf, dkv, dkv + attn.n_kv * cfg.sconv_kernel_size)?;
        let vf = attn.v_proj.forward(backend, value_input)?;
        let v = slice_last(&vf, 0, dkv)?;
        let v_dyn = slice_last(&vf, dkv, dkv + attn.n_kv * cfg.sconv_kernel_size)?;
        (q, (k, Some(k_dyn)), (v, Some(v_dyn)), r, gate, sink)
    };
    let sconv_scale = 1.0 / ((cfg.sconv_kernel_size as f32) + 1.0).sqrt();
    let dconv_scale = 1.0 / ((2.0 * cfg.sconv_kernel_size as f32) + 1.0).sqrt();
    let (k_pre, v_pre, conv_k_new, conv_v_new) = if attn.is_sliding {
        let k_conv_w = attn
            .k_conv
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.k_conv".into()))?;
        let v_conv_w = attn
            .v_conv
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.v_conv".into()))?;
        let k_base_t = k_raw_base.0;
        let v_base_t = v_raw_base.0;
        let (k_out, k_xp) = short_conv(
            backend,
            &k_base_t,
            k_conv_w,
            conv_k,
            sconv_scale,
            None,
            &k_base_t,
        )?;
        let (v_out, v_xp) = short_conv(
            backend,
            &v_base_t,
            v_conv_w,
            conv_v,
            sconv_scale,
            None,
            f32_ref,
        )?;
        (k_out, v_out, k_xp, v_xp)
    } else {
        let (k_base, k_dyn) = k_raw_base;
        let (v_base, v_dyn) = v_raw_base;
        let k_dyn = k_dyn.ok_or_else(|| ModelError::InvalidShape("full key dyn missing".into()))?;
        let v_dyn =
            v_dyn.ok_or_else(|| ModelError::InvalidShape("full value dyn missing".into()))?;
        let k_static = attn
            .k_static
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.k_static".into()))?;
        let v_static = attn
            .v_static
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.v_static".into()))?;
        let (k_out, k_xp) = dynamic_conv(
            backend,
            &k_base,
            &k_dyn,
            k_static,
            conv_k,
            attn.n_kv,
            dconv_scale,
            &k_base,
        )?;
        let (v_out, v_xp) = dynamic_conv(
            backend,
            &v_base,
            &v_dyn,
            v_static,
            conv_v,
            attn.n_kv,
            dconv_scale,
            f32_ref,
        )?;
        (k_out, v_out, k_xp, v_xp)
    };
    let nh_i = i32::try_from(attn.n_heads)
        .map_err(|_| ModelError::InvalidShape("heads overflow".into()))?;
    let nkv_i = i32::try_from(attn.n_kv)
        .map_err(|_| ModelError::InvalidShape("kv heads overflow".into()))?;
    let hd_i = i32::try_from(attn.head_dim)
        .map_err(|_| ModelError::InvalidShape("head_dim overflow".into()))?;
    let dr_i =
        i32::try_from(attn.d_rel).map_err(|_| ModelError::InvalidShape("d_rel overflow".into()))?;
    let q_4 = backend.reshape(&q_raw, &[b_i, l_i, nh_i, hd_i])?;
    let k_4 = backend.reshape(&k_pre, &[b_i, l_i, nkv_i, hd_i])?;
    let v_4 = backend.reshape(&v_pre, &[b_i, l_i, nkv_i, hd_i])?;
    let r_4 = backend.reshape(&r_raw, &[b_i, l_i, nh_i, dr_i])?;
    let sinks = backend.reshape(&sink_raw, &[nh_i])?;
    let sinks = backend.cast_like(&sinks, &q_4)?;
    let _ = hidden;
    Ok(DecodeAttentionRaw {
        q: q_4,
        k: k_4,
        v: v_4,
        r: r_4,
        gate,
        sinks,
        conv_k: conv_k_new,
        conv_v: conv_v_new,
    })
}

/// Decode-only attention projection + convolution + qkv post block (pure; no cache mutation).
#[allow(clippy::too_many_arguments)]
pub fn attention_prepare_decode(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    attn: &Inkling2AttentionWeights,
    xq: &Tensor,
    key_input: Option<&Tensor>,
    value_input: Option<&Tensor>,
    conv_k: &Tensor,
    conv_v: &Tensor,
    f32_ref: &Tensor,
) -> Result<DecodeAttentionPrepared, ModelError> {
    let raw = attention_prepare_decode_raw(
        backend,
        cfg,
        attn,
        xq,
        key_input,
        value_input,
        conv_k,
        conv_v,
        f32_ref,
    )?;
    let nh_i = i32::try_from(attn.n_heads)
        .map_err(|_| ModelError::InvalidShape("heads overflow".into()))?;
    let nkv_i = i32::try_from(attn.n_kv)
        .map_err(|_| ModelError::InvalidShape("kv heads overflow".into()))?;
    let hd_i = i32::try_from(attn.head_dim)
        .map_err(|_| ModelError::InvalidShape("head_dim overflow".into()))?;
    let dr_i =
        i32::try_from(attn.d_rel).map_err(|_| ModelError::InvalidShape("d_rel overflow".into()))?;
    let (q_ready, k_ready, v_ready, r_ready) = if cfg.use_value_norm_no_gamma {
        backend.inkling_qkv_post(
            &raw.q,
            &raw.k,
            &raw.v,
            &raw.r,
            &attn.q_scale,
            &attn.r_scale,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.rms_norm_eps,
            nh_i,
            nkv_i,
            hd_i,
            dr_i,
            xq,
        )?
    } else {
        let q_clip = l2_clip(
            backend,
            &raw.q,
            Some(&attn.q_scale),
            cfg.qk_l2_clip_threshold,
        )?;
        let k_clip = l2_clip(backend, &raw.k, None, cfg.qk_l2_clip_threshold)?;
        let v_norm = raw.v;
        let r_clip = l2_clip(
            backend,
            &raw.r,
            Some(&attn.r_scale),
            cfg.rel_l2_clip_threshold,
        )?;
        (q_clip, k_clip, v_norm, r_clip)
    };
    let q = transpose_heads(backend, &q_ready)?;
    let k_new = transpose_heads(backend, &k_ready)?;
    let v_new = transpose_heads(backend, &v_ready)?;
    Ok(DecodeAttentionPrepared {
        q,
        k_new,
        v_new,
        r_ready,
        gate: raw.gate,
        sinks: raw.sinks,
        conv_k: raw.conv_k,
        conv_v: raw.conv_v,
    })
}

/// Decode-only KV append + relative mask + SDPA (mutates KV cache).
pub fn attention_attend_decode(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    attn: &Inkling2AttentionWeights,
    prepared: &DecodeAttentionPrepared,
    cache: &mut Inkling2VisitCache,
) -> Result<Tensor, ModelError> {
    let max_keep_usize = if attn.is_sliding {
        cfg.sliding_window_size
    } else {
        0
    };
    let max_keep_i = i32::try_from(max_keep_usize)
        .map_err(|_| ModelError::InvalidShape("window overflow".into()))?;
    cache.unroll_ring(backend)?;
    let (k_all, v_all) = match (cache.keys.take(), cache.values.take()) {
        (Some(old_k), Some(old_v)) => backend.inkling_cache_append(
            &old_k,
            &prepared.k_new,
            &old_v,
            &prepared.v_new,
            max_keep_i,
        )?,
        _ => (prepared.k_new.clone(), prepared.v_new.clone()),
    };
    let s_usize = k_all
        .shape()
        .get(2)
        .copied()
        .ok_or_else(|| ModelError::InvalidShape("key cache missing S".into()))?;
    cache.keys = Some(k_all.clone());
    cache.values = Some(v_all.clone());
    let s_i = i32::try_from(s_usize).map_err(|_| ModelError::InvalidShape("S overflow".into()))?;
    let rel_extent = if attn.is_sliding {
        i32::try_from(cfg.sliding_window_size)
            .map_err(|_| ModelError::InvalidShape("rel_extent overflow".into()))?
    } else {
        i32::try_from(cfg.rel_extent)
            .map_err(|_| ModelError::InvalidShape("rel_extent overflow".into()))?
    };
    let rel_proj = backend.cast_like(&attn.rel_proj, &prepared.r_ready)?;
    let mask =
        backend.inkling_decode_mask(&prepared.r_ready, &rel_proj, s_i, rel_extent, &prepared.q)?;
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (attn.head_dim as f32).sqrt();
    Ok(backend.sdpa_additive_sinks(&prepared.q, &k_all, &v_all, scale, &mask, &prepared.sinks)?)
}

/// Runs one attention visit and updates convolution/KV cache state.
#[allow(clippy::too_many_arguments)]
pub fn attention_forward(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    attn: &Inkling2AttentionWeights,
    xq: &Tensor,
    key_input: Option<&Tensor>,
    value_input: Option<&Tensor>,
    cache: &mut Inkling2VisitCache,
    pos: usize,
    f32_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let shape = xq.shape();
    let (batch, length, hidden) = match shape.as_slice() {
        [b, l, h] => (*b, *l, *h),
        _ => {
            return Err(ModelError::InvalidShape(format!(
                "attention expects [B, L, H], got {shape:?}"
            )));
        }
    };
    let b_i = i32::try_from(batch).map_err(|_| ModelError::InvalidShape("B overflow".into()))?;
    let l_i = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let h_i = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    let key_input = key_input.unwrap_or(xq);
    let value_input = value_input.unwrap_or(xq);
    let l_i2 = i32::try_from(length).map_err(|_| ModelError::InvalidShape("L overflow".into()))?;
    let dq = attn.n_heads * attn.head_dim;
    let dkv = attn.n_kv * attn.head_dim;
    let dr = attn.n_heads * attn.d_rel;
    let slice_last = |t: &Tensor, start: usize, end: usize| -> Result<Tensor, ModelError> {
        let s_i =
            i32::try_from(start).map_err(|_| ModelError::InvalidShape("split overflow".into()))?;
        let e_i =
            i32::try_from(end).map_err(|_| ModelError::InvalidShape("split overflow".into()))?;
        Ok(backend.slice(t, &[0, 0, s_i], &[1, l_i2, e_i])?)
    };
    let (q_raw, k_raw_base, v_raw_base, r_raw, gate, sink_raw) = if attn.is_sliding {
        let has_distinct_kv = key_input.shape() != xq.shape()
            || value_input.shape() != xq.shape()
            || !std::ptr::eq(std::ptr::from_ref(key_input), std::ptr::from_ref(xq));
        if !has_distinct_kv && let Some(in_proj) = attn.in_proj.as_ref() {
            let all = in_proj.forward(backend, xq)?;
            let q = slice_last(&all, 0, dq)?;
            let k = slice_last(&all, dq, dq + dkv)?;
            let v = slice_last(&all, dq + dkv, dq + 2 * dkv)?;
            let r = slice_last(&all, dq + 2 * dkv, dq + 2 * dkv + dr)?;
            let g = slice_last(&all, dq + 2 * dkv + dr, dq + 2 * dkv + dr + dq)?;
            let sink = slice_last(
                &all,
                dq + 2 * dkv + dr + dq,
                dq + 2 * dkv + dr + dq + attn.n_heads,
            )?;
            (q, (k, None), (v, None), r, g, sink)
        } else {
            let q = attn.q_proj.forward(backend, xq)?;
            let k = attn.k_proj.forward(backend, key_input)?;
            let v = attn.v_proj.forward(backend, value_input)?;
            let tail = attn
                .tail_proj
                .as_ref()
                .ok_or_else(|| ModelError::MissingWeight("attn.tail_proj".into()))?
                .forward(backend, xq)?;
            let r = slice_last(&tail, 0, dr)?;
            let g = slice_last(&tail, dr, dr + dq)?;
            let sink = slice_last(&tail, dr + dq, dr + dq + attn.n_heads)?;
            (q, (k, None), (v, None), r, g, sink)
        }
    } else {
        let qf = attn.q_proj.forward(backend, xq)?;
        let q = slice_last(&qf, 0, dq)?;
        let r = slice_last(&qf, dq, dq + dr)?;
        let gate = slice_last(&qf, dq + dr, dq + dr + dq)?;
        let sink = slice_last(&qf, dq + dr + dq, dq + dr + dq + attn.n_heads)?;
        let kf = attn.k_proj.forward(backend, key_input)?;
        let k = slice_last(&kf, 0, dkv)?;
        let k_dyn = slice_last(&kf, dkv, dkv + attn.n_kv * cfg.sconv_kernel_size)?;
        let vf = attn.v_proj.forward(backend, value_input)?;
        let v = slice_last(&vf, 0, dkv)?;
        let v_dyn = slice_last(&vf, dkv, dkv + attn.n_kv * cfg.sconv_kernel_size)?;
        (q, (k, Some(k_dyn)), (v, Some(v_dyn)), r, gate, sink)
    };
    let sconv_scale = 1.0 / ((cfg.sconv_kernel_size as f32) + 1.0).sqrt();
    let dconv_scale = 1.0 / ((2.0 * cfg.sconv_kernel_size as f32) + 1.0).sqrt();

    let (k_pre, v_pre) = if attn.is_sliding {
        let k_conv_w = attn
            .k_conv
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.k_conv".into()))?;
        let v_conv_w = attn
            .v_conv
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.v_conv".into()))?;
        let k_base_t = k_raw_base.0;
        let v_base_t = v_raw_base.0;
        let (k_out, k_xp) = short_conv(
            backend,
            &k_base_t,
            k_conv_w,
            &cache.conv[0],
            sconv_scale,
            None,
            &k_base_t,
        )?;
        cache.conv[0] = k_xp;
        let (v_out, v_xp) = short_conv(
            backend,
            &v_base_t,
            v_conv_w,
            &cache.conv[1],
            sconv_scale,
            None,
            f32_ref,
        )?;
        cache.conv[1] = v_xp;
        (k_out, v_out)
    } else {
        let (k_base, k_dyn) = k_raw_base;
        let (v_base, v_dyn) = v_raw_base;
        let k_dyn = k_dyn.ok_or_else(|| ModelError::InvalidShape("full key dyn missing".into()))?;
        let v_dyn =
            v_dyn.ok_or_else(|| ModelError::InvalidShape("full value dyn missing".into()))?;
        let k_static = attn
            .k_static
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.k_static".into()))?;
        let v_static = attn
            .v_static
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("attn.v_static".into()))?;
        let (k_out, k_xp) = dynamic_conv(
            backend,
            &k_base,
            &k_dyn,
            k_static,
            &cache.conv[0],
            attn.n_kv,
            dconv_scale,
            &k_base,
        )?;
        cache.conv[0] = k_xp;
        let (v_out, v_xp) = dynamic_conv(
            backend,
            &v_base,
            &v_dyn,
            v_static,
            &cache.conv[1],
            attn.n_kv,
            dconv_scale,
            f32_ref,
        )?;
        cache.conv[1] = v_xp;
        (k_out, v_out)
    };

    let nh_i = i32::try_from(attn.n_heads)
        .map_err(|_| ModelError::InvalidShape("heads overflow".into()))?;
    let nkv_i = i32::try_from(attn.n_kv)
        .map_err(|_| ModelError::InvalidShape("kv heads overflow".into()))?;
    let hd_i = i32::try_from(attn.head_dim)
        .map_err(|_| ModelError::InvalidShape("head_dim overflow".into()))?;
    let dr_i =
        i32::try_from(attn.d_rel).map_err(|_| ModelError::InvalidShape("d_rel overflow".into()))?;
    let dq_i = i32::try_from(attn.n_heads * attn.head_dim)
        .map_err(|_| ModelError::InvalidShape("dq overflow".into()))?;
    let dkv_i = i32::try_from(attn.n_kv * attn.head_dim)
        .map_err(|_| ModelError::InvalidShape("dkv overflow".into()))?;

    let q_4 = backend.reshape(&q_raw, &[b_i, l_i, nh_i, hd_i])?;
    let k_4 = backend.reshape(&k_pre, &[b_i, l_i, nkv_i, hd_i])?;
    let v_4 = backend.reshape(&v_pre, &[b_i, l_i, nkv_i, hd_i])?;
    let r_4 = backend.reshape(&r_raw, &[b_i, l_i, nh_i, dr_i])?;

    let needs_tau = !attn.is_sliding
        && cfg
            .log_scaling_n_floor
            .is_some_and(|floor| pos.saturating_add(length) > floor);
    let (q_ready, k_ready, v_ready, r_ready) = if cfg.use_value_norm_no_gamma && !needs_tau {
        backend.inkling_qkv_post(
            &q_4,
            &k_4,
            &v_4,
            &r_4,
            &attn.q_scale,
            &attn.r_scale,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.rms_norm_eps,
            nh_i,
            nkv_i,
            hd_i,
            dr_i,
            xq,
        )?
    } else {
        let q_clip = l2_clip(backend, &q_4, Some(&attn.q_scale), cfg.qk_l2_clip_threshold)?;
        let k_clip = l2_clip(backend, &k_4, None, cfg.qk_l2_clip_threshold)?;
        let v_norm = if cfg.use_value_norm_no_gamma {
            let v_f = backend.cast_f32(&v_4)?;
            let v_n = backend.rms_norm_none(&v_f, cfg.rms_norm_eps)?;
            backend.cast_like(&v_n, xq)?
        } else {
            v_4
        };
        let r_clip = l2_clip(
            backend,
            &r_4,
            Some(&attn.r_scale),
            cfg.rel_l2_clip_threshold,
        )?;
        if !attn.is_sliding
            && let Some(floor) = cfg.log_scaling_n_floor
            && pos.saturating_add(length) > floor
        {
            let (q_tau, r_tau) = apply_log_tau(
                backend,
                &q_clip,
                &r_clip,
                pos,
                length,
                floor,
                cfg.log_scaling_alpha,
            )?;
            (q_tau, k_clip, v_norm, r_tau)
        } else {
            (q_clip, k_clip, v_norm, r_clip)
        }
    };

    let q = transpose_heads(backend, &q_ready)?;
    let k_new = transpose_heads(backend, &k_ready)?;
    let v_new = transpose_heads(backend, &v_ready)?;
    let max_keep_usize = if attn.is_sliding {
        cfg.sliding_window_size
            .saturating_sub(1)
            .saturating_add(length)
    } else {
        0
    };
    let max_keep_i = i32::try_from(max_keep_usize)
        .map_err(|_| ModelError::InvalidShape("window overflow".into()))?;
    cache.unroll_ring(backend)?;
    let (k_all, v_all) = match (cache.keys.take(), cache.values.take()) {
        (Some(old_k), Some(old_v)) => {
            backend.inkling_cache_append(&old_k, &k_new, &old_v, &v_new, max_keep_i)?
        }
        _ => (k_new, v_new),
    };
    let s_usize = k_all
        .shape()
        .get(2)
        .copied()
        .ok_or_else(|| ModelError::InvalidShape("key cache missing S".into()))?;
    cache.keys = Some(k_all.clone());
    cache.values = Some(v_all.clone());
    let k_all = &k_all;
    let v_all = &v_all;
    let _ = pos;
    let window = if attn.is_sliding {
        i32::try_from(cfg.sliding_window_size)
            .map_err(|_| ModelError::InvalidShape("window overflow".into()))?
    } else {
        0
    };
    let rel_extent = if attn.is_sliding {
        i32::try_from(cfg.sliding_window_size)
            .map_err(|_| ModelError::InvalidShape("rel_extent overflow".into()))?
    } else {
        i32::try_from(cfg.rel_extent)
            .map_err(|_| ModelError::InvalidShape("rel_extent overflow".into()))?
    };
    let rel_proj = backend.cast_like(&attn.rel_proj, &r_ready)?;
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (attn.head_dim as f32).sqrt();
    let out = if length == 1 {
        let s_i =
            i32::try_from(s_usize).map_err(|_| ModelError::InvalidShape("S overflow".into()))?;
        let mask = backend.inkling_decode_mask(&r_ready, &rel_proj, s_i, rel_extent, &q)?;
        let sinks = backend.reshape(&sink_raw, &[nh_i])?;
        let sinks = backend.cast_like(&sinks, &q)?;
        backend.sdpa_additive_sinks(&q, k_all, v_all, scale, &mask, &sinks)?
    } else {
        let mask = backend.inkling_banded_mask(&r_ready, &rel_proj, k_all, window, rel_extent)?;
        let sink = backend.transpose(&sink_raw, &[0, 2, 1])?; // [B, H, L]
        let sink = backend.expand_dims(&sink, -1)?; // [B, H, L, 1]
        let sink = backend.cast_like(&sink, &mask)?;
        let mask = backend.concat2(&sink, &mask, -1)?;
        let zero_k = backend.zeros_like_dtype(&[b_i, nkv_i, 1, hd_i], k_all)?;
        let zero_v = backend.zeros_like_dtype(&[b_i, nkv_i, 1, hd_i], v_all)?;
        let k_cat = backend.concat2(&zero_k, k_all, 2)?;
        let v_cat = backend.concat2(&zero_v, v_all, 2)?;
        backend.sdpa_additive_mask(&q, &k_cat, &v_cat, scale, &mask)?
    };
    let gated = backend.inkling_output_gate(&out, &gate, &gate)?;
    let _ = (b_i, l_i, h_i, dq_i, dkv_i, attn.window, attn.rel_extent);
    attn.o_proj.forward(backend, &gated)
}
