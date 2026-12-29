//! Generic MLX ops used by the first-party Inkling 2 execution path.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::tensor::{Tensor, unpack_pair, unpack_quad};

impl MlxBackend {
    /// Weightless RMS normalization (`mx::fast::rms_norm(x, nullopt, eps)`).
    pub fn rms_norm_none(&self, input: &Tensor, eps: f32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rms_norm_none(&input.inner, eps)?))
    }

    /// Element-wise `tanh`.
    pub fn tanh(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_tanh(&tensor.inner)?))
    }

    /// Element-wise natural logarithm.
    pub fn log(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_log(&tensor.inner)?))
    }

    /// Element-wise square root.
    pub fn sqrt(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sqrt(&tensor.inner)?))
    }

    /// Element-wise maximum with MLX broadcasting.
    pub fn maximum(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_maximum(&a.inner, &b.inner)?))
    }

    /// Element-wise minimum with MLX broadcasting.
    pub fn minimum(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_minimum(&a.inner, &b.inner)?))
    }

    /// Element-wise select `cond ? a : b`.
    pub fn where_cond(
        &self,
        cond: &Tensor,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_where(
            &cond.inner,
            &a.inner,
            &b.inner,
        )?))
    }

    /// Creates an `i32` arange `[start, stop)` with `step`.
    pub fn arange_i32(&self, start: i32, end: i32, step: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_arange_i32(start, end, step)?))
    }

    /// Returns the first `k` indices from `argpartition(arr, k - 1, axis=-1)` as `uint32`.
    pub fn topk_indices_first(&self, tensor: &Tensor, k: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_topk_indices_first(
            &tensor.inner,
            k,
        )?))
    }

    /// Builds Inkling 2's banded additive relative-position mask `[B, H, L, S]`.
    pub fn banded_mask(
        &self,
        rel: &Tensor,
        proj: &Tensor,
        q_offset: i32,
        total_keys: i32,
        sliding: i32,
        rel_extent: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_banded_mask(
            &rel.inner,
            &proj.inner,
            q_offset,
            total_keys,
            sliding,
            rel_extent,
        )?))
    }

    /// Fused scaled-dot-product attention with an additive (relative + sink) mask.
    pub fn sdpa_additive_mask(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        mask: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sdpa_additive_mask(
            &q.inner,
            &k.inner,
            &v.inner,
            scale,
            &mask.inner,
        )?))
    }
    /// Fused Inkling depthwise short convolution with residual and next state.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_short_conv(
        &self,
        x: &Tensor,
        weight: &Tensor,
        state: &Tensor,
        residual: Option<&Tensor>,
        scale: f32,
        out_dtype_ref: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let residual_ref = residual.unwrap_or(x);
        let pair = raw::op_inkling_short_conv(
            &x.inner,
            &weight.inner,
            &state.inner,
            &residual_ref.inner,
            residual.is_some(),
            scale,
            &out_dtype_ref.inner,
        )?;
        unpack_pair(pair)
    }

    /// Fused Inkling dynamic short convolution with per-token taps and next state.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_dynamic_conv(
        &self,
        x: &Tensor,
        dynamic: &Tensor,
        static_w: &Tensor,
        state: &Tensor,
        heads: i32,
        scale: f32,
        out_dtype_ref: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let pair = raw::op_inkling_dynamic_conv(
            &x.inner,
            &dynamic.inner,
            &static_w.inner,
            &state.inner,
            heads,
            scale,
            &out_dtype_ref.inner,
        )?;
        unpack_pair(pair)
    }

    /// Fused Inkling L2 clip with optional per-head scale.
    pub fn inkling_l2_clip(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        threshold: f32,
        heads: i32,
    ) -> Result<Tensor, BackendError> {
        let scale_ref = scale.unwrap_or(x);
        Ok(Tensor::from_raw(raw::op_inkling_l2_clip(
            &x.inner,
            &scale_ref.inner,
            scale.is_some(),
            threshold,
            heads,
        )?))
    }

    /// Fused softcapped SwiGLU activation over a 4D gate/up pair.
    pub fn inkling_softcapped_swiglu(
        &self,
        gate: &Tensor,
        up: &Tensor,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_softcapped_swiglu(
            &gate.inner,
            &up.inner,
            gate_cap,
            up_cap,
        )?))
    }

    /// Fused attention-residual depth softmax mixing.
    pub fn inkling_attn_res_mix(
        &self,
        blocks: &Tensor,
        partial: &Tensor,
        query: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_attn_res_mix(
            &blocks.inner,
            &partial.inner,
            &query.inner,
        )?))
    }

    /// Fused Inkling banded additive relative-position mask kernel.
    pub fn inkling_banded_mask(
        &self,
        rel: &Tensor,
        proj: &Tensor,
        shape_ref: &Tensor,
        sliding: i32,
        rel_extent: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_banded_mask(
            &rel.inner,
            &proj.inner,
            &shape_ref.inner,
            sliding,
            rel_extent,
        )?))
    }

    /// Additive-mask SDPA with per-head sinks.
    pub fn sdpa_additive_sinks(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        mask: &Tensor,
        sinks: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sdpa_additive_sinks(
            &q.inner,
            &k.inner,
            &v.inner,
            scale,
            &mask.inner,
            &sinks.inner,
        )?))
    }

    /// Flips a tensor along `axis`.
    pub fn flip(&self, tensor: &Tensor, axis: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_flip(&tensor.inner, axis)?))
    }

    /// Fused loop-controller input normalization (x + message -> `[B, L, 2H]`).
    pub fn inkling_mix_inputs(
        &self,
        x: &Tensor,
        message: &Tensor,
        out_dtype_ref: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_mix_inputs(
            &x.inner,
            &message.inner,
            &out_dtype_ref.inner,
            eps,
        )?))
    }

    /// Fused loop-controller blend + RMSNorm + cast.
    pub fn inkling_mix_blend(
        &self,
        gates: &Tensor,
        x: &Tensor,
        message: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
        out_dtype_ref: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_mix_blend(
            &gates.inner,
            &x.inner,
            &message.inner,
            &norm_weight.inner,
            eps,
            &out_dtype_ref.inner,
        )?))
    }
    /// Fused decode loop-controller down projection (unit-RMS + BF16 down matmul).
    pub fn inkling_loop_down(
        &self,
        x: &Tensor,
        message: &Tensor,
        down: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_loop_down(
            &x.inner,
            &message.inner,
            &down.inner,
            eps,
        )?))
    }

    /// Fused decode loop-controller gate projection + blend + RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_loop_gates_blend(
        &self,
        low: &Tensor,
        x: &Tensor,
        message: &Tensor,
        fg: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
        out_dtype_ref: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_loop_gates_blend(
            &low.inner,
            &x.inner,
            &message.inner,
            &fg.inner,
            &norm_weight.inner,
            eps,
            &out_dtype_ref.inner,
        )?))
    }

    /// Fused Inkling attention output gate (transpose + sigmoid gate + cast).
    pub fn inkling_output_gate(
        &self,
        out: &Tensor,
        gate: &Tensor,
        out_dtype_ref: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_output_gate(
            &out.inner,
            &gate.inner,
            &out_dtype_ref.inner,
        )?))
    }

    /// Fused Inkling router: sigmoid + bias + top-k + normalized route weights.
    pub fn inkling_route_topk(
        &self,
        logits: &Tensor,
        bias: &Tensor,
        route_scale: f32,
        top_k: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_inkling_route_topk(
            &logits.inner,
            &bias.inner,
            route_scale,
            top_k,
        )?)
    }

    /// Fused Inkling MoE split + optional NVFP4 scale + softcapped SwiGLU.
    pub fn inkling_moe_swiglu(
        &self,
        gate_up: &Tensor,
        indices: &Tensor,
        global_scale: &Tensor,
        gate_cap: f32,
        up_cap: f32,
        inter: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_moe_swiglu(
            &gate_up.inner,
            &indices.inner,
            &global_scale.inner,
            gate_cap,
            up_cap,
            inter,
        )?))
    }

    /// Fused decode MoE weighted sum + post-MLP short convolution + residual.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_moe_short_conv(
        &self,
        z: &Tensor,
        weights: &Tensor,
        indices: &Tensor,
        down_global_scale: &Tensor,
        conv_w: &Tensor,
        state: &Tensor,
        residual: &Tensor,
        scale: f32,
        out_dtype_ref: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_inkling_moe_short_conv(
            &z.inner,
            &weights.inner,
            &indices.inner,
            &down_global_scale.inner,
            &conv_w.inner,
            &state.inner,
            &residual.inner,
            scale,
            &out_dtype_ref.inner,
        )?)
    }

    /// Fused decode relative-bias mask `[1, H, 1, S]` from `rel [B, L, H, D]`.
    pub fn inkling_decode_mask(
        &self,
        rel: &Tensor,
        proj: &Tensor,
        total_keys: i32,
        rel_extent: i32,
        out_dtype_ref: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_decode_mask(
            &rel.inner,
            &proj.inner,
            total_keys,
            rel_extent,
            &out_dtype_ref.inner,
        )?))
    }

    /// Fused Inkling attention post-processing: q/k/r L2 clip + v unit RMS.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_qkv_post(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        r: &Tensor,
        q_scale: &Tensor,
        r_scale: &Tensor,
        qk_clip: f32,
        r_clip: f32,
        eps: f32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        d_rel: i32,
        out_dtype_ref: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), BackendError> {
        unpack_quad(raw::op_inkling_qkv_post(
            &q.inner,
            &k.inner,
            &v.inner,
            &r.inner,
            &q_scale.inner,
            &r_scale.inner,
            qk_clip,
            r_clip,
            eps,
            n_heads,
            n_kv,
            head_dim,
            d_rel,
            &out_dtype_ref.inner,
        )?)
    }

    /// Fused attention-residual mixing with unit-RMS partial computed in-kernel
    /// and blocks passed as up to seven separate tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_attn_res(
        &self,
        blocks: &[Tensor],
        partial: &Tensor,
        query: &Tensor,
        norm_weight: Option<&Tensor>,
        eps: f32,
        out_dtype_ref: Option<&Tensor>,
    ) -> Result<Tensor, BackendError> {
        let nb = i32::try_from(blocks.len())
            .map_err(|_| BackendError::InvalidShape("attn_res block count overflow".into()))?;
        let q = i32::try_from(query.shape().first().copied().unwrap_or(0))
            .map_err(|_| BackendError::InvalidShape("attn_res query overflow".into()))?;
        let dummy = partial;
        let get = |i: usize| blocks.get(i).unwrap_or(dummy);
        let norm_ref = norm_weight.unwrap_or(partial);
        let out_ref = out_dtype_ref.unwrap_or(partial);
        Ok(Tensor::from_raw(raw::op_inkling_attn_res(
            &get(0).inner,
            &get(1).inner,
            &get(2).inner,
            &get(3).inner,
            &get(4).inner,
            &get(5).inner,
            &get(6).inner,
            &partial.inner,
            &query.inner,
            &norm_ref.inner,
            norm_weight.is_some(),
            eps,
            nb,
            q,
            &out_ref.inner,
        )?))
    }

    /// Decode-only NVFP4/MXFP8 expert gather matching MLX's unsorted pair arithmetic.
    pub fn inkling_expert_gather(
        &self,
        x: &Tensor,
        weight: &Tensor,
        scales: &Tensor,
        rhs_indices: &Tensor,
        lhs_div: i32,
        bits: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_expert_gather(
            &x.inner,
            &weight.inner,
            &scales.inner,
            &rhs_indices.inner,
            lhs_div,
            bits,
        )?))
    }

    /// Fused K/V cache append (with optional sliding-window trim) in one launch.
    pub fn inkling_cache_append(
        &self,
        old_k: &Tensor,
        new_k: &Tensor,
        old_v: &Tensor,
        new_v: &Tensor,
        max_keep: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_inkling_cache_append(
            &old_k.inner,
            &new_k.inner,
            &old_v.inner,
            &new_v.inner,
            max_keep,
        )?)
    }

    /// Batched decode loop-controller down projection for the q/k/v parts.
    pub fn inkling_mix_down3(
        &self,
        mixed: &Tensor,
        messages: &Tensor,
        down: &Tensor,
        eps: f32,
        qx: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_mix_down3(
            &mixed.inner,
            &messages.inner,
            &down.inner,
            eps,
            qx,
        )?))
    }

    /// Coalesced loop-controller gate projections `[n,1,L,2H]` FP32.
    pub fn inkling_mix_gates_n(&self, low: &Tensor, fg: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_mix_gates_n(
            &low.inner, &fg.inner,
        )?))
    }

    /// Loop-controller blend + RMSNorm from precomputed gates.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_mix_out_n(
        &self,
        gates: &Tensor,
        mixed: &Tensor,
        messages: &Tensor,
        norms: &Tensor,
        eps: f32,
        out_dtype_ref: &Tensor,
        qx: i32,
        m0: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_inkling_mix_out_n(
            &gates.inner,
            &mixed.inner,
            &messages.inner,
            &norms.inner,
            eps,
            &out_dtype_ref.inner,
            qx,
            m0,
        )?))
    }
    /// Fused decode MoE gate/up gather + NVFP4 scale + softcapped SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_expert_gate_up_swiglu(
        &self,
        x: &Tensor,
        weight: &Tensor,
        scales: &Tensor,
        rhs_indices: &Tensor,
        global_scale: Option<&Tensor>,
        lhs_div: i32,
        bits: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<Tensor, BackendError> {
        let gs_ref = global_scale.unwrap_or(scales);
        Ok(Tensor::from_raw(raw::op_inkling_expert_gate_up_swiglu(
            &x.inner,
            &weight.inner,
            &scales.inner,
            &rhs_indices.inner,
            &gs_ref.inner,
            global_scale.is_some(),
            lhs_div,
            bits,
            gate_cap,
            up_cap,
        )?))
    }
}
