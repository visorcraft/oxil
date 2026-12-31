//! Compiled decode pre/post traces and C++ orchestrated runner.

use oxil_backend::{BackendError, DecodeRunner, MlxBackend, Tensor, compile_fn};

use crate::ModelError;
use crate::config::Inkling2LoopConfig;

use super::attention::{
    DecodeAttentionPrepared, attention_attend_decode, attention_prepare_decode,
    attention_prepare_decode_raw,
};
use super::cache::{Inkling2Cache, Inkling2VisitCache};
use super::model::{
    Inkling2Model, apply_norm, slice_message_part, slice_query_part, slice_stacked_part,
};
use super::weights::{
    Inkling2LayerWeights, attn_res_mix_unit, attn_res_mix_unit_norm, mix_message_normed,
    mix_message_normed_decode, moe_routes_decode, short_conv, unit_rms,
};

fn model_to_backend(err: &ModelError) -> BackendError {
    BackendError::InvalidShape(format!("{err:?}"))
}

#[allow(clippy::too_many_arguments)]
fn decode_pre_compute(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    layer: &Inkling2LayerWeights,
    f32_ref: &Tensor,
    inputs: &[Tensor],
    nblocks: usize,
    has_messages: bool,
    direct_attn: bool,
) -> Result<Vec<Tensor>, ModelError> {
    let h = &inputs[0];
    let mut idx = 1;
    let blocks: Vec<Tensor> = inputs[idx..idx + nblocks].to_vec();
    idx += nblocks;
    let messages = if has_messages {
        let m = &inputs[idx];
        idx += 1;
        Some(m)
    } else {
        None
    };
    let conv_k = &inputs[idx];
    let conv_v = &inputs[idx + 1];
    let length = 1usize;
    let hidden = cfg.hidden_size;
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
                backend, &blocks, h, query, norm, 1e-6, h, hidden,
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
        Some(attn_res_mix_unit(backend, &blocks, h, query, 1e-6, hidden)?)
    } else {
        None
    };
    let (xq, xk, xv) = if let Some(messages) = messages {
        let controllers = layer
            .controllers
            .as_ref()
            .ok_or_else(|| ModelError::MissingWeight("loop controllers".into()))?;
        let mixed = mixed
            .as_ref()
            .ok_or_else(|| ModelError::InvalidShape("layer 0 cannot carry messages".into()))?;
        let q_count = mixed.shape().get(2).copied().unwrap_or(1);
        if let (Some(down3), Some(fg3), Some(norms3)) = (
            layer.controller_down3.as_ref(),
            layer.controller_fg3.as_ref(),
            layer.controller_norms3.as_ref(),
        ) {
            let q_i = i32::try_from(q_count)
                .map_err(|_| ModelError::InvalidShape("Q overflow".into()))?;
            let low = backend.inkling_mix_down3(mixed, messages, down3, cfg.rms_norm_eps, q_i)?;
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
            let norms: [&Tensor; 3] = if layer.is_sliding {
                let norm = layer
                    .input_norm
                    .as_ref()
                    .ok_or_else(|| ModelError::MissingWeight("input_layernorm".into()))?;
                [norm, norm, norm]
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
    } else if let Some(q) = pre_normed_q {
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
    };
    if direct_attn {
        let raw = attention_prepare_decode_raw(
            backend,
            cfg,
            &layer.attn,
            &xq,
            xk.as_ref(),
            xv.as_ref(),
            conv_k,
            conv_v,
            f32_ref,
        )?;
        let mut out = vec![
            raw.q, raw.k, raw.v, raw.r, raw.gate, raw.sinks, raw.conv_k, raw.conv_v,
        ];
        if let Some(hn) = h_n {
            out.push(hn);
        }
        return Ok(out);
    }
    let prepared = attention_prepare_decode(
        backend,
        cfg,
        &layer.attn,
        &xq,
        xk.as_ref(),
        xv.as_ref(),
        conv_k,
        conv_v,
        f32_ref,
    )?;
    let mut out = vec![
        prepared.q,
        prepared.k_new,
        prepared.v_new,
        prepared.r_ready,
        prepared.gate,
        prepared.sinks,
        prepared.conv_k,
        prepared.conv_v,
    ];
    if let Some(hn) = h_n {
        out.push(hn);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_post_compute(
    backend: &MlxBackend,
    cfg: &Inkling2LoopConfig,
    layer: &Inkling2LayerWeights,
    f32_ref: &Tensor,
    inputs: &[Tensor],
    nblocks: usize,
    has_messages: bool,
    skip_output_gate: bool,
) -> Result<Vec<Tensor>, ModelError> {
    let out_sdpa = &inputs[0];
    let gate = &inputs[1];
    let h = &inputs[2];
    let mut idx = 3;
    let blocks: Vec<Tensor> = inputs[idx..idx + nblocks].to_vec();
    idx += nblocks;
    let messages = if has_messages {
        let m = &inputs[idx];
        idx += 1;
        Some(m)
    } else {
        None
    };
    let conv2 = &inputs[idx];
    let conv3 = &inputs[idx + 1];
    let length = 1usize;
    let hidden = cfg.hidden_size;
    let sconv_scale =
        1.0 / (f32::from(u16::try_from(cfg.sconv_kernel_size).unwrap_or(u16::MAX)) + 1.0).sqrt();
    let gated = if skip_output_gate {
        out_sdpa.clone()
    } else {
        backend.inkling_output_gate(out_sdpa, gate, gate)?
    };
    let attn_out = layer.attn.o_proj.forward(backend, &gated)?;
    let residual_opt = if layer.is_block_boundary {
        None
    } else {
        Some(h)
    };
    let (residual, conv2_new) = short_conv(
        backend,
        &attn_out,
        &layer.attn_conv,
        conv2,
        sconv_scale,
        residual_opt,
        f32_ref,
    )?;
    let x_mlp = if let Some(messages) = messages {
        let mlp_mix = attn_res_mix_unit(
            backend,
            &blocks,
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
        attn_res_mix_unit_norm(
            backend,
            &blocks,
            &residual,
            &layer.mlp_input_query,
            &layer.post_attention_norm,
            1e-6,
            h,
            hidden,
        )?
    };
    let routes = moe_routes_decode(backend, &x_mlp, &layer.mlp, cfg.intermediate_size)?;
    let gs_ref = routes.down_global_scale.as_ref().unwrap_or(&routes.z);
    let (h_out, conv3_new) = backend.inkling_moe_short_conv(
        &routes.z,
        &routes.weights,
        &routes.indices,
        gs_ref,
        &layer.mlp_conv,
        conv3,
        &residual,
        sconv_scale,
        h,
    )?;
    Ok(vec![h_out, conv2_new, conv3_new])
}

impl Inkling2Model {
    fn ensure_compiled_pre(
        &self,
        layer: &Inkling2LayerWeights,
        nblocks: usize,
        has_messages: bool,
        direct_attn: bool,
    ) -> Result<(), ModelError> {
        let key = (layer.index, has_messages, nblocks, direct_attn);
        if self.compiled_pre.borrow().contains_key(&key) {
            return Ok(());
        }
        let backend = self.backend.clone();
        let cfg = self.config.clone();
        let layer_c = layer.clone();
        let f32_ref = self.f32_ref.clone();
        let compiled = compile_fn(move |inps| {
            decode_pre_compute(
                &backend,
                &cfg,
                &layer_c,
                &f32_ref,
                &inps,
                nblocks,
                has_messages,
                direct_attn,
            )
            .map_err(|err| model_to_backend(&err))
        })?;
        self.compiled_pre.borrow_mut().insert(key, compiled);
        Ok(())
    }

    fn ensure_compiled_post(
        &self,
        layer: &Inkling2LayerWeights,
        nblocks: usize,
        has_messages: bool,
        skip_output_gate: bool,
    ) -> Result<(), ModelError> {
        let key = (layer.index, has_messages, nblocks, skip_output_gate);
        if self.compiled_post.borrow().contains_key(&key) {
            return Ok(());
        }
        let backend = self.backend.clone();
        let cfg = self.config.clone();
        let layer_c = layer.clone();
        let f32_ref = self.f32_ref.clone();
        let compiled = compile_fn(move |inps| {
            decode_post_compute(
                &backend,
                &cfg,
                &layer_c,
                &f32_ref,
                &inps,
                nblocks,
                has_messages,
                skip_output_gate,
            )
            .map_err(|err| model_to_backend(&err))
        })?;
        self.compiled_post.borrow_mut().insert(key, compiled);
        Ok(())
    }

    /// Calls (compiling lazily) the fixed-shape decode pre-attention trace.
    fn run_compiled_pre(
        &self,
        layer: &Inkling2LayerWeights,
        inputs: &[&Tensor],
        nblocks: usize,
        has_messages: bool,
        direct_attn: bool,
    ) -> Result<Vec<Tensor>, ModelError> {
        self.ensure_compiled_pre(layer, nblocks, has_messages, direct_attn)?;
        let key = (layer.index, has_messages, nblocks, direct_attn);
        let map = self.compiled_pre.borrow();
        let compiled = map
            .get(&key)
            .ok_or_else(|| ModelError::InvalidShape("missing compiled pre".into()))?;
        Ok(compiled.call(inputs)?)
    }

    /// Calls (compiling lazily) the fixed-shape decode post-attention trace.
    fn run_compiled_post(
        &self,
        layer: &Inkling2LayerWeights,
        inputs: &[&Tensor],
        nblocks: usize,
        has_messages: bool,
        skip_output_gate: bool,
    ) -> Result<Vec<Tensor>, ModelError> {
        self.ensure_compiled_post(layer, nblocks, has_messages, skip_output_gate)?;
        let key = (layer.index, has_messages, nblocks, skip_output_gate);
        let map = self.compiled_post.borrow();
        let compiled = map
            .get(&key)
            .ok_or_else(|| ModelError::InvalidShape("missing compiled post".into()))?;
        Ok(compiled.call(inputs)?)
    }

    fn build_decode_runner(&self) -> Result<Option<(DecodeRunner, Vec<usize>, bool)>, ModelError> {
        let cfg = &self.config;
        let schedule = cfg.layer_schedule();
        let core_start = cfg
            .loop_config
            .as_ref()
            .map_or(cfg.num_hidden_layers, |l| l.core_start);
        let core_end = cfg.loop_config.as_ref().map_or(0, |l| l.core_end);
        let direct_requested = oxil_backend::oxil_metal::inkling::direct_enabled();
        let direct_supported = direct_requested
            && self.weights.layers.iter().all(|layer| {
                let a = &layer.attn;
                a.head_dim == 128
                    && a.d_rel == 16
                    && a.n_heads > 0
                    && a.n_kv > 0
                    && a.n_heads.is_multiple_of(a.n_kv)
                    && a.n_heads <= 64
                    && a.rel_extent <= 1024
                    && (!a.is_sliding || a.window <= 1024)
            });
        let direct = direct_supported;
        let mut runner = DecodeRunner::new(cfg.hidden_size, core_start, core_end, 1e-6)?;
        runner.set_config(
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.log_scaling_n_floor,
            cfg.log_scaling_alpha,
            direct,
        )?;
        for layer in &self.weights.layers {
            let attn = &layer.attn;
            if let Some(query) = layer.loop_message_query.as_ref()
                && query.shape().first() != Some(&4)
            {
                return Ok(None);
            }
            let rel_extent = if layer.is_sliding {
                cfg.sliding_window_size
            } else {
                cfg.rel_extent
            };
            runner.set_layer(
                layer.index,
                layer.is_sliding,
                layer.is_block_boundary,
                attn.n_heads,
                attn.n_kv,
                attn.head_dim,
                attn.d_rel,
                attn.window,
                rel_extent,
                &attn.q_scale,
                &attn.r_scale,
                &attn.rel_proj,
                layer.loop_message_query.as_ref(),
            )?;
        }
        runner.set_final(&self.weights.final_input_query, &self.weights.norm);
        let mut blocks_len = 0usize;
        let mut prelude_len: Option<usize> = None;
        let mut bank_active = false;
        let mut message_visits = Vec::new();
        for (visit, (idx, _pass)) in schedule.iter().enumerate() {
            if *idx == core_start {
                if prelude_len.is_none() {
                    prelude_len = Some(blocks_len);
                } else {
                    let pl = prelude_len.unwrap_or(0);
                    let sources_count = blocks_len.saturating_sub(pl + 1);
                    if sources_count == 0 {
                        return Ok(None);
                    }
                    bank_active = true;
                    blocks_len = pl;
                }
            }
            let layer = &self.weights.layers[*idx];
            let has_messages = bank_active && *idx < core_end;
            let nblocks_pre = blocks_len;
            if layer.is_block_boundary {
                blocks_len += 1;
            }
            let nblocks_post = blocks_len;
            self.ensure_compiled_pre(layer, nblocks_pre, has_messages, direct)?;
            self.ensure_compiled_post(layer, nblocks_post, has_messages, direct)?;
            {
                let pre_map = self.compiled_pre.borrow();
                let post_map = self.compiled_post.borrow();
                let pre = pre_map
                    .get(&(layer.index, has_messages, nblocks_pre, direct))
                    .ok_or_else(|| ModelError::InvalidShape("missing pre for runner".into()))?;
                let post = post_map
                    .get(&(layer.index, has_messages, nblocks_post, direct))
                    .ok_or_else(|| ModelError::InvalidShape("missing post for runner".into()))?;
                runner.add_visit(layer.index, has_messages, pre, post)?;
            }
            if has_messages {
                message_visits.push(visit);
            }
        }
        Ok(Some((runner, message_visits, direct)))
    }

    pub(super) fn run_decode_runner(
        &self,
        x: &Tensor,
        cache: &mut Inkling2Cache,
        pos: usize,
    ) -> Result<Option<Tensor>, ModelError> {
        if !cache
            .visits
            .iter()
            .all(|v| v.keys.is_some() && v.values.is_some())
        {
            return Ok(None);
        }
        if self.decode_runner.borrow().is_none() {
            let Some((runner, message_visits, direct)) = self.build_decode_runner()? else {
                return Ok(None);
            };
            *self.decode_runner.borrow_mut() = Some(runner);
            *self.decode_message_visits.borrow_mut() = message_visits;
            self.decode_runner_direct.set(direct);
        }
        if self
            .config
            .log_scaling_n_floor
            .is_some_and(|floor| pos.saturating_add(1) > floor)
            && !self.decode_runner_direct.get()
        {
            return Ok(None);
        }
        let old_lengths: Vec<usize> = cache
            .visits
            .iter()
            .map(|visit| visit.keys.as_ref().map_or(0, |keys| keys.shape()[2]))
            .collect();
        let outputs = {
            let mut runner_ref = self.decode_runner.borrow_mut();
            let runner = runner_ref
                .as_mut()
                .ok_or_else(|| ModelError::InvalidShape("missing decode runner".into()))?;
            let mut inputs: Vec<&Tensor> = Vec::with_capacity(1 + cache.visits.len() * 6);
            let ring_starts = cache.ring_starts(&self.config);
            inputs.push(x);
            for visit in &cache.visits {
                inputs.push(&visit.conv[0]);
                inputs.push(&visit.conv[1]);
                inputs.push(&visit.conv[2]);
                inputs.push(&visit.conv[3]);
                inputs.push(
                    visit
                        .keys
                        .as_ref()
                        .ok_or_else(|| ModelError::InvalidShape("missing keys".into()))?,
                );
                inputs.push(
                    visit
                        .values
                        .as_ref()
                        .ok_or_else(|| ModelError::InvalidShape("missing values".into()))?,
                );
            }
            runner.call(&inputs, pos, &ring_starts)?
        };
        let mut it = outputs.into_iter();
        let normalized = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("runner missing hidden".into()))?;
        for visit in &mut cache.visits {
            visit.conv[0] = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("runner missing conv0".into()))?;
            visit.conv[1] = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("runner missing conv1".into()))?;
            visit.conv[2] = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("runner missing conv2".into()))?;
            visit.conv[3] = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("runner missing conv3".into()))?;
            visit.keys = Some(
                it.next()
                    .ok_or_else(|| ModelError::InvalidShape("runner missing keys".into()))?,
            );
            visit.values = Some(
                it.next()
                    .ok_or_else(|| ModelError::InvalidShape("runner missing values".into()))?,
            );
        }
        // Only the direct kernel writes in ring order; the MLX path stays chronological.
        if self.decode_runner_direct.get() {
            cache.advance_ring_starts(&self.config, &old_lengths);
        }
        let msg_visits = self.decode_message_visits.borrow().clone();
        for visit in msg_visits {
            let msg = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("runner missing message".into()))?;
            if visit < cache.loop_messages.len() {
                cache.loop_messages[visit] = Some(msg);
            }
        }
        Ok(Some(normalized))
    }

    /// Runs one decode visit through compiled pre/post traces plus eager cache/SDPA.
    pub(super) fn layer_forward_decode_compiled(
        &self,
        layer: &Inkling2LayerWeights,
        h: &Tensor,
        blocks: &mut Vec<Tensor>,
        cache: &mut Inkling2VisitCache,
        messages: Option<&Tensor>,
    ) -> Result<Tensor, ModelError> {
        let backend = &self.backend;
        let cfg = &self.config;
        let nblocks_pre = blocks.len();
        let has_messages = messages.is_some();
        let mut pre_inputs: Vec<&Tensor> =
            Vec::with_capacity(3 + nblocks_pre + usize::from(has_messages));
        pre_inputs.push(h);
        for b in blocks.iter() {
            pre_inputs.push(b);
        }
        if let Some(msg) = messages {
            pre_inputs.push(msg);
        }
        pre_inputs.push(&cache.conv[0]);
        pre_inputs.push(&cache.conv[1]);
        let pre = self.run_compiled_pre(layer, &pre_inputs, nblocks_pre, has_messages, false)?;
        if pre.len() < 8 {
            return Err(ModelError::InvalidShape(format!(
                "compiled pre returned {} outputs",
                pre.len()
            )));
        }
        let mut it = pre.into_iter();
        let q = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing q".into()))?;
        let k_new = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing k".into()))?;
        let v_new = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing v".into()))?;
        let r_ready = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing r".into()))?;
        let gate = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing gate".into()))?;
        let sinks = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing sinks".into()))?;
        let conv_k = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing conv_k".into()))?;
        let conv_v = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing conv_v".into()))?;
        cache.conv[0] = conv_k.clone();
        cache.conv[1] = conv_v.clone();
        if layer.is_block_boundary {
            let h_n = it
                .next()
                .ok_or_else(|| ModelError::InvalidShape("missing h_n".into()))?;
            blocks.push(h_n);
        }
        let prepared = DecodeAttentionPrepared {
            q,
            k_new,
            v_new,
            r_ready,
            gate,
            sinks,
            conv_k,
            conv_v,
        };
        let out_sdpa = attention_attend_decode(backend, cfg, &layer.attn, &prepared, cache)?;
        let nblocks_post = blocks.len();
        let mut post_inputs: Vec<&Tensor> =
            Vec::with_capacity(5 + nblocks_post + usize::from(has_messages));
        post_inputs.push(&out_sdpa);
        post_inputs.push(&prepared.gate);
        post_inputs.push(h);
        for b in blocks.iter() {
            post_inputs.push(b);
        }
        if let Some(msg) = messages {
            post_inputs.push(msg);
        }
        post_inputs.push(&cache.conv[2]);
        post_inputs.push(&cache.conv[3]);
        let post =
            self.run_compiled_post(layer, &post_inputs, nblocks_post, has_messages, false)?;
        if post.len() != 3 {
            return Err(ModelError::InvalidShape(format!(
                "compiled post returned {} outputs",
                post.len()
            )));
        }
        let mut it = post.into_iter();
        let h_out = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing h_out".into()))?;
        let conv2_new = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing conv2".into()))?;
        let conv3_new = it
            .next()
            .ok_or_else(|| ModelError::InvalidShape("missing conv3".into()))?;
        cache.conv[2] = conv2_new;
        cache.conv[3] = conv3_new;
        Ok(h_out)
    }
}
