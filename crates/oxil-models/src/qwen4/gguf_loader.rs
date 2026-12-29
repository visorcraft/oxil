//! Zero-copy GGUF v2/v3 loader for `Qwen 4` (`qwen4exp`) and `Qwen3.8-Flash-Next` checkpoints.
//!
//! Maps every `.gguf` shard once via `GgufMetalShard` (`mmap` + `newBufferWithBytesNoCopy`),
//! keeps `per_layer_token_embd.weight` on SSD via `MmapGgufPleTable` (0 GB PLE RAM), and handles
//! both fused (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`, `ffn_gate_up_exps`) and
//! unfused tensor layouts plus optional bundled `nextn` MTP draft heads.

use std::path::Path;
use std::sync::Arc;

use oxil_backend::oxil_metal::ffi_q4_ggml::GgufMetalShard;
use oxil_backend::{ComputeBackend, MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{LayerKind, ModelArchitecture, Qwen4MoeTextConfig};
use crate::gguf::{GgufCatalog, GgufTensorLoc, dequantize_row};
use crate::mmap_file::PreadFile;
use crate::qwen4::attention::FullAttentionLayer;
use crate::qwen4::gdn::GatedDeltaNetLayer;
use crate::qwen4::gguf_config::{Qwen4GgufMeta, parse_qwen4_gguf_config};
use crate::qwen4::gguf_weights::{
    GgmlEmbedding, GgmlLinear, GgmlSecondary, GgmlSwitchLinear, f32_to_bf16_u16,
};
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::moe::SparseMoeLayer;
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::ple::PleLayer;
use crate::qwen4::ple_backing::PleBacking;
use crate::qwen4::ple_config::Qwen4LoadOptions;
use crate::qwen4::ple_gguf::MmapGgufPleTable;
use crate::qwen4::qsa_indexer::QsaIndexer;
use crate::qwen4::{AttentionBranch, NEXT_MODEL_UID, Qwen4DecoderLayer, Qwen4MoeModel};
use crate::row_cache::QuantizedRowCache;
use crate::weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights};

struct GgufLoaderCtx {
    catalog: GgufCatalog,
    shards: Vec<Arc<GgufMetalShard>>,
    preads: Vec<Arc<PreadFile>>,
}

impl GgufLoaderCtx {
    fn open(path: &Path) -> Result<Self, ModelError> {
        let catalog = GgufCatalog::open(path)?;
        catalog.audit().ensure_supported()?;
        let mut shards = Vec::with_capacity(catalog.shard_paths.len());
        let mut preads = Vec::with_capacity(catalog.shard_paths.len());
        for sp in &catalog.shard_paths {
            shards.push(Arc::new(GgufMetalShard::open(sp)?));
            preads.push(Arc::new(PreadFile::open(sp)?));
        }
        Ok(Self {
            catalog,
            shards,
            preads,
        })
    }

    fn tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
        let loc = self.catalog.require(name)?;
        let shape = loc.info.row_major_shape();
        let elems: usize = shape.iter().product();
        let raw = self.catalog.tensor_bytes(name)?;
        let mut out = vec![0.0f32; elems];
        let cols = *shape.last().unwrap_or(&1).max(&1);
        let rows = elems / cols;
        let rb = loc.info.ggml_type.row_bytes(cols)?;
        for r in 0..rows {
            dequantize_row(
                loc.info.ggml_type,
                &raw[r * rb..(r + 1) * rb],
                &mut out[r * cols..(r + 1) * cols],
            )?;
        }
        Ok((shape, out))
    }

    fn take_bf16_tensor(
        &self,
        backend: &MlxBackend,
        name: &str,
        subtract_one: bool,
        override_shape: Option<Vec<usize>>,
    ) -> Result<Tensor, ModelError> {
        let (orig_shape, mut vals) = self.tensor_f32(name)?;
        if subtract_one {
            for v in &mut vals {
                *v -= 1.0;
            }
        }
        let shape = override_shape.unwrap_or(orig_shape);
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&f32_to_bf16_u16(v).to_le_bytes());
        }
        Ok(backend.tensor_from_raw_bytes(&bytes, &TensorShape::new(shape), RawDType::Bf16)?)
    }

    fn take_linear_2d(
        &self,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<LinearWeights, ModelError> {
        let loc = self.catalog.require(name)?;
        let shape = loc.info.row_major_shape();
        let (out_f, in_f) = match shape.as_slice() {
            [o, i] => (*o, *i),
            [i] if expected_out == 1 => (1, *i),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF linear '{name}' has shape {shape:?}, expected [{expected_out}, {expected_in}]"
                )));
            }
        };
        if out_f != expected_out || in_f != expected_in {
            return Err(ModelError::InvalidShape(format!(
                "GGUF linear '{name}' shape [{out_f}, {in_f}] != [{expected_out}, {expected_in}]"
            )));
        }
        Ok(LinearWeights::Ggml(Box::new(
            self.loc_to_linear(loc, out_f, in_f, None),
        )))
    }

    fn loc_to_linear(
        &self,
        loc: &GgufTensorLoc,
        out_features: usize,
        in_features: usize,
        secondary: Option<GgmlSecondary>,
    ) -> GgmlLinear {
        GgmlLinear {
            shard: Arc::clone(&self.shards[loc.shard_idx]),
            path: self.catalog.shard_paths[loc.shard_idx].clone(),
            offset: loc.info.file_offset as u64,
            ggml_type: loc.info.ggml_type,
            out_features,
            in_features,
            secondary,
        }
    }

    fn loc_to_secondary(&self, loc: &GgufTensorLoc) -> GgmlSecondary {
        GgmlSecondary {
            shard: Arc::clone(&self.shards[loc.shard_idx]),
            path: self.catalog.shard_paths[loc.shard_idx].clone(),
            offset: loc.info.file_offset as u64,
            ggml_type: loc.info.ggml_type,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn take_hc(
        &self,
        backend: &MlxBackend,
        norm_key: &str,
        up_key: &str,
        down_inject_key: Option<&str>,
        down_key: &str,
        inject_key: Option<&str>,
        cfg: &Qwen4MoeTextConfig,
        hc_lowrank: usize,
    ) -> Result<GatedResidual, ModelError> {
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let hc_norm = self.take_bf16_tensor(backend, norm_key, true, Some(vec![hc_dim]))?;
        let up_proj = self.take_linear_2d(up_key, hc_dim, hc_lowrank)?;
        let (down_proj, has_fused_inject) =
            if let (Some(di_k), Some(inj_k)) = (down_inject_key, inject_key) {
                if self.catalog.get(di_k).is_some() {
                    (
                        self.take_linear_2d(di_k, hc_lowrank + cfg.hc_count, hc_dim)?,
                        true,
                    )
                } else {
                    let d = self.take_linear_2d(down_key, hc_lowrank, hc_dim)?;
                    let inj = self.take_linear_2d(inj_k, cfg.hc_count, hc_dim)?;
                    (LinearWeights::ConcatRows(vec![d, inj]), true)
                }
            } else {
                (self.take_linear_2d(down_key, hc_lowrank, hc_dim)?, false)
            };
        Ok(GatedResidual {
            hc_count: cfg.hc_count,
            hidden_size: cfg.hidden_size,
            hc_lowrank,
            eps: cfg.rms_norm_eps,
            hc_norm,
            down_proj,
            has_fused_inject,
            input_mix_weight_up: up_proj,
        })
    }

    fn take_qsa(
        &self,
        backend: &MlxBackend,
        blk: usize,
        cfg: &Qwen4MoeTextConfig,
    ) -> Result<FullAttentionLayer, ModelError> {
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.head_dim * 2;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let idx_q_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let indexer_k_rows = cfg.indexer_head_dim;

        let q_proj = self.take_linear_2d(&format!("blk.{blk}.attn_q.weight"), q_out, h)?;
        let k_proj = self.take_linear_2d(&format!("blk.{blk}.attn_k.weight"), kv_out, h)?;
        let v_proj = self.take_linear_2d(&format!("blk.{blk}.attn_v.weight"), kv_out, h)?;
        let iq_proj =
            self.take_linear_2d(&format!("blk.{blk}.indexer.q_proj.weight"), idx_q_rows, h)?;
        let indexer_k_proj = self.take_linear_2d(
            &format!("blk.{blk}.indexer.k_proj.weight"),
            indexer_k_rows,
            h,
        )?;
        let qkv_idx_proj =
            LinearWeights::ConcatRows(vec![q_proj, k_proj, v_proj, iq_proj, indexer_k_proj]);

        let o_proj = self.take_linear_2d(
            &format!("blk.{blk}.attn_output.weight"),
            h,
            cfg.num_attention_heads * cfg.head_dim,
        )?;
        let q_norm = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.attn_q_norm.weight"),
            true,
            Some(vec![cfg.head_dim]),
        )?;
        let k_norm = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.attn_k_norm.weight"),
            true,
            Some(vec![cfg.head_dim]),
        )?;
        let q_idx_ln = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.indexer.q_norm.weight"),
            true,
            Some(vec![cfg.indexer_head_dim]),
        )?;
        let k_idx_ln = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.indexer.k_norm.weight"),
            true,
            Some(vec![cfg.indexer_head_dim]),
        )?;
        let indexer = QsaIndexer::from_gguf_parts(cfg, q_idx_ln, k_idx_ln);
        Ok(FullAttentionLayer::from_gguf_parts(
            cfg,
            qkv_idx_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        ))
    }

    fn take_gdn(
        &self,
        backend: &MlxBackend,
        blk: usize,
        cfg: &Qwen4MoeTextConfig,
    ) -> Result<GatedDeltaNetLayer, ModelError> {
        let h = cfg.hidden_size;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let hv = cfg.linear_num_value_heads;

        let mut parts = Vec::with_capacity(4);
        let qkv_gate_k = format!("blk.{blk}.attn_qkv_gate.weight");
        if self.catalog.get(&qkv_gate_k).is_some() {
            parts.push(self.take_linear_2d(&qkv_gate_k, conv_dim + val_dim, h)?);
        } else {
            parts.push(self.take_linear_2d(&format!("blk.{blk}.attn_qkv.weight"), conv_dim, h)?);
            parts.push(self.take_linear_2d(&format!("blk.{blk}.attn_gate.weight"), val_dim, h)?);
        }
        let ba_k = format!("blk.{blk}.ssm_beta_alpha.weight");
        if self.catalog.get(&ba_k).is_some() {
            parts.push(self.take_linear_2d(&ba_k, 2 * hv, h)?);
        } else {
            parts.push(self.take_linear_2d(&format!("blk.{blk}.ssm_beta.weight"), hv, h)?);
            parts.push(self.take_linear_2d(&format!("blk.{blk}.ssm_alpha.weight"), hv, h)?);
        }
        let in_proj_all = LinearWeights::ConcatRows(parts);

        let conv1d_weight = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ssm_conv1d.weight"),
            false,
            Some(vec![conv_dim, cfg.linear_conv_kernel_dim, 1]),
        )?;
        // GGUF `blk.{i}.ssm_a` stores `-exp(A_log)`; OXIL computes `-exp(a_log) * softplus(a + dt_bias)`.
        let (_, ssm_a_vals) = self.tensor_f32(&format!("blk.{blk}.ssm_a"))?;
        let a_log_vals: Vec<f32> = ssm_a_vals
            .into_iter()
            .map(|v| (-v).max(1e-30).ln())
            .collect();
        let a_log = backend.tensor_from_f32(&a_log_vals, &TensorShape::new(vec![hv]))?;
        let dt_bias = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ssm_dt.bias"),
            false,
            Some(vec![hv]),
        )?;
        let norm_weight = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ssm_norm.weight"),
            false,
            Some(vec![cfg.linear_value_head_dim]),
        )?;
        let out_proj = self.take_linear_2d(&format!("blk.{blk}.ssm_out.weight"), h, val_dim)?;

        Ok(GatedDeltaNetLayer::from_gguf_parts(
            cfg,
            in_proj_all,
            conv1d_weight,
            a_log,
            dt_bias,
            norm_weight,
            out_proj,
        ))
    }

    fn take_ple(
        &self,
        backend: &MlxBackend,
        blk: usize,
        cfg: &Qwen4MoeTextConfig,
        meta: &Qwen4GgufMeta,
        row_cache_bytes: usize,
    ) -> Result<PleLayer, ModelError> {
        let h = cfg.hidden_size;
        let hc_dim = cfg.hc_count * h;
        let ple_dim = cfg.ple_embed_dim.unwrap_or(h);

        let ple_loc = self.catalog.require("per_layer_token_embd.weight")?;
        let ple_shape = ple_loc.info.row_major_shape();
        if ple_shape.len() != 2 || ple_shape[1] != meta.ple_head_dim {
            return Err(ModelError::InvalidShape(format!(
                "GGUF per_layer_token_embd.weight shape {ple_shape:?} != [rows, {}]",
                meta.ple_head_dim
            )));
        }
        let scale = if self.catalog.get("per_layer_token_embd.scale").is_some() {
            let (_, sv) = self.tensor_f32("per_layer_token_embd.scale")?;
            sv.first().copied().unwrap_or(1.0)
        } else {
            1.0
        };
        let tbl = MmapGgufPleTable::open(
            &self.catalog.shard_paths[ple_loc.shard_idx],
            ple_loc.info.file_offset as u64,
            ple_loc.info.ggml_type,
            ple_shape[0],
            meta.ple_head_dim,
            scale,
        )?;
        let cache = QuantizedRowCache::new(row_cache_bytes, tbl.row_bytes());
        let backing = PleBacking::MmapGguf {
            table: Box::new(tbl),
            cache: std::sync::Mutex::new(cache),
        };

        let key_proj =
            self.take_linear_2d(&format!("blk.{blk}.ple_key.weight"), hc_dim, ple_dim)?;
        let val_proj = self.take_linear_2d(&format!("blk.{blk}.ple_value.weight"), h, ple_dim)?;
        let kv_proj = LinearWeights::ConcatRows(vec![key_proj, val_proj]);

        let norm_key = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ple_norm_key.weight"),
            true,
            Some(vec![hc_dim]),
        )?;
        let norm_query = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ple_norm_query.weight"),
            true,
            Some(vec![hc_dim]),
        )?;
        let norm_conv = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ple_norm_conv.weight"),
            true,
            Some(vec![hc_dim]),
        )?;
        let conv1d_weight = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.ple_conv1d.weight"),
            false,
            Some(vec![hc_dim, cfg.ple_conv_kernel_size, 1]),
        )?;

        Ok(PleLayer::from_gguf_parts(
            cfg,
            meta.ple_layer_multipliers.clone(),
            meta.ple_head_vocab_sizes.clone(),
            meta.ple_head_offsets.clone(),
            backing,
            kv_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        ))
    }

    fn take_moe(&self, blk: usize, cfg: &Qwen4MoeTextConfig) -> Result<SparseMoeLayer, ModelError> {
        let h = cfg.hidden_size;
        let ne = cfg.num_experts;
        let router = self.take_linear_2d(&format!("blk.{blk}.ffn_gate_inp.weight"), ne, h)?;
        let down_loc = self
            .catalog
            .require(&format!("blk.{blk}.ffn_down_exps.weight"))?;
        let d_shape = down_loc.info.row_major_shape();
        if d_shape.len() != 3 || d_shape[0] != ne || d_shape[1] != h {
            return Err(ModelError::InvalidShape(format!(
                "GGUF blk.{blk}.ffn_down_exps.weight shape {d_shape:?} invalid for E={ne}, H={h}"
            )));
        }
        let ni = d_shape[2];
        let switch_down = SwitchLinearWeights::Ggml(Box::new(GgmlSwitchLinear {
            shard: Arc::clone(&self.shards[down_loc.shard_idx]),
            path: self.catalog.shard_paths[down_loc.shard_idx].clone(),
            offset: down_loc.info.file_offset as u64,
            ggml_type: down_loc.info.ggml_type,
            num_experts: ne,
            out_features: h,
            in_features: ni,
            secondary: None,
        }));

        let gu_key = format!("blk.{blk}.ffn_gate_up_exps.weight");
        let switch_gate_up = if let Some(gu_loc) = self.catalog.get(&gu_key) {
            let gu_shape = gu_loc.info.row_major_shape();
            if gu_shape != [ne, 2 * ni, h] {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF {gu_key} shape {gu_shape:?} != [{ne}, {}, {h}]",
                    2 * ni
                )));
            }
            SwitchLinearWeights::Ggml(Box::new(GgmlSwitchLinear {
                shard: Arc::clone(&self.shards[gu_loc.shard_idx]),
                path: self.catalog.shard_paths[gu_loc.shard_idx].clone(),
                offset: gu_loc.info.file_offset as u64,
                ggml_type: gu_loc.info.ggml_type,
                num_experts: ne,
                out_features: 2 * ni,
                in_features: h,
                secondary: None,
            }))
        } else {
            let g_loc = self
                .catalog
                .require(&format!("blk.{blk}.ffn_gate_exps.weight"))?;
            let u_loc = self
                .catalog
                .require(&format!("blk.{blk}.ffn_up_exps.weight"))?;
            if g_loc.info.row_major_shape() != [ne, ni, h]
                || u_loc.info.row_major_shape() != [ne, ni, h]
            {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF blk.{blk}.ffn_{{gate,up}}_exps.weight shape mismatch for [{ne}, {ni}, {h}]"
                )));
            }
            SwitchLinearWeights::Ggml(Box::new(GgmlSwitchLinear {
                shard: Arc::clone(&self.shards[g_loc.shard_idx]),
                path: self.catalog.shard_paths[g_loc.shard_idx].clone(),
                offset: g_loc.info.file_offset as u64,
                ggml_type: g_loc.info.ggml_type,
                num_experts: ne,
                out_features: 2 * ni,
                in_features: h,
                secondary: Some(self.loc_to_secondary(u_loc)),
            }))
        };

        let sh_gate = self.take_linear_2d(&format!("blk.{blk}.ffn_gate_inp_shexp.weight"), 1, h)?;
        let sh_gate_loc = self
            .catalog
            .require(&format!("blk.{blk}.ffn_gate_shexp.weight"))?;
        let shared_up_loc = self
            .catalog
            .require(&format!("blk.{blk}.ffn_up_shexp.weight"))?;
        let sh_g_shape = sh_gate_loc.info.row_major_shape();
        if sh_g_shape.len() != 2
            || sh_g_shape[1] != h
            || shared_up_loc.info.row_major_shape() != sh_g_shape
        {
            return Err(ModelError::InvalidShape(format!(
                "GGUF blk.{blk}.ffn_{{gate,up}}_shexp.weight invalid shape {sh_g_shape:?}"
            )));
        }
        let sh_ni = sh_g_shape[0];
        let shared_gate_up = LinearWeights::Ggml(Box::new(self.loc_to_linear(
            sh_gate_loc,
            2 * sh_ni,
            h,
            Some(self.loc_to_secondary(shared_up_loc)),
        )));
        let shared_down_proj =
            self.take_linear_2d(&format!("blk.{blk}.ffn_down_shexp.weight"), h, sh_ni)?;

        Ok(SparseMoeLayer {
            top_k: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
            router,
            router_with_shgate: None,
            switch_gate_up,
            switch_down,
            shared_gate_up,
            shared_down_proj,
            shared_expert_gate: sh_gate,
        })
    }

    fn take_mtp(
        &self,
        backend: &MlxBackend,
        cfg: &Qwen4MoeTextConfig,
        meta: &Qwen4GgufMeta,
    ) -> Result<Option<MtpDraftModel>, ModelError> {
        if meta.n_layer_nextn == 0 {
            return Ok(None);
        }
        let blk = cfg.num_hidden_layers;
        let eh_key = format!("blk.{blk}.nextn.eh_proj.weight");
        if self.catalog.get(&eh_key).is_none() {
            return Ok(None);
        }
        let h = cfg.hidden_size;
        let hc_dim = cfg.hc_count * h;
        let pre_fc_norm_embedding = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.nextn.enorm.weight"),
            false,
            Some(vec![h]),
        )?;
        let pre_fc_norm_hidden = self.take_bf16_tensor(
            backend,
            &format!("blk.{blk}.nextn.hnorm.weight"),
            false,
            Some(vec![hc_dim]),
        )?;

        // Split `blk.{blk}.nextn.eh_proj.weight` (`[H, 2*H]`) into `[H, H]` `fc_embedding` & `fc_hidden`.
        let (eh_shape, eh_vals) = self.tensor_f32(&eh_key)?;
        if eh_shape != [h, 2 * h] {
            return Err(ModelError::InvalidShape(format!(
                "GGUF {eh_key} shape {eh_shape:?} != [{h}, {}]",
                2 * h
            )));
        }
        let mut emb_bytes = Vec::with_capacity(h * h * 2);
        let mut hid_bytes = Vec::with_capacity(h * h * 2);
        for r in 0..h {
            let row = &eh_vals[r * 2 * h..(r + 1) * 2 * h];
            for &v in &row[..h] {
                emb_bytes.extend_from_slice(&f32_to_bf16_u16(v).to_le_bytes());
            }
            for &v in &row[h..2 * h] {
                hid_bytes.extend_from_slice(&f32_to_bf16_u16(v).to_le_bytes());
            }
        }
        let fc_embedding = LinearWeights::Dense(backend.tensor_from_raw_bytes(
            &emb_bytes,
            &TensorShape::new(vec![h, h]),
            RawDType::Bf16,
        )?);
        let fc_hidden = LinearWeights::Dense(backend.tensor_from_raw_bytes(
            &hid_bytes,
            &TensorShape::new(vec![h, h]),
            RawDType::Bf16,
        )?);

        let attn_hc = self.take_hc(
            backend,
            &format!("blk.{blk}.hc_attn_norm.weight"),
            &format!("blk.{blk}.hc_attn_up.weight"),
            Some(&format!("blk.{blk}.hc_attn_down_inject.weight")),
            &format!("blk.{blk}.hc_attn_down.weight"),
            Some(&format!("blk.{blk}.hc_attn_inject.weight")),
            cfg,
            meta.hc_low_rank,
        )?;
        let attn_branch = AttentionBranch::Full(self.take_qsa(backend, blk, cfg)?);
        let mlp_hc = self.take_hc(
            backend,
            &format!("blk.{blk}.hc_ffn_norm.weight"),
            &format!("blk.{blk}.hc_ffn_up.weight"),
            Some(&format!("blk.{blk}.hc_ffn_down_inject.weight")),
            &format!("blk.{blk}.hc_ffn_down.weight"),
            Some(&format!("blk.{blk}.hc_ffn_inject.weight")),
            cfg,
            meta.hc_low_rank,
        )?;
        let mlp = self.take_moe(blk, cfg)?;
        let hyper_connection_mixer = self.take_hc(
            backend,
            &format!("blk.{blk}.nextn.hc_head_norm.weight"),
            &format!("blk.{blk}.nextn.hc_head_up.weight"),
            None,
            &format!("blk.{blk}.nextn.hc_head_down.weight"),
            None,
            cfg,
            meta.hc_low_rank,
        )?;

        Ok(Some(MtpDraftModel::from_parts(
            cfg,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            Qwen4DecoderLayer {
                ple: None,
                attn_hc,
                attn_branch,
                mlp_hc,
                mlp,
            },
            hyper_connection_mixer,
        )))
    }
}

/// Loads a `Qwen 4` (`qwen4exp`) or `Qwen3.8-Flash-Next` checkpoint zero-copy from `.gguf` shard(s).
pub(super) fn load_qwen4_gguf(
    model_path: &Path,
    options: Qwen4LoadOptions,
    load_mtp: bool,
) -> Result<(Qwen4MoeModel, Option<MtpDraftModel>), ModelError> {
    let ctx = GgufLoaderCtx::open(model_path)?;
    let (model_cfg, meta) = parse_qwen4_gguf_config(&ctx.catalog, model_path)?;
    let ModelArchitecture::Qwen4Moe(text_cfg) = model_cfg.architecture else {
        return Err(ModelError::UnsupportedArchitecture(model_cfg.model_id));
    };
    let _ = oxil_backend::oxil_metal::probe_caps();
    let backend = MlxBackend::new()?;

    let emb_loc = ctx.catalog.require("token_embd.weight")?;
    let emb_shape = emb_loc.info.row_major_shape();
    if emb_shape != [text_cfg.vocab_size, text_cfg.hidden_size] {
        return Err(ModelError::InvalidShape(format!(
            "GGUF token_embd.weight shape {emb_shape:?} != [{}, {}]",
            text_cfg.vocab_size, text_cfg.hidden_size
        )));
    }
    let embed_tokens = EmbeddingWeights::Ggml(Box::new(GgmlEmbedding {
        shard: Arc::clone(&ctx.shards[emb_loc.shard_idx]),
        pread: Arc::clone(&ctx.preads[emb_loc.shard_idx]),
        offset: emb_loc.info.file_offset as u64,
        ggml_type: emb_loc.info.ggml_type,
        rows: text_cfg.vocab_size,
        cols: text_cfg.hidden_size,
    }));

    let mut layers = Vec::with_capacity(text_cfg.num_hidden_layers);
    for idx in 0..text_cfg.num_hidden_layers {
        let ple = text_cfg
            .ple_layer_ids
            .contains(&(idx + 1))
            .then(|| ctx.take_ple(&backend, idx, &text_cfg, &meta, options.ple_row_cache_bytes))
            .transpose()?;
        let attn_hc = ctx.take_hc(
            &backend,
            &format!("blk.{idx}.hc_attn_norm.weight"),
            &format!("blk.{idx}.hc_attn_up.weight"),
            Some(&format!("blk.{idx}.hc_attn_down_inject.weight")),
            &format!("blk.{idx}.hc_attn_down.weight"),
            Some(&format!("blk.{idx}.hc_attn_inject.weight")),
            &text_cfg,
            meta.hc_low_rank,
        )?;
        let attn_branch = match text_cfg.layer_types[idx] {
            LayerKind::LinearAttention => {
                AttentionBranch::Gdn(ctx.take_gdn(&backend, idx, &text_cfg)?)
            }
            LayerKind::FullAttention => {
                AttentionBranch::Full(ctx.take_qsa(&backend, idx, &text_cfg)?)
            }
        };
        let mlp_hc = ctx.take_hc(
            &backend,
            &format!("blk.{idx}.hc_ffn_norm.weight"),
            &format!("blk.{idx}.hc_ffn_up.weight"),
            Some(&format!("blk.{idx}.hc_ffn_down_inject.weight")),
            &format!("blk.{idx}.hc_ffn_down.weight"),
            Some(&format!("blk.{idx}.hc_ffn_inject.weight")),
            &text_cfg,
            meta.hc_low_rank,
        )?;
        let mlp = ctx.take_moe(idx, &text_cfg)?;
        layers.push(Qwen4DecoderLayer {
            ple,
            attn_hc,
            attn_branch,
            mlp_hc,
            mlp,
        });
    }

    let hyper_connection_mixer = ctx.take_hc(
        &backend,
        "output_hc_norm.weight",
        "output_hc_up.weight",
        None,
        "output_hc_down.weight",
        None,
        &text_cfg,
        meta.hc_low_rank,
    )?;
    let lm_key = if ctx.catalog.get("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let lm_head = ctx.take_linear_2d(lm_key, text_cfg.vocab_size, text_cfg.hidden_size)?;
    let mtp = if load_mtp {
        ctx.take_mtp(&backend, &text_cfg, &meta)?
    } else {
        None
    };

    let model = Qwen4MoeModel {
        model_uid: NEXT_MODEL_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        config: *text_cfg,
        embed_tokens,
        layers,
        hyper_connection_mixer,
        lm_head,
        vision_tower: None,
        vision_config: None,
        vision_mode: None,
        vision_tokens: model_cfg.vision_tokens,
        hyprex: None,
        direct_plan: std::sync::Mutex::new(None),
    };
    model.warmup_quest_shaders(&backend)?;
    Ok((model, mtp))
}
