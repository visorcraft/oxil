//! Zero-copy GGUF v2/v3 shard mapper building `UnivInitDesc` for `DirectUnivEngine` across
//! all 7 `UnivFamily` architectures + optional MLX/Safetensors companion `DFlash2` drafter.

use std::path::Path;

use oxil_metal::univ::{
    UnivBufDesc, UnivDFlashDesc, UnivInitDesc, UnivLayerDesc, UnivLinearDesc, UnivMoeDesc,
};

use crate::ModelError;
use crate::gguf::{GgmlType, GgufCatalog, GgufTensorLoc, f16_bits_to_f32};
use crate::univ::loader::{build_dflash_desc, compact_referenced_shards};
use crate::univ::spec::UniversalConfig;

fn verify_sylvester_hadamard_512(catalog: &GgufCatalog, name: &str) -> Result<(), ModelError> {
    let loc = catalog.require(name)?;
    let shape = loc.info.row_major_shape();
    if shape != [512, 512] {
        return Err(ModelError::InvalidShape(format!(
            "GGUF Hadamard tensor '{name}' has shape {shape:?}, expected [512, 512]"
        )));
    }
    let raw = catalog.tensor_bytes(name)?;
    let inv_sqrt_512 = 1.0f32 / 512.0f32.sqrt();
    match loc.info.ggml_type {
        GgmlType::F16 => {
            if raw.len() < 512 * 512 * 2 {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF Hadamard tensor '{name}' truncated"
                )));
            }
            for r in 0..512usize {
                for c in 0..512usize {
                    let off = (r * 512 + c) * 2;
                    let val = f16_bits_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let sign = if ((r & c).count_ones() & 1) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    if (val - sign * inv_sqrt_512).abs() > 1e-4 {
                        return Err(ModelError::UnsupportedFormat(format!(
                            "GGUF Hadamard tensor '{name}' is not normalized Sylvester H_512 at ({r},{c})"
                        )));
                    }
                }
            }
        }
        GgmlType::F32 => {
            if raw.len() < 512 * 512 * 4 {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF Hadamard tensor '{name}' truncated"
                )));
            }
            for r in 0..512usize {
                for c in 0..512usize {
                    let off = (r * 512 + c) * 4;
                    let val =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    let sign = if ((r & c).count_ones() & 1) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    if (val - sign * inv_sqrt_512).abs() > 1e-4 {
                        return Err(ModelError::UnsupportedFormat(format!(
                            "GGUF Hadamard tensor '{name}' is not normalized Sylvester H_512 at ({r},{c})"
                        )));
                    }
                }
            }
        }
        other => {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF Hadamard tensor '{name}' has unsupported dtype {}",
                other.name()
            )));
        }
    }
    Ok(())
}

fn attach_rotation(
    catalog: &GgufCatalog,
    lin: &mut UnivLinearDesc,
    stem: &str,
    has_rot: bool,
) -> Result<(), ModelError> {
    if !lin.present || !has_rot {
        return Ok(());
    }
    if !lin.cols.is_multiple_of(512) {
        return Err(ModelError::InvalidShape(format!(
            "rotated GGUF linear '{stem}' cols={} is not a multiple of 512",
            lin.cols
        )));
    }
    if let Some(loc) = catalog.get(&format!("{stem}.in_scale")) {
        if loc.info.ggml_type != GgmlType::F32 {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF scale '{stem}.in_scale' must be F32, got {}",
                loc.info.ggml_type.name()
            )));
        }
        lin.in_scale = loc_to_buf_desc(loc)?;
    }
    if let Some(loc) = catalog.get(&format!("{stem}.out_scale")) {
        if loc.info.ggml_type != GgmlType::F32 {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF scale '{stem}.out_scale' must be F32, got {}",
                loc.info.ggml_type.name()
            )));
        }
        lin.out_scale = loc_to_buf_desc(loc)?;
    }
    lin.has_hadamard_512 = true;
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn loc_to_buf_desc(loc: &GgufTensorLoc) -> Result<UnivBufDesc, ModelError> {
    match loc.info.ggml_type {
        GgmlType::Bf16 => Ok(UnivBufDesc {
            shard: loc.shard_idx as u32,
            off: loc.info.file_offset as u64,
            is_f16: false,
            is_f32: false,
            present: true,
        }),
        GgmlType::F16 => Ok(UnivBufDesc {
            shard: loc.shard_idx as u32,
            off: loc.info.file_offset as u64,
            is_f16: true,
            is_f32: false,
            present: true,
        }),
        GgmlType::F32 => Ok(UnivBufDesc {
            shard: loc.shard_idx as u32,
            off: loc.info.file_offset as u64,
            is_f16: false,
            is_f32: true,
            present: true,
        }),
        other => Err(ModelError::UnsupportedFormat(format!(
            "GGUF 1D norm tensor '{}' has unsupported dtype {}",
            loc.info.name,
            other.name()
        ))),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn loc_to_linear_desc(
    loc: &GgufTensorLoc,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<UnivLinearDesc, ModelError> {
    let ty = loc.info.ggml_type;
    if !ty.is_oxil_supported() {
        return Err(ModelError::UnsupportedFormat(format!(
            "GGUF tensor '{}' uses unsupported GGML type {}",
            loc.info.name,
            ty.name()
        )));
    }
    let shape = loc.info.row_major_shape();
    let (rows, cols) = if shape.len() == 3 {
        (shape[0].saturating_mul(shape[1]), shape[2])
    } else {
        (
            shape.first().copied().unwrap_or(expected_rows),
            shape.get(1).copied().unwrap_or(expected_cols),
        )
    };
    if rows == 0 || cols == 0 {
        return Err(ModelError::InvalidShape(format!(
            "GGUF linear '{}' has invalid shape {shape:?}",
            loc.info.name
        )));
    }
    // Dense BF16/F16 tensors hit Universal's native Metal 4 NAX BF16/F16 kernels directly.
    if matches!(ty, GgmlType::Bf16 | GgmlType::F16) {
        return Ok(UnivLinearDesc {
            w_shard: loc.shard_idx as u32,
            w_off: loc.info.file_offset as u64,
            s_shard: 0,
            s_off: 0,
            b_shard: 0,
            b_off: 0,
            rows: rows as u32,
            cols: cols as u32,
            bits: 0,
            gs: 0,
            weight_format: 0,
            ggml_type: 0,
            scale_block_r: 0,
            scale_block_c: 0,
            scale_dtype: 0,
            is_f16: ty == GgmlType::F16,
            present: true,
            ..Default::default()
        });
    }
    Ok(UnivLinearDesc {
        w_shard: loc.shard_idx as u32,
        w_off: loc.info.file_offset as u64,
        s_shard: 0,
        s_off: 0,
        b_shard: 0,
        b_off: 0,
        rows: rows as u32,
        cols: cols as u32,
        bits: 0,
        gs: 0,
        weight_format: 2,
        ggml_type: ty.as_u32(),
        scale_block_r: 0,
        scale_block_c: 0,
        scale_dtype: 0,
        is_f16: false,
        present: true,
        ..Default::default()
    })
}

/// Builds a complete zero-copy [`UnivInitDesc`] from a GGUF v2/v3 checkpoint (+ optional MLX
/// `DFlash2` companion drafter directory).
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn build_univ_gguf_init_desc(
    catalog: &GgufCatalog,
    cfg: &UniversalConfig,
    dflash_dir: Option<&Path>,
    kv_mode: u32,
) -> Result<UnivInitDesc, ModelError> {
    catalog.audit().ensure_supported()?;

    let mut shard_paths: Vec<String> = catalog
        .shard_paths
        .iter()
        .map(|p| p.display().to_string())
        .collect();

    let req_lin = |name: &str, rows: usize, cols: usize| -> Result<UnivLinearDesc, ModelError> {
        loc_to_linear_desc(catalog.require(name)?, rows, cols)
    };
    let opt_lin = |name: &str, rows: usize, cols: usize| -> Result<UnivLinearDesc, ModelError> {
        match catalog.get(name) {
            Some(loc) => loc_to_linear_desc(loc, rows, cols),
            None => Ok(UnivLinearDesc::default()),
        }
    };
    let req_buf =
        |name: &str| -> Result<UnivBufDesc, ModelError> { loc_to_buf_desc(catalog.require(name)?) };
    let opt_buf = |name: &str| -> Result<UnivBufDesc, ModelError> {
        match catalog.get(name) {
            Some(loc) => loc_to_buf_desc(loc),
            None => Ok(UnivBufDesc::default()),
        }
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;

    let mut embed_tokens = req_lin("token_embd.weight", v, h)?;
    if catalog.get("token_embd.hadamard").is_some() {
        verify_sylvester_hadamard_512(catalog, "token_embd.hadamard")?;
        attach_rotation(catalog, &mut embed_tokens, "token_embd", true)?;
    }
    let final_norm = req_buf("output_norm.weight")?;
    let mut lm_head = match catalog.get("output.weight") {
        Some(loc) => loc_to_linear_desc(loc, v, h)?,
        None => embed_tokens,
    };
    if catalog.get("output.hadamard").is_some() {
        verify_sylvester_hadamard_512(catalog, "output.hadamard")?;
        attach_rotation(catalog, &mut lm_head, "output", true)?;
    }

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for (i, sched) in cfg.layer_schedule.iter().enumerate() {
        let l_hd = if sched.head_dim > 0 {
            sched.head_dim
        } else {
            cfg.head_dim
        };
        let l_nkv = if sched.num_kv_heads > 0 {
            sched.num_kv_heads
        } else {
            cfg.num_kv_heads
        };
        let q_dim = cfg.num_heads * l_hd;
        let kv_dim = l_nkv * l_hd;
        let lp = |stem: &str| format!("blk.{i}.{stem}.weight");
        let lrot_name = format!("blk.{i}.attn_q.hadamard");
        let layer_rot = if catalog.get(&lrot_name).is_some() {
            verify_sylvester_hadamard_512(catalog, &lrot_name)?;
            true
        } else {
            false
        };
        let req_rot =
            |stem: &str, rows: usize, cols: usize| -> Result<UnivLinearDesc, ModelError> {
                let mut lin = req_lin(&lp(stem), rows, cols)?;
                attach_rotation(catalog, &mut lin, &format!("blk.{i}.{stem}"), layer_rot)?;
                Ok(lin)
            };
        let opt_rot =
            |stem: &str, rows: usize, cols: usize| -> Result<UnivLinearDesc, ModelError> {
                let mut lin = opt_lin(&lp(stem), rows, cols)?;
                attach_rotation(catalog, &mut lin, &format!("blk.{i}.{stem}"), layer_rot)?;
                Ok(lin)
            };
        let input_norm = req_buf(&lp("attn_norm"))?;
        let post_attn_norm = opt_buf(&lp("post_attention_norm"))?;
        let pre_ffn_norm = req_buf(&lp("ffn_norm"))?;
        let post_ffn_norm = match catalog
            .get(&lp("post_ffw_norm"))
            .or_else(|| catalog.get(&lp("post_ffn_norm")))
        {
            Some(loc) => loc_to_buf_desc(loc)?,
            None => UnivBufDesc::default(),
        };

        let v_proj = if sched.k_eq_v {
            opt_rot("attn_v", kv_dim, h)?
        } else {
            req_rot("attn_v", kv_dim, h)?
        };
        let layer_scalar = opt_buf(&lp("layer_output_scale"))?;
        let moe = if cfg.enable_moe {
            let e = cfg.num_experts;
            let k = cfg.top_k_experts;
            let mi = cfg.moe_intermediate_size;
            let gate_up_exps = opt_lin(&lp("ffn_gate_up_exps"), e * 2 * mi, h)?;
            let (gate_exps, up_exps) = if gate_up_exps.present {
                (UnivLinearDesc::default(), UnivLinearDesc::default())
            } else {
                (
                    req_lin(&lp("ffn_gate_exps"), e * mi, h)?,
                    req_lin(&lp("ffn_up_exps"), e * mi, h)?,
                )
            };
            UnivMoeDesc {
                enabled: true,
                num_experts: e as u32,
                top_k: k as u32,
                moe_inter: mi as u32,
                router_proj: req_lin(&lp("ffn_gate_inp"), e, h)?,
                router_scale: opt_buf(&format!("blk.{i}.ffn_gate_inp.scale"))?,
                per_expert_scale: opt_buf(&format!("blk.{i}.ffn_down_exps.scale"))?,
                pre_ffn_norm_2: req_buf(&lp("pre_ffw_norm_2"))?,
                post_ffn_norm_1: req_buf(&lp("post_ffw_norm_1"))?,
                post_ffn_norm_2: req_buf(&lp("post_ffw_norm_2"))?,
                gate_exps,
                up_exps,
                gate_up_exps,
                down_exps: req_lin(&lp("ffn_down_exps"), e * h, mi)?,
            }
        } else {
            UnivMoeDesc::default()
        };

        layers.push(UnivLayerDesc {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q_proj: req_rot("attn_q", q_dim, h)?,
            k_proj: req_rot("attn_k", kv_dim, h)?,
            v_proj,
            o_proj: req_rot("attn_output", h, q_dim)?,
            attn_gate_proj: opt_rot("attn_gate", q_dim, h)?,
            q_norm: opt_buf(&lp("attn_q_norm"))?,
            k_norm: opt_buf(&lp("attn_k_norm"))?,
            gate_proj: req_rot("ffn_gate", inter, h)?,
            up_proj: req_rot("ffn_up", inter, h)?,
            down_proj: req_rot("ffn_down", h, inter)?,
            rope_theta: sched.rope_theta,
            sliding_window: sched.sliding_window,
            is_sliding: sched.is_sliding,
            has_rope: sched.has_rope,
            head_dim: l_hd as u32,
            num_kv_heads: l_nkv as u32,
            rotary_dim: sched.rotary_dim as u32,
            v_norm_weightless: sched.v_norm_weightless,
            layer_scalar,
            moe,
        });
    }

    let dflash = if let Some(df_dir) = dflash_dir {
        build_dflash_desc(&mut shard_paths, df_dir, cfg)?
    } else {
        UnivDFlashDesc::default()
    };

    let mut desc = UnivInitDesc {
        shard_paths,
        hidden_size: h as u32,
        intermediate_size: inter as u32,
        vocab_size: v as u32,
        num_layers: cfg.num_layers as u32,
        num_heads: cfg.num_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: cfg.post_norm_eps,
        attn_scale: cfg.attn_scale,
        qk_scale_factor: cfg.qk_scale_factor,
        embed_scale: cfg.embed_scale,
        output_multiplier: cfg.output_multiplier,
        final_logit_softcap: cfg.final_logit_softcap,
        norm_embed_weightless: cfg.norm_embed_weightless,
        layer_norms_zero_centered: cfg.layer_norms_zero_centered,
        final_norm_zero_centered: cfg.final_norm_zero_centered,
        qk_norm_mode: cfg.qk_norm_mode,
        use_gelu_tanh: cfg.use_gelu_tanh,
        interleaved_rope: cfg.interleaved_rope,
        kv_mode,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        dflash,
    };
    compact_referenced_shards(&mut desc);
    Ok(desc)
}
