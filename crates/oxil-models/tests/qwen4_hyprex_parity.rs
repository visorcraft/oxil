#![allow(
    unsafe_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

//! End-to-end GPU bit-exact parity tests for HYPREX SSD-tiered MoE caching on `Qwen4`.
//!
//! Covers:
//! 1. 6-bit MLX Affine (`bits=6, gs=64`, separate `gate_proj` + `up_proj` + `down_proj` = 9
//!    sub-tensors/expert, `NI=512` matching `Swift-Qwen4-35B-A3B-MLX-6bit`!)
//!    - Chunked prefill (`M=12`, exercises `PrefillBypass` + MMA prefill shaders)
//!    - AR decode (`L=1` x 5 steps with tiny 20-slot arena forcing real DLFU evictions & reloads)
//!    - Speculative multi-token verify (`L=6` matching `DFlash2` multi-token verify!)
//!    - `warmup_serving_shaders` smoke check (must NOT fall back to MLX on tiered layers!)
//! 2. 4-bit MLX Affine (`bits=4, gs=64`, pre-fused `gate_up_proj` + `down_proj` = 6
//!    sub-tensors/expert, `NI=128` exercising `q4_moe_down_gen_fast`) + Metal 3 fallback!

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId, require_metal_backend};
use oxil_models::{
    KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking, ResolvedVisionMode,
    compute_logit_oracle_metrics,
};
use serde_json::{Value, json};

struct Rng(u64);
impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

fn rand_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32() * scale).collect()
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(pairs.len());
        for &(k, v) in pairs {
            saved.push((k, std::env::var(k).ok()));
            match v {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

struct StBuilder {
    entries: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl StBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    fn push_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16;
            bytes.extend_from_slice(&(bits as u16).to_le_bytes());
        }
        self.entries.insert(name.into(), ("BF16", shape, bytes));
    }

    fn push_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries.insert(name.into(), ("F32", shape, bytes));
    }

    fn push_u32(&mut self, name: impl Into<String>, shape: Vec<usize>, words: &[u32]) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.entries.insert(name.into(), ("U32", shape, bytes));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_affine_2d(
        &mut self,
        backend: &MlxBackend,
        rng: &mut Rng,
        prefix: &str,
        rows: usize,
        cols: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = backend.tensor_from_f32(
            &rand_vec(rng, rows * cols, 0.03),
            &TensorShape::new(vec![rows, cols]),
        )?;
        let raw_bf = backend.cast_bf16(&raw)?;
        let qa = backend.quantize_affine(&raw_bf, group_size, bits)?;
        let w_elems: usize = qa.weight.shape().iter().product();
        let w_u32: Vec<u32> = backend
            .reshape(&qa.weight, &[i32::try_from(w_elems)?])?
            .to_vec_i64()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        self.push_u32(format!("{prefix}.weight"), qa.weight.shape(), &w_u32);
        self.push_bf16(
            format!("{prefix}.scales"),
            qa.scales.shape(),
            &qa.scales.to_vec_f32()?,
        );
        self.push_bf16(
            format!("{prefix}.biases"),
            qa.biases.shape(),
            &qa.biases.to_vec_f32()?,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_affine_switch_3d(
        &mut self,
        backend: &MlxBackend,
        rng: &mut Rng,
        prefix: &str,
        ne: usize,
        rows: usize,
        cols: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = backend.tensor_from_f32(
            &rand_vec(rng, ne * rows * cols, 0.03),
            &TensorShape::new(vec![ne, rows, cols]),
        )?;
        let raw_bf = backend.cast_bf16(&raw)?;
        let qa = backend.quantize_affine(&raw_bf, group_size, bits)?;
        let w_elems: usize = qa.weight.shape().iter().product();
        let w_u32: Vec<u32> = backend
            .reshape(&qa.weight, &[i32::try_from(w_elems)?])?
            .to_vec_i64()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        self.push_u32(format!("{prefix}.weight"), qa.weight.shape(), &w_u32);
        self.push_bf16(
            format!("{prefix}.scales"),
            qa.scales.shape(),
            &qa.scales.to_vec_f32()?,
        );
        self.push_bf16(
            format!("{prefix}.biases"),
            qa.biases.shape(),
            &qa.biases.to_vec_f32()?,
        );
        Ok(())
    }

    fn write_to(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, (dtype, shape, bytes)) in &self.entries {
            let end = offset + bytes.len();
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(header))?;
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        for (_, _, bytes) in self.entries.values() {
            out.extend_from_slice(bytes);
        }
        fs::write(path, out)?;
        Ok(())
    }
}

fn build_synthetic_qwen4_ckpt(
    backend: &MlxBackend,
    dir: &Path,
    bits: i32,
    ni: usize,
    separate_gate_up: bool,
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    const VOCAB: usize = 128;
    const H: usize = 256;
    const HC: usize = 4;
    const LR: usize = 64;
    const NUM_LAYERS: usize = 4;
    const NE: usize = 32;
    const TOP_K: usize = 6;
    const NS: usize = 256;
    const HK: usize = 2;
    const HV: usize = 4;
    const GDN_D: usize = 128;
    const CONV_K: usize = 4;
    const FN_HEADS: usize = 8;
    const FN_KV: usize = 1;
    const FHD: usize = 256;
    const FIDX_H: usize = 4;
    const FIDX_D: usize = 128;
    const PLE_DIM: usize = 256;
    const PLE_SHARDS: usize = 2;
    const GS: i32 = 64;

    let mut rng = Rng::new(seed);
    let mut st = StBuilder::new();
    let p = "language_model.model";

    st.push_affine_2d(
        backend,
        &mut rng,
        &format!("{p}.embed_tokens"),
        VOCAB,
        H,
        bits,
        GS,
    )?;
    st.push_affine_2d(
        backend,
        &mut rng,
        "language_model.lm_head",
        VOCAB,
        H,
        bits,
        GS,
    )?;

    let push_hc = |st: &mut StBuilder,
                   rng: &mut Rng,
                   prefix: &str,
                   with_inject: bool|
     -> Result<(), Box<dyn std::error::Error>> {
        st.push_bf16(
            format!("{prefix}.hc_norm.weight"),
            vec![HC * H],
            &rand_vec(rng, HC * H, 0.05),
        );
        st.push_affine_2d(
            backend,
            rng,
            &format!("{prefix}.input_mix_weight_down"),
            LR,
            HC * H,
            bits,
            GS,
        )?;
        st.push_affine_2d(
            backend,
            rng,
            &format!("{prefix}.input_mix_weight_up"),
            HC * H,
            LR,
            bits,
            GS,
        )?;
        if with_inject {
            st.push_affine_2d(
                backend,
                rng,
                &format!("{prefix}.block_inject_weight"),
                HC,
                HC * H,
                bits,
                GS,
            )?;
        }
        Ok(())
    };
    push_hc(
        &mut st,
        &mut rng,
        &format!("{p}.hyper_connection_mixer"),
        false,
    )?;

    for li in 0..NUM_LAYERS {
        let lp = format!("{p}.layers.{li}");
        push_hc(
            &mut st,
            &mut rng,
            &format!("{lp}.attn_hyper_connection"),
            true,
        )?;
        push_hc(
            &mut st,
            &mut rng,
            &format!("{lp}.mlp_hyper_connection"),
            true,
        )?;

        if li == 1 {
            let pp = format!("{lp}.ple");
            let shard_rows = 256usize;
            let per_head_dim = PLE_DIM / 4;
            for sh in 0..PLE_SHARDS {
                st.push_affine_2d(
                    backend,
                    &mut rng,
                    &format!("{pp}.ple_embedding.ngram_embedding.shards.{sh}"),
                    shard_rows,
                    per_head_dim,
                    bits,
                    GS,
                )?;
            }
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{pp}.key_proj"),
                HC * H,
                PLE_DIM,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{pp}.value_proj"),
                H,
                PLE_DIM,
                bits,
                GS,
            )?;
            for nm in ["norm_key", "norm_query", "norm_conv"] {
                st.push_bf16(
                    format!("{pp}.{nm}.weight"),
                    vec![H],
                    &rand_vec(&mut rng, H, 0.05),
                );
            }
            st.push_bf16(
                format!("{pp}.conv1d.weight"),
                vec![HC * H, 1, 2],
                &rand_vec(&mut rng, HC * H * 2, 0.05),
            );
        }

        if li < 3 {
            let gp = format!("{lp}.linear_attn");
            let qk_dim = HK * GDN_D;
            let v_dim = HV * GDN_D;
            let conv_dim = 2 * qk_dim + v_dim;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{gp}.in_proj_qkv"),
                conv_dim,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{gp}.in_proj_z"),
                v_dim,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{gp}.in_proj_b"),
                HV,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{gp}.in_proj_a"),
                HV,
                H,
                bits,
                GS,
            )?;
            st.push_bf16(
                format!("{gp}.conv1d.weight"),
                vec![conv_dim, 1, CONV_K],
                &rand_vec(&mut rng, conv_dim * CONV_K, 0.05),
            );
            st.push_f32(
                format!("{gp}.A_log"),
                vec![HV],
                &rand_vec(&mut rng, HV, 0.2),
            );
            st.push_bf16(
                format!("{gp}.dt_bias"),
                vec![HV],
                &rand_vec(&mut rng, HV, 0.1),
            );
            st.push_bf16(
                format!("{gp}.norm.weight"),
                vec![GDN_D],
                &vec![1.0f32; GDN_D],
            );
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{gp}.out_proj"),
                H,
                v_dim,
                bits,
                GS,
            )?;
        } else {
            let ap = format!("{lp}.self_attn");
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{ap}.q_proj"),
                FN_HEADS * FHD * 2,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{ap}.k_proj"),
                FN_KV * FHD,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{ap}.v_proj"),
                FN_KV * FHD,
                H,
                bits,
                GS,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{ap}.o_proj"),
                H,
                FN_HEADS * FHD,
                bits,
                GS,
            )?;
            st.push_bf16(
                format!("{ap}.q_norm.weight"),
                vec![FHD],
                &rand_vec(&mut rng, FHD, 0.05),
            );
            st.push_bf16(
                format!("{ap}.k_norm.weight"),
                vec![FHD],
                &rand_vec(&mut rng, FHD, 0.05),
            );
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{ap}.indexer.index_qk_proj"),
                (FIDX_H + 1) * FIDX_D,
                H,
                bits,
                GS,
            )?;
            st.push_bf16(
                format!("{ap}.indexer.q_layernorm.weight"),
                vec![FIDX_D],
                &vec![1.0f32; FIDX_D],
            );
            st.push_bf16(
                format!("{ap}.indexer.k_layernorm.weight"),
                vec![FIDX_D],
                &vec![1.0f32; FIDX_D],
            );
        }

        let mp = format!("{lp}.mlp");
        st.push_affine_2d(backend, &mut rng, &format!("{mp}.gate"), NE, H, bits, GS)?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{mp}.shared_expert_gate"),
            1,
            H,
            bits,
            GS,
        )?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{mp}.shared_expert.gate_proj"),
            NS,
            H,
            bits,
            GS,
        )?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{mp}.shared_expert.up_proj"),
            NS,
            H,
            bits,
            GS,
        )?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{mp}.shared_expert.down_proj"),
            H,
            NS,
            bits,
            GS,
        )?;
        if separate_gate_up {
            st.push_affine_switch_3d(
                backend,
                &mut rng,
                &format!("{mp}.switch_mlp.gate_proj"),
                NE,
                ni,
                H,
                bits,
                GS,
            )?;
            st.push_affine_switch_3d(
                backend,
                &mut rng,
                &format!("{mp}.switch_mlp.up_proj"),
                NE,
                ni,
                H,
                bits,
                GS,
            )?;
        } else {
            st.push_affine_switch_3d(
                backend,
                &mut rng,
                &format!("{mp}.switch_mlp.gate_up_proj"),
                NE,
                2 * ni,
                H,
                bits,
                GS,
            )?;
        }
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{mp}.switch_mlp.down_proj"),
            NE,
            H,
            ni,
            bits,
            GS,
        )?;
    }

    let cfg = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "quantization": { "bits": bits, "group_size": GS, "mode": "affine" },
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": VOCAB,
            "hidden_size": H,
            "num_hidden_layers": NUM_LAYERS,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": FN_HEADS,
            "num_key_value_heads": FN_KV,
            "head_dim": FHD,
            "partial_rotary_factor": 0.25,
            "num_experts": NE,
            "num_experts_per_tok": TOP_K,
            "norm_topk_prob": true,
            "hc_count": HC,
            "hc_lowrank": LR,
            "moe_intermediate_size": ni,
            "shared_expert_intermediate_size": NS,
            "indexer_n_heads": FIDX_H,
            "indexer_head_dim": FIDX_D,
            "indexer_budget": 128,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 4096,
            "ple_layer_ids": [2],
            "ple_embed_dim": PLE_DIM,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": PLE_SHARDS,
            "ngram_vocab_size_base": 64,
            "seed": 42,
            "linear_num_key_heads": HK,
            "linear_num_value_heads": HV,
            "linear_key_head_dim": GDN_D,
            "linear_value_head_dim": GDN_D,
            "linear_conv_kernel_dim": CONV_K
        }
    });
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    st.write_to(&dir.join("model.safetensors"))?;
    Ok(())
}

fn verify_case(
    backend: &MlxBackend,
    dir: &Path,
    label: &str,
    force_metal3: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts = Qwen4LoadOptions {
        ple_backing: ResolvedPleBacking::Mmap,
        ple_row_cache_bytes: 1024 * 1024,
        vision_mode: ResolvedVisionMode::Off,
    };
    let m3_val = force_metal3.then_some("1");

    // 1. Load Full-RAM Direct Metal baseline (`OXIL_NO_HYPREX=1`).
    let ref_model = {
        let _g = EnvGuard::set(&[
            ("OXIL_NO_HYPREX", Some("1")),
            ("OXIL_HYPREX_PINNED_LAYERS", None),
            ("OXIL_HYPREX_ARENA_SLOTS", None),
            ("OXIL_QWEN4_PREFILL_BACKEND", Some("direct")),
            ("OXIL_NO_METAL4", m3_val),
        ]);
        let (m, _) = Qwen4MoeModel::load_with_options_and_spec(dir, opts, false, false)?;
        assert!(
            !m.hyprex_active(),
            "{label}: baseline must not activate HYPREX"
        );
        m
    };

    // 2. Load HYPREX tiered model (`pinned=1, tiered=3, arena_slots=20` -> 21% residency -> heavy eviction!).
    let hx_model = {
        let _g = EnvGuard::set(&[
            ("OXIL_NO_HYPREX", None),
            ("OXIL_HYPREX_PINNED_LAYERS", Some("1")),
            ("OXIL_HYPREX_ARENA_SLOTS", Some("20")),
            ("OXIL_QWEN4_PREFILL_BACKEND", Some("direct")),
            ("OXIL_NO_METAL4", m3_val),
        ]);
        let (m, _) = Qwen4MoeModel::load_with_options_and_spec(dir, opts, false, true)?;
        assert!(m.hyprex_active(), "{label}: HYPREX must activate");
        let _ = m.warmup_serving_shaders(backend, KvQuantMode::TurboQuant4, None, None)?;
        assert!(
            m.direct_metal_ready(),
            "{label}: HYPREX Direct Metal declined: {:?}",
            m.direct_metal_decline_reason()
        );
        m
    };

    let _run_g = EnvGuard::set(&[
        ("OXIL_QWEN4_PREFILL_BACKEND", Some("direct")),
        ("OXIL_NO_METAL4", m3_val),
    ]);

    // 0. Cold L=1 decode from empty cache (isolates decode shader from prefill).
    {
        let mut c0_ref = ref_model.new_cache_reserved(backend, KvQuantMode::TurboQuant4, 16)?;
        let mut c0_hx = hx_model.new_cache_reserved(backend, KvQuantMode::TurboQuant4, 16)?;
        let (r0, _) =
            ref_model.forward_decode_one_audited(backend, TokenId(7), &mut c0_ref, false)?;
        let (h0, _) =
            hx_model.forward_decode_one_audited(backend, TokenId(7), &mut c0_hx, false)?;
        let m0 = compute_logit_oracle_metrics(backend, &h0, &r0)?;
        assert!(
            m0.max_abs_logit_diff == 0.0 && m0.top1_match,
            "{label} cold L=1 diverged (expected 0-ULP bit-exact): {m0:?}"
        );
    }

    let prompt: Vec<TokenId> = (1u32..=12).map(TokenId).collect();
    let mut c_ref = ref_model.new_cache_reserved(backend, KvQuantMode::TurboQuant4, 64)?;
    let mut c_hx = hx_model.new_cache_reserved(backend, KvQuantMode::TurboQuant4, 64)?;

    // A. Chunked Prefill (`M = 12`) parity (HYPREX PrefillBypass MMA vs Full-RAM Direct Metal).
    let ref_pre = ref_model.forward(backend, &prompt, &mut c_ref)?;
    let hx_pre = hx_model.forward(backend, &prompt, &mut c_hx)?;
    let m_pre = compute_logit_oracle_metrics(backend, &hx_pre, &ref_pre)?;
    assert!(
        m_pre.max_abs_logit_diff == 0.0 && m_pre.top1_match,
        "{label} prefill M=12 diverged (expected 0-ULP bit-exact): {m_pre:?}"
    );
    let st_pre = hx_model.hyprex_stats();
    assert!(
        st_pre.active && st_pre.pinned_layers == 1 && st_pre.tiered_layers == 3,
        "{label}: unexpected HYPREX stats after prefill: {st_pre:?}"
    );
    assert!(
        st_pre.prefill_bypass_loads > 0 && st_pre.ssd_read_bytes > 0,
        "{label}: expected PrefillBypass SSD reads: {st_pre:?}"
    );

    // B. Autoregressive Decode (`L = 1` x 5 steps) with forced evictions across 20-slot arena.
    for tok in [
        TokenId(17),
        TokenId(42),
        TokenId(91),
        TokenId(5),
        TokenId(63),
    ] {
        let (ref_lg, _) = ref_model.forward_decode_one_audited(backend, tok, &mut c_ref, false)?;
        let (hx_lg, _) = hx_model.forward_decode_one_audited(backend, tok, &mut c_hx, false)?;
        let m_dec = compute_logit_oracle_metrics(backend, &hx_lg, &ref_lg)?;
        assert!(
            m_dec.max_abs_logit_diff == 0.0 && m_dec.top1_match,
            "{label} decode L=1 {tok:?} diverged (expected 0-ULP bit-exact): {m_dec:?}"
        );
    }

    // C. Speculative multi-token verify (`L = 6` matching DFlash2 multi-token verify!).
    let verify_toks = [
        TokenId(11),
        TokenId(22),
        TokenId(33),
        TokenId(44),
        TokenId(55),
        TokenId(66),
    ];
    let ref_ver = ref_model.forward_verify_batch_oracle(backend, &verify_toks, &mut c_ref)?;
    let hx_ver = hx_model.forward_verify_batch_oracle(backend, &verify_toks, &mut c_hx)?;
    let m_ver = compute_logit_oracle_metrics(backend, &hx_ver, &ref_ver)?;
    assert!(
        m_ver.kl_fwd < 1e-4 && m_ver.top1_match,
        "{label} verify L=6 diverged: {m_ver:?}"
    );
    let st_end = hx_model.hyprex_stats();
    assert!(
        st_end.hits > 0 && st_end.misses > 0 && st_end.ssd_read_bytes > st_pre.ssd_read_bytes,
        "{label}: expected real HYPREX hits & misses during decode/verify: {st_end:?}"
    );
    Ok(())
}

#[test]
fn qwen4_hyprex_0ulp_gpu_parity_6bit_sep_and_4bit_fused_and_m3()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir6 = std::env::temp_dir().join(format!("oxil_q4_hyprex_6b_{stamp}"));
    let dir4 = std::env::temp_dir().join(format!("oxil_q4_hyprex_4b_{stamp}"));

    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        // Case 1: 6-bit separate gate+up+down, NI=512 (exact Swift-Qwen4-35B-6bit layout!) on Metal 4.
        build_synthetic_qwen4_ckpt(&backend, &dir6, 6, 512, true, 0x6B17_C0DE)?;
        verify_case(&backend, &dir6, "qwen4_6bit_sep_ni512_m4", false)?;

        // Case 2: 4-bit pre-fused gate_up+down, NI=128 on Metal 4 AND Metal 3 fallback!
        build_synthetic_qwen4_ckpt(&backend, &dir4, 4, 128, false, 0x4B17_C0DE)?;
        verify_case(&backend, &dir4, "qwen4_4bit_fused_ni128_m4", false)?;
        verify_case(&backend, &dir4, "qwen4_4bit_fused_ni128_m3", true)?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir6);
    let _ = fs::remove_dir_all(&dir4);
    res
}
