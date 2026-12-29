#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

//! End-to-end GPU Direct Metal 4 vs MLX oracle parity test for `Qwen3.8-Flash-Next`
//! (`model_type: "qwen4_exp"` / `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` geometry):
//! - `model_type: "qwen4_exp"`, `text_config.model_type: "qwen4_exp_text"`
//! - `num_experts = 512`, `num_experts_per_tok = 10` (exercises `route_pack`, `sel_e[16]`,
//!   `down_combine_l1` `part[17][8]`, and prefill/batch top-10 routing)
//! - `num_attention_heads = 24`, `num_key_value_heads = 2` (`GQA = 12`, non-GQA8!)
//! - `linear_num_key_heads = 2`, `linear_num_value_heads = 6` (`GDN HV/HK = 3:1`!)
//! - `hc_lowrank = 320` (`> 256`), quantized 8-bit HC + `shared_expert_gate` + `indexer` (`oQ4e`)
//! - `ple_layer_ids = [2]`, `ple_embed_dim = 256` (`== H`), `NI = 128` (`NI % 512 != 0`)

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId, require_metal_backend};
use oxil_models::{
    BatchLogitsMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode, compute_logit_oracle_metrics,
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
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, (dtype, shape, bytes)) in &self.entries {
            let end = offset + bytes.len();
            hdr.insert(
                name.clone(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr))?;
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        for (_, _, bytes) in self.entries.values() {
            file_bytes.extend_from_slice(bytes);
        }
        fs::write(path, file_bytes)?;
        Ok(())
    }
}

fn build_synthetic_qwen4_exp(
    backend: &MlxBackend,
    dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    const H: usize = 256;
    const HC: usize = 4;
    const LR: usize = 320;
    const VOCAB: usize = 128;
    const NE: usize = 512;
    const TOP_K: usize = 10;
    const NI: usize = 128;
    const NS: usize = 128;
    const HK: usize = 2;
    const HV: usize = 6; // HV / HK = 3 (matches Qwen3.8-Flash-Next 48/16!)
    const GDN_D: usize = 128;
    const CONV_K: usize = 4;
    const PLE_DIM: usize = 256;
    const PLE_SHARDS: usize = 2;
    const FN_HEADS: usize = 24;
    const FN_KV: usize = 2; // GQA = 12 (matches Qwen3.8-Flash-Next 24/2!)
    const FHD: usize = 256;
    const FIDX_H: usize = 4;
    const FIDX_D: usize = 128;
    const NUM_LAYERS: usize = 4;

    let mut rng = Rng::new(0x38F1_A540_u64);
    let mut st = StBuilder::new();
    let mut q_over = serde_json::Map::new();
    let q8 = json!({ "bits": 8, "group_size": 64, "mode": "affine" });

    st.push_affine_2d(
        backend,
        &mut rng,
        "language_model.model.embed_tokens",
        VOCAB,
        H,
        8,
        64,
    )?;
    q_over.insert("language_model.model.embed_tokens".into(), q8.clone());
    st.push_affine_2d(backend, &mut rng, "language_model.lm_head", VOCAB, H, 8, 64)?;
    q_over.insert("language_model.lm_head".into(), q8.clone());

    let add_hc_q8 = |st: &mut StBuilder,
                     rng: &mut Rng,
                     q_over: &mut serde_json::Map<String, Value>,
                     p: &str,
                     combine: bool|
     -> Result<(), Box<dyn std::error::Error>> {
        st.push_bf16(
            format!("{p}.hc_norm.weight"),
            vec![HC * H],
            &vec![0.0; HC * H],
        );
        let d_key = format!("{p}.input_mix_weight_down");
        st.push_affine_2d(backend, rng, &d_key, LR, HC * H, 8, 64)?;
        q_over.insert(d_key, q8.clone());
        let u_key = format!("{p}.input_mix_weight_up");
        st.push_affine_2d(backend, rng, &u_key, HC * H, LR, 8, 64)?;
        q_over.insert(u_key, q8.clone());
        if combine {
            let i_key = format!("{p}.block_inject_weight");
            st.push_affine_2d(backend, rng, &i_key, HC, HC * H, 8, 64)?;
            q_over.insert(i_key, q8.clone());
        }
        Ok(())
    };
    add_hc_q8(
        &mut st,
        &mut rng,
        &mut q_over,
        "language_model.model.hyper_connection_mixer",
        false,
    )?;

    for idx in 0..NUM_LAYERS {
        let lp = format!("language_model.model.layers.{idx}");
        add_hc_q8(
            &mut st,
            &mut rng,
            &mut q_over,
            &format!("{lp}.attn_hyper_connection"),
            true,
        )?;
        add_hc_q8(
            &mut st,
            &mut rng,
            &mut q_over,
            &format!("{lp}.mlp_hyper_connection"),
            true,
        )?;

        if idx == 1 {
            let per_shard_rows = 256usize;
            let per_head_dim = PLE_DIM / 4;
            for sh in 0..PLE_SHARDS {
                let sp = format!("{lp}.ple.ple_embedding.ngram_embedding.shards.{sh}");
                st.push_affine_2d(backend, &mut rng, &sp, per_shard_rows, per_head_dim, 4, 32)?;
                q_over.insert(sp, json!({ "bits": 4, "group_size": 32, "mode": "affine" }));
            }
            for (nm, rows) in [("key_proj", HC * H), ("value_proj", H)] {
                let k = format!("{lp}.ple.{nm}");
                st.push_affine_2d(backend, &mut rng, &k, rows, PLE_DIM, 8, 64)?;
                q_over.insert(k, q8.clone());
            }
            st.push_bf16(format!("{lp}.ple.norm_key.weight"), vec![H], &vec![0.0; H]);
            st.push_bf16(
                format!("{lp}.ple.norm_query.weight"),
                vec![H],
                &vec![0.0; H],
            );
            st.push_bf16(format!("{lp}.ple.norm_conv.weight"), vec![H], &vec![0.0; H]);
            st.push_bf16(
                format!("{lp}.ple.conv1d.weight"),
                vec![HC * H, 1, 2],
                &rand_vec(&mut rng, HC * H * 2, 0.05),
            );
        }

        if idx == 3 {
            for (nm, r, c) in [
                ("q_proj", FN_HEADS * FHD * 2, H),
                ("k_proj", FN_KV * FHD, H),
                ("v_proj", FN_KV * FHD, H),
                ("indexer.index_qk_proj", (FIDX_H + 1) * FIDX_D, H),
                ("o_proj", H, FN_HEADS * FHD),
            ] {
                let k = format!("{lp}.self_attn.{nm}");
                st.push_affine_2d(backend, &mut rng, &k, r, c, 8, 64)?;
                q_over.insert(k, q8.clone());
            }
            st.push_bf16(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![FHD],
                &vec![0.0; FHD],
            );
            st.push_bf16(
                format!("{lp}.self_attn.k_norm.weight"),
                vec![FHD],
                &vec![0.0; FHD],
            );
            st.push_bf16(
                format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                vec![FIDX_D],
                &vec![0.0; FIDX_D],
            );
            st.push_bf16(
                format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                vec![FIDX_D],
                &vec![0.0; FIDX_D],
            );
        } else {
            let conv_dim = (2 * HK + HV) * GDN_D;
            let z_dim = HV * GDN_D;
            for (nm, r, c) in [
                ("in_proj_qkv", conv_dim, H),
                ("in_proj_z", z_dim, H),
                ("in_proj_b", HV, H),
                ("in_proj_a", HV, H),
                ("out_proj", H, z_dim),
            ] {
                let k = format!("{lp}.linear_attn.{nm}");
                st.push_affine_2d(backend, &mut rng, &k, r, c, 8, 64)?;
                q_over.insert(k, q8.clone());
            }
            st.push_bf16(
                format!("{lp}.linear_attn.conv1d.weight"),
                vec![conv_dim, 1, CONV_K],
                &rand_vec(&mut rng, conv_dim * CONV_K, 0.05),
            );
            st.push_f32(format!("{lp}.linear_attn.A_log"), vec![HV], &[-1.0; HV]);
            st.push_bf16(format!("{lp}.linear_attn.dt_bias"), vec![HV], &[0.1; HV]);
            st.push_bf16(
                format!("{lp}.linear_attn.norm.weight"),
                vec![GDN_D],
                &vec![1.0; GDN_D],
            );
        }

        st.push_bf16(
            format!("{lp}.mlp.gate.weight"),
            vec![NE, H],
            &rand_vec(&mut rng, NE * H, 0.05),
        );
        let sg_key = format!("{lp}.mlp.shared_expert_gate");
        st.push_affine_2d(backend, &mut rng, &sg_key, 1, H, 8, 64)?;
        q_over.insert(sg_key, q8.clone());
        for (nm, r, c) in [
            ("gate_proj", NS, H),
            ("up_proj", NS, H),
            ("down_proj", H, NS),
        ] {
            let k = format!("{lp}.mlp.shared_expert.{nm}");
            st.push_affine_2d(backend, &mut rng, &k, r, c, 8, 64)?;
            q_over.insert(k, q8.clone());
        }
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.gate_proj"),
            NE,
            NI,
            H,
            4,
            64,
        )?;
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.up_proj"),
            NE,
            NI,
            H,
            4,
            64,
        )?;
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.down_proj"),
            NE,
            H,
            NI,
            4,
            64,
        )?;
    }

    let mut quant_obj = serde_json::Map::new();
    quant_obj.insert("bits".into(), json!(4));
    quant_obj.insert("group_size".into(), json!(64));
    quant_obj.insert("mode".into(), json!("affine"));
    for (k, v) in q_over {
        quant_obj.insert(k, v);
    }
    let cfg = json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "quantization": Value::Object(quant_obj),
        "text_config": {
            "model_type": "qwen4_exp_text",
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
            "moe_intermediate_size": NI,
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

#[test]
fn qwen38_flash_next_qwen4_exp_direct_metal_parity() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_qwen4_exp_e2e_{stamp}"));
    build_synthetic_qwen4_exp(&backend, &dir)?;

    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let model = Qwen4MoeModel::load_with_options(
            &dir,
            Qwen4LoadOptions {
                ple_backing: ResolvedPleBacking::Mmap,
                ple_row_cache_bytes: 1024 * 1024,
                vision_mode: ResolvedVisionMode::Off,
            },
        )?;

        let prompt: Vec<TokenId> = (1u32..=20).map(TokenId).collect();
        let mut c_ref = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let mut c_dir = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;

        // 1. Cold prefill (`T = 20`) — exercises `oxil_q4_moe_prefill_route` with NE=512, TOPK=10!
        let _ = model.forward(&backend, &prompt, &mut c_ref)?;
        let _ = model.forward(&backend, &prompt, &mut c_dir)?;

        // 2. Autoregressive decode (`L = 1` x 4 steps) — Direct Metal 4 vs unfused libmlx oracle!
        for step_tok in [TokenId(17), TokenId(42), TokenId(91), TokenId(5)] {
            let (ref_lg, _) =
                model.forward_decode_reference_one(&backend, step_tok, &mut c_ref, false)?;
            let (dir_lg, _) =
                model.forward_decode_one_audited(&backend, step_tok, &mut c_dir, false)?;
            assert!(
                model.direct_metal_ready(),
                "expected Direct Metal active for qwen4_exp (declined: {:?})",
                model.direct_metal_decline_reason()
            );
            let m = compute_logit_oracle_metrics(&backend, &dir_lg, &ref_lg)?;
            assert!(
                m.kl_fwd < 5e-4 && m.top1_match,
                "qwen4_exp decode diverged on {step_tok:?}: {m:?}"
            );
        }

        // 3. Continuous batching (`B = 2`) — Direct Metal 4 batch step vs sequential reference!
        let mut cb0 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let mut cb1 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let mut cr0 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let mut cr1 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let p0: Vec<TokenId> = (3u32..=10).map(TokenId).collect();
        let p1: Vec<TokenId> = (11u32..=22).map(TokenId).collect();
        let _ = model.forward(&backend, &p0, &mut cb0)?;
        let _ = model.forward(&backend, &p1, &mut cb1)?;
        let _ = model.forward(&backend, &p0, &mut cr0)?;
        let _ = model.forward(&backend, &p1, &mut cr1)?;

        let (r0, _) = model.forward_decode_reference_one(&backend, TokenId(33), &mut cr0, false)?;
        let (r1, _) = model.forward_decode_reference_one(&backend, TokenId(77), &mut cr1, false)?;
        let bout = model.forward_batch_step(
            &backend,
            &[1001, 1002],
            &[TokenId(33), TokenId(77)],
            &mut [&mut cb0, &mut cb1],
            BatchLogitsMode::LogitsAndArgmax,
        )?;
        assert!(
            bout.used_direct_metal,
            "expected Direct Metal active for qwen4_exp continuous batching"
        );
        let blg = bout.logits.as_ref().ok_or("missing batch logits")?;
        let vocab = i32::try_from(model.config().vocab_size)?;
        let b0 = backend.slice(blg, &[0, 0], &[1, vocab])?;
        let b1 = backend.slice(blg, &[1, 0], &[2, vocab])?;
        let m0 = compute_logit_oracle_metrics(&backend, &b0, &r0)?;
        let m1 = compute_logit_oracle_metrics(&backend, &b1, &r1)?;
        assert!(
            m0.kl_fwd < 5e-4 && m0.top1_match && m1.kl_fwd < 5e-4 && m1.top1_match,
            "qwen4_exp batch diverged: m0={m0:?}, m1={m1:?}"
        );
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}
