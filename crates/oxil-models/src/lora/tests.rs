use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use oxil_backend::RawDType;
use serde_json::{Value, json};

use crate::cpu_affine::f32_to_bf16_rne;
use crate::lora::{LoraMergeOpts, merge_lora_checkpoint, resolve_runtime_adapter_dir};
use crate::safetensors_catalog::{SafetensorsCatalog, ShardLayout};

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("oxil_lora_test_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_test_st(
    path: &Path,
    tensors: &BTreeMap<String, (&str, Vec<usize>, Vec<u8>)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (k, (dt, shape, bytes)) in tensors {
        let end = off + bytes.len();
        header.insert(
            k.clone(),
            json!({ "dtype": dt, "shape": shape, "data_offsets": [off, end] }),
        );
        off = end;
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(header))?;
    while !hbytes.len().is_multiple_of(8) {
        hbytes.push(b' ');
    }
    let mut f = File::create(path)?;
    f.write_all(&u64::try_from(hbytes.len())?.to_le_bytes())?;
    f.write_all(&hbytes)?;
    for (_, _, bytes) in tensors.values() {
        f.write_all(bytes)?;
    }
    Ok(())
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn quantize_4bit_gs64(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    symmetric: bool,
) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>) {
    let n_groups = in_dim / 64;
    let w_row_b = in_dim / 2;
    let mut wb = vec![0u8; out_dim * w_row_b];
    let mut sb = vec![0u8; out_dim * n_groups * 2];
    let mut bb = (!symmetric).then(|| vec![0u8; out_dim * n_groups * 2]);
    for r in 0..out_dim {
        for g in 0..n_groups {
            let sl = &w[r * in_dim + g * 64..r * in_dim + (g + 1) * 64];
            let lo = if symmetric {
                0.0
            } else {
                sl.iter().copied().fold(f32::INFINITY, f32::min)
            };
            let hi = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = if hi > lo { (hi - lo) / 15.0 } else { 1.0 };
            let sc_u = f32_to_bf16_rne(sc);
            let sc_q = f32::from_bits(u32::from(sc_u) << 16);
            let bi_u = f32_to_bf16_rne(lo);
            let bi_q = f32::from_bits(u32::from(bi_u) << 16);
            sb[(r * n_groups + g) * 2..(r * n_groups + g) * 2 + 2]
                .copy_from_slice(&sc_u.to_le_bytes());
            if let Some(ref mut bvec) = bb {
                bvec[(r * n_groups + g) * 2..(r * n_groups + g) * 2 + 2]
                    .copy_from_slice(&bi_u.to_le_bytes());
            }
            for (j, &val) in sl.iter().enumerate().take(64) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q = (((val - bi_q) / sc_q).round().clamp(0.0, 15.0)) as u8;
                let idx = r * w_row_b + g * 32 + j / 2;
                if j % 2 == 0 {
                    wb[idx] |= q;
                } else {
                    wb[idx] |= q << 4;
                }
            }
        }
    }
    (wb, sb, bb)
}

fn dequant_4bit_gs64(
    wb: &[u8],
    sb: &[u8],
    bb: Option<&[u8]>,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let n_groups = in_dim / 64;
    let w_row_b = in_dim / 2;
    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for g in 0..n_groups {
            let off = (r * n_groups + g) * 2;
            let sc = f32::from_bits(u32::from(u16::from_le_bytes([sb[off], sb[off + 1]])) << 16);
            let bi = bb.map_or(0.0, |b| {
                f32::from_bits(u32::from(u16::from_le_bytes([b[off], b[off + 1]])) << 16)
            });
            for j in 0..64 {
                let byte = wb[r * w_row_b + g * 32 + j / 2];
                let q = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                out[r * in_dim + g * 64 + j] = f32::from(q).mul_add(sc, bi);
            }
        }
    }
    out
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
fn oxil_zap_handles_zero_delta_shard_split_symmetric_and_runtime_cache()
-> Result<(), Box<dyn std::error::Error>> {
    let base_tmp = TempDir::new("base")?;
    let adapter_tmp = TempDir::new("adapter")?;
    let zero_out = TempDir::new("zero")?;
    let full_out = TempDir::new("full")?;
    let cache_tmp = TempDir::new("cache")?;

    let (out_dim, in_dim, rank) = (16usize, 64usize, 4usize);
    let w0: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let w1_sym: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 13) as f32) * 0.04)
        .collect();
    let w_lm: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.03)
        .collect();

    let (w0_b, s0_b, b0_b) = quantize_4bit_gs64(&w0, out_dim, in_dim, false);
    let (w1_b, s1_b, _) = quantize_4bit_gs64(&w1_sym, out_dim, in_dim, true);
    let b0_b = b0_b.ok_or("expected asymmetric biases")?;

    // Shard-split layout: `q_proj.weight` in shard 1, `q_proj.scales`/`biases` in shard 2!
    let mut shard1 = BTreeMap::new();
    shard1.insert(
        "language_model.model.layers.0.self_attn.q_proj.weight".to_owned(),
        ("U32", vec![out_dim, in_dim / 8], w0_b),
    );
    shard1.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".to_owned(),
        ("U32", vec![out_dim, in_dim / 8], w1_b),
    );
    shard1.insert(
        "language_model.model.layers.0.mlp.gate_proj.scales".to_owned(),
        ("BF16", vec![out_dim, 1], s1_b),
    );
    let mut shard2 = BTreeMap::new();
    shard2.insert(
        "language_model.model.layers.0.self_attn.q_proj.scales".to_owned(),
        ("BF16", vec![out_dim, 1], s0_b),
    );
    shard2.insert(
        "language_model.model.layers.0.self_attn.q_proj.biases".to_owned(),
        ("BF16", vec![out_dim, 1], b0_b),
    );
    shard2.insert(
        "language_model.lm_head.weight".to_owned(),
        ("BF16", vec![out_dim, in_dim], bf16_bytes(&w_lm)),
    );
    shard2.insert(
        "language_model.model.norm.weight".to_owned(),
        ("BF16", vec![in_dim], bf16_bytes(&vec![1.0; in_dim])),
    );

    write_test_st(
        &base_tmp.0.join("model-00001-of-00002.safetensors"),
        &shard1,
    )?;
    write_test_st(
        &base_tmp.0.join("model-00002-of-00002.safetensors"),
        &shard2,
    )?;
    let mut wm = serde_json::Map::new();
    for k in shard1.keys() {
        wm.insert(k.clone(), json!("model-00001-of-00002.safetensors"));
    }
    for k in shard2.keys() {
        wm.insert(k.clone(), json!("model-00002-of-00002.safetensors"));
    }
    fs::write(
        base_tmp.0.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&json!({ "weight_map": wm }))?,
    )?;
    fs::write(
        base_tmp.0.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
        }))?,
    )?;

    // Adapter exercises: PEFT `base_model.model.` + swapped `model.language_model.`,
    // MLX `lora_a`/`lora_b` orientation, and bare `lm_head` unique-suffix fallback!
    let a_vals: Vec<f32> = (0..rank * in_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let b_vals: Vec<f32> = (0..out_dim * rank)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.08)
        .collect();
    let mut a_mlx = vec![0.0f32; in_dim * rank];
    for r in 0..rank {
        for c in 0..in_dim {
            a_mlx[c * rank + r] = a_vals[r * in_dim + c];
        }
    }
    let mut b_mlx = vec![0.0f32; rank * out_dim];
    for o in 0..out_dim {
        for r in 0..rank {
            b_mlx[r * out_dim + o] = b_vals[o * rank + r];
        }
    }

    let mut ad = BTreeMap::new();
    ad.insert(
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight".to_owned(),
        (
            "F32",
            vec![rank, in_dim],
            a_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    );
    ad.insert(
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight".to_owned(),
        (
            "F32",
            vec![out_dim, rank],
            b_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    );
    ad.insert(
        "language_model.model.layers.0.mlp.gate_proj.lora_a".to_owned(),
        ("BF16", vec![in_dim, rank], bf16_bytes(&a_mlx)),
    );
    ad.insert(
        "language_model.model.layers.0.mlp.gate_proj.lora_b".to_owned(),
        ("BF16", vec![rank, out_dim], bf16_bytes(&b_mlx)),
    );
    ad.insert(
        "lm_head.lora_A.weight".to_owned(),
        (
            "F32",
            vec![rank, in_dim],
            a_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    );
    ad.insert(
        "lm_head.lora_B.weight".to_owned(),
        (
            "F32",
            vec![out_dim, rank],
            b_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    );
    write_test_st(&adapter_tmp.0.join("adapter_model.safetensors"), &ad)?;
    fs::write(
        adapter_tmp.0.join("adapter_config.json"),
        serde_json::to_vec_pretty(&json!({ "r": rank, "lora_alpha": 8.0 }))?,
    )?;

    // 1. Zero-delta pass-through must preserve every tensor byte-identically.
    let rep0 = merge_lora_checkpoint(&LoraMergeOpts {
        base_dir: base_tmp.0.clone(),
        adapter_path: adapter_tmp.0.clone(),
        output_dir: zero_out.0.clone(),
        scale: 0.0,
    })?;
    assert_eq!(rep0.manifest.merged_modules, 0);
    assert_eq!(rep0.manifest.passthrough_tensors, 7);
    let base_cat = SafetensorsCatalog::open(
        &base_tmp.0,
        ShardLayout {
            index_names: &["model.safetensors.index.json"],
            prefer_single: true,
        },
    )?;
    let zero_cat = SafetensorsCatalog::open(
        &zero_out.0,
        ShardLayout {
            index_names: &["model.safetensors.index.json"],
            prefer_single: true,
        },
    )?;
    for (k, bsi, bm) in base_cat.tensors() {
        let (zsi, zm) = zero_cat.get(k).ok_or("missing passthrough key")?;
        assert_eq!(
            &base_cat.shards[bsi].file_bytes()[bm.file_start..bm.file_end],
            &zero_cat.shards[zsi].file_bytes()[zm.file_start..zm.file_end],
            "zero-delta tensor {k} differed"
        );
    }

    // 2. Full merge: verify shard-split reunion, symmetric bias synthesis, and numerical accuracy.
    let rep1 = merge_lora_checkpoint(&LoraMergeOpts {
        base_dir: base_tmp.0.clone(),
        adapter_path: adapter_tmp.0.clone(),
        output_dir: full_out.0.clone(),
        scale: 1.0,
    })?;
    assert_eq!(rep1.manifest.merged_modules, 3);
    assert_eq!(rep1.manifest.synthesized_biases, 1);
    assert_eq!(rep1.manifest.passthrough_tensors, 1);
    let full_cat = SafetensorsCatalog::open(
        &full_out.0,
        ShardLayout {
            index_names: &["model.safetensors.index.json"],
            prefer_single: true,
        },
    )?;
    // Shard-split q_proj scales/biases must now live in shard 0 alongside q_proj.weight!
    let (qw_s, qw_m) = full_cat
        .get("language_model.model.layers.0.self_attn.q_proj.weight")
        .ok_or("qw")?;
    let (qs_s, qs_m) = full_cat
        .get("language_model.model.layers.0.self_attn.q_proj.scales")
        .ok_or("qs")?;
    let (qb_s, qb_m) = full_cat
        .get("language_model.model.layers.0.self_attn.q_proj.biases")
        .ok_or("qb")?;
    assert_eq!(qw_s, qs_s);
    assert_eq!(qw_s, qb_s);
    // Symmetric gate_proj must now have synthesized biases in the same shard!
    let (gw_s, gw_m) = full_cat
        .get("language_model.model.layers.0.mlp.gate_proj.weight")
        .ok_or("gw")?;
    let (gs_s, gs_m) = full_cat
        .get("language_model.model.layers.0.mlp.gate_proj.scales")
        .ok_or("gs")?;
    let (gb_s, gb_m) = full_cat
        .get("language_model.model.layers.0.mlp.gate_proj.biases")
        .ok_or("gb")?;
    assert_eq!(gw_s, gs_s);
    assert_eq!(gw_s, gb_s);

    // Check numerical delta = (alpha / r) * (B @ A) = 2.0 * (B @ A) on both quantized & dense lm_head.
    let mut delta = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let mut acc = 0.0f32;
            for k in 0..rank {
                acc += b_vals[r * rank + k] * a_vals[k * in_dim + c];
            }
            delta[r * in_dim + c] = acc * 2.0;
        }
    }
    let q_base = dequant_4bit_gs64(
        &base_cat.shards[0].file_bytes()[base_cat
            .get("language_model.model.layers.0.self_attn.q_proj.weight")
            .ok_or("bw")?
            .1
            .file_start
            ..base_cat
                .get("language_model.model.layers.0.self_attn.q_proj.weight")
                .ok_or("bw")?
                .1
                .file_end],
        &base_cat.shards[1].file_bytes()[base_cat
            .get("language_model.model.layers.0.self_attn.q_proj.scales")
            .ok_or("bs")?
            .1
            .file_start
            ..base_cat
                .get("language_model.model.layers.0.self_attn.q_proj.scales")
                .ok_or("bs")?
                .1
                .file_end],
        Some(
            &base_cat.shards[1].file_bytes()[base_cat
                .get("language_model.model.layers.0.self_attn.q_proj.biases")
                .ok_or("bb")?
                .1
                .file_start
                ..base_cat
                    .get("language_model.model.layers.0.self_attn.q_proj.biases")
                    .ok_or("bb")?
                    .1
                    .file_end],
        ),
        out_dim,
        in_dim,
    );
    let q_exact_target: Vec<f32> = q_base.iter().zip(&delta).map(|(a, b)| a + b).collect();
    let (exp_wb, exp_sb, exp_bb) = quantize_4bit_gs64(&q_exact_target, out_dim, in_dim, false);
    let exp_bb = exp_bb.ok_or("exp_bb")?;
    assert_eq!(
        &full_cat.shards[qw_s].file_bytes()[qw_m.file_start..qw_m.file_end],
        exp_wb.as_slice(),
        "4-bit merged packed weight must match bit-for-bit oracle"
    );
    assert_eq!(
        &full_cat.shards[qs_s].file_bytes()[qs_m.file_start..qs_m.file_end],
        exp_sb.as_slice(),
        "4-bit merged scales must match bit-for-bit oracle"
    );
    assert_eq!(
        &full_cat.shards[qb_s].file_bytes()[qb_m.file_start..qb_m.file_end],
        exp_bb.as_slice(),
        "4-bit merged biases must match bit-for-bit oracle"
    );
    let q_got = dequant_4bit_gs64(
        &full_cat.shards[qw_s].file_bytes()[qw_m.file_start..qw_m.file_end],
        &full_cat.shards[qs_s].file_bytes()[qs_m.file_start..qs_m.file_end],
        Some(&full_cat.shards[qb_s].file_bytes()[qb_m.file_start..qb_m.file_end]),
        out_dim,
        in_dim,
    );
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for i in 0..q_got.len() {
        let exp = q_exact_target[i];
        err2 += f64::from(q_got[i] - exp).powi(2);
        ref2 += f64::from(exp).powi(2);
    }
    let rel_rms = (err2 / ref2).sqrt();
    assert!(rel_rms < 0.08, "4-bit merged rel_rms too high: {rel_rms}");

    let g_base = dequant_4bit_gs64(
        &base_cat.shards[0].file_bytes()[base_cat
            .get("language_model.model.layers.0.mlp.gate_proj.weight")
            .ok_or("gbw")?
            .1
            .file_start
            ..base_cat
                .get("language_model.model.layers.0.mlp.gate_proj.weight")
                .ok_or("gbw")?
                .1
                .file_end],
        &base_cat.shards[0].file_bytes()[base_cat
            .get("language_model.model.layers.0.mlp.gate_proj.scales")
            .ok_or("gbs")?
            .1
            .file_start
            ..base_cat
                .get("language_model.model.layers.0.mlp.gate_proj.scales")
                .ok_or("gbs")?
                .1
                .file_end],
        None,
        out_dim,
        in_dim,
    );
    let g_got = dequant_4bit_gs64(
        &full_cat.shards[gw_s].file_bytes()[gw_m.file_start..gw_m.file_end],
        &full_cat.shards[gs_s].file_bytes()[gs_m.file_start..gs_m.file_end],
        Some(&full_cat.shards[gb_s].file_bytes()[gb_m.file_start..gb_m.file_end]),
        out_dim,
        in_dim,
    );
    let mut g_err2 = 0.0f64;
    let mut g_ref2 = 0.0f64;
    for i in 0..g_got.len() {
        let exp = g_base[i] + delta[i];
        g_err2 += f64::from(g_got[i] - exp).powi(2);
        g_ref2 += f64::from(exp).powi(2);
    }
    assert!(
        (g_err2 / g_ref2).sqrt() < 0.08,
        "symmetric merged rel_rms too high"
    );

    let (lm_s, lm_m) = full_cat.get("language_model.lm_head.weight").ok_or("lm")?;
    let lm_got = crate::lora::quant::decode_dense_f32(
        &full_cat.shards[lm_s].file_bytes()[lm_m.file_start..lm_m.file_end],
        RawDType::Bf16,
        &lm_m.shape,
    )?;
    for i in 0..lm_got.len() {
        let exp = w_lm[i] + delta[i];
        assert!(
            (lm_got[i] - exp).abs() < 5e-3,
            "lm_head mismatch at {i}: {} vs {exp}",
            lm_got[i]
        );
    }

    // 3. Runtime cache: first call merges, second hits cache, adapter mutation invalidates.
    let (dir1, m1, hit1) =
        resolve_runtime_adapter_dir(&base_tmp.0, &adapter_tmp.0, 1.0, &cache_tmp.0)?;
    assert!(!hit1);
    assert_eq!(m1.merged_modules, 3);
    let (dir2, m2, hit2) =
        resolve_runtime_adapter_dir(&base_tmp.0, &adapter_tmp.0, 1.0, &cache_tmp.0)?;
    assert!(hit2);
    assert_eq!(dir1, dir2);
    assert_eq!(m1.fingerprint, m2.fingerprint);

    fs::write(
        adapter_tmp.0.join("adapter_config.json"),
        serde_json::to_vec_pretty(&json!({ "r": rank, "lora_alpha": 16.0 }))?,
    )?;
    let (dir3, m3, hit3) =
        resolve_runtime_adapter_dir(&base_tmp.0, &adapter_tmp.0, 1.0, &cache_tmp.0)?;
    assert!(!hit3);
    assert_ne!(dir1, dir3);
    assert_ne!(m1.fingerprint, m3.fingerprint);
    Ok(())
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn oxil_zap_merges_6bit_non_byte_aligned_affine() -> Result<(), Box<dyn std::error::Error>> {
    let (out_dim, in_dim, rank, bits, gs) = (8usize, 64usize, 2usize, 6usize, 64usize);
    let w_row_b = (in_dim * bits) / 8; // 48 bytes = 12 u32 words
    let mask = (1u32 << bits) - 1;
    let w_orig: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
        .collect();
    let mut wb = vec![0u8; out_dim * w_row_b];
    let mut sb = vec![0u8; out_dim * 2];
    let mut bb = vec![0u8; out_dim * 2];
    let mut w_base = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        let sl = &w_orig[r * in_dim..(r + 1) * in_dim];
        let lo = sl.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sc_u = f32_to_bf16_rne((hi - lo) / mask as f32);
        let sc_q = f32::from_bits(u32::from(sc_u) << 16);
        let bi_u = f32_to_bf16_rne(lo);
        let bi_q = f32::from_bits(u32::from(bi_u) << 16);
        sb[r * 2..r * 2 + 2].copy_from_slice(&sc_u.to_le_bytes());
        bb[r * 2..r * 2 + 2].copy_from_slice(&bi_u.to_le_bytes());
        for c in 0..in_dim {
            let q = (((sl[c] - bi_q) / sc_q).round().clamp(0.0, mask as f32)) as u32;
            w_base[r * in_dim + c] = (q as f32).mul_add(sc_q, bi_q);
            let bp = (c * bits) >> 3;
            let sh = (c * bits) & 7;
            wb[r * w_row_b + bp] |= ((q << sh) & 0xFF) as u8;
            if sh + bits > 8 {
                wb[r * w_row_b + bp + 1] |= ((q >> (8 - sh)) & 0xFF) as u8;
            }
        }
    }
    let a: Vec<f32> = (0..rank * in_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
        .collect();
    let b: Vec<f32> = (0..out_dim * rank)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
        .collect();
    let merged = crate::lora::quant::merge_affine_2d(&crate::lora::quant::AffineMergeInput {
        w_bytes: &wb,
        w_shape: &[out_dim, w_row_b / 4],
        s_bytes: &sb,
        s_dt: RawDType::Bf16,
        s_dtype_name: "BF16",
        b_bytes: Some(&bb),
        b_dt: Some(RawDType::Bf16),
        bits,
        group_size: gs,
        a_r_in: &a,
        b_out_r: &b,
        rank,
        eff_scale: 1.5,
    })?;
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for r in 0..out_dim {
        let sc = f32::from_bits(
            u32::from(u16::from_le_bytes([
                merged.scales.bytes[r * 2],
                merged.scales.bytes[r * 2 + 1],
            ])) << 16,
        );
        let bi = f32::from_bits(
            u32::from(u16::from_le_bytes([
                merged.biases.bytes[r * 2],
                merged.biases.bytes[r * 2 + 1],
            ])) << 16,
        );
        for c in 0..in_dim {
            let bp = (c * bits) >> 3;
            let sh = (c * bits) & 7;
            let mut raw = u32::from(merged.weight.bytes[r * w_row_b + bp]);
            if sh + bits > 8 {
                raw |= u32::from(merged.weight.bytes[r * w_row_b + bp + 1]) << 8;
            }
            let got = (((raw >> sh) & mask) as f32).mul_add(sc, bi);
            let mut d = 0.0f32;
            for k in 0..rank {
                d += b[r * rank + k] * a[k * in_dim + c];
            }
            let exp = w_base[r * in_dim + c] + 1.5 * d;
            err2 += f64::from(got - exp).powi(2);
            ref2 += f64::from(exp).powi(2);
        }
    }
    let rel_rms = (err2 / ref2).sqrt();
    assert!(rel_rms < 0.02, "6-bit merged rel_rms too high: {rel_rms}");
    Ok(())
}
