//! End-to-end Apple Silicon Direct Metal 3/4 vs MLX oracle numerical parity tests for Native
//! Zero-Copy GGUF v3 `Qwen 4` (`qwen4exp`) & `Qwen3.8-Flash-Next` checkpoints:
//! 1. `Qwen4-35B-A3B` layout: 4 layers (3 GDN + 1 QSA), HC=4, PLE n-gram SSD offload (`Q8_0` +
//!    `per_layer_token_embd.scale`), fused `hc_*_down_inject` / `attn_qkv_gate` / `ssm_beta_alpha`
//!    / `ffn_gate_up_exps` (`Q4_K` + `Q6_K` + `Q8_0` + `F32` router), embedded GGUF tokenizer,
//!    bundled `nextn` MTP layer 4 — verifies Direct Metal prefill, decode, B=2 batching, and MTP!
//! 2. `Qwen3.8-Flash-Next` layout: asymmetric GDN (`HV/HK = 3`) & QSA (`NQ/NKV = 12`), separate
//!    `hc_*_down`+`inject`, separate `attn_qkv`+`gate`, separate `ssm_beta`+`alpha`, heterogeneous
//!    separate `ffn_gate_exps` (`Q4_1`) + `ffn_up_exps` (`Q8_0`) + `ffn_down_exps` (`Q4_K`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use oxil_backend::{TokenId, require_metal_backend};
use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig};
use oxil_models::gguf::GgmlType;
use oxil_models::{
    BatchLogitsMode, HotMtpState, KvQuantMode, ModelConfig, Qwen4LoadOptions, Qwen4MoeModel,
    Qwen4Tokenizer, ResolvedPleBacking, ResolvedVisionMode, compute_logit_oracle_metrics,
    is_qwen4_gguf,
};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("oxil_qwen4_gguf_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7FFFFF;
    if v == 0.0 {
        return sign;
    }
    let he = (exp + 15).clamp(1, 30) as u16;
    let hm = ((frac + 0x1000) >> 13).min(0x3FF) as u16;
    sign | (he << 10) | hm
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn make_f32_vec(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = splitmix(seed.wrapping_mul(0x1000_0001).wrapping_add(i as u64));
            let x = ((h & 0xFFFF) as f32 / 32767.5) - 1.0;
            x * scale + bias
        })
        .collect()
}

fn make_q8_0(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let rb = GgmlType::Q8_0.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let sc = f32_to_f16_bits(scale);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..(cols / 32) {
            let blk = &mut row[b * 34..(b + 1) * 34];
            blk[0..2].copy_from_slice(&sc.to_le_bytes());
            for j in 0..32 {
                let h = splitmix(seed ^ ((r as u64) << 20) ^ ((b as u64) << 8) ^ (j as u64));
                let v = ((h % 25) as i8) - 12;
                blk[2 + j] = v as u8;
            }
        }
    }
    raw
}

fn make_q4_1(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let rb = GgmlType::Q4_1.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let d = f32_to_f16_bits(scale);
    let m = f32_to_f16_bits(-scale * 7.5);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..(cols / 32) {
            let blk = &mut row[b * 20..(b + 1) * 20];
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&m.to_le_bytes());
            for j in 0..16 {
                let h = splitmix(seed ^ ((r as u64) << 20) ^ ((b as u64) << 8) ^ (j as u64));
                let lo = (h & 0xF) as u8;
                let hi = ((h >> 4) & 0xF) as u8;
                blk[4 + j] = lo | (hi << 4);
            }
        }
    }
    raw
}

fn make_q4_k(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let rb = GgmlType::Q4K.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let d = f32_to_f16_bits(scale);
    let dmin = f32_to_f16_bits(scale * 7.5);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..(cols / 256) {
            let blk = &mut row[b * 144..(b + 1) * 144];
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            // Set all 8 scales=1 and 8 mins=1 (6-bit packed in 12 bytes).
            for s in 0..8 {
                blk[4 + s] = 1;
            }
            for s in 0..4 {
                blk[12 + s] = 0x11;
            }
            for j in 0..128 {
                let h = splitmix(seed ^ ((r as u64) << 20) ^ ((b as u64) << 10) ^ (j as u64));
                blk[16 + j] = (h & 0xFF) as u8;
            }
        }
    }
    raw
}

fn make_q6_k(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let rb = GgmlType::Q6K.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let d = f32_to_f16_bits(scale);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..(cols / 256) {
            let blk = &mut row[b * 210..(b + 1) * 210];
            for j in 0..192 {
                let h = splitmix(seed ^ ((r as u64) << 20) ^ ((b as u64) << 10) ^ (j as u64));
                blk[j] = (h & 0xFF) as u8;
            }
            for s in 0..16 {
                let h = splitmix(seed.wrapping_add(999) ^ ((r as u64) << 16) ^ (s as u64));
                blk[192 + s] = ((((h % 5) as i8) - 2).max(1)) as u8;
            }
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }
    }
    raw
}

enum KvVal {
    U32(u32),
    F32(f32),
    Str(String),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_v3(
    path: &Path,
    kvs: &[(&str, KvVal)],
    tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        write_gguf_str(&mut hdr, k);
        match v {
            KvVal::U32(x) => {
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            KvVal::F32(x) => {
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            KvVal::Str(s) => {
                hdr.extend_from_slice(&8u32.to_le_bytes());
                write_gguf_str(&mut hdr, s);
            }
            KvVal::ArrU32(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for &x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrI32(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&5u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for &x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrU64(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&10u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for &x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrBool(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for &x in xs {
                    hdr.push(u8::from(x));
                }
            }
            KvVal::ArrStr(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&8u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for s in xs {
                    write_gguf_str(&mut hdr, s);
                }
            }
        }
    }

    let mut cur_off = 0u64;
    let mut padded_offs = Vec::with_capacity(tensors.len());
    for (name, ne, ty, data) in tensors {
        cur_off = (cur_off + 31) & !31;
        padded_offs.push(cur_off);
        write_gguf_str(&mut hdr, name);
        hdr.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in ne {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.as_u32().to_le_bytes());
        hdr.extend_from_slice(&cur_off.to_le_bytes());
        cur_off += data.len() as u64;
    }

    let data_start = (hdr.len() + 31) & !31;
    hdr.resize(data_start, 0);
    let mut f = File::create(path)?;
    f.write_all(&hdr)?;
    let mut written = 0u64;
    for (i, (_, _, _, data)) in tensors.iter().enumerate() {
        let target = padded_offs[i];
        if target > written {
            f.write_all(&vec![0u8; (target - written) as usize])?;
            written = target;
        }
        f.write_all(data)?;
        written += data.len() as u64;
    }
    Ok(())
}

struct SynthSpec {
    h: usize,
    hc: usize,
    hc_lr: usize,
    vocab: usize,
    n_layers: usize,
    n_nextn: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    idx_h: usize,
    idx_d: usize,
    hk: usize,
    hv: usize,
    gdn_d: usize,
    ne: usize,
    topk: usize,
    ni: usize,
    sh_ni: usize,
    has_ple: bool,
    fused_variants: bool,
}

fn build_synthetic_qwen4_gguf(path: &Path, sp: &SynthSpec) -> Result<(), Box<dyn Error>> {
    let hc_dim = sp.hc * sp.h;
    let key_dim = sp.hk * sp.gdn_d;
    let val_dim = sp.hv * sp.gdn_d;
    let conv_dim = 2 * key_dim + val_dim;
    let ple_head_dim = 64usize;
    let ple_heads = 4usize; // ngram_size=3, heads_per_ngram=2 -> 4 heads -> ple_dim = 256
    let ple_dim = ple_heads * ple_head_dim;
    let ple_rows = 256usize;
    let total_blocks = sp.n_layers + sp.n_nextn;

    let mut tok_syms = Vec::with_capacity(sp.vocab);
    let mut tok_types = Vec::with_capacity(sp.vocab);
    for i in 0..sp.vocab {
        if i == sp.vocab - 2 {
            tok_syms.push("<|im_end|>".to_owned());
            tok_types.push(3i32);
        } else if i == sp.vocab - 1 {
            tok_syms.push("<|endoftext|>".to_owned());
            tok_types.push(3i32);
        } else {
            tok_syms.push(format!("w{i}"));
            tok_types.push(1i32);
        }
    }

    let mut kvs: Vec<(&str, KvVal)> = vec![
        ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
        ("qwen4exp.block_count", KvVal::U32(total_blocks as u32)),
        (
            "qwen4exp.nextn_predict_layers",
            KvVal::U32(sp.n_nextn as u32),
        ),
        ("qwen4exp.embedding_length", KvVal::U32(sp.h as u32)),
        ("qwen4exp.context_length", KvVal::U32(4096)),
        ("qwen4exp.expert_count", KvVal::U32(sp.ne as u32)),
        ("qwen4exp.expert_used_count", KvVal::U32(sp.topk as u32)),
        (
            "qwen4exp.expert_feed_forward_length",
            KvVal::U32(sp.ni as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            KvVal::U32(sp.sh_ni as u32),
        ),
        ("qwen4exp.attention.head_count", KvVal::U32(sp.n_q as u32)),
        (
            "qwen4exp.attention.head_count_kv",
            KvVal::U32(sp.n_kv as u32),
        ),
        (
            "qwen4exp.attention.key_length",
            KvVal::U32(sp.head_dim as u32),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-6),
        ),
        ("qwen4exp.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("qwen4exp.rope.dimension_count", KvVal::U32(64)),
        (
            "qwen4exp.rope.dimension_sections",
            KvVal::ArrU32(vec![11, 11, 10, 0]),
        ),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(val_dim as u32)),
        ("qwen4exp.ssm.state_size", KvVal::U32(sp.gdn_d as u32)),
        ("qwen4exp.ssm.time_step_rank", KvVal::U32(sp.hv as u32)),
        ("qwen4exp.ssm.group_count", KvVal::U32(sp.hk as u32)),
        ("qwen4exp.hyper_connection.count", KvVal::U32(sp.hc as u32)),
        (
            "qwen4exp.hyper_connection.low_rank",
            KvVal::U32(sp.hc_lr as u32),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            KvVal::U32(sp.idx_h as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            KvVal::U32(sp.idx_d as u32),
        ),
        ("qwen4exp.attention.indexer.top_k", KvVal::U32(256)),
        ("qwen4exp.full_attention_interval", KvVal::U32(2)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".to_owned())),
        ("tokenizer.ggml.pre", KvVal::Str("qwen2".to_owned())),
        ("tokenizer.ggml.tokens", KvVal::ArrStr(tok_syms)),
        ("tokenizer.ggml.token_type", KvVal::ArrI32(tok_types)),
        (
            "tokenizer.ggml.eos_token_id",
            KvVal::U32((sp.vocab - 2) as u32),
        ),
    ];

    let mut compress_ratios = vec![0u32; total_blocks];
    let mut recr = vec![false; total_blocks];
    for i in 0..sp.n_layers {
        let is_full = (i + 1).is_multiple_of(2);
        recr[i] = !is_full;
        if is_full {
            compress_ratios[i] = 4;
        }
    }
    for i in sp.n_layers..total_blocks {
        recr[i] = false;
        compress_ratios[i] = 4;
    }
    kvs.push((
        "qwen4exp.attention.compress_ratios",
        KvVal::ArrU32(compress_ratios),
    ));
    kvs.push((
        "qwen4exp.attention.recurrent_layers",
        KvVal::ArrBool(recr.clone()),
    ));

    if sp.has_ple {
        kvs.push(("qwen4exp.ple.layers", KvVal::ArrU32(vec![0])));
        kvs.push(("qwen4exp.ple.ngram_size", KvVal::U32(3)));
        kvs.push(("qwen4exp.ple.heads_per_ngram", KvVal::U32(2)));
        kvs.push(("qwen4exp.ple.conv_kernel", KvVal::U32(2)));
        kvs.push((
            "qwen4exp.ple.eos_token_id",
            KvVal::U32((sp.vocab - 2) as u32),
        ));
        kvs.push((
            "qwen4exp.embedding_length_per_layer_input",
            KvVal::U32(ple_head_dim as u32),
        ));
        kvs.push((
            "qwen4exp.ple.layer_multipliers",
            KvVal::ArrU64(vec![131, 977, 4099]),
        ));
        kvs.push((
            "qwen4exp.ple.head_offsets",
            KvVal::ArrU64(vec![0, 64, 128, 192]),
        ));
        kvs.push((
            "qwen4exp.ple.head_vocab_sizes",
            KvVal::ArrU64(vec![61, 61, 61, 61]),
        ));
    }

    let mut ts: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    let mut push = |name: String, ne: Vec<u64>, ty: GgmlType, bytes: Vec<u8>| {
        ts.push((name, ne, ty, bytes));
    };

    push(
        "token_embd.weight".to_owned(),
        vec![sp.h as u64, sp.vocab as u64],
        GgmlType::Q8_0,
        make_q8_0(sp.vocab, sp.h, 1, 0.015),
    );
    push(
        "output.weight".to_owned(),
        vec![sp.h as u64, sp.vocab as u64],
        GgmlType::Q6K,
        make_q6_k(sp.vocab, sp.h, 2, 0.008),
    );
    push(
        "output_hc_norm.weight".to_owned(),
        vec![sp.h as u64, sp.hc as u64],
        GgmlType::F32,
        f32_bytes(&make_f32_vec(hc_dim, 3, 0.1, 1.0)),
    );
    push(
        "output_hc_down.weight".to_owned(),
        vec![hc_dim as u64, sp.hc_lr as u64],
        GgmlType::F32,
        f32_bytes(&make_f32_vec(sp.hc_lr * hc_dim, 4, 0.04, 0.0)),
    );
    push(
        "output_hc_up.weight".to_owned(),
        vec![sp.hc_lr as u64, hc_dim as u64],
        GgmlType::Bf16,
        bf16_bytes(&make_f32_vec(hc_dim * sp.hc_lr, 5, 0.04, 0.0)),
    );

    if sp.has_ple {
        push(
            "per_layer_token_embd.weight".to_owned(),
            vec![ple_head_dim as u64, ple_rows as u64],
            GgmlType::Q8_0,
            make_q8_0(ple_rows, ple_head_dim, 9, 0.02),
        );
        push(
            "per_layer_token_embd.scale".to_owned(),
            vec![1],
            GgmlType::F32,
            f32_bytes(&[0.75f32]),
        );
    }

    for il in 0..total_blocks {
        let base_s = 100u64 + (il as u64) * 50;
        let is_recr = recr[il];

        // HC attn & ffn
        for (tag, off) in [("hc_attn", 0u64), ("hc_ffn", 10u64)] {
            push(
                format!("blk.{il}.{tag}_norm.weight"),
                vec![sp.h as u64, sp.hc as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(hc_dim, base_s + off + 1, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.{tag}_up.weight"),
                vec![sp.hc_lr as u64, hc_dim as u64],
                GgmlType::Bf16,
                bf16_bytes(&make_f32_vec(
                    hc_dim * sp.hc_lr,
                    base_s + off + 2,
                    0.04,
                    0.0,
                )),
            );
            if sp.fused_variants {
                push(
                    format!("blk.{il}.{tag}_down_inject.weight"),
                    vec![hc_dim as u64, (sp.hc_lr + sp.hc) as u64],
                    GgmlType::Q8_0,
                    make_q8_0(sp.hc_lr + sp.hc, hc_dim, base_s + off + 3, 0.004),
                );
            } else {
                push(
                    format!("blk.{il}.{tag}_down.weight"),
                    vec![hc_dim as u64, sp.hc_lr as u64],
                    GgmlType::Q8_0,
                    make_q8_0(sp.hc_lr, hc_dim, base_s + off + 3, 0.004),
                );
                push(
                    format!("blk.{il}.{tag}_inject.weight"),
                    vec![hc_dim as u64, sp.hc as u64],
                    GgmlType::F32,
                    f32_bytes(&make_f32_vec(sp.hc * hc_dim, base_s + off + 4, 0.03, 0.0)),
                );
            }
        }

        if sp.has_ple && il == 0 {
            push(
                format!("blk.{il}.ple_key.weight"),
                vec![ple_dim as u64, hc_dim as u64],
                GgmlType::Q8_0,
                make_q8_0(hc_dim, ple_dim, base_s + 15, 0.005),
            );
            push(
                format!("blk.{il}.ple_value.weight"),
                vec![ple_dim as u64, sp.h as u64],
                GgmlType::Q8_0,
                make_q8_0(sp.h, ple_dim, base_s + 16, 0.005),
            );
            for (nm, s_off) in [
                ("ple_norm_key", 17),
                ("ple_norm_query", 18),
                ("ple_norm_conv", 19),
            ] {
                push(
                    format!("blk.{il}.{nm}.weight"),
                    vec![sp.h as u64, sp.hc as u64],
                    GgmlType::F32,
                    f32_bytes(&make_f32_vec(hc_dim, base_s + s_off, 0.1, 1.0)),
                );
            }
            push(
                format!("blk.{il}.ple_conv1d.weight"),
                vec![2, 1, hc_dim as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(hc_dim * 2, base_s + 20, 0.08, 0.0)),
            );
        }

        if is_recr {
            if sp.fused_variants {
                push(
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![sp.h as u64, (conv_dim + val_dim) as u64],
                    GgmlType::Q8_0,
                    make_q8_0(conv_dim + val_dim, sp.h, base_s + 21, 0.005),
                );
                push(
                    format!("blk.{il}.ssm_beta_alpha.weight"),
                    vec![sp.h as u64, (2 * sp.hv) as u64],
                    GgmlType::F32,
                    f32_bytes(&make_f32_vec(2 * sp.hv * sp.h, base_s + 22, 0.04, 0.0)),
                );
            } else {
                push(
                    format!("blk.{il}.attn_qkv.weight"),
                    vec![sp.h as u64, conv_dim as u64],
                    GgmlType::Q8_0,
                    make_q8_0(conv_dim, sp.h, base_s + 21, 0.005),
                );
                push(
                    format!("blk.{il}.attn_gate.weight"),
                    vec![sp.h as u64, val_dim as u64],
                    GgmlType::Q4_1,
                    make_q4_1(val_dim, sp.h, base_s + 22, 0.006),
                );
                push(
                    format!("blk.{il}.ssm_beta.weight"),
                    vec![sp.h as u64, sp.hv as u64],
                    GgmlType::F32,
                    f32_bytes(&make_f32_vec(sp.hv * sp.h, base_s + 23, 0.04, 0.0)),
                );
                push(
                    format!("blk.{il}.ssm_alpha.weight"),
                    vec![sp.h as u64, sp.hv as u64],
                    GgmlType::F32,
                    f32_bytes(&make_f32_vec(sp.hv * sp.h, base_s + 24, 0.04, 0.0)),
                );
            }
            push(
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, conv_dim as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(conv_dim * 4, base_s + 25, 0.08, 0.0)),
            );
            // `blk.{il}.ssm_a` stores `-exp(A_log)` (strictly negative!)
            let ssm_a: Vec<f32> = make_f32_vec(sp.hv, base_s + 26, 0.3, 0.0)
                .into_iter()
                .map(|x| -x.exp())
                .collect();
            push(
                format!("blk.{il}.ssm_a"),
                vec![sp.hv as u64],
                GgmlType::F32,
                f32_bytes(&ssm_a),
            );
            push(
                format!("blk.{il}.ssm_dt.bias"),
                vec![sp.hv as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.hv, base_s + 27, 0.2, 0.0)),
            );
            push(
                format!("blk.{il}.ssm_norm.weight"),
                vec![sp.gdn_d as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.gdn_d, base_s + 28, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.ssm_out.weight"),
                vec![val_dim as u64, sp.h as u64],
                GgmlType::Q4K,
                make_q4_k(sp.h, val_dim, base_s + 29, 0.004),
            );
        } else {
            let q_out = sp.n_q * sp.head_dim * 2;
            let kv_out = sp.n_kv * sp.head_dim;
            push(
                format!("blk.{il}.attn_q.weight"),
                vec![sp.h as u64, q_out as u64],
                GgmlType::Q8_0,
                make_q8_0(q_out, sp.h, base_s + 21, 0.005),
            );
            push(
                format!("blk.{il}.attn_k.weight"),
                vec![sp.h as u64, kv_out as u64],
                GgmlType::Q8_0,
                make_q8_0(kv_out, sp.h, base_s + 22, 0.005),
            );
            push(
                format!("blk.{il}.attn_v.weight"),
                vec![sp.h as u64, kv_out as u64],
                GgmlType::Q8_0,
                make_q8_0(kv_out, sp.h, base_s + 23, 0.005),
            );
            push(
                format!("blk.{il}.attn_output.weight"),
                vec![(sp.n_q * sp.head_dim) as u64, sp.h as u64],
                GgmlType::Q4K,
                make_q4_k(sp.h, sp.n_q * sp.head_dim, base_s + 24, 0.004),
            );
            push(
                format!("blk.{il}.attn_q_norm.weight"),
                vec![sp.head_dim as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.head_dim, base_s + 25, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.attn_k_norm.weight"),
                vec![sp.head_dim as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.head_dim, base_s + 26, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.indexer.q_proj.weight"),
                vec![sp.h as u64, (sp.idx_h * sp.idx_d) as u64],
                GgmlType::Q8_0,
                make_q8_0(sp.idx_h * sp.idx_d, sp.h, base_s + 27, 0.005),
            );
            push(
                format!("blk.{il}.indexer.k_proj.weight"),
                vec![sp.h as u64, sp.idx_d as u64],
                GgmlType::Q8_0,
                make_q8_0(sp.idx_d, sp.h, base_s + 28, 0.005),
            );
            push(
                format!("blk.{il}.indexer.q_norm.weight"),
                vec![sp.idx_d as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.idx_d, base_s + 29, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.indexer.k_norm.weight"),
                vec![sp.idx_d as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.idx_d, base_s + 30, 0.1, 1.0)),
            );
        }

        // MoE: F32 router + fused OR separate heterogeneous 3D experts + shared expert
        push(
            format!("blk.{il}.ffn_gate_inp.weight"),
            vec![sp.h as u64, sp.ne as u64],
            GgmlType::F32,
            f32_bytes(&make_f32_vec(sp.ne * sp.h, base_s + 31, 0.06, 0.0)),
        );
        if sp.fused_variants {
            push(
                format!("blk.{il}.ffn_gate_up_exps.weight"),
                vec![sp.h as u64, (2 * sp.ni) as u64, sp.ne as u64],
                GgmlType::Q4K,
                make_q4_k(sp.ne * 2 * sp.ni, sp.h, base_s + 32, 0.004),
            );
        } else {
            // Intentionally mix Q4_1 (gate) + Q8_0 (up) to exercise heterogeneous separate-type path!
            push(
                format!("blk.{il}.ffn_gate_exps.weight"),
                vec![sp.h as u64, sp.ni as u64, sp.ne as u64],
                GgmlType::Q4_1,
                make_q4_1(sp.ne * sp.ni, sp.h, base_s + 32, 0.006),
            );
            push(
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![sp.h as u64, sp.ni as u64, sp.ne as u64],
                GgmlType::Q8_0,
                make_q8_0(sp.ne * sp.ni, sp.h, base_s + 33, 0.005),
            );
        }
        push(
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![sp.ni as u64, sp.h as u64, sp.ne as u64],
            GgmlType::Q4K,
            make_q4_k(sp.ne * sp.h, sp.ni, base_s + 34, 0.004),
        );
        push(
            format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            vec![sp.h as u64],
            GgmlType::F32,
            f32_bytes(&make_f32_vec(sp.h, base_s + 35, 0.05, 0.0)),
        );
        push(
            format!("blk.{il}.ffn_gate_shexp.weight"),
            vec![sp.h as u64, sp.sh_ni as u64],
            GgmlType::Q8_0,
            make_q8_0(sp.sh_ni, sp.h, base_s + 36, 0.005),
        );
        push(
            format!("blk.{il}.ffn_up_shexp.weight"),
            vec![sp.h as u64, sp.sh_ni as u64],
            GgmlType::Q4_1,
            make_q4_1(sp.sh_ni, sp.h, base_s + 37, 0.006),
        );
        push(
            format!("blk.{il}.ffn_down_shexp.weight"),
            vec![sp.sh_ni as u64, sp.h as u64],
            GgmlType::Q8_0,
            make_q8_0(sp.h, sp.sh_ni, base_s + 38, 0.005),
        );

        // Bundled `nextn` MTP head tensors on layer `il >= sp.n_layers`.
        if il >= sp.n_layers {
            push(
                format!("blk.{il}.nextn.eh_proj.weight"),
                vec![(2 * sp.h) as u64, sp.h as u64],
                GgmlType::Q8_0,
                make_q8_0(sp.h, 2 * sp.h, base_s + 40, 0.005),
            );
            push(
                format!("blk.{il}.nextn.enorm.weight"),
                vec![sp.h as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.h, base_s + 41, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.nextn.hnorm.weight"),
                vec![hc_dim as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(hc_dim, base_s + 42, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.nextn.hc_head_norm.weight"),
                vec![sp.h as u64, sp.hc as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(hc_dim, base_s + 43, 0.1, 1.0)),
            );
            push(
                format!("blk.{il}.nextn.hc_head_down.weight"),
                vec![hc_dim as u64, sp.hc_lr as u64],
                GgmlType::F32,
                f32_bytes(&make_f32_vec(sp.hc_lr * hc_dim, base_s + 44, 0.04, 0.0)),
            );
            push(
                format!("blk.{il}.nextn.hc_head_up.weight"),
                vec![sp.hc_lr as u64, hc_dim as u64],
                GgmlType::Bf16,
                bf16_bytes(&make_f32_vec(hc_dim * sp.hc_lr, base_s + 45, 0.04, 0.0)),
            );
        }
    }

    write_gguf_v3(path, &kvs, &ts)
}

#[test]
fn qwen4_35b_a3b_native_gguf_v3_ple_mtp_and_batch_metal_parity() -> Result<(), Box<dyn Error>> {
    let backend = require_metal_backend!();
    let tmp = TempDir::new("qwen4_35b")?;
    let gguf_path = tmp.0.join("Qwen4-35B-A3B-UD-Q4_K_XL.gguf");
    let sp = SynthSpec {
        h: 256,
        hc: 4,
        hc_lr: 64,
        vocab: 128,
        n_layers: 2,
        n_nextn: 1,
        n_q: 4,
        n_kv: 2,
        head_dim: 128,
        idx_h: 2,
        idx_d: 128,
        hk: 2,
        hv: 4,
        gdn_d: 128,
        ne: 16,
        topk: 4,
        ni: 256,
        sh_ni: 128,
        has_ple: true,
        fused_variants: true,
    };
    build_synthetic_qwen4_gguf(&gguf_path, &sp)?;
    assert!(is_qwen4_gguf(&gguf_path));
    assert!(is_qwen4_gguf(&tmp.0));

    let cfg = ModelConfig::from_dir(&gguf_path)?;
    assert!(cfg.is_hybrid_gdn());
    let tok = Qwen4Tokenizer::load(&gguf_path)?;
    assert_eq!(tok.vocab_size(), sp.vocab);

    let (model, maybe_mtp) = Qwen4MoeModel::load_with_options_and_mtp(
        &gguf_path,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 512 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
        true,
    )?;
    let mtp = maybe_mtp.ok_or("expected bundled GGUF nextn MTP draft model")?;

    let prompt: Vec<TokenId> = (1u32..=12).map(TokenId).collect();
    let mut c_ref = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut c_dir = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let _ = model.forward(&backend, &prompt, &mut c_ref)?;
    let _ = model.forward(&backend, &prompt, &mut c_dir)?;

    for step_tok in [TokenId(7), TokenId(23), TokenId(51)] {
        let (ref_lg, _) =
            model.forward_decode_reference_one(&backend, step_tok, &mut c_ref, false)?;
        let (dir_lg, _) =
            model.forward_decode_one_audited(&backend, step_tok, &mut c_dir, false)?;
        assert!(
            model.direct_metal_ready(),
            "expected Direct Metal active for Qwen4 GGUF (declined: {:?})",
            model.direct_metal_decline_reason()
        );
        let m = compute_logit_oracle_metrics(&backend, &dir_lg, &ref_lg)?;
        assert!(
            m.kl_fwd < 5e-4 && m.top1_match,
            "Qwen4 GGUF decode diverged on {step_tok:?}: {m:?}"
        );
    }

    // Continuous batching B=2 Direct Metal vs sequential MLX oracle.
    let mut cb0 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut cb1 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut cr0 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut cr1 = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let p0: Vec<TokenId> = (2u32..=8).map(TokenId).collect();
    let p1: Vec<TokenId> = (10u32..=18).map(TokenId).collect();
    let _ = model.forward(&backend, &p0, &mut cb0)?;
    let _ = model.forward(&backend, &p1, &mut cb1)?;
    let _ = model.forward(&backend, &p0, &mut cr0)?;
    let _ = model.forward(&backend, &p1, &mut cr1)?;

    let (r0, _) = model.forward_decode_reference_one(&backend, TokenId(19), &mut cr0, false)?;
    let (r1, _) = model.forward_decode_reference_one(&backend, TokenId(41), &mut cr1, false)?;
    let bout = model.forward_batch_step(
        &backend,
        &[2001, 2002],
        &[TokenId(19), TokenId(41)],
        &mut [&mut cb0, &mut cb1],
        BatchLogitsMode::LogitsAndArgmax,
    )?;
    assert!(
        bout.used_direct_metal,
        "expected Direct Metal batch for Qwen4 GGUF"
    );
    let blg = bout.logits.as_ref().ok_or("missing batch logits")?;
    let v_i32 = i32::try_from(sp.vocab)?;
    let b0 = backend.slice(blg, &[0, 0], &[1, v_i32])?;
    let b1 = backend.slice(blg, &[1, 0], &[2, v_i32])?;
    let m0 = compute_logit_oracle_metrics(&backend, &b0, &r0)?;
    let m1 = compute_logit_oracle_metrics(&backend, &b1, &r1)?;
    assert!(
        m0.kl_fwd < 5e-4 && m0.top1_match && m1.kl_fwd < 5e-4 && m1.top1_match,
        "Qwen4 GGUF batch diverged: m0={m0:?}, m1={m1:?}"
    );

    // Bundled GGUF `nextn` MTP prefill runs cleanly end-to-end.
    let mut t_cache = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut m_cache = mtp.new_cache(KvQuantMode::Bf16);
    let (first_tok, _last_h) =
        mtp.prefill_prompt(&model, &backend, &prompt, &mut t_cache, &mut m_cache, 16)?;
    assert!((first_tok.0 as usize) < sp.vocab);

    // A follow-up turn also feeds every target hidden row of the new tokens to MTP.
    let mut hot_cache = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let _ = model.forward(&backend, &p0, &mut hot_cache)?;
    let mut hot_mtp = HotMtpState::new(KvQuantMode::Bf16);
    let mut store = HypicStore::new(PlannerConfig::default(), DriftGuardConfig::default());
    let _ = model.prefill_hot_delta_recording(
        &backend,
        "qwen4-gguf-hot-mtp",
        &[&p0, &p1],
        p0.len(),
        &mut hot_cache,
        Some((&mtp, &mut hot_mtp)),
        None,
        &mut store,
        KvQuantMode::Bf16,
        64,
    )?;
    assert_eq!(hot_cache.offset(), p0.len() + p1.len());
    assert!(hot_mtp.has_tail_or_pending());
    Ok(())
}

/// Macs under a 20 GiB GPU working set prefill through Direct Metal, larger ones through MLX.
/// Reruns the test above in a child process with Direct Metal forced, so any Mac covers both.
#[test]
fn qwen4_gguf_mtp_parity_with_direct_prefill_forced() -> Result<(), Box<dyn Error>> {
    let out = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "qwen4_35b_a3b_native_gguf_v3_ple_mtp_and_batch_metal_parity",
            "--nocapture",
        ])
        .env("OXIL_QWEN4_PREFILL_BACKEND", "direct")
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "direct prefill run failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}

#[test]
fn qwen38_flash_next_native_gguf_v3_separate_hetero_exps_metal_parity() -> Result<(), Box<dyn Error>>
{
    let backend = require_metal_backend!();
    let tmp = TempDir::new("qwen38_flash")?;
    let gguf_path = tmp.0.join("Qwen3.8-Flash-Next-IQ3_S.gguf");
    let sp = SynthSpec {
        h: 256,
        hc: 4,
        hc_lr: 64,
        vocab: 128,
        n_layers: 2,
        n_nextn: 0,
        n_q: 12,
        n_kv: 1, // GQA = 12 (mirrors Qwen3.8-Flash-Next 24/2!)
        head_dim: 128,
        idx_h: 2,
        idx_d: 128,
        hk: 2,
        hv: 6, // HV / HK = 3 (mirrors Qwen3.8-Flash-Next 48/16!)
        gdn_d: 128,
        ne: 16,
        topk: 4,
        ni: 256,
        sh_ni: 128,
        has_ple: false,
        fused_variants: false, // separate hc_down+inject, qkv+gate, beta+alpha, Q4_1 gate_exps + Q8_0 up_exps!
    };
    build_synthetic_qwen4_gguf(&gguf_path, &sp)?;

    let model = Qwen4MoeModel::load(&gguf_path)?;
    let prompt: Vec<TokenId> = (3u32..=14).map(TokenId).collect();
    let mut c_ref = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut c_dir = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let _ = model.forward(&backend, &prompt, &mut c_ref)?;
    let _ = model.forward(&backend, &prompt, &mut c_dir)?;

    for step_tok in [TokenId(11), TokenId(37), TokenId(63)] {
        let (ref_lg, _) =
            model.forward_decode_reference_one(&backend, step_tok, &mut c_ref, false)?;
        let (dir_lg, _) =
            model.forward_decode_one_audited(&backend, step_tok, &mut c_dir, false)?;
        assert!(
            model.direct_metal_ready(),
            "expected Direct Metal active for Qwen3.8-Flash-Next GGUF (declined: {:?})",
            model.direct_metal_decline_reason()
        );
        let m = compute_logit_oracle_metrics(&backend, &dir_lg, &ref_lg)?;
        assert!(
            m.kl_fwd < 5e-4 && m.top1_match,
            "Qwen3.8-Flash-Next GGUF decode diverged on {step_tok:?}: {m:?}"
        );
    }
    Ok(())
}
