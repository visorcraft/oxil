//! End-to-end Apple Silicon Metal GPU numerical parity tests for Google Gemma 4:
//! 1. Gemma 4 Dense (`31B`-style MLX): heterogeneous `head_dim` (256 sliding / 512 global),
//!    `attention_k_eq_v`, weightless `v_norm`, proportional RoPE (`partial_rotary_factor=0.25`),
//!    non-centered RMSNorm, `attn_scale=1.0`, `layer_scalar`, GeGLU, tied embeddings, softcap=30.
//! 2. Gemma 4 MoE (`26B-A4B`-style MLX 4-bit + 8-bit router): parallel dense MLP + 16-expert
//!    `switch_glu` GeGLU (`top_k=4`), `router.scale`, `router.per_expert_scale`, `pre_ffn_norm_2`,
//!    `post_ffn_norm_1`, `post_ffn_norm_2`, prefill + decode + B=2 continuous batching.
//! 3. Gemma 4 MoE Native GGUF v3: zero-copy `Q8_0` + fused `ffn_gate_up_exps` + `ffn_down_exps.scale`
//!    + `layer_output_scale` + per-layer `head_count_kv` array + embedded GGUF tokenizer.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::format_push_string,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use oxil_models::gguf::{GgmlType, dequantize_row};
use oxil_models::{UnivFamily, UniversalModel};
use serde_json::{Value, json};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("oxil_gemma4_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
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

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn make_vec(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = splitmix(
                (seed as u64)
                    .wrapping_mul(0x1000_0001)
                    .wrapping_add(i as u64),
            );
            let x = ((h & 0xFFFF) as f32 / 32767.5) - 1.0;
            bf16_to_f32(f32_to_bf16(x * scale + bias))
        })
        .collect()
}

fn quantize_mlx_affine(
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: usize,
    gs: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
    let ng = cols / gs;
    let w_rb = (cols * bits) / 8;
    let mask = (1u32 << bits) - 1;
    let mut wb = vec![0u8; rows * w_rb];
    let mut sb = vec![0u8; rows * ng * 2];
    let mut bb = vec![0u8; rows * ng * 2];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for g in 0..ng {
            let sl = &w[r * cols + g * gs..r * cols + (g + 1) * gs];
            let lo = sl.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc_u = f32_to_bf16(if hi > lo {
                (hi - lo) / mask as f32
            } else {
                1.0
            });
            let sc_q = bf16_to_f32(sc_u);
            let bi_u = f32_to_bf16(lo);
            let bi_q = bf16_to_f32(bi_u);
            sb[(r * ng + g) * 2..(r * ng + g) * 2 + 2].copy_from_slice(&sc_u.to_le_bytes());
            bb[(r * ng + g) * 2..(r * ng + g) * 2 + 2].copy_from_slice(&bi_u.to_le_bytes());
            for (j, &v) in sl.iter().enumerate() {
                let q = (((v - bi_q) / sc_q).round().clamp(0.0, mask as f32)) as u32;
                let c = g * gs + j;
                deq[r * cols + c] = (q as f32).mul_add(sc_q, bi_q);
                let bp = (c * bits) >> 3;
                let sh = (c * bits) & 7;
                wb[r * w_rb + bp] |= ((q << sh) & 0xFF) as u8;
                if sh + bits > 8 {
                    wb[r * w_rb + bp + 1] |= ((q >> (8 - sh)) & 0xFF) as u8;
                }
            }
        }
    }
    (wb, sb, bb, deq)
}

fn make_q8_0_mat(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let rb = GgmlType::Q8_0.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let mut deq = vec![0.0f32; rows * cols];
    let sc_bits = f32_to_f16_bits(0.004);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..(cols / 32) {
            let blk = &mut row[b * 34..(b + 1) * 34];
            blk[0..2].copy_from_slice(&sc_bits.to_le_bytes());
            for j in 0..32 {
                let h = splitmix(
                    (seed as u64)
                        .wrapping_mul(0x9E37_79B1)
                        .wrapping_add((r as u64) << 16)
                        .wrapping_add((b as u64) << 6)
                        .wrapping_add(j as u64),
                );
                let v = ((h % 25) as i8) - 12;
                blk[2 + j] = v as u8;
            }
        }
        let _ = dequantize_row(GgmlType::Q8_0, row, &mut deq[r * cols..(r + 1) * cols]);
    }
    (raw, deq)
}

fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, (&str, Vec<usize>, Vec<u8>)>,
) -> Result<(), Box<dyn Error>> {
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
    for (_, _, b) in tensors.values() {
        f.write_all(b)?;
    }
    Ok(())
}

fn write_minimal_tokenizer(dir: &Path, vocab: usize) -> Result<(), Box<dyn Error>> {
    let mut lines = String::new();
    for i in 0..vocab {
        let s = format!("t{i}");
        let b64 = base64_simple(s.as_bytes());
        lines.push_str(&format!("{b64} {i}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines)?;
    Ok(())
}

fn base64_simple(inp: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in inp.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ── Independent FP32 CPU Gemma 4 Reference Oracle ──

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * w.map_or(1.0, |ww| ww[i]))
        .collect()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f32;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608_f32 * (x + 0.044715 * x * x * x)).tanh())
}

fn apply_proportional_rope(head: &mut [f32], pos: usize, theta: f32, rotary_dim: usize) {
    let d = head.len();
    let half = d / 2;
    let rot_half = if rotary_dim > 0 && rotary_dim < d {
        rotary_dim / 2
    } else {
        half
    };
    for i in 0..rot_half {
        let freq = f64::from(theta).powf(-2.0 * (i as f64) / (d as f64));
        let ang = (pos as f64) * freq;
        let (sa, ca) = (ang.sin() as f32, ang.cos() as f32);
        let (x0, x1) = (head[i], head[i + half]);
        head[i] = x0 * ca - x1 * sa;
        head[i + half] = x1 * ca + x0 * sa;
    }
}

struct CpuG4Moe {
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    router_proj: Vec<f32>,
    router_scale: Vec<f32>,
    per_expert_scale: Vec<f32>,
    pre_ffn_norm_2: Vec<f32>,
    post_ffn_norm_1: Vec<f32>,
    post_ffn_norm_2: Vec<f32>,
    gate_exps: Vec<f32>, // [E, moe_I, H]
    up_exps: Vec<f32>,   // [E, moe_I, H]
    down_exps: Vec<f32>, // [E, H, moe_I]
}

struct CpuG4Layer {
    head_dim: usize,
    n_kv: usize,
    is_sliding: bool,
    sliding_window: usize,
    rope_theta: f32,
    rotary_dim: usize,
    k_eq_v: bool,
    layer_scalar: f32,
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Option<Vec<f32>>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    moe: Option<CpuG4Moe>,
}

fn cpu_gemma4_forward(
    toks: &[u32],
    embed: &[f32],
    final_norm: &[f32],
    layers: &[CpuG4Layer],
    h: usize,
    inter: usize,
    vocab: usize,
    n_q: usize,
    eps: f32,
    softcap: f32,
) -> Vec<Vec<f32>> {
    let seq = toks.len();
    let embed_scale = (h as f32).sqrt();
    let mut states: Vec<Vec<f32>> = toks
        .iter()
        .map(|&t| {
            let row = &embed[t as usize * h..(t as usize + 1) * h];
            row.iter().map(|&v| v * embed_scale).collect()
        })
        .collect();

    for ly in layers {
        let d = ly.head_dim;
        let q_dim = n_q * d;
        let kv_dim = ly.n_kv * d;
        let gqa = n_q / ly.n_kv;
        let mut qs = Vec::with_capacity(seq);
        let mut ks = Vec::with_capacity(seq);
        let mut vs = Vec::with_capacity(seq);

        for (pos, st) in states.iter().enumerate() {
            let xn = rms_norm(st, Some(&ly.input_norm), eps);
            let mut q = matvec(&ly.q_proj, &xn, q_dim, h);
            let k_raw = matvec(&ly.k_proj, &xn, kv_dim, h);
            let v_raw = if ly.k_eq_v {
                k_raw.clone()
            } else {
                matvec(ly.v_proj.as_deref().unwrap_or(&[]), &xn, kv_dim, h)
            };
            for qh in 0..n_q {
                let sl = &mut q[qh * d..(qh + 1) * d];
                let normed = rms_norm(sl, Some(&ly.q_norm), eps);
                sl.copy_from_slice(&normed);
                apply_proportional_rope(sl, pos, ly.rope_theta, ly.rotary_dim);
            }
            let mut k = k_raw;
            let mut v = v_raw;
            for kvh in 0..ly.n_kv {
                let ksl = &mut k[kvh * d..(kvh + 1) * d];
                let kn = rms_norm(ksl, Some(&ly.k_norm), eps);
                ksl.copy_from_slice(&kn);
                apply_proportional_rope(ksl, pos, ly.rope_theta, ly.rotary_dim);
                let vsl = &mut v[kvh * d..(kvh + 1) * d];
                let vn = rms_norm(vsl, None, eps);
                vsl.copy_from_slice(&vn);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let mut next_states = Vec::with_capacity(seq);
        for pos in 0..seq {
            let k_start = if ly.is_sliding && ly.sliding_window > 0 && pos + 1 > ly.sliding_window {
                pos + 1 - ly.sliding_window
            } else {
                0
            };
            let mut attn_cat = vec![0.0f32; q_dim];
            for qh in 0..n_q {
                let kvh = qh / gqa;
                let q_vec = &qs[pos][qh * d..(qh + 1) * d];
                let mut scores = Vec::with_capacity(pos + 1 - k_start);
                let mut mx = f32::NEG_INFINITY;
                for kp in k_start..=pos {
                    let k_vec = &ks[kp][kvh * d..(kvh + 1) * d];
                    let s: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum(); // scale = 1.0!
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let out_h = &mut attn_cat[qh * d..(qh + 1) * d];
                for (j, &ew) in exps.iter().enumerate() {
                    let w = ew / sum;
                    let v_vec = &vs[k_start + j][kvh * d..(kvh + 1) * d];
                    for dd in 0..d {
                        out_h[dd] += w * v_vec[dd];
                    }
                }
            }
            let o_out = matvec(&ly.o_proj, &attn_cat, h, q_dim);
            let o_norm = rms_norm(&o_out, Some(&ly.post_attn_norm), eps);
            let attn_res: Vec<f32> = states[pos]
                .iter()
                .zip(&o_norm)
                .map(|(a, b)| a + b)
                .collect();

            let ffn_in = rms_norm(&attn_res, Some(&ly.pre_ffn_norm), eps);
            let g = matvec(&ly.gate_proj, &ffn_in, inter, h);
            let u = matvec(&ly.up_proj, &ffn_in, inter, h);
            let act: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| gelu_tanh(gv) * uv)
                .collect();
            let mlp_out = matvec(&ly.down_proj, &act, h, inter);

            let combined = if let Some(ref moe) = ly.moe {
                let h1 = rms_norm(&mlp_out, Some(&moe.post_ffn_norm_1), eps);
                let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                let r_in: Vec<f32> = rms_norm(&attn_res, None, eps)
                    .iter()
                    .zip(&moe.router_scale)
                    .map(|(&v, &s)| v * inv_sqrt_h * s)
                    .collect();
                let r_logits = matvec(&moe.router_proj, &r_in, moe.num_experts, h);
                let mut pairs: Vec<(usize, f32)> = r_logits.iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let top = &pairs[..moe.top_k];
                let tmx = top.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
                let texps: Vec<f32> = top.iter().map(|p| (p.1 - tmx).exp()).collect();
                let tsum: f32 = texps.iter().sum();

                let moe_in = rms_norm(&attn_res, Some(&moe.pre_ffn_norm_2), eps);
                let mut moe_out = vec![0.0f32; h];
                for (slot, &(eid, _)) in top.iter().enumerate() {
                    let wt = (texps[slot] / tsum) * moe.per_expert_scale[eid];
                    let mi = moe.moe_inter;
                    let ge = &moe.gate_exps[eid * mi * h..(eid + 1) * mi * h];
                    let ue = &moe.up_exps[eid * mi * h..(eid + 1) * mi * h];
                    let de = &moe.down_exps[eid * h * mi..(eid + 1) * h * mi];
                    let eg = matvec(ge, &moe_in, mi, h);
                    let eu = matvec(ue, &moe_in, mi, h);
                    let eact: Vec<f32> = eg
                        .iter()
                        .zip(&eu)
                        .map(|(&a, &b)| gelu_tanh(a) * b)
                        .collect();
                    let ed = matvec(de, &eact, h, mi);
                    for c in 0..h {
                        moe_out[c] += wt * ed[c];
                    }
                }
                let h2 = rms_norm(&moe_out, Some(&moe.post_ffn_norm_2), eps);
                h1.iter().zip(&h2).map(|(a, b)| a + b).collect()
            } else {
                mlp_out
            };

            let post = rms_norm(&combined, Some(&ly.post_ffn_norm), eps);
            let out_h: Vec<f32> = attn_res
                .iter()
                .zip(&post)
                .map(|(a, b)| (a + b) * ly.layer_scalar)
                .collect();
            next_states.push(out_h);
        }
        states = next_states;
    }

    states
        .iter()
        .map(|st| {
            let fn_st = rms_norm(st, Some(final_norm), eps);
            let raw = matvec(embed, &fn_st, vocab, h);
            if softcap > 0.0 {
                raw.into_iter()
                    .map(|v| softcap * (v / softcap).tanh())
                    .collect()
            } else {
                raw
            }
        })
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

#[test]
fn gemma4_dense_mlx_hetero_head_dim_k_eq_v_proportional_rope_and_layer_scalar_parity()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new("dense_mlx")?;
    let (h, inter, vocab, n_q) = (128usize, 256usize, 64usize, 4usize);
    let eps = 1e-6f32;
    let softcap = 30.0f32;

    let embed = make_vec(vocab * h, 1, 0.15, 0.0);
    let final_norm = make_vec(h, 2, 0.15, 1.0);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "language_model.model.embed_tokens.weight".to_owned(),
        ("BF16", vec![vocab, h], bf16_bytes(&embed)),
    );
    tensors.insert(
        "language_model.model.norm.weight".to_owned(),
        ("BF16", vec![h], bf16_bytes(&final_norm)),
    );

    let specs = [
        (
            256usize,
            2usize,
            true,
            4usize,
            10_000.0f32,
            0usize,
            false,
            0.85f32,
        ),
        (
            512usize,
            1usize,
            false,
            0usize,
            1_000_000.0f32,
            128usize,
            true,
            1.15f32,
        ),
    ];
    let mut cpu_layers = Vec::new();
    for (i, &(hd, n_kv, is_sw, sw, theta, rot_d, k_eq_v, lscale)) in specs.iter().enumerate() {
        let lp = format!("language_model.model.layers.{i}");
        let qd = n_q * hd;
        let kvd = n_kv * hd;
        let in_n = make_vec(h, 10 + i * 20, 0.15, 1.0);
        let pa_n = make_vec(h, 11 + i * 20, 0.15, 1.0);
        let pf_n = make_vec(h, 12 + i * 20, 0.15, 1.0);
        let pof_n = make_vec(h, 13 + i * 20, 0.15, 1.0);
        let qn = make_vec(hd, 14 + i * 20, 0.15, 1.0);
        let kn = make_vec(hd, 15 + i * 20, 0.15, 1.0);
        let qp = make_vec(qd * h, 16 + i * 20, 0.08, 0.0);
        let kp = make_vec(kvd * h, 17 + i * 20, 0.08, 0.0);
        let vp = (!k_eq_v).then(|| make_vec(kvd * h, 18 + i * 20, 0.08, 0.0));
        let op = make_vec(h * qd, 19 + i * 20, 0.08, 0.0);
        let gp = make_vec(inter * h, 20 + i * 20, 0.08, 0.0);
        let up = make_vec(inter * h, 21 + i * 20, 0.08, 0.0);
        let dp = make_vec(h * inter, 22 + i * 20, 0.08, 0.0);

        tensors.insert(
            format!("{lp}.input_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&in_n)),
        );
        tensors.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pa_n)),
        );
        tensors.insert(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pf_n)),
        );
        tensors.insert(
            format!("{lp}.post_feedforward_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pof_n)),
        );
        tensors.insert(
            format!("{lp}.self_attn.q_norm.weight"),
            ("BF16", vec![hd], bf16_bytes(&qn)),
        );
        tensors.insert(
            format!("{lp}.self_attn.k_norm.weight"),
            ("BF16", vec![hd], bf16_bytes(&kn)),
        );
        tensors.insert(
            format!("{lp}.self_attn.q_proj.weight"),
            ("BF16", vec![qd, h], bf16_bytes(&qp)),
        );
        tensors.insert(
            format!("{lp}.self_attn.k_proj.weight"),
            ("BF16", vec![kvd, h], bf16_bytes(&kp)),
        );
        if let Some(ref v) = vp {
            tensors.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                ("BF16", vec![kvd, h], bf16_bytes(v)),
            );
        }
        tensors.insert(
            format!("{lp}.self_attn.o_proj.weight"),
            ("BF16", vec![h, qd], bf16_bytes(&op)),
        );
        tensors.insert(
            format!("{lp}.mlp.gate_proj.weight"),
            ("BF16", vec![inter, h], bf16_bytes(&gp)),
        );
        tensors.insert(
            format!("{lp}.mlp.up_proj.weight"),
            ("BF16", vec![inter, h], bf16_bytes(&up)),
        );
        tensors.insert(
            format!("{lp}.mlp.down_proj.weight"),
            ("BF16", vec![h, inter], bf16_bytes(&dp)),
        );
        tensors.insert(
            format!("{lp}.layer_scalar"),
            ("F32", vec![1], lscale.to_le_bytes().to_vec()),
        );

        cpu_layers.push(CpuG4Layer {
            head_dim: hd,
            n_kv,
            is_sliding: is_sw,
            sliding_window: sw,
            rope_theta: theta,
            rotary_dim: rot_d,
            k_eq_v,
            layer_scalar: lscale,
            input_norm: in_n,
            post_attn_norm: pa_n,
            pre_ffn_norm: pf_n,
            post_ffn_norm: pof_n,
            q_proj: qp,
            k_proj: kp,
            v_proj: vp,
            o_proj: op,
            q_norm: qn,
            k_norm: kn,
            gate_proj: gp,
            up_proj: up,
            down_proj: dp,
            moe: None,
        });
    }

    write_safetensors(&tmp.0.join("model.safetensors"), &tensors)?;
    write_minimal_tokenizer(&tmp.0, vocab)?;
    fs::write(
        tmp.0.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": h,
                "intermediate_size": inter,
                "vocab_size": vocab,
                "num_hidden_layers": 2,
                "num_attention_heads": n_q,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "attention_k_eq_v": true,
                "enable_moe_block": false,
                "hidden_activation": "gelu_pytorch_tanh",
                "final_logit_softcapping": softcap,
                "rms_norm_eps": eps,
                "sliding_window": 4,
                "tie_word_embeddings": true,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" },
                    "full_attention": { "rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25 }
                }
            }
        }))?,
    )?;

    let model = UniversalModel::load(&tmp.0, None, false)?;
    assert_eq!(model.config.family, UnivFamily::Gemma4);
    assert!(!model.config.enable_moe);
    assert_eq!(model.config.layer_schedule[0].head_dim, 256);
    assert_eq!(model.config.layer_schedule[1].head_dim, 512);
    assert_eq!(model.config.layer_schedule[1].rotary_dim, 128);
    assert!(model.config.layer_schedule[1].k_eq_v);

    let prompt = [3u32, 11, 7, 19, 5];
    let next_tok = 23u32;
    let all_toks = [3u32, 11, 7, 19, 5, next_tok];
    let cpu_all = cpu_gemma4_forward(
        &all_toks,
        &embed,
        &final_norm,
        &cpu_layers,
        h,
        inter,
        vocab,
        n_q,
        eps,
        softcap,
    );

    let mut pre_logits = vec![0.0f32; vocab];
    let _ = model.engine().prefill(&prompt, Some(&mut pre_logits))?;
    let cos_pre = cosine_sim(&pre_logits, &cpu_all[4]);
    assert!(
        cos_pre > 0.9995,
        "Gemma4 Dense prefill cosine too low: {cos_pre}"
    );
    assert_eq!(
        argmax(&pre_logits),
        argmax(&cpu_all[4]),
        "Gemma4 Dense prefill argmax mismatch"
    );

    let mut dec_logits = vec![0.0f32; vocab];
    let dec_arg = model
        .engine()
        .decode_step(&[next_tok], Some(&mut dec_logits))?;
    let cos_dec = cosine_sim(&dec_logits, &cpu_all[5]);
    assert!(
        cos_dec > 0.9995,
        "Gemma4 Dense decode cosine too low: {cos_dec}"
    );
    assert_eq!(
        dec_arg[0],
        argmax(&cpu_all[5]),
        "Gemma4 Dense decode argmax mismatch"
    );
    Ok(())
}

#[test]
fn gemma4_moe_mlx_4bit_and_8bit_router_metal_parity() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new("moe_mlx")?;
    let (h, inter, moe_i, n_exp, top_k, vocab, n_q) = (
        128usize, 128usize, 64usize, 16usize, 4usize, 64usize, 4usize,
    );
    let eps = 1e-6f32;
    let softcap = 30.0f32;

    let embed = make_vec(vocab * h, 101, 0.15, 0.0);
    let final_norm = make_vec(h, 102, 0.15, 1.0);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "language_model.model.embed_tokens.weight".to_owned(),
        ("BF16", vec![vocab, h], bf16_bytes(&embed)),
    );
    tensors.insert(
        "language_model.model.norm.weight".to_owned(),
        ("BF16", vec![h], bf16_bytes(&final_norm)),
    );

    let specs = [
        (
            256usize,
            2usize,
            true,
            4usize,
            10_000.0f32,
            0usize,
            false,
            0.90f32,
        ),
        (
            512usize,
            1usize,
            false,
            0usize,
            1_000_000.0f32,
            128usize,
            true,
            1.05f32,
        ),
    ];
    let mut cpu_layers = Vec::new();
    for (i, &(hd, n_kv, is_sw, sw, theta, rot_d, k_eq_v, lscale)) in specs.iter().enumerate() {
        let lp = format!("language_model.model.layers.{i}");
        let qd = n_q * hd;
        let kvd = n_kv * hd;
        let in_n = make_vec(h, 210 + i * 40, 0.12, 1.0);
        let pa_n = make_vec(h, 211 + i * 40, 0.12, 1.0);
        let pf_n = make_vec(h, 212 + i * 40, 0.12, 1.0);
        let pof_n = make_vec(h, 213 + i * 40, 0.12, 1.0);
        let qn = make_vec(hd, 214 + i * 40, 0.12, 1.0);
        let kn = make_vec(hd, 215 + i * 40, 0.12, 1.0);

        let mut add_q4 = |stem: &str, r: usize, c: usize, seed: usize| -> Vec<f32> {
            let raw = make_vec(r * c, seed, 0.08, 0.0);
            let (wb, sb, bb, deq) = quantize_mlx_affine(&raw, r, c, 4, 64);
            tensors.insert(format!("{stem}.weight"), ("U32", vec![r, (c * 4) / 32], wb));
            tensors.insert(format!("{stem}.scales"), ("BF16", vec![r, c / 64], sb));
            tensors.insert(format!("{stem}.biases"), ("BF16", vec![r, c / 64], bb));
            deq
        };

        let qp = add_q4(&format!("{lp}.self_attn.q_proj"), qd, h, 216 + i * 40);
        let kp = add_q4(&format!("{lp}.self_attn.k_proj"), kvd, h, 217 + i * 40);
        let vp = (!k_eq_v).then(|| add_q4(&format!("{lp}.self_attn.v_proj"), kvd, h, 218 + i * 40));
        let op = add_q4(&format!("{lp}.self_attn.o_proj"), h, qd, 219 + i * 40);
        let gp = add_q4(&format!("{lp}.mlp.gate_proj"), inter, h, 220 + i * 40);
        let up = add_q4(&format!("{lp}.mlp.up_proj"), inter, h, 221 + i * 40);
        let dp = add_q4(&format!("{lp}.mlp.down_proj"), h, inter, 222 + i * 40);

        // 8-bit quantized router.proj + router.scale + per_expert_scale + 3D 4-bit switch_glu!
        let rp_raw = make_vec(n_exp * h, 223 + i * 40, 0.20, 0.0);
        let (rwb, rsb, rbb, rp_deq) = quantize_mlx_affine(&rp_raw, n_exp, h, 8, 64);
        tensors.insert(
            format!("{lp}.router.proj.weight"),
            ("U32", vec![n_exp, (h * 8) / 32], rwb),
        );
        tensors.insert(
            format!("{lp}.router.proj.scales"),
            ("BF16", vec![n_exp, h / 64], rsb),
        );
        tensors.insert(
            format!("{lp}.router.proj.biases"),
            ("BF16", vec![n_exp, h / 64], rbb),
        );
        let r_scale = make_vec(h, 224 + i * 40, 0.15, 1.0);
        let pes = make_vec(n_exp, 225 + i * 40, 0.25, 1.0);
        let pre2 = make_vec(h, 226 + i * 40, 0.12, 1.0);
        let post1 = make_vec(h, 227 + i * 40, 0.12, 1.0);
        let post2 = make_vec(h, 228 + i * 40, 0.12, 1.0);
        tensors.insert(
            format!("{lp}.router.scale"),
            ("BF16", vec![h], bf16_bytes(&r_scale)),
        );
        tensors.insert(
            format!("{lp}.router.per_expert_scale"),
            ("BF16", vec![n_exp], bf16_bytes(&pes)),
        );
        tensors.insert(
            format!("{lp}.pre_feedforward_layernorm_2.weight"),
            ("BF16", vec![h], bf16_bytes(&pre2)),
        );
        tensors.insert(
            format!("{lp}.post_feedforward_layernorm_1.weight"),
            ("BF16", vec![h], bf16_bytes(&post1)),
        );
        tensors.insert(
            format!("{lp}.post_feedforward_layernorm_2.weight"),
            ("BF16", vec![h], bf16_bytes(&post2)),
        );

        let mut add_3d_q4 = |stem: &str, n_out: usize, k_in: usize, seed: usize| -> Vec<f32> {
            let raw = make_vec(n_exp * n_out * k_in, seed, 0.08, 0.0);
            let (wb, sb, bb, deq) = quantize_mlx_affine(&raw, n_exp * n_out, k_in, 4, 64);
            tensors.insert(
                format!("{stem}.weight"),
                ("U32", vec![n_exp, n_out, (k_in * 4) / 32], wb),
            );
            tensors.insert(
                format!("{stem}.scales"),
                ("BF16", vec![n_exp, n_out, k_in / 64], sb),
            );
            tensors.insert(
                format!("{stem}.biases"),
                ("BF16", vec![n_exp, n_out, k_in / 64], bb),
            );
            deq
        };
        let ge = add_3d_q4(
            &format!("{lp}.experts.switch_glu.gate_proj"),
            moe_i,
            h,
            229 + i * 40,
        );
        let ue = add_3d_q4(
            &format!("{lp}.experts.switch_glu.up_proj"),
            moe_i,
            h,
            230 + i * 40,
        );
        let de = add_3d_q4(
            &format!("{lp}.experts.switch_glu.down_proj"),
            h,
            moe_i,
            231 + i * 40,
        );

        tensors.insert(
            format!("{lp}.input_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&in_n)),
        );
        tensors.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pa_n)),
        );
        tensors.insert(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pf_n)),
        );
        tensors.insert(
            format!("{lp}.post_feedforward_layernorm.weight"),
            ("BF16", vec![h], bf16_bytes(&pof_n)),
        );
        tensors.insert(
            format!("{lp}.self_attn.q_norm.weight"),
            ("BF16", vec![hd], bf16_bytes(&qn)),
        );
        tensors.insert(
            format!("{lp}.self_attn.k_norm.weight"),
            ("BF16", vec![hd], bf16_bytes(&kn)),
        );
        tensors.insert(
            format!("{lp}.layer_scalar"),
            ("BF16", vec![1], bf16_bytes(&[lscale])),
        );

        cpu_layers.push(CpuG4Layer {
            head_dim: hd,
            n_kv,
            is_sliding: is_sw,
            sliding_window: sw,
            rope_theta: theta,
            rotary_dim: rot_d,
            k_eq_v,
            layer_scalar: bf16_to_f32(f32_to_bf16(lscale)),
            input_norm: in_n,
            post_attn_norm: pa_n,
            pre_ffn_norm: pf_n,
            post_ffn_norm: pof_n,
            q_proj: qp,
            k_proj: kp,
            v_proj: vp,
            o_proj: op,
            q_norm: qn,
            k_norm: kn,
            gate_proj: gp,
            up_proj: up,
            down_proj: dp,
            moe: Some(CpuG4Moe {
                num_experts: n_exp,
                top_k,
                moe_inter: moe_i,
                router_proj: rp_deq,
                router_scale: r_scale,
                per_expert_scale: pes,
                pre_ffn_norm_2: pre2,
                post_ffn_norm_1: post1,
                post_ffn_norm_2: post2,
                gate_exps: ge,
                up_exps: ue,
                down_exps: de,
            }),
        });
    }

    write_safetensors(&tmp.0.join("model.safetensors"), &tensors)?;
    write_minimal_tokenizer(&tmp.0, vocab)?;
    fs::write(
        tmp.0.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": h,
                "intermediate_size": inter,
                "moe_intermediate_size": moe_i,
                "num_experts": n_exp,
                "top_k_experts": top_k,
                "enable_moe_block": true,
                "vocab_size": vocab,
                "num_hidden_layers": 2,
                "num_attention_heads": n_q,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "attention_k_eq_v": true,
                "hidden_activation": "gelu_pytorch_tanh",
                "final_logit_softcapping": softcap,
                "rms_norm_eps": eps,
                "sliding_window": 4,
                "tie_word_embeddings": true,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" },
                    "full_attention": { "rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25 }
                }
            }
        }))?,
    )?;

    let model = UniversalModel::load(&tmp.0, None, false)?;
    assert_eq!(model.config.family, UnivFamily::Gemma4);
    assert!(model.config.enable_moe);

    let prompt = [2u32, 9, 14, 4, 21];
    let next_tok = 17u32;
    let all_toks = [2u32, 9, 14, 4, 21, next_tok];
    let cpu_all = cpu_gemma4_forward(
        &all_toks,
        &embed,
        &final_norm,
        &cpu_layers,
        h,
        inter,
        vocab,
        n_q,
        eps,
        softcap,
    );

    let mut pre_logits = vec![0.0f32; vocab];
    let _ = model.engine().prefill(&prompt, Some(&mut pre_logits))?;
    let cos_pre = cosine_sim(&pre_logits, &cpu_all[4]);
    assert!(
        cos_pre > 0.999,
        "Gemma4 MoE MLX prefill cosine too low: {cos_pre}"
    );
    assert_eq!(
        argmax(&pre_logits),
        argmax(&cpu_all[4]),
        "Gemma4 MoE MLX prefill argmax mismatch"
    );

    let mut dec_logits = vec![0.0f32; vocab];
    let dec_arg = model
        .engine()
        .decode_step(&[next_tok], Some(&mut dec_logits))?;
    let cos_dec = cosine_sim(&dec_logits, &cpu_all[5]);
    assert!(
        cos_dec > 0.999,
        "Gemma4 MoE MLX decode cosine too low: {cos_dec}"
    );
    assert_eq!(
        dec_arg[0],
        argmax(&cpu_all[5]),
        "Gemma4 MoE MLX decode argmax mismatch"
    );

    // Verify B=2 continuous batching isolation + parity on Gemma 4 MoE!
    let s1 = model.engine().slot_create(128, false)?;
    let s2 = model.engine().slot_create(128, false)?;
    model.engine().slot_bind(s1)?;
    let _ = model.engine().prefill(&prompt, None)?;
    model.engine().slot_bind(s2)?;
    let _ = model.engine().prefill(&prompt, None)?;
    let mut b2_logits = vec![0.0f32; 2 * vocab];
    let b2_arg =
        model
            .engine()
            .forward_batch(&[s1, s2], &[next_tok, next_tok], Some(&mut b2_logits))?;
    assert_eq!(b2_arg[0], argmax(&cpu_all[5]));
    assert_eq!(b2_arg[1], argmax(&cpu_all[5]));
    assert!(cosine_sim(&b2_logits[..vocab], &cpu_all[5]) > 0.999);
    assert!(cosine_sim(&b2_logits[vocab..], &cpu_all[5]) > 0.999);
    Ok(())
}

struct GgufKv {
    buf: Vec<u8>,
    count: u64,
}
impl GgufKv {
    fn push_s(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }
    fn add_str(&mut self, k: &str, v: &str) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        Self::push_s(&mut self.buf, v);
        self.count += 1;
    }
    fn add_u32(&mut self, k: &str, v: u32) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }
    fn add_f32(&mut self, k: &str, v: f32) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&6u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }
    fn add_u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
    }
    fn add_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&7u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.buf.push(u8::from(v));
        }
        self.count += 1;
    }
    fn add_str_arr(&mut self, k: &str, vals: &[String]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_s(&mut self.buf, s);
        }
        self.count += 1;
    }
}

fn write_gguf_v3(
    path: &Path,
    kv: &GgufKv,
    tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv.count.to_le_bytes());
    hdr.extend_from_slice(&kv.buf);

    let mut data = Vec::new();
    for (name, dims, ty, bytes) in tensors {
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        let off = data.len() as u64;
        GgufKv::push_s(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.as_u32().to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        data.extend_from_slice(bytes);
    }
    while !hdr.len().is_multiple_of(32) {
        hdr.push(0);
    }
    let mut f = File::create(path)?;
    f.write_all(&hdr)?;
    f.write_all(&data)?;
    Ok(())
}

#[test]
fn gemma4_moe_native_gguf_v3_fused_gate_up_exps_metal_parity() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new("moe_gguf")?;
    let (h, inter, moe_i, n_exp, top_k, vocab, n_q) = (
        128usize, 128usize, 64usize, 16usize, 4usize, 64usize, 4usize,
    );
    let eps = 1e-6f32;
    let softcap = 30.0f32;

    let mut kv = GgufKv {
        buf: Vec::new(),
        count: 0,
    };
    kv.add_str("general.architecture", "gemma4");
    kv.add_u32("gemma4.block_count", 2);
    kv.add_u32("gemma4.embedding_length", h as u32);
    kv.add_u32("gemma4.feed_forward_length", inter as u32);
    kv.add_u32("gemma4.expert_feed_forward_length", moe_i as u32);
    kv.add_u32("gemma4.expert_count", n_exp as u32);
    kv.add_u32("gemma4.expert_used_count", top_k as u32);
    kv.add_u32("gemma4.attention.head_count", n_q as u32);
    kv.add_u32_arr("gemma4.attention.head_count_kv", &[2, 1]);
    kv.add_u32("gemma4.attention.key_length", 512);
    kv.add_u32("gemma4.attention.key_length_swa", 256);
    kv.add_u32("gemma4.attention.sliding_window", 4);
    kv.add_bool_arr("gemma4.attention.sliding_window_pattern", &[true, false]);
    kv.add_f32("gemma4.attention.layer_norm_rms_epsilon", eps);
    kv.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    kv.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    kv.add_u32("gemma4.rope.dimension_count", 128);
    kv.add_f32("gemma4.final_logit_softcapping", softcap);
    kv.add_str("tokenizer.ggml.model", "llama");
    let toks_s: Vec<String> = (0..vocab).map(|i| format!("tok{i}")).collect();
    kv.add_str_arr("tokenizer.ggml.tokens", &toks_s);
    kv.add_u32("tokenizer.ggml.bos_token_id", 2);
    kv.add_u32("tokenizer.ggml.eos_token_id", 1);

    let mut gtensors = Vec::new();
    let (emb_raw, emb_deq) = make_q8_0_mat(vocab, h, 301);
    let fn_vec = make_vec(h, 302, 0.15, 1.0);
    gtensors.push((
        "token_embd.weight".to_owned(),
        vec![h as u64, vocab as u64],
        GgmlType::Q8_0,
        emb_raw,
    ));
    gtensors.push((
        "output_norm.weight".to_owned(),
        vec![h as u64],
        GgmlType::F32,
        fn_vec.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ));

    let specs = [
        (
            256usize,
            2usize,
            true,
            4usize,
            10_000.0f32,
            0usize,
            false,
            0.92f32,
        ),
        (
            512usize,
            1usize,
            false,
            0usize,
            1_000_000.0f32,
            128usize,
            true,
            1.08f32,
        ),
    ];
    let mut cpu_layers = Vec::new();
    for (i, &(hd, n_kv, is_sw, sw, theta, rot_d, k_eq_v, lscale)) in specs.iter().enumerate() {
        let qd = n_q * hd;
        let kvd = n_kv * hd;
        let mut add_f32_1d = |name: String, v: &[f32]| {
            gtensors.push((
                name,
                vec![v.len() as u64],
                GgmlType::F32,
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        };
        let in_n = make_vec(h, 400 + i * 30, 0.12, 1.0);
        let pa_n = make_vec(h, 401 + i * 30, 0.12, 1.0);
        let pf_n = make_vec(h, 402 + i * 30, 0.12, 1.0);
        let pof_n = make_vec(h, 403 + i * 30, 0.12, 1.0);
        let qn = make_vec(hd, 404 + i * 30, 0.12, 1.0);
        let kn = make_vec(hd, 405 + i * 30, 0.12, 1.0);
        let r_scale = make_vec(h, 406 + i * 30, 0.15, 1.0);
        let pes = make_vec(n_exp, 407 + i * 30, 0.20, 1.0);
        let pre2 = make_vec(h, 408 + i * 30, 0.12, 1.0);
        let post1 = make_vec(h, 409 + i * 30, 0.12, 1.0);
        let post2 = make_vec(h, 410 + i * 30, 0.12, 1.0);

        add_f32_1d(format!("blk.{i}.attn_norm.weight"), &in_n);
        add_f32_1d(format!("blk.{i}.post_attention_norm.weight"), &pa_n);
        add_f32_1d(format!("blk.{i}.ffn_norm.weight"), &pf_n);
        add_f32_1d(format!("blk.{i}.post_ffw_norm.weight"), &pof_n);
        add_f32_1d(format!("blk.{i}.attn_q_norm.weight"), &qn);
        add_f32_1d(format!("blk.{i}.attn_k_norm.weight"), &kn);
        add_f32_1d(format!("blk.{i}.layer_output_scale.weight"), &[lscale]);
        add_f32_1d(format!("blk.{i}.ffn_gate_inp.scale"), &r_scale);
        add_f32_1d(format!("blk.{i}.ffn_down_exps.scale"), &pes);
        add_f32_1d(format!("blk.{i}.pre_ffw_norm_2.weight"), &pre2);
        add_f32_1d(format!("blk.{i}.post_ffw_norm_1.weight"), &post1);
        add_f32_1d(format!("blk.{i}.post_ffw_norm_2.weight"), &post2);

        let (qr, qd_w) = make_q8_0_mat(qd, h, 411 + i * 30);
        let (kr, kd_w) = make_q8_0_mat(kvd, h, 412 + i * 30);
        let (or, od_w) = make_q8_0_mat(h, qd, 414 + i * 30);
        let (gr, gd_w) = make_q8_0_mat(inter, h, 415 + i * 30);
        let (ur, ud_w) = make_q8_0_mat(inter, h, 416 + i * 30);
        let (dr, dd_w) = make_q8_0_mat(h, inter, 417 + i * 30);
        let (rpr, rp_w) = make_q8_0_mat(n_exp, h, 418 + i * 30);
        gtensors.push((
            format!("blk.{i}.attn_q.weight"),
            vec![h as u64, qd as u64],
            GgmlType::Q8_0,
            qr,
        ));
        gtensors.push((
            format!("blk.{i}.attn_k.weight"),
            vec![h as u64, kvd as u64],
            GgmlType::Q8_0,
            kr,
        ));
        let vd_w = if k_eq_v {
            None
        } else {
            let (vr, vw) = make_q8_0_mat(kvd, h, 413 + i * 30);
            gtensors.push((
                format!("blk.{i}.attn_v.weight"),
                vec![h as u64, kvd as u64],
                GgmlType::Q8_0,
                vr,
            ));
            Some(vw)
        };
        gtensors.push((
            format!("blk.{i}.attn_output.weight"),
            vec![qd as u64, h as u64],
            GgmlType::Q8_0,
            or,
        ));
        gtensors.push((
            format!("blk.{i}.ffn_gate.weight"),
            vec![h as u64, inter as u64],
            GgmlType::Q8_0,
            gr,
        ));
        gtensors.push((
            format!("blk.{i}.ffn_up.weight"),
            vec![h as u64, inter as u64],
            GgmlType::Q8_0,
            ur,
        ));
        gtensors.push((
            format!("blk.{i}.ffn_down.weight"),
            vec![inter as u64, h as u64],
            GgmlType::Q8_0,
            dr,
        ));
        gtensors.push((
            format!("blk.{i}.ffn_gate_inp.weight"),
            vec![h as u64, n_exp as u64],
            GgmlType::Q8_0,
            rpr,
        ));

        // Fused 3D `ffn_gate_up_exps` [H, 2*moe_I, E] in GGML order -> [E, 2*moe_I, H] row-major!
        let (gur, gu_w) = make_q8_0_mat(n_exp * 2 * moe_i, h, 419 + i * 30);
        let (dnr, dn_w) = make_q8_0_mat(n_exp * h, moe_i, 420 + i * 30);
        gtensors.push((
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            vec![h as u64, (2 * moe_i) as u64, n_exp as u64],
            GgmlType::Q8_0,
            gur,
        ));
        gtensors.push((
            format!("blk.{i}.ffn_down_exps.weight"),
            vec![moe_i as u64, h as u64, n_exp as u64],
            GgmlType::Q8_0,
            dnr,
        ));

        // Unpack fused `gu_w` into separate `ge`/`ue` for the CPU reference oracle.
        let mut ge = Vec::with_capacity(n_exp * moe_i * h);
        let mut ue = Vec::with_capacity(n_exp * moe_i * h);
        for e in 0..n_exp {
            let base = e * 2 * moe_i * h;
            ge.extend_from_slice(&gu_w[base..base + moe_i * h]);
            ue.extend_from_slice(&gu_w[base + moe_i * h..base + 2 * moe_i * h]);
        }

        cpu_layers.push(CpuG4Layer {
            head_dim: hd,
            n_kv,
            is_sliding: is_sw,
            sliding_window: sw,
            rope_theta: theta,
            rotary_dim: rot_d,
            k_eq_v,
            layer_scalar: lscale,
            input_norm: in_n,
            post_attn_norm: pa_n,
            pre_ffn_norm: pf_n,
            post_ffn_norm: pof_n,
            q_proj: qd_w,
            k_proj: kd_w,
            v_proj: vd_w,
            o_proj: od_w,
            q_norm: qn,
            k_norm: kn,
            gate_proj: gd_w,
            up_proj: ud_w,
            down_proj: dd_w,
            moe: Some(CpuG4Moe {
                num_experts: n_exp,
                top_k,
                moe_inter: moe_i,
                router_proj: rp_w,
                router_scale: r_scale,
                per_expert_scale: pes,
                pre_ffn_norm_2: pre2,
                post_ffn_norm_1: post1,
                post_ffn_norm_2: post2,
                gate_exps: ge,
                up_exps: ue,
                down_exps: dn_w,
            }),
        });
    }

    let gguf_path = tmp.0.join("gemma4-26b-a4b-synth-q8_0.gguf");
    write_gguf_v3(&gguf_path, &kv, &gtensors)?;

    let model = UniversalModel::load(&gguf_path, None, false)?;
    assert_eq!(model.model_format(), "gguf");
    assert_eq!(model.config.family, UnivFamily::Gemma4);
    assert!(model.config.enable_moe);
    assert_eq!(model.config.layer_schedule[0].head_dim, 256);
    assert_eq!(model.config.layer_schedule[1].head_dim, 512);
    assert_eq!(model.config.layer_schedule[1].num_kv_heads, 1);
    assert!(model.config.layer_schedule[1].k_eq_v);

    let prompt = [4u32, 12, 6, 18, 9];
    let next_tok = 25u32;
    let all_toks = [4u32, 12, 6, 18, 9, next_tok];
    let cpu_all = cpu_gemma4_forward(
        &all_toks,
        &emb_deq,
        &fn_vec,
        &cpu_layers,
        h,
        inter,
        vocab,
        n_q,
        eps,
        softcap,
    );

    let mut pre_logits = vec![0.0f32; vocab];
    let _ = model.engine().prefill(&prompt, Some(&mut pre_logits))?;
    let cos_pre = cosine_sim(&pre_logits, &cpu_all[4]);
    assert!(
        cos_pre > 0.999,
        "Gemma4 MoE GGUF prefill cosine too low: {cos_pre}"
    );
    assert_eq!(
        argmax(&pre_logits),
        argmax(&cpu_all[4]),
        "Gemma4 MoE GGUF prefill argmax mismatch"
    );

    let mut dec_logits = vec![0.0f32; vocab];
    let dec_arg = model
        .engine()
        .decode_step(&[next_tok], Some(&mut dec_logits))?;
    let cos_dec = cosine_sim(&dec_logits, &cpu_all[5]);
    assert!(
        cos_dec > 0.999,
        "Gemma4 MoE GGUF decode cosine too low: {cos_dec}"
    );
    assert_eq!(
        dec_arg[0],
        argmax(&cpu_all[5]),
        "Gemma4 MoE GGUF decode argmax mismatch"
    );
    Ok(())
}
