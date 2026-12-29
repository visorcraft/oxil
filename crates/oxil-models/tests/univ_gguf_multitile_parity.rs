//! Multi-tile Universal GGUF prefill parity test (`M = 200 > 192`, `N = 6400 > max_rows_w = 6144`):
//! exercises the scatter-free direct `y_stride/y_col_off` multi-tile BF16 path (`r0 = 0`, `r0 = 6144`)
//! and hoisted `encode_prescale_x` against an exact CPU-dequantized BF16 reference model.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::error::Error;
use std::fs;
use std::path::Path;

use oxil_models::UniversalModel;
use oxil_models::gguf::{GgmlType, dequantize_row};
use serde_json::json;

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;
    if v == 0.0 {
        return sign;
    }
    let he = (exp + 15).clamp(1, 30) as u16;
    let hm = ((frac + 0x1000) >> 13).min(0x3FF) as u16;
    sign | (he << 10) | hm
}

fn make_ggml_mat(ty: GgmlType, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let rb = ty.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    let nb = cols / ty.block_elements();
    let bsz = ty.block_bytes();
    let sc_bits = f32_to_f16_bits(0.004);
    let mn_bits = f32_to_f16_bits(0.0015);
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        for b in 0..nb {
            let blk = &mut row[b * bsz..(b + 1) * bsz];
            for (i, byte) in blk.iter_mut().enumerate() {
                *byte = ((r * 37 + b * 19 + i * 11 + seed * 7 + 3) & 0xFF) as u8;
            }
            match ty {
                GgmlType::Q4K | GgmlType::Q5K => {
                    blk[0..2].copy_from_slice(&sc_bits.to_le_bytes());
                    blk[2..4].copy_from_slice(&mn_bits.to_le_bytes());
                }
                GgmlType::Q6K => blk[208..210].copy_from_slice(&sc_bits.to_le_bytes()),
                _ => blk[0..2].copy_from_slice(&sc_bits.to_le_bytes()),
            }
        }
    }
    raw
}

fn dequant_mat_to_bf16(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let rb = ty.row_bytes(cols)?;
    let mut frow = vec![0.0f32; cols];
    let mut out = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        dequantize_row(ty, &raw[r * rb..(r + 1) * rb], &mut frow)?;
        for &v in &frow {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    Ok(out)
}

struct KvBuf {
    buf: Vec<u8>,
    count: u64,
}
impl KvBuf {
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
    fn add_i32_arr(&mut self, k: &str, vals: &[i32]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&5u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
    }
}

fn write_gguf(
    path: &Path,
    kv: &KvBuf,
    tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv.count.to_le_bytes());
    out.extend_from_slice(&kv.buf);
    let mut rel = 0u64;
    let mut rels = Vec::with_capacity(tensors.len());
    for (name, dims, ty, data) in tensors {
        KvBuf::push_s(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.as_u32().to_le_bytes());
        out.extend_from_slice(&rel.to_le_bytes());
        rels.push(rel);
        rel += (data.len() as u64).div_ceil(32) * 32;
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let data_start = out.len();
    for ((_, _, _, data), r_off) in tensors.iter().zip(rels.iter()) {
        let target = data_start + usize::try_from(*r_off).unwrap_or(0);
        while out.len() < target {
            out.push(0);
        }
        out.extend_from_slice(data);
    }
    fs::write(path, out)?;
    Ok(())
}

fn write_safetensors(
    path: &Path,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, data) in tensors {
        while !payload.len().is_multiple_of(16) {
            payload.push(0);
        }
        let start = payload.len();
        payload.extend_from_slice(data);
        let end = payload.len();
        header.insert(
            name.clone(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while !(hdr_bytes.len() + 8).is_multiple_of(16) {
        hdr_bytes.push(b' ');
    }
    let mut file = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&hdr_bytes);
    file.extend_from_slice(&payload);
    fs::write(path, file)?;
    Ok(())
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

#[test]
fn universal_gguf_multitile_prefill_matches_bf16_reference() -> Result<(), Box<dyn Error>> {
    let root = std::env::temp_dir().join(format!("oxil_univ_gguf_mt_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let bf_dir = root.join("ref-bf16");
    fs::create_dir_all(&bf_dir)?;
    let gguf_path = root.join("qwen3-multitile.gguf");

    // H=2048 -> bf16_row_b=4096 -> max_rows_w = 24 MiB / 4096 = 6144.
    // inter=6400 > 6144 forces 2 tiles (r0=0 n=6144, r0=6144 n=256) at M=200 > 192!
    let h = 2048usize;
    let inter = 6400usize;
    let n_q = 16usize;
    let n_kv = 4usize;
    let head_dim = 128usize;
    let q_dim = n_q * head_dim;
    let kv_dim = n_kv * head_dim;
    let vocab = 256usize;

    let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tys = vec![1i32; vocab];
    let mut kv = KvBuf {
        buf: Vec::new(),
        count: 0,
    };
    kv.add_str("general.architecture", "qwen3");
    kv.add_u32("qwen3.block_count", 1);
    kv.add_u32("qwen3.embedding_length", h as u32);
    kv.add_u32("qwen3.feed_forward_length", inter as u32);
    kv.add_u32("qwen3.attention.head_count", n_q as u32);
    kv.add_u32("qwen3.attention.head_count_kv", n_kv as u32);
    kv.add_u32("qwen3.attention.key_length", head_dim as u32);
    kv.add_u32("qwen3.context_length", 4096);
    kv.add_f32("qwen3.rope.freq_base", 1_000_000.0);
    kv.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    kv.add_str("tokenizer.ggml.model", "gpt2");
    kv.add_u32("tokenizer.ggml.bos_token_id", 0);
    kv.add_u32("tokenizer.ggml.eos_token_id", 1);
    kv.add_str_arr("tokenizer.ggml.tokens", &toks);
    kv.add_i32_arr("tokenizer.ggml.token_type", &tys);

    let mut g_t: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    let mut b_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add_q = |g_name: &str,
                     b_name: &str,
                     rows: usize,
                     cols: usize,
                     ty: GgmlType,
                     seed: usize|
     -> Result<(), Box<dyn Error>> {
        let raw = make_ggml_mat(ty, rows, cols, seed);
        let bf = dequant_mat_to_bf16(ty, &raw, rows, cols)?;
        g_t.push((g_name.to_owned(), vec![cols as u64, rows as u64], ty, raw));
        b_t.push((b_name.to_owned(), "BF16", vec![rows, cols], bf));
        Ok(())
    };

    add_q(
        "token_embd.weight",
        "model.embed_tokens.weight",
        vocab,
        h,
        GgmlType::Q8_0,
        1,
    )?;
    add_q(
        "output.weight",
        "lm_head.weight",
        vocab,
        h,
        GgmlType::Q8_0,
        2,
    )?;
    add_q(
        "blk.0.attn_q.weight",
        "model.layers.0.self_attn.q_proj.weight",
        q_dim,
        h,
        GgmlType::Q4K,
        3,
    )?;
    add_q(
        "blk.0.attn_k.weight",
        "model.layers.0.self_attn.k_proj.weight",
        kv_dim,
        h,
        GgmlType::Q4K,
        4,
    )?;
    add_q(
        "blk.0.attn_v.weight",
        "model.layers.0.self_attn.v_proj.weight",
        kv_dim,
        h,
        GgmlType::Q4K,
        5,
    )?;
    add_q(
        "blk.0.attn_output.weight",
        "model.layers.0.self_attn.o_proj.weight",
        h,
        q_dim,
        GgmlType::Q5K,
        6,
    )?;
    add_q(
        "blk.0.ffn_gate.weight",
        "model.layers.0.mlp.gate_proj.weight",
        inter,
        h,
        GgmlType::Q4K,
        7,
    )?;
    add_q(
        "blk.0.ffn_up.weight",
        "model.layers.0.mlp.up_proj.weight",
        inter,
        h,
        GgmlType::Q5K,
        8,
    )?;
    add_q(
        "blk.0.ffn_down.weight",
        "model.layers.0.mlp.down_proj.weight",
        h,
        inter,
        GgmlType::Q6K,
        9,
    )?;

    for (gn, bn, dim) in [
        ("output_norm.weight", "model.norm.weight", h),
        (
            "blk.0.attn_norm.weight",
            "model.layers.0.input_layernorm.weight",
            h,
        ),
        (
            "blk.0.ffn_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            h,
        ),
        (
            "blk.0.attn_q_norm.weight",
            "model.layers.0.self_attn.q_norm.weight",
            head_dim,
        ),
        (
            "blk.0.attn_k_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            head_dim,
        ),
    ] {
        let ones = vec![1.0f32; dim];
        g_t.push((
            gn.to_owned(),
            vec![dim as u64],
            GgmlType::F32,
            f32_bytes(&ones),
        ));
        b_t.push((bn.to_owned(), "BF16", vec![dim], bf16_bytes(&ones)));
    }

    write_gguf(&gguf_path, &kv, &g_t)?;
    write_safetensors(&bf_dir.join("model.safetensors"), &b_t)?;
    let cfg = json!({
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false
    });
    let mut vmap = serde_json::Map::new();
    for (i, t) in toks.iter().enumerate() {
        vmap.insert(t.clone(), json!(i));
    }
    fs::write(bf_dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    fs::write(
        bf_dir.join("tokenizer.json"),
        serde_json::to_vec(
            &json!({ "model": { "type": "BPE", "vocab": vmap }, "added_tokens": [] }),
        )?,
    )?;

    let m_gguf = UniversalModel::load(&gguf_path, None, false)?;
    let m_bf16 = UniversalModel::load(&bf_dir, None, false)?;

    // M = 200 > 192 forces the tiled BF16 GEMM path across both single-tile and 2-tile projections!
    let prompt: Vec<u32> = (0..200u32).map(|i| (i * 17 + 5) % (vocab as u32)).collect();
    let mut l_gguf = vec![0.0f32; vocab];
    let mut l_bf16 = vec![0.0f32; vocab];
    let top_gguf = m_gguf.engine().prefill(&prompt, Some(&mut l_gguf))?;
    let top_bf16 = m_bf16.engine().prefill(&prompt, Some(&mut l_bf16))?;

    let mut max_err = 0.0f32;
    let mut max_ref = 0.0f32;
    for (a, b) in l_gguf.iter().zip(l_bf16.iter()) {
        assert!(a.is_finite() && b.is_finite());
        max_err = max_err.max((a - b).abs());
        max_ref = max_ref.max(b.abs());
    }
    let rel = max_err / max_ref.max(1e-3);
    assert!(
        rel < 2e-2,
        "multi-tile GGUF vs BF16 reference mismatch: max_err={max_err}, max_ref={max_ref}, rel={rel}"
    );
    assert_eq!(
        top_gguf, top_bf16,
        "multi-tile GGUF greedy argmax must match exact BF16 reference"
    );

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
