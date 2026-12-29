//! End-to-end GPU bit-exact (`0-ULP`) parity tests for HYPREX v1 on Mistral 5.
//!
//! Builds a synthetic 4-block Mistral 5 checkpoint (`GDP+MoE`, `DSA+MoE`, `GDP+MoE`, `DSA+MoE`)
//! on disk in both MXFP4 (`format=0`) and GGML Q8_0 (`format=4`), runs identical workloads through
//! full-RAM and HYPREX multi-slab tiered execution (`P=1` pinned, `3` tiered layers, `~40%` arena
//! across multiple `MTLBuffer` slabs), and asserts 0-ULP bit-identical logits across:
//! - Cold prefill (`T=20`, exercising `PrefillBypass` + grouped MoE)
//! - Autoregressive decode (`T=1` x 10 steps, exercising hits, DLFU evictions, multi-slab reads)
//! - Speculative verify (`T=4` with `save_spec_snapshots=true`, dedup MoE)
//! - Continuous batching (`B=2` isolated slots via `forward_batch`)
//! - Post-decode prefill (`T=20`, verifying `PrefillBypass` preserves warm decode cache)

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use oxil_metal::mistral5::{
    M5BlockDesc, M5EngineInitDesc, M5ExpertDesc, M5FitqExpertDesc, M5LinearDesc, M5MtpDesc,
    M5TensorRef, Mistral5MetalEngine,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    #[allow(unsafe_code)]
    fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k, std::env::var(k).ok()));
            // SAFETY: serialized by `ENV_LOCK` across all tests in this integration binary.
            unsafe {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..) {
            // SAFETY: serialized by `ENV_LOCK` across all tests in this integration binary.
            unsafe {
                match prev {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

struct ShardBuilder {
    buf: Vec<u8>,
    rng: u64,
}

impl ShardBuilder {
    fn new(seed: u64) -> Self {
        // Deliberately start with an unaligned prefix (`4169` bytes) to stress 16 KiB F_NOCACHE
        // alignment bouncing on every single expert sub-tensor.
        Self {
            buf: vec![0xA5u8; 4169],
            rng: seed,
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn push_align(&mut self, align: usize) {
        let rem = self.buf.len() % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }

    fn push_bf16_vec(&mut self, len: usize, scale: f32, bias: f32) -> M5TensorRef {
        self.push_align(16);
        let off = self.buf.len() as u64;
        for _ in 0..len {
            let f = bias + self.next_f32(scale);
            let u = f.to_bits();
            let bf = ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16;
            self.buf.extend_from_slice(&bf.to_le_bytes());
        }
        M5TensorRef {
            shard_idx: 0,
            byte_offset: off,
            dtype: 0,
        }
    }

    fn push_f32_vec(&mut self, len: usize, scale: f32) -> M5TensorRef {
        self.push_align(16);
        let off = self.buf.len() as u64;
        for _ in 0..len {
            let f = self.next_f32(scale);
            self.buf.extend_from_slice(&f.to_le_bytes());
        }
        M5TensorRef {
            shard_idx: 0,
            byte_offset: off,
            dtype: 2,
        }
    }

    fn push_bf16_linear(&mut self, out_dim: u32, in_dim: u32, scale: f32) -> M5LinearDesc {
        let r = self.push_bf16_vec((out_dim as usize) * (in_dim as usize), scale, 0.0);
        M5LinearDesc {
            w_shard: 0,
            w_offset: r.byte_offset,
            s_shard: 0,
            s_offset: 0,
            b_shard: 0,
            b_offset: 0,
            out_dim,
            in_dim,
            format: 0,
            sb_is_f16: false,
        }
    }

    fn push_mxfp4_expert(&mut self, inter: usize, lat: usize) -> M5ExpertDesc {
        // Deliberate unaligned padding (`137` bytes) between experts.
        self.buf.extend_from_slice(&[0x5Au8; 137]);
        let w1_off = self.buf.len() as u64;
        for _ in 0..(inter * (lat / 2)) {
            let v = (self.next_u32() & 0x77) as u8;
            self.buf.push(v);
        }
        let s1_off = self.buf.len() as u64;
        for _ in 0..(inter * (lat / 32)) {
            let v = 123u8 + (self.next_u32() % 5) as u8;
            self.buf.push(v);
        }
        let w2_off = self.buf.len() as u64;
        for _ in 0..(lat * (inter / 2)) {
            let v = (self.next_u32() & 0x77) as u8;
            self.buf.push(v);
        }
        let s2_off = self.buf.len() as u64;
        for _ in 0..(lat * (inter / 32)) {
            let v = 123u8 + (self.next_u32() % 5) as u8;
            self.buf.push(v);
        }
        M5ExpertDesc {
            w1_shard: 0,
            w1_off,
            s1_shard: 0,
            s1_off,
            b1_shard: 0,
            b1_off: 0,
            w2_shard: 0,
            w2_off,
            s2_shard: 0,
            s2_off,
            b2_shard: 0,
            b2_off: 0,
        }
    }

    fn push_ggml_q8_0_expert(&mut self, inter: usize, lat: usize) -> M5ExpertDesc {
        // GGML Q8_0 (`type = 8`): 34 bytes per 32 elements = fp16 scale + 32 i8.
        // GGUF v3 aligns tensors to 32 bytes (still unaligned wrt 16 KiB APFS pages).
        self.buf.extend_from_slice(&[0x3Cu8; 160]);
        self.push_align(32);
        let push_q8_mat = |sb: &mut Self, rows: usize, cols: usize| -> u64 {
            let off = sb.buf.len() as u64;
            let n_blk = rows * (cols / 32);
            for _ in 0..n_blk {
                let d_f16: u16 = 0x2800 + (sb.next_u32() % 4) as u16 * 0x0100;
                sb.buf.extend_from_slice(&d_f16.to_le_bytes());
                for _ in 0..32 {
                    let q = i8::try_from(sb.next_u32() % 17).unwrap_or(0) - 8;
                    sb.buf.push(q.to_ne_bytes()[0]);
                }
            }
            off
        };
        let w1_off = push_q8_mat(self, inter, lat);
        let w2_off = push_q8_mat(self, lat, inter);
        M5ExpertDesc {
            w1_shard: 0,
            w1_off,
            s1_shard: 0,
            s1_off: 0,
            b1_shard: 0,
            b1_off: 0,
            w2_shard: 0,
            w2_off,
            s2_shard: 0,
            s2_off: 0,
            b2_shard: 0,
            b2_off: 0,
        }
    }

    fn push_affine_4bit_g64_expert(&mut self, inter: usize, lat: usize) -> M5ExpertDesc {
        // MLX Affine 4-bit g=64 bf16 scales/biases (`meta = 0x64`): 4-byte aligned weights & sb.
        self.buf.extend_from_slice(&[0x4Du8; 144]);
        self.push_align(16);
        let push_aff = |sb: &mut Self, rows: usize, cols: usize| -> (u64, u64, u64) {
            let w_off = sb.buf.len() as u64;
            for _ in 0..(rows * (cols / 2)) {
                let b = (sb.next_u32() & 0xFF) as u8;
                sb.buf.push(b);
            }
            sb.push_align(16);
            let s_off = sb.buf.len() as u64;
            for _ in 0..(rows * (cols / 64)) {
                let f = 0.015 + sb.next_f32(0.005).abs();
                let u = f.to_bits();
                let bf = ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16;
                sb.buf.extend_from_slice(&bf.to_le_bytes());
            }
            sb.push_align(16);
            let b_off = sb.buf.len() as u64;
            for _ in 0..(rows * (cols / 64)) {
                let f = sb.next_f32(0.05);
                let u = f.to_bits();
                let bf = ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16;
                sb.buf.extend_from_slice(&bf.to_le_bytes());
            }
            (w_off, s_off, b_off)
        };
        let (w1_off, s1_off, b1_off) = push_aff(self, inter, lat);
        let (w2_off, s2_off, b2_off) = push_aff(self, lat, inter);
        M5ExpertDesc {
            w1_shard: 0,
            w1_off,
            s1_shard: 0,
            s1_off,
            b1_shard: 0,
            b1_off,
            w2_shard: 0,
            w2_off,
            s2_shard: 0,
            s2_off,
            b2_shard: 0,
            b2_off,
        }
    }

    fn push_fitq_expert(
        &mut self,
        inter: usize,
        lat: usize,
        shared_w1_isign: &[u32],
    ) -> M5FitqExpertDesc {
        // FITQ oQh v2 (`code = 2` -> 24 u32 words per 16x16 tile, `rot_in = 128`).
        // Deliberately use shared `w1_isign` across all experts (exercises `topk_ids[0]` path!)
        // and distinct per-expert `w2_isign`.
        self.buf.extend_from_slice(&[0x6Bu8; 112]);
        self.push_align(16);
        let push_mat = |sb: &mut Self,
                        out_d: usize,
                        in_d: usize,
                        fixed_isign: Option<&[u32]>|
         -> (u64, u64, u64, u64) {
            sb.push_align(16);
            let w_off = sb.buf.len() as u64;
            let n_words = (out_d / 16) * (in_d / 16) * 24;
            for _ in 0..n_words {
                let word = sb.next_u32();
                sb.buf.extend_from_slice(&word.to_le_bytes());
            }
            sb.push_align(16);
            let r_off = sb.buf.len() as u64;
            for _ in 0..out_d {
                let rs = 0.04 + sb.next_f32(0.01).abs();
                sb.buf.extend_from_slice(&rs.to_le_bytes());
            }
            sb.push_align(16);
            let i_off = sb.buf.len() as u64;
            if let Some(fixed) = fixed_isign {
                for &w in fixed {
                    sb.buf.extend_from_slice(&w.to_le_bytes());
                }
            } else {
                for _ in 0..(in_d / 32) {
                    let w = sb.next_u32();
                    sb.buf.extend_from_slice(&w.to_le_bytes());
                }
            }
            sb.push_align(16);
            let o_off = sb.buf.len() as u64;
            for _ in 0..(out_d / 32) {
                let w = sb.next_u32();
                sb.buf.extend_from_slice(&w.to_le_bytes());
            }
            (w_off, r_off, i_off, o_off)
        };
        let (w1_w, w1_r, w1_i, w1_o) = push_mat(self, inter, lat, Some(shared_w1_isign));
        let (w2_w, w2_r, w2_i, w2_o) = push_mat(self, lat, inter, None);
        M5FitqExpertDesc {
            w1_words_shard: 0,
            w1_words_off: w1_w,
            w1_rscale_shard: 0,
            w1_rscale_off: w1_r,
            w1_isign_shard: 0,
            w1_isign_off: w1_i,
            w1_osign_shard: 0,
            w1_osign_off: w1_o,
            w1_code: 2,
            w1_rot_in: 128,
            w2_words_shard: 0,
            w2_words_off: w2_w,
            w2_rscale_shard: 0,
            w2_rscale_off: w2_r,
            w2_isign_shard: 0,
            w2_isign_off: w2_i,
            w2_osign_shard: 0,
            w2_osign_off: w2_o,
            w2_code: 2,
            w2_rot_in: 128,
        }
    }
}

struct TempShard {
    path: PathBuf,
}

impl Drop for TempShard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_synthetic_m5(
    tag: &str,
    expert_format: u8,
) -> Result<(TempShard, M5EngineInitDesc), Box<dyn std::error::Error>> {
    const DIM: u32 = 256;
    const VOCAB: u32 = 64;
    const NUM_RES: u32 = 3;
    const GDP_HEADS: u32 = 2;
    const GDP_HH: u32 = 3;
    const N_HEADS: u32 = 2;
    const HEAD_DIM: u32 = 256;
    const NUM_EXPERTS: u32 = 16;
    const TOP_K: u32 = 4;
    const LAT: u32 = 128;
    const INTER: u32 = 256;

    let mut sb = ShardBuilder::new(0x00C0_FFEE_u64 ^ u64::from(expert_format));
    let tok_embeddings = sb.push_bf16_vec((VOCAB * DIM) as usize, 0.25, 0.0);
    let wide_readout_logit = sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0);
    let final_norm = sb.push_bf16_vec(DIM as usize, 0.05, 1.0);
    let lm_head = sb.push_bf16_linear(VOCAB, DIM, 0.05);

    let mut blocks = Vec::with_capacity(4);
    for bi in 0..4u32 {
        let is_dsa = (bi % 2) == 1;
        let mut bd = M5BlockDesc {
            block_idx: bi,
            is_dsa,
            ffn_kind: 2,
            use_sparse: false,
            has_indexer: false,
            attn_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_write_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_ret_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            ffn_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_write_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_ret_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            shortcut_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            shortcut_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            moe_gate: sb.push_bf16_linear(NUM_EXPERTS, DIM, 0.2),
            moe_router_bias: sb.push_f32_vec(NUM_EXPERTS as usize, 0.05),
            moe_down: sb.push_bf16_linear(LAT, DIM, 0.05),
            moe_up: sb.push_bf16_linear(DIM, LAT, 0.05),
            moe_latent_norm: sb.push_bf16_vec(LAT as usize, 0.05, 1.0),
            shared_w1: sb.push_bf16_linear(INTER, DIM, 0.05),
            shared_w2: sb.push_bf16_linear(DIM, INTER, 0.05),
            expert_format,
            expert_meta: match expert_format {
                4 => 8u32 | (8u32 << 16),
                3 => 0x64u32 | (0x64u32 << 16),
                _ => 0,
            },
            ..M5BlockDesc::default()
        };
        if is_dsa {
            bd.dsa_wq = sb.push_bf16_linear(N_HEADS * HEAD_DIM, DIM, 0.04);
            bd.dsa_wk = sb.push_bf16_linear(HEAD_DIM, DIM, 0.04);
            bd.dsa_wv = sb.push_bf16_linear(HEAD_DIM, DIM, 0.04);
            bd.dsa_wo = sb.push_bf16_linear(DIM, N_HEADS * HEAD_DIM, 0.04);
        } else {
            bd.gdp_wq = sb.push_bf16_linear(GDP_HEADS * 128, DIM, 0.04);
            bd.gdp_wk = sb.push_bf16_linear(GDP_HEADS * GDP_HH * 128, DIM, 0.04);
            bd.gdp_wv = sb.push_bf16_linear(GDP_HEADS * GDP_HH * 64, DIM, 0.04);
            bd.gdp_wo_gate = sb.push_bf16_linear(GDP_HEADS * 64, DIM, 0.04);
            bd.gdp_w_decay = sb.push_bf16_linear(GDP_HEADS, DIM, 0.04);
            bd.gdp_w_beta = sb.push_bf16_linear(GDP_HEADS * GDP_HH, DIM, 0.04);
            bd.gdp_wo = sb.push_bf16_linear(DIM, GDP_HEADS * 64, 0.04);
            bd.gdp_q_conv = sb.push_bf16_vec((GDP_HEADS * 128 * 4) as usize, 0.05, 0.25);
            bd.gdp_k_conv = sb.push_bf16_vec((GDP_HEADS * GDP_HH * 128 * 4) as usize, 0.05, 0.25);
            bd.gdp_v_conv = sb.push_bf16_vec((GDP_HEADS * GDP_HH * 64 * 4) as usize, 0.05, 0.25);
            bd.gdp_a_log = sb.push_bf16_vec(GDP_HEADS as usize, 0.1, -1.0);
            bd.gdp_dt_bias = sb.push_bf16_vec(GDP_HEADS as usize, 0.1, 0.0);
            bd.gdp_o_norm = sb.push_bf16_vec((GDP_HEADS * 64) as usize, 0.05, 1.0);
        }

        if expert_format == 2 {
            let shared_isign: Vec<u32> = (0..(LAT / 32)).map(|_| sb.next_u32()).collect();
            let mut fitq_experts = Vec::with_capacity(NUM_EXPERTS as usize);
            for _ in 0..NUM_EXPERTS {
                fitq_experts.push(sb.push_fitq_expert(INTER as usize, LAT as usize, &shared_isign));
            }
            bd.fitq_experts = fitq_experts;
        } else {
            let mut experts = Vec::with_capacity(NUM_EXPERTS as usize);
            for _ in 0..NUM_EXPERTS {
                let ex = match expert_format {
                    4 => sb.push_ggml_q8_0_expert(INTER as usize, LAT as usize),
                    3 => sb.push_affine_4bit_g64_expert(INTER as usize, LAT as usize),
                    _ => sb.push_mxfp4_expert(INTER as usize, LAT as usize),
                };
                experts.push(ex);
            }
            bd.experts = experts;
        }
        blocks.push(bd);
    }

    let path =
        std::env::temp_dir().join(format!("oxil_hyprex_e2e_{tag}_{}.bin", std::process::id()));
    let mut f = File::create(&path)?;
    f.write_all(&sb.buf)?;
    f.sync_all()?;

    let init = M5EngineInitDesc {
        shard_paths: vec![path.to_string_lossy().into_owned()],
        dim: DIM,
        hidden_dim: INTER,
        vocab_size: VOCAB,
        n_heads: N_HEADS,
        head_dim: HEAD_DIM,
        num_residuals: NUM_RES,
        gdp_heads: GDP_HEADS,
        gdp_num_householder: GDP_HH,
        dsa_topk: 2048,
        dsa_idx_heads: 4,
        dsa_idx_dim: 128,
        moe_num_experts: NUM_EXPERTS,
        moe_top_k: TOP_K,
        moe_latent_dim: LAT,
        moe_inter_dim: INTER,
        kv_mode: 0,
        has_gdp_lower_bound: true,
        gdp_lower_bound: -20.0,
        moe_bias_on_score: true,
        quantize_trunk_fp8: false,
        norm_eps: 1e-5,
        dsa_ln_eps: 1e-6,
        relu2_clamp: 16.0,
        wide_max_forget: 0.1,
        moe_routed_scale: 3.16,
        tok_embeddings,
        tok_emb_scales: M5TensorRef::default(),
        tok_emb_biases: M5TensorRef::default(),
        tok_emb_bits: 0,
        tok_emb_gs: 64,
        tok_emb_sb_f16: false,
        wide_readout_logit,
        final_norm,
        lm_head,
        blocks,
        mtp: M5MtpDesc::default(),
    };
    Ok((TempShard { path }, init))
}

struct WorkloadOut {
    prefill: Vec<f32>,
    decode: Vec<Vec<f32>>,
    verify: Vec<f32>,
    batch: Vec<f32>,
    batch_mtp: Vec<f32>,
    post_prefill: Vec<f32>,
    batch_mtp_bypass_delta: u64,
}

fn run_workload(
    eng: &Mistral5MetalEngine,
    vocab: usize,
) -> Result<WorkloadOut, Box<dyn std::error::Error>> {
    // 1. Cold prefill T=20 (exercises grouped MoE + PrefillBypass on tiered layers).
    let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 64).collect();
    let mut prefill_logits = vec![0.0f32; vocab];
    let step0 = eng.forward(&prompt, true, false, false, false, &mut prefill_logits)?;
    let mut cur_tok = *step0.argmax_tokens.last().ok_or("missing prefill argmax")?;

    // 2. 10 autoregressive decode steps T=1 (exercises DLFU hits, evictions, multi-slab reads).
    let mut decode_logits = Vec::with_capacity(10);
    for _ in 0..10 {
        let mut lg = vec![0.0f32; vocab];
        let out = eng.forward(&[cur_tok], true, false, false, false, &mut lg)?;
        cur_tok = *out.argmax_tokens.last().ok_or("missing decode argmax")?;
        decode_logits.push(lg);
    }

    // 3. Speculative verify T=4 (`save_spec_snapshots=true`, exercises dedup MoE path).
    let spec_toks = [
        cur_tok,
        (cur_tok + 1) % 64,
        (cur_tok + 5) % 64,
        (cur_tok + 11) % 64,
    ];
    let mut verify_logits = vec![0.0f32; 4 * vocab];
    let _ = eng.forward(&spec_toks, false, true, true, false, &mut verify_logits)?;

    // 4. Continuous batching B=2 across 2 isolated session slots.
    let slot1 = eng.slot_create(128)?;
    eng.slot_bind(slot1)?;
    let prompt2: Vec<u32> = (0..6u32).map(|i| (i * 13 + 5) % 64).collect();
    let mut tmp = vec![0.0f32; vocab];
    let _ = eng.forward(&prompt2, true, false, false, false, &mut tmp)?;
    eng.slot_bind(0)?;
    let mut batch_logits = vec![0.0f32; 2 * vocab];
    let _ = eng.forward_batch(&[0, slot1], &[cur_tok, 17], true, &mut batch_logits)?;

    // 4b. Batched MTP verify B=4, L=4 (`total_T = 16`): MUST be classified as decode (NOT prefill),
    // so zero misses spill to PrefillBypass when arena_slots >= 16!
    let slot2 = eng.slot_create(128)?;
    let slot3 = eng.slot_create(128)?;
    for (sid, seed) in [(slot2, 7u32), (slot3, 19u32)] {
        eng.slot_bind(sid)?;
        let p: Vec<u32> = (0..5u32).map(|i| (i * seed + 3) % 64).collect();
        let _ = eng.forward(&p, true, false, false, false, &mut tmp)?;
    }
    eng.slot_bind(0)?;
    let bypass_before = eng.hyprex_stats()?.prefill_bypass_loads;
    let bmtp_toks: Vec<u32> = (0..16u32).map(|i| (i * 5 + 1) % 64).collect();
    let mut batch_mtp_logits = vec![0.0f32; 16 * vocab];
    let _ = eng.forward_batch_mtp(
        &[0, slot1, slot2, slot3],
        &bmtp_toks,
        4,
        true,
        &mut batch_mtp_logits,
    )?;
    let batch_mtp_bypass_delta = eng
        .hyprex_stats()?
        .prefill_bypass_loads
        .saturating_sub(bypass_before);
    eng.slot_destroy(slot1)?;
    eng.slot_destroy(slot2)?;
    eng.slot_destroy(slot3)?;

    // 5. Post-decode prefill T=20 (verifies PrefillBypass runs cleanly after decode warmed cache).
    let prompt3: Vec<u32> = (0..20u32).map(|i| (i * 11 + 19) % 64).collect();
    let mut post_prefill_logits = vec![0.0f32; vocab];
    let _ = eng.forward(
        &prompt3,
        true,
        false,
        false,
        false,
        &mut post_prefill_logits,
    )?;

    Ok(WorkloadOut {
        prefill: prefill_logits,
        decode: decode_logits,
        verify: verify_logits,
        batch: batch_logits,
        batch_mtp: batch_mtp_logits,
        post_prefill: post_prefill_logits,
        batch_mtp_bypass_delta,
    })
}

fn assert_bit_exact(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}[{i}] non-finite: {x} vs {y}"
        );
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}] diverged: full_ram={x} ({:#010x}) vs hyprex={y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn verify_format_bit_exact(
    tag: &str,
    expert_format: u8,
    force_metal3: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let _lk = ENV_LOCK.lock().map_err(|_| "env lock poisoned")?;
    let (_tmp, init) = build_synthetic_m5(tag, expert_format)?;
    let vocab = init.vocab_size as usize;
    let m3_val = force_metal3.then_some("1");

    // Run A: Full-RAM reference (HYPREX disabled / inactive).
    let ref_out = {
        let _env = EnvGuard::set(&[
            ("OXIL_HYPREX_BUDGET_GB", None),
            ("OXIL_HYPREX_BUDGET_MB", None),
            ("OXIL_HYPREX_PINNED_LAYERS", None),
            ("OXIL_HYPREX_ARENA_SLOTS", None),
            ("OXIL_HYPREX_SLAB_KB", None),
            ("OXIL_NO_HYPREX", None),
            ("OXIL_M5_FORCE_METAL3", m3_val),
        ]);
        let eng = Mistral5MetalEngine::create(&init)?;
        let st = eng.hyprex_stats()?;
        assert!(
            !st.active,
            "{tag}: full-RAM run must have hyprex.active == false"
        );
        if force_metal3 {
            assert!(
                !eng.mem_stats()?.used_metal4,
                "{tag}: expected Metal 3 fallback"
            );
        }
        run_workload(&eng, vocab)?
    };

    // Run B: HYPREX v1 multi-slab (`P=1` pinned, `3` tiered layers = 48 experts, 18 arena slots
    // capped at `256 KiB` slabs -> forces >= 3 distinct MTLBuffer slabs + heavy DLFU eviction +
    // PrefillBypass!).
    let hyprex_out = {
        let _env = EnvGuard::set(&[
            ("OXIL_HYPREX_PINNED_LAYERS", Some("1")),
            ("OXIL_HYPREX_ARENA_SLOTS", Some("18")),
            ("OXIL_HYPREX_SLAB_KB", Some("256")),
            ("OXIL_NO_HYPREX", None),
            ("OXIL_M5_FORCE_METAL3", m3_val),
        ]);
        let eng = Mistral5MetalEngine::create(&init)?;
        let out = run_workload(&eng, vocab)?;
        let st = eng.hyprex_stats()?;
        assert!(st.active, "{tag}: HYPREX must be active");
        assert_eq!(st.pinned_layers, 1, "{tag}: expected 1 pinned MoE layer");
        assert_eq!(st.tiered_layers, 3, "{tag}: expected 3 tiered MoE layers");
        assert_eq!(st.arena_slots, 18, "{tag}: expected 18 arena slots");
        assert!(
            st.hits > 0 && st.misses > 0,
            "{tag}: expected both hits and misses: {st:?}"
        );
        assert!(
            st.prefill_bypass_loads > 0 && st.bypass_bytes > 0,
            "{tag}: expected PrefillBypass activity: {st:?}"
        );
        assert!(st.ssd_read_bytes > 0, "{tag}: expected F_NOCACHE SSD reads");
        assert!(
            st.resident_weight_bytes > 0,
            "{tag}: expected non-zero resident_weight_bytes"
        );
        assert_eq!(
            out.batch_mtp_bypass_delta, 0,
            "{tag}: B=4 L=4 (total_T=16) batch_mtp must run as decode, not PrefillBypass"
        );
        out
    };

    assert_bit_exact(
        &format!("{tag}_cold_prefill_T20"),
        &ref_out.prefill,
        &hyprex_out.prefill,
    );
    for (step, (a, b)) in ref_out
        .decode
        .iter()
        .zip(hyprex_out.decode.iter())
        .enumerate()
    {
        assert_bit_exact(&format!("{tag}_decode_step_{step}"), a, b);
    }
    assert_bit_exact(
        &format!("{tag}_verify_T4"),
        &ref_out.verify,
        &hyprex_out.verify,
    );
    assert_bit_exact(
        &format!("{tag}_batch_B2"),
        &ref_out.batch,
        &hyprex_out.batch,
    );
    assert_bit_exact(
        &format!("{tag}_batch_mtp_B4L4"),
        &ref_out.batch_mtp,
        &hyprex_out.batch_mtp,
    );
    assert_bit_exact(
        &format!("{tag}_post_prefill_T20"),
        &ref_out.post_prefill,
        &hyprex_out.post_prefill,
    );
    Ok(())
}

#[test]
fn hyprex_mxfp4_bit_exact_0ulp_parity_all_paths() -> Result<(), Box<dyn std::error::Error>> {
    verify_format_bit_exact("mxfp4", 0, false)
}

#[test]
fn hyprex_ggml_q8_0_bit_exact_0ulp_parity_all_paths() -> Result<(), Box<dyn std::error::Error>> {
    verify_format_bit_exact("ggml_q8_0", 4, false)
}

#[test]
fn hyprex_affine_4bit_g64_bit_exact_0ulp_parity_all_paths() -> Result<(), Box<dyn std::error::Error>>
{
    verify_format_bit_exact("affine_4bit_g64", 3, false)
}

#[test]
fn hyprex_fitq_oqh_v2_bit_exact_0ulp_parity_all_paths() -> Result<(), Box<dyn std::error::Error>> {
    verify_format_bit_exact("fitq_oqh_v2", 2, false)
}

#[test]
fn hyprex_metal3_fallback_bit_exact_0ulp_parity() -> Result<(), Box<dyn std::error::Error>> {
    verify_format_bit_exact("mxfp4_m3", 0, true)
}

/// Synthetic Mistral 5 Flash 422B (`NemoChonk-Flash-422B-A24B-Preview`) geometry test:
/// - `n_heads = 32` (vs 16 on Nano)
/// - `gdp_heads = 40` (vs 24 on Nano)
/// - `dsa_idx_heads = 8` (vs 4 on Nano), `has_indexer = true`, `use_sparse = true`, `dsa_topk = 8`
///   (`T=20 > topk=8` exercises BOTH `dsa_idx_scores_mma` AND `dsa_idx_scores` with 8 heads!)
/// - `moe_latent_dim = 1536` (> 1024, exercises `r_s[2048]` in `moe_w2_reduce_rmsnorm`)
/// - `moe_bias_on_score = false` (`router_bias_space = "logit"`)
///
/// Verified 0-ULP bit-exact between full-RAM and HYPREX 2-stream async!
#[test]
fn mistral5_flash_422b_geometry_0ulp_parity_with_hyprex() -> Result<(), Box<dyn std::error::Error>>
{
    const DIM: u32 = 512;
    const VOCAB: u32 = 64;
    const NUM_RES: u32 = 3;
    const GDP_HEADS: u32 = 40;
    const GDP_HH: u32 = 3;
    const N_HEADS: u32 = 32;
    const HEAD_DIM: u32 = 256;
    const DSA_IDX_HEADS: u32 = 8;
    const DSA_IDX_DIM: u32 = 128;
    const DSA_TOPK: u32 = 8;
    const NUM_EXPERTS: u32 = 16;
    const TOP_K: u32 = 4;
    const LAT: u32 = 1536;
    const INTER: u32 = 512;

    let _lk = ENV_LOCK.lock().map_err(|_| "env lock poisoned")?;

    let mut sb = ShardBuilder::new(0xF1A5_422B_u64);
    let tok_embeddings = sb.push_bf16_vec((VOCAB * DIM) as usize, 0.2, 0.0);
    let wide_readout_logit = sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0);
    let final_norm = sb.push_bf16_vec(DIM as usize, 0.05, 1.0);
    let lm_head = sb.push_bf16_linear(VOCAB, DIM, 0.05);

    let mut blocks = Vec::with_capacity(4);
    for bi in 0..4u32 {
        let is_dsa = (bi % 2) == 1;
        let mut bd = M5BlockDesc {
            block_idx: bi,
            is_dsa,
            ffn_kind: 2,
            use_sparse: is_dsa,
            has_indexer: is_dsa,
            attn_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_write_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_ret_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            attn_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            ffn_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_write_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_ret_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            ffn_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            shortcut_read_logit: sb.push_bf16_vec(NUM_RES as usize, 0.2, 0.0),
            shortcut_norm: sb.push_bf16_vec(DIM as usize, 0.05, 1.0),
            moe_gate: sb.push_bf16_linear(NUM_EXPERTS, DIM, 0.2),
            moe_router_bias: sb.push_f32_vec(NUM_EXPERTS as usize, 0.15),
            moe_down: sb.push_bf16_linear(LAT, DIM, 0.03),
            moe_up: sb.push_bf16_linear(DIM, LAT, 0.03),
            moe_latent_norm: sb.push_bf16_vec(LAT as usize, 0.05, 1.0),
            shared_w1: sb.push_bf16_linear(INTER, DIM, 0.04),
            shared_w2: sb.push_bf16_linear(DIM, INTER, 0.04),
            expert_format: 0,
            expert_meta: 0,
            ..M5BlockDesc::default()
        };
        if is_dsa {
            bd.dsa_wq = sb.push_bf16_linear(N_HEADS * HEAD_DIM, DIM, 0.03);
            bd.dsa_wk = sb.push_bf16_linear(HEAD_DIM, DIM, 0.03);
            bd.dsa_wv = sb.push_bf16_linear(HEAD_DIM, DIM, 0.03);
            bd.dsa_wo = sb.push_bf16_linear(DIM, N_HEADS * HEAD_DIM, 0.03);
            bd.idx_q_ln_w = sb.push_bf16_vec(DIM as usize, 0.05, 1.0);
            bd.idx_q_ln_b = sb.push_bf16_vec(DIM as usize, 0.02, 0.0);
            bd.idx_k_ln_w = sb.push_bf16_vec(DSA_IDX_DIM as usize, 0.05, 1.0);
            bd.idx_k_ln_b = sb.push_bf16_vec(DSA_IDX_DIM as usize, 0.02, 0.0);
            bd.idx_wq_b = sb.push_bf16_linear(DSA_IDX_HEADS * DSA_IDX_DIM, DIM, 0.04);
            bd.idx_wk = sb.push_bf16_linear(DSA_IDX_DIM, DIM, 0.04);
            bd.idx_w_proj = sb.push_bf16_linear(DSA_IDX_HEADS, DIM, 0.05);
        } else {
            bd.gdp_wq = sb.push_bf16_linear(GDP_HEADS * 128, DIM, 0.03);
            bd.gdp_wk = sb.push_bf16_linear(GDP_HEADS * GDP_HH * 128, DIM, 0.03);
            bd.gdp_wv = sb.push_bf16_linear(GDP_HEADS * GDP_HH * 64, DIM, 0.03);
            bd.gdp_wo_gate = sb.push_bf16_linear(GDP_HEADS * 64, DIM, 0.03);
            bd.gdp_w_decay = sb.push_bf16_linear(GDP_HEADS, DIM, 0.03);
            bd.gdp_w_beta = sb.push_bf16_linear(GDP_HEADS * GDP_HH, DIM, 0.03);
            bd.gdp_wo = sb.push_bf16_linear(DIM, GDP_HEADS * 64, 0.03);
            bd.gdp_q_conv = sb.push_bf16_vec((GDP_HEADS * 128 * 4) as usize, 0.05, 0.25);
            bd.gdp_k_conv = sb.push_bf16_vec((GDP_HEADS * GDP_HH * 128 * 4) as usize, 0.05, 0.25);
            bd.gdp_v_conv = sb.push_bf16_vec((GDP_HEADS * GDP_HH * 64 * 4) as usize, 0.05, 0.25);
            bd.gdp_a_log = sb.push_bf16_vec(GDP_HEADS as usize, 0.1, -1.0);
            bd.gdp_dt_bias = sb.push_bf16_vec(GDP_HEADS as usize, 0.1, 0.0);
            bd.gdp_o_norm = sb.push_bf16_vec((GDP_HEADS * 64) as usize, 0.05, 1.0);
        }
        let mut experts = Vec::with_capacity(NUM_EXPERTS as usize);
        for _ in 0..NUM_EXPERTS {
            experts.push(sb.push_mxfp4_expert(INTER as usize, LAT as usize));
        }
        bd.experts = experts;
        blocks.push(bd);
    }

    let path = std::env::temp_dir().join(format!(
        "oxil_m5_flash_422b_geom_{}.bin",
        std::process::id()
    ));
    let mut f = File::create(&path)?;
    f.write_all(&sb.buf)?;
    f.sync_all()?;
    let _tmp = TempShard { path: path.clone() };

    let init = M5EngineInitDesc {
        shard_paths: vec![path.to_string_lossy().into_owned()],
        dim: DIM,
        hidden_dim: INTER,
        vocab_size: VOCAB,
        n_heads: N_HEADS,
        head_dim: HEAD_DIM,
        num_residuals: NUM_RES,
        gdp_heads: GDP_HEADS,
        gdp_num_householder: GDP_HH,
        dsa_topk: DSA_TOPK,
        dsa_idx_heads: DSA_IDX_HEADS,
        dsa_idx_dim: DSA_IDX_DIM,
        moe_num_experts: NUM_EXPERTS,
        moe_top_k: TOP_K,
        moe_latent_dim: LAT,
        moe_inter_dim: INTER,
        kv_mode: 0,
        has_gdp_lower_bound: true,
        gdp_lower_bound: -20.0,
        moe_bias_on_score: false, // Flash 422B uses router_bias_space = "logit"
        quantize_trunk_fp8: false,
        norm_eps: 1e-5,
        dsa_ln_eps: 1e-6,
        relu2_clamp: 16.0,
        wide_max_forget: 0.1,
        moe_routed_scale: 3.16,
        tok_embeddings,
        tok_emb_scales: M5TensorRef::default(),
        tok_emb_biases: M5TensorRef::default(),
        tok_emb_bits: 0,
        tok_emb_gs: 64,
        tok_emb_sb_f16: false,
        wide_readout_logit,
        final_norm,
        lm_head,
        blocks,
        mtp: M5MtpDesc::default(),
    };

    let vocab = VOCAB as usize;
    let ref_out = {
        let _env = EnvGuard::set(&[
            ("OXIL_HYPREX_BUDGET_GB", None),
            ("OXIL_HYPREX_BUDGET_MB", None),
            ("OXIL_HYPREX_PINNED_LAYERS", None),
            ("OXIL_HYPREX_ARENA_SLOTS", None),
            ("OXIL_HYPREX_SLAB_KB", None),
            ("OXIL_NO_HYPREX", None),
            ("OXIL_M5_FORCE_METAL3", None),
        ]);
        let eng = Mistral5MetalEngine::create(&init)?;
        assert!(!eng.hyprex_stats()?.active);
        run_workload(&eng, vocab)?
    };
    let hyprex_out = {
        let _env = EnvGuard::set(&[
            ("OXIL_HYPREX_PINNED_LAYERS", Some("1")),
            ("OXIL_HYPREX_ARENA_SLOTS", Some("18")),
            ("OXIL_HYPREX_SLAB_KB", Some("4096")),
            ("OXIL_NO_HYPREX", None),
            ("OXIL_M5_FORCE_METAL3", None),
        ]);
        let eng = Mistral5MetalEngine::create(&init)?;
        let out = run_workload(&eng, vocab)?;
        let st = eng.hyprex_stats()?;
        assert!(st.active && st.hits > 0 && st.misses > 0 && st.prefill_bypass_loads > 0);
        out
    };
    assert_bit_exact(
        "flash422b_prefill_T20",
        &ref_out.prefill,
        &hyprex_out.prefill,
    );
    for (step, (a, b)) in ref_out
        .decode
        .iter()
        .zip(hyprex_out.decode.iter())
        .enumerate()
    {
        assert_bit_exact(&format!("flash422b_decode_{step}"), a, b);
    }
    assert_bit_exact("flash422b_verify_T4", &ref_out.verify, &hyprex_out.verify);
    assert_bit_exact("flash422b_batch_B2", &ref_out.batch, &hyprex_out.batch);
    assert_bit_exact(
        "flash422b_batch_mtp_B4L4",
        &ref_out.batch_mtp,
        &hyprex_out.batch_mtp,
    );
    assert_bit_exact(
        "flash422b_post_prefill_T20",
        &ref_out.post_prefill,
        &hyprex_out.post_prefill,
    );
    Ok(())
}
