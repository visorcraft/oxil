//! Pure-Rust MLX affine dequantize / LoRA delta fold / requantize and dense BF16/F16/F32 fold.
//!
//! Handles both asymmetric (`weight` + `scales` + `biases`) and symmetric (`weight` + `scales`,
//! synthesizing biases on merge) MLX affine layouts across `2/3/4/5/6/8-bit` and group sizes
//! `32/64/128`, plus unquantized `BF16`/`F16`/`F32` weights (`lm_head`, dense projections).

use oxil_backend::RawDType;

use crate::ModelError;
use crate::cpu_affine::{f16_bits_to_f32, f32_to_bf16_rne, f32_to_f16_rne};

/// Raw tensor bytes + dtype/shape ready to write into an output safetensors shard.
#[derive(Debug, Clone)]
pub(crate) struct OwnedTensor {
    pub dtype_name: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Decodes a 2D dense tensor (`BF16`/`F16`/`F32`) into row-major `Vec<f32>`.
pub(crate) fn decode_dense_f32(
    bytes: &[u8],
    dtype: RawDType,
    shape: &[usize],
) -> Result<Vec<f32>, ModelError> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    match dtype {
        RawDType::F32 => {
            if bytes.len() != n * 4 {
                return Err(ModelError::InvalidShape("F32 tensor byte mismatch".into()));
            }
            for &chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
        }
        RawDType::Bf16 => {
            if bytes.len() != n * 2 {
                return Err(ModelError::InvalidShape("BF16 tensor byte mismatch".into()));
            }
            for &chunk in bytes.as_chunks::<2>().0 {
                let u = u16::from_le_bytes(chunk);
                out.push(f32::from_bits(u32::from(u) << 16));
            }
        }
        RawDType::F16 => {
            if bytes.len() != n * 2 {
                return Err(ModelError::InvalidShape("F16 tensor byte mismatch".into()));
            }
            for &chunk in bytes.as_chunks::<2>().0 {
                let u = u16::from_le_bytes(chunk);
                out.push(f16_bits_to_f32(u));
            }
        }
        other => {
            return Err(ModelError::UnsupportedFormat(format!(
                "unsupported LoRA/dense tensor dtype {other:?}"
            )));
        }
    }
    Ok(out)
}

/// Normalizes `(A, B)` adapter matrices into canonical `(A: [r, in_dim], B: [out_dim, r])`
/// regardless of whether the adapter uses PEFT (`[r, in], [out, r]`) or MLX (`[in, r], [r, out]`).
pub(crate) fn normalize_lora_ab(
    a_raw: &[f32],
    a_shape: &[usize],
    b_raw: &[f32],
    b_shape: &[usize],
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, usize), ModelError> {
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(ModelError::InvalidShape(format!(
            "LoRA A/B must be 2D, got A={a_shape:?} B={b_shape:?}"
        )));
    }
    // Try PEFT orientation first: A=[r, in], B=[out, r]
    if a_shape[1] == in_dim && b_shape[0] == out_dim && a_shape[0] == b_shape[1] {
        return Ok((a_raw.to_vec(), b_raw.to_vec(), a_shape[0]));
    }
    // Try MLX orientation: A=[in, r], B=[r, out]
    if a_shape[0] == in_dim && b_shape[1] == out_dim && a_shape[1] == b_shape[0] {
        let r = a_shape[1];
        let mut a_t = vec![0.0f32; r * in_dim];
        for i in 0..in_dim {
            for k in 0..r {
                a_t[k * in_dim + i] = a_raw[i * r + k];
            }
        }
        let mut b_t = vec![0.0f32; out_dim * r];
        for k in 0..r {
            for o in 0..out_dim {
                b_t[o * r + k] = b_raw[k * out_dim + o];
            }
        }
        return Ok((a_t, b_t, r));
    }
    Err(ModelError::InvalidShape(format!(
        "LoRA A={a_shape:?} B={b_shape:?} incompatible with base weight [{out_dim}, {in_dim}]"
    )))
}

#[inline]
fn load_sb_f32(bytes: &[u8], idx: usize, dt: RawDType) -> f32 {
    let raw = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
    match dt {
        RawDType::Bf16 => f32::from_bits(u32::from(raw) << 16),
        RawDType::F16 => f16_bits_to_f32(raw),
        _ => 0.0,
    }
}

#[inline]
fn store_sb_u16(v: f32, dt: RawDType) -> (u16, f32) {
    if dt == RawDType::F16 {
        let h = f32_to_f16_rne(v);
        (h, f16_bits_to_f32(h))
    } else {
        let b = f32_to_bf16_rne(v);
        (b, f32::from_bits(u32::from(b) << 16))
    }
}

/// Folds `W += eff_scale * (B @ A)` into an unquantized 2D weight (`BF16`/`F16`/`F32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_dense_2d(
    base_bytes: &[u8],
    dtype: RawDType,
    dtype_name: &str,
    out_dim: usize,
    in_dim: usize,
    a_r_in: &[f32],
    b_out_r: &[f32],
    rank: usize,
    eff_scale: f32,
) -> Result<OwnedTensor, ModelError> {
    let mut w = decode_dense_f32(base_bytes, dtype, &[out_dim, in_dim])?;
    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let rows_per = out_dim.div_ceil(n_threads);
    std::thread::scope(|scope| {
        for (t_idx, chunk) in w.chunks_mut(rows_per * in_dim).enumerate() {
            let r0 = t_idx * rows_per;
            scope.spawn(move || {
                for (local_r, row) in chunk.chunks_exact_mut(in_dim).enumerate() {
                    let b_row = &b_out_r[(r0 + local_r) * rank..(r0 + local_r + 1) * rank];
                    for (k, &bv) in b_row.iter().enumerate() {
                        let coeff = bv * eff_scale;
                        if coeff == 0.0 {
                            continue;
                        }
                        let a_row = &a_r_in[k * in_dim..(k + 1) * in_dim];
                        for (dst, &av) in row.iter_mut().zip(a_row.iter()) {
                            *dst = coeff.mul_add(av, *dst);
                        }
                    }
                }
            });
        }
    });

    let elem_bytes = match dtype {
        RawDType::F32 => 4,
        RawDType::Bf16 | RawDType::F16 => 2,
        _ => return Err(ModelError::UnsupportedFormat(format!("dtype {dtype:?}"))),
    };
    let mut out = Vec::with_capacity(w.len() * elem_bytes);
    match dtype {
        RawDType::F32 => {
            for v in w {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        RawDType::Bf16 => {
            for v in w {
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
        RawDType::F16 => {
            for v in w {
                out.extend_from_slice(&f32_to_f16_rne(v).to_le_bytes());
            }
        }
        _ => {}
    }
    Ok(OwnedTensor {
        dtype_name: dtype_name.to_owned(),
        shape: vec![out_dim, in_dim],
        bytes: out,
    })
}

/// Parameters for folding a LoRA delta into an MLX affine quantized 2D weight matrix.
pub(crate) struct AffineMergeInput<'a> {
    pub w_bytes: &'a [u8],
    pub w_shape: &'a [usize],
    pub s_bytes: &'a [u8],
    pub s_dt: RawDType,
    pub s_dtype_name: &'a str,
    pub b_bytes: Option<&'a [u8]>,
    pub b_dt: Option<RawDType>,
    pub bits: usize,
    pub group_size: usize,
    pub a_r_in: &'a [f32],
    pub b_out_r: &'a [f32],
    pub rank: usize,
    pub eff_scale: f32,
}

/// Output `(weight, scales, biases)` tensors produced by [`merge_affine_2d`].
pub(crate) struct AffineMergeOutput {
    pub weight: OwnedTensor,
    pub scales: OwnedTensor,
    pub biases: OwnedTensor,
}

/// Dequantizes an MLX affine 2D weight matrix (`2/3/4/5/6/8-bit`, symmetric or asymmetric),
/// folds `eff_scale * (B @ A)` in FP32, and requantizes to MLX affine `(weight, scales, biases)`
/// in parallel across rows.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]
pub(crate) fn merge_affine_2d(inp: &AffineMergeInput<'_>) -> Result<AffineMergeOutput, ModelError> {
    if inp.w_shape.len() != 2 || !matches!(inp.bits, 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(ModelError::InvalidShape(format!(
            "unsupported affine merge shape {:?} bits={}",
            inp.w_shape, inp.bits
        )));
    }
    let out_dim = inp.w_shape[0];
    let packed_u32_cols = inp.w_shape[1];
    let w_row_bytes = packed_u32_cols * 4;
    let in_dim = (w_row_bytes * 8) / inp.bits;
    let gs = inp.group_size;
    if gs == 0 || !in_dim.is_multiple_of(gs) {
        return Err(ModelError::InvalidShape(format!(
            "in_dim={in_dim} not divisible by group_size={gs}"
        )));
    }
    let n_groups = in_dim / gs;
    let sb_row_bytes = n_groups * 2;
    if inp.w_bytes.len() != out_dim * w_row_bytes || inp.s_bytes.len() != out_dim * sb_row_bytes {
        return Err(ModelError::InvalidShape(
            "affine weight/scales byte length mismatch".into(),
        ));
    }

    let mut out_w = vec![0u8; out_dim * w_row_bytes];
    let mut out_s = vec![0u8; out_dim * sb_row_bytes];
    let mut out_b = vec![0u8; out_dim * sb_row_bytes];

    let bits = inp.bits;
    let mask = (1u32 << bits) - 1;
    let n_bins = mask as f32;
    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let rows_per = out_dim.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_chunks = out_w.chunks_mut(rows_per * w_row_bytes);
        let mut s_chunks = out_s.chunks_mut(rows_per * sb_row_bytes);
        let mut b_chunks = out_b.chunks_mut(rows_per * sb_row_bytes);
        for t_idx in 0..n_threads {
            let (Some(wc), Some(sc), Some(bc)) =
                (w_chunks.next(), s_chunks.next(), b_chunks.next())
            else {
                break;
            };
            let r0 = t_idx * rows_per;
            scope.spawn(move || {
                let mut row_f32 = vec![0.0f32; in_dim];
                let n_local = wc.len() / w_row_bytes;
                for lr in 0..n_local {
                    let r = r0 + lr;
                    let wr_in = &inp.w_bytes[r * w_row_bytes..(r + 1) * w_row_bytes];
                    let sr_in = &inp.s_bytes[r * sb_row_bytes..(r + 1) * sb_row_bytes];
                    let br_in = inp
                        .b_bytes
                        .map(|bb| &bb[r * sb_row_bytes..(r + 1) * sb_row_bytes]);

                    // 1. Dequantize row to FP32 (handles both asymmetric & symmetric bases).
                    for g in 0..n_groups {
                        let scale = load_sb_f32(sr_in, g, inp.s_dt);
                        let bias = match (br_in, inp.b_dt) {
                            (Some(bb), Some(dt)) => load_sb_f32(bb, g, dt),
                            _ => 0.0,
                        };
                        for j in 0..gs {
                            let col = g * gs + j;
                            let bit_pos = col * bits;
                            let bp = bit_pos >> 3;
                            let sh = bit_pos & 7;
                            let mut raw = u32::from(wr_in[bp]);
                            if sh + bits > 8 {
                                raw |= u32::from(wr_in[bp + 1]) << 8;
                            }
                            let q = ((raw >> sh) & mask) as f32;
                            row_f32[col] = q.mul_add(scale, bias);
                        }
                    }

                    // 2. Fold eff_scale * (B[r, :] @ A[:, :]) in FP32.
                    let b_row = &inp.b_out_r[r * inp.rank..(r + 1) * inp.rank];
                    for (k, &bv) in b_row.iter().enumerate() {
                        let coeff = bv * inp.eff_scale;
                        if coeff == 0.0 {
                            continue;
                        }
                        let a_row = &inp.a_r_in[k * in_dim..(k + 1) * in_dim];
                        for (dst, &av) in row_f32.iter_mut().zip(a_row.iter()) {
                            *dst = coeff.mul_add(av, *dst);
                        }
                    }

                    // 3. Requantize per group to MLX affine (u32-packed little-endian).
                    let wr_out = &mut wc[lr * w_row_bytes..(lr + 1) * w_row_bytes];
                    let sr_out = &mut sc[lr * sb_row_bytes..(lr + 1) * sb_row_bytes];
                    let br_out = &mut bc[lr * sb_row_bytes..(lr + 1) * sb_row_bytes];
                    for g in 0..n_groups {
                        let slice = &row_f32[g * gs..(g + 1) * gs];
                        let mut lo = f32::INFINITY;
                        let mut hi = f32::NEG_INFINITY;
                        for &v in slice {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                        let raw_scale = if hi > lo { (hi - lo) / n_bins } else { 1.0 };
                        let (s_bits, s_q) = store_sb_u16(raw_scale, inp.s_dt);
                        let (b_bits, b_q) = store_sb_u16(lo, inp.s_dt);
                        sr_out[g * 2..g * 2 + 2].copy_from_slice(&s_bits.to_le_bytes());
                        br_out[g * 2..g * 2 + 2].copy_from_slice(&b_bits.to_le_bytes());
                        let inv_s = if s_q > 0.0 { 1.0 / s_q } else { 0.0 };
                        for (j, &v) in slice.iter().enumerate() {
                            let q = (((v - b_q) * inv_s).round().clamp(0.0, n_bins)) as u32;
                            let col = g * gs + j;
                            let bit_pos = col * bits;
                            let bp = bit_pos >> 3;
                            let sh = bit_pos & 7;
                            wr_out[bp] |= ((q << sh) & 0xFF) as u8;
                            if sh + bits > 8 {
                                wr_out[bp + 1] |= ((q >> (8 - sh)) & 0xFF) as u8;
                            }
                        }
                    }
                }
            });
        }
    });

    Ok(AffineMergeOutput {
        weight: OwnedTensor {
            dtype_name: "U32".to_owned(),
            shape: vec![out_dim, packed_u32_cols],
            bytes: out_w,
        },
        scales: OwnedTensor {
            dtype_name: inp.s_dtype_name.to_owned(),
            shape: vec![out_dim, n_groups],
            bytes: out_s,
        },
        biases: OwnedTensor {
            dtype_name: inp.s_dtype_name.to_owned(),
            shape: vec![out_dim, n_groups],
            bytes: out_b,
        },
    })
}
