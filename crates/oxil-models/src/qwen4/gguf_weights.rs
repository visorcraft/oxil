//! Zero-copy `mmap` GGML weight descriptors (`Linear`, `SwitchLinear`, `Embedding`) for `Qwen4` GGUF v3.
//!
//! Direct Metal 3/4 reads directly from the zero-copy `MTLBuffer` (`GgufMetalShard`, `kind = 6`).
//! The `forward()` methods additionally provide a bit-exact `MlxBackend` fallback used by
//! `MtpDraftModel` and `OXIL_NO_DIRECT_QWEN4=1` oracle verification without duplicating bulk weights.

use std::path::PathBuf;
use std::sync::Arc;

use oxil_backend::oxil_metal::ffi_q4_ggml::{GgufMetalShard, gguf_eval_linear_bf16};
use oxil_backend::{MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::gguf::{GgmlType, dequantize_row};
use crate::mmap_file::PreadFile;

#[inline]
pub(crate) fn f32_to_bf16_u16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

#[inline]
fn f32_slice_to_bf16(vals: &[f32]) -> Vec<u16> {
    vals.iter().copied().map(f32_to_bf16_u16).collect()
}

fn bf16_u16_to_tensor(
    backend: &MlxBackend,
    vals: &[u16],
    shape: &[usize],
) -> Result<Tensor, ModelError> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &u in vals {
        bytes.extend_from_slice(&u.to_le_bytes());
    }
    Ok(backend.tensor_from_raw_bytes(&bytes, &TensorShape::new(shape.to_vec()), RawDType::Bf16)?)
}

/// Optional second GGML tensor paired row-wise with the primary tensor (e.g. `ffn_up_shexp` or `ffn_up_exps`).
#[derive(Clone)]
pub struct GgmlSecondary {
    /// Zero-copy GPU shard mapping.
    pub shard: Arc<GgufMetalShard>,
    /// File path for CPU `pread` row fallback.
    pub path: PathBuf,
    /// Absolute byte offset inside the shard.
    pub offset: u64,
    /// GGML quantization/storage type.
    pub ggml_type: GgmlType,
}

/// Zero-copy 2D GGML linear projection (`[out_features, in_features]`), optionally pairing a
/// second half-height matrix (`[out_features/2, in_features]`) for fused `shared_gate_up`.
#[derive(Clone)]
pub struct GgmlLinear {
    /// Zero-copy GPU shard mapping for the primary weight matrix.
    pub shard: Arc<GgufMetalShard>,
    /// File path for CPU `pread` fallback.
    pub path: PathBuf,
    /// Absolute byte offset inside the shard.
    pub offset: u64,
    /// GGML quantization/storage type of the primary matrix.
    pub ggml_type: GgmlType,
    /// Total output rows (`N`; when `secondary.is_some()`, equals `2 * primary_rows`).
    pub out_features: usize,
    /// Input columns (`K`).
    pub in_features: usize,
    /// Optional second `[out_features/2, in_features]` matrix concatenated along rows.
    pub secondary: Option<GgmlSecondary>,
}

impl GgmlLinear {
    /// Runs `Y = X @ W^T` on GPU via `oxil_metal_gguf_eval_linear_bf16` (for `MlxBackend` / MTP).
    pub fn forward(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        let shape = x.shape();
        if shape.is_empty() {
            return Err(ModelError::InvalidShape(
                "GgmlLinear input has rank 0".into(),
            ));
        }
        let k = *shape.last().unwrap_or(&0);
        if k != self.in_features {
            return Err(ModelError::InvalidShape(format!(
                "GgmlLinear input width {k} != {}",
                self.in_features
            )));
        }
        let m: usize = shape[..shape.len() - 1].iter().product();
        let x_f32 = backend.cast_f32(x)?.to_vec_f32()?;
        let x_bf16 = f32_slice_to_bf16(&x_f32);
        let mut out_shape = shape[..shape.len() - 1].to_vec();
        out_shape.push(self.out_features);
        let m_u32 = u32::try_from(m)
            .map_err(|_| ModelError::InvalidShape("GgmlLinear M overflows u32".into()))?;
        let k_u32 = u32::try_from(k)
            .map_err(|_| ModelError::InvalidShape("GgmlLinear K overflows u32".into()))?;

        if let Some(ref sec) = self.secondary {
            let half = self.out_features / 2;
            let h_u32 = u32::try_from(half)
                .map_err(|_| ModelError::InvalidShape("GgmlLinear half N overflows u32".into()))?;
            let mut y_g = vec![0u16; m * half];
            let mut y_u = vec![0u16; m * half];
            gguf_eval_linear_bf16(
                self.shard.mtl_buf(),
                self.offset,
                self.ggml_type.as_u32(),
                m_u32,
                h_u32,
                k_u32,
                &x_bf16,
                &mut y_g,
            )?;
            gguf_eval_linear_bf16(
                sec.shard.mtl_buf(),
                sec.offset,
                sec.ggml_type.as_u32(),
                m_u32,
                h_u32,
                k_u32,
                &x_bf16,
                &mut y_u,
            )?;
            let mut merged = Vec::with_capacity(m * self.out_features);
            for t in 0..m {
                merged.extend_from_slice(&y_g[t * half..(t + 1) * half]);
                merged.extend_from_slice(&y_u[t * half..(t + 1) * half]);
            }
            return bf16_u16_to_tensor(backend, &merged, &out_shape);
        }

        let n_u32 = u32::try_from(self.out_features)
            .map_err(|_| ModelError::InvalidShape("GgmlLinear N overflows u32".into()))?;
        let mut y = vec![0u16; m * self.out_features];
        gguf_eval_linear_bf16(
            self.shard.mtl_buf(),
            self.offset,
            self.ggml_type.as_u32(),
            m_u32,
            n_u32,
            k_u32,
            &x_bf16,
            &mut y,
        )?;
        bf16_u16_to_tensor(backend, &y, &out_shape)
    }
}

/// Zero-copy 3D stacked MoE expert tensor (`[num_experts, out_features, in_features]`), supporting
/// both fused `ffn_gate_up_exps` (`secondary == None`) and separate `ffn_gate_exps` + `ffn_up_exps`.
#[derive(Clone)]
pub struct GgmlSwitchLinear {
    /// Zero-copy GPU shard mapping.
    pub shard: Arc<GgufMetalShard>,
    /// File path for CPU `pread` fallback.
    pub path: PathBuf,
    /// Absolute byte offset inside the shard.
    pub offset: u64,
    /// GGML quantization/storage type.
    pub ggml_type: GgmlType,
    /// Number of routed experts (`E`).
    pub num_experts: usize,
    /// Logical output rows per expert (`2 * NI` for `gate_up`, `H` for `down`).
    pub out_features: usize,
    /// Input columns per expert (`H` for `gate_up`, `NI` for `down`).
    pub in_features: usize,
    /// Optional separate `ffn_up_exps` (`[E, out_features/2, in_features]`).
    pub secondary: Option<GgmlSecondary>,
}

impl GgmlSwitchLinear {
    /// Executes selected routed experts on GPU (`MlxBackend` / MTP / oracle fallback).
    pub fn forward(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
        rhs_indices: &Tensor,
    ) -> Result<Tensor, ModelError> {
        let x_shape = x.shape();
        let idx_shape = rhs_indices.shape();
        let k = *x_shape.last().unwrap_or(&0);
        if k != self.in_features {
            return Err(ModelError::InvalidShape(format!(
                "GgmlSwitchLinear input width {k} != {}",
                self.in_features
            )));
        }
        let x_f32 = backend.cast_f32(x)?.to_vec_f32()?;
        let x_bf16 = f32_slice_to_bf16(&x_f32);
        let idx_raw = rhs_indices.to_vec_i64()?;

        // Support both `[B, L, K, 1, D]` (`sorted_indices = false`) and `[N, 1, 1, D]` (`sorted_indices = true`).
        let n_routes = idx_raw.len();
        let x_vecs = x_bf16.len() / k;
        let mut out_bf16 = vec![0u16; n_routes * self.out_features];
        let k_u32 = u32::try_from(k)
            .map_err(|_| ModelError::InvalidShape("GgmlSwitchLinear K overflows u32".into()))?;
        let rb_primary = self.ggml_type.row_bytes(k)?;

        if let Some(ref sec) = self.secondary {
            let half = self.out_features / 2;
            let h_u32 = u32::try_from(half).map_err(|_| {
                ModelError::InvalidShape("GgmlSwitchLinear half N overflows u32".into())
            })?;
            let rb_sec = sec.ggml_type.row_bytes(k)?;
            let exp_bytes_g = u64::try_from(half * rb_primary).unwrap_or(0);
            let exp_bytes_u = u64::try_from(half * rb_sec).unwrap_or(0);
            let mut yg = vec![0u16; half];
            let mut yu = vec![0u16; half];
            for (slot, &eid_i64) in idx_raw.iter().enumerate() {
                let eid = usize::try_from(eid_i64).map_err(|_| {
                    ModelError::InvalidShape(format!("negative expert id {eid_i64}"))
                })?;
                if eid >= self.num_experts {
                    return Err(ModelError::InvalidShape(format!(
                        "expert id {eid} >= {}",
                        self.num_experts
                    )));
                }
                let x_idx = if x_vecs == n_routes {
                    slot
                } else {
                    let per_tok = (n_routes / x_vecs.max(1)).max(1);
                    slot / per_tok
                };
                let xr = &x_bf16[x_idx * k..(x_idx + 1) * k];
                gguf_eval_linear_bf16(
                    self.shard.mtl_buf(),
                    self.offset + (eid as u64) * exp_bytes_g,
                    self.ggml_type.as_u32(),
                    1,
                    h_u32,
                    k_u32,
                    xr,
                    &mut yg,
                )?;
                gguf_eval_linear_bf16(
                    sec.shard.mtl_buf(),
                    sec.offset + (eid as u64) * exp_bytes_u,
                    sec.ggml_type.as_u32(),
                    1,
                    h_u32,
                    k_u32,
                    xr,
                    &mut yu,
                )?;
                let dst = &mut out_bf16[slot * self.out_features..(slot + 1) * self.out_features];
                dst[..half].copy_from_slice(&yg);
                dst[half..].copy_from_slice(&yu);
            }
        } else {
            let n_u32 = u32::try_from(self.out_features)
                .map_err(|_| ModelError::InvalidShape("GgmlSwitchLinear N overflows u32".into()))?;
            let exp_bytes = u64::try_from(self.out_features * rb_primary).unwrap_or(0);
            for (slot, &eid_i64) in idx_raw.iter().enumerate() {
                let eid = usize::try_from(eid_i64).map_err(|_| {
                    ModelError::InvalidShape(format!("negative expert id {eid_i64}"))
                })?;
                if eid >= self.num_experts {
                    return Err(ModelError::InvalidShape(format!(
                        "expert id {eid} >= {}",
                        self.num_experts
                    )));
                }
                let x_idx = if x_vecs == n_routes {
                    slot
                } else {
                    let per_tok = (n_routes / x_vecs.max(1)).max(1);
                    slot / per_tok
                };
                let xr = &x_bf16[x_idx * k..(x_idx + 1) * k];
                gguf_eval_linear_bf16(
                    self.shard.mtl_buf(),
                    self.offset + (eid as u64) * exp_bytes,
                    self.ggml_type.as_u32(),
                    1,
                    n_u32,
                    k_u32,
                    xr,
                    &mut out_bf16[slot * self.out_features..(slot + 1) * self.out_features],
                )?;
            }
        }

        let mut out_shape = idx_shape.clone();
        out_shape.push(1);
        out_shape.push(self.out_features);
        bf16_u16_to_tensor(backend, &out_bf16, &out_shape)
    }
}

/// Zero-copy GGML embedding lookup table (`token_embd.weight`) backed by `GgufMetalShard` + `PreadFile`.
#[derive(Clone)]
pub struct GgmlEmbedding {
    /// Zero-copy GPU shard mapping for Direct Metal `oxil_q4_ggml_embed`.
    pub shard: Arc<GgufMetalShard>,
    /// Lock-free `pread` handle for CPU/MLX row gather fallback (`MtpDraftModel` / oracle).
    pub pread: Arc<PreadFile>,
    /// Absolute byte offset of row 0 inside the shard.
    pub offset: u64,
    /// GGML quantization/storage type.
    pub ggml_type: GgmlType,
    /// Vocabulary row count.
    pub rows: usize,
    /// Embedding dimension (`hidden_size`).
    pub cols: usize,
}

impl GgmlEmbedding {
    /// Gathers and dequantizes `indices` into a BF16 MLX tensor (for `MtpDraftModel` / fallback).
    pub fn forward(&self, backend: &MlxBackend, indices: &Tensor) -> Result<Tensor, ModelError> {
        let idx_shape = indices.shape();
        let ids = indices.to_vec_i64()?;
        let row_bytes = self.ggml_type.row_bytes(self.cols)?;
        let mut raw = vec![0u8; row_bytes];
        let mut f32_row = vec![0.0f32; self.cols];
        let mut bf16_all = Vec::with_capacity(ids.len() * self.cols);
        let base_off = usize::try_from(self.offset)
            .map_err(|_| ModelError::InvalidShape("GGUF embed offset overflows usize".into()))?;
        for &id_i64 in &ids {
            let row = usize::try_from(id_i64)
                .map_err(|_| ModelError::InvalidShape(format!("negative embed row {id_i64}")))?;
            if row >= self.rows {
                return Err(ModelError::InvalidShape(format!(
                    "embed row {row} >= {}",
                    self.rows
                )));
            }
            let off = base_off
                .checked_add(row.saturating_mul(row_bytes))
                .ok_or_else(|| {
                    ModelError::InvalidShape("GGUF embed byte offset overflow".into())
                })?;
            self.pread.read_exact_at(off, &mut raw)?;
            dequantize_row(self.ggml_type, &raw, &mut f32_row)?;
            for &v in &f32_row {
                bf16_all.push(f32_to_bf16_u16(v));
            }
        }
        let mut out_shape = idx_shape;
        out_shape.push(self.cols);
        bf16_u16_to_tensor(backend, &bf16_all, &out_shape)
    }

    /// Gathers a single row `[1, cols]` in BF16.
    pub fn forward_single(&self, backend: &MlxBackend, row_idx: i32) -> Result<Tensor, ModelError> {
        let idx = backend.tensor_from_i32(&[row_idx], &TensorShape::new(vec![1]))?;
        self.forward(backend, &idx)
    }
}
