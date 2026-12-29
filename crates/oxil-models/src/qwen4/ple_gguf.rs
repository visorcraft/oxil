//! Zero-RAM SSD `pread` + LRU cached Per-Layer Embedding (PLE) table reader for `qwen4exp` GGUF v3
//! (`per_layer_token_embd.weight` + optional FP32 `per_layer_token_embd.scale`).

use std::path::Path;
use std::sync::Arc;

use oxil_backend::{MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::gguf::{GgmlType, dequantize_row};
use crate::mmap_file::PreadFile;
use crate::qwen4::gguf_weights::f32_to_bf16_u16;
use crate::row_cache::{QuantizedRowCache, RowCacheKey};

/// Zero-copy NVMe `pread` handle over a GGUF `per_layer_token_embd.weight` table.
pub(super) struct MmapGgufPleTable {
    pread: Arc<PreadFile>,
    base_offset: usize,
    ggml_type: GgmlType,
    num_rows: usize,
    head_dim: usize,
    row_bytes: usize,
    scale: f32,
}

impl MmapGgufPleTable {
    /// Opens a zero-RAM `pread` reader over `per_layer_token_embd.weight` inside a GGUF shard.
    pub(super) fn open(
        shard_path: &Path,
        byte_offset: u64,
        ggml_type: GgmlType,
        num_rows: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<Self, ModelError> {
        let pread = Arc::new(PreadFile::open(shard_path)?);
        let base_offset = usize::try_from(byte_offset).map_err(|_| {
            ModelError::InvalidShape("GGUF PLE table offset overflows usize".into())
        })?;
        let row_bytes = ggml_type.row_bytes(head_dim)?;
        let total_bytes = num_rows
            .checked_mul(row_bytes)
            .and_then(|n| base_offset.checked_add(n))
            .ok_or_else(|| ModelError::InvalidShape("GGUF PLE table byte range overflow".into()))?;
        if total_bytes > pread.len() {
            return Err(ModelError::InvalidShape(format!(
                "GGUF PLE table range [0..{total_bytes}] exceeds shard size {}",
                pread.len()
            )));
        }
        Ok(Self {
            pread,
            base_offset,
            ggml_type,
            num_rows,
            head_dim,
            row_bytes,
            scale,
        })
    }

    #[must_use]
    pub(super) const fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[must_use]
    pub(super) const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Gathers `flat_ids` rows into flat BF16 `Vec<u16>` (`[seq_len, n_heads * head_dim]`).
    pub(super) fn gather_inline_bf16(
        &self,
        flat_ids: &[usize],
        cache: &mut QuantizedRowCache,
        expected_elems: usize,
    ) -> Result<Vec<u16>, ModelError> {
        let total_elems = flat_ids.len().saturating_mul(self.head_dim);
        if total_elems != expected_elems {
            return Err(ModelError::InvalidShape(format!(
                "GGUF PLE gather produced {total_elems} elems, expected {expected_elems}"
            )));
        }
        let mut raw = vec![0u8; self.row_bytes];
        let mut f32_row = vec![0.0f32; self.head_dim];
        let mut out = Vec::with_capacity(total_elems);
        let apply_scale = (self.scale - 1.0).abs() > 1e-7;

        for &row_idx in flat_ids {
            if row_idx >= self.num_rows {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF PLE row {row_idx} out of bounds (num_rows={})",
                    self.num_rows
                )));
            }
            let key = RowCacheKey::new(0, u32::try_from(row_idx).unwrap_or(u32::MAX));
            if let Some(hit) = cache.get(key) {
                dequantize_row(self.ggml_type, hit, &mut f32_row)?;
            } else {
                let off = self.base_offset + row_idx * self.row_bytes;
                self.pread.read_exact_at(off, &mut raw)?;
                let _ = cache.insert_parts(key, &raw, &[], &[]);
                dequantize_row(self.ggml_type, &raw, &mut f32_row)?;
            }
            if apply_scale {
                for &v in &f32_row {
                    out.push(f32_to_bf16_u16(v * self.scale));
                }
            } else {
                for &v in &f32_row {
                    out.push(f32_to_bf16_u16(v));
                }
            }
        }
        Ok(out)
    }

    /// Gathers `flat_ids` rows into a shaped BF16 MLX tensor `[1, seq_len, ple_embed_dim]`.
    pub(super) fn gather_tensor(
        &self,
        backend: &MlxBackend,
        flat_ids: &[usize],
        cache: &mut QuantizedRowCache,
        seq_len: usize,
        ple_embed_dim: usize,
    ) -> Result<Tensor, ModelError> {
        let bf16 = self.gather_inline_bf16(flat_ids, cache, seq_len * ple_embed_dim)?;
        let mut bytes = Vec::with_capacity(bf16.len() * 2);
        for u in bf16 {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        Ok(backend.tensor_from_raw_bytes(
            &bytes,
            &TensorShape::new(vec![1, seq_len, ple_embed_dim]),
            RawDType::Bf16,
        )?)
    }
}
