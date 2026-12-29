//! Embedding table weight representations (dense, MLX quantized, FITQ `int8row`, and `packedrow`).

use std::fs;
use std::path::Path;

use oxil_backend::{MlxBackend, QuantArgs, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{QuantizationMap, QuantizationSpec};
use crate::fitq::{OqhConfig, TrellisCode};

/// Embedding table supporting dense, MLX affine quantized, and FITQ `int8row` / `packedrow` tables.
pub enum EmbeddingWeights {
    /// Unquantized embedding matrix `[vocab, dims]`.
    Dense(Tensor),
    /// Quantized embedding matrix dequantized row-wise on lookup.
    Quantized {
        /// Packed quantized rows.
        weight: Tensor,
        /// Per-group scales.
        scales: Tensor,
        /// Optional affine biases.
        biases: Option<Tensor>,
        /// Bit-width per element.
        bits: i32,
        /// Quantization group size.
        group_size: i32,
        /// Quantization mode string.
        mode: String,
    },
    /// FITQ `int8row` lookup table (`rscale[r] * (u8[r, c] - 128)`, §5.3).
    Int8Row {
        /// `U8` `[rows, cols]` table entries.
        q: Tensor,
        /// `F32` `[rows]` per-row scales.
        rscale: Tensor,
    },
    /// FITQ `packedrow` trellis lookup table (§5.6).
    PackedRow {
        /// FITQ trellis code type (`t2`..`t6`).
        code: TrellisCode,
        /// Number of rows.
        rows: usize,
        /// Embedding width (`cols % 32 == 0`).
        cols: usize,
        /// `U32` `[rows, row_words(cols, code)]` trellis stream words.
        words: Tensor,
        /// `F32` `[rows]` effective per-row scales (`scale * unit`).
        rscale: Tensor,
    },
    /// Zero-copy `mmap` GGML embedding table (`token_embd.weight` in `qwen4exp` GGUF v3).
    Ggml(Box<crate::qwen4::gguf_weights::GgmlEmbedding>),
}

impl EmbeddingWeights {
    /// Number of rows stored in this embedding table.
    #[must_use]
    pub fn row_count(&self) -> usize {
        match self {
            Self::Dense(w) | Self::Quantized { weight: w, .. } => {
                w.shape().first().copied().unwrap_or(0)
            }
            Self::Int8Row { q, .. } => q.shape().first().copied().unwrap_or(0),
            Self::PackedRow { rows, .. } => *rows,
            Self::Ggml(g) => g.rows,
        }
    }

    /// Looks up rows specified by integer `indices`.
    pub fn forward(&self, backend: &MlxBackend, indices: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => Ok(backend.take_axis(w, indices, 0)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => Ok(backend.quantized_embedding(
                indices,
                weight,
                scales,
                biases.as_ref(),
                QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                },
            )?),
            Self::Int8Row { q, rscale } => Ok(backend.fitq_decode_int8row(q, rscale, indices)?),
            Self::PackedRow {
                code,
                cols,
                words,
                rscale,
                ..
            } => {
                Ok(backend.fitq_decode_packedrow(words, rscale, indices, *cols, code.code_id())?)
            }
            Self::Ggml(g) => g.forward(backend, indices),
        }
    }

    /// Looks up a single row via zero-copy `mx::slice` + `dequantize`, avoiding MLX's 50 MB
    /// command-buffer flush on large embedding tables during 1-token decode.
    pub fn forward_single(&self, backend: &MlxBackend, row_idx: i32) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => {
                let cols = i32::try_from(w.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("embedding dim overflows i32".into()))?;
                Ok(backend.slice(w, &[row_idx, 0], &[row_idx + 1, cols])?)
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => {
                let args = QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                };
                Ok(backend.quantized_embedding_single_row(
                    row_idx,
                    weight,
                    scales,
                    biases.as_ref(),
                    args,
                )?)
            }
            Self::Int8Row { q, rscale } => {
                let cols = i32::try_from(q.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("int8row cols overflow i32".into()))?;
                let q_row = backend.slice(q, &[row_idx, 0], &[row_idx + 1, cols])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                let zero = backend.tensor_from_i32(&[0], &TensorShape::new(vec![1]))?;
                Ok(backend.fitq_decode_int8row(&q_row, &rs_row, &zero)?)
            }
            Self::PackedRow {
                code,
                cols,
                words,
                rscale,
                ..
            } => {
                let row_w = i32::try_from(words.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("packedrow words overflow i32".into()))?;
                let w_row = backend.slice(words, &[row_idx, 0], &[row_idx + 1, row_w])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                let zero = backend.tensor_from_i32(&[0], &TensorShape::new(vec![1]))?;
                Ok(backend.fitq_decode_packedrow(&w_row, &rs_row, &zero, *cols, code.code_id())?)
            }
            Self::Ggml(g) => g.forward_single(backend, row_idx),
        }
    }

    /// Slices one quantized row `(w_row, s_row, b_row, group_size, bits, mode)` without
    /// dequantizing so multi-shard PLE lookups can batch all 16 rows into one `dequantize`.
    #[allow(clippy::type_complexity)]
    pub fn slice_quantized_row(
        &self,
        backend: &MlxBackend,
        row_idx: i32,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>, i32, i32, &str)>, ModelError> {
        let Self::Quantized {
            weight,
            scales,
            biases,
            bits,
            group_size,
            mode,
        } = self
        else {
            return Ok(None);
        };
        let wc = i32::try_from(weight.shape().get(1).copied().unwrap_or(0))
            .map_err(|_| ModelError::InvalidShape("weight cols overflow i32".into()))?;
        let sc = i32::try_from(scales.shape().get(1).copied().unwrap_or(0))
            .map_err(|_| ModelError::InvalidShape("scales cols overflow i32".into()))?;
        let w_row = backend.slice(weight, &[row_idx, 0], &[row_idx + 1, wc])?;
        let s_row = backend.slice(scales, &[row_idx, 0], &[row_idx + 1, sc])?;
        let b_row = match biases {
            Some(b) => Some(backend.slice(b, &[row_idx, 0], &[row_idx + 1, sc])?),
            None => None,
        };
        Ok(Some((
            w_row,
            s_row,
            b_row,
            *group_size,
            *bits,
            mode.as_str(),
        )))
    }

    /// Gathers multiple quantized rows `(w_rows, s_rows, b_rows, group_size, bits, mode)` via one
    /// batched `take_axis` per shard instead of one `slice` per row (cuts L=8 PLE graph nodes 6.5x!).
    #[allow(clippy::type_complexity)]
    pub fn take_quantized_rows(
        &self,
        backend: &MlxBackend,
        row_ids: &Tensor,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>, i32, i32, &str)>, ModelError> {
        let Self::Quantized {
            weight,
            scales,
            biases,
            bits,
            group_size,
            mode,
        } = self
        else {
            return Ok(None);
        };
        let w_rows = backend.take_axis(weight, row_ids, 0)?;
        let s_rows = backend.take_axis(scales, row_ids, 0)?;
        let b_rows = match biases {
            Some(b) => Some(backend.take_axis(b, row_ids, 0)?),
            None => None,
        };
        Ok(Some((
            w_rows,
            s_rows,
            b_rows,
            *group_size,
            *bits,
            mode.as_str(),
        )))
    }

    /// Slices one FITQ `int8row` or `packedrow` row `(data_row, rscale_row, optional (code, cols))`
    /// without decoding so RAM-backed PLE lookups can batch all 16 rows into one Metal launch.
    #[allow(clippy::type_complexity)]
    pub fn slice_fitq_row(
        &self,
        backend: &MlxBackend,
        row_idx: i32,
    ) -> Result<Option<(Tensor, Tensor, Option<(TrellisCode, usize)>)>, ModelError> {
        match self {
            Self::Int8Row { q, rscale } => {
                let cols = i32::try_from(q.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("int8row cols overflow i32".into()))?;
                let q_row = backend.slice(q, &[row_idx, 0], &[row_idx + 1, cols])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                Ok(Some((q_row, rs_row, None)))
            }
            Self::PackedRow {
                code,
                cols,
                words,
                rscale,
                ..
            } => {
                let rw = i32::try_from(words.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("packedrow words overflow i32".into()))?;
                let w_row = backend.slice(words, &[row_idx, 0], &[row_idx + 1, rw])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                Ok(Some((w_row, rs_row, Some((*code, *cols)))))
            }
            Self::Dense(_) | Self::Quantized { .. } | Self::Ggml(_) => Ok(None),
        }
    }
}

pub(crate) fn load_optional_oqh_config(model_dir: &Path) -> Result<Option<OqhConfig>, ModelError> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
        path: cfg_path,
        source,
    })?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    OqhConfig::parse_from_root(&root)
}

pub(crate) fn resolve_or_default(quant_map: &QuantizationMap, prefix: &str) -> QuantizationSpec {
    quant_map
        .resolve(prefix)
        .cloned()
        .unwrap_or(QuantizationSpec {
            bits: 4,
            group_size: 64,
            mode: "affine".to_owned(),
        })
}
