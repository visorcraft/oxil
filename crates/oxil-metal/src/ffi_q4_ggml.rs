//! Zero-copy `mmap` GGUF shard `MTLBuffer` handles and standalone BF16 GGML matmul FFI.

#![allow(unsafe_code)]

use std::path::Path;

use crate::MetalError;

#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw {
    unsafe extern "C++" {
        include!("oxil_qwen4_ggml.hpp");

        fn oxil_metal_gguf_shard_open(path: &str) -> Result<u64>;
        fn oxil_metal_gguf_shard_buf(handle: u64) -> Result<u64>;
        fn oxil_metal_gguf_shard_close(handle: u64);

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_gguf_eval_linear_bf16(
            w_buf: u64,
            w_off: u64,
            ggml_type: u32,
            m: u32,
            n: u32,
            k: u32,
            x_bf16: &[u16],
            out_bf16: &mut [u16],
        ) -> Result<()>;
    }
}

/// RAII zero-copy `mmap` + `newBufferWithBytesNoCopy` Metal buffer over a `.gguf` shard.
pub struct GgufMetalShard {
    handle: u64,
    mtl_buf: u64,
}

// SAFETY: The mapped shard is read-only (`PROT_READ`) and `MTLBuffer` is thread-safe for reads.
unsafe impl Send for GgufMetalShard {}
// SAFETY: Shared immutable read-only GPU buffer.
unsafe impl Sync for GgufMetalShard {}

impl GgufMetalShard {
    /// Opens a `.gguf` shard zero-copy into Apple Silicon Unified Memory GPU address space.
    pub fn open(path: &Path) -> Result<Self, MetalError> {
        let p = path
            .to_str()
            .ok_or_else(|| MetalError::Runtime("non-UTF-8 GGUF shard path".into()))?;
        let handle = raw::oxil_metal_gguf_shard_open(p)?;
        let mtl_buf = match raw::oxil_metal_gguf_shard_buf(handle) {
            Ok(ptr) => ptr,
            Err(e) => {
                raw::oxil_metal_gguf_shard_close(handle);
                return Err(e.into());
            }
        };
        Ok(Self { handle, mtl_buf })
    }

    /// Raw bridged `MTLBuffer` pointer (`u64`) for Direct Metal descriptors.
    #[must_use]
    pub const fn mtl_buf(&self) -> u64 {
        self.mtl_buf
    }
}

impl Drop for GgufMetalShard {
    fn drop(&mut self) {
        if self.handle != 0 {
            raw::oxil_metal_gguf_shard_close(self.handle);
            self.handle = 0;
        }
    }
}

/// Runs a standalone zero-copy GPU GGML linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` in BF16.
#[allow(clippy::too_many_arguments)]
pub fn gguf_eval_linear_bf16(
    w_buf: u64,
    w_off: u64,
    ggml_type: u32,
    m: u32,
    n: u32,
    k: u32,
    x_bf16: &[u16],
    out_bf16: &mut [u16],
) -> Result<(), MetalError> {
    raw::oxil_metal_gguf_eval_linear_bf16(w_buf, w_off, ggml_type, m, n, k, x_bf16, out_bf16)?;
    Ok(())
}
