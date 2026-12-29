//! Native LoRA adapter merging & runtime adapter serving (`oxil_zap`).
//!
//! Supports both canonical offline merging (`oxil merge`: Proposal B) and zero-overhead
//! content-addressed runtime adapter serving (`oxil-server --adapter`: Proposal A) across
//! MLX affine (`2/3/4/5/6/8-bit`, symmetric & asymmetric) and dense (`BF16`/`F16`/`F32`)
//! checkpoints, handling shard-split modules via global weight maps.

mod config;
mod merge;
mod quant;

#[cfg(test)]
mod tests;

pub use config::{LoraAdapterConfig, LoraModulePair};
pub use merge::{
    LoraMergeOpts, LoraMergeReport, LoraZapManifest, merge_lora_checkpoint,
    resolve_runtime_adapter_dir,
};
