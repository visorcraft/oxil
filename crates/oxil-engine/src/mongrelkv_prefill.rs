//! Isolated `Qwen4` `MHSP` v1/v2 prefill execution bypassing `HotSessionPool` and `HypicStore`.

use oxil_backend::TokenId;
use oxil_mongrelkv::HydratedPrefixPlan;

use crate::hot_prefill::PrefillRun;
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

/// Hydrates an isolated `Qwen4Cache` from `plan` and prefills `flat_tokens` without touching
/// `rt.hot_pool` or `rt.store` (guaranteeing zero prefix-cache pollution or aliasing).
pub(crate) fn run_mongrelkv_prefill(
    rt: &WorkerRuntime,
    plan: &HydratedPrefixPlan,
    flat_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<PrefillRun, EngineError> {
    let HydratedPrefixPlan::Qwen4Mhsp(mhsp) = plan else {
        return Err(EngineError::InvalidRequest(
            "Qwen4 engine only supports MHSP hybrid-state MongrelKV pages".into(),
        ));
    };
    let total_requested = (mhsp.n_pos as usize)
        .saturating_add(flat_tokens.len())
        .saturating_add(max_tokens);
    if total_requested > rt.max_context_tokens {
        return Err(EngineError::ContextOverflow {
            requested: total_requested,
            limit: rt.max_context_tokens,
        });
    }
    let prefill = oxil_models::prefill_qwen4_from_mhsp(
        &rt.backend,
        &rt.model,
        mhsp,
        rt.kv_mode,
        flat_tokens,
        max_tokens,
    )?;
    Ok(PrefillRun {
        logits: prefill.logits,
        last_hidden: prefill.last_hidden,
        cache: prefill.cache,
        mtp_state: None,
        dflash_ring: None,
        prefix_reused: prefill.report.prefix_reused_tokens,
        stitched: 0,
        recomputed: prefill.report.recomputed_tokens,
        ssd_hydrated: 0,
        ssd_recorded: 0,
        ssd_hydrate_ms: 0.0,
        hot_hit: false,
        preserve_existing_hot: true,
        hot_rewind_tokens: 0,
        cache_mode: "mongrelkv_mhsp",
        hot_miss_reason: "mongrelkv_isolated",
        diverged_at: None,
        prior_checkpoints: Vec::new(),
    })
}
