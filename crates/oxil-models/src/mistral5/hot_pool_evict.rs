//! Weight-aware pool budgeting, value-aware eviction, ancestor superseding, and `M5S1`
//! prefix-backfill / eviction-spill helpers for [`Mistral5SessionManager`].

use oxil_kv::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    SsdWriteConfig, SsdWritePolicy,
};

use crate::mistral5::chunking::{M5PromptChunk, split_m5_prompt_chunks};
use crate::mistral5::hot_pool::{
    M5GdpCheckpoint, M5HotSlot, Mistral5SessionManager, PoolInner, default_m5_hot_pool_bytes,
    media_spans_match,
};

const LARGE_SLOT_PROTECT_TOKENS: usize = 32_768;
const LARGE_SLOT_PROTECT_MAX_AGE: u64 = 32;

/// Computes a weight-aware unified-memory budget for Mistral 5's `HotSessionPool`.
///
/// Smaller checkpoints (e.g. `IQ2_XS` `31 GiB` or `mistral5-lite` `26 GiB` on a 64 GB Mac) leave
/// ample unified-RAM headroom compared to `55 GiB` `MXFP4`, allowing a `4 GiB` hot pool so a
/// `150K` parent session and concurrent subagents stay resident without thrashing.
#[must_use]
pub const fn default_m5_hot_pool_bytes_for_weights(phys_ram_bytes: u64, weight_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    let base = default_m5_hot_pool_bytes(phys_ram_bytes);
    if phys_ram_bytes == 0 || weight_bytes == 0 {
        return base;
    }
    let free = phys_ram_bytes.saturating_sub(weight_bytes);
    let cap = if phys_ram_bytes >= 192 * GIB {
        12 * GIB
    } else if phys_ram_bytes >= 96 * GIB {
        8 * GIB
    } else if phys_ram_bytes >= 60 * GIB {
        4 * GIB
    } else {
        2 * GIB
    };
    let candidate = free / 6;
    let raised = if candidate > base { candidate } else { base };
    if raised < cap { raised } else { cap }
}

/// Returns `true` when `new_slot` strictly continues `hs` (either as an exact prefix of
/// `hs.tokens` or matching `hs`'s full pre-decode prompt checkpoint `cp.len` when only `hs`'s
/// trailing generated tokens were reformatted/rewound between solo and batch turns).
pub(crate) fn is_superseded_ancestor(hs: &M5HotSlot, new_slot: &M5HotSlot) -> bool {
    if hs.slot_id == new_slot.slot_id
        || hs.tokens.is_empty()
        || hs.tokens.len() >= new_slot.tokens.len()
    {
        return false;
    }
    if new_slot.tokens[..hs.tokens.len()] == hs.tokens[..]
        && media_spans_match(&new_slot.media_spans, &hs.media_spans, hs.tokens.len())
    {
        return true;
    }
    hs.checkpoints.last().is_some_and(|cp| {
        cp.len > 0
            && cp.len <= hs.tokens.len()
            && cp.len < new_slot.tokens.len()
            && new_slot.tokens[..cp.len] == hs.tokens[..cp.len]
            && media_spans_match(&new_slot.media_spans, &hs.media_spans, cp.len)
    })
}

/// Selects the best eviction victim from `slots`, protecting recently-active large sessions
/// (`>= 32K` tokens used within the last `32` pool ticks) ahead of smaller slots.
pub(crate) fn select_eviction_victim(
    slots: &[M5HotSlot],
    clock: u64,
    keep_slot_id: Option<u32>,
) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| keep_slot_id != Some(s.slot_id))
        .min_by_key(|(_, s)| {
            let age = clock.saturating_sub(s.last_used);
            let protected_large =
                s.tokens.len() >= LARGE_SLOT_PROTECT_TOKENS && age <= LARGE_SLOT_PROTECT_MAX_AGE;
            (protected_large, s.last_used)
        })
        .map(|(i, _)| i)
}

impl Mistral5SessionManager {
    pub(crate) fn release_slot_handle(&self, guard: &mut PoolInner, removed: &M5HotSlot) {
        if removed.slot_id == 0 {
            let _ = self.model.engine().slot_reset(0);
            guard.slot0_claimed = false;
        } else {
            let _ = self.model.engine().slot_destroy(removed.slot_id);
        }
    }

    pub(crate) fn evict_and_release_slot(&self, guard: &mut PoolInner, removed: &M5HotSlot) {
        self.spill_evicted_slot_to_ssd(removed);
        self.release_slot_handle(guard, removed);
    }

    /// Destroys any existing hot slots whose token sequence is a strict prefix of `new_slot`,
    /// inheriting their checkpoints so multi-turn `HotFork` continuations supersede in-place
    /// instead of leaking stale ancestor slots and evicting an unrelated `150K` parent session.
    pub(crate) fn supersede_prefix_ancestors(
        &self,
        guard: &mut PoolInner,
        new_slot: &mut M5HotSlot,
    ) {
        let mut i = 0usize;
        while i < guard.hot_slots.len() {
            let is_ancestor = is_superseded_ancestor(&guard.hot_slots[i], new_slot);
            if is_ancestor {
                let old = guard.hot_slots.remove(i);
                self.release_slot_handle(guard, &old);
                if let Some(acp) = old.last_aligned_checkpoint
                    && acp.len < new_slot.tokens.len()
                {
                    new_slot.set_aligned_checkpoint(acp);
                }
                for cp in old.checkpoints {
                    if cp.len < new_slot.tokens.len() {
                        new_slot.push_checkpoint(cp, self.cfg.max_checkpoints);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    /// Backfills earlier prefix chunks (`ch.end() <= start_pos`) onto `M5S1` SSD as KV-only
    /// records when a conversation started below `OXIL_SSD_MIN_TOKENS` (`16K`) and later grew
    /// past it, preventing a missing chunk `0` from breaking `try_hydrate_from_ssd` chains.
    pub(crate) fn backfill_missing_ssd_prefix_chunks(
        &self,
        slot_id: u32,
        start_pos: usize,
        chunks: &[M5PromptChunk],
    ) -> usize {
        let Some(ssd) = self.ssd.as_ref() else {
            return 0;
        };
        let mut written = 0usize;
        for ch in chunks {
            if ch.end() > start_pos {
                break;
            }
            if ssd.lookup_prefix(&ch.prefix_hash).is_some() {
                continue;
            }
            if self.record_chunk_kv_only_to_ssd(slot_id, ch) {
                written += 1;
            }
        }
        written
    }

    /// Spills an eligible evicted hot slot's aligned prefix chunks to `M5S1` NVMe SSD before
    /// its GPU KV buffers are destroyed (`OXIL_SSD_POLICY=eviction` or `always`).
    pub(crate) fn spill_evicted_slot_to_ssd(&self, slot: &M5HotSlot) {
        let Some(ssd) = self.ssd.as_ref() else {
            return;
        };
        if !slot.media_spans.is_empty() {
            return;
        }
        let ssd_cfg = SsdWriteConfig::from_env();
        if ssd_cfg.policy == SsdWritePolicy::Off || !ssd_cfg.admits_prompt(slot.tokens.len()) {
            return;
        }
        let chunks = split_m5_prompt_chunks(&slot.tokens, self.cfg.chunk_tokens);
        if chunks.is_empty() {
            return;
        }
        // Pick the longest chunk-aligned boundary with an exact GDP snapshot (either live slot
        // end when aligned, dedicated `last_aligned_checkpoint`, or a saved rewind checkpoint).
        let mut target: Option<(usize, Vec<u8>)> = None;
        for (idx, ch) in chunks.iter().enumerate().rev() {
            if ch.end() == slot.tokens.len()
                && let Ok(gdp) = self.capture_gdp_snapshot(slot.slot_id)
            {
                target = Some((idx, gdp));
                break;
            }
            if let Some(acp) = slot
                .last_aligned_checkpoint
                .as_ref()
                .filter(|c| c.len == ch.end())
            {
                target = Some((idx, acp.gdp_bytes.clone()));
                break;
            }
            if let Some(cp) = slot.checkpoints.iter().find(|c| c.len == ch.end()) {
                target = Some((idx, cp.gdp_bytes.clone()));
                break;
            }
        }
        let Some((term_idx, term_gdp)) = target else {
            return;
        };
        for ch in &chunks[..term_idx] {
            if ssd.lookup_prefix(&ch.prefix_hash).is_none() {
                let _ = self.record_chunk_kv_only_to_ssd(slot.slot_id, ch);
            }
        }
        let term_ch = &chunks[term_idx];
        let needs_term = ssd
            .lookup_prefix(&term_ch.prefix_hash)
            .is_none_or(|m| !m.has_gdp());
        if needs_term {
            let _ =
                self.record_chunk_with_gdp_to_ssd(slot.slot_id, term_ch, term_gdp, Vec::new(), 0);
        }
    }

    pub(crate) fn record_chunk_kv_only_to_ssd(&self, slot_id: u32, chunk: &M5PromptChunk) -> bool {
        let Some(ssd) = self.ssd.as_ref() else {
            return false;
        };
        let eng = self.model.engine();
        let include_mtp = self.model.mtp_enabled();
        let Ok(dsa_layers) = usize::try_from(self.layout.num_dsa_layers) else {
            return false;
        };
        let (Ok(tok_start), Ok(tok_len)) = (u32::try_from(chunk.start), u32::try_from(chunk.len))
        else {
            return false;
        };
        let (Ok(kv_row), Ok(idx_row)) = (
            usize::try_from(self.layout.dsa_kv_row_bytes),
            usize::try_from(self.layout.dsa_idx_row_bytes),
        ) else {
            return false;
        };
        let rows = (dsa_layers + usize::from(include_mtp)) * chunk.len;
        let meta = M5ChunkMeta {
            flags: if include_mtp { M5S1_FLAG_HAS_MTP } else { 0 },
            kv_mode: self.layout.kv_mode,
            tok_start,
            tok_len,
            num_dsa_layers: self.layout.num_dsa_layers,
            num_gdp_layers: self.layout.num_gdp_layers,
            dsa_kv_row_bytes: self.layout.dsa_kv_row_bytes,
            dsa_idx_row_bytes: self.layout.dsa_idx_row_bytes,
            model_fingerprint: *self.model.model_fingerprint(),
            prefix_hash: chunk.prefix_hash,
            content_hash: chunk.content_hash,
            kv_len: 0,
            idx_len: 0,
            gdp_len: 0,
            hypic_len: 0,
            kv_idx_blake3: [0u8; 32],
            gdp_blake3: [0u8; 32],
            hypic_blake3: [0u8; 32],
            anchor32_hash: 0,
        };
        if ssd.covers_content(&meta) {
            return false;
        }
        let mut kv_bytes = vec![0u8; rows * kv_row];
        let mut idx_bytes = vec![0u8; rows * idx_row];
        if eng
            .slice_kv_copy(
                slot_id,
                tok_start,
                tok_len,
                include_mtp,
                &mut kv_bytes,
                &mut idx_bytes,
            )
            .is_err()
        {
            return false;
        }
        ssd.put_async(M5ChunkRecord {
            meta,
            kv_bytes,
            idx_bytes,
            gdp_bytes: Vec::new(),
            hypic_bytes: Vec::new(),
        })
        .unwrap_or(false)
    }

    pub(crate) fn record_chunk_with_gdp_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        gdp_bytes: Vec<u8>,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        let ssd = self.ssd.as_ref()?;
        let (eng, include_mtp, has_hypic) = (
            self.model.engine(),
            self.model.mtp_enabled(),
            !hypic_bytes.is_empty(),
        );
        let rows = (usize::try_from(self.layout.num_dsa_layers).ok()? + usize::from(include_mtp))
            * chunk.len;
        let (tok_start, tok_len) = (
            u32::try_from(chunk.start).ok()?,
            u32::try_from(chunk.len).ok()?,
        );
        let meta = M5ChunkMeta {
            flags: M5S1_FLAG_HAS_GDP
                | if include_mtp { M5S1_FLAG_HAS_MTP } else { 0 }
                | if has_hypic { M5S1_FLAG_HAS_HYPIC } else { 0 },
            kv_mode: self.layout.kv_mode,
            tok_start,
            tok_len,
            num_dsa_layers: self.layout.num_dsa_layers,
            num_gdp_layers: self.layout.num_gdp_layers,
            dsa_kv_row_bytes: self.layout.dsa_kv_row_bytes,
            dsa_idx_row_bytes: self.layout.dsa_idx_row_bytes,
            model_fingerprint: *self.model.model_fingerprint(),
            prefix_hash: chunk.prefix_hash,
            content_hash: chunk.content_hash,
            kv_len: 0,
            idx_len: 0,
            gdp_len: 0,
            hypic_len: 0,
            kv_idx_blake3: [0u8; 32],
            gdp_blake3: [0u8; 32],
            hypic_blake3: [0u8; 32],
            anchor32_hash: if has_hypic { anchor32_hash } else { 0 },
        };
        if ssd.covers_content(&meta) {
            return None;
        }
        let mut kv_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_kv_row_bytes).ok()?];
        let mut idx_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_idx_row_bytes).ok()?];
        eng.slice_kv_copy(
            slot_id,
            tok_start,
            tok_len,
            include_mtp,
            &mut kv_bytes,
            &mut idx_bytes,
        )
        .ok()?;
        let queued = ssd
            .put_async(M5ChunkRecord {
                meta,
                kv_bytes,
                idx_bytes,
                gdp_bytes: gdp_bytes.clone(),
                hypic_bytes,
            })
            .unwrap_or(false);
        Some((gdp_bytes, queued))
    }

    pub(crate) fn record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        let gdp_bytes = self.capture_gdp_snapshot(slot_id).ok()?;
        self.record_chunk_with_gdp_to_ssd(slot_id, chunk, gdp_bytes, hypic_bytes, anchor32_hash)
    }

    /// Fast `< 0.1 ms` estimate of uncached tokens for `prompt`, inspecting live hot slots,
    /// checkpoints, and `M5S1` SSD prefix metadata without running GPU work.
    #[must_use]
    pub fn estimate_uncached_tokens(
        &self,
        prompt: &[u32],
        media_spans: &[(usize, [u8; 32])],
    ) -> usize {
        let plen = prompt.len();
        if plen == 0 {
            return 0;
        }
        let mut best_cached = 0usize;
        if let Ok(guard) = self.inner.try_lock() {
            for hs in &guard.hot_slots {
                let slen = hs.tokens.len();
                if slen > best_cached
                    && slen < plen
                    && prompt[..slen] == hs.tokens[..]
                    && media_spans_match(media_spans, &hs.media_spans, slen)
                {
                    best_cached = slen;
                }
                for cp in hs
                    .checkpoints
                    .iter()
                    .chain(hs.last_aligned_checkpoint.iter())
                {
                    if cp.len > best_cached
                        && cp.len < plen
                        && cp.len <= slen
                        && prompt[..cp.len] == hs.tokens[..cp.len]
                        && media_spans_match(media_spans, &hs.media_spans, cp.len)
                    {
                        best_cached = cp.len;
                    }
                }
            }
        }
        if best_cached == 0
            && media_spans.is_empty()
            && let Some(ssd) = &self.ssd
        {
            let chunks = split_m5_prompt_chunks(prompt, self.cfg.chunk_tokens);
            let mtp_active = self.model.mtp_enabled();
            for ch in &chunks {
                if ch.end() >= plen {
                    break;
                }
                let Some(meta) = ssd.lookup_prefix(&ch.prefix_hash) else {
                    break;
                };
                if meta.tok_start as usize != ch.start
                    || meta.tok_len as usize != ch.len
                    || (mtp_active && !meta.has_mtp())
                {
                    break;
                }
                if meta.has_gdp() {
                    best_cached = ch.end();
                }
            }
        }
        plen.saturating_sub(best_cached)
    }

    /// Captures a chunk-aligned GDP checkpoint at `len` when `len` aligns to `chunk_tokens`.
    pub(crate) fn capture_aligned_checkpoint(
        &self,
        slot_id: u32,
        len: usize,
    ) -> Option<M5GdpCheckpoint> {
        let gdp_bytes = self.capture_gdp_snapshot(slot_id).ok()?;
        let mtp_kv_pos = self.model.engine().slot_mtp_kv_pos(slot_id).ok()?;
        Some(M5GdpCheckpoint {
            len,
            mtp_kv_pos,
            gdp_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_slot(slot_id: u32, tokens: usize, last_used: u64) -> M5HotSlot {
        M5HotSlot {
            slot_id,
            tokens: vec![1u32; tokens],
            media_spans: Vec::new(),
            checkpoints: Vec::new(),
            last_aligned_checkpoint: None,
            last_used,
            gpu_mem_bytes: 0,
        }
    }

    #[test]
    fn m5_hot_pool_budget_scales_with_unified_ram() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(default_m5_hot_pool_bytes(0), 2 * GIB);
        assert_eq!(default_m5_hot_pool_bytes(48 * GIB), GIB);
        assert_eq!(default_m5_hot_pool_bytes(64 * GIB), 1_600 * MIB);
        assert_eq!(default_m5_hot_pool_bytes(128 * GIB), 4 * GIB);
        assert_eq!(default_m5_hot_pool_bytes(256 * GIB), 12 * GIB);
    }

    #[test]
    fn weight_aware_hot_pool_expands_for_compact_checkpoints_without_raising_mxfp4() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        // 64 GB Mac + 55 GB MXFP4 -> stays at safe 1.6 GiB base
        assert_eq!(
            default_m5_hot_pool_bytes_for_weights(64 * GIB, 55 * GIB),
            1_600 * MIB
        );
        // 64 GB Mac + 34.6 GB IQ2_XS + MTP -> expands to 4 GiB
        assert_eq!(
            default_m5_hot_pool_bytes_for_weights(64 * GIB, 35 * GIB),
            4 * GIB
        );
        // 48 GB Mac + 26 GB mistral5-lite -> expands to 2 GiB
        assert_eq!(
            default_m5_hot_pool_bytes_for_weights(48 * GIB, 26 * GIB),
            2 * GIB
        );
    }

    #[test]
    fn eviction_victim_protects_recent_large_parent_ahead_of_small_subagent() {
        let slots = vec![
            mk_slot(0, 150_000, 10), // parent waiting while subagents ran 6 turns
            mk_slot(1, 20_000, 12),
            mk_slot(2, 22_000, 15),
        ];
        // Clock is 16 -> parent age is 6 (<= 32), so small slot 1 is evicted instead of 150K parent.
        assert_eq!(select_eviction_victim(&slots, 16, None), Some(1));
        // Once parent is genuinely stale (age > 32), LRU evicts it normally.
        assert_eq!(select_eviction_victim(&slots, 50, None), Some(0));
    }

    #[test]
    fn superseded_ancestor_matches_solo_checkpoint_prefix_without_clobbering_siblings() {
        let mut prior_turn = mk_slot(1, 0, 1);
        prior_turn.tokens = vec![10, 20, 30, 40, 99, 100]; // prompt=[10,20,30,40], gen=[99,100]
        prior_turn.checkpoints.push(M5GdpCheckpoint {
            len: 4,
            mtp_kv_pos: 3,
            gdp_bytes: Vec::new(),
        });
        let mut next_turn = mk_slot(2, 0, 2);
        next_turn.tokens = vec![10, 20, 30, 40, 88, 77, 66]; // same prompt, reformatted tail
        assert!(is_superseded_ancestor(&prior_turn, &next_turn));

        // Distinct sibling sharing system prefix [10,20] but different task [31,41] must NOT match.
        let mut sibling_slot = mk_slot(3, 0, 3);
        sibling_slot.tokens = vec![10, 20, 31, 41, 88, 77, 66];
        assert!(!is_superseded_ancestor(&prior_turn, &sibling_slot));
    }
}
